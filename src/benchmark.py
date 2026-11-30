"""Gemeinsamer synthetischer Vergleich für alle Anomaliemodelle.

Aufruf aus dem Projektordner: ``python -m src.benchmark``
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .benchmark_evaluation import (
    TEST_SEEDS, _forecast_scores, injection_benchmark, select_detector,
)
from .benchmark_injections import ANOMALY_TYPES
from .benchmark_metrics import _benchmark_rows
from .benchmark_summary import write_summary
from .forecaster.common import (
    DATA_PATH, MODEL_DIR, ROOT, load_data, load_forecast_model, split_masks,
    validate_bundle_data, windows_for_bundle,
)


SAVED_MODELS = ROOT / "saved_models"
DEFAULT_MODELS = ("forecaster", "transformer", "autoencoder", "seasonal")
# Reihenfolge im Gesamtvergleich; optionale Varianten erscheinen nur, wenn
# für sie bereits ein Benchmarkergebnis gespeichert ist.
FORECAST_VARIANTS = [
    f"{base}{window}{external}"
    for window in ["_168h", ""] for external in ["", "_ext"]
    for base in ["forecaster", "transformer"]
    if window or external
]
TABULAR_AND_PRETRAINED = ["lightgbm", "lightgbm_ext", "chronos"]
CUSUM_VARIANTS = [
    f"{base}_{variant}"
    for base in ["forecaster", "transformer", *FORECAST_VARIANTS,
                 *TABULAR_AND_PRETRAINED]
    for variant in ["cusum", "kombi"]
]
ALL_MODELS = [
    "forecaster", "transformer", *FORECAST_VARIANTS, *TABULAR_AND_PRETRAINED,
    *CUSUM_VARIANTS, "autoencoder", "seasonal",
]


def _mean_strong_curve(report, section, x_key, y_key):
    grid, values, aucs = np.linspace(0, 1, 101), [], []
    for anomaly_type in ANOMALY_TYPES:
        if anomaly_type not in report["results"]:
            continue
        result = report["results"][anomaly_type]
        strength = "6_hours" if anomaly_type == "stuck_at" else "2.0"
        ranking = result["strengths"][strength]["raw_score_ranking"]
        curve = ranking.get(section)
        if curve:
            x, y = np.asarray(curve[x_key]), np.asarray(curve[y_key])
            order = np.argsort(x)
            values.append(np.interp(grid, x[order], y[order]))
            aucs.append(ranking[
                "roc_auc" if section == "roc_curve" else "average_precision"
            ])
    return grid, np.mean(values, axis=0), float(np.mean(aucs))


def _save_ranking_curves(reports, path):
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    specs = [
        ("roc_curve", "false_positive_rate", "true_positive_rate", "ROC"),
        ("pr_curve", "recall", "precision", "PR"),
    ]
    for axis, (section, x_key, y_key, title) in zip(axes, specs):
        for model, report in reports.items():
            x, y, auc = _mean_strong_curve(report, section, x_key, y_key)
            metric = "AUC" if section == "roc_curve" else "AP"
            axis.plot(x, y, label=f"{model} ({metric}={auc:.3f})")
        axis.set(xlabel=x_key, ylabel=y_key, title=f"{title}, starke Anomalien")
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1)
        axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _model_setup(name):
    if name == "forecaster":
        return MODEL_DIR, _forecast_scores
    if name == "transformer":
        from .transformer.train import MODEL_DIR as directory
        return directory, _forecast_scores
    if name in FORECAST_VARIANTS or name in TABULAR_AND_PRETRAINED:
        return SAVED_MODELS / name, _forecast_scores
    if name in CUSUM_VARIANTS:
        from .cusum import cusum_scores
        return SAVED_MODELS / name, cusum_scores
    if name == "autoencoder":
        from .autoencoder.train import MODEL_DIR as directory
        from .autoencoder.train import reconstruction_scores
        return directory, reconstruction_scores
    if name == "seasonal":
        from .seasonal_baseline import MODEL_DIR as directory
        from .seasonal_baseline import seasonal_scores
        return directory, seasonal_scores
    raise ValueError(f"Unbekanntes Modell: {name}")


def _run_one(name, data_path):
    """Wendet exakt denselben Test auf ein gespeichertes Modell an."""
    model_dir, score_function = _model_setup(name)
    model_dir = Path(model_dir)
    with open(model_dir / "model_bundle.json", encoding="utf-8") as file:
        bundle = json.load(file)
    df = load_data(data_path)
    data = windows_for_bundle(df, bundle)
    masks = split_masks(data)
    validate_bundle_data(
        bundle, data, masks,
        require_auxiliary=bool(bundle.get("auxiliary_features")),
    )
    # CUSUM-Varianten verwenden die Gewichte ihres Basismodells.
    source_dir = SAVED_MODELS / bundle["base_model"] if bundle.get("base_model") else model_dir
    model = load_forecast_model(source_dir, bundle) if bundle.get("model") else None
    detector, selection = select_detector(
        df, data, model, bundle, score_function
    )
    bundle["detector"] = detector
    bundle["detector_selection"] = selection
    with open(
        model_dir / "model_bundle.json", "w", encoding="utf-8"
    ) as file:
        json.dump(bundle, file, ensure_ascii=False, indent=2, allow_nan=False)
    results, reference = injection_benchmark(
        df, data, model, bundle, score_function
    )
    report = {
        "design": (
            "Injektion ausschließlich in gemessene Besucherwerte vor Windowing "
            "und Prediction; drei von der Kalibrierung getrennte "
            "Zufallsstartwerte; bewertet "
            "werden nur zusätzliche Alarme gegenüber dem unveränderten Lauf."
        ),
        "test_seeds": TEST_SEEDS,
        "warning": (
            "Die Ground Truth ist synthetisch. Der Recall gilt nur für die "
            "injizierten Typen und Stärken, nicht für unbekannte reale Anomalien."
        ),
        "results": results,
        "reference_one_percent_detector": reference,
    }
    with open(
        model_dir / "injection_benchmark.json", "w", encoding="utf-8"
    ) as file:
        json.dump(report, file, ensure_ascii=False, indent=2, allow_nan=False)
    rows = _benchmark_rows(results, reference)
    pd.DataFrame(rows).to_csv(
        model_dir / "injection_benchmark.csv", index=False
    )
    print(f"Vergleichstest gespeichert: {model_dir / 'injection_benchmark.csv'}")
    return report, [dict(model=name, **row) for row in rows]


def _stored_results(name):
    """Liest frühere Benchmarkergebnisse eines nicht neu gelaufenen Modells."""
    model_dir = Path(_model_setup(name)[0])
    report_path = model_dir / "injection_benchmark.json"
    rows_path = model_dir / "injection_benchmark.csv"
    if not report_path.exists() or not rows_path.exists():
        return None, []
    with open(report_path, encoding="utf-8") as file:
        report = json.load(file)
    rows = pd.read_csv(rows_path, float_precision="round_trip").to_dict("records")
    return report, [dict(model=name, **row) for row in rows]


def run_benchmark(model_names=DEFAULT_MODELS, data_path=DATA_PATH):
    """Vergleicht alle Modelle mit denselben Injektionen und Metriken.

    Nur ``model_names`` werden neu bewertet. Der Gesamtvergleich übernimmt die
    gespeicherten Ergebnisse aller übrigen Modelle, damit ein einzelner neuer
    Lauf die bestehende Tabelle nicht verkleinert.
    """
    reports, rows = {}, []
    for name in ALL_MODELS:
        if name in model_names:
            report, model_rows = _run_one(name, data_path)
        else:
            report, model_rows = _stored_results(name)
        if report is None:
            continue
        reports[name] = report
        rows.extend(model_rows)

    output = SAVED_MODELS / "benchmark"
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output / "model_comparison.csv", index=False)
    with open(output / "model_comparison.json", "w", encoding="utf-8") as file:
        json.dump(reports, file, ensure_ascii=False, indent=2, allow_nan=False)
    _save_ranking_curves(reports, output / "roc_pr_comparison.png")
    write_summary(pd.DataFrame(rows), reports, output)
    print(f"Modellvergleich gespeichert: {output / 'model_comparison.csv'}")
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument(
        "--models", nargs="+", choices=ALL_MODELS, default=list(DEFAULT_MODELS),
    )
    args = parser.parse_args()
    run_benchmark(args.models, args.data)


if __name__ == "__main__":
    main()
