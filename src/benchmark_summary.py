"""Kompakte Vergleichstabelle aus dem gemeinsamen Benchmark.

Aufruf aus dem Projektordner: ``python -m src.benchmark_summary``
"""

import json

import pandas as pd

from .forecaster.common import ROOT


OUTPUT = ROOT / "saved_models" / "benchmark"
SHAPE_TYPES = ["spike", "dip", "level_shift", "drift"]
STRENGTHS = ["0.5", "1.0", "2.0"]


def summary_table(rows, reports=None):
    """Mittelt Ereignis-F1 und Ranking-Metriken je Modell.

    Die Formtypen werden je Stärke gleich gewichtet; ``stuck_at`` hat keine
    Stärke und steht separat. AP und ROC-AUC mitteln alle Typ-Stärke-Paare.
    """
    rows = pd.DataFrame(rows).copy()
    rows["strength"] = rows["strength"].astype(str)
    table = []
    for model, group in rows.groupby("model", sort=False):
        entry = {"model": model}
        shapes = group[group["anomaly_type"].isin(SHAPE_TYPES)]
        for strength in STRENGTHS:
            values = shapes.loc[shapes["strength"] == strength, "incremental_event_f1"]
            entry[f"event_f1_{strength}"] = float(values.mean())
        stuck = group.loc[group["anomaly_type"] == "stuck_at", "incremental_event_f1"]
        entry["event_f1_stuck_at"] = float(stuck.mean())
        entry["average_precision"] = float(group["raw_score_average_precision"].mean())
        entry["roc_auc"] = float(group["raw_score_roc_auc"].mean())
        noise = (
            (reports or {}).get(model, {}).get("results", {})
            .get("noise_robustness", {}).get("strengths", {}).get("0.15")
        )
        entry["noise_false_alarm_rate"] = (
            float(noise["additional_false_alarm_rate"]) if noise else None
        )
        table.append(entry)
    return pd.DataFrame(table)


def to_markdown(table):
    header = (
        "| Modell | F1 schwach (0,5) | F1 mittel (1,0) | F1 stark (2,0) "
        "| F1 stuck_at | AP | ROC-AUC | Zusatzalarme Rauschen 0,15 |\n"
        "|---|---:|---:|---:|---:|---:|---:|---:|\n"
    )
    out = []
    for _, row in table.iterrows():
        noise = (
            "–" if pd.isna(row["noise_false_alarm_rate"])
            else f"{100 * row['noise_false_alarm_rate']:.2f} %"
        )
        out.append(
            f"| {row['model']} | {row['event_f1_0.5']:.3f} | "
            f"{row['event_f1_1.0']:.3f} | {row['event_f1_2.0']:.3f} | "
            f"{row['event_f1_stuck_at']:.3f} | {row['average_precision']:.3f} | "
            f"{row['roc_auc']:.3f} | {noise} |"
        )
    return header + "\n".join(out) + "\n"


def write_summary(rows, reports, output=OUTPUT):
    table = summary_table(rows, reports)
    table.to_csv(output / "summary.csv", index=False)
    (output / "summary.md").write_text(to_markdown(table), encoding="utf-8")
    return table


def main():
    rows = pd.read_csv(OUTPUT / "model_comparison.csv")
    with open(OUTPUT / "model_comparison.json", encoding="utf-8") as file:
        reports = json.load(file)
    table = write_summary(rows, reports)
    print(to_markdown(table))


if __name__ == "__main__":
    main()
