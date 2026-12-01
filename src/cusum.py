"""CUSUM auf den Prognoseresiduen für schwache Drifts und Niveauwechsel.

Der Punkt-Score eines Forecasters reagiert erst, wenn eine einzelne Stunde
deutlich außerhalb des Prognoseintervalls liegt. Ein zweiseitiges CUSUM
summiert dagegen kleine, gleichgerichtete Abweichungen über mehrere Stunden:

    z_t = (y_t - Median_t) / Intervallbreite_t, robust standardisiert
    S+_t = max(0, S+_{t-1} + z_t - k),  S-_t = max(0, S-_{t-1} - z_t - k)
    Score_t = max(S+_t, S-_t)

``k`` ist die übliche Toleranz von 0,5 Standardabweichungen. Fehlende oder
imputierte Stunden halten die Summen an; nach mehr als ``MAX_HOLD_HOURS``
solchen Stunden, einem Sensorwechsel oder einer Zeitlücke beginnt die Summe neu.
Wie bei Kontrollkarten üblich startet die Summe außerdem nach einem Signal neu
(Statistik über dem 99-%-Quantil der Kalibrierung). Ohne Neustart baut sich die
Summe nach einem Ereignis nur um ``k`` pro Stunde ab und erzeugt lange,
von imputierten Stunden zerstückelte Nachlauf-Alarme.

Zwei Varianten werden im Benchmark bewertet:

- ``<basis>_cusum``: nur die CUSUM-Statistik,
- ``<basis>_kombi``: Maximum aus normiertem Punkt-Score und normiertem CUSUM,
  damit einzelne Spitzen weiterhin sofort auffallen.

Vorbereitung aus dem Projektordner: ``python -m src.cusum --base forecaster``
"""

import argparse
import json

import numpy as np

from .forecaster.common import (
    ANOMALY_FEATURE, DATA_PATH, FEATURES, ROOT, anomaly_scores, load_data,
    load_forecast_model, predict_quantiles, split_masks, windows_for_bundle,
)


SAVED_MODELS = ROOT / "saved_models"
ALLOWANCE = 0.5
MAX_HOLD_HOURS = 6
NORMALIZING_QUANTILE = 0.99
VARIANTS = ("cusum", "kombi")


def standardized_residuals(actual, prediction, calibrator):
    """Vorzeichenbehafteter Abstand zum Median in Intervallbreiten."""
    target = FEATURES.index(calibrator.get("target_feature", ANOMALY_FEATURE))
    minimum = np.asarray(calibrator["minimum_width"])[target]
    width = np.maximum(
        prediction[:, target, -1] - prediction[:, target, 0], minimum
    )
    median = prediction[:, target, prediction.shape[-1] // 2]
    return (actual[:, target] - median) / width


def cusum_statistic(
    z, sensors, times, allowance=ALLOWANCE, max_hold=MAX_HOLD_HOURS,
    restart_threshold=None,
):
    """Zweiseitiges CUSUM je Sensor in zeitlicher Reihenfolge der Daten."""
    z = np.asarray(z, float)
    times = np.asarray(times, dtype="datetime64[us]")
    sensors = np.asarray(sensors)
    result = np.full(len(z), np.nan)
    one_hour = np.timedelta64(1, "h")
    upper = lower = 0.0
    held = 0
    for i in range(len(z)):
        if i == 0 or sensors[i] != sensors[i - 1] or times[i] - times[i - 1] != one_hour:
            upper = lower = 0.0
            held = 0
        if not np.isfinite(z[i]):
            held += 1
            if held > max_hold:
                upper = lower = 0.0
            continue
        held = 0
        upper = max(0.0, upper + z[i] - allowance)
        lower = max(0.0, lower - z[i] - allowance)
        result[i] = max(upper, lower)
        if restart_threshold is not None and result[i] > restart_threshold:
            upper = lower = 0.0
    return result


def _robust_z(data, prediction, bundle):
    observed = data["observed"]
    z = np.full(len(observed), np.nan)
    z[observed] = standardized_residuals(
        data["y_scaled"][observed], prediction[observed], bundle["calibrator"]
    )
    config = bundle["cusum"]
    return (z - config["residual_center"]) / config["residual_scale"]


def cusum_scores(data, model, bundle):
    """Score-Funktion für den gemeinsamen Benchmark."""
    prediction = predict_quantiles(model, data)
    statistic = cusum_statistic(
        _robust_z(data, prediction, bundle), data["sensor"], data["time"],
        bundle["cusum"]["allowance"],
        restart_threshold=bundle["cusum"].get("restart_threshold"),
    )
    config = bundle["cusum"]
    if config["variant"] == "cusum":
        return statistic
    observed = data["observed"]
    point = np.full(len(observed), np.nan)
    _, point[observed], _ = anomaly_scores(
        data["y_scaled"][observed], prediction[observed], bundle["calibrator"]
    )
    return np.fmax(
        point / config["point_normalizer"], statistic / config["cusum_normalizer"]
    )


def prepare(base, data_path=DATA_PATH):
    """Leitet die CUSUM-Bundles aus einem trainierten Forecaster ab.

    Zentrum, Streuung und Normierung stammen ausschließlich aus dem
    Kalibrierungszeitraum; die Modellgewichte bleiben unverändert.
    """
    base_dir = SAVED_MODELS / base
    with open(base_dir / "model_bundle.json", encoding="utf-8") as file:
        bundle = json.load(file)
    df = load_data(data_path)
    data = windows_for_bundle(df, bundle)
    masks = split_masks(data)
    model = load_forecast_model(base_dir, bundle)
    calibration = {name: values[masks["calibration"]] for name, values in data.items()}
    prediction = predict_quantiles(model, calibration)
    z = standardized_residuals(
        calibration["y_scaled"], prediction, bundle["calibrator"]
    )
    center = float(np.median(z))
    scale = float(max(1.4826 * np.median(np.abs(z - center)), 1e-3))
    config = {
        "allowance": ALLOWANCE, "max_hold_hours": MAX_HOLD_HOURS,
        "residual_center": center, "residual_scale": scale,
    }
    robust = np.full(len(calibration["observed"]), np.nan)
    robust[calibration["observed"]] = (z - center) / scale
    statistic = cusum_statistic(
        robust, calibration["sensor"], calibration["time"], ALLOWANCE
    )
    config["restart_threshold"] = float(np.nanquantile(statistic, NORMALIZING_QUANTILE))
    statistic = cusum_statistic(
        robust, calibration["sensor"], calibration["time"], ALLOWANCE,
        restart_threshold=config["restart_threshold"],
    )
    _, point, _ = anomaly_scores(
        calibration["y_scaled"], prediction, bundle["calibrator"]
    )
    config["cusum_normalizer"] = float(max(
        np.nanquantile(statistic, NORMALIZING_QUANTILE), 1e-6
    ))
    config["point_normalizer"] = float(max(
        np.quantile(point, NORMALIZING_QUANTILE), 1e-6
    ))

    paths = []
    for variant in VARIANTS:
        target = SAVED_MODELS / f"{base}_{variant}"
        target.mkdir(parents=True, exist_ok=True)
        derived = {
            key: value for key, value in bundle.items()
            if key not in {"detector", "detector_selection", "model_search", "training"}
        }
        derived.update({
            "base_model": base,
            "cusum": {**config, "variant": variant},
        })
        with open(target / "model_bundle.json", "w", encoding="utf-8") as file:
            json.dump(derived, file, ensure_ascii=False, indent=2, allow_nan=False)
        paths.append(target)
    print(f"CUSUM-Bundles gespeichert: {', '.join(str(path) for path in paths)}")
    print("Bewertung: python -m src.benchmark --models "
          + " ".join(f"{base}_{variant}" for variant in VARIANTS))
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="forecaster")
    args = parser.parse_args()
    prepare(args.base)


if __name__ == "__main__":
    main()
