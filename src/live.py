"""Live-Auswertung aktueller Sensordaten mit den gespeicherten Modellen.

Die Funktionen sind bewusst unabhängig von Streamlit, damit sie getestet und
auch aus einem Notebook oder Skript genutzt werden können. Das Dashboard liegt
in ``dashboard/app.py``.
"""

import importlib.util
import json
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlencode

import pandas as pd

from .benchmark_evaluation import _forecast_scores
from .detector import detector_output
from .download_data import BASE_URL, FEATURES_URL, _get_json, _iso
from .forecaster.common import (
    ANOMALY_FEATURE, FEATURES, ROOT, WEEKLY_LAG, conformal_bounds,
    inverse_values, load_forecast_model, predict_quantiles, windows_for_bundle,
)
from .preprocessing import process_and_impute_full_data


SAVED_MODELS = ROOT / "saved_models"
# Modelle, die das Dashboard anbietet, sofern ein kalibriertes Bundle existiert.
LIVE_MODELS = [
    "forecaster", "transformer", "forecaster_168h", "transformer_168h",
    "forecaster_168h_ext", "transformer_168h_ext", "lightgbm", "lightgbm_ext",
    "chronos", "forecaster_kombi", "lightgbm_ext_kombi", "seasonal",
]


def available_models(names=LIVE_MODELS, saved_models=SAVED_MODELS):
    """Nur Modelle mit Bundle, gewählter Alarmregel und vorhandenen Gewichten.

    LightGBM-Booster liegen nicht im Repository und fehlen daher, bis
    ``python -m src.lightgbm_model`` einmal gelaufen ist. Chronos erscheint nur,
    wenn das optionale Paket installiert ist.
    """
    result = []
    for name in names:
        path = Path(saved_models) / name / "model_bundle.json"
        if not path.exists():
            continue
        bundle = json.loads(path.read_text("utf-8"))
        source = Path(saved_models) / bundle.get("base_model", name)
        weights = [source / entry["file"] for entry in bundle.get("boosters", [])]
        if bundle.get("model_type") == "chronos" and not importlib.util.find_spec("chronos"):
            continue  # optional, benötigt PyTorch (requirements-chronos.txt)
        if "detector" in bundle and all(file.exists() for file in weights):
            result.append(name)
    return result


def model_sensors(names, saved_models=SAVED_MODELS):
    """Alle Sensoren, die mindestens eines der Modelle kennt."""
    sensors = set()
    for name in names:
        bundle = json.loads(
            (Path(saved_models) / name / "model_bundle.json").read_text("utf-8")
        )
        sensors.update(bundle["scaler"]["sensors"])
    return sorted(sensors)


def fetch_recent_records(days, now=None, fetch=_get_json):
    """Lädt die letzten ``days`` Tage plus eine Woche Vorlauf für den Kontext."""
    now = now or datetime.now(timezone.utc)
    until = now.replace(minute=0, second=0, microsecond=0)
    since = until - timedelta(days=days) - timedelta(hours=WEEKLY_LAG)
    groups = fetch(FEATURES_URL)
    sensor_ids = sorted({int(item["id"]) for items in groups.values() for item in items})
    records = []
    query = urlencode({"since": _iso(since), "until": _iso(until)})
    for sensor_id in sensor_ids:
        payload = fetch(f"{BASE_URL}/Map/history/{sensor_id}?{query}")
        records.extend(payload.get("sensordata", []))
    return records, since, until


def prepare_frame(records, sensors):
    """Stündliches Raster wie im Training.

    Längere Lücken werden mit Profilen aus dem abgerufenen Zeitraum aufgefüllt
    und bleiben als imputiert markiert; sie werden nie selbst bewertet.
    """
    if not records:
        raise ValueError("Die Stadt-API lieferte keine Messwerte")
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "live.json"
        path.write_text(json.dumps({"sensordata": records}), encoding="utf-8")
        latest = max(pd.Timestamp(record["timestamp"]) for record in records)
        frame = process_and_impute_full_data(path, latest + pd.Timedelta(hours=1))
    frame = frame[frame["name"].isin(sensors)]
    frame = frame[["timestamp", "name", "is_imputed", *FEATURES]].copy()
    frame["is_imputed"] = frame["is_imputed"].astype(bool)
    return frame.sort_values(["name", "timestamp"]).reset_index(drop=True)


def _score_function(bundle):
    if bundle.get("cusum"):
        from .cusum import cusum_scores
        return cusum_scores
    if bundle.get("residual_scale") is not None:
        from .seasonal_baseline import seasonal_scores
        return seasonal_scores
    return _forecast_scores


def score_model(name, frame, external=None, saved_models=SAVED_MODELS):
    """Scores, Alarme und (falls vorhanden) Prognoseband je Sensorstunde."""
    model_dir = Path(saved_models) / name
    bundle = json.loads((model_dir / "model_bundle.json").read_text("utf-8"))
    frame = frame[frame["name"].isin(bundle["scaler"]["sensors"])]
    if bundle.get("external_features") and external is None:
        raise ValueError(f"{name} benötigt aktuelle Wetter- und Kalenderdaten")
    data = windows_for_bundle(frame, bundle, external)
    source = Path(saved_models) / bundle.get("base_model", name)
    model = load_forecast_model(source, bundle) if bundle.get("model") else None
    scores = _score_function(bundle)(data, model, bundle)
    alarm, _, _ = detector_output(
        scores, data["sensor"], data["time"], data["observed"], bundle["detector"]
    )
    target = FEATURES.index(ANOMALY_FEATURE)
    result = pd.DataFrame({
        "sensor": data["sensor"],
        "time": pd.to_datetime(data["time"], utc=True),
        "visitors": data["y_raw"][:, target],
        "observed": data["observed"],
        "score": scores,
        "alarm": alarm,
        "model": name,
    })
    if model is not None:
        prediction = predict_quantiles(model, data)
        lower, upper = conformal_bounds(prediction, bundle["calibrator"])
        sensor_ids = data["sensor_id"].reshape(-1)
        result["lower"] = inverse_values(lower, sensor_ids, bundle["scaler"])[:, target]
        result["upper"] = inverse_values(upper, sensor_ids, bundle["scaler"])[:, target]
        result["median"] = inverse_values(
            prediction[:, :, 1], sensor_ids, bundle["scaler"]
        )[:, target]
    return result


def live_external_features(index, past_days):
    """Aktuelles Wetter (Forecast-API) plus Feiertage und Schulferien."""
    from .external_features import (
        build_features, fetch_recent_weather, fetch_school_holidays,
    )
    weather = fetch_recent_weather(past_days)
    years = sorted({index.min().year, index.max().year})
    school = fetch_school_holidays(years[0], years[-1])
    return build_features(index, weather, school)


def anomaly_table(results):
    """Zusammenhängende Alarmstunden je Modell und Sensor als Ereignisse."""
    rows = []
    for (model, sensor), group in results[results["alarm"]].groupby(["model", "sensor"]):
        times = group["time"].sort_values()
        starts = times.diff() != pd.Timedelta(hours=1)
        for _, event in times.groupby(starts.cumsum()):
            rows.append({
                "model": model, "sensor": sensor,
                "start": event.min(), "end": event.max(), "hours": len(event),
                "max_score": float(group.loc[event.index, "score"].max()),
            })
    columns = ["model", "sensor", "start", "end", "hours", "max_score"]
    return pd.DataFrame(rows, columns=columns).sort_values(
        "start", ascending=False
    ).reset_index(drop=True)


def benchmark_summary(saved_models=SAVED_MODELS):
    path = Path(saved_models) / "benchmark" / "summary.csv"
    return pd.read_csv(path) if path.exists() else None

