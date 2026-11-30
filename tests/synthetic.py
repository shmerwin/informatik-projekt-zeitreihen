"""Kleine synthetische Sensordaten für Tests ohne API-Download."""

import json

import numpy as np
import pandas as pd


def synthetic_frame(
    sensors=3, start="2026-03-01T00:00:00Z", end="2026-06-08T00:00:00Z",
    seed=0, imputed_fraction=0.02,
):
    """Erzeugt stündliche Reihen mit Tages- und Wochenmuster.

    Das Format entspricht ``data/processed/cleaned_sensordata.json``, damit
    ``load_data`` und alle Modelle unverändert damit arbeiten können.
    """
    rng = np.random.default_rng(seed)
    times = pd.date_range(start, end, freq="1h", inclusive="left")
    local = times.tz_convert("Europe/Berlin")
    daily = np.clip(np.sin(np.pi * (local.hour - 6) / 14), 0, None)
    weekly = np.where(local.dayofweek >= 5, 0.7, 1.0)
    rows = []
    for number in range(sensors):
        level = 40 * (number + 1)
        visitors = rng.poisson(level * (0.1 + daily * weekly))
        duration = np.round(5 + 10 * daily + rng.normal(0, 0.5, len(times)), 2)
        imputed = rng.random(len(times)) < imputed_fraction
        for time, visitor, average, is_imputed in zip(
            times, visitors, np.clip(duration, 0, None), imputed
        ):
            rows.append({
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S.000Z"),
                "name": f"Sensor {number + 1}",
                "visitors": float(visitor),
                "avgDuration": float(average),
                "is_imputed": bool(is_imputed),
            })
    return rows


def write_processed(path, **kwargs):
    path.write_text(
        json.dumps({"sensordata": synthetic_frame(**kwargs)}), encoding="utf-8"
    )
    return path
