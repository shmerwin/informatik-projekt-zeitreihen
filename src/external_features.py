"""Wetter, Feiertage und Schulferien als zusätzliche Modellmerkmale.

Quellen (frei, ohne API-Key):

- Wetter: Open-Meteo Historical Weather API (stündlich, UTC) für Bad Nauheim,
  für die letzten Tage die Open-Meteo Forecast API mit ``past_days``.
- Gesetzliche Feiertage Hessen: Paket ``holidays`` (``DE``, ``HE``).
- Schulferien Hessen: OpenHolidays API (openholidaysapi.org).

Die Antworten werden unter ``data/external/`` zwischengespeichert. Die Dateien
sind klein, aber wie die Sensordaten jederzeit neu abrufbar und deshalb nicht
im Repository.

Vorbereitung aus dem Projektordner: ``python -m src.external_features``
"""

import argparse
import json
from datetime import date
from pathlib import Path
from urllib.parse import urlencode

import holidays
import numpy as np
import pandas as pd

from .data_config import DATA_END_UTC, DATA_START_UTC
from .download_data import _get_json


ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "data" / "external"
LATITUDE, LONGITUDE = 50.3667, 8.7486
TIMEZONE = "Europe/Berlin"
WEATHER_VARIABLES = ["temperature_2m", "precipitation", "cloud_cover"]
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
SCHOOL_HOLIDAY_URL = "https://openholidaysapi.org/SchoolHolidays"
EXTERNAL_FEATURES = [
    "temperature", "precipitation", "cloud_cover",
    "public_holiday", "school_holiday",
]


def _hourly_frame(payload):
    hourly = payload["hourly"]
    frame = pd.DataFrame({name: hourly[name] for name in WEATHER_VARIABLES})
    frame.index = pd.to_datetime(hourly["time"]).tz_localize("UTC")
    return frame.astype(float)


def fetch_weather(start, end, cache_dir=CACHE_DIR, fetch=_get_json):
    """Stündliches Archivwetter für den halboffenen Zeitraum [start, end)."""
    start = pd.Timestamp(start).tz_convert("UTC")
    end = pd.Timestamp(end).tz_convert("UTC")
    first, last = start.date(), (end - pd.Timedelta(hours=1)).date()
    cache = Path(cache_dir) / f"weather_{first}_{last}.csv"
    if cache.exists():
        frame = pd.read_csv(cache, index_col=0)
        frame.index = pd.to_datetime(frame.index, utc=True)
    else:
        query = urlencode({
            "latitude": LATITUDE, "longitude": LONGITUDE,
            "start_date": first, "end_date": last,
            "hourly": ",".join(WEATHER_VARIABLES), "timezone": "UTC",
        })
        frame = _hourly_frame(fetch(f"{ARCHIVE_URL}?{query}"))
        cache.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(cache)
    return frame[(frame.index >= start) & (frame.index < end)]


def fetch_recent_weather(past_days=14, fetch=_get_json):
    """Wetter der letzten Tage für den Live-Betrieb, ohne Festplattencache."""
    query = urlencode({
        "latitude": LATITUDE, "longitude": LONGITUDE,
        "past_days": int(past_days), "forecast_days": 1,
        "hourly": ",".join(WEATHER_VARIABLES), "timezone": "UTC",
    })
    return _hourly_frame(fetch(f"{FORECAST_URL}?{query}"))


def fetch_school_holidays(first_year, last_year, cache_dir=CACHE_DIR, fetch=_get_json):
    """Schulferien Hessen als Liste von (Beginn, Ende) inklusive."""
    cache = Path(cache_dir) / f"school_holidays_HE_{first_year}_{last_year}.json"
    if cache.exists():
        periods = json.loads(cache.read_text(encoding="utf-8"))
    else:
        query = urlencode({
            "countryIsoCode": "DE", "subdivisionCode": "DE-HE",
            "languageIsoCode": "DE",
            "validFrom": f"{first_year}-01-01", "validTo": f"{last_year}-12-31",
        })
        periods = [
            {"start": entry["startDate"], "end": entry["endDate"],
             "name": entry["name"][0]["text"] if entry.get("name") else ""}
            for entry in fetch(f"{SCHOOL_HOLIDAY_URL}?{query}")
        ]
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(
            json.dumps(periods, ensure_ascii=False, indent=1), encoding="utf-8"
        )
    return [
        (date.fromisoformat(entry["start"]), date.fromisoformat(entry["end"]))
        for entry in periods
    ]


def calendar_flags(index, school_periods):
    """Feiertag und Schulferien nach lokalem Datum in Hessen."""
    local_dates = pd.DatetimeIndex(index).tz_convert(TIMEZONE).date
    years = sorted({day.year for day in local_dates})
    public = holidays.Germany(subdiv="HE", years=years)
    school = np.zeros(len(local_dates), dtype=bool)
    for start, end in school_periods:
        school |= np.array([start <= day <= end for day in local_dates])
    return pd.DataFrame({
        "public_holiday": [day in public for day in local_dates],
        "school_holiday": school,
    }, index=index).astype("float32")


def build_features(index, weather, school_periods):
    """Skaliert die Rohwerte auf ähnliche Größenordnungen wie die Kalenderkanäle."""
    index = pd.DatetimeIndex(index)
    weather = weather.reindex(index).interpolate(limit=6, limit_direction="both")
    if weather.isna().any().any():
        missing = weather.index[weather.isna().any(axis=1)]
        raise ValueError(
            f"Wetterdaten fehlen für {len(missing)} Stunden, z. B. {missing[0]}"
        )
    features = pd.DataFrame({
        "temperature": (weather["temperature_2m"] - 10) / 10,
        "precipitation": np.log1p(weather["precipitation"].clip(lower=0)),
        "cloud_cover": weather["cloud_cover"] / 100,
    }, index=index)
    features = features.join(calendar_flags(index, school_periods))
    return features[EXTERNAL_FEATURES].astype("float32")


_CACHE = {}


def load_external_features(start=DATA_START_UTC, end=DATA_END_UTC, cache_dir=CACHE_DIR):
    """Externe Merkmale für jede UTC-Stunde in [start, end)."""
    key = (str(start), str(end), str(cache_dir))
    if key not in _CACHE:
        start_time, end_time = pd.Timestamp(start), pd.Timestamp(end)
        index = pd.date_range(start_time, end_time, freq="1h", inclusive="left")
        weather = fetch_weather(start_time, end_time, cache_dir)
        school = fetch_school_holidays(
            start_time.year, end_time.year, cache_dir
        )
        _CACHE[key] = build_features(index, weather, school)
    return _CACHE[key]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--since", default=DATA_START_UTC)
    parser.add_argument("--until", default=DATA_END_UTC)
    args = parser.parse_args()
    features = load_external_features(args.since, args.until)
    print(features.describe().T.round(3))
    print(f"Zwischengespeichert in {CACHE_DIR}")


if __name__ == "__main__":
    main()
