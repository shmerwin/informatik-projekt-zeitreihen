"""Checks für Wetter-, Feiertags- und Ferienmerkmale ohne Netzwerk."""

import tempfile
import unittest
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from src.external_features import (
    EXTERNAL_FEATURES, build_features, calendar_flags, fetch_school_holidays,
    fetch_weather,
)
from src.forecaster.common import (
    auxiliary_features, fit_scaler, load_data, make_windows,
    model_dir_for_window,
)
from tests.synthetic import write_processed


def fake_weather(start, hours):
    times = pd.date_range(start, periods=hours, freq="1h")
    return {"hourly": {
        "time": [time.strftime("%Y-%m-%dT%H:%M") for time in times],
        "temperature_2m": list(np.linspace(0, 20, hours)),
        "precipitation": [0.0] * hours,
        "cloud_cover": [50.0] * hours,
    }}


class ExternalFeatureTests(unittest.TestCase):
    def test_weather_is_cached_and_cut_to_half_open_range(self):
        calls = []

        def fetch(url):
            calls.append(url)
            return fake_weather("2026-01-01", 48)

        with tempfile.TemporaryDirectory() as directory:
            first = fetch_weather(
                "2026-01-01T00:00Z", "2026-01-02T12:00Z", directory, fetch
            )
            second = fetch_weather(
                "2026-01-01T00:00Z", "2026-01-02T12:00Z", directory, fetch
            )
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(first), 36)
        pd.testing.assert_frame_equal(first, second, check_freq=False)

    def test_school_holidays_are_cached(self):
        calls = []

        def fetch(url):
            calls.append(url)
            return [{"startDate": "2026-03-30", "endDate": "2026-04-10",
                     "name": [{"language": "DE", "text": "Osterferien"}]}]

        with tempfile.TemporaryDirectory() as directory:
            first = fetch_school_holidays(2026, 2026, directory, fetch)
            second = fetch_school_holidays(2026, 2026, directory, fetch)
        self.assertEqual(len(calls), 1)
        self.assertEqual(first, [(date(2026, 3, 30), date(2026, 4, 10))])
        self.assertEqual(first, second)

    def test_flags_use_local_date_in_hesse(self):
        # 2026-04-05 22:00 UTC ist in Deutschland bereits Ostermontag.
        index = pd.DatetimeIndex([
            "2026-04-05T21:00Z", "2026-04-05T22:00Z", "2026-04-11T22:00Z",
        ])
        flags = calendar_flags(index, [(date(2026, 3, 30), date(2026, 4, 10))])
        self.assertEqual(flags["public_holiday"].tolist(), [0, 1, 0])
        self.assertEqual(flags["school_holiday"].tolist(), [1, 1, 0])

    def test_short_weather_gaps_are_interpolated_long_gaps_fail(self):
        index = pd.date_range("2026-01-01", periods=24, freq="1h", tz="UTC")
        weather = pd.DataFrame({
            "temperature_2m": np.arange(24.0), "precipitation": 0.0,
            "cloud_cover": 0.0,
        }, index=index)
        gap = weather.copy()
        gap.iloc[5:7] = np.nan
        features = build_features(index, gap, [])
        self.assertEqual(list(features.columns), EXTERNAL_FEATURES)
        self.assertAlmostEqual(features["temperature"].iloc[6], (6 - 10) / 10)
        with self.assertRaisesRegex(ValueError, "Wetterdaten fehlen"):
            build_features(index, weather.iloc[:10], [])

    def test_external_features_enter_future_before_statistics(self):
        with tempfile.TemporaryDirectory() as directory:
            df = load_data(write_processed(Path(directory) / "data.json"))
        scaler = fit_scaler(df)
        index = pd.date_range(
            df["timestamp"].min(), df["timestamp"].max(), freq="1h"
        )
        external = pd.DataFrame(
            {"a": np.arange(len(index), dtype=float), "b": 1.0}, index=index
        )
        plain = make_windows(df, scaler)
        extended = make_windows(df, scaler, external=external)
        names = auxiliary_features(["a", "b"])
        self.assertEqual(extended["future"].shape[1], len(names))
        self.assertEqual(names[8:10], ["a", "b"])
        target = pd.Timestamp(extended["time"][0], tz="UTC")
        self.assertEqual(extended["future"][0, 8], external.loc[target, "a"])
        np.testing.assert_array_equal(
            extended["future"][:, :8], plain["future"][:, :8]
        )
        np.testing.assert_array_equal(
            extended["future"][:, 10:], plain["future"][:, 8:]
        )
        with self.assertRaisesRegex(ValueError, "Externe Merkmale fehlen"):
            make_windows(df, scaler, external=external.iloc[:10])

    def test_variant_directory_names(self):
        base = Path("saved_models/transformer")
        self.assertEqual(model_dir_for_window(base, 24, True).name, "transformer_ext")
        self.assertEqual(
            model_dir_for_window(base, 168, True).name, "transformer_168h_ext"
        )


if __name__ == "__main__":
    unittest.main()
