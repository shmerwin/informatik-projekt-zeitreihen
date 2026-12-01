"""Checks für die Live-Auswertung ohne Netzwerk."""

import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.live import (
    anomaly_table, available_models, fetch_recent_records, model_sensors,
    prepare_frame,
)


class LiveTests(unittest.TestCase):
    def test_fetch_includes_one_week_of_context(self):
        calls = []

        def fetch(url):
            calls.append(url)
            if "/features?" in url:
                return {"group": [{"id": 3}, {"id": 3}, {"id": 5}]}
            return {"sensordata": [{"timestamp": "2026-11-30T10:00:00Z"}]}

        now = datetime(2026, 11, 30, 12, 34, tzinfo=timezone.utc)
        records, since, until = fetch_recent_records(2, now, fetch)
        self.assertEqual(until, datetime(2026, 11, 30, 12, tzinfo=timezone.utc))
        self.assertEqual((until - since).days, 9)
        self.assertEqual(len(records), 2)
        self.assertEqual(len(calls), 3)

    def test_prepare_frame_keeps_known_sensors_and_marks_gaps(self):
        records = [
            {"timestamp": f"2026-11-30T{hour:02d}:00:00Z", "name": name,
             "visitors": 10 + hour, "avgDuration": 5}
            for name in ["A", "B"] for hour in [0, 1, 2, 6]
        ]
        frame = prepare_frame(records, ["A"])
        self.assertEqual(frame["name"].unique().tolist(), ["A"])
        self.assertEqual(len(frame), 7)
        self.assertEqual(frame["is_imputed"].tolist(), [0, 0, 0, 1, 1, 1, 0])

    def test_events_group_consecutive_alarm_hours(self):
        times = pd.date_range("2026-11-30", periods=5, freq="1h", tz="UTC")
        results = pd.DataFrame({
            "model": "m", "sensor": "A", "time": times,
            "alarm": [True, True, False, True, False],
            "score": [1.0, 3.0, 0.0, 2.0, 0.0],
        })
        events = anomaly_table(results)
        self.assertEqual(events["hours"].tolist(), [1, 2])
        self.assertEqual(events["max_score"].tolist(), [2.0, 3.0])

    def test_only_calibrated_models_are_offered(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, bundle in [
                ("forecaster", {"detector": {}, "scaler": {"sensors": ["B", "A"]}}),
                ("seasonal", {"scaler": {"sensors": ["C"]}}),
            ]:
                (root / name).mkdir()
                (root / name / "model_bundle.json").write_text(json.dumps(bundle))
            models = available_models(["forecaster", "seasonal", "lightgbm"], root)
            self.assertEqual(models, ["forecaster"])
            self.assertEqual(model_sensors(models, root), ["A", "B"])

            # LightGBM erscheint erst, wenn die Booster lokal trainiert wurden.
            (root / "lightgbm").mkdir()
            (root / "lightgbm" / "model_bundle.json").write_text(json.dumps({
                "detector": {}, "boosters": [{"file": "booster.txt"}],
            }))
            self.assertEqual(available_models(["lightgbm"], root), [])
            (root / "lightgbm" / "booster.txt").write_text("tree")
            self.assertEqual(available_models(["lightgbm"], root), ["lightgbm"])


if __name__ == "__main__":
    unittest.main()
