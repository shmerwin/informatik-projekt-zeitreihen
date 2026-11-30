"""Durchstich mit synthetischen Daten: Laden, Fenster, Training, Score."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.benchmark_evaluation import _forecast_scores
from src.forecaster.common import (
    anomaly_scores, build_model, fit_calibrator, fit_scaler, load_data,
    make_windows, model_dir_for_window, model_inputs, predict_quantiles,
    set_seed, split_masks,
)
from src.forecaster.train import CANDIDATES
from src.transformer.train import CANDIDATES as TRANSFORMER_CANDIDATES
from src.transformer.train import build_model as build_transformer
from tests.synthetic import write_processed


class SmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as directory:
            path = write_processed(Path(directory) / "processed.json")
            cls.df = load_data(path)
        cls.scaler = fit_scaler(cls.df)
        cls.data = make_windows(cls.df, cls.scaler)
        cls.masks = split_masks(cls.data)

    def test_all_splits_contain_measured_targets(self):
        self.assertEqual(len(self.scaler["sensors"]), 3)
        for split in ["train", "tune", "calibration", "test"]:
            self.assertTrue(self.masks[split].any(), split)

    def test_forecaster_trains_and_scores_one_epoch(self):
        set_seed()
        model = build_model(
            len(self.scaler["sensors"]), self.data["history"].shape[-1],
            CANDIDATES[0],
        )
        train = self.masks["train"]
        model.fit(
            model_inputs(self.data, train), self.data["y_scaled"][train],
            epochs=1, batch_size=256, verbose=0,
        )
        calibration = self.masks["calibration"]
        calibrator = fit_calibrator(
            self.data["y_scaled"][calibration],
            predict_quantiles(model, self.data, calibration),
        )
        test = self.masks["test"]
        _, score, p_value = anomaly_scores(
            self.data["y_scaled"][test],
            predict_quantiles(model, self.data, test), calibrator,
        )
        self.assertTrue(np.isfinite(score).all())
        self.assertTrue(((p_value > 0) & (p_value <= 1)).all())

        scores = _forecast_scores(self.data, model, {"calibrator": calibrator})
        self.assertTrue(np.isnan(scores[~self.data["observed"]]).all())
        self.assertTrue(np.isfinite(scores[self.data["observed"]]).all())

    def test_weekly_context_keeps_targets_and_uses_168_hours(self):
        weekly = make_windows(self.df, self.scaler, window_size=168)
        self.assertEqual(weekly["history"].shape[1:], (168, 8))
        # Nur die erste Woche je Sensor entfällt, die Ziele sonst identisch.
        self.assertEqual(
            len(self.data["time"]) - len(weekly["time"]), 3 * (168 - 24)
        )
        common = weekly["time"][-1]
        index_24 = np.flatnonzero(self.data["time"] == common)[-1]
        np.testing.assert_array_equal(
            weekly["history"][-1, -24:], self.data["history"][index_24]
        )
        # Kalender und t-168 sind gleich, die Kontextstatistik umfasst die Woche.
        np.testing.assert_array_equal(
            weekly["future"][-1, :8], self.data["future"][index_24, :8]
        )
        np.testing.assert_allclose(
            weekly["future"][-1, 8:10],
            weekly["history"][-1, :, :2].mean(axis=0), rtol=1e-5,
        )

    def test_weekly_models_build_for_both_architectures(self):
        weekly = make_windows(self.df, self.scaler, window_size=168)
        inputs = model_inputs(weekly, slice(0, 4))
        forecaster = build_model(3, 8, CANDIDATES[0], window_size=168)
        transformer = build_transformer(
            3, 8, TRANSFORMER_CANDIDATES[0], window_size=168
        )
        for model in [forecaster, transformer]:
            self.assertEqual(model(inputs).shape, (4, 2, 3))

    def test_unsupported_window_and_directory_names(self):
        with self.assertRaisesRegex(ValueError, "window_size"):
            make_windows(self.df, self.scaler, window_size=48)
        self.assertEqual(
            model_dir_for_window(Path("saved_models/forecaster"), 24).name,
            "forecaster",
        )
        self.assertEqual(
            model_dir_for_window(Path("saved_models/forecaster"), 168).name,
            "forecaster_168h",
        )


if __name__ == "__main__":
    unittest.main()
