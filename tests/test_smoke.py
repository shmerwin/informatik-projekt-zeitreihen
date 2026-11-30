"""Durchstich mit synthetischen Daten: Laden, Fenster, Training, Score."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.benchmark_evaluation import _forecast_scores
from src.forecaster.common import (
    anomaly_scores, build_model, fit_calibrator, fit_scaler, load_data,
    make_windows, model_inputs, predict_quantiles, set_seed, split_masks,
)
from src.forecaster.train import CANDIDATES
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


if __name__ == "__main__":
    unittest.main()
