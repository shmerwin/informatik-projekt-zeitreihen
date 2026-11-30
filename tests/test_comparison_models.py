"""Checks für LightGBM und den Chronos-Wrapper mit synthetischen Daten."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.chronos_model import ChronosForecaster
from src.forecaster.common import (
    fit_scaler, load_data, load_forecast_model, make_windows, model_inputs,
    predict_quantiles, split_masks,
)
from src.lightgbm_model import feature_names, tabular_features, train
from tests.synthetic import write_processed


class LightGBMTests(unittest.TestCase):
    def test_training_saves_loadable_calibrated_model(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            data_path = write_processed(directory / "data.json")
            model_dir = directory / "lightgbm"
            bundle = train(model_dir=model_dir, n_trials=3, data_path=data_path)

            saved = json.loads((model_dir / "model_bundle.json").read_text("utf-8"))
            model = load_forecast_model(model_dir, saved)
            df = load_data(data_path)
            data = make_windows(df, saved["scaler"])
            masks = split_masks(data)
            prediction = predict_quantiles(model, data, masks["test"])

        self.assertEqual(len(bundle["boosters"]), 6)
        self.assertEqual(len(bundle["model_search"]["trials"]), 3)
        self.assertEqual(prediction.shape, (int(masks["test"].sum()), 2, 3))
        self.assertTrue(np.all(np.diff(prediction, axis=-1) >= 0))
        self.assertIn("threshold", saved["calibrator"])

    def test_tabular_features_only_use_past_values(self):
        with tempfile.TemporaryDirectory() as directory:
            df = load_data(write_processed(Path(directory) / "data.json"))
        data = make_windows(df, fit_scaler(df))
        inputs = model_inputs(data, slice(0, 5))
        table = tabular_features(inputs)
        self.assertEqual(table.shape[1], len(feature_names(range(12))))
        np.testing.assert_array_equal(table[:, 0], inputs["history"][:, -1, 0])
        # Die Zielstunde selbst darf nicht als Merkmal auftauchen.
        for column in table.T:
            self.assertFalse(np.array_equal(column, data["y_scaled"][:5, 0]))


class FakePipeline:
    def __init__(self):
        self.calls = 0

    def predict_quantiles(self, context, prediction_length, quantile_levels):
        import torch
        self.calls += len(context)
        level = torch.nan_to_num(context, nan=0.0).mean(dim=1, keepdim=True)
        offsets = torch.tensor(quantile_levels)[None, None, :] - 0.5
        return level[:, :, None] + offsets, level


class ChronosTests(unittest.TestCase):
    def setUp(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch ist nur für Chronos installiert")
        with tempfile.TemporaryDirectory() as directory:
            df = load_data(write_processed(Path(directory) / "data.json"))
        self.scaler = fit_scaler(df)
        self.data = make_windows(df, self.scaler, window_size=168)
        model = object.__new__(ChronosForecaster)
        model.torch = torch
        model.scaler = self.scaler
        model.pipeline = FakePipeline()
        model.cache = {}
        self.model = model

    def test_repeated_contexts_are_served_from_cache(self):
        inputs = model_inputs(self.data, slice(0, 50))
        first = self.model.predict(inputs)
        calls = self.model.pipeline.calls
        second = self.model.predict(inputs)
        self.assertEqual(calls, 100)
        self.assertEqual(self.model.pipeline.calls, calls)
        np.testing.assert_array_equal(first, second)
        self.assertEqual(first.shape, (50, 2, 3))
        self.assertTrue(np.all(np.diff(first, axis=-1) >= 0))

    def test_imputed_context_hours_are_passed_as_missing(self):
        inputs = model_inputs(self.data, slice(0, 20))
        raw, _ = self.model._raw_contexts(inputs)
        imputed = inputs["history"][:, :, 2] < 0.5
        self.assertTrue(imputed.any())
        self.assertTrue(np.isnan(raw[imputed]).all())
        self.assertTrue(np.isfinite(raw[~imputed]).all())


if __name__ == "__main__":
    unittest.main()
