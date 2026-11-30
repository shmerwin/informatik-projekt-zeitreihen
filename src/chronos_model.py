"""Vortrainiertes Zeitreihenmodell Chronos-Bolt (small) ohne Nachtraining.

Chronos ist univariat und sieht je Zielstunde nur die letzten 168 Stunden der
jeweiligen Messgröße. Imputierte Kontextstunden werden als fehlend (NaN)
übergeben. Die Quantile 0,1/0,5/0,9 werden in dieselbe robuste Log-Skala wie
bei den eigenen Modellen übertragen; Score, Kalibrierung und Alarmregel sind
danach identisch. Es findet kein Fine-Tuning statt (zero-shot).

Aufruf aus dem Projektordner: ``python -m src.chronos_model``
"""

import argparse
import hashlib
import json

import numpy as np

from .forecaster.common import (
    ALPHA, ANOMALY_FEATURE, DATA_PATH, FEATURES, QUANTILES, ROOT,
    evaluation_metadata, fit_calibrator, fit_scaler, inverse_values, load_data,
    make_windows, predict_quantiles, scale_values, split_masks,
)


MODEL_DIR = ROOT / "saved_models" / "chronos"
MODEL_ID = "amazon/chronos-bolt-small"
CONTEXT_HOURS = 168
BATCH_SIZE = 1024


class ChronosForecaster:
    """Zero-shot-Prognose mit derselben ``predict``-Schnittstelle wie Keras.

    Identische Kontexte werden nur einmal vorhergesagt. Im Benchmark ändern
    Injektionen nur wenige Fenster, daher spart der Cache den Großteil der
    Rechenzeit, ohne das Ergebnis zu verändern.
    """

    def __init__(self, scaler, model_id=MODEL_ID, device="cpu"):
        import torch
        from chronos import BaseChronosPipeline

        self.torch = torch
        self.scaler = scaler
        self.pipeline = BaseChronosPipeline.from_pretrained(
            model_id, device_map=device, dtype=torch.float32
        )
        self.cache = {}

    def _raw_contexts(self, inputs):
        history = inputs["history"]
        sensor_ids = inputs["sensor_id"].reshape(-1)
        scaled = history[:, :, :len(FEATURES)]
        raw = inverse_values(
            scaled.transpose(0, 2, 1), sensor_ids, self.scaler
        ).transpose(0, 2, 1)
        raw[history[:, :, len(FEATURES)] < 0.5] = np.nan
        return raw.astype("float32"), sensor_ids

    def _forecast(self, contexts):
        keys = [
            hashlib.blake2b(context.tobytes(), digest_size=16).digest()
            for context in contexts
        ]
        missing = [i for i, key in enumerate(keys) if key not in self.cache]
        for start in range(0, len(missing), BATCH_SIZE):
            batch = missing[start:start + BATCH_SIZE]
            quantiles, _ = self.pipeline.predict_quantiles(
                self.torch.tensor(contexts[batch]), prediction_length=1,
                quantile_levels=QUANTILES,
            )
            for i, value in zip(batch, quantiles[:, 0, :].numpy()):
                self.cache[keys[i]] = value
        return np.stack([self.cache[key] for key in keys])

    def predict(self, inputs, **_):
        raw, sensor_ids = self._raw_contexts(inputs)
        output = np.zeros((len(raw), len(FEATURES), len(QUANTILES)), "float32")
        for i in range(len(FEATURES)):
            forecast = np.maximum(self._forecast(raw[:, :, i]), 0)
            values = np.zeros((len(raw), len(FEATURES)))
            for j in range(len(QUANTILES)):
                values[:, i] = forecast[:, j]
                output[:, i, j] = scale_values(values, sensor_ids, self.scaler)[:, i]
        return output

    @classmethod
    def load(cls, model_dir, bundle):
        return cls(bundle["scaler"], bundle.get("model_id", MODEL_ID))


def train(model_dir=MODEL_DIR, data_path=DATA_PATH):
    """Kalibriert nur die Alarmschwelle; die Gewichte bleiben unverändert."""
    model_dir.mkdir(parents=True, exist_ok=True)
    df = load_data(data_path)
    scaler = fit_scaler(df)
    data = make_windows(df, scaler, CONTEXT_HOURS)
    masks = split_masks(data)
    model = ChronosForecaster(scaler)
    calibrator = fit_calibrator(
        data["y_scaled"][masks["calibration"]],
        predict_quantiles(model, data, masks["calibration"]), ALPHA,
    )
    bundle = {
        "model": MODEL_ID,
        "model_type": "chronos",
        "model_id": MODEL_ID,
        "features": FEATURES,
        "anomaly_feature": ANOMALY_FEATURE,
        "quantiles": QUANTILES,
        "window_size": CONTEXT_HOURS,
        "architecture": "zero-shot, univariat je Messgröße, imputierte Stunden als NaN",
        "parameters": int(sum(
            parameter.numel() for parameter in model.pipeline.model.parameters()
        )),
        "scaler": scaler,
        "calibrator": calibrator,
        **evaluation_metadata(data, masks),
    }
    with open(model_dir / "model_bundle.json", "w", encoding="utf-8") as file:
        json.dump(bundle, file, ensure_ascii=False, indent=2, allow_nan=False)
    print(f"Chronos-Kalibrierung gespeichert: {model_dir / 'model_bundle.json'}")
    return bundle


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    train()


if __name__ == "__main__":
    main()
