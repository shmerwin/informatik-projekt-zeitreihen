"""Trainiert und kalibriert den festgelegten LSTM-Forecaster.

Aufruf aus dem Projektordner: ``python -m src.forecaster.train``
Mit Wochenkontext: ``python -m src.forecaster.train --window-size 168``
Mit Wetter und Feiertagen: ``python -m src.forecaster.train --external``
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf

from .common import (
    ALPHA, ANOMALY_FEATURE, DATA_PATH, FEATURES, MODEL_DIR,
    QUANTILES, WINDOW_SIZE, WINDOW_SIZES, build_model, candidates_from, check_window_size,
    evaluation_metadata, fit_calibrator, fit_scaler, load_data, make_windows,
    auxiliary_features, model_dir_for_window, model_inputs, predict_quantiles,
    select_by_validation_loss, set_seed, split_masks,
)
from ..external_features import EXTERNAL_FEATURES, load_external_features


CANDIDATES = [
    {"units": 16, "dense": 16, "embedding": 2, "dropout": 0.05, "lr": 1e-3},
    {"units": 32, "dense": 32, "embedding": 4, "dropout": 0.15, "lr": 1e-3},
    {"units": 64, "dense": 32, "embedding": 4, "dropout": 0.10, "lr": 1e-3},
    {"units": 64, "dense": 48, "embedding": 6, "dropout": 0.25, "lr": 5e-4},
    {"units": 128, "dense": 64, "embedding": 8, "dropout": 0.30, "lr": 3e-4},
]
MAX_EPOCHS = 80
PATIENCE = 8
BATCH_SIZE = 512
INITIAL_EPOCHS = 10
REDUCTION_FACTOR = 2
MAX_MASK_HOURS = 4


def train(window_size=WINDOW_SIZE, external=False, model_dir=None, params_from=None):
    window_size = check_window_size(window_size)
    candidates = candidates_from(params_from) if params_from else CANDIDATES
    model_dir = model_dir or model_dir_for_window(
        MODEL_DIR, window_size, external
    )
    model_dir.mkdir(parents=True, exist_ok=True)
    external_names = list(EXTERNAL_FEATURES) if external else []

    df = load_data(DATA_PATH)
    scaler = fit_scaler(df)
    data = make_windows(
        df, scaler, window_size,
        load_external_features()[external_names] if external else None,
    )
    masks = split_masks(data)
    for split in ["train", "tune", "calibration", "test"]:
        if not masks[split].any():
            raise ValueError(f"Split '{split}' enthält keine gemessenen Ziele")

    train_inputs = model_inputs(
        data, masks["train"], max_mask_hours=MAX_MASK_HOURS
    )
    train_targets = data["y_scaled"][masks["train"]]
    tune_data = (
        model_inputs(data, masks["tune"]), data["y_scaled"][masks["tune"]],
    )

    def run_candidate(params, candidate, initial_epoch, target_epoch, stop):
        if candidate is None:
            set_seed()
            candidate = build_model(
                len(scaler["sensors"]), data["history"].shape[-1], params,
                window_size, data["future"].shape[-1],
            )
        history = candidate.fit(
            train_inputs,
            train_targets,
            validation_data=tune_data,
            initial_epoch=initial_epoch,
            epochs=target_epoch,
            batch_size=BATCH_SIZE,
            verbose=0,
            callbacks=[] if not stop else [tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=PATIENCE, min_delta=1e-4,
                restore_best_weights=True,
            )],
        )
        return history, candidate, candidate.count_params()

    tf.keras.backend.clear_session()
    selected, trials = select_by_validation_loss(
        candidates, run_candidate, INITIAL_EPOCHS, MAX_EPOCHS,
        REDUCTION_FACTOR,
    )
    training = masks["train"] | masks["tune"]
    tf.keras.backend.clear_session()
    set_seed()
    model = build_model(
        len(scaler["sensors"]), data["history"].shape[-1], selected["params"],
        window_size, data["future"].shape[-1],
    )
    model.summary()
    history = model.fit(
        model_inputs(data, training, max_mask_hours=MAX_MASK_HOURS),
        data["y_scaled"][training],
        epochs=selected["best_epoch"],
        batch_size=BATCH_SIZE,
        verbose=2,
    )
    loss_history = [float(value) for value in history.history["loss"]]

    calibration_prediction = predict_quantiles(
        model, data, masks["calibration"]
    )
    calibrator = fit_calibrator(
        data["y_scaled"][masks["calibration"]],
        calibration_prediction,
        ALPHA,
    )

    bundle = {
        "model": "forecaster.keras",
        "features": FEATURES,
        "anomaly_feature": ANOMALY_FEATURE,
        "quantiles": QUANTILES,
        "window_size": window_size,
        "auxiliary_features": auxiliary_features(external_names),
        "external_features": external_names,
        "architecture": selected["params"],
        "epochs": selected["best_epoch"],
        "parameters": model.count_params(),
        "model_search": {
            "objective": "successive halving; minimum tune val_loss",
            "params_from": str(params_from) if params_from else None,
            "initial_epochs": INITIAL_EPOCHS,
            "reduction_factor": REDUCTION_FACTOR,
            "max_epochs": MAX_EPOCHS,
            "early_stopping_patience": PATIENCE,
            "trials": trials,
            "selected": selected,
        },
        "training": {
            "sample_count": int(training.sum()),
            "batch_size": BATCH_SIZE,
            "max_mask_hours": MAX_MASK_HOURS,
            "loss_history": loss_history,
            "steps_per_epoch": int(
                (training.sum() + BATCH_SIZE - 1) // BATCH_SIZE
            ),
            "optimizer_steps": int(
                selected["best_epoch"]
                * ((training.sum() + BATCH_SIZE - 1) // BATCH_SIZE)
            ),
        },
        "scaler": scaler,
        "calibrator": calibrator,
        **evaluation_metadata(data, masks),
    }
    model.save(model_dir / bundle["model"])
    with open(model_dir / "model_bundle.json", "w", encoding="utf-8") as file:
        json.dump(bundle, file, ensure_ascii=False, indent=2, allow_nan=False)

    search_history = selected["history"]
    epochs = range(1, len(search_history["loss"]) + 1)
    plt.figure(figsize=(6, 3))
    plt.plot(epochs, search_history["loss"], label="Training")
    plt.plot(epochs, search_history["val_loss"], label="Tuning")
    plt.axvline(
        selected["best_epoch"], color="black", linestyle="--", linewidth=1,
        label=f"Beste Epoche: {selected['best_epoch']}",
    )
    plt.xlim(left=1)
    plt.xlabel("Epoche", fontsize=14)
    plt.ylabel("Quantile-Loss", fontsize=14)
    plt.tick_params(labelsize=12)
    plt.legend(fontsize=12)
    plt.tight_layout()
    plt.savefig(model_dir / "training_history.png", dpi=150)
    plt.close()

    print(f"Modell gespeichert: {model_dir / bundle['model']}")
    print(f"Parameter: {model.count_params():,}")
    print("Alarmregel und Modellvergleich: python -m src.benchmark")
    return bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--window-size", type=int, default=WINDOW_SIZE, choices=WINDOW_SIZES,
        help="Kontextstunden; 168 speichert nach saved_models/forecaster_168h",
    )
    parser.add_argument(
        "--external", action="store_true",
        help="Wetter, Feiertage und Schulferien als zusätzliche Merkmale",
    )
    parser.add_argument(
        "--params-from", type=Path,
        help="Architektur aus diesem Modellordner übernehmen statt neu zu suchen, "
             "z. B. saved_models/forecaster",
    )
    args = parser.parse_args()
    train(args.window_size, args.external, params_from=args.params_from)


if __name__ == "__main__":
    main()
