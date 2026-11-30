"""LightGBM-Quantilregression mit Lag- und Kalendermerkmalen.

Je Messgröße und Quantil (0,1/0,5/0,9) entsteht ein Booster. Die Hyperparameter
sucht Optuna ausschließlich mit dem chronologischen Tune-Zeitraum; Kalibrierung
und Test bleiben unberührt. Score und Alarmregel sind dieselben wie beim
LSTM-Forecaster.

Aufruf aus dem Projektordner: ``python -m src.lightgbm_model``
Mit Wetter und Feiertagen: ``python -m src.lightgbm_model --external``
"""

import argparse
import json

import lightgbm as lgb
import numpy as np
import optuna

from .external_features import EXTERNAL_FEATURES, load_external_features
from .forecaster.common import (
    ALPHA, ANOMALY_FEATURE, DATA_PATH, FEATURES, QUANTILES, ROOT, SEED,
    WINDOW_SIZE, auxiliary_features, evaluation_metadata, fit_calibrator,
    fit_scaler, load_data, make_windows, model_dir_for_window, model_inputs,
    predict_quantiles, split_masks,
)


MODEL_DIR = ROOT / "saved_models" / "lightgbm"
VISITOR_LAGS = [1, 2, 3, 6, 12, 24]
N_TRIALS = 30
MAX_ROUNDS = 2000
EARLY_STOPPING = 50
FIXED_PARAMS = {
    "objective": "quantile", "metric": "quantile", "verbosity": -1,
    "seed": SEED, "deterministic": True, "force_row_wise": True,
    "num_threads": 8, "bagging_freq": 1,
}


def feature_names(auxiliary):
    return (
        [f"visitors_t_minus_{lag}" for lag in VISITOR_LAGS]
        + ["avgDuration_t_minus_1", "avgDuration_t_minus_24",
           "observed_t_minus_1", "observed_t_minus_24", "visitors_last_3h_mean"]
        + list(auxiliary) + ["sensor_id"]
    )


def tabular_features(inputs):
    """Wandelt die Modelleingaben der Netze in eine flache Merkmalstabelle."""
    history = inputs["history"]
    columns = [history[:, -lag, 0] for lag in VISITOR_LAGS]
    columns += [
        history[:, -1, 1], history[:, -24, 1],
        history[:, -1, 2], history[:, -24, 2],
        history[:, -3:, 0].mean(axis=1),
    ]
    return np.column_stack([
        *columns, inputs["future"], inputs["sensor_id"].reshape(-1),
    ]).astype("float32")


class LightGBMForecaster:
    """Bietet dieselbe ``predict``-Schnittstelle wie die Keras-Modelle."""

    def __init__(self, boosters):
        self.boosters = boosters

    def predict(self, inputs, **_):
        features = tabular_features(inputs)
        output = np.zeros((len(features), len(FEATURES), len(QUANTILES)))
        for i, feature in enumerate(FEATURES):
            for j, quantile in enumerate(QUANTILES):
                output[:, i, j] = self.boosters[(feature, quantile)].predict(
                    features, num_threads=FIXED_PARAMS["num_threads"]
                )
        return output.astype("float32")

    @classmethod
    def load(cls, model_dir, bundle):
        return cls({
            (entry["feature"], entry["quantile"]): lgb.Booster(
                model_file=str(model_dir / entry["file"])
            )
            for entry in bundle["boosters"]
        })


def _dataset(features, target, names):
    return lgb.Dataset(
        features, target, feature_name=names,
        categorical_feature=["sensor_id"], free_raw_data=False,
        # Optuna variiert min_child_samples auf demselben Datensatz.
        params={"feature_pre_filter": False},
    )


def _fit(params, train, valid=None, rounds=MAX_ROUNDS):
    callbacks = [] if valid is None else [
        lgb.early_stopping(EARLY_STOPPING, verbose=False)
    ]
    return lgb.train(
        {**FIXED_PARAMS, **params}, train, num_boost_round=rounds,
        valid_sets=[valid] if valid is not None else None,
        callbacks=callbacks,
    )


def search_params(train, tune, n_trials=N_TRIALS):
    """Optuna-TPE auf dem Median-Quantil der Besucherfrequenz."""

    def objective(trial):
        params = {
            "alpha": 0.5,
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 255, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 300, log=True),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.5, 1.0),
            "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),
            "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 10.0, log=True),
        }
        booster = _fit(params, train, tune)
        trial.set_user_attr("best_iteration", booster.best_iteration)
        return booster.best_score["valid_0"]["quantile"]

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED)
    )
    study.optimize(objective, n_trials=n_trials)
    trials = [{
        "number": trial.number, "params": trial.params,
        "tune_pinball_loss": trial.value,
        "best_iteration": trial.user_attrs.get("best_iteration"),
    } for trial in study.trials]
    return study.best_params, trials


def train(external=False, model_dir=None, n_trials=N_TRIALS, data_path=DATA_PATH):
    model_dir = model_dir or model_dir_for_window(MODEL_DIR, WINDOW_SIZE, external)
    model_dir.mkdir(parents=True, exist_ok=True)
    external_names = list(EXTERNAL_FEATURES) if external else []
    df = load_data(data_path)
    scaler = fit_scaler(df)
    data = make_windows(
        df, scaler, WINDOW_SIZE,
        load_external_features()[external_names] if external else None,
    )
    masks = split_masks(data)
    names = feature_names(auxiliary_features(external_names))
    tables = {
        split: tabular_features(model_inputs(data, masks[split]))
        for split in ["train", "tune"]
    }
    training = masks["train"] | masks["tune"]
    full = tabular_features(model_inputs(data, training))
    target = FEATURES.index(ANOMALY_FEATURE)

    def datasets(feature_index):
        return (
            _dataset(tables["train"], data["y_scaled"][masks["train"], feature_index], names),
            _dataset(tables["tune"], data["y_scaled"][masks["tune"], feature_index], names),
        )

    best_params, trials = search_params(*datasets(target), n_trials=n_trials)
    boosters, entries = {}, []
    for i, feature in enumerate(FEATURES):
        train_set, tune_set = datasets(i)
        for quantile in QUANTILES:
            params = {**best_params, "alpha": quantile}
            rounds = _fit(params, train_set, tune_set).best_iteration
            booster = _fit(
                params,
                _dataset(full, data["y_scaled"][training, i], names),
                rounds=max(rounds, 1),
            )
            file = f"booster_{feature}_q{quantile}.txt"
            booster.save_model(str(model_dir / file))
            boosters[(feature, quantile)] = booster
            entries.append({
                "feature": feature, "quantile": quantile, "file": file,
                "rounds": int(max(rounds, 1)),
            })
            print(f"{feature} q={quantile}: {max(rounds, 1)} Bäume")

    model = LightGBMForecaster(boosters)
    calibrator = fit_calibrator(
        data["y_scaled"][masks["calibration"]],
        predict_quantiles(model, data, masks["calibration"]), ALPHA,
    )
    bundle = {
        "model": "boosters",
        "model_type": "lightgbm",
        "features": FEATURES,
        "anomaly_feature": ANOMALY_FEATURE,
        "quantiles": QUANTILES,
        "window_size": WINDOW_SIZE,
        "auxiliary_features": auxiliary_features(external_names),
        "external_features": external_names,
        "tabular_features": names,
        "boosters": entries,
        "model_search": {
            "objective": "Optuna TPE; minimum tune pinball loss (visitors, q=0.5)",
            "n_trials": n_trials,
            "best_params": best_params,
            "trials": trials,
        },
        "training": {"sample_count": int(training.sum())},
        "scaler": scaler,
        "calibrator": calibrator,
        **evaluation_metadata(data, masks),
    }
    with open(model_dir / "model_bundle.json", "w", encoding="utf-8") as file:
        json.dump(bundle, file, ensure_ascii=False, indent=2, allow_nan=False)
    print(f"LightGBM gespeichert: {model_dir}")
    print("Alarmregel und Modellvergleich: python -m src.benchmark")
    return bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--external", action="store_true")
    parser.add_argument("--trials", type=int, default=N_TRIALS)
    args = parser.parse_args()
    train(args.external, n_trials=args.trials)


if __name__ == "__main__":
    main()
