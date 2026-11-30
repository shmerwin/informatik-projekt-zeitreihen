"""Gemeinsame Datenlogik und Hilfsfunktionen der Zeitreihenmodelle."""

import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from ..data_config import (
    CALIBRATION_END_UTC, DATA_END_UTC, TRAIN_END_UTC, TUNE_END_UTC,
)


ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "processed" / "cleaned_sensordata.json"
MODEL_DIR = ROOT / "saved_models" / "forecaster"
FEATURES = ["visitors", "avgDuration"]
ANOMALY_FEATURE = "visitors"
WINDOW_SIZE = 24
WEEKLY_LAG = 168
# Unterstützte Kontextlängen: ein Tag (Standard) oder eine volle Woche.
WINDOW_SIZES = (24, 168)
QUANTILES = [0.1, 0.5, 0.9]
AUXILIARY_FEATURES = [
    "hour_sin", "hour_cos", "weekday_sin", "weekday_cos", "weekend",
    "visitors_t_minus_168", "avgDuration_t_minus_168",
    "t_minus_168_observed", "visitors_history_mean",
    "avgDuration_history_mean", "visitors_history_std",
    "avgDuration_history_std",
]
# Position, ab der die Kontextstatistik im future-Vektor steht. Externe
# Merkmale werden davor eingefügt, damit alte Modelle unverändert bleiben.
_STATISTICS_START = 8


def auxiliary_features(external=()):
    """Merkmalsnamen des future-Vektors, optional mit externen Merkmalen."""
    return (
        AUXILIARY_FEATURES[:_STATISTICS_START] + list(external)
        + AUXILIARY_FEATURES[_STATISTICS_START:]
    )
TRAIN_END = pd.Timestamp(TRAIN_END_UTC)
TUNE_END = pd.Timestamp(TUNE_END_UTC)
CALIBRATION_END = pd.Timestamp(CALIBRATION_END_UTC)
DATA_END = pd.Timestamp(DATA_END_UTC)
ALPHA = 0.01
SEED = 42


def candidates_from(model_dir):
    """Übernimmt die gewählte Architektur eines trainierten Modells.

    Für Ablationen (anderes Fenster, zusätzliche Merkmale) bleibt so die
    Architektur fest; nur die Epochenzahl wird erneut per Early Stopping auf
    dem Tune-Zeitraum bestimmt.
    """
    with open(Path(model_dir) / "model_bundle.json", encoding="utf-8") as file:
        architecture = dict(json.load(file)["architecture"])
    architecture.pop("type", None)
    return [architecture]


def set_seed(seed=SEED):
    tf.keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()


def select_by_validation_loss(
    candidates, run, initial_epochs, max_epochs, reduction_factor=2,
):
    """Wählt per Successive Halving ausschließlich nach chronologischem Tune-Loss.

    ``run`` erhält ``(params, model, initial_epoch, target_epoch,
    early_stopping)``. Die Modellinstanz wird für überlebende Kandidaten
    wiederverwendet. Nach dem Halbieren laufen die besten zwei Kandidaten mit
    Early Stopping bis ``max_epochs``, bevor der Sieger bestimmt wird.
    """
    candidates = [dict(params) for params in candidates]
    if not candidates:
        raise ValueError("Modellsuche benötigt mindestens einen Kandidaten")
    if not 0 < initial_epochs <= max_epochs:
        raise ValueError("Epochenbudgets müssen 0 < initial <= max erfüllen")
    if reduction_factor < 2:
        raise ValueError("reduction_factor muss mindestens 2 sein")

    states = [{
        "number": number,
        "params": params,
        "model": None,
        "parameters": None,
        "training_losses": [],
        "losses": [],
        "stages": [],
        "pruned_after_round": None,
    } for number, params in enumerate(candidates, 1)]

    def train_stage(state, target_epoch, round_number, early_stopping=False):
        initial_epoch = len(state["losses"])
        history, model, parameters = run(
            dict(state["params"]), state["model"], initial_epoch,
            target_epoch, early_stopping,
        )
        training_values = np.asarray(history.history.get("loss", []), float)
        values = np.asarray(history.history.get("val_loss", []), float)
        if (
            not len(values)
            or len(training_values) != len(values)
            or not np.isfinite(training_values).all()
            or not np.isfinite(values).all()
        ):
            raise ValueError(
                f"Kandidat {state['number']} benötigt gleich viele endliche "
                "loss- und val_loss-Werte"
            )
        if not early_stopping and len(values) != target_epoch - initial_epoch:
            raise ValueError(
                f"Kandidat {state['number']} hat sein Halving-Budget nicht erfüllt"
            )
        parameters = int(parameters)
        if state["parameters"] not in (None, parameters):
            raise ValueError("Parameterzahl eines warm gestarteten Modells änderte sich")
        state["model"], state["parameters"] = model, parameters
        state["training_losses"].extend(training_values.tolist())
        state["losses"].extend(values.tolist())
        best = int(np.argmin(state["losses"]))
        stage_best = int(np.argmin(values))
        state["stages"].append({
            "round": round_number,
            "phase": "final" if early_stopping else "halving",
            "initial_epoch": initial_epoch,
            "target_epoch": target_epoch,
            "epochs_run": len(values),
            "cumulative_epochs": len(state["losses"]),
            "best_epoch": best + 1,
            "val_loss": float(state["losses"][best]),
            "stage_val_loss": float(values[stage_best]),
            "last_val_loss": float(values[-1]),
        })
        print(
            f"Kandidat {state['number']}/{len(states)} bis Epoche "
            f"{len(state['losses'])}: Tune-Loss {state['losses'][best]:.6f}"
        )

    active = states[:]
    target_epoch = min(initial_epochs, max_epochs)
    round_number = 1
    while len(active) > 2:
        for state in active:
            train_stage(state, target_epoch, round_number)
        ranked = sorted(active, key=lambda state: (
            min(state["losses"]), state["parameters"], state["number"],
        ))
        keep = max(
            2, (len(ranked) + reduction_factor - 1) // reduction_factor
        )
        for rank, state in enumerate(ranked, 1):
            survived = rank <= keep
            state["stages"][-1].update({"rank": rank, "survived": survived})
            if not survived:
                state["pruned_after_round"] = round_number
                state["model"] = None
        active = ranked[:keep]
        round_number += 1
        target_epoch = min(max_epochs, target_epoch * reduction_factor)

    for state in active:
        if len(state["losses"]) < max_epochs:
            train_stage(state, max_epochs, round_number, early_stopping=True)
    finalists = sorted(active, key=lambda state: (
        min(state["losses"]), state["parameters"], state["number"],
    ))
    winner = finalists[0]
    for rank, state in enumerate(finalists, 1):
        survived = rank == 1
        state["stages"][-1].update({"rank": rank, "survived": survived})
        if not survived:
            state["pruned_after_round"] = round_number
            state["model"] = None

    trials = []
    for state in states:
        best = int(np.argmin(state["losses"]))
        trials.append({
            "candidate": state["number"],
            "params": state["params"],
            "best_epoch": best + 1,
            "epochs_run": len(state["losses"]),
            "val_loss": float(state["losses"][best]),
            "parameters": state["parameters"],
            "status": "selected" if state is winner else "pruned",
            "pruned_after_round": state["pruned_after_round"],
            "stages": state["stages"],
        })
        state["model"] = None
    selected = dict(next(
        trial for trial in trials if trial["status"] == "selected"
    ))
    selected["history"] = {
        "loss": [float(value) for value in winner["training_losses"]],
        "val_loss": [float(value) for value in winner["losses"]],
    }
    return selected, trials


def calibration_context_quality(data, mask):
    """Beschreibt, wie stark die ausgewählten 24h-Kontexte imputiert sind."""
    values = np.asarray(data["imputed_fraction"])[mask]
    if not len(values):
        raise ValueError("Keine Kontexte vorhanden")
    affected = values > 0.5
    rate = float(affected.mean())
    return {
        "sample_count": len(values),
        "mean_imputed_fraction": float(values.mean()),
        "median_imputed_fraction": float(np.median(values)),
        "more_than_half_imputed_count": int(affected.sum()),
        "more_than_half_imputed_fraction": rate,
        "warning": (
            "Mehr als die Hälfte der Kontexte besteht überwiegend "
            "aus imputierten Stunden; dieser Abschnitt ist nur eingeschränkt "
            "belastbar."
            if rate > 0.5 else None
        ),
    }


def evaluation_metadata(data, masks):
    context_quality = {
        name: calibration_context_quality(data, masks[name])
        for name in ["train", "tune", "calibration", "test"]
    }
    times = pd.to_datetime(data["time"], utc=True)
    return {
        "data_period": {
            "first_target": str(times.min()),
            "last_target": str(times.max()),
        },
        "splits": {
            "train_end": str(TRAIN_END), "tune_end": str(TUNE_END),
            "calibration_end": str(CALIBRATION_END),
        },
        "sample_counts": {name: int(mask.sum()) for name, mask in masks.items()},
        "calibration_context_quality": context_quality["calibration"],
        "context_quality_by_split": context_quality,
        "evaluation_limitation": (
            f"Chronologischer Holdout ab {CALIBRATION_END.date()}; keine "
            "räumlich unabhängige externe Datenquelle."
        ),
    }


def load_data(path=DATA_PATH, min_train_points=72):
    with open(path, encoding="utf-8") as datei:
        df = pd.DataFrame(json.load(datei)["sensordata"])
    pflicht = {"timestamp", "name", "is_imputed", *FEATURES}
    if not pflicht.issubset(df.columns):
        raise ValueError(f"Fehlende Spalten: {sorted(pflicht - set(df.columns))}")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    if (df["timestamp"] >= DATA_END).any():
        last = df.loc[df["timestamp"] >= DATA_END, "timestamp"].max()
        raise ValueError(
            f"Modelldaten enthalten mit {last} Werte am oder nach dem "
            f"exklusiven Datenende {DATA_END}."
        )
    df["is_imputed"] = df["is_imputed"].astype(bool)
    if df.duplicated(["name", "timestamp"]).any():
        raise ValueError("Doppelte Sensorstunden nach dem Preprocessing")
    if not np.isfinite(df[FEATURES].to_numpy(float)).all():
        raise ValueError("NaN oder unendliche Modellwerte gefunden")

    if min_train_points is not None:
        # Sehr kurze Reihen liefern nicht einmal drei unabhängige Tageszyklen.
        train = df[(df["timestamp"] < TRAIN_END) & ~df["is_imputed"]]
        genug = train.groupby("name").size()
        sensoren = genug[genug >= min_train_points].index
        df = df[df["name"].isin(sensoren)]
    return df.sort_values(["name", "timestamp"]).reset_index(drop=True)


def model_dir_for_window(base_dir, window_size, external=False):
    """Der 24h-Standard behält seinen Ordner, Varianten bekommen einen eigenen.

    Beispiele: ``forecaster``, ``forecaster_168h``, ``forecaster_ext``,
    ``forecaster_168h_ext``.
    """
    base_dir = Path(base_dir)
    name = base_dir.name
    if window_size != WINDOW_SIZE:
        name += f"_{window_size}h"
    if external:
        name += "_ext"
    return base_dir.with_name(name)


def check_window_size(window_size):
    if window_size not in WINDOW_SIZES:
        raise ValueError(
            f"window_size={window_size!r} nicht unterstützt, erlaubt: {WINDOW_SIZES}"
        )
    return int(window_size)


def external_for_bundle(bundle):
    """Lädt die externen Merkmale, die ein Modell beim Training gesehen hat."""
    names = bundle.get("external_features") or []
    if not names:
        return None
    from ..external_features import load_external_features
    return load_external_features()[names]


def windows_for_bundle(df, bundle, external=None):
    """Erzeugt die Fenster genau so, wie das gespeicherte Modell sie erwartet.

    ``external`` ersetzt die zwischengespeicherten Trainingsmerkmale, etwa im
    Live-Betrieb mit aktuellem Wetter.
    """
    if external is None:
        external = external_for_bundle(bundle)
    elif bundle.get("external_features"):
        external = external[bundle["external_features"]]
    else:
        external = None
    return make_windows(
        df, bundle["scaler"], bundle.get("window_size", WINDOW_SIZE), external
    )


def load_forecast_model(model_dir, bundle):
    """Lädt Keras-, LightGBM- oder Chronos-Modelle mit gleicher predict-API."""
    model_dir = Path(model_dir)
    model_type = bundle.get("model_type", "keras")
    if model_type == "lightgbm":
        from ..lightgbm_model import LightGBMForecaster
        return LightGBMForecaster.load(model_dir, bundle)
    if model_type == "chronos":
        from ..chronos_model import ChronosForecaster
        return ChronosForecaster.load(model_dir, bundle)
    return keras.models.load_model(model_dir / bundle["model"], compile=False)


def validate_bundle_data(bundle, data, masks, require_auxiliary=False):
    """Lehnt Modell-Bundles ab, die nicht zum aktuellen Datensatz passen."""
    errors = []
    if bundle.get("features") != FEATURES:
        errors.append(f"features={bundle.get('features')!r} statt {FEATURES!r}")
    expected_window = (
        data["history"].shape[1] if "history" in data else WINDOW_SIZE
    )
    if bundle.get("window_size") != expected_window:
        errors.append(
            f"window_size={bundle.get('window_size')!r} statt {expected_window}"
        )
    if (
        require_auxiliary
        and bundle.get("auxiliary_features")
        != auxiliary_features(bundle.get("external_features") or [])
    ):
        errors.append("auxiliary_features passen nicht zur aktuellen Fensterlogik")

    expected_splits = {
        "train_end": TRAIN_END,
        "tune_end": TUNE_END,
        "calibration_end": CALIBRATION_END,
    }
    stored_splits = bundle.get("splits", {})
    for name, expected in expected_splits.items():
        stored = pd.to_datetime(
            stored_splits.get(name), utc=True, errors="coerce"
        )
        if pd.isna(stored) or stored != expected:
            errors.append(
                f"splits.{name}={stored_splits.get(name)!r} statt {expected}"
            )

    times = pd.to_datetime(data["time"], utc=True)
    stored_last = pd.to_datetime(
        bundle.get("data_period", {}).get("last_target"),
        utc=True, errors="coerce",
    )
    actual_last = times.max() if len(times) else pd.NaT
    if pd.isna(stored_last) or stored_last != actual_last:
        errors.append(
            f"data_period.last_target={bundle.get('data_period', {}).get('last_target')!r} "
            f"statt {actual_last}"
        )

    actual_counts = {
        name: int(np.asarray(mask).sum()) for name, mask in masks.items()
    }
    if bundle.get("sample_counts") != actual_counts:
        errors.append(
            f"sample_counts={bundle.get('sample_counts')!r} statt {actual_counts!r}"
        )
    if errors:
        raise ValueError("Inkompatibles Modell-Bundle:\n- " + "\n- ".join(errors))


def fit_scaler(df):
    """Robuste Log-Skalierung, nur auf gemessenen Trainingswerten gefittet."""
    sensoren = sorted(df["name"].unique())
    median = np.zeros((len(sensoren), len(FEATURES)))
    scale = np.zeros_like(median)
    train = df[(df["timestamp"] < TRAIN_END) & ~df["is_imputed"]]
    for i, sensor in enumerate(sensoren):
        werte = np.log1p(train.loc[train["name"] == sensor, FEATURES].to_numpy(float))
        median[i] = np.median(werte, axis=0)
        iqr = np.quantile(werte, 0.75, axis=0) - np.quantile(werte, 0.25, axis=0)
        scale[i] = np.maximum(iqr, 0.05)
    return {"sensors": sensoren, "median": median.tolist(), "scale": scale.tolist()}


def scale_values(values, sensor_ids, scaler):
    median = np.asarray(scaler["median"])[np.asarray(sensor_ids).reshape(-1)]
    scale = np.asarray(scaler["scale"])[np.asarray(sensor_ids).reshape(-1)]
    return ((np.log1p(values) - median) / scale).astype("float32")


def inverse_values(values, sensor_ids, scaler):
    median = np.asarray(scaler["median"])[np.asarray(sensor_ids).reshape(-1)]
    scale = np.asarray(scaler["scale"])[np.asarray(sensor_ids).reshape(-1)]
    if np.asarray(values).ndim == 3:
        median, scale = median[:, :, None], scale[:, :, None]
    return np.maximum(np.expm1(np.asarray(values) * scale + median), 0)


def _calendar(times):
    lokal = pd.DatetimeIndex(times).tz_convert("Europe/Berlin")
    stunde = lokal.hour.to_numpy(float)
    wochentag = lokal.dayofweek.to_numpy(float)
    return np.column_stack([
        np.sin(2 * np.pi * stunde / 24), np.cos(2 * np.pi * stunde / 24),
        np.sin(2 * np.pi * wochentag / 7), np.cos(2 * np.pi * wochentag / 7),
        wochentag >= 5,
    ]).astype("float32")


def make_windows(df, scaler, window_size=WINDOW_SIZE, external=None):
    """Erzeugt Kontextfenster samt Kalender, Sensor-ID und Imputationsmaske.

    ``window_size`` ist die Zahl der Kontextstunden (24 oder 168). Die
    saisonale t-24-Referenz und der Wochenlag t-168 bleiben davon unabhängig.
    ``external`` ist optional eine stündliche Tabelle (UTC-Index) mit Merkmalen,
    die zur Zielstunde bekannt sind, etwa Wetter oder Feiertage.
    """
    window_size = check_window_size(window_size)
    daten = {name: [] for name in [
        "history", "future", "sensor_id", "y_scaled", "y_raw", "observed",
        "time", "sensor", "seasonal", "seasonal_observed", "imputed_fraction",
    ]}
    sensor_id = {name: i for i, name in enumerate(scaler["sensors"])}

    for sensor, gruppe in df.groupby("name", sort=False):
        gruppe = gruppe.sort_values("timestamp").reset_index(drop=True)
        sid = sensor_id[sensor]
        roh = gruppe[FEATURES].to_numpy(float)
        skaliert = scale_values(roh, np.full(len(gruppe), sid), scaler)
        beobachtet = ~gruppe["is_imputed"].to_numpy(bool)
        zeiten = pd.DatetimeIndex(gruppe["timestamp"])
        kalender = _calendar(zeiten)
        dynamisch = np.column_stack([skaliert, beobachtet.astype(float), kalender])
        if external is None:
            extern = np.zeros((len(gruppe), 0))
        else:
            extern = external.reindex(zeiten).to_numpy(float)
            if not np.isfinite(extern).all():
                raise ValueError(f"Externe Merkmale fehlen für {sensor}")

        for i in range(window_size, len(gruppe)):
            ausschnitt = zeiten[i - window_size:i + 1]
            if not np.all((ausschnitt[1:] - ausschnitt[:-1]) == pd.Timedelta(hours=1)):
                continue
            history = skaliert[i - window_size:i]
            if i >= WEEKLY_LAG and (
                zeiten[i] - zeiten[i - WEEKLY_LAG]
                == pd.Timedelta(hours=WEEKLY_LAG)
            ):
                weekly = skaliert[i - WEEKLY_LAG]
                weekly_observed = beobachtet[i - WEEKLY_LAG]
            else:
                weekly = np.zeros(len(FEATURES))
                weekly_observed = False
            daten["history"].append(dynamisch[i - window_size:i])
            daten["future"].append(np.concatenate([
                kalender[i], weekly, [weekly_observed], extern[i],
                history.mean(axis=0), history.std(axis=0),
            ]))
            daten["sensor_id"].append([sid])
            daten["y_scaled"].append(skaliert[i])
            daten["y_raw"].append(roh[i])
            daten["observed"].append(beobachtet[i])
            daten["time"].append(zeiten[i].to_datetime64())
            daten["sensor"].append(sensor)
            daten["seasonal"].append(roh[i - 24])
            daten["seasonal_observed"].append(beobachtet[i - 24])
            daten["imputed_fraction"].append(1 - beobachtet[i - window_size:i].mean())

    arrays = {
        "history": np.asarray(daten["history"], dtype="float32"),
        "future": np.asarray(daten["future"], dtype="float32"),
        "sensor_id": np.asarray(daten["sensor_id"], dtype="int32"),
        "y_scaled": np.asarray(daten["y_scaled"], dtype="float32"),
        "y_raw": np.asarray(daten["y_raw"], dtype=float),
        "observed": np.asarray(daten["observed"], dtype=bool),
        "time": np.asarray(daten["time"], dtype="datetime64[us]"),
        "sensor": np.asarray(daten["sensor"], dtype=object),
        "seasonal": np.asarray(daten["seasonal"], dtype=float),
        "seasonal_observed": np.asarray(daten["seasonal_observed"], dtype=bool),
        "imputed_fraction": np.asarray(daten["imputed_fraction"], dtype=float),
    }
    return arrays


def add_masking_noise(x, max_hours=4, seed=SEED):
    """Verdeckt Messwerte und Maske; weitere Kanäle bleiben erhalten."""
    noisy = x.copy()
    rng = np.random.default_rng(seed)
    for number, window in enumerate(noisy):
        length = int(rng.integers(1, max_hours + 1))
        starts = [
            i for i in range(x.shape[1] - length + 1)
            if x[number, i:i + length, 2].all()
        ]
        if starts:
            start = int(rng.choice(starts))
            window[start:start + length, :2] = 0
            window[start:start + length, 2] = 0
    return noisy


def model_inputs(data, mask=None, max_mask_hours=0):
    mask = slice(None) if mask is None else mask
    inputs = {
        name: data[name][mask] for name in ["history", "future", "sensor_id"]
    }
    if max_mask_hours:
        inputs["history"] = add_masking_noise(
            inputs["history"], max_mask_hours
        )
        inputs["future"] = inputs["future"].copy()
        values = inputs["history"][:, :, :2]
        inputs["future"][:, -4:-2] = values.mean(axis=1)
        inputs["future"][:, -2:] = values.std(axis=1)
    return inputs


def split_masks(data):
    zeit = pd.to_datetime(data["time"], utc=True)
    gemessen = data["observed"]
    return {
        "train": np.asarray((zeit < TRAIN_END) & gemessen),
        "tune": np.asarray((zeit >= TRAIN_END) & (zeit < TUNE_END) & gemessen),
        "calibration": np.asarray(
            (zeit >= TUNE_END) & (zeit < CALIBRATION_END) & gemessen
        ),
        "test": np.asarray((zeit >= CALIBRATION_END) & gemessen),
        "test_all": np.asarray(zeit >= CALIBRATION_END),
    }


@keras.utils.register_keras_serializable(package="forecaster")
class QuantileLoss(keras.losses.Loss):
    """Pinball-Loss für unteres, mittleres und oberes Prognosequantil."""
    def call(self, y_true, y_pred):
        fehler = tf.expand_dims(y_true, -1) - y_pred
        q = tf.constant(QUANTILES, dtype=y_pred.dtype)
        return tf.reduce_mean(tf.maximum(q * fehler, (q - 1) * fehler), axis=(-2, -1))


def build_model(
    n_sensors, history_channels, params, window_size=WINDOW_SIZE,
    future_size=len(AUXILIARY_FEATURES),
):
    history = keras.Input((window_size, history_channels), name="history")
    future = keras.Input((future_size,), name="future")
    sid = keras.Input((1,), dtype="int32", name="sensor_id")
    x = layers.LSTM(params["units"], dropout=params["dropout"])(history)
    sensor = layers.Flatten()(layers.Embedding(n_sensors, params["embedding"])(sid))
    x = layers.Concatenate()([x, sensor, future])
    x = layers.Dense(params["dense"], activation="swish")(x)
    x = layers.Dropout(params["dropout"])(x)
    output = layers.Reshape((len(FEATURES), len(QUANTILES)))(
        layers.Dense(len(FEATURES) * len(QUANTILES))(x)
    )
    model = keras.Model({"history": history, "future": future, "sensor_id": sid}, output)
    model.compile(keras.optimizers.Adam(params["lr"], clipnorm=1), QuantileLoss())
    return model


def predict_quantiles(model, data, mask=None):
    return np.sort(model.predict(
        model_inputs(data, mask), batch_size=512, verbose=0
    ), axis=-1)


def fit_calibrator(actual, prediction, alpha=ALPHA):
    """Kalibriert den Alarm auf die Besucherfrequenz."""
    breite = prediction[..., -1] - prediction[..., 0]
    minimum = np.maximum(np.quantile(breite, 0.1, axis=0), 0.05)
    feature_score = np.maximum(
        prediction[..., 0] - actual, actual - prediction[..., -1]
    ) / np.maximum(breite, minimum)
    target = FEATURES.index(ANOMALY_FEATURE)
    scores = np.sort(feature_score[:, target])
    rang = min(len(scores), int(np.ceil((len(scores) + 1) * (1 - alpha))))
    feature_thresholds = []
    for values in feature_score.T:
        values = np.sort(values)
        feature_thresholds.append(float(values[rang - 1]))
    return {
        "alpha": alpha, "threshold": float(scores[rang - 1]),
        "target_feature": ANOMALY_FEATURE,
        "feature_thresholds": feature_thresholds,
        "minimum_width": minimum.tolist(), "scores": scores.tolist(),
    }


def anomaly_scores(actual, prediction, calibrator):
    minimum = np.asarray(calibrator["minimum_width"])
    breite = np.maximum(prediction[..., -1] - prediction[..., 0], minimum)
    feature = np.maximum(
        prediction[..., 0] - actual, actual - prediction[..., -1]
    ) / breite
    target = FEATURES.index(calibrator.get("target_feature", ANOMALY_FEATURE))
    score = feature[:, target]
    kalibrierung = np.asarray(calibrator["scores"])
    p = (len(kalibrierung) - np.searchsorted(kalibrierung, score) + 1) / (
        len(kalibrierung) + 1
    )
    return feature, score, p


def conformal_bounds(prediction, calibrator):
    minimum = np.asarray(calibrator["minimum_width"])
    breite = np.maximum(prediction[..., -1] - prediction[..., 0], minimum)
    thresholds = calibrator.get("feature_thresholds", calibrator["threshold"])
    abstand = np.asarray(thresholds) * breite
    return prediction[..., 0] - abstand, prediction[..., -1] + abstand
