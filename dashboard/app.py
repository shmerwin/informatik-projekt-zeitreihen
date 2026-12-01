"""Live-Dashboard für die Passantenfrequenzen in Bad Nauheim.

Start aus dem Projektordner: ``streamlit run dashboard/app.py``
"""

import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.live import (  # noqa: E402
    SAVED_MODELS, anomaly_table, available_models, benchmark_summary,
    fetch_recent_records, live_external_features, model_sensors, prepare_frame,
    score_model,
)


MODEL_LABELS = {
    "forecaster": "LSTM-Forecaster (24h)",
    "transformer": "Transformer (24h)",
    "forecaster_168h": "LSTM-Forecaster (168h)",
    "transformer_168h": "Transformer (168h)",
    "forecaster_168h_ext": "LSTM (168h) + Wetter/Feiertage",
    "transformer_168h_ext": "Transformer (168h) + Wetter/Feiertage",
    "lightgbm": "LightGBM",
    "lightgbm_ext": "LightGBM + Wetter/Feiertage",
    "chronos": "Chronos-Bolt (zero-shot)",
    "forecaster_kombi": "LSTM + CUSUM",
    "lightgbm_ext_kombi": "LightGBM + Wetter + CUSUM",
    "seasonal": "Saisonale t-24-Baseline",
}

st.set_page_config(page_title="Passantenfrequenz Bad Nauheim", layout="wide")


@st.cache_data(ttl=900, show_spinner="Lade aktuelle Daten der Stadt-API …")
def load_live(days):
    records, since, until = fetch_recent_records(days)
    return prepare_frame(records, model_sensors(available_models())), since, until


@st.cache_data(ttl=900, show_spinner="Lade Wetter und Kalender …")
def load_external(start, end, past_days):
    index = pd.date_range(start, end, freq="1h")
    return live_external_features(index, past_days)


@st.cache_data(ttl=900, show_spinner="Bewerte die Stunden mit den Modellen …")
def run_models(names, frame, external):
    results, errors = [], {}
    for name in names:
        try:
            results.append(score_model(name, frame, external))
        except Exception as error:  # einzelnes Modell darf das Dashboard nicht stoppen
            errors[name] = str(error)
    return (pd.concat(results, ignore_index=True) if results else None), errors


def sensor_chart(sensor_results, shown_from, band_model):
    """Messwerte, Prognoseband eines Modells und Alarme aller Modelle."""
    base = sensor_results[sensor_results["time"] >= shown_from]
    reference = base.drop_duplicates("time")
    x = alt.X("time:T", title="Zeit (UTC)")
    layers = []
    band = base[base["model"] == band_model]
    if "lower" in band and band["lower"].notna().any():
        label = MODEL_LABELS.get(band_model, band_model)
        layers.append(alt.Chart(band.dropna(subset=["lower"])).mark_area(
            opacity=0.25, color="#9ecae1",
        ).encode(
            x=x, y="lower:Q", y2="upper:Q",
            tooltip=[alt.Tooltip("lower:Q", format=".0f", title=f"untere Grenze ({label})"),
                     alt.Tooltip("upper:Q", format=".0f", title="obere Grenze")],
        ))
    layers.append(alt.Chart(reference).mark_line(color="#222222", strokeWidth=1.4).encode(
        x=x, y=alt.Y("visitors:Q", title="Besucher pro Stunde"),
        tooltip=["time:T", "visitors:Q"],
    ))
    alarms = base[base["alarm"]].assign(
        label=lambda frame: frame["model"].map(lambda name: MODEL_LABELS.get(name, name))
    )
    if not alarms.empty:
        layers.append(alt.Chart(alarms).mark_point(
            size=110, filled=True, opacity=0.9, stroke="white", strokeWidth=0.8,
        ).encode(
            x=x, y="visitors:Q",
            color=alt.Color("label:N", title="Alarm von", scale=alt.Scale(scheme="set1")),
            shape=alt.Shape("label:N", title="Alarm von"),
            tooltip=["label:N", "time:T", "visitors:Q", alt.Tooltip("score:Q", format=".2f")],
        ))
    return alt.layer(*layers).properties(height=380).interactive()


st.title("Passantenfrequenz Bad Nauheim – Live-Anomalien")
st.caption(
    "Daten: Smart-City-Cockpit Bad Nauheim (stündlich). Markiert sind Stunden, "
    "die die im Benchmark kalibrierte Alarmregel des jeweiligen Modells auslösen. "
    "Es handelt sich um statistische Kandidaten, nicht um bestätigte Ereignisse."
)

models = available_models()
if not models:
    st.error("Keine kalibrierten Modelle gefunden. Zuerst `python -m src.benchmark` ausführen.")
    st.stop()

with st.sidebar:
    st.header("Einstellungen")
    days = st.slider("Angezeigte Tage", 2, 21, 7)
    default = [
        name for name in ["forecaster_168h", "transformer_168h_ext", "lightgbm_ext"]
        if name in models
    ]
    chosen = st.multiselect(
        "Modelle", models, default=default or models[:1],
        format_func=lambda name: MODEL_LABELS.get(name, name),
    )
    if st.button("Daten neu laden"):
        st.cache_data.clear()

overview, comparison = st.tabs(["Zeitreihen", "Modellvergleich (Benchmark)"])

with overview:
    try:
        frame, since, until = load_live(days)
    except Exception as error:
        st.error(f"Die Stadt-API ist gerade nicht erreichbar: {error}")
        st.stop()
    external = None
    if any("ext" in name for name in chosen):
        try:
            external = load_external(
                frame["timestamp"].min(), frame["timestamp"].max(), days + 9
            )
        except Exception as error:
            st.warning(f"Wetterdaten nicht verfügbar, Modelle mit Wetter entfallen: {error}")
    results, errors = run_models(tuple(chosen), frame, external)
    for name, message in errors.items():
        st.warning(f"{MODEL_LABELS.get(name, name)}: {message}")
    if results is None:
        st.stop()

    shown_from = pd.Timestamp(until) - pd.Timedelta(days=days)
    recent = results[results["time"] >= shown_from]
    alarm_counts = recent[recent["alarm"]].groupby("sensor").size()
    sensors = sorted(recent["sensor"].unique())
    left, right = st.columns([2, 1])
    with left:
        sensor = st.selectbox(
            "Sensor", sensors,
            index=sensors.index(alarm_counts.idxmax()) if len(alarm_counts) else 0,
            format_func=lambda name: f"{name} ({int(alarm_counts.get(name, 0))} Alarmstunden)",
        )
    with right:
        st.metric("Letzte Messung (UTC)", f"{frame['timestamp'].max():%d.%m. %H:%M}")
        st.metric("Sensoren mit Alarm", f"{len(alarm_counts)} von {len(sensors)}")

    st.altair_chart(
        sensor_chart(results[results["sensor"] == sensor], shown_from, chosen[0]),
        use_container_width=True,
    )
    st.caption(
        f"Schwarz: gemessene Besucher. Blaues Band: kalibriertes Prognoseintervall von "
        f"{MODEL_LABELS.get(chosen[0], chosen[0])}. Punkte: Alarmstunden je Modell."
    )
    st.subheader("Alarmereignisse im Zeitraum")
    events = anomaly_table(recent)
    events["model"] = events["model"].map(lambda name: MODEL_LABELS.get(name, name))
    st.dataframe(events, use_container_width=True, hide_index=True)

with comparison:
    summary = benchmark_summary()
    if summary is None:
        st.info("Noch kein Benchmark gespeichert.")
    else:
        st.markdown(
            "Synthetischer Benchmark auf dem Testzeitraum (Juni 2026): mittlere "
            "Ereignis-F1 je Anomaliestärke, Average Precision und ROC-AUC des "
            "rohen Scores sowie zusätzliche Fehlalarme unter Zählrauschen."
        )
        table = summary.copy()
        table["model"] = table["model"].map(lambda name: MODEL_LABELS.get(name, name))
        st.dataframe(table.round(3), use_container_width=True, hide_index=True)
        curves = SAVED_MODELS / "benchmark" / "roc_pr_comparison.png"
        if curves.exists():
            st.image(str(curves), caption="ROC- und PR-Kurven, starke Anomalien")
