# Anomalieerkennung Bad Nauheim

[![CI](https://github.com/shmerwin/informatik-projekt-zeitreihen/actions/workflows/ci.yml/badge.svg)](https://github.com/shmerwin/informatik-projekt-zeitreihen/actions/workflows/ci.yml)

> **English summary.** Anomaly detection on hourly pedestrian counts from
> 30 city sensors in Bad Nauheim (Germany), fetched from the city's open
> smart-city API. Probabilistic forecasters (LSTM, Transformer, LightGBM,
> zero-shot Chronos-Bolt) predict the 10/50/90 % quantiles of the next hour;
> a conformally calibrated interval score plus a persistence rule raises
> alarms. All models are compared in one benchmark with synthetically injected
> anomalies (spikes, dips, level shifts, drifts, stuck sensors) at three
> strengths on a held-out month. A one-week context window and gradient
> boosting with lag/calendar features raised the event F1 on weak anomalies
> from 0.34 to 0.51; weather and holiday features help the Transformer but not
> consistently; CUSUM on the residuals did not help in this benchmark. A
> Streamlit dashboard scores live data from the city API.

Das Projekt untersucht auffällige Passantenfrequenzen mit einem
LSTM-Forecaster, einem Transformer, einem LSTM-Autoencoder und einer saisonalen
24-Stunden-Baseline. Nach Abgabe des Projektberichts kamen ein Wochenkontext,
Wetter- und Kalendermerkmale, LightGBM, das vortrainierte Zeitreihenmodell
Chronos-Bolt, CUSUM auf den Residuen und ein Live-Dashboard hinzu. Trainierte
Modelle, Benchmarkergebnisse und der fertige Projektbericht sind im Repository
enthalten. Die großen Roh- und Preprocessingdateien werden bei Bedarf über die
städtische API neu erzeugt.

![Live-Dashboard](dashboard/screenshot.png)

## Ergebnisse

Gemeinsamer synthetischer Benchmark auf dem Testzeitraum (Juni 2026): In
gemessene Besucherwerte werden Spitzen, Einbrüche, Niveauwechsel und Drifts
(Stärke 0,5/1,0/2,0 in robuster Log-Skala) sowie eingefrorene Sensoren
(`stuck_at`, 6 h) injiziert, je drei Zufallsstartwerte. Die Alarmregel jedes
Modells wird vorher getrennt auf dem Kalibrierungszeitraum gewählt
(höchstens 1 % Alarmstunden). Bewertet werden nur zusätzliche Alarme gegenüber
dem unveränderten Lauf.

| Modell | F1 schwach (0,5) | F1 mittel (1,0) | F1 stark (2,0) | F1 stuck_at | AP | ROC-AUC | Zusatzalarme Rauschen 0,15 |
|---|---:|---:|---:|---:|---:|---:|---:|
| LSTM-Forecaster (24h) | 0.274 | 0.770 | 0.919 | 0.706 | 0.201 | 0.916 | 0.11 % |
| Transformer (24h) | 0.344 | 0.823 | 0.897 | 0.533 | 0.212 | 0.916 | 0.21 % |
| LSTM-Forecaster (168h) | 0.437 | 0.798 | 0.904 | **0.824** | 0.276 | 0.911 | **0.08 %** |
| Transformer (168h) | 0.360 | 0.757 | 0.898 | 0.625 | 0.256 | 0.913 | 0.09 % |
| LSTM (168h) + Wetter/Feiertage | 0.459 | 0.813 | 0.894 | 0.667 | 0.281 | 0.910 | 0.18 % |
| Transformer (168h) + Wetter/Feiertage | 0.467 | 0.816 | 0.884 | 0.625 | **0.287** | **0.919** | 0.18 % |
| LightGBM | 0.449 | **0.861** | **0.961** | 0.400 | 0.235 | 0.893 | 0.38 % |
| LightGBM + Wetter/Feiertage | **0.507** | 0.854 | 0.943 | 0.471 | 0.233 | 0.894 | 0.44 % |
| Chronos-Bolt small (zero-shot) | 0.327 | 0.599 | 0.683 | 0.167 | 0.111 | 0.812 | 0.30 % |
| LSTM + CUSUM | 0.141 | 0.476 | 0.640 | 0.556 | 0.133 | 0.858 | 0.28 % |
| LSTM + CUSUM kombiniert | 0.128 | 0.720 | 0.902 | 0.500 | 0.192 | 0.896 | 0.08 % |
| LightGBM + Wetter + CUSUM | 0.241 | 0.594 | 0.759 | 0.476 | 0.207 | 0.873 | 0.22 % |
| LightGBM + Wetter + CUSUM kombiniert | 0.398 | 0.745 | 0.834 | 0.556 | 0.234 | 0.891 | 0.35 % |
| LSTM-Autoencoder | 0.029 | 0.242 | 0.728 | 0.353 | 0.048 | 0.802 | 0.17 % |
| Saisonale t-24-Baseline | 0.013 | 0.072 | 0.570 | 0.211 | 0.033 | 0.748 | 0.09 % |

F1 ist die Ereignis-F1 gemittelt über Spitze, Einbruch, Niveauwechsel und
Drift; AP und ROC-AUC bewerten den rohen Score über alle Typ-Stärke-Paare.
Die letzte Spalte zeigt zusätzliche Alarmstunden, wenn auf die Testdaten
mittelwerttreues Zählrauschen gelegt wird. Die Tabelle wird von
`python -m src.benchmark` als `saved_models/benchmark/summary.md` erzeugt.

Einordnung:

- **Wochenkontext** ist der robusteste Gewinn: Das LSTM mit 168 h statt 24 h
  verbessert schwache Anomalien (0,27 → 0,44), `stuck_at` und die AP, ohne mehr
  Fehlalarme zu erzeugen. Beide 168h-Modelle übernehmen die Architektur ihres
  24h-Gegenstücks, damit sich nur das Fenster ändert.
- **LightGBM** mit Lag- und Kalendermerkmalen (Optuna-Suche auf dem
  Tune-Zeitraum) ist bei schwachen bis starken Formanomalien am besten,
  aber schwach bei eingefrorenen Sensoren und anfälliger für Rauschen.
- **Wetter, Feiertage und Schulferien** helfen vor allem dem Transformer;
  beim LSTM verschlechtert sich `stuck_at`.
- **Chronos-Bolt** liefert ohne Training brauchbare, aber schwächere Ergebnisse,
  da es weder Kalender noch Sensoridentität noch die zweite Messgröße sieht.
- **CUSUM** verbessert im Benchmark nichts. Die injizierten Niveauwechsel und
  Drifts dauern nur 4 Stunden; für diesen Fall bringt die Akkumulation kaum
  zusätzliche Evidenz. Länger anhaltende Verschiebungen sind noch nicht
  Teil des Benchmarks.
- Es gibt kein Modell, das überall gewinnt. Die Ground Truth ist synthetisch
  (je Typ und Stärke 3 × 12–20 Ereignisse); kleine Unterschiede sind nicht
  belastbar. Die Werte sind keine Precision-, Recall- oder F1-Werte für
  unbekannte reale Ereignisse.

## Voraussetzungen und Installation

Das Projekt ist für Python 3.12 und die Versionen aus `requirements.txt`
vorgesehen.

Unter Windows:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Unter Linux oder WSL:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Optionale Zusätze:

| Datei | Wofür |
|---|---|
| `requirements-dev.txt` | `pytest` und `ruff` für Tests und Lint |
| `requirements-dashboard.txt` | Streamlit für das Live-Dashboard |
| `requirements-chronos.txt` | Chronos-Bolt; vorher PyTorch (CPU) installieren, siehe Datei |

Das Training funktioniert auf der CPU. Eine NVIDIA-GPU unter Linux oder WSL
kann die Trainingszeit verkürzen; ihre Einrichtung ist nicht projektspezifisch
und wird in der
[TensorFlow-Installationsanleitung](https://www.tensorflow.org/install/pip#linux)
beschrieben.

## Vollständiger Ablauf

### 1. Daten herunterladen und aufbereiten

```powershell
python -m src.download_data
python -m src.preprocessing
python -m src.external_features
```

Dabei entstehen:

- `data/raw/sensordata.json`: unveränderte API-Daten,
- `data/processed/cleaned_sensordata.json`: stündlich zusammengefasste und
  aufbereitete Sensordaten,
- `data/external/`: Wetter (Open-Meteo), Schulferien Hessen (OpenHolidays API);
  gesetzliche Feiertage kommen aus dem Paket `holidays`.

Diese Dateien sind nicht im Git-Repository enthalten. Der Standardzeitraum und
die zeitlichen Teilmengen stehen zentral in `src/data_config.py`. Abweichende
Abrufgrenzen können mit `--since` und `--until` an `src.download_data`
übergeben werden.

### 2. Modelle trainieren

```powershell
python -m src.forecaster.train
python -m src.transformer.train
python -m src.autoencoder.train
python -m src.seasonal_baseline
```

Varianten und Vergleichsmodelle:

```powershell
# Wochenkontext, Architektur vom 24h-Modell übernommen
python -m src.forecaster.train --window-size 168 --params-from saved_models/forecaster
python -m src.transformer.train --window-size 168 --params-from saved_models/transformer
# zusätzlich Wetter, Feiertage und Schulferien
python -m src.forecaster.train --window-size 168 --external --params-from saved_models/forecaster
# LightGBM mit Optuna, optional mit externen Merkmalen
python -m src.lightgbm_model
python -m src.lightgbm_model --external
# Chronos-Bolt zero-shot (nur Kalibrierung der Alarmschwelle)
python -m src.chronos_model
# CUSUM-Varianten aus einem trainierten Modell ableiten
python -m src.cusum --base forecaster
```

Die Ausgaben liegen in den gleichnamigen Unterordnern von `saved_models/`,
z. B. `forecaster_168h`, `transformer_168h_ext`, `lightgbm_ext`:

- `forecaster.keras` bzw. `transformer.keras`, `autoencoder.keras`,
- `model_bundle.json` mit Skalierung, Modellkonfiguration und Datenaufteilung,
- `training_history.png` für die neuronalen Modelle.

Die LightGBM-Booster (~70 MB) sind nicht eingecheckt; `python -m
src.lightgbm_model` erzeugt sie in wenigen Minuten neu.

Ein erneutes Training ersetzt das jeweilige Modell und entfernt die zuvor
kalibrierte Alarmregel aus dessen Bundle. Deshalb muss danach immer der
Benchmark erneut ausgeführt werden.

### 3. Alarmregeln kalibrieren und Modelle vergleichen

```powershell
python -m src.benchmark
python -m src.benchmark --models forecaster_168h lightgbm_ext
```

Der Benchmark verwendet synthetische Anomalien, wählt für jedes Verfahren die
Alarmregel und schreibt sie in dessen `model_bundle.json`. Mit `--models`
werden nur die genannten Modelle neu bewertet; die Gesamttabelle übernimmt die
gespeicherten Ergebnisse der übrigen. Erst danach dürfen Forecaster oder
Transformer erneut ausgewertet werden.

Die wichtigsten Benchmarkausgaben sind:

- `saved_models/benchmark/summary.md`: kompakte Vergleichstabelle (siehe oben),
- `saved_models/benchmark/model_comparison.csv`: Modellvergleich je Typ und Stärke,
- `saved_models/benchmark/model_comparison.json`: vollständiger Vergleich,
- `saved_models/benchmark/roc_pr_comparison.png`: ROC- und PR-Kurven,
- `saved_models/<modell>/injection_benchmark.csv`: Ergebnisse je
  Anomalietyp, Stärke und Zufallsstartwert.

Die synthetischen Kennzahlen prüfen die bekannten Injektionen. Sie sind keine
Precision-, Recall- oder F1-Werte für unbekannte reale Ereignisse.

### 4. Kandidaten im Testzeitraum erzeugen

```powershell
python -m src.forecaster.evaluate
python -m src.forecaster.evaluate --model-dir saved_models/transformer
```

Für LSTM und Transformer entstehen jeweils im Modellordner:

| Datei | Inhalt |
|---|---|
| `anomalies.csv` | Stundenweise Scores, Kandidaten und fehlende Messungen |
| `anomaly_events.csv` | Zusammenhängende Forecast- und Datenqualitätsereignisse |
| `evaluation_metrics.json` | Prognosemetriken, Schwellen und Ereigniszahlen |
| `anomalies_example.png` | Beispielausschnitt mit Prognoseintervall und Kandidaten |
| `event_review_template.csv` | Vorlage zur manuellen Prüfung der Ereignisse |
| `labels_template.csv` | Vorlage für manuelle Punktlabels |

Die Einträge sind statistische Kandidaten und ohne fachliche Prüfung keine
bestätigten realen Anomalien. Autoencoder und saisonale Baseline werden im
gemeinsamen synthetischen Benchmark verglichen, erzeugen aber keinen eigenen
Kandidatenexport für den nicht injizierten Testzeitraum.

### 5. Live-Dashboard

```powershell
python -m pip install -r requirements-dashboard.txt
streamlit run dashboard/app.py
```

Oder als Container:

```bash
docker build -t passanten-dashboard .
docker run -p 8501:8501 passanten-dashboard
```

Das Dashboard holt die letzten Tage direkt über die Stadt-API, bewertet jede
Stunde mit den gewählten Modellen und deren kalibrierter Alarmregel und zeigt
die Zeitreihe je Sensor mit Prognoseband, Alarmstunden und Ereignistabelle.
Ein zweiter Tab enthält den Benchmarkvergleich. Modelle mit Wetter bekommen
live das aktuelle Wetter über die Open-Meteo Forecast-API.

## Tests

```powershell
python -m pip install -r requirements-dev.txt
ruff check .
python -m pytest -q
```

Die Tests laufen ohne Datendownload mit kleinen synthetischen Daten und in der
CI bei jedem Pull Request, zusammen mit einem Build des Dashboard-Images.

## Datenanalyse und Berichtsgrafiken

```powershell
python analyse/analyse.py
python analyse/preprocessing_plots.py
```

`analyse.py` beschreibt die Rohdaten. `preprocessing_plots.py` erzeugt die im
Bericht verwendeten Daten- und Preprocessingabbildungen unter
`Dokumentation/Figures/`. Beide Befehle benötigen die zuvor erzeugten
Datendateien.

Der Bericht liegt unter `Dokumentation/thesis.pdf` und beschreibt den Stand
vor den oben genannten Erweiterungen. Mit einer LaTeX-Installation
einschließlich Biber lässt er sich neu bauen:

```powershell
cd Dokumentation
latexmk -pdf -interaction=nonstopmode -halt-on-error thesis.tex
```


## Datenquelle und Reproduzierbarkeit

Die Daten stammen aus dem
[Smart-City-Cockpit Bad Nauheim](https://smartes.bad-nauheim.de/#!/map/pedestrianFrequencyCQM).
Nach Angaben des Portals werden von Smartphones ausgesendete Funkfrequenzen
anonym erfasst; `visitors` ist daher ein Proxy und keine direkte
Personenzählung. Ein späterer API-Abruf kann historische Änderungen enthalten
und muss nicht bitgleich mit dem für die gespeicherten Modelle verwendeten
Abrufstand sein. Ein erneuter Abruf im Dezember 2026 stimmte für den Modellzeitraum exakt
mit den gespeicherten Bundles überein. Vor einer Weiterverwendung der
städtischen Daten ist außerdem deren Lizenzstatus zu klären.

Wetterdaten: [Open-Meteo](https://open-meteo.com/) (CC BY 4.0).
Schulferien: [OpenHolidays API](https://www.openholidaysapi.org/).
