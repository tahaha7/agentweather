# AgentWeather

I built this to forecast weather and air quality for Karachi, 24 hours ahead. It is my project for the 10Pearls SHINE internship (Cohort 10, Data Science track).

## What it does

It forecasts six metrics for Karachi:

| Metric | Unit |
| --- | --- |
| Air Quality Index (AQI) | US AQI |
| Temperature | °C |
| Precipitation | mm + rain probability |
| Humidity | % |
| UV Index | index |
| Wind | speed (km/h) + direction (°) |

On top of the forecasts, four LangGraph agents (Forecast, Alert, Weather Report, Drift) raise alerts, write a news-style weather report and watch for drift. Ingestion runs every hour, training every day.

## How it works

```
Weather & AQI APIs  -->  Ingestion (hourly)  -->  Feature Store (Hopsworks)
                                                        |
                                              Training (daily + on drift)
                                                        |
                                              Model Registry (best model wins)
                                                        |
                              Forecast Agent --> Alert Agent --> Weather Report Agent
                                                        |
                                              Drift Agent --> retrain if needed
                                                        |
                                              Streamlit dashboard
```

## Data sources

- **Open-Meteo** — my primary source for both training history (archive + air-quality) and live hourly data (forecast + air-quality). Same provider for old and new rows, no key needed, covers all six metrics including UV index and rain probability.
- **OpenWeather** (One Call 3.0 + Air Pollution API) — backup only, used when Open-Meteo is down. Backup rows are marked in `source` and the outage goes in the drift log.
- **Hawanama (PAQI)** — ground-station AQI for Karachi, city average across its sensor network. AQICN's Karachi station went offline in March 2025, so the ground reading comes from Hawanama instead.

I mark every row with its `source` and an `anomaly_flag`. I never switch sources automatically: a short gap is forward-filled up to 3 hours, a longer one stays blank and flagged, and outages go in the drift log. The per-metric source table is in `src/ingestion/README.md`.

## Project structure

```
agentweather/
├── src/
│   ├── ingestion/     # hourly fetch, fuse, impute, feature building
│   ├── backfill/      # historical dataset + 24h-ahead targets
│   ├── eda/           # exploratory analysis of the four years of backfill
│   ├── features/      # 24h features + Hopsworks feature store upload
│   ├── training/      # model training and comparison
│   ├── registry/      # versioned model registry + evaluation
│   ├── explain/       # SHAP explanations for the registered models
│   ├── agents/        # LangGraph agents: forecast, alert, report, drift
│   └── dashboard/     # Streamlit app
├── notebooks/         # EDA and experiments
├── data/
│   ├── raw/           # raw API responses (not committed)
│   └── processed/     # cleaned features + targets (not committed)
├── .github/workflows/ # GitHub Actions: hourly ingestion, daily training
├── requirements.txt
└── README.md
```

## Build order

I built it module by module:

1. Repo setup
2. Ingestion script
3. Backfill — historical dataset
4. EDA
5. Features + Hopsworks feature store
6. Training pipeline (3 model families + naive baseline)
7. Model registry and evaluation
8. LangGraph agents
9. GitHub Actions automation
10. Streamlit dashboard (deployed)
11. Final report

## Setup

```bash
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your keys (OpenWeather key, Hopsworks key, Groq key) when each module needs them. Never commit `.env`.
