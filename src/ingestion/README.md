# Module 2 — Ingestion

Hourly fetch for Karachi: weather + AQI from Open-Meteo, ground-station AQI
from AQICN when a token is set.

## Run it

```bash
pip install -r requirements.txt
python -m src.ingestion.ingest
```

Run once an hour (GitHub Actions automation comes in Module 9).

## What it does

1. Fetches the Open-Meteo forecast API (temperature, humidity, precipitation
   mm + rain probability, wind speed/direction, UV index) and the Open-Meteo
   air-quality API (US AQI, PM2.5, PM10) for the next 48 hours.
2. Fetches the AQICN ground-station AQI for Karachi if `AQICN_TOKEN` is set
   in `.env` — see `.env.example`. Without a token the run still works and
   uses Open-Meteo AQI alone.
3. Time-aligns both sources on the hourly timestamp into one row per hour.
4. Fuses AQI: `aqi` is the Open-Meteo hourly series, `aqi_aqicn` is the
   ground reading for the current hour, `aqi_fused` is their mean where both
   exist.
5. Fills missing values with forward-fill then back-fill, and reports how
   many values were filled.
6. Adds features: `hour`, `day_of_week`, `month`, 6-hour rolling means for
   temperature/humidity/wind/AQI, 1-hour temperature change, 6-hour
   precipitation sum.
7. Saves the raw API replies to `data/raw/` and appends the cleaned rows to
   `data/processed/hourly_features.csv`, deduped on timestamp.

## Known gaps (found while testing the sources)

- UV index and rain probability only come from the forecast API — the
  archive API has neither. Live hourly collection is how that history gets
  built, which is why this script runs every hour from the start.
