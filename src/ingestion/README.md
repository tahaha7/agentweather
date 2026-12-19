# Module 2 — Ingestion

I fetch hourly weather + AQI for Karachi from Open-Meteo, and ground-station AQI from Hawanama. OpenWeather is only my backup.

## Run it

```bash
pip install -r requirements.txt
python -m src.ingestion.ingest
```

Run once an hour (GitHub Actions automation comes in Module 9). Open-Meteo needs no key. The OpenWeather backup key goes in `.env` as `OPENWEATHER_API_KEY` (copy `.env.example`).

## What it does

1. Fetches the Open-Meteo forecast API (temperature, humidity, precipitation mm + rain probability, wind speed/direction, UV index) and the Open-Meteo air-quality API (PM2.5, PM10).
2. Fetches the Hawanama ground-station AQI for Karachi (PAQI sensor network, city average). No key needed. AQICN's Karachi station went offline in March 2025, so I switched the ground reading to Hawanama.
3. Time-aligns everything on the hourly timestamp into one row per hour.
4. I convert PM2.5 to US AQI with the EPA breakpoints for the `aqi` column. `aqi_aqicn` is the separate Hawanama ground reading for the current hour. I used to average the two into `aqi_fused`; I stopped, because that mixes two sources into one number. The column is still there for the feature store schema, but new rows leave it blank and nothing trains on it. `aqi_owm` is OpenWeather's own 1–5 scale, so Open-Meteo rows leave it blank too.
5. Marks every row with its `source` and an `anomaly_flag`. A short gap is forward-filled from values I already have, up to 3 hours. I do not back-fill. Anything still missing after that stays blank and the row is flagged. The Drift agent writes those rows to the drift log as outages.
6. Adds features: `hour`, `day_of_week`, `month`, 6-hour rolling means for temperature/humidity/wind/AQI, 1-hour temperature change, 6-hour precipitation sum.
7. Saves the raw API replies to `data/raw/` and appends the cleaned rows to `data/processed/hourly_features.csv`, deduped on timestamp.

## Sources

I do not switch sources automatically. Each metric has one primary source and one fixed backup, in the same order for history and the hourly job. The backup is used only when the primary is down, the rows are marked `openweather-backup` in `source`, and the outage goes in the drift log.

| Metric | Primary | Backup |
| --- | --- | --- |
| Temperature, humidity, wind, precipitation, rain probability, UV | Open-Meteo (archive for history, forecast hourly) | OpenWeather One Call 3.0 |
| AQI (`aqi`, from PM2.5) | Open-Meteo air-quality | OpenWeather Air Pollution |
| Ground AQI (`aqi_aqicn`) | Hawanama, current hour only | none — row flagged if it fails |

History and live now come from the same provider, Open-Meteo. Rows from before this switch are marked `openweather` in `source`; new rows are `open-meteo` (plus `+hawanama` on the current hour when the ground reading lands).

## Notes

- Wind speed is stored in km/h and rain probability 0–100, which is how Open-Meteo reports them. The OpenWeather backup returns m/s and 0–1, converted in the code.
