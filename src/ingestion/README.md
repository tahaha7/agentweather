# Module 2 — Ingestion

I fetch hourly weather + AQI for Karachi from OpenWeather, and ground-station AQI from Hawanama.

## Run it

```bash
pip install -r requirements.txt
python -m src.ingestion.ingest
```

Run once an hour (GitHub Actions automation comes in Module 9).

## Setup — the OpenWeather key

1. Free key from https://home.openweathermap.org/api_keys (a new key can take up to 2 hours to start working).
2. Subscribe to the One Call by Call plan for One Call API 3.0. It needs a card on file.
3. Copy `.env.example` to `.env` and set `OPENWEATHER_API_KEY=...`.

## What it does

1. Fetches the One Call 3.0 API (current + 48-hour forecast: temperature, humidity, precipitation mm + rain probability, wind speed/direction, UV index) and the air-pollution forecast API (AQI, PM2.5, PM10).
2. Fetches the Hawanama ground-station AQI for Karachi (PAQI sensor network, city average). No key needed. AQICN's Karachi station went offline in March 2025, so I switched the ground reading to Hawanama.
3. Time-aligns both sources on the hourly timestamp into one row per hour.
4. AQI: OpenWeather reports AQI on its own 1–5 scale (`aqi_owm`), so I convert PM2.5 to US AQI with the EPA breakpoints for the `aqi` column. `aqi_aqicn` is the ground reading for the current hour, `aqi_fused` is their mean where both exist.
5. Fills missing values with forward-fill then back-fill, and reports how many values were filled.
6. Adds features: `hour`, `day_of_week`, `month`, 6-hour rolling means for temperature/humidity/wind/AQI, 1-hour temperature change, 6-hour precipitation sum.
7. Saves the raw API replies to `data/raw/` and appends the cleaned rows to `data/processed/hourly_features.csv`, deduped on timestamp.

## Notes

- Wind speed is stored in km/h (One Call returns m/s, converted here).
- Rain probability is stored 0–100 (One Call returns 0–1).
- One Call 3.0 is what supplies UV index and rain probability — the plain free OpenWeather APIs have neither, which is why the subscription is needed. The backfill uses the Open-Meteo archive for past dates, not the One Call timemachine endpoint.
