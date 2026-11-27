# Module 2 — Ingestion

Hourly fetch for Karachi: weather + AQI from OpenWeather, ground-station AQI
from AQICN when a token is set.

## Run it

```bash
pip install -r requirements.txt
python -m src.ingestion.ingest
```

Run once an hour (GitHub Actions automation comes in Module 9).

## Setup — the OpenWeather key

1. Create a free account at https://home.openweathermap.org/users/sign_up
   and copy the API key from https://home.openweathermap.org/api_keys
   (a new key can take up to 2 hours to start working).
2. Subscribe to the **One Call by Call** plan for One Call API 3.0. This
   needs a card on file, but the plan includes 1,000 calls/day free and
   this project makes about 50 a day. In Billing plans, set the
   "Calls per day" limit to 1,000 so it can never charge you.
3. Copy `.env.example` to `.env` and set `OPENWEATHER_API_KEY=...`.

## What it does

1. Fetches the One Call 3.0 API (current + 48-hour forecast: temperature,
   humidity, precipitation mm + rain probability, wind speed/direction,
   UV index) and the air-pollution forecast API (AQI, PM2.5, PM10).
2. Fetches the AQICN ground-station AQI for Karachi if `AQICN_TOKEN` is set
   in `.env` — see `.env.example`. Without a token the run still works and
   uses OpenWeather AQI alone.
3. Time-aligns both sources on the hourly timestamp into one row per hour.
4. AQI: OpenWeather reports AQI on its own 1–5 scale (`aqi_owm`), so the
   `aqi` column is the US AQI converted from PM2.5 with the EPA
   breakpoints. `aqi_aqicn` is the ground reading for the current hour,
   `aqi_fused` is their mean where both exist.
5. Fills missing values with forward-fill then back-fill, and reports how
   many values were filled.
6. Adds features: `hour`, `day_of_week`, `month`, 6-hour rolling means for
   temperature/humidity/wind/AQI, 1-hour temperature change, 6-hour
   precipitation sum.
7. Saves the raw API replies to `data/raw/` and appends the cleaned rows to
   `data/processed/hourly_features.csv`, deduped on timestamp.

## Notes

- Wind speed is stored in km/h (One Call returns m/s, converted here).
- Rain probability is stored 0–100 (One Call returns 0–1).
- One Call 3.0 is what supplies UV index and rain probability — the plain
  free OpenWeather APIs have neither, which is why the subscription is
  needed. The backfill script (Module 3) will use the One Call timemachine
  endpoint for past dates.
