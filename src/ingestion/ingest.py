"""Hourly ingestion for AgentWeather (Module 2).

Pulls Karachi weather + AQI from Open-Meteo, fuses in AQICN ground-station
AQI when a token is set, cleans the data, builds features, and saves it.

Run it once an hour:
    python -m src.ingestion.ingest

Files it writes (both git-ignored, see .gitignore):
    data/raw/ingest_YYYYMMDD_HHMMSS.json   raw API replies, one per run
    data/processed/hourly_features.csv     cleaned hourly rows, deduped
"""

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

# Karachi, the city picked for this project
LAT = 24.8607
LON = 67.0011
TIMEZONE = "Asia/Karachi"

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
AIR_QUALITY_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
AQICN_URL = "https://api.waqi.info/feed/geo:{lat};{lon}/"

# Forecast API gives us all of these; the archive API has no UV index or
# rain probability, so live collection is how that history gets built.
FORECAST_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "precipitation_probability",
    "wind_speed_10m",
    "wind_direction_10m",
    "uv_index",
]
AIR_QUALITY_VARS = ["us_aqi", "pm2_5", "pm10"]

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
PROCESSED_FILE = PROCESSED_DIR / "hourly_features.csv"


def load_env():
    """Load .env if python-dotenv is installed; env vars work either way."""
    try:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
    except ImportError:
        pass


def fetch_forecast():
    params = {
        "latitude": LAT,
        "longitude": LON,
        "hourly": ",".join(FORECAST_VARS),
        "forecast_days": 2,
        "timezone": TIMEZONE,
    }
    r = requests.get(FORECAST_URL, params=params, timeout=30)
    r.raise_for_status()
    return r.json()


def fetch_air_quality():
    params = {
        "latitude": LAT,
        "longitude": LON,
        "hourly": ",".join(AIR_QUALITY_VARS),
        "forecast_days": 2,
        "timezone": TIMEZONE,
    }
    r = requests.get(AIR_QUALITY_URL, params=params, timeout=30)
    r.raise_for_status()
    return r.json()


def fetch_aqicn(token):
    """AQICN ground-station AQI for Karachi. Returns None on any problem,
    so a bad token or downtime never breaks the hourly run."""
    try:
        r = requests.get(
            AQICN_URL.format(lat=LAT, lon=LON),
            params={"token": token},
            timeout=30,
        )
        r.raise_for_status()
        data = r.json()
        if data.get("status") == "ok":
            return data["data"].get("aqi")
    except Exception as e:  # noqa: BLE001 - AQICN is optional, keep going
        print(f"AQICN fetch failed, continuing without it: {e}")
    return None


def build_frame(forecast, air_quality, aqicn_aqi):
    """Merge the two Open-Meteo replies on the hourly timestamp."""
    weather = pd.DataFrame(forecast["hourly"])
    aqi = pd.DataFrame(air_quality["hourly"])
    df = weather.merge(aqi, on="time", how="outer")
    df["time"] = pd.to_datetime(df["time"])
    df = df.sort_values("time").reset_index(drop=True)
    df = df.rename(
        columns={
            "temperature_2m": "temperature",
            "relative_humidity_2m": "humidity",
            "precipitation_probability": "rain_probability",
            "wind_speed_10m": "wind_speed",
            "wind_direction_10m": "wind_direction",
            "us_aqi": "aqi",
        }
    )

    # Fuse the two AQI sources. Open-Meteo is the hourly series; AQICN is a
    # single ground-station reading for right now. Where both exist, keep
    # both plus their mean, so the choice is visible in the data.
    df["aqi_aqicn"] = None
    if aqicn_aqi is not None:
        now = df["time"].max()
        df.loc[df["time"] == now, "aqi_aqicn"] = aqicn_aqi
    df["aqi_fused"] = df[["aqi", "aqi_aqicn"]].mean(axis=1)
    return df


def clean_and_featurise(df):
    """Fill gaps, then add time-based and rolling features.

    Missing values: forward-fill then back-fill. Forecast replies rarely
    have gaps, but this covers API downtime or a missing hour, and the
    number of filled values is reported by main().
    """
    numeric = [
        "temperature",
        "humidity",
        "precipitation",
        "rain_probability",
        "wind_speed",
        "wind_direction",
        "uv_index",
        "aqi",
        "pm2_5",
        "pm10",
    ]
    missing_before = int(df[numeric].isna().sum().sum())
    df[numeric] = df[numeric].ffill().bfill()

    df["hour"] = df["time"].dt.hour
    df["day_of_week"] = df["time"].dt.dayofweek
    df["month"] = df["time"].dt.month

    # Rolling features use min_periods=1 so the first rows of a fresh
    # history still get a value instead of NaN.
    df["temp_6h_mean"] = df["temperature"].rolling(6, min_periods=1).mean()
    df["temp_1h_change"] = df["temperature"].diff().fillna(0)
    df["humidity_6h_mean"] = df["humidity"].rolling(6, min_periods=1).mean()
    df["precip_6h_sum"] = df["precipitation"].rolling(6, min_periods=1).sum()
    df["wind_6h_mean"] = df["wind_speed"].rolling(6, min_periods=1).mean()
    df["aqi_6h_mean"] = df["aqi"].rolling(6, min_periods=1).mean()
    return df, missing_before


def save_raw(forecast, air_quality, aqicn_aqi):
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    path = RAW_DIR / f"ingest_{stamp}.json"
    with open(path, "w") as f:
        json.dump(
            {"forecast": forecast, "air_quality": air_quality, "aqi_aqicn": aqicn_aqi},
            f,
        )
    return path


def save_processed(df):
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    if PROCESSED_FILE.exists():
        old = pd.read_csv(PROCESSED_FILE, parse_dates=["time"])
        combined = pd.concat([old, df]).drop_duplicates(subset=["time"], keep="last")
    else:
        combined = df
    combined = combined.sort_values("time").reset_index(drop=True)
    combined.to_csv(PROCESSED_FILE, index=False)
    return len(df), len(combined)


def main():
    load_env()
    token = os.getenv("AQICN_TOKEN")

    forecast = fetch_forecast()
    air_quality = fetch_air_quality()
    aqicn_aqi = fetch_aqicn(token) if token else None

    df, missing_filled = clean_and_featurise(
        build_frame(forecast, air_quality, aqicn_aqi)
    )
    raw_path = save_raw(forecast, air_quality, aqicn_aqi)
    new_rows, total_rows = save_processed(df)

    latest = df.iloc[-1]
    print(f"Fetched {len(df)} hourly rows for Karachi")
    print(f"Missing values filled: {missing_filled}")
    print(f"AQICN ground AQI: {aqicn_aqi if aqicn_aqi is not None else 'not set'}")
    print(f"Latest hour: {latest['time']} | temp {latest['temperature']}C | "
          f"AQI {latest['aqi']}")
    print(f"Raw saved to {raw_path}")
    print(f"Processed: {new_rows} rows this run, {total_rows} total in "
          f"{PROCESSED_FILE}")


if __name__ == "__main__":
    try:
        main()
    except requests.RequestException as e:
        print(f"API request failed: {e}", file=sys.stderr)
        sys.exit(1)
