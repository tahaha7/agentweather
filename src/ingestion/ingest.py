"""Hourly ingestion for AgentWeather (Module 2).

Pulls Karachi weather + AQI from OpenWeather, fuses in AQICN ground-station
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

# One Call 3.0 needs a subscription (free 1,000 calls/day, card on file).
# The air-pollution API works on the plain free key, no subscription.
ONECALL_URL = "https://api.openweathermap.org/data/3.0/onecall"
AIR_POLLUTION_URL = "https://api.openweathermap.org/data/2.5/air_pollution/forecast"
AQICN_URL = "https://api.waqi.info/feed/geo:{lat};{lon}/"

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
PROCESSED_FILE = PROCESSED_DIR / "hourly_features.csv"

# EPA breakpoints: PM2.5 (ug/m3) -> US AQI. OpenWeather reports AQI on its
# own 1-5 scale, so PM2.5 is converted here to keep the US AQI column
# the project already uses.
PM25_BREAKPOINTS = [
    (0.0, 12.0, 0, 50),
    (12.1, 35.4, 51, 100),
    (35.5, 55.4, 101, 150),
    (55.5, 150.4, 151, 200),
    (150.5, 250.4, 201, 300),
    (250.5, 350.4, 301, 400),
    (350.5, 500.4, 401, 500),
]


def load_env():
    """Load .env if python-dotenv is installed; env vars work either way."""
    try:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
    except ImportError:
        pass


def fetch_onecall(key):
    """Current + 48-hour forecast from One Call 3.0, metric units."""
    params = {
        "lat": LAT,
        "lon": LON,
        "exclude": "minutely,daily,alerts",
        "units": "metric",
        "appid": key,
    }
    r = requests.get(ONECALL_URL, params=params, timeout=30)
    r.raise_for_status()
    return r.json()


def fetch_air_pollution(key):
    """Hourly air-pollution forecast (AQI 1-5, PM2.5, PM10)."""
    params = {"lat": LAT, "lon": LON, "appid": key}
    r = requests.get(AIR_POLLUTION_URL, params=params, timeout=30)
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


def pm25_to_us_aqi(pm25):
    """US AQI from a PM2.5 reading, EPA breakpoints. Caps at 500."""
    if pm25 is None:
        return None
    try:
        pm25 = float(pm25)
    except (TypeError, ValueError):
        return None
    if pm25 != pm25:  # NaN
        return None
    for c_lo, c_hi, a_lo, a_hi in PM25_BREAKPOINTS:
        if c_lo <= pm25 <= c_hi:
            return round((a_hi - a_lo) / (c_hi - c_lo) * (pm25 - c_lo) + a_lo)
    return 500


def build_frame(onecall, air_pollution, aqicn_aqi):
    """Merge the One Call hourly forecast with the air-pollution forecast
    on the hourly timestamp, all in Asia/Karachi time."""
    hours = pd.DataFrame(onecall["hourly"])
    hours["time"] = pd.to_datetime(hours["dt"], unit="s", utc=True).dt.tz_convert(TIMEZONE)
    hours["temperature"] = hours["temp"]
    hours["humidity"] = hours["humidity"]
    # "rain" only appears for hours where it rained; no key means 0 mm.
    if "rain" in hours:
        hours["precipitation"] = hours["rain"].apply(
            lambda r: r.get("1h", 0) if isinstance(r, dict) else 0
        )
    else:
        hours["precipitation"] = 0.0
    # pop is 0-1; keep 0-100 like the earlier version of this file.
    hours["rain_probability"] = hours["pop"] * 100 if "pop" in hours else 0.0
    hours["wind_speed"] = hours["wind_speed"] * 3.6  # m/s -> km/h
    hours["wind_direction"] = hours["wind_deg"]
    hours["uv_index"] = hours["uvi"] if "uvi" in hours else None
    hours = hours[
        [
            "time",
            "temperature",
            "humidity",
            "precipitation",
            "rain_probability",
            "wind_speed",
            "wind_direction",
            "uv_index",
        ]
    ]

    aq = pd.DataFrame(air_pollution["list"])
    aq["time"] = pd.to_datetime(aq["dt"], unit="s", utc=True).dt.tz_convert(TIMEZONE)
    aq["aqi_owm"] = aq["main"].apply(lambda m: m["aqi"])  # OpenWeather 1-5 scale
    aq["pm2_5"] = aq["components"].apply(lambda c: c.get("pm2_5"))
    aq["pm10"] = aq["components"].apply(lambda c: c.get("pm10"))
    aq["aqi"] = aq["pm2_5"].apply(pm25_to_us_aqi)  # US AQI, same as before
    aq = aq[["time", "aqi_owm", "pm2_5", "pm10", "aqi"]]

    df = hours.merge(aq, on="time", how="outer")
    df = df.sort_values("time").reset_index(drop=True)

    # Fuse the two AQI sources. OpenWeather is the hourly series; AQICN is a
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
        "aqi_owm",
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


def save_raw(onecall, air_pollution, aqicn_aqi):
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    path = RAW_DIR / f"ingest_{stamp}.json"
    with open(path, "w") as f:
        json.dump(
            {"onecall": onecall, "air_pollution": air_pollution, "aqi_aqicn": aqicn_aqi},
            f,
        )
    return path


def save_processed(df):
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    if PROCESSED_FILE.exists():
        old = pd.read_csv(PROCESSED_FILE, parse_dates=["time"])
        # Rows written by the earlier Open-Meteo version have naive
        # timestamps; the new frame is tz-aware (Asia/Karachi). Localise
        # the old ones so the merge and sort can compare them.
        old["time"] = pd.to_datetime(old["time"])
        if old["time"].dt.tz is None:
            old["time"] = old["time"].dt.tz_localize(TIMEZONE)
        combined = pd.concat([old, df]).drop_duplicates(subset=["time"], keep="last")
    else:
        combined = df
    combined = combined.sort_values("time").reset_index(drop=True)
    combined.to_csv(PROCESSED_FILE, index=False)
    return len(df), len(combined)


def main():
    load_env()
    key = os.getenv("OPENWEATHER_API_KEY")
    if not key:
        print(
            "OPENWEATHER_API_KEY is not set. Copy .env.example to .env "
            "and add your free OpenWeather key.",
            file=sys.stderr,
        )
        sys.exit(2)
    token = os.getenv("AQICN_TOKEN")

    onecall = fetch_onecall(key)
    air_pollution = fetch_air_pollution(key)
    aqicn_aqi = fetch_aqicn(token) if token else None

    df, missing_filled = clean_and_featurise(
        build_frame(onecall, air_pollution, aqicn_aqi)
    )
    raw_path = save_raw(onecall, air_pollution, aqicn_aqi)
    new_rows, total_rows = save_processed(df)

    latest = df.iloc[-1]
    print(f"Fetched {len(df)} hourly rows for Karachi")
    print(f"Missing values filled: {missing_filled}")
    print(f"AQICN ground AQI: {aqicn_aqi if aqicn_aqi is not None else 'not set'}")
    print(
        f"Latest hour: {latest['time']} | temp {latest['temperature']}C | "
        f"AQI {latest['aqi']} (US, from PM2.5)"
    )
    print(f"Raw saved to {raw_path}")
    print(
        f"Processed: {new_rows} rows this run, {total_rows} total in "
        f"{PROCESSED_FILE}"
    )


if __name__ == "__main__":
    try:
        main()
    except requests.RequestException as e:
        print(f"API request failed: {e}", file=sys.stderr)
        sys.exit(1)
