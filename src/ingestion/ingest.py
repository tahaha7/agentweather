import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

LAT = 24.8607
LON = 67.0011
TIMEZONE = "Asia/Karachi"

ONECALL_URL = "https://api.openweathermap.org/data/3.0/onecall"
AIR_POLLUTION_URL = "https://api.openweathermap.org/data/2.5/air_pollution/forecast"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
AIR_QUALITY_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
HAWANAMA_URL = "https://hawanama-152782825429.asia-south1.run.app/api/v1/cities"

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
PROCESSED_FILE = PROCESSED_DIR / "hourly_features.csv"
DRIFT_LOG = ROOT / "logs" / "drift_log.csv"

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
    try:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
    except ImportError:
        pass


def fetch_open_meteo():
    base = {
        "latitude": LAT,
        "longitude": LON,
        "timezone": TIMEZONE,
        "past_days": 2,
        "forecast_days": 3,
    }
    weather = requests.get(
        FORECAST_URL,
        params={
            **base,
            "hourly": "temperature_2m,relative_humidity_2m,precipitation,"
            "precipitation_probability,wind_speed_10m,wind_direction_10m,uv_index",
        },
        timeout=30,
    )
    weather.raise_for_status()
    air = requests.get(
        AIR_QUALITY_URL,
        params={**base, "hourly": "pm2_5,pm10"},
        timeout=30,
    )
    air.raise_for_status()
    return weather.json(), air.json()


def fetch_onecall(key):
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
    params = {"lat": LAT, "lon": LON, "appid": key}
    r = requests.get(AIR_POLLUTION_URL, params=params, timeout=30)
    r.raise_for_status()
    return r.json()


def fetch_ground_aqi():
    try:
        r = requests.get(HAWANAMA_URL, timeout=30)
        r.raise_for_status()
        for city in r.json().get("cities", []):
            if city.get("name") == "Karachi" and city.get("country") == "Pakistan":
                stamp = city.get("last_update", "")
                seen = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
                if abs((datetime.now(timezone.utc) - seen).total_seconds()) < 3 * 3600:
                    return city.get("avg_aqi")
                print(f"Hawanama Karachi reading stale ({stamp}), continuing without it")
                return None
        print("Hawanama Karachi not found, continuing without it")
    except Exception as e:
        print(f"Hawanama fetch failed, continuing without it: {e}")
    return None


def pm25_to_us_aqi(pm25):
    if pm25 is None:
        return None
    try:
        pm25 = float(pm25)
    except (TypeError, ValueError):
        return None
    if pm25 != pm25:
        return None
    pm25 = int(pm25 * 10) / 10
    for c_lo, c_hi, a_lo, a_hi in PM25_BREAKPOINTS:
        if c_lo <= pm25 <= c_hi:
            return round((a_hi - a_lo) / (c_hi - c_lo) * (pm25 - c_lo) + a_lo)
    return 500


def build_frame(onecall, air_pollution, ground_aqi, source="openweather"):
    hours = pd.DataFrame(onecall["hourly"])
    hours["time"] = pd.to_datetime(hours["dt"], unit="s", utc=True).dt.tz_convert(TIMEZONE)
    hours["temperature"] = hours["temp"]
    hours["humidity"] = hours["humidity"]
    if "rain" in hours:
        hours["precipitation"] = hours["rain"].apply(
            lambda r: r.get("1h") if isinstance(r, dict) else 0.0
        )
    else:
        hours["precipitation"] = 0.0 if "pop" in hours else float("nan")
    hours["rain_probability"] = hours["pop"] * 100 if "pop" in hours else float("nan")
    hours["wind_speed"] = hours["wind_speed"] * 3.6
    hours["wind_direction"] = hours["wind_deg"]
    hours["uv_index"] = hours["uvi"] if "uvi" in hours else float("nan")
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
    aq["aqi_owm"] = aq["main"].apply(lambda m: m["aqi"])
    aq["pm2_5"] = aq["components"].apply(lambda c: c.get("pm2_5"))
    aq["pm10"] = aq["components"].apply(lambda c: c.get("pm10"))
    aq["aqi"] = aq["pm2_5"].apply(pm25_to_us_aqi)
    aq = aq[["time", "aqi_owm", "pm2_5", "pm10", "aqi"]]

    df = hours.merge(aq, on="time", how="outer")
    df = df.sort_values("time").reset_index(drop=True)

    df["aqi_aqicn"] = None
    df["source"] = source
    df["anomaly_flag"] = 0
    current = df["time"].min()
    if ground_aqi is not None:
        df.loc[df["time"] == current, "aqi_aqicn"] = ground_aqi
        df.loc[df["time"] == current, "source"] = source + "+hawanama"
    elif source.startswith("openweather"):
        df.loc[df["time"] == current, "anomaly_flag"] = 1
    df["aqi_aqicn"] = pd.to_numeric(df["aqi_aqicn"], errors="coerce")
    df["aqi_fused"] = float("nan")
    return df


def build_open_meteo_frame(weather, air, ground_aqi):
    hours = pd.DataFrame(weather["hourly"])
    hours["time"] = pd.to_datetime(hours["time"]).dt.tz_localize(TIMEZONE)
    hours = hours.rename(
        columns={
            "temperature_2m": "temperature",
            "relative_humidity_2m": "humidity",
            "precipitation_probability": "rain_probability",
            "wind_speed_10m": "wind_speed",
            "wind_direction_10m": "wind_direction",
        }
    )[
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
    aq = pd.DataFrame(air["hourly"])
    aq["time"] = pd.to_datetime(aq["time"]).dt.tz_localize(TIMEZONE)
    aq["aqi"] = aq["pm2_5"].apply(pm25_to_us_aqi)
    aq["aqi_owm"] = float("nan")
    aq = aq[["time", "aqi_owm", "pm2_5", "pm10", "aqi"]]

    df = hours.merge(aq, on="time", how="outer")
    df = df.sort_values("time").reset_index(drop=True)
    df["aqi_aqicn"] = None
    df["source"] = "open-meteo"
    df["anomaly_flag"] = 0
    current = pd.Timestamp.now(tz=TIMEZONE).floor("h")
    if ground_aqi is not None:
        df.loc[df["time"] == current, "aqi_aqicn"] = ground_aqi
        df.loc[df["time"] == current, "source"] = "open-meteo+hawanama"
    else:
        df.loc[df["time"] == current, "anomaly_flag"] = 1
    df["aqi_aqicn"] = pd.to_numeric(df["aqi_aqicn"], errors="coerce")
    df["aqi_fused"] = float("nan")
    return df


def clean_and_featurise(df):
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
    if "source" not in df:
        df["source"] = "unknown"
    if "anomaly_flag" not in df:
        df["anomaly_flag"] = 0
    missing_before = int(df[numeric].isna().sum().sum())
    df[numeric] = df[numeric].ffill(limit=3)
    df.loc[df[numeric].isna().any(axis=1), "anomaly_flag"] = 1

    df["hour"] = df["time"].dt.hour
    df["day_of_week"] = df["time"].dt.dayofweek
    df["month"] = df["time"].dt.month

    df["temp_6h_mean"] = df["temperature"].rolling(6, min_periods=1).mean()
    change = df["temperature"].diff()
    if len(change) and pd.notna(df["temperature"].iloc[0]):
        change.iloc[0] = 0
    df["temp_1h_change"] = change
    df["humidity_6h_mean"] = df["humidity"].rolling(6, min_periods=1).mean()
    df["precip_6h_sum"] = df["precipitation"].rolling(6, min_periods=1).sum()
    empty = df["precipitation"].rolling(6, min_periods=1).count() == 0
    df.loc[empty, "precip_6h_sum"] = float("nan")
    df["wind_6h_mean"] = df["wind_speed"].rolling(6, min_periods=1).mean()
    df["aqi_6h_mean"] = df["aqi"].rolling(6, min_periods=1).mean()
    return df, missing_before


def save_raw(payload):
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    path = RAW_DIR / f"ingest_{stamp}.json"
    with open(path, "w") as f:
        json.dump(payload, f)
    return path


def log_outage(action):
    DRIFT_LOG.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "time": datetime.now().astimezone().isoformat(),
        "metric": "all",
        "drift_type": "outage",
        "score": None,
        "threshold": 3,
        "action": action,
    }
    frame = pd.DataFrame([row])
    frame.to_csv(DRIFT_LOG, mode="a", header=not DRIFT_LOG.exists(), index=False)


def save_processed(df):
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    if PROCESSED_FILE.exists():
        old = pd.read_csv(PROCESSED_FILE, parse_dates=["time"])
        old["time"] = pd.to_datetime(old["time"])
        if old["time"].dt.tz is None:
            old["time"] = old["time"].dt.tz_localize(TIMEZONE)
        known = old.dropna(subset=["aqi_aqicn"]).set_index("time")["aqi_aqicn"]
        missing = df["aqi_aqicn"].isna()
        restored = missing & df["time"].isin(known.index)
        df.loc[missing, "aqi_aqicn"] = df.loc[missing, "time"].map(known)
        if "source" in df:
            fix = restored & ~df["source"].str.contains("hawanama", na=False)
            df.loc[fix, "source"] = df.loc[fix, "source"] + "+hawanama"
            numeric = [
                "temperature", "humidity", "precipitation", "rain_probability",
                "wind_speed", "wind_direction", "uv_index", "aqi",
                "pm2_5", "pm10",
            ]
            complete = df[numeric].notna().all(axis=1)
            df.loc[restored & complete, "anomaly_flag"] = 0
        combined = pd.concat([old, df]).drop_duplicates(subset=["time"], keep="last")
    else:
        combined = df
    combined = combined.sort_values("time").reset_index(drop=True)
    combined.to_csv(PROCESSED_FILE, index=False)
    return len(df), len(combined)


def main():
    load_env()
    ground_aqi = fetch_ground_aqi()
    try:
        weather, air = fetch_open_meteo()
        frame = build_open_meteo_frame(weather, air, ground_aqi)
        raw = {"open_meteo": weather, "open_meteo_air": air, "aqi_aqicn": ground_aqi}
    except Exception as e:
        print(f"Open-Meteo failed, trying OpenWeather backup: {e}")
        key = os.getenv("OPENWEATHER_API_KEY")
        if not key:
            log_outage("left_empty")
            print("OPENWEATHER_API_KEY is not set, no backup.", file=sys.stderr)
            sys.exit(1)
        try:
            onecall = fetch_onecall(key)
            air_pollution = fetch_air_pollution(key)
        except Exception:
            log_outage("left_empty")
            raise
        frame = build_frame(
            onecall, air_pollution, ground_aqi, source="openweather-backup"
        )
        raw = {"onecall": onecall, "air_pollution": air_pollution,
               "aqi_aqicn": ground_aqi}
        log_outage("backup_openweather")

    df, missing_before = clean_and_featurise(frame)
    raw_path = save_raw(raw)
    new_rows, total_rows = save_processed(df)

    current = pd.Timestamp.now(tz=TIMEZONE).floor("h")
    latest = df[df["time"] <= current].iloc[-1]
    print(f"Fetched {len(df)} hourly rows for Karachi")
    print(f"Missing values before fill: {missing_before}")
    print(f"Rows flagged anomaly: {int(df['anomaly_flag'].sum())}")
    print(f"Hawanama ground AQI: {ground_aqi if ground_aqi is not None else 'not set'}")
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
