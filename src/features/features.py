import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT / "data" / "processed" / "backfill_features.csv"
DEFAULT_OUT = ROOT / "data" / "processed" / "featured_features.csv"

PROJECT = "agentweather_khi_online"
CRED = "custom.hopsworks"

LAG_COLS = [
    "aqi",
    "temperature",
    "precipitation",
    "humidity",
    "wind_speed",
    "wind_direction",
]

NEW_COLS = [
    "aqi_lag24",
    "temperature_lag24",
    "precipitation_lag24",
    "humidity_lag24",
    "wind_speed_lag24",
    "wind_direction_lag24",
    "temp_24h_mean",
    "humidity_24h_mean",
    "wind_24h_mean",
    "aqi_24h_mean",
    "precip_24h_sum",
    "hour_sin",
    "hour_cos",
    "month_sin",
    "month_cos",
    "wind_dir_sin",
    "wind_dir_cos",
    "is_wet",
    "wet_24h_count",
    "aqi_lag48",
    "temperature_lag48",
    "precipitation_lag48",
    "humidity_lag48",
    "wind_speed_lag48",
    "wind_direction_lag48",
    "temp_168h_mean",
    "humidity_168h_mean",
    "wind_168h_mean",
    "aqi_168h_mean",
    "precip_168h_sum",
]

WEATHER_COLS = [
    "temperature",
    "humidity",
    "precipitation",
    "rain_probability",
    "wind_speed",
    "wind_direction",
    "uv_index",
    "temp_6h_mean",
    "temp_1h_change",
    "humidity_6h_mean",
    "precip_6h_sum",
    "wind_6h_mean",
    "temperature_lag24",
    "humidity_lag24",
    "precipitation_lag24",
    "wind_speed_lag24",
    "wind_direction_lag24",
    "temp_24h_mean",
    "humidity_24h_mean",
    "wind_24h_mean",
    "precip_24h_sum",
    "temperature_lag48",
    "humidity_lag48",
    "precipitation_lag48",
    "wind_speed_lag48",
    "wind_direction_lag48",
    "temp_168h_mean",
    "humidity_168h_mean",
    "wind_168h_mean",
    "precip_168h_sum",
    "wind_dir_sin",
    "wind_dir_cos",
    "is_wet",
    "wet_24h_count",
    "temperature_target",
    "precipitation_target",
    "rain_probability_target",
    "humidity_target",
    "uv_index_target",
    "wind_speed_target",
    "wind_direction_target",
]

AQI_COLS = [
    "aqi",
    "aqi_owm",
    "pm10",
    "aqi_aqicn",
    "aqi_fused",
    "aqi_6h_mean",
    "aqi_lag24",
    "aqi_24h_mean",
    "aqi_lag48",
    "aqi_168h_mean",
    "aqi_target",
]

CALENDAR_COLS = [
    "hour",
    "day_of_week",
    "month",
    "hour_sin",
    "hour_cos",
    "month_sin",
    "month_cos",
]

GROUPS = {
    "weather": WEATHER_COLS,
    "aqi": AQI_COLS,
    "calendar": CALENDAR_COLS,
}


def load(path):
    df = pd.read_csv(path, parse_dates=["time"])
    df = df.sort_values("time").reset_index(drop=True)
    return df


def build_features(df):
    df = df.copy()
    for col in LAG_COLS:
        df[col + "_lag24"] = df[col].shift(24)
    for col in LAG_COLS:
        df[col + "_lag48"] = df[col].shift(48)
    df["temp_24h_mean"] = df["temperature"].rolling(24, min_periods=1).mean()
    df["humidity_24h_mean"] = df["humidity"].rolling(24, min_periods=1).mean()
    df["wind_24h_mean"] = df["wind_speed"].rolling(24, min_periods=1).mean()
    df["aqi_24h_mean"] = df["aqi"].rolling(24, min_periods=1).mean()
    df["precip_24h_sum"] = df["precipitation"].rolling(24, min_periods=1).sum()
    df["temp_168h_mean"] = df["temperature"].rolling(168, min_periods=1).mean()
    df["humidity_168h_mean"] = df["humidity"].rolling(168, min_periods=1).mean()
    df["wind_168h_mean"] = df["wind_speed"].rolling(168, min_periods=1).mean()
    df["aqi_168h_mean"] = df["aqi"].rolling(168, min_periods=1).mean()
    df["precip_168h_sum"] = df["precipitation"].rolling(168, min_periods=1).sum()
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    df["wind_dir_sin"] = np.sin(np.radians(df["wind_direction"]))
    df["wind_dir_cos"] = np.cos(np.radians(df["wind_direction"]))
    df["is_wet"] = (df["precipitation"] > 0).astype(int)
    df["wet_24h_count"] = df["is_wet"].rolling(24, min_periods=1).sum().astype(int)
    df = df.drop(columns=["pm2_5"])
    return df


def verify(df):
    print("rows: " + str(len(df)))
    print("columns: " + str(len(df.columns)))
    for col in NEW_COLS:
        print(col + ": missing " + str(int(df[col].isna().sum())))


def upload(df):
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    api_key = os.getenv("HOPSWORKS_API_KEY", "").strip()
    if api_key.lower().startswith("apikey "):
        api_key = api_key[7:].strip()
    if not api_key:
        try:
            sys.path.insert(0, "/opt/muse/skills/custom-connector-setup/bin")
            from dynamic_credentials import dynamic_credential_entry
        except ImportError:
            print("HOPSWORKS UPLOAD FAILED: HOPSWORKS_API_KEY not set", file=sys.stderr)
            sys.exit(1)
        entry = dynamic_credential_entry(CRED)
        api_key = str(entry["surrogate"]).strip()
        if not api_key.startswith("hsurr:"):
            print("HOPSWORKS UPLOAD FAILED: surrogate missing", file=sys.stderr)
            sys.exit(1)

    missing = [c for cols in GROUPS.values() for c in cols if c not in df.columns]
    if missing:
        print("HOPSWORKS UPLOAD FAILED: missing columns " + str(missing), file=sys.stderr)
        sys.exit(1)

    import hopsworks

    project = hopsworks.login(project=PROJECT, api_key_value=api_key)
    fs = project.get_feature_store()
    for name, cols in GROUPS.items():
        frame = df[["time"] + cols].copy()
        frame["time"] = pd.to_datetime(frame["time"], utc=True)
        fg = fs.get_or_create_feature_group(
            name=name,
            version=1,
            primary_key=["time"],
            event_time="time",
            description="AgentWeather Karachi " + name + " features, 24h-ahead targets included",
            online_enabled=False,
        )
        fg.insert(frame)
        back = fg.read()
        print(name + ": inserted " + str(len(frame)) + " rows, read back " + str(len(back)) + " rows")
        if len(back) != len(frame):
            print("HOPSWORKS UPLOAD FAILED: row count mismatch in " + name, file=sys.stderr)
            sys.exit(1)
    print("HOPSWORKS UPLOAD OK")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--upload", action="store_true")
    args = parser.parse_args()

    df = load(args.input)
    featured = build_features(df)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    featured.to_csv(out, index=False)
    verify(featured)

    if args.upload:
        upload(featured)


if __name__ == "__main__":
    main()
