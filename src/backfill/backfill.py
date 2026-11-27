"""Historical backfill for AgentWeather (Module 3).

Pulls a year of past hourly Karachi weather + AQI from the Open-Meteo
archive APIs, so training has real history instead of only the hours
collected live since Module 2. Live ingestion (Module 2) uses
OpenWeather; history uses the Open-Meteo archive because OpenWeather's
timemachine endpoint returns one hour per call, so a year of hourly
history would take 8,760 calls, and it carries no precipitation, UV
index or rain probability at all.

Run it once (defaults cover the year before live collection started):
    python -m src.backfill.backfill
    python -m src.backfill.backfill --start 2025-01-01 --end 2025-12-31

Files it writes (both git-ignored, see .gitignore):
    data/raw/backfill_YYYYMMDD_HHMMSS.json  raw API replies, one per run
    data/processed/backfill_features.csv    cleaned hourly rows + targets

Targets: every metric also gets a *_target column holding the value
24 hours ahead, so Module 6 can train on it directly. The newest 24
hours have no target yet (nothing 24h ahead of them in this file) and
are for forecasting only.

Two things to know about the archive data:
- It has no UV index or rain probability (the API returns them empty),
  so those two columns stay blank here. Live collection from Module 2
  is how that history gets built.
- It is reanalysis data, not the forecast API, so values for the same
  hour can differ slightly from live rows. That is why it is kept in
  its own file instead of merged into hourly_features.csv.
"""

import argparse
import json
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

from src.ingestion.ingest import build_frame, clean_and_featurise

# Karachi, the city picked for this project
LAT = 24.8607
LON = 67.0011
TIMEZONE = "Asia/Karachi"

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
AIR_QUALITY_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"

# Same variables as Module 2, so the columns match hourly_features.csv.
ARCHIVE_VARS = [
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
PROCESSED_FILE = PROCESSED_DIR / "backfill_features.csv"

# Live collection started 17 Nov 2026, so the default backfill ends the
# day before and never overlaps it.
DEFAULT_END = date(2026, 11, 16)
DEFAULT_START = DEFAULT_END - timedelta(days=364)

# The six metrics, as columns in the cleaned frame, that get a target.
TARGET_COLS = [
    "aqi",
    "temperature",
    "precipitation",
    "rain_probability",
    "humidity",
    "uv_index",
    "wind_speed",
    "wind_direction",
]


def fetch_archive(start, end):
    params = {
        "latitude": LAT,
        "longitude": LON,
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "hourly": ",".join(ARCHIVE_VARS),
        "timezone": TIMEZONE,
    }
    r = requests.get(ARCHIVE_URL, params=params, timeout=60)
    r.raise_for_status()
    return r.json()


def fetch_air_quality(start, end):
    params = {
        "latitude": LAT,
        "longitude": LON,
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "hourly": ",".join(AIR_QUALITY_VARS),
        "timezone": TIMEZONE,
    }
    r = requests.get(AIR_QUALITY_URL, params=params, timeout=60)
    r.raise_for_status()
    return r.json()


def to_onecall_shape(archive):
    """Reshape the archive reply into the One Call hourly shape that
    Module 2's build_frame expects, so both modules share one frame
    builder and the columns match. Two conversions to know about:
    archive wind is already km/h, build_frame expects m/s (it converts
    back), so divide by 3.6 here; pop and uvi are passed as None so
    they stay honestly blank instead of becoming fake zeros."""
    hourly = archive["hourly"]
    out = []
    for i, t in enumerate(hourly["time"]):
        dt = int(pd.Timestamp(t).tz_localize(TIMEZONE).timestamp())
        out.append(
            {
                "dt": dt,
                "temp": hourly["temperature_2m"][i],
                "humidity": hourly["relative_humidity_2m"][i],
                "rain": {"1h": hourly["precipitation"][i]},
                "pop": hourly["precipitation_probability"][i],
                "wind_speed": hourly["wind_speed_10m"][i] / 3.6,
                "wind_deg": hourly["wind_direction_10m"][i],
                "uvi": hourly["uv_index"][i],
            }
        )
    return {"hourly": out}


def to_air_pollution_shape(air_quality):
    """Reshape the archive air-quality reply into the Air Pollution
    shape build_frame expects. AQI is computed from PM2.5 by
    build_frame (same EPA conversion as Module 2), so the OpenWeather
    1-5 scale column is left blank here — the archive has no such
    value."""
    hourly = air_quality["hourly"]
    out = []
    for i, t in enumerate(hourly["time"]):
        dt = int(pd.Timestamp(t).tz_localize(TIMEZONE).timestamp())
        out.append(
            {
                "dt": dt,
                "main": {"aqi": None},
                "components": {
                    "pm2_5": hourly["pm2_5"][i],
                    "pm10": hourly["pm10"][i],
                },
            }
        )
    return {"list": out}


def add_targets(df):
    """Shift each metric 24 hours ahead into a *_target column. Rows in
    the newest 24 hours get no target and are forecast-only."""
    for col in TARGET_COLS:
        df[f"{col}_target"] = df[col].shift(-24)
    return df


def check_hours(df, start, end):
    """Report any missing hours in the range, so gaps are visible."""
    expected = pd.date_range(
        start=pd.Timestamp(start, tz=TIMEZONE),
        end=pd.Timestamp(end, tz=TIMEZONE) + pd.Timedelta(hours=23),
        freq="h",
    )
    have = pd.DatetimeIndex(df["time"])
    if have.tz is None:
        have = have.tz_localize(TIMEZONE)
    missing = expected.difference(have)
    return len(expected), len(missing)


def save_raw(archive, air_quality):
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    path = RAW_DIR / f"backfill_{stamp}.json"
    with open(path, "w") as f:
        json.dump({"archive": archive, "air_quality": air_quality}, f)
    return path


def main():
    parser = argparse.ArgumentParser(description="Backfill Karachi history.")
    parser.add_argument("--start", type=date.fromisoformat, default=DEFAULT_START)
    parser.add_argument("--end", type=date.fromisoformat, default=DEFAULT_END)
    args = parser.parse_args()

    archive = fetch_archive(args.start, args.end)
    air_quality = fetch_air_quality(args.start, args.end)

    # No AQICN token for the past, so pass None like Module 2 does when
    # the token is not set. build_frame and clean_and_featurise are
    # shared with Module 2, so both files end up with the same columns.
    df, missing_before = clean_and_featurise(
        build_frame(
            to_onecall_shape(archive), to_air_pollution_shape(air_quality), None
        )
    )
    # clean_and_featurise counts every NaN it sees, including the two
    # archive-empty columns, so only count values that actually got a
    # value from the fill. (uv_index / rain_probability stay object
    # dtype when fully empty, so count them by name, not by dtype.)
    numeric_cols = [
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
    still_missing = int(df[numeric_cols].isna().sum().sum())
    missing_filled = missing_before - still_missing

    df = add_targets(df)
    df = df.sort_values("time").reset_index(drop=True)

    expected, missing_hours = check_hours(df, args.start, args.end)
    with_targets = int(df["temperature_target"].notna().sum())
    forecast_only = len(df) - with_targets
    raw_path = save_raw(archive, air_quality)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    if PROCESSED_FILE.exists():
        old = pd.read_csv(PROCESSED_FILE, parse_dates=["time"])
        old["time"] = pd.to_datetime(old["time"])
        if old["time"].dt.tz is None:
            old["time"] = old["time"].dt.tz_localize(TIMEZONE)
        combined = pd.concat([old, df]).drop_duplicates(subset=["time"], keep="last")
    else:
        combined = df
    combined = combined.sort_values("time").reset_index(drop=True)
    combined.to_csv(PROCESSED_FILE, index=False)

    print(f"Backfilled {len(df)} hourly rows for Karachi")
    print(f"Range: {df['time'].min()} to {df['time'].max()}")
    print(f"Expected hours: {expected}, missing: {missing_hours}")
    print(f"Missing values filled: {missing_filled}")
    print(f"Rows with targets: {with_targets}, forecast-only (newest 24h): {forecast_only}")
    print(f"UV index empty: {int(df['uv_index'].isna().sum())} rows "
          f"(archive has none)")
    print(f"Rain probability empty: {int(df['rain_probability'].isna().sum())} rows "
          f"(archive has none)")
    print(f"Raw saved to {raw_path}")
    print(f"Processed: {len(combined)} total rows in {PROCESSED_FILE}")


if __name__ == "__main__":
    try:
        main()
    except requests.RequestException as e:
        print(f"API request failed: {e}", file=sys.stderr)
        sys.exit(1)
