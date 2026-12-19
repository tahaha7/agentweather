import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.features.features import GROUPS, build_features
from src.features.fs_job import insert_frames

ROOT = Path(__file__).resolve().parents[2]
HOURLY = ROOT / "data" / "processed" / "hourly_features.csv"
WATERMARK = ROOT / "logs" / "hourly_upload_watermark.txt"
STAGING = ROOT / "logs" / "staging"

TARGET_COLS = [
    "temperature_target", "precipitation_target", "rain_probability_target",
    "humidity_target", "uv_index_target", "wind_speed_target",
    "wind_direction_target", "aqi_target",
]


def read_watermark():
    if WATERMARK.exists():
        return pd.Timestamp(WATERMARK.read_text().strip())
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    df = pd.read_csv(HOURLY, parse_dates=["time"]).sort_values("time").reset_index(drop=True)
    now = pd.Timestamp.now(tz="Asia/Karachi")
    featured = build_features(df)
    for col in TARGET_COLS:
        if col not in featured.columns:
            featured[col] = np.nan
    incomplete = featured["humidity"].isna() | featured["wind_direction"].isna()
    if incomplete.any():
        print(f"skipping {int(incomplete.sum())} incomplete rows (flagged gaps)")
        featured = featured[~incomplete].reset_index(drop=True)
    for col in ["humidity", "wind_direction"]:
        featured[col] = featured[col].round().astype("int64")
    watermark = read_watermark()
    new = featured[featured["time"] <= now]
    if watermark is not None:
        new = new[new["time"] > watermark]
    new = new.dropna(subset=["temperature_lag48"])
    if args.limit:
        new = new.head(args.limit)
    if new.empty:
        print("no new hourly rows to upload")
        return
    print(f"uploading {len(new)} hourly rows, {new['time'].min()} to {new['time'].max()}")
    STAGING.mkdir(parents=True, exist_ok=True)
    spec = []
    for name, cols in GROUPS.items():
        frame = new[["time"] + cols].copy()
        path = STAGING / f"hourly_{name}.csv"
        frame.to_csv(path, index=False)
        spec.append({
            "name": name,
            "csv": path,
            "primary_key": ["time"],
            "event_time": "time",
            "time_cols": ["time"],
            "description": "AgentWeather Karachi " + name + " features, 24h-ahead targets included",
        })
    insert_frames("insert_hourly", spec)
    WATERMARK.parent.mkdir(exist_ok=True)
    WATERMARK.write_text(str(new["time"].max()))
    print(f"watermark advanced to {new['time'].max()}")


if __name__ == "__main__":
    main()
