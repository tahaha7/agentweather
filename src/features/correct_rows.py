import json
import tempfile
import time
from pathlib import Path

import pandas as pd

from src.features.features import AQI_COLS, build_features
from src.registry.registry import login

ROOT = Path(__file__).resolve().parents[2]
HOURLY = ROOT / "data" / "processed" / "hourly_features.csv"
WATERMARK = ROOT / "logs" / "hourly_upload_watermark.txt"
STAGING = ROOT / "logs" / "staging"
START = "2026-12-11 21:00:00+05:00"

SCRIPT = """
import hopsworks
import pandas as pd

project = hopsworks.login()
fs = project.get_feature_store()
frame = pd.read_csv("/hopsfs/Resources/{file}")
frame["time"] = pd.to_datetime(frame["time"], utc=True)
fg = fs.get_or_create_feature_group(
    name="aqi",
    version=1,
    primary_key=["time"],
    event_time="time",
    description="AgentWeather Karachi aqi features, 24h-ahead targets included",
    online_enabled=False,
)
fg.insert(frame)
back = fg.read()
back["time"] = pd.to_datetime(back["time"], utc=True)
check = back[back["time"] == pd.Timestamp("2026-12-13 01:00:00", tz="UTC")]
window = back[(back["time"] >= pd.Timestamp("2026-12-11 16:00:00", tz="UTC")) &
              (back["time"] <= pd.Timestamp("2026-12-18 10:00:00", tz="UTC"))]
print("CORRECTION inserted " + str(len(frame)) + " readback " + str(len(back)))
print("CORRECTION 2026-12-13 06:00 PKT rows " + str(len(check)))
for _, row in check.iterrows():
    print("CORRECTION row aqi " + str(row["aqi"]) + " ground " + str(row["aqi_aqicn"]) +
          " fused " + str(row["aqi_fused"]))
print("CORRECTION window rows " + str(len(window)) +
      " ground present " + str(int(window["aqi_aqicn"].notna().sum())) +
      " fused present " + str(int(window["aqi_fused"].notna().sum())) +
      " max aqi " + str(window["aqi"].max()))
print("CORRECTION OK")
"""


def main():
    df = pd.read_csv(HOURLY, parse_dates=["time"]).sort_values("time").reset_index(drop=True)
    featured = build_features(df)
    if "aqi_target" not in featured.columns:
        featured["aqi_target"] = float("nan")
    watermark = pd.Timestamp(WATERMARK.read_text().strip())
    rows = featured[(featured["time"] >= START) & (featured["time"] <= watermark)]
    rows = rows.dropna(subset=["temperature_lag48"])
    frame = rows[["time"] + AQI_COLS].copy()
    bad = frame[frame["time"] == "2026-12-13 06:00:00+05:00"]
    print(f"correcting {len(frame)} aqi rows, {frame['time'].min()} to {frame['time'].max()}")
    print("local 2026-12-13 06:00 row:")
    print(bad.to_string(index=False))
    print(f"local ground present {int(frame['aqi_aqicn'].notna().sum())}, "
          f"fused present {int(frame['aqi_fused'].notna().sum())}, max aqi {frame['aqi'].max()}")
    STAGING.mkdir(parents=True, exist_ok=True)
    stamp = int(time.time())
    staged = STAGING / f"correct_aqi_{stamp}.csv"
    frame.to_csv(staged, index=False)

    project = login()
    dataset = project.get_dataset_api()
    dataset.upload(str(staged), "Resources", overwrite=False)
    print(f"uploaded {staged.name} to Resources")
    script = SCRIPT.format(file=staged.name)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"correct_aqi_{stamp}.py"
        path.write_text(script)
        dataset.upload(str(path), "Resources", overwrite=False)
    job_api = project.get_job_api()
    config = job_api.get_configuration("PYTHON")
    config["appPath"] = f"Resources/correct_aqi_{stamp}.py"
    time.sleep(20)
    job = job_api.create_job("correct_aqi", config)
    execution = None
    for attempt in range(6):
        try:
            execution = job.run(await_termination=True)
        except Exception:
            if attempt == 5:
                execution = job.get_executions()[0]
                stdout_path, stderr_path = execution.download_logs()
                print(Path(stderr_path).read_text()[-3000:])
                raise SystemExit("HOPSWORKS JOB FAILED: correct_aqi")
            print(f"job correct_aqi attempt failed, retry {attempt + 1}")
            time.sleep(90)
            continue
        if execution.success or attempt == 5:
            break
        print(f"job correct_aqi execution failed, retry {attempt + 1}")
        time.sleep(60)
    print(f"job correct_aqi execution {execution.id} state {execution.state} success {execution.success}")
    stdout_path, stderr_path = execution.download_logs()
    print(Path(stdout_path).read_text()[-3000:])
    if not execution.success:
        print(Path(stderr_path).read_text()[-3000:])
        raise SystemExit("HOPSWORKS JOB FAILED: correct_aqi")


if __name__ == "__main__":
    main()
