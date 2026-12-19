import json
import tempfile
import time
from pathlib import Path

from src.registry.registry import login

ROOT = Path(__file__).resolve().parents[2]

SCRIPT = """
import json

import hopsworks
import pandas as pd

SPEC = json.loads({spec!r})

project = hopsworks.login()
fs = project.get_feature_store()
for item in SPEC:
    frame = pd.read_csv("/hopsfs/Resources/" + item["file"])
    for col in item["time_cols"]:
        frame[col] = pd.to_datetime(frame[col], utc=True)
    fg = fs.get_or_create_feature_group(
        name=item["name"],
        version=1,
        primary_key=item["primary_key"],
        event_time=item["event_time"],
        description=item["description"],
        online_enabled=False,
    )
    fg.insert(frame)
    back = fg.read()
    print("INSERTED " + item["name"] + " " + str(len(frame)) + " READBACK " + str(len(back)))
print("FS INSERT OK")
"""


def insert_frames(job_name, spec):
    project = login()
    dataset = project.get_dataset_api()
    clean = []
    stamp = int(time.time())
    warm = ROOT / "logs" / "staging" / f"warm_{stamp}.txt"
    warm.parent.mkdir(parents=True, exist_ok=True)
    warm.write_text("warm")
    dataset.upload(str(warm), "Resources", overwrite=False)
    for item in spec:
        staged = Path(item["csv"])
        unique = staged.with_name(f"{staged.stem}_{stamp}{staged.suffix}")
        unique.write_bytes(staged.read_bytes())
        item = {**item, "csv": unique}
        for attempt in range(6):
            dataset.upload(str(item["csv"]), "Resources", overwrite=False)
            if f"/Resources/{Path(item['csv']).name}" in dataset.list("Resources"):
                break
            time.sleep(30 * (attempt + 1))
        else:
            raise SystemExit(f"HOPSWORKS UPLOAD FAILED: {Path(item['csv']).name} not in Resources")
        clean.append({
            "name": item["name"],
            "file": Path(item["csv"]).name,
            "primary_key": item["primary_key"],
            "event_time": item["event_time"],
            "time_cols": item["time_cols"],
            "description": item["description"],
        })
        print(f"uploaded {Path(item['csv']).name} to Resources")
    script = SCRIPT.format(spec=json.dumps(clean))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"{job_name}_{stamp}.py"
        path.write_text(script)
        dataset.upload(str(path), "Resources", overwrite=False)
    job_api = project.get_job_api()
    config = job_api.get_configuration("PYTHON")
    config["appPath"] = f"Resources/{job_name}_{stamp}.py"
    time.sleep(20)
    job = job_api.create_job(job_name, config)
    execution = None
    for attempt in range(6):
        try:
            execution = job.run(await_termination=True)
        except Exception as error:
            if attempt == 5:
                execution = job.get_executions()[0]
                print(f"job {job_name} execution {execution.id} state {execution.state} success {execution.success}")
                stdout_path, stderr_path = execution.download_logs()
                print(Path(stderr_path).read_text()[-3000:])
                raise SystemExit(f"HOPSWORKS JOB FAILED: {job_name}")
            print(f"job {job_name} attempt failed, retry {attempt + 1}")
            time.sleep(90)
            continue
        if execution.success or attempt == 5:
            break
        print(f"job {job_name} execution failed, retry {attempt + 1}")
        time.sleep(60)
    print(f"job {job_name} execution {execution.id} state {execution.state} success {execution.success}")
    logs = execution.download_logs()
    print("logs:", logs)
    if not execution.success:
        raise SystemExit(f"HOPSWORKS JOB FAILED: {job_name}")
    return execution
