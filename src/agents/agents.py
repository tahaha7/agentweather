import argparse
import json
import os
import re
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import TypedDict
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
from langgraph.graph import END, StateGraph

from src.features.features import build_features
from src.registry.registry import features_for, load_model, predict, read_index

ROOT = Path(__file__).resolve().parents[2]
HOURLY = ROOT / "data" / "processed" / "hourly_features.csv"
FRAME = ROOT / "data" / "processed" / "featured_features.csv"
LOGS = ROOT / "logs"
LEDGER = LOGS / "forecast_ledger.csv"
CALLS = LOGS / "agent_calls.csv"
DRIFT = LOGS / "drift_log.csv"
STATE = LOGS / "agent_state.json"
RETRAIN_FLAG = LOGS / "retrain.flag"

TARGETS = ["temperature", "aqi", "precipitation", "humidity", "wind_speed", "wind_direction"]
DRIFT_FEATURES = ["temperature", "humidity", "wind_speed", "aqi", "precipitation"]
PSI_LIMIT = 0.25
ERROR_LIMIT = 1.5


class AgentState(TypedDict, total=False):
    mode: str
    run_time: str
    valid_time: str
    forecast: dict
    alerts: list
    alert_text: dict
    report: str
    drift: list
    retrain: bool


def append_csv(path, rows):
    LOGS.mkdir(exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(path, mode="a", header=not path.exists(), index=False)


def latest_row():
    df = pd.read_csv(HOURLY, parse_dates=["time"]).sort_values("time").reset_index(drop=True)
    now = pd.Timestamp.now(tz="Asia/Karachi")
    past = df[df["time"] <= now].reset_index(drop=True)
    gaps = past["time"].diff().dt.total_seconds().div(3600)
    start = 0
    for i in range(len(past) - 1, 0, -1):
        if gaps.iloc[i] != 1.0:
            start = i
            break
    block = past.iloc[start:].reset_index(drop=True)
    featured = build_features(block)
    return block, featured.iloc[[-1]]


def forecast_agent(state):
    block, row = latest_row()
    run_time = datetime.now(ZoneInfo('Asia/Karachi'))
    valid = row["time"].iloc[0] + timedelta(hours=24)
    forecast = {}
    ledger = []
    for target in TARGETS:
        model, meta = load_model(target)
        value = float(np.asarray(predict(target, model, row)).ravel()[0])
        if target == "precipitation":
            value = max(value, 0.0)
        forecast[target] = round(value, 2)
        ledger.append({
            "time": run_time.isoformat(),
            "valid_time": valid.isoformat(),
            "metric": target,
            "forecast": round(value, 3),
            "model": meta["model"],
            "version": meta["version"],
            "source": "model",
        })
    latest = block.iloc[-1]
    for metric in ["uv_index", "rain_probability"]:
        value = float(latest[metric])
        forecast[metric] = round(value, 2)
        ledger.append({
            "time": run_time.isoformat(),
            "valid_time": valid.isoformat(),
            "metric": metric,
            "forecast": round(value, 3),
            "model": "persistence",
            "version": 0,
            "source": "persistence_no_trained_model_yet",
        })
    append_csv(LEDGER, ledger)
    print(f"forecast for {valid}: {forecast}")
    return {"run_time": run_time.isoformat(), "valid_time": valid.isoformat(), "forecast": forecast}


def check_alerts(forecast):
    alerts = []
    aqi = forecast["aqi"]
    if aqi > 300:
        alerts.append(("aqi", "hazardous", f"AQI {aqi:.0f} is hazardous"))
    elif aqi > 200:
        alerts.append(("aqi", "very_unhealthy", f"AQI {aqi:.0f} is very unhealthy"))
    elif aqi > 150:
        alerts.append(("aqi", "unhealthy", f"AQI {aqi:.0f} is unhealthy"))
    elif aqi > 100:
        alerts.append(("aqi", "sensitive", f"AQI {aqi:.0f} is unhealthy for sensitive groups"))
    if forecast["temperature"] >= 42:
        alerts.append(("temperature", "extreme_heat", f"temperature {forecast['temperature']:.1f}C is extreme heat"))
    elif forecast["temperature"] >= 38:
        alerts.append(("temperature", "heat", f"temperature {forecast['temperature']:.1f}C is very hot"))
    if forecast["precipitation"] >= 25:
        alerts.append(("precipitation", "heavy_rain", f"rain {forecast['precipitation']:.1f}mm is heavy"))
    elif forecast["precipitation"] >= 10:
        alerts.append(("precipitation", "rain", f"rain {forecast['precipitation']:.1f}mm expected"))
    if forecast["rain_probability"] >= 70:
        alerts.append(("rain_probability", "likely_rain", f"rain probability {forecast['rain_probability']:.0f}%"))
    if forecast["humidity"] >= 90:
        alerts.append(("humidity", "very_humid", f"humidity {forecast['humidity']:.0f}% is very high"))
    if forecast["uv_index"] >= 8:
        alerts.append(("uv_index", "very_high_uv", f"UV index {forecast['uv_index']:.1f} is very high"))
    elif forecast["uv_index"] >= 6:
        alerts.append(("uv_index", "high_uv", f"UV index {forecast['uv_index']:.1f} is high"))
    if forecast["wind_speed"] >= 60:
        alerts.append(("wind_speed", "storm_wind", f"wind {forecast['wind_speed']:.0f}km/h is storm level"))
    elif forecast["wind_speed"] >= 40:
        alerts.append(("wind_speed", "strong_wind", f"wind {forecast['wind_speed']:.0f}km/h is strong"))
    return [{"metric": m, "level": level, "detail": detail} for m, level, detail in alerts]


def find_numbers(text):
    text = re.sub(r"(\d),(?=\d)", r"\1", text)
    found = []
    for match in re.finditer(r"-?\d+(?:\.\d+)?", text):
        value = match.group()
        places = len(value.split(".")[1]) if "." in value else 0
        found.append((float(value), places))
    return found


def numbers_ok(prompt, text):
    given = [value for value, _ in find_numbers(prompt)]
    for value, places in find_numbers(text):
        step = 0.5 * 10 ** -places
        if not any(abs(g - value) <= step + 1e-9 for g in given):
            return False
    return True


def llm(agent, prompt):
    key = os.getenv("GROQ_API_KEY", "").strip()
    started = time.time()
    if not key:
        append_csv(CALLS, [{
            "time": datetime.now(ZoneInfo('Asia/Karachi')).isoformat(), "agent": agent,
            "prompt": prompt, "response": "", "latency_s": 0.0, "status": "fallback_no_key",
        }])
        return None
    try:
        resp = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": "openai/gpt-oss-120b", "temperature": 0.2,
                  "messages": [{"role": "user", "content": prompt}]},
            timeout=30,
        )
        resp.raise_for_status()
        text = resp.json()["choices"][0]["message"]["content"].strip()
        status = "ok"
        if text and not numbers_ok(prompt, text):
            status = "fallback_number_mismatch"
    except Exception as err:
        text = ""
        status = f"failed: {type(err).__name__}"
    append_csv(CALLS, [{
        "time": datetime.now(ZoneInfo('Asia/Karachi')).isoformat(), "agent": agent,
        "prompt": prompt, "response": text,
        "latency_s": round(time.time() - started, 3), "status": status,
    }])
    if status != "ok":
        return None
    return text or None


def alert_agent(state):
    alerts = check_alerts(state["forecast"])
    if not alerts:
        print("alerts: none")
        return {"alerts": [], "alert_text": {}}
    details = "; ".join(a["detail"] for a in alerts)
    prompt = (
        "Write a short weather alert for Karachi for tomorrow based on these hazards: "
        f"{details}. Give three short versions labelled Public:, Sensitive groups: and "
        "Outdoor workers:. Plain language, no hype. Do not use any numbers except "
        "the ones given above."
    )
    text = llm("alert", prompt)
    if text is None:
        text = (
            f"Public: {details}. Take care outdoors.\n"
            f"Sensitive groups: {details}. Limit outdoor exertion and keep medication handy.\n"
            f"Outdoor workers: {details}. Take breaks, hydrate, and use protective gear."
        )
    print(f"alerts: {details}")
    print(text)
    return {"alerts": alerts, "alert_text": {"text": text}}


def report_agent(state):
    f = state["forecast"]
    alerts = state.get("alerts", [])
    alert_line = "; ".join(a["detail"] for a in alerts) if alerts else "no hazards expected"
    prompt = (
        "Write a short news-style weather report for Karachi for tomorrow. "
        f"Temperature {f['temperature']}C, AQI {f['aqi']}, humidity {f['humidity']}%, "
        f"rain {f['precipitation']}mm with {f['rain_probability']}% rain probability, "
        f"UV index {f['uv_index']}, wind {f['wind_speed']}km/h from {f['wind_direction']} degrees. "
        f"Alerts: {alert_line}. Two short paragraphs, plain news tone. "
        "Do not use any numbers except the ones given above."
    )
    text = llm("report", prompt)
    if text is None:
        text = (
            f"Karachi weather tomorrow: temperature around {f['temperature']:.0f}C with humidity "
            f"near {f['humidity']:.0f}%. Air quality is expected at AQI {f['aqi']:.0f}. "
            f"Rain is forecast at {f['precipitation']:.1f}mm with a {f['rain_probability']:.0f}% "
            f"chance of rain, UV index {f['uv_index']:.1f}, and wind around {f['wind_speed']:.0f}km/h "
            f"from {f['wind_direction']:.0f} degrees.\n"
            f"Alerts: {alert_line}."
        )
    print("report:")
    print(text)
    return {"report": text}


def psi(expected, actual):
    breaks = np.unique(np.quantile(expected, np.linspace(0, 1, 11)))
    if len(breaks) < 3:
        return 0.0
    e_counts = np.histogram(expected, bins=breaks)[0] / len(expected)
    a_counts = np.histogram(actual, bins=breaks)[0] / len(actual)
    e_counts = np.clip(e_counts, 0.0001, None)
    a_counts = np.clip(a_counts, 0.0001, None)
    return float(np.sum((a_counts - e_counts) * np.log(a_counts / e_counts)))


def outage_rows(live, now):
    rows = []
    window = live[(live["time"] <= now) & (live["time"] > now - pd.Timedelta(hours=168))]
    cols = [c for c in ["temperature", "humidity", "precipitation", "rain_probability",
                        "wind_speed", "wind_direction", "uv_index", "aqi"]
            if c in live.columns]
    if "anomaly_flag" in window:
        for _, row in window[window["anomaly_flag"] == 1].iterrows():
            missing = [c for c in cols if pd.isna(row[c])]
            if not missing and "aqi_aqicn" in window and pd.isna(row["aqi_aqicn"]):
                missing = ["aqi_aqicn"]
            for metric in missing or ["unknown"]:
                rows.append({"time": row["time"].isoformat(), "metric": metric,
                             "drift_type": "outage", "score": None, "threshold": 3,
                             "action": "left_empty"})
    expected = pd.date_range(end=now.floor("h"), periods=168, freq="h")
    expected = expected[expected >= live["time"].min()]
    have = set(window["time"])
    for stamp in expected:
        if stamp not in have:
            rows.append({"time": stamp.isoformat(), "metric": "all",
                         "drift_type": "outage", "score": None, "threshold": 3,
                         "action": "missing_row"})
    if rows and DRIFT.exists():
        old = pd.read_csv(DRIFT)
        seen = set()
        for _, row in old[old["drift_type"] == "outage"].iterrows():
            seen.add((pd.Timestamp(row["time"]).isoformat(), row["metric"]))
        rows = [r for r in rows if (r["time"], r["metric"]) not in seen]
    return rows


def drift_agent(state):
    run_time = state["run_time"]
    rows = []
    train = pd.read_csv(FRAME, usecols=["time"] + DRIFT_FEATURES, parse_dates=["time"])
    train = train[train["time"] < "2025-11-17"]
    live_all = pd.read_csv(HOURLY, parse_dates=["time"]).sort_values("time")
    now = pd.Timestamp.now(tz="Asia/Karachi")
    live = live_all[(live_all["time"] <= now) & (live_all["time"] > now - pd.Timedelta(hours=168))]
    months = live["time"].dt.month.unique()
    train = train[train["time"].dt.month.isin(months)]
    for col in DRIFT_FEATURES:
        score = psi(train[col].dropna().values, live[col].dropna().values)
        action = "retrain" if score > PSI_LIMIT else "none"
        rows.append({"time": run_time, "metric": col, "drift_type": "data",
                     "score": round(score, 4), "threshold": PSI_LIMIT, "action": action})
        print(f"data drift {col}: psi {score:.3f} (limit {PSI_LIMIT})")
    index = read_index()
    if LEDGER.exists():
        ledger = pd.read_csv(LEDGER, parse_dates=["valid_time"])
        hourly = pd.read_csv(HOURLY, parse_dates=["time"]).set_index("time")
        now = pd.Timestamp.now(tz="Asia/Karachi")
        for target in TARGETS:
            past = ledger[(ledger["metric"] == target) & (ledger["valid_time"] <= now)]
            errors = []
            for _, entry in past.iterrows():
                valid = entry["valid_time"]
                if valid in hourly.index:
                    actual = float(hourly.loc[valid, target])
                    if target == "wind_direction":
                        diff = abs(actual - entry["forecast"]) % 360
                        errors.append(min(diff, 360 - diff))
                    else:
                        errors.append(abs(actual - entry["forecast"]))
            if len(errors) >= 10:
                recent = float(np.mean(errors[-48:]))
                ratio = recent / index[target]["mae"]
                action = "retrain" if ratio > ERROR_LIMIT else "none"
                rows.append({"time": run_time, "metric": target, "drift_type": "model",
                             "score": round(ratio, 4), "threshold": ERROR_LIMIT, "action": action})
                print(f"model drift {target}: recent mae {recent:.3f} vs validation {index[target]['mae']} ratio {ratio:.2f}")
            else:
                rows.append({"time": run_time, "metric": target, "drift_type": "model",
                             "score": None, "threshold": ERROR_LIMIT, "action": "insufficient_data"})
                print(f"model drift {target}: only {len(errors)} matched forecasts, need 10")
    outages = outage_rows(live_all, pd.Timestamp.now(tz="Asia/Karachi"))
    if outages:
        print(f"outages logged: {len(outages)}")
    rows.extend(outages)
    append_csv(DRIFT, rows)
    retrain = any(r["action"] == "retrain" for r in rows)
    if retrain:
        RETRAIN_FLAG.write_text(run_time)
        print("drift threshold crossed, retrain flag written to logs/retrain.flag")
    return {"drift": rows, "retrain": retrain}


def route(state):
    if state.get("mode") == "daily" or state.get("alerts"):
        return "report"
    return END


def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("forecast", forecast_agent)
    graph.add_node("alert", alert_agent)
    graph.add_node("drift", drift_agent)
    graph.add_node("report", report_agent)
    graph.set_entry_point("forecast")
    graph.add_edge("forecast", "alert")
    graph.add_edge("alert", "drift")
    graph.add_conditional_edges("drift", route, {"report": "report", END: END})
    graph.add_edge("report", END)
    return graph.compile()


def upload_logs():
    from src.features.fs_job import insert_frames

    LOGS.mkdir(exist_ok=True)
    staging = LOGS / "staging"
    staging.mkdir(exist_ok=True)
    spec = []
    plans = [
        ("forecast_ledger", LEDGER, ["time", "metric"], "time"),
        ("agent_calls", CALLS, ["time", "agent"], "time"),
        ("drift_log", DRIFT, ["time", "metric", "drift_type"], "time"),
    ]
    for name, path, key, event in plans:
        if not path.exists():
            print(f"{name}: no local log yet, skipped")
            continue
        frame = pd.read_csv(path)
        staged = staging / f"{name}.csv"
        frame.to_csv(staged, index=False)
        spec.append({
            "name": name, "csv": staged, "primary_key": key, "event_time": event,
            "time_cols": ["time"],
            "description": "AgentWeather " + name.replace("_", " "),
        })
    if spec:
        insert_frames("insert_logs", spec)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["hourly", "daily"], default="hourly")
    parser.add_argument("--upload-logs", action="store_true")
    args = parser.parse_args()
    app = build_graph()
    result = app.invoke({"mode": args.mode})
    LOGS.mkdir(exist_ok=True)
    STATE.write_text(json.dumps(result, indent=2, default=str))
    print(f"state saved to logs/agent_state.json, retrain={result.get('retrain')}")
    if args.upload_logs:
        try:
            upload_logs()
        except (Exception, SystemExit) as e:
            print(f"Hopsworks log upload skipped, local logs kept: {e}")


if __name__ == "__main__":
    main()
