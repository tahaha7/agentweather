import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT = Path(__file__).resolve().parent / "data"

UNITS = {
    "temperature": "C",
    "aqi": "",
    "precipitation": "mm",
    "humidity": "%",
    "wind_speed": "km/h",
    "wind_direction": "deg",
    "uv_index": "",
    "rain_probability": "%",
}

LABELS = {
    "temperature": "Temperature",
    "aqi": "AQI",
    "precipitation": "Precipitation",
    "humidity": "Humidity",
    "wind_speed": "Wind speed",
    "wind_direction": "Wind direction",
    "uv_index": "UV index",
    "rain_probability": "Rain probability",
}


def pick(local, snapshot):
    if local.exists():
        return local, "live local data"
    return snapshot, "snapshot bundled with the dashboard"


@st.cache_data
def load_csv(local, snapshot):
    path, origin = pick(ROOT / local, SNAPSHOT / snapshot)
    if not path.exists():
        return pd.DataFrame(), "missing"
    return pd.read_csv(path), origin


@st.cache_data
def load_registry():
    path, origin = pick(ROOT / "registry" / "index.json", SNAPSHOT / "registry_index.json")
    if not path.exists():
        return {}, "missing"
    return json.loads(path.read_text()), origin


@st.cache_data
def load_shap(target):
    path = ROOT / "reports" / "shap" / f"{target}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())


def aqi_label(value):
    if value <= 50:
        return "Good"
    if value <= 100:
        return "Moderate"
    if value <= 150:
        return "Unhealthy for sensitive groups"
    if value <= 200:
        return "Unhealthy"
    if value <= 300:
        return "Very unhealthy"
    return "Hazardous"


def forecast_panel(ledger):
    st.header("24h forecast")
    if ledger.empty:
        st.info("No forecasts logged yet.")
        return
    latest_time = ledger["time"].max()
    latest = ledger[ledger["time"] == latest_time]
    valid = latest["valid_time"].iloc[0]
    st.caption(f"Forecast made {latest_time} for {valid} (Karachi, 24h ahead)")
    cols = st.columns(4)
    for i, (_, row) in enumerate(latest.iterrows()):
        metric = row["metric"]
        unit = UNITS.get(metric, "")
        note = f"{row['model']} v{int(row['version'])}"
        if metric == "aqi":
            note = aqi_label(row["forecast"])
        if row["source"] != "model":
            note = "persistence, no trained model yet"
        cols[i % 4].metric(LABELS.get(metric, metric), f"{row['forecast']:.1f} {unit}", note)
    st.subheader("Forecast history")
    metric = st.selectbox("Metric", sorted(ledger["metric"].unique()), key="ledger_metric")
    view = ledger[ledger["metric"] == metric].copy()
    view["valid_time"] = pd.to_datetime(view["valid_time"])
    st.line_chart(view.set_index("valid_time")["forecast"])


def report_panel(calls):
    st.header("Weather report")
    if calls.empty:
        st.info("No agent calls logged yet.")
        return
    reports = calls[(calls["agent"] == "report") & (calls["response"].notna()) & (calls["response"] != "")]
    if reports.empty:
        st.info("No written report yet. The template fallback is used when no LLM key is set.")
        return
    last = reports.iloc[-1]
    st.caption(f"Written {last['time']} | status {last['status']} | latency {last['latency_s']}s")
    st.write(last["response"])
    alerts = calls[(calls["agent"] == "alert") & (calls["response"].notna()) & (calls["response"] != "")]
    if not alerts.empty:
        st.subheader("Latest alert text")
        st.write(alerts.iloc[-1]["response"])


def activity_panel(calls, ledger, drift):
    st.header("Agent activity")
    cols = st.columns(4)
    cols[0].metric("Forecasts logged", len(ledger))
    cols[1].metric("Agent calls", len(calls))
    cols[2].metric("Drift events", len(drift))
    failed = calls[~calls["status"].isin(["ok"])] if not calls.empty else calls
    cols[3].metric("Fallback / failed calls", len(failed))
    if not calls.empty:
        st.subheader("Calls by status")
        st.bar_chart(calls["status"].value_counts())
        st.subheader("Recent calls")
        st.dataframe(calls.tail(15)[["time", "agent", "status", "latency_s"]])


def failed_panel(calls):
    st.header("Failed and fallback calls")
    if calls.empty:
        st.info("No agent calls logged yet.")
        return
    failed = calls[~calls["status"].isin(["ok"])]
    if failed.empty:
        st.success("No failed or fallback calls.")
        return
    st.dataframe(failed[["time", "agent", "status", "latency_s"]])
    st.caption("fallback_no_key and fallback_number_mismatch mean the plain template was used instead of LLM text.")


def drift_panel(drift):
    st.header("Drift")
    if drift.empty:
        st.info("No drift events logged yet.")
        return
    st.bar_chart(drift["drift_type"].value_counts())
    scored = drift[drift["score"].notna()].copy()
    if not scored.empty:
        scored["time"] = pd.to_datetime(scored["time"])
        metric = st.selectbox("Metric", sorted(scored["metric"].unique()), key="drift_metric")
        view = scored[scored["metric"] == metric]
        st.line_chart(view.set_index("time")[["score", "threshold"]])
    st.subheader("Recent events")
    st.dataframe(drift.tail(20))


def eda_panel(hourly):
    st.header("EDA")
    monthly_path = ROOT / "reports" / "eda" / "monthly_means.csv"
    if monthly_path.exists():
        monthly = pd.read_csv(monthly_path)
        st.subheader("Monthly means, 4 years of history")
        st.line_chart(monthly.set_index("month")[["temperature", "aqi", "humidity"]])
        st.dataframe(monthly)
    persistence_path = ROOT / "reports" / "eda" / "persistence.csv"
    if persistence_path.exists():
        st.subheader("24h persistence (why the naive baseline is hard to beat)")
        st.dataframe(pd.read_csv(persistence_path))
    if not hourly.empty:
        st.subheader("Recent live hours")
        view = hourly.copy()
        view["time"] = pd.to_datetime(view["time"])
        cols = [c for c in ["temperature", "aqi", "aqi_aqicn", "humidity"] if c in view.columns]
        st.line_chart(view.set_index("time")[cols])


def shap_panel():
    st.header("SHAP")
    targets = ["temperature", "aqi", "precipitation", "humidity", "wind_speed", "wind_direction"]
    target = st.selectbox("Target", targets, key="shap_target")
    data = load_shap(target)
    if data is None:
        st.info("No SHAP report for this target yet.")
        return
    st.caption(f"Model {data['model']} v{data['version']}, {data['sample_rows']} test rows")
    frame = pd.DataFrame(data["top_features"]).set_index("feature")
    st.bar_chart(frame["mean_abs_shap"])
    png = ROOT / "reports" / "shap" / f"{target}.png"
    if png.exists():
        st.image(str(png))


def models_panel(registry):
    st.header("Models")
    results_path = ROOT / "reports" / "training" / "results.csv"
    if results_path.exists():
        st.subheader("Current models vs naive baseline")
        st.dataframe(pd.read_csv(results_path))
    families_path = ROOT / "reports" / "training" / "families.csv"
    if families_path.exists():
        st.subheader("Model families compared")
        st.dataframe(pd.read_csv(families_path))
    if registry:
        st.subheader("Registry")
        rows = []
        for target, meta in registry.items():
            rows.append({
                "target": target,
                "model": meta["model"],
                "version": meta["version"],
                "current": meta.get("current", True),
                "mae": meta["mae"],
                "rmse": meta["rmse"],
                "r2": meta["r2"],
                "train": f"{meta.get('train_start', '?')} to {meta.get('train_end', '?')}",
                "validation": f"{meta.get('validation_start', '?')} to {meta.get('validation_end', '?')}",
                "registered": meta["registered"],
            })
        st.dataframe(pd.DataFrame(rows))


def main():
    st.set_page_config(page_title="AgentWeather Karachi", layout="wide")
    st.title("AgentWeather - Karachi")
    st.caption("24h ahead forecasts for AQI, temperature, rain, humidity, UV and wind. "
               "Open-Meteo is my primary source, OpenWeather is the marked backup, "
               "Hawanama gives the ground AQI check.")
    ledger, ledger_origin = load_csv("logs/forecast_ledger.csv", "forecast_ledger.csv")
    calls, _ = load_csv("logs/agent_calls.csv", "agent_calls.csv")
    drift, _ = load_csv("logs/drift_log.csv", "drift_log.csv")
    hourly, _ = load_csv("data/processed/hourly_features.csv", "hourly_features.csv")
    registry, _ = load_registry()
    st.sidebar.caption(f"Data: {ledger_origin}")
    page = st.sidebar.radio("Page", ["Forecast", "Report", "Agents", "Drift", "EDA", "SHAP", "Models"])
    if page == "Forecast":
        forecast_panel(ledger)
    elif page == "Report":
        report_panel(calls)
    elif page == "Agents":
        activity_panel(calls, ledger, drift)
        failed_panel(calls)
    elif page == "Drift":
        drift_panel(drift)
    elif page == "EDA":
        eda_panel(hourly)
    elif page == "SHAP":
        shap_panel()
    else:
        models_panel(registry)


if __name__ == "__main__":
    main()
