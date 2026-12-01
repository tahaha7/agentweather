import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT / "data" / "processed" / "backfill_features.csv"
DEFAULT_OUT = ROOT / "reports" / "eda"

METRICS = [
    "aqi",
    "temperature",
    "precipitation",
    "humidity",
    "uv_index",
    "wind_speed",
    "wind_direction",
]

TARGETS = {
    "aqi": "aqi_target",
    "temperature": "temperature_target",
    "precipitation": "precipitation_target",
    "humidity": "humidity_target",
    "uv_index": "uv_index_target",
    "wind_speed": "wind_speed_target",
    "wind_direction": "wind_direction_target",
}

LABELS = {
    "aqi": "AQI (US)",
    "temperature": "Temperature (°C)",
    "precipitation": "Precipitation (mm)",
    "humidity": "Humidity (%)",
    "uv_index": "UV Index",
    "wind_speed": "Wind speed (km/h)",
    "wind_direction": "Wind direction (°)",
}

SECTORS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
EDGES = [0, 45, 90, 135, 180, 225, 270, 315, 360]
AQI_BINS = [0, 50, 100, 150, 200, 300, 500]
AQI_LABELS = ["Good", "Moderate", "USG", "Unhealthy", "Very unhealthy", "Hazardous"]


def load(path):
    df = pd.read_csv(path, parse_dates=["time"])
    df = df.sort_values("time").reset_index(drop=True)
    return df


def coverage(df):
    rows = len(df)
    start = df["time"].min()
    end = df["time"].max()
    expected = int((end - start).total_seconds() // 3600) + 1
    missing_hours = expected - rows
    return rows, start, end, expected, missing_hours


def describe(df):
    cols = [c for c in METRICS if df[c].notna().any()]
    table = df[cols].describe().T
    table["missing"] = df[cols].isna().sum()
    table["missing_pct"] = (df[cols].isna().mean() * 100).round(1)
    return table[["count", "mean", "std", "min", "25%", "50%", "75%", "max", "missing", "missing_pct"]]


def monthly(df):
    cols = ["temperature", "humidity", "precipitation", "wind_speed", "aqi"]
    table = df.groupby("month")[cols].mean()
    table["precip_total"] = df.groupby("month")["precipitation"].sum()
    table["wet_hours"] = df[df["precipitation"] > 0].groupby("month").size()
    table["wet_hours"] = table["wet_hours"].fillna(0).astype(int)
    return table


def hourly(df):
    cols = ["temperature", "humidity", "wind_speed", "aqi"]
    return df.groupby("hour")[cols].mean()


def persistence(df):
    rows = []
    for metric, target in TARGETS.items():
        paired = df[[metric, target]].dropna()
        if len(paired) < 100:
            rows.append({"metric": metric, "n": len(paired), "corr_24h": None, "mae_naive": None})
            continue
        corr = paired[metric].corr(paired[target])
        if metric == "wind_direction":
            corr = None
        diff = paired[metric] - paired[target]
        if metric == "wind_direction":
            diff = (diff + 180) % 360 - 180
        mae = diff.abs().mean()
        rows.append({"metric": metric, "n": len(paired), "corr_24h": round(corr, 3) if corr is not None else None, "mae_naive": round(mae, 3)})
    return pd.DataFrame(rows)


def correlations(df):
    cols = ["temperature", "humidity", "precipitation", "wind_speed", "pm2_5", "pm10", "aqi"]
    return df[cols].corr()


def aqi_categories(df):
    cats = pd.cut(df["aqi"], bins=AQI_BINS, labels=AQI_LABELS)
    counts = cats.value_counts().reindex(AQI_LABELS, fill_value=0)
    out = pd.DataFrame({"hours": counts, "pct": (counts / len(df) * 100).round(1)})
    return out


def wind_sectors(df):
    sectors = pd.cut(df["wind_direction"], bins=EDGES, labels=SECTORS, include_lowest=True)
    counts = sectors.value_counts().reindex(SECTORS, fill_value=0)
    out = pd.DataFrame({"hours": counts, "pct": (counts / len(df) * 100).round(1)})
    return out


def save_plot(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plots(df, monthly_table, hourly_table, corr_table, out):
    plot_dir = out / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(monthly_table.index, monthly_table["temperature"], marker="o")
    ax.set_xlabel("Month")
    ax.set_ylabel("Mean temperature (°C)")
    ax.set_title("Mean temperature by month, Karachi")
    ax.set_xticks(range(1, 13))
    save_plot(fig, plot_dir / "temperature_monthly.png")

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(monthly_table.index, monthly_table["aqi"], marker="o")
    ax.set_xlabel("Month")
    ax.set_ylabel("Mean AQI (US)")
    ax.set_title("Mean AQI by month, Karachi")
    ax.set_xticks(range(1, 13))
    save_plot(fig, plot_dir / "aqi_monthly.png")

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(hourly_table.index, hourly_table["temperature"], marker="o", label="Temperature")
    ax.set_xlabel("Hour")
    ax.set_ylabel("Temperature (°C)")
    ax.set_title("Mean temperature by hour of day, Karachi")
    ax.set_xticks(range(0, 24))
    save_plot(fig, plot_dir / "temperature_hourly.png")

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(hourly_table.index, hourly_table["aqi"], marker="o")
    ax.set_xlabel("Hour")
    ax.set_ylabel("Mean AQI (US)")
    ax.set_title("Mean AQI by hour of day, Karachi")
    ax.set_xticks(range(0, 24))
    save_plot(fig, plot_dir / "aqi_hourly.png")

    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for ax, col in zip(axes.flat, ["temperature", "humidity", "precipitation", "wind_speed", "aqi", "pm2_5"]):
        ax.hist(df[col].dropna(), bins=30)
        ax.set_title(LABELS.get(col, col))
    save_plot(fig, plot_dir / "distributions.png")

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(corr_table.values, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(corr_table.columns)))
    ax.set_xticklabels(corr_table.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr_table.index)))
    ax.set_yticklabels(corr_table.index)
    ax.set_title("Correlation between metrics")
    fig.colorbar(im, ax=ax)
    save_plot(fig, plot_dir / "correlations.png")

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(monthly_table.index, monthly_table["wet_hours"])
    ax.set_xlabel("Month")
    ax.set_ylabel("Hours with rain")
    ax.set_title("Wet hours by month, Karachi")
    ax.set_xticks(range(1, 13))
    save_plot(fig, plot_dir / "wet_hours_monthly.png")

    sectors = wind_sectors(df)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(sectors.index, sectors["hours"])
    ax.set_xlabel("Wind direction")
    ax.set_ylabel("Hours")
    ax.set_title("Wind direction, hours by sector")
    save_plot(fig, plot_dir / "wind_sectors.png")


def summary_text(df, rows, start, end, missing_hours, desc, month_table, hour_table, persist, corr, aqi_cats, sectors):
    lines = []
    lines.append("# EDA summary — AgentWeather, Karachi")
    lines.append("")
    lines.append(f"Source: backfill_features.csv, {rows} hourly rows, {start} to {end}.")
    lines.append(f"Expected hours in range: {rows + missing_hours}, missing hours: {missing_hours}.")
    lines.append("")
    lines.append("## Coverage gaps")
    for col in METRICS:
        n = int(df[col].isna().sum())
        lines.append(f"- {col}: {n} missing of {rows} ({n / rows * 100:.1f}%)")
    lines.append("")
    lines.append("## Ranges")
    for col in ["temperature", "humidity", "precipitation", "wind_speed", "aqi"]:
        lines.append(
            f"- {col}: mean {desc.loc[col, 'mean']:.2f}, min {desc.loc[col, 'min']:.2f}, "
            f"max {desc.loc[col, 'max']:.2f}, median {desc.loc[col, '50%']:.2f}"
        )
    lines.append("")
    lines.append("## Seasons")
    lines.append(f"- Hottest month: {month_table['temperature'].idxmax()} (mean {month_table['temperature'].max():.1f}°C)")
    lines.append(f"- Coldest month: {month_table['temperature'].idxmin()} (mean {month_table['temperature'].min():.1f}°C)")
    lines.append(f"- Worst AQI month: {month_table['aqi'].idxmax()} (mean {month_table['aqi'].max():.1f})")
    lines.append(f"- Cleanest AQI month: {month_table['aqi'].idxmin()} (mean {month_table['aqi'].min():.1f})")
    lines.append(f"- Wettest month: {month_table['precip_total'].idxmax()} ({month_table['precip_total'].max():.1f} mm)")
    lines.append("")
    lines.append("## Time of day")
    lines.append(f"- Warmest hour: {hour_table['temperature'].idxmax()}:00 (mean {hour_table['temperature'].max():.1f}°C)")
    lines.append(f"- Coolest hour: {hour_table['temperature'].idxmin()}:00 (mean {hour_table['temperature'].min():.1f}°C)")
    lines.append(f"- Highest AQI hour: {hour_table['aqi'].idxmax()}:00 (mean {hour_table['aqi'].max():.1f})")
    lines.append(f"- Lowest AQI hour: {hour_table['aqi'].idxmin()}:00 (mean {hour_table['aqi'].min():.1f})")
    lines.append("")
    lines.append("## 24-hour persistence (naive baseline strength)")
    for _, row in persist.iterrows():
        if pd.isna(row["corr_24h"]) and row["n"] >= 100:
            lines.append(f"- {row['metric']}: naive MAE {row['mae_naive']} (circular, no linear corr)")
        elif pd.isna(row["corr_24h"]):
            lines.append(f"- {row['metric']}: no history to compare")
        else:
            lines.append(f"- {row['metric']}: corr {row['corr_24h']}, naive MAE {row['mae_naive']}")
    lines.append("")
    lines.append("## AQI categories")
    for label, row in aqi_cats.iterrows():
        lines.append(f"- {label}: {int(row['hours'])} hours ({row['pct']}%)")
    lines.append("")
    lines.append("## Wind")
    top = sectors["hours"].idxmax()
    lines.append(f"- Prevailing direction: {top} ({sectors.loc[top, 'hours']} hours, {sectors.loc[top, 'pct']}%)")
    lines.append("")
    lines.append("## What this means for training")
    lines.append("- Temperature is almost perfectly persistent over 24h, so the naive baseline will be hard to beat on it.")
    lines.append("- Precipitation is nearly all zeros, so a plain regression on mm will mostly predict dry hours.")
    lines.append("- UV index and rain probability have no history here, so they can only be trained once live data builds up.")
    lines.append("- Wind direction is circular, so it needs a sin/cos encoding before training.")
    lines.append("- AQI tracks PM2.5 almost exactly because it is converted from it, so keep only one of them as a feature.")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args()

    df = load(args.input)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows, start, end, expected, missing_hours = coverage(df)
    desc = describe(df)
    month_table = monthly(df)
    hour_table = hourly(df)
    persist = persistence(df)
    corr = correlations(df)
    aqi_cats = aqi_categories(df)
    sectors = wind_sectors(df)

    desc.to_csv(out / "describe.csv")
    month_table.to_csv(out / "monthly_means.csv")
    hour_table.to_csv(out / "hourly_means.csv")
    persist.to_csv(out / "persistence.csv", index=False)
    corr.to_csv(out / "correlations.csv")
    aqi_cats.to_csv(out / "aqi_categories.csv")
    sectors.to_csv(out / "wind_sectors.csv")

    text = summary_text(df, rows, start, end, missing_hours, desc, month_table, hour_table, persist, corr, aqi_cats, sectors)
    (out / "summary.md").write_text(text)
    plots(df, month_table, hour_table, corr, out)

    print(text)


if __name__ == "__main__":
    main()
