import math
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.multioutput import MultiOutputRegressor

ROOT = Path(__file__).resolve().parents[2]
FRAME = ROOT / "data" / "processed" / "featured_features.csv"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports" / "training"
CUT = "2025-11-17"

FEATURES = [
    "temperature", "humidity", "precipitation", "wind_speed", "wind_direction", "aqi",
    "hour", "day_of_week", "month",
    "temp_6h_mean", "temp_1h_change", "humidity_6h_mean", "precip_6h_sum", "wind_6h_mean", "aqi_6h_mean",
    "temperature_lag24", "humidity_lag24", "precipitation_lag24", "wind_speed_lag24", "wind_direction_lag24", "aqi_lag24",
    "temp_24h_mean", "humidity_24h_mean", "wind_24h_mean", "aqi_24h_mean", "precip_24h_sum",
    "hour_sin", "hour_cos", "month_sin", "month_cos", "wind_dir_sin", "wind_dir_cos",
    "is_wet", "wet_24h_count",
]

WIND_EXTRA = [
    "temperature_lag48", "humidity_lag48", "precipitation_lag48", "wind_speed_lag48", "wind_direction_lag48", "aqi_lag48",
    "temp_168h_mean", "humidity_168h_mean", "wind_168h_mean", "aqi_168h_mean", "precip_168h_sum",
]

TARGETS = {
    "temperature": "temperature_target",
    "aqi": "aqi_target",
    "humidity": "humidity_target",
    "wind_speed": "wind_speed_target",
}

LAG = {
    "temperature": "temperature_lag24",
    "aqi": "aqi_lag24",
    "precipitation": "precipitation_lag24",
    "humidity": "humidity_lag24",
    "wind_speed": "wind_speed_lag24",
}


def make_models(multi=False):
    hgb = HistGradientBoostingRegressor(random_state=42)
    if multi:
        hgb = MultiOutputRegressor(hgb)
    return {
        "ridge": Ridge(),
        "random_forest": RandomForestRegressor(n_estimators=60, n_jobs=-1, random_state=42),
        "hist_gb": hgb,
    }


def score(y, pred):
    return {
        "mae": float(mean_absolute_error(y, pred)),
        "rmse": float(math.sqrt(mean_squared_error(y, pred))),
        "r2": float(r2_score(y, pred)),
    }


def circ_diff(a, b):
    d = np.abs(np.asarray(a) - np.asarray(b)) % 360
    return np.minimum(d, 360 - d)


def circ_score(y, pred):
    d = circ_diff(y, pred)
    return {"mae": float(d.mean()), "rmse": float(np.sqrt((d ** 2).mean())), "r2": None}


def main():
    df = pd.read_csv(FRAME, parse_dates=["time"])
    df = df.sort_values("time").reset_index(drop=True).iloc[24:]
    train = df[df["time"] < CUT]
    test = df[df["time"] >= CUT]
    MODELS.mkdir(exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    rows = []

    for name, target in TARGETS.items():
        feats = FEATURES + WIND_EXTRA if name == "wind_speed" else FEATURES
        tr = train.dropna(subset=[target] + feats)
        te = test.dropna(subset=[target] + feats)
        best = None
        for model_name, model in make_models().items():
            model.fit(tr[feats], tr[target])
            s = score(te[target], model.predict(te[feats]))
            if best is None or s["mae"] < best["score"]["mae"]:
                best = {"name": model_name, "model": model, "score": s}
        naive = score(te[target], te[LAG[name]])
        with open(MODELS / f"{name}.pkl", "wb") as f:
            pickle.dump(best["model"], f)
        rows.append({
            "target": name,
            "best_model": best["name"],
            "mae": round(best["score"]["mae"], 3),
            "rmse": round(best["score"]["rmse"], 3),
            "r2": round(best["score"]["r2"], 3),
            "naive_mae": round(naive["mae"], 3),
            "naive_rmse": round(naive["rmse"], 3),
            "naive_r2": round(naive["r2"], 3),
        })
        print(f"{name}: {best['name']} mae {best['score']['mae']:.3f} rmse {best['score']['rmse']:.3f} r2 {best['score']['r2']:.3f} (naive mae {naive['mae']:.3f} rmse {naive['rmse']:.3f} r2 {naive['r2']:.3f})")

    feats = FEATURES + WIND_EXTRA
    tr = train.dropna(subset=["precipitation_target"] + feats)
    te = test.dropna(subset=["precipitation_target"] + feats)
    wet_tr = (tr["precipitation_target"] > 0).astype(int)
    clf = HistGradientBoostingClassifier(random_state=42)
    clf.fit(tr[feats], wet_tr)
    reg = HistGradientBoostingRegressor(random_state=42)
    reg.fit(tr[feats], tr["precipitation_target"])
    p = clf.predict_proba(te[feats])[:, 1]
    pred = p * reg.predict(te[feats])
    s = score(te["precipitation_target"], pred)
    naive = score(te["precipitation_target"], te["precipitation_lag24"])
    with open(MODELS / "precipitation.pkl", "wb") as f:
        pickle.dump({"classifier": clf, "regressor": reg}, f)
    rows.insert(2, {
        "target": "precipitation",
        "best_model": "two_stage_hgb",
        "mae": round(s["mae"], 3),
        "rmse": round(s["rmse"], 3),
        "r2": round(s["r2"], 3),
        "naive_mae": round(naive["mae"], 3),
        "naive_rmse": round(naive["rmse"], 3),
        "naive_r2": round(naive["r2"], 3),
    })
    print(f"precipitation: two_stage_hgb mae {s['mae']:.3f} rmse {s['rmse']:.3f} r2 {s['r2']:.3f} (naive mae {naive['mae']:.3f} rmse {naive['rmse']:.3f} r2 {naive['r2']:.3f})")

    tr = train.dropna(subset=["wind_direction_target"])
    te = test.dropna(subset=["wind_direction_target"])
    y_tr = np.column_stack([np.sin(np.radians(tr["wind_direction_target"])), np.cos(np.radians(tr["wind_direction_target"]))])
    best = None
    for model_name, model in make_models(multi=True).items():
        model.fit(tr[FEATURES], y_tr)
        pred = model.predict(te[FEATURES])
        deg = np.degrees(np.arctan2(pred[:, 0], pred[:, 1])) % 360
        s = circ_score(te["wind_direction_target"], deg)
        if best is None or s["mae"] < best["score"]["mae"]:
            best = {"name": model_name, "model": model, "score": s}
    naive = circ_score(te["wind_direction_target"], te["wind_direction_lag24"])
    with open(MODELS / "wind_direction.pkl", "wb") as f:
        pickle.dump(best["model"], f)
    rows.append({
        "target": "wind_direction",
        "best_model": best["name"],
        "mae": round(best["score"]["mae"], 3),
        "rmse": round(best["score"]["rmse"], 3),
        "r2": None,
        "naive_mae": round(naive["mae"], 3),
        "naive_rmse": round(naive["rmse"], 3),
        "naive_r2": None,
    })
    print(f"wind_direction: {best['name']} mae {best['score']['mae']:.3f} rmse {best['score']['rmse']:.3f} (naive mae {naive['mae']:.3f} rmse {naive['rmse']:.3f})")

    results = pd.DataFrame(rows)
    results.to_csv(REPORTS / "results.csv", index=False)
    print(f"saved {len(rows)} models to models/ and results to reports/training/results.csv")


if __name__ == "__main__":
    main()
