import argparse
import json
import os
import pickle
import shutil
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from src.training.train import FEATURES, WIND_EXTRA

ROOT = Path(__file__).resolve().parents[2]
FRAME = ROOT / "data" / "processed" / "featured_features.csv"
MODELS = ROOT / "models"
RESULTS = ROOT / "reports" / "training" / "results.csv"
REGISTRY = ROOT / "registry"
INDEX = REGISTRY / "index.json"
CUT = "2025-11-17"

PROJECT = "agentweather_khi_online"
CRED = "custom.hopsworks"

TARGET_COLS = {
    "temperature": "temperature_target",
    "aqi": "aqi_target",
    "precipitation": "precipitation_target",
    "humidity": "humidity_target",
    "wind_speed": "wind_speed_target",
    "wind_direction": "wind_direction_target",
}


def features_for(target):
    if target in ("wind_speed", "precipitation"):
        return FEATURES + WIND_EXTRA
    return FEATURES


def read_index():
    if INDEX.exists():
        return json.loads(INDEX.read_text())
    return {}


def fitted_features(target, current):
    path = REGISTRY / target / f"v{current['version']}" / "model.pkl"
    if not path.exists():
        return None
    with open(path, "rb") as f:
        model = pickle.load(f)
    if isinstance(model, dict):
        model = model.get("classifier") or model.get("regressor")
    names = getattr(model, "feature_names_in_", None)
    return list(names) if names is not None else None


def register():
    results = pd.read_csv(RESULTS)
    index = read_index()
    for _, row in results.iterrows():
        target = row["target"]
        meta = {
            "target": target,
            "model": row["best_model"],
            "mae": float(row["mae"]),
            "rmse": float(row["rmse"]),
            "r2": None if pd.isna(row["r2"]) else float(row["r2"]),
            "naive_mae": float(row["naive_mae"]),
            "naive_rmse": float(row["naive_rmse"]),
            "features": features_for(target),
            "train_start": "2022-11-17",
            "train_end": CUT,
            "validation_start": CUT,
            "validation_end": "2026-11-16",
            "current": True,
            "registered": str(date.today()),
        }
        current = index.get(target)
        same_features = current and fitted_features(target, current) == meta["features"]
        if same_features and current["model"] == meta["model"] and current["mae"] == meta["mae"]:
            print(f"{target}: v{current['version']} already registered")
            continue
        if same_features and meta["mae"] >= current["mae"]:
            print(f"{target}: kept v{current['version']} ({current['model']}, mae {current['mae']}), "
                  f"new {meta['model']} mae {meta['mae']} is not better")
            continue
        version = current["version"] + 1 if current else 1
        if current:
            old_path = REGISTRY / target / f"v{current['version']}" / "metrics.json"
            if old_path.exists():
                old = json.loads(old_path.read_text())
                old["current"] = False
                old_path.write_text(json.dumps(old, indent=2))
        folder = REGISTRY / target / f"v{version}"
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copy(MODELS / f"{target}.pkl", folder / "model.pkl")
        meta["version"] = version
        (folder / "metrics.json").write_text(json.dumps(meta, indent=2))
        index[target] = meta
        print(f"{target}: registered v{version} ({meta['model']}, mae {meta['mae']})")
    REGISTRY.mkdir(exist_ok=True)
    INDEX.write_text(json.dumps(index, indent=2))
    return index


def load_model(target):
    index = read_index()
    meta = index[target]
    path = REGISTRY / target / f"v{meta['version']}" / "model.pkl"
    with open(path, "rb") as f:
        model = pickle.load(f)
    return model, meta


def predict(target, model, frame):
    feats = features_for(target)
    if target == "precipitation":
        p = model["classifier"].predict_proba(frame[feats])[:, 1]
        return model.get("shrink", 1.0) * p * np.clip(model["regressor"].predict(frame[feats]), 0, None)
    pred = model.predict(frame[feats])
    if target == "wind_direction":
        return np.degrees(np.arctan2(pred[:, 0], pred[:, 1])) % 360
    return pred


def errors(target, actual, pred):
    if target == "wind_direction":
        d = np.abs(np.asarray(actual) - np.asarray(pred)) % 360
        return np.minimum(d, 360 - d)
    return np.abs(np.asarray(actual) - np.asarray(pred))


def top_features(target, model, frame):
    feats = features_for(target)
    if target == "precipitation":
        model = model["regressor"]
    sample = frame.sample(n=min(2000, len(frame)), random_state=42)
    if target == "wind_direction":
        y = np.column_stack([
            np.sin(np.radians(sample[TARGET_COLS[target]])),
            np.cos(np.radians(sample[TARGET_COLS[target]])),
        ])
    else:
        y = sample[TARGET_COLS[target]]
    result = permutation_importance(
        model, sample[feats], y,
        n_repeats=5, random_state=42, scoring="neg_mean_absolute_error",
    )
    ranked = sorted(zip(feats, result.importances_mean), key=lambda pair: pair[1], reverse=True)
    return [{"feature": name, "weight": round(float(w), 4)} for name, w in ranked[:10]]


def evaluate(index):
    df = pd.read_csv(FRAME, parse_dates=["time"])
    df = df.sort_values("time").reset_index(drop=True).iloc[24:]
    test = df[df["time"] >= CUT]
    report = {}
    for target in index:
        model, meta = load_model(target)
        te = test.dropna(subset=[TARGET_COLS[target]] + features_for(target)).copy()
        te["error"] = errors(target, te[TARGET_COLS[target]], predict(target, model, te))
        monthly = te.groupby(te["time"].dt.month)["error"].mean()
        report[target] = {
            "version": meta["version"],
            "model": meta["model"],
            "test_rows": int(len(te)),
            "mae": round(float(te["error"].mean()), 3),
            "monthly_mae": {str(int(m)): round(float(v), 3) for m, v in monthly.items()},
            "top_features": top_features(target, model, te),
        }
        print(f"{target}: test mae {report[target]['mae']} over {len(te)} rows")
    (REGISTRY / "evaluation.json").write_text(json.dumps(report, indent=2))
    return report


def login():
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
    import hopsworks

    return hopsworks.login(project=PROJECT, api_key_value=api_key)


def upload(index):
    project = login()
    mr = project.get_model_registry()
    for target, meta in index.items():
        existing = [m.version for m in mr.get_models(f"agentweather_{target}")]
        if meta["version"] in existing:
            print(f"{target}: v{meta['version']} already in Hopsworks, skipped")
            continue
        metrics = {"mae": meta["mae"], "rmse": meta["rmse"]}
        if meta["r2"] is not None:
            metrics["r2"] = meta["r2"]
        model = mr.python.create_model(
            name=f"agentweather_{target}",
            version=meta["version"],
            metrics=metrics,
            description=f"Karachi {target} 24h ahead, {meta['model']}",
        )
        folder = REGISTRY / target / f"v{meta['version']}"
        model.save(str(folder))
        print(f"{target}: uploaded v{meta['version']} to Hopsworks model registry")
    print("HOPSWORKS MODEL UPLOAD OK")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--upload", action="store_true")
    args = parser.parse_args()
    index = register()
    evaluate(index)
    if args.upload:
        try:
            upload(index)
        except (Exception, SystemExit) as e:
            print(f"Hopsworks upload skipped, local registry kept: {e}")


if __name__ == "__main__":
    main()
