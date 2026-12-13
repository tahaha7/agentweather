import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import shap

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.registry.registry import CUT, FRAME, TARGET_COLS, features_for, load_model, read_index

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports" / "shap"
SAMPLE = 2000


def shap_values(target, model, frame):
    feats = features_for(target)
    x = frame[feats]
    if target == "precipitation":
        explainer = shap.TreeExplainer(model["regressor"])
        values = explainer.shap_values(x)
        return feats, np.asarray(values)
    if hasattr(model, "estimators_"):
        parts = []
        for est in model.estimators_:
            explainer = shap.LinearExplainer(est, x)
            values = np.asarray(explainer.shap_values(x), dtype=float)
            if values.ndim == 3:
                values = values[:, :, 0]
            parts.append(np.abs(values))
        return feats, np.mean(parts, axis=0)
    if type(model).__name__ in ("HistGradientBoostingRegressor", "RandomForestRegressor"):
        explainer = shap.TreeExplainer(model)
        values = explainer.shap_values(x)
        return feats, np.asarray(values)
    explainer = shap.LinearExplainer(model, x)
    values = np.asarray(explainer.shap_values(x), dtype=float)
    if values.ndim == 3:
        values = np.abs(values).mean(axis=2)
    return feats, values


def main():
    df = pd.read_csv(FRAME, parse_dates=["time"])
    df = df.sort_values("time").reset_index(drop=True).iloc[24:]
    test = df[df["time"] >= CUT]
    OUT.mkdir(parents=True, exist_ok=True)
    index = read_index()
    for target in index:
        model, meta = load_model(target)
        te = test.dropna(subset=[TARGET_COLS[target]] + features_for(target))
        sample = te.sample(n=min(SAMPLE, len(te)), random_state=42)
        feats, values = shap_values(target, model, sample)
        mean_abs = np.abs(values).mean(axis=0)
        ranked = sorted(zip(feats, mean_abs), key=lambda pair: pair[1], reverse=True)
        report = {
            "target": target,
            "model": meta["model"],
            "version": meta["version"],
            "sample_rows": int(len(sample)),
            "top_features": [
                {"feature": name, "mean_abs_shap": round(float(w), 4)} for name, w in ranked[:10]
            ],
        }
        (OUT / f"{target}.json").write_text(json.dumps(report, indent=2))
        top = ranked[:10][::-1]
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.barh([name for name, _ in top], [float(w) for _, w in top])
        ax.set_xlabel("mean |SHAP value|")
        ax.set_title(f"{target} ({meta['model']} v{meta['version']})")
        fig.tight_layout()
        fig.savefig(OUT / f"{target}.png", dpi=120)
        plt.close(fig)
        print(f"{target}: top feature {ranked[0][0]} mean|shap| {ranked[0][1]:.4f}, saved reports/shap/{target}.json and .png")


if __name__ == "__main__":
    main()
