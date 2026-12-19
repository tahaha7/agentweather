import json
import pickle
from pathlib import Path

import pandas as pd

from src.training.optimise import (CANDIDATES, feat_sets, fit_precip, load, make,
                                   target_col, y_values)
from src.training.train import FEATURES, MODELS, REPORTS, WIND_EXTRA

OLD = {
    "temperature": 0.726, "aqi": 14.038, "precipitation": 0.014,
    "humidity": 7.123, "wind_speed": 2.349, "wind_direction": 22.525,
}
MARGIN = 0.001


def main():
    opt = pd.read_csv(REPORTS / "optimisation.csv")
    opt = opt[opt["mae"].notna()]
    results = pd.read_csv(REPORTS / "results.csv")
    df = load()
    for name, old_mae in OLD.items():
        rows = opt[opt["target"] == name].sort_values("mae")
        best = rows.iloc[0]
        print(f"{name}: old {old_mae} best new {best['model']} {best['mae']:.4f} ({best['detail']})")
        if best["mae"] >= old_mae * (1 - MARGIN):
            print(f"{name}: not better enough, kept current model")
            continue
        detail = json.loads(best["detail"]) if str(best["detail"]).startswith("{") else {}
        set_name = detail.pop("feats", "base")
        feats = feat_sets(name)[set_name] if set_name in feat_sets(name) else FEATURES + WIND_EXTRA
        target = target_col(name)
        full = df.dropna(subset=[target] + feats)
        if name == "precipitation":
            shrink = detail.pop("shrink", 1.0)
            model = fit_precip(detail, shrink, full, feats)
            model["feats"] = feats
        elif best["model"] in ("ridge", "hist_gb", "random_forest", "extra_trees"):
            model = make(name, best["model"], detail)
            model.fit(full[feats], y_values(name, full))
        else:
            print(f"{name}: winner is {best['model']}, all-data refit not wired, kept candidate as-is")
            cand = CANDIDATES / f"{name}_{best['model']}.pkl"
            with open(cand, "rb") as f:
                model = pickle.load(f)["model"]
        with open(MODELS / f"{name}.pkl", "wb") as f:
            pickle.dump(model, f)
        results.loc[results["target"] == name, ["best_model", "mae", "rmse", "r2"]] = [
            best["model"], round(float(best["mae"]), 3), round(float(best["rmse"]), 3),
            None if pd.isna(best["r2"]) else round(float(best["r2"]), 3),
        ]
        print(f"{name}: promoted {best['model']}, refit on all {len(full)} rows, results.csv updated")
    results.to_csv(REPORTS / "results.csv", index=False)
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
