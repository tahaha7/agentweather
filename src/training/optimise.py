import argparse
import itertools
import json
import pickle
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import (ExtraTreesRegressor, HistGradientBoostingClassifier,
                              HistGradientBoostingRegressor, RandomForestRegressor)
from sklearn.linear_model import Ridge
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.training.train import CUT, FEATURES, FRAME, LAG, MODELS, REPORTS, TARGETS, WIND_EXTRA, circ_score, score

VAL_CUT = "2024-11-17"
OUT = REPORTS / "optimisation.csv"
CANDIDATES = MODELS / "candidates"
TARGET_ORDER = ["temperature", "aqi", "precipitation", "humidity", "wind_speed", "wind_direction"]


def load():
    df = pd.read_csv(FRAME, parse_dates=["time"])
    df = df.sort_values("time").reset_index(drop=True).iloc[24:]
    return df


def target_col(name):
    return TARGETS.get(name, name + "_target")


def y_values(name, frame):
    if name == "wind_direction":
        return np.column_stack([
            np.sin(np.radians(frame["wind_direction_target"])),
            np.cos(np.radians(frame["wind_direction_target"])),
        ])
    return frame[target_col(name)].values


def grade(name, frame, pred):
    y = frame[target_col(name)]
    if name == "wind_direction":
        deg = np.degrees(np.arctan2(pred[:, 0], pred[:, 1])) % 360
        return circ_score(y, deg)
    return score(y, np.asarray(pred).ravel())


def feat_sets(name):
    base = FEATURES + WIND_EXTRA if name == "wind_speed" else FEATURES
    sets = {"base": base}
    if name != "wind_speed":
        sets["long"] = FEATURES + WIND_EXTRA
    return sets


def make(name, kind, params):
    multi = name == "wind_direction"
    if kind == "ridge":
        model = make_pipeline(StandardScaler(), Ridge(**params))
    elif kind == "hist_gb":
        model = HistGradientBoostingRegressor(random_state=42, **params)
    elif kind == "random_forest":
        model = RandomForestRegressor(n_jobs=4, random_state=42, **params)
    elif kind == "extra_trees":
        model = ExtraTreesRegressor(n_jobs=4, random_state=42, **params)
    else:
        raise ValueError(kind)
    if multi:
        model = MultiOutputRegressor(model)
    return model


GRIDS = {
    "ridge": [{"alpha": a} for a in [0.1, 1.0, 10.0, 100.0, 1000.0]],
    "hist_gb": [
        {"learning_rate": lr, "max_iter": it, "max_leaf_nodes": leaf,
         "min_samples_leaf": msl, "l2_regularization": l2}
        for lr, it, leaf, msl, l2 in [
            (0.1, 100, 31, 20, 0.0),
            (0.05, 300, 31, 20, 0.0),
            (0.05, 300, 15, 20, 0.1),
            (0.05, 500, 31, 40, 0.1),
            (0.03, 500, 31, 20, 0.0),
            (0.03, 800, 15, 20, 0.1),
            (0.08, 200, 63, 20, 0.0),
            (0.05, 300, 63, 40, 1.0),
            (0.02, 800, 31, 20, 0.1),
            (0.05, 300, 31, 10, 0.0),
        ]
    ],
    "random_forest": [
        {"n_estimators": 150, "max_depth": d, "min_samples_leaf": m}
        for d, m in [(None, 2), (24, 2), (16, 2)]
    ],
    "extra_trees": [
        {"n_estimators": 150, "max_depth": d, "min_samples_leaf": m}
        for d, m in [(None, 2), (24, 2)]
    ],
}


def log_row(row):
    REPORTS.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame([row])
    frame.to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
    print(row, flush=True)


def done_keys():
    if not OUT.exists():
        return set()
    old = pd.read_csv(OUT)
    return set(zip(old["target"], old["stage"], old["model"], old["detail"].astype(str)))


def fit_precip(params, shrink, train, feats):
    wet = (train["precipitation_target"] > 0).astype(int)
    clf = HistGradientBoostingClassifier(random_state=42, **params)
    clf.fit(train[feats], wet)
    reg = HistGradientBoostingRegressor(random_state=42, **params)
    reg.fit(train[feats], train["precipitation_target"])
    return {"classifier": clf, "regressor": reg, "shrink": shrink}


def predict_precip(model, frame, feats):
    p = model["classifier"].predict_proba(frame[feats])[:, 1]
    return model.get("shrink", 1.0) * p * np.clip(model["regressor"].predict(frame[feats]), 0, None)


def classical_target(name, df):
    target = target_col(name)
    train_all = df[df["time"] < CUT]
    test = df[df["time"] >= CUT]
    fit_part = train_all[train_all["time"] < VAL_CUT]
    val = train_all[train_all["time"] >= VAL_CUT]
    tried = []

    if name == "precipitation":
        for set_name, feats in feat_sets(name).items():
            tr = fit_part.dropna(subset=[target] + feats)
            va = val.dropna(subset=[target] + feats)
            for params in GRIDS["hist_gb"]:
                model = fit_precip(params, 1.0, tr, feats)
                raw = predict_precip(model, va, feats)
                for shrink in [0.4, 0.6, 0.8, 1.0]:
                    s = score(va[target], shrink * raw)
                    tried.append((s["mae"], "two_stage_hgb", set_name, {**params, "shrink": shrink}))
        tried.sort(key=lambda item: item[0])
        print(f"{name} best val {tried[0]}", flush=True)
        for mae, kind, set_name, params in tried[:3]:
            feats = feat_sets(name)[set_name]
            tr = train_all.dropna(subset=[target] + feats)
            te = test.dropna(subset=[target] + feats)
            shrink = params.pop("shrink")
            model = fit_precip(params, shrink, tr, feats)
            s = score(te[target], predict_precip(model, te, feats))
            log_row({"target": name, "stage": "classical_test", "model": kind,
                     "detail": json.dumps({"feats": set_name, **params, "shrink": shrink}),
                     "val_mae": round(mae, 4), "mae": round(s["mae"], 4),
                     "rmse": round(s["rmse"], 4), "r2": round(s["r2"], 4)})
            save_candidate(name, kind, set_name, {**params, "shrink": shrink}, model, s)
        return

    for set_name, feats in feat_sets(name).items():
        tr = fit_part.dropna(subset=[target] + feats)
        va = val.dropna(subset=[target] + feats)
        for kind, grid in GRIDS.items():
            for params in grid:
                started = time.time()
                model = make(name, kind, params)
                model.fit(tr[feats], y_values(name, tr))
                s = grade(name, va, model.predict(va[feats]))
                tried.append((s["mae"], kind, set_name, params))
                print(f"{name} {kind} {set_name} {params} val mae {s['mae']:.4f} "
                      f"({time.time() - started:.0f}s)", flush=True)
    tried.sort(key=lambda item: item[0])
    print(f"{name} best val {tried[0]}", flush=True)
    seen = set()
    picked = []
    for item in tried:
        if item[1] not in seen:
            seen.add(item[1])
            picked.append(item)
        if len(picked) == 4:
            break
    for mae, kind, set_name, params in picked:
        feats = feat_sets(name)[set_name]
        tr = train_all.dropna(subset=[target] + feats)
        te = test.dropna(subset=[target] + feats)
        model = make(name, kind, params)
        model.fit(tr[feats], y_values(name, tr))
        s = grade(name, te, model.predict(te[feats]))
        log_row({"target": name, "stage": "classical_test", "model": kind,
                 "detail": json.dumps({"feats": set_name, **params}),
                 "val_mae": round(mae, 4), "mae": round(s["mae"], 4),
                 "rmse": round(s["rmse"], 4),
                 "r2": None if s["r2"] is None else round(s["r2"], 4)})
        save_candidate(name, kind, set_name, params, model, s)


def save_candidate(name, kind, set_name, params, model, s):
    CANDIDATES.mkdir(parents=True, exist_ok=True)
    path = CANDIDATES / f"{name}_{kind}.pkl"
    with open(path, "wb") as f:
        pickle.dump({"model": model, "kind": kind, "feats": set_name,
                     "params": params, "score": s}, f)


CORE = ["temperature", "humidity", "precipitation", "wind_speed", "wind_direction", "aqi",
        "hour_sin", "hour_cos", "month_sin", "month_cos",
        "temperature_lag24", "humidity_lag24", "aqi_lag24", "wind_speed_lag24",
        "temp_24h_mean", "humidity_24h_mean", "aqi_24h_mean", "wind_24h_mean"]


def sarimax_target(name, df):
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    from src.training.families import SarimaxModel

    target = target_col(name)
    feats = CORE
    train = df[df["time"] < CUT].dropna(subset=[target] + feats).reset_index(drop=True)
    test = df[df["time"] >= CUT].dropna(subset=[target] + feats).reset_index(drop=True)
    mu = train[feats].mean().values
    sd = train[feats].std().replace(0, 1).values
    x_tr = (train[feats].values - mu) / sd
    x_te = (test[feats].values - mu) / sd
    y_tr = y_values(name, train)
    if y_tr.ndim == 1:
        y_tr = y_tr.reshape(-1, 1)
    for label, order, seasonal in [
        ("full_fourier", (2, 0, 1), (0, 0, 0, 0)),
    ]:
        if (name, "sarimax_test", "sarimax", label) in done_keys():
            print(f"{name} sarimax {label} already done", flush=True)
            continue
        started = time.time()
        preds, consts, betas = [], [], []
        try:
            for j in range(y_tr.shape[1]):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model = SARIMAX(y_tr[:, j], exog=x_tr, order=order,
                                    seasonal_order=seasonal, trend="c",
                                    enforce_stationarity=False, enforce_invertibility=False)
                    fitted = model.fit(disp=False, maxiter=80)
                    pred = fitted.get_prediction(
                        start=len(train), end=len(train) + len(test) - 1,
                        exog=x_te).predicted_mean
                preds.append(np.asarray(pred))
                params = np.asarray(fitted.params)
                consts.append(float(params[0]))
                betas.append(params[1:1 + len(feats)])
        except Exception as err:
            log_row({"target": name, "stage": "sarimax_test", "model": "sarimax",
                     "detail": label + " failed " + type(err).__name__,
                     "val_mae": None, "mae": None, "rmse": None, "r2": None})
            continue
        pred = np.column_stack(preds)
        if name == "precipitation":
            pred = np.clip(pred, 0, None)
        s = grade(name, test, pred)
        log_row({"target": name, "stage": "sarimax_test", "model": "sarimax",
                 "detail": label, "val_mae": None, "mae": round(s["mae"], 4),
                 "rmse": round(s["rmse"], 4),
                 "r2": None if s["r2"] is None else round(s["r2"], 4)})
        print(f"{name} sarimax {label} mae {s['mae']:.4f} ({time.time() - started:.0f}s)", flush=True)
        wrapper = SarimaxModel(np.array(consts), np.column_stack(betas), mu, sd, feats)
        save_candidate(name, "sarimax_" + label, "core", {}, wrapper, s)


SEQ = 48
HIDDEN = 64
EPOCHS = 12


def build_net(n_in, n_out):
    import torch
    from torch import nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(n_in, HIDDEN, num_layers=2, dropout=0.1, batch_first=True)
            self.head = nn.Linear(HIDDEN, n_out)

        def forward(self, x):
            y, _ = self.lstm(x)
            return self.head(y[:, -1])

    return Net()


def lstm_target(name, df):
    import torch
    from torch import nn

    from src.training.families import LstmModel

    if (name, "lstm_test", "lstm", "seq48_h64_l2_e12") in done_keys():
        print(f"{name} lstm already done", flush=True)
        return
    target = target_col(name)
    feats = FEATURES + WIND_EXTRA
    train = df[df["time"] < CUT].dropna(subset=[target] + feats).reset_index(drop=True)
    test = df[df["time"] >= CUT].dropna(subset=[target] + feats).reset_index(drop=True)
    mu = train[feats].mean().values
    sd = train[feats].std().replace(0, 1).values
    y_tr = y_values(name, train)
    if y_tr.ndim == 1:
        y_tr = y_tr.reshape(-1, 1)
    y_mu = y_tr.mean(axis=0)
    y_sd = y_tr.std(axis=0)
    y_sd[y_sd == 0] = 1
    x = ((train[feats].astype(float).values - mu) / sd).astype(np.float32)
    windows = np.lib.stride_tricks.sliding_window_view(x, SEQ, axis=0)
    x_seq = np.ascontiguousarray(windows.transpose(0, 2, 1))
    y_seq = ((y_tr[SEQ - 1:] - y_mu) / y_sd).astype(np.float32)
    torch.manual_seed(42)
    torch.set_num_threads(4)
    net = build_net(len(feats), y_tr.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=0.002)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    loss_fn = nn.MSELoss()
    x_t = torch.tensor(x_seq)
    y_t = torch.tensor(y_seq)
    started = time.time()
    for epoch in range(EPOCHS):
        net.train()
        perm = torch.randperm(len(x_t))
        total = 0.0
        for i in range(0, len(x_t), 128):
            idx = perm[i:i + 128]
            opt.zero_grad()
            loss = loss_fn(net(x_t[idx]), y_t[idx])
            loss.backward()
            opt.step()
            total += float(loss) * len(idx)
        sched.step()
        print(f"{name} lstm epoch {epoch + 1} loss {total / len(x_t):.4f} "
              f"({time.time() - started:.0f}s)", flush=True)
    joined = pd.concat([train.tail(SEQ - 1), test], ignore_index=True)
    x_te_raw = ((joined[feats].astype(float).values - mu) / sd).astype(np.float32)
    windows = np.lib.stride_tricks.sliding_window_view(x_te_raw, SEQ, axis=0)
    x_te = torch.tensor(np.ascontiguousarray(windows.transpose(0, 2, 1)))
    net.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(x_te), 512):
            preds.append(net(x_te[i:i + 512]).numpy())
    pred = np.vstack(preds) * y_sd + y_mu
    if name == "precipitation":
        pred = np.clip(pred, 0, None)
    s = grade(name, test, pred)
    log_row({"target": name, "stage": "lstm_test", "model": "lstm",
             "detail": "seq48_h64_l2_e12", "val_mae": None,
             "mae": round(s["mae"], 4), "rmse": round(s["rmse"], 4),
             "r2": None if s["r2"] is None else round(s["r2"], 4)})
    history = ((train.tail(SEQ)[feats].astype(float).values - mu) / sd)
    wrapper = LstmModel(net.state_dict(), mu, sd, y_mu, y_sd, feats, history,
                        multi=y_tr.shape[1] == 2)
    save_candidate(name, "lstm", "long", {}, wrapper, s)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True,
                        choices=["classical", "sarimax", "lstm"])
    parser.add_argument("--targets", default=",".join(TARGET_ORDER))
    args = parser.parse_args()
    df = load()
    for name in args.targets.split(","):
        if args.stage == "classical":
            classical_target(name, df)
        elif args.stage == "sarimax":
            sarimax_target(name, df)
        else:
            lstm_target(name, df)


if __name__ == "__main__":
    main()
