import math
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from src.training.train import CUT, FEATURES, FRAME, LAG, MODELS, REPORTS, TARGETS, WIND_EXTRA, circ_score, make_models, score

SARIMAX_ROWS = 8760
SEQ = 24
EPOCHS = 6


class SarimaxModel:
    def __init__(self, const, beta, mu, sd, feats):
        self.const = const
        self.beta = beta
        self.mu = mu
        self.sd = sd
        self.feats = feats

    def predict(self, frame):
        x = (frame[self.feats].astype(float).values - self.mu) / self.sd
        return self.const + x @ self.beta


class LstmModel:
    def __init__(self, state, mu, sd, y_mu, y_sd, feats, history, multi=False):
        self.state = state
        self.mu = mu
        self.sd = sd
        self.y_mu = y_mu
        self.y_sd = y_sd
        self.feats = feats
        self.history = history
        self.multi = multi

    def predict(self, frame):
        import torch

        net = build_net(len(self.feats), 2 if self.multi else 1)
        net.load_state_dict(self.state)
        net.eval()
        seq = list(self.history)
        out = []
        rows = (frame[self.feats].astype(float).values - self.mu) / self.sd
        with torch.no_grad():
            for row in rows:
                seq = seq[-(SEQ - 1):] + [row]
                x = torch.tensor(np.array([seq]), dtype=torch.float32)
                pred = net(x).numpy()[0] * self.y_sd + self.y_mu
                out.append(pred)
        return np.array(out)


def build_net(n_in, n_out):
    import torch
    from torch import nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(n_in, 32, batch_first=True)
            self.head = nn.Linear(32, n_out)

        def forward(self, x):
            y, _ = self.lstm(x)
            return self.head(y[:, -1])

    return Net()


def feats_for(name):
    return FEATURES + WIND_EXTRA if name == "wind_speed" else FEATURES


def target_values(name, frame):
    if name == "wind_direction":
        return np.column_stack([
            np.sin(np.radians(frame["wind_direction_target"])),
            np.cos(np.radians(frame["wind_direction_target"])),
        ])
    return frame[TARGETS.get(name, "precipitation_target")].values.reshape(-1, 1)


def to_degrees(pred):
    return np.degrees(np.arctan2(pred[:, 0], pred[:, 1])) % 360


def grade(name, y_true, pred):
    if name == "wind_direction":
        return circ_score(y_true, to_degrees(pred))
    return score(y_true, np.asarray(pred).ravel())


def fit_sarimax(name, train, test):
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    feats = feats_for(name)
    tr = train.tail(SARIMAX_ROWS)
    mu = tr[feats].mean().values
    sd = tr[feats].std().replace(0, 1).values
    x_tr = (tr[feats].values - mu) / sd
    x_te = (test[feats].values - mu) / sd
    y_tr = target_values(name, tr)
    preds = []
    consts = []
    betas = []
    for j in range(y_tr.shape[1]):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = SARIMAX(y_tr[:, j], exog=x_tr, order=(1, 0, 1), trend="c",
                            enforce_stationarity=False, enforce_invertibility=False)
            fitted = model.fit(disp=False, maxiter=60)
            pred = fitted.get_prediction(start=len(tr), end=len(tr) + len(test) - 1, exog=x_te).predicted_mean
        preds.append(np.asarray(pred))
        params = np.asarray(fitted.params)
        consts.append(float(params[0]))
        betas.append(params[1:1 + len(feats)])
    pred = np.column_stack(preds)
    if name == "precipitation":
        pred = np.clip(pred, 0, None)
    wrapper = SarimaxModel(np.array(consts), np.column_stack(betas), mu, sd, feats)
    return pred, wrapper


def sequences(frame, feats, mu, sd):
    x = (frame[feats].astype(float).values - mu) / sd
    return np.stack([x[i - SEQ + 1:i + 1] for i in range(SEQ - 1, len(x))])


def fit_lstm(name, train, test):
    import torch
    from torch import nn

    torch.manual_seed(42)
    torch.set_num_threads(4)
    feats = feats_for(name)
    mu = train[feats].mean().values
    sd = train[feats].std().replace(0, 1).values
    y_tr = target_values(name, train)
    y_mu = y_tr.mean(axis=0)
    y_sd = y_tr.std(axis=0)
    y_sd[y_sd == 0] = 1
    x_seq = sequences(train, feats, mu, sd).astype(np.float32)
    y_seq = ((y_tr[SEQ - 1:] - y_mu) / y_sd).astype(np.float32)
    net = build_net(len(feats), y_tr.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=0.003)
    loss_fn = nn.MSELoss()
    x_t = torch.tensor(x_seq)
    y_t = torch.tensor(y_seq)
    for epoch in range(EPOCHS):
        perm = torch.randperm(len(x_t))
        for i in range(0, len(x_t), 256):
            idx = perm[i:i + 256]
            opt.zero_grad()
            loss = loss_fn(net(x_t[idx]), y_t[idx])
            loss.backward()
            opt.step()
    joined = pd.concat([train.tail(SEQ - 1), test], ignore_index=True)
    x_te = sequences(joined, feats, mu, sd).astype(np.float32)
    net.eval()
    with torch.no_grad():
        pred = net(torch.tensor(x_te)).numpy() * y_sd + y_mu
    if name == "precipitation":
        pred = np.clip(pred, 0, None)
    history = ((train.tail(SEQ)[feats].astype(float).values - mu) / sd)
    wrapper = LstmModel(net.state_dict(), mu, sd, y_mu, y_sd, feats, history, multi=y_tr.shape[1] == 2)
    return pred, wrapper


def classical(name, train, test):
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

    feats = feats_for(name)
    if name == "precipitation":
        wet = (train["precipitation_target"] > 0).astype(int)
        clf = HistGradientBoostingClassifier(random_state=42)
        clf.fit(train[feats], wet)
        reg = HistGradientBoostingRegressor(random_state=42)
        reg.fit(train[feats], train["precipitation_target"])
        pred = clf.predict_proba(test[feats])[:, 1] * reg.predict(test[feats])
        return "two_stage_hgb", pred.reshape(-1, 1), {"classifier": clf, "regressor": reg}
    multi = name == "wind_direction"
    best = None
    for model_name, model in make_models(multi=multi).items():
        model.fit(train[feats], target_values(name, train))
        pred = model.predict(test[feats])
        if pred.ndim == 1:
            pred = pred.reshape(-1, 1)
        s = grade(name, test[TARGETS.get(name, "wind_direction_target")], pred)
        if best is None or s["mae"] < best[2]["mae"]:
            best = (model_name, pred, s, model)
    return best[0], best[1], best[3]


def main():
    df = pd.read_csv(FRAME, parse_dates=["time"])
    df = df.sort_values("time").reset_index(drop=True).iloc[24:]
    train_all = df[df["time"] < CUT]
    test_all = df[df["time"] >= CUT]
    rows = []
    winners = {}

    for name in ["temperature", "aqi", "precipitation", "humidity", "wind_speed", "wind_direction"]:
        target = TARGETS.get(name, name + "_target")
        feats = feats_for(name)
        train = train_all.dropna(subset=[target] + feats).reset_index(drop=True)
        test = test_all.dropna(subset=[target] + feats).reset_index(drop=True)
        lag = "wind_direction_lag24" if name == "wind_direction" else LAG[name]
        naive_pred = test[lag].values.reshape(-1, 1)
        if name == "wind_direction":
            naive = circ_score(test[target], test[lag])
        else:
            naive = score(test[target], test[lag])
        rows.append({"target": name, "family": "naive", "model": "naive", "mae": round(naive["mae"], 3),
                     "rmse": round(naive["rmse"], 3), "r2": None if naive["r2"] is None else round(naive["r2"], 3)})
        print(f"{name} naive mae {naive['mae']:.3f}")

        tried = []
        model_name, pred, model = classical(name, train, test)
        s = grade(name, test[target], pred)
        rows.append({"target": name, "family": "classical_ml", "model": model_name, "mae": round(s["mae"], 3),
                     "rmse": round(s["rmse"], 3), "r2": None if s["r2"] is None else round(s["r2"], 3)})
        tried.append((s["mae"], model_name, model, s))
        print(f"{name} classical_ml {model_name} mae {s['mae']:.3f}")

        pred, model = fit_sarimax(name, train, test)
        s = grade(name, test[target], pred)
        rows.append({"target": name, "family": "statistical", "model": "sarimax", "mae": round(s["mae"], 3),
                     "rmse": round(s["rmse"], 3), "r2": None if s["r2"] is None else round(s["r2"], 3)})
        tried.append((s["mae"], "sarimax", model, s))
        print(f"{name} statistical sarimax mae {s['mae']:.3f}")

        pred, model = fit_lstm(name, train, test)
        s = grade(name, test[target], pred)
        rows.append({"target": name, "family": "deep_learning", "model": "lstm", "mae": round(s["mae"], 3),
                     "rmse": round(s["rmse"], 3), "r2": None if s["r2"] is None else round(s["r2"], 3)})
        tried.append((s["mae"], "lstm", model, s))
        print(f"{name} deep_learning lstm mae {s['mae']:.3f}")

        tried.sort(key=lambda item: item[0])
        winners[name] = tried[0]
        print(f"{name} winner {tried[0][1]} mae {tried[0][0]:.3f}")

    REPORTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(REPORTS / "families.csv", index=False)
    print("saved reports/training/families.csv")

    results = pd.read_csv(REPORTS / "results.csv")
    for name, (mae, model_name, model, s) in winners.items():
        row = results[results["target"] == name].iloc[0]
        if mae < float(row["mae"]) - 0.0005:
            with open(MODELS / f"{name}.pkl", "wb") as f:
                pickle.dump(model, f)
            results.loc[results["target"] == name, ["best_model", "mae", "rmse", "r2"]] = [
                model_name, round(s["mae"], 3), round(s["rmse"], 3),
                None if s["r2"] is None else round(s["r2"], 3),
            ]
            print(f"{name}: {model_name} beats registered mae {row['mae']} with {mae:.3f}, models/{name}.pkl and results.csv updated")
        else:
            print(f"{name}: winner {model_name} mae {mae:.3f} does not beat registered mae {row['mae']}, kept current model")
    results.to_csv(REPORTS / "results.csv", index=False)


if __name__ == "__main__":
    main()
