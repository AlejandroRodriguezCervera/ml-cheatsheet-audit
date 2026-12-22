"""Forecasting contenders. Each one gets the past and returns the median and an 80 % interval."""

from __future__ import annotations

import logging
import time
import warnings
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import optuna
import pandas as pd

from .series import SETTINGS

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)
for noisy in ("cmdstanpy", "prophet"):
    logging.getLogger(noisy).setLevel(logging.ERROR)

HISTORY = {"D": 1095, "h": 24 * 90, "MS": 240}  # how much past every model may look at
Z80 = 1.2816


@dataclass(frozen=True)
class Forecast:
    median: np.ndarray
    low: np.ndarray
    high: np.ndarray


def seasonal_naive(y: pd.Series, freq: str, h: int, budget: float, seed: int) -> Forecast:
    m, v = SETTINGS[freq]["season"], y.to_numpy()
    m = min(m, len(v))
    cycles = np.arange(h) // m + 1
    median = v[-m:][np.arange(h) % m]
    sigma = np.std(v[m:] - v[:-m]) if len(v) > m + 2 else np.std(v)
    return Forecast(median, median - Z80 * sigma * np.sqrt(cycles), median + Z80 * sigma * np.sqrt(cycles))


def _stats(kind: str):
    def run(y, freq, h, budget, seed):
        from statsforecast import models as sf

        m = SETTINGS[freq]["season"]
        m = m if len(y) >= 2 * m + 1 else 1
        model = {
            "arima": lambda: sf.AutoARIMA(season_length=m, approximation=len(y) > 150),
            "ets": lambda: sf.AutoETS(season_length=m),
            "theta": lambda: sf.AutoTheta(season_length=m),
        }[kind]()
        out = model.forecast(y=y.to_numpy(float), h=h, level=[80])
        return Forecast(out["mean"], out["lo-80"], out["hi-80"])

    return run


def prophet(y, freq, h, budget, seed):
    from prophet import Prophet

    model = Prophet(interval_width=0.8, uncertainty_samples=300)
    if freq != "MS":  # the Prophet docs advise against holidays on monthly data
        model.add_country_holidays("ES")
    model.fit(pd.DataFrame({"ds": y.index, "y": y.to_numpy()}), seed=seed)
    future = pd.DataFrame({"ds": pd.date_range(y.index[-1], periods=h + 1, freq=freq)[1:]})
    out = model.predict(future)
    return Forecast(*(out[c].to_numpy() for c in ("yhat", "yhat_lower", "yhat_upper")))


# ------------------------------------------------------------------ machine learning on lags


def lag_table(v: np.ndarray, index: pd.DatetimeIndex, origins: np.ndarray, h: int, m: int, freq: str):
    """Rows (origin, step). Only values before the origin are used; everything is scaled by the recent past."""
    window = 4 * m if len(v) > 8 * m else m
    rows, scales = [], []
    calendar = np.column_stack(
        [index.day_of_week, index.month, index.hour, index.day] if freq != "MS" else [index.month, index.quarter]
    )
    for o in origins:
        past = v[max(0, o - window) : o]
        level, spread = past.mean(), past.std() + 1e-9
        recent = (v[o - m : o] - level) / spread
        means = [(v[o - k : o].mean() - level) / spread for k in (max(2, m // 2), m)]
        for step in range(h):
            same = (v[o + step - m * (step // m + 1)] - level) / spread
            older = o + step - m * (step // m + 2)
            same2 = (v[older] - level) / spread if older >= 0 else same
            rows.append([step, same, same2, *means, *recent, *calendar[o + step]])
            scales.append((level, spread))
    return np.asarray(rows, float), np.asarray(scales)


def _estimator(kind: str, p: dict, seed: int):
    if kind == "ridge":
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        return make_pipeline(StandardScaler(), Ridge(alpha=p.get("alpha", 1.0)))
    if kind == "forest":
        from sklearn.ensemble import RandomForestRegressor

        return RandomForestRegressor(**{"n_estimators": 100, **p}, random_state=seed, n_jobs=1)
    from xgboost import XGBRegressor

    return XGBRegressor(
        **{"n_estimators": 150, "learning_rate": 0.08, "max_depth": 5, **p}, random_state=seed, n_jobs=1
    )


SPACES = {
    "ridge": lambda t: {"alpha": t.suggest_float("alpha", 1e-3, 1e4, log=True)},
    "forest": lambda t: {
        "max_features": t.suggest_float("max_features", 0.2, 1),
        "min_samples_leaf": t.suggest_int("min_samples_leaf", 1, 30, log=True),
    },
    "xgboost": lambda t: {
        "n_estimators": t.suggest_int("n_estimators", 30, 500, log=True),
        "learning_rate": t.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "max_depth": t.suggest_int("max_depth", 2, 8),
        "min_child_weight": t.suggest_float("min_child_weight", 0.5, 30, log=True),
        "subsample": t.suggest_float("subsample", 0.5, 1),
        "colsample_bytree": t.suggest_float("colsample_bytree", 0.4, 1),
    },
}


def _lagged(kind: str):
    def run(y, freq, h, budget, seed):
        start = time.perf_counter()
        m, v = SETTINGS[freq]["season"], y.to_numpy(float)
        index = y.index.append(pd.date_range(y.index[-1], periods=h + 1, freq=freq)[1:])
        origins = np.arange(m, len(v) - h + 1)
        if len(origins) < 4:
            return seasonal_naive(y, freq, h, budget, seed)
        origins = origins[-250:] if freq != "h" else origins[-600::3]
        X, scale = lag_table(v, index, origins, h, m, freq)
        target = np.concatenate([v[o : o + h] for o in origins])
        z = (target - scale[:, 0]) / scale[:, 1]
        # Validation: the last origins, leaving a full horizon of distance to avoid overlap.
        n_val = max(1, len(origins) // 5)
        step = origins[1] - origins[0]
        gap = min(int(np.ceil(h / step)), len(origins) - n_val - 1)
        a, b = slice(0, max(1, len(origins) - n_val - gap) * h), slice((len(origins) - n_val) * h, None)
        best, params, residual = np.inf, {}, None

        def value(p):
            nonlocal best, params, residual
            r = z[b] - _estimator(kind, p, seed).fit(X[a], z[a]).predict(X[b])
            if (err := np.abs(r).mean()) < best:
                best, params, residual = err, p, r
            return err

        value({})
        left = budget - (time.perf_counter() - start)
        if left > 0:
            study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=seed))
            study.optimize(lambda t: value(SPACES[kind](t)), n_trials=40, timeout=left)
        final = _estimator(kind, params, seed).fit(X, z)
        Xf, sf = lag_table(v, index, np.array([len(v)]), h, m, freq)
        median = final.predict(Xf) * sf[:, 1] + sf[:, 0]
        lo, hi = np.quantile(residual, [0.1, 0.9]) * sf[0, 1]
        return Forecast(median, median + lo, median + hi)

    return run


def lstm(y, freq, h, budget, seed):
    """A small LSTM that reads the last cycles and emits the whole horizon at once."""
    import torch
    from torch import nn

    start = time.perf_counter()
    torch.manual_seed(seed)
    m, v = SETTINGS[freq]["season"], y.to_numpy(float)
    context = {"D": 28, "h": 72, "MS": 12}[freq]
    n = len(v) - context - h + 1
    if n < 8:
        return seasonal_naive(y, freq, h, budget, seed)
    windows = np.lib.stride_tricks.sliding_window_view(v, context + h)
    level, spread = windows[:, :context].mean(1, keepdims=True), windows[:, :context].std(1, keepdims=True) + 1e-9
    data = torch.tensor((windows - level) / spread, dtype=torch.float32)
    phase = torch.tensor(np.arange(len(v)) % m / m * 2 * np.pi, dtype=torch.float32)
    clock = torch.stack([phase.sin(), phase.cos()], 1)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.rnn, self.head = nn.LSTM(3, 48, batch_first=True), nn.Linear(48, h)

        def forward(self, x):
            return self.head(self.rnn(x)[0][:, -1])

    def inputs(rows):
        times = rows[:, None] + torch.arange(context)
        return torch.cat([data[rows, :context, None], clock[times]], 2)

    net = Net()
    optimiser = torch.optim.Adam(net.parameters(), 3e-3)
    n_val = max(2, n // 5)
    train = torch.arange(max(4, n - n_val - h))
    valid = torch.arange(n - n_val, n)
    best, state, bad = np.inf, None, 0
    for _ in range(200):
        net.train()
        for batch in torch.randperm(len(train)).split(64):
            rows = train[batch]
            loss = nn.functional.l1_loss(net(inputs(rows)), data[rows, context:])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
        net.eval()
        with torch.no_grad():
            residual = data[valid, context:] - net(inputs(valid))
        err = residual.abs().mean().item()
        if err < best - 1e-4:
            best, bad = err, 0
            state = ({k: t.clone() for k, t in net.state_dict().items()}, residual.numpy())
        else:
            bad += 1
        if bad >= 12 or time.perf_counter() - start > budget:
            break
    net.load_state_dict(state[0])
    past, mu, sd = v[-context:], v[-context:].mean(), v[-context:].std() + 1e-9
    x = torch.cat([torch.tensor((past - mu) / sd, dtype=torch.float32)[:, None], clock[-context:]], 1)
    with torch.no_grad():
        median = net(x[None])[0].numpy().astype(float) * sd + mu
    lo, hi = np.quantile(state[1], [0.1, 0.9]) * sd
    return Forecast(median, median + lo, median + hi)


# ------------------------------------------------------------------ foundation models, zero-shot


@lru_cache(maxsize=1)
def _chronos_model():
    from chronos import Chronos3Pipeline

    return Chronos3Pipeline.from_pretrained("amazon/chronos-3-mini", device_map="cpu")


def chronos(y, freq, h, budget, seed):
    past = pd.DataFrame({"id": "s", "timestamp": y.index, "target": y.to_numpy(float)})
    out = _chronos_model().predict_df(
        past, prediction_length=h, quantile_levels=[0.1, 0.5, 0.9],
        id_column="id", timestamp_column="timestamp", target="target",
    )  # fmt: skip
    return Forecast(*(out[c].to_numpy(float) for c in ("0.5", "0.1", "0.9")))


@lru_cache(maxsize=1)
def _timesfm_model():
    from transformers import TimesFm2_5ModelForPrediction

    return TimesFm2_5ModelForPrediction.from_pretrained("google/timesfm-2.5-200m-transformers").eval()


def timesfm(y, freq, h, budget, seed):
    import torch

    with torch.no_grad():
        out = _timesfm_model()(past_values=[torch.tensor(y.to_numpy(np.float32))], return_dict=True)
    q = out.full_predictions[0, :h].numpy().astype(float)  # mean, then deciles 0.1 ... 0.9
    return Forecast(q[:, 5], q[:, 1], q[:, 9])


@dataclass(frozen=True)
class Forecaster:
    label: str
    family: str
    run: object


FORECASTERS = {
    "naive": Forecaster("Seasonal naive", "baseline", seasonal_naive),
    "arima": Forecaster("AutoARIMA", "statistical", _stats("arima")),
    "ets": Forecaster("ETS", "statistical", _stats("ets")),
    "theta": Forecaster("Theta", "statistical", _stats("theta")),
    "prophet": Forecaster("Prophet", "statistical", prophet),
    "ridge": Forecaster("Linear on lags", "linear", _lagged("ridge")),
    "forest": Forecaster("Random Forest on lags", "bagging", _lagged("forest")),
    "xgboost": Forecaster("XGBoost on lags", "boosting", _lagged("xgboost")),
    "lstm": Forecaster("LSTM", "neural", lstm),
    "chronos": Forecaster("Chronos-3", "foundation", chronos),
    "timesfm": Forecaster("TimesFM 2.5", "foundation", timesfm),
}


def evaluate(past: pd.Series, actual: np.ndarray, f: Forecast, season: int) -> dict[str, float]:
    """MASE: error divided by the error a seasonal naive forecast makes on the past."""
    v = past.to_numpy(float)
    m = season if len(v) > season + 1 else 1
    scale = np.abs(v[m:] - v[:-m]).mean() + 1e-12
    return {
        "mase": float(np.abs(actual - f.median).mean() / scale),
        "coverage80": float(((actual >= f.low) & (actual <= f.high)).mean()),
        "width80": float((f.high - f.low).mean() / scale),
    }
