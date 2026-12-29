"""How the teams of the league answer. Every team gets the same daily figures and answers every question.

* Time series teams forecast each series on its own. For a yes/no question the forecast and its 80 % interval become a
  probability, assuming a bell curve.
* Table teams see one row per place and day: the latest known figures, the same weekday of the weeks before, the
  calendar and, for every place, what is going on in the rest of the city. They predict the number or the
  probability directly.

Public holidays are known by every team that has a way to use them: Prophet, Chronos-3 and the four table teams.
"""

from __future__ import annotations

import time
from datetime import date
from functools import lru_cache

import numpy as np
import optuna
import pandas as pd
from scipy.stats import norm

from . import forecast, tabular

BUDGET = {"lstm": 2.0, "table": 8.0}  # seconds of tuning per series and per stadium
FOLDS = 28  # last days kept aside to choose the settings
ROWS = {"tabicl": 1500}  # in-context rows; more would not finish in time on a free runner
SERIES_TEAMS = ("naive", "arima", "ets", "theta", "prophet", "lstm", "chronos", "timesfm")
TABLE_TEAMS = ("ridge", "forest", "xgboost", "tabicl")
Z80 = 2 * forecast.Z80


@lru_cache
def holidays() -> pd.Series:
    """National, regional and city holidays of Madrid."""
    from holidays import country_holidays

    years = range(2023, 2032)
    days = dict(country_holidays("ES", subdiv="MD", years=years))
    days |= {date(y, *d): name for y in years for d, name in (((5, 15), "San Isidro"), ((11, 9), "La Almudena"))}
    return pd.Series(days.values(), index=pd.to_datetime(list(days))).sort_index()


def is_holiday(days: pd.DatetimeIndex) -> np.ndarray:
    return days.isin(holidays().index).astype(float)


# ------------------------------------------------------------------ one series at a time


def _prophet(y: pd.Series, h: int) -> forecast.Forecast:
    from prophet import Prophet

    known = pd.DataFrame({"holiday": holidays().to_numpy(), "ds": holidays().index})
    model = Prophet(interval_width=0.8, uncertainty_samples=300, holidays=known)
    model.fit(pd.DataFrame({"ds": y.index, "y": y.to_numpy()}), seed=0)
    out = model.predict(pd.DataFrame({"ds": pd.date_range(y.index[-1], periods=h + 1)[1:]}))
    return forecast.Forecast(*(out[c].to_numpy() for c in ("yhat", "yhat_lower", "yhat_upper")))


def _chronos(ys: dict[str, pd.Series], h: int) -> dict[str, forecast.Forecast]:
    past = pd.concat(
        [pd.DataFrame({"id": k, "ds": y.index, "y": y.to_numpy(float), "holiday": is_holiday(y.index)})
         for k, y in ys.items()]
    )  # fmt: skip
    ahead = {k: pd.date_range(y.index[-1], periods=h + 1)[1:] for k, y in ys.items()}
    future = pd.concat([pd.DataFrame({"id": k, "ds": d, "holiday": is_holiday(d)}) for k, d in ahead.items()])
    out = forecast._chronos_model().predict_df(
        past, future, prediction_length=h, quantile_levels=[0.1, 0.5, 0.9],
        id_column="id", timestamp_column="ds", target="y",
    )  # fmt: skip
    return {k: forecast.Forecast(*(g[c].to_numpy(float) for c in ("0.5", "0.1", "0.9"))) for k, g in out.groupby("id")}


def _timesfm(ys: dict[str, pd.Series], h: int) -> dict[str, forecast.Forecast]:
    import torch

    past = [torch.tensor(y.to_numpy(np.float32)) for y in ys.values()]
    # The default window pads every series to 16,384 days; 1,120 already holds three years and gives the same answer.
    with torch.no_grad():
        out = forecast._timesfm_model()(past_values=past, forecast_context_len=1120, return_dict=True)
    q = out.full_predictions[:, :h].numpy().astype(float)  # mean, then deciles 0.1 ... 0.9
    return {k: forecast.Forecast(v[:, 5], v[:, 1], v[:, 9]) for k, v in zip(ys, q, strict=True)}


def forecasts(team: str, ys: dict[str, pd.Series], target: pd.Timestamp) -> pd.DataFrame:
    """Median and 80 % interval of every series for the target day."""
    steps = {k: (target - y.index[-1]).days for k, y in ys.items()}
    h = max(2, *steps.values())
    if team in ("chronos", "timesfm"):
        out = {"chronos": _chronos, "timesfm": _timesfm}[team](ys, h)
    elif team == "prophet":
        out = {k: _prophet(y, h) for k, y in ys.items()}
    else:
        run = forecast.FORECASTERS[team].run
        out = {k: run(y, "D", h, BUDGET["lstm"], 0) for k, y in ys.items()}
    rows = {k: [float(q[steps[k] - 1]) for q in (f.median, f.low, f.high)] for k, f in out.items()}
    return pd.DataFrame.from_dict(rows, orient="index", columns=["value", "low", "high"])


def probability(f: pd.DataFrame, threshold: pd.Series) -> pd.Series:
    """Chance of going over the threshold."""
    sigma = ((f["high"] - f["low"]) / Z80).clip(lower=1e-6)
    return pd.Series(1 - norm.cdf((threshold[f.index] - f["value"]) / sigma), f.index)


# ------------------------------------------------------------------ all places in one table


def features(panel: pd.DataFrame, city: pd.DataFrame, days: pd.DatetimeIndex, gap: int) -> pd.DataFrame:
    """One row per day and place. Nothing newer than ``gap`` days before the day in question is used."""
    full = pd.date_range(min(panel.index[0], city.index[0]), days[-1])
    panel, city = panel.reindex(full), city.reindex(full)
    weeks = [k for k in (7, 14, 21, 28) if k >= gap]
    known = panel.shift(gap)
    parts = {f"lag{k}": panel.shift(k) for k in [*range(gap, gap + 6), *weeks]}
    parts |= {f"mean{w}": known.rolling(w, min_periods=w // 2).mean() for w in (7, 28, 91)}
    parts["spread28"] = known.rolling(28, min_periods=14).std()
    parts["weekday_mean"] = sum(panel.shift(k).fillna(parts["mean28"]) for k in weeks) / len(weeks)
    out = pd.concat({k: v.loc[days].stack(future_stack=True) for k, v in parts.items()}, axis=1)
    day = out.index.get_level_values(0)
    free = pd.Series(is_holiday(full), full)
    calendar = pd.DataFrame(
        {
            "weekday": full.day_of_week, "month": full.month, "day": full.day, "holiday": free,
            "eve": free.shift(-1).fillna(0), "after": free.shift(1).fillna(0),
            "holiday_week_ago": free.shift(7).fillna(0),
            "weekend": (full.day_of_week >= 5).astype(float),
        },
        index=full,
    )  # fmt: skip
    around = pd.concat({f"city_{c}_{k}": city[c].shift(k) for c in city for k in (gap, 7)}, axis=1)
    out = out.assign(**{c: v.reindex(day).to_numpy() for c, v in calendar.join(around).items()})
    out["place"] = out.index.get_level_values(1).astype(str)
    return out


SPACES = {
    "ridge": lambda t: {"alpha": t.suggest_float("alpha", 1e-2, 1e4, log=True)},
    "forest": lambda t: {
        "max_features": t.suggest_float("max_features", 0.1, 0.8),
        "min_samples_leaf": t.suggest_int("min_samples_leaf", 1, 40, log=True),
    },
    "xgboost": lambda t: {
        "n_estimators": t.suggest_int("n_estimators", 30, 400, log=True),
        "learning_rate": t.suggest_float("learning_rate", 0.02, 0.3, log=True),
        "max_depth": t.suggest_int("max_depth", 2, 7),
        "min_child_weight": t.suggest_float("min_child_weight", 0.5, 50, log=True),
        "subsample": t.suggest_float("subsample", 0.5, 1),
        "colsample_bytree": t.suggest_float("colsample_bytree", 0.3, 1),
    },
}
START = {
    "ridge": {"alpha": 10.0},
    "forest": {"max_features": 0.33, "min_samples_leaf": 5},
    "xgboost": {"n_estimators": 150, "learning_rate": 0.05, "max_depth": 4},
}


def _estimator(team: str, kind: str, p: dict):
    if team == "forest":
        p = {"n_estimators": 100, **p}
    make = {"ridge": tabular._linear, "forest": tabular._forest, "xgboost": tabular._xgboost, "tabicl": tabular._tabicl}
    return make[team](kind, p, 0)


def _answer(model, kind: str, X: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(X)[:, 1] if kind == "clf" else model.predict(X)


def table_answers(team: str, kind: str, X: pd.DataFrame, y: pd.Series, asked: pd.DataFrame) -> pd.Series:
    """Tune on the last four weeks, train on everything and answer. ``kind`` is "clf" for yes/no questions."""
    start = time.perf_counter()
    if y.nunique() == 1:
        return pd.Series(float(y.iloc[0]), asked.index)
    params = {}
    if team in SPACES:
        day = X.index.get_level_values(0)
        late = day > day.max() - pd.Timedelta(days=FOLDS)
        best = np.inf

        def value(p):
            nonlocal best, params
            miss = _answer(_estimator(team, kind, p).fit(X[~late], y[~late]), kind, X[late]) - y[late]
            score = (miss**2).mean() if kind == "clf" else miss.abs().mean()
            if score < best:
                best, params = score, p
            return score

        value(START[team])
        if (left := BUDGET["table"] - (time.perf_counter() - start)) > 0 and y[~late].nunique() > 1:
            study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=0))
            study.optimize(lambda t: value(SPACES[team](t)), n_trials=40, timeout=left)
    n = ROWS.get(team, len(X))
    return pd.Series(_answer(_estimator(team, kind, params).fit(X[-n:], y[-n:]), kind, asked), asked.index)
