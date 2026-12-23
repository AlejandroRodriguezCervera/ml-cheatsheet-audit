"""Errors in the units of each question. Added after the results: the headline score of a table is still R².

Some targets were learned as logarithms, so the first run could not say how many euros or passengers a model misses
by. ``refit_job`` trains the finished models again with the parameters already found (nothing is tuned) and measures
RMSE and MAE after undoing the logarithm.
"""

from __future__ import annotations

import ast
import json
from functools import lru_cache

import numpy as np
import pandas as pd

from . import store

# task: (unit in Spanish, how to undo the target's transformation)
SAME = lambda y: y  # noqa: E731
UNITS = {
    "ambulance_minutes": ("minutos", SAME),
    "pedestrian_flow": ("personas", np.expm1),
    "contract_amount": ("euros", np.expm1),
    "permit_days": ("días", np.expm1),
    "delivery_minutes": ("minutos", SAME),
    "wholesale_price": ("euros", np.exp),
    "taxi_years": ("años", SAME),
    "council_salary": ("euros", np.exp),
    "social_aid_amount": ("euros", np.expm1),
    "grant_amount": ("euros", np.expm1),
    "building_energy": ("kWh", np.expm1),
    "waste_tonnes": ("toneladas", np.expm1),
    "class_occupancy": ("% de plazas", lambda y: 100 * y),
    "buses_running": ("autobuses", SAME),
    "fire_callouts": ("salidas", SAME),
    "tree_height": ("metros", SAME),
    "neighbourhood_income": ("euros", np.exp),
    "bus_riders": ("viajeros", np.expm1),
    "city_satisfaction": ("puntos sobre 10", SAME),
    # second round
    "barcelona_flats": ("euros", np.exp),
    "valencia_flats": ("euros", np.exp),
    "fuel_price": ("euros por litro", SAME),
    "street_noise": ("decibelios", SAME),
    "video_transcoding_time_prediction": ("segundos", np.exp),
    "superconductivity": ("grados kelvin", SAME),
    "blood_tests_drink_prediction": ("copas al día", np.expm1),
}


def rmse(y, pred) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(pred)) ** 2)))


def mae(y, pred) -> float:
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(pred))))


def in_units(task: str, y, pred) -> dict[str, float]:
    back = UNITS[task][1]
    return {"rmse_units": rmse(back(y), back(pred)), "mae_units": mae(back(y), back(pred))}


def parameters(saved) -> dict:
    """Tuned parameters were stored as text; words such as ``distance`` stay words."""

    def value(text):
        try:
            return ast.literal_eval(text)
        except (ValueError, SyntaxError):
            return text

    saved = json.loads(saved) if isinstance(saved, str) and saved.startswith("{") else None  # "NaN": nothing tuned
    return {k: value(v) for k, v in saved.items()} if saved else {}


@lru_cache(1)
def _finished() -> pd.DataFrame:
    return store.read_export("tabular").set_index(["job", "model"]).sort_index()


def refit_job(job: str, model: str) -> list[dict]:
    from . import runner

    task, seed = job.rsplit("#", 1)
    seed = int(seed)
    kind, k, X, y, _, Xt, yt = runner._tabular_split(task, seed, runner.TRAIN, runner.TEST)
    rows = []
    for _, old in _finished().loc[[(job, model)]].iterrows():
        pred, metrics = runner._fit_score(model, kind, parameters(old["params"]), seed, X, y, Xt, yt, k)
        found = dict(score=metrics["score"], first_score=old["score"], rmse=rmse(yt, pred), mae=metrics["mae"])
        rows.append(dict(job=job, model=model, variant=old["variant"], info=dict(task=task, seed=seed),
                         metrics={**found, **in_units(task, yt, pred)}))  # fmt: skip
    return rows


def rescored(runs: pd.DataFrame, metric: str) -> pd.DataFrame:
    """The same runs with ``score`` = share of the baseline's error that is removed, for numeric targets only.

    Yes/no questions keep their AUC. 0 is still "always answering the mean" and 1 is still perfect, so ``stats.judge``
    works unchanged.
    """
    numeric = runs["mae"].notna()
    out = runs.copy()
    base = out[numeric & (out["model"] == "dummy")].drop_duplicates("job").set_index("job")[metric]
    out.loc[numeric, "score"] = 1 - out.loc[numeric, metric] / out.loc[numeric, "job"].map(base)
    return out
