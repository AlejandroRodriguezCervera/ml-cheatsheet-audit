"""The second exam uses the same yardstick as the first: chuleta.stats decides, this file only pairs the runs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats as sp

from .. import stats

RULES = Path(__file__).with_name("rules.yaml")
BLIND = {"clf": 0.5, "reg": 0.0}  # ROC AUC and R² of someone who has not looked at the data


def load_rules() -> dict:
    return yaml.safe_load(RULES.read_text())


def by_size(runs: pd.DataFrame) -> pd.DataFrame:
    """Images and texts: skill inside each dataset and size. A model that crashed scores like the baseline."""
    ok = runs[runs["variant"] == "default"]
    chance = ok[ok["model"] == "dummy"].set_index("job")["score"]
    lost = runs[runs["variant"] == "failed"].copy()
    if len(lost):
        lost["task"], lost["rows"] = lost["job"].str.split("#").str[0], lost["job"].str.split("#").str[1].astype(int)
        lost["score"] = lost["job"].map(chance)
        ok = pd.concat([ok, lost.assign(variant="default")], ignore_index=True)
    return stats.skill(ok, ["task", "rows"]).droplevel(1, axis=1)


def million(runs: pd.DataFrame) -> pd.DataFrame:
    """Big tables: one row per dataset, one column per (model, training rows)."""
    ok = runs[runs["variant"] == "default"]
    blind = ok.drop_duplicates("task").assign(model="dummy", rows=0, score=lambda d: d["kind"].map(BLIND))
    ok = pd.concat([ok, blind], ignore_index=True)
    ok["variant"] = ok["rows"].astype(int)
    return stats.skill(ok, ["task"])


def differences(test: dict, runs: pd.DataFrame) -> pd.Series:
    """Paired differences "a minus b", one per dataset; positive supports the rule."""
    if test["experiment"] == "speed":
        runs = runs[runs["variant"] == "default"].assign(log=lambda d: np.log(d["seconds"]))
        table = runs.pivot_table(index="task", columns="model", values="log")
        return (table[test["b"]] - table[test["a"]]).dropna()
    if test["experiment"] == "big":
        table = million(runs)
        return (table[tuple(test["a"])] - table[tuple(test["b"])]).dropna()
    table = by_size(runs)
    table = table[table.index.get_level_values("rows").isin(test["sizes"])]
    return (table[test["a"]] - table[test["b"]]).dropna().groupby(level="task").mean()


def judge(rule: dict, runs: pd.DataFrame, margin: float) -> dict:
    diff = differences(rule["test"], runs)
    values = diff.to_numpy(float)
    (low, high), mean = stats.interval(values), float(values.mean())
    return {
        "id": rule["id"],
        "mean": mean,
        "low": float(low),
        "high": float(high),
        "n": len(values),
        "wins": int((values > 0).sum()),
        "wilcoxon_p": float(sp.wilcoxon(values).pvalue) if np.any(values) else 1.0,
        "verdict": stats.verdict(mean, low, high, margin),
        "differences": {str(k): round(float(v), 4) for k, v in diff.items()},
    }
