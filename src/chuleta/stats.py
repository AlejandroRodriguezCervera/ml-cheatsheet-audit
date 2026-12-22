"""From raw scores to verdicts: comparable scales, paired bootstrap, Friedman and Nemenyi tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats

RULES = Path(__file__).with_name("rules.yaml")
BOOT = 10_000
MIN_SIGNAL = 0.02  # a dataset nobody can predict says nothing about which model is better
MAP_STOPS = ["linear", "knn", "svm", "forest"]  # the models drawn on the scikit-learn map


def load_rules() -> dict:
    return yaml.safe_load(RULES.read_text())


# ------------------------------------------------------------------ comparable scales


def with_both_variants(runs: pd.DataFrame) -> pd.DataFrame:
    """Models with nothing to tune (baseline, foundation) count as their own tuned version."""
    tuned = set(runs.loc[runs["variant"] == "tuned", "model"])
    same = runs[(runs["variant"] == "default") & ~runs["model"].isin(tuned)]
    return pd.concat([runs, same.assign(variant="tuned")], ignore_index=True)


def add_map_policy(runs: pd.DataFrame) -> pd.DataFrame:
    """The scikit-learn map as a person would follow it: try its models, keep the best on validation."""
    stops = runs[(runs["variant"] == "tuned") & runs["model"].isin(MAP_STOPS)].copy()
    if stops.empty:
        return runs
    last = lambda h: json.loads(h)[-1][1] if isinstance(h, str) else h[-1][1]
    stops["validation"] = stops["history"].map(last)
    chosen = stops.loc[stops.groupby("job")["validation"].idxmax()]
    return pd.concat([runs, chosen.assign(model="sklearn_map", picked=chosen["model"])], ignore_index=True)


def skill(runs: pd.DataFrame, unit: list[str], baseline: str | None = "dummy") -> pd.DataFrame:
    """One row per dataset, one column per (model, variant): 0 = baseline, 1 = best model on that dataset.

    Repeats are averaged first. Skill is cut at -1 so a single collapse cannot decide an average, and
    datasets where the best model beats the baseline by less than ``MIN_SIGNAL`` are left out.
    """
    wide = runs.pivot_table(index=unit, columns=["model", "variant"], values="score", aggfunc="mean")
    base = wide[baseline].iloc[:, 0] if baseline else pd.Series(0.0, wide.index)  # R² of the mean is 0
    policies = wide.columns.get_level_values(0) == "sklearn_map"
    best = wide.loc[:, ~policies].max(axis=1)
    ok = best - base >= MIN_SIGNAL
    return wide[ok].sub(base[ok], axis=0).div((best - base)[ok], axis=0).clip(-1, 1)


def log_mase(runs: pd.DataFrame, unit: list[str]) -> pd.DataFrame:
    values = runs.assign(value=np.log(runs["mase"].clip(1e-3, 1e3)))
    return values.pivot_table(index=unit, columns=["model", "variant"], values="value", aggfunc="mean")


# ------------------------------------------------------------------ one rule, one set of paired differences


def best_rival(table: pd.DataFrame, me: tuple[str, str], variant: str) -> pd.Series:
    """The strongest other tunable model, chosen for each dataset by looking only at the other datasets."""
    skip = {me[0], "dummy", "sklearn_map", "tabicl", "tabpfn"}
    rivals = table[[c for c in table if c[1] == variant and c[0] not in skip]]
    others = (rivals.sum() - rivals) / (len(rivals) - 1)
    names = others.idxmax(axis=1)
    return pd.Series([rivals.loc[i, names[i]] for i in rivals.index], rivals.index)


def differences(test: dict, runs: pd.DataFrame) -> pd.Series:
    """Paired differences "a minus b", one per independent dataset; positive supports the rule."""
    runs = runs[~runs["variant"].isin(["failed", "skipped"])]
    kind = test["experiment"]
    if kind in ("series", "short"):
        if "freq" in test:
            runs = runs[runs["freq"] == test["freq"]]
        if "max_length" in test:
            runs = runs[runs["length"] <= test["max_length"]]
        table = -log_mase(runs, ["series"])
        return (table[tuple(test["a"])] - table[tuple(test["b"])]).dropna()
    if kind == "synthetic":
        runs = runs[(runs["factor"] == test["factor"]) & runs["level"].isin(test["levels"])]
        table = skill(runs, ["seed", "level"], baseline=None)
        cluster = "seed"
    elif kind == "curve":
        table = skill(runs[runs["rows"] <= test["max_rows"]], ["task", "rows"])
        cluster = "task"
    else:
        table = skill(add_map_policy(with_both_variants(runs)), ["task"])
        cluster = "task"
    if "gain_a" in test:
        gain = lambda m: table[(m, "tuned")] - table[(m, "default")]
        diff = gain(test["gain_a"]) - gain(test["gain_b"])
    else:
        a, b = tuple(test["a"]), tuple(test["b"])
        diff = table[a] - (best_rival(table, a, b[1]) if b[0] == "best_rival" else table[b])
    return diff.dropna().groupby(level=cluster).mean()


def interval(diff: np.ndarray, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = rng.choice(diff, (BOOT, len(diff))).mean(axis=1)
    return tuple(np.quantile(means, [0.025, 0.975]))


def verdict(mean: float, low: float, high: float, margin: float) -> str:
    if low > 0 and mean >= margin:
        return "confirmed"
    if high < 0 and mean <= -margin:
        return "busted"
    if low > -margin and high < margin:
        return "tie"
    return "unproven"


def judge(rule: dict, runs: pd.DataFrame, margin: float) -> dict:
    diff = differences(rule["test"], runs)
    values = diff.to_numpy(float)
    low, high = interval(values)
    mean = float(values.mean())
    return {
        "id": rule["id"],
        "mean": mean,
        "low": float(low),
        "high": float(high),
        "n": len(values),
        "wins": int((values > 0).sum()),
        "wilcoxon_p": float(stats.wilcoxon(values).pvalue) if np.any(values) else 1.0,
        "verdict": verdict(mean, low, high, margin),
        "differences": {str(k): round(float(v), 4) for k, v in diff.items()},
    }


# ------------------------------------------------------------------ all models at once


def friedman(table: pd.DataFrame, alpha: float = 0.05) -> dict:
    """Average ranks (1 = best), Friedman test and the Nemenyi critical difference (Demšar 2006)."""
    table = table.dropna()
    n, k = table.shape
    ranks = table.rank(axis=1, ascending=False)
    q = stats.studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2)
    return {
        "datasets": n,
        "p": float(stats.friedmanchisquare(*table.to_numpy().T).pvalue),
        "critical_difference": float(q * np.sqrt(k * (k + 1) / (6 * n))),
        "ranks": ranks.mean().sort_values().round(3).to_dict(),
    }
