"""Turns the raw runs into the one JSON file the website reads."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import errors, expansion, stats
from . import series as S
from .sources import ROOT
from .store import read_export
from .tasks import OUT as TABLES
from .tasks import SPECS

LABELS = Path(__file__).with_name("labels_es.yaml")
OUT = ROOT / "docs" / "data" / "results.json"
OK = ["default", "tuned"]


def _clean(x):
    """JSON-safe values with four digits."""
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return None if not np.isfinite(x) else float(f"{x:.4g}")
    return x.item() if isinstance(x, np.generic) else x


def tabular(runs: pd.DataFrame) -> dict:
    full = stats.add_map_policy(stats.with_both_variants(runs))
    skill = stats.skill(full, ["task"])
    tuned = skill.xs("tuned", axis=1, level=1).drop(columns="dummy")
    raw = full[full["variant"] == "tuned"].pivot_table(index="task", columns="model", values="score")
    models = [m for m in tuned.columns if m != "sklearn_map"]
    default = skill.xs("default", axis=1, level=1)

    probabilities = full[(full["variant"] == "tuned") & (full["kind"] == "clf") & ~full["model"].isin(["svm", "dummy"])]
    details = full[full["variant"] == "tuned"].groupby("model")
    cost = full[full["variant"] == "default"].groupby("model")[["fit_s", "predict_s"]].median().sum(axis=1)
    ci = {m: stats.interval(tuned[m].to_numpy()) for m in tuned}
    picks = full.loc[full["model"] == "sklearn_map", "picked"].value_counts(normalize=True)

    # Regret: how much skill is lost by always using one model instead of the best one for each dataset.
    winners = tuned[models].idxmax(axis=1)
    return {
        "tasks": {
            t: {
                "kind": SPECS[t].kind,
                "round": SPECS[t].stage,
                "scores": raw.loc[t].to_dict(),
                "skill": tuned.loc[t].to_dict() if t in tuned.index else None,
                "winner": winners.get(t),
            }
            for t in raw.index
        },
        "models": {
            m: {
                "skill": tuned[m].mean(),
                "low": ci[m][0],
                "high": ci[m][1],
                "default": default[m].mean() if m in default else None,
                "wins": int((winners == m).sum()),
                "ece": probabilities[probabilities["model"] == m]["ece"].mean(),
                "wobble": details["wobble"].mean().get(m),
                "seconds": cost.get(m),
                "trials": details["trials"].median().get(m),
            }
            for m in tuned
        },
        "map_picks": picks.to_dict(),
        "friedman": stats.friedman(tuned[models]),
        "unpredictable": sorted(set(raw.index) - set(tuned.index)),
        "anytime": anytime(runs),
    }


def anytime(runs: pd.DataFrame, budget: float = 20.0) -> dict:
    """Mean validation gain over the untouched model after t seconds of search, in skill points."""
    grid = [0, 0.5, 1, 2, 3, 5, 7.5, 10, 15, budget]
    tuned = runs[runs["variant"] == "tuned"]
    rows = []
    for _, r in tuned.iterrows():
        history = json.loads(r["history"])
        base = 0.5 if r["kind"] == "clf" else 0.0
        for t in grid:
            seen = [v for s, v in history if s <= t] or [history[0][1]]
            rows.append((r["model"], r["job"], t, max(seen) - history[0][1], history[-1][1] - base))
    d = pd.DataFrame(rows, columns=["model", "job", "t", "gain", "level"])
    top = d.groupby("job")["level"].transform("max")
    d = d[top > 0.02].assign(gain=lambda x: x["gain"] / top)
    return {"seconds": grid, "models": {m: g.groupby("t")["gain"].mean().tolist() for m, g in d.groupby("model")}}


def curve(runs: pd.DataFrame) -> dict:
    runs = runs[runs["variant"] == "tuned"]
    skill = stats.skill(runs, ["task", "rows"]).xs("tuned", axis=1, level=1)
    # Only datasets present at every size, so that the lines compare like with like.
    sizes = sorted(runs["rows"].unique())
    whole = skill.groupby(level="task").size()
    complete = whole[whole == len(sizes)].index
    mean = skill[skill.index.get_level_values("task").isin(complete)].groupby(level="rows").mean()
    return {"rows": sizes, "tasks": list(complete), "models": {m: mean[m].tolist() for m in mean if m != "dummy"}}


def synthetic(runs: pd.DataFrame) -> dict:
    out = {}
    for factor, g in runs[runs["variant"] == "default"].groupby("factor"):
        mean = g.groupby(["level", "model"])["score"].median().unstack()
        out[factor] = {"levels": mean.index.tolist(), "models": {m: mean[m].tolist() for m in mean}}
    return out


def forecasting(runs: pd.DataFrame, short: pd.DataFrame) -> dict:
    runs = runs[runs["variant"] != "failed"]
    table = stats.log_mase(runs, ["series"]).droplevel(1, axis=1)
    relative = table.sub(table["naive"], axis=0)
    info = runs.groupby("model")[["coverage80", "width80", "seconds"]].mean()
    freq = runs.groupby("series")["freq"].first()
    by_length = short[short["variant"] != "failed"].groupby("length")
    lengths = {}
    for length, g in by_length:
        t = stats.log_mase(g, ["series"]).droplevel(1, axis=1)
        lengths[int(length)] = np.exp(t.sub(t["naive"], axis=0).mean()).to_dict()
    ci = {m: np.exp(stats.interval(relative[m].to_numpy())) for m in table}
    return {
        "models": {
            m: {
                "error": np.exp(relative[m].mean()),
                "low": ci[m][0],
                "high": ci[m][1],
                "coverage": info.loc[m, "coverage80"],
                "width": info.loc[m, "width80"],
                "seconds": info.loc[m, "seconds"],
                "wins": int((table.idxmin(axis=1) == m).sum()),
            }
            for m in table
        },
        "by_freq": {
            f: np.exp(relative[freq.loc[relative.index] == f].mean()).to_dict() for f in ("h", "D", "MS")
        },
        "series": {s: {"freq": freq[s], "error": np.exp(relative.loc[s]).to_dict()} for s in table.index},
        "short": lengths,
        "friedman": stats.friedman(-table),
        "examples": examples(runs),
    }  # fmt: skip


def examples(runs: pd.DataFrame) -> dict:
    """The last forecast of every series, with the recent past, to draw predictions against reality."""
    out, data = {}, S.load() | S.load(expansion.SERIES)
    tail = {"D": 42, "h": 96, "MS": 30}
    for name, g in runs.groupby("series"):
        g = g[g["origin"] == g["origin"].max()]
        freq, y = data[name]
        start = pd.Timestamp(g["origin"].iloc[0])
        past = y[y.index < start].iloc[-tail[freq] :]
        out[name] = {
            "freq": freq,
            "start": f"{start:%Y-%m-%dT%H:%M}",
            "past": past.tolist(),
            "actual": json.loads(g["actual"].iloc[0]),
            "models": {r["model"]: {k: json.loads(r[k]) for k in ("median", "low", "high")} for _, r in g.iterrows()},
        }
    return out


def in_units(refits: pd.DataFrame) -> dict:
    """RMSE and MAE of every model on every numeric question, in euros, minutes or passengers."""
    refits = refits[refits["variant"].isin(OK) & refits["rmse_units"].notna()]
    tuned = stats.with_both_variants(refits)
    tuned = tuned[tuned["variant"] == "tuned"]
    tables = {m: tuned.pivot_table(index="task", columns="model", values=f"{m}_units") for m in ("rmse", "mae")}
    return {
        t: {"unit": errors.UNITS[t][0], **{m: table.loc[t].to_dict() for m, table in tables.items()}}
        for t in tables["rmse"].index
    }


def by_metric(rules: dict, runs: dict, refits: pd.DataFrame) -> dict:
    """The rules judged on real tables, judged again with other error measures. Only R² counts for the grade."""
    key = ["job", "model", "variant"]
    found = {}
    for name in ("tabular", "curve"):
        d = runs[name].copy()
        d["rmse"] = np.sqrt((1 - d["score"]).clip(lower=0))  # RMSE in standard deviations of the test target
        found[name] = {"r2": runs[name], **{m: errors.rescored(d, m) for m in ("rmse", "mae")}}
    units = runs["tabular"].drop(columns=["rmse_units", "mae_units"], errors="ignore")
    units = units.merge(refits[[*key, "rmse_units", "mae_units"]], on=key, how="left", validate="1:1")
    for m in ("rmse_units", "mae_units"):
        found["tabular"][m] = errors.rescored(units, m)
    out = {}
    for rule in rules["rules"] + rules["bonus"]:
        for metric, table in found.get(rule["test"]["experiment"], {}).items():
            r = stats.judge(rule, table, rules["margin"])
            out.setdefault(rule["id"], {})[metric] = {k: r[k] for k in ("verdict", "mean", "low", "high", "wins", "n")}
    return out


SHORT = ("verdict", "mean", "low", "high", "wins", "n")


def members() -> dict[str, set[str]]:
    """Groups of problems, to see whether a verdict depends on the kind of problem. None of them is graded."""
    first = {t for t, s in SPECS.items() if s.stage == 1}
    shape = {t: pd.read_parquet(TABLES / f"{t}.parquet") for t in SPECS}
    columns = {t: d.drop(columns=["target", "__group__"], errors="ignore").shape[1] for t, d in shape.items()}
    clf = {t for t, s in SPECS.items() if s.kind == "clf"}
    many = {t for t in clf if shape[t]["target"].nunique() > 2}
    return {
        "madrid": first | set(S.load()),
        "elsewhere": (set(SPECS) - first) | set(S.load(expansion.SERIES)),
        "spain": set(expansion.SPAIN),
        "large": set(expansion.LARGE),
        "tiny": {t for t, d in shape.items() if len(d) <= 400},
        "wide": {t for t, n in columns.items() if n >= 60},
        "narrow": {t for t, n in columns.items() if n <= 8},
        "numeric": set(SPECS) - clf,
        "binary": clf - many,
        "multiclass": many,
    }


def by_group(rules: dict, runs: dict) -> dict:
    """The rules judged on real problems, judged again inside each group with five problems or more."""
    groups, out = members(), {}
    for rule in rules["rules"] + rules["bonus"]:
        kind = rule["test"]["experiment"]
        if kind not in ("tabular", "curve", "series"):
            continue
        table = runs[kind]
        name = table["series" if kind == "series" else "task"]
        parts = {g: table[name.isin(names)] for g, names in groups.items()}
        if kind == "series" and "freq" not in rule["test"]:
            parts |= {f: table[table["freq"] == f] for f in ("h", "D", "MS")}
        for g, part in parts.items():
            if part.empty or part["series" if kind == "series" else "task"].nunique() < 5:
                continue
            r = stats.judge(rule, part, rules["margin"])
            if r["n"] >= 5:
                out.setdefault(rule["id"], {})[g] = {k: r[k] for k in SHORT}
    return out


def fragile(result: dict, margin: float) -> list[str]:
    """Problems whose removal, one at a time, would change the verdict."""
    values = pd.Series(result["differences"])
    changed = []
    for name in values.index:
        rest = values.drop(name).to_numpy(float)
        if stats.verdict(rest.mean(), *stats.interval(rest), margin) != result["verdict"]:
            changed.append(name)
    return changed


def build() -> dict:
    rules, labels = stats.load_rules(), yaml.safe_load(LABELS.read_text())
    first = {name: read_export(name) for name in ("tabular", "curve", "synthetic", "series", "short")}
    more = {name: read_export(f"{name}-more") for name in ("tabular", "curve", "series")}
    runs = first | {name: pd.concat([first[name], table], ignore_index=True) for name, table in more.items()}
    refits = pd.concat([read_export("errors"), more["tabular"]], ignore_index=True)
    judged = []
    for group in ("rules", "bonus"):
        for rule in rules[group]:
            result = stats.judge(rule, runs[rule["test"]["experiment"]], rules["margin"])
            before = stats.judge(rule, first[rule["test"]["experiment"]], rules["margin"])
            judged.append({**result, "first": {k: before[k] for k in SHORT},
                           "fragile": fragile(result, rules["margin"]),
                           "group": group, "rule": rule["rule"], "regla": rule["regla"],
                           "claim": rule["claim"], "source": rule["source"],
                           "unit": rule["test"]["experiment"]})  # fmt: skip
    # Two honesty checks on the first round: the first run of the lag models saw less history than the LSTM, and the
    # net held out rows.
    lagged = ["xgboost", "forest", "ridge"]
    old = first["series"]
    unequal = pd.concat([old[~old["model"].isin(lagged)], read_export("series-first")])
    by_id = {r["id"]: r for r in rules["rules"]}
    net = {**by_id["no-nets-on-tables"], "test": {**by_id["no-nets-on-tables"]["test"], "b": ["mlp_full", "tuned"]}}
    checks = {
        "lstm-series": stats.judge(by_id["lstm-series"], unequal, rules["margin"]),
        "no-nets-on-tables": stats.judge(
            net, pd.concat([first["tabular"], read_export("check-tables")]), rules["margin"]
        ),
    }
    out = {
        "labels": labels,
        "checks": checks,
        "rules": judged,
        "tabular": tabular(runs["tabular"]),
        "errors": in_units(refits),
        "metrics": by_metric(rules, runs, refits),
        "groups": by_group(rules, runs),
        "curve": curve(runs["curve"]),
        "synthetic": synthetic(runs["synthetic"]),
        "series": forecasting(runs["series"], runs["short"]),
        "failed": {k: int((v["variant"] == "failed").sum()) for k, v in runs.items()},
        "runs": int(sum(len(v) for v in runs.values())),
    }
    out = _clean(out)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":"), allow_nan=False))
    return out
