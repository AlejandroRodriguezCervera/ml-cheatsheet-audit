"""Judges the rules on images, texts and big tables and writes docs/data/second.json."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml

from .. import stats, store
from ..sources import ROOT
from . import judge as J
from .common import sources

OUT = ROOT / "docs" / "data" / "second.json"
# Left out after the runs, because every model got 100 %. The six GBIF files come from a few collections each, and an
# empty "uncertainty" already gives the bird one away, so this table cannot tell models apart.
BROKEN = ["bird_or_not"]
SECTIONS = ("images", "texts", "big", "speed")


def _curve(table: pd.DataFrame) -> dict:
    """Average skill and its 95 % interval, one row per size and one column per model."""
    out = {}
    for m in table.columns:
        rows = []
        for _, v in table[m].groupby(level="rows"):
            v = v.dropna().to_numpy()
            low, high = stats.interval(v)
            rows.append([round(float(q), 4) for q in (v.mean(), low, high)])
        out[m] = rows
    return out


def _tasks(runs: pd.DataFrame, table: pd.DataFrame, rows: int) -> dict:
    """Raw score and skill of every model on every dataset, at the largest size."""
    ok = runs[(runs["variant"] == "default") & (runs["rows"] == rows)]
    raw = ok.pivot_table(index="task", columns="model", values="score")
    out = {}
    for t in raw.index:
        if t not in table.index:
            continue
        out[t] = {
            "used": int(ok.loc[ok["task"] == t, "used"].max()),
            "scores": raw.loc[t].dropna().round(4).to_dict(),
            "skill": table.loc[t].dropna().round(4).to_dict(),
        }
    return out


def section(name: str, runs: pd.DataFrame) -> dict:
    if name == "speed":
        ok = runs[runs["variant"] == "default"]
        return {
            m: ok.pivot_table(index="task", columns="model", values=m).round(4).to_dict("index")
            for m in ("seconds", "score")
        }
    if name == "big":
        wide = J.million(runs).drop(columns="dummy", level=0)
        table = wide.stack(level=1, future_stack=True)
        table.index.names = ["task", "rows"]
    else:
        table = J.by_size(runs).drop(columns="dummy")
    table = table.sort_index()
    sizes = sorted(table.index.unique("rows"))
    seconds = runs[(runs["variant"] == "default") & (runs["rows"] == sizes[-1])].groupby("model")["seconds"].median()
    return {
        "rows": [int(s) for s in sizes],
        "models": _curve(table),
        "tasks": _tasks(runs, table.xs(sizes[-1], level="rows"), sizes[-1]),
        "seconds": seconds.round(2).to_dict(),
        "failed": int((runs["variant"] == "failed").sum()),
    }


def corrected(runs: pd.DataFrame, check: pd.DataFrame) -> pd.DataFrame:
    """The plan left the linear models at a disadvantage on texts and on some big tables: see both ``check_job``
    functions. Their second run replaces the first, and the verdicts of the first are published next to them."""
    return pd.concat([runs[~runs["model"].isin(check["model"].unique())], check], ignore_index=True)


def build(read=store.read_export, out: Path = OUT) -> dict:
    book = J.load_rules()
    runs = {name: read(name) for name in SECTIONS}
    planned = {name: runs[name] for name in ("texts", "big")}
    runs |= {name: corrected(first, read(f"{name}-check")) for name, first in planned.items()}
    everything = runs["big"]
    runs |= {name: runs[name][~runs[name]["job"].str.split("#").str[0].isin(BROKEN)] for name in ("big", "speed")}
    verdicts = []
    for r in book["rules"]:
        unit = r["test"]["experiment"]
        entry = {**{k: r[k] for k in ("rule", "regla", "source")}, "group": "rules", "unit": unit}
        entry |= J.judge(r, runs[unit], book["margin"])
        if unit in planned:
            first = J.judge(r, planned[unit], book["margin"])
            if unit == "big":
                broken = J.judge(r, everything, book["margin"])
                entry["with_broken"] = {k: broken[k] for k in ("verdict", "mean", "low", "high", "wins", "n")}
            entry["planned"] = {k: first[k] for k in ("verdict", "mean", "low", "high", "wins")}
        verdicts.append(entry)
    result = {
        "rules": verdicts,
        **{name: section(name, runs[name]) for name in SECTIONS},
        "labels": {
            **yaml.safe_load(Path(__file__).with_name("labels_es.yaml").read_text()),
            "sources": {
                t: {"from": v["from"], "licence": v["licence"]} for part in sources().values() for t, v in part.items()
            },
        },
    }
    text = json.dumps(result, ensure_ascii=False, default=float, allow_nan=False)  # browsers refuse NaN
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    return result
