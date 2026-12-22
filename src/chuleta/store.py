"""Results live in one DuckDB file so an interrupted run continues where it stopped."""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pandas as pd

from .sources import ROOT

DB = ROOT / "results" / "chuleta.duckdb"
EXPORT = ROOT / "results" / "tables"


def connect(path: Path = DB) -> duckdb.DuckDBPyConnection:
    path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(path))
    con.execute(
        "CREATE TABLE IF NOT EXISTS runs (experiment TEXT, job TEXT, model TEXT, variant TEXT, info JSON, "
        "metrics JSON, PRIMARY KEY (experiment, job, model, variant))"
    )
    return con


def done(con, experiment: str) -> set[tuple[str, str]]:
    return set(con.execute("SELECT job, model FROM runs WHERE experiment = ?", [experiment]).fetchall())


def save(con, experiment: str, rows: list[dict]) -> None:
    con.executemany(
        "INSERT OR REPLACE INTO runs VALUES (?, ?, ?, ?, ?, ?)",
        [
            [experiment, r["job"], r["model"], r.get("variant", ""), json.dumps(r["info"]), json.dumps(r["metrics"])]
            for r in rows
        ],
    )


def table(con, experiment: str) -> pd.DataFrame:
    raw = con.execute(
        "SELECT job, model, variant, info, metrics FROM runs WHERE experiment = ? ORDER BY ALL", [experiment]
    ).fetchall()
    return pd.DataFrame(
        [{"job": j, "model": m, "variant": v, **json.loads(i), **json.loads(x)} for j, m, v, i, x in raw]
    )


def export(con) -> None:
    """One plain Parquet file per experiment: small, diffable by row count, readable anywhere."""
    EXPORT.mkdir(parents=True, exist_ok=True)
    for (experiment,) in con.execute("SELECT DISTINCT experiment FROM runs").fetchall():
        df = table(con, experiment)
        for c in df.columns:
            if df[c].map(lambda v: isinstance(v, (list, dict))).any():
                df[c] = df[c].map(json.dumps)
        df.to_parquet(EXPORT / f"{experiment}.parquet", index=False)


def read_export(experiment: str) -> pd.DataFrame:
    return pd.read_parquet(EXPORT / f"{experiment}.parquet")
