"""Small client for the public Red Eléctrica API (https://www.ree.es/es/apidatos)."""

from __future__ import annotations

import time
from datetime import date, timedelta

import httpx
import pandas as pd

BASE = "https://apidatos.ree.es/es/datos"
PENINSULA = {"geo_trunc": "electric_system", "geo_limit": "peninsular", "geo_ids": "8741"}


def fetch(widget: str, start: date, end: date, trunc: str = "day", **params) -> pd.DataFrame:
    """One API window as long rows: title, ds (local time, naive), y."""
    query = {
        "start_date": f"{start:%Y-%m-%d}T00:00",
        "end_date": f"{end:%Y-%m-%d}T23:59",
        "time_trunc": trunc,
        **params,
    }
    for attempt in range(5):
        response = httpx.get(f"{BASE}/{widget}", params=query, timeout=60)
        if response.status_code == 200:
            break
        time.sleep(2**attempt)
    response.raise_for_status()
    rows = [
        (item["attributes"]["title"], value["datetime"][:19], value["value"])
        for item in response.json().get("included", [])
        for value in item["attributes"].get("values") or []
    ]
    df = pd.DataFrame(rows, columns=["title", "ds", "y"])
    df["ds"] = pd.to_datetime(df["ds"])
    return df


def _windows(start: date, end: date, days: int):
    while start <= end:
        stop = min(end, start + timedelta(days=days - 1))
        yield start, stop
        start = stop + timedelta(days=1)


def _join(parts: list[pd.DataFrame]) -> pd.DataFrame:
    # Some answers spill over into the neighbouring window, so the same day can come twice.
    return pd.concat(parts, ignore_index=True).drop_duplicates(["title", "ds"])


def demand(start: date, end: date) -> pd.DataFrame:
    parts = [fetch("demanda/evolucion", a, b, **PENINSULA) for a, b in _windows(start, end, 360)]
    return _join(parts)


def generation(start: date, end: date) -> pd.DataFrame:
    parts = [fetch("generacion/estructura-generacion", a, b, **PENINSULA) for a, b in _windows(start, end, 360)]
    return _join(parts)


def prices(start: date, end: date) -> pd.DataFrame:
    """Hourly prices. The spot market moved to 15-minute prices in October 2025, so average them."""
    parts = [fetch("mercados/precios-mercados-tiempo-real", a, b, "hour") for a, b in _windows(start, end, 28)]
    df = pd.concat(parts, ignore_index=True)
    df["title"] = df["title"].map(lambda t: "spot" if "spot" in t.lower() else "pvpc")
    df["ds"] = df["ds"].dt.floor("h")
    return df.groupby(["title", "ds"], as_index=False)["y"].mean()
