"""Second round: problems that the first 78 lacked. Written, committed and drawn before running any model on them.

The first round came only from Madrid, 32 of its 41 tables stopped at 3,000 training rows, half had 8 columns or fewer
and there were two hourly series. ``PLAN.md`` explains the quotas. Nothing here was chosen by looking at a score:

* 26 tables are drawn at random, by quota, from the openly licensed part of the BeyondArena collection.
* 4 tables are Spanish: flats in Barcelona and Valencia, fuel prices, and street noise in Barcelona.
* 17 series are hourly or daily: noise in Barcelona and shared bikes in four American cities.
"""

from __future__ import annotations

import io
import json
import random
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from . import series as S
from . import tasks as T
from .sources import RAW, ROOT

MORE = RAW / "more"
SERIES = ROOT / "data" / "benchmark" / "series-more.parquet"
ARENA = json.loads(Path(__file__).with_name("arena.json").read_text(encoding="utf-8"))
HUB = "https://huggingface.co/datasets/"
SEED = 20261223
MAX_LARGE = 60_000  # rows stored for the large tables
LARGE_TRAIN, LARGE_TEST, LARGE_BUDGET, REPEATS = 20_000, 2_000, 60.0, 2
PFN_LIMIT = 10_000  # rows TabPFN v2 was built for; larger tables give it a random sample of this size


def draw() -> dict[str, list[str]]:
    """Quotas by shape. Families of near-copies keep one member; churn is one of my other projects."""
    copies = ("heart_disease_h", "heart_disease_va", "wine")
    pool = [d for d in ARENA if d["columns"] <= 250 and not d["name"].startswith(copies)]
    rng, used = random.Random(SEED), set()

    def pick(n, fits):
        names = rng.sample(sorted(d["name"] for d in pool if fits(d) and d["name"] not in used), n)
        used.update(names)
        return names

    return {
        "large": pick(4, lambda d: d["rows"] >= 25_000 and d["columns"] <= 50),
        "wide": pick(6, lambda d: d["columns"] >= 60 and d["rows"] >= 500),
        "multiclass": pick(8, lambda d: (d["classes"] >= 3 and d["rows"] >= 400) or d["classes"] >= 5),
        "tiny": pick(8, lambda d: d["rows"] <= 400),
    }


DRAW = draw()
SPAIN = ["barcelona_flats", "valencia_flats", "fuel_price", "street_noise"]
LARGE = {*DRAW["large"], *SPAIN}
TABLES = [*SPAIN, *(n for names in DRAW.values() for n in names)]
CURVE = random.Random(SEED).sample(sorted(set(TABLES) - set(DRAW["tiny"])), 10)
CURVE_ROWS = [50, 100, 250]


# ------------------------------------------------------------------ tables


def _arena(entry: dict):
    def build() -> pd.DataFrame:
        d = pd.read_parquet(MORE / f"{entry['name']}.parquet")
        y, group = d.pop(entry["target"]), d.pop(entry["group"]) if entry["group"] else None
        if entry["kind"] == "clf":
            y = pd.factorize(y.astype(str), sort=True)[0]
        d.columns = [f"x{i:03d}" for i in range(d.shape[1])]
        for c in d.select_dtypes("bool"):
            d[c] = d[c].astype(int)
        d = d.assign(target=np.asarray(y, float) if entry["kind"] == "reg" else y)
        return d if group is None else d.assign(__group__=group.astype(str))

    return build


def _flats(city: str):
    def build() -> pd.DataFrame:
        d = pd.read_parquet(MORE / f"{city}.parquet")
        x = d.drop(columns=["PRICE", "UNITPRICE", "ASSETID"]).apply(pd.to_numeric, errors="coerce")
        x.columns = [c.lower() for c in x]
        return x.assign(target=np.log(d["PRICE"].astype(float)), __group__=d["ASSETID"].astype(str))

    return build


def fuel_price() -> pd.DataFrame:
    d = pd.read_parquet(MORE / "fuel.parquet")
    d["month"] = d["timestamp"].dt.month
    keep = ["id", "brand", "province", "municipality", "latitude", "longitude", "fuel_name", "month"]
    d = d[d["price"].between(0.3, 5)]  # a few stations report cents or typing errors
    d = d.groupby(keep, observed=True)["price"].median().reset_index()
    return d.rename(columns={"price": "target", "id": "__group__"})


def _noise() -> pd.DataFrame:
    d = pd.read_parquet(MORE / "noise.parquet")
    d = d[~d["suspect"]]
    return d.assign(ds=d["time"].dt.tz_localize(None))


def street_noise() -> pd.DataFrame:
    d, sensors = _noise(), pd.read_parquet(MORE / "sensors.parquet")
    d = d[d["ds"].dt.year == 2025].sample(MAX_LARGE, random_state=0).merge(sensors, on="sensor_id")
    keep = ["street_type", "neighbourhood", "district", "latitude", "longitude", "purpose"]
    return d[keep].assign(hour=d["ds"].dt.hour, weekday=d["ds"].dt.dayofweek, month=d["ds"].dt.month,
                          target=d["laeq_db"], __group__=d["sensor_id"])  # fmt: skip


def register() -> None:
    """Adds the new tables to ``tasks.SPECS`` under stage 2, so everything that reads a task finds them."""
    entries = {d["name"]: d for d in ARENA}
    own = {
        "barcelona_flats": (_flats("Barcelona"), "Asking price of a flat in Barcelona", "Idealista 2018, ODbL"),
        "valencia_flats": (_flats("Valencia"), "Asking price of a flat in Valencia", "Idealista 2018, ODbL"),
        "fuel_price": (fuel_price, "Price of fuel at a petrol station in Spain", "Spain fuel prices 2024, CC BY 4.0"),
        "street_noise": (street_noise, "Noise in a street the model has not seen", "Barcelona noise, CC BY 4.0"),
    }
    for name in TABLES:
        if name in own:
            build, question, source = own[name]
            T.SPECS[name] = T.Spec(name, "reg", question, source, build, 2)
        else:
            e = entries[name]
            T.SPECS[name] = T.Spec(name, e["kind"], name.replace("_", " "), f"{e['original']}, {e['license']}",
                                   _arena(e), 2)  # fmt: skip


# ------------------------------------------------------------------ series


def build_series() -> pd.DataFrame:
    """Hourly and daily series of 2025-26. Sensors are drawn at random among those that measured almost every hour."""
    out = []
    d = _noise()
    d = d[d["ds"] >= "2024-01-01"]
    count = d[d["ds"] >= "2024-12-01"].groupby("sensor_id").size()
    first = d.groupby("sensor_id")["ds"].min()
    good = sorted(set(count[count >= 14_400].index) & set(first[first < "2024-02-01"].index))
    chosen = random.Random(SEED).sample(good, len(good))
    tries = iter(chosen)

    def add(freq, wanted):
        done = 0
        while done < wanted:
            sensor = next(tries)
            y = d[d["sensor_id"] == sensor].groupby("ds")["laeq_db"].mean()
            y = y["2024-12-01":] if freq == "h" else y.resample("D").mean()
            try:
                out.append(S._long(f"noise_{sensor}{'_hourly' if freq == 'h' else ''}", freq, y))
                done += 1
            except ValueError:  # a long gap inside the test period
                continue

    add("h", 6)
    add("D", 3)
    bikes = pd.read_parquet(MORE / "bikes.parquet")
    for city in bikes:
        y = bikes[city][: "2026-08-31" if city == "boston" else None]  # the September 2026 file of Boston is empty
        y = y.fillna(0)  # an hour without trips
        out.append(S._long(f"bikes_{city}_hourly", "h", y["2024-12-01":]))
        out.append(S._long(f"bikes_{city}", "D", y.resample("D").sum()))
    df = pd.concat(out, ignore_index=True)
    df.to_parquet(SERIES, index=False, compression="zstd")
    return df


# ------------------------------------------------------------------ download

BIKES = {"capitalbikeshare-data": "washington", "divvy-tripdata": "chicago", "hubway-data": "boston",
         "baywheels-data": "san_francisco"}  # fmt: skip


def _bikes(client: httpx.Client) -> pd.DataFrame:
    """Only the number of trips that start in each hour is kept."""

    def month(bucket, key):
        archive = zipfile.ZipFile(io.BytesIO(client.get(f"https://s3.amazonaws.com/{bucket}/{key}").content))
        names = [n for n in archive.namelist() if n.endswith(".csv") and "__MACOSX" not in n]
        starts = pd.concat(pd.read_csv(archive.open(n), usecols=["started_at"], dtype=str)["started_at"] for n in names)
        return pd.to_datetime(starts.str[:13], format="%Y-%m-%d %H").value_counts()

    out = {}
    for bucket, city in BIKES.items():
        listing = client.get(f"https://s3.amazonaws.com/{bucket}/").text
        files = re.findall(r"<Key>(20(?:24|25|26)\d\d[^<]*zip)</Key>", listing)
        with ThreadPoolExecutor(3) as pool:
            parts = list(pool.map(lambda k, b=bucket: month(b, k), files))
        out[city] = pd.concat(parts).groupby(level=0).sum()
    return pd.DataFrame(out).sort_index()


def download() -> None:
    """Fetch what is missing in ``data/raw/more``. The flats need the ``rdata`` package to open an R file."""
    MORE.mkdir(parents=True, exist_ok=True)
    noise = HUB + "carlesonielfa/barcelona-noise-hourly/resolve/main/"
    files = {
        "noise": noise + "hourly/train-00000-of-00001.parquet",
        "sensors": noise + "sensors/train-00000-of-00001.parquet",
        "fuel": HUB + "xus/Spain-Fuel-Prices/resolve/main/fuel-prices-2024-SPAIN.parquet",
        **{d["name"]: f"{HUB}TabArena/BeyondArena/resolve/main/{d['path']}/dataset.parquet"
           for d in ARENA if d["name"] in TABLES},
    }  # fmt: skip
    with httpx.Client(follow_redirects=True, timeout=300) as client:
        for name, url in files.items():
            if not (MORE / f"{name}.parquet").exists():
                (MORE / f"{name}.parquet").write_bytes(client.get(url).raise_for_status().content)
        for city in ("Barcelona", "Valencia"):
            if not (MORE / f"{city}.parquet").exists():
                import rdata

                url = f"https://raw.githubusercontent.com/paezha/idealista18/master/data/{city}_Sale.rda"
                (MORE / f"{city}.rda").write_bytes(client.get(url).raise_for_status().content)
                flats = pd.DataFrame(rdata.read_rda(MORE / f"{city}.rda")[f"{city}_Sale"])
                flats.drop(columns="geometry").to_parquet(MORE / f"{city}.parquet")
        if not (MORE / "bikes.parquet").exists():
            _bikes(client).to_parquet(MORE / "bikes.parquet")


register()
