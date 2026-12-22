"""The forecasting benchmark: daily, hourly and monthly series that keep running after January 2025.

The most recent foundation model in the study (Chronos-3) was trained on data up to 2025-01-15.
Every forecast in the benchmark starts after that date, so no model can have seen the answers.
"""

from __future__ import annotations

from datetime import date

import pandas as pd

from . import ree
from .sources import RAW, ROOT, keys, number, read
from .tasks import MONTHS, clean
from .tasks import date as parse_date

PATH = ROOT / "data" / "benchmark" / "series.parquet"
FIRST_ORIGIN = pd.Timestamp("2025-02-01")
SETTINGS = {
    "D": dict(horizon=14, season=7, origins=8),
    "h": dict(horizon=24, season=24, origins=8),
    "MS": dict(horizon=6, season=12, origins=5),
}


def _long(name: str, freq: str, y: pd.Series) -> pd.DataFrame:
    y = y.sort_index().asfreq(freq)
    # Long gaps (24 days of weather in December 2024, five closed months in 2020) all fall before the first
    # forecast origin. After it only single steps are missing, such as the hour lost in March.
    missing = y[FIRST_ORIGIN:].isna()
    if (missing & missing.shift(fill_value=False)).any():
        raise ValueError(f"{name}: a long gap inside the test period")
    y = y.interpolate().dropna()
    return pd.DataFrame({"series": name, "freq": freq, "ds": y.index, "y": y.to_numpy(float)})


def _cached(name: str, fetch) -> pd.DataFrame:
    path = RAW / f"ree_{name}.parquet"
    if not path.exists():
        RAW.mkdir(parents=True, exist_ok=True)
        fetch(date(2021, 1, 1), date(2026, 12, 21)).to_parquet(path, index=False)
    return pd.read_parquet(path)


def _ree() -> list[pd.DataFrame]:
    out = [_long("electricity_demand", "D", _cached("demand", ree.demand).set_index("ds")["y"])]
    generation = _cached("generation", ree.generation).pivot_table(index="ds", columns="title", values="y")
    names = {
        "Eólica": "wind_power", "Solar fotovoltaica": "solar_power", "Hidráulica": "hydro_power",
        "Nuclear": "nuclear_power", "Ciclo combinado": "gas_power", "Cogeneración": "cogeneration",
    }  # fmt: skip
    out += [_long(new, "D", generation[old]) for old, new in names.items()]
    price = _cached("prices", ree.prices).pivot_table(index="ds", columns="title", values="y")
    out.append(_long("spot_price", "D", price["spot"].resample("D").mean()))
    recent = price[price.index >= "2024-12-01"]
    out += [_long("spot_price_hourly", "h", recent["spot"]), _long("home_price_hourly", "h", recent["pvpc"])]
    return out


def _station_days(prefix: str, magnitudes: dict[int, str]) -> list[pd.DataFrame]:
    d = pd.concat([read(k) for k in keys(prefix)], ignore_index=True)
    d = d[number(d["ANO"]) >= 2019]
    long = d.melt(["ESTACION", "MAGNITUD", "ANO", "MES"], [f"D{i:02d}" for i in range(1, 32)], "day", "y")
    flags = d.melt(["ESTACION", "MAGNITUD", "ANO", "MES"], [f"V{i:02d}" for i in range(1, 32)], "day", "ok")
    long = long[flags["ok"].eq("V").to_numpy()]
    parts = dict(year=number(long["ANO"]), month=number(long["MES"]), day=number(long["day"].str[1:]))
    long["ds"] = pd.to_datetime(parts, errors="coerce")
    long["y"], long["m"] = number(long["y"]), number(long["MAGNITUD"])
    daily = long.dropna(subset=["ds"]).groupby(["ds", "m"])["y"].mean().unstack()
    return [_long(name, "D", daily[m]) for m, name in magnitudes.items() if m in daily]


def _crashes() -> list[pd.DataFrame]:
    parts = []
    for key in keys("accidentes_"):
        d = read(key)
        if "num_expediente" in d:
            parts.append(d[["num_expediente", "fecha"]].assign(alcohol=d["positiva_alcohol"].eq("S")))
    d = pd.concat(parts, ignore_index=True)
    d["ds"] = parse_date(d["fecha"])
    d = d[d["ds"].between("2019-01-01", "2026-10-31")]
    crashes = d.groupby("ds")["num_expediente"].nunique()
    m30 = pd.concat([read(k)[["fecha"]] for k in keys("m30_") if k >= "m30_2021"])
    m30 = parse_date(m30["fecha"]).value_counts().sort_index()
    days = pd.date_range("2021-01-01", "2025-12-31")
    return [
        _long("traffic_crashes", "D", crashes),
        _long("m30_incidents", "D", m30.reindex(days, fill_value=0)),
        _long("traffic_crashes_monthly", "MS", crashes.resample("MS").sum()),
        _long(
            "drink_driving_monthly",
            "MS",
            d[d["alcohol"]].groupby("ds")["num_expediente"].nunique().resample("MS").sum(),
        ),
    ]


def _month(year: pd.Series, month: pd.Series) -> pd.Series:
    if not pd.api.types.is_numeric_dtype(month):
        month = clean(month).map(MONTHS)
    return pd.to_datetime(dict(year=year, month=month, day=1), errors="coerce")


def _monthly() -> list[pd.DataFrame]:
    out = []
    samur = pd.concat([read(k)[["Año", "Mes"]] for k in keys("samur_2")], ignore_index=True)
    out.append(_long("ambulance_calls", "MS", _month(number(samur["Año"]), samur["Mes"]).value_counts()))

    fire = pd.concat([read(k) for k in keys("bomberos_")], ignore_index=True)
    year = number(fire.filter(regex="^A.O$").bfill(axis=1).iloc[:, 0])
    kinds = [c for c in fire if c.startswith(("FUEGOS", "DA", "SALV", "INCID", "SALIDAS", "SERVICIOS"))]
    total = sum(number(fire[c]).fillna(0) for c in kinds)
    out.append(_long("fire_brigade_callouts", "MS", total.groupby(_month(year, fire["MES"])).sum()))
    out.append(_long("fires", "MS", number(fire["FUEGOS"]).groupby(_month(year, fire["MES"])).sum()))

    waste = read("residuos")
    when, tonnes = _month(number(waste["año"]), number(waste["mes"])), number(waste["peso (t)"])
    out.append(_long("rubbish_tonnes", "MS", tonnes.groupby(when).sum()))
    bio = clean(waste["tipo_fraccion"]).eq("biorresiduo")
    out.append(_long("organic_waste_tonnes", "MS", tonnes[bio].groupby(when[bio]).sum()))

    members = pd.concat([read(k).iloc[:, [0, 5]].set_axis(["n", "m"], axis=1) for k in keys("abonos_")])
    short = {k[:3]: v for k, v in MONTHS.items()}
    label = clean(members["m"]).str.extract(r"([a-z]{3})\w*[-\s.]*(\d{2,4})$")
    when = _month(2000 + number(label[1]) % 100, label[0].map(short).astype(float))
    out.append(_long("sports_members", "MS", number(members["n"]).groupby(when).sum()))

    market = pd.concat(
        [read(k).iloc[:, [0, 3, 6, 7]].set_axis(["d", "p", "kg", "eur"], axis=1) for k in keys("mercamadrid_")]
    )
    market = market[market["d"].str.match(r"\s*\d{8}", na=False)]
    market["ds"] = pd.to_datetime(market["d"].str.strip().str[:6] + "01", format="%Y%m%d")
    market["p"], market["kg"], market["eur"] = clean(market["p"]), number(market["kg"]), number(market["eur"])
    wanted = {
        "tomato_price": "tomate", "orange_price": "naranja", "potato_price": "patata", "lettuce_price": "lechuga",
        "lemon_price": "lim[oó]n", "hake_price": "merluza", "pepper_price": "pimiento", "strawberry_price": "fres[oó]n",
    }  # fmt: skip
    for name, pattern in wanted.items():
        d = market[market["p"].str.contains(pattern, na=False)]
        cost = (d["kg"] * d["eur"]).groupby(d["ds"]).sum()
        out.append(_long(name, "MS", cost / d.groupby("ds")["kg"].sum()))

    contracts = pd.concat([read(k).filter(like="FECHA DE ADJUDICACI").iloc[:, 0] for k in keys("contratos_")])
    counts = parse_date(contracts).dropna().dt.to_period("M").dt.to_timestamp().value_counts().sort_index()
    out.append(_long("small_contracts", "MS", counts["2023-01-01":"2026-10-01"]))
    return out


def build() -> pd.DataFrame:
    air = {8: "no2", 14: "ozone", 10: "pm10", 9: "pm25"}
    weather = {83: "temperature", 81: "wind_speed", 86: "humidity", 88: "solar_radiation"}
    parts = _ree() + _station_days("aire_", air) + _station_days("meteo_", weather) + _crashes() + _monthly()
    df = pd.concat(parts, ignore_index=True)
    PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(PATH, index=False, compression="zstd")
    return df


def load() -> dict[str, tuple[str, pd.Series]]:
    df = pd.read_parquet(PATH)
    return {name: (g["freq"].iloc[0], g.set_index("ds")["y"]) for name, g in df.groupby("series")}


def origins(y: pd.Series, freq: str) -> list[int]:
    """Evenly spaced forecast origins (positions of the first forecast step), all after January 2025."""
    s = SETTINGS[freq]
    first = max(int(y.index.searchsorted(FIRST_ORIGIN)), 2 * s["season"])
    last = len(y) - s["horizon"]
    if last < first:
        return []
    step = (last - first) / max(1, s["origins"] - 1)
    return sorted({round(first + i * step) for i in range(s["origins"])})
