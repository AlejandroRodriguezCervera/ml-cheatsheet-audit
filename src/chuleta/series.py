"""The forecasting benchmark: daily, hourly and monthly series that keep running after January 2025.

The most recent foundation model in the study (Chronos-3) was trained on data up to 2025-01-15.
Every forecast in the benchmark starts after that date, so no model can have seen the answers.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .sources import RAW, ROOT, keys, number, read
from .tasks import MONTHS, clean
from .tasks import date as parse_date

PATH = ROOT / "data" / "benchmark" / "series.parquet"
FIRST_ORIGIN = pd.Timestamp("2025-02-01")
SETTINGS = {
    "D": dict(horizon=14, season=7, origins=8, history=90),
    "h": dict(horizon=24, season=24, origins=8, history=24 * 28),
    "MS": dict(horizon=6, season=12, origins=5, history=24),
}


def _long(name: str, freq: str, y: pd.Series) -> pd.DataFrame:
    """Regular series. Gaps are filled and marked, so no forecast is ever judged on a filled value.

    Hourly gaps copy the same hour of the week before; the others are joined with a straight line.
    """
    y = y.sort_index().asfreq(freq)
    missing = y.isna()
    longest = missing[FIRST_ORIGIN:].groupby((~missing).cumsum()).sum().max()
    if longest > {"D": 7, "h": 72, "MS": 0}[freq]:
        raise ValueError(f"{name}: a gap of {longest} steps inside the test period")
    if freq == "h":
        y = y.fillna(y.shift(24 * 7))
    y = y.interpolate().to_numpy(float)
    return pd.DataFrame({"series": name, "freq": freq, "ds": missing.index, "y": y, "filled": missing.to_numpy()})


def _m30() -> list[pd.DataFrame]:
    text = (RAW / "calle30.csv").read_text(encoding="utf-8")
    row = r"<Fecha>([\d/]+)</Fecha><UsuariosCalle30>(\d+) .*?<velocidadMedia>([\d.]+) "
    d = pd.DataFrame(re.findall(row, text), columns=["ds", "vehicles", "speed"])
    d = d.set_index(pd.to_datetime(d["ds"], format="%d/%m/%Y"))[["vehicles", "speed"]].astype(float).sort_index()
    return [_long("m30_vehicles", "D", d["vehicles"]["2019":]), _long("m30_speed", "D", d["speed"]["2019":])]


def _buses() -> list[pd.DataFrame]:
    d = pd.concat([read(k) for k in keys("viajeros_")], ignore_index=True)
    d["ds"], d["hour"], d["n"] = pd.to_datetime(d["Fecha"]), number(d["Franja"].str[1:]), number(d["TotalViajeros"])
    recent = d[d["ds"] >= "2024-12-01"]
    return [
        _long("bus_riders", "D", d.groupby("ds")["n"].sum()),
        _long("night_bus_riders", "D", d[d["hour"] < 6].groupby("ds")["n"].sum()),
        _long(
            "bus_riders_hourly",
            "h",
            recent.groupby(recent["ds"] + pd.to_timedelta(recent["hour"] % 24, "h"))["n"].sum(),
        ),
    ]


def parked(d: pd.DataFrame) -> pd.Series:
    """Cars inside the public car parks, hour by hour, as a share of all their spaces (%)."""
    d = d[["dateServ", "hour", "idParking", "freeParking", "parkingSpaces"]].apply(
        lambda c: c if c.name == "dateServ" else number(c)
    )
    d = d[(d["freeParking"] >= 0) & (d["freeParking"] <= d["parkingSpaces"])]
    d = d.assign(ds=pd.to_datetime(d["dateServ"]) + pd.to_timedelta(d["hour"], "h"))
    d = d.drop_duplicates(["ds", "idParking"])
    share = 100 * (1 - d["freeParking"] / d["parkingSpaces"])
    return share.groupby(d["ds"]).mean()[share.groupby(d["ds"]).size() >= 15]


def _parking() -> list[pd.DataFrame]:
    y = parked(pd.concat([read(k) for k in keys("parking_")], ignore_index=True))
    at = lambda hour: y[y.index.hour == hour].rename(lambda t: t.normalize())
    return [_long("parked_hourly", "h", y), _long("parked_noon", "D", at(12)), _long("parked_night", "D", at(3))]


COMPLAINTS = {
    "complaints": "", "complaints_furniture": "retirada de elementos", "complaints_bins": "contenedores",
    "complaints_lights": "alumbrado",
}  # fmt: skip


def complaints(d: pd.DataFrame) -> pd.DataFrame:
    """Reports by neighbours per day: all of them and a few topics."""
    when, topic = (
        pd.to_datetime(d["FECHA_DE_RECEPCION"], format="%d/%m/%Y", errors="coerce"),
        clean(d["CATEGORIA_NIVEL1"]),
    )
    topics = {**COMPLAINTS, "pests": "plagas|ratas", "potholes": "calzadas"}
    return pd.DataFrame(
        {k: when[topic.str.contains(v, na=v == "")].value_counts() for k, v in topics.items()}
    ).sort_index()


def _complaints() -> list[pd.DataFrame]:
    d = pd.concat([complaints(read(k)) for k in keys("recibidos_")]).fillna(0)
    d = d.groupby(level=0).sum()
    months = d[["pests", "potholes"]][:"2026-11-30"].resample("MS").sum()
    return [_long(k, "D", d[k]) for k in COMPLAINTS] + [
        _long("pest_complaints", "MS", months["pests"]),
        _long("pothole_complaints", "MS", months["potholes"]),
    ]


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
    weather = {83: "temperature", 81: "wind_speed", 86: "humidity", 88: "solar_radiation"}
    parts = _m30() + _buses() + _parking() + _complaints() + _station_days("meteo_", weather) + _crashes() + _monthly()
    df = pd.concat(parts, ignore_index=True)
    PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(PATH, index=False, compression="zstd")
    return df


def load(path=PATH) -> dict[str, tuple[str, pd.Series]]:
    df = pd.read_parquet(path)
    out = {}
    for name, g in df.groupby("series"):
        y = g.set_index("ds")["y"]
        y.attrs["filled"] = g["filled"].to_numpy().nonzero()[0].tolist()
        out[name] = (g["freq"].iloc[0], y)
    return out


def origins(y: pd.Series, freq: str) -> list[int]:
    """Evenly spaced forecast origins (positions of the first forecast step), all after January 2025.

    An origin whose horizon contains a filled value moves to the nearest clean window.
    """
    s = SETTINGS[freq]
    first = max(int(y.index.searchsorted(FIRST_ORIGIN)), s["history"])
    last = len(y) - s["horizon"]
    filled = np.zeros(len(y) + 1)
    filled[y.attrs.get("filled", [])] = 1
    clean_ = [o for o in range(first, last + 1) if not filled[o : o + s["horizon"]].any()]
    if not clean_:
        return []
    wanted = np.linspace(first, last, s["origins"])
    return sorted({min(clean_, key=lambda o: (abs(o - w), o)) for w in wanted.round()})
