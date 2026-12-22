"""The live league: every day each model predicts tomorrow's Spain, and they play football matches over it.

* A stadium is one real number per day (electricity demand, wind power, NO2 in Madrid...).
* Every matchday each model meets one rival. In each stadium the model with the clearly smaller error scores
  a goal (at least 5 % smaller; closer than that nobody scores). More goals wins: 3 points, a draw is 1.
* Twelve teams play a double round robin, so a season lasts 22 days.

Forecasts are issued in the morning of day D for D+1 using data up to D-1 and are only ever appended to
``data/league/forecasts.csv``, so the commit history shows they existed before the answer did.
"""

from __future__ import annotations

import io
import json
from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

import httpx
import numpy as np
import pandas as pd

from . import ree, series
from .sources import ROOT, number

HOME = ROOT / "data" / "league"
HISTORY, FORECASTS = HOME / "history.csv", HOME / "forecasts.csv"
SITE = ROOT / "docs" / "data" / "league.json"
AIR = "https://ciudadesabiertas.madrid.es/dynamicAPI/API/query/calair_tiemporeal_ult.csv?pageSize=20000"

STADIUMS = {
    "electricity_demand": "Demanda eléctrica",
    "spot_price": "Precio de la luz",
    "wind_power": "Eólica",
    "solar_power": "Solar",
    "hydro_power": "Hidráulica",
    "gas_power": "Gas",
    "no2": "NO2 en Madrid",
}
TEAMS = {
    "naive": "Semana pasada", "arima": "AutoARIMA", "ets": "ETS", "theta": "Theta", "prophet": "Prophet",
    "ridge": "Lineal", "forest": "Random Forest", "xgboost": "XGBoost", "lstm": "LSTM",
    "chronos": "Chronos-3", "timesfm": "TimesFM 2.5", "combo": "Combinado",
}  # fmt: skip
MATCHDAYS = 2 * (len(TEAMS) - 1)
GOAL = 0.95
BUDGET = 4.0


# ------------------------------------------------------------------ data


def seed_history() -> pd.DataFrame:
    """The first two and a half years come from the benchmark series."""
    parts = []
    for name in STADIUMS:
        _, y = series.load()[name]
        parts.append(pd.DataFrame({"ds": y.index, "series": name, "y": y.to_numpy()}))
    df = pd.concat(parts)
    return df[df["ds"] >= "2024-01-01"]


def fetch_recent(start: date, end: date) -> pd.DataFrame:
    """Daily values between two dates from the live feeds. A source that is down is simply missing today."""
    rows = []

    def add(name, y):
        rows.append(pd.DataFrame({"ds": y.index, "series": name, "y": y.to_numpy(float)}))

    def electricity():
        add("electricity_demand", ree.demand(start, end).set_index("ds")["y"])
        g = ree.generation(start, end).pivot_table(index="ds", columns="title", values="y")
        names = {"Eólica": "wind_power", "Solar fotovoltaica": "solar_power", "Hidráulica": "hydro_power",
                 "Ciclo combinado": "gas_power"}  # fmt: skip
        for title, name in names.items():
            add(name, g[title].dropna())

    def price():
        spot = ree.prices(start, end).query("title == 'spot'").set_index("ds")["y"].resample("D")
        add("spot_price", spot.mean()[spot.count() >= 23])

    def air():
        response = httpx.get(AIR, timeout=90)
        response.raise_for_status()
        d = pd.read_csv(io.StringIO(response.content.decode("utf-8-sig")), sep=";", dtype=str)
        d = d[number(d["MAGNITUD"]) == 8]
        hours = [f"{h:02d}" for h in range(1, 25)]
        values = np.column_stack([number(d[f"H{h}"]).where(d[f"V{h}"] == "V") for h in hours])
        when = pd.to_datetime(d["ANO"] + "-" + d["MES"].str.zfill(2) + "-" + d["DIA"].str.zfill(2))
        full = np.isfinite(values).sum(axis=1) >= 18
        daily = pd.Series(np.nanmean(values[full], axis=1), when[full]).groupby(level=0)
        add("no2", daily.mean()[daily.count() >= 12])

    for source in (electricity, price, air):
        try:
            source()
        except (httpx.HTTPError, KeyError, ValueError) as error:
            print(f"warning: {source.__name__} unavailable: {error!r}")
    df = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["ds", "series", "y"])
    return df[(df["ds"] >= pd.Timestamp(start)) & (df["ds"] <= pd.Timestamp(end))]


def update_history(today: date) -> pd.DataFrame:
    """Refresh the last days (sources revise their figures) and keep everything older as it was."""
    HOME.mkdir(parents=True, exist_ok=True)
    old = pd.read_csv(HISTORY, parse_dates=["ds"]) if HISTORY.exists() else seed_history()
    start = max(old["ds"].max().date() - timedelta(days=7), today - timedelta(days=60))
    if (gap := old.groupby("series")["ds"].max().min().date()) < start:
        start = max(gap, today - timedelta(days=60))
    new = fetch_recent(start, today - timedelta(days=1))
    df = pd.concat([old, new]).drop_duplicates(["ds", "series"], keep="last").sort_values(["series", "ds"])
    df["y"] = df["y"].astype(float).round(3)
    df.to_csv(HISTORY, index=False, date_format="%Y-%m-%d")
    return df


# ------------------------------------------------------------------ forecasts


def predict(history: pd.DataFrame, target: date, known_until: date, workers: int = 1) -> pd.DataFrame:
    """Every team in every stadium for one target day, using only values up to ``known_until``."""
    from .forecast import FORECASTERS

    rows = []
    for name in STADIUMS:
        y = history[history["series"] == name].set_index("ds")["y"].asfreq("D").interpolate()
        y = y[: pd.Timestamp(known_until)].dropna().iloc[-1095:]
        steps = (pd.Timestamp(target) - y.index[-1]).days
        if steps > 5:
            print(f"warning: {name} has no data since {y.index[-1]:%Y-%m-%d}, stadium closed")
            continue
        for team in TEAMS:
            if team == "combo":
                continue
            try:
                f = FORECASTERS[team].run(y, "D", max(2, steps), BUDGET, 0)
                rows.append((target, name, team, *(float(v[steps - 1]) for v in (f.median, f.low, f.high))))
            except Exception as error:  # a team that does not show up concedes that stadium
                print(f"warning: {team} failed on {name}: {error!r}")
    df = pd.DataFrame(rows, columns=["target", "series", "team", "value", "low", "high"])
    combo = df.groupby(["target", "series"], as_index=False)[["value", "low", "high"]].median().assign(team="combo")
    return pd.concat([df, combo], ignore_index=True).round(3)


def play(today: date | None = None) -> pd.DataFrame:
    """The daily job: refresh data, issue tomorrow's forecasts once, rebuild the site data."""
    now = datetime.now(ZoneInfo("Europe/Madrid"))
    today = today or now.date()
    history = update_history(today)
    target = today + timedelta(days=1)
    old = pd.read_csv(FORECASTS, parse_dates=["target"]) if FORECASTS.exists() else pd.DataFrame()
    if old.empty or not ((old["target"] == pd.Timestamp(target)) & (old["phase"] == "live")).any():
        new = predict(history, target, today - timedelta(days=1))
        new.insert(0, "issued_at", datetime.now(UTC).strftime("%Y-%m-%dT%H:%MZ"))
        new["phase"] = "live"
        new["target"] = pd.to_datetime(new["target"])
        old = pd.concat([old, new], ignore_index=True)
        old.to_csv(FORECASTS, index=False, date_format="%Y-%m-%d")
    build_site(history, old)
    return old


def _one_past_day(args):
    history, target = args
    import torch

    torch.set_num_threads(1)
    return predict(history, target, target - timedelta(days=2))


def preseason(last: date, workers: int = 4) -> pd.DataFrame:
    """Replays the 22 days before the league started. Same rules, but played after the fact: a back-test."""
    from concurrent.futures import ProcessPoolExecutor

    history = pd.read_csv(HISTORY, parse_dates=["ds"])
    days = [last - timedelta(days=i) for i in reversed(range(MATCHDAYS))]
    with ProcessPoolExecutor(workers) as pool:
        df = pd.concat(pool.map(_one_past_day, [(history, d) for d in days]), ignore_index=True)
    df.insert(0, "issued_at", "back-test")
    df["phase"] = "preseason"
    df["target"] = pd.to_datetime(df["target"])
    df.to_csv(FORECASTS, index=False, date_format="%Y-%m-%d")
    return df


# ------------------------------------------------------------------ football


def fixtures(teams: list[str]) -> list[list[tuple[str, str]]]:
    """Double round robin with the circle method; home and away swap in the second half."""
    ring, first = list(teams), []
    for day in range(len(ring) - 1):
        pairs = [(ring[i], ring[-1 - i]) for i in range(len(ring) // 2)]
        first.append([(b, a) if day % 2 else (a, b) for a, b in pairs])
        ring = [ring[0], ring[-1], *ring[1:-1]]
    return first + [[(b, a) for a, b in day] for day in first]


def goals(errors: pd.DataFrame, home: str, away: str) -> tuple[list[str], list[str]]:
    """Stadiums won by each side. ``errors`` has stadiums as rows and teams as columns."""
    h = errors[home].fillna(np.inf) if home in errors else pd.Series(np.inf, errors.index)
    a = errors[away].fillna(np.inf) if away in errors else pd.Series(np.inf, errors.index)
    return list(errors.index[h < GOAL * a]), list(errors.index[a < GOAL * h])


def standings(matches: list[dict], errors: dict[str, float]) -> list[dict]:
    table = {t: dict(team=t, played=0, won=0, drawn=0, lost=0, gf=0, ga=0, points=0, form=[]) for t in TEAMS}
    for m in matches:
        hg, ag = len(m["home_goals"]), len(m["away_goals"])
        for team, mine, theirs in ((m["home"], hg, ag), (m["away"], ag, hg)):
            row = table[team]
            result = "won" if mine > theirs else "lost" if mine < theirs else "drawn"
            row["played"] += 1
            row[result] += 1
            row["gf"] += mine
            row["ga"] += theirs
            row["points"] += {"won": 3, "drawn": 1, "lost": 0}[result]
            row["form"].append(result[0])
    for t, row in table.items():
        row["form"], row["error"] = row["form"][-5:], round(errors[t], 3) if t in errors else None
    return sorted(table.values(), key=lambda r: (-r["points"], r["ga"] - r["gf"], -r["gf"], r["team"]))


def seasons(history: pd.DataFrame, forecasts: pd.DataFrame) -> list[dict]:
    actual = history.pivot_table(index="ds", columns="series", values="y")
    week = (actual - actual.shift(7)).abs().rolling(365, min_periods=90).mean().shift(2)
    calendar, out = fixtures(list(TEAMS)), []
    for phase in ("preseason", "live"):
        rows = forecasts[forecasts["phase"] == phase]
        if rows.empty:
            continue
        start = rows["target"].min()
        for number_, block in rows.groupby((rows["target"] - start).dt.days // MATCHDAYS):
            days, played, scaled = [], [], []
            for target, day in block.groupby("target"):
                index = (target - start).days % MATCHDAYS
                truth = actual.loc[target].dropna() if target in actual.index else pd.Series(dtype=float)
                wide = day.pivot_table(index="series", columns="team", values="value")
                errors = wide.sub(truth, axis=0).abs().dropna(how="all")
                complete = len(errors) >= 5
                matches = []
                for home, away in calendar[index]:
                    hg, ag = goals(errors, home, away) if complete else (None, None)
                    matches.append(dict(home=home, away=away, home_goals=hg, away_goals=ag))
                if complete:
                    played += matches
                    scaled.append(errors.div(week.loc[target], axis=0).dropna(how="all"))
                days.append(
                    dict(day=index + 1, date=f"{target:%Y-%m-%d}", played=complete, matches=matches,
                         issued=str(day["issued_at"].iloc[0]))
                )  # fmt: skip
            means = pd.concat(scaled).mean().to_dict() if scaled else {}
            out.append(dict(phase=phase, number=int(number_) + 1, days=days, table=standings(played, means)))
    return out


def build_site(history: pd.DataFrame, forecasts: pd.DataFrame) -> dict:
    """Everything the web page needs in one small JSON file."""
    recent = forecasts[forecasts["target"] >= forecasts["target"].max() - pd.Timedelta(days=21)]
    actual = history[history["ds"] >= recent["target"].min() - pd.Timedelta(days=7)]
    stadiums = {}
    for name, label in STADIUMS.items():
        y, f = actual[actual["series"] == name], recent[recent["series"] == name]
        stadiums[name] = {
            "label": label,
            "actual": [[f"{d:%Y-%m-%d}", v] for d, v in zip(y["ds"], y["y"], strict=True)],
            "forecasts": {
                t: [[f"{d:%Y-%m-%d}", v] for d, v in zip(g["target"], g["value"], strict=True)]
                for t, g in f.sort_values("target").groupby("team")
            },
        }
    out = {
        "updated": datetime.now(UTC).strftime("%Y-%m-%dT%H:%MZ"),
        "teams": TEAMS,
        "matchdays": MATCHDAYS,
        "seasons": seasons(history, forecasts),
        "stadiums": stadiums,
    }
    SITE.parent.mkdir(parents=True, exist_ok=True)
    SITE.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":"), allow_nan=False, default=str))
    return out
