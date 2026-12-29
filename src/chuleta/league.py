"""The live league: every day each model answers eight questions about tomorrow's Madrid, and they play over it.

* A stadium is one question. Three ask for a number, two for a whole table (every car park, every district) and three
  for the probability of a yes.
* Every matchday each team meets one rival, and over a season it meets each of them twice. In each stadium the team with
  the clearly smaller error scores a goal (at least 5 % smaller; closer than that nobody scores). More goals wins: 3
  points, a draw is 1.
* With 13 teams a season lasts 26 days, and every day one team rests.

Answers are issued on day D for D+1 with data up to D-1. Each day gets its own file in ``data/league/days``, written
once, so the commit history shows that it existed before the outcome did. Files whose phase is ``simulated`` were
computed afterwards, with the same rule about what was known, and the site says so.
"""

from __future__ import annotations

import io
import json
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

import httpx
import numpy as np
import pandas as pd

from . import series
from .sources import ROOT, number
from .tasks import clean

HOME = ROOT / "data" / "league"
HISTORY, DAYS = HOME / "history.csv", HOME / "days"
SITE = ROOT / "docs" / "data" / "league.json"
CATALOGUE = "https://datos.madrid.es/api/3/action/package_show?id="
WEATHER = "https://ciudadesabiertas.madrid.es/dynamicAPI/API/query/meteo_tiemporeal_ult.csv?pageSize=20000"

LOTS = {
    5: "Recuerdo", 7: "Avenida de Portugal", 9: "Recoletos", 12: "Almagro", 22: "Orense", 25: "Marqués de Salamanca",
    27: "Fuencarral", 52: "Olavide", 53: "Plaza de España", 55: "Plaza Mayor", 57: "San Epifanio",
    67: "Villa de París", 71: "Pedro Zerolo", 74: "Fuente de la Mora", 76: "Pitis", 79: "Aviación Española",
    80: "Metropolitano", 81: "Artilleros",
}  # fmt: skip
# Car parks over 90 % full on 10 to 90 % of the days between June and November 2026.
TIGHT_LOTS = [5, 7, 9, 12, 55, 67, 71, 79, 80]
DISTRICTS = {
    "arganzuela": "Arganzuela", "barajas": "Barajas", "carabanchel": "Carabanchel", "centro": "Centro",
    "chamartin": "Chamartín", "chamberi": "Chamberí", "ciudad lineal": "Ciudad Lineal",
    "fuencarral-el pardo": "Fuencarral", "hortaleza": "Hortaleza", "latina": "Latina", "moncloa-aravaca": "Moncloa",
    "moratalaz": "Moratalaz", "puente de vallecas": "Puente Vallecas", "retiro": "Retiro", "salamanca": "Salamanca",
    "san blas-canillejas": "San Blas", "tetuan": "Tetuán", "usera": "Usera", "vicalvaro": "Vicálvaro",
    "villa de vallecas": "Villa Vallecas", "villaverde": "Villaverde",
}  # fmt: skip
PLACES = (
    {f"lot:{k}": v for k, v in LOTS.items()}
    | {f"district:{k}": v for k, v in DISTRICTS.items()}
    | {"parked_night": "Madrid", "temperature": "Madrid", "wind_speed": "Madrid", "rain": "Madrid"}
)
_LOTS, _DISTRICTS = [f"lot:{k}" for k in LOTS], [f"district:{k}" for k in DISTRICTS]


@dataclass(frozen=True)
class Stadium:
    label: str
    kind: str  # number, table or yesno
    places: list[str]
    unit: str


STADIUMS = {
    "parked_night": Stadium("Parkings de noche", "number", ["parked_night"], "% de plazas ocupadas"),
    "temperature": Stadium("Temperatura", "number", ["temperature"], "°C"),
    "wind_speed": Stadium("Viento", "number", ["wind_speed"], "m/s"),
    "lots": Stadium("Cada parking", "table", _LOTS, "% de plazas ocupadas a mediodía"),
    "districts": Stadium("Avisos por distrito", "table", _DISTRICTS, "avisos de vecinos"),
    "full": Stadium(
        "¿Parking lleno?", "yesno", [f"lot:{k}" for k in TIGHT_LOTS], "% de probabilidad de pasar del 90 %"
    ),
    "more": Stadium("¿Más avisos?", "yesno", _DISTRICTS, "% de probabilidad de superar los de hace 7 días"),
    "rain": Stadium("¿Lloverá?", "yesno", ["rain"], "% de probabilidad de 1 litro o más"),
}
FULL, WET = 90.0, 1.0
TEAMS = {
    "naive": "Semana pasada", "arima": "AutoARIMA", "ets": "ETS", "theta": "Theta", "prophet": "Prophet",
    "ridge": "Lineal", "forest": "Random Forest", "xgboost": "XGBoost", "lstm": "LSTM", "tabicl": "TabICL",
    "chronos": "Chronos-3", "timesfm": "TimesFM 2.5", "combo": "Combinado",
}  # fmt: skip
MATCHDAYS = 26
SEASON_START = date(2026, 12, 24)
GOAL = 0.95
OPEN = 5  # stadiums whose outcome must be known to play a matchday
LIMITS = (0.02, 0.98)  # nobody may be completely sure


# ------------------------------------------------------------------ data


def _get(url: str) -> httpx.Response:
    response = httpx.get(url, timeout=300, follow_redirects=True)
    response.raise_for_status()
    return response


def _csv(url: str, **options) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(_get(url).content), dtype=str, encoding="utf-8-sig", **options)


def _resources(dataset: str) -> list[dict]:
    return [r for r in _get(CATALOGUE + dataset).json()["result"]["resources"] if r["format"] == "CSV"]


def lots(d: pd.DataFrame) -> pd.DataFrame:
    """Share of taken spaces (%) at noon in each car park."""
    d = d[["dateServ", "hour", "idParking", "freeParking", "parkingSpaces"]].copy()
    for c in d.columns[1:]:
        d[c] = number(d[c])
    ok = (d["freeParking"] >= 0) & (d["freeParking"] <= d["parkingSpaces"]) & (d["parkingSpaces"] > 0)
    d = d[ok & (d["hour"] == 12) & d["idParking"].isin(list(LOTS))]
    d["y"] = 100 * (1 - d["freeParking"] / d["parkingSpaces"])
    wide = d.pivot_table(index=pd.to_datetime(d["dateServ"]), columns=d["idParking"].astype(int), values="y")
    return wide.add_prefix("lot:")


def night(d: pd.DataFrame) -> pd.Series:
    y = series.parked(d)
    return y[y.index.hour == 3].rename(lambda t: t.normalize())


def districts(d: pd.DataFrame) -> pd.DataFrame:
    """Reports by neighbours per day in each district."""
    when = pd.to_datetime(d["FECHA_DE_RECEPCION"], format="%d/%m/%Y", errors="coerce")
    name = clean(d["DISTRITO"]).str.normalize("NFD").str.replace(r"[\u0300-\u036f]", "", regex=True)
    name = name.str.replace(" - ", "-").replace("san blas", "san blas-canillejas")
    return pd.crosstab(when, name).reindex(columns=list(DISTRICTS), fill_value=0).add_prefix("district:")


def _parking(start: date, end: date) -> pd.DataFrame:
    months = {f"{d:%Y%m}" for d in pd.date_range(start, end)}
    urls = [r["url"] for r in _resources("900032-0-emt-aparcamientos-plazas") if r["url"][-10:-4] in months]
    d = pd.concat([_csv(u) for u in urls], ignore_index=True)
    return lots(d).join(night(d).rename("parked_night"), how="outer")


def _complaints(start: date, end: date) -> pd.DataFrame:
    wanted = {f"recibidos (SIC). {year}" for year in (start.year, end.year)}
    urls = [r["url"] for r in _resources("212411-0-madrid-avisa") if any(w in r["description"] for w in wanted)]
    columns = ["FECHA_DE_RECEPCION", "DISTRITO"]
    return districts(
        pd.concat([_csv(u, sep=";", usecols=columns, on_bad_lines="skip") for u in urls], ignore_index=True)
    )


def _weather(start: date, end: date) -> pd.DataFrame:
    d = _csv(WEATHER, sep=";")
    hours = [f"{h:02d}" for h in range(1, 25)]
    values = np.column_stack([number(d[f"H{h}"]).where(d[f"V{h}"] == "V") for h in hours])
    d["ds"] = pd.to_datetime(d["ANO"] + "-" + d["MES"].str.zfill(2) + "-" + d["DIA"].str.zfill(2))
    seen = np.isfinite(values).sum(axis=1)
    d["total"], d["mean"] = np.nansum(values, axis=1), np.nansum(values, axis=1) / np.maximum(1, seen)
    out = {}
    for code, name, how in ((83, "temperature", "mean"), (81, "wind_speed", "mean"), (89, "rain", "total")):
        stations = d[(seen >= 18) & (number(d["MAGNITUD"]) == code)].groupby("ds")[how]
        out[name] = stations.mean()[stations.count() >= 5]
    return pd.DataFrame(out)


def fetch_recent(start: date, end: date) -> pd.DataFrame:
    """Daily values between two dates from the live feeds. A source that is down is simply missing today."""
    parts = []
    for source in (_parking, _complaints, _weather):
        try:
            parts.append(source(start, end))
        except (httpx.HTTPError, KeyError, ValueError) as error:
            print(f"warning: {source.__name__} unavailable: {error!r}")
    df = pd.concat(parts, axis=1) if parts else pd.DataFrame(index=pd.DatetimeIndex([]))
    return df.sort_index().loc[pd.Timestamp(start) : pd.Timestamp(end)]


def read_history() -> pd.DataFrame:
    return pd.read_csv(HISTORY, parse_dates=["ds"], index_col="ds")


def update_history(today: date) -> pd.DataFrame:
    """Refresh the last days (sources revise their figures) and keep everything older as it was."""
    old = read_history()
    oldest = min(old[c].last_valid_index() for c in old).date()
    start = max(min(today - timedelta(days=8), oldest), today - timedelta(days=60))
    new = fetch_recent(start, today - timedelta(days=1)).reindex(columns=old.columns)
    df = new.combine_first(old)[old.columns].sort_index().round(3)
    df.to_csv(HISTORY, date_format="%Y-%m-%d", index_label="ds")
    return df


# ------------------------------------------------------------------ answers


def _threshold(stadium: str, history: pd.DataFrame, target: pd.Timestamp) -> pd.Series:
    """A yes means going over this value."""
    places = STADIUMS[stadium].places
    if stadium == "more":
        return history[places].shift(7, freq="D").reindex([target]).iloc[0]
    return pd.Series(FULL if stadium == "full" else WET, places)


def outcomes(history: pd.DataFrame, target: pd.Timestamp) -> dict[str, pd.Series]:
    """What happened, stadium by stadium. Places without data are missing."""
    out = {}
    day = history.reindex([target]).iloc[0]
    for name, s in STADIUMS.items():
        y = day[s.places].astype(float)
        if s.kind == "yesno":
            limit = _threshold(name, history, target)
            yes = (y > limit) if name == "more" else (y >= limit)
            y = yes.astype(float).where(y.notna() & limit.notna())
        out[name] = y
    return out


def _table_team(team: str, stadium: str, known: pd.DataFrame, target: pd.Timestamp) -> pd.Series:
    from . import league_models as M

    s = STADIUMS[stadium]
    panel = known[s.places]
    last = panel.dropna(how="all").index[-1]
    gap = (target - last).days
    panel = panel.loc[panel.first_valid_index() :]
    city = pd.DataFrame(
        {"lots": known[_LOTS].mean(axis=1), "reports": known[_DISTRICTS].sum(axis=1, min_count=1),
         **{c: known[c].ffill(limit=5) for c in ("temperature", "rain")}}
    )  # fmt: skip
    days = pd.date_range(panel.index[0] + pd.Timedelta(days=28 + gap), last)[-730:]
    X = M.features(panel, city, days.append(pd.DatetimeIndex([target])), gap)
    y = panel.stack(future_stack=True).reindex(X.index)
    if s.kind == "yesno":
        before = panel.shift(7).stack(future_stack=True).reindex(X.index)
        limit = before if stadium == "more" else (FULL if stadium == "full" else WET)
        yes = (y > limit) if stadium == "more" else (y >= limit)
        y = yes.astype(float).where(y.notna() & (before.notna() if stadium == "more" else True))
    asked = X.loc[[target]]
    past = X.index.get_level_values(0) < target
    use = past & y.notna().to_numpy()
    kind = "clf" if s.kind == "yesno" else "reg"
    y = y[use].astype(int) if kind == "clf" else y[use]
    return M.table_answers(team, kind, X[use], y, asked).droplevel(0)


def _open_series(known: pd.DataFrame, target: pd.Timestamp) -> dict[str, pd.Series]:
    """Up to three years of each quantity, without gaps. Those with no recent figures are left out."""
    out = {}
    for c in PLACES:
        y = known[c].dropna()
        if len(y) and (target - y.index[-1]).days <= 5:
            out[c] = y.asfreq("D").interpolate().iloc[-1095:]
    return out


def _from_intervals(f: pd.DataFrame, stadiums: list[str], known: pd.DataFrame, target: pd.Timestamp) -> dict:
    """Turns a forecast of every quantity (value, low, high) into the answer to each question."""
    from .league_models import probability

    out = {}
    for k in stadiums:
        here = f.loc[[p for p in STADIUMS[k].places if p in f.index]]
        if STADIUMS[k].kind != "yesno":
            out[k] = here["value"]
        elif k == "rain":  # rainfall is far from a bell curve; its logarithm is closer
            out[k] = probability(np.log1p(here.clip(lower=0)), np.log1p(_threshold(k, known, target)))
        else:
            out[k] = probability(here, _threshold(k, known, target))
    return out


def tryout(forecast, days: int = 7) -> tuple[pd.DataFrame, dict[str, int]]:
    """How a new model would have done against the thirteen teams on the last days with a known outcome.

    ``forecast(history, day)`` gets a table with one column per quantity and ends two days before ``day``. It returns
    a table with the same names as rows and the columns value, low and high (an 80 % interval).
    """
    history, misses, record = read_history(), [], dict(won=0, drawn=0, lost=0)
    for target, day in reversed(read_days().items()):
        truth = outcomes(history, target)
        theirs = errors_of(day, truth)
        if len(theirs) < OPEN:
            continue
        known = history.loc[: target - pd.Timedelta(days=2)]
        f = forecast(pd.DataFrame(_open_series(known, target)), target)
        mine = {}
        for k, said in _from_intervals(f, list(theirs.index), known, target).items():
            block = pd.DataFrame({"stadium": k, "place": said.index} | {t: said.to_numpy() for t in TEAMS})
            if STADIUMS[k].kind == "yesno":
                block[list(TEAMS)] = block[list(TEAMS)].clip(*LIMITS)
            if len(e := errors_of(block, truth)):
                mine[k] = e.loc[k].iloc[0]
        both = theirs.assign(yours=pd.Series(mine).reindex(theirs.index))
        for rival in TEAMS:
            h, a = map(len, goals(both, "yours", rival))
            record["won" if h > a else "lost" if h < a else "drawn"] += 1
        misses.append(both)
        if len(misses) == days:
            break
    return pd.concat(misses).groupby(level=0, sort=False).mean(), record


def predict(history: pd.DataFrame, target: date, known_until: date) -> pd.DataFrame:
    """Every team in every stadium for one target day, using only values up to ``known_until``."""
    from . import league_models as M

    target = pd.Timestamp(target)
    known = history.loc[: pd.Timestamp(known_until)]
    series_ = _open_series(known, target)
    stadiums = [k for k, s in STADIUMS.items() if any(p in series_ for p in s.places)]
    if shut := [k for k in STADIUMS if k not in stadiums]:
        print(f"warning: stadiums closed for lack of data: {', '.join(shut)}")
    answers = {}
    for team in M.SERIES_TEAMS:
        try:
            f = M.forecasts(team, series_, target)
        except Exception as error:  # a team that does not show up concedes
            print(f"warning: {team} failed: {error!r}")
            continue
        answers |= {(k, team): said for k, said in _from_intervals(f, stadiums, known, target).items()}
    for team in M.TABLE_TEAMS:
        for k in stadiums:
            try:
                answers[k, team] = _table_team(team, k, known, target)
            except Exception as error:
                print(f"warning: {team} failed on {k}: {error!r}")
    rows = []
    for k in stadiums:
        wide = pd.DataFrame({t: answers[k, t] for t in TEAMS if (k, t) in answers})
        wide = wide.reindex([p for p in STADIUMS[k].places if p in series_])
        if STADIUMS[k].kind == "yesno":
            wide = wide.clip(*LIMITS)
        wide["combo"] = wide.median(axis=1)
        wide.insert(0, "place", wide.index)
        wide.insert(0, "stadium", k)
        rows.append(wide)
    return pd.concat(rows, ignore_index=True).reindex(columns=["stadium", "place", *TEAMS])


def save(answers: pd.DataFrame, target: date, issued: str, phase: str) -> None:
    DAYS.mkdir(parents=True, exist_ok=True)
    out = answers.round(3)
    out.insert(0, "phase", phase)
    out.insert(0, "issued_at", issued)
    out.to_csv(DAYS / f"{target:%Y-%m-%d}.csv", index=False)


def play(today: date | None = None) -> int:
    """The daily job: refresh data, issue tomorrow's answers once, rebuild the site data."""
    today = today or datetime.now(ZoneInfo("Europe/Madrid")).date()
    history = update_history(today)
    target = today + timedelta(days=1)
    if not (DAYS / f"{target:%Y-%m-%d}.csv").exists():
        answers = predict(history, target, today - timedelta(days=1))
        save(answers, target, datetime.now(UTC).strftime("%Y-%m-%dT%H:%MZ"), "live")
    return len(build_site(history)["seasons"])


def simulate(target: date) -> str:
    """Plays a past day as if it were still to come. The file is labelled, and never replaces a live one."""
    if not (DAYS / f"{target:%Y-%m-%d}.csv").exists():
        import torch

        torch.set_num_threads(1)
        save(predict(read_history(), target, target - timedelta(days=2)), target, "simulated", "simulated")
    return f"{target}"


# ------------------------------------------------------------------ football


def errors_of(day: pd.DataFrame, truth: dict[str, pd.Series]) -> pd.DataFrame:
    """Average miss per stadium and team. In yes/no stadiums it is the Brier score. Needs half of the places."""
    out = {}
    for name, block in day.groupby("stadium", sort=False):
        block = block.set_index("place")[list(TEAMS)]
        real = truth[name].reindex(block.index)
        if real.notna().mean() < 0.5:
            continue
        miss = block.sub(real, axis=0)[real.notna()]
        out[name] = (miss**2 if STADIUMS[name].kind == "yesno" else miss.abs()).mean(skipna=False)
    return pd.DataFrame(out, index=list(TEAMS)).T


def goals(errors: pd.DataFrame, home: str, away: str) -> tuple[list[str], list[str]]:
    """Stadiums won by each side. ``errors`` has stadiums as rows and teams as columns."""
    h, a = (errors[t].fillna(np.inf) for t in (home, away))
    return list(errors.index[h < GOAL * a]), list(errors.index[a < GOAL * h])


def fixtures(teams: list[str]) -> list[list[tuple[str, str]]]:
    """Double round robin with the circle method. With an odd number of teams, one rests every day."""
    ring, first = [*teams, *([None] if len(teams) % 2 else [])], []
    for day in range(len(ring) - 1):
        pairs = [(ring[i], ring[-1 - i]) for i in range(len(ring) // 2)]
        first.append([(b, a) if day % 2 else (a, b) for a, b in pairs if a and b])
        ring = [ring[0], ring[-1], *ring[1:-1]]
    return first + [[(b, a) for a, b in day] for day in first]


def standings(matches: list[dict]) -> list[dict]:
    table = {t: dict(team=t, played=0, won=0, drawn=0, lost=0, gf=0, ga=0, points=0) for t in TEAMS}
    for m in matches:
        hg, ag = len(m["home_goals"]), len(m["away_goals"])
        for team, mine, theirs in ((m["home"], hg, ag), (m["away"], ag, hg)):
            row, result = table[team], "won" if mine > theirs else "lost" if mine < theirs else "drawn"
            row["played"] += 1
            row[result] += 1
            row["gf"] += mine
            row["ga"] += theirs
            row["points"] += {"won": 3, "drawn": 1, "lost": 0}[result]
    return sorted(table.values(), key=lambda r: (-r["points"], r["ga"] - r["gf"], -r["gf"], r["team"]))


def read_days() -> dict[pd.Timestamp, pd.DataFrame]:
    return {pd.Timestamp(p.stem): pd.read_csv(p) for p in sorted(DAYS.glob("*.csv"))}


def seasons(history: pd.DataFrame, days: dict[pd.Timestamp, pd.DataFrame]) -> list[dict]:
    """Preseason (number 0) and then one season after another, all with the same calendar."""
    blocks: dict[int, list] = {}
    for target, day in days.items():
        block, i = divmod((target.date() - SEASON_START).days, MATCHDAYS)
        blocks.setdefault(block + 1, []).append((i, target, day))
    out, calendar = [], fixtures(list(TEAMS))
    for block, played in sorted(blocks.items()):
        rows = []
        for i, target, day in played:
            errors = errors_of(day, outcomes(history, target))
            matches = [dict(home=h, away=a) for h, a in calendar[i]]
            row = dict(day=i + 1, date=f"{target:%Y-%m-%d}", issued=str(day["issued_at"].iloc[0]))
            row |= dict(simulated=day["phase"].iloc[0] == "simulated", played=len(errors) >= OPEN, matches=matches)
            if row["played"]:
                for m in matches:
                    m["home_goals"], m["away_goals"] = goals(errors, m["home"], m["away"])
            rows.append(row)
        table = standings([m for row in rows if row["played"] for m in row["matches"]])
        out.append(dict(number=block, days=rows, table=table))
    return out


def build_site(history: pd.DataFrame) -> dict:
    """Everything the web page needs in one JSON file."""
    days = read_days()
    recent = {t: d.set_index(["stadium", "place"]) for t, d in days.items() if t > max(days) - pd.Timedelta(days=14)}
    truth = {t: outcomes(history, t) for t in recent}
    tidy = lambda v, dec: None if pd.isna(v) else round(float(v), dec)
    stadiums = {}
    for name, s in STADIUMS.items():
        scale, dec = (100, 0) if s.kind == "yesno" else (1, 1)
        places = {}
        for p in s.places:
            said = {t: d.loc[(name, p)] if (name, p) in d.index else None for t, d in recent.items()}
            places[p] = dict(
                label=PLACES[p],
                actual=[tidy(truth[t][name][p] * scale, dec) for t in recent],
                said=[[None if row is None else tidy(row[k] * scale, dec) for row in said.values()] for k in TEAMS],
            )
        stadiums[name] = dict(label=s.label, kind=s.kind, unit=s.unit, places=places)
    out = dict(
        updated=datetime.now(UTC).strftime("%Y-%m-%dT%H:%MZ"), teams=TEAMS, matchdays=MATCHDAYS, 
        seasons=seasons(history, days), dates=[f"{t:%Y-%m-%d}" for t in recent], stadiums=stadiums,
    )  # fmt: skip
    SITE.parent.mkdir(parents=True, exist_ok=True)
    SITE.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":"), allow_nan=False, default=str))
    return out
