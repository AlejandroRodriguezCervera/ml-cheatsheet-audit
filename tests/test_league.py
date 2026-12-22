from collections import Counter

import pandas as pd

from chuleta import league


def test_everybody_meets_everybody_home_and_away():
    days = league.fixtures(list(league.TEAMS))
    assert len(days) == league.MATCHDAYS == 22
    assert all(len({t for m in day for t in m}) == 12 for day in days)
    assert set(Counter(m for day in days for m in day).values()) == {1}


def test_a_goal_needs_a_clearly_smaller_error():
    errors = pd.DataFrame({"a": [1.0, 1.0, 3.0], "b": [2.0, 1.01, 1.0]}, index=["x", "y", "z"])
    assert league.goals(errors, "a", "b") == (["x"], ["z"])


def test_missing_team_concedes():
    errors = pd.DataFrame({"a": [1.0, 1.0]}, index=["x", "y"])
    assert league.goals(errors, "a", "b") == (["x", "y"], [])


def test_points():
    teams = list(league.TEAMS)[:2]
    match = dict(home=teams[0], away=teams[1], home_goals=["x", "y"], away_goals=["z"])
    draw = dict(home=teams[1], away=teams[0], home_goals=[], away_goals=[])
    table = {r["team"]: r for r in league.standings([match, draw], {})}
    assert (table[teams[0]]["points"], table[teams[1]]["points"]) == (4, 1)
    assert table[teams[0]]["gf"] == 2 and table[teams[1]]["form"] == ["l", "d"]


def test_forecasts_never_use_the_future(monkeypatch):
    seen = {}

    class Fake:
        def run(self, y, freq, h, budget, seed):
            seen["last"], seen["h"] = y.index[-1], h
            v = pd.Series(range(h)).to_numpy()
            return type("F", (), dict(median=v, low=v, high=v))

    monkeypatch.setattr("chuleta.forecast.FORECASTERS", {t: Fake() for t in league.TEAMS})
    index = pd.date_range("2026-01-01", "2026-03-31")
    history = pd.concat([pd.DataFrame({"ds": index, "series": s, "y": 1.0}) for s in league.STADIUMS])
    out = league.predict(history, pd.Timestamp("2026-03-10").date(), pd.Timestamp("2026-03-08").date())
    assert seen == {"last": pd.Timestamp("2026-03-08"), "h": 2}
    assert (out["value"] == 1).all()
