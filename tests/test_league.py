from datetime import date

import numpy as np
import pandas as pd
import pytest

from chuleta import league
from chuleta import league_models as models


@pytest.fixture
def history():
    days = pd.date_range("2025-10-01", "2026-12-20", name="ds")
    rng = np.random.default_rng(0)
    df = pd.DataFrame({c: 50 + 10 * (days.day_of_week < 5) + rng.normal(0, 5, len(days)) for c in league.PLACES}, days)
    return df


def test_a_goal_needs_a_clearly_smaller_error():
    errors = pd.DataFrame({"a": [1.0, 1.0, 3.0], "b": [2.0, 1.01, 1.0]}, index=["x", "y", "z"])
    assert league.goals(errors, "a", "b") == (["x"], ["z"])


def test_missing_team_concedes():
    errors = pd.DataFrame({"a": [1.0, 1.0], "b": [np.nan, np.nan]}, index=["x", "y"])
    assert league.goals(errors, "a", "b") == (["x", "y"], [])


def test_everybody_plays_everybody():
    errors = pd.DataFrame([[float(i + 1) for i in range(len(league.TEAMS))]] * 3, columns=list(league.TEAMS))
    table = league.standings([errors])
    n = len(league.TEAMS) - 1
    assert {r["played"] for r in table} == {n}
    assert [r["points"] for r in table] == [3 * k for k in range(n, -1, -1)]
    assert sum(r["gf"] for r in table) == sum(r["ga"] for r in table)


def test_outcomes(history):
    day = pd.Timestamp("2026-12-15")
    history.loc[day, "rain"], history.loc[day, "lot:5"], history.loc[day, "lot:7"] = 1.0, 90.0, np.nan
    history.loc[day, "district:centro"] = history.loc[day - pd.Timedelta(days=7), "district:centro"]
    real = league.outcomes(history, day)
    assert real["rain"]["rain"] == 1 and real["full"]["lot:5"] == 1 and np.isnan(real["full"]["lot:7"])
    assert real["more"]["district:centro"] == 0  # the same number is not more


def test_yes_or_no_uses_the_brier_score(history):
    day = pd.Timestamp("2026-12-15")
    history.loc[day, "rain"] = 5.0
    said = pd.DataFrame([{"stadium": "rain", "place": "rain", **dict.fromkeys(league.TEAMS, 0.8)}])
    assert league.errors_of(said, league.outcomes(history, day)).loc["rain"].round(6).eq(0.04).all()


def test_table_teams_never_see_the_future(history):
    target, last = pd.Timestamp("2026-12-15"), pd.Timestamp("2026-12-13")
    city = history[["temperature"]]
    days = pd.date_range("2026-06-01", target)
    asked = models.features(history[league._LOTS].copy(), city, days, 2).loc[target]
    changed = history.copy()
    changed.loc[changed.index > last] = -999.0
    again = models.features(changed[league._LOTS], changed[["temperature"]], days, 2).loc[target]
    pd.testing.assert_frame_equal(asked, again)


def test_series_teams_never_see_the_future(history, monkeypatch):
    seen = {}

    def forecasts(team, ys, target):
        seen[team] = {(y.index[-1], len(y) > 0) for y in ys.values()}
        return pd.DataFrame({"value": 50.0, "low": 40.0, "high": 60.0}, index=list(ys))

    monkeypatch.setattr(models, "forecasts", forecasts)
    monkeypatch.setattr(models, "table_answers", lambda team, kind, X, y, asked: pd.Series(0.5, asked.index))
    out = league.predict(history, date(2026, 12, 15), date(2026, 12, 13))
    assert all(v == {(pd.Timestamp("2026-12-13"), True)} for v in seen.values()) and len(seen) == 8
    assert out.groupby("stadium").size().to_dict() == {k: len(s.places) for k, s in league.STADIUMS.items()}
    assert out[list(league.TEAMS)].notna().all().all()


def test_probability_follows_the_interval():
    f = pd.DataFrame({"value": [90.0, 100.0], "low": [80.0, 90.0], "high": [100.0, 110.0]}, index=["a", "b"])
    p = models.probability(f, pd.Series(90.0, ["a", "b"]))
    assert p["a"] == pytest.approx(0.5) and p["b"] == pytest.approx(0.9, abs=1e-3)


def test_simulated_days_never_replace_live_ones(tmp_path, monkeypatch):
    monkeypatch.setattr(league, "DAYS", tmp_path)
    (tmp_path / "2026-12-31.csv").write_text("live")
    league.simulate(date(2026, 12, 31))
    assert (tmp_path / "2026-12-31.csv").read_text() == "live"
