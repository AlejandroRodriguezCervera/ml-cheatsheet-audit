"""A model for the league: the average of the last five same weekdays, with their spread as interval.

Copy this file, change ``forecast`` and try it with ``chuleta tryout my_model.py``.
"""

import pandas as pd


def forecast(history: pd.DataFrame, day: pd.Timestamp) -> pd.DataFrame:
    """``history`` has one row per day and one column per quantity, such as ``temperature``, ``lot:5`` (a car park at
    noon) or ``district:centro`` (reports by neighbours). It ends two days before ``day``, or a bit earlier in some.

    Return one row per column of ``history`` with ``value``, ``low`` and ``high``: your forecast and its 80 % interval.
    The league turns the interval into the probabilities of the yes/no questions.
    """
    same = history[history.index.dayofweek == day.dayofweek].tail(5)
    value, spread = same.mean(), 1.28 * same.std().clip(lower=0.1)
    return pd.DataFrame({"value": value, "low": value - spread, "high": value + spread})
