import numpy as np
import pandas as pd
import pytest

from chuleta import forecast, series, store, synth, tabular, tasks


@pytest.mark.parametrize("name", sorted(tasks.SPECS))
def test_task_is_ready_to_use(name):
    X, y, group = tasks.load(name)
    assert len(X) == len(y) >= 100
    assert not np.isnan(y.astype(float)).any()
    assert "target" not in X and "__group__" not in X
    assert group is None or len(group) == len(y)


def test_groups_never_cross_the_split():
    X, y, group = tasks.load("crash_hospital")
    a, b = tabular.split(X, y, group, "clf", 0, 3000, 1000)
    assert not set(group[a]) & set(group[b])


@pytest.mark.parametrize("name", ["linear", "knn", "svm", "tree", "forest", "xgboost", "lightgbm", "catboost", "mlp"])
@pytest.mark.parametrize("task", ["rose_prize", "neighbourhood_income"])
def test_models_handle_real_data(name, task):
    kind = tasks.SPECS[task].kind
    X, y, group = tasks.load(task)
    a, b = tabular.split(X, y, group, kind, 0, 300, 100)
    model = tabular.MODELS[name].make(kind, {}, 0).fit(X.iloc[a], y[a])
    k = 2 if kind == "clf" else 0
    assert tabular.evaluate(y[b], tabular.scores(model, X.iloc[b], k), k)["score"] > (0.6 if k else 0.3)


def test_tuning_keeps_the_defaults_when_nothing_is_better():
    X, y, group = tasks.load("rose_prize")
    _, history = tabular.tune("tree", "clf", X, y, group, 2, 0, budget=1.0)
    values = [v for _, v in history]
    assert values == sorted(values)


def test_series_are_regular_and_origins_leave_room():
    for freq, y in series.load().values():
        assert y.notna().all()
        assert y.index.equals(pd.date_range(y.index[0], y.index[-1], freq=freq))
        for o in series.origins(y, freq):
            assert y.index[o] >= pd.Timestamp("2025-02-01")
            assert o + series.SETTINGS[freq]["horizon"] <= len(y)


@pytest.mark.parametrize("name", ["naive", "arima", "ets", "theta", "ridge", "forest", "xgboost"])
def test_forecasters_beat_nonsense_on_a_clean_season(name):
    index = pd.date_range("2024-01-01", periods=200, freq="D")
    y = pd.Series(100 + 10 * np.sin(np.arange(214) * 2 * np.pi / 7), pd.date_range(index[0], periods=214, freq="D"))
    out = forecast.FORECASTERS[name].run(y[:200], "D", 14, 1.0, 0)
    assert np.abs(out.median - y[200:].to_numpy()).mean() < 3


def test_synthetic_world_has_the_promised_noise():
    world = synth.World(rows=20_000, signal=0.5, useless=0)
    _, y, _, _ = synth.sample(world, 0)
    assert np.var(y) == pytest.approx(2, rel=0.15)


def test_store_resumes(tmp_path):
    con = store.connect(tmp_path / "x.duckdb")
    store.save(con, "e", [dict(job="a", model="m", variant="", info={"p": [1]}, metrics={"score": 1.0})])
    assert store.done(con, "e") == {("a", "m")}
    assert store.table(con, "e")["score"].tolist() == [1.0]


def test_every_dataset_has_a_spanish_name():
    import yaml

    from chuleta import expansion
    from chuleta.report import LABELS

    labels = yaml.safe_load(LABELS.read_text())
    assert set(labels["tasks"]) == set(tasks.SPECS)
    assert set(labels["series"]) == set(series.load()) | set(series.load(expansion.SERIES))
    assert set(tabular.MODELS) <= set(labels["models"])
    assert set(forecast.FORECASTERS) == set(labels["forecasters"])
    assert set(labels["factors"]) == set(synth.FACTORS)
