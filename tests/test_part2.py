"""The second exam: rules that point to real models, fair splits and a judge that reads signs the right way round."""

import numpy as np
import pandas as pd
import pytest

from chuleta.part2 import judge as J
from chuleta.part2.common import keep_classes, split

RULES = J.load_rules()["rules"]


def test_ten_rules_with_a_source_and_a_paired_test():
    assert len(RULES) == 10 and len({r["id"] for r in RULES}) == 10
    for r in RULES:
        assert r["source"]["url"].startswith("https://") and {"a", "b", "experiment"} <= set(r["test"])


def test_rules_only_name_models_that_are_run():
    pytest.importorskip("torch")
    from chuleta.part2 import big, images, texts

    known = {"images": images, "texts": texts, "big": big}
    for r in RULES:
        test, module = r["test"], known.get(r["test"]["experiment"])
        for side in (test["a"], test["b"]):
            if module is None:
                assert side in big.SPEED_MODELS
            elif module is big:
                assert side[0] in big.MODELS and side[1] in big.SIZES
            else:
                assert side in module.MODELS and set(test["sizes"]) <= set(module.SIZES)


def test_split_is_disjoint_and_stratified():
    y = np.repeat([0, 1, 2], [600, 300, 100])
    a, b = split(y, 100, 0)
    assert len(a) == 100 and len(b) == 300 and not set(a) & set(b)
    assert np.bincount(y[a]).tolist() == [60, 30, 10]


def test_keep_classes_drops_the_rare_and_keeps_ten():
    y = np.array([f"c{i:02d}" for i in range(12) for _ in range(50 + i)] + ["rare"])
    rows, codes = keep_classes(y)
    assert codes.max() == 9 and "rare" not in y[rows] and "c00" not in y[rows]


def _runs(good: float, bad: float) -> pd.DataFrame:
    rows = []
    for t in range(12):
        for m, s in (("dummy", 0.5), ("x", good), ("y", bad)):
            rows.append(dict(job=f"t{t}#100#0", task=f"t{t}", rows=100, model=m, variant="default", score=s + t / 1000))
    return pd.DataFrame(rows)


def test_judge_reads_the_sign():
    rule = {"id": "r", "test": {"experiment": "images", "a": "x", "b": "y", "sizes": [100]}}
    assert J.judge(rule, _runs(0.9, 0.7), 0.02)["verdict"] == "confirmed"
    assert J.judge(rule, _runs(0.7, 0.9), 0.02)["verdict"] == "busted"


def test_a_crash_counts_as_the_baseline():
    runs = _runs(0.9, 0.7)
    lost = (runs["task"] == "t3") & (runs["model"] == "x")
    runs.loc[lost, ["task", "rows", "score"]] = np.nan
    runs.loc[lost, "variant"] = "failed"
    rule = {"experiment": "images", "a": "x", "b": "y", "sizes": [100]}
    assert J.differences(rule, runs)["t3"] == pytest.approx(-1)


def test_speed_is_positive_when_a_needs_less_time():
    runs = pd.DataFrame(
        [
            dict(task=t, model=m, variant="default", seconds=s)
            for t in "abc"
            for m, s in (("lightgbm", 10), ("xgboost", 20))
        ]
    )
    diff = J.differences({"experiment": "speed", "a": "lightgbm", "b": "xgboost"}, runs)
    assert np.allclose(diff, np.log(2))


def test_big_uses_the_best_of_every_size_as_one():
    runs = pd.DataFrame(
        [dict(task=t, kind="reg", model=m, rows=r, variant="default", score=s)
         for t in "abc" for m, r, s in (("sgd", 1_000_000, 0.4), ("xgboost", 10_000, 0.6), ("xgboost", 1_000_000, 0.8))]
    )  # fmt: skip
    test = {"experiment": "big", "a": ["sgd", 1_000_000], "b": ["xgboost", 10_000]}
    assert np.allclose(J.differences(test, runs), -0.25)


def test_big_rows_never_share_a_group(monkeypatch):
    pytest.importorskip("torch")
    from chuleta.part2 import big

    rng = np.random.default_rng(0)
    d = pd.DataFrame({"y": rng.normal(size=5000), "g": rng.integers(0, 200, 5000).astype(str), "x": np.arange(5000.0)})
    d["who"] = d["g"].astype(float)
    monkeypatch.setattr(big, "materialise", lambda task: d.copy())
    big.sample.cache_clear()
    train, y, new, yt = big.sample("fake", 0, 3000, 500)
    assert len(train) == len(y) == 3000 and len(new) == len(yt) == 500
    assert not set(train["who"]) & set(new["who"])
    big.sample.cache_clear()


def test_encoding_never_uses_the_test_targets():
    pytest.importorskip("torch")
    from chuleta.part2 import big

    rng = np.random.default_rng(0)
    train = pd.DataFrame(
        {"few": rng.choice(["a", "b"], 400), "many": rng.integers(0, 60, 400).astype(str), "n": rng.normal(size=400)}
    )
    new = pd.DataFrame({"few": ["a", "never seen"], "many": ["1", "never seen"], "n": [0.0, np.nan]})
    X, Z = big.encode(train, rng.normal(size=400), new, "reg", 0)
    assert X.shape[1] == Z.shape[1] == 4 and np.isfinite(Z).all() and Z[1, :2].sum() == 0


def test_every_dataset_has_its_source():
    pytest.importorskip("torch")
    from chuleta.part2 import big, images, texts
    from chuleta.part2.common import sources

    found = sources()
    for part, module in (("images", images), ("texts", texts), ("big", big)):
        assert set(found[part]) == set(module.TASKS)
        assert all({"what", "from", "licence", "files"} == set(v) for v in found[part].values())


def test_a_missing_category_is_one_more_category():
    pytest.importorskip("torch")
    from chuleta.part2 import big

    train = pd.DataFrame({"few": ["a", None, "b"] * 50, "many": [None, *map(str, range(49))] * 3})
    X, _ = big.encode(train, np.arange(150.0), train.head(2), "reg", 0)
    assert X.shape[1] == 4 and np.isfinite(X).all()
