import numpy as np
import pandas as pd
import pytest

from chuleta import stats


def fake_runs(gap, tasks=20):
    rng = np.random.default_rng(0)
    rows = []
    for t in range(tasks):
        level = rng.uniform(0.7, 0.9)
        for seed in range(2):
            for model, score in [("dummy", 0.5), ("xgboost", level + gap), ("mlp", level)]:
                for variant in ["default"] if model == "dummy" else ["default", "tuned"]:
                    rows.append(dict(job=f"{t}#{seed}", task=f"t{t}", seed=seed, model=model, variant=variant,
                                     score=score + rng.normal(0, 0.002)))  # fmt: skip
    return pd.DataFrame(rows)


RULE = {"id": "x", "test": {"experiment": "tabular", "a": ["xgboost", "tuned"], "b": ["mlp", "tuned"]}}


@pytest.mark.parametrize("gap, expected", [(0.05, "confirmed"), (-0.05, "busted"), (0.0, "tie")])
def test_known_gaps_get_the_right_verdict(gap, expected):
    assert stats.judge(RULE, fake_runs(gap), margin=0.02)["verdict"] == expected


def test_wide_interval_is_unproven():
    assert stats.verdict(0.03, -0.05, 0.11, 0.02) == "unproven"


def test_significant_but_tiny_is_not_confirmed():
    assert stats.verdict(0.01, 0.005, 0.015, 0.02) == "tie"


def test_skill_scale_and_unpredictable_datasets():
    runs = pd.DataFrame(
        [
            ("a", "dummy", 0.5),
            ("a", "m", 0.9),
            ("a", "n", 0.7),
            ("b", "dummy", 0.5),
            ("b", "m", 0.505),
            ("b", "n", 0.5),
        ],
        columns=["task", "model", "score"],
    ).assign(variant="default")
    table = stats.skill(runs, ["task"])
    assert list(table.index) == ["a"]
    assert table.loc["a", ("m", "default")] == 1
    assert table.loc["a", ("n", "default")] == pytest.approx(0.5)


def test_best_rival_never_sees_the_dataset_it_is_judged_on():
    table = pd.DataFrame({("a", "tuned"): [0, 0, 0.9], ("b", "tuned"): [0.4, 0.4, 0.1], ("me", "tuned"): [0.0] * 3})
    assert stats.best_rival(table, ("me", "tuned"), "tuned").tolist() == [0.0, 0.0, 0.1]


def test_critical_difference_matches_demsar_table():
    table = pd.DataFrame(np.random.default_rng(1).random((30, 5)))
    assert stats.friedman(table)["critical_difference"] == pytest.approx(2.728 * np.sqrt(30 / 180), rel=1e-3)


def test_every_rule_names_things_that_exist():
    from chuleta.forecast import FORECASTERS
    from chuleta.synth import FACTORS
    from chuleta.tabular import MODELS

    rules = stats.load_rules()
    known = set(FORECASTERS) | set(MODELS) | {"best_rival", "sklearn_map"}
    assert len(rules["rules"]) == 10
    for rule in rules["rules"] + rules["bonus"]:
        test = rule["test"]
        assert {test.get("a", [test.get("gain_a")])[0], test.get("b", [test.get("gain_b")])[0]} <= known
        assert "factor" not in test or test["factor"] in FACTORS
