import json

import numpy as np
import pandas as pd
import pytest

from chuleta import errors, expansion, tasks


def test_every_numeric_question_has_a_unit():
    assert expansion.TABLES
    assert set(errors.UNITS) == {n for n, s in tasks.SPECS.items() if s.kind == "reg"}


def test_logarithm_is_undone_before_measuring():
    found = errors.in_units("bus_riders", np.log1p([100.0, 50.0]), np.log1p([110.0, 50.0]))
    assert found["mae_units"] == pytest.approx(5)
    assert found["rmse_units"] == pytest.approx(np.sqrt(50))


def test_saved_parameters_come_back_with_their_types():
    saved = json.dumps({"p": "1", "weights": "distance", "alpha": "0.5", "hidden_layer_sizes": "(64,)"})
    assert errors.parameters(saved) == {"p": 1, "weights": "distance", "alpha": 0.5, "hidden_layer_sizes": (64,)}
    assert errors.parameters("NaN") == {}


def test_rescoring_uses_the_error_of_the_baseline_and_leaves_auc_alone():
    runs = pd.DataFrame(
        [("n#0", "dummy", 0.0, 10.0), ("n#0", "m", 0.9, 2.0), ("c#0", "dummy", 0.5, np.nan), ("c#0", "m", 0.8, np.nan)],
        columns=["job", "model", "score", "mae"],
    )
    assert errors.rescored(runs, "mae")["score"].tolist() == pytest.approx([0, 0.8, 0.5, 0.8])


def test_rmse_and_r2_rank_models_the_same_within_a_split():
    y = np.random.default_rng(0).normal(size=50)
    preds = [y + np.random.default_rng(i).normal(size=50) * i / 3 for i in range(1, 6)]
    r2 = [1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2) for p in preds]
    assert np.argsort(r2).tolist() == np.argsort([-errors.rmse(y, p) for p in preds]).tolist()
