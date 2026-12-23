"""Tabular contenders: one shared preprocessing recipe per family, one search space per model."""

from __future__ import annotations

import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import optuna
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor, make_column_selector
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import log_loss, mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, KFold, ShuffleSplit, StratifiedKFold, StratifiedShuffleSplit
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore")

NUMERIC = make_column_selector(dtype_include=np.number)
TEXT = make_column_selector(dtype_exclude=np.number)


def dense(estimator):
    """Impute, scale and one-hot encode: what linear models, SVMs, kNN and neural nets need."""
    numeric = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler())
    text = OneHotEncoder(handle_unknown="infrequent_if_exist", max_categories=40, sparse_output=False)
    return make_pipeline(ColumnTransformer([("n", numeric, NUMERIC), ("t", text, TEXT)]), estimator)


def ordinal(estimator):
    """Integer codes for categories (most frequent first is irrelevant to trees); NaN is kept."""
    text = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1)
    return make_pipeline(ColumnTransformer([("n", "passthrough", NUMERIC), ("t", text, TEXT)]), estimator)


@dataclass(frozen=True)
class Model:
    label: str
    family: str
    make: Callable  # (kind, params, seed) -> sklearn-compatible estimator
    space: Callable | None = None  # optuna trial -> params; None means there is nothing to tune


def _pick(clf, reg):
    return lambda kind: clf if kind == "clf" else reg


def _linear(kind, p, seed):
    alpha = p.get("alpha", 1.0)
    return dense(LogisticRegression(alpha=alpha, max_iter=500) if kind == "clf" else Ridge(alpha, random_state=seed))


def _unit_target(regressor):
    """SVMs and neural nets assume a target of about unit scale; trees do not care."""
    return TransformedTargetRegressor(regressor, transformer=StandardScaler())


def _knn(kind, p, seed):
    return dense(_pick(KNeighborsClassifier, KNeighborsRegressor)(kind)(**p))


def _svm(kind, p, seed):
    if kind == "clf":
        # Scores are enough for AUC; probabilities come from a softmax over decision values.
        return dense(SVC(**p, random_state=seed, cache_size=500))
    return dense(_unit_target(SVR(**p, cache_size=500)))


def _tree(kind, p, seed):
    return ordinal(_pick(DecisionTreeClassifier, DecisionTreeRegressor)(kind)(random_state=seed, **p))


def _forest(kind, p, seed):
    p = {"n_estimators": 300, **p}
    return ordinal(_pick(RandomForestClassifier, RandomForestRegressor)(kind)(random_state=seed, n_jobs=1, **p))


def _mlp(kind, p, seed):
    p = {"hidden_layer_sizes": (128, 64), "early_stopping": True, "max_iter": 200, **p}
    if kind == "clf":
        return dense(MLPClassifier(random_state=seed, **p))
    return dense(_unit_target(MLPRegressor(random_state=seed, **p)))


def _xgboost(kind, p, seed):
    from xgboost import XGBClassifier, XGBRegressor

    return ordinal(_pick(XGBClassifier, XGBRegressor)(kind)(random_state=seed, n_jobs=1, verbosity=0, **p))


def _lightgbm(kind, p, seed):
    from lightgbm import LGBMClassifier, LGBMRegressor

    return ordinal(_pick(LGBMClassifier, LGBMRegressor)(kind)(random_state=seed, n_jobs=1, verbose=-1, **p))


def _catboost(kind, p, seed):
    from catboost import CatBoostClassifier, CatBoostRegressor

    p = {"iterations": 300, **p}
    cls = _pick(CatBoostClassifier, CatBoostRegressor)(kind)
    return ordinal(cls(random_seed=seed, thread_count=1, verbose=0, allow_writing_files=False, **p))


def _tabicl(kind, p, seed):
    from tabicl import TabICLClassifier, TabICLRegressor

    return ordinal(
        _pick(TabICLClassifier, TabICLRegressor)(kind)(n_estimators=4, batch_size=1, device="cpu", random_state=seed)
    )


def _tabpfn(kind, p, seed):
    from tabpfn import TabPFNClassifier, TabPFNRegressor
    from tabpfn.constants import ModelVersion

    cls = _pick(TabPFNClassifier, TabPFNRegressor)(kind)
    # v2 is the last release whose weights need no personal licence key.
    return ordinal(
        cls.create_default_for_version(
            ModelVersion.V2,
            n_estimators=4,
            auto_scale_n_estimators=False,
            device="cpu",
            random_state=seed,
            ignore_pretraining_limits=True,
        )
    )


def _boosting_space(t, rate, depth, extra):
    return {rate: t.suggest_float(rate, 0.01, 0.3, log=True), depth: t.suggest_int(depth, 2, 9), **extra}


MODELS: dict[str, Model] = {
    "dummy": Model(
        "Baseline", "baseline",
        lambda k, p, s: DummyClassifier(strategy="prior") if k == "clf" else DummyRegressor(),
    ),
    "linear": Model("Linear", "linear", _linear, lambda t: {"alpha": t.suggest_float("alpha", 1e-3, 1e4, log=True)}),
    "knn": Model(
        "kNN", "distance", _knn,
        lambda t: {
            "n_neighbors": t.suggest_int("n_neighbors", 1, 60, log=True),
            "weights": t.suggest_categorical("weights", ["uniform", "distance"]),
            "p": t.suggest_categorical("p", [1, 2]),
        },
    ),
    "svm": Model(
        "SVM", "kernel", _svm,
        lambda t: {
            "C": t.suggest_float("C", 1e-2, 1e3, log=True),
            "gamma": t.suggest_float("gamma", 1e-4, 1, log=True),
        },
    ),
    "tree": Model(
        "Decision tree", "tree", _tree,
        lambda t: {
            "max_depth": t.suggest_int("max_depth", 2, 25),
            "min_samples_leaf": t.suggest_int("min_samples_leaf", 1, 100, log=True),
        },
    ),
    "forest": Model(
        "Random Forest", "bagging", _forest,
        lambda t: {
            "max_features": t.suggest_float("max_features", 0.1, 1.0),
            "min_samples_leaf": t.suggest_int("min_samples_leaf", 1, 30, log=True),
            "max_samples": t.suggest_float("max_samples", 0.4, 0.99),
        },
    ),
    "xgboost": Model(
        "XGBoost", "boosting", _xgboost,
        lambda t: _boosting_space(t, "learning_rate", "max_depth", {
            "n_estimators": t.suggest_int("n_estimators", 50, 800, log=True),
            "min_child_weight": t.suggest_float("min_child_weight", 0.5, 30, log=True),
            "subsample": t.suggest_float("subsample", 0.5, 1),
            "colsample_bytree": t.suggest_float("colsample_bytree", 0.4, 1),
            "reg_lambda": t.suggest_float("reg_lambda", 1e-2, 30, log=True),
        }),
    ),
    "lightgbm": Model(
        "LightGBM", "boosting", _lightgbm,
        lambda t: {
            "learning_rate": t.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "num_leaves": t.suggest_int("num_leaves", 4, 128, log=True),
            "n_estimators": t.suggest_int("n_estimators", 50, 800, log=True),
            "min_child_samples": t.suggest_int("min_child_samples", 3, 100, log=True),
            "subsample": t.suggest_float("subsample", 0.5, 1),
            "subsample_freq": 1,
            "colsample_bytree": t.suggest_float("colsample_bytree", 0.4, 1),
            "reg_lambda": t.suggest_float("reg_lambda", 1e-2, 30, log=True),
        },
    ),
    "catboost": Model(
        "CatBoost", "boosting", _catboost,
        lambda t: _boosting_space(t, "learning_rate", "depth", {
            "iterations": t.suggest_int("iterations", 50, 600, log=True),
            "l2_leaf_reg": t.suggest_float("l2_leaf_reg", 0.5, 30, log=True),
        }),
    ),
    "mlp": Model(
        "Neural net", "neural", _mlp,
        lambda t: {
            "hidden_layer_sizes": t.suggest_categorical("hidden_layer_sizes", [(64,), (128, 64), (256, 128)]),
            "alpha": t.suggest_float("alpha", 1e-6, 1e-1, log=True),
            "learning_rate_init": t.suggest_float("learning_rate_init", 1e-4, 1e-2, log=True),
        },
    ),
    "tabicl": Model("TabICL v2", "foundation", _tabicl),
    "tabpfn": Model("TabPFN v2", "foundation", _tabpfn),
}  # fmt: skip

# Added after the first results: the benchmark's net holds out 10 % of its rows to decide when to stop, which can
# stop it too soon when positives are rare. This one trains on every row, as scikit-learn does by default.
CHECKS = {
    "mlp_full": Model(
        "Neural net, all rows", "neural",
        lambda kind, p, seed: _mlp(kind, {**p, "early_stopping": False}, seed), MODELS["mlp"].space,
    ),
}  # fmt: skip
EVERY_MODEL = {**MODELS, **CHECKS}


def scores(estimator, X, n_classes: int) -> np.ndarray:
    """Predictions as (rows, classes) probabilities or a plain vector for regression."""
    if n_classes == 0:
        return np.asarray(estimator.predict(X), float)
    if hasattr(estimator, "predict_proba"):
        proba, classes = estimator.predict_proba(X), estimator.classes_
    else:
        raw, classes = estimator.decision_function(X), estimator.classes_
        raw = np.column_stack([-raw, raw]) / 2 if raw.ndim == 1 else raw
        raw = np.exp(raw - raw.max(axis=1, keepdims=True))
        proba = raw / raw.sum(axis=1, keepdims=True)
    full = np.zeros((len(X), n_classes))
    full[:, np.asarray(classes, int)] = proba
    return full


def ece(y: np.ndarray, proba: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error of the winning class."""
    confidence, hit = proba.max(axis=1), proba.argmax(axis=1) == y
    which = np.minimum((confidence * bins).astype(int), bins - 1)
    return float(sum(abs(hit[which == b].mean() - confidence[which == b].mean()) * (which == b).mean()
                     for b in np.unique(which)))  # fmt: skip


def evaluate(y: np.ndarray, pred: np.ndarray, n_classes: int) -> dict[str, float]:
    """``score`` is the headline number: ROC AUC for classification, R² for regression."""
    if n_classes == 0:
        return {"score": r2_score(y, pred), "mae": mean_absolute_error(y, pred)}
    present = np.unique(y)
    if n_classes == 2:
        auc = roc_auc_score(y, pred[:, 1])
    else:
        auc = np.mean([roc_auc_score(y == c, pred[:, c]) for c in present if (y == c).sum() < len(y)])
    safe = np.clip(pred, 1e-6, 1).astype(float)
    return {
        "score": float(auc),
        "accuracy": float((pred.argmax(axis=1) == y).mean()),
        "logloss": log_loss(y, safe / safe.sum(axis=1, keepdims=True), labels=range(n_classes)),
        "ece": ece(y, pred),
    }


def split(X: pd.DataFrame, y, group, kind: str, seed: int, train: int, test: int):
    """One train/test split; people from the same crash or readings from the same day stay together."""
    if group is not None:
        fit, held = next(GroupShuffleSplit(1, test_size=0.3, random_state=seed).split(X, y, group))
    elif kind == "clf":
        fit, held = next(StratifiedShuffleSplit(1, test_size=0.3, random_state=seed).split(X, y))
    else:
        fit, held = next(ShuffleSplit(1, test_size=0.3, random_state=seed).split(X))
    rng = np.random.default_rng(seed)
    return rng.permutation(fit)[:train], rng.permutation(held)[:test]


def _inner(y, group, kind: str, seed: int):
    """Validation scheme inside the training data: 4 folds when small, one hold-out otherwise."""
    dummy = np.zeros(len(y))
    if len(y) < 1000 and group is None:
        folds = StratifiedKFold(4, shuffle=True, random_state=seed) if kind == "clf" and np.bincount(y).min() >= 4 \
            else KFold(4, shuffle=True, random_state=seed)  # fmt: skip
        return list(folds.split(dummy, y))
    if group is not None:
        return list(GroupShuffleSplit(1, test_size=0.25, random_state=seed).split(dummy, y, group))
    if kind == "clf":
        return list(StratifiedShuffleSplit(1, test_size=0.25, random_state=seed).split(dummy, y))
    return list(ShuffleSplit(1, test_size=0.25, random_state=seed).split(dummy))


def tune(name: str, kind: str, X, y, group, n_classes: int, seed: int, budget: float, max_trials: int = 60):
    """Random-start TPE search that stops when the time budget is spent. Trial 0 is the default."""
    model, folds, start = EVERY_MODEL[name], _inner(y, group, kind, seed), time.perf_counter()
    history: list[tuple[float, float]] = []

    def value(params) -> float:
        out = []
        for a, b in folds:
            fitted = model.make(kind, params, seed).fit(X.iloc[a], y[a])
            pred = scores(fitted, X.iloc[b], n_classes)
            out.append(evaluate(y[b], pred, n_classes)["score"])
        return float(np.mean(out))

    best, best_params = value({}), {}
    history.append((time.perf_counter() - start, best))

    def objective(trial):
        nonlocal best, best_params
        params = model.space(trial)
        try:
            v = value(params)
        except ValueError:
            v = -1.0
        if v > best:
            best, best_params = v, params
        history.append((time.perf_counter() - start, best))
        return v

    left = budget - history[0][0]
    if left > 0:
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
        study.optimize(objective, n_trials=max_trials, timeout=left)
    return best_params, history
