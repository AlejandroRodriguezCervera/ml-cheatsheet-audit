"""What the three parts share: splits, scores and the linear head."""

from __future__ import annotations

import os
from pathlib import Path

import httpx
import numpy as np
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split

from ..sources import RAW

HOME = RAW / "part2"
THREADS = int(os.environ.get("OMP_NUM_THREADS", 4))
MAX_CLASSES = 10
TEST = 2_000


def keep_classes(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rows of the ten most frequent classes, without those under 1 %, and their labels as 0..k-1."""
    names, count = np.unique(y, return_counts=True)
    names, count = names[count >= 0.01 * len(y)], count[count >= 0.01 * len(y)]
    names = np.sort(names[np.argsort(-count, kind="stable")[:MAX_CLASSES]])
    rows = np.flatnonzero(np.isin(y, names))
    return rows, np.searchsorted(names, y[rows])


def split(y: np.ndarray, size: int, seed: int, most: int = TEST) -> tuple[np.ndarray, np.ndarray]:
    """Up to ``most`` test rows (30 % at most) and ``size`` training rows, or all that are left."""
    rows = np.arange(len(y))
    rest, test = train_test_split(rows, test_size=min(most, int(0.3 * len(y))), random_state=seed, stratify=y)
    if size < len(rest):
        rest, _ = train_test_split(rest, train_size=size, random_state=seed, stratify=y[rest])
    return rest, test


def folds(y: np.ndarray, seed: int) -> StratifiedKFold | None:
    fewest = np.bincount(y)[np.unique(y)].min()
    return StratifiedKFold(min(3, fewest), shuffle=True, random_state=seed) if fewest >= 2 else None


def chosen(model, grid: dict, X, y, seed: int, refit=True):
    """Pick one setting by cross-validation; with a single example of some class there is nothing to validate on."""
    cv = folds(y, seed)
    if cv is None:
        return model.fit(X, y)
    return (
        GridSearchCV(model, grid, cv=cv, scoring="balanced_accuracy", n_jobs=1, refit=refit).fit(X, y).best_estimator_
    )


def middle_of_the_best(results: dict) -> int:
    """With a handful of examples many settings tie; GridSearchCV would keep the first, which is the most timid one."""
    best = np.flatnonzero(np.isclose(results["mean_test_score"], np.nanmax(results["mean_test_score"])))
    return int(best[len(best) // 2])


def linear(X, y, seed: int):
    return chosen(LogisticRegression(max_iter=2_000), {"C": [0.01, 0.1, 1, 10, 100]}, X, y, seed)


def metrics(y: np.ndarray, pred: np.ndarray, seconds: float) -> dict:
    return {
        "score": float(balanced_accuracy_score(y, pred)),
        "accuracy": float((y == pred).mean()),
        "seconds": float(seconds),
    }


def sources() -> dict[str, dict[str, dict]]:
    return yaml.safe_load(Path(__file__).with_name("data.yaml").read_text())


def download() -> None:
    """Fetch what is missing (about 3.5 GB). The arXiv snapshot has to be placed by hand in text/arxiv.gz."""
    hub = "https://huggingface.co/datasets"
    gbif = "https://gbif-open-data-eu-central-1.s3.eu-central-1.amazonaws.com/occurrence/2026-10-01/occurrence.parquet"
    with httpx.Client(follow_redirects=True, timeout=600) as client:
        for part in sources().values():
            for entry in part.values():
                for name, url in entry["files"].items():
                    path = HOME / name
                    if path.exists():
                        continue
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with client.stream("GET", url.format(hub=hub, gbif=gbif)) as answer, open(path, "wb") as out:
                        answer.raise_for_status()
                        for piece in answer.iter_bytes():
                            out.write(piece)
