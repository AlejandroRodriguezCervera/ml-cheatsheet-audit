"""Runs the experiments. Every job is one dataset split on one CPU core; finished jobs are skipped."""

from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context

import numpy as np
from threadpoolctl import threadpool_limits

from . import errors, store, synth
from . import expansion as E
from . import tasks as T
from .tabular import CHECKS, EVERY_MODEL, MODELS, evaluate, scores, split, tune

BUDGET = 20.0  # seconds of single-core search per model and split
TRAIN, TEST = 3000, 1000
REPEATS = 3
CURVE_ROWS = [50, 100, 250, 1000, 3000, 9000]
CURVE_MODELS = ["dummy", "linear", "forest", "xgboost", "lightgbm", "catboost", "mlp", "tabicl"]
CURVE_TASKS = [
    "ambulance_transfer", "building_energy", "bus_riders", "class_occupancy", "complaint_slow", "contract_sme",
    "crash_hospital", "shop_open", "tree_height", "wholesale_price",
]  # fmt: skip
CURVE_BUDGET = 8.0
SYNTH_MODELS = ["linear", "svm", "tree", "forest", "xgboost", "lightgbm", "mlp", "tabicl"]
SYNTH_SEEDS = 10
SHORT_MODELS = ["naive", "arima", "ets", "theta", "prophet", "ridge", "forest", "xgboost", "chronos", "timesfm"]
SHORT_LENGTHS = [18, 24, 36, 60]


def _one_core(threads: int = 1):
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[key] = str(threads)
    os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")
    # The variables above only reach libraries that are not loaded yet; this limits the ones that are.
    global _limits
    _limits = threadpool_limits(threads)


def _torch_one_core():
    import torch

    torch.set_num_threads(1)


def _fit_score(name, kind, params, seed, X, y, Xt, yt, k):
    start = time.perf_counter()
    model = EVERY_MODEL[name].make(kind, params, seed).fit(X, y)
    fitted = time.perf_counter()
    pred = scores(model, Xt, k)
    end = time.perf_counter()
    out = evaluate(yt, pred, k)
    return pred, {**out, "fit_s": fitted - start, "predict_s": end - fitted}


def _tabular_split(task: str, seed: int, rows: int, test: int):
    kind = T.SPECS[task].kind
    X, y, group = T.load(task)
    k = int(y.max()) + 1 if kind == "clf" else 0
    a, b = split(X, y, group, kind, seed, rows, test)
    keep = lambda i: X.iloc[i].reset_index(drop=True)  # noqa: E731
    return kind, k, keep(a), y[a], (group[a] if group is not None else None), keep(b), y[b]


def tabular_job(job: str, model: str, train: int = TRAIN, test: int = TEST, budget: float = BUDGET) -> list[dict]:
    task, seed = job.rsplit("#", 1)
    seed = int(seed)
    kind, k, X, y, g, Xt, yt = _tabular_split(task, seed, train, test)
    if model == "tabpfn" and len(X) > E.PFN_LIMIT:  # already shuffled, so this is a random sample
        X, y = X.iloc[: E.PFN_LIMIT], y[: E.PFN_LIMIT]
    info = dict(task=task, seed=seed, kind=kind, rows=len(X), features=X.shape[1], classes=k)
    units = lambda p: errors.in_units(task, yt, p) if T.SPECS[task].stage == 2 and not k else {}  # noqa: E731
    pred, metrics = _fit_score(model, kind, {}, seed, X, y, Xt, yt, k)
    metrics.update(units(pred))
    rows = [dict(job=job, model=model, variant="default", info=info, metrics=metrics)]
    if EVERY_MODEL[model].space is None:
        return rows
    params, history = tune(model, kind, X, y, g, k, seed, budget)
    pred, metrics = _fit_score(model, kind, params, seed, X, y, Xt, yt, k)
    metrics.update(units(pred))
    # Stability: retrain on a random 90 % with another seed and see how much the answers move.
    part = np.random.default_rng(seed + 100).permutation(len(X))[: int(0.9 * len(X))]
    again, _ = _fit_score(model, kind, params, seed + 100, X.iloc[part], y[part], Xt, yt, k)
    scale = 1.0 if k else float(np.std(yt)) + 1e-12
    metrics["wobble"] = float(np.abs(pred - again).mean() / scale * (k / 2 if k else 1))
    metrics["tune_s"], metrics["trials"] = history[-1][0], len(history)
    info = {
        **info,
        "params": {a: str(b) for a, b in params.items()},
        "history": [[round(t, 2), round(v, 5)] for t, v in history],
    }
    rows.append(dict(job=job, model=model, variant="tuned", info=info, metrics=metrics))
    return rows


def more_job(job: str, model: str) -> list[dict]:
    if job.rsplit("#", 1)[0] in E.LARGE:
        return tabular_job(job, model, E.LARGE_TRAIN, E.LARGE_TEST, E.LARGE_BUDGET)
    return tabular_job(job, model)


def curve_job(job: str, model: str) -> list[dict]:
    task, seed, rows = job.split("#")
    seed, rows = int(seed), int(rows)
    kind, k, X, y, g, Xt, yt = _tabular_split(task, seed, rows, 2000)
    if len(X) < rows * 0.9 or (k and len(np.unique(y)) < k):
        return [dict(job=job, model=model, variant="skipped", info={}, metrics={})]
    params = tune(model, kind, X, y, g, k, seed, CURVE_BUDGET)[0] if EVERY_MODEL[model].space else {}
    _, metrics = _fit_score(model, kind, params, seed, X, y, Xt, yt, k)
    info = dict(task=task, seed=seed, kind=kind, rows=rows)
    return [dict(job=job, model=model, variant="tuned", info=info, metrics=metrics)]


def synth_job(job: str, model: str) -> list[dict]:
    factor, level, seed = job.split("#")
    world = next(w for f, v, w in synth.grid() if f == factor and str(v) == level)
    X, y, Xt, yt = synth.sample(world, int(seed))
    k = 2 if world.positives is not None else 0
    info = dict(factor=factor, level=float(level), seed=int(seed))
    if k and np.bincount(y, minlength=2).min() < 2:
        return [dict(job=job, model=model, variant="skipped", info=info, metrics={})]
    params = {} if model != "tree" else {"min_samples_leaf": 10}
    _, metrics = _fit_score(model, "clf" if k else "reg", params, int(seed), X, y, Xt, yt, k)
    return [dict(job=job, model=model, variant="default", info=info, metrics=metrics)]


def series_job(job: str, model: str, budget: float = 8.0, path=None) -> list[dict]:
    from . import forecast as F
    from . import series as S

    _torch_one_core()
    name, position, length = job.split("#")
    freq, y = S.load(path or S.PATH)[name]
    y.attrs = {"country": "US" if name.startswith("bikes_") else "ES"}  # Prophet knows the holidays of each country
    settings, o = S.SETTINGS[freq], int(position)
    past = y.iloc[max(0, o - (int(length) or F.HISTORY[freq])) : o]
    actual = y.iloc[o : o + settings["horizon"]].to_numpy()
    contender = F.FORECASTERS[model]
    if model in ("chronos", "timesfm"):
        contender.run(past, freq, settings["horizon"], budget, 0)  # load weights off the clock
    start = time.perf_counter()
    out = contender.run(past, freq, settings["horizon"], budget, 0)
    seconds = time.perf_counter() - start
    # Errors are scaled with the full past so that short and long histories stay comparable.
    metrics = F.evaluate(y.iloc[max(0, o - F.HISTORY[freq]) : o], actual, out, settings["season"])
    info = dict(series=name, freq=freq, origin=str(y.index[o]), length=int(length), used=len(past),
                actual=actual.round(4).tolist(), median=np.round(out.median, 4).tolist(),
                low=np.round(out.low, 4).tolist(), high=np.round(out.high, 4).tolist())  # fmt: skip
    return [dict(job=job, model=model, variant="", info=info, metrics={**metrics, "seconds": seconds})]


def more_series_job(job: str, model: str) -> list[dict]:
    return series_job(job, model, path=E.SERIES)


SECOND_EXAM = ("images", "texts", "big", "speed", "texts-check", "big-check")


def plan(experiment: str) -> tuple[object, list[tuple[str, str]]]:
    if experiment in SECOND_EXAM:
        if experiment in ("big", "speed", "big-check"):
            from .part2 import big

            if experiment == "big-check":
                return big.check_job, big.check_plan()

            return (big.job, big.plan()) if experiment == "big" else (big.speed_job, big.speed_plan())
        from .part2 import images, texts

        if experiment == "texts-check":
            return texts.check_job, texts.check_plan()
        part = images if experiment == "images" else texts
        return part.job, part.plan()
    names = sorted(n for n, s in T.SPECS.items() if s.stage == 1)
    if experiment == "tabular-more":
        return more_job, [(f"{t}#{r}", m) for r in range(E.REPEATS) for m in MODELS for t in E.TABLES]
    if experiment == "curve-more":
        return curve_job, [
            (f"{t}#{r}#{n}", m) for r in range(3) for n in E.CURVE_ROWS for t in E.CURVE for m in CURVE_MODELS
        ]  # fmt: skip
    if experiment == "tabular":
        return tabular_job, [(f"{t}#{r}", m) for r in range(REPEATS) for t in names for m in MODELS]
    if experiment == "check-tables":
        return tabular_job, [(f"{t}#{r}", m) for r in range(REPEATS) for t in names for m in CHECKS]
    if experiment == "errors":  # numeric tables again, with the parameters already found, to get errors in their units
        numeric = [t for t in names if T.SPECS[t].kind == "reg"]
        return errors.refit_job, [(f"{t}#{r}", m) for r in range(REPEATS) for t in numeric for m in MODELS]
    if experiment == "curve":
        return curve_job, [
            (f"{t}#{r}#{n}", m) for r in range(3) for n in CURVE_ROWS for t in CURVE_TASKS for m in CURVE_MODELS
            if r < 2 or n < 3000
        ]  # fmt: skip
    if experiment == "synthetic":
        return synth_job, [
            (f"{f}#{v}#{s}", m) for s in range(SYNTH_SEEDS) for f, v, _ in synth.grid() for m in SYNTH_MODELS
        ]
    from . import series as S
    from .forecast import FORECASTERS

    if experiment == "series-more":
        more = S.load(E.SERIES).items()
        return more_series_job, [(f"{n}#{o}#0", m) for n, (f, y) in more for o in S.origins(y, f) for m in FORECASTERS]
    data = S.load()
    if experiment == "series":
        return series_job, [
            (f"{n}#{o}#0", m) for n, (f, y) in data.items() for o in S.origins(y, f) for m in FORECASTERS
        ]
    if experiment == "short":
        return series_job, [
            (f"{n}#{o}#{length}", m)
            for n, (f, y) in data.items() if f == "MS"
            for o in S.origins(y, f) for length in SHORT_LENGTHS if o >= length
            for m in SHORT_MODELS
        ]  # fmt: skip
    raise ValueError(f"unknown experiment {experiment!r}")


def _guard(fn, job, model):
    _torch_one_core()
    try:
        return fn(job, model)
    except Exception as error:  # a crash is a result too: it is stored and counted against the model
        return [dict(job=job, model=model, variant="failed", info={"error": repr(error)[:300]}, metrics={})]


def run(
    experiment: str, workers: int = 4, minutes: float | None = None, only: list[str] | None = None
) -> tuple[int, int]:
    """Runs pending jobs for at most ``minutes`` and returns (finished now, still pending)."""
    # A million rows need the whole machine: one job at a time.
    threads = 4 if experiment in ("big", "speed", "big-check") else 1
    workers = 1 if threads > 1 else workers
    _one_core(threads)
    start = time.monotonic()
    fn, jobs = plan(experiment)
    con = store.connect()
    finished = store.done(con, experiment)
    todo = [j for j in jobs if j not in finished and (not only or j[1] in only)]
    count, queue = 0, iter(todo)
    # Nets of many shapes leave memory in pieces, so the second exam renews its workers every few jobs.
    fresh = dict(mp_context=get_context("spawn"), max_tasks_per_child=5) if experiment in SECOND_EXAM else {}
    with ProcessPoolExecutor(workers, initializer=_one_core, initargs=(threads,), **fresh) as pool:
        active = {}
        out_of_time = False
        while True:
            while not out_of_time and len(active) < (workers + 1 if threads == 1 else 1) and (nxt := next(queue, None)):
                active[pool.submit(_guard, fn, *nxt)] = nxt
            if not active:
                break
            future = next(as_completed(active))
            active.pop(future)
            store.save(con, experiment, future.result())
            count += 1
            out_of_time = minutes is not None and time.monotonic() - start > minutes * 60
    store.export(con)
    con.close()
    return count, len(todo) - count
