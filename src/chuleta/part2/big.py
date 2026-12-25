"""Ten tables with more than a million rows, and the models that can take them."""

from __future__ import annotations

import time
import zipfile
from functools import lru_cache

import duckdb
import lightgbm
import numpy as np
import pandas as pd
import torch
import xgboost
from sklearn.linear_model import SGDClassifier, SGDRegressor
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import QuantileTransformer, StandardScaler, TargetEncoder
from torch import nn

from .common import HOME, THREADS

RAW = HOME / "big"
KEEP = 1_300_000
ROWS, TEST = 1_000_000, 100_000
SIZES = [10_000, 100_000, ROWS]
REPEATS = 2
MODELS = ["sgd", "mlp", "xgboost", "lightgbm"]
SPEED_MODELS = ["xgboost", "lightgbm"]
SPEED_REPEATS = 3
ONE_HOT = 30  # columns with more categories than this are replaced by the average target of each category

# Each query returns the target as y, the column that must not be shared by training and test as g, and the features.
_CLOCK = "hour({0}) AS hour, isodow({0}) AS weekday, month({0}) AS month"
QUERIES = {
    "higgs": ("clf", "SELECT label AS y, row_number() OVER () AS g, {higgs} FROM '{raw}/higgs0.parquet'"),
    "used_cars": ("reg", """
        SELECT ln(price_usd) AS y, seller_id AS g, make, model, trim, year, mileage_miles AS miles, fuel, drivetrain,
               body_type, exterior_color, stock_type, cpo, images_count, left(seller_zip, 2) AS area
        FROM '{raw}/cars.parquet' WHERE price_usd BETWEEN 500 AND 500000
        QUALIFY row_number() OVER (PARTITION BY vin ORDER BY id) = 1"""),
    "city_noise": ("reg", f"""
        SELECT laeq_db AS y, n.time::DATE AS g, {_CLOCK.format("n.time")}, year(n.time) AS year, latitude, longitude,
               street_type, district, neighbourhood, purpose, n.sensor_id::VARCHAR AS sensor
        FROM '{{raw}}/noise.parquet' n JOIN '{{raw}}/sensors.parquet' s USING (sensor_id)
        WHERE NOT coalesce(suspect, false) AND laeq_db IS NOT NULL"""),
    "fuel_price": ("reg", """
        SELECT price AS y, id AS g, brand, province, municipality, longitude, latitude, fuel_name,
               dayofyear(timestamp) AS day, isodow(timestamp) AS weekday
        FROM '{raw}/fuel.parquet' WHERE price BETWEEN 0.3 AND 5"""),
    "max_temperature": ("reg", """
        WITH s AS (SELECT substr(line, 1, 11) AS station, substr(line, 13, 8)::DOUBLE AS lat,
                          substr(line, 22, 9)::DOUBLE AS lon, substr(line, 32, 6)::DOUBLE AS height
                   FROM read_csv('{raw}/stations.txt', columns={{'line': 'VARCHAR'}}, delim='\\x01',
                                 header=false, quote=''))
        SELECT column3 / 10.0 AS y, column0 AS g, lat, lon, height, left(column0, 2) AS country,
               dayofyear(strptime(column1::VARCHAR, '%Y%m%d')) AS day
        FROM read_csv('{raw}/ghcn.csv.gz', header=false) JOIN s ON station = column0
        WHERE column2 = 'TMAX' AND column5 IS NULL"""),
    "road_traffic": ("reg", """
        SELECT ln(1 + intensidad::DOUBLE) AS y, fecha::DATE AS g, hour(fecha::TIMESTAMP) AS hour,
               isodow(fecha::TIMESTAMP) AS weekday,
               minute(fecha::TIMESTAMP) AS minute, day(fecha::TIMESTAMP) AS day, tipo_elem AS road, id::VARCHAR AS point
        FROM read_csv('{raw}/traffic.csv', delim=';', all_varchar=true)
        WHERE error = 'N' AND intensidad IS NOT NULL"""),
    "phone_masts": ("clf", """
        SELECT (radio = 'LTE')::INT AS y, concat_ws('-', mcc, net, area) AS g, mcc::VARCHAR AS country,
               concat_ws('-', mcc, net) AS operator, lon, lat, range, samples,
               epoch(created) AS created, epoch(updated) AS updated
        FROM read_csv('{raw}/towers.csv.xz.csv') WHERE radio IN ('LTE', 'UMTS', 'GSM')"""),
    "house_price": ("reg", """
        SELECT ln(price::DOUBLE) AS y, concat(postcode1, ' ', postcode2) AS g, epoch(date::DATE) / 86400 AS date,
               postcode1 AS postcode, type, is_new, duration, town, district, county
        FROM read_csv('{raw}/uk.csv.zst', header=true, all_varchar=true)
        WHERE price::DOUBLE BETWEEN 1000 AND 20000000"""),
    "bike_trip": ("reg", f"""
        SELECT ln(date_diff('second', started_at, ended_at)) AS y, started_at::DATE AS g,
               {_CLOCK.format("started_at")}, minute(started_at) AS minute, rideable_type, member_casual AS rider,
               start_lat, start_lng, start_station_name AS station
        FROM read_csv('{{raw}}/bikes/*.csv') WHERE date_diff('second', started_at, ended_at) BETWEEN 60 AND 86400"""),
    "bird_or_not": ("clf", """
        SELECT (class = 'Aves')::INT AS y, concat_ws(' ', round(decimallatitude, 1), round(decimallongitude, 1)) AS g,
               decimallatitude AS lat, decimallongitude AS lon, countrycode AS country, year, month, day,
               basisofrecord AS basis, coordinateuncertaintyinmeters AS uncertainty, individualcount AS seen
        FROM read_parquet('{raw}/gbif/*') WHERE license IN ('CC0_1_0', 'CC_BY_4_0') AND decimallatitude IS NOT NULL"""),
}  # fmt: skip
TASKS = list(QUERIES)


def _unpack() -> None:
    """Files that DuckDB cannot open as they come."""
    import lzma
    import shutil

    if not (RAW / "traffic.csv").exists():
        with (
            zipfile.ZipFile(RAW / "traffic.zip") as z,
            z.open(z.namelist()[0]) as a,
            open(RAW / "traffic.csv", "wb") as b,
        ):
            shutil.copyfileobj(a, b)
    if not (RAW / "towers.csv.xz.csv").exists():
        with lzma.open(RAW / "towers.csv.xz") as a, open(RAW / "towers.csv.xz.csv", "wb") as b:
            shutil.copyfileobj(a, b)
    for path in (RAW / "bikes").glob("*.zip"):
        with zipfile.ZipFile(path) as z:
            for name in z.namelist():
                if name.endswith(".csv") and "__MACOSX" not in name and not (RAW / "bikes" / name).exists():
                    z.extract(name, RAW / "bikes")


def materialise(task: str) -> pd.DataFrame:
    """1.3 million rows drawn by hash, with the group each one belongs to."""
    path = HOME / "ready" / f"{task}.parquet"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        higgs = ", ".join(f"inputs[{i}] AS x{i}" for i in range(1, 29))
        query = QUERIES[task][1].format(raw=RAW, higgs=higgs)
        with duckdb.connect() as con:
            con.execute("SET memory_limit = '9GB'")
            con.execute(
                f"COPY (SELECT * REPLACE (hash(g)::VARCHAR AS g) FROM ({query}) WHERE y IS NOT NULL "
                f"USING SAMPLE reservoir({KEEP} ROWS) REPEATABLE (0)) TO '{path}'"
            )
    return pd.read_parquet(path)


@lru_cache(1)
def sample(task: str, seed: int, most: int = ROWS, test: int = TEST):
    """Training and test rows that never share a group; training rows come shuffled."""
    d = materialise(task).sample(frac=1, random_state=seed, ignore_index=True)
    groups = pd.factorize(d.pop("g"))[0]
    order = np.random.default_rng(seed).permutation(groups.max() + 1)
    size = np.bincount(groups)[order].cumsum()
    chosen = np.zeros(len(order), bool)
    chosen[order[: np.searchsorted(size, test) + 1]] = True
    out = chosen[groups]
    train, new = d[~out].iloc[:most].reset_index(drop=True), d[out].iloc[:test].reset_index(drop=True)
    return train, train.pop("y").to_numpy(np.float64), new, new.pop("y").to_numpy(np.float64)


def encode(train: pd.DataFrame, y: np.ndarray, new: pd.DataFrame, kind: str, seed: int):
    """The same numeric table for every model. Averages by category are taken on other rows, never on the row itself."""
    parts, others = [], []
    for c in train:
        if pd.api.types.is_numeric_dtype(train[c]) and not pd.api.types.is_bool_dtype(train[c]):
            a, b = train[[c]].to_numpy(np.float32), new[[c]].to_numpy(np.float32)
            middle = np.nanmedian(a)
            if np.isnan(a).mean() > 0.01:
                a, b = (np.hstack([v, np.isnan(v)]) for v in (a, b))
            a, b = np.nan_to_num(a, nan=middle), np.nan_to_num(b, nan=middle)
        else:
            a, b = (
                v[c].astype(object).where(v[c].notna(), "missing").astype(str).to_numpy(object) for v in (train, new)
            )
            names = np.unique(a)
            if len(names) <= ONE_HOT:
                a, b = (np.stack([v == n for n in names], 1) for v in (a, b))
            else:
                coder = TargetEncoder(
                    target_type="binary" if kind == "clf" else "continuous",
                    cv=KFold(5, shuffle=True, random_state=seed),
                )
                a, b = coder.fit_transform(a[:, None], y), coder.transform(b[:, None])
        parts.append(a.astype(np.float32))
        others.append(b.astype(np.float32))
    return np.hstack(parts), np.hstack(others)


# ------------------------------------------------------------------ models: three settings each, the best on validation


def _score(kind: str, y, pred) -> float:
    return float(roc_auc_score(y, pred) if kind == "clf" else r2_score(y, pred))


def _sgd(kind, X, y, V, v, seed):
    for alpha in (1e-6, 1e-5, 1e-4):
        shared = dict(
            alpha=alpha, average=True, random_state=seed, early_stopping=False, max_iter=max(5, 10**6 // len(X))
        )
        model = SGDClassifier(loss="log_loss", **shared) if kind == "clf" else SGDRegressor(**shared)
        model.fit(X, y)
        yield (lambda Z, m=model: m.decision_function(Z) if kind == "clf" else m.predict(Z))


def _sgd_tame(kind, X, y, V, v, seed):
    """Same three settings, with values cut at five deviations and small steps that shrink when they stop helping."""
    for alpha in (1e-6, 1e-5, 1e-4):
        shared = dict(alpha=alpha, average=True, random_state=seed, max_iter=max(5, 10**6 // len(X)))
        shared |= dict(learning_rate="adaptive", eta0=0.001, tol=1e-4, n_iter_no_change=2)
        model = SGDClassifier(loss="log_loss", **shared) if kind == "clf" else SGDRegressor(**shared)
        model.fit(X.clip(-5, 5), y)
        yield (lambda Z, m=model: (m.decision_function if kind == "clf" else m.predict)(Z.clip(-5, 5)))


def _mlp(kind, X, y, V, v, seed):
    x, t = torch.from_numpy(X), torch.from_numpy(y.astype(np.float32))
    size = 1024 if len(x) > 50_000 else 128
    lossf = nn.functional.binary_cross_entropy_with_logits if kind == "clf" else nn.functional.mse_loss
    for width, depth, drop in ((256, 3, 0.0), (512, 3, 0.1), (256, 5, 0.1)):
        torch.manual_seed(seed)
        rng = torch.Generator().manual_seed(seed)
        layers, last = [], x.shape[1]
        for _ in range(depth):
            layers += [nn.Linear(last, width), nn.BatchNorm1d(width), nn.ReLU(), nn.Dropout(drop)]
            last = width
        net = nn.Sequential(*layers, nn.Linear(last, 1))
        opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)

        def predict(Z, net=net):
            net.eval()
            with torch.inference_mode():
                return torch.cat([net(b)[:, 0] for b in torch.from_numpy(Z).split(8192)]).numpy().astype(float)

        best, kept, worse = -np.inf, None, 0
        for _ in range(12 if len(x) > 50_000 else 60):
            net.train()
            for rows in torch.randperm(len(x), generator=rng).split(size):
                if len(rows) < 2:
                    continue
                loss = lossf(net(x[rows])[:, 0], t[rows])
                opt.zero_grad()
                loss.backward()
                opt.step()
            now = _score(kind, v, predict(V))
            if now > best + 1e-4:
                best, worse = now, 0
                kept = {a: b.clone() for a, b in net.state_dict().items()}
            else:  # two passes in a row without improving: smaller steps, and at the fourth, stop
                worse += 1
                if worse == 4:
                    break
                for g in opt.param_groups:
                    g["lr"] *= 0.3
        net.load_state_dict(kept)
        yield predict


def _xgboost(kind, X, y, V, v, seed):
    for depth, weight in ((6, 1), (9, 5), (12, 20)):
        kinds = dict(eval_metric="logloss") if kind == "clf" else {}
        cls = xgboost.XGBClassifier if kind == "clf" else xgboost.XGBRegressor
        model = cls(n_estimators=1_000, learning_rate=0.1, max_depth=depth, min_child_weight=weight, subsample=0.8,
                    colsample_bytree=0.8, early_stopping_rounds=30, n_jobs=THREADS, random_state=seed,
                    **kinds)  # fmt: skip
        model.fit(X, y, eval_set=[(V, v)], verbose=False)
        yield (lambda Z, m=model: m.predict_proba(Z)[:, 1] if kind == "clf" else m.predict(Z))


def _lightgbm(kind, X, y, V, v, seed):
    for leaves, fewest in ((31, 20), (127, 50), (511, 100)):
        cls = lightgbm.LGBMClassifier if kind == "clf" else lightgbm.LGBMRegressor
        model = cls(n_estimators=1_000, learning_rate=0.1, num_leaves=leaves, min_child_samples=fewest, subsample=0.8,
                    subsample_freq=1, colsample_bytree=0.8, n_jobs=THREADS, random_state=seed, verbose=-1)  # fmt: skip
        model.fit(X, y, eval_set=[(V, v)], callbacks=[lightgbm.early_stopping(30, verbose=False)])
        yield (lambda Z, m=model: m.predict_proba(Z)[:, 1] if kind == "clf" else m.predict(Z))


FAMILIES = {"sgd": _sgd, "sgd_tame": _sgd_tame, "mlp": _mlp, "xgboost": _xgboost, "lightgbm": _lightgbm}


def job(name: str, model: str) -> list[dict]:
    torch.set_num_threads(THREADS)
    task, size, seed = name.split("#")
    kind = QUERIES[task][0]
    train, y, new, yt = sample(task, int(seed))
    train, y = train.iloc[: int(size)], y[: int(size)]
    start = time.perf_counter()
    X, Z = encode(train, y, new, kind, int(seed))
    if model in ("sgd", "sgd_tame", "mlp"):  # trees do not care about the scale; these two do
        bell = QuantileTransformer(output_distribution="normal", subsample=100_000, random_state=0)
        tidy = bell if model == "mlp" else StandardScaler()
        X, Z = tidy.fit_transform(X).astype(np.float32), tidy.transform(Z).astype(np.float32)
    centre, spread = (y.mean(), y.std()) if kind == "reg" else (0.0, 1.0)
    t, cut = (y - centre) / spread, len(X) // 10
    held, best = (X[:cut], t[:cut]), (-np.inf, None, None)
    for i, predict in enumerate(FAMILIES[model](kind, X[cut:], t[cut:], *held, int(seed))):
        found = _score(kind, held[1], predict(held[0]))
        if found > best[0]:
            best = (found, i, predict(Z))
    info = dict(task=task, kind=kind, rows=int(size), used=len(X), seed=int(seed), features=X.shape[1], setting=best[1])
    result = {
        "score": _score(kind, yt, best[2] * spread + centre),
        "validation": best[0],
        "seconds": time.perf_counter() - start,
    }
    return [dict(job=name, model=model, variant="default", info=info, metrics=result)]


def check_job(name: str, model: str) -> list[dict]:
    """As planned, SGD took steps too long for tables with a few absurd values and its error blew up in some of them.
    This repeats it with the usual precautions; it is the version that a careful person would have run."""
    return [{**row, "model": "sgd"} for row in job(name, "sgd_tame")]


def check_plan() -> list[tuple[str, str]]:
    return [(j, m) for j, m in plan() if m == "sgd"]


def speed_job(name: str, model: str) -> list[dict]:
    """300 trees of 255 leaves on a million rows, nothing else running."""
    task, seed = name.split("#")
    kind = QUERIES[task][0]
    train, y, new, yt = sample(task, 0)
    X, Z = encode(train, y, new, kind, 0)
    shared = dict(n_estimators=300, learning_rate=0.1, n_jobs=THREADS, random_state=int(seed))
    if model == "xgboost":
        cls = xgboost.XGBClassifier if kind == "clf" else xgboost.XGBRegressor
        fitted = cls(**shared, tree_method="hist", grow_policy="lossguide", max_leaves=255, max_depth=0, max_bin=255)
    else:
        cls = lightgbm.LGBMClassifier if kind == "clf" else lightgbm.LGBMRegressor
        fitted = cls(**shared, num_leaves=255, max_bin=255, verbose=-1)
    start = time.perf_counter()
    fitted.fit(X, y)
    seconds = time.perf_counter() - start
    pred = fitted.predict_proba(Z)[:, 1] if kind == "clf" else fitted.predict(Z)
    info = dict(task=task, kind=kind, rows=len(X), seed=int(seed), features=X.shape[1])
    return [
        dict(
            job=name,
            model=model,
            variant="default",
            info=info,
            metrics={"seconds": seconds, "score": _score(kind, yt, pred)},
        )
    ]


def plan() -> list[tuple[str, str]]:
    return [(f"{t}#{s}#{r}", m) for r in range(REPEATS) for t in TASKS for s in SIZES for m in MODELS]


def speed_plan() -> list[tuple[str, str]]:
    return [(f"{t}#{r}", m) for t in TASKS for r in range(SPEED_REPEATS) for m in SPEED_MODELS]
