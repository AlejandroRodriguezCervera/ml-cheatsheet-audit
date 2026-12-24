"""Fourteen image questions, from X-rays to pets, and the models that answer them."""

from __future__ import annotations

import io
import time
import zipfile
from functools import lru_cache

import numpy as np
import pandas as pd
import torch
import xgboost
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

from .common import HOME, THREADS, keep_classes, linear, metrics, split

RAW = HOME / "image"
POOL = 6_500  # images kept from each collection, drawn at random
SIZES = [100, 500, 4_000]
EPOCHS = 30
MED = ["blood", "breast", "oct", "organa", "path", "pneumonia", "retina", "tissue"]
TASKS = [*(f"{m}_mnist" for m in MED), "fashion", "eurosat", "beans", "trash", "brain", "pets"]
MODELS = ["dummy", "linear", "xgboost", "cnn_plain", "cnn", "resnet18", "dinov2"]
PRETRAINED = {"resnet18": "microsoft/resnet-18", "dinov2": "facebook/dinov2-small"}


# ------------------------------------------------------------------ data


def _parquet(*names):
    d = pd.concat([pd.read_parquet(RAW / f"{n}.parquet") for n in names], ignore_index=True)
    image = "image" if "image" in d else "img"
    label = next(c for c in ("label", "labels") if c in d)
    return d[image].map(lambda i: i["bytes"]).tolist(), d[label].to_numpy()


def _zip(name: str, folder: str):
    archive = zipfile.ZipFile(RAW / f"{name}.zip")
    files = [
        f for f in archive.namelist()
        if f.startswith(folder) and f.lower().endswith((".jpg", ".png")) and "/._" not in f
    ]  # fmt: skip
    return [archive.read(f) for f in files], np.array([f.split("/")[1] for f in files])


def _source(task: str):
    if task.endswith("_mnist"):
        d = np.load(RAW / f"{task.removesuffix('_mnist')}.npz")
        parts = ("train", "val", "test")
        return np.concatenate([d[f"{p}_images"] for p in parts]), np.concatenate([d[f"{p}_labels"] for p in parts])[
            :, 0
        ]
    return {
        "fashion": lambda: _parquet("fashion_train", "fashion_test"),
        "eurosat": lambda: _parquet("eurosat"),
        "beans": lambda: _parquet("beans_train", "beans_validation", "beans_test"),
        "pets": lambda: _parquet("pets_train", "pets_test"),
        "trash": lambda: _zip("trash", "dataset-resized/"),
        "brain": lambda: _zip("brain", "Training/"),
    }[task]()


@lru_cache(1)
def load(task: str) -> tuple[list[Image.Image], np.ndarray]:
    images, y = _source(task)
    rows, y = keep_classes(np.asarray(y))
    if len(rows) > POOL:
        pick = np.sort(np.random.default_rng(0).choice(len(rows), POOL, replace=False))
        rows, y = rows[pick], y[pick]
    out = []
    for i in rows:  # one at a time: the full-size photos do not fit in memory together
        picture = Image.open(io.BytesIO(images[i])) if isinstance(images[i], bytes) else Image.fromarray(images[i])
        picture = picture.convert("RGB")
        out.append(picture.resize((224, 224), Image.Resampling.BICUBIC) if min(picture.size) > 224 else picture)
    return out, y


@lru_cache(2)
def pixels(task: str) -> tuple[np.ndarray, np.ndarray]:
    """32 x 32 for the collections that come at 28 x 28, 64 x 64 for the rest."""
    path = HOME / "ready" / f"{task}.npz"
    if not path.exists():
        side = 32 if task.endswith("_mnist") or task == "fashion" else 64
        images, y = load(task)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, y=y, x=np.stack([np.asarray(i.resize((side, side), Image.Resampling.BILINEAR)) for i in images]))
    d = np.load(path)
    return d["x"], d["y"]


def features(task: str, model: str) -> np.ndarray:
    """Frozen features of a pretrained network at 224 x 224, computed once per image."""
    path = HOME / "features" / f"{task}-{model}.npy"
    if path.exists():
        return np.load(path)
    from transformers import AutoModel

    net = AutoModel.from_pretrained(PRETRAINED[model]).eval()
    mean, std = torch.tensor([0.485, 0.456, 0.406]), torch.tensor([0.229, 0.224, 0.225])
    images, out = load(task)[0], []
    for i in range(0, len(images), 64):
        batch = np.stack([np.asarray(j.resize((224, 224), Image.Resampling.BICUBIC)) for j in images[i : i + 64]])
        x = ((torch.from_numpy(batch).float() / 255 - mean) / std).permute(0, 3, 1, 2)
        # DINOv2 runs in 16 bits, four times faster and the same answer (cosine 0.9998). The copy frees the full output.
        with torch.inference_mode(), torch.autocast("cpu", torch.bfloat16, enabled=model == "dinov2"):
            out.append(net(pixel_values=x).pooler_output.flatten(1).float().numpy().copy())
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.concatenate(out))
    return np.load(path)


# ------------------------------------------------------------------ the network trained from scratch


class Block(nn.Module):
    def __init__(self, a: int, b: int):
        super().__init__()
        self.one = nn.Sequential(nn.Conv2d(a, b, 3, 2, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU())
        self.two = nn.Sequential(
            nn.Conv2d(b, b, 3, 1, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU(),
            nn.Conv2d(b, b, 3, 1, 1, bias=False), nn.BatchNorm2d(b),
        )  # fmt: skip

    def forward(self, x):
        x = self.one(x)
        return torch.relu(x + self.two(x))


def augment(x: torch.Tensor, rng: torch.Generator) -> torch.Tensor:
    """Random mirror, turn of up to 15 degrees and shift of up to 10 %."""
    n = len(x)
    turn = (torch.rand(n, generator=rng) - 0.5) * np.pi / 6
    mirror = (torch.rand(n, generator=rng) < 0.5).float() * 2 - 1
    move = (torch.rand(n, 2, generator=rng) - 0.5) * 0.4
    first = torch.stack([turn.cos() * mirror, -turn.sin(), move[:, 0]], 1)
    second = torch.stack([turn.sin() * mirror, turn.cos(), move[:, 1]], 1)
    theta = torch.stack([first, second], 1)
    grid = nn.functional.affine_grid(theta, list(x.shape), align_corners=False)
    return nn.functional.grid_sample(x, grid, padding_mode="border", align_corners=False)


def cnn(X, y, Xt, k: int, seed: int, augmented: bool) -> np.ndarray:
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    scale = lambda a: torch.from_numpy(a).float().permute(0, 3, 1, 2).div(127.5).sub(1)  # noqa: E731
    x, t = scale(X), torch.from_numpy(y).long()
    body = [Block(3, 32), Block(32, 64), Block(64, 128), nn.AdaptiveAvgPool2d(1), nn.Flatten()]
    net = nn.Sequential(*body, nn.Dropout(0.2), nn.Linear(128, k))
    net = net.to(memory_format=torch.channels_last)
    size = min(64, max(16, len(x) // 10))
    # Small samples get more passes, so that every net takes at least 600 steps.
    epochs = max(EPOCHS, int(np.ceil(600 / max(1, len(x) // size))))
    steps = epochs * (len(x) // size)
    opt = torch.optim.AdamW(net.parameters(), weight_decay=0.01)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps)
    net.train()
    for _ in range(epochs):
        for rows in torch.randperm(len(x), generator=rng)[: len(x) // size * size].split(size):
            batch = augment(x[rows], rng) if augmented else x[rows]
            batch = batch.contiguous(memory_format=torch.channels_last)
            loss = nn.functional.cross_entropy(net(batch), t[rows])
            opt.zero_grad()
            loss.backward()
            opt.step()
            plan.step()
    net.eval()
    with torch.inference_mode():
        return torch.cat([net(b).argmax(1) for b in scale(Xt).split(256)]).numpy()


def job(name: str, model: str) -> list[dict]:
    task, size, seed = name.split("#")
    X, y = pixels(task)
    a, b = split(y, int(size), int(seed))
    if model in PRETRAINED:
        X = features(task, model)
    k, start = int(y.max()) + 1, time.perf_counter()
    if model == "dummy":
        pred = np.full(len(b), np.bincount(y[a]).argmax())
    elif model.startswith("cnn"):
        pred = cnn(X[a], y[a], X[b], k, int(seed), model == "cnn")
    else:
        flat = X.reshape(len(X), -1).astype(np.float32)
        if model == "xgboost":
            fitted = xgboost.XGBClassifier(
                n_estimators=300, learning_rate=0.1, subsample=0.8, colsample_bytree=0.3,
                n_jobs=THREADS, random_state=int(seed)
            ).fit(flat[a], y[a])  # fmt: skip
        else:
            steps = [StandardScaler()]
            if model == "linear":  # raw pixels: thousands of columns that say almost the same
                steps.append(PCA(min(200, len(a) - 1), random_state=int(seed)))
            tidy = make_pipeline(*steps).fit(flat[a])
            fitted = make_pipeline(tidy, linear(tidy.transform(flat[a]), y[a], int(seed)))
        pred = fitted.predict(flat[b])
    info = dict(task=task, rows=int(size), used=len(a), seed=int(seed), classes=k)
    return [
        dict(
            job=name,
            model=model,
            variant="default",
            info=info,
            metrics=metrics(y[b], pred, time.perf_counter() - start),
        )
    ]


def plan() -> list[tuple[str, str]]:
    return [(f"{t}#{s}#{r}", m) for s in SIZES for r in range(3 if s <= 500 else 2) for t in TASKS for m in MODELS]
