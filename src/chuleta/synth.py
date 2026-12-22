"""Controlled experiments: change one property of the data at a time and watch who breaks.

The signal is a unit-variance mix of a linear part, smooth bumps and pairwise interactions, so every
level of every factor has the same amount of explainable variance unless the factor is the noise itself.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class World:
    rows: int = 1000
    signal: float = 0.8  # share of the target variance that can be explained at all
    nonlinear: float = 0.5  # 0 = straight lines, 1 = only bumps and steps
    interactions: float = 0.0  # share of the signal that lives in products of two features
    useless: int = 5  # features with no relation to the target
    stretch: float = 0.0  # how far the test data moves out of the training range, in sd
    drift: float = 0.0  # share of the signal that has changed by test time
    positives: float | None = None  # classification with this share of positives; None = regression


FACTORS: dict[str, tuple[str, list]] = {
    "rows": ("Training rows", [50, 150, 500, 1500, 5000]),
    "signal": ("Share of the target that is predictable", [0.1, 0.3, 0.5, 0.8, 0.98]),
    "nonlinear": ("Share of non-linear signal", [0.0, 0.25, 0.5, 0.75, 1.0]),
    "interactions": ("Share of signal in interactions", [0.0, 0.25, 0.5, 0.75, 1.0]),
    "useless": ("Useless features added", [0, 10, 40, 100, 200]),
    "stretch": ("Test data outside the training range (sd)", [0.0, 0.5, 1.0, 2.0, 3.0]),
    "drift": ("Share of the signal that changed", [0.0, 0.15, 0.3, 0.5, 0.8]),
    "positives": ("Share of positives", [0.5, 0.2, 0.1, 0.05, 0.02]),
}
INFORMATIVE = 8


def _signal(X: np.ndarray, rng, world: World) -> np.ndarray:
    """A random function with fixed variance; the reference sample keeps scaling independent of ``X``."""
    weights = rng.normal(size=INFORMATIVE)
    shape = rng.integers(0, 3, INFORMATIVE)
    centre = rng.uniform(-0.8, 0.8, INFORMATIVE)
    signs = rng.choice([-1, 1], INFORMATIVE)
    pairs = [(i, (i + 1) % INFORMATIVE) for i in range(0, INFORMATIVE, 2)]
    reference = np.random.default_rng(0).normal(size=(20_000, INFORMATIVE))

    def parts(Z):
        linear = Z @ weights
        bumps = [np.exp(-2 * (Z - centre) ** 2), (centre < Z).astype(float), np.sin(2 * Z)]
        curved = sum(signs[j] * bumps[shape[j]][:, j] * (2.0 if shape[j] == 0 else 1.0) for j in range(INFORMATIVE))
        crossed = sum(signs[a] * Z[:, a] * Z[:, b] for a, b in pairs)
        return linear, curved, crossed

    out = np.zeros(len(X))
    main = 1 - world.interactions
    shares = (main * (1 - world.nonlinear), main * world.nonlinear, world.interactions)
    for share, ref, here in zip(shares, parts(reference), parts(X), strict=True):
        out += np.sqrt(share) * (here - ref.mean()) / ref.std()
    return out


def sample(world: World, seed: int, test_rows: int = 1500):
    """Returns X_train, y_train, X_test, y_test. The test target is noisy as well, as in real life."""
    rng = np.random.default_rng([seed, 7])
    width = INFORMATIVE + world.useless
    X = rng.normal(size=(world.rows, width))
    T = rng.normal(size=(test_rows, width))
    if world.stretch:
        T[:, :INFORMATIVE] += world.stretch * np.random.default_rng([seed, 9]).choice([-1, 1], INFORMATIVE)
    f = lambda Z, s: _signal(Z[:, :INFORMATIVE], np.random.default_rng([seed, s]), world)  # noqa: E731
    fx, ft = f(X, 1), f(T, 1)
    if world.drift:
        ft = np.sqrt(1 - world.drift) * ft + np.sqrt(world.drift) * f(T, 2)
    noise = np.sqrt(1 / world.signal - 1)
    y, t = fx + noise * rng.normal(size=len(fx)), ft + noise * rng.normal(size=len(ft))
    if world.positives is not None:
        cut = np.quantile(np.concatenate([y, t]), 1 - world.positives)
        y, t = (y > cut).astype(int), (t > cut).astype(int)
    names = [f"x{i:03d}" for i in range(width)]
    return pd.DataFrame(X, columns=names), y, pd.DataFrame(T, columns=names), t


def grid() -> list[tuple[str, float, World]]:
    base = World()
    return [
        (factor, level, replace(base, **{factor: level})) for factor, (_, levels) in FACTORS.items() for level in levels
    ]
