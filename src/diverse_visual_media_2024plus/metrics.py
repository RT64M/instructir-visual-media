"""Paired uncertainty estimation for the study."""

from __future__ import annotations

import numpy as np


def paired_bootstrap(before: np.ndarray, after: np.ndarray, *, seed: int, samples: int = 5000) -> tuple[float, float, float]:
    before = np.asarray(before, dtype=float)
    after = np.asarray(after, dtype=float)
    if before.shape != after.shape or before.ndim != 1:
        raise ValueError("paired arrays must be one-dimensional with identical shape")
    delta = after - before
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(delta), size=(samples, len(delta)))
    distribution = delta[indices].mean(axis=1)
    return float(delta.mean()), float(np.quantile(distribution, 0.025)), float(np.quantile(distribution, 0.975))
