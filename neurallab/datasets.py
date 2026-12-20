"""Small deterministic datasets for experiments."""

from __future__ import annotations

import numpy as np


def make_xor(
    n_samples: int = 400,
    noise: float = 0.05,
    random_state: int | None = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a noisy two-dimensional XOR classification dataset."""
    if n_samples < 4:
        raise ValueError("n_samples must be at least 4")
    if noise < 0:
        raise ValueError("noise must be non-negative")
    rng = np.random.default_rng(random_state)
    X = rng.uniform(-1.0, 1.0, size=(n_samples, 2))
    y = ((X[:, 0] * X[:, 1]) > 0.0).astype(float).reshape(-1, 1)
    X = X + rng.normal(0.0, noise, size=X.shape)
    return X, y


def make_blobs(
    n_samples: int = 400,
    separation: float = 2.0,
    noise: float = 0.5,
    random_state: int | None = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate two Gaussian clusters for binary classification."""
    if n_samples < 2:
        raise ValueError("n_samples must be at least 2")
    if noise < 0:
        raise ValueError("noise must be non-negative")
    rng = np.random.default_rng(random_state)
    n0 = n_samples // 2
    n1 = n_samples - n0
    c0 = np.array([-separation / 2.0, 0.0])
    c1 = np.array([separation / 2.0, 0.0])
    X = np.vstack([
        rng.normal(c0, noise, size=(n0, 2)),
        rng.normal(c1, noise, size=(n1, 2)),
    ])
    y = np.vstack([np.zeros((n0, 1)), np.ones((n1, 1))])
    order = rng.permutation(n_samples)
    return X[order], y[order]
