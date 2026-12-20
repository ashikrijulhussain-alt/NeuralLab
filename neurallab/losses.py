"""Loss functions for neural-network training."""

from __future__ import annotations

import numpy as np


def binary_cross_entropy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean binary cross-entropy with probability clipping."""
    eps = 1e-12
    p = np.clip(np.asarray(y_pred, dtype=float), eps, 1.0 - eps)
    y = np.asarray(y_true, dtype=float)
    if y.shape != p.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    if y.shape != p.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    return float(np.mean(np.square(y - p)))
