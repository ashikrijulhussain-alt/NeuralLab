"""Finite-difference gradient checking utilities."""

from __future__ import annotations

import numpy as np


def numerical_gradient(
    function,
    parameters: np.ndarray,
    epsilon: float = 1e-5,
) -> np.ndarray:
    """Estimate a gradient using central finite differences."""
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    params = np.asarray(parameters, dtype=float)
    grad = np.zeros_like(params)
    for index in np.ndindex(params.shape):
        plus = params.copy()
        minus = params.copy()
        plus[index] += epsilon
        minus[index] -= epsilon
        grad[index] = (function(plus) - function(minus)) / (2.0 * epsilon)
    return grad


def relative_error(analytic: np.ndarray, numeric: np.ndarray) -> float:
    """Return a scale-aware relative gradient discrepancy."""
    a = np.asarray(analytic, dtype=float)
    n = np.asarray(numeric, dtype=float)
    if a.shape != n.shape:
        raise ValueError("gradient arrays must have the same shape")
    denominator = max(1e-12, float(np.linalg.norm(a) + np.linalg.norm(n)))
    return float(np.linalg.norm(a - n) / denominator)
