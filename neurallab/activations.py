"""Activation functions and their derivatives."""

from __future__ import annotations

import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid."""
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    positive = z >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-z[positive]))
    exp_z = np.exp(z[~positive])
    out[~positive] = exp_z / (1.0 + exp_z)
    return out


def sigmoid_derivative_from_output(a: np.ndarray) -> np.ndarray:
    return a * (1.0 - a)


def relu(z: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, z)


def relu_derivative(z: np.ndarray) -> np.ndarray:
    return (z > 0.0).astype(float)


def tanh(z: np.ndarray) -> np.ndarray:
    return np.tanh(z)


def tanh_derivative_from_output(a: np.ndarray) -> np.ndarray:
    return 1.0 - np.square(a)


ACTIVATIONS = {
    "sigmoid": sigmoid,
    "relu": relu,
    "tanh": tanh,
}


def activate(name: str, z: np.ndarray) -> np.ndarray:
    try:
        return ACTIVATIONS[name](z)
    except KeyError as exc:
        raise ValueError(f"Unsupported activation: {name}") from exc


def derivative(name: str, z: np.ndarray, a: np.ndarray) -> np.ndarray:
    if name == "sigmoid":
        return sigmoid_derivative_from_output(a)
    if name == "relu":
        return relu_derivative(z)
    if name == "tanh":
        return tanh_derivative_from_output(a)
    raise ValueError(f"Unsupported activation: {name}")
