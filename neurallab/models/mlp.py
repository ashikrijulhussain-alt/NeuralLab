"""A small fully connected neural network trained with backpropagation."""

from __future__ import annotations

import numpy as np

from ..activations import activate, derivative
from ..losses import binary_cross_entropy


class MLPClassifier:
    """Multilayer perceptron for binary classification.

    Inputs have shape (n_samples, n_features); targets have shape
    (n_samples,) or (n_samples, 1). The final layer must use sigmoid.
    """

    def __init__(
        self,
        layer_sizes: tuple[int, ...] = (2, 8, 1),
        activations: tuple[str, ...] = ("tanh", "sigmoid"),
        learning_rate: float = 0.1,
        epochs: int = 500,
        batch_size: int = 32,
        l2: float = 0.0,
        random_state: int | None = 0,
    ) -> None:
        if len(layer_sizes) < 2 or any(s <= 0 for s in layer_sizes):
            raise ValueError("layer_sizes must contain at least two positive sizes")
        if len(activations) != len(layer_sizes) - 1:
            raise ValueError("Provide one activation for each layer transition")
        if activations[-1] != "sigmoid":
            raise ValueError("Binary classification requires sigmoid output")
        if learning_rate <= 0 or epochs <= 0 or batch_size <= 0 or l2 < 0:
            raise ValueError("Invalid training hyperparameter")
        self.layer_sizes = tuple(layer_sizes)
        self.activations = tuple(activations)
        self.learning_rate = float(learning_rate)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.l2 = float(l2)
        self.random_state = random_state
        self.weights: list[np.ndarray] = []
        self.biases: list[np.ndarray] = []
        self._initialize()

    def _initialize(self) -> None:
        rng = np.random.default_rng(self.random_state)
        self.weights = []
        self.biases = []
        for fan_in, fan_out, activation in zip(
            self.layer_sizes[:-1], self.layer_sizes[1:], self.activations
        ):
            scale = np.sqrt(2.0 / fan_in) if activation == "relu" else np.sqrt(1.0 / fan_in)
            self.weights.append(rng.normal(0.0, scale, size=(fan_in, fan_out)))
            self.biases.append(np.zeros((1, fan_out), dtype=float))

    def _validate_X(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.layer_sizes[0]:
            raise ValueError("X must be 2D with the configured input feature count")
        if X.shape[0] == 0 or not np.all(np.isfinite(X)):
            raise ValueError("X must be non-empty and finite")
        return X

    @staticmethod
    def _validate_y(y: np.ndarray, n_samples: int) -> np.ndarray:
        y = np.asarray(y, dtype=float).reshape(-1, 1)
        if y.shape[0] != n_samples or not np.all(np.isfinite(y)):
            raise ValueError("y must contain one finite target per sample")
        if np.any((y < 0.0) | (y > 1.0)):
            raise ValueError("Binary targets must be in [0, 1]")
        return y

    def _forward(self, X: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
        activations = [X]
        pre_activations = []
        a = X
        for W, b, name in zip(self.weights, self.biases, self.activations):
            z = a @ W + b
            a = activate(name, z)
            pre_activations.append(z)
            activations.append(a)
        return activations, pre_activations

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = self._validate_X(X)
        activations, _ = self._forward(X)
        return activations[-1]

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be in [0, 1]")
        return (self.predict_proba(X) >= threshold).astype(int)

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        X = self._validate_X(X)
        y = self._validate_y(y, X.shape[0])
        return float(np.mean(self.predict(X) == y))

    def loss(self, X: np.ndarray, y: np.ndarray) -> float:
        X = self._validate_X(X)
        y = self._validate_y(y, X.shape[0])
        prediction = self.predict_proba(X)
        penalty = 0.5 * self.l2 * sum(float(np.sum(W * W)) for W in self.weights)
        return binary_cross_entropy(y, prediction) + penalty

    def _batch_gradients(
        self, X: np.ndarray, y: np.ndarray
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        acts, zs = self._forward(X)
        m = X.shape[0]
        # For sigmoid output + binary cross-entropy, dL/dz = (a - y) / m.
        delta = (acts[-1] - y) / m
        grad_w: list[np.ndarray] = [np.empty_like(W) for W in self.weights]
        grad_b: list[np.ndarray] = [np.empty_like(b) for b in self.biases]
        for layer in reversed(range(len(self.weights))):
            grad_w[layer] = acts[layer].T @ delta + self.l2 * self.weights[layer]
            grad_b[layer] = np.sum(delta, axis=0, keepdims=True)
            if layer > 0:
                delta = (delta @ self.weights[layer].T) * derivative(
                    self.activations[layer - 1], zs[layer - 1], acts[layer]
                )
        return grad_w, grad_b

    def fit(self, X: np.ndarray, y: np.ndarray) -> dict[str, list[float]]:
        X = self._validate_X(X)
        y = self._validate_y(y, X.shape[0])
        rng = np.random.default_rng(self.random_state)
        history = {"loss": [], "accuracy": []}
        for _ in range(self.epochs):
            indices = rng.permutation(X.shape[0])
            for start in range(0, X.shape[0], self.batch_size):
                batch = indices[start : start + self.batch_size]
                grad_w, grad_b = self._batch_gradients(X[batch], y[batch])
                for i in range(len(self.weights)):
                    self.weights[i] -= self.learning_rate * grad_w[i]
                    self.biases[i] -= self.learning_rate * grad_b[i]
            history["loss"].append(self.loss(X, y))
            history["accuracy"].append(self.score(X, y))
        return history
