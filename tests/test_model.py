import numpy as np
import pytest

from neurallab.datasets import make_xor
from neurallab.models import MLPClassifier


def test_forward_output_shape_and_probability_range():
    model = MLPClassifier(layer_sizes=(2, 5, 1), random_state=2)
    probabilities = model.predict_proba(np.zeros((7, 2)))
    assert probabilities.shape == (7, 1)
    assert np.all((probabilities >= 0.0) & (probabilities <= 1.0))


def test_xor_training_learns_non_linear_pattern():
    X, y = make_xor(n_samples=500, noise=0.03, random_state=3)
    model = MLPClassifier(
        layer_sizes=(2, 8, 1),
        activations=("tanh", "sigmoid"),
        learning_rate=0.5,
        epochs=900,
        batch_size=32,
        random_state=3,
    )
    model.fit(X, y)
    assert model.score(X, y) > 0.90


def test_invalid_input_shape_raises():
    model = MLPClassifier(layer_sizes=(2, 4, 1))
    with pytest.raises(ValueError):
        model.predict_proba(np.ones((4, 3)))
