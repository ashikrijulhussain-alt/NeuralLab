import numpy as np
import pytest

from neurallab.activations import activate, sigmoid


def test_sigmoid_values_and_stability():
    values = sigmoid(np.array([-1000.0, 0.0, 1000.0]))
    assert np.all(np.isfinite(values))
    assert values[0] == pytest.approx(0.0)
    assert values[1] == pytest.approx(0.5)
    assert values[2] == pytest.approx(1.0)


def test_unknown_activation_raises():
    with pytest.raises(ValueError):
        activate("unknown", np.array([0.0]))
