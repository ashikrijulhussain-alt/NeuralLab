import numpy as np

from neurallab.gradcheck import numerical_gradient, relative_error


def test_central_difference_matches_quadratic_gradient():
    def f(x):
        return float(2 * x[0] ** 2 + 3 * x[0] * x[1] + x[1] ** 2)

    point = np.array([0.4, -0.7])
    analytic = np.array([4 * point[0] + 3 * point[1], 3 * point[0] + 2 * point[1]])
    numeric = numerical_gradient(f, point)
    assert relative_error(analytic, numeric) < 1e-8
