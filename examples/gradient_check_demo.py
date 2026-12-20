"""Demonstrate central finite-difference gradient checking."""

import numpy as np

from neurallab.gradcheck import numerical_gradient, relative_error


def objective(theta: np.ndarray) -> float:
    return float(3 * theta[0] ** 2 + 2 * theta[0] * theta[1] + 5 * theta[1] ** 2)


def main() -> None:
    point = np.array([1.5, -0.5])
    analytic = np.array([6 * point[0] + 2 * point[1], 2 * point[0] + 10 * point[1]])
    numeric = numerical_gradient(objective, point)
    print("Analytic:", analytic)
    print("Numeric: ", numeric)
    print("Relative error:", relative_error(analytic, numeric))


if __name__ == "__main__":
    main()
