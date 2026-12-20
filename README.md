# NeuralLab

**A NumPy-first laboratory for studying the mathematics of neural networks.**

NeuralLab is an educational and experimental Python project. It implements a small multilayer perceptron from first principles so that learners can inspect forward propagation, loss calculation, backpropagation, and gradient-based learning.

> Research integrity: NeuralLab currently implements established methods. It does not claim a novel architecture or optimization algorithm. Research claims require a clearly stated hypothesis, reproducible experiments, comparisons, and evidence.

## Features

- Dense neural-network layers implemented with NumPy.
- ReLU, sigmoid, and tanh activation functions.
- Binary cross-entropy and mean-squared-error losses.
- Backpropagation for a multilayer perceptron.
- Mini-batch gradient descent with configurable learning rate and L2 regularization.
- Training history, prediction, and accuracy utilities.
- Finite-difference gradient checking.
- Reproducible synthetic datasets and runnable examples.
- Unit tests and GitHub Actions workflow.

## Requirements

- Python 3.10+
- NumPy 1.24+
- pytest 7+ for development

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

## Quick start

```python
from neurallab.datasets import make_xor
from neurallab.models import MLPClassifier

X, y = make_xor(n_samples=800, noise=0.08, random_state=7)
model = MLPClassifier(
    layer_sizes=(2, 8, 1),
    activations=("tanh", "sigmoid"),
    learning_rate=0.5,
    epochs=1200,
    batch_size=32,
    random_state=7,
)
history = model.fit(X, y)
print("Accuracy:", model.score(X, y))
print("Final loss:", history["loss"][-1])
```

## Project layout

- `neurallab/activations.py` — activation functions and derivatives.
- `neurallab/losses.py` — loss functions.
- `neurallab/models/mlp.py` — multilayer perceptron and backpropagation.
- `neurallab/gradcheck.py` — numerical gradient checking.
- `neurallab/datasets.py` — reproducible toy datasets.
- `examples/` — runnable learning examples.
- `tests/` — correctness and regression tests.
- `docs/` — mathematical explanations and experiment protocol.

## Reproducibility

Set `random_state` to make parameter initialization and dataset generation repeatable. Record the architecture, activation functions, learning rate, batch size, epoch count, random seed, and software versions when reporting experiments.

## Scope and limitations

NeuralLab is a compact learning framework, not a production deep-learning library. It currently supports dense feed-forward networks and binary classification. It does not include GPU execution, automatic differentiation, convolutional layers, sequence models, or large-scale dataset pipelines.

## License

MIT. See [LICENSE](LICENSE).
