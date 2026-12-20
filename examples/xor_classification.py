"""Train a small MLP on a reproducible XOR dataset."""

from neurallab.datasets import make_xor
from neurallab.models import MLPClassifier


def main() -> None:
    X, y = make_xor(n_samples=800, noise=0.05, random_state=7)
    model = MLPClassifier(
        layer_sizes=(2, 8, 1),
        activations=("tanh", "sigmoid"),
        learning_rate=0.5,
        epochs=1200,
        batch_size=32,
        random_state=7,
    )
    history = model.fit(X, y)
    print(f"Final loss: {history['loss'][-1]:.6f}")
    print(f"Training accuracy: {model.score(X, y):.3f}")


if __name__ == "__main__":
    main()
