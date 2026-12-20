# Experiment protocol

Use this checklist before interpreting an experiment.

1. State one testable question or hypothesis.
2. Identify the dataset and its generation parameters.
3. Record the architecture, activation functions, loss, optimizer, learning rate, batch size, epochs, and random seed.
4. Separate training and evaluation data when making generalization claims.
5. Run multiple seeds where feasible and report mean and standard deviation.
6. Compare against a clearly described baseline.
7. Track both predictive performance and computational cost.
8. Avoid changing multiple variables at once in controlled comparisons.
9. Report unsuccessful runs and limitations.
10. Do not describe an observed difference as statistically meaningful without suitable analysis.

## Initial research questions

- How does hidden-layer width affect XOR learning under a fixed training budget?
- How sensitive is training to the random initialization seed?
- How do sigmoid, tanh, and ReLU hidden layers differ on controlled datasets?

These are starting questions, not claims of novelty.
