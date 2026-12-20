# Mathematical foundations

## 1. Dense layer

For a batch represented by a matrix X, a dense layer computes

```
Z = XW + b
A = phi(Z)
```

Here W is the weight matrix, b is the bias row vector, and phi is an element-wise activation function.

## 2. Sigmoid output

For binary classification, the output probability is

```
sigmoid(z) = 1 / (1 + exp(-z))
```

The implementation uses a numerically stable form to avoid overflow for large-magnitude inputs.

## 3. Binary cross-entropy

For targets y and predicted probabilities p,

```
L = -mean(y log(p) + (1-y) log(1-p))
```

Predicted probabilities are clipped only for safe logarithm evaluation.

## 4. Backpropagation

For a sigmoid output layer paired with binary cross-entropy, the derivative with respect to the output pre-activation simplifies to

```
delta_output = (prediction - target) / batch_size
```

For earlier layers,

```
delta_l = (delta_(l+1) W_(l+1).T) elementwise-multiplied by phi'(Z_l)
```

The parameter gradients are

```
dW_l = A_(l-1).T delta_l + lambda W_l
db_l = sum(delta_l, axis=0)
```

The lambda term is the gradient of the L2 penalty used by this implementation.

## 5. Gradient checking

Central finite differences approximate a partial derivative:

```
df/dtheta_i ~= (f(theta + epsilon e_i) - f(theta - epsilon e_i)) / (2 epsilon)
```

Gradient checking is a diagnostic for small deterministic examples. It is not a replacement for mathematical derivation or comprehensive testing.

## Scope note

The code currently implements dense feed-forward binary classification. It is not a general-purpose autodifferentiation engine.
