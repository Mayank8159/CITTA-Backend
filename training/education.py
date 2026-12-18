import numpy as np


def vanilla(x, target, w, u):
    """Single sequence, tanh recurrence, half squared loss. Matrices use column vectors."""
    h = [np.zeros(len(u))]
    for row in x:
        h.append(np.tanh(w @ row + u @ h[-1]))
    dw, du = np.zeros_like(w), np.zeros_like(u)
    future = np.zeros_like(h[0])
    for i in reversed(range(len(x))):
        delta = (h[i + 1] - target[i] + future) * (1 - h[i + 1] ** 2)
        dw += np.outer(delta, x[i])
        du += np.outer(delta, h[i])
        future = u.T @ delta
    return 0.5 * np.square(np.array(h[1:]) - target).sum(), dw, du


def xor(steps=2000):
    rng = np.random.default_rng(17)
    x = np.array([[0, 0, 1], [0, 1, 1], [1, 0, 1], [1, 1, 1]])
    y = np.array([[0], [1], [1], [0]])
    w = rng.normal(size=(3, 8))
    v = rng.normal(size=(8, 1))
    for _ in range(steps):
        h = np.tanh(x @ w)
        pred = 1 / (1 + np.exp(-h @ v))
        error = pred - y
        w -= 0.1 * x.T @ ((error @ v.T) * (1 - h * h))
        v -= 0.1 * h.T @ error
    return pred
