import numpy as np
import pytest

from training.education import vanilla, xor
from training.rl import run


def test_manual():
    x = np.eye(2)
    w = x.copy()
    u = x * 0.5
    _, _, du = vanilla(x, x, w, u)
    eps = 1e-6
    a = u.copy()
    a[1, 0] += eps
    assert (vanilla(x, x, w, a)[0] - vanilla(x, x, w, u)[0]) / eps == pytest.approx(
        du[1, 0], abs=1e-5
    )
    assert list(xor().round().flatten()) == [0, 1, 1, 0]


@pytest.mark.parametrize("method", ["bandit", "q", "dqn"])
def test_policy(method):
    result = run(method, steps=50)
    assert result == run(method, steps=50)
    assert sum(result["distribution"]) == pytest.approx(1)
    assert 0 <= result["mean"] <= 10
