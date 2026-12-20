import numpy as np
import torch

from training.v2_train import batch, continuation_rate, restore, save


def test_continuation_schedule():
    rates = [
        continuation_rate(62 + i, 1_000_000 + 16384 * i, 3e-4, 10)
        for i in range(550)
    ]
    assert np.isclose(rates[0], 3e-5)
    assert all(0 < rate <= 3e-4 for rate in rates)
    assert np.all(np.diff(rates[:10]) > 0)
    assert np.all(np.diff(rates[9:]) < 0)
    assert continuation_rate(612, 10_000_000, 3e-4, 10) == 0


def test_fifty_million_schedule():
    def rate(step, count):
        return continuation_rate(step, count, 3e-4, 10, 50_000_000)

    assert np.isclose(rate(612, 10_000_000), 3e-5)
    assert 0.00029 < rate(621, 10_147_456) < 0.0003
    # A midpoint restore must stay on the same decay curve.
    assert np.isclose(rate(1833, 30_000_000), 0.00015)
    assert rate(3054, 50_000_000) == 0


def test_interruption(tmp_path):
    # Exercise the checkpoint envelope without constructing a second model.
    state = dict(step=1, best=1, processed=512, rng=torch.get_rng_state())
    save(tmp_path, state, None)
    (tmp_path / "v2-step-000000000002.pt").write_bytes(b"partial")
    (tmp_path / "v2-step-000000000003.tmp").write_bytes(b"partial")
    s = restore(tmp_path)
    assert s["step"] == 1 and torch.equal(s["rng"], state["rng"])
    data = np.array([[1, 0, 0], [2, 1, 0], [3, 1, 0]], dtype=np.uint16)
    x, y, _, _, advance = batch(data, 0, 1, 2, "cpu")
    assert x.tolist() == [[1, 2]] and y.tolist() == [[2, 3]] and advance == 2
