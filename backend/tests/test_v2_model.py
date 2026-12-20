import pytest
import torch

from backend.app.v2_model import LARGE_V2, Config, Decoder, budget


def test_budget():
    with torch.device("meta"):
        model = Decoder(LARGE_V2)
        assert budget(model) == Config(context=2048).count() == 100_000_000
        with pytest.raises(ValueError):
            Config(ff=2048)
        with pytest.raises(ValueError):
            budget(model, torch.nn.Linear(1, 1))
        with pytest.raises(ValueError):
            Config(layers=14)


def test_cache_masks_and_gradients():
    torch.set_num_threads(2)
    m = Decoder(LARGE_V2).eval()
    ids = torch.arange(6)[None]
    scores, _ = m(ids)
    cache = {}
    a, _ = m(ids[:, :4], cache=cache)
    torch.testing.assert_close(a, scores[:, :4])
    for i in (4, 5):
        z, _ = m(ids[:, i : i + 1], cache=cache)
        torch.testing.assert_close(z[:, 0], scores[:, i])
    assert next(iter(cache.values()))[0].shape == (1, 2, 6, 80)
    valid = ids != 3
    changed = ids.clone()
    changed[:, 3] = 31
    torch.testing.assert_close(
        m(ids, valid=valid)[0][:, -1], m(changed, valid=valid)[0][:, -1]
    )
    del a, z, scores, cache
    lm, emotion = m.train()(ids, recompute=True)
    (lm.mean() + emotion.mean()).backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()
    )
