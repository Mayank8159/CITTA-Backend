from pathlib import Path

import numpy as np
import pytest
from tokenizers import Tokenizer

from training.v3.build_data import clean, parallel, split
from training.v3.data import STAGES, audit_tokenizer, prepare, prompt_ids, supervised

ROOT = Path("runs/v3-data")


@pytest.fixture
def tok():
    file = ROOT / "pretraining/tokenizer.json"
    if not file.is_file():
        pytest.skip("Private pilot files absent")
    return Tokenizer.from_file(str(file))


def test_group_split_and_screen():
    rows = list(parallel())
    assert all(
        len({split(row[0]) for row in rows[i : i + 3]}) == 1
        for i in range(0, len(rows), 3)
    )
    assert clean("<p>Study together.</p>") == "Study together."
    assert not clean("Someone@example.com")
    assert not clean("api_key=test-example")
    assert not clean("Text <|assistant|>")


def test_assistant_targets(tok):
    history = [
        dict(role="user", content="First request"),
        dict(role="assistant", content="Old reply"),
        dict(role="user", content="Follow up"),
    ]
    ids = prompt_ids(tok, history)
    row = supervised(tok, [*history, dict(role="assistant", content="नई बात")])
    np.testing.assert_array_equal(row[: len(ids), 0], ids)
    assert not row[: len(ids), 1].any()
    assert row[row[:, 1] == 1, 0].tolist() == tok.encode("नई बात").ids + [2]
    assert not row[row[:, 0] == 0, 1].any()
    with pytest.raises(ValueError):
        prompt_ids(tok, history, 8)
    assert all(
        m["round_trip"] and m["unknown_rate"] == 0
        for m in audit_tokenizer(tok).values()
    )


@pytest.mark.parametrize("stage", STAGES)
def test_pilot_integrity(stage, tok):
    assert prepare(stage, ROOT, tok) == ROOT / stage


def test_corruption_stops_before_use(tmp_path, tok):
    import shutil

    dest = tmp_path / "pretraining"
    shutil.copytree(ROOT / "pretraining", dest)
    (dest / "train.npy").write_bytes(b"interrupted")
    with pytest.raises(ValueError, match="Corrupt shard"):
        prepare("pretraining", tmp_path, tok)
