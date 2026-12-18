import hashlib
import json

import pytest

from backend.app.calculator import calculate
from training.corpus import CharacterTokenizer, prepare, trajectories


def test_registry(tmp_path):
    raw = tmp_path / "input"
    raw.write_text(
        "".join(
            json.dumps(
                dict(q=q, a="test", stimulus="failure", action="support", split=split)
            )
            + "\n"
            for q, split in zip(
                ["a", "b", "c", "a", "mail@domain"],
                ["train", "validation", "test", "test", "test"],
            )
        )
    )
    entry = dict(
        approved=True,
        license="original",
        restrictions="test",
        version="v1",
        source=str(raw),
        name="test",
        task="chat",
        sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),
    )
    registry = tmp_path / "registry"
    registry.write_text(json.dumps(entry))
    rows, _ = prepare(registry, tmp_path, 10)
    assert len(rows) == 3
    registry.write_text(json.dumps(dict(entry, approved=False)))
    with pytest.raises(ValueError):
        prepare(registry, tmp_path, 10)
    assert list(trajectories()) == list(trajectories())
    t = CharacterTokenizer("चित्त")
    assert t.decode(t.encode("चित्त")) == "चित्त"
    assert calculate("7 * -3") == "Calculator · -21"
    assert calculate("open('bad')") is None
