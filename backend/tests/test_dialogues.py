import json
import sys
from collections import Counter

import torch
from tokenizers import Tokenizer

from backend.app.inference import encode_message
from backend.app.model import MindMomentEngine
from training.cli import main, tokenizer
from training.dialogues import dialogues


def test_dialogue_splits():
    rows = dialogues()
    assert all(r["synthetic"] for r in rows)
    assert len({(r["prior"], r["q"]) for r in rows}) == len(rows)
    assert Counter(r["split"] for r in rows) == {
        "train": 5376,
        "validation": 96,
        "test": 96,
    }
    groups = {}
    prompts = {}
    openings = {r["q"]: r for r in rows if not r["prior"]}
    for r in rows:
        assert prompts.setdefault(r["q"], r["split"]) == r["split"]
        assert groups.setdefault(r["group"], r["split"]) == r["split"]
        if r["prior"]:
            first = openings[r["prior"]]
            assert r["split"] == first["split"]
            assert r["memory"] == first["q"] + " " + first["a"]
    tok = tokenizer(rows, 1024)
    assert all(len(tok.encode(r["a"]).ids) < 32 for r in rows)
    assert all(len(tok.encode(" " + r["q"]).ids) <= 30 for r in rows)


def test_dialogue_training(tmp_path, monkeypatch):
    flags = ["--dialogues", "--root", str(tmp_path)]
    monkeypatch.setattr(
        sys, "argv", ["cli", "joint", *flags, "--steps", "2", "--patience", "1"]
    )
    main()
    folder = tmp_path / "dialogues/nano/D/GRU/17"
    monkeypatch.setattr(
        sys, "argv", ["cli", "export", *flags, "--init", str(folder / "joint.best.pt")]
    )
    main()
    artifact = torch.load(folder / "model.pt", weights_only=True)
    assert (
        json.loads((folder / "manifest.json").read_text())["sha256"] == artifact["data"]
    )
    model = MindMomentEngine(**artifact["config"])
    model.load_state_dict(artifact["weights"])
    tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
    assert model.encoded_prompt
    assert encode_message(model, tok, "I'm   sad!") == encode_message(
        model, tok, "i am sad"
    )
    assert not (tmp_path / "nano").exists()
