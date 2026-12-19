"""Package the local Large candidate without changing the selected model."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import torch
from tokenizers import Tokenizer
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from backend.app.large import LargeEngine
from training.cli import save
from training.indic_v13 import fit_tone
from training.large_data import TONE_EXAMPLES, lessons
from training.large_index import LICENSE, SHA256, checksum

MEDIUM = "baa38725e7dc197c9ab543461324997682b9e72f8b01e60273140d3278f531f6"


def fit_policy(state, tok):
    """Calibrate the action head on varied prior states with the decoder frozen."""
    torch.set_num_threads(3)
    torch.manual_seed(state["seed"])
    model = LargeEngine(state["topics"]).eval()
    model.load_state_dict(state["weights"])
    data = list(lessons())
    if (
        hashlib.sha256(json.dumps(data, ensure_ascii=False).encode()).hexdigest()
        != state["dataset"]
    ):
        raise ValueError("Unexpected dialogue curriculum")

    def encode(text):
        return torch.tensor([1] + tok.encode(text.lower()).ids + [4])

    with torch.no_grad():
        samples = [
            (
                4 * i + j,
                encode(q if j < 3 else "tell me more"),
                encode(a) if j == 3 else torch.tensor([0]),
            )
            for i, (_, qs, answers) in enumerate(data)
            for q in qs
            for j in range(4)
            for a in (answers[:3] if j == 3 else [""])
        ]
        ids, x, mem = zip(*samples)
        plans = torch.tensor(ids)
        x = pad_sequence(x, batch_first=True)
        mem = pad_sequence(mem, batch_first=True)
        h = []
        for i in range(8):
            old = torch.rand(len(samples), 6)
            prior = (
                0.05 * torch.randn(len(samples), 128)
                if i % 2
                else torch.zeros(len(samples), 128)
            )
            h.append(model.step(plans, x, mem, old, prior, i / 7)[1])
        features = torch.cat(h)
        labels = torch.tensor([2, 0, 3, 2])[plans % 4].repeat(len(h))
    opt = torch.optim.Adam(model.policy.parameters(), lr=0.1)
    for _ in range(400):
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model.policy(features), labels)
        loss.backward()
        opt.step()
    state["weights"] = model.state_dict()
    return dict(
        steps=400,
        training_accuracy=float(
            (model.policy(features).argmax(1) == labels).float().mean()
        ),
    )


def package(core, medium, library, out):
    report = json.loads((core / "manifest.json").read_text())
    index = json.loads((library / "library.json").read_text())
    if (
        checksum(core / "core.pt") != report["core_sha256"]
        or checksum(medium / "model.pt") != MEDIUM
        or index["source_sha256"] != SHA256
        or index["license"] != LICENSE
        or checksum(library / "articles.sqlite") != index["sha256"]
    ):
        raise ValueError("Unexpected input to Large export")
    state = torch.load(core / "core.pt", map_location="cpu", weights_only=True)
    base = torch.load(medium / "model.pt", map_location="cpu", weights_only=True)
    if (
        checksum(core / "tokenizer.json") != state["tokenizer"]
        or checksum(medium / "tokenizer.json") != base["tokenizer"]
        or state["dataset"] != report["dataset"]
        or state["epochs"] != report["history"][-1]["epoch"]
    ):
        raise ValueError("Mismatched checkpoint, tokenizer or training history")
    policy = fit_policy(state, Tokenizer.from_file(str(core / "tokenizer.json")))
    tone = fit_tone(TONE_EXAMPLES)
    state.update(
        tone_examples=tone["examples"],
        metrics=dict(**report["history"][-1], policy=policy),
        core_sha256=report["core_sha256"],
        compatibility_sha256=MEDIUM,
        library=index,
        composition="facts-v1",
        programming=True,
        generation="large-v1",
        experimental=True,
    )
    out.mkdir(parents=True, exist_ok=False)
    meta = {
        k: v for k, v in state.items() if k not in {"weights", "questions", "expected"}
    }
    (out / "manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    state["reply_tone"] = tone
    state["compat"] = (base, (medium / "tokenizer.json").read_text(encoding="utf8"))
    shutil.copyfile(library / "articles.sqlite", out / "articles.sqlite")
    shutil.copyfile(core / "tokenizer.json", out / "tokenizer.json")
    save(state, out / "model.pt")
    version = checksum(out / "model.pt")
    (out / "sha256").write_text(version)
    print("Local Large candidate", version)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("core", "medium", "library", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    package(**vars(parser.parse_args()))
