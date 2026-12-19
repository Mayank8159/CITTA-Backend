"""Attach numeric feature guards for the learned classifier, without reply text."""

import argparse
import json
from pathlib import Path
from shutil import copyfile

import torch

from backend.app.medium import FUNCTION, QUESTIONS, normalize
from backend.app.relevance import words
from training.cli import digest, save


def export(base, parent, out):
    state = torch.load(base / "model.pt", weights_only=True, map_location="cpu")
    if (
        digest(base / "model.pt") != (base / "sha256").read_text().strip()
        or digest(parent / "model.pt") != state["parent"]
        or digest(base / "tokenizer.json") != state["tokenizer"]
    ):
        raise ValueError("Bundle mismatch")
    rows = torch.load(parent / "model.pt", weights_only=True, map_location="cpu")[
        "router"
    ]["medium"]
    router = state["router"]
    if set(router) != {"codes", "matcher"} or len(rows) * 2 != len(router["codes"]):
        raise ValueError("Unexpected routing state")
    vocab = router["matcher"]["vocab"]
    router.update(allowed=[], required=[], domains=[])
    for domain, prompts, _, _ in rows:
        tokens = [set(words(normalize(p))) for p in prompts]
        router["domains"].append(domain)
        router["allowed"].append(sorted({vocab[t] for group in tokens for t in group}))
        router["required"].append(
            [sorted(vocab[t] for t in group - FUNCTION - QUESTIONS) for group in tokens]
        )
    out.mkdir(parents=True, exist_ok=False)
    copyfile(base / "tokenizer.json", out / "tokenizer.json")
    save(state, out / "model.pt")
    (out / "sha256").write_text(digest(out / "model.pt"))
    manifest = json.loads((base / "manifest.json").read_text())
    manifest.update(answer_table=False, decoder_checkpoint=digest(base / "model.pt"))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(digest(out / "model.pt")[:16])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("base", "parent", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    export(**vars(p.parse_args()))
