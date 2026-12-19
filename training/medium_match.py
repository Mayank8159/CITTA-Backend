"""Add a sparse topic classifier to a local Medium checkpoint."""

import argparse
import json
from pathlib import Path
from shutil import copyfile

import torch

from backend.app.medium import normalize
from training.cli import digest, save
from training.relevance import fit


def export(base, out):
    checksum = digest(base / "model.pt")
    if checksum != (base / "sha256").read_text().strip():
        raise ValueError("Checkpoint mismatch")
    state = torch.load(base / "model.pt", map_location="cpu", weights_only=True)
    if (
        state["config"]["profile"] != "medium"
        or digest(base / "tokenizer.json") != state["tokenizer"]
    ):
        raise ValueError("Expected Medium and matching tokenizer")
    rows = state["router"]["medium"]
    samples = [
        (normalize(q), str(i))
        for i, (_, prompts, _, _) in enumerate(rows)
        for q in prompts
    ]
    torch.set_num_threads(2)
    matcher = fit(samples, balanced=True)
    matcher.pop("anchors")
    state["router"]["matcher"] = matcher
    state["matcher_examples"] = len(samples)
    state["matcher_parent"] = checksum
    out.mkdir(parents=True, exist_ok=False)
    copyfile(base / "tokenizer.json", out / "tokenizer.json")
    save(state, out / "model.pt")
    (out / "sha256").write_text(digest(out / "model.pt"))
    manifest = json.loads((base / "manifest.json").read_text())
    manifest.update(matcher_examples=len(samples), matcher_parent=checksum)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(len(samples), digest(out / "model.pt")[:16])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    export(**vars(p.parse_args()))
