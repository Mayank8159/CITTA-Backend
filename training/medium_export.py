"""Attach numeric feature guards for the learned classifier, without reply text."""

import argparse
import json
from pathlib import Path
from shutil import copyfile

import torch

from backend.app.medium import FUNCTION, QUESTIONS, normalize
from backend.app.relevance import words
from training.cli import digest, save


def export(base, parent, out, compose=False):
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
    if state.get("india_lessons"):
        from training.medium_india import india_rows

        if not compose or len(rows) != 136:
            raise ValueError("India lessons require the v4 topic order and --compose")
        from backend.app.india import COURSE

        lessons = list(india_rows())
        if [qs[0] for _, qs, _, _ in lessons] != COURSE:
            raise ValueError("Course topic order mismatch")
        rows.extend(lessons)
        state["cards"] = len(rows)
    router = state["router"]
    extra = router.get("extra", {})
    if compose:
        from training.medium_v7 import additional

        if not extra:
            raise ValueError("Expected a depth checkpoint")
        for topic, aliases in additional():
            rows[topic][1].extend(aliases)
        state["composition"] = "facts-v1"
    if extra:
        from training.medium_depth import wording
        from training.relevance import fit

        for topic, aliases in wording():
            rows[topic][1].extend(aliases)
        samples = [
            (normalize(q), str(i))
            for i, (_, prompts, _, _) in enumerate(rows)
            for q in prompts
        ]
        torch.set_num_threads(2)
        router["matcher"] = fit(samples, balanced=True)
        router["matcher"].pop("anchors")
        state["matcher_examples"] = len(samples)
        state.pop("matcher_parent", None)
    if set(router) - {"extra"} != {"codes", "matcher"} or len(rows) * 2 + 3 * len(
        extra
    ) != len(router["codes"]):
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
    manifest["cards"] = len(rows)
    if extra:
        manifest.pop("matcher_parent", None)
        manifest.update(matcher_examples=len(samples), extended_topics=len(extra))
    if compose:
        manifest["composition"] = state["composition"]
    manifest.update(answer_table=False, decoder_checkpoint=digest(base / "model.pt"))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(digest(out / "model.pt")[:16])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("base", "parent", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--compose", action="store_true")
    export(**vars(p.parse_args()))
