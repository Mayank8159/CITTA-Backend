"""Continue a routed Small export on subject-specific follow-ups and replay."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import torch
from tokenizers import Tokenizer

from backend.app.followups import example_prompt
from backend.app.model import MindMomentEngine
from training.alternatives import EXAMPLES
from training.cli import digest, save
from training.episodes import FACTS, NAMES, target
from training.multiturn import loss, replay, tensors


def sequences(split):
    offsets = {"train": range(1, 10), "validation": [10], "test": [11]}
    for i, (topic, *_) in enumerate(NAMES):
        anchor = FACTS[topic][4]
        for offset in offsets[split]:
            prior = NAMES[(i + offset) % len(NAMES)][0]
            first = target(prior, FACTS[prior][4 + offset % 6], "opening")
            second = target(topic, FACTS[topic][4 + offset % 6], "switch")
            turns = [
                dict(first, model_prompt=FACTS[prior][4]),
                dict(second, model_prompt=anchor),
            ]
            for n, q in enumerate(
                ("give me an example", "give me another example", "tell me more")
            ):
                turn = target(topic, q, "example")
                if n:
                    turn["a"] = EXAMPLES[topic][n - 1]
                turns.append(dict(turn, model_prompt=example_prompt(anchor, n)))
            yield dict(group=f"{prior}/{topic}", turns=turns)


def train(base, out, steps):
    torch.manual_seed(17)
    torch.set_num_threads(3)
    parent = digest(base / "model.pt")
    if parent != (base / "sha256").read_text().strip():
        raise ValueError("Parent checksum mismatch")
    state = torch.load(base / "model.pt", map_location="cpu", weights_only=True)
    if (
        not state.get("router")
        or state["config"]["profile"] != "small"
        or digest(base / "tokenizer.json") != state["tokenizer"]
        or not state.get("focused")
    ):
        raise ValueError("Expected a routed, focused Small export")
    if steps < 1:
        raise ValueError("Expected a positive step count")
    model = MindMomentEngine(**state["config"])
    model.load_state_dict(state["weights"])
    tok = Tokenizer.from_file(str(base / "tokenizer.json"))
    rows = {s: list(sequences(s)) for s in ("train", "validation")}
    rows["replay"] = replay()
    batches = {s: tensors(r, model, tok, True) for s, r in rows.items()}
    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(base / "tokenizer.json", out / "tokenizer.json")
    corpus = json.dumps(rows, sort_keys=True).encode()
    (out / "data.json").write_bytes(corpus)
    data = hashlib.sha256(corpus).hexdigest()
    manifest = dict(
        name="small-examples-v1",
        synthetic=True,
        seed=17,
        parent=parent,
        sha256=data,
        counts={k: len(v) for k, v in rows.items()},
        source="training/diversity.py",
        license="original project examples only",
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    opt = torch.optim.AdamW(model.parameters(), lr=0.00045)
    best = float("inf")
    for step in range(1, steps + 1):
        model.train()
        batch = batches["replay" if step % 3 == 0 else "train"]
        ids = torch.randint(len(batch[0]), (8,))
        opt.zero_grad()
        lm, aux = loss(model, [x[ids] for x in batch])
        (lm + 0.25 * aux).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        if step % 25 == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                val = loss(model, batches["validation"])[0].item()
            metrics = dict(
                step=step, loss=val, split="validation", train_loss=lm.item()
            )
            print(metrics, flush=True)
            with (out / "metrics.jsonl").open("a") as f:
                print(json.dumps(metrics), file=f)
            if val < best:
                best = val
                state.update(
                    weights=model.state_dict(),
                    metrics=metrics,
                    step=step,
                    data=data,
                    parent=parent,
                    example_topics=list(EXAMPLES),
                )
                save(state, out / "model.pt")
                (out / "sha256").write_text(digest(out / "model.pt"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, default=Path("runs/semantic/small"))
    p.add_argument("--out", type=Path, default=Path("runs/diversity"))
    p.add_argument("--steps", type=int, default=400)
    train(**vars(p.parse_args()))
