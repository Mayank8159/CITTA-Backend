"""Train a small, reproducible Medium pilot on original two-turn episodes."""

import argparse
import json
from pathlib import Path

import torch

from backend.app.model import MindMomentEngine
from training.cli import digest, save, tokenizer
from training.medium_data import cards
from training.medium_expand import expanded, variants
from training.multiturn import loss, tensors


def train(out, steps, expand=False):
    if steps < 1:
        raise ValueError("Positive step budget required")
    torch.manual_seed(17)
    torch.set_num_threads(3)
    config = dict(profile="medium", cell="GRU", mode="D", encoded_prompt=True)
    model = MindMomentEngine(**config)
    rows = list(expanded() if expand else cards())
    episodes = []
    for domain, prompts, answer, detail in rows:
        if expand:
            prompts = list(
                dict.fromkeys(v for q in prompts for v in variants(q, domain))
            )
        for i, prompt in enumerate(prompts):
            support = any(
                x in prompts[0]
                for x in (
                    "sad",
                    "worried",
                    "stressed",
                    "tired",
                    "miss ",
                    "failed",
                    "nervous",
                )
            )
            action = 0 if support else 3 if domain == "chat" else 2
            label = (
                4
                if support
                else 3
                if prompts[0] in {"i am excited", "i passed my exam", "i am good"}
                else 5
                if prompts[0] == "i do not know"
                else 0
            )
            turns = [
                dict(q=prompt, a=answer, label=label, action=action, split="train"),
                dict(
                    q=["tell me more", "go on", "explain further"][i % 3],
                    a=detail,
                    label=0,
                    action=action,
                    split="train",
                ),
            ]
            episodes.append(dict(turns=turns))
    tok = tokenizer([r for ep in episodes for r in ep["turns"]], 8192)
    batch = tensors(episodes, model, tok, focused=True)
    out.mkdir(parents=True, exist_ok=False)
    tok.save(str(out / "tokenizer.json"))
    opt = torch.optim.AdamW(model.parameters(), lr=0.0006)
    losses = []
    for step in range(1, steps + 1):
        ids = torch.randint(len(episodes), (8,))
        opt.zero_grad()
        lm, aux = loss(model, [x[ids] for x in batch])
        (lm + 0.25 * aux).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        losses.append(lm.item())
        if step % 20 == 0 or step == steps:
            print(step, sum(losses[-20:]) / len(losses[-20:]), flush=True)
    info = dict(
        config=config,
        focused=True,
        tokenizer=digest(out / "tokenizer.json"),
        steps=steps,
        expanded=expand,
        metrics=dict(steps=steps, final_batch_loss=losses[-1]),
        episodes=len(episodes),
        cards=len(rows),
        parameters=sum(p.numel() for p in model.parameters()),
        vocabulary=tok.get_vocab_size(),
    )
    save(
        dict(**info, weights=model.state_dict(), router=dict(medium=rows)),
        out / "model.pt",
    )
    (out / "sha256").write_text(digest(out / "model.pt"))
    (out / "manifest.json").write_text(
        json.dumps(dict(**info, training_loss=losses, synthetic=True), indent=2)
    )
    print(info)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=180)
    p.add_argument("--expand", action="store_true")
    train(**vars(p.parse_args()))
