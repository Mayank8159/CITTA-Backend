"""Fit topic and elaboration vectors for Medium's autoregressive decoder."""

import argparse
import json
from pathlib import Path
from shutil import copyfile

import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

from backend.app.model import MindMomentEngine
from training.cli import digest, save
from training.medium_depth import extensions

PARENT = "a9432c866622124cbb235bd82fe756b0c29f2025ebe2e403458bd43556abcc13"


def train(base, out, epochs, depth=False, india=False):
    if digest(base / "model.pt") != PARENT or epochs < 1:
        raise ValueError("Expected Medium v4 and positive epochs")
    torch.manual_seed(37)
    torch.set_num_threads(3)
    state = torch.load(base / "model.pt", weights_only=True, map_location="cpu")
    if digest(base / "tokenizer.json") != state["tokenizer"]:
        raise ValueError("Tokenizer mismatch")
    tok = Tokenizer.from_file(str(base / "tokenizer.json"))
    model = MindMomentEngine(**state["config"])
    model.load_state_dict(state["weights"])
    rows = state["router"].pop("medium")
    if india:
        from training.medium_india import india_rows

        if not depth:
            raise ValueError("India training requires depth replay")
        rows.extend(india_rows())
        state.update(india_lessons=True, decode_limit=48)
    targets = [tok.encode(text).ids + [2] for row in rows for text in row[2:]]
    if depth:
        extra = {}
        for topic, replies in extensions():
            if topic in extra or not 0 <= topic < len(rows) or len(replies) != 3:
                raise ValueError("Invalid additional turns")
            extra[topic] = len(targets)
            for text in replies:
                ids = tok.encode(text).ids + [2]
                if len(ids) > 32:
                    raise ValueError(text)
                targets.append(ids)
        state["router"]["extra"] = extra
    if max(map(len, targets)) > state.get("decode_limit", 32):
        raise ValueError("Target too long")
    # Balanced batches expose every topic and each follow-up once per epoch.
    codes = torch.nn.Parameter(
        torch.randn(len(targets), model.emb.embedding_dim) * 0.32
    )
    opt = torch.optim.AdamW(
        [
            dict(params=[codes], lr=0.035),
            dict(params=model.decoder.parameters(), lr=0.00016),
        ],
        weight_decay=0.001,
    )
    for p in model.parameters():
        p.requires_grad_(False)
    model.decoder.requires_grad_(True)
    model.eval()
    out.mkdir(parents=True, exist_ok=False)
    copyfile(base / "tokenizer.json", out / "tokenizer.json")
    v = tok.get_vocab_size()
    losses = []
    for epoch in range(epochs):
        total = 0
        for ids in torch.randperm(len(targets)).split(16):
            y = torch.nn.utils.rnn.pad_sequence(
                [torch.tensor(targets[i]) for i in ids], batch_first=True
            )
            x = F.pad(y[:, :-1], (1, 0), value=4)
            h = model.emb(x) + model.pos(torch.arange(x.size(1))) + codes[ids, None, :]
            for layer in list(model.decoder.children())[:-1]:
                h = layer(h)
            head = model.decoder[-1]
            logits = F.linear(h[y != 0], head.weight[:v], head.bias[:v])
            losses_per_token = F.cross_entropy(logits, y[y != 0], reduction="none")
            loss = losses_per_token.mean() + F.cross_entropy(
                logits[(y != 0).sum(1).cumsum(0) - (y != 0).sum(1)], y[:, 0]
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.decoder.parameters(), 1, error_if_nonfinite=True
            )
            opt.step()
            total += float(loss.detach()) * len(ids)
        losses.append(total / len(targets))
        print(epoch + 1, losses[-1], flush=True)
        if (epoch + 1) % 6 == 0 or epoch + 1 == epochs:
            state["router"]["codes"] = codes.detach()
            state.update(
                weights=model.state_dict(),
                parent=PARENT,
                steps=(epoch + 1) * ((len(targets) + 15) // 16),
                metrics=dict(epochs=epoch + 1, loss=losses[-1]),
                episodes=len(rows),
                cards=len(rows),
                generation="topic-v1",
            )
            save(state, out / "model.pt")
            (out / "sha256").write_text(digest(out / "model.pt"))
            manifest = {
                k: v for k, v in state.items() if k not in ("router", "weights")
            }
            manifest.update(loss_history=losses, code_parameters=codes.numel())
            (out / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=18)
    p.add_argument("--depth", action="store_true")
    p.add_argument("--india", action="store_true")
    train(**vars(p.parse_args()))
