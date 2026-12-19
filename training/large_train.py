"""Resumable local Large training. No pretrained parameters or external data."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from backend.app.large import ANCHORS, LargeEngine
from backend.app.model import profiles
from training.cli import digest, save, tokenizer
from training.large_data import lessons

SEED = 115


def fit(out, epochs, resume=False, device="cpu", batch=12, threads=3):
    if min(batch, epochs, threads) < 1:
        raise ValueError("Use positive counts")
    torch.set_num_threads(threads)
    torch.manual_seed(SEED)
    data = list(lessons())
    samples = [
        dict(q=q, a=text, split="train")
        for _, qs, replies in data
        for q in qs
        for text in replies
    ]
    fingerprint = hashlib.sha256(
        json.dumps(data, ensure_ascii=False).encode()
    ).hexdigest()
    out.mkdir(parents=True, exist_ok=resume)
    if not resume:
        tok = tokenizer(samples, profiles["large"][0])
        tok.save(str(out / "tokenizer.json"))
    tok = Tokenizer.from_file(str(out / "tokenizer.json"))
    token_hash = digest(out / "tokenizer.json")
    model = LargeEngine(len(data)).to(device)
    model.eval()  # Disable dropout on the small, synthetic curriculum.
    control = [model.plan.weight, model.affect_projection.weight]
    opt = torch.optim.AdamW(
        [
            dict(
                params=[
                    p for p in model.parameters() if all(p is not c for c in control)
                ],
                lr=0.00032,
            ),
            dict(params=control, lr=0.032),
        ],
        weight_decay=0.001,
        foreach=False,
    )
    history = []
    latest = out / "latest.pt"
    if resume:
        # The optimizer retains the state tensors. A memory-mapped optimizer
        # would keep latest.pt open when replacing it on Windows.
        checkpoint = torch.load(latest, map_location="cpu", weights_only=True)
        if (checkpoint["dataset"], checkpoint["tokenizer"], checkpoint["batch"]) != (
            fingerprint,
            token_hash,
            batch,
        ):
            raise ValueError("Incompatible resume inputs")
        history = checkpoint["history"]
        model.load_state_dict(checkpoint["weights"])
        opt.load_state_dict(checkpoint["optimizer"])
        torch.set_rng_state(checkpoint["rng"])
        del checkpoint

    def encode(s):
        return [1] + tok.encode(s.lower()).ids + [4]

    def pad(rows):
        return pad_sequence(
            [torch.tensor(row, device=device, dtype=torch.long) for row in rows],
            batch_first=True,
        )

    targets = [tok.encode(a).ids + [2] for _, _, replies in data for a in replies]
    y = pad(targets)
    inputs = F.pad(y[:, :-1], (1, 0), value=4)
    memories = pad(
        [
            encode(replies[0]) if j == 3 else [0]
            for _, _, replies in data
            for j in range(4)
        ]
    )
    contexts = [
        pad(
            [
                encode(qs[k] if j != 3 else "tell me more")
                for _, qs, _ in data
                for j in range(4)
            ]
        )
        for k in range(4)
    ]
    count = sum(p.numel() for p in model.parameters())
    print(
        "parameters", count, "vocab", tok.get_vocab_size(), "shape", y.shape, flush=True
    )
    for epoch in range(len(history) + 1, epochs + 1):
        correct = 0
        total = 0.0
        for group in torch.randperm(len(targets)).split(batch):
            ids = group.to(device)
            old = torch.rand(len(group), 6).to(device)
            h0 = 0.1 * torch.randn(len(group), 128).to(device)
            c, h, e, u, i, policy, f = model.step(
                ids, contexts[epoch % 4][ids], memories[ids], old, h0, 0.65
            )
            x = inputs[ids]
            h = (
                model.emb(x)
                + model.pos(torch.arange(x.size(1), device=device))
                + c[:, None]
            )
            for layer in list(model.decoder.children())[:-1]:
                h = layer(h)
            head = model.decoder[-1]
            v = tok.get_vocab_size()
            logits = F.linear(h, head.weight[:v], head.bias[:v])
            labels = y[ids]
            loss = F.cross_entropy(
                logits.flatten(0, 1), labels.flatten(), ignore_index=0
            ) + 0.35 * F.cross_entropy(logits[:, 0], labels[:, 0])
            policy_target = torch.tensor([2, 0, 3, 2], device=device)[ids % 4]
            loss = (
                loss
                + 0.08 * F.cross_entropy(policy, policy_target)
                + 0.04 * F.mse_loss(e, torch.tensor(ANCHORS, device=device)[ids % 4])
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1, error_if_nonfinite=True
            )
            opt.step()
            total += loss.item() * len(group)
            correct += (
                ((logits.argmax(-1) == labels) | labels.eq(0)).all(1).sum().item()
            )
        history.append(
            dict(epoch=epoch, loss=total / len(targets), teacher_forced_exact=correct)
        )
        print(epoch, round(history[-1]["loss"], 5), correct, flush=True)
        if epoch % 10 == 0 or epoch == epochs or correct == len(targets):
            opt.zero_grad(set_to_none=True)
            save(
                dict(
                    dataset=fingerprint,
                    tokenizer=token_hash,
                    weights=model.state_dict(),
                    optimizer=opt.state_dict(),
                    rng=torch.get_rng_state(),
                    history=history,
                    batch=batch,
                ),
                latest,
            )
            meta = dict(
                name="citta-large-v1",
                config=dict(profile="large", cell="GRU", mode="D", encoded_prompt=True),
                tokenizer=token_hash,
                dataset=fingerprint,
                seed=SEED,
                parameters=count,
                vocabulary=v,
                topics=len(data),
                targets=len(targets),
                epochs=epoch,
                decode_limit=y.size(1) + 2,
            )
            save(
                dict(
                    **meta,
                    weights=model.state_dict(),
                    questions=[(topic, qs) for topic, qs, _ in data],
                    expected=[
                        hashlib.sha256(bytes(json.dumps(t[:-1]), "ascii")).hexdigest()
                        for t in targets
                    ],
                ),
                out / "core.pt",
            )
            (out / "manifest.json").write_text(
                json.dumps(
                    dict(
                        **meta,
                        source="training/large_data.py",
                        license="Original project examples",
                        history=history,
                        synthetic=True,
                        core_sha256=digest(out / "core.pt"),
                    ),
                    indent=2,
                )
            )
            if epoch >= 4 and all(
                x["teacher_forced_exact"] == len(targets) for x in history[-3:]
            ):
                break


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=55)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--resume", action="store_true")
    fit(**vars(p.parse_args()))
