"""Continue a Nano or Small dialogue export on complete episodes and short replay batches."""

import argparse
import json
import math
from pathlib import Path

import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

from backend.app.inference import dialogue_input, encode_message
from backend.app.model import MindMomentEngine, keys, presets
from training.cli import digest, save
from training.dialogues import dialogues
from training.episodes import episodes, extra_training


def replay():
    rows = [r for r in dialogues() if r["split"] == "train"]
    first = {r["q"]: r for r in rows if not r["prior"]}
    return [dict(turns=[first[r["prior"]], r]) for r in rows if r["prior"]]


def tensors(rows, model, tok, focused=False):
    # Precompute ranked episodic inputs from past reference turns only.
    columns = [[] for _ in range(5)]
    for episode in rows:
        records = []
        affect = presets["neutral"]
        for turn in episode["turns"]:
            q, a = turn["q"], turn["a"]
            prompt, context = dialogue_input(
                q, records, dict(zip(keys, affect)), focused
            )
            memory = tok.encode(context).ids[: model.limit] if context else [0]
            answer = tok.encode(a).ids + [2]
            if len(answer) > 32:
                raise ValueError("Target exceeds decoding budget")
            for column, value in zip(
                columns,
                [
                    encode_message(model, tok, turn.get("model_prompt", prompt)),
                    memory,
                    answer,
                    turn["label"],
                    turn["action"],
                ],
            ):
                column.append(value)
            affect = [
                0.65 * x + 0.35 * y
                for x, y in zip(affect, presets[list(presets)[turn["label"]]])
            ]
            records.insert(
                0, dict(description=q + " " + a, tags=[keys[affect.index(max(affect))]])
            )

    def pack(col):
        if isinstance(col[0], int):
            return torch.tensor(col).view(len(rows), -1)
        result = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(seq) for seq in col], batch_first=True
        )
        return result.view(len(rows), -1, result.size(-1))

    return tuple(map(pack, columns))


def loss(model, batch):
    q, m, y, label, action = batch
    targets = torch.tensor(list(presets.values()))
    h = torch.zeros(len(q), 128)
    old = targets[0].expand(len(q), 6)
    conditions = []
    aux = []
    for i in range(q.size(1)):
        c, h, e, u, stimulus, policy, tone = model.moment(q[:, i], m[:, i], old, h)
        t = targets[label[:, i]]
        aux.append(
            F.binary_cross_entropy_with_logits(u, t)
            + F.cross_entropy(stimulus, label[:, i])
            + F.cross_entropy(policy, action[:, i])
            + F.mse_loss(e, 0.65 * old.detach() + 0.35 * t)
            + F.mse_loss(tone[:, 0], t[:, 0] - t[:, 1])
        )
        conditions.append(c)
        old = e
    targets_y = y.flatten(0, 1)
    x = F.pad(targets_y[:, :-1], (1, 0), value=4)
    z = model(x, torch.stack(conditions, 1).flatten(0, 1))
    return F.cross_entropy(
        z.flatten(0, 1), targets_y.flatten(), ignore_index=0
    ), torch.stack(aux).mean()


def train(base, out, steps, resume=False, seed=17, focused=False):
    if steps < 1:
        raise ValueError("Positive step count required")
    if out.resolve() == base.resolve():
        raise ValueError("Choose a separate output directory")
    out.mkdir(parents=True, exist_ok=resume)
    torch.manual_seed(seed)
    torch.set_num_threads(3)
    if digest(base / "model.pt") != (base / "sha256").read_text().strip():
        raise ValueError("Base checksum mismatch")
    initial = torch.load(base / "model.pt", weights_only=True, map_location="cpu")
    config = initial["config"]
    if config not in [
        dict(profile=size, mode="D", cell="GRU", encoded_prompt=True)
        for size in ("nano", "small")
    ]:
        raise ValueError("Expected full Nano or Small dialogue export")
    if digest(base / "tokenizer.json") != initial["tokenizer"]:
        raise ValueError("Tokenizer mismatch")
    tok = Tokenizer.from_file(str(base / "tokenizer.json"))
    model = MindMomentEngine(**config)
    model.load_state_dict(initial["weights"])
    opt = torch.optim.AdamW(model.parameters(), lr=0.0008)
    scheduler = torch.optim.lr_scheduler.StepLR(opt, 200, 0.7)
    corpus = {key: list(episodes(key)) for key in ["train", "validation", "test"]}
    small = config["profile"] == "small"
    if small:
        corpus["train"].extend(extra_training())
    corpus["replay"] = replay()
    serialized = json.dumps(corpus, sort_keys=True).encode()
    import hashlib

    checksum = hashlib.sha256(serialized).hexdigest()
    info = dict(
        data=checksum,
        tokenizer=initial["tokenizer"],
        config=config,
        parent=digest(base / "model.pt"),
        seed=seed,
        focused=focused,
    )
    start, best = 0, math.inf
    if resume:
        ck = torch.load(out / "latest.pt", weights_only=True)
        if any(ck[k] != v for k, v in info.items()):
            raise ValueError("Resume inputs changed")
        model.load_state_dict(ck["weights"])
        opt.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        start, best = ck["step"], ck["best"]
        torch.set_rng_state(ck["rng"])
    (out / "tokenizer.json").write_bytes((base / "tokenizer.json").read_bytes())
    (out / "data.json").write_bytes(serialized)
    manifest = dict(
        name="citta-return-v2" if small else "citta-six-turn-v1",
        synthetic=True,
        source="training/episodes.py + training/dialogues.py",
        license="original project examples only",
        sha256=checksum,
        parent=info["parent"],
        split_counts={k: len(v) for k, v in corpus.items()},
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    sets = {
        k: tensors(corpus[k], model, tok, focused)
        for k in ["train", "validation", "replay"]
    }
    for step in range(start + 1, steps + 1):
        model.train()
        data = sets["train" if step % 2 else "replay"]
        ids = torch.randint(len(data[0]), (6 if step % 2 else 16,))
        opt.zero_grad()
        lm, aux = loss(model, [x[ids] for x in data])
        (lm + 0.25 * aux).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        scheduler.step()
        if step % 25 == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                val = float(loss(model, sets["validation"])[0])
            metrics = dict(
                step=step,
                loss=val,
                split="validation",
                train_loss=lm.item(),
                parameters=sum(p.numel() for p in model.parameters()),
            )
            print(metrics, flush=True)
            with (out / "metrics.jsonl").open("a") as log:
                print(json.dumps(metrics), file=log)
            state = dict(**info, step=step, weights=model.state_dict(), metrics=metrics)
            if val < best:
                best = val
                save(state, out / "model.pt")
                (out / "sha256").write_text(digest(out / "model.pt"))
            save(
                dict(
                    **state,
                    best=best,
                    optimizer=opt.state_dict(),
                    scheduler=scheduler.state_dict(),
                    rng=torch.get_rng_state(),
                ),
                out / "latest.pt",
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, default=Path("runs/v4/dialogues/nano/D/GRU/17"))
    p.add_argument("--out", type=Path, default=Path("runs/six-turn"))
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--focused", action="store_true")
    train(**vars(p.parse_args()))
