import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import time
import unicodedata
from pathlib import Path

import psutil
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from torch.nn import functional as F

from backend.app.model import MindMomentEngine, presets, profiles
from training.corpus import prepare, trajectories
from training.dialogues import dialogues

examples = [
    (
        "hello|what is citta|what is memory|hi|what is affect|explain cognition",
        "Hello there.|Citta models changing states.|Memory stores information.|Hello.|Affect is a simulated state.|Cognition processes information.",
        2,
    ),
    ("thanks|great work|nice|thank you|amazing|wonderful", "Thank you for sharing.", 3),
    (
        "i am angry|this is wrong|bad answer|i am frustrated|i hate this|incorrect",
        "What should we revisit?",
        1,
    ),
    (
        "i won|i finished|i succeeded|i passed|i did it|i made it",
        "What helped you succeed?",
        3,
    ),
    (
        "i am sad|i failed|hard day|i feel down|i lost|i am upset",
        "That sounds hard. Would you like to talk?",
        0,
    ),
    (
        "i am unsure|i worry|i am confused|i am afraid|i am uncertain|i feel lost",
        "What feels unclear?",
        1,
    ),
]


def data():
    rows = []
    for i, (questions, answers, action) in enumerate(examples):
        for j, q in enumerate(questions.split("|")):
            rows.append(
                dict(
                    q=unicodedata.normalize("NFC", q),
                    a=answers.split("|")[j if "|" in answers else 0],
                    label=i,
                    action=action,
                    split="train" if j < 4 else ("validation" if j == 4 else "test"),
                    synthetic=True,
                )
            )
    assert len(set(r["q"] for r in rows)) == len(rows)
    return rows


def tokenizer(rows, v, char=False):
    t = Tokenizer(models.BPE(unk_token="<unk>"))
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    t.decoder = decoders.ByteLevel()
    t.train_from_iterator(
        (r[k] for r in rows if r["split"] == "train" for k in ("q", "a")),
        trainers.BpeTrainer(
            vocab_size=261 if char else v,
            min_frequency=2,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            special_tokens=["<pad>", "<bos>", "<eos>", "<unk>", "<reply>"],
            show_progress=False,
        ),
    )
    return t


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


stages = {
    "train-emotion": [1, 2, 3],
    "pretrain": [0],
    "train-chat": [0],
    "train-cognition": [1, 2, 3, 4],
    "train-policy": [4],
    "joint": [0, 1, 2, 3, 4],
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "stage",
        choices=[
            *stages,
            "inspect-hardware",
            "prepare-data",
            "train-tokenizer",
            "evaluate",
            "export",
            "smoke-test",
        ],
    )
    for k, v in dict(
        profile="nano",
        seed=17,
        threads=3,
        steps=120,
        batch=6,
        accumulate=1,
        device="cpu",
        mode="D",
        cell="GRU",
        root="runs",
    ).items():
        p.add_argument("--" + k, type=type(v), default=v)
    p.add_argument("--registry", type=Path)
    p.add_argument("--dialogues", action="store_true")
    p.add_argument("--loss-weights", nargs=5, type=float, default=[1.0] * 5)
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--patience",
        type=int,
        default=0,
        help="Stop after N validation checks without lower token loss (0 disables)",
    )
    p.add_argument("--init", type=Path)
    args = p.parse_args()
    if args.patience < 0 or (
        args.patience and args.stage not in ("joint", "train-chat", "pretrain")
    ):
        p.error("Use nonnegative patience for joint, train-chat or pretrain")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    v, d, n, heads, limit = profiles[args.profile]
    if args.stage == "inspect-hardware":
        print(
            platform.platform(),
            platform.processor(),
            os.cpu_count(),
            psutil.virtual_memory(),
            shutil.disk_usage("."),
            "CUDA",
            torch.cuda.is_available(),
            "MPS",
            torch.backends.mps.is_available(),
            "float32 input embedding bytes",
            args.batch * limit * d * 4,
        )
        return
    folder = Path(args.root) / args.profile / args.mode / args.cell / str(args.seed)
    if args.dialogues:
        if args.registry:
            p.error("Choose one corpus")
        folder = (
            Path(args.root)
            / "dialogues"
            / args.profile
            / args.mode
            / args.cell
            / str(args.seed)
        )
    folder.mkdir(parents=True, exist_ok=True)
    provenance = {}
    if args.registry:
        folder = folder / digest(args.registry)[:16]
        folder.mkdir(exist_ok=True)
        rows, provenance = prepare(
            args.registry,
            folder,
            dict(nano=512, small=2048, medium=4096, large=8192)[args.profile],
        )
    else:
        rows = dialogues() if args.dialogues else data()
        (folder / "trajectories.json").write_text(
            json.dumps(list(trajectories(args.seed)))
        )
    file = folder / "data.json"
    file.write_text(json.dumps(rows))
    manifest = dict(
        name="citta-dialogues-v1" if args.dialogues else "citta-synthetic-v1",
        source="training/dialogues.py" if args.dialogues else "training/cli.py",
        license="original project examples only",
        bytes=file.stat().st_size,
        sha256=digest(file),
        splits={
            s: [i for i, r in enumerate(rows) if r["split"] == s]
            for s in ["train", "validation", "test"]
        },
    )
    if provenance:
        (folder / "provenance.json").write_text(json.dumps(provenance))
        manifest.update(
            name=provenance["name"],
            license=provenance["license"],
            source="private registry",
        )
    if args.dialogues:
        manifest.update(
            synthetic=True,
            topics=len({r["topic"] for r in rows}),
            split_counts={k: len(v) for k, v in manifest["splits"].items()},
            schema="q, a, prior, memory, topic, group, split, label, action, synthetic",
        )
    (folder / "manifest.json").write_text(json.dumps(manifest))
    if args.stage == "prepare-data":
        return
    tok = tokenizer(rows, v)
    tokenfile = folder / "tokenizer.json"
    tok.save(str(tokenfile))
    if args.stage == "train-tokenizer":
        return
    config = dict(profile=args.profile, cell=args.cell, mode=args.mode)
    if args.dialogues:
        config["encoded_prompt"] = True
    device = args.device
    model = MindMomentEngine(**config).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    scheduler = torch.optim.lr_scheduler.StepLR(
        opt, 400 if args.dialogues else 100, 0.8
    )
    stage = (
        "joint" if args.stage in ["smoke-test", "evaluate", "export"] else args.stage
    )
    path = folder / (stage + ".pt")
    best_path = folder / (stage + ".best.pt")
    best_loss = math.inf
    stale = 0
    start = 0
    if args.resume or args.init or args.stage in ["evaluate", "export"]:
        state = torch.load(args.init or path, map_location="cpu", weights_only=True)
        if not (
            state["tokenizer"] == digest(tokenfile)
            and state["config"] == config
            and state["data"] == manifest["sha256"]
        ):
            raise ValueError("Incompatible tokenizer, dataset or configuration")
        model.load_state_dict(state["weights"])
        if args.resume:
            opt.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            start = state["step"]
            if args.patience:
                if "selection" in state:
                    best_loss, stale = state["selection"]
                    if not best_path.exists():
                        raise ValueError("Resume with the matching best checkpoint")
                else:
                    best_loss = state["metrics"]["loss"]
                    save(state, best_path)
            torch.set_rng_state(state["rng"])
            if device == "cuda" and state["cuda"] is not None:
                torch.cuda.set_rng_state(state["cuda"])

    def batch(records):
        def pad(items):
            return torch.nn.utils.rnn.pad_sequence(
                [torch.tensor(i, device=device) for i in items], batch_first=True
            )

        def prompt(text):
            text = " " + text if args.dialogues and stage != "pretrain" else text
            return [1] + tok.encode(text).ids[: limit // 2 - 2] + [4]

        qs = [prompt(r["q"]) for r in records]
        # The encoder sees the entire question. Start each conditioned reply
        # at the same position so its length doesn't depend on prompt length.
        prefixes = (
            [[4] for _ in records] if args.dialogues and stage != "pretrain" else qs
        )
        full = [
            q + tok.encode(r["a"]).ids[: limit - len(q)] + [2]
            for q, r in zip(prefixes, records)
        ]
        y = pad(full)[:, 1:].clone()
        if stage != "pretrain":
            for target, q in zip(y, prefixes):
                target[: len(q) - 1] = 0
        return (
            pad(qs),
            pad(full)[:, :-1],
            y,
            torch.tensor([r["label"] for r in records], device=device),
            torch.tensor([r["action"] for r in records], device=device),
            pad([prompt(r["prior"]) if r.get("prior") else [0] for r in records]),
            pad(
                [
                    tok.encode(r["memory"]).ids[:limit] if r.get("memory") else [0]
                    for r in records
                ]
            ),
        )

    sets = {s: batch([rows[i] for i in ids]) for s, ids in manifest["splits"].items()}
    targets = torch.tensor(list(presets.values()), device=device)

    def losses(items):
        q, x, y, label, a, prior, memory = items
        h = torch.zeros(len(q), 128, device=device)
        if args.cell == "LSTM":
            h = (h, h)
        old = targets[0].expand(len(q), 6)
        mem = torch.zeros_like(q)
        if args.dialogues and stage != "pretrain":
            # Reset individual rows at episode boundaries, including the LSTM cell.
            mask = prior.any(1, keepdim=True)
            _, previous, affect, *_ = model.moment(prior, mem, old, h)
            h = (
                tuple(v * mask for v in previous)
                if isinstance(previous, tuple)
                else previous * mask
            )
            old = torch.where(mask, affect, old)
            mem = memory
        elif stage != "pretrain":
            _, h, old, *_ = model.moment(q.roll(1, 0), mem, old, h)
            mem = q.roll(1, 0)
        c, h, e, u, i, policy_logits, f = model.moment(q, mem, old, h)
        t = targets[label]
        z = model(x, torch.zeros_like(c) if stage == "pretrain" else c)
        return [
            F.cross_entropy(z.flatten(0, 1), y.flatten(), ignore_index=0),
            F.binary_cross_entropy_with_logits(u, t),
            F.cross_entropy(i, label),
            F.mse_loss(e, 0.65 * old.detach() + 0.35 * t)
            + F.mse_loss(f[:, 0], t[:, 0] - t[:, 1]),
            F.cross_entropy(policy_logits, a),
        ]

    @torch.no_grad()
    def evaluate(split):
        model.eval()
        values = losses(sets[split])
        return dict(
            split=split,
            loss=float(values[0]),
            perplexity=math.exp(float(values[0])),
            emotion_bce=float(values[1]),
            parameters=sum(t.numel() for t in model.parameters()),
        )

    if args.stage not in ["evaluate", "export"]:
        begin = time.perf_counter()
        for step in range(start + 1, args.steps + 1):
            model.train()
            opt.zero_grad()
            for _ in range(args.accumulate):
                ids = torch.randint(len(sets["train"][0]), (args.batch,), device=device)
                values = losses([item[ids] for item in sets["train"]])
                (
                    sum(args.loss_weights[j] * values[j] for j in stages[stage])
                    / args.accumulate
                ).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            scheduler.step()
            if step % 25 == 0 or step == args.steps:
                metrics = evaluate("validation")
                metrics.update(
                    step=step,
                    train_loss=values[0].item(),
                    seconds=time.perf_counter() - begin,
                    rss=psutil.Process().memory_info().rss,
                )
                print(metrics, flush=True)
                with (folder / (stage + ".jsonl")).open("a") as log:
                    print(json.dumps(metrics), file=log)
                state = dict(
                    weights=model.state_dict(),
                    optimizer=opt.state_dict(),
                    scheduler=scheduler.state_dict(),
                    rng=torch.get_rng_state(),
                    cuda=torch.cuda.get_rng_state() if device == "cuda" else None,
                    config=config,
                    tokenizer=digest(tokenfile),
                    data=manifest["sha256"],
                    step=step,
                    epoch=step * args.batch * args.accumulate / len(sets["train"][0]),
                    metrics=metrics,
                )
                if args.patience:
                    improved = metrics["loss"] < best_loss
                    if improved:
                        best_loss = metrics["loss"]
                        stale = 0
                    else:
                        stale += 1
                    state["selection"] = (best_loss, stale)
                    if improved:
                        save(state, best_path)
                save(state, path)
                if args.patience and stale >= args.patience:
                    print(
                        f"Stopped at step {step}. Best validation loss {best_loss:.5f}"
                    )
                    break
    if args.stage == "evaluate":
        print(evaluate("test"))
    if args.stage in ["export", "smoke-test"]:
        dest = folder / "model.pt"
        save(
            {
                k: state[k]
                for k in ["weights", "config", "tokenizer", "metrics", "data"]
            },
            dest,
        )
        (folder / "sha256").write_text(digest(dest))
        print(dest, dest.stat().st_size)


if __name__ == "__main__":
    main()
