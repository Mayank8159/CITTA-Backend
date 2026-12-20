"""Single-device pretraining, supervised continuation, measurement and recovery."""

import hashlib
import json
import math
import os
import random
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import psutil
import torch
from torch.nn import functional as F

from backend.app.v2_model import LARGE_V2, Config, Decoder, budget

MILESTONES = (
    100000,
    1000000,
    10000000,
    50000000,
    100000000,
    250000000,
    500000000,
    1000000000,
    2000000000,
)
STAGES = (
    "pretrain",
    "instruction",
    "emotion",
    "retrieval",
    "tool",
    "buddhist",
    "alignment",
)


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verified(folder):
    for path in sorted(Path(folder).glob("v2-step-*.pt"), reverse=True):
        marker = path.with_suffix(".sha256")
        if marker.exists() and marker.read_text() == sha(path):
            yield path


def restore(folder, best=False):
    for path in verified(folder):
        state = torch.load(path, map_location="cpu", weights_only=True)
        if not best or state["best"] == state["step"]:
            return state
    raise FileNotFoundError("No verified V2 checkpoint")


def save(folder, state, keep):
    path = folder / f"v2-step-{state['step']:012d}.pt"
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    digest = sha(tmp)
    tmp.replace(path)
    marker = path.with_suffix(".sha256")
    marker.write_text(digest)
    if sha(path) != digest:
        raise IOError("Checkpoint read-back failed")
    good = list(verified(folder)) if keep is not None else []
    for old in good[max(2, keep) :] if keep is not None else []:
        if old.stem != f"v2-step-{state['best']:012d}":
            old.unlink()
            old.with_suffix(".sha256").unlink()
    return path.stat().st_size


def batch(data, pos, n, length, device):
    # Packed token rows are [ID, target enabled, emotion class + 1 or zero].
    # Supervised rows have fixed boundaries and an affect marker on the final prompt token.
    stride = length + 1 if data.ndim == 3 else length
    flat = data.reshape(-1, 3)
    idx = (pos + np.arange(n)[:, None] * stride + np.arange(length + 1)) % len(flat)
    a = torch.as_tensor(flat[idx].astype(np.int64), device=device)
    x = a[:, :-1, 0]
    y = a[:, 1:, 0].masked_fill(a[:, 1:, 1] == 0, -100)
    labels, pool = a[:, :-1, 2].max(1)
    return x, y, labels - 1, pool, n * stride


def loss(model, data, pos, n, device, weight, recompute, remaining=None):
    x, y, labels, pool, advance = batch(data, pos, n, model.config.context, device)
    if (
        remaining is not None
        and data.ndim == 2
        and remaining < n * model.config.context
    ):
        y.reshape(-1)[remaining:] = -100
        advance = remaining
    logits, affect = model(
        x, valid=x.ne(0) if data.ndim == 3 else None, pool=pool, recompute=recompute
    )
    language = F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=-100)
    total = language
    if data.ndim == 3:
        # IDs 0..7 classify wording, 8..10 classify evidence. 11+ encode two ratings.
        emotions = (labels >= 0) & (labels < 8)
        evidence = (labels >= 8) & (labels < 11)
        rated = labels >= 11
        if emotions.any():
            total = total + weight * F.cross_entropy(
                affect[emotions, :8], labels[emotions]
            )
        if evidence.any():
            total = total + weight * F.cross_entropy(
                affect[evidence, 10:], labels[evidence] - 8
            )
        if rated.any():
            code = labels[rated] - 11
            estimates = affect[rated, 8:10].float()
            total = total + weight * (
                F.mse_loss(estimates[:, 0].sigmoid(), (code // 201).float() / 100)
                + F.mse_loss(estimates[:, 1].tanh(), (code % 201).float() / 100 - 1)
            )
    return total, language.detach(), advance, int(y.ne(-100).sum())


@torch.no_grad()
def evaluate(model, data, device, batches=8):
    model.eval()
    total = count = 0
    for i in range(
        min(
            batches,
            len(data) if data.ndim == 3 else max(1, len(data) // model.config.context),
        )
    ):
        _, lm, _, n = loss(
            model,
            data,
            i * (model.config.context + int(data.ndim == 3)),
            1,
            device,
            0,
            False,
        )
        total += lm.item() * n
        count += n
    model.train()
    return {
        "loss": total / count,
        "perplexity": math.exp(total / count),
        "targets": count,
    }


def hardware():
    gpu = torch.cuda.is_available()
    return dict(
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        device=torch.cuda.get_device_name() if gpu else "cpu",
        vram=torch.cuda.get_device_properties(0).total_memory if gpu else None,
        ram=psutil.virtual_memory().total,
    )


def gpu_usage():
    if not torch.cuda.is_available():
        return None
    try:
        return int(
            subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=utilization.gpu",
                    "--format=csv,noheader,nounits",
                    "-i",
                    "0",
                ],
                timeout=3,
            ).strip()
        )
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def continuation_rate(step, processed, lr, warmup, horizon=10_000_000):
    """Warm up once per milestone, even across checkpoint restores."""
    start, first = {10_000_000: (1_000_000, 62), 50_000_000: (10_000_000, 612)}[horizon]
    progress = (processed - start) / (horizon - start)
    return (
        lr
        * min(1, (step - first + 1) / warmup)
        * 0.5
        * (1 + math.cos(math.pi * progress))
    )


def run(
    folder,
    data=None,
    config=LARGE_V2,
    *,
    target=100000,
    micro=4,
    accum=8,
    warmup=10,
    horizon=1000000,
    lr=3e-4,
    every=100,
    minutes=12,
    keep=None,
    weight=0.2,
    parent=None,
    max_steps=None,
    benchmark=False,
    seed=115,
    checkpointing=True,
    optim8=False,
    continue_10m=False,
    continue_50m=False,
):
    if config != Config(context=config.context):
        raise ValueError("Only the full Large V2 architecture is supported")
    if (
        min(target, micro, accum, every, minutes, horizon, warmup, keep or 2) <= 0
        or target > horizon
    ):
        raise ValueError("Check target, schedule horizon and training settings")
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    if any(
        (folder / p).exists() for p in ("model.pt", "latest.pt", "core.pt", "sha256")
    ):
        raise ValueError("Use a new V2 run directory")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = device == "cuda"
    native_bf16 = (
        amp
        and torch.cuda.get_device_capability()[0] >= 8
        and torch.cuda.is_bf16_supported()
    )
    dtype = torch.bfloat16 if native_bf16 else torch.float16
    torch.manual_seed(seed)
    random.seed(seed)
    if not amp:
        torch.set_num_threads(min(3, os.cpu_count() or 1))
    if benchmark:
        if max_steps is None or max_steps > 20:
            raise ValueError("Bound the synthetic benchmark")
        ids = np.random.default_rng(seed).integers(
            4, config.vocab, size=(config.context * 16 + 1,), dtype=np.uint16
        )
        train = val = np.stack([ids, np.ones_like(ids), np.zeros_like(ids)], 1)
        meta = dict(stage="benchmark", unique=0)
        tokenizer = ""
    else:
        data = Path(data)
        meta = json.loads((data / "manifest.json").read_text())
        if (
            meta["stage"] not in STAGES
            or meta["vocab"] > config.vocab
            or meta.get("context", config.context) != config.context
        ):
            raise ValueError("Invalid dataset or context")
        for name in ("train.npy", "validation.npy", "test.npy", "tokenizer.json"):
            if sha(data / name) != meta["hashes"][name]:
                raise ValueError("Dataset integrity")
        train, val = [
            np.load(data / f"{s}.npy", mmap_mode="r") for s in ("train", "validation")
        ]
        tokenizer = (data / "tokenizer.json").read_text(encoding="utf8")
    spec = dict(
        config=asdict(config),
        data=meta,
        seed=seed,
        warmup=warmup,
        horizon=horizon,
        lr=lr,
        weight=weight,
        batch=micro * accum,
        optim8=optim8,
        parent=str(parent),
    )
    continuing = continue_10m or continue_50m
    if continuing:
        start, first, end = (
            (10_000_000, 612, 50_000_000)
            if continue_50m
            else (1_000_000, 62, 10_000_000)
        )
        if (
            benchmark
            or parent
            or (continue_10m and continue_50m)
            or horizon != end
            or target != horizon
            or meta["stage"] != "pretrain"
            or not any(folder.glob("v2-step-*.pt"))
        ):
            raise ValueError(
                "Continuation requires the matching pretraining checkpoint and target"
            )
        spec["schedule"] = "cosine-10m-50m-v1" if continue_50m else "cosine-1m-10m-v1"
    model = Decoder(config).to(device)
    optimizer_cls = torch.optim.AdamW
    if optim8:
        if not amp:
            raise ValueError("8-bit AdamW requires a compatible GPU runtime")
        from bitsandbytes.optim import AdamW8bit

        optimizer_cls = AdamW8bit
    opt = optimizer_cls(model.parameters(), lr=lr, weight_decay=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=amp and dtype == torch.float16)
    step = processed = position = best = 0
    best_loss = float("inf")
    history = []
    if not benchmark and meta["stage"] == "pretrain" and target > meta["unique"]:
        raise ValueError("Extend the distinct corpus before a larger milestone")
    if any(folder.glob("v2-step-*.pt")):
        s = restore(folder)
        if continuing and not (
            start <= s["processed"] <= target
            and s["position"] == s["processed"]
            and any(
                h["step"] == first and h["processed"] == start for h in s["history"]
            )
        ):
            raise ValueError("Missing the verified parent milestone")
        if s["spec"] != spec:
            previous = s["spec"]["data"]
            expected = dict(spec, data=previous)
            if continuing and s["processed"] == start and s["step"] == first:
                expected.pop("schedule")
                expected["horizon"] = start
                if continue_50m:
                    expected["schedule"] = "cosine-1m-10m-v1"
            if (
                meta["stage"] != "pretrain"
                or meta.get("parent_hashes") != previous.get("hashes")
                or previous.get("stage") != "pretrain"
                or tokenizer != s["tokenizer"]
                or any(
                    meta["hashes"][k] != previous["hashes"][k]
                    for k in ("validation.npy", "test.npy", "tokenizer.json")
                )
                or expected != s["spec"]
            ):
                raise ValueError("Resume settings differ")
            # Verify the original packed prefix, including special tokens and target flags.
            import io

            buf = io.BytesIO()
            np.save(buf, train[: previous["unique"] + 1])
            if (
                hashlib.sha256(buf.getbuffer()).hexdigest()
                != previous["hashes"]["train.npy"]
            ):
                raise ValueError("Training prefix changed")
        model.load_state_dict(s["model"])
        opt.load_state_dict(s["optimizer"])
        if s["scaler"] and scaler.is_enabled():
            scaler.load_state_dict(s["scaler"])
        step, processed, position, best, best_loss, history = [
            s[k]
            for k in ("step", "processed", "position", "best", "best_loss", "history")
        ]
        random.setstate(s["python_rng"])
        torch.set_rng_state(s["rng"])
        if amp and s["cuda_rng"] is not None:
            torch.cuda.set_rng_state(s["cuda_rng"])
        micro = s["micro"]
        accum = spec["batch"] // micro
        del s
    elif continuing:
        raise FileNotFoundError("Continuation requires a verified checkpoint")
    elif parent:
        s = restore(parent, best=True)
        if s["tokenizer"] != tokenizer or s["spec"]["config"] != asdict(config):
            raise ValueError("Incompatible parent")
        model.load_state_dict(s["model"])
        del s
    elif meta["stage"] not in ("pretrain", "benchmark"):
        raise ValueError("Supervision requires a trained parent")
    if amp:
        torch.cuda.reset_peak_memory_stats()
    start_step = step
    last = time.monotonic()
    elapsed = tokens = 0
    while processed < target and (max_steps is None or step - start_step < max_steps):
        before = time.monotonic()
        rate = (
            lr
            * min(1, (step + 1) / warmup)
            * 0.5
            * (1 + math.cos(math.pi * processed / horizon))
        )
        if continuing:
            rate = continuation_rate(step, processed, lr, warmup, horizon)
        for group in opt.param_groups:
            group["lr"] = rate
        opt.zero_grad(set_to_none=True)
        cursor = position
        total = count = 0
        try:
            active = accum
            if train.ndim == 2:
                active = min(
                    active, math.ceil((target - processed) / (micro * config.context))
                )
            for _ in range(active):
                with torch.autocast(device, dtype=dtype, enabled=amp):
                    objective, _, advance, n = loss(
                        model,
                        train,
                        cursor,
                        micro,
                        device,
                        weight,
                        checkpointing,
                        target - processed - count,
                    )
                scaler.scale(objective / active).backward()
                total += objective.detach().item() / active
                cursor += advance
                count += n
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=not scaler.is_enabled()
            )
        except torch.cuda.OutOfMemoryError:
            if micro == 1 or micro % 2:
                raise
            micro //= 2
            accum *= 2
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            continue
        scale = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        if scaler.get_scale() < scale:
            continue
        if amp:
            torch.cuda.synchronize()
        position = cursor % (train.size // 3)
        step += 1
        processed += count
        tokens += count
        elapsed += time.monotonic() - before
        if continuing and (step - start_step) % 50 == 0:
            print(
                f"Step {step} | {processed:,}/{target:,} targets | {tokens / elapsed:.0f} targets/s",
                flush=True,
            )
        if (
            step % every
            and time.monotonic() - last < minutes * 60
            and processed < target
            and (max_steps is None or step - start_step < max_steps)
        ):
            continue
        usage = gpu_usage()
        validation = evaluate(model, val, device)
        if validation["loss"] < best_loss:
            best, best_loss = step, validation["loss"]
        report = dict(
            step=step,
            processed=processed,
            unique=meta["unique"],
            unique_seen=min(processed, meta["unique"])
            if meta["stage"] == "pretrain"
            else None,
            train_loss=total,
            validation=validation,
            lr=rate,
            micro=micro,
            accum=accum,
            tokens_s=tokens / elapsed,
            step_seconds=elapsed / (step - start_step),
            gpu_percent_sample=usage,
            peak_allocated=torch.cuda.max_memory_allocated() if amp else None,
            rss=psutil.Process().memory_info().rss,
            parameters=budget(model),
            data_bytes=train.nbytes + val.nbytes,
            hours_100k=100000 * elapsed / tokens / 3600,
        )
        history.append(report)
        state = dict(
            model=model.state_dict(),
            optimizer=opt.state_dict(),
            scaler=scaler.state_dict(),
            scheduler=dict(step=step, processed=processed, lr=rate),
            step=step,
            processed=processed,
            position=position,
            rng=torch.get_rng_state(),
            python_rng=random.getstate(),
            cuda_rng=torch.cuda.get_rng_state() if amp else None,
            spec=spec,
            tokenizer=tokenizer,
            history=history,
            best=best,
            best_loss=best_loss,
            micro=micro,
        )
        size = save(folder, state, keep)
        print(json.dumps(dict(**report, checkpoint_bytes=size)), flush=True)
        last = time.monotonic()
    return history


def export(folder, dest):
    state = restore(folder, best=True)
    Config(**state["spec"]["config"])
    if sum(v.numel() for v in state["model"].values()) != 100_000_000:
        raise ValueError("Incorrect export parameter count")
    if not state["tokenizer"]:
        raise ValueError("Benchmark only")
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=False)
    torch.save(
        {
            k: state[k]
            for k in ("model", "spec", "step", "history", "processed", "tokenizer")
        },
        dest / "v2.pt",
    )
    (dest / "v2.sha256").write_text(sha(dest / "v2.pt"))
    (dest / "tokenizer.json").write_text(state["tokenizer"], encoding="utf8")
    return (dest / "v2.pt").stat().st_size
