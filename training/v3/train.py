"""Colab-only full-parameter continuation. Local tests may use pure tensor utilities."""

import json
import math
import random
import shutil
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import psutil
import torch
from torch.nn.functional import cross_entropy

from backend.app.v2_model import LARGE_V2, Decoder
from training.v2_train import sha

from .checkpoint import MILESTONES, ORIGINAL, STAGES, capacity, publish, publish_json

CONFIG = Path(__file__).resolve().parents[2] / "configs/v3"
REFERENCE = CONFIG.parents[1] / "runs/large-v2-mix-50m/validation.npy"


def retention(model):
    """Use the identical frozen V2 validation input and FP32 decoding conditions."""
    if (
        sha(REFERENCE)
        != "97356f2be4138677ffece664d2c97fb1f1b68d3f772fcd2994c18cf9f99e3463"
    ):
        raise ValueError("Original V2 validation split required")
    from training.v2_train import loss

    val = np.load(REFERENCE, mmap_mode="r", allow_pickle=False)
    total = 0.0
    count = 0
    model.eval()
    with torch.inference_mode():
        for pos in range(0, len(val) - 1, 512):
            _, lm, _, n = loss(model, val, pos, 1, "cuda", 0, False, len(val) - 1 - pos)
            total += lm.item() * n
            count += n
    if count != 23634 or not math.isfinite(total):
        raise ValueError("Invalid retention score")
    return dict(
        targets=count,
        loss=total / count,
        perplexity=math.exp(total / count),
        loss_change_vs_v2=total / count - 2.965829919455287,
    )


def hardware(root):
    if not torch.cuda.is_available():
        raise RuntimeError("Select a free Colab GPU")
    gpu = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info()
    name = next((n for n in ("a100", "l4", "t4") if n in gpu.name.lower()), "t4")
    config = json.loads((CONFIG / f"colab_{name}.yaml").read_text())
    return dict(
        gpu=gpu.name,
        free=free,
        total=total,
        capability=list(torch.cuda.get_device_capability()),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        drive_free=shutil.disk_usage(root).free,
        ram=psutil.virtual_memory().available,
        local_free=shutil.disk_usage("/content").free,
        micro=config["micro"] if free > config["min_free_gib"] * 2**30 else 1,
        precision="bf16"
        if gpu.major >= 8 and torch.cuda.is_bf16_supported()
        else "fp16",
    )


def block(array, cursor, rows, budget):
    """Cursor points to the first unconsumed label (row, column) in the immutable shard."""
    pos, offset = cursor
    if budget < 1 or pos >= len(array):
        raise ValueError("Exhausted shard or invalid budget")
    if array.ndim == 2:
        piece = array[pos : pos + rows * 512 + 1]
        n = (len(piece) - 1 + 511) // 512
        batch = np.zeros((n, 513, 2), dtype=np.int64)
        for i in range(n):
            part = piece[512 * i : 512 * i + 513, :2]
            batch[i, : len(part)] = part
    else:
        batch = array[pos : pos + rows, :, :2].astype(np.int64)
        batch[0, : offset + 1, 1] = 0
    x = batch[:, :-1, 0]
    y = batch[:, 1:, 0].copy()
    y[(batch[:, 1:, 1] == 0) | (y == 0)] = -100
    enabled = np.flatnonzero(y != -100)
    if not len(enabled):
        raise ValueError("Shard contains no supervised targets in this block")
    count = min(len(enabled), budget)
    y.flat[enabled[count:]] = -100
    row, col = divmod(int(enabled[count - 1]), 512)
    if array.ndim == 2:
        end = (pos + row * 512 + col + 1, 0)
    else:
        end = (
            (pos + row, col + 1)
            if np.any(batch[row, col + 2 :, 1])
            else (pos + row + 1, 0)
        )
    return torch.from_numpy(x[: row + 1]), torch.from_numpy(y[: row + 1]), count, end


def loss_sum(model, x, y, dtype, recompute):
    x, y = x.cuda(), y.cuda()
    with torch.autocast("cuda", dtype=dtype):
        logits, _ = model(x, valid=x.ne(0), recompute=recompute)
        return cross_entropy(
            logits.flatten(0, 1), y.flatten(), ignore_index=-100, reduction="sum"
        )


@torch.inference_mode()
def evaluate_split(model, array, count, dtype):
    model.eval()
    total = 0.0
    cursor = (0, 0)
    left = count
    while left:
        x, y, n, cursor = block(array, cursor, 1, left)
        total += loss_sum(model, x, y, dtype, False).item()
        left -= n
    value = total / count
    if not math.isfinite(value) or value > 80:
        raise FloatingPointError("Unstable validation")
    return dict(loss=value, perplexity=math.exp(value), targets=count)


def schedule(tokens, peak, horizon):
    warm = min(100_000, max(1, horizon // 10))
    return (
        peak
        * min(1, (tokens + 1024) / warm)
        * (0.55 + 0.45 * math.cos(math.pi * min(1, tokens / horizon)))
    )


def update(model, opt, scaler, dtype, x, y, n, micro):
    model.train()
    opt.zero_grad(set_to_none=True)
    total = 0.0
    for i in range(0, len(x), micro):
        value = loss_sum(model, x[i : i + micro], y[i : i + micro], dtype, True) / n
        if not torch.isfinite(value):
            raise FloatingPointError("Non-finite loss, reload previous checkpoint")
        scaler.scale(value).backward()
        total += value.detach().item()
    scaler.unscale_(opt)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    if not torch.isfinite(norm):
        if not scaler.is_enabled():
            raise FloatingPointError("Non-finite gradients")
        scaler.update()
        return None
    return total, norm.item()


def retry_batch(opt, micro, compute):
    """Change only the split of the existing batch, never advance a failed cursor."""
    for attempt in range(12):
        try:
            result = compute(micro)
            if result:
                return micro, result
        except torch.cuda.OutOfMemoryError:
            if micro == 1:
                raise
            micro //= 2
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            print("Retrying same batch at microbatch", micro, flush=True)
    raise FloatingPointError("Repeated FP16 overflows")


def require_colab():
    from google.colab import drive

    if (
        not drive
        or not Path("/content/drive/MyDrive").is_dir()
        or not torch.cuda.is_available()
    ):
        raise RuntimeError("A mounted Google Colab GPU runtime is required")


def check_loss(loss, ema):
    if not math.isfinite(loss) or (ema and loss > max(12, ema * 4)):
        raise FloatingPointError(
            "Loss spike. Reload prior checkpoint and inspect data before retrying."
        )


def run(
    root,
    path,
    state,
    stage,
    folder,
    target,
    minutes=12,
    interval=1000000,
    hours=1,
    optim8=False,
):
    require_colab()
    if (
        stage not in STAGES
        or min(target, minutes, interval, hours) <= 0
        or not math.isfinite(hours)
    ):
        raise ValueError("Invalid training controls")
    hw = hardware(root)
    same = state.get("stage") == stage
    if (
        not same
        and STAGES.index(stage) > 0
        and state.get("stage") != STAGES[STAGES.index(stage) - 1]
    ):
        raise ValueError("Complete the preceding V3 stage first")
    cfg = json.loads(
        (
            CONFIG
            / ("pretraining.yaml" if stage == "pretraining" else "instruction.yaml")
        ).read_text()
    )
    meta = json.loads((folder / "manifest.json").read_text())
    identity = sha(folder / "manifest.json")
    stage_start = state["stage_start"] if same else state["processed"]
    consumed = state["stage_tokens"] if same else 0
    if target > meta["targets"]["train"] or target < consumed:
        raise ValueError(
            f"Select a stage budget from {consumed} to {meta['targets']['train']}. No automatic repetition."
        )
    if stage == "pretraining" and target + stage_start > max(MILESTONES):
        raise ValueError("Budget beyond evaluated schedule")
    spec = dict(
        config=asdict(LARGE_V2),
        data=dict(stage=stage, manifest=identity),
        optimizer="adamw8" if optim8 else "adamw",
        schedule=cfg,
        order="fixed-prepared-v1",
    )
    if same and state["spec"] != spec:
        raise ValueError("Resume data or settings changed")
    if same and target == consumed:
        return path
    capacity(root)
    capacity("/content")
    train, val = [
        np.load(folder / f"{split}.npy", mmap_mode="r", allow_pickle=False)
        for split in ("train", "validation")
    ]
    model = Decoder(LARGE_V2)
    model.load_state_dict(state["model"])
    model.cuda()
    if optim8:
        from bitsandbytes.optim import AdamW8bit

        factory = AdamW8bit
    else:
        factory = torch.optim.AdamW
    opt = factory(
        model.parameters(), lr=cfg["peak_lr"], weight_decay=cfg["weight_decay"]
    )
    dtype = torch.bfloat16 if hw["precision"] == "bf16" else torch.float16
    scaler = torch.amp.GradScaler(
        "cuda", enabled=dtype == torch.float16, init_scale=1024.0
    )
    micro = hw["micro"]
    cursor = (0, 0)
    history = []
    step = state["step"]
    best = 0
    best_loss = float("inf")
    ema = elapsed = 0.0
    tokenizer = state["tokenizer"]
    parent = state["parent"] if same else sha(path)
    if same:
        initial = state["initial_validation"]
        opt.load_state_dict(state["optimizer"])
        if scaler.is_enabled() and state["scaler"]:
            scaler.load_state_dict(state["scaler"])
        random.setstate(state["python_rng"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        cursor = state["cursor"]
        micro = min(micro, state["micro"])
        history = state["history"]
        best, best_loss = state["best"], state["best_loss"]
        ema, elapsed = state["ema"], state["elapsed_s"]
    else:
        random.seed(115)
        torch.manual_seed(115)
    state.clear()
    publish_json(
        root / "configuration" / f"{stage}.json",
        dict(spec=spec, hardware=hw, budget=target),
    )
    torch.cuda.reset_peak_memory_stats()
    val_count = meta["targets"]["validation"]
    if not same:
        initial = evaluate_split(model, val, val_count, dtype)
        print("Initial full validation", initial, flush=True)
    last = start = time.monotonic()
    saved = consumed
    print(
        "Resuming at", step, stage_start + consumed, "stage target", target, flush=True
    )
    while consumed < target:
        boundary = (
            next(
                (m - stage_start for m in MILESTONES if m > stage_start + consumed),
                target,
            )
            if stage == "pretraining"
            else target
        )
        x, y, n, end = block(
            train, cursor, cfg["batch_rows"], min(target, boundary) - consumed
        )
        rate = schedule(consumed, cfg["peak_lr"], cfg["horizon"])
        for group in opt.param_groups:
            group["lr"] = rate
        micro, result = retry_batch(
            opt, micro, lambda size: update(model, opt, scaler, dtype, x, y, n, size)
        )
        loss, norm = result
        check_loss(loss, ema)
        scaler.step(opt)
        scaler.update()
        ema = 0.95 * ema + 0.05 * loss if ema else loss
        step += 1
        cursor = end
        consumed += n
        now = time.monotonic()
        if step % 25 == 0:
            print(step, consumed, "loss", round(loss, 4), flush=True)
        stop = now - start >= hours * 3600
        if (
            not stop
            and consumed < min(target, boundary)
            and consumed - saved < interval
            and now - last < minutes * 60
        ):
            continue
        duration = now - last
        elapsed += duration
        speed = (consumed - saved) / duration
        validation = evaluate_split(model, val, val_count, dtype)
        if validation["loss"] < best_loss:
            best, best_loss = step, validation["loss"]
        report = dict(
            gpu=next(
                (name for name in ("A100", "L4", "T4") if name in hw["gpu"].upper()),
                "other",
            ),
            version=3,
            stage=stage,
            step=step,
            processed=stage_start + consumed,
            stage_tokens=consumed,
            target=target,
            train_loss=loss,
            validation_loss=validation["loss"],
            perplexity=validation["perplexity"],
            lr=rate,
            grad_norm=norm,
            tokens_s=speed,
            peak_allocated=torch.cuda.max_memory_allocated(),
            elapsed_s=elapsed,
            eta_s=(target - consumed) / speed,
        )
        record = dict(report, validation=validation)
        if consumed == target or stage_start + consumed in MILESTONES:
            record["retention"] = retention(model)
            print("Frozen V2 validation", record["retention"], flush=True)
        history.append(record)
        snapshot = dict(
            version=3,
            stage=stage,
            parent_v2=ORIGINAL,
            parent=parent,
            step=step,
            stage_start=stage_start,
            stage_tokens=consumed,
            processed=stage_start + consumed,
            cursor=cursor,
            spec=spec,
            model=model.state_dict(),
            optimizer=opt.state_dict(),
            scaler=scaler.state_dict(),
            scheduler=dict(tokens=consumed, lr=rate),
            initial_validation=initial,
            history=history,
            best=best,
            best_loss=best_loss,
            tokenizer=tokenizer,
            micro=micro,
            ema=ema,
            elapsed_s=elapsed,
            rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state(),
            python_rng=random.getstate(),
        )
        path = publish(root, snapshot)
        report["checkpoint_bytes"] = path.stat().st_size
        publish_json(root / "logs" / stage / "latest-metrics.json", report)
        print(json.dumps(report), flush=True)
        print(
            "Tokens/hour",
            round(3600 * speed),
            "dataset bytes",
            train.nbytes + val.nbytes,
            "sessions at selected hour cap",
            math.ceil(report["eta_s"] / 3600 / hours),
            flush=True,
        )
        saved = consumed
        last = time.monotonic()
        if stop:
            break
        if consumed < target:
            capacity(root)
    return path
