"""Shared checkpoint inspection, evaluation and private inference-only export."""

import hashlib
import json
import time
import uuid
from pathlib import Path

import psutil
import torch
from tokenizers import Tokenizer

from backend.app.v2_model import LARGE_V2, Decoder, budget
from backend.app.v2_quantize import int8
from backend.app.v3_generation import DEFAULTS, generate
from training.v3.checkpoint import ORIGINAL, read
from training.v3.data import prompt_ids

PROMPTS = (
    "Once upon a time",
    "A tree needs sunlight because",
    "How would you greet a classmate?",
    "Write one sentence about a river.",
    "नमस्ते, आप कैसे हैं?",
    "Paani ka rang kaisa hai?",
)


def load(path):
    path = Path(path)
    state = read(path, base=path.with_suffix(".sha256").read_text().strip() == ORIGINAL)
    tok = Tokenizer.from_str(state["tokenizer"])
    with torch.device("meta"):
        net = Decoder(LARGE_V2)
    net.load_state_dict(state["model"], assign=True)
    state = {
        k: state[k]
        for k in ("step", "processed", "tokenizer", "model", "spec", "history", "stage")
        if k in state
    }
    return net.eval(), tok, state


def ask(model, tok, stage, message, limit=32):
    if stage in ("instruction", "conversation", "multilingual"):
        ids = prompt_ids(
            tok, [dict(role="user", content=message)], model.config.context - limit
        )
    else:
        ids = [1] + tok.encode(message).ids
    return generate(
        model, tok, ids, temperature=0, repetition_penalty=1, max_new_tokens=limit
    )


def preview(path, message):
    model, tok, state = load(path)
    return ask(model, tok, state.get("stage"), message, 96)["text"]


def summarize(model, tok, stage):
    rows = [dict(prompt=q, **ask(model, tok, stage, q)) for q in PROMPTS]
    warm = rows[1:]
    seconds = sum(r["generation_ms"] for r in warm) / 1000
    return dict(
        samples=rows,
        warm_tokens_s=sum(r["usage"]["output_tokens"] for r in warm)
        / max(0.000001, seconds),
        first_generation_ms=rows[0]["generation_ms"],
        rss_bytes=psutil.Process().memory_info().rss,
        loop_stops=sum(r["stop"] == "repetition" for r in rows),
    )


def evaluate(path, dest):
    torch.set_num_threads(2)
    t = time.monotonic()
    model, tok, state = load(path)
    stage = state.get("stage", "v2-pretraining")
    report = dict(
        stage=stage,
        step=state["step"],
        processed=state["processed"],
        parameters=budget(model),
        load_seconds=time.monotonic() - t,
        validation=state["history"][-1].get("validation"),
        checkpoint_sha256=Path(path).with_suffix(".sha256").read_text().strip(),
        **summarize(model, tok, stage),
    )
    folder = Path(dest)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"evaluation-{state['step']}-{uuid.uuid4().hex}.json").write_text(
        json.dumps(report, indent=2), encoding="utf8"
    )
    return report


def export(path, dest):
    torch.set_num_threads(2)
    model, tok, state = load(path)
    if not state.get("stage") or state["processed"] <= 50_000_000:
        raise ValueError("Export requires a trained V3 checkpoint")
    stage = state["stage"]
    metrics = state["history"][-1]
    folder = Path(dest) / f"candidate-{state['step']}-{uuid.uuid4().hex}"
    folder.mkdir(parents=True, exist_ok=False)
    artifact = folder / "model.pt"
    release = dict(
        version=3,
        step=state["step"],
        processed=state["processed"],
        stage=stage,
        model=state["model"],
        tokenizer=state["tokenizer"],
        config=state["spec"]["config"],
        generation=DEFAULTS,
        template="citta-v3-eos2" if stage != "pretraining" else None,
        metrics={k: v for k, v in metrics.items() if isinstance(v, (int, float))},
        validation=metrics.get("validation"),
    )
    fp = summarize(model, tok, stage)
    torch.save(release, artifact)
    with artifact.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    check = torch.load(artifact, map_location="cpu", weights_only=True)
    if any(
        not torch.equal(v, check["model"][k]) for k, v in model.state_dict().items()
    ):
        raise ValueError("Weight mismatch")
    model.load_state_dict(check["model"], assign=True)
    if (
        ask(model, Tokenizer.from_str(check["tokenizer"]), stage, PROMPTS[0])["text"]
        != fp["samples"][0]["text"]
    ):
        raise ValueError("Export changed greedy output")
    del check
    (folder / "model.sha256").write_text(digest)
    report = dict(
        sha256=digest, bytes=artifact.stat().st_size, fp32=fp, review_required=True
    )
    try:
        quant = summarize(int8(model), tok, stage)
        report.update(
            dynamic_int8=quant,
            exact_matches=sum(
                a["text"] == b["text"]
                for a, b in zip(fp["samples"], quant["samples"], strict=True)
            ),
        )
    except (RuntimeError, NotImplementedError, AttributeError) as exc:
        report["int8_unavailable"] = type(exc).__name__
    (folder / "comparison.json").write_text(json.dumps(report, indent=2))
    return report
