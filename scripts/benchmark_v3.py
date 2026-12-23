"""CPU-only inference analysis and matched hybrid review. Never update weights."""

import argparse
import csv
import json
import os
import threading
import time
from pathlib import Path
from statistics import median

import psutil
import torch

from backend.app.v2_api import Chat as LegacyChat
from backend.app.v2_api import answer
from backend.app.v2_quantize import int8
from backend.app.v3_api import Chat
from backend.app.v3_hybrid import respond
from backend.app.v3_inference import network
from training.v3.inference import load, summarize

QUESTIONS = Path("evaluation/conversations/v3.jsonl")
BASE = Path("runs/checkpoint-backups/v2-step-000000003054.pt")


def cpu(path, output):
    process = psutil.Process()
    samples = [process.memory_info().rss]
    event = threading.Event()

    def monitor():
        while not event.wait(0.05):
            samples.append(process.memory_info().rss)

    worker = threading.Thread(target=monitor, daemon=True)
    worker.start()
    try:
        t = time.monotonic()
        model, tok, state = load(path)
        stage = state.get("stage", "v2-pretraining")
        record = dict(
            stage=stage,
            torch=torch.__version__,
            threads=torch.get_num_threads(),
            processed=state["processed"],
            load_seconds=time.monotonic() - t,
        )
        record["fp32"] = summarize(model, tok, stage)
        record["fp32_peak_rss_sample"] = max(samples)
        samples[:] = [process.memory_info().rss]
        try:
            record["int8"] = summarize(int8(model), tok, stage)
            record["int8_peak_rss_sample"] = max(samples)
            record["equal_outputs"] = sum(
                a["text"] == b["text"]
                for a, b in zip(
                    record["fp32"]["samples"], record["int8"]["samples"], strict=True
                )
            )
        except (RuntimeError, NotImplementedError, AttributeError) as exc:
            record["int8_error"] = type(exc).__name__
    finally:
        event.set()
        worker.join()
    with (output / "cpu.json").open("x", encoding="utf8") as f:
        json.dump(record, f, indent=2)
    print({k: v["warm_tokens_s"] for k, v in record.items() if isinstance(v, dict)})


def compare(path, output, limit):
    model = network()
    cases = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
    results = []
    for case in cases[:limit]:
        history = []
        state = dict(turns=[], summary="")
        subject = ""
        for index, q in enumerate(case["messages"]):
            start = time.monotonic()
            before = answer(
                LegacyChat(
                    message=q,
                    history=history[-5:],
                    subject=subject,
                    private_documents=False,
                    memory=False,
                ),
                "evaluation",
            )
            old_ms = 1000 * (time.monotonic() - start)
            history.append(q)
            subject = before.subject
            after = respond(
                Chat(message=q, session_id="0" * 32, mode="hybrid", seed=115),
                state,
                model,
            )
            state["turns"].append(dict(message=q, reply=after))
            state["turns"] = state["turns"][-16:]
            for version, source, text, ms in [
                ("v2", before.source, before.response, old_ms),
                ("v3", after["source"], after["response"], after["latency_ms"]),
            ]:
                gold = (
                    case.get("expected") if index == len(case["messages"]) - 1 else None
                )
                words = text.casefold().split()
                grams = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
                results.append(
                    dict(
                        id=case["id"],
                        category=case["category"],
                        turn=index,
                        version=version,
                        question=q,
                        source=source,
                        response=text,
                        citations=after["citations"]
                        if version == "v3"
                        else ([before.citation] if before.citation else []),
                        latency_ms=round(ms, 2),
                        correct=str(gold).strip()
                        == text.removeprefix("Calculator · ").strip()
                        if gold is not None
                        else None,
                        repeated=len(set(grams)) < len(grams),
                    )
                )
    report = {
        "scenarios": len(cases[:limit]),
        "v3_model": model[2]["model_version"] if model else None,
    }
    for version in ("v2", "v3"):
        rows = [r for r in results if r["version"] == version]
        scored = [r for r in rows if r["correct"] is not None]
        report[version] = dict(
            turns=len(rows),
            median_ms=median(r["latency_ms"] for r in rows),
            exact_correct=sum(r["correct"] for r in scored),
            exact_trials=len(scored),
            repeated_fourgram_turns=sum(r["repeated"] for r in rows),
            sources={
                s: sum(r["source"] == s for r in rows)
                for s in sorted(set(r["source"] for r in rows))
            },
        )
    with (output / "comparison.json").open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2)
    with (output / "review.csv").open("x", encoding="utf-8-sig", newline="") as f:
        columns = list(results[0]) + [
            "relevance",
            "factually_correct",
            "context",
            "instruction",
            "hallucination",
            "language",
            "completeness",
            "citation_support",
            "code_correct",
            "notes",
        ]
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in results:
            writer.writerow(
                {
                    k: "'" + v
                    if isinstance(v, str)
                    and v.lstrip().startswith(("=", "+", "-", "@"))
                    else v
                    for k, v in row.items()
                }
            )
    print(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu", type=Path)
    parser.add_argument("--questions", type=Path, default=QUESTIONS)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    if args.cpu:
        cpu(args.cpu, args.output)
    else:
        os.environ.pop("CITTA_V2_WIKI", None)
        os.environ.pop("CITTA_V2_GENERATE", None)
        compare(args.questions, args.output, args.limit)
