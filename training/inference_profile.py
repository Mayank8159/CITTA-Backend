"""Single-thread, paired CPU measurements in a fresh process per export."""

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import psutil


def measure():
    import torch

    from backend.app import inference

    start = time.perf_counter()
    model, _, metadata = inference.load()
    default = model.fast_greedy
    load_ms = (time.perf_counter() - start) * 1000
    timings = {"original": [], "optimized": []}
    mismatches = 0
    prompts = list(model.router["anchors"].values())

    def reply(prompt):
        return inference.respond(prompt, inference.cognitive(), [], [], 0.65, 0)[0]

    try:
        for enabled in [False, True]:
            model.fast_greedy = enabled
            reply(prompts[0])
        for repeat in range(2):
            for i, prompt in enumerate(prompts):
                texts = []
                for enabled in (
                    [False, True] if (i + repeat) % 2 == 0 else [True, False]
                ):
                    model.fast_greedy = enabled
                    before = time.perf_counter()
                    result = reply(prompt)
                    elapsed = 1000 * (time.perf_counter() - before)
                    if result["source"] != "decoder":
                        raise ValueError("Expected a decoder request")
                    timings["optimized" if enabled else "original"].append(elapsed)
                    texts.append(result["response"])
                mismatches += texts[0] != texts[1]
    finally:
        model.fast_greedy = default
    memory = psutil.Process().memory_info()

    def summarize(values):
        return dict(
            median_ms=statistics.median(values),
            p95_ms=sorted(values)[math.ceil(len(values) * 0.95) - 1],
        )

    return dict(
        version=metadata["version"],
        threads=torch.get_num_threads(),
        torch_version=str(torch.__version__),
        parameters=sum(p.numel() for p in model.parameters()),
        checkpoint_bytes=(inference.root / "model.pt").stat().st_size,
        load_ms=load_ms,
        rss_bytes=memory.rss,
        peak_working_set_bytes=getattr(memory, "peak_wset", None),
        paired_requests=len(timings["optimized"]),
        reply_mismatches=mismatches,
        **{k: summarize(v) for k, v in timings.items()},
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        print(json.dumps(measure()))
    else:
        parser = argparse.ArgumentParser()
        parser.add_argument("folders", nargs="+", type=Path)
        parser.add_argument("--out", required=True, type=Path)
        args = parser.parse_args()
        results = []
        for folder in args.folders:
            env = dict(os.environ, CITTA_MODEL=str(folder.resolve()), CITTA_THREADS="1")
            row = json.loads(
                subprocess.check_output(
                    [sys.executable, "-m", "training.inference_profile", "--worker"],
                    env=env,
                )
            )
            print(row, flush=True)
            results.append(row)
        args.out.write_text(json.dumps(results, indent=2))
        if any(r["reply_mismatches"] for r in results):
            raise SystemExit("Decoder output changed")
