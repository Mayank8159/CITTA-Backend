"""Compare greedy prefix reuse with the full decoder on identical conditions."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from backend.app import inference


@torch.inference_mode()
def compare(folder):
    inference.root = folder
    inference.load.cache_clear()
    model, tok, meta = inference.load()
    rows = [model.router["anchors"][key] for key in meta["example_topics"]]
    conditions = []
    for text in rows:
        prompt = inference.encode_message(model, tok, text)
        conditions.append(
            model.moment(
                torch.tensor([prompt]),
                torch.zeros((1, 1), dtype=torch.long),
                torch.tensor([list(inference.presets["neutral"])]),
                torch.zeros(1, 128),
            )[0]
        )
    times = [[], []]
    counts = [0, 0]
    mismatches = 0
    for repeat in range(5):
        for i, c in enumerate(conditions):
            pairs = []
            for enabled in (0, 1) if (repeat + i) % 2 else (1, 0):
                start = perf_counter()
                ids = model.generate(
                    [4], c, tok.get_vocab_size(), reuse_prefix=bool(enabled)
                )
                elapsed = perf_counter() - start
                pairs.append(ids)
                if repeat:
                    times[enabled].append(elapsed)
                    counts[enabled] += len(ids)
            if repeat:
                mismatches += pairs[0] != pairs[1]
    return dict(
        version=meta["version"],
        threads=torch.get_num_threads(),
        pairs=len(times[0]),
        mismatches=mismatches,
        full_ms=round(1000 * median(times[0]), 2),
        cached_ms=round(1000 * median(times[1]), 2),
        tokens_per_second=[round(n / sum(t), 2) for n, t in zip(counts, times)],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    report = compare(a.folder)
    print(report)
    a.out.write_text(json.dumps(report, indent=2))
