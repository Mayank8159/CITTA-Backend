"""Independent one-turn and follow-up probes. Measure replies, not classifier labels."""

import argparse
import json
from pathlib import Path

from fastapi import HTTPException

from backend.app import inference
from training.relevance_data import FACTS, probes


def check(split):
    results = {}
    failures = []
    for q, topic in probes(split):
        category = topic if topic in {"unknown", "clarify"} else "supported"
        item = results.setdefault(category, dict(n=0, first=0, both=0))
        item["n"] += 1
        try:
            a, h = inference.respond(q, inference.cognitive(), [], [], 0.65, 0)
            first = a["response"]
            b, _ = inference.respond(
                "tell me more",
                a["transition"]["current"],
                h,
                [dict(kind="episodic", description=q + " " + first, tags=[])],
                0.65,
                0,
            )
            second = b["response"]
        except HTTPException as exc:
            if exc.status_code != 422:
                raise
            first = second = ""
        ok = first == FACTS[topic][2]
        both = ok and second == FACTS[topic][3]
        item["first"] += ok
        item["both"] += both
        if not both:
            failures.append([q, topic, first, second])
    return dict(
        version=inference.load()[2]["version"],
        split=split,
        results=results,
        misses=failures,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folders", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split", choices=["validation", "test"], default="validation")
    args = p.parse_args()
    rows = []
    for folder in args.folders:
        inference.root = folder
        inference.load.cache_clear()
        row = check(args.split)
        print(row["version"], row["results"], flush=True)
        rows.append(row)
    args.out.write_text(json.dumps(rows, indent=2))
