"""Greedy two-turn evaluation with model replies as history, never reference replies."""

import argparse
import json
from pathlib import Path

from fastapi import HTTPException

from backend.app import inference
from backend.app.model import actions
from training.dialogues import dialogues


def score(split, reset=False):
    rows = [r for r in dialogues() if r["split"] == split]
    sessions = {}
    results = []
    for r in rows:
        kind = "opening"
        state, hidden, memory = inference.cognitive(), [], []
        if r["prior"]:
            kind = "switch" if r["group"].endswith("-switch") else "followup"
            if reset:
                pass
            elif r["prior"] in sessions:
                state, hidden, memory = sessions[r["prior"]]
            else:
                results.append(
                    dict(
                        kind=kind, topic=r["topic"], exact=False, action=False, reply=""
                    )
                )
                continue
        try:
            reply, h = inference.respond(r["q"], state, hidden, memory, 0.65, 0)
            answer = reply["response"]
            if kind == "opening":
                sessions[r["q"]] = (
                    reply["transition"]["current"],
                    h,
                    [dict(description=r["q"] + " " + answer, tags=[])],
                )
            action = reply["action"] == actions[r["action"]]
        except HTTPException as error:
            if error.status_code != 422:
                raise
            answer, action = "", False
        results.append(
            dict(
                kind=kind,
                topic=r["topic"],
                exact=answer == r["a"],
                action=action,
                reply=answer,
            )
        )
    metrics = {}
    for kind in ["opening", "followup", "switch"]:
        subset = [r for r in results if r["kind"] == kind]
        metrics[kind] = dict(
            count=len(subset),
            exact=sum(r["exact"] for r in subset),
            policy=sum(r["action"] for r in subset),
            distinct=len({r["reply"] for r in subset if r["reply"]}),
        )
    correct = [
        {r["topic"] for r in results if r["kind"] == k and r["exact"]}
        for k in ["opening", "followup"]
    ]
    metrics["both_exact"] = len(correct[0] & correct[1])
    return metrics, results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--details", action="store_true")
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Remove prior state and memory from second turns",
    )
    args = parser.parse_args()
    for folder in args.folders:
        inference.root = folder
        inference.load.cache_clear()
        meta = inference.load()[2]
        metrics, results = score(args.split, args.reset)
        print(
            json.dumps(
                dict(
                    version=meta["version"],
                    step=meta["metrics"]["step"],
                    split=args.split,
                    reset=args.reset,
                    **metrics,
                )
            )
        )
        if args.details:
            for item in results:
                if not item["exact"]:
                    print(item["kind"], item["topic"], item["reply"])
