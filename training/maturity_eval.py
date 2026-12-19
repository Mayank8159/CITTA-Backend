"""Regression sweep for the conversation classifier in isolated HTTP sessions."""

import argparse
import json
from pathlib import Path

from backend.app import inference
from training import (
    blind_cases,
    breadth_eval,
    diversity_eval,
    long_dialogue,
    natural_cases,
    paraphrase_cases,
    readiness,
    reason_eval,
    release_cases,
    reserved_cases,
    scale_eval,
)
from training.topic_eval import evaluate


def measure(client, _):
    results = {}
    for name, suite in [
        ("original", readiness),
        ("natural", natural_cases),
        ("blind", blind_cases),
        ("reserved", reserved_cases),
        ("paraphrases", paraphrase_cases),
        ("release", release_cases),
    ]:
        row = readiness.measure(client, (suite.DIALOGUES, suite.OUTSIDE))
        results[name] = dict(
            summary=row["summary"],
            misses=[q for q in row["dialogues"] if not q["correct"]],
            unrelated_matches=[
                q for q in row["unrelated"] if q["decision"] == "matched"
            ],
        )
        print(name, row["summary"], flush=True)
    for name, suite in [
        ("long", long_dialogue.scenarios),
        ("transfer", long_dialogue.transfers),
    ]:
        results[name] = long_dialogue.measure(client, suite)
        print(name, results[name]["complete"], flush=True)
    for name, func in [
        ("repairs", readiness.repairs),
        ("recovery", readiness.recovery),
        ("diversity", diversity_eval.measure),
        ("breadth", breadth_eval.measure),
        ("programming", reason_eval.measure),
        ("scale", scale_eval.measure),
    ]:
        row = func(client, None)
        results[name] = row["summary"] if "summary" in row else row["passed"]
        print(name, results[name], flush=True)
    return dict(version=inference.load()[2]["version"], checks=results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.write_text(json.dumps(evaluate(args.folder, scorer=measure), indent=2))
