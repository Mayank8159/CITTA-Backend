"""Follow-ups after tools, topic changes, corrections and session changes."""

import argparse
import json
from pathlib import Path

from backend.app import inference
from training.breadth_data import LESSONS
from training.diversity_eval import dialogue
from training.episodes import FACTS
from training.topic_eval import evaluate


def measure(client, _):
    ask = "Can you show what this looks like?"
    checks = []

    def check(name, topics, expected=None):
        answer = dialogue(client, topics)[-1]
        passed = (
            answer["response"] == expected
            if expected
            else answer["source"] == "clarification"
        )
        checks.append(
            dict(name=name, prompts=topics, actual=answer["response"], passed=passed)
        )

    check("unbound", [ask])
    check("tool", ["Explain memory", "2 + 3", ask])
    check("unrelated", ["Explain attention", "How much does a taxi cost?", ask])
    check(
        "named switch",
        ["Explain study tips", "Explain memory", ask],
        FACTS["memory"][3],
    )
    check(
        "correction",
        ["Explain attention", "I meant memory, not attention", ask],
        FACTS["memory"][3],
    )
    check("programming", ["Explain loops", ask], LESSONS["loop"][1])
    check(
        "selection",
        ["Explain variables and loops", ask, "The second one"],
        LESSONS["loop"][1],
    )
    check("fresh session", [ask])
    return dict(
        version=inference.load()[2]["version"],
        passed=sum(r["passed"] for r in checks),
        checks=checks,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    results = [evaluate(folder, scorer=measure) for folder in args.folders]
    args.out.write_text(json.dumps(results, indent=2))
    print([r["passed"] for r in results])
