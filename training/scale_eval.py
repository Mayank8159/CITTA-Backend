"""Compare candidate programming, percentage, equation and branch answers over the API."""

import argparse
import json
from pathlib import Path

from backend.app import inference
from backend.app.calculator import stored_result
from training.diversity_eval import dialogue
from training.programming import CARDS
from training.scale_cases import OUTSIDE, QUESTIONS
from training.topic_eval import evaluate

MATH = [
    [("What is 12.5% of 96?", "12"), ("increase that by 25%", "15")],
    [("Decrease 80 by 20 percent then add 6", "70"), ("10% of that", "7")],
    [("Start with 250 then increase by 10% then decrease by 10%", "495/2")],
    [("Solve 3x + 2 = 10", "8/3"), ("multiply that by 6", "16")],
    [("Solve -2*x - 5 = 3", "-4"), ("add 10 to that", "6")],
    [("Solve 0.25x + 1.5 = 4", "10"), ("decrease it by 40%", "6")],
]
BRANCHES = [
    ("x = 7\nif x > 5:\n    print(x - 1)\nelse:\n    print(0)", "6"),
    ("x = 2\nif x == 3:\n    print(0)\nelse:\n    print(x * 5)", "10"),
    ("s=0\nfor n in range(1,7):\n    if n % 2 == 0:\n        s += n\nprint(s)", "12"),
    ("for n in range(5):\n    if n != 2:\n        print(n)", "0\n1\n3\n4"),
    ("x = -3\nif x < 0: x = -x\nprint(x)", "3"),
    ("x=3\nif x <= 1: print(1)\nelif x >= 3: print(3)\nelse: print(2)", "3"),
]


def measure(client, _):
    rows = []

    def record(group, prompts, replies, passed):
        rows.append(
            dict(
                group=group,
                prompts=prompts,
                responses=[r["response"] for r in replies],
                passed=passed,
            )
        )

    for prompt, key in QUESTIONS:
        prompts = [prompt, "Please give me a concrete example."]
        replies = dialogue(client, prompts)
        record(
            "questions",
            prompts,
            replies,
            [r["response"] for r in replies] == list(CARDS[key][1:]),
        )
    for prompt in OUTSIDE:
        replies = dialogue(client, [prompt])
        record(
            "outside",
            [prompt],
            replies,
            (replies[0]["routing"] or {}).get("decision")
            in ("unsupported", "clarification"),
        )
    for case in MATH:
        prompts = [q for q, _ in case]
        replies = dialogue(client, prompts)
        record(
            "math",
            prompts,
            replies,
            [stored_result(r) for r in replies] == [a for _, a in case],
        )
    for src, expected in BRANCHES:
        prompts = ["Trace Python:\n" + src]
        replies = dialogue(client, prompts)
        record(
            "branches",
            prompts,
            replies,
            replies[0]["source"] == "trace"
            and replies[0]["response"].endswith("Output\n" + expected),
        )
    summary = {
        name: sum(r["passed"] for r in rows if r["group"] == name)
        for name in ("questions", "outside", "math", "branches")
    }
    return dict(version=inference.load()[2]["version"], summary=summary, rows=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folders", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    results = [evaluate(folder, scorer=measure) for folder in args.folders]
    for report in results:
        print(report["version"], report["summary"])
    args.out.write_text(json.dumps(results, indent=2))
