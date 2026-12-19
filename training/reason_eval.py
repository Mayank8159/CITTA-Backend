"""Independent local API sessions for programming questions and bounded traces."""

import argparse
import json
from pathlib import Path

from backend.app import inference
from training.diversity_eval import dialogue
from training.reason_cases import CONTROLS, FRESH, FRESH_CONTROLS, QUESTIONS
from training.topic_eval import evaluate

TRACES = [
    ("count = 2\ncount *= 3\nprint(count + 1)", "7"),
    ("s = 0\nfor i in range(1, 5):\n    s += i\nprint(s)", "10"),
    ("for n in range(5,0,-2): print(n)", "5\n3\n1"),
    ("print(-5 // 2)", "-3"),
    ("n = 10\nprint(n % 4)", "2"),
    ("n = 3\nfor i in range(n): print(i * i)", "0\n1\n4"),
]
REPAIRS = [
    "Can I call the same function more than once?",
    "What role do variables play when writing code?",
]


def measure(client, _):
    rows = []

    def record(group, prompt, replies, ok):
        rows.append(
            dict(
                group=group,
                prompt=prompt,
                responses=[r["response"] for r in replies],
                passed=bool(ok),
            )
        )

    for q, key, term in (
        QUESTIONS
        + FRESH
        + list(zip(REPAIRS, ["repeat_call", "variable_role"], ["call", "value"]))
    ):
        first, example = dialogue(client, [q, "Please show an example."])
        ok = (
            (first["routing"] or {}).get("question_key") == key
            and term in first["response"].lower()
            and (example["routing"] or {}).get("question_key") == key
            and example["response"] != first["response"]
        )
        record(
            "previous"
            if q in REPAIRS
            else "fresh"
            if (q, key, term) in FRESH
            else "questions",
            q,
            [first, example],
            ok,
        )
    for q in CONTROLS + FRESH_CONTROLS:
        reply = dialogue(client, [q])[0]
        record(
            "fresh_controls" if q in FRESH_CONTROLS else "controls",
            q,
            [reply],
            (reply["routing"] or {}).get("decision")
            in ("unsupported", "clarification"),
        )
    for src, target in TRACES:
        q = "Trace Python:\n" + src
        reply = dialogue(client, [q])[0]
        record(
            "traces",
            q,
            [reply],
            reply["source"] == "trace"
            and reply["response"].endswith("Output\n" + target),
        )
    summary = {
        group: sum(row["passed"] for row in rows if row["group"] == group)
        for group in (
            "questions",
            "previous",
            "controls",
            "traces",
            "fresh",
            "fresh_controls",
        )
    }
    return dict(version=inference.load()[2]["version"], summary=summary, rows=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folders", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    reports = [evaluate(folder, scorer=measure) for folder in args.folders]
    for r in reports:
        print(r["version"], r["summary"])
    args.out.write_text(json.dumps(reports, indent=2))
