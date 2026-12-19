"""Synthetic long conversations using actual local session turns."""

import argparse
import json
from pathlib import Path

from backend.app import inference
from training.diversity_eval import dialogue
from training.episodes import FACTS, NAMES
from training.topic_eval import evaluate


def scenarios():
    for i in range(len(NAMES)):
        (a, x, *_), (b, y, *_), (c, z, *_), (d, w, *_) = [
            NAMES[(i + n) % len(NAMES)] for n in (0, 3, 7, 10)
        ]
        yield [
            ("open", f"Could you explain {x}?", a),
            ("detail", "Can you give me a practical example?", a),
            ("switch", f"Now tell me about {y}", b),
            ("correct", f"No, I meant {z}, not {y}.", c),
            ("detail", "Show me one example of that.", c),
            ("math", "start with 9 then multiply by 4 then subtract 5", "31"),
            ("math", "divide that by two", "31/2"),
            ("switch", f"Let's talk about {w}", d),
            ("detail", "Tell me a little more.", d),
            ("recall", "What was our first topic?", a),
            ("recall", "Which topic came after " + z + "?", d),
            ("recall", "What did we discuss before " + w + "?", c),
        ]


def transfers():
    """Different topic order, wording and arithmetic interruption."""
    for i, (a, _, _, opener) in enumerate(NAMES):
        b, y, *_ = NAMES[(i + 5) % len(NAMES)]
        c, z, *_ = NAMES[(i + 9) % len(NAMES)]
        yield [
            ("open", opener, a),
            ("detail", "Could you illustrate that?", a),
            ("switch", f"Can we talk about {y}?", b),
            ("detail", "Can you show me a concrete example?", b),
            ("math", "14 + 7", "21"),
            ("switch", f"Explain {z} to me.", c),
            ("detail", "What does that look like in practice?", c),
            ("recall", "What was our first topic?", a),
        ]


def measure(client, suite):
    phases = {}
    complete = 0
    failures = []
    for index, case in enumerate(suite()):
        replies = dialogue(client, [q for _, q, _ in case])
        passed = True
        for step, ((phase, prompt, expected), reply) in enumerate(
            zip(case, replies, strict=True), 1
        ):
            assert reply["transition_id"] == step
            row = phases.setdefault(phase, dict(total=0, passed=0))
            row["total"] += 1
            if phase == "recall":
                ok = (
                    reply["source"] == "recap"
                    and (reply["routing"] or {}).get("intent") == expected
                )
            elif phase == "math":
                ok = reply["source"] == "calculator" and reply["response"].endswith(
                    " " + expected
                )
            else:
                ok = reply["response"] == FACTS[expected][3 if phase == "detail" else 2]
            row["passed"] += ok
            if not ok:
                passed = False
                failures.append(
                    dict(
                        case=index,
                        step=step,
                        prompt=prompt,
                        expected=expected,
                        actual=reply["response"],
                    )
                )
        complete += passed
    return dict(
        version=inference.load()[2]["version"],
        phases=phases,
        complete=complete,
        failures=failures,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--transfer", action="store_true")
    args = parser.parse_args()
    reports = [
        evaluate(folder, transfers if args.transfer else scenarios, scorer=measure)
        for folder in args.folders
    ]
    for r in reports:
        print(r["version"], r["phases"], r["complete"])
    args.out.write_text(json.dumps(reports, indent=2))
