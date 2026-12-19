"""Direct comparisons through isolated HTTP sessions for Small."""

import argparse
import json
from pathlib import Path

from backend.app import inference
from training.breadth_cases import OPENINGS, OUTSIDE, PAIRS, TRANSFER
from training.breadth_data import teaching_material
from training.diversity_eval import dialogue
from training.topic_eval import evaluate


def measure(client, _):
    material = teaching_material()
    rows = []

    def score(group, prompts, checks):
        replies = dialogue(client, prompts)
        passed = [bool(check(r)) for r, check in zip(replies, checks, strict=True)]
        rows.append(
            dict(
                group=group,
                prompts=prompts,
                replies=[r["response"] for r in replies],
                passed=passed,
            )
        )

    def answer(topic, idx=0):
        return lambda r: r["response"] == material[topic][idx]

    for topic, prompt in OPENINGS:
        score(
            "openings" if len(material[topic]) == 2 else "new",
            [prompt, "Can you give an example?"],
            [answer(topic), answer(topic, 1)],
        )
    for topic, prompt in TRANSFER:
        score(
            "transfer",
            [prompt, "Please show a practical example."],
            [answer(topic), answer(topic, 1)],
        )
    for prompt, first, second in PAIRS:
        score(
            "pairs",
            [
                prompt,
                "The second one",
                "Give me an example.",
                "What about the other one?",
                "An example of the first please",
            ],
            [
                lambda r: (
                    all(material[k][0] in r["response"] for k in (first, second))
                    and r["routing"]["choices"] == [first, second]
                ),
                answer(second),
                answer(second, 1),
                answer(first),
                answer(first, 1),
            ],
        )
    for prompt in OUTSIDE:
        score(
            "outside",
            [prompt],
            [
                lambda r: (
                    (r["routing"] or {}).get("decision")
                    in {"unsupported", "clarification"}
                )
            ],
        )
    summary = {}
    for group in ("openings", "new", "transfer", "pairs", "outside"):
        cases = [r["passed"] for r in rows if r["group"] == group]
        summary[group] = dict(
            first=sum(row[0] for row in cases),
            complete=sum(map(all, cases)),
            turns=sum(map(sum, cases)),
            total=sum(map(len, cases)),
        )
    return dict(version=inference.load()[2]["version"], summary=summary, rows=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folders", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    results = []
    for folder in args.folders:
        report = evaluate(folder, scorer=measure)
        print(report["version"], report["summary"], flush=True)
        results.append(report)
    args.out.write_text(json.dumps(results, indent=2))
