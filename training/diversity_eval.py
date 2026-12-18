"""Evaluate generated examples and arithmetic on isolated local API sessions."""

import argparse
import json
from pathlib import Path

from backend.app import inference
from training.alternatives import EXAMPLES
from training.diversity import sequences
from training.episodes import FACTS, NAMES
from training.topic_eval import evaluate

MATH = [
    [
        ("start with 12, add 3, then multiply by 2", "30"),
        ("divide that by 4", "15/2"),
        ("subtract 2 from that", "11/2"),
    ],
    [("0.1 + 0.2", "3/10"), ("multiply that by ten", "3")],
    [("start with twenty then subtract 5 then divide by 3", "5")],
    [("start with -2, multiply by 3, add 1", "-5")],
    [("start with 5 then divide by 0", "Division by zero is undefined.")],
    [("2 + 3 * 4", "14"), ("add 6 to that", "20")],
]


def dialogue(client, messages):
    sid = client.post("/sessions").raise_for_status().json()["id"]
    try:
        replies = []
        for i, message in enumerate(messages):
            result = client.post(
                "/chat",
                json=dict(session_id=sid, message=message, previous_state={"step": i}),
            )
            replies.append(result.raise_for_status().json())
        return replies
    finally:
        client.delete("/sessions/" + sid).raise_for_status()


def measure(client, _):
    labels = {k: v for k, v, *_ in NAMES}
    rows = []
    for case in sequences("test"):
        prior, topic = case["group"].split("/")
        prompts = [
            f"Describe {labels[prior]}",
            f"Now explain {labels[topic]}",
            "Could you give an example?",
            "Show me another example please",
            "Can you provide one more example?",
        ]
        results = dialogue(client, prompts)
        answers = [r["response"] for r in results[2:]]
        refs = [FACTS[topic][3], *EXAMPLES[topic]]
        rows.append(
            dict(
                topic=topic,
                answers=answers,
                distinct=len(set(answers)),
                recognized=len(set(answers) & set(refs)),
                ordered=answers == refs,
                decoder=all(r["source"] == "decoder" for r in results[2:]),
            )
        )
    math = []
    for case in MATH:
        replies = dialogue(client, [q for q, _ in case])
        for (q, expected), reply in zip(case, replies):
            math.append(
                dict(
                    prompt=q,
                    expected=expected,
                    response=reply["response"],
                    correct=reply["source"] == "calculator"
                    and reply["response"].endswith("· " + expected),
                )
            )
    summary = dict(
        distinct=sum(r["distinct"] for r in rows),
        recognized=sum(r["recognized"] for r in rows),
        ordered=sum(r["ordered"] for r in rows),
        math=sum(r["correct"] for r in math),
    )
    return dict(
        version=inference.load()[2]["version"],
        summary=summary,
        rows=rows,
        arithmetic=math,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    results = [evaluate(folder, scorer=measure) for folder in args.folders]
    for r in results:
        print(r["version"], r["summary"])
    args.out.write_text(json.dumps(results, indent=2))
