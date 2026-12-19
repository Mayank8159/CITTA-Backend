"""End-to-end evaluation of the local India export using isolated sessions."""

import argparse
import json
from pathlib import Path

from backend.app import inference
from backend.app.india import COURSE, READINGS
from backend.app.relevance import words
from training.diversity_eval import dialogue
from training.india_cases import FRESH, OPENINGS, OUTSIDE, RESERVED
from training.medium_india import india_rows
from training.topic_eval import evaluate

CHAINS = [
    [("Ashoka", "ashoka"), ("Who founded his empire?", "maurya empire")],
    [("Akbar", "akbar"), ("Who founded his empire?", "mughal empire")],
    [("Mahatma Gandhi", "mahatma gandhi"), ("What was his salt march?", "salt march")],
    [("Hinduism", "hinduism"), ("Its scriptures?", "vedas")],
    [
        ("The Buddha", "buddha"),
        ("What did he teach?", "four noble truths"),
        ("What path?", "eightfold path"),
    ],
    [("Mahavira", "mahavira"), ("What did he teach?", "five vows of jainism")],
    [
        ("What is dharma?", "what is dharma"),
        ("In Hinduism?", "dharma in hinduism"),
        ("What about Buddhism?", "dharma in buddhism"),
    ],
    [
        ("What are the Three Jewels?", "what are the three jewels"),
        ("Jainism", "three jewels of jainism"),
        ("What about Buddhism?", "three jewels of buddhism"),
    ],
]


def measure(client, _):
    lessons = list(india_rows())
    trained = {tuple(words(q)) for _, qs, _, _ in lessons for q in qs}
    if any(tuple(words(p)) in trained for p, _ in FRESH + RESERVED):
        raise ValueError("Test wording overlaps training")
    results = {}

    def check(pairs):
        replies = dialogue(client, [p for p, _ in pairs])
        turns = []
        for (prompt, key), reply in zip(pairs, replies):
            if key is None:
                ok = reply["source"] == "clarification"
            else:
                i = COURSE.index(key)
                ok = (
                    reply["response"]
                    == lessons[i][3 if prompt == "Tell me more" else 2]
                    and reply["source"] == "decoder"
                    and reply["reference"] == READINGS[i]
                )
            turns.append(
                dict(prompt=prompt, target=key, answer=reply["response"], passed=ok)
            )
        return dict(turns=turns, passed=all(t["passed"] for t in turns))

    for label, probe in [
        ("development", OPENINGS),
        ("earlier", FRESH),
        ("reserved", RESERVED),
        ("outside", [(p, None) for p in OUTSIDE]),
    ]:
        results[label] = [check([case]) for case in probe]
    results["chains"] = [check(chain) for chain in CHAINS]
    results["lessons"] = [check([(key, key), ("Tell me more", key)]) for key in COURSE]
    scores = {k: sum(r["passed"] for r in rows) for k, rows in results.items()}
    print(scores, flush=True)
    return dict(version=inference.load()[2]["version"], scores=scores, results=results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.write_text(json.dumps(evaluate(args.folder, scorer=measure), indent=2))
