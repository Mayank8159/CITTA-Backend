"""Additional synthetic stress probes with near-topic distractors and indirect wording."""

import json
from pathlib import Path

from backend.app import inference
from training.episodes import FACTS

STRESS = {
    "unknown": [
        "how much memory is installed on this laptop",
        "what is the attention span of a goldfish",
        "how do i redeem a train ticket",
        "where can i buy a subway token",
        "what is my credit rating",
        "is the library open for study tonight",
        "how do i reset a forgotten privacy pin",
        "can you debug my car engine",
    ],
    "clarify": [
        "would you mind doing that for me",
        "i need something",
        "which of those",
        "can we change it",
    ],
    "memory": ["what role does memory play in a chat"],
    "study": ["i have a test next week and need revision tips"],
    "privacy": ["are you keeping a copy of what i say"],
    "focus": ["my mind wanders whenever i try to focus"],
    "code": ["my code crashes and i need help finding the bug"],
    "feedback": ["does a thumbs up improve the way you answer"],
    "attention": ["what does a language model pay attention to"],
    "token": ["what is the meaning of a text token"],
}


def measure(folder):
    inference.root = folder
    inference.load.cache_clear()
    result = []
    for topic, questions in STRESS.items():
        for q in questions:
            a, h = inference.respond(q, inference.cognitive(), [], [], 0.65, 0)
            first = a["response"]
            b, _ = inference.respond(
                "could you give me more detail",
                a["transition"]["current"],
                h,
                [dict(description=q + " " + first, tags=[])],
                0.65,
                0,
            )
            result.append(
                dict(
                    prompt=q,
                    topic=topic,
                    reply=first,
                    followup=b["response"],
                    exact=first == FACTS[topic][2],
                    both=first == FACTS[topic][2] and b["response"] == FACTS[topic][3],
                )
            )
    return dict(
        version=inference.load()[2]["version"],
        first=sum(r["exact"] for r in result),
        both=sum(r["both"] for r in result),
        rows=result,
    )


if __name__ == "__main__":
    import sys

    results = [measure(Path(f)) for f in sys.argv[1:]]
    for row in results:
        print(row["version"], row["first"], row["both"])
    Path("docs/results/relevance-stress.json").write_text(json.dumps(results, indent=2))
