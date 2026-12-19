"""CPU-only evaluation. Separate free decoding from bounded response retrieval."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException

from backend.app import inference
from training.diversity_eval import dialogue
from training.medium_cases import CASES as DEVELOPMENT
from training.medium_cases import OUTSIDE, UNSEEN
from training.topic_eval import evaluate

CASES = [
    ("Hey, how are you doing?", "ready to chat"),
    ("Could you tell me a short story please?", "teacup"),
    ("I'm overwhelmed.", "weighing"),
    ("What is gravity in simple terms?", "attraction"),
    ("Could you explain why the sky is blue?", "scatter"),
    ("Can you explain evaporation for me?", "gas"),
    ("What does photosynthesis mean?", "carbon dioxide"),
    ("Tell me about DNA please.", "genetic"),
    ("Could you explain what the heart does?", "pumps"),
    ("What's Japan's capital?", "Tokyo"),
    ("What is the capital city of Australia?", "Canberra"),
    ("Which is the largest ocean on Earth?", "Pacific"),
    ("Tell me when India became independent.", "1947"),
    ("Can you tell me who built the Taj Mahal?", "Shah Jahan"),
    ("When was World War Two?", "1945"),
    ("How should I plan my day?", "priority"),
    ("Could you help me plan groceries?", "ingredients"),
    ("How can I tidy up my bedroom?", "laundry"),
]
FRESH = [
    ("Hello CITTA, could you tell me a joke?", "notebook"),
    ("I'm feeling pretty lonely tonight.", "lonely"),
    ("I have some exciting news!", "happened"),
    ("Can you describe an atom in simple words?", "element"),
    ("How come our clothes dry outside?", "gas"),
    ("Could you tell me what DNA stands for?", "acid"),
    ("What is a mitochondrion in simple terms?", "ATP"),
    ("Do you know the capital city of Kenya?", "Nairobi"),
    ("Which country has Tokyo as its capital?", "Japan"),
    ("Who was India's first prime minister please?", "Nehru"),
    ("What year did India gain independence?", "1947"),
    ("What is the best way to pack for a trip?", "clothes"),
]
UNKNOWN = [
    "What is the capital of Atlantis?",
    "Who won the game today?",
    "What is the weather in Paris right now?",
    "Why is the sky blue on Mars?",
]


def measure(client, _):
    model, _, info = inference.load()
    results = []
    for prompt, expected in CASES:
        reply = dialogue(client, [prompt])[0]
        with patch.object(model, "router", None):
            try:
                raw = inference.respond(prompt, inference.cognitive(), [], [], 0.65, 0)[
                    0
                ]["response"]
            except HTTPException as exc:
                if exc.status_code != 422:
                    raise
                raw = ""
        results.append(
            dict(
                prompt=prompt,
                expected=expected,
                answer=reply["response"],
                matched=expected.lower() in reply["response"].lower(),
                decoder_exact=raw == reply["response"]
                and reply["source"] != "clarification",
            )
        )
    fresh = []
    for prompt, expected in FRESH:
        reply = dialogue(client, [prompt])[0]
        fresh.append(
            dict(
                prompt=prompt,
                expected=expected,
                answer=reply["response"],
                matched=expected.lower() in reply["response"].lower(),
            )
        )
    extra = {}
    for name, questions in [("development", DEVELOPMENT), ("unseen", UNSEEN)]:
        rows = []
        for prompt, expected in questions:
            reply = dialogue(client, [prompt])[0]
            rows.append(
                dict(
                    prompt=prompt,
                    expected=expected,
                    answer=reply["response"],
                    matched=expected.lower() in reply["response"].lower(),
                )
            )
        extra[name] = rows
    outside = [
        dialogue(client, [q])[0]["source"] == "clarification" for q in UNKNOWN + OUTSIDE
    ]
    turns = dialogue(
        client,
        [
            "What is DNA?",
            "Tell me more",
            "What is gravity?",
            "Go on",
            "3 + 4",
            "Tell me more",
        ],
    )
    checks = [
        fragment in turn["response"]
        for turn, fragment in zip(
            turns, ["genetic", "bases", "attraction", "Moon", "7", "Which topic"]
        )
    ]
    return dict(
        version=info["version"],
        matched=sum(r["matched"] for r in results),
        decoder_exact=sum(r["decoder_exact"] for r in results),
        cases=results,
        extra=extra,
        extra_matches={
            name: sum(r["matched"] for r in rows) for name, rows in extra.items()
        },
        fresh=fresh,
        fresh_matches=sum(r["matched"] for r in fresh),
        outside=outside,
        context=checks,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    report = evaluate(args.folder, scorer=measure)
    args.out.write_text(json.dumps(report, indent=2))
    print({k: v for k, v in report.items() if k not in {"cases", "fresh", "extra"}})
    print([r["prompt"] for r in report["cases"] if not r["matched"]])
