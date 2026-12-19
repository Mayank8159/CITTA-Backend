"""Compare the same Medium weights with and without learned routing."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

from backend.app import inference
from backend.app.relevance import words
from training.diversity_eval import dialogue
from training.medium_continue import openings
from training.topic_eval import evaluate

# Prompts and expected answer fragments are private to evaluation.
PROBES = [
    ("Could you briefly describe gravity?", "attraction"),
    ("I want to know about evaporation.", "gas"),
    ("What exactly is a rainbow?", "colors"),
    ("Please tell me more about friction.", "sliding"),
    ("Explain the role of the heart.", "pumps"),
    ("I want to know about photosynthesis.", "carbon dioxide"),
    ("Could you briefly explain DNA?", "genetic"),
    ("Can you describe how digestion works?", "absorb"),
    ("Which city is India's capital?", "New Delhi"),
    ("Could you give me the capital of Canada?", "Ottawa"),
    ("I would like to know about the equator.", "latitude"),
    ("Can you explain what a desert is?", "precipitation"),
    ("When exactly did the Berlin Wall fall?", "1989"),
    ("Who was the first prime minister of independent India?", "Nehru"),
    ("What year did World War II end?", "1945"),
    ("Tell me about the Industrial Revolution briefly.", "machine"),
    ("I am really stressed today.", "weighing"),
    ("I'm so happy today!", "glad"),
    ("Hey there, I feel a bit lonely.", "lonely"),
    ("Do you have a funny joke?", "notebook"),
    ("Could you help me plan out my day?", "priority"),
    ("Tell me how to organize my files.", "project"),
    ("I want to learn English.", "practice"),
    ("Can you help me with my shopping list?", "ingredients"),
]
ADDED = [
    ("Could you describe inertia?", "motion"),
    ("What is density in simple words?", "mass"),
    ("Explain what a mixture is.", "substances"),
    ("What do the roots of plants do?", "water"),
    ("What is a seed in simple terms?", "plant"),
    ("Could you tell me what mammals are?", "milk"),
    ("Could you define a glacier?", "ice"),
    ("Please explain what a river delta is.", "sediment"),
    ("Tell me about latitude please.", "degrees"),
    ("Can you name India's first president?", "Prasad"),
    ("When did the United Nations begin?", "1945"),
    ("How should I plan my week?", "events"),
    ("How can I take notes?", "example"),
    ("How should I pick a hobby?", "project"),
    ("I'm really proud of myself.", "accomplish"),
    ("Hey, I had a very busy day.", "day"),
]
NEGATIVE = [
    "When did the Taj Mahal open?",
    "What is the density of iron?",
    "What year did World War III start?",
    "What is the capital of Atlantis today?",
    "What is the capital of Canada and Mexico?",
    "How much does a magnet cost?",
    "What is the speed of sound?",
    "When is the next flight to Paris?",
    "What is the difference between gravity and friction?",
    "What is the population of Canada?",
    "Does the heart have bones?",
    "Who is the current president of India?",
    "Who was the first prime minister of Canada?",
    "What are the roots of a quadratic equation?",
    "I am not lonely.",
    "What is the DNA of a plant?",
]


def compare(client, _):
    model, _, meta = inference.load()
    matcher = model.router.get("matcher")
    if not matcher:
        raise ValueError("Expected checkpoint with a learned matcher")
    trained = {
        tuple(words(text))
        for _, prompts, _, _ in model.router["medium"]
        for q in prompts
        for text in openings(q)
    }
    reserved = [q for q, _ in PROBES + ADDED] + NEGATIVE
    if any(tuple(words(q)) in trained for q in reserved):
        raise ValueError("Evaluation question overlaps training")
    groups = {}
    for group, cases in (
        ("familiar", PROBES),
        ("added", ADDED),
        ("unsupported", [(q, None) for q in NEGATIVE]),
    ):
        rows = []
        for q, expected in cases:
            row = dict(prompt=q, expected=expected)
            for label, setting in [("rules", None), ("combined", matcher)]:
                with patch.dict(model.router, matcher=setting):
                    reply = dialogue(client, [q])[0]
                row[label] = reply["response"]
                row[label + "_pass"] = (
                    reply["source"] == "clarification"
                    if expected is None
                    else reply["source"] != "clarification"
                    and expected.lower() in reply["response"].lower()
                )
            rows.append(row)
        groups[group] = rows
    summary = {
        group: {
            label: sum(row[label + "_pass"] for row in rows)
            for label in ("rules", "combined")
        }
        for group, rows in groups.items()
    }
    print(summary)
    return dict(version=meta["version"], summary=summary, groups=groups)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.write_text(json.dumps(evaluate(args.folder, scorer=compare), indent=2))
