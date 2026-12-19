"""Paired questions and independent session checks for Medium depth."""

import argparse
import json
from pathlib import Path

import torch

from backend.app import inference
from backend.app.relevance import words
from training.diversity_eval import dialogue
from training.medium_continue import openings
from training.medium_depth import extensions, wording
from training.medium_expand import variants
from training.topic_eval import evaluate

QUESTIONS = [
    ("Hey there, I'm feeling worn out.", "long day"),
    ("Can you tell me a little story please?", "teacup"),
    ("I feel pretty stressed today.", "weighing"),
    ("I feel a little down today.", "hard"),
    ("I could use a funny joke.", "notebook"),
    ("Could you give me some study tips?", "memory"),
    ("How can I improve my concentration while studying?", "task"),
    ("Help me prepare a grocery list.", "ingredients"),
    ("Can you tell me what the role of DNA is?", "genetic"),
    ("What do plants use sunlight for?", "sugars"),
    ("How do fish take oxygen from water?", "gills"),
    ("What purpose do plant roots serve?", "water"),
    ("Could you explain how a puddle dries up?", "gas"),
    ("What makes rain fall from clouds?", "drops"),
    ("What is the force of gravity in simple words?", "attraction"),
    ("Why does our sky look blue?", "scatter"),
    ("Could you name the largest continent please?", "Asia"),
    ("What does the equator separate?", "halves"),
    ("Can you name the world's largest ocean?", "Pacific"),
    ("What's the biggest hot desert on Earth?", "Sahara"),
    ("Who was independent India's first prime minister?", "Nehru"),
    ("Who ordered the Taj Mahal to be built?", "Shah Jahan"),
    ("When did India get its freedom?", "1947"),
    ("Could you tell me when the UN was founded?", "1945"),
]


def measure(client, parent):
    m, _, meta = inference.load()
    rows = torch.load(parent / "model.pt", weights_only=True, map_location="cpu")[
        "router"
    ]["medium"]
    trained = {
        tuple(words(v))
        for d, qs, _, _ in rows
        for q in qs
        for v in (*openings(q), *variants(q, d))
    }
    trained.update(tuple(words(q)) for _, qs in wording() for q in qs)
    results = []
    for q, fragment in QUESTIONS:
        if tuple(words(q)) in trained:
            raise ValueError(q)
        reply = dialogue(client, [q])[0]
        results.append(
            dict(
                prompt=q,
                fragment=fragment,
                answer=reply["response"],
                passed=reply["source"] == "decoder"
                and fragment.lower() in reply["response"].lower(),
            )
        )
    runs = []
    if m.router.get("extra"):
        pairs = list(extensions())
        for i, (topic, answers) in enumerate(pairs):
            other, more = pairs[(i + 1) % len(pairs)]
            sid = client.post("/sessions", json={}).raise_for_status().json()["id"]

            def ask(step, q, variant=0):
                path = "/chat/regenerate" if variant else "/chat"
                reply = (
                    client.post(
                        path,
                        json=dict(
                            session_id=sid,
                            message=q,
                            previous_state=dict(step=step),
                            variant=variant,
                        ),
                    )
                    .raise_for_status()
                    .json()
                )
                assert reply["transition_id"] == step + 1
                return reply

            try:
                opening = rows[topic][1][0]
                first = ask(0, opening)
                alt = ask(0, opening, 1)
                alternate = (
                    first["response"] == rows[topic][2]
                    and alt["response"] == answers[0]
                    and alt["response_id"] != first["response_id"]
                )
                prompts = [
                    "Go on",
                    "What else?",
                    "Keep going",
                    rows[other][1][0],
                    "Tell me more",
                    "One more thing",
                    "Anything else?",
                ]
                expected = [
                    rows[topic][3],
                    *answers[1:],
                    rows[other][2],
                    rows[other][3],
                    *more[1:],
                ]
                actual = [ask(step, q)["response"] for step, q in enumerate(prompts, 1)]
                stop = ask(8, "Tell me more")["source"] == "clarification"
                runs.append(
                    dict(
                        topic=topic,
                        switch=other,
                        alternate=alternate,
                        stop=stop,
                        matched=[a == b for a, b in zip(actual, expected)],
                        complete=alternate and stop and actual == expected,
                    )
                )
            finally:
                client.delete("/sessions/" + sid).raise_for_status()
    scores = dict(
        questions=sum(r["passed"] for r in results),
        complete=sum(r["complete"] for r in runs),
        alternates=sum(r["alternate"] for r in runs),
    )
    print(scores, flush=True)
    return dict(version=meta["version"], scores=scores, questions=results, dialogs=runs)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--parent", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.write_text(
        json.dumps(evaluate(args.folder, suite=args.parent, scorer=measure), indent=2)
    )
