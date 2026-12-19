"""Score decoder fidelity separately from end-to-end question handling."""

import argparse
import json
from pathlib import Path

import torch

from backend.app import inference
from backend.app.medium import respond_medium
from backend.app.medium_generation import select
from backend.app.relevance import words
from training.diversity_eval import dialogue
from training.medium_cases import OUTSIDE
from training.medium_compare import ADDED, NEGATIVE, PROBES
from training.medium_continue import openings
from training.medium_depth import extensions, wording
from training.medium_eval import CASES, UNKNOWN
from training.medium_expand import variants
from training.topic_eval import evaluate

FRESH = [
    ("Could you describe what gravity is?", "attraction"),
    ("What is evaporation in simple words please?", "gas"),
    ("Can you describe why the sky looks blue?", "scatter"),
    ("Can you tell me what a mammal is?", "milk"),
    ("What's the purpose of plant roots?", "water"),
    ("How do fish get oxygen?", "gills"),
    ("What is Japan's capital city?", "Tokyo"),
    ("Please tell me the capital of Brazil.", "Brasilia"),
    ("Could you describe what a glacier is?", "ice"),
    ("Who became India's first president?", "Prasad"),
    ("What year was the UN founded?", "1945"),
    ("Who commissioned the Taj Mahal in Agra?", "Shah Jahan"),
    ("What can I do to take better notes?", "example"),
    ("Could you help me plan my week please?", "events"),
    ("How can I choose a new hobby?", "project"),
    ("Hi there, I'm feeling low.", "hard"),
    ("I am feeling so tired.", "day"),
    ("I have some wonderful news today!", "happened"),
]


def measure(client, parent):
    m, t, info = inference.load()
    prior = torch.load(parent / "model.pt", weights_only=True, map_location="cpu")
    if info["parent"] != inference.digest(parent / "model.pt") or "medium" in m.router:
        raise ValueError("Expected parent and reply-free checkpoint")
    rows = tuple((d, tuple(p), a, b) for d, p, a, b in prior["router"]["medium"])
    if info.get("india_lessons"):
        from training.medium_india import india_rows

        rows += tuple((d, tuple(p), a, b) for d, p, a, b in india_rows())
    training = {
        tuple(words(v))
        for d, qs, _, _ in rows
        for q in qs
        for v in (*openings(q), *variants(q, d))
    }
    if any(tuple(words(q)) in training for q, _ in FRESH):
        raise ValueError("Fresh questions overlap a training variant")
    routes = [
        (q, select(m.router, q, [], 0, info["version"]) == 2 * i)
        for i, (_, qs, _, _) in enumerate(rows)
        for q in qs
    ]
    targets = [a for row in rows for a in row[2:]]
    if m.router.get("extra"):
        for topic, answers in extensions():
            assert m.router["extra"][topic] == len(targets)
            targets.extend(answers)
        routes.extend(
            (q, select(m.router, q, [], 0, info["version"]) == 2 * i)
            for i, qs in wording()
            for q in qs
        )
    if info.get("composition") == "facts-v1":
        from training.medium_v7 import additional

        routes.extend(
            (q, select(m.router, q, [], 0, info["version"]) == 2 * i)
            for i, qs in additional()
            for q in qs
        )
    assert len(targets) == len(m.router["codes"])
    failures = []
    for i, code in enumerate(m.router["codes"]):
        generated = t.decode(
            m.generate(
                [4],
                code[None],
                t.get_vocab_size(),
                penalty=0,
                reuse_prefix=True,
                length=info.get("decode_limit", 32),
            )
        ).strip()
        target = targets[i]
        if generated != target:
            failures.append(dict(index=i, expected=target, actual=generated))
    groups = {}
    for name, cases in [
        ("prior", CASES),
        ("comparison", PROBES + ADDED),
        ("fresh", FRESH),
        ("unsupported", [(q, None) for q in UNKNOWN + OUTSIDE + NEGATIVE]),
    ]:
        results = []
        for q, fragment in cases:
            reply = dialogue(client, [q])[0]
            expected = respond_medium(
                rows, q, [], 0, expanded=True, matcher=prior["router"]["matcher"]
            )[0].text
            results.append(
                dict(
                    prompt=q,
                    answer=reply["response"],
                    source=reply["source"],
                    passed=(
                        reply["source"] == "decoder"
                        and fragment.lower() in reply["response"].lower()
                    )
                    if fragment
                    else reply["source"] == "clarification",
                    exact=reply["source"] == "decoder"
                    and reply["response"] == expected,
                )
            )
        groups[name] = results
    conversations = []
    for subjects in [
        ("gravity", "photosynthesis"),
        ("what is a glacier", "what is density"),
        ("what is DNA", "capital of Japan"),
        ("what is friction", "what is a cell"),
        ("what is inertia", "how do i take notes"),
        ("what is a seed", "what is latitude"),
    ]:
        prompts = [
            subjects[0],
            "Tell me more",
            subjects[1],
            "Go on",
            "3 + 4",
            "Tell me more",
        ]
        replies = dialogue(client, prompts)
        expected = []
        for subject in subjects:
            hit = respond_medium(
                rows, subject, [], 0, expanded=True, matcher=prior["router"]["matcher"]
            )[0]
            detail = next(b for _, _, a, b in rows if a == hit.text)
            expected.extend([hit.text, detail])
        answers = [r["response"] for r in replies]
        passed = [
            replies[i]["source"] == "decoder" and answers[i] == expected[i]
            for i in range(4)
        ] + [answers[4].endswith("7"), replies[5]["source"] == "clarification"]
        conversations.append(dict(prompts=prompts, answers=answers, passed=passed))
    scores = {name: sum(r["passed"] for r in items) for name, items in groups.items()}
    scores.update(
        routes_correct=sum(ok for _, ok in routes),
        prior_exact=sum(r["exact"] for r in groups["prior"]),
        codes_exact=len(targets) - len(failures),
        conversations=sum(all(r["passed"]) for r in conversations),
    )
    print(scores, flush=True)
    return dict(
        version=info["version"],
        scores=scores,
        failures=failures,
        missed_routes=[q for q, ok in routes if not ok],
        groups=groups,
        conversations=conversations,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--parent", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    args.out.write_text(
        json.dumps(evaluate(args.folder, suite=args.parent, scorer=measure), indent=2)
    )
