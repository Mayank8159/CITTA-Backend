"""Local-only conversation checks with generated follow-ups and real session storage."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.app import inference
from backend.app.main import app
from training.episodes import FACTS, NAMES
from training.semantic_cases import holdout, semantic_cases
from training.stress_eval import STRESS

TRANSITIONS = (
    "On a different note, could we discuss {}?",
    "Moving on, what about {}?",
    "Changing the subject, tell me about {}.",
    "Let's turn to {} now.",
)
RETURNS = (
    "Can we go back to our previous topic?",
    "Revisit the earlier subject please.",
    "Back to the last topic.",
)
DISTRACTORS = (
    "my phone memory capacity",
    "a parking token",
    "a camera focus ring",
    "my building access code",
    "a bank privacy PIN",
    "the attention span of a puppy",
)


def cases():
    for i, (first, label, *_) in enumerate(NAMES):
        second, other, *_ = NAMES[(i + 5) % len(NAMES)]
        yield [
            ("opening", f"Explain {label}", first),
            ("switch", TRANSITIONS[i % len(TRANSITIONS)].format(other), second),
            ("detail", "give me an example", second),
            ("return", RETURNS[i % len(RETURNS)], first),
        ]
    for i, text in enumerate(DISTRACTORS):
        yield [("unrelated", TRANSITIONS[i % len(TRANSITIONS)].format(text), "unknown")]
    for text in STRESS["unknown"]:
        yield [("stress", text, "unknown")]
    for text in RETURNS:
        yield [("no_history", text, "clarify")]


def fresh_cases():
    changes = (
        "On a new topic, could you explain {} to me?",
        "I'd like to hear about {} instead.",
        "Let's move on to {} please.",
        "Switching topics here, what is {}?",
    )
    returns = (
        "Let's go back to the earlier subject.",
        "Could we return to our previous topic please?",
        "What were we discussing before this?",
        "Can we revisit that last subject?",
    )
    for i, (first, label, *_) in enumerate(NAMES):
        second, other, *_ = NAMES[(i + 7) % len(NAMES)]
        yield [
            ("opening", f"Tell me about {label}", first),
            ("switch", changes[i % 4].format(other), second),
            ("return", returns[i % 4], first),
        ]
    for subject in (
        "a memory card for photography",
        "the code on a gift voucher",
        "my phone unlock password",
        "a railway ticket token",
        "a privacy screen",
        "focus on a microscope",
        "an expired access token",
        "the postal code for Sydney",
        "RAM memory prices",
        "a car engine warning code",
        "the feedback noise from my microphone",
        "the learning rate of a puppy",
    ):
        yield [("unrelated", f"Tell me about {subject}", "unknown")]


def measure(client, suite):
    rows = []
    for case in suite():
        sid = client.post("/sessions").raise_for_status().json()["id"]
        try:
            for step, (phase, message, topic) in enumerate(case):
                payload = dict(
                    session_id=sid, previous_state={"step": step}, message=message
                )
                reply = client.post("/chat", json=payload).raise_for_status().json()
                intent = (reply["routing"] or {}).get("intent")
                expected = FACTS[topic][3 if phase == "detail" else 2]
                if phase == "choice":
                    options = (
                        message.removeprefix("Can you explain ")
                        .removeprefix("Would you describe ")
                        .rstrip("?")
                        .removesuffix(" please")
                    )
                    expected = f"Which would you like to explore first, {options}?"
                elif phase == "recap":
                    label = (
                        case[0][1]
                        .removeprefix("explain ")
                        .removeprefix("Could you explain ")
                        .removesuffix(" to me please?")
                    )
                    expected = (
                        f"We were discussing {label}. Would you like to return to it?"
                    )
                elif phase == "missing":
                    expected = (
                        "I can't identify an earlier topic here. Which one did you mean?"
                        if message.startswith("what")
                        else "Which topics are you choosing between?"
                    )
                rows.append(
                    dict(
                        phase=phase,
                        prompt=message,
                        expected=topic,
                        intent=intent,
                        routed=intent == ("followup" if phase == "detail" else topic),
                        exact=reply["response"] == expected,
                        source=reply["source"],
                    )
                )
        finally:
            client.delete("/sessions/" + sid).raise_for_status()
    summary = {}
    for row in rows:
        counts = summary.setdefault(row["phase"], dict(n=0, routed=0, exact=0))
        counts["n"] += 1
        for key in ("routed", "exact"):
            counts[key] += row[key]
    return dict(version=inference.load()[2]["version"], summary=summary, rows=rows)


def evaluate(folder, suite=cases, scorer=measure):
    with (
        TemporaryDirectory() as tmp,
        patch.object(inference, "root", folder),
        patch.dict(
            os.environ,
            CITTA_TABLE="",
            CITTA_DB=str(Path(tmp) / "test.sqlite"),
            CITTA_TOKENS="local-evaluation",
        ),
    ):
        inference.load.cache_clear()
        try:
            with TestClient(
                app, headers={"Authorization": "Bearer local-evaluation"}
            ) as client:
                return scorer(client, suite)
        finally:
            inference.load.cache_clear()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    suite = parser.add_mutually_exclusive_group()
    suite.add_argument("--fresh", action="store_true")
    suite.add_argument("--semantic", action="store_true")
    suite.add_argument("--holdout", action="store_true")
    args = parser.parse_args()
    results = [
        evaluate(
            folder,
            holdout
            if args.holdout
            else semantic_cases
            if args.semantic
            else fresh_cases
            if args.fresh
            else cases,
        )
        for folder in args.folders
    ]
    for result in results:
        print(result["version"], result["summary"])
    args.out.write_text(json.dumps(results, indent=2))
