"""API checks for v13 tone, retained turns and daily intent fallback."""

import argparse
import json
from pathlib import Path

from backend.app import inference
from backend.app.model import keys
from backend.app.reply_heads import predict_tone
from training.diversity_eval import dialogue
from training.indic_daily import course
from training.topic_eval import evaluate

CASES = [
    ("I need help organizing my schedule", "plan", "en"),
    ("Help me with daily planning", "plan", "en"),
    ("Can you help me avoid distractions?", "focus", "en"),
    ("I keep losing focus studying", "focus", "en"),
    ("Give me fun ideas for home", "bored", "en"),
    ("Can you help me apologize sincerely?", "apology", "en"),
    ("I need a checklist for groceries", "shopping", "en"),
    ("Help me pack travel essentials", "packing", "en"),
    ("मुझे दिन व्यवस्थित करना है", "plan", "hi"),
    ("मुझे ध्यान केंद्रित करना है", "focus", "hi"),
    ("किराने का सामान खरीदना है", "shopping", "hi"),
    ("मुझे यात्रा का सामान पैक करना है", "packing", "hi"),
    ("Mujhe apna din plan karna hai", "plan", "mix"),
    ("Dost ko maafi kaise bolu", "apology", "mix"),
    ("Mujhe rashan list banana hai", "shopping", "mix"),
    ("Travel ke liye packing karu", "packing", "mix"),
]
NEGATIVE = [
    "What time is my train?",
    "What is the price of travel insurance?",
    "Will it rain tomorrow?",
    "What is the cost of groceries?",
    "focus on my shopping list and apologize",
    "मेरा टिकट कितने का है?",
    "Packing ka price kya hai?",
    "Kal weather kaisa hai?",
]


def measure(client, _):
    model, _, meta = inference.load()
    expected = {(key, lang): a for key, _, _, lang, _, a, _ in course(True)}
    report = dict(version=meta["version"], examples=[], intents=[], negative=[])

    def check(r):
        scores = r["response_emotion"]
        levels = r["response_emotion_levels"]
        assert set(scores) == set(levels) == set(keys)
        values = predict_tone(model.reply_tone, r["response"])
        for k, v in zip(keys, values, strict=True):
            assert 0 <= scores[k] <= 1 and round(v, 4) == scores[k]
            assert levels[k] == (
                "high"
                if scores[k] >= 0.7
                else "moderate"
                if scores[k] >= 0.35
                else "low"
            )
        return dict(
            text=r["response"], source=r["source"], scores=scores, levels=levels
        )

    for prompts in [
        ["नालंदा", "quiz me", "Delhi", "Bihar"],
        ["Namaste"],
        ["17 + 25"],
        ["Please help me pack a suitcase"],
        ["Who was Ashoka?"],
        ["Kal weather kaisa hai?"],
    ]:
        for q, r in zip(prompts, dialogue(client, prompts), strict=True):
            report["examples"].append(dict(prompt=q, **check(r)))
    for q, key, lang in CASES:
        r = dialogue(client, [q])[0]
        check(r)
        report["intents"].append(
            dict(
                prompt=q,
                answer=r["response"],
                passed=r["response"] == expected[key, lang],
            )
        )
    for q in NEGATIVE:
        r = dialogue(client, [q])[0]
        check(r)
        report["negative"].append(
            dict(prompt=q, answer=r["response"], passed=r["source"] == "clarification")
        )
    sid = client.post("/sessions").raise_for_status().json()["id"]
    try:
        req = dict(session_id=sid, message="Hello", previous_state=dict(step=0))
        check(client.post("/chat", json=req).raise_for_status().json())
        alt = (
            client.post("/chat/regenerate", json=dict(req, variant=1))
            .raise_for_status()
            .json()
        )
        check(alt)
        stored = (
            client.get("/sessions/" + sid)
            .raise_for_status()
            .json()["turns"][-1]["reply"]
        )
        assert check(stored) == check(alt)
        report["regeneration_saved"] = True
    finally:
        client.delete("/sessions/" + sid).raise_for_status()
    report["scores"] = {
        k: sum(row["passed"] for row in report[k]) for k in ["intents", "negative"]
    }
    print(report["scores"])
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.write_text(
        json.dumps(evaluate(args.folder, scorer=measure), indent=2, ensure_ascii=False),
        encoding="utf8",
    )
