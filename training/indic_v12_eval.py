"""Score v12 via isolated API sessions, including all earlier Indic checks."""

import argparse
import json
from pathlib import Path

from training.diversity_eval import dialogue
from training.indic_daily import course
from training.indic_practice import practice
from training.indic_v11_eval import measure
from training.topic_eval import evaluate

SHORT = {
    "ashoka": ("मौर्य वंश", "Mauryan dynasty"),
    "gandhi": ("अहिंसा", "non-violence"),
    "nalanda": ("बिहार में", "I think Bihar"),
    "qutb": ("दिल्ली", "New Delhi"),
    "gita": ("कृष्ण और अर्जुन", "Arjun aur Krishna"),
    "bhakti": ("भजन गाना", "singing bhajans"),
    "buddha": ("बोधगया", "Bodh Gaya"),
    "buddhism": ("गौतम बुद्ध", "Gautama Buddha"),
    "mahavira": ("महावीर", "Mahavira"),
    "jain": ("अहिंसा", "Ahimsa"),
    "diwali": ("महावीर का निर्वाण", "Mahavira"),
    "study": ("अपने शब्दों में समझाना", "Active recall"),
}
DEVELOPMENT = [
    ("Could you help me organize my day?", "plan", "en"),
    ("How can I stay focused?", "focus", "en"),
    ("I'm bored, what now?", "bored", "en"),
    ("Please help me say sorry", "apology", "en"),
    ("Make a grocery shopping list please", "shopping", "en"),
    ("Can you make a travel checklist?", "packing", "en"),
    ("मुझे आज का प्लान बताओ", "plan", "hi"),
    ("पढ़ाई में ध्यान कैसे लगाऊँ?", "focus", "hi"),
    ("मुझे कुछ मज़ेदार बताओ", "bored", "hi"),
    ("मुझे बताओ सॉरी कैसे बोलूँ", "apology", "hi"),
    ("Rashan ki list banao please", "shopping", "mix"),
    ("Trip ki packing kaise karoon?", "packing", "mix"),
]


FRESH = [
    ("Can you help me organise my day please?", "plan", "en"),
    ("How do I concentrate?", "focus", "en"),
    ("I feel bored", "bored", "en"),
    ("I want to apologize to my friend", "apology", "en"),
    ("मुझे राशन की लिस्ट बनाओ", "shopping", "hi"),
    ("सफ़र में क्या ले जाऊँ जी?", "packing", "hi"),
    ("मेरा ध्यान बार बार भटकता है", "focus", "hi"),
    ("मुझे बोरियत हो रही है", "bored", "hi"),
    ("Please aaj ka plan batao", "plan", "mix"),
    ("Dost ko sorry kaise bolu?", "apology", "mix"),
    ("Mujhe packing kaise karoon batao", "packing", "mix"),
    ("Please grocery list kaise banau?", "shopping", "mix"),
]


def score(client, parent):
    report = measure(client, parent)
    groups = report["groups"]

    def record(label, qs, replies, ok):
        groups.setdefault(label, []).append(
            dict(prompts=qs, answers=[r["response"] for r in replies], passed=ok)
        )

    daily = {}
    for i, (key, _, _, lang, questions, a, b) in enumerate(course(True)):
        if key in SHORT and lang != "en":
            hi = lang == "hi"
            qs = [questions[0], "quiz me", SHORT[key][0 if hi else 1]]
            rs = dialogue(client, qs)
            quiz, answer = practice()[i]
            record(
                "grading",
                qs,
                rs,
                [r["response"] for r in rs]
                == [a, quiz, ("सही जवाब! " if hi else "Sahi jawab! ") + answer],
            )
        elif key in {"plan", "focus", "bored", "apology", "shopping", "packing"}:
            daily[key, lang] = a
            qs = [questions[0], "tell me more"]
            rs = dialogue(client, qs)
            record("daily", qs, rs, [r["response"] for r in rs] == [a, b])
    for q, key, lang in DEVELOPMENT + FRESH:
        rs = dialogue(client, [q])
        record(
            "independent" if (q, key, lang) in FRESH else "development",
            [q],
            rs,
            rs[0]["response"] == daily[key, lang],
        )
    for wrong in [
        "Delhi",
        "Bihar or Delhi",
        "not Bihar",
        "बिहार नहीं",
        "Bihar and Punjab",
        "Bihar 2020",
    ]:
        qs = ["नालंदा", "quiz me", wrong, "Bihar"]
        rs = dialogue(client, qs)
        expected = "यह सही नहीं" if wrong == "Delhi" else "मैं यह जवाब"
        record(
            "retry",
            qs,
            rs,
            rs[2]["response"].startswith(expected)
            and rs[3]["response"].startswith("सही जवाब!"),
        )
    for q in [
        "How much do groceries cost today?",
        "Plan my trip to Japan",
        "दाल का दाम क्या है?",
        "Mera flight ticket kab hai?",
    ]:
        rs = dialogue(client, [q])
        record("unrelated", [q], rs, rs[0]["source"] == "clarification")
    report["scores"] = {
        label: sum(r["passed"] for r in rows) for label, rows in groups.items()
    }
    print(report["scores"])
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.write_text(
        json.dumps(evaluate(args.folder, scorer=score), ensure_ascii=False, indent=2),
        encoding="utf8",
    )
