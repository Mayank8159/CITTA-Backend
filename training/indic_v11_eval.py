"""Check all four-turn practice sequences, switches and new wordings."""

import argparse
import json
from pathlib import Path

from training.diversity_eval import dialogue
from training.indic_data import lessons
from training.indic_practice import practice
from training.indic_v10_eval import score
from training.topic_eval import evaluate

FRESH = [
    ("गौतम बुद्ध के संबंध में बताइए", "buddha", "hi"),
    ("भक्ति किसे कहते हैं?", "bhakti", "hi"),
    ("कुतुब मीनार कितनी ऊंची है?", "qutb", "hi"),
    ("भगवान महावीर का परिचय दीजिए", "mahavira", "hi"),
    ("कब भारत को आजादी मिली थी?", "independence", "hi"),
    ("सम्राट अशोक के विषय में समझाइए", "ashoka", "hi"),
    ("Bhakti ka kya matlab hai ji?", "bhakti", "mix"),
    ("Jain dharm kise kahte hain?", "jain", "mix"),
    ("Mujhe Mahatma Gandhi ke vishay mein batao", "gandhi", "mix"),
    ("Nalanda kis jagah par tha?", "nalanda", "mix"),
    ("Qutub Minar kitni oonchi hai?", "qutb", "mix"),
    ("Mujhe exam preparation tips do", "study", "mix"),
]


def measure(client, parent):
    result = score(client, parent)
    groups = result["groups"]
    course = list(lessons())
    practice_rows = practice()
    openings = {(key, lang): a for key, _, _, lang, _, a, _ in course}
    practice_by_topic = {
        (course[i][0], course[i][3]): pair for i, pair in practice_rows.items()
    }

    def check(group, prompts, expected):
        replies = dialogue(client, prompts)
        turns = [
            r["source"] == "clarification"
            if target is None
            else r["source"] == "decoder" and r["response"] == target
            for r, target in zip(replies, expected, strict=True)
        ]
        groups.setdefault(group, []).append(
            dict(
                prompts=prompts,
                answers=[r["response"] for r in replies],
                turns=turns,
                passed=all(turns),
            )
        )

    for i, (quiz, answer) in practice_rows.items():
        key, _, _, lang, qs, a, b = course[i]
        hi = lang == "hi"
        more = "और बताओ" if hi else "aur batao"
        reveal = "जवाब बताओ" if hi else "jawab batao"
        check("practice", [qs[0], more, more, reveal, more], [a, b, quiz, answer, None])
        switch = "in hinglish" if hi else "in hindi"
        other = practice_by_topic[key, "mix" if hi else "hi"]
        check("switch", [qs[0], "quiz me", switch, "show answer"], [a, quiz, *other])
    quiz, _ = practice_by_topic["buddha", "hi"]
    other = practice_by_topic["buddha", "mix"]
    check(
        "recovery",
        ["बुद्ध", "सवाल पूछो", "in english", "in hinglish", "show answer"],
        [openings["buddha", "hi"], quiz, None, *other],
    )
    check(
        "recovery",
        ["बुद्ध", "सवाल पूछो", "गांधी", "जवाब बताओ"],
        [openings["buddha", "hi"], quiz, openings["gandhi", "hi"], None],
    )
    for q, key, lang in FRESH:
        check("new_wording", [q], [openings[key, lang]])
    for label, rows in groups.items():
        result["scores"][label] = sum(row["passed"] for row in rows)
    print(result["scores"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(
        json.dumps(evaluate(args.folder, scorer=measure), indent=2, ensure_ascii=False),
        encoding="utf8",
    )
