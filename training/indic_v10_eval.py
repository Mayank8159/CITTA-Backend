"""Compare v9 and v10 on the same multilingual API conversations."""

import argparse
import json
from pathlib import Path

from training.diversity_eval import dialogue
from training.indic_data import lessons
from training.indic_eval import measure
from training.topic_eval import evaluate

PROBES = [
    ("कहाँ है साँची?", "sanchi", "hi"),
    ("किसने लिखी रामायण?", "ramayana", "hi"),
    ("कौन थे सम्राट अशोक?", "ashoka", "hi"),
    ("कब लागू हुआ संविधान?", "constitution", "hi"),
    ("मुझे दीवाली के बारे में बताइये", "diwali", "hi"),
    ("बुद्ध पूर्णिमा क्यों मनाई जाती है?", "vesak", "hi"),
    ("कहाँ स्थित है क़ुतुब मीनार?", "qutb", "hi"),
    ("भक्ति का मतलब क्या है?", "bhakti", "hi"),
    ("Kaun the Mahatma Gandhi?", "gandhi", "mix"),
    ("Kaha hai Nalanda university?", "nalanda", "mix"),
    ("Kisne likhi thi Ramayan?", "ramayana", "mix"),
    ("Kab hua Dandi march?", "salt", "mix"),
    ("Buddh ke baare mein samjhaiye", "buddha", "mix"),
    ("Mahaveer ji ke baare me btao", "mahavira", "mix"),
    ("Gita kya hoti hai?", "gita", "mix"),
    ("Paryushan ka arth kya hai?", "paryushana", "mix"),
]
NEGATIVE = [
    "कब पैदा हुए महावीर?",
    "अशोक और गांधी कौन थे?",
    "दीवाली कितने दिन चलती है?",
    "किसने लिखी गीता?",
    "Ashoka ki wife kaun thi?",
    "Buddha kab paida hue?",
    "Nalanda ka address kya hai?",
    "Kya Gandhi ne Ramayan likhi?",
]
CONVERSATIONS = [
    (
        [
            "बुद्ध",
            "उन्हें ज्ञान कहाँ मिला?",
            "in hinglish",
            "aur mahavir?",
            "Unhone kya sikhaya?",
        ],
        [
            "buddha/hi/0",
            "buddha/hi/1",
            "buddha/mix/1",
            "mahavira/mix/0",
            "mahavira/mix/1",
        ],
    ),
    (
        ["भक्ति", "उदाहरण दो", "और गीता?", "इसमें क्या बताया गया है?"],
        ["bhakti/hi/0", "bhakti/hi/1", "gita/hi/0", "gita/hi/1"],
    ),
    (
        [
            "Gautam Buddha kaun the?",
            "Unhe gyaan kaha mila?",
            "in hindi",
            "और अशोक?",
            "कलिंग युद्ध के बाद क्या हुआ?",
        ],
        ["buddha/mix/0", "buddha/mix/1", "buddha/hi/1", "ashoka/hi/0", "ashoka/hi/1"],
    ),
    (["नालंदा", "उन्हें ज्ञान कहाँ मिला?"], ["nalanda/hi/0", None]),
    (["भक्ति", "उदाहरण दो", "उदाहरण दो"], ["bhakti/hi/0", "bhakti/hi/1", None]),
]


FRESH = [
    ("कब मिली भारत को आज़ादी?", "independence", "hi"),
    ("किसने शुरू किया बौद्ध धर्म?", "buddhism", "hi"),
    ("गांधी जी के विषय में बताइए", "gandhi", "hi"),
    ("मुझे चार आर्य सत्य समझाइए", "truths", "hi"),
    ("कितनी ऊँची है कुतुब मीनार?", "qutb", "hi"),
    ("कब हुई दांडी यात्रा?", "salt", "hi"),
    ("Kab lagu hua Indian constitution?", "constitution", "mix"),
    ("Kaun tha samrat Ashoka?", "ashoka", "mix"),
    ("Mujhe Jain dharm samjhaiye please", "jain", "mix"),
    ("Bhakti kise kehte hain?", "bhakti", "mix"),
    ("Kyun manate hain Buddha Purnima?", "vesak", "mix"),
    ("Kaise karu padhai?", "study", "mix"),
]


def score(client, parent):
    report = measure(client, parent)
    targets = {
        f"{k}/{lang}/{i}": reply
        for k, _, _, lang, _, a, b in lessons()
        for i, reply in enumerate((a, b))
    }

    def check(prompts, expected):
        replies = dialogue(client, prompts)
        passed = [
            r["source"] == "clarification"
            if key is None
            else r["source"] == "decoder" and r["response"] == targets[key]
            for key, r in zip(expected, replies, strict=True)
        ]
        return dict(
            prompts=prompts,
            expected=expected,
            answers=[r["response"] for r in replies],
            turns=passed,
            passed=all(passed),
        )

    groups = report["groups"]
    groups["phrasing"] = [check([q], [f"{key}/{lang}/0"]) for q, key, lang in PROBES]
    groups["negative"] = [check([q], [None]) for q in NEGATIVE]
    groups["extended"] = [check(*item) for item in CONVERSATIONS]
    groups["fresh"] = [check([q], [f"{key}/{lang}/0"]) for q, key, lang in FRESH]
    report["scores"] = {
        k: sum(row["passed"] for row in rows) for k, rows in groups.items()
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
