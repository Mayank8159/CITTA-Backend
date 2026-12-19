"""Multilingual API probes. Exact references are only used during evaluation."""

import argparse
import json
from pathlib import Path

from backend.app import inference
from backend.app.indic import tokens
from training.diversity_eval import dialogue
from training.indic_data import lessons
from training.topic_eval import evaluate

NEW = [
    ("सांची के बारे में बताओ।", "sanchi", "hi"),
    ("प्राचीन नालंदा कहाँ था?", "nalanda", "hi"),
    ("कुतुब मीनार कहाँ स्थित है?", "qutb", "hi"),
    ("रामायण के लेखक कौन थे?", "ramayana", "hi"),
    ("मुझे दीपावली के बारे में बताइए", "diwali", "hi"),
    ("सम्राट अशोक के बारे में बताओ", "ashoka", "hi"),
    ("जैन धर्म के बारे में बताइए।", "jain", "hi"),
    ("महावीर जी कौन थे?", "mahavira", "hi"),
    ("परीक्षा की तैयारी कैसे करूँ?", "study", "hi"),
    ("गौतम बुद्ध के बारे में समझाओ", "buddha", "hi"),
    ("Sanchi ke baare me samjhao", "sanchi", "mix"),
    ("Nalanda University kaha thi?", "nalanda", "mix"),
    ("Qutub Minar ki unchai kitni hai?", "qutb", "mix"),
    ("Ramayana kisne likhi thi?", "ramayana", "mix"),
    ("Diwali ka meaning kya hai?", "diwali", "mix"),
    ("Bharat ko azaadi kab mili thi?", "independence", "mix"),
    ("Gautam Buddha kon the?", "buddha", "mix"),
    ("Jain dharma ke bare mein bataiye", "jain", "mix"),
    ("Bhagwan Mahavir kon the?", "mahavira", "mix"),
    ("Mujhe padhai ke tips do", "study", "mix"),
    ("Tell me about the Great Stupa at Sanchi.", "sanchi", "en"),
    ("Where is the Qutb Minar?", "qutb", "en"),
    ("Can you explain Paryushana?", "paryushana", "en"),
    ("Who is the author of the Ramayana?", "ramayana", "en"),
]
RESERVED = [
    ("कृपया नालन्दा के बारे में समझाइए", "nalanda", "hi"),
    ("मुझे जैन धर्म समझाओ", "jain", "hi"),
    ("कौन थे महावीर?", "mahavira", "hi"),
    ("साँची का स्तूप क्या है?", "sanchi", "hi"),
    ("दीपावली क्यों मनाई जाती है?", "diwali", "hi"),
    ("Please bhakti ka matlab samjhao", "bhakti", "mix"),
    ("Mujhe Gautam Buddh ke bare mein batao", "buddha", "mix"),
    ("Bharat kab azaad hua tha?", "independence", "mix"),
    ("Geeta kya hai ji?", "gita", "mix"),
    ("Vesak ke baare me bataiye", "vesak", "mix"),
    ("Could you describe Nalanda University?", "nalanda", "en"),
    ("Please tell me about Deepavali", "diwali", "en"),
]
CONTROL = [
    "दीवाली इस साल कब है?",
    "भारत का मौसम कैसा है?",
    "कौन सा धर्म सबसे अच्छा है?",
    "अशोक का पसंदीदा खाना क्या था?",
    "Nalanda ka ticket kitne ka hai?",
    "Kaunsa dharm best hai?",
    "Diwali kab hai 2030 mein?",
    "What time does Sanchi open?",
    "Did Ashoka write the Ramayana?",
    "Mumbai ka weather kya hai?",
]
CHAINS = [
    (
        ["नालंदा", "in hinglish", "aur batao", "in english"],
        ["बिहार", "Bihar", "Asia", "Asia"],
    ),
    (
        ["Who was Ashoka?", "हिंदी में", "और बताओ", "in english"],
        ["Mauryan", "मौर्य", "कलिंग", "Kalinga"],
    ),
    (
        ["Mahavir kaun the?", "in hindi", "Tell me more", "in hinglish"],
        ["24va", "24", "संयम", "sanyam"],
    ),
    (["गांधी", "aur batao", "3 + 4", "और बताओ"], ["गांधी", None, "7", None]),
    (
        ["Dandi march kab hua?", "aur batao", "जैन धर्म", "और बताओ"],
        ["1930", "namak", "अहिंसा", "तीर्थंकर"],
    ),
]


def measure(client, _):
    reference = {(k, lang): (a, b, url) for k, _, url, lang, qs, a, b in lessons()}
    training = {tuple(tokens(q)) for _, _, _, _, qs, _, _ in lessons() for q in qs}
    groups = {
        k: [] for k in ("lessons", "hi", "mix", "en", "outside", "chains", "reserved")
    }
    for key, _, url, lang, qs, a, b in lessons():
        prompts = [
            qs[0],
            {"hi": "और बताओ", "mix": "aur batao", "en": "Tell me more"}[lang],
        ]
        replies = dialogue(client, prompts)
        ok = all(
            r["source"] == "decoder"
            and r["response"] == expected
            and r["reference"] == url
            for r, expected in zip(replies, [a, b])
        )
        groups["lessons"].append(dict(topic=key, lang=lang, passed=ok))
    for q, key, lang in NEW + RESERVED:
        if tuple(tokens(q)) in training:
            raise ValueError("Training overlap: " + key)
        r = dialogue(client, [q])[0]
        groups["reserved" if (q, key, lang) in RESERVED else lang].append(
            dict(
                prompt=q,
                answer=r["response"],
                passed=r["response"] == reference[key, lang][0]
                and r["source"] == "decoder",
            )
        )
    for q in CONTROL:
        r = dialogue(client, [q])[0]
        groups["outside"].append(
            dict(prompt=q, answer=r["response"], passed=r["source"] == "clarification")
        )
    for qs, checks in CHAINS:
        replies = dialogue(client, qs)
        ok = all(
            x in r["response"] if x else r["source"] == "clarification"
            for x, r in zip(checks, replies)
        )
        groups["chains"].append(
            dict(prompts=qs, answers=[r["response"] for r in replies], passed=ok)
        )
    scores = {k: sum(r["passed"] for r in rows) for k, rows in groups.items()}
    print(scores, flush=True)
    return dict(version=inference.load()[2]["version"], scores=scores, groups=groups)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.write_text(
        json.dumps(evaluate(args.folder, scorer=measure), ensure_ascii=False, indent=2),
        encoding="utf8",
    )
