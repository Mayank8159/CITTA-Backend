"""Exercise v14 through the chat API, keeping neutral and styled cases separate."""

import argparse
import json
from pathlib import Path

from backend.app import inference
from backend.app.model import keys
from training.diversity_eval import dialogue
from training.indic_daily import course
from training.indic_v14 import examples
from training.topic_eval import evaluate

MOODS = {
    "en": ("I feel sad", "I'm really worried", "I am angry", "I'm excited"),
    "hi": ("मैं उदास हूँ", "मुझे चिंता हो रही है", "मुझे गुस्सा आ रहा है", "मैं बहुत खुश हूँ"),
    "mix": (
        "main udaas hu",
        "main nervous hu",
        "mujhe gussa aa raha hai",
        "main khush hoon",
    ),
}
CONTROLS = [
    "I'm not sad",
    "I was happy yesterday",
    "Are you happy?",
    "He says he's worried",
    "She is sad",
    "I wonder if I am sad?",
    '"I am angry"',
    "मैं खुश नहीं हूँ",
    "main khush nahi hu",
    "I'm sad and excited",
    "What does angry mean?",
    "I'm happy to help you",
    "I am not angry, help me pack",
]
PROBES = [
    ("I'm feeling really sad today", "gentle"),
    ("I'm a little nervous", "gentle"),
    ("I feel overwhelmed. Help me plan my day.", "gentle"),
    ("Help me pack, I'm thrilled!", "upbeat"),
    ("I'm excited about my trip, help me pack", "upbeat"),
    ("I feel frustrated and I keep getting distracted", "gentle"),
    ("आज मैं बहुत खुश हूँ", "upbeat"),
    ("मुझे डर लग रहा है। सफर में क्या ले जाऊँ?", "gentle"),
    ("मैं बहुत खुश हूँ, मेरा दिन प्लान करो", "upbeat"),
    ("Main bahut pareshan hoon, focus kaise karu?", "gentle"),
    ("Mujhe bahut khushi ho rahi hai", "upbeat"),
    ("Aaj mera mood off hai", "gentle"),
]


FRESH = [
    ("I feel a bit anxious. Make a grocery list", "gentle"),
    ("I'm so happy today! Help me pack", "upbeat"),
    ("I feel low today", "gentle"),
    ("Help me say sorry, I am really frustrated", "gentle"),
    ("मैं आज बहुत खुश हूँ, कुछ मजेदार बताओ", "upbeat"),
    ("मैं घबराया हुआ हूँ", "gentle"),
    ("सफर में क्या ले जाऊँ? मुझे चिंता हो रही है", "gentle"),
    ("मुझे बहुत गुस्सा आ रहा है", "gentle"),
    ("Main aaj bahut excited hu, trip par kya le jau?", "upbeat"),
    ("Mera mann udaas hai", "gentle"),
    ("Main stressed hu, shopping list kaise banaye?", "gentle"),
    ("Mujhe abhi tension ho rahi hai", "gentle"),
]


RESERVED = [
    ("I am nervous today. Help me say sorry", "gentle"),
    ("I feel a bit down", "gentle"),
    ("I am delighted today", "upbeat"),
    ("I'm excited right now! Help me plan my day", "upbeat"),
    ("मैं अभी बहुत उदास हूँ", "gentle"),
    ("मैं खुश हूं। राशन की लिस्ट बनाओ", "upbeat"),
    ("मुझे थोड़ा डर लग रहा है", "gentle"),
    ("मैं घबराई हुई हूँ। ध्यान कैसे लगाऊँ?", "gentle"),
    ("Aaj main bahut khush hu, grocery list kaise banau?", "upbeat"),
    ("Main udaas hoon. Packing kaise karu?", "gentle"),
    ("Main aaj gusse mein hu", "gentle"),
    ("Main kaafi khush hu", "upbeat"),
]


def measure(client, _):
    expected = dict(examples())
    groups = {}

    def record(label, prompts, rows, ok):
        for r in rows:
            assert set(r["response_emotion"]) == set(keys)
        groups.setdefault(label, []).append(
            dict(
                prompts=prompts,
                replies=[r["response"] for r in rows],
                styles=[(r["routing"] or {}).get("style") for r in rows],
                initial_emotion=rows[0]["response_emotion"],
                passed=ok,
            )
        )

    for lang, phrases in MOODS.items():
        for mood, prompt in zip(
            ("sad", "worried", "angry", "happy"), phrases, strict=True
        ):
            rows = dialogue(client, [prompt])
            record(
                "standalone",
                [prompt],
                rows,
                rows[0]["response"] == expected["listen", mood, lang],
            )
    for key, _, _, lang, questions, opening, detail in course(True):
        if (key, "gentle", lang) not in expected:
            continue
        q = questions[0]
        for style, cue in [("gentle", MOODS[lang][1]), ("upbeat", MOODS[lang][3])]:
            prompts = [cue + ". " + q, "Tell me more"]
            rows = dialogue(client, prompts)
            a, b = rows
            record(
                "paired",
                prompts,
                rows,
                a["response"] == expected[key, style, lang]
                and a["response"] != opening
                and (a["routing"] or {}).get("style_source") == "explicit"
                and b["response"] == detail,
            )
            prompts = [cue, q, q]
            rows = dialogue(client, prompts)
            record(
                "carry",
                prompts,
                rows,
                rows[1]["response"] == expected[key, style, lang]
                and (rows[1]["routing"] or {}).get("style_source") == "previous_turn"
                and rows[2]["response"] == opening,
            )
    for q in CONTROLS:
        rows = dialogue(client, [q])
        record("guard", [q], rows, not (rows[0]["routing"] or {}).get("style"))
    for q, style in PROBES + FRESH + RESERVED:
        rows = dialogue(client, [q])
        record(
            "reserved"
            if (q, style) in RESERVED
            else "recheck"
            if (q, style) in FRESH
            else "wording",
            [q],
            rows,
            (rows[0]["routing"] or {}).get("style") == style,
        )
    for q in ["17 + 25", "नालंदा", "Who was Ashoka?", "What is photosynthesis?"]:
        baseline = dialogue(client, [q])[0]
        prompts = ["I feel worried", q, "help me pack"]
        rows = dialogue(client, prompts)
        record(
            "interruption",
            prompts,
            rows,
            rows[1]["response"] == baseline["response"]
            and not any((r["routing"] or {}).get("style") for r in rows[1:]),
        )
    scores = {k: sum(x["passed"] for x in v) for k, v in groups.items()}
    print(scores)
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
