"""Evaluate a local Large package through authenticated HTTP with isolated test sessions."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

from backend.app.model import keys
from training.diversity_eval import dialogue
from training.large_data import lessons
from training.topic_eval import evaluate

# Developer probes. Prompt wording differs from the synthetic curriculum.
PARAPHRASES = {
    "interview": "I'm anxious about my first job interview tomorrow.",
    "decision": "Help me choose between two jobs.",
    "starting": "How can I stop putting my work off?",
    "friends": "Any tips for making friends in a new city?",
    "listen": "Could you just listen to me for a minute?",
    "feedback": "How can I take constructive criticism at work?",
    "studygroup": "Can you help me organise a study group?",
    "email": "I need help writing a polite email.",
    "boundaries": "How can I politely decline an invite?",
    "hobby": "Can you recommend a fun hobby?",
    "sleepyday": "It's been a tough day.",
    "goal": "How do I build a healthy habit?",
}
REFERENCES = [
    ("What is a pulsar?", "Pulsar", "neutron"),
    ("What is an axolotl?", "Axolotl", "salamander"),
    ("Who was Ada Lovelace?", "Ada Lovelace", "mathematician"),
    ("Who was Srinivasa Ramanujan?", "Srinivasa Ramanujan", "mathematician"),
    ("Explain chlorophyll", "Chlorophyll", "pigment"),
    ("What is entropy?", "Entropy", "energy"),
    ("Tell me about Machu Picchu", "Machu Picchu", "peru"),
    ("Who was Jane Austen?", "Jane Austen", "writer|novelist"),
    ("What is a violin?", "Violin", "string"),
    ("Describe a quasar", "Quasar", "galactic"),
    ("What is an archipelago?", "Archipelago", "islands"),
    ("Who was Kalpana Chawla?", "Kalpana Chawla", "astronaut"),
    ("Where is Machu Picchu?", "Machu Picchu", "peru"),
    ("Where was Albert Einstein born?", "Albert Einstein", "ulm"),
    ("When was Marie Curie born?", "Marie Curie", "1867"),
    ("Where do jaguars live?", "Jaguar", "america"),
    ("What do quokkas eat?", "Quokka", "grass"),
    ("Where was Jane Austen born?", "Jane Austen", "steventon"),
]
HARDER = [
    "Write a short poem about sunset over the Western Ghats.",
    "Compare eclipses on Earth and Mars.",
    "If a train travels 60 km in 40 minutes how fast is it going?",
    "Why are sunsets red?",
    "I just moved to Pune and I miss my friends. What can I do this weekend?",
    "Give me a vegetarian dinner recipe using rice, peas and ginger.",
    "How are Jainism and Buddhism different?",
    "Can you give me three ideas for a science fair project?",
]
REGRESSION = [
    ["I'm worried. Help me pack", "Tell me more", "Another tip"],
    ["मैं बहुत खुश हूँ", "आज का प्लान बनाओ"],
    ["Main nervous hu", "Trip ki packing kaise karoon?"],
    ["What is 12 * 15?"],
    ["What is gravity?", "Tell me more"],
    ["Who was Ashoka?"],
    ["What is the capital of India?"],
    ["What is a Python list?"],
    ["Explain photosynthesis"],
    ["Hello", "How are you?"],
]


def baseline(client, _):
    return [
        [
            (r["source"], r["response"], r["response_emotion"])
            for r in dialogue(client, group)
        ]
        for group in REGRESSION
    ]


def measure(client, reference):
    info = client.get("/ready").raise_for_status().json()
    assert info["generation"] == "large-v1"
    assert (
        "offline_reference"
        in client.get("/capabilities").raise_for_status().json()["tools"]
    )
    assert set(
        client.post("/emotions/predict", json={"message": "I feel nervous"})
        .raise_for_status()
        .json()
    ) == set(keys)
    checks = {}
    durations = []
    rejected = 0
    count = 0

    def ask(*prompts):
        nonlocal rejected, count
        start = perf_counter()
        rows = dialogue(client, prompts)
        duration = perf_counter() - start
        if len(prompts) == 1 and rows[0]["response_engine"] == "large":
            durations.append(duration * 1000)
        for r in rows:
            count += 1
            rejected += int(r.get("large_generation_rejected", False))
            assert r["model_version"] == info["version"]
            assert r["action"] == r["transition"]["current"]["action"]
            assert set(r["response_emotion_levels"]) == set(keys)
            for field in ("state", "response_emotion", "user_emotion"):
                assert set(r[field]) == set(keys) and all(
                    0 <= v <= 1 for v in r[field].values()
                )
        return rows

    def check(group, label, ok):
        checks.setdefault(group, []).append((label, bool(ok)))

    for topic, qs, answers in lessons():
        opening, more = ask(qs[0], "Tell me more")
        responses = [
            opening,
            ask("I am worried. " + qs[0])[0],
            ask("I'm excited. " + qs[0])[0],
            more,
        ]
        for style, answer, r in zip(
            ("neutral", "gentle", "upbeat", "detail"), answers, responses, strict=True
        ):
            check(
                "training_target_generation",
                topic + "/" + style,
                r["response_engine"] == "large" and r["response"] == answer,
            )
        check(
            "style_changes_text_and_state",
            topic,
            len({r["response"] for r in responses[:3]}) == 3
            and responses[1]["state"]["sadness"] > opening["state"]["sadness"]
            and responses[2]["state"]["joy"] > opening["state"]["joy"],
        )
        check(
            "action",
            topic,
            [r["action"] for r in responses]
            == ["inform", "support", "reflect", "inform"],
        )
        check(
            "distinct_reply_emotion_scores",
            topic,
            len({tuple(r["response_emotion"].values()) for r in responses[:3]}) == 3,
        )
        probe = ask(PARAPHRASES[topic])[0]
        check(
            "new_wording",
            topic,
            probe["response_engine"] == "large"
            and probe["response"] == answers[int(topic == "interview")],
        )
    for message, style in [("I am nervous", "gentle"), ("I'm excited", "upbeat")]:
        r = ask(message, "Job interview tips")[-1]
        check(
            "carry",
            message,
            r["response_engine"] == "large"
            and r["routing"]["style"] == style
            and r["routing"]["style_source"] == "previous_turn",
        )
    for q, title, term in REFERENCES:
        r = ask(q)[0]
        cite = r.get("citation") or {}
        check(
            "reference_title_and_keyword",
            q,
            r["source"] == "reference"
            and cite.get("title") == title
            and any(
                w in r["response"].split("\n")[0].casefold() for w in term.split("|")
            )
            and r["reference"] == cite["url"]
            and cite["license"] in r["response"],
        )
    brief, continuation = ask("I'm worried. What is a pulsar?", "Go on")
    upbeat = ask("I'm excited. What is a pulsar?")[0]
    check(
        "reference_tone",
        "shorter gentle answer",
        brief["source"] == "reference"
        and brief["action"] == "support"
        and brief["subject"].endswith("/1")
        and upbeat["subject"].endswith("/2")
        and continuation["source"] == "reference"
        and continuation["response"].split(".")[0] in upbeat["response"],
    )
    for query, term in [
        ("A runner covers 400 m in 80 seconds. What is the average speed?", "5 m/s"),
        ("Calculate average speed for 15 miles in 30 min", "30 mi/h"),
        ("Find speed for 3 km in 15 minutes", "12 km/h"),
    ]:
        row = ask(query)[0]
        check(
            "average_speed",
            query,
            row["source"] == "calculator" and term in row["response"],
        )
    for group, title, phrase in [
        (
            ["What is a quokka?", "What does it eat?", "Where does it live?"],
            "Quokka",
            "australia",
        ),
        (["Who was Marie Curie?", "Where was she born?"], "Marie Curie", "warsaw"),
        (["Who was Ada Lovelace?", "Go on"], "Ada Lovelace", "program"),
    ]:
        rows = ask(*group)
        check(
            "reference_followup",
            title,
            all(r.get("citation", {}).get("title") == title for r in rows)
            and phrase in rows[-1]["response"].split("\n")[0].casefold()
            and rows[0]["response"] != rows[-1]["response"],
        )
    for group in [
        ["What is a flurblexidon?"],
        ["What is the current global population?"],
        ["Who was Ada Lovelace?", "What is 4 + 5?", "Where was she born?"],
        ["What is a quokka?", "Where was it born?"],
        ["Where does it live?"],
        ["Who was Ada Lovelace?", "What is a pulsar?", "When was she born?"],
        ["What does a job interview mean?"],
        ["I'm not nervous about my interview."],
        ["He is excited about a job interview."],
    ]:
        r = ask(*group)[-1]
        check(
            "avoid_false_matches",
            group[-1],
            r["response_engine"] == "medium_compatibility"
            and r["source"] == "clarification",
        )
    for group, expected in zip(REGRESSION, reference, strict=True):
        rows = ask(*group)
        check(
            "medium_parity",
            group[0],
            [(r["source"], r["response"], r["response_emotion"]) for r in rows]
            == expected,
        )
    challenge = {prompt: ask(prompt)[0]["source"] for prompt in HARDER}
    return dict(
        version=info["version"],
        core_parameters=info["parameters"],
        training=info["metrics"],
        note="Local developer probes, not a blind benchmark. Keyword and title matches do not validate the source's claims. Challenge records routing only.",
        turns=count,
        emotion_schema_checked=count,
        rejected_generations=rejected,
        median_ms_single_large_session_including_create_delete=round(
            median(durations), 1
        )
        if durations
        else None,
        scores={
            k: dict(
                passed=sum(ok for _, ok in rows),
                total=len(rows),
                failed=[q for q, ok in rows if not ok],
            )
            for k, rows in checks.items()
        },
        challenge_sources=challenge,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--medium", type=Path, default=Path("runs/medium-v15"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    previous = evaluate(args.medium, scorer=baseline)
    report = evaluate(args.folder, suite=previous, scorer=measure)
    output = json.dumps(report, ensure_ascii=False, indent=2)
    args.out.write_text(output + "\n", encoding="utf8")
    print(output)
