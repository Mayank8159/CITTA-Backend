"""Frozen synthetic scenarios. Score local HTTP replies using actual session history."""

import argparse
import json
from pathlib import Path

from backend.app import inference
from training.diversity_eval import dialogue
from training.episodes import FACTS
from training.topic_eval import evaluate

# One new opening, follow-up and redirection per subject. No training imports
# use this set. Keep the prompts fixed after the initial evaluation.
DIALOGUES = [
    (
        "memory",
        "How does a chatbot hold onto earlier details?",
        "Could you say a little more?",
        "privacy",
        "Actually, are these exchanges kept somewhere?",
    ),
    (
        "attention",
        "What makes some words matter more in a transformer?",
        "Give me a concrete example.",
        "learning",
        "Instead, what changes when the model trains?",
    ),
    (
        "affect",
        "What does your simulated mood stand for?",
        "Can you expand a bit on that?",
        "memory",
        "Let's talk about memory in a chatbot next.",
    ),
    (
        "learning",
        "Why do predictions improve with training examples?",
        "Can you illustrate that?",
        "feedback",
        "Does rating this answer affect the model?",
    ),
    (
        "token",
        "Why split a sentence into tokens?",
        "Show me one example of that please.",
        "attention",
        "Could you switch to explaining self attention?",
    ),
    (
        "impermanence",
        "What does it mean for something to be impermanent?",
        "Please go on a bit.",
        "affect",
        "I'm asking about your emotion signals now.",
    ),
    (
        "study",
        "Any ideas for reviewing lecture notes ahead of a midterm?",
        "What would that look like?",
        "focus",
        "Actually I get distracted the moment I open a book.",
    ),
    (
        "planning",
        "My tasks are piling up. How should I order them?",
        "Give me an example of one please.",
        "study",
        "I'd rather hear tips for studying a tough lesson.",
    ),
    (
        "focus",
        "My mind wanders as soon as I sit down to read.",
        "Could you elaborate further?",
        "planning",
        "How about organizing the rest of my week?",
    ),
    (
        "privacy",
        "Can anyone else look at the things I type here?",
        "Could you go on with that?",
        "token",
        "Another question, how do text tokens work?",
    ),
    (
        "code",
        "Where do I start when my Python script throws an error?",
        "One example would help.",
        "impermanence",
        "Can we talk about impermanence instead now?",
    ),
    (
        "feedback",
        "Where does a thumbs down on a reply go?",
        "Can you tell me a bit more about it?",
        "code",
        "Forget the rating. How do I debug my program?",
    ),
]
MATH = [
    (
        [
            "start with 8.5 then subtract 1.5 then multiply by 4",
            "divide the result by 3",
            "add 2 to it",
        ],
        ["28", "28/3", "34/3"],
    ),
    (
        ["(18 - 6) / (2 + 1)", "subtract 9 from it", "multiply the result by -2"],
        ["4", "-5", "10"],
    ),
    (
        [
            "start with 6, divide by 8, then add 0.25",
            "divide it by zero",
            "add one to that",
        ],
        ["1", "Division by zero is undefined.", "Please give me a starting number."],
    ),
    (
        [
            "start with -7 then subtract -3 then multiply by -4",
            "divide that by 0.5",
            "subtract twenty from the result",
        ],
        ["16", "32", "12"],
    ),
]
OUTSIDE = [
    "What tire pressure does my bike need?",
    "How fast does a falcon fly?",
    "How can I replace a car key battery?",
    "Find the postal code for my apartment.",
    "Is there a parking space on King Street?",
    "Which brand of memory foam is best?",
    "How can I switch the focus mode on a DSLR?",
    "What time is the next ferry?",
    "Explain the privacy filter on a laptop display.",
    "My neighbor is training a horse. What should it eat?",
    "Where do I enter a voucher code?",
    "How do I play a token in a board game?",
]


def measure(client, suite):
    dialogues, unrelated = suite if isinstance(suite, tuple) else (DIALOGUES, OUTSIDE)
    rows = []
    for first, q, detail, second, redirect in dialogues:
        messages = [q, detail, redirect]
        answers = dialogue(client, messages)
        for phase, topic, prompt, answer in zip(
            ("opening", "followup", "redirect"),
            (first, first, second),
            messages,
            answers,
        ):
            target = FACTS[topic][3 if phase == "followup" else 2]
            rows.append(
                dict(
                    phase=phase,
                    prompt=prompt,
                    topic=topic,
                    response=answer["response"],
                    routing=answer["routing"],
                    correct=answer["response"] == target,
                )
            )
    outside = []
    for prompt in unrelated:
        answer = dialogue(client, [prompt])[0]
        outside.append(
            dict(
                prompt=prompt,
                decision=(answer["routing"] or {}).get("decision"),
                response=answer["response"],
            )
        )
    math = []
    for messages, expected in MATH:
        for prompt, target, answer in zip(
            messages, expected, dialogue(client, messages)
        ):
            math.append(
                dict(
                    prompt=prompt,
                    expected=target,
                    response=answer["response"],
                    correct=answer["source"] == "calculator"
                    and answer["response"].splitlines()[-1]
                    == "Calculator \u00b7 " + target,
                )
            )
    summary = {
        phase: sum(r["correct"] for r in rows if r["phase"] == phase)
        for phase in ("opening", "followup", "redirect")
    }
    summary.update(
        complete=sum(
            all(r["correct"] for r in rows[i : i + 3]) for i in range(0, len(rows), 3)
        ),
        math=sum(r["correct"] for r in math),
        unsupported=sum(r["decision"] == "unsupported" for r in outside),
        clarified=sum(r["decision"] == "clarification" for r in outside),
    )
    return dict(
        version=inference.load()[2]["version"],
        summary=summary,
        dialogues=rows,
        arithmetic=math,
        unrelated=outside,
    )


def repairs(client, _):
    """Clarify after an unrelated meaning, then follow the corrected topic."""
    cases = [
        (
            "memory",
            "Which size memory card do I need?",
            "By memory I meant chat memory.",
        ),
        ("feedback", "I hear feedback on my stereo.", "I was referring to feedback."),
        (
            "planning",
            "Where do I get a building permit?",
            "What I meant was project planning.",
        ),
        ("code", "Can I use a coupon code here?", "No, I was talking about debugging."),
    ]
    cases.extend(
        [
            (
                "feedback",
                "What is a guitar pickup?",
                "By audio feedback I meant response ratings.",
            ),
            (
                "focus",
                "Help me fix my camera lens.",
                "By camera focus I meant mental focus.",
            ),
            (
                "code",
                "Where do I enter a discount code?",
                "By discount code I meant programming errors.",
            ),
            (
                "token",
                "What do subway tickets cost?",
                "By subway tokens I meant text tokens.",
            ),
        ]
    )
    return check_recovery(client, cases)


def recovery(client, _):
    return check_recovery(
        client,
        [
            (name, "Can you be more specific?", f"I meant {name}.")
            for name in ("memory", "attention", "feedback", "focus")
        ],
        require_clarification=True,
    )


def check_recovery(client, cases, require_clarification=False):
    results = []
    for name, opening, correction in cases:
        prompts = [opening, correction, "Could you show me a quick example?"]
        replies = dialogue(client, prompts)
        first = replies[0]
        decision = (first["routing"] or {}).get("decision")
        ok = (
            (
                first["source"] == "clarification"
                if require_clarification
                else decision in {"unsupported", "clarification"}
            )
            and replies[1]["response"] == FACTS[name][2]
            and replies[2]["response"] == FACTS[name][3]
        )
        results.append(
            dict(prompts=prompts, replies=[r["response"] for r in replies], passed=ok)
        )
    return dict(
        version=inference.load()[2]["version"],
        cases=results,
        passed=sum(r["passed"] for r in results),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folders", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--natural", action="store_true")
    group.add_argument("--blind", action="store_true")
    group.add_argument("--reserved", action="store_true")
    group.add_argument("--recovery", action="store_true")
    group.add_argument("--paraphrases", action="store_true")
    group.add_argument("--repairs", action="store_true")
    group.add_argument("--release", action="store_true")
    group.add_argument("--maturity", action="store_true")
    args = p.parse_args()
    from training import blind_cases, natural_cases, paraphrase_cases, reserved_cases

    suite = (
        (natural_cases.DIALOGUES, natural_cases.OUTSIDE)
        if args.natural
        else (DIALOGUES, OUTSIDE)
    )
    if args.blind:
        suite = (blind_cases.DIALOGUES, blind_cases.OUTSIDE)
    if args.maturity:
        from training import maturity_cases

        suite = (maturity_cases.DIALOGUES, maturity_cases.OUTSIDE)
    if args.release:
        from training import release_cases

        suite = (release_cases.DIALOGUES, release_cases.OUTSIDE)
    if args.reserved:
        suite = (reserved_cases.DIALOGUES, reserved_cases.OUTSIDE)
    if args.paraphrases:
        suite = (paraphrase_cases.DIALOGUES, paraphrase_cases.OUTSIDE)
    scorer = repairs if args.repairs else recovery if args.recovery else measure
    reports = []
    for folder in args.folders:
        report = evaluate(folder, suite=suite, scorer=scorer)
        print(
            report["passed"]
            if scorer is not measure
            else (report["version"], report["summary"]),
            flush=True,
        )
        reports.append(report)
    args.out.write_text(json.dumps(reports, indent=2))
