"""Synthetic intent, clarification and short-term context checks."""

from training.episodes import NAMES

PARAPHRASES = {
    "privacy": [
        "will my conversation be saved",
        "do you keep a record of our discussion",
        "are these messages retained",
    ],
    "focus": [
        "my thoughts drift while reading",
        "i get sidetracked when i work",
        "how can i keep my mind on one task",
    ],
    "code": [
        "why is my program throwing an exception",
        "my script has stopped running",
        "my python function keeps failing",
    ],
    "planning": [
        "where should i begin with my backlog",
        "how do i put my tasks in order",
        "how can i organize the work ahead",
    ],
    "study": [
        "how can i prepare for my final exam",
        "i need tips for revising lessons",
        "how do i practise for a quiz",
    ],
    "token": [
        "how do you divide sentences into pieces",
        "how does a tokenizer handle text",
        "what chunks does a model read",
    ],
}
UNRELATED = [
    "what is a privacy screen",
    "how do i focus a microscope",
    "how quickly does a puppy learn",
    "what is a memory foam mattress",
    "how does a hotel key card work",
    "what is the learning rate of a kitten",
    "what is the area code for london",
    "where can i buy a focus lens",
    "explain memory sticks",
    "tell me about a vending machine token",
    "my feedback amplifier is noisy",
    "can you plan a flight to tokyo",
]


def semantic_cases():
    for i, (first, label, *_) in enumerate(NAMES):
        second, other, *_ = NAMES[(i + 5) % len(NAMES)]
        pick = ("the former", "the latter", "first one please", "the second option")[
            i % 4
        ]
        yield [
            ("choice", f"Can you explain {label} or {other}?", "clarify"),
            ("selection", pick, second if i % 2 else first),
        ]
        yield [
            ("opening", f"explain {label}", first),
            ("switch", f"explain {other}", second),
            (
                "recap",
                (
                    "what were we discussing before this",
                    "what was our previous topic",
                    "what did we talk about earlier",
                )[i % 3],
                first,
            ),
        ]
    for topic, prompts in PARAPHRASES.items():
        for prompt in prompts:
            yield [("paraphrase", prompt, topic)]
    for prompt in UNRELATED:
        yield [("unrelated", prompt, "unknown")]
    for prompt in (
        "the former",
        "the latter",
        "the second option",
        "what was our previous topic",
    ):
        yield [("missing", prompt, "clarify")]


def holdout():
    for i, (first, label, *_) in enumerate(NAMES):
        second, other, *_ = NAMES[(i + 7) % len(NAMES)]
        yield [
            ("choice", f"Would you describe {label} or {other} please?", "clarify"),
            (
                "selection",
                ("I meant the first option", "the latter please")[i % 2],
                second if i % 2 else first,
            ),
        ]
        yield [
            ("opening", f"Could you explain {label} to me please?", first),
            ("switch", f"Now tell me about {other} instead.", second),
            (
                "recap",
                (
                    "What did we discuss before that?",
                    "What was the earlier subject?",
                    "What were we talking about previously?",
                )[i % 3],
                first,
            ),
        ]
    for topic, prompts in {
        "privacy": ["does this app save what i type", "can my chat be read by others"],
        "focus": [
            "help me concentrate on a single assignment",
            "my attention drifts away at work",
        ],
        "code": [
            "my python application keeps crashing",
            "how can i troubleshoot this function",
        ],
        "planning": [
            "i need to sort out my weekly schedule",
            "how can i prioritize my projects",
        ],
        "study": ["any advice for preparing for a quiz", "i need to review my lessons"],
        "token": [
            "how do sentences get broken into units",
            "explain splitting text into chunks",
        ],
        "unknown": [
            "where is the nearest parking machine",
            "what size is this memory card",
            "where do i enter a coupon code",
            "can a parrot learn to speak",
            "how can i adjust my binoculars",
            "which hotel has the cheapest rooms",
            "how much does dog training cost",
            "a privacy filter for a monitor",
            "how to replace a bike chain",
            "why does my speaker buzz",
            "can i exchange a bus pass",
            "a token for the arcade",
        ],
    }.items():
        for prompt in prompts:
            yield [("unrelated" if topic == "unknown" else "paraphrase", prompt, topic)]
