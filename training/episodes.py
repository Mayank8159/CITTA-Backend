"""Original synthetic six-turn teaching conversations."""

from backend.app.model import actions, presets
from training.dialogues import TOPICS

# Topic, short label, validation opening and separately worded test opening.
SUBJECTS = """
memory|memory|how does memory help you|what is the purpose of memory
affect|affect|explain affect to me|what does affect represent
attention|attention|explain attention in a model|what does attention mean in language
learning|learning|what happens during learning|how does a model learn from examples
token|tokens|tell me how tokens work|how would you define a token
impermanence|impermanence|what does impermanence mean|explain the idea of impermanence
study|study tips|how should i study for a test|how can i study better
planning|planning|how do i plan a project|help me plan the next step
focus|focus|how do i improve my focus|any advice on staying focused
privacy|privacy|explain chat privacy|what happens to my private messages
code|debugging|how should i debug this code|where do i start with a coding error
feedback|feedback|what happens to my feedback|how do feedback ratings work
""".strip()
NAMES = [line.split("|") for line in SUBJECTS.splitlines()]
FACTS = {line.split("|")[0]: line.split("|")[1:] for line in TOPICS.splitlines()}


def target(topic, question, phase):
    stimulus, action, answer, detail, *_ = FACTS[topic]
    follow = phase in ("example", "after_correction", "after_switch")
    return dict(
        topic=topic,
        q=question,
        a=detail if follow else answer,
        label=0 if follow else list(presets).index(stimulus),
        action=actions.index("inform" if follow else action),
        phase=phase,
    )


def episodes(split):
    """Disjoint topic triples. Each evaluation topic occupies each position twice."""
    offsets = {
        "train": [
            (1, 3),
            (2, 5),
            (3, 8),
            (4, 9),
            (5, 7),
            (6, 11),
            (7, 2),
            (8, 6),
            (9, 1),
            (10, 4),
            (11, 10),
            (2, 8),
        ],
        "validation": [(4, 7), (6, 1)],
        "test": [(7, 10), (11, 3)],
    }
    corrections = [
        "no i meant {}",
        "actually i meant {}",
        "sorry i meant {}",
        "no explain {} instead",
        "i meant {}",
        "let me correct that i mean {}",
    ]
    changes = [
        "now explain {}",
        "what about {}",
        "switch to {}",
        "tell me about {}",
        "next explain {}",
        "lets talk about {}",
    ]
    more = [
        "give me an example",
        "tell me more",
        "go on",
        "say more",
        "explain that",
        "can you explain that",
    ]
    for i, (first, _, val, test) in enumerate(NAMES):
        for j, (b, c) in enumerate(offsets[split]):
            second, name2, *_ = NAMES[(i + b) % len(NAMES)]
            third, name3, *_ = NAMES[(i + c) % len(NAMES)]
            topic_order = (first, second, third)
            if split == "train":
                start = FACTS[first][4 + j % 6]
                if j >= 6:
                    start = "please " + start
                fix = corrections[(i + j) % 6].format(name2)
                switch = changes[(i * 3 + j) % 6].format(name3)
                follow = [more[(i + j + k) % 6] for k in (0, 2, 4)]
            elif split == "validation":
                start = val
                fix = ("what i meant was {}", "no i was asking about {}")[j].format(
                    name2
                )
                switch = ("now tell me about {}", "can we move on to {}")[j].format(
                    name3
                )
                follow = [
                    "could you give an example",
                    "explain that a bit more",
                    "tell me more about this",
                ]
            else:
                start = test
                fix = ("sorry i actually meant {}", "i meant to ask about {}")[
                    j
                ].format(name2)
                switch = ("now can you explain {}", "lets switch to {}")[j].format(
                    name3
                )
                follow = [
                    "can i get an example",
                    "please explain that further",
                    "give me another example",
                ]
            turns = [
                target(first, start, "opening"),
                target(first, follow[0], "example"),
                target(second, fix, "correction"),
                target(second, follow[1], "after_correction"),
                target(third, switch, "switch"),
                target(third, follow[2], "after_switch"),
            ]
            yield dict(
                synthetic=True, split=split, group="/".join(topic_order), turns=turns
            )


def extra_training():
    """Practice returning to a prior subject after a correction."""
    openings = [
        "can we discuss {}",
        "what should i know about {}",
        "i need help understanding {}",
        "could you cover {}",
    ]
    fixes = [
        "wait i was thinking of {}",
        "actually my question concerns {}",
        "not that topic i meant {}",
    ]
    details = [
        "could you expand on this",
        "one more example please",
        "can you go on",
        "elaborate on that",
        "some more details please",
        "show another example",
    ]
    for i, (first, label, *_) in enumerate(NAMES):
        for j in range(1, len(NAMES)):
            second, other, *_ = NAMES[(i + j) % len(NAMES)]
            turns = [
                target(first, openings[j % 4].format(label), "opening"),
                target(first, details[j % 6], "example"),
                target(second, fixes[j % 3].format(other), "correction"),
                target(second, details[(i + j + 2) % 6], "after_correction"),
                target(first, f"back to {label} please", "switch"),
                target(first, details[(j + 3) % 6], "after_switch"),
            ]
            yield dict(
                synthetic=True,
                split="train",
                group=f"{first}/{second}/{first}",
                turns=turns,
            )
