"""Held-out paraphrases for six-turn return-to-topic tests only."""

from training.episodes import NAMES, target

OPENINGS = {
    "memory": "why would a chatbot need a memory",
    "affect": "what is affect supposed to capture here",
    "attention": "how does attention work with words in a sentence",
    "learning": "how does training change what a model knows",
    "token": "what are tokens when dealing with text",
    "impermanence": "what is the point of impermanence",
    "study": "any tips for studying before exams",
    "planning": "how can i plan the work on my project",
    "focus": "what helps me stay focused while working",
    "privacy": "what happens to the messages i send here",
    "code": "my code fails where should i look first",
    "feedback": "what do you do with my ratings",
}


def probes():
    for i, (first, label, *_) in enumerate(NAMES):
        second, other, *_ = NAMES[(i + 5) % len(NAMES)]
        yield dict(
            group=f"{first}/{second}/{first}",
            turns=[
                target(first, OPENINGS[first], "opening"),
                target(first, "could you show me an example of this", "example"),
                target(second, f"oops i was asking about {other}", "correction"),
                target(second, "a bit more detail on that please", "after_correction"),
                target(first, f"lets revisit {label} now", "switch"),
                target(first, "can you expand on it please", "after_switch"),
            ],
        )


def transfer():
    """Unseen topic triples and phrasings, reserved for the longer run."""
    starts = {
        "memory": "how might memory help in a dialogue",
        "affect": "why does a model simulate affect",
        "attention": "describe attention in a transformer model",
        "learning": "what does learning do to the model weights",
        "token": "when you break down text what are tokens",
        "impermanence": "what is meant by impermanence here",
        "study": "how do i study a difficult chapter",
        "planning": "what is the first step in planning a task",
        "focus": "i keep losing focus while working any ideas",
        "privacy": "what privacy do i have when chatting here",
        "code": "can you help debug a failing program",
        "feedback": "how is my feedback used here",
    }
    for i, (a, *_) in enumerate(NAMES):
        b, second, *_ = NAMES[(i + 3) % len(NAMES)]
        c, third, *_ = NAMES[(i + 9) % len(NAMES)]
        yield dict(
            group=f"{a}/{b}/{c}",
            turns=[
                target(a, starts[a], "opening"),
                target(a, "give an example of that please", "example"),
                target(b, f"let me rephrase i meant {second}", "correction"),
                target(b, "could you give more detail on this", "after_correction"),
                target(c, f"on another subject explain {third}", "switch"),
                target(c, "would you elaborate on this a bit", "after_switch"),
            ],
        )
