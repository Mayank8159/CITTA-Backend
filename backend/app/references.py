"""Bounded clarification and reference resolution for routed conversations."""

import re

from .knowledge import Answer
from .relevance import previous_topic, words

LABELS = {
    "memory": "memory",
    "attention": "attention",
    "learning": "learning",
    "affect": "affect",
    "token": "tokens",
    "impermanence": "impermanence",
    "study": "study tips",
    "planning": "planning",
    "focus": "focus",
    "privacy": "privacy",
    "code": "debugging",
    "feedback": "feedback",
}
ALIASES = {label: key for key, label in LABELS.items()} | {
    "token": "token",
    "tokenization": "token",
    "coding": "code",
    "code": "code",
    "study": "study",
    "studying": "study",
    "concentration": "focus",
    "chat privacy": "privacy",
    "project planning": "planning",
}
_CHOICE = re.compile(
    r"(?:(?:(?:can|could|would) you )?(?:explain|describe|tell me about|discuss) )?"
    r"([a-z]+(?: [a-z]+)?) or ([a-z]+(?: [a-z]+)?)"
)
_PICK = re.compile(
    r"(?:(?:i (?:mean|meant|prefer|choose)|please explain) )?(?:the )?"
    r"(first|second|former|latter)(?: one| option| topic)?(?: please)?"
)
_RECAP = re.compile(
    r"(?:what (?:were we (?:talking about|discussing)|did we (?:discuss|talk about)) "
    r"(?:before(?: this| that)?|earlier|previously)"
    r"|what was (?:the|our) (?:previous|earlier|last) (?:topic|subject))"
)


def resolve(router, message, records):
    """Return a prompt, routing metadata and optional non-generative reply."""
    text = " ".join(words(message))
    anchors = router["anchors"]

    def ask(reply, **metadata):
        return (
            anchors["clarify"],
            dict(intent="clarify", decision="clarification", **metadata),
            Answer(reply, "clarification"),
        )

    choice = _CHOICE.fullmatch(text.removesuffix(" please"))
    if choice:
        a, b = (ALIASES.get(part) for part in choice.groups())
        if a != b and a in anchors and b in anchors:
            return ask(
                f"Which would you like to explore first, {LABELS[a]} or {LABELS[b]}?",
                choices=[a, b],
            )
    pick = _PICK.fullmatch(text)
    latest = next(
        (r for r in records if r.get("session_id") and r.get("kind") == "episodic"),
        {},
    )
    offer = latest.get("offered_topic")
    if offer in LABELS and offer in anchors:
        if text in {"yes", "yes please", "sure", "go ahead", "please do"}:
            return anchors[offer], dict(intent=offer, decision="context"), None
        if text in {"no", "no thanks", "not now"}:
            return ask("Okay. What would you like to discuss instead?")
    if pick:
        options = latest.get("choices") or []
        if len(options) != 2 or not all(k in LABELS and k in anchors for k in options):
            return ask("Which topics are you choosing between?")
        topic = options[int(pick[1] in ("second", "latter"))]
        return anchors[topic], dict(intent=topic, decision="context"), None
    if _RECAP.fullmatch(text):
        topic = previous_topic(records)
        if topic not in LABELS or topic not in anchors:
            return ask(
                "I can't identify an earlier topic here. Which one did you mean?"
            )
        return (
            anchors[topic],
            dict(intent=topic, decision="context"),
            Answer(
                f"We were discussing {LABELS[topic]}. Would you like to return to it?",
                "recap",
            ),
        )
    return None
