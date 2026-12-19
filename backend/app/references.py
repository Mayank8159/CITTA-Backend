"""Bounded clarification and reference resolution for routed conversations."""

import re

from .knowledge import Answer
from .relevance import previous_topic, words

LABELS = {
    "algorithm": "algorithms",
    "loop": "loops",
    "variable": "variables",
    "function": "functions",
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
    "algorithm": "algorithm",
    "loop": "loop",
    "function": "function",
    "variable": "variable",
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


_REPAIR_TOPICS = ALIASES | {
    "chat memory": "memory",
    "conversation history": "memory",
    "message privacy": "privacy",
    "response ratings": "feedback",
    "rating replies": "feedback",
    "model training": "learning",
    "text tokens": "token",
    "programming errors": "code",
    "mental focus": "focus",
    "exam preparation": "study",
    "emotional state": "affect",
    "self attention": "attention",
}
_REPAIR = re.compile(
    r"(?:(?:no|actually|sorry) )?"
    r"(?:by .{1,70}? i (?:mean|meant)|i was referring to|what i meant was|"
    r"i m referring to|i am referring to|i was talking about|the topic is) "
    r"(?:the )?(.+?)(?: please)?"
)
_CORRECT = re.compile(
    r"(?:(?:no|sorry|actually) )?(?:i meant|i mean|make that) (.+?) (?:not|instead of) (.+)"
)
_ORDINALS = ("first", "second", "third", "fourth", "fifth")
_POSITION = re.compile(
    r"(?:what|which) was (?:our|the|my) (first|second|third|fourth|fifth) (?:topic|subject)"
)
_RELATIVE = re.compile(
    r"(?:what came|(?:what|which) (?:subject|topic) came|what did we (?:discuss|talk about)) "
    r"(?:immediately |right )?(before|after) (.+)"
)


def topic_history(records, step):
    """Return a contiguous topic timeline. Refuse to fill gaps from deleted turns."""
    topics = []
    for record in records:
        if not record.get("session_id") or record.get("kind") != "episodic":
            continue
        if record.get("step") != step:
            return []
        step -= 1
        topic = record.get("intent")
        if record.get("offered_topic") or topic not in LABELS:
            continue
        if not topics or topics[-1] != topic:
            topics.append(topic)
    return list(reversed(topics)) if step == 0 else []


def history_reference(text, records, step):
    position = _POSITION.fullmatch(text)
    relative = _RELATIVE.fullmatch(text)
    if not (position or relative):
        return None
    topics = topic_history(records, step)
    if position:
        index = _ORDINALS.index(position[1])
    else:
        anchor = ALIASES.get(relative[2])
        if topics.count(anchor) != 1:
            return False
        index = topics.index(anchor) + (1 if relative[1] == "after" else -1)
    return topics[index] if 0 <= index < len(topics) else False


def resolve(router, message, records, step=None):
    """Return a prompt, routing metadata and optional non-generative reply."""
    text = " ".join(words(message))
    anchors = router["anchors"]

    def ask(reply, **metadata):
        return (
            anchors["clarify"],
            dict(intent="clarify", decision="clarification", **metadata),
            Answer(reply, "clarification"),
        )

    if router.get("contextual_routing"):
        repair = _REPAIR.fullmatch(text)
        if repair:
            topic = _REPAIR_TOPICS.get(repair[1])
            if topic in anchors:
                return anchors[topic], dict(intent=topic, decision="matched"), None
            return ask("Which subject do you mean? Please name one topic.")

    correction = _CORRECT.fullmatch(text)
    if correction:
        intended, rejected = (ALIASES.get(t) for t in correction.groups())
        if intended in anchors and intended != rejected:
            return anchors[intended], dict(intent=intended, decision="matched"), None
        return ask("Which topic should I use instead?")

    reference = history_reference(text, records, step)
    if reference is not None:
        if not reference or reference not in anchors:
            return ask(
                "I can't identify a unique topic from the retained conversation. Which one did you mean?"
            )
        return (
            anchors[reference],
            dict(intent=reference, decision="context"),
            Answer(
                f"The topic was {LABELS[reference]}. Would you like to return to it?",
                "recap",
            ),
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
