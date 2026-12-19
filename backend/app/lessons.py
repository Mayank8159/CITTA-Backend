"""Session-local navigation between two supported subjects."""

import re

from .followups import detail_request
from .knowledge import Answer
from .references import ALIASES, LABELS
from .relevance import route, words

_PAIR = re.compile(
    r"(?:(?:could|can|would) you |please )?"
    r"(?:explain|describe|tell me about|what are|compare|discuss) "
    r"(?:both )?(.+?) (?:and|versus|vs) (.+?)(?: together| please)?"
)
_SELECT = re.compile(
    r"(?:(?:now |and )?(?:give me |show me )?(?:an example of |an example for |"
    r"explain |what about |tell me about |go back to )?)"
    r"(?:the )?(first|second|former|latter|other)(?: one| subject| topic)?(?: please)?"
)


def lesson_turn(router, message, records, step):
    lessons = router["lessons"]
    anchors = router["anchors"]
    text = " ".join(words(message))

    def ask(question):
        return (
            anchors["clarify"],
            dict(intent="clarify", decision="clarification"),
            Answer(question, "clarification"),
        )

    def teach(topic, index, choices=None):
        if index >= len(lessons[topic]):
            return ask("That was my last example. What would you like to explore next?")
        meta = dict(intent=topic, decision="context", lesson_index=index)
        if choices:
            meta["choices"] = choices
        return (
            anchors[topic],
            meta,
            Answer(lessons[topic][index], "lesson", subject=topic),
        )

    pair = _PAIR.fullmatch(text)
    if pair:
        parts = pair.groups()
        if any("and" in part.split() for part in parts):
            return ask("Could you choose two subjects to start with?")
        topics = []
        for part in parts:
            topic = ALIASES.get(part)
            if not topic:
                _, match = route(router, part)
                topic = match["intent"]
            topics.append(topic)
        if all(t in lessons for t in topics) and topics[0] != topics[1]:
            reply = "\n".join(
                f"{LABELS[t].capitalize()} — {lessons[t][0]}" for t in topics
            )
            return (
                anchors[topics[0]],
                dict(intent="pair", decision="context", choices=topics),
                Answer(reply, "lesson"),
            )
        if any(t in lessons for t in topics):
            return ask(
                "I couldn't identify two distinct subjects. Could you name them separately?"
            )

    recent = next(
        (r for r in records if r.get("session_id") and r.get("kind") == "episodic"), {}
    )
    if recent.get("step") != step:
        return (
            ask("Which topics are you choosing between?")
            if _SELECT.fullmatch(text)
            else None
        )
    options = recent.get("choices") or []
    select = _SELECT.fullmatch(text)
    if select and len(options) == 2 and all(t in lessons for t in options):
        if select[1] == "other":
            if recent.get("intent") not in options:
                return ask("Which subject do you mean, the first or the second?")
            index = 1 - options.index(recent["intent"])
        else:
            index = int(select[1] in ("second", "latter"))
        return teach(
            options[index],
            int("example" in text or recent.get("pending_example", False)),
            options,
        )
    if select and not options:
        return ask("Which topics are you choosing between?")
    if detail_request(message, contextual=True):
        topic = recent.get("intent")
        if topic == "pair":
            return (
                anchors["clarify"],
                dict(
                    intent="clarify",
                    decision="clarification",
                    choices=options,
                    pending_example=True,
                ),
                Answer(
                    "Which example would you like, the first or the second?",
                    "clarification",
                ),
            )
        if topic in lessons and recent.get("lesson_index") is not None:
            return teach(topic, recent["lesson_index"] + 1, options)
    return None
