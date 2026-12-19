"""Conservative classifier for the reply-free Medium checkpoint."""

import re

from .medium import FUNCTION, QUESTIONS, normalize, paraphrase
from .relevance import features, words

FOLLOW = frozenset(
    "more|go on|continue|elaborate|say more|more details|tell me more|more about it|further|explain further|give me an example|give an example|how so|why|can you expand on that|expand on that|more about this".split(
        "|"
    )
)


def topic_id(router, query):
    matcher = router["matcher"]
    vocab = matcher["vocab"]
    tokens = set(words(query))
    if not tokens:
        return None
    restricted = bool(
        tokens & {"not", "no", "never", "without", "except", "versus", "vs"}
    )
    indices = sorted({vocab[f] for f in features(query) if f in vocab})
    if not indices:
        return None
    w = matcher["idf"][indices]
    logits = matcher["coef"][:, indices] @ (w / w.norm()) + matcher["bias"]
    best, ids = logits.topk(2)
    if float(best[0] - best[1]) < matcher["min_gap"]:
        return None
    topic = int(matcher["labels"][int(ids[0])])
    allowed = set(router["allowed"][topic])
    if any(vocab.get(t) not in allowed for t in tokens - FUNCTION):
        return None
    # Respect question type and refuse incomplete named entities.
    significant = {vocab.get(t) for t in tokens - FUNCTION - QUESTIONS}
    groups = router["required"][topic]
    if restricted and not any(set(group) == significant for group in groups):
        return None
    if not any(set(group) <= significant for group in groups):
        return None
    return topic


def select_turn(router, message, records, step, version, variant=0):
    q = normalize(message)
    extra = router.get("extra", {})
    if q in FOLLOW or (
        extra
        and q
        in {
            "keep going",
            "what else",
            "another detail",
            "one more thing",
            "anything else",
            "a bit more",
            "more please",
        }
    ):
        recent = next((r for r in records if r.get("kind") == "episodic"), {})
        match = re.fullmatch(
            r"gen/" + re.escape(version) + r"/([0-9]{1,5})(?:/([12]))?",
            recent.get("subject") or "",
        )
        if not match or recent.get("step") != step:
            return None
        topic = int(match[1])
        if topic >= len(router["domains"]):
            return None
        depth = int(match[2] or 0) + 1
        if depth == 1:
            return topic * 2 + 1, topic, depth
        if topic in extra:
            return extra[topic] + depth - 1, topic, depth
        return None
    for text in dict.fromkeys((q, paraphrase(q), "what is " + q)):
        topic = topic_id(router, text)
        if topic is not None:
            code = extra[topic] if variant % 2 and topic in extra else topic * 2
            return code, topic, 0
    return None


def select(router, message, records, step, version):
    turn = select_turn(router, message, records, step, version)
    return turn[0] if turn else None
