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


def select(router, message, records, step, version):
    q = normalize(message)
    if q in FOLLOW:
        recent = next((r for r in records if r.get("kind") == "episodic"), {})
        match = re.fullmatch(
            r"gen/" + re.escape(version) + r"/([0-9]{1,5})", recent.get("subject") or ""
        )
        if (
            match
            and recent.get("step") == step
            and int(match[1]) < len(router["domains"])
        ):
            return int(match[1]) * 2 + 1
        return None
    for text in dict.fromkeys((q, paraphrase(q), "what is " + q)):
        topic = topic_id(router, text)
        if topic is not None:
            return topic * 2
    return None
