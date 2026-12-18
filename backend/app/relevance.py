"""Lightweight intent routing. Only prompt prototypes are stored, never replies."""

import re

FILLER = set(
    "a the are and as it an i am of from please how do does explain actually tell about what who where when why is in on at by for to you can me your my could would will should that this these those just so was meant mean no now sorry next instead switch move talk let us asking ask give with really again today help".split()
)


def words(text):
    text = text.casefold().replace("i'm", "i am").replace("what's", "what is")
    return re.findall(r"[^\W_]+", text)


def features(text):
    tokens = words(text)
    for word in tokens:
        yield word
        if len(word) > 4:
            yield "~" + word[:4]
    for left, right in zip(tokens, tokens[1:]):
        yield left + " " + right


def route(router, text):
    """Return a model input, routing label and lexical evidence decision."""
    # Isolate the subject of an explicit correction or topic change.
    subject = re.sub(
        r"^(?:(?:sorry|no|actually|now|please|well|next|so)\s+)*"
        r"(?:(?:what )?i (?:actually )?(?:meant|mean|was asking)(?: (?:was|to ask|about))*"
        r"|(?:can we |let s |lets )?(?:switch|move on|talk)(?: to| about)?"
        r"|(?:can you )?(?:tell me about|explain))\s+",
        "",
        " ".join(words(text)),
    )
    if set(words(subject)) - FILLER:
        text = subject
    vocab = router["vocab"]
    indices = sorted({vocab[f] for f in features(text) if f in vocab})
    tokens = set(words(text))
    content = tokens - FILLER
    known = {w for w in content if w in vocab or (len(w) > 4 and "~" + w[:4] in vocab)}
    if indices:
        weights = router["idf"][indices]
        logits = (
            router["coef"][:, indices] @ (weights / weights.norm()) + router["bias"]
        )
        values, ids = logits.topk(2)
        topic = router["labels"][int(ids[0])]
        gap = float(values[0] - values[1])
    else:
        gap = 0.0
        topic = "clarify"
    if tokens & {"this", "that", "it", "those"} and not content:
        topic = "clarify"
    elif content and (not known or len(known) / len(content) < 0.5):
        topic = "unknown"
    elif gap < router["min_gap"]:
        topic = "clarify" if not content or known == content else "unknown"
    if topic == "unknown":
        decision = "unsupported"
    elif topic in {"clarify", "uncertain_fact", "confusion", "correction"}:
        decision = "clarification"
    else:
        decision = "matched"
    return router["anchors"][topic], dict(intent=topic, decision=decision)
