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


_TRANSITION = re.compile(
    r"^(?:(?:on|to) (?:a different|a new|another|an unrelated) (?:topic|subject|note)"
    r"|(?:changing|switching) (?:the )?(?:subject|topics?)"
    r"|moving on|new (?:topic|subject)) "
)
_RETURN = re.compile(
    r"(?:(?:can|could|shall) we |let s |lets |please )?"
    r"(?:(?:go |get |come |switch )?back to|return to|revisit) "
    r"(?:(?:the|our|that) )?(?:previous|earlier|last) (?:topic|subject)(?: please)?"
)
_OTHER_SENSES = {
    "memory": {
        "ram",
        "gigabytes",
        "gb",
        "capacity",
        "installed",
        "laptop",
        "phone",
        "disk",
    },
    "privacy": {"pin", "passcode", "password", "bank", "unlock"},
    "token": {"parking", "subway", "ticket", "crypto", "access", "authentication"},
    "focus": {"camera", "lens", "autofocus"},
    "code": {"postal", "zip", "access", "door", "verification"},
}


_OUTSIDE_DOMAINS = {
    "token": {"locker", "arcade", "game", "vending", "coin", "casino", "fare"},
    "planning": {"bus", "railway", "ferry", "train", "flights", "flight", "metro"},
    "study": {"abroad", "visa", "tuition", "scholarship", "admissions"},
}
_QUESTION_FRAME = re.compile(
    r"^(?:(?:what is|explain) the (?:purpose|meaning|role) of "
    r"|(?:how (?:do|can|should) i|where (?:do|can|should) i) "
    r"(?:start|begin|deal|cope) with (?:an? )?)"
)


def previous_topic(records):
    """Records are newest first and already filtered to the current session."""
    current = None
    for record in records:
        if not record.get("session_id") or record.get("kind") != "episodic":
            continue
        topic = record.get("intent")
        if topic == "followup" or record.get("offered_topic") or record.get("choices"):
            continue
        if not topic:
            break  # Do not jump across tools, unknown subjects or legacy turns.
        if current is None:
            current = topic
        elif topic != current:
            return topic
    return None


def route(router, text, records=(), *, allow_elaboration=False):
    """Return a model input, routing label and lexical evidence decision."""
    normalized = " ".join(words(text))
    if _RETURN.fullmatch(normalized):
        prior = previous_topic(records)
        if prior in router["anchors"]:
            return router["anchors"][prior], dict(intent=prior, decision="context")
        return router["anchors"]["clarify"], dict(
            intent="clarify", decision="clarification"
        )
    normalized = _TRANSITION.sub("", normalized)
    natural = router.get("natural_followups", False)
    if natural:
        normalized = _QUESTION_FRAME.sub("", normalized)
    # Isolate the subject of an explicit correction or topic change.
    subject = re.sub(
        r"^(?:(?:sorry|no|actually|now|please|well|next|so)\s+)*"
        r"(?:(?:what )?i (?:actually )?(?:meant|mean|was asking)(?: (?:was|to ask|about))*"
        r"|(?:(?:can|could) we |let s |lets )?(?:switch|move on|talk|turn|discuss|revisit)(?: to| about)?"
        r"|(?:(?:can|could) you )?(?:tell me about|explain|what about))\s+",
        "",
        normalized,
    )
    if set(words(subject)) - FILLER:
        text = subject
    # Disambiguate the verb from the model's affect topic only for reply ratings.
    if (
        router.get("contextual_routing")
        and re.search(r"\b(?:votes?|ratings?|feedback|upvotes?|downvotes?)\b", text)
        and re.search(r"\b(?:answer|reply|response|model|chatbot)s?\b", text)
    ):
        text = re.sub(r"\baffect(?:s|ed)?\b", "influence", text)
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
        if router.get("detail_vocab") and not allow_elaboration:
            # A named subject must compete against other subjects, never a request for more detail.
            logits[router["labels"].index("elaboration")] = -float("inf")
        values, ids = logits.topk(2)
        topic = router["labels"][int(ids[0])]
        gap = float(values[0] - values[1])
    else:
        gap = 0.0
        topic = "clarify"
    if tokens & {"this", "that", "it", "those"} and not content:
        topic = "clarify"
    elif tokens.intersection(_OTHER_SENSES.get(topic, ())):
        topic = "unknown"
    elif (
        router.get("advanced")
        and topic == "planning"
        and tokens.intersection({"plan", "plans"})
        and (
            tokens.intersection({"roaming", "cellular", "prepaid", "sim"})
            or re.search(
                r"\b(?:phone|mobile|data|calling) plans?\b|\binternational calls?\b",
                text,
            )
        )
    ):
        topic = "unknown"
    elif natural and tokens.intersection(_OUTSIDE_DOMAINS.get(topic, ())):
        topic = "unknown"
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
