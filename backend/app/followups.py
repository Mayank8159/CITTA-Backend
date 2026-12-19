"""Training and serving share the same explicit subject and follow-up cues."""


def example_prompt(anchor, index):
    return ("example", "another", "more")[index] + " " + anchor


def followup_prompt(router, topics, records):
    count = 0
    for record in records:
        if not record.get("session_id") or record.get("kind") != "episodic":
            continue
        topic = record.get("intent")
        if topic == "followup":
            count += 1
            continue
        if topic in topics:
            if count >= 3:
                return None, True
            return example_prompt(router["anchors"][topic], count), False
        break
    return None, False


# Only topic-free requests can inherit the preceding turn. An unfamiliar noun
# sends the full question to the classifier rather than assuming a subject.
_DETAIL_WORDS = frozenset(
    "can could would will you i we please me us it that this a an the another one some of about on in how do get show give tell say provide explain elaborate expand more further detail details example examples bit go little few simple specific real world concrete practical everyday illustration illustrate clarify explain help through walk take make break down unpack out flesh like see have want understand your answer response point idea mean what look might is are was does practice d need for with such as exactly sounds work works".split()
)
_DETAIL_CUES = frozenset(
    "illustrate illustration example examples detail details elaborate expand concrete unpack clarify".split()
)


_EXTRA_WORDS = frozenset(
    "less abstract terms sketch show put be specific clearer simpler realistic quick brief "
    "demonstrate describe scenario situation case sample expand deeper into plain language "
    "demonstration imagine picture rephrase differently easy way happens actually again".split()
)
_EXTENDED_WORDS = _DETAIL_WORDS | _EXTRA_WORDS
_EXTRA_CUES = frozenset(
    "demonstrate demonstration scenario sketch rephrase deeper picture".split()
)


# Presentation modifiers alone must never activate a follow-up.
_STYLE_WORDS = frozenset(
    "short long concise detailed beginner basic easy clear good better typical relatable "
    "realistic useful actual worked working step steps by small tiny possible different "
    "familiar common concrete accessible everyday action simplest easily understand "
    "imagine spell run talk guide through plain english using less jargon technical "
    "might be example sample instance situation please just again so still not sure "
    "following exactly say meant explain saying".split()
)
_CONTEXT_WORDS = _EXTENDED_WORDS | _STYLE_WORDS


def detail_request(message, *, extended=False, contextual=False):
    from .relevance import words

    tokens = words(message)
    extended = extended or contextual
    allowed = (
        _CONTEXT_WORDS if contextual else _EXTENDED_WORDS if extended else _DETAIL_WORDS
    )
    if not tokens or len(tokens) > 18 or not allowed.issuperset(tokens):
        return False
    if contextual and (
        "instance" in tokens
        or {"case", "describe"} <= set(tokens)
        or {"say", "more"} <= set(tokens)
        or {"spell", "out"} <= set(tokens)
        or {"plain", "english"} <= set(tokens)
        or {"step", "by"} <= set(tokens)
    ):
        return True
    if extended and (
        _EXTRA_CUES.intersection(tokens)
        or {"less", "abstract"} <= set(tokens)
        or {"more", "specific"} <= set(tokens)
        or {"show", "works"} <= set(tokens)
        or {"simpler", "terms"} <= set(tokens)
    ):
        return True
    if _DETAIL_CUES.intersection(tokens):
        return True
    # Separable verbs also allow a pronoun between verb and particle.
    tokens = [t for t in tokens if t not in {"it", "this", "that"}]
    pairs = set(zip(tokens, tokens[1:]))
    return bool(
        pairs.intersection(
            {
                ("say", "more"),
                ("tell", "more"),
                ("in", "practice"),
                ("go", "on"),
                ("look", "like"),
                ("break", "down"),
                ("flesh", "out"),
                ("walk", "me"),
            }
        )
        or ("more" in tokens and "tell" in tokens)
    )


def routed_detail(router, message):
    from .relevance import route, words

    if detail_request(
        message,
        extended=router.get("extended_followups", False),
        contextual=router.get("contextual_routing", False),
    ):
        return True
    vocabulary = router.get("detail_vocab")
    if not vocabulary:
        return False
    tokens = words(message)
    if not 2 <= len(tokens) <= 18 or set(tokens).difference(_CONTEXT_WORDS, vocabulary):
        return False
    _, decision = route(router, message, allow_elaboration=True)
    return decision["intent"] == "elaboration"


def example_context(cue, context, records):
    """Normalize only the question preceding a first example, keeping the answer."""
    if cue.startswith("example "):
        for record in records:
            if record.get("session_id") and record.get("kind") == "episodic":
                length = record.get("question_length")
                if length and record["description"] == context:
                    return cue.removeprefix("example ") + context[length:]
                break
    return context
