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


def detail_request(message):
    from .relevance import words

    tokens = words(message)
    if not tokens or len(tokens) > 18 or not _DETAIL_WORDS.issuperset(tokens):
        return False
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
