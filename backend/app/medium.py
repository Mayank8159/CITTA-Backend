"""Bounded retrieval for the Medium pilot. Never guess missing facts."""

import re
from functools import lru_cache

from .knowledge import Answer
from .relevance import FILLER, features, words


def normalize(text):
    q = " ".join(re.findall(r"[a-z0-9']+", text.lower().replace("\u2019", "'")))
    q = (
        q.replace("what's ", "what is ")
        .replace("i'm ", "i am ")
        .replace("how's ", "how is ")
    )
    q = (
        re.sub(
            r"^(?:hey |hi |hello )?(?:citta |there )?(?:please )?(?:(?:can|could|would) you )?(?:please )?",
            "",
            q,
        )
        or q
    )
    q = re.sub(r" (?:please|in simple words|in simple terms|briefly|for me)$", "", q)
    q = re.sub(
        r"^(?:tell me about|tell me|explain to me|explain|describe|define|what is meant by|do you know) ",
        "",
        q,
    )
    q = re.sub(
        r"^(?:what is |which is )?(?:the )?capital (?:city )?of (?:the )?",
        "capital of ",
        q,
    )
    q = re.sub(
        r"^(.+)'s capital(?: city)?$",
        r"capital of \1",
        q.removeprefix("what is ") if "'s capital" in q else q,
    )
    q = re.sub(
        r"^(?:what is |which is )?(?:the )?capital of (?:the )?", "capital of ", q
    )
    q = re.sub(
        r"^(?:how can i|how should i|what is the best way to|tips (?:for|to)) ",
        "how do i ",
        q,
    )
    q = re.sub(r"^(?:what does |what do )(.+) mean$", r"\1", q)
    q = re.sub(r"\b(?:tidy(?: up)?|clean up) my (?:bed)?room$", "clean my room", q)
    # Embedded questions use a different word order from direct questions.
    q = re.sub(r"^why (.+) (is|are) (.+)$", r"why \2 \1 \3", q)
    q = re.sub(r"^what (the [a-z]+) does$", r"what does \1 do", q)
    q = re.sub(r"^when (.+) became (.+)$", r"when did \1 become \2", q)
    q = re.sub(
        r"^(?:what is |which is )?the (largest|biggest|highest|tallest) (.+?)(?: in the world| on earth)?$",
        r"the \1 \2",
        q,
    )
    return (
        q.replace("biggest", "largest")
        .replace("world war two", "world war ii")
        .replace("world war one", "world war i")
    )


@lru_cache(maxsize=2)
def index(rows):
    questions, details = {}, {}
    for domain, prompts, answer, detail in rows:
        key = "medium/" + prompts[0]
        details[key] = (domain, detail)
        for prompt in prompts:
            q = normalize(prompt)
            if q in questions and questions[q][2] != key:
                raise ValueError("Ambiguous Medium prompt: " + q)
            questions[q] = (domain, answer, key)
    return questions, details


def paraphrase(q):
    """Reduce polite wrappers and common question constructions without dropping names."""
    q = re.sub(
        r"^(?:actually|well|i want to know|please answer this|answer this) ", "", q
    )
    q = re.sub(r"^(?:in )?(?:what|which) year did ", "when did ", q)
    q = re.sub(
        r"^(?:which|what) country has (.+) (?:as|for) its capital$", r"where is \1", q
    )
    q = re.sub(r"^(.+) is the capital of (?:what|which) country$", r"where is \1", q)
    q = re.sub(r"^what (.+) stands for$", r"what does \1 stand for", q)
    q = re.sub(r"^how come ", "why ", q)
    q = re.sub(
        r"^why (?:our |my )?(?:wet )?(?:laundry|clothes) dry(?: outside)?$",
        "why do wet clothes dry",
        q,
    )
    q = re.sub(
        r"^i am (?:feeling )?(?:so |pretty |really |very )?lonely(?: tonight| today)?$",
        "i feel lonely",
        q,
    )
    q = re.sub(
        r"^i (?:have|got) (?:some )?(?:great|wonderful|exciting) news$",
        "i have good news",
        q,
    )
    q = re.sub(r"^what (.+) is$", r"what is \1", q)
    q = re.sub(
        r"^how (.+) (works|forms|happens)$", lambda m: f"how does {m[1]} {m[2][:-1]}", q
    )
    q = re.sub(r"^i've got ", "i have ", q)
    q = re.sub(r"^i have some (?:great|exciting|good) news$", "i have good news", q)
    q = re.sub(r"^i could (?:really )?use ", "i need ", q)
    q = re.sub(r"^i need help (?:planning|preparing) ", "help me plan ", q)
    q = re.sub(r"^how do i start (?:keeping|writing) ", "how do i keep ", q)
    q = re.sub(r"^why we ", "why do we ", q)
    q = re.sub(
        r"^why does (?:wet )?(?:clothing|laundry) dry$", "why do wet clothes dry", q
    )
    q = re.sub(r"^what purpose (?:do|does) (.+) serve$", r"what are \1 for", q)
    q = re.sub(r"^when (.+) fell$", r"when did \1 fall", q)
    q = q.replace("turn into a republic", "become a republic")
    return q


# Remaining content must be supported by the selected topic. Avoid guessing
# missing entities and merging two questions that share a few common words.
FUNCTION = (
    FILLER
    | set(
        "a bit about briefly citta currently describe detail details did give having hey hi more much new out our own simple some something terms there through up very want words explain like know need way yesterday tonight".split()
    )
) - {"no", "who", "why", "when", "where", "how", "will"}
QUESTIONS = {"who", "why", "when", "where", "how"}


def learned_match(rows, matcher, q):
    tokens = set(words(q))
    content = tokens - FUNCTION - QUESTIONS
    if (
        not content
        or len(content) > 10
        or tokens & {"no", "not", "never", "without", "except", "versus", "vs"}
    ):
        return None
    vocab = matcher["vocab"]
    indices = sorted({vocab[f] for f in features(q) if f in vocab})
    if not indices:
        return None
    w = matcher["idf"][indices]
    scores = matcher["coef"][:, indices] @ (w / w.norm()) + matcher["bias"]
    best, ids = scores.topk(2)
    if float(best[0] - best[1]) < matcher["min_gap"]:
        return None
    _, prompts, _, _ = rows[int(matcher["labels"][int(ids[0])])]
    known = set(words(" ".join(prompts)))
    if not content <= known or not (tokens & QUESTIONS) <= known:
        return None
    if not any(
        (set(words(p)) - FUNCTION - QUESTIONS) <= content
        and (set(words(p)) - FUNCTION - QUESTIONS)
        for p in prompts
    ):
        return None
    return normalize(prompts[0])


def respond_medium(rows, text, records, step, *, expanded=False, matcher=None):
    questions, details = index(rows)
    q = normalize(text)
    match = questions.get(q) or questions.get("what is " + q)
    if not match and expanded:
        alternate = paraphrase(q)
        match = questions.get(alternate) or questions.get("what is " + alternate)
    if not match and matcher is not None:
        match = questions.get(learned_match(rows, matcher, q))
    if match:
        domain, answer, key = match
        if expanded and domain == "chat" and "lonely" in q.split():
            answer = "Feeling lonely can be hard. Would you like to talk about your day or just have some company?"
        return Answer(
            answer, "conversation" if domain == "chat" else "knowledge", subject=key
        ), dict(intent=domain, decision="matched")
    if q in {
        "more",
        "tell me more",
        "go on",
        "continue",
        "explain further",
        "further",
        "more about it",
        "give me an example",
        "why",
        "how so",
        "elaborate",
        "more details",
        "give an example",
        "say more",
    }:
        last = next((r for r in records if r.get("kind") == "episodic"), {})
        key = last.get("subject")
        if last.get("step") == step and key in details:
            domain, detail = details[key]
            return Answer(
                detail, "conversation" if domain == "chat" else "knowledge"
            ), dict(intent=domain, decision="context")
        return Answer("Which topic would you like to explore?", "clarification"), dict(
            intent="clarify", decision="clarification"
        )
    return Answer(
        "I don't have a reliable answer for that yet. Try a basic question about science, history, geography or daily tasks.",
        "clarification",
    ), dict(intent="unknown", decision="unsupported")
