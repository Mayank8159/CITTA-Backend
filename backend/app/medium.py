"""Bounded retrieval for the Medium pilot. Never guess missing facts."""

import re
from functools import lru_cache

from .knowledge import Answer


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


def respond_medium(rows, text, records, step):
    questions, details = index(rows)
    q = normalize(text)
    match = questions.get(q) or questions.get("what is " + q)
    if match:
        domain, answer, key = match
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
