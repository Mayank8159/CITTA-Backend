"""Evidence is quoted as data. Tools never accept generated commands."""

import re
import secrets
import time
from uuid import uuid4

from fastapi import HTTPException

from .v2_hybrid import compute, mood, simulate
from .v3_inference import decode
from .v3_retrieval import search


def language(q, requested, prior):
    if requested != "auto":
        return requested
    if re.search(r"(?i)\bhinglish\b", q):
        return "hinglish"
    if re.search(r"(?i)\b(?:in english|english mein)\b", q):
        return "en"
    if re.search(r"[\u0900-\u097f]|\bin hindi\b", q, re.I):
        return "hi"
    if re.search(r"(?i)\b(?:kaise|kya|kaun|batao|hai|mujhe|karo|mein|aaj)\b", q):
        return "hinglish"
    return (
        prior
        if len(q.split()) < 4
        and prior
        and re.match(r"(?i)(more|why|continue|explain it)\b", q)
        else "en"
    )


def tool(q):
    expression = re.sub(r"(?i)\bmultiplied by\b|×", "*", q)
    expression = re.sub(r"(?i)\bdivided by\b|÷", "/", expression)
    if not re.search(r"\d", expression) or len(expression) > 160:
        return None
    try:
        result = compute(expression)
        return (
            result.removeprefix("Calculator · ") if isinstance(result, str) else result
        )
    except (ArithmeticError, ValueError, ImportError):
        return None


def respond(b, state, engine):
    start = time.monotonic()
    q = b.message
    turns = state["turns"]
    last = turns[-1]["reply"] if turns else {}
    lang = language(q, b.language, last.get("language"))
    tone = mood(q)
    tone["arousal"] = tone["intensity"]
    previous = last.get("state", {}).get("citta", 0)
    row = simulate(tone["sentiment"], previous, b.persistence, 1)[0]

    def reply(text, source, hits=None, generated=None):
        result = dict(
            response_id=uuid4().hex,
            response=text,
            source=source,
            model="CITTA Large V3",
            model_version=engine[2]["model_version"] if generated else None,
            language=lang,
            user_emotion=tone,
            response_emotion=mood(text),
            state=row,
            citations=hits or [],
            latency_ms=round(1000 * (time.monotonic() - start), 2),
        )
        if generated:
            result.update(usage=generated["usage"], stop=generated["stop"])
        return result

    hits = []
    if b.mode == "hybrid":
        computed = tool(q)
        if computed is not None:
            return reply(str(computed), "calculator")
        if (
            re.fullmatch(
                r"(?i)(?:summarize (?:our|this) conversation|what did i ask (?:you )?earlier)\??",
                q,
            )
            and turns
        ):
            return reply(
                "Recent questions\n"
                + "\n".join(t["message"][:130] for t in turns[-5:]),
                "memory",
            )
        prior = (last.get("citations") or [None])[0]
        hits = search(q, prior)[:1]

    def quote():
        h = hits[0]
        prefix = (
            ("Showing results for “" + h["matched_term"] + "”.\n\n")
            if h["corrected"]
            else ""
        )
        if h["background"]:
            prefix += (
                "Related background from "
                + h["title"]
                + ". This excerpt may only cover part of your question.\n\n"
            )
        return reply(prefix + h["passage"], "retrieval", hits)

    if hits and (not engine or not engine[2]["grounded"]):
        return quote()
    if not engine or (b.mode != "completion" and not engine[2]["chat"]):
        if b.mode != "hybrid":
            raise HTTPException(503, "No eligible checkpoint for this mode")
        return reply(
            "This preview can search the local encyclopedia and calculate. Neural conversation is awaiting a reviewed checkpoint.",
            "unavailable",
        )
    if b.mode != "completion" and re.search(
        r"(?i)\b(?:current|latest|today|yesterday|live score)\b", q
    ):
        return reply(
            "I cannot verify current events from this offline snapshot.",
            "clarification",
        )
    settings = {
        k: getattr(b, k)
        for k in (
            "max_new_tokens",
            "temperature",
            "top_p",
            "top_k",
            "repetition_penalty",
        )
    }
    settings["seed"] = secrets.randbits(32) if b.seed is None else b.seed
    evidence = hits[0]["passage"] if hits else ""
    try:
        out = decode(
            engine,
            q,
            turns,
            lang,
            evidence,
            b.mode,
            settings,
            state["summary"],
            tone["style"],
        )
    except ValueError as exc:
        if hits:
            return quote()
        raise HTTPException(422, "Shorten the prompt or response budget") from exc
    text = out["text"] if out else ""
    if (
        not text.strip()
        or text.strip() == q
        or re.search(r"https?://|<\||[\x00-\x08]", text)
        or out["stop"] == "repetition"
    ):
        if hits:
            return quote()
        return reply(
            "I couldn't generate a usable response. Try a shorter or more specific prompt.",
            "clarification",
        )
    if hits:
        # Do not assert that a citation supports novel claims before a grounding review.
        if text.strip().casefold() not in evidence.casefold():
            return quote()
    return reply(text, "neural_with_retrieval" if hits else "neural", hits, out)
