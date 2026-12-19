"""Select v14 replies only from explicit first-person cues and bounded context."""

import re

import torch

from .indic import IndicDecoder
from .knowledge import Answer
from .reply_heads import tokens

CUES = {
    (
        "sad",
        "en",
    ): "i am sad|i m sad|i feel sad|i feel down|i feel low|i am feeling low|i m feeling low|i m feeling sad|i am feeling sad|i feel lonely|i m lonely|i am lonely",
    (
        "worried",
        "en",
    ): "i m worried|i am worried|i feel worried|i am nervous|i m nervous|i feel anxious|i m anxious|i am anxious|i m stressed|i am stressed|i feel overwhelmed|i am overwhelmed|i m overwhelmed",
    (
        "angry",
        "en",
    ): "i am angry|i m angry|i feel angry|i am frustrated|i m frustrated|i feel frustrated",
    (
        "happy",
        "en",
    ): "i am happy|i m happy|i feel happy|i am excited|i m excited|i feel excited|i m thrilled|i am thrilled",
    ("sad", "hi"): "मैं उदास हूँ|मैं उदास हूं|मेरा मन उदास है|मुझे दुख हो रहा है",
    (
        "worried",
        "hi",
    ): "मैं परेशान हूँ|मैं परेशान हूं|मुझे चिंता हो रही है|मुझे डर लग रहा है|मैं तनाव में हूँ|मैं चिंतित हूँ|मैं घबराया हुआ हूँ|मैं घबराई हुई हूँ",
    ("angry", "hi"): "मुझे गुस्सा आ रहा है|मैं नाराज़ हूँ|मैं गुस्से में हूँ",
    ("happy", "hi"): "मैं खुश हूँ|मैं खुश हूं|मुझे खुशी हो रही है|मैं उत्साहित हूँ",
    (
        "sad",
        "mix",
    ): "main udaas hu|main udas hu|main udaas hoon|main sad hu|mujhe bura lag raha hai|mera mood off hai|mera mann udaas hai|mera man udas hai",
    (
        "worried",
        "mix",
    ): "main pareshan hu|main pareshan hoon|mujhe tension ho rahi hai|mujhe dar lag raha hai|main stressed hu|main nervous hu",
    ("angry", "mix"): "mujhe gussa aa raha hai|main gusse mein hu|main angry hu",
    (
        "happy",
        "mix",
    ): "main khush hu|main khush hoon|main excited hu|main happy hu|mujhe khushi ho rahi hai",
}
PHRASES = {
    tuple(tokens(phrase)): label
    for label, variants in CUES.items()
    for phrase in variants.split("|")
}
OPTIONAL = {
    "really",
    "very",
    "so",
    "today",
    "right",
    "now",
    "आज",
    "बहुत",
    "अभी",
    "aaj",
    "bahut",
    "abhi",
}
CONNECT = {"and", "so", "aur", "और", "तो", "toh"}


def cue(message):
    if message.lstrip().startswith(('"', "'", "“", "‘", ">")):
        return None
    # Drop trailing modifiers only from the clause that precedes punctuation.
    # Keep time words starting the task, e.g. "आज का प्लान".
    clauses = re.split(r"[.!।,;:]+", message, maxsplit=1)
    words = tokens(clauses[0])
    if len(clauses) == 2:
        while words and words[-1] in OPTIONAL:
            words.pop()
        words.extend(tokens(clauses[1]))
    # Normalize common intensifiers without dropping the task after the cue.
    normalized = re.sub(
        r"\b(?:a little|a bit|kind of) (?=nervous|worried|anxious|sad|angry|excited)",
        "",
        " ".join(words),
    )
    words = normalized.split()
    for n in range(2, min(len(words), 10) + 1):
        for prefix in (True, False):
            phrase = words[:n] if prefix else words[-n:]
            if label := PHRASES.get(tuple(w for w in phrase if w not in OPTIONAL)):
                rest = words[n:] if prefix else words[:-n]
                if (
                    prefix
                    and label[1] == "en"
                    and rest[:3] in (["about", "my", "trip"], ["about", "the", "trip"])
                ):
                    rest = rest[3:]
                if rest and all(w in OPTIONAL for w in rest):
                    rest = []
                if rest and rest[0 if prefix else -1] in CONNECT:
                    rest.pop(0 if prefix else -1)
                if not rest and "?" in message:
                    return None
                return *label, " ".join(rest)
    return None


class Adaptive:
    def __init__(self, bundle):
        self.extended = bundle.get("extended", False)
        self.plans = {tuple(k): i for i, k in enumerate(bundle["plans"])}
        self.vocab = bundle["vocabulary"]
        self.decoder = IndicDecoder(len(self.plans), len(self.vocab))
        self.decoder.load_state_dict(bundle["weights"])
        self.decoder.eval()

    def respond(self, message, records, step, version, indic, variant=0):
        if self.extended:
            message = re.sub(
                r"\b(?:a bit|a little|kaafi|kafi)\s+", "", message, flags=re.I
            )
            message = message.replace("थोड़ा ", "")
            message = re.sub(r"\bdelighted\b", "happy", message, flags=re.I)
            continuation = self.continue_advice(message, records, step, version, indic)
            if continuation:
                return continuation
        found = cue(message)
        if found:
            mood, lang, request = found
            style = "upbeat" if mood == "happy" else "gentle"
            origin = "explicit"
        else:
            recent = next((r for r in records if r.get("kind") == "episodic"), {})
            marker = re.fullmatch(
                r"style/" + re.escape(version) + r"/(gentle|upbeat)",
                recent.get("subject") or "",
            )
            if not marker or recent.get("step") != step:
                return None
            style = marker[1]
            request = message
            origin = "previous_turn"

        if request:
            route = indic.route(request, [], 0, version)
            if not route or route[0] is None or route[1] != "daily":
                return None
            row, depth = indic.position(route[0])
            key, domain, _, lang = indic.topics[row]
            if depth or (key, style, lang) not in self.plans:
                return None
            plan = (
                key,
                style + "_more" if self.extended and variant % 2 else style,
                lang,
            )
            subject = f"indic/{version}/{row}/0"
        else:
            plan = ("listen", mood, lang)
            domain = "chat"
            subject = f"style/{version}/{style}"
        return self.answer(plan, subject, domain, style, origin)

    def continue_advice(self, message, records, step, version, indic):
        if " ".join(tokens(message)) not in {
            "another tip",
            "one more tip",
            "any other advice",
            "tell me more",
            "और बताओ",
            "एक और सुझाव",
            "aur batao",
            "ek aur tip",
        }:
            return None
        turns = [r for r in records if r.get("kind") == "episodic"][:2]
        if len(turns) != 2 or [r.get("step") for r in turns] != [step, step - 1]:
            return None
        last, first = turns
        style = first.get("reply_style")
        match = re.fullmatch(
            r"indic/" + re.escape(version) + r"/(\d{1,4})/1", last.get("subject") or ""
        )
        if (
            not match
            or style not in {"gentle", "upbeat"}
            or first.get("subject") != last["subject"][:-1] + "0"
        ):
            return None
        row = int(match[1])
        if row >= len(indic.topics):
            return None
        key, domain, _, lang = indic.topics[row]
        plan = (key, style if first.get("alternate") else style + "_more", lang)
        if plan in self.plans:
            return self.answer(plan, None, domain, style, "topic_followup")
        return None

    def answer(self, plan, subject, domain, style, origin):
        lang = plan[-1]
        output = self.decoder.generate(torch.tensor([self.plans[plan]]))[0].tolist()
        if 2 not in output:
            raise RuntimeError("Incomplete adaptive reply")
        reply = " ".join(self.vocab[t] for t in output[: output.index(2)])
        return Answer(reply, "decoder", subject=subject), dict(
            intent=domain,
            decision="matched",
            language=lang,
            style=style,
            style_source=origin,
            **(
                {"alternate": True}
                if plan[1].endswith("_more") and origin != "topic_followup"
                else {}
            ),
        )
