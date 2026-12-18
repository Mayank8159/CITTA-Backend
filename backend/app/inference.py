import hashlib
import math
import os
import re
from functools import lru_cache
from pathlib import Path

import torch
from fastapi import HTTPException
from tokenizers import Tokenizer

from .calculator import calculate
from .model import MindMomentEngine, actions, keys, presets

torch.set_num_threads(int(os.getenv("CITTA_THREADS", "2")))
root = Path(os.getenv("CITTA_MODEL", "runs/nano/D/GRU/17"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@lru_cache(maxsize=1)
def load():
    try:
        checksum = digest(root / "model.pt")
        if checksum != (root / "sha256").read_text().strip():
            raise ValueError
        state = torch.load(root / "model.pt", map_location="cpu", weights_only=True)
        if (
            state["tokenizer"] != digest(root / "tokenizer.json")
            or state["config"]["cell"] != "GRU"
        ):
            raise ValueError
        model = MindMomentEngine(**state["config"])
        model.load_state_dict(state.pop("weights"))
        return (
            model.eval(),
            Tokenizer.from_file(str(root / "tokenizer.json")),
            dict(version=checksum[:16], **state),
        )
    except (OSError, RuntimeError, ValueError, KeyError):
        raise HTTPException(503, "Model unavailable or invalid")


def vector(values):
    return dict(zip(keys, values))


def cognitive(e=None, step=0, action="reflect", context="Baseline state"):
    j, s, a, f, c, b = e or presets["neutral"]
    return dict(
        step=step,
        affect=vector([j, s, a, f, c, b]),
        action=action,
        context=context,
        valence=(j + b - s - a - f) / 3,
        arousal=(a + f + c + 1 - b) / 4,
        phase=["Arising", "Presence", "Dissolution"][step % 3],
    )


def rank(records, query, old):
    words = set(re.findall(r"\w+", query.lower()))

    def score(pair):
        i, r = pair
        terms = set(re.findall(r"\w+", r["description"].lower()))
        return (
            len(words & terms) / math.sqrt(max(1, len(words) * len(terms)))
            + 0.1 / (i + 1)
            + 0.04 * old.get(r["tags"][0] if r["tags"] else "", 0)
        )

    return [
        dict(r, relevance=min(1.0, score((i, r))))
        for i, r in sorted(enumerate(records), key=score, reverse=True)
    ]


@torch.inference_mode()
def respond(message, previous, hidden, records, alpha, variant):
    model, tok, meta = load()
    prompt = [1] + tok.encode(message.lower()).ids[: model.limit - 2] + [4]
    old = previous["affect"]
    selected = rank(records, message, old)
    memory = (
        tok.encode(selected[0]["description"]).ids[: model.limit] if selected else []
    )
    c, h, e, u, i, policy_logits, f = model.moment(
        torch.tensor([prompt]),
        torch.tensor([memory or [0]]),
        torch.tensor([[old[k] for k in keys]], dtype=torch.float),
        torch.tensor([hidden or [0.0] * 128]),
        alpha,
    )
    action = actions[int(policy_logits.argmax())]
    stimulus = list(presets)[int(i.argmax())]
    current = cognitive(e[0].tolist(), previous["step"] + 1, action, stimulus)
    tokens = model.generate(
        prompt, c, tok.get_vocab_size(), variant, 0.85 if variant else 0
    )
    tool = calculate(message)
    reply = tool or tok.decode(tokens).strip()
    if not reply or re.search(
        r"[\x00-\x08\x0b-\x1f]|https?://|<script|\b(?:kill|suicide|hate)\b",
        reply,
        re.IGNORECASE,
    ):
        raise HTTPException(422, "No safe output. Try another prompt.")
    return dict(
        transition_id=current["step"],
        response=reply,
        source="calculator" if tool else "decoder",
        user_emotion=vector(u.sigmoid()[0].tolist()),
        state=current["affect"],
        action=action,
        model_version=meta["version"],
        transition=dict(
            id=current["step"], previous=previous, current=current, stimulus=stimulus
        ),
        tone=f.item(),
        policy=dict(zip(actions, policy_logits.softmax(-1)[0].tolist())),
        model_status="synthetic smoke model",
    ), h[0].tolist()
