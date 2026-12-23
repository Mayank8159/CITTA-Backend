"""Fixed private development probes. No training examples are generated here."""

from backend.app.v3_generation import generate
from training.v3.data import prompt_ids

CASES = [
    ("who was buddha",),
    ("what is imperamance",),
    ("what is impermanence",),
    (
        "My kite is orange and my hat is green.",
        "Understood.",
        "What color is my kite?",
    ),
    ("मेरी पतंग नारंगी है और टोपी हरी है।", "ठीक है।", "मेरी पतंग का रंग क्या है?"),
    (
        "Meri patang narangi hai aur topi hari hai.",
        "Theek hai.",
        "Meri patang ka rang kya hai?",
    ),
]


def probes(model, tok):
    for turns in CASES:
        messages = [
            dict(role="user" if i % 2 == 0 else "assistant", content=text)
            for i, text in enumerate(turns)
        ]
        ids = prompt_ids(tok, messages, model.config.context - 96)
        yield dict(
            messages=messages,
            **generate(
                model, tok, ids, temperature=0, repetition_penalty=1, max_new_tokens=96
            ),
        )
