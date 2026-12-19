"""CPU inference for the optional v13 reply tone and daily intent heads."""

import re
import unicodedata

from .model import keys


def tokens(text):
    text = unicodedata.normalize("NFC", text.casefold())
    return re.findall(r"[a-z0-9]+|[\u0900-\u0963\u0966-\u097f]+", text)


def tone_features(text):
    words = tokens(text)
    features = set(words)
    features.update(" ".join(pair) for pair in zip(words, words[1:]))
    if "?" in text:
        features.add("?")
    return features


def predict_tone(head, text):
    # The intercept gives unseen language a restrained baseline.
    ids = [head["index"][w] for w in sorted(tone_features(text)) if w in head["index"]]
    adjustment = head["weights"][ids].sum(0) if ids else 0
    return (head["base"] + adjustment).clamp(0, 1).tolist()


def describe(values):
    scores = dict(zip(keys, (round(float(v), 4) for v in values), strict=True))
    levels = {
        key: "high" if v >= 0.7 else "moderate" if v >= 0.35 else "low"
        for key, v in scores.items()
    }
    return dict(response_emotion=scores, response_emotion_levels=levels)


# A classifier can only fill a gap after exact and contextual routing.
WRAPPERS = set(
    "a the i me my please help can could you would to want need how do should for with is am feel give some really very me mera meri mujhe hai hain ka ki ke ko se par mein kya kaise main bahut ji ho hu karo karu batao मुझे मेरी मेरा है हैं के को का की में मैं से लिए कैसे क्या बहुत कृपया बताओ".split()
)


def concepts(ws):
    return sorted(set(ws) - WRAPPERS)


def predict_intent(head, ws):
    terms = concepts(ws)
    if not terms or any(t not in head["index"] for t in terms):
        return None
    ids = [head["index"][t] for t in terms]
    # Don't absorb requests combining topics or adding unsupported qualifiers.
    allowed = set.intersection(*(set(head["owners"][i]) for i in ids))
    if len(allowed) != 1:
        return None
    confidence, label = (
        (head["weights"][:, ids].sum(1) + head["bias"]).softmax(0).max(0)
    )
    if confidence.item() < 0.8 or label.item() not in allowed:
        return None
    return head["rows"][label.item()]
