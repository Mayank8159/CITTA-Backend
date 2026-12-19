import pytest
import torch

from backend.app.reply_heads import describe, predict_intent, predict_tone, tokens
from training.indic_v13 import fit_intent, fit_tone


@pytest.fixture(scope="module")
def tone():
    return fit_tone()


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Wonderful news for you!", "joy"),
        ("I feel उदास today.", "sadness"),
        ("I am really angry.", "anger"),
        ("I was frightened by that.", "fear"),
        ("What happened next?", "curiosity"),
        ("Please take your time.", "calmness"),
        ("Sahi jawab! Bihar.", "joy"),
        ("सही जवाब! बिहार।", "joy"),
    ],
)
def test_response_tone(tone, text, expected):
    scores = describe(predict_tone(tone, text))["response_emotion"]
    assert max(scores, key=scores.get) == expected


def test_tone_controls(tone):
    for text in [
        "not angry",
        "not happy",
        "not correct",
        "Your answer is 10.",
        "2 + 3 = 5",
    ]:
        scores = describe(predict_tone(tone, text))["response_emotion"]
        assert max(scores, key=scores.get) == "calmness"
    levels = describe([0, 0.349, 0.35, 0.699, 0.7, 1])["response_emotion_levels"]
    assert list(levels.values()) == [
        "low",
        "low",
        "moderate",
        "moderate",
        "high",
        "high",
    ]


def test_classifier_rejects_unrelated_and_combined_prompts():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(13)
        head = fit_intent()
    for q in [
        "I need help",
        "pack my groceries and apologize",
        "packing price",
        "पैकिंग का खर्च",
        "sorry or focus",
        "plan a bank transfer",
    ]:
        assert predict_intent(head, tokens(q)) is None
    assert predict_intent(head, tokens("I want to apologize to my friend")) is not None
