from unittest.mock import Mock

import pytest

from backend.app.adaptive import Adaptive, cue
from training.indic_v14 import examples


@pytest.mark.parametrize(
    "text,expected",
    [
        ("I'm very worried. Help me pack!", ("worried", "en", "help me pack")),
        ("I'm nervous right now. Help me pack", ("worried", "en", "help me pack")),
        ("Help me pack, I’m excited", ("happy", "en", "help me pack")),
        ("मैं बहुत खुश हूँ। आज का प्लान बनाओ", ("happy", "hi", "आज का प्लान बनाओ")),
        ("Main bahut udaas hu", ("sad", "mix", "")),
        ("I am not happy", None),
        ("I am angry?", None),
        ('"I am angry"', None),
        ("My friend was happy", None),
    ],
)
def test_explicit_cue(text, expected):
    assert cue(text) == expected


def test_plans_have_complete_language_coverage():
    pairs = list(examples())
    assert len(dict(pairs)) == len(pairs) == 48
    for (topic, style, _), reply in pairs:
        assert 0 < len(reply.split()) < 48
        assert all((topic, style, lang) in dict(pairs) for lang in ("en", "hi", "mix"))


def test_stale_style_never_reaches_decoder():
    model = Adaptive.__new__(Adaptive)
    model.extended = True
    indic = Mock()
    marker = dict(kind="episodic", step=2, subject="style/v1/gentle")
    for records, step, version in [
        ([marker], 3, "v1"),
        ([marker], 2, "v2"),
        ([dict(kind="episodic", step=2), marker], 2, "v1"),
        ([dict(marker, kind="semantic")], 2, "v1"),
        ([], 2, "v1"),
    ]:
        assert model.respond("help me pack", records, step, version, indic) is None
    indic.route.assert_not_called()
