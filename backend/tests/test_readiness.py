import pytest
import torch

from backend.app.model import MindMomentEngine, profiles
from backend.app.relevance import words
from training import blind_cases, natural_cases
from training.dialogues import dialogues
from training.diversity import sequences
from training.episodes import episodes, extra_training
from training.natural_data import natural_examples
from training.readiness import DIALOGUES, OUTSIDE


@pytest.mark.parametrize("profile", ["nano", "small"])
@torch.inference_mode()
def test_projection_and_decoding(profile):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(97)
        model = MindMomentEngine(profile=profile).eval()
        assert model.fast_greedy == (profile == "small")
        vocab, width, *_ = profiles[profile]
        condition = torch.randn(2, width)
        for length in (1, 7, model.limit):
            tokens = torch.randint(vocab, (2, length))
            expected = model(tokens, condition)[:, -1, : vocab - 13]
            torch.testing.assert_close(
                model.last_logits(tokens, condition, vocab - 13),
                expected,
                atol=2e-5,
                rtol=2e-5,
            )
        for temperature in (0, 0.85):

            def run(fast):
                model.fast_greedy = fast
                return model.generate(
                    [4],
                    condition[:1],
                    vocab - 13,
                    temperature=temperature,
                    seed=7,
                    length=12,
                )

            assert run(False) == run(True)


@pytest.mark.parametrize(
    "dialogues_to_test, outside",
    [
        (DIALOGUES, OUTSIDE),
        (natural_cases.DIALOGUES, natural_cases.OUTSIDE),
        (blind_cases.DIALOGUES, blind_cases.OUTSIDE),
    ],
)
def test_readiness_prompts_are_separate(dialogues_to_test, outside):
    seen = {q for q, _ in natural_examples()}
    seen.update(r["q"] for r in dialogues() if r["split"] == "train")
    for source in (episodes("train"), extra_training(), sequences("train")):
        seen.update(t["q"] for item in source for t in item["turns"])
    if dialogues_to_test is blind_cases.DIALOGUES:
        seen.update(OUTSIDE + natural_cases.OUTSIDE)
        seen.update(
            q
            for _, a, b, _, c in DIALOGUES + natural_cases.DIALOGUES
            for q in (a, b, c)
        )
    held = [q for _, a, b, _, c in dialogues_to_test for q in (a, b, c)] + outside

    def normalize(text):
        return tuple(words(text))

    assert len(set(map(normalize, held))) == 48
    assert not set(map(normalize, seen)).intersection(map(normalize, held))
