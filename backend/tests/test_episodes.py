import torch

from backend.app.inference import dialogue_input
from backend.app.model import MindMomentEngine
from training.cli import tokenizer
from training.dialogues import dialogues
from training.episodes import episodes
from training.multiturn import loss, tensors


def test_episode_boundaries():
    groups = set()
    for split, n in [("train", 144), ("validation", 24), ("test", 24)]:
        rows = list(episodes(split))
        assert len(rows) == n
        for row in rows:
            assert row["group"] not in groups
            groups.add(row["group"])
            topics = [t["topic"] for t in row["turns"]]
            assert len(topics) == 6 and topics[::2] == topics[1::2]
            assert len(set(topics)) == 3


def test_causal_history_and_gradients():
    rows = list(episodes("train"))[:2]
    model = MindMomentEngine(encoded_prompt=True)
    tok = tokenizer(dialogues(), 1024)
    before = tensors(rows, model, tok)
    assert not before[2][:, 0].eq(0).all()
    assert not before[1][:, 0].any()
    assert before[1][:, 1].any()
    rows[0]["turns"][-1]["a"] = "Unseen answer"
    after = tensors(rows, model, tok)
    assert torch.equal(before[1], after[1])
    assert torch.equal(before[0], after[0])
    lm, aux = loss(model, before)
    (lm + aux).backward()
    assert model.cell.weight_hh.grad.abs().sum() > 0


def test_followup_resolution():
    records = [
        dict(kind="semantic", description="memory reference", tags=[]),
        dict(kind="episodic", description="attention", tags=[]),
        dict(kind="episodic", description="tell me more about memory", tags=[]),
    ]
    assert dialogue_input("Could you say more?", records, {}, True) == (
        "tell me more",
        "attention",
    )
    request = "tell me more about memory"
    assert dialogue_input(request, records, {}, True) == (request, request)
    assert dialogue_input("go on", [], {}, True) == ("go on", "")
    assert dialogue_input("go on", records, {}, False)[0] == "go on"
    for request in ("Please go on.", "Could you go on?", "Go on please"):
        assert dialogue_input(request, records, {}, True) == (
            "tell me more",
            "attention",
        )
    assert (
        dialogue_input("go on about memory", records, {}, True)[0]
        == "go on about memory"
    )
