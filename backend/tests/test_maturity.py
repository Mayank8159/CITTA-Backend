import torch

from backend.app.followups import routed_detail
from backend.app.lessons import lesson_turn
from backend.app.relevance import route, words
from training.breadth_data import breadth_examples
from training.maturity import additions
from training.programming import examples
from training.scale_data import additions as programming_additions


def test_unique_additions():
    prior = {
        tuple(words(q))
        for q, _ in [*breadth_examples(), *examples(), *programming_additions()]
    }
    rows = list(additions())
    unique = {tuple(words(q)) for q, _ in rows}
    assert len(unique) == len(rows) == 168
    assert not unique.intersection(prior)


def router():
    return dict(
        vocab={"looks": 0, "attention": 1, "like": 2},
        coef=torch.tensor([[8.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 0.0]]),
        idf=torch.ones(3),
        bias=torch.zeros(3),
        labels=["elaboration", "attention", "unknown"],
        anchors={
            "clarify": "clarify",
            "unknown": "outside",
            "elaboration": "clarify",
            "attention": "explain attention",
        },
        lessons={"attention": ["Attention definition", "Attention example"]},
        min_gap=0.65,
        detail_vocab=["looks"],
        extended_followups=True,
        contextual_routing=True,
    )


def test_only_subject_free_requests_inherit_context():
    r = router()
    assert routed_detail(r, "Show me how this looks")
    assert not routed_detail(r, "Show me how attention looks")
    assert not routed_detail(r, "Show me how a violin looks")
    assert route(r, "Show me how attention looks")[1]["intent"] == "attention"
    del r["detail_vocab"]
    assert not routed_detail(r, "Show me how this looks")


def test_lesson_context_is_immediate_and_session_bound():
    r = router()
    record = dict(
        kind="episodic", session_id="s", step=1, lesson_index=0, intent="attention"
    )
    message = "Show me how this looks"
    assert lesson_turn(r, message, [record], 1)[2].text == "Attention example"
    assert lesson_turn(r, message, [record], 2) is None
    assert lesson_turn(r, message, [dict(record, session_id=None)], 1) is None
    assert (
        lesson_turn(r, message, [dict(record, step=2, intent=None), record], 2) is None
    )
