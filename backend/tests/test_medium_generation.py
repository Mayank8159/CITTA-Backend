"""Generation uses topic vectors and only the most recent valid follow-up."""

import torch

from backend.app.medium_generation import select


def fixture():
    return dict(
        domains=["science", "chat"],
        allowed=[[0], [1, 2]],
        required=[[[0]], [[1, 2]]],
        matcher=dict(
            vocab={"gravity": 0, "no": 1, "thanks": 2},
            labels=["0", "1"],
            coef=torch.tensor([[3.0, 0.0, 0.0], [0.0, 3.0, 3.0]]),
            bias=torch.zeros(2),
            idf=torch.ones(3),
            min_gap=0.65,
        ),
    )


def test_numeric_topic_and_rejection():
    router = fixture()
    assert select(router, "What is gravity?", [], 0, "v1") == 0
    assert select(router, "no thanks", [], 0, "v1") == 2
    for question in (
        "not gravity",
        "gravity on mars",
        "no gravity",
        "gravity and thanks",
        "What is a bee?",
    ):
        assert select(router, question, [], 0, "v1") is None


def test_topic_scope():
    router = fixture()
    prior = dict(kind="episodic", step=1, subject="gen/v1/0")
    assert select(router, "Go on", [prior], 1, "v1") == 1
    assert select(router, "Go on", [prior], 1, "v2") is None
    assert select(router, "Go on", [prior], 2, "v1") is None
    assert select(router, "Go on", [], 1, "v1") is None
    for previous in (None, "gen/v1/2", "gen/v1/-1", "gen/v1/999999", "medium/gravity"):
        assert (
            select(router, "Go on", [dict(prior, subject=previous), prior], 1, "v1")
            is None
        )
    assert select(router, "no thanks", [prior], 1, "v1") == 2
