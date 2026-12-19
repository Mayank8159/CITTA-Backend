"""A randomly initialized CITTA Large Transformer with continuous affect conditioning."""

import torch
from torch import nn

from .model import MindMomentEngine, presets

STYLES = ("neutral", "gentle", "upbeat", "detail")
ANCHORS = (
    presets["neutral"],
    presets["failure"],
    presets["success"],
    presets["neutral"],
)


class LargeEngine(MindMomentEngine):
    router = None
    legacy = None

    def __init__(self, topics):
        super().__init__(profile="large", mode="D", encoded_prompt=True)
        self.fast_greedy = True
        width = self.emb.embedding_dim
        self.plan = nn.Embedding(2 * topics, width)
        self.affect_projection = nn.Linear(6, width, bias=False)
        nn.init.normal_(self.plan.weight, std=0.38)
        nn.init.normal_(self.affect_projection.weight, std=0.4)
        nn.init.normal_(self.emb.weight, std=0.2)
        nn.init.normal_(self.pos.weight, std=0.24)
        with torch.no_grad():
            self.emb.weight[0].zero_()

    def step(self, ids, x, memory, previous, hidden, persistence):
        anchor = torch.tensor(ANCHORS, device=x.device)[ids % 4]
        preceding = anchor + 0.15 * persistence * (previous - anchor)
        c, h, e, u, i, policy, f = self.moment(x, memory, preceding, hidden, 0.8)
        # The opening plan is shared across moods. Only the detail has its own plan.
        code = self.plan(2 * (ids // 4) + (ids % 4 == 3).long())
        condition = code + self.affect_projection(e - 0.35) + 0.32 * c
        return condition, h, e, u, i, policy, f
