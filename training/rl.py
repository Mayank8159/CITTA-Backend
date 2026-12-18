"""Offline toy environment. Never optimizes against user ratings."""

import json
import random
from collections import deque
from copy import deepcopy

import torch
from torch import nn

from backend.app.model import presets
from training.cli import examples


def run(method, seed=17, steps=500):
    rng = random.Random(seed)
    torch.manual_seed(seed)
    states = torch.tensor(list(presets.values()))
    table = torch.zeros(6, 4)
    net = nn.Sequential(nn.Linear(6, 32), nn.ReLU(), nn.Linear(32, 4))
    target = deepcopy(net)
    opt = torch.optim.Adam(net.parameters(), lr=0.01)
    replay = deque(maxlen=256)

    def reward(s, a):
        match = float(examples[s][2] == a)
        return (
            0.4 * match
            + 0.35 * float((a == 2) == (s == 0))
            + 0.15 * float((s != 4) or a == 0)
            + 0.1
        )

    def choose(s, epsilon):
        if method == "fixed" or rng.random() < epsilon:
            return rng.randrange(4)
        return int((net(states[s]) if method == "dqn" else table[s]).argmax())

    s = 0
    for i in range(steps):
        a = choose(s, max(0.08, 1 - i / steps))
        r = reward(s, a)
        nxt = rng.randrange(6)
        gamma = 0.0 if i % 10 == 9 or method == "bandit" else 0.8
        if method == "dqn":
            replay.append((s, a, r, nxt, gamma))
            if len(replay) >= 16:
                b, act, val, n, g = map(list, zip(*rng.sample(list(replay), 16)))
                expected = torch.tensor(val) + torch.tensor(g) * target(
                    states[n]
                ).detach().amax(1)
                loss = nn.functional.smooth_l1_loss(
                    net(states[b])[range(16), act], expected
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
            if i % 25 == 0:
                target.load_state_dict(net.state_dict())
        elif method != "fixed":
            table[s, a] += 0.2 * (r + gamma * table[nxt].max() - table[s, a])
        s = nxt
    rng = random.Random(seed + 100)
    scores = []
    counts = [0] * 4
    for _ in range(50):
        total = 0
        for _ in range(10):
            s = rng.randrange(6)
            a = choose(s, 0)
            counts[a] += 1
            total += reward(s, a)
        scores.append(total)
    return dict(
        mean=float(torch.tensor(scores).mean()),
        variance=float(torch.tensor(scores).var()),
        distribution=[v / 500 for v in counts],
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps({m: run(m) for m in ["fixed", "bandit", "q", "dqn"]}, indent=2))
