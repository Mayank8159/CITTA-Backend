"""Train the multilingual decoder on each two-turn topic in each language."""

import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from backend.app.indic import IndicDecoder
from training.cli import save
from training.indic_daily import course


def fit(out, extended=False, everyday=False):
    extended = extended or everyday
    replies = [text for *_, a, b in course(everyday) for text in (a, b)]
    if extended:
        from training.indic_practice import practice

        replies.extend(text for pair in practice().values() for text in pair)
    bundle = train_replies(replies)
    out.mkdir(parents=True, exist_ok=False)
    save(bundle, out / "indic.pt")


def train_replies(replies):
    torch.manual_seed(47)
    torch.set_num_threads(2)
    vocabulary = ["<pad>", "<bos>", "<eos>"] + sorted(
        {w for r in replies for w in r.split()}
    )
    table = {w: i for i, w in enumerate(vocabulary)}
    data = [[table[w] for w in r.split()] + [2] for r in replies]
    model = IndicDecoder(len(data), len(table))
    opt = torch.optim.AdamW(model.parameters(), lr=0.006)
    target = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(y) for y in data], batch_first=True
    )
    x = F.pad(target[:, :-1], (1, 0), value=1)
    for epoch in range(1, 101):
        for ids in torch.randperm(len(data)).split(24):
            pred = model(ids, x[ids])
            loss = F.cross_entropy(
                pred.flatten(0, 1), target[ids].flatten(), ignore_index=0
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1, error_if_nonfinite=True
            )
            opt.step()
        if epoch % 5 == 0:
            predicted = model.generate(torch.arange(len(data))).tolist()
            matches = sum(row[: len(t)] == t for row, t in zip(predicted, data))
            print(epoch, matches, len(data), flush=True)
            if matches == len(data) and epoch >= 25:
                break
    if matches != len(data):
        raise RuntimeError("Incomplete training")
    return dict(
        weights=model.state_dict(),
        vocabulary=vocabulary,
        epochs=epoch,
        parameters=sum(p.numel() for p in model.parameters()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--everyday", action="store_true")
    p.add_argument("--extended", action="store_true")
    fit(**vars(p.parse_args()))
