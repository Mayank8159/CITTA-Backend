"""CITTA V2. All neural components live inside Decoder."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

LIMIT = 100_000_000
LABELS = (
    "joy",
    "sadness",
    "anger",
    "fear",
    "curiosity",
    "calmness",
    "surprise",
    "neutral",
)


@dataclass(frozen=True)
class Config:
    layers: int = 13
    width: int = 800
    heads: int = 10
    kv: int = 2
    ff: int = 2144
    vocab: int = 16384
    context: int = 512

    def __post_init__(self):
        if (
            min(vars(self).values()) < 1
            or not 512 <= self.context <= 2048
            or self.width % (2 * self.heads)
            or self.heads % self.kv
            or self.vocab > 65535
            or self.count() != LIMIT
        ):
            raise ValueError("Unsupported shape or neural budget exceeded")

    def count(self):
        d = self.width
        k = d * self.kv // self.heads
        return (
            self.vocab * d
            + self.layers * (2 * d * d + 2 * d * k + 3 * d * self.ff + 2 * d)
            + d
            + (len(LABELS) + 2 + 3) * d
        )


LARGE_V2 = Config()


def budget(*modules):
    unique = {id(p): p for module in modules for p in module.parameters()}
    count = sum(p.numel() for p in unique.values())
    if count != LIMIT:
        raise ValueError("Expected exactly 100,000,000 parameters")
    return count


def rotate(x, offset):
    n = x.size(-1)
    freq = 10000 ** (-torch.arange(0, n, 2, device=x.device).float() / n)
    phase = torch.outer(
        torch.arange(offset, offset + x.size(2), device=x.device).float(), freq
    )
    c, s = phase.cos().to(x.dtype), phase.sin().to(x.dtype)
    a, b = x[..., ::2], x[..., 1::2]
    return torch.stack((a * c - b * s, a * s + b * c), -1).flatten(-2)


class Layer(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        d = c.width
        self.attn_norm = nn.RMSNorm(d, eps=1e-5)
        self.ff_norm = nn.RMSNorm(d, eps=1e-5)
        self.qkv = nn.Linear(d, d + 2 * d * c.kv // c.heads, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.gate_up = nn.Linear(d, 2 * c.ff, bias=False)
        self.down = nn.Linear(c.ff, d, bias=False)

    def forward(self, x, mask, cache=None):
        b, t, d = x.shape
        h, g = self.c.heads, self.c.kv
        q, k, v = (
            self.qkv(self.attn_norm(x))
            .view(b, t, h + 2 * g, d // h)
            .transpose(1, 2)
            .split((h, g, g), 1)
        )
        old = None if cache is None else cache.get(self)
        start = 0 if old is None else old[0].size(2)
        q, k = rotate(q, start), rotate(k, start)
        if old is not None:
            k, v = torch.cat((old[0], k), 2), torch.cat((old[1], v), 2)
        if cache is not None:
            cache[self] = (k, v)
        a = F.scaled_dot_product_attention(
            q,
            k.repeat_interleave(h // g, 1),
            v.repeat_interleave(h // g, 1),
            attn_mask=mask,
            is_causal=mask is None and not start,
        )
        x = x + self.out(a.transpose(1, 2).reshape(b, t, d))
        gate, up = self.gate_up(self.ff_norm(x)).chunk(2, -1)
        return x + self.down(F.silu(gate) * up)


class Decoder(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.config = c
        self.embed = nn.Embedding(c.vocab, c.width)
        nn.init.normal_(self.embed.weight, std=0.02)
        self.layers = nn.ModuleList(Layer(c) for _ in range(c.layers))
        self.norm = nn.RMSNorm(c.width, eps=1e-5)
        self.affect = nn.Linear(c.width, len(LABELS), bias=False)
        self.intensity_sentiment = nn.Linear(c.width, 2, bias=False)
        self.evidence = nn.Linear(c.width, 3, bias=False)
        if budget(self) != c.count():
            raise ValueError("Unaccounted parameters")

    def forward(self, ids, *, valid=None, cache=None, recompute=False, pool=None):
        b, t = ids.shape
        start = cache[self.layers[0]][0].size(2) if cache else 0
        if not t or start + t > self.config.context or (start and t != 1):
            raise ValueError("Invalid context or continuation")
        if cache is not None and (self.training or valid is not None):
            raise ValueError("Use unpadded eval mode with cache")
        mask = None
        if valid is not None:
            mask = (
                valid[:, None, None, :]
                & torch.ones(t, t, dtype=torch.bool, device=ids.device).tril()
            )
        x = self.embed(ids)
        for layer in self.layers:
            if recompute and self.training:
                x = checkpoint(layer, x, mask, use_reentrant=False)
            else:
                x = layer(x, mask, cache)
        x = self.norm(x)
        if pool is None and valid is not None:
            pool = valid.long().sum(1).sub(1).clamp_min(0)
        summary = (
            x[:, -1] if pool is None else x[torch.arange(b, device=x.device), pool]
        )
        return F.linear(x, self.embed.weight), torch.cat(
            [
                self.affect(summary),
                self.intensity_sentiment(summary),
                self.evidence(summary),
            ],
            dim=-1,
        )

    @torch.inference_mode()
    def generate(self, ids, limit, eos=2, vocab=None):
        self.eval()
        cache = {}
        for _ in range(min(limit, self.config.context - ids.size(1))):
            logits, _ = self(ids, cache=cache)
            ids = logits[:, -1, :vocab].argmax(-1, keepdim=True)
            token = ids.item()
            if token == eos:
                break
            yield token
