import torch
import torch.nn.functional as F
from torch import nn

profiles = dict(
    nano=(1024, 64, 2, 2, 64),
    small=(4096, 128, 4, 4, 128),
    medium=(8192, 256, 6, 4, 256),
    large=(16384, 512, 8, 8, 512),
)
keys = ["joy", "sadness", "anger", "fear", "curiosity", "calmness"]
actions = ["support", "clarify", "inform", "reflect"]
presets = dict(
    neutral=[0.25, 0.10, 0.07, 0.12, 0.52, 0.72],
    praise=[0.89, 0.04, 0.03, 0.06, 0.68, 0.73],
    criticism=[0.13, 0.53, 0.74, 0.41, 0.42, 0.22],
    success=[0.94, 0.02, 0.04, 0.06, 0.79, 0.61],
    failure=[0.10, 0.81, 0.38, 0.56, 0.35, 0.28],
    uncertainty=[0.23, 0.21, 0.12, 0.70, 0.91, 0.31],
)


class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h = h
        self.norm = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.ff = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, d * 4),
            nn.GELU(),
            nn.Linear(d * 4, d),
            nn.Dropout(0.1),
        )

    def forward(self, x, cache=None):
        b, t, d = x.shape
        q, k, v = (
            self.qkv(self.norm(x))
            .view(b, t, 3, self.h, d // self.h)
            .permute(2, 0, 3, 1, 4)
        )
        # Only a single new token may attend to an existing prefix. All
        # positions in that prefix and the current position are visible.
        incremental = cache is not None and self in cache
        if incremental:
            if t != 1:
                raise ValueError("Expected one continuation token")
            old_k, old_v = cache[self]
            k = torch.cat((old_k, k), dim=2)
            v = torch.cat((old_v, v), dim=2)
        if cache is not None:
            cache[self] = k, v
        a = F.scaled_dot_product_attention(q, k, v, is_causal=not incremental)
        x = x + self.out(a.transpose(1, 2).reshape(b, t, d))
        return x + self.ff(x)


class MindMomentEngine(nn.Module):
    def __init__(
        self, profile="nano", p=64, h=128, cell="GRU", mode="D", encoded_prompt=False
    ):
        super().__init__()
        v, d, n, a, self.limit = profiles[profile]
        self.fast_greedy = profile == "small"
        self.mode = mode
        self.encoded_prompt = encoded_prompt
        self.emb = nn.Embedding(v, d, padding_idx=0)
        self.pos = nn.Embedding(self.limit, d)
        self.encoder = nn.Sequential(nn.Linear(d, p), nn.Tanh())
        self.tone = nn.Linear(p + h, 1)
        self.intent = nn.Linear(p, 6)
        self.emotion = nn.Linear(p, 6)
        self.proposal = nn.Sequential(
            nn.Linear(2 * p + 1 + h, p), nn.Tanh(), nn.Linear(p, 6), nn.Sigmoid()
        )
        self.cell = getattr(nn, cell + "Cell")(2 * p + 8, h)
        self.policy = nn.Linear(h, 4)
        self.condition = nn.Linear(2 * p + h + 11, d, bias=False)
        self.decoder = nn.Sequential(
            *[Block(d, a) for _ in range(n)], nn.LayerNorm(d), nn.Linear(d, v)
        )

    def encode(self, x):
        mask = x.ne(0).unsqueeze(-1)
        return self.encoder((self.emb(x) * mask).sum(1) / mask.sum(1).clamp_min(1))

    def moment(self, x, memory, old, hidden, alpha=0.65, feedback=0.0):
        p = self.encode(x)
        m = self.encode(memory) * memory.any(1, keepdim=True)
        prior = hidden[0] if isinstance(hidden, tuple) else hidden
        f = self.tone(torch.cat([p, prior], 1)).tanh()
        e = alpha * old + (1 - alpha) * self.proposal(torch.cat([p, f, m, prior], 1))
        hidden = self.cell(
            torch.cat([p, f, e, m, torch.ones_like(f) * feedback], 1), hidden
        )
        h = hidden[0] if isinstance(hidden, tuple) else hidden
        logits = self.policy(h)
        action = logits.softmax(-1)
        choice = F.one_hot(action.argmax(-1), 4).float() + action - action.detach()
        features = torch.cat([p, f, m, h, choice], 1)
        if self.mode in "AB":
            features = torch.zeros_like(features)
        if self.mode == "C":
            features = torch.cat([features[:, :-4], torch.zeros_like(choice)], 1)
        return (
            self.condition(torch.cat([features, e if self.mode != "A" else e * 0], 1)),
            hidden,
            e,
            self.emotion(p),
            self.intent(p),
            logits,
            f,
        )

    def forward(self, x, condition):
        return self.decoder(
            self.emb(x)
            + self.pos(torch.arange(x.size(1), device=x.device))
            + condition[:, None]
        )

    def last_logits(self, x, condition, vocab, cache=None, offset=0):
        """Attend to the full prefix but project only its final position."""
        h = (
            self.emb(x)
            + self.pos(torch.arange(offset, offset + x.size(1), device=x.device))
            + condition[:, None]
        )
        for layer in self.decoder:
            if isinstance(layer, nn.Linear):
                return F.linear(h[:, -1], layer.weight[:vocab], layer.bias[:vocab])
            h = layer(h, cache) if isinstance(layer, Block) else layer(h)
        raise RuntimeError("Missing vocabulary projection")

    @torch.no_grad()
    def generate(
        self,
        prompt,
        c,
        vocab,
        seed=0,
        temperature=0.0,
        k=12,
        top_p=0.92,
        length=32,
        penalty=0.25,
        reuse_prefix=False,
    ):
        rng = torch.Generator(device=c.device).manual_seed(seed)
        result = []
        fast = self.fast_greedy and not self.training and not temperature
        # Per-call storage. Rebuild the full window when absolute positions shift.
        cache = {} if fast and reuse_prefix else None
        for _ in range(length):
            size = len(prompt) + len(result)
            if size > self.limit:
                cache = None
            offset = size - 1 if cache else 0
            ids = [result[-1]] if cache else (prompt + result)[-self.limit :]
            x = torch.tensor([ids], device=c.device)
            z = (
                self.last_logits(x, c, vocab, cache, offset)[0]
                if fast
                else self(x, c)[0, -1, :vocab].clone()
            )
            z[:2] = -torch.inf
            z[3:5] = -torch.inf
            if not result:
                z[2] = -torch.inf
            z[result] -= penalty
            values, ids = z.topk(min(k, len(z)))
            if fast:
                token = int(ids[0])
            else:
                probs = (values / max(0.001, temperature)).softmax(0)
                probs[probs.cumsum(0) - probs >= top_p] = 0
                token = int(
                    ids[torch.multinomial(probs, 1, generator=rng).item()]
                    if temperature
                    else ids[0]
                )
            if token == 2:
                break
            result.append(token)
        return result
