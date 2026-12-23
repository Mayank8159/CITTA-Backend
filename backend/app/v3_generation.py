"""Causal decoding with a request-local cache and random generator."""

import re
import time

import torch

DEFAULTS = dict(
    max_new_tokens=128, temperature=0.7, top_p=0.9, top_k=40, repetition_penalty=1.1
)
BOUNDARY = re.compile(
    r"<\|(?:assistant|end|system|user|tool|context)\|>|\n(?:User|Human|Assistant|System)\s*:",
    re.I,
)


def sample(scores, recent, generator, temperature, top_k, top_p, repetition_penalty):
    logits = scores.float().clone()
    logits[[0, 1, 3]] = -torch.inf
    if recent:
        ids = list(set(recent[-96:]))
        values = logits[ids]
        logits[ids] = torch.where(
            values < 0, values * repetition_penalty, values / repetition_penalty
        )
    if (
        not torch.isfinite(logits[2])
        or torch.isnan(logits).any()
        or torch.isposinf(logits).any()
    ):
        raise ValueError("Non-finite model scores")
    if temperature == 0:
        return logits.argmax().item()
    values, indices = logits.topk(min(top_k or len(logits), len(logits)))
    weights = (values / temperature).softmax(0)
    weights.masked_fill_(weights.cumsum(0) - weights >= top_p, 0)
    return indices[torch.multinomial(weights, 1, generator=generator)].item()


def looped(ids):
    for n in range(1, min(32, len(ids) // 3) + 1):
        if ids[-n:] == ids[-2 * n : -n] == ids[-3 * n : -2 * n]:
            return n
    return 0


@torch.inference_mode()
def generate(
    model,
    tok,
    prompt,
    *,
    seed=0,
    max_new_tokens=128,
    temperature=0.7,
    top_k=40,
    top_p=0.9,
    repetition_penalty=1.1,
):
    if not (
        0 <= temperature <= 2
        and 0 < top_p <= 1
        and 0 <= top_k <= 16384
        and 1 <= repetition_penalty <= 2
        and 1 <= max_new_tokens <= 512
    ):
        raise ValueError("Invalid sampling settings")
    budget = min(max_new_tokens, model.config.context - len(prompt))
    if budget < 1 or not prompt:
        raise ValueError("Prompt exceeds context")
    start = time.monotonic()
    device = next(model.parameters()).device
    rng = torch.Generator(device=device).manual_seed(seed)
    cache = {}
    ids = torch.tensor([prompt], device=device)
    output = []
    stop = "length"
    for _ in range(budget):
        scores, _ = model(ids, cache=cache)
        token = sample(
            scores[0, -1, : tok.get_vocab_size()],
            output,
            rng,
            temperature,
            top_k,
            top_p,
            repetition_penalty,
        )
        del scores
        if token == 2:
            stop = "eos"
            break
        output.append(token)
        n = looped(output)
        if n:
            del output[-2 * n :]
            stop = "repetition"
            break
        if BOUNDARY.search(tok.decode(output[-24:])):
            stop = "turn"
            break
        ids = torch.tensor([[token]], device=device)
    text = (
        BOUNDARY.split(tok.decode(output), 1)[0]
        .split("<|", 1)[0]
        .replace("\ufffd", "")
        .rstrip()
    )
    return dict(
        text=text,
        stop=stop,
        usage=dict(input_tokens=len(prompt), output_tokens=len(tok.encode(text).ids)),
        generation_ms=round(1000 * (time.monotonic() - start), 2),
    )
