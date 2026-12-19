"""Group pending greedy decodes without sharing session state between rows."""

from collections import deque
from concurrent.futures import Future
from threading import Condition

import torch


@torch.inference_mode()
def greedy(model, conditions, vocab, length=32):
    """Encoded Small always starts from token 4. Each row has its own stop and penalty."""
    if len(conditions) == 1:
        return [
            model.generate([4], conditions[0], vocab, reuse_prefix=True, length=length)
        ]
    if length > model.limit or model.training or not model.encoded_prompt:
        raise ValueError("Batch needs an encoded, in-window inference request")
    c = torch.cat(conditions)
    count = len(conditions)
    x = torch.full((count, 1), 4, dtype=torch.long, device=c.device)
    penalty = c.new_zeros((count, vocab))
    outputs = [[] for _ in conditions]
    done = [False] * count
    cache = {}
    for offset in range(length):
        logits = model.last_logits(x, c, vocab, cache, offset)
        logits[:, :2] = -torch.inf
        logits[:, 3:5] = -torch.inf
        if not offset:
            logits[:, 2] = -torch.inf
        logits.sub_(penalty)
        x = logits.topk(min(12, vocab), dim=-1).indices[:, :1]
        penalty.scatter_(1, x, 0.25)
        for i, token in enumerate(x.flatten().tolist()):
            if token == 2:
                done[i] = True
            elif not done[i]:
                outputs[i].append(token)
        if all(done):
            break
    return outputs


class PendingDecodes:
    """The oldest waiting request runs the next group. No background threads."""

    def __init__(self, model, vocab):
        self.model = model
        self.vocab = vocab
        self.queue = deque()
        self.ready = Condition()
        self.running = False

    def submit(self, condition):
        result = Future()
        with self.ready:
            self.queue.append((result, condition))
            self.ready.wait_for(
                lambda: (
                    result.done() or (not self.running and self.queue[0][0] is result)
                )
            )
            if result.done():
                return result.result()
            self.running = True
            group = [self.queue.popleft() for _ in range(min(4, len(self.queue)))]
        try:
            outputs = greedy(self.model, [row for _, row in group], self.vocab)
            for (pending, _), output in zip(group, outputs, strict=True):
                pending.set_result(output)
        except BaseException as error:
            for pending, _ in group:
                if not pending.done():
                    pending.set_exception(error)
            raise
        finally:
            with self.ready:
                self.running = False
                self.ready.notify_all()
        return result.result()
