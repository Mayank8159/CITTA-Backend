"""Fixed-window ONNX compatibility probe. Never execute generated source."""

import argparse
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from backend.app.v2_model import LARGE_V2, Decoder


class Window(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        scores, aux = self.model(x)
        return scores[:, -1], aux


class PortableRMS(torch.nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.weight = layer.weight
        self.eps = layer.eps

    def forward(self, x):
        return (
            x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps) * self.weight
        )


def probe(weights, destination):
    if destination.exists():
        raise FileExistsError(destination)
    torch.set_num_threads(2)
    raw = torch.load(weights, weights_only=True, map_location="cpu", mmap=True)
    model = Decoder(LARGE_V2).eval()
    model.load_state_dict(raw.get("model", raw))
    ids = torch.arange(32)[None]
    wrapper = Window(model).eval()
    with torch.no_grad():
        expected = wrapper(ids)
    for name, layer in list(model.named_modules()):
        if isinstance(layer, torch.nn.RMSNorm):
            model.set_submodule(name, PortableRMS(layer))
    torch.onnx.export(
        wrapper,
        (ids,),
        str(destination),
        dynamo=False,
        opset_version=18,
        input_names=["ids"],
        output_names=["logits", "aux"],
        do_constant_folding=False,
    )
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    start = time.perf_counter()
    session = ort.InferenceSession(
        str(destination), options, providers=["CPUExecutionProvider"]
    )
    load = time.perf_counter() - start
    for _ in range(2):
        start = time.perf_counter()
        actual = session.run(None, {"ids": ids.numpy()})
        elapsed = time.perf_counter() - start
        for a, b in zip(actual, expected, strict=True):
            np.testing.assert_allclose(a, b.numpy(), atol=0.0001, rtol=0.0001)
    print(dict(bytes=destination.stat().st_size, load_s=load, warm_s=elapsed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    probe(args.weights, args.output)
