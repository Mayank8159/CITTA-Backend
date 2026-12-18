import json
import statistics
import time
from pathlib import Path

import psutil
import torch

from backend.app.inference import cognitive, load, respond, root
from backend.app.model import presets
from training.cli import data


def measure(fn):
    times = []
    for _ in range(20):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return statistics.median(times) * 1000


@torch.inference_mode()
def run():
    start = time.perf_counter()
    m, t, meta = load()
    results = dict(
        load_ms=(time.perf_counter() - start) * 1000, version=meta["version"]
    )
    texts = [r["q"] for r in data() if r["split"] == "test"]
    times = iter(texts * 20)
    results["warm_ms"] = measure(
        lambda: respond(next(times), cognitive(), [], [], 0.65, 0)
    )
    results["rss_bytes"] = psutil.Process().memory_info().rss
    x = torch.tensor([[1] + t.encode("hello").ids + [4]])
    h = torch.zeros(1, 128)
    e = torch.tensor([presets["neutral"]])
    c = m.moment(x, torch.zeros_like(x), e, h)[0]
    other = m.moment(x, x, 1 - e, h + 0.1)[0]
    z = m(x, c)
    results["state_mean_abs_logit_change"] = float((m(x, other) - z).abs().mean())
    results["torch_ms"] = measure(lambda: m(x, c))
    if torch.backends.quantized.engine != "none":
        qm = torch.ao.quantization.quantize_dynamic(
            m, {torch.nn.Linear}, dtype=torch.qint8
        )
        results.update(
            int8_ms=measure(lambda: qm(x, c)),
            int8_max_error=float((qm(x, c) - z).abs().max()),
        )
    try:
        import onnxruntime as ort

        path = root / "decoder.onnx"
        torch.onnx.export(
            m, (x, c), str(path), dynamo=False, input_names=["x", "c"], opset_version=18
        )
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])

        def infer():
            return session.run(None, {"x": x.numpy(), "c": c.numpy()})[0]

        results.update(
            onnx_ms=measure(infer), onnx_max_error=float(abs(infer() - z.numpy()).max())
        )
    except Exception as exc:
        results["onnx_failure"] = str(exc)[:300]
    rows = []
    for file in sorted(Path("runs/nano").glob("*/*/*/joint.jsonl")):
        metrics = json.loads(file.read_text().splitlines()[-1])
        if metrics["step"] == 120:
            mode, cell, seed = file.parts[-4:-1]
            rows.append(dict(mode=mode, cell=cell, seed=seed, **metrics))
    (root / "experiments.json").write_text(json.dumps(rows))
    Path("docs/results/benchmarks.json").write_text(
        json.dumps(dict(results=results, runs=rows), indent=2)
    )
    print(results)


if __name__ == "__main__":
    run()
