import ast
import hashlib
import json
from pathlib import Path

import pytest
import torch

from backend.app.v2_model import LARGE_V2, Decoder
from backend.app.v2_quantize import int8
from scripts.prepare_datasets import mix
from training.v2_bundle import resolve_bundle
from training.v2_data import fit
from training.v2_original import tools


def test_manifests():
    cfg = json.loads(Path("configs/datasets.yaml").read_text())
    assert len(cfg) == 39
    for item in cfg.values():
        if item["training_split"]:
            assert (
                item["revision"]
                and item["declared_license"]
                and item["training_split"] == "train"
            )
        if item["status"] in ("evaluation_only", "hold"):
            assert item["training_split"] is None
    assert (
        sum(
            json.loads(Path("configs/data_mixture.yaml").read_text())[
                "weights"
            ].values()
        )
        == 100
    )
    assert cfg["openai/openai_humaneval"]["status"] == "evaluation_only"


def test_validation():
    assert len(list(tools())) == 300
    rows = ["a useful sentence", "some additional words"]
    tok = fit(rows)
    items, counts = mix(tok, {"a": rows}, {"a": 1}, 100)
    assert items == rows and counts["a"] <= 100


def test_colab():
    for name in (
        "train_colab",
        "benchmark_gpu",
        "evaluate_colab",
        "resume_training",
        "export_model",
    ):
        doc = json.loads(Path(f"notebooks/{name}.ipynb").read_text(encoding="utf8"))
        for cell in doc["cells"]:
            if cell["cell_type"] == "code":
                ast.parse("".join(cell["source"]))


def test_colab_preserves_old_and_interrupted_archives(tmp_path):
    payload = b"verified bundle"
    digest = hashlib.sha256(payload).hexdigest()
    old = tmp_path / "citta-v2-100m.zip"
    old.write_bytes(b"older version")
    with pytest.raises(ValueError, match="No matching"):
        resolve_bundle(tmp_path, digest)
    with pytest.raises(ValueError, match="Embedded"):
        resolve_bundle(tmp_path, digest, b"wrong")
    current = resolve_bundle(tmp_path, digest, payload)
    assert current.read_bytes() == payload
    assert resolve_bundle(tmp_path, digest) == current
    current.write_bytes(b"partial")
    recovered = resolve_bundle(tmp_path, digest, payload)
    assert recovered.read_bytes() == payload
    assert resolve_bundle(tmp_path, digest) == recovered
    assert resolve_bundle(tmp_path, digest, payload) == recovered
    assert current.read_bytes() == b"partial"
    assert old.read_bytes() == b"older version"


def test_colab_accepts_matching_original_archive(tmp_path):
    old = tmp_path / "citta-v2-100m.zip"
    old.write_bytes(b"same")
    digest = hashlib.sha256(b"same").hexdigest()
    assert resolve_bundle(tmp_path, digest, b"same") == old
    assert list(tmp_path.iterdir()) == [old]


def test_colab_skips_gpu_work_on_cpu(monkeypatch, capsys):
    import subprocess

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **kw: subprocess.CompletedProcess(a, 1, "")
    )
    for name in ("benchmark_gpu", "train_colab", "resume_training"):
        doc = json.loads(Path(f"notebooks/{name}.ipynb").read_text(encoding="utf8"))
        namespace = {"history": ["stale"]}
        for cell in doc["cells"]:
            if cell["cell_type"] == "code":
                exec("".join(cell["source"]), namespace)
        assert not namespace["gpu_ready"] and namespace["history"] == []
        assert "root" not in namespace
        assert "New Colab Server" in capsys.readouterr().out


@torch.inference_mode()
def test_quantization():
    torch.set_num_threads(2)
    model = Decoder(LARGE_V2).eval()
    inputs = torch.arange(4)[None]
    original = model(inputs)[0]
    quantized = int8(model)(inputs)[0]
    assert quantized.isfinite().all() and (original - quantized).abs().mean() < 0.15
