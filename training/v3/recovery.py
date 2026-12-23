"""Non-destructive failure injection against disposable snapshots. No parameter updates."""

import tempfile
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from backend.app.v2_model import LARGE_V2

from .checkpoint import ORIGINAL, capacity, choose, publish, validate
from .data import prepare
from .train import check_loss, retry_batch


def probes(tokenizer_file=None):
    data = Path(__file__).resolve().parents[2] / "runs/v3-data/pretraining"
    tokenizer = (tokenizer_file or data / "tokenizer.json").read_text(encoding="utf8")
    compute = Mock(side_effect=[torch.cuda.OutOfMemoryError(), (1.0, 0.5)])
    optimizer = Mock()
    if retry_batch(optimizer, 4, compute) != (2, (1.0, 0.5)):
        raise RuntimeError("Incorrect microbatch OOM handling")
    optimizer.zero_grad.assert_called_once_with(set_to_none=True)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        base = dict(
            step=3055,
            best=3055,
            parent_v2=ORIGINAL,
            stage="pretraining",
            stage_start=50000000,
            processed=50000005,
            stage_tokens=5,
            spec=dict(config=asdict(LARGE_V2), data=dict(stage="pretraining")),
            version=3,
            model={"example": torch.arange(3)},
            optimizer={"step": 1},
            scheduler={"tokens": 5},
            scaler={},
            rng=torch.get_rng_state(),
            history=[dict(step=3055, processed=50000005)],
            parent=ORIGINAL,
            best_loss=2.0,
            initial_validation=dict(loss=3.0),
            ema=2.0,
            elapsed_s=1.0,
            python_rng=(),
            cuda_rng=torch.get_rng_state(),
            cursor=(5, 0),
            micro=1,
            tokenizer=tokenizer,
        )
        path = publish(root, base)
        path.with_suffix(".partial").write_bytes(b"interrupted")
        bad = publish(
            root, dict(base, step=3056, history=[dict(step=3056, processed=50000005)])
        )
        bad.write_bytes(b"incomplete")
        restored, state = choose(root, "pretraining")
        if (
            restored != path
            or not torch.equal(state["rng"], base["rng"])
            or state["cursor"] != (5, 0)
            or state["optimizer"] != base["optimizer"]
        ):
            raise RuntimeError("Recovery mismatch")
        cases = [
            ("incorrect version", lambda: validate(dict(base, version=4))),
            ("invalid tokenizer", lambda: validate(dict(base, tokenizer="{}"))),
            ("loss spike", lambda: check_loss(100, 2)),
            ("NaN", lambda: check_loss(float("nan"), 1)),
            ("missing shard", lambda: prepare("pretraining", root, tokenizer)),
            ("Drive full", lambda: capacity(root)),
        ]
        (root / "pretraining").mkdir()
        with patch(
            "training.v3.checkpoint.shutil.disk_usage",
            return_value=SimpleNamespace(free=0),
        ):
            for name, probe in cases:
                try:
                    probe()
                except Exception as error:
                    print(name, type(error).__name__)
                else:
                    raise RuntimeError(f"Expected failure for {name}")
        print("Simulated disconnect, partial and corrupt checkpoint recovery passed.")
