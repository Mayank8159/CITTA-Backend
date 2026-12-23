import ast
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from scripts.build_v3_notebooks import TASKS, notebook
from training.v3.train import block, check_loss, require_colab, schedule


def test_templates():
    paths = sorted(Path("notebooks").glob("CITTA_V3_*.ipynb"))
    assert len(paths) == len(TASKS)
    for i, p in enumerate(paths):
        document = json.loads(p.read_text())
        assert document == notebook(i)
        namespace = {}
        with patch("torch.cuda.is_available", return_value=False):
            for cell in document["cells"]:
                if cell["cell_type"] == "code":
                    assert cell["outputs"] == [] and cell["execution_count"] is None
                    exec(
                        compile(ast.parse("".join(cell["source"])), str(p), "exec"),
                        namespace,
                    )
        assert not namespace["ready"]


def test_budget_recovery():
    data = np.zeros((2400, 3), dtype=np.uint16)
    data[:, 0] = np.arange(len(data)) + 1
    data[1:, 1] = 1
    pos = (0, 0)
    values = []
    for limit in (100, 513, 1000, 900):
        _, y, n, pos = block(data, pos, 2, limit)
        assert n <= limit
        values.extend(y[y != -100].tolist())
    assert values == list(range(2, 2401))
    assert schedule(0, 1e-4, 50000000) < schedule(100000, 1e-4, 50000000)
    with pytest.raises(FloatingPointError):
        check_loss(float("inf"), 2)


def test_assistant_boundary():
    data = np.zeros((2, 513, 3), dtype=np.uint16)
    data[:, 1:6, 0] = [8, 9, 10, 11, 2]
    data[:, 3:6, 1] = 1
    x, y, n, pos = block(data, (0, 0), 2, 4)
    assert y[y != -100].tolist() == [10, 11, 2, 10] and n == 4 and pos == (1, 3)
    x, y, n, pos = block(data, pos, 2, 10)
    assert y[y != -100].tolist() == [11, 2] and pos == (2, 0)


def test_no_local_training():
    with (
        patch.object(torch.cuda, "is_available", return_value=False),
        pytest.raises((ImportError, RuntimeError)),
    ):
        require_colab()


def test_recovery_probes():
    tokenizer = Path("runs/large-v2-mix-50m/tokenizer.json")
    if not tokenizer.exists():
        pytest.skip("Prepare private pilot first")
    from training.v3.recovery import probes

    probes(tokenizer)


def test_packaged_cursor_replays_only_supervised_tokens():
    from training.v3.data import STAGES, prepare

    root = Path("runs/v3-data")
    if not root.exists():
        pytest.skip("Private data not prepared")
    tok = (root / "pretraining/tokenizer.json").read_text(encoding="utf8")
    for stage in STAGES:
        folder = prepare(stage, root, tok)
        for split in ("train", "validation", "test"):
            arr = np.load(folder / f"{split}.npy", mmap_mode="r")
            expected = arr[..., 0][arr[..., 1] == 1]
            pos = (0, 0)
            count = 0
            while count < len(expected):
                _, y, n, pos = block(arr, pos, 8, min(1137, len(expected) - count))
                assert np.array_equal(y[y != -100].numpy(), expected[count : count + n])
                count += n
