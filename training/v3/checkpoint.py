"""Write local snapshots before publishing immutable, checksum-verified Drive files."""

import hashlib
import json
import os
import pickle
import shutil
import tempfile
import uuid
from pathlib import Path

import torch
from tokenizers import Tokenizer

from backend.app.v2_model import LARGE_V2, Config
from training.v2_train import sha
from training.v3.data import TOKENIZER_SHA

ORIGINAL = "ceaef4c49d68d9eaf23c236ac058c32e1265aae5c35c532696a02c5a3ee81912"
STAGES = ("pretraining", "instruction", "conversation", "multilingual")
MILESTONES = (100_000_000, 250_000_000, 500_000_000, 1_000_000_000, 2_000_000_000)


def original(root):
    return root.parent / "CITTA-V2/large-v2-100m-mix-v1/v2-step-000000003054.pt"


def validate(state):
    if Config(**state["spec"]["config"]) != LARGE_V2:
        raise ValueError("Only the verified 512-context architecture is supported")
    if hashlib.sha256(state["tokenizer"].encode()).hexdigest() != TOKENIZER_SHA:
        raise ValueError("Original tokenizer checksum required")
    tok = Tokenizer.from_str(state["tokenizer"])
    if tok.get_vocab_size() != LARGE_V2.vocab or [
        tok.token_to_id(x) for x in ("<pad>", "<bos>", "<eos>", "<unk>")
    ] != list(range(4)):
        raise ValueError("Incompatible tokenizer IDs")
    if (
        state.get("version") != 3
        or state["stage"] not in STAGES
        or state["parent_v2"] != ORIGINAL
    ):
        raise ValueError("Bad V3 version or lineage")
    if (
        state["processed"] != state["stage_start"] + state["stage_tokens"]
        or state["stage_start"] < 50_000_000
    ):
        raise ValueError("Incorrect counters")
    for key in (
        "model",
        "optimizer",
        "scheduler",
        "scaler",
        "rng",
        "history",
        "cursor",
        "spec",
        "step",
        "micro",
        "best",
        "best_loss",
        "parent",
        "initial_validation",
        "ema",
        "elapsed_s",
        "python_rng",
        "cuda_rng",
    ):
        if key not in state:
            raise ValueError(f"Missing {key}")
    if (
        state["stage_tokens"] != state["scheduler"]["tokens"]
        or state["history"][-1]["step"] != state["step"]
        or state["history"][-1]["processed"] != state["processed"]
        or state["spec"]["data"]["stage"] != state["stage"]
        or state["micro"] < 1
        or len(state["cursor"]) != 2
        or min(state["cursor"]) < 0
    ):
        raise ValueError("Inconsistent recovery state")


def read(path, base=False):
    digest = path.with_suffix(".sha256").read_text().strip()
    if (base and digest != ORIGINAL) or sha(path) != digest:
        raise ValueError(f"Integrity failure for {path.name}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if base:
        if (state["step"], state["processed"]) != (3054, 50_000_000):
            raise ValueError("Unexpected V2 baseline")
    else:
        validate(state)
    return state


def choose(root, stage, manual=""):
    """No implicit parent fallback if this stage has invalid published checkpoints."""
    if stage not in STAGES:
        raise ValueError(stage)
    for current in reversed(STAGES[: STAGES.index(stage) + 1]):
        folder = root / "checkpoints" / current
        paths = sorted(folder.glob("step-*.pt"), reverse=True)
        if not paths:
            if (folder / "latest.json").exists() or any(folder.glob("step-*.json")):
                raise FileNotFoundError(
                    "Published checkpoints are missing. Restore from backup."
                )
            continue
        if manual:
            paths = [p for p in paths if p.name == manual]
            if not paths:
                raise FileNotFoundError(
                    "Select a filename from the latest available stage"
                )
        latest = folder / "latest.json"
        try:
            marker = json.loads(latest.read_text())
            if (
                marker["file"] != paths[0].name
                or marker["digest"]
                != paths[0].with_suffix(".sha256").read_text().strip()
            ):
                raise ValueError
        except (ValueError, OSError, KeyError, TypeError):
            print("Checking immutable snapshots directly")
        for path in paths:
            try:
                state = read(path)
                if state["stage"] != current:
                    raise ValueError("Wrong stage")
                return path, state
            except (
                OSError,
                ValueError,
                KeyError,
                RuntimeError,
                EOFError,
                pickle.UnpicklingError,
                TypeError,
                IndexError,
            ) as e:
                print("Rejected", path.name, str(e)[:180])
        raise RuntimeError(f"No verified {current} checkpoint. Restore from backup.")
    if manual:
        raise FileNotFoundError(manual)
    path = original(root)
    return path, read(path, base=True)


def publish_json(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name("." + uuid.uuid4().hex + ".partial")
    temp.write_text(json.dumps(record, allow_nan=False, indent=2), encoding="utf8")
    temp.replace(path)


def capacity(folder, size=1_250_000_000):
    if shutil.disk_usage(folder).free < size + 128 * 1024**2:
        raise OSError(
            f"Need {size + 128 * 1024**2:,} bytes free in {folder}. Preserve existing checkpoints."
        )


def publish(root, state):
    validate(state)
    folder = root / "checkpoints" / state["stage"]
    folder.mkdir(parents=True, exist_ok=True)
    stamp = uuid.uuid4().hex
    path = folder / f"step-{state['step']:012d}-{stamp}.pt"
    with tempfile.TemporaryDirectory() as scratch:
        capacity(scratch)
        file = Path(scratch) / "snapshot.pt"
        torch.save(state, file)
        validate(torch.load(file, weights_only=True, map_location="cpu", mmap=True))
        digest = sha(file)
        size = file.stat().st_size
        capacity(folder, size)
        temp = path.with_suffix(".partial")
        with file.open("rb") as src, temp.open("xb") as dst:
            shutil.copyfileobj(src, dst, 4 * 1024**2)
            dst.flush()
            os.fsync(dst.fileno())
        if sha(temp) != digest:
            raise OSError("Drive verification failed")
        path.with_suffix(".sha256").write_text(digest)
        temp.rename(path)
    if sha(path) != digest:
        raise OSError("Drive read-back failed")
    marker = dict(
        file=path.name, digest=digest, step=state["step"], processed=state["processed"]
    )
    publish_json(path.with_suffix(".json"), marker)
    publish_json(folder / "latest.json", marker)
    if state["best"] == state["step"]:
        publish_json(folder / "best.json", marker)
    if state["processed"] in MILESTONES:
        publish_json(folder / f"milestone-{state['processed']}.json", marker)
    return path


def rotation_candidates(folder):
    """Return only redundant, verified V3 files. Never remove snapshots automatically."""
    protected = set()
    for name in ("latest.json", "best.json"):
        if not (folder / name).exists():
            return []
    for name in [
        "latest.json",
        "best.json",
        *(p.name for p in folder.glob("milestone-*.json")),
    ]:
        meta = json.loads((folder / name).read_text())
        if (
            Path(meta["file"]).name != meta["file"]
            or sha(folder / meta["file"]) != meta["digest"]
        ):
            return []
        protected.add(meta["file"])
    good = []
    for path in sorted(folder.glob("step-*.pt"), reverse=True):
        if (
            path.with_suffix(".sha256").exists()
            and sha(path) == path.with_suffix(".sha256").read_text().strip()
        ):
            good.append(path)
    return [path for path in good[2:] if path.name not in protected]
