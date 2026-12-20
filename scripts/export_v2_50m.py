"""Pin the final pretraining step and publish only inference data."""

import json
from pathlib import Path

import torch

from backend.app.v2_model import LARGE_V2, Config, Decoder
from training.v2_train import sha

SOURCE = "ceaef4c49d68d9eaf23c236ac058c32e1265aae5c35c532696a02c5a3ee81912"
EXPORT = Path("runs/releases/large-v2-50m")


def export():
    checkpoint = Path("runs/checkpoint-backups/v2-step-000000003054.pt")
    if (
        sha(checkpoint) != SOURCE
        or checkpoint.with_suffix(".sha256").read_text().strip() != SOURCE
    ):
        raise ValueError("Checkpoint did not match the step 3054 Drive checksum")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    report = json.loads(Path("docs/results/large-v2-50m.json").read_text())
    spec = state["spec"]
    if (
        (state["step"], state["processed"]) != (3054, 50_000_000)
        or Config(**spec["config"]) != LARGE_V2
        or spec["data"]["stage"] != "pretrain"
        or spec["data"]["hashes"]["validation.npy"] != report["validation_sha256"]
        or state["history"][-1]
        != {k: v for k, v in report["metrics"].items() if k != "checkpoint_bytes"}
    ):
        raise ValueError("Unexpected model or training history")
    with torch.device("meta"):
        model = Decoder(LARGE_V2)
    model.load_state_dict(state["model"], assign=True)
    release = {k: state[k] for k in ("step", "processed", "model", "tokenizer")}
    release.update(
        spec=dict(config=spec["config"], data=dict(stage="pretrain")),
        history=state["history"][-1:],
        full_validation=report["full_validation"],
    )
    EXPORT.mkdir(parents=True, exist_ok=False)
    file = EXPORT / "v2.pt"
    torch.save(release, file)
    digest = sha(file)
    (EXPORT / "v2.sha256").write_text(digest)
    print("Exported", file, file.stat().st_size, digest)


if __name__ == "__main__":
    export()
