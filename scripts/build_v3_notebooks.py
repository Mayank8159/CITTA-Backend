"""Build clean Colab entry points and a private offline source and data package."""

import argparse
import ast
import base64
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
TASKS = [
    ("Master_Control", "pilot", "pretraining"),
    ("Environment_Setup", "verify", "pretraining"),
    ("Dataset_Preparation", "data", "pretraining"),
    ("Tokenizer_Audit", "tokenizer", "pretraining"),
    ("Continued_Pretraining", "train", "pretraining"),
    ("Instruction_Tuning", "train", "instruction"),
    ("Conversational_Tuning", "train", "conversation"),
    ("Multilingual_Tuning", "train", "multilingual"),
    ("Evaluation", "evaluate", "pretraining"),
    ("Inference_Testing", "preview", "pretraining"),
    ("Quantization_Export", "export", "pretraining"),
]
SETTINGS = """#@title Run controls
ACTION = "_action_" #@param ["verify","data","tokenizer","pilot","train","evaluate","preview","export","recovery"]
STAGE = "_stage_" #@param ["pretraining","instruction","conversation","multilingual"]
STAGE_TARGET = 16384 #@param {type:"integer"}
MANUAL_CHECKPOINT = "" #@param {type:"string"}
SAVE_EVERY_MINUTES = 12 #@param {type:"integer"}
EVALUATE_EVERY_TOKENS = 1000000 #@param {type:"integer"}
MAX_TRAINING_HOURS = 1.0 #@param {type:"number"}
ADAM_8BIT = False #@param {type:"boolean"}
EXPORT_AFTER_TRAINING = False #@param {type:"boolean"}
PROMPT = "Explain the phases of the moon in simple words." #@param {type:"string"}
"""
SETUP = """#@title Verify the GPU and mount your own Drive
from pathlib import Path
from datetime import datetime, timezone
import base64, hashlib, io, json, os, sys, subprocess, tempfile, zipfile
import torch
gpu = torch.cuda.is_available()
ready = False
print("Session UTC", datetime.now(timezone.utc).isoformat(), "PyTorch", torch.__version__)
if not gpu:
    print("Paused. Select a free GPU runtime in Google Colab. If unavailable, wait for quota to return.")
else:
    from google.colab import drive
    if not Path("/content/drive/MyDrive").is_dir():
        drive.mount("/content/drive")
    root = Path("/content/drive/MyDrive/CITTA_Large_V3")
    root.mkdir(exist_ok=True)
    print("Runtime", torch.cuda.get_device_name(0), "Confirm free quota in the Colab UI before training")
parts = {}
"""
LOAD = """#@title Install and verify dependencies and the private package
if gpu:
    if parts:
        payload = base64.b64decode("".join(parts[i] for i in range(len(parts))),validate=True)
        expected = "__PIN__"
    else:
        payload = (root/"citta-v3.zip").read_bytes()
        expected = (root/"citta-v3.sha256").read_text().strip()
    if hashlib.sha256(payload).hexdigest()!=expected:
        raise ValueError("Package changed. Use the matching private notebook or Drive archive.")
    repo = Path(tempfile.mkdtemp(prefix="citta-v3-",dir="/content"))
    with zipfile.ZipFile(io.BytesIO(payload)) as source:
        source.extractall(repo)
    del payload,parts
    subprocess.run([sys.executable,"-m","pip","install","-q","tokenizers==0.22.2","psutil==7.2.2"]+(["bitsandbytes==0.48.2"] if ADAM_8BIT else []),check=True)
    import tokenizers
    if tokenizers.__version__!="0.22.2":
        raise RuntimeError("Restart the Colab session and run all cells to load the installed tokenizer.")
    if globals().get("loaded_v3_bundle",expected)!=expected:
        raise RuntimeError("Start a fresh runtime for a changed project package")
    loaded_v3_bundle = expected
    os.chdir(repo)
    sys.path.insert(0,str(repo))
    torch.set_num_threads(2)
    from training.v3.checkpoint import choose, capacity, publish_json
    from training.v3.data import audit_tokenizer, prepare
    from training.v3.train import hardware,run
    print(hardware(root))
    ready = True
"""
EXECUTE = """#@title Verify parent, select stage and execute
def execute():
    if ACTION=="recovery":
        from training.v3.recovery import probes
        return probes()
    path,state = choose(root,STAGE,MANUAL_CHECKPOINT)
    print("Verified",path.name,"step",state["step"],"cumulative targets",state["processed"])
    if ACTION=="verify":
        return
    if ACTION=="tokenizer":
        result=audit_tokenizer(state["tokenizer"])
        publish_json(root/"tokenizer/audit.json",result)
        print(json.dumps(result,indent=2))
        return
    if ACTION in ("data","pilot","train"):
        folder=prepare(STAGE,repo/"runs/v3-data",state["tokenizer"])
        meta=json.loads((folder/"manifest.json").read_text(encoding="utf8"))
        print("Verified shards",STAGE,meta["targets"])
        if ACTION=="data":
            return
        if ACTION=="pilot" and not 1<=STAGE_TARGET<=65536:
            raise ValueError("Use a small pilot up to 65,536 stage targets")
        try:
            path=run(root,path,state,STAGE,folder,STAGE_TARGET,SAVE_EVERY_MINUTES,EVALUATE_EVERY_TOKENS,MAX_TRAINING_HOURS,ADAM_8BIT)
        except OSError as error:
            print("Paused for storage or I/O. Preserve existing checkpoints and rerun after resolving the error.")
            raise
        print("Latest verified file",path.name)
        if not EXPORT_AFTER_TRAINING:
            return
    del state
    from training.v3.inference import evaluate,preview,export
    if ACTION=="evaluate":
        print(evaluate(path,root/"evaluation"))
    elif ACTION=="preview":
        print(preview(path,PROMPT))
    elif ACTION=="export" or EXPORT_AFTER_TRAINING:
        if "v2-step-" in path.name:
            raise ValueError("Train V3 before exporting")
        capacity(root,650_000_000)
        print(export(path,root/"exports"))
    else:
        raise ValueError("Unknown action")
if ready:
    execute()
"""


def bundle():
    from training.v3.data import prepare
    from training.v3.train import REFERENCE, sha

    data = ROOT / "runs/v3-data"
    tok = (data / "pretraining/tokenizer.json").read_text(encoding="utf8")
    if (
        sha(REFERENCE)
        != "97356f2be4138677ffece664d2c97fb1f1b68d3f772fcd2994c18cf9f99e3463"
    ):
        raise ValueError("Retention split mismatch")
    for stage in ("pretraining", "instruction", "conversation", "multilingual"):
        folder = prepare(stage, data, tok)
        targets = json.loads((folder / "manifest.json").read_text(encoding="utf8"))[
            "targets"
        ]
        if targets["train"] < (
            4096 if stage in ("conversation", "multilingual") else 16384
        ):
            raise ValueError(f"{stage} default budget exceeds available targets")
    out = io.BytesIO()
    patterns = [
        "backend/app/v2_model.py",
        "backend/app/v2_quantize.py",
        "backend/app/v3_generation.py",
        "training/v2_train.py",
        "training/v3/*.py",
        "configs/v3/*.yaml",
        "configs/v3/heldout.txt",
        "evaluation/conversations/v3.jsonl",
        "runs/large-v2-mix-50m/validation.npy",
        *(
            f"runs/v3-data/{stage}/{name}"
            for stage in ("pretraining", "instruction", "conversation", "multilingual")
            for name in (
                "train.npy",
                "validation.npy",
                "test.npy",
                "manifest.json",
                "tokenizer.json",
            )
        ),
    ]
    with ZipFile(out, "w") as z:
        for pattern in patterns:
            for p in sorted(ROOT.glob(pattern)):
                if not p.is_file() or p.is_symlink():
                    raise ValueError(p)
                z.writestr(
                    ZipInfo(p.relative_to(ROOT).as_posix()),
                    p.read_bytes(),
                    compress_type=ZIP_DEFLATED,
                )
    return out.getvalue()


def notebook(i, payload=None):
    name, action, stage = TASKS[i]
    cells = []

    def add(code, md=False, hidden=False):
        cell = dict(
            cell_type="markdown" if md else "code",
            source=code.splitlines(True),
            id=f"v3-{len(cells)}",
            metadata={},
        )
        if not md:
            ast.parse(code)
            cell.update(outputs=[], execution_count=None)
        if hidden:
            cell["metadata"]["jupyter"] = {"source_hidden": True}
        cells.append(cell)

    msg = (
        "This private notebook embeds the training package. Keep it private."
        if payload
        else "Copy your own private citta-v3.zip and citta-v3.sha256 into MyDrive/CITTA_Large_V3 first."
    )
    add(
        f"""# CITTA Large V3 | {name.replace("_", " ")}
{msg}

Use a fresh free GPU in Google Colab with the original step 3054 and checksum in MyDrive/CITTA-V2/large-v2-100m-mix-v1. Check quota and keep at least 1.4 GB free for each new snapshot. Run All defaults to **{action}** for **{stage}**. Pilot and train update weights. The budget counts supervised targets within the stage, including earlier runs. Use a single writer. Set STAGE to the stage you want to evaluate, preview or export. Resume by running again. See docs/V3_COLAB_GUIDE.md for stage order and recovery.""",
        True,
    )
    controls = SETTINGS.replace("_stage_", stage).replace("_action_", action)
    if stage in ("conversation", "multilingual"):
        controls = controls.replace("16384", "4096")
    add(controls)
    add(SETUP)
    if payload:
        for ix, start in enumerate(range(0, len(payload), 600000)):
            add(
                f"if gpu: parts[{ix}]={base64.b64encode(payload[start : start + 600000]).decode()!r}",
                hidden=True,
            )
    add(LOAD.replace("__PIN__", hashlib.sha256(payload or b"").hexdigest()))
    add(EXECUTE)
    return dict(
        nbformat=4,
        nbformat_minor=5,
        metadata={
            "accelerator": "GPU",
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
        },
        cells=cells,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--private", action="store_true")
    private = parser.parse_args().private
    for i, (name, _, _) in enumerate(TASKS):
        path = ROOT / "notebooks" / f"CITTA_V3_{i:02}_{name}.ipynb"
        if path.exists() and any(
            c.get("execution_count") or c.get("outputs")
            for c in json.loads(path.read_text())["cells"]
        ):
            raise ValueError("Preserve executed notebooks first")
        path.write_text(json.dumps(notebook(i), indent=1), encoding="utf8")
    if private:
        payload = bundle()
        folder = ROOT / "runs"
        for name, content in [
            ("citta-v3.zip", payload),
            ("citta-v3.sha256", hashlib.sha256(payload).hexdigest().encode()),
            (
                "CITTA_V3_00_Master_Control.ipynb",
                json.dumps(notebook(0, payload), indent=1).encode(),
            ),
        ]:
            path = folder / name
            if path.exists() and path.read_bytes() != content:
                raise FileExistsError(f"Preserve existing {path} before rebuilding")
            path.write_bytes(content)
            print(path, len(content))
