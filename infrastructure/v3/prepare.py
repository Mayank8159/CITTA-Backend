"""Offline V3 candidate packager, contract probe and rollback planner. Never writes to AWS."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PLAN = json.loads((HERE / "plan.json").read_text())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def build(release, pin):
    file = release / "model.pt"
    marker = release / "model.sha256"
    if (
        not re.fullmatch("[0-9a-f]{64}", pin)
        or file.is_symlink()
        or marker.is_symlink()
        or marker.read_text().strip() != pin
        or digest(file) != pin
    ):
        raise ValueError("Trusted export digest required")
    import torch

    state = torch.load(file, map_location="meta", mmap=True, weights_only=True)
    if (
        set(state)
        != {
            "version",
            "step",
            "processed",
            "stage",
            "model",
            "tokenizer",
            "config",
            "generation",
            "template",
            "metrics",
            "validation",
        }
        or state.get("version") != 3
        or state["processed"] <= 50000000
    ):
        raise ValueError("Expected inference-only V3 export")
    tag = "citta-v3:preview-" + pin[:16]
    with tempfile.TemporaryDirectory() as temp:
        context = Path(temp)
        files = [
            "backend/app/" + name + ".py"
            for name in (
                "v3_api",
                "v3_memory",
                "v3_inference",
                "v3_generation",
                "v3_retrieval",
                "v3_hybrid",
                "library",
                "calculator",
                "v2_hybrid",
                "v2_model",
            )
        ] + ["training/v3/data.py"]
        for rel in files:
            dest = context / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / rel, dest)
        for source in [
            HERE / "Dockerfile",
            HERE / "candidate.py",
            ROOT / "backend/requirements-inference.txt",
        ]:
            shutil.copyfile(source, context / source.name)
        (context / "release").mkdir()
        for source in (file, marker):
            shutil.copyfile(source, context / "release" / source.name)
        subprocess.run(
            [
                "docker",
                "build",
                "--platform",
                "linux/amd64",
                "--provenance=false",
                "--build-arg",
                "MODEL_DIGEST=" + pin,
                "-t",
                tag,
                ".",
            ],
            cwd=context,
            check=True,
        )
        size = int(
            subprocess.check_output(
                ["docker", "image", "inspect", tag, "--format", "{{.Size}}"], text=True
            )
        )
        if size >= 10 * 1024**3:
            raise ValueError("Oversized candidate")
        print(tag, size, "bytes, local only")


def verify(pin):
    import httpx

    if not re.fullmatch("[0-9a-f]{64}", pin):
        raise ValueError("Expected release SHA")
    with httpx.Client(
        base_url="http://127.0.0.1:9000", trust_env=False, timeout=35
    ) as client:

        def invoke(path, status, auth=True):
            headers = {}
            if auth:
                headers = {
                    "authorization": "Bearer " + os.environ["CITTA_V3_TOKEN"],
                    "x-citta-client": "a" * 64,
                }
            event = {
                "version": "2.0",
                "rawPath": path,
                "rawQueryString": "",
                "headers": headers,
                "requestContext": {
                    "http": {"method": "GET", "path": path, "sourceIp": "127.0.0.1"}
                },
            }
            start = time.monotonic()
            response = client.post(
                "/2015-03-31/functions/function/invocations", json=event
            )
            response.raise_for_status()
            result = response.json()
            print(path, result.get("statusCode"), round(time.monotonic() - start, 3))
            if result.get("statusCode") != status:
                raise RuntimeError("Unexpected Lambda response")
            return json.loads(result["body"])

        invoke("/health", 200, False)
        invoke("/v3/model", 401, False)
        for _ in range(2):
            info = invoke("/v3/model", 200)
            if info.get("model_version") != pin[:16] or info["processed"] <= 50000000:
                raise ValueError("Wrong candidate")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan", "build", "verify", "rollback"])
    parser.add_argument("--release", type=Path)
    parser.add_argument("--sha256", default="")
    args = parser.parse_args()
    if PLAN["region"] != "ap-southeast-2" or PLAN["production"] is not False:
        raise ValueError("Only offline staging permitted")
    if args.action == "build":
        if not args.release:
            parser.error("--release required")
        build(args.release, args.sha256)
    elif args.action == "verify":
        verify(args.sha256)
    elif args.action == "rollback":
        print(
            "Disable the V3 selector and proxy. Restore prior frontend configuration. Keep V2 unchanged."
        )
        print(
            "Only after authorization, revert the V3 alias to its recorded previous version. Reverify isolation, health and version."
        )
    else:
        print(json.dumps(PLAN, indent=2))


if __name__ == "__main__":
    main()
