"""Build a local candidate image without modifying runs/active or contacting AWS APIs."""

import argparse
import hashlib
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory


def check(folder):
    root = Path(__file__).resolve().parents[1]
    with TemporaryDirectory() as tmp:
        context = Path(tmp)
        for src in [
            root / "backend/requirements-inference.txt",
            root / "infrastructure/Dockerfile.lambda",
            *sorted((root / "backend/app").glob("*.py")),
        ]:
            dest = context / src.relative_to(root)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dest)
        active = context / "runs/active"
        active.mkdir(parents=True)
        for name in ("model.pt", "sha256", "manifest.json", "tokenizer.json"):
            shutil.copyfile(folder / name, active / name)
        version = hashlib.sha256((active / "model.pt").read_bytes()).hexdigest()
        if (active / "sha256").read_text().strip() != version:
            raise ValueError("Candidate digest mismatch")
        tag = "citta:local-" + version[:16]
        subprocess.run(
            [
                "docker",
                "build",
                "--platform",
                "linux/amd64",
                "--provenance=false",
                "-f",
                "infrastructure/Dockerfile.lambda",
                "-t",
                tag,
                ".",
            ],
            cwd=context,
            check=True,
        )
    subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "-i",
            "--read-only",
            "--tmpfs",
            "/tmp:rw,size=64m",
            "--memory",
            "1024m",
            "--network",
            "none",
            "-e",
            "CITTA_THREADS=1",
            "-e",
            "EXPECTED_VERSION=" + version[:16],
            "--entrypoint",
            "python",
            tag,
            "-",
        ],
        input=(root / "infrastructure/handler_probe.py").read_bytes(),
        check=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    check(p.parse_args().folder)
