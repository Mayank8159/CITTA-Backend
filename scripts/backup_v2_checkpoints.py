"""Verify downloaded checkpoints against the private Drive checksum markers."""

import hashlib
import shutil
import sys
from pathlib import Path

ROOT = Path("runs/checkpoint-backups")
SIZES = {7: 1201164341, 62: 1201194229, 612: 1201638709, 3054: 1202325237}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def backup(step, suffix):
    name = f"v2-step-{step:012d}.{suffix}"
    dest = ROOT / name
    size = SIZES[step] if suffix == "pt" else 64
    ROOT.mkdir(parents=True, exist_ok=True)
    if not dest.exists() and suffix == "pt":
        local = Path.home() / "Downloads" / name
        if not local.exists():
            print("Waiting for", local)
            return False
        marker = dest.with_suffix(".sha256")
        if local.stat().st_size != size or digest(local) != marker.read_text():
            raise ValueError(f"Incomplete or invalid download: {name}")
        with local.open("rb") as src, dest.open("xb") as out:
            shutil.copyfileobj(src, out, 4 * 1024**2)
    if suffix == "sha256":
        int(dest.read_text(), 16)
    if dest.stat().st_size != size:
        raise ValueError("Wrong size")
    if suffix == "pt" and digest(dest) != dest.with_suffix(".sha256").read_text():
        raise ValueError("Read-back failed")
    print("Verified", name, size, flush=True)
    return True


if __name__ == "__main__":
    complete = True
    for arg in sys.argv[1:] or ["7.pt", "62.pt"]:
        number, kind = arg.split(".")
        if kind not in {"pt", "sha256"}:
            raise ValueError("Unexpected extension")
        complete &= backup(int(number), kind)
    if not complete:
        sys.exit(2)
