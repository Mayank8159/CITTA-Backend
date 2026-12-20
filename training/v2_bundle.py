"""Build a private Colab bundle with prepared inputs, no credentials or checkpoints."""

import base64
import hashlib
import inspect
import json
import textwrap
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def resolve_bundle(root, expected, payload=None):
    """Standalone Colab cell helper. Never replace or extract a mismatched archive."""
    import hashlib
    from uuid import uuid4

    def verified(path):
        if not path.is_file():
            return False
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest() == expected

    if payload is not None and hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError(
            "Embedded bundle failed verification. Reopen the local starter."
        )
    stem = "citta-v2-100m-" + expected
    archive = root / (stem + ".zip")
    legacy = root / "citta-v2-100m.zip"
    for candidate in [archive, *root.glob(stem + "-*.zip"), legacy]:
        if verified(candidate):
            return candidate
    if payload is None:
        if legacy.exists() or archive.exists():
            raise ValueError(
                "No matching Drive bundle. Run the current private starter first."
            )
        return archive
    # An interrupted write can leave an incomplete file even at the versioned path.
    if archive.exists():
        archive = root / (stem + "-" + uuid4().hex + ".zip")
    with archive.open("xb") as stream:
        stream.write(payload)
    if not verified(archive):
        raise IOError(
            "Drive did not return the complete bundle. Retry this setup cell."
        )
    return archive


def setup_cell(source, digest, package=None):
    """Embed the same version pin in standalone notebooks and the private starter."""
    indent = "    " if source.startswith("if gpu_ready:") else ""
    before, rest = source.split(indent + "root.mkdir(exist_ok=True)\n", 1)
    _, after = rest.split(indent + "elif not repo.exists():\n", 1)
    setup = inspect.getsource(resolve_bundle) + f"\nbundle_sha = {digest!r}\n"
    if package is not None:
        encoded = base64.b64encode(package).decode("ascii")
        setup += f"import base64\npayload = base64.b64decode('{encoded}')\n"
        setup += "archive = resolve_bundle(root, bundle_sha, payload)\n"
    else:
        setup += "archive = resolve_bundle(root, bundle_sha)\n"
    setup += """repo = Path('/content') / ('citta-source-' + bundle_sha)
if archive.exists():
    import tempfile
    print('Verified Drive bundle', archive.name)
    if not (repo / '.complete').exists():
        if repo.exists():
            repo = Path(tempfile.mkdtemp(prefix='citta-', dir='/content'))
        shutil.unpack_archive(archive, repo)
        (repo / '.complete').touch()
elif not repo.exists():
"""
    return (
        before
        + indent
        + "root.mkdir(exist_ok=True)\n"
        + textwrap.indent(setup, indent)
        + after
    )


def render_notebooks(package):
    digest = hashlib.sha256(package).hexdigest()
    for name in (
        "benchmark_gpu",
        "train_colab",
        "resume_training",
        "evaluate_colab",
        "export_model",
    ):
        path = Path("notebooks") / (name + ".ipynb")
        doc = json.loads(path.read_text(encoding="utf8"))
        cell = next(c for c in doc["cells"] if c["id"] == "citta-1")
        source = "".join(cell["source"])
        updated = setup_cell(source, digest)
        if updated != source:
            cell["source"] = updated.splitlines(keepends=True)
            path.write_text(json.dumps(doc, indent=1), encoding="utf8")
        if name == "benchmark_gpu":
            cell["source"] = setup_cell(source, digest, package).splitlines(
                keepends=True
            )
            notebook = doc
    notebook["cells"][0]["source"] = [
        "# CITTA Large V2 · Private GPU benchmark\n",
        "Run all cells on a free Colab GPU. Setup verifies the bundle and keeps previous versions in Drive. This private notebook runs three synthetic steps only.",
    ]
    starter = Path("runs/CITTA_Large_V2_start.ipynb")
    if starter.exists():
        original = starter.read_bytes()
        if any(c.get("outputs") for c in json.loads(original)["cells"]):
            backup = starter.with_suffix(
                "." + hashlib.sha256(original).hexdigest()[:12] + ".ipynb"
            )
            if not backup.exists():
                backup.write_bytes(original)
    starter.write_text(json.dumps(notebook, indent=1), encoding="utf8")


if __name__ == "__main__":
    Path("runs").mkdir(exist_ok=True)
    with ZipFile("runs/citta-v2-100m.zip", "w", compression=ZIP_DEFLATED) as z:
        for path in [
            Path("backend/app/v2_model.py"),
            Path("training/v2_train.py"),
            Path("training/v2_data.py"),
            Path("training/v2_extend.py"),
        ]:
            z.write(path)
        for name in (
            "tokenizer.json",
            "manifest.json",
            "train.npy",
            "validation.npy",
            "test.npy",
        ):
            z.write(Path("runs/large-v2-mix-v1") / name)
        z.write("configs/data_mixture.yaml")
        z.write("configs/datasets.yaml")
        z.write("docs/DATASET_MANIFEST.md")
    # VS Code sends cell source to the selected kernel, but does not sync local files.
    # Keep this data-bearing convenience notebook in the ignored runs directory.
    render_notebooks(Path("runs/citta-v2-100m.zip").read_bytes())
