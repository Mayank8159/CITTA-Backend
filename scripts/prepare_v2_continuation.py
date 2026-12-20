"""Build a private Colab continuation from the verified local mix."""

import ast
import base64
import hashlib
import io
import json
from pathlib import Path
from textwrap import indent
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"


def notebook(name):
    return json.loads((ROOT / "notebooks" / f"{name}.ipynb").read_text(encoding="utf8"))


def checked_mix(ten_million=False, fifty=False):
    version, base = ("10m", "1m") if ten_million else ("1m", "v1")
    if fifty:
        version, base = "50m", "10m"
    payload = (RUNS / f"large-v2-mix-{version}.zip").read_bytes()
    parent = json.loads(
        (RUNS / f"large-v2-mix-{base}/manifest.json").read_text(encoding="utf8")
    )
    with ZipFile(io.BytesIO(payload)) as z:
        files = {"train.npy", "validation.npy", "test.npy", "tokenizer.json"}
        if len(z.namelist()) != 5 or set(z.namelist()) != files | {"manifest.json"}:
            raise ValueError("Unexpected archive entries")
        meta = json.loads(z.read("manifest.json"))
        minimum = 50_000_000 if fifty else (10_000_000 if ten_million else 1_000_000)
        if meta["parent_hashes"] != parent["hashes"] or meta["unique"] < minimum:
            raise ValueError("Wrong corpus lineage or size")
        for name in files:
            digest = hashlib.sha256(z.read(name)).hexdigest()
            if digest != meta["hashes"][name]:
                raise ValueError(name)
            if name != "train.npy" and digest != parent["hashes"][name]:
                raise ValueError(f"Changed {name}")
        train = np.load(io.BytesIO(z.read("train.npy")), allow_pickle=False)
        prefix = io.BytesIO()
        np.save(prefix, train[: parent["unique"] + 1])
        if (
            hashlib.sha256(prefix.getbuffer()).hexdigest()
            != parent["hashes"]["train.npy"]
        ):
            raise ValueError("Changed training prefix")
    return payload


PREPARE = """ready = False
history = []
if gpu_ready:
    import base64, hashlib, io, tempfile, zipfile
    payload = base64.b64decode('__PAYLOAD__', validate=True)
    if hashlib.sha256(payload).hexdigest() != '__SHA__':
        raise ValueError('Embedded data failed verification')
    data = Path(tempfile.mkdtemp(prefix='citta-1m-', dir='/content'))
    with zipfile.ZipFile(io.BytesIO(payload)) as mix:
        mix.extractall(data)
    del payload
    expanded = json.loads((data/'manifest.json').read_text())
    settings.update(every=100, minutes=12, keep=None)
    ready = True
    print('Verified expanded corpus', expanded['unique'], 'targets')
"""

CONTINUE = """history = []
if gpu_ready and ready and torch.cuda.is_available():
    target = __TARGET__
    gpu, measurement = json.loads((root/(name+'-benchmark.json')).read_text())
    if measurement['parameters'] != 100_000_000 or gpu['device'] != hardware()['device']:
        raise RuntimeError('Select the benchmarked free Colab GPU')
    state = restore(folder)
    start, step = state['processed'], state['step']
    prior = state['spec']['data']
    if not any(h['step']==__STEP__ and h['processed']==__START__ for h in state['history']):
        raise ValueError('Missing the previous milestone')
    if start == __START__ and step == __STEP__:
        if prior['hashes'] != expanded['parent_hashes']:
            raise ValueError('Unexpected parent dataset')
    elif not (__START__ < start <= target and step > __STEP__ and prior == expanded):
        raise ValueError('Unexpected continuation checkpoint')
    previous_history = state['history']
    del state
    print('Verified resume point', step, start)
    if start < target:
        if shutil.disk_usage(root).free < measurement.get('checkpoint_bytes', 1_210_000_000) + 300_000_000:
            raise RuntimeError('Insufficient Drive storage for another checkpoint')
        if not (folder/f'v2-step-{step:012d}.pt').is_file():
            raise FileNotFoundError('Resume checkpoint unavailable')
        print('Remaining targets', target-start)
        completed = run(folder, data, cfg, target=target, **settings)
    else:
        completed = previous_history
    if completed[-1]['processed'] != target or completed[:len(previous_history)] != previous_history:
        raise RuntimeError('Unexpected training history')
    history = completed
"""


def build(ten_million=False, fifty=False):
    payload = checked_mix(ten_million, fifty)
    start, end = ("1M", "10M") if ten_million else ("100K", "1M")
    if fifty:
        start, end = "10M", "50M"
    baseline = json.loads(
        (ROOT / f"docs/results/large-v2-{start.lower()}.json").read_text()
    )["full_validation"]
    target = 50_000_000 if fifty else (10_000_000 if ten_million else 1_000_000)
    nb = notebook("resume_training")
    cells = {c["id"]: c for c in nb["cells"]}
    cells["citta-0"]["source"] = [
        f"# CITTA Large V2 | {start} to {end}\n",
        "Use Run All on the existing free T4. Keep this notebook private. "
        f"It resumes the verified run and validates the saved {end} checkpoint. "
        "Running again after completion only repeats validation.",
    ]
    prepare = PREPARE
    if fifty:
        prepare = prepare.replace(
            "base64.b64decode('__PAYLOAD__', validate=True)",
            "((root/'large-v2-mix-50m.zip').read_bytes() if (root/'large-v2-mix-50m.zip').is_file() "
            "else b''.join((root/f'large-v2-mix-50m.zip.{i:02}').read_bytes() for i in range(5)))",
        )
    elif ten_million:
        # Keep each kernel message below 1 MiB, including transport overhead.
        chunks = []
        for i, offset in enumerate(range(0, len(payload), 600_000)):
            block = base64.b64encode(payload[offset : offset + 600_000]).decode()
            init = "parts = {}\n" if not i else ""
            chunks.append(
                dict(
                    cell_type="code",
                    id=f"mix-{i}",
                    source=[init + f"if gpu_ready: parts[{i}] = '{block}'"],
                )
            )
        nb["cells"][3:3] = chunks
        prepare = prepare.replace(
            "'__PAYLOAD__'", "''.join(parts[i] for i in range(len(parts)))"
        )
    if ten_million or fifty:
        trainer = (ROOT / "training/v2_train.py").read_text(encoding="utf8")
        ast.parse(trainer)
        prepare = prepare.replace(
            "    ready = True",
            "    import runpy\n"
            f"    (data/'trainer.py').write_text({trainer!r}, encoding='utf8')\n"
            "    run = runpy.run_path(str(data/'trainer.py'))['run']\n"
            "    settings.update(horizon=10_000_000, continue_10m=True, every=612, minutes=60)\n"
            "    ready = True",
        )
    continuation = CONTINUE
    if fifty:
        prepare = prepare.replace(
            "horizon=10_000_000, continue_10m=True, every=612, minutes=60",
            "horizon=50_000_000, continue_50m=True, every=1833, minutes=120",
        )
        continuation = continuation.replace(
            "measurement.get('checkpoint_bytes', 1_210_000_000) + 300_000_000",
            "(2 if step < 1833 else 1) * 1_220_000_000 + 200_000_000",
        )
    cells["citta-2"]["source"] = (
        prepare.replace(
            "__PAYLOAD__", "" if fifty else base64.b64encode(payload).decode()
        )
        .replace("__SHA__", hashlib.sha256(payload).hexdigest())
        .splitlines(True)
    )
    cells["citta-3"]["source"] = (
        continuation.replace("__STEP__", str(baseline["step"]))
        .replace("__START__", str(baseline["processed"]))
        .replace("__TARGET__", str(target))
        .splitlines(True)
    )
    evaluation = next(
        c for c in notebook("evaluate_colab")["cells"] if c["id"] == "citta-2"
    )
    source = "".join(evaluation["source"]).replace(
        "state = restore(folder)",
        f"state = restore(folder)\nif state['processed'] != {target} or state['spec']['data'] != expanded:"
        f"\n    raise RuntimeError('Could not verify the saved {end} checkpoint')",
    )
    source += f"\nprint('Validation loss change since {start}', result['loss'] - {baseline['loss']})\ndel model\n"
    evaluation["source"] = ("if history:\n" + indent(source, "    ")).splitlines(True)
    evaluation["id"] = "citta-full-validation"
    nb["cells"].insert(-1, evaluation)
    for cell in nb["cells"]:
        cell["metadata"] = {}
        if cell["id"].startswith("mix-"):
            cell["metadata"]["jupyter"] = {"source_hidden": True}
        if cell["cell_type"] == "code":
            cell.update(outputs=[], execution_count=None)
            ast.parse("".join(cell["source"]))
    return nb


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--ten-million", action="store_true")
    group.add_argument("--fifty-million", action="store_true")
    args = parser.parse_args()
    result = build(args.ten_million, args.fifty_million)
    label = "50M" if args.fifty_million else ("10M" if args.ten_million else "1M")
    path = RUNS / f"CITTA_Large_V2_{label}.ipynb"
    with path.open("x", encoding="utf8") as stream:
        json.dump(result, stream, indent=1)
    print(path)
