"""Build a private conversation continuation without modifying the pilot shards."""

import ast
import io
import json
import random
import shutil
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from tokenizers import Tokenizer

from scripts.build_v3_notebooks import bundle, notebook
from training.v3.build_data import clean, grams, key
from training.v3.data import digest, prepare, prompt_ids, supervised
from training.v3.dialogue_probes import CASES

SEED = Path("configs/v3/dialogue_seed.txt")
BASE = Path("runs/v3-data")
PARENT = "5cad2a13a8186f9ae55bddff3635ff5487e2c33bd1b6e9cc6a7095effef1d481"


def additions(tok):
    held = Path("configs/v3/heldout.txt").read_text(encoding="utf8").splitlines()
    held.extend(text for case in CASES for text in case)
    suite = Path("evaluation/conversations/v3.jsonl")
    for line in suite.read_text(encoding="utf8").splitlines():
        held.extend(json.loads(line)["messages"])
    for stage in ("conversation", "instruction", "multilingual"):
        for split in ("validation", "test"):
            for row in np.load(BASE / stage / (split + ".npy"), allow_pickle=False):
                held.extend(tok.decode(row[:, 0].tolist()).splitlines())
    blocked = set(map(key, held))
    spans = set().union(*(grams(x) for x in held))
    seen = set()
    rows = []
    for line in SEED.read_text(encoding="utf8").splitlines():
        turns = [clean(t) for t in line.split("|")]
        if len(turns) != 4 or not all(turns) or key(turns[0]) in seen:
            raise ValueError(turns)
        seen.add(key(turns[0]))
        for t in turns:
            if key(t) in blocked or grams(t) & spans:
                raise ValueError("Evaluation overlap: " + t)
        messages = [
            dict(role="assistant" if i % 2 else "user", content=t)
            for i, t in enumerate(turns)
        ]
        for end in (2, 4):
            row = supervised(tok, messages[:end])
            prompt = prompt_ids(tok, messages[: end - 1], 512)
            answer = tok.encode(turns[end - 1]).ids + [2]
            if (
                row[row[:, 1] == 1, 0].tolist() != answer
                or row[: len(prompt), 0].tolist() != prompt
                or (end == 4 and 2 not in prompt)
            ):
                raise ValueError("Lost history or wrong supervision")
            rows.append(row)
    return rows


def build():
    tok = Tokenizer.from_file(str(BASE / "conversation/tokenizer.json"))
    src = prepare("conversation", BASE, tok)
    rows = additions(tok)
    out = Path("runs/v3-dialogue") / digest(SEED)[:12]
    dest = out / "conversation"
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("tokenizer.json", "validation.npy", "test.npy"):
        shutil.copyfile(src / name, dest / name)
    combined = list(np.load(src / "train.npy", allow_pickle=False)) + rows
    random.Random(115).shuffle(combined)
    data = np.stack(combined)
    np.save(dest / "train.npy", data)
    meta = json.loads((src / "manifest.json").read_text())
    meta["examples"]["train"] = len(data)
    target = int(data[:, :, 1].sum())
    meta["targets"]["train"] = meta["unique"] = target
    meta["hashes"]["train.npy"] = digest(dest / "train.npy")
    meta["method"] += (
        ". Append screened synthetic training dialogues and shuffle seed 115."
    )
    meta["sources"].append(
        dict(
            name="CITTA synthetic dialogue",
            language="en, hi, Hinglish",
            revision="sha256:" + digest(SEED),
            examples=len(rows),
            targets=int(np.stack(rows)[:, :, 1].sum()),
            license="Private development only",
        )
    )
    meta["base_manifest"] = digest(src / "manifest.json")
    meta["processing_date"] = (
        "2026-12-24"  # Synthetic seed revision date, stable across rebuilds.
    )
    (dest / "manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    prepare("conversation", out, tok)
    buf = io.BytesIO()
    with ZipFile(io.BytesIO(bundle())) as old, ZipFile(buf, "w", ZIP_DEFLATED) as new:
        for name in old.namelist():
            if name.startswith("runs/v3-data/") and not name.startswith(
                "runs/v3-data/conversation/"
            ):
                continue
            new.writestr(
                name,
                (dest / Path(name).name).read_bytes()
                if name.startswith("runs/v3-data/conversation/")
                else old.read(name),
            )
    nb = notebook(6, buf.getvalue())
    cells = nb["cells"]
    cells[0]["source"] = [
        "# CITTA V3 | Conversation training from step 3753\nPrivate. Run All in a fresh free Colab GPU session. Allow 1.4 GB free Drive space. One pass, then evaluation."
    ]
    cells[1]["source"] = ["ACTION='train'\nSTAGE='conversation'\nADAM_8BIT=False\n"]
    code = """if ready:
    print("Checking Drive and loading the saved model...",flush=True)
    path,state = choose(root,STAGE)
    parent = state['parent'] if state['stage']==STAGE else path.with_suffix('.sha256').read_text().strip()
    if parent != '__PIN__' or state['stage'] not in ('instruction', STAGE):
        raise ValueError('Expected verified instruction step 3753 or its conversation continuation')
    folder = prepare(STAGE,repo/'runs/v3-data',state['tokenizer'])
    target = json.loads((folder/'manifest.json').read_text())['targets']['train']
    print('Verified step',state['step'],'conversation target',target,flush=True)
    path = run(root,path,state,STAGE,folder,target,12,1000000,1.0,ADAM_8BIT)
    print('Saved and verified',path.name,flush=True)
    del state
    from training.v3.inference import evaluate,load
    print(evaluate(path,root/'evaluation'))
    model,tok,snapshot = load(path)
    from training.v3.dialogue_probes import probes
    rows = []
    for row in probes(model,tok):
        rows.append(row)
        print(row['messages'][-1]['content'],row['text'],flush=True)
    publish_json(root/'evaluation'/f"dialogue-{snapshot['step']}.json",rows)
    print("Evaluation complete",flush=True)
"""
    cells[-1]["source"] = code.replace("__PIN__", PARENT).splitlines(True)
    for cell in cells[1:]:
        ast.parse("".join(cell["source"]))
    path = Path("runs/CITTA_V3_Conversation_3753.ipynb")
    path.write_text(json.dumps(nb), encoding="utf8")
    print(path, meta["examples"], meta["targets"])


if __name__ == "__main__":
    build()
