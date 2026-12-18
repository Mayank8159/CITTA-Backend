"""Local CLI only. Registry entries must be reviewed by the operator."""

import hashlib
import json
import random
import re
import shutil
import unicodedata
import urllib.request
from datetime import date
from pathlib import Path

from backend.app.model import presets


def acquire(entry, folder):
    if not entry.get("approved") or not all(
        entry.get(k)
        for k in (
            "license",
            "restrictions",
            "version",
            "source",
            "name",
            "task",
            "sha256",
        )
    ):
        raise ValueError("Missing provenance or explicit authorization")
    checksum = entry["sha256"]
    if not re.fullmatch("[0-9a-f]{64}", checksum):
        raise ValueError("Invalid SHA256")
    cache = folder / (checksum + ".jsonl")
    if not cache.exists():
        source = entry["source"]
        if source.startswith("https://"):
            with (
                urllib.request.urlopen(source, timeout=30) as stream,
                cache.open("wb") as out,
            ):
                shutil.copyfileobj(stream, out)
        else:
            shutil.copyfile(source, cache)
    with cache.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != checksum:
            raise ValueError("Checksum mismatch")
    return cache


def prepare(registry, folder, budget):
    entry = json.loads(Path(registry).read_text(encoding="utf8"))
    cache = acquire(entry, folder)
    seen = set()
    groups = {}
    rows = []
    with cache.open(encoding="utf8") as lines:
        for line in lines:
            try:
                r = json.loads(line)
                q, a = [
                    " ".join(unicodedata.normalize("NFC", r[k]).split())
                    for k in ["q", "a"]
                ]
                if (
                    not q
                    or not a
                    or len(q + a) > 2000
                    or re.search(r"@|\d{8}|https?://", q + a)
                ):
                    continue
                key = re.sub(r"\W", "", q.casefold())
                if not key or key in seen:
                    continue
                group = str(r.get("group", key))
                bucket = int(hashlib.sha256(group.encode()).hexdigest(), 16) % 10
                split = r.get(
                    "split",
                    "train" if bucket < 8 else "validation" if bucket == 8 else "test",
                )
                if (
                    split not in ("train", "validation", "test")
                    or groups.setdefault(group, split) != split
                ):
                    continue
                label = list(presets).index(r["stimulus"])
                action = ["support", "clarify", "inform", "reflect"].index(r["action"])
                rows.append(
                    dict(
                        q=q.lower(),
                        a=a,
                        label=label,
                        action=action,
                        split=split,
                        synthetic=bool(r.get("synthetic", False)),
                    )
                )
                seen.add(key)
            except (ValueError, KeyError, TypeError, AttributeError):
                continue
            if len(rows) >= budget:
                break
    if {r["split"] for r in rows} != {"train", "validation", "test"}:
        raise ValueError("Need all three splits")
    for i in range(0, len(rows), 512):
        (folder / f"shard-{i // 512}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows[i : i + 512])
        )
    return rows, dict(
        entry,
        processed=str(date.today()),
        preprocessing="NFC-v1",
        schema="q,a,stimulus,action,group?,split?",
        raw_bytes=cache.stat().st_size,
    )


def trajectories(seed=17):
    rng = random.Random(seed)
    old = presets["neutral"]
    prior = "neutral"
    for step in range(100):
        name = list(presets)[step % 6] if step < 6 else rng.choice(list(presets))
        stimulus = presets[name]
        new = [0.65 * a + 0.35 * b for a, b in zip(old, stimulus)]
        yield dict(
            synthetic=True,
            step=step,
            prior=old,
            stimulus=name,
            perception=stimulus,
            tone=stimulus[0] - stimulus[1],
            memory=prior,
            expected=new,
            action=["inform", "reflect", "clarify", "reflect", "support", "clarify"][
                list(presets).index(name)
            ],
            reward=1.0,
        )
        old, prior = new, name


class CharacterTokenizer:
    def __init__(self, text):
        self.tokens = ["<pad>", "<bos>", "<eos>", "<unk>"] + sorted(set(text))
        self.index = {t: i for i, t in enumerate(self.tokens)}

    def encode(self, text):
        return [self.index.get(c, 3) for c in text]

    def decode(self, ids):
        return "".join(self.tokens[i] for i in ids if i > 2)
