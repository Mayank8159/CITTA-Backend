"""Evaluate actual local FastAPI sessions using only synthetic messages."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.app import inference
from backend.app.main import app
from training.conversation_eval import score
from training.episodes import FACTS, episodes
from training.return_probes import probes, transfer


def evaluate(client, split, reset=False):
    # Conservative topic proxy. Unrecognized text receives no credit.
    topics = {
        answer: topic for topic, values in FACTS.items() for answer in values[2:4]
    }
    phases = {}
    full = stale = failures = 0
    cases = {"return": probes, "transfer": transfer}.get(
        split, lambda: episodes(split)
    )()
    for episode in cases:
        correct = 0
        prior = None
        for i, t in enumerate(episode["turns"]):
            if not i or reset:
                sid = client.post("/sessions").raise_for_status().json()["id"]
                step = 0
            row = phases.setdefault(t["phase"], dict(n=0, exact=0, topic=0))
            row["n"] += 1
            result = client.post(
                "/chat",
                json={
                    "session_id": sid,
                    "previous_state": {"step": step},
                    "message": t["q"],
                },
            )
            if result.status_code == 422:
                failures += 1
                if reset or i == 5:
                    client.delete("/sessions/" + sid).raise_for_status()
                continue
            reply = result.raise_for_status().json()
            step = reply["transition_id"]
            answer = reply["response"]
            row["exact"] += answer == t["a"]
            row["topic"] += topics.get(answer) == t["topic"]
            correct += answer == t["a"]
            if t["phase"] in ("correction", "switch"):
                stale += topics.get(answer) == prior
            prior = t["topic"]
            if reset or i == 5:
                client.delete("/sessions/" + sid).raise_for_status()
        full += correct == 6
    return dict(
        phases=phases, all_six=full, previous_topic_on_redirect=stale, rejected=failures
    )


def compare(folder, split):
    old = inference.root
    try:
        inference.root = folder
        inference.load.cache_clear()
        meta = inference.load()[2]
        with (
            TemporaryDirectory() as temp,
            patch.dict(
                os.environ,
                {
                    "CITTA_TABLE": "",
                    "CITTA_TOKENS": "research-only",
                    "CITTA_DB": str(Path(temp) / "evaluation.sqlite"),
                },
            ),
        ):
            with TestClient(
                app, headers={"Authorization": "Bearer research-only"}
            ) as client:
                return dict(
                    version=meta["version"],
                    step=meta["metrics"]["step"],
                    split=split,
                    six=evaluate(client, split),
                    reset=evaluate(client, split, True),
                    two=None if split in ("return", "transfer") else score(split)[0],
                )
    finally:
        inference.root = old
        inference.load.cache_clear()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument(
        "--split",
        choices=["validation", "test", "return", "transfer"],
        default="validation",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for folder in args.folders:
        result = compare(folder, args.split)
        print(result["version"], result["six"], flush=True)
        rows.append(result)
    args.out.write_text(json.dumps(rows, indent=2))
