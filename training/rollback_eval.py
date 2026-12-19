"""Local checkpoint-change exercise with one temporary owner and shared SQLite state."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.app import inference, main


def exercise(active, candidate):
    versions = []
    turns = []
    with (
        TemporaryDirectory() as tmp,
        patch.dict(
            os.environ,
            CITTA_TABLE="",
            CITTA_DB=str(Path(tmp) / "test.db"),
            CITTA_TOKENS="test-switch",
        ),
        TestClient(main.app, headers={"Authorization": "Bearer test-switch"}) as client,
    ):
        sid = client.post("/sessions").raise_for_status().json()["id"]
        try:
            for folder in (active, candidate, active):
                with (
                    patch.object(inference, "root", folder),
                    patch.object(main, "respond", wraps=inference.respond) as spy,
                ):
                    inference.load.cache_clear()
                    version = client.get("/ready").raise_for_status().json()["version"]
                    versions.append(version)
                    if turns:
                        replay = dict(
                            session_id=sid,
                            message=turns[-1]["message"],
                            variant=1,
                            previous_state={"step": len(turns) - 1},
                        )
                        if (
                            client.post("/chat/regenerate", json=replay).status_code
                            != 409
                        ):
                            raise RuntimeError("Unexpected cross-version replay")
                    for i, message in enumerate(["Explain memory", "2 + 5"]):
                        data = dict(
                            session_id=sid,
                            message=message,
                            previous_state={"step": len(turns)},
                        )
                        reply = (
                            client.post("/chat", json=data).raise_for_status().json()
                        )
                        if (
                            bool(spy.call_args.args[2]) != bool(i)
                            or reply["model_version"] != version
                            or reply["transition_id"] != len(turns) + 1
                        ):
                            raise RuntimeError("Invalid hidden state or transition")
                        turns.append(dict(message=message, reply=reply))
                    history = (
                        client.get("/sessions/" + sid)
                        .raise_for_status()
                        .json()["turns"]
                    )
                    if [t["reply"] for t in history] != [t["reply"] for t in turns]:
                        raise RuntimeError("History changed")
            if versions[0] == versions[1] or versions[0] != versions[2]:
                raise RuntimeError("Provide two distinct exports")
            return dict(
                versions=versions,
                retained_turns=len(turns),
                rejected_cross_version_replays=2,
                hidden_resets=2,
            )
        finally:
            inference.load.cache_clear()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("active", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    report = exercise(a.active, a.candidate)
    print(report)
    a.out.write_text(json.dumps(report, indent=2))
