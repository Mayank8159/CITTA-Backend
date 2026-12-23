"""Local, expiring session store. No cross-session personal memory or training reader."""

import json
import os
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from fastapi import HTTPException

TTL = 86400


@contextmanager
def connect():
    path = Path(os.getenv("CITTA_V3_DB", "runs/v3/preview/sessions.sqlite"))
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=5)
    try:
        with db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS sessions(owner TEXT,id TEXT,updated REAL,rev INTEGER,data TEXT,PRIMARY KEY(owner,id))"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS feedback(owner TEXT,session TEXT,response TEXT,rating INTEGER,PRIMARY KEY(owner,session,response),FOREIGN KEY(owner,session) REFERENCES sessions(owner,id) ON DELETE CASCADE)"
            )
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("DELETE FROM sessions WHERE updated<?", (time.time() - TTL,))
            yield db
    finally:
        db.close()


def create(owner):
    key = uuid4().hex
    with connect() as db:
        if (
            db.execute(
                "SELECT count(*) FROM sessions WHERE owner=?", (owner,)
            ).fetchone()[0]
            >= 50
        ):
            raise HTTPException(409, "Delete an older conversation first")
        db.execute(
            "INSERT INTO sessions VALUES(?,?,?,0,?)",
            (
                owner,
                key,
                time.time(),
                json.dumps(dict(turns=[], summary="", title="New conversation")),
            ),
        )
    return dict(id=key, title="New conversation")


def listing(owner):
    with connect() as db:
        return [
            dict(id=k, title=t)
            for k, t in db.execute(
                "SELECT id,json_extract(data,'$.title') FROM sessions WHERE owner=? ORDER BY updated DESC",
                (owner,),
            )
        ]


def get(owner, key):
    with connect() as db:
        row = db.execute(
            "SELECT data,rev FROM sessions WHERE owner=? AND id=?", (owner, key)
        ).fetchone()
    if not row:
        raise HTTPException(404, "Unknown conversation")
    return dict(id=key, rev=row[1], **json.loads(row[0]))


def save(owner, state):
    key = state.pop("id")
    rev = state.pop("rev")
    while len(state["turns"]) > 16:
        old = state["turns"].pop(0)
        state["summary"] = (state["summary"] + " | " + old["message"][:96])[-480:]
    with connect() as db:
        if not db.execute(
            "UPDATE sessions SET updated=?,rev=rev+1,data=? WHERE owner=? AND id=? AND rev=?",
            (time.time(), json.dumps(state, ensure_ascii=False), owner, key, rev),
        ).rowcount:
            raise HTTPException(409, "Conversation changed")


def remove(owner, key):
    with connect() as db:
        if not db.execute(
            "DELETE FROM sessions WHERE owner=? AND id=?", (owner, key)
        ).rowcount:
            raise HTTPException(404, "Unknown conversation")
    return dict(deleted=True)


def vote(owner, key, response, rating):
    state = get(owner, key)
    if not any(t["reply"]["response_id"] == response for t in state["turns"]):
        raise HTTPException(404, "Unknown response")
    with connect() as db:
        db.execute(
            "INSERT OR REPLACE INTO feedback VALUES(?,?,?,?)",
            (owner, key, response, rating),
        )
    return dict(saved=True)
