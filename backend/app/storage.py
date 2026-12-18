import hashlib
import json
import os
import secrets
import sqlite3
from contextlib import closing
from uuid import uuid4

from fastapi import Header, HTTPException


def owner(authorization: str = Header("")):
    for token in os.getenv("CITTA_TOKENS", "").split(","):
        if token and secrets.compare_digest(
            authorization.encode(), ("Bearer " + token).encode()
        ):
            return hashlib.sha256(token.encode()).hexdigest()
    raise HTTPException(401, "Bearer token required")


class Document:
    def __init__(self, key):
        self.key = key
        self.version = ""
        table = os.getenv("CITTA_TABLE")
        if table:
            import boto3

            self.table = boto3.resource("dynamodb").Table(table)
            item = self.table.get_item(Key={"owner": key}, ConsistentRead=True).get(
                "Item", {}
            )
            self.version = item.get("revision", "")
            data = item.get("payload")
        else:
            self.table = None
            self.path = os.getenv("CITTA_DB", "citta.sqlite")
            with closing(sqlite3.connect(self.path)) as db:
                db.execute(
                    "CREATE TABLE IF NOT EXISTS docs(owner TEXT PRIMARY KEY,revision TEXT,payload TEXT)"
                )
                self.version, data = db.execute(
                    "SELECT revision,payload FROM docs WHERE owner=?", (key,)
                ).fetchone() or ("", None)
        self.data = (
            json.loads(data)
            if data
            else dict(sessions={}, memory=[], feedback=[], trace=[], rewards=[])
        )

    def save(self):
        payload = json.dumps(
            self.data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        )
        if len(payload.encode()) > 380000:
            raise HTTPException(413, "Storage full. Delete older sessions.")
        rev = uuid4().hex
        if self.table is not None:
            try:
                self.table.put_item(
                    Item=dict(owner=self.key, payload=payload, revision=rev),
                    ConditionExpression="attribute_not_exists(revision) OR revision = :v",
                    ExpressionAttributeValues={":v": self.version},
                )
            except self.table.meta.client.exceptions.ConditionalCheckFailedException:
                raise HTTPException(409, "Refresh and retry")
        else:
            with closing(sqlite3.connect(self.path)) as db, db:
                result = (
                    db.execute(
                        "UPDATE docs SET revision=?,payload=? WHERE owner=? AND revision=?",
                        (rev, payload, self.key, self.version),
                    )
                    if self.version
                    else db.execute(
                        "INSERT OR IGNORE INTO docs VALUES (?,?,?)",
                        (self.key, rev, payload),
                    )
                )
                if not result.rowcount:
                    raise HTTPException(409, "Refresh and retry")
        self.version = rev


def uid():
    return uuid4().hex
