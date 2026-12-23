"""Independent V3 service for a trusted server-side proxy."""

import hashlib
import os
import re
import secrets
import time
from collections import deque
from threading import Lock
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from . import v3_memory as store
from .v2_hybrid import mood, simulate
from .v3_generation import DEFAULTS
from .v3_hybrid import respond
from .v3_inference import network
from .v3_retrieval import index_path, search

app = FastAPI(title="CITTA Large V3", docs_url=None, redoc_url=None)
lock = Lock()
limits: dict[str, deque[float]] = {}


@app.exception_handler(RequestValidationError)
async def invalid(request, exc):
    return JSONResponse({"detail": "Invalid request"}, 422)


@app.middleware("http")
async def protect(request: Request, call_next):
    if request.headers.get("origin"):
        return JSONResponse({"detail": "Server proxy required"}, 403)
    if request.method == "POST":
        if (
            request.headers.get("content-type", "").partition(";")[0]
            != "application/json"
        ):
            return JSONResponse({"detail": "JSON required"}, 415)
        size = request.headers.get("content-length", "")
        if not size.isdigit() or len(size) > 6 or int(size) > 16384:
            return JSONResponse({"detail": "Invalid request size"}, 413)
        if len(await request.body()) > 16384:
            return JSONResponse({"detail": "Body too large"}, 413)
    response = await call_next(request)
    response.headers["Cache-Control"] = "private, no-store"
    return response


def authenticate(request: Request):
    token = os.environ.get("CITTA_V3_TOKEN", "")
    client = request.headers.get("x-citta-client", "")
    if (
        len(token) < 32
        or not secrets.compare_digest(
            request.headers.get("authorization", "").encode(),
            ("Bearer " + token).encode(),
        )
        or not re.fullmatch("[0-9a-f]{64}", client)
    ):
        raise HTTPException(401, "Authentication required")
    key = hashlib.sha256((token + "." + client).encode()).hexdigest()
    now = time.monotonic()
    with lock:
        if len(limits) > 2048:
            for k in list(limits):
                if not limits[k] or limits[k][-1] < now - 60:
                    limits.pop(k)
            if len(limits) > 2048:
                raise HTTPException(429, "Busy")
        for bucket, cap in [(key, 90), ("all", 600)]:
            q = limits.setdefault(bucket, deque())
            while q and q[0] < now - 60:
                q.popleft()
            if len(q) >= cap:
                raise HTTPException(429, "Rate limit reached")
            q.append(now)
    return key


Owner = Annotated[str, Depends(authenticate)]
Key = Annotated[str, Field(pattern="^[a-f0-9]{32}$")]
Text = Annotated[str, Field(min_length=1, max_length=2000, pattern=r"\S")]


class Schema(BaseModel):
    model_config = ConfigDict(
        extra="forbid", str_strip_whitespace=True, allow_inf_nan=False
    )


class Prompt(Schema):
    message: Text


class Chat(Prompt):
    session_id: Key
    mode: Literal["hybrid", "neural", "completion"] = "hybrid"
    language: Literal["auto", "en", "hi", "hinglish"] = "auto"
    temperature: float = Field(0.7, ge=0, le=2)
    top_p: float = Field(0.9, gt=0, le=1)
    top_k: int = Field(40, ge=0, le=16384)
    max_new_tokens: int = Field(128, ge=1, le=511)
    persistence: float = Field(0.65, ge=0, le=1)
    repetition_penalty: float = Field(1.1, ge=1, le=2)
    seed: int | None = Field(None, ge=0, le=2**32 - 1)


class Previous(Schema):
    session_id: Key
    response_id: Key


class Feedback(Previous):
    rating: Literal[-1, 1]


class Signal(Schema):
    signal: float = Field(ge=-1, le=1)
    prior: float = Field(0, ge=-1, le=1)
    persistence: float = Field(0.65, ge=0, le=1)
    steps: int = Field(1, ge=1, le=50)


class Query(Prompt):
    title: str | None = Field(None, min_length=1, max_length=120)


def engine():
    try:
        return network()
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
        raise HTTPException(503, "Invalid model export") from exc


@app.get("/health")
def health():
    return dict(service="CITTA Large V3", status="ok")


@app.get("/v3/ready")
@app.get("/v3/capabilities")
def ready(user: Owner):
    model = engine()
    modes = ["hybrid"]
    if model:
        modes.append("completion")
        if model[2]["chat"]:
            modes.append("neural")
    return dict(
        ready=bool(model),
        status="ready for testing" if model else "in development",
        modes=modes,
        model_version=model[2]["model_version"] if model else None,
        retrieval=index_path().is_file(),
        streaming=False,
    )


@app.get("/v3/config")
def config(user: Owner):
    return DEFAULTS


@app.get("/v3/model")
@app.get("/v3/training")
def info(user: Owner):
    model = engine()
    if not model:
        raise HTTPException(503, "V3 weights unavailable")
    return model[2]


@app.get("/v3/evaluation")
def evaluation(user: Owner):
    meta = info(user)
    return dict(
        metrics=meta["validation"],
        stage=meta["stage"],
        model_version=meta["model_version"],
    )


@app.post("/v3/emotions")
def emotion(b: Prompt, user: Owner):
    return mood(b.message)


@app.post("/v3/simulate")
def simulation(b: Signal, user: Owner):
    return simulate(**b.model_dump())


@app.post("/v3/search")
def lookup(b: Query, user: Owner):
    return dict(citations=search(b.message, title=b.title))


@app.post("/v3/sessions")
def create(user: Owner):
    return store.create(user)


@app.get("/v3/sessions")
def sessions(user: Owner):
    return store.listing(user)


@app.get("/v3/sessions/{key}")
def history(key: Key, user: Owner):
    state = store.get(user, key)
    return dict(
        id=key,
        title=state["title"],
        summary=state["summary"],
        turns=[dict(message=t["message"], reply=t["reply"]) for t in state["turns"]],
    )


@app.delete("/v3/sessions/{key}")
def delete(key: Key, user: Owner):
    return store.remove(user, key)


def send(b, user, state):
    result = respond(b, state, engine())
    if not state["turns"]:
        state["title"] = b.message[:60]
    state["turns"].append(
        dict(
            message=b.message, reply=result, settings=b.model_dump(exclude={"message"})
        )
    )
    store.save(user, state)
    return result


@app.post("/v3/chat")
def chat(b: Chat, user: Owner):
    return send(b, user, store.get(user, b.session_id))


@app.post("/v3/complete")
def complete(b: Chat, user: Owner):
    return chat(b.model_copy(update={"mode": "completion"}), user)


@app.post("/v3/regenerate")
def regenerate(b: Previous, user: Owner):
    state = store.get(user, b.session_id)
    if (
        not state["turns"]
        or state["turns"][-1]["reply"]["response_id"] != b.response_id
    ):
        raise HTTPException(409, "Only the last response can be regenerated")
    last = state["turns"].pop()
    options = last["settings"]
    options["seed"] = None
    return send(Chat(message=last["message"], **options), user, state)


@app.post("/v3/feedback")
def feedback(b: Feedback, user: Owner):
    return store.vote(user, b.session_id, b.response_id, b.rating)
