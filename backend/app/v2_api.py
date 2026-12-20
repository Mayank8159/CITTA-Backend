"""Opt-in V2 research service. Separate process from legacy inference."""

import hashlib
import json
import logging
import os
import re
import time
from collections import deque
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Annotated, Literal

import torch
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from tokenizers import Tokenizer

from .storage import Document, owner, uid
from .v2_hybrid import compute, index, mood, search, simulate, wiki, words
from .v2_model import Config, Decoder, budget

app = FastAPI(title="CITTA V2 research")
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CITTA_ORIGINS", "http://localhost:3000").split(","),
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Authorization", "Content-Type"],
)
torch.set_num_threads(int(os.getenv("CITTA_THREADS", "2")))
lock = Lock()
buckets = {}


@app.middleware("http")
async def metrics(request: Request, call_next):
    start = time.monotonic()
    response = await call_next(request)
    response.headers["Cache-Control"] = "private, no-store"
    logging.getLogger("citta.v2").info(
        json.dumps(
            dict(
                status=response.status_code, ms=round((time.monotonic() - start) * 1000)
            )
        )
    )
    return response


def identity(key=Depends(owner)):
    now = time.monotonic()
    with lock:
        q = buckets.setdefault(key, deque())
        while q and q[0] <= now - 60:
            q.popleft()
        if len(q) >= 120:
            raise HTTPException(429, "Slow down")
        q.append(now)
    return hashlib.sha256(("v2:" + key).encode()).hexdigest()


User = Annotated[str, Depends(identity)]
Text = Annotated[str, Field(min_length=1, max_length=2000, pattern=r"\S")]


class Schema(BaseModel):
    model_config = ConfigDict(
        extra="forbid", str_strip_whitespace=True, allow_inf_nan=False
    )


class Prompt(Schema):
    message: Text


class Chat(Prompt):
    previous: dict[
        Literal[
            "joy",
            "sadness",
            "fear",
            "anger",
            "calmness",
            "curiosity",
            "surprise",
            "neutral",
        ],
        Annotated[float, Field(ge=0, le=1)],
    ] = Field(default_factory=dict)
    subject: str = Field("", max_length=80)
    retrieval: bool = True
    tools: bool = True
    memory: bool = False
    private_documents: bool = True
    history: list[Text] = Field(default_factory=list, max_length=5)


class Answer(Schema):
    response: str
    source: str
    emotion: dict
    confidence: float
    citation: dict | None = None
    subject: str = ""
    model_version: str = "v2-hybrid"


class Signal(Schema):
    signal: float = Field(ge=-1, le=1)
    prior: float = Field(0, ge=-1, le=1)
    persistence: float = Field(0.65, ge=0, le=1)
    steps: int = Field(1, ge=1, le=50)


class Remember(Prompt):
    consent: Literal[True]
    days: int = Field(7, ge=1, le=90)


class Upload(Schema):
    title: str = Field(min_length=1, max_length=100)
    body: str = Field(min_length=1, max_length=50000)
    consent: Literal[True]


def index_root():
    if os.getenv("AWS_LAMBDA_FUNCTION_NAME"):
        raise HTTPException(503, "Local index only")
    return os.getenv("CITTA_V2_INDEX", "runs/v2-private")


@lru_cache(maxsize=1)
def network():
    if os.getenv("CITTA_V2_EXPORT"):
        root = Path(os.environ["CITTA_V2_EXPORT"])
    else:
        from .v2_artifacts import materialize

        try:
            root = materialize(
                os.environ["CITTA_V2_BUCKET"],
                os.environ["CITTA_V2_KEY"],
                os.environ["CITTA_V2_SHA256"],
            )
        except Exception as exc:
            raise HTTPException(503, "Model artifact unavailable") from exc
    if not all((root / f).is_file() for f in ("v2.pt", "v2.sha256")):
        raise HTTPException(503, "Incomplete V2 export")
    file = root / "v2.pt"
    with file.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != (root / "v2.sha256").read_text().strip():
        raise HTTPException(503, "Invalid model digest")
    state = torch.load(file, map_location="cpu", weights_only=True, mmap=True)
    cfg = Config(**state["spec"]["config"])
    if cfg != Config(context=cfg.context):
        raise HTTPException(503, "Expected CITTA Large V2")
    with torch.device("meta"):
        model = Decoder(cfg)
    model.load_state_dict(state["model"], assign=True)
    tok = Tokenizer.from_str(state["tokenizer"])
    report = dict(
        version=digest[:16],
        parameters=budget(model),
        config=vars(cfg),
        processed=state["processed"],
        metrics=state["history"][-1],
        stage=state["spec"]["data"]["stage"],
        full_validation=state.get("full_validation"),
    )
    model.eval()
    if os.getenv("CITTA_V2_INT8") == "1":
        from .v2_quantize import int8

        model = int8(model)
        report["quantization"] = "dynamic-int8-linear"
    return model, tok, report


def loaded():
    if not (os.getenv("CITTA_V2_EXPORT") or os.getenv("CITTA_V2_BUCKET")):
        raise HTTPException(503, "No V2 export configured")
    with lock:
        return network()


@app.get("/health")
def health():
    return {
        "service": "CITTA V2",
        "configured": bool(
            os.getenv("CITTA_V2_EXPORT") or os.getenv("CITTA_V2_BUCKET")
        ),
    }


@app.get("/v2/model")
@app.get("/v2/training")
@app.get("/v2/evaluation")
def info(user: User):
    return loaded()[2]


@app.post("/v2/complete")
def complete(b: Prompt, user: User):
    model, tok, report = loaded()
    ids = ([1] + tok.encode(b.message).ids)[-(model.config.context - 32) :]
    result = list(model.generate(torch.tensor([ids]), 32, vocab=tok.get_vocab_size()))
    return dict(experimental=True, version=report["version"], text=tok.decode(result))


@app.post("/v2/emotions")
@app.post("/v2/sentiment")
def emotion(b: Prompt, user: User):
    return mood(b.message)


@app.post("/v2/simulate")
def simulation(b: Signal, user: User):
    return simulate(**b.model_dump())


@app.post("/v2/compute")
def reason(b: Prompt, user: User):
    try:
        result = compute(b.message)
    except (ValueError, ArithmeticError):
        result = None
    if result is None:
        raise HTTPException(422, "Unsupported or invalid calculation")
    return {"result": result}


@app.post("/v2/documents")
def upload(b: Upload, user: User):
    return dict(title=index(index_root(), user, b.title, b.body))


@app.delete("/v2/documents")
def delete_doc(title: Text, user: User):
    index(index_root(), user, title, "")
    return {"deleted": True}


def documents(user, message):
    return (
        []
        if os.getenv("AWS_LAMBDA_FUNCTION_NAME")
        else search(index_root(), user, message)
    )


def reference(query, subject=""):
    return wiki(os.getenv("CITTA_V2_WIKI"), query, subject)


@app.post("/v2/search")
def lookup(b: Prompt, user: User):
    passage = reference(b.message)
    return dict(documents=documents(user, b.message), wikipedia=passage)


def memories(user):
    d = Document(user)
    entries = d.data["memory"]
    d.data["memory"] = [x for x in entries if x["expires"] > time.time()]
    if len(entries) != len(d.data["memory"]):
        d.save()
    return d


@app.get("/v2/memory")
def recall(user: User):
    return memories(user).data["memory"]


@app.post("/v2/memory")
def remember(b: Remember, user: User):
    if re.search(
        r"@|\d{5}|password|passphrase|api.key|secret|diagnos|credit.card",
        b.message,
        re.I,
    ):
        raise HTTPException(422, "Exclude private information")
    d = memories(user)
    entry = dict(id=uid(), text=b.message, expires=time.time() + 86400 * b.days)
    d.data["memory"].insert(0, entry)
    d.save()
    return entry


@app.delete("/v2/memory/{key}")
def forget(key: str, user: User):
    d = memories(user)
    d.data["memory"] = [x for x in d.data["memory"] if x["id"] != key]
    d.save()
    return {"deleted": True}


def answer(b, user):
    if (
        b.memory
        and os.getenv("AWS_LAMBDA_FUNCTION_NAME")
        and not os.getenv("CITTA_TABLE")
    ):
        raise HTTPException(422, "Memory is disabled for this deployment")
    q = b.message
    tone = mood(q, b.previous)

    def reply(text, source, score, **extra):
        return Answer(
            response=text, source=source, confidence=score, emotion=tone, **extra
        )

    if b.history and q.lower().strip("? .") in (
        "summarize this conversation",
        "what did we discuss",
    ):
        return reply(
            "Recent questions: " + " / ".join(t[:120] for t in b.history[-3:]),
            "summary",
            1,
        )
    if b.tools:
        try:
            result = compute(q)
        except (ValueError, ArithmeticError):
            return reply("Please check the numbers and units.", "clarification", 0)
        if result:
            return reply(
                result,
                "calculator",
                0 if "undefined" in result or "Check the" in result else 1,
            )
    if b.memory:
        matches = [
            (len(set(words(q)) & set(words(x["text"]))), x["text"])
            for x in recall(user)
        ]
        if matches and max(matches)[0] >= 2:
            return reply(
                "Your saved note says “" + max(matches)[1] + "”", "memory", 0.7
            )
    if b.retrieval:
        hits = documents(user, q) if b.private_documents else []
        if hits and hits[0]["score"] >= 0.7:
            h = hits[0]
            if (
                len(hits) > 1
                and hits[1]["score"] >= 0.7
                and re.findall(r"\d+", h["text"]) != re.findall(r"\d+", hits[1]["text"])
            ):
                return reply(
                    "The passages contain different numbers. Please check both sources.",
                    "conflict",
                    0,
                )
            if hashlib.sha256(h["text"].encode()).hexdigest() == h["digest"]:
                return reply(
                    h["text"],
                    "document",
                    h["score"],
                    citation=dict(title=h["title"], digest=h["digest"]),
                )
        passage = reference(q, b.subject)
        if passage:
            return reply(
                passage.text,
                "wikipedia",
                0.8,
                citation=passage.citation,
                subject=passage.subject,
            )
    if (os.getenv("CITTA_V2_EXPORT") or os.getenv("CITTA_V2_BUCKET")) and os.getenv(
        "CITTA_V2_GENERATE"
    ) == "1":
        model, tok, info = loaded()
        if info["stage"] == "alignment" and re.match(
            r"^(?:write a poem|tell me a story|brainstorm)\b", q, re.I
        ):
            prompt = "\n".join([*b.history, q]) + "\n"
            ids = ([1] + tok.encode(prompt).ids)[-(model.config.context - 64) :]
            response = tok.decode(
                list(
                    model.generate(torch.tensor([ids]), 64, vocab=tok.get_vocab_size())
                )
            ).strip()
            if response and not re.search(r"https?://|\[\d+\]", response):
                return reply(response, "creative", 0.3, model_version=info["version"])
    if tone["style"] == "gentle":
        return reply(
            "That sounds difficult. Would it help to talk through what happened, one step at a time?",
            "support",
            0.5,
        )
    if tone["style"] == "upbeat":
        return reply(
            "I'm glad to hear that. What made it special for you?", "support", 0.5
        )
    if re.fullmatch(r"(hi|hello|hey)[!. ]*", q, re.I):
        return reply("Hello! What would you like to explore?", "greeting", 1)
    return reply(
        "I don't have enough evidence to answer that reliably. Can you give me a source or a more specific topic?",
        "clarification",
        0,
    )


@app.post("/v2/chat", response_model=Answer)
def chat(b: Chat, user: User):
    return answer(b, user)


@app.post("/v2/chat/stream")
def stream(b: Chat, user: User):
    result = answer(b, user)
    return StreamingResponse(
        iter([result.model_dump_json() + "\n"]), media_type="application/x-ndjson"
    )
