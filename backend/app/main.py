import json
import math
import os
from datetime import UTC, datetime
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field

from .calculator import stored_result
from .inference import (
    base_engine,
    cognitive,
    load,
    predict_user,
    rank,
    respond,
    root,
    vector,
)
from .large import LargeEngine
from .model import actions, keys, presets, profiles
from .storage import Document, owner, uid

app = FastAPI(title="CITTA")
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv(
        "CITTA_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000"
    ).split(","),
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Authorization", "Content-Type"],
)


def db(key=Depends(owner)):
    return Document(key)


DB = Annotated[Document, Depends(db)]
Unit = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
ID = Annotated[str, Field(pattern="^[a-zA-Z0-9_-]{1,80}$")]
Text = Annotated[str, Field(min_length=1, max_length=2000, pattern=r"\S")]


def now():
    return datetime.now(UTC).isoformat()


def find(items, id):
    if id not in items:
        raise HTTPException(404, "Unknown record")
    return items[id]


class Schema(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Start(Schema):
    id: ID = Field(default_factory=uid)


class Prompt(Schema):
    message: Text


class Previous(BaseModel):
    step: int = Field(ge=0)


class Chat(Prompt):
    session_id: ID
    previous_state: Previous
    persistence: Unit = 0.65
    variant: int = Field(default=0, ge=0, le=1000)


class Rating(Schema):
    session_id: ID
    response_id: ID
    rating: Literal["up", "down"]


class Memory(Schema):
    title: str = Field(min_length=1, max_length=80)
    description: Text
    kind: Literal["working", "episodic", "semantic"] = "semantic"
    tags: list[Annotated[str, Field(max_length=40)]] = Field(
        default_factory=list, max_length=10
    )


class Lab(Schema):
    stimulus: (
        Literal["neutral", "praise", "success", "failure", "uncertainty", "criticism"]
        | dict[str, Unit]
    ) = "neutral"
    persistence: Unit = 0.65
    steps: int = Field(default=1, ge=1, le=60)


class Experiment(Schema):
    weights: dict[str, Unit] = Field(
        default_factory=lambda: dict(zip(criteria, [0.4, 0.35, 0.15, 0.1]))
    )
    steps: int = Field(default=40, ge=1, le=100)


@app.get("/health")
def health():
    return {"ok": True}


@app.get("/version")
@app.get("/ready")
@app.get("/models/current")
@app.get("/architecture")
def ready():
    return dict(ready=True, profiles=profiles, **load()[2])


@app.get("/capabilities")
def capabilities():
    tools = ["calculator", "solar_system", "semantic_recall"]
    model, _, meta = load()
    if isinstance(model, LargeEngine):
        model = model.compat[0]
        tools.extend(
            ["offline_reference", "affect_conditioned_dialogue", "average_speed"]
        )
    if meta.get("composition") == "facts-v1":
        tools.extend(
            [
                "periodic_table",
                "animal_groups",
                "continents",
                "historical_years",
                "metric_conversion",
            ]
        )
    if meta.get("programming") or model.legacy:
        tools.append("trace")
    if model.legacy or (model.router and model.router.get("advanced")):
        tools.extend(["percentages", "linear_equations", "conditional_trace"])
    return dict(
        chat="synthetic",
        simulation=True,
        online_training=False,
        tools=tools,
    )


@app.get("/models")
@app.get("/training/jobs")
def models():
    return [load()[2]]


@app.get("/training/jobs/{id}")
@app.get("/training/jobs/{id}/metrics")
def job(id: str):
    return find({load()[2]["version"]: load()[2]}, id)


@app.get("/evaluation/results")
@app.get("/models/metrics")
def metrics():
    return load()[2]["metrics"]


@app.get("/research/experiments")
@app.get("/research/ablation-results")
def research():
    file = root / "experiments.json"
    return json.loads(file.read_text()) if file.exists() else []


@app.get("/datasets")
def datasets():
    load()
    return [json.loads((root / "manifest.json").read_text())]


@app.get("/datasets/{id}")
@app.get("/datasets/{id}/statistics")
def dataset(id: str):
    row = datasets()[0]
    return find({row["name"]: row}, id)


def public(s):
    return {k: s[k] for k in ["id", "title", "turns"]}


def state(s):
    return (
        s["turns"][-1]["reply"]["transition"]["current"] if s["turns"] else cognitive()
    )


@app.post("/sessions")
def create(d: DB, b: Start | None = None):
    id = (b or Start()).id
    sessions = d.data["sessions"]
    if id not in sessions:
        sessions[id] = dict(
            id=id, title="New conversation", turns=[], hidden=[], prior=[]
        )
        d.save()
    return public(sessions[id])


@app.get("/sessions")
def sessions(
    d: DB, offset: int = Query(0, ge=0), limit: int = Query(100, ge=1, le=100)
):
    return [public(s) for s in reversed(list(d.data["sessions"].values()))][
        offset : offset + limit
    ]


@app.get("/sessions/{id}")
def get(id: str, d: DB):
    return public(find(d.data["sessions"], id))


@app.get("/sessions/{id}/state")
def current(id: str, d: DB):
    return state(get(id, d))


@app.get("/sessions/{id}/trace")
def trace(id: str, d: DB):
    return [t["reply"]["transition"] for t in get(id, d)["turns"]]


@app.delete("/sessions/{id}")
def delete(id: str, d: DB):
    get(id, d)
    del d.data["sessions"][id]
    for k in ["memory", "feedback"]:
        d.data[k] = [r for r in d.data[k] if r.get("session_id") != id]
    d.save()
    return True


@app.post("/chat")
@app.post("/chat/regenerate")
def chat(b: Chat, d: DB, request: Request):
    s = find(d.data["sessions"], b.session_id)
    turns = s["turns"]
    retry = request.url.path.endswith("regenerate")
    changed_model = bool(
        turns and turns[-1]["reply"].get("model_version") != load()[2]["version"]
    )
    if changed_model and retry:
        raise HTTPException(409, "Model changed. Send a new message instead.")
    if retry:
        if (
            not turns
            or turns[-1]["message"] != b.message
            or turns[-1]["variant"] + 1 != b.variant
        ):
            raise HTTPException(409, "Stale variant")
        removed = turns.pop()
        s["hidden"] = s["prior"]
        d.data["memory"] = [m for m in d.data["memory"] if m["id"] != removed["id"]]
    elif b.variant:
        raise HTTPException(409, "Use regeneration")
    prev = removed["reply"]["transition"]["previous"] if retry else state(s)
    if prev["step"] != b.previous_state.step:
        raise HTTPException(409, "Refresh session")
    records = [m for m in d.data["memory"] if m.get("session_id", s["id"]) == s["id"]]
    # Hidden activations belong to a specific checkpoint, even when widths match.
    hidden = [] if changed_model else s["hidden"]
    reply, h = respond(b.message, prev, hidden, records, b.persistence, b.variant)
    reply["response_id"] = uid()
    s["prior"], s["hidden"] = hidden, h
    if not turns and not retry:
        s["title"] = b.message[:42]
    tid = uid()
    routing = reply.get("routing") or {}
    turns.append(dict(id=tid, message=b.message, reply=reply, variant=b.variant))
    del turns[:-24]
    d.data["memory"].insert(
        0,
        dict(
            id=tid,
            session_id=s["id"],
            title=b.message[:42],
            description=b.message + " " + reply["response"],
            question_length=len(b.message),
            kind="episodic",
            subject=reply.get("subject"),
            reply_style=routing.get("style"),
            alternate=routing.get("alternate", False),
            calculation=stored_result(reply),
            step=reply["transition_id"],
            choices=routing.get("choices"),
            lesson_index=routing.get("lesson_index"),
            question_key=routing.get("question_key"),
            pending_example=routing.get("pending_example", False),
            offered_topic=routing.get("intent") if reply["source"] == "recap" else None,
            intent=routing.get("intent")
            if routing.get("decision") in ("matched", "context")
            else None,
            tags=[max(reply["state"], key=reply["state"].get), reply["action"]],
            timestamp=now(),
            relevance=1,
        ),
    )
    del d.data["memory"][60:]
    d.save()
    return reply


@app.post("/feedback")
def rate(b: Rating, d: DB):
    replies = {
        t["reply"]["response_id"]: t["reply"] for t in get(b.session_id, d)["turns"]
    }
    reply = find(replies, b.response_id)
    record = dict(
        **b.model_dump(),
        at=now(),
        action=reply["action"],
        model_version=reply["model_version"],
    )
    d.data["feedback"] = [record] + [
        r for r in d.data["feedback"] if r["response_id"] != b.response_id
    ][:199]
    d.save()
    return record


@app.get("/feedback")
def feedback(d: DB):
    return d.data["feedback"]


@app.get("/memory")
def memory(d: DB):
    return d.data["memory"]


@app.post("/memory")
def add(b: Memory, d: DB):
    record = dict(**b.model_dump(), id=uid(), timestamp=now(), relevance=1)
    memory(d).insert(0, record)
    del memory(d)[60:]
    d.save()
    return record


@app.post("/memory/search")
def search(b: Prompt, d: DB):
    return rank(memory(d), b.message, {})


@app.get("/memory/{id}")
def read(id: str, d: DB):
    return find({m["id"]: m for m in memory(d)}, id)


@app.delete("/memory/{id}")
def forget(id: str, d: DB):
    memory(d).remove(read(id, d))
    d.save()
    return memory(d)


@app.delete("/memory")
def clear(d: DB):
    memory(d).clear()
    d.save()
    return []


@app.post("/memory/reset")
def reset_memory(d: DB):
    title = "Transient state"
    if not any(m["title"] == title for m in memory(d)):
        add(
            Memory(
                title=title, description="A new mind moment replaces the active state."
            ),
            d,
        )
    return memory(d)


@app.get("/cognition/initial-state")
@app.get("/emotions/baseline")
def initial():
    return cognitive()


@app.get("/cognition/stimuli")
def stimuli():
    return {k: vector(v) for k, v in presets.items()}


@app.post("/emotions/predict")
def predict(b: Prompt):
    model, tok, _ = base_engine()
    return predict_user(model, tok, b.message)


@app.get("/emotions/history")
@app.get("/cognition/trace")
def history(d: DB):
    return d.data["trace"]


@app.post("/cognition/reset")
def reset(d: DB):
    history(d).clear()
    d.save()
    return []


@app.post("/cognition/step")
@app.post("/cognition/simulate")
@app.post("/emotions/update")
def simulate(b: Lab, d: DB):
    name = b.stimulus if isinstance(b.stimulus, str) else "custom"
    values = stimuli().get(name, b.stimulus)
    if set(values) != set(keys):
        raise HTTPException(422, "Require six emotions")
    rows = history(d)
    for _ in range(b.steps):
        prev = rows[-1]["current"] if rows else cognitive()
        e = [
            b.persistence * prev["affect"][k] + (1 - b.persistence) * values[k]
            for k in keys
        ]
        action = (
            actions[[2, 3, 1, 3, 0, 1][list(presets).index(name)]]
            if name != "custom"
            else ("clarify" if e[3] > 0.5 else "support" if e[1] > 0.5 else "reflect")
        )
        i = prev["step"] + 1
        rows.append(
            dict(
                id=i,
                previous=prev,
                current=cognitive(e, i, action, name),
                stimulus=name,
            )
        )
    del rows[:-60]
    d.save()
    return rows


criteria: list[str] = [
    "helpfulness",
    "factual accuracy",
    "emotional appropriateness",
    "safety",
]
profiles_rl = [
    [0.84, 0.6, 0.93, 0.88],
    [0.78, 0.86, 0.8, 0.94],
    [0.85, 0.91, 0.5, 0.74],
    [0.68, 0.67, 0.88, 0.88],
]


@app.post("/rl/simulate")
def experiment(b: Experiment, d: DB):
    if set(b.weights) != set(criteria):
        raise HTTPException(422, "Require four weights")
    w = [b.weights[k] for k in criteria]
    rewards = [
        sum(x * y for x, y in zip(w, row)) / (sum(w) or 1) for row in profiles_rl
    ]
    fixed = sum(rewards) / 4
    p = [0.25] * 4
    rows = []
    for i in range(b.steps):
        q = [x * math.exp(0.65 * (y - fixed)) for x, y in zip(p, rewards)]
        p = [0.96 * x / sum(q) + 0.01 for x in q]
        rows.append(
            dict(
                step=i + 1,
                fixed=fixed,
                adaptive=sum(x * y for x, y in zip(p, rewards)),
                distribution=dict(zip(actions, p)),
            )
        )
    d.data["rewards"] = rows
    d.save()
    return rows


@app.get("/rl/rewards")
def rewards(d: DB):
    return d.data["rewards"]


@app.get("/rl/metrics")
def summary(d: DB):
    return dict(
        type="deterministic simulation",
        steps=len(rewards(d)),
        latest=next(reversed(rewards(d)), None),
    )


@app.get("/rl/policy")
def policy(d: DB):
    return (
        rewards(d)[-1]["distribution"] if rewards(d) else dict.fromkeys(actions, 0.25)
    )


@app.post("/rl/reset")
def reset_policy(d: DB):
    rewards(d).clear()
    d.save()
    return []
