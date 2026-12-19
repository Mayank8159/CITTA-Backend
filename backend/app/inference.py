import hashlib
import math
import os
import re
from functools import lru_cache
from pathlib import Path
from threading import Lock

import torch
from fastapi import HTTPException
from tokenizers import Tokenizer

from .adaptive import Adaptive
from .batching import PendingDecodes
from .calculator import average_speed, calculate
from .followups import example_context, followup_prompt, routed_detail
from .india import READINGS, START
from .india import question as india_question
from .indic import Indic
from .knowledge import Answer, facts, recall, relevance, terms
from .large import LargeEngine
from .lessons import lesson_turn
from .library import Library
from .medium import respond_medium
from .medium_facts import compose
from .medium_generation import select_turn as select_generation
from .model import MindMomentEngine, actions, keys, presets
from .references import resolve
from .relevance import route
from .reply_heads import describe, predict_tone
from .trace import trace

torch.set_num_threads(int(os.getenv("CITTA_THREADS", "2")))
# A locally selected release lives separately from all training outputs.
active = Path("runs/active")
root = Path(
    os.getenv("CITTA_MODEL", str(active) if active.is_dir() else "runs/nano/D/GRU/17")
)


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


_load_lock = Lock()


def load():
    # Serialize the cache lookup as well as initialization. lru_cache by itself
    # allows multiple concurrent misses to build separate models and queues.
    with _load_lock:
        return _cached_model()


@lru_cache(maxsize=1)
def _cached_model():
    try:
        checksum = digest(root / "model.pt")
        if checksum != (root / "sha256").read_text().strip():
            raise ValueError
        state = torch.load(root / "model.pt", map_location="cpu", weights_only=True)
        if (
            state["tokenizer"] != digest(root / "tokenizer.json")
            or state["config"]["cell"] != "GRU"
        ):
            raise ValueError
        outer = None
        tok = Tokenizer.from_file(str(root / "tokenizer.json"))
        if state.get("generation") == "large-v1":
            outer, large_tok = state, tok
            state, vocabulary = outer.pop("compat")
            state["word_problems"] = True
            tok = Tokenizer.from_str(vocabulary)
            if (
                outer["config"]["profile"] != "large"
                or state["config"]["profile"] != "medium"
                or digest(root / "articles.sqlite") != outer["library"]["sha256"]
                or large_tok.get_vocab_size() != outer["vocabulary"]
            ):
                raise ValueError
        model = MindMomentEngine(**state["config"])
        model.load_state_dict(state.pop("weights"))
        model.router = state.pop("router", None)
        model.reply_tone = state.pop("reply_tone", None)
        model.adaptive = (
            Adaptive(state.pop("adaptive")) if state.get("adaptation") else None
        )
        model.indic = Indic(state.pop("indic")) if state.get("multilingual") else None
        model.legacy = None
        if "legacy" in state:
            legacy, vocabulary = state.pop("legacy")
            fallback = MindMomentEngine(**legacy["config"])
            fallback.load_state_dict(legacy.pop("weights"))
            fallback.router = legacy.pop("router")
            fallback.legacy = fallback.pending = fallback.indic = fallback.adaptive = (
                None
            )
            fallback.reply_tone = model.reply_tone
            model.legacy = (
                fallback.eval(),
                Tokenizer.from_str(vocabulary),
                dict(version=checksum[:16], **legacy),
            )
        if model.router and "medium" in model.router:
            model.router["medium"] = tuple(
                (domain, tuple(prompts), answer, detail)
                for domain, prompts, answer, detail in model.router["medium"]
            )
        if state.get("generation") == "topic-v1":
            if not model.router or set(model.router) - {"extra"} != {
                "matcher",
                "codes",
                "allowed",
                "required",
                "domains",
            }:
                raise ValueError("Expected a serving export")
            model.fast_greedy = True
        model.pending = None
        if (
            model.router
            and model.router.get("advanced")
            and model.fast_greedy
            and model.encoded_prompt
            and os.getenv("CITTA_BATCH", "1") != "0"
        ):
            model.pending = PendingDecodes(model, tok.get_vocab_size())
        engine = (
            model.eval(),
            tok,
            dict(version=checksum[:16], **state),
        )
        if outer is None:
            return engine
        large = LargeEngine(outer["topics"])
        large.load_state_dict(outer.pop("weights"))
        large.questions = outer.pop("questions")
        large.expected = outer.pop("expected")
        large.reply_tone = outer.pop("reply_tone")
        large.compat = engine
        large.library = Library(root / "articles.sqlite", outer["library"])
        return large.eval(), large_tok, dict(version=checksum[:16], **outer)
    except (OSError, RuntimeError, ValueError, KeyError):
        raise HTTPException(503, "Model unavailable or invalid")


def _clear_model():
    with _load_lock:
        _cached_model.cache_clear()


load.cache_clear = _clear_model


def base_engine():
    """Return the engine owning the conversational router and user emotion head."""
    model, tok, meta = load()
    return model.compat if isinstance(model, LargeEngine) else (model, tok, meta)


def vector(values):
    return dict(zip(keys, values))


def cognitive(e=None, step=0, action="reflect", context="Baseline state"):
    j, s, a, f, c, b = e or presets["neutral"]
    return dict(
        step=step,
        affect=vector([j, s, a, f, c, b]),
        action=action,
        context=context,
        valence=(j + b - s - a - f) / 3,
        arousal=(a + f + c + 1 - b) / 4,
        phase=["Arising", "Presence", "Dissolution"][step % 3],
    )


def rank(records, query, old):
    words = set(re.findall(r"\w+", query.lower()))
    keywords = terms(query)

    def score(pair):
        i, r = pair
        if r.get("kind") == "semantic":
            return relevance(r, keywords)
        terms = set(re.findall(r"\w+", r["description"].lower()))
        return (
            len(words & terms) / math.sqrt(max(1, len(words) * len(terms)))
            + 0.1 / (i + 1)
            + 0.04 * old.get(r["tags"][0] if r["tags"] else "", 0)
        )

    return [
        dict(r, relevance=min(1.0, score((i, r))))
        for i, r in sorted(enumerate(records), key=score, reverse=True)
    ]


def dialogue_input(message, records, affect, focused):
    """Resolve topic-free follow-ups against the last exchange."""
    text = message.lower().strip().rstrip("?.!")
    if focused:
        words = set(re.findall(r"\w+", text))
        filler = set(
            "can could would you i we please me it that this a an the another one some of about on in how do get show give tell say provide explain elaborate expand more further detail details example examples bit go".split()
        )
        if (
            words
            and words <= filler
            and (
                words
                & {
                    "example",
                    "examples",
                    "more",
                    "further",
                    "elaborate",
                    "expand",
                    "detail",
                    "details",
                }
                or re.search(r"\bgo\s+on\b", text)
            )
        ):
            recent = next(
                (r for r in records if r.get("kind", "episodic") == "episodic"), None
            )
            if recent:
                prompt = (
                    "give me an example"
                    if words & {"example", "examples"}
                    else "tell me more"
                )
                return prompt, recent["description"]
    selected = rank(records, message, affect)
    return message, selected[0]["description"] if selected else ""


def encode_message(model, tok, message):
    text = message.lower()
    if model.encoded_prompt:
        text = " " + " ".join(text.split()).rstrip("?.!")
        text = text.replace(" i'm ", " i am ").replace(" what's ", " what is ")
    return [1] + tok.encode(text).ids[: model.limit - 2] + [4]


@torch.inference_mode()
def predict_user(model, tok, message):
    prompt = torch.tensor([encode_message(model, tok, message)])
    return vector(model.emotion(model.encode(prompt)).sigmoid()[0].tolist())


@torch.inference_mode()
def respond(message, previous, hidden, records, alpha, variant, *, engine=None):
    model, tok, meta = engine or load()
    if isinstance(model, LargeEngine):
        from .large_runtime import respond_large

        return respond_large(
            model, tok, meta, message, previous, hidden, records, alpha, variant
        )
    old = previous["affect"]
    question, context = dialogue_input(
        message, records, old, meta.get("focused", False)
    )
    advanced = bool(model.legacy or (model.router and model.router.get("advanced")))
    tool = (
        trace(message, branches=advanced)
        if model.legacy or (model.router and "questions" in model.router)
        else None
    )
    calculation = (
        None
        if tool
        else calculate(message, records, previous.get("step"), advanced=advanced)
    )
    if not tool and not calculation and meta.get("word_problems"):
        calculation = average_speed(message)
    tool = tool or (
        Answer(calculation, "calculator")
        if calculation
        else recall(message, records) or facts(message, records)
    )
    if not tool and meta.get("composition") == "facts-v1":
        tool = compose(message, records, previous["step"])
    routing = None
    code = None
    subject = None
    reading = None
    indic_code = None
    feedback = ""
    if not tool and model.adaptive is not None:
        adapted = model.adaptive.respond(
            message, records, previous["step"], meta["version"], model.indic, variant
        )
        if adapted:
            tool, routing = adapted
    if not tool and model.indic is not None:
        indic_route = model.indic.route(
            message, records, previous["step"], meta["version"], model.router
        )
        if indic_route:
            indic_code, domain, reading, language = indic_route
            if domain == "english_base":
                code = indic_code
                indic_code = None
                topic, depth = divmod(code, 2)
                routing = dict(
                    intent=model.router["domains"][topic],
                    decision="context",
                    language="en",
                )
                if topic >= START:
                    reading = READINGS[topic - START]
                if (
                    not depth
                    or topic in model.router.get("extra", {})
                    or topic >= START
                ):
                    subject = f"gen/{meta['version']}/{topic}" + ("/1" if depth else "")
            elif indic_code is None:
                tool = Answer(
                    "कृपया विषय का नाम बताकर सवाल दोबारा पूछें।"
                    if language == "hi"
                    else "Practice is available in Hindi and Hinglish. Say 'in Hindi' or 'in Hinglish' to continue."
                    if language == "en"
                    else "Topic ka naam batakar sawaal dobara poochhein.",
                    "clarification",
                    subject=next(
                        (
                            r.get("subject")
                            for r in records
                            if r.get("kind") == "episodic"
                        ),
                        None,
                    )
                    if language == "en"
                    else None,
                )
                routing = dict(
                    intent="unknown", decision="unsupported", language=language
                )
            else:
                idx, detail = model.indic.position(indic_code)
                subject = f"indic/{meta['version']}/{idx}/{detail}"
                if domain in {"correct", "retry", "ungraded"}:
                    hi = language == "hi"
                    if domain == "correct":
                        feedback = "सही जवाब! " if hi else "Sahi jawab! "
                    else:
                        if domain == "retry":
                            hint = (
                                "यह सही नहीं है। फिर कोशिश करें या 'जवाब बताओ' लिखें।"
                                if hi
                                else "Yeh sahi nahi hai. Phir try karo ya 'jawab batao' likho."
                            )
                        else:
                            hint = (
                                "मैं यह जवाब जाँच नहीं पाया। छोटा जवाब दें या 'जवाब बताओ' लिखें।"
                                if hi
                                else "Main yeh jawab check nahi kar paya. Short answer do ya 'jawab batao' likho."
                            )
                        tool = Answer(hint, "clarification", subject=subject)
                        indic_code = None
                    domain = model.indic.topics[idx][1]
                routing = dict(
                    intent=domain,
                    decision="context" if detail else "matched",
                    language=language,
                )
    if (
        not tool
        and code is None
        and indic_code is None
        and meta.get("generation") == "topic-v1"
    ):
        topic_query, linked = message, False
        if meta.get("india_lessons"):
            topic_query, linked = india_question(
                message, records, previous["step"], meta["version"]
            )
        turn = select_generation(
            model.router,
            topic_query,
            records,
            previous["step"],
            meta["version"],
            variant,
        )
        if turn is None:
            if model.legacy:
                # Never transfer recurrent activations between different decoders.
                result, _ = respond(
                    message, previous, [], records, alpha, variant, engine=model.legacy
                )
                legacy_route = result.get("routing") or {}
                if (
                    legacy_route.get("choices")
                    or result["source"] in {"clarification", "recap"}
                    or (
                        legacy_route.get("decision") in {"matched", "context"}
                        and legacy_route.get("intent")
                        in {
                            "memory",
                            "attention",
                            "function",
                            "loop",
                            "variable",
                            "programming",
                            "code",
                            "token",
                            "privacy",
                            "chat_retention",
                            "interruption",
                            "python",
                            "list",
                            "dictionary",
                            "condition",
                            "bug",
                            "debug",
                            "algorithm",
                        }
                    )
                ):
                    return result, []
            tool = Answer(
                "I'm not sure I understand. Could you name the topic or rephrase your question?",
                "clarification",
            )
            routing = dict(intent="unknown", decision="unsupported")
        else:
            code, topic, depth = turn
            if meta.get("india_lessons") and START <= topic < START + len(READINGS):
                reading = READINGS[topic - START]
            routing = dict(
                intent=model.router["domains"][topic],
                decision="context" if depth or linked else "matched",
            )
            if (
                depth == 0
                or (topic in model.router.get("extra", {}) and depth < 3)
                or (meta.get("india_lessons") and topic >= START and depth == 1)
            ):
                subject = f"gen/{meta['version']}/{topic}" + (
                    f"/{depth}" if depth else ""
                )
    if model.router and "medium" in model.router and not tool:
        tool, routing = respond_medium(
            model.router["medium"],
            message,
            records,
            previous["step"],
            expanded=meta.get("expanded", False),
            matcher=model.router.get("matcher"),
        )
    if model.router and not tool and code is None and indic_code is None:
        # Free-standing questions are normalized. Retain memory and the
        # original follow-up behavior when the current topic is implicit.
        lessons = model.router.get("lessons", {})
        detail = routed_detail(model.router, message)
        resolved = (
            lesson_turn(model.router, message, records, previous["step"], detail=detail)
            if lessons
            else None
        )
        if not resolved:
            resolved = resolve(model.router, message, records, previous["step"])
        if not resolved and model.router.get("natural_followups") and detail:
            recent = next(
                (
                    r
                    for r in records
                    if r.get("session_id") and r.get("kind") == "episodic"
                ),
                None,
            )
            if (
                recent
                and recent.get("intent")
                and recent.get("step") == previous["step"]
            ):
                context = recent["description"]
                question = (
                    "give me an example"
                    if "example" in message.lower()
                    else "tell me more"
                )
            else:
                resolved = (
                    model.router["anchors"]["clarify"],
                    dict(intent="clarify", decision="clarification"),
                    Answer(
                        "Which topic would you like me to explain further?",
                        "clarification",
                    ),
                )
        if resolved:
            question, routing, tool = resolved
        elif context and question in ("give me an example", "tell me more"):
            routing = dict(intent="followup", decision="context")
            if meta.get("example_topics"):
                cue, exhausted = followup_prompt(
                    model.router, meta["example_topics"], records
                )
                if exhausted:
                    routing = dict(intent="clarify", decision="clarification")
                    tool = Answer(
                        "I've given three examples. Which part would you like to explore?",
                        "clarification",
                    )
                elif cue:
                    question = cue
                    context = example_context(cue, context, records)
        else:
            question, routing = route(model.router, message, records)
        if (
            not tool
            and routing
            and routing["intent"] in lessons
            and routing["intent"] not in meta.get("example_topics", ())
        ):
            topic = routing["intent"]
            tool = Answer(lessons[topic][0], "lesson", subject=topic)
            routing["lesson_index"] = 0
    # A named switch should not inject an unrelated retrieved answer into the
    # decoder. Start a new topical state while retaining affect and history.
    if meta.get("example_topics") and routing and routing["decision"] == "matched":
        recent_topic = next(
            (
                r.get("intent")
                for r in records
                if r.get("session_id") and r.get("intent") != "followup"
            ),
            None,
        )
        if routing["intent"] != recent_topic:
            context = ""
            if routing["intent"] in meta["example_topics"]:
                hidden = None
    prompt = encode_message(model, tok, question)
    memory = tok.encode(context).ids[: model.limit] if context else []
    c, h, e, u, i, policy_logits, f = model.moment(
        torch.tensor([prompt]),
        torch.tensor([memory or [0]]),
        torch.tensor([[old[k] for k in keys]], dtype=torch.float),
        torch.tensor([hidden or [0.0] * 128]),
        alpha,
    )
    action = actions[int(policy_logits.argmax())]
    if tool:
        action = "clarify" if tool.source == "clarification" else "inform"
        if routing and routing.get("style") == "gentle":
            action = "support"
    if indic_code is not None:
        action = "inform"
    if routing and question != message:
        # Emotion telemetry describes the user's wording, not the topic prototype.
        raw = torch.tensor([encode_message(model, tok, message)])
        u = model.emotion(model.encode(raw))
    stimulus = list(presets)[int(i.argmax())]
    current = cognitive(e[0].tolist(), previous["step"] + 1, action, stimulus)
    if tool:
        reply = tool.text
    elif indic_code is not None:
        reply = feedback + model.indic.reply(indic_code)
    elif code is not None:
        # Each selected variant decodes deterministically.
        condition = model.router["codes"][code].unsqueeze(0)
        tokens = model.generate(
            [4],
            condition,
            tok.get_vocab_size(),
            penalty=0,
            reuse_prefix=True,
            length=meta.get("decode_limit", 32),
        )
        reply = tok.decode(tokens).strip()
    elif not variant and getattr(model, "pending", None) is not None:
        reply = tok.decode(model.pending.submit(c)).strip()
    else:
        reuse = bool(model.router and "questions" in model.router)
        tokens = model.generate(
            [4] if model.encoded_prompt else prompt,
            c,
            tok.get_vocab_size(),
            variant,
            0.85 if variant else 0,
            reuse_prefix=reuse,
        )
        reply = tok.decode(tokens).strip()
    if not reply or re.search(
        r"[\x00-\x08\x0b-\x1f]|https?://|<script|\b(?:kill|suicide|hate)\b",
        reply,
        re.IGNORECASE,
    ):
        raise HTTPException(422, "No safe output. Try another prompt.")
    if model.reply_tone:
        scores = predict_tone(model.reply_tone, reply)
    else:
        response_ids = torch.tensor([encode_message(model, tok, reply)])
        scores = model.emotion(model.encode(response_ids)).sigmoid()[0].tolist()
    return dict(
        **describe(scores),
        transition_id=current["step"],
        response=reply,
        routing=routing,
        source=tool.source if tool else "decoder",
        reference=tool.reference if tool else reading,
        subject=tool.subject if tool else subject,
        user_emotion=vector(u.sigmoid()[0].tolist()),
        state=current["affect"],
        action=action,
        model_version=meta["version"],
        transition=dict(
            id=current["step"], previous=previous, current=current, stimulus=stimulus
        ),
        tone=f.item(),
        policy=dict(zip(actions, policy_logits.softmax(-1)[0].tolist())),
        model_status="synthetic dialogue model"
        if model.encoded_prompt
        else "synthetic smoke model",
    ), h[0].tolist()
