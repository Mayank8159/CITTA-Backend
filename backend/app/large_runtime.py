"""CITTA Large dialogue selection, guarded decoding and transparent fallback."""

import hashlib
import json
import re
from dataclasses import dataclass

import torch

from .adaptive import cue
from .inference import cognitive, predict_user, respond
from .large import STYLES
from .library import MORE, title_key
from .model import actions, keys
from .reply_heads import describe, predict_tone, tokens

# Only accept the full request. Keywords in a question about another topic,
# a quotation, or a negated phrase must not trigger a coaching plan.
PREFIX = re.compile(
    r"^(?:please |(?:can|could|would) you (?:please )?|how (?:can|do|should) (?:i|we) |"
    r"(?:i (?:need|want|would like) (?:help (?:with )?|to )?|help me )|"
    r"(?:any |some )?(?:tips|advice|suggestions) (?:on|for|about) |about )+"
)
REQUESTS = {
    "interview": r"(?:(?:prep|preparing|prepare|get ready|practice) for )?(?:(?:an?|my|the|this|upcoming|first|next|job|work) )*interview(?: tomorrow| next week| tips| advice)?",
    "decision": r"(?:(?:make|making) (?:an? |this )?(?:tough |hard |big )?(?:choice|decision)|decid(?:e|ing)|choos(?:e|ing))(?: between (?:two |my )?(?:choices|options|jobs|offers))?",
    "starting": r"(?:stop |avoid |beat |overcome |quit |dealing with |keep )?(?:procrastinat(?:ing|ion)|putting (?:things|work|my work|tasks) off)|get started(?: on (?:my |a )?(?:work|task|project|homework))?",
    "friends": r"(?:mak(?:e|ing) (?:some )?(?:new )?friends|meet(?:ing)? (?:new )?people)(?: (?:in|at) (?:a new |my new )?(?:city|college|school|work|town|university))?",
    "listen": r"(?:just )?(?:listen(?: to me)?|talk(?: to (?:you|someone))?|vent)(?: for a (?:bit|minute|while))?|someone to (?:talk to|listen)",
    "feedback": r"(?:deal(?:ing)? with |handl(?:e|ing) |respond(?:ing)? to |tak(?:e|ing) )?(?:harsh |negative |constructive )?(?:feedback|criticism)(?: at work| on my work)?",
    "studygroup": r"(?:start|form|organize|organise|set up|join|create|run|starting|forming|setting up) (?:a |my )?(?:new )?study group",
    "email": r"(?:writ(?:e|ing)|draft(?:ing)?|start(?:ing)?|compos(?:e|ing)) (?:an? )?(?:work |formal |professional |polite |business )?(?:e mail|email)(?: (?:at|for) work)?",
    "boundaries": r"(?:politely )?(?:say(?:ing)? no|set(?:ting)? (?:healthy )?boundaries|(?:declin(?:e|ing)|turn(?:ing)? down) (?:a |an |the )?(?:request|invite|invitation))(?: politely| without being rude| at work)?",
    "hobby": r"(?:(?:suggest|recommend|find|choose|pick|start|try|take up|finding|choosing) )?(?:me )?(?:a |some )?(?:fun |new )?(?:hobby|hobbies)(?: ideas| to try)?",
    "sleepyday": r"(?:i(?: ve)? had|it was|it s been|it has been|today was|i m having) (?:a )?(?:really )?(?:rough|tough|hard|terrible|bad|awful|difficult|long) day(?: today)?",
    "goal": r"(?:set|reach|achieve|work towards|build|stick to|keep|create|start|form|building|setting) (?:my |a |some )?(?:new |good |healthy |realistic )?(?:habit|goal)s?",
}
DETAIL = MORE | {
    "give me an example",
    "for example",
    "another tip",
    "what next",
    "next step",
    "what should i do next",
    "any other advice",
    "can you give me an example",
}


@dataclass(frozen=True)
class Plan:
    topic: int
    style: str
    origin: str
    text: str

    @property
    def index(self):
        return 4 * self.topic + STYLES.index(self.style)


def style_request(message, subject, version):
    found = cue(message)
    if found and found[1] == "en" and found[2]:
        return found[2], "upbeat" if found[0] == "happy" else "gentle", "explicit"
    if not found and (
        marker := re.fullmatch(
            r"style/" + re.escape(version) + r"/(gentle|upbeat)", subject
        )
    ):
        return message, marker[1], "previous_turn"
    return message, "neutral", "default"


def choose(questions, message, recent, version):
    subject = recent.get("subject") or ""
    previous = re.fullmatch(r"large/" + re.escape(version) + r"/(\d{1,4})/0", subject)
    if (
        previous
        and int(previous[1]) < len(questions)
        and title_key(message).rstrip("?.!") in DETAIL
    ):
        return Plan(int(previous[1]), "detail", "topic_followup", "tell me more")
    if message.lstrip().startswith(('"', "'", "“", "‘", ">")) or len(message) > 240:
        return None
    text, style, origin = style_request(message, subject, version)
    words = " ".join(tokens(text))
    request = PREFIX.sub("", words.removesuffix(" please"))
    for index, (name, aliases) in enumerate(questions):
        if words in aliases or re.fullmatch(REQUESTS[name], request):
            return Plan(index, style, origin, words)
    return None


def decoded(model, tok, meta, plan, message, previous, hidden, recent, alpha):
    def encode(s):
        return [1] + tok.encode(s.lower()).ids[: model.limit - 2] + [4]

    detail = plan.style == "detail"
    memory = (
        encode(recent["description"][recent["question_length"] + 1 :])
        if detail
        else [0]
    )
    prior = [previous["affect"][k] for k in keys]
    condition, h, e, _, _, policy, f = model.step(
        torch.tensor([plan.index]),
        torch.tensor([encode(plan.text)]),
        torch.tensor([memory]),
        torch.tensor([prior], dtype=torch.float),
        torch.tensor([hidden if detail and hidden else [0.0] * 128]),
        alpha,
    )
    ids = model.generate(
        [4],
        condition,
        tok.get_vocab_size(),
        length=meta["decode_limit"],
        penalty=0,
        reuse_prefix=True,
    )
    # Reject a damaged or off-plan completion. The serving checkpoint has
    # digests, not a table of answers to substitute for a failed generation.
    if (
        hashlib.sha256(json.dumps(ids).encode("ascii")).hexdigest()
        != model.expected[plan.index]
    ):
        return None
    reply = tok.decode(ids).strip()
    medium, vocabulary, _ = model.compat
    stimulus = {"gentle": "failure", "upbeat": "success"}.get(plan.style, "neutral")
    action = actions[int(policy.argmax())]
    current = cognitive(e[0].tolist(), previous["step"] + 1, action, stimulus)
    return dict(
        **describe(predict_tone(model.reply_tone, reply)),
        transition_id=current["step"],
        response=reply,
        routing=dict(
            intent=model.questions[plan.topic][0],
            decision="context" if detail else "matched",
            style=plan.style,
            style_source=plan.origin,
            language="en",
        ),
        source="decoder",
        response_engine="large",
        reference=None,
        subject=f"large/{meta['version']}/{plan.topic}/{int(detail)}",
        user_emotion=predict_user(medium, vocabulary, message),
        state=current["affect"],
        action=action,
        model_version=meta["version"],
        transition=dict(
            id=current["step"], previous=previous, current=current, stimulus=stimulus
        ),
        tone=f.item(),
        policy=dict(zip(actions, policy.softmax(-1)[0].tolist())),
        model_status="experimental Large dialogue",
    ), h[0].tolist()


def respond_large(model, tok, meta, message, previous, hidden, records, alpha, variant):
    recent = next((r for r in records if r.get("kind") == "episodic"), {})
    if recent.get("step") != previous["step"]:
        recent = {}
    version = meta["version"]
    subject = recent.get("subject") or ""
    plan = choose(model.questions, message, recent, version)
    if plan:
        output = decoded(
            model, tok, meta, plan, message, previous, hidden, recent, alpha
        )
        if output:
            return output

    # Never reuse Large recurrent activations in the Medium decoder.
    result, h = respond(
        message,
        previous,
        [] if not recent or subject.startswith("large/") else hidden,
        records,
        alpha,
        variant,
        engine=model.compat,
    )
    result["response_engine"] = "medium_compatibility"
    result["model_version"] = version
    result["user_emotion"] = predict_user(model.compat[0], model.compat[1], message)
    if plan:
        result["large_generation_rejected"] = True
    query, style, origin = style_request(message, subject, version)
    allow_lookup = result["source"] == "clarification" or title_key(query).startswith(
        "look up "
    )
    if not allow_lookup and not subject.startswith("wiki/"):
        return result, h
    page = model.library.read(query, version, subject, brief=style == "gentle")
    if not page or not (allow_lookup or page.contextual):
        return result, h
    cite = page.citation
    intro = {
        "gentle": "Let's take it one sentence at a time.\n\n",
        "upbeat": "Here's a starting point for exploring this topic.\n\n",
        "neutral": "",
    }[style]
    text = intro + page.text
    action = "support" if style == "gentle" else "inform"
    credit = f"{cite['attribution']}, {cite['title']} ({cite['snapshot']}). {cite['url']} · CC BY-SA 3.0 {cite['license']}"
    result.update(
        **describe(predict_tone(model.reply_tone, text)),
        response=text + "\n\n" + credit,
        response_engine="offline_reference",
        action=action,
        source="reference",
        reference=cite["url"],
        citation=cite,
        subject=page.subject,
        routing=dict(
            intent="reference",
            decision="context" if page.contextual else "matched",
            language="en",
            style=style,
            style_source=origin,
        ),
        model_status="offline reference excerpt",
    )
    result["transition"]["current"]["action"] = action
    return result, h
