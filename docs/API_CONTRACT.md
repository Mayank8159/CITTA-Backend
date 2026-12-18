# API quick reference

Tool responses use source values calculator, knowledge, memory or clarification. Decoder replies retain decoder. The optional reference is the NASA page for a knowledge answer or the record ID for a matched note. A planet subject supports a next-turn question such as “Which planet comes after it?” in the same session. Each request still updates the cognitive state. On a tool response the policy field is the model prediction and the action field reflects the tool decision.

The calculator accepts parentheses, signed numbers, exact decimal fractions, words zero through twenty and four basic operators. It limits input length, token count and intermediate sizes. It never executes user code. The knowledge module encodes [planet order and classification](https://science.nasa.gov/solar-system/planets/) and a [solar wind explanation](https://science.nasa.gov/heliophysics/focus-areas/heliosphere/) from NASA. Its limited grammar does not perform live web searches.

To test note recall, POST /memory with title “Orchid meeting”, description “Room 43” and tags ["venue"]. Send “Recall my Orchid appointment location” through /chat. A close tie requests another keyword. Retrieved notes are user-provided text. Deleting the original note does not erase previously generated chat history.

See /openapi.json for request types. Session, memory, feedback and simulation calls require an Authorization header containing Bearer followed by the private token. Only the public origin belongs in CITTA_ORIGINS. The origin for the existing site is https://citta-rose.vercel.app without a trailing slash.

1. POST /sessions with an empty JSON object and retain the returned id.
2. POST /chat with the body below, replacing SESSION_ID.

```json
{"session_id":"SESSION_ID","message":"hello","previous_state":{"step":0},"variant":0,"persistence":0.65}
```

3. Read response, response_id, transition_id, model_version, user_emotion, state, action and transition. Use transition.current.step as the next previous_state.step. The server owns the state.
4. POST /chat/regenerate with the latest message, the original previous step and an incremented variant. On conflict, reload GET /sessions/{id}.
5. POST /feedback with session_id, response_id and rating set to up or down. DELETE /sessions/{id} removes that session and associated records.

Use the same token for the lifetime of the session. Never embed it in a public client build.

Chat replies include an optional routing object with intent and decision. Decisions include matched, clarification, unsupported and context. Calculator responses and older checkpoints return null. The decision describes the input sent to the decoder. It is neither a factual confidence score nor a guarantee about generated text.
## Returning to a previous topic

With a routed model, send two distinct supported subjects in one session, then ask "Can we go back to the previous topic?" A resolved return has routing.decision set to context and routing.intent set to the earlier topic. The model generates a new answer. This does not retrieve a verbatim transcript.

Session turns now include an optional intent label in episodic memory. The resolver skips short follow-ups and duplicate subjects. Tools, unsupported requests and legacy turns without labels stop the search. A recognized return with insufficient history routes to clarification. Clearing memory removes this history. User-created notes cannot seed topic returns.
## Clarification and short recaps

In local routed builds, a supported choice such as "Explain memory or attention" returns source `clarification` and ordered intent IDs in `routing.choices`. In the same session, "the latter" selects attention. An ordinal selection applies only to the most recent retained session turn. User-created notes cannot supply options.

"What were we discussing before this?" looks for a previous distinct supported topic. A successful reply uses source `recap` and offers to return to that topic. "Yes please" accepts the most recent offer. This feature summarizes the classified topic only. It does not quote earlier messages. A missing reference prompts clarification. Memory records may now include `choices` and `offered_topic`.
