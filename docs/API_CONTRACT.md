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
