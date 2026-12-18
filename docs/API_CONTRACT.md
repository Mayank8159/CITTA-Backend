# API quick reference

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
