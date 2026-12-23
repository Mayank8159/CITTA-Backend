# V3 local preview API

From the backend root, run `.venv/Scripts/python.exe -m scripts.preview_v3`. It binds to 127.0.0.1:8013 and reads only CITTA_V3_TOKEN from the private frontend settings when the variable is absent. Use [the existing chat UI](http://127.0.0.1:3000/chat). See [frontend instructions](V3_FRONTEND.md) for the correct source branch. The server handles ordinary JSON, with no simulated streaming.

For a new setup, provide the same random secret of at least 32 characters to FastAPI and the Next.js server, and set CITTA_V3_URL on Next.js to the local API. Never expose the token through a public variable. The Next.js browser entry point is POST /api/v3. It verifies same-origin requests and signs a random browser identity. FastAPI rejects Origin headers, requires a Bearer credential and X-Citta-Client (64 lowercase hex characters) and derives an owner hash. Keep the preview loopback-only. JSON bodies are limited to 16 KiB, messages to 2,000 characters. Rate limits are per process. The public health check contains no weights or credentials.

| Route | Request and output |
| --- | --- |
| GET /health | Liveness |
| GET /v3/ready or /v3/capabilities | Actual modes and retrieval availability. A working preview can have ready=false while neural weights are unavailable. |
| GET /v3/model or /v3/training | Release metadata and numeric training metrics, or 503 |
| GET /v3/evaluation | Export's stage validation metrics, or 503. This does not measure conversational quality. |
| GET /v3/config | Sampling defaults |
| POST and GET /v3/sessions | Create with an empty JSON object or list caller sessions |
| GET and DELETE /v3/sessions/{id} | Inspect and erase a session |
| POST /v3/chat | session_id, message, optional mode, language, max_new_tokens, temperature, top_k, top_p, repetition_penalty, seed and persistence |
| POST /v3/complete | Same envelope, forced completion mode |
| POST /v3/regenerate | session_id and latest response_id. Replaces the last turn with new sampling randomness. Greedy and retrieval answers can repeat. |
| POST /v3/feedback | session_id, response_id and rating of 1 or -1, stored separately and never trained on |
| POST /v3/search | message and optional title filter |
| POST /v3/emotions and /v3/simulate | Message cue estimates, or signal, prior, persistence and steps |

The local session database keeps up to 16 turns plus 480 characters of extracts from older questions. Each owner can create 50 conversations. A database operation purges sessions idle for 24 hours. Deleting a conversation cascades to ratings. No cross-session personal memory is enabled. The database is local plaintext. Keep it out of version control. The previous topic can select a subsequent paragraph. This is limited continuity, not general pronoun understanding. Sentiment, arousal and simulated state are heuristic quantities, never calibrated confidence or evidence of subjective experience.

## Evidence and weights

Build the optional index once with `python -m scripts.index_v3` from the checked local reference. The full database contains 1,838,315 passages from 241,759 pages and occupies 470,065,152 bytes. The optional `--compact` switch keeps lead passages only. Set CITTA_V3_INDEX to the compact SQLite path to use it. Short definitions, inflections and uncommon-word spelling corrections can select passages outside introductions, which compact mode may miss. The local 2023-11-01 snapshot is subject to attribution and share-alike. Preserve the title, article URL, snapshot, contributor credit, licence and passage. Excerpts may normalize whitespace and expand approximate dates. A related title does not guarantee entailment.

For neural testing, configure CITTA_V3_EXPORT to the private candidate folder and CITTA_V3_SHA256 to an independently trusted model digest. Restart after changes. Never use a V2 export as V3. A V3 candidate permits raw completion. Set CITTA_V3_REVIEWED_SHA256 only after supervised dialogue evaluation and release review. CITTA_V3_GROUNDED_SHA256 is a separate additional review gate. Retrieved text is untrusted, never executed, and the grounded path accepts only supported extractive output. Generated commands cannot invoke tools. Failure to generate does not trigger another provider. Cue estimates can suggest tone, never replace facts. No general safety certification, automatic long-term memory, or hidden web search is provided.
