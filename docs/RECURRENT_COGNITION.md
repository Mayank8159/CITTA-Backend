# RECURRENT COGNITION

The GRU takes perception, predicted tone, affect, retrieved memory and a feedback scalar. Feedback defaults to zero. Recorded ratings are held for offline review. Training uses two-step windows with the preceding row as context. This is a synthetic pairing, with no guarantee of conversational continuity. A session holds current and prior hidden states for regeneration. A new session begins at zero. A phase label cycles with step modulo three.

```mermaid
flowchart LR
Arising --> Presence --> Dissolution --> Arising
Dissolution --> Trace
```