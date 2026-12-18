# MEMORY ENGINE

Working context includes the current state and recent turns. The server retains 24 turns per session, 60 memory items per owner and 200 ratings. Episodic entries contain the prompt and reply. POST /memory accepts semantic facts with title and description. Reset adds one reference fact. Ranking adds cosine similarity of binary word vectors, 0.1 divided by recency rank, and 0.04 times the prior intensity of the first tag. Even a weak match may be selected. Session episodes stay within the originating chat during generation. Owner-created facts are shared between that owner's sessions.

Removing a memory entry leaves conversation history and hidden state intact. Delete the session to clear associated history, ratings and episodes. The owner document rejects writes above 380000 UTF-8 bytes.

```mermaid
flowchart LR
Query --> OwnerFilter --> SessionFilter --> Rank --> TopRecord --> Encoder
```