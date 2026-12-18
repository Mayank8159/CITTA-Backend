# CITTA ARCHITECTURE

The application loads the verified model once per worker. The six state components are a 64-value perception, a signed tone, six affect intensities, a 64-value memory code, four action probabilities and a 128-value hidden vector. The policy choice and continuous features shift every decoder input. The lab uses separate deterministic transitions.

```mermaid
flowchart LR
Client --> FastAPI --> Engine --> Decoder
FastAPI --> SQLite
FastAPI --> DynamoDB
```