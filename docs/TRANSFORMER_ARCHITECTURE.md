# TRANSFORMER ARCHITECTURE

Each head attends to earlier positions and itself using scaled dot products. Queries select keys and the resulting probabilities average values. A projection returns to model width. Each block adds residual connections around attention and a GELU network with 4× expansion. Right padding follows all scored positions and labels ignore zero. Generation reserves special IDs 0–4 and stops on EOS or 32 tokens. The embedding table may exceed the learned BPE vocabulary. Sampling masks unused IDs.

|Profile|Vocabulary|Width|Layers|Heads|Context|GRU total parameters|
|---|---:|---:|---:|---:|---:|---:|
|nano|1024|64|2|2|64|378071|
|small|4096|128|4|4|128|2025367|
|medium|8192|256|6|4|256|9212439|
|large|16384|512|8|8|512|42565911|

Counts include all cognitive heads. Only Nano was benchmarked.

```mermaid
flowchart LR
Tokens --> Embeddings --> Sum --> CausalAttention --> FeedForward --> Logits
Position --> Sum
CognitiveProjection --> Sum
```