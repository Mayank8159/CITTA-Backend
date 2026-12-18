# EMOTION ENGINE

The six coordinates in order are joy, sadness, anger, fear, curiosity and calmness. With persistence α, the new vector is α times the old vector plus (1−α) times a proposal. At α=1 the state stays fixed. A neutral preset approaches baseline for α below one. The scanner predicts independent sigmoid values for the message. The internal proposal also sees memory and prior hidden state. The separate tone head uses tanh.

Lab valence is (joy + calmness − sadness − anger − fear)/3. Arousal is (anger + fear + curiosity + 1 − calmness)/4. Custom inputs must specify all six bounded values.

```mermaid
flowchart LR
Preset --> Blend
LearnedProposal --> Blend
Previous --> Blend --> Affect --> History
```