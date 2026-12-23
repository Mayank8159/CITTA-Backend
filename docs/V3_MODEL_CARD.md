# CITTA Large V3 model card

**Stage — conversation tuning evaluated, release pending.** The 100M decoder reached step 3815 after 50,519 conversation targets. It failed all three factual questions and all three context recall checks. Keep this checkpoint out of production.

The intended research use is instruction following, conversation, grounded educational support and code or mathematical reasoning. The immediate pilot tests whether the existing model can resume on a separate corpus. It does not unlock conversational chat. It cannot establish broad Hindi competence or factual accuracy. English dominates the pilot. Hindi is highly fragmented and the multilingual data is narrowly procedural. General knowledge sources can be outdated or biased. The instruction mix is dominated by arithmetic. Review each source before scaling or redistribution. No raw user conversations or individual feedback enter the pipeline.

The model has a 512-token context. Output is limited by prompt length. Sampling can produce repetition, erroneous content or unsupported claims. Do not use this preview for decisions requiring an expert. Review unknown facts, high-stakes topics, refusal behavior and sensitive information before any release. The optional retrieval system displays licensed references independently. Calculations are deterministic. Cognitive and emotional signals are computational analogies. The auxiliary neural heads have not been independently validated.

[Architecture](V3_ARCHITECTURE.md) · [Data](V3_DATASETS.md) · [Evaluation](V3_EVALUATION.md) · [Deployment constraints](V3_DEPLOYMENT.md)
