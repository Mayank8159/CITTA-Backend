# CITTA Large V2
## A practical study of a 100-million-parameter language model

Read alongside the [audit](V2_AUDIT.md), [data ledger](DATASET_MANIFEST.md) and [training runbook](V2_COLAB.md). Measurements below include local checks and a synthetic Google Colab benchmark. No final V2 language quality has been established.

### 1. What the model learns

A neuron maps numbers to a weighted sum and often applies a nonlinear function. A layer combines many neurons. A parameter is a learned scalar. For example, a matrix with 800 rows and 800 columns has 640,000 weights. Activations depend on an input and disappear when its computation ends. The optimizer also holds numbers, but they govern learning and are absent from an inference export.

A tokenizer first changes text into integer IDs. An embedding is a lookup table with one learned row per ID. The table starts randomly. Repeated prediction errors gradually move rows so that useful features are easier for later layers to read. The last hidden vector is compared with these same rows to score possible next tokens. Weight tying saves 13,107,200 coefficients.

```text
UTF-8 → byte BPE → IDs → shared embedding
                               ↓
          ┌────────── 13 decoder blocks ──────────┐
          │ RMSNorm → causal attention → add skip │
          │ RMSNorm → gated MLP        → add skip │
          └────────────────────┬──────────────────┘
                               ↓
                         final RMSNorm
                 ┌─────────────┴────────────┐
             token scores          prompt summary
                                     ↓     ↓     ↓
                                   affect ratings evidence
```

Byte BPE begins with a reversible representation of 256 bytes and merges frequent neighbors. Unigram chooses a segmentation using piece likelihoods. Both candidates received a byte alphabet so uncommon symbols remain expressible. On the bounded validation sample, BPE produced 106.92 tokens per document, 4.178 bytes per token and used 24.38% of 16,384 vocabulary entries. Unigram produced 137.08, 3.259 and 24.09% of 13,090 respectively. Both saw zero unknown IDs. These numbers support BPE for this sample. A future tokenizer needs another evaluation on more code, science, conversation and Pāli. Replacing an existing tokenizer would change the meaning of every embedding row.

### 2. Attention and the exact budget

For each token, linear projections produce queries Q, keys K and values V. Attention computes

$$A=\operatorname{softmax}(QK^T/\sqrt{80}+M)V.$$

The causal mask M excludes future keys. Padding masks exclude blank input. A continuation token sees its entire cached prefix and itself. RoPE rotates every adjacent pair of query/key coordinates by angle position × frequency. Inner products then depend on relative displacement. RoPE adds no trained positions. The code accepts contexts 512 through 2,048. Longer context must still be trained and evaluated.

Grouped-query attention shares a key and value head among five query heads. Ten queries of width 80 use two key/value heads, reducing the cached width to 160. For one 512-token sequence the FP16 KV cache needs 2 × 13 × 512 × 160 × 2 = 4,259,840 bytes. Attention temporarily expands groups for portable scaled dot-product kernels. The cache does not hold this expansion. An optimized kernel may improve throughput on supported devices.

RMSNorm maps a vector to its learned coordinate scales times the vector divided by the square root of mean square plus epsilon. It stabilizes magnitudes. A residual adds the input back to the layer’s change. SwiGLU computes a gate with SiLU, multiplies it by another projection elementwise and projects the product back to the model width. This is why its feed-forward cost is 3df.

[Shape search](../scripts/v2_shapes.py) enumerates sizes using integers only. At fixed vocabulary it found two exact configurations in its chosen grid. Width 800, ten query heads, two KV heads, 13 layers and f = 2,144 give smaller KV storage than the other match with four KV heads. No accuracy advantage is claimed.

| Learned part | Calculation | Parameters |
|---|---:|---:|
| Tied embedding | 16,384 × 800 | 13,107,200 |
| Q, K, V and output per layer | 2 × 800² + 2 × 800 × 160 | 1,536,000 |
| Gated feed-forward per layer | 3 × 800 × 2,144 | 5,145,600 |
| RMS scales per layer | 2 × 800 | 1,600 |
| All 13 layers | 13 × 6,683,200 | 86,881,600 |
| Final RMS scales | 800 | 800 |
| Wording, two ratings, evidence | (8 + 2 + 3) × 800 | 10,400 |
| **Total** | **13,107,200 + 86,881,600 + 800 + 10,400** | **100,000,000** |

There are no unused padding parameters. The three heads read the final prompt token. Eight logits classify wording, two estimate intensity and signed sentiment, and three classify evidence as supported, contradicted or insufficient. Ratings have no curated supervision yet. A meaningful output is still unreliable until it has been trained and measured.

```python
import torch
from backend.app.v2_model import LARGE_V2, Decoder, budget
with torch.device("meta"):
    model = Decoder(LARGE_V2)
assert budget(model) == LARGE_V2.count() == 100_000_000
```

### 3. How one update works

Forward propagation computes logits for each position. Softmax maps them to probabilities. Cross-entropy averages the negative natural logarithm of the probability assigned to each correct next token. If probability is 0.25 the loss is about 1.386 and the corresponding perplexity is 4. Backpropagation applies the chain rule to obtain the gradient of loss with respect to each weight. Gradient descent subtracts a learning-rate-scaled gradient. AdamW maintains moving averages of gradients and their squares, corrects early bias and separately shrinks weights by decay. The schedule warms up over ten updates and then follows a cosine curve in processed targets. Clipping caps the global gradient norm at 1.

Mixed precision lets selected operations use smaller representations. FP16 scaling protects small gradients. Gradients are unscaled before clipping. Accumulation processes several microbatches before changing weights. At 4 × 512 × 8, one full update includes 16,384 targets. The 100K milestone needs six full updates and 1,696 more targets. This is a software test with very few updates. Activation checkpointing discards selected intermediate values and recomputes them during backpropagation. It saves memory at the cost of additional compute.

Pretraining predicts the next token across packed documents separated by EOS. Instruction tuning masks prompt targets and learns the answer. The training loop adds a weighted task loss for valid affect, scalar-rating or evidence labels. Use held-out data to choose the weight. Retrieval examples require a cited passage or an explicit absence of evidence. Tool examples pair verified input and output, without calling a model API or evaluating executable strings. Domain and safety stages start from a preceding best model. Evaluate held-out general tasks after each intervention to detect forgetting.

### 4. Intelligence beyond the weights

The hybrid route evaluates cues, optional short context, deterministic tools, authorized notes and evidence. The local FTS5 table indexes overlapping chunks. BM25 selects candidates based on match frequency, rarity and document length. A second pass computes TF-IDF cosine over the candidate set. The score combines query coverage, cosine similarity and reciprocal rank with weights 0.65, 0.25 and 0.10. The 0.7 threshold is a heuristic. A verified digest confirms the excerpt’s bytes, not its truth. Differing numeric lists trigger a cautious response. Wikipedia uses the original title/facet reader and contributor attribution. Ambiguous or unsupported requests can end in clarification.

Arithmetic uses a bounded grammar and rational arithmetic. SymPy receives constructed objects for powers, never executable user strings. Statistics, elementary functions, dates and units have explicit grammars. For example, 5 km × 1,000 m/km gives 5,000 m. A structured calculation is independently testable even while neural generation is weak.

The browser passes bounded recent context. Notes require explicit consent and expire on access. SQLite or DynamoDB stores revision-checked notes under a hashed owner. A digest is not encryption. Document storage stays separate. The cue tracker decays previous emotion scores and chooses gentle, neutral or upbeat wording. Quoted speech, sarcasm and indirect feelings remain difficult. The current cue score is neither a diagnosis nor a calibrated measure.

### 5. Buddhist concepts and simulation

These are simplified reading aids. Traditions vary. See the [Stanford overview](https://plato.stanford.edu/entries/abhidharma/), [dependent origination](https://suttacentral.net/sn12.20) and [nonself](https://suttacentral.net/sn22.59). References for reading are separate from training permissions. No simulation is evidence of subjective experience or neuroscience.

Let s be input, p the previous state, r persistence, x = rp + (1−r)s and e = |p−s|/2. Signals range from −1 to 1. The next step takes p = x. With p = 1, s = −1 and r = 0.5, x progresses through 0, −0.5 and −0.75.

| Concept | Traditional meaning, briefly | Implemented analogy |
|---|---|---|
| Citta | Mind or moment of mind | Changing x |
| Vedanā | Pleasant, painful or neutral feeling | Threshold x at ±0.1 |
| Saññā | Recognition or perception | Classify the sign of s |
| Saṅkhāra | Conditioned formations and volitional tendencies | Carried contribution rp |
| Viññāṇa | Consciousness conditioned by an object and faculty | Integrated signal (x+s)/2 |
| Paṭiccasamuppāda | Phenomena arise dependent on conditions | Directed edges from prior and stimulus through state to response |
| Anicca | Impermanence | Change x−p |
| Dukkha | Unsatisfactoriness or suffering | Mismatch e, a narrow mathematical analogy |
| Anattā | Absence of a permanent independent self | Pair of replaceable contributions [rp,(1−r)s] |
| Sati | Mindful recollection and attention | Monitor e above 0.4 |
| Karuṇā | Compassion toward suffering | Support weight max(0,−x) |
| Mettā | Goodwill or loving-kindness | Select respectful or supportive policy |
| Upekkhā | Equanimity | Regulated response x/(1+e) |

The dependency graph is a simplified feedback system. It does not reconstruct the canonical twelve links. The existing interactive mind and learning labs remain intact.

### 6. What was measured

On the local CPU, two synthetic training steps with a verified restart ran at 105.74 and 103.66 targets/s. The second sampled process RSS was 2,048,897,024 bytes. Its checkpoint was 1,200,021,431 bytes. At that latter rate 100K would take roughly 16 minutes of updates alone. This is a short CPU extrapolation. Hardware availability, thermal state and configuration can change it substantially. The [Colab T4 benchmark](results/large-v2-t4-benchmark.json) processed 49,152 synthetic targets in three optimizer steps with the full 100M model. It measured 9,908.89 targets/s, 1.653 s per step, 2.08 GiB peak PyTorch allocations, 98% utilization in one sample and a 1,200,025,077-byte checkpoint. The GPU reported 14.56 GiB total. At that rate, 100K real targets would require about 10.1 seconds of updates plus validation, checkpoint writes and Drive synchronization. The subsequent [100K pretraining smoke test](results/large-v2-100k.json) finished seven optimizer updates on the T4. Update throughput was 12,275 targets/s and peak allocated GPU memory was 2.08 GiB. Last-step training loss was 8.082. On the first 4,096 validation targets the loss was 8.279 and perplexity 3,938.93. The notebook reported a verified 1,201,164,341-byte checkpoint. Reloading step 7 and evaluating all 23,634 validation targets gave loss 8.08847 and perplexity 3,256.70. The difference from the 4,096-target sample reflects coverage. Both runs used the same weights. These results establish that training and checkpointing ran. General language quality and sustained throughput remain unmeasured.

A separate random-weight inference probe used a 32-token prefix, 16 continuations and three CPU threads. FP32 weights took 400,023,608 bytes and generated 18.94 tokens/s. Dynamic INT8 linear layers left tied embeddings floating, occupied 139,448,616 bytes and generated 10.32 tokens/s. The two measurements shared a process, so RSS does not establish independent peak memory. Quantization changes logits. The current PyTorch dynamic quantization API warns of deprecation. Use FP32 by default. [Fixed-window ONNX](../scripts/v2_onnx.py) used 400,330,050 bytes, loaded in 1.90 s and ran a warm 32-token forward in 53.3 ms with two ORT threads. Both outputs matched PyTorch within absolute and relative tolerance 0.0001 on this single input. No arbitrary-length ONNX or cloud latency claim follows.

The eight hand-authored [routing checks](../training/v2_evaluate.py) passed 3/8 without retrieval or tools, 5/8 with retrieval, 6/8 with tools and 8/8 with both. The same script checked six explicit cue words and three simulation relationships. These were deterministic checks without neural text generation. Never compare them directly with V1’s different 133-turn replay. Independent V1/V2 comparisons, emotion F1, calibrated citation correctness, hallucination, conversational coherence and the named external benchmarks remain pending. Compute precision = TP/(TP+FP), recall = TP/(TP+FN), and F1 = 2PR/(P+R) per class. For factuality, separately count unsupported claims and abstentions so silence cannot earn a high score by itself.

Lambda cold starts include loading software and weights. Warm calls can reuse one validated instance. The [runbook](V2_COLAB.md) describes artifact pinning and the separate local path. A successful adapter test establishes event compatibility only. Live deployment requires measured latency, concurrency, cost and privacy checks.
