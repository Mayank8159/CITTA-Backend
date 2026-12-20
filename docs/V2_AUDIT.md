# CITTA Large V2 pre-change audit • 20 December 2026

## Evidence and architecture

Backend 0e70b48, clean at inspection. GitHub [frontend main](https://github.com/Mayank8159/CITTA/commit/fda99d2f2288e4b93d6e328d1ee41b115960498f) and local feature/medium-v15-chat 27d5298 have zero tree differences. Reviewed the file inventories, parsed Python sources, scanned all 36 frontend source files and three tests and traced critical paths. This is a system review, not line-by-line certification.

* Next 16, React 19, Zustand and TypeScript. Chat passes through same-origin /api/citta, a server-held bearer token and signed session cookies. Preserve step checks, variants, regeneration, feedback, trace, delete and loss recovery. The proxy filters sessions, strips readiness fields and forwards only the latest simulation sample. Browser, proxy and Lambda budgets are 28, 25 and 24 seconds. Never expose owner-wide storage through a shared frontend token.
* Mind Lab advances preset signals with persistence and playback. Emotion Lab shares this state, accepts custom vectors and plots valence/arousal. Learning Lab compares illustrative fixed/adaptive rewards. Memory Explorer searches browser conversations. Aggregate cards describe form, feeling, perception, formations and integration. Architecture drawers are conceptual. Particle sphere, ensō and plots illustrate state. No independent twelve-link dependency graph or evidence of subjective experience.
* FastAPI main.py authenticates stateful requests using storage.owner. Document stores revision-checked JSON in SQLite or DynamoDB, capped at 380 KB. Inference lazily loads hashed exports. model.py combines learned positions, causal attention, GELU, layer normalization and GRU state. Large adds plan and affect conditioning. large_runtime checks generated IDs against approved completions. Medium routes through topic composition, Indic, adaptive heads, facts, lessons, calculator and Small fallback. library.py uses title/facet matching and short attributed excerpts. Current limitations include narrow retrieval, brittle matching, shared-token isolation and storage growth.
* Training includes cli/corpus, synthetic curricula, continuation, rollout tests, Indic and Medium export, adaptive and regression suites. large_train uses a seeded curriculum, token loss and affect targets. large_index verifies a pinned 156,885,218-byte Parquet file then uses DuckDB to build a separate SQLite file. large_export bundles compatibility data. Existing evaluations include developer-tuned phrases.

## Verified before edits

| Check | Observed |
|---|---|
| python -m pytest -q backend/tests | 195 passed, one Small staging-only skip, Mangum event-loop deprecation warning, 29.79 s |
| npm --prefix ../CITTA test | 5 passed. Browser and deployed tests excluded |
| Large core | 42,581,271 weight elements, eight decoder QKV matrices, width 512, eight heads and context 512 in code. 16,384 slots, 1,183 tokenizer entries |
| Full export | 55,293,514 serialized tensor elements including compatibility data and tone head. Conservative storage count includes nonparameter tensors. model.pt 221,886,495 bytes, digest prefix 1928ea42d9947a0e |
| Epochs | latest.pt history length 44, manifest final loss 0.074216 on curriculum. History checked without retraining |
| Simple English Wikipedia | SQL count 241,787, 268,328,960 bytes, 2023-11-01, first 5,000 characters per article |
| Medium v15 | active and medium-v15 SHA-256 match baa38725e7dc197c… and their recorded digests. 9,212,439 core elements |
| Fresh training.large_eval | 133 turns with joy/sadness/anger/fear/curiosity/calmness fields. 48/48 authored generations, 12/12 topic style changes (gentle, neutral, upbeat), 18/18 reference checks, 3/3 follow-ups, 10/10 Medium parity. Median 176.8 ms for single Large sessions incl. creation/deletion. Six clarifications on eight challenge prompts. No blind generalization estimate |

Reproduce with `python -m training.large_eval runs/large-v1-candidate --out runs/new-audit.json`. Original replay in runs/audit-v2-baseline-20261220.json. No required legacy files missing. Found runs/large-core/{core.pt,latest.pt,manifest.json,tokenizer.json}, runs/large-v1-candidate/{model.pt,manifest.json,sha256,tokenizer.json,articles.sqlite}, Medium and active exports and datasets/raw/simple-20231101.parquet. No V2 weights, tokenizer, benchmark, curated instruction data or connected Colab kernel at baseline. These ignored assets will be absent in a fresh clone.

## Dependencies, design and feasibility

Windows, Intel Iris Xe, 12 logical processors, 16.85 GB RAM, 36.47 GB free disk at check. Python 3.13.1, torch 2.16.0+cpu, no CUDA, tokenizers 0.22.2, NumPy 2.5.5, SymPy 1.14, FastAPI 0.168.3, Pydantic 2.14.4, Mangum 0.22, ONNX 1.24, ORT 1.32, SQLite FTS5. The venv lacks pip. Import/test results establish local compatibility only. Most dependencies float. Use Colab's matched torch/CUDA pair and isolate optional dependencies.

The final override requires exactly 100,000,000 meaningful parameters. The original 768-wide design with eight biased outputs gave 88,105,736 at FFN 2048. The superseded 95,183,624 experiment is isolated in runs/large-v2-wiki-smoke. No old initialization, optimizer or experiment is resumed into the final architecture. See [the exact derivation](CITTA_STUDY_BOOK.md).

Estimated raw FP32 400 MB, FP16 200 MB, ideal INT8 100 MB. AdamW weights and moments use roughly 1.2 GB per checkpoint, gradients another 400 MB. Allow ~6 GB Drive for two recent, distinct best, in-flight write and export plus data headroom. 100M uint16 IDs need 200 MB before metadata. Training activation, allocator and optimizer peaks require measurement. FLOPs ≈ 6P per token excluding attention overhead. Hours = tokens / measured tokens/s / 3600. No GPU time estimate from CPU. [Colab Free](https://research.google.com/colaboratory/faq.html) has variable limits. Benchmark batch 4 × 512 × 8, halve on OOM. Evaluate at 100K, 1M, 10M, 50M, 100M, 250M, 500M and optionally 1B and 2B. No unattended reconnects.

## Roadmap and release conditions

1. Keep this baseline and byte-identical legacy exports.
2. Test parameter arithmetic, causality, cache parity, masks and combined limits.
3. Build resumable notebooks and measure local costs. Require actual free GPU results before scaling.
4. Stream bounded licensed English subsets, strip metadata, screen, deduplicate, quarantine evaluation text, split before fitting byte BPE and compare Unigram. Read a bounded Wikipedia subset for V2 and leave the V1 retrieval file immutable. Record source hashes and counts. Defer unverified licences and synthetic model output.
5. Validate Large V2 updates and interrupted resume on an isolated path.
6. Start Large only on measured hardware after reviewing cost, stability and held-out loss.
7. Curate instruction, affect, evidence, tool and safety records with masked prompts. Validate losses and replay older tasks to guard forgetting.
8. Route intent and affect through consent-scoped memory, lexical evidence and bounded computation. Validate citations and abstain on conflict. Keep philosophical simulations deterministic and separate.
9. Compare legacy and ablated V2 on frozen held-out questions. Require human quality checks.
10. Preserve proxy and UI. Expose versioned opt-in research features without switching the default.
11. Existing SAM HTTP API → on-demand Lambda container → Mangum fits the Python handler and dependencies. Keep DynamoDB revision checks, separate indexes and private artifacts. Dockerfile.lambda copies only active files and cannot serve Large wiki as-is. Measure cold/warm latency, concurrency and memory before rollout. See [Lambda quotas](https://docs.aws.amazon.com/lambda/latest/dg/gettingstarted-limits.html). citta checked FREE, ap-southeast-2. No live resource changes. Storage, requests, compute and logs can cost money.
12. Version each candidate, retain rollback and prohibit automatic promotion or learning from chat.
