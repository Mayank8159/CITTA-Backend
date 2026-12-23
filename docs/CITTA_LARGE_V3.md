# CITTA Large V3 implementation record

The local preview is [on the chat page](http://127.0.0.1:3000/chat). Select **CITTA Large V3** and **Hybrid Assistant**. The original V2 service can still issue its original fallback. No production deployment or AWS mutation was performed.

Start the GPU pilot by opening the **private** `runs/CITTA_V3_00_Master_Control.ipynb` in VS Code Insiders. Select a free Google Colab GPU, **Run All** with the defaults and permit your own Drive mount. Verify at least 1.4 GB free first. The last V2 ledger estimated 411 MB remaining. Current quota is unknown. Make space without deleting any original checkpoints. The pilot targets 50,016,384 cumulative training targets in its own V3 tree. Use the [Colab guide](V3_COLAB_GUIDE.md) for restart, verification and later stages.

## Deliverables

| # | Work | Status and evidence |
| --- | --- | --- |
| 1–2 | V2 audit, V3 technical design | Verified locally in [architecture](V3_ARCHITECTURE.md). 512-token continuation retained. Longer context awaits evaluation. |
| 3 | Source | Implemented locally in the backend and adjacent Next.js project. See inventory below. |
| 4–5 | Eleven Colab notebooks and private master | Generated and checked locally for clean cells, syntax, payload integrity and CPU guard. Awaiting execution on Colab. |
| 6 | Drive checkpoint system | Implemented and tested with local temporary storage. Real Drive disconnection and OOM tests pending. |
| 7–8 | Dataset pipeline and licensing | Twelve private pilot shards validated. [Data report](V3_DATASETS.md) lists restricted or deferred sources. No blanket licence clearance. |
| 9–12 | Pretraining, instruction, conversation and multilingual tuning | Implemented with local tensor checks. Awaiting Colab training in stage order. Pilot corpora only. Larger milestones require additional audited shards and schedule review. |
| 13 | Decoding | Tested locally using synthetic stopping tests and V2 inference. V3 generation awaits training. |
| 14–16 | Hybrid routing, retrieval and bounded memory | Local API and browser tests passed. Neural chat and grounding await separate reviews. No cross-session personal memory. |
| 17–18 | Evaluation and comparison | [Local results](V3_EVALUATION.md) cover 642 scenarios and CPU probes. Neural comparison and human evaluation pending. |
| 19 | Research dashboard | Implemented and tested locally. Awaiting real V3 metrics. |
| 20–21 | API and frontend | [API](V3_API.md) and [frontend](V3_FRONTEND.md) verified locally, including authentication and mobile UI. Public site unchanged. |
| 22 | Quantization and export | CPU FP32/INT8 comparison tested on V2. V3 export and quality review pending. |
| 23–25 | Deployment readiness, compute and costs | [Training](V3_TRAINING.md) and [deployment](V3_DEPLOYMENT.md). Only V2 measurements available. Durable storage, production evaluation and deployment approval pending. |
| 26 | Tests | 47 Python checks passed including V2 regression, data, CPU guard, misconfiguration, interrupted publication, masked cursor replay, stopping, auth, sessions, input bounds and retrieval. Ruff passed. Mypy passed on selected modules. uv checked 73 packages. Frontend checks documented separately. No real Colab fault experiment has run. |
| 27–30 | Documentation, limits, inventory and startup | This record and [model card](V3_MODEL_CARD.md). No V3 neural training was run locally or remotely. |

## Inventory

* `backend/app/v3_{api,generation,hybrid,inference,memory,retrieval}.py` and `scripts/{preview_v3,index_v3}.py` implement local serving and the private FTS index.
* `training/v3/{checkpoint,train,recovery,data,build_data,inference}.py`, `configs/v3/`, `scripts/build_v3_notebooks.py`, and `notebooks/CITTA_V3_00…10` implement Colab controls, training, data and export. The private master under runs embeds a 3.2 MB package. Never publish that copy.
* `scripts/{benchmark_v3,build_v3_conversations}.py`, `evaluation/conversations/v3.jsonl`, `evaluation/reports/` and `tests/v3/` contain evaluation and checks.
* `infrastructure/v3/` contains the local candidate image, readiness and rollback plan. The backend ignore file protects private artifacts. The V2 deployment exclusion list remains in effect.
* `docs/V3_*.md` and this file document the project. In the adjacent frontend the implementation lives on `feature/medium-v15-chat`. The working checkout changed to main during development. Keep that checkout intact. A V3-only recovery patch is stored in `runs/v3/frontend.patch`. See the frontend report for the file list. The preview requires the V2-compatible frontend base.

## Remaining engineering decisions

Run a controlled pretraining pilot, compare retention and review assistant-token quality before considering more training. Do not extrapolate a 2B-token run from this small data package. Further scale requires mixed-domain, conversational and multilingual coverage, independent data audits and enough Drive capacity for previous, latest, best and milestone snapshots. Keep full-parameter training as the baseline. Consider adapter training only if measured memory or retention makes it necessary. Defer preference optimization until supervised behavior is stable. Do not enable the chat or grounding digest gates solely because a loss decreased.
