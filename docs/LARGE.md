# CITTA Large v1 experiment

Large is available locally in `runs/large-v1-candidate`. Medium v15 remains the selected release. The model weights and the article index stay outside Git.

## Try it locally

Activate the Python environment from the [backend setup](../README.md#run-locally). With the local package present, use a new PowerShell window so the selection ends when the window closes.

```powershell
$env:CITTA_MODEL = "runs/large-v1-candidate"
$env:CITTA_TABLE = ""
$env:CITTA_DB = "runs/large-local.sqlite"
$env:CITTA_TOKENS = python -c "import secrets; print(secrets.token_urlsafe(32))"
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Check [readiness](http://127.0.0.1:8000/ready) for `generation=large-v1`, then use the [chat instructions](../README.md#try-a-conversation). Try each row in a fresh session.

| First message | Next message | Expected behavior |
| --- | --- | --- |
| I'm nervous | Help me prepare for an interview | Gentle advice with one manageable step |
| I'm excited. Help me prepare for an interview | Give me an example | Upbeat opening followed by a concrete example |
| What is a quokka? | Where does it live? | Two attributed passages from the same article |
| I'm worried. What is a pulsar? | Go on | A short opening and the next sentence from the article |
| A train travels 60 km in 40 minutes. What is the average speed? | Multiply that by two | A unit conversion and an arithmetic follow-up using the numeric result |

## What the API does

Every chat turn exposes six estimates for the user's wording, the simulated internal state, and the wording of the reply. These signals can disagree. The user estimates come from the same head as `POST /emotions/predict`. Explicit statements of mood and a one-turn memory guide the style. The system cannot reliably infer unstated feelings or diagnose a person's mental state.

The additional `response_engine` field distinguishes three paths.

- `large` uses a new Transformer trained locally from random weights. A bounded English matcher selects a topic. The model generates tokens using the prompt, a shared topic embedding and the recurrent state. A different simulated emotional input can change the policy and the generated wording even with the same topic and prompt. Follow-ups use the preceding answer and recurrent state. Serving checks generated token IDs against the expected digest for that plan. A failed check falls back with `large_generation_rejected=true`. This limits the new decoder to 48 authored completions across 12 topics. Regeneration is deterministic on these plans.
- `medium_compatibility` preserves the [Medium v15](MEDIUM.md) stack, including its existing Small fallback, tools, English, Hindi and Hinglish conversations. Large also enables a bounded distance-and-time calculation for average speed. The `source` field distinguishes tools, clarifications and generated replies.
- `offline_reference` returns a short passage with `source=reference`, a `reference` link and a structured `citation`. Try “Look up” followed by a title to request an article explicitly. The lookup handles exact titles, some plurals, and selected questions about birthplace, birth date, habitat, diet, location and use. A gentle cue shortens the first passage. The introductory wording is separate from the excerpt. The article ID and next sentence position are scoped to the current session, step and model version.

### Training and evidence

The new core has 42,581,271 parameters, eight layers, eight attention heads, width 512, a 512-token context and 16,384 vocabulary slots. The tokenizer learned 1,183 tokens from the small synthetic curriculum. The core count excludes the bundled Medium stack and the auxiliary reply-tone head. The CPU run stopped at epoch 44 after three consecutive epochs of exact teacher-forced predictions. A separate resume test advanced a copy through epoch 45. Export fits the action head on varied prior states and the reply-tone head on 130 synthetic cue examples.

The [local API evaluation](results/large-v1.json) checked 133 turns using disposable sessions. These are developer checks. The topic patterns and some labels were refined during development. For example, the Jane Austen check accepts both “novelist” and “writer”.

| Check | Result |
| --- | --- |
| Independent generation of authored replies | 48/48 |
| Topics with different wording, affect and reply scores across three styles | 12/12 |
| Additional phrasings of known topics | 12/12 |
| Selected title and keyword checks | 18/18 |
| Reference follow-up conversations | 3/3 |
| Matching Medium source, reply text and reply emotion on existing conversations | 10/10 |
| Six emotion fields within range on every checked turn | 133/133 |

Six of eight broader prompts received clarification. The two routed answers used the speed calculator and a previous lesson on Jainism and Buddhism. Creative writing, open-ended comparisons, complex personal situations and multi-step general reasoning remain significant gaps. The model has no evidence of general GPT-level performance. The next training priority is broader original dialogue and instruction data with separate held-out tasks, followed by evaluation of less constrained generation before any production change.

### Reference data and attribution

The [Wikimedia dataset card](https://huggingface.co/datasets/wikimedia/wikipedia) describes the Simple English Wikipedia snapshot dated 1 November 2023. The local SQLite index contains the first 5,000 characters of each of 241,787 entries. Text is retrieved at inference and was excluded from training. The package records the source URL, revision, file hashes, sizes, date and license. A lookup can fail on ambiguous titles, abbreviations, article formatting or missing evidence. Matching a keyword does not verify a claim. The dated collection can contain mistakes, outdated information and sensitive material.

Preserve the article URL, snapshot date, credit to Simple English Wikipedia contributors and [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) link when displaying or sharing excerpts. The local reader selects sentences and normalizes whitespace. Display the returned text as plain text. The index has no runtime network dependency.

## Rebuild

Use fresh output directories. The commands below assume the repository Python environment, CPU PyTorch and the pinned [Medium v15 export](MEDIUM.md#reproduce-v15). The original training run uses seed 115 and three CPU threads. DuckDB is used only to build the reference index.

```powershell
python -m training.large_train --out runs/large-core --epochs 55
New-Item -ItemType Directory -Force -Path datasets/raw | Out-Null
$url = python -c "from training.large_index import URL; print(URL)"
curl.exe --location --fail --output datasets/raw/simple-20231101.parquet $url
python -m pip install --only-binary=:all: --target runs/large-tools duckdb==1.4.4
$env:PYTHONPATH = "runs/large-tools"
python -m training.large_index --input datasets/raw/simple-20231101.parquet --out runs/large-reference
python -m training.large_export --core runs/large-core --medium runs/medium-v15 --library runs/large-reference --out runs/large-v1-candidate
python -m training.large_eval runs/large-v1-candidate --out runs/large-eval.json
```

After an interrupted training run use `python -m training.large_train --out runs/large-core --resume --epochs 55`. Resume requires a saved `latest.pt`, the original tokenizer, the same curriculum and the original batch size. Checkpoints include optimizer and random generator state. Export verifies the Medium model digest, both tokenizers, the core, the training history and the local index. The served package occupies about 490 MB. Reserve additional disk space for the reference download, build outputs and resumable optimizer state.
