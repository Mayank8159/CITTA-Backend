# CITTA V3 private pilot data

## Knowledge branch, first million additional targets

The private compiler uses the same pinned Simple English Wikipedia snapshot as V2. Attribution belongs to Simple English Wikipedia contributors. The local manifest at `runs/v3-knowledge-51m/pretraining/manifest.json` records the source revision, article IDs in paragraph order, article URL pattern, licence link and modifications. Preserve those credits and CC BY-SA terms with adapted material. Keep the package private.

V2 indexed only the first 5,000 characters. This branch drops that prefix and the first remaining line, excludes the original V2 split pages and rejects exact V2 training document token matches. Some source articles were also represented by earlier paragraphs in V2. It screens against held-out data and development prompts, normalizes paragraphs, removes duplicate boundary signatures and splits by page. These checks do not exclude semantic overlap or guarantee factual accuracy. The English snapshot dates from 2023.

| Split | Pages | Paragraphs | Available targets |
| --- | ---: | ---: | ---: |
| Training | 1,780 | 11,326 | 1,000,143 |
| Validation | 40 | 124 | 12,023 |
| Test | 46 | 134 | 12,036 |

## Conversation continuation from step 3753

Run `python -m scripts.build_v3_dialogue` from the project root with the original private pilot shards. This writes a separate conversation shard under `runs/v3-dialogue` and embeds it in `runs/CITTA_V3_Conversation_3753.ipynb`. Keep the notebook private. Use a fresh free Colab GPU with at least 1.4 GB of Drive space and the verified instruction checkpoint. The notebook pins the parent checksum, trains for one pass, verifies the saved snapshot and runs evaluation. It does not deploy weights.

The continuation combines the original 423 training examples with 36 original synthetic dialogues across 12 topics in English, Hindi and Hinglish. Each dialogue supplies a first-answer example and a follow-up example. Only the final answer and end marker are supervised in each example. The additional 72 rows contribute 2,641 of 50,519 targets. The original 21 validation and 15 test examples remain unchanged. These English splits cannot establish multilingual quality.

The source is `configs/v3/dialogue_seed.txt`. The builder screens added turns against the held-out questions, regression scenarios and the three chat stages' validation and test turns for normalized exact matches and eight-word overlaps. Related concepts can still overlap. The seed examples cover everyday science, compassion, speech, mindfulness, context recall and missing details. They do not constitute broad factual training. Compare the fixed six development probes in `training/v3/dialogue_probes.py` against the local baseline in `runs/v3/evaluation/dialogue-3753.json`. The three recall probes supply a fixed assistant acknowledgement to isolate use of the earlier message.

The pilot reuses bounded training sources already present on this machine. No chat logs or user answers are included. The forty evaluation questions and four regression queries in `configs/v3/heldout.txt` are exclusions only. Do not publish the private bundle or the underlying samples.

| Stage | Train / validation / test examples | Training targets | Intended use |
| --- | --- | ---: | --- |
| Pretraining | 551 / 29 / 20 | 138,285 | Check numerical continuity with new TinyStories documents |
| Instruction | 5,553 / 302 / 296 | 621,650 | Single-turn OpenAssistant and GSM8K |
| Conversation | 423 / 21 / 15 | 47,878 | Two-turn OpenAssistant threads |
| Multilingual | 501 / 18 / 21 | 11,709 | English, Hindi and Hinglish arithmetic language switches |

## Acquisition and use decisions

* [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) is GPT-3.5/4 synthetic fiction. [CDLA Sharing 1.0](https://cdla.dev/sharing-1-0/) permits computational use including commercial research. Redistribution of data carries sharing, provenance and notice obligations. Only complete stories from the tail of the prior 128 MiB training sample are considered. The compiler excludes exact packed document matches against all three V2 splits. Do not infer general knowledge from a story pilot.
* [OpenAssistant OASST1](https://huggingface.co/datasets/OpenAssistant/oasst1) declares [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0), allowing commercial use and redistribution subject to licence, attribution, NOTICE where supplied and modification notices. Use only the cached English training file. The query requires positive review, low toxicity, rank-zero answers, no model name, and no synthetic or deleted flag. User contributions can still contain sensitive information, third-party text and factual errors. Inspect before broad use.
* [GSM8K](https://github.com/openai/grade-school-math) uses the [MIT license](https://github.com/openai/grade-school-math/blob/master/LICENSE). Commercial use is permitted. Preserve copyright and licence when sharing substantial portions. Use human-written training solutions only and remove calculator annotations. The official test is reserved. The 6,151 instruction examples across splits include 4,648 math examples. This imbalance warrants a separate retention and dialogue evaluation before further scaling.
* Original procedural bilingual turn pairs in `training/v3/build_data.py` use integer calculations with 180 expression groups. Group all language variants together. These examples train a narrow switch in response language and do not demonstrate general translation, casual conversation or multilingual competence. Project rights apply.

No additional corpus is cleared for training. [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) needs source-level rights checks. [Cosmopedia](https://huggingface.co/datasets/HuggingFaceTB/cosmopedia), [UltraChat](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) and [OpenOrca](https://huggingface.co/datasets/Open-Orca/OpenOrca) need provenance and generator-term review. [Dolly](https://huggingface.co/datasets/databricks/databricks-dolly-15k) and [Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia), including Hindi and Simple English, need attribution, share-alike and prior overlap accounting. [FLAN](https://github.com/google-research/FLAN) needs task-by-task clearance. [IndicCorp](https://huggingface.co/datasets/ai4bharat/IndicCorpV2), parallel translations and Hinglish chat require source, commercial and privacy review. Other educational, mathematics and programming collections must pass per-source checks, especially repository-level code permissions and evaluation contamination. These are review leads, not licensed inputs. See [the V2 inventory](DATASET_MANIFEST.md).

## Reproduction and safeguards

Run `python -m training.v3.build_data` in a fresh private workspace with the existing `datasets/raw` files, V2 50M arrays and tokenizer. Use DuckDB 1.4.3, Hugging Face tokenizers 0.22.2 and NumPy. Pilot consumers do not need DuckDB. Output directories refuse overwrite. Each stage contains checked memory-mapped arrays and a manifest with SHA-256 content revisions, date, licence, counts, and hashes. Preserve source files if reproducing. A new compilation changes the processing date. To stage a reviewed replacement, place its named folder in the explicit data root. Invalid shards stop loading.

The compiler streams Parquet and JSONL, reads a bounded story slice, strips common HTML and damaged characters, applies NFC, screens patterns for spam, profanity, contact data and credentials, and groups by content, dialogue tree or expression ID. English selection uses source metadata and a basic script heuristic. Prompt deduplication uses normalized exact keys and a first-20/last-10 word signature. Held-out exclusion checks normalized whole turns and overlapping eight-word spans. These controls cannot rule out all personal data, paraphrases, code leakage or benchmark contamination. Individual pilot shards fit in memory during compilation. Larger scale needs additional independently cleared shards and cross-shard checks.

Packed pretraining uses BOS and EOS boundaries. SFT uses independent 513-row records with token ID, target flag and reserved label. Only the last assistant turn and EOS are scored. Previous turns condition generation. Length quartiles are interleaved. The shared template uses role strings encoded by existing BPE, with no vocabulary change. A prompt over budget loses older turns first. An oversized current question is rejected.

The tokenizer audit in `runs/v3-data/tokenizer-audit.json` covers 11 probes, with per-sample characters per token, token count, prompt cost, vocabulary coverage and unknown rate. All probes round-tripped. The single Hindi example required 8 tokens per word versus approximately 1.14 in English. The sample is too small for population estimates. Keep existing IDs for checkpoint compatibility.
