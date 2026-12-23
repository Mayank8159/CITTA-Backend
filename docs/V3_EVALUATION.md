# Evaluation protocol and initial results

## Conversation tuning at step 3815

The T4 run completed all 50,519 conversation targets and reached 50,688,553 cumulative targets. The notebook verified the saved checkpoint with SHA-256 `5dd8aa0fb026e3cad8c63ec1aef6ba466ea5b99d167c9bdcaaf527df0bb86bd2`. Loss on 2,239 conversation validation targets fell from 3.8051 to 3.7416. Frozen V2 loss was 3.0536.

Both step 3753 and step 3815 scored 0/6 on the fixed development probes. The decoder still failed to identify the Buddha or define impermanence with either spelling. It failed to recall the orange kite in English, Hindi and Hinglish. These results describe raw generation only. See the private report in `runs/v3/evaluation/step-3815-notebook.json`.

## Instruction tuning at step 3753

The run reached 50,638,034 cumulative targets. Instruction validation loss fell from 5.0892 to 3.2481. Frozen V2 loss rose by 0.0983 relative to V2.

Local CPU evaluation verified SHA-256 `5cad2a13a8186f9ae55bddff3635ff5487e2c33bd1b6e9cc6a7095effef1d481`. The raw decoder failed all three factual probes. The Buddha response stopped for repetition. Both spellings of impermanence produced unrelated text about sound. Hindi and Hinglish prompts also produced unrelated English answers. These results do not measure the hybrid API. The private report is in `runs/v3/evaluation/step-3753-local.json`.

## Colab pretraining pilot at step 3058

The checkpoint with SHA-256 `9e3caa14b4fb38d250acf95c8acdeff6fb0c063f7f37cebcc2fad30128d30a82` reached 50,016,384 cumulative targets. Validation loss on the same 7,466 targets rose from 2.097138 to 2.097453. Final perplexity was 8.1454.

Greedy generation without retrieval produced an unrelated hospital fragment for “who was buddha” and a single period for both “what is imperamance” and “what is impermanence”. The six standard samples included two repetition stops and one empty answer. These probes tested the raw decoder independently of the hybrid API. Retain this baseline for comparison after instruction tuning.

The held-out file [v3.jsonl](../evaluation/conversations/v3.jsonl) contains 642 unique scenarios, 372 multi-turn scenarios and 1,031 user turns across 22 categories. The 40 requested examples and two reported failures are included. The generator checked normalized messages and contiguous eight-word windows against the twelve prepared V3 arrays. No match was found. This cannot rule out semantic overlap or prior V2 exposure. Many examples share question forms. The suite is a development regression set. Use a new, untouched human-reviewed test for any generalization claim.

Run `python -m scripts.build_v3_conversations` to screen and regenerate. Run `python -m scripts.benchmark_v3 --output runs/v3/benchmarks/new-review` from the root. Choose a new output directory on each run. This uses the V2 hybrid route with private documents and local wiki disabled as on the existing service, and V3 with local evidence when available. It compares the same prompts and session boundaries under different retrieval configurations. It does not isolate the effect of neural weights.

| Measurement | V2 local hybrid | V3 local preview |
| --- | ---: | ---: |
| Exact arithmetic answers | 21 / 21 | 21 / 21 |
| Calculator turns | 21 | 21 |
| Retrieved turns | 0 | 127 |
| Generic clarification turns | 984 | 0 |
| Explicitly unavailable turns | 0 | 882 |
| Other turns | 26 | 1 |
| Turns repeating a four-word span | 0 | 2 |
| Median local route time excluding HTTP and persistence | 0.10 ms | 2.01 ms |
| Instruction following, hallucination, context, factual and multilingual quality | N/A | N/A |

**882 unavailable turns are unanswered.** A different label does not represent an accuracy improvement. The preview is not yet broadly conversational. The factual regressions were checked in a browser. Review remaining citations and false positives manually. The [aggregate](../evaluation/reports/preview.json) excludes conversations.

For manual review, open `runs/v3/benchmarks/checked/review.csv` locally. Each record includes the turn, system, output, source, references and blank review fields. Score relevance, factual correctness, instruction adherence, follow-up coherence, language, completeness, citations and coding on a 0/1 scale with blank for inapplicable. Mark hallucinations separately. Use independent reviewers, adjudicate conflicts, report denominators by category, inspect uncertainty and repeated content, and never execute generated code without isolation. Keep the sheet private. Feedback is excluded from training. No external judge is used.

## Neural baseline

The command `python -m scripts.benchmark_v3 --cpu runs/checkpoint-backups/v2-step-000000003054.pt --output runs/v3/benchmarks/new-cpu` uses the original checkpoint for inference only. The [local CPU record](../evaluation/reports/v2-cpu.json) uses two threads, six greedy prompts and 32-token caps. FP32 produced 25.03 warm tokens/s and dynamic INT8 22.83. All six decoded outputs matched. RSS samples peaked at 1.49 GB during FP32 including loading and 0.82 GB during the in-process conversion and INT8 run. These are sequential process measurements, not isolated memory comparisons. Dynamic quantization raised a PyTorch deprecation warning. Keep FP32 as the reference. No new V3 latency or quality was measured. The pretraining validation of 2.96583 and perplexity of 19.41081 applies to V2 only.

Repeat the CPU command on the actual V3 training snapshot. The Colab evaluation action records prompt probes and the trainer evaluates the identical V2 retention split. For promotion require a verified export, no serious privacy or safety failures, manual factual and conversation review, multilingual and arithmetic retention, and acceptable latency. Six matching strings alone cannot qualify quantization. Test BF16, FP16, weight-only INT8, INT4, compilation and ONNX separately where supported before considering a change. Full conversational and grounding evaluations remain pending.
