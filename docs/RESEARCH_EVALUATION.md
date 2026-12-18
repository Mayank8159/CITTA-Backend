# RESEARCH EVALUATION

Results apply to the original synthetic run eb37561fef57bd24. At step 120 the last training minibatch token loss was 0.00788, validation loss 3.1132 and test loss 2.8257 with perplexity 16.87. Validation loss rose from 2.7798 at step 50. Regenerate the test with python -m training.cli evaluate. Pairings within each split supply prior context. The separate single-turn test in results/diagnostics.json matched 1 of 6 reference outputs. Its retokenized throughput was 232 tokens per second. Neural emotion macro-F1 was 0.233 compared with TF-IDF 0.276 at threshold 0.5 on synthetic intensity targets. See results/diagnostics.json for micro-F1, Brier score, precision and recall. Exact self retrieval and the 100 small multiplication problems are sanity tests for tools.

Run python -m training.cli joint --mode A --seed 17 and repeat for modes B, C, D and seeds 17 and 23. For D repeat with --cell RNN and --cell LSTM. Run python -m training.benchmark to collect the final step-120 rows. A zeros the conditioning projection input. B passes only affect. C passes all but the action. D passes the action too. Shared auxiliary heads still receive training signals in all modes. This controls decoder conditioning but does not isolate a completely independent language-only training baseline.

|Mode|Seed 17 validation loss|Seed 23 validation loss|
|---|---:|---:|
|A|3.195|3.247|
|B|3.218|3.244|
|C|3.099|3.257|
|D GRU|3.113|3.259|
|D RNN|3.248|3.058|
|D LSTM|3.375|2.973|

No consistent winner emerged. Changing affect and memory together altered logits by 0.061 on average in one probe. Meaningful improvements remain unproven. Local warm response median was 20.88 ms over 20 samples. Loading took 44 ms after Python imports. Resident process size was 238 MB. A single fixed decoder input took 1.874 ms in PyTorch, 3.030 ms with dynamic int8 and 0.595 ms in ONNX Runtime. Maximum absolute errors were 0.0954 and 0.00000191 respectively. The ONNX trace issued a shape warning. Retain PyTorch pending variable-length validation. See results/benchmarks.json. No Lambda latency was measured.