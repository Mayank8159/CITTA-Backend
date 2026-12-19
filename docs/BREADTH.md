# Small multi-topic conversations

**Keep Nano live.** Small candidate `a0813e6b4614677c` is a local experiment. It handles two named subjects and four new programming topics. Two of eight additional programming questions still failed, and this export has not been staged.

## What changed

The sixth classifier uses 1,012 training examples, 36 intent labels and 142,020 parameters. It adds 153 distinct questions to the [fifth classifier](MEANING.md). The new examples include unfamiliar wording for earlier subjects and unrelated meanings of programming terms. The 16 instructional subjects are a subset of the intent labels.

The classifier recognizes individual subjects. Supported two-subject requests use explicit conversation rules and [authored teaching material](../training/breadth_data.py) packaged in the model export. These responses have source `lesson`. Single-subject questions on the original 12 topics still use the neural decoder. Its weights are unchanged. The model can present two definitions and handle follow-ups. This test does not measure open-ended synthesis or code execution.

For example, ask "Explain variables and loops", then "The second one", "Give me an example", and "What about the other one?" The assistant should return to variables. See the [API behavior](API_CONTRACT.md#two-subjects-in-the-local-v6-candidate).

## Evaluation

The [first candidate](results/breadth.json) completed only three of eight standalone programming conversations. A second round added phrasing variation after eight more questions were reserved. The [final comparison](results/breadth-final.json) uses local HTTP sessions and fixed expected answers. Tests check that the 40 opening, pair and unrelated prompts are absent from classifier training after normalization. Example requests and selection phrases repeat across scenarios. The evaluator shares the lesson text with the export, so exact matches check routing and delivery. They provide no independent assessment of the lesson content.

| Complete scenarios | Parent | Selected candidate |
| --- | ---: | ---: |
| Existing subjects with different wording | 7/8 | 8/8 |
| Initial programming questions | 0/8 | 8/8 |
| Additional programming questions | 0/8 | 6/8 |
| Five-turn topic pairs | 0/8 | 8/8 |
| Unrelated prompts rejected or clarified | 8/8 | 8/8 |

The two remaining misses involved repeated function calls and the role of variables when writing code. A request about calling a function repeatedly also needs a more specific answer than a general definition. Future evaluations should grade whether each reply addresses the question directly.

## Earlier conversations

All [six-turn](results/broad-six.json), [eight-turn](results/broad-transfer.json) and [twelve-turn](results/broad-long.json) scenarios passed. The [original readiness set](results/broad-original.json) scored 35/36 replies, missing a redirect about getting distracted while reading. The [natural](results/broad-natural.json), [blind](results/broad-blind.json), [reserved](results/broad-reserved.json) and [paraphrase](results/broad-paraphrases.json) sets each scored 36/36. These earlier results are regression checks. The [eight corrections](results/broad-repairs.json), [four clarifications](results/broad-recovery.json) and [ordered examples](results/broad-diversity.json) also passed.

## Local load test

All 432 chat requests returned valid responses in the [loopback benchmark](results/broad-http.json). The same-step race produced one successful write and one HTTP 409. Startup through readiness took 14.23 seconds. With four clients, throughput reached 13.31 chats per second, the 95th percentile was 598 ms and peak sampled server memory was 253.1 MiB. The [earlier run](SMALL_READINESS.md) recorded about 225 ms at the same concurrency. Machine load was uncontrolled, so repeat with a matched baseline before attributing the slowdown to this candidate. This benchmark exercises existing conversations using SQLite. It does not measure cloud latency or traffic dominated by new lessons.

## Reproduce

Use a fresh output folder and the previous candidate. The exporter refuses to overwrite an existing directory.

~~~powershell
python -m training.relevance --breadth --base runs/meaning/small --out runs/breadth-v2/small
python -m training.breadth_eval runs/meaning/small runs/breadth-v2/small --out runs/breadth.json
python -m training.http_load runs/breadth-v2/small --out runs/breadth-http.json
$env:CITTA_MODEL="runs/breadth-v2/small"
python -m pytest backend -q
~~~
