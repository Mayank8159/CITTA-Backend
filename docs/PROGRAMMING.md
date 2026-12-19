# Small programming questions and inference performance

**Keep Nano live.** Small `35527c5e4aec362b` is a local candidate. It handled the two programming questions missed in the [previous review](BREADTH.md) and all six integer traces. It still missed four fresh programming questions. At four concurrent clients it processed fewer chats per second than the previous local candidate.

## Programming behavior

The [training command](../training/programming.py) keeps the existing decoder and subject classifier. A separate classifier learns six programming distinctions from 96 authored prompts, including unrelated examples, and uses the 1,012 parent prompts as negative examples. It has 30,429 parameters. The selected answer and one follow-up example are authored material. The [trace tool](../backend/app/trace.py) calculates intermediate integer values from a restricted syntax tree. It never runs supplied Python code.

| Local API evaluation | Result |
| --- | ---: |
| Two previously missed questions with follow-up examples | 2/2 |
| Development questions with follow-up examples | 12/12 |
| New questions with follow-up examples | 8/12 |
| New unrelated requests rejected or clarified on first evaluation | 5/6 |
| Integer traces with expected output | 6/6 |

The [first evaluation of new prompts](results/reason-eval.json) followed two training runs. It measures classification, a keyword in each answer and selection of a distinct example for that question. It does not measure open-ended programming ability. One question about vehicle range produced a Python explanation. A subsequent guard asks for clarification when programming context is missing. The [recheck](results/reason-recheck.json) passed all six unrelated controls. The four misses concerned repeated calls, naming or storing values, and the stop argument of range.

The [earlier breadth evaluator](results/reason-breadth.json) still scores 6/8 on its additional programming questions because it requires the original generic definition and example. The two new specific replies use different wording. Both appear under the previous group in the question report. All eight topic pairs passed.

All [six-turn](results/reason-six.json), [eight-turn](results/reason-transfer.json) and [twelve-turn](results/reason-long.json) conversations passed. The [original suite](results/reason-original.json) scored 35/36 replies. The [natural](results/reason-natural.json), [blind](results/reason-blind.json), [reserved](results/reason-reserved.json) and [paraphrase](results/reason-paraphrases.json) suites scored 36/36 each. See also [corrections](results/reason-repairs.json), [clarifications](results/reason-recovery.json) and [ordered examples](results/reason-diversity.json).

## Decoder and HTTP performance

The greedy decoder reuses each layer's attention keys and values within one generation. It rebuilds the prefix when the window shifts. Sampling and training use the existing path. The [paired CPU probe](results/reason-prefix.json) ran on the parent weights with two Torch threads and alternated execution order. Across 48 pairs all generated token sequences matched. Median generation time fell from 93.10 to 81.68 ms, about 12%. This measures the decoder alone.

Each loopback HTTP run used one Uvicorn process, SQLite and 144 chat requests per concurrency level. All requests passed the response and transition checks. Simultaneous writes to one step produced HTTP 200 and 409 as expected.

| Configuration | One client p95 | Two clients p95 | Four clients p95 | Four clients chats/s |
| --- | ---: | ---: | ---: | ---: |
| [Parent, two threads](results/reason-baseline.json) | 188 ms | 312 ms | 583 ms | 15.34 |
| [Candidate, two threads](results/reason-final-http.json) | 157 ms | 259 ms | 660 ms | 11.76 |
| [Candidate, one thread](results/reason-single.json) | 155 ms | 276 ms | 530 ms | 12.97 |

The default remains two threads. The one-thread run improved four-client tail latency but fell short of parent throughput. An [earlier experiment](results/reason-http.json) serialized decoding and used the first question classifier. It is excluded from the comparison. Host load was uncontrolled, and traffic used the existing twelve-turn suite. The candidate has not been tested in managed infrastructure.

## Reproduce locally

Use a new output directory. The classifier export requires the previous local checkpoint. Run benchmarks sequentially.

~~~powershell
python -m training.programming --base runs/breadth-v2/small --out runs/reason-v2/small
python -m training.reason_eval runs/reason-v2/small --out runs/questions.json
python -m training.breadth_eval runs/reason-v2/small --out runs/programming-breadth.json
$env:CITTA_THREADS="2"
python -m training.prefix_profile runs/breadth-v2/small --out runs/prefix.json
python -m training.http_load runs/breadth-v2/small --out runs/parent-http.json
python -m training.http_load runs/reason-v2/small --out runs/candidate-http.json
$env:CITTA_THREADS="1"
python -m training.http_load runs/reason-v2/small --out runs/candidate-single.json
$env:CITTA_MODEL="runs/reason-v2/small"
python -m pytest backend -q
~~~
