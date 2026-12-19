# Small reasoning and concurrency

**Keep Nano live.** Candidate `28bd04fdf5104229` improved on the previous programming evaluation and handled the new calculation and conditional examples locally. Concurrency results cover a single local server. No production rollout or managed load test was performed.

## Reasoning checks

The [programming classifier](../training/programming.py) adds [44 examples](../training/scale_data.py) to the previous 1,108, retaining the existing answer material, subject classifier and decoder weights. Percentage calculations and linear equations use exact fractions. A successful number can be reused on the next turn. The integer tracer now follows if, elif and else branches using one comparison at a time. These tools have bounded syntax. See the [API examples](API_CONTRACT.md#percentage-calculations-equations-and-conditional-tracing).

| [New local API scenarios](results/scale-eval.json) | Parent | Candidate | [After routing checks](results/scale-recheck.json) |
| --- | ---: | ---: | ---: |
| Programming question and matching example | 10/12 | 12/12 | 12/12 |
| Unrelated prompts rejected or clarified | 5/6 | 5/6 | 6/6 |
| Complete calculation scenarios | 0/6 | 6/6 | 6/6 |
| Conditional traces | 0/6 | 6/6 | 6/6 |

The [new programming prompts](../training/scale_cases.py) were written before fitting. They use familiar topics and compare answers to stored lesson wording. The phone-plan question initially triggered project planning advice. A context check corrected that case. The last column is a development retest. The [previous programming review](PROGRAMMING.md) informed training. Its [retest](results/scale-programming.json) improved from 8/12 to 12/12 on the previously fresh questions.

The [first breadth run](results/scale-breadth-first.json) confused repeating instructions with calling a function. The revised selector requires evidence of a function call. The [breadth retest](results/scale-breadth.json) passed eight topic pairs and 12/16 standalone programming dialogues under the original exact-text check. The remaining four gave more specific variable or function answers than the generic definitions in that scoring key. The failures remain in the report.

All 48 [six-turn](results/scale-six.json), [eight-turn](results/scale-transfer.json) and [twelve-turn](results/scale-long.json) dialogues passed. The [original evaluation](results/scale-original.json) still missed one redirect. The [natural](results/scale-natural.json), [blind](results/scale-blind.json), [reserved](results/scale-reserved.json) and [paraphrase](results/scale-paraphrases.json) suites each matched 36/36 replies. See also [corrections](results/scale-repairs.json), [clarifications](results/scale-recovery.json) and [repeated examples](results/scale-diversity.json).

## Local concurrency

The [decoder queue](../backend/app/batching.py) groups up to four waiting requests for greedy generation. It runs a single request immediately when the queue is empty. Conditions, repetition penalties and stopping decisions are separate for each row. Sampled regeneration bypasses the queue. Only the new candidate opts in. Set `CITTA_BATCH=0` to disable grouping.

One Uvicorn process with SQLite and one Torch thread handled 144 chats per client count at one, two and four concurrent clients per run. The table shows the four-client measurements. Each run checked 288 concurrent replies against the single-client text and verified that two writes to the same step returned one success and one conflict.

| Run order | Chats/s | 95th percentile |
| --- | ---: | ---: |
| [Batching on](results/scale-on.json) | 28.12 | 245 ms |
| [Batching off](results/scale-off.json) | 23.70 | 274 ms |
| [Batching off again](results/scale-off-repeat.json) | 25.21 | 257 ms |
| [Batching on again](results/scale-on-repeat.json) | 30.03 | 222 ms |

Throughput rose by about 19% in each four-client comparison against the same candidate with grouping disabled. At two clients the throughput benefit was negligible and tail latency increased. The [first parent run](results/scale-parent.json) reached 53 chats/s and its [repeat](results/scale-parent-repeat.json) reached 25.2. Host load varied substantially. These results support another controlled trial before promotion. The traffic used existing dialogue scripts. Real programming traffic remains untested.

## Reproduce locally

Use a new output directory and run the HTTP measurements sequentially.

~~~powershell
python -m training.programming --scale --base runs/reason-v2/small --out runs/scale/small
$env:CITTA_THREADS="1"
python -m training.scale_eval runs/reason-v2/small runs/scale/small --out runs/comparison.json
python -m training.reason_eval runs/scale/small --out runs/programming-check.json
python -m training.breadth_eval runs/scale/small --out runs/breadth-check.json
$env:CITTA_MODEL="runs/scale/small"
python -m pytest backend -q
$env:CITTA_BATCH="1"
python -m training.http_load runs/scale/small --out runs/grouped.json
$env:CITTA_BATCH="0"
python -m training.http_load runs/scale/small --out runs/ungrouped.json
~~~
