# Small readiness review

**Keep Nano live.** Small 3a4c07f31a835d9d handled concurrent local requests, but unfamiliar wording exposed gaps in topic recognition and follow-ups. No model weights or serving behavior changed during this evaluation.

## New wording

The [frozen suite](../training/blind_cases.py) uses 12 familiar subjects with new wording and 12 unrelated questions. The overlap test compares normalized prompts against the training generators and both earlier readiness suites. One reused opening was replaced before final scoring. These are locally authored synthetic prompts. They measure performance on paraphrases and are not an independent human review.

| Check | [Final result](results/small-blind.json) |
| --- | ---: |
| Opening | 8/12 |
| Follow-up | 5/12 |
| Redirect | 9/12 |
| All three replies exact | 3/12 |
| Unrelated questions rejected | 10/12 |
| Existing arithmetic controls | 12/12 |

The 22/36 dialogue score uses exact reference answers. A missed opening can leave a follow-up without a subject. Guitar amplifier feedback triggered a rating explanation, and a question on a chess opening triggered generic study advice. Prioritize broader paraphrases, recovery after unclear openings and unrelated uses of familiar words. Keep evaluation prompts out of training and reserve fresh questions for the next review.

## Local HTTP traffic

[First run](results/small-http.json) and [repeat](results/small-http-repeat.json) used one Uvicorn process, SQLite, independent authenticated clients and 12 scripted sessions per concurrency level. Each session ran 12 sequential turns. All 864 measured chats returned successful HTTP responses with nonempty text, the expected model version and the next step. Content accuracy is measured separately.

| Clients | Chats/s across runs | Median ms | 95th percentile ms | Highest sampled RSS MiB |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 37.46–38.02 | 25.37–25.70 | 40.15–41.48 | 251.2 |
| 2 | 31.78–33.66 | 56.36–56.38 | 108.74–112.08 | 249.3 |
| 4 | 30.56–31.17 | 125.36–125.78 | 223.01–224.93 | 253.2 |

Startup through readiness took 5.19–5.22 seconds. Throughput includes session creation and deletion. Latency measures chat requests only. Memory was sampled after each chat. The repeat also raced two writes at the same step, observed HTTP 200 and 409, then advanced to step two. Higher concurrency reduced throughput. These short loopback tests exclude managed storage, public network latency and sustained traffic.

## Reproduce

Run from the repository root with the local training dependencies and Small export available.

~~~powershell
python -m training.readiness runs/natural/small --blind --out runs/blind.json
python -m training.http_load runs/natural/small --out runs/http.json
python -m pytest backend -q
~~~
