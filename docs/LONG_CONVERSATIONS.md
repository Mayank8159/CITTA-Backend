# Long conversations and deployment readiness

**Decision: retain Nano on the live endpoint.** Small `3a4c07f31a835d9d` passed the local packaging and handler checks. It still produced off-topic replies in four of twelve scripted conversations. Small has not been exercised against managed Lambda or DynamoDB.

## Dialogue behavior

The conversation now tracks the order of recognized subjects using existing session memory. It resolves explicit corrections and can identify the first five topics or a topic adjacent to an unambiguous named subject. An incomplete timeline prompts clarification. Small also excludes the retrieved previous answer on a named topic switch while preserving recurrent state. See [examples and retention limits](API_CONTRACT.md#longer-conversations).

The [scenarios](../training/long_dialogue.py) rotate 12 familiar topics through 12 turns per conversation. They include a correction, two arithmetic requests, a new subject and three questions about earlier topics. Neural replies require exact reference text. Recall checks require the right intent and recap source. Arithmetic checks require a calculator result. These synthetic tests combine deterministic tools with decoder generation.

| Small check | [Baseline](results/long-before.json) | [With topic history](results/long-after.json) | [Final local code](results/long-final.json) |
| --- | ---: | ---: | ---: |
| Openings | 12/12 | 12/12 | 12/12 |
| Detail requests | 20/36 | 31/36 | 32/36 |
| Topic switches | 20/24 | 20/24 | 23/24 |
| Explicit corrections | 1/12 | 12/12 | 12/12 |
| Arithmetic | 24/24 | 24/24 | 24/24 |
| Ordered recall | 0/36 | 36/36 | 36/36 |
| Complete conversations | 0/12 | 5/12 | 8/12 |

The final run matched 139 of 144 checks. A switch to feedback led to a reply about learning. Four detail requests drew examples from other subjects. Additional regression results include [140 of 144 standard replies](results/long-six-turn.json) and [34 of 36 conversational replies](results/long-natural.json). These cases were used during development and do not provide an independent production accuracy estimate.

## Deployment checks

The Sydney project reported an active Free plan and CloudFormation CREATE_COMPLETE. The existing Nano service returned healthy, ready with version `8476fd2108e61616`, and HTTP 401 for anonymous session access. The SAM template passed lint. These read-only checks describe the existing deployment.

A separate [Small container probe](results/long-container.json) ran the Lambda handler locally with API Gateway v2 events, a read-only filesystem, no network, a writable temporary directory, one inference thread and a 1,024 MiB memory limit. It used SQLite. Startup through readiness took 4.699 seconds and peak process RSS was about 284 MiB. The probe checked authentication, model identity, cross-session isolation, recall past the 24-turn display window, automatic memory eviction and manual clearing. These local measurements exclude managed Lambda initialization, API Gateway and network storage latency.

The [image checker](../infrastructure/check_image.py) creates a temporary build context containing only serving code, dependencies and the selected four inference files. It does not replace runs/active, publish an image or modify the stack. The regular deployment still targets runs/active. Before promotion, verify a staged candidate with DynamoDB conditional writes, managed cold starts and a rollback check under the approved plan.

## Reproduce locally

Use the [natural-language exports](NATURAL_LANGUAGE.md) and a running Docker engine. The image check needs a Linux AMD64 build environment.

```powershell
python -m pytest backend -q
python -m training.long_dialogue runs/natural/small --out runs/long-final.json
python -m training.episode_eval runs/natural/small --split test --out runs/long-six.json
python -m training.readiness runs/natural/small --natural --out runs/long-natural.json
python -m infrastructure.check_image runs/natural/small
```
