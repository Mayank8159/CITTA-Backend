# Long conversations and deployment readiness

**Decision: retain Nano on the live endpoint.** Small `3a4c07f31a835d9d` passed the local packaging and handler checks. It still produced off-topic replies in four of twelve scripted conversations. The [subsequent private staging run](SMALL_STAGING.md) verified managed Lambda and DynamoDB.

## Topic drift after staging

Small now starts a fresh recurrent state when the router matches a different supported example topic. Affect and session history remain available. For the first example, the decoder sees the topic anchor followed by its actual preceding answer. This removes unrelated wording such as a rejected subject in a correction. Earlier records without a question length keep their original context. Model weights are unchanged.

| Local evaluation | Before | Current |
| --- | ---: | ---: |
| Twelve-turn checks | [139/144](results/long-final.json) | [144/144](results/long-context.json) |
| Eight-turn checks with reordered topics | [93/96](results/transfer-before.json) | [96/96](results/transfer-context.json) |
| Six-turn replies | [140/144](results/long-six-turn.json) | [144/144](results/context-six.json) |
| Natural-language dialogue replies | [34/36](results/long-natural.json) | [36/36](results/context-natural.json) |

All 24 longer conversations passed every turn. The [repeated example test](results/context-diversity.json) also recognized 36 examples in the expected order across 12 topics. With session history deliberately removed, all 72 six-turn follow-ups failed. Clients need to reuse the session.

These synthetic cases reuse known subjects and reference answers. The new eight-turn scenarios use different combinations of familiar prompts and were evaluated during development. The [readiness review](SMALL_READINESS.md) found 3/12 complete dialogues with new wording and 864 successful local HTTP chats. Nano remains live. The private staging results predate this change.

## Before staging

The earlier implementation tracked the order of recognized subjects using existing session memory. It resolves explicit corrections and can identify the first five topics or a topic adjacent to an unambiguous named subject. An incomplete timeline prompts clarification. Small also excluded the retrieved previous answer on a named topic switch while preserving recurrent state. See [examples and retention limits](API_CONTRACT.md#longer-conversations).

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

The pre-staging run matched 139 of 144 checks. A switch to feedback led to a reply about learning. Four detail requests drew examples from other subjects. Additional regression results include [140 of 144 standard replies](results/long-six-turn.json) and [34 of 36 conversational replies](results/long-natural.json). These cases were used during development and do not provide an independent production accuracy estimate.

## Deployment checks

The Sydney project reported an active Free plan and CloudFormation CREATE_COMPLETE. The existing Nano service returned healthy, ready with version `8476fd2108e61616`, and HTTP 401 for anonymous session access. The SAM template passed lint. These read-only checks describe the existing deployment.

A separate [Small container probe](results/long-container.json) ran the Lambda handler locally with API Gateway v2 events, a read-only filesystem, no network, a writable temporary directory, one inference thread and a 1,024 MiB memory limit. It used SQLite. Startup through readiness took 4.699 seconds and peak process RSS was about 284 MiB. The probe checked authentication, model identity, cross-session isolation, recall past the 24-turn display window, automatic memory eviction and manual clearing. These local measurements exclude managed Lambda initialization, API Gateway and network storage latency.

The [image checker](../infrastructure/check_image.py) creates a temporary build context containing only serving code, dependencies and the selected four inference files. It does not replace runs/active, publish an image or modify the stack. The regular deployment still targets runs/active. The subsequent staging run checked DynamoDB conditional writes, managed cold starts and alias rollback.

## Reproduce locally

Use the [natural-language exports](NATURAL_LANGUAGE.md) and a running Docker engine. The image check needs a Linux AMD64 build environment.

```powershell
python -m pytest backend -q
python -m training.long_dialogue runs/natural/small --out runs/long-context.json
python -m training.long_dialogue runs/natural/small --transfer --out runs/transfer-context.json
python -m training.diversity_eval runs/natural/small --out runs/context-diversity.json
python -m training.episode_eval runs/natural/small --split test --out runs/long-six.json
python -m training.readiness runs/natural/small --natural --out runs/long-natural.json
python -m infrastructure.check_image runs/natural/small
```
