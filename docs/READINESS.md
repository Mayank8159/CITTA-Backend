# Small generalization and CPU readiness

**Decision: keep Small local.** Small's 14 exact answers in 36 new dialogue turns tie the updated Nano classifier. Neither completes more than two of the 12 dialogues exactly. The expanded classifier rejects seven supported opening questions as unsupported and seeks clarification on one more. Improving recognition of natural requests is a higher priority than increasing decoder size.

## New conversations

The [local API report](results/readiness.json) contains the prompts, responses and intent decisions. Each synthetic conversation starts in a new session, asks for a follow-up, then changes topic. The 36 prompts and 12 unrelated questions are distinct after normalization and have no exact normalized matches in the tested training sets. Subjects and target answers are familiar. Exact match can penalize good paraphrases. This is a small synthetic check with no human ratings.

| Local export | Opening / 12 | Follow-up / 12 | Redirect / 12 | Full dialogues / 12 |
| --- | ---: | ---: | ---: | ---: |
| Nano 8476fd2108e61616 | 3 | 2 | 7 | 2 |
| Nano 4dc48fd98c1a29de | 4 | 2 | 8 | 2 |
| Small c903c70557a5a0b2 | 4 | 2 | 8 | 2 |

All three routed 12 of 12 unrelated questions to unsupported and passed 12 arithmetic checks. These include multi-turn fractions, negative numbers, division by zero and an invalid reference after an error. The calculator is shared application code. All exports were tested with the local backend, including the checkpoint currently used by Lambda. No requests were sent to the live API.

For example, Small declined a question about why predictions improve with training examples. It also sometimes generated an answer on a different topic after the classifier selected the correct subject. Review both routing and generation when extending the training corpus. Reserve a new evaluation set before using these prompts for development.

## CPU profile

The [paired benchmark](results/inference-profile.json) ran each checkpoint in its own process with one CPU thread. It alternated the original and optimized paths across 32 familiar prompts, twice each. The timed region includes routing and generation from an empty state. HTTP, database operations, interpreter startup and cloud cold starts are excluded. Peak working set covers the whole process, including both paths.

| Model | Original median | Optimized median | Original p95 | Optimized p95 | Peak working set |
| --- | ---: | ---: | ---: | ---: | ---: |
| Nano | 11.32 ms | 11.57 ms | 23.61 ms | 24.08 ms | 227.5 MiB |
| Small | 19.93 ms | 14.74 ms | 34.94 ms | 30.29 ms | 238.9 MiB |

Small projects the last position only onto the tokenizer vocabulary and skips probability calculations during greedy decoding. The full prefix still participates in attention. Training and sampled regeneration use the original path. Nano keeps its original default. Reply text matched in all 128 paired comparisons across both checkpoints. Timings are observations from one machine and may vary.

## Reproduction

Use the [local setup](../README.md#run-locally), [classifier exports](CLARIFICATION.md) and [Small diversity checkpoint](RESPONSE_DIVERSITY.md). Run the profile on an idle machine.

```powershell
python -m training.readiness runs/active runs/semantic/nano runs/diversity --out runs/readiness.json
python -m training.inference_profile runs/active runs/diversity --out runs/inference-profile.json
python -m pytest backend -q
```
