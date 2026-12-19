# Natural language generalization

The local v3 experiment adds 150 authored questions to the previous 492. Each export has 32 intent labels and 78,720 classifier parameters. The training command replaces the linear classifier in a separate export, retaining the neural weights and the Small model's example cues. Both exports enable additional short follow-up forms. No live chat data was used.

## Evaluation

The [reserved cases](../training/natural_cases.py) cover 12 three-turn dialogues and 12 unrelated prompts. A test checks normalized wording against the classifier and dialogue training sets. The same topics and reference answers occur in training. A complete dialogue requires all three answers to match exactly. All checks use temporary local HTTP sessions.

| Run | Nano exact / 36 | Small exact / 36 | Complete dialogues, Nano and Small | Unrelated requests matched as supported / 12 |
| --- | ---: | ---: | ---: | ---: |
| [Previous exports](results/natural-before.json) | 21 | 22 | 1 and 1 | 2 |
| [Initial v3 evaluation](results/natural-after.json) | 30 | 32 | 6 and 8 | 3 |
| [Regression after rule changes](results/natural-recheck.json) | 30 | 34 | 6 and 10 | 0 |

The first v3 run improved conversation matching but confused physical tokens, public transit and study abroad with supported topics. After reviewing those errors, the router gained additional checks for unrelated meanings, introductory question phrases and separable verbs. The final row measures fixes on previously examined prompts. It is not an independent generalization estimate. Both classifiers rejected 11 unrelated requests and sought clarification on one.

In the final run Small still answered a focus follow-up with an affect example and an attention follow-up with a definition of impermanence. Correct routing alone does not ensure a relevant generated answer. Additional independent testing is needed before promotion.

The [earlier readiness set](READINESS.md) improved from 14/36 for each parent to 32/36 for each candidate. Compare the [initial regression](results/natural-regression.json) with the [final regression](results/natural-regression-recheck.json). All 12 shared arithmetic checks passed. These are calculator results.

On the standard six-turn set, Nano and Small matched 121 and 124 replies respectively in the [first pass](results/natural-six-turn.json). The [final regression](results/natural-six-turn-recheck.json) matched 131 and 134 of 144 replies. Small completed 17 of 24 conversations exactly.

## Reproduce the final local checks

Start from the [classifier](CLARIFICATION.md) and [Small diversity](RESPONSE_DIVERSITY.md) exports. Use new output directories when fitting. Historical first-pass results are retained separately.

```powershell
python -m training.relevance --natural --base runs/semantic/nano --out runs/natural/nano
python -m training.relevance --natural --base runs/diversity --out runs/natural/small
python -m training.readiness runs/natural/nano runs/natural/small --natural --out runs/natural/new.json
python -m training.readiness runs/natural/nano runs/natural/small --out runs/natural/prior.json
python -m training.episode_eval runs/natural/nano runs/natural/small --split test --out runs/natural/six.json
python -m pytest backend -q
```
