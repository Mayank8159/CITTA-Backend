# Small conversational generalization

Keep Nano live. The local Small candidate `cf95f9d4cec267b3` improved on new wording, but it still missed three conversations and misclassified two unrelated requests. This export has not been staged or deployed.

## Training and evaluation

The [new data](../training/general_data.py) adds 97 paraphrases across 12 subjects and 32 unrelated questions. The classifier now uses 771 synthetic training examples, 32 labels and 98,400 parameters. Training started from Small `3a4c07f31a835d9d` and replaced the topic classifier. The tokenizer and generator weights stayed unchanged. A flag on this export enables additional subject-free follow-up forms. Without a recent recognized topic, the assistant asks for clarification.

The [reserved prompts](../training/reserved_cases.py) were written before training. Tests check normalized wording against the training generators and three earlier readiness suites. The subjects and reference replies are familiar. These are synthetic conversations scored by exact response text. A preliminary export completed 10 reserved dialogues. Replacing a duplicate training phrase reduced that score to nine and exposed a regression on focus. One additional training paraphrase restored the eight-turn focus scenario. The final export also completed nine reserved dialogues. Because the suite was run during development, use fresh prompts for the next independent review. All candidate results below refer to the final export.

| Reserved evaluation | [Parent](results/general-parent.json) | [Candidate](results/general-reserved.json) |
| --- | ---: | ---: |
| Opening | 10/12 | 10/12 |
| Follow-up | 6/12 | 10/12 |
| Redirect | 10/12 | 11/12 |
| All dialogue replies | 26/36 | 31/36 |
| Complete conversations | 4/12 | 9/12 |
| Unrelated questions rejected | 9/12 | 10/12 |
| Arithmetic controls | 12/12 | 12/12 |

The candidate missed openings about voting buttons and impermanence. Both subsequent follow-ups prompted clarification. A redirect about mood signals also prompted clarification. Planning permission and shopping for a study desk triggered generic advice. These are priorities for the next training round. Reserve new questions for future assessment.

## Regression checks

The [previous review](SMALL_READINESS.md) informed training, so its [retest](results/general-blind.json) measures regression. Exact replies improved from 22/36 to 33/36, complete conversations from 3/12 to 10/12 and unrelated rejections from 10/12 to 12/12.

The [natural suite](results/general-natural.json) scored 36/36 and the [original suite](results/general-original.json) scored 33/36. All four [clarification checks](results/general-recovery.json) passed after the user supplied a subject. See also the [six-turn](results/general-six.json), [eight-turn](results/general-transfer.json), [twelve-turn](results/general-long.json) and [repeated example](results/general-diversity.json) reports.

## Reproduce locally

Use a new output directory for each export. The training command refuses to overwrite an existing directory.

~~~powershell
python -m training.relevance --base runs/natural/small --general --out runs/general-v4b/small
python -m training.readiness runs/natural/small runs/general-v4b/small --reserved --out runs/reserved.json
python -m training.readiness runs/general-v4b/small --blind --out runs/previous-review.json
python -m training.readiness runs/general-v4b/small --recovery --out runs/recovery.json
python -m training.readiness runs/general-v4b/small --natural --out runs/natural-v4.json
python -m training.readiness runs/general-v4b/small --out runs/original-v4.json
python -m training.long_dialogue runs/general-v4b/small --out runs/long-v4.json
python -m training.long_dialogue runs/general-v4b/small --transfer --out runs/transfer-v4.json
python -m training.episode_eval runs/general-v4b/small --split test --out runs/six-v4.json
python -m training.diversity_eval runs/general-v4b/small --out runs/diversity-v4.json
$env:CITTA_MODEL="runs/general-v4b/small"
python -m pytest backend -q
~~~
