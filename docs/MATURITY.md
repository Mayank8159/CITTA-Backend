# Small conversation evaluation

This historical comparison predates the [Small production release](SMALL_RELEASE.md).

## Candidate selection

The [new dialogue set](results/maturity-dialogues.json) tests 12 familiar topics using fresh wording. Each conversation requires an opening answer, a follow-up and a topic change. Completion requires all three replies to match authored references exactly.

| Checkpoint | Opening | Follow-up | Topic change | Complete | Previous release set |
| --- | ---: | ---: | ---: | ---: | ---: |
| Parent 28bd04fdf5104229 | 11/12 | 6/12 | 11/12 | 6/12 | 8/12 |
| First e2d24af425967eed | 11/12 | 11/12 | 12/12 | 11/12 | 11/12 |
| Selected 57f81f0f52af36a2 | 11/12 | 11/12 | 11/12 | 10/12 | 12/12 |

All three handled 12/12 arithmetic checks and rejected 12/12 unrelated requests. The [first candidate](results/maturity-first.json) lost ground on feedback, planning and repeating code. The [selected candidate](results/maturity-regression.json) recovered those cases and completed all 72 conversations across six earlier three-turn suites. It also passed all [24 six-turn conversations](results/maturity-six.json) and [eight context checks](results/maturity-context.json).

The [breadth checks](results/maturity-breadth.json) include programming prompts where a specific reply differs from an older generic reference. Two older sets still score 7/8 and 5/8 as described in [Scaling](SCALING.md).

## Changes and limits

The [training script](../training/maturity.py) expands primary routing from 1,012 to 1,164 examples with 96 topic paraphrases, 24 unrelated requests and 32 elaboration requests. The first run used 128 additions. The second added 24 examples covering memory, planning, feedback and loops. The programming classifier, tokenizer and decoder stayed unchanged.

Short requests for elaboration can now use the preceding session turn when the topic and conversation step support it. The router restricts learned follow-ups to a limited vocabulary and excludes elaboration from ordinary topic selection.

The [evaluation prompts](../training/maturity_cases.py) were reserved before training. Results informed candidate selection, so a fresh independent evaluation is still needed. Exact matches measure consistency with these references and do not establish general conversational quality.

The selected candidate asked for clarification on a question about message retention, leaving the follow-up unresolved. It also missed a switch to advice about distracting messages. Test those distinctions on fresh wording before repeating deployment checks. The [earlier hardening review](HARDENING.md) covers the parent checkpoint.

## Reproduce locally

Use the project environment and the existing scale export. Choose an unused training output directory.

~~~powershell
$env:CITTA_THREADS="1"
python -m training.maturity --base runs/scale/small --out runs/repro/small
$env:CITTA_MODEL="runs/repro/small"
python -m training.readiness runs/scale/small runs/repro/small --maturity --out runs/comparison.json
python -m training.maturity_eval runs/repro/small --out runs/regression.json
python -m training.context_checks runs/scale/small runs/repro/small --out runs/contexts.json
python -m training.episode_eval runs/repro/small --split test --out runs/six.json
python -m training.breadth_eval runs/repro/small --out runs/breadth.json
python -m pytest backend -q
~~~
