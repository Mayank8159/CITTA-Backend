# Small topic recognition and correction

Small `23a6a4fa7f9bb683` is a local candidate. Keep Nano live. Of 12 new conversations, three still had at least one missed reply.

## What changed

The [fifth classifier](../training/meaning_data.py) adds 58 related questions and 30 unrelated uses of familiar terms to the [previous export](GENERALIZATION.md). It has 859 examples, 32 labels and 112,416 classifier parameters. The neural response generator and tokenizer are unchanged.

The new export opts into additional rules for subject-free requests for detail, explicit corrections and the verb “affect” in questions about response ratings. A correction can identify the intended subject even if the rejected phrase mentions another topic. For an unrecognized correction the assistant asks the user to name one topic. Older exports retain their previous routing behavior.

## New evaluation

The [48 authored prompts](../training/paraphrase_cases.py) were set aside before fitting. Tests compare normalized wording against the training generators and earlier readiness suites. These local synthetic checks use familiar subjects and exact reference replies. The same developer authored the evaluation and implemented the rules. Results include changes to both classification and follow-up handling.

| Metric | [Previous](results/meaning-parent.json) | [Candidate](results/meaning-paraphrases.json) |
| --- | ---: | ---: |
| Openings | 11/12 | 10/12 |
| Follow-ups | 5/12 | 10/12 |
| Topic switches | 11/12 | 11/12 |
| Exact replies | 27/36 | 31/36 |
| Complete conversations | 5/12 | 9/12 |
| Unrelated questions rejected | 11/12 | 12/12 |

Opening accuracy declined. Questions about mood and the importance of individual words failed to establish the intended subjects. Both subsequent follow-ups requested clarification. A switch to recalling a discussion also prompted clarification. The next evaluation should cover ambiguous openings, multi-topic questions and requests beyond the 12 familiar subjects.

## Regression checks

The [eight correction scenarios](results/meaning-repairs.json) improved from six to eight complete conversations. They require a rejection or clarification, a correct answer after the user names the intended topic, and an accurate example. These are development cases. All four [simpler clarification scenarios](results/meaning-recovery.json) also passed.

| Earlier suite | Exact replies | Complete dialogues |
| --- | ---: | ---: |
| [Original](results/meaning-original.json) | 34/36 | 10/12 |
| [Natural language](results/meaning-natural.json) | 36/36 | 12/12 |
| [Previous readiness review](results/meaning-blind.json) | 35/36 | 11/12 |
| [Fourth evaluation](results/meaning-reserved.json) | 36/36 | 12/12 |
| [Six turns](results/meaning-six.json) | 144/144 | 24/24 |
| [Eight turns](results/meaning-transfer.json) | 96/96 | 12/12 |
| [Twelve turns](results/meaning-long.json) | 144/144 | 12/12 |

The [repeated example checks](results/meaning-diversity.json) recognized 36 distinct examples in order. No cloud staging or load test was performed on this export.

## Reproduction

Use a fresh export directory. Training refuses to replace an existing candidate.

~~~powershell
python -m training.relevance --base runs/general-v4b/small --meaning --out runs/meaning/small
python -m training.readiness runs/general-v4b/small runs/meaning/small --paraphrases --out runs/paraphrases.json
python -m training.readiness runs/general-v4b/small runs/meaning/small --repairs --out runs/repairs.json
python -m training.readiness runs/meaning/small --recovery --out runs/recovery.json
$env:CITTA_MODEL="runs/meaning/small"
python -m pytest backend -q
~~~

For earlier suites use the [regression commands](GENERALIZATION.md#reproduce-locally) with the new export path.
