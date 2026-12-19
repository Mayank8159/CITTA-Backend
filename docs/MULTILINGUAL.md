# Medium v9 Hindi and Hinglish

Try `नालंदा कहाँ था?`, then `और बताओ`, then `in English` in the same local session. Switching languages preserves the topic and whether the user has already requested the detail. A new topic or stale session ends that context.

The local candidate adds Hindi and Romanized Hinglish for 24 topics. Sixteen connect to existing English lessons, including greetings and study help. Eight add English lessons too. These cover Sanchi, Nalanda, Qutb Minar, the Constitution of India, the Ramayana, Diwali, Vesak and Paryushana.

The [lesson data](../training/indic_data.py) includes reading links such as [UNESCO on Nalanda](https://whc.unesco.org/en/list/1502/), [the UN on Vesak](https://www.un.org/en/observances/vesak-day) and [the Pluralism Project on Paryushana](https://pluralism.org/paryushana-and-the-festival-of-forgiveness).

## What the model learned

The English v8 weights stayed fixed. A separate 282,927-parameter GRU trained for 25 epochs to reproduce 112 replies, one opening and one detail per topic and language pair. The router matches normalized wording against 220 examples. Only the reply decoder was trained. Language switching selects a corresponding lesson. General translation and open-ended Hindi conversation remain outside this experiment.

## Local API results

The [first run](results/indic-before.json) answered 15 of 24 development questions. After spelling and example updates, the [release run](results/indic-dialogues.json) answered all 24. It also reproduced all 56 lesson pairs with their references, requested clarification on all 10 unsupported prompts and passed five conversation sequences.

On 12 separate prompts it answered nine. It requested clarification for “कौन थे महावीर?”, “दीपावली क्यों मनाई जाती है?” and “Mujhe Gautam Buddh ke bare mein batao”. Word order and alternative phrasing still matter. The small sample includes close variants of known questions.

## Reproduce from the v8 checkpoint

Run from the repository root with the project environment active and fresh output directories.

```powershell
python -m training.indic_train --out runs/v9-expanded
python -m training.indic_export --base runs/medium-v8-final --core runs/v9-expanded --out runs/medium-v9-release
python -m training.indic_eval runs/medium-v9-release --out docs/results/indic-dialogues.json
python -m training.india_eval runs/medium-v9-release --out docs/results/indic-india.json
python -m training.medium_generation_eval runs/medium-v9-release --parent runs/medium-v4 --out docs/results/indic-regression.json
```
