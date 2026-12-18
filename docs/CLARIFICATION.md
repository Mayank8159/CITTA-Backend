# Clarification and intent classification

The local research build handles two named alternatives and brief topic recaps. It uses a bounded set of topic names and question forms. Clarification and recap text comes from [explicit dialogue rules](../backend/app/references.py). The decoder generates the answer after selection. See the [API behavior](API_CONTRACT.md#clarification-and-short-recaps).

The optional classifier adds 72 authored examples to 420 existing questions. It covers paraphrases of six intents and unrelated meanings of familiar words. Each classifier has 52,384 coefficients and biases. Nano 4dc48fd98c1a29de and Small 0dd57fdc77c58a72 reuse the original neural weights. These are separate local exports.

## Evaluation

- The [development baseline](results/semantic-before.json) and [four-way comparison](results/semantic-after.json) use 94 requests per model. Six setup questions repeat classifier training examples. The paraphrase set shares no exact prompt with that training data. With identical dialogue rules, the expanded classifier matched 15 of 18 paraphrases versus 6 of 18 previously.
- The [separate 84-request evaluation](results/semantic-holdout.json) excludes normalized training questions. Paraphrase matches improved from 4 to 10 of 12. Both classifiers rejected 10 of 12 unrelated questions. Both models produced the expected 12 topic recaps. A repeated trailing word, "please", broke 11 of 12 choice questions.
- The [regression run](results/semantic-recheck.json) after fixing that parser matched all 12 clarification prompts and routed all 12 selections correctly. Generated replies matched 10 of 12 references for Nano and 8 of 12 for Small. These are repeated templates. The rerun is not an independent estimate of generalization.
- On the [standard test](results/semantic-test.json), Nano retained 128 of 144 exact replies and Small retained 76. On the [transfer regression](results/semantic-transfer.json), Nano matched 66 of 72 and Small matched 49.

Both candidates still missed two focus paraphrases and treated a dog-training price question as a question about learning. The binoculars question triggered clarification. Exact matches also penalize valid paraphrases. Keep the deployment unchanged pending broader independent checks.

## Reproduction

Use the existing focused [Nano](FREE_TRAINING_GUIDE.md) and [Small](SMALL_CONVERSATIONS.md) exports as parents. The output folders must be new. The commands write under runs and leave published results intact.

```powershell
python -m training.relevance --expanded --base runs/focused --out runs/semantic/nano
python -m training.relevance --expanded --base runs/small-v2/return --out runs/semantic/small
python -m training.topic_eval runs/semantic/nano runs/semantic/small --semantic --out runs/semantic/development.json
python -m training.topic_eval runs/semantic/nano runs/semantic/small --holdout --out runs/semantic/recheck.json
foreach ($split in "test", "transfer") {
    python -m training.episode_eval runs/semantic/nano runs/semantic/small --split $split --out "runs/semantic/$split.json"
}
```
