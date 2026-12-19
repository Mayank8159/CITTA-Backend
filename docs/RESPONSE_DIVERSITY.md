# Small response diversity and ordered arithmetic

Local checkpoint `c903c70557a5a0b2` continues the [routed Small model](CLARIFICATION.md). The best validation loss was 0.00818 at step 400. The live backend and active export remain unchanged.

## What the model learned

The training run added 24 authored alternatives across 12 familiar topics. It used 108 five-turn episodes, 4,032 two-turn replay pairs and 12 validation episodes. Each new episode changes subjects, then requests three examples. The decoder gets the subject and a different cue for each example. It generates the response from weights. The runtime does not load the reference answers. Once the three cues are exhausted, the local API asks which part to explore.

The [baseline](results/diversity-before.json) and [candidate evaluation](results/diversity-after.json) use different topic pairs from the 108 training episodes, but reuse the same answer texts. A recognized example counts only once per topic and must match one of its three reference replies. Small produced all three in order in 12 of 12 cases. This measures recall and sequencing on synthetic prompts. It does not establish that the model can invent useful new examples.

| Check | Local Nano | Previous Small | New Small |
| --- | ---: | ---: | ---: |
| Distinct replies within topics, summed | 24/36 | 35/36 | 36/36 |
| Distinct reference replies matched | 12/36 | 8/36 | 36/36 |
| [Standard six-turn replies](results/diversity-test.json) | 128/144 | 76/144 | 130/144 |
| Complete standard conversations | 13/24 | 1/24 | 16/24 |
| [Transfer replies](results/diversity-transfer.json) | 66/72 | 49/72 | 62/72 |
| Complete transfer conversations | 7/12 | 2/12 | 6/12 |

The earlier [standard](results/semantic-test.json) and [transfer](results/semantic-transfer.json) results use the same intent classifier. A [separate context regression](results/diversity-context.json) matched 10 of 12 paraphrases and 10 of 12 unrelated prompts. The model still needs independent open-ended assessment.

## Arithmetic

The calculator now handles ordered operations and exact fractional results across turns. All three models scored 10/10 with this shared tool. The previous implementation scored 2/10. This gain comes from the parser. See [API examples](API_CONTRACT.md#ordered-arithmetic).

## Reproduce locally

Start with the [expanded classifier exports](CLARIFICATION.md#reproduction) and a new output folder.

```powershell
python -m training.diversity --base runs/semantic/small --out runs/diversity --steps 400
python -m training.diversity_eval runs/semantic/nano runs/semantic/small runs/diversity --out runs/examples.json
python -m training.topic_eval runs/diversity --holdout --out runs/context.json
foreach ($split in "test", "transfer") {
    python -m training.episode_eval runs/diversity --split $split --out "runs/examples-$split.json"
}
```
