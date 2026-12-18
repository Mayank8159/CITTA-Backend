# CITTA Small conversation experiments

## Results

Small checkpoint 063eac5004e1efe1 remains local. Nano 8476fd2108e61616 leads on all three comparisons. The first training stage stopped at 1,125 steps and selected step 875. The six-turn stage selected step 100 of 300 by [validation loss](results/small-v2-training.json). The [validation conversations](results/small-v2-validation.json) matched 100 of 144 replies.

| Suite | Nano exact | Small exact | Small with reset | Complete conversations, Nano / Small |
| --- | ---: | ---: | ---: | ---: |
| Return | [62/72](results/small-return.json) | [50/72](results/small-v2-return.json) | 22/72 | 8 / 3 of 12 |
| Transfer | [45/72](results/nano-transfer.json) | [31/72](results/small-v2-transfer.json) | 15/72 | 1 / 0 of 12 |
| Standard test | [128/144](results/knowledge-dialogue-check.json) | [76/144](results/small-v2-test.json) | 46/144 | 13 / 1 of 24 |

The Nano standard score comes from the earlier deployment evaluation. The other comparisons ran locally with the same server code. The longer run changed batch size and training duration together, so the gain cannot be attributed to either change alone.

The shared router marked 11 of 12 transfer prompts beginning with "on another subject" as unsupported. Both models matched just one third-topic switch. Evaluate broader topic transitions and unrelated questions together before relaxing rejection rules. Keep new evaluation wording separate from training.

## What changed

Small trains on the same 5,376 synthetic dialogue rows as the pilot. The second stage alternates 4,032 short replay pairs with 276 six-turn conversations. The latter include 144 existing episodes and 132 new ones. Each new conversation covers two different subjects, corrects the first subject, then explicitly returns to it. Each subject gets one follow-up. The 132 cases cover every ordered pair of the 12 topics.

The new questions use existing reference answers. This expands the range of conversation sequences without adding new factual knowledge. No user chats were used.

## Evaluation design

Local FastAPI sessions receive only user prompts. Each follow-up uses the model's actual prior reply. Every conversation runs again with a fresh session per turn. The reset control measures how much the model benefits from history. Exact match requires the entire reference answer, so a useful paraphrase can score zero. A complete conversation requires six exact matches.

- **Return** uses 12 conversations with new wording and familiar topic pairs. The [pilot](results/small-return.json) matched 3 of 72 replies. After 300 additional steps it matched 14. The [intent classifier](results/small-routed-return.json) raised this to 18. The deployed Nano weights matched 62. These results informed the decision to run longer training.
- **Transfer** uses 12 separate conversations with new topic triples and prompts. These were reserved for the longer comparison. Each phase uses a limited set of prompt patterns. A miss on a repeated pattern can affect every conversation.
- **Standard test** uses the existing 24 six-turn conversations. The short continuation matched [28 of 144](results/small-six-turn.json) replies and [31 with routing](results/small-routed-test.json).

The checks use synthetic conversations and familiar topic labels. They do not measure open-ended intelligence, real user satisfaction or factual accuracy outside the reference answers.

## Reproduce the longer experiment

Use the [local environment](../README.md#run-locally) from the repository root. Each training stage selects weights by validation loss. The routing stage fits the same 420 intent examples used for Nano. The commands use a fresh output directory and leave the active export untouched.

```powershell
$base = "runs/small-v2/dialogues/small/D/GRU/17"
python -m training.cli joint --dialogues --profile small --root runs/small-v2 --steps 1500 --batch 16 --patience 10
python -m training.cli export --dialogues --profile small --root runs/small-v2 --init "$base/joint.best.pt"
python -m training.multiturn --base $base --out runs/small-v2/return --focused --steps 300
python -m training.relevance --base runs/small-v2/return --out runs/small-v2/routed
foreach ($split in "validation", "return", "transfer", "test") {
    python -m training.episode_eval runs/small-v2/routed --split $split --out "runs/small-v2/$split.json"
}
```

To reproduce the short continuation, export the [125-step pilot](IMPLEMENTATION_PROGRESS.md) with its own joint.best.pt and use that directory as the base for the same 300-step procedure in a separate output folder.
