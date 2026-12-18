# FREE TRAINING GUIDE

## Relevance and uncertainty

Build the focused six-turn model below first. From a fresh output path run these commands. The classifier runs locally on CPU and exports feature weights inside the model checkpoint. The underlying neural weights stay fixed.

```powershell
python -m training.relevance --base runs/focused --out runs/relevance-v3
python -m training.relevance_eval runs/focused runs/relevance-v3 --out runs/probe-validation.json
python -m training.relevance_eval runs/focused runs/relevance-v3 --split test --out runs/probe-test.json
python -m training.episode_eval runs/focused runs/relevance-v3 --split test --out runs/dialogue-check.json
python -m training.stress_eval runs/focused runs/relevance-v3
$env:CITTA_MODEL="runs/relevance-v3"
```

The stress command writes docs/results/relevance-stress.json. Keep a copy before repeating it. Regression results depend on inference code as well as checkpoint bytes. The model hash does not version the normalization rules.

## Six-turn continuation

Use the two-turn Nano export below as the starting point. Each command runs on CPU. Choose new output directories for fresh runs. Keep the original export, latest.pt, model.pt, sha256 and tokenizer.json together with the experiment records. The trainer saves every 25 updates and on the last step. The model export tracks the lowest validation token loss. The latest checkpoint includes optimizer, scheduler and CPU generator state.

```powershell
python -m training.multiturn --out runs/six-turn --steps 500
python -m training.multiturn --focused --out runs/focused --steps 200
python -m training.episode_eval runs/v4/dialogues/nano/D/GRU/17 runs/six-turn runs/focused --out runs/comparison.json
python -m training.episode_eval runs/v4/dialogues/nano/D/GRU/17 runs/focused --split test --out runs/test-comparison.json
```

To continue the second experiment use `python -m training.multiturn --focused --out runs/focused --steps 250 --resume`. The step count is the total target. For inference set `$env:CITTA_MODEL="runs/focused"` before starting Uvicorn. Use a fresh session when changing checkpoints.

The focused option normalizes short topic-free requests for elaboration and supplies the latest episode to the encoder. This is a retrieval rule. The decoder still generates the reply. Questions containing an explicit topic retain the normal ranking. Evaluation calls the FastAPI application in-process with disposable SQLite sessions, then repeats the same messages with fresh sessions each turn. The endpoint uses its own generated replies as history.

## Two-turn Nano experiment

From an activated environment at the repository root, train from scratch on CPU. Use a fresh root to preserve existing runs. The tokenizer sees only training prompts and responses.

```powershell
python -m training.cli joint --dialogues --root runs/v4 --steps 1500 --batch 16 --patience 10
$candidate="runs/v4/dialogues/nano/D/GRU/17"
python -m training.cli export --dialogues --root runs/v4 --init "$candidate/joint.best.pt"
python -m training.conversation_eval $candidate --split validation
python -m training.conversation_eval $candidate --split test
python -m training.conversation_eval $candidate --split test --reset
$env:CITTA_MODEL=$candidate
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Set CITTA_TOKENS per the README before starting Uvicorn. For a persistent local selection, copy model.pt, sha256, tokenizer.json and manifest.json together into a new runs/active directory. Existing exports remain available through CITTA_MODEL. The application checks the model and tokenizer hashes on load. No AWS release is implied.

Resume with the same joint command and --resume. Keep the paired checkpoint files together. The dialogue variant uses a pooled question encoder and starts decoder generation at the reply marker. It is intended for mode D. The original smoke model retains its raw question prefix.

## Select a candidate without replacing the active model

Use a fresh root for each experiment. For joint, pretrain and train-chat, --patience counts validation checks without a lower token loss. Checks run every 25 updates and at the final step. Zero disables early stopping. Keep both the latest and best checkpoint when resuming with patience. The best score covers only checks made while tracking was enabled.

```powershell
python -m training.cli joint --root runs/selection --steps 150 --patience 2
python -m training.cli export --root runs/selection --init runs/selection/nano/D/GRU/17/joint.best.pt
python -m training.cli evaluate --root runs/selection --init runs/selection/nano/D/GRU/17/joint.best.pt
$env:CITTA_MODEL="runs/selection/nano/D/GRU/17"
```

Start a new Uvicorn process with this environment to try the selected export. Remove CITTA_MODEL and restart to restore the default.

Use the environment in the root README. Run from the checkout root. The smoke command initializes fresh weights and exports the joint checkpoint. To continue an experiment, set the total step target above the saved step. Copy the complete run directory before replacing a preferred model.

```sh
python -m training.cli prepare-data --profile nano
python -m training.cli train-tokenizer --profile nano
python -m training.cli smoke-test
python -m training.cli joint --resume --steps 150 --threads 3 --batch 6
python -m training.cli evaluate --profile nano
python -m training.cli export --profile nano
```

For sequential experiments use a separate root and explicitly initialize each stage.

```sh
python -m training.cli train-emotion --root runs/staged
python -m training.cli pretrain --root runs/staged --init runs/staged/nano/D/GRU/17/train-emotion.pt
python -m training.cli train-chat --root runs/staged --init runs/staged/nano/D/GRU/17/pretrain.pt
python -m training.cli train-cognition --root runs/staged --init runs/staged/nano/D/GRU/17/train-chat.pt
python -m training.cli train-policy --root runs/staged --init runs/staged/nano/D/GRU/17/train-cognition.pt
python -m training.cli joint --root runs/staged --init runs/staged/nano/D/GRU/17/train-policy.pt
```

Checkpoints save every 25 steps and on completion. Keep seed, architecture, data, batch and accumulation unchanged for exact CPU resumption. --init transfers weights and --resume restores optimizer and schedule. Increasing --accumulate reduces the batch needed per pass. Use only free runtimes. Upload the source archive described in either notebook and download checkpoints.zip before the session ends. Extract at checkout root. Notebook execution and larger models remain unverified.

```mermaid
flowchart LR
Data --> BPE --> Emotion --> Pretrain --> Chat --> Cognition --> Policy --> Joint --> Evaluation --> Export
```
