# FREE TRAINING GUIDE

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