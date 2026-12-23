# Run Large V3 in Google Colab

## First run

1. In VS Code Insiders, open `runs/CITTA_V3_00_Master_Control.ipynb` and select a Google Colab free GPU kernel. Alternatively, upload this private notebook to Colab. Do not share it. The existing V2 model and optimizer remain on your own Drive.
2. Check free compute availability in Colab and Drive storage. The 50M training record estimated **410,563,069 bytes** free immediately after that run. That historical estimate cannot establish current availability. The new pilot requires **at least 1,384,217,728 bytes free** on Drive and on the VM. Allow another 1.4 GB for each subsequent full snapshot. Retain backups elsewhere before making storage changes. Never remove the V2 original.
3. Keep the default `pilot`, `pretraining`, `16384` and choose **Run All**. Allow the Drive mount. Review the actual UTC date, device and storage reported by the notebook. With enough capacity, the pilot verifies the source and dataset, validates the initial model, updates exactly 16,384 additional supervised targets and saves a new V3 checkpoint. With the original 50M parent this ends at 50,016,384 cumulative targets. A missing CUDA device skips all work. An unavailable GPU, a changed file or low storage requires resolving that issue and running again. There is no paid fallback.
4. Review the full validation result, throughput and peak allocation. Use the same notebook with `ACTION="evaluate"` to record CPU generation samples, then `preview` to try a prompt. Repeating the same completed training target makes no further updates. Do not interpret a working pilot as proof of instruction following.

## Files and stages

The source checkpoint and its adjacent `.sha256` must be at `MyDrive/CITTA-V2/large-v2-100m-mix-v1/v2-step-000000003054.pt`. Its SHA-256 is pinned in the loader. The notebook reads the original in place. For a local backup use `runs/checkpoint-backups/`. Only use snapshots from your own trusted runs. File checksums detect damage but cannot authenticate a maliciously replaced file and its marker.

All V3 outputs go under `MyDrive/CITTA_Large_V3/`. The subfolders `configuration`, `checkpoints/<stage>`, `logs/<stage>`, `tokenizer`, `evaluation` and `exports` appear when used. The notebooks accept prepared shards only from the verified package. Never change a running stage's input. The default shard is memory-mapped in the unpacked VM bundle.

For source-only notebooks, build the private package on the local PC using `python -m scripts.build_v3_notebooks --private` **after preparing the data**. Put both `runs/citta-v3.zip` and `runs/citta-v3.sha256` under MyDrive/CITTA_Large_V3. The public notebook templates contain no data or credentials. The generated private master contains the package and skips this upload. Back up prior outputs before rebuilding. Use a new runtime when the package changes. No public notebook link is assumed.

| Notebook number | Action |
| --- | --- |
| 00 | Control all stages and actions |
| 01 | Inspect GPU, runtime and verified checkpoint identity |
| 02 | Validate packed data, hashes and frozen tokenizer |
| 03 | Measure tokenizer efficiency and round trips |
| 04 | Continue pretraining |
| 05 | Supervised instruction training |
| 06 | Multi-turn conversational tuning |
| 07 | Multilingual tuning |
| 08 | Evaluate selected stage |
| 09 | Preview selected stage |
| 10 | Export and compare CPU precision |

For 08–10, set STAGE explicitly to the desired trained stage. Always verify the printed parent filename and counter. Train stages in order. The budget is the desired **total within that stage**, not an increment. Read the actual target counts with `data` before raising it. Tiny demonstration splits may require reducing the default budget. SFT masks user and system content. When possible, use the full supervised split to preserve the final EOS. Only move to the next stage after reviewing held-out quality and comparing baseline behavior.

## Recovery

Use a single writer. After interruption, use the same settings and target and run all again. Verified snapshots are tried newest first and the latest pointer is checked. If all published files for the stage are corrupt, restore a backup. To select a specific snapshot, set MANUAL_CHECKPOINT to its filename only. The newest stage with data takes precedence. A manual older selection cannot overwrite previous snapshots. Never silently substitute data or a different optimizer.

Use `ACTION="recovery"` for isolated probes of synthetic OOM, interrupted publication, corrupt weights, missing data, wrong version, tokenizer damage, unstable loss and reported full storage. These are fault injections. Test real interruption by reconnecting after a verified pilot, rerunning the same budget and checking that the global step is unchanged, then increasing the target and checking the next saved cursor. Do not force Colab to disconnect or fill Drive. No automatic reconnects are used.

The training dashboard accepts only `logs/<stage>/latest-metrics.json`. Never publish training inputs, notebook outputs containing private examples, checkpoints, access tokens or raw logs.
