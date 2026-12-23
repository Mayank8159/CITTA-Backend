# Large V3 continuation and recovery

## Knowledge branch from 50M to 51M

Run `python -m scripts.build_v3_knowledge` from the project root with the private source snapshot, V2 manifests, V2 arrays and original V3 pilot data present. The private output is `runs/CITTA_V3_Knowledge_51M.ipynb`. In a fresh free Colab GPU runtime run all cells. The original checkpoint and marker must remain at `MyDrive/CITTA-V2/large-v2-100m-mix-v1/`. The new branch writes to `MyDrive/CITTA_V3_Knowledge_51M/`. Keep at least 1,384,217,728 bytes available per new snapshot. Leave the V3 conversation branch at step 3815 intact for comparison.

The first budget is 1,000,000 additional next-token targets in 245 updates. A normal run ends at step 3299 and 51,000,000 cumulative targets. The counter excludes the separate chat experiments. Rerunning with the same immutable manifest resumes the latest valid branch checkpoint or skips an already completed budget. Preserve the original notebook for recovery. Compare initial and final knowledge validation loss and frozen V2 retention. Reserve the test set. This run cannot establish chat quality.

The 500M goal requires another 449M targets after this stage. The current shard has only 143 surplus targets. Additional stages require newly screened corpora, a checked transition between manifests and a reviewed learning-rate schedule. Do not replay this shard or raise this notebook's budget to 500M.

## Training decisions

The only accepted starting file is the checksum-pinned Large V2 full checkpoint at step 3054 and 50 million processed targets. V3 retains the model dimensions, byte-level tokenizer, token IDs, tied embeddings and 512-token context. There is no validated longer context. RoPE extrapolation alone cannot establish quality at 1,024 or 2,048 tokens. Measure copy fidelity, answer relevance and loss by position before training longer sequences. The current API and pipeline do not promise those lengths.

V2 finished a cosine schedule with a final learning rate near 2.05e-11. The new corpus and later supervised losses have different statistics. Each new stage therefore loads only the previous **weights and tokenizer**, preserves the cumulative counters and starts fresh AdamW, scaler, learning-rate schedule and fixed RNG seed. Within a stage, restore all these states, including scheduler token count, exact data cursor, CPU/CUDA and Python RNG, best step, historical metrics and EMA. The prepared order is fixed. The trainer has no runtime shuffle or NumPy RNG. A resumed run on a different device may use a smaller microbatch or a different precision and is not expected to be bit-identical. FP16 scaler values apply to FP16 only.

The validated input format is an immutable prepared memory-mapped shard per split. Stage counts include only supervised next-token targets. The pretraining reader packs up to eight 512-token windows per update. Supervised data uses one conversation per row with padding, causal attention, a final assistant target mask and EOS. All microbatches divide summed cross entropy by the actual supervised count across the entire update. This avoids overweighting short replies. The saved cursor permits a budget ending inside a row. On resume previously counted labels remain visible as context but incur no loss. The objective trains LM parameters. Unused auxiliary classifiers are not calibrated by this procedure.

## Profiles and budget

| GPU profile | Starting microbatch | Precision | V3 measurements |
| --- | ---: | --- | --- |
| Tesla T4 | 2 | FP16 | Pending |
| L4 | 4 | BF16 if supported | Pending |
| A100 | 8 | BF16 if supported | Pending |

If free memory falls below the profile threshold the initial microbatch is one. CUDA OOM during forward/backward retries the same update with a smaller microbatch. Failed FP16 updates reduce the loss scale and retry. A repeated overflow, non-finite loss, sharp loss spike or irrecoverable OOM stops processing. An OOM during optimizer update or validation requires reloading the previous good checkpoint. Gradient norm is clipped to one. AdamW weight decay is 0.1 in pretraining and 0.01 in supervised stages. Initial peak rates are 1e-4 and 2e-5, with warmup over the first 100,000 supervised tokens followed by cosine attenuation toward a 10% floor. The pretraining horizon is 50M additional tokens and the supervised horizon is 1M. An optional bitsandbytes 8-bit AdamW path requires compatibility testing in a fresh Colab stage. Changing optimizer mid-stage is rejected.

After each save, inspect the measured throughput, tokens per hour, peak allocated bytes, update duration, checkpoint size, dataset array bytes and remaining session estimates. Timings exclude validation and Drive I/O. Session estimates assume the selected maximum training hours per session without interruption. Only the actual Colab runtime can report its quota. Hardware profiles are conservative starting choices.

The V2 T4 reference measured 10,659 training targets/s and 2,232,271,872 bytes of peak allocated memory during its last interval. At that historical speed, an additional 50M targets would require about 1.30 GPU-hours before overhead. This is an arithmetic reference for V2, not a V3 benchmark. For V3, estimate hours from remaining supervised targets divided by measured targets/s and 3,600. The experimental pretraining boundaries are 100M, 250M, 500M, 1B and 2B cumulative targets. The pilot does not supply this data volume. A larger, audited and versioned corpus and a verified data migration are required to scale beyond the prepared shard. The trainer will not automatically loop, substitute or mutate a shard to reach a target.

## Evaluation and recovery

Inspect the full initial validation on the current shard before adaptation. At each new checkpoint, compare the full same-stage validation and inspect generation samples. At the requested target and every major milestone, compare FP32 loss on the original 23,634 V2 validation targets against 2.965829919455287. This measures retention on the original split. Validation losses from other splits serve different purposes. Review held-out dialogue quality before advancing. Stop at a pilot or reduce the next budget if retention, relevance, mathematics or language quality degrades. No automatic promotion or production deployment occurs.

Local publication uses a temporary Colab directory, restricted weights-only deserialization, metadata validation, SHA-256, Drive copy to a unique partial file and checksum verification both before and after rename. Each verified snapshot has its own checksum and JSON sidecars. Latest, best and major milestone pointers refer to these immutable files without duplicating weights. Discovery scans snapshots in descending step order to recover from a stale pointer. No automatic deletion occurs. The helper `rotation_candidates(folder)` lists redundant verified snapshots only after checking protected pointers, excluding the two newest good files, best and major milestones. Back up and verify any files elsewhere before manually freeing space. Never remove an original or the only valid generation.

Run `python -m pytest tests/v3/test_colab.py -q` for local correctness checks without parameter training. Use the master notebook's recovery action for synthetic fault injection in Colab. A genuine interrupted and resumed Colab experiment, GPU profiling, quality evaluation, optimized checkpoint comparisons and production deployment remain pending.
