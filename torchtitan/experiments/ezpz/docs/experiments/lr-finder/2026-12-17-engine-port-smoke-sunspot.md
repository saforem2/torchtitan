# LR finder engine port: 2-node smoke (Sunspot, 2026-12-17)

Smoke of the `run_lr_finder()` changes on PR #150's branch
(`fix/ezpz-lrfinder-no-ckpt-moe-import-v2`), with checkpointing on and off,
against the real `FaultTolerantTrainer`. This is a plumbing check, not an LR
measurement.

## What it checks

Two bugs in the finder, both fixed in `8392bc344` (the tests guarding them
are in `d2182f58b`):

1. **Step double count.** The finder ran `trainer.step += 1`, and
   `engine.optim_step()` inside `train_step()` advanced the same counter again
   (the torchft base trainer's `step` property forwards to
   `engine.num_completed_steps`). The live GBS=768 10B sweep on the old code
   (Sunspot `12488664`) logs metrics step 136 at finder step 68, with negative
   tps.
2. **Wrong data generator.** The finder called `trainer.batch_generator`, a
   class-level alias in the torchft base bound to the *base*
   `microbatch_generator`. It skipped ezpz's override, which adds the
   first-fetch device sync needed for bit-exact resume.

The run below also covers the checkpoint-off path (`--checkpoint.no-enable`,
i.e. `config.checkpointer is None`).

## Run

| | |
|---|---|
| Job | Sunspot `12488690`, 2 nodes (24 XPU), `workq`, Exit_status 0 |
| Source | `d2182f58b61044de9811e8dd5d3118b4b46c59f5` (pinned via `LRF_EXPECTED_SHA`) |
| Config | `agpt_v2_2b_4k_olmo_mix`, AdamW, compile on |
| Shape | GBS 48 x 4096 tokens (LBS 2, GAS 1), 12 sweep steps, lr 1e-6 -> 1e-2, no warmup |
| Data | olmo-mix manifest `scratch/pr90-verify/olmo-mix-sunspot-dp24.txt` |
| Runtime | `frameworks/2026.1.0` + venv `rl-monarch-torch216-sync-20261112` (torch 2.16.0.dev20261015+xpu) |
| Checkout | `/lus/tegu/projects/datascience/foremans/scratch/pr150-lrf-smoke-20261217` |
| Job script | `/lus/tegu/projects/datascience/foremans/scratch/pr150-lrf-smoke.pbs` |

Both runs used `scripts/run_lr_finder.sh`, back to back in one allocation:

```bash
LRF_CHECKPOINT_ENABLE=1 LRF_CHECKPOINT_INTERVAL=4 LRF_DUMP_FOLDER=outputs/smoke_ckpt_on \
bash torchtitan/experiments/ezpz/scripts/run_lr_finder.sh
LRF_CHECKPOINT_ENABLE=0 LRF_DUMP_FOLDER=outputs/smoke_ckpt_off \
bash torchtitan/experiments/ezpz/scripts/run_lr_finder.sh
```

## Results

| Check | A: checkpointing on (interval 4) | B: checkpointing off |
|---|---|---|
| Launcher rc | 0 | 0 |
| Checkpoints | `step-4`, `step-8`, `step-12` (the double count would give 8/16/24) | none; logs `checkpointing disabled; this sweep is not resumable` |
| Metrics step vs finder step | equal (1, 2, ..., 11 logged), tps ~8.7k, never negative | equal, same |
| `lr_finder_data.csv` | 12 points + header | 12 points + header |
| LR scheduler | suspended for the sweep, restored after | same |
| W&B | [`7d7p8c5u`](https://wandb.ai/aurora_gpt/torchtitan.ezpz.train/runs/7d7p8c5u) | [`2sj7ldx6`](https://wandb.ai/aurora_gpt/torchtitan.ezpz.train/runs/2sj7ldx6) |

Both sweeps report `suggested LR = 1.00e-02`, the sweep's upper bound,
because the loss is still falling at the last of 12 points (smoothed 10.90).
That number means nothing about the 2B LR; the sweep was sized only to
exercise the code path.

A and B differ slightly at step 1 (loss 11.99496 vs 12.00828). They are two
fresh trainer processes without `debug.deterministic`, so this says nothing
about the port.

## Not covered

- Resuming from a mid-sweep checkpoint on hardware. The resume contract
  (`LRFinderState` cursor, RNG reseed, dataloader state) is covered only by
  `tests/test_lr_finder_resume.py` with a stand-in trainer.
- The finder still skips two steps that `train()` runs before loading a
  checkpoint: `maybe_install_flat_attention_compat` and `check_and_claim`.
  This predates the port.
