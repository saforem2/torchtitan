# Sunspot dense and looped AGPT pilot · 2026-12-02

Six arms completed 50 optimizer steps at `8056fbeab7e9910bbb781049506328f12371650b`. Each pair used one allocation, dense first, with 4,096 tokens per tile per update, seed 42, compilation disabled, and fresh weights. The 2B pair used Books. The 4B and 10B pairs used the two staged OLMo wiki shards.

![Matched throughput and memory](figures/pilot-measured.png)

| Arm | PBS job | Tiles | Seconds, steps 11–50 | Aggregate tok/s | Peak GiB/tile logged | Step 50 training loss | Hours/10B tokens* |
|---|---:|---:|---:|---:|---:|---:|---:|
| `agpt-2b` | `12486174` | 24 | 62 | 63,422 | 29.84 | 6.70839 | 43.8 |
| `agpt-2b-looped` | `12486174` | 24 | 54 | 72,818 | 24.81 | 6.90891 | 38.1 |
| `agpt-4b` | `12486176` | 24 | 87 | 45,197 | 27.74 | 7.82010 | 61.5 |
| `agpt-4b-looped` | `12486176` | 24 | 81 | 48,545 | 27.02 | 7.41605 | 57.2 |
| `agpt-10b` | `12486177` | 48 | 170 | 46,261 | 40.33 | 7.94056 | 60.0 |
| `agpt-10b-looped` | `12486177` | 48 | 159 | 49,461 | 38.03 | 7.92543 | 56.2 |

Throughput uses 40 updates × tiles × 4,096 tokens divided by elapsed time between the step 10 and step 50 log timestamps. Timestamps resolve to one second. Memory is the largest value printed by the metrics logger. The per-step CSV retains the trainer's printed throughput, TFLOP/s and MFU separately. *The 10B-token projection assumes the same mesh and steady-state throughput and excludes checkpoint, validation, queue and restart time. Step 50 loss is training cross-entropy from a single batch.

![Training loss across all 50 steps](figures/pilot-loss.png)

## Launch history and reproduction

- `12486085–12486088` exited 1 before step 1. All eight logs ended at MPI startup with `PMIX_Init returned -25`.
- The retry sourced the repository's pinned ezpz utilities, ran `ezpz_setup_job` and `ezpz_load_modules`, and launched with the `xpu-torch216-sync-5a7a622f16` Python runtime. PyTorch reported `2.16.0.dev20261015+xpu`.
- `12486174`, `12486176`, and `12486177` exited 0. Both arms in each allocation recorded steps 1–50 and exit 0.
- `12486178` exited 1. Both 20B arms hit `UR_RESULT_ERROR_OUT_OF_RESOURCES` during FSDP all-gather before logging step 1. Job `12486251` retries the pair at 96 tiles with 12-way sharding and eight replicas.
- Sunspot checkout: `/lus/tegu/projects/datascience/foremans/agpt-looped-8056fbeab`. Raw arm logs, commands, exit files, node lists and OLMo manifests are under `outputs/loop-pilot/<full PBS job ID>/`. The job scripts are `loop-pair-r2.pbs` and `loop-20b-r3.pbs`. Each arm has a `.cmd` file with its exact launch command.
- Launch example from that checkout: `/opt/pbs/bin/qsub -N loop-2b-r2 -l select=2 -v SIZE=2b loop-pair-r2.pbs`. Set `SIZE=4b` on two nodes or `SIZE=10b` on four. Use eight nodes for the 20B retry.
- Held-out loss and perplexity require a separate validation stream and matched evaluation tokens. These short runs had checkpointing disabled. The longer campaign needs a checkpoint/resume test and a verified held-out split.

## Checkpoint recovery test

PBS job `12486252` tests dense and looped 2B on two Sunspot nodes. Each arm starts from fresh weights, saves a full native checkpoint at step 5, then starts a second process against the same checkpoint directory with a step cap of 10. Success requires the load record, steps 6–10, full checkpoint metadata, and zero process exits. This run uses a short test schedule. The pilot 2B logs also show the configured 200-step warmup clamped to the 50-step run length.

## December 2 follow-up

Both 2B arms in `12486252` loaded their own `step-5` checkpoint, logged steps 6–10 and saved step 10. PBS exit 0. This verifies restart and forward progress. Exact numerical replay would require an uninterrupted control.

Dense job `12486261` and looped job `12486262` target **100,073,472 tokens per arm** from fresh weights (1,018 steps × 98,304 tokens). Each requests two nodes. Both use seed 42, native checkpointing and eight validation batches at steps 509 and 1,018 on the Books validation split. The LR schedule is sized for this standalone experiment. The next section records the measured validation loss and perplexity.

Both 20B arms in `12486251` exited before the first step with the same Level Zero resource error after reducing the shard group to 12. Job `12486263` tests tensor parallel degree 2 on eight nodes, keeping context and tokens per DP rank fixed within the pair. Tensor parallelism halves the number of DP ranks and therefore the global token batch relative to the previous 20B launch.

## 2B validation at 100M tokens

Jobs `12486261` (dense) and `12486262` (looped) each completed 1,018 steps and exited 0. The Books split was `95,5,0` with `serve_validation=true` on the validator. At 50,036,736 tokens validation losses were 4.2147 and 4.2246. At 100,073,472 tokens they were 3.7638 and 3.8047. Perplexities computed from the printed final losses were 43.11 and 44.91. PBS walltimes were 28m55s and 28m37s. Each result covers one seed and eight validation batches per evaluation.

![Held-out Books comparison at 50M and 100M tokens](figures/quality-100m.png)

Jobs `12486280` and `12486281` start fresh with a matched 10,173-step schedule (1,000,046,592 tokens per arm), two nodes each, and evaluation every 1,018 steps. Launcher: `loop-quality-1b.pbs`. For 20B, TP2 job `12486263` recorded a dense Level Zero resource failure and looped step 14 with training loss 133.71216. The 20B pair has no valid speed or quality comparison.

## 1B-token 2B comparison

Both arms finished 10,173 steps on 24 Sunspot tiles and exited 0. Dense job `12486280` used 4h40m40s. Looped job `12486281` used 4h25m20s. Looped finished 15m20s earlier (5.5% less PBS wall time). Both jobs used the same 98,304 tokens per step and seed 42.

The last scheduled validation was step 9,162. Dense Books cross-entropy was 2.9769 and looped was 3.0021. Dense led from step 3,054 through the last evaluation. At the final training step, loss was 2.90342 dense and 2.93423 looped. The eval interval of 1,018 did not divide the step cap. The final checkpoint therefore has no endpoint validation measurement in these logs.

![Dense and looped training loss, gradient norm and held-out perplexity](figures/quality-1b.png)

[All optimizer steps and validation measurements](quality-1b.csv). The first two panels use nonoverlapping 100-step medians with a final partial window. The validation panel starts at the 100M-token evaluation. Raw logs on Sunspot are under the checkout's `outputs/loop-pilot/<full PBS job ID>/`. Reproduce with `launchers/loop-quality-1b.pbs`, setting `MODEL=agpt-2b` or `MODEL=agpt-2b-looped`.

20B TP2 job `12486263` exited 1. Dense failed with a Level Zero resource error. Looped reached step 50 with training loss 60.38750 and gradient norm 1788.9564. This pair yields no matched throughput or quality estimate.

## 100B-token FineWeb-Edu campaign

Training starts from fresh weights at `6762bbf9b2faf047649fffcecf49c0228b60221c`. Sunspot jobs `12486382` (dense) and `12486383` (looped) each request two nodes. The target is 1,017,300 updates per arm at 98,304 tokens/update. Seed 42 fixes the manifest ordering and training seed. Both arms read the same 136 FineWeb-Edu parquet shards and evaluate on the same four reserved shards. The token target counts training tokens consumed, including any repeated passes. Each arm logs loss and gradient norm per update and requests eight validation batches every 10,173 updates, including the endpoint.

The first segment requests 40 minutes and exercises validation and native checkpointing. Each successful segment checks for an advancing checkpoint with DCP metadata before submitting its successor. Subsequent segments request 24 hours. Each arm has its own checkpoint directory and per-job logs under `/lus/tegu/projects/datascience/foremans/agpt-fineweb-100b/<source SHA>/<config>/`. Submission confirms scheduling. Training and restart behavior on this corpus require compute-node logs.

### FineWeb validation recovery

Jobs `12486382` and `12486383` each logged optimizer step 1, then exited 1 when validation called `pop` on a Grain `TokenizedTrainingMicrobatch`. No successor was submitted. Commit `ed43637bcb` sends typed microbatches through their native device-transfer method and preserves the BlendCorpus mapping path.

The two-node retries, dense `12486393` and looped `12486394`, completed step-1 held-out validation at 12.9161 and 12.8944 cross-entropy respectively. Both subsequently logged optimizer step 25, with training loss 8.91399 dense and 8.83954 looped. These early values verify the training and validation paths. The first scheduled comparison after startup is step 10,173 (1,000,046,592 training tokens per arm).

### First automatic continuation

Both short segments exited 0. Dense job `12486393` saved step 114 and submitted `12486395`, which loaded that checkpoint and logged step 115. Looped job `12486394` saved step 121 and submitted `12486396`, which loaded step 121 and logged step 122. Both successor allocations have 24-hour walltimes and two nodes each. The December 3 check found dense at step 312 and looped at step 335. The next matched validation is step 10,173.

### Five billion FineWeb training tokens per arm · December 4

Dense had lower held-out cross-entropy at all five matched evaluations from 1B through 5B tokens. At step 50,865 the losses were 3.4127 dense and 3.4681 looped. Across the 1B–5B interval, dense took 17h05m48s and looped took 15h57m49s between logged validations. Both used 24 tiles. This is one seed with eight validation batches per evaluation.

![FineWeb training loss, gradient norm and held-out perplexity through 5B tokens](figures/fineweb-5b.png)

[Plotted measurements](fineweb-5b.csv). Training panels use medians in consecutive 500-step windows with a final partial window. Each arm contributed all 50,865 steps. Validation perplexity is the exponential of the logged four-decimal loss. The live jobs at the check were dense `12486395` and looped `12486396`, both running.
