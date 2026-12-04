# `submit/` -- production umbrella + legacy v1 scripts

## Production: `aurora/umbrella-20261130.pbs`

All current Aurora production training is one multi-seat PBS job,
[`aurora/umbrella-20261130.pbs`](aurora/umbrella-20261130.pbs). Each seat runs
from its own pinned worktree on the node-local `frameworks/2026.1.0` image
with a Lustre uv overlay venv (nothing is yeeted), under `ezpz launch
--auto-retry` plus a per-seat relaunch supervisor and NaN stop.

| Seat (`MULTI_ONLY` index) | Chain | Active nodes / GBS | Pinned worktree |
|---|---|---|---|
| 0 | 20B 512N lineage, `-fixedpos` fork from `step-10800` | 256 / 12288 (LBS 2, GAS 2) | `dc6c150` |
| 1 | 20B 256N, `-fixedpos` | 256 / 6144 | `151f305` |
| 2 | 2B const-LR REAL fork, `-fixedpos` | 512 / 12288 | `151f305` |
| 3 | agpt-v2 4B, 4K seq, OLMo tokenizer, Grain | 512 / 6144 | `e106d3aac` |
| 4 | agpt-v2 10B, same | 512 / 6144 | `e106d3aac` |
| 5 | 20B fork from `step-3000`, `-fixedpos` | 256 / 12288 | `dc6c150` |

Seats 0/1/2/5 run `agpt_{20b,2b}_real` with SophiaG `2.28e-5`, constant LR,
blendcorpus `olmo-mix-1124`, validator on, and the legacy batch flags
(`CLI_DIALECT=legacy`, because the pins predate the #4121 token-flag fold).
Seats 3/4 run `agpt_v2_{4b,10b}_4k_olmo_mix` with AdamW (`1e-4` / `7e-5`,
both unverified), warmup 2000, constant LR, HSDP (`dp_shard=12`,
`dp_replicate=nnodes`), validator off.

Every seat resumes from the newest `step-*` in its own checkpoint dir. The
data position comes from the checkpoint's stored `consumed_samples`; the
`RESUME_SAMPLES_*` constants apply only to a checkpoint that stores `0`.

Check before every submit:

- `IDLE_TIMEOUT` defaults to `1800` in the script, which has killed 20B seats
  mid-load. Pass `-v IDLE_TIMEOUT=3600` (or more).
- Move NaN or empty `step-*` dirs out of each seat's dir (quarantine under
  `outputs/checkpoints-quarantine-<date>/`).
- `DRY_RUN=1` validates source pins, seeds, allocation and slices without
  launching anything.

### Running one chain alone (including the v2 4B/10B)

There is no separate single-chain script for the production configs. Use the
umbrella with `MULTI_ONLY` and size `select` to that seat's active + spare
nodes (spares default to 4 for 256N seats and 10 for 512N seats):

```bash
# 4B v2 alone: 512 active + 10 spare
qsub -l select=522 -v MULTI_ONLY=3,IDLE_TIMEOUT=3600 \
  torchtitan/experiments/ezpz/submit/aurora/umbrella-20261130.pbs

# 10B v2 alone
qsub -l select=522 -v MULTI_ONLY=4,IDLE_TIMEOUT=3600 \
  torchtitan/experiments/ezpz/submit/aurora/umbrella-20261130.pbs

# 20B 256N alone: 256 active + 4 spare
qsub -l select=260 -v MULTI_ONLY=1,IDLE_TIMEOUT=3600 \
  torchtitan/experiments/ezpz/submit/aurora/umbrella-20261130.pbs
```

The same source guards apply as for the full job: `REPO` must contain
`EXPECTED_PARENT`, each selected seat's worktree must sit at its pin with no
tracked edits, and both venvs plus the pinned ezpz utils (SHA-checked) must
exist. A queue below 2048 nodes is not boost-eligible; set `-q` as needed.

A small functional test of a v2 seat: `SMOKE=1` with `NNODES_V2_4B` /
`GBS_V2_4B` overridden and `CKPT_V2_4B` pointed outside
`outputs/checkpoints/` (the script refuses otherwise). The manifest's file
count and the GBS must divide `nnodes * 12`; the script checks both.

### Other scripts under `aurora/`

| File | Status |
|---|---|
| `umbrella-20261120.pbs`, `umbrella-20261116.pbs`, `umbrella-2088n-20261109.pbs`, `seat-autoretry-20261111.pbs`, `submit-seats-20261111.sh` | Earlier umbrella / per-seat revisions, kept as the exact copies those jobs ran |
| `followup-umbrella-boost-20261020.pbs` | October boost umbrella, historical |
| `submit_agpt_dense_moe_256n_50k.pbs`, `submit_agpt_moe_full_sonic_2n_1100.pbs`, `freeze_matched_dense_moe_2n_1100.py` | Dense-vs-MoE comparison runs |
| `submit_agpt_{2b,20b}{,_n512,_n1024}.sh`, `submit_benchmark_80b.sh` | Legacy v1, see below |

## Single-chain scripts under `scripts/`

`scripts/submit_agpt_{2b,20b,80b}_autoretry.sh` run one chain under `ezpz
launch --auto-retry` from the checkout you submit from, with HEAD's flags
(token-unit batch flags, `--optim.lr-scheduler.*`). On HEAD they need a torch
>= 2.16 venv; production stays on the umbrella pins until a node-local 2.16
runtime exists. Their 2B/20B defaults match the umbrella seats (flavor, LR,
optimizer, constant LR, `IDLE_TIMEOUT=3600`); `INITIAL_LOAD=<abs step-N>`
forks from a DCP step. See [`../scripts/FAILOVER.md`](../scripts/FAILOVER.md).

## Legacy v1 scripts (`aurora/*.sh`, `sunspot/*.sh`)

> **Status: legacy / historical.** Kept to reproduce or inspect the v1
> bf16-master runs; linked from the v1 sections of the per-node-count READMEs
> under `docs/production/agpt/`.

These use the **torch 2.10 conda stack** (`ezpz_setup_env`,
`frameworks/2025.3.1`) and were the production driver until 2026-04-29. They
produced every v1 trajectory (bf16 master, frozen RMSNorm); see
[`../docs/guides/training-dtype-bf16-norm-freeze.md`](../docs/guides/training-dtype-bf16-norm-freeze.md).
They pass the pre-#4121 batch flags and do not run on HEAD.

| File | What it ran |
|------|-------------|
| `aurora/submit_agpt_2b.sh` | v1 2B at 256N |
| `aurora/submit_agpt_2b_n512.sh` | v1 2B at 512N |
| `aurora/submit_agpt_2b_n1024.sh` | v1 2B at 1024N |
| `aurora/submit_agpt_20b.sh` | v1 20B at 256N |
| `aurora/submit_agpt_20b_n512.sh` | v1 20B at 512N |
| `aurora/submit_agpt_20b_n1024.sh` | v1 20B at 1024N |
| `aurora/submit_benchmark_80b.sh` | v1 80B benchmark sweep |
| `sunspot/*` | Sunspot mirrors of the same v1 scripts |
