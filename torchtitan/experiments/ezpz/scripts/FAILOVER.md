# Failover -- code-adjacent quickref

> **Canonical reference:**
> [`docs/guides/bad-node-failover.md`](../docs/guides/bad-node-failover.md).
> This file is a pointer plus one-liner usage.

**Production does not run any script in this directory.** It runs
[`submit/aurora/umbrella-20261130.pbs`](../submit/aurora/umbrella-20261130.pbs)
(multi-seat, pinned worktrees, `ezpz launch --auto-retry` per seat plus a
relaunch supervisor). To run one production chain alone, submit the umbrella
with `MULTI_ONLY=<seat>`; see [`submit/README.md`](../submit/README.md).

## Files in this directory

| File | Purpose |
|---|---|
| `submit_agpt_{2b,20b,80b}_autoretry.sh` | Single-chain submitters on **native** `ezpz launch --auto-retry`. Run the submitting checkout with HEAD's flags (token-unit batch flags, `--optim.lr-scheduler.*`), so they need a torch >= 2.16 `.venv` on HEAD. 2B/20B defaults match the umbrella seats (`_real` flavor, SophiaG `2.28e-5`, constant LR, `IDLE_TIMEOUT=3600`); `INITIAL_LOAD=<abs step-N>` forks from a DCP step. 80B defaults to the TP=4/LBS=1/AdamW corner and warns at `dp_degree>186`. |
| `train_agpt_{2b,20b,80b}_venv.sh` | Interactive launchers inside an existing allocation (HEAD flags, sync checkpointing, `_real` flavor for 2B/20B). |
| `failover_lib.sh` | Legacy bash library (`failover_init`, `failover_yeet_all`, `failover_swap_in`, `failover_swap_one_blind`, `failover_run`). |
| `scrape_bad_nodes.py` | Extracts bad-node hostnames from a training log; used by `failover_run`. |

`failover_lib.sh` and `scrape_bad_nodes.py` stay here: `tests/failover/run_tests.sh`
sources them, and its 9 fixtures are the failure-taxonomy reference.

Archived 2026-12-04 (old flags, not maintained, kept for history): the earlier
multi-chain umbrellas (`submit_agpt_multi_autoretry.sh`,
`smoke_multi_autoretry.sh`, `submit_agpt_multi_aurora_venv_failover.sh`, the
`*_ezpz0292.pbs` wrappers) in
[`legacy/umbrella-2026-08-10/`](legacy/umbrella-2026-08-10/README.md), and the
bash-failover wrappers `submit_agpt_{2b,20b,80b}_aurora_venv_failover.sh` in
[`legacy/failover-bash-2026-06/`](legacy/failover-bash-2026-06/README.md).

## One-liner usage

```bash
# Native auto-retry, Aurora (PBS headers default to AuroraGPT/prod/flare).
# select = active + spare; --spare-nodes auto uses the rest.
qsub -l select=522 -l walltime=12:00:00 -v NHOSTS_TRAIN=512 \
    submit_agpt_2b_autoretry.sh

# 20B fork from an explicit DCP step; on HEAD add replicate 3 to avoid the
# padded-Shard(0) OOM (journal 2026-11-16).
qsub -l select=260 -l walltime=12:00:00 \
    -v NHOSTS_TRAIN=256,INITIAL_LOAD=/abs/path/step-N,EXTRA_ARGS=--parallelism.data-parallel-replicate-degree=3 \
    submit_agpt_20b_autoretry.sh

# Sunspot: override the #PBS directives (qsub flags beat #PBS).
qsub -A datascience -q workq -l filesystems=tegu:home \
    -l select=14 -l walltime=12:00:00 -v NHOSTS_TRAIN=12 \
    submit_agpt_2b_autoretry.sh

# 80B native auto-retry: TP=4/LBS=1/AdamW default; keep dp_degree<=186
# (62 active nodes, GBS=372 via GAS=2). Script warns past that.
qsub -l select=64 -l walltime=12:00:00 \
    -v NHOSTS_TRAIN=62,MAX_FAILOVER_RETRIES=2,GAS=2 \
    submit_agpt_80b_autoretry.sh
```

See [`docs/guides/bad-node-failover.md`](../docs/guides/bad-node-failover.md)
for the design, detected failure modes, and limitations (silent hangs are not
handled; oneCCL warning dumps keep a hung seat's log fresh, so the idle
watchdog does not fire).
