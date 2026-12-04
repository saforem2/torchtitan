# DRAFT upstream issue: `dcp.load` reads HSDP-replicated shards once per replica

> Status (2026-12-04): **draft, not filed.** Target: `pytorch/pytorch`,
> `torch.distributed.checkpoint`. The local workaround is
> [`replica_aware_load.py`](../../replica_aware_load.py), merged via PR #118
> (`924b3b80f7`) and tracked in #114. File this only after the user approves
> the text.

## Problem

Under HSDP (`dp_replicate > 1`), every replica of a shard needs the same
checkpoint chunk. `dcp.load` has each rank read its own copy, so storage reads
scale with `dp_replicate`.

## Measured impact

AuroraGPT 4B on Aurora at 512 nodes (`dp_shard=12`, `dp_replicate=512`):
- 56.85 GB of model and optimizer state is read 512 times, about 29 TB.
- The load stalls past a 3600 s idle watchdog (umbrella `9094039`).

The 10B model reads about 59 TB. Evidence:
[guides/known-bugs/dcp-load-stall-6144-ranks.md](../guides/known-bugs/dcp-load-stall-6144-ranks.md).

## Workaround measured

A planner reads replicated DTensors only on `dp_replicate` coordinate 0, then
broadcasts along `dp_replicate` before Stateful `load_state_dict`. The 512N 4B
load drops to 614 s (`9107456`, journal 2026-11-30).

To place the broadcast between the read and the Stateful restore, the
workaround has to copy `dcp.load`'s Stateful handling, because `dcp.load` calls
`load_state_dict` before returning. It also copies the non-HF branch of
torchtitan's `CheckpointManager._load_checkpoint`.

## Ask

One of:
- a `dcp.load` option to read replicated shards once per replicate group and
  broadcast them, or
- a planner hook that runs after the read and before Stateful
  `load_state_dict`, so that a custom planner can do the broadcast without
  re-implementing `dcp.load`.

## Repro

`tests/test_replica_aware_load.py` (2x2 HSDP mesh, CPU/gloo) shows that the
skipped reads restore exactly.
