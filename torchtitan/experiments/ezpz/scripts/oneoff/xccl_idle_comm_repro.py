# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Standalone repro: does an XCCL collective segfault after a long gloo-only idle?

Aurora 20B-256 resume on the merged tree (job 9173081, 4N x 12, torch 2.16
venv): the replica-aware checkpoint load ran ~94 min with its DCP coordination
on a gloo group and no XCCL traffic. Right after it, two small world-group
all_reduces worked, then a 2,048 B/rank all_gather_into_tensor on the
``dp_shard`` subgroup (mesh ``dp_replicate 3 x dp_shard 16``) segfaulted on 26
ranks. A run with no load trains. This script keeps the mesh, the gloo idle and
the 2 KB gather, and drops the model and the checkpoint. Only torch is
required.

One arm per launch (REPRO_ARM), because a segfault ends the process:

  warm      H1, idle communicator breaks. Before the idle: one tiny
            all_gather_into_tensor on world, dp_replicate and dp_shard, so all
            three XCCL communicators exist. After: dp_shard 2 KB gather, then
            world 2 KB gather.
  newgroup  H2, communicator created after the idle crashes. Before: tiny
            gather on world only. After: build a NEW subgroup set with the
            dp_shard rank lists and use it first (2 KB gather), then the mesh
            dp_shard group (built before the idle, never used), then world.
  prod      9173081's order. Before: tiny gather on world only. After: two
            3-element float64 all_reduce(MAX) on world (the memory report),
            then dp_shard 2 KB gather, then world 2 KB gather.

warm crashes -> H1. warm passes, newgroup/prod crash -> H2 (a communicator
created after the idle). Everything passes at IDLE=5700 -> the gloo idle alone
does not reproduce it.

The idle is a gloo barrier plus a 1-element gloo all_reduce every
REPRO_TICK seconds (DCP coordination stand-in). Every post-idle collective
prints a line before and after it on every rank:
  XIDLE <arm> <op> before|after r<rank> ...

Mesh groups are built with the default PG's ``bound_device_id`` cleared, as
``xccl_split_group_workaround.py`` does in training: ProcessGroupXCCL has no
``supportsSplitting``, so the split_group path raises.

Launch (Aurora, one rank per tile, see xccl_idle_comm_repro.pbs):
  export ZE_FLAT_DEVICE_HIERARCHY=FLAT MASTER_ADDR=<first host> MASTER_PORT=29611
  export WORLD_SIZE=48 REPRO_ARM=warm REPRO_IDLE=60
  mpiexec --envall -n 48 --ppn 12 --hostfile <4 hosts> python xccl_idle_comm_repro.py
Env: REPRO_ARM (warm|newgroup|prod), REPRO_IDLE (seconds, default 5700, the
9173081 load time), REPRO_TICK (seconds, default 60), REPRO_REPLICATE
(dp_replicate degree, default 3 as in 9173081; dp_shard = world / replicate).
"""

import faulthandler
import math
import os
import socket
import time
from datetime import datetime, timedelta

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh

ARMS = ("warm", "newgroup", "prod")


def _env_int(*names: str) -> int:
    for name in names:
        if name in os.environ:
            return int(os.environ[name])
    raise RuntimeError(f"none of {names} set")


class _UnboundDevice:
    """Clear the default PG's bound_device_id so subgroups take new_group."""

    def __enter__(self):
        self.pg = dist.distributed_c10d._get_default_group()
        self.saved = getattr(self.pg, "bound_device_id", None)
        self.pg.bound_device_id = None

    def __exit__(self, *exc):
        self.pg.bound_device_id = self.saved


def main() -> None:
    faulthandler.enable()
    arm = os.environ.get("REPRO_ARM", "prod")
    if arm not in ARMS:
        raise ValueError(f"REPRO_ARM={arm!r}, expected one of {ARMS}")
    idle = int(os.environ.get("REPRO_IDLE", "5700"))
    tick = int(os.environ.get("REPRO_TICK", "60"))
    rank = _env_int("RANK", "PMI_RANK", "PALS_RANKID")
    world = _env_int("WORLD_SIZE", "PMI_SIZE")
    local_rank = _env_int("LOCAL_RANK", "PALS_LOCAL_RANKID", "MPI_LOCALRANKID")
    replicate = int(os.environ.get("REPRO_REPLICATE", "3"))
    if world % replicate:
        raise ValueError(f"world {world} not divisible by REPRO_REPLICATE={replicate}")
    shard = world // replicate
    os.environ.setdefault("RANK", str(rank))
    os.environ.setdefault("WORLD_SIZE", str(world))
    host = socket.gethostname().split(".")[0]

    def log(msg: str, *, all_ranks: bool = False) -> None:
        if all_ranks or rank == 0:
            ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            print(f"[{ts}] r{rank:02d} {host} {msg}", flush=True)

    torch.xpu.set_device(local_rank)
    device = torch.device("xpu", local_rank)
    # Same init as ezpz.distributed in training: xccl, device_id bound, and the
    # 3600 s timeout 9173081 ran with (--comm.init-timeout-seconds).
    dist.init_process_group(
        "xccl",
        rank=rank,
        world_size=world,
        timeout=timedelta(seconds=3600),
        device_id=device,
    )
    with _UnboundDevice():
        # Unbound: with bound_device_id set, new_group(backend="gloo") asks
        # the gloo PG for an xpu backend and raises (9174829).
        gloo = dist.new_group(backend="gloo", timeout=timedelta(seconds=7200))
        mesh = init_device_mesh(
            "xpu", (replicate, shard), mesh_dim_names=("dp_replicate", "dp_shard")
        )
    groups = {
        "world": dist.group.WORLD,
        "dp_replicate": mesh.get_group("dp_replicate"),
        "dp_shard": mesh.get_group("dp_shard"),
    }
    log(
        f"XIDLE {arm} start world={world} mesh=dp_replicate {replicate} x dp_shard"
        f" {shard} idle={idle}s tick={tick}s torch={torch.__version__}"
    )

    def gather(group, numel: int) -> bool:
        n = dist.get_world_size(group)
        x = torch.ones(numel, device=device, dtype=torch.bfloat16)
        out = torch.empty(numel * n, device=device, dtype=torch.bfloat16)
        dist.all_gather_into_tensor(out, x, group=group)
        torch.xpu.synchronize()
        return bool((out == 1).all())

    def mem_all_reduce() -> bool:
        v = torch.tensor([1.0, 2.0, 3.0], device=device, dtype=torch.float64)
        dist.all_reduce(v, op=dist.ReduceOp.MAX)
        torch.xpu.synchronize()
        return v.tolist() == [1.0, 2.0, 3.0]

    def step(name: str, fn) -> None:
        log(f"XIDLE {arm} {name} before", all_ranks=True)
        t0 = time.monotonic()
        ok = fn()
        log(
            f"XIDLE {arm} {name} after ok={ok} dt={time.monotonic() - t0:.3f}s",
            all_ranks=True,
        )

    # Before the idle: which communicators exist.
    warm = ("world", "dp_replicate", "dp_shard") if arm == "warm" else ("world",)
    for name in warm:
        step(f"warm_{name}", lambda g=groups[name]: gather(g, 4))

    # Idle: gloo traffic only. Same tick count on every rank, so the last
    # barrier pairs up regardless of clock skew.
    n_ticks = math.ceil(idle / tick) if idle > 0 else 0
    t_idle = time.monotonic()
    log(f"XIDLE {arm} idle begin ticks={n_ticks}")
    probe = torch.ones(1)
    for i in range(n_ticks):
        time.sleep(min(tick, idle - i * tick))
        dist.barrier(group=gloo)
        dist.all_reduce(probe, group=gloo)
        probe.fill_(1)
        if i % 10 == 9 or i == n_ticks - 1:
            log(
                f"XIDLE {arm} idle tick {i + 1}/{n_ticks} t={time.monotonic() - t_idle:.0f}s"
            )
    log(f"XIDLE {arm} idle end t={time.monotonic() - t_idle:.0f}s")

    # After the idle.
    if arm == "newgroup":
        rows = mesh.mesh.tolist()
        log(f"XIDLE {arm} new_subgroups_by_enumeration begin rows={len(rows)}")
        with _UnboundDevice():
            new_shard, _ = dist.new_subgroups_by_enumeration(
                rows, timeout=timedelta(seconds=3600)
            )
        log(f"XIDLE {arm} new_subgroups_by_enumeration end")
        step("new_dp_shard_gather_2KB", lambda: gather(new_shard, 1024))
    if arm == "prod":
        step("world_all_reduce_1", mem_all_reduce)
        step("world_all_reduce_2", mem_all_reduce)
    step("dp_shard_gather_2KB", lambda: gather(groups["dp_shard"], 1024))
    step("world_gather_2KB", lambda: gather(groups["world"], 1024))

    dist.barrier(group=gloo)
    log(f"XIDLE {arm} done")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
