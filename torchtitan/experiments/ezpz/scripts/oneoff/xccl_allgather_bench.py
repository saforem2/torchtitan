# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Median wall time of XCCL all_gather_into_tensor per per-rank size.

Cost proxy for the oneCCL allgather env workarounds (AuroraBugTracking#203).
Launch exactly like xccl_ragged_allgather_repro.py (one rank per tile).
Env: BENCH_SIZES (per-rank bytes, ":" or "," separated), BENCH_ITERS
(timed iterations, default 20), BENCH_WARMUP (default 3).
Prints, on rank 0: BENCH nbytes=<n> median_ms=<m> p10_ms=<a> p90_ms=<b>
"""

import os
import statistics as st
import time
from datetime import timedelta

import torch
import torch.distributed as dist


def _env_int(*names: str) -> int:
    for name in names:
        if name in os.environ:
            return int(os.environ[name])
    raise RuntimeError(f"none of {names} set")


def main() -> None:
    rank = _env_int("RANK", "PMI_RANK", "PALS_RANKID")
    world = _env_int("WORLD_SIZE", "PMI_SIZE")
    local_rank = _env_int("LOCAL_RANK", "PALS_LOCAL_RANKID", "MPI_LOCALRANKID")
    os.environ.setdefault("RANK", str(rank))
    os.environ.setdefault("WORLD_SIZE", str(world))
    torch.xpu.set_device(local_rank)
    device = torch.device("xpu", local_rank)
    dist.init_process_group(
        "xccl", rank=rank, world_size=world, timeout=timedelta(seconds=600)
    )
    sizes = [
        int(s)
        for s in os.environ.get("BENCH_SIZES", "33554432:134217728")
        .replace(",", ":")
        .split(":")
    ]
    iters = int(os.environ.get("BENCH_ITERS", "20"))
    warmup = int(os.environ.get("BENCH_WARMUP", "3"))
    for n in sizes:
        src = torch.full((n,), rank % 251, dtype=torch.uint8, device=device)
        out = torch.empty(world * n, dtype=torch.uint8, device=device)
        times = []
        for i in range(warmup + iters):
            dist.barrier()
            torch.xpu.synchronize()
            t0 = time.perf_counter()
            dist.all_gather_into_tensor(out, src)
            torch.xpu.synchronize()
            dt = (time.perf_counter() - t0) * 1e3
            if i >= warmup:
                times.append(dt)
        # Every rank's worst-case time per iteration is what training waits on.
        t = torch.tensor(times, dtype=torch.float64, device=device)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        if rank == 0:
            v = t.cpu().tolist()
            q = st.quantiles(v, n=10)
            print(
                f"BENCH nbytes={n} median_ms={st.median(v):.3f} p10_ms={q[0]:.3f} p90_ms={q[-1]:.3f}",
                flush=True,
            )
        del src, out
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
