# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Standalone repro: all_gather_object corrupts payloads >= 32 MiB when ranks
send different sizes (Aurora, XCCL). Only torch is required.

torch.distributed.all_gather_object gathers the per-rank sizes, then calls
``input_tensor.resize_(max_size)`` on the device tensor that holds each rank's
pickle and all-gathers the padded tensors. With equal sizes the resize_ is a
no-op and everything passes; with unequal sizes it grows the tensor, and at
>= 32 MiB some receivers unpickle garbage (UnpicklingError, EOFError, or a
multi-exabyte allocation from a bad size header).

This script separates the steps, without pickling, for each size:

  A  resize_   single rank: frombuffer(pattern, n).to(xpu).resize_(n + k);
               is the n-byte prefix intact?
  B  ragged    each rank holds n + rank pattern bytes, resize_ to the max,
               all_gather_into_tensor; are all sources' prefixes intact?
               (exactly what all_gather_object does)
  C  copy      same payloads, but copied into a fresh torch.empty(max) buffer
               instead of resize_; then all_gather_into_tensor
  D  equal     n bytes on every rank, no resize; all_gather_into_tensor
  E  pad<k>    n + k bytes on EVERY rank (equal sizes, no resize), for each k
               in REPRO_PADS; separates per-rank byte alignment from ragged
               content
  F  bcast<k>  dist.broadcast of n + k bytes from rank 5 (the replica-aware
               load broadcasts replicated shards on the XCCL group)

Every check is reduced with an all_reduce, so all ranks stay in step.

Launch (Aurora, one rank per tile):
  export ZE_FLAT_DEVICE_HIERARCHY=FLAT MASTER_ADDR=$(head -1 $PBS_NODEFILE) MASTER_PORT=29511
  export WORLD_SIZE=$((NNODES*12))  # PALS sets PALS_RANKID but no world size
  mpiexec --envall -n $((NNODES*12)) --ppn 12 python xccl_ragged_allgather_repro.py
Env: REPRO_SIZES (bytes, "," or ":" separated; default 16, 32, 64 MiB),
REPRO_PADS (extra bytes for test E, same separators; default 1:2:4:8:47).
"""

import os
import socket
from datetime import timedelta

import torch
import torch.distributed as dist


def _env_int(*names: str) -> int:
    for name in names:
        if name in os.environ:
            return int(os.environ[name])
    raise RuntimeError(f"none of {names} set")


def _pattern(n: int, seed: int) -> torch.Tensor:
    return ((torch.arange(n, dtype=torch.int64) + 7 * seed) % 251).to(torch.uint8)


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
    host = socket.gethostname().split(".")[0]
    sizes = [
        int(s)
        for s in os.environ.get("REPRO_SIZES", "16777216,33554432,67108864")
        .replace(":", ",")
        .split(",")
    ]
    pads = [
        int(s)
        for s in os.environ.get("REPRO_PADS", "1,2,4,8,47").replace(":", ",").split(",")
    ]
    if rank == 0:
        print(
            f"REPRO world={world} torch={torch.__version__} xpu={getattr(torch.version, 'xpu', None)} "
            f"driver={torch.xpu.get_device_properties(0).driver_version} sizes={sizes}",
            flush=True,
        )

    def verdict(test: str, nbytes: int, bad: list[int]) -> None:
        count = torch.tensor([len(bad)], device=device)
        dist.all_reduce(count)
        if bad:
            print(
                f"REPRO BAD {test} nbytes={nbytes} rank={rank} host={host} bad_src={bad[:8]}",
                flush=True,
            )
        if rank == 0:
            print(
                f"REPRO {test} nbytes={nbytes} {'PASS' if int(count.item()) == 0 else f'FAIL bad_reports={int(count.item())}'}",
                flush=True,
            )

    for n in sizes:
        # A: resize_ alone.
        t = torch.frombuffer(
            bytearray(_pattern(n, rank).numpy().tobytes()), dtype=torch.uint8
        ).to(device)
        t.resize_(n + world)
        verdict(
            "A_resize", n, [] if torch.equal(t[:n].cpu(), _pattern(n, rank)) else [rank]
        )

        my_len = n + rank
        max_len = n + world - 1
        expected = [_pattern(n + r, r) for r in range(world)]

        def check(flat: torch.Tensor) -> list[int]:
            chunks = flat.view(world, max_len).cpu()
            return [
                r
                for r in range(world)
                if not torch.equal(chunks[r, : n + r], expected[r])
            ]

        # B: what all_gather_object does.
        src = torch.frombuffer(
            bytearray(_pattern(my_len, rank).numpy().tobytes()), dtype=torch.uint8
        ).to(device)
        src.resize_(max_len)
        out = torch.empty(world * max_len, dtype=torch.uint8, device=device)
        dist.all_gather_into_tensor(out, src)
        verdict("B_ragged_resize", n, check(out))

        # C: same payloads, fresh padded buffer instead of resize_.
        buf = torch.zeros(max_len, dtype=torch.uint8, device=device)
        buf[:my_len].copy_(_pattern(my_len, rank).to(device))
        out = torch.empty(world * max_len, dtype=torch.uint8, device=device)
        dist.all_gather_into_tensor(out, buf)
        verdict("C_ragged_copy", n, check(out))

        # D: equal sizes, no resize.
        eq = _pattern(n, rank).to(device)
        out = torch.empty(world * n, dtype=torch.uint8, device=device)
        dist.all_gather_into_tensor(out, eq)
        chunks = out.view(world, n).cpu()
        verdict(
            "D_equal",
            n,
            [r for r in range(world) if not torch.equal(chunks[r], _pattern(n, r))],
        )
        # E: equal sizes on every rank, per-rank byte count n + k.
        for k in pads:
            m = n + k
            eq = _pattern(m, rank).to(device)
            out = torch.empty(world * m, dtype=torch.uint8, device=device)
            dist.all_gather_into_tensor(out, eq)
            chunks = out.view(world, m).cpu()
            verdict(
                f"E_pad{k}",
                n,
                [r for r in range(world) if not torch.equal(chunks[r], _pattern(m, r))],
            )
        # F: broadcast, n + k bytes from a non-zero source.
        src_rank = 5 % world
        for k in pads:
            m = n + k
            b = (
                _pattern(m, src_rank).to(device)
                if rank == src_rank
                else torch.empty(m, dtype=torch.uint8, device=device)
            )
            dist.broadcast(b, src=src_rank)
            verdict(
                f"F_bcast{k}",
                n,
                [] if torch.equal(b.cpu(), _pattern(m, src_rank)) else [src_rank],
            )
        del t, src, buf, eq, out, b

    dist.barrier()
    if rank == 0:
        print("REPRO done", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
