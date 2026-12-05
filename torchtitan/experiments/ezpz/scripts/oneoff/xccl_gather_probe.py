# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Per-rank comm env + allgather integrity probe (merged-tree 20B bisect).

Run under ``ezpz launch`` (or plain ``mpiexec``) on the nodes to test. Rank 0
prints the runtime versions (torch, oneCCL, Level Zero, driver) and the
CCL/FI/ZE env, then every rank checks, for each payload size:

1. ``dist.all_gather`` of a uint8 tensor with a per-rank pattern (the
   transport ``all_gather_object`` uses), and ``dist.all_gather_into_tensor``
   of the same tensor. No pickling.
2. ``dist.all_gather_object`` of a bytes payload of the same size.

DCP's load gathers plans and read results with ``all_gather_object``; a bad
size header there showed up as a 6.16e9 GiB allocation (9165204) or a
truncated pickle (9167096, 9167394).

Usage: python xccl_gather_probe.py <out_dir>
Env: PROBE_TAG (label for this run), PROBE_SIZES (bytes, "," or ":" separated),
PROBE_RAGGED=1 (object payload nbytes + rank, unequal across ranks, as in the
first probe runs 9167314/9167394), PROBE_ORDER=object_first (object gathers
before the tensor gathers, so the first large collective is an object
gather).
"""

import importlib.metadata
import json
import os
import socket
import sys

import ezpz
import torch
import torch.distributed as dist

_PREFIXES = ("CCL_", "FI_", "ZE_", "MPICH_", "UR_", "SYCL_", "TORCH_", "PALS_")
_LIBS = ("libccl", "libze_loader", "libze_intel_gpu", "libmpi", "libsycl", "libfabric")
_DEFAULT_SIZES = "8,1048576,4194304,8388608,16777216,33554432,67108864"


def _versions() -> dict:
    out = {
        "torch": torch.__version__,
        "torch.version.xpu": getattr(torch.version, "xpu", None),
    }
    try:
        out["driver"] = torch.xpu.get_device_properties(0).driver_version
    except Exception as e:  # noqa: BLE001
        out["driver"] = repr(e)
    for dist_name in (
        "oneccl",
        "oneccl_devel",
        "oneccl_bind_pt",
        "intel_sycl_rt",
        "pyzes",
    ):
        try:
            out[f"pip:{dist_name}"] = importlib.metadata.version(dist_name)
        except importlib.metadata.PackageNotFoundError:
            pass
    libs = set()
    with open("/proc/self/maps") as f:
        for line in f:
            path = line.split()[-1]
            if any(os.path.basename(path).startswith(name) for name in _LIBS):
                libs.add(os.path.realpath(path))
    out["loaded_libs"] = sorted(libs)
    return out


def _pattern(rank: int, nbytes: int, device: torch.device) -> torch.Tensor:
    return (
        (torch.arange(nbytes, device=device, dtype=torch.int64) + 7 * rank) % 251
    ).to(torch.uint8)


def main() -> None:
    out_dir = sys.argv[1]
    tag = os.environ.get("PROBE_TAG", "default")
    # ":" also separates, since qsub -v cannot carry commas inside a value.
    sizes = [
        int(s)
        for s in os.environ.get("PROBE_SIZES", _DEFAULT_SIZES)
        .replace(":", ",")
        .split(",")
    ]
    ragged = os.environ.get("PROBE_RAGGED", "0") == "1"
    object_first = os.environ.get("PROBE_ORDER", "tensor_first") == "object_first"
    rank = ezpz.setup_torch()
    world = dist.get_world_size()
    device = torch.device("xpu", torch.xpu.current_device())
    host = socket.gethostname().split(".")[0]
    env = {k: v for k, v in sorted(os.environ.items()) if k.startswith(_PREFIXES)}

    gathered = [None] * world
    dist.all_gather_object(gathered, (host, env))
    if rank == 0:
        versions = _versions()
        with open(os.path.join(out_dir, f"probe-{tag}.json"), "w") as f:
            json.dump(
                {
                    "versions": versions,
                    "env": {str(r): g for r, g in enumerate(gathered)},
                },
                f,
                indent=1,
            )
        print(f"PROBE[{tag}] world={world} versions={json.dumps(versions)}")
        print(f"PROBE[{tag}] env rank0: {json.dumps(env)}")
        keys = sorted({k for _, e in gathered for k in e})
        diff = [k for k in keys if len({str(e.get(k)) for _, e in gathered}) > 1]
        print(f"PROBE[{tag}] env: {len(keys)} keys, differ across ranks: {diff}")

    def report(kind: str, nbytes: int, bad: list[int]) -> int:
        flags = torch.tensor([len(bad)], device=device)
        dist.all_reduce(flags)
        total = int(flags.item())
        if bad:
            print(
                f"PROBE[{tag}] BAD {kind} nbytes={nbytes} rank={rank} host={host} bad_src={bad[:12]}"
            )
        if rank == 0:
            print(
                f"PROBE[{tag}] {kind} nbytes={nbytes} {'PASS' if total == 0 else f'FAIL bad_reports={total}'}"
            )
        return total

    def tensor_gathers() -> None:
        # 1. Plain tensor allgathers: transport only, no pickling.
        for nbytes in sizes:
            mine = _pattern(rank, nbytes, device)
            expected = [_pattern(r, nbytes, device) for r in range(world)]
            outs = [
                torch.empty(nbytes, dtype=torch.uint8, device=device)
                for _ in range(world)
            ]
            dist.all_gather(outs, mine)
            report(
                "all_gather",
                nbytes,
                [r for r in range(world) if not torch.equal(outs[r], expected[r])],
            )
            flat = torch.empty(world * nbytes, dtype=torch.uint8, device=device)
            dist.all_gather_into_tensor(flat, mine)
            chunks = flat.view(world, nbytes)
            report(
                "all_gather_into_tensor",
                nbytes,
                [r for r in range(world) if not torch.equal(chunks[r], expected[r])],
            )
            del outs, flat, chunks, expected

    def object_gathers() -> None:
        # 2. Object gathers. A rank that fails to unpickle has finished both
        # collectives inside all_gather_object, so all ranks still meet in
        # report(); stop at the first failing size.
        for nbytes in sizes:
            extra = rank if ragged else 0
            payload = (rank, nbytes, bytes([rank % 251]) * (nbytes + extra))
            got = [None] * world
            bad: list[int] = []
            try:
                dist.all_gather_object(got, payload)
                bad = [
                    r
                    for r, g in enumerate(got)
                    if g is None
                    or g[0] != r
                    or g[1] != nbytes
                    or g[2] != bytes([r % 251]) * (nbytes + (r if ragged else 0))
                ]
            except Exception as e:  # noqa: BLE001
                print(
                    f"PROBE[{tag}] EXC all_gather_object nbytes={nbytes} rank={rank} host={host}: {type(e).__name__}: {e}"[
                        :300
                    ]
                )
                bad = [-1]
            if report("all_gather_object", nbytes, bad):
                return

    if rank == 0:
        print(f"PROBE[{tag}] ragged={ragged} object_first={object_first} sizes={sizes}")
    if object_first:
        object_gathers()
        tensor_gathers()
    else:
        tensor_gathers()
        object_gathers()
    dist.barrier()
    if rank == 0:
        print(f"PROBE[{tag}] done")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
