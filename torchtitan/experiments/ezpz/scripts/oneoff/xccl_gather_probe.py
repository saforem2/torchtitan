"""Per-rank comm env + all_gather_object integrity probe (merged-tree 20B bisect).

Run under ``ezpz launch`` on the same nodes as a failing DCP load. It records
the CCL/FI/ZE/MPICH env each rank sees after ``ezpz.setup_torch()`` and checks
that ``all_gather_object`` returns every rank's payload intact at sizes from a
few bytes to 64 MiB. DCP's end-of-read ``all_gather("read", ...)`` is an
``all_gather_object``; a bad size header there shows up as a huge allocation
(9165204) or a truncated pickle (9167096).

Usage: ezpz launch ... -- python xccl_gather_probe.py <out_dir>
"""

import json
import os
import socket
import sys

import ezpz
import torch
import torch.distributed as dist

_PREFIXES = ("CCL_", "FI_", "ZE_", "MPICH_", "UR_", "SYCL_", "TORCH_", "PALS_")


def main() -> None:
    out_dir = sys.argv[1]
    rank = ezpz.setup_torch()
    world = dist.get_world_size()
    host = socket.gethostname().split(".")[0]
    env = {k: v for k, v in sorted(os.environ.items()) if k.startswith(_PREFIXES)}

    gathered = [None] * world
    dist.all_gather_object(gathered, (host, env))
    if rank == 0:
        with open(os.path.join(out_dir, "probe-env.json"), "w") as f:
            json.dump({str(r): g for r, g in enumerate(gathered)}, f, indent=1)
        keys = sorted({k for _, e in gathered for k in e})
        diff = {
            k: sorted({str(e.get(k)) for _, e in gathered})
            for k in keys
            if len({str(e.get(k)) for _, e in gathered}) > 1
        }
        print(f"PROBE env: {len(keys)} keys, {len(diff)} differ across ranks")
        for k, vals in diff.items():
            print(f"PROBE env-diff {k}: {vals[:6]}")

    bad_total = 0
    for nbytes in (8, 1024, 1 << 20, 64 << 20):
        for trial in range(3):
            payload = (rank, nbytes, bytes([rank % 251]) * (nbytes + rank))
            got = [None] * world
            dist.all_gather_object(got, payload)
            bad = [
                r
                for r, g in enumerate(got)
                if g is None
                or g[0] != r
                or g[1] != nbytes
                or g[2] != bytes([r % 251]) * (nbytes + r)
            ]
            flags = torch.tensor([len(bad)], device=torch.device("xpu"))
            dist.all_reduce(flags)
            if rank == 0:
                print(f"PROBE gather nbytes={nbytes} trial={trial} bad_reports_sum={int(flags.item())}")
            bad_total += len(bad)
            if bad:
                print(f"PROBE BAD rank={rank} host={host} nbytes={nbytes} bad_src_ranks={bad[:12]}")
    dist.barrier()
    if rank == 0:
        print("PROBE done")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
