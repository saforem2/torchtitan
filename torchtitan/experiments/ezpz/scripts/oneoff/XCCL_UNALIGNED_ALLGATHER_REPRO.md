# oneCCL allgather corrupts unaligned chunks >= 32 MiB across > 2 nodes (Aurora)

Filed as [argonne-lcf/AuroraBugTracking#203](https://github.com/argonne-lcf/AuroraBugTracking/issues/203) (2026-12-05).

## Summary

On Aurora, `torch.distributed.all_gather_into_tensor` over the XCCL backend
returns corrupted data when, at the same time:

- the per-rank byte count is >= 32 MiB (2^25), and
- the per-rank byte count is not a multiple of 4, and
- the group spans more than 2 nodes (4 and 8 nodes fail; 1 and 2 nodes pass).

The corrupted chunks are exactly the sources whose offset in the output
buffer (`src_rank * per_rank_bytes`) is not 4-byte aligned, and they are wrong
only on some receivers (local ranks 0, 4, 8 of every node). Setting
`CCL_ALLGATHERV` (and `CCL_ALLGATHERV_SCALEOUT`) to `direct`, `naive`, `ring`
or `multi_bcast` makes every case pass. `CCL_OP_SYNC=0/1` has no effect.

It reproduces on both the production runtime (`frameworks/2026.1.0`, torch
`2.13.0a0+gitcf30153`) and a torch `2.16.0.dev20261015+xpu` venv. Both load
the same system oneCCL, `/opt/aurora/26.181.0/oneapi/ccl/2022.1/lib/libccl.so.1.0`.

`torch.distributed.all_gather_object` hits it whenever the largest pickled
object is >= 32 MiB and its length is not a multiple of 4: it pads every
rank to `max_object_size` and all-gathers `max_object_size` bytes per rank.
Receivers then fail to unpickle (`UnpicklingError: invalid load key`,
`EOFError: Ran out of input`) or read a garbage size header (one run asked
for a 6,155,306,277 GiB allocation).

## Repro

`xccl_ragged_allgather_repro.py` (this directory), torch only. On a 4-node
Aurora allocation:

```bash
# production runtime
module load frameworks/2026.1.0
export ZE_FLAT_DEVICE_HIERARCHY=FLAT
export MASTER_ADDR=$(head -1 "$PBS_NODEFILE") MASTER_PORT=29511
export WORLD_SIZE=48            # PALS sets PALS_RANKID but no world size
export REPRO_SIZES=33449574:33554432 REPRO_PADS=1:2:4:8:47
mpiexec --envall -n 48 --ppn 12 --hostfile "$PBS_NODEFILE" \
  --cpu-bind=list:1-8:9-16:17-24:25-32:33-40:41-48:53-60:61-68:69-76:77-84:85-92:93-100 \
  python xccl_ragged_allgather_repro.py
```

Tests per size `n`:

| test | per-rank bytes | what it isolates |
|---|---|---|
| `A_resize` | n -> n + world | `resize_` on one device, no comms |
| `B_ragged_resize` | n + rank, `resize_` to n + world - 1 | exactly what `all_gather_object` does |
| `C_ragged_copy` | n + rank copied into a fresh n + world - 1 buffer | B without `resize_` |
| `D_equal` | n | aligned control |
| `E_pad<k>` | n + k on every rank | alignment, with equal sizes |

## Expected vs actual (4 nodes, 48 ranks; jobs `9167766`, `9171227`)

Expected: PASS everywhere.

| n | A | B | C | D | E_pad1 | E_pad2 | E_pad4 | E_pad8 | E_pad47 |
|---|---|---|---|---|---|---|---|---|---|
| 16, 24 MiB | PASS | PASS | PASS | PASS | -- | -- | -- | -- | -- |
| 29 MiB (30,408,704) | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS |
| 31.9 MiB (33,449,574) | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS |
| 32 MiB (33,554,432) | PASS | **FAIL** | **FAIL** | PASS | **FAIL** | **FAIL** | PASS | PASS | **FAIL** |
| 64 MiB | PASS | **FAIL** | **FAIL** | PASS | -- | -- | -- | -- | -- |

`--` = not run. The same on `frameworks/2026.1.0` and the torch 2.16 venv.
The 1-node run (12 ranks, `9167766`, tests A-D) passes at every size on both
runtimes. A 2-node run of
the object-gather probe with ragged 64 MiB payloads passed (`9167595`).

Failure pattern at 32 MiB, `B`/`C`/`E_pad1`/`E_pad47`: every receiver with
local rank 0, 4 or 8 reports bad sources `[1, 2, 3, 5, 6, 7, 9, 10, ...]`
(every `src % 4 != 0`), 432 bad (receiver, source) pairs in total;
`E_pad2`: 576.

| env | result at 32 MiB unaligned |
|---|---|
| default (`CCL_ALLGATHERV` unset) | FAIL |
| `CCL_OP_SYNC=0` | FAIL |
| `CCL_ALLGATHERV=direct` (+ `_SCALEOUT`) | PASS |
| `CCL_ALLGATHERV=naive` (+ `_SCALEOUT`) | PASS |
| `CCL_ALLGATHERV=ring` (+ `_SCALEOUT`) | PASS |
| `CCL_ALLGATHERV=multi_bcast` (+ `_SCALEOUT`) | PASS |

Not separated: whether `CCL_ALLGATHERV` or `CCL_ALLGATHERV_SCALEOUT` is the
one that matters (both were set together).

## Versions

| | `frameworks/2026.1.0` | torch 2.16 venv |
|---|---|---|
| torch | `2.13.0a0+gitcf30153` | `2.16.0.dev20261015+xpu` |
| `torch.version.xpu` | `20260100` | `20260101` |
| oneCCL loaded | `/opt/aurora/26.181.0/oneapi/ccl/2022.1/lib/libccl.so.1.0` (+ `libccl.so.2.0`) | same `libccl.so.1.0`, plus the venv's `libccl.so.2` shim and `libccl_legacy.so` (pip `oneccl` 2022.1.2) |
| Level Zero loader | `/usr/lib64/libze_loader.so.1.24.0` | same |
| GPU driver | `libze_intel_gpu.so.1.6.33578`, driver `1.6.33578+77` | same |
| libfabric | `/opt/cray/libfabric/2.3.1/lib64/libfabric.so.1.29.1` | same |
| MPICH | `mpich-5.0.0.aurora_test.87e2045` | same |
| `CCL_*` env | `CCL_CONFIGURATION=cpu_gpu_dpcpp`, `CCL_PROCESS_LAUNCHER=pmix`, `CCL_LOG_LEVEL=ERROR` | same plus `CCL_OP_SYNC=1` |
| `FI_*` env | `FI_PROVIDER=cxi,tcp;ofi_rxm`, `FI_CXI_RDZV_THRESHOLD=16384`, ... | same plus `FI_MR_CACHE_MONITOR=userfaultfd` |

Full per-rank env and loaded libraries: `probe-<variant>.json` in the
`probe-9167674` job directory.
