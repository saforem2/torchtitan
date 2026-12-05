# Inductor `EBADF` in `build_code_hash` (Aurora, torch 2.16 nightly)

**Status:** root cause found (2026-12-04). Workaround merged in
`torchtitan/experiments/ezpz/train.py` (`b31863343`,
`_finish_inductor_cache_key_hash`). Driver bug reported as [AuroraBugTracking#204](https://github.com/argonne-lcf/AuroraBugTracking/issues/204).

## Symptom

One rank dies at the first compiled graph (the `loss` region) and the launcher
kills the rest (`rc=137`). The traceback:

```
torch/_inductor/compile_worker/subproc_pool.py, line 198, in __init__
    torch_key_str = base64.b64encode(torch_key()).decode("utf-8")
torch/utils/_functools.py, line 40, in wrapper
    _cache = _future.result()
torch/_inductor/codecache.py, line 1063, in torch_key
torch/_inductor/codecache.py, line 1027, in build_code_hash
    with open(module, "rb") as f:
OSError: [Errno 9] Bad file descriptor
```

A rerun with no changes passes. Only torch `2.16.0.dev20261015+xpu`
(`venvs/xpu-torch216-sync-5a7a622f16`) is affected. Production runs
`frameworks/2026.1.0` (torch `2.13.0a0`), which has no background hash, so it
cannot hit this.

Hits across every per-leg Aurora 2N smoke log on that venv (jobs `9149467`-`9163437`, clones `torchtitan-smoke-6314d451f`, `tt-item2-resume`, `torchtitan-upstream-sync-20261204`):
**6 of 84 legs** (~7%). Each hit kills one or two ranks:

| job | row / leg | failing rank | time from `Training starts` to launcher exit |
|---|---|---|---|
| `9155212` | `moeep` leg 1 | 0 | ~12 s |
| `9155212` | `tp2` leg 1 | 21 | ~12 s |
| `9155226` | `4b` `resume-cont` | 2 | ~10 s |
| `9163078` | `rv-r` leg 1 (10B, resumed) | 14 and 18 | ~13 s (`Training starts at step 6`) |
| `9163437` | `10b96` leg 1 | 0 | ~11 s |
| `9163437` | `10b96` `resume-cont` | 2 | ~9 s |

Two of the six were `resume-cont` legs, where the node-local Inductor cache was
already warm. A fresh Inductor cache is **not** required to hit it.

## Root cause

Three facts, each measured.

**1. Another thread closed the hashing thread's fd.** The `OSError` carries no
filename. CPython's `FileIO.__init__` attaches the filename when `open(2)`
fails. It raises a bare `EBADF` only when the `fstat()` it runs right after a
successful `open(2)` fails. `fstat()` returns `EBADF` from the VFS fd lookup,
before any filesystem code runs, so Lustre cannot cause it. A local repro (one
thread opens files, another closes fds `3..11` in a loop) gives exactly
`(errno=9, filename=None)` at the `with open(...)` line, 153,838 times in
200,000 opens.

**2. torch 2.16 hashes about 2,500 torch source files on a background thread,
starting at import.** `torch.compile()` now calls
`torch._inductor.codecache.prefetch_cache_keys()` (`torch/__init__.py`
L3345), which submits `torch_key` and `triton_key` to a 2-thread
`ThreadPoolExecutor` (`torch/utils/_functools.py`). torchtitan calls
`torch.compile()` at import: `compile(create_block_mask)` and
`FlexInnerAttention._compiled_flex_attn` in
`torchtitan/models/common/attention/attention.py` L763 and L1105. On the
login node, the prefetch starts 10.6 s into `import
torchtitan.experiments.ezpz.train`, after the first
`torch.xpu.device_count()` at 6.5 s (`ezpz/__init__.py` L41). The hash is slow:
`torch_key()` takes 45-53 s in one process on a fresh compute node (Lustre
client cache cold) and 3.8-4.0 s warm (`TORCH_KEY_TIMING`, jobs `9167160`,
`9167316`, `9167319`).

**3. The Level Zero GPU driver closes fds it already closed, on the main
thread, at oneCCL's first collective.** An `LD_PRELOAD` probe logged the native
and Python stack of every `close()` that returned `EBADF`. The driver is
`intel-level-zero-gpu-1.6.33578.77` (`/usr/lib64/libze_intel_gpu.so.1.6.33578`).
Every training process made 221-222 stale closes, all from that driver and all
on the main thread:

- ~216 at the first SYCL context (`torch.xpu.device_count()` ->
  `urContextCreate` -> `umfPoolCreate` -> `umfMemoryProviderGetMinPageSize` ->
  `libze_intel_gpu.so.1+0x93755f`). These run before the prefetch starts, so
  they cannot hit the hash in this tree.
- 6 at the first collective (`set_pg_timeouts` barrier ->
  `ProcessGroupXCCL::initXCCLComm` -> `onecclGetUniqueId` ->
  `ccl::ze::global_data_desc` -> `zesInit` -> `zelLoaderDriverCheck` ->
  `libze_intel_gpu.so.1+0x94ed1a`), 11-12 s into the process on warm legs. They
  close fds 60-105, the lowest free numbers at that moment, which is exactly
  the number the hashing thread's next `open()` receives.

The probe also logged every open of a `site-packages/torch/` file made off the
main thread (the hashing thread). In the unpatched baseline (`9167316`,
8 legs x 24 ranks), **23 of 192 processes** were still hashing when the
oneCCL-init stale closes ran, with 9 to 130 files left to read. Across all 192,
the median gap from the last hashed file to the first oneCCL-init stale close
was **0.25 s**. A rank crashes when a stale close lands in the window between
the hashing thread's `open(2)` and its `fstat()`.

The hash takes ~50 s on a fresh node but ~4 s warm, so the first leg of a job
has the widest overlap. That is why it looked like a "first run" bug.

## Fix

Finish the hash before any collective. If no prefetch is pending,
`torch_key()` and `triton_key()` compute the keys on the calling thread; if
one is pending, they wait for it. Applied in `torchtitan/experiments/ezpz/train.py` on `ezpz-followups-20261204`
(the same diff was tested as scratch commit `222d776a24` on top of `ca804438f`):

```diff
--- a/torchtitan/experiments/ezpz/train.py
+++ b/torchtitan/experiments/ezpz/train.py
@@
+def _finish_inductor_cache_key_hash() -> None:
+    """Block until Inductor's background torch/triton source hash is done.
+
+    torch >= 2.16 starts hashing every torch and triton source file on a
+    background thread at the first ``torch.compile()`` call
+    (``torch._inductor.codecache.prefetch_cache_keys``), and torchtitan makes
+    that call at import (``compile(create_block_mask)`` in
+    ``models/common/attention/attention.py``). oneCCL's first collective
+    re-initializes Level Zero (``zesInit``), and the Aurora GPU driver then
+    closes fds it has already closed. When one of those stale ``close()``
+    calls lands on a source file the hashing thread just opened, that rank
+    dies in ``build_code_hash`` with ``OSError: [Errno 9] Bad file
+    descriptor``. Finish the hash before any collective runs.
+    See docs/guides/known-bugs/inductor-ebadf-build-code-hash.md.
+    TODO: drop once the stale close in the Level Zero driver is fixed.
+    """
+    from torch._inductor import codecache
+
+    if not hasattr(codecache, "prefetch_cache_keys"):
+        return  # older torch hashes synchronously at the first compile
+    codecache.torch_key()
+    codecache.triton_key()
+
+
 if __name__ == "__main__":
+    _finish_inductor_cache_key_hash()
     ezpz.distributed.setup_torch()
```

It belongs in `train.py` and not in a launcher: no env var or Inductor config
turns the prefetch off.

### Test (Aurora `debug` / `debug-scaling`, 2N x 12 ranks, `agpt_debugmodel`, 10 steps, TP=1 and TP=2 alternating, `--checkpoint.no-enable`, W&B on)

| job | arm | legs | `EBADF` crashes | processes hashing during the oneCCL stale closes | gap from hash end to first oneCCL stale close |
|---|---|---|---|---|---|
| `9167316` | baseline `ca804438f` | 8 | 0 | **23 / 192** | median 0.25 s, min -0.07 s |
| `9167319` | fix `222d776a24` | 8 | 0 | **0 / 192** | median 3.46 s, min **2.96 s** |

Eight legs per arm at a ~7% per-leg crash rate cannot show a difference in
crash counts (P(0 crashes in 8) is ~0.56 even unfixed). The acceptance check
is the mechanism instead: with the fix, every process finished the hash at
least 2.96 s before the driver's oneCCL-init stale closes. Without it, 12% of
processes overlapped them.

Cost, from the same jobs (launch -> `Training starts at step 1`):

| leg | baseline | fix |
|---|---|---|
| 1 (fresh nodes, cold) | 186 s | 199 s |
| 3-8 (warm), per-leg range | 21-25 s | 22-26 s |
| 3-8 total wall time, mean | 30.0 s | 31.4 s |

On warm legs the fix adds about 1 s. On a fresh node it exposes up to the
cold hash time (~13 s here), which the first compile would otherwise also
wait for.

### Other candidate fixes

- `TORCHINDUCTOR_COMPILE_THREADS=1`: **predicted not to fix it**, from the source
  only (not run). The prefetch in `torch.compile()` and in
  `convert_frame` does not check `compile_threads`. With one thread,
  `AsyncCompile.use_process_pool()` returns early, but
  `FxGraphHashDetails.__init__` (`codecache.py` L1755) still calls `torch_key()`,
  so the background failure would show up there instead.
- Node-local Inductor cache: the smoke harness already sets
  `TORCHINDUCTOR_CACHE_DIR=/tmp/${USER}-smoke-inductor`. The hash reads the
  venv's torch sources, not the cache, so the cache location does not matter.
- Yeeting the venv to `/tmp` (`PS_YEET=1`): cuts the hash from ~50 s cold to a
  few seconds and narrows the window. It does not remove it: the warm-cache
  baseline above still overlapped in 23 of 192 processes.
- Driver fix: the real bug. The stale closes come from
  `libze_intel_gpu.so.1` `1.6.33578.77` at `+0x93755f` (UMF pool / min page
  size query) and `+0x94ed1a` (driver init under `zesInit`). Reported as
  [AuroraBugTracking#204](https://github.com/argonne-lcf/AuroraBugTracking/issues/204).

## Probe

`fdshim.so` is an `LD_PRELOAD` library (source in the scratch dir below). It
activates only in `python -m torchtitan.experiments.ezpz.train` processes and:

- logs a native backtrace and the Python stack (`_Py_DumpTraceback`) of every
  `close()` that returns `EBADF`;
- runs a canary thread that holds 16 fds on a private file and reports any
  that another thread closes (`STOLEN_CLOSE`, `CANARY_DETECT`);
- counts opens of `site-packages/torch/` files made off the main thread (the
  hashing thread), so each stale close can be compared with hash progress.

The first two probe jobs (`9167160`, 12 legs; `9167242`, 8 legs) identified the
callers. `9167160` leg 9 crashed with this `EBADF` (rank 20). Do not count it
as a reproduction: that canary build could close an fd it no longer owned,
which makes the probe a stale closer too. The canary was fixed before
`9167316` and `9167319` ran.

Artifacts (Aurora, `/lus/flare/projects/AuroraGPT/foremans/projects/saforem2/tt-ebadf-20261204/`, 1.3 GB):

- `probe/fdshim.c`, `probe/overlap.py`, `probe/margin.py`, `probe/order.py`; `job.sh`, `sub.sh`
- `fdshim-<job>/` per-process probe logs; `ebadf-<arm>.out` job output
- `tree/` (`ca804438f`) and `tree-fix/` (`222d776a24`) clones; leg logs under `*/logs/ezpz-sync-smoke-aurora-<job>-<arm>/`
- W&B runs: baseline `9167316` `6603b4o5 7h6rgvy3 9dr85o4v cnug6dlh edlqjobr i9um6c1g wip7n66t zycp6tzy`;
  fix `9167319` `4yxbs8ve 62mohyha 72gys6wv du2hhl2w gyzzal0z kgrak9x4 nidhpeju swptaoqw`
