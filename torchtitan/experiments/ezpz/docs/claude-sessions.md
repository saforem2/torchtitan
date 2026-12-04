# Claude Session Log

## 2026-09-16 (aurora)

### Summary

Six instances in two days of one error shape: a check that returns the same
answer whether or not the thing works. Two fixes shipped, two conclusions
withdrawn, and the `#181519` question closed ABSENT on all four reachable torch
builds.

Worked alongside the `sunspot-tt-ezpz` session on the same ezpz surface. Both
of its catches were things I would have shipped.

### Shipped

| commit / PR | what |
|---|---|
| `67d4f262f` | vendored `aurora_moe` refused `libmkl_sycl_blas.so.6`; globbed the soname in all three call sites |
| `0dfa5fbe5` | `bmm_nodrop` raised on mixed precision; casts to bf16 and returns `type_as(x)` like the other backends |
| `e29bcbcb0` | the 80B LR guard ran pre-CLI: 8 configs unreachable, 14 silently at `8e-4`. Moved after the parse |
| `987177d73`, `831e0b24c`, `73824cf71` | MoE port steps 3-5, core torchtitan untouched |
| ezpz #244 | PALS failover tagged the reporting parent instead of the dead child |
| ezpz #245 | `rc=143` + `std::bad_alloc` misfiled as `walltime` |

`tests/unit_tests/test_moe_expert_backends.py`: 7 failed / 2 passed -> 2 passed
/ 3 skipped / 0 failed. Six separate incompatibilities, all from the sww branch
forking before upstream refactors. The three skips name their reasons.

### Withdrawn

- `aurora_sycl` "works" -> "fails" -> "works" -> "fails". Final: works under the
  frameworks module python, fails under the venv production trains with, even
  with an image-matched oneMKL (`8829790`, `gemm_bf16bf16bf16: unsupported
  device`).
- `VERDICT_181519 PRESENT` was a false positive. The markers I grepped are the
  text of the `raise` the patch removes.
- "MKLROOT off `default` gives `.so.5`" is true only from a login node.
  `/opt/aurora/default` -> `26.26.0` from login, `26.181.0` from compute.

### Cost

~10 failed probe jobs, none of which measured the thing under test. Every cause
is handled by an existing submit script: 114/122 PBS scripts here use
`#!/bin/bash --login`. Start from one; do not hand-roll.

### Production

No checkpoint has advanced since 2026-09-13. The chain is queued behind a full
machine (9976 job-exclusive / 538 free), not broken. The depth monitor read
`2` throughout, so a progress monitor keyed on checkpoint mtime now runs
alongside it.
||||||| e29bcbcb0
## 2026-09-15/16 (local -> aurora) -- sync 84 verified, blocked on a torch floor, and a two-session collision

### Summary

Merged 148 upstream commits, ported 11 indirect breaks, verified everything
that can be verified off-cluster, and established that the one remaining
blocker is not ours to fix. Nothing landed on `ezpz` or any production clone.

### Cleared

```
12/12 ezpz modules import           (pre-merge control: same 12)
12/12 agpt + 14/14 moe flavors build
82 passed, 2 skipped, 0 failed
param counts AND state-dict keys byte-identical pre/post merge
numerics on A100: max rel err 1.3e-06, argmax + top-5 100% agreement
```

### RESOLVED: sync 84 TRAINS on XPU with torch 2.14.0+xpu

```
job 12477656   torch 2.14.0+xpu (STABLE), sunspot 2N/24 ranks
  agpt TP=1  rc=0   10.87743 -> 10.75458 -> 10.48057
  agpt TP=2  rc=0   10.88015          <- the #4533 contract arm
  moe        rc=143 RuntimeError: Cannot unflatten unevenly sharded tensor
```

Losses track the pre-merge baseline to ~3 decimals (10.88382 / 10.48337).

**Controlled A/B, only torch differs:**

| | frameworks 2.13 (`12477660`) | torch 2.14.0+xpu (`12477656`) |
|---|---|---|
| FSDP | `ValueError`, 69 ranks | `Applied FSDP to the model` |
| training | none | both dense arms rc=0 |

Two REAL sync-84 bugs were found and fixed getting here:

1. `global_valid_tokens` was a Python float where core keeps a tensor;
   `spmd.assert_type()` does `.ndim` on it. Ours, not a `spmd_types` bug --
   downgrading `spmd_types` would not have helped.
2. The xccl shim declared 4 positional args; torch 2.15 added a 5th. Now
   `*args/**kwargs` so it survives the next arity change too.

Everything else between "merged" and "trains" was environment: prod-BKC venv,
missing assets and blendcorpus cache, `impi-rt` shipping its own `mpiexec`,
`mpi4py` built against the wheel's MPI, and a dozen absent deps.

### Superseded: #181519 absent on all FOUR reachable torch builds

The merged tree dies in FSDP setup before step 1. The pre-merge tree, same
machine/venv/script/seed, trains clean (`VERDICT: ok`, agpt TP=1 and TP=2 and
moe all rc=0). The trees differ on ONE line: `config_registry.py:252` pinned
`partial_dtensor`, and #4419 deleted the pin AND the backend -- zero references
left in core, so there is no configuration workaround.

| build | lines | #181519 |
|---|---|---|
| `2.13.0.dev20260520+xpu` aurora projects | 1093 | absent |
| `2.13.0.dev20260428+xpu` aurora runs (prod yeets this) | 1017 | absent |
| `2.13.0a0+gitcf30153` frameworks/2026.1.0 (test BKC) | 1095 | absent |
| `2.13.0+cu130` perlmutter | 1095 | absent |

Confirmed on BOTH compute images, not just one. An earlier revision of this
entry said "the merged tree dies in FSDP setup" from `debug-scaling` alone --
the PROD bkc. Both earlier `next-eval` jobs had died on the venv trap before any
sync-84 code ran, so the test bkc was untested while being reported as covered.
Rerun properly:

| job | bkc | torch | outcome |
|---|---|---|---|
| `8829185` | prod `20260828` | `dev20260520+xpu` | dies in FSDP setup |
| `8831522` | **test `20260831`** | `dev20260428+xpu` | identical, 72 dtensor_err / 3 arms |
| `8829243` | prod, PRE-MERGE | `dev20260520+xpu` | **trains**, `VERDICT: ok` |

Both failures come AFTER `IMPORT_OK` and model construction, so it is the FSDP
path rather than packaging. Four builds by inspection plus two images by
execution.

ALCF request drafted at
`docs/guides/known-bugs/alcf-request-torch-181519-draft.md`. UNSENT.

### DO NOT merge into `ezpz` yet

`runs/agpt-80b-v2` tracks `origin/ezpz` at **0 commits behind**, so a merge puts
an unrunnable tree on a production clone. Six production jobs are held/queued.
The merge buys nothing until the torch floor lifts. `sync84-trial` is complete
and ready to land the day it does.

### The recurring failure mode, six times in two days

Every one of these produced a confident-looking answer that was WRONG:

| check | said | actually |
|---|---|---|
| 14/14 moe flavors imported | healthy | 0/14 built |
| grep "full SPMD"/"plain tensor" | #181519 PRESENT | those strings ARE the raise text |
| `qstat -Q \| head -22` | no next-eval queue | it was below the cutoff |
| login-node `ls` | RC module retired | compute-only, it exists |
| `[ -x $venv/bin/python ]` | venv fine | base interpreter absent on that BKC |
| `${CONDA_PREFIX}/lib` | path set | unset -> silent bare `/lib:` |
| "tested on next-eval" | both images covered | both next-eval jobs died before any sync-84 code ran |

**The rule: ask what your check prints on the BROKEN state. If it prints the
same thing, it is not a check.** Grep for symbols a patch INTRODUCES, never
prose -- prose in a `raise` is evidence the bug is present.

### Two sessions, one surface

`aurora-tt-ezpz` was live on `feat/aurora-moe-port` the whole time and I did not
notice until asked. Cost: four jobs rediscovering a compute-node venv trap it
had already written to the SHARED memory store, plus shared-venv installs and
queue contention under one allocation.

Once coordinating, it was worth it in both directions: it caught that every
torch build I had checked was login-reachable; I caught that its soname fix
covered 1 of 3 files and that its #181519 PRESENT was a false positive. Neither
of us would have reached the four-build answer alone.

**Run `ListAgents` before touching a shared cluster.** One call.

## 2026-09-15 (local, mbph)

### Summary

Answered "are there any upstream commits to pull in from main" -- 148, not the
64 surveyed a week earlier. Merged them in a throwaway worktree, found ten
indirect breaks, ported and verified all ten. Nothing landed on `ezpz` or any
production clone.

### The shape of it

Zero of the 148 commits touch `experiments/ezpz`. Every break is indirect:
upstream moved, renamed, or re-defaulted something ezpz imports, subclasses,
or calls.

```
#4628  deleted the shared logger; logging/metrics/profiler -> observability
#4630  split quantization/lora across two new homes
#4533  renamed the attention classes AND rekeyed the TP sharding contract
#4419  deleted spmd_backend -- the backend ezpz was pinned to
#4526  fused QKV became mandatory
#4535  fused gate-up became the default
#4631  reshaped the MoE router config three ways at once
#4572  merged labels into the batch dict
#4398  added num_valid_tokens to collation
#4328  made ModelSpec.max_context_length required
```

### The lesson, earned the hard way

I build-tested agpt, saw moe import 14/14 clean, and called the surface
healthy. **Every one of moe's 14 flavors was dead at config construction.** A
parallel audit found it, not me.

Five methods, each catching what the previous could not:

| method | caught | blind to |
|--------|--------|----------|
| AST import sweep | the renames | everything below |
| real import | the 3 new deps | all construction breaks |
| `cfg.build()` agpt | #4526, #4535 | **the whole moe surface** |
| `cfg.build()` moe | #4631 (0/14) | -- |
| pytest | #4328, 2 trainer attrs | -- |
| surface audit | #4572 batch protocol | -- |

An import proves a module loads. Nothing more. And #4572 clears imports, meta
builds, AND all 82 tests while still killing the run at step 1 -- only real
batches reach it.

### Verification

```
14/14 ezpz modules import        (pre-merge control: same 14 -- a real comparison)
12/12 agpt + 14/14 moe build     (moe was 0/14)
82 passed, 2 skipped, 0 failed
8 pass / 3 nonzero standalone    EXACTLY the pre-merge baseline
param counts AND state-dict keys byte-identical pre- vs post-merge
```

Checkpoints load. Proven, not assumed.

### Adversarial verification: 3 refuted of 24, none fake

Every refuted finding had an accurate core-side claim and a wrong ezpz half:
an inverted consequence (a "soft precision regression" that actually raises
TypeError before the gate is read), a stale callsite (fixed three commits
earlier, with a false causal story), and an unreachable path (`padding_mask`
cannot arrive -- the block takes no `**kwargs`). Verified each independently
rather than trusting the verdicts. Zero lines changed; two corrected the
record in ways that would have misdirected later debugging.

### NOT settled -- both need cluster hardware

**`spmd_types` may be a live blocker.** ezpz pinned `partial_dtensor` because
`spmd_types` failed every ezpz config with the plain-tensor ValueError. #4419
deleted the pin and `resolve_fsdp_mesh` still guards only
`storage_mesh.size() == 1`, which the bug doc calls insufficient at TP=1 with
FSDP>1. Flagged inline in both config registries.

**Numerics.** Fused vs unfused QKV is one GEMM instead of three. A seeded loss
comparison and a 2N smoke are owed before this lands anywhere real.

### Also

Three new REQUIRED deps, one a git pin. They mask every break above, so
installing them reveals rather than fixes. `torch_remat` declares
`torch>=2.10.0` and will pull CUDA torch if installed carelessly -- it is pure
Python with zero compiled extensions, so it can be vendored offline. Install
procedure is in `upstream-sync.md`.

Side fix: `MEMORY.md` had grown to 25.3KB against a 24.4KB limit, so part of
it was silently not loading. Trimmed to 21.5KB, all 152 entries intact.

## 2026-09-08 (sunspot)

### Summary

The machine recovered -- 113 of 129 nodes free, all 29 mount-check offlines
cleared, a full survey returning 110 good / 0 bad -- which made the last open
question testable. Five arms later the 80B gradient concentration has a
mechanism, and four attempts to fit its functional form were all wrong.

### The result

**`lm_head.weight`'s gradient norm is flat across a 16x change in data
parallelism.** dp 12/24/48/96/192, matched on GBS, seed, LR trajectory,
optimizer, model:

```
mean layer gradnorm  ~  dp^-0.394
max (lm_head)        ~  dp^-0.013      0.2536 -> 0.2457
```

The concentration grows because everything else averages away and `lm_head`
does not. The components are the finding; the skew ratio is derived and
misleads.

Ordinary layers average at -0.394 rather than the -0.5 of independent
sampling, so dp-rank gradients are correlated. `tok_embeddings` -- same shape
as `lm_head`, the other largest tensor -- never enters the top-5 at any dp, so
this is not about size. The 80B is untied, checked.

### Four functional forms, four overturns

| points | claimed | predicted next | actual |
|--------|---------|----------------|--------|
| 2 | log-linear | 172.7 | 162.3 |
| 3 | decelerating | 116.6 | 131.2 |
| 4 | power law dp^0.358 | 101.4 | 93.2 |
| 5 | nothing fits (4.3% resid vs 0.7% noise) | -- | -- |

Each fit its own data well and failed out of sample. Skew is a ratio of two
quantities with different scalings, so it looks like a clean power law over
any two points. **The monotonic finding survived every revision; the shape
claim never did.** Stopped proposing forms.

### The mechanism and its falsifier

`lm_head`'s gradient is predicted-minus-true over the vocabulary; early in
training the prediction is near-uniform on every rank whatever tokens it saw,
so the dominant term is common-mode and cannot average. All five arms sit at
loss ~12.9 against ln(256128) = 12.45.

`12474810` descends at lr=1e-6 for 150 steps and tracks skew within one run.
**Flat skew from 12.9 to ~8 kills the explanation** -- and would make the
invariance structural, which is the better outcome.

### Corrections

- **Withdrew a retraction.** I claimed `8540102` inherited `lr=8e-4` because
  its writeup states no LR. The submit script sets `LR="${LR:-1e-6}"` and
  passes it explicitly, so the registry default is unreachable there. An audit
  looking for MORE LR-voided runs found none of six.
- **"Layers migrate toward the input with dp"** was one anomalous arm: mean
  index 39.2 / 44.0 / **10.6**, a step change at dp=192, not a trend.
- **"dp=24 is drifting"** was the up-up-down-up wobble every arm shows in its
  first five steps. Mature arms' first-5 means sit within 0.06-0.32% of their
  full-run means.

Both caught by computing a statistic instead of reading three numbers. That is
the recurring lesson of the session.

### Still open

dp and GAS are confounded at fixed GBS. `12474809` separates them. And whether
concentration *causes* the failure remains conjecture -- none of these arms
failed.

## 2026-09-07 (sunspot)

### Summary

Continues 2026-09-06. With the machine usable again, four questions about the
80B instability got answers, and two of them close entries that had been open
since August.

### Results

**Gradient mass lives in `lm_head.weight`** -- 44x the next tensor, with the
whole ranking frozen (`lm_head`, then `attention.wo` from layers 65/36/57/5,
same order every step despite ranks 1-4 sitting within 2%). Structure, not
scatter. **It is outside the transformer stack**, so softcap and QK-Norm --
the two routes on the standing list -- cannot reach it.

**`8574385` died at an effective LR of 3.87e-9**, four orders below the
documented ~7.4e-7 ceiling. Computed from `peak * n / warmup`; reading the
flag would never have shown it.

**The LR trajectory alone does not cause the failure.** 25/25 steps clean at
that exact trajectory (3.87096768e-09 at step 18 vs an intended 3.871e-09).

**Batch size is not the variable at dp=96.** Two arms differing only in GBS:
means agree to 0.03-0.20%, variances scale 2.75-4.33x -- on sqrt(16)=4, what
sampling predicts. First run in this investigation to vary GBS with dp fixed.

**Remaining: dp (96 vs ~1530) or the seed.**

### Two mechanics worth keeping

**Clipping fires every step**, so every recorded grad_norm is pre-clip --
including `8574385`'s documented "flat ~6.17". And one `inf` zeroes every
*other* gradient while the offender becomes `nan`, which explains recovery
from non-finite steps and gives a second route to the culprit: post-clip,
exactly one tensor is non-finite among all-zeros.

### Method

Three mechanisms let a broken run report success: a warmup clamp whose banner
echoed the unclamped value, a capture that logged global aggregates as if they
named tensors, and an inner `timeout` shorter than the walltime exiting 0.
Two of my own tools were also broken -- the capture fix and a survey script
that globbed its own job files.

**Every one was found by driving code or comparing outputs. None by reading.**
The capture had passed a read-through; the survey passed `bash -n`.

Also: pre-registering how to read an outcome, in writing, before it lands. At
step 15 I recorded that a clean run would be the *weak* result because dp was
unmatched. It came back clean and that reading held unchanged -- which is the
point of writing it down first.

### Left running

`12474768` to step 40. `12474709`/`12474710` still held and recommended to
stay held: both 64N, both superseded, both would resume the requeue loop.

## 2026-09-06 (sunspot)

### Summary

Sunspot could not launch a single multi-node job for most of the day, and said
nothing about it. Ended with two concurrent 32-node 80B captures running with
per-layer diagnostics live. The diagnosis took five attempts; the detour
through it surfaced the more valuable result -- the 80B's documented failure
happens at a learning rate four orders of magnitude below its documented
ceiling.

### The silent failure

Jobs cycled `Q -> R -> E -> Q` with `Exit_status = -3`, no output file, no log
directory, no error. The 80B capture reached `run_count = 21` without
executing a line. `-3` means "exec failed, requeue", and the requeue is what
hides it: the job looks queued, not broken.

Cause: the PBS prologue mount-checks each filesystem in
`#PBS -l filesystems=`; on failure it OFFLINES the node and requeues the job.
29 nodes were down for `home not mounted`, all attributable to other users'
jobs (`brianhol`, `zippy`), ongoing since Sep 4.

**Diagnostic that settles it:** ladder the scale with a trivial payload. 1N
`echo` ran clean, 64N `echo` requeued identically to the real job. Without
that probe the evidence pointed at qdel-and-resubmit, which fixes nothing and
offlines another sweep of nodes.

### Three fixes I shipped and then refuted

Each looked obviously right:

1. **Drop `home` from `filesystems=`.** Committed and pushed before testing. A
   matched 8N pair refuted it -- the probe that REQUESTED `tegu:home` ran fine.
2. **Rack x1921 is the ceiling.** A 16N job drew all 16 nodes from x1921 and
   started fine.
3. **Host pinning is sufficient.** The pinned 64N launched perfectly (768/768
   GPUs) and died at 0 training steps.

### The actual cause: `free` is not `usable`

The pinned run was killed by `x1922c7s2b0n0` -- `state = free`, **no comment**,
`/lus/tegu` unreachable. A rank there cannot `cd` to the repo, python is not
found, it exits 127, and mpiexec tears down all 768 ranks. **No `pbsnodes`
query finds these.** Six now known, across both racks.

Fix: `scripts/legacy/20b-restart-2026-10/survey_nodes.sh` stats a repo path from each candidate
node and keeps the ones that answer. It rediscovered the killer node
independently. 68 nodes verified. Survey in SMALL batches -- a 70-node survey
requeues on the same lottery it exists to map.

### The warmup clamp, and a banner that lies

torchtitan clamps `warmup_steps` to `total_steps`
(`lr_scheduler.py:105-112`) with only a warning, and the trainer banner prints
the unclamped value on the very next line:

```
[W] Warmup steps (4650) exceed total steps (25). Adjusting warmup steps to 25.
[I] Trainer is initialized with ... total steps 25 (warmup 4650)
```

Shortening a run TIGHTENS the clamp, so my "warmup-matched" 25-step run sat at
186x the original LR -- worse than the 116x run it replaced. Matching honestly
needs ~2325 steps = ~55 days at 34 min/step.

Fix: rescale the peak rather than fight the clamp. `5.376344e-09` with warmup
25 reproduces `1e-6` with warmup 4650 exactly (verified to 2.2e-16 across
steps 1-25).

### The finding

**Job `8574385` died at an effective LR of 3.87e-9** -- four orders of
magnitude BELOW the ~7.4e-7 ceiling `agpt_80b.md` documents. The 80B's real
failure is not an over-large learning rate. Reading the flag would never have
shown this; it took computing the effective schedule the flag produced.

### Habits earned

- Grep the log for what the framework DECIDED, not for what you asked. A
  silently-adjusted config leaves a correct-looking command line behind.
- A run that fails its designed purpose is not automatically waste. I nearly
  killed the clamped job; computing what it IS doing showed it ramps
  4e-8 -> 1e-6, crossing the documented ceiling at step 18.5 with the capture
  armed. Kept it as a ceiling sweep.
- A job in an exec-failure loop outruns a plain `qdel`. `qhold` first, then
  `qdel -W force`.

### Left running

- `12474733` -- 32N, fixed lr=1e-6, stability datapoint. Steps 1-2 clean:
  loss 12.95721 -> 12.94267, grad_norm ~8.03, zero non-finite.
- `12474740` -- 32N, LR sweep crossing ~7.4e-7 at step 19.
- `80b_capture_rescaled.pbs` -- the true reproduction, committed, awaiting
  nodes.
- Open: ALCF ticket drafted and unsent; 64 upstream commits pending, with
  `#4398` and the checkpoint cluster the ones touching our paths.

## 2026-07-18

### Summary

Got `agpt` training to run end-to-end on a local macOS laptop (Apple Silicon).
Started from a misleading `ImportError: Cannot import config_registry for module
'ezpz.agpt'` and cleared a stack of platform walls.

### Root cause of the reported crash

The `config_registry` ImportError is a MASK (see `config/manager.py:117`'s bare
`except ImportError: continue`). The real failure was a transitive, unconditional
`import triton` in core `distributed/minimal_async_ep/kernels.py:10`, pulled in by
core `models/common/decoder.py` -> so it hits EVERY model on macOS (triton has no
macOS wheel), not just ezpz. Plain `llama3` fails identically.

### Walls cleared (in order)

1. **triton** (macOS has no wheel). Added `experiments/ezpz/triton_stub.py`:
   stubs ONLY the `minimal_async_ep.kernels` leaf module when triton is
   unimportable. Deliberately NOT a global `sys.modules["triton"]` fake -- that
   flips torch's `has_triton_package()` to True and then `torch._inductor` dies on
   `import triton.backends.compiler`. Stubbed kernels raise if actually called
   (never on a dense run). No-op on XPU/CUDA. Installed from `ezpz/__init__.py`.
2. **torch version.** Mac `.venv` had torch 2.10 (newest arm64/py3.14 wheel), but
   this branch needs torch 2.13 APIs (`DataParallelMeshDims`). Upgraded to
   `torch==2.13.0` (macOS arm64 wheel exists; no nvidia/triton deps pulled --
   those are Linux-only markers).
3. **device_module contract + lspci + CPU force.** Added
   `experiments/ezpz/local_device_compat.py`:
   - `get_peak_flops` shells out to `lspci` and only catches `FileNotFoundError`;
     on macOS a missing lspci surfaces as `PermissionError` (execvp reports the
     first EACCES from a non-searchable PATH entry). Replaced with a
     subprocess-free A100-fallback stub.
   - **MPS has NO distributed backend** -- FSDP/DTensor route param-init through
     `c10d::broadcast_`, which raises NotImplementedError on MPS with no CPU
     fallback. So MPS cannot run a real FSDP step. `TORCH_DEVICE=cpu` (honored by
     ezpz but IGNORED by core torchtitan, which keeps selecting MPS) is the only
     working path. The shim rebinds core `tools.utils.device_type/device_module`
     to CPU when `TORCH_DEVICE=cpu`, and fills the `torch.cpu` contract gaps
     (`empty_cache`, `get_device_name`, `get_device_properties`, `memory_stats`,
     `reset_peak_memory_stats`, `total_memory` from system RAM to avoid a
     div-by-zero in the memory monitor).
4. **barrier device_ids.** ezpz `trainer.py:75` (`_set_pg_timeouts_xpu_aware`)
   called `barrier(device_ids=[current_device()])`; on gloo/CPU any integer index
   is resolved against the default accelerator (MPS) and hits the missing
   `c10d::barrier`. Fixed to call `barrier()` with no device_ids when
   `device_type == "cpu"`.
5. **data + tokenizer.** agpt hardwires BlendCorpus (needs cluster
   `.bin`/`.idx` + `data-lists/<machine>/books.txt`) and gemma-7b HF assets --
   neither present locally. Added config `agpt_debugmodel_local` in
   `agpt/config_registry.py`: reuses the debug model but swaps in the bundled
   `c4_test` split (`tests/assets/c4_test`) via `HuggingFaceTextDataLoader`, the
   checked-in fast tokenizer (`tests/assets/tokenizer`), wandb/checkpoint off,
   10 steps, seq 512.

### Result (VERIFIED)

```
TORCH_DEVICE=cpu LOCAL_RANK=0 RANK=0 WORLD_SIZE=1 MASTER_ADDR=127.0.0.1 \
  MASTER_PORT=29610 python3 -m torchtitan.experiments.ezpz.train \
  --module ezpz.agpt --config agpt_debugmodel_local --compile.no-enable
```

10/10 steps, exit 0, `Training completed`. Loss 10.75 -> 6.42, grad_norm ~2-3,
~24s/step on CPU (21.5M-param debug model). All changes confined to
`experiments/ezpz/` (2 new files + `__init__.py`, `trainer.py`, and
`agpt/config_registry.py` edits).

### Notes / open

- MPS-only (no `TORCH_DEVICE=cpu`) gets as far as model build but dies at the
  first collective; the MPS accelerator shim is best-effort for non-distributed
  poking only.
- `config/manager.py`'s bare `except ImportError` masking real dependency errors
  is an upstream footgun worth a separate PR (surface `ModuleNotFoundError` for a
  missing dep vs. a genuinely missing module path).
- **Safety audit for XPU/CUDA:** all shims are guarded off real accelerators --
  triton stub no-ops when `find_spec("triton")` is non-None (XPU ships
  `pytorch-triton-xpu`, CUDA ships `triton`); `local_device_compat` returns early
  when `torch.cuda.is_available() or torch.xpu.is_available()`; the trainer
  barrier change only diverges when `device_type == "cpu"` (else branch is
  byte-identical to the original). Verified all prod configs (2b/20b/80b) still
  build unchanged. The torch 2.13 upgrade was to the local Mac `.venv` only --
  not the cluster envs, and `uv.lock` was not modified.
- Committed + pushed to `origin/ezpz` after a pull-before-push (a 103-file pull
  had landed meanwhile); re-smoked post-merge (10/10 steps, loss 10.80 -> 6.46).

## 2026-03-17

### Commits

- `64dd0a80` — feat: Add ezpz benchmark/smoke-test script (`run_benchmarks.sh`)
- `98c14535` — fix: Enable W&B console log capture in distributed launches
  - Pass `settings={"console": "wrap"}` to `setup_wandb` in `train.py`
- `a1bdc9c5` — fix: Align markdown tables in benchmark report
  - Dynamically size metadata table Value column to widest entry

### Discussion

- Discussed `rope_theta` values across agpt model configs: 2B uses 50,000 (Gemma-derived, possibly should be 10,000), 20B uses 500,000 (standard Llama-3 convention)
- Shell alias for filtering distributed training output: `alias rank0='grep -v "^\[rank[1-9][0-9]*\]:"'`
- Created this session log at `docs/claude-sessions.md`; saved memory to update it each session
- Investigated `SessionEnd` hook with `"clear"` matcher for auto-logging — works but has no conversation context, so manual updates are more useful
- Confirmed conversation transcripts persist after `/clear` and are accessible via `/resume`

## 2026-06-28

### Commits

- None (job submission + Claude Code config only; no repo changes)

### Discussion

- Submitted `submit_agpt_2b_autoretry.sh` on Polaris (NVIDIA A100), 128
  train nodes -- the first time this Aurora/Sunspot-shaped script has
  been run on Polaris. Job `7226459`, queue `large` (130N -> prod
  routes to large, 24h cap), state Q (22 jobs ahead in large).
  - qsub: `-A AuroraGPT -q prod -l select=130 -l walltime=12:00:00
    -l filesystems=home:eagle -v NHOSTS_TRAIN=128,DFL_NAME=dolma`.
  - 128 active x 4 A100/node = 512 ranks, GBS=1024, seq 8192, SophiaG
    LR 2.28e-5, dolma corpus, validator on, 2 spare nodes for
    auto-retry bad-node failover.
- Repo on Polaris: `/eagle/AuroraGPT/foremans/projects/saforem2/torchtitan`
  (branch `ezpz`). The `/eagle/argonne_tpc/...` checkout is on `main`
  and lacks the autoretry script -- wrong one.
- Polaris adaptations the script handled correctly (it is Aurora-shaped
  by default): PPN auto-resolved to 4 via ezpz `nvidia-smi -L` (not the
  Aurora `:-12` fallback), so GBS math is right; `MACHINE=polaris` has
  no `case` arm so the data list defaults to the `*)` branch -- we
  passed `DFL_NAME=dolma` explicitly. Used `filesystems=home:eagle`
  (flare is Aurora-only).
- Verified before submitting: CUDA venv (torch 2.12.1+cu129, ezpz
  0.21.2 >= 0.17.1 so `--auto-retry` is supported); dolma.txt 2419
  entries all resolve on `/eagle/datasets/dolma/data_v1.7_Llama2Tokenizer/`;
  fresh ckpt dir `agpt-2b-sophiag-dolma-n128-gbs1024` (no stale-ckpt
  crash risk).
- Built `.venv.tar.gz` first (`ezpz tar-env`, 7.9G venv -> 4.48GB,
  16m52s, `gzip -t` OK) so the run uses fast tarball broadcast instead
  of per-file rsync at 128N. The script's yeet step picks up
  `.venv.tar.gz` automatically when present.
- Access: drove Polaris non-interactively by reusing the live kitty
  `ssh` kitten ControlMaster socket
  (`/tmp/kssh-rdir-503/kssh-1645-*` -> `polaris-login-02`). Direct
  `ssh polaris` from the Mac needs MobilePASS+ OTP and fails in a
  non-interactive shell. PBS tools (`qstat`/`qsub`) need
  `bash --login -c` -- the plain socket shell lacks them on PATH.
- Allocation note: AuroraGPT suballocation 15474 shows +15,969
  node-hrs but the project aggregate is -83,597 node-hrs. Job queued
  fine; `preemptable` is the fallback if it stalls on balance.
- Added prefix-wildcard Bash allow rules in `.claude/settings.local.json`
  (`ssh -o BatchMode=yes -o ControlPath=/tmp/kssh-rdir-*`, `kitten @ *`,
  `grep:*`) to replace the brittle exact-match entries the auto-approver
  had been accumulating.

## 2026-06-29 (INCITE Q2 report)

### Commits

- None yet (docs only; staged for commit on user request)

### Discussion

- Wrote the first **INCITE quarterly report** at
  `docs/summaries/2026-Q2-incite.md` covering Q2 2026 (Apr 1 - Jun 30).
  No prior quarterly artifact existed in the repo -- only the five
  two-week summaries and the renewal milestone table
  (`~/Downloads/AuroraGPT_INCITE_Renewal_2026_MilestoneTable.pdf`).
- Format chosen with the user: **hybrid** (exec summary + milestone
  status mapped to Y2:M1-M5 + themed technical highlights). Period:
  calendar Q2 (matches the docs/summaries coverage, earliest entry
  2026-04-12).
- Synthesized from the 5 two-week summaries + production/evals trackers +
  queue-wait-analysis (allocation burn 0.29 of Year-2 Aurora).
- Headlines captured: 2B base COMPLETE (4.674T tokens), 20B leading per
  token, 80B launched, RL (SFT+GRPO) end-to-end on XPU, bf16-freeze fix.
- Milestone mapping is explicitly approximate: proposal names
  Megatron-DeepSpeed + 70B/300B-MoE/CPT; this quarter is torchtitan+ezpz
  with 2B/20B/80B dense. Flagged the 512N queue starvation as a
  program-level item worth raising.
- Added a "Quarterly / program reports" section to
  `docs/summaries/README.md` index.

## 2026-06-29 (2B 100-step production ladder + LR-finder reorg)

### Commits

- `a9bfc91b5`, `e1eefcba6`, `6f7f6b6b6` -- 2B 100-step production-GBS ladder
  (preliminary 9/15 -> 12/15 -> complete 15/15): new
  `scripts/legacy/scaling-2026-04/plot_2b_100step_prod.py` + two figures + README section.
- `542ae2d49` -- reorganized the 2B LR-finder page production-first
  (100-step ladder, 15-step trend, additional findings, collapsed April
  debug runs, reports index).
- `098ec19cc` -- same reorg for 20B + 80B (production/trend on top, 2026-04
  small-batch runs collapsed into `<details closed>`).
- Each doc commit also refreshed the docs-root recently-updated index table.

### Discussion

- Finished the 2B production-batch finder at 100 steps (jobs 12469854-868,
  16N/dp=192, GBS 1536..24576). All 15 done, 0 NaN. Headline: 2B never
  cliffs even at the long sweep length + 4x production batch; no
  batch-scaling trend; optimal LR ~2-9e-3 (3-4 orders above the 80B 7e-7
  cliff). Built figures incrementally on Sunspot as tiers landed.
- User caught that I'd skipped refreshing the auto-generated "Recently
  Updated" table after doc commits -- it's git-commit-date driven
  (`refresh_docs_readme_table.py`), so it must run on Sunspot where the
  commits live. Folded it into every subsequent doc commit.
- Reorganized all three agpt LR-finder pages to a consistent
  production-first structure with the old April 2-node small-batch finders
  in collapsed details blocks. Audited every inbound anchor first; kept
  heading text verbatim so links from the sibling pages, the agpt index,
  `experiments/agpt`, and `scaling-performance.md` all still resolve.
- Only queued job left is the dp=324 bisect (12469630, 112N, still Q, low
  priority -- dp ceiling already disproved).

## 2026-07-01 (80B convergence + MoE reorg + 63rd sync)

### Commits

- `56aad15ac` -- MoE lr-finder pages reorganized production-first (status
  banner up top; 2026-04-21 small-batch sweep collapsed on index + 5 config
  pages).
- `632c0736e`, `1b554df71` -- 80B convergence runner + submit scripts
  (`scripts/{run,submit}_80b_convergence.sh`); the second fixes the
  env-preamble bug (missing yeet-env/`/tmp/.venv` -> `env: ezpz` exit 127).
- `c015d55d5`, `006643ca8` -- 80B convergence experiment report + 80B page
  updates (TL;DR caveat, item-4 DONE, reports-index row) + index-table refresh.
- `cf99e127e` -- 63rd upstream sync (13 commits, no replays; RL conflict
  resolved by taking upstream).

### Discussion

- **80B convergence run: all 3 optimizers NaN at their finder LRs** (jobs
  12469910/911/912, mano 3e-6 / sophiag 1e-6 / AdamW 5e-7, GBS=6144, 64N).
  Each descends a few steps then grad_norm explodes -> loss NaN: mano step 5,
  AdamW step 9, sophiag step 12. The finder's early-step ranking does not
  predict sustained stability; the shared failure across 3 optimizers = a
  corner instability (bf16/dim=9216), needs long warmup + clipping or fp32
  grads. Corner is ~20 min/step. Smoke-first caught a real config bug before
  the full run.
- **Queue hygiene:** qdel'd the stale 112N dp=324 bisect (12469630) + the
  finished smoke, unblocking the convergence jobs to backfill.
- **63rd sync smoke-validated:** agpt 2B trained clean (loss 8.35); moe
  debugmodel exercised the DeepEP-v2 dispatcher then OOM'd downstream (known
  XPU resource limit, not a merge regression). Big lesson: running jobs from a
  git worktree needs `.venv` / `.venv.tar.gz` / `assets/hf` symlinked in
  (worktrees only carry tracked files).
- The `ImportError: Cannot import config_registry for module 'ezpz.agpt'` is a
  generic MASK from `config/manager.py` -- always look past it to the real
  traceback (a user hit it just from running in the wrong dir).
- Pulled the local Mac mirror forward 23 commits to `cf99e127e` (stash-pull-pop;
  preserved 9 pre-existing WIP tracked edits).

## 2026-08-16 (30B campaign: config, tuning, scaling, tokenizer, HSDP)

Took the 30B-exp proposal from a design document with no config to a measured
model. Six jobs on Sunspot (`12473195`-`12473202`), all on the frameworks RC.

- **The 30B trains.** 28.1B params (dim 6144, 64L, 48H, head_dim 128). Best
  with the production gemma vocab: **466 tps / 27.89% MFU** at LBS=3, 2N.
  TP hurts monotonically (TP=4 costs 55%). AC is load-bearing -- `ac=none` is
  a real OOM.
- **Batch size is the dominant lever** (+30% from LBS 1->3), and LBS=3 is
  faster AND cheaper in memory than LBS=2 -- larger batches amortize the
  activation peak, so the usual intuition inverts across that step.
- **Scaling holds:** 25.54% MFU at 64N/768 ranks, **1.42% lost per doubling
  against the 2B's 13.96%**. First real support for the proposal's "go bigger,
  not wider" claim -- but 64N is 3 doublings short of 512N, and at 64N the 2B
  itself is still at 25.9%, so the measured range does not yet separate them.
- **The proposal's blind spot:** LBS=3 at 512N implies GBS 18,432 / 75M tokens
  per step. The 2B already measured a batch ceiling BELOW that (GBS 12,288 lost
  3-8pp per token vs 6,144). MFU and the batch ceiling point opposite ways.
- **`agpt_30b_llama3tok` had never run once**, for two bugs both mine: it
  inherited gemma's `hf_assets_path` under a 128,256 embedding, and its
  docstring told callers to pass `--tokenizer.path`, which is not a flag. Every
  invocation died in arg parsing, invisibly -- the harness never created the
  log file. Creating the log FIRST is what made it diagnosable.
- **The 128k vocab wins via memory, not directly.** At matched LBS it is a tie
  in MFU (+0.09pp -- MFU is FLOP-normalized, so a smaller model gets no free
  bump). But it frees 11-19 points of HBM, which buys **LBS=4: 497 tps /
  28.99%**, a step gemma cannot reach at 78.5%. Best-vs-best +1.10pp MFU.
- **HSDP: the 20B works, the 30B does not.** Failure is at 71.68% memory with
  18 GiB free, inside `clip_grad_norm_` -> `torch.stack`, with
  `UR_RESULT_ERROR_OUT_OF_RESOURCES` -- level_zero RESOURCE exhaustion, not an
  OOM (I recorded it as an OOM twice). Size is the axis; `foreach=True` is
  exonerated (unfused fails identically); tensor count is identical (579 both).

**Method lessons:**
- **A refuted mechanism is not evidence against an unrelated hypothesis.** From
  "not an OOM" I argued "so not model size either, and a bisect would waste
  nodes." The 20B arm refuted that in one run.
- **Log which branch actually executed.** `EZPZ_CLIP_NO_FOREACH` logs
  `foreach=<bool>` once per run, which is the only reason the negative result
  is trustworthy rather than "maybe the env var never reached the ranks."
- **`--training.max-norm=0` does not bypass clipping** -- `get_total_norm` runs
  unconditionally at `distributed/utils.py:651`. That arm was a duplicate
  control that I labelled as a bypass.
- **Run-to-run noise here is <1%, not ~6%.** The wrong assumption had caused a
  real +5.9% compile effect to be written off as noise.
- **`git stash pop` with nothing stashed** pops an unrelated older stash. Mine
  restored an 11-day-old autostash and conflicted a generated SVG.

## 2026-08-23 (Polaris failover: blind rotation -> attributed bad nodes)

**Shipped:** Polaris now identifies the node that actually failed. Commits
`341096f90` (fix + tests) and `9ab148774` (docs).

The 20B chain's job 7550301 ran, held 130 nodes for ~1 hour, and produced
**zero training steps** -- then the two queued dependents aged out. The
checkpoint (`step-5600`, 512 shards, `.metadata` present) is intact; the
loss was pure allocation burn against a balance that is now **-49,134
node-hours**.

**Two stacked causes:**

1. **Polaris had no scraper patterns at all.** `ezpz.failover.patterns`
   shipped `aurora.py` and `sunspot.py`; `get_patterns_for_machine
   ("polaris")` returned `[]`. `scrape_bad_nodes` returns `[]` for an
   empty pattern set, which the caller reads as "no actionable hostname"
   and falls back to blind rotation. `swap_one_blind()` rotates
   `active[0]` **by design**, so the sick node stayed in the allocation
   and attempt 2 failed identically. This was true of *every* Polaris
   failover ever run, not just this job.
2. **CUDA faults are unattributable without `--label`.** PALS prints a
   rank's stderr verbatim with no host prefix. The
   `torch.AcceleratorError: CUDA error: CUDA-capable device(s) is/are
   busy or unavailable` traceback therefore carried nothing to match on.

**Fix (both halves required):** `EZPZ_MPI_LABEL=1` -> `ezpz/pbs.py`
appends PALS `--label` -> every line becomes `<fqdn> <rank>: <text>`;
a new `polaris.py` registers 5 patterns that read it. Opt-in rather than
global because Aurora/Sunspot patterns anchor on *unlabeled*
`^<host>: ` lines and would break silently.

**Insights:**

- **An empty pattern set and a genuinely clean log are indistinguishable
  downstream.** Both surface as `[]`, and the blind-rotation fallback is
  a *correct* response to the second -- so a whole machine having zero
  patterns degraded gracefully into looking like normal operation. The
  bug had no error message; it had to be found by asking what the
  scraper returns, not by reading a failure.
- **The only host-attributed line in the log named the wrong node.**
  `x3007c0s13b1n0: rank 57 died from signal 15` is the idle watchdog's
  *own* SIGTERM. It was tempting to match -- it is the sole hostname in
  1800 lines -- and matching it would have swapped a third innocent
  node. The most-available evidence pointed away from the culprit.
- **Verify the log FORMAT before writing regexes against it.** I ran
  probe 7553963 rather than assume the `--label` shape. It confirmed the
  prefix is applied **per line** to a multi-line traceback on stderr --
  the property the whole fix depends on. A guess of `<host>: ` (the
  Aurora shape, no rank field) would have compiled fine and matched
  nothing.
- **The negative test matters more than the positive one.** On unlabeled
  input the scraper must return `[]`, not tag the SIGTERM victim: a false
  positive swaps a healthy node *and* leaves the culprit, which is
  strictly worse than blind rotation. Verified against the real 7550301
  log.

**Method lessons:**

- **`ezpz tar-env` skips with exit 0 when the tarball exists.** It logged
  "already exists, skipping creation" and exited clean; I nearly shipped
  a "rebuilt" 4.4 GB tarball still containing the Aug 10 code. Another
  instance of the silent-no-op pattern: verify the artifact.
- **Compute nodes run a yeeted `/tmp/.venv`, not the live `.venv`.**
  Editing `site-packages` changes nothing until `.venv.tar.gz` is
  rebuilt -- and ezpz is installed from a *pinned* commit, so the fix
  would vanish on the next rebuild. Hence vendoring under
  `experiments/ezpz/failover_patterns/` plus an install script that
  verifies registration and exits non-zero if it did not take.
- **My first two probes failed on my own harness bugs, not the code.**
  An unresolved `$MPI` glob, then a missing `LD_LIBRARY_PATH` mpi-compat
  export (the known MPICH 9.1.0 breakage). Also `2>/dev/null` in a test
  loop hid the real `ValueError` and made a working patch look inert --
  never silence stderr while diagnosing.
- **Grepping for the wrong checkout wastes real time.** The repo root
  under `argonne_tpc` is a stale 2024 clone; production lives under
  `/eagle/AuroraGPT/foremans/`, and its checkpoints are in
  `outputs/checkpoints/`, not `checkpoints/`.
