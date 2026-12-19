# `ezpz launch --copper` vs yeet tarball on Sunspot (2026-12-19)

**Conclusion.** On Sunspot, keep the yeet tarball. `ezpz launch --copper`
started v2 training at 2 nodes. At 8 and 16 nodes it hung in Python import
on every node except the first, and three compute nodes went `down`
("communication closed") during those runs. Yeet took 71-101 s to broadcast
and trained normally at 2, 8 and 16 nodes. Steady-state tps is the same in
every arm that trained, so the venv location only affects startup time.

## Setup

- Tree: pinned clone of `origin/ezpz` at `bfc26c82f`,
  `/lus/tegu/projects/datascience/foremans/projects/saforem2/copper-vs-yeet-20261219/torchtitan`.
- Venv: `/lus/tegu/projects/datascience/foremans/venvs/xpu-torch216-copper-20261219`,
  a `cp -a` of `xpu-torch216-sync-5a7a622f16` (torch `2.16.0.dev20261015+xpu`)
  with ezpz-ai upgraded from 0.40.0 to 0.43.1 (`acbae24df`, `--no-deps`).
  Tarball: same path + `.tar.gz` (3.1 GB, pigz). The shared venv was not modified.
- Driver: `cu_vs_yeet.pbs` in the same directory. Arms:
  - `yeet`: `ezpz yeet-env --src <tar> --dst /tmp/<name>-r<n>`, then run from /tmp.
  - `copper`: venv on /lus, `ezpz launch --copper --copper-address-book discover
    --copper-path <venv>/lib/python3.12/site-packages`, with a fresh mount and log dir for each rep.
  - `direct`: venv on /lus, no Copper (baseline, added after Copper failed).
- Run: `agpt_v2_4b_4k_olmo_mix`, seq 4096, FSDP 12 x HSDP N, 1 microbatch of
  4096 tokens per rank, 50 steps, compile on, AdamW 1e-4, warmup 20,
  `CCL_OP_SYNC=1`, `--checkpoint.no-enable`, W&B on. Each rep gets fresh
  inductor and triton caches, so every rep compiles from cold.
- "launch->first step" is measured from the start of `ezpz launch` to the
  first `step: 1` log line. For Copper it includes Copper start (~17 s).
  It does not include the yeet broadcast. That is listed separately.
- tps is the median per-rank tps over steps 10-50.
- Import torch: a separate `ezpz launch` of `import torch` on all ranks, run after each train rep.

## Results

| Nodes | Job | Arm | Rep | Broadcast / Copper start (s) | Launch->first step (s) | Broadcast + launch (s) | tps (med 10-50) | import torch med/max (s) | W&B | Status |
|---:|---|---|---:|---:|---:|---:|---:|---|---|---|
| 2 | 12489191 | yeet | 1 | 77.8 | 68.0 | 145.8 | 1975 | 1.25 / 1.35 | `i6cjudm5` | ok |
| 2 | 12489191 | copper | 2 | 16.6 | 276.5 | 276.5 | 1979 | 2.97 / 4.44 (*) | `y504unf8` | ok |
| 2 | 12489191 | copper | 3 | 16.6 | 86.5 | 86.5 | 1978 | 1.99 / 2.67 (*) | `pdgz41g6` | ok |
| 2 | 12489191 | yeet | 4 | 70.5 | 51.3 | 121.8 | 1978 | 1.35 / 1.37 | `4tspowpc` | ok |
| 8 | 12489180 | yeet | 1 | 81.5 | 97.6 | 179.1 | 1802 | 1.35 / 1.47 | `7txvzcod` | ok |
| 8 | 12489180 | copper | 2 | 17.1 | -- | -- | -- | -- | -- | **hung in import; node down** |
| 8 | 12489180 | copper | 3 | -- | -- | -- | -- | -- | -- | Copper start failed (node down) |
| 8 | 12489193 | yeet | 1 | 76.5 | 99.6 | 176.1 | 1804 | 1.34 / 1.40 | `56mxz0nx` | ok |
| 8 | 12489193 | direct | 2 | -- | 144.9 | 144.9 | 1804 | 2.50 / 2.74 | `i3yzfvk8` | ok |
| 8 | 12489193 | direct | 3 | -- | 88.6 | 88.6 | 1806 | 2.54 / 3.17 | `inn1rxkx` | ok |
| 8 | 12489193 | yeet | 4 | 71.0 | 88.6 | 159.6 | 1804 | 1.36 / 1.72 | `1dvj889l` | ok |
| 16 | 12489181 | yeet | 1 | 101.4 | 123.8 | 225.2 | 1764 | 1.36 / 1.82 | `tg1p5nrb` | ok |
| 16 | 12489181 | copper | 2 | 17.2 | -- | -- | -- | -- | -- | **hung in import; 2 nodes down** |
| 16 | 12489181 | copper | 3 | -- | -- | -- | -- | -- | -- | Copper start failed (nodes down) |
| 16 | 12489194 | yeet | 1 | 96.3 | 127.8 | 224.1 | -- | 1.77 / 2.32 | `0794hqfa` | stalled at step 22, rc=143 (see below) |
| 16 | 12489194 | direct | 2 | -- | 199.3 | 199.3 | 1764 | 2.60 / 2.74 | `ge5fw6n5` | ok |
| 16 | 12489194 | direct | 3 | -- | 114.8 | 114.8 | 1766 | 2.34 / 2.46 | `gvuu0ag4` | ok |
| 16 | 12489194 | yeet | 4 | 91.4 | 115.8 | 207.2 | 1768 | 1.39 / 1.54 | `vlx0g8gq` | ok |

(*) In the 2N Copper import probes, `torch.__file__` resolved to the /lus
site-packages, not the Copper mount, so those two numbers may not measure
Copper. The 2N sanity job `12489175` (shared venv, `discover`) did import
torch through the mount (`/tmp/foremans/copper-12489175-discover/lus/...`):
Copper start 16.6 s, `import torch` 33.3 s on every rank. A direct /lus
import in the same job took 2.0 s. I did not confirm whether the 2N training
reps imported through the mount.

Logs: `/lus/tegu/projects/datascience/foremans/projects/saforem2/copper-vs-yeet-20261219/logs/<job>/`
(`summary.txt`, `<tag>.train.log`, `<tag>.yeet.log`, `<tag>.import.log`, `copper-<tag>/`).

## What failed

**Copper at 8 and 16 nodes (12489180, 12489181).** Copper itself started in
17 s on every node. After the ranks launched, only the first node's ranks got
through `import torch` (12 of 96 ranks at 8N, 24 of 192 at 16N). On every
other node the ranks sat in `D`/`S` state in `d_alloc_parallel` /
`request_wait_answer` (FUSE lookups) with only 16 files mapped, so they had not
even loaded torch, and `cu_fuse` ran at 98-100% of one core. Nothing changed for
17+ minutes. 16N ended with `ping failed ... No reply from x1921c5s0b0n0-hsn0,
x1921c5s3b0n0-hsn0 after 108s` and rc=127. I sent SIGTERM to the 8N launch
(rc=127). Three nodes, `x1921c0s1b0n0`, `x1921c5s0b0n0` and `x1921c5s3b0n0`,
were then `down` in PBS ("node down: communication closed"). The next Copper
start in each job failed because the `discover` address-book mpirun could not
reach the dead node (`Couldn't forward RPC launch ... Resource temporarily
unavailable`), so rep 3 never ran. I deleted both jobs. All three nodes are back
in service now.

**Other notes on Copper:**
- `--copper-address-book facility` fails on Sunspot ("prepared address book
  generation failed"), as expected. `discover` works.
- ezpz 0.43.1 binds ranks with `list:1-8:...:41-48:53-60:...`, and Copper pins
  `cu_fuse` to cores 48-51. Rank 5 on each node shares core 48 with `cu_fuse`.
  That overlap is one core, and it does not explain a hang that started before torch loaded.

**Yeet 16N rep 1 (12489194).** Yeet worked and the run reached step 22. It
then dropped to ~146 tps and was terminated at 1799 s (rc=143). The same arm
passed in 12489181 and in rep 4 of this job, so I count it as a training-side
stall that has nothing to do with the launch method. I did not look into it further.

## Read

- **Yeet** costs 71-101 s of broadcast, growing slowly from 2N to 16N. After
  that, `import torch` takes 1.3-1.8 s per rank, and the run reaches step 1 in
  51-128 s, most of which is cold compile.
- **Direct /lus** (no yeet) reached step 1 at 8N/16N in 89-199 s. That is no
  slower than yeet's broadcast + launch total (160-224 s) and saves the
  broadcast. `import torch` took 2.3-2.6 s per rank. The first direct rep in
  each job was the slow one (cold Lustre client cache). At 8-16N on Sunspot,
  skipping yeet is competitive. This needs a check at larger N before
  production depends on it.
- **Copper** gave no startup win at 2N (87-277 s vs 51-68 s + broadcast). It hung
  and took nodes down at 8N and 16N. I would not use `--copper` on Sunspot until
  the multi-node hang is understood (Copper/margo over cxi with the `discover`
  address book is the first suspect). Aurora results are being collected separately.

## Pending

- No more Copper runs at 8N+ on Sunspot, so the node-down failure should not happen again.
- Whether the 2N Copper train reps imported through the mount (see (*)).
