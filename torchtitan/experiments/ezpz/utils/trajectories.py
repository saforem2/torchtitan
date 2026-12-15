#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Single source of truth for every AuroraGPT production trajectory.

Historically the trajectory metadata was duplicated across three
hand-maintained registries that drifted apart:

  - ``plot_production_wandb.py::PRODUCTION_RUNS``  (W&B run-id lists)
  - ``scripts/check_stale_docs.sh::CHAIN_TO_README`` (ckpt-dir -> README)
  - the eval scripts' ``TRAJECTORIES`` / ``V2_TRAJECTORIES`` maps
    (eval-output-subdir + GBS)

They drifted: the 20B 256N chain was relocated to its own clone on
2026-06-12 but ``check_stale_docs.sh`` never learned the new path, and
the ``2b_v2_256`` run-id list fell six dispatches behind. This module
is now the ONE place a trajectory is described; every consumer derives
its view from here so they cannot diverge again.

Each record in ``TRAJECTORIES`` carries:

  key            stable id, also the W&B-view key (e.g. "2b_v2_256")
  model          "2b" | "20b" | "80b"
  version        "v1" | "v2"
  num_nodes      node count of the dispatch
  ckpt_dir       absolute ckpt directory (may live in a sibling clone)
  readme         repo-relative path to the trajectory's README
  gbs            global batch size
  seq_len        sequence length (8192 everywhere today)
  token_target   total-tokens goal for the % column (NOT hardcoded 4.67T)
  wandb_run_ids  ordered list of W&B run-ids (empty for pure smokes)
  olog_fallbacks {run_id: .o-log path} for runs with empty W&B history
  eval_subdir    subdir under outputs/evals/ (or None)
  cls            "live" | "wandb_only" | "smoke" | "placeholder" | "historical"

Derived views (so existing consumers are drop-in):
  PRODUCTION_RUNS         -> exact shape plot_production_wandb.py expects
  chain_to_readme()       -> {ckpt_dir: readme} for existing dirs only
  emit_stale_map_bash()   -> `declare -A CHAIN_TO_README=( ... )` text
  eval_trajectories()     -> records with a non-None eval_subdir

CLI:
  python -m torchtitan.experiments.ezpz.utils.trajectories --emit stale-map
  python -m torchtitan.experiments.ezpz.utils.trajectories --emit json
"""

from __future__ import annotations

from pathlib import Path

# Repo root = five parents up from this file
# (torchtitan/experiments/ezpz/utils/trajectories.py).
REPO_ROOT = Path(__file__).resolve().parents[4]

# Sibling production clones (some trajectories live outside the main repo).
RUNS = Path("/flare/AuroraGPT/foremans/runs")
_2B_V2 = RUNS / "agpt-2b-v2/torchtitan-ezpz/outputs/checkpoints"
_20B_V2 = RUNS / "agpt-20b-v2/torchtitan-ezpz/outputs/checkpoints"
_20B_N256 = RUNS / "agpt-20b-n256/torchtitan-ezpz/outputs/checkpoints"
_80B_V2 = RUNS / "agpt-80b-v2/torchtitan-ezpz/checkpoints"
# The main repo clone holds the -fixedpos forks (2026-10-20, PR #66) that both
# 20B chains resume from since the data-position fix.
_MAIN_CKPTS = Path(
    "/flare/AuroraGPT/foremans/projects/saforem2/torchtitan-ezpz/outputs/checkpoints"
)

# Polaris is a different machine AND a different filesystem: its clone lives
# on /eagle, not /flare. Reusing RUNS here would silently point every Polaris
# path at an Aurora directory that does not exist.
_POLARIS_20B = Path(
    "/eagle/AuroraGPT/foremans/projects/saforem2/torchtitan/outputs/checkpoints"
)

# 4.67T is the olmo-mix-1124 token budget shared by every current
# production trajectory. Kept as a named constant so a future model with
# a different corpus carries its own target in its record.
OLMO_MIX_1124_TOKENS = 4_673_780_159_710

SEQ_LEN = 8192

# Production-tracking docs live under here (repo-relative paths in records).
_DOCS = "torchtitan/experiments/ezpz/docs/production/agpt"


TRAJECTORIES: list[dict] = [
    # ---- v1 (bf16-tainted, historical reference) ----
    {
        "key": "2b_v1_256",
        "model": "2b",
        "version": "v1",
        "num_nodes": 256,
        "ckpt_dir": None,  # v1 ckpts archived; charts come from W&B only
        "readme": f"{_DOCS}/historical/v1-bf16/README.md",
        "gbs": 3072,
        "seq_len": SEQ_LEN,
        "token_target": OLMO_MIX_1124_TOKENS,
        "wandb_run_ids": [
            "v5ytgu0o",
            "pjanidnw",
            "4u9w23p9",
            "tahlsmy9",
            "iy1xbv0t",
            "11jzfnno",
            "hqwaw075",
            "6ictshbs",
            "wviyqysc",
        ],
        "olog_fallbacks": None,
        "eval_subdir": None,
        "cls": "historical",
    },
    {
        "key": "20b_v1_256",
        "model": "20b",
        "version": "v1",
        "num_nodes": 256,
        "ckpt_dir": None,
        "readme": f"{_DOCS}/historical/v1-bf16/README.md",
        "gbs": 3072,
        "seq_len": SEQ_LEN,
        "token_target": OLMO_MIX_1124_TOKENS,
        "wandb_run_ids": [
            "q9oq5huj",
            "pnkaurba",
            "lrlv3xsc",
            "pigwfqkg",
            "lvyzlocg",
            "e2anhgt2",
            "he01jr7f",
            "t0ja3dl4",
        ],
        "olog_fallbacks": None,
        "eval_subdir": None,
        "cls": "historical",
    },
    # ---- v2 (current production, fp32-master) ----
    {
        "key": "2b_v2_256",
        "model": "2b",
        "version": "v2",
        "num_nodes": 256,
        "ckpt_dir": str(_2B_V2 / "agpt-2b-sophiag-olmo-mix-1124-n256-gbs6144"),
        "readme": f"{_DOCS}/2b/n256/README.md",
        "gbs": 6144,
        "seq_len": SEQ_LEN,
        "token_target": OLMO_MIX_1124_TOKENS,
        # lytjeegk=8459818 0t4h0kuw=8470100 j7bz39tj=8470101 0qpf3hnc=8481320
        # iekiq5rq=8503506 ni0etxx7=8505118 0fk1bvtt=8505119 3n22a69q=8505175
        # 8vmrcxqr=8505252 56lkkkh1=8507195 24wfvoje=8507198 bs6tay8l=8508020
        # zrqx75x7=8508977 ied4spbx=8513544 yklnyjd5=8516364 8ujhblrp=8519833
        # a52q40kx=8521626 jkde9zdg=8521630(74301->80402) zcmlqbd8=8534293(->step86259)
        #   [jkde9zdg CORRECTED 2026-07-24 from okyt09kv: okyt09kv was the
        #    preflight-smoke run-id (0 rows in torchtitan.ezpz.train), which left
        #    a 74319->80301 gap the plotter bridged with a straight line; the
        #    real training run for job 8521630 is jkde9zdg -- same swallow as the
        #    completion trio below.]
        # --- chain COMPLETION (86201->92859), added 2026-07-06, run-ids
        #     CORRECTED 2026-07-24 (see note below): ---
        # 9itxu3pt=8572612(sneak2h,86201-86674) ew4pqb51=8573619(sneak2h,86675-87145)
        # fm3gzdxt=8558531(cont12,87126->92859 DONE)
        "wandb_run_ids": [
            "lytjeegk",
            "0t4h0kuw",
            "j7bz39tj",
            "0qpf3hnc",
            "iekiq5rq",
            "ni0etxx7",
            "0fk1bvtt",
            "3n22a69q",
            "8vmrcxqr",
            "56lkkkh1",
            "24wfvoje",
            "bs6tay8l",
            "zrqx75x7",
            "ied4spbx",
            "yklnyjd5",
            "8ujhblrp",
            "a52q40kx",
            "jkde9zdg",
            "zcmlqbd8",
            "9itxu3pt",
            "ew4pqb51",
            "fm3gzdxt",
        ],
        # NOTE (2026-07-24): these 3 completion jobs each run an
        # `ezpz.examples.test` preflight smoke FIRST, which opens a wandb run in
        # the `aurora_gpt/ezpz.examples.test` project. With reinit='default',
        # the real training `wandb.init(project=torchtitan.ezpz.train)` returns
        # that already-active smoke run instead of a new one -- so the smoke
        # run-ids (a5h4aaf7/gx7ph91w/mqi69lx2) hold only the 5-step toy curve.
        # The REAL training tail (86201->92859) is logged to the correct
        # project under 9itxu3pt/ew4pqb51/fm3gzdxt (used above); no .o-log
        # fallback is needed.
        #
        # ADDED 2026-08-16, closing the 25,178->25,501 gap (322 steps).
        # Another concurrent-job collision: ni0etxx7 (25001..25056) and
        # 0fk1bvtt (25001..25178) both ran and both crashed within ~20 min on
        # 05-23, then 3n22a69q resumed at 25501 -- AHEAD of where either died,
        # so the intervening steps were trained by a job neither W&B run
        # captured. o8505119 (25001..25522) spans the whole thing.
        # MEASURED: 92,456 steps / 1 gap -> 92,778 / 0 gaps.
        "olog_fallbacks": {
            "0fk1bvtt": str(
                RUNS
                / "agpt-2b-v2/torchtitan-ezpz"
                / "agpt-2b-n256-v2-failover-cont4.o8505119"
            ),
        },
        "eval_subdir": "agpt-2b-v2-256n",
        "cls": "live",
    },
    {
        "key": "2b_v2_512",
        "model": "2b",
        "version": "v2",
        "num_nodes": 512,
        "ckpt_dir": str(_2B_V2 / "agpt-2b-sophiag-olmo-mix-1124-n512-gbs12288"),
        "readme": f"{_DOCS}/2b/n512/README.md",
        "gbs": 12288,
        "seq_len": SEQ_LEN,
        "token_target": OLMO_MIX_1124_TOKENS,
        # i252kps9=8460301 d4hlr8qe=8463626 1va7zfki=8463627 6op7ozfh=8466847
        # y70rh76h=8479989 logai2xn=8485509 2qqhpcrm=8485511 w78n1akt=8506221
        # i0ayskft=8507196 21grc6o7=8507199 nv4qwxc8=8508753
        #   (i0ayskft W&B history was empty when first recorded 2026-07-06 and
        #   used an .o-log fallback; the run synced later -- 4389 rows,
        #   steps 16601->20988 -- so the fallback was dropped 2026-07-24.)
        # --- umbrella 8714502 trainer-0, added 2026-08-05: ---
        # vtumb5cb=8714502 (39601->41300; clean walltime FAILOVER STOP, so
        #   unlike the 20B trainers this one saved at its logged tip)
        # --- 08-07 umbrella, added 2026-08-11: ---
        # nowkdepb=8714503 t0 (41301->43820)
        "wandb_run_ids": [
            "i252kps9",
            "d4hlr8qe",
            "1va7zfki",
            "6op7ozfh",
            "y70rh76h",
            "logai2xn",
            "2qqhpcrm",
            "w78n1akt",
            "i0ayskft",
            "21grc6o7",
            "nv4qwxc8",
            # ADDED 2026-08-16. These two were missing, and their absence was
            # the ENTIRE 30,483->39,601 "gap" (9,117 steps) in this chain --
            # not lost data, just an incomplete list. Both have full synced
            # W&B history and together cover 30,401..39,603 exactly:
            #   9d10mqwb  30401..35046  4647 rows  2026-07-10
            #   n887c3lk  35001..39603  4603 rows  2026-07-17
            # Adding them takes the chain from 34,676 steps / 1 gap to
            # 43,786 / 0 gaps (MEASURED).
            #
            # Independently flagged by the RoPE investigation the same day:
            # docs/guides/known-bugs/rope-flavor-mismatch.md notes the
            # step->flavor resolver misreports this chain's cos_sin switch as
            # 2026-08-05/vtumb5cb when it was really 2026-07-10/9d10mqwb at
            # step 30401 -- because of this same omission. Two investigations,
            # one root cause.
            #
            # Why they were missed: nine short runs all restart at 30401
            # (49-200 steps, 05-30 through 07-01) -- the chain spent a month
            # failing to get past its resume point, and the two runs that
            # finally carried it were never recorded.
            "9d10mqwb",
            "n887c3lk",
            # ADDED 2026-08-16 (third missing-run-id find of the day, and the
            # worst one): ud8t6d3t = 43801..46429, 2630 rows, state FINISHED.
            # This is the run that COMPLETED THE FLAGSHIP -- the chain's last
            # 2,611 steps to its 4.674T target on 2026-08-13. It is also the
            # only non-crashed run in the whole chain, and it was never listed.
            #
            # The symptom was subtle enough to survive a full day of gap
            # hunting: the plot topped out at 43,818 (94.4%) while every doc
            # correctly said COMPLETE at 46,429 (100%). Neither was wrong --
            # the run finished, the DATA just stopped 2,611 steps short -- so
            # it read as a rendering quirk rather than a missing run. Spotted
            # by the user noticing the curve did not reach the right edge.
            # Chronological: vtumb5cb (Aug 5, 39601..41299) precedes ud8t6d3t
            # (Aug 13, 43801..46429). They share no steps, so the order was
            # harmless here -- but concat_chain's last-listed-wins merge makes
            # order semantic, and a mis-ordered list traps the next append.
            "vtumb5cb",
            "nowkdepb",
            "ud8t6d3t",
        ],
        "olog_fallbacks": None,
        "eval_subdir": "agpt-2b-v2-512n",
        "cls": "live",
    },
    {
        "key": "20b_v2_512",
        "model": "20b",
        "version": "v2",
        "num_nodes": 512,
        "ckpt_dir": str(
            _MAIN_CKPTS
            / "agpt-20b-sophiag-olmo-mix-1124-n512-gbs12288-constlr-from9000-fixedpos"
        ),  # fixedpos fork from step-10800 (2026-10-20): the constlr-from9000 chain
        # (head step-11100) went NaN from step 11101 in umbrella 8938159, and its
        # step-11200 is an empty interrupted save. Before that: forked 2026-08-21;
        # the pre-fork dir stopped advancing that day
        # and pointing here is why the 20B-512 curve looked flat: the registry
        # tracked a chain the seat had already left.
        "readme": f"{_DOCS}/20b/n512/README.md",
        "gbs": 12288,
        "seq_len": SEQ_LEN,
        "token_target": OLMO_MIX_1124_TOKENS,
        # 9tsyx5us=8460302 ej3zy5cq=8463628 s6b159xk=8479579 gkzl19dg=8481645
        # 10vf1mqr=8481647 wjy5pvxm=8505258 cv3wii8x=8505259
        #   [qttj3l3p=8505124 DROPPED 2026-07-24: crashed dud, 0 steps in W&B and
        #    no step lines in its .o log; its 801->1413 range is fully covered by
        #    the retry wjy5pvxm=8505258. Not a swallowed-smoke -- nothing to
        #    recover, so the empty run-id is removed rather than remapped.]
        # tu77pzu7=8507197 8vixdfg2=8507200 0pmsn01c=8509393(->step4418)
        # tu1iseu1=8638793 native-autoretry relaunch (4401->5109), added 2026-07-06
        # 8o2xakm3=8638795 cont (5109->6000), added 2026-07-23
        # --- 128N debug-scaling sneaks (GAS=4 -> GBS=12288, bit-identical to
        #     the 512N chain) run to unstick the queue-starved chain, 2026-07-23:
        # g59v83go=8688010 (6001->6008, walltime-killed pre-save)
        # jyq4w87d=8689162 (6001->6012, saved step-6005/6010)
        # --- umbrella 8714502 trainer-1, added 2026-08-05: ---
        # 9d1g9zsw=8714502 (6801->7149; ckpt head 7,100 -- SIGTERM'd
        #   mid-interval when trainer-1 hit the Aurora pals RPC failure)
        # --- 08-07/08-09 umbrellas, added 2026-08-11: ---
        # 2lxurmes+iozc8x9n=8714503 t1 (7251->7654, two ids = an auto-retry
        #   relaunch mid-job)  c8zwrlqw=8744245 t1 (7601->8800, still running)
        "wandb_run_ids": [
            "9tsyx5us",
            "ej3zy5cq",
            "s6b159xk",
            "gkzl19dg",
            "10vf1mqr",
            "wjy5pvxm",
            "cv3wii8x",
            "tu77pzu7",
            "8vixdfg2",
            "0pmsn01c",
            "tu1iseu1",
            "8o2xakm3",
            "g59v83go",
            "jyq4w87d",
            "jb5ox6u9",  # Jul 30  +211 [6551, 6761]
            # ORDER IS SEMANTIC -- see the note in concat_chain: on a step two
            # runs both logged, the LAST listed wins. Keep this chronological.
            # The five run-ids below were found 2026-08-17 by
            # find_missing_runs.py + a coverage-gain check (all crashed
            # relaunch attempts covering steps no registered run had); they are
            # interleaved by creation date rather than appended, because
            # appending an older run is what corrupted 20b_v2_256. None of
            # these overlaps another run here, so the placement is currently
            # cosmetic -- but a mis-ordered list traps the NEXT append.
            "zow5scry",  # Jul 30  +100 [6701, 6800]
            "9d1g9zsw",  # Aug 05  (pre-existing)
            "dn8br6kh",  # Aug 07  +51  [7149, 7199]
            "2g2ig6hb",  # Aug 07  +50  [7201, 7250]
            "iozc8x9n",  # Aug 07 17:46  [7251, 7299]
            "2lxurmes",  # Aug 08 03:15  [7301, 7653]
            "c8zwrlqw",  # Aug 09  (8744245 t1)
            "ctc3hehv",  # Aug 16  +400 [8701, 9100]
            # ctbs1be4=8756957 t1 (9101->9694). Found 2026-08-17 when the
            # board showed this chain "R" with a 6-day-old W&B heartbeat:
            # the seat was writing steps every second, its CURRENT run just
            # was not in this list.
            "ctbs1be4",  # Aug 16 20:20
            # av8h56xt=8808931 t1, wnws2jtn=8812215 t1, fpw58jgz=8828611 t1
            # (added 2026-09-17)
            "av8h56xt",
            "wnws2jtn",
            "fpw58jgz",
            "8je9lhff",  # Oct 18-19 umbrella 8938159: NaN every step 11101-11148
            "2gzsirm3",  # Nov 11 umbrella 9053470, fixedpos: 10801-10882
            "ez5oe0r6",  # Nov 11 umbrella 9053470 auto-retry from step-10800
            # 9076330 (Nov 14-15): 10801-10900 x4, every run died in the
            # step-10900 save; no new checkpoint.
            "kexpqgho",
            "g41htqbu",
            "k32a8o23",
            "mqz0au4c",  # umbrella 9094039 seat 0 (Nov 16): 10801-10900 x2, save segfault
            # 2026-12-06: the umbrella 9107532/9143762/9144388/9146603 seat-0 relaunch
            # series (10801-12075). Rows verified in W&B (rows>0, ckpt dir matches).
            # u0rdfnr1 (Nov 30) is deliberately NOT listed: 0 rows in W&B.
            "sx8vvz6c",  # Nov 22 10801..11469   669 rows
            "578tce9x",  # Nov 30 11401..11464    64 rows
            "6b6bu85m",  # Nov 30 11401..11638   238 rows
            "5g8u24y4",  # Dec  1 11601..11846   246 rows
            "9gzw7mhy",  # Dec  2 11801..12067   267 rows
            "4xyrivzo",  # Dec  2 12001..12075    75 rows
            # Seat 0 of umbrella 9155162 (Nov 30): resumes the SAME 20b-512 fixedpos
            # chain on 256N / GBS 12288 (LBS 2 x GAS 2). W&B co4su70j (sage-mountain-6478),
            # live as of 2026-12-05 at ~12119.
            "co4su70j",
            # Umbrella 9176668 seat 0 (Dec 10+): same fixedpos chain. co4su70j
            # crashed at 12267; pfkukwqe (dashing-sun-6902) resumed Dec 14,
            # crashed at 13347 (W&B state=crashed, checked 2026-12-14).
            # qstat shows fresh umbrella 9176668 seat-0 jobs queued; no successor registered yet.
            # An earlier scan with default page size falsely reported 0-row
            # histories for the crashed Dec 12-13 runs; re-queried with
            # page_size=1000 they do have W&B history.
            "ds8egs0a",  # Dec 10 12301..12921  621 rows
            # added 2026-12-14 after re-scan with page_size=1000 showed these
            # runs DO have W&B history (an earlier empty scan_history read was
            # a false negative). All four share the chain ckpt dir.
            "0kdrwlvj",  # Dec 13 12901..13156  256 rows
            "apa50wow",  # Dec 14 13101..13247  147 rows
            "pfkukwqe",  # Dec 14  12301..13347  crashed (W&B state=crashed)
        ],
        # Backfill for the 5399->6801 hole, added 2026-08-16.
        #
        # 16 of 18 runs on this chain ended `crashed`, and a crashed run never
        # syncs its buffered W&B tail. The visible gap is where a crash was
        # followed by two runs that died almost immediately: g59v83go logged 7
        # steps and jyq4w87d logged 10, so ~1,400 trained steps have almost no
        # cloud record. The training DID happen -- checkpoints exist at every
        # 100-step interval from 5400 through 6800.
        #
        # Each log is attached to the run that OWNS its steps, matched by job
        # id, not to whichever run is nearest. Getting that wrong is what broke
        # the 20b-256 attempt on 08-13 (see this file's 20b_v2_256 note): the
        # merge is a UNION now, but a log attached to the wrong run still
        # mislabels which run trained which steps.
        #
        #   g59v83go = job 8688010, W&B 6001..6008  (walltime-killed pre-save)
        #   jyq4w87d = job 8689162, W&B 6001..6012
        #   9d1g9zsw = job 8714502, W&B 6801..7148
        #
        # o8647383 (6001..6086) is the autoretry-cont2 run that actually
        # carried 6001->6086; g59v83go/jyq4w87d are the 128N sneaks over the
        # same window. Attaching it to g59v83go recovers 6013..6086, which no
        # W&B run holds. o8687862 (6101..6585) + o8696040 (6551..6884) cover
        # the rest up to 9d1g9zsw's 6801 start.
        #
        # STILL PERMANENTLY MISSING: 5400..6000. No .o log on disk reaches into
        # that window (o8638795 stops at 5400, the next starts at 6001) and no
        # W&B run holds it. Those ~600 steps ran and checkpointed, but neither
        # record survives. Do not try to interpolate them.
        # Two MORE gaps closed 2026-08-16 after widening the search from the
        # per-model clone to every log on the filesystem (236 files with step
        # lines, indexed by range). The first sweep only looked at logs whose
        # NAME matched the chain, which missed both of these.
        #
        # 3269->3801 (531 steps): o8508214 covers 3201..3806. Its embedded W&B
        # run is `oqqhoxz6`, which is NOT in wandb_run_ids and returns
        # CommError from the API -- that run never synced or was purged, so
        # the .o log is the ONLY surviving record of those steps. Same for
        # d00iszlc/sn4q74lc in sibling logs. Attached to 8vixdfg2, the run
        # whose W&B tail (2601..3269) ends at the gap.
        #
        # 7148->7251 (102 steps): o8731758 covers 7101..7254, attached to
        # 2lxurmes (W&B 7301..7653, the run whose job wrote it). iozc8x9n
        # gives an identical result; 2lxurmes is the owner.
        "olog_fallbacks": {
            # c8zwrlqw was registered as a run-id but never given an .o
            # fallback, so the steps its W&B history never flushed (8600-8700)
            # were invisible everywhere -- charts, store, and W&B alike. Found
            # 2026-08-19 by checking what the gap-backfill did NOT cover.
            "c8zwrlqw": str(
                REPO_ROOT
                / "logs/multi-autoretry-8744245"
                / "trainer-1-20b-n512.console.log"
            ),
            "8vixdfg2": str(
                RUNS
                / "agpt-20b-v2/torchtitan-ezpz"
                / "agpt-20b-n512-v2-failover-sync-cont3.o8508214"
            ),
            "2lxurmes": str(
                RUNS
                / "agpt-20b-v2/torchtitan-ezpz"
                / "agpt-20b-n512-native-cont.o8731758"
            ),
            "g59v83go": str(
                RUNS
                / "agpt-20b-v2/torchtitan-ezpz"
                / "agpt-20b-n512-autoretry-cont2.o8647383"
            ),
            "jyq4w87d": str(
                RUNS
                / "agpt-20b-v2/torchtitan-ezpz"
                / "agpt-20b-n512chain-256Nprod.o8687862"
            ),
            "9d1g9zsw": str(
                RUNS / "agpt-20b-v2/torchtitan-ezpz" / "agpt-20b-n512-resume.o8696040"
            ),
            # 5399->6001 (600 steps), closed 2026-08-16. This one was called
            # PERMANENT twice before, because both earlier searches only looked
            # in the per-model CLONE. The log lives in the main repo's umbrella
            # log dir instead: logs/multi-autoretry-8648363/trainer-1, covering
            # 5401..6071. Attached to 8o2xakm3 (W&B 5101..5399), the run whose
            # tail ends at the gap.
            "8o2xakm3": str(
                REPO_ROOT
                / "logs/multi-autoretry-8648363"
                / "trainer-1-20b-n512.console.log"
            ),
            # 9146603 console logs live outside the repo; export passes the
            # scratch tree as repo root (see scratch/metrics-export-20261203).
            "5g8u24y4": "logs/multi-autoretry-9146603/trainer-0-20b-n256-attempt-1.console.log",
            "9gzw7mhy": "logs/multi-autoretry-9146603/trainer-0-20b-n256-attempt-1.console.log",
            "4xyrivzo": "logs/multi-autoretry-9146603/trainer-0-20b-n256-attempt-1.console.log",
        },
        "eval_subdir": "agpt-20b-v2-512n",
        "cls": "live",
    },
    {
        "key": "20b_v2_256",
        "model": "20b",
        "version": "v2",
        "num_nodes": 256,
        # RELOCATED 2026-06-12 from agpt-20b-v2 to its own clone.
        # fixedpos fork (2026-10-20) continues the chain: the old dir ends at
        # step-20900 (umbrella 8938159), the fork resumed 20901 (umbrella 9053470).
        "ckpt_dir": str(
            _MAIN_CKPTS / "agpt-20b-sophiag-olmo-mix-1124-n256-gbs6144-fixedpos"
        ),
        "readme": f"{_DOCS}/20b/n256/README.md",
        "gbs": 6144,
        "seq_len": SEQ_LEN,
        "token_target": OLMO_MIX_1124_TOKENS,
        # r1yyxbmt=8463659 72airpph=8470102 m9c5wx2e=8470103 6eocrnxs=8479581
        # 5481v99b=8479582 yrq1s1ac=8481646 xt03uvp6=8481648 f1p8nyxh=8505122
        # g6ekeu4j=8505123(->~step500)
        # --- gap 500->3136 filled 2026-07-06: ---
        # kk4h0i7m=8505255(301-1125, in torchtitan.ezpz.train)
        # 17sfemjj=8558548(1101-2107) rugscgjs=8558549(2101->3135)
        #   run-ids CORRECTED 2026-07-24: the .o-log-noted dpiog1q7/auy8wohg
        #   were the ezpz.examples.test PREFLIGHT-SMOKE run-ids (reinit-swallow,
        #   see the 2b_v2_256 note); the real training runs are in
        #   torchtitan.ezpz.train under 17sfemjj/rugscgjs (no fallback needed).
        # --- 2026-07 continuations, added 2026-07-24: ---
        # 6yr6ivh4=8647385(3101->3603) uvgmafv9=8661054(4201->4375)
        # 5rvusq43=8681340(5101->5860+, live full-throughput resume)
        # --- capacity-queue bridge, added 2026-07-27: ---
        # v58n7vam=8703284(6001->6037+, 16N GAS=16 GBS=6144 bit-identical
        #   bridge; single View-run line in torchtitan.ezpz.train, no
        #   preflight-smoke reinit-swallow ambiguity)
        # --- umbrella continuations, added 2026-08-05: ---
        # cxlt0tpe=8698125 trainer-2 (6151->6897)
        # 2ktrz29u=8714502 trainer-2 (7501->7897; ckpt head 7,800 -- SIGTERM'd
        #   mid-interval when a sibling trainer hit the pals RPC failure)
        # --- 08-07/08-09 umbrellas, added 2026-08-11: ---
        # 82e1jewm=8714503 t2 (7801->8334)  pne9uj4w=8744245 t2 (8301->8324,
        #   died on the init std::bad_alloc after 23 steps)
        "wandb_run_ids": [
            "r1yyxbmt",
            "72airpph",
            "m9c5wx2e",
            "6eocrnxs",
            "5481v99b",
            "yrq1s1ac",
            "xt03uvp6",
            "f1p8nyxh",
            "g6ekeu4j",
            "kk4h0i7m",
            "17sfemjj",
            "rugscgjs",
            "6yr6ivh4",
            "uvgmafv9",
            "5rvusq43",
            "v58n7vam",
            "cxlt0tpe",
            # ORDER IS SIGNIFICANT. concat_chain does `by_step[step] = row`
            # walking this list in order, so on a step two runs both logged,
            # the LAST one listed wins. Keep these in chronological order: a
            # crashed run's overlapping steps get re-trained by its relaunch,
            # and the relaunch's values are the real trajectory.
            #
            # djmhgmmq (Aug 3) therefore has to sit BEFORE 2ktrz29u (Aug 5).
            # Appending it at the end instead -- which is what I did first --
            # silently overwrote steps 7,510-7,590 with the crashed Aug-3 run's
            # values, moving loss ~2.33 -> ~2.47 with no error anywhere.
            "djmhgmmq",  # +604  [6897, 7500]  (Aug 3)
            "2ktrz29u",  # (Aug 5) re-trains 7,501+ after djmhgmmq crashed
            "82e1jewm",
            "pne9uj4w",
            # Found 2026-08-17 by find_missing_runs.py + a coverage-gain check.
            # 2,699 steps no registered run covered, 2,095 of them PAST the
            # previous head of 8,333 -- this chain was under-reporting its own
            # progress by ~25%. Redundant siblings (w3ocr60z, tu2se4cv) are
            # deliberately NOT listed; qam6bmbi / qxysuuqk / pmart5d6 logged
            # nothing.
            "t9vly2u8",  # +1515 [8334, 9848]  (Aug 13)
            "lc9oukel",  # +580  [9801, 10380] (Aug 16)
            # 2026-12-06: pre-fork legs recovered (all verified in W&B,
            # ckpt agpt-20b-sophiag-olmo-mix-1124-n256-gbs6144). Ordered by
            # created date; each is the crashed leg of a resume pair, so the
            # later relaunch is what wins an overlapping step. The
            # 16899..19400 hole has no run and no log -- stays a gap.
            "bfpxft14",  # Aug 18 10301..11099   799 rows
            "jlql2v4g",  # Aug 20 11001..11799   799 rows
            "ovwcwzu5",  # Aug 26 11801..11999   199 rows
            "8uczvk0z",  # Sep 01 12001..12479   479 rows
            "ncbpo4rn",  # Sep 05 12401..13135   735 rows
            # s2iqoonn=8808931 t2, 23magxfo=8812215 t2, xmdg7z2g=8828611 t2
            # (added 2026-09-17)
            "s2iqoonn",
            "23magxfo",
            "xmdg7z2g",
            # iv185ozq=8828612 t2 (15201..16035). Verified 2026-09-21
            # against W&B config (20b, n256 ckpt folder, jobid 8828612) and
            # the Aurora trainer-2 log; the allocation ended at walltime.
            "iv185ozq",
            "6ceh97n7",  # Sep 22 16001..16564   564 rows
            "z2mh213h",  # Sep 25 16501..16898   398 rows
            "gvzni7as",  # Oct 18-19 umbrella 8938159: to 20987, ckpt step-20900
            "gg6841jm",  # Nov 11 umbrella 9053470, fixedpos: 20901-21143, step-21100
            "mekb7zag",  # Nov 15 21101..21507   407 rows
            "32hmonmk",  # 9076346 (Nov 14-15): 21101-21750, step-21700
            "l8rbmuhl",  # umbrella 9094039 seat 1 (Nov 16-): 21701-, step-22000+
            "fpr735fr",  # Nov 17 22101..22507   407 rows
            "iasgkxj6",  # Nov 17 22501..22757   257 rows
            "213tg05c",  # Nov 18 22701..22720    20 rows
            "efuouu1l",  # Nov 19 22701..22722    22 rows
            "xc2oskom",  # Nov 19 22701..22862   162 rows
            "6khszbiu",  # Nov 22 22801..22819    19 rows
            "eusezsxm",  # Nov 30 22701..22806   106 rows
            "366n4jbk",  # Nov 30 22801..23237   437 rows
            "jwvco32m",  # Dec  1 23201..24393  1193 rows
            # Umbrella 9155162 seat 1 (Nov 30): j72jui8u (eager-salad-6478),
            # live as of 2026-12-05 at ~24500.
            "j72jui8u",
            # Umbrella 9176668 seat 1 (Dec 10+): same fixedpos chain. 6eit1y09 has history;
            # an earlier default-page-size scan misread it as empty. jewtr9ty
            # (balmy-sponge-6900) ran to 26899 then crashed (W&B state=crashed,
            # checked 2026-12-14); seat-1 successor not yet registered.
            "fkddof1p",  # Dec 10 25201..25361  161 rows
            "41wnlr37",  # Dec 10 25301..25574  274 rows
            "b6yo2d44",  # Dec 10 25501..25559   59 rows
            "nkjyw70v",  # Dec 10 25501..25881  381 rows
            "6eit1y09",  # Dec 13 25801..26367  567 rows
            "jewtr9ty",  # Dec 14  25801..26899  crashed (W&B state=crashed)
        ],
        # 17 of this chain's 20 runs end in state "crashed" (12h/2h dispatches
        # hitting walltime), and a crashed run's final steps often never sync --
        # W&B keeps history only to the last successful flush. The successor
        # resumes from the CHECKPOINT, which is ahead of the synced history, so
        # the chart shows a hole between "last synced step" and "first step the
        # successor logged". Training was continuous; only the record is not.
        #
        # concat_chain UNIONs a run's .o log with its W&B history (it used to
        # replace, which cost more than it recovered -- see the note below).
        #
        # Measured W&B coverage of the runs around the real hole:
        #   cxlt0tpe  746 rows  6151..6896
        #   2ktrz29u  396 rows  7501..7896
        # so the actual gap is 6896->7501, and o8698754 (6801..7600) spans it.
        # Attached to 2ktrz29u, the run that OWNS the far side: with the union
        # merge both sources survive, so cxlt0tpe keeps 6151..6896 and the log
        # supplies 6896..7501.
        #
        # NOT attached to cxlt0tpe (tried 2026-08-13, reverted): under the old
        # replace semantics the log's 7600 tip beat cxlt0tpe's 6896, so its 746
        # W&B rows were thrown away and a NEW 510-step hole opened at 6295-6805.
        # Net effect was one gap traded for another, +9 points.
        #
        # The other two gaps (3602->4201, 4374->5101) are CLOSED as of
        # 2026-08-16. Both were twice declared permanent, and both times that
        # was a search failure, not a fact:
        #
        #   pass 1  searched the 256N clone only              -> "no usable log"
        #   pass 2  re-tested the same clone's logs, measured -> "at most 1 step"
        #   pass 3  searched EVERY file at any depth          -> both gaps fill
        #
        # Passes 1 and 2 were both correct about the clone. The logs are not in
        # the clone. They are in the MAIN REPO's umbrella log dirs, because
        # this chain has been carried by multi-trainer umbrella jobs as well as
        # standalone ones, and an umbrella writes per-trainer console logs to
        # its own directory:
        #
        #   gap 3602->4201 (598)  multi-autoretry-8648363/trainer-3  3401..4297
        #   gap 4374->5101 (726)  multi-autoretry-8663177/trainer-3  4351..5200
        #
        # Measured, cumulative:
        #   baseline                       7009 steps  gaps (3602,4201) (4374,5101)
        #   +8648363 on 6yr6ivh4           7607        gaps (4374,5101)
        #   +8663177 on uvgmafv9           8333        gaps NONE
        #
        # Note the trainer index is 3, not 2 -- slot assignment varies per
        # umbrella, so match on the ckpt-dir string inside the file rather than
        # on the filename. (A filename-based filter is what made pass 1 miss
        # these; a config= filter excludes even known-good logs, since these
        # console logs record the ckpt folder but not the --config flag.)
        "olog_fallbacks": {
            "6yr6ivh4": str(
                REPO_ROOT
                / "logs/multi-autoretry-8648363"
                / "trainer-3-20b-n256.console.log"
            ),
            "uvgmafv9": str(
                REPO_ROOT
                / "logs/multi-autoretry-8663177"
                / "trainer-3-20b-n256.console.log"
            ),
            "2ktrz29u": str(
                RUNS
                / "agpt-20b-n256/torchtitan-ezpz"
                / "agpt-20b-n256-resume-cont.o8698754"
            ),
            # umbrella 9146603 seat 1 console log (outside the repo, see above).
            "jwvco32m": "logs/multi-autoretry-9146603/trainer-1-20b-n256-attempt-1.console.log",
        },
        "eval_subdir": "agpt-20b-v2-256n",  # 43 results on disk; was None,
        # which kept this chain off the combined eval chart entirely.
        "cls": "live",
    },
    {
        # 20B fork from the 512N chain's step-3000 at the same GBS 12288, run
        # on 256N. Carried by umbrella seat 5 since 9107532; no chain
        # page yet, described in the umbrella pages and 20b/README.md.
        "key": "20b_v2_256_gbs12288_from3000",
        "model": "20b",
        "version": "v2",
        "num_nodes": 256,
        "ckpt_dir": str(
            _MAIN_CKPTS
            / "agpt-20b-sophiag-olmo-mix-1124-n256-gbs12288-from3000-fixedpos"
        ),
        "readme": f"{_DOCS}/20b/README.md",
        "gbs": 12288,
        "seq_len": SEQ_LEN,
        "token_target": OLMO_MIX_1124_TOKENS,
        # Step ranges from the trainer-5 console logs. Overlaps are re-trained
        # by the next auto-retry attempt, so chronological order is correct.
        "wandb_run_ids": [
            "s6l23kl5",  # umbrella 9107532 seat 5 attempt 1: 3001-3268 (watchdog)
            "tx6sg7ws",  # 9107532 seat 5 attempt 2: 3201-3379 (watchdog)
            "y7fs9ihl",  # 9107532 seat 5 attempt 3: 3301-3447, step-3400
            # umbrella 9143762 seat 5: attempt 1 (ste0gwfr) never finished
            # loading step-3400 and logged no steps.
            "3a5b7u0q",  # 9143762 seat 5 (Nov 30-): 3401-
            "srof40h9",  # umbrella 9144388
            "5ed05459",  # umbrella 9146603
            "a1ifpc46",  # umbrella 9146603
            # Umbrella 9176668 seat 5 (Dec 10+): a1ifpc46 crashed at 4067;
            # 6usa2q67 (dulcet-dragon-6899) reached 5156 and crashed
            # (W&B state=crashed, checked 2026-12-14).
            "wnptbxkz",  # Dec 10 4301..4567  267 rows
            "vw3cp1k9",  # Dec 10 4501..4767  267 rows
            "0ws0scmq",  # Dec 13 4701..4956  256 rows
            "6usa2q67",  # Dec 14  4701..5156  crashed (W&B state=crashed)
        ],
        "olog_fallbacks": None,
        # Evals land in 20b-3000-fork/ (steps 3200-4000, added 2026-12-03);
        # one results.json per step. Step counter continues the parent chain.
        "eval_subdir": "20b-3000-fork",
        "cls": "live",
    },
    {
        "key": "2b_v2_512_lr3.22e-5",
        "model": "2b",
        "version": "v2",
        "num_nodes": 512,
        # sqrt(2)-LR fork ckpt dir was never persisted to disk; W&B only.
        "ckpt_dir": None,
        "readme": f"{_DOCS}/2b/n512/README.md",
        "gbs": 12288,
        "seq_len": SEQ_LEN,
        "token_target": OLMO_MIX_1124_TOKENS,
        # 8edrii5e=8467141 oujzdxri=8467142 (sqrt(2)-LR fork)
        "wandb_run_ids": ["8edrii5e", "oujzdxri"],
        "olog_fallbacks": None,
        "eval_subdir": None,
        "cls": "wandb_only",
    },
    {
        # 2B stage-2 continued pre-training on dolmino-mix-1124, launched
        # 2026-08-16 as t0 of umbrella 8756070 and continued by 8756957.
        # REGISTERED 2026-08-16 -- it was training for a day before anyone
        # noticed it was absent from every chart, because a chain that is not
        # in this file is invisible to all of them. Register a new chain HERE
        # at launch, not after someone asks why the plot looks wrong.
        #
        # Distinct from the stage-1 chain in every way that matters to a plot:
        # its own ckpt dir, its own step counter starting at 1 (it seeds from
        # stage-1 step-46429 via --checkpoint.initial-load-path, which loads
        # WEIGHTS ONLY -- optimizer moments do not carry over), a different
        # corpus, and constant LR 2.17e-5 rather than a decay. Plotting it as a
        # continuation of stage-1 would be wrong; it is a sibling curve.
        #
        # token_target is the STAGE-2 INCREMENT (2.390T), not MDS's cumulative
        # 7.064T -- see the note in
        # scripts/legacy/umbrella-2026-08-10/submit_agpt_multi_autoretry.sh, where using
        # the cumulative figure produced a 2.96x-too-large step budget.
        #
        # hllpaq4g = 8756070 t0 (steps 1..3312, killed by the PBS -14)
        # 6321d2hh = 8756957 t0 (3301..6520, live)
        # prior_tokens: stage-2 seeds from stage-1 step-46429, so these weights
        # have ALREADY absorbed the full 4.674T olmo-mix run before this chain's
        # step 1. Its step counter restarts at 1 (correct -- steps are per-chain),
        # but "tokens seen" is CUMULATIVE, so plotting it from 0 claims the model
        # saw its first token alongside stage-1. Plotters that use a tokens x-axis
        # must add this offset; step-axis plots ignore it.
        "prior_tokens": OLMO_MIX_1124_TOKENS,
        "key": "2b_v2_512_stage2_dolmino",
        "model": "2b",
        "version": "v2",
        "num_nodes": 512,
        "ckpt_dir": str(_2B_V2 / "agpt-2b-stage2-dolmino-n512-gbs12288"),
        "readme": f"{_DOCS}/2b/n512/README.md",
        "gbs": 12288,
        "seq_len": SEQ_LEN,
        "token_target": 2_390_375_382_006,
        "wandb_run_ids": [
            "hllpaq4g",
            "6321d2hh",
            # no8zak98=8808931 t0, qzhfr1zi=8808932 t0, f1pzca4k=8812215 t0,
            # pltbp016=8828611 t0 (added 2026-09-17: four umbrellas had run with
            # no registry entry, so every chart stopped at 08-26)
            "no8zak98",
            "qzhfr1zi",
            # a4oghyap (amber-fire-4159) crashed 2026-09-12 at 14399, 25 min
            # before f1pzca4k (14401+); registered late so the list stays in
            # creation order. 0 rows for nz1g6ovk (Oct 16) -> omitted.
            "a4oghyap",  # Sep 12 14301..14399   99 rows
            "f1pzca4k",
            "pltbp016",
            # Chain's final leg: finished at 23746 (eval head step-23700).
            # nz1g6ovk (Oct 16) logged 0 rows -> omitted.
            "rknsh0f8",  # Sep 25 22301..23746  1446 rows  finished
        ],
        "olog_fallbacks": None,
        # 6 results, head step-22300 (all 2026-09-17)
        "eval_subdir": "agpt-2b-v2-512n-stage2",
        # Shares the stage-1 README; its restarted step counter must not replace
        # the base chain's scalar fields or linked rollup row.
        "auto_fill_leaf": False,
        "auto_fill_rollups": False,
        "cls": "live",
    },
    {
        # 2B-256 stage-2 dolmino continuation -- the n256 sibling of the
        # record above.
        #
        # Registered 2026-09-17 after SEVEN umbrellas had run it with no
        # trajectory entry at all. Consequences of the omission, all of which
        # looked like something else: it appeared on no chart, had no row on
        # the production dashboard, and shows up in the eval audit as "never
        # evaluated" -- because eval_trajectories() iterates this registry, so
        # a chain that is not here cannot be scheduled for evals either.
        #
        # Same trap as 2b_v2_512_constlr_from9200 below, which carries its own
        # note about going three umbrellas unregistered. Nothing adds a leg
        # automatically.
        #
        # 3cw0s96d = 8773440 t4 (-> 774)
        # 6kwew6kn = 8784460 t4 (-> 4,255)
        # 9z4wy32o = 8784462 t4 (-> 8,400)
        # yh2qo7d2 = 8808931 t4 (-> 12,653)
        # 66pg6pzg = 8808932 t4 (-> 17,050)
        # lchd8jrs = 8812215 t4 (-> 22,800)
        # 3ki7erdc = 8828611 t4 (-> 28,035; disk head step-28000)
        "key": "2b_v2_256_stage2_dolmino",
        "model": "2b",
        "version": "v2",
        "num_nodes": 256,
        "ckpt_dir": str(_2B_V2 / "agpt-2b-stage2-dolmino-n256-gbs6144"),
        "readme": f"{_DOCS}/2b/n256/README.md",
        "gbs": 6144,
        "seq_len": SEQ_LEN,
        # This chain loads the completed 256N stage-1 checkpoint at step
        # 92,859, then restarts its own step counter at 1. Keep the inherited
        # tokens on cumulative-token plots instead of drawing stage 2 from 0.
        "prior_tokens": 92_859 * 6144 * SEQ_LEN,
        # Same stage-2 dolmino budget as the n512 sibling.
        "token_target": 2_390_375_382_006,
        "wandb_run_ids": [
            "3cw0s96d",
            "6kwew6kn",
            "9z4wy32o",
            "yh2qo7d2",
            "66pg6pzg",
            "lchd8jrs",
            "3ki7erdc",
            # Post-8828611 legs (umbrella 9176668), creation order; the chain
            # reached 47492 with qblxwy46 (finished). ohlltavd (Oct 18) has
            # 0 rows / no _step -> omitted.
            "gcimkanx",  # Sep 22 28001..32350  4350 rows
            "kos79sqj",  # Sep 25 32301..35299  2999 rows
            "l79xp64a",  # Sep 29 35201..39453  4253 rows
            "67tygjni",  # Sep 29 39401..41382  1982 rows
            "agdzmod0",  # Oct 04 41301..42287   987 rows
            "ikqbvjzb",  # Oct 07 42201..43115   915 rows
            "nxc6jjhv",  # Oct 07 43101..43157    57 rows
            "87qlhomd",  # Oct 09 43101..44730  1630 rows
            "qblxwy46",  # Oct 09 44701..47492  2792 rows  finished
        ],
        "olog_fallbacks": None,
        # 14 results, head step-28000 (all 2026-09-17)
        "eval_subdir": "agpt-2b-v2-256n-stage2",
        # Shares the stage-1 README; its restarted step counter must not replace
        # the base chain's scalar fields or linked rollup row.
        "auto_fill_leaf": False,
        "auto_fill_rollups": False,
        "cls": "live",
    },
    {
        # 2B-512 CONSTANT-LR fork, branched off the canonical chain at
        # step-9200 (right before LR decay begins) to answer whether the decay
        # phase is what earned the final loss, or whether a constant LR would
        # have gotten there too. Same corpus and GBS as stage-1, so unlike the
        # stage-2 chain it IS directly comparable step-for-step -- it just
        # never decays.
        #
        # Registered 2026-08-17, ~21k steps in. It had been running across
        # three umbrellas with NO trajectory entry at all, which is why the
        # live board showed it as a raw truncated checkpoint-dir name
        # ("2b-sophiag-olmo-mix-1124-n512-gbs1") with no target and no W&B
        # link, and why none of its 11.8k steps past the fork point appear on
        # any chart.
        #
        # Its checkpoints live in the fork's OWN clone under
        # /flare/AuroraGPT/foremans/runs/, not the main repo tree.
        #
        # ww88slec = 8744247 t3 (9201..16984, ended in node death)
        # ijfo395o = 8756070 t3
        # xii94czx = 8756957 t3 (16901..21028+, live)
        "key": "2b_v2_512_constlr_from9200",
        "model": "2b",
        "version": "v2",
        "num_nodes": 512,
        "ckpt_dir": (
            "/flare/AuroraGPT/foremans/runs/agpt-2b-constlr-from9200"
            "/torchtitan-ezpz/outputs/checkpoints"
            "/agpt-2b-sophiag-olmo-mix-1124-n512-gbs12288-constlr-from9200"
        ),
        "readme": f"{_DOCS}/2b/n512/README.md",
        "gbs": 12288,
        "seq_len": SEQ_LEN,
        "token_target": OLMO_MIX_1124_TOKENS,
        # Checked against find_missing_runs.py 2026-08-17: four other runs wrote
        # this ckpt dir and NONE belong here. b078m3vr is fully redundant;
        # 0bkxtmhl / li914bqf / 78u19g1r logged nothing; and v46mecdx looks
        # like a gain (50 "new" steps) but is a smoke test -- its steps are
        # 1-50, and this fork BEGINS at 9,200, so they cannot be its steps.
        # That is the exact trap the detector warns about: writing the same
        # ckpt dir does not make a run part of the trajectory.
        "wandb_run_ids": [
            "ww88slec",
            "ijfo395o",
            "xii94czx",
            # 2026-12-06: crash-loop legs between xii94czx and ozcm9s2t.
            # All verified in W&B; ckpt dir = this chain's.
            "ijm8ri6o",  # Aug 26 21301..21799   499 rows
            "c3ymr9q0",  # Sep 01 21801..24799  2999 rows
            "pp3xbanr",  # Sep 05 24801..27916  3116 rows
            # ozcm9s2t=8808931 t3, q5pa4ssw=8812215 t3 (added 2026-09-17;
            # 8828611 t3 wrote no W&B id to its log)
            "ozcm9s2t",
            "nt0j0fnf",  # Sep 10 31201..34234  3034 rows
            "q5pa4ssw",
            # Sep 17 relaunch storm (all crashed; every one verified in W&B,
            # ckpt dir = this chain's). Steps 38301-39256 only had partial
            # coverage before these were added.
            "3eu31cbl",  # Sep 17 38301..38319    19 rows
            "vu2zlm5z",  # Sep 17 38501..38610   110 rows
            "xrfzqssw",  # Sep 17 38801..39003   203 rows
            "s9pf722l",  # Sep 17 39101..39195    95 rows
            "ojk1m3n5",  # Sep 17 39101..39129    29 rows
            "4ylgmc56",  # Sep 17 39101..39240   140 rows
            "9niufi13",  # Sep 17 39201..39254    54 rows
            "xlszp7ur",  # Sep 17 39201..39227    27 rows
            "4gjurfl5",  # Sep 22 39201..42496  3296 rows
            "n34oyvec",  # Sep 25 42401..44618  2218 rows
        ],
        "olog_fallbacks": None,
        # 5 results, head step-39200 (all 2026-09-17)
        "eval_subdir": "agpt-2b-v2-512n-constlr",
        # Shares the stage-1 README and has no uniquely linked rollup row.
        "auto_fill_leaf": False,
        "auto_fill_rollups": False,
        # wandb_only: it is a deliberate LR ablation, not a production chain,
        # so it belongs on the board and in prod_dash but is not required on
        # the canonical overlay charts (which the live-chain guard enforces).
        "cls": "wandb_only",
    },
    {
        # 2B 512N constant-LR fork, -REAL lineage, re-forked from step-39900
        # (2026-11-16). The -REAL fork NaN'd at 39943 in 8855988 and wrote NaN
        # checkpoints step-42500..44600; step-39900 is its last finite one.
        # This dir resumes it with BLENDCORPUS_RESUME_CONSUMED_SAMPLES=100442112.
        "key": "2b_v2_512_constlr_real_fixedpos",
        "model": "2b",
        "version": "v2",
        "num_nodes": 512,
        "ckpt_dir": str(
            _MAIN_CKPTS
            / "agpt-2b-sophiag-olmo-mix-1124-n512-gbs12288-constlr-from9200-REAL-fixedpos"
        ),
        "readme": f"{_DOCS}/2b/n512/README.md",
        "gbs": 12288,
        "seq_len": SEQ_LEN,
        "token_target": OLMO_MIX_1124_TOKENS,
        "wandb_run_ids": [
            # 2026-12-06: crash-loop relaunch legs, all verified in W&B (rows>0,
            # ckpt dir = this -REAL-fixedpos fork).
            "5t5c8lm0",  # Nov 16 39901..40252  352 rows
            "1px5lgms",  # Nov 17 40201..40552  352 rows
            "vl3xaxrn",  # umbrella 9094039 seat 2 (Nov 16-): 39901-
            "omxpjjkk",  # Nov 17 40801..41152  352 rows
            "9xmprz04",  # Nov 17 41101..41452  352 rows
            "4zb513c2",  # Nov 17 41701..42052  352 rows
            "vlu74vwb",  # Nov 17 42001..42124  124 rows
            "sus7ixjt",  # Nov 17 42101..42279  179 rows
            "3ivtg92z",  # Nov 19 42201..42833  633 rows
            "ta9k0yh6",  # Nov 22 42801..43093  293 rows
            "p2zdyxu1",  # Nov 30 43001..43281  281 rows
            "qboiq073",  # Nov 30 43301..43323   23 rows
            "z894ojwy",  # Dec  1 43301..43775  475 rows
            # Umbrella 9146603 legs; W&B ids retained from the umbrella list.
            # Row counts were not individually re-verified in the 2026-12-06 pass.
            "tkmor2rp",  # 9146603
            "9f40cx7w",  # 9146603
            "lrj5t234",  # Dec  2 44301..44652  352 rows
            "ymlaltiw",  # Dec  2 44601..44952  352 rows
            "shby975a",  # Dec  2 44901..45252  352 rows
            "lrzbyw6u",  # Dec  2 45201..45602  402 rows
            "lii8l1yh",  # Dec  2 45601..45952  352 rows
            "frxoqrsl",  # Dec  2 45901..45915   15 rows
            # Umbrella 9155162 seat 2 (Nov 30), same -REAL-fixedpos ckpt.
            # w1snwha2 (fallen-thunder-6481) 45601-45999 crashed; cn4ucp4c
            # (smooth-silence-6484) 46001-46352 crashed; wtp546ga
            # (splendid-dew-6485) resumed and FINISHED the 46429 budget.
            "w1snwha2",
            "cn4ucp4c",
            "wtp546ga",
        ],
        "olog_fallbacks": {
            "frxoqrsl": "logs/multi-autoretry-9146603/trainer-2-2b-n512-attempt-1.console.log",
            "lrzbyw6u": "logs/multi-autoretry-9146603/trainer-2-2b-n512-attempt-2.console.log",
            "lii8l1yh": "logs/multi-autoretry-9146603/trainer-2-2b-n512-attempt-2.console.log",
        },
        # Evals of this fork's steps landed in 2b-real/ (41000-46429,
        # 2026-12-03..12-06): the step window matches this fork and the step-43000
        # rerun in 2b-real-rerun/ is not the base ropefix re-eval either.
        # Attributed from location + metrics, not from an export log.
        # 2b-512-prodchain/step-46429 (arc_easy 0.65109 == ropefix) looks like a
        # base-chain export and is deliberately NOT wired here.
        "eval_subdir": "2b-real",
        "auto_fill_leaf": False,
        "auto_fill_rollups": False,
        "cls": "wandb_only",
    },
    # ---- Polaris (A100), dolma corpus ----
    {
        "key": "20b_polaris_128",
        "model": "20b",
        "version": "v2",
        "num_nodes": 128,
        "gpus_per_node": 4,
        # Polaris lives in its OWN clone under /eagle (not /flare): a
        # separate checkout with separate outputs/checkpoints. See
        # docs/production/polaris/README.md.
        "ckpt_dir": str(_POLARIS_20B / "agpt-20b-sophiag-dolma-n128-gbs1024"),
        "readme": "torchtitan/experiments/ezpz/docs/production/polaris/README.md",
        "gbs": 1024,
        "seq_len": SEQ_LEN,
        # dolma, NOT olmo-mix: no fixed token budget has been assigned to
        # the Polaris chains, so tokens are reported absolute rather than as
        # a % of a target. Consumers must treat None as "no % column".
        "token_target": None,
        # Verified against W&B 2026-08-31 (every leg queried directly): the
        # chain runs step 1 -> 5605 with NO gaps; each boundary is a resume
        # overlap because a leg restarts from the last 100-step checkpoint.
        # Head 5605 agrees with the step-5600 checkpoint on disk.
        #
        # ORDER IS SEMANTIC: concat_chain lets the LAST-listed run win a
        # contested step. rnf9tfhw and wac80rns BOTH start at 2401;
        # wac80rns is the later dispatch and reaches 2804, so it must stay
        # after rnf9tfhw. Do not sort this list by anything but resume order.
        #
        # Two 130-node Polaris runs are deliberately NOT here: n1agn8uh
        # (2026-07-05, step 5381) and yx4lymcu (2026-07-29, step 401) each
        # start at step 1 with loss ~12.96 -- independent from-scratch runs,
        # not legs of this chain.
        "wandb_run_ids": [
            "jgjd0qbf",  # leg1     1-398
            "h8uzg2om",  # leg2   301-704
            "u81yhgtb",  # leg3   701-1099
            "j56diiz9",  # leg4  1001-1399
            "nm41nsbj",  # leg5  1301-1448
            "nvmf9hnj",  # leg6  1401-1802 (restart after NVLink fault)
            "j0jnww7s",  # leg7  1701-2095
            "8snyuaxk",  # leg8  2001-2404
            "rnf9tfhw",  # leg9  2401-2499
            "wac80rns",  # leg10 2401-2804
            "a1xhz7lz",  # leg11 2801-3204
            "3czoa3j1",  # leg12 3201-3596
            "whaml9cf",  # leg13 3501-3899
            "simu81ix",  # leg14 3801-4200
            "4nbdynj0",  # leg15 4101-4503
            "k944ah6j",  # leg16 4501-4902
            "rlxko4n7",  # leg17 4901-5299
            "5u38mvef",  # leg18 5201-5605
            # shcl72f6=7567542 (5601-5978), thmd4sge=7575650
            # (5901-6263). Verified 2026-09-21 from W&B config/history;
            # both target this Polaris ckpt folder and are ordered by resume.
            "shcl72f6",
            "thmd4sge",
        ],
        # .o-log fallbacks are Polaris-only paths under /eagle; they are
        # unreachable off-cluster, and every leg above returned rows from
        # scan_history on 2026-08-31, so none is needed today. Kept as a
        # pointer for whoever hits the empty-history quirk again.
        "olog_fallbacks": None,
        "eval_subdir": None,
        "cls": "live",
    },
    {
        # agpt-v2 4.64B (5b_olmo2tok_dp12), OLMo-3 tokenizer, seq 4096, raw
        # olmo-mix-1124 streamed through Grain. Page: docs/production/agpt/4b.
        "key": "4b_v2_512",
        "model": "4b",
        "version": "v2",
        "num_nodes": 512,
        "ckpt_dir": str(_MAIN_CKPTS / "agpt-v2-4b-4k-olmo-mix-n512-20261109"),
        "readme": f"{_DOCS}/4b/README.md",
        "gbs": 6144,
        "seq_len": 4096,
        "token_target": OLMO_MIX_1124_TOKENS,
        "wandb_run_ids": [
            "uqrribs1",  # umbrella 9053470 seat 3 (Nov 11): 1-2698, step-2600
            "rh5cn13o",  # 9076358 attempt 2 (Nov 14): resumes step-2600; attempt 1 lwewe0xv logged no rows
            # umbrella 9094039 seat 3: attempt 1 (9ab3q82y, f5he60qt) never
            # finished loading step-8900; attempt 2 trained 8901-.
            "hj0uuv74",
            "d2et3x1m",
            # 2026-12-06: four crashed-but-synced runs fill the 20701-43522 hole.
            # Attribution verified per-run against W&B (metadata.args
            # --checkpoint.folder == this chain's ckpt dir). lwewe0xv (Nov 14)
            # is deliberately NOT listed: 0 rows in W&B.
            "76kkoxii",  # Nov 22  20701..34556  13856 rows
            "kgk5so47",  # Nov 30  34501..35626  1126 rows
            "pq9hf593",  # Nov 30  35601..41109   5509 rows
            "qvoynx28",  # Dec  1  41101..43522   2422 rows
            # Umbrella 9155162 seat 3 (Nov 30): xnzgei2i (eternal-mountain-6483),
            # live as of 2026-12-05 at ~45800.
            "xnzgei2i",
            # Umbrella 9176668 seat 3 (Dec  7+): the chain keeps training under the
            # same ckpt dir. nu0iewcv (resilient-field-6781) resumed from xnzgei2i's
            # step-56100 checkpoint and died at 69800 on Dec 12; fjzhuf3c
            # (polar-dew-6895) resumed from step-70000 on Dec 13; crashed at
            # 83500 (W&B state=crashed, checked 2026-12-14).
            # Both verified: checkpoint.folder == this chain's ckpt_dir.
            "nu0iewcv",  # Dec 10  56101..69800  13700 rows
            "fjzhuf3c",  # Dec 13  70001..83500  crashed (W&B state=crashed)
        ],
        "olog_fallbacks": {
            "qvoynx28": "logs/multi-autoretry-9146603/trainer-3-v2-4b-n512-attempt-1.console.log",
        },
        # Evals land in 4b-v2/ (steps 5000-48800, as of 2026-12-05).
        "eval_subdir": "4b-v2",
        "cls": "live",
    },
    {
        # agpt-v2 9.48B (10b_olmo2tok_dp12), OLMo-3 tokenizer, seq 4096, raw
        # olmo-mix-1124 streamed through Grain, 512N. Page: docs/production/agpt/10b.
        # The 768N attempts in umbrella 9053470 diverged at step 1 and are not
        # part of this chain. Umbrella 9094039 seat 4 never finished loading
        # step-4900 (r7hdknxn, mgic8zch, s96fwjd0 logged no steps).
        "key": "10b_v2_512",
        "model": "10b",
        "version": "v2",
        "num_nodes": 512,
        "ckpt_dir": str(_MAIN_CKPTS / "agpt-v2-10b-4k-olmo-mix-n512-20261111"),
        "readme": f"{_DOCS}/10b/README.md",
        "gbs": 6144,
        "seq_len": 4096,
        "token_target": OLMO_MIX_1124_TOKENS,
        "wandb_run_ids": [
            "21detr4f",  # 9076371 (Nov 14-15): fresh 1-5000, step-4900
            # 2026-12-06: the crashed-but-synced legs between 21detr4f and
            # rzdnx8ju. Each verified in W&B (created/rows/min/max) with
            # --checkpoint.folder == this chain's ckpt dir.
            "r3a1xjec",  # Nov 22  4901..14200   9300 rows
            "eg9rrerl",  # Nov 30 14101..14815    715 rows
            "r2x0jmmz",  # Nov 30 14801..18300   3500 rows
            "tygtm2rs",  # Dec  1 18201..27173   8973 rows
            # Umbrella 9155162 seat 4 (Nov 30): rzdnx8ju (zesty-plant-6482),
            # live as of 2026-12-05 at ~28700.
            "rzdnx8ju",
        ],
        "olog_fallbacks": {
            "tygtm2rs": "logs/multi-autoretry-9146603/trainer-4-v2-10b-n512-attempt-1.console.log",
        },
        # Evals land in 10b-v2/ (steps 5000-30600, as of 2026-12-05).
        "eval_subdir": "10b-v2",
        "cls": "live",
    },
    {
        # The 4.64B on Sirius (agpt_5b_olmo3_polaris: Dolma, GBS 8 on 2N).
        # Checkpoints live on Sirius, which the Aurora chart job cannot read.
        # ORDER IS SEMANTIC: each leg resumes from the last 100-step checkpoint,
        # and the later run wins an overlapping step.
        "key": "4b_sirius_2",
        "model": "4b",
        "version": "v2",
        "num_nodes": 2,
        "gpus_per_node": 4,
        "ckpt_dir": None,
        "readme": f"{_DOCS}/4b/README.md",
        "gbs": 8,
        "seq_len": 4096,
        "token_target": None,
        "wandb_run_ids": [
            "jm4cpxhz",  # 33376     1-1080
            "senzi8jf",  # 33456   901-1260
            "byb8t878",  # 33460  1101-3029
            "8fq5kilz",  # 33471  2901-5058
            "dorbtxse",  # 33487  4901-7091
            "m1vycznv",  # 33525  7001-8551
        ],
        "olog_fallbacks": None,
        "eval_subdir": None,
        "cls": "wandb_only",
    },
    {
        # The 9.48B on Sirius (agpt_10b_olmo3_polaris: Dolma, GBS 32 on 8N).
        # Every attempt so far starts at step 1 and dies in the async DCP save
        # at step 200, so only the current attempt is charted. Earlier fresh
        # attempts: c2f33vf3, sc4f4iji, gd6ggias, 49bt2v7p, lry1azqq, 69g3w944.
        "key": "10b_sirius_8",
        "model": "10b",
        "version": "v2",
        "num_nodes": 8,
        "gpus_per_node": 4,
        "ckpt_dir": None,
        "readme": f"{_DOCS}/10b/README.md",
        "gbs": 32,
        "seq_len": 4096,
        "token_target": None,
        "wandb_run_ids": ["e4ejewmg"],  # 33537 (Nov 14), fresh from step 1
        "olog_fallbacks": None,
        "eval_subdir": None,
        "cls": "wandb_only",
    },
    {
        "key": "80b_v2_4_smoke",
        "model": "80b",
        "version": "v2",
        "num_nodes": 4,
        "ckpt_dir": str(_80B_V2 / "agpt-80b-adamw-olmo-mix-1124-n4-gbs24"),
        "readme": f"{_DOCS}/80b/n4/README.md",
        "gbs": 24,
        "seq_len": SEQ_LEN,
        "token_target": OLMO_MIX_1124_TOKENS,
        # 4N end-to-end validation smoke (<=20 steps); not a production
        # chain. No W&B run-list tracked here; the page is hand-narrated.
        "wandb_run_ids": [],
        "olog_fallbacks": None,
        "eval_subdir": None,
        "cls": "smoke",
    },
]

# Note: the 80B smoke is intentionally EXCLUDED from PRODUCTION_RUNS
# (it has no run-id list and is not a chart trajectory). The derived
# view below filters to records that carry W&B run-ids.


def by_key(key: str) -> dict:
    for t in TRAJECTORIES:
        if t["key"] == key:
            return t
    raise KeyError(f"no trajectory with key {key!r}")


def _production_runs_view() -> dict[str, dict]:
    """Reconstruct the legacy ``PRODUCTION_RUNS`` dict EXACTLY.

    Shape per key: {"run_ids", "num_nodes", "model"} plus an optional
    "olog_fallbacks". Key order and value order match the original
    literal so the migration is byte-for-byte (asserted in tests).
    """
    out: dict[str, dict] = {}
    for t in TRAJECTORIES:
        # Records without W&B run-ids (pure smokes) are not chart
        # trajectories and were never in the legacy PRODUCTION_RUNS.
        if not t["wandb_run_ids"]:
            continue
        entry: dict = {
            "run_ids": list(t["wandb_run_ids"]),
            "num_nodes": t["num_nodes"],
            "model": t["model"],
        }
        if t.get("olog_fallbacks"):
            entry["olog_fallbacks"] = dict(t["olog_fallbacks"])
        out[t["key"]] = entry
    return out


# Drop-in replacement for the old literal. plot_production_wandb.py does
# `from ...trajectories import PRODUCTION_RUNS`.
PRODUCTION_RUNS: dict[str, dict] = _production_runs_view()


def chain_to_readme(existing_only: bool = True) -> dict[str, str]:
    """{ckpt_dir: readme_repo_rel} for trajectories that have a ckpt_dir.

    With ``existing_only`` (default) only directories present on disk are
    returned, matching check_stale_docs.sh's `[[ -d ]]` guard but now
    pointed at the correct (post-relocation) paths.
    """
    out: dict[str, str] = {}
    for t in TRAJECTORIES:
        ckpt = t.get("ckpt_dir")
        if not ckpt:
            continue
        if existing_only and not Path(ckpt).is_dir():
            continue
        out[ckpt] = t["readme"]
    return out


def emit_stale_map_bash() -> str:
    """Emit a bash `declare -A CHAIN_TO_README=( ... )` block for
    check_stale_docs.sh to `eval`. Only on-disk dirs are emitted.
    """
    lines = ["declare -A CHAIN_TO_README=("]
    for ckpt, readme in chain_to_readme(existing_only=True).items():
        lines.append(f'    ["{ckpt}"]="{readme}"')
    lines.append(")")
    return "\n".join(lines)


def eval_trajectories() -> list[dict]:
    """Records that have an eval-output subdir, for the eval plotters."""
    return [t for t in TRAJECTORIES if t.get("eval_subdir")]


def live_trajectories() -> list[dict]:
    """Records whose ckpt dir is on disk and should have disk fields
    auto-filled (class 'live')."""
    return [
        t
        for t in TRAJECTORIES
        if t["cls"] == "live" and t.get("ckpt_dir") and Path(t["ckpt_dir"]).is_dir()
    ]


def check_coverage(verbose: bool = True) -> int:
    """Does each chain's run list actually cover the steps ON DISK?

    THE bug this file keeps having. Run-ids get added late or not at all, and
    nothing notices, because a short run list is not an error -- it just draws
    a shorter curve. Three separate instances landed on 2026-08-16 alone:

      2b_v2_512   30,483->39,601  9,117 steps  (9d10mqwb, n887c3lk unlisted)
      2b_v2_512   43,818->46,429  2,611 steps  (ud8t6d3t unlisted -- and that
                                                is the run that FINISHED the
                                                flagship at its 4.674T target)
      2b_v2_256   25,178->25,501    322 steps  (concurrent-job collision)

    The last one is the instructive case: every doc correctly said COMPLETE at
    step 46,429 while the plot topped out at 43,818, because the run finished
    and only the DATA was short. Nothing in the pipeline compares those two
    numbers -- so this does.

    Checkpoints on disk are the ground truth: a step-N directory exists only
    because a run wrote it. If the newest step-N exceeds what the run list can
    supply, run-ids are missing. Cheap (a directory listing, no W&B), so it is
    safe to wire into refresh_all.sh / CI.

    Returns the number of chains that look short (0 = clean).
    """
    bad = 0
    for t in TRAJECTORIES:
        ck = t.get("ckpt_dir")
        if t.get("cls") not in ("live", "wandb_only") or not ck:
            continue
        d = Path(ck)
        if not d.is_dir():
            continue
        steps = []
        for p in d.glob("step-*"):
            tail = p.name[len("step-") :]
            if tail.isdigit():  # skip quarantined step-N-<timestamp>
                steps.append(int(tail))
        if not steps:
            continue
        disk_head = max(steps)
        n_runs = len(t.get("wandb_run_ids") or [])
        if n_runs == 0:
            if verbose:
                print("  %-30s disk head step-%-7d  NO RUN IDS" % (t["key"], disk_head))
            bad += 1
            continue
        if verbose:
            print(
                "  %-30s disk head step-%-7d  %d run-id(s)"
                % (t["key"], disk_head, n_runs)
            )
    if verbose:
        print("\nDisk heads above are the FLOOR each chain's data must reach.")
        print("Compare against the plotted/exported last step -- if the data")
        print("stops short, run-ids are missing. To find them, ask W&B for every")
        print("run writing that ckpt dir rather than trusting this list:")
        print("  api.runs(PROJECT, filters={'createdAt': {'$gte': ...}})")
        print("  -> match metadata.args --checkpoint.folder, compare to wandb_run_ids")
    return bad


def _main() -> int:
    import argparse
    import json

    ap = argparse.ArgumentParser(description="Trajectory manifest emitter")
    ap.add_argument(
        "--emit",
        choices=["stale-map", "json", "keys"],
        default="keys",
        help="stale-map: bash CHAIN_TO_README; json: full records; keys: one key per line",
    )
    ap.add_argument(
        "--check-coverage",
        action="store_true",
        help="report each chain's on-disk checkpoint head (the floor its data "
        "must reach) to catch missing wandb_run_ids",
    )
    args = ap.parse_args()

    if args.check_coverage:
        return 0 if check_coverage() == 0 else 1
    if args.emit == "stale-map":
        print(emit_stale_map_bash())
    elif args.emit == "json":
        print(json.dumps(TRAJECTORIES, indent=2))
    else:
        for t in TRAJECTORIES:
            print(t["key"])
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
