# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import json
import os
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Any, Literal

import ezpz
import ezpz.distributed

from torchtitan.components.data import (
    ConcatThenSplitPackingConfig,
    GrainDataLoader,
    SingleDatasetConfig,
)
from torchtitan.components.data.sources import (
    HuggingFaceRandomAccessSource,
    HuggingFaceStreamingSource,
)
from torchtitan.components.data.text_datasets import TextProcessor
from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss

from torchtitan.components.optim import LRSchedulersContainer, Optim
from torchtitan.config import CommConfig
from torchtitan.distributed.activation_remat import (
    DefaultActivationRematConfig,
    FullActivationRematConfig,
)
from torchtitan.experiments.ezpz.blendcorpus.blendcorpus_builder import (
    BlendCorpusDataLoader,
)
from torchtitan.experiments.ezpz.blendcorpus.build_tokenizer import EZPZTokenizer
from torchtitan.experiments.ezpz.compile import CompileConfig
from torchtitan.experiments.ezpz.config import EzpzMetricsConfig, EzpzTrainingConfig
from torchtitan.experiments.ezpz.grain_checkpoint import GrainStreamingCheckpointManager
from torchtitan.experiments.ezpz.hf_manifest import (
    HuggingFaceManifestStreamingSource,
    MANIFEST_DIR,
)
from torchtitan.experiments.ezpz.optimizer.containers import (
    default_adamw,
    default_mano,
    default_muon,
    default_sophiag,
)
from torchtitan.experiments.ezpz.replica_aware_load import ReplicaAwareCheckpointManager
from torchtitan.experiments.ezpz.trainer import (
    FaultTolerantTrainer,
    set_max_context_length,
)
from torchtitan.experiments.ezpz.validator import EzpzValidator
from torchtitan.experiments.ezpz.wandb_logger import EzpzWandBLogger
from torchtitan.experiments.torchft.config.job_config import FaultTolerance

from . import model_registry
from .sft_data import (
    distill_cot_mix_streaming_dataset,
    gsm8k_plus_distill_cot_streaming_dataset,
    gsm8k_r1cot_streaming_dataset,
    sft_mcq_template_probe_streaming_dataset,
    tulu_math_uc_streaming_dataset,
)

TT_CONFIG_JSON_ENV = "TT_CONFIG_JSON"


def agpt_debugmodel() -> FaultTolerantTrainer.Config:
    return ezpz_agpt_debugmodel()


def agpt_2b() -> FaultTolerantTrainer.Config:
    return ezpz_agpt_2b()


def agpt_2b_50k() -> FaultTolerantTrainer.Config:
    """Dense 2B/50K base used by the retained Aurora JSON launcher."""
    cfg = agpt(
        "2b_50k",
        activation_checkpoint_mode="selective",
        seq_len=2048,
        compile=False,
        hf_assets_path="./assets/hf/llama-2-32k-sp",
    )
    cfg.optim.optimizer.optimizers[0].lr = 2.2e-4
    cfg.checkpointer.keep_latest_k = 0
    return cfg


def agpt_2b_hf() -> FaultTolerantTrainer.Config:
    cfg = ezpz_agpt_2b()
    cfg.dataloader.dataset_path = None
    return cfg


def _set_rope_backend(
    cfg: FaultTolerantTrainer.Config,
    backend: Literal["complex", "cos_sin"],
) -> FaultTolerantTrainer.Config:
    """Switch every RoPE callsite in the model spec to ``backend``.

    PR #3458 (RoPE refactor) split ``RoPE.Config`` into
    ``ComplexRoPE.Config`` / ``CosSinRoPE.Config`` and dropped the
    ``backend`` string field — backend is now encoded in the type.
    The top-level ``Model.Config.rope`` field is also gone; each
    layer's ``Attention.Config`` owns its own rope. So flipping the
    backend means rebuilding each layer's ``attention.rope`` as a
    fresh instance of the target subclass, copying over all other
    fields (dim / max_context_length / theta / scaling / yarn params).
    """
    from dataclasses import fields

    from torchtitan.models.common import ComplexRoPE, CosSinRoPE

    target_cls = ComplexRoPE.Config if backend == "complex" else CosSinRoPE.Config
    model = cfg.model
    for layer in model.layers:
        old_rope = layer.attention.rope
        if old_rope is None:
            continue
        kwargs = {f.name: getattr(old_rope, f.name) for f in fields(old_rope)}
        layer.attention.rope = target_cls(**kwargs)
    return cfg


def _set_fp32_residual(
    cfg: FaultTolerantTrainer.Config,
) -> FaultTolerantTrainer.Config:
    """Swap every transformer block to the fp32-residual variant.

    Root cause of the 80B production NaN (task #21): the bf16 residual stream
    overflows across the 84-layer depth. AgptFp32ResidualBlock does the two
    residual adds in fp32 while keeping the attention/FFN GEMMs in bf16 (see
    fp32_residual.py). Rebuilds each layer's block Config as the subclass,
    preserving every other field -- mirrors _set_rope_backend.
    """
    import copy
    from dataclasses import fields

    from torchtitan.experiments.ezpz.agpt.fp32_residual import AgptFp32ResidualBlock

    # Deep-copy first: ezpz_agpt_*() can hand back a config whose model spec is
    # shared with the agpt_configs template, so mutating .layers in place would
    # poison the plain flavor for the rest of the process. (Verified: without
    # this, a later agpt_80b() returned fp32res blocks.)
    cfg = copy.deepcopy(cfg)
    model = cfg.model
    model.layers = [
        AgptFp32ResidualBlock.Config(
            **{f.name: getattr(layer, f.name) for f in fields(layer)}
        )
        for layer in model.layers
    ]
    return cfg


def _set_fp32_residual_depth(
    cfg: FaultTolerantTrainer.Config,
) -> FaultTolerantTrainer.Config:
    """Full-depth fp32 residual stream (tasks #24/#26/#27).

    The per-block _set_fp32_residual casts back to bf16 at each block boundary,
    so the 84-deep cross-layer accumulation is still bf16 -- and it still NaN'd
    at dp=192 (job 8671243). This variant carries the residual in fp32 across
    ALL layers: swaps both the block (AgptFp32ResidualDepthBlock, emits fp32)
    and the model (AgptFp32ResidualModel, forward keeps fp32 through the layer
    loop then casts to the lm_head dtype before the head). GEMMs stay bf16.
    Deep-copies first (same shared-template caveat as _set_fp32_residual).
    """
    import copy
    from dataclasses import fields

    from torchtitan.experiments.ezpz.agpt.fp32_residual import (
        AgptFp32ResidualDepthBlock,
        AgptFp32ResidualModel,
    )

    cfg = copy.deepcopy(cfg)
    model = cfg.model
    model.layers = [
        AgptFp32ResidualDepthBlock.Config(
            **{f.name: getattr(layer, f.name) for f in fields(layer)}
        )
        for layer in model.layers
    ]
    # Rebuild the model config itself as the fp32-residual model subclass,
    # preserving every field (incl. the freshly-swapped layers).
    cfg.model = AgptFp32ResidualModel.Config(
        **{f.name: getattr(model, f.name) for f in fields(model)}
    )
    return cfg


def agpt_2b_real() -> FaultTolerantTrainer.Config:
    """agpt_2b with real-valued (cos_sin) RoPE instead of complex.

    The default `RoPE.Config(backend="complex")` uses torch.complex64
    ops that torch.compile inductor refuses to lower:

        UserWarning: Torchinductor does not support code generation
        for complex operators. Performance may be worse than eager.

    The `cos_sin` backend uses real-valued sin/cos rotations that
    inductor can compile, so this flavor exists to A/B test whether
    eliminating the eager fallback inside the compiled graph
    improves XPU throughput.
    """
    return _set_rope_backend(ezpz_agpt_2b(), "cos_sin")


def agpt_2b_tied() -> FaultTolerantTrainer.Config:
    # agpt_2b_real + tied input/output embeddings. At vocab 256128/dim 2048 the
    # untied embed+lm_head are ~53%% of a 2B; tying frees that budget. Arch bet #5
    # validation (tied vs untied loss@fixed-tokens). state_dict_adapter already
    # handles the tied case (adapter lines 82,103).
    cfg = agpt_2b_real()
    cfg.model.enable_weight_tying = True
    return cfg


def agpt_2b_flex_attn() -> FaultTolerantTrainer.Config:
    return ezpz_agpt_2b_flex_attn()


def agpt_7b() -> FaultTolerantTrainer.Config:
    return ezpz_agpt_7b()


def agpt_7b_hf() -> FaultTolerantTrainer.Config:
    cfg = ezpz_agpt_7b()
    cfg.dataloader.dataset_path = None
    return cfg


def ezpz_agpt_8b() -> FaultTolerantTrainer.Config:
    return _base_config("8B")


def agpt_8b() -> FaultTolerantTrainer.Config:
    return ezpz_agpt_8b()


def agpt(
    flavor: str,
    local_batch_size: int = 1,
    activation_checkpoint_mode: Literal["none", "full", "selective"] = "full",
    seq_len: int = 8192,
    # IMPORTANT: bfloat16 master weights silently freeze RMSNorm.weight.
    # Norm weights init to 1.0 (bf16 ulp = 7.8e-3); per-step updates
    # ~1.6e-5 round to zero forever, so the model's normalization layers
    # never train. FSDP MixedPrecisionPolicy keeps the bf16 cast for
    # forward/backward; reduce stays fp32 — the fp32 master copy is
    # what enables sub-ulp accumulation.
    # See docs/guides/known-bugs/training-dtype-bf16-norm-freeze.md.
    dtype: Literal["bfloat16", "float32"] = "float32",
    compile: bool = True,
    reshard_after_forward: Literal["default", "always", "never"] = "default",
    tensor_parallel_degree: int = 1,
    checkpoint_interval: int = 50,
    hf_assets_path: str = "./assets/hf/gemma-7b",
    dataset_path: str | None = None,
) -> FaultTolerantTrainer.Config:
    cfg = _base_config(flavor)
    cfg.hf_assets_path = hf_assets_path
    # 79th sync (#4085): upstream flipped the DEFAULT spmd_backend to
    # "spmd_types", under which every ezpz config dies with
    #   ValueError: When dp_mesh_dims is provided, all parameters must be
    #   DTensors on the full SPMD mesh ... Got plain tensor for parameter
    # That is an UPSTREAM gap, not ours: core llama3 through core's own
    # trainer fails identically (job 12473444), while partial_dtensor passes
    # in the same job. resolve_fsdp_mesh already guards this shape but only
    # when the WHOLE storage mesh is size 1; at TP=1 with FSDP>1 a param whose
    # only non-Replicate axis is tp still loses its annotation. See
    # docs/guides/known-bugs/spmd-types-plain-tensor.md.
    #
    # This pin was "full_dtensor" until 2026-08-20. Two reasons it moved:
    #   1. upstream is REMOVING full_dtensor (601cf4d23, #4217) -- it is a
    #      dead end, and the next sync deletes the file it depends on
    #   2. the original pin cited job 12473350 as evidence full_dtensor
    #      works, but that probe ran --compile.no-enable; compiled agpt on
    #      full_dtensor hits the vc_check DeviceMesh assertion
    # partial_dtensor is the supported fallback and what upstream itself
    # pins for its rl+hf CI suites (b64d3f6a9, #4228).
    #
    # SYNC 84: THE PIN IS GONE, AND THIS IS NOT A COSMETIC REMOVAL. #4419
    # deleted the DTensor FWD/BWD backend along with parallelism.spmd_backend
    # itself, so spmd_types -- the backend the failure above was recorded
    # against -- is now the only one available. resolve_fsdp_mesh still guards
    # only storage_mesh.size() == 1 (distributed/fsdp.py:48), which the bug doc
    # says does NOT cover TP=1 with FSDP>1.
    #
    # Whether the plain-tensor ValueError still fires is UNVERIFIED: it needs a
    # real multi-rank run and cannot be settled by a local import or a
    # meta-device build. Treat the first 2N smoke after this sync as the test,
    # and read docs/guides/known-bugs/spmd-types-plain-tensor.md first.

    # spmd_types loss-parallel CE needs the full vocab size, and it is the
    # caller's job to supply it: CrossEntropyLoss.Config declares
    #   global_vocab_size: int | None = None
    #   """Full vocabulary size, needed for spmd_types loss-parallel CE."""
    # The partial_dtensor/DTensor branch derives it from pred.shape[-1] and
    # never reads the field, which is why leaving it unset has been harmless
    # so far. Under spmd_types at TP>1 the unset None reaches
    #   chunk_size = (global_vocab_size + tp_world_size - 1) // tp_world_size
    # and the run dies with "unsupported operand type(s) for +: NoneType and
    # int" (components/loss.py:134) before step 1.
    #
    # Read it off the model spec rather than hardcoding, so the flavors that
    # differ (gemma 256128, Llama-3 128256, OLMo-2 100352) stay correct and
    # cannot drift from the model. Guarded because not every loss Config has
    # the field -- ChunkedLossWrapper, set by some configs below, does not.
    _vocab = getattr(cfg.model, "vocab_size", None)
    if _vocab is not None and hasattr(cfg.loss, "global_vocab_size"):
        cfg.loss.global_vocab_size = int(_vocab)
    cfg.debug.print_config = True
    # 80th sync (#4121): training batch fields are counted in TOKENS now.
    # The agpt() signature deliberately KEEPS sequence units -- every caller
    # and every doc says "LBS=5", and rewriting ~40 callsites to pass tokens
    # would make each one carry the seq_len multiplication independently. One
    # conversion here is the whole change for anything built through agpt().
    cfg.training.num_tokens_per_microbatch_per_dp_rank = local_batch_size * seq_len
    # Upstream replaced the activation_checkpoint policy hierarchy with
    # torch_remat (#4893, #5101, #5102): ``activation_remat`` is None (AC off),
    # FullActivationRematConfig (recompute every block; the agpt default) or
    # DefaultActivationRematConfig (save every model-declared region; the
    # closest successor of the deleted selective-op AC, which has no direct
    # equivalent).
    if activation_checkpoint_mode == "none":
        cfg.activation_remat = None
    elif activation_checkpoint_mode == "selective":
        cfg.activation_remat = DefaultActivationRematConfig()
    else:
        cfg.activation_remat = FullActivationRematConfig()
    set_max_context_length(cfg, seq_len)
    cfg.precision.dtype = dtype
    cfg.dataloader.dataset = "blendcorpus"
    if dataset_path is None:
        dataset_path = f"torchtitan/experiments/ezpz/data-lists/{ezpz.distributed.get_machine().lower()}/books.txt"
    cfg.dataloader.dataset_path = dataset_path
    # Validator reads from the same blendcorpus corpus, but it pulls from
    # the validation split (see BlendCorpusDataLoader.Config.serve_validation).
    # Also default the validator's data_cache_path to the trainer's so it does
    # not keep the bare ".cache/blendcorpus" default and cold-build the
    # validation index at full scale on the first validate() call -- the race
    # that crashed job 12469584 ("mmap length > file size" at TP>1, mistaken
    # for a validator collective deadlock; see docs/guides/known-bugs/).
    # NOTE: this only aligns the in-config DEFAULT. In production the submit
    # scripts pass the warm path explicitly via
    # --validator.dataloader.data-cache-path (applied by tyro AFTER this
    # builder), which is the operative fix; this copy is defense-in-depth for
    # interactive / non-script callers. Either way the validation-split index
    # must be prewarmed (prewarm_blendcorpus_cache.sh builds it).
    if isinstance(cfg.validator.dataloader, BlendCorpusDataLoader.Config):
        cfg.validator.dataloader.dataset_path = dataset_path
        cfg.validator.dataloader.data_cache_path = cfg.dataloader.data_cache_path
    cfg.metrics.log_freq = 1
    cfg.metrics.loggers = [EzpzWandBLogger.Config()]
    if compile:
        cfg.compile = CompileConfig()
    cfg.parallelism.storage_sharding.reshard_after_forward = reshard_after_forward
    cfg.parallelism.tensor_parallel_degree = tensor_parallel_degree
    assert cfg.checkpointer is not None
    cfg.checkpointer.interval = checkpoint_interval
    return cfg


def _base_config(flavor: str) -> FaultTolerantTrainer.Config:
    return FaultTolerantTrainer.Config(
        hf_assets_path="./tests/assets/hf/gemma-7b",
        model=model_registry(flavor),
        tokenizer=EZPZTokenizer.Config(backend="hf"),
        loss=CrossEntropyLoss.Config(),
        optim=Optim.Config(
            optimizer=default_adamw(lr=8e-4),
            lr_scheduler=LRSchedulersContainer.Config(
                warmup_steps=200,
                decay_ratio=0.8,
                decay_type="linear",
                min_lr_factor=0.0,
            ),
        ),
        training=EzpzTrainingConfig(
            # #4121: tokens, not sequences. 8 seqs x 2048 = 16384.
            num_tokens_per_microbatch_per_dp_rank=8 * 2048,
            max_context_length=2048,
            steps=10000,
        ),
        dataloader=BlendCorpusDataLoader.Config(dataset="c4_test"),
        metrics=EzpzMetricsConfig(log_freq=10),
        checkpointer=ReplicaAwareCheckpointManager.Config(
            interval=500,
            last_save_model_only=False,
        ),
        activation_remat=FullActivationRematConfig(),
        comm=CommConfig(train_timeout_seconds=100),
        fault_tolerance=FaultTolerance(enable=False),
        # Walltime-aware checkpointing: guarantee a save before the PBS walltime
        # runs out (otherwise a short job can save nothing -- see the train loop
        # in trainer.py). The failover submit scripts export
        # $WALLTIME_DEADLINE_EPOCH (absolute job_start+walltime timestamp,
        # survives failover retries -- PREFERRED) and $WALLTIME_SECONDS (relative
        # fallback). 0/unset disables it (interactive runs, non-PBS). Overridable
        # on the CLI via --walltime-deadline-epoch / --walltime-seconds.
        walltime_deadline_epoch=int(
            os.environ.get("WALLTIME_DEADLINE_EPOCH", "0") or "0"
        ),
        walltime_seconds=int(os.environ.get("WALLTIME_SECONDS", "0") or "0"),
        # Validator runs on the blendcorpus validation split (5% of the
        # corpus by default — see BlendCorpusDataLoader.Config.split). The
        # validator builds its own dataloader from this Config every time
        # validate() is called, so serve_validation=True ensures it gets
        # held-out samples instead of the train split.
        # Default enable=False keeps prior behavior; flip per config or via
        # --validator.enable on the CLI.
        # Uses EzpzValidator (subclass of Validator) which fixes loss
        # reporting on TP > 1 — see torchtitan/experiments/ezpz/validator.py.
        validator=EzpzValidator.Config(
            enable=False,
            freq=200,
            steps=10,
            dataloader=BlendCorpusDataLoader.Config(
                dataset="blendcorpus",
                serve_validation=True,
                infinite=False,
            ),
        ),
    )


def ezpz_agpt_debugmodel() -> FaultTolerantTrainer.Config:
    return agpt("debugmodel", local_batch_size=2)


def agpt_debugmodel_local() -> FaultTolerantTrainer.Config:
    """Fully offline debug config for local single-device dev (e.g. macOS/MPS).

    Same debug model as ``agpt_debugmodel`` but with every dependency that needs
    the cluster (Megatron-preprocessed BlendCorpus data, the gemma-7b HF assets,
    wandb, checkpointing) swapped for something that exists in the repo:

    - dataloader: the bundled ``c4_test`` split (``tests/assets/c4_test``) via
      ``HuggingFaceTextDataLoader`` instead of ``BlendCorpusDataLoader`` (which
      reads ``data-lists/<machine>/books.txt`` + preprocessed .bin/.idx).
    - tokenizer: the checked-in fast tokenizer at ``tests/assets/tokenizer``.
    - wandb and checkpointing off, few steps: a self-contained smoke run.

    Nothing here is production-relevant; it exists so ``--config
    agpt_debugmodel_local`` runs end to end with no network and no cluster data.
    """
    cfg = agpt_debugmodel()
    cfg.hf_assets_path = "./tests/assets/tokenizer"
    cfg.tokenizer = EZPZTokenizer.Config(backend="hf")
    # Grain (#4088) DELETED HuggingFaceTextDataLoader with no drop-in
    # replacement -- the equivalent is a GrainDataLoader built from a
    # SingleDatasetConfig(source=HuggingFaceStreamingSource, processor=
    # TextProcessor), a different object graph rather than a rename. Ported
    # lazily: raise where the config is USED so importing the registry (and
    # therefore every blendcorpus production config) still works.
    raise NotImplementedError(
        "c4_test needs porting to GrainDataLoader after the 80th sync; see "
        "torchtitan/components/data/dataset.py SingleDatasetConfig"
    )
    cfg.validator.enable = False
    cfg.metrics.loggers = []
    cfg.checkpointer = None
    cfg.training.steps = 10
    set_max_context_length(cfg, 512)
    # 2 seqs x 512 = 1024 tokens (#4121 unit change)
    cfg.training.num_tokens_per_microbatch_per_dp_rank = 2 * 512
    return cfg


def agpt_debugmodel_qknorm_local() -> FaultTolerantTrainer.Config:
    """``agpt_debugmodel_local`` plus QK-Norm.

    QK-Norm adds two more RMSNorms per layer (on head_dim), also initialized
    at 1.0, so it has the same bf16-master freeze exposure as the pre/post
    block norms. Used by the master-weight-dtype ablation
    (scripts/oneoff/fp32_norms_ablation.py) to test the "this recurs for any
    parameter initialized near 1.0, QK-norm gains being exactly that" claim
    in docs/production/agpt/30b-exp/README.md Section 6.
    """
    cfg = agpt_debugmodel_local()
    cfg.model = model_registry("debugmodel_qknorm")
    return cfg


def ezpz_agpt_2b() -> FaultTolerantTrainer.Config:
    return agpt("2b", activation_checkpoint_mode="none")


def agpt_2b_chunkedce() -> FaultTolerantTrainer.Config:
    """agpt_2b with ChunkedLossWrapper to keep peak memory low.

    With vocab=256128 the unchunked logits are ~16 GB at LBS=2 / seq=8192,
    which OOMs on Aurora's 64 GB tiles. ChunkedLossWrapper(num_chunks=8) caps
    the peak slice at ~2 GB. Set lm_head module reference at trainer init
    via the set_lm_head plumbing in `experiments/ezpz/trainer.py`.
    """
    cfg = ezpz_agpt_2b()
    cfg.loss = ChunkedLossWrapper.Config(num_chunks=8)
    return cfg


# ---------------------------------------------------------------------------
# MDS mid-training anneal A/B (fork the Megatron-DeepSpeed AuroraGPT-2B base)
# ---------------------------------------------------------------------------
#
# Base: the MDS stage-3-end checkpoint `global_step138650` (val ~2.05),
# converted to a torchtitan DCP at
#   outputs/checkpoints/agpt-2b-mds-gs138650/step-0/
# by a sibling job (referenced by path -- must exist before these run).
#
# SCHEDULE FRAMING -- MDS stage-3 was ALREADY a constant-LR phase, not an
# anneal. The production script train_aGPT_2B_sophiag_stage3.sh sets
# LR_DECAY_STYLE=constant at LR=2.17e-5; the Megatron scheduler
# (optimizer_param_scheduler.py get_lr) returns max_lr at every post-warmup
# step when lr_constant_plus_cooldown is False (confirmed False in the MDS
# training-config dump). So the val 2.40->2.05 drop over the final 0.706T
# tokens was a DATA-MIX shift (dolmino stage-2 -> nvidia-math1/code2 stage-3),
# NOT a learning-rate decay. This A/B is therefore the FIRST true LR anneal on
# a base that never annealed -- WSD decay-to-0 (ARM B) has never been applied.
#
# Both arms fork model weights only (fresh optimizer + LR schedule + step
# counter) via --checkpoint.initial-load-path, mirroring the CPT recipe
# (docs/production/cpt/README.md). Per the CPT re-warm-shock lesson, LR is
# GENTLE (2e-6 constant, warmup 20) -- NOT re-warmed to the 2.17e-5 peak,
# which disrupted the converged base in the first CPT pilot.
#
# Data mix: on-the-fly gemma tokenization of a raw-text HF math dataset via
# the auto-registering HF dataloader (datasets.py). The pre-tokenized Sunspot
# math lists are Llama2-vocab and unusable here; streaming a raw-text dataset
# lets the model's own gemma tokenizer (EZPZTokenizer, vocab 256000) encode it
# at runtime. open-web-math/open-web-math is gemma-safe: a single default
# config, a "text" column (the auto-register default), no config_name needed.
#
# Everything except the LR schedule is IDENTICAL between the two arms so the
# A/B isolates the schedule.

# Fork target produced by the sibling DCP-conversion job.
#
# MUST be absolute. CheckpointManager.Config.__post_init__ (checkpoint.py:399)
# rejects a relative initial_load_path -- but ONLY when set at construction
# time. We assign it AFTER the Config is built (below), so that guard never
# re-runs and a relative value would slip through. At load time it is then
# resolved against the process CWD; if that is not the repo root the path does
# not exist and CheckpointManager.load() takes the "No checkpoint was provided,
# this is a fresh start." branch (checkpoint.py:879) -- a SILENT no-load that
# leaves the model random-init. Anchoring to the repo root (this file is at
# <repo>/torchtitan/experiments/ezpz/agpt/config_registry.py, i.e. parents[4])
# makes it CWD-independent. An explicit env override is honored for relocated
# checkpoints.
_MDS_ANNEAL_BASE = os.environ.get(
    "MDS_ANNEAL_BASE",
    str(
        Path(__file__).resolve().parents[4]
        / "outputs/checkpoints/agpt-2b-mds-gs138650/step-0"
    ),
)
# Raw-text HF math dataset, streamed + gemma-tokenized on the fly. Default HF
# config, "text" column -> works through the auto-register fallback with no
# extra wiring. (HuggingFaceTB/finemath would need an explicit config_name --
# finemath-4plus -- so open-web-math is the drop-in choice.)
_MDS_ANNEAL_DATASET = "open-web-math/open-web-math"
# Gentle constant LR shared by both arms (well below the 2.17e-5 MDS peak).
_MDS_ANNEAL_LR = 2e-6
# ~50B-token anneal at GBS=6144 x seq 8192 (GBS*seq ~= 50.3M tok/step).
_MDS_ANNEAL_STEPS = 1000


def _agpt_2b_mds_anneal_base() -> FaultTolerantTrainer.Config:
    """Shared fork config for the MDS anneal A/B (schedule set by callers)."""
    # vocab-256000 flavor, seq_len 8192; no AC (2B fits), matches the 2b path.
    cfg = agpt("2b-mds", activation_checkpoint_mode="none", seq_len=8192)
    # Fork the converted MDS base: model weights only, fresh optimizer + step
    # counter (initial_load_model_only defaults True). Same mechanism the CPT
    # sweep used to fork the plateaued v2 base.
    #
    # Fail loudly at config-build time if the DCP is missing. Otherwise a bad
    # path is only "discovered" as a SILENT no-load at load time (the model
    # stays random-init and training starts at loss ~12 instead of ~2), which
    # is exactly the failure this A/B is meant to avoid. A missing .metadata
    # means the dir is not a valid DCP (dcp.load would also silently no-op).
    if not (Path(_MDS_ANNEAL_BASE) / ".metadata").is_file():
        raise ValueError(
            f"MDS anneal base DCP not found or invalid at {_MDS_ANNEAL_BASE!r} "
            "(expected a <dir>/.metadata). Set $MDS_ANNEAL_BASE to the absolute "
            "path of the converted step-0 DCP, or run the HF->DCP converter "
            "first. A missing base would otherwise silently load nothing and "
            "train from random init."
        )
    cfg.checkpointer.initial_load_path = _MDS_ANNEAL_BASE
    cfg.checkpointer.initial_load_model_only = True
    # Stream a raw-text HF math dataset -> gemma tokenization at runtime. Drop
    # the blendcorpus data_file_list path so the HF hub path is used.
    cfg.dataloader.dataset = _MDS_ANNEAL_DATASET
    cfg.dataloader.dataset_path = None
    # Fresh optimizer at the gentle anneal LR (SophiaG was the MDS optimizer,
    # but the fork discards optimizer state; AdamW at a low LR is the safe,
    # batch-robust choice for a short anneal -- consistent with the CPT gentle
    # retry, which also used a low constant LR on the same base family).
    cfg.optim.optimizer = default_adamw(lr=_MDS_ANNEAL_LR)
    cfg.training.steps = _MDS_ANNEAL_STEPS
    cfg.metrics.loggers = [EzpzWandBLogger.Config()]
    return cfg


def agpt_2b_mds_anneal_flat() -> FaultTolerantTrainer.Config:
    """ARM A (control): fork MDS gs138650, CONSTANT low LR (no decay).

    decay_ratio=0.0 -> decay phase is zero steps -> the multiplier is 1.0 at
    every post-warmup step (see the DECAY_RATIO=0 constant-LR precedent in
    docs/journal.md). min_lr_factor=1.0 pins the floor at the full LR so even
    if any decay were computed it would be a no-op. This continues the base at
    a flat gentle LR -- the null hypothesis for the anneal.
    """
    cfg = _agpt_2b_mds_anneal_base()
    cfg.optim.lr_scheduler.warmup_steps = 20
    cfg.optim.lr_scheduler.decay_ratio = 0.0
    cfg.optim.lr_scheduler.decay_type = "linear"
    cfg.optim.lr_scheduler.min_lr_factor = 1.0
    cfg.checkpointer.folder = "checkpoints/agpt-2b-mds-anneal-flat"
    return cfg


def agpt_2b_replicated_benchmark() -> FaultTolerantTrainer.Config:
    """Replicated-DP benchmark config matching the pinned MDS SophiaG path."""
    cfg = agpt_2b_mds_anneal_flat()
    cfg.optim.optimizer = default_sophiag(
        lr=2e-6,
        betas=(0.9, 0.95),
        rho=0.01,
        update_hessian_before_step=False,
    )
    cfg.optim.lr_scheduler.warmup_steps = 0
    cfg.checkpointer.folder = "checkpoints/agpt-2b-replicated-benchmark"
    return cfg


def agpt_2b_replicated_benchmark_adamw() -> FaultTolerantTrainer.Config:
    """agpt_2b_replicated_benchmark with AdamW (lr 2e-6, betas 0.9/0.95, wd 0.1),
    matching the MDS ``MDS_OPTIMIZER=adamw`` arm of the replicated benchmark."""
    cfg = agpt_2b_replicated_benchmark()
    cfg.optim.optimizer = default_adamw(lr=2e-6, betas=(0.9, 0.95), weight_decay=0.1)
    return cfg


def agpt_mds_shape_benchmark_adamw() -> FaultTolerantTrainer.Config:
    """The z2rrt02w MDS shape (``mds-4096x10``) from random init with that
    run's AdamW (lr 2e-4, betas 0.9/0.95, wd 0.1), sequence 4096, no AC.
    Throughput benchmark only; the CLI supplies data and parallelism."""
    cfg = agpt("mds-4096x10", activation_checkpoint_mode="none", seq_len=4096)
    cfg.optim.optimizer = default_adamw(lr=2e-4, betas=(0.9, 0.95), weight_decay=0.1)
    cfg.optim.lr_scheduler.warmup_steps = 0
    cfg.checkpointer.folder = "checkpoints/agpt-mds-shape-benchmark"
    cfg.metrics.loggers = [EzpzWandBLogger.Config()]
    return cfg


def agpt_2b_loss_ab() -> FaultTolerantTrainer.Config:
    """AGPT-2B (``2b-mds``) from random init for short loss-curve A/Bs of
    numerics changes: AdamW lr 3e-4 (betas 0.9/0.95, wd 0.1), 40 warmup
    updates then constant, sequence 8192, no AC, no validator. ``--debug.seed``
    sets the init; the blendcorpus sample order is fixed, so arms sharing a
    seed see the same init and data."""
    cfg = agpt("2b-mds", activation_checkpoint_mode="none", seq_len=8192)
    cfg.optim.optimizer = default_adamw(lr=3e-4, betas=(0.9, 0.95), weight_decay=0.1)
    cfg.optim.lr_scheduler.warmup_steps = 40
    cfg.optim.lr_scheduler.decay_ratio = 0.0
    cfg.optim.lr_scheduler.min_lr_factor = 1.0
    cfg.validator.enable = False
    cfg.checkpointer.folder = "checkpoints/agpt-2b-loss-ab"
    cfg.metrics.loggers = [EzpzWandBLogger.Config()]
    return cfg


def agpt_2b_mds_anneal_wsd() -> FaultTolerantTrainer.Config:
    """ARM B (treatment): fork MDS gs138650, WSD decay-to-0 anneal.

    Same base, same gentle peak LR (2e-6), same data + budget as ARM A -- only
    the schedule differs. decay_ratio=1.0 makes the whole post-warmup run the
    decay phase; min_lr_factor=0.0 + decay_type="linear" drives LR linearly to
    0 by the final step (classic Warmup-Stable-Decay with a zero stable
    window). This is the first true LR anneal applied to the MDS base.
    """
    cfg = _agpt_2b_mds_anneal_base()
    cfg.optim.lr_scheduler.warmup_steps = 20
    cfg.optim.lr_scheduler.decay_ratio = 1.0
    cfg.optim.lr_scheduler.decay_type = "linear"
    cfg.optim.lr_scheduler.min_lr_factor = 0.0
    cfg.checkpointer.folder = "checkpoints/agpt-2b-mds-anneal-wsd"
    return cfg


_MDS154391_SFT_BASE = os.environ.get(
    "MDS154391_SFT_BASE",
    "/lus/tegu/projects/datascience/foremans/artifacts/"
    "agpt-2b-mds-stage3-mix-step154391-hf",
)
_MDS154391_SFT_DCP = os.environ.get(
    "MDS154391_SFT_DCP",
    "/lus/tegu/projects/datascience/foremans/artifacts/"
    "agpt-2b-mds-stage3-mix-step154391-dcp/step-0",
)


def agpt_2b_mds154391_tulu_math_uc_streaming() -> FaultTolerantTrainer.Config:
    """Broad Stage-1 SFT with native Grain streaming and online packing."""
    base = Path(_MDS154391_SFT_BASE)
    if not (base / "model-00001-of-00001.safetensors").is_file():
        raise ValueError(f"MDS154391 HF checkpoint missing at {base}")
    dcp_base = Path(_MDS154391_SFT_DCP)
    if not (dcp_base / ".metadata").is_file():
        raise ValueError(f"MDS154391 DCP checkpoint missing at {dcp_base}")

    cfg = agpt(
        "2b-mds",
        local_batch_size=2,
        activation_checkpoint_mode="none",
        seq_len=1024,
        dtype="float32",
        compile=True,
        checkpoint_interval=300,
        hf_assets_path=str(base),
    )
    cfg.dataloader = GrainDataLoader.Config(
        dataset=tulu_math_uc_streaming_dataset(),
        seed=42,
        shuffle=True,
        repeat=True,
        streaming_shuffle_buffer_size=10_000,
        num_prefetch_microbatches=2,
    )
    cfg.optim.optimizer = default_adamw(lr=2e-5)
    cfg.optim.lr_scheduler.warmup_steps = 0
    cfg.optim.lr_scheduler.decay_ratio = 0.0
    cfg.optim.lr_scheduler.decay_type = "linear"
    cfg.optim.lr_scheduler.min_lr_factor = 1.0
    cfg.training.steps = 900
    # 6,144 packed sequences x 1,024 tokens. At 96 DP ranks and LBS=2 this
    # resolves to gradient accumulation 32, matching the historical recipe.
    cfg.training.num_tokens_per_train_step = 6_144 * 1_024
    prior_checkpointer = cfg.checkpointer
    assert prior_checkpointer is not None
    cfg.checkpointer = GrainStreamingCheckpointManager.Config(
        **{
            field.name: getattr(prior_checkpointer, field.name)
            for field in fields(prior_checkpointer)
        }
    )
    cfg.checkpointer.initial_load_path = str(dcp_base)
    cfg.checkpointer.initial_load_in_hf = False
    cfg.checkpointer.initial_load_model_only = True
    cfg.checkpointer.folder = "checkpoints/agpt2b-mds154391-tulu-math-uc-streaming"
    cfg.checkpointer.interval = 300
    cfg.checkpointer.keep_latest_k = 0
    # FaultTolerantTrainer retains ``checkpoint`` as a legacy CLI alias and its
    # post-init synchronizes that alias back into ``checkpointer``. Keep both
    # references identical so config parsing cannot erase this specialized
    cfg.checkpoint = cfg.checkpointer
    cfg.metrics.log_freq = 10
    cfg.metrics.loggers = [EzpzWandBLogger.Config()]
    cfg.validator = None
    return cfg


def _cot_sft_config(
    dataset_fn,
    folder: str,
    *,
    lr: float = 2e-5,
    steps: int = 900,
    seq_len: int = 1024,
    flavor: str = "2b-mds",
    local_batch_size: int = 2,
):
    """Shared builder for Grain-native CoT SFT (same trainer as CPT).

    ``flavor`` selects the model size. ``2b-mds`` is the 2B MDS lineage
    (hidden_dim=11008) -- its stacked FFN weight ``[2, 11008, 2048]`` needs
    ``11008 % world_size == 0``, which holds on Polaris 64/128 GPUs but NEVER
    on Sunspot PPN=12 (24/48/96/192 all leave remainder). The smoke configs
    below use ``debugmodel`` (hidden_dim=768, divisible by 12/24) so they
    prove the Grain pipeline on Sunspot; Polaris keeps the full 2b-mds shape.
    """
    if flavor in ("2b-mds", "debugmodel"):
        base = Path(_MDS154391_SFT_BASE)
        hfa = str(base) if flavor == "2b-mds" else "./tests/assets/tokenizer"
    else:
        raise ValueError(f"unknown flavor {flavor!r}")

    cfg = agpt(
        flavor,
        local_batch_size=local_batch_size,
        activation_checkpoint_mode="none",
        seq_len=seq_len,
        dtype="float32",
        compile=True,
        checkpoint_interval=300,
        hf_assets_path=hfa,
    )

    # debugmodel smoke: train from scratch (no DCP to load).
    if flavor == "debugmodel":
        cfg.checkpointer = ReplicaAwareCheckpointManager.Config(
            interval=300, last_save_model_only=False
        )
        cfg.checkpointer.folder = folder
    else:
        if not (base / "model-00001-of-00001.safetensors").is_file():
            raise ValueError(f"MDS154391 HF checkpoint missing at {base}")
        dcp_base = Path(_MDS154391_SFT_DCP)
        if not (dcp_base / ".metadata").is_file():
            raise ValueError(f"MDS154391 DCP checkpoint missing at {dcp_base}")
        prior = cfg.checkpointer
        assert prior is not None
        cfg.checkpointer = GrainStreamingCheckpointManager.Config(
            **{field.name: getattr(prior, field.name) for field in fields(prior)}
        )
        cfg.checkpointer.initial_load_path = str(dcp_base)
        cfg.checkpointer.initial_load_in_hf = False
        cfg.checkpointer.initial_load_model_only = True
        cfg.checkpointer.folder = folder
        cfg.checkpointer.interval = 300
        cfg.checkpointer.keep_latest_k = 0
    cfg.checkpoint = cfg.checkpointer

    cfg.dataloader = GrainDataLoader.Config(
        dataset=dataset_fn(),
        seed=42,
        shuffle=True,
        repeat=True,
        streaming_shuffle_buffer_size=10_000,
        num_prefetch_microbatches=2,
    )
    cfg.optim.optimizer = default_adamw(lr=lr)
    cfg.optim.lr_scheduler.warmup_steps = 0
    cfg.optim.lr_scheduler.decay_ratio = 0.0
    cfg.optim.lr_scheduler.decay_type = "linear"
    cfg.optim.lr_scheduler.min_lr_factor = 1.0
    cfg.training.steps = steps
    cfg.training.num_tokens_per_train_step = 6_144 * seq_len
    cfg.metrics.log_freq = 10
    cfg.metrics.loggers = [EzpzWandBLogger.Config()]
    cfg.validator = None
    return cfg


def agpt_2b_mds_gsm8k_r1cot_streaming() -> FaultTolerantTrainer.Config:
    """GSM8K alone via Grain streaming -- Stage-2 warm-up, no TRL."""
    return _cot_sft_config(
        gsm8k_r1cot_streaming_dataset, "checkpoints/agpt2b-mds-gsm8k-r1cot-streaming"
    )


def agpt_2b_mds_distill_cot_streaming() -> FaultTolerantTrainer.Config:
    """50/50 OpenThoughts + OpenR1 CoT via Grain -- replaces --pretokenize_to."""
    return _cot_sft_config(
        distill_cot_mix_streaming_dataset,
        "checkpoints/agpt2b-mds-distill-cot-streaming",
    )


def agpt_2b_mds_gsm8k_plus_distill_streaming() -> FaultTolerantTrainer.Config:
    """GSM8K + distill breadth via Grain (all 3 CoT sources)."""
    return _cot_sft_config(
        gsm8k_plus_distill_cot_streaming_dataset,
        "checkpoints/agpt2b-mds-gsm8k-plus-distill-streaming",
    )


# ── Sunspot-divisible smokes (debugmodel, hd=768 % 12 == 0) ──────────
# These prove the Grain CoT pipeline on Sunspot's PPN=12 mesh. The dataset
# code is flavor-agnostic; Polaris keeps the 2b-mds production shape.


def agpt_debugmodel_gsm8k_r1cot_streaming() -> FaultTolerantTrainer.Config:
    """GSM8K CoT smoke on debugmodel -- Sunspot PPN=12 safe."""
    return _cot_sft_config(
        gsm8k_r1cot_streaming_dataset,
        "checkpoints/agpt-debug-gsm8k-r1cot-streaming",
        flavor="debugmodel",
        local_batch_size=8,
        seq_len=1024,
    )


def agpt_debugmodel_gsm8k_plus_distill_streaming() -> FaultTolerantTrainer.Config:
    """GSM8K + distill breadth (all 3 CoT sources) on debugmodel -- Sunspot PPN=12 safe."""
    return _cot_sft_config(
        gsm8k_plus_distill_cot_streaming_dataset,
        "checkpoints/agpt-debug-broad-streaming",
        flavor="debugmodel",
        local_batch_size=8,
        seq_len=1024,
    )


def agpt_debugmodel_distill_cot_streaming() -> FaultTolerantTrainer.Config:
    """OpenThoughts+OpenR1 smoke on debugmodel -- Sunspot PPN=12 safe."""
    return _cot_sft_config(
        distill_cot_mix_streaming_dataset,
        "checkpoints/agpt-debug-distill-cot-streaming",
        flavor="debugmodel",
        local_batch_size=8,
        seq_len=1024,
    )


def agpt_2b_mds_sft_mcq_template_probe_streaming() -> FaultTolerantTrainer.Config:
    """MCQ-aware SFT probe: 40% CoT-distill + 30% tulu + 20% MCQ + 10% math.

    Grain streaming (no pre-tokenize) via EZPZTokenizer. See
    sft_data.py:sft_mcq_template_probe_streaming_dataset() and
    docs/run-ledger/12-sft-mcq-template-probe.md S 3 for the 40/30/20/10
    justification and the P(template)*P(knowledge|template) decomposition.
    """
    return _cot_sft_config(
        sft_mcq_template_probe_streaming_dataset,
        "checkpoints/agpt2b-mds-sft-mcq-template-probe",
    )


# --- data-mix A/B (stage-2 mid-training): flat won the anneal, so DATA is the
# lever, not the schedule. These arms fork the SAME MDS base at the SAME winning
# already math+code-saturated (stage-3), so the highest-value axis is DIVERSITY /
# anti-forgetting: does swapping math-web for general/edu web forget math or
# improve general ability? Eval reserves FineMath-4+ + wikitext as FROZEN
# holdouts that NO arm trains on (disjoint by construction). Wave 1 = these two
# single-corpus arms (zero new dataloader code); weighted blends are a phase 2.


def _agpt_2b_mds_mix_base() -> FaultTolerantTrainer.Config:
    """Shared fork config for the data-mix arms: MDS base, constant LR 2e-6
    (the anneal winner), same budget -- caller sets the dataset + folder."""
    cfg = _agpt_2b_mds_anneal_base()
    # Flat / constant-LR schedule (the anneal-proven winner).
    cfg.optim.lr_scheduler.warmup_steps = 20
    cfg.optim.lr_scheduler.decay_ratio = 0.0
    cfg.optim.lr_scheduler.decay_type = "linear"
    cfg.optim.lr_scheduler.min_lr_factor = 1.0
    return cfg


def agpt_2b_mds_mix_owm() -> FaultTolerantTrainer.Config:
    """CONTROL arm: open-web-math 100% (== the anneal flat winner's data).

    Identical to agpt_2b_mds_anneal_flat by construction -- kept as its own name
    so the data-mix matrix reads uniformly and its checkpoints/eval land in the
    mix output tree. Anchors the mix experiment to the anneal result.
    """
    cfg = _agpt_2b_mds_mix_base()
    cfg.dataloader.dataset = _MDS_ANNEAL_DATASET  # open-web-math/open-web-math
    cfg.dataloader.dataset_path = None
    cfg.checkpointer.folder = "checkpoints/agpt-2b-mds-mix-owm"
    return cfg


def agpt_2b_mds_mix_edu() -> FaultTolerantTrainer.Config:
    """DIVERSITY-extreme arm: fineweb-edu 100% (general/edu web, no math).

    Tests the core anti-forgetting question: does replacing math-web with edu-web
    forget math (FineMath holdout rises) or improve general ability (wikitext
    holdout falls)? fineweb_edu_local is a registered LOCAL parquet dir (140
    files, ~280GB, verified 'text' column) -- no HF hub, no 429 at 384 ranks.
    """
    cfg = _agpt_2b_mds_mix_base()
    cfg.dataloader.dataset = "fineweb_edu_local"
    cfg.dataloader.dataset_path = None
    cfg.checkpointer.folder = "checkpoints/agpt-2b-mds-mix-edu"
    return cfg


# --- Phase 2: weighted math/edu BLENDS. Wave 1 showed the extremes bracket the
# space: owm-100 holds math (FineMath 1.804); edu-100 CATASTROPHICALLY forgets it
# (+0.308) for a tiny general gain (-0.024). The math-loss curve is steep, the
# general-gain curve flat -> the optimal mix is math-HEAVY. These arms find where.
# They REPLACE cfg.dataloader wholesale with an InterleavedHuggingFaceTextDataLoader
# (setting .sources on the inherited BlendCorpusDataLoader.Config silently no-ops);
# all sources infinite=True (post_init guard requires uniform infinite). Weights
# are token-mixture ratios.


def _agpt_2b_mds_mix_blend(
    owm_weight: float, edu_weight: float, folder: str
) -> FaultTolerantTrainer.Config:
    """Shared builder for owm/edu weighted-blend mix arms.

    InterleavedHuggingFaceTextDataLoader was removed in #4088; the Grain
    replacement is ``GrainDataLoader(ConcatThenSplitPacking(DatasetMix(...)))``
    with weights counting post-packing rows (fixed-length token blocks), not
    documents. Document-level mixing would weight by attempt-index, including
    filtered-out attempts, so the packed-row mix is the token-weighted one.
    """
    cfg = _agpt_2b_mds_mix_base()
    # Build per-source datasets, then mix after packing so weights count tokens.
    # open-web-math streams from HF (small, math-dense); FW-Edu reads 16 local parquet
    # shards materialized under HuggingFaceRandomAccessSource (verified TEGU path).
    from torchtitan.components.data import DatasetMixConfig, WeightedDataset

    owm_packed = ConcatThenSplitPackingConfig(
        dataset=SingleDatasetConfig(
            source=HuggingFaceStreamingSource.Config(
                path="open-web-math/open-web-math",
                split="train",
            ),
            processor=TextProcessor.Config(),
            post_filters=(lambda sample: sample is not None,),
        )
    )
    edu_packed = ConcatThenSplitPackingConfig(
        dataset=SingleDatasetConfig(
            source=HuggingFaceRandomAccessSource.Config(
                path="parquet",
                split="train",
                load_dataset_kwargs={"data_files": _fineweb_edu_shards()},
            ),
            processor=TextProcessor.Config(),
            post_filters=(lambda sample: sample is not None,),
        )
    )
    # NOTE: weights count fixed-length 8192-token rows (post-packing), which is
    # the token-weighted equivalent of the old token-mixture ratio. A 40/60 OWM/FW-Edu
    # mix therefore weights 40% of TRAINED TOKENS from math, matching the paper's
    # intended ratio once document lengths average out.
    cfg.dataloader = GrainDataLoader.Config(
        dataset=DatasetMixConfig(
            datasets=(
                WeightedDataset(dataset=owm_packed, weight=owm_weight),
                WeightedDataset(dataset=edu_packed, weight=edu_weight),
            ),
        )
    )
    cfg.checkpointer.folder = folder
    return cfg


def agpt_2b_mds_mix_owm_edu_7525() -> FaultTolerantTrainer.Config:
    """BLEND math-heavy: 75% open-web-math / 25% fineweb-edu. The predicted
    winner -- keeps most math (steep loss) while adding a little general."""
    return _agpt_2b_mds_mix_blend(0.75, 0.25, "checkpoints/agpt-2b-mds-mix-owm75-edu25")


def agpt_2b_mds_mix_owm_edu_5050() -> FaultTolerantTrainer.Config:
    """BLEND balanced: 50% open-web-math / 50% fineweb-edu. Brackets the ratio
    axis on the more-general side of the math-heavy arm."""
    return _agpt_2b_mds_mix_blend(0.50, 0.50, "checkpoints/agpt-2b-mds-mix-owm50-edu50")


def agpt_2b_mds_mix_owm_edu_9010() -> FaultTolerantTrainer.Config:
    """BLEND math-heaviest: 90% open-web-math / 10% fineweb-edu. Probes the
    math-heavy EDGE past the 75/25 winner -- 75/25 already captured ~all of
    edu's wikitext (general) gain at zero FineMath (math) cost, so this arm
    asks whether an even smaller edu slot retains that general gain while
    giving back more of the math corpus. Brackets the ratio axis on the
    more-math side of 75/25."""
    return _agpt_2b_mds_mix_blend(0.90, 0.10, "checkpoints/agpt-2b-mds-mix-owm90-edu10")


# ---------------------------------------------------------------------------
# Grain-native CPT curriculum: olmo / fineweb-edu / cosmopedia anneal for
# MMLU knowledge (replaces static 60/40 BlendCorpusDataLoader).
# ---------------------------------------------------------------------------
# PROBLEM: CPT-FWE static 60/40 OWM/FineWeb-Edu (agpt_2b_mds_mix_owm_edu_6040,
# BlendCorpusDataLoader, GBS=64) reached step 136800 / 190734 = 71.7% of its
# 100B budget with MMLU ~0.302 -> 0.317 flat at chance (+0.015 over 135k steps)
# and CoT 0.0 at every raw-CPT probe (1k/10k/100k/111k/125k/136800, format 0.0,
# 200/200 unclosed, mean_gen_len 1527 via eval_cot_gsm8k.py). Loss 2.068->1.856
# ->1.93 is healthy but orthogonal to MCQ knowledge. The bottleneck is data
# *kind*, not more tokens on the same distribution -- see 01-cpt-frontier.md
# Sec. 2.1 and docs/run-ledger/12-cot-136800-eval.md. This curriculum is the
# direct fix: inject high-quality textbook/science BEFORE SFT/RL.
#
# DESIGN -- two-phase anneal over the SAME 100B / 190734-step budget at GBS=64
# (64*8192=524288 tok/step) so it is drop-in against the live chain's budget
# math (cpt_fineweb_edu_4n.sh:72-78). Weights count post-packing 8192-token rows
# (ConcatThenSplitPackingConfig -> DatasetMixConfig), i.e. token-weighted, same
# convention as _agpt_2b_mds_mix_blend.
#
# Phase 1 Warmup (progress=0.0): 70% olmo-mix-1124 / 20% fineweb-edu / 10%
#   cosmopedia. Olmo-mix (94.8% DCLM) preserves generic web diversity and
#   commonsense (HellaSwag/ARC-E/PIQA anchors); 20% FWE injects pedagogical
#   educational web without repeating the 94.8% DCLM plateau; 10% cosmopedia
#   (HuggingFaceTB/cosmopedia: synthetic textbooks auto_math_text+khanacademy+
#   openstax+stanford+wikihow) seeds STEM textbook style that cloze/MMLU STEM
#   rewards but raw web lacks.
#
# Phase 2 Anneal (progress 0.0 -> 1.0 linear over 100B / ~190k steps):
#   olmo 70->20 (-0.50*p), fineweb-edu 20->50 (+0.30*p), cosmopedia 10->30
#   (+0.20*p) where p = step / 190734. Linear schedule mirrors MiniCPM/SmolLM2
#   anneal practice: start close to pretrain distribution to avoid distribution
#   shock (dolmino ratio-independent HS -7.4pp was LR re-warm shock, not ratio),
#   then gradually concentrate on high-quality educational + textbook while
#   retaining a 20% olmo floor so commonsense never fully leaves the mix.
#
# Why THESE ratios -- MMLU ablation justification (kind, not degree):
# Evidence -> signal -> implication for the mix:
# - FineWeb-Edu paper arXiv:2406.17557 @350B 1.7B: FWE 37.5 vs DCLM 35.5 on MMLU; DCLM 62.3 vs
#   60.1 on HS -- FWE trades small HS deficit for clear MMLU gain -> FWE specifically helps MCQ
#   knowledge -> Anchor: FWE must GROW to 50% by anneal end (vs 0% in olmo-mix, 60% static
#   before)
# - Same paper @38B: 33.6% MMLU where next-best needs 300B (~8x token eff.) -> FWE is token-
#   efficient for MMLU early -> Justifies 20->50 ramp, not flat 50 from step 0 (which would
#   shock HS)
# - SmolLM2 arXiv:2502.02737 Sec 4.3 stage-1 60% FWE / 40% DCLM: 33.6% MMLU -> 60/40 FWE is the
#   validated stage-1 operating point -> Our end-state 50% FWE + 30% cosmopedia = 80%
#   educational/textbook, stronger than SmolLM2 for post-pretrain specialization
# - OLMo-2 1B on olmo-mix-1124 base, Dolmino mid-training arXiv:2501.00656 Tab 9: MMLU 26.9 ->
#   44.3 (+17.4) -> Distribution shift on THIS base unlocks MMLU at 1B -> Our shift is a KIND
#   change (DCLM 94.8% -> textbook/science), not dolmino's degree tweak (89% DCLM, same kind,
#   bled -7.4pp HS / -10.4pp ARC-E)
# - Dolmino-100 pilot: loss 2.49 vs 2.80 (won on loss) but HS -7.4pp ARC-E -10.4pp -> Loss alone
#   misleads; only downstream eval discriminates -> Gate on MMLU max(CF,MCF) + band +
#   commonsense at 150k (G1-G4), not loss
# - Cosmopedia synthetic textbooks (auto_math_text, khanacademy, openstax, stanford, wikihow) ->
#   Textbook Q&A directly matches MMLU STEM cloze format -> 10->30 ramp: small at warmup (noise
#   if too much synthetic early), dominant by end (STEM MMLU needs textbook density)
#
# Tokenization: NO pre-tokenize needed. Grain tokenizes dynamically on-the-fly
# via EZPZTokenizer (Config backend="hf", vocab 256000, gemma-7b tokenizer) at
# ~4.5k tokens/sec/tile through TextProcessor. The Grain pipeline is:
#   HuggingFaceStreamingSource / HuggingFaceRandomAccessSource (raw text)
#   -> SingleDatasetConfig(processor=TextProcessor) -> ConcatThenSplitPackingConfig
#   -> DatasetMixConfig(WeightedDataset x3) -> GrainDataLoader
# This is the same path as _agpt_2b_mds_mix_blend and _use_fineweb_edu; it
# avoids the BlendCorpusDataLoader pre-tokenized blendcorpus (gemma-tokenized
# .bin/.idx on /gila, wrong for this vocab/host) and the TRL pretokenize_to
# step entirely.
#
# Available datasets referenced (verified paths on Sunspot/Aurora):
# - fineweb-edu-100BT: /lus/tegu/projects/datasets/datasets/fineweb-edu-100BT
#   sample/100BT/*.parquet (140 shards, ~280GB, 726k rows/~1.4B tok each;
#   _FINEWEB_EDU_DIR verified; 16-shard subset via _fineweb_edu_shards() = ~22B
#   tokens, byte-identical selection for comparability).
# - dolmino-mix: via torchtitan/experiments/ezpz/utils/build_cpt_mixes.py
#   (olmo-mix-1124 blendcorpus lists renormalized; olmo sums to ~2.717 vs
#   dolmino 1.0 -- scaled_block corrects; writes olmo50-dolmino50.txt etc.).
#   Legacy blendcorpus path; Grain curriculum does NOT use it.
# - olmo-mix-1124: production pretrain mix (94.8% DCLM, 2.0% academic peS2o/
#   arxiv research papers not pedagogy; data-lists/aurora/olmo-mix-1124.txt
#   on Aurora /flare; precached wiki subset at _OLMO_MIX_CACHE on Aurora
#   $HOME). The Grain anneal streams allenai/olmo-mix-1124 from a frozen
#   manifest (data-lists/hf-manifests/, hf_manifest.py).
# - cosmopedia: HuggingFaceTB/cosmopedia textbook subsets (synthetic textbook
#   corpus), streamed from a frozen manifest like olmo-mix.
#
# Sampling: Weighted Interleaved via Grain's DatasetMixConfig (grain.Mix with
# weights). Interleaved = strict weighted sampling without replacement per
# microbatch; Grain implements as IterDataset.mix(children, weights=weights)
# with thread prefetch. Weights are token-rows (8192-token blocks) after packing,
# not documents, so document-length skew does not bias the mix. Post-#4088
# InterleavedHuggingFaceTextDataLoader is gone; this is its Grain replacement.
#
# Launch: --module ezpz.agpt --config agpt_2b_grain_cpt_anneal (warmup) or
# agpt_2b_grain_cpt_anneal_at --progress 0.5 etc. for resumed anneal slices.
# Resumption uses FaultTolerantTrainer DCP (checkpointer.folder) same as CPT
# pilot; only dataloader weights change across phases.

# 100B tokens = 190734 steps x 524288 tokens (64 x 8192), the 60/40 FWE budget.
# The step size is pinned so the budget does not scale with the DP degree; a
# DP degree whose 8192-token microbatches do not divide it fails at trainer init.
_GRAIN_CPT_ANNEAL_TOKENS_PER_STEP = 64 * 8192
_GRAIN_CPT_ANNEAL_STEPS = 190734
_GRAIN_CPT_WARMUP_FRACTIONS = (0.70, 0.20, 0.10)  # olmo / fineweb-edu / cosmo at p=0
_GRAIN_CPT_END_FRACTIONS = (0.20, 0.50, 0.30)  # olmo / fineweb-edu / cosmo at p=1


def _grain_anneal_weights(progress: float) -> tuple[float, float, float]:
    """Linear anneal fractions at ``progress`` in [0, 1] (clamped).

    olmo  0.70 -> 0.20  (-0.50*p)
    fineweb-edu   0.20 -> 0.50  (+0.30*p)
    cosmo 0.10 -> 0.30  (+0.20*p)
    Sum is 1.0 at every p. p = step / 190734 for the 100B budget at GBS=64.

    Checkpoints for table:
      p=0.00: 70.0 / 20.0 / 10.0 (warmup -- matches Phase 1 spec)
      p=0.25: 57.5 / 27.5 / 15.0
      p=0.50: 45.0 / 35.0 / 20.0
      p=0.75: 32.5 / 42.5 / 25.0
      p=1.00: 20.0 / 50.0 / 30.0 (anneal end -- matches Phase 2 spec)
    """
    p = max(0.0, min(1.0, float(progress)))
    w_olmo = 0.70 + (0.20 - 0.70) * p
    w_fwe = 0.20 + (0.50 - 0.20) * p
    w_cosmo = 0.10 + (0.30 - 0.10) * p
    return (w_olmo, w_fwe, w_cosmo)


def _grain_cpt_packed_olmo() -> ConcatThenSplitPackingConfig:
    """Packed olmo-mix-1124 source for Grain anneal (streaming, HF text).

    Streams the frozen manifest (all 28,878 ``data/*`` files) so ranks make no
    Hub API calls; see ``hf_manifest.py``.
    """
    return ConcatThenSplitPackingConfig(
        dataset=SingleDatasetConfig(
            source=HuggingFaceManifestStreamingSource.Config(
                path=str(MANIFEST_DIR / "allenai--olmo-mix-1124.json.gz"),
            ),
            processor=TextProcessor.Config(),
            post_filters=(lambda sample: sample is not None,),
        )
    )


def _grain_cpt_packed_fwe() -> ConcatThenSplitPackingConfig:
    """Packed fineweb-edu source for Grain anneal (local parquet, 16 shards).

    Reuses _fineweb_edu_shards() (sorted, sliced, never sampled) so every arm
    reads byte-identical input and the corpus (16 shards = ~22B tokens) exceeds
    the 10B-per-phase budget without repeating -- same invariant as
    _agpt_2b_mds_mix_blend. Verified TEGU path:
    /lus/tegu/projects/datasets/datasets/fineweb-edu-100BT/sample/100BT.
    """
    return ConcatThenSplitPackingConfig(
        dataset=SingleDatasetConfig(
            source=HuggingFaceRandomAccessSource.Config(
                path="parquet",
                split="train",
                load_dataset_kwargs={"data_files": _fineweb_edu_shards()},
            ),
            processor=TextProcessor.Config(),
            post_filters=(lambda sample: sample is not None,),
        )
    )


def _grain_cpt_packed_cosmo() -> ConcatThenSplitPackingConfig:
    """Packed cosmopedia source for Grain anneal (synthetic textbook, streaming).

    HuggingFaceTB/cosmopedia is the textbook corpus (auto_math_text, khanacademy,
    openstax, stanford, wikihow). Streamed from a frozen manifest so no
    pre-tokenized corpus is needed and ranks make no Hub API calls.
    """
    return ConcatThenSplitPackingConfig(
        dataset=SingleDatasetConfig(
            source=HuggingFaceManifestStreamingSource.Config(
                path=str(MANIFEST_DIR / "cosmopedia-textbooks.json.gz"),
            ),
            processor=TextProcessor.Config(),
            post_filters=(lambda sample: sample is not None,),
        )
    )


def _agpt_2b_grain_cpt_anneal_base(
    progress: float = 0.0,
    folder: str = "checkpoints/agpt-2b-grain-cpt-anneal",
) -> FaultTolerantTrainer.Config:
    """Shared builder for Grain-native CPT anneal at ``progress`` in [0, 1].

    Forks the MDS base (same as _agpt_2b_mds_mix_base) at the gentle constant
    LR 2e-6 (proven winner; avoids dolmino re-warm shock at 2.28e-5). Dataloader
    is GrainDataLoader(DatasetMixConfig(WeightedDataset x3)) with token-weighted
    8192-token rows after ConcatThenSplitPacking. Weights from
    _grain_anneal_weights(progress). No pre-tokenization: EZPZTokenizer
    (backend="hf", ~4.5k tps/tile) tokenizes raw text on-the-fly via
    TextProcessor inside each SingleDatasetConfig.
    """
    cfg = _agpt_2b_mds_mix_base()
    cfg.training.steps = _GRAIN_CPT_ANNEAL_STEPS
    cfg.training.num_tokens_per_train_step = _GRAIN_CPT_ANNEAL_TOKENS_PER_STEP
    from torchtitan.components.data import DatasetMixConfig, WeightedDataset

    w_olmo, w_fwe, w_cosmo = _grain_anneal_weights(progress)
    cfg.dataloader = GrainDataLoader.Config(
        dataset=DatasetMixConfig(
            datasets=(
                WeightedDataset(dataset=_grain_cpt_packed_olmo(), weight=w_olmo),
                WeightedDataset(dataset=_grain_cpt_packed_fwe(), weight=w_fwe),
                WeightedDataset(dataset=_grain_cpt_packed_cosmo(), weight=w_cosmo),
            ),
        )
    )
    cfg.checkpointer.folder = folder
    return cfg


def agpt_2b_grain_cpt_anneal() -> FaultTolerantTrainer.Config:
    """Grain-native CPT curriculum -- Phase 1 Warmup: 70% olmo / 20% FWE / 10% cosmopedia.

    Forks the MDS 2B base (global_step138650, DCP at _MDS_ANNEAL_BASE) at gentle
    constant LR 2e-6, warmup 20, same as the 60/40 FWE winner it replaces. Data
    is 3-way Grain mix via GrainDataLoader + DatasetMixConfig + WeightedDataset
    + ConcatThenSplitPackingConfig, each source through EZPZTokenizer (backend
    "hf", ~4.5k tps/tile) -- NO pre-tokenize step, NO blendcorpus .bin/.idx.

    Sampling: Interleaved Weighted via Grain (IterDataset.mix with weights).
    Weights count 8192-token packed rows (token-weighted). This is the post-#4088
    replacement for InterleavedHuggingFaceTextDataLoader.

    Anneal schedule (linear over 100B tokens / ~190k steps at GBS=64):
      Phase 1 Warmup (this config, p=0.0): 70/20/10 olmo/fineweb-edu/cosmo -- preserves
        web diversity (olmo 94.8% DCLM) while seeding textbook (10% cosmo).
      Phase 2 Anneal (p=0.0->1.0): 70->20 olmo, 20->50 fineweb-edu, 10->30 cosmo via
        _grain_anneal_weights(p) where p = step / 190734. Resume at p>0 via
        agpt_2b_grain_cpt_anneal_at(progress=p).

    MMLU rationale: fineweb-edu 37.5 vs DCLM 35.5 @350B 1.7B (arXiv:2406.17557)
    and 33.6% at 38B vs 300B next-best (~8x eff.); SmolLM2 60/40 FWE validated;
    OLMo-2 Dolmino +17.4 MMLU on THIS olmo-mix base proves kind-shift works;
    cosmopedia textbooks target STEM MMLU where raw web is weakest. See module
    header above for full ablation table. End-state 50% FWE + 30% cosmopedia
    = 80% educational/textbook vs 0% in olmo-mix base.

    Datasets: fineweb-edu-100BT at /lus/tegu/projects/datasets/datasets/
    fineweb-edu-100BT (verified), olmo-mix-1124 streaming (allenai/olmo-mix-1124;
    Aurora precache at _OLMO_MIX_CACHE or data-lists/aurora/olmo-mix-1124.txt),
    cosmopedia streaming (HuggingFaceTB/cosmopedia; precache if 429).
    Dolmino blend via build_cpt_mixes.py is legacy -- not used here.

    Launch:
      python -m torchtitan.experiments.ezpz.train --module ezpz.agpt \\
        --config agpt_2b_grain_cpt_anneal          # warmup
      # mid-anneal resume (e.g. p=0.5 = 45/35/20):
      # python -m torchtitan.experiments.ezpz.train --module ezpz.agpt \\
      # GRAIN_CPT_ANNEAL_PROGRESS=0.5 \\
      #   python -m torchtitan.experiments.ezpz.train --module ezpz.agpt \\
      #   --config agpt_2b_grain_cpt_anneal_at
    """
    return _agpt_2b_grain_cpt_anneal_base(
        progress=0.0, folder="checkpoints/agpt-2b-grain-cpt-anneal"
    )


def agpt_2b_grain_cpt_anneal_at() -> FaultTolerantTrainer.Config:
    """Grain CPT anneal at progress ``GRAIN_CPT_ANNEAL_PROGRESS`` in [0, 1].

    Same as agpt_2b_grain_cpt_anneal but at _grain_anneal_weights(progress).
    Use to resume or to launch phase-2 slices in parallel. ``ConfigManager``
    calls config factories without arguments, so progress comes from the
    environment (default 0.5). Folder encodes progress to avoid checkpoint
    collision.
    """
    progress = float(os.environ.get("GRAIN_CPT_ANNEAL_PROGRESS", "0.5"))
    if not 0.0 <= progress <= 1.0:
        raise ValueError(f"GRAIN_CPT_ANNEAL_PROGRESS must be in [0, 1]; got {progress}")
    p = progress
    folder = f"checkpoints/agpt-2b-grain-cpt-anneal-p{int(round(p * 100)):03d}"
    return _agpt_2b_grain_cpt_anneal_base(progress=p, folder=folder)


def agpt_2b_mds_mix_owm_edu_6040() -> FaultTolerantTrainer.Config:
    """60/40 FineWeb-Edu kind-shift (SmolLM2 stage-1 recipe).

    60% FineWeb-Edu / 40% open-web-math: the ``60/40'' kind-shift arm
    motivated by arXiv:2502.02737 Sec 4.3 / arXiv:2406.17557 (FineWeb-Edu
    33.6% MMLU @ 38B, ablation DCLM 35.5 -> FW-Edu 37.5 on MMLU while DCLM
    still wins HellaSwag). Current pre-training is 94.8% DCLM, so this is
    a distribution-*kind* change, not a degree tweak. Extending narrow SFT
    (B2v2 ep3/ep6 0.09/0.105 vs B2 0.205, jobs 12482572/73) already showed
    the ceiling is data-distribution, not more tokens on the same 7.4k.
    """
    return _agpt_2b_mds_mix_blend(0.40, 0.60, "checkpoints/agpt-2b-mds-mix-owm60-edu40")


# --- Wave 3: SCIENCE-corpus 25% blends. The 75/25 owm/edu winner showed the
# 25% slot is the lever; these swap generic edu for SCIENCE-dense corpora (the
# DOE-mission version). Same recipe (MDS fork, constant LR, 10B tok, 75/25),
# only the 25% source changes. Decided (arm-vs-arm) on a DISJOINT science judge:
# held-out common-pile/peS2o NLL (no arm trains on it) + MMLU-STEM confirmatory;
# FineMath + wikitext stay as retention guards.


def _agpt_2b_mds_mix_blend_src(
    owm_weight: float, src_dataset: str, src_weight: float, folder: str
) -> FaultTolerantTrainer.Config:
    """Generalized owm/<science-src> weighted-blend builder (mirrors
    _agpt_2b_mds_mix_blend; src_dataset is any registered local-parquet name)."""
    raise NotImplementedError(
        "agpt_2b_mds_mix_blend_src: port to Grain DatasetMixConfig as for "
        "_agpt_2b_mds_mix_blend; see "
        "docs/guides/known-bugs/datamix-hfdatasource-gone.md"
    )


def agpt_2b_mds_mix_owm_cosmo_7525() -> FaultTolerantTrainer.Config:
    """SCIENCE arm: 75% open-web-math / 25% cosmopedia-science (synthetic STEM
    textbooks: auto_math_text+khanacademy+openstax+stanford+wikihow). Tests
    whether synthetic-science textbooks in the 25% slot beat generic edu."""
    return _agpt_2b_mds_mix_blend_src(
        0.75,
        "cosmopedia_science_local",
        0.25,
        "checkpoints/agpt-2b-mds-mix-owm75-cosmo25",
    )


def agpt_2b_mds_mix_owm_nemotron_7525() -> FaultTolerantTrainer.Config:
    """SCIENCE arm: 75% open-web-math / 25% Nemotron-CC-Math-4+ (layout-aware
    CC math+science web). The memo's #1 science lever. GATED corpus -- requires
    HF access granted for nvidia/Nemotron-CC-Math-v1 + precache of config 4plus
    registered as nemotron_cc_math_4plus_local."""
    return _agpt_2b_mds_mix_blend_src(
        0.75,
        "nemotron_cc_math_4plus_local",
        0.25,
        "checkpoints/agpt-2b-mds-mix-owm75-nemotron25",
    )


# --- olmo-mix anneal A/B (second base for the "both bases" anneal experiment) ---
# The olmo-mix step-92859 base (v2 256N chain, val ~2.65, fp32 DCP) is the WEAKER
# but apples-to-apples base (the CPT pilot forked it). vocab 256128 (stock 2b, not
# 256000 like MDS). It uses the plain "2b" flavor via ezpz_agpt_2b (COMPLEX RoPE),
# which is how production 2B was trained -- agpt_2b_real (cos_sin) is a
# compile-throughput TEST flavor only, NEVER production, and forking a complex-
# trained base with a cos_sin config applies the wrong Q/K rotation (different
# channel pairing) and corrupts the model. Same anneal mechanism/LR/data as MDS.
_OLMO_ANNEAL_BASE = os.environ.get(
    "OLMO_ANNEAL_BASE",
    str(
        Path(__file__).resolve().parents[4]
        / "outputs/checkpoints/agpt-2b-sophiag-olmo-mix-1124-n256-gbs6144/step-92859"
    ),
)


def _agpt_2b_olmo_anneal_base() -> FaultTolerantTrainer.Config:
    """Shared fork config for the olmo-mix anneal A/B (schedule set by callers)."""
    # ezpz_agpt_2b = stock vocab-256128 flavor + COMPLEX RoPE, matching how the
    # olmo base was actually trained. (Do NOT use agpt_2b_real here: cos_sin RoPE
    # is a compile-throughput test flavor and mismatches the complex-trained base
    # -- it rotates a different Q/K channel pairing and corrupts the fork.)
    cfg = ezpz_agpt_2b()
    # #4121 HAZARD: num_tokens_per_microbatch_per_dp_rank was already computed
    # by agpt() as local_batch_size * seq_len. Overriding the sequence length
    # AFTER that does NOT update the token count, so the effective batch would
    # silently change. agpt()'s default seq_len is 8192, so this assignment is
    # currently a no-op -- but only by coincidence. Recompute explicitly so it
    # stays correct if that default ever moves.
    _lbs = cfg.training.num_tokens_per_microbatch_per_dp_rank // 8192
    set_max_context_length(cfg, 8192)
    cfg.training.num_tokens_per_microbatch_per_dp_rank = _lbs * 8192
    cfg.activation_remat = None
    if not (Path(_OLMO_ANNEAL_BASE) / ".metadata").is_file():
        raise ValueError(
            f"olmo anneal base DCP not found or invalid at {_OLMO_ANNEAL_BASE!r} "
            "(expected a <dir>/.metadata). Set $OLMO_ANNEAL_BASE to the absolute "
            "path of the step-92859 DCP. A missing base would silently load "
            "nothing and train from random init."
        )
    cfg.checkpointer.initial_load_path = _OLMO_ANNEAL_BASE
    cfg.checkpointer.initial_load_model_only = True
    cfg.dataloader.dataset = _MDS_ANNEAL_DATASET
    cfg.dataloader.dataset_path = None
    cfg.optim.optimizer = default_adamw(lr=_MDS_ANNEAL_LR)
    cfg.training.steps = _MDS_ANNEAL_STEPS
    cfg.metrics.loggers = [EzpzWandBLogger.Config()]
    return cfg


def agpt_2b_olmo_anneal_flat() -> FaultTolerantTrainer.Config:
    """ARM A (control): fork olmo-mix step-92859, CONSTANT low LR (no decay)."""
    cfg = _agpt_2b_olmo_anneal_base()
    cfg.optim.lr_scheduler.warmup_steps = 20
    cfg.optim.lr_scheduler.decay_ratio = 0.0
    cfg.optim.lr_scheduler.decay_type = "linear"
    cfg.optim.lr_scheduler.min_lr_factor = 1.0
    cfg.checkpointer.folder = "checkpoints/agpt-2b-olmo-anneal-flat"
    return cfg


def agpt_2b_olmo_anneal_wsd() -> FaultTolerantTrainer.Config:
    """ARM B (treatment): fork olmo-mix step-92859, WSD decay-to-0 anneal."""
    cfg = _agpt_2b_olmo_anneal_base()
    cfg.optim.lr_scheduler.warmup_steps = 20
    cfg.optim.lr_scheduler.decay_ratio = 1.0
    cfg.optim.lr_scheduler.decay_type = "linear"
    cfg.optim.lr_scheduler.min_lr_factor = 0.0
    cfg.checkpointer.folder = "checkpoints/agpt-2b-olmo-anneal-wsd"
    return cfg


def ezpz_agpt_2b_flex_attn() -> FaultTolerantTrainer.Config:
    return agpt("2b_flex_attn", local_batch_size=2)


def ezpz_agpt_20b_flex_attn() -> FaultTolerantTrainer.Config:
    return agpt("20b_flex_attn")


def agpt_20b_flex_attn() -> FaultTolerantTrainer.Config:
    return agpt("20b_flex_attn")


def ezpz_agpt_7b() -> FaultTolerantTrainer.Config:
    return agpt(
        "7b",
        local_batch_size=2,
        seq_len=4096,
        hf_assets_path="./assets/hf/llama-2-7b-hf",
    )


def _load_json_overrides() -> dict[str, Any]:
    path = os.environ.get(TT_CONFIG_JSON_ENV, "").strip()
    if not path:
        raise ValueError(
            f"{TT_CONFIG_JSON_ENV} must point to a JSON file when using *_from_json configs."
        )

    with open(path, encoding="utf-8") as f:
        overrides = json.load(f)

    if not isinstance(overrides, dict):
        raise ValueError(
            f"Expected top-level JSON object in {path!r}, got {type(overrides).__name__}."
        )

    return overrides


def _apply_config_overrides(
    target: Any,
    overrides: dict[str, Any],
    path: str = "",
) -> None:
    if not path:
        # Legacy JSON launch files: ``training.gc_freq`` / ``training.gc_debug``
        # moved to the engine's ``garbage_collector`` config.
        training_overrides = overrides.get("training")
        if isinstance(training_overrides, dict):
            gc = overrides.setdefault("garbage_collector", {})
            if "gc_freq" in training_overrides:
                gc["gc_freq"] = training_overrides.pop("gc_freq")
            if "gc_debug" in training_overrides:
                gc["debug"] = training_overrides.pop("gc_debug")
            if not gc:
                overrides.pop("garbage_collector")

    for key, value in overrides.items():
        if not hasattr(target, key):
            raise KeyError(f"Unknown config field {key!r} at path {path or '<root>'}.")

        current_value = getattr(target, key)
        field_path = f"{path}.{key}" if path else key

        if key == "keep_latest_k" and value not in (0, None):
            raise ValueError(
                f"keep_latest_k={value!r} at path {field_path!r} would delete "
                "canonical chain checkpoints; use 0 (keep all)"
            )

        if isinstance(value, dict):
            if not is_dataclass(current_value):
                raise TypeError(
                    f"Expected dataclass at {field_path!r} for nested override, "
                    f"got {type(current_value).__name__}."
                )
            _apply_config_overrides(current_value, value, field_path)
            continue

        setattr(target, key, value)


def _config_from_json(flavor: str) -> FaultTolerantTrainer.Config:
    cfg = _base_config(flavor)
    _apply_config_overrides(cfg, _load_json_overrides())
    return cfg


def ezpz_agpt_debugmodel_from_json() -> FaultTolerantTrainer.Config:
    return _config_from_json("debugmodel")


def ezpz_agpt_2b_from_json() -> FaultTolerantTrainer.Config:
    return _config_from_json("2b")


def agpt_2b_50k_from_json() -> FaultTolerantTrainer.Config:
    cfg = agpt_2b_50k()
    _apply_config_overrides(cfg, _load_json_overrides())
    return cfg


def ezpz_agpt_7b_from_json() -> FaultTolerantTrainer.Config:
    return _config_from_json("7b")


def ezpz_agpt_8b_from_json() -> FaultTolerantTrainer.Config:
    return _config_from_json("8B")


def ezpz_agpt_blendcorpus_debugmodel() -> FaultTolerantTrainer.Config:
    cfg = _base_config("debugmodel")
    cfg.dataloader.dataset = "blendcorpus"
    if isinstance(cfg.tokenizer, EZPZTokenizer.Config):
        cfg.tokenizer.backend = "sptoken"
    return cfg


def ezpz_agpt_20b() -> FaultTolerantTrainer.Config:
    return agpt("20b")


def agpt_20b() -> FaultTolerantTrainer.Config:
    return agpt("20b")


def agpt_20b_depth48_probe() -> FaultTolerantTrainer.Config:
    """Diagnostic 20B-width model with 48 of the canonical 64 layers.

    This isolates the number of FSDP groups/backward collectives while keeping
    the 20B tensor dimensions, tokenizer, data path, and training policy intact.
    It is not checkpoint-compatible with the canonical 20B model.
    """
    import copy

    cfg = copy.deepcopy(agpt_20b())
    cfg.model.layers = cfg.model.layers[:48]
    return cfg


def agpt_20b_noac() -> FaultTolerantTrainer.Config:
    """agpt_20b with activation checkpointing OFF.

    Diagnostic for the vc_check/DeviceMesh assertion. The backend matrix
    (job 12473420) showed the failure correlates with whether
    model.parallelize() ran, not with the spmd backend:

                        TP=1                  TP=2
        partial         PASS (skipped)        vc_check (ran)
        full_dtensor    vc_check (ran)        vc_check (ran)

    AGENTS.md describes the bug as "compile + AC + TP". compile and
    parallelize are both confirmed necessary; AC is the untested leg and the
    one that decides the remedy. If AC is required, selective AC may dodge it
    (as it did for the MoE router recompute bug) and we keep compile AND TP.
    If not, the only lever is avoiding model.parallelize().
    """
    return agpt("20b", activation_checkpoint_mode="none")


def agpt_20b_selac() -> FaultTolerantTrainer.Config:
    """agpt_20b with selective AC instead of FullAC.

    The vc_check assertion needs all three of compile + AC + model.parallelize
    (job 12473421: AC=none does not fire it, no-compile does not fire it).
    Selective AC saves a chosen op set instead of recomputing whole blocks, so
    it may avoid whatever DeviceMesh-bearing value FullAC stashes -- the same
    move that fixed the MoE router recompute bug earlier today. If it works,
    we keep compile AND TP instead of surrendering one of them.
    """
    return agpt("20b", activation_checkpoint_mode="selective")


def agpt_20b_chunkedce() -> FaultTolerantTrainer.Config:
    """agpt_20b with ChunkedLossWrapper. See agpt_2b_chunkedce for rationale."""
    cfg = ezpz_agpt_20b()
    cfg.loss = ChunkedLossWrapper.Config(num_chunks=8)
    return cfg


def agpt_20b_real() -> FaultTolerantTrainer.Config:
    """agpt_20b with real-valued (cos_sin) RoPE. See agpt_2b_real."""
    return _set_rope_backend(ezpz_agpt_20b(), "cos_sin")


def ezpz_agpt_30b() -> FaultTolerantTrainer.Config:
    return agpt("30b")


def agpt_30b() -> FaultTolerantTrainer.Config:
    """The proposed next flagship. See docs/production/agpt/30b-exp/.

    28.1B params: dim=6144, 64 layers, 48 heads (head_dim 128), 8 KV heads,
    ffn 16384, gemma 256,128 vocab. Geometry is interpolated between 20B and
    80B -- the proposal fixes only dim=6144.
    """
    return agpt("30b")


def agpt_30b_real() -> FaultTolerantTrainer.Config:
    """agpt_30b with real-valued (cos_sin) RoPE. See agpt_2b_real."""
    return _set_rope_backend(ezpz_agpt_30b(), "cos_sin")


def agpt_30b_llama3tok() -> FaultTolerantTrainer.Config:
    """30B with the Llama-3 128k vocab -- see docs/production/agpt/30b-exp/.

    26.5B params vs 28.1B for the gemma-vocab variant. Halves the embedding
    (3.15B -> 1.58B) using a tokenizer we already vendor, and the proposal's
    own fertility table prefers Llama on code.

    The Llama-3 assets are set HERE rather than left to the caller. This
    function previously inherited the family default (gemma-7b, vocab 256,128)
    while its model declares vocab_size=128,256, which is an inconsistent
    config: the tokenizer can emit ids the embedding cannot index. Its
    docstring also told callers to pass ``--tokenizer.path``, which is not a
    real flag -- the field is top-level ``hf_assets_path`` (``--hf-assets-path``).
    Every run of this config had in fact died at argument parsing with
    "Unrecognized options: --tokenizer.path", which is why it never produced a
    single step (jobs 12473195, 12473200).
    """
    return agpt("30b_llama3tok", hf_assets_path="./assets/hf/Llama-3.1-8B")


def agpt_5b_olmo2tok() -> FaultTolerantTrainer.Config:
    """4.64B on OLMo-2's 100,352 vocab -- the low rung of the Aurora mid-ladder.

    The family jumped 2B (dim 2048) to 20B (dim 5120) with nothing native in
    between; dim 3072 is the only 2x gap in the ladder and this fills it.
    Geometry follows 20B/30B exactly: head_dim 128, GQA 8, ffn via
    compute_ffn_hidden_dim(multiple_of=1024).

    The tokenizer argument from exp07 is stronger at this size than at 30B.
    Embedding share against gemma's 256,128 vocab would be ~34% of the model
    here versus 11% at dim 6144; OLMo-2 brings it to ~14%. What it does NOT
    buy at this size is throughput -- exp07's "freed HBM converts into batch
    size" held because the 30B was pinned at 76.8% of a 64 GiB tile, and these
    sizes are far below that.

    NOT RUNNABLE ON AURORA AS WRITTEN. ./assets/hf/OLMo-2-1124-7B does not
    exist there -- verified 2026-09-17, every checkout has only gemma-7b,
    llama-2-7b-hf and DeepSeek variants, and a find across
    /flare/AuroraGPT/foremans returns nothing for OLMo-2. The 30B hit the same
    wall (see submit_lr_finder_30b_aurora.sh, which falls back to agpt_30b for
    exactly this). Staging the tokenizer is cheap -- it is a tokenizer, not a
    model -- but the Aurora corpus is ALSO gemma-tokenized
    (data_fused_gemma_eod), so running this there means either a retokenized
    corpus or an id mismatch that trains to a plausible loss and evaluates as
    gibberish. That is the Polaris 20B failure mode.

    LR is NOT calibrated. agpt() hands every size lr=8e-4 and the only guard
    in this file keys on the 80B flavor prefix, so nothing stops this config
    running at a value ~35x the 20B's production 2.28e-5. Run a finder first.
    """
    return agpt("5b_olmo2tok", hf_assets_path="./assets/hf/OLMo-2-1124-7B")


def agpt_10b_olmo2tok() -> FaultTolerantTrainer.Config:
    """9.48B on OLMo-2's 100,352 vocab -- the high rung of the mid-ladder.

    dim 4096, 48 layers, 32 heads, 8 kv. Sits at roughly half the 20B's
    non-embedding capacity, which makes the 5B/10B/20B/30B set a real scaling
    series on one tokenizer rather than four point designs.

    n_heads=32 is not divisible by 12, so unlike the 80B family this cannot do
    TP=12. Accepted deliberately: exp05 measured TP=4 costing 55% of
    throughput on this stack (340 -> 151 tps at 30B), so TP>2 is not a
    capability these sizes would spend. TP in {2, 4, 8} divides cleanly.

    Same two caveats as agpt_5b_olmo2tok: the OLMo-2 assets are absent from
    Aurora and the corpus there is gemma-tokenized, and the LR is
    uncalibrated and unguarded.

    One risk specific to this rung: the 30B campaign's thesis (README section
    1.3, exp06) is that a bigger model hides communication better -- more
    per-rank work per collective. A 10B has ~2.5x less compute per token than
    the 30B, moving back toward the regime where the 2B collapsed to 8.79% MFU
    at 512N. Its efficient range is probably 64-128N, which lands in Aurora's
    queue dead zone: nothing between 8 and 255 nodes runs longer than an hour.
    Unmeasured either way.
    """
    return agpt("10b_olmo2tok", hf_assets_path="./assets/hf/OLMo-2-1124-7B")


def agpt_30b_olmo2tok() -> FaultTolerantTrainer.Config:
    """30B with OLMo-2's 100,352 vocab -- see docs/production/agpt/30b-exp/.

    exp07's nine-tokenizer bake-off measured OLMo-2 tied with Llama-3.1 on
    fertility (225,749 vs 225,539 tok/MB on held-out olmo-mix-1124 text) while
    using a 22% smaller vocab. At dim=6144 that is 1.23B of embedding against
    Llama-3's 1.58B -- 0.34B freed for the same token cost, and exp05 showed
    freed HBM converts into batch size, the dominant throughput lever here.

    OLMo-2's tokenizer is also the only one tested that was fit on our own
    corpus family (dolma/olmo-mix) at production scale.

    26.2B params. Sets the OLMo-2 assets explicitly, as agpt_30b_llama3tok
    does, so the tokenizer and the embedding cannot disagree.
    """
    return agpt("30b_olmo2tok", hf_assets_path="./assets/hf/OLMo-2-1124-7B")


def agpt_20b_olmo2tok() -> FaultTolerantTrainer.Config:
    """~20B on OLMo-2's 100,352 vocab -- between the 10B and 30B v2 rungs.

    dim 5120, 64 layers, 40 heads (head_dim 128), 8 kv. Sits on the same
    tokenizer as the 5B/10B rungs, so 5B/10B/20B/30B is a scaling series on
    one vocab rather than four point designs. The geometry is the gemma-vocab
    "20B" with the tokenizer swapped; the two are NOT checkpoint-compatible.

    Fused QKV is a single [n_heads + 2*n_kv_heads, head_dim] = [56, 128] ->
    [7168, 5120] tensor sharded on dim 0, so TP must divide 7168 (i.e. divide
    56 heads of 128); TP=12 does not, and neither does 5. TP in {2, 4, 8}
    divides cleanly (TP=8 also shards the 8 KV heads evenly).

    The OLMo-2 tokenizer assets are staged on Sunspot (Linux, assets/hf under
    this repo's checkouts; used by the 2026-12-12 smoke job 12487691 at the
    dp12 flavor) but NOT on Aurora as of 2026-12-12; the Aurora corpus there is
    gemma-tokenized. Running this on Aurora requires staging
    assets/hf/OLMo-2-1124-7B there and an id-compatible corpus or an
    id mismatch that trains to a plausible loss and evaluates as gibberish.

    LR is NOT calibrated. agpt() hands every size lr=8e-4 and there is no
    guard for this flavor, so nothing stops this config running at a value
    far above the 20B's production 2.28e-5. Run a finder first.
    """
    return agpt("20b_olmo2tok", hf_assets_path="./assets/hf/OLMo-2-1124-7B")


def agpt_2b_olmo2tok() -> FaultTolerantTrainer.Config:
    """~1.35B on OLMo-2's 100,352 vocab -- the low rung of the OLMo-2 ladder.

    Same architecture as the gemma-vocab "2B" (dim 2048, 12 layers, 16 heads,
    4 KV heads, head_dim 128) with the vocab and rope_theta swapped to OLMo-2's
    (100,352 vocab, rope_theta=500000). The 1.99B -> 1.35B delta is the
    156k fewer embedding rows, not a smaller model.

    TP must divide n_kv_heads=4: TP in {1, 2, 4}.

    OLMo-2 assets are NOT staged on Aurora by default; they live in the v2
    production checkouts (e.g. torchtitan-v2-olmomix-e106d3aac/assets/hf/OLMo-2-1124-7B).
    The corpus is olmo-mix-1124. LR is NOT calibrated; the 2B gemma flavor
    trains around 2e-4, but the LR must come from a finder for this vocab.
    Not checkpoint-compatible with "2B".
    """
    return agpt("2b_olmo2tok", hf_assets_path="./assets/hf/OLMo-2-1124-7B")


def agpt_2b_olmo2tok_dp12() -> FaultTolerantTrainer.Config:
    """~1.39B on OLMo-2's vocab with an 11,520-wide FFN for 24-way FSDP.

    Same as agpt_2b_olmo2tok but hidden_dim=11520 (+512 over the canonical
    11008) because 11008 is not divisible by 24 and breaks 24-way FSDP on
    2x12-tile nodes (w13 [2, F, D] sharded on dim 1). Mirrors the
    8448/11520/14592 bumps on the 5B/10B/20B dp12 rungs. Intentionally
    checkpoint-incompatible with agpt_2b_olmo2tok.
    """
    return agpt("2b_olmo2tok_dp12", hf_assets_path="./assets/hf/OLMo-2-1124-7B")


def agpt_20b_olmo2tok_dp12() -> FaultTolerantTrainer.Config:
    """~20B with a 14,592-wide FFN for node-local dp_shard=12.

    Same dim 5120 / 64 layers / 40 heads / 8 kv as agpt_20b_olmo2tok, but
    hidden_dim is hardcoded to 14592 (+256 over the canonical
    compute_ffn_hidden_dim(5120, multiple_of=1024) = 14336) because 14336 is
    not divisible by 24 and breaks 24-way FSDP on 2x12-tile nodes (w13
    [2, F, D] sharded on dim 1). Mirrors the 8448/11520 bumps on the 5B/10B
    dp12 rungs. Intentionally checkpoint-incompatible with agpt_20b_olmo2tok.

    Same caveats as agpt_20b_olmo2tok: OLMo-2 tokenizer assets must be
    staged before this can run, and the LR is uncalibrated -- run a finder
    first.
    """
    return agpt("20b_olmo2tok_dp12", hf_assets_path="./assets/hf/OLMo-2-1124-7B")


def agpt_30b_olmo2tok_dp12() -> FaultTolerantTrainer.Config:
    """Fresh 30B variant whose 16,128-wide FFN supports node-local dp_shard=12.

    This is intentionally checkpoint-incompatible with canonical 30B_olmo2tok;
    it exists to test whether node-local HSDP outweighs the 1.56% FFN reduction.
    """
    return agpt("30b_olmo2tok_dp12", hf_assets_path="./assets/hf/OLMo-2-1124-7B")


# Local fineweb-edu shards for the optimizer comparison. The 80th upstream sync
# (#4088) deleted HuggingFaceTextDataLoader, so `dataset="fineweb_edu_local"` on
# a BlendCorpusDataLoader.Config now raises -- the replacement is a Grain
# dataset graph, not a renamed class.
#
# WHERE. The same 140-shard sample (267 GB) is staged on both ALCF systems:
# Sunspot: /lus/tegu/projects/datasets/datasets/fineweb-edu-100BT/sample/100BT
# Aurora:  /flare/AuroraGPT/datasets/fineweb-edu/sample/100BT
# AGPT_FINEWEB_EDU_DIR selects between them (default: the Sunspot path).
#
# HOW MANY SHARDS. Each parquet holds ~726k rows / ~0.757B tokens, so the full
# 140 files are ~106B tokens. HuggingFaceRandomAccessSource materializes what
# it is given (streaming=False); the default 16 shards (~12.1B tokens) is
# deliberate: it covers the 10B-per-arm budget without materializing 267 GB.
# Raising AGPT_FINEWEB_NUM_SHARDS trades more input memory for a bigger corpus
# and must not exceed the shard count in the directory.
# Sorted + sliced, never sampled, so every arm reads byte-identical input.
_FINEWEB_EDU_DIR = os.environ.get(
    "AGPT_FINEWEB_EDU_DIR",
    "/lus/tegu/projects/datasets/datasets/fineweb-edu-100BT/sample/100BT",
)
_FINEWEB_EDU_NUM_SHARDS_RAW = os.environ.get("AGPT_FINEWEB_NUM_SHARDS", "16")
try:
    _FINEWEB_EDU_NUM_SHARDS = int(_FINEWEB_EDU_NUM_SHARDS_RAW)
except ValueError as exc:
    raise ValueError(
        f"AGPT_FINEWEB_NUM_SHARDS must be an integer, "
        f"got {_FINEWEB_EDU_NUM_SHARDS_RAW!r}"
    ) from exc
if _FINEWEB_EDU_NUM_SHARDS < 1:
    raise ValueError(
        f"AGPT_FINEWEB_NUM_SHARDS must be >= 1, got {_FINEWEB_EDU_NUM_SHARDS}"
    )


def _fineweb_edu_shards() -> list[str]:
    """The exact shard list every comparison arm reads.

    Sorted so the selection is deterministic across arms and across reruns:
    two arms trained on different shards would not be comparable, and that
    difference would be invisible in the loss curve.
    """
    import glob

    files = sorted(glob.glob(f"{_FINEWEB_EDU_DIR}/*.parquet"))
    if len(files) < _FINEWEB_EDU_NUM_SHARDS:
        raise ValueError(
            f"expected >= {_FINEWEB_EDU_NUM_SHARDS} parquet shards in "
            f"{_FINEWEB_EDU_DIR}, found {len(files)}"
        )
    return files[:_FINEWEB_EDU_NUM_SHARDS]


def _use_fineweb_edu(cfg: FaultTolerantTrainer.Config) -> FaultTolerantTrainer.Config:
    """Point a config at the LOCAL fineweb-edu parquet shards via Grain.

    agpt() defaults dataset_path to data-lists/<machine>/books.txt, which on
    Sunspot is THREE shards totalling ~11 GB -- about 5.8B tokens. A 10B-token
    comparison arm would therefore loop that corpus 1.7x, and repeated data
    bends the loss curve in ways that need not be the same for every optimizer.
    That is precisely the confound a fixed-batch optimizer comparison exists to
    exclude, so the arms read a corpus larger than their budget instead.

    books.txt is also the ONLY blendcorpus list that resolves on Sunspot -- every
    other list under data-lists/sunspot/ points at /gila, which is not mounted
    here. So there is no "use blendcorpus with a bigger corpus" option; reading
    real data at this scale requires the Grain path.

    Streaming allenai/olmo-mix-1124 from the hub was the other candidate and is
    rejected: it 429-storms at this rank count (datasets.py module docstring
    documents the failure at 384 ranks; these arms run 192), and the on-disk
    olmo-mix cache holds only the wiki slice (6.1 GB), smaller AND narrower than
    the books list it would replace.

    ConcatThenSplitPackingConfig matches how the blendcorpus path feeds the
    model: documents concatenated and split at max_context_length, so every
    sequence is full rather than padded, and tokens-per-step means what the
    batch arithmetic assumes.
    """
    cfg.dataloader = GrainDataLoader.Config(
        dataset=ConcatThenSplitPackingConfig(
            dataset=SingleDatasetConfig(
                source=HuggingFaceRandomAccessSource.Config(
                    path="parquet",
                    split="train",
                    load_dataset_kwargs={"data_files": _fineweb_edu_shards()},
                ),
                processor=TextProcessor.Config(),
                post_filters=(lambda sample: sample is not None,),
            )
        )
    )
    return cfg


def _use_hf_streaming(
    cfg: FaultTolerantTrainer.Config,
    *,
    path: str,
    name: str | None = None,
    split: str = "train",
    load_dataset_kwargs: dict | None = None,
) -> FaultTolerantTrainer.Config:
    """Read an arbitrary Hugging Face dataset by STREAMING it.

    Same object graph as :func:`_use_fineweb_edu` -- ConcatThenSplitPacking
    over a SingleDatasetConfig -- but sourced from
    HuggingFaceStreamingSource instead of local parquet shards, so it needs
    no preprocessed corpus on disk.

    This exists so the model/dataloader path can be exercised on a machine
    that has GPUs but none of our pretokenized data (Perlmutter, a laptop,
    CI). It deliberately does NOT go through the ezpz BlendCorpus wrapper,
    which raises NotImplementedError for every dataset except
    "blendcorpus" after the 80th sync deleted the HF delegate -- the
    replacement is exactly this Grain object graph.

    Not for production runs BY REPO ID: streaming throughput is network-bound
    and the shard order is not the deterministic, sorted selection the
    comparison arms rely on.

    ``load_dataset_kwargs`` is the escape hatch that makes this usable at
    scale. Loading by repo id calls the hub once PER RANK to resolve dataset
    metadata, and at 384 ranks that is a 429 storm: workers crash, rank 0 then
    dies at the barrier (jobs 12471848/51/53, zero steps). Offline env vars do
    not help -- huggingface_hub reads them into module constants at import
    time, so a runtime HF_HUB_OFFLINE is ignored and a PBS-top one turns the
    repo-id resolve into OfflineModeIsEnabled instead.

    The fix is to precache once from a login node and then load LOCAL parquet,
    which makes zero hub calls and works at any rank count::

        _use_hf_streaming(
            cfg,
            path="parquet",
            load_dataset_kwargs={"data_dir": "<snapshot>/data/<subset>"},
        )

    Verified end-to-end at 32N for open-web-math. The rule that fell out of
    that debugging: at 100+ ranks never load an HF dataset by repo id, whether
    streaming or offline.
    """
    cfg.dataloader = GrainDataLoader.Config(
        dataset=ConcatThenSplitPackingConfig(
            dataset=SingleDatasetConfig(
                source=HuggingFaceStreamingSource.Config(
                    path=path,
                    name=name,
                    split=split,
                    load_dataset_kwargs=load_dataset_kwargs or {},
                ),
                processor=TextProcessor.Config(),
                post_filters=(lambda sample: sample is not None,),
            )
        )
    )
    return cfg


def agpt_2b_real_stream_c4() -> FaultTolerantTrainer.Config:
    """agpt_2b_real reading streamed C4 -- an integration smoke config.

    Purpose is to exercise the full dataloader -> model -> attention path
    (the #4121 token-unit flags and the [B, L*N, H] attention unflatten) on
    hardware that has no local corpus. Loss values are not meaningful; the
    question is whether real batches flow and the shapes are right.
    """
    cfg = agpt("2b_real")
    # wikitext rather than C4: it is small enough to pre-cache on a login
    # node, which matters because NERSC COMPUTE nodes have no egress -- a
    # live hub call there dies with errno 524 / "not cached in None".
    return _use_hf_streaming(
        cfg, path="Salesforce/wikitext", name="wikitext-103-raw-v1"
    )


# Where precache_hf_dataset.py lands an olmo-mix snapshot on Aurora. $HOME
# rather than /flare: flare was 92% full on 2026-09-17 while $HOME had 12P at
# 5%, and an existing 2.0T HF cache already lives there.
_OLMO_MIX_CACHE = (
    "/home/foremans/.cache/huggingface/hub/"
    "datasets--allenai--olmo-mix-1124/snapshots"
)


def _olmo_mix_subset_dir(subset: str) -> str:
    """Local parquet dir for one olmo-mix subset, resolved at call time.

    The snapshot hash is not hardcoded -- precaching again changes it. Resolve
    the single snapshot dir under the cache instead, and fail loudly if the
    subset is not there, because the alternative is a config that silently
    falls back to a hub call and 429s at rank count.
    """
    import glob
    import os

    hits = sorted(glob.glob(os.path.join(_OLMO_MIX_CACHE, "*", "data", subset)))
    if not hits:
        raise FileNotFoundError(
            f"olmo-mix subset {subset!r} is not precached under "
            f"{_OLMO_MIX_CACHE}. Run scripts/precache_hf_dataset.py first; "
            "loading by repo id instead will 429 at production rank counts."
        )
    return hits[-1]


def agpt_5b_olmo2tok_smoke() -> FaultTolerantTrainer.Config:
    """4.64B on precached olmo-mix, for the 2N smoke and the LR finder.

    Reads LOCAL parquet through the Grain path, so TextProcessor tokenizes
    each sample with OLMo-2 as it streams. That is what makes this runnable on
    Aurora at all: the on-disk blendcorpus there is gemma-tokenized
    (data_fused_gemma_eod), and pointing an OLMo-2-vocab model at gemma ids
    trains to a plausible loss and evaluates as gibberish -- the Polaris 20B
    failure. Tokenizing raw text inline sidesteps retokenizing a corpus.

    Uses the "wiki" subset: 6.0 GB and 2 files, the cheapest thing to precache
    that is still real prose. olmo-mix as a whole is 6.97 TB, but 6.72 TB of
    that is dclm -- everything else together is 243 GB, and a finder run of a
    few hundred steps does not need the long tail.

    NOT a production data config. The subset is narrow and the mixture is not
    the production blend; this exists to get a loss curve and an LR, not a
    model.
    """
    cfg = agpt("5b_olmo2tok", hf_assets_path="./assets/hf/OLMo-2-1124-7B")
    return _use_hf_streaming(
        cfg,
        # "json", not "parquet": olmo-mix ships .json.gz, and the json
        # packaged builder decompresses transparently. Verified on Aurora
        # against the precached wiki subset -- zero hub calls, first sample
        # carries a 2,786-char "text" field.
        path="json",
        load_dataset_kwargs={"data_dir": _olmo_mix_subset_dir("wiki")},
    )


def agpt_10b_olmo2tok_smoke() -> FaultTolerantTrainer.Config:
    """9.48B twin of agpt_5b_olmo2tok_smoke -- same data path, same caveats."""
    cfg = agpt("10b_olmo2tok", hf_assets_path="./assets/hf/OLMo-2-1124-7B")
    return _use_hf_streaming(
        cfg,
        # "json", not "parquet": olmo-mix ships .json.gz, and the json
        # packaged builder decompresses transparently. Verified on Aurora
        # against the precached wiki subset -- zero hub calls, first sample
        # carries a 2,786-char "text" field.
        path="json",
        load_dataset_kwargs={"data_dir": _olmo_mix_subset_dir("wiki")},
    )


# ---------------------------------------------------------------------------
# agpt-v2 @ 4K seqlen, olmo3 tokenizer, dynamic streaming Grain + HF datasets
# on Aurora. These ARE the "new {4,10,30}B" models the user asked to smoke
# test: same 5B/10B/30B olmo2tok geometries (4.64B / 9.48B / 26.2B) at
# seq_len=4096 with the OLMo-3 tokenizer (byte-identical to OLMo-2-1124-7B;
# OLMo-3 renames the tokenizer without changing a byte) and the dynamic
# streaming GrainDataLoader + HuggingFaceStreamingSource dataloader that
# avoids the pre-tokenized blendcorpus (gemma-tokenized, wrong vocab).
# Uses the precached olmo-mix-1124 wiki subset local parquet via the same
# _olmo_mix_subset_dir("wiki") path as the 8K smokes -- the only data that
# is actually present on Aurora (verified: 2 files, ~12 GB compressed,
# ~2.7k char mean text length).
# ---------------------------------------------------------------------------


def _agpt_v2_4k(
    flavor: str,
    *,
    hf_assets_path: str = "./assets/hf/OLMo-2-1124-7B",
) -> FaultTolerantTrainer.Config:
    """agpt-v2 helper: flavor at 4K seqlen with streaming Grain+HF dataloader.

    Pins seq_len=4096 on both the model and the dataloader's packing length
    so that every packed sequence is exactly one 4K row. Uses the standard
    agpt() factory (which sets max_context_length and
    num_tokens_per_microbatch consistently from seq_len) rather than
    patching those fields after the fact.
    """
    cfg = agpt(
        flavor,
        hf_assets_path=hf_assets_path,
        seq_len=4096,
        activation_checkpoint_mode="none",
    )
    # 2026-11-05: aurora_frameworks-2026.1.0 ships a torch_remat that is
    # incompatible with the installed torch (missing
    # torch._C._set_storage_data_ptr_access_error_msg, and the
    # torchtitan 0.2.2 -> torch_remat preserve_rng_state mismatch). The
    # FSDP divisibility fix (dp12 hidden dims) is valid, but cannot be
    # validated until remat is bypassed. Restore Full/default once
    # frameworks pins a compatible torch_remat. See job 9043941 traceback.
    return _use_hf_streaming(
        cfg,
        path="json",
        load_dataset_kwargs={"data_dir": _olmo_mix_subset_dir("wiki")},
    )


def agpt_v2_4b_4k() -> FaultTolerantTrainer.Config:
    """4.64B (5B_olmo2tok geometry) at 4K seqlen, OLMo-3 tokenizer, streaming.

    Uses the dp12 hidden width (8448 vs 8192) so FSDP can even-shard w13
    [2, F, D] on dim 1 at 24-way (2N Aurora/Sunspot debug, 12 tiles/node).
    """

    return _agpt_v2_4k("5b_olmo2tok_dp12")


def agpt_v2_10b_4k() -> FaultTolerantTrainer.Config:
    """9.48B (10B_olmo2tok geometry) at 4K seqlen, OLMo-3 tokenizer, streaming.

    dp12 hidden 11520 vs 11264 for the same FSDP reason.
    """

    return _agpt_v2_4k("10b_olmo2tok_dp12")


def agpt_v2_30b_4k() -> FaultTolerantTrainer.Config:
    """26.2B (30B_olmo2tok geometry) at 4K seqlen, OLMo-3 tokenizer, streaming.

    Already divisible via the existing 30B_olmo2tok_dp12 alias (16128 % 24 == 0).
    """

    return _agpt_v2_4k("30b_olmo2tok_dp12")


def agpt_v2_2b_4k() -> FaultTolerantTrainer.Config:
    """~1.39B (2B_olmo2tok geometry) at 4K seqlen, OLMo-3 tokenizer, streaming.

    dp12 hidden 11520 (vs 11008 canonical) so FSDP can even-shard w13
    [2, F, D] on dim 1 at 24-way (2N Aurora/Sunspot debug, 12 tiles/node).
    LR is uncalibrated -- run a finder before any real run. Not checkpoint-
    compatible with the gemma-vocab "2B".
    """

    return _agpt_v2_4k("2b_olmo2tok_dp12")


def agpt_v2_20b_4k() -> FaultTolerantTrainer.Config:
    """~20B (20B_olmo2tok geometry) at 4K seqlen, OLMo-3 tokenizer, streaming.

    dp12 hidden 14592 (vs 14336 canonical) so FSDP can even-shard w13
    [2, F, D] on dim 1 at 24-way (2N Aurora/Sunspot debug, 12 tiles/node).
    LR is uncalibrated -- run a finder before any real run.
    """

    return _agpt_v2_4k("20b_olmo2tok_dp12")


def _olmo_mix_raw_files() -> list[str]:
    """Raw olmo-mix-1124 JSON shards listed in ``$AGPT_V2_DATA_MANIFEST``.

    One absolute path per line. The manifest, not a glob, fixes the file set
    and its order, so every rank and every restart sees identical shards.
    HF ``split_dataset_by_node`` assigns whole files to DP ranks only when
    the file count is divisible by the DP world size; otherwise every rank
    reads the whole stream and keeps 1/N of it. The manifest builder
    (``scripts/build_olmo_mix_manifest.py``) sizes the list for that.
    Rank ``r`` reads files ``r, r + N, ...``, so the whole job reads one
    contiguous block of the manifest at a time. Use a shuffled manifest; a
    sorted one feeds the subsets in path order, as a curriculum.
    """
    manifest = os.environ.get("AGPT_V2_DATA_MANIFEST", "")
    if not manifest:
        raise ValueError(
            "AGPT_V2_DATA_MANIFEST must name a raw olmo-mix file manifest. "
            "Build one with "
            "torchtitan/experiments/ezpz/scripts/build_olmo_mix_manifest.py "
            "--dp <DP world size> --out <path> (the file list must be "
            "divisible by the DP size; the script takes the largest multiple "
            "it can). Point AGPT_V2_DATA_MANIFEST at the result."
        )
    files = [line.strip() for line in Path(manifest).read_text().splitlines()]
    files = [f for f in files if f]
    if not files:
        raise ValueError(
            f"empty data manifest: {manifest}. Rebuild it with "
            "torchtitan/experiments/ezpz/scripts/build_olmo_mix_manifest.py "
            "--dp <DP world size> --out <path>."
        )
    return files


# Union of the top-level JSON columns across the olmo-mix-1124 subsets in the
# manifest. The subsets disagree (Dolma-style added/attributes/doc, DCLM
# url/warcinfo/fasttext scores, pes2o/wiki source/version), and their nested
# `metadata` structs differ, so the HF JSON builder cannot merge them from
# inferred schemas (job 9055219: "Couldn't cast array of type struct<author,
# ...> to {arxiv_id, ...}"). Declaring every column as a string makes the
# builder add missing columns as null, serialize nested structs to JSON text
# and stringify numbers, so every shard casts identically. Only `text` is
# consumed (TextProcessor).
_OLMO_MIX_RAW_COLUMNS = (
    "added",
    "attributes",
    "bff_contained_ngram_count_before_dedupe",
    "created",
    "doc",
    "fasttext_openhermes_reddit_eli5_vs_rw_v2_bigram_200k_train_prob",
    "id",
    "language_id_whole_page_fasttext",
    "metadata",
    "previous_word_count",
    "source",
    "text",
    "url",
    "version",
    "warcinfo",
)


def _olmo_mix_raw_features():
    import datasets

    return datasets.Features(
        {name: datasets.Value("string") for name in _OLMO_MIX_RAW_COLUMNS}
    )


def _agpt_v2_4k_olmo_mix(flavor: str) -> FaultTolerantTrainer.Config:
    """``_agpt_v2_4k`` geometry streaming the full raw olmo-mix-1124 corpus.

    Text is tokenized on the fly with the OLMo-3 (== OLMo-2-1124) tokenizer
    by the Grain ``TextProcessor``; no pre-tokenized corpus is involved.
    """
    cfg = agpt(
        flavor,
        hf_assets_path="./assets/hf/OLMo-2-1124-7B",
        seq_len=4096,
        activation_checkpoint_mode="none",
    )
    return _use_hf_streaming(
        cfg,
        path="json",
        load_dataset_kwargs={
            "data_files": _olmo_mix_raw_files(),
            "features": _olmo_mix_raw_features(),
        },
    )


def agpt_v2_4b_4k_olmo_mix() -> FaultTolerantTrainer.Config:
    """4.64B at 4K seqlen on the full raw olmo-mix-1124 (umbrella seat)."""

    return _agpt_v2_4k_olmo_mix("5b_olmo2tok_dp12")


def agpt_v2_10b_4k_olmo_mix() -> FaultTolerantTrainer.Config:
    """9.48B at 4K seqlen on the full raw olmo-mix-1124 (umbrella seat)."""

    return _agpt_v2_4k_olmo_mix("10b_olmo2tok_dp12")


def agpt_v2_2b_4k_olmo_mix() -> FaultTolerantTrainer.Config:
    """~1.39B at 4K seqlen on the full raw olmo-mix-1124 (umbrella seat).

    11520-wide FFN (dp12) for 24-way FSDP on 2x12-tile nodes. LR is
    uncalibrated -- run a finder before any real run. Not checkpoint-
    compatible with the gemma-vocab "2B".
    """

    return _agpt_v2_4k_olmo_mix("2b_olmo2tok_dp12")


def agpt_v2_20b_4k_olmo_mix() -> FaultTolerantTrainer.Config:
    """~20B at 4K seqlen on the full raw olmo-mix-1124 (umbrella seat).

    14592-wide FFN (dp12) for 24-way FSDP on 2x12-tile nodes. LR is
    uncalibrated -- run a finder before any real run. Not checkpoint-
    compatible with the gemma-vocab "20B".

    Unlike its 2B/4B/10B siblings this config turns full activation
    rematerialization on by default: at 4K context it does not fit in 64 GiB
    with AC off (job 9204832, 19x UR_RESULT_ERROR_OUT_OF_RESOURCES in the
    FSDP reduce-scatter), and it trains at ~36.8 GiB reserved with AC on
    (job 9205473, rc=0).
    """

    cfg = _agpt_v2_4k_olmo_mix("20b_olmo2tok_dp12")
    # This config does not fit a 64 GiB tile without rematerialization:
    # job 9204832 (2N/dp_shard=12, gbs=6144, seq 4096) died in the FSDP
    # reduce-scatter with 19x UR_RESULT_ERROR_OUT_OF_RESOURCES; the same shape with
    # `activation-checkpoint:full` (job 9205473) ran 6 steps rc=0 at 36.8 GiB.
    cfg.activation_remat = FullActivationRematConfig()
    return cfg


# Optimizer-comparison arms for the OLMo-2 ladder.
#
# One factory instead of 12 near-identical functions. The LRs are deliberately
# NOT defaults here: each must come from that (size, optimizer) pair's own
# sweep at GBS=6144. For Mano alone the suggestion spans 4.79e-03 (2B) to
# ~3e-06 (80B at GBS=6144), so a borrowed number is not an approximation, it
# is a different experiment. Passing lr explicitly at the call site keeps the
# provenance visible in the config that ran.
_LADDER_OPTIMIZER_FACTORIES = {
    "adamw": default_adamw,
    "mano": default_mano,
    "muon": default_muon,
    "sophiag": default_sophiag,
}


def agpt_olmo2tok_arm(
    size: str,
    optimizer: str,
    *,
    lr: float,
    decay: bool = False,
) -> FaultTolerantTrainer.Config:
    """One optimizer-comparison arm on the OLMo-2 ladder.

    `size` is "5b" / "10b" / "30b"; `optimizer` keys
    _LADDER_OPTIMIZER_FACTORIES; `lr` is that pair's measured suggestion at
    GBS=6144 and has no default on purpose.

    `decay=False` reproduces the 30B campaign's constant-LR protocol, which is
    what makes the two comparable. `decay=True` is the open question that
    campaign named and did not answer: the documented prior is "Mano/Muon win
    short runs, AdamW wins in the cosine decay phase", so a constant-LR result
    showing Mano ahead is CONSISTENT with that prior rather than a refutation
    of it. Only the decay arms can distinguish the two.

    Reads the same precached olmo-mix wiki subset as the smoke configs: the
    on-disk blendcorpus on Aurora is gemma-tokenized, and pointing an
    OLMo-2-vocab model at gemma ids trains to a plausible loss and evaluates
    as gibberish.
    """
    if optimizer not in _LADDER_OPTIMIZER_FACTORIES:
        raise ValueError(
            f"unknown optimizer {optimizer!r}; "
            f"expected one of {sorted(_LADDER_OPTIMIZER_FACTORIES)}"
        )
    if not lr > 0:
        raise ValueError(f"lr must be positive, got {lr!r}")

    cfg = agpt(f"{size}_olmo2tok", hf_assets_path="./assets/hf/OLMo-2-1124-7B")
    cfg.optim.optimizer = _LADDER_OPTIMIZER_FACTORIES[optimizer](lr=lr)
    if not decay:
        # Constant after warmup, via the DECAY_RATIO=0 precedent the anneal
        # arms use: decay_ratio=0.0 makes the decay phase zero steps, and
        # min_lr_factor=1.0 pins the floor at full LR so any multiplier that
        # did get computed is a no-op. ("constant" is not a decay_type; the
        # valid values here are the linear/cosine family.)
        #
        # warmup_steps=20 matches the 30B campaign's protocol exactly, which
        # is what makes these arms comparable to it. Note torchtitan clamps
        # warmup_steps to total_steps and only WARNS, so a very short arm
        # silently becomes all-warmup -- the submit script keeps steps far
        # above 20.
        cfg.optim.lr_scheduler.warmup_steps = 20
        cfg.optim.lr_scheduler.decay_ratio = 0.0
        cfg.optim.lr_scheduler.decay_type = "linear"
        cfg.optim.lr_scheduler.min_lr_factor = 1.0
    return _use_hf_streaming(
        cfg,
        path="json",
        load_dataset_kwargs={"data_dir": _olmo_mix_subset_dir("wiki")},
    )


def agpt_30b_olmo2tok_smoke() -> FaultTolerantTrainer.Config:
    """26.2B twin of agpt_5b_olmo2tok_smoke -- same data path, same caveats.

    Completes the {5, 10, 30}B ladder on one data path so the three LR finders
    differ only in geometry. submit_lr_finder_30b_aurora.sh calibrates the
    GEMMA 30B (agpt_30b, 256k vocab, 28.1B) instead, because the OLMo-2 assets
    were absent from Aurora when it was written; they are staged now, and that
    script's own CONFIG note says to re-run against this geometry once they
    are. The vocab difference is not cosmetic -- it moves 1.9B parameters
    between the embedding/head and the body, which is exactly the part of the
    model an LR has to suit.
    """
    cfg = agpt("30b_olmo2tok", hf_assets_path="./assets/hf/OLMo-2-1124-7B")
    return _use_hf_streaming(
        cfg,
        # "json", not "parquet": olmo-mix ships .json.gz, and the json
        # packaged builder decompresses transparently. Verified on Aurora
        # against the precached wiki subset -- zero hub calls, first sample
        # carries a 2,786-char "text" field.
        path="json",
        load_dataset_kwargs={"data_dir": _olmo_mix_subset_dir("wiki")},
    )


def agpt_30b_olmo2tok_dp12_smoke() -> FaultTolerantTrainer.Config:
    """Node-local dp_shard=12 experiment with a 16,128-wide FFN.

    Uses the same OLMo-2 streaming data path as the canonical 30B smoke, but is
    a fresh architecture and cannot resume canonical 30B checkpoints.
    """
    cfg = agpt("30b_olmo2tok_dp12", hf_assets_path="./assets/hf/OLMo-2-1124-7B")
    return _use_hf_streaming(
        cfg,
        path="json",
        load_dataset_kwargs={"data_dir": _olmo_mix_subset_dir("wiki")},
    )


def agpt_30b_olmo2tok_optcmp_adamw() -> FaultTolerantTrainer.Config:
    """AdamW arm of the fixed-batch optimizer comparison, on fineweb-edu.

    Same model and data as the mano/sophiag arms; only the optimizer differs.
    See docs/experiments/optimizer-comparison/README.md.
    """
    cfg = agpt("30b_olmo2tok", hf_assets_path="./assets/hf/OLMo-2-1124-7B")
    return _use_fineweb_edu(cfg)


def agpt_30b_olmo2tok_mano() -> FaultTolerantTrainer.Config:
    """agpt_30b_olmo2tok with the Mano optimizer instead of AdamW.

    Mano is manifold-normalized; the 2B competition configs
    (competition/configs.py) run it at lr=3e-4, the same peak the 30B AdamW
    baseline uses, so the LR is held constant across the two and the optimizer
    is the only variable.

    NOT a resume target. Mano's optimizer state has a different shape from
    AdamW's, so this cannot load an agpt-30b-olmo2tok-converge checkpoint --
    it is a fresh run with its own checkpoint folder, and comparisons against
    the AdamW baseline are per-token, not per-wallclock.
    """
    cfg = agpt("30b_olmo2tok", hf_assets_path="./assets/hf/OLMo-2-1124-7B")
    cfg.optim.optimizer = default_mano(lr=3.0e-4)
    return _use_fineweb_edu(cfg)


def agpt_30b_olmo2tok_sophiag() -> FaultTolerantTrainer.Config:
    """agpt_30b_olmo2tok with the SophiaG optimizer instead of AdamW.

    Third arm of the fixed-batch optimizer comparison (AdamW / Mano / SophiaG,
    all at GBS=960). SophiaG is a second-order method: it estimates a diagonal
    Hessian and clips the per-coordinate update at rho, so its useful LR range
    does not have to resemble either first-order optimizer's.

    The lr here is a PLACEHOLDER. Do not trust it -- the comparison runs pass
    --optimizer.lr explicitly from the LR-finder result measured at THIS batch
    size. Batch dependence is not a small effect for these optimizers: the 2B
    finder put Mano at 4.79e-03 while the 80B at GBS=6144 wanted ~3e-6, three
    orders of magnitude apart, so an inherited LR says nothing.

    SophiaG has form here: the 2026-07-03 80B run NaN'd at step 14 and burned
    ~12h. That is what --nan-abort-consecutive and the finder's blow-up
    detection are for; expect this arm to be the one that finds the ceiling.

    NOT a resume target for an AdamW or Mano checkpoint -- the optimizer state
    shapes differ. Fresh run, own checkpoint folder, per-token comparisons.
    """
    cfg = agpt("30b_olmo2tok", hf_assets_path="./assets/hf/OLMo-2-1124-7B")
    cfg.optim.optimizer = default_sophiag(lr=3.0e-4)
    return _use_fineweb_edu(cfg)


def agpt_30b_olmo2tok_muon() -> FaultTolerantTrainer.Config:
    """agpt_30b_olmo2tok with the Muon optimizer instead of AdamW.

    Fourth arm of the fixed-batch optimizer comparison (AdamW / Mano /
    SophiaG all ran at GBS=960). Muon won the 2B competition
    (competition/README.md: agpt2b-n2-1000steps, 3.557) and has never been
    run at 30B.

    The lr here is a PLACEHOLDER, as it was for the mano and sophiag arms.
    Do not trust it: the comparison runs pass --optimizer.lr explicitly from
    an LR-finder result measured at THIS batch size. The 2B competition value
    was 2.4e-3, and the three measured 30B/GBS=960 suggestions all landed near
    3-6e-05, so the inherited constant is roughly 40-80x too high.

    MUON PARTITIONS BY SHAPE, NOT BY NAME. optimizer/muon.py:85-89 gates on
    ``p.ndim == 2 and max(p.shape) <= 10000``; everything else silently falls
    through to an internal AdamW branch. Measured on this exact config, only
    21.5% of the 26.2B parameters are on the Muon path:

      MUON  : 256 tensors,  5.637B  -- every attention projection, x64 layers:
                                       wq/wo (6144,6144), wk/wv (1024,6144)
      AdamW : 323 tensors, 20.561B  -- w1/w2/w3 (16384 > 10000), tok_embeddings
                                       and lm_head (100352 > 10000), and all
                                       129 rank-1 norm weights

    So this arm is a Muon/AdamW hybrid, not a Muon run: attention runs on Muon,
    the FFN and embeddings on AdamW. That boundary is a coincidence of
    dim=6144 and hidden_dim=16384 straddling the hardcoded 10000, not a
    designed split -- at a flavor with dim > 10000 the attention projections
    would fall through too and this would be a pure-AdamW run wearing a Muon
    label. Recorded so the comparison against the other three arms is read
    correctly.

    For the Muon-path tensors the LR is then rescaled by
    ``0.2 * sqrt(max(A, B))`` (muon.py:130-139). All four Muon shapes here have
    max dim 6144, so the factor is a UNIFORM 15.677x -- the effective LR on
    every Muon tensor is 15.677x the number the finder reports, while the
    AdamW-path majority sees the base LR unscaled.

    NOT a resume target for an AdamW, Mano, or SophiaG checkpoint -- the
    optimizer state shapes differ. Fresh run, own checkpoint folder,
    per-token comparisons.
    """
    cfg = agpt("30b_olmo2tok", hf_assets_path="./assets/hf/OLMo-2-1124-7B")
    cfg.optim.optimizer = default_muon(lr=3.0e-4)
    return _use_fineweb_edu(cfg)


def agpt_30b_olmo2tok_muon_norescale() -> FaultTolerantTrainer.Config:
    """agpt_30b_olmo2tok_muon with Muon's 15.677x LR rescale DISABLED.

    Exists to answer one question the first Muon sweep raised and could not
    settle. That sweep suggested a base LR of 5.68e-04 -- 18.6x AdamW's and
    10.1x Mano's -- but only 21.5% of parameters are on the Muon path, and
    only those get the 0.2*sqrt(max(A,B)) = 15.677x rescale. The other 78.5%
    (w1/w2/w3, embeddings, lm_head, norms) run on an internal AdamW branch at
    the base LR unscaled.

    So the reported base could mean either of two things and the first sweep
    cannot tell them apart:

      (a) Muon genuinely wants a high base, and the 8.90e-03 effective rate on
          its own tensors is what it is asking for; or
      (b) the AdamW-path MAJORITY is anchoring the curve, and 5.68e-04 mostly
          describes what those parameters tolerate -- in which case the Muon
          tensors are along for the ride at 15.677x whatever the majority
          picks.

    With ``adjuster_lr_ref=False`` every parameter sees the same base LR and
    the two populations are no longer coupled by a constant. If the suggestion
    lands near 5.68e-04 again, the rescale was not what set it and (b) is the
    better reading. If it lands near 8.90e-03 -- i.e. the previous effective
    Muon-path rate -- then the Muon tensors were the binding constraint and
    (a) is. Anything else means the two populations interact in a way neither
    reading captures.

    Note ``adjuster_lr_ref`` must be passed EXPLICITLY. ``default_muon`` omits
    the key entirely, so it falls through to ``muon.py:56``, which defaults it
    True -- the opposite of what this config is for. Verified reaching
    optimizer_kwargs before this config was registered.

    Equivalences worth knowing when reading this against upstream: ezpz's
    ``adjuster_lr_ref=True`` is upstream ``dist_muon.py``'s
    ``match_rms_adamw``, and ``False`` is its ``original``. Neither is the
    Bernstein/muP-correct ``spectral_unclamped`` = sqrt(d_out/d_in), which
    ezpz's Muon does not expose.

    NOT a resume target for any other arm. Fresh run, own checkpoint folder.
    """
    cfg = agpt("30b_olmo2tok", hf_assets_path="./assets/hf/OLMo-2-1124-7B")
    cfg.optim.optimizer = default_muon(lr=3.0e-4, adjuster_lr_ref=False)
    return _use_fineweb_edu(cfg)


# ---------------------------------------------------------------------------
# muP ladder entry points
# ---------------------------------------------------------------------------
# agpt/mup.py registers the muP widths into `agpt_configs`, which is the MODEL
# FLAVOR registry. `--config` does not read that -- it resolves the callables
# in THIS module (see the "Config function not found" error, which lists them).
# Without these wrappers the muP flavors can be inspected but never trained,
# which is how a stage-4 rehearsal failed 9/9 with rc=1 before the first real
# allocation was spent.
#
# Each pairs the muP model flavor with `default_mup_adamw` at the SAME base_dim.
# That pairing is not optional: the readout init and the per-group LRs are two
# halves of one parametrization, and mixing a muP model with a plain AdamW
# config silently produces neither (see mup.py's module docstring).


def _mup_cfg(flavor: str, *, dim: int, base_dim: int) -> FaultTolerantTrainer.Config:
    """agpt under muP at one rung of the ladder.

    ``eta`` comes from the MUP_ETA environment variable when set, defaulting to
    8e-4. It is an env var rather than a CLI flag because muP's four groups
    hold a RATIO -- hidden at eta/m, the rest at eta -- and tyro can only
    override one group at a time. Sweeping eta via
    ``--optimizer.param-groups.0...lr`` silently moves only the embedding
    group's LR and leaves the 42-parameter hidden group at the default, which
    is exactly the bug that made a stage-4 rehearsal report flat curves and a
    spurious NO TRANSFER verdict.
    """
    import os

    from torchtitan.experiments.ezpz.agpt.mup import default_mup_adamw

    eta = float(os.environ.get("MUP_ETA", "8e-4"))
    # The muP ladder is built at OLMo-2 vocab (100,352). agpt()'s default
    # hf_assets_path is gemma-7b (vocab 256,128), so omitting this loads the
    # WRONG tokenizer -- the model trains and reports a plausible loss while
    # the token ids mean something else, which is exactly the Polaris 20B
    # eval-gibberish failure. mup.py's own _mup_trainer_config already passes
    # this; these config_registry copies dropped it.
    cfg = agpt(flavor, hf_assets_path="./assets/hf/OLMo-2-1124-7B")
    cfg.optim.optimizer = default_mup_adamw(eta, dim=dim, base_dim=base_dim)
    return cfg


def agpt_mup_1536() -> FaultTolerantTrainer.Config:
    """muP base rung. m=1, so this is the width eta is tuned at."""
    return _mup_cfg("mup_1536", dim=1536, base_dim=1536)


def agpt_mup_3072() -> FaultTolerantTrainer.Config:
    """muP ladder, m=2."""
    return _mup_cfg("mup_3072", dim=3072, base_dim=1536)


def agpt_mup_6144() -> FaultTolerantTrainer.Config:
    """muP ladder top rung, m=4. Production 30B geometry."""
    return _mup_cfg("mup_6144", dim=6144, base_dim=1536)


def agpt_30b_olmo2tok_muon_ffn() -> FaultTolerantTrainer.Config:
    """Muon at 30B with the FFN on the Muon path, not just attention.

    agpt_30b_olmo2tok_muon is a Muon/AdamW hybrid by accident: the shape gate
    (muon.py, `max(p.shape) <= muon_max_dim`) is meant to exclude embeddings
    and the LM head, but at dim=6144 / hidden_dim=16384 it also excludes
    w1/w2/w3. Only the attention projections -- 21.5% of parameters -- run on
    Muon, and the no-rescale LR sweep showed the AdamW-path majority is what
    sets the measured optimum.

    Raising muon_max_dim to 20000 puts w1/w2/w3 on Muon while leaving the
    embedding and head (100352) off, which is what the gate was always trying
    to express. Verified on the real 30B shapes: 2 of 5 distinct shapes on
    Muon at the default, 4 of 5 at 20000, embedding excluded in both.

    That takes the Muon path from 21.5% to roughly 95% of parameters, so this
    is the first agpt config where a Muon result is a statement about Muon.

    BLOCKED: THIS CONFIG DOES NOT TRAIN. Muon raises at construction because
    the FFN tensors exceed the bf16 Newton-Schulz overflow ceiling
    (muon.py:_NS_BF16_SAFE_DIM). Kept in the registry because the partition
    measurement it produced is worth having and because it documents a real
    constraint, not as a runnable arm.

    HOW THAT WAS LEARNED. Job 12474361 ran this config through the LR finder:
    step 1 loss 11.9940 (correct for a fresh 30B init), step 2 NaN, at
    lr=1e-6, and every one of the 90 sweep points thereafter NaN. The finder
    then reports no suggestion, so the run reads as "inconclusive" rather than
    "broken" -- the failure mode this codebase keeps producing.

    The cause was already documented in zeropower_via_newtonschulz5's own
    docstring: Newton-Schulz casts to bf16 and A @ A overflows at large
    dimensions. The historical 10000 cutoff was therefore doing TWO jobs, not
    one -- excluding the embedding/head AND keeping the 16384-dim FFN below
    that threshold. The comment in an earlier revision of this file, that
    20000 is "what the gate was always trying to express", was wrong about
    half its purpose.

    TO UNBLOCK, in order: make zeropower_via_newtonschulz5 accumulate A @ A
    and A @ A @ A in fp32, verify no NaN on a 2N smoke, raise
    _NS_BF16_SAFE_DIM, and only then measure an LR. Do NOT inherit 5.68e-04 --
    that was measured on the 21.5% hybrid and the no-rescale arm showed it
    tracks the AdamW-path majority this config removes.

    NOT a resume target for any other arm: the Muon/AdamW parameter split
    differs, so the optimizer state shapes do not match.
    """
    cfg = agpt("30b_olmo2tok", hf_assets_path="./assets/hf/OLMo-2-1124-7B")
    cfg.optim.optimizer = default_muon(lr=3.0e-4, muon_max_dim=20000)
    return _use_fineweb_edu(cfg)


def agpt_30b_olmo2tok_mup() -> FaultTolerantTrainer.Config:
    """muP stage 5: the 30B arm, comparable to the optcmp AdamW baseline.

    agpt_mup_6144 has the right GEOMETRY but not the right data. The optimizer
    comparison's arms all read fineweb-edu through _use_fineweb_edu() and use
    the OLMo-2 tokenizer assets; a muP arm on different data could not be
    compared against AdamW's measured 2.51357 at 23.59B tokens, which is the
    entire point of stage 5.

    So this is agpt_mup_6144's parametrization on agpt_30b_olmo2tok's data
    path. The only intended difference from agpt_30b_olmo2tok_optcmp_adamw is
    muP itself: the readout init, the muP attention scale, and four LR groups
    with hidden at eta/m instead of one catch-all.

    LR comes from stage 4, which is the whole argument for doing this. The
    transfer measurement put the optimum at eta=6.4e-5 at BOTH dim 3072 and
    6144, with interior minima on each. Passed via MUP_ETA (see _mup_cfg for
    why it is an env var and not a CLI flag).

    NOT a resume target for any optcmp checkpoint -- the optimizer state has
    four param groups where those have one. Fresh run, own checkpoint folder.
    """
    from torchtitan.experiments.ezpz.agpt.mup import default_mup_adamw

    cfg = agpt("mup_6144", hf_assets_path="./assets/hf/OLMo-2-1124-7B")
    cfg.optim.optimizer = default_mup_adamw(6.4e-5, dim=6144, base_dim=1536)
    return _use_fineweb_edu(cfg)


def agpt_mup_tiny_256() -> FaultTolerantTrainer.Config:
    """CPU-sized muP base rung -- 6 layers, vocab 32000. Rehearsal only."""
    return _mup_cfg("mup_tiny_256", dim=256, base_dim=256)


def agpt_mup_tiny_512() -> FaultTolerantTrainer.Config:
    """CPU-sized muP ladder, m=2."""
    return _mup_cfg("mup_tiny_512", dim=512, base_dim=256)


def agpt_mup_tiny_1024() -> FaultTolerantTrainer.Config:
    """CPU-sized muP ladder, m=4."""
    return _mup_cfg("mup_tiny_1024", dim=1024, base_dim=256)


def ezpz_agpt_50b() -> FaultTolerantTrainer.Config:
    return agpt("50b")


def agpt_50b() -> FaultTolerantTrainer.Config:
    return agpt("50b")


def ezpz_agpt_50b_wide() -> FaultTolerantTrainer.Config:
    return agpt("50B_wide", tensor_parallel_degree=2)


def agpt_50b_wide() -> FaultTolerantTrainer.Config:
    return agpt("50B_wide", tensor_parallel_degree=2)


def ezpz_agpt_70b_wide() -> FaultTolerantTrainer.Config:
    return agpt("70B_wide", tensor_parallel_degree=2)


def agpt_70b_wide() -> FaultTolerantTrainer.Config:
    return agpt("70B_wide", tensor_parallel_degree=2)


# Measured in docs/guides/training/agpt_80b.md at production batch: AdamW NaN
# onset 1.36e-6, usable ceiling ~7.4e-7. 1e-6 already NaN'd at step 2 in job
# 8530891. Anything at or above the onset blows up on the first optimizer step.
_AGPT_80B_LR_ONSET = 1.36e-6

# Exact 80B geometries. Width alone is insufficient: 50B and 70B variants
# also use dim=9216.
_AGPT_80B_GEOMETRIES = {(9216, 84), (10752, 48), (7680, 96)}


def _is_80b_config(cfg: FaultTolerantTrainer.Config) -> bool:
    """True if *cfg* is an 80B-class agpt model."""
    model = cfg.model
    return (getattr(model, "dim", None), len(getattr(model, "layers", ()))) in (
        _AGPT_80B_GEOMETRIES
    )


def _assert_80b_lr_is_survivable(cfg: FaultTolerantTrainer.Config) -> None:
    """Refuse to run an 80B config that will NaN on its first update.

    Call this AFTER the CLI is parsed and after any --optimizer rebuild, so
    the lr seen here is the one the run will actually use. The original
    placement (inside each 80B config function) ran pre-CLI and could only
    ever see the registry default -- see the comment at the callsite in
    experiments/ezpz/train.py.

    Self-gating: returns immediately for non-80B configs, so the single
    callsite does not need to know the size.

    agpt() shares one lr=8e-4 default across every size. That is reasonable at
    2B and 588x past the measured 80B NaN onset. The docstring on agpt_80b()
    has said so since 2026-09-01, and a docstring only helps a reader: jobs
    12474403 and 12474423 both ran at 8e-4 anyway, and their step-2 blow-ups
    were read as a depth effect and then as a batch-size effect before anyone
    checked the LR. Both readings were withdrawn.

    This raises instead of clamping. Silently re-pointing the LR is the failure
    mode the docstring warns about -- arms in flight resume from checkpoints
    trained at a specific LR, and changing it under them is worse than an
    explicit flag. So: refuse, name the number, and say what to pass.
    """
    if not _is_80b_config(cfg):
        return
    try:
        lr = float(cfg.optim.optimizer.optimizers[0].lr)
    except (AttributeError, IndexError, KeyError, TypeError):
        return  # non-standard optimizer shape; not ours to police
    if lr >= _AGPT_80B_LR_ONSET:
        raise ValueError(
            f"agpt 80B built with lr={lr:g}, at or above the measured NaN "
            f"onset of {_AGPT_80B_LR_ONSET:g} (usable ceiling ~7.4e-7). This "
            f"blows up on the first optimizer step and every measurement "
            f"downstream of it is an artifact of the LR.\n"
            f"  Pass e.g. "
            f"--optim.optimizer.optimizers.0.lr=5e-7 for AdamW, "
            f"or prefer mano (~3e-6 at its own finder optimum) or sophiag.\n"
            f"  Measurements: docs/guides/training/agpt_80b.md"
        )


def ezpz_agpt_80b() -> FaultTolerantTrainer.Config:
    # No guard here: callers legitimately set the LR AFTER this returns
    # (agpt_80b_sophiag does exactly that). The guard runs on the finished
    # config, in each leaf below.
    return agpt("80B", tensor_parallel_degree=2)


def agpt_80b_sophiag() -> FaultTolerantTrainer.Config:
    """agpt 80B with SophiaG at 1e-6 -- the ONE 80B failure that is not an LR
    artifact, kept reproducible so it can be instrumented.

    Job `8574385` ran this: 510N, TP=4, LBS=1, GAS=4, GBS 6120, SophiaG at
    lr=1e-6, warmup 4650, decay_ratio=0, compile OFF -- and NaN'd at step 18
    with a flat grad_norm ~6.17 beforehand.

    **Why this configuration matters more than the others.** 1e-6 is BELOW the
    LR-finder's ~2.5e-6 SophiaG optimum and well below its ~4.6e-6 blow-up
    onset, so unlike every 80B run in the 2026-08-31 session (which used the
    inherited 8e-4 default, ~1000x past the AdamW ceiling), this one cannot be
    dismissed as a learning-rate error. It is the failure that is actually
    unexplained.

    The LR is set here rather than left to a flag because `--optimizer.name`
    does not exist in the parser -- the optimizer is a config-level choice, and
    passing a nonexistent flag aborts at parse time.

    Pair with `--optim.lr-scheduler.warmup-steps=4650 --optim.lr-scheduler.decay-ratio=0`
    (both real flags, verified) and a GBS near 6144 to match the calibration.
    """
    cfg = ezpz_agpt_80b()
    cfg.optim.optimizer = default_sophiag(lr=1.0e-6)
    return cfg


def agpt_80b() -> FaultTolerantTrainer.Config:
    """agpt 80B. YOU MUST OVERRIDE THE LEARNING RATE.

    This inherits `agpt()`'s shared default of **lr=8e-4** (line ~330), which
    is reasonable at 2B and roughly **1000x past the stable point at 80B**.
    Measured, in docs/guides/training/agpt_80b.md: at production batch the
    AdamW NaN onset is **1.36e-6** with a usable ceiling of **~7.4e-7**, and
    job 8530891 NaN'd at STEP 2 at 1e-6 -- already 800x below the default.

    Pass `--optim.optimizer.optimizers.0.lr=5e-7` for AdamW, or
    prefer mano/sophiag. Without it the model blows up on the first optimizer
    step and every downstream measurement is an artifact of the LR.

    NOT fixed by changing the default here: several arms in flight resume from
    checkpoints trained at specific LRs, and silently re-pointing them is worse
    than an explicit flag. The docstring is the guard.

    Cost of not knowing this, recorded so it is not repeated: jobs 12474403
    (depth bisect) and 12474423 (GAS sweep) both ran at 8e-4. Their step-2
    blow-ups were read as a depth effect and then as a batch-size effect
    before the LR was checked; both readings were withdrawn. See
    docs/guides/known-bugs/80b-nan-rate-not-overflow.md.
    """
    cfg = agpt("80B", tensor_parallel_degree=2)
    return cfg


def agpt_80b_chunkedce() -> FaultTolerantTrainer.Config:
    """agpt_80b with ChunkedLossWrapper. See agpt_2b_chunkedce for rationale."""
    cfg = ezpz_agpt_80b()
    cfg.loss = ChunkedLossWrapper.Config(num_chunks=8)
    return cfg


def agpt_80b_real() -> FaultTolerantTrainer.Config:
    """agpt_80b with real-valued (cos_sin) RoPE. See agpt_2b_real."""
    cfg = _set_rope_backend(ezpz_agpt_80b(), "cos_sin")
    return cfg


def _set_z_loss(
    cfg: FaultTolerantTrainer.Config, coef: float = 1e-4
) -> FaultTolerantTrainer.Config:
    """Swap the loss for cross entropy plus an output z-loss penalty.

    Adds ``coef * (log Z)^2``, which removes cross entropy's invariance to a
    constant logit shift and keeps the output logits at a bounded scale.
    PaLM's coefficient is 1e-4 (arXiv:2204.02311 Sec 5); OLMo-2 cites z-loss
    among its stability changes.

    Carries over ``global_vocab_size`` if the incoming loss config had it --
    it is set from the model spec further up and is needed by the
    spmd_types loss-parallel path.

    Refuses to silently drop a ChunkedLossWrapper: chunked CE never
    materializes the full logits, so there is nothing to take a logsumexp
    over, and quietly replacing it would change memory behaviour as well as
    the loss. Use a non-chunked flavor as the base.
    """
    from torchtitan.experiments.ezpz.zloss import CrossEntropyWithZLoss

    # __qualname__, NOT __name__. Every nested loss config here is literally
    # named "Config" (ChunkedLossWrapper.Config, CrossEntropyLoss.Config...),
    # so a __name__ check matches nothing and the guard never fires. Verified
    # the hard way: the first version silently swapped a chunked config.
    if "ChunkedLossWrapper" in type(cfg.loss).__qualname__:
        raise ValueError(
            "z-loss cannot wrap ChunkedLossWrapper: chunked cross entropy "
            "never materializes full logits, so log Z is not available. "
            "Start from a non-chunked flavor."
        )
    vocab = getattr(cfg.loss, "global_vocab_size", None)
    cfg.loss = CrossEntropyWithZLoss.Config(z_loss_coef=coef, global_vocab_size=vocab)
    return cfg


def agpt_2b_zloss() -> FaultTolerantTrainer.Config:
    """agpt_2b with output z-loss at PaLM's 1e-4. THE SMOKE TARGET.

    2B is where z-loss should be validated before anything larger: it trains
    in minutes at 2N, and the thing to confirm is mechanical -- that the
    penalty is reported in metrics, that loss stays finite, and that
    throughput does not collapse. 2B has never had a logit-overflow problem,
    so this flavor is NOT expected to improve anything. It exists to prove the
    plumbing before the 80B arm below is worth running.
    """
    return _set_z_loss(agpt_2b(), coef=1e-4)


def agpt_80b_zloss() -> FaultTolerantTrainer.Config:
    """agpt_80b with output z-loss at PaLM's 1e-4. THE ACTUAL TARGET.

    The 80B NaN is a bf16 overflow, and the two score-bounding remedies
    already tried both bound ATTENTION scores and are both blocked on this
    stack: softcap hard-codes compiled flex_attention (broken on XPU) and
    QK-Norm crashes in backward at 4N/TP=4 where plain agpt_80b is 10/10
    clean. Nothing bounds the OUTPUT logits, and z-loss needs no
    flex_attention, no compile and no new backward kernel.

    NOT A PREDICTED FIX. The fp32-residual result (clean at 4N, still NaN at
    dp=192) narrowed the overflow to a bf16 SUBLAYER GEMM -- attention QK^T or
    the FFN SwiGLU intermediate -- and bounding the output logits may not
    reach either. This is the cheapest untried item on the list, not a
    prediction. Run it against the CONFIRMED-STABLE corner (TP=4, LBS=1,
    bf16, batch via GAS, >=4N) so a NaN means something.

    Smoke agpt_2b_zloss first.
    """
    cfg = _set_z_loss(ezpz_agpt_80b(), coef=1e-4)
    return cfg


def agpt_80b_fp32res() -> FaultTolerantTrainer.Config:
    """agpt_80b with the fp32 residual-stream fix (task #21/#24).

    Targets the bf16 residual overflow that NaNs 80B at production dp. Does the
    two residual adds in fp32 while keeping attention/FFN GEMMs bf16. Much
    cheaper than mixed-precision-param=float32 (which fp32s ALL activations).
    Validate NaN-free + throughput before production use.
    """
    cfg = _set_fp32_residual(ezpz_agpt_80b())
    return cfg


def agpt_80b_real_fp32res() -> FaultTolerantTrainer.Config:
    """agpt_80b_real (cos_sin RoPE) + the fp32 residual-stream fix."""
    return _set_fp32_residual(_set_rope_backend(ezpz_agpt_80b(), "cos_sin"))


def agpt_80b_fp32res_depth() -> FaultTolerantTrainer.Config:
    """agpt_80b with the FULL-DEPTH fp32 residual stream (task #27).

    Carries the residual in fp32 across all 84 layers (vs the per-block
    agpt_80b_fp32res which re-truncates to bf16 at each boundary and still
    NaN'd at dp=192). GEMMs stay bf16. The dp>186 wall test for this variant is
    the open question.
    """
    return _set_fp32_residual_depth(ezpz_agpt_80b())


def agpt_80b_qknorm() -> FaultTolerantTrainer.Config:
    """agpt_80b + QK-Norm (task: 80B dp>186 NaN, score-bounding fix).

    RMSNorm on Q,K per head bounds the attention-score magnitude directly --
    the prime remaining overflow suspect after full-depth fp32 residual proved
    necessary-but-insufficient (agpt_80b_fp32res_depth still NaN'd at dp=192).
    Near-free at train time; no ckpt-compat cost (no surviving 80B prod ckpt).
    Wall test: 4N smoke for numeric sanity, then 64N/dp=192 (the wall that
    killed the residual protos).
    """
    return agpt("80B_qknorm", tensor_parallel_degree=2)


def agpt_80b_softcap() -> FaultTolerantTrainer.Config:
    """agpt_80b + logit softcap (Gemma-2 tanh score_mod, cap +/-30).

    Alternative attention-score-bounding lever to QK-Norm. Same wall-test plan.
    """
    return agpt("80B_softcap", tensor_parallel_degree=2)


def agpt_80b_qknorm_softcap() -> FaultTolerantTrainer.Config:
    """agpt_80b + QK-Norm AND logit softcap -- both score-bounding levers, for
    the dp=192 wall test if either alone is insufficient."""
    return agpt("80B_qknorm_softcap", tensor_parallel_degree=2)


def ezpz_agpt_80b_alt() -> FaultTolerantTrainer.Config:
    return agpt("80B_alt", tensor_parallel_degree=2)


def agpt_80b_alt() -> FaultTolerantTrainer.Config:
    return agpt("80B_alt", tensor_parallel_degree=2)


def ezpz_agpt_80b_wide() -> FaultTolerantTrainer.Config:
    return agpt("80B_wide", tensor_parallel_degree=2)


def agpt_80b_wide() -> FaultTolerantTrainer.Config:
    return agpt("80B_wide", tensor_parallel_degree=2)


def ezpz_agpt_80b_deep() -> FaultTolerantTrainer.Config:
    return agpt("80B_deep", tensor_parallel_degree=2)


def agpt_80b_deep() -> FaultTolerantTrainer.Config:
    return agpt("80B_deep", tensor_parallel_degree=2)


def ezpz_agpt_80b_deep_alt() -> FaultTolerantTrainer.Config:
    return agpt("80B_deep_alt", tensor_parallel_degree=2)


def agpt_80b_deep_alt() -> FaultTolerantTrainer.Config:
    return agpt("80B_deep_alt", tensor_parallel_degree=2)


def ezpz_agpt_80b_from_json() -> FaultTolerantTrainer.Config:
    return _config_from_json("80B")


def ezpz_agpt_80b_wide_from_json() -> FaultTolerantTrainer.Config:
    return _config_from_json("80B_wide")


def ezpz_agpt_80b_deep_from_json() -> FaultTolerantTrainer.Config:
    return _config_from_json("80B_deep")


# ---------------------------------------------------------------------------
# Polaris production: 4B + 10B on OLMo-3 tokenizer (goal 2026-10-31)
# ---------------------------------------------------------------------------
# Uses Dolma raw JSON (4.1T on /eagle/datasets/dolma/data_v1.7) via Grain,
# tokenized inline with the OLMo-3 tokenizer. No pre-tokenized blendcorpus
# needed — the existing Polaris data lists are Llama2-tokenized and wrong
# for this vocab. OLMo-2-1124-7B tokenizer.json is byte-identical to OLMo-3.


def _polaris_dolma_grain(
    cfg: FaultTolerantTrainer.Config,
) -> FaultTolerantTrainer.Config:
    """Wire olmo-mix-1124 via Grain + HF streaming (precached local parquet).

    Uses the Polaris HF cache (/home/foremans/.cache/huggingface/hub) where
    olmo-mix-1124 was precached via precache_hf_dataset.py. TextProcessor
    tokenizes each sample with the model's own hf_assets_path tokenizer at
    runtime — no pre-tokenized corpus required. Same intent as the Aurora
    olmo-mix_smoke configs, but wired for Polaris where only the wiki subset
    is currently cached (expand via additional precache for production).
    """
    wiki_dir = _olmo_mix_subset_dir("wiki")
    cfg.dataloader = GrainDataLoader.Config(
        dataset=ConcatThenSplitPackingConfig(
            dataset=SingleDatasetConfig(
                source=HuggingFaceStreamingSource.Config(
                    path="json",
                    split="train",
                    load_dataset_kwargs={"data_dir": wiki_dir},
                ),
                processor=TextProcessor.Config(),
                post_filters=(lambda sample: sample is not None,),
            )
        )
    )
    return cfg


def agpt_5b_olmo3_polaris() -> FaultTolerantTrainer.Config:
    """4.64B production on Polaris: OLMo-3 tokenizer, Dolma via Grain.

    5b_olmo2tok geometry (dim 3072, 40L, 24H, 8 KV, vocab 100352) with the
    LR from the GBS=6144 finder basin (6.58e-4 AdamW). Training budget is
    set by the submit script via --training.steps override; the default
    here is the config's 10k placeholder.
    """
    cfg = agpt("5b_olmo2tok", hf_assets_path="./assets/hf/OLMo-2-1124-7B")
    cfg.optim.optimizer = default_adamw(lr=6.58e-4)
    return _polaris_dolma_grain(cfg)


def agpt_10b_olmo3_polaris() -> FaultTolerantTrainer.Config:
    """9.48B production on Polaris: OLMo-3 tokenizer, Dolma via Grain.

    10b_olmo2tok geometry (dim 4096, 48L, 32H, 8 KV, vocab 100352) with
    LR 4.64e-4 from the GBS=6144 finder basin. Same data plumbing as the
    5B twin; the submit script sets --training.steps and node count.
    """
    cfg = agpt("10b_olmo2tok", hf_assets_path="./assets/hf/OLMo-2-1124-7B")
    cfg.optim.optimizer = default_adamw(lr=4.64e-4)
    return _polaris_dolma_grain(cfg)


# Competition speedrun configs — makes them discoverable via --config
from torchtitan.experiments.ezpz.competition.configs import (  # noqa: E402, F401  # noqa: E402, F401
    full_2b_adamw,
    full_2b_adamw_qknorm,
    full_2b_mano,
    full_2b_mano_qknorm,
    full_2b_muon,
    r4_adamw,
    r4_adamw_higher_lr,
    r4_adamw_qknorm,
    r4_adamw_qknorm_softcap,
    r4_adamw_softcap,
    r4_mano,
    r4_mano_higher_lr,
    r4_mano_qknorm,
    r5_adamw_constant_lr,
    r5_mano_constant_lr,
    r5_mano_lr1e3,
    r5_mano_lr2e3,
    r5_mano_lr3e4,
    r5_mano_lr6e4,
    r5_schedulefree,
    smoke_2b_50steps,
    smoke_2b_async_ckpt,
    smoke_2b_async_ckpt_pinned,
    speedrun_2b_adamw,
    speedrun_2b_adamw_cosine,
    speedrun_2b_adamw_fast_warmup,
    speedrun_2b_adamw_high_lr,
    speedrun_2b_adamw_qknorm,
    speedrun_2b_adamw_short_decay,
    speedrun_2b_kitchen_sink,
    speedrun_2b_mano,
    speedrun_2b_mano_1e3,
    speedrun_2b_mano_cosine,
    speedrun_2b_mano_high_lr,
    speedrun_2b_mano_kitchen_sink,
    speedrun_2b_mano_qknorm,
    speedrun_2b_muon,
    speedrun_2b_muon_aggressive,
    speedrun_2b_muon_cosine,
    speedrun_2b_muon_fast_warmup,
    speedrun_2b_muon_qknorm,
    speedrun_2b_muon_short_decay,
    speedrun_2b_relu2,
    speedrun_2b_softcap,
    speedrun_2b_sophiag,
    speedrun_2b_spam,
    speedrun_2b_torchmuon,
    speedrun_2b_torchmuon_cosine,
)
