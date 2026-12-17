# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Allocation-friendly modern-model pre-training smoke recipes.

The smoke recipes intentionally use the tiny local C4 test corpus so they can
run on compute nodes without a staged multi-hundred-GB checkpoint;
``qwen3_8b_2k_flex_mb4_c4`` is the explicit production-data counterpart.
Tokenizer/config assets come from the conventional per-model
``assets/hf/<repo>`` directories (tokenizer files only; no weights are loaded).
They measure the model, parallelism, and optimizer path, not convergence.

The model flavors themselves live in ``torchtitan/models/``; this module only
pins the benchmark contract (2K sequence, 20 measured steps, one sequence per
microbatch) and a consistent FSDP-first parallelism baseline.
"""

import os
from collections.abc import Callable
from typing import Literal

from torchtitan.components.data import ConcatThenSplitPackingConfig, GrainDataLoader
from torchtitan.config.transform import apply_transforms
from torchtitan.components.data.text_datasets import DATASETS
from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.components.optim import (
    AdamW,
    LRSchedulersContainer,
    Optim,
    OptimizersContainer,
)
from torchtitan.config import TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import (
    ActivationRematConfig,
    DefaultActivationRematConfig,
    FullActivationRematConfig,
)
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.models.muse_spark import build_model_config as build_muse_spark
from torchtitan.models.qwen3 import build_model_config as build_qwen3
from torchtitan.models.qwen3_5 import build_model_config as build_qwen3_5
from torchtitan.observability.metrics import MetricsProcessor
from torchtitan.observability.profiler import KinetoTraceProfiler, Profiler
from torchtitan.trainer import Trainer

from torchtitan.experiments.ezpz.agpt import set_ezpz_max_context_length
from torchtitan.experiments.ezpz.xpu_attention import XPUFullAttentionTransform


_BENCHMARK_SEQ_LEN = 2048
_BENCHMARK_LONG_SEQ_LEN = 8192
_BENCHMARK_STEPS = 20

AttentionBackend = Literal["varlen", "flex"]


def _smoke_config(
    builder: Callable[..., object],
    flavor: str,
    *,
    hf_assets_path: str,
    parallelism: ParallelismConfig | None = None,
    attn_backend: AttentionBackend = "varlen",
    microbatch_sequences: int = 1,
    activation_remat: ActivationRematConfig | None = None,
    use_default_remat: bool = True,
    dataset_name: str = "c4_test",
    seq_len: int = _BENCHMARK_SEQ_LEN,
) -> Trainer.Config:
    if parallelism is None:
        parallelism = ParallelismConfig()
    # ``activation_remat=None`` normally selects the default policy; the
    # no-remat recipes set ``use_default_remat=False`` to disable remat.
    if use_default_remat and activation_remat is None:
        activation_remat = DefaultActivationRematConfig()
    model_config = builder(
        flavor,
        seq_len=seq_len,
        parallelism=parallelism,
        attn_backend=attn_backend,
    )
    # Ezpz SDPA consumes the flattened [T, H, D] layout only when it knows the
    # sequence length, so configure it before the model is built.
    set_ezpz_max_context_length(seq_len)
    config = Trainer.Config(
        loss=ChunkedLossWrapper.Config(
            loss_fn=CrossEntropyLoss.Config(
                global_vocab_size=decoder_vocab_size(model_config),
            ),
        ),
        hf_assets_path=hf_assets_path,
        metrics=MetricsProcessor.Config(log_freq=1),
        model=model_config,
        dataloader=GrainDataLoader.Config(
            dataset=ConcatThenSplitPackingConfig(dataset=DATASETS[dataset_name]),
            max_num_documents=16,
            shuffle=False,
        ),
        optim=Optim.Config(
            optimizer=OptimizersContainer.Config(
                optimizers=[AdamW.Config(pattern=r".*", lr=3e-4)]
            ),
            lr_scheduler=LRSchedulersContainer.Config(warmup_steps=2),
        ),
        training=TrainingConfig(
            num_tokens_per_microbatch_per_dp_rank=(
                microbatch_sequences * seq_len
            ),
            steps=_BENCHMARK_STEPS,
            # XPU + oneCCL cannot capture collectives into accelerator graphs
            # with CCL_OP_SYNC=1 (the default required by FSDP2+TP). Keep this
            # explicit so the benchmark config does not depend on the runtime
            # default or silently re-enable graph capture.
            disable_accelerator_graphs=True,
        ),
        parallelism=parallelism,
        checkpointer=None,
        activation_remat=activation_remat,
    )
    if attn_backend == "varlen":
        # The recipe is also imported on login nodes (no XPU). Always build
        # the XPU-compatible form; on CUDA the transform selects the generic
        # ezpz SDPA class and leaves the model semantics unchanged.
        config = apply_transforms(config, [XPUFullAttentionTransform()])
    return config


def qwen3_0_6b_2k() -> Trainer.Config:
    """Qwen3-0.6B dense; single-device / replicated-DP baseline."""
    return _smoke_config(
        build_qwen3, "0.6B", hf_assets_path="./assets/hf/Qwen3-0.6B"
    )


def qwen3_8b_2k() -> Trainer.Config:
    """Qwen3-8B dense; headline FSDP baseline."""
    return _smoke_config(
        build_qwen3, "8B", hf_assets_path="./assets/hf/Qwen3-8B"
    )


def qwen3_8b_2k_flex() -> Trainer.Config:
    """Qwen3-8B with packed-document FlexAttention (XPU tuning candidate)."""
    return _smoke_config(
        build_qwen3,
        "8B",
        hf_assets_path="./assets/hf/Qwen3-8B",
        attn_backend="flex",
    )


def qwen3_8b_2k_flex_mb6() -> Trainer.Config:
    """Packed-Flex Qwen3-8B, default remat, six sequences per DP rank."""
    return _smoke_config(
        build_qwen3,
        "8B",
        hf_assets_path="./assets/hf/Qwen3-8B",
        attn_backend="flex",
        microbatch_sequences=6,
    )


def qwen3_8b_2k_flex_mb4() -> Trainer.Config:
    """Packed-Flex Qwen3-8B, default remat, four sequences per DP rank."""
    return _smoke_config(
        build_qwen3,
        "8B",
        hf_assets_path="./assets/hf/Qwen3-8B",
        attn_backend="flex",
        microbatch_sequences=4,
    )


def qwen3_8b_2k_flex_mb4_blockcompile() -> Trainer.Config:
    """Packed-Flex Qwen3-8B mb4 with whole-block Inductor compilation.

    A/B counterpart to ``qwen3_8b_2k_flex_mb4``: same shape and remat policy,
    with each transformer block compiled as one full-graph region.
    """
    config = qwen3_8b_2k_flex_mb4()
    config.model.compile_transformer_blocks = True
    return config


def qwen3_8b_2k_flex_mb4_c4() -> Trainer.Config:
    """Production-data counterpart of ``qwen3_8b_2k_flex_mb4``.

    Uses the same Qwen3-8B packed-Flex, four-sequence, 20-step, default-remat
    configuration, but streams the production C4 corpus.
    """
    return _smoke_config(
        build_qwen3,
        "8B",
        hf_assets_path="./assets/hf/Qwen3-8B",
        attn_backend="flex",
        microbatch_sequences=4,
        dataset_name="c4",
    )


def qwen3_8b_2k_flex_mb2() -> Trainer.Config:
    """Packed-Flex Qwen3-8B, default remat, two sequences per DP rank."""
    return _smoke_config(
        build_qwen3,
        "8B",
        hf_assets_path="./assets/hf/Qwen3-8B",
        attn_backend="flex",
        microbatch_sequences=2,
    )


def qwen3_8b_2k_flex_noremat() -> Trainer.Config:
    """Packed-Flex Qwen3-8B, one sequence per DP rank, no remat.

    Diagnostic counterpart to ``qwen3_8b_2k_flex``: the profiled default-remat
    path spends most of its wall time in per-block recompute triggers and
    launch gaps, so this removes activation remat entirely.
    """
    return _smoke_config(
        build_qwen3,
        "8B",
        hf_assets_path="./assets/hf/Qwen3-8B",
        attn_backend="flex",
        use_default_remat=False,
    )


def qwen3_8b_2k_flex_mb2_noremat() -> Trainer.Config:
    """Packed-Flex Qwen3-8B, two sequences per DP rank, no remat.

    Memory-gated counterpart to ``qwen3_8b_2k_flex_mb2``. Use the mb1
    no-remat recipe first when capacity is unknown.
    """
    return _smoke_config(
        build_qwen3,
        "8B",
        hf_assets_path="./assets/hf/Qwen3-8B",
        attn_backend="flex",
        microbatch_sequences=2,
        use_default_remat=False,
    )


def qwen3_8b_8k_flex_mb2() -> Trainer.Config:
    """AGPT-comparable Qwen3-8B: seq 8192, two sequences per DP rank.

    Uses full activation remat to match the historical AGPT-2B recipe's
    ``AC=full`` setting. The sequence length and microbatch shape are the
    important comparison; the model architecture remains Qwen3-8B.
    """
    return _smoke_config(
        build_qwen3,
        "8B",
        hf_assets_path="./assets/hf/Qwen3-8B",
        attn_backend="flex",
        microbatch_sequences=2,
        activation_remat=FullActivationRematConfig(),
        seq_len=_BENCHMARK_LONG_SEQ_LEN,
    )


def qwen3_8b_8k_flex_mb2_blockcompile() -> Trainer.Config:
    """AGPT-comparable Qwen3-8B with whole-block Inductor compilation."""
    config = qwen3_8b_8k_flex_mb2()
    config.model.compile_transformer_blocks = True
    return config


def qwen3_8b_2k_flex_mb2_profile() -> Trainer.Config:
    """Profiled ``qwen3_8b_2k_flex_mb2``: trace step 4 on rank 0 only.

    Kept separate from the timed recipe so profiling never changes the
    benchmark contract. Five steps are enough for the trace and its warmup;
    the trace is diagnostic, not a throughput result.
    """
    config = qwen3_8b_2k_flex_mb2()
    config.training.steps = 5
    rank = int(os.environ.get("RANK", "0"))
    config.profiler = Profiler.Config(
        trace=(
            KinetoTraceProfiler.Config(
                freq=5,
                warmup=3,
                active=1,
                repeat=1,
                skip_first=0,
            )
            if rank == 0
            else None
        ),
    )
    return config


def qwen3_8b_2k_flex_fullremat() -> Trainer.Config:
    """Packed-Flex Qwen3-8B with full activation recomputation."""
    return _smoke_config(
        build_qwen3,
        "8B",
        hf_assets_path="./assets/hf/Qwen3-8B",
        attn_backend="flex",
        activation_remat=FullActivationRematConfig(),
    )


def qwen3_8b_2k_flex_fullremat_mb2() -> Trainer.Config:
    """Packed-Flex Qwen3-8B, full remat, two sequences per DP rank."""
    return _smoke_config(
        build_qwen3,
        "8B",
        hf_assets_path="./assets/hf/Qwen3-8B",
        attn_backend="flex",
        activation_remat=FullActivationRematConfig(),
        microbatch_sequences=2,
    )


def qwen3_8b_2k_tp2() -> Trainer.Config:
    """Qwen3-8B dense with TP=2 + sequence parallelism."""
    return _smoke_config(
        build_qwen3,
        "8B",
        hf_assets_path="./assets/hf/Qwen3-8B",
        parallelism=ParallelismConfig(tensor_parallel_degree=2),
    )


def qwen3_8b_2k_flex_tp2() -> Trainer.Config:
    """Packed-document FlexAttention Qwen3-8B with TP=2 + sequence parallel.

    This is the packed-Flex counterpart to the ``qwen3_8b_2k_tp2`` SDPA
    control: it uses the Flex attention backend directly, without the XPU
    varlen-to-SDPA transform.
    """
    return _smoke_config(
        build_qwen3,
        "8B",
        hf_assets_path="./assets/hf/Qwen3-8B",
        parallelism=ParallelismConfig(tensor_parallel_degree=2),
        attn_backend="flex",
    )


def qwen3_32b_2k() -> Trainer.Config:
    """Qwen3-32B dense; multi-node FSDP baseline."""
    return _smoke_config(
        build_qwen3, "32B", hf_assets_path="./assets/hf/Qwen3-32B"
    )


def qwen3_32b_2k_tp2() -> Trainer.Config:
    """Qwen3-32B dense, multi-node-oriented with TP=2/PP=1 and FSDP.

    Config-validated only; no multi-node hardware run is claimed.
    """
    return _smoke_config(
        build_qwen3,
        "32B",
        hf_assets_path="./assets/hf/Qwen3-32B",
        parallelism=ParallelismConfig(
            tensor_parallel_degree=2,
            pipeline_parallel_degree=1,
            expert_parallel_degree=1,
        ),
    )


def qwen3_30b_a3b_2k() -> Trainer.Config:
    """Qwen3-30B-A3B MoE; expert-parallel bring-up baseline."""
    return _smoke_config(
        build_qwen3, "30B-A3B", hf_assets_path="./assets/hf/Qwen3-30B-A3B"
    )


def qwen3_30b_a3b_2k_ep2() -> Trainer.Config:
    """Qwen3-30B-A3B MoE, multi-node-oriented with TP=2/PP=1 and EP=2.

    Config-validated only; no multi-node hardware run is claimed.
    """
    return _smoke_config(
        build_qwen3,
        "30B-A3B",
        hf_assets_path="./assets/hf/Qwen3-30B-A3B",
        parallelism=ParallelismConfig(
            tensor_parallel_degree=2,
            pipeline_parallel_degree=1,
            expert_parallel_degree=2,
        ),
    )


def qwen35_4b_2k() -> Trainer.Config:
    """Qwen3.5-4B text-only dense baseline."""
    return _smoke_config(
        build_qwen3_5, "4B", hf_assets_path="./assets/hf/Qwen3.5-4B"
    )


def qwen35_35b_a3b_2k() -> Trainer.Config:
    """Qwen3.5-35B-A3B text-only MoE baseline."""
    return _smoke_config(
        build_qwen3_5, "35B-A3B", hf_assets_path="./assets/hf/Qwen3.5-35B-A3B"
    )


def muse_spark_debugmodel_512() -> Trainer.Config:
    """Muse Spark debug architecture, random-init, no checkpoint required.

    This exercises the Muse Spark attention/MoE structure, including its
    alternating full and sliding-window layers. It does not use the gated
    816B-A42B weights or tokenizer. The full architecture needs a large
    multi-node allocation; this is a one-node correctness smoke.
    """
    from torchtitan_recipes.tests.models.muse_spark import muse_spark_debugmodel

    # Keep FSDP shard size 2 so the debug expert tensors [4, 2, 256, 128]
    # shard evenly; TP=2 x DP-shard=2 x DP-replicate=3 fills 12 XPU tiles.
    parallelism = ParallelismConfig(
        data_parallel_shard_degree=2,
        data_parallel_replicate_degree=3,
        tensor_parallel_degree=2,
        expert_parallel_degree=2,
        enable_sequence_parallel=True,
    )
    config = muse_spark_debugmodel(parallelism=parallelism, seq_len=512)
    config.model = build_muse_spark(
        "debugmodel",
        parallelism=parallelism,
        seq_len=512,
        attn_backend="varlen",
    )
    config.training.steps = _BENCHMARK_STEPS
    config.training.disable_accelerator_graphs = True
    set_ezpz_max_context_length(512)
    return apply_transforms(config, [XPUFullAttentionTransform()])
