# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Aurora bring-up recipes for the released Muse Spark Open checkpoint.

These recipes use the standard all-to-all EP path available on Aurora PVC.
The Blackwell-only Dist-MoE recipes in ``torchtitan_recipes.models.muse_spark``
are intentionally not used here.
"""

from __future__ import annotations

from typing import cast

from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.components.checkpointer.torch_checkpointing import (
    TorchCheckpointingManager,
)
from torchtitan.components.data import ConcatThenSplitPackingConfig, GrainDataLoader
from torchtitan.components.data.text_datasets import DATASETS
from torchtitan.components.optim import (
    AdamW,
    LRSchedulersContainer,
    Optim,
    OptimizersContainer,
)
from torchtitan.config import CallableFunction, TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.config.transform import apply_transforms, LoRATransform
from torchtitan.distributed.storage_sharding import FullyShardConfig
from torchtitan.models.muse_spark import MUSE_SPARK_SPECIAL_TOKENS
from torchtitan.models.muse_spark.tokenizer import MuseSparkTokenizer
from torchtitan.trainer import Trainer

from torchtitan_recipes.models.muse_spark import (
    muse_spark_816b_a42b,
    MUSE_SPARK_LORA_DECODER_TARGETS,
)


_AURORA_MUSE_ASSETS = (
    "/lus/flare/projects/datascience/foremans/"
    "torchtitan-modern-bench-2026-12-16/assets/hf/Muse-Spark-Open-816B-A42B"
)


def muse_spark_816b_a42b_lora_8n_smoke() -> Trainer.Config:
    """Real-weight LoRA smoke on 8 Aurora nodes (64 active XPU tiles).

    Topology: PP=8 across nodes, FSDP=8 within a node, standard all-to-all
    EP=4 within a node, TP=CP=1. Eight ranks per node are used; the remaining
    four tiles per node stay idle because 256 experts do not divide evenly
    across the 12-way expert sharding of a full 12-rank node. The released
    BF16 base is frozen; rank-8 adapters target attention and routed-expert
    projections. This is a checkpoint-load and execution smoke, not a
    convergence benchmark.
    """
    parallelism = ParallelismConfig(
        data_parallel_replicate_degree=1,
        data_parallel_shard_degree=8,
        tensor_parallel_degree=1,
        context_parallel_degree=1,
        expert_parallel_degree=4,
        pipeline_parallel_degree=8,
        pipeline_parallel_schedule="1F1B",
        num_pp_microbatches=8,
        enable_sequence_parallel=False,
        storage_sharding=FullyShardConfig(reshard_after_forward="always"),
    )
    config = muse_spark_816b_a42b(
        seq_len=2048,
        parallelism=parallelism,
        attn_backend="flex",
    )
    lora = LoRATransform(
        rank=8,
        alpha=16.0,
        target_modules=list(MUSE_SPARK_LORA_DECODER_TARGETS),
    )
    config = apply_transforms(config, [lora])

    config.hf_assets_path = _AURORA_MUSE_ASSETS
    config.tokenizer = MuseSparkTokenizer.Config(**MUSE_SPARK_SPECIAL_TOKENS)
    config.dataloader = GrainDataLoader.Config(
        dataset=ConcatThenSplitPackingConfig(dataset=DATASETS["c4_test"]),
        max_num_documents=16,
        shuffle=False,
    )
    # The first optimizer in the base recipe targets router gates, which are
    # frozen under LoRA and therefore match no parameters. Replace it with a
    # single optimizer over adapter tensors only.
    config.optim = Optim.Config(
        optimizer=OptimizersContainer.Config(
            optimizers=[
                AdamW.Config(
                    pattern=r"lora_[ab]\.",
                    lr=1e-4,
                    betas=(0.9, 0.95),
                    eps=1e-8,
                    weight_decay=0.0,
                )
            ]
        ),
        lr_scheduler=LRSchedulersContainer.Config(
            warmup_steps=1,
            decay_ratio=None,
            decay_type="cosine",
            min_lr_factor=1.0,
        ),
    )
    config.training = TrainingConfig(
        num_tokens_per_microbatch_per_dp_rank=2048,
        num_tokens_per_train_step=-1,
        steps=2,
        disable_accelerator_graphs=True,
    )
    config.checkpointer = cast(
        CheckpointManager.Config,
        TorchCheckpointingManager.Config(
            folder="muse_spark_816b_a42b_lora_8n_smoke",
            # load_only=True suppresses every save; interval must still be >=1.
            interval=1,
            initial_load_path=_AURORA_MUSE_ASSETS,
            initial_load_model_only=True,
            initial_load_in_hf=True,
            last_save_model_only=False,
            keep_latest_k=0,
            load_only=True,
            model_param_checkpoint_type_map=CallableFunction.Config(
                fn=lora.param_checkpoint_type
            ),
        ),
    )
    config.metrics.log_freq = 1
    return config
