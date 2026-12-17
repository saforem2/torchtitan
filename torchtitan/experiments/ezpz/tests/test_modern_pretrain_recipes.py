# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Modern benchmark recipe invariants and tuning variants."""

import pytest

pytest.importorskip("ezpz")

from torchtitan.distributed.activation_remat import (
    DefaultActivationRematConfig,
    FullActivationRematConfig,
)
from torchtitan.models.common.attention import (
    FlexInnerAttention,
    VarlenInnerAttention,
)
from torchtitan_recipes.benchmarks import modern_pretrain


def _count(config, config_cls):
    return sum(1 for _ in config.traverse(config_cls))


@pytest.mark.parametrize(
    "name",
    [
        "qwen3_0_6b_2k",
        "qwen3_8b_2k",
        "qwen3_8b_2k_flex",
        "qwen3_8b_2k_flex_mb6",
        "qwen3_8b_2k_flex_mb4",
        "qwen3_8b_2k_flex_mb4_blockcompile",
        "qwen3_8b_2k_flex_mb4_c4",
        "qwen3_8b_2k_flex_mb2",
        "qwen3_8b_2k_flex_noremat",
        "qwen3_8b_2k_flex_mb2_noremat",
        "qwen3_8b_8k_flex_mb2",
        "qwen3_8b_8k_flex_mb2_blockcompile",
        "qwen3_8b_2k_flex_fullremat",
        "qwen3_8b_2k_flex_fullremat_mb2",
        "qwen3_8b_2k_tp2",
        "qwen3_8b_2k_flex_tp2",
        "qwen3_32b_2k",
        "qwen3_32b_2k_tp2",
        "qwen3_30b_a3b_2k",
        "qwen3_30b_a3b_2k_ep2",
        "qwen35_4b_2k",
        "qwen35_35b_a3b_2k",
        "muse_spark_debugmodel_512",
    ],
)
def test_modern_recipes_build(name):
    config = getattr(modern_pretrain, name)()
    assert config.training.steps == 20
    assert config.training.disable_accelerator_graphs


def test_flex_recipe_uses_packed_flex_attention():
    config = modern_pretrain.qwen3_8b_2k_flex()
    assert config.training.num_tokens_per_microbatch_per_dp_rank == 2048
    assert isinstance(config.activation_remat, DefaultActivationRematConfig)
    assert _count(config.model, FlexInnerAttention.Config) == 36
    # The varlen configs must be gone: Flex consumes BlockMask directly.
    assert _count(config.model, VarlenInnerAttention.Config) == 0


def test_flex_mb6_uses_six_sequences_per_rank_with_default_remat():
    config = modern_pretrain.qwen3_8b_2k_flex_mb6()
    assert isinstance(config.activation_remat, DefaultActivationRematConfig)
    assert config.training.num_tokens_per_microbatch_per_dp_rank == 12288


def test_flex_mb4_quadruples_tokens_per_rank_with_default_remat():
    config = modern_pretrain.qwen3_8b_2k_flex_mb4()
    assert isinstance(config.activation_remat, DefaultActivationRematConfig)
    assert config.training.num_tokens_per_microbatch_per_dp_rank == 8192


def test_flex_mb4_blockcompile_only_changes_block_compilation():
    config = modern_pretrain.qwen3_8b_2k_flex_mb4_blockcompile()
    assert config.model.compile_transformer_blocks
    assert config.training.num_tokens_per_microbatch_per_dp_rank == 8192
    assert isinstance(config.activation_remat, DefaultActivationRematConfig)


def test_flex_mb4_c4_uses_production_data_with_same_model_config():
    config = modern_pretrain.qwen3_8b_2k_flex_mb4_c4()
    assert config.dataloader.dataset.dataset is modern_pretrain.DATASETS["c4"]
    assert config.dataloader.dataset.dataset is not modern_pretrain.DATASETS["c4_test"]
    assert config.training.num_tokens_per_microbatch_per_dp_rank == 8192
    assert isinstance(config.activation_remat, DefaultActivationRematConfig)
    assert _count(config.model, FlexInnerAttention.Config) == 36
    assert _count(config.model, VarlenInnerAttention.Config) == 0


def test_flex_mb2_doubles_tokens_per_rank_with_default_remat():
    config = modern_pretrain.qwen3_8b_2k_flex_mb2()
    assert isinstance(config.activation_remat, DefaultActivationRematConfig)
    assert config.training.num_tokens_per_microbatch_per_dp_rank == 4096


def test_flex_noremat_disables_activation_remat():
    for name, tokens in (
        ("qwen3_8b_2k_flex_noremat", 2048),
        ("qwen3_8b_2k_flex_mb2_noremat", 4096),
    ):
        config = getattr(modern_pretrain, name)()
        assert config.activation_remat is None
        assert config.training.num_tokens_per_microbatch_per_dp_rank == tokens
    # The default-remat recipes must remain unchanged.
    assert modern_pretrain.qwen3_8b_2k_flex().activation_remat is not None
    assert modern_pretrain.qwen3_8b_2k_flex_mb2().activation_remat is not None


def test_8k_flex_mb2_matches_agpt_shape_and_remat():
    config = modern_pretrain.qwen3_8b_8k_flex_mb2()
    assert config.model.max_context_length == 8192
    assert config.training.num_tokens_per_microbatch_per_dp_rank == 16384
    assert isinstance(config.activation_remat, FullActivationRematConfig)
    assert not config.model.compile_transformer_blocks


def test_8k_flex_mb2_blockcompile_enables_whole_block_compilation():
    config = modern_pretrain.qwen3_8b_8k_flex_mb2_blockcompile()
    assert config.model.compile_transformer_blocks
    assert config.model.max_context_length == 8192
    assert isinstance(config.activation_remat, FullActivationRematConfig)


def test_flex_mb2_profile_traces_step_four_without_changing_timed_recipe():
    timed = modern_pretrain.qwen3_8b_2k_flex_mb2()
    config = modern_pretrain.qwen3_8b_2k_flex_mb2_profile()
    assert config.training.steps == 5
    assert config.training.num_tokens_per_microbatch_per_dp_rank == 4096
    assert config.profiler.trace is not None
    assert config.profiler.trace.freq == 5
    assert config.profiler.trace.warmup == 3
    assert config.profiler.trace.active == 1
    assert config.profiler.trace.repeat == 1
    # The timed recipe remains unprofiled.
    assert timed.profiler.trace is None


def test_flex_fullremat_recipe_recomputes_all_regions():
    config = modern_pretrain.qwen3_8b_2k_flex_fullremat()
    assert isinstance(config.activation_remat, FullActivationRematConfig)
    assert config.training.num_tokens_per_microbatch_per_dp_rank == 2048


def test_flex_fullremat_mb2_doubles_tokens_per_rank():
    config = modern_pretrain.qwen3_8b_2k_flex_fullremat_mb2()
    assert isinstance(config.activation_remat, FullActivationRematConfig)
    assert config.training.num_tokens_per_microbatch_per_dp_rank == 4096


def test_flex_tp2_uses_packed_flex_attention_with_sequence_parallelism():
    config = modern_pretrain.qwen3_8b_2k_flex_tp2()
    assert config.training.num_tokens_per_microbatch_per_dp_rank == 2048
    assert config.parallelism.tensor_parallel_degree == 2
    assert config.parallelism.enable_sequence_parallel
    assert _count(config.model, FlexInnerAttention.Config) == 36
    # Flex consumes BlockMask directly, so no varlen-to-SDPA transform applies.
    assert _count(config.model, VarlenInnerAttention.Config) == 0


def test_qwen3_32b_tp2_is_config_validated_multinode_variant():
    config = modern_pretrain.qwen3_32b_2k_tp2()
    assert config.training.num_tokens_per_microbatch_per_dp_rank == 2048
    assert config.parallelism.tensor_parallel_degree == 2
    assert config.parallelism.pipeline_parallel_degree == 1
    assert config.parallelism.expert_parallel_degree == 1
    assert config.parallelism.enable_sequence_parallel
    # The default varlen backend is rewritten to the XPU/generic SDPA family.
    assert _count(config.model, VarlenInnerAttention.Config) == 64
    assert _count(config.model, FlexInnerAttention.Config) == 0


def test_qwen3_30b_a3b_ep2_is_config_validated_multinode_variant():
    config = modern_pretrain.qwen3_30b_a3b_2k_ep2()
    assert config.training.num_tokens_per_microbatch_per_dp_rank == 2048
    assert config.parallelism.tensor_parallel_degree == 2
    assert config.parallelism.pipeline_parallel_degree == 1
    assert config.parallelism.expert_parallel_degree == 2
    assert config.parallelism.enable_sequence_parallel
    # The default varlen backend is rewritten to the XPU/generic SDPA family.
    assert _count(config.model, VarlenInnerAttention.Config) == 48
    assert _count(config.model, FlexInnerAttention.Config) == 0
