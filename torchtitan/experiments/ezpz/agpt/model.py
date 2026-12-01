# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""agpt model class.

agpt reuses Llama3's architecture verbatim but needs a sharding hook that
knows about the optional QK-Norm sub-module. We subclass Llama3Model to
override the sharding-config setter; everything else (forward, init,
weight-tying, etc.) is inherited.
"""

from dataclasses import dataclass

import spmd_types as spmd
import torch

from torchtitan.experiments.torchft.diloco import fragment_llm
from torchtitan.models.base.model import FlopsEstimator
from torchtitan.models.base.module import Module
from torchtitan.models.common.attention import Attention, AttentionMetadataMap
from torchtitan.models.common.flops import active_parameter_flops_per_token
from torchtitan.models.llama3.model import Llama3Model

from .state_dict_adapter import AgptStateDictAdapter


class AgptModel(Llama3Model):
    """Llama3 with agpt's QK-Norm-aware sharding and ezpz's parallelize."""

    state_dict_adapter_cls = AgptStateDictAdapter
    _fragment = staticmethod(fragment_llm)

    def parallelize(self, **kwargs):
        """Apply the ordered ezpz parallelization lifecycle.

        Mirrors ``BaseModel.parallelize`` (local compile -> SPMD sharding ->
        activation remat -> FSDP) with ezpz's FSDP grouping, native-DDP skip and
        optional fp32 norm groups in ``parallelize_llama``.
        """
        from .parallelize import parallelize_llama

        parallelism_context = kwargs["parallelism_context"]
        with parallelism_context.activate_spmd():
            return parallelize_llama(self, **kwargs)

    @dataclass(kw_only=True, slots=True)
    class Config(Llama3Model.Config):
        def update_from_config(
            self,
            *,
            config,
            **kwargs,
        ) -> None:
            """Re-apply SP sharding and CP attention for the final parallelism.

            Upstream bakes sharding into the model config at construction
            time (``build_model_config(parallelism=...)``); ezpz flavors are
            prebuilt templates, so the CLI-resolved ``enable_sequence_parallel``
            is applied here, including QK-Norm sharding.
            """
            from torchtitan.experiments.ezpz.agpt.sharding import (
                set_agpt_sharding_config,
            )

            set_agpt_sharding_config(
                self,
                enable_sp=config.parallelism.enable_sequence_parallel,
            )
            # Same template problem for context parallelism: the CLI sets
            # context_parallel_degree after the flavor is built, and the
            # parent validator requires CP inner attention when it is > 1.
            if config.parallelism.context_parallel_degree > 1:
                from torchtitan.config.transform import ContextParallelTransform
                from torchtitan.experiments.ezpz.agpt import AGPT_CP_INNER_ATTENTION
                from torchtitan.experiments.ezpz.agpt.mup import MUP_CP_INNER_ATTENTION

                ContextParallelTransform(
                    inner_attention_map={
                        **AGPT_CP_INNER_ATTENTION,
                        **MUP_CP_INNER_ATTENTION,
                    }
                ).transform(self)


# T: packed token positions, D: model width
class LoopedAgptModel(AgptModel):
    """Apply the same decoder block stack multiple times before the LM head."""

    state_dict_adapter_cls = None

    @dataclass(kw_only=True, slots=True)
    class Config(AgptModel.Config):
        num_loops: int

        def __post_init__(self) -> None:
            AgptModel.Config.__post_init__(self)
            if self.num_loops < 2:
                raise ValueError("Looped AGPT requires at least two passes.")

        def update_from_config(self, *, config, **kwargs) -> None:
            if config.parallelism.pipeline_parallel_degree != 1:
                raise ValueError("Looped AGPT requires pipeline_parallel_degree=1.")
            checkpointer = config.checkpointer
            if checkpointer is not None and (
                checkpointer.initial_load_in_hf or checkpointer.last_save_in_hf
            ):
                raise ValueError("Looped AGPT requires native checkpoints.")
            AgptModel.Config.update_from_config(self, config=config, **kwargs)

        def build_flops_estimator(
            self,
            model: Module,
            *,
            seq_len: int,
            excluded_submodules: tuple[Module | None, ...] = (),
        ) -> FlopsEstimator:
            single_pass = AgptModel.Config.build_flops_estimator(
                self,
                model,
                seq_len=seq_len,
                excluded_submodules=excluded_submodules,
            )
            assert isinstance(model, LoopedAgptModel)
            block_flops = active_parameter_flops_per_token(
                model.layers, excluded_submodules=excluded_submodules
            )
            attention_flops = sum(
                attention.flops_per_token(seq_len)
                for _, attention, _, _ in self.traverse(Attention.Config)
            )
            extra_flops_per_token = (self.num_loops - 1) * (
                block_flops + attention_flops
            )
            return lambda inputs: (
                single_pass(inputs) + extra_flops_per_token * inputs["input"].numel()
            )

    def forward_embeddings(
        self,
        h_TD: torch.Tensor,
        positions: torch.Tensor | None = None,
        attention_metadata: AttentionMetadataMap | None = None,
        *,
        padding_mask: torch.Tensor | None = None,
        aux_loss_denominators: torch.Tensor | None = None,
    ) -> torch.Tensor:
        with spmd.no_typecheck():
            aux_loss_denominator = (
                None if aux_loss_denominators is None else aux_loss_denominators[0]
            )

        for _ in range(self.config.num_loops):
            for layer in self.layers.values():
                layer_attention_metadata = (
                    None
                    if attention_metadata is None
                    else attention_metadata.get(type(layer.attention.inner_attention))
                )
                h_TD = layer(
                    h_TD,
                    layer_attention_metadata,
                    positions,
                    padding_mask=padding_mask,
                    aux_loss_denominator=aux_loss_denominator,
                )

        h_TD = self._pre_lm_head_norm_and_gather(h_TD)
        return h_TD if self._skip_lm_head else self.lm_head(h_TD)
