# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""XPU attention transform for upstream model recipes.

Upstream language-model configs default to ``varlen`` attention, whose current
implementation dispatches to ``aten._flash_attention_forward``. That operator
is not implemented for XPU. The ezpz tree already carries the XPU SDPA inner
attention used by its production AGPT/MoE configs; this transform swaps only
full-attention varlen layers onto that implementation.

It intentionally does not touch sliding-window, MLA, GDN, or vision attention:
plain causal SDPA cannot represent their masks or state semantics.
"""

from dataclasses import dataclass, fields

import torch

from torchtitan.config.transform.base import ModelConfigTransform
from torchtitan.models.base.module import Module
from torchtitan.models.common.attention import VarlenInnerAttention

from torchtitan.experiments.ezpz.agpt import (
    EzpzScaledDotProductAttention,
    XPUScaledDotProductAttention,
)


@dataclass(kw_only=True, slots=True)
class XPUFullAttentionTransform(ModelConfigTransform):
    """Replace full-attention ``VarlenInnerAttention`` with XPU SDPA.

    The replacement keeps the source config's sharding metadata, so FSDP/TP
    layout decisions made by the model recipe remain intact.
    """

    def transform(self, model: Module.Config) -> Module.Config:
        target_cls = (
            XPUScaledDotProductAttention
            if hasattr(torch, "xpu") and torch.xpu.is_available()
            else EzpzScaledDotProductAttention
        )
        replaced = 0
        for _fqn, config, parent, attr in list(
            model.traverse(VarlenInnerAttention.Config)
        ):
            if type(config) is not VarlenInnerAttention.Config:
                # Includes SlidingWindowVarlenInnerAttention and any CP wrapper.
                continue
            if parent is None:
                raise ValueError(
                    "XPUFullAttentionTransform cannot replace a root config."
                )
            target_fields = {f.name for f in fields(target_cls.Config)}
            replacement = target_cls.Config(
                **{
                    f.name: getattr(config, f.name)
                    for f in fields(config)
                    if f.name in target_fields
                }
            )
            if isinstance(parent, list):
                parent[attr] = replacement
            else:
                setattr(parent, attr, replacement)
            replaced += 1
        if replaced == 0:
            raise ValueError(
                "XPUFullAttentionTransform found no full-attention "
                "VarlenInnerAttention.Config to replace."
            )
        return model
