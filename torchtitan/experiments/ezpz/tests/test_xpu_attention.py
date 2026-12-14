# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""XPU full-attention replacement must preserve model semantics and sharding."""

from types import SimpleNamespace

import pytest

from torchtitan.experiments.ezpz.agpt import (
    EzpzScaledDotProductAttention,
    XPUScaledDotProductAttention,
)
from torchtitan.experiments.ezpz.xpu_attention import XPUFullAttentionTransform
from torchtitan.models.common.attention import (
    SlidingWindowVarlenInnerAttention,
    VarlenInnerAttention,
)


def _model_with(*entries):
    return SimpleNamespace(
        traverse=lambda _config_cls: iter(entries),
    )


def test_replaces_only_full_attention_and_preserves_fields():
    full = VarlenInnerAttention.Config(preserve_dtype_params=("weight",))
    sliding = SlidingWindowVarlenInnerAttention.Config(
        sliding_window_size=128,
        preserve_dtype_params=("weight",),
    )
    full_parent = SimpleNamespace(inner_attention=full)
    sliding_parent = SimpleNamespace(inner_attention=sliding)
    model = _model_with(
        ("layers.0.attention.inner_attention", full, full_parent, "inner_attention"),
        (
            "layers.1.attention.inner_attention",
            sliding,
            sliding_parent,
            "inner_attention",
        ),
    )

    XPUFullAttentionTransform().transform(model)

    replacement = full_parent.inner_attention
    assert isinstance(
        replacement,
        (
            EzpzScaledDotProductAttention.Config,
            XPUScaledDotProductAttention.Config,
        ),
    )
    assert replacement.preserve_dtype_params == ("weight",)
    assert sliding_parent.inner_attention is sliding


def test_raises_when_no_full_attention_layer_exists():
    sliding = SlidingWindowVarlenInnerAttention.Config(sliding_window_size=128)
    parent = SimpleNamespace(inner_attention=sliding)
    model = _model_with(
        ("layers.0.attention.inner_attention", sliding, parent, "inner_attention"),
    )

    with pytest.raises(ValueError, match="no full-attention"):
        XPUFullAttentionTransform().transform(model)
