# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""XPU attention replacement must preserve varlen and sharding semantics."""

from types import SimpleNamespace

import pytest
import torch

from torchtitan.experiments.ezpz.agpt import (
    EzpzScaledDotProductAttention,
    set_ezpz_max_context_length,
    XPUScaledDotProductAttention,
)
from torchtitan.experiments.ezpz.xpu_attention import (
    _varlen_attention_mask,
    SlidingWindowVarlenEzpzScaledDotProductAttention,
    SlidingWindowVarlenXPUScaledDotProductAttention,
    VarlenEzpzScaledDotProductAttention,
    VarlenXPUScaledDotProductAttention,
    XPUFullAttentionTransform,
)
from torchtitan.models.common.attention import (
    create_varlen_metadata_for_document,
    FlexInnerAttention,
    SlidingWindowFlexInnerAttention,
    SlidingWindowVarlenInnerAttention,
    VarlenInnerAttention,
)


def _model_with(*entries):
    return SimpleNamespace(
        traverse=lambda _config_cls: iter(entries),
    )


@pytest.mark.parametrize(
    "source, target_types",
    [
        (
            VarlenInnerAttention.Config(preserve_dtype_params=("weight",)),
            (
                VarlenEzpzScaledDotProductAttention.Config,
                VarlenXPUScaledDotProductAttention.Config,
            ),
        ),
        (
            SlidingWindowVarlenInnerAttention.Config(
                sliding_window_size=128,
                preserve_dtype_params=("weight",),
            ),
            (
                SlidingWindowVarlenEzpzScaledDotProductAttention.Config,
                SlidingWindowVarlenXPUScaledDotProductAttention.Config,
            ),
        ),
    ],
)
def test_replaces_varlen_and_preserves_fields(source, target_types):
    parent = SimpleNamespace(inner_attention=source)
    model = _model_with(
        ("layers.0.attention.inner_attention", source, parent, "inner_attention"),
    )

    XPUFullAttentionTransform().transform(model)

    replacement = parent.inner_attention
    assert isinstance(replacement, target_types)
    assert replacement.preserve_dtype_params == ("weight",)
    if isinstance(source, SlidingWindowVarlenInnerAttention.Config):
        assert replacement.sliding_window_size == 128
        assert not replacement.is_full_attention
    else:
        assert replacement.is_full_attention


def test_replaces_all_varlen_layers():
    full = VarlenInnerAttention.Config()
    sliding = SlidingWindowVarlenInnerAttention.Config(sliding_window_size=4)
    model = _model_with(
        ("layers.0", full, SimpleNamespace(inner_attention=full), "inner_attention"),
        (
            "layers.1",
            sliding,
            SimpleNamespace(inner_attention=sliding),
            "inner_attention",
        ),
    )
    XPUFullAttentionTransform().transform(model)


def test_raises_when_no_varlen_layer_exists():
    other = SimpleNamespace()
    model = _model_with(
        ("layers.0.attention.inner_attention", other, SimpleNamespace(), "x"),
    )
    # The actual traversal only yields VarlenInnerAttention.Config instances.
    model.traverse = lambda _cls: iter(())
    with pytest.raises(ValueError, match="no varlen"):
        XPUFullAttentionTransform().transform(model)


def _reference_attention(q, k, v, positions, window_size=None):
    """Explicit float64 per-document attention for small test tensors."""
    q = q.double()
    k = k.double()
    v = v.double()
    scale = q.shape[-1] ** -0.5
    out = torch.empty_like(v)
    for i in range(q.shape[0]):
        # Document starts are positions == 0; use the last one at/before i.
        starts = torch.where(positions[: i + 1] == 0)[0]
        start = starts[-1]
        idx = torch.arange(start, i + 1)
        if window_size is not None:
            idx = idx[i - idx < window_size]
        # q[i]: [H, D]; k[idx]: [N, H, D]; attend per head.
        scores = (q[i].unsqueeze(1) @ k[idx].permute(1, 2, 0)) * scale
        probs = torch.softmax(scores, dim=-1)
        out[i] = (probs @ v[idx].permute(1, 0, 2)).squeeze(1)
    return out


def test_dense_mask_matches_packed_document_reference():
    # One document spans the 4-token packed-row boundary; a reshape-based
    # implementation would incorrectly block token 4 from token 3.
    set_ezpz_max_context_length(4)
    torch.manual_seed(0)
    positions = torch.tensor([0, 1, 2, 3, 4, 5])
    q = torch.randn(6, 2, 4)
    k = torch.randn(6, 2, 4)
    v = torch.randn(6, 2, 4)
    metadata = create_varlen_metadata_for_document(positions)
    allowed = _varlen_attention_mask(
        metadata, q_tokens=6, k_tokens=6, device=q.device
    )
    assert allowed.dtype == torch.bool
    assert allowed[4, 3]
    assert allowed[5, 0]
    assert not allowed[0, 1]

    out = VarlenEzpzScaledDotProductAttention.Config().build()(
        q, k, v, attention_metadata=metadata
    )
    expected = _reference_attention(q, k, v, positions)
    torch.testing.assert_close(out.double(), expected, rtol=1e-6, atol=1e-6)


def test_dense_mask_separates_packed_documents():
    set_ezpz_max_context_length(4)
    torch.manual_seed(0)
    positions = torch.tensor([0, 1, 2, 3, 0, 1])
    q = torch.randn(6, 2, 4)
    k = torch.randn(6, 2, 4)
    v = torch.randn(6, 2, 4)
    metadata = create_varlen_metadata_for_document(positions)
    allowed = _varlen_attention_mask(
        metadata, q_tokens=6, k_tokens=6, device=positions.device
    )
    assert not allowed[3, 4]
    assert not allowed[4, 3]
    assert allowed[3, 0]

    out = VarlenEzpzScaledDotProductAttention.Config().build()(
        q, k, v, attention_metadata=metadata
    )
    expected = _reference_attention(q, k, v, positions)
    torch.testing.assert_close(out.double(), expected, rtol=1e-6, atol=1e-6)


def test_dense_mask_matches_sliding_window_reference():
    set_ezpz_max_context_length(4)
    torch.manual_seed(1)
    positions = torch.tensor([0, 1, 2, 3, 4, 0, 1, 2])
    q = torch.randn(8, 2, 4)
    k = torch.randn(8, 2, 4)
    v = torch.randn(8, 2, 4)
    config = SlidingWindowVarlenEzpzScaledDotProductAttention.Config(
        sliding_window_size=3
    )
    metadata = config.build_attention_metadata(positions)
    assert metadata.window_size == (2, 0)

    out = config.build()(q, k, v, attention_metadata=metadata)
    expected = _reference_attention(q, k, v, positions, window_size=3)
    torch.testing.assert_close(out.double(), expected, rtol=1e-6, atol=1e-6)


def test_flat_masked_sdpa_matches_explicit_reference():
    """The ezpz wrapper must accept a full [T, T] mask and match SDPA."""
    set_ezpz_max_context_length(5)
    torch.manual_seed(2)
    tokens, heads, dim = 5, 2, 4
    q = torch.randn(tokens, heads, dim)
    k = torch.randn(tokens, heads, dim)
    v = torch.randn(tokens, heads, dim)
    allowed = torch.tril(torch.ones(tokens, tokens, dtype=torch.bool))
    out = EzpzScaledDotProductAttention.Config().build()(
        q, k, v, attn_mask=allowed
    )
    expected = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(0, 1).unsqueeze(0),
        k.transpose(0, 1).unsqueeze(0),
        v.transpose(0, 1).unsqueeze(0),
        attn_mask=allowed,
    ).squeeze(0).transpose(0, 1)
    torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-6)


def test_flex_attention_matches_packed_document_reference(monkeypatch):
    """Upstream packed-document FlexAttention must match explicit attention."""
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention
    import torchtitan.models.common.attention.attention as attention_module

    # Run the real BlockMask construction and flex math eagerly so the test
    # does not require a GPU compiler. The compiled XPU path is covered by the
    # hardware smoke and microbenchmark.
    monkeypatch.setattr(attention_module, "create_attention_mask", create_block_mask)
    monkeypatch.setattr(
        FlexInnerAttention,
        "_compiled_flex_attn",
        staticmethod(flex_attention),
    )
    torch.manual_seed(0)
    positions = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3])
    q = torch.randn(8, 2, 4)
    k = torch.randn(8, 2, 4)
    v = torch.randn(8, 2, 4)
    config = FlexInnerAttention.Config(block_size=4)
    metadata = config.build_attention_metadata(positions)

    with torch.no_grad():
        out = config.build()(q, k, v, attention_metadata=metadata)
    expected = _reference_attention(q, k, v, positions)
    torch.testing.assert_close(out.double(), expected, rtol=1e-6, atol=1e-6)


def test_flex_sliding_window_matches_packed_document_reference(monkeypatch):
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention
    import torchtitan.models.common.attention.attention as attention_module

    monkeypatch.setattr(attention_module, "create_attention_mask", create_block_mask)
    monkeypatch.setattr(
        FlexInnerAttention,
        "_compiled_flex_attn",
        staticmethod(flex_attention),
    )
    torch.manual_seed(1)
    positions = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3])
    q = torch.randn(8, 2, 4)
    k = torch.randn(8, 2, 4)
    v = torch.randn(8, 2, 4)
    config = SlidingWindowFlexInnerAttention.Config(
        block_size=4, sliding_window_size=3
    )
    metadata = config.build_attention_metadata(positions)

    with torch.no_grad():
        out = config.build()(q, k, v, attention_metadata=metadata)
    expected = _reference_attention(q, k, v, positions, window_size=3)
    torch.testing.assert_close(out.double(), expected, rtol=1e-6, atol=1e-6)
