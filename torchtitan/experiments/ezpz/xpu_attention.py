# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""XPU attention transform for upstream model recipes.

Upstream language-model configs default to ``varlen`` attention, whose current
implementation dispatches to ``aten._flash_attention_forward``. That operator
is not implemented for XPU. The ezpz tree already carries the XPU SDPA inner
attention used by its production AGPT/MoE configs; this transform swaps varlen
layers onto an SDPA implementation that consumes the same
``VarlenAttentionMetadata``.

The replacement builds a dense document-causal mask from the metadata's
cumulative sequence offsets and applies the configured sliding window. Plain
causal SDPA is not equivalent: it would let packed documents attend across
boundaries and would turn sliding-window layers into full attention.

It intentionally does not touch MLA, GDN, KDA, or vision attention: their
metadata and state semantics are not plain self-attention.
"""

from dataclasses import dataclass, fields, replace

import torch

from torchtitan.config.transform.base import ModelConfigTransform
from torchtitan.models.base.module import Module
from torchtitan.models.common.attention import (
    create_varlen_metadata_for_document,
    SlidingWindowVarlenInnerAttention,
    VarlenAttentionMetadata,
    VarlenInnerAttention,
)

from torchtitan.experiments.ezpz.agpt import (
    EzpzScaledDotProductAttention,
    XPUScaledDotProductAttention,
)


def _segment_ids(cu_seq: torch.Tensor, total: int) -> torch.Tensor:
    """Map each token index to its packed segment from cumulative offsets."""
    lengths = (cu_seq[1:] - cu_seq[:-1]).clamp_min(0)
    return torch.repeat_interleave(
        torch.arange(lengths.numel(), device=cu_seq.device), lengths
    )[:total]


def _varlen_attention_mask(
    metadata: VarlenAttentionMetadata,
    *,
    q_tokens: int,
    k_tokens: int,
    device: torch.device,
) -> torch.Tensor:
    """Build the dense mask equivalent to varlen causal/windowed attention."""
    cu_seq_q = metadata.cu_seq_q.to(device=device, dtype=torch.int64)
    cu_seq_k = metadata.cu_seq_k.to(device=device, dtype=torch.int64)
    q_segments = _segment_ids(cu_seq_q, q_tokens)
    k_segments = (
        q_segments
        if metadata.cu_seq_k is metadata.cu_seq_q and q_tokens == k_tokens
        else _segment_ids(cu_seq_k, k_tokens)
    )
    q_index = torch.arange(q_tokens, device=device)
    k_index = torch.arange(k_tokens, device=device)
    q_pos = q_index - cu_seq_q[q_segments]
    k_pos = k_index - cu_seq_k[k_segments]

    allowed = q_segments[:, None] == k_segments[None, :]
    left, right = metadata.window_size
    if left >= 0:
        allowed &= q_pos[:, None] - k_pos[None, :] <= left
    if right >= 0:
        allowed &= k_pos[None, :] - q_pos[:, None] <= right
    return allowed


class _VarlenSDPAMixin:
    """Adapt an ezpz SDPA inner attention to ``VarlenAttentionMetadata``."""

    def forward(
        self,
        q_THK: torch.Tensor,
        k_THK: torch.Tensor,
        v_THV: torch.Tensor,
        *,
        attention_metadata: VarlenAttentionMetadata | None = None,
        scale: float | None = None,
        enable_gqa: bool = False,
        is_causal: bool = True,
        **kwargs,
    ) -> torch.Tensor:
        if not isinstance(attention_metadata, VarlenAttentionMetadata):
            raise TypeError(
                f"{type(self).__name__} requires VarlenAttentionMetadata, got "
                f"{type(attention_metadata).__name__}"
            )
        if q_THK.ndim == 3:
            was_flat = True
            q_tokens = q_THK.shape[0]
        elif q_THK.ndim == 4 and q_THK.shape[0] == 1:
            was_flat = False
            q_tokens = q_THK.shape[1]
        else:
            raise ValueError(
                "Varlen SDPA expects [T, H, D] or [1, T, H, D] input, got "
                f"{tuple(q_THK.shape)}"
            )
        if k_THK.ndim != q_THK.ndim:
            raise ValueError(
                "Varlen SDPA expects q and k to have the same rank, got "
                f"{q_THK.ndim} and {k_THK.ndim}"
            )
        k_tokens = k_THK.shape[0] if k_THK.ndim == 3 else k_THK.shape[1]
        attn_mask = _varlen_attention_mask(
            attention_metadata,
            q_tokens=q_tokens,
            k_tokens=k_tokens,
            device=q_THK.device,
        )
        # Keep the whole packed microbatch as one sequence. Reshaping into
        # independent fixed-length rows would incorrectly block a document
        # that spans a row boundary.
        q = q_THK.unsqueeze(0) if was_flat else q_THK
        k = k_THK.unsqueeze(0) if was_flat else k_THK
        v = v_THV.unsqueeze(0) if was_flat else v_THV
        out = super().forward(
            q,
            k,
            v,
            scale=scale,
            enable_gqa=enable_gqa,
            is_causal=is_causal,
            attn_mask=attn_mask,
            **kwargs,
        )
        return out.squeeze(0) if was_flat else out


def _build_varlen_metadata(
    positions: torch.Tensor,
    *,
    padding_mask: torch.Tensor | None = None,
    max_num_documents: int | None = None,
    max_context_length: int | None = None,
    window_size: tuple[int, int] = (-1, 0),
) -> VarlenAttentionMetadata:
    metadata = create_varlen_metadata_for_document(
        positions,
        padding_mask=padding_mask,
        max_num_documents=max_num_documents,
        max_context_length=max_context_length,
    )
    if window_size != (-1, 0):
        metadata = replace(metadata, window_size=window_size)
    return metadata


class VarlenEzpzScaledDotProductAttention(
    _VarlenSDPAMixin, EzpzScaledDotProductAttention
):
    """Ezpz SDPA with packed-document semantics."""

    @dataclass(kw_only=True, slots=True)
    class Config(VarlenInnerAttention.Config):
        def build_attention_metadata(
            self,
            positions: torch.Tensor,
            *,
            padding_mask: torch.Tensor | None = None,
            max_num_documents: int | None = None,
            max_context_length: int | None = None,
        ) -> VarlenAttentionMetadata:
            return _build_varlen_metadata(
                positions,
                padding_mask=padding_mask,
                max_num_documents=max_num_documents,
                max_context_length=max_context_length,
            )


class VarlenXPUScaledDotProductAttention(
    _VarlenSDPAMixin, XPUScaledDotProductAttention
):
    """XPU SDPA with packed-document semantics."""

    @dataclass(kw_only=True, slots=True)
    class Config(VarlenInnerAttention.Config):
        def build_attention_metadata(
            self,
            positions: torch.Tensor,
            *,
            padding_mask: torch.Tensor | None = None,
            max_num_documents: int | None = None,
            max_context_length: int | None = None,
        ) -> VarlenAttentionMetadata:
            return _build_varlen_metadata(
                positions,
                padding_mask=padding_mask,
                max_num_documents=max_num_documents,
                max_context_length=max_context_length,
            )


class SlidingWindowVarlenEzpzScaledDotProductAttention(
    _VarlenSDPAMixin, EzpzScaledDotProductAttention
):
    """Sliding-window ezpz SDPA; ``is_full_attention`` is false."""

    @dataclass(kw_only=True, slots=True)
    class Config(SlidingWindowVarlenInnerAttention.Config):
        def build_attention_metadata(
            self,
            positions: torch.Tensor,
            *,
            padding_mask: torch.Tensor | None = None,
            max_num_documents: int | None = None,
            max_context_length: int | None = None,
        ) -> VarlenAttentionMetadata:
            return _build_varlen_metadata(
                positions,
                padding_mask=padding_mask,
                max_num_documents=max_num_documents,
                max_context_length=max_context_length,
                window_size=(self.sliding_window_size - 1, 0),
            )


class SlidingWindowVarlenXPUScaledDotProductAttention(
    _VarlenSDPAMixin, XPUScaledDotProductAttention
):
    """Sliding-window XPU SDPA; ``is_full_attention`` is false."""

    @dataclass(kw_only=True, slots=True)
    class Config(SlidingWindowVarlenInnerAttention.Config):
        def build_attention_metadata(
            self,
            positions: torch.Tensor,
            *,
            padding_mask: torch.Tensor | None = None,
            max_num_documents: int | None = None,
            max_context_length: int | None = None,
        ) -> VarlenAttentionMetadata:
            return _build_varlen_metadata(
                positions,
                padding_mask=padding_mask,
                max_num_documents=max_num_documents,
                max_context_length=max_context_length,
                window_size=(self.sliding_window_size - 1, 0),
            )


def _copy_common_fields(source, target_cls):
    target_fields = {f.name for f in fields(target_cls)}
    return {
        f.name: getattr(source, f.name)
        for f in fields(source)
        if f.name in target_fields
    }


@dataclass(kw_only=True, slots=True)
class XPUFullAttentionTransform(ModelConfigTransform):
    """Replace varlen attention with metadata-preserving XPU/generic SDPA.

    Full-attention layers keep their sharding metadata. Sliding-window layers
    are replaced by the matching sliding-window SDPA class. Other attention
    families (MLA, GDN, KDA, CP wrappers) are left untouched.
    """

    def transform(self, model: Module.Config) -> Module.Config:
        use_xpu = hasattr(torch, "xpu") and torch.xpu.is_available()
        full_cls = (
            VarlenXPUScaledDotProductAttention
            if use_xpu
            else VarlenEzpzScaledDotProductAttention
        )
        sliding_cls = (
            SlidingWindowVarlenXPUScaledDotProductAttention
            if use_xpu
            else SlidingWindowVarlenEzpzScaledDotProductAttention
        )

        replaced = 0
        for _fqn, config, parent, attr in list(
            model.traverse(VarlenInnerAttention.Config)
        ):
            if type(config) is VarlenInnerAttention.Config:
                target_cls = full_cls
            elif type(config) is SlidingWindowVarlenInnerAttention.Config:
                target_cls = sliding_cls
            else:
                # Includes CP wrappers and other varlen specializations.
                continue
            if parent is None:
                raise ValueError(
                    "XPUFullAttentionTransform cannot replace a root config."
                )
            replacement = target_cls.Config(
                **_copy_common_fields(config, target_cls.Config)
            )
            if isinstance(parent, list):
                parent[attr] = replacement
            else:
                setattr(parent, attr, replacement)
            replaced += 1
        if replaced == 0:
            raise ValueError(
                "XPUFullAttentionTransform found no varlen attention "
                "configuration it can replace."
            )
        return model


__all__ = [
    "SlidingWindowVarlenEzpzScaledDotProductAttention",
    "SlidingWindowVarlenXPUScaledDotProductAttention",
    "VarlenEzpzScaledDotProductAttention",
    "VarlenXPUScaledDotProductAttention",
    "XPUFullAttentionTransform",
]
