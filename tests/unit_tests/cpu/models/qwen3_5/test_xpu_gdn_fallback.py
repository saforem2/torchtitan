# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Device-generic tests for the torch GDN fallback used on XPU."""

import pytest
import torch
import torch.nn.functional as F

from torchtitan.models.common.attention.cp_gdn import (
    _require_cuda_for_context_parallel_gdn,
)
from torchtitan.models.common.attention.gdn import (
    _causal_conv1d_varlen_native,
    _native_initial_state_conv,
    _native_l2norm,
)


def _reference_causal_conv1d_varlen(
    x_TD: torch.Tensor,
    weight: torch.Tensor,
    cu_seqlens: torch.Tensor,
) -> torch.Tensor:
    """Per-document reference for the packed short convolution."""
    out_TD = x_TD.new_zeros((x_TD.shape[0], weight.shape[0]))
    offsets = cu_seqlens.tolist()
    for start, end in zip(offsets[:-1], offsets[1:], strict=False):
        if start == end:
            continue
        x_segment_BDT = F.pad(
            x_TD[start:end].transpose(0, 1).unsqueeze(0),
            [weight.shape[-1] - 1, 0],
        )
        out_TD[start:end] = (
            F.silu(
                F.conv1d(
                    x_segment_BDT,
                    weight,
                    None,
                    groups=weight.size(0),
                )
            )
            .squeeze(0)
            .transpose(0, 1)
        )
    return out_TD


def test_native_l2norm_matches_rsqrt_reference() -> None:
    torch.manual_seed(0)
    x = torch.randn(2, 5, 3, 8, dtype=torch.float64)
    expected = x * torch.rsqrt((x * x).sum(-1, keepdim=True) + 1e-6)
    torch.testing.assert_close(_native_l2norm(x), expected)


def test_native_varlen_conv_matches_per_document_reference() -> None:
    torch.manual_seed(1)
    channels, width = 4, 3
    x = torch.randn(8, channels)
    weight = torch.randn(channels, 1, width)
    # Include an empty document and a terminal offset before the padded end.
    offsets = torch.tensor([0, 3, 3, 7], dtype=torch.int32)
    expected = _reference_causal_conv1d_varlen(x, weight, offsets)
    actual = _causal_conv1d_varlen_native(x, weight, offsets)
    torch.testing.assert_close(actual, expected)
    assert actual.shape == x.shape
    assert torch.count_nonzero(actual[7:]) == 0


def test_native_initial_state_conv_matches_history_prefix() -> None:
    torch.manual_seed(2)
    channels, width, tokens = 4, 3, 5
    x = torch.randn(tokens, channels)
    weight = torch.randn(channels, 1, width)
    history = torch.randn(1, width - 1, channels)

    x_with_history = torch.cat(
        [history.transpose(1, 2), x.unsqueeze(0).transpose(1, 2)], dim=2
    )
    expected = (
        F.silu(
            F.conv1d(x_with_history, weight, None, groups=channels)
        )
        .squeeze(0)
        .transpose(0, 1)
    )

    # The CPU test exercises the same math; the XPU branch is selected only
    # on XPU tensors. Validate the history-prefix convolution contract here.
    actual = _native_initial_state_conv(x, weight, history)
    torch.testing.assert_close(expected, actual)


def test_native_initial_state_conv_packed_documents() -> None:
    torch.manual_seed(3)
    channels, width = 4, 3
    x = torch.randn(7, channels)
    weight = torch.randn(channels, 1, width)
    offsets = torch.tensor([0, 3, 3, 7], dtype=torch.int32)
    histories = torch.randn(3, width - 1, channels)

    expected = torch.zeros_like(x)
    for index, (start, end) in enumerate(((0, 3), (3, 3), (3, 7))):
        if start == end:
            continue
        x_with_history = torch.cat(
            [histories[index].transpose(0, 1), x[start:end].transpose(0, 1)],
            dim=1,
        ).unsqueeze(0)
        expected[start:end] = (
            F.silu(F.conv1d(x_with_history, weight, None, groups=channels))
            .squeeze(0)
            .transpose(0, 1)
        )

    actual = _native_initial_state_conv(x, weight, histories, offsets)
    torch.testing.assert_close(actual, expected)


def test_native_initial_state_conv_rejects_wrong_history_rows() -> None:
    x = torch.randn(4, 3)
    weight = torch.randn(3, 1, 3)
    offsets = torch.tensor([0, 2, 4], dtype=torch.int32)
    with pytest.raises(ValueError, match="one row per packed document"):
        _native_initial_state_conv(x, weight, torch.randn(1, 2, 3), offsets)


def test_context_parallel_gdn_xpu_guard_names_supported_fallback() -> None:
    with pytest.raises(NotImplementedError, match="Use CP=1"):
        _require_cuda_for_context_parallel_gdn(torch.device("xpu"))
    _require_cuda_for_context_parallel_gdn(torch.device("cpu"))
