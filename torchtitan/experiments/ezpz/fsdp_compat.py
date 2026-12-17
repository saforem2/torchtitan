# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""Import shim for the FSDP mesh resolvers.

Upstream `601cf4d23` (#4217, 2026-08-19) deleted
`torchtitan/distributed/full_dtensor.py`; `resolve_fsdp_mesh` and
`resolve_sparse_fsdp_mesh` live in `torchtitan/distributed/fsdp.py`.

Polaris fallback: on torch builds that lack the spmd_types FSDP consumer
(da19cbd78, plain->DTensor conversion), passing dp_mesh_dims crashes with
"all parameters must be DTensors". This wrapper detects that torch and
returns dp_mesh_dims=None so callers fall back to legacy plain-tensor FSDP.
"""

from __future__ import annotations

from torchtitan.distributed.fsdp import (
    resolve_fsdp_mesh as _resolve_fsdp_mesh_upstream,
    resolve_sparse_fsdp_mesh as _resolve_sparse_fsdp_mesh_upstream,
)


def _torch_has_spmd_consumer() -> bool:
    """Whether this torch can consume spmd_types annotations in FSDP."""
    try:
        from torch.distributed.fsdp._fully_shard._fsdp_param import FSDPParam

        return hasattr(FSDPParam, "_resolve_spmd_types_for_storage")
    except Exception:
        return False


def resolve_fsdp_mesh(parallel_dims, **kwargs):
    mesh, dims = _resolve_fsdp_mesh_upstream(parallel_dims, **kwargs)
    if dims is not None and not _torch_has_spmd_consumer():
        # Polaris 2.13 lacks da19cbd78 -> plain tensor ValueError if dims passed
        return mesh, None
    return mesh, dims


def resolve_sparse_fsdp_mesh(parallel_dims, **kwargs):
    mesh, dims = _resolve_sparse_fsdp_mesh_upstream(parallel_dims, **kwargs)
    if dims is not None and not _torch_has_spmd_consumer():
        return mesh, None
    return mesh, dims


__all__ = ["resolve_fsdp_mesh", "resolve_sparse_fsdp_mesh"]
