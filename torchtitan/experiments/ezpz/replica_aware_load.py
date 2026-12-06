# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""DCP load that reads HSDP-replicated tensors once per shard group.

Under HSDP (``dp_replicate > 1``) every replica of a shard needs the same
checkpoint chunk, and ``dcp.load`` has each rank read its own copy. At 4B v2
512N (``dp_shard=12``, ``dp_replicate=512``) that reads the 56.85 GB of model
and optimizer state 512 times (~29 TB) and stalls past the idle watchdog; the
10B reads ~59 TB. An FSDP-only checkpoint (2B 512N) reads each byte once.

``ReplicaAwareLoadPlanner`` keeps each replicated tensor's read only on the
rank at coordinate 0 of that tensor's ``dp_replicate`` group and drops it
elsewhere;
``broadcast_replicas`` then broadcasts those local shards along
``dp_replicate``. Every rank still joins DCP planning, so no subset process
group is needed. Tensors that are not DTensors replicated over
``dp_replicate`` load normally on every rank.

Use ``replica_aware_dcp_load`` rather than the planner alone: ``dcp.load``
calls ``load_state_dict`` on Stateful entries (the optimizer container) before
it returns, so the broadcast has to happen between the read and that call.
``ReplicaAwareCheckpointManager`` routes the native (non-HF) checkpoint load
through it.
"""

from __future__ import annotations

import dataclasses
import datetime

from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint import DefaultLoadPlanner
from torch.distributed.checkpoint.planner import LoadPlan
from torch.distributed.checkpoint.stateful import Stateful
from torch.distributed.checkpoint.storage import StorageReader
from torch.distributed.tensor import DTensor, Replicate

from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.components.checkpointer.base import MODEL
from torchtitan.experiments.ezpz.logging import logger
from torchtitan.tools import filesystem

_REPLICATE_AXIS = "dp_replicate"

# Gloo group for DCP's coordination collectives (key/plan/result object
# gathers), created on the first load. TODO: workaround for the 20B load at
# 4N on XCCL, where the non-reading replicas wait in DCP's read-phase
# all_gather (payload None, a few bytes) for the whole ~27 min read and died
# there; that XCCL did not survive the wait is unverified. This is not the
# oneCCL >= 32 MiB unaligned allgather bug
# (https://github.com/argonne-lcf/AuroraBugTracking/issues/203). Drop once a
# 20B load completes on XCCL coordination.
_dcp_coordination_group: dist.ProcessGroup | None = None


def _replicated_over_axis(value: Any, axis: str) -> bool:
    """True for a DTensor replicated over a multi-rank ``axis`` of its mesh."""
    if not isinstance(value, DTensor):
        return False
    names = value.device_mesh.mesh_dim_names or ()
    if axis not in names:
        return False
    index = names.index(axis)
    if value.device_mesh.size(index) <= 1:
        return False
    return isinstance(value.placements[index], Replicate)


class ReplicaAwareLoadPlanner(DefaultLoadPlanner):
    """``DefaultLoadPlanner`` that reads ``dp_replicate``-replicated tensors once."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._replicated_fqns: list[str] = []

    def create_local_plan(self) -> LoadPlan:
        plan = super().create_local_plan()
        # Same list on every rank (sorted, rank-independent) so the broadcasts
        # in broadcast_replicas() line up across the replicate group.
        self._replicated_fqns = sorted(
            fqn
            for fqn, value in self.state_dict.items()
            if _replicated_over_axis(value, _REPLICATE_AXIS)
        )
        if not dist.is_initialized() or dist.get_rank() == 0:
            # Logged even when zero match: a mesh without an axis named
            # dp_replicate (e.g. a folded dp axis) disables this path, and every
            # replica then reads its own copy again.
            logger.info(
                "replica-aware load: %d tensors replicated over %s",
                len(self._replicated_fqns),
                _REPLICATE_AXIS,
            )
        # Decide per tensor: each rank keeps the read only where it is rank 0 of
        # that tensor's own replicate group, which is the broadcast source below.
        skip = {
            fqn
            for fqn in self._replicated_fqns
            if self.state_dict[fqn].device_mesh.get_local_rank(_REPLICATE_AXIS) != 0
        }
        if not skip:
            return plan
        return dataclasses.replace(
            plan, items=[item for item in plan.items if item.dest_index.fqn not in skip]
        )

    def broadcast_replicas(self) -> None:
        """Broadcast the skipped local shards from ``dp_replicate`` rank 0."""
        if not self._replicated_fqns:
            return
        num_bytes = 0
        for fqn in self._replicated_fqns:
            value = self.state_dict[fqn]
            group = value.device_mesh.get_group(_REPLICATE_AXIS)
            local = value.to_local()
            buffer = local if local.is_contiguous() else local.contiguous()
            dist.broadcast(buffer, src=dist.get_global_rank(group, 0), group=group)
            if buffer is not local:
                local.copy_(buffer)
            num_bytes += buffer.numel() * buffer.element_size()
        if dist.get_rank() == 0:
            logger.info(
                "replica-aware load: %d tensors read once per %s group and "
                "broadcast (%.2f GB local on rank 0)",
                len(self._replicated_fqns),
                _REPLICATE_AXIS,
                num_bytes / 1e9,
            )
        if torch.accelerator.is_available():
            torch.accelerator.synchronize()


def replica_aware_dcp_load(
    state_dict: dict[str, Any],
    *,
    storage_reader: StorageReader,
    allow_partial_load: bool = False,
) -> None:
    """``dcp.load`` that reads ``dp_replicate``-replicated tensors once.

    Mirrors ``dcp.load``'s Stateful handling so the broadcast lands before
    each Stateful's ``load_state_dict``. Updates ``state_dict`` in place.
    DCP's coordination collectives run on a gloo group; the replica broadcast
    stays on the default (XCCL) group.
    """
    global _dcp_coordination_group
    if _dcp_coordination_group is None and dist.is_initialized():
        # Non-reading replicas wait in DCP's "read" gather for the whole read
        # phase (production 20B-256 loads took ~2,400 s at 256N; gloo's 30 min
        # default timed out at 4N), so allow 2 h.
        _dcp_coordination_group = dist.new_group(
            backend="gloo", timeout=datetime.timedelta(hours=2)
        )
    stateful = {k: v for k, v in state_dict.items() if isinstance(v, Stateful)}
    plain = {k: (v.state_dict() if k in stateful else v) for k, v in state_dict.items()}
    planner = ReplicaAwareLoadPlanner(allow_partial_load=allow_partial_load)
    dcp.load(
        plain,
        storage_reader=storage_reader,
        planner=planner,
        process_group=_dcp_coordination_group,
    )
    planner.broadcast_replicas()
    for key, value in state_dict.items():
        if key in stateful:
            value.load_state_dict(plain[key])
        else:
            state_dict[key] = plain[key]


def _storage_reader(checkpoint_id: str) -> StorageReader:
    # TODO: duplicates core's private _native_storage_reader; keep in sync on
    # upstream syncs (see ReplicaAwareCheckpointManager).
    if filesystem.is_remote(checkpoint_id):
        from torch.distributed.checkpoint._fsspec_filesystem import FsspecReader

        return FsspecReader(checkpoint_id)
    return dcp.FileSystemReader(checkpoint_id)


class ReplicaAwareCheckpointManager(CheckpointManager):
    """``CheckpointManager`` whose native checkpoint load is replica-aware.

    Only the non-HF branch of ``_load_checkpoint`` differs from core: it calls
    ``replica_aware_dcp_load`` where core calls ``dcp.load``. HF loads go to
    core unchanged.

    TODO: the non-HF branch below is a copy of core
    ``CheckpointManager._load_checkpoint``
    (``torchtitan/components/checkpointer/dcp.py``). Upstream changes to that
    branch do not reach this copy; re-diff it on every upstream sync. The real
    fix is a DCP load option that reads replicated shards once and broadcasts
    them. Upstream issue drafted, not yet filed:
    docs/upstream-issues/dcp_replicated_read_amplification.md (#114).
    """

    @dataclass(kw_only=True, slots=True)
    class Config(CheckpointManager.Config):
        pass

    def _load_checkpoint(
        self,
        states: dict[str, Any],
        checkpoint_id: str,
        *,
        from_hf: bool,
        from_quantized: bool,
    ) -> None:
        if from_hf:
            super()._load_checkpoint(
                states, checkpoint_id, from_hf=from_hf, from_quantized=from_quantized
            )
            return
        state_dict = self._flattened_model_states_sd(states)
        storage_reader = _storage_reader(checkpoint_id)
        if self.sd_adapter is None:
            replica_aware_dcp_load(state_dict, storage_reader=storage_reader)
        else:
            from torchtitan.components.checkpointer.legacy_native_dcp import (
                prepare_legacy_native_load,
            )

            checkpoint_metadata = storage_reader.read_metadata().state_dict_metadata
            model_keys = set(states[MODEL].state_dict()) if MODEL in states else set()
            state_dict, finish_load = prepare_legacy_native_load(
                state_dict, model_keys, checkpoint_metadata, self.sd_adapter
            )
            replica_aware_dcp_load(state_dict, storage_reader=storage_reader)
            state_dict = finish_load(state_dict)
        if MODEL in states:
            states[MODEL].load_state_dict(state_dict)
