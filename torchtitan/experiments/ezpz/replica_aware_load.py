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
import os
import socket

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


# TODO: temporary diagnostics for the 20B-256 4N step-1 segfault (merged-tree
# doc, "20B loads at 4N, then segfaults at step 1"). Scratch branch
# ezpz-20b-xccl-diag only; never merge.
#   EZPZ_LOAD_PROBES=1: a 2 KB XCCL all_gather_into_tensor on the world group
#     and then on dp_shard after each load phase, logged on every rank.
#   EZPZ_REPLICA_BCAST_GLOO=1: broadcast_replicas() stages each shard to host
#     and broadcasts it on gloo dp_replicate groups instead of XCCL. The groups
#     are built before dcp.load, so a bad interface fails in minutes, with
#     GLOO_SOCKET_IFNAME set to EZPZ_REPLICA_BCAST_GLOO_IFNAME (if given) for
#     these groups only: the DCP coordination group keeps the default.
_PROBES = os.environ.get("EZPZ_LOAD_PROBES") == "1"
_BCAST_GLOO = os.environ.get("EZPZ_REPLICA_BCAST_GLOO") == "1"
_gloo_replicate_groups: dict[tuple, dist.ProcessGroup] = {}


def _probe_log(msg: str) -> None:
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    print(
        f"[{ts}] XPROBE r{dist.get_rank():02d} {socket.gethostname().split('.')[0]} {msg}",
        flush=True,
    )


def _load_probe(tag: str, mesh: Any) -> None:
    """2 KB all_gather_into_tensor on world, then on dp_shard; every rank logs."""
    if not _PROBES or not dist.is_initialized():
        return
    acc = torch.accelerator.current_accelerator()
    device = (
        torch.device(acc.type, torch.accelerator.current_device_index())
        if acc is not None
        else torch.device("cpu")
    )
    groups = [("world", dist.group.WORLD)]
    names = (mesh.mesh_dim_names or ()) if mesh is not None else ()
    if "dp_shard" in names:
        groups.append(("dp_shard", mesh.get_group("dp_shard")))
    elif tag != "pre-load":
        _probe_log(f"{tag} no dp_shard axis in mesh {list(names)}")
    for name, group in groups:
        n = dist.get_world_size(group)
        me = dist.get_rank(group)
        x = torch.full((1024,), float(me), device=device, dtype=torch.bfloat16)
        out = torch.empty(1024 * n, device=device, dtype=torch.bfloat16)
        _probe_log(f"{tag} {name} start n={n} 2048 B/rank")
        t0 = datetime.datetime.now()
        dist.all_gather_into_tensor(out, x, group=group)
        if acc is not None:
            torch.accelerator.synchronize()
        want = torch.arange(n, device=device, dtype=torch.bfloat16)
        want = want.repeat_interleave(1024)
        ok = bool(torch.equal(out, want))
        dt = (datetime.datetime.now() - t0).total_seconds()
        _probe_log(f"{tag} {name} done ok={ok} {dt:.3f}s")


def _gloo_replicate_group(value: DTensor) -> dist.ProcessGroup:
    """Gloo group over this rank's ``dp_replicate`` slice of ``value``'s mesh."""
    mesh = value.device_mesh
    index = mesh.mesh_dim_names.index(_REPLICATE_AXIS)
    ranks_per_group = tuple(
        tuple(r)
        for r in mesh.mesh.movedim(index, -1)
        .reshape(-1, mesh.mesh.size(index))
        .tolist()
    )
    if ranks_per_group not in _gloo_replicate_groups:
        # Every rank creates every group, in the same order. bound_device_id
        # cleared: with it set, new_group(backend="gloo") asks for an xpu
        # backend and raises (9174829).
        pg = dist.distributed_c10d._get_default_group()
        saved = getattr(pg, "bound_device_id", None)
        pg.bound_device_id = None
        ifname = os.environ.get("EZPZ_REPLICA_BCAST_GLOO_IFNAME")
        saved_ifname = os.environ.get("GLOO_SOCKET_IFNAME")
        if ifname:
            os.environ["GLOO_SOCKET_IFNAME"] = ifname
        try:
            mine = None
            for ranks in ranks_per_group:
                g = dist.new_group(
                    ranks=list(ranks),
                    backend="gloo",
                    timeout=datetime.timedelta(hours=2),
                )
                if dist.get_rank() in ranks:
                    mine = g
        finally:
            pg.bound_device_id = saved
            if ifname:
                if saved_ifname is None:
                    os.environ.pop("GLOO_SOCKET_IFNAME", None)
                else:
                    os.environ["GLOO_SOCKET_IFNAME"] = saved_ifname
        assert mine is not None
        if _PROBES:
            _probe_log(
                f"gloo replicate groups built: {len(ranks_per_group)} x "
                f"{len(ranks_per_group[0])}, ifname={ifname or 'default'}"
            )
        _gloo_replicate_groups[ranks_per_group] = mine
    return _gloo_replicate_groups[ranks_per_group]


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
        t0 = datetime.datetime.now()
        if _PROBES:
            _probe_log(f"broadcast start backend={'gloo' if _BCAST_GLOO else 'xccl'}")
        for fqn in self._replicated_fqns:
            value = self.state_dict[fqn]
            if _BCAST_GLOO:
                group = _gloo_replicate_group(value)
                local = value.to_local()
                host = local.detach().to("cpu").contiguous()
                # Bytes, so gloo never sees a dtype it lacks a broadcast for.
                dist.broadcast(
                    host.view(-1).view(torch.uint8),
                    src=dist.get_global_rank(group, 0),
                    group=group,
                )
                local.copy_(host)
                num_bytes += host.numel() * host.element_size()
                continue
            group = value.device_mesh.get_group(_REPLICATE_AXIS)
            local = value.to_local()
            buffer = local if local.is_contiguous() else local.contiguous()
            dist.broadcast(buffer, src=dist.get_global_rank(group, 0), group=group)
            if buffer is not local:
                local.copy_(buffer)
            num_bytes += buffer.numel() * buffer.element_size()
        if _PROBES:
            _probe_log(
                f"broadcast loop done {num_bytes / 1e9:.2f} GB "
                f"{(datetime.datetime.now() - t0).total_seconds():.1f}s"
            )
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
    mesh = _model_mesh(plain)
    # World only: dp_shard stays first-used after the load, as in 9173081.
    _load_probe("pre-load", None)
    if _BCAST_GLOO:
        first = next(
            (v for v in plain.values() if _replicated_over_axis(v, _REPLICATE_AXIS)),
            None,
        )
        if first is not None:
            _gloo_replicate_group(first)
    if _PROBES:
        _probe_log("dcp.load start")
    dcp.load(
        plain,
        storage_reader=storage_reader,
        planner=planner,
        process_group=_dcp_coordination_group,
    )
    if _PROBES:
        _probe_log("dcp.load returned")
    _load_probe("after-dcp-load", mesh)
    planner.broadcast_replicas()
    _load_probe("after-broadcast", mesh)
    for key, value in state_dict.items():
        if key in stateful:
            value.load_state_dict(plain[key])
        else:
            state_dict[key] = plain[key]
    _load_probe("after-stateful", mesh)


def _model_mesh(state_dict: dict[str, Any]) -> Any:
    return next(
        (v.device_mesh for v in state_dict.values() if isinstance(v, DTensor)),
        None,
    )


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
        _load_probe("after-model-load", _model_mesh(state_dict))
