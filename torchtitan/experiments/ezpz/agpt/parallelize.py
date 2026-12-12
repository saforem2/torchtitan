# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Apply PT-D parallelisms + AC + compile + FSDP to the agpt model.

This is the agpt mirror of `torchtitan.models.llama3.parallelize`. It uses
the new config-based DTensor sharding API: TP is applied via
`model.parallelize(parallel_dims)`, which reads `sharding_config` declarations
that were filled in by `AgptModel.Config.update_from_config`.

Differences vs upstream `parallelize_llama`:

- `disable_fsdp_gradient_division` additionally enables
  `set_force_sum_reduction_for_comms(True)` for non-NCCL backends (CCL on
  XPU). Upstream's version only sets the divide factor.
- Names the FSDP grouping `[norm, lm_head]` together with
  `reshard_after_forward=False` (upstream uses
  `reshard_after_forward=reshard_after_forward_policy == "always"`).
"""

import math
import os

import ezpz
import ezpz.distributed
import torch
import torch.nn as nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import (
    CPUOffloadPolicy,
    DataParallelMeshDims,
    fully_shard,
    MixedPrecisionPolicy,
)
from torch.distributed.tensor import DTensor, Shard

from torchtitan.config import PrecisionConfig, TORCH_DTYPE_MAP
from torchtitan.config.parallelism import ParallelismConfig

from torchtitan.distributed import ParallelismContext
from torchtitan.distributed.activation_remat import ActivationRematConfig

from torchtitan.distributed.fsdp import (
    get_fsdp_reshard_after_forward_policy,
    linear_param_shard_placements,
)
from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.experiments.ezpz.fsdp_compat import resolve_fsdp_mesh
from torchtitan.experiments.ezpz.logging import logger

from torchtitan.models.llama3.model import Llama3Model


# [ezpz] Per-block torch.compile, opt-in via EZPZ_AGPT_COMPILE_BLOCKS.
# Upstream replaced apply_compile (one fullgraph torch.compile per
# TransformerBlock, the historical components=[model, loss] path) with named
# @local_compile regions, which leave most of the block eager. This restores
# the old per-block compile, after AC and before FSDP/native DDP, without
# touching core. "default"/"1" -> mode=None; any other value is passed as the
# torch.compile mode (e.g. "max-autotune").
def _maybe_compile_transformer_blocks(model: nn.Module) -> None:
    mode = os.environ.get("EZPZ_AGPT_COMPILE_BLOCKS", "").strip()
    if mode in ("", "0", "false", "none"):
        return
    compile_mode = None if mode in ("1", "true", "default") else mode
    for _, transformer_block in model.layers.named_children():
        # A traced backward cannot add into weight.grad in place; the
        # regular AccumulateGrad path gives the same sum.
        for module in transformer_block.modules():
            if getattr(module, "inplace_wgrad_accum", False):
                module.inplace_wgrad_accum = False
        transformer_block.compile(backend="inductor", fullgraph=True, mode=compile_mode)
    logger.info(
        "Compiled each TransformerBlock with torch.compile (fullgraph, mode=%s)",
        compile_mode,
    )


def parallelize_llama(
    model: Llama3Model,
    *,
    parallelism_context: ParallelismContext,
    precision: PrecisionConfig,
    parallelism: ParallelismConfig,
    local_compile: LocalCompileConfig,
    activation_remat: ActivationRematConfig | None,
    dump_folder: str,
    skip_dp: bool = False,
):
    """Apply TP, AC, compile, and FSDP to an agpt model.

    The passed-in model preferably should be on meta device. Otherwise
    the model must fit on GPU or CPU memory.
    """
    # Bind the @local_compile regions before any module runs (process-wide);
    # BaseModel.parallelize does the same first.
    local_compile.apply()
    parallel_dims = parallelism_context
    assert (
        model.config.max_context_length % parallel_dims.seq_len_divisor == 0
    ), f"""
        Sequence length {model.config.max_context_length} must be divisible by the product of TP degree
        ({parallel_dims.tp}) and 2 * CP degree ({parallel_dims.cp}).
        """

    # CP: wrap inner attention forward BEFORE parallelize() so CP logic
    # runs inside the local_map boundary on local tensors.
    # 79th sync (#4085): under full_dtensor/spmd_types, model.parallelize()
    # must run UNCONDITIONALLY -- it is what turns the parameters into DTensors
    # on the SPMD mesh. Gating it on tp_enabled (correct for the legacy
    # backend) leaves plain tensors at TP=1, and resolve_fsdp_mesh's
    # DataParallelMeshDims then rejects them:
    #   ValueError: When dp_mesh_dims is provided, all parameters must be
    #   DTensors on the full SPMD mesh ... Got plain tensor for param
    # Core does exactly this split (llama3/parallelize.py:42-53).
    # Upstream #4217 removed validate_config outright and collapsed this to
    # `spmd_backend == "spmd_types" or tp_enabled` (llama3/parallelize.py:40).
    # "full_dtensor" is kept in the tuple only until the sync lands, since it
    # is still a legal value on this tree.
    # #4419 deleted parallelism.spmd_backend; spmd_types is the only backend,
    # so this is now unconditional, matching core llama3/parallelize.py:41.
    # The backend branch that stood here is gone: #4419 deleted
    # parallelism.spmd_backend, so this is unconditional, matching core
    # llama3/parallelize.py:41. The old else-arm (TP-only parallelize for the
    # partial_dtensor backend) is unreachable and was removed with it.
    #
    # TP goes through the config-based sharding API: the model's
    # sharding_config declarations were filled in by update_from_config (see
    # model.py), and #3159 made Module.parallelize take ParallelDims so each
    # Module resolves its own SPMD submesh.
    # BaseModel.parallelize() owns this lifecycle now and called this custom
    # implementation from AgptModel.parallelize(). Invoke only the internal
    # config-driven sharding pass here; calling model.parallelize() would recurse.
    model._parallelize(parallel_dims)

    # Upstream moved activation checkpointing to torch_remat (#4893, #5101):
    # ``activation_remat`` is an ActivationRematConfig (or None for no AC) and
    # ``apply`` checkpoints every transformer block in ``model.layers``.
    if activation_remat is not None:
        activation_remat.apply(model)

    _maybe_compile_transformer_blocks(model)

    # Native DDP is installed by the ezpz trainer after parameters leave the
    # meta device. Apply TP/AC/compile here, but do not also install FSDP.
    # The vLLM generator similarly owns its data-parallel behavior.
    if skip_dp or getattr(parallelism, "enable_data_parallel_native_ddp", False):
        return model

    # 79th sync: upstream #4085 made spmd_types the DEFAULT spmd_backend, and
    # under spmd_types/full_dtensor there IS no flattened "fsdp" mesh axis --
    # the dense mesh is ["pp", "dp", "cp", "tp"] and dp_shard is the DP storage
    # axis (parallel_dims.py:236-238). Asking for "fsdp" now raises
    #   ValueError: Invalid mesh dim: 'fsdp'
    # which VOIDed every ezpz arm post-merge. Core added resolve_fsdp_mesh()
    # for exactly this and branches on the backend (llama3/parallelize.py:71);
    # mirror that here rather than hardcoding either name.
    # #4419 deleted parallelism.spmd_backend; unconditional now, matching core
    # llama3/parallelize.py:65.
    dp_mesh, dp_mesh_dims = resolve_fsdp_mesh(parallel_dims)

    # [ezpz] Ablation arm B ("norms-only fp32 master"), opt-in via
    # EZPZ_FP32_NORMS=1. Only meaningful with precision.dtype=bfloat16 (bf16
    # master everywhere): promote the affine norm weights to an fp32 master
    # while the bulk stays bf16. FSDP2 rejects mixed dtypes inside one
    # fully_shard group, so the promoted norms must also be sharded
    # separately -- see agpt/fp32_norms.py. Settles whether the shipped
    # full-fp32 master is over-broad.
    fp32_norm_modules: list[nn.Module] = []
    if os.environ.get("EZPZ_FP32_NORMS", "0").strip() not in ("", "0", "false"):
        from torchtitan.experiments.ezpz.agpt.fp32_norms import promote_norms_to_fp32

        if precision.dtype != "bfloat16":
            logger.warning(
                "EZPZ_FP32_NORMS=1 with precision.dtype=%s: the master copy is "
                "already float32, so promoting norms is a no-op.",
                precision.dtype,
            )
        fp32_norm_modules = promote_norms_to_fp32(model)

    apply_fsdp(
        model,
        dp_mesh,
        dp_mesh_dims=dp_mesh_dims,
        param_dtype=TORCH_DTYPE_MAP[precision.param_dtype],
        reduce_dtype=TORCH_DTYPE_MAP[precision.reduce_dtype],
        pp_enabled=parallel_dims.pp_enabled,
        cpu_offload=parallelism.storage_sharding.enable_cpu_offloading,
        reshard_after_forward_policy=parallelism.storage_sharding.reshard_after_forward,
        separate_fsdp_modules=fp32_norm_modules,
    )

    if parallel_dims.dp_replicate_enabled:
        logger.info("Applied HSDP to the model")
    else:
        logger.info("Applied FSDP to the model")

    if parallelism.storage_sharding.enable_cpu_offloading:
        logger.info("Applied CPU Offloading to the model")

    return model


def disable_fsdp_gradient_division(model: nn.Module) -> None:
    """Disable FSDP's automatic gradient division and (on XPU/CCL) force
    sum reduction for cross-rank gradient comms.

    On NCCL the default reduce-mean works correctly. On CCL (XPU) we need
    SUM and divide ourselves to avoid losing precision.
    """
    force_sum_reduction = False
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        backend = ezpz.distributed.get_torch_backend() or str(
            torch.distributed.get_backend()
        )
        if backend and "nccl" not in str(backend).lower():
            force_sum_reduction = True

    fsdp_modules_updated = 0
    for module in model.modules():
        # Be resilient to FSDPModule class location changes across PyTorch
        # releases by going through the public method.
        set_divide_factor = getattr(module, "set_gradient_divide_factor", None)
        if callable(set_divide_factor):
            set_divide_factor(1.0)
            fsdp_modules_updated += 1
            if force_sum_reduction:
                set_force_sum = getattr(
                    module, "set_force_sum_reduction_for_comms", None
                )
                if callable(set_force_sum):
                    set_force_sum(True)

    logger.info(
        "Configured FSDP gradient division for %d modules (force_sum_reduction=%s)",
        fsdp_modules_updated,
        force_sum_reduction,
    )


def fsdp_shard_degree(
    dp_mesh: DeviceMesh, dp_mesh_dims: DataParallelMeshDims | None
) -> int:
    """Number of ranks FSDP splits each parameter across.

    With ``DataParallelMeshDims`` this is the (flattened) product of the
    ``shard`` axes; replicate axes (HSDP) do not shard. Without it the mesh
    is FSDP's own: 1-D means FSDP and 2-D means ``(replicate, shard)`` HSDP,
    so the shard degree is the size of the last dimension.
    """
    if dp_mesh_dims is not None:
        names = dp_mesh_dims.shard_names
        return math.prod(dp_mesh[name].size() for name in names) if names else 1
    return dp_mesh.size(dp_mesh.ndim - 1)


def divisible_linear_param_shard_placements(
    module: nn.Module,
    shard_degree: int,
    fallbacks: list[tuple[tuple[int, ...], int]] | None = None,
) -> dict[nn.Parameter, Shard]:
    """Core's stacked-linear ``Shard(ndim-2)`` map, minus uneven entries.

    ``linear_param_shard_placements`` (cde3c93227, mirroring upstream #4808)
    shards stacked ``[N, F, D]`` weights on the matrix-row dim ``F`` so the
    two-element projection axis of ``w13`` is not padded to the shard degree.
    FSDP2 only supports uneven sharding on dim 0, so a row count that the
    shard degree does not divide (AGPT-2B ``F=11008`` over 12 or 24 ranks)
    raises ``NotImplementedError`` at ``fully_shard``. Drop those entries so
    FSDP's default padded ``Shard(0)`` applies to them; each rank then
    stores a padded ``[ceil(N/shard_degree), F, D]`` slice. Each dropped
    ``(local shape, dim)`` is appended to ``fallbacks`` so the caller can
    warn once.

    The placement only changes the local storage layout. DCP save/load works
    on global DTensor metadata, so checkpoints stay interchangeable.
    """
    placements = linear_param_shard_placements(module)
    kept: dict[nn.Parameter, Shard] = {}
    for param, placement in placements.items():
        # FSDP checks the local tensor: a TP-sharded DTensor is already split.
        local = param.to_local() if isinstance(param, DTensor) else param
        if local.shape[placement.dim] % shard_degree == 0:
            kept[param] = placement
        elif fallbacks is not None:
            fallbacks.append((tuple(local.shape), placement.dim))
    return kept


def apply_fsdp(
    model: nn.Module,
    dp_mesh: DeviceMesh,
    param_dtype: torch.dtype,
    reduce_dtype: torch.dtype,
    pp_enabled: bool,
    cpu_offload: bool = False,
    reshard_after_forward_policy: str = "default",
    separate_fsdp_modules: list[nn.Module] | None = None,
    dp_mesh_dims: DataParallelMeshDims | None = None,
):
    """FSDP2 with the same per-block grouping as upstream llama3.

    Note: matches upstream's `[norm, lm_head]` joint grouping with
    `reshard_after_forward=reshard_after_forward_policy == "always"`
    (last layers don't reshard after forward by default — FSDP would
    prefetch them immediately).

    `separate_fsdp_modules` (ezpz, ablation arm B) each get their OWN
    `fully_shard` group, applied before the enclosing block/model groups so
    the inner wrap wins. This exists because FSDP2 asserts a uniform
    `orig_dtype` per group: the norms-only-fp32 arm has fp32 norm weights
    inside otherwise-bf16 blocks, which is only expressible by regrouping.
    Empty (the default) leaves the production grouping untouched.
    """
    mp_policy = MixedPrecisionPolicy(
        param_dtype=param_dtype,
        reduce_dtype=reduce_dtype,
        cast_forward_inputs=False,
    )
    fsdp_config = {"mesh": dp_mesh, "mp_policy": mp_policy}
    # Under full_dtensor/spmd_types the storage mesh is multi-axis, so
    # fully_shard needs to be told WHICH axes are data-parallel; core passes
    # the same thing (distributed/fsdp.py:106). None under the legacy backend,
    # where the flattened fsdp axis already encodes it.
    if dp_mesh_dims is not None:
        fsdp_config["dp_mesh_dims"] = dp_mesh_dims
    if cpu_offload:
        fsdp_config["offload_policy"] = CPUOffloadPolicy()

    reshard_after_forward = get_fsdp_reshard_after_forward_policy(
        reshard_after_forward_policy, pp_enabled
    )

    # [ezpz] Wrap the dtype-divergent modules first so each owns its group;
    # the enclosing block/model wraps below then only see the remaining
    # (uniformly bf16) parameters.
    for module in separate_fsdp_modules or ():
        fully_shard(
            module,
            **fsdp_config,
            reshard_after_forward=reshard_after_forward,
        )
    if separate_fsdp_modules:
        logger.info(
            "Applied %d separate FSDP groups (dtype-divergent modules)",
            len(separate_fsdp_modules),
        )

    # [ezpz] When embeddings are tied (enable_weight_tying), tok_embeddings
    # and lm_head share one weight tensor -- FSDP2 requires shared/tied
    # parameters to live in the SAME fully_shard group, so group tok_embeddings
    # + norm + lm_head together here instead of the two separate calls the
    # untied path below uses. Mirrors
    # torchtitan.distributed.fsdp.apply_fsdp_to_decoder:151-163. The untied
    # branch (default, currently working) is unchanged.
    tied = getattr(model, "enable_weight_tying", False)

    # [ezpz] Modules already given their own group above must not appear in a
    # second fully_shard call ("can only be applied to a module once").
    # Nesting inside an enclosing block/model wrap is fine -- that is how the
    # per-layer norms keep their own group -- but a DIRECT re-wrap is not.
    _separate = {id(m) for m in (separate_fsdp_modules or ())}

    def _not_separate(modules):
        return [m for m in modules if m is not None and id(m) not in _separate]

    if tied:
        modules = _not_separate([model.tok_embeddings, model.norm, model.lm_head])
        fully_shard(
            modules,
            **fsdp_config,
            reshard_after_forward=reshard_after_forward_policy == "always",
        )
    elif model.tok_embeddings is not None:
        fully_shard(
            model.tok_embeddings,
            **fsdp_config,
            reshard_after_forward=reshard_after_forward,
        )

    shard_degree = fsdp_shard_degree(dp_mesh, dp_mesh_dims)
    fallbacks: list[tuple[tuple[int, ...], int]] = []
    for transformer_block in model.layers.values():
        stacked_param_placements = divisible_linear_param_shard_placements(
            transformer_block, shard_degree, fallbacks
        )
        fully_shard(
            transformer_block,
            **fsdp_config,
            reshard_after_forward=reshard_after_forward,
            shard_placement_fn=stacked_param_placements.get,
        )
    if fallbacks:
        logger.warning(
            "FSDP: %d stacked linear params (shapes/dims %s) do not divide "
            "the shard degree %d on their matrix-row dim; using padded "
            "Shard(0) for them. Each rank stores and all-gathers a padded "
            "slice; pick a shard degree that divides the rows to avoid it.",
            len(fallbacks),
            sorted(set(fallbacks)),
            shard_degree,
        )

    if not tied and model.norm is not None and model.lm_head is not None:
        tail_modules = _not_separate([model.norm, model.lm_head])
        if tail_modules:
            fully_shard(
                tail_modules,
                **fsdp_config,
                reshard_after_forward=reshard_after_forward_policy == "always",
            )

    fully_shard(model, **fsdp_config)
    disable_fsdp_gradient_division(model)
