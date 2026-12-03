# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Stand-in for ``torch.optim.preserve_state_dtype_on_load`` on older torch.

Upstream #5881 wraps every optimizer load in
``torchtitan/components/optim/utils.py:load_flat_optim_state_dict`` with
``torch.optim.preserve_state_dtype_on_load()``, which stops
``Optimizer.load_state_dict`` from casting state tensors to the parameter dtype
(so bfloat16 moments stay bfloat16). The torch builds ezpz runs on do not have
it: ``2.16.0.dev20261015+xpu`` (Sunspot, Aurora) and ``2.15.0`` (Sirius). Every
checkpoint resume then fails with::

    AttributeError: module 'torch.optim' has no attribute
    'preserve_state_dtype_on_load'

Without the context manager, ``load_state_dict`` casts state to the parameter
dtype, which is exactly what the load did before #5881, so a no-op stand-in
reproduces the pre-sync load. It only differs from the real one for optimizer
state kept in a dtype other than its parameter's (e.g. #5881's bfloat16 offloaded
moments), which ezpz does not enable. It is installed only when torch lacks the
real one.

Precondition: no ezpz path stores optimizer state in a dtype other than its
parameter dtype (e.g. no bfloat16 Adam moments). The shim is a no-op stand-in
for #5881's context manager and only reproduces the pre-#5881 cast semantics;
it does not preserve dtypes on load.

TODO: drop this once every ezpz runtime ships a torch that has
``torch.optim.preserve_state_dtype_on_load``.
"""

import contextlib
import logging

import torch

logger = logging.getLogger(__name__)


def maybe_install_optim_load_dtype_workaround() -> None:
    """Install a no-op ``torch.optim.preserve_state_dtype_on_load`` if missing."""
    if hasattr(torch.optim, "preserve_state_dtype_on_load"):
        return
    torch.optim.preserve_state_dtype_on_load = contextlib.nullcontext
    logger.warning(
        "torch %s has no torch.optim.preserve_state_dtype_on_load; optimizer "
        "loads cast state to the parameter dtype, as before upstream #5881.",
        torch.__version__,
    )
