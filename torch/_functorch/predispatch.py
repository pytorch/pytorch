# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
This module contains pre-dispatch wrappers for functorch operations
that enable proper tracing in PT2 non-strict export/compile fx graph.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch._C import (
    _enter_dual_level as _enter_dual_level_impl,
    _exit_dual_level as _exit_dual_level_impl,
)
from torch._C._functorch import (
    _add_batch_dim as _add_batch_dim_impl,
    _jvp_decrement_nesting as _jvp_decrement_nesting_impl,
    _jvp_increment_nesting as _jvp_increment_nesting_impl,
    _remove_batch_dim as _remove_batch_dim_impl,
    _unwrap_for_grad as _unwrap_for_grad_impl,
    _vmap_decrement_nesting as _vmap_decrement_nesting_impl,
    _vmap_increment_nesting as _vmap_increment_nesting_impl,
)
from torch._functorch.pyfunctorch import _get_backend_state
from torch._VF import (  # type: ignore[attr-defined]
    _make_dual as _make_dual_impl,
    _unpack_dual as _unpack_dual_impl,
)


if TYPE_CHECKING:
    import threading


def _add_batch_dim(self: torch.Tensor, batch_dim: int, level: int) -> torch.Tensor:
    """
    Thin wrapper around torch._C._add_batch_dim that is used to proxy in
    PT2 export/compile fx graph
    """
    from torch._export.utils import _maybe_find_pre_dispatch_tf_mode_for_export

    mode = _maybe_find_pre_dispatch_tf_mode_for_export()
    batch_dim = self.ndim + batch_dim if batch_dim < 0 else batch_dim

    if mode:
        return torch.overrides.handle_torch_function(
            _add_batch_dim, (self,), self, batch_dim, level
        )

    res = _add_batch_dim_impl(self, batch_dim, level)
    return res


def _remove_batch_dim(
    self: torch.Tensor, level: int, batch_size: int, out_dim: int
) -> torch.Tensor:
    """
    Thin wrapper around torch._C._remove_batch_dim that is used to proxy in
    PT2 export/compile fx graph
    """
    from torch._export.utils import _maybe_find_pre_dispatch_tf_mode_for_export

    mode = _maybe_find_pre_dispatch_tf_mode_for_export()

    if mode:
        return torch.overrides.handle_torch_function(
            _remove_batch_dim, (self,), self, level, batch_size, out_dim
        )

    res = _remove_batch_dim_impl(self, level, batch_size, out_dim)
    return res


def _enter_graph_transform() -> None:
    state = _get_backend_state()
    if state is not None:
        state.enter_graph_transform()


def _exit_graph_transform(level: int) -> int:
    state = _get_backend_state()
    if state is not None:
        state.exit_graph_transform()
    return level


def _grad_increment_nesting() -> int:
    _enter_graph_transform()
    return torch._C._functorch._grad_increment_nesting()


def _grad_decrement_nesting() -> int:
    return _exit_graph_transform(torch._C._functorch._grad_decrement_nesting())


def _vmap_increment_nesting(batch_size: int, randomness: str) -> int:
    """
    Thin wrapper around torch._C._vmap_increment_nesting that is used
    to proxy in export/compile graph
    """
    from torch._export.utils import _maybe_find_pre_dispatch_tf_mode_for_export

    mode = _maybe_find_pre_dispatch_tf_mode_for_export()

    if mode:
        return torch.overrides.handle_torch_function(
            _vmap_increment_nesting, (batch_size,), batch_size, randomness
        )
    _enter_graph_transform()
    return _vmap_increment_nesting_impl(batch_size, randomness)


def _vmap_decrement_nesting() -> int:
    """
    Thin wrapper around torch._C._vmap_increment_nesting that is used
    to proxy in export/compile graph
    """
    from torch._export.utils import _maybe_find_pre_dispatch_tf_mode_for_export

    mode = _maybe_find_pre_dispatch_tf_mode_for_export()

    if mode:
        return torch.overrides.handle_torch_function(
            _vmap_decrement_nesting,
            (),
        )
    return _exit_graph_transform(_vmap_decrement_nesting_impl())


# Global variables for lazy_load_decompositions
DECOMPOSITIONS_LOADED: bool = False
DECOMPOSITIONS_LOCK: threading.Lock | None = None
VMAP_DECOMPOSITIONS_LIB: torch.library.Library | None = None


def lazy_load_decompositions() -> None:
    """
    Lazy loading of vmap decompositions with pre-dispatch support.
    """
    from torch._export.utils import _maybe_find_pre_dispatch_tf_mode_for_export

    mode = _maybe_find_pre_dispatch_tf_mode_for_export()

    if mode:
        return torch.overrides.handle_torch_function(lazy_load_decompositions, ())

    global DECOMPOSITIONS_LOADED, DECOMPOSITIONS_LOCK, VMAP_DECOMPOSITIONS_LIB

    if DECOMPOSITIONS_LOADED:
        return

    # Initialize lock if needed
    if DECOMPOSITIONS_LOCK is None:
        import threading

        DECOMPOSITIONS_LOCK = threading.Lock()

    with DECOMPOSITIONS_LOCK:
        if DECOMPOSITIONS_LOADED:
            return

        # use an alternate way to register an operator into the decomposition table
        # _register_jit_decomposition doesn't work for some operators, e.g. addr,
        #  because the Tensor types generated cannot be unioned by torchscript
        # decomp should be type OpOverload
        VMAP_DECOMPOSITIONS_LIB = torch.library.Library(
            "aten", "IMPL", "FuncTorchBatched"
        )

        from torch._decomp import decomposition_table

        def _register_python_decomposition_vmap(decomp: torch._ops.OpOverload) -> None:
            if VMAP_DECOMPOSITIONS_LIB is None:
                raise AssertionError("VMAP_DECOMPOSITIONS_LIB must not be None")
            if decomp in decomposition_table:
                VMAP_DECOMPOSITIONS_LIB.impl(decomp, decomposition_table[decomp])
            else:
                raise RuntimeError(f"could not find decomposition for {decomp}")

        _register_python_decomposition_vmap(torch.ops.aten.mse_loss_backward.default)
        _register_python_decomposition_vmap(
            torch.ops.aten.smooth_l1_loss_backward.default
        )
        _register_python_decomposition_vmap(torch.ops.aten.huber_loss_backward.default)
        _register_python_decomposition_vmap(torch.ops.aten.nll_loss_forward.default)
        _register_python_decomposition_vmap(torch.ops.aten.nll_loss2d_forward.default)
        _register_python_decomposition_vmap(torch.ops.aten.nll_loss_backward.default)
        _register_python_decomposition_vmap(torch.ops.aten.nll_loss2d_backward.default)
        _register_python_decomposition_vmap(torch.ops.aten.addr.default)

        DECOMPOSITIONS_LOADED = True


def _make_dual(
    tensor: torch.Tensor, tangent: torch.Tensor, *, level: int = 0
) -> torch.Tensor:
    """
    Thin wrapper around torch._VF._make_dual that is used to proxy in
    PT2 export/compile fx graph for forward-mode AD.
    """
    from torch._export.utils import _maybe_find_pre_dispatch_tf_mode_for_export

    mode = _maybe_find_pre_dispatch_tf_mode_for_export()

    if mode:
        return torch.overrides.handle_torch_function(
            _make_dual, (tensor, tangent), tensor, tangent, level=level
        )

    return _make_dual_impl(tensor, tangent, level=level)


def _unpack_dual(
    tensor: torch.Tensor, *, level: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Thin wrapper around torch._VF._unpack_dual that is used to proxy in
    PT2 export/compile fx graph for forward-mode AD.
    """
    from torch._export.utils import _maybe_find_pre_dispatch_tf_mode_for_export

    mode = _maybe_find_pre_dispatch_tf_mode_for_export()

    if mode:
        return torch.overrides.handle_torch_function(
            _unpack_dual, (tensor,), tensor, level=level
        )

    return _unpack_dual_impl(tensor, level=level)


def _jvp_increment_nesting() -> int:
    """
    Thin wrapper around torch._C._functorch._jvp_increment_nesting that is
    used to proxy in export/compile graph for forward-mode AD.
    """
    from torch._export.utils import _maybe_find_pre_dispatch_tf_mode_for_export

    mode = _maybe_find_pre_dispatch_tf_mode_for_export()

    if mode:
        return torch.overrides.handle_torch_function(
            _jvp_increment_nesting,
            (),
        )
    _enter_graph_transform()
    return _jvp_increment_nesting_impl()


def _jvp_decrement_nesting() -> int:
    """
    Thin wrapper around torch._C._functorch._jvp_decrement_nesting that is
    used to proxy in export/compile graph for forward-mode AD.
    """
    from torch._export.utils import _maybe_find_pre_dispatch_tf_mode_for_export

    mode = _maybe_find_pre_dispatch_tf_mode_for_export()

    if mode:
        return torch.overrides.handle_torch_function(
            _jvp_decrement_nesting,
            (),
        )
    return _exit_graph_transform(_jvp_decrement_nesting_impl())


def _unwrap_for_grad(tensor: torch.Tensor, level: int) -> torch.Tensor:
    """
    Thin wrapper around torch._C._functorch._unwrap_for_grad that is used
    to proxy in PT2 export/compile fx graph for functorch transforms (grad, vjp, jvp).
    """
    from torch._export.utils import _maybe_find_pre_dispatch_tf_mode_for_export

    mode = _maybe_find_pre_dispatch_tf_mode_for_export()

    if mode:
        return torch.overrides.handle_torch_function(
            _unwrap_for_grad, (tensor,), tensor, level
        )

    return _unwrap_for_grad_impl(tensor, level)


def _enter_dual_level() -> int:
    """
    Thin wrapper around torch._C._enter_dual_level that is used to proxy in
    PT2 export/compile fx graph for forward-mode AD.
    """
    from torch._export.utils import _maybe_find_pre_dispatch_tf_mode_for_export

    mode = _maybe_find_pre_dispatch_tf_mode_for_export()

    if mode:
        return torch.overrides.handle_torch_function(_enter_dual_level, ())
    return _enter_dual_level_impl()


def _exit_dual_level(*, level: int) -> None:
    """
    Thin wrapper around torch._C._exit_dual_level that is used to proxy in
    PT2 export/compile fx graph for forward-mode AD.
    """
    from torch._export.utils import _maybe_find_pre_dispatch_tf_mode_for_export

    mode = _maybe_find_pre_dispatch_tf_mode_for_export()

    if mode:
        return torch.overrides.handle_torch_function(_exit_dual_level, (), level=level)
    return _exit_dual_level_impl(level=level)


# The forward-mode AD calls, and _unwrap_for_grad, which grad, vjp and jvp
# use. PreDispatchTorchFunctionMode in torch/fx/experimental/proxy_tensor.py
# tracks their results with functorch disabled.
_jvp_predispatch_functions = frozenset(
    {
        _make_dual,
        _unpack_dual,
        _jvp_increment_nesting,
        _jvp_decrement_nesting,
        _unwrap_for_grad,
        _enter_dual_level,
        _exit_dual_level,
    }
)

# The functorch wrappers that pre-dispatch tracing keeps in the graph. They
# change global state (functorch levels, forward-mode AD levels, the registered
# vmap decompositions), or take as an argument a level that an earlier call
# entered. So they must stay where they are: passes that check
# Node.is_impure() must not fold, reorder or run one on its own. That check is
# also what dead code elimination reads, so it keeps them even with no users,
# including the calls that change no state, such as an unused _unwrap_for_grad.
# The export verifier allows them.
_functorch_predispatch_functions = _jvp_predispatch_functions | {
    lazy_load_decompositions,
    _grad_increment_nesting,
    _grad_decrement_nesting,
    _vmap_increment_nesting,
    _vmap_decrement_nesting,
    _add_batch_dim,
    _remove_batch_dim,
}
