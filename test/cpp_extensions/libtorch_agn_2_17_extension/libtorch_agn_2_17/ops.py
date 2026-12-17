import torch


# =============================================================================
# Proxy for inherited ops (from libtorch_agn_2_9 through 2_16 csrc/)
#
# Ops compiled from previous versions' csrc directories are accessible via
# the module-level __getattr__. For example:
#     libtorch_agn_2_17.ops.sgd_out_of_place(...)  # from 2.9
#     libtorch_agn_2_17.ops.my_sum(...)            # from 2.10
#
# Ops defined in this package's csrc/ are registered on
# ``torch.ops.libtorch_agn_2_17`` and wrapped explicitly below.
# =============================================================================

_NAMESPACE = "libtorch_agn_2_17"


def my_auto_fw_grad_mode_guard(enabled: bool) -> tuple[bool, bool]:
    r"""
    Temporarily set forward grad mode on the current thread.

    Args:
        enabled (bool): Whether forward grad mode should be enabled inside the guard.

    Returns:
        tuple[bool, bool]: The mode observed inside the guard, followed by the
        mode saved when the guard was constructed.
    """
    return torch.ops.libtorch_agn_2_17.my_auto_fw_grad_mode_guard.default(enabled)


def __getattr__(name):
    """Proxy for inherited ops from previous versions."""
    if name.startswith("_"):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    ops_namespace = getattr(torch.ops, _NAMESPACE)
    op = getattr(ops_namespace, name, None)
    if op is None:
        raise AttributeError(f"No op named '{name}' in {_NAMESPACE}")
    return op.default


def __dir__():
    """List all available ops (native + inherited)."""
    native = [
        name
        for name in globals()
        if not name.startswith("_") and callable(globals().get(name))
    ]
    ops_namespace = getattr(torch.ops, _NAMESPACE)
    inherited = [n for n in dir(ops_namespace) if not n.startswith("_")]
    return sorted(set(native + inherited))
