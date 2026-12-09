import torch


# =============================================================================
# Proxy for inherited ops (from libtorch_agn_2_9, 2_10, 2_11, 2_12, 2_13, 2_14,
# 2_15, and 2_16 csrc/)
#
# Ops compiled from previous versions' csrc directories are accessible via
# the module-level __getattr__. For example:
#     libtorch_agn_2_17.ops.sgd_out_of_place(...)  # from 2.9
#     libtorch_agn_2_17.ops.my_sum(...)            # from 2.10
#
# Ops defined in this package's csrc/ (e.g. new_stream) are
# registered on ``torch.ops.libtorch_agn_2_17`` and wrapped explicitly below.
# =============================================================================

_NAMESPACE = "libtorch_agn_2_17"


def new_stream(device: torch.device, priority: int) -> torch.Stream:
    return torch.ops.libtorch_agn_2_17.new_stream.default(device, priority)


def stream_from_global_pool(device: torch.device, high_priority: bool) -> torch.Stream:
    return torch.ops.libtorch_agn_2_17.stream_from_global_pool.default(
        device, high_priority
    )


def stream_and_device(stream: torch.Stream) -> tuple[torch.Stream, torch.device]:
    return torch.ops.libtorch_agn_2_17.stream_and_device.default(stream)


def stream_device_type(stream: torch.Stream) -> torch.device:
    return torch.ops.libtorch_agn_2_17.stream_device_type.default(stream)


def stream_device_index(stream: torch.Stream) -> int:
    return torch.ops.libtorch_agn_2_17.stream_device_index.default(stream)


def compare_streams(lhs: torch.Stream, rhs: torch.Stream) -> tuple[bool, bool]:
    return torch.ops.libtorch_agn_2_17.compare_streams.default(lhs, rhs)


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
