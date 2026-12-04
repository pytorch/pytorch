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
# Ops defined in this package's csrc/ (e.g. get_cuda_stream_from_pool) are
# registered on ``torch.ops.libtorch_agn_2_17`` and wrapped explicitly below.
# =============================================================================

_NAMESPACE = "libtorch_agn_2_17"


def current_stream_id(input: torch.Tensor) -> int:
    return torch.ops.libtorch_agn_2_17.current_stream_id.default(input)


def current_stream_device(input: torch.Tensor) -> torch.device:
    return torch.ops.libtorch_agn_2_17.current_stream_device.default(input)


def current_stream_device_type(input: torch.Tensor) -> torch.device:
    return torch.ops.libtorch_agn_2_17.current_stream_device_type.default(input)


def current_stream_device_index(input: torch.Tensor) -> int:
    return torch.ops.libtorch_agn_2_17.current_stream_device_index.default(input)


def current_stream_unwrap(input: torch.Tensor) -> tuple[int, int]:
    return torch.ops.libtorch_agn_2_17.current_stream_unwrap.default(input)


def construct_stream_from_cpu(input: torch.Tensor) -> None:
    torch.ops.libtorch_agn_2_17.construct_stream_from_cpu.default(input)


def compare_current_cuda_streams(
    left_device: int, right_device: int
) -> tuple[bool, bool]:
    """Compare the stable CUDA wrappers for the current stream on each device."""
    return torch.ops.libtorch_agn_2_17.compare_current_cuda_streams.default(
        left_device, right_device
    )


def get_cuda_stream_from_pool(is_high_priority: bool, device_index: int) -> int:
    """Return a borrowed CUDA stream handle from the requested priority pool."""
    return torch.ops.libtorch_agn_2_17.get_cuda_stream_from_pool.default(
        is_high_priority, device_index
    )


def get_cuda_stream_from_pool_with_priority(priority: int, device_index: int) -> int:
    """Get the borrowed CUDA stream handle using the integer-priority overload."""
    return torch.ops.libtorch_agn_2_17.get_cuda_stream_from_pool.priority(
        priority, device_index
    )


def compare_current_xpu_streams(
    left_device: int, right_device: int
) -> tuple[bool, bool]:
    """Compare the stable XPU wrappers for the current stream on each device."""
    return torch.ops.libtorch_agn_2_17.compare_current_xpu_streams.default(
        left_device, right_device
    )


def get_xpu_stream_from_pool(is_high_priority: bool, device_index: int) -> int:
    """Return a borrowed SYCL queue pointer from the requested priority pool."""
    return torch.ops.libtorch_agn_2_17.get_xpu_stream_from_pool.default(
        is_high_priority, device_index
    )


def get_xpu_stream_from_pool_with_priority(priority: int, device_index: int) -> int:
    """Get the borrowed SYCL queue pointer using the integer-priority overload."""
    return torch.ops.libtorch_agn_2_17.get_xpu_stream_from_pool.priority(
        priority, device_index
    )


def current_cuda_stream_handle(device_index: int) -> int:
    return torch.ops.libtorch_agn_2_17.current_cuda_stream_handle.default(device_index)


def current_xpu_stream_queue(device_index: int) -> tuple[int, int]:
    return torch.ops.libtorch_agn_2_17.current_xpu_stream_queue.default(device_index)


def get_mps_stream_from_pool() -> int:
    return torch.ops.libtorch_agn_2_17.get_mps_stream_from_pool.default()


def mps_stream_device_type() -> torch.device:
    return torch.ops.libtorch_agn_2_17.mps_stream_device_type.default()


def mps_stream_native_handle() -> int:
    return torch.ops.libtorch_agn_2_17.mps_stream_native_handle.default()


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
