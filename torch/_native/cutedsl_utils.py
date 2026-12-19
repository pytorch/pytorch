import functools
import logging
import sys
from importlib.util import find_spec as _find_spec
from typing import cast

from torch._vendor.packaging.version import Version

from ..backends import cuda as _cuda
from .common_utils import (
    _available_version,
    _unavailable_reason,
    check_native_jit_disabled,
    check_native_version_skip,
)
from .dsl_registry import dsl_registry, DSLModuleProtocol
from .registry import (
    _OpCondFn,
    _OpImplFn,
    deregister_op_overrides as _deregister_op_overrides_impl,
    register_op_override as _register_op_override_impl,
)


log = logging.getLogger(__name__)


_CUTEDSL_DSL_NAME = "cutedsl"
_CUTEDSL_DEPS = [
    ("nvidia_cutlass_dsl", "cutlass"),
    ("apache_tvm_ffi", "tvm_ffi"),
]
# Vendored QuACK imports cutlass.experimental, new in 4.7.
# Version.from_part needs packaging >26.
_CUTEDSL_REQUIRED_VERSIONS: set[Version] = {
    Version("4.7.1"),
    Version("4.8.0"),
    Version("4.8.1"),
}
# The floor for the Inductor paths: quack-kernels pins nvidia-cutlass-dsl>=4.7
# and a release outside the set above must keep them working. The set stays for
# eager native-op registration, which happens at import time. The
# _quantize_tensor messages and quantize_tensor docstrings quote the set.
# PEP 440 orders pre-releases below their release, as pip does when resolving
# that pin; the floor keeps that ordering.
_CUTEDSL_MIN_VERSION = Version("4.7")


@functools.cache
def _check_runtime_available() -> tuple[bool, Version | None]:
    """
    Check if cutedsl (and deps) are available.

    NOTE: Doesn't import at this point
    """
    # Skip all checks if running on CPU-only binary
    if not _cuda.is_built():
        return (False, None)

    # CuTeDSL kernels require genuine NVIDIA GPUs; on ROCm/HIP builds the
    # CUDA compatibility layer reports is_built()=True but cuInit() will fail
    # because no NVIDIA driver is present.
    import torch

    if torch.version.hip is not None:
        return (False, None)

    reason = _unavailable_reason(_CUTEDSL_DEPS)
    if reason is None:
        available = True
        version = _available_version("nvidia_cutlass_dsl")
    else:
        # info, not warning: missing optional deps is the common case on stock
        # builds and we don't want to spam stderr on `import torch`. Surface
        # it via TORCH_LOGS=+native_dsl when diagnosing why an override is
        # silent.
        log.info(
            "CuTeDSL operators require optional Python packages "
            "`nvidia-cutlass-dsl` and `apache-tvm-ffi`; "
            "%s",
            reason,
        )
        available = False
        version = None
    return available, version


def runtime_available() -> bool:
    available, _ = _check_runtime_available()
    return available


def runtime_version() -> None | Version:
    _, version = _check_runtime_available()
    return version


def _runtime_version_supported_fresh() -> bool:
    """Whether a CuTeDSL install present now passes the floor, re-derived
    without the import-time cache: the platform guards and both
    distributions, exactly as _check_runtime_available checks them, then
    the version. With no readable version metadata, probes
    cutlass.experimental, new in 4.7 and imported by the vendored tree.
    """
    if not _cuda.is_built():
        return False

    import torch

    if torch.version.hip is not None:
        return False

    if _unavailable_reason(_CUTEDSL_DEPS) is not None:
        return False

    version = _available_version("nvidia_cutlass_dsl")
    if version is None:
        # A dotted find_spec executes cutlass/__init__; the probe answers
        # whether the tree's imports resolve, so any failure is a no.
        try:
            return _find_spec("cutlass.experimental") is not None
        except Exception:
            return False
    return version >= _CUTEDSL_MIN_VERSION


def runtime_version_supported() -> bool:
    """Whether the installed CuTeDSL is at least _CUTEDSL_MIN_VERSION.

    The import-time cache can predate the install (CuTeDSL pip-installed after
    `import torch`) or hold no version at all (missing or unparsable dist-info
    metadata); in those cases the verdict is re-derived fresh. A cached version
    below the floor is trusted as-is: retrying mid-process is what
    `ensure_cute_available.cache_clear()` documents, not what the gate does.
    """
    version = runtime_version()
    if version is not None:
        return version >= _CUTEDSL_MIN_VERSION
    return _runtime_version_supported_fresh()


@functools.cache
def _version_is_ok() -> bool:
    _, version = _check_runtime_available()
    if check_native_version_skip() or (version in _CUTEDSL_REQUIRED_VERSIONS):
        return True

    log.info(
        "cutedsl version %s is not known-good (ok: %s); "
        "set TORCH_NATIVE_SKIP_VERSION_CHECK=1 to override",
        version,
        _CUTEDSL_REQUIRED_VERSIONS,
    )
    return False


def deregister_op_overrides() -> None:
    """
    Deregister all ops through cuteDSL
    """
    _deregister_op_overrides_impl(disable_dsl_names=_CUTEDSL_DSL_NAME)


def register_op_override(
    lib_symbol: str,
    op_symbol: str,
    dispatch_key: str,
    cond: _OpCondFn | None,
    impl: _OpImplFn,
    *,
    allow_multiple_override: bool = False,
    unconditional_override: bool = False,
) -> None:
    """
    See torch/_native/registry.py for the underlying implementation
    and arguments. This is a thin, DSL-checking wrapper over
    _register_op_override_impl
    """
    available, version = _check_runtime_available()
    if (not available) or check_native_jit_disabled():
        return

    if not _version_is_ok():
        return

    _register_op_override_impl(
        _CUTEDSL_DSL_NAME,
        lib_symbol,
        op_symbol,
        dispatch_key,
        cond,
        impl,
        allow_multiple_override=allow_multiple_override,
        unconditional_override=unconditional_override,
    )


# Register this DSL module with the registry
# Note: Import-time registration ensures DSL is available when module is loaded
dsl_registry.register_dsl("cutedsl", cast(DSLModuleProtocol, sys.modules[__name__]))
