from __future__ import annotations

import functools
import linecache
import os
import sys
import time
import warnings
from pathlib import Path
from types import ModuleType
from typing import Any, TYPE_CHECKING

from torch._utils_internal import get_file_path, log_triton_builds

from ..utils import apply_subprocess_env, clear_caches


if TYPE_CHECKING:
    from collections.abc import Callable

    from torch._inductor.runtime.triton_compat import Config
    from torch._inductor.runtime.triton_heuristics import CachingAutotuner


def _reload_python_module(
    key: str, path: str, set_sys_modules: bool = True
) -> ModuleType:
    with open(path) as f:
        try:
            code = compile(f.read(), path, "exec", dont_inherit=True)
        except Exception as e:
            raise RuntimeError(
                f"Failed to import {path}\n{type(e).__name__}: {e}"
            ) from None
        mod = ModuleType(f"{__name__}.{key}")
        mod.__file__ = path
        mod.key = key  # type: ignore[attr-defined]
        exec(code, mod.__dict__, mod.__dict__)
        if set_sys_modules:
            sys.modules[mod.__name__] = mod
        return mod


@functools.cache
def _set_triton_ptxas_path() -> None:
    if os.environ.get("TRITON_PTXAS_PATH") is not None:
        return
    ptxas = Path(get_file_path("torch")) / "bin" / "ptxas"
    if not ptxas.exists():
        return
    if ptxas.is_file() and os.access(ptxas, os.X_OK):
        os.environ["TRITON_PTXAS_PATH"] = str(ptxas)
    else:
        warnings.warn(f"{ptxas} exists but is not an executable")


def _set_triton_libdevice_path(use_pytorch_libdevice: bool | None = None) -> None:
    """
    Use the CUDA toolkit's libdevice instead of Triton's bundled version.
    This ensures Triton's libdevice calls match CUDA eager numerics for bitwise
    precision.  Gated by use_pytorch_libdevice, which defaults to
    config.eager_numerics.use_pytorch_libdevice or config.emulate_precision_casts
    (which also requests eager-like numerics).
    """
    from torch._inductor import config

    if use_pytorch_libdevice is None:
        use_pytorch_libdevice = (
            config.eager_numerics.use_pytorch_libdevice
            or config.emulate_precision_casts
        )
    if not use_pytorch_libdevice:
        return

    _set_triton_libdevice_path_impl()


def _set_triton_libdevice_path_impl() -> None:
    import torch

    if torch.version.cuda is None:
        return

    try:
        from triton import knobs
    except ImportError:
        return

    env_path = os.environ.get("TRITON_LIBDEVICE_PATH")
    if env_path is not None:
        knobs.nvidia.libdevice_path = env_path
        return

    if knobs.nvidia.libdevice_path is not None:
        return

    try:
        from torch.utils.cpp_extension import CUDA_HOME

        if CUDA_HOME is None:
            warnings.warn(
                "CUDA_HOME not set; using Triton's bundled libdevice which may "
                "cause minor precision differences in pow operations. "
                "To fix: set TRITON_LIBDEVICE_PATH to your CUDA toolkit's libdevice, "
                "e.g., export TRITON_LIBDEVICE_PATH=/usr/local/cuda/nvvm/libdevice/libdevice.10.bc",
                stacklevel=3,
            )
            return
        libdevice = Path(CUDA_HOME) / "nvvm" / "libdevice" / "libdevice.10.bc"
        if libdevice.is_file():
            knobs.nvidia.libdevice_path = str(libdevice)
            # Also set env var so subprocess compile workers inherit it
            os.environ["TRITON_LIBDEVICE_PATH"] = str(libdevice)
        else:
            warnings.warn(
                f"CUDA libdevice not found at {libdevice}; using Triton's bundled "
                "libdevice which may cause minor precision differences in pow operations. "
                "To fix: set TRITON_LIBDEVICE_PATH to your CUDA toolkit's libdevice, "
                "e.g., export TRITON_LIBDEVICE_PATH=/usr/local/cuda/nvvm/libdevice/libdevice.10.bc",
                stacklevel=3,
            )
    except ImportError:
        warnings.warn(
            "torch.utils.cpp_extension not available; using Triton's bundled "
            "libdevice which may cause minor precision differences in pow operations. "
            "To fix: set TRITON_LIBDEVICE_PATH to your CUDA toolkit's libdevice, "
            "e.g., export TRITON_LIBDEVICE_PATH=/usr/local/cuda/nvvm/libdevice/libdevice.10.bc",
            stacklevel=3,
        )


_WORKER_CACHE_ENV_VARS = (
    "TORCHINDUCTOR_CACHE_DIR",
    "TRITON_CACHE_DIR",
)
_last_applied_cache_env: dict[str, str | None] | None = None


def _apply_subprocess_env_and_clear_caches(extra_env: dict[str, str | None]) -> None:
    global _last_applied_cache_env

    cache_env = {
        key: extra_env.get(key) for key in _WORKER_CACHE_ENV_VARS if key in extra_env
    }
    if cache_env and cache_env != _last_applied_cache_env:
        clear_caches()
        _last_applied_cache_env = cache_env.copy()
    apply_subprocess_env(extra_env)


def _worker_compile_pycodecache_kernel(
    kernel_name: str,
    source_code: str,
    main_suffix: str,
    extra_env: dict[str, str | None],
    precompile_metadata: dict[str, Any] | None = None,
) -> tuple[str, str, int]:
    """
    Subprocess worker for PyCodeCache-based kernel compilation.

    Writes source to PyCodeCache, loads the module, validates the entry point,
    and optionally triggers real GPU compilation (MLIR -> PTX -> CUBIN) via a
    _precompile entry point. Compiled artifacts are persisted to disk cache so
    the parent process can load them without recompilation.

    Used by CuteDSL, FlyDSL, and NV Universal GEMM backends.
    """
    _apply_subprocess_env_and_clear_caches(extra_env)

    start_ns = time.time_ns()

    import torch._inductor.codecache as codecache

    key, path = codecache.PyCodeCache.write(source_code)
    mod = codecache.PyCodeCache.load_by_key_path(key, path)

    main_func_name = f"{kernel_name}_{main_suffix}"
    if not hasattr(mod, main_func_name):
        available = [name for name in dir(mod) if callable(getattr(mod, name))]
        raise RuntimeError(
            f"Could not find kernel function '{main_func_name}'. "
            f"Available callables: {available}"
        )

    if precompile_metadata is not None:
        precompile_fn_name = f"{kernel_name}_precompile"
        precompile_fn = getattr(mod, precompile_fn_name, None)
        if precompile_fn is not None:
            precompile_fn(**precompile_metadata)
        else:
            import logging

            logging.getLogger(__name__).warning(
                "Precompile metadata was provided but module has no %s "
                "— the scheduling layer expected this template to support "
                "subprocess precompilation. Kernel will compile lazily on "
                "first call instead.",
                precompile_fn_name,
            )

    elapsed_ns = time.time_ns() - start_ns
    linecache.clearcache()
    return key, path, elapsed_ns // 1000


def _apply_triton_worker_env(extra_env: dict[str, str | None]) -> None:
    """Set up this compile worker's Triton env from the parent's `extra_env`."""
    _set_triton_ptxas_path()
    _apply_subprocess_env_and_clear_caches(extra_env)
    # Keep Triton's in-process knob in sync with the parent environment, including
    # clearing stale worker state when the parent no longer has this variable.
    if "TRITON_LIBDEVICE_PATH" in extra_env:
        try:
            from triton import knobs

            knobs.nvidia.libdevice_path = extra_env["TRITON_LIBDEVICE_PATH"]
        except ImportError:
            pass


def _worker_compile_triton(
    load_kernel: Callable[[], CachingAutotuner],
    extra_env: dict[str, str | None],
    extra_config: dict[str, Any],
) -> tuple[CachingAutotuner, int]:
    _apply_triton_worker_env(extra_env)
    from torch._inductor import config
    from torch._inductor.compile_worker import watchdog
    from torch._inductor.runtime import triton_helpers

    with config.patch(extra_config):
        fail = None
        try:
            start_ns = time.time_ns()
            # Generated Triton modules set up the GPU driver at import time,
            # but compile workers only need to warm the compile cache.
            with triton_helpers.skip_gpu_driver_setup():
                kernel = load_kernel()
                watchdog.report_phase(watchdog.Phase.COMPILING)
                kernel.precompile(warm_cache_only=True)
            elapsed_ns = time.time_ns() - start_ns
            kernel.prepare_for_pickle()
            # We can release this memory in the compile subprocesses:
            linecache.clearcache()
            return kernel, elapsed_ns // 1000
        except Exception as e:
            fail = str(e)
            raise
        finally:
            log_triton_builds(fail=fail)


def _worker_compile_triton_config(
    kernel_path: str,
    kernel_name: str,
    triton_config: Config,
    extra_env: dict[str, str | None],
) -> None:
    """Compile one config of the Inductor kernel `kernel_name`, defined in the module
    at `kernel_path`. The parent's compile of the same config then loads the binary
    from Triton's disk cache."""
    _apply_triton_worker_env(extra_env)

    from torch._inductor import config
    from torch._inductor.compile_worker import watchdog
    from torch._inductor.runtime import triton_helpers, triton_heuristics

    try:
        # The module's kernel only compiles `triton_config`: skip the autotune cache
        # lookup that picks among its configs.
        with (
            triton_helpers.skip_gpu_driver_setup(),
            triton_heuristics.skip_autotune_cache(),
        ):
            module = _reload_python_module(
                Path(kernel_path).stem, kernel_path, set_sys_modules=False
            )

            watchdog.report_phase(watchdog.Phase.COMPILING)

            # Only the binary is kept: the parent's compile of this config runs the
            # post-compile hook and the static launcher check.
            with config.patch(
                use_static_triton_launcher=False, run_jit_post_compile_hook=False
            ):
                getattr(module, kernel_name)._precompile_config(triton_config)
    finally:
        # Free the reloaded module's source lines, also when the config fails to compile.
        linecache.clearcache()


def _worker_compile_triton_thread(
    load_kernel: Callable[[], CachingAutotuner],
    extra_env: dict[str, str | None],
    extra_config: dict[str, Any],
) -> tuple[CachingAutotuner, int]:
    """
    Thread-mode worker for Triton compilation (nogil).

    Unlike _worker_compile_triton, this doesn't need to:
    - Prepare kernel for pickling (threads share memory)
    - Handle subprocess-specific setup

    But still needs to:
    - Set TRITON_PTXAS_PATH
    - Update environment (threads share environment, but updates persist)
    - Patch config temporarily
    """
    _set_triton_ptxas_path()

    # Environment updates in threads are shared across the process,
    # but that's okay - these are compilation settings
    if extra_env:
        # os.environ values must be str; skip unset (None) entries.
        os.environ.update({k: v for k, v in extra_env.items() if v is not None})
        # Set libdevice path if passed via env from main process
        libdevice_path = extra_env.get("TRITON_LIBDEVICE_PATH")
        if libdevice_path:
            try:
                from triton import knobs

                knobs.nvidia.libdevice_path = libdevice_path
            except ImportError:
                pass

    from torch._inductor import config

    with config.patch(extra_config):
        fail = None
        try:
            start_ns = time.time_ns()
            kernel = load_kernel()
            kernel.precompile(warm_cache_only=True)
            elapsed_ns = time.time_ns() - start_ns
            # No need for prepare_for_pickle() - threads share memory
            return kernel, elapsed_ns // 1000
        except Exception as e:
            fail = str(e)
            raise
        finally:
            log_triton_builds(fail=fail)
