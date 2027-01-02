from __future__ import annotations

import base64
import copyreg
import dataclasses
import enum
import functools
import hashlib
import importlib
import importlib.resources
import io
import itertools
import json
import logging
import os
import pickle
import pkgutil
import platform
import re
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
import textwrap
import threading
import warnings
from bisect import bisect_right
from collections.abc import Mapping, Set as AbstractSet
from concurrent.futures import TimeoutError as FuturesTimeoutError, wait as futures_wait
from copy import copy
from ctypes import c_void_p, CDLL, cdll
from datetime import timedelta
from functools import lru_cache, partial
from pathlib import Path
from tempfile import _TemporaryFileWrapper
from time import time, time_ns
from types import (
    BuiltinFunctionType,
    BuiltinMethodType,
    FunctionType,
    MethodType,
    ModuleType,
)
from typing import (
    Any,
    cast,
    Generic,
    Literal,
    NoReturn,
    NotRequired,
    Self,
    TYPE_CHECKING,
    TypeVar,
)
from typing_extensions import override, TypedDict

import torch
import torch._library.opaque_object as opaque_object
import torch.distributed as dist
from torch import SymInt, Tensor
from torch._dynamo.device_interface import (
    DeviceInterface,
    get_interface_for_device,
    get_registered_device_interfaces,
)
from torch._dynamo.exc import SkipFrame
from torch._dynamo.utils import (
    CompileEventLogger,
    counters,
    dynamo_timed,
    get_metrics_context,
)
from torch._inductor import config, config_comms, exc, metrics
from torch._inductor.codegen.common import (
    custom_backend_codegen_configs,
    custom_backend_passes,
    device_op_overrides_dict,
    init_backend_registration,
)
from torch._inductor.codegen.cuda import compile_utils as cuda_compile_utils
from torch._inductor.codegen.rocm.compile_command import (
    rocm_compile_command,
    rocm_compiler,
)
from torch._inductor.compile_worker.utils import in_toplevel_process
from torch._inductor.cpp_builder import (
    _get_rocm_clang_cl_windows,
    _is_windows_arm64,
    _LINKER_SCRIPT,
    _set_gpu_runtime_env,
    _TORCH_PATH,
    batch_convert_cubins_to_obj,
    convert_cubin_to_obj,
    CppBuilder,
    CppOptions,
    CppTorchDeviceOptions,
    get_compiler_version_info,
    get_cpp_compiler,
    get_ld_and_objcopy,
    get_name_and_dir_from_output_file_path,
    normalize_path_separator,
    run_asm_build_object,
)
from torch._inductor.cpu_vec_isa import invalid_vec_isa, pick_vec_isa
from torch._inductor.custom_graph_pass import (
    CustomGraphModulePass,
    CustomGraphPass,
    CustomGraphPassCallable,
    CustomPartitionerFn,
    CustomPartitionerFnType,
    CustomPassBase,
    CustomSchedulerPass,
    get_custom_graph_passes,
)
from torch._inductor.freezing_utils import has_frozen_params, is_frozen_param
from torch._inductor.runtime.compile_tasks import _reload_python_module
from torch._inductor.runtime.runtime_utils import cache_dir, default_cache_dir
from torch._inductor.utils import (
    _rocm_version_at_least,
    ALIGN_BYTES,
    clear_on_fresh_cache,
    determine_aoti_mmap_flags,
    fp32_matmul_precision_key,
    get_cpp_wrapper_header_device,
    is_accelerator_initialized,
    is_linux,
    is_windows,
    parallel_num_threads,
    strict_constraint_symbols,
    tensor_is_aligned,
    XPU_KERNEL_FORMAT,
)
from torch._library._out_variant import resolve_out_variant
from torch._library.fake_class_registry import FakeScriptObject
from torch._library.opaque_object import is_opaque_symbolic_type
from torch._library.simple_registry import singleton as _simple_registry
from torch._library.utils import BUILTIN_NAMESPACES
from torch._logging import trace_structured
from torch._subclasses.fake_tensor import (
    extract_tensor_metadata,
    FakeTensor,
    is_fake,
    TensorMetadata,
)
from torch._utils_internal import log_cache_bypass
from torch.compiler import config as cconfig
from torch.compiler._cache import (
    CacheArtifact,
    CacheArtifactFactory,
    CacheArtifactRecorder,
)
from torch.export.pt2_archive._package_weights import TensorProperties, Weights
from torch.export.pt2_archive.constants import CUSTOM_OBJ_FILENAME_PREFIX
from torch.fx.experimental.symbolic_shapes import (
    guarding_hint_or_throw,
    has_guarding_hint,
    ShapeEnv,
)
from torch.utils._config_module import _ImplicationConfigModule
from torch.utils._device import _device_constructors
from torch.utils._ordered_set import OrderedSet

from .cache_key import (
    CODE_CACHE_KEY_STRATEGY,
    COMPACT_CACHE_KEY_STRATEGY,
    FX_GRAPH_CACHE_KEY_STRATEGY,
    SYSTEM_CACHE_KEY_STRATEGY,
)
from .output_code import (
    annotate_fx_graph_runnable,
    CompiledFxGraph,
    fx_graph_runnable_metadata,
)
from .remote_cache import cache_stats, create_cache
from .runtime import autotune_cache
from .runtime.autotune_cache import AutotuneCacheBundler
from .triton_bundler import TritonBundler
from .virtualized import prepare_choices_class_for_cache_key, V


T = TypeVar("T")


class SystemDeviceInfo(TypedDict):
    name: str | None
    # The XCC count depends on the compute partition mode, not on the arch.
    xcc_count: NotRequired[int | None]


class SystemVersionInfo(TypedDict, total=False):
    triton: str | None
    cuda: str
    hip: str | None


class SystemCacheInfo(TypedDict, total=False):
    device: SystemDeviceInfo
    version: SystemVersionInfo
    device_interfaces: dict[str, dict[str, object]]


class SystemInfo(SystemCacheInfo):
    hash: str


class CacheInfo(TypedDict, total=False):
    cache_state: Literal["bypass", "hit", "miss"]
    cache_status_detailed: str
    cache_status_guard_expr: str
    triton_bundler_meta: str
    time_saved_ns: int
    time_taken_ns: int
    ephemeral_timeout_increase: int
    cache_bypass_reason: str
    cache_event_time: int
    key: str
    components: list[str]
    cache_bypass_exception_type: str
    cache_bypass_traceback: list[str]
    cache_bypass_hard_exception: bool


if TYPE_CHECKING:
    from collections.abc import Callable, Generator, KeysView, Sequence
    from concurrent.futures import Future

    from .compile_fx import _CompileFxKwargs
    from .cpp_builder import BuildOptionsBase
    from .graph import GraphLowering
    from .ir import ChoiceCaller
    from .output_code import CompiledFxGraphConstants, OutputCode
    from .remote_cache import JsonDataTy, RemoteCache
    from .runtime.hints import HalideInputSpec, HalideMeta
    from .runtime.triton_heuristics import CachingAutotuner
    from .utils import InputType


_IS_WINDOWS = sys.platform == "win32"
LOCK_TIMEOUT = config.file_lock_timeout

output_code_log = torch._logging.getArtifactLogger(__name__, "output_code")
autotuning_log = torch._logging.getArtifactLogger(__name__, "autotuning")
log = logging.getLogger(__name__)

AOTAUTOGRAD_CACHE_PREFIX = "a"


def _device_constructor_sort_key(target: object) -> str:
    return ".".join(
        x
        for x in (
            getattr(target, "__module__", None),
            getattr(target, "__qualname__", None),
            getattr(target, "__name__", None),
            repr(target),
        )
        if x
    )


@lru_cache(None)
def _default_device_constructor_targets() -> tuple[Any, ...]:
    return tuple(sorted(_device_constructors(), key=_device_constructor_sort_key))


@lru_cache(None)
def _default_device_constructor_overload_packets() -> tuple[Any, ...]:
    packets: list[Any] = []
    for target in _default_device_constructor_targets():
        if (name := getattr(target, "__name__", None)) is None:
            continue
        if (packet := getattr(torch.ops.aten, name, None)) is not None:
            packets.append(packet)
    return tuple(packets)


def get_cpp_wrapper_cubin_path_name() -> str:
    return "cubin_path" if torch.version.hip is None else "hsaco_path"


def get_kernel_bin_format(device: str) -> str:
    if device == "cuda":
        return "cubin" if torch.version.hip is None else "hsaco"
    elif device == "xpu":
        return XPU_KERNEL_FORMAT
    else:
        return ""


def _cuda_fatbinary(nvcc: str | None) -> str | None:
    if _IS_WINDOWS and nvcc is not None and not os.path.dirname(nvcc):
        resolved_nvcc = shutil.which(nvcc)
        if (
            resolved_nvcc is not None
            and os.path.splitext(resolved_nvcc)[1].lower() == ".exe"
        ):
            nvcc = resolved_nvcc
    fatbinary = shutil.which("fatbinary")
    if nvcc is not None and (nvcc_dir := os.path.dirname(nvcc)):
        candidate = os.path.join(
            nvcc_dir, "fatbinary.exe" if _IS_WINDOWS else "fatbinary"
        )
        if os.path.isfile(candidate):
            fatbinary = candidate
    return fatbinary


def _cuda_fatbin_command(
    asm_file: str,
    cubin_file: str,
    raw_cubin_file: str | None,
    nvcc: str | None,
    fatbinary: str | None,
    current_arch: str | None = None,
) -> list[str]:
    if not current_arch:
        current_arch = cuda_compile_utils._nvcc_arch_as_compile_option_or_raise()
    gencode_options = cuda_compile_utils._cuda_multi_arch_gencode_options(current_arch)
    if (
        fatbinary is not None
        and raw_cubin_file is not None
        and os.path.exists(raw_cubin_file)
        and not cuda_compile_utils._cuda_gencode_options_have_non_current_sass(
            gencode_options, current_arch
        )
    ):
        # Avoid re-running ptxas; the CUDA toolkit can lag the PTX version
        # emitted by Triton. This path is only valid when no extra SASS images
        # beyond the current GPU generation were requested.
        return [
            fatbinary,
            f"--create={cubin_file}",
            "-64",
            f"--image3=kind=elf,sm={current_arch},file={raw_cubin_file}",
            f"--image3=kind=ptx,sm={current_arch},file={asm_file}",
        ]

    if nvcc is None:
        raise RuntimeError("nvcc is required to build fatbin")

    cmd = [
        *([nvcc] if _IS_WINDOWS else shlex.split(nvcc)),
        "-fatbin",
        asm_file,
        "-o",
        cubin_file,
    ]
    for gencode_option in gencode_options:
        cmd.extend(["-gencode", gencode_option])
    return cmd


def get_device_information(device_type: str) -> dict[str, str]:
    """
    Gets all the current device information used to compile the .so.
    """
    metadata: dict[str, str] = {
        "AOTI_PLATFORM": sys.platform,
        "AOTI_MACHINE": platform.machine(),
        "AOTI_CPU_ISA": str(torch._inductor.cpu_vec_isa.pick_vec_isa()).upper(),
        "AOTI_COMPUTE_CAPABILITY": str(
            get_interface_for_device(device_type).get_compute_capability()
        ),
    }
    return metadata


from torch.utils._functools import prefetchable_cache as torch_key_cache


@torch_key_cache
def triton_key() -> str | None:
    from torch._inductor.runtime.triton_compat import (
        HAS_TRITON,
        triton_key as _triton_key_impl,
    )

    # Use triton_key instead of triton.__version__ as the version
    # is not updated with each code change
    if HAS_TRITON:
        return _triton_key_impl()
    return None


class CacheBase:
    @staticmethod
    @functools.cache
    def get_system() -> SystemInfo:
        with dynamo_timed("CacheBase.get_system.triton_key"):
            triton_version = triton_key()

        version_info: SystemVersionInfo = {"triton": triton_version}
        hash_input: SystemCacheInfo = {"version": version_info}
        try:
            device_info: SystemDeviceInfo = {"name": None}
            device_properties = torch.cuda.get_device_properties(
                torch.cuda.current_device()
            )
            if torch.version.cuda is not None:
                # Not the product name: SKUs of one chip report different names
                # and would otherwise never share a cache entry. Generated code
                # depends on the compute capability and the SM count (see
                # DeviceProperties).
                device_info["name"] = (
                    f"sm_{device_properties.major}{device_properties.minor}"
                    f"-{device_properties.multi_processor_count}"
                )
                version_info["cuda"] = torch.version.cuda
            else:
                device_info["name"] = device_properties.gcnArchName
                device_info["xcc_count"] = getattr(device_properties, "xcc_count", None)
                version_info["hip"] = torch.version.hip
            hash_input["device"] = device_info
        except (AssertionError, RuntimeError):
            # If CUDA is not installed, omit CUDA/HIP-specific device information.
            pass

        device_interface_info: dict[str, dict[str, object]] = {}
        for name, interface in get_registered_device_interfaces():
            # The registry contains both the base device name and indexed local
            # instances; collect cache metadata only once per backend.
            if ":" in name:
                continue

            # CacheBase.get_system() participates in every compile's FX graph
            # cache key, so a broken third-party backend must not break CPU-only
            # compilation.
            try:
                if not interface.is_available():
                    continue
                info = interface.get_cache_system_info()
                if info is None:
                    continue
                if not isinstance(info, dict):
                    raise TypeError(f"expected a dict or None, got {type(info)}")
                # Probe serializability here before key_from_json() and
                # update_local_cache() serialize this metadata later.
                json.dumps(info, sort_keys=True)
                device_interface_info[name] = info
            except Exception:
                log.warning(
                    "Failed to collect cache system info from device interface %s",
                    name,
                    exc_info=True,
                )
                continue

        if device_interface_info:
            hash_input["device_interfaces"] = device_interface_info

        return {
            **hash_input,
            "hash": SYSTEM_CACHE_KEY_STRATEGY.key_from_json(hash_input),
        }

    @staticmethod
    @clear_on_fresh_cache
    @functools.cache
    def get_local_cache_path() -> Path:
        return Path(os.path.join(cache_dir(), "cache", CacheBase.get_system()["hash"]))

    def __init__(self) -> None:
        self.system = CacheBase.get_system()

    def get_local_cache(self) -> dict[str, Any]:
        local_cache_path = self.get_local_cache_path()
        if not local_cache_path.is_file():
            return {}
        with open(local_cache_path) as local_cache_fp:
            local_cache = json.load(local_cache_fp)
        return local_cache["cache"]

    def update_local_cache(self, local_cache: dict[str, Any]) -> None:
        local_cache_path = self.get_local_cache_path()
        write_atomic(
            str(local_cache_path),
            json.dumps({"system": self.system, "cache": local_cache}, indent=4),
            make_dirs=True,
        )


class LocalCache(CacheBase):
    def lookup(self, *keys: str) -> dict[str, Any] | None:
        cache = self.get_local_cache()

        sub_cache = cache
        for key in keys:
            if key in cache:
                sub_cache = cache[key]
            else:
                return None

        return sub_cache

    def set_value(self, *keys: str, value: Any) -> None:
        cache = self.get_local_cache()

        sub_cache = cache
        for key in keys[0:-1]:
            sub_cache.setdefault(key, {})
            sub_cache = sub_cache[key]
        sub_cache[keys[-1]] = value

        self.update_local_cache(cache)


class PersistentCache(CacheBase):
    def lookup(
        self,
        choices: list[ChoiceCaller],
        op: str,
        inputs: str,
        benchmark: Callable[[Any], dict[ChoiceCaller, float]] | None,
        hint_override: int | None = None,
    ) -> dict[ChoiceCaller, float]:
        """
        Check to see if we have benchmarked the given choice callers. For each
        choice caller:

            1. Check local_cache[op][inputs][choice][precision], return benchmark if cached.
            2. If benchmark is not None:
                a. `max_autotune_gemm=True`: benchmark the choice, update
                    local_cache[op][inputs][choice], and return the benchmark.
                b. `max_autotune_gemm=False`: don't benchmark the choice, return nothing.
        """
        precision = fp32_matmul_precision_key()
        cache_key = f"{inputs}_{hint_override}" if hint_override is not None else inputs

        timings = {}

        def check_cache(cache: dict[str, Any]) -> bool:
            """Check if `cache` contains data for all the choices"""
            hit = True
            for choice in choices:
                choice_hash = choice.hash_key()
                if choice_hash in cache.get(op, {}).get(cache_key, {}).get(
                    precision, {}
                ):
                    # cache hit
                    timings[choice] = cache[op][cache_key][precision][choice_hash]
                else:
                    # cache miss
                    hit = False
                    break
            return hit

        local_cache = self.get_local_cache() if config.autotune_local_cache else {}
        if (not check_cache(local_cache)) and (benchmark is not None):
            # re-benchmark everything to try to get consistent numbers from the same machine
            timings = benchmark(choices)
            if not all(choice in timings for choice in choices):
                missing = [c for c in choices if c not in timings]
                raise AssertionError(
                    f"Benchmark results missing for choices: {missing}"
                )
            local_cache.setdefault(op, {})
            local_cache[op].setdefault(cache_key, {}).setdefault(precision, {})
            for choice, timing in timings.items():
                local_cache[op][cache_key][precision][choice.hash_key()] = timing

            self.update_local_cache(local_cache)

        return timings


# Placeholder that is patched with the real bytes of large constants.
_CONSTS_MAGIC_NUMBER = 0x1234567899ABCDEF


def get_lock_dir() -> str:
    lock_dir = os.path.join(cache_dir(), "locks")
    if not os.path.exists(lock_dir):
        os.makedirs(lock_dir, exist_ok=True)
    return lock_dir


def sha256_hash(data: bytes) -> str:
    return COMPACT_CACHE_KEY_STRATEGY.key(data)


def code_hash(code: str | bytes, extra: str | bytes = "") -> str:
    if extra:
        return CODE_CACHE_KEY_STRATEGY.key(code, extra)
    return CODE_CACHE_KEY_STRATEGY.key(code)


def get_path(
    basename: str, extension: str, specified_dir: str = ""
) -> tuple[str, str, str]:
    if specified_dir:
        if os.path.isabs(specified_dir):
            subdir = specified_dir
        else:
            subdir = os.path.join(cache_dir(), specified_dir)
    else:
        subdir = os.path.join(cache_dir(), basename[1:3])
    path = os.path.join(subdir, f"{basename}.{extension}")
    return basename, subdir, path


def get_hash(content: str | bytes, extra: str = "", hash_type: str = "code") -> str:
    if hash_type in {"amdgcn", "code", "ptx", "spv"}:
        return code_hash(content, extra)
    if hash_type in {"cubin", "hsaco", XPU_KERNEL_FORMAT}:
        return code_hash(repr(content))
    raise AssertionError(f"Unknown hash type {hash_type}")


class WritableTempFile:
    """
    Avoid "Permission denied error" on Windows:
      with tempfile.NamedTemporaryFile("w", suffix=".gv") as temp_file:
        # Not writable on Windows:
        # https://docs.python.org/3/library/tempfile.html#tempfile.NamedTemporaryFile

    Example:
        with WritableTempFile("w", suffix=".gv") as temp_file:
            tree.to_dotfile(temp_file.name)
    """

    def __init__(
        self, mode: str = "w", *, encoding: Any = None, suffix: Any = None
    ) -> None:
        self.mode = mode
        self.encoding = encoding
        self.suffix = suffix

    def __enter__(self) -> _TemporaryFileWrapper[Any]:
        self.temp_file = tempfile.NamedTemporaryFile(
            self.mode, encoding=self.encoding, suffix=self.suffix, delete=False
        )
        return self.temp_file

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.temp_file.close()
        try:
            os.unlink(self.temp_file.name)
        except OSError as e:
            if _IS_WINDOWS:
                # On Windows, some case temp file is opened and fail to unlink. Need to ignore it.
                pass
            else:
                raise e


def write(
    content: str | bytes,
    extension: str,
    extra: str = "",
    hash_type: str = "code",
    specified_dir: str = "",
    key: str | None = None,
) -> tuple[str, str]:
    if key is None:
        # use striped content to compute hash so we don't end up with different
        # hashes just because the content begins/ends with different number of
        # spaces.
        key = get_hash(content.strip(), extra, hash_type)
    basename, _subdir, path = get_path(key, extension, specified_dir)
    if not os.path.exists(path):
        write_atomic(path, content, make_dirs=True)
    return basename, path


def write_text(text: str) -> str:
    """
    Write the `text` to a file and return the path computed based on the hash.
    """
    return write(text, "txt")[1]


def write_atomic(
    path_: str,
    content: str | bytes,
    make_dirs: bool = False,
    encode_utf_8: bool = False,
) -> None:
    # Write into temporary file first to avoid conflicts between threads
    # Avoid using a named temporary file, as those have restricted permissions
    if not isinstance(content, (str, bytes)):
        raise AssertionError("Only strings and byte arrays can be saved in the cache")
    path = Path(path_)
    if make_dirs:
        path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{os.getpid()}.{threading.get_ident()}.tmp"
    write_mode = "w" if isinstance(content, str) else "wb"
    with tmp_path.open(write_mode, encoding="utf-8" if encode_utf_8 else None) as f:
        f.write(content)
    try:
        tmp_path.rename(target=path)
    except FileExistsError:
        if not _IS_WINDOWS:
            raise
        # On Windows file exist is expected: https://docs.python.org/3/library/pathlib.html#pathlib.Path.rename
        # Below two lines code is equal to `tmp_path.rename(path)` on non-Windows OS.
        # 1. Copy tmp_file to Target(Dst) file.
        shutil.copy2(src=tmp_path, dst=path)
        # 2. Delete tmp_file.
        os.remove(tmp_path)


@dataclasses.dataclass
class TensorMetadataAndValues:
    """
    TensorMetadata plus the elements as a list of raw values.
    Used for hashing inlined constants.
    """

    tensor_metadata: TensorMetadata
    values: list[Any]


def _ident(x: T) -> T:
    return x


def _unpicklable_error(key: str) -> NoReturn:
    raise RuntimeError(
        f"Attempted to unpickle an object that was pickled only for cache-key "
        f"hashing and cannot be reconstructed (key={key!r})"
    )


def extract_tensor_metadata_for_cache_key(t: Tensor) -> TensorMetadata:
    """
    Extracts the tensor metadata and removes fields of the TensorMetadata
    that are not needed for caching
    """
    meta = extract_tensor_metadata(t)
    if not hasattr(t, "_is_inductor_static"):
        meta = dataclasses.replace(meta, storage_offset=0, storage_bytes=None)

    # compile-on-one-rank: the index is the compiling rank's, and every rank is on
    # its own accelerator, so keeping it here means no rank can ever hit another's
    # cache entry. This is the only place the device index reaches the key -- the
    # graph hashed alongside it is the AOT one, which is already device-agnostic.
    from torch.fx.experimental.proxy_tensor import _coor_device_index_is_current

    if _coor_device_index_is_current(meta.device):
        meta = dataclasses.replace(meta, device=torch.device(meta.device.type))

    return meta


# Types that pickle handles natively via GLOBAL/INST opcodes even though their
# __reduce_ex__ may raise TypeError. We must not treat these as unpicklable in
# reducer_override to avoid infinite recursion.
# We use a tuple for isinstance() checks so subclasses are also matched
# (e.g. ABCMeta is a subclass of type).
_PICKLE_NATIVE_TYPES_TUPLE = (
    FunctionType,
    BuiltinFunctionType,
    BuiltinMethodType,
    MethodType,
    type,
)


def _get_stable_obj_key(obj: object) -> str | None:
    """Produce a deterministic string key for an otherwise-unpicklable object.

    Used by FxGraphCachePickler.reducer_override as a fallback for objects
    whose types don't support default pickling (e.g. pybind11 enums).

    For symbolic opaque objects, use the values Dynamo reads at trace time
    (see Note [Opaque Objects] in torch/_library/opaque_object.py). Return
    `None` if we cannot capture all the state the graph may depend on.
    """
    t = type(obj)
    type_id = f"{t.__module__}.{t.__qualname__}"

    # Enums are registered constants. Keep their name/value keys. For other
    # registered types, never fall back to probing e.g. ProcessGroup.name,
    # whose bound method repr includes the object's address.
    if opaque_object.is_custom_class(t) and not isinstance(obj, enum.Enum):
        members = opaque_object.get_opaque_obj_cache_key_members(obj)
        if members is None:
            return None
        return f"{type_id}:{repr(members)}"

    parts = []
    for accessor in (
        lambda o: o.type.name,  # pybind11 enum pattern
        lambda o: o.name,  # Python enum / named constant pattern
        lambda o: o.value,  # value-based pattern
    ):
        try:
            parts.append(str(accessor(obj)))
        except Exception:
            continue
    if parts:
        return f"{type_id}:{repr(parts)}"
    return None


def _qualified_type_name(obj: object) -> str:
    t = type(obj)
    return f"{t.__module__}.{t.__qualname__}"


class _TensorMetadataRef:
    """Wrap a tensor so cache picklers hash only its metadata, never its data."""

    __slots__ = ("tensor",)

    def __init__(self, tensor: Tensor) -> None:
        self.tensor = tensor

    def __repr__(self) -> str:
        meta = extract_tensor_metadata_for_cache_key(self.tensor)
        return f"_TensorMetadataRef({_qualified_type_name(self.tensor)}, {meta})"


class FxGraphCachePickler(pickle.Pickler):
    """
    Custom pickler to customize the pickling of some objects (Tensors), only for the
    purpose of computing a hash for keying into the FxGraphCache. Tensors contain
    objects that don't pickle and/or vary between runs, and we want to capture the
    data that allow us to compute a stable, but safe hash.
    """

    # Cache probe results so we only call __reduce_ex__ once per type.
    # Maps type -> True (pickleable) or False (unpickleable).
    # Class-level because a type's picklability doesn't change at runtime.
    _pickleable_type_cache: dict[type, bool] = {}

    def __init__(
        self,
        gm: torch.fx.GraphModule,
        has_user_defined_triton_kernels: bool = False,
        device_id_agnostic: bool = False,
    ) -> None:
        """
        Create an FX graph pickler. If include_non_inlined=True, then pickling will
        include the _values_ for all Tensors. (Note that any tensors are constants
        attached as attributes to the GraphModule). Otherwise, pickling will include
        only the metadata for these tensors.

        If device_id_agnostic=True, device indices in TensorMetadata are normalized
        to 0, so that the same graph on different GPUs produces identical bytes.
        """
        self._stream = io.BytesIO()
        self._device_id_agnostic = device_id_agnostic
        super().__init__(self._stream)

        self.dispatch_table = copyreg.dispatch_table.copy()
        self.dispatch_table.update(
            {
                FakeTensor: functools.partial(self._reduce_tensor),
                torch.Tensor: functools.partial(self._reduce_tensor),
                torch.nn.parameter.Parameter: functools.partial(self._reduce_tensor),
                _TensorMetadataRef: functools.partial(self._reduce_tensor_metadata_ref),
                torch.SymInt: functools.partial(self._reduce_symint),
                torch.SymFloat: functools.partial(self._reduce_symfloat),
                torch.SymBool: functools.partial(self._reduce_symbool),
                torch.fx.experimental._backward_state.BackwardState: functools.partial(
                    self._reduce_unsupported
                ),
                FakeScriptObject: functools.partial(self._reduce_fake_script_object),
            }
        )
        if has_user_defined_triton_kernels:
            # Need to use runtime type as GraphModule generates a singleton in __new__ function
            self.dispatch_table[gm.__class__] = functools.partial(
                self._reduce_graph_module
            )

        # Run with pickler.fast so it doesn't intern strings, making the hash result more predictable
        # TODO: pickler.fast is technically deprecated. Will this work on new python versions?
        self.fast = True

    # pyrefly: ignore [bad-override]
    def reducer_override(self, obj: object) -> Any:
        """Fallback reducer for objects not registered in dispatch_table.

        This handles extension types (e.g. pybind11 enums) that don't support
        default pickling.  Instead of bypassing the FX graph cache entirely,
        we serialize a deterministic string representation of the object which
        is sufficient for cache-key hashing.
        """
        t = type(obj)
        # Types already registered or handled by default pickle.
        # Use isinstance for _PICKLE_NATIVE_TYPES to cover subclasses
        # (e.g. ABCMeta is a subclass of type, and pickle handles all
        # type/class objects natively via GLOBAL opcode).
        if t in self.dispatch_table or isinstance(obj, _PICKLE_NATIVE_TYPES_TUPLE):
            return NotImplemented
        # Fast path: type already probed.
        if (pickleable := self._pickleable_type_cache.get(t)) is not None:
            if not pickleable:
                return self._reduce_unpicklable(obj)
            return NotImplemented
        # First encounter: probe whether the default reduce protocol works.
        try:
            result = obj.__reduce_ex__(pickle.DEFAULT_PROTOCOL)
        except (TypeError, AttributeError, pickle.PicklingError):
            self._pickleable_type_cache[t] = False
            return self._reduce_unpicklable(obj)
        except RuntimeError as e:
            if "is not pickleable" in str(e):
                self._pickleable_type_cache[t] = False
                return self._reduce_unpicklable(obj)
            raise
        # Default pickling works – let pickle handle it.
        self._pickleable_type_cache[t] = True
        return result

    @staticmethod
    def _reduce_unpicklable(
        obj: object,
    ) -> tuple[Callable[[str], NoReturn], tuple[str]]:
        key = _get_stable_obj_key(obj)
        if key is None:
            raise BypassFxGraphCache(
                f"Cannot produce stable cache key for unpicklable type "
                f"{type(obj).__qualname__}"
            )
        return _unpicklable_error, (key,)

    def _reduce_fake_tensor(
        self, t: Tensor
    ) -> tuple[Callable[[T], T], tuple[TensorMetadata]]:
        """
        Custom reducer to pickle FakeTensors.
        """
        metadata = extract_tensor_metadata_for_cache_key(t)
        if self._device_id_agnostic:
            metadata = dataclasses.replace(
                metadata, device=torch.device(metadata.device.type, 0)
            )
        return (_ident, (metadata,))

    def _reduce_tensor_metadata_ref(
        self, ref: _TensorMetadataRef
    ) -> tuple[Callable[..., Any], tuple[Any, ...]]:
        """Reduce a tensor to metadata only, applying device_id_agnostic if enabled."""
        tensor = ref.tensor
        _, (metadata,) = self._reduce_fake_tensor(tensor)
        return (_ident, ((_qualified_type_name(tensor), metadata),))

    def _reduce_tensor(
        self, t: Tensor
    ) -> tuple[Callable[[T], T], tuple[TensorMetadata | TensorMetadataAndValues]]:
        """
        Route fake tensors to metadata-only serialization and real tensors to
        constant serialization.
        """
        if is_fake(t):
            return self._reduce_fake_tensor(t)

        return self._reduce_constant_tensor(t)

    def _reduce_constant_tensor(
        self, t: Tensor
    ) -> tuple[Callable[[T], T], tuple[TensorMetadata | TensorMetadataAndValues]]:
        """Serialize a real tensor constant stored on the GraphModule."""
        from .graph import GraphLowering

        if t.is_mkldnn:
            # TODO: These tensors don't currently pickle, so we can't cache a compiled
            # graph containing them. Just fail now. If mkldnn tensors get pickling
            # support, we can remove this.
            CacheabilityValidator.check_tensor(t)

        metadata = extract_tensor_metadata_for_cache_key(t)
        if self._device_id_agnostic:
            metadata = dataclasses.replace(
                metadata, device=torch.device(metadata.device.type, 0)
            )

        # If this is a non-inlined frozen parameter, we consider the metadata only.
        if is_frozen_param(t) and not GraphLowering.can_inline_constant(t):
            return (_ident, (metadata,))

        # Very large tensors will be expensive to copy to cpu and hash. Let's at least
        # report any slowness.
        start = time()
        values = t.tolist()
        elapsed = time() - start
        if elapsed > 1.0:
            warnings.warn(
                f"FX graph cache copying of a large constant took {elapsed:.1}s. "
                "Please file an issue."
            )

        return (_ident, (TensorMetadataAndValues(metadata, values),))

    def _reduce_symint(self, s: SymInt) -> tuple[Callable[[T], T], tuple[str]]:
        """
        Custom reducer to pickle SymInts.
        """
        # Hash the symbolic expression without its concrete hint. FxGraphHashDetails
        # records strict input ranges separately. Guards are checked on lookup.
        return (_ident, (str(s),))

    def _reduce_symfloat(
        self, s: torch.SymFloat
    ) -> tuple[Callable[[T], T], tuple[str]]:
        """
        Custom reducer to pickle SymFloats.
        """
        # Same approach as _reduce_symint: use the string representation for
        # hashing.  Guards ensure correctness on cache reload.
        return (_ident, (str(s),))

    def _reduce_symbool(self, s: torch.SymBool) -> tuple[Callable[[T], T], tuple[str]]:
        """
        Custom reducer to pickle SymBools.
        """
        # Same approach as _reduce_symint: use the string representation for
        # hashing.  Guards ensure correctness on cache reload.
        return (_ident, (str(s),))

    def _reduce_unsupported(self, s: object) -> NoReturn:
        """
        Custom reducer to handle any objects that we don't support and therefore
        raise to bypass caching.
        """
        CacheabilityValidator.bypass("Reduce unsupported")

    def _reduce_graph_module(
        self, gm: torch.fx.GraphModule
    ) -> tuple[Any, tuple[dict[str, Any], str]]:
        """
        Custom reducer for graph module to handle irrelevant data for user
        defined triton kernels
        Essentially what we are doing here is a huge hack where user defined
        triton kernel contain a dynamo time side table and the arguments to the
        call_function are indices into this side table. These arguments are not
        for hashing purposes since we included the source code into the cache
        key and the numbers are prone to give false negatives due to ordering.
        """
        fn, (data, imports) = gm.__reduce__()
        code = data["_code"]
        code = re.sub(r"kernel_idx = \d+", "", code)
        code = re.sub(r"constant_args_idx = \d+", "", code)
        data["_code"] = code
        return fn, (data, imports)

    def _reduce_fake_script_object(
        self, t: FakeScriptObject
    ) -> tuple[Callable[..., Any], tuple[Any, ...]]:
        if t.real_obj is not None:
            cls = type(t.real_obj)
            # This is the only case where I'm sure it's cache safe.
            # I have not worked out the details for everything else
            # but I'm sure we could
            if (
                opaque_object.is_custom_class(cls)
                and opaque_object.should_hoist(cls)
                and not opaque_object.has_members(cls)
            ):
                return (_ident, (t.script_class_name,))
            if opaque_object.is_custom_class(cls):
                # Opaque types (e.g., DeviceMesh) may have cyclic references
                # that fast-mode pickling cannot handle.  Disable fast mode
                # before the subtree is pickled so the memo table tracks cycles.
                self.fast = False
        return (_ident, (t.wrapped_obj, t.script_class_name, t.real_obj))

    def dumps(self, obj: object) -> bytes:
        """
        Pickle an object and return a byte string.
        """
        try:
            self.dump(obj)
            return self._stream.getvalue()
        except (TypeError, AttributeError, pickle.PicklingError, ValueError) as e:
            CacheabilityValidator.bypass_for_pickle_error(e)
        except RuntimeError as e:
            # pybind11 raises RuntimeError with message like:
            # "<pybind11_builtins... object at 0x...> is not pickleable."
            if "pybind11" in str(e) and "is not pickleable" in str(e):
                CacheabilityValidator.bypass_for_pickle_error(e)
            raise
        finally:
            # Reset our stream for the next dump.
            self._stream.seek(0)
            self._stream.truncate(0)

    def get_hash(self, obj: object) -> str:
        """
        Serialize an object and return a hash of the bytes.
        """
        serialized_data = self.dumps(obj)
        return COMPACT_CACHE_KEY_STRATEGY.key(serialized_data)

    def get_key(self, obj: object) -> str:
        """
        Serialize an object and return an FX graph cache key.
        """
        serialized_data = self.dumps(obj)
        return FX_GRAPH_CACHE_KEY_STRATEGY.key(serialized_data)

    def debug_lines(self, inp: FxGraphHashDetails) -> list[str]:
        """
        Get a printable string describing in more detail all the attributes
        comprising an object. Useful for debugging when one graph hashes
        to a different value than another.
        """

        def get_str(obj: object) -> str:
            if isinstance(obj, torch.Tensor):
                return str(extract_tensor_metadata_for_cache_key(obj))
            elif isinstance(obj, bytes):
                val = obj.decode("utf-8", errors="replace")
                return val if len(val) <= 1024 else val[:1024] + "..."
            elif type(obj) in self.dispatch_table:
                # Run the reducer on the object
                return str(self.dispatch_table[type(obj)](obj)[1])
            else:
                return str(obj)

        lines = []
        for attr, obj in vars(inp).items():
            if isinstance(obj, list):
                for ii in range(len(obj)):
                    h = self.get_hash(obj[ii])
                    lines.append(f"[{h}] {attr}[{ii}]: {get_str(obj[ii])}")
            elif isinstance(obj, dict):
                for k, v in obj.items():
                    h = self.get_hash(v)
                    lines.append(f"[{h}] {attr}[{k}]: {get_str(v)}")
            else:
                h = self.get_hash(obj)
                lines.append(f"[{h}] {attr}: {get_str(obj)}")
        return lines


def build_code_hash(
    roots: list[str] | None, prefix: str, hasher: hashlib._Hash
) -> None:
    for lib in sorted(pkgutil.iter_modules(roots, prefix), key=lambda x: x.name):
        spec = lib.module_finder.find_spec(lib.name, None)
        if spec is None:
            raise AssertionError(f"Failed to find spec for module {lib.name}")
        module = spec.origin
        if module is None:
            raise AssertionError(f"Module spec for {lib.name} has no origin")
        with open(module, "rb") as f:
            hasher.update(spec.name.encode("utf-8"))
            hasher.update(f.read())
        if lib.ispkg:
            # need to also hash submodules
            build_code_hash(spec.submodule_search_locations, f"{spec.name}.", hasher)


@torch_key_cache
def torch_key() -> bytes:
    """
    Compute a key that contains relevant information about torch source files
    """
    with dynamo_timed("inductor_codecache_torch_key", log_pt2_compile_event=False):
        if not config.is_fbcode():

            def get_code_hash(root: str) -> bytes:
                # This function isn't meant to be used outside of torch_key, just a
                # helper for clarity. Instead, use torch_key() directly when you need
                # a hash representing the state of the source code.
                extra_files = (
                    "codegen/aoti_runtime/interface.cpp",
                    "codegen/aoti_runtime/streams.h",
                    "script.ld",
                )
                inductor_root = os.path.dirname(__file__)
                extra_files = [os.path.join(inductor_root, x) for x in extra_files]
                hasher = hashlib.sha256()
                hasher.update(torch.__version__.encode("utf-8"))
                build_code_hash([root], "", hasher)
                for path in extra_files:
                    if os.path.exists(path):
                        with open(path, "rb") as f:
                            hasher.update(f.read())
                return hasher.digest()

            return get_code_hash(_TORCH_PATH)

        from libfb.py import parutil

        return parutil.get_file_contents("torch/src_hash.txt").rstrip().encode("ascii")


def get_inductor_root() -> str:
    return os.path.dirname(__file__)


@dataclasses.dataclass
class OrderedSetHolder:
    """
    See FxGraphHashDetails. Holds a sorted list to support stable hashing
    of set kwargs.
    """

    items: list[Any]


class BypassFxGraphCache(Exception):
    """
    Exception to indicate that the FxGraphCache should be bypassed.
    """


@dataclasses.dataclass(frozen=True)
class CacheabilityValidator:
    """
    Centralized validation for deciding whether an FX graph can use the cache.

    The cache key pickler still defends itself when serializing arbitrary objects,
    but non-cacheable inputs should be rejected here before hashing starts.
    """

    gm: torch.fx.GraphModule
    example_inputs: Sequence[InputType] = ()
    fx_kwargs: _CompileFxKwargs | None = None
    require_shape_env: bool = True
    shape_env: ShapeEnv | None = None

    def validate(self) -> None:
        self._check_custom_passes()
        self._check_nested_region_inductor_config_patches()
        self._check_frozen_params()
        self._check_runtime_constant_folding()
        self._check_compiler_bisector()
        self._check_shape_env()
        self.validate_graph(include_constants=True)
        self._check_cache_key_object(self.example_inputs)
        if self.fx_kwargs is not None:
            self._check_cache_key_object(self.fx_kwargs)

    def validate_graph(self, include_constants: bool) -> None:
        for module in self.gm.modules():
            if not isinstance(module, torch.fx.GraphModule):
                continue
            for node in module.graph.nodes:
                target = node.target
                if (
                    isinstance(target, torch._ops.HigherOrderOperator)
                    and not target.cacheable()
                ):
                    # with_effects(token, op, *args) is as cacheable as the op it
                    # wraps: always for an OpOverload, per cacheable() for a HOP.
                    inner = (
                        node.args[1]
                        if target is torch.ops.higher_order.with_effects
                        else None
                    )
                    if not (
                        isinstance(inner, torch._ops.OpOverload)
                        or (
                            isinstance(inner, torch._ops.HigherOrderOperator)
                            and inner.cacheable()
                        )
                    ):
                        self.bypass(f"Can't cache HigherOrderOperator: {target.name()}")
                # TODO: this check is broken in two ways:
                # 1. FX uses "get_attr" (with underscore), not "getattr"
                # 2. It only checks for ScriptObject, not FakeScriptObject
                # Fixing it would also bypass AOTAutogradCache (which calls
                # _check_can_cache), so we'd need to decouple the two first.
                if node.op == "getattr" and isinstance(
                    getattr(self.gm, node.target), torch._C.ScriptObject
                ):
                    self.bypass("Can't cache torchbind objects")
                if include_constants and node.op == "get_attr":
                    try:
                        attr = self._get_attr(module, node.target)
                    except AttributeError:
                        continue
                    self._check_cache_key_object(attr)

    @staticmethod
    def check_tensor(t: Tensor) -> None:
        if t.is_mkldnn:
            CacheabilityValidator.bypass("mkldnn tensors unpickleable")

    @staticmethod
    def bypass(reason: str) -> NoReturn:
        raise BypassFxGraphCache(reason)

    @staticmethod
    def bypass_for_pickle_error(e: Exception) -> NoReturn:
        log.warning(
            "Failed to pickle cache key",
            exc_info=(type(e), e, e.__traceback__),
        )
        raise BypassFxGraphCache("Failed to pickle cache key") from e

    @staticmethod
    def _get_attr(module: torch.fx.GraphModule, target: str) -> Any:
        from torch.fx.graph_module import _get_attr

        return _get_attr(module, target)

    def _check_custom_passes(self) -> None:
        # Custom passes must implement the CustomGraphPass or we don't
        # know how to include them in the cache key calculation.
        # When timing is EARLY, pre-grad passes already ran before the cache
        # lookup so there's nothing to validate here.
        if resolve_pre_grad_pass_timing() != "early":
            for p in get_custom_graph_passes(config.pre_grad_custom_pass):
                if not isinstance(p, CustomGraphPass) or not p.uuid():
                    self.bypass("Unsupported pre grad custom pass")
        for p in itertools.chain(
            get_custom_graph_passes(config.post_grad_custom_pre_pass),
            get_custom_graph_passes(config.post_grad_custom_post_pass),
        ):
            if not isinstance(p, CustomGraphPass) or not p.uuid():
                self.bypass("Unsupported post grad custom pass")
        # Same with the joint custom passes
        for p in itertools.chain(
            get_custom_graph_passes(config.joint_custom_pre_pass),
            get_custom_graph_passes(config.joint_custom_post_pass),
        ):
            if not isinstance(p, CustomGraphPass) or not p.uuid():
                self.bypass("Unsupported joint custom pass")
        # We should find any users of _pre_fusion_custom_pass and _fuse_ddp_communication_passes
        # and ensure they are not passing us raw callables
        if config._pre_fusion_custom_pass is not None:
            if not isinstance(config._pre_fusion_custom_pass, CustomSchedulerPass):
                self.bypass("Unsupported _pre_fusion_custom_pass")
        if config._post_fusion_custom_pass is not None:
            if not isinstance(config._post_fusion_custom_pass, CustomSchedulerPass):
                self.bypass("Unsupported _post_fusion_custom_pass")
        for p in config._fuse_ddp_communication_passes:
            if callable(p) and not isinstance(p, CustomGraphPass):
                self.bypass("Unsupported _fuse_ddp_communication_pass")

    def _check_nested_region_inductor_config_patches(self) -> None:
        # Nested region config patches are hashed by pickling their raw value
        # (see _collect_nested_region_inductor_config_patches_for_hash). Unlike
        # top-level custom passes there is no uuid() fallback, so any callable is
        # conservatively treated as uncacheable.
        for _, config_patches in _collect_nested_region_inductor_config_patches(
            self.gm
        ):
            for key, value in config_patches.items():
                # A value may be a list of callables (e.g.
                # _fuse_ddp_communication_passes), so look inside sequences too.
                values = value if isinstance(value, (list, tuple)) else (value,)
                if any(callable(v) for v in values):
                    self.bypass(
                        f"Uncacheable nested region config '{key}': callable value"
                    )

    def _check_frozen_params(self) -> None:
        # Freezing can embed constants that wouldn't be static across runs.
        if has_frozen_params(self.gm) and not torch._utils_internal.justknobs_check(
            "pytorch/inductor:allow_freezing_with_caching"
        ):
            self.bypass("Skipping graph with frozen constants")

    def _check_runtime_constant_folding(self) -> None:
        if config.aot_inductor.use_runtime_constant_folding:
            self.bypass(
                "Runtime constant folding can introduce constants that aren't "
                "static across runs"
            )

    def _check_compiler_bisector(self) -> None:
        from torch._inductor.compiler_bisector import CompilerBisector

        if CompilerBisector.bisection_enabled:
            log.debug("don't cache graph when bisect enabled")
            self.bypass("compiler bisector enabled")

    def _check_shape_env(self) -> None:
        # The treatment of guards in the caching implementation requires that
        # we have a shape env.
        if self.require_shape_env and self.shape_env is None:
            log.debug("fx graph cache no shape env")
            self.bypass("No shape env")

    def _check_cache_key_object(
        self,
        obj: object,
        seen: set[int] | None = None,  # noqa: set_linter
    ) -> None:
        if seen is None:
            seen = set()  # noqa: set_linter

        obj_id = id(obj)
        if obj_id in seen:
            return
        seen.add(obj_id)

        if isinstance(obj, torch.Tensor):
            self.check_tensor(obj)
            return
        elif isinstance(obj, torch.fx.experimental._backward_state.BackwardState):
            self.bypass("Reduce unsupported")
        elif isinstance(obj, dict):
            for key, value in obj.items():
                self._check_cache_key_object(key, seen)
                self._check_cache_key_object(value, seen)
        elif isinstance(obj, (list, tuple, AbstractSet)):
            for item in obj:
                self._check_cache_key_object(item, seen)


_warned_pre_grad_pass_missing_uuid: OrderedSet[str] = OrderedSet()


def _custom_pass_has_uuid(custom_pass: object) -> bool:
    return isinstance(custom_pass, CustomGraphPass) and custom_pass.uuid() is not None


def _custom_pass_name(custom_pass: object) -> str:
    return getattr(custom_pass, "__qualname__", None) or type(custom_pass).__qualname__


def resolve_pre_grad_pass_timing() -> Literal["early", "late"]:
    """Resolve the effective pre-grad pass timing from the config.

    "default" is resolved based on whether the custom pass provides a UUID:
    passes with a UUID (or no custom pass) run "late" (after cache lookup),
    passes without a UUID run "early" (before cache lookup).

    Raises RuntimeError if a custom pass without a UUID is explicitly set to
    run "late", since the cache key cannot account for it.
    """
    timing: Literal["early", "late", "default"] = config.pre_grad_pass_timing
    custom_passes = get_custom_graph_passes(config.pre_grad_custom_pass)
    passes_missing_uuid = [
        custom_pass
        for custom_pass in custom_passes
        if not _custom_pass_has_uuid(custom_pass)
    ]
    missing_uuid_pass_names = (
        ", ".join(_custom_pass_name(custom_pass) for custom_pass in passes_missing_uuid)
        if passes_missing_uuid
        else "<none>"
    )

    if timing == "default":
        supports_late = not passes_missing_uuid
        timing = "late" if supports_late else "early"
        if timing == "early" and custom_passes:
            if missing_uuid_pass_names not in _warned_pre_grad_pass_missing_uuid:
                _warned_pre_grad_pass_missing_uuid.add(missing_uuid_pass_names)
                log.warning(
                    "pre_grad_custom_pass %s does not implement uuid(); "
                    "falling back to early timing (pre-grad pass cache will be bypassed). "
                    "Implement uuid() on your CustomGraphPass to enable caching.",
                    missing_uuid_pass_names,
                )
                CompileEventLogger.try_add_pt2_compile(
                    "backend_compile",
                    pre_grad_pass_missing_uuid=True,
                    pre_grad_pass_name=missing_uuid_pass_names,
                )

    if timing == "late" and passes_missing_uuid:
        raise RuntimeError(
            f"pre_grad_custom_pass {missing_uuid_pass_names} must implement uuid() to run late "
            "(after cache lookup). Either implement uuid() or set "
            "pre_grad_pass_timing to 'early'."
        )

    return timing


@dataclasses.dataclass
class HashableOpaqueValue:
    ordinal: int


def _collect_nested_region_inductor_config_patches(
    gm: torch.fx.GraphModule,
) -> tuple[tuple[str, dict[str, Any]], ...]:
    patches: list[tuple[str, dict[str, Any]]] = []

    def add_patches(name: str, nested_config: Any) -> None:
        config_patches = getattr(nested_config, "inductor_config_patches", None)
        if config_patches:
            patches.append((name, config_patches))

    for name, module in gm.named_modules():
        if not isinstance(module, torch.fx.GraphModule):
            continue
        add_patches(name, getattr(module, "meta", {}).get("nested_region_config"))
        for node in module.graph.find_nodes(
            op="call_function", target=torch.ops.higher_order.invoke_subgraph
        ):
            add_patches(
                f"{name}.{node.name}",
                node.meta.get("custom", {}).get("nested_region_config"),
            )
    return tuple(patches)


def _collect_nested_region_inductor_config_patches_for_hash(
    gm: torch.fx.GraphModule,
) -> tuple[tuple[str, tuple[tuple[str, Any], ...]], ...]:
    return tuple(
        (
            name,
            tuple((key, config_patches[key]) for key in sorted(config_patches)),
        )
        for name, config_patches in _collect_nested_region_inductor_config_patches(gm)
    )


# Note [Custom op registrations in cache keys]
# Any custom op registration that Inductor or AOTAutograd reads at compile time
# and bakes into the artifact must be included in `_custom_op_key_material`, or
# a warm FX graph / AOTAutograd cache can reuse a stale artifact after the
# registration changes. Kernel implementations are intentionally excluded
# because the artifact calls them through the dispatcher at runtime.
def _custom_op_key_material(op: torch._ops.OpOverload) -> tuple[Any, ...]:
    """Operator-owned schema, tags, and registrations affecting compiled output."""
    from torch._higher_order_ops.effects import _get_effect

    effect = _get_effect(op)
    holder = _simple_registry.get(op._name)
    symm_mem_args = (
        tuple(sorted(holder.symm_mem_args.get() or ())) if holder is not None else ()
    )
    try:
        out_variant = resolve_out_variant(op)
    except RuntimeError:
        # Key a sentinel so unlowered ops with invalid Tag.out don't fail hashing.
        out_variant_key: str | None = "<invalid>"
    else:
        out_variant_key = None if out_variant is None else str(out_variant._schema)
    return (
        str(op._schema),
        tuple(sorted(tag.name for tag in op.tags)),
        None if effect is None else effect.name,
        symm_mem_args,
        out_variant_key,
    )


class FxGraphHashDetails:
    """
    Object to capture all the details for a compiled FX graph relevant to computing
    a safe and stable cache key.
    """

    # Excluded kwargs param that are not stable between runs or that
    # don't affect compiled output (like compile_region_name which is
    # just a debug label).
    EXCLUDED_KWARGS = ["graph_id", "compile_region_name"]
    TENSOR_METADATA_KEYS = ("val", "example_value")
    LIKE_FACTORY_TARGETS = (
        torch.empty_like,
        torch.full_like,
        torch.ones_like,
        torch.rand_like,
        torch.randint_like,
        torch.randn_like,
        torch.zeros_like,
    )
    LIKE_FACTORY_PACKETS = (
        torch.ops.aten.empty_like,
        torch.ops.aten.full_like,
        torch.ops.aten.ones_like,
        torch.ops.aten.rand_like,
        torch.ops.aten.randint_like,
        torch.ops.aten.randn_like,
        torch.ops.aten.zeros_like,
    )

    OUTPUT_METADATA_LEAF_TYPES: frozenset[type] = frozenset(
        (
            torch.SymInt,
            torch.SymFloat,
            torch.SymBool,
            int,
            float,
            bool,
            str,
            type(None),
            torch.dtype,
        )
    )

    @classmethod
    def _contains_tensor(cls, value: object) -> bool:
        if isinstance(value, torch.Tensor):
            return True
        if isinstance(value, (list, tuple, OrderedSet, frozenset)):
            return any(cls._contains_tensor(x) for x in value)
        if isinstance(value, dict):
            return any(
                cls._contains_tensor(x)
                for x in itertools.chain(value.keys(), value.values())
            )
        return False

    @classmethod
    def _contains_cpu_tensor(cls, value: object) -> bool:
        if isinstance(value, torch.Tensor):
            return value.device.type == "cpu"
        if isinstance(value, (list, tuple, OrderedSet, frozenset)):
            return any(cls._contains_cpu_tensor(x) for x in value)
        if isinstance(value, dict):
            return any(
                cls._contains_cpu_tensor(x)
                for x in itertools.chain(value.keys(), value.values())
            )
        return False

    @staticmethod
    def _device_type(value: object) -> str | None:
        if isinstance(value, torch.device):
            return value.type
        if isinstance(value, str):
            try:
                return torch.device(value).type
            except RuntimeError:
                return None
        return None

    @classmethod
    def _is_factory_target(
        cls, target: object, targets: tuple[object, ...], packets: tuple[object, ...]
    ) -> bool:
        if target in targets or target in packets:
            return True
        overload_packet = getattr(target, "overloadpacket", None)
        return overload_packet in packets

    @classmethod
    def _tensor_metadata(cls, node: torch.fx.Node) -> tuple[Any, ...]:
        return tuple(
            node.meta[key] for key in cls.TENSOR_METADATA_KEYS if key in node.meta
        )

    @classmethod
    def _hashable_output_metadata(cls, node: torch.fx.Node) -> tuple[Any, ...]:
        """Hashable leaves of the node's output metadata.

        exact FakeTensor (Python or C++)          -> (leaf, aligned)
        other tensor or subclass                  -> (_TensorMetadataRef(leaf), aligned)
        torch.device                              -> device (rank index stripped under CooR)
        exact type in OUTPUT_METADATA_LEAF_TYPES  -> leaf
        anything else                             -> "module.QualName"
        """
        leaves: list[Any] = []
        for leaf in torch.utils._pytree.tree_leaves(cls._tensor_metadata(node)):
            if type(leaf) is FakeTensor or (
                type(leaf) is torch.Tensor and is_fake(leaf)
            ):
                # Key on alignment too: extract_tensor_metadata_for_cache_key
                # zeroes storage_offset for non-static intermediates, while
                # FallbackKernel checks tensor_is_aligned for assert_alignment.
                leaves.append((leaf, tensor_is_aligned(leaf)))
            elif isinstance(leaf, torch.Tensor):
                # Wrap non-fake tensors and tensor subclasses so picklers hash
                # metadata only (no `.tolist()`), apply `device_id_agnostic`, and
                # never fall through to subclass `__reduce_ex__`.
                leaves.append((_TensorMetadataRef(leaf), tensor_is_aligned(leaf)))
            elif isinstance(leaf, torch.device):
                from torch.fx.experimental.proxy_tensor import (
                    _coor_device_index_is_current,
                )

                # CooR: strip the compiling rank's device index, matching tensor metadata.
                leaves.append(
                    torch.device(leaf.type)
                    if _coor_device_index_is_current(leaf)
                    else leaf
                )
            elif type(leaf) in cls.OUTPUT_METADATA_LEAF_TYPES:
                leaves.append(leaf)
            else:
                leaves.append(_qualified_type_name(leaf))
        return tuple(leaves)

    @classmethod
    def _custom_op_output_metadata(
        cls, node: torch.fx.Node
    ) -> tuple[str, tuple[Any, ...], tuple[Any, ...]] | None:
        """(op name, op key info, output metadata) for ops outside
        `BUILTIN_NAMESPACES`, called directly or through a HOP such as
        auto_functionalized_v2 or with_effects, which take the op as an argument.

        Packets return `((overload, op key info), ...)`; overloads return the
        op key info directly.
        """
        if node.op != "call_function":
            return None

        ops: tuple[object, ...] = (node.target,)
        if isinstance(node.target, torch._ops.HigherOrderOperator):
            # Any argument: auto_functionalized_v2(op, ...), with_effects(token, op, ...)
            ops += tuple(node.args)

        for op in ops:
            if isinstance(op, torch._ops.OpOverloadPacket):
                # A packet's overloads share its namespace; reading it here avoids
                # building OpOverloads for skipped builtin packets.
                namespace = op._qualified_op_name.split("::", 1)[0]
            elif isinstance(op, torch._ops.OpOverload):
                namespace = op.namespace
            else:
                continue

            # Skip core builtin namespaces (`aten`, `prim`, `prims`); other
            # namespaces (user custom ops and torch extensions) are keyed.
            if namespace not in BUILTIN_NAMESPACES:
                if isinstance(op, torch._ops.OpOverloadPacket):
                    overloads = [
                        (name, getattr(op, name)) for name in sorted(op.overloads())
                    ]
                    op_meta: tuple[Any, ...] = tuple(
                        (name, _custom_op_key_material(ov)) for name, ov in overloads
                    )
                else:
                    op_meta = _custom_op_key_material(op)

                return str(op), op_meta, cls._hashable_output_metadata(node)
        return None

    @classmethod
    def _factory_device_type(cls, node: torch.fx.Node) -> str | None:
        if node.op != "call_function":
            return None

        is_default_device_factory = cls._is_factory_target(
            node.target,
            _default_device_constructor_targets(),
            _default_device_constructor_overload_packets(),
        )
        is_like_factory = cls._is_factory_target(
            node.target,
            cls.LIKE_FACTORY_TARGETS,
            cls.LIKE_FACTORY_PACKETS,
        )
        if not (is_default_device_factory or is_like_factory):
            return None

        device_type = cls._device_type(node.kwargs.get("device"))
        if device_type is not None:
            return device_type

        schema = getattr(node.target, "_schema", None)
        if schema is not None:
            for arg, value in zip(schema.arguments, node.args):
                if arg.name == "device":
                    device_type = cls._device_type(value)
                    if device_type is not None:
                        return device_type

        if is_like_factory:
            return None
        return torch.device(torch.get_default_device()).type

    @classmethod
    def _may_generate_cpu_cpp_code(
        cls, gm: torch.fx.GraphModule | None, example_inputs: Sequence[InputType]
    ) -> bool:
        if cls._contains_cpu_tensor(example_inputs):
            return True
        if gm is None:
            return False
        for module in gm.modules():
            if not isinstance(module, torch.fx.GraphModule):
                continue
            for node in module.graph.nodes:
                tensor_metadata = cls._tensor_metadata(node)
                if cls._contains_cpu_tensor(tensor_metadata):
                    return True
                if not cls._contains_tensor(tensor_metadata) and (
                    cls._factory_device_type(node) == "cpu"
                ):
                    return True
        return False

    @classmethod
    def _collect_tensor_device_types(
        cls, value: object, device_types: OrderedSet[str]
    ) -> None:
        if isinstance(value, torch.Tensor):
            device_types.add(value.device.type)
            return
        if isinstance(value, (list, tuple, OrderedSet, frozenset)):
            for item in value:
                cls._collect_tensor_device_types(item, device_types)
            return
        if isinstance(value, dict):
            for item in itertools.chain(value.keys(), value.values()):
                cls._collect_tensor_device_types(item, device_types)

    @classmethod
    def _graph_device_types(
        cls, gm: torch.fx.GraphModule | None, example_inputs: Sequence[InputType]
    ) -> OrderedSet[str]:
        device_types: OrderedSet[str] = OrderedSet()
        cls._collect_tensor_device_types(example_inputs, device_types)
        if gm is None:
            return device_types
        for module in gm.modules():
            if not isinstance(module, torch.fx.GraphModule):
                continue
            for node in module.graph.nodes:
                cls._collect_tensor_device_types(
                    cls._tensor_metadata(node), device_types
                )
                factory_device = cls._factory_device_type(node)
                if factory_device is not None:
                    device_types.add(factory_device)
        return device_types

    @staticmethod
    def _template_allow_tf32(
        device_types: OrderedSet[str],
        allow_tf32: Callable[[type[DeviceInterface]], bool],
    ) -> tuple[tuple[str, bool], ...]:
        # NotImplementedError means this device has no DeviceInterface.
        # allow_tf32 itself is not caught: a broken implementation should
        # fail the compile instead of being cached as ALLOW_TF32=False.
        flags: list[tuple[str, bool]] = []
        for device_type in sorted(device_types):
            try:
                iface = get_interface_for_device(device_type)
            except NotImplementedError:
                continue
            flags.append((device_type, bool(allow_tf32(iface))))
        return tuple(flags)

    def __init__(
        self,
        gm: torch.fx.GraphModule | None,
        example_inputs: Sequence[InputType],
        fx_kwargs: _CompileFxKwargs,
        inputs_to_check: Sequence[int],
    ) -> None:
        self.gm = gm
        # Replace opaque references with hashable ordinals. What's important
        # is that if the same reference appears twice then it's the same hash
        # value for each.
        processed_inputs: list[InputType | HashableOpaqueValue] = []
        seen_opaques: dict[int, HashableOpaqueValue] = {}
        for inp in example_inputs:
            if is_opaque_symbolic_type(type(inp)):
                if id(inp) not in seen_opaques:
                    seen_opaques[id(inp)] = HashableOpaqueValue(len(seen_opaques))
                processed_inputs.append(seen_opaques[id(inp)])
            else:
                processed_inputs.append(inp)
        self.example_inputs = processed_inputs
        self.cache_key_tag = cconfig.cache_key_tag
        self.nested_inductor_config_patches = (
            _collect_nested_region_inductor_config_patches_for_hash(gm)
            if gm is not None
            else ()
        )

        # Order kwargs so hashing is stable to changes in kwarg order. Although
        # it's technically a _CompileFxKwargs we don't actually need it typed as
        # such since we're just using it to generate a hash.
        self.fx_kwargs: dict[str, object] = {}
        for k, v in sorted(fx_kwargs.items()):
            if k not in self.EXCLUDED_KWARGS:
                if type(v) in (set, OrderedSet):  # noqa: set_linter
                    # Special case to handle set params. Python sets can't be
                    # ordered, so sort the elements and store them in a proxy.
                    self.fx_kwargs[k] = OrderedSetHolder(sorted(v))  # type: ignore[call-overload]
                else:
                    self.fx_kwargs[k] = v

        from torch._higher_order_ops.triton_kernel_wrap import (
            kernel_side_table,
            triton_kernel_wrapper_functional,
            triton_kernel_wrapper_mutation,
        )
        from torch._inductor.codegen.wrapper import (
            user_defined_triton_kernel_specialization,
            user_defined_triton_kernel_transitive_closure_source_code,
        )

        # Node meta will not be part of gm's reduce function, so lets remember
        # the kernel source code separately
        self.user_defined_triton_source: list[Any] = []
        if gm is not None:
            for module in gm.modules():
                if not isinstance(module, torch.fx.GraphModule):
                    continue
                for node in itertools.chain(
                    module.graph.find_nodes(
                        op="call_function", target=triton_kernel_wrapper_functional
                    ),
                    module.graph.find_nodes(
                        op="call_function", target=triton_kernel_wrapper_mutation
                    ),
                ):
                    from triton.runtime.autotuner import Autotuner

                    kernel = kernel_side_table.get_kernel(node.kwargs["kernel_idx"])
                    configs = None
                    if isinstance(kernel, Autotuner):
                        if kernel.configs:
                            configs = str(
                                sorted(
                                    sorted(str(kv) for kv in c.all_kwargs().items())
                                    for c in kernel.configs
                                )
                            )
                        kernel = kernel.fn

                    kernel_source = (
                        user_defined_triton_kernel_transitive_closure_source_code(
                            kernel
                        )
                    )
                    do_not_specialize, alignment_exclusions = (
                        user_defined_triton_kernel_specialization(kernel)
                    )
                    constant_args = kernel_side_table.get_constant_args(
                        node.kwargs["constant_args_idx"]
                    )
                    self.user_defined_triton_source.append(
                        (
                            kernel_source,
                            do_not_specialize,
                            alignment_exclusions,
                            constant_args,
                            configs,
                        )
                    )

        # When cudagraph_kernel_annotations is on, the per-call-site nn.Module FQN
        # is baked into the generated wrapper. nn_module_stack lives in node.meta,
        # which is excluded from gm's reduce (see above), so include it in the key
        # explicitly -- otherwise structurally-identical call sites (e.g. repeated
        # transformer layers) share a cache entry and all bake the first site's FQN.
        if config.triton.cudagraph_kernel_annotations and gm is not None:
            self.fqn_annotations: list[tuple[str, tuple[str, ...]]] = []
            for module in gm.modules():
                if not isinstance(module, torch.fx.GraphModule):
                    continue
                for node in module.graph.nodes:
                    stack = node.meta.get("nn_module_stack")
                    if stack:
                        self.fqn_annotations.append(
                            (node.name, tuple(v[0] for v in stack.values()))
                        )

        # gm's reduce function hashes code, not node meta, but a custom op's
        # fake, schema, and tags decide the sizes, strides, and mutations the
        # rest of the graph compiles against, so key on them.
        # TODO: AOTAutogradCache builds this from Dynamo's graph, which lacks ops that
        # run only in a custom op's backward (register_autograd). A change to such an
        # op's fake still hits because those ops first appear in the joint graph
        # traced after lookup. Fix by keying ops reachable from register_autograd's
        # backward or checking joint-graph custom ops.
        custom_op_output_metadata: list[
            tuple[str, tuple[Any, ...], tuple[Any, ...]]
        ] = []
        if gm is not None:
            for module in gm.modules():
                if not isinstance(module, torch.fx.GraphModule):
                    continue
                for node in module.graph.nodes:
                    if (entry := self._custom_op_output_metadata(node)) is not None:
                        custom_op_output_metadata.append(entry)

        if custom_op_output_metadata:
            # Unset when empty, so graphs without custom ops add nothing to the key.
            self.custom_op_output_metadata = custom_op_output_metadata

        # 'Deterministic algorithms' can affect codegen via lowering to cuda kernels.
        self.deterministic_algorithms_settings = (
            torch.are_deterministic_algorithms_enabled(),
            torch.is_deterministic_algorithms_warn_only_enabled(),
            torch.utils.deterministic.fill_uninitialized_memory,  # type: ignore[attr-defined]
        )

        # CPU C++ kernels specialize on torch.get_num_threads() when cpp.threads
        # is left at its runtime default and dynamic threading is disabled.
        # Include that resolved value so FX graph cache entries compiled under
        # one thread count are not reused under another.
        if (
            config.cpp.threads < 1
            and not config.cpp.dynamic_threads
            and self._may_generate_cpu_cpp_code(gm, example_inputs)
        ):
            self.cpp_runtime_thread_count = parallel_num_threads()

        # Provenance tracking level affects whether provenance data is stored
        # in the CompiledFxGraph, so it must be part of the cache key.
        # Note: the "trace" prefix is excluded from _cache_config_ignore_prefix,
        # so we add this explicitly.
        self.provenance_tracking_level = config.effective_provenance_tracking_level()
        self.provenance_tracking_to_timeline = (
            config.trace.provenance_tracking_to_timeline
        )
        self.provenance_profiler_markers = config.trace.provenance_profiler_markers

        # Factory ops with dtype=None are lowered using the ambient default dtype,
        # so cached code compiled under one default dtype is not valid under another.
        self.default_dtype = torch.get_default_dtype()

        # Global settings affecting matmul codegen.
        self.cuda_matmul_settings = (
            torch.backends.cuda.matmul.fp32_precision,
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        )
        # MM template ALLOW_TF32 follows DeviceInterface.allow_tf32. CUDA's
        # precision string is already in cuda_matmul_settings; this records the
        # resolved flag for every device in the graph so other backends
        # invalidate the FX graph cache when their flag changes.
        device_types = self._graph_device_types(gm, example_inputs)
        self.mm_template_allow_tf32 = self._template_allow_tf32(
            device_types, lambda iface: iface.allow_tf32()
        )
        # The conv templates follow DeviceInterface.conv_allow_tf32, which no
        # other field here covers.
        self.conv_template_allow_tf32 = self._template_allow_tf32(
            device_types, lambda iface: iface.conv_allow_tf32()
        )
        # mm_allow_tf32 adds no hint guard for dims under a strict user min/max,
        # so the key must distinguish strict dimensions from unconstrained ones.
        # Without this, an entry compiled with a plain mark_dynamic would replay
        # its guard onto a constrained dim and raise ConstraintViolationError.
        shape_env = FxGraphCache._get_shape_env()
        if shape_env is not None and (
            strict_syms := strict_constraint_symbols(shape_env)
        ):
            self.strict_constraint_symbols = sorted(str(s) for s in strict_syms)
            # Two strict ranges can cover the same example size. Replaying a
            # guard from [3, 10] at size 5 would narrow a later [3, 20] range.
            # Only strict symbols can trigger a constraint violation here.
            if not config.unsafe_skip_cache_dynamic_shape_guards:
                self.strict_constraint_ranges = sorted(
                    (str(s), str(shape_env.bound_sympy(s))) for s in strict_syms
                )

        # compile-on-one-rank changes wrapper and kernel codegen (runtime device
        # resolution, DeviceProperties(index=None)) even for graphs that contain no
        # coor::current_device node, so an entry compiled with it off must not be served
        # to a compile with it on -- that would hand back the device-baked artifact CooR
        # exists to avoid.
        from torch.fx.experimental.proxy_tensor import _coor_enabled

        self.compile_on_one_rank = _coor_enabled()

        # Deliberately conservative: after fake-tensor propagation an
        # unqualified accelerator device (e.g. "cuda") cannot be distinguished
        # from an explicit indexed device (e.g. "cuda:0"), so any graph that
        # touches the current accelerator keys on the current device index
        # (including graphs with only explicit indexed accelerator tensors).
        # The `gm is None` branch preserves #147405 behavior when no graph and
        # no tensor inputs are present. Pure-CPU graphs are skipped to preserve
        # cross-device CPU cache sharing, and compile_on_one_rank is skipped to
        # preserve cross-rank cache reuse.
        # An accelerator that is not initialized keys on index 0, which is what
        # FakeTensor gives an unqualified device then. Asking for the current
        # index would initialize it, and that raises in a forked child of a
        # process that already did.
        acc = torch.accelerator.current_accelerator()
        if (
            not self.compile_on_one_rank
            and acc is not None
            and (
                acc.type in device_types
                or (
                    gm is None
                    and not any(isinstance(x, torch.Tensor) for x in example_inputs)
                )
            )
            and torch.accelerator.is_available()
        ):
            self.default_cuda_device_index = (
                torch.accelerator.current_device_index()
                if is_accelerator_initialized(acc)
                else 0
            )

        # Also hash on various system info (including the triton compiler version).
        self.torch_version = torch_key()
        self.system_info = CacheBase.get_system()
        # With triton.tlx_mode set, the first V.choices access installs TLX, which
        # replaces config.inductor_choices_class; do that before snapshotting the
        # config.
        prepare_choices_class_for_cache_key()
        self.inductor_config = config.save_config_portable(
            ignore_private_configs=False, readonly_values=True
        )
        # pyrefly: ignore [missing-attribute]
        self.inductor_config_comms = config_comms.save_config_portable(
            ignore_private_configs=False, readonly_values=True
        )

        # Custom passes should provide an ID to hash when they run late (after cache lookup).
        if resolve_pre_grad_pass_timing() != "early":
            self.pre_grad_custom_pass = self._get_custom_pass_detail(
                config.pre_grad_custom_pass
            )
        self.post_grad_custom_pre_pass = self._get_custom_pass_detail(
            config.post_grad_custom_pre_pass
        )
        # TODO: change to more holistic config rather than bundled_autograd_cache
        self.precompile_enabled = torch._functorch.config.bundled_autograd_cache
        self.post_grad_custom_post_pass = self._get_custom_pass_detail(
            config.post_grad_custom_post_pass
        )
        self.joint_custom_pre_pass = self._get_custom_pass_detail(
            config.joint_custom_pre_pass
        )
        self.joint_custom_post_pass = self._get_custom_pass_detail(
            config.joint_custom_post_pass
        )
        self._pre_fusion_custom_pass = self._get_custom_pass_detail_unsafe(
            config._pre_fusion_custom_pass
        )
        self._post_fusion_custom_pass = self._get_custom_pass_detail_unsafe(
            config._post_fusion_custom_pass
        )
        self._fuse_ddp_communication_passes = self._get_custom_pass_detail_unsafe(
            config._fuse_ddp_communication_passes
        )

        # Register inductor backends and custom passes and get their UUIDs.
        init_backend_registration()
        from torchgen.aoti.fallback_ops import inductor_fallback_ops

        shim_tables = {"": inductor_fallback_ops}
        for device, overrides in device_op_overrides_dict.items():
            if (ops := overrides.get_aten_c_shim_ops()) is not None:
                shim_tables[device] = dict(ops)
        self.aten_c_shim_ops = json.dumps(shim_tables, sort_keys=True)
        self.custom_backend_passes = tuple(
            map(self._get_custom_pass_detail, custom_backend_passes.values())
        )

        # Save custom inductor codegen configs
        self.custom_backend_codegen_configs = {
            device: custom_config.save_config_portable(
                ignore_private_configs=False, readonly_values=True
            )
            for device, custom_config in custom_backend_codegen_configs.items()
            if custom_config is not None
        }
        implication_hashes = {
            device: custom_config._implication_hash
            for device, custom_config in custom_backend_codegen_configs.items()
            if isinstance(custom_config, _ImplicationConfigModule)
        }
        if implication_hashes:
            # FxGraphCachePickler includes these rule fingerprints through self.__dict__.
            self.custom_backend_codegen_implications = implication_hashes

        # Register the custom partitioner function
        self._custom_partitioner_fn = self._get_custom_partitioner_fn_detail(
            config.custom_partitioner_fn
        )

        # Include hint overrides in the cache key because _reduce_symint
        # only hashes symbol names, not hint values.
        self.var_to_hint_override: dict[str, int] = {}
        if shape_env is not None and shape_env.var_to_hint_override:
            self.var_to_hint_override = {
                str(sym): val
                for sym, val in sorted(
                    shape_env.var_to_hint_override.items(), key=lambda x: str(x[0])
                )
            }

    # This is mainly added to handle these two inductor configs, which are (unfortunately)
    # sometimes cache safe:
    # - _pre_fusion_custom_pass
    # - _post_fusion_custom_pass
    # - _fuse_ddp_communication_passes
    # Their types can be found in `torch/_inductor/config.py`, but:
    # - if they are string names, we can cache them safely (one is by default)
    # - if any of them are set to custom callables, we will need to cache miss
    # Future work is for someone to find any places where these functions are used
    # and force them to be of type CustomGraphPass, so we can guarantee serialization.
    def _get_custom_pass_detail_unsafe(self, custom_pass: Any) -> Any | None:
        if not custom_pass:
            return None
        if isinstance(custom_pass, list):
            return [self._get_custom_pass_detail_unsafe(x) for x in custom_pass]
        if isinstance(custom_pass, tuple):
            return tuple(self._get_custom_pass_detail_unsafe(x) for x in custom_pass)
        if isinstance(custom_pass, str):
            return custom_pass
        if isinstance(custom_pass, CustomPassBase):
            return custom_pass.uuid()
        if callable(custom_pass):
            # Returning None is safe here because we raise an explicit bypass error
            # later if we detect these passes are set to callables
            return None
        raise AssertionError(f"unknown config type: {str(type(custom_pass))}")

    def _get_custom_pass_detail(
        self,
        custom_pass: (
            CustomGraphPassCallable
            | list[CustomGraphPassCallable]
            | tuple[CustomGraphPassCallable, ...]
            | CustomGraphModulePass
            | None
        ),
    ) -> Any | None:
        if not custom_pass:
            # Empty custom-pass lists mean no passes, matching None.
            return None
        if isinstance(custom_pass, (list, tuple)):
            return tuple(self._get_custom_pass_detail(x) for x in custom_pass)
        if not isinstance(custom_pass, (CustomGraphPass, CustomGraphModulePass)):
            raise AssertionError(f"unknown custom pass type: {str(type(custom_pass))}")
        return custom_pass.uuid()

    def _get_custom_partitioner_fn_detail(
        self, custom_partitioner_fn: CustomPartitionerFnType
    ) -> Any | None:
        if not custom_partitioner_fn:
            return None
        if not isinstance(custom_partitioner_fn, CustomPartitionerFn):
            raise AssertionError(
                f"Expected CustomPartitionerFn, got {type(custom_partitioner_fn)}"
            )
        return custom_partitioner_fn.uuid()


def compiled_fx_graph_hash(
    gm: torch.fx.GraphModule,
    example_inputs: Sequence[InputType],
    fx_kwargs: _CompileFxKwargs,
    inputs_to_check: Sequence[int],
) -> tuple[str, list[str]]:
    """
    Generate a unique hash of the FX graph for caching.
    """
    details = FxGraphHashDetails(gm, example_inputs, fx_kwargs, inputs_to_check)
    has_user_defined_triton_kernels = len(details.user_defined_triton_source) != 0
    pickler = FxGraphCachePickler(gm, has_user_defined_triton_kernels)

    # The prefix distinguishes among the other kinds of objects we
    # cache in this module.
    key = pickler.get_key(details)
    debug_lines = pickler.debug_lines(details)
    return key, debug_lines


def add_ephemeral_timeout_increase_for_distributed(time_saved_ns: int) -> int:
    """
    Ephemerally increases the NCCL timeout when compiling for a distributed job
    Returns amount of seconds increased
    """
    if not torch.distributed.is_available() or not torch.distributed.is_initialized():
        return 0

    increased_timeout_sec = int(time_saved_ns // 1e9)  # convert to seconds

    if config.is_fbcode():
        fudge_factor = torch._utils_internal.justknobs_getval_int(
            "pytorch/remote_cache:ephemeral_timeout_fudge_factor_percentage"
        )
        log.info(
            "Ephemeral NCCL timeout increase fudge factor %d and original increase value %d",
            fudge_factor,
            increased_timeout_sec,
        )
        increased_timeout_sec += int(increased_timeout_sec * fudge_factor / 100)

    log.info("Increasing NCCL timeout by %d", increased_timeout_sec)
    dist.distributed_c10d._add_ephemeral_timeout_for_all_pgs(
        timedelta(seconds=increased_timeout_sec)
    )
    return increased_timeout_sec


class GuardedCache(Generic[T]):
    """
    Mixin for caches that have guards associated with their entries.
    """

    @classmethod
    def _get_tmp_dir_for_key(cls: type[GuardedCache[T]], _key: str) -> str:
        raise NotImplementedError("Implement _get_tmp_dir_for_key on parent class")

    @classmethod
    def _record_result(
        cls: type[GuardedCache[T]],
        key: str,
        local_hit: bool,
        local_miss: bool,
        remote_hit: bool,
        remote_miss: bool,
    ) -> None:
        raise NotImplementedError("Implement _record_result on parent class")

    @classmethod
    def iterate_over_candidates(
        cls: type[GuardedCache[T]],
        local: bool,
        remote_cache: RemoteCache[JsonDataTy] | None,
        key: str,
    ) -> Generator[tuple[T, bytes, bool], None, None]:
        """
        Yield (entry, pickled_content, is_local) for every entry stored under
        `key`: all local entries first, then the remote one, if any. Entries that
        fail to load are logged and skipped.
        """
        if local:
            yield from cls._iterate_local_candidates(key)
        if remote_cache:
            yield from cls._iterate_remote_candidates(remote_cache, key)

    @classmethod
    def _iterate_local_candidates(
        cls: type[GuardedCache[T]], key: str
    ) -> Generator[tuple[T, bytes, bool], None, None]:
        subdir = cls._get_tmp_dir_for_key(key)
        try:
            names = sorted(os.listdir(subdir))
        except FileNotFoundError:
            # Nothing was ever written for this key, or another process cleared
            # the cache out from under us. The local cache root is shared across
            # processes, so checking os.path.exists() first would only narrow the
            # race, not close it. Either way there are no candidates: a miss.
            names = []
        except OSError:
            # Anything else (a bad mode on the cache dir, a dead mount) is not a
            # race and is worth surfacing, but it still leaves no candidates.
            log.warning("%s unable to list cache entries", cls.__name__, exc_info=True)
            names = []
        for path in names:
            if path.startswith("."):
                continue  # Skip temp files from concurrent write_atomic() calls
            try:
                with open(os.path.join(subdir, path), "rb") as f:
                    content = f.read()
                    yield pickle.loads(content), content, True
            except FileNotFoundError:
                continue  # Raced with a concurrent cache clear
            except Exception:
                log.warning(
                    "%s unable to load compiled graph", cls.__name__, exc_info=True
                )

    @classmethod
    def _iterate_remote_candidates(
        cls: type[GuardedCache[T]], remote_cache: RemoteCache[JsonDataTy], key: str
    ) -> Generator[tuple[T, bytes, bool], None, None]:
        try:
            if (cache_data := remote_cache.get(key)) is not None:
                if not isinstance(cache_data, dict):
                    raise AssertionError(
                        f"Expected dict from remote cache, got {type(cache_data)}"
                    )
                data = cache_data["data"]
                if not isinstance(data, (str, bytes)):
                    raise AssertionError(
                        f"Expected str or bytes for cache data, got {type(data)}"
                    )
                content = base64.b64decode(data)
                yield pickle.loads(content), content, False
        except Exception:
            log.warning("%s unable to load compiled graph", cls.__name__, exc_info=True)

    @classmethod
    def find_guarded_entry(
        cls: type[GuardedCache[T]],
        key: str,
        local: bool,
        remote_cache: RemoteCache[JsonDataTy] | None,
        evaluate_guards: Callable[[str, list[int] | list[torch.SymInt]], bool],
        hints: list[int],
    ) -> tuple[T | None, bytes | None, CacheInfo]:
        """
        Find the first cache entry in iterate_over_candidates that passes `evaluate_guards`.

        Args:
            key: The cache key to look up
            local: Whether to check the local cache
            remote_cache: The remote cache to check, if any
            evaluate_guards: Function that evaluates whether a guard passes the check,
                given a list of hint values and the guard expression.
            hints: List of symint hints paired with evaluate_guards

        Returns:
            A tuple of (entry, pickled_content, cache_info). entry and
            pickled_content are None if no candidate passed its guards.
        """
        graph = None
        pickled_content = None
        result_status = "full_miss"
        sample_guards_expr = None
        in_local = False

        for candidate, content, in_local in cls.iterate_over_candidates(
            local, remote_cache, key
        ):
            if not hasattr(candidate, "guards_expr"):
                raise AssertionError(
                    f"Cache candidate {type(candidate)} missing 'guards_expr' attribute"
                )
            guards_expr = candidate.guards_expr  # type: ignore[attr-defined]
            if guards_expr:
                # If there's not a cache hit, we don't want the evaluation to
                # affect the current env, e.g., cause the creation of new guards,
                # so we evaluate with the hints instead of the symbols.
                sample_guards_expr = guards_expr
                if not evaluate_guards(guards_expr, hints):
                    result_status = "guard_miss"
                    continue
            # No guards to evaluate, or they all passed: a hit.
            graph = candidate
            pickled_content = content
            result_status = "hit"
            break

        info: CacheInfo = {"cache_status_detailed": result_status}
        if sample_guards_expr is not None:
            info["cache_status_guard_expr"] = sample_guards_expr

        # Record hits/misses for compilation event logging. The tricky part is that a
        # remote hit would imply a local miss (if local caching is enabled).
        local_hit = graph is not None and in_local
        remote_hit = graph is not None and not in_local
        local_miss = (graph is None or remote_hit) and local
        remote_miss = graph is None and remote_cache is not None
        cls._record_result(
            key,
            local_hit=local_hit,
            local_miss=local_miss,
            remote_hit=remote_hit,
            remote_miss=remote_miss,
        )

        return graph, pickled_content, info

    @classmethod
    def _filter_backed_symints(
        cls: type[GuardedCache[T]], inputs: Sequence[InputType]
    ) -> list[torch.SymInt]:
        """
        Get the backed SymInt objects from the input list. Note that we can never
        have guards that depend on unbacked symint.
        """
        return [
            s for s in inputs if isinstance(s, torch.SymInt) and has_guarding_hint(s)
        ]

    @classmethod
    def _get_shape_env(cls: type[GuardedCache[T]]) -> ShapeEnv | None:
        """
        Helper to get the shape env from the tracing context.
        """
        ctx = torch._guards.TracingContext.try_get()
        if not ctx or not ctx.fake_mode:
            return None
        return ctx.fake_mode.shape_env


@CacheArtifactFactory.register
class InductorCacheArtifact(CacheArtifact):
    @override
    def populate_cache(self) -> None:
        FxGraphCache._write_to_local_cache(self.key, self.content)

    @override
    @staticmethod
    def type() -> str:
        return "inductor"


class FxGraphCache(GuardedCache[CompiledFxGraph]):
    """
    Supports caching and reusing compiled Fx graphs.

    The overall strategy is as follows:
    - This cache stores entries on disk. When saving an entry, we can't
      serialize callables (that could be C++, Triton, etc.), so we serialize
      their own disk cache location. We then recreate the compiled artifact
      after fetching from disk.
    - For indexing the cache, we gather the fields relevant to identifying an
      FxGraph (the graph module, graph inputs, system settings etc.) into an
      FxGraphCacheDetails object, pickle it, and compute a hash for the key.
      See FxGraphCachePickler.
    - Among the metadata we store, we also include a guards expression that's
      appropriate for validating any symbols for Tensor arguments that have
      symbolic bounds. On cache lookup then, we evaluate those guards in the
      current context to validate that a cached entry can be served.
    - A given graph could have multiple compiled versions, corresponding to
      different sets of guards. Therefore, we store cache entries in the form:
          <temp dir>/<fx graph hash>/<serialized metadata>
    - On lookup, we compute the key from the graph details, iterate over all
      leaf files in the corresponding subdirectory, deserialize the entry, and
      evaluate its guards expression. If the evaluation succeeds, we have a
      cache hit. If it fails, we compile the graph and store a new entry.
    - Finally, on a cache hit, we need to make sure any guards that would
      have been created during compilation are added to the current context.
    """

    # TODO(masnesral): Investigate whether it's beneficial to store compiled graphs
    # in an in-memory cache after loading from disk.
    @staticmethod
    def _get_tmp_dir() -> str:
        """
        Get the toplevel temporary directory for storing compiled graphs.
        """
        return os.path.join(cache_dir(), "fxgraph")

    @classmethod
    def _get_tmp_dir_for_key(cls: type[FxGraphCache], key: str) -> str:
        """
        Return the disk location for a given cache key.
        """
        return os.path.join(FxGraphCache._get_tmp_dir(), key[1:3], key)

    @classmethod
    def _record_result(
        cls: type[FxGraphCache],
        key: str,
        local_hit: bool,
        local_miss: bool,
        remote_hit: bool,
        remote_miss: bool,
    ) -> None:
        """
        Called by GuardedCache to record hit/miss statistics.
        """
        if local_hit:
            cache_stats.hit("LocalFxGraphCache")
            CompileEventLogger.try_(
                CompileEventLogger.increment_toplevel,
                "inductor_fx_local_cache_hit_count",
            )
        if remote_hit:
            CompileEventLogger.try_(
                CompileEventLogger.increment_toplevel,
                "inductor_fx_remote_cache_hit_count",
            )
            CompileEventLogger.try_(
                CompileEventLogger.add_to_set_toplevel,
                "inductor_fx_remote_cache_hit_keys",
                key,
            )
        if local_miss:
            cache_stats.miss("LocalFxGraphCache")
            CompileEventLogger.try_(
                CompileEventLogger.increment_toplevel,
                "inductor_fx_local_cache_miss_count",
            )
        if remote_miss:
            CompileEventLogger.try_(
                CompileEventLogger.increment_toplevel,
                "inductor_fx_remote_cache_miss_count",
            )
            CompileEventLogger.try_(
                CompileEventLogger.add_to_set_toplevel,
                "inductor_fx_remote_cache_miss_keys",
                key,
            )

    @staticmethod
    def cache_hit_post_compile(
        graph: CompiledFxGraph,
        cache_info: CacheInfo,
        constants: CompiledFxGraphConstants,
        fx_kwargs: Mapping[str, Any] | None = None,
    ) -> tuple[CompiledFxGraph | None, CacheInfo]:
        """
        Cache specific post compile steps that need to run if we find a graph in the cache
        This includes putting bundled triton artifacts in the right place,
        reloading the PyCodeCache artifact, etc.

        These don't always happen (i.e. on a cache miss, so they are in a separate function from
        CompiledFxGraph.post_compile)
        """
        if bundle := graph._triton_bundle:
            triton_bundler_meta = TritonBundler.read_and_emit(bundle)
            if (meta := triton_bundler_meta) is not None:
                cache_info["triton_bundler_meta"] = str(meta)
                CompileEventLogger.try_add_pt2_compile(
                    "inductor_compile", cached_kernel_names=meta.cached_kernel_names
                )
                CompileEventLogger.try_add_pt2_compile(
                    "AOTAutogradCache.inductor_load",
                    cached_kernel_names=meta.cached_kernel_names,
                )
                if len(meta.cached_kernel_names) > 0:
                    CompileEventLogger.try_(
                        CompileEventLogger.increment_toplevel, "num_triton_bundles"
                    )

        try:
            artifact_path = graph.after_deserialization(constants)

            from .graph import GraphLowering

            # This is used by tests to check the output for specific details.
            if GraphLowering.save_output_code is not None:
                GraphLowering.save_output_code(graph.source_code)

        except OSError:
            # Not expected, but in case the PyCodeCache entry is removed from
            # underneath us, treat it as a cache miss and recompile.
            return None, cache_info

        inductor_meta = autotune_cache.inductor_meta_from_config()
        code = graph.source_code
        AutotuneCacheBundler.begin_compile(inductor_meta, code=code)
        graph._set_compile_context_for_autotune_cache()

        # Increment the cached metrics/counters by the amounts recorded when the FX
        # graph was compiled for this cache entry. Pretending these counters
        # were incremented normally is useful for testing with the cache enabled.
        metrics.CachedMetricsHelper.apply_deltas(graph.metrics_deltas)
        counters["inductor"] += graph.counter_deltas

        output_code_log.debug("Output code: \n%s", code)
        output_code_log.debug("Output code written to: %s", artifact_path)
        current_fx_kwargs = cast(
            "_CompileFxKwargs",
            {**graph.fx_kwargs, "graph_id": None, **(fx_kwargs or {})},
        )
        graph.fx_kwargs = current_fx_kwargs
        trace_structured(
            "artifact",
            metadata_fn=lambda: fx_graph_runnable_metadata(current_fx_kwargs),
            payload_fn=lambda: annotate_fx_graph_runnable(
                graph.runnable_graph_str, current_fx_kwargs
            ),
        )
        trace_structured(
            "inductor_post_grad_graph",
            payload_fn=lambda: graph.inductor_post_grad_graph_str,
        )
        trace_structured(
            "inductor_output_code",
            lambda: {
                "filename": artifact_path,
                "file_path": os.path.abspath(artifact_path),
            },
            payload_fn=lambda: code,
        )
        trace_structured(
            "artifact",
            metadata_fn=lambda: {
                "name": "inductor_provenance_tracking_node_mappings",
                "encoding": "json",
            },
            payload_fn=lambda: graph.inductor_provenance_mapping_str,
        )
        trace_structured(
            "artifact",
            metadata_fn=lambda: {
                "name": "inductor_provenance_tracking_kernel_stack_traces",
                "encoding": "json",
            },
            payload_fn=lambda: graph.inductor_provenance_stack_traces_str,
        )
        if (
            get_metrics_context().in_progress()
            and graph.inductor_provenance_stack_traces_str
        ):
            get_metrics_context().add_to_set(
                "inductor_provenance", graph.inductor_provenance_stack_traces_str
            )
        return graph, cache_info

    @staticmethod
    def _lookup_graph(
        key: str,
        example_inputs: Sequence[InputType],
        local: bool,
        remote_cache: RemoteCache[JsonDataTy] | None,
        constants: CompiledFxGraphConstants,
        evaluate_guards: Callable[[str, list[int] | list[torch.SymInt]], bool]
        | None = None,
        fx_kwargs: Mapping[str, Any] | None = None,
    ) -> tuple[CompiledFxGraph | None, CacheInfo]:
        """
        Lookup a compiled graph in the cache by key. On a hit, return the
        deserialized CompiledFxGraph object. On a miss, return None.
        `constants` tracks a list of constants, or a way to obtain the list of constants
        associated with a given cache entry
        `evaluate_guards` allows AOTAutogradCache and other callers to customize
        what constitutes a guard success. Normally, a guard hit happens if
        `shape_env.evaluate_guards_expression` returns True.
        """
        shape_env = FxGraphCache._get_shape_env()
        if shape_env is None:
            raise AssertionError("ShapeEnv is not set for guard evaluation")

        symints = FxGraphCache._filter_backed_symints(example_inputs)
        hints = [guarding_hint_or_throw(s) for s in symints]

        # If this config is turned on, everything is a guard hit and we check nothing
        if config.unsafe_skip_cache_dynamic_shape_guards:
            # This also makes it so we don't add anything to the dynamic
            # shape environment
            evaluate_guards = lambda x, y: True  # noqa: E731

        if evaluate_guards is None:
            evaluate_guards = shape_env.evaluate_guards_expression

        cache_info: CacheInfo = {}

        # Use the find_graph_for_key method to find a graph for the given key
        graph, pickled_content, guard_info = FxGraphCache.find_guarded_entry(
            key, local, remote_cache, evaluate_guards, hints
        )
        cache_info.update(guard_info)
        if graph is None:
            return None, cache_info

        # Validate extern_libs (e.g. libdevice) match the current env.
        if graph.extern_libs_key is not None:
            if FxGraphCache._current_extern_libs_key() != graph.extern_libs_key:
                cache_info["cache_status_detailed"] = "guard_miss"
                return None, cache_info

        CacheArtifactRecorder(InductorCacheArtifact.type(), key).record_if_present(
            pickled_content
        )

        # Now re-evaluate with the symints to add any guards to the current env.
        if graph.guards_expr:
            check = bool(evaluate_guards(graph.guards_expr, symints))
            if check is not True:
                raise AssertionError(f"expected check to be True, got {check}")
            log.debug(
                "fx graph cache key %s post-load guards: %s", key, shape_env.guards
            )

        return FxGraphCache.cache_hit_post_compile(
            graph, cache_info, constants, fx_kwargs
        )

    @staticmethod
    def _current_extern_libs_key() -> str | None:
        """
        Fingerprint of the extern libs (e.g. libdevice) the current Triton backend
        links against, or None if it can't be computed (e.g. no Triton backend).
        """
        try:
            backend = torch.utils._triton.triton_backend()
            return torch.utils._triton._extern_libs_key(backend)
        except Exception:
            return None

    @staticmethod
    def _write_to_local_cache(key: str, content: bytes) -> None:
        subdir = FxGraphCache._get_tmp_dir_for_key(key)
        if not os.path.exists(subdir):
            os.makedirs(subdir, exist_ok=True)

        # Use a hash of the serialized CompiledFxGraph to get a unique file
        # name. The specific name doesn't matter since a lookup involves
        # iterating over all entries in the parent subdir.
        path = os.path.join(subdir, sha256_hash(content))
        write_atomic(path, content, make_dirs=True)

    @staticmethod
    def _save_graph(
        key: str,
        compiled_graph: OutputCode,
        example_inputs: Sequence[InputType],
        local: bool,
        remote_cache: RemoteCache[JsonDataTy] | None,
    ) -> None:
        """
        Store a serialized CompiledFxGraph on disk.
        """
        from .compile_fx import CompiledFxGraph

        if not isinstance(compiled_graph, CompiledFxGraph):
            raise AssertionError(f"serialization for {type(compiled_graph)} NYI")

        # Before serializing, compute the guard expression that will be used to
        # ensure that a CompiledFxGraph is valid when loaded from the cache. It's
        # sufficient to consider only the SymInt args to the fx graph since the
        # Tensor shapes are already captured in the hash for the cache key. Any
        # Tensor arg with a symbolic shape will have a SymInt arg for the graph.
        shape_env = FxGraphCache._get_shape_env()
        if shape_env is None:
            raise AssertionError("ShapeEnv is not set for cache serialization")
        symints = FxGraphCache._filter_backed_symints(example_inputs)
        guards = shape_env.get_pruned_guards(symints)
        compiled_graph.guards_expr = shape_env.produce_guards_expression(
            placeholders=symints, guards=guards
        )
        if (extern_libs_key := FxGraphCache._current_extern_libs_key()) is not None:
            compiled_graph.extern_libs_key = extern_libs_key
        disk_compiled_graph = copy(compiled_graph)
        disk_compiled_graph.prepare_for_serialization()

        try:
            content = pickle.dumps(disk_compiled_graph)
        except Exception:
            log.warning(
                "fx graph cache unable to serialize compiled graph", exc_info=True
            )
            counters["inductor"]["fxgraph_cache_pickle_error"] += 1
            return

        try:
            CacheArtifactRecorder(InductorCacheArtifact.type(), key).record(content)
            if local:
                FxGraphCache._write_to_local_cache(key, content)
                cache_stats.put("LocalFxGraphCache")

            if remote_cache:
                time_taken_ms = int((disk_compiled_graph._time_taken_ns or 0) // 1e6)
                cache_data: JsonDataTy = {
                    "data": base64.b64encode(content).decode("ascii"),
                    "time_taken_ms": time_taken_ms,
                }
                remote_cache.put(key, cache_data)
        except Exception:
            log.warning("fx graph unable to write to cache", exc_info=True)
            counters["inductor"]["fxgraph_cache_write_error"] += 1

    @staticmethod
    def _check_for_hop(gm: torch.fx.GraphModule) -> None:
        CacheabilityValidator(gm, require_shape_env=False).validate_graph(
            include_constants=False
        )

    @staticmethod
    def _check_can_cache(
        gm: torch.fx.GraphModule,
        example_inputs: Sequence[InputType] = (),
        fx_kwargs: _CompileFxKwargs | None = None,
        require_shape_env: bool = True,
    ) -> None:
        """
        Check some conditions that would preclude caching and raise BypassFxGraphCache
        to bypass in case caching is not possible.
        """
        shape_env = FxGraphCache._get_shape_env() if require_shape_env else None
        CacheabilityValidator(
            gm,
            example_inputs=example_inputs,
            fx_kwargs=fx_kwargs,
            require_shape_env=require_shape_env,
            shape_env=shape_env,
        ).validate()

    @staticmethod
    def prepare_key(
        gm: torch.fx.GraphModule,
        example_inputs: Sequence[InputType],
        fx_kwargs: _CompileFxKwargs,
        inputs_to_check: Sequence[int],
        remote: bool,
    ) -> tuple[tuple[str, list[str]] | None, CacheInfo]:
        """
        Checks that the inductor input is cacheable, then computes
        and returns the cache key for the input.
        Returns (key_info, cache_info) where:
        - key_info is (hash_key, debug_lines), and
        - cache_info will contain debug info in the event of BypassFxGraphCache.

        NB: It is possible to have this function return a union instead. But
        I personally believe it is more annoying/difficult to read in that format.
        """
        try:
            FxGraphCache._check_can_cache(gm, example_inputs, fx_kwargs)
            key, debug_lines = compiled_fx_graph_hash(
                gm, example_inputs, fx_kwargs, inputs_to_check
            )
        except BypassFxGraphCache as e:
            counters["inductor"]["fxgraph_cache_bypass"] += 1
            log.info("Bypassing FX Graph Cache because '%s'", e)
            if remote:
                log_cache_bypass("bypass_fx_graph", str(e))
            cache_info: CacheInfo = {
                "cache_state": "bypass",
                "cache_bypass_reason": str(e),
                "cache_event_time": time_ns(),
            }
            return None, cache_info
        # If key exists, then cache_info will come from load_with_key
        return (key, debug_lines), {}

    @staticmethod
    def get_remote_cache() -> RemoteCache[JsonDataTy] | None:
        """
        Attempts to load the remote cache, returns None on error.
        """
        cache_id = "fx-graph-v1"
        return create_cache(
            cache_id,
            config.is_fbcode(),
            "FbRemoteFxGraphCache",
            "RemoteFxGraphCache",
        )

    @staticmethod
    def load_with_key(
        key: str,
        debug_lines: list[str],
        example_inputs: Sequence[InputType],
        local: bool,
        remote_cache: RemoteCache[JsonDataTy] | None,
        is_backward: bool,
        constants: CompiledFxGraphConstants,
        evaluate_guards: Callable[[str, list[int] | list[torch.SymInt]], bool]
        | None = None,
        fx_kwargs: Mapping[str, Any] | None = None,
    ) -> tuple[CompiledFxGraph | None, CacheInfo]:
        """
        Lookup the graph with the given key, and return results and metadata.
        Doesn't do any logging on its own, because AOTAutograd handles a cache miss
        differently from FXGraphCache.
        """
        compiled_graph, cache_info = FxGraphCache._lookup_graph(
            key=key,
            example_inputs=example_inputs,
            local=local,
            remote_cache=remote_cache,
            constants=constants,
            evaluate_guards=evaluate_guards,
            fx_kwargs=fx_kwargs,
        )
        cache_info: CacheInfo = {
            **cache_info,
            "key": key,
            "components": debug_lines,
            "cache_event_time": time_ns(),
        }
        if compiled_graph is not None:
            log.info("fx graph cache hit for key %s", key)
            counters["inductor"]["fxgraph_cache_hit"] += 1
            cache_info["cache_state"] = "hit"

            if (time_saved_ns := compiled_graph._time_taken_ns) is not None:
                cache_info["time_saved_ns"] = time_saved_ns
                CompileEventLogger.try_(
                    CompileEventLogger.increment_toplevel,
                    "distributed_ephemeral_timeout_us",
                    time_saved_ns // 1000,
                )
                if (
                    ephemeral_increase
                    := add_ephemeral_timeout_increase_for_distributed(time_saved_ns)
                ) != 0:
                    cache_info["ephemeral_timeout_increase"] = ephemeral_increase
        else:
            log.info("fx graph cache miss for key %s", key)
            counters["inductor"]["fxgraph_cache_miss"] += 1
            cache_info["cache_state"] = "miss"

        return compiled_graph, cache_info

    @staticmethod
    def clear() -> None:
        """
        Clear out the on-disk cache.
        """
        try:
            shutil.rmtree(FxGraphCache._get_tmp_dir())
        except FileNotFoundError:
            pass


@functools.cache
def split_aot_inductor_output_path(path: str) -> tuple[str, str]:
    def get_module_ext_type() -> str:
        if _IS_WINDOWS:
            return ".pyd"
        else:
            return ".so"

    """Returns the path where the AOT Inductor compiled kernels are stored."""
    if path.endswith(get_module_ext_type()):
        return os.path.split(path)
    elif path.endswith(".pt2"):
        return os.path.split(path)
    else:
        return path, ""


@clear_on_fresh_cache
class CudaKernelParamCache:
    cache: dict[str, dict[str, Any]] = {}
    cache_clear = staticmethod(cache.clear)

    @classmethod
    def set(
        cls,
        key: str,
        params: dict[str, str | None],
        cubin: str,
        bin_type: str,
        asm: str | None = None,
        asm_type: str | None = None,
    ) -> None:
        basename = None
        if config.aot_inductor.package_cpp_only:
            if not config.triton.unique_kernel_names:
                raise AssertionError(
                    "package_cpp_only requires triton kernel names to be unique"
                )
            if not params["mangled_name"]:
                raise AssertionError("Missing kernel name")
            basename = params["mangled_name"]

        _, bin_path = write(
            cubin,
            bin_type,
            hash_type=bin_type,
            specified_dir=split_aot_inductor_output_path(
                config.aot_inductor.output_path
            )[0],
            key=basename,
        )
        # Multi-arch mode rewrites cubin_path to an artifact built later.
        runtime_bin_path = bin_path
        # Retrieve the basename again in case it is a generated hashcode
        basename, _ = get_name_and_dir_from_output_file_path(bin_path)

        if config.aot_inductor.emit_multi_arch_kernel:
            # Distinct from the single-arch .hsaco the JIT pass reloads, so
            # the multi-arch bundle doesn't clobber it.
            bin_type_to_ext = {
                "cubin": ".fatbin",
                XPU_KERNEL_FORMAT: ".spv",
                "hsaco": "_multiarch.hsaco",
            }
            if bin_type not in bin_type_to_ext:
                raise AssertionError(
                    "multi_arch_kernel_binary only supported in CUDA/XPU/ROCm"
                )
            base_path, _ = os.path.splitext(bin_path)
            bin_path = base_path + bin_type_to_ext[bin_type]

        asm_path: str = ""

        # Kernel assembly/IR requirements for AOT Inductor:
        # - CUDA/XPU: Always require PTX/SPV
        # - ROCm multi-arch: Require LLVM IR (.ll) for bundle compilation
        if (
            config.aot_inductor.emit_multi_arch_kernel
            or config.aot_inductor.package_cpp_only
        ):
            # Allow ROCm single-arch to skip (asm=None OK), require for everything else
            if torch.version.hip is None or (asm and asm_type):
                if not asm:
                    raise AssertionError("Missing kernel assembly code")
                if not asm_type:
                    raise AssertionError("Missing kernel assembly type")

                # Cache directory mapping: asm_type → hash_type
                # Problem: LLVM IR extension ".ll" isn't a recognized cache category
                # Solution: Map to "code" (generic category for non-standard formats)
                # Recognized categories: "ptx", "amdgcn", "spv", "code"
                hash_kind = asm_type if asm_type in {"amdgcn", "ptx", "spv"} else "code"

                _, asm_path = write(
                    asm,
                    asm_type,
                    hash_type=hash_kind,
                    specified_dir=split_aot_inductor_output_path(
                        config.aot_inductor.output_path
                    )[0],
                    key=basename,
                )

        params[get_cpp_wrapper_cubin_path_name()] = bin_path
        params["runtime_bin_path"] = runtime_bin_path
        params["asm"] = asm_path
        cls.cache[key] = params

    @classmethod
    def get(cls, key: str) -> dict[str, Any] | None:
        return cls.cache.get(key, None)

    @classmethod
    def get_keys(cls) -> KeysView[str]:
        return cls.cache.keys()


@clear_on_fresh_cache
class CpuTritonKernelCache:
    """AOTI counterpart of CudaKernelParamCache for CPU Triton kernels."""

    cache: dict[str, dict[str, Any]] = {}
    cache_clear = staticmethod(cache.clear)

    @classmethod
    def set(
        cls,
        key: str,
        kernel_bytes: bytes,
        launcher_bytes: bytes,
        kernel_symbol: str,
        signature: dict[str, Any],
        def_args: list[str],
        kernel_config: dict[str, Any],
        inductor_meta: dict[str, Any],
        num_cpu_threads: int = 1,
    ) -> None:
        out_dir = split_aot_inductor_output_path(config.aot_inductor.output_path)[0]
        _, kernel_so_path = write(
            kernel_bytes, "so", hash_type="code", specified_dir=out_dir
        )
        _, launcher_so_path = write(
            launcher_bytes, "so", hash_type="code", specified_dir=out_dir
        )
        cls.cache[key] = {
            "kernel_so_path": kernel_so_path,
            "launcher_so_path": launcher_so_path,
            "kernel_symbol": kernel_symbol,
            "signature": signature,
            "num_cpu_threads": num_cpu_threads,
            "def_args": def_args,
            "config": kernel_config,
            "inductor_meta": inductor_meta,
        }

    @classmethod
    def get(cls, key: str) -> dict[str, Any] | None:
        return cls.cache.get(key, None)

    @classmethod
    def get_keys(cls) -> KeysView[str]:
        return cls.cache.keys()


class AotCodeCompiler:
    """
    Compile AOT Inductor generated code.
    """

    @classmethod
    def compile(
        cls,
        graph: GraphLowering,
        wrapper_code: str,
        kernel_code: str,
        serialized_extern_kernel_nodes: str | None,
        *,
        device_type: str,
        additional_files: list[str],
    ) -> list[str | Weights] | str:
        """
        Returns the .so path, or returns a list of files that were generated if
        config.aot_inductor.package=True.
        """
        generated_files: list[str | Weights] = additional_files  # type: ignore[assignment]

        _set_gpu_runtime_env()  # cpp_extension consults the env

        picked_vec_isa = pick_vec_isa()
        vec_isa_cmd_gen = CppBuilder(
            name="o",
            sources="i",
            BuildOption=CppTorchDeviceOptions(
                vec_isa=picked_vec_isa,
                device_type=device_type,
                aot_mode=graph.aot_mode,
            ),
        )
        # write function will calc source_code hash, the same source code with different
        # ISA level should be generate different hash.
        # So we need get a command_line which contains isa related parameter as a part of hash key.
        # And then pass the command_line to below write function as extra parameter to
        # guarantee the source code hash contains ISA difference.
        cpp_command = repr(vec_isa_cmd_gen.get_command_line())

        # Meta internal AOTInductor CPU
        use_relative_path = (
            config.is_fbcode() and device_type == "cpu" and graph.aot_mode
        )

        (
            specified_output_path,
            specified_artifact_name,
        ) = split_aot_inductor_output_path(config.aot_inductor.output_path)

        # TODO (benjaminglass1): the CMake packaging path doesn't support linking files
        # built with different flags.  Until that's implemented, append the kernel code
        # to the wrapper and build everything at max optimization.
        if config.aot_inductor.package_cpp_only:
            wrapper_code = "\n".join((wrapper_code, kernel_code))
            kernel_code = ""

        wrapper_key, wrapper_path = write(
            wrapper_code,
            "wrapper.cpp",
            extra=cpp_command,
            specified_dir=specified_output_path,
            key=config.aot_inductor.model_name_for_generated_files,
        )
        kernel_code = (
            f"// Triton kernels are embedded as comments in {wrapper_path}\n"
            + kernel_code
        )
        _, kernel_path = write(
            kernel_code,
            "kernel.cpp",
            extra=cpp_command,
            specified_dir=specified_output_path,
            key=config.aot_inductor.model_name_for_generated_files,
        )

        header_code = ""
        header_path = ""
        if not config.aot_inductor.dynamic_linkage:
            # to link statically, we also need a header file
            with open(
                os.path.join(
                    os.path.dirname(os.path.dirname(__file__)),
                    "csrc",
                    "inductor",
                    "aoti_runtime",
                    "model.h",
                )
            ) as f:
                # model_name_for_generated_files is guaranteed to be non-empty when compile_standalone
                model_class_name = config.aot_inductor.model_name_for_generated_files
                class_name = f"AOTInductorModel{model_class_name}"
                header_code = f.read()

                # we replace like this to avoid replacing
                # AOTInductorModelBase and AOTInductorModelKernelsBase
                header_code = (
                    header_code.replace("<AOTInductorModel>", f"<{class_name}>")
                    .replace("AOTInductorModel(", f"{class_name}(")
                    .replace("AOTInductorModel :", f"{class_name} :")
                )
                _, header_path = write(
                    header_code,
                    "h",
                    specified_dir=specified_output_path,
                    key=model_class_name,
                )

        # Log the AOTInductor wrapper and kernel code, if needed.
        with WritableTempFile("w+") as t:
            """
            Avoid "Permission denied error" on Windows:
            with tempfile.NamedTemporaryFile("w", suffix=".gv") as temp_file:
                # Not writable on Windows:
                # https://docs.python.org/3/library/tempfile.html#tempfile.NamedTemporaryFile

            Example:
                with WritableTempFile("w", suffix=".gv") as temp_file:
                    tree.to_dotfile(temp_file.name)
            """
            t.writelines((wrapper_code, "\n", kernel_code, "\n"))
            t.flush()
            V.debug.output_code(t.name, extension="cpp")

        if config.aot_inductor.package:
            generated_files.append(wrapper_path)
            if not config.aot_inductor.package_cpp_only:
                generated_files.append(kernel_path)
            if not config.aot_inductor.dynamic_linkage:
                generated_files.append(header_path)

        output_code_log.info("AOT wrapper code written to: %s", wrapper_path)
        output_code_log.info("AOT kernel code written to: %s", kernel_path)
        trace_structured(
            "graph_dump",
            lambda: {
                "name": "inductor_aot_wrapper_code",
                "type": "cpp",
                "filename": wrapper_path,
            },
            payload_fn=lambda: wrapper_code,
        )
        trace_structured(
            "graph_dump",
            lambda: {
                "name": "inductor_aot_kernel_code",
                "type": "cpp",
                "filename": kernel_path,
            },
            payload_fn=lambda: kernel_code,
        )
        if not config.aot_inductor.dynamic_linkage:
            output_code_log.info("Header code written to: %s", header_path)
            trace_structured(
                "graph_dump",
                lambda: {
                    "name": "inductor_aot_header_code",
                    "type": "cpp",
                    "filename": header_path,
                },
                payload_fn=lambda: header_code,
            )

        # We use a file lock below to protect FS operations. The lock file
        # is scoped to the 'key', so make sure the consts_s is protected
        # by the same lock:
        wrapper_path_operator = Path(wrapper_path)
        kernel_path_operator = Path(kernel_path)
        specified_sub_dir = wrapper_path_operator.parent / wrapper_key
        if not specified_sub_dir.exists():
            specified_sub_dir.mkdir(exist_ok=True)
        cmake_path = str(Path(specified_sub_dir) / "CMakeLists.txt")

        def _compile_consts(consts: bytes | bytearray, platform: str) -> str:
            # Load from aot_inductor, and update the value on demand.
            use_asm_build: bool = config.aot_inductor.use_consts_asm_build

            if platform == "linux":
                if graph.mutated_buffers & OrderedSet(graph.constants.keys()):
                    # .data section is between .text and .bss. When the size of .data is large,
                    # during the linking, the relocation of .text against .bss may overflow.
                    # Rename it to .ldata so that it won't be in between the .text and .bss section
                    if len(consts) > 2_000_000_000:
                        raise ValueError(
                            "Models with buffer mutation included doesn't support constants greater than 2GB!"
                        )
                    section_attr = '.ldata, "aw"'
                else:
                    section_attr = '.lrodata, "a"'
                symbol_prefix = ""
            elif platform == "darwin":
                section_attr = "__DATA,__data"
                symbol_prefix = "_"
            elif platform == "win32":
                symbol_prefix = ""
                if torch.version.hip is None:
                    # ASM build is not supported on Windows, force use CPP build.
                    use_asm_build = False
                elif graph.mutated_buffers & OrderedSet(graph.constants.keys()):
                    section_attr = '.data, "dw"'
                else:
                    section_attr = '.rdata, "dr"'
            else:
                raise RuntimeError(f"Unsupported platform: {platform}")

            # Intel compiler failed to compile this manually constructed assembly file.
            # Switch XPU to use consts cpp build.
            if device_type == "xpu":
                use_asm_build = False

            is_large_consts = len(consts) > 1024
            is_zero_size_consts = len(consts) == 0

            def format_consts_to_gnu_asm(
                consts: bytes | bytearray,
                align_bytes: int,
                symbol_prefix: str,
                is_large_consts: bool,
            ) -> tuple[str, str]:
                start = f"{symbol_prefix}_binary_constants_bin_start"
                end = f"{symbol_prefix}_binary_constants_bin_end"
                if platform == "win32":
                    # MSVC-mangled names of the uint8_t[] arrays in model_base.h.
                    start, end = f'"?{start}@@3PAEA"', f'"?{end}@@3PAEA"'
                consts_asm = f"\t.section\t{section_attr}\n"
                consts_asm += f"\t.balign {align_bytes}\n"
                consts_asm += f"\t.globl\t{start}\n"
                consts_asm += f"{start}:\n"
                if not is_large_consts:
                    for c in consts:
                        consts_asm += f"\t.byte {c}\n"
                    # Add one element even if constants are empty
                    # Otherwise assembler will not put them in data section
                    if not consts:
                        consts_asm += "\t.space 1\n"
                else:
                    consts_asm += f"\t.quad {_CONSTS_MAGIC_NUMBER:#x}\n"
                    consts_asm += f"\t.space {len(consts) - 8}\n"
                consts_asm += f".globl\t{end}\n"
                consts_asm += f"{end}:\n"
                return consts_asm, "weights.S"

            # Use c++ to convert consts to object file can support more compilers, such as msvc and icx.
            def format_consts_to_cpp(
                consts: bytes | bytearray, align_bytes: int
            ) -> tuple[str, str]:
                consts_size = len(consts)
                asan_attr = """#if defined(__clang__) || defined (__GNUC__)\t\n\
#define ATTRIBUTE_NO_SANITIZE_ADDRESS __attribute__((no_sanitize("address")))\t\n\
#else\t\n\
#define ATTRIBUTE_NO_SANITIZE_ADDRESS\t\n\
#endif\t\n\
\t\n\
ATTRIBUTE_NO_SANITIZE_ADDRESS\t\n"""
                const_cpp = asan_attr
                const_cpp += f"alignas({align_bytes}) extern "
                const_cpp += (
                    f"unsigned char _binary_constants_bin_start[{consts_size}] = {{\t\n"
                )
                const_cpp += "\t\n".join(
                    ", ".join(map(str, consts[start : start + 16])) + ", "
                    for start in range(0, consts_size, 16)
                )
                if consts_size and consts_size % 16 == 0:
                    const_cpp += "\t\n"
                const_cpp += "};\t\n"
                const_cpp += f"alignas({align_bytes}) extern unsigned char * _binary_constants_bin_end;\t\n"
                return const_cpp, "weights.cpp"

            def get_zero_consts_asm_code(
                align_bytes: int,
                symbol_prefix: str,
            ) -> tuple[str, str]:
                """
                This function handles zero-sized constants because the C++ standard prohibits zero-length arrays:
                https://stackoverflow.com/questions/9722632/what-happens-if-i-define-a-0-size-array-in-c-c

                On Windows (MSVC):
                    The compiler reports error C2466 for zero-sized arrays:
                    https://learn.microsoft.com/en-us/cpp/error-messages/compiler-errors-1/compiler-error-c2466
                    Solution: Use assembly compilation to handle this case.

                Why not use Win32 assembly for all paths?
                    ml64 only supports alignment up to 16 bytes, which isn't optimal for performance.

                Cross-platform implementation:
                    Linux: Added '-pedantic' to disable zero-sized arrays in C++ compiler
                    Windows: MSVC naturally rejects zero-sized arrays by default
                """
                if _IS_WINDOWS:
                    if _is_windows_arm64():
                        asm_code = f"""
    AREA |.data|, DATA, READWRITE, ALIGN={align_bytes.bit_length() - 1}
    EXPORT |?_binary_constants_bin_start@@3PAEA|
    EXPORT |?_binary_constants_bin_end@@3PAEA|
|?_binary_constants_bin_start@@3PAEA|
|?_binary_constants_bin_end@@3PAEA|
    END
"""
                    else:
                        # Windows ml64 is max support align to 16, but it is no effect to zero size data.
                        asm_code = """
option casemap:none
.data
?_binary_constants_bin_start@@3PAEA:
align 16
?_binary_constants_bin_end@@3PAEA:
align 16
public ?_binary_constants_bin_start@@3PAEA
public ?_binary_constants_bin_end@@3PAEA
end
"""
                    asm_ext = "asm"
                else:
                    asm_code = f"\t.section\t{section_attr}\n"
                    asm_code += f"\t.balign {align_bytes}\n"
                    asm_code += (
                        f"\t.globl\t{symbol_prefix}_binary_constants_bin_start\n"
                    )
                    asm_code += f"{symbol_prefix}_binary_constants_bin_start:\n"
                    asm_code += f".globl\t{symbol_prefix}_binary_constants_bin_end\n"
                    asm_code += f"{symbol_prefix}_binary_constants_bin_end:\n"
                    asm_ext = "S"
                return asm_code, asm_ext

            if use_asm_build:
                consts_code, code_ext = format_consts_to_gnu_asm(
                    consts, ALIGN_BYTES, symbol_prefix, is_large_consts
                )
            else:
                if is_zero_size_consts:
                    consts_code, code_ext = get_zero_consts_asm_code(
                        ALIGN_BYTES, symbol_prefix
                    )
                else:
                    consts_code, code_ext = format_consts_to_cpp(consts, ALIGN_BYTES)

            _, consts_s = write(
                consts_code,
                code_ext,
                specified_dir=str(specified_sub_dir),
                key=config.aot_inductor.model_name_for_generated_files,
            )
            consts_s = Path(consts_s)
            object_build_options = CppTorchDeviceOptions(
                device_type=device_type,
                aot_mode=graph.aot_mode,
                compile_only=True,
                use_relative_path=use_relative_path,
            )
            object_builder = CppBuilder(
                name=str(consts_s.stem),
                sources=str(consts_s),
                output_dir=str(consts_s.parent),
                BuildOption=object_build_options,
            )
            consts_o = object_builder.get_target_file_path()
            if (use_asm_build is False and is_zero_size_consts) or (
                use_asm_build and platform == "win32"
            ):
                run_asm_build_object(str(consts_s), consts_o, str(consts_s.parent))
            else:
                object_builder.build()

            if is_large_consts and use_asm_build:
                magic = _CONSTS_MAGIC_NUMBER.to_bytes(8, sys.byteorder)
                with open(consts_o, "r+b") as f:
                    if platform == "win32":
                        # COFF section data may start past the first 1024 bytes.
                        import mmap

                        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                            start_idx = mm.find(magic)
                    else:
                        f.seek(0)
                        hdr = f.read(1024)
                        # Search for magic number and write the actual data over it
                        start_idx = hdr.find(magic)
                    if start_idx == -1:
                        raise AssertionError(
                            "Magic number not found in constants header"
                        )
                    f.seek(start_idx)
                    pos = 0
                    while pos < len(consts):
                        rc = f.write(consts[pos:])
                        pos += rc

            # Remove the .S file to save space
            os.remove(consts_s)

            return consts_o

        from torch.utils._filelock import FileLock

        lock_dir = get_lock_dir()
        lock = FileLock(
            os.path.join(lock_dir, wrapper_key + ".lock"), timeout=LOCK_TIMEOUT
        )
        with lock:
            if serialized_extern_kernel_nodes:
                extern_kernel_nodes_json = str(
                    wrapper_path_operator.with_suffix(".json")
                )
                with open(extern_kernel_nodes_json, "w") as f:
                    f.write(serialized_extern_kernel_nodes)

                if config.aot_inductor.package:
                    generated_files.append(extern_kernel_nodes_json)

            metadata = config.aot_inductor.metadata
            metadata["AOTI_DEVICE_KEY"] = device_type

            # Add environment information to ensure .so compatibility
            metadata.update(get_device_information(device_type))

            # Save user provided metadata
            meta_json = str(
                wrapper_path_operator.with_name(
                    f"{wrapper_path_operator.stem}_metadata.json"
                )
            )
            for k, v in config.aot_inductor.metadata.items():
                if not isinstance(k, str) or not isinstance(v, str):
                    raise AssertionError("Metadata must only contain strings")

            with open(meta_json, "w") as f:
                f.write(json.dumps(config.aot_inductor.metadata))

            kernel_meta_json = str(
                kernel_path_operator.with_name(
                    f"{kernel_path_operator.stem}_metadata.json"
                )
            )
            shutil.copy(meta_json, kernel_meta_json)

            if config.aot_inductor.package:
                generated_files.append(meta_json)
                if not config.aot_inductor.package_cpp_only:
                    generated_files.append(kernel_meta_json)

            output_so = (
                config.aot_inductor.output_path
                if specified_artifact_name
                else str(wrapper_path_operator.with_suffix(".so"))
            )
            all_cuda = all(
                graph.get_original_value_of_constant(name).is_cuda
                for name in graph.constants
                if name not in graph.folded_constants
            )

            import ctypes

            def _constant_nbytes(t: torch.Tensor) -> int:
                if t.numel() == 0:
                    return 0
                if t.is_mkldnn:
                    return torch.ops.mkldnn._nbytes(t)
                return t.untyped_storage().nbytes()

            if (
                config.aot_inductor.package_constants_in_so
                or config.aot_inductor.package_constants_on_disk_format == "binary_blob"
            ):
                with dynamo_timed(
                    "aoti_serialize_constants", log_pt2_compile_event=True
                ):
                    constant_names = [
                        name
                        for name in graph.constants
                        if name not in graph.folded_constants
                    ]
                    if constant_names:
                        from concurrent.futures import ThreadPoolExecutor

                        # Compute offsets up front so each worker can write into a
                        # disjoint slice of a single pre-allocated buffer independently
                        offsets: list[int] = []
                        sizes: list[int] = []
                        total_size = 0
                        for name in constant_names:
                            t = graph.get_original_value_of_constant(name)
                            n = _constant_nbytes(t)
                            offsets.append(total_size)
                            sizes.append(n)
                            total_size += (
                                n
                                if all_cuda
                                else (n + ALIGN_BYTES - 1) // ALIGN_BYTES * ALIGN_BYTES
                            )

                        serialized_weights = bytearray(total_size)
                        # Hold one persistent view so the bytearray can't be resized,
                        # and cache the base address for pointer arithmetic.
                        buf_view = (ctypes.c_ubyte * total_size).from_buffer(
                            serialized_weights
                        )
                        base_addr = ctypes.addressof(buf_view)

                        def _worker(i: int) -> None:
                            n = sizes[i]
                            if n == 0:
                                return
                            t = graph.get_original_value_of_constant(constant_names[i])
                            if t.is_mkldnn:
                                data_ptr = torch.ops.mkldnn.data_ptr(t)
                                ctypes.memmove(base_addr + offsets[i], data_ptr, n)
                            else:
                                # Hold the CPU storage until memmove finishes —
                                # otherwise it may be freed and data_ptr dangles.
                                t_cpu = t.untyped_storage().cpu()
                                ctypes.memmove(
                                    base_addr + offsets[i], t_cpu.data_ptr(), n
                                )

                        with ThreadPoolExecutor() as pool:
                            # Consume iterator to surface any worker exceptions.
                            for _ in pool.map(_worker, range(len(constant_names))):
                                pass

                        del buf_view

                        if torch.accelerator.is_available():
                            # Constants have just been copied to host, so most of
                            # the caching allocator's pool is now free-but-reserved
                            # slack. Hand it back before packaging, which otherwise
                            # reserves its own allocation on top and sets a new
                            # high-water mark.
                            torch.accelerator.empty_cache()
                    else:
                        serialized_weights = b""
            else:
                serialized_weights = b""

            if config.aot_inductor.package_constants_on_disk_format == "pickle_weights":
                # We need to return a storage key here because the original value tensor might be a clone
                weights_dict = Weights(
                    {
                        graph.allocated_constant_name[name]: (
                            graph.get_original_value_of_constant(name),
                            TensorProperties(graph.constants[name]),
                        )
                        for name in graph.constants
                        if name not in graph.folded_constants
                    }
                )
                generated_files.append(weights_dict)

            consts_size = len(serialized_weights)

            use_external_weights, use_mmap_weights = determine_aoti_mmap_flags(
                consts_size
            )
            if use_external_weights and use_mmap_weights:
                # Should never reach here, just a check for sanity
                raise RuntimeError(
                    "use_external_weights and  use_mmap_weights cannot both be True."
                )

            external_weights_path = None
            if use_external_weights:
                external_weights_filename = f"{wrapper_path_operator.stem}_weights.blob"
                external_weights_path = str(
                    wrapper_path_operator.with_name(external_weights_filename)
                )

            compile_command: dict[str, Any] = {
                "aot_mode": graph.aot_mode,
                "device_type": device_type,
                "use_mmap_weights": use_mmap_weights,
                "use_mmap_weights_external": use_external_weights,
                "use_relative_path": use_relative_path,
                "vec_isa": picked_vec_isa,
            }
            build_abicompat = (
                config.is_fbcode()
                and device_type == "cpu"
                and graph.aot_mode
                and not config.aot_inductor.package_cpp_only
            )
            # If we're packaging via CMake, we build the whole code at max optimization.
            wrapper_build_options = CppTorchDeviceOptions(
                compile_only=True,
                min_optimize=not config.aot_inductor.package_cpp_only,
                **compile_command,
            )
            kernel_build_options = CppTorchDeviceOptions(
                compile_only=True,
                **compile_command,
            )

            # potentially, precompile the AOT header for this device
            if config.aot_inductor.precompile_headers and not _IS_WINDOWS:
                with dynamo_timed("aoti_precompile_header", log_pt2_compile_event=True):
                    header_file = _get_cpp_wrapper_header(
                        device_type, aot_mode=graph.aot_mode
                    )
                    wrapper_build_options.precompiled_header = _precompile_header(
                        header_file,
                        cpp_command,
                        min_optimize=not config.aot_inductor.package_cpp_only,
                        **compile_command,
                    )
                    if cpp_prefix := _get_cpp_prefix_header(device_type):
                        kernel_build_options.precompiled_header = _precompile_header(
                            cpp_prefix,
                            cpp_command,
                            **compile_command,
                        )

            wrapper_builder = CppBuilder(
                name=str(wrapper_path_operator.stem),
                sources=wrapper_path,
                output_dir=str(wrapper_path_operator.parent),
                BuildOption=wrapper_build_options,
            )
            wrapper_compile_cmd = wrapper_builder.get_command_line()
            wrapper_o = wrapper_builder.get_target_file_path()

            kernel_builder = CppBuilder(
                name=str(kernel_path_operator.stem),
                sources=kernel_path,
                output_dir=str(wrapper_path_operator.parent),
                BuildOption=kernel_build_options,
            )
            kernel_compile_cmd = kernel_builder.get_command_line()
            kernel_o = kernel_builder.get_target_file_path()

            abicompat_wrapper_builder = None
            abicompat_kernel_builder = None
            abicompat_wrapper_compile_cmd = ""
            abicompat_kernel_compile_cmd = ""
            abicompat_wrapper_o = ""
            abicompat_kernel_o = ""
            if build_abicompat:
                abicompat_wrapper_build_options = CppTorchDeviceOptions(
                    compile_only=True,
                    min_optimize=not config.aot_inductor.package_cpp_only,
                    cpp_stdlib="libc++",
                    **compile_command,
                )
                abicompat_kernel_build_options = CppTorchDeviceOptions(
                    compile_only=True,
                    cpp_stdlib="libc++",
                    **compile_command,
                )
                abicompat_wrapper_builder = CppBuilder(
                    name=f"{wrapper_path_operator.stem}_abicompat",
                    sources=wrapper_path,
                    output_dir=str(wrapper_path_operator.parent),
                    BuildOption=abicompat_wrapper_build_options,
                )
                abicompat_wrapper_compile_cmd = (
                    abicompat_wrapper_builder.get_command_line()
                )
                abicompat_wrapper_o = abicompat_wrapper_builder.get_target_file_path()
                abicompat_kernel_builder = CppBuilder(
                    name=f"{kernel_path_operator.stem}_abicompat",
                    sources=kernel_path,
                    output_dir=str(wrapper_path_operator.parent),
                    BuildOption=abicompat_kernel_build_options,
                )
                abicompat_kernel_compile_cmd = (
                    abicompat_kernel_builder.get_command_line()
                )
                abicompat_kernel_o = abicompat_kernel_builder.get_target_file_path()

            log.debug("aot wrapper compilation command: %s", wrapper_compile_cmd)
            log.debug("aot kernel compilation command: %s", kernel_compile_cmd)
            if config.aot_inductor.package_cpp_only:
                # Not doing the actual compilation here
                compile_flags = str(
                    wrapper_path_operator.with_name(
                        f"{wrapper_path_operator.stem}_compile_flags.json"
                    )
                )
                wrapper_build_options.save_flags_to_json(compile_flags)
                generated_files.append(compile_flags)
                wrapper_builder.save_compile_cmd_to_cmake(cmake_path, device_type)
                wrapper_builder.save_src_to_cmake(cmake_path, wrapper_path)
                generated_files.append(cmake_path)
            else:
                try:
                    wrapper_builder.build()
                except (exc.CppCompileError, SkipFrame) as e:
                    if " is too big to optimize" in str(e):
                        raise RuntimeError(
                            "Please use torch._inductor.config.aot_inductor.compile_wrapper_opt_level = 'O0' flag."
                        ) from e
                    raise e
                kernel_builder.build()
                if abicompat_wrapper_builder is not None:
                    abicompat_wrapper_builder.build()
                if abicompat_kernel_builder is not None:
                    abicompat_kernel_builder.build()

            if not use_mmap_weights:
                aot_constants = serialized_weights
                magic_number = 0
                if use_external_weights:
                    aot_constants = struct.pack("q", consts_size)
                    if external_weights_path is None:
                        raise AssertionError(
                            "external_weights_path must be set when use_external_weights is True"
                        )
                    # For external weights, write weights to separate file and embed minimal placeholder
                    with open(external_weights_path, "wb") as f_weights:
                        f_weights.write(serialized_weights)
                    generated_files.append(external_weights_path)
            else:
                # we'll append weights binary to the end of .so file and mmap it when loading
                magic_number = cast(
                    int, torch.randint(0, torch.iinfo(torch.int64).max, (1,)).item()
                )
                aot_constants = struct.pack("qq", consts_size + 8, magic_number)

            consts_o = _compile_consts(aot_constants, sys.platform)
            custom_obj_idx = 0
            # Note that custom_objs_config.json file is different from the model_constants_config.json file produced
            # in package_sigmoid(). The keys in custom_objs_config.json directly correspond to the arg name in extern
            # nodes json. The key in model_constants_config.json produced by package_sigmoid is the attribute name in the
            # user model code.

            qual_name_to_id = {}  # Map from constant name to its name in constants folder
            for custom_obj_idx, (name, constant) in enumerate(
                graph.torchbind_constants.items()
            ):
                if isinstance(
                    constant, torch._library.fake_class_registry.FakeScriptObject
                ):
                    constant = constant.real_obj
                if not isinstance(constant, torch._C.ScriptObject):
                    raise AssertionError(f"Expected ScriptObject, got {type(constant)}")
                custom_obj_name = f"{CUSTOM_OBJ_FILENAME_PREFIX}{custom_obj_idx}"

                log.debug("saving script object %s as %s", name, custom_obj_name)

                qual_name_to_id[name] = custom_obj_name
                custom_obj_bytes = torch._C._pickle_save(constant)
                custom_obj_path = os.path.join(
                    wrapper_path_operator.parent, custom_obj_name
                )

                write_atomic(custom_obj_path, custom_obj_bytes, True)
                generated_files.append(custom_obj_path)

            if qual_name_to_id:
                constants_config_json = os.path.join(
                    wrapper_path_operator.parent, "custom_objs_config.json"
                )
                with open(constants_config_json, "w") as f:
                    f.write(json.dumps(qual_name_to_id))
                generated_files.append(constants_config_json)

            cache_cls = {
                "rocm": ROCmCodeCache,
                "cuda": CUDACodeCache,
                "xpu": XPUCodeCache,
            }.get("rocm" if torch.version.hip else device_type, CUDACodeCache)

            gpu_codecache = cache_cls()
            gpu_kernels_o = gpu_codecache.aot_kernels_o.copy()
            # clear the list of aot kernels after each linking
            gpu_codecache.aot_kernels_o.clear()

            if gpu_kernels_o:
                if config.aot_inductor.emit_multi_arch_kernel:
                    raise AssertionError(
                        "TODO: add emit_multi_arch_kernel support for cutlass kernels"
                    )

            cubins_o = []
            asm_files = []
            fatbin_cmds: list[tuple[str, str, str | None, str | None]] = []
            if _IS_WINDOWS and torch.version.hip is None:
                if device_type == "cuda":
                    kernels = getattr(V.graph.wrapper_code, "_kernel_name_to_body", {})
                    if config.aot_inductor.embed_kernel_binary:
                        cubins_to_embed = [
                            (value[get_cpp_wrapper_cubin_path_name()], kernel_name)
                            for kernel_name, value in CudaKernelParamCache.cache.items()
                            if kernel_name in kernels
                        ]
                        if cubins_to_embed:
                            if config.aot_inductor.emit_multi_arch_kernel:
                                raise NotImplementedError(
                                    "Embedded multi-architecture CUDA kernels are not supported on Windows. "
                                    "Set aot_inductor.emit_multi_arch_kernel=False for single-architecture embedding."
                                )
                            cubins_o.append(
                                batch_convert_cubins_to_obj(
                                    cubins_to_embed,
                                    str(specified_sub_dir),
                                    cpp_compiler=get_cpp_compiler(),
                                )
                            )
                    elif config.aot_inductor.emit_multi_arch_kernel:
                        for kernel_name, value in CudaKernelParamCache.cache.items():
                            if kernel_name not in kernels:
                                continue
                            if asm_file := value["asm"]:
                                asm_files.append(asm_file)
                            fatbin_cmds.append(
                                (
                                    asm_file,
                                    value[get_cpp_wrapper_cubin_path_name()],
                                    value.get("runtime_bin_path"),
                                    value.get("cuda_arch"),
                                )
                            )
                        if fatbin_cmds:
                            from concurrent.futures import ThreadPoolExecutor

                            nvcc = cuda_compile_utils._cuda_compiler()
                            fatbinary = _cuda_fatbinary(nvcc)

                            def _compile_win_fatbin(
                                asm_cubin_and_raw: tuple[
                                    str, str, str | None, str | None
                                ],
                            ) -> None:
                                asm_f, cubin_f, raw_cubin_f, cuda_arch = (
                                    asm_cubin_and_raw
                                )
                                cmd = _cuda_fatbin_command(
                                    asm_f,
                                    cubin_f,
                                    raw_cubin_f,
                                    nvcc,
                                    fatbinary,
                                    cuda_arch,
                                )
                                try:
                                    subprocess.run(
                                        cmd,
                                        capture_output=True,
                                        text=True,
                                        check=True,
                                    )
                                except subprocess.CalledProcessError as e:
                                    print(
                                        f"{shlex.join(cmd)} failed with:\nstdout:\n{e.stdout}\nstderr:\n{e.stderr}",
                                        file=sys.stderr,
                                    )
                                    raise

                            with (
                                dynamo_timed(
                                    "aoti_compile_fatbin",
                                    log_pt2_compile_event=True,
                                ),
                                ThreadPoolExecutor() as pool,
                            ):
                                list(pool.map(_compile_win_fatbin, fatbin_cmds))
            else:
                cubins_to_embed: list[tuple[str, str]] = []
                kernels = getattr(V.graph.wrapper_code, "_kernel_name_to_body", {})
                for kernel_name, value in CudaKernelParamCache.cache.items():
                    if kernel_name not in kernels:
                        # It is possible that CudaKernelParamCache contains more Triton kernels
                        # than what the current graph uses
                        continue

                    if asm_file := value["asm"]:
                        asm_files.append(asm_file)

                    cubin_file = value[get_cpp_wrapper_cubin_path_name()]
                    if (
                        config.aot_inductor.emit_multi_arch_kernel
                        and device_type == "cuda"
                    ):
                        if torch.version.hip is None:
                            fatbin_cmds.append(
                                (
                                    asm_file,
                                    cubin_file,
                                    value.get("runtime_bin_path"),
                                    value.get("cuda_arch"),
                                )
                            )

                        else:
                            # ROCm multi-arch: compile LLVM IR to multi-arch bundle
                            from torch._inductor.rocm_multiarch_utils import (
                                compile_multiarch_bundle_from_llvm_ir,
                            )

                            # pyrefly: ignore [unbound-name]
                            if not os.path.exists(asm_file):
                                raise RuntimeError(
                                    f"Multi-arch ROCm compilation requires LLVM IR file, "
                                    # pyrefly: ignore [unbound-name]
                                    f"but {asm_file} not found. "
                                    f"Ensure asm_type='ll' is captured in triton_heuristics.py"
                                )

                            # Compile for multiple archs and bundle them
                            success = compile_multiarch_bundle_from_llvm_ir(
                                # pyrefly: ignore [unbound-name]
                                llvm_ir_path=asm_file,
                                output_bundle_path=cubin_file,
                                target_archs=None,
                                kernel_name=kernel_name,
                            )

                            if not success:
                                raise RuntimeError(
                                    f"Failed to compile multi-arch bundle for kernel {kernel_name}. "
                                    f"Check that ROCm toolchain is available and LLVM IR is valid."
                                )

                            log.info("Created multi-arch bundle: %s", cubin_file)

                    if config.aot_inductor.embed_kernel_binary:
                        cubins_to_embed.append((cubin_file, kernel_name))

                # Build CUDA fatbins in parallel before cubin embedding below.
                if fatbin_cmds:
                    from concurrent.futures import ThreadPoolExecutor

                    nvcc = cuda_compile_utils._cuda_compiler()
                    fatbinary = _cuda_fatbinary(nvcc)

                    def _compile_fatbin(
                        asm_cubin_and_raw: tuple[str, str, str | None, str | None],
                    ) -> None:
                        asm_f, cubin_f, raw_cubin_f, cuda_arch = asm_cubin_and_raw
                        cmd = _cuda_fatbin_command(
                            asm_f, cubin_f, raw_cubin_f, nvcc, fatbinary, cuda_arch
                        )
                        try:
                            subprocess.run(
                                cmd, capture_output=True, text=True, check=True
                            )
                        except subprocess.CalledProcessError as e:
                            print(
                                f"{shlex.join(cmd)} failed with:\nstdout:\n{e.stdout}\nstderr:\n{e.stderr}",
                                file=sys.stderr,
                            )
                            raise

                    with (
                        dynamo_timed("aoti_compile_fatbin", log_pt2_compile_event=True),
                        ThreadPoolExecutor() as pool,
                    ):
                        list(pool.map(_compile_fatbin, fatbin_cmds))

                if cubins_to_embed and _IS_WINDOWS:
                    rocm_clang = os.path.join(
                        os.path.dirname(_get_rocm_clang_cl_windows()), "clang.exe"
                    )
                    cubins_o.append(
                        batch_convert_cubins_to_obj(
                            cubins_to_embed,
                            os.path.dirname(output_so),
                            cpp_compiler=rocm_clang,
                        )
                    )
                elif cubins_to_embed:
                    # Batch all cubins into a single .o using .incbin assembly.
                    # This replaces N * 3 subprocess calls (ld + 2x objcopy per
                    # cubin) with a single compiler invocation.
                    try:
                        combined_obj = batch_convert_cubins_to_obj(
                            cubins_to_embed,
                            os.path.dirname(output_so),
                            cpp_compiler=get_cpp_compiler(),
                        )
                        cubins_o.append(combined_obj)
                    except subprocess.CalledProcessError:
                        log.warning(
                            "Batched cubin embedding failed, "
                            "falling back to per-cubin objcopy"
                        )
                        ld, objcopy = get_ld_and_objcopy(use_relative_path)
                        for cubin_file, kernel_name in cubins_to_embed:
                            cubins_o.append(
                                convert_cubin_to_obj(
                                    cubin_file, kernel_name, ld, objcopy
                                )
                            )

            output_name, output_dir = get_name_and_dir_from_output_file_path(output_so)
            so_build_options = CppTorchDeviceOptions(
                vec_isa=picked_vec_isa,
                device_type=device_type,
                aot_mode=graph.aot_mode,
                use_relative_path=use_relative_path,
            )

            if gpu_kernels_o and device_type == "xpu":
                so_build_options = CppTorchDeviceOptions(
                    compiler="icpx",
                    vec_isa=picked_vec_isa,
                    device_type=device_type,
                    aot_mode=graph.aot_mode,
                    use_relative_path=use_relative_path,
                    extra_flags=[
                        "-fsycl",
                        "-fsycl-targets=intel_gpu_pvc",
                        "-Xspirv-translator",
                        (
                            "-spirv-ext="
                            "+SPV_INTEL_split_barrier,"
                            "+SPV_INTEL_2d_block_io,"
                            "+SPV_INTEL_subgroup_matrix_multiply_accumulate"
                        ),
                    ],
                )

            obj_srcs = [wrapper_o, kernel_o, consts_o, *gpu_kernels_o, *cubins_o]
            so_builder = CppBuilder(
                name=output_name,
                sources=obj_srcs,
                output_dir=output_dir,
                BuildOption=so_build_options,
            )
            link_cmd = so_builder.get_command_line()
            output_so = so_builder.get_target_file_path()
            output_sos = [output_so]

            abicompat_obj_srcs: list[str] = []
            abicompat_so_builder = None
            abicompat_link_cmd = ""
            if build_abicompat:
                abicompat_obj_srcs = [
                    abicompat_wrapper_o,
                    abicompat_kernel_o,
                    consts_o,
                    *gpu_kernels_o,
                    *cubins_o,
                ]
                abicompat_so_build_options = CppTorchDeviceOptions(
                    vec_isa=picked_vec_isa,
                    device_type=device_type,
                    aot_mode=graph.aot_mode,
                    use_relative_path=use_relative_path,
                    cpp_stdlib="libc++",
                )
                abicompat_so_builder = CppBuilder(
                    name=f"{output_name}_abicompat",
                    sources=abicompat_obj_srcs,
                    output_dir=output_dir,
                    BuildOption=abicompat_so_build_options,
                )
                abicompat_link_cmd = abicompat_so_builder.get_command_line()
                output_sos.append(abicompat_so_builder.get_target_file_path())

            log.debug("aot linkage command: %s", link_cmd)

            # Append cmds to the end of codegen-ed wrapper file
            with open(wrapper_path, "a") as f:
                f.write("\n")
                f.write(f"// Compile cmd\n// {wrapper_compile_cmd}\n")
                f.write(f"// Link cmd\n// {link_cmd}\n")
                if build_abicompat:
                    f.write(
                        "// ABI-compatible compile cmd\n"
                        f"// {abicompat_wrapper_compile_cmd}\n"
                    )
                    f.write(f"// ABI-compatible link cmd\n// {abicompat_link_cmd}\n")

            with open(kernel_path, "a") as f:
                f.write("\n")
                f.write(f"// Compile cmd\n// {kernel_compile_cmd}\n")
                f.write(f"// Link cmd\n// {link_cmd}\n")
                if build_abicompat:
                    f.write(
                        "// ABI-compatible compile cmd\n"
                        f"// {abicompat_kernel_compile_cmd}\n"
                    )
                    f.write(f"// ABI-compatible link cmd\n// {abicompat_link_cmd}\n")

            if config.aot_inductor.package_cpp_only:
                linker_flags = str(
                    wrapper_path_operator.with_name(
                        f"{wrapper_path_operator.stem}_linker_flags.json"
                    )
                )
                so_build_options.save_flags_to_json(linker_flags)
                generated_files.append(linker_flags)
                generated_files.append(_LINKER_SCRIPT)

                # If we only want to package the cpp, then we need to save the
                # weights separately into a bin, and we also need to prevent compiling the so
                if use_mmap_weights:
                    weight_file = str(
                        wrapper_path_operator.with_name(
                            f"{wrapper_path_operator.stem}_serialized_weights.bin"
                        )
                    )
                    with open(weight_file, "wb") as f_weights:
                        f_weights.write(serialized_weights)
                        f_weights.write(struct.pack("q", magic_number))

                    generated_files.append(weight_file)
                else:
                    # TODO: unify to always use mmap_weights
                    generated_files.append(consts_o)
                    so_builder.save_src_to_cmake(cmake_path, consts_o)

                # Different CMake strategies for CUDA vs ROCm:
                # - CUDA: Save asm for CMake to recompile (user has nvcc)
                # - ROCm: Link pre-compiled bundle (user may lack dev tools)
                if (
                    config.aot_inductor.emit_multi_arch_kernel
                    and torch.version.hip is None
                ):
                    so_builder.save_kernel_asm_to_cmake(cmake_path, asm_files)
                    generated_files.extend(asm_files)
                else:
                    # ROCm multi-arch + all single-arch: Link pre-compiled objects
                    # Bundle already embedded in .o files - just link into .so
                    obj_srcs = [*gpu_kernels_o, *cubins_o]
                    generated_files.extend(obj_srcs)
                    for obj in obj_srcs:
                        so_builder.save_src_to_cmake(cmake_path, obj)

                so_builder.save_link_cmd_to_cmake(cmake_path)
            else:
                so_builder.build()
                if abicompat_so_builder is not None:
                    abicompat_so_builder.build()
                for o_file in dict.fromkeys([*obj_srcs, *abicompat_obj_srcs]):
                    if o_file in gpu_kernels_o:
                        continue
                    # Remove these as they are not needed anymore
                    os.remove(o_file)

                if use_mmap_weights:
                    if config.aot_inductor.cross_target_platform == "windows":
                        raise RuntimeError(
                            "when cross_target_platform is windows, use_mmap_weights should not be true."
                        )

                    def get_page_size() -> int:
                        # Don't use resource.getpagesize() on Windows, as it is a Unix specific package
                        # as seen in https://docs.python.org/2/library/resource.html
                        if _IS_WINDOWS:
                            from ctypes import (
                                byref,
                                Structure,
                                windll,  # pyrefly: ignore [missing-module-attribute]
                            )
                            from ctypes.wintypes import DWORD, LPVOID, WORD

                            class SYSTEM_INFO(Structure):
                                _fields_ = [
                                    ("wProcessorArchitecture", WORD),
                                    ("wReserved", WORD),
                                    ("dwPageSize", DWORD),
                                    ("lpMinimumApplicationAddress", LPVOID),
                                    ("lpMaximumApplicationAddress", LPVOID),
                                    ("dwActiveProcessorMask", DWORD),
                                    ("dwNumberOfProcessors", DWORD),
                                    ("dwProcessorType", DWORD),
                                    ("dwAllocationGranularity", DWORD),
                                    ("wProcessorLevel", WORD),
                                    ("wProcessorRevision", WORD),
                                ]

                            si = SYSTEM_INFO()
                            windll.kernel32.GetSystemInfo(byref(si))
                            sys_page_size = si.dwPageSize
                        else:
                            import resource

                            sys_page_size = resource.getpagesize()

                        return sys_page_size

                    page_size_ = get_page_size()
                    page_size = max(16384, page_size_)

                    for generated_so in output_sos:
                        with open(generated_so, "a+b") as f_so:
                            so_size = f_so.tell()
                            # Page align the weights
                            f_so.write(b" " * (page_size - so_size % page_size))
                            f_so.write(serialized_weights)
                            f_so.write(struct.pack("q", magic_number))

                if config.aot_inductor.package:
                    generated_files.extend(output_sos)

        if config.effective_provenance_tracking_level() != 0:
            kernel_info = torch._inductor.debug.create_kernel_information_json()
            kernel_info_json = os.path.join(
                wrapper_path_operator.parent, "kernel_information.json"
            )
            with open(kernel_info_json, "w") as f:
                f.write(json.dumps(kernel_info, indent=4))
            generated_files.append(kernel_info_json)

        if config.aot_inductor.package:
            # We want to return the directory that contains all the AOTI
            # generated files, not just the so
            # return os.path.split(output_so)[0]
            return generated_files

        return output_so


_libgomp: CDLL | None = None


def custom_op_wrapper(op: str, *args: Any) -> list[c_void_p] | c_void_p | None:
    # This function will be called from generated cpp wrapper code in the JIT mode.
    # Because tensors will be passed in as AtenTensorHandle, we need to explicitly convert them.
    def convert_arg(arg: Any) -> Any:
        if str(type(arg)) == "<class 'PyCapsule'>":
            # No easy way to do isinstance check on PyCapsule
            return torch._C._aoti.alloc_tensor_by_stealing_from_void_ptr(arg)
        elif isinstance(arg, (list, tuple)):
            return type(arg)(convert_arg(a) for a in arg)
        else:
            return arg

    converted_args = [convert_arg(arg) for arg in args]

    if not op.startswith("torch.ops."):
        raise AssertionError(op + " can not be called through custom_op_wrapper")
    func = None
    for i, s in enumerate(op.split(".")):
        if i == 0:
            func = importlib.import_module(s)
        func = getattr(func, s)

    if not callable(func):
        raise AssertionError(op + " can not be loaded through custom_op_wrapper")

    # convert any kwarg-only arguments to kwargs
    kwargs = dict()
    # pyrefly: ignore [missing-attribute]
    for func_arg, conv_arg in zip(func._schema.arguments, converted_args):
        if func_arg.kwarg_only:
            kwargs[func_arg.name] = conv_arg
    if kwargs:
        del converted_args[-len(kwargs) :]

    result = func(*converted_args, **kwargs)
    if result is None:
        return None

    if isinstance(result, (list, tuple)):
        # unsafe_alloc_void_ptrs_from_tensors expects result contains tensor only
        result = [torch.tensor([]) if r is None else r for r in result]
        for r in result:
            if not isinstance(r, torch.Tensor):
                raise AssertionError(op + " returns a list of non-tensors")
        return torch._C._aoti.unsafe_alloc_void_ptrs_from_tensors(result)  # type: ignore[arg-type]

    if not isinstance(result, torch.Tensor):
        raise AssertionError(op + " returns a non-tensor")
    return torch._C._aoti.unsafe_alloc_void_ptr_from_tensor(result)


# Precompiled headers are persistent past program runtime, but associated with one
# specific compiler version and set of flags.  We explicitly use default_cache_dir here
# because these headers need to be global, rather than ignored by fresh_cache.
_HEADER_DIR = os.path.join(default_cache_dir(), "precompiled_headers")
_HEADER_LOCK_DIR = os.path.join(_HEADER_DIR, "locks")
_VEC_ISA_CPP_SOURCE_MARKERS = ("at::vec::", "prod_masked_reduce(")


@functools.cache
def _precompile_header(
    header: str,
    hashable_cmd_line: str,
    **compile_command: Any,
) -> str:
    if _IS_WINDOWS:
        raise AssertionError(
            "CppBuilder does not currently support precompiling on Windows!"
        )

    # extra_flags carries link-time inputs (e.g. precompiled kernel .so paths
    # for CUTLASS/ROCm CK under JIT cpp_wrapper). Preprocessing and PCH
    # compilation don't link, so g++ rejects .so paths as unused linker
    # input. Strip them here.
    compile_command.pop("extra_flags", None)

    # Get the preprocessed output from the header file to be precompiled.  This allows
    # us to properly invalidate the file cache when any header dependency changes.  This
    # is thread-safe, as each thread will get its own temporary directory.
    #
    # N.B. we can't use NamedTemporaryFile here because Windows errors out on attempts
    # to read from a file with an open write handle.
    with tempfile.TemporaryDirectory() as preprocessing_dir:
        preprocessing_header = Path(preprocessing_dir) / "header.hpp"
        preprocessing_header.write_text(f"#include <{header}>\n")
        preprocessor = CppBuilder(
            name=str(preprocessing_header)[:-4],  # strip off the .hpp extension
            sources=str(preprocessing_header),
            BuildOption=CppTorchDeviceOptions(**compile_command, preprocessing=True),
        )
        preprocessor.build()

        def _get_file_checksum(filename: str) -> str:
            """Reading the whole preprocessed header in for hashing is very expensive,
            but calling a fast hashing utility in a subprocess is cheap."""
            # If Windows support needs to be added here, use certutil -hashfile.
            cmd_output = subprocess.run(
                ("openssl", "sha512", filename), capture_output=True, text=True
            )
            return cmd_output.stdout.split()[-1]

        preprocessor_hash = _get_file_checksum(preprocessor.get_target_file_path())

    header_build_option = CppTorchDeviceOptions(**compile_command, precompiling=True)
    header_hash, header_full_path = write(
        content=f"#include <{header}>\n",
        extension="h",
        extra=(
            hashable_cmd_line
            + preprocessor_hash
            + get_compiler_version_info(header_build_option.get_compiler())
        ),
        specified_dir=_HEADER_DIR,
    )
    cpp_builder = CppBuilder(
        name=header_full_path,
        sources=header_full_path,
        BuildOption=header_build_option,
    )
    # _worker_compile_cpp will automatically ignore any compilation whose result already
    # exists, so this is always safe.
    os.makedirs(_HEADER_LOCK_DIR, exist_ok=True)
    _worker_compile_cpp(
        os.path.join(_HEADER_LOCK_DIR, f"{header_hash}.lock"),
        (cpp_builder,),
    )

    return header_full_path


def _get_cpp_prefix_header(device: str) -> str | None:
    if device.startswith("cpu"):
        return "torch/csrc/inductor/cpp_prefix.h"
    return None


def _get_cpp_wrapper_header(device: str, aot_mode: bool = False) -> str:
    """Given a device type (and optionally whether we're in AOT Inductor mode), returns
    the path to the cpp_wrapper header file to be precompiled."""
    base_device = get_cpp_wrapper_header_device(device.split(":", maxsplit=1)[0])
    is_array_ref = config.aot_inductor.allow_stack_allocation and base_device == "cpu"
    return (
        "torch/csrc/inductor/"
        f"{'aoti_include' if aot_mode else 'cpp_wrapper'}/"
        f"{'array_ref' if is_array_ref else base_device}.h"
    )


def _resolve_needs_vec_isa(
    base_device_type: str, source: str | None, explicit: bool | None
) -> bool:
    if explicit is not None:
        return explicit
    if source is None:
        return False
    if base_device_type == "cpu":
        return True
    return any(marker in source for marker in _VEC_ISA_CPP_SOURCE_MARKERS)


@clear_on_fresh_cache
class CppCodeCache:
    """Compiles and caches C++ libraries.  Users of this class supply the source code to
    be compiled, while compilation flags are set by CppBuilder."""

    cache: dict[str, Callable[[], CDLL | ModuleType]] = {}
    # Shared by subclasses and never cleared: a key hashes the source and build
    # command, and every miss rewrites its entry for the current cache directory.
    _binary_paths: dict[str, str] = {}
    # Each kernel's relocatable key, by its host key: computed only for a capture or
    # a replay, once per kernel.
    _relocatable_keys: dict[str, str] = {}

    @staticmethod
    def cache_clear() -> None:
        from torch.compiler._runtime_cache import clear_cpp_kernels

        CppCodeCache.cache.clear()
        CppCodeCache._relocatable_keys.clear()
        clear_cpp_kernels()

    cpp_compile_command_flags: dict[str, Any] = {}

    @staticmethod
    def _load_library_inner(path: str, key: str) -> CDLL | ModuleType:
        return cdll.LoadLibrary(path)

    @classmethod
    def _load_library(cls, path: str, key: str) -> CDLL | ModuleType:
        try:
            result = cls._load_library_inner(path, key)
            result.key = key  # type: ignore[union-attr]
            return result
        except (ImportError, OSError) as e:
            if "gomp" in str(e) and os.path.exists("/usr/lib64/libgomp.so.1"):
                # hacky workaround for fbcode/buck
                global _libgomp
                _libgomp = cdll.LoadLibrary("/usr/lib64/libgomp.so.1")
                result = cls._load_library_inner(path, key)
                result.key = key  # type: ignore[union-attr]
                return result
            if "failed to map segment from shared object" in str(e):
                raise OSError(
                    f"{e}.  The most common reason this may occur is if the {tempfile.gettempdir()} folder "
                    "is mounted with noexec (e.g., by default Docker mounts tmp file systems "
                    f"as noexec).  Please remount {tempfile.gettempdir()} with exec enabled, or set another "
                    "temporary directory with TORCHINDUCTOR_CACHE_DIR environment variable."
                ) from e
            raise

    @classmethod
    def _get_uncompiled_header(cls, device: str) -> str | None:
        """
        Given a device type, returns the path to a CPP header file to be precompiled.
        """
        return None

    @classmethod
    def load_async(
        cls,
        main_code: str,
        device_type: str = "cpu",
        submit_fn: Any = None,
        extra_flags: Sequence[str] = (),
        optimized_code: str | None = None,
        needs_vec_isa: bool | None = None,
        kernel_needs_vec_isa: bool | None = None,
    ) -> Any:
        """Compile and load a C++ library.  Returns a callable that returns the loaded
        library."""
        base_device_type = device_type.split(":", maxsplit=1)[0]
        main_needs_vec_isa = _resolve_needs_vec_isa(
            base_device_type, main_code, needs_vec_isa
        )
        kernel_needs_vec_isa = _resolve_needs_vec_isa(
            base_device_type, optimized_code, kernel_needs_vec_isa
        )
        picked_vec_isa = (
            pick_vec_isa()
            if main_needs_vec_isa or kernel_needs_vec_isa
            else invalid_vec_isa
        )
        shared_compile_command = {
            **cls.cpp_compile_command_flags,
            "device_type": device_type,
            "extra_flags": extra_flags,
            "use_relative_path": config.is_fbcode(),
        }
        main_compile_command = {
            **shared_compile_command,
            "vec_isa": picked_vec_isa if main_needs_vec_isa else invalid_vec_isa,
        }
        optimized_compile_command = {
            **shared_compile_command,
            "vec_isa": picked_vec_isa if kernel_needs_vec_isa else invalid_vec_isa,
        }

        _set_gpu_runtime_env()  # cpp_extension consults the env

        # Note the distinction between the two booleans.  We do minimal optimization if
        # the optimized_code argument is present at all, since that's how the user of
        # this function opts in, but we do compilation and linking in one step if the
        # optimized_code argument is empty (as a micro-optimization).
        # On GPU the C++ wrapper is just glue — the real kernels are compiled
        # separately by Triton/CUDA.  Always use -O1 to cut compile time.
        min_optimize = optimized_code is not None or device_type != "cpu"
        main_build_option = CppTorchDeviceOptions(
            compile_only=bool(optimized_code),
            min_optimize=min_optimize,
            # pyrefly: ignore [bad-argument-type]
            **main_compile_command,
        )
        optimized_build_option = CppTorchDeviceOptions(
            # pyrefly: ignore [bad-argument-type]
            compile_only=True,
            # pyrefly: ignore [bad-argument-type]
            **optimized_compile_command,
        )

        def get_hashable_command_line(build_option: BuildOptionsBase) -> str:
            """Writing the code to file will calculate a hash, which we need to vary if
            the command line flags change.  This implements a mostly-generic way of
            validating that."""
            return CppBuilder(
                name="o", sources="i", BuildOption=build_option
            ).get_command_line()

        main_cmd_line = get_hashable_command_line(main_build_option)
        optimized_cmd_line = get_hashable_command_line(optimized_build_option)

        from torch.compiler._runtime_cache import (
            capturing,
            has_frozen_cpp_kernel,
            has_frozen_cpp_kernels,
            record_cpp_kernel,
            restore_cpp_kernel,
        )

        # With optimized code, the main source is only compiled, so its command
        # line lacks the flags that reach only the link.
        link_flags = (
            " " + " ".join(config.cpp.extra_ldflags) if config.cpp.extra_ldflags else ""
        )

        # Both keys come from here; only the command line passed in differs.
        def kernel_key(cmd_line: str) -> str:
            return get_hash(
                main_code.strip(), f"{optimized_code} {cmd_line}{link_flags}"
            )

        key, main_path = write(main_code, "main.cpp", key=kernel_key(main_cmd_line))

        # The key a capture freezes this kernel's binary under, and a replay finds it
        # by, on a host that may put torch elsewhere. The source and any cache-dir
        # path in the command stay in it (see _relocatable_command_line). The binary
        # itself stays under key, which this host's paths tell apart.
        def relocatable_key() -> str:
            if key not in cls._relocatable_keys:
                relocated = _relocatable_command_line(main_cmd_line)
                cls._relocatable_keys[key] = kernel_key(relocated)
            return cls._relocatable_keys[key]

        # Don't bother writing if the argument is empty.
        if optimized_code:
            _, optimized_path = write(
                optimized_code, "optimized.cpp", extra=optimized_cmd_line
            )
        else:
            # Unused, but makes type checkers happy.
            optimized_path = os.devnull

        if key not in cls.cache:
            from torch.utils._filelock import FileLock

            replaying = has_frozen_cpp_kernels()
            lock_path = os.path.join(get_lock_dir(), key + ".lock")
            future: Future[Any] | None = None
            lib = None

            # if requested, pre-compile any headers. A frozen binary is restored
            # below and never built, so it needs no header.
            if (
                config.cpp_cache_precompile_headers
                and not _IS_WINDOWS
                and not (replaying and has_frozen_cpp_kernel(relocatable_key()))
            ):
                if header := cls._get_uncompiled_header(device_type):
                    main_build_option.precompiled_header = _precompile_header(
                        header,
                        main_cmd_line,
                        min_optimize=min_optimize,
                        **main_compile_command,
                    )

                # Currently, the optimized_code field is only used for cpp kernel code,
                # so go ahead and precompile the relevant header here.  Revisit this
                # decision if that ever changes.
                if optimized_code and (header := _get_cpp_prefix_header(device_type)):
                    optimized_build_option.precompiled_header = _precompile_header(
                        # pyrefly: ignore [unbound-name]
                        header,
                        optimized_cmd_line,
                        **optimized_compile_command,
                    )

            main_name, output_dir = get_name_and_dir_from_output_file_path(main_path)
            main_builder = CppBuilder(
                name=main_name,
                sources=main_path,
                BuildOption=main_build_option,
                output_dir=output_dir,
            )

            if optimized_code:
                optimized_name, _ = get_name_and_dir_from_output_file_path(
                    optimized_path
                )
                optimized_builder = CppBuilder(
                    name=optimized_name,
                    sources=optimized_path,
                    BuildOption=optimized_build_option,
                    output_dir=output_dir,
                )

                linker = CppBuilder(
                    name=main_name,
                    sources=[
                        main_builder.get_target_file_path(),
                        optimized_builder.get_target_file_path(),
                    ],
                    # pyrefly: ignore [bad-argument-type]
                    BuildOption=CppTorchDeviceOptions(**shared_compile_command),
                    output_dir=output_dir,
                )

                worker_fn = functools.partial(
                    _worker_compile_cpp,
                    lock_path,
                    (main_builder, optimized_builder, linker),
                )
                binary_path = normalize_path_separator(linker.get_target_file_path())
            else:
                worker_fn = functools.partial(
                    _worker_compile_cpp, lock_path, (main_builder,)
                )
                binary_path = normalize_path_separator(
                    main_builder.get_target_file_path()
                )

            cls._binary_paths[key] = binary_path
            if replaying:
                restore_cpp_kernel(relocatable_key(), binary_path)

            def load_fn() -> Any:
                nonlocal lib
                if lib is None:
                    if future is not None:
                        future.result()
                    result = worker_fn()
                    if result is not None:
                        raise AssertionError(
                            f"worker_fn expected to return None, got {type(result)}"
                        )
                    lib = cls._load_library(binary_path, key)
                    if lib is None:
                        raise AssertionError(
                            f"Failed to load library from {binary_path}"
                        )
                return lib

            if submit_fn is not None:
                with FileLock(lock_path, timeout=LOCK_TIMEOUT):
                    if not os.path.exists(binary_path):
                        future = submit_fn(worker_fn)

            cls.cache[key] = load_fn

        # Checked only now, so a capture that opened while the kernel loaded has it.
        if capturing():
            record_cpp_kernel(relocatable_key(), cls._binary_paths[key], cls.cache[key])
        return cls.cache[key]

    @classmethod
    def load(cls, *args: Any, **kwargs: Any) -> Any:
        return cls.load_async(*args, **kwargs)()


def _relocatable_command_line(cmd: str) -> str:
    """Key a C++ build by what it compiles, not by where this host put torch.

    A precompile replay looks a frozen binary up by this key on a host that may
    extract torch somewhere else. The torch trees are the ones torch's own -I and -L
    flags point into: cpp_extension's, which follows torch_parent, and
    cpp_builder's, which follows this package, when they differ. A tree is only
    replaced as whole path components. The install path also told torch builds
    apart, so torch_key() stands in for it. torch_key() hashes the version and the
    Python sources but not the C++ headers or libraries, which is why this key only
    names a frozen binary: what this host builds is stored under the key with its
    own paths. A replay restores a frozen binary to that location too, so the
    capture and replay hosts must run the same torch build.

    Only these trees move. The Inductor cache dir stays in the key, and so does
    the kernel's source, which the key also hashes. A path into the cache dir is
    recorded as is in the binary, whether the command links a library there (the
    Halide runtime, CUTLASS or CK kernels) or the source names a file there (a GPU
    cpp_wrapper wrapper's cubin path). So a replay whose cache dir is at the same
    path restores such a kernel, which then needs those files there, and one whose
    cache dir is elsewhere rebuilds it. The Python, compiler, CUDA and other SDK
    paths stay too, even when they sit next to torch, so the hosts must keep those
    at the same paths, as a packaged job whose torch is extracted per launch next
    to a fixed interpreter does.
    """
    from torch._inductor import cpp_builder
    from torch.utils import cpp_extension

    # get_command_line() normalizes the separators, so normalize the roots the same.
    torch_trees = OrderedSet(
        normalize_path_separator(path)
        for path in (cpp_extension._TORCH_PATH, cpp_builder._TORCH_PATH)
    )
    # A tree starts a path (after a separator, a quote, or a -I or -L flag) and ends
    # a path component.
    start = r"(?:^|(?<=[\s'\":;,=])|(?<=-I)|(?<=-L))"
    end = r"(?=[/\\\s'\":;,=]|$)"
    # Longest first, so a tree nested in another is replaced before its parent.
    for tree in sorted(torch_trees, key=len, reverse=True):
        if len(tree) > 1:
            cmd = re.sub(start + re.escape(tree) + end, "<torch>", cmd)
    # The builder quotes a path only when it needs quoting, which says where this
    # host put torch, not what it builds.
    cmd = re.sub(r"(['\"])(<torch>[^'\"\s]*)\1", r"\2", cmd)
    return f"{cmd} torch_key={torch_key().hex()}"


def _worker_compile_cpp(
    lock_path: str,
    cpp_builders: Sequence[CppBuilder],
) -> None:
    from torch.utils._filelock import FileLock

    with FileLock(lock_path, timeout=LOCK_TIMEOUT):
        if os.path.exists(cpp_builders[-1].get_target_file_path()):
            return
        for builder in cpp_builders:
            if not os.path.exists(builder.get_target_file_path()):
                builder.build()


# Customized Python binding for cpp kernels
@clear_on_fresh_cache
class CppPythonBindingsCodeCache(CppCodeCache):
    cache: dict[str, Callable[[], CDLL | ModuleType]] = {}
    _loaded_module_names: OrderedSet[str] = OrderedSet()

    @staticmethod
    def cache_clear() -> None:
        CppPythonBindingsCodeCache.cache.clear()
        for name in CppPythonBindingsCodeCache._loaded_module_names:
            sys.modules.pop(name, None)
        CppPythonBindingsCodeCache._loaded_module_names.clear()

    cpp_compile_command_flags = {
        # kernels have no dependency on libtorch
        "include_pytorch": False,
        "shared": True,
    }
    entry_function = "kernel"
    call_entry_function = "kernel({}); Py_RETURN_NONE;"
    extra_parse_arg = ""
    suffix_template = textwrap.dedent(
        """
        // Python bindings to call {entry_func}():
        #define PY_SSIZE_T_CLEAN
        #include <Python.h>
        #include <sstream>
        #include <cstdlib>
        #include <cerrno>

        // This is defined in inductor_runtime_helpers.cpp so we don't need to import PyTorch headers that are slooow.
        // We manually link it below to workaround issues with fbcode build.
        static void* (*_torchinductor_pyobject_tensor_data_ptr)(PyObject* obj);

        template <typename T> static inline T parse_arg(PyObject* const* args, size_t n) {{
            static_assert(std::is_pointer_v<T>, "arg type must be pointer or long");
            return static_cast<T>(_torchinductor_pyobject_tensor_data_ptr(args[n]));
        }}
        template <> inline int64_t parse_arg<int64_t>(PyObject* const* args, size_t n) {{
            auto result = PyLong_AsSsize_t(args[n]);
            if(result == -1 && PyErr_Occurred()) [[unlikely]]
                throw std::runtime_error("expected int arg");
            return result;
        }}
        template <> inline uintptr_t parse_arg<uintptr_t>(PyObject* const* args, size_t n) {{
            auto result = PyLong_AsVoidPtr(args[n]);
            if(result == reinterpret_cast<void*>(-1) && PyErr_Occurred()) [[unlikely]]
                throw std::runtime_error("expected int arg");
            return reinterpret_cast<uintptr_t>(result);
        }}
        template <> inline float parse_arg<float>(PyObject* const* args, size_t n) {{
            auto result = PyFloat_AsDouble(args[n]);
            if(result == -1.0 && PyErr_Occurred()) [[unlikely]]
                throw std::runtime_error("expected float arg");
            return static_cast<float>(result);
        }}

        {extra_parse_arg}

        static PyObject* {entry_func}_py(PyObject* self, PyObject* const* args, Py_ssize_t nargs) {{
            try {{
                if(nargs != {arg_len}) [[unlikely]]
                    throw std::runtime_error("requires {arg_len} args");
                {call_entry_func}
            }} catch(std::exception const& e) {{
                PyErr_SetString(PyExc_RuntimeError, e.what());
                return nullptr;
            }} catch(...) {{
                PyErr_SetString(PyExc_RuntimeError, "unhandled error");
                return nullptr;
            }}
        }}

        static PyMethodDef py_methods[] = {{
            {{
                "{entry_func}",
                reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>({entry_func}_py)),
                METH_FASTCALL,
                ""
            }},
            {{NULL, NULL, 0, NULL}}}};

        static struct PyModuleDef py_module =
            {{PyModuleDef_HEAD_INIT, "{entry_func}", NULL, -1, py_methods}};

        PyMODINIT_FUNC PyInit_{entry_func}(void) {{
            const char* str_addr = std::getenv("_TORCHINDUCTOR_PYOBJECT_TENSOR_DATA_PTR");
            if(!str_addr) {{
                PyErr_SetString(PyExc_RuntimeError, "_TORCHINDUCTOR_PYOBJECT_TENSOR_DATA_PTR must be set");
                return nullptr;
            }}

            char* endptr = nullptr;
            errno = 0;
            uintptr_t addr = std::strtoull(str_addr, &endptr, 10);
            if(errno != 0 || endptr == str_addr || addr == 0) {{
                PyErr_SetString(PyExc_RuntimeError, "Failed to parse _TORCHINDUCTOR_PYOBJECT_TENSOR_DATA_PTR");
                return nullptr;
            }}
            _torchinductor_pyobject_tensor_data_ptr =
                reinterpret_cast<decltype(_torchinductor_pyobject_tensor_data_ptr)>(addr);
            PyObject* module = PyModule_Create(&py_module);
            if (module == NULL) {{
                return NULL;
            }}
            #ifdef Py_GIL_DISABLED
                PyUnstable_Module_SetGIL(module, Py_MOD_GIL_NOT_USED);
            #endif
            return module;
        }}
        """
    )

    @classmethod
    # pyrefly: ignore [bad-override]
    def _load_library_inner(cls, path: str, key: str) -> ModuleType:
        os.environ["_TORCHINDUCTOR_PYOBJECT_TENSOR_DATA_PTR"] = str(
            torch._C._dynamo.guards._torchinductor_pyobject_tensor_data_ptr  # type: ignore[attr-defined]
        )
        module_name = f"{key}.{cls.entry_function}"
        try:
            return sys.modules[module_name]
        except KeyError:
            pass
        spec = importlib.util.spec_from_file_location(module_name, path)
        if spec is None:
            raise AssertionError(
                f"Failed to create module spec for {module_name} from {path}"
            )
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        CppPythonBindingsCodeCache._loaded_module_names.add(module_name)
        if spec.loader is None:
            raise AssertionError(f"Module spec for {module_name} has no loader")
        spec.loader.exec_module(module)
        return module

    @classmethod
    def _get_uncompiled_header(cls, device: str) -> str | None:
        return _get_cpp_prefix_header(device)

    @classmethod
    def load_pybinding_async(
        cls,
        argtypes: Sequence[str],
        main_code: str,
        device_type: str = "cpu",
        needs_vec_isa: bool | None = None,
        kernel_needs_vec_isa: bool | None = None,
        num_outputs: int = -1,
        submit_fn: Any = None,
        extra_flags: Sequence[str] = (),
        kernel_code: str | None = None,
    ) -> Any:
        """
        Wrap a C++ function in fast Python bindings.

        Args:
            argtypes: The types of args to ENTRY_FUNCTION(), e.g. ["float*", "long"]
            main_code: C++ source code containing ENTRY_FUNCTION().  Will be built at
                -O3 if kernel_code is None (to maximize performance in any kernels that
                are present), or -O1 otherwise (to minimize compile time).
            needs_vec_isa: Whether the generated wrapper requires CPU vectorized
                host helpers. If omitted, this is inferred from the generated
                source as a conservative fallback.
            kernel_needs_vec_isa: Whether the separately compiled kernel source
                requires CPU vectorized host helpers. Only relevant when
                kernel_code is provided.
            kernel_code: If present, C++ source code that will be built at -O3 and
                linked to main_code.

        Returns:
            A python version of ENTRY_FUNCTION()
        """
        parseargs = ", ".join(
            f"parse_arg<{argtype.replace('const ', '')}>(args, {n})"
            for n, argtype in enumerate(argtypes)
        )
        suffix = cls.suffix_template.format(
            arg_len=len(argtypes),
            call_entry_func=cls.call_entry_function.format(parseargs),
            entry_func=cls.entry_function,
            extra_parse_arg=cls.extra_parse_arg.format(array_len=num_outputs),
        )
        get_result = cls.load_async(
            main_code + suffix,
            device_type,
            submit_fn=submit_fn,
            extra_flags=extra_flags,
            optimized_code=kernel_code,
            needs_vec_isa=needs_vec_isa,
            kernel_needs_vec_isa=kernel_needs_vec_isa,
        )
        result = None

        def future() -> Any:
            nonlocal result
            if result is None:
                result = get_result()
                if not isinstance(result, ModuleType):
                    raise AssertionError(f"Expected ModuleType, got {type(result)}")
            return getattr(result, cls.entry_function)

        return future

    @classmethod
    def load_pybinding(cls, *args: Any, **kwargs: Any) -> Any:
        return cls.load_pybinding_async(*args, **kwargs)()


@clear_on_fresh_cache
class CppWrapperCodeCache(CppPythonBindingsCodeCache):
    cache: dict[str, Callable[[], CDLL | ModuleType]] = {}

    @staticmethod
    def cache_clear() -> None:
        CppWrapperCodeCache.cache.clear()

    @classmethod
    def load_pybinding(cls, *args: Any, **kwargs: Any) -> Any:
        # The cpp_wrapper host glue is compiled synchronously here (in the JIT
        # torch.compile path this runs while importing the generated wrapper
        # module, and in AOTI it runs during the autotune pass). Time it under a
        # dedicated key so the host C++ cold-compile cost is attributed to
        # cpp_wrapper instead of being hidden inside the generic
        # PyCodeCache.load_by_key_path timer.
        with dynamo_timed("cpp_wrapper_compile", log_pt2_compile_event=True):
            return super().load_pybinding(*args, **kwargs)

    cpp_compile_command_flags = {
        "include_pytorch": True,
        "shared": True,
    }
    entry_function = "inductor_entry_cpp"
    call_entry_function = "return inductor_entry_cpp({});"
    extra_parse_arg = textwrap.dedent(
        """
        #include <torch/csrc/inductor/aoti_torch/c/shim.h>

        static inline std::vector<AtenTensorHandle> unpack_tensor_handle_list(PyObject* pyvec) {{
            std::vector<AtenTensorHandle> result;
            size_t result_len = PyList_GET_SIZE(pyvec);
            result.reserve(result_len);
            for (size_t i = 0; i < result_len; i++) {{
                PyObject* item = PyList_GET_ITEM(pyvec, i);
                if (item == Py_None) {{
                    result.push_back(nullptr);
                    continue;
                }}
                // AtenTensorHandle is essentially a pointer
                void* elem = PyCapsule_GetPointer(item, NULL);
                if (elem == nullptr && PyErr_Occurred()) {{
                    PyErr_Clear();
                    throw std::runtime_error(
                        "expected input handle to be a PyCapsule or None"
                    );
                }}
                result.push_back(reinterpret_cast<AtenTensorHandle>(elem));
            }}
            return result;
        }}

        static inline PyObject* pack_tensor_handle_list(const std::array<AtenTensorHandle, {array_len}>& arr) {{
            PyObject* result = PyList_New({array_len});
            for (size_t i = 0; i < {array_len}; i++) {{
                PyObject *elem =
                    arr[i] == nullptr
                        ? Py_NewRef(Py_None)
                        // Store AtenTensorHandle as PyCapsulate
                        : PyCapsule_New(reinterpret_cast<void*>(arr[i]), NULL, NULL);
                PyList_SET_ITEM(result, i, elem);
            }}
            return result;
        }}

        template <>
        inline std::vector<AtenTensorHandle> parse_arg<std::vector<AtenTensorHandle>>(PyObject* const* args, size_t n) {{
            return unpack_tensor_handle_list(args[n]);
        }}

        PyObject* inductor_entry_cpp(std::vector<AtenTensorHandle>&& input_handles) {{
            // For outputs, we only allocate an array to hold returned tensor handles,
            // not the actual output tensor storage.
            std::array<AtenTensorHandle, {array_len}> output_handles{{}};
            try {{
                inductor_entry_impl(input_handles.data(), output_handles.data());
                if (PyErr_Occurred()) {{
                    return nullptr;
                }}
                return pack_tensor_handle_list(output_handles);
            }} catch(std::exception const& e) {{
                PyErr_SetString(PyExc_RuntimeError, e.what());
                return nullptr;
            }} catch(...) {{
                PyErr_SetString(PyExc_RuntimeError, "unhandled error");
                return nullptr;
            }}
        }}
        """
    )

    @classmethod
    def _get_uncompiled_header(cls, device: str) -> str | None:
        return _get_cpp_wrapper_header(device)


@clear_on_fresh_cache
class HalideCodeCache(CppPythonBindingsCodeCache):
    cache: dict[str, Callable[[], ModuleType | CDLL]] = {}
    cache_clear = staticmethod(cache.clear)
    _standalone_runtime_path: str | None = None
    prefix = textwrap.dedent(
        """
        #include "{halideruntime_h}"
        #include "{headerfile}"
        #include <stdexcept>
        #include <cmath>

        namespace c10 {{
            inline long div_floor_integer(long a, long b) {{
                if ((a<0) != (b<0)) {{
                    const auto quot = a / b;
                    const auto rem = a % b;
                    return rem ? quot - 1 : quot;
                }}
                return a / b;
            }}
        }}
        """
    )
    glue_template_cpp = prefix + textwrap.dedent(
        """
        void kernel({argdefs}) {{
            {buffers}
            int err = halide_kernel({buffer_names});
            if(err != 0) throw std::runtime_error("halide_kernel failed");
        }}
        """
    )
    glue_template_cuda = prefix + textwrap.dedent(
        """
        #include <cuda.h>
        static const halide_device_interface_t* cuda_interface = halide_cuda_device_interface();

        void kernel({argdefs}, uintptr_t stream) {{
            {buffers}
            int err = halide_kernel(reinterpret_cast<void*>(stream), {buffer_names});
            if(err != 0) throw std::runtime_error("halide_kernel failed");
        }}
        """
    )
    standalone_runtime_cuda_init = textwrap.dedent(
        """
        #include "{}"
        #include <cuda.h>

        static int acquire_context(void* user_context,
                                   void** cuda_context_out,
                                   bool create) {{
            return cuCtxGetCurrent(reinterpret_cast<CUcontext*>(cuda_context_out));
        }}

        static int release_context(void* user_context) {{
            return 0;
        }}

        static int get_stream(void* user_context,
                              void* cuda_context,
                              void** stream_out) {{
            *stream_out = user_context;
            return 0;
        }}

        static int register_halide_hooks() {{
            halide_set_cuda_acquire_context(&acquire_context);
            halide_set_cuda_release_context(&release_context);
            halide_set_cuda_get_stream(&get_stream);
            return 0;
        }}

        int inductor_register_halide_hooks_result = register_halide_hooks();
        """
    )

    @classmethod
    def _codegen_buffer(cls, name: str, arg: HalideInputSpec, cuda: bool) -> list[str]:
        if arg.shape is None:
            raise AssertionError(f"arg.shape is None for {name}")
        if arg.stride is None or len(arg.shape) != len(arg.stride):
            raise AssertionError(
                f"arg.stride is None or shape/stride length mismatch for {name}: "
                f"shape={arg.shape}, stride={arg.stride}"
            )
        if arg.offset is None:
            raise AssertionError(f"arg.offset is None for {name}")
        data_ptr = f"{arg.alias_of or arg.name} + {arg.offset}"
        if cuda:
            device = f"reinterpret_cast<uint64_t>({data_ptr})"
            device_interface = "cuda_interface"
            host = "nullptr"
            flags = "halide_buffer_flag_device_dirty"
        else:
            device = "0"
            device_interface = "nullptr"
            host = f"reinterpret_cast<uint8_t*>({data_ptr})"
            flags = "halide_buffer_flag_host_dirty"

        dims = []
        for size, stride in zip(arg.shape, arg.stride):
            dims.append(f"halide_dimension_t(0, {size}, {stride})")

        return [
            f"halide_buffer_t {name};",
            f"halide_dimension_t {name}_dims[] = {{{', '.join(dims)}}};"
            if len(dims) > 0
            else f"halide_dimension_t * {name}_dims = nullptr;",
            f"{name}.device = {device};",
            f"{name}.device_interface = {device_interface};",
            f"{name}.host = {host};",
            f"{name}.flags = {flags};",
            f"{name}.type = {arg.halide_type()};",
            f"{name}.dimensions = {len(dims)};",
            f"{name}.dim = {name}_dims;",
            f"{name}.padding = nullptr;",
        ]

    @classmethod
    def _codegen_glue(cls, meta: HalideMeta, headerfile: object) -> str:
        is_cuda = meta.is_cuda()
        if is_cuda is not ("user_context" in meta.target):
            raise AssertionError(
                f"is_cuda={is_cuda} inconsistent with meta.target={meta.target}"
            )
        if "no_runtime" not in meta.target:
            raise AssertionError(f"'no_runtime' not found in meta.target={meta.target}")
        buffers = []
        buffer_names = []
        for i, arg in enumerate(meta.argtypes):
            if arg.is_buffer():
                # pyrefly: ignore [bad-argument-type]
                buffer_names.append(f"&hl_buf_{i}")
                buffers.extend(cls._codegen_buffer(f"hl_buf_{i}", arg, is_cuda))
            else:
                if "*" in arg.ctype:
                    raise AssertionError(
                        f"Unexpected pointer type in non-buffer arg: {arg.ctype}"
                    )
                # pyrefly: ignore [bad-argument-type]
                buffer_names.append(arg.name)
        buffers = "\n".join([f"    {line}" for line in buffers]).lstrip()

        glue_template = cls.glue_template_cuda if is_cuda else cls.glue_template_cpp
        glue_code = glue_template.format(
            halideruntime_h=cls.find_header(
                "HalideRuntimeCuda.h" if is_cuda else "HalideRuntime.h"
            ),
            headerfile=headerfile,
            argdefs=", ".join(
                f"{a.bindings_type()} {a.name}"
                for a in meta.argtypes
                if a.alias_of is None
            ),
            buffers=buffers,
            buffer_names=", ".join(buffer_names),
        )
        return glue_code

    @classmethod
    @functools.cache
    def config_hash(cls) -> str:
        command_gen = CppBuilder(
            name="O",
            sources="I",
            BuildOption=CppOptions(),
        )
        command_line = command_gen.get_command_line()
        return sha256_hash(
            "\n".join(
                [
                    cls.glue_template_cpp,
                    cls.glue_template_cuda,
                    cls.standalone_runtime_cuda_init,
                    command_line,
                ]
            ).encode("utf-8")
        )

    @staticmethod
    def _search_for_file(suffix: str, errmsg: str) -> str:
        spec = importlib.machinery.PathFinder.find_spec("halide")
        if spec is None or not spec.submodule_search_locations:
            raise RuntimeError("halide python bindings not installed")
        try:
            search = spec.submodule_search_locations[0]
            for file in os.listdir(search):
                if file.endswith(".so"):
                    try:
                        out = subprocess.check_output(
                            ["ldd", os.path.join(search, file)]
                        )
                    except subprocess.SubprocessError:
                        continue
                    m = re.search(r"(/.*)/libHalide.so", out.decode("utf-8"))
                    if m:
                        path = os.path.join(os.path.abspath(m.group(1)), suffix)
                        if os.path.exists(path):
                            return os.path.abspath(path)
        except Exception as e:
            raise RuntimeError(errmsg) from e
        raise RuntimeError(errmsg)

    @staticmethod
    @functools.cache
    def find_libautoschedule(name: str) -> str:
        sofile = f"libautoschedule_{name.lower()}.so"
        if "HALIDE_LIB" in os.environ:
            path = os.path.join(os.environ["HALIDE_LIB"], sofile)
            if os.path.exists(path):
                return path
        errmsg = (
            f"Can't find {sofile}, set env HALIDE_LIB to the directory containing it"
        )
        return HalideCodeCache._search_for_file(sofile, errmsg)

    @staticmethod
    @functools.cache
    def find_header(name: str) -> str:
        if "HALIDE_INCLUDE" in os.environ:
            path = os.path.join(os.environ["HALIDE_INCLUDE"], name)
            if os.path.exists(path):
                return path
        if "HALIDE_LIB" in os.environ:
            path = os.path.abspath(
                os.path.join(os.environ["HALIDE_LIB"], f"../include/{name}")
            )
            if os.path.exists(path):
                return path
        errmsg = (
            f"Can't find {name}, set env HALIDE_INCLUDE to the directory containing it"
        )
        return HalideCodeCache._search_for_file(f"../include/{name}", errmsg)

    @classmethod
    def generate_halide_async(
        cls, meta: HalideMeta, source_code: str, submit_fn: Any = None
    ) -> Callable[[], Any]:
        dirpath = Path(
            get_path(
                code_hash(
                    source_code,
                    extra=repr((cls.config_hash(), meta)),
                ),
                "halide",
            )[2]
        )
        os.makedirs(dirpath, exist_ok=True)
        wait_for_compile = None
        genfile = str(dirpath / "generate_kernel.py")
        libfile = str(dirpath / "halide_kernel.a")
        headerfile = str(dirpath / "halide_kernel.h")
        donefile = str(dirpath / "done")
        lockfile = str(dirpath / "lock")
        need_compile = not os.path.exists(donefile)
        jobs: list[Any] = []
        if need_compile:
            write_atomic(genfile, source_code)
            cmd = [
                sys.executable,
                genfile,
                "-g",
                "kernel",
                "-o",
                f"{dirpath}",
                "-f",
                "halide_kernel",
                "-e",
                "static_library,h,schedule",
            ]
            if meta.scheduler:
                cmd.extend(["-p", cls.find_libautoschedule(meta.scheduler)])
            cmd.extend(meta.args())
            jobs.append(functools.partial(subprocess.check_call, cmd))

        binding_types = [
            arg.bindings_type() for arg in meta.argtypes if arg.alias_of is None
        ]
        if meta.is_cuda():
            binding_types.append("uintptr_t")  # stream
        bindings_future = cls.load_pybinding_async(
            binding_types,
            cls._codegen_glue(meta, headerfile),
            extra_flags=(libfile, cls.build_standalone_runtime()),
            submit_fn=jobs.append if need_compile else None,
            device_type="cuda" if meta.is_cuda() else "cpu",
        )

        if need_compile:
            jobs.append(functools.partial(touch, donefile))
            task = functools.partial(_worker_task_halide, lockfile, jobs)
            if submit_fn:
                wait_for_compile = submit_fn(task).result
            else:
                task()

        def load() -> Callable[[], Any]:
            if wait_for_compile:
                wait_for_compile()
            return bindings_future()

        return load

    @classmethod
    def generate_halide(cls, *args: Any, **kwargs: Any) -> Callable[[], Any]:
        return cls.generate_halide_async(*args, **kwargs)()

    @classmethod
    def build_standalone_runtime(cls) -> str:
        if cls._standalone_runtime_path and os.path.exists(
            cls._standalone_runtime_path
        ):
            return cls._standalone_runtime_path
        device_type = "cuda" if torch.cuda.is_available() else "cpu"
        libname = "libStandaloneHalideRuntime.so"
        target = "host-cuda" if device_type == "cuda" else "host"
        if cls._standalone_runtime_path:
            if os.path.exists(cls._standalone_runtime_path):
                raise AssertionError(
                    f"Standalone runtime path already exists: {cls._standalone_runtime_path}"
                )
            # We hit this case in unittests when we run with fresh_cache()
            # Generating a fresh runtime over and over causes errors because we initialize
            # cuda hundreds of times in the same process and run out of file descriptors.
            # Workaround by jail breaking the current fresh_cache().
            base = default_cache_dir()
        else:
            base = cache_dir()
        dirpath = Path(base) / f"halide-runtime-{target}-{cls.config_hash()}"
        os.makedirs(dirpath, exist_ok=True)
        done_file = str(dirpath / "done")
        lock_file = str(dirpath / "lock")
        hook_file = str(dirpath / "hooks.cpp")
        a_file = str(dirpath / "standalone_halide_runtime.a")
        so_file = str(dirpath / libname)
        if not os.path.exists(done_file):
            import halide as hl  # type: ignore[import-untyped,import-not-found]

            from torch.utils._filelock import FileLock

            with FileLock(lock_file, LOCK_TIMEOUT):
                if not os.path.exists(done_file):
                    with open(hook_file, "w") as f:
                        if device_type == "cuda":
                            f.write(
                                cls.standalone_runtime_cuda_init.format(
                                    cls.find_header("HalideRuntimeCuda.h")
                                )
                            )
                    hl.compile_standalone_runtime(a_file, hl.Target(target))

                    name, output_dir = get_name_and_dir_from_output_file_path(so_file)
                    halide_cmd_gen = CppBuilder(
                        name=name,
                        sources=[hook_file, a_file],
                        output_dir=output_dir,
                        BuildOption=CppTorchDeviceOptions(
                            device_type=device_type,
                        ),
                    )

                    subprocess.check_call(
                        shlex.split(halide_cmd_gen.get_command_line())
                    )
                    touch(done_file)
        if not os.path.exists(so_file):
            raise AssertionError(f"Halide runtime .so not found at {so_file}")
        cls._standalone_runtime_path = so_file
        return so_file

    @classmethod
    def _get_uncompiled_header(cls, device: str) -> str | None:
        """Header precompiling is currently disabled for halide."""
        return None


def _worker_task_halide(lockfile: str, jobs: list[partial[Any]]) -> None:
    from torch.utils._filelock import FileLock

    try:
        with FileLock(lockfile, LOCK_TIMEOUT):
            for job in jobs:
                job()
    except subprocess.SubprocessError as e:
        if os.environ.get("HALIDE_REPRO") == "1":
            cmd: list[Any]
            python, script, *cmd = getattr(e, "cmd", ("", "", ""))
            if os.path.basename(python).startswith("python"):
                code = Path(script).read_text()
                main = "    hl.main()"
                if code.count(main) != 1:
                    raise AssertionError(
                        f"Expected exactly 1 occurrence of {main!r} in code, "
                        f"found {code.count(main)}"
                    ) from e

                class Out:
                    def __repr__(self) -> str:
                        return "out"

                ci = cmd.index("-o")
                if not isinstance(ci, int):
                    raise AssertionError(
                        f"Expected int index from cmd.index, got {type(ci)}"
                    ) from e
                # pyrefly: ignore [unsupported-operation]
                cmd[ci + 1] = Out()
                repl = textwrap.indent(
                    textwrap.dedent(
                        f"""\
                        import sys, tempfile
                        with tempfile.TemporaryDirectory() as out:
                            sys.argv = {["repro.py", *cmd]!r}
                            hl.main()
                        """
                    ),
                    "    ",
                )
                code = code.replace(main, repl)
                with open("repro.py", "w") as fd:
                    fd.write(code.lstrip())
                raise RuntimeError(f"wrote repro.py: {e}") from e
        raise


def touch(filename: str) -> None:
    with open(filename, "a"):
        pass


def exec_from_cache_file(code: str, name: str) -> dict[str, Any]:
    """Exec ``code`` as module ``name`` from a file in the cache dir, which a
    module-level Triton kernel needs: @triton.jit reads its source back from it."""
    # write() keeps a file already at its path, so key on the exact text (not the
    # stripped default) and apart from PyCodeCache's modules, which may be hand-edited:
    # the file the kernels read their lines from must hold exactly the code being run.
    _, path = write(code, "py", key=get_hash(code, "exec_from_cache_file"))
    namespace: dict[str, Any] = {"__name__": name, "__file__": path}
    exec(compile(code, path, "exec"), namespace)
    return namespace


@clear_on_fresh_cache
class PyCodeCache:
    """Caches generated Python modules and their source mappings."""

    # Track the loaded modules so we can remove the on-disk artifacts when
    # clearing the cache. Note also that we may load the same path more
    # than once, but attach different attributes, i.e., due to different
    # constant values.
    modules: list[ModuleType] = []

    # Modules loaded without extra attributes are stored here, those do not
    # need to be re-loaded.
    modules_no_attr: dict[str, ModuleType] = {}

    linemaps: dict[str, list[tuple[Any, ...]]] = {}

    @classmethod
    def write(cls, source_code: str, extra: str = "") -> tuple[str, str]:
        return write(source_code, "py", extra=extra)

    @classmethod
    def load(
        cls,
        source_code: str,
        extra: str = "",
        *,
        set_sys_modules: bool | None = None,
    ) -> ModuleType:
        key, path = write(source_code, "py", extra=extra)
        return cls.load_by_key_path(key, path, set_sys_modules=set_sys_modules)

    @classmethod
    def load_by_key_path(
        cls,
        key: str,
        path: str,
        linemap: list[tuple[int, str]] | None = None,
        attrs: dict[str, Any] | None = None,
        *,
        set_sys_modules: bool | None = None,
        kernel_sources: dict[str, tuple[str, str, bool]] | None = None,
    ) -> ModuleType:
        """kernel_sources maps each module-level Triton kernel def to the (name, source,
        compile_on_first_launch) AsyncCompile builds it from, so the module binds the
        kernels AsyncCompile.triton returns, which the worker pool compiled (see
        compiled_kernels_for_load)."""
        if linemap is None:
            linemap = []

        in_toplevel = in_toplevel_process()
        set_sys_modules = in_toplevel if set_sys_modules is None else set_sys_modules

        # we only cache when attrs is None
        if attrs is None and path in cls.modules_no_attr:
            mod = cls.modules_no_attr[path]
            if set_sys_modules:
                sys.modules.setdefault(mod.__name__, mod)
            return mod

        if kernel_sources:
            mod = _load_with_compiled_kernels(
                key, path, set_sys_modules, kernel_sources
            )
        else:
            mod = _reload_python_module(key, path, set_sys_modules=set_sys_modules)

        # unzip into separate lines/nodes lists
        if set_sys_modules:
            cls.linemaps[path] = list(zip(*linemap))

        if attrs is not None:
            for k, v in attrs.items():
                setattr(mod, k, v)

        if in_toplevel:
            # we only cache when attrs is None
            if attrs is None:
                cls.modules_no_attr[path] = mod

            cls.modules.append(mod)
        return mod

    @classmethod
    def cache_clear(cls, purge: bool = False) -> None:
        """
        Clear the in-memory module cache. If purge=True, also delete all the
        corresponding on-disk source files.
        """
        if purge:
            for mod in cls.modules:
                try:
                    if not mod.__file__:
                        raise AssertionError(f"Module {mod} has no __file__ attribute")
                    os.remove(mod.__file__)
                except FileNotFoundError:
                    pass
        cls.modules.clear()
        cls.modules_no_attr.clear()

    @classmethod
    @functools.cache
    def stack_frames_for_code(
        cls, path: str, lineno: int
    ) -> list[dict[str, Any]] | None:
        if path not in cls.linemaps:
            return None
        if len(cls.linemaps[path]) == 0:
            return None
        # [(starting_line, <fx node>), ...]
        lines, nodes = cls.linemaps[path]
        p = bisect_right(lines, lineno)
        if p == 0:
            return None
        entry = nodes[p - 1]
        if not entry:
            return None

        def parse_stack_trace(stack_trace: str) -> list[dict[str, Any]]:
            # ideally fx stores stack traces as data rather than a string
            # but this is not along a performance critical path
            regex = r'File "(.+)", line (\d+), in (.+)\n'
            matches = re.findall(regex, stack_trace)
            return [
                {"filename": f, "line": int(l), "name": n}
                for f, l, n in reversed(matches)
            ]

        return parse_stack_trace(entry)


def _load_with_compiled_kernels(
    key: str,
    path: str,
    set_sys_modules: bool,
    kernel_sources: dict[str, tuple[str, str, bool]],
) -> ModuleType:
    from torch._inductor.async_compile import AsyncCompile
    from torch._inductor.runtime.triton_heuristics import compiled_kernels_for_load

    async_compile = AsyncCompile()

    # An entry saved before compile_on_first_launch was added has only two fields,
    # and its kernel compiles here, as it did then.
    def compile_kernel(
        subs_name: str, source: str, compile_on_first_launch: bool = False
    ) -> Any:
        # Compiling serially loads the kernel's own module in this process, and its
        # decorator must build the kernel rather than ask for it again.
        token = compiled_kernels_for_load.set(None)
        try:
            if compile_on_first_launch:
                return async_compile.triton(
                    subs_name, source, compile_on_first_launch=True
                )
            return async_compile.triton(subs_name, source)
        finally:
            compiled_kernels_for_load.reset(token)

    token = compiled_kernels_for_load.set(
        {
            name: functools.partial(compile_kernel, *entry)
            for name, entry in kernel_sources.items()
        }
    )
    try:
        mod = _reload_python_module(key, path, set_sys_modules=set_sys_modules)
    finally:
        compiled_kernels_for_load.reset(token)
    # The module's own wait, if it has one, has already resolved these.
    scope = {name: getattr(mod, name) for name in kernel_sources}
    async_compile.wait(scope)
    for name, kernel in scope.items():
        setattr(mod, name, kernel)
    return mod


def _load_triton_kernel_from_source(
    kernel_name: str, source_code: str
) -> CachingAutotuner:
    return getattr(PyCodeCache.load(source_code), kernel_name)


@torch_key_cache
def cutlass_key() -> bytes:
    """
    Compute a key representing the state of the CUTLASS library.

    Note: OSS and fbcode will have different keys.
    """
    if config.is_fbcode():
        with (
            importlib.resources.path(
                "cutlass_library", "src_hash.txt"
            ) as resource_path,
            open(resource_path) as resource_file,
        ):
            return resource_file.read().encode()

    combined_hash = hashlib.sha256()
    build_code_hash([config.cutlass.cutlass_dir], "", combined_hash)
    return combined_hash.digest()


class DLLWrapper:
    """A wrapper for a dynamic library."""

    def __init__(
        self,
        lib_path: str,
    ) -> None:
        self.lib_path = lib_path
        self.is_open = False
        self.open()

    def open(self) -> None:
        if not self.is_open:
            self.DLL = cdll.LoadLibrary(self.lib_path)
            self.is_open = True

    def close(self) -> None:
        if self.is_open:
            self._dlclose()
            self.is_open = False

    def _dlclose(self) -> None:
        f_dlclose = None
        # During Python interpreter shutdown, importing modules or calling
        # dlclose is unsafe. Silently skip cleanup in that case.
        try:
            import sys

            if sys.is_finalizing():
                return
        except Exception:
            # import machinery may already be torn down
            return
        # Before ROCm 10.3, rocprofiler-sdk keeps a pointer to the last HIP fat
        # binary it saw and rereads it on every later code object load, so
        # unloading a HIP library leaves it dangling and the next load can
        # segfault (ROCm/rocm-systems#13668).
        if torch.version.hip and not _rocm_version_at_least(10, 3):
            return
        if is_linux():
            syms = CDLL(None)
            if not hasattr(syms, "dlclose"):
                # Apline Linux
                syms = CDLL("libc.so")

            if hasattr(syms, "dlclose"):
                f_dlclose = syms.dlclose
        elif is_windows():
            import ctypes

            kernel32 = ctypes.CDLL("kernel32", use_last_error=True)

            f_dlclose = kernel32.FreeLibrary
        else:
            raise NotImplementedError("Unsupported env, failed to do dlclose!")

        if f_dlclose is not None:
            if is_linux():
                f_dlclose.argtypes = [c_void_p]
                f_dlclose(self.DLL._handle)
            elif is_windows():
                import ctypes
                from ctypes import wintypes

                f_dlclose.argtypes = [wintypes.HMODULE]
                f_dlclose(self.DLL._handle)
        else:
            log.warning(
                "dll unloading function was not found, library may not be unloaded properly!"
            )

    def __getattr__(self, name: str) -> Callable[..., None]:
        if not self.is_open:
            raise RuntimeError(f"Cannot use closed DLL library: {self.lib_path}")

        method = getattr(self.DLL, name)

        def _wrapped_func(*args: Any) -> None:
            err = method(*args)
            if err:
                raise RuntimeError(f"Error in function: {method.__name__}")

        return _wrapped_func

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


@lru_cache
def binary_error_path(output_path: str) -> str:
    """
    standard format for the error path
    """
    return output_path + ".error"


class CUTLASSCodeCache:
    """
    A cache for managing the compilation and loading source code specifically for CUTLASS.
    This class handles writing source code to files, compiling them into shared objects, and caching
    the results to avoid redundant compilations. It also manages error handling and logging for the
    compilation process.
    """

    @dataclasses.dataclass
    class CacheEntry:
        input_path: str
        output_path: str
        error_json: str | None = None

    cache: dict[str, CacheEntry] = {}
    aot_kernels_o: list[str] = []

    _SOURCE_CODE_SUFFIX: str = ""
    _BACKEND: str = ""
    _COMPILE_ERROR: type[exc.CppCompileError] = exc.CUDACompileError

    @classmethod
    def cache_clear(cls) -> None:
        cls.cache.clear()
        cls.aot_kernels_o.clear()
        cls.write.cache_clear()

    @staticmethod
    @lru_cache(maxsize=4)
    def get_kernel_binary_remote_cache(
        caching_enabled: bool, caching_available: bool
    ) -> Any | None:
        """
        Get or create the class instance of the CUTLASSKernelBinaryRemoteCache.

        Args:
            caching_enabled: Whether binary remote caching is enabled
            caching_available: Whether we're in fbcode environment

        Returns:
            CUTLASSKernelBinaryRemoteCache: The class instance of the kernel binary remote cache
        """
        if not caching_enabled:
            log.debug("CUTLASSKernelBinaryRemoteCache not requested, skipping")
            return None
        if not caching_available:
            return None

        try:
            from torch._inductor.fb.kernel_binary_remote_cache import (
                CUTLASSKernelBinaryRemoteCache,
            )

            return CUTLASSKernelBinaryRemoteCache()
        except ImportError:
            log.debug(
                "CUTLASSKernelBinaryRemoteCache not available, remote caching disabled"
            )
            return None

    @classmethod
    def _use_re_build(cls) -> bool:
        raise NotImplementedError

    @classmethod
    def _compile_command(
        cls,
        src_files: list[str],
        dst_file: str,
        dst_file_ext: str,
        extra_args: list[str] | None = None,
    ) -> str:
        raise NotImplementedError

    @classmethod
    def _source_code_extra(cls) -> str:
        raise NotImplementedError

    @classmethod
    @lru_cache(None)
    def write(cls, source_code: str, dst_file_ext: str) -> tuple[str, str]:
        """
        Writes source code into a file with dst_file_ext as the file extension.
        Returns the hash key of source code, and the path to the file.
        """

        if config.cutlass.cutlass_hash_with_compile_cmd:
            compile_command = repr(
                cls._compile_command(["dummy_input"], "dummy_output", dst_file_ext)
            )
            extra = compile_command
        else:
            extra = cls._source_code_extra()

        key, input_path = write(source_code, cls._SOURCE_CODE_SUFFIX, extra=extra)
        return key, input_path

    @classmethod
    def compile(
        cls, source_code: str, dst_file_ext: str, extra_args: list[str] | None = None
    ) -> tuple[str, str, str]:
        """
        Compiles CUDA source_code into a file with dst_file_ext extension.
        If dst_file_ext is "so", first compiles to ".o" and then links to ".so".
        Returns a tuple of dst_file_path, hash_key, source_code_path
        """
        if dst_file_ext == "so":
            # Two-step compilation: first compile to .o, then link to .so
            obj_path, _, _ = cls.compile(source_code, "o", extra_args)
            key, input_path = cls.write(source_code, dst_file_ext)
            src_files, operation_name = [obj_path], "Linking"
        else:
            # Regular compilation for non-.so files
            key, input_path = cls.write(source_code, dst_file_ext)
            src_files, operation_name = [input_path], "Compilation"

        key_with_ext = key + dst_file_ext
        if key_with_ext not in cls.cache:
            from torch.utils._filelock import FileLock

            lock_dir = get_lock_dir()
            lock = FileLock(os.path.join(lock_dir, key + ".lock"), timeout=LOCK_TIMEOUT)
            with lock:
                output_path = input_path[: -len(cls._SOURCE_CODE_SUFFIX)] + dst_file_ext
                error_path = binary_error_path(output_path)
                binary_remote_cache = cls.get_kernel_binary_remote_cache(
                    caching_enabled=config.cutlass.use_binary_remote_cache
                    and not config.force_disable_caches,
                    caching_available=config.is_fbcode(),
                )
                if binary_remote_cache is not None:
                    # The remote cache implementation will only download if the file does
                    # not already exist locally
                    binary_remote_cache.get(output_path, error_path)

                if os.path.exists(error_path):
                    with open(error_path, encoding="utf-8") as fh:
                        error_json = fh.read()
                    cmd_parts, error_output = json.loads(error_json)
                    if (
                        binary_remote_cache is not None
                        and config.cutlass.upload_to_binary_remote_cache
                    ):
                        # This ensures that a local error is uploaded to the remote cache,
                        # as we make no assumptions about the remote cache having the same
                        # information as the local cache
                        binary_remote_cache.put(
                            error_path, config.cutlass.binary_remote_cache_force_write
                        )
                    cls.cache[key_with_ext] = cls.CacheEntry(
                        input_path, output_path, error_json
                    )
                    raise cls._COMPILE_ERROR(cmd_parts, error_output)
                if not os.path.exists(output_path):
                    cmd = cls._compile_command(
                        src_files, output_path, dst_file_ext, extra_args
                    )
                    with open(input_path, "a") as f:
                        f.write("\n")
                        f.write(f"// {cls._BACKEND} {operation_name} cmd\n// {cmd}\n")
                    start_time = time()
                    log.debug("%s %s: %s", cls._BACKEND, operation_name, cmd)
                    cmd_parts = shlex.split(cmd)
                    try:
                        if cls._use_re_build():
                            from triton.fb.re_build_helper import run_build_command

                            run_build_command(
                                cmd_parts,
                                os.path.dirname(input_path),
                                os.path.basename(output_path),
                            )
                        else:
                            subprocess.check_output(
                                cmd_parts, stderr=subprocess.STDOUT, env=os.environ
                            )
                    except subprocess.CalledProcessError as error:
                        cls._record_compile_error(
                            error.output.decode("utf-8"),
                            key_with_ext,
                            cmd_parts,
                            input_path,
                            output_path,
                            binary_remote_cache,
                        )
                        raise cls._COMPILE_ERROR(cmd_parts, error.output) from error
                    except Exception as error:
                        if "COMPILE FAILED WITH" in str(error):
                            cls._record_compile_error(
                                str(error),
                                key_with_ext,
                                cmd_parts,
                                input_path,
                                output_path,
                                binary_remote_cache,
                            )
                            raise cls._COMPILE_ERROR(cmd_parts, str(error)) from error
                        raise error
                    end_time = time()
                    log_duration_msg = f"{cls._BACKEND} {operation_name} took {end_time - start_time} seconds. Command: {cmd}"
                    log.info(log_duration_msg)

                else:
                    log.debug(
                        "%s %s skipped: %s since output already exists",
                        cls._BACKEND,
                        operation_name,
                        output_path,
                    )
                # Upload to remote cache if enabled
                if (
                    binary_remote_cache is not None
                    and config.cutlass.upload_to_binary_remote_cache
                ):
                    # will log on errors, but not fail out
                    binary_remote_cache.put(
                        output_path, config.cutlass.binary_remote_cache_force_write
                    )
                cls.cache[key_with_ext] = cls.CacheEntry(input_path, output_path, None)

        cache_entry: CUTLASSCodeCache.CacheEntry = cls.cache[key_with_ext]
        if cache_entry.error_json is not None:
            # Restore cached Exception and raise it as if we had compiled
            cmd_parts, error_output = json.loads(cache_entry.error_json)
            raise cls._COMPILE_ERROR(cmd_parts, error_output.encode("utf-8"))
        return (cls.cache[key_with_ext].output_path, key, input_path)

    @classmethod
    def load(cls, source_code: str, dst_file_ext: str) -> tuple[DLLWrapper, str, str]:
        """
        Compiles source code and loads the generated .so file.
        Returns a tuple of DLLWrapper, hash_key, source_code_path
        """

        if dst_file_ext != "so":
            raise RuntimeError(
                f"Only support loading a .so file for now. "
                f"Requested file extension: {dst_file_ext}. Source code: {source_code}"
            )
        dst_file_path, hash_key, source_code_path = cls.compile(
            source_code, dst_file_ext
        )
        return (DLLWrapper(dst_file_path), hash_key, source_code_path)

    @classmethod
    def _record_compile_error(
        cls,
        error_str: str,
        key_with_ext: str,
        cmd_parts: list[str],
        input_path: str,
        output_path: str,
        # Any here, as the import and type will only work in fbcode
        # TODO: Make the typing hint strong here
        binary_remote_cache: Any = None,
    ) -> None:
        error_json = json.dumps([cmd_parts, error_str])
        cls.cache[key_with_ext] = cls.CacheEntry(input_path, output_path, error_json)
        error_path = binary_error_path(output_path)
        with open(error_path, "w", encoding="utf-8") as fh:
            fh.write(error_json)

        # Upload to remote cache directly from memory if enabled
        if (
            binary_remote_cache is not None
            and config.cutlass.upload_to_binary_remote_cache
        ):
            binary_remote_cache.put(
                error_path, config.cutlass.binary_remote_cache_force_write
            )


@clear_on_fresh_cache
class CUDACodeCache(CUTLASSCodeCache):
    _SOURCE_CODE_SUFFIX = "cu"
    _BACKEND = "CUDA"

    @classmethod
    def _use_re_build(cls) -> bool:
        return cuda_compile_utils.use_re_build()

    @classmethod
    def _compile_command(
        cls,
        src_files: list[str],
        dst_file: str,
        dst_file_ext: str,
        extra_args: list[str] | None = None,
    ) -> str:
        return cuda_compile_utils.cuda_compile_command(
            src_files, dst_file, dst_file_ext, extra_args=extra_args
        )

    @classmethod
    def _source_code_extra(cls) -> str:
        extra = repr(
            [
                # nvcc and cuda hash
                cuda_compile_utils._cuda_compiler(),
                # cutlass flags and gcc hash
                cuda_compile_utils._nvcc_compiler_options(),
                # flags
                cuda_compile_utils._nvcc_host_compiler_options(),
                # cutlass key
                cutlass_key(),
                # hack to deal with AOTI .o compilation
            ]
        )
        return extra


from torch._inductor.codegen.xpu import compile_utils as xpu_compile_utils


@clear_on_fresh_cache
class XPUCodeCache(CUTLASSCodeCache):
    _SOURCE_CODE_SUFFIX = "cpp"
    _BACKEND = "XPU"
    _COMPILE_ERROR: type[exc.CppCompileError] = exc.XPUCompileError
    dll_cache: dict[str, DLLWrapper] = {}

    @classmethod
    def cache_clear(cls) -> None:
        super().cache_clear()
        cls.dll_cache.clear()

    @classmethod
    def _use_re_build(cls) -> bool:
        return False

    @classmethod
    def _compile_command(
        cls,
        src_files: list[str],
        dst_file: str,
        dst_file_ext: str,
        extra_args: list[str] | None = None,
    ) -> str:
        return xpu_compile_utils.xpu_compile_command(
            src_files, dst_file, dst_file_ext, extra_args=extra_args
        )

    @classmethod
    def _source_code_extra(cls) -> str:
        extra = repr(
            [
                xpu_compile_utils._sycl_compiler(),
                xpu_compile_utils._sycl_compiler_options(),
                cutlass_key(),
            ]
        )
        return extra

    @classmethod
    def load(cls, source_code: str, dst_file_ext: str) -> tuple[DLLWrapper, str, str]:
        """
        Compiles source code and loads the generated .so file.
        Returns a tuple of DLLWrapper, hash_key, source_code_path
        """

        if dst_file_ext != "so":
            raise RuntimeError(
                f"Only support loading a .so file for now. "
                f"Requested file extension: {dst_file_ext}. Source code: {source_code}"
            )
        dst_file_path, hash_key, source_code_path = cls.compile(
            source_code, dst_file_ext
        )
        if dst_file_path not in cls.dll_cache:
            cls.dll_cache[dst_file_path] = DLLWrapper(dst_file_path)

        return (cls.dll_cache[dst_file_path], hash_key, source_code_path)


@clear_on_fresh_cache
class ROCmCodeCache:
    """
    A cache for managing the compilation and loading source code specifically for ROCm.
    This class handles writing source code to files, compiling them into shared objects, and caching
    the results to avoid redundant compilations.
    """

    @dataclasses.dataclass
    class CacheEntry:
        input_path: str
        output_path: str

    cache: dict[str, CacheEntry] = {}
    aot_kernels_o: list[str] = []
    _SOURCE_CODE_SUFFIX = "cpp"
    _logged_compiler_version = False

    @staticmethod
    def cache_clear() -> None:
        ROCmCodeCache.cache.clear()
        ROCmCodeCache.aot_kernels_o.clear()

    @classmethod
    def write(cls, source_code: str, dst_file_ext: str) -> tuple[str, str]:
        """
        Writes source code into a file with dst_file_ext as the file extension.
        Returns the hash key of source code, and the path to the file.
        """

        cuda_command = repr(
            rocm_compile_command(["dummy_input"], "dummy_output", dst_file_ext)
        )
        key, input_path = write(
            source_code, cls._SOURCE_CODE_SUFFIX, extra=cuda_command
        )
        return key, input_path

    @classmethod
    def compile(
        cls, source_code: str, dst_file_ext: str, extra_args: list[str] | None = None
    ) -> tuple[str, str, str]:
        """
        Compiles source_code into a file with dst_file_ext extension,
        using the compile command specific for the ROCm platform.
        Returns a tuple of dst_file_path, hash_key, source_code_path
        """
        if not cls._logged_compiler_version:
            cls._logged_compiler_version = True
            log.debug(get_compiler_version_info(str(rocm_compiler())))

        key, input_path = cls.write(source_code, dst_file_ext)
        if key not in cls.cache:
            from torch.utils._filelock import FileLock

            lock_dir = get_lock_dir()
            lock = FileLock(os.path.join(lock_dir, key + ".lock"), timeout=LOCK_TIMEOUT)
            with lock:
                output_path = input_path[: -len(cls._SOURCE_CODE_SUFFIX)] + dst_file_ext
                if not os.path.exists(output_path):
                    cmd = rocm_compile_command(
                        [input_path], output_path, dst_file_ext, extra_args
                    )
                    start_time = time()
                    cmd_parts = cmd.split(" ")
                    try:
                        output = subprocess.check_output(
                            cmd_parts,
                            stderr=subprocess.STDOUT,
                            text=True,
                            env=os.environ,
                        )
                        log.debug("Compilation output: %s", output)
                    except subprocess.CalledProcessError as error:
                        raise exc.CUDACompileError(cmd_parts, error.output) from error
                    end_time = time()
                    log_duration_msg = f"Compilation took {end_time - start_time} seconds. Compile command: {cmd}"
                    log.info(log_duration_msg)
                else:
                    log.debug(
                        "Skip compiling %s: output %s already exists",
                        input_path,
                        output_path,
                    )
                cls.cache[key] = ROCmCodeCache.CacheEntry(input_path, output_path)

        return (cls.cache[key].output_path, key, input_path)

    @classmethod
    def load(cls, source_code: str, dst_file_ext: str) -> tuple[DLLWrapper, str, str]:
        """
        Compiles source code and loads the generated .so file.
        Returns a tuple of DLLWrapper, hash_key, source_code_path
        """

        if dst_file_ext != "so":
            raise RuntimeError(
                f"Only support loading a .so file for now. "
                f"Requested file extension: {dst_file_ext}. Source code: {source_code}"
            )
        dst_file_path, hash_key, source_code_path = cls.compile(
            source_code, dst_file_ext
        )
        return (DLLWrapper(dst_file_path), hash_key, source_code_path)


class CodeCacheFuture:
    def result(self, timeout: float | None = None) -> Callable[..., Any]:
        raise NotImplementedError


class LambdaFuture(CodeCacheFuture):
    def __init__(
        self, result_fn: Callable[..., Any], future: Future[Any] | None = None
    ) -> None:
        self.result_fn = result_fn
        self.future = future

    def result(self, timeout: float | None = None) -> Callable[..., Any]:
        if timeout is not None and self.future is not None:
            # Wait on the underlying cross-process future; result_fn owns any failure from it.
            _, not_done = futures_wait((self.future,), timeout=timeout)
            if not_done:
                raise FuturesTimeoutError
        return self.result_fn()


class StaticAutotunerFuture(CodeCacheFuture):
    """
    A statically launchable CachingAutotuner, loaded from TritonBundler
    """

    def __init__(self, static_autotuner: CachingAutotuner) -> None:
        # Pickled version of CachingAutotuner
        self.static_autotuner = static_autotuner
        # This needs to be set in AsyncCompile.triton, in case
        # we need to reload the CachingAutotuner from its source code
        # We don't store the source code on the CachingAutotuner itself
        # since it can be very large.
        self.reload_kernel_from_src: Callable[[], Any] | None = None
        # A multi-kernel and wait() can resolve the same future; precompile it once.
        self._resolved = False

    def result(self, timeout: float | None = None) -> CachingAutotuner:
        # timeout is accepted for interface parity with other CodeCacheFuture
        # subclasses; this work is synchronous in-process and has no pending
        # future to wait on.
        if self._resolved:
            return self.static_autotuner
        if self.reload_kernel_from_src is None:
            raise AssertionError(
                "reload_kernel_from_src must be set before calling result()"
            )
        with dynamo_timed("StaticAutotunerFuture.warm_precompile"):
            self.static_autotuner.restore_after_unpickle(old_values=None)
            self.static_autotuner.recheck_autotune_cache(
                reload_kernel_from_src=self.reload_kernel_from_src
            )
            self.static_autotuner.precompile(  # type: ignore[union-attr]
                warm_cache_only=False,
                reload_kernel=self.reload_kernel_from_src,
                static_triton_bundle_key=None,  # no need to save again
            )
            self._resolved = True
            return self.static_autotuner
