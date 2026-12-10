import functools
import inspect
import os
from collections import OrderedDict
from functools import cached_property
from threading import get_ident
from typing import Any

from torch.utils._triton import get_triton_version, has_fbtriton

from ..utils import is_rocm
from .triton_compat import (
    ASTSource,
    CompiledKernel,
    knobs as triton_knobs,
    OutOfResources,
)
from .triton_helpers import get_constexprs


def _max_tmem_columns(arch: int | str | None) -> int:
    # Mirrors CompiledKernel._init_handles; Triton 3.8 added sm_107's 576 columns:
    # https://github.com/triton-lang/triton/commit/ab592f012f37f2c2ffc9ceda6c5b49b3c37c9036
    return 576 if arch == 107 and get_triton_version() >= (3, 8) else 512


@functools.lru_cache(None)
def _tma_arg_helpers():
    """Cached (make_arg, TensorDescriptor) for host-side TMA arg expansion.
    make_arg(arg, metadata) -> [CUtensorMap, *shape, *strides]."""
    from triton.backends.nvidia.driver import make_tensordesc_arg
    from triton.tools.tensor_descriptor import TensorDescriptor

    # triton 3.5.0 and earlier take (arg, metadata); 3.8.0 added a third
    # argument the nvidia backend ignores. Resolve the arity once, not per
    # launch.
    if len(inspect.signature(make_tensordesc_arg).parameters) >= 3:

        def make_arg(arg, metadata):
            return make_tensordesc_arg(arg, metadata, None)

    else:

        def make_arg(arg, metadata):
            return make_tensordesc_arg(arg, metadata)

    return make_arg, TensorDescriptor


@functools.lru_cache(None)
def _triton_allocator_var():
    from triton.runtime._allocation import _allocator

    return _allocator


# Encoded descriptors kept per descriptor position, so a dynamic size that
# alternates between a few values does not re-encode on every launch.
_HOST_TMA_CACHE_ENTRIES = 4


@functools.cache
def _tensormap_replace_address_fn():
    """The driver's cuTensorMapReplaceAddress(CUtensorMap*, void*) as a ctypes
    function, or None if it is missing. Re-pointing an encoded descriptor at a
    new address takes well under a microsecond, vs about 3 us to construct and
    encode a new one. PyDLL keeps the GIL held across the short call."""
    import ctypes

    try:
        fn = ctypes.PyDLL("libcuda.so.1").cuTensorMapReplaceAddress
    except (OSError, AttributeError):
        return None
    fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    fn.restype = ctypes.c_int
    return fn


def _tensormap_offset(cls: type) -> int | None:
    """Byte offset of the CUtensorMap inside a triton PyCUtensorMap object: the
    static launcher's getTmaDescPtr rule (the 128-byte map is the trailing,
    64-byte-aligned field), or None for any other type."""
    if (
        cls.__name__ != "PyCUtensorMap"
        or cls.__module__ != "triton.backends.nvidia"
        or cls.__basicsize__ < 128
        or (cls.__basicsize__ - 128) % 64
    ):
        return None
    return cls.__basicsize__ - 128


def _native_tma_cache():
    """(new, lookup, insert) of the C++ static launcher's host-side TMA
    descriptor cache, or None if this build doesn't have it."""
    try:
        from torch._C import _StaticCudaLauncher
    except ImportError:
        return None
    lookup = getattr(_StaticCudaLauncher, "_tma_cache_lookup", None)
    if lookup is None:
        return None
    return (
        _StaticCudaLauncher._tma_cache_new,
        lookup,
        _StaticCudaLauncher._tma_cache_insert,
    )


def make_host_tma_expander():
    """Bind the TMA arg helpers once, so the launcher does not resolve them per call.

    Returns expand_host_tma_descriptor, which builds the expanded kernel params
    ([CUtensorMap, *shape, *strides]) for one descriptor and caches them per
    descriptor position.

    On a cache hit (same base address, shape and strides, among the last
    _HOST_TMA_CACHE_ENTRIES seen at that position) it returns the
    previously-encoded CUtensorMap, skipping both the TensorDescriptor
    construction/validation and cuTensorMapEncodeTiled. The descriptor only
    encodes addressing (not buffer contents), so reuse is safe whenever the
    address/shape/strides match; shape and strides can change between launches
    when they are dynamic sizes read at launch.

    On a miss with a full cache, the least recently used entry, if it has the
    same shape and strides, is re-pointed at the new address in place with
    cuTensorMapReplaceAddress instead of being evicted and re-encoded, so
    buffers that rotate through more addresses than the cache holds (one
    compiled region called on many layers' weights) stay cheap. The block
    shape and descriptor metadata are fixed per position. Each thread has its
    own entries, and a launch copies the CUtensorMap into its kernel params
    before the thread expands its next launch, so no descriptor is changed
    between its expansion and its launch.

    `tensor` must already be TMA-aligned; the launcher calls _host_tma_aligned
    and keeps the (possibly cloned) result alive across the launch, since the
    CUtensorMap stores only a raw device address. `cacheable` is False when that
    call cloned, because the clone is transient.
    """
    make_tensordesc_arg, TensorDescriptor = _tma_arg_helpers()
    native = _native_tma_cache()
    if native is not None:
        new_cache, lookup, insert = native

        def expand_native(cache, pos, tensor, cacheable, shape, strides, block, meta):
            if cacheable:
                thread_cache = cache.get(get_ident())
                if thread_cache is None:
                    thread_cache = cache[get_ident()] = {}
                entries = thread_cache.get(pos)
                if entries is None:
                    entries = thread_cache[pos] = new_cache(_HOST_TMA_CACHE_ENTRIES)
                address = tensor.data_ptr()
                expanded = lookup(entries, address, shape, strides)
                if expanded is not None:
                    return expanded
            desc = TensorDescriptor(tensor, shape, strides, block)
            expanded = tuple(make_tensordesc_arg(desc, meta))
            if cacheable:
                insert(entries, address, shape, strides, expanded)
            return expanded

        return expand_native

    replace_address = _tensormap_replace_address_fn()
    offsets: dict[type, int | None] = {}

    def expand_host_tma_descriptor(
        cache, pos, tensor, cacheable, shape, strides, block, meta
    ):
        address = tensor.data_ptr()
        key = (address, tuple(shape), tuple(strides))
        entries = None
        if cacheable:
            thread_cache = cache.get(get_ident())
            if thread_cache is None:
                thread_cache = cache[get_ident()] = {}
            entries = thread_cache.get(pos)
            if entries is None:
                entries = thread_cache[pos] = OrderedDict()
            expanded = entries.get(key)
            if expanded is not None:
                entries.move_to_end(key)
                return expanded
            if replace_address is not None and len(entries) >= _HOST_TMA_CACHE_ENTRIES:
                # Recycle the least recently used entry if it has this geometry
                # (always, for static shapes).
                old_key = next(iter(entries))
                if old_key[1] == key[1] and old_key[2] == key[2]:
                    expanded = entries.pop(old_key)
                    tensormap = expanded[0]
                    cls = type(tensormap)
                    offset = offsets.get(cls, -1)
                    if offset == -1:
                        offset = offsets[cls] = _tensormap_offset(cls)
                    if (
                        offset is not None
                        and replace_address(id(tensormap) + offset, address) == 0
                    ):
                        entries[key] = expanded
                        return expanded
        desc = TensorDescriptor(tensor, shape, strides, block)
        expanded = tuple(make_tensordesc_arg(desc, meta))
        if entries is not None:
            entries[key] = expanded
            if len(entries) > _HOST_TMA_CACHE_ENTRIES:
                entries.popitem(last=False)
        return expanded

    return expand_host_tma_descriptor


class StaticallyLaunchedTritonKernel:
    """
    Parses the metadata of a CompiledKernel from Triton into a structure that can
    launch the cuda kernel directly. Only works for triton kernels compiled to cubin.

    Doing this avoids C++ codegen and compilation during compile, since we can use a
    statically compiled library to launch the kernel. To avoid mallocing for the arguments,
    we have a launcher for different numbers of arguments up to a max. StaticCudaLauncher
    only supports # of arguments up until 10 for now.

    Workflow:
    Compile time:
    1. Compile a kernel with triton and get a CompiledKernel
    2. Instantiate kernel = StaticallyLaunchedTritonKernel(triton_kernel)
    3. Write to a cubin file: kernel.write_cubin_to_file(filepath)
    4. Call kernel.load_kernel() (CUDA should be initialized by this point) to load the cubin
    Runtime:
    5. Call kernel.run(grid, stream, args) to launch the kernel

    Note that after step 3, StaticallyLaunchedTritonKernel is fully pickleable/serializable.
    This allows it to be cached by FXGraphCache/TritonBundler, as well as sent from the worker
    to the parent process in inductor.

    There are two main versions of triton that we wish to support: 3.3 and 3.2. Triton makes considerable changes
    to how it handles constants in 3.3, so there's some special logic necessary to handle both versions.
    """

    @cached_property
    def C_impl(self):
        raise NotImplementedError

    supports_global_scratch = False
    # When set, `shared` is allocated statically in the kernel binary, so launches
    # request no dynamic shared memory. `shared` still holds the full allocation,
    # which load_kernel checks against the device limit.
    uses_static_lds = False

    @staticmethod
    def supports_launch_pdl(target: Any) -> bool:
        return False

    def __init__(self, kernel: CompiledKernel) -> None:
        # pyrefly: ignore [missing-attribute]
        self.name = kernel.src.fn.__name__
        # pyrefly: ignore [missing-attribute]
        self.cubin_path = kernel._cubin_path
        self.cubin_filename = os.path.basename(self.cubin_path)

        # Used by torch.compile to filter constants in older triton versions
        # pyrefly: ignore [missing-attribute]
        self.arg_names = kernel.src.fn.arg_names

        # Const exprs that are declared by the triton kernel directly
        # Used to generate the kernel launcher's def args
        # pyrefly: ignore [missing-attribute]
        self.declared_constexprs = get_constexprs(kernel.src.fn)

        # pyrefly: ignore [missing-attribute]
        self.hash = kernel.hash

        if triton_knobs is None:
            # pyrefly: ignore [missing-attribute]
            launch_enter = kernel.__class__.launch_enter_hook
            # pyrefly: ignore [missing-attribute]
            launch_exit = kernel.__class__.launch_exit_hook
        else:
            launch_enter = triton_knobs.runtime.launch_enter_hook
            launch_exit = triton_knobs.runtime.launch_exit_hook

        def hook_is_empty(hook: object) -> bool:
            if hook is None:
                return True
            if (
                triton_knobs
                and (HookChain := getattr(triton_knobs, "HookChain", None)) is not None
                and isinstance(hook, HookChain)
            ):
                # Support hooks after https://github.com/triton-lang/triton/pull/7866
                return len(hook.calls) == 0
            return False

        if not hook_is_empty(launch_enter) or not hook_is_empty(launch_exit):
            raise NotImplementedError(
                "We don't support launch enter or launch exit hooks"
            )
        # pyrefly: ignore [missing-attribute]
        self.num_warps = kernel.metadata.num_warps
        self.shared = (
            # pyrefly: ignore [missing-attribute]
            kernel.shared if hasattr(kernel, "shared") else kernel.metadata.shared
        )

        # Newer triton versions pass extra scratch parameters to the compiled kernel.
        # pyrefly: ignore [missing-attribute]
        metadata = kernel.metadata
        self.global_scratch_size = getattr(metadata, "global_scratch_size", None)
        self.global_scratch_align = getattr(metadata, "global_scratch_align", 1) or 1
        if (
            self.global_scratch_size
            and self.global_scratch_size > 0
            and not self.supports_global_scratch
        ):
            raise NotImplementedError("Global scratch not yet supported")
        self.has_global_scratch = self.global_scratch_size is not None
        # same situation for profile scratch - triton-lang/triton#7258
        self.profile_scratch_size = getattr(metadata, "profile_scratch_size", None)
        if self.profile_scratch_size and self.profile_scratch_size > 0:
            raise NotImplementedError("Profile scratch not yet supported")
        self.has_profile_scratch = self.profile_scratch_size is not None

        self.launch_pdl = getattr(metadata, "launch_pdl", False)
        if self.launch_pdl and not self.supports_launch_pdl(metadata.target):
            raise NotImplementedError("PDL launch not supported")

        self.tensordesc_meta = getattr(metadata, "tensordesc_meta", None)
        self._has_tensordesc = False
        # tensordesc<> arg names in signature order; filled by arg_ty_from_signature
        self.tensordesc_arg_names: list[str] = []
        # pyrefly: ignore [missing-attribute]
        self.arg_tys = self.arg_ty_from_signature(kernel.src)
        self.function: int | None = None  # Loaded by load_kernel(on the parent process)
        self.module: int | None = None  # Owns the HIP/CUDA module loaded for function
        # compile-on-one-rank: a device-agnostic kernel (no baked device index) can be
        # launched on more than one device within a single process. A loaded module/
        # function is bound to a single device, so when device_agnostic is set we keep
        # them per device and resolve the current device at launch time. The cubin
        # (device-agnostic) is retained so it can be loaded onto additional devices.
        # CooR's intended model uses one current device per rank/process, which
        # make_launcher loads eagerly. These dicts also support sequential reuse across
        # devices, but lazy initialization for a previously unseen device is not
        # thread-safe; callers must serialize its first use.
        self.device_agnostic: bool = False
        self.functions: dict[int, int] = {}
        self.modules: dict[int, int] = {}
        num_ctas = 1
        if hasattr(kernel, "num_ctas"):
            num_ctas = kernel.num_ctas
        elif hasattr(kernel, "metadata"):
            num_ctas = kernel.metadata.num_ctas

        if num_ctas != 1:
            raise NotImplementedError(
                "Static cuda launcher only supports num_ctas == 1"
            )

    def reload_cubin_from_raw(self, filepath: str) -> str:
        """
        If the cubin file triton generated gets deleted under us, we can
        reload it from the raw cubin file.
        """
        if not os.path.exists(filepath):
            if self.cubin_raw is None:
                raise AssertionError(
                    "cubin_raw must be set to restore a missing binary"
                )
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            with open(filepath, "wb") as f:
                f.write(self.cubin_raw)
        self.cubin_path = filepath  # pyre-ignore
        return filepath

    def _agnostic_cubin_path(self) -> str:
        # The cubin bytes are device-agnostic, so the same file loads onto any device.
        # Keep it available (the single-device path frees it after one load) and rewrite
        # from the retained raw bytes if the file was removed under us.
        if self.cubin_path is not None and os.path.exists(self.cubin_path):
            return self.cubin_path
        if self.cubin_raw is None or self.cubin_path is None:
            raise AssertionError(
                "device-agnostic kernel cannot reload its cubin for a new device"
            )
        os.makedirs(os.path.dirname(self.cubin_path), exist_ok=True)
        with open(self.cubin_path, "wb") as f:
            f.write(self.cubin_raw)
        return self.cubin_path

    def load_kernel(self, device: int) -> None:
        if self.device_agnostic:
            if device in self.functions:
                return
            (module, function, self.n_regs, self.n_spills) = self.C_impl._load_kernel(
                self._agnostic_cubin_path(), self.name, self.shared, device
            )
            self.modules[device] = module
            self.functions[device] = function
            return

        if self.function is not None:
            return

        if not hasattr(self, "cubin_path"):
            raise AssertionError("cubin_path attribute not set before load_kernel")
        if self.cubin_path is None:
            raise AssertionError("cubin_path must not be None before load_kernel")
        (self.module, self.function, self.n_regs, self.n_spills) = (
            self.C_impl._load_kernel(self.cubin_path, self.name, self.shared, device)
        )
        # Don't need the cubin path anymore now that we've loaded
        self.cubin_path = None
        self.cubin_raw = None

    def _current_device(self) -> int:
        raise NotImplementedError

    def close(self) -> None:
        # Clear Python-visible handles first so repeated cleanup is harmless even if
        # the driver reports an error while unloading.
        modules = list(self.modules.values())
        if self.module is not None:
            modules.append(self.module)
        self.module = None
        self.function = None
        self.modules = {}
        self.functions = {}
        for mod in modules:
            self.C_impl._unload_kernel(mod)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    @staticmethod
    @functools.lru_cache
    def type_mappings() -> dict[str, str]:
        return {
            "i1": "i",
            "i8": "b",
            "i16": "h",
            "i32": "i",
            "i64": "l",
            "u1": "I",
            "u8": "B",
            "u16": "H",
            "u32": "I",
            "u64": "K",
            "fp16": "e",
            "bf16": "y",
            "fp32": "f",
            "f32": "f",
            "fp64": "d",
            # TODO handle nvTmaDesc/CUtensormap
        }

    def extract_type(self, ty: str) -> str:
        """
        Takes a triton type from CompiledKernel.signature and
        converts it into a single char encoding. _StaticCudaLauncher
        will switch on this char to figure out what type the underlying
        value should be passed to the triton kernel as.
        """
        if ty[0] == "*":
            return "O"
        elif ty == "nvTmaDesc" or ty.startswith("tensordesc<"):
            raise NotImplementedError("TMA descriptor kernels are not yet supported")
        return StaticallyLaunchedTritonKernel.type_mappings()[ty]

    def _expand_tensordesc_type(self, ty: str) -> str:
        """Expand a tensordesc<dtype[shape]> signature entry into the per-arg
        type chars triton lowers it to (mirrors nvidia driver expand_signature):
        nvTmaDesc path -> CUtensorMap + shape(i32) + strides(i64); host-decomposed
        path -> base ptr + shape/strides(i64) + 2 flags + shape(i32) + strides(i64).

        This mirrors the string parse in triton's own expand_signature: the only
        thing we need is the descriptor's rank, which lives in the shape list of
        the serialized "tensordesc<dtype[d0, d1, ...]>" form. We parse that string
        here rather than importing expand_signature because that helper's argument
        signature differs across triton versions (a 2-arg (signature, meta) form
        in the fb-triton nvidia driver vs a 3-arg (signature, meta,
        descriptor_type) form as backends converge on a shared helper), so
        importing it would break across triton bumps; the serialized string
        format is stable.
        TODO: switch to triton's expand_signature once the versions converge on a
        single argument signature.
        """
        import re

        # Same regex triton's expand_signature uses. We only need the rank, so
        # the captured dtype group is unused (kept to match triton's pattern).
        match = re.match(r"tensordesc<([^\[>]*)\[([^\]]*)\]", ty)
        if match is None:
            raise NotImplementedError(f"Could not parse tensordesc type: {ty}")
        ndim = match.group(2).count(",") + 1
        meta = self.tensordesc_meta
        idx = self._tensordesc_idx
        self._tensordesc_idx += 1
        per_desc_meta = meta[idx] if meta else None
        if per_desc_meta is None:
            chars = ["O"] + ["l"] * (2 * ndim) + ["i", "i"]
        else:
            chars = ["M"]
        chars += ["i"] * ndim + ["l"] * ndim
        return "".join(chars)

    def arg_ty_from_signature(self, src: ASTSource) -> str:
        def index_key(i: Any) -> int:
            if isinstance(i, str):
                # pyrefly: ignore [missing-attribute]
                return src.fn.arg_names.index(i)
            elif isinstance(i, tuple):
                # In triton 3.3, src.fn.constants has tuples as a key
                return i[0]
            else:
                return i

        # pyrefly: ignore [missing-attribute]
        signature = {index_key(key): value for key, value in src.signature.items()}
        # Triton uses these as the main way to filter out constants passed to their cubin
        constants = [index_key(key) for key in getattr(src, "constants", dict())]
        # This value is always a superset of kernel.fn.constexprs: kernel.fn.constexprs are
        # constants declared by the triton kernel directly, whereas this list can have
        # constants that are unused by the triton kernel that triton figured out during
        # compilation.
        self.full_constexprs = constants
        # Despite requiring them to be passed in, the triton CUDA launcher
        # completely ignores the constexprs passed into it when generating code.
        # So we can ignore them here too
        params = []
        self._tensordesc_idx = 0
        self.tensordesc_arg_names = []

        for i in sorted(signature.keys()):
            ty = signature[i]
            # In newer triton versions, constants are passed in to signature with type `constexpr`
            # In older triton versions, there can be constants in src.constants that are not `constexpr` in signature
            # so we check both here
            if ty == "constexpr" or i in constants:
                pass
            elif isinstance(ty, str) and ty.startswith("tensordesc<"):
                self._has_tensordesc = True
                self.tensordesc_arg_names.append(self.arg_names[i])
                params.append(self._expand_tensordesc_type(ty))
            else:
                # pyrefly: ignore [bad-argument-type]
                params.append(self.extract_type(ty))
        return "".join(params)

    def __getstate__(self) -> dict[str, Any]:
        # Remove objects that are no longer valid for pickling
        state = self.__dict__.copy()
        state["function"] = None
        state["module"] = None
        state["functions"] = {}
        state["modules"] = {}
        # Cubin paths aren't consistent across processes, so we clear
        # and reload them.
        state["cubin_path"] = None
        return state

    def _expand_tma_args(self, args: tuple[object, ...]) -> tuple[object, ...]:
        """Fallback expansion of host-side TMA TensorDescriptor args into the
        flat kernel params (CUtensorMap + shape + strides). The static launcher
        normally pre-expands (with caching) in the generated launcher via
        expand_host_tma_descriptor, so by the time run() is reached the args are
        already expanded and this is a no-op; it only fires if a TensorDescriptor
        reaches run() directly.
        """
        make_tensordesc_arg, TensorDescriptor = _tma_arg_helpers()

        meta = self.tensordesc_meta
        out: list[object] = []
        td_idx = 0
        for arg in args:
            if isinstance(arg, TensorDescriptor):
                per_desc_meta = meta[td_idx] if meta else None
                td_idx += 1
                out.extend(make_tensordesc_arg(arg, per_desc_meta))
            else:
                out.append(arg)
        return tuple(out)

    def run(
        self,
        grid_x: int,
        grid_y: int,
        grid_z: int,
        stream: int,
        *args: *tuple[object, ...],
    ) -> None:
        """Actually run the kernel at runtime. This function is the hot codepath."""

        if self.device_agnostic:
            # The loaded function is device-bound; pick (loading on demand) the one for
            # the current device so a shared kernel launches on whatever device the
            # caller is using.
            device = self._current_device()
            function = self.functions.get(device)
            if function is None:
                self.load_kernel(device)
                function = self.functions[device]
        else:
            function = self.function

        # Assert load_kernel() has been called and args match
        if function is None:
            raise AssertionError("load_kernel() must be called before run()")

        # TODO: actually, if the args *don't* match, we probably should
        # throw an exception. But if inductor is the only one calling this
        # thing, it should always match.
        # Get rid of constants before passing to cubin launcher

        if self._has_tensordesc:
            args = self._expand_tma_args(args)

        arg_tys = self.arg_tys

        if is_rocm():
            # HIP always includes both scratch slots in the kernel ABI.
            arg_tys = arg_tys + "OO"
            args = (*args, None, None)

        else:
            if self.has_global_scratch:
                global_scratch = None
                if self.global_scratch_size:
                    allocator = _triton_allocator_var().get()
                    global_scratch = allocator(
                        # Keep grid scaling in sync with _generate_lazy_scratch and
                        # test_lazy_tma_global_scratch_scales_with_launch_grid.
                        grid_x * grid_y * grid_z * self.global_scratch_size,
                        self.global_scratch_align,
                        stream,
                    )
                arg_tys = arg_tys + "O"
                args = (*args, global_scratch)
            if self.has_profile_scratch:
                arg_tys = arg_tys + "O"
                args = (*args, None)
        # pyrefly: ignore [bad-argument-type]
        if len(args) != len(arg_tys):
            raise AssertionError(f"Expected {len(arg_tys)} args, got {len(args)}")

        # Only launchers with supports_launch_pdl take the trailing launch_pdl flag.
        launch_pdl = (True,) if self.launch_pdl else ()
        # TODO: can handle grid functions here or in C++, so
        # that we don't need the grid handler above.
        self.C_impl._launch_kernel(
            function,
            grid_x,
            grid_y,
            grid_z,
            self.num_warps,
            0 if self.uses_static_lds else self.shared,
            arg_tys,
            args,
            stream,
            *launch_pdl,
        )


class StaticallyLaunchedCudaKernel(StaticallyLaunchedTritonKernel):
    supports_global_scratch = not is_rocm()

    @staticmethod
    def supports_launch_pdl(target: Any) -> bool:
        return not is_rocm() and target.arch >= 90

    @cached_property
    def C_impl(self):
        from torch._C import _StaticCudaLauncher

        return _StaticCudaLauncher

    def __init__(self, kernel: CompiledKernel) -> None:
        self.tmem_size: int | None = None
        self.max_tmem_size = 0
        # pyrefly: ignore [missing-attribute]
        if "hsaco" in kernel.asm:
            # pyrefly: ignore [missing-attribute]
            self.cubin_raw = kernel.asm["hsaco"]
            # fbTriton 3.9 backports upstream Triton 3.10's static LDS.
            min_static_lds_version = (3, 9) if has_fbtriton() else (3, 10)
            self.uses_static_lds = get_triton_version() >= min_static_lds_version

        # pyrefly: ignore [missing-attribute]
        elif "cubin" in kernel.asm:
            # pyrefly: ignore [missing-attribute]
            self.cubin_raw = kernel.asm["cubin"]
            # pyrefly: ignore [missing-attribute]
            metadata = kernel.metadata
            self.tmem_size = getattr(metadata, "tmem_size", None)
            arch = getattr(getattr(metadata, "target", None), "arch", None)
            self.max_tmem_size = _max_tmem_columns(arch)
        else:
            raise RuntimeError(
                "Expected either 'hsaco' (ROCm) or 'cubin' (CUDA) in kernel.asm"
            )
        super().__init__(kernel)

    def load_kernel(self, device: int) -> None:
        # Match Triton's load-time check so _make_launchers can retry num_stages=1.
        if self.tmem_size is not None and self.tmem_size > self.max_tmem_size:
            raise OutOfResources(self.tmem_size, self.max_tmem_size, "tensor memory")
        super().load_kernel(device)

    def _current_device(self) -> int:
        import torch

        return torch.cuda.current_device()


class StaticallyLaunchedXpuKernel(StaticallyLaunchedTritonKernel):
    @cached_property
    def C_impl(self):
        from torch._C import _StaticXpuLauncher

        return _StaticXpuLauncher

    def __init__(self, kernel: CompiledKernel) -> None:
        # pyrefly: ignore [missing-attribute]
        self.cubin_raw = kernel.asm.get("zebin", None)
        super().__init__(kernel)

    def load_kernel(self, device: int) -> None:
        # The XPU static launcher returns a PyCapsule for the loaded SYCL kernel,
        # not a separate module/function pair like the CUDA/HIP launcher.
        if self.device_agnostic:
            if device in self.functions:
                return
            (function, self.n_regs, self.n_spills) = self.C_impl._load_kernel(
                self._agnostic_cubin_path(), self.name, self.shared, device
            )
            # XPU has no separate module handle (only the function capsule).
            self.functions[device] = function
            return

        if self.function is not None:
            return

        if not hasattr(self, "cubin_path"):
            raise AssertionError("expected cubin_path attribute to be set")
        if self.cubin_path is None:
            raise AssertionError("expected cubin_path to not be None")
        (self.function, self.n_regs, self.n_spills) = self.C_impl._load_kernel(
            self.cubin_path, self.name, self.shared, device
        )
        self.module = None
        self.cubin_path = None
        self.cubin_raw = None

    def _current_device(self) -> int:
        import torch

        return torch.xpu.current_device()

    def close(self) -> None:
        self.module = None
        # Drop the PyCapsule references so their destructors can release sycl::kernel.
        self.function = None
        self.functions = {}
        self.modules = {}


_STATIC_LAUNCHER_REGISTRY: dict[str, type[StaticallyLaunchedTritonKernel]] = {}


def register_statically_launched_kernel(
    device_type: str,
    kernel_cls: type[StaticallyLaunchedTritonKernel],
    *,
    override: bool = False,
) -> None:
    """Register a device-type specific static Triton kernel launcher.

    Backends (e.g. privateuse1 devices such as NPU) that implement a
    StaticallyLaunchedTritonKernel subclass can register it here instead of
    patching this dispatch.

    Args:
        device_type: torch.device.type string (e.g. "cuda", "hip", "xpu").
        kernel_cls: a StaticallyLaunchedTritonKernel subclass that can launch
            kernels compiled for device_type.
        override: allow overriding an existing registration.
    """
    if not isinstance(device_type, str) or not device_type:
        raise ValueError(
            "device_type must be a non-empty string matching torch.device.type"
        )
    # Guard against non-class inputs before issubclass (its native TypeError
    # message "must be a class" doesn't say whether the value is a valid class).
    if not isinstance(kernel_cls, type) or not issubclass(
        kernel_cls, StaticallyLaunchedTritonKernel
    ):
        raise TypeError(
            "kernel_cls must be a StaticallyLaunchedTritonKernel subclass, "
            "got " + str(kernel_cls)
        )
    if not override and device_type in _STATIC_LAUNCHER_REGISTRY:
        raise ValueError(
            "Static launcher for device_type '" + device_type + "' already registered"
        )
    _STATIC_LAUNCHER_REGISTRY[device_type] = kernel_cls


# Register the built-in static launchers explicitly, mirroring the
# register_benchmarker pattern in benchmarking.py.
register_statically_launched_kernel("cuda", StaticallyLaunchedCudaKernel)
register_statically_launched_kernel("hip", StaticallyLaunchedCudaKernel)
register_statically_launched_kernel("xpu", StaticallyLaunchedXpuKernel)


def statically_launched_kernel_by_device(
    kernel: CompiledKernel, device_type: str = "cuda"
) -> StaticallyLaunchedTritonKernel:
    kernel_cls = _STATIC_LAUNCHER_REGISTRY.get(device_type)
    if kernel_cls is None:
        supported = ", ".join(sorted(_STATIC_LAUNCHER_REGISTRY))
        raise NotImplementedError(
            "Device type " + device_type + " is not registered for static launcher. "
            "Registered device types: " + supported + ". Backends can register one via "
            "register_statically_launched_kernel()."
        )
    return kernel_cls(kernel)


def is_registered_static_launch_device(device_type: str) -> bool:
    """Return whether a static Triton kernel launcher is registered for device_type."""
    return device_type in _STATIC_LAUNCHER_REGISTRY
