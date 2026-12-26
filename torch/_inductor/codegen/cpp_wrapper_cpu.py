# mypy: allow-untyped-defs
from __future__ import annotations

import contextlib
import ctypes
import dataclasses
import functools
import math
import os
import sys
import textwrap
from itertools import chain, count
from typing import Any, cast, Literal, TYPE_CHECKING

import sympy

import torch
import torch._higher_order_ops.torchbind
import torch._inductor.async_compile
import torch._ops
from torch import dtype as torch_dtype
from torch._inductor.runtime.runtime_utils import dynamo_timed
from torch._utils_internal import get_file_path
from torch.fx.experimental.symbolic_shapes import ConvertIntKey, DivideByKey, SymTypes
from torch.utils._ordered_set import OrderedSet
from torch.utils._sympy.functions import CleanDiv, FloorDiv, Mod, ModularIndexing
from torch.utils._sympy.symbol import symbol_is_type, SymT

from .. import config, ir
from ..ir import ExternKernel
from ..utils import (
    _align,
    AotOnlyBuffer,
    DualIndentedBuffer,
    get_cpp_wrapper_header_device,
    make_codegen_buffer,
    normalize_name,
)
from ..virtualized import V
from .aoti_hipify_utils import maybe_hipify_code_wrapper
from .common import get_device_op_overrides, IndentedBuffer, Kernel
from .cpp_utils import (
    cexpr,
    device_to_aten,
    DEVICE_TO_INT,
    DTYPE_TO_ATEN,
    DTYPE_TO_CPP,
    LAYOUT_TO_ATEN,
)
from .wrapper import (
    _get_profiling_args,
    _rewrite_symbol_solution_for_int_codegen,
    codegen_reinterpret_view_layout_match,
    EnterKernelProfileScopeLine,
    EnterSubgraphLine,
    ExitKernelProfileScopeLine,
    ExitSubgraphLine,
    HasWriteLine,
    kernel_profile_enabled,
    PythonWrapperCodegen,
    SymbolicCallArg,
    WrapperLine,
)


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from ..graph import GraphLowering
    from ..runtime.hints import TritonMeta
    from ..runtime.triton_heuristics import InductorMeta

    # At most, the list nesting can go one layer deep.
    _OUTPUT_ARGS_TYPE = list[str | None | list[str | None]]

    from ..scheduler import BaseSchedulerNode


@dataclasses.dataclass
class DualWrapperCodeLine(WrapperLine):
    jit_code: IndentedBuffer
    aot_code: AotOnlyBuffer

    def codegen(self, code: DualIndentedBuffer) -> None:
        # In dual-wrapper replay, these route each captured snippet to the
        # matching side. If replayed on a plain IndentedBuffer, splice_jit writes
        # normally and splice_aot is a no-op, preserving the same selection.
        code.splice_jit(self.jit_code)
        code.splice_aot(self.aot_code)


# Mirror the scalar ABI of triton.backends.cpu.driver.ty_to_cpp, not tensor
# storage types (e.g., i1 uses int32_t and fp16 uses float). Qualify integer
# typedefs because a kernel parameter can shadow them in the C++ wrapper.
_TRITON_CPU_SCALAR_TY_TO_CPP: dict[str, str] = {
    "i1": "::int32_t",
    "i8": "::int8_t",
    "i16": "::int16_t",
    "i32": "::int32_t",
    "i64": "::int64_t",
    "u1": "::uint32_t",
    "u8": "::uint8_t",
    "u16": "::uint16_t",
    "u32": "::uint32_t",
    "u64": "::uint64_t",
    "fp16": "float",
    "bf16": "float",
    "fp32": "float",
    "f32": "float",
    "fp64": "double",
}


@dataclasses.dataclass
class DeferredCpuTritonCallWrapper:
    """CPU counterpart of DeferredTritonCallWrapper in cpp_wrapper_gpu.py.

    Deferred so wrapper emission can read `CpuTritonKernelCache` entries
    after the autotune block has populated them.

    NOTE: CPU doesn't actively use autotuning, but we mirror
    the GPU flow for symmetry.
    """

    wrapper_name: str
    kernel_name: str
    arg_types: list[Any]
    triton_meta: TritonMeta | None = None
    inductor_meta: dict[str, Any] | None = None

    def _get_cpp_param_type(
        self, name: str, arg_type: Any, signature: dict[str, Any] | None = None
    ) -> str:
        if isinstance(arg_type, torch_dtype):
            return f"const {name}_type_& {name}"
        # Check float signature types before sympy.Expr so unbacked float
        # symbols (e.g. `x * y.item()`, where arg_type is sympy.Symbol) stay
        # floating-point instead of being truncated to int64_t.
        sig_ty = signature.get(name) if signature else None
        if sig_ty == "fp64":
            return f"double {name}"
        if sig_ty in ("fp32", "f32", "fp16", "bf16") or arg_type is float:
            return f"float {name}"
        if issubclass(arg_type, (SymbolicCallArg, sympy.Expr, int)):
            return f"int64_t {name}"
        if arg_type is bool:
            return f"bool {name}"
        raise ValueError(
            f"Unexpected arg type {arg_type} for CPU triton wrapper arg '{name}'"
        )

    def _resolve_wrapper_args(
        self,
        info: dict[str, Any],
    ) -> tuple[list[str], list[Any], dict[str, Any]]:
        """Return (def_args, arg_types, inductor_meta) for the C++ wrapper.

        Mirrors `DeferredTritonCallWrapper.generate` in `cpp_wrapper_gpu.py`:
        `def_args` comes directly from the compiled Triton launcher so both
        user-defined and Inductor-generated CPU Triton kernels (e.g., `XBLOCK`
        config kwargs, optional `None` args, `extra_launcher_args`) match
        `self.arg_types`.
        """
        return list(info["def_args"]), list(self.arg_types), info["inductor_meta"]

    def _write_wrapper_signature(
        self,
        prefix: IndentedBuffer,
        wrapper_arg_names: list[str],
        arg_types: list[Any],
        signature: dict[str, Any],
    ) -> None:
        # `cubin_dir_` name reused from GPU so the same AOTI runtime member feeds both.
        if len(wrapper_arg_names) != len(arg_types):
            raise AssertionError(
                (
                    wrapper_arg_names,
                    arg_types,
                )
            )
        template_types = [
            f"typename {name}_type_"
            for name, arg_type in zip(wrapper_arg_names, arg_types)
            if isinstance(arg_type, torch_dtype)
        ]
        if V.graph.aot_mode:
            template_types.append("typename kernels_type_")
        if template_types:
            prefix.writeline(f"template <{', '.join(template_types)}>")

        param_lines = [
            self._get_cpp_param_type(name, arg_type, signature)
            for name, arg_type in zip(wrapper_arg_names, arg_types)
        ]
        if V.graph.aot_mode:
            param_lines.append("kernels_type_& kernels_")
        param_lines.append(
            "const std::optional<std::string>& cubin_dir_ = std::nullopt"
        )

        prefix.writeline(f"static AOTI_NOINLINE void {self.wrapper_name}(")
        with prefix.indent():
            for i, param in enumerate(param_lines):
                comma = "," if i < len(param_lines) - 1 else ""
                prefix.writeline(f"{param}{comma}")
        prefix.writeline("){")

    def _generate_grid(
        self,
        prefix: IndentedBuffer,
        inductor_meta: dict[str, Any],
        info: dict[str, Any],
        local: str,
    ) -> None:
        from ..runtime.triton_heuristics import GridExpr

        grid = GridExpr.from_meta(
            cast("InductorMeta", inductor_meta), info["config"], mode="cpp"
        )
        for line in grid.prefix:
            prefix.writeline(line)
        prefix.splice(
            f"""\
            uint32_t {local}grid_0 = static_cast<uint32_t>({grid.x_grid});
            uint32_t {local}grid_1 = static_cast<uint32_t>({grid.y_grid});
            uint32_t {local}grid_2 = static_cast<uint32_t>({grid.z_grid});
            if ({local}grid_0 == 0 || {local}grid_1 == 0 || {local}grid_2 == 0) return;
            """
        )

    def _generate_load_kernel(
        self,
        prefix: IndentedBuffer,
        kernel_so: str,
        launcher_so: str,
        kernel_symbol: str,
    ) -> None:
        # Check the per-instance `kernels_` members rather than a function-static
        # `std::once_flag`: an `AOTInductorModelContainer` with `num_runtimes > 1`
        # (such as `FbAOTInductorModel` on CPU) holds multiple `AOTInductorModel`
        # instances, each with its own `kernels_` struct, and a static `once_flag`
        # leaves every instance after the first with null function pointers.
        kernel_member = f"kernels_.{self.kernel_name}_kernel_fn"
        launcher_member = f"kernels_.{self.kernel_name}_launcher_fn"
        prefix.splice(f"""
            using namespace torch::aot_inductor;
            if ({kernel_member} == nullptr) {{
                {kernel_member} = loadCpuTritonKernel(
                    "{kernel_so}", "{kernel_symbol}", cubin_dir_);
            }}
            if ({launcher_member} == nullptr) {{
                {launcher_member} = loadCpuTritonLauncher(
                    "{launcher_so}", cubin_dir_);
            }}
            """)

    def _emit_scalar_arg_local(
        self,
        wrapper: CppWrapperCpu,
        prefix: IndentedBuffer,
        idx: int,
        name: str,
        ty: str,
        arg_type: Any,
        local: str,
    ) -> str:
        """Emit a C++ local holding the exact Triton ABI scalar for `name`."""
        cpp_ty = _TRITON_CPU_SCALAR_TY_TO_CPP.get(ty)
        local_name = f"{local}arg_{idx}"
        if isinstance(arg_type, torch_dtype):
            # 0-d CPU tensor unwrapped to a scalar in Triton's signature by
            # `should_unwrap_unspec_arg`: extract the scalar from the tensor
            # handle rather than casting the handle itself.
            item_var = f"{local}item_{idx}"
            wrapper.codegen_tensor_item(
                arg_type, name, item_var, indented_buffer=prefix
            )
            if cpp_ty is not None:
                prefix.writeline(
                    f"{cpp_ty} {local_name} = static_cast<{cpp_ty}>({item_var});"
                )
                return local_name
            return item_var
        if cpp_ty is not None:
            prefix.writeline(f"{cpp_ty} {local_name} = static_cast<{cpp_ty}>({name});")
            return local_name
        return name

    def _generate_launch(
        self,
        wrapper: CppWrapperCpu,
        prefix: IndentedBuffer,
        wrapper_arg_names: list[str],
        arg_types: list[Any],
        signature: dict[str, Any],
        local: str,
        num_cpu_threads: int = 1,
    ) -> None:
        # The launcher uses literal `args[i]` indices over the *original*
        # signature, so constexpr and omitted (`None`) slots must be padded
        # with nullptr to keep live args at the expected positions.
        kernel_member = f"kernels_.{self.kernel_name}_kernel_fn"
        launcher_member = f"kernels_.{self.kernel_name}_launcher_fn"
        arg_type_map = dict(zip(wrapper_arg_names, arg_types))

        args_array_entries: list[str] = []
        for idx, (name, ty) in enumerate(signature.items()):
            if ty == "constexpr" or name not in arg_type_map:
                args_array_entries.append("nullptr")
            elif isinstance(ty, str) and ty.startswith("*"):
                args_array_entries.append(f"{name}.data_ptr()")
            else:
                local_name = self._emit_scalar_arg_local(
                    wrapper, prefix, idx, name, ty, arg_type_map[name], local
                )
                args_array_entries.append(f"&{local_name}")
        args_arr_str = ", ".join(args_array_entries)

        prefix.splice(f"""
            void* {local}args_arr[] = {{ {args_arr_str} }};
            {launcher_member}(
                {local}grid_0,
                {local}grid_1,
                {local}grid_2,
                /*num_cpu_threads=*/{num_cpu_threads},
                {local}args_arr,
                {kernel_member});
            """)

    def _should_embed(self, info: dict[str, Any]) -> bool:
        if (
            not V.graph.aot_mode
            or V.graph.device_type != "cpu"
            or config.aot_inductor.package_cpp_only
            or config.aot_inductor.embed_kernel_binary is False
        ):
            return False
        from ..cpp_builder import can_embed_cpu_triton, get_fbcode_sleef_pic_archive

        kernel_asm = info.get("kernel_asm")
        if kernel_asm is None or not can_embed_cpu_triton():
            return False
        return "Sleef_" not in kernel_asm or get_fbcode_sleef_pic_archive() is not None

    def _collect_direct_kernel_args(
        self,
        wrapper_arg_names: list[str],
        arg_types: list[Any],
        signature: dict[str, Any],
        constant_names: list[str],
    ) -> tuple[list[str], list[tuple[str, str, str, Any]]]:
        """Return (c_param_types, direct_arg_specs) for the compiled CPU Triton symbol.

        Each direct_arg_spec is (wrapper_name, sig_type, kind, arg_type).
        """
        arg_type_map = dict(zip(wrapper_arg_names, arg_types))
        constant_set = OrderedSet(constant_names)
        c_param_types: list[str] = []
        direct_args: list[tuple[str, str, str, Any]] = []
        for name, ty in signature.items():
            if ty == "constexpr" or name in constant_set or name not in arg_type_map:
                continue
            if isinstance(ty, str) and ty.startswith("*"):
                c_param_types.append("void*")
                direct_args.append((name, ty, "ptr", arg_type_map[name]))
            else:
                cpp_ty = _TRITON_CPU_SCALAR_TY_TO_CPP.get(ty)
                if cpp_ty is None:
                    raise ValueError(
                        f"Unsupported Triton CPU scalar type '{ty}' for arg '{name}'"
                    )
                c_param_types.append(cpp_ty)
                direct_args.append((name, ty, "scalar", arg_type_map[name]))
        c_param_types.extend(["uint32_t"] * 6)
        return c_param_types, direct_args

    def _generate_direct_launch(
        self,
        wrapper: CppWrapperCpu,
        prefix: IndentedBuffer,
        unique_symbol: str,
        direct_args: list[tuple[str, str, str, Any]],
        local: str,
        num_cpu_threads: int = 1,
    ) -> None:
        prefix.writeline("(void)kernels_;")
        prefix.writeline("(void)cubin_dir_;")

        call_exprs: list[str] = []
        for idx, (name, ty, kind, arg_type) in enumerate(direct_args):
            if kind == "ptr":
                local_name = f"{local}arg_{idx}"
                prefix.writeline(f"void* {local_name} = {name}.data_ptr();")
            else:
                local_name = self._emit_scalar_arg_local(
                    wrapper, prefix, idx, name, ty, arg_type, local
                )
            call_exprs.append(local_name)

        arg_prefix = (", ".join(call_exprs) + ", ") if call_exprs else ""
        x, y, z = (f"{local}grid_{i}" for i in range(3))
        gx, gy, gz = (f"{local}g{axis}" for axis in "xyz")
        call = f"{unique_symbol}({arg_prefix}{gx}, {gy}, {gz}, {x}, {y}, {z});"
        prefix.splice(
            f"""\
            if ({x} == 1 && {y} == 1 && {z} == 1) {{
                {unique_symbol}({arg_prefix}0u, 0u, 0u, 1u, 1u, 1u);
                return;
            }}
            """
        )
        if num_cpu_threads == 1:
            prefix.splice(
                f"""\
                for (uint32_t {gz} = 0; {gz} < {z}; ++{gz}) {{
                    for (uint32_t {gy} = 0; {gy} < {y}; ++{gy}) {{
                        for (uint32_t {gx} = 0; {gx} < {x}; ++{gx}) {{
                            {call}
                        }}
                    }}
                }}
                """
            )
        else:
            total, xy = f"{local}total_grid", f"{local}grid_xy"
            gi, rem = f"{local}gi", f"{local}rem"
            prefix.splice(
                f"""\
                uint64_t {xy} = static_cast<uint64_t>({x}) * {y};
                uint64_t {total} = {xy} * {z};
                #ifdef _OPENMP
                #pragma omp parallel for schedule(static) num_threads({num_cpu_threads})
                #endif
                for (uint64_t {gi} = 0; {gi} < {total}; ++{gi}) {{
                    uint32_t {gz} = static_cast<uint32_t>({gi} / {xy});
                    uint64_t {rem} = {gi} % {xy};
                    uint32_t {gy} = static_cast<uint32_t>({rem} / {x});
                    uint32_t {gx} = static_cast<uint32_t>({rem} % {x});
                    {call}
                }}
                """
            )

    def generate(self, wrapper: CppWrapperCpu) -> None:
        """Emit a CPU Triton call wrapper using static linking or dynamic loading."""
        from torch._inductor.codecache import CpuTritonKernelCache

        info = CpuTritonKernelCache.get(self.kernel_name)
        if info is None:
            raise RuntimeError(
                f"CpuTritonKernelCache not populated for '{self.kernel_name}': "
                "the autotune block did not save this kernel. Check that "
                "config.triton.autotune_at_compile_time is True and the Triton "
                "CPU backend emits host assembly or a NativeRT launcher."
            )

        signature = info["signature"]
        num_cpu_threads = info["num_cpu_threads"]
        wrapper_arg_names, arg_types, inductor_meta = self._resolve_wrapper_args(info)

        # User kernel parameters keep their names in the wrapper. Reserve a
        # disjoint prefix for all locals, including tensor item temporaries.
        local = "triton_"
        while any(name.startswith(local) for name in wrapper_arg_names):
            local = "aoti_" + local

        prefix = wrapper.prefix
        if self._should_embed(info):
            unique_symbol = f"__aoti_cpu_triton_{self.kernel_name}"
            c_param_types, direct_args = self._collect_direct_kernel_args(
                wrapper_arg_names,
                arg_types,
                signature,
                info.get("constant_names", []),
            )
            prefix.writeline(
                f'extern "C" __attribute__((visibility("hidden"))) '
                f"void {unique_symbol}({', '.join(c_param_types)});"
            )
            self._write_wrapper_signature(
                prefix, wrapper_arg_names, arg_types, signature
            )
            with prefix.indent():
                self._generate_grid(prefix, inductor_meta, info, local)
                self._generate_direct_launch(
                    wrapper,
                    prefix,
                    unique_symbol,
                    direct_args,
                    local,
                    num_cpu_threads=num_cpu_threads,
                )
            prefix.writeline("}")
            # Kernel names are graph-local. Link the same assembly whose ABI
            # we just emitted, even if a later compile reuses the cache key.
            wrapper._embedded_cpu_triton_kernels[self.kernel_name] = (
                unique_symbol,
                info["kernel_symbol"],
                info["kernel_asm"],
            )
            return

        kernel_so_path, launcher_so_path = CpuTritonKernelCache.ensure_so_paths(
            self.kernel_name
        )
        self._write_wrapper_signature(prefix, wrapper_arg_names, arg_types, signature)
        with prefix.indent():
            self._generate_grid(prefix, inductor_meta, info, local)
            self._generate_load_kernel(
                prefix,
                kernel_so_path,
                launcher_so_path,
                info["kernel_symbol"],
            )
            self._generate_launch(
                wrapper,
                prefix,
                wrapper_arg_names,
                arg_types,
                signature,
                local,
                num_cpu_threads=num_cpu_threads,
            )
        prefix.writeline("}")

        # Register .so artifacts so the AOTI packager picks them up.
        V.graph.wrapper_code.additional_files.append(kernel_so_path)
        V.graph.wrapper_code.additional_files.append(launcher_so_path)


def _ivalue_conversion(ivalue_var: str, to_ivalue_call: str) -> list[str]:
    """The lines that turn one kernel argument into an IValue for the profiler:
    declare the handle, fill it, and hand it to an RAII guard.

    The conversion is error-checked because it leaves the handle untouched when
    it fails, and the guard would then take ownership of an indeterminate
    pointer."""
    return [
        f"C10IValueHandle {ivalue_var} = nullptr;",
        f"AOTI_TORCH_ERROR_CODE_CHECK({to_ivalue_call});",
        f"RAIIC10IValueHandle RAII_{ivalue_var}({ivalue_var});",
    ]


def _record_function_var(kernel_name: str) -> str:
    """The C++ identifier stem for a recorded kernel name."""
    return kernel_name.replace("::", "_").replace(".", "_")


def _record_function_handle_line(
    kernel_name: str, inputs_vec: str | None = None
) -> str:
    """The RAIIAtenRecordFunctionHandle declaration for one kernel call.

    Every path that records a kernel builds its declaration here, so the name a
    trace shows and the name of the handle holding it cannot drift apart
    between the paths.
    """
    inputs = f", {inputs_vec}" if inputs_vec else ""
    return (
        "RAIIAtenRecordFunctionHandle "
        f'record_{_record_function_var(kernel_name)}_("{kernel_name}", nullptr{inputs});'
    )


def _profiling_ivalue_lines(
    kernel_name: str,
    profiling_args: Sequence[str | None],
    output_handle: str | None = None,
) -> tuple[list[str], str]:
    """The IValue conversions a RecordFunction's argument metadata needs, and
    the name of the vector they are collected into.

    Recorded order is the operator's schema order, with `out` last where the
    caller records one, matching the eager trace layout. It is not the shim's
    argument order, which passes `out` first, so consumers must not zip "Input
    Dims" against the shim signature. Tensors and placeholders are numbered
    independently so a name identifies which kind of argument it holds.
    """
    lines: list[str] = []
    ivalue_names: list[str] = []
    num_inputs = 0
    num_scalars = 0

    for profiling_arg in profiling_args:
        if profiling_arg is None:
            # A non-tensor argument only has to hold its schema position, so
            # record a dummy int64.
            ivalue_var = f"tmp_{kernel_name}_scalar_{num_scalars}"
            num_scalars += 1
            to_ivalue = f"aoti_torch_int64_to_ivalue(0, &{ivalue_var})"
        else:
            ivalue_var = f"tmp_{kernel_name}_input_{num_inputs}"
            num_inputs += 1
            to_ivalue = f"aoti_torch_tensor_to_ivalue({profiling_arg}, &{ivalue_var})"
        lines.extend(_ivalue_conversion(ivalue_var, to_ivalue))
        ivalue_names.append(ivalue_var)

    if output_handle:
        ivalue_var = f"tmp_{kernel_name}_output"
        lines.extend(
            _ivalue_conversion(
                ivalue_var,
                f"aoti_torch_tensor_to_ivalue({output_handle}, &{ivalue_var})",
            )
        )
        ivalue_names.append(ivalue_var)

    inputs_vec_var = f"{kernel_name}_inputs_"
    lines.append(
        f"std::vector<C10IValueHandle> {inputs_vec_var}({{{', '.join(ivalue_names)}}});"
    )
    return lines, inputs_vec_var


class CppWrapperCpu(PythonWrapperCodegen):
    """
    Generates cpp wrapper for running on CPU and calls cpp kernels
    """

    def __init__(self):
        if not hasattr(self, "device"):
            self.device = "cpu"
        # must be initialized prior to calling super().__init__()
        self.included_devices: OrderedSet[str] = OrderedSet()
        self.model_class_name_suffix = (
            ""
            if config.aot_inductor.dynamic_linkage
            else config.aot_inductor.model_name_for_generated_files
        )
        self.aoti_model_class_name = f"AOTInductorModel{self.model_class_name_suffix}"

        super().__init__()

        self.record_call_sites = (
            config.trace.provenance_profiler_markers
            and config.effective_provenance_tracking_level() != 0
            and V.graph.aot_mode
            and not V.graph.is_const_graph
        )
        self.declare = "auto "
        self.declare_maybe_reference = "decltype(auto) "
        self.ending = ";"
        self.comment = "//"
        self.none_str = "nullptr"
        self.supports_intermediate_hooks = False
        self.kernel_callsite_id = count()
        self.int_array_id = count()  # for int array local variable declarations
        self.declared_int_array_vars: OrderedSet[str] = OrderedSet()
        self.tmp_tensor_id = count()  # for tmp tensor local variable declarations
        self.arg_var_id = count()
        self._aot_output: str | None = None
        # Defined kernels drive member declarations; called kernels drive
        # `call_<k>` emission. A kernel may be defined without being called.
        self._cpu_triton_kernel_names: OrderedSet[str] = OrderedSet()
        self._cpu_triton_call_wrappers: dict[str, DeferredCpuTritonCallWrapper] = {}
        self._embedded_cpu_triton_kernels: dict[str, tuple[str, str, str]] = {}
        self.used_cached_devices: OrderedSet[str] = OrderedSet()
        self.used_cached_dtypes: OrderedSet[str] = OrderedSet()
        self.used_cached_layouts: OrderedSet[str] = OrderedSet()
        self.used_cached_memory_formats: OrderedSet[str] = OrderedSet()
        self.used_switch_selector: OrderedSet[str] = OrderedSet()
        self.cached_output_id = count()
        self.scalar_to_tensor_id = count()
        self.custom_op_wrapper_loaded = False
        # For GEMM kernels that must be initialized and are resolved at linking.
        self.initialized_kernels: dict[str, Kernel] = {}
        self.device_codegen = get_device_op_overrides(self.device)
        self._included_extra_headers: OrderedSet[str] = OrderedSet()
        self.codegen_int_array_var_cache = {}
        # codegen_int_array_var_cache keys on id() of the writeline target. CPython
        # reuses the address of a freed object, so a short-lived target (a per-callsite
        # IndentedBuffer) can collide with a dead one and produce a spurious cache hit,
        # which returns a var name whose declaration was written into the dead buffer.
        # Pin the targets for the lifetime of codegen so their ids stay unique.
        self._int_array_writeline_targets: list[Any] = []
        self._kernel_profile_scope_state: list[dict[Any, Any]] = []
        self.needs_vec_isa = self.device == "cpu"

    @contextlib.contextmanager
    def _preserve_device_guard_state(self):
        last_seen_device_guard_index = self.last_seen_device_guard_index
        try:
            yield
        finally:
            self.last_seen_device_guard_index = last_seen_device_guard_index

    @contextlib.contextmanager
    def _preserve_codegen_state(self, graphs):
        wrapper_state = (
            OrderedSet(self.allocated),
            OrderedSet(self.freed),
            dict(self.reuses),
            dict(self.allocated_workspaces),
            OrderedSet(self.declared_int_array_vars),
            dict(self.codegen_int_array_var_cache),
            OrderedSet(self.kernel_numel_expr),
            OrderedSet(self.used_switch_selector),
        )
        subgraph_state = [
            (
                graph,
                OrderedSet(graph.removed_buffers),
                OrderedSet(graph.inplaced_to_remove),
            )
            for graph in graphs
        ]
        try:
            yield
        finally:
            (
                self.allocated,
                self.freed,
                self.reuses,
                self.allocated_workspaces,
                self.declared_int_array_vars,
                self.codegen_int_array_var_cache,
                self.kernel_numel_expr,
                self.used_switch_selector,
            ) = wrapper_state
            for graph, removed_buffers, inplaced_to_remove in subgraph_state:
                graph.removed_buffers = removed_buffers
                graph.inplaced_to_remove = inplaced_to_remove

    @staticmethod
    def create(
        is_subgraph: bool,
        subgraph_name: str | None,
        parent_wrapper: PythonWrapperCodegen | None,
        partition_signatures: ir.GraphPartitionSignature | None = None,
    ):
        # TODO - support subgraph codegen by lifting functions. Check the
        # comment at CppWrapperCpu `codegen_subgraph` function.
        return CppWrapperCpu()

    def defines_triton_kernels_as_code(self) -> bool:
        # The C++ wrapper keeps each Triton kernel as an async_compile.triton(...) source
        # string: its call wrappers and its compile-time autotune block compile from it.
        return False

    @contextlib.contextmanager
    def _target_buf(self, attr: str, buf: IndentedBuffer):
        """Temporarily redirect self.<attr> to a specific buffer."""
        saved = getattr(self, attr)
        setattr(self, attr, buf)
        try:
            yield
        finally:
            setattr(self, attr, saved)

    @staticmethod
    def _generate_temporary_array_pointer(
        c_type: str, elements: Sequence[str], *, force_mutable: bool = False
    ) -> str:
        """Get a pointer to an array that only exists for the duration of the C++
        statement it's used in."""
        # If the c_type is already a pointer, return a mutable pointer to the array.
        # Otherwise, return a const pointer.  In the C-shim API, pointer types are only
        # const-qualified with respect to the underlying value, not any nested pointers.
        # e.g. const double** is possible, but not const double* const*.  This means
        # that an array containing pointers must _already_ be properly const-qualified
        # by the c_type, and not add additional const-ness.
        array_expr = f"std::array<{c_type}, {len(elements)}>{{{', '.join(elements)}}}"
        if force_mutable or c_type.endswith("*"):
            return f"{array_expr}.data()"

        return f"static_cast<const {c_type}*>({array_expr}.data())"

    def _generate_kernel_call_helper(
        self,
        kernel_name: str,
        call_args,
        *,
        device=None,
        triton=True,
        arg_types=None,
        raw_keys=None,
        raw_args=None,
        triton_meta: TritonMeta | None = None,
        inductor_meta=None,
        graph_name="",
        original_fxnode_name=None,
        current_stream_idx=None,
    ):
        """
        Generates kernel call code.

        triton: Defines whether the GPU backend uses Triton for codegen.
                Otherwise it uses the CUDA language for codegen.
                Only valid when cuda == True.
        """
        if not (arg_types is not None and len(call_args) == len(arg_types)):
            raise AssertionError(
                "Mismatch call_args and arg_types in generate_kernel_call:\n"
                f"call_args: {call_args}\n"
                f"arg_types: {arg_types}"
            )

        # CPU Triton kernel: run the autotune block (populates
        # `CpuTritonKernelCache`) and emit `call_<k>(...)`; the body is
        # defined later by `DeferredCpuTritonCallWrapper` in `finalize_prefix`.
        if triton and kernel_name in self._cpu_triton_kernel_names:
            if (
                config.triton.autotune_at_compile_time
                and kernel_name not in self.kernel_autotune_names
            ):
                PythonWrapperCodegen._generate_kernel_call_helper(
                    self,
                    kernel_name,
                    call_args,
                    device=device,
                    triton=triton,
                    arg_types=arg_types,
                    raw_keys=raw_keys,
                    raw_args=raw_args,
                    triton_meta=triton_meta,
                    inductor_meta=inductor_meta,
                    original_fxnode_name=original_fxnode_name,
                )

            wrapper_name = f"call_{kernel_name}"
            if wrapper_name not in self._cpu_triton_call_wrappers:
                self._cpu_triton_call_wrappers[wrapper_name] = (
                    DeferredCpuTritonCallWrapper(
                        wrapper_name=wrapper_name,
                        kernel_name=kernel_name,
                        arg_types=list(arg_types),
                        triton_meta=triton_meta,
                        inductor_meta=inductor_meta,
                    )
                )

            stringified_args = [
                self._stringify_cpu_triton_call_arg(a) for a in call_args
            ]
            if V.graph.aot_mode:
                stringified_args.append("kernels")
                stringified_args.append("this->cubin_dir_")
            self.writeline(self.wrap_kernel_call(wrapper_name, stringified_args))
            return

        new_args = []
        for idx, arg in enumerate(call_args):
            if isinstance(arg_types[idx], str) and "*" in arg_types[idx]:
                new_args.append(f"({arg_types[idx]})({arg}.data_ptr())")
            else:
                # arg is a scalar - ensure it's a string for C++ codegen
                # With Triton support, arg might be a SymPy expression or other type
                new_args.append(str(arg) if not isinstance(arg, str) else arg)
        # debug printer related logic for cpp kernel type.
        debug_printer_manager = V.graph.wrapper_code.debug_printer
        debug_printer_manager.set_printer_args(
            call_args,
            kernel_name,
            None,
            None,
            "cpp",
        )
        with debug_printer_manager:
            self.writeline(self.wrap_kernel_call(kernel_name, new_args))

    def write_constant(self, name, hashed):
        # include a hash so our code cache gives different constants different files
        self.header.writeline(f"// {name} {hashed}")

    def generate_tma_descriptor(self, desc):
        raise NotImplementedError(
            "TMA descriptors are not supported by the CPU cpp_wrapper"
        )

    @staticmethod
    def get_device_include_path_jit(device: str) -> str:
        return f"#include <torch/csrc/inductor/cpp_wrapper/{get_cpp_wrapper_header_device(device)}.h>"

    @staticmethod
    def get_device_include_path_aot(device: str) -> str:
        return f"#include <torch/csrc/inductor/aoti_include/{get_cpp_wrapper_header_device(device)}.h>"

    def add_device_include(self, device: str) -> None:
        if device in self.included_devices:
            return

        self.included_devices.add(device)

        # Add the default header for this device, plus any C-shim extensions that are
        # present.
        self.header.splice_jit(self.get_device_include_path_jit(device))
        self.header.splice_aot(self.get_device_include_path_aot(device))
        extend_aoti_c_shim_include = (
            f"torch/csrc/inductor/aoti_torch/generated/extend/c_shim_{self.device}.h"
        )
        extend_aoti_c_shim_path = os.path.join(
            get_file_path("torch"), "include", extend_aoti_c_shim_include
        )
        if os.path.exists(extend_aoti_c_shim_path):
            self.header.splice(f"#include <{extend_aoti_c_shim_include}>")

    def _write_aoti_interface_header(self):
        """Emit the AOTI runtime interface include or inline."""
        if config.aot_inductor.dynamic_linkage:
            if config.aot_inductor.cudagraphs:
                self.header.splice_aot("#define AOTI_CUDA_GRAPHS")
            with open(
                os.path.join(os.path.dirname(__file__), "aoti_runtime", "interface.cpp")
            ) as f:
                self.header.splice_aot(f.read())
        else:
            # we produce a separate model header for each model in static linkage
            self.header.splice_aot(f"""#include \"{self.model_class_name_suffix}.h\"""")
        self.header.splice_aot("\n")

    def write_header(self):
        if V.graph.is_const_graph:
            # We do not write header for constant graph, it will be written by main module.
            return

        if not V.graph.aot_mode:
            self.header.splice('''
                import torch
                from torch._inductor.codecache import CppWrapperCodeCache

                cpp_wrapper_src = (
                r"""
                ''')

        for device in V.graph.device_types:
            if device != "meta":
                self.add_device_include(device)
        if not self.included_devices:
            # When only meta device is present, add_device_include is never
            # called so we need to pull in the common header explicitly.
            if V.graph.aot_mode:
                self.header.writeline(
                    "#include <torch/csrc/inductor/aoti_include/common.h>"
                )
            else:
                self.header.writeline(
                    "#include <torch/csrc/inductor/cpp_wrapper/common.h>"
                )

        if V.graph.aot_mode:
            self._write_aoti_interface_header()

        if config.cpp.enable_kernel_profile and config.cpp.enable_kernel_context_guard:
            self.header.splice(
                "#include <torch/csrc/inductor/aoti_runtime/kernel_context_tls.h>"
            )
            self.header.splice("""
                namespace torch::aot_inductor {
                thread_local KernelContext* tls_kernel_context = nullptr;
                }
                """)

    def include_extra_header(self, header: str):
        # This is needed for cpp to python dtype conversion
        if header in self._included_extra_headers:
            return
        self._included_extra_headers.add(header)
        self.header.splice(f"#include <{header}>")

    def mark_output_type(self):
        # mark output type to unwrap tensor back to python scalar
        from ..ir import ShapeAsConstantBuffer

        output_is_tensor = {}
        for idx, x in enumerate(V.graph.graph_outputs):
            if isinstance(x, ShapeAsConstantBuffer):
                output_is_tensor[idx] = False
            else:
                output_is_tensor[idx] = True

        self.output_is_tensor = output_is_tensor

    def write_prefix(self):
        if V.graph.is_const_graph:
            # We do not write prefix for constant graph, it will be written by main module.
            return
        if config.aot_inductor.custom_ops_to_c_shims:
            # custom_ops_to_c_shims contains declaration of custom ops with C shim.
            # TODO: this could be auto-generated from a passed-in custom op schema
            custom_c_shims = list(
                chain(*config.aot_inductor.custom_ops_to_c_shims.values())
            )
            declarations = "\n".join(
                [f"extern {textwrap.dedent(shim)};" for shim in custom_c_shims]
            )
            self.prefix.splice(f"""
                extern "C" {{
                    {declarations}
                }}
                """)
        self.prefix.writeline_aot("namespace torch::aot_inductor {")
        self.codegen_input_alignment_and_nan_asserts()

    def write_input_output_info(
        self,
        info_kind: str,
        idx: int,
        name: str,
    ):
        self.prefix.writeline(f"""{info_kind}[{idx}].name = "{name}";""")

    def codegen_input_symbol_assignment(  # type: ignore[override]
        self,
        name: str,
        value: ir.TensorBox,
        bound_vars: OrderedSet[sympy.Symbol],
        deferred_symbol_assignments=None,
    ):
        """Assign symbolic shapes to C++ locals, with replacement aliases."""
        code = self.prefix

        @functools.cache
        def sizeof(name):
            self.codegen_input_size_var_decl(code, name)
            return f"{name}_size"

        @functools.cache
        def strideof(name):
            self.codegen_input_stride_var_decl(code, name)
            return f"{name}_stride"

        def codegen_symbol(
            sym_or_exp: sympy.Symbol | sympy.Expr,
            base_name: str,
            name_fn: Callable[[str], str],
            dim: int,
            deferred_symbol_assignments=None,
        ) -> bool:
            if isinstance(sym_or_exp, sympy.Symbol):
                if sym_or_exp in bound_vars:
                    return False
                code.writeline(f"int64_t {sym_or_exp} = {name_fn(base_name)}[{dim}];")
                bound_vars.add(sym_or_exp)
                if symbol_is_type(sym_or_exp, (SymT.UNBACKED_INT, SymT.UNBACKED_FLOAT)):
                    self.unbacked_symbol_decls.add(str(sym_or_exp))
                self.maybe_emit_replacement_aliases(sym_or_exp, bound_vars)
                return True
            elif isinstance(sym_or_exp, sympy.Expr):
                undefined_symbols = [
                    sym for sym in sym_or_exp.free_symbols if sym not in bound_vars
                ]
                if len(undefined_symbols) != 1:
                    # Skip if expression contains no symbols or if multiple
                    # symbols exists since we assume each base symbol is defined
                    # by other codegen_symbol calls.
                    if (
                        len(undefined_symbols) > 1
                        and deferred_symbol_assignments is not None
                    ):

                        def retry(deferred_symbol_assignments):
                            return codegen_symbol(
                                sym_or_exp,
                                base_name,
                                name_fn,
                                dim,
                                deferred_symbol_assignments,
                            )

                        deferred_symbol_assignments.append(retry)
                    return False

                from torch.utils._sympy.solve import try_solve

                free_symbol = undefined_symbols.pop()
                base_name = name_fn(base_name)
                # Use a size symbol to solve the free symbol
                size_symbol = sympy.Symbol(f"{base_name}_{dim}", integer=True)
                solution = try_solve(sympy.Eq(sym_or_exp, size_symbol), free_symbol)
                if solution is not None:
                    code.writeline(f"int64_t {size_symbol} = {base_name}[{dim}];")
                    expr = _rewrite_symbol_solution_for_int_codegen(solution[1])
                    # Simplifying could replace a bound symbol with an expression
                    # of free_symbol, e.g. `s27 = size - s20` with s20 -> 7 - s27.
                    code.writeline(
                        f"int64_t {free_symbol} = {cexpr(expr, simplify=False)};"
                    )
                    bound_vars.add(free_symbol)
                    if symbol_is_type(
                        free_symbol, (SymT.UNBACKED_INT, SymT.UNBACKED_FLOAT)
                    ):
                        self.unbacked_symbol_decls.add(str(free_symbol))
                    self.maybe_emit_replacement_aliases(free_symbol, bound_vars)
                    return True
                return False
            return False

        if isinstance(value, sympy.Expr):
            if not isinstance(value, sympy.Symbol) or value in bound_vars:
                return
            if symbol_is_type(value, (SymT.FLOAT, SymT.UNBACKED_FLOAT)):
                decl = "double"
            else:
                decl = "int64_t"
            code.writeline(f"{decl} {value} = {name};")
            bound_vars.add(value)
            if symbol_is_type(value, (SymT.UNBACKED_INT, SymT.UNBACKED_FLOAT)):
                self.unbacked_symbol_decls.add(str(value))
            self.maybe_emit_replacement_aliases(value, bound_vars)
        elif isinstance(value, ir.TensorBox):
            for dim, size in enumerate(value.get_size()):
                codegen_symbol(size, name, sizeof, dim, deferred_symbol_assignments)
            for dim, stride in enumerate(value.get_stride()):
                codegen_symbol(stride, name, strideof, dim, deferred_symbol_assignments)
        elif isinstance(
            value, (ir.TorchBindObject, ir.GeneratorState, ir.OpaqueObjectState)
        ):
            # Python-only inputs do not define C++ shape symbols.
            pass
        else:
            raise AssertionError(f"Unknown value type: {type(value)}")

    def maybe_emit_replacement_aliases(  # type: ignore[override]
        self,
        sym: sympy.Symbol,
        bound_vars: OrderedSet[sympy.Symbol],
    ) -> None:
        sizevars = getattr(V.graph, "sizevars", None)
        shape_env = getattr(sizevars, "shape_env", None)
        if shape_env is None:
            return

        def is_backed_symbol(s: sympy.Symbol) -> bool:
            return not symbol_is_type(s, (SymT.UNBACKED_INT, SymT.UNBACKED_FLOAT))

        def decl_type(s: sympy.Symbol) -> str:
            if symbol_is_type(s, (SymT.FLOAT, SymT.UNBACKED_FLOAT)):
                return "double"
            return "int64_t"

        for src, tgt in shape_env.replacements.items():
            if (
                tgt == sym
                and isinstance(src, sympy.Symbol)
                and src not in bound_vars
                and is_backed_symbol(src)
                and is_backed_symbol(sym)
            ):
                self.prefix.writeline(f"{decl_type(src)} {src} = {sym};")
                bound_vars.add(src)
            elif (
                src == sym
                and isinstance(tgt, sympy.Symbol)
                and tgt not in bound_vars
                and is_backed_symbol(sym)
                and is_backed_symbol(tgt)
            ):
                self.prefix.writeline(f"{decl_type(tgt)} {tgt} = {sym};")
                bound_vars.add(tgt)

    def bind_input_symbol(
        self,
        sym: sympy.Symbol,
        input_name: str,
        kind: Literal["size", "stride"],
        dim: int,
        bound_vars: OrderedSet[sympy.Symbol],
    ) -> None:
        if sym in bound_vars:
            return
        accessor = "sizes" if kind == "size" else "strides"
        self.prefix.writeline(f"int64_t {sym} = {input_name}.{accessor}()[{dim}];")
        bound_vars.add(sym)
        self.maybe_emit_replacement_aliases(sym, bound_vars)

    def generate_input_output_runtime_checks(self):
        """
        In debug_compile mode, we generate checks to ensure the dtype/shape/stride/device of each
        real input/output tensor match ones provided at compile time via sample
        input/output.
        """

        def gen_check(handle_kind, idx, name, tensor):
            # Wrap AtenTensorHandle with ConstantHandle for cleaner utility function access
            self.prefix.writeline_aot(
                f"ConstantHandle {name} = ConstantHandle({handle_kind}[{idx}]);"
            )
            self.prefix.writeline_aot(f"int32_t {name}_dtype;")
            self.prefix.writeline_aot(
                f"AOTI_TORCH_ERROR_CODE_CHECK(aoti_torch_get_dtype({name}, &{name}_dtype));"
            )
            expected_dtype_name = DTYPE_TO_ATEN[tensor.dtype]
            dtype_str = str(tensor.dtype).split(".")[-1]
            self.prefix.splice_aot(f"""
                    int32_t {name}_expected_dtype = aoti_torch_dtype_{dtype_str}();
                    if ({name}_expected_dtype != {name}_dtype) {{
                        std::stringstream ss;
                        ss << "{handle_kind}[{idx}]: unmatched dtype, "
                           << "expected: " << {name}_expected_dtype << "({expected_dtype_name}), "
                           << "but got: " << {name}_dtype << "\\n";
                        throw std::runtime_error(std::move(ss).str());
                    }}
                """)
            self.prefix.writeline_aot(f"auto {name}_size = {name}.sizes();")
            for dim_idx, d in enumerate(tensor.get_size()):
                if isinstance(d, (int, sympy.Integer)):
                    self.prefix.splice_aot(f"""
                            if ({d} != {name}_size[{dim_idx}]) {{
                                std::stringstream ss;
                                ss << "{handle_kind}[{idx}]: unmatched dim value at {dim_idx}, "
                                   << "expected: {d}, " << "but got: " << {name}_size[{dim_idx}]
                                   << "\\n";
                                throw std::runtime_error(std::move(ss).str());
                            }}
                        """)
                else:
                    from torch.utils._sympy.value_ranges import bound_sympy

                    sym_range = bound_sympy(d, V.graph.sizevars.shape_env.var_to_range)
                    if config.aot_inductor.check_lowerbound and not math.isinf(
                        sym_range.lower
                    ):
                        self.prefix.splice_aot(f"""
                                if ({name}_size[{dim_idx}] < {sym_range.lower}) {{
                                    std::stringstream ss;
                                    ss << "{handle_kind}[{idx}]: dim value is too small at {dim_idx}, "
                                       << "expected it to be >= {sym_range.lower}, " << "but got: "
                                       << {name}_size[{dim_idx}] << "\\n";
                                    throw std::runtime_error(std::move(ss).str());
                                }}
                            """)
                    if config.aot_inductor.check_upperbound and not math.isinf(
                        sym_range.upper
                    ):
                        # Limit upper bound to max C long long value (2^63 - 1)
                        max_long_long = ctypes.c_longlong(2**63 - 1).value
                        upper_bound = min(sym_range.upper, max_long_long)
                        self.prefix.splice_aot(f"""
                                if ({name}_size[{dim_idx}] > {upper_bound}) {{
                                    std::stringstream ss;
                                    ss << "{handle_kind}[{idx}]: dim value is too large at {dim_idx}, "
                                       << "expected to be <= {upper_bound}, " << "but got: "
                                       << {name}_size[{dim_idx}] << "\\n";
                                    throw std::runtime_error(std::move(ss).str());
                                }}
                            """)

            self.prefix.writeline_aot(f"auto {name}_stride = {name}.strides();")
            for stride_idx, s in enumerate(tensor.get_stride()):
                if not isinstance(s, (int, sympy.Integer)):
                    continue
                self.prefix.splice_aot(f"""
                        if ({s} != {name}_stride[{stride_idx}]) {{
                            std::stringstream ss;
                            ss << "{handle_kind}[{idx}]: unmatched stride value at {stride_idx}, "
                               << "expected: {s}, " << "but got: " << {name}_stride[{stride_idx}]
                               << "\\n";
                            throw std::runtime_error(std::move(ss).str());
                        }}
                    """)

            # check input device type
            if isinstance(tensor, ir.TensorBox):
                tensor_device = tensor.get_device()
                if tensor_device is not None:
                    expected_device_type = DEVICE_TO_INT.get(tensor_device.type)
                    if expected_device_type is not None:
                        self.prefix.writeline_aot(f"int32_t {name}_device_type;")
                        self.prefix.writeline_aot(
                            f"AOTI_TORCH_ERROR_CODE_CHECK(aoti_torch_get_device_type({name}, &{name}_device_type));"
                        )
                        device_type_str = tensor_device.type
                        self.prefix.splice_aot(f"""
                                int32_t {name}_expected_device_type = {expected_device_type};
                                if ({name}_expected_device_type != {name}_device_type) {{
                                    std::stringstream ss;
                                    ss << "{handle_kind}[{idx}]: unmatched device type, "
                                    << "expected: " << {name}_expected_device_type << "{expected_device_type}({device_type_str}), "
                                    << "but got: " << {name}_device_type << "\\n";
                                    throw std::runtime_error(std::move(ss).str());
                                }}
                            """)

        # Create a separate function for each input check to avoid "too big to optimize" error
        for idx, (name, tensor) in enumerate(V.graph.graph_inputs.items()):
            self.prefix.splice_aot(f"""
                AOTI_NOINLINE static void check_input_{idx}(
                    AtenTensorHandle* input_handles
                ) {{
                """)
            with self.prefix.indent():
                gen_check("input_handles", idx, name, tensor)
            self.prefix.writeline_aot("}")

        # force noinline to avoid any potential compilation slowdown due to aggressive
        # inline done by the host compiler
        self.prefix.splice_aot("""
            static bool _check_aoti_runtime_check_inputs_env() {
                const static char* env_var_value = getenv("AOTI_RUNTIME_CHECK_INPUTS");
                const static bool result = env_var_value != nullptr && env_var_value[0] != '0';
                return result;
            }

            AOTI_NOINLINE static void __check_inputs_outputs(
                AtenTensorHandle* input_handles,
                AtenTensorHandle* output_handles) {
                if (!_check_aoti_runtime_check_inputs_env()){
                    return;
                }
            """)
        with self.prefix.indent():
            for idx in range(len(V.graph.graph_inputs)):
                self.prefix.writeline_aot(f"check_input_{idx}(input_handles);")
        self.prefix.writeline_aot("}")

    def _write_aoti_entry_point_signature(self):
        """Emit the AOTI entry point: run_impl method and _const_run_impl."""
        self.codegen_additional_funcs()

        if V.graph.const_module:
            # In dual-wrapper-mode, the const graph's JIT output is emitted separately,
            # while its AOTI body is spliced below into the main AOTI source.
            # Keep the const graph header out of the main output to avoid
            # duplicate standalone header content.
            if not V.graph.is_dual_wrapper_mode:
                self.header.splice(V.graph.const_module.wrapper_code.header)
            if V.graph.const_wrapper_code is None:
                raise AssertionError("expected const_wrapper_code to be set")
            self.prefix.splice_aot(V.graph.const_wrapper_code)
            if V.graph.const_kernel_code is None:
                raise AssertionError("expected const_kernel_code to be set")
            self.kernel_declarations.splice(V.graph.const_kernel_code)

        if V.graph.is_const_graph:
            self.prefix.splice_aot(f"""
                void {self.aoti_model_class_name}::_const_run_impl(
                    std::vector<AtenTensorHandle>& output_handles,
                    DeviceStreamType stream,
                    AOTIProxyExecutorHandle proxy_executor
                ) {{
                """)
        else:
            if not config.aot_inductor.use_runtime_constant_folding:
                # If we do not split the constant graph, we'll just create
                # an empty implementation when wrapping the main module.
                self.prefix.splice_aot(f"""
                    void {self.aoti_model_class_name}::_const_run_impl(
                        std::vector<AtenTensorHandle>& output_handles,
                        DeviceStreamType stream,
                        AOTIProxyExecutorHandle proxy_executor
                    ) {{}}

                    """)

            run_impl_proto = f"""
                void {self.aoti_model_class_name}::run_impl(
                    AtenTensorHandle*
                        input_handles, // array of input AtenTensorHandle; handles
                                        // are stolen; the array itself is borrowed
                    AtenTensorHandle*
                        output_handles, // array for writing output AtenTensorHandle; handles
                                        // will be stolen by the caller; the array itself is
                                        // borrowed
                    DeviceStreamType stream,
                    AOTIProxyExecutorHandle proxy_executor
                ) {{
                    __check_inputs_outputs(input_handles, output_handles);
                """

            self.generate_input_output_runtime_checks()
            self.prefix.splice_aot(run_impl_proto)

    def _write_jit_entry_point_signature(self):
        """Emit the JIT entry point: inductor_entry_impl free function."""
        self.prefix.splice_jit("""
            void inductor_entry_impl(
                AtenTensorHandle*
                    input_handles, // array of input AtenTensorHandle; handles
                                    // are stolen; the array itself is borrowed
                AtenTensorHandle*
                    output_handles  // array for writing output AtenTensorHandle; handles
                                    // will be stolen by the caller; the array itself is
                                    // borrowed)
            ) {
            """)

    def _write_entry_point_signature(self):
        """Emit the entry point function/method signature.

        AOTI: AOTInductorModel::run_impl with stream and proxy_executor params.
        JIT: inductor_entry_impl free function.
        Dual-wrapper-mode: both signatures, to their respective buffers.
        """
        if V.graph.aot_mode:
            self._write_aoti_entry_point_signature()
        self._write_jit_entry_point_signature()

    def _write_input_preamble(self):
        """Emit input stealing and (in JIT mode) GIL release."""
        # Weights are promoted in the JIT mode
        jit_num_args = len(V.graph.graph_inputs) + len(V.graph.constants)
        # AOTI const graphs enter through _const_run_impl and have no
        # input_handles. Their JIT entry point still receives constants as
        # appended input handles.
        if not V.graph.is_const_graph:
            aoti_num_args = len(V.graph.graph_inputs)
            self.prefix.splice_aot(
                f"auto inputs = steal_from_raw_handles_to_raii_handles(input_handles, {aoti_num_args});"
            )
        # release GIL to support multiple instances inference (in different threads of the same process)
        self.prefix.splice_jit("py::gil_scoped_release_simple release;")
        self.prefix.splice_jit(
            f"auto inputs = steal_from_raw_handles_to_raii_handles(input_handles, {jit_num_args});"
        )

    def _write_input_unpacking(self):
        """Emit code to unpack graph inputs from the handles array."""
        inputs_len = len(V.graph.graph_inputs.keys())
        if inputs_len == 0:
            return
        for idx, input_key in enumerate(V.graph.graph_inputs.keys()):
            # unwrap input tensor back to scalar
            if isinstance(V.graph.graph_inputs[input_key], sympy.Expr):
                from ..graph import may_get_constant_buffer_dtype

                dtype = may_get_constant_buffer_dtype(
                    V.graph.graph_inputs[input_key]  # type: ignore[arg-type]
                )
                if dtype is None:
                    raise AssertionError("Fails to get the dtype of the sympy.Expr")
                self.codegen_tensor_item(
                    dtype, f"inputs[{idx}]", input_key, self.prefix
                )
            else:
                self.prefix.writeline(f"auto {input_key} = std::move(inputs[{idx}]);")
        # debug printing for all input args to AOTI model
        debug_printer_manager = V.graph.wrapper_code.debug_printer
        debug_printer_manager.codegen_model_inputs_value_print(
            input_args_to_print=[
                input_key
                for input_key in V.graph.graph_inputs
                if input_key.startswith("arg")
            ]
        )

    def _write_constants_unpacking(self):
        """Emit code to unpack constants — from constants_ (AOTI) or inputs (JIT)."""
        inputs_len = len(V.graph.graph_inputs.keys())
        if not all(
            isinstance(v, torch.Tensor) for v in list(V.graph.constants.values())
        ):
            raise AssertionError("Expect all constants to be Tensor")
        for idx, constants_key in enumerate(V.graph.constants.keys()):
            # AOTI: weights live in constants_ owned by ConstantHandle; never std::move.
            # JIT: weights are appended as inputs to the graph.
            constants_idx = inputs_len + idx
            self.prefix.writeline_aot(
                f"[[maybe_unused]] auto& {constants_key} = constants_->at({idx});"
            )
            self.prefix.writeline_jit(
                f"[[maybe_unused]] auto {constants_key} = std::move(inputs[{constants_idx}]);"
            )

    def _write_entry_point_postamble(self):
        """Emit AOTI-specific post-input setup (inputs.clear, kernels ref)."""
        if not V.graph.is_const_graph:
            self.prefix.writeline_aot("inputs.clear();")
        self.prefix.writeline_aot(
            "[[maybe_unused]] auto& kernels = static_cast<AOTInductorModelKernels&>(*this->kernels_.get());"
        )

    def write_wrapper_decl(self):
        self._write_entry_point_signature()
        with self.prefix.indent():
            self._codegen_entry_impl_prologue()
            self._write_input_preamble()
            self._write_input_unpacking()
            self._write_constants_unpacking()
            self.codegen_inputs()
            self._write_entry_point_postamble()

    def codegen_tensor_dtype_var_decl(self, code: IndentedBuffer, name):
        code.writeline(f"int32_t {name}_dtype;")
        code.writeline(
            f"AOTI_TORCH_ERROR_CODE_CHECK(aoti_torch_get_dtype({name}, &{name}_dtype));"
        )

    def codegen_input_size_var_decl(self, code: IndentedBuffer, name):
        code.writeline(f"auto {name}_size = {name}.sizes();")

    def codegen_input_stride_var_decl(self, code: IndentedBuffer, name):
        code.writeline(f"auto {name}_stride = {name}.strides();")

    def codegen_input_device_type_var_decl(self, code: IndentedBuffer, name):
        code.writeline(f"int32_t {name}_device_type;")
        code.writeline(
            f"AOTI_TORCH_ERROR_CODE_CHECK(aoti_torch_get_device_type({name}, &{name}_device_type));"
        )

    def codegen_additional_funcs(self):
        pass

    def codegen_initialized_kernel_decls(self):
        # Tell compiler we need to link with the non-mangled symbols
        for kernel in self.initialized_kernels.values():
            if not hasattr(kernel, "get_signature"):
                raise AssertionError(f"{kernel} must have get_signature implemented")
            signature = kernel.get_signature()
            self.prefix.writeline(f'extern "C" {signature};')

    def codegen_model_kernels(self):
        self.prefix.writeline("namespace {")
        self.codegen_initialized_kernel_decls()
        self.prefix.writeline(
            "class AOTInductorModelKernels : public AOTInductorModelKernelsBase {"
        )
        self.prefix.writeline("  public:")
        declare_kernel = OrderedSet(self.src_to_kernel.values()) - OrderedSet(
            self.initialized_kernels.keys()
        )
        declare_kernel.update(
            entry[0] for entry in self.user_defined_kernel_cache.values()
        )
        if V.graph.const_module:
            declare_kernel.update(
                V.graph.const_module.wrapper_code.src_to_kernel.values()
            )
        # CPU Triton kernels need a (kernel_fn, launcher_fn) pair, declared
        # separately below; skip them in the default single-`void*` loop.
        cpu_triton_names = self._cpu_triton_kernel_names
        for kernel in sorted(declare_kernel):
            if kernel in cpu_triton_names:
                continue
            self.prefix.writeline(
                maybe_hipify_code_wrapper(
                    f"    {self.device_codegen.cpp_kernel_type()} {kernel}{{nullptr}};"
                )
            )
        for kernel in sorted(cpu_triton_names):
            self.prefix.writeline(f"    void* {kernel}_kernel_fn{{nullptr}};")
            self.prefix.writeline(
                f"    torch::aot_inductor::CpuTritonLauncherFn "
                f"{kernel}_launcher_fn{{nullptr}};"
            )
        for name, kernel in self.initialized_kernels.items():
            if not hasattr(kernel, "get_signature"):
                raise AssertionError(f"{kernel} must have get_signature implemented")
            kernel_ptr = f"(*{name})"
            signature = kernel.get_signature().replace(name, kernel_ptr)
            self.prefix.writeline(f"    {signature} = torch::aot_inductor::{name};")
        self.prefix.writeline("};")
        self.prefix.writeline("}  // namespace\n\n")

        if config.aot_inductor.embed_kernel_binary:
            self.prefix.writeline('extern "C" {')
            for name in sorted(declare_kernel):
                self.prefix.writeline(
                    f"    extern const unsigned char __{name}_start[];"
                )
                if torch.xpu.is_available():
                    self.prefix.writeline(
                        f"    extern const unsigned char __{name}_end[];"
                    )
            self.prefix.writeline("}")

    # MSVC string was longer than the limit of 16380 single-byte characters.
    # https://learn.microsoft.com/en-us/cpp/error-messages/compiler-errors-1/compiler-error-c2026
    MSVC_C2026_MAX_STRING_LENGTH = 16000

    def codegen_write_arg_with_large_length_string(
        self,
        arg_name: str,
        arg_str_val: str,
        max_truncate_length: int = MSVC_C2026_MAX_STRING_LENGTH,
    ):
        def truncate_string(s: str, length: int) -> list[str]:
            return [s[i : i + length] for i in range(0, len(s), length)]

        if len(arg_str_val) > max_truncate_length:
            truncated_strs = truncate_string(arg_str_val, max_truncate_length)
            self.prefix.writeline(f"{arg_name} =")
            for truncate_str in truncated_strs:
                self.prefix.writeline(f'R"({truncate_str})"')
            self.prefix.writeline(";")
        else:
            self.prefix.writeline(f'{arg_name} = R"({arg_str_val})";')

    def codegen_model_constructor(self):
        """
        // Generated code example
        AOTInductorModel::AOTInductorModel()
            : AOTInductorModelBase(4, 1) {
        inputs_info_[0].name = "input0";
        inputs_info_[0].dtype = "torch.float16";
        ...
        static constexpr int64_t constants_dims[] = {64, 32, 32, 1};
        struct ConstantEntry { ... };
        static constexpr ConstantEntry constants[] = {
            {"L__self___weight", &cached_torch_dtype_float32, ..., "weight"},
        };
        for (size_t idx = 0; idx < 1; ++idx) {
            ... // fill constants_info_[idx] from constants[idx]
        }
        outputs_info_[0].name = "output0";
        outputs_info_[0].dtype = "torch.float16";
        }
        """

        num_inputs = len(V.graph.graph_inputs)
        num_outputs = len(V.graph.graph_outputs)
        num_constants = len(V.graph.constants)
        include_weights = (
            "true"
            if config.aot_inductor.package_constants_in_so
            and config.aot_inductor.package_constants_on_disk_format != "binary_blob"
            else "false"
        )
        self.prefix.splice(f"""
            {self.aoti_model_class_name}::{self.aoti_model_class_name}(std::shared_ptr<ConstantMap> constants_map,
                                               std::shared_ptr<std::vector<ConstantHandle>> constants_array,
                                               const std::string& device_str,
                                               std::optional<std::string> cubin_dir)
                : AOTInductorModelBase({num_inputs},
                                       {num_outputs},
                                       {num_constants},
                                       device_str,
                                       std::move(cubin_dir),
                                       {include_weights}) {{
            """)

        with self.prefix.indent():
            for idx, (name, inp) in enumerate(V.graph.graph_inputs.items()):
                if isinstance(inp, sympy.Expr):
                    raise AssertionError(f"input {name=} cannot be symbolic")
                self.write_input_output_info("inputs_info_", idx, name)

            all_cuda = all(
                V.graph.get_original_value_of_constant(name).is_cuda
                for name in V.graph.constants
                if name not in V.graph.folded_constants
            )
            # One constexpr table row per constant, copied into constants_info_ by a
            # single loop: per-constant statements make the constructor O(constants)
            # code, which C++ compilers optimize superlinearly. Rows point at the
            # cached dtype/device/layout values, which are only set at load time.
            dims: list[str] = []
            num_dims = 0
            entries: list[str] = []
            opaque_metadata: list[str] = []
            for idx, name in enumerate(V.graph.constants.keys()):
                tensor = V.graph.get_original_value_of_constant(name)
                if not isinstance(tensor, torch.Tensor):
                    raise AssertionError(
                        f"expected constant {name} to be a Tensor, got {type(tensor)}"
                    )
                dtype = self.codegen_dtype(tensor.dtype)
                # Mixed-device constants are only supported when the secondary device is CPU
                if tensor.device.type != self.device and tensor.device.type != "cpu":
                    raise AssertionError(
                        f"Mixed-device constants are only supported when the secondary "
                        f"device is CPU. Model device is '{self.device}', but constant "
                        f"'{name}' is on device '{tensor.device}'."
                    )
                # device_index is not needed because it can be set at runtime
                device_type, _ = self.codegen_device(tensor.device).split(", ")

                # If constants to serialize contain cpu tensors, we always align data_size it to 64.
                # When loading the constants, the valid data will depends on the size
                # not the data_size so there won't be correctness issue.
                data_size = (
                    torch.ops.mkldnn._nbytes(tensor)
                    if tensor.is_mkldnn
                    else tensor.untyped_storage().nbytes()
                )
                if not all_cuda:
                    data_size = _align(data_size)

                from_folded = "true" if name in V.graph.folded_constants else "false"

                if name in V.graph.folded_constants:
                    constant_type_str = "FoldedConstant"
                elif name.startswith("_tensor_constant"):
                    constant_type_str = "TensorConstant"
                elif any(
                    name == normalize_name(parameter_name)
                    for parameter_name in V.graph.named_parameters
                ):
                    constant_type_str = "Parameter"
                elif any(
                    name == normalize_name(buffer_name)
                    for buffer_name in V.graph.named_buffers
                ):
                    constant_type_str = "Buffer"
                else:
                    constant_type_str = "Unknown"

                sizes_and_strides = [*tensor.size(), *tensor.stride()]
                if sizes_and_strides:
                    dims.append(", ".join(str(s) for s in sizes_and_strides) + ",")
                layout = self.codegen_layout(tensor.layout)

                if tensor.is_mkldnn:
                    opaque_metadata_tensor = torch.ops.mkldnn._get_mkldnn_serialized_md(
                        tensor
                    )
                    if opaque_metadata_tensor.dim() != 1:
                        raise AssertionError("Expect opaque_metadata_tensor to be 1-D")

                    opaque_metadata_list = opaque_metadata_tensor.tolist()
                    opaque_metadata_str = self.codegen_shape_tuple(opaque_metadata_list)
                    opaque_metadata.append(
                        f"constants_info_[{idx}].opaque_metadata = {opaque_metadata_str};"
                    )
                if name in V.graph.dynamo_flat_name_to_original_fqn:
                    original_fqn = V.graph.dynamo_flat_name_to_original_fqn.get(
                        name, name
                    )
                elif name in V.graph.allocated_constant_name:
                    original_fqn = V.graph.allocated_constant_name[name]
                else:
                    raise AssertionError("original_fqn must be set for constant")
                entries.append(
                    f'{{"{name}", &{dtype}, &{device_type}, {tensor.storage_offset()}, '
                    f"{data_size}, {from_folded}, "
                    f"torch::aot_inductor::ConstantType::{constant_type_str}, "
                    f'{tensor.dim()}, {num_dims}, &{layout}, "{original_fqn}"}},'
                )
                num_dims += len(sizes_and_strides)
            if entries:
                self.prefix.writeline("static constexpr int64_t constants_dims[] = {")
                with self.prefix.indent():
                    # C++ has no zero-length arrays, and all constants may be 0-d.
                    self.prefix.writelines(dims or ["0"])
                self.prefix.splice(
                    """
                    };
                    struct ConstantEntry {
                        const char* name;
                        const int32_t* dtype;
                        const int32_t* device_type;
                        int64_t offset;
                        size_t data_size;
                        bool from_folded;
                        torch::aot_inductor::ConstantType type;
                        int64_t ndim;
                        size_t dims_offset;
                        const int32_t* layout;
                        const char* original_fqn;
                    };
                    static constexpr ConstantEntry constants[] = {
                    """,
                    strip=True,
                )
                with self.prefix.indent():
                    self.prefix.writelines(entries)
                self.prefix.splice(
                    f"""
                    }};
                    for (size_t idx = 0; idx < {len(entries)}; ++idx) {{
                        const auto& entry = constants[idx];
                        auto& info = constants_info_[idx];
                        const int64_t* sizes = constants_dims + entry.dims_offset;
                        info.name = entry.name;
                        info.dtype = *entry.dtype;
                        info.device_type = *entry.device_type;
                        info.offset = entry.offset;
                        info.data_size = entry.data_size;
                        info.from_folded = entry.from_folded;
                        info.type = static_cast<int32_t>(entry.type);
                        info.shape.assign(sizes, sizes + entry.ndim);
                        info.stride.assign(sizes + entry.ndim, sizes + 2 * entry.ndim);
                        info.layout = *entry.layout;
                        info.original_fqn = entry.original_fqn;
                    }}
                    """,
                    strip=True,
                )
                self.prefix.writelines(opaque_metadata)
            self.prefix.writeline("update_constants_map(std::move(constants_map));")
            self.prefix.writeline("update_constants_array(std::move(constants_array));")

            def escape_string(x):
                return (
                    x.replace("\\", "\\\\")
                    .replace('"', '\\"')
                    .replace("\n", "\\n")
                    .replace("\t", "\\t")
                )

            # Origin code: self.prefix.writeline(f'in_spec_ = R"({config.aot_inductor.serialized_in_spec})";')
            # Fix msvc C2026 error via codegen_write_arg_with_large_length_string
            self.codegen_write_arg_with_large_length_string(
                arg_name="in_spec_", arg_str_val=config.aot_inductor.serialized_in_spec
            )
            # Origin code: self.prefix.writeline(f'out_spec_ = R"({config.aot_inductor.serialized_out_spec})";')
            # Fix msvc C2026 error via codegen_write_arg_with_large_length_string
            self.codegen_write_arg_with_large_length_string(
                arg_name="out_spec_",
                arg_str_val=config.aot_inductor.serialized_out_spec,
            )

            for idx, output in enumerate(V.graph.graph_outputs):
                if isinstance(output, sympy.Expr):
                    raise AssertionError(f"output {name=} cannot be symbolic")
                name = f"output{idx}"
                self.write_input_output_info("outputs_info_", idx, name)

            self.prefix.writeline(
                "this->kernels_ = std::make_unique<AOTInductorModelKernels>();"
            )
            if config.aot_inductor.cudagraphs:
                self.prefix.writeline("this->cudagraphs_ = true;")

        self.prefix.writeline("}")

    def codegen_const_run_driver(self):
        """
        // Generated code example
        std::unordered_map<std::string, AtenTensorHandle> AOTInductorModel::const_run_impl(
            DeviceStreamType stream,
            AOTIProxyExecutorHandle proxy_executor,
            bool initialization
        ) {
            std::unordered_map<std::string, AtenTensorHandle> folded_constants_map;
            std::vector<AtenTensorHandle> output_handles;
            // build up output_handles over here.
            _const_run_impl(output_handles, stream, proxy_executor);
            // build up folded_constants_map
            return folded_constants_map;
        }
        """

        self.prefix.splice(f"""
            std::unordered_map<std::string, AtenTensorHandle> {self.aoti_model_class_name}::const_run_impl(
                DeviceStreamType stream,
                AOTIProxyExecutorHandle proxy_executor,
                bool initialization
            ) {{
            """)
        if not config.aot_inductor.use_runtime_constant_folding:
            self.prefix.splice("""
                    if (!initialization) {
                        std::cerr << "[WARNING] Calling constant_folding in model, but compiled with config: "
                                  << "aot_inductor.use_runtime_constant_folding=False\\n";
                    }
                    return {};
                }
                """)
            return

        with self.prefix.indent():
            # This is a mapping to the index of constant folding graph's output
            const_index_mapping: list[tuple[int, str] | None] = [None] * len(
                V.graph.const_output_index
            )
            for idx, (name, _) in enumerate(V.graph.constants.items()):
                if name in V.graph.const_output_index:
                    const_index_mapping[V.graph.const_output_index[name]] = (idx, name)  # type: ignore[call-overload]
            if None in const_index_mapping:
                raise AssertionError(
                    "Not all constant gets mapped for constant folding graph."
                )

            self.prefix.writeline(f"""
                std::unordered_map<std::string, AtenTensorHandle> folded_constants_map;
                folded_constants_map.reserve({len(const_index_mapping)});
                std::vector<AtenTensorHandle> output_handles({len(const_index_mapping)});
                """)

            self.prefix.splice("""
                // The below assignment of output_handles to constants is not used directly.
                // It's only used to memo the correspondence of handle and constants.
                """)

            for output_idx, (const_idx, _) in enumerate(const_index_mapping):  # type: ignore[misc]
                self.prefix.writeline(
                    f"output_handles[{output_idx}] = constants_->at({const_idx});"
                )

            self.prefix.writeline(
                "_const_run_impl(output_handles, stream, proxy_executor);"
            )

            for output_idx, (_, const_name) in enumerate(const_index_mapping):  # type: ignore[misc]
                self.prefix.writeline(
                    f'folded_constants_map["{const_name}"] = output_handles[{output_idx}];'
                )
            self.prefix.writeline("return folded_constants_map;")

        self.prefix.writeline("}")

    def generate(self, is_inference):
        with dynamo_timed("CppWrapperCpu.generate", log_pt2_compile_event=True):
            self.write_wrapper_decl()
            return super().generate(is_inference)

    def _codegen_aoti_model_class(self):
        """Emit AOTI model class, constructor, and const_run driver into self.prefix."""
        self.prefix.writeline("namespace torch::aot_inductor {")
        self.codegen_model_kernels()
        self.codegen_model_constructor()
        self.codegen_const_run_driver()
        self.prefix.writeline("} // namespace torch::aot_inductor")
        self.prefix.writeline("using namespace torch::aot_inductor;")

    def finalize_prefix(self):
        prior = self.prefix

        # Build AOTI model class into a temporary buffer (AOTI-only content).
        # _codegen_aoti_model_class calls methods that write to self.prefix,
        # so redirect self.prefix to the temporary buffer during the call.
        aot_mode_decls = IndentedBuffer()
        if V.graph.aot_mode and not V.graph.is_const_graph:
            with self._target_buf("prefix", aot_mode_decls):
                self._codegen_aoti_model_class()
        elif not V.graph.is_const_graph and self.initialized_kernels:
            # JIT cpp_wrapper: emit extern "C" decls for kernels (CUTLASS,
            # ROCm CK) whose precompiled .so files are linked into the
            # wrapper via extra_flags.
            self.codegen_initialized_kernel_decls()

        # Reset self.prefix and write shared cache decls + CPU triton content.
        self.prefix = make_codegen_buffer()
        for dtype in self.used_cached_dtypes:
            self.prefix.writeline(f"CACHE_TORCH_DTYPE({dtype});")
        for device in self.used_cached_devices:
            self.prefix.writeline(f"CACHE_TORCH_DEVICE({device});")
        for layout in self.used_cached_layouts:
            self.prefix.writeline(f"CACHE_TORCH_LAYOUT({layout});")
        for memory_format in self.used_cached_memory_formats:
            self.prefix.writeline(f"CACHE_TORCH_MEMORY_FORMAT({memory_format});")

        # Includes are needed whenever a kernel was *defined* (the model
        # kernels class references `CpuTritonLauncherFn`); `call_<k>` bodies
        # only for kernels that were actually *called*.
        if self._cpu_triton_kernel_names:
            self._write_cpu_triton_runtime_includes(self.prefix)
        if self._cpu_triton_call_wrappers:
            for wrapper in self._cpu_triton_call_wrappers.values():
                self.prefix.writeline("\n")
                wrapper.generate(self)

        # aot_mode_decls is AOTI-only; splice_aot routes correctly across
        # all three modes (no-op on plain IndentedBuffer in pure-JIT).
        self.prefix.splice_aot(aot_mode_decls)
        self.prefix.splice(prior)

    @staticmethod
    def _write_cpu_triton_runtime_includes(prefix: IndentedBuffer) -> None:
        """One-time includes/guards needed by emitted CPU Triton wrappers."""
        prefix.writeline("// CPU AOTI Triton kernel wrappers")
        prefix.writeline("#ifdef _WIN32")
        prefix.writeline(
            '#error "CPU AOTI Triton kernels are not supported on Windows"'
        )
        prefix.writeline("#endif")
        prefix.writeline("#include <mutex>")
        prefix.writeline("#include <torch/csrc/inductor/aoti_runtime/utils.h>")
        prefix.writeline(
            "#include <torch/csrc/inductor/aoti_runtime/cpu_triton_runtime_wrappers.h>"
        )

    @staticmethod
    def _stringify_cpu_triton_call_arg(
        arg: str | bool | int | float | SymbolicCallArg | sympy.Expr,
    ) -> str:
        """Render a Triton kernel call argument as a C++ expression."""
        if isinstance(arg, str):
            return arg
        if isinstance(arg, bool):
            return "true" if arg else "false"
        if isinstance(arg, (int, float, SymbolicCallArg)):
            return str(arg)
        return cexpr(V.graph.sizevars.simplify(arg))

    def _define_kernel_helper(
        self,
        kernel_name: str,
        kernel_body: str,
        metadata: str | None = None,
        gpu: bool = False,
        cpp_definition: str | None = None,
        # Ignored: a C++ wrapper compiles each Triton kernel from its source string, not
        # from a module-level def (see defines_triton_kernels_as_code). Accepted to keep
        # one signature across _define_kernel_helper implementations.
        standalone: bool = False,
        autotune_body: str | None = None,
    ):
        # Misnomer: `gpu` actually means "is this a Triton kernel?"
        if gpu:
            # Register as a CPU Triton kernel and let the autotune block
            # compile it; the C++ wrapper is emitted later in finalize_prefix.
            self._cpu_triton_kernel_names.add(kernel_name)
            if config.triton.autotune_at_compile_time:
                PythonWrapperCodegen._define_kernel_helper(
                    self, kernel_name, kernel_body, metadata, gpu, cpp_definition
                )
            return
        if cpp_definition is not None:
            self.needs_vec_isa = True
            self.header.splice(cpp_definition)
            self.kernel_declarations.splice(f"\n{kernel_body}\n")
        else:
            self.header.splice(f"\n{kernel_body}\n")

    def codegen_scalar_to_tensor(self, output: str):
        name = f"scalar_to_tensor_{next(self.scalar_to_tensor_id)}"
        self.wrapper_call.writeline(
            f"RAIIAtenTensorHandle {name} = scalar_to_tensor_handle({output});"
        )
        return name

    def codegen_tensor_item(
        self, dtype: torch.dtype, tensor: str, scalar: str, indented_buffer=None
    ):
        dtype_str = str(dtype).split(".")[-1]
        writer = indented_buffer or self

        if dtype == torch.float16 or dtype == torch.bfloat16:
            scalar_tmp = f"{scalar}_tmp"
            writer.writeline(f"{DTYPE_TO_CPP[dtype]} {scalar_tmp};")
            writer.writeline(
                f"AOTI_TORCH_ERROR_CODE_CHECK(aoti_torch_item_{dtype_str}({tensor}, &{scalar_tmp}));"
            )
            writer.writeline(f"float {scalar} = float({scalar_tmp});")
        else:
            writer.writeline(f"{DTYPE_TO_CPP[dtype]} {scalar};")
            writer.writeline(
                f"AOTI_TORCH_ERROR_CODE_CHECK(aoti_torch_item_{dtype_str}({tensor}, &{scalar}));"
            )

    @staticmethod
    def output_aliases_constant(output: str, output_buffer: ir.IRNode) -> bool:
        # NOTE(return_constant): When an output is or aliases a model constant,
        # we must return a clone rather than releasing the handle, because
        # constants are owned by the model container (or an external owner),
        # shared across model instances and reused across runs, so ownership
        # cannot pass to the caller.
        #
        # IR views of a constant already resolve to its name, but fallback view
        # ops (e.g. under fallback_by_default) alias their input without an IR
        # view in between. Unlike borrow_escaping_buffers, this only follows
        # direct alias edges (get_inputs_that_alias_output) so constants passed
        # to non-aliasing subgraphs are not needlessly cloned.
        if output in V.graph.constants:
            return True
        name = output_buffer.maybe_get_name()
        if not name:
            return False
        seen: OrderedSet[str] = OrderedSet()
        pending = [name]
        while pending:
            cur = pending.pop()
            if cur in seen:
                continue
            seen.add(cur)
            if cur in V.graph.constants:
                return True
            buf = V.graph.try_get_buffer(cur)
            if isinstance(buf, ir.Buffer):
                pending.extend(buf.get_inputs_that_alias_output())
        return False

    def generate_return(self, output_refs: list[str]):
        self._end_call_site_record()
        output2idx: dict[str, int] = {}

        # If any output ref represents an rvalue tensor, materialize it to an lvalue
        # RAIIAtenTensorHandle first.  This prevents situations where the code for the
        # rvalue tensor references tensor handles whose contents are modified below.
        output_refs = [
            self.create_tmp_raii_handle_var_if_needed(o, self.wrapper_call)
            for o in output_refs
        ]

        for idx, output in enumerate(output_refs):
            if output == "nullptr":
                continue

            output_buffer = V.graph.graph_outputs[idx]
            is_constant_buffer = self.output_aliases_constant(output, output_buffer)

            if isinstance(output_buffer, ir.ShapeAsConstantBuffer):
                # Need to wrap scalar into tensor as the main function returns a vector of tensors
                output_tensor = self.codegen_scalar_to_tensor(output)
                self.wrapper_call.writeline(
                    f"output_handles[{idx}] = {output_tensor}.release();"
                )
                continue

            if is_constant_buffer:
                # See NOTE(return_constant) above. A constant-folding output can be
                # a non-dense view (e.g. a transposed weight slice) that kernels were
                # compiled against, so the clone must keep its strides.
                self.wrapper_call.writeline(
                    "AOTI_TORCH_ERROR_CODE_CHECK("
                    f"aoti_torch_clone_preserve_strides({output}, &output_handles[{idx}]));"
                )
            else:
                if output in output2idx:
                    src_idx = output2idx[output]
                    self.wrapper_call.writeline(
                        f"output_handles[{idx}] = output_handles[{src_idx}];"
                    )
                else:
                    self.wrapper_call.writeline(
                        f"output_handles[{idx}] = {output}.release();"
                    )

            if output not in output2idx:
                output2idx[output] = idx

    def _codegen_entry_impl_prologue(self):
        """Hook for subclasses to emit code at the top of inductor_entry_impl,
        before the GIL is released. Default no-op."""
        if config.triton.debug_sync_graph:
            self.generate_debug_sync(self.prefix)

    def generate_before_suffix(self, result):
        # Close the entry function. In dual-wrapper-mode `result` is the JIT side;
        # the AOTI side close is emitted by _generate_end_aoti.
        if V.graph.aot_mode and not V.graph.is_dual_wrapper_mode:
            entry = "_const_run_impl" if V.graph.is_const_graph else "run_impl"
            result.writeline(f"}} // {self.aoti_model_class_name}::{entry}")
        else:
            result.writeline("} // inductor_entry_impl")

    def _generate_end_aoti(self, result):
        """Close AOTI namespace. In dual-wrapper-mode, also assemble the
        AOTI source string from `.aot` buffers into self._aot_output; the
        input `result` is the JIT side and is left untouched in that case.
        """
        if V.graph.is_dual_wrapper_mode:
            if not isinstance(self.header, DualIndentedBuffer):
                raise AssertionError(
                    f"expected DualIndentedBuffer, got {type(self.header)}"
                )
            if not isinstance(self.prefix, DualIndentedBuffer):
                raise AssertionError(
                    f"expected DualIndentedBuffer, got {type(self.prefix)}"
                )
            if not isinstance(self.wrapper_call, DualIndentedBuffer):
                raise AssertionError(
                    f"expected DualIndentedBuffer, got {type(self.wrapper_call)}"
                )
            aot_result = IndentedBuffer()
            aot_result.splice(self.header.aot)
            aot_result.splice(self.prefix.aot)
            with aot_result.indent():
                aot_result.splice(self.wrapper_call.aot)
            entry = "_const_run_impl" if V.graph.is_const_graph else "run_impl"
            aot_result.writeline(f"}} // {self.aoti_model_class_name}::{entry}")
            aot_result.splice(self.suffix)
            if not V.graph.is_const_graph:
                aot_result.writeline("} // namespace torch::aot_inductor\n\n\n")
            self._aot_output = aot_result.getvalue()
        elif not V.graph.is_const_graph:
            result.writeline("} // namespace torch::aot_inductor\n\n\n")

    def _generate_end_jit(self, result):
        """Close JIT C++ block and emit Python wrapper for loading/calling."""
        if config.cpp_wrapper_build_separate:
            # Close the wrapper code block, then write any kernel definitions.
            result.splice('"""\n)')
            if self.kernel_declarations:
                result.splice('\nkernel_src = (\nr"""')
                result.splice(self.kernel_declarations.getvalue())
                result.splice('"""\n)')
            else:
                result.splice("""
                    kernel_src = ''
                    """)
        else:
            # Merge main code and kernel code
            result.splice(self.kernel_declarations.getvalue())
            self.kernel_declarations.clear()
            # Close the wrapper code block
            result.splice('"""\n)')

        if config.cpp_wrapper_build_separate:
            kernel_code = "kernel_src"
            needs_vec_isa = "False"
            kernel_needs_vec_isa = str(self.needs_vec_isa)
        else:
            kernel_code = "None"
            needs_vec_isa = str(self.needs_vec_isa)
            kernel_needs_vec_isa = "None"
        # Link any precompiled kernel .so files (CUTLASS, ROCm CK) into the
        # wrapper. The .so files are built without -Wl,-soname, so passing
        # their absolute paths positionally to the linker encodes them as
        # absolute DT_NEEDED entries that resolve at module load (same
        # mechanism HalideCodeCache uses for its standalone runtime).
        extra_flags_repr = repr(tuple(self.external_kernel_libs))
        # Cpp entry function for JIT with cpp wrapper
        result.splice(f"""
            inductor_entry = CppWrapperCodeCache.load_pybinding(
                argtypes=["std::vector<AtenTensorHandle>"],
                main_code=cpp_wrapper_src,
                device_type="{self.device}",
                needs_vec_isa={needs_vec_isa},
                kernel_needs_vec_isa={kernel_needs_vec_isa},
                num_outputs={len(V.graph.graph_outputs)},
                kernel_code={kernel_code},
                extra_flags={extra_flags_repr},
            )
            """)

        input_python_indices = [
            idx
            for idx, value in enumerate(V.graph.graph_inputs.values())
            if isinstance(
                value,
                (ir.TorchBindObject, ir.GeneratorState, ir.OpaqueObjectState),
            )
        ]
        python_only_input_indices = (
            "set()"
            if not input_python_indices
            else "{" + ", ".join(map(str, input_python_indices)) + "}"
        )
        wrapper_body = f"""
                    python_only_input_indices = {python_only_input_indices}
                    input_tensors = []
                    input_handle_positions = []
                    # Preserve graph input slots: Python-only inputs stay None
                    # and are unpacked as nullptrs by the JIT cpp wrapper.
                    input_handles = [None] * len(args)
                    for idx, arg in enumerate(args):
                        if idx in python_only_input_indices:
                            continue
                        input_handle_positions.append(idx)
                        input_tensors.append(
                            arg if isinstance(arg, torch.Tensor) else torch.tensor(arg, device='cpu')
                        )
        """
        if V.graph.constants:
            # Append constants to the input args for cpp wrapper.
            # Python wrapper directly gets the value inside the wrapper call
            # as a global variable passed when calling exec(code, mod.__dict__, mod.__dict__).
            # For cpp wrapper, we need to pass this python value to the inductor_entry_impl function explicitly.
            if not all(
                isinstance(v, torch.Tensor) for v in list(V.graph.constants.values())
            ):
                raise AssertionError("Expect all constants to be Tensor")
            constants_str = f"[{', '.join(V.graph.constants.keys())}]"
            wrapper_body += f"""
                    constants_tensor = {constants_str}
                    constants_start_idx = len(input_handles)
                    input_handles.extend([None] * len(constants_tensor))
                    input_handle_positions.extend(
                        range(constants_start_idx, constants_start_idx + len(constants_tensor))
                    )
                    input_tensors.extend(constants_tensor)
            """
        # Convert vector of at::Tensor to vector of AtenTensorHandle.
        # If we pass at::Tensor, the compilation will be too slow.
        wrapper_body += """
                    packed_input_handles = torch._C._aoti.unsafe_alloc_void_ptrs_from_tensors(input_tensors)
                    for idx, handle in zip(input_handle_positions, packed_input_handles):
                        input_handles[idx] = handle
        """
        # Release the inputs for memory reuse.
        wrapper_body += """
                    args.clear()
                    del input_handle_positions
                    del packed_input_handles
                    del input_tensors
        """

        # unwrap output tensor back to python scalar
        if all(x for x in self.output_is_tensor.values()):
            # If no ShapeAsConstantBuffer in the output, directly return the output as tensors
            outputs_str = "output_tensors"
        else:
            outputs = [
                (
                    f"output_tensors[{i}]"
                    if self.output_is_tensor[i]
                    else f"output_tensors[{i}].item()"
                )
                for i in range(len(V.graph.graph_outputs))
            ]
            outputs_str = f"[{', '.join(outputs)}]"
        wrapper_body += f"""
                    output_handles = f(input_handles)
                    output_tensors = torch._C._aoti.alloc_tensors_by_stealing_from_void_ptrs(output_handles)
                    return {outputs_str}
        """

        # Wrap the func to support setting result._boxed_call = True
        result.splice(f"""
            def _wrap_func(f):
                def g(args):
                    {wrapper_body}
                return g

            call = _wrap_func(inductor_entry)
            """)

    def generate_end(self, result):
        """Generates the end of the code block, and any code needed to call it."""
        if V.graph.aot_mode:
            self._generate_end_aoti(result)
        else:
            self._generate_end_jit(result)

    @staticmethod
    def get_c_shim_func_name(kernel: str, device: str) -> str:
        if kernel.startswith("aoti_torch_"):
            return kernel

        if "::" not in kernel:
            raise AssertionError(
                "Cpp kernel name: " + kernel + " does not contain '::'"
            )
        kernel_tokens = kernel.split("::")
        kernel_suffix = kernel_tokens[-1]
        if kernel_suffix == "call":
            kernel_suffix = kernel_tokens[-2]

        shim_fn = f"aoti_torch_{device}_{kernel_suffix}"
        return shim_fn

    def generate_c_shim_extern_kernel_call(
        self,
        kernel: str,
        args: list[str],
        device: str,
        *,
        debug_args: list[str] | None = None,
        stack_traces: OrderedSet[str] | None = None,
        profiling_args: Sequence[str | None] | None = None,
        output_handle: str | None = None,
        tunable_dyn_dims_mask: tuple[bool, bool, bool, bool] | None = None,
    ) -> None:
        """debug_args kwarg allows CppWrapperCpuArrayRef to pass in wrapped arguments in
        place of args while preserving debug printer output."""
        _ = tunable_dyn_dims_mask
        # We can do this unconditionally, since we cache this call.
        self.add_device_include(device)

        debug_printer_manager = V.graph.wrapper_code.debug_printer
        debug_printer_manager.set_printer_args(
            debug_args if debug_args is not None else args, kernel, None, None, "extern"
        )
        enable_kernel_profile = kernel_profile_enabled()
        enable_kernel_context_guard = (
            enable_kernel_profile and config.cpp.enable_kernel_context_guard
        )
        with debug_printer_manager:
            shim_fn = self.get_c_shim_func_name(kernel, device)
            shim_fn_codes = [
                f"AOTI_TORCH_ERROR_CODE_CHECK({shim_fn}({', '.join(args)}));"
            ]
            if enable_kernel_profile:
                call_code = shim_fn_codes[0]
                stack_trace_str = ""
                if enable_kernel_context_guard:
                    stack_trace_str = 'R"('
                    if stack_traces:
                        for stack_trace in stack_traces:
                            for line in stack_trace.split("\n"):
                                stack_trace_str += f"\n{line}"
                            stack_trace_str += "\n"
                    stack_trace_str += ')"'

                has_profiling_inputs = profiling_args or output_handle
                if has_profiling_inputs:
                    # Generate IValue conversions so that tensor shapes
                    # and scalar types are recorded by the profiler.
                    ivalue_lines, inputs_vec_var = _profiling_ivalue_lines(
                        shim_fn, profiling_args or (), output_handle
                    )

                    shim_fn_codes = ["{", *ivalue_lines]
                    if enable_kernel_context_guard:
                        shim_fn_codes.append(
                            f"""KernelContextGuard _ctx("{shim_fn}", {stack_trace_str});"""
                        )
                    shim_fn_codes.extend(
                        [
                            f"""RAIIAtenRecordFunctionHandle record_{shim_fn}_("{shim_fn}", nullptr, {inputs_vec_var});""",
                            call_code,
                            "}",
                        ]
                    )
                else:
                    shim_fn_codes = ["{"]
                    if enable_kernel_context_guard:
                        shim_fn_codes.append(
                            f"""KernelContextGuard _ctx("{shim_fn}", {stack_trace_str});"""
                        )
                    shim_fn_codes.extend(
                        [
                            f"""RAIIAtenRecordFunctionHandle record_{shim_fn}_("{shim_fn}", nullptr);""",
                            call_code,
                            "}",
                        ]
                    )
            self.writelines(shim_fn_codes)

    def generate_c_shim_extern_kernel_alloc(
        self, extern_kernel: ir.ExternKernelAlloc, args: list[str]
    ) -> None:
        # registered output buffer name
        name = extern_kernel.name
        output_handle_name = f"{name}_handle"
        is_inplace = (
            isinstance(extern_kernel.op_overload, torch._ops.OpOverload)
            and torch.Tag.inplace_view in extern_kernel.op_overload.tags
        )

        if not is_inplace:
            self.writeline(f"AtenTensorHandle {output_handle_name};")
            args = [*args, f"&{output_handle_name}"]

        device = d.type if (d := extern_kernel.get_device()) else self.device

        # profiling_args is consumed only inside the C shim's
        # enable_kernel_profile branch, so build it only when profiling is on.
        profiling_args = None
        if kernel_profile_enabled():
            profiling_args = _get_profiling_args(extern_kernel)
        self.generate_c_shim_extern_kernel_call(
            extern_kernel.get_kernel_name(),
            args,
            device,
            profiling_args=profiling_args,
            tunable_dyn_dims_mask=extern_kernel.tunable_dyn_dims_mask,
        )

        if extern_kernel.python_kernel_name in (
            "torch.ops._c10d_functional.all_reduce_.default",
            "torch.ops._c10d_functional.wait_tensor.default",
        ):
            # all_reduce_ is an inplace op and its returned tensor is not used anywhere.
            # wait_tensor returns its input without any modification and the returned tensor is not used anywhere.
            # In both cases, we can immediately delete the returned AtenTensorHandle to reduce its lifetime.
            self.writeline(
                f"AOTI_TORCH_ERROR_CODE_CHECK(aoti_torch_delete_tensor_object({output_handle_name}));"
            )
        elif not is_inplace:
            self.writeline(f"RAIIAtenTensorHandle {name}({output_handle_name});")

    def _generate_extern_kernel_alloc_helper(self, extern_kernel, args):
        if getattr(extern_kernel, "outputs", None):
            # ir.ExternKernelAlloc may have outputs if it returns a tuple
            self.generate_c_shim_fallback_kernel(extern_kernel, args)
        else:
            self.generate_c_shim_extern_kernel_alloc(extern_kernel, args)

    def generate_c_shim_fallback_kernel(
        self, fallback_kernel: ir.FallbackKernel, args: list[str]
    ) -> None:
        # profiling_args is consumed only inside the C shim's
        # enable_kernel_profile branch, so build it only when profiling is on.
        profiling_args = None
        if kernel_profile_enabled():
            profiling_args = _get_profiling_args(fallback_kernel)

        output_args = []
        output_raii_handles = []
        output_name_base = fallback_kernel.get_name()
        for idx, output in enumerate(fallback_kernel.outputs):
            if isinstance(output, ir.MultiOutput):
                # TODO: handle integer output (e.g., as in attention)
                name = f"{output.get_name()}"
                output_handle_name = f"{name}_handle"
                if output.indices:
                    if output.indices[0][1] != idx:
                        raise AssertionError(
                            f"expected {output.indices[0][1]=} == {idx=} for {output_name_base=}"
                        )
                self.writeline(f"AtenTensorHandle {output_handle_name};")
                output_args.append(f"&{output_handle_name}")
                output_raii_handles.append(
                    f"RAIIAtenTensorHandle {name}({output_handle_name});"
                )
            elif isinstance(output, int):
                output_name = f"{output_name_base}_{idx}"
                self.writeline(f"int64_t {output_name} = {output};")
                output_args.append(f"&{output_name}")
            elif isinstance(output, sympy.Expr):
                output_name = f"{output_name_base}_{idx}"
                self.writeline(f"auto {output_name} = {cexpr(output)};")
                output_args.append(f"&{output_name}")
            elif output is None:
                output_args.append("nullptr")
            else:
                raise NotImplementedError(f"unsupported type of {output=}")
        args = args + output_args
        device = d.type if (d := fallback_kernel.get_device()) else self.device

        self.generate_c_shim_extern_kernel_call(
            fallback_kernel.cpp_kernel_name,  # type: ignore[arg-type]
            args,
            device,
            profiling_args=profiling_args,
            tunable_dyn_dims_mask=fallback_kernel.tunable_dyn_dims_mask,
        )
        for raii_handle in output_raii_handles:
            self.writeline(raii_handle)

    def _generate_extern_kernel_out_helper(
        self,
        kernel: str,
        out: str,
        out_view: str | None,
        args: list[str],
        device: str,
        stack_traces: OrderedSet[str] | None = None,
        profiling_args: Sequence[str | None] | None = None,
        tunable_dyn_dims_mask: tuple[bool, bool, bool, bool] | None = None,
    ) -> None:
        if out_view:
            out_name = f"{out}_as_strided"
            self.writeline(f"auto {out_name} = {out_view};")
            args.insert(0, out_name)
        else:
            out_name = out
            args.insert(0, out)

        self.generate_c_shim_extern_kernel_call(
            kernel,
            args,
            device,
            stack_traces=stack_traces,
            profiling_args=profiling_args,
            output_handle=out_name,
            tunable_dyn_dims_mask=tunable_dyn_dims_mask,
        )

    def _get_scatter_reduce_enum(self, reduce):
        # Follow aten/src/ATen/native/ReductionType.h:get_operator_enum
        get_operator_enum = {"add": "sum", "multiply": "prod"}
        if reduce in get_operator_enum:
            reduce = get_operator_enum[reduce]

        return reduce

    def _generate_scatter_fallback_args(self, inputs: Sequence[Any]) -> list[str]:
        return [str(x) for x in inputs]

    def _generate_scatter_fallback(
        self,
        output,
        inputs,
        cpp_kernel_name,
        python_kernel_name,
        src_is_tensor,
        reduce,
        kwargs,
        device,
    ):
        reduce = self._get_scatter_reduce_enum(reduce)

        # call the ABI shim function instead of the ATen one
        self.add_device_include(device)
        cpp_kernel_name = self.scatter_fallback_kernel_name(
            self.get_c_shim_func_name(cpp_kernel_name, device)
        )
        # str(output) ensures that CppWrapperCpuArrayRef borrows the output tensor
        args_wrapped = self._generate_scatter_fallback_args((str(output), *inputs))
        # Wrap in AOTI_TORCH_ERROR_CODE_CHECK so a shim failure
        # surfaces instead of being silently swallowed.
        line = f"{cpp_kernel_name}({','.join(args_wrapped)}"

        if python_kernel_name.startswith("aten.scatter_reduce"):
            line += f", {','.join(kwargs)}"
        elif src_is_tensor:
            if reduce:
                line += f", {V.graph.wrapper_code.val_to_arg_str(reduce)}"
        elif reduce is not None:
            raise AssertionError(
                "Expect reduce to be None for aten.scatter_ with scalar src"
            )
        line += ")"
        self.writeline(f"AOTI_TORCH_ERROR_CODE_CHECK({line});")

    def _generate_index_put_fallback(self, kernel, x, indices, values, accumulate):
        # TODO: update aoti_torch_index_put_out in ir.py to use autogen out version
        # See the comment in codegen_reinterpret_view about why having something like
        # RAIIAtenTensorHandle(tmp_tensor_handle_2) in a tmp array can cause the corresponding
        # tensor prematurely deallocated, thus the temporary array trick here.
        indices_str = self._generate_temporary_array_pointer(
            "AtenTensorHandle", indices
        )
        args = [
            x,
            indices_str,
            str(len(indices)),
            values,
            accumulate,
        ]
        args.insert(0, x)  # set x as the output tensor, this fallback mutates x.
        # Wrap in AOTI_TORCH_ERROR_CODE_CHECK so a shim failure surfaces instead
        # of being silently swallowed.
        self.writeline(f"AOTI_TORCH_ERROR_CODE_CHECK({kernel}({', '.join(args)}));")

    def add_benchmark_harness(self, output):
        if V.graph.aot_mode:
            return
        super().add_benchmark_harness(output)

    def _extract_divisors_from_expr(
        self, expr: sympy.Expr
    ) -> list[tuple[sympy.Expr, str]]:
        """
        Walk the sympy expression and extract all divisors/modulos from
        FloorDiv, CleanDiv, Mod, and ModularIndexing nodes.

        Returns a list of (divisor_expr, operation_name) tuples for divisors
        that are not constant positive integers (which cannot be zero).
        """
        divisors: list[tuple[sympy.Expr, str]] = []
        seen: OrderedSet[str] = OrderedSet()

        def is_constant_nonzero(e: sympy.Expr) -> bool:
            """Check if expression is a constant that cannot be zero."""
            if isinstance(e, sympy.Integer):
                return int(e) != 0
            if isinstance(e, sympy.Number):
                return float(e) != 0
            return False

        def maybe_add_divisor(divisor: sympy.Expr, op_name: str) -> None:
            """Add divisor to list if it could potentially be zero."""
            if not is_constant_nonzero(divisor):
                key = str(divisor)
                if key not in seen:
                    seen.add(key)
                    divisors.append((divisor, op_name))

        def walk(e: sympy.Expr) -> None:
            if isinstance(e, (FloorDiv, CleanDiv)):
                _, div = e.args
                maybe_add_divisor(div, "floor division")
            elif isinstance(e, Mod):
                _, mod = e.args
                maybe_add_divisor(mod, "modulo")
            elif isinstance(e, ModularIndexing):
                _, div, mod = e.args
                maybe_add_divisor(div, "modular indexing division")
                maybe_add_divisor(mod, "modular indexing modulo")

            # Recurse into arguments
            if hasattr(e, "args"):
                for arg in e.args:
                    if isinstance(arg, sympy.Expr):
                        walk(arg)

        walk(expr)
        return divisors

    def codegen_cpp_sizevar(self, x: sympy.Expr, *, simplify: bool = True) -> str:
        maybe_simplified_x = V.graph.sizevars.simplify(x) if simplify else x
        # In AOT mode, emit runtime checks for potential division/modulo by zero
        # to prevent SIGFPE crashes when symbolic tensor shapes can be 0.
        if V.graph.aot_mode:
            for divisor, op_name in self._extract_divisors_from_expr(
                maybe_simplified_x
            ):
                self.write_assert_div_by_zero(cexpr(divisor), op_name)
        return cexpr(maybe_simplified_x)

    def _codegen_assert_div_by_zero(
        self, code: IndentedBuffer, divisor_str: str, op_name: str
    ) -> None:
        """Emit one div-by-zero AOTI check to `code` (replay-phase target).

        Uses writeline_aot so the check is routed to the AOTI side only in
        dual-wrapper mode; on plain buffers writeline_aot has the expected
        single-stream behavior (AotOnlyBuffer delegates to writeline, plain
        IndentedBuffer is a no-op).
        """
        code.writeline_aot(
            f'AOTI_TORCH_CHECK({divisor_str} != 0, "Integer {op_name} by zero");'
        )

    def codegen_sizevar(self, x: sympy.Expr) -> str:
        return self.codegen_cpp_sizevar(x)

    def codegen_tuple_access(self, basename: str, name: str, index: str) -> str:
        # in the abi_compatible mode, outputs are returned via arguments
        return name

    def codegen_shape_tuple(self, shape: Sequence[sympy.Expr]) -> str:
        parts = [*map(self.codegen_sizevar, shape)]
        if len(parts) == 0:
            return "{}"
        if len(parts) == 1:
            return f"{{{parts[0]}, }}"
        return f"{{{', '.join(parts)}}}"

    def ensure_size_computed(self, sym: sympy.Symbol):
        if isinstance(sym, sympy.Symbol) and symbol_is_type(sym, SymT.PRECOMPUTED_SIZE):
            if sym in self.computed_sizes:
                return
            self.computed_sizes.add(sym)
            expr = V.graph.sizevars.inv_precomputed_replacements[sym]
            self.writeline(f"int64_t {sym} = {cexpr(expr)};")

    def _generate_symbolic_call_arg_helper(
        self, arg: SymbolicCallArg, graph: GraphLowering, in_profile_scope: bool = False
    ) -> None:
        if in_profile_scope or (arg.inner, graph) not in self.kernel_numel_expr:
            # When inside a kernel profile {} scope block, we must always
            # redeclare since prior declarations from other scope blocks are
            # not visible. We intentionally skip adding to kernel_numel_expr
            # in that case because the block-scoped declaration won't be
            # visible at function scope either. At function scope, we declare
            # on first use and assign thereafter.
            if not in_profile_scope:
                self.kernel_numel_expr.add((arg.inner, graph))
            self.writeline(f"int64_t {arg.inner} = {cexpr(arg.inner_expr)};")
        else:
            self.writeline(f"{arg.inner} = {cexpr(arg.inner_expr)};")

    def _codegen_dynamic_scalar(self, node):
        (data,) = (t.codegen_reference() for t in node.inputs)
        self.codegen_tensor_item(node.inputs[0].get_dtype(), data, f"{node.sym}_raw")

        if len(node.keypath) == 0:
            self.writeline(f"auto {node.sym} = {node.sym}_raw;")
        elif len(node.keypath) == 1 and isinstance(node.keypath[0], ConvertIntKey):
            self.writeline(f"int64_t {node.sym} = {node.sym}_raw ? 1 : 0;")
        elif len(node.keypath) == 1 and isinstance(node.keypath[0], DivideByKey):
            # TODO: assert divisibility here
            self.writeline(
                f"int64_t {node.sym} = {node.sym}_raw / {node.keypath[0].divisor};"
            )
        else:
            raise AssertionError(f"unrecognized keypath {node.keypath}")

        # record in unbacked_symbol_decls so we won't generate a declaration of the symbol again
        self.unbacked_symbol_decls.add(str(node.sym))

    def codegen_dynamic_select_index(self, node, clamp):
        index_cpp_str = self.val_to_arg_str_for_prim_type(node.index, int)
        size_cpp_str = self.val_to_arg_str_for_prim_type(node.size, int)

        # codegen index
        sym = node.unbacked_offset_symbol
        index_str = (
            f"{index_cpp_str} < 0 ? {index_cpp_str} + "
            f"{self.val_to_arg_str_for_prim_type(node.size, int)}: {index_cpp_str}"
        )
        self.writeline(f"auto {sym}_index = {index_str};")
        index_str_clamped = (
            f"{sym}_index < 0 ? 0 : ({sym}_index > {size_cpp_str} ? {size_cpp_str} : {sym}_index)"
            if clamp
            else f"{sym}_index"
        )
        self.writeline(f"auto {sym}_index_clamped = {index_str_clamped};")
        self.writeline(
            f"auto {sym} = {self.val_to_arg_str_for_prim_type(node.base_offset, int)} + "
            f"{self.val_to_arg_str_for_prim_type(node.base_dim_stride, int)} * {sym}_index_clamped;"
        )
        # record in unbacked_symbol_decls so we won't generate a declaration of the symbol again
        self.unbacked_symbol_decls.add(str(sym))

    def codegen_dynamic_slice_size(self, node):
        start_cpp_str = self.val_to_arg_str_for_prim_type(node.start, int)
        end_cpp_str = self.val_to_arg_str_for_prim_type(node.end, int)
        size_cpp_str = self.val_to_arg_str_for_prim_type(node.size, int)
        step_cpp_str = self.val_to_arg_str_for_prim_type(node.step, int)
        sym = node.unbacked_size_symbol

        def codegen_clamp(index_str, start=True):
            suf = "st" if start else "en"
            index_ = f"{sym}_{suf}_index"
            self.writeline(
                f"int64_t {index_} = {index_str} < 0 ? {index_str} + {size_cpp_str} : {index_str};"
            )
            self.writeline(
                f"int64_t {sym}_{suf}_cl = {index_} < 0 ? 0 : ({index_} > {size_cpp_str} ? {size_cpp_str} : {index_});"
            )

        codegen_clamp(start_cpp_str, start=True)
        codegen_clamp(end_cpp_str, start=False)
        if node.step == 1:
            step_str = f"{sym}_en_cl - {sym}_st_cl"
        else:
            step_str = (
                f"({sym}_en_cl - {sym}_st_cl + {step_cpp_str} - 1) / {step_cpp_str}"
            )
        self.writeline(f"int64_t {sym}_with_step = {step_str};")
        self.writeline(f"int64_t {sym} = {sym}_with_step < 0 ? 0 : {sym}_with_step;")
        self.unbacked_symbol_decls.add(str(sym))

    def make_buffer_free(self, buffer):
        return (
            ""
            if isinstance(buffer.get_output_spec(), ir.MultiOutputLayout)
            or isinstance(buffer, ir.TMADescriptor)
            else f"{buffer.get_name()}.reset();"
        )

    def make_free_by_names(self, names_to_del: list[str]):
        return " ".join(f"{name}.reset();" for name in names_to_del)

    def codegen_free_unused_outputs(self, node: ir.ExternKernelAlloc) -> None:
        # Every multi-output extern kernel path declares an RAII handle per
        # tensor output, but the scheduler never schedules a free for outputs it
        # eliminated as dead, so they would otherwise stay alive until the
        # wrapper returns.
        unused = [
            out.get_name()
            for out in torch.utils._pytree.tree_leaves(node.outputs)
            if isinstance(out, ir.MultiOutput)
            and out.get_name() in V.graph.removed_buffers
        ]
        if unused:
            self.writeline(self.make_free_by_names(unused))

    def codegen_exact_buffer_reuse(self, old_name: str, new_name: str, del_line: str):
        return f"auto {new_name} = std::move({old_name});  // reuse"

    def generate_debug_sync(self, buffer):
        pass

    def generate_profiler_mark_wrapper_call(self, stack):
        self.wrapper_call.writeline(
            'RAIIAtenRecordFunctionHandle record_inductor_wrapper_call_("inductor_wrapper_call", nullptr);'
        )

    def generate_start_graph(self):
        pass

    def generate_end_graph(self):
        pass

    def generate_inf_and_nan_checker(self, nodes):
        for buf in nodes.get_names():
            # TODO: Add buf name directly into check_inf_and_nan.
            self.writeline(
                f"AOTI_TORCH_ERROR_CODE_CHECK(aoti_torch_check_inf_and_nan({buf}));"
            )

    def codegen_input_nan_asserts(self) -> None:
        self.wrapper_call.writeline("// make sure graph inputs are not nan/inf")
        for name, buf in self.get_graph_inputs().items():
            if isinstance(buf, (sympy.Expr, ir.TorchBindObject)):
                continue
            self.wrapper_call.writeline(
                f'AOTI_TORCH_ERROR_CODE_CHECK(aoti_torch_check_inf_and_nan("{name}", {name}));'
            )

    def _codegen_runtime_assert(self, code: IndentedBuffer, stmt: str) -> None:
        if V.graph.aot_mode:
            guarded = f"if (_check_aoti_runtime_check_inputs_env()) {{ {stmt} }}"
            if V.graph.is_dual_wrapper_mode:
                # The environment gate is AOTI-only. JIT mirrors the Python
                # wrapper and emits assertions selected by the compile-time
                # size_asserts/alignment_asserts configuration unconditionally.
                code.writeline_jit(stmt)
                code.writeline_aot(guarded)
            else:
                code.writeline(guarded)
        else:
            code.writeline(stmt)

    def _codegen_assert_size_stride(
        self,
        code: IndentedBuffer,
        name: str,
        size: str,
        stride: str,
        op_name: str,
        dtype: torch.dtype | None = None,
    ) -> None:
        if V.graph.aot_mode and V.graph.is_const_graph:
            return
        dtype_args = (
            f', {self.codegen_dtype(dtype)}, "{dtype}"' if dtype is not None else ""
        )
        stmt = f'assert_size_stride({name}, {size}, {stride}, "{op_name}"{dtype_args});'
        self._codegen_runtime_assert(code, stmt)

    def _codegen_assert_size_stride_grouped(
        self, code: IndentedBuffer, asserts: list[tuple[str, str, str]], op_name: str
    ) -> None:
        for name, size, stride in asserts:
            self._codegen_assert_size_stride(code, name, size, stride, op_name)

    def _codegen_assert_alignment(
        self, code: IndentedBuffer, name: str, alignment: int, op_name: str
    ) -> None:
        if V.graph.aot_mode and V.graph.is_const_graph:
            return
        stmt = f'assert_alignment({name}, {alignment}, "{op_name}");'
        if config.alignment_asserts_inputs and op_name == "input":
            code.writeline(stmt)
        else:
            self._codegen_runtime_assert(code, stmt)

    def codegen_device(self, device):
        device_str = device_to_aten(device.type)[5:].lower()  # remove "at::k"
        self.used_cached_devices.add(device_str)
        return f"cached_torch_device_type_{device_str}, {device.index or 0}"

    def codegen_device_idx(self, device, device_id):
        device_id = device_id.strip()
        if not V.graph.aot_mode:
            return device_id

        if device.type == V.graph.device_type and device.index is not None:
            # The primary compile-time device is relocatable via device_index at load.
            # Other explicit device indices must stay intact for cross-device copies.
            primary_device_idx = next(iter(V.graph.device_idxs), None)
            if primary_device_idx is not None and device.index != primary_device_idx:
                return device_id

        return "this->device_idx_"

    def codegen_dtype(self, dtype):
        dtype_str = str(dtype).split(".")[-1]
        self.used_cached_dtypes.add(dtype_str)
        return f"cached_torch_dtype_{dtype_str}"

    def codegen_layout(self, layout):
        layout_str = str(layout).split(".")[-1]
        self.used_cached_layouts.add(layout_str)
        return f"cached_torch_layout_{layout_str}"

    def codegen_memory_format(self, memory_format):
        memory_format_str = str(memory_format).split(".")[-1]
        self.used_cached_memory_formats.add(memory_format_str)
        return f"cached_torch_memory_format_{memory_format_str}"

    def codegen_int_array_var(
        self,
        int_array: str,
        writeline: Callable[..., None],
        known_statically=False,
        graph=None,  # for per-graph caching
    ) -> str:
        # Use id(graph) for caching to avoid circular references
        # Bound methods have transient IDs, so we use the ID of the bound object instead.
        writeline_target = (
            writeline.__self__ if hasattr(writeline, "__self__") else writeline
        )
        cache_key = (
            int_array,
            id(writeline_target),
            known_statically,
            id(graph) if graph else None,
        )
        if cache_key not in self.codegen_int_array_var_cache:
            # A cache hit emits no declaration, so the key must not alias a dead
            # target; see _int_array_writeline_targets.
            self._int_array_writeline_targets.append(writeline_target)
            self.codegen_int_array_var_cache[cache_key] = (
                self._codegen_int_array_var_impl(int_array, writeline, known_statically)
            )

        return self.codegen_int_array_var_cache[cache_key]

    def _codegen_int_array_var_impl(
        self,
        int_array: str,
        writeline: Callable[..., None],
        known_statically: bool,
    ) -> str:
        # Used for size/stride declaration
        #
        # Because the memory planning is done in two passes (see the implementation
        # of self.generate), the writeline behavior is different in the two passes.
        # As a result, the emitted int array declarations may appear in a later
        # position of the generated code, so the second pass codegen should not
        # reuse int array declarations generated in the first pass.
        # This is why writeline needs to explicitly passed in as a parameter.
        var = f"int_array_{next(self.int_array_id)}"
        ctype = "int64_t"
        if int_array == "{}":
            #  An array of unknown bound cannot be initialized with {}.
            if known_statically:
                if config.cpp.use_constexpr_for_int_array:
                    writeline(f"static constexpr {ctype} *{var}=nullptr;")
                else:
                    writeline(f"static const {ctype} *{var}=nullptr;")
            else:
                writeline(f"const {ctype} *{var}=nullptr;")
        else:
            if var not in self.declared_int_array_vars:
                self.declared_int_array_vars.add(var)
                if known_statically:
                    if config.cpp.use_constexpr_for_int_array:
                        writeline(f"static constexpr {ctype} {var}[] = {int_array};")
                    else:
                        writeline(f"static const {ctype} {var}[] = {int_array};")
                else:
                    writeline(f"const {ctype} {var}[] = {int_array};")
        return var

    def make_buffer_allocation(self, buffer):
        return self.make_allocation(
            buffer.get_name(),
            buffer.get_device(),
            buffer.get_dtype(),
            buffer.get_size(),
            buffer.get_stride(),
            V.graph.get_allocation_size(buffer),
            buffer.get_is_pinned(),
        )

    def make_allocation(
        self,
        name,
        device,
        dtype,
        shape,
        stride,
        allocation_shape=None,
        is_pinned=False,
        borrow=False,
    ):
        """Emit C++ to allocate a tensor handle via aoti_torch_empty_strided.

        Returns the RAIIAtenTensorHandle binding string; if the allocation
        shape differs from the logical shape, a follow-up aoti_torch_as_strided
        is emitted to reinterpret the handle.
        """
        if allocation_shape is None:
            allocation_shape = shape

        orig_stride = stride
        device_str = self.codegen_device(device)
        dtype_code = self.codegen_dtype(dtype)
        size = self.codegen_shape_tuple(shape)
        allocation_size = self.codegen_shape_tuple(allocation_shape)
        stride = self.codegen_shape_tuple(orig_stride)

        size_array_var = self.codegen_int_array_var(
            size,
            self.wrapper_call.writeline,
            known_statically=self.is_statically_known_list_of_ints(shape),
            graph=self.get_codegened_graph(),
        )

        if allocation_size != size:
            allocation_size_array_var = self.codegen_int_array_var(
                allocation_size,
                self.wrapper_call.writeline,
                known_statically=self.is_statically_known_list_of_ints(
                    allocation_shape
                ),
                graph=self.get_codegened_graph(),
            )
        else:
            allocation_size_array_var = size_array_var

        stride_array_var = self.codegen_int_array_var(
            stride,
            self.wrapper_call.writeline,
            known_statically=self.is_statically_known_list_of_ints(orig_stride),
            graph=self.get_codegened_graph(),
        )
        device_type, device_id = device_str.split(",")
        handle_name = f"{name}_handle"
        self.wrapper_call.writeline(f"AtenTensorHandle {handle_name};")
        pinned_str = "_pinned" if is_pinned else ""

        def _alloc_line(device_idx: str) -> str:
            args = ", ".join(
                [
                    str(len(shape)),
                    allocation_size_array_var,
                    stride_array_var,
                    dtype_code,
                    device_type,
                    device_idx,
                    f"&{handle_name}",
                ]
            )
            return f"AOTI_TORCH_ERROR_CODE_CHECK(aoti_torch_empty_strided{pinned_str}({args}));"

        # AOTI side: codegen_device_idx returns this->device_idx_ for the
        # primary device so the model honors runtime device assignment, but
        # keeps concrete indices for non-primary (cross-device) allocations.
        # JIT side (pure or dual mode's JIT) has no this->device_idx_ in scope,
        # so use the concrete graph device id.
        self.wrapper_call.writeline_aot(
            _alloc_line(self.codegen_device_idx(device, device_id))
        )
        self.wrapper_call.writeline_jit(_alloc_line(device_id))

        if allocation_size != size:
            old_handle_name, handle_name = handle_name, f"{name}_handle_restrided"
            self.wrapper_call.writeline(f"AtenTensorHandle {handle_name};")
            args = [
                old_handle_name,
                size_array_var,
                stride_array_var,
                f"&{handle_name}",
            ]
            self.wrapper_call.writeline(
                f"AOTI_TORCH_ERROR_CODE_CHECK(aoti_torch_as_strided({', '.join(args)}));"
            )
            self.wrapper_call.writeline(
                f"wrap_with_raii_handle_if_needed({old_handle_name});"
            )

        return f"RAIIAtenTensorHandle {name}({handle_name});"

    def codegen_alloc_from_pool(
        self, name, offset, dtype, shape, stride
    ) -> tuple[str, list[str]]:
        size = self.codegen_shape_tuple(shape)
        stride = self.codegen_shape_tuple(stride)
        tmp_name = f"tmp_tensor_handle_{next(self.tmp_tensor_id)}"
        args = [
            name,
            cexpr(offset),  # bytes not numel
            self.codegen_dtype(dtype),
            str(len(shape)),
            self.codegen_int_array_var(
                size, self.wrapper_call.writeline, graph=self.get_codegened_graph()
            ),
            self.codegen_int_array_var(
                stride, self.wrapper_call.writeline, graph=self.get_codegened_graph()
            ),
            f"&{tmp_name}",
        ]
        # We return the lines instead of writing here because writing here is bug prone.
        # If you write aoti_torch__alloc_from_pool lines, you must write the RAIIAtenTensorHandle
        # as well, otherwise you get memory leaks
        allocations_to_write = [
            f"AtenTensorHandle {tmp_name};",
            f"AOTI_TORCH_ERROR_CODE_CHECK(aoti_torch__alloc_from_pool({', '.join(args)}));",
        ]
        return f"RAIIAtenTensorHandle({tmp_name})", allocations_to_write

    def codegen_reinterpret_view(
        self,
        data,
        size,
        stride,
        offset,
        writeline: Callable[..., None],
        dtype=None,
    ) -> str:
        """Returns a newly-created, temporary RAII tensor handle containing the
        reinterpreted tensor data.  Callers of this function are responsible for saving
        the handle if persistent access is needed."""

        dim = str(len(size))
        original_offset = offset
        offset = self.codegen_sizevar(offset)
        call_strs = []
        final_tensor_str = None

        def create_reinterpret_call() -> str:
            args = [
                f"{data.get_name()}",
                dim,
                self.codegen_int_array_var(
                    self.codegen_shape_tuple(size),
                    writeline,
                    known_statically=self.is_statically_known_list_of_ints(size),
                    graph=self.get_codegened_graph(),
                ),
                self.codegen_int_array_var(
                    self.codegen_shape_tuple(stride),
                    writeline,
                    known_statically=self.is_statically_known_list_of_ints(stride),
                    graph=self.get_codegened_graph(),
                ),
                offset,
            ]
            return f"wrap_with_raii_handle_if_needed(reinterpret_tensor_wrapper({', '.join(args)}))"

        def create_dtypeview_call(reinterpret_call: str) -> tuple[str, list[str]]:
            tmp_AtenTensorHandle = f"tmp_{data.get_name()}_{next(self.tmp_tensor_id)}"
            tmp_call_strs = [f"AtenTensorHandle {tmp_AtenTensorHandle};"]
            device_name = data.layout.device.type
            dtypeview_function = f"aoti_torch_{device_name}_view_dtype"
            tmp_call_strs.append(
                f"AOTI_TORCH_ERROR_CODE_CHECK({dtypeview_function}"
                f"({reinterpret_call}, {self.codegen_dtype(dtype)}, &{tmp_AtenTensorHandle}));"
            )
            return f"RAIIAtenTensorHandle({tmp_AtenTensorHandle})", tmp_call_strs

        def create_new_tensor_handle() -> tuple[str, list[str]]:
            tmp_AtenTensorHandle = f"tmp_{data.get_name()}_{next(self.tmp_tensor_id)}"
            tmp_call_strs = [
                f"AtenTensorHandle {tmp_AtenTensorHandle};",
                f"AOTI_TORCH_ERROR_CODE_CHECK(aoti_torch_new_tensor_handle({data.get_name()}, &{tmp_AtenTensorHandle}));",
            ]
            return f"RAIIAtenTensorHandle({tmp_AtenTensorHandle})", tmp_call_strs

        same_layout, base_dtype = codegen_reinterpret_view_layout_match(
            data, size, stride, original_offset
        )

        if same_layout:
            # pure dtypeview
            if dtype is not None and dtype != base_dtype:
                final_tensor_str, tmp_call_strs = create_dtypeview_call(data.get_name())
            else:
                final_tensor_str, tmp_call_strs = create_new_tensor_handle()
            call_strs.extend(tmp_call_strs)
        else:
            # firstly create reinterpretview
            final_tensor_str = create_reinterpret_call()
            if dtype is not None and dtype != base_dtype:
                # wrap it with dtypeview
                final_tensor_str, tmp_call_strs = create_dtypeview_call(
                    final_tensor_str
                )
                call_strs.extend(tmp_call_strs)

        for line in call_strs:
            writeline(line)

        # NB, the return handle here represents a temporary tensor, which will be automatically
        # released.
        # Here's a sample usage in the cpp wrapper code:
        # ```
        # aoti_torch_addmm_out(
        #     buf1,
        #     arg1_1,
        #     RAIIAtenTensorHandle(tmp_tensor_handle_0),
        #     buf0,
        #     1L,
        #     1L));
        # ```
        # RAIIAtenTensorHandle(tmp_tensor_handle_0) will be released after the call to addmm_out.
        # This could be problematic when it's used in a different pattern, for example:
        # ````
        # AtenTensorHandle tensor_args[] = {RAIIAtenTensorHandle(tmp_tensor_handle_2), buf5, buf6};
        # aoti_torch_proxy_executor_call_function(..., tensor_args);
        # ````
        # RAIIAtenTensorHandle(tmp_tensor_handle_2) will be invalid when it's used in the latter
        # kernel call.
        #
        # This is solved by updating the proxy_executor invocation to
        # ```
        # aoti_torch_proxy_executor_call_function(...,
        #     std::array<AtenTensorHandle, 3>{
        #         RAIIAtenTensorHandle(tmp_tensor_handle_2), buf5, buf6
        #     }.cbegin()
        # );
        # ```
        return final_tensor_str

    def codegen_device_copy(self, src, dst, non_blocking: bool | str):
        """This function is overridden by cpp_wrapper_cpu_array_ref, so we don't need to
        handle cases where dst is not an AtenTensorHandle."""
        self.writeline(
            f"AOTI_TORCH_ERROR_CODE_CHECK(aoti_torch_copy_({dst}, {src}, {non_blocking}));"
        )

    def sync_d2h_copy(self, buffer_name: str) -> None:
        # TODO: add AOTI C API for event-based D2H copy synchronization
        pass

    def codegen_multi_output(self, node: ir.MultiOutput):
        # in the abi_compatible mode, outputs are retrieved by passing
        # output pointers, so we skip its codegen here.
        pass

    def codegen_subgraph_prefix(self, subgraph, outer_inputs, outer_outputs):
        if len(subgraph.graph.graph_inputs) != len(outer_inputs):
            raise AssertionError(
                f"expected len(subgraph.graph.graph_inputs) == len(outer_inputs), "
                f"got {len(subgraph.graph.graph_inputs)} and {len(outer_inputs)}"
            )

        for (inner_input, inner_input_val), outer_input in zip(
            subgraph.graph.graph_inputs.items(), outer_inputs
        ):
            if not isinstance(inner_input_val, ir.TensorBox):
                continue

            # in ABI-compatible mode, we copy the underlying at::Tensor of the conditional
            # input (outer_input) into another at::Tensor to be used as a subgraph input
            # (inner_input) in the nested scope. we can't std::move here, as the codegened
            # outer input may be an expression / rvalue (e.g., reinterpret_view(x)), so we
            # can't necessarily std::move it back to the origin (x).
            self.writeline(f"AtenTensorHandle {inner_input}_handle;")
            self.writeline(
                f"AOTI_TORCH_ERROR_CODE_CHECK(aoti_torch_assign_tensors_out({outer_input}, &{inner_input}_handle));"
            )
            self.writeline(f"RAIIAtenTensorHandle {inner_input}({inner_input}_handle);")

    def codegen_subgraph_suffix(self, subgraph, outer_inputs, outer_outputs):
        for inner_output, outer_output in zip(
            subgraph.graph.graph_outputs, outer_outputs
        ):
            src = inner_output.codegen_reference()
            if not isinstance(inner_output, ir.ShapeAsConstantBuffer):
                # in ABI-compatible mode, we need to std::move subgraph output (inner_output)
                # to the conditional output (outer_output), as RAIIAtenTensorHandle's copy
                # constructor is deleted.
                src = f"std::move({src})"
                # in case the outer_output carried a value
                # before (e.g., in the while_loop codegen)
                self.writeline(f"{outer_output}.reset();")
            self.writeline(f"{outer_output} = {src};")

    @staticmethod
    def _get_while_loop_carried_output_names(while_loop):
        mutation_output_names = {
            mutation_name: mutation_output.get_name()
            for mutation_output in while_loop.mutation_outputs
            for mutation_name in mutation_output.get_mutation_names()
        }

        def resolve_mutation_output_name(name):
            seen = OrderedSet()
            while name in mutation_output_names:
                if name in seen:
                    raise AssertionError("while_loop mutation outputs contain a cycle")
                seen.add(name)
                name = mutation_output_names[name]
            return name

        output_names = []
        output_idx = 0
        for carried_input in while_loop.carried_inputs:
            carried_input_name = carried_input.get_name()
            mutation_output_name = resolve_mutation_output_name(carried_input_name)
            if mutation_output_name != carried_input_name:
                output_names.append(mutation_output_name)
                continue

            if output_idx >= len(while_loop.outputs):
                raise AssertionError(
                    "while_loop has fewer non-mutated outputs than carried inputs"
                )
            output_names.append(while_loop.outputs[output_idx].get_name())
            output_idx += 1

        if output_idx != len(while_loop.outputs):
            raise AssertionError("while_loop has unused non-mutated outputs")

        return output_names

    def codegen_invoke_subgraph(self, invoke_subgraph):
        """Emit ABI-compatible C++ for an invoke_subgraph (nested compile region).

        Same shape as codegen_switch / codegen_while_loop: pre-declare an owning
        handle per output, then inline the region body via codegen_subgraph.
        """
        outer_inputs = [buf.codegen_reference() for buf in invoke_subgraph.inputs]

        outer_outputs = []
        for out in invoke_subgraph.outputs:
            if isinstance(out, (ir.ShapeAsConstantBuffer, ir.NoneAsConstantBuffer)):
                # codegen_subgraph_suffix assigns into outer_outputs unconditionally,
                # so a non-tensor output would need a differently-typed variable.
                # Reject explicitly rather than emitting C++ that will not compile.
                raise NotImplementedError(
                    "cpp wrapper invoke_subgraph: non-tensor region output "
                    f"({type(out).__name__}) is not supported"
                )
            # in ABI-compatible mode, ir.MultiOutput is not codegened,
            # hence pre-declare output variables directly and separately
            self.writeline(f"RAIIAtenTensorHandle {out.get_name()};")
            outer_outputs.append(out.get_name())

        # The region runs its own Scheduler, which re-emits per-device state such as
        # `<stream_t> stream0;`; unscoped that redefines the parent's declaration.
        self.writeline("{")
        with self._preserve_device_guard_state():
            self.writeline(EnterSubgraphLine(self, invoke_subgraph.subgraph.graph))
            self.codegen_subgraph(invoke_subgraph.subgraph, outer_inputs, outer_outputs)
            self.writeline(ExitSubgraphLine(self))
        self.writeline("}")

    def codegen_switch(self, node) -> None:
        """Emit ABI-compatible C++ for a higher-order cond/switch."""
        outer_inputs = [f"{buf.codegen_reference()}" for buf in node.operands]
        outer_outputs = []
        for out in node.outputs:
            # in ABI-compatible mode, ir.MultiOutput is not codegened,
            # hence pre-declare output variables directly and separately
            self.writeline(f"RAIIAtenTensorHandle {out.get_name()};")
            outer_outputs.append(out.get_name())

        if not isinstance(node.selector, ir.ShapeAsConstantBuffer):
            # use the ABI shim to extract the scalar selector value from the Tensor;
            # always as int64 so the branch loop can use uniform index comparisons
            # (cond: True==1, False==0)
            selector_var = f"{node.selector.get_name()}_scalar"
            if selector_var not in self.used_switch_selector:
                self.codegen_tensor_item(
                    torch.int64,
                    node.selector.codegen_reference(),
                    selector_var,
                )
                self.used_switch_selector.add(selector_var)
        else:
            # ShapeAsConstantBuffer yields a C++ bool/int expression; Cast to int64_t.
            selector_var = f"static_cast<int64_t>({node.selector.codegen_reference()})"

        def _emit_branch(header: str, branch) -> None:
            self.writeline(header)
            with self._preserve_device_guard_state():
                self.writeline(EnterSubgraphLine(self, branch.graph))
                self.codegen_subgraph(branch, outer_inputs, outer_outputs)
                self.writeline(ExitSubgraphLine(self))

        def emit_switch_body() -> None:
            num_branches = len(node.branches)
            for b_idx, branch in enumerate(node.branches):
                if b_idx == 0:
                    header = f"if ({selector_var} == 0) {{"
                elif b_idx < num_branches - 1:
                    header = f"}} else if ({selector_var} == {b_idx}) {{"
                else:
                    header = "} else {"
                _emit_branch(header, branch)
            self.writeline("}")

        if not V.graph.is_dual_wrapper_mode:
            return emit_switch_body()

        graphs = tuple(branch.graph for branch in node.branches)
        jit_code = IndentedBuffer(initial_indent=self.wrapper_call._indent)
        with (
            self._preserve_codegen_state(graphs),
            self._target_buf("wrapper_call", jit_code),
            self.set_writeline(jit_code, jit_code.writeline_jit),
        ):
            # JIT pass: visit each branch once for lazy kernel autotune
            for branch in node.branches:
                self.writeline("{")
                with self._preserve_device_guard_state():
                    self.writeline(EnterSubgraphLine(self, branch.graph))
                    self.codegen_subgraph(branch, outer_inputs, outer_outputs)
                    self.writeline(ExitSubgraphLine(self))
                self.writeline("}")

        aot_code = AotOnlyBuffer(initial_indent=self.wrapper_call._indent)
        with (
            self._target_buf("wrapper_call", aot_code),
            self.set_writeline(aot_code, aot_code.writeline_aot),
        ):
            emit_switch_body()

        self.writeline(DualWrapperCodeLine(jit_code, aot_code))

    def codegen_subgraph(self, subgraph, outer_inputs, outer_outputs):
        # TODO (desertfire) - This function is the old way of supporting
        # subgraph codegen by inlining subgraphs in the output code. For python
        # wrapper, we have moved to lifting subgraphs as functions, supported by
        # PythonWrapperCode `codegen_subgraph` function. We should perhaps
        # support lifting of subgraphs as functions for cpp wrapper as well.
        # Only invoke_subgraph regions have nested config patches set. The
        # cond/while_loop branch subgraphs are ir.Subgraph too, but leave the
        # field at None; getattr additionally keeps this robust to non-ir.Subgraph
        # adapters (e.g. the CodegenGraph used for decompose_k) that reach the
        # base-class subgraph codegen paths. Mirrors
        # PythonWrapperCodegen.codegen_subgraph_by_inlining so a nested region is
        # codegened under its own Inductor config here too.
        inductor_config_patches = getattr(subgraph, "inductor_config_patches", None)
        ctx = (
            config.patch(inductor_config_patches)
            if inductor_config_patches
            else contextlib.nullcontext()
        )
        try:
            self.push_codegened_graph(subgraph.graph)
            with ctx:
                self.writeline(f"// subgraph: {subgraph.name}")
                self.codegen_subgraph_prefix(subgraph, outer_inputs, outer_outputs)
                parent_graph = V.graph
                with V.set_graph_handler(subgraph.graph):
                    subgraph.graph.codegen_subgraph(
                        parent_graph=parent_graph,
                    )
                self.codegen_subgraph_suffix(subgraph, outer_inputs, outer_outputs)
        finally:
            self.pop_codegened_graph()

    def codegen_while_loop(self, while_loop, stack_output=False):
        """Emit ABI-compatible C++ for a higher-order while_loop.

        In dual-wrapper mode, keep the real loop on the AOTI side while making
        the JIT first pass visit the condition and body once for lazy autotune.
        """
        if stack_output:
            raise NotImplementedError("NYI cpp wrapper for while_loop_stack_output")
        is_bool_pred = isinstance(
            while_loop.cond_subgraph.graph.graph_outputs[0], ir.ShapeAsConstantBuffer
        )
        name = while_loop.get_name()
        outer_carried_inputs = [
            buf.codegen_reference() for buf in while_loop.carried_inputs
        ]
        # Captured view references may be owning temporaries. Preserve one owner
        # across the condition, body, and all iterations instead of deleting the
        # same raw handle after the first subgraph call.
        outer_additional_inputs = [
            self.create_tmp_raii_handle_var_if_needed(buf.codegen_reference())
            for buf in while_loop.additional_inputs
        ]
        carried_output_names = self._get_while_loop_carried_output_names(while_loop)
        cond_result_name = f"{name}_cond_result"
        if is_bool_pred:
            self.writeline(f"bool {cond_result_name};")
        else:
            self.writeline(f"RAIIAtenTensorHandle {cond_result_name};")

        cond_outer_inputs = []
        for inp, out_name in zip(outer_carried_inputs, carried_output_names):
            # in ABI-compatible mode, the carried inputs are codegened
            # as buffers outside the while loop and set to the initial
            # values. at the end of each while_loop iteration, they
            # will be assigned the carried values.
            self.writeline(f"AtenTensorHandle {out_name}_handle;")
            self.writeline(
                f"AOTI_TORCH_ERROR_CODE_CHECK(aoti_torch_assign_tensors_out({inp}, &{out_name}_handle));"
            )
            self.writeline(f"RAIIAtenTensorHandle {out_name}({out_name}_handle);")
            cond_outer_inputs.append(out_name)

        # additional inputs will be assigned within the while_loop
        # iteration directly from the corresponding outer graph buffers
        cond_outer_inputs.extend(outer_additional_inputs)

        cond_outer_outputs = [cond_result_name]
        body_outer_inputs = list(cond_outer_inputs)
        body_outer_outputs = body_outer_inputs[: len(outer_carried_inputs)]

        def codegen_original_while_loop() -> None:
            self.writeline("while (1) {")
            with self._preserve_device_guard_state():
                self.writeline(EnterSubgraphLine(self, while_loop.cond_subgraph.graph))
                self.codegen_subgraph(
                    while_loop.cond_subgraph, cond_outer_inputs, cond_outer_outputs
                )

                if is_bool_pred:
                    cond_result = f"{cond_result_name}"
                else:
                    cond_result = f"{cond_result_name}_scalar"
                    self.codegen_tensor_item(torch.bool, cond_result_name, cond_result)
                self.writeline(f"if (!{cond_result}) break;")

                self.writeline(ExitSubgraphLine(self))
                self.writeline(EnterSubgraphLine(self, while_loop.body_subgraph.graph))
                self.codegen_subgraph(
                    while_loop.body_subgraph, body_outer_inputs, body_outer_outputs
                )
                self.writeline(ExitSubgraphLine(self))
                self.writeline("}")

        if not V.graph.is_dual_wrapper_mode:
            return codegen_original_while_loop()

        graphs = (
            while_loop.cond_subgraph.graph,
            while_loop.body_subgraph.graph,
        )
        jit_code = IndentedBuffer(initial_indent=self.wrapper_call._indent)
        with (
            self._preserve_codegen_state(graphs),
            self._target_buf("wrapper_call", jit_code),
            self.set_writeline(jit_code, jit_code.writeline_jit),
        ):
            self.writeline("{")
            with self._preserve_device_guard_state():
                self.writeline(EnterSubgraphLine(self, while_loop.cond_subgraph.graph))
                self.codegen_subgraph(
                    while_loop.cond_subgraph, cond_outer_inputs, cond_outer_outputs
                )
                self.writeline(ExitSubgraphLine(self))
                self.writeline(EnterSubgraphLine(self, while_loop.body_subgraph.graph))
                self.codegen_subgraph(
                    while_loop.body_subgraph, body_outer_inputs, body_outer_outputs
                )
                self.writeline(ExitSubgraphLine(self))
            self.writeline("}")

        aot_code = AotOnlyBuffer(initial_indent=self.wrapper_call._indent)
        with (
            self._target_buf("wrapper_call", aot_code),
            self.set_writeline(aot_code, aot_code.writeline_aot),
        ):
            codegen_original_while_loop()

        self.writeline(DualWrapperCodeLine(jit_code, aot_code))

    def generate_extern_kernel_args_decl_if_needed(
        self,
        op_overload: torch._ops.OpOverload | torch._ops.HigherOrderOperator,
        raw_args: Sequence[Any],
        output_args: _OUTPUT_ARGS_TYPE,
        raw_outputs: Sequence[ir.Buffer],
    ):
        """
        Generates declarations for external kernel arguments if needed, based on the provided
        operator and its arguments. It processes both input and output arguments, categorizing
        them into tensor and integer arguments for further code generation.
        """
        schema = None
        if isinstance(op_overload, torch._higher_order_ops.torchbind.CallTorchBind):
            obj = raw_args[0]
            method = raw_args[1]
            schema = op_overload.schema(obj, method)
        else:
            if not isinstance(op_overload, torch._ops.OpOverload):
                raise AssertionError(type(op_overload))
            schema = op_overload._schema
        if schema is None:
            raise AssertionError("expected schema to be set")
        arg_types = [x.real_type for x in schema.arguments]
        return_types = [x.type for x in schema.returns]

        new_tensor_args = []
        new_int_args = []

        def fill_args(arg, arg_type):
            static_arg_types = (
                torch.FloatType,
                torch.BoolType,
                torch.StringType,
                torch.Type,
                torch.DeviceObjType,
            )
            inductor_tensor_buffers = (
                ir.Buffer,
                ir.ReinterpretView,
            )

            if isinstance(arg_type, torch.TensorType):
                if not isinstance(arg, inductor_tensor_buffers):
                    raise AssertionError(f"got {type(arg)}")
                new_tensor_args.append(f"{arg.codegen_reference()}")
            elif isinstance(arg_type, torch.IntType):
                # int
                new_int_args.append(str(arg))
            elif isinstance(arg_type, torch.SymIntType):
                # SymInt
                expr = arg.node.expr if isinstance(arg, torch.SymInt) else arg
                new_int_args.append(cexpr(expr))
            elif isinstance(arg_type, torch.NumberType):
                # A symbolic scalar (SymInt) bound to a Scalar slot is a dynamic int64
                # runtime arg, mirroring the SymIntType branch above. The host proxy
                # executor's NumberType case accepts the resulting as_sym_int tag.
                if isinstance(arg, torch.SymInt):
                    new_int_args.append(cexpr(arg.node.expr))
                else:
                    # Scalar of type int
                    if not isinstance(arg, (int, float, bool)):
                        raise AssertionError(
                            f"expected arg to be int, float, or bool, got {type(arg)}"
                        )
                    # Only treat int Scalar as dynamic. `bool` is an int subclass
                    # but is serialized as_bool and prefilled statically, so it
                    # must not be counted here.
                    if type(arg) is int:
                        new_int_args.append(str(arg))
            elif isinstance(arg, ir.TorchBindObject):
                # torchbind objects are loaded in proxy executor
                pass
            elif isinstance(arg_type, torch.ListType):
                if not isinstance(arg, (list, tuple)):
                    raise AssertionError(
                        f"expected arg to be list or tuple, got {type(arg)}"
                    )

                # List[Tensor]
                if isinstance(arg_type.getElementType(), torch.TensorType):
                    new_tensor_args.extend([f"{a.codegen_reference()}" for a in arg])
                # List[Optional[Tensor]]
                elif isinstance(
                    arg_type.getElementType(), torch.OptionalType
                ) and isinstance(
                    arg_type.getElementType().getElementType(), torch.TensorType
                ):
                    new_tensor_args.extend(
                        [f"{a.codegen_reference()}" for a in arg if a is not None]
                    )
                # List[int]
                elif isinstance(arg_type.getElementType(), torch.IntType):
                    new_int_args.extend([str(a) for a in arg])
                # List[SymInt]
                elif isinstance(arg_type.getElementType(), torch.SymIntType):
                    expressions = [
                        a.node.expr if isinstance(a, torch.SymInt) else a for a in arg
                    ]
                    new_int_args.extend([cexpr(expr) for expr in expressions])
                # List[Scalar] or List[Optional[Scalar]]
                elif arg_type.getElementType() in (
                    torch.NumberType.get(),
                    torch.OptionalType(torch.NumberType.get()),
                ):
                    # Only treat int Scalar as dynamic. `bool` is an int
                    # subclass but is serialized as_bools and prefilled statically.
                    is_int_type = [type(a) is int for a in arg]
                    if any(is_int_type):
                        if not all(is_int_type):
                            raise AssertionError(
                                "AOTInductor only supports int scalars of the same type"
                            )
                        new_int_args.extend([str(a) for a in arg])
                else:
                    if not isinstance(
                        arg_type.getElementType(),
                        static_arg_types,  # type: ignore[arg-type]
                    ):
                        raise AssertionError(
                            f"Fall through arguments must be one of static_arg_types, got {type(arg_type)}"
                        )
            else:
                if not isinstance(
                    arg_type,
                    static_arg_types,  # type: ignore[arg-type]
                ):
                    raise AssertionError(
                        f"Fall through arguments must be one of static_arg_types, got {type(arg_type)}"
                    )

        # serialize_inputs (which produced V.extern_kernel_nodes[-1]) omits unprovided
        # kwarg-only default args, and the host proxy executor prefills those statically
        # rather than consuming them as runtime (dynamic) args. raw_args still carries their
        # default values (appended via ordered_kwargs), so counting them into new_int_args /
        # new_tensor_args here would desync num_ints/num_tensors from what the host consumes
        # ("Mismatch between ints consumed and num_ints" at runtime). Skip exactly those --
        # kwarg-only schema args whose name was not serialized.
        serialized_input_names = OrderedSet(
            [inp.name for inp in V.extern_kernel_nodes[-1].node.inputs]
        )
        for arg, arg_type, schema_arg in zip(raw_args, arg_types, schema.arguments):
            if schema_arg.kwarg_only and schema_arg.name not in serialized_input_names:
                continue
            if arg is not None:
                if isinstance(arg_type, torch.OptionalType):
                    fill_args(arg, arg_type.getElementType())
                else:
                    fill_args(arg, arg_type)

        def fill_output_arg(
            arg: str, return_type: torch.JitType, is_mutated_output: bool
        ) -> None:
            if isinstance(return_type, torch.TensorType):
                if not is_mutated_output:
                    self.writeline(f"AtenTensorHandle {arg}_handle;  // output buffer")
                    self.writeline(
                        f"AOTI_TORCH_ERROR_CODE_CHECK(aoti_torch_new_uninitialized_tensor(&{arg}_handle));"
                    )
                    self.writeline(f"RAIIAtenTensorHandle {arg}({arg}_handle);")
                new_tensor_args.append(f"{arg}")
            elif isinstance(return_type, torch.SymIntType):
                raise NotImplementedError("NYI support for return type: SymInt")
            elif isinstance(return_type, torch.ListType) and isinstance(
                return_type.getElementType(), torch.SymIntType
            ):
                raise NotImplementedError("NYI support for return type: List[SymInt]")
            else:
                raise AssertionError(f"Unsupported return type found: {return_type}")

        # TODO: Only support None and tensor(s) returns for now, SymInt is not implemented yet
        for return_type in return_types:
            if isinstance(
                return_type, (torch.TensorType, torch.NoneType, torch.IntType)
            ):
                pass
            elif isinstance(return_type, torch.OptionalType):
                if not isinstance(return_type.getElementType(), torch.TensorType):
                    raise AssertionError(
                        f"expected Optional element type to be TensorType, "
                        f"got {return_type.getElementType()}"
                    )
            elif isinstance(return_type, torch.ListType):
                if not isinstance(return_type.getElementType(), torch.TensorType):
                    raise AssertionError(
                        f"expected List element type to be TensorType, "
                        f"got {return_type.getElementType()}"
                    )
            else:
                raise NotImplementedError(
                    f"return type {return_type} is not yet supported."
                )

        for output_arg, raw_output_arg in zip(output_args, raw_outputs):  # type: ignore[arg-type]
            # None output is supported, but Optional return types are not yet supported
            if output_arg is None:
                continue
            elif isinstance(raw_output_arg, int):
                new_int_args.append(str(raw_output_arg))
            elif isinstance(output_arg, list):
                for out in output_arg:
                    if out is None:
                        raise AssertionError(out)
                    fill_output_arg(
                        out,
                        torch.TensorType.get(),
                        isinstance(raw_output_arg, ir.MutationOutput),
                    )
            else:
                fill_output_arg(
                    output_arg,
                    torch.TensorType.get(),
                    isinstance(raw_output_arg, ir.MutationOutput),
                )

        return new_tensor_args, new_int_args

    @staticmethod
    def _compatible_with_stableivalue(op: torch._ops.OpOverload) -> bool:
        """Returns true if op_overload._schema only utilizes types supported by the AOT
        C-shim *internal* function to_ivalue.  to_ivalue is an implementation detail, so
        these types are not guaranteed to be supported long-term.  When generating code
        for cpp_wrapper mode, we don't have to be forward-compatible, so changing this
        function's implementation in future is fine."""
        supported_types = (
            torch.BoolType,
            torch.DeviceObjType,
            torch.FloatType,
            # ScalarTypeType, LayoutType, and MemoryFormatType are seen as IntType
            # when queried via torch.JitType.type.
            torch.IntType,
            torch.TensorType,
        )

        def type_supported(t: torch.JitType) -> bool:
            if isinstance(t, torch.OptionalType):
                return type_supported(t.getElementType())
            return isinstance(t, supported_types)

        def uses_symint(t: torch.JitType) -> bool:
            # SymInt/SymBool/SymFloat are reported as Int/Bool/Float by
            # JitType.type, so they pass type_supported above.  But the
            # StableIValue codegen below emits no symbolic-int-aware conversion,
            # so route such ops to the boxed dispatch path, which handles
            # c10::SymInt correctly.  real_type preserves the symbolic types.
            if isinstance(t, (torch.OptionalType, torch.ListType)):
                return uses_symint(t.getElementType())
            return (
                isinstance(t, (torch.SymIntType, torch.SymBoolType))
                or repr(t) == "SymFloat"
            )

        return all(
            type_supported(a.type) and not uses_symint(a.real_type)
            for a in chain(op._schema.arguments, op._schema.returns)
        )

    @staticmethod
    def _compatible_with_cpp_boxed_dispatch(op: torch._ops.OpOverload) -> bool:
        """Returns true if cpp_wrapper JIT can directly codegen c10::IValue boxing
        for this schema and can unpack the returned values into tensor handles.

        Unlike the StableIValue path, this is only used for JIT cpp_wrapper, where
        we can include ATen/c10 headers and call the dispatcher directly.
        """

        def arg_supported(t: torch.JitType) -> bool:
            if isinstance(t, torch.OptionalType):
                return arg_supported(t.getElementType())
            if isinstance(t, torch.ListType):
                return arg_supported(t.getElementType())
            if isinstance(t, torch.TupleType):
                return all(arg_supported(e) for e in t.elements())
            return isinstance(
                t,
                (
                    torch.BoolType,
                    torch.DeviceObjType,
                    torch.FloatType,
                    torch.IntType,
                    torch.NumberType,
                    torch.StringType,
                    torch.SymBoolType,
                    torch.SymIntType,
                    torch.TensorType,
                ),
            ) or repr(t) in ("Layout", "MemoryFormat", "ScalarType", "SymFloat")

        def return_supported(t: torch.JitType) -> bool:
            if isinstance(t, torch.ListType):
                # batch_p2p_ops and the in-place coalesced collectives model
                # Tensor[] returns through mutated inputs and placeholders
                # rather than one IR output per element, so all collectives
                # keep the Python callback.
                return (
                    isinstance(t.getElementType(), torch.TensorType)
                    and op.namespace != "_c10d_functional"
                )
            if isinstance(t, torch.OptionalType):
                elem = t.getElementType()
                if isinstance(elem, torch.ListType):
                    return return_supported(elem)
                return isinstance(elem, torch.TensorType)
            return isinstance(t, (torch.NoneType, torch.TensorType))

        return all(arg_supported(a.real_type) for a in op._schema.arguments) and all(
            return_supported(r.real_type) for r in op._schema.returns
        )

    def generate_fallback_kernel_with_runtime_lookup(
        self,
        buf_name: str,
        python_kernel_name: str,
        get_args: Callable[[], Sequence[str]],
        op_overload: torch._ops.OpOverload | torch._ops.HigherOrderOperator,
        raw_args: Sequence[Any],
        outputs: Sequence[ir.Buffer],
    ) -> None:
        """Generate a call to a kernel not contained in the C-shim.  This results in
        different code paths for AOT Inductor vs cpp_wrapper Inductor mode."""

        def extract_output_name(
            out: ir.Buffer | Sequence[ir.Buffer] | None,
        ) -> str | None | _OUTPUT_ARGS_TYPE:
            if out is None:
                return None
            if isinstance(
                out, (ir.MultiOutput, ir._CollectiveKernel, ir.FallbackKernel)
            ):
                return out.get_name()
            if isinstance(out, ir.MutationOutput):
                mutated_buf_names = out.get_mutation_names()
                if not (
                    isinstance(mutated_buf_names, list) and len(mutated_buf_names) == 1
                ):
                    raise AssertionError(
                        "Expect only one mutated buffer in MutationOutput"
                    )
                return mutated_buf_names[0]
            if isinstance(out, (list, tuple)):
                return [extract_output_name(o) for o in out]  # type: ignore[misc]
            if isinstance(out, int):
                return str(out)
            raise AssertionError(f"Unexpected output: {type(out)}")

        if isinstance(op_overload, torch._ops.HigherOrderOperator):
            if not isinstance(
                op_overload, torch._higher_order_ops.torchbind.CallTorchBind
            ):
                raise AssertionError(type(op_overload))
            if len(raw_args) <= 1:
                raise AssertionError(f"expected len(raw_args) > 1, got {len(raw_args)}")
            obj = raw_args[0]
            method = raw_args[1]
            return_schema = op_overload.schema(obj, method).returns
        else:
            return_schema = op_overload._schema.returns

        # output_args has the same pytree structure as outputs
        if not return_schema:
            # kernel does not return a value
            output_args: _OUTPUT_ARGS_TYPE = []
        elif isinstance(output_name := extract_output_name(outputs), str):
            output_args = [output_name]
        else:
            # If the schema indicates a return value, we should have a non-None value by
            # this point.
            if not isinstance(output_name, list):
                raise AssertionError(type(output_name))
            output_args = output_name

        # In AOT mode, we use a ProxyExecutor to run fallback kernels.
        if V.graph.aot_mode and V.graph.is_dual_wrapper_mode:
            jit_code = IndentedBuffer(initial_indent=self.wrapper_call._indent)
            with (
                self._target_buf("wrapper_call", jit_code),
                self.set_writeline(jit_code, jit_code.writeline_jit),
            ):
                self._generate_fallback_kernel_jit(
                    buf_name,
                    python_kernel_name,
                    get_args,
                    op_overload,
                    raw_args,
                    output_args,
                    outputs,
                )

            aot_code = AotOnlyBuffer(initial_indent=self.wrapper_call._indent)
            with (
                self._target_buf("wrapper_call", aot_code),
                self.set_writeline(aot_code, aot_code.writeline_aot),
            ):
                self.generate_fallback_kernel_with_runtime_lookup_aot(
                    op_overload,
                    raw_args,
                    output_args,
                    outputs,
                )

            self.writeline(DualWrapperCodeLine(jit_code, aot_code))
            return

        if V.graph.aot_mode:
            self.generate_fallback_kernel_with_runtime_lookup_aot(
                op_overload,
                raw_args,
                output_args,
                outputs,
            )

        if not V.graph.aot_mode:
            self._generate_fallback_kernel_jit(
                buf_name,
                python_kernel_name,
                get_args,
                op_overload,
                raw_args,
                output_args,
                outputs,
            )

    def _generate_fallback_kernel_jit(
        self,
        buf_name,
        python_kernel_name,
        get_args,
        op_overload,
        raw_args,
        output_args,
        outputs,
    ):
        """Emit JIT-mode fallback kernel code (no-Python dispatcher or Python callback)."""
        if not isinstance(op_overload, torch._ops.OpOverload):
            raise AssertionError(type(op_overload))

        # In non-AOT mode, we use aoti_torch_call_dispatcher if all the inputs and
        # outputs of the op can be represented with StableIValue.  This avoids the
        # overhead of calling back into Python, and covers most remaining fallback ops.
        if self._compatible_with_stableivalue(op_overload):
            self.generate_fallback_kernel_with_runtime_lookup_nopython(
                get_args,
                op_overload,
                output_args,  # type: ignore[arg-type]
                outputs,
            )
            return

        # For cpp_wrapper JIT, fall back to direct boxed dispatcher calls for
        # schemas the StableIValue bridge cannot represent, such as Tensor[].
        if self._compatible_with_cpp_boxed_dispatch(op_overload):
            self.generate_fallback_kernel_with_runtime_lookup_boxed(
                op_overload,
                raw_args,
                output_args,  # type: ignore[arg-type]
                outputs,
            )
            return

        for output in output_args:
            if not (output is None or isinstance(output, str)):
                raise AssertionError(
                    "fallback kernels with runtime lookup currently only support tensor "
                    "returns, not more complicated types (such as list-of-list-of-tensor)"
                )

        # Schemas outside native dispatch support, such as Tensor?[] returns,
        # use a Python callback with some extra runtime overhead.
        self.generate_fallback_kernel_with_runtime_lookup_python(
            buf_name,
            python_kernel_name,
            op_overload,
            raw_args,
            output_args,  # type: ignore[arg-type]
            outputs,
        )

    def generate_scoped_gil_acquire(
        self, declarations_before_scope, lines_in_scope, lines_before_acquire=()
    ):
        scoped_lines = IndentedBuffer()
        for declaration in declarations_before_scope:
            scoped_lines.writeline(declaration)

        scoped_lines.writeline("{")
        with scoped_lines.indent():
            scoped_lines.writelines(lines_before_acquire)
            scoped_lines.writeline("py::gil_scoped_acquire_simple acquire;")
            scoped_lines.writelines(lines_in_scope.split("\n"))
        scoped_lines.writelines("}")
        return scoped_lines._lines

    def load_custom_op_wrapper(self):
        # TODO: need to support control flow
        if self.custom_op_wrapper_loaded:
            return

        lines = """
RAIIPyObject codecache_module(PyImport_ImportModule("torch._inductor.codecache"));
if (!codecache_module) {
    throw std::runtime_error("Failed to load torch._inductor.codecache");
}
custom_op_wrapper = PyObject_GetAttrString(codecache_module, "custom_op_wrapper");
if (!custom_op_wrapper) {
    throw std::runtime_error("Failed to load torch._inductor.codecache.custom_op_wrapper");
}"""

        declarations_before_scope = ["RAIIPyObject custom_op_wrapper;"]
        scope_gil_acquire = self.generate_scoped_gil_acquire(
            declarations_before_scope, lines
        )
        self.writelines(scope_gil_acquire)

        self.custom_op_wrapper_loaded = True

    def generate_float_value(self, val):
        if not isinstance(val, float):
            raise AssertionError(f"expected val to be float, got {type(val)}")
        if val == float("inf"):
            return "std::numeric_limits<double>::infinity()"
        elif val == float("-inf"):
            return "-std::numeric_limits<double>::infinity()"
        elif math.isnan(val):
            return "std::numeric_limits<double>::quiet_NaN()"
        else:
            return f"{val}"

    def generate_py_arg(self, py_args_var, idx, raw_arg, arg_type):
        """Generate C++ code that converts a single operator argument into a Python
        object and inserts it into a PyTuple at the given index."""

        def generate_py_arg_inner(lines, raw_arg, arg_type):
            def handle_scalar(scalar):
                if isinstance(scalar, bool):
                    return f"PyBool_FromLong({1 if scalar else 0})"
                if isinstance(scalar, int):
                    return f"PyLong_FromLongLong({scalar})"
                if isinstance(scalar, float):
                    return f"PyFloat_FromDouble({self.generate_float_value(scalar)})"
                if isinstance(scalar, complex):
                    real = self.generate_float_value(scalar.real)
                    imag = self.generate_float_value(scalar.imag)
                    return f"PyComplex_FromDoubles({real}, {imag})"
                if isinstance(scalar, SymTypes):
                    scalar_var = cexpr(scalar.node.expr)
                    if isinstance(scalar, torch.SymBool):
                        return f"PyBool_FromLong({scalar_var})"
                    if isinstance(scalar, torch.SymFloat):
                        return f"PyFloat_FromDouble({scalar_var})"
                    return f"PyLong_FromLongLong({scalar_var})"
                raise NotImplementedError(
                    f"scalar {scalar}, {type(scalar)} cannot be handled by handle_scalar"
                )

            is_any = isinstance(arg_type, torch.AnyType)

            def handle_any(types: type | tuple[type, ...]):
                return is_any and isinstance(raw_arg, types)

            if raw_arg is None:
                # Py_None is a singleton, so we have to explicitly incref it here
                lines.append("Py_INCREF(Py_None);\n")
                return "Py_None"
            elif isinstance(arg_type, torch.TensorType) or handle_any(ir.IRNode):
                # In some cases, scalar arguments may be passed in place of tensors.
                if not hasattr(raw_arg, "codegen_reference"):
                    return handle_scalar(raw_arg)

                # Store AtenTensorHandle as void*.  All Python args are constructed in a
                # nested scope, so this handle will self-destruct after the function
                # call.
                base_handle = self.create_tmp_raii_handle_var_if_needed(
                    raw_arg.codegen_reference(), lines
                )
                return f"PyCapsule_New(reinterpret_cast<void*>({base_handle}.get()), NULL, NULL)"
            elif isinstance(arg_type, torch.OptionalType):
                return generate_py_arg_inner(lines, raw_arg, arg_type.getElementType())
            elif isinstance(arg_type, torch.BoolType) or handle_any(bool):
                return f"PyBool_FromLong({1 if raw_arg else 0})"
            elif isinstance(arg_type, torch.IntType) or handle_any(int):
                # int
                return f"PyLong_FromLongLong({raw_arg})"
            elif isinstance(arg_type, torch.SymIntType) or handle_any(torch.SymInt):
                # SymInt
                expr = (
                    raw_arg.node.expr if isinstance(raw_arg, torch.SymInt) else raw_arg
                )
                return f"PyLong_FromLongLong({cexpr(expr)})"
            elif isinstance(arg_type, torch.FloatType) or handle_any(float):
                return f"PyFloat_FromDouble({self.generate_float_value(raw_arg)})"
            elif isinstance(arg_type, torch.StringType) or handle_any(str):
                return f'PyUnicode_FromString("{raw_arg}")'
            elif isinstance(arg_type, torch.NumberType) or handle_any(
                (*SymTypes, torch.types.Number, complex)
            ):
                # Union[bool, int, float, complex]
                # torch/_prims_common/__init__.py
                return handle_scalar(raw_arg)
            elif isinstance(raw_arg, torch.device):
                device_str, device_index = self.codegen_device(raw_arg).split(", ")
                return f"torch_python_thp_device_new({device_str}, {device_index})"
            elif isinstance(raw_arg, torch.dtype):
                return f"torch_python_get_thp_dtype({self.codegen_dtype(raw_arg)})"
            elif isinstance(raw_arg, torch.layout):
                return f"torch_python_get_thp_layout({self.codegen_layout(raw_arg)})"
            elif isinstance(raw_arg, torch.memory_format):
                return (
                    "torch_python_get_thp_memory_format("
                    f"{self.codegen_memory_format(raw_arg)})"
                )
            else:
                raise NotImplementedError(
                    f"arg type {arg_type} is not yet supported by custom_op_wrapper"
                )

        def handle_sequence_arg(raw_arg_, arg_type_, lines_):
            if not isinstance(raw_arg_, (list, tuple)):
                raise AssertionError(str(raw_arg) + " is not a list")
            lines_.append(
                f"PyObject* {py_args_var}_{idx} = PyList_New({len(raw_arg)});\n"
            )
            for i, elem in enumerate(raw_arg_):
                lines_.append(
                    f"PyList_SetItem({py_args_var}_{idx}, {i}, {generate_py_arg_inner(lines, elem, arg_type_.getElementType())});\n"
                )
            lines_.append(
                f"PyTuple_SetItem({py_args_var}, {idx}, {py_args_var}_{idx});\n"
            )

        lines = []
        if isinstance(arg_type, torch.ListType):
            handle_sequence_arg(raw_arg, arg_type, lines)
        elif isinstance(arg_type, torch.OptionalType) and isinstance(
            arg_type.getElementType(), torch.ListType
        ):
            if raw_arg is None:
                lines.append(
                    f"PyTuple_SetItem({py_args_var}, {idx}, {generate_py_arg_inner(lines, raw_arg, arg_type)});\n"
                )
            else:
                handle_sequence_arg(raw_arg, arg_type.getElementType(), lines)
        else:
            lines.append(
                f"PyTuple_SetItem({py_args_var}, {idx}, {generate_py_arg_inner(lines, raw_arg, arg_type)});\n"
            )
        return "".join(lines)

    def generate_fallback_kernel_with_runtime_lookup_nopython(
        self,
        get_args: Callable[[], Sequence[str]],
        op_overload: torch._ops.OpOverload,
        output_args: Sequence[str | None],
        raw_outputs: Sequence[ir.Buffer],
    ) -> None:
        """Generate fallback kernel calls with runtime (non-AOT) dispatch.  This can
        only be called in cpp_wrapper mode, and assumes that the input is a non-None
        OpOverload.

        In the future, we may switch over to directly calling c10::Dispatcher if we need
        to support more datatypes."""
        if raw_outputs:
            declarations_before_scope = [
                f"RAIIAtenTensorHandle {output_arg};"
                for output_arg, raw_output_arg in zip(output_args, raw_outputs)  # type: ignore[arg-type]
                if output_arg is not None
                and not isinstance(raw_output_arg, ir.MutationOutput)
            ]
        else:
            declarations_before_scope = [
                f"RAIIAtenTensorHandle {output_arg};"
                for output_arg in output_args  # type: ignore[arg-type]
                if output_arg is not None
            ]

        dispatch_lines = IndentedBuffer()
        dispatch_lines.writelines(declarations_before_scope)
        dispatch_lines.writeline("{")

        with dispatch_lines.indent():
            if kernel_profile_enabled():
                dispatch_lines.writeline(_record_function_handle_line(str(op_overload)))
            tmp_var_number = count()

            def parse_arg(arg_type: torch.JitType, codegen_arg: str) -> str:
                # Strip off any temporary references; we're in an indented context, so
                # any saved-off variables will be auto-destroyed.
                new_codegen_arg = codegen_arg.removeprefix("&temporary_reference(")
                if new_codegen_arg != codegen_arg:
                    # If we removed temporary_reference, there's a good chance the
                    # variable ends with get() (which would retrieve an ATenTensorHandle
                    # from a temporary RAII handle).  Strip that off too, since we're
                    # going to save this in a temporary RAII handle.
                    if codegen_arg.endswith(".get())"):
                        codegen_arg = new_codegen_arg.removesuffix(".get())")
                    else:
                        codegen_arg = new_codegen_arg.removesuffix(")")

                if isinstance(arg_type, torch.OptionalType):
                    # If we have a pointer to a variable, strip it off and let
                    # from<std::optional> handle any internal pointers.
                    codegen_arg = codegen_arg.removeprefix("&")

                    # val_to_arg_str spells a missing Optional[Device]/List/Tuple as
                    # the c-shim's two-token "nullptr, 0" rather than a bare nullptr;
                    # both mean nullopt here, and there is no two-argument `from`.
                    if codegen_arg in ("nullptr", "nullptr, 0"):
                        return "torch::stable::detail::from(std::nullopt)"

                    element_type = arg_type.getElementType()
                    if isinstance(
                        element_type,
                        (torch.DeviceObjType, torch.ListType, torch.TupleType),
                    ):
                        # A *present* value is two tokens too, which this path cannot
                        # pack into one StableIValue yet; fail here rather than emit
                        # C++ that will not compile.
                        raise NotImplementedError(
                            "aoti_torch_call_dispatcher: a non-null "
                            f"Optional[{element_type}] argument is not yet supported "
                            "by the StableIValue fallback path "
                            f"(codegen produced {codegen_arg!r})"
                        )

                    var_name = f"tmp_var_{next(tmp_var_number)}"
                    dispatch_lines.writeline(
                        f"std::optional {var_name}{{{parse_arg(arg_type.getElementType(), codegen_arg)}}};"
                    )
                    return f"torch::stable::detail::from({var_name})"

                raii_var = self.create_tmp_raii_handle_var_if_needed(
                    codegen_arg, dispatch_lines
                )
                temp_handle = raii_var != codegen_arg

                if isinstance(arg_type, torch.TensorType):
                    if not temp_handle:
                        # If the RAII tensor being referenced _isn't_ a temporary,
                        # scoped to this fallback call, then create a new handle
                        # referencing it which from<AtenTensorHandle> can steal.
                        var_name = f"tmp_var_{next(tmp_var_number)}"
                        dispatch_lines.writeline(f"AtenTensorHandle {var_name};")
                        dispatch_lines.writeline(
                            "AOTI_TORCH_ERROR_CODE_CHECK("
                            f"aoti_torch_new_tensor_handle({raii_var}, &{var_name}));"
                        )
                        return f"torch::stable::detail::from({var_name})"
                    # If the RAII tensor _is_ a temporary scoped to this fallback call,
                    # simply release and steal the handle.
                    return f"torch::stable::detail::from({raii_var}.release())"
                return f"torch::stable::detail::from({codegen_arg})"

            codegen_args = get_args()
            ivalue_args = (
                parse_arg(a.type, c)
                for a, c in zip(op_overload._schema.arguments, codegen_args)
            )
            array_len = max(len(codegen_args), len(output_args))
            dispatch_lines.writeline(
                f"std::array<StableIValue, {array_len}> dispatch_vars{{{', '.join(ivalue_args)}}};"
            )
            dispatch_lines.writeline("AOTI_TORCH_ERROR_CODE_CHECK(")
            with dispatch_lines.indent():
                dispatch_lines.writeline(
                    f'aoti_torch_call_dispatcher("{op_overload._schema.name}", "{op_overload._schema.overload_name}", dispatch_vars.data())'
                )
            dispatch_lines.writeline(");")

            # assign result(s), ignoring None
            for idx, output_arg in enumerate(output_args):
                if output_arg is None:
                    continue
                dispatch_lines.writeline(
                    f"{output_arg} = torch::stable::detail::to<AtenTensorHandle>(dispatch_vars[{idx}]);"
                )

        dispatch_lines.writeline("}")
        self.writelines(dispatch_lines.getvalue().splitlines())

    def generate_fallback_kernel_with_runtime_lookup_boxed(
        self,
        op_overload: torch._ops.OpOverload,
        raw_args: Sequence[Any],
        output_args: _OUTPUT_ARGS_TYPE,
        raw_outputs: Sequence[ir.Buffer | Sequence[ir.Buffer] | None],
    ) -> None:
        """Generate a JIT-only fallback call through c10::Dispatcher.

        This covers custom C++ ops whose schemas are outside StableIValue's
        supported subset without routing through Python.
        """
        self.include_extra_header("ATen/core/dispatch/Dispatcher.h")
        self.include_extra_header("ATen/core/ivalue.h")
        self.include_extra_header("ATen/core/jit_type.h")
        self.include_extra_header("torch/csrc/inductor/aoti_torch/utils.h")

        flat_output_args = torch.utils._pytree.tree_leaves(output_args)
        flat_raw_outputs = torch.utils._pytree.tree_leaves(raw_outputs)
        if raw_outputs:
            declarations_before_scope = [
                f"RAIIAtenTensorHandle {output_arg};"
                for output_arg, raw_output_arg in zip(
                    flat_output_args, flat_raw_outputs
                )
                if output_arg is not None
                and not isinstance(raw_output_arg, ir.MutationOutput)
            ]
        else:
            declarations_before_scope = [
                f"RAIIAtenTensorHandle {output_arg};"
                for output_arg in flat_output_args
                if output_arg is not None
            ]

        dispatch_lines = IndentedBuffer()
        dispatch_lines.writelines(declarations_before_scope)
        dispatch_lines.writeline("{")

        with dispatch_lines.indent():
            if kernel_profile_enabled():
                dispatch_lines.writeline(_record_function_handle_line(str(op_overload)))
            tmp_var_number = count()

            def next_tmp(prefix: str) -> str:
                return f"{prefix}_{next(tmp_var_number)}"

            def type_expr(t: torch.JitType) -> str:
                if isinstance(t, torch.OptionalType):
                    return f"c10::OptionalType::create({type_expr(t.getElementType())})"
                if isinstance(t, torch.ListType):
                    return f"c10::ListType::create({type_expr(t.getElementType())})"
                if isinstance(t, torch.TupleType):
                    elems = ", ".join(type_expr(e) for e in t.elements())
                    var_name = next_tmp("tmp_type")
                    dispatch_lines.writeline(
                        f"std::vector<c10::TypePtr> {var_name}{{{elems}}};"
                    )
                    return f"c10::TupleType::create(std::move({var_name}))"
                if isinstance(t, torch.BoolType):
                    return "c10::BoolType::get()"
                if isinstance(t, torch.DeviceObjType):
                    return "c10::DeviceObjType::get()"
                if isinstance(t, torch.FloatType):
                    return "c10::FloatType::get()"
                if isinstance(t, torch.IntType):
                    return "c10::IntType::get()"
                if isinstance(t, torch.NumberType):
                    return "c10::NumberType::get()"
                if isinstance(t, torch.StringType):
                    return "c10::StringType::get()"
                if isinstance(t, torch.SymBoolType):
                    return "c10::SymBoolType::get()"
                if isinstance(t, torch.SymIntType):
                    return "c10::SymIntType::get()"
                if isinstance(t, torch.TensorType):
                    return "c10::TensorType::get()"
                type_repr = repr(t)
                if type_repr == "Layout":
                    return "c10::LayoutType::get()"
                if type_repr == "MemoryFormat":
                    return "c10::MemoryFormatType::get()"
                if type_repr == "ScalarType":
                    return "c10::ScalarTypeType::get()"
                if type_repr == "SymFloat":
                    return "c10::SymFloatType::get()"
                raise AssertionError(f"Unsupported list element type: {t}")

            def codegen_memory_format(memory_format: torch.memory_format) -> str:
                return {
                    torch.contiguous_format: "c10::MemoryFormat::Contiguous",
                    torch.channels_last: "c10::MemoryFormat::ChannelsLast",
                    torch.channels_last_3d: "c10::MemoryFormat::ChannelsLast3d",
                    torch.preserve_format: "c10::MemoryFormat::Preserve",
                }[memory_format]

            def codegen_tensor_ivalue(raw_arg: Any, arg_type: torch.JitType) -> str:
                if hasattr(raw_arg, "codegen_reference"):
                    codegen_arg = raw_arg.codegen_reference()
                else:
                    codegen_arg = self.val_to_arg_str(raw_arg, arg_type)

                raii_var = self.create_tmp_raii_handle_var_if_needed(
                    codegen_arg, dispatch_lines
                )
                return (
                    "c10::IValue(*torch::aot_inductor::"
                    f"tensor_handle_to_tensor_pointer({raii_var}))"
                )

            def codegen_ivalue(raw_arg: Any, arg_type: torch.JitType) -> str:
                if raw_arg is None:
                    # A None at a non-optional Tensor arg means an absent tensor.
                    # Box it as an undefined at::Tensor (ATen's absent-tensor
                    # sentinel, matching eager value_or(Tensor())); boxing None
                    # would fail to unbox as `const Tensor&`.  Optionals stay None.
                    if isinstance(arg_type, torch.TensorType):
                        return "c10::IValue(at::Tensor())"
                    return "c10::IValue()"

                if isinstance(arg_type, torch.OptionalType):
                    return codegen_ivalue(raw_arg, arg_type.getElementType())

                if isinstance(raw_arg, torch.device):
                    return (
                        "c10::IValue(c10::Device("
                        f"{device_to_aten(raw_arg.type)}, "
                        f"{raw_arg.index if raw_arg.index is not None else 0}))"
                    )
                if isinstance(raw_arg, torch.dtype):
                    return f"c10::IValue({DTYPE_TO_ATEN[raw_arg]})"
                if isinstance(raw_arg, torch.layout):
                    return f"c10::IValue({LAYOUT_TO_ATEN[raw_arg]})"
                if isinstance(raw_arg, torch.memory_format):
                    return f"c10::IValue({codegen_memory_format(raw_arg)})"

                if isinstance(arg_type, torch.TensorType):
                    return codegen_tensor_ivalue(raw_arg, arg_type)

                if isinstance(arg_type, torch.ListType):
                    if not isinstance(raw_arg, (list, tuple)):
                        raise AssertionError(type(raw_arg))
                    list_var = next_tmp("tmp_list")
                    elem_type = arg_type.getElementType()
                    # SymInts are concrete at runtime. Box a SymInt[] as an int
                    # list, as eager dispatch does: kernels registered with an
                    # int[] signature only unbox lists tagged as ints.
                    if isinstance(elem_type, torch.SymIntType):
                        elem_type = torch.IntType.get()
                    dispatch_lines.writeline(
                        f"c10::impl::GenericList {list_var}({type_expr(elem_type)});"
                    )
                    dispatch_lines.writeline(f"{list_var}.reserve({len(raw_arg)});")
                    for elem in raw_arg:
                        dispatch_lines.writeline(
                            f"{list_var}.emplace_back({codegen_ivalue(elem, elem_type)});"
                        )
                    return f"c10::IValue(std::move({list_var}))"

                if isinstance(arg_type, torch.TupleType):
                    if not isinstance(raw_arg, (list, tuple)):
                        raise AssertionError(type(raw_arg))
                    tuple_var = next_tmp("tmp_tuple")
                    dispatch_lines.writeline(f"std::vector<c10::IValue> {tuple_var};")
                    dispatch_lines.writeline(f"{tuple_var}.reserve({len(raw_arg)});")
                    for elem, elem_type in zip(raw_arg, arg_type.elements()):
                        dispatch_lines.writeline(
                            f"{tuple_var}.emplace_back({codegen_ivalue(elem, elem_type)});"
                        )
                    return (
                        "c10::IValue(c10::ivalue::Tuple::create("
                        f"std::move({tuple_var})))"
                    )

                if isinstance(arg_type, torch.BoolType):
                    return (
                        "c10::IValue(static_cast<bool>("
                        f"{self.val_to_arg_str_for_prim_type(raw_arg, bool)}))"
                    )
                if isinstance(arg_type, torch.IntType):
                    return (
                        "c10::IValue(static_cast<int64_t>("
                        f"{self.val_to_arg_str_for_prim_type(raw_arg, int)}))"
                    )
                if isinstance(arg_type, torch.FloatType):
                    return (
                        "c10::IValue(static_cast<double>("
                        f"{self.val_to_arg_str_for_prim_type(raw_arg, float)}))"
                    )
                if isinstance(arg_type, torch.StringType):
                    return (
                        "c10::IValue(std::string("
                        f"{self.val_to_arg_str_for_prim_type(raw_arg, str)}))"
                    )
                if isinstance(arg_type, torch.SymBoolType):
                    return (
                        "c10::IValue(c10::SymBool(static_cast<bool>("
                        f"{self.val_to_arg_str_for_prim_type(raw_arg, bool)})))"
                    )
                if isinstance(arg_type, torch.SymIntType):
                    return (
                        "c10::IValue(c10::SymInt(static_cast<int64_t>("
                        f"{self.val_to_arg_str_for_prim_type(raw_arg, int)})))"
                    )
                if isinstance(arg_type, torch.NumberType):
                    return f"c10::IValue({self.val_to_arg_str_for_prim_type(raw_arg, None)})"

                arg_type_repr = repr(arg_type)
                if arg_type_repr == "Layout":
                    if not isinstance(raw_arg, torch.layout):
                        raise AssertionError(type(raw_arg))
                    return f"c10::IValue({LAYOUT_TO_ATEN[raw_arg]})"
                if arg_type_repr == "MemoryFormat":
                    if not isinstance(raw_arg, torch.memory_format):
                        raise AssertionError(type(raw_arg))
                    return f"c10::IValue({codegen_memory_format(raw_arg)})"
                if arg_type_repr == "ScalarType":
                    if not isinstance(raw_arg, torch.dtype):
                        raise AssertionError(type(raw_arg))
                    return f"c10::IValue({DTYPE_TO_ATEN[raw_arg]})"
                if arg_type_repr == "SymFloat":
                    return (
                        "c10::IValue(c10::SymFloat(static_cast<double>("
                        f"{self.val_to_arg_str_for_prim_type(raw_arg, float)})))"
                    )

                raise AssertionError(f"Unsupported boxed dispatcher arg: {arg_type}")

            stack_var = next_tmp("dispatch_stack")
            dispatch_lines.writeline(f"std::vector<c10::IValue> {stack_var};")
            dispatch_lines.writeline(
                f"{stack_var}.reserve({len(op_overload._schema.arguments)});"
            )
            for raw_arg, schema_arg in zip(raw_args, op_overload._schema.arguments):
                dispatch_lines.writeline(
                    f"{stack_var}.emplace_back({codegen_ivalue(raw_arg, schema_arg.real_type)});"
                )

            dispatch_lines.writeline(
                "static auto op = c10::Dispatcher::singleton().findSchemaOrThrow("
                f'"{op_overload._schema.name}", "{op_overload._schema.overload_name}");'
            )
            dispatch_lines.writeline(f"op.callBoxed(&{stack_var});")

            def is_list_return(t: torch.JitType) -> bool:
                if isinstance(t, torch.OptionalType):
                    t = t.getElementType()
                return isinstance(t, torch.ListType)

            returns = op_overload._schema.returns
            if len(returns) == 1 and is_list_return(returns[0].real_type):
                # A lone Tensor[]? return that was None when traced has outputs [None].
                single_output = None if output_args == [None] else output_args
                outputs_by_return = [(single_output, raw_outputs)]
            else:
                outputs_by_return = zip(output_args, raw_outputs)

            for stack_idx, (schema_return, (output_arg, raw_output_arg)) in enumerate(
                zip(returns, outputs_by_return)
            ):
                if isinstance(raw_output_arg, ir.MutationOutput):
                    continue
                return_type = schema_return.real_type
                if is_list_return(return_type):
                    is_optional = isinstance(return_type, torch.OptionalType)
                    if output_arg is None and is_optional:
                        # A Tensor[]? that was None when traced: nothing to unpack.
                        continue
                    if not isinstance(output_arg, list):
                        raise AssertionError(
                            f"Expected tensor-list outputs, got {output_arg}"
                        )
                    if not isinstance(raw_output_arg, (list, tuple)):
                        raise AssertionError(
                            f"Expected tensor-list output buffers, got {raw_output_arg}"
                        )
                    list_var = next_tmp("returned_list")
                    dispatch_lines.writeline(
                        f"auto {list_var} = std::move({stack_var}[{stack_idx}]).toTensorList();"
                    )
                    dispatch_lines.writeline(
                        f"TORCH_CHECK({list_var}.size() == {len(output_arg)}, "
                        f'"{op_overload._schema.name} return {stack_idx} expected '
                        f'{len(output_arg)} tensors, got ", {list_var}.size());'
                    )
                    for idx, name in enumerate(output_arg):
                        dispatch_lines.writeline(
                            f"{name} = torch::aot_inductor::new_tensor_handle("
                            f"at::Tensor({list_var}.get({idx})));"
                        )
                elif output_arg is not None:
                    dispatch_lines.writeline(
                        f"{output_arg} = torch::aot_inductor::new_tensor_handle("
                        f"std::move({stack_var}[{stack_idx}]).toTensor());"
                    )

        dispatch_lines.writeline("}")
        self.writelines(dispatch_lines.getvalue().splitlines())

    def generate_fallback_kernel_with_runtime_lookup_python(
        self,
        buf_name: str,
        python_kernel_name: str,
        op_overload: torch._ops.OpOverload,
        raw_args: Sequence[Any],
        output_args: Sequence[str | None],
        raw_outputs: Sequence[ir.Buffer],
    ) -> None:
        """Generate fallback kernel calls with runtime (non-AOT) dispatch.  This can
        only be called in cpp_wrapper mode, and assumes that the input is a non-None
        OpOverload.

        This function calls into Python to dispatch, which allows it to handle datatypes
        that cannot be contained in StableIValue, at the cost of some performance."""
        self.load_custom_op_wrapper()

        num_args = len(raw_args)
        py_args_var = f"py_args_{next(self.arg_var_id)}"
        # First arg is always the python op name
        lines = textwrap.dedent(f"""
            RAIIPyObject {py_args_var}(PyTuple_New({num_args + 1}));
            if (!{py_args_var}) {{
                throw std::runtime_error("PyTuple_New {py_args_var} failed");
            }}
            PyTuple_SetItem({py_args_var}, 0, PyUnicode_FromString("{python_kernel_name}"));
            """)

        for idx, (raw_arg, schema_arg) in enumerate(
            zip(raw_args, op_overload._schema.arguments)
        ):
            lines += self.generate_py_arg(
                py_args_var, idx + 1, raw_arg, schema_arg.real_type
            )

        lines += textwrap.dedent(f"""
            // Call the custom op in Python
            RAIIPyObject py_{buf_name}(PyObject_CallObject(custom_op_wrapper, {py_args_var}));
            if (!py_{buf_name}) {{
                if (PyErr_Occurred()) {{
                    return;
                }}
                throw std::runtime_error("PyObject_CallObject {python_kernel_name} failed");
            }}
            """)

        if raw_outputs:
            num_returned_outputs = 0
            returned_output_slots = []
            for output_arg, raw_output_arg in zip(output_args, raw_outputs):
                if isinstance(raw_output_arg, ir.MutationOutput):
                    continue
                if output_arg is not None:
                    returned_output_slots.append((num_returned_outputs, output_arg))
                num_returned_outputs += 1
        else:
            num_returned_outputs = len(output_args)
            returned_output_slots = [
                (idx, output_arg)
                for idx, output_arg in enumerate(output_args)
                if output_arg is not None
            ]

        # custom_op_wrapper returns a bare capsule only for a single, non-list
        # Tensor return. A Tensor[] return (even of length 1) or multiple returns
        # come back as a Python list that must be indexed with PyList_GET_ITEM.
        schema_returns = op_overload._schema.returns
        returns_python_list = len(schema_returns) != 1 or isinstance(
            schema_returns[0].real_type, torch.ListType
        )
        if (
            num_returned_outputs == 1
            and returned_output_slots
            and not returns_python_list
        ):
            # result is a single tensor
            _, output = returned_output_slots[0]
            lines += f"{output} = reinterpret_cast<AtenTensorHandle>(PyCapsule_GetPointer(py_{buf_name}.get(), NULL));\n"
        else:
            # result is a list of tensors (Tensor[] or multiple returns)
            for idx, output_arg in returned_output_slots:
                lines += f"{output_arg} = reinterpret_cast<AtenTensorHandle>(PyCapsule_GetPointer(PyList_GET_ITEM(py_{buf_name}.get(), {idx}), NULL));\n"

        if raw_outputs:
            declarations_before_scope = [
                f"RAIIAtenTensorHandle {output_arg};"
                for output_arg, raw_output_arg in zip(output_args, raw_outputs)  # type: ignore[arg-type]
                if output_arg is not None
                and not isinstance(raw_output_arg, ir.MutationOutput)
            ]
        else:
            declarations_before_scope = [
                f"RAIIAtenTensorHandle {output_arg};"
                for output_arg in output_args  # type: ignore[arg-type]
                if output_arg is not None
            ]
        # The record opens the block ahead of the GIL acquisition: acquiring the
        # GIL is often the dominant cost of this fallback, so an event starting
        # after it would hide the very thing being profiled.
        lines_before_acquire = (
            [_record_function_handle_line(str(op_overload))]
            if kernel_profile_enabled()
            else []
        )
        scope_gil_acquire = self.generate_scoped_gil_acquire(
            declarations_before_scope, lines, lines_before_acquire
        )
        self.writelines(scope_gil_acquire)

    def generate_fallback_kernel_with_runtime_lookup_aot(
        self,
        op_overload: torch._ops.OpOverload | torch._ops.HigherOrderOperator,
        raw_args: Sequence[Any],
        output_args: _OUTPUT_ARGS_TYPE,
        raw_outputs: Sequence[ir.Buffer],
    ) -> None:
        (
            tensor_call_args,
            int_call_args,
        ) = self.generate_extern_kernel_args_decl_if_needed(
            op_overload,
            raw_args,
            output_args,
            raw_outputs,
        )
        # force both temporary arrays to generate mutable data pointers, since the proxy
        # executor signature requires that datatype
        int_call_str = self._generate_temporary_array_pointer(
            "int64_t", int_call_args, force_mutable=True
        )
        tensor_call_args = self.codegen_runtime_lookup_tensor_call_args(
            tensor_call_args
        )
        tensor_call_str = self._generate_temporary_array_pointer(
            "AtenTensorHandle", tensor_call_args, force_mutable=True
        )

        extern_kernel_node_index = len(V.extern_kernel_nodes) - 1
        enable_kernel_profile = kernel_profile_enabled()
        if enable_kernel_profile:
            self.writeline(EnterKernelProfileScopeLine(self))
            self.write_record_function_handle(str(op_overload))
        self.writeline(
            f"AOTI_TORCH_ERROR_CODE_CHECK(aoti_torch_proxy_executor_call_function(proxy_executor, "
            f"{extern_kernel_node_index}, "
            f"{len(int_call_args)}, "
            f"{int_call_str}, "
            f"{len(tensor_call_args)}, "
            f"{tensor_call_str}));"
        )
        if enable_kernel_profile:
            self.writeline(ExitKernelProfileScopeLine(self))

    def codegen_runtime_lookup_tensor_call_args(
        self, tensor_call_args: Sequence[str]
    ) -> Sequence[str]:
        return tensor_call_args

    def generate_reset_kernel_saved_flags(self):
        pass

    def generate_save_uncompiled_kernels(self):
        pass

    def c_type_for_prim_type(self, val, type_) -> str:
        if isinstance(type_, torch.OptionalType):
            return f"{self.c_type_for_prim_type(val, type_.getElementType())}*"
        elif isinstance(type_, torch.TensorType):
            return "AtenTensorHandle"
        elif isinstance(type_, (torch.IntType, torch.SymIntType)):
            return "int64_t"
        elif isinstance(
            type_, (torch.BoolType, torch.SymBoolType, torch.EnumType)
        ) or repr(type_) in ("Layout", "MemoryFormat", "ScalarType"):
            return "int32_t"
        elif isinstance(type_, torch.FloatType):
            return "double"
        elif isinstance(type_, torch.NumberType):
            if isinstance(val, bool):
                return "int32_t"
            elif isinstance(val, (int, float)):
                return "double"
            elif val is None:
                # This could happen when val is an optional value
                return "double"
            else:
                raise AssertionError(
                    f"Unexpected type in c_type_for_prim_type: {type_=}"
                )
        elif isinstance(type_, torch.StringType):
            return "const char*"
        else:
            raise AssertionError(f"Unexpected type in c_type_for_prim_type: {type_=}")

    def val_to_arg_str_for_prim_type(self, val, type_) -> str:
        # TODO: not using type_ as the first step of refactoring. Will update this later.
        if isinstance(val, bool):
            return "1" if val else "0"
        elif isinstance(val, int):
            # uint64_t is long on Linux, but long long on MacOS and Windows
            return f"{val}LL" if sys.platform in ["darwin", "win32"] else f"{val}L"
        elif isinstance(val, complex):
            return f"c10::complex<double>{{ {self.generate_float_value(val.real)}, {self.generate_float_value(val.imag)} }}"
        elif isinstance(val, str):
            return f'"{val}"'
        elif isinstance(
            val, (ir.Buffer, ir.ReinterpretView, ir.StorageBox, ir.TensorBox)
        ):
            return val.codegen_reference()
        elif isinstance(val, torch.device):
            return self.codegen_device(val)
        elif isinstance(val, torch.dtype):
            return self.codegen_dtype(val)
        elif isinstance(val, torch.layout):
            return self.codegen_layout(val)
        elif isinstance(val, torch.memory_format):
            return self.codegen_memory_format(val)
        elif isinstance(val, float):
            return self.generate_float_value(val)
        elif isinstance(val, (list, tuple)):
            # FIXME: This happens because type_ is not always properly set to torch.ListType
            return f"{{{', '.join(self.val_to_arg_str(x, None) for x in val)}}}"
        elif isinstance(val, SymTypes):
            return cexpr(val.node.expr)
        elif isinstance(val, sympy.Expr):
            return cexpr(val)
        else:
            return repr(val)

    def val_to_arg_str(self, val, type_=None) -> str:
        if val is None:
            # None needs special care. It either represent nullopt or an empty tensor
            if type_ is None or isinstance(type_, torch.OptionalType):
                if type_ is not None and isinstance(
                    type_.getElementType(),
                    (
                        torch.DeviceObjType,
                        torch.ListType,
                        torch.TupleType,
                    ),
                ):
                    return "nullptr, 0"
                return "nullptr"

            if isinstance(type_, torch.TensorType):
                # create an empty tensor, the equivalent of at::Tensor()
                var_name = f"var_{next(self.arg_var_id)}"
                self.writeline(f"AtenTensorHandle {var_name}_handle;")
                self.writeline(
                    f"AOTI_TORCH_ERROR_CODE_CHECK(aoti_torch_new_uninitialized_tensor(&{var_name}_handle));"
                )
                self.writeline(f"RAIIAtenTensorHandle {var_name}({var_name}_handle);")
                return var_name

            raise AssertionError("Can not map None to a known data type")

        if isinstance(type_, torch.OptionalType):
            element_type = type_.getElementType()
            arg_str = self.val_to_arg_str(val, element_type)
            # Handle optional iterables as a special case.  Utilize the
            # temporary_reference function to avoid saving them off and increasing
            # memory usage.
            if isinstance(element_type, (torch.ListType, torch.TupleType)):
                main_value, aux = arg_str.rsplit(", ", maxsplit=1)
                return f"&temporary_reference({main_value}), {aux}"

            # Handle optional tensors as a special case, as above.
            if isinstance(element_type, torch.TensorType):
                return f"&temporary_reference({arg_str}.get())"

            var_name = f"var_{next(self.arg_var_id)}"
            if isinstance(element_type, torch.DeviceObjType):
                main_value, aux = arg_str.rsplit(", ", maxsplit=1)
                self.writeline(f"auto {var_name} = {main_value};")
                return f"&{var_name}, {aux}"

            self.writeline(
                f"{self.c_type_for_prim_type(val, element_type)} {var_name} = {arg_str};"
            )
            return f"&{var_name}"

        if isinstance(type_, (torch.ListType, torch.TupleType)):
            if not isinstance(val, (list, tuple)):
                raise AssertionError(f"{val} does not match with arg type {type_}")
            element_type = type_.getElementType()

            if len(val) == 0:
                # Zero-size array is not supported in the C or C++ standard, so return a
                # nullptr.
                return "nullptr, 0"

            result = [self.val_to_arg_str(x, element_type) for x in val]
            if isinstance(element_type, torch.TensorType):
                result = [f"{t}.get()" for t in result]

            c_type = self.c_type_for_prim_type(val[0], element_type)
            # see the comment in self._generate_temporary_array_pointer for an
            # explanation of why this c_type gets modified
            if isinstance(element_type, torch.OptionalType) and not c_type.startswith(
                "const"
            ):
                c_type = f"const {c_type}"

            # need to pass the array length, because we can't use the std::array member
            # function
            return (
                f"{self._generate_temporary_array_pointer(c_type, result)}, {len(val)}"
            )

        val_is_scalar = isinstance(val, (bool, complex, float, int, *SymTypes))
        if isinstance(type_, torch.TensorType) and val_is_scalar:
            val_str = self.val_to_arg_str_for_prim_type(val, None)
            return self.codegen_scalar_to_tensor(val_str)

        return self.val_to_arg_str_for_prim_type(val, type_)

    def create_tmp_raii_handle_var_if_needed(
        self, handle: str, writer: HasWriteLine | list[str] | None = None
    ) -> str:
        """If the input handle is an rvalue RAII tensor, creates an lvalue variable for
        it in writer.  Returns a variable name that can be used to access handle."""
        if not handle.startswith(
            (
                "borrow_arrayref_tensor_as_tensor(",
                "copy_arrayref_tensor_to_tensor(",
                "wrap_with_raii_handle_if_needed(",
                "RAIIAtenTensorHandle(",
            )
        ):
            return handle

        tmp_var_name = f"var_{next(self.arg_var_id)}"
        call_str = f"auto {tmp_var_name} = {handle};"

        if writer is None:
            self.writeline(call_str)
        elif isinstance(writer, list):
            writer.append(call_str)
        else:
            writer.writeline(call_str)

        return tmp_var_name

    @contextlib.contextmanager
    def kernel_profile_scope(
        self,
        kernel_name: str,
        node_schedule: Sequence[BaseSchedulerNode] | ExternKernel,
        enabled: bool | None = None,
    ):
        """Emit a kernel call inside a profiling {} scope block:

            {
            KernelContextGuard _ctx("{kernel_name}", {stack_trace_str});
            ... operations...
            }

        Owning both braces here is what keeps kernel_profile_scope_depth
        balanced: the depth decides whether a symbolic numel is redeclared, so
        leaking it past a kernel that failed to emit would mis-scope every
        numel after it.

        enabled defaults to config.cpp.enable_kernel_profile and is read once,
        so the block cannot open and fail to close. Callers that also record a
        RecordFunction pass kernel_profile_enabled() instead, which additionally
        requires a platform where the handle exists.
        """
        if enabled is None:
            enabled = config.cpp.enable_kernel_profile
        # `config.memory_planning` routes allocations through MemoryPlanner
        # instead of memory_plan_reuse, and only the latter treats these braces
        # as a boundary. A pool first created inside a block would be declared
        # there and named by a line after it, so leave the block unopened
        # rather than emit code that cannot compile.
        enabled = enabled and not config.memory_planning
        try:
            if enabled:
                self.kernel_profile_scope_depth += 1
                before = len(self.lines)
                self.writeline(EnterKernelProfileScopeLine(self))
                if self.kernel_profile_scope_depth == 1 and len(self.lines) > before:
                    # Only meaningful while lines are still being collected.
                    # Once they are being codegen'd, writeline emits straight
                    # into the output buffer and there is nothing to insert in
                    # front of -- nor any caller left that would want to.
                    self.kernel_profile_scope_hoist_index = before
                if config.cpp.enable_kernel_context_guard:
                    self.write_kernel_context_guard(kernel_name, node_schedule)
            yield
        finally:
            if enabled:
                self.kernel_profile_scope_depth -= 1
                self.writeline(ExitKernelProfileScopeLine(self))
                if self.kernel_profile_scope_depth == 0:
                    self.kernel_profile_scope_hoist_index = None

    def push_kernel_profile_scope_state(self):
        # A cache hit returns a var name without redeclaring it, so an entry
        # first declared inside the block would be handed to a caller after it.
        # declared_int_array_vars is left alone: names are freshly generated
        # and the set only dedups, so an extra declaration outside is harmless.
        self._kernel_profile_scope_state.append(dict(self.codegen_int_array_var_cache))

    def pop_kernel_profile_scope_state(self):
        self.codegen_int_array_var_cache = self._kernel_profile_scope_state.pop()

    def write_kernel_context_guard(
        self,
        kernel_name: str,
        node_schedule: Sequence[BaseSchedulerNode] | ExternKernel,
    ):
        def aggregate_stack_traces(
            node_schedule: Sequence[BaseSchedulerNode] | ExternKernel,
        ) -> OrderedSet[str]:
            if isinstance(node_schedule, list):
                return functools.reduce(
                    lambda a, b: a | b,
                    [
                        # pyrefly: ignore [missing-attribute]
                        node.node.get_stack_traces()
                        for node in node_schedule
                        if hasattr(node, "node") and node.node
                    ],
                    OrderedSet(),
                )
            elif isinstance(node_schedule, ExternKernel):
                return node_schedule.get_stack_traces()
            else:
                return OrderedSet()

        stack_trace_str = 'R"('
        stack_traces = aggregate_stack_traces(node_schedule)

        for stack_trace in stack_traces:
            for line in stack_trace.split("\n"):
                stack_trace_str += f"\n{line}"
            stack_trace_str += "\n"
        stack_trace_str += ')"'
        self.writeline(f'KernelContextGuard _ctx("{kernel_name}", {stack_trace_str});')

    def records_profiling_args(self) -> bool:
        return True

    def scatter_fallback_kernel_name(self, kernel_name: str) -> str:
        # TODO: consider remove "_out" and add missing inplace variants to fallback_ops.py
        return kernel_name.replace("__", "_") + "_out"

    def generate_wrapper_call_locals(self) -> None:
        if self.record_call_sites:
            self.wrapper_call.writeline(
                "RAIIAtenRecordFunctionHandle call_site_record_;"
            )

    def _end_call_site_record(self) -> None:
        # Keep output copies out of the last call site's record.
        if self.record_call_sites:
            self.wrapper_call.writeline("call_site_record_.reset();")

    def write_provenance_profiler_marker(self, marker: str) -> None:
        if not self.record_call_sites:
            return
        # Move-assignment would start the new record before ending the old one.
        self.writeline("call_site_record_.reset();")
        self.writeline(
            f'call_site_record_ = RAIIAtenRecordFunctionHandle("{marker}", nullptr);'
        )

    def write_record_function_handle(
        self,
        kernel_name: str,
        profiling_args: Sequence[str | None] | None = None,
    ):
        if profiling_args:
            ivalue_lines, inputs_vec = _profiling_ivalue_lines(
                _record_function_var(kernel_name), profiling_args
            )
            self.writelines(ivalue_lines)
            self.writeline(_record_function_handle_line(kernel_name, inputs_vec))
        else:
            self.writeline(_record_function_handle_line(kernel_name))
