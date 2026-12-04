"""Which custom ops a precompile artifact calls, and what registers them.

A compiled graph calls ``torch.ops.<ns>.<op>`` directly, so nothing on the serving
path imports the module that registers an op outside aten. This module finds the
ops a capture calls (``_op_names``, ``_called_op_names``), works out which
importable modules register them and their kernels (``_custom_op_modules``), and
writes the artifact section that imports those modules and checks the ops and
kernels are registered at load (``_write_custom_op_imports``). Both the make_fx
capture in ``torch/_precompile.py`` and the multi-graph capture in
``torch/_dynamo/precompile_package.py`` use it. ``_warn_unregistered_ops``, which
warns about the ops this module could not resolve, stays in ``torch._precompile``.
"""

from __future__ import annotations

import ast
import functools
import inspect
import os
import re
import sys
from collections.abc import (
    Callable,  # noqa: TC003
    Iterable,  # noqa: TC003
    Sequence,  # noqa: TC003
)
from types import MappingProxyType
from typing import Literal, NamedTuple, TYPE_CHECKING

import torch
import torch.utils._pytree as pytree


if TYPE_CHECKING:
    from collections.abc import Mapping

    from torch._functorch._aot_autograd.codegen import PySourceBuilder


def _overload_names(op: object) -> set[tuple[str, str]]:
    """The ``(ns::op, overload)`` names of ``op`` if it is an operator: its own,
    or every overload's for an ``OpOverloadPacket`` but its TorchScript-only ones."""
    if isinstance(op, torch._ops.OpOverloadPacket):
        ops = [getattr(op, name) for name in op.overloads()]
        ops = [o for o in ops if torch._C._dispatch_has_kernel(o._name)]
    else:
        ops = [op]
    return {
        (o._schema.name, o._schema.overload_name)
        for o in ops
        if isinstance(o, torch._ops.OpOverload)
    }


def _op_names(gm: torch.fx.GraphModule) -> set[tuple[str, str]]:
    """The ``(ns::op, overload)`` names of the operators ``gm`` and its subgraphs
    call, directly or passed to a higher-order op."""
    names: set[tuple[str, str]] = set()
    for module in gm.modules():
        graph = getattr(module, "graph", None)
        if not isinstance(graph, torch.fx.Graph):
            continue
        for node in graph.nodes:
            if node.op != "call_function":
                continue
            for op in (node.target, *pytree.tree_leaves((node.args, node.kwargs))):
                names |= _overload_names(op)
    return names


def _called_op_names(python_code: str) -> set[tuple[str, str]]:
    """The ``(ns::op, overload)`` names of the ``torch.ops.<ns>.<op>.<overload>``
    calls in Inductor's generated code. Unlike the captured graph, this omits ops
    Inductor decomposed or lowered and includes ops a post-grad pass inserted."""
    names: set[tuple[str, str]] = set()
    for node in ast.walk(ast.parse(python_code)):
        parts = []
        while isinstance(node, ast.Attribute):
            parts.append(node.attr)
            node = node.value
        if isinstance(node, ast.Name) and node.id == "torch" and len(parts) == 4:
            overload, op, ns, ops = parts
            if ops == "ops":
                names.add((f"{ns}::{op}", "" if overload == "default" else overload))
    return names


def _importable_module(name: str) -> bool:
    """Whether the loaded module ``name`` can be imported by name in another
    process. Under ``python -m``, ``__main__`` (and a spawn worker's
    ``__mp_main__``) carries the spec of the module it ran; running a directory
    or zipapp names that spec ``__main__``."""
    spec = getattr(sys.modules.get(name), "__spec__", None)
    return name != "__main__" and spec is not None and spec.name == name


def _custom_op_module(op_name: str, overload: str) -> str | None:
    """The importable module that registers ``op_name``, if one is known: the one
    defining the function ``torch.library.custom_op`` wrapped, or the one a C++ op
    names with ``m.set_python_module``."""
    from torch._library.custom_ops import OPDEFS

    qualname = f"{op_name}.{overload}" if overload else op_name
    if (opdef := OPDEFS.get(qualname)) is not None:
        name = getattr(opdef._init_fn, "__module__", None)
    else:
        pystub = torch._C._dispatch_pystub(op_name, overload)
        name = pystub[0] if pystub is not None else None
    return name if name is not None and _importable_module(name) else None


def _registration_site(op_name: str, overload: str) -> str:
    """The ``file:line`` that defined ``op_name``, as recorded at build time ("" if
    none)."""
    try:
        debug = torch._C._dispatch_find_schema_or_throw(op_name, overload).debug()
    except RuntimeError:
        return ""
    return debug.removeprefix("registered at ")


def _registration_path(op_name: str, overload: str) -> str:
    """The file that defined ``op_name``, as recorded at build time ("" if none)."""
    return _registration_site(op_name, overload).rpartition(":")[0]


@functools.cache
def _torch_source_root() -> str | None:
    """The source root torch's C++ op registrations recorded at build time (the CI
    checkout in a wheel), from a generated and a hand-written aten schema."""
    paths = [
        _registration_path("aten::add", "Tensor"),
        _registration_path("aten::quantized_lstm", "input"),
    ]
    try:
        root = os.path.commonpath(paths) if all(paths) else None
    except ValueError:
        return None
    # Paths sharing only a filesystem root (an out-of-tree build) match any path.
    return root if root and root != os.path.dirname(root) else None


def _torch_cpp_op(op_name: str, overload: str) -> bool:
    """Whether ``import torch`` registers ``op_name`` from C++: its namespace is one
    of torch's, and it is not an extension's that adds ops to that namespace from a
    C++ source outside torch's root. Paths alone cannot decide: an extension built in
    a checkout, or under a directory the root shares, lies inside the root. One that
    is built in torch's checkout and adds ops to a torch namespace is taken for
    torch's."""
    if op_name.split("::")[0] not in _TORCH_OP_NAMESPACES:
        return False
    root = _torch_source_root()
    path = _registration_path(op_name, overload)
    if path.endswith(".py"):
        # A torch helper's Library records itself for any caller.
        torch_file = path.startswith(os.path.join(_TORCH_DIR, ""))
        return torch_file and not path.startswith(_TORCH_OP_HELPERS)
    if root is None or not path:
        return True
    path = os.path.normcase(os.path.normpath(path))
    return path.startswith(os.path.normcase(os.path.join(root, "")))


# Torch's namespaces defined from C++.
_TORCH_OP_NAMESPACES = frozenset(
    "aten prim inductor inductor_prims profiler quantized _quantized quantization"  # noqa: SIM905
    " sparse c10d _c10d_functional _c10d_functional_autograd _dtensor symm_mem fsdp"
    " mkl mkldnn mkldnn_prepacked onednn static_runtime xnnpack prepacked vulkan"
    " vulkan_prepack metal metal_prepack vulkan_quantized _nnapi _native_aot".split()
)
_TORCH_DIR = os.path.dirname(torch.__file__)
# torch's helpers that build a Library for the caller's namespace record themselves;
# torch.library.define and impl record their caller in REGISTRATION_CALLERS instead.
_TORCH_OP_HELPERS = tuple(
    os.path.join(_TORCH_DIR, name) for name in ("library.py", "_library", "_custom_op")
)
# The modules defining prims with torch._prims._make_prim, which records itself.
_TORCH_PRIM_MODULES = (
    "torch._prims",
    "torch._inductor.inductor_prims",
    "torch._dynamo.tensor_version_op",
)
# Torch ops defined only when a function runs, not by a module import, and what
# must run on the serving host before the artifact loads.
_CUDA_INIT = "CUDA initialization (torch.cuda.init()) with the triton package installed"
_TORCH_LAZY_OPS = MappingProxyType(
    {
        "_inductor_debug::check_memory_step": "torch._inductor.runtime.debug_utils.register_check_mem_op()",
        "semi_structured::cusparselt_mm": "torch.sparse.semi_structured._ensure_cusparselt_mm_registered()",
        "semi_structured::cutlass_mm": "torch.sparse.semi_structured._ensure_cutlass_mm_registered()",
    }
)
# The op names come from a process-global counter, so only the same call sequence
# reproduces them.
_TORCH_LAZY_OP_NAMESPACES = MappingProxyType(
    {"_native": "a torch._native register_op_override call"}
)


def _file_modules() -> dict[str, str]:
    """The importable modules in ``sys.modules`` by the real path of their file."""
    modules: dict[str, str] = {}
    for name, module in list(sys.modules.items()):
        path = getattr(module, "__file__", None)
        if isinstance(path, str) and _importable_module(name):
            modules.setdefault(os.path.realpath(path), name)
    return modules


def _library_op_module(
    op_name: str, overload: str, file_modules: Callable[[], dict[str, str]]
) -> str | None:
    """The module whose import registers ``op_name``, if a loaded module defines it:
    the one creating the ``torch.library.Library`` that defines it, or whose body
    calls ``torch.library.define``. ``file_modules`` is ``_file_modules``."""
    from torch._library.utils import REGISTRATION_CALLERS

    path = _registration_path(op_name, overload)
    if path.startswith(_TORCH_OP_HELPERS):
        qualname = f"{op_name}.{overload}" if overload else op_name
        module, site = REGISTRATION_CALLERS.get((qualname, ""), ("__main__", ""))
        defined = site == _registration_site(op_name, overload)
        return module if defined and _importable_module(module) else None
    if not path.endswith(".py"):
        return None
    return file_modules().get(os.path.realpath(path))


def _kernel_paths(qualname: str) -> dict[str, str]:
    """The files registering the active kernels of ``qualname``, by key."""
    pattern = r"^(\w+)(?:\[alias\])?: registered at (.+):\d+ ::"
    return dict(re.findall(pattern, torch._C._dispatch_dump(qualname), re.MULTILINE))


def _kernel_modules(
    qualname: str,
    paths: dict[str, str],
    callers: dict[str, str],
    keys: tuple[str, ...],
    file_modules: Callable[[], dict[str, str]],
    shadowing: bool = False,
) -> dict[str, str]:
    """The importable modules outside torch registering the active kernel of
    ``qualname`` for each of ``keys``, by key: the one whose body called
    ``torch.library.impl`` or ``register_kernel`` for it, else the one that
    constructed its ``torch.library.Library``. Often not the module defining the op,
    and only for the keys where that kernel replaced another if ``shadowing``.
    ``paths`` is ``_kernel_paths(qualname)`` and ``callers`` is ``kernel_callers``'s.
    A kernel registered through another module's Library records that module, not
    the one calling ``impl``."""
    if shadowing:
        # A replaced kernel's line reads "CPU (inactive): registered at ...".
        inactive = r"^(\w+)(?:\[alias\])? \(inactive\):"
        replaced = re.findall(inactive, torch._C._dispatch_dump(qualname), re.MULTILINE)
        keys = tuple(k for k in keys if k in replaced)
    modules = {
        k: callers.get(k) or file_modules().get(os.path.realpath(p))
        for k, p in paths.items()
        if k in keys and p.endswith(".py")
    }
    return {
        k: m
        for k, m in modules.items()
        if m and m.partition(".")[0] != "torch" and _importable_module(m)
    }


def _op_registration(
    op_name: str, overload: str, file_modules: Callable[[], dict[str, str]]
) -> tuple[Literal["lazy", "module", "torch", "unrecorded"], str]:
    """What registers ``op_name`` on a fresh host: ``("lazy", setup)`` for a torch op
    defined only once ``setup`` runs, ``("module", name)`` for one an importable
    module registers, ``("torch", "")`` for one ``import torch`` registers from C++,
    and ``("unrecorded", "")`` otherwise."""
    ns, _, name = op_name.partition("::")
    if op_name in _TORCH_LAZY_OPS:
        return "lazy", _TORCH_LAZY_OPS[op_name]
    if ns == "triton" and any(k == name for k, _ in torch._TritonLibrary.ops_table):
        return "lazy", _CUDA_INIT
    if ns in _TORCH_LAZY_OP_NAMESPACES:
        return "lazy", _TORCH_LAZY_OP_NAMESPACES[ns]
    module = None
    if ns == "prims":
        # torch._prims._make_prim defines every prim from its own function.
        op = getattr(getattr(torch.ops.prims, name), overload or "default")
        modules = (sys.modules.get(m) for m in _TORCH_PRIM_MODULES)
        owners = (m for m in modules if m and any(v is op for v in vars(m).values()))
        module = next((m.__name__ for m in owners), None)
    if module is None:
        module = _custom_op_module(op_name, overload) or _library_op_module(
            op_name, overload, file_modules
        )
        # A prim another module makes with _make_prim is registered from torch._prims.
        if ns == "prims" and module in _TORCH_PRIM_MODULES:
            module = None
    if module is not None:
        return "module", module
    return ("torch" if _torch_cpp_op(op_name, overload) else "unrecorded"), ""


class _CustomOpModules(NamedTuple):
    """What registers a capture's custom ops, from ``_custom_op_modules``."""

    # The modules registering the ops, in the order their imports finished, which
    # load replays with the modules of overriding kernels last.
    modules: tuple[str, ...]
    # The custom ops no importable module is known to register.
    unrecorded: tuple[tuple[str, str], ...]
    # The ops torch defines only at runtime, by the setup that defines them.
    lazy: tuple[tuple[str, tuple[str, ...]], ...]
    # The custom ops with a kernel for the keys no importable module is known to
    # register (a torch helper's, a C++ extension's or __main__'s).
    unrecorded_kernels: tuple[tuple[str, str], ...] = ()
    # The ``(op, key)`` of those kernels registered from __main__, by a C++
    # extension, or by a torch.library helper (register_kernel, impl) called from
    # __main__ or a module that is not importable.
    untracked_kernels: tuple[tuple[str, str], ...] = ()


def _custom_op_modules(
    op_keys: Mapping[tuple[str, str], tuple[str, ...]],
) -> _CustomOpModules:
    """What registers the ops in ``op_keys`` and their active kernels for the op's
    keys; pass it to ``_warn_unregistered_ops``."""
    from torch._library.utils import kernel_callers

    has_kernel = torch._C._dispatch_has_kernel_for_dispatch_key
    modules: set[str] = set()
    unrecorded: set[tuple[str, str]] = set()
    unrecorded_kernels: set[tuple[str, str]] = set()
    untracked_kernels: set[tuple[str, str]] = set()
    torch_dir = os.path.join(os.path.realpath(_TORCH_DIR), "")
    lazy: dict[str, set[str]] = {}
    file_modules = functools.cache(_file_modules)
    for (op_name, overload), keys in op_keys.items():
        kind, value = _op_registration(op_name, overload, file_modules)
        if kind == "lazy":
            lazy.setdefault(value, set()).add(op_name)
            continue
        qualname = f"{op_name}.{overload}" if overload else op_name
        paths = _kernel_paths(qualname)
        callers = kernel_callers(qualname)
        kernels = _kernel_modules(qualname, paths, callers, keys, file_modules)
        modules.update(kernels.values())
        if kind == "module":
            modules.add(value)
        elif kind == "unrecorded":
            unrecorded.add((op_name, overload))
        # torch registers the kernels of its own ops.
        if kind == "torch" or value.partition(".")[0] == "torch":
            continue
        for k in keys:
            if k in kernels or not has_kernel(qualname, k):
                continue
            caller = callers.get(k)
            if k not in paths:
                unrecorded_kernels.add((op_name, overload))
            elif kind == "module" and not paths[k].endswith(".py"):
                # Taken as registered by the C++ extension the op's module loads.
                unrecorded_kernels.add((op_name, overload))
            elif not os.path.realpath(paths[k]).startswith(torch_dir):
                untracked_kernels.add((qualname, k))
                unrecorded_kernels.add((op_name, overload))
            elif caller is None:
                # Through a Library torch made, as _scoped_library's, and not by
                # the last register_kernel or torch.library.impl call recorded.
                unrecorded_kernels.add((op_name, overload))
            elif caller.partition(".")[0] != "torch":
                untracked_kernels.add((qualname, k))
                unrecorded_kernels.add((op_name, overload))
    lazy_ops = tuple((s, tuple(sorted(ops))) for s, ops in sorted(lazy.items()))
    ordered = tuple(m for m in sys.modules if m in modules)
    return _CustomOpModules(
        ordered,
        tuple(sorted(unrecorded)),
        lazy_ops,
        tuple(sorted(unrecorded_kernels)),
        tuple(sorted(untracked_kernels)),
    )


def _custom_ops(op_names: Iterable[tuple[str, str]]) -> tuple[tuple[str, str], ...]:
    """The ops among ``op_names`` outside aten, which the artifact checks are
    registered once its imports ran. Prims are kept: inductor's and dynamo's are
    registered only once their modules are imported."""
    return tuple(sorted(n for n in op_names if not n[0].startswith("aten::")))


_COMPOSITE_KERNEL_KEYS = (
    "CompositeImplicitAutograd",
    "CompositeExplicitAutograd",
    "CompositeExplicitAutogradNonFunctional",
)
# The dispatch keys whose kernels an artifact checks are still registered at load,
# when its graph's tensors are unknown.
_KERNEL_KEYS = ("CPU", "CUDA", "XPU", "MPS", "PrivateUse1", *_COMPOSITE_KERNEL_KEYS)


def _graph_kernel_keys(
    gm: torch.fx.GraphModule, example_inputs: Sequence[object]
) -> tuple[str, ...]:
    """The dispatch keys an artifact of ``gm`` runs kernels under: the composite
    keys and the backend keys of its tensors and ``example_inputs`` (``SparseCPU``
    for a sparse CPU one). A real-mode trace leaves no ``meta["val"]`` for a sparse
    tensor, so one the graph creates adds no key."""
    # A tensor's backend key is its highest key below BackendSelect.
    below = torch._C._dispatch_keyset_full_after(torch._C.DispatchKey.BackendSelect)
    vals = [
        node.meta.get("val")
        for module in gm.modules()
        if isinstance(graph := getattr(module, "graph", None), torch.fx.Graph)
        for node in graph.nodes
    ]
    backends = {
        (torch._C._dispatch_keys(leaf) & below).highestPriorityTypeId().name
        for leaf in pytree.tree_leaves((vals, list(example_inputs)))
        if isinstance(leaf, torch.Tensor)
    }
    # Many per-backend keys, e.g. QuantizedMeta, have names the dispatcher cannot
    # parse back, so no kernel can be checked under them.
    parseable = {k for k in backends if torch._C._parse_dispatch_key(k) is not None}
    return (*sorted(parseable - {"Undefined"}), *_COMPOSITE_KERNEL_KEYS)


def _device_kernel_keys(device_types: Iterable[str]) -> tuple[str, ...]:
    """The composite keys and the backend keys of ``device_types``."""
    backends = {torch._C._dispatch_key_for_device(t) for t in device_types}
    return (*sorted(backends), *_COMPOSITE_KERNEL_KEYS)


def _write_custom_op_imports(
    buf: PySourceBuilder,
    modules: tuple[str, ...],
    ops: tuple[tuple[str, str], ...],
    keys: Mapping[tuple[str, str], tuple[str, ...]],
    call: bool = True,
) -> None:
    # A compiled graph calls torch.ops.<ns>.<op> directly, so nothing on the serving
    # path imports the module that registers the op. The recorded modules are the
    # ones that constructed each Library used for the op's define and impls, or whose
    # body called torch.library.define, impl or register_kernel. That misses a module
    # calling impl on another module's Library (and an op defined from __main__ has
    # none), so the imports are best effort and the ops and their kernels are checked.
    if not ops:
        return
    buf.writeline("# " + "=" * 70)
    buf.writeline("# 0. The modules registering the custom ops the graphs call")
    buf.writeline("# " + "=" * 70)
    buf.writeline(f"CUSTOM_OP_MODULES = {modules!r}")
    buf.writeline(f"CUSTOM_OPS = {ops!r}")
    # A kernel is often registered by a module other than the op's own, so the
    # schema alone does not show the op can run.
    has_kernel = torch._C._dispatch_has_kernel_for_dispatch_key
    kernels = {}
    file_modules = functools.cache(_file_modules)
    from torch._library import custom_ops
    from torch._library.utils import kernel_callers

    custom_ops_file = os.path.realpath(custom_ops.__file__)
    overrides = {}
    for name, overload in ops:
        qualname = f"{name}.{overload}" if overload else name
        # Despite its name, _dispatch_has_kernel only tests that the op exists,
        # which _dispatch_has_kernel_for_dispatch_key requires (it raises otherwise).
        op_exists = torch._C._dispatch_has_kernel(qualname)
        op_keys = keys[name, overload]
        if op_exists and (
            found := tuple(k for k in op_keys if has_kernel(qualname, k))
        ):
            kernels[qualname] = found
            paths = _kernel_paths(qualname)
            # register_kernel from another module replaces only the kernel the
            # custom_op's own dispatcher kernel calls, so its caller is recorded.
            callers = kernel_callers(qualname)
            own = _custom_op_module(name, overload)
            owners = {
                k: c
                for k in found
                if (c := callers.get(k)) is not None
                and c != own
                and c.partition(".")[0] != "torch"
                and _importable_module(c)
                and os.path.realpath(paths.get(k, "")) == custom_ops_file
            }
            owners |= _kernel_modules(
                qualname, paths, callers, op_keys, file_modules, True
            )
            if owners:
                overrides[qualname] = owners
    buf.writeline(f"CUSTOM_OP_KERNELS = {kernels!r}")
    # By op and key, the module registering a kernel the graph ran over another one
    # for the same key, or a custom_op's kernel through register_kernel from a module
    # other than the op's. The replaced kernel passes the check above, and would run
    # in its place if the module failed to import, registered it only when called,
    # or was imported before the replaced kernel's module.
    buf.writeline(f"CUSTOM_OP_OVERRIDE_MODULES = {overrides!r}")
    from torch import _precompile_driver as driver

    buf.writeline(inspect.getsource(driver._import_custom_op_modules).rstrip())
    if call:
        buf.writeline("_import_custom_op_modules()")
        buf.writeline("del _import_custom_op_modules")
    buf.writeline("")
