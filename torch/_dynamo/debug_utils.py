"""
Debug utilities for TorchDynamo compilation and execution.

This module provides various debugging tools and utilities for TorchDynamo, including:

- Minification support for reducing test cases while preserving bugs
- Input/output handling via InputReader and InputWriter for reproducible testing
- Accuracy checking between original and compiled models
- Neural network module string conversion via NNModuleToString
- Profiling tools and system information collection
- Buck build system integration for Meta-internal testing

Key classes:
- InputReader/InputWriter: Handle serialization of model inputs/outputs
- NNModuleToString: Converts nn.Modules to string representations
- BuckTargetWriter: Manages Buck build system integration
"""

from __future__ import annotations

import atexit
import copy
import cProfile
import functools
import getpass
import inspect
import itertools
import json
import keyword
import logging
import os
import re
import subprocess
import sys
import tempfile
import textwrap
from collections import Counter
from importlib import import_module
from typing import Any, cast, TYPE_CHECKING, TypeVar

import torch
import torch._prims_common as utils
import torch._subclasses.meta_utils
from torch import Tensor
from torch._dynamo.testing import rand_strided
from torch._inductor.cpp_builder import normalize_path_separator
from torch._logging import warning_once
from torch._prims_common import is_float_dtype
from torch.multiprocessing.reductions import StorageWeakRef
from torch.utils._config_module import ConfigModule
from torch.utils._content_store import (
    _check_storage_nbytes,
    ContentStoreReader,
    ContentStoreWriter,
)

from . import config
from .utils import clone_inputs, get_debug_dir, warn_once


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from torch.hub import tqdm
    from torch.storage import UntypedStorage


log = logging.getLogger(__name__)

T = TypeVar("T")


inductor_config = import_module("torch._inductor.config")
use_buck = inductor_config.is_fbcode()

if use_buck:
    import libfb.py.build_info


# pyrefly: ignore [implicit-any]
extra_deps = []
extra_imports = ""
cur_target = ""
if use_buck:
    extra_deps = [
        "//caffe2/torch/fb/sparsenn:sparsenn_operators_gpu",
        "//caffe2/torch/fb/sparsenn:sparsenn_operators",
        "//deeplearning/fbgemm/fbgemm_gpu:sparse_ops_cpu",
        "//deeplearning/fbgemm/fbgemm_gpu:sparse_ops",
    ]
    cur_target = libfb.py.build_info.BuildInfo.get_build_rule().replace("fbcode:", "//")  # type: ignore[possibly-undefined]
    # Preload common fbcode custom-op libraries so repros that use those ops
    # work out of the box. Best-effort: a repro whose graph doesn't use these
    # ops (or that is run outside a buck target linking them) must not fail
    # just because the library isn't present.
    _extra_deps_list = "\n".join(f'    "{x}",' for x in extra_deps)
    extra_imports = (
        f"for _extra_dep in [\n{_extra_deps_list}\n]:\n"
        "    try:\n"
        "        torch.ops.load_library(_extra_dep)\n"
        "    except OSError:\n"
        "        pass\n"
    )


BUCK_CMD_PREFIX = ["buck2", "run", "@mode/dev-nosan"]


class BuckTargetWriter:
    def __init__(self, filename: str) -> None:
        self.subdir, self.py_file = os.path.split(os.path.abspath(filename))
        self.target = self.py_file.replace(".py", "")

        # Get main_module path from fbcode
        self.path = f"{self.subdir.replace('/', '.')}.{self.target}"
        self.path = self.path[self.path.find("fbcode.") :]
        self.path = self.path[7:]

        # Get cmd line path
        tmp = self.subdir
        tmp = tmp[tmp.find("fbcode/") :][7:]
        self.cmd_line_path = f"//{tmp}:{self.target}"

    def build(self) -> str:
        extra_cpp_deps = "\n".join([f'        "{x}",' for x in extra_deps])
        return textwrap.dedent(
            f"""
load("@fbcode_macros//build_defs:python_binary.bzl", "python_binary")

python_binary(
    name="{self.target}",
    srcs = ["{self.py_file}"],
    compile = False,
    deps = [
        "//caffe2:torch",
        "//caffe2:libtorch",
        "//caffe2/functorch:functorch",
        "//triton:triton",
        "{cur_target}",
    ],
    cpp_deps = [
{extra_cpp_deps}
    ],
    main_module = "{self.path}",
    par_style = "xar",
)
"""
        )

    def write(self, print_msg: bool = True) -> list[str]:
        target_file = os.path.join(self.subdir, "TARGETS")
        with open(target_file, "w") as fd:
            fd.write(self.build())
        # log.warning("Wrote isolation TARGETS file at %s", target_file)
        cmd_split = BUCK_CMD_PREFIX + [self.cmd_line_path]
        if print_msg:
            log.warning(
                "Found an example that reproduces the error. Run this cmd to repro - %s",
                " ".join(cmd_split),
            )
        return cmd_split


def minifier_dir() -> str:
    path = os.path.join(get_debug_dir(), "minifier")
    if path is None:
        path = f"{tempfile.gettempdir()}/minifier_{getpass.getuser()}"
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)
    return path


MAX_CONSTANT_NUMEL_INLINE = 4


class UnsupportedNNModuleError(AssertionError):
    pass


class NNModuleToString:
    fake_quant_modules = {
        "torch.ao.quantization.fake_quantize.FakeQuantize",
        "torch.ao.quantization.fake_quantize.FusedMovingAvgObsFakeQuantize",
    }

    qat_conv_modules = {
        "torch.ao.nn.qat.modules.conv.Conv1d",
        "torch.ao.nn.qat.modules.conv.Conv2d",
        "torch.ao.nn.qat.modules.conv.Conv3d",
        "torch.ao.nn.intrinsic.qat.modules.conv_fused.ConvBn1d",
        "torch.ao.nn.intrinsic.qat.modules.conv_fused.ConvBn2d",
        "torch.ao.nn.intrinsic.qat.modules.conv_fused.ConvBn3d",
        "torch.ao.nn.intrinsic.qat.modules.conv_fused.ConvBnReLU1d",
        "torch.ao.nn.intrinsic.qat.modules.conv_fused.ConvBnReLU2d",
        "torch.ao.nn.intrinsic.qat.modules.conv_fused.ConvBnReLU3d",
        "torch.ao.nn.intrinsic.qat.modules.conv_fused.ConvReLU1d",
        "torch.ao.nn.intrinsic.qat.modules.conv_fused.ConvReLU2d",
        "torch.ao.nn.intrinsic.qat.modules.conv_fused.ConvReLU3d",
    }

    qat_linear_modules = {
        "torch.ao.nn.qat.modules.linear.Linear",
        "torch.ao.nn.intrinsic.qat.modules.linear_relu.LinearReLU",
    }

    # x86 currently aliases fbgemm in repr, so emit fbgemm as the canonical
    # constructor for both until those default qconfigs diverge.
    default_qat_qconfig_backends = ("fbgemm", "x86", "qnnpack", "onednn")

    safe_reprs = [
        torch.nn.Linear,
        torch.nn.Conv1d,
        torch.nn.Conv2d,
        torch.nn.Conv3d,
        torch.nn.BatchNorm1d,
        torch.nn.BatchNorm2d,
        torch.nn.BatchNorm3d,
        torch.nn.LayerNorm,
        torch.nn.Dropout,
        torch.nn.Softmax,
        torch.nn.ReLU,
        torch.nn.GELU,
        torch.nn.Identity,
        torch.nn.MaxPool2d,
        torch.nn.Embedding,
        torch.nn.Tanh,
        torch.nn.ConvTranspose1d,
        torch.nn.GLU,
        torch.nn.LSTM,
        torch.nn.Flatten,
        torch.nn.AdaptiveAvgPool2d,
    ]

    @staticmethod
    def _is_module_container(module: torch.nn.Module) -> bool:
        return type(module) is torch.nn.Module and bool(
            module._modules or module._buffers or module._parameters
        )

    @staticmethod
    def _sanitize_class_name(name_hint: str, idx: int) -> str:
        sanitized = re.sub(r"[^0-9a-zA-Z_]", "_", name_hint)
        if not sanitized or sanitized[0].isdigit():
            sanitized = f"submod_{sanitized}"
        return f"{sanitized}_{idx}"

    @staticmethod
    def _format_attr_assign(attr_name: str, rhs: str) -> str:
        if attr_name.isidentifier() and not keyword.iskeyword(attr_name):
            return f"self.{attr_name} = {rhs}"
        return f"setattr(self, {attr_name!r}, {rhs})"

    @staticmethod
    def can_convert_to_string(gm: torch.fx.GraphModule) -> bool:
        cant_convert: set[torch.nn.Module] = set()
        seen: set[int] = set()

        def visit(parent: torch.nn.Module) -> None:
            if id(parent) in seen:
                return
            seen.add(id(parent))
            for _, module in parent.named_children():
                # Nested GraphModules (e.g. torch.cond / torch.while_loop subgraphs)
                # and plain nn.Module containers are serialized recursively by convert().
                if isinstance(
                    module, torch.fx.GraphModule
                ) or NNModuleToString._is_module_container(module):
                    visit(module)
                    continue
                if NNModuleToString._module_constructor_string(module) is None:
                    cant_convert.add(module)

        visit(gm)
        if len(cant_convert) > 0:
            log.warning(
                "Cannot safely convert some modules to strings - %s", cant_convert
            )
            return False
        return True

    @staticmethod
    def _module_type_name(module: torch.nn.Module) -> str:
        return f"{type(module).__module__}.{type(module).__name__}"

    @staticmethod
    def _type_name(type_: type[object]) -> str:
        return f"{type_.__module__}.{type_.__name__}"

    @staticmethod
    def _fake_quant_constructor(module: torch.nn.Module) -> str | None:
        module_type = NNModuleToString._module_type_name(module)
        if module_type not in NNModuleToString.fake_quant_modules:
            return None

        observer = module.activation_post_process  # type: ignore[attr-defined]
        quant_min = cast(int, module.quant_min)  # type: ignore[attr-defined]
        quant_max = cast(int, module.quant_max)  # type: ignore[attr-defined]
        if getattr(observer, "reduce_range", False):
            quant_min *= 2
            quant_max = quant_max * 2 + 1
        args = [
            f"observer={NNModuleToString._type_name(type(observer))}",
            f"quant_min={quant_min!r}",
            f"quant_max={quant_max!r}",
            f"dtype={module.dtype!r}",  # type: ignore[attr-defined]
            f"qscheme={module.qscheme!r}",  # type: ignore[attr-defined]
            f"is_dynamic={module.is_dynamic!r}",  # type: ignore[attr-defined]
        ]
        if hasattr(observer, "reduce_range"):
            args.append(f"reduce_range={observer.reduce_range!r}")
        if hasattr(observer, "ch_axis"):
            args.append(f"ch_axis={observer.ch_axis!r}")
        return f"{module_type}({', '.join(args)})"

    @staticmethod
    def _qat_qconfig_constructor(module: torch.nn.Module) -> str | None:
        qconfig = getattr(module, "qconfig", None)
        for backend in NNModuleToString.default_qat_qconfig_backends:
            try:
                default_qconfig = torch.ao.quantization.get_default_qat_qconfig(backend)
            except AssertionError:
                continue
            if repr(qconfig) == repr(default_qconfig):
                return (
                    "qconfig=torch.ao.quantization.get_default_qat_qconfig"
                    f"({backend!r})"
                )
        return None

    @staticmethod
    def _qat_conv_constructor(module: torch.nn.Module) -> str | None:
        module_type = NNModuleToString._module_type_name(module)
        if module_type not in NNModuleToString.qat_conv_modules:
            return None
        qconfig = NNModuleToString._qat_qconfig_constructor(module)
        if qconfig is None:
            return None

        args = [
            repr(module.in_channels),  # type: ignore[attr-defined]
            repr(module.out_channels),  # type: ignore[attr-defined]
            f"kernel_size={module.kernel_size!r}",  # type: ignore[attr-defined]
            f"stride={module.stride!r}",  # type: ignore[attr-defined]
            f"padding={module.padding!r}",  # type: ignore[attr-defined]
            f"dilation={module.dilation!r}",  # type: ignore[attr-defined]
            f"groups={module.groups!r}",  # type: ignore[attr-defined]
            f"bias={module.bias is not None}",  # type: ignore[attr-defined]
            f"padding_mode={module.padding_mode!r}",  # type: ignore[attr-defined]
        ]
        bn = getattr(module, "bn", None)
        if bn is not None:
            args.extend(
                [
                    f"eps={bn.eps!r}",
                    f"momentum={bn.momentum!r}",
                    f"freeze_bn={module.freeze_bn!r}",  # type: ignore[attr-defined]
                ]
            )
        args.append(qconfig)
        return f"{module_type}({', '.join(args)})"

    @staticmethod
    def _qat_linear_constructor(module: torch.nn.Module) -> str | None:
        module_type = NNModuleToString._module_type_name(module)
        if module_type not in NNModuleToString.qat_linear_modules:
            return None
        qconfig = NNModuleToString._qat_qconfig_constructor(module)
        if qconfig is None:
            return None

        args = [
            repr(module.in_features),  # type: ignore[attr-defined]
            repr(module.out_features),  # type: ignore[attr-defined]
            f"bias={module.bias is not None}",  # type: ignore[attr-defined]
            qconfig,
        ]
        return f"{module_type}({', '.join(args)})"

    @staticmethod
    def _can_emit_module_constructor(module: torch.nn.Module, module_str: str) -> bool:
        if type(module) not in NNModuleToString.safe_reprs:
            return False

        try:
            compile(f"mod = {module_str}", "<module repr>", "exec")
        except SyntaxError:
            return False
        return True

    @staticmethod
    def _module_constructor_string(
        module: torch.nn.Module, *, allow_unsafe_repr: bool = False
    ) -> str | None:
        module_str = repr(module)
        if NNModuleToString._can_emit_module_constructor(module, module_str):
            return module_str
        constructor_str = (
            NNModuleToString._fake_quant_constructor(module)
            or NNModuleToString._qat_conv_constructor(module)
            or NNModuleToString._qat_linear_constructor(module)
        )
        if constructor_str is not None:
            return constructor_str
        if allow_unsafe_repr:
            return module_str
        return None

    @staticmethod
    def convert(gm: torch.fx.GraphModule, *, allow_unsafe_repr: bool = False) -> str:
        from torch._subclasses.fake_tensor import is_fake_tensor
        from torch.nn.modules.module import _addindent

        tab = " " * 4

        # Higher-order ops (torch.cond, torch.while_loop, ...) attach their
        # subgraphs as nested GraphModule children, and dotted submodule paths
        # can create plain nn.Module containers holding them. Neither has a
        # constructor-style repr, so serialize each as its own top-level class
        # (defined before Repro so it is in scope) and instantiate it in
        # __init__. Leaf nn.Modules use the constructor-string path below.
        subgraph_classes: dict[int, str] = {}
        subgraph_defs: list[str] = []

        def register_subgraph(name_hint: str, sub: torch.nn.Module) -> str:
            # Reserve the name before recursing so nested/shared subgraphs are
            # deduplicated by identity and cannot recurse infinitely.
            if id(sub) in subgraph_classes:
                return subgraph_classes[id(sub)]
            class_name = NNModuleToString._sanitize_class_name(
                name_hint, len(subgraph_classes)
            )
            subgraph_classes[id(sub)] = class_name
            body = emit_module_body(sub)
            subgraph_defs.append(f"class {class_name}(torch.nn.Module):\n{body}")
            return class_name

        def emit_module_body(module: torch.nn.Module) -> str:
            model_str = (
                f"{tab}def __init__(self) -> None:\n{tab * 2}super().__init__()\n"
            )

            for module_name, child in module.named_children():
                if isinstance(
                    child, torch.fx.GraphModule
                ) or NNModuleToString._is_module_container(child):
                    class_name = register_subgraph(module_name, child)
                    assign = NNModuleToString._format_attr_assign(
                        module_name, f"{class_name}()"
                    )
                    model_str += f"{tab * 2}{assign}\n"
                    continue
                module_str = NNModuleToString._module_constructor_string(
                    child, allow_unsafe_repr=allow_unsafe_repr
                )
                if module_str is None:
                    raise UnsupportedNNModuleError(
                        f"Cannot convert module to string: {child!r}"
                    )
                # module should be a core torch.nn.Module, so all parameters
                # and buffers should be on the same device.
                example_param = next(child.parameters(), None)
                example_tensor = (
                    example_param
                    if example_param is not None
                    else next(child.buffers(), None)
                )
                if example_tensor is not None and example_tensor.device.type != "cpu":
                    module_str = f'{module_str}.to("{example_tensor.device}")'
                assign = NNModuleToString._format_attr_assign(module_name, module_str)
                model_str += f"{tab * 2}{assign}\n"

            for buffer_name, buffer in module._buffers.items():
                if buffer is None:
                    continue
                # Serialize full data for small materialized buffers
                if (
                    buffer.numel() <= MAX_CONSTANT_NUMEL_INLINE
                    and not is_fake_tensor(buffer)
                    and buffer.device.type != "meta"
                ):
                    from torch._tensor_str import PRINT_OPTS

                    if PRINT_OPTS.threshold < MAX_CONSTANT_NUMEL_INLINE:
                        raise AssertionError(
                            f"PRINT_OPTS.threshold ({PRINT_OPTS.threshold}) must be >= "
                            f"MAX_CONSTANT_NUMEL_INLINE ({MAX_CONSTANT_NUMEL_INLINE})"
                        )
                    tensor_str = repr(buffer)
                elif torch.is_floating_point(buffer):
                    tensor_str = (
                        f"torch.randn({list(buffer.shape)}, dtype={buffer.dtype})"
                    )
                else:
                    tensor_str = f"torch.randint(1, size={list(buffer.shape)}, dtype={buffer.dtype})"
                if buffer.device.type != "cpu":
                    tensor_str = f'{tensor_str}.to("{buffer.device}")'
                model_str += (
                    f"{tab * 2}self.register_buffer({buffer_name!r}, {tensor_str})\n"
                )

            for param_name, param in module._parameters.items():
                if param is None:
                    continue
                maybe_device = ""
                if param.device.type != "cpu":
                    maybe_device = f', device="{param.device}"'
                tensor_str = f"torch.nn.Parameter(torch.randn({list(param.shape)}, dtype={param.dtype}{maybe_device}))"
                assign = NNModuleToString._format_attr_assign(param_name, tensor_str)
                model_str += f"{tab * 2}{assign}\n"

            if isinstance(module, torch.fx.GraphModule):
                model_str += f"{_addindent(module.code, len(tab))}\n"
            return model_str

        repro_class = f"class Repro(torch.nn.Module):\n{emit_module_body(gm)}"
        # Subgraph classes must be defined before Repro instantiates them.
        return "\nfrom torch.nn import *\n" + "\n".join(subgraph_defs + [repro_class])


@functools.cache  # subprocess is expensive
def _cuda_system_info_comment() -> str:
    if not torch.cuda.is_available():
        return "# torch.cuda.is_available()==False, no GPU info collected\n"

    model_str = "# CUDA Info: \n"
    try:
        if torch.version.hip is None:
            cuda_version_out = subprocess.check_output(["nvcc", "--version"])
            cuda_version_lines = cuda_version_out.decode().split("\n")
            comment = "".join([f"# {s} \n" for s in cuda_version_lines if s != ""])
            model_str += f"{comment}\n"
        else:
            model_str += "# Not searching for nvcc on ROCM setup\n"
    except (OSError, subprocess.CalledProcessError):
        model_str += "# nvcc not found\n"

    gpu_names = Counter(
        torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())
    )

    model_str += "# GPU Hardware Info: \n"
    for name, count in gpu_names.items():
        model_str += f"# {name} : {count} \n"
    model_str += "\n"
    return model_str


def _probe_default_device() -> str:
    """Default ``device`` for repros: the current accelerator.

    The backend is whichever one ``torch.accelerator.current_accelerator()``
    resolves (see that API for the resolution rules); it is called without
    ``check_available``, so there is no runtime availability check: an
    unavailable accelerator is still the one chosen. A CUDA build with no
    visible GPU therefore resolves to ``cuda`` and fails loudly at input
    creation rather than silently building CPU tensors. A build with no
    accelerator at all resolves to ``cpu``.
    """
    acc = torch.accelerator.current_accelerator()
    return acc.type if acc is not None else "cpu"


@functools.cache  # display path runs per compiled graph; see _cuda_system_info_comment
def _device_system_info_comment(device_type: str) -> str:
    """Best-effort ``# <DEVICE> Info`` block for one device type.

    Relies only on the de-facto backend-module API
    (``is_available``/``device_count``/``get_device_name``/``torch.version.<dt>``)
    so built-in and out-of-tree modules alike work. Every query failure
    degrades to a comment line instead of raising: repro generation must not
    break on a debug-info path.
    """
    if device_type == "cuda":
        return _cuda_system_info_comment()

    module = getattr(torch, device_type, None)
    if module is None:
        return f"# torch.{device_type} module not found, no device info collected\n"

    is_available = getattr(module, "is_available", None)
    try:
        available = is_available is not None and bool(is_available())
    except Exception:
        # An availability check that raises is treated as unavailable.
        available = False
    if not available:
        return (
            f"# torch.{device_type}.is_available()==False, no device info collected\n"
        )

    model_str = f"# {device_type.upper()} Info: \n"
    version = getattr(torch.version, device_type, None)
    if version is not None:
        model_str += f"# {device_type} version: {version} \n"
    model_str += "\n"

    if hasattr(module, "get_device_name"):
        try:
            device_names = Counter(
                module.get_device_name(i) for i in range(module.device_count())
            )
        except Exception:
            return model_str + f"# Failed to collect {device_type} hardware info\n"
        model_str += f"# {device_type.upper()} Hardware Info: \n"
        for name, count in device_names.items():
            model_str += f"# {name} : {count} \n"
        model_str += "\n"
    return model_str


def device_system_info_comment(args: Sequence[Any] = ()) -> str:
    """Device-agnostic counterpart of _cuda_system_info_comment().

    Target device: the most common tensor device among ``args`` after
    filtering out ``cpu`` and ``meta`` (real tensors only, matching the repro
    call sites), else the accelerator resolved by
    ``torch.accelerator.current_accelerator()`` without ``check_available``
    (so an unavailable accelerator is still the one chosen). ``cuda`` keeps
    delegating to the cached legacy collector (byte-identical CUDA repros).
    Probe failures degrade to a comment line.
    """
    device_types: Counter[str] = Counter(
        arg.device.type
        for arg in args
        if isinstance(arg, Tensor) and arg.device.type not in ("cpu", "meta")
    )
    if device_types:
        return _device_system_info_comment(device_types.most_common(1)[0][0])

    try:
        accelerator = torch.accelerator.current_accelerator()
    except Exception:
        warning_once(log, "failed to detect the default accelerator", exc_info=True)
        return "# Accelerator probe failed, no device info collected\n"
    if accelerator is None:
        return "# No accelerator device detected, no device info collected\n"
    return _device_system_info_comment(accelerator.type)


def generate_env_vars_string(*, stable_output: bool = False) -> str:
    """
    Generate a string configuration for environment variables related to Dynamo, Inductor, and Triton.
    """
    if stable_output:
        return "# env var omitted due to stable_output=True"

    allow_list = ["TORCH", "DYNAMO", "INDUCTOR", "TRITON"]
    skip_list = [
        "TRITON_LIBDEVICE_PATH",
        "TRITON_PTXAS_PATH",
        "TRITON_LIBCUDA_PATH",
        # Secret.
        "TORCH_NCCL_ENCRYPTION_PSK",
    ]
    repro_env_vars = ["TORCHDYNAMO_REPRO_AFTER", "TORCHDYNAMO_REPRO_LEVEL"]

    def filter(key: str) -> bool:
        return (
            any(string in key for string in allow_list)
            and key not in skip_list
            and key not in repro_env_vars
        )

    config_lines = [
        f"""os.environ['{key}'] = '{value.replace("'", '"')}'"""
        for key, value in os.environ.items()
        if filter(key)
    ]
    # Repro scripts should not recursively generate more repro scripts when run.
    config_lines.extend(f"os.environ.pop('{key}', None)" for key in repro_env_vars)
    config_string = "\n".join(config_lines)
    return normalize_path_separator(f"""\
import os
{config_string}
    """)


def generate_config_string(*, stable_output: bool = False) -> str:
    import torch._functorch.config
    import torch._inductor.config
    from torch._inductor.codegen import common

    if stable_output:
        return "# config omitted due to stable_output=True"

    # Third-party Inductor backends can register their own ConfigModule.
    # Repros need to replay non-default values from those modules, and
    # ConfigModule.codegen_config() emits assignments but not the module import.
    extra_codegen_configs = []
    for c in common.custom_backend_codegen_configs.values():
        if isinstance(c, ConfigModule):
            codegen_config = c.codegen_config()
            if codegen_config:
                extra_codegen_configs.append(f"import {c.__name__}\n{codegen_config}")
    extra_codegen_configs_str = "\n".join(extra_codegen_configs)

    experimental_config = torch.fx.experimental._config.codegen_config()  # type: ignore[attr-defined]

    return f"""\
import torch._dynamo.config
import torch._inductor.config
import torch._functorch.config
import torch.fx.experimental._config
{torch._dynamo.config.codegen_config()}
{torch._inductor.config.codegen_config()}
{torch._functorch.config.codegen_config()}
{experimental_config}
{extra_codegen_configs_str}
"""


def get_minifier_repro_path() -> str:
    return os.path.join(minifier_dir(), "minifier_launcher.py")


def helper_for_dump_minify(contents: str) -> None:
    minified_repro_path = get_minifier_repro_path()
    log.warning("Writing minified repro to:\n%s", minified_repro_path)

    if use_buck:
        BuckTargetWriter(minified_repro_path).write()
    try:
        with open(minified_repro_path, "w") as fd:
            fd.write(contents)

    except OSError as e:
        log.exception("")
        raise NotImplementedError(f"Could not write to {minified_repro_path}") from e


class AccuracyError(Exception):
    pass


def clone_inputs_retaining_gradness(example_inputs: Sequence[Any]) -> list[Any]:
    """
    This clone inputs is different from utils clone_input. In case of minifier,
    all the tensors are leaf tensors while creating a new graph. So, we set the
    requires_grad field w/o checking the leafness of the tensor.
    """
    cloned_inputs = clone_inputs(example_inputs)
    for idx in range(len(example_inputs)):
        if isinstance(cloned_inputs[idx], torch.Tensor):
            cloned_inputs[idx].requires_grad_(example_inputs[idx].requires_grad)
    return cloned_inputs  # type: ignore[return-value]


def run_fwd_maybe_bwd(
    gm: torch.fx.GraphModule,
    args: Sequence[Any],
    only_fwd: bool = False,
    disable_clone: bool = False,
) -> Any:
    """
    Runs a forward and possibly backward iteration for a given mod and args.

    When disable_clone is True, we will use args as-is without cloning.
    This is higher fidelity but we may destroy the args in the process.
    """
    from .testing import collect_results, reduce_to_scalar_loss, requires_bwd_pass

    gm = copy.deepcopy(gm)
    if not disable_clone:
        args = clone_inputs_retaining_gradness(args)

    if hasattr(gm, "zero_grad"):
        gm.zero_grad(True)

    # TorchInductor returned callable expects lists. So, may need a boxed calling convention.
    out = gm(args) if getattr(gm, "_boxed_call", False) else gm(*args)

    if only_fwd:
        return out
    if requires_bwd_pass(out):
        loss = reduce_to_scalar_loss(out)
        loss.backward()
    return collect_results(gm, out, None, args)


def same_two_models(
    gm: torch.fx.GraphModule,
    opt_gm: torch.fx.GraphModule,
    example_inputs: Sequence[Any],
    only_fwd: bool = False,
    *,
    require_fp64: bool = False,
    ignore_non_fp: bool = False,
) -> bool:
    """
    Check two models have same accuracy.

    require_fp64: if True, raise an error if we unable to calculate the fp64 reference
    ignore_non_fp: if True, do not compare outputs which are not floating point.  This
        is mostly useful for the minifier (which wants to avoid quantizing floating point
        error into integer/boolean error)
    """
    from .utils import same

    ref = run_fwd_maybe_bwd(gm, example_inputs, only_fwd)

    fp64_ref = None
    if config.same_two_models_use_fp64:
        try:
            fp64_model, fp64_examples = cast_to_fp64(
                copy.deepcopy(gm), clone_inputs_retaining_gradness(example_inputs)
            )
            fp64_ref = run_fwd_maybe_bwd(fp64_model, fp64_examples, only_fwd)
        except Exception:
            if require_fp64:
                raise RuntimeError(  # noqa: B904
                    "Could not generate fp64 outputs, workaround with torch._dynamo.config.same_two_models_use_fp64 = False"
                )
            log.warning("Could not generate fp64 outputs")

    try:
        res = run_fwd_maybe_bwd(opt_gm, example_inputs, only_fwd)
    except Exception:
        # This means that the minified graph is bad/exposes a different problem.
        # As we are checking accuracy here, lets log the exception and return True.
        log.exception(
            "While minifying the program in accuracy minification mode, "
            "ran into a runtime exception which is likely an unrelated issue."
            " Skipping this graph."
        )
        return True

    passing = same(
        ref,
        res,
        fp64_ref,
        tol=config.repro_tolerance,
        equal_nan=True,
        ignore_non_fp=ignore_non_fp,
    )
    return passing


def cast_dtype_args_to_fp64(model: torch.fx.GraphModule) -> torch.fx.GraphModule:
    half_to_float_ops = (
        torch.ops.aten._softmax.default,
        torch.ops.aten._softmax.out,
        torch.ops.aten._log_softmax.default,
        torch.ops.aten._log_softmax.out,
    )
    for submod in model.modules():
        if not isinstance(submod, torch.fx.GraphModule):
            continue
        for node in submod.graph.nodes:
            if (
                node.op == "call_function"
                and node.target is torch.ops.prims.convert_element_type.default
            ):
                if len(node.args) != 2:
                    raise AssertionError(
                        f"Expected node to have 2 args, got {len(node.args)}"
                    )
                if is_float_dtype(node.args[1]) and node.args[1] != torch.float64:
                    node.args = (node.args[0], torch.float64)
            if node.op == "call_function":
                dtype = node.kwargs.get("dtype")
                if dtype is not None and is_float_dtype(dtype):
                    new_kwargs = dict(node.kwargs)
                    new_kwargs["dtype"] = torch.float64
                    node.kwargs = new_kwargs
            if node.op == "call_function" and node.target in half_to_float_ops:
                # FP64 inputs are incompatible with half_to_float=True.
                if bool(node.kwargs.get("half_to_float", False)):
                    new_kwargs = dict(node.kwargs)
                    new_kwargs["half_to_float"] = False
                    node.kwargs = new_kwargs
                elif len(node.args) >= 3 and bool(node.args[2]):
                    node.args = (*node.args[:2], False, *node.args[3:])

        submod.graph.lint()
        submod.recompile()
    return model


def cast_to(
    dtype: torch.dtype, model: torch.fx.GraphModule, inputs: list[Any]
) -> tuple[torch.fx.GraphModule, list[Any]]:
    from torch.utils._pytree import tree_map

    model = model.to(dtype)
    if dtype == torch.float64:
        # If casting to fp64 for accuracy comparison, we need to
        # replace dtype arguments embedded in the graph with fp64
        model = cast_dtype_args_to_fp64(model)

    inputs = tree_map(
        lambda x: x.to(dtype)
        if isinstance(x, torch.Tensor) and x.is_floating_point()
        else x,
        inputs,
    )
    return model, inputs


def cast_to_fp64(
    model: torch.fx.GraphModule, inputs: list[Any]
) -> tuple[torch.fx.GraphModule, list[Any]]:
    return cast_to(torch.float64, model, inputs)


def backend_accuracy_fails(
    gm: torch.fx.GraphModule,
    example_inputs: Sequence[Any],
    compiler_fn: Callable[[torch.fx.GraphModule, list[Any]], torch.fx.GraphModule],
    only_fwd: bool = False,
    *,
    require_fp64: bool = False,
    ignore_non_fp: bool = False,
) -> bool:
    try:
        compiled_gm = compiler_fn(
            copy.deepcopy(gm), clone_inputs_retaining_gradness(example_inputs)
        )
        return not same_two_models(
            gm,
            compiled_gm,
            example_inputs,
            only_fwd,
            require_fp64=require_fp64,
            ignore_non_fp=ignore_non_fp,
        )
    except Exception:
        # This means that the minified graph is bad/exposes a different problem.
        # As we are checking accuracy here, lets log the exception and return False.
        log.exception(
            "While minifying the program in accuracy minification mode, "
            "ran into a runtime exception which is likely an unrelated issue."
            " Skipping this graph"
        )
        return False


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #
#                       REPRO SUPPORT CODE
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #


# Helper functions for computing what the default values of tensor
# values should be.  These all coincide with factory functions, e.g., torch.empty


def _stride_or_default(
    stride: torch._prims_common.StrideType | None,
    *,
    shape: torch._prims_common.ShapeType,
) -> torch._prims_common.StrideType:
    return stride if stride is not None else utils.make_contiguous_strides_for(shape)


def _mk_defaulter(d: T) -> Callable[[T | None], T]:
    return lambda x: x if x is not None else d


_dtype_or_default = _mk_defaulter(torch.float32)
_device_or_default = _mk_defaulter(torch.device("cpu"))
_storage_offset_or_default = _mk_defaulter(0)
_requires_grad_or_default = _mk_defaulter(False)
_is_leaf_or_default = _mk_defaulter(False)


class NopInputReader:
    def __init__(self) -> None:
        self.total = 0

    def storage(
        self,
        storage_hash: str | None,
        nbytes: int,
        *,
        device: torch._prims_common.DeviceLikeType | None = None,
        dtype_hint: torch.dtype | None = None,
    ) -> None:
        self.total += 1

    def tensor(self, *args: Any, **kwargs: Any) -> torch.Tensor | None:
        pass

    def symint(self, *args: Any, **kwargs: Any) -> int | None:
        pass

    def const(self, name: str) -> None:
        pass

    def unsupported(self, name: str) -> None:
        pass

    def generator(self, device_type: str, device_index: int) -> None:
        pass

    def opaque(self, script_class_name: str) -> None:
        self.total += 1


_STORAGE_MANIFEST_SCHEMA_VERSION = 1


def _validate_capture_store_path(save_dir: str, store_root: str) -> None:
    capture_root = os.path.dirname(os.path.abspath(save_dir))
    store_root = os.path.abspath(store_root)
    try:
        inside_capture = os.path.commonpath((capture_root, store_root)) == capture_root
    except ValueError:
        inside_capture = False
    if not inside_capture:
        raise ValueError(f"content store path escapes the capture root: {store_root}")


# TODO: Support bundling the entire repro into a zip file for ease of
# transferring around
class InputReader:
    def __init__(
        self, save_dir: str | None = None, *, pbar: tqdm | None = None
    ) -> None:
        # If None, we will generate random data instead.  It's important
        # to natively support this use case as it will allow people to
        # share repros without including the real data, if the problem
        # reproduces even on random data.
        if save_dir is None:
            log.warning("no save_dir specified, will generate random data")
        self.store = None
        self.strict_storage = False
        if save_dir is not None:
            storage_manifest_path = os.path.join(save_dir, "storage_manifest.json")
            capture_metadata_path = os.path.join(save_dir, "capture_metadata.json")
            storage_manifest_required = False
            if os.path.exists(capture_metadata_path):
                with open(capture_metadata_path) as f:
                    capture_metadata = json.load(f)
                if not isinstance(capture_metadata, dict):
                    raise ValueError("capture metadata must be a JSON object")
                storage_manifest_required = (
                    capture_metadata.get("storage_manifest_required") is True
                )
            if os.path.exists(storage_manifest_path):
                with open(storage_manifest_path) as f:
                    storage_manifest = json.load(f)
                if not isinstance(storage_manifest, dict):
                    raise ValueError("storage manifest must be a JSON object")
                if (
                    storage_manifest.get("schema_version")
                    != _STORAGE_MANIFEST_SCHEMA_VERSION
                ):
                    raise ValueError(
                        "unsupported storage manifest schema: "
                        f"{storage_manifest.get('schema_version')}"
                    )
                store = storage_manifest.get("store")
                if not isinstance(store, str) or not store:
                    raise ValueError(
                        "storage manifest 'store' must be a non-empty string"
                    )
                storages = storage_manifest.get("storages")
                if not isinstance(storages, dict):
                    raise ValueError("storage manifest 'storages' must be an object")
                for metadata in storages.values():
                    if not isinstance(metadata, dict):
                        raise ValueError("storage manifest entries must be objects")
                    path = metadata.get("path")
                    if not isinstance(path, str) or not path:
                        raise ValueError(
                            "storage manifest entry 'path' must be a non-empty string"
                        )
                    codec = metadata.get("codec")
                    if codec not in ("none", "zstd"):
                        raise ValueError(f"unknown content-store codec: {codec}")
                    for field in ("logical_nbytes", "stored_nbytes"):
                        value = metadata.get(field)
                        if type(value) is not int or value < 0:
                            raise ValueError(
                                f"storage manifest entry '{field}' must be "
                                "a non-negative integer"
                            )
                store_root = os.path.abspath(os.path.join(save_dir, store))
                _validate_capture_store_path(save_dir, store_root)
                self.store = ContentStoreReader(
                    store_root,
                    cache=False,
                    storage_metadata=storages,
                )
                self.strict_storage = True
            elif storage_manifest_required:
                raise FileNotFoundError(
                    f"required storage manifest is missing: {storage_manifest_path}"
                )
            else:
                self.store = ContentStoreReader(save_dir, cache=False)
        self.args: list[Any] = []
        self.pbar = pbar

    def storage(
        self,
        storage_hash: str | None,
        nbytes: int,
        *,
        device: torch._prims_common.DeviceLikeType | None = None,
        dtype_hint: torch.dtype | None = None,
    ) -> UntypedStorage:
        if self.pbar is not None:
            self.pbar.update(1)
        device = _device_or_default(device)  # type: ignore[arg-type]
        dtype_hint = _dtype_or_default(dtype_hint)
        if self.store is not None and storage_hash is not None:
            try:
                storage = self.store.read_storage(storage_hash, device=device)
            except FileNotFoundError:
                if self.strict_storage:
                    raise
            else:
                # The pre-manifest fast hash zero-padded storages to 4 bytes and
                # omitted the length, so a legacy blob can differ from the request
                # within that padding, and a collision's missing tail is zero.
                actual = storage.nbytes()
                if self.strict_storage or (actual + 3) // 4 != (nbytes + 3) // 4:
                    _check_storage_nbytes(storage_hash, nbytes, actual)
                elif actual < nbytes:
                    blob = torch.empty(0, dtype=torch.uint8, device=storage.device)
                    blob.set_(storage)
                    tail = blob.new_zeros(nbytes - actual)
                    storage = torch.cat([blob, tail]).untyped_storage()
                if device != storage.device:
                    log.warning("device mismatch: %s != %s", device, storage.device)
                    # TODO: transfer it to the right device?  But failing this
                    # way would be very mysterious!  Would have been better
                    # not to store device in the serialized format...
                return storage
        warn_once(f"could not load {storage_hash}, generating random data instead")
        shape = (nbytes // dtype_hint.itemsize,)
        stride = _stride_or_default(None, shape=shape)
        return rand_strided(shape, stride, dtype_hint, device).untyped_storage()

    def tensor(
        self,
        storage: UntypedStorage,
        shape: torch._prims_common.ShapeType,
        stride: torch._prims_common.StrideType | None = None,
        *,
        storage_offset: int | None = None,
        dtype: torch.dtype | None = None,
        requires_grad: bool | None = None,
        is_leaf: bool | None = None,
        **metadata: Any,
    ) -> torch.Tensor:
        stride = _stride_or_default(stride, shape=shape)
        storage_offset = _storage_offset_or_default(storage_offset)
        dtype = _dtype_or_default(dtype)
        is_leaf = _is_leaf_or_default(is_leaf)
        requires_grad = _requires_grad_or_default(requires_grad)
        t = torch.tensor(
            [], dtype=dtype, device=storage.device, requires_grad=requires_grad
        )
        with torch.no_grad():
            t.set_(storage, storage_offset, shape, stride)
        if not is_leaf:
            # Fake up some autograd history in a very naughty way
            with torch.enable_grad():
                t = t.clone(memory_format=torch.preserve_format)
            with torch.no_grad():
                t.set_(storage, storage_offset, shape, stride)
        if torch._subclasses.meta_utils.safe_is_leaf(t) != is_leaf:
            raise AssertionError(
                f"Tensor leaf status mismatch: safe_is_leaf(t) = "
                f"{torch._subclasses.meta_utils.safe_is_leaf(t)}, expected {is_leaf}"
            )
        torch._utils.set_tensor_metadata(t, metadata)
        self.args.append(t)
        return t  # for BC

    def symint(self, val: Any, *, expr: str | None = None) -> Any:
        self.args.append(val)
        if expr is not None:
            if not hasattr(self, "symint_exprs"):
                self.symint_exprs: dict[int, str] = {}
            self.symint_exprs[len(self.args) - 1] = expr
        return val  # for BC

    def const(self, name: str) -> None:
        self.args.append(None)

    def unsupported(self, name: str) -> None:
        self.args.append(None)

    def generator(self, device_type: str, device_index: int) -> Any:
        device = torch.device(device_type, device_index)
        gen = torch.Generator(device=device)
        self.args.append(gen)
        return gen

    def opaque(self, script_class_name: str) -> None:
        self.args.append(None)


# Here is our writer strategy:
#  1. We will stream all of the inputs to disk
#  2. You can now deterministically randomize the inputs, or reload
#     the inputs from disk
#  3. You can YOLO run the script without the inputs, in which case
#     we'll fill the inputs with random data and pray.  This is the
#     legacy behavior, but it's also useful if you want to find out
#     if we're so broken even random inputs trigger it
#  4. We could offer an in process "check if the randomized thing
#     works too" but this is delicate so we don't do it


def _serialize_sym_expr(val: int | torch.SymInt) -> str:
    # str()/repr() of a SymInt gives the sympy repr (e.g. CeilToInt(IntTrueDiv(s0, 32))),
    # which is not valid Python.  SymExprPrinter emits evaluable Python instead; the
    # repro preamble imports math so math.ceil/math.floor etc. are in scope.
    if isinstance(val, torch.SymInt):
        from torch.fx.experimental.symbolic_shapes import SymExprPrinter

        return SymExprPrinter().doprint(val.node.expr)
    return repr(val)


def _serialize_sym_tuple(vals: Sequence[int | torch.SymInt]) -> str:
    inner = ", ".join(_serialize_sym_expr(v) for v in vals)
    if len(vals) == 1:
        inner += ","
    return f"({inner})"


class InputWriter:
    """Serialize inputs, optionally using a store shared by sibling bundles.

    For a concrete save_dir, a shared store must stay within its parent capture
    directory. Call write_storage_manifest after writing the bundle's inputs.
    With save_dir=None, the caller owns storage lookup and bundle metadata.
    """

    def __init__(
        self,
        save_dir: str | None,
        *,
        stable_hash: bool | None = None,
        content_store: ContentStoreWriter | None = None,
    ) -> None:
        self._lines: list[str] = []
        # TODO: consider ensuring tensor and storage counters line up?
        self.storage_counter = itertools.count()
        self.save_dir = save_dir
        self.store = content_store
        if content_store is not None:
            if stable_hash is not None and stable_hash != content_store.stable_hash:
                raise ValueError("stable_hash must match the supplied content store")
            if not content_store.stable_hash:
                raise ValueError("a shared content store requires stable_hash=True")
        if self.store is None and save_dir is not None:
            self.store = ContentStoreWriter(save_dir, stable_hash=bool(stable_hash))
        self.seen_storages: dict[StorageWeakRef, str] = {}
        self.storage_hashes: set[str] = set()

    def lines(self) -> list[str]:
        r = [
            "def load_args(reader):",
        ]
        r.extend(f"    {l}" for l in self._lines or ["pass"])
        # In case we need to change the internal format of load_args
        # in an FC-breaking way
        r.append("load_args._version = 0")
        return r

    def write_storage_manifest(self) -> None:
        """Record which content-store storages this bundle's load_args reads.

        InputReader uses the manifest to locate and decode those storages,
        including from a store shared with sibling bundles. Schema 1 records the
        relative store path and each storage's path, codec, and byte sizes in
        storage_manifest.json. capture_metadata.json marks shared-store bundles
        with storage_manifest_required=True so a missing manifest is an error.
        """
        if self.save_dir is None or self.store is None:
            raise RuntimeError("a storage manifest needs a save_dir and a store")
        _validate_capture_store_path(self.save_dir, self.store.loc)
        manifest = {
            "schema_version": _STORAGE_MANIFEST_SCHEMA_VERSION,
            "store": os.path.relpath(self.store.loc, self.save_dir),
            "storages": {
                h: self.store.storage_metadata[h] for h in sorted(self.storage_hashes)
            },
        }
        os.makedirs(self.save_dir, exist_ok=True)
        with open(os.path.join(self.save_dir, "storage_manifest.json"), "w") as f:
            json.dump(manifest, f, indent=2)

    # Storages are untyped, but we need to initialize them with data if
    # we don't have the real data, so we give a hint saying what kind
    # of initialization may be appropriate
    #
    # If we had a FakeTensor, device_hint tells us what device should be
    def storage(
        self,
        untyped_storage: UntypedStorage,
        *,
        device_hint: torch._prims_common.DeviceLikeType | None = None,
        dtype_hint: torch.dtype | None = None,
    ) -> str:
        ws = StorageWeakRef(untyped_storage)
        v = self.seen_storages.get(ws)
        if v is not None:
            return v
        v = f"buf{next(self.storage_counter)}"
        maybe_dtype_hint = ""
        if _dtype_or_default(None) != _dtype_or_default(dtype_hint):
            maybe_dtype_hint = f", dtype_hint={dtype_hint!r}"
        # TODO: being optional on device is kind of pointless as the default
        # is CPU but most repros we care about run on an accelerator
        maybe_device = ""
        device = untyped_storage.device
        if device.type == "meta":
            if device_hint is None:
                raise AssertionError(
                    "device_hint must be provided when storage device is 'meta'"
                )
            device = torch.device(device_hint)
        # compile-on-one-rank: drop the index when it is the current accelerator's.
        # Every rank's inputs sit there by invariant, so an index-less device replays
        # the same compile while making the repro identical across ranks -- and
        # runnable on a box with fewer GPUs than the rank that produced it.
        from torch.fx.experimental.proxy_tensor import _coor_device_index_is_current

        if _coor_device_index_is_current(device):
            device = torch.device(device.type)
        if _device_or_default(None) != device:
            maybe_device = f", device={device!r}"
        nbytes = untyped_storage.nbytes()
        nbytes_source = _serialize_sym_expr(nbytes)
        storage_hash = None
        if self.store is not None and untyped_storage.device.type != "meta":
            if self.save_dir is not None and os.path.abspath(
                self.store.loc
            ) != os.path.abspath(self.save_dir):
                _validate_capture_store_path(self.save_dir, self.store.loc)
                if not self.storage_hashes:
                    metadata_path = os.path.join(self.save_dir, "capture_metadata.json")
                    metadata: dict[str, Any] = {}
                    if os.path.exists(metadata_path):
                        with open(metadata_path) as f:
                            metadata = json.load(f)
                        if not isinstance(metadata, dict):
                            raise ValueError("capture metadata must be a JSON object")
                    metadata["storage_manifest_required"] = True
                    os.makedirs(self.save_dir, exist_ok=True)
                    with open(metadata_path, "w") as f:
                        json.dump(metadata, f, indent=2)
            storage_hash = self.store.write_storage(untyped_storage)
            self.storage_hashes.add(storage_hash)
        self._lines.append(
            f"{v} = reader.storage({storage_hash!r}, {nbytes_source}{maybe_device}{maybe_dtype_hint})"
        )
        self.seen_storages[ws] = v
        return v

    def tensor(self, name: str, t: torch.Tensor) -> None:
        from torch.fx.experimental.symbolic_shapes import statically_known_true, sym_eq

        storage = self.storage(
            t.untyped_storage(), dtype_hint=t.dtype, device_hint=t.device
        )
        args = []
        # NB: this is positional, must come first
        if not statically_known_true(
            sym_eq(_stride_or_default(None, shape=t.shape), t.stride())
        ):
            args.append(_serialize_sym_tuple(t.stride()))
        if _dtype_or_default(None) != t.dtype:
            args.append(f"dtype={t.dtype!r}")
        if not statically_known_true(
            _storage_offset_or_default(None) == t.storage_offset()
        ):
            args.append(f"storage_offset={_serialize_sym_expr(t.storage_offset())}")
        tensor_metadata = torch._utils.get_tensor_metadata(t)
        if tensor_metadata:
            args.extend(f"{k}={v!r}" for k, v in tensor_metadata.items())
        if _requires_grad_or_default(None) != t.requires_grad:
            args.append(f"requires_grad={t.requires_grad!r}")
        is_leaf = torch._subclasses.meta_utils.safe_is_leaf(t)
        if _is_leaf_or_default(None) != is_leaf:
            args.append(f"is_leaf={is_leaf!r}")
        self._lines.append(
            "reader.tensor("
            + ", ".join([storage, _serialize_sym_tuple(t.shape), *args])
            + f")  # {name}"
        )

    def unsupported(self, name: str, arg: object) -> None:
        # NB: Try hard not to /print/ a tensor, that will be very slow
        self._lines.append(
            f"reader.unsupported({name!r})  # unsupported type for dumping: {type(arg)}"
        )
        # Best effort dump as much useful stuff we can lol, in case you want
        # to repair the repro
        if isinstance(arg, (list, tuple)):
            self._lines.append('"""')
            for i, a in enumerate(arg):
                name_i = f"{name}[{i}]"
                if isinstance(a, torch.Tensor):
                    self.tensor(name_i, a)
                elif isinstance(a, (int, torch.SymInt)):
                    self.symint(name_i, a)
                else:
                    self.unsupported(name_i, a)
            self._lines.append('"""')

    # write out that the arg was filtered out as it is constant
    def const(self, name: str) -> None:
        self._lines.append(
            f"reader.const({name!r})  # {name}, filtered out during compilation"
        )

    # TODO: this doesn't actually symint atm
    def symint(self, name: str, val: object) -> None:
        if isinstance(val, torch.SymInt):
            expr_str = str(val.node.expr)
            hint = val.node.hint
            self._lines.append(f"reader.symint({hint!r}, expr={expr_str!r})  # {name}")
        else:
            self._lines.append(f"reader.symint({val!r})  # {name}")

    def generator(self, name: str, arg: torch._C.Generator) -> None:
        device = arg.device
        self._lines.append(
            f"reader.generator({device.type!r}, {device.index!r})  # {name}"
        )

    def opaque(self, name: str, script_class_name: str) -> None:
        self._lines.append(f"reader.opaque({script_class_name!r})  # {name}")


def aot_graph_input_parser(
    func: Callable[[list[Tensor]], list[Tensor]],
    device: str | None = None,
    sym_shapes: dict[str, int] | None = None,
    default_sym_shape: int | None = None,
) -> dict[str, Any]:
    """
    Takes in a function which has been printed with print_readable() and constructs kwargs to run it.

    Handles Tensor inputs, Symints, and a graph module which might have tensor constants.

    Consider a function `forward` defined as follows:

    def forward(self, primals_1: "f32[1001, 6]", primals_2: "f32[s0]", primals_3: "Sym(s0)",):
        _tensor_constant0: "i64[4190]" = self._tensor_constant0
        # Further implementation

    kwargs = aot_graph_input_parser(forward)
    forward(**kwargs)

    ``device`` defaults to the accelerator resolved by
    ``torch.accelerator.current_accelerator()``, with no runtime availability
    check, or ``cpu`` when torch has no accelerator; passing ``device``
    explicitly is only needed to force a particular backend.
    """
    if device is None:
        device = _probe_default_device()

    from torch.utils._dtype_abbrs import dtype_abbrs

    dtype_map: dict[str, torch.dtype] = {
        value: key for key, value in dtype_abbrs.items()
    }
    dtype_pattern: str = "|".join(dtype_abbrs.values())

    # Extracting the source code from the function
    source = inspect.getsource(func)

    # Regular expressions
    tensor_assignment_regex = rf"(_tensor_constant\d+): \"({dtype_pattern})\[\s*(.*?)\s*\]\" = self\.(_tensor_constant\d+)"
    tensor_regex = rf"({dtype_pattern})\[\s*(.*?)\s*\]"
    sym_shape_regex = r"Sym\((s\d+)\)"

    class TensorContainer:
        "Container for tensors as attributes"

    # Dictionary for tensors from annotations
    kwargs: dict[str, Any] = {}

    sym_shapes_dict: dict[str, int] = sym_shapes or {}

    def get_sym_int(symint: str) -> int:
        torch._check(
            symint in sym_shapes_dict or default_sym_shape is not None,
            lambda: f"{symint} not in symbolic_shapes and default sym shape not passed in",
        )
        return sym_shapes_dict.get(symint, default_sym_shape)  # type: ignore[return-value]

    def gen_tensor(shape: torch._prims_common.ShapeType, dtype: torch.dtype) -> Tensor:
        # Resolve symbolic shapes to concrete values
        resolved_shape = []
        dynamic_dims = []
        for i, dim in enumerate(shape):
            dim = dim.strip()  # type: ignore[attr-defined]
            if "s" in dim:
                s = get_sym_int(dim)
                resolved_shape.append(s)
                dynamic_dims.append(i)
            else:
                if dim:
                    resolved_shape.append(int(dim))

        constructor = torch.randn if dtype.is_floating_point else torch.zeros
        out = constructor(resolved_shape, dtype=dtype, device=device)  # type: ignore[call-arg]
        for d in dynamic_dims:
            torch._dynamo.mark_dynamic(out, d)
        return out

    # Parse function annotations for tensor generation
    annotations = func.__annotations__
    for param, annotation in annotations.items():
        # Skip 'return' annotation
        if param == "return":
            continue

        match = re.search(tensor_regex, annotation)
        if match:
            data_type, shape_str = match.groups()
            shape = tuple(shape_str.split(","))
            dtype = dtype_map[data_type]
            # pyrefly: ignore [bad-argument-type]
            kwargs[param] = gen_tensor(shape, dtype)

        match = re.search(sym_shape_regex, annotation)
        if match:
            kwargs[param] = get_sym_int(match.group(1))

    if "self" in inspect.signature(func).parameters:
        container = TensorContainer()
        kwargs["self"] = container
        for match in re.finditer(tensor_assignment_regex, source):
            attr_name, data_type, shape_str, _ = match.groups()
            shape = tuple(shape_str.split(","))
            dtype = dtype_map[data_type]
            # pyrefly: ignore [bad-argument-type]
            setattr(container, attr_name, gen_tensor(shape, dtype))

    return kwargs


def profile_to_file(filename: str) -> Callable[[T], T]:
    """
    Decorator to cProfile a given function and save the result to disk on process exit.

    Args:
        filename: filename to save profile to
    """
    prof = cProfile.Profile()
    filename = os.path.abspath(os.path.expanduser(filename))

    def decorator(fn: Any) -> Any:
        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            prof.enable()
            try:
                return fn(*args, **kwargs)
            finally:
                prof.disable()

        return wrapper

    def save_it() -> None:
        prof.dump_stats(filename)
        sys.stderr.write(
            textwrap.dedent(
                f"""\
                Wrote profile to {filename}, view with:

                    snakeviz {filename}

                """
            )
        )

    atexit.register(save_it)
    return decorator
