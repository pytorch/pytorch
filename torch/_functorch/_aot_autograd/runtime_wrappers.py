"""
This module defines runtime wrappers, which, based on previous analysis attempts to:
1. process the inputs and outputs
2. apply mutations
3. handle functionalized randomness
4. deduplicate inputs and consolidate views into their bases (see input_output_analysis)
"""

import collections
import contextlib
import copy
import functools
import itertools
import pprint
import struct
import typing
import warnings
from collections.abc import Callable, Generator, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field, replace
from functools import wraps
from typing import Any

import torch
import torch.fx as fx
from torch import Tensor
from torch._custom_class_base import CustomClassBase
from torch._dynamo import config as dynamo_config
from torch._dynamo.callback import callback_handler, CallbackTrigger
from torch._dynamo.graph_bytecode_inputs import (
    index_to_external_object_weakref,
    set_external_object_by_index,
)
from torch._dynamo.utils import (
    CompileEventLogger,
    deferred_full_gc,
    dynamo_timed,
    get_metrics_context,
    nothing,
)
from torch._guards import (
    compile_context,
    CompileContext,
    detect_fake_mode,
    DuplicateInputs,
    tracing,
    TracingContext,
)
from torch._library.opaque_object import is_custom_class
from torch._library.utils import is_builtin
from torch._logging import getArtifactLogger
from torch._ops import OpOverload
from torch._prims_common import CUDARngStateHelper
from torch._subclasses.fake_tensor import (
    allow_non_fake_inputs_temporarily,
    FakeTensorMode,
    is_fake_tensor,
)
from torch.fx.experimental._backward_state import BackwardState
from torch.fx.experimental.symbolic_shapes import (
    guarding_hint_or_throw,
    statically_known_true,
    sym_eq,
)
from torch.multiprocessing.reductions import StorageWeakRef
from torch.types import IntLikeType
from torch.utils._python_dispatch import (
    is_traceable_wrapper_subclass,
    TorchDispatchMode,
)
from torch.utils._pytree import tree_flatten

from .. import config
from .collect_metadata_analysis import run_functionalized_fw_and_collect_metadata
from .descriptors import (
    AOTInput,
    AOTOutput,
    DummyAOTInput,
    MetadataMutationAOTOutput,
    PlainAOTInput,
    SyntheticBaseAOTInput,
    ViewBaseAOTInput,
)
from .functional_utils import gen_alias_from_base
from .graph_capture_wrappers import aot_dispatch_subclass
from .input_output_analysis import (
    _use_storage_overlap_partition_guard,
    add_input_mutation_storage_overlap_partition_guard,
    compute_overlapping_inputs,
    create_synthetic_base_metadata,
    remove_dupe_metadata,
)
from .logging_utils import (
    describe_input,
    format_guard_bug_msg,
    get_aot_graph_name,
    NativeGradientInfo,
    track_graph_compiling,
)
from .schemas import (
    AOTConfig,
    CompilerWrapper,
    FakifiedFlatArgs,
    FxValue,
    InductorWrapper,
    InputAliasInfo,
    MemoryFormatMeta,
    MutationType,
    OpaqueMeta,
    OutputAliasInfo,
    OutputType,
    PlainTensorMeta,
    SubclassCreationMeta,
    SubclassMeta,
    TensorAlias,
    TraceFn,
    ViewAndMutationMeta,
)
from .subclass_utils import (
    requires_subclass_dispatch,
    runtime_unwrap_tensor_subclasses,
    wrap_tensor_subclasses,
)
from .utils import (
    _get_inner_meta,
    call_and_expect_output_descs,
    call_func_at_runtime_with_args,
    make_boxed_func,
    maybe_wrap_compiled_graph,
    partial_flatten_asdict,
    simple_wraps,
    strict_zip,
    without_output_descs,
)


if typing.TYPE_CHECKING:
    from .codegen import PySourceBuilder


def _snapshot_external_objects(ctx: Any) -> None:
    """Snapshot the external object registry onto ctx for backward restore."""
    # Empty dict is common (for backward passes), short circuit.
    if index_to_external_object_weakref:
        ctx._external_objects = {
            k: r
            for k, ref in enumerate(index_to_external_object_weakref)
            if (r := ref()) is not None
        }


def _unwrap_tensor_subclasses_no_symints(
    args: list[Any],
) -> list[Any]:
    return runtime_unwrap_tensor_subclasses(args, append_symints=False)  # type: ignore[arg-type]


zip = strict_zip

aot_graphs_log = getArtifactLogger(__name__, "aot_graphs")


def _unwrap_no_symints(args: list[Any]) -> list[Any]:
    return runtime_unwrap_tensor_subclasses(args, append_symints=False)


def _describe_arg_for_logging(arg: object) -> str:
    from torch._library import opaque_object

    try:
        is_dtensor = isinstance(arg, torch.distributed.tensor.DTensor)
    except AttributeError:
        is_dtensor = False

    if is_dtensor:
        arg = typing.cast(torch.distributed.tensor.DTensor, arg)
        mesh = arg.device_mesh
        return (
            f"DTensor(shape={arg.shape}, dtype={arg.dtype}, "
            f"device={arg.device}, mesh_shape={mesh.shape}, "
            f"placements={arg.placements})"
        )
    elif isinstance(arg, torch.Tensor):
        return f"Tensor(shape={arg.shape}, dtype={arg.dtype}, device={arg.device})"
    elif opaque_object.is_custom_class(type(arg)):
        return f"Opaque: {type(arg).__name__}"
    else:
        return f"{type(arg).__name__}: {arg}"


def _log_input_metadata(runtime_metadata: ViewAndMutationMeta) -> None:
    aot_graphs_log.debug(
        "Expected input metadata (count=%s):", len(runtime_metadata.subclass_inp_meta)
    )
    for i, meta in enumerate(runtime_metadata.subclass_inp_meta):
        aot_graphs_log.debug("  [%s] %s", i, meta)


def _log_args_list(args: Sequence[object], label: str) -> None:
    aot_graphs_log.debug("%s (count=%s):", label, len(args))
    for i, arg in enumerate(args):
        aot_graphs_log.debug("  [%s] %s", i, _describe_arg_for_logging(arg))


def _log_args_maybe_list(arg: object, label: str) -> None:
    if isinstance(arg, (list, tuple)):
        _log_args_list(arg, label)
    else:
        aot_graphs_log.debug("%s: %s", label, _describe_arg_for_logging(arg))


# The wrapper created by this function handles all of the runtime aliasing and mutation "epilogue" logic
# that needs to run after the compiled function.
#
# This function accepts a trace_joint flag, indicating whether or not we're generating the runtime
# epilogue for a forward-only inference graph, or for an autograd.Function.apply function.
# This is because there are some minor differences in how we treat these cases at runtime:
# - resize_() is currently handled in the inference case, but not fully handled in the autograd case.
# - the autograd cases inserts TensorAlias wrapper objects for outputs that alias inputs
@dataclass(frozen=True)
class SymbolicViewMetaRecipe:
    # Only Python source and pickleable native ViewMeta classes/static constants.
    expression: str
    bindings: dict[str, Any]
    base_idx: int
    requires_grad: bool


def _make_symbolic_view_meta_recipe(
    sequence: Sequence[Any],
    flat_args: list[FxValue],
    source_to_deduped_arg: dict[str, int],
    *,
    base_idx: int,
    requires_grad: bool,
) -> SymbolicViewMetaRecipe | None:
    from torch._dynamo.source import LocalSource, TensorProperty, TensorPropertySource
    from torch.fx.experimental.symbolic_shapes import ShapeGuardPythonPrinter

    from .codegen import PySourceBuilder

    fake_mode = detect_fake_mode(flat_args)
    if fake_mode is None or fake_mode.shape_env is None:
        raise AssertionError("symbolic ViewMeta requires a ShapeEnv during capture")
    shape_env = fake_mode.shape_env
    # Evaluate against the original deduped inputs, before synthetic-base merging.
    prefixes = sorted(
        source_to_deduped_arg.items(), key=lambda item: len(item[0]), reverse=True
    )

    def source_ref(source: Any) -> str:
        name = source.name
        for prefix, slot in prefixes:
            if name == prefix or name.startswith((prefix + ".", prefix + "[")):
                return f"args[{slot}]" + name[len(prefix) :]
        raise AssertionError(f"unbound symbolic ViewMeta source: {name}")

    # Prefer recorded sources that identify the original runtime inputs.
    symbol_to_source = {
        symbol: [
            source
            for source in sources
            if any(
                source.name == prefix
                or source.name.startswith((prefix + ".", prefix + "["))
                for prefix, _ in prefixes
            )
        ]
        for symbol, sources in shape_env.var_to_sources.items()
    }

    # Direct AOT callers may expose a compound input dimension (e.g. 2*n)
    # without exposing n separately. Read complete metadata expressions before
    # decomposing them into their constituent symbols.
    expression_to_source: dict[Any, Any] = {}
    derived_symbols: dict[Any, tuple[Any, int, Any]] = {}

    def bind_runtime_expression(value: Any, source: Any) -> None:
        if isinstance(value, torch.SymInt) and value.node.expr.free_symbols:
            expression_to_source.setdefault(value.node.expr, source)

    class RuntimeViewMetaPrinter(ShapeGuardPythonPrinter):
        def _print(self, expr: Any, **kwargs: Any) -> str:
            if source := expression_to_source.get(expr):
                return source_ref(source)
            return typing.cast(Any, super())._print(expr, **kwargs)

        def _print_Symbol(self, expr: Any) -> str:
            if binding := derived_symbols.get(expr):
                source, coefficient, rest = binding
                return f"(({source_ref(source)} - ({self._print(rest)})) // ({coefficient}))"
            return super()._print_Symbol(expr)

    for slot, arg in enumerate(flat_args):
        source = LocalSource(f"_aot_view_recipe_runtime_slot_{slot}")
        while any(source.name == prefix for prefix, _ in prefixes):
            source = LocalSource(source.local_name + "_")
        prefixes.append((source.name, slot))
        if isinstance(arg, Tensor):
            for prop, values in (
                (TensorProperty.SIZE, arg.size()),
                (TensorProperty.STRIDE, arg.stride()),
            ):
                for idx, value in enumerate(values):
                    bind_runtime_expression(
                        value, TensorPropertySource(source, prop, idx)
                    )
            bind_runtime_expression(
                arg.storage_offset(),
                TensorPropertySource(source, TensorProperty.STORAGE_OFFSET),
            )
        else:
            bind_runtime_expression(arg, source)
    # Recover only an exact integer affine relation with one unavailable symbol.
    # For input size 2*n, a replay parameter n is runtime_size // 2. Dependencies
    # must already be bound, so these substitutions cannot introduce cycles.
    available = {symbol for symbol, sources in symbol_to_source.items() if sources}
    available.update(expr for expr in expression_to_source if expr.is_Symbol)
    while True:
        previous_count = len(available)
        for expr, source in expression_to_source.items():
            missing = expr.free_symbols - available
            if len(missing) != 1:
                continue
            symbol = next(iter(missing))
            coefficient = expr.diff(symbol)
            rest = expr - coefficient * symbol
            if (
                coefficient.is_Integer
                and coefficient != 0
                and symbol not in rest.free_symbols
            ):
                derived_symbols[symbol] = (source, int(coefficient), rest)
                available.add(symbol)
        if len(available) == previous_count:
            break

    def parameters_available(expr: Any) -> bool:
        if expr in expression_to_source or expr.free_symbols <= available:
            return True
        return not expr.is_Symbol and all(
            parameters_available(arg) for arg in expr.args
        )

    # Forward-produced dimensions cannot be evaluated from the original inputs.
    # Leave those outputs on the existing runtime alias replay path.
    if any(
        isinstance(value, torch.SymInt) and not parameters_available(value.node.expr)
        for vm in sequence
        for value in tree_flatten(vm.as_tuple())[0]
    ):
        return None
    printer = RuntimeViewMetaPrinter(symbol_to_source, source_ref, symbol_to_source)
    buf = PySourceBuilder()

    def emit(value: Any) -> str:
        if isinstance(value, torch.SymInt):
            return printer.doprint(value.node.expr)
        if isinstance(value, tuple):
            return (
                "("
                + ", ".join(emit(v) for v in value)
                + ("," if len(value) == 1 else "")
                + ")"
            )
        if isinstance(value, list):
            return "[" + ", ".join(emit(v) for v in value) + "]"
        if value is None or type(value) in (int, bool, float, str):
            return repr(value)
        if isinstance(value, (Tensor, torch.SymFloat, torch.SymBool)):
            raise AssertionError(
                "ViewMeta recipe cannot persist a Tensor or symbolic object"
            )
        return buf.bind_value("_constant", value)

    expressions = []
    for vm in sequence:
        constructor = buf.bind_value("_view_class", type(vm))
        expressions.append(f"{constructor}({emit(vm.as_tuple())})")
    return SymbolicViewMetaRecipe(
        "[" + ", ".join(expressions) + "]", dict(buf.globals), base_idx, requires_grad
    )


def _build_symbolic_view_meta_constructor(
    recipes: dict[int, SymbolicViewMetaRecipe],
) -> Callable[[list[Any]], dict[int, list[Any]]]:
    import math

    from .codegen import PySourceBuilder

    all_views = PySourceBuilder(
        "_view_sequences", args="args", artifact_name="symbolic_view_sequences"
    )
    constructors = []
    for output_idx, recipe in recipes.items():
        buf = PySourceBuilder(
            f"_view_sequence_{output_idx}",
            args="args",
            artifact_name="symbolic_view_sequence",
        )
        buf.bind(torch=torch, math=math, **recipe.bindings)
        with buf.indent():
            buf.writeline(f"return {recipe.expression}")
        name = all_views.bind_value("_construct", buf.build())
        constructors.append(f"{output_idx}: {name}(args)")
    # Each invocation makes a fresh dictionary and fresh native sequence objects.
    with all_views.indent():
        all_views.writeline("return {" + ", ".join(constructors) + "}")
    return typing.cast(Callable[[list[Any]], dict[int, list[Any]]], all_views.build())


def _replay_symbolic_view_meta(
    base: Tensor, target: Tensor, requires_grad: bool, sequence: list[Any]
) -> Tensor:
    out = torch._C._functionalization.apply_view_meta_sequence(base, sequence)
    if out.shape != target.shape:
        raise AssertionError(
            f"regenerated view size {out.shape} differs from output {target.shape}"
        )
    if base.requires_grad and not requires_grad:
        out = out.detach()
    elif not base.requires_grad and requires_grad:
        out.requires_grad_(True)
    if hasattr(target, "_dynamo_propagated_dynamic_indices"):
        mark_dynamo_propagated_dynamic_indices(
            out, target._dynamo_propagated_dynamic_indices
        )
    return out


@dataclass
class RuntimeWrapper(CompilerWrapper):
    indices_of_inps_to_detach: list[int]
    trace_joint: bool
    disable_amp: bool
    original_view_input_indices: tuple[int, ...] = ()
    original_view_output_info: dict[int, OutputAliasInfo] = field(default_factory=dict)

    def post_compile(
        self,
        compiled_fn: Callable[..., Any],
        aot_config: AOTConfig,
        *,
        runtime_metadata: ViewAndMutationMeta,
    ) -> Callable[..., Any]:
        return _create_runtime_wrapper(
            compiled_fn,
            runtime_metadata=runtime_metadata,
            indices_of_inps_to_detach=self.indices_of_inps_to_detach,
            trace_joint=self.trace_joint,
            keep_input_mutations=aot_config.keep_inference_input_mutations,
            disable_amp=self.disable_amp,
            original_view_input_indices=self.original_view_input_indices,
            original_view_output_info=self.original_view_output_info,
        )


class NoopAliasHandler:
    def __init__(
        self,
        info: OutputAliasInfo,
        runtime_metadata: ViewAndMutationMeta,
        trace_joint: bool,
    ) -> None:
        pass

    def __call__(
        self, orig_inputs: dict[int, Tensor], fw_outs: list[Any], out: Any
    ) -> Any:
        return out


def _unwrap_tensoralias(x: TensorAlias) -> torch.Tensor:
    if not isinstance(x, TensorAlias):
        raise AssertionError(f"expected TensorAlias, got {type(x)}")
    return x.alias


def _identity(x: Any) -> Any:
    return x


class AliasOfInputHandler:
    def __init__(
        self,
        info: OutputAliasInfo,
        runtime_metadata: ViewAndMutationMeta,
        trace_joint: bool,
    ) -> None:
        if info.base_idx is None:
            raise AssertionError("expected info.base_idx to be set")
        self.base_idx = info.base_idx
        self.unwrap_out = _unwrap_tensoralias if trace_joint else _identity
        self.requires_grad = info.requires_grad
        self.replay_under_no_grad = info.replay_under_no_grad
        self.view_meta_sequence = info.view_meta_sequence
        self.replay_views = config.view_replay_for_aliased_outputs

    def __call__(
        self, orig_inputs: dict[int, Tensor], fw_outs: list[Any], out: Any
    ) -> torch.Tensor:
        aliased_base_tensor = orig_inputs[self.base_idx]
        with torch.no_grad() if self.replay_under_no_grad else nullcontext():
            return gen_alias_from_base(
                aliased_base_tensor,
                self.unwrap_out(out),
                self.requires_grad,
                self.view_meta_sequence,
                replay_views=self.replay_views,
            )


class IsInputHandler:
    def __init__(
        self,
        info: OutputAliasInfo,
        runtime_metadata: ViewAndMutationMeta,
        trace_joint: bool,
    ) -> None:
        if info.base_idx is None:
            raise AssertionError("expected info.base_idx to be set")
        self.base_idx = info.base_idx

    def __call__(
        self, orig_inputs: dict[int, Tensor], fw_outs: list[Any], out: Any
    ) -> torch.Tensor:
        aliased_base_tensor = orig_inputs[self.base_idx]
        return aliased_base_tensor


class AliasOfIntermediateHandler:
    def __init__(
        self,
        info: OutputAliasInfo,
        runtime_metadata: ViewAndMutationMeta,
        trace_joint: bool,
    ) -> None:
        if info.base_idx is None:
            raise AssertionError("expected info.base_idx to be set")
        self._unwrap_aliased_base_tensor = _identity
        if info.output_type in (
            OutputType.alias_of_intermediate,
            OutputType.alias_of_intermediate_save_as_output,
        ):
            num_user_outputs = len(runtime_metadata.output_info)
            self.base_idx = info.base_idx + num_user_outputs
        else:
            self.base_idx = info.base_idx
            if self.base_idx in runtime_metadata.aliased_out_indices:
                self._unwrap_aliased_base_tensor = _unwrap_tensoralias

        self.unwrap_out = _unwrap_tensoralias if trace_joint else _identity
        self.requires_grad = info.requires_grad
        self.replay_under_no_grad = info.replay_under_no_grad
        self.view_meta_sequence = info.view_meta_sequence
        self.replay_views = config.view_replay_for_aliased_outputs

    def __call__(
        self, orig_inputs: dict[int, Tensor], fw_outs: list[Any], out: Any
    ) -> torch.Tensor:
        aliased_base_tensor = fw_outs[self.base_idx]
        with torch.no_grad() if self.replay_under_no_grad else nullcontext():
            return gen_alias_from_base(
                self._unwrap_aliased_base_tensor(aliased_base_tensor),
                self.unwrap_out(out),
                self.requires_grad,
                self.view_meta_sequence,
                replay_views=self.replay_views,
            )


_HANDLER_MAP: dict[
    OutputType,
    type[
        NoopAliasHandler
        | AliasOfInputHandler
        | IsInputHandler
        | AliasOfIntermediateHandler
    ],
] = {
    OutputType.non_alias: NoopAliasHandler,
    OutputType.unsafe_view_alias: NoopAliasHandler,
    OutputType.custom_function_view: NoopAliasHandler,
    OutputType.alias_of_input: AliasOfInputHandler,
    OutputType.is_input: IsInputHandler,
    OutputType.alias_of_intermediate: AliasOfIntermediateHandler,
    OutputType.alias_of_intermediate_save_as_output: AliasOfIntermediateHandler,
    OutputType.alias_of_intermediate_base_is_user_output: AliasOfIntermediateHandler,
}


def make_output_handler(
    info: OutputAliasInfo, runtime_metadata: ViewAndMutationMeta, trace_joint: bool
) -> (
    NoopAliasHandler | AliasOfInputHandler | IsInputHandler | AliasOfIntermediateHandler
):
    handler_type = _HANDLER_MAP[info.output_type]
    return handler_type(info, runtime_metadata, trace_joint)


# _dynamo_propagated_dynamic_indices: A guardless attribute for cross-graph-break
# dynamism propagation. When AOTAutograd traces a graph and discovers that output
# dimensions are symbolic (dynamic), it stamps this attribute on the output tensors
# at runtime. This tells Dynamo to treat those dims as weakly dynamic when the tensor
# appears as input to a subsequent graph (e.g., after a graph break), avoiding
# unnecessary specialization and recompilation.
#
# Unlike _dynamo_weak_dynamic_indices (which is user-facing, set via maybe_mark_dynamic(),
# and guarded on), this attribute is compiler-internal and NOT guarded on. This avoids
# the problem where the compiler mutating an input tensor's attributes (through an
# input-aliased output) would cause a spurious guard failure and recompilation.
#
# Note: this is best-effort. Eager code does not propagate
# _dynamo_propagated_dynamic_indices, so there is no guarantee that the next graph
# will have proper dynamism information. It only helps when the output of one compiled
# graph feeds directly into the next.
def mark_dynamo_propagated_dynamic_indices(t: torch.Tensor, dims: set[int]) -> None:
    if hasattr(t, "_dynamo_propagated_dynamic_indices"):
        # pyrefly: ignore [missing-attribute]
        t._dynamo_propagated_dynamic_indices |= dims
    else:
        t._dynamo_propagated_dynamic_indices = dims.copy()  # type: ignore[attr-defined]


def _should_disable_saved_tensors_hooks() -> bool:
    # Compiled autograd is not supported yet, to be added in future.
    if torch._dynamo.compiled_autograd.in_compiled_autograd_region:
        return False

    get_hooks = torch._functorch._aot_autograd.utils.top_saved_tensors_hooks
    are_inline_hooks = (
        torch._functorch._aot_autograd.utils.saved_tensors_hooks_are_inlineable
    )

    hooks = get_hooks()
    if are_inline_hooks(hooks):
        return True

    return False


def _schema_allows_aliasing(func: Any) -> bool:
    schema = func._schema
    # View ops have non-write aliases declared in arguments
    if schema._is_view_op():
        return True
    # Handles cases like mkldnn::_convolution_pointwise_.binary
    # where the schema is Tensor(a!) other -> Tensor(a!) Y
    for ret in schema.returns:
        if ret.alias_info is not None:
            return True
    return False


def _check_custom_op_aliasing(
    name: str, args: tuple[Any, ...], kwargs: dict[str, Any], result: Any
) -> None:
    """
    Check if custom op outputs alias inputs or other outputs.
    If config.error_on_custom_op_aliasing is True, raises RuntimeError.
    Otherwise, emits a warning.
    """
    try:
        torch._library.utils._c_check_aliasing_constraint(
            name,
            args,
            kwargs,
            result,
        )
    except RuntimeError as e:
        if config.error_on_custom_op_aliasing:
            raise
        else:
            msg = f"{e} This is deprecated and will become an error in a future version of PyTorch."
            warnings.warn(msg, UserWarning, stacklevel=3)


@functools.lru_cache(None)
def _is_fsdp_all_gather_copy_in(func: Any) -> bool:
    """
    Check if func is torch.ops.fsdp.all_gather_copy_in.default by comparing
    namespace and name strings. This avoids accessing torch.ops.fsdp directly,
    which would fail on platforms where FSDP ops aren't registered (e.g., macOS
    builds with USE_DISTRIBUTED=0).
    """
    return (
        hasattr(func, "namespace")
        and func.namespace == "fsdp"
        and hasattr(func, "__name__")
        and func.__name__ == "all_gather_copy_in.default"
    )


class _AnalyzeCustomOpInputOutputMode(TorchDispatchMode):
    """
    Checks if inp/out of custom ops alias each other.
    If config.error_on_custom_op_aliasing is True, violations raise errors.
    Otherwise, violations emit warnings.
    """

    def __init__(self) -> None:
        super().__init__()
        self.supports_higher_order_operators = True

    def __torch_dispatch__(
        self,
        func: OpOverload,
        types: Any,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        if not kwargs:
            kwargs = {}

        flat_tensor_args = filter(
            lambda x: isinstance(x, torch.Tensor), tree_flatten((args, kwargs))[0]
        )

        # Defer this to subclass torchdispatch modes (probably shouldn't have fake tensor here tho)
        # For Parameters, we need to check the underlying tensor type, not the Parameter itself
        for tensor in flat_tensor_args:
            underlying_tensor = tensor
            if isinstance(tensor, torch.nn.Parameter):
                underlying_tensor = tensor.data
            # A subclass with no __torch_dispatch__ has no handler to defer to, so
            # returning NotImplemented for it makes the dispatch fail outright.
            # `types` cannot replace the check because HigherOrderOperator.dispatch
            # passes it empty and this mode accepts HOPs.
            if (
                not is_fake_tensor(underlying_tensor)
                and type(underlying_tensor).__torch_dispatch__
                is not torch._C._disabled_torch_dispatch_impl
            ):
                return NotImplemented

        res = func(*args, **kwargs)
        # Only check aliasing for custom ops (non-aten/prim/prims/_c10d_functional/c10d)
        # that claim to be functional
        # Skip ops whose schema declares aliasing is allowed
        if (
            not isinstance(func, torch._ops.HigherOrderOperator)
            and not is_builtin(func)
            # TODO (https://github.com/pytorch/pytorch/issues/170986)
            and func.namespace not in ("_c10d_functional", "c10d", "onednn")
            # This op is quite important but has wrong schema, so lets skip for now
            and not _is_fsdp_all_gather_copy_in(func)
            and not _schema_allows_aliasing(func)
        ):
            _check_custom_op_aliasing(
                func.name(),
                args,
                kwargs,
                res,
            )
        return res

    @classmethod
    def ignore_compile_internals(cls) -> bool:
        return True


# Construction cost for nullcontext is measurable on hot paths; construct only once.
_NULL_CONTEXT = nullcontext()


class _FirstInvocationContext:
    """
    Context manager that tracks first invocation and conditionally enables _AnalyzeCustomOpInputOutputMode.
    This is useful when we have a custom op where we want to analyze its input
    and output during cold start.
    """

    def __init__(self) -> None:
        self._is_first = True

    def __call__(self) -> AbstractContextManager[Any]:
        """
        Returns a context manager: _AnalyzeCustomOpInputOutputMode on first invocation, nullcontext thereafter.
        Automatically updates state after first use.
        """
        # NB: Don't run the analyzer when you're forcing compile during FX
        # tracing, as the analyzer doesn't play nicely when it's being
        # make_fx'ed through
        if (
            self._is_first
            and config.check_custom_op_aliasing
            and not torch._dynamo.config.force_compile_during_fx_trace
        ):
            self._is_first = False
            return _AnalyzeCustomOpInputOutputMode()
        return _NULL_CONTEXT


# Note [RuntimeWrapper codegen specification methods]
# The run() method on _RuntimeCompiledFnInvoker and the capture_orig_inputs(),
# increment_mutation_versions(), and finalize() methods on _RuntimeForwardEpilogue
# are the readable reference implementations for the codegen'd _runtime_wrapper
# generated in _create_runtime_wrapper(). They are not called on the hot path;
# the codegen inlines their logic with all branches resolved at compile time.
#
# WARNING: Any semantic change to the runtime wrapper must be reflected in both
# the reference methods here and the codegen in _create_runtime_wrapper().
@dataclass
class _RuntimeCompiledFnInvoker:
    compiled_fn: Callable[..., Any]
    indices_of_inps_to_detach: list[int]
    trace_joint: bool
    disable_amp: bool
    original_view_input_indices: tuple[int, ...] = ()
    first_invocation_ctx: _FirstInvocationContext = field(
        default_factory=_FirstInvocationContext
    )

    def __post_init__(self) -> None:
        if not getattr(self.compiled_fn, "_boxed_call", False):
            self.compiled_fn = make_boxed_func(self.compiled_fn)

    # WARNING: this is a reference implementation; the hot path uses codegen'd
    # code from _create_runtime_wrapper(). Keep both in sync.
    # See Note [RuntimeWrapper codegen specification methods]
    def run(self, args: list[Any], *, on_before_call: Callable[[], None]) -> list[Any]:
        with self.first_invocation_ctx():
            if self.trace_joint:
                args_ = list(args) if self.indices_of_inps_to_detach else args
                # See Note [Detaching inputs that never need gradients]
                for idx in self.indices_of_inps_to_detach:
                    if isinstance(args_[idx], torch.Tensor):
                        if idx in self.original_view_input_indices:
                            args_[idx] = args_[idx]._base
                        args_[idx] = args_[idx].detach()

                # It's possible to have trace_joint inside user specified with no_grad() region,
                # if there is a nested with enable_grad(), that forces some outputs to require gradients.
                # Therefore, we unconditionally turn on enable_grad() for compiled_fn execution.
                prev_view_replay_enabled = torch._C._is_view_replay_enabled()
                try:
                    if not prev_view_replay_enabled:
                        torch._C._set_view_replay_enabled(True)
                    with torch.enable_grad():
                        on_before_call()
                        return call_func_at_runtime_with_args(
                            self.compiled_fn,
                            args_,
                            disable_amp=self.disable_amp,
                            steal_args=True,
                        )
                finally:
                    if torch._C._is_view_replay_enabled() != prev_view_replay_enabled:
                        torch._C._set_view_replay_enabled(prev_view_replay_enabled)

            # When we have an inference graph, we run with grad disabled.
            # It's possible to get an inference graph with inputs that require grad,
            # in which case we want to make sure autograd is disabled
            # (since e.g., inductor will generate aten.addmm.out calls which autograd will complain on)
            # NOTE: We use _set_grad_enabled directly to reduce runtime overhead
            grad_enabled = torch.is_grad_enabled()
            try:
                if grad_enabled:
                    torch._C._set_grad_enabled(False)
                on_before_call()
                return call_func_at_runtime_with_args(
                    self.compiled_fn,
                    args,
                    disable_amp=self.disable_amp,
                    steal_args=True,
                )
            finally:
                if grad_enabled:
                    torch._C._set_grad_enabled(True)


@dataclass
class _RuntimeForwardEpilogue:
    runtime_metadata: ViewAndMutationMeta
    trace_joint: bool
    keep_input_mutations: bool
    original_view_input_indices: tuple[int, ...] = ()
    original_view_output_info: dict[int, OutputAliasInfo] = field(default_factory=dict)
    epilogue_args_idx: tuple[int, ...] = field(init=False)
    output_handlers: tuple[
        NoopAliasHandler
        | AliasOfInputHandler
        | IsInputHandler
        | AliasOfIntermediateHandler,
        ...,
    ] = field(init=False)

    def __post_init__(self) -> None:
        epilogue_args_idx = list(self.runtime_metadata.mutated_inp_runtime_indices)
        for info in self.runtime_metadata.output_info:
            if (
                info.output_type == OutputType.alias_of_input
                or info.output_type == OutputType.is_input
            ):
                if not isinstance(info.base_idx, int):
                    raise AssertionError(
                        f"expected info.base_idx to be int, got {type(info.base_idx)}"
                    )
                epilogue_args_idx.append(info.base_idx)
        self.epilogue_args_idx = tuple(epilogue_args_idx)

        if config.unlift_effect_tokens:
            if len(self.runtime_metadata.tokens) != 0:
                raise AssertionError(
                    "expected no tokens when unlift_effect_tokens is True, "
                    f"got {len(self.runtime_metadata.tokens)}"
                )

        if self.runtime_metadata.num_outputs_aliased > 0:
            self.output_handlers = tuple(
                make_output_handler(
                    self.original_view_output_info.get(i, info),
                    self.runtime_metadata,
                    self.trace_joint,
                )
                for i, info in enumerate(self.runtime_metadata.output_info)
            )
        else:
            self.output_handlers = ()

    # WARNING: this is a reference implementation; the hot path uses codegen'd
    # code from _create_runtime_wrapper(). Keep both in sync.
    # See Note [RuntimeWrapper codegen specification methods]
    def capture_orig_inputs(self, args: list[Any]) -> dict[int, Tensor]:
        return {i: typing.cast(Tensor, args[i]) for i in self.epilogue_args_idx}

    # WARNING: this is a reference implementation; the hot path uses codegen'd
    # code from _create_runtime_wrapper(). Keep both in sync.
    # See Note [RuntimeWrapper codegen specification methods]
    def increment_mutation_versions(self, args: list[Any]) -> None:
        if self.keep_input_mutations:
            mutated_args = (
                args[i]
                for i in self.runtime_metadata.mutated_graph_handled_indices_seen_by_autograd
            )
            torch.autograd.graph.increment_version(mutated_args)

    # WARNING: this is a reference implementation; the hot path uses codegen'd
    # code from _create_runtime_wrapper(). Keep both in sync.
    # See Note [RuntimeWrapper codegen specification methods]
    def finalize(self, orig_inputs: dict[int, Tensor], all_outs: list[Any]) -> Any:
        self._validate_compiled_output_arity(all_outs)
        updated_inputs, fw_outs = self._split_mutated_inputs(all_outs)
        if updated_inputs is not None:
            self._apply_input_mutations(orig_inputs, updated_inputs)

        ret_outs = self._replay_output_aliases(orig_inputs, fw_outs)
        if self.runtime_metadata.dynamic_outputs:
            for t, o in zip(ret_outs, self.runtime_metadata.output_info):
                if o.dynamic_dims is None:
                    continue
                mark_dynamo_propagated_dynamic_indices(t, o.dynamic_dims)
        if self.runtime_metadata.grad_enabled_mutation is not None:
            torch._C._set_grad_enabled(self.runtime_metadata.grad_enabled_mutation)
        return ret_outs

    def _validate_compiled_output_arity(self, all_outs: list[Any]) -> None:
        expected_outs = (
            self.runtime_metadata.num_mutated_inp_runtime_indices
            + self.runtime_metadata.num_outputs
            + self.runtime_metadata.num_intermediate_bases
        )
        if len(all_outs) != expected_outs:
            raise AssertionError(
                f"expected {expected_outs} outputs, got {len(all_outs)}"
            )

    def _split_mutated_inputs(
        self, all_outs: list[Any]
    ) -> tuple[list[Any] | None, list[Any]]:
        num_mutated_runtime_inps = self.runtime_metadata.num_mutated_inp_runtime_indices
        if num_mutated_runtime_inps == 0:
            return None, all_outs
        return (
            all_outs[:num_mutated_runtime_inps],
            all_outs[num_mutated_runtime_inps:],
        )

    def _apply_input_mutations(
        self, orig_inputs: dict[int, Tensor], updated_inputs: list[Any]
    ) -> None:
        for i, inpt_idx in enumerate(self.runtime_metadata.mutated_inp_runtime_indices):
            meta = self.runtime_metadata.input_info[inpt_idx]
            if not meta.mutates_data and not meta.mutates_metadata:
                continue
            original_inpt = orig_inputs[inpt_idx]
            if inpt_idx in self.original_view_input_indices:
                original_inpt = typing.cast(Tensor, original_inpt._base)
            updated_inpt = updated_inputs[i]
            if meta.mutates_storage_metadata:
                # See Note [set_() Input Mutations in AOTAutograd]
                # mutates_storage_metadata means our input saw a x.set_(y) call.
                # What if x **also** saw a data and/or a metadata mutation?
                # (1) If the [meta]data mutation occurred after the set_(),
                #     then there is no need to copy_() the data.
                #     When we perform x.set_(x_updated), we are guaranteed that
                #     x_updated already has the final version of the data/metadata
                # (2) If a data mutation occurred before the set_().
                #     This case seems very difficult to support.
                #     TODO: discuss on the PR and decide if we want to tr to
                #     either support it, or detect and ban it.
                if self.trace_joint:
                    if not isinstance(updated_inpt, TensorAlias):
                        raise AssertionError(
                            f"expected TensorAlias for updated_inpt, got {type(updated_inpt)}"
                        )
                    updated_inpt = updated_inpt.alias
                with torch.no_grad():
                    if meta.mutation_is_shallow_copy_data:
                        torch.ops.aten.shallow_copy_data_(original_inpt, updated_inpt)
                    else:
                        original_inpt.set_(updated_inpt)
                continue
            if meta.mutates_metadata and not meta.mutates_data:
                if self.trace_joint:
                    if not isinstance(updated_inpt, TensorAlias):
                        raise AssertionError(
                            f"expected TensorAlias for updated_inpt, got {type(updated_inpt)}"
                        )
                    updated_inpt = updated_inpt.alias
                # We need to grab the size/stride/storage_offset from the compiled forward,
                # and use that to mutate the metadata of the input
                original_inpt.as_strided_(
                    updated_inpt.size(),
                    updated_inpt.stride(),
                    updated_inpt.storage_offset(),
                )
            else:
                if meta.mutates_data and meta.mutates_metadata:
                    original_inpt.as_strided_(
                        updated_inpt.size(),
                        updated_inpt.stride(),
                        updated_inpt.storage_offset(),
                    )
                else:
                    if not meta.mutates_data:
                        raise AssertionError("expected meta.mutates_data to be True")
                if meta.is_leaf and original_inpt.requires_grad:
                    # We can hit this situation in this case:
                    #   def f(x):
                    #       x.detach().mul_(2)
                    #       return x + 1
                    # AOTAutograd will see a mutation in the above case, and try to
                    # apply a copy_() here, in the epilogue.
                    # But if x required gradients, and is a leaf, then autograd
                    # will yell at us for trying to mutate it.
                    # However, it's only possible to end up in this scenario (like the above)
                    # if all of the mutations to the leaf input were non-autograd-tracking mutations
                    # (aka mutations under no_grad(), or on detached views).
                    # In that case, we fully want to hide the mutation from autograd, so detaching is ok.
                    original_inpt.detach().copy_(updated_inpt)
                else:
                    # Check if we have stream index information for this mutated input
                    if (
                        self.runtime_metadata.mutated_inp_stream_indices is not None
                        and i < len(self.runtime_metadata.mutated_inp_stream_indices)
                        and self.runtime_metadata.mutated_inp_stream_indices[i]
                        is not None
                    ):
                        raise RuntimeError(
                            "Mutations on inputs with user-specified streams are not yet supported. "
                            "See: https://github.com/pytorch/pytorch/issues/172522"
                        )
                    original_inpt.copy_(updated_inpt)

    def _replay_output_aliases(
        self, orig_inputs: dict[int, Tensor], fw_outs: list[Any]
    ) -> Any:
        if self.runtime_metadata.num_outputs_aliased == 0:
            return fw_outs

        # The compiled forward also returned intermediate bases. We don't want to return them to the user.
        expect_num_outputs = (
            len(self.output_handlers) + self.runtime_metadata.num_intermediate_bases
        )
        if len(fw_outs) != expect_num_outputs:
            raise AssertionError(
                f"expected {expect_num_outputs} fw_outs, got {len(fw_outs)}"
            )
        return [
            handler(orig_inputs, fw_outs, out)
            for out, handler in zip(fw_outs, self.output_handlers)
        ]


def _codegen_capture_orig_inputs(
    buf: "PySourceBuilder",
    epilogue_args_idx: tuple[int, ...],
) -> None:
    if epilogue_args_idx:
        idx_str = ", ".join(f"{i}: args[{i}]" for i in epilogue_args_idx)
        buf.emit(f"orig_inputs = {{{idx_str}}}", indent=1)
    else:
        buf.emit("orig_inputs = {}", indent=1)


def _codegen_increment_mutation_versions(
    buf: "PySourceBuilder",
    keep_input_mutations: bool,
    runtime_metadata: ViewAndMutationMeta,
) -> None:
    if (
        keep_input_mutations
        and runtime_metadata.mutated_graph_handled_indices_seen_by_autograd
    ):
        buf.add_global("_increment_version_", torch.autograd.graph.increment_version)
        mut_idx = tuple(runtime_metadata.mutated_graph_handled_indices_seen_by_autograd)
        gen_expr = ", ".join(f"args[{i}]" for i in mut_idx)
        buf.emit(f"_increment_version_(({gen_expr},))", indent=1)


def _codegen_normalize_as_list(
    buf: "PySourceBuilder", var_name: str, *, indent_level: int
) -> None:
    buf.emit(f"if isinstance({var_name}, tuple):", indent=indent_level)
    buf.emit(f"{var_name} = list({var_name})", indent=indent_level + 1)
    buf.emit(f"elif not isinstance({var_name}, list):", indent=indent_level)
    buf.emit(f"{var_name} = [{var_name}]", indent=indent_level + 1)


def _codegen_compiled_fn_invocation(
    buf: "PySourceBuilder",
    trace_joint: bool,
    indices_of_inps_to_detach: list[int],
    disable_amp: bool,
    original_view_input_indices: tuple[int, ...] = (),
) -> None:
    buf.emit("with _first_ctx_():", indent=1)
    call_args = "args"
    # trace_joint is known at codegen time. Only the joint/training path needs
    # forced view replay; inference wrappers should not touch this TLS state.
    if trace_joint:
        if indices_of_inps_to_detach:
            call_args = "args_"
            buf.emit("args_ = list(args)", indent=2)
        for idx in indices_of_inps_to_detach:
            source = f"args_[{idx}]"
            if idx in original_view_input_indices:
                source += "._base"
            buf.emit(
                f"if isinstance(args_[{idx}], torch.Tensor): "
                f"args_[{idx}] = {source}.detach()",
                indent=2,
            )
        buf.emit(
            "prev_view_replay_enabled = torch._C._is_view_replay_enabled()", indent=2
        )
        buf.emit("prev_grad_enabled = torch.is_grad_enabled()", indent=2)
        buf.emit("try:", indent=2)
        buf.emit(
            "if not prev_view_replay_enabled: torch._C._set_view_replay_enabled(True)",
            indent=3,
        )
        buf.emit("if not prev_grad_enabled: torch._C._set_grad_enabled(True)", indent=3)
        buf.emit("_on_before_call_()", indent=3)
        if disable_amp:
            buf.add_global("_DisableAutocast_", torch._C._DisableAutocast)
            buf.emit("with _DisableAutocast_():", indent=3)
            buf.emit(f"all_outs = _compiled_fn_({call_args})", indent=4)
            _codegen_normalize_as_list(buf, "all_outs", indent_level=4)
        else:
            buf.emit(f"all_outs = _compiled_fn_({call_args})", indent=3)
            _codegen_normalize_as_list(buf, "all_outs", indent_level=3)
        buf.emit("finally:", indent=2)
        buf.emit(
            "if not prev_view_replay_enabled: torch._C._set_view_replay_enabled(False)",
            indent=3,
        )
        buf.emit(
            "if not prev_grad_enabled: torch._C._set_grad_enabled(False)", indent=3
        )
    else:
        buf.emit("grad_enabled = torch.is_grad_enabled()", indent=2)
        buf.emit("try:", indent=2)
        buf.emit("if grad_enabled: torch._C._set_grad_enabled(False)", indent=3)
        buf.emit("_on_before_call_()", indent=3)
        if disable_amp:
            buf.add_global("_DisableAutocast_", torch._C._DisableAutocast)
            buf.emit("with _DisableAutocast_():", indent=3)
            buf.emit("all_outs = _compiled_fn_(args)", indent=4)
            _codegen_normalize_as_list(buf, "all_outs", indent_level=4)
        else:
            buf.emit("all_outs = _compiled_fn_(args)", indent=3)
            _codegen_normalize_as_list(buf, "all_outs", indent_level=3)
        buf.emit("finally:", indent=2)
        buf.emit("if grad_enabled: torch._C._set_grad_enabled(True)", indent=3)
    buf.emit("del args", indent=1)


# signatures mirror the _RuntimeForwardEpilogue reference methods
# (_apply_input_mutations / _replay_output_aliases). The codegen'd _alias_fn
# always builds and returns a list, so list[Any] is tighter than the reference's
# -> Any (the early `return fw_outs` path does not exist in the codegen'd fn).
_EpilogueApplyMutationsFn = Callable[[dict[int, Tensor], list[Any]], None]
_EpilogueReplayAliasesFn = Callable[[dict[int, Tensor], list[Any]], list[Any]]


def _codegen_epilogue(
    buf: "PySourceBuilder",
    runtime_metadata: ViewAndMutationMeta,
    apply_mutations_fn: _EpilogueApplyMutationsFn | None,
    replay_aliases_fn: _EpilogueReplayAliasesFn | None,
    num_mutated_runtime_inps: int,
    expected_outs: int,
) -> None:
    buf.emit(f"if len(all_outs) != {expected_outs}:", indent=1)
    buf.emit(
        f'raise AssertionError(f"expected {expected_outs} outputs, '
        f'got {{len(all_outs)}}")',
        indent=2,
    )

    if num_mutated_runtime_inps > 0:
        buf.emit(f"updated_inputs = all_outs[:{num_mutated_runtime_inps}]", indent=1)
        buf.emit(f"fw_outs = all_outs[{num_mutated_runtime_inps}:]", indent=1)
        buf.emit("_apply_mutations_(orig_inputs, updated_inputs)", indent=1)
        buf.add_global("_apply_mutations_", apply_mutations_fn)
    else:
        buf.emit("fw_outs = all_outs", indent=1)

    if runtime_metadata.num_outputs_aliased > 0:
        buf.add_global("_replay_aliases_", replay_aliases_fn)
        buf.emit("ret_outs = _replay_aliases_(orig_inputs, fw_outs)", indent=1)
    else:
        buf.emit("ret_outs = fw_outs", indent=1)

    if runtime_metadata.dynamic_outputs:
        buf.add_global("_mark_dynamic_", mark_dynamo_propagated_dynamic_indices)
        for i, o in enumerate(runtime_metadata.output_info):
            if o.dynamic_dims is not None:
                dims_name = f"_dyn_dims_{i}"
                buf.add_global(dims_name, o.dynamic_dims)
                buf.emit(f"_mark_dynamic_(ret_outs[{i}], {dims_name})", indent=1)

    if runtime_metadata.grad_enabled_mutation is not None:
        buf.emit(
            f"torch._C._set_grad_enabled({runtime_metadata.grad_enabled_mutation!r})",
            indent=1,
        )

    buf.emit("return ret_outs", indent=1)


def _create_runtime_wrapper(
    compiled_fn: Callable[..., Any],
    *,
    runtime_metadata: ViewAndMutationMeta,
    indices_of_inps_to_detach: list[int],
    trace_joint: bool,
    keep_input_mutations: bool,
    disable_amp: bool,
    original_view_input_indices: tuple[int, ...] = (),
    original_view_output_info: dict[int, OutputAliasInfo] | None = None,
) -> Callable[..., Any]:
    compiled_invoker = _RuntimeCompiledFnInvoker(
        compiled_fn=compiled_fn,
        indices_of_inps_to_detach=indices_of_inps_to_detach,
        trace_joint=trace_joint,
        disable_amp=disable_amp,
        original_view_input_indices=original_view_input_indices,
    )
    runtime_epilogue = _RuntimeForwardEpilogue(
        runtime_metadata=runtime_metadata,
        trace_joint=trace_joint,
        keep_input_mutations=keep_input_mutations,
        original_view_input_indices=original_view_input_indices,
        original_view_output_info=original_view_output_info or {},
    )

    # The orchestration closes over these two codegen'd epilogue functions directly
    # (bound into rw_globals as _apply_mutations_ / _replay_aliases_ in _codegen_epilogue).
    # Each stays None when its epilogue step is absent for this graph.
    codegen_apply_mutations: _EpilogueApplyMutationsFn | None = None
    codegen_alias_fn: _EpilogueReplayAliasesFn | None = None

    # Codegen output alias regeneration: emit straight-line code per output
    # with all handler branches resolved at compile time.
    if runtime_metadata.num_outputs_aliased > 0:
        output_handlers = runtime_epilogue.output_handlers
        from .codegen import PySourceBuilder

        buf = PySourceBuilder(
            "_alias_fn",
            args="orig_inputs, fw_outs",
            artifact_name="output_alias_wrapper",
        )
        buf.bind(
            gen_alias_from_base=gen_alias_from_base,
            _unwrap_tensoralias=_unwrap_tensoralias,
        )
        with buf.indent():
            buf.writeline("ret_outs = []")
            for i, handler in enumerate(output_handlers):
                if isinstance(handler, NoopAliasHandler):
                    buf.writeline(f"ret_outs.append(fw_outs[{i}])")
                elif isinstance(handler, IsInputHandler):
                    buf.writeline(f"ret_outs.append(orig_inputs[{handler.base_idx}])")
                elif isinstance(
                    handler, (AliasOfInputHandler, AliasOfIntermediateHandler)
                ):
                    vms_name = buf.bind_value("_vms", handler.view_meta_sequence)
                    out_expr = (
                        f"_unwrap_tensoralias(fw_outs[{i}])"
                        if trace_joint
                        else f"fw_outs[{i}]"
                    )
                    if isinstance(handler, AliasOfInputHandler):
                        base_expr = f"orig_inputs[{handler.base_idx}]"
                    else:
                        base_expr = f"fw_outs[{handler.base_idx}]"
                        if handler._unwrap_aliased_base_tensor is _unwrap_tensoralias:
                            base_expr = f"_unwrap_tensoralias({base_expr})"
                    if handler.replay_under_no_grad:
                        buf.bind(torch=torch)
                        buf.writeline("with torch.no_grad():")
                    with (
                        buf.indent() if handler.replay_under_no_grad else nullcontext()
                    ):
                        buf.writeline(
                            f"ret_outs.append(gen_alias_from_base("
                            f"{base_expr}, {out_expr}, "
                            f"{handler.requires_grad!r}, {vms_name}, "
                            f"replay_views={handler.replay_views!r}))"
                        )
                else:
                    raise AssertionError(
                        f"unhandled output handler type: {type(handler).__name__}"
                    )
            buf.writeline("return ret_outs")

        codegen_alias_fn = typing.cast(_EpilogueReplayAliasesFn, buf.build())

    def record_runtime_wrapper_prologue_enter() -> AbstractContextManager[None] | None:
        if (
            torch.autograd.profiler._is_profiler_enabled
            and dynamo_config.record_runtime_overhead
        ):
            cm = torch._C._profiler._RecordFunctionFast(
                "AOTDispatcher Runtime Wrapper Prologue"
            )
            cm.__enter__()
            return cm
        return None

    def record_runtime_wrapper_prologue_exit(
        cm: AbstractContextManager[None] | None,
    ) -> None:
        if cm is not None:
            cm.__exit__(None, None, None)

    # Codegen mutation epilogue: emit straight-line code per mutated input
    # with all branches resolved at compile time.
    if runtime_metadata.num_mutated_inp_runtime_indices > 0:
        from .codegen import PySourceBuilder

        buf = PySourceBuilder(
            "_apply_mutations",
            args="orig_inputs, updated_inputs",
            artifact_name="mutation_epilogue",
        )
        buf.bind(torch=torch, _unwrap_tensoralias=_unwrap_tensoralias)
        wrote_body = False
        with buf.indent():
            for i, inpt_idx in enumerate(runtime_metadata.mutated_inp_runtime_indices):
                meta = runtime_metadata.input_info[inpt_idx]
                if not meta.mutates_data and not meta.mutates_metadata:
                    continue
                wrote_body = True
                oi = f"orig_inputs[{inpt_idx}]"
                if inpt_idx in original_view_input_indices:
                    oi += "._base"
                ui = f"updated_inputs[{i}]"
                if meta.mutates_storage_metadata:
                    u = buf.fresh_name("_u")
                    if trace_joint:
                        buf.writeline(f"{u} = _unwrap_tensoralias({ui})")
                    else:
                        buf.writeline(f"{u} = {ui}")
                    buf.writeline(f"with torch.no_grad(): {oi}.set_({u})")
                elif meta.mutates_metadata and not meta.mutates_data:
                    u = buf.fresh_name("_u")
                    if trace_joint:
                        buf.writeline(f"{u} = _unwrap_tensoralias({ui})")
                    else:
                        buf.writeline(f"{u} = {ui}")
                    buf.writeline(
                        f"{oi}.as_strided_({u}.size(), {u}.stride(), {u}.storage_offset())"
                    )
                else:
                    if meta.mutates_data and meta.mutates_metadata:
                        buf.writeline(
                            f"{oi}.as_strided_({ui}.size(), {ui}.stride(), {ui}.storage_offset())"
                        )
                    else:
                        if not meta.mutates_data:
                            raise AssertionError(
                                f"expected mutates_data for input {inpt_idx}"
                            )
                    if meta.is_leaf:
                        buf.writeline(
                            f"if {oi}.requires_grad: {oi}.detach().copy_({ui})"
                        )
                        buf.writeline(f"else: {oi}.copy_({ui})")
                    else:
                        has_stream = (
                            runtime_metadata.mutated_inp_stream_indices is not None
                            and i < len(runtime_metadata.mutated_inp_stream_indices)
                            and runtime_metadata.mutated_inp_stream_indices[i]
                            is not None
                        )
                        if has_stream:
                            msg_name = buf.bind_value(
                                "_stream_err",
                                "Mutations on inputs with user-specified streams are not yet supported. "
                                "See: https://github.com/pytorch/pytorch/issues/172522",
                            )
                            buf.writeline(f"raise RuntimeError({msg_name})")
                        else:
                            buf.writeline(f"{oi}.copy_({ui})")
            if not wrote_body:
                buf.writeline("pass")

        codegen_apply_mutations = typing.cast(_EpilogueApplyMutationsFn, buf.build())

    from .codegen import PySourceBuilder

    epilogue_args_idx = runtime_epilogue.epilogue_args_idx
    num_mutated_runtime_inps = runtime_metadata.num_mutated_inp_runtime_indices
    expected_outs = (
        num_mutated_runtime_inps
        + runtime_metadata.num_outputs
        + runtime_metadata.num_intermediate_bases
    )

    buf = PySourceBuilder(
        "_runtime_wrapper",
        args="_compiled_fn_, _first_ctx_, _on_before_call_, args",
        artifact_name="runtime_wrapper_orchestration",
    )
    buf.bind(torch=torch)

    _codegen_capture_orig_inputs(buf, epilogue_args_idx)
    _codegen_increment_mutation_versions(buf, keep_input_mutations, runtime_metadata)
    _codegen_compiled_fn_invocation(
        buf,
        trace_joint,
        indices_of_inps_to_detach,
        disable_amp,
        original_view_input_indices,
    )
    _codegen_epilogue(
        buf,
        runtime_metadata,
        codegen_apply_mutations,
        codegen_alias_fn,
        num_mutated_runtime_inps,
        expected_outs,
    )

    _codegen_runtime_wrapper = buf.build()

    _inner_compiled_fn = compiled_invoker.compiled_fn
    _first_invocation_ctx = compiled_invoker.first_invocation_ctx

    @simple_wraps(_inner_compiled_fn)
    def runtime_wrapper(args: list[Any]) -> Any:
        # Short-circuit eval when not profiling.
        if not torch.autograd.profiler._is_profiler_enabled:
            return _codegen_runtime_wrapper(
                _inner_compiled_fn, _first_invocation_ctx, nothing, args
            )

        cm = record_runtime_wrapper_prologue_enter()
        prologue_exited = False

        def exit_prologue() -> None:
            nonlocal prologue_exited
            if not prologue_exited:
                record_runtime_wrapper_prologue_exit(cm)
                prologue_exited = True

        try:
            result = _codegen_runtime_wrapper(
                _inner_compiled_fn,
                _first_invocation_ctx,
                exit_prologue,
                args,
            )
        finally:
            exit_prologue()
        return result

    # A wrapper rebuilt from a cache entry may run outside the hooks context the
    # graph was compiled (and its hooks inlined) under, so the recorded decision
    # wins over the ambient hooks.
    disable_hooks = runtime_metadata.disable_saved_tensors_hooks
    if disable_hooks is None:
        disable_hooks = _should_disable_saved_tensors_hooks()
    if not (trace_joint and disable_hooks):
        return runtime_wrapper

    @simple_wraps(runtime_wrapper)
    def _runtime_wrapper(*args: Any, **kwargs: Any) -> Any:
        with _disable_saved_tensors_hooks():
            return runtime_wrapper(*args, **kwargs)

    return _runtime_wrapper


# WARNING: this does NOT operate on TraceFn
@dataclass
class FunctionalizedRngRuntimeWrapper(InductorWrapper):
    # TODO: I would love to get rid of this argument, but it's
    # Wrapped pretty tightly around our aot_dispatch_autograd logic.
    # Specifically, tensors_saved_for_backwards_slice's value is both used for calculating indices
    # for setting placeholder strides(which is done before runtime, before this wrapper runs)
    # and for saving tensors for backward (which is done during runtime, after this wrapper runs)
    # So in aot_dispatch_autograd, this wrapper can't edit the set of outs without making one
    # of those two indices incorrect.
    return_new_outs: bool = True

    def pre_compile(
        self,
        fw_module: torch.fx.GraphModule,
        flat_args: list[Any],
        aot_config: AOTConfig,
        *,
        fw_metadata: ViewAndMutationMeta,
    ) -> None:
        if config.functionalize_rng_ops:
            # Update example inputs for the fw_compiler
            fake_mode = detect_fake_mode()
            if fake_mode is None:
                raise AssertionError(
                    "fake_mode must not be None when functionalize_rng_ops is True"
                )
            seed, offset = CUDARngStateHelper.get_torch_state_as_tuple(fake_mode)
            flat_args.extend([seed, offset])
            # We are not clearing flat_args here because
            # 1) There is a check in the debug compiler at the end
            # 2) It does not matter as these are fake tensors

    def post_compile(
        self,
        compiled_fn: Callable[..., Any],
        aot_config: AOTConfig,
        *,
        runtime_metadata: ViewAndMutationMeta,
    ) -> Callable[..., Any]:
        if not runtime_metadata.is_rng_op_functionalized:
            return compiled_fn

        if runtime_metadata.num_outputs_rng_offset != 1:
            raise AssertionError(
                f"expected num_outputs_rng_offset == 1, got {runtime_metadata.num_outputs_rng_offset}"
            )

        from .codegen import PySourceBuilder

        offset_index = runtime_metadata.num_forward_returns
        buf = PySourceBuilder(
            "_functionalized_rng_wrapper",
            args="runtime_args",
            artifact_name="functionalized_rng_wrapper",
        )
        buf.bind(
            _compiled_fn_=compiled_fn,
            _get_rng_state_=CUDARngStateHelper.get_torch_state_as_tuple,
            _set_offset_=CUDARngStateHelper.set_new_offset,
        )
        with buf.indent():
            buf.writeline("seed, offset = _get_rng_state_()")
            buf.writeline("runtime_args.extend([seed, offset])")
            buf.writeline("outs = _compiled_fn_(runtime_args)")
            buf.writeline(f"_set_offset_(outs[{offset_index}])")
            if self.return_new_outs:
                buf.writeline(
                    f"return outs[:{offset_index}] + outs[{offset_index + 1}:]"
                )
            else:
                buf.writeline("return outs")

        inner_fn = buf.build(wrapped_fn=compiled_fn)
        inner_fn._boxed_call = True  # type: ignore[attr-defined]
        return inner_fn

    # Calling convention: If we are running functionalized RNG, then outs consists
    # of (user_outs, rng_offset)
    def _functionalized_rng_runtime_epilogue(
        self,
        metadata: ViewAndMutationMeta,
        outs: Any,
        offset_index: int,
    ) -> Any:
        if metadata.is_rng_op_functionalized:
            if metadata.num_outputs_rng_offset != 1:
                raise AssertionError(
                    f"expected num_outputs_rng_offset == 1, got {metadata.num_outputs_rng_offset}"
                )
            new_rng_offset = outs[offset_index]
            CUDARngStateHelper.set_new_offset(new_rng_offset)
            if self.return_new_outs:
                user_outs = outs[:offset_index] + outs[offset_index + 1 :]
                return user_outs
            else:
                return outs

        return outs


# WARNING: this does NOT operate on TraceFn
@dataclass
class FakifiedOutWrapper(InductorWrapper):
    out_metas: list[torch.Tensor] = field(default_factory=list)
    # TracingContext.fwd_output_strides
    # Generated from actually doing compile
    # NB: an entry is None if it's not a Tensor
    # NB: an inner element may be a SymInt under dynamic shapes
    fwd_output_strides: list[list[IntLikeType] | None] | None = None
    needs_post_compile: bool = True

    def pre_compile(
        self,
        fw_module: fx.GraphModule,  # Must be fw_module from aot_dispatch_*_graph
        flat_args: list[Any],
        aot_config: AOTConfig,
        *,
        fw_metadata: ViewAndMutationMeta,
    ) -> None:
        tracing_context = torch._guards.TracingContext.try_get()
        if tracing_context and tracing_context.fakify_first_call:
            self.out_metas = [
                n.meta["val"] for n in (list(fw_module.graph.nodes)[-1].args[0])
            ]
        else:
            self.needs_post_compile = False

    def _compute_output_meta_with_inductor_strides(self) -> list[torch.Tensor]:
        out = self.out_metas
        fwd_output_strides = self.fwd_output_strides
        if not fwd_output_strides:
            return out

        from torch.fx.experimental.symbolic_shapes import statically_known_true

        for i in range(len(out)):
            if not isinstance(out[i], Tensor):
                continue
            strides = fwd_output_strides[i]
            # fwd_output_strides is best effort by Inductor.  When an output
            # Tensor has unbacked SymInts, Inductor may sometimes be unable
            # to compute what the output stride would be.  If Inductor doesn't
            # have any clear direction on the layout, we don't have to run
            # as_strided.  To repro without this, run:
            #
            # python test/distributed/test_dynamo_distributed.py
            # TestFakeDistributedSingleProc.test_unbacked_symbol_splitting_no_binding
            if strides is None:
                continue
            if all(
                statically_known_true(s1 == s2)
                for s1, s2 in zip(out[i].stride(), strides)
            ):
                continue
            out[i] = out[i].as_strided(out[i].shape, strides)
        return out

    # To be called post compile
    def set_fwd_output_strides(
        self, fwd_output_strides: list[list[IntLikeType] | None]
    ) -> None:
        self.fwd_output_strides = fwd_output_strides

    def post_compile(
        self,
        compiled_fn: Callable[..., Any],
        aot_config: AOTConfig,
        *,
        runtime_metadata: ViewAndMutationMeta,
    ) -> Callable[..., Any]:
        if self.needs_post_compile:
            if self.fwd_output_strides is None:
                raise AssertionError(
                    "fwd_output_strides must not be None when needs_post_compile is True"
                )
            fakified_out = self._compute_output_meta_with_inductor_strides()

            @wraps(compiled_fn)
            def wrapper(runtime_args: list[Any]) -> Any:
                nonlocal fakified_out
                if fakified_out is not None:
                    out = fakified_out
                    fakified_out = None
                    return out
                return compiled_fn(runtime_args)

            return wrapper
        # If we don't need to fakify, we can just return the original compiled function
        return compiled_fn


# This wrapper handles the AOTDispatch runtime logic for tensor subclasses.
# At runtime, we have a compiled function that knows how to operate on the domain of DenseTensor -> DenseTensor,
# But the user might have passed us some tensor subclass inputs (or expect some subclass tensor outputs).
# This function handles the wrapping and unwrapping of tensor subclasses at runtime.
@dataclass
class AOTDispatchSubclassWrapper(CompilerWrapper):
    trace_joint: bool
    fw_only: Callable[..., Any] | None  # Not cached, only used in pre_compile
    maybe_subclass_meta: SubclassMeta | None
    num_fw_outs_saved_for_bw: int | None

    def pre_compile(
        self,
        flat_fn: TraceFn,
        flat_args: list[FxValue],
        flat_args_descs: list[AOTInput],
        aot_config: AOTConfig,
        *,
        fw_metadata: ViewAndMutationMeta,
    ) -> tuple[TraceFn, list[FxValue], list[AOTInput], ViewAndMutationMeta]:
        (new_flat_fn, new_flat_args, new_flat_args_descs, subclass_meta) = (
            aot_dispatch_subclass(
                flat_fn,
                flat_args,
                flat_args_descs,
                is_joint_structure=self.trace_joint,
                meta=fw_metadata,
                fw_only=self.fw_only,  # type: ignore[arg-type]
            )
        )
        self.maybe_subclass_meta = subclass_meta
        return new_flat_fn, new_flat_args, new_flat_args_descs, fw_metadata

    @staticmethod
    def _get_frozen_inp_indices() -> frozenset[int]:
        # fw_compiler_freezing (compile_fx.py) bakes frozen params into the
        # graph and sets their TracingContext.params_flat entries to None
        # before post_compile runs.  We pass these indices to codegen so it
        # can emit straight-line code instead of a runtime None check.
        tc = TracingContext.try_get()
        if tc is None or tc.params_flat is None:
            return frozenset()
        return frozenset(i for i, p in enumerate(tc.params_flat) if p is None)

    def post_compile(
        self,
        compiled_fn: Callable[..., Any],
        aot_config: AOTConfig,
        *,
        runtime_metadata: ViewAndMutationMeta,
    ) -> Callable[..., Any]:
        if self.maybe_subclass_meta is None and not runtime_metadata.act_input_paths:
            return compiled_fn

        from .subclass_codegen import codegen_subclass_wrapper

        inner_fn = codegen_subclass_wrapper(
            compiled_fn=compiled_fn,
            inp_metas=runtime_metadata.subclass_inp_meta,
            out_metas=runtime_metadata.subclass_fw_graph_out_meta,
            num_fw_outs_saved_for_bw=self.num_fw_outs_saved_for_bw,
            frozen_inp_indices=self._get_frozen_inp_indices(),
            act_input_paths=runtime_metadata.act_input_paths,
        )
        inner_fn._boxed_call = True  # type: ignore[attr-defined]
        return inner_fn


@dataclass
class EffectTokensWrapper(CompilerWrapper):
    def post_compile(
        self,
        compiled_fn: Callable[..., Any],
        aot_config: AOTConfig,
        *,
        runtime_metadata: ViewAndMutationMeta,
    ) -> Callable[..., Any]:
        num_tokens = len(runtime_metadata.tokens)
        if num_tokens == 0:
            return compiled_fn

        from .codegen import PySourceBuilder

        buf = PySourceBuilder(
            "_effect_tokens_wrapper",
            args="args",
            artifact_name="effect_tokens_wrapper",
        )
        buf.bind(_compiled_fn_=compiled_fn)
        with buf.indent():
            buf.writeline(f"new_args = [{', '.join(['None'] * num_tokens)}, *args]")
            buf.writeline("args.clear()")
            buf.writeline("outs = _compiled_fn_(new_args)")
            buf.writeline("if outs is None:")
            with buf.indent():
                buf.writeline("return None")
            buf.writeline(f"return outs[{num_tokens}:]")

        inner_fn = buf.build(wrapped_fn=compiled_fn)
        inner_fn._boxed_call = True  # type: ignore[attr-defined]
        return inner_fn


# MOTIVATION:
#
# When tracing functions for future execution, one must be careful not to pass
# in the same input tensor multiple times (e.g., f(x, x), as this can result
# in graphs that are ONLY valid if you later pass a new tensor in exactly the
# same way (e.g., f(y, y)).  (NB: we really mean duplicate; two distinct
# tensors that alias each other is a different situation that is covered by
# aot_dispatch_deduplicated_autograd). Here are two examples:
#
# (1) Suppose you have a function:
#
#   def f(x, y):
#       return x + y
#
# If you make_fx(f)(x, x), you will trace out:
#
#   def f(x, y):
#       return y + y
#
# Oops!
#
# (2) For most tensors x and y, you can compute f's gradient with respect to
# these to inputs by saying torch.autograd.grad(f(x, y), (x, y)).  However,
# if x is y, you will trace out a program that gets incorrect gradients:
#
#   >>> x = torch.randn(1, requires_grad=True)
#   >>> torch.autograd.grad(x + x, (x, x))
#   (tensor([2.]), tensor([2.]))
#
# In other words, the gradient is double-counted.  Deduplicating the arguments
# gives you an appropriate gradient:
#
#   >>> y = torch.randn(1, requires_grad=True)
#   >>> torch.autograd.grad(x + y, (x, y))
#   (tensor([1.]), tensor([1.]))
#
# HOW TO DEDUPLICATE:
#
# There are a few strategies, in order of preference:
#
# 1. For every duplicate argument to the function, detach it into
#    a separate leaf tensor, so that it is no longer duplicated.
#
#       PRO: The resulting compiled graph works for any configuration
#       of duplicated arguments.
#
#       CON: It does not (naively) work if you mutate the metadata of inputs:
#
#           def f(x, y):
#               x.transpose_(0, 1)
#               y.transpose_(0, 2)
#
#           x = torch.randn(2, 3, 4)
#           f(x, x)
#
#       The ordering of the transposes inside f dictates whether or not
#       you get [4, 2, 3] or [3, 4, 2].  This means that you cannot precompute
#       what metadata mutations should get applied to each input; you need to
#       assume they aren't duplicates (what we do today) or preserve
#       the original metadata mutations exactly in order, so that they work
#       for any duplicate configuration.
#
#       CON: It does not (naively) work if you mutate the data of inputs.
#       In particular, leaf tensors that require grad cannot be mutated,
#       this makes it impossible to differentiate with respect to the original
#       base.
#
# 2. For every duplicate argument to the function, remove it, so it is
#    no longer part of the "true" signature:
#
#       PRO: Implemented naively, it still works for metadata/data mutation.
#
#       CON: The resulting compiled graph is duplicate-specialized: it only
#       works if future calls duplicate arguments in exactly the same way.
#       Horribly, Dynamo doesn't guard on this at the moment.  But even if
#       it did, you could still end up recompiling a bunch of each duplicate.
#
# Our strategy is to do (1) if we can, and do (2) otherwise, erroring if
# Dynamo's guards are not enough.  In practice, this seems to cover
# everything.
#
def _guard_view_base(
    builder: Any,
    guard: Any,
    *,
    size: tuple[int | None, ...],
    stride: tuple[int | None, ...],
) -> None:
    graph = builder.check_fn_manager.output_graph
    if graph is None:
        raise AssertionError("view base guards require an output graph")
    graph.input_source_to_sizes_strides[guard.originating_source] = {
        "size": size,
        "stride": stride,
    }
    alias_count = len(builder.no_tensor_aliasing_names)
    builder.TENSOR_MATCH(guard)
    # A hidden base can also be an explicit input or another view's base.
    del builder.no_tensor_aliasing_names[alias_count:]
    del builder.no_tensor_aliasing_sources[alias_count:]
    del builder.no_tensor_aliasing_guard_managers[alias_count:]


@dataclass
class AOTDedupeWrapper(CompilerWrapper):
    keep_arg_mask: list[bool] = field(default_factory=list)
    add_dupe_map: list[int] = field(default_factory=list)
    old_input_metadata: list[InputAliasInfo] = field(default_factory=list)
    needs_post_compile: bool = True
    trace_joint: bool = False
    view_input_metadata: dict[
        int, tuple[tuple[int | None, ...], tuple[int | None, ...]] | None
    ] = field(default_factory=dict)

    # NB: Hot path, avoid set lookups here
    # TODO: Can avoid the zip here too, probably
    def remove_dupe_args(self, args: list[Any]) -> list[Any]:
        return [t for t, keep in zip(args, self.keep_arg_mask) if keep]

    def add_dupe_args(self, args: list[Any]) -> list[Any]:
        return [args[i] for i in self.add_dupe_map]

    def pre_compile(
        self,
        flat_fn: TraceFn,
        flat_args: list[FxValue],
        flat_args_descs: list[AOTInput],
        aot_config: AOTConfig,
        *,
        fw_metadata: ViewAndMutationMeta,
    ) -> tuple[TraceFn, list[FxValue], list[AOTInput], ViewAndMutationMeta]:
        # Record source positions before removing duplicates or introducing bases.
        if (
            aot_config.preserve_tangent_layout
            and self.trace_joint
            and aot_config.aot_autograd_arg_pos_to_source is not None
        ):
            for i, (arg, info) in enumerate(zip(flat_args, fw_metadata.input_info)):
                if (
                    not isinstance(arg, Tensor)
                    or not arg.requires_grad
                    or not info.mutates_data
                    or info.mutates_metadata
                ):
                    continue
                base = arg._base
                if base is None:
                    self.view_input_metadata[i] = None
                else:
                    int(arg.storage_offset())
                    int(base.storage_offset())
                    self.view_input_metadata[i] = (
                        tuple(
                            None if isinstance(s, torch.SymInt) else s
                            for s in base.size()
                        ),
                        tuple(
                            None if isinstance(s, torch.SymInt) else s
                            for s in base.stride()
                        ),
                    )

        # Use information about whether or not flat_fn mutates its arguments
        # or not to handle dupe args

        # Strategy 1: For any input that is not mutated, we can leafify it if we
        # need to remove a duplicate.
        leaf_flat_args: list[FxValue] = []
        leaf_flat_args_descs: list[AOTInput] = []
        args_set = set()
        ok = True

        for i, (a, a_desc) in enumerate(zip(flat_args, flat_args_descs)):
            if not isinstance(a, torch.Tensor):
                leaf_flat_args.append(a)
                leaf_flat_args_descs.append(a_desc)
            elif a not in args_set:
                args_set.add(a)
                leaf_flat_args.append(a)
                leaf_flat_args_descs.append(a_desc)
            elif (
                not fw_metadata.input_info[i].mutates_data
                and not fw_metadata.input_info[i].mutates_metadata
            ):
                leaf_flat_args.append(a.detach().requires_grad_(a.requires_grad))
                leaf_flat_args_descs.append(a_desc)
            else:
                ok = False
                break

        if ok:
            self.needs_post_compile = False
            return flat_fn, leaf_flat_args, leaf_flat_args_descs, fw_metadata

        if requires_subclass_dispatch(leaf_flat_args, fw_metadata):  # type: ignore[arg-type]
            raise RuntimeError(
                """\
        Encountered duplicate inputs that are mutated in the graph, but at least one input/output
        to the graph is a tensor subclass. This is not supported today. You can try to
        remove the aliasing yourself as a workaround, or otherwise file an issue on github."""
            )

        # export path: ban duplicate inputs for now, add later if requested.
        if aot_config.is_export:
            raise RuntimeError(
                f"""\
        Encountered duplicated inputs that are mutated in the graph you are trying to export.
        This functionality is currently not supported. If needed, please file a github issue.

        fw_metadata={str(fw_metadata)}
            """
            )

        # Strategy 2: Duplicate specialization
        #
        # When we have duplicate arguments in a function call, we need to handle them specially.
        # For example, if we have a function call f(a, b, a, c), we need to:
        #
        # 1. Remove duplicates to get a deduplicated list [a, b, c]
        # 2. Compile our function to work with this deduplicated list
        # 3. At runtime, convert incoming arguments with duplicates to the deduplicated form
        # 4. Pass the deduplicated arguments to our compiled function
        #
        # To do this, we need two helper functions:
        #
        # - remove_dupe_args: Converts [a, b, a, c] -> [a, b, c]
        # - add_dupe_args: Converts [a, b, c] -> [a, b, a, c]
        #
        # For our example [a, b, a, c], we track:
        #
        # - seen_args = {a: 0, b: 1, c: 2} (maps each unique arg to its first position)
        # - add_dupe_map = [0, 1, 0, 2] (tells us how to reconstruct the original list)
        # - keep_arg_mask = [True, True, False, True] (tells us which args to keep when deduplicating)

        seen_args: dict[Tensor, int] = {}
        # Implicitly map duped arg position (list index) to de-duped arg position
        keep_arg_mask: list[bool] = []
        add_dupe_map: list[int] = []
        duped_arg_len = len(flat_args)

        j = 0  # index into deduped_flat_args
        for t in flat_args:
            if isinstance(t, torch.Tensor):
                if t in seen_args:
                    keep_arg_mask.append(False)
                    add_dupe_map.append(seen_args[t])
                    continue
                seen_args[t] = j

            keep_arg_mask.append(True)
            add_dupe_map.append(j)
            j += 1
        if len(add_dupe_map) != duped_arg_len:
            raise AssertionError(
                f"Expects add_dupe_map to have length {duped_arg_len} but got {len(add_dupe_map)}"
            )

        self.keep_arg_mask = keep_arg_mask
        self.add_dupe_map = add_dupe_map

        deduped_flat_args = self.remove_dupe_args(flat_args)
        # TODO: instead of arbitrarily removing args, it might be useful to
        # have a record that these were duped, perhaps as a mutable attribute
        # on the kept arg?  Do this if someone needs it
        deduped_flat_args_descs = self.remove_dupe_args(flat_args_descs)

        # Update our input metadata to remove duped input metadata.
        updated_fw_metadata = remove_dupe_metadata(
            fw_metadata, keep_arg_mask, add_dupe_map
        )

        if (
            tracing_context := TracingContext.try_get()
            and aot_config.aot_autograd_arg_pos_to_source
        ):
            # TODO(voz): This structure is 1:1, we could consider an alternate structure like
            # kept_pos:[dupe_arg_pos], however, add_dupe_map is 1:1 so we would need a new structure there,
            # which feels like needless complexity for a tiny bit of efficiency at this point.
            for dupe_arg_pos, (kept_pos, keep_arg) in enumerate(
                zip(add_dupe_map, keep_arg_mask)
            ):
                if not keep_arg:
                    dupe_arg_source = aot_config.aot_autograd_arg_pos_to_source[
                        dupe_arg_pos
                    ]
                    kept_arg_source = aot_config.aot_autograd_arg_pos_to_source[
                        kept_pos
                    ]
                    tracing_context.guards_context.aotautograd_guards.append(  # type: ignore[attr-defined]
                        DuplicateInputs(kept_arg_source, dupe_arg_source)
                    )

        @simple_wraps(flat_fn)
        def wrapped_flat_fn(
            *args: FxValue,
        ) -> tuple[list[FxValue], list[AOTOutput]]:
            outs, out_descs = call_and_expect_output_descs(
                flat_fn,
                self.add_dupe_args(args),  # type: ignore[arg-type]
            )
            return outs, out_descs

        if config.debug_assert:
            ref_fw_metadata = run_functionalized_fw_and_collect_metadata(
                without_output_descs(wrapped_flat_fn),
                flat_args_descs=deduped_flat_args_descs,
                static_input_indices=aot_config.static_input_indices,
                keep_input_mutations=fw_metadata.keep_input_mutations,
            )(*deduped_flat_args)
            if ref_fw_metadata != updated_fw_metadata:
                raise AssertionError(
                    f"ref_metadata={str(ref_fw_metadata)}, actual_metadata={str(updated_fw_metadata)}"
                )

        return (
            wrapped_flat_fn,
            deduped_flat_args,
            deduped_flat_args_descs,
            updated_fw_metadata,
        )

    def post_compile(
        self,
        compiled_fn: Callable[..., Any],
        aot_config: AOTConfig,
        *,
        runtime_metadata: ViewAndMutationMeta,
    ) -> Callable[..., Any]:
        if self.view_input_metadata and aot_config.aot_autograd_arg_pos_to_source:
            from torch._dynamo.guards import GuardBuilder, install_guard
            from torch._dynamo.source import AttrSource, CallFunctionNoArgsSource

            if TracingContext.try_get() is not None:
                for i, metadata in self.view_input_metadata.items():
                    caller = aot_config.aot_autograd_arg_pos_to_source[i]
                    if caller is None:
                        continue
                    source = AttrSource(caller, "_base")
                    install_guard(source.make_guard(GuardBuilder.TYPE_MATCH))
                    install_guard(
                        AttrSource(caller, "is_leaf").make_guard(
                            GuardBuilder.EQUALS_MATCH
                        )
                    )
                    if metadata is None:
                        continue
                    size, stride = metadata
                    install_guard(
                        source.make_guard(
                            functools.partial(
                                _guard_view_base, size=size, stride=stride
                            )
                        )
                    )
                    install_guard(
                        AttrSource(source, "is_leaf").make_guard(
                            GuardBuilder.EQUALS_MATCH
                        )
                    )
                    for owner, attr in (
                        (source, "is_contiguous"),
                        (source, "storage_offset"),
                        (caller, "storage_offset"),
                    ):
                        install_guard(
                            CallFunctionNoArgsSource(
                                AttrSource(owner, attr)
                            ).make_guard(GuardBuilder.EQUALS_MATCH)
                        )

        if not self.needs_post_compile:
            return compiled_fn

        keep_indices = [i for i, keep in enumerate(self.keep_arg_mask) if keep]
        idx_list = ", ".join(f"args[{i}]" for i in keep_indices)
        from .codegen import PySourceBuilder

        buf = PySourceBuilder("inner_fn", args="args", artifact_name="dedup_wrapper")
        buf.bind(compiled_fn=compiled_fn)
        with buf.indent():
            buf.writeline(f"deduped_args = [{idx_list}]")
            buf.writeline("args.clear()")
            buf.writeline("return compiled_fn(deduped_args)")

        wrapped_compiled_fn: Callable[..., Any] = buf.build(  # type: ignore[assignment]
            wrapped_fn=compiled_fn
        )

        wrapped_compiled_fn._boxed_call = True  # type: ignore[attr-defined]

        # This can be uncommented when we properly guard for duplicates,
        # but right now we must not do it.
        # if not config.debug_assert:
        #     return wrapped_compiled_fn

        @wraps(wrapped_compiled_fn)
        def debugged_compiled_fn(args: list[Any]) -> Any:
            # Test that the computed remove/add arg functions are an inverse
            new_args = self.add_dupe_args(self.remove_dupe_args(args))
            seen: dict[Any, None] = {}
            for i, (x, y) in enumerate(zip(new_args, args)):
                seen[y] = None
                if x is not y:
                    raise AssertionError(
                        format_guard_bug_msg(
                            aot_config,
                            f"{describe_input(i, aot_config)} would be a duplicate of "
                            f"{describe_input(self.add_dupe_map[i], aot_config)}",
                        )
                    )
            # This is only an error if there is metadata mutation on both of
            # the duped arguments; in this case, we need to know what order
            # the metadata mutation applies in.  You'll get the correct result
            # otherwise, because a graph that assumes distinct inputs works if
            # you dupe the inputs (the gradient contributions from each input
            # will get summed up appropriately.)
            #
            # TODO: work out how to setup this assert correctly
            """
            assert len(seen) == unique_args, format_guard_bug_msg(aot_config,
                f"there would be {unique_args} distinct arguments"
            )
            """
            return wrapped_compiled_fn(args)

        debugged_compiled_fn._boxed_call = True  # type: ignore[attr-defined]

        return debugged_compiled_fn


# This layer handles the situation where you have two inputs that alias each other,
# and one of the inputs is mutated.
# We need to take special care to ensure that the mutation is applied to the other aliases in the graph.
#
# pre-condition: AOTDedupWrapper has already run.
# (This function will in theory work if there are duplicate args.
# However, the synthetic base code path is a bit sub-optimal, and running with dupe'd inputs
# would cause us to hit that path more frequently).
@dataclass
class AOTSyntheticBaseWrapper(CompilerWrapper):
    # Currently, the only reason we need to plumb this bool is because
    # the synthetic base code prohibits more cases in the autograd case than the inference case.
    trace_joint: bool  # TODO: refactor trace_joint
    # Indices of the inputs that the joint trace found mutated in the backward
    # while overlapping another input; merge_view_inputs treats them as mutated.
    inputs_mutated_in_bw: list[int] = field(default_factory=list)
    needs_post_compile: bool = True
    aliased_arg_idx_with_metadata_mutations: list[int] = field(default_factory=list)
    base_groups: dict[int, list[int]] = field(
        default_factory=lambda: collections.defaultdict(list)
    )
    other_arg_indices: list[int] = field(default_factory=list)
    # Source indices (into aot_config.aot_autograd_arg_pos_to_source) of aliased
    # inputs whose concrete int storage_offset is baked into synthetic-base views.
    # Reused in post_compile so both cache misses and AOTAutogradCache hits
    # install Dynamo STORAGE_OFFSET guards.
    concrete_storage_offset_source_indices: list[int] = field(default_factory=list)
    input_output_indices: dict[int, int] = field(default_factory=dict)
    original_view_output_info: dict[int, OutputAliasInfo] = field(default_factory=dict)
    original_view_output_recipes: dict[int, SymbolicViewMetaRecipe] = field(
        default_factory=dict
    )

    def _install_synthetic_base_storage_offset_guards(
        self,
        aot_config: AOTConfig,
    ) -> None:
        # When aliased inputs are merged into a synthetic base, gen_alias_from_base
        # bakes concrete int storage offsets into as_strided / as_strided_scatter.
        # Dynamo's TENSOR_MATCH guard does not check storage_offset, so guard it
        # explicitly to avoid reusing a cached graph across different overlap geometries.
        sources = aot_config.aot_autograd_arg_pos_to_source
        if (
            not self.concrete_storage_offset_source_indices
            or TracingContext.try_get() is None
            or not sources
        ):
            return

        from torch._dynamo.guards import GuardBuilder, install_guard
        from torch._dynamo.source import (
            is_constant_source,
            TensorProperty,
            TensorPropertySource,
        )

        for source_idx in self.concrete_storage_offset_source_indices:
            if source_idx >= len(sources):
                continue
            source = sources[source_idx]
            if (
                source is None
                or not source.subguards_allowed()
                or is_constant_source(source)
            ):
                continue
            install_guard(
                TensorPropertySource(source, TensorProperty.STORAGE_OFFSET).make_guard(
                    GuardBuilder.EQUALS_MATCH
                ),
                recompile_hint="storage_offset changed for aliased mutated input",
            )

    @property
    def original_view_input_indices(self) -> tuple[int, ...]:
        return tuple(idx for idx, group in self.base_groups.items() if len(group) == 1)

    def pre_compile(
        self,
        flat_fn: TraceFn,
        flat_args: list[FxValue],
        flat_args_descs: list[AOTInput],
        aot_config: AOTConfig,
        *,
        fw_metadata: ViewAndMutationMeta,
        source_to_deduped_arg: dict[str, int] | None = None,
    ) -> tuple[Callable[..., Any], list[FxValue], list[AOTInput], ViewAndMutationMeta]:
        is_inference = not self.trace_joint
        (
            flat_args_with_synthetic_bases,
            flat_args_descs_with_synthetic_bases,
            synthetic_base_info,
        ) = merge_view_inputs(
            aot_config,
            flat_args,
            flat_args_descs,
            fw_metadata.input_info,
            is_inference=is_inference,
            inputs_mutated_in_bw=self.inputs_mutated_in_bw,
            allow_singleton_view=not requires_subclass_dispatch(
                typing.cast(FakifiedFlatArgs, flat_args), fw_metadata
            ),
        )

        # Happy path: we don't need synthetic bases
        if synthetic_base_info is None:
            self.needs_post_compile = False
            return flat_fn, flat_args, flat_args_descs, fw_metadata

        # export path: ban synthetic bases for now, add later if requested.
        if requires_subclass_dispatch(flat_args, fw_metadata):  # type: ignore[arg-type]
            raise RuntimeError(
                """\
        Encountered aliased inputs that are mutated in the graph, but at least one input/output
        to the graph is a tensor subclass. This is not supported today. You can try to
        remove the aliasing yourself as a workaround, or otherwise file an issue on github."""
            )

        if aot_config.is_export:
            raise RuntimeError(
                f"""\
        Encountered aliased inputs that are mutated in the graph you are trying to export.
        This functionality is currently not supported. If needed, please file a github issue.

        synthetic_base_info={str(synthetic_base_info)}

        fw_metadata={str(fw_metadata)}
                """
            )

        if len(fw_metadata.input_info) != len(synthetic_base_info):
            raise AssertionError(
                f"expected len(fw_metadata.input_info) == len(synthetic_base_info), "
                f"got {len(fw_metadata.input_info)} != {len(synthetic_base_info)}"
            )

        # Keep returned input objects across the synthetic calling convention.
        for output_idx, info in enumerate(fw_metadata.output_info):
            if info.output_type == OutputType.is_input:
                if info.base_idx is None:
                    raise AssertionError("returned input must have an input index")
                self.input_output_indices[output_idx] = info.base_idx

        # Update our forward metadata to take synthetic bases into account
        (
            fw_metadata_updated,
            aliased_arg_idx_with_metadata_mutations,
        ) = create_synthetic_base_metadata(
            fw_metadata,
            synthetic_base_info,
            flat_args,
            flat_args_with_synthetic_bases,
            flat_args_descs_with_synthetic_bases,
        )
        # Pre-compute base_groups and other_arg_map from
        # synthetic_base_info so the post_compile codegen can emit a
        # wrapper without calling merge_view_inputs at runtime.
        #
        # other_arg_entries collects (new_idx, orig_idx) pairs so we can
        # sort by new_idx -- the position in the post-merge calling
        # convention (bases ++ others).  merge_view_inputs puts
        # non-tensor args before non-aliased tensor args, so iterating
        # by orig_idx alone would produce a wrong order when non-tensors
        # are interleaved with tensors.
        other_arg_entries: list[tuple[int, int]] = []
        for orig_idx, entry in enumerate(synthetic_base_info):
            if isinstance(entry, int):
                other_arg_entries.append((entry, orig_idx))
            else:
                base_idx, _ = entry
                self.base_groups[base_idx].append(orig_idx)
        other_arg_entries.sort()
        self.other_arg_indices = [orig_idx for _, orig_idx in other_arg_entries]
        for output_idx, info in enumerate(fw_metadata.output_info):
            if info.output_type not in (OutputType.is_input, OutputType.alias_of_input):
                continue
            if info.base_idx is None:
                raise AssertionError("input alias must have an input index")
            entry = synthetic_base_info[info.base_idx]
            if not isinstance(entry, tuple) or len(self.base_groups[entry[0]]) != 1:
                continue
            vms = info.view_meta_sequence
            if vms is not None and any(vm.has_symbolic_inputs for vm in vms.sequence):
                if info.output_type != OutputType.alias_of_input:
                    raise AssertionError(
                        "symbolic native replay requires an input alias"
                    )
                recipe = _make_symbolic_view_meta_recipe(
                    vms.sequence,
                    flat_args,
                    source_to_deduped_arg or {},
                    base_idx=info.base_idx,
                    requires_grad=info.requires_grad,
                )
                if recipe is not None:
                    self.original_view_output_recipes[output_idx] = recipe
                    continue
                vms = None
            self.original_view_output_info[output_idx] = replace(
                info, base_idx=entry[0], view_meta_sequence=vms
            )

        self.concrete_storage_offset_source_indices = []
        for group in self.base_groups.values():
            for orig_idx in group:
                view_tensor = flat_args[orig_idx]
                if not isinstance(view_tensor, Tensor) or not isinstance(
                    view_tensor.storage_offset(), int
                ):
                    continue
                desc = flat_args_descs[orig_idx]
                source_idx = (
                    desc.idx + aot_config.num_params_buffers
                    if isinstance(desc, PlainAOTInput)
                    else orig_idx
                )
                self.concrete_storage_offset_source_indices.append(source_idx)

        self.aliased_arg_idx_with_metadata_mutations = (
            aliased_arg_idx_with_metadata_mutations
        )
        replay_views = config.view_replay_for_aliased_outputs

        def _unpack_synthetic_bases(primals: tuple[Any, ...]) -> list[Any]:
            f_args_inner = []
            # pyrefly: ignore [not-iterable]
            for inner_idx_or_tuple in synthetic_base_info:
                if isinstance(inner_idx_or_tuple, int):
                    f_args_inner.append(primals[inner_idx_or_tuple])
                else:
                    inner_base_idx, view_tensor = inner_idx_or_tuple
                    base = primals[inner_base_idx]
                    view_arg = gen_alias_from_base(
                        base,
                        view_tensor,
                        view_tensor.requires_grad,
                        replay_views=replay_views,
                    )
                    f_args_inner.append(view_arg)
            return f_args_inner

        @simple_wraps(flat_fn)
        def wrapped_flat_fn(*args: Any) -> Any:
            unpacked_args = _unpack_synthetic_bases(args)
            # This is a bit subtle. The goal of this entire function (aot_dispatch_synthetic_bases)
            # is to relieve the downstream logic from having to reason about mutations on inputs that alias
            # each other, by replacing aliased inputs with a synthetic base.
            # One area where this breaks down a bit however is if one of those aliased inputs
            # experienced a metadata mutation.
            # We are now obligated to reapply the metadata mutation directly to the user's input;
            # it isn't enough to apply mutations back to the synthetic base in the downstream logic.
            #
            # The way we handle this is by pretending that those aliased inputs that experience metadata mutations
            # are additional outputs in the user's forward function.
            # The downstream logic will just treat these as "user outputs that alias inputs".
            # However, we will manually grab them at runtime here, use them to reapply the metadata mutation
            # to the user inputs, and not return them to the user.
            aliased_args_with_metadata_mutations = [
                x
                for i, x in enumerate(unpacked_args)
                if i in self.aliased_arg_idx_with_metadata_mutations
            ]
            out, out_descs = call_and_expect_output_descs(flat_fn, unpacked_args)  # type: ignore[arg-type]
            if len(aliased_args_with_metadata_mutations) > 0:
                # TODO: record more detailed desc information here
                return (*out, *aliased_args_with_metadata_mutations), (
                    *out_descs,
                    *(
                        [
                            MetadataMutationAOTOutput(i)
                            for i in range(
                                len(self.aliased_arg_idx_with_metadata_mutations)
                            )
                        ]
                    ),
                )
            else:
                return out, out_descs

        if config.debug_assert:
            ref_fw_metadata = run_functionalized_fw_and_collect_metadata(
                without_output_descs(wrapped_flat_fn),
                flat_args_descs=flat_args_descs_with_synthetic_bases,
                static_input_indices=aot_config.static_input_indices,
                keep_input_mutations=fw_metadata.keep_input_mutations,
            )(*flat_args_with_synthetic_bases)
            if ref_fw_metadata != fw_metadata_updated:
                raise AssertionError(
                    f"ref_metadata={pprint.pformat(partial_flatten_asdict(ref_fw_metadata))}, "
                    f"\nactual_metadata={pprint.pformat(partial_flatten_asdict(fw_metadata_updated))}"
                )
        return (
            wrapped_flat_fn,
            flat_args_with_synthetic_bases,
            flat_args_descs_with_synthetic_bases,
            fw_metadata_updated,
        )

    def post_compile(
        self,
        compiled_fn: Callable[..., Any],
        aot_config: AOTConfig,
        *,
        runtime_metadata: ViewAndMutationMeta,
    ) -> Callable[..., Any]:
        if not self.needs_post_compile:
            return compiled_fn

        self._install_synthetic_base_storage_offset_guards(aot_config)

        from .codegen import PySourceBuilder

        base_groups = self.base_groups
        other_indices = self.other_arg_indices

        num_bases = len(base_groups)
        aliased_meta_mut_indices = self.aliased_arg_idx_with_metadata_mutations
        num_meta_mut = len(aliased_meta_mut_indices)

        buf = PySourceBuilder(
            "_synthetic_base_wrapper",
            args="args",
            artifact_name="synthetic_base_wrapper",
        )
        buf.bind(torch=torch, _compiled_fn_=compiled_fn)
        if self.original_view_output_recipes:
            buf.bind(
                _construct_view_sequences_=_build_symbolic_view_meta_constructor(
                    self.original_view_output_recipes
                ),
                _replay_symbolic_view_meta_=_replay_symbolic_view_meta,
            )

        with buf.indent():
            if self.original_view_output_recipes:
                view_inputs = ", ".join(
                    f"{idx}: args[{recipe.base_idx}]"
                    for idx, recipe in self.original_view_output_recipes.items()
                )
                buf.writeline("_view_grad_enabled = torch.is_grad_enabled()")
                buf.writeline("_view_sequences = _construct_view_sequences_(args)")
                buf.writeline(f"_view_inputs = {{{view_inputs}}}")
            buf.writeline(f"_bases = [None] * {num_bases}")
            for base_idx in sorted(base_groups):
                group = base_groups[base_idx]
                first_orig = group[0]
                if len(group) == 1:
                    indices_check = f"args[{first_orig}]._base is not None"
                    base_expr = f"args[{first_orig}]"
                else:
                    indices_str = ", ".join(str(i) for i in group)
                    indices_check = (
                        f"any(args[_i]._base is not None for _i in [{indices_str}])"
                    )
                    base_expr = f"next(args[_i]._base for _i in [{indices_str}] if args[_i]._base is not None)"
                buf.writeline(f"if {indices_check}:")
                with buf.indent():
                    buf.writeline(f"_bases[{base_idx}] = {base_expr}")
                buf.writeline("else:")
                with buf.indent():
                    buf.writeline(
                        f"_b = torch.empty((0,), dtype=args[{first_orig}].dtype, device=args[{first_orig}].device)"
                    )
                    buf.writeline(f"_b.set_(args[{first_orig}].untyped_storage())")
                    buf.writeline(f"_bases[{base_idx}] = _b")

            other_items = ", ".join(f"args[{orig}]" for orig in other_indices)
            buf.writeline(f"_new_args = _bases + [{other_items}]")

            if num_meta_mut > 0:
                meta_items = ", ".join(f"args[{i}]" for i in aliased_meta_mut_indices)
                buf.writeline(f"_meta_mut = [{meta_items}]")

            if self.input_output_indices:
                input_outs = ", ".join(
                    f"{output_idx}: args[{input_idx}]"
                    for output_idx, input_idx in self.input_output_indices.items()
                )
                buf.writeline(f"_input_outs = {{{input_outs}}}")

            buf.writeline("args.clear()")
            buf.writeline("_outs = _compiled_fn_(_new_args)")

            if num_meta_mut > 0:
                # Handles metadata mutations on inputs that were merged into
                # synthetic bases (create_synthetic_base_metadata hides these
                # from the normal tracking by forcing mutates_metadata=False
                # on the base).  Metadata mutations on non-aliased inputs are
                # handled separately by _apply_input_mutations in the runtime
                # epilogue.
                buf.writeline(f"_mut_inps = _outs[-{num_meta_mut}:]")
                buf.writeline(f"_user_outs = _outs[:-{num_meta_mut}]")
                buf.writeline("for _inp, _mi in zip(_meta_mut, _mut_inps):")
                with buf.indent():
                    buf.writeline(
                        "_inp.as_strided_(_mi.size(), _mi.stride(), _mi.storage_offset())"
                    )
                buf.writeline("_outs = _user_outs")

            if self.input_output_indices:
                buf.writeline("_outs = list(_outs)")
                buf.writeline("for _idx, _inp in _input_outs.items():")
                with buf.indent():
                    buf.writeline("_outs[_idx] = _inp")
            if self.original_view_output_recipes:
                buf.writeline("_outs = list(_outs)")
                buf.writeline("with torch.set_grad_enabled(_view_grad_enabled):")
                with buf.indent():
                    for idx, recipe in self.original_view_output_recipes.items():
                        buf.writeline(
                            f"_outs[{idx}] = _replay_symbolic_view_meta_("
                            f"_view_inputs[{idx}], _outs[{idx}], "
                            f"{recipe.requires_grad!r}, _view_sequences[{idx}])"
                        )
            buf.writeline("return _outs")

        inner_fn = buf.build(wrapped_fn=compiled_fn)
        inner_fn._boxed_call = True  # type: ignore[attr-defined]
        return inner_fn


def _can_project_input_view(view: Tensor) -> bool:
    """Prove that gathering its base gradient inverts this view's backward."""
    from torch._prims_common import K
    from torch.fx.experimental.symbolic_shapes import guard_or_false

    base = view._base
    if base is None:
        return False
    if view.is_neg() != base.is_neg() or view.is_conj() != base.is_conj():
        return False
    span = 1
    for size, stride in sorted(map(K, view.size(), view.stride())):
        if guard_or_false(size == 1):
            continue
        if not guard_or_false(size > 0) or not guard_or_false(stride >= span):
            return False
        span += (size - 1) * stride
    offset = view.storage_offset() - base.storage_offset()
    return guard_or_false(offset >= 0) and guard_or_false(offset + span <= base.numel())


# Note [Handling mutations on an input that aliases other inputs]
# The easiest example to show-case this edge case is here:
#
# def f(a, b):
#     a.mul_(2)
#     out = a + b
#     return out
# b = torch.ones(...)
# a = b.view(-1)
# f(a, b)
#
# In this situation, if a and b happened to be aliased, we need to trace something different!
# Suppose we had b = a.view(-1)
# (In this case, that means that `a._base is b`)
#
# We need to ensure that the aliasing relationship between a and b is preserved.
# We do that detecting the specific situation above (mutate an input that aliases another input),
# and when we do that, we create a synthetic base argument. Then inside of the traced forward,
# we regenerate a and b off of that base.
# The complete example of the transformed function looks like this:
#
# // The traced forward takes in a synthetic base, and regenerates the aliased inputs as views
# // We could consider getting view-replay support here to minimize as_strided_scatter ops in the graph
# def traced_forward(base):
#     a = base.as_strided(...)
#     b = base.as_strided(...)
#     a_updated = a.mul(2)
#     base_updated = torch.as_strided_scatter(base, a_updated, ...)
#     b_updated = base_updated.as_strided(...)
#     out = a_updated + b_updated
#     return a_updated, out
#
# def compiled_fn(a, b):
#     // we detect that a is the "differentiable base" here
#     base = a
#     // In other situations, we might do either:
#     // (1) a and b are both views off of some larger differentiable base
#     //     assert a._base is b._base and a._base is not None
#     //     base = a._base
#     // (2) a and b both don't require gradients. Create a base from the storage
#     //     assert a._base is None and b._base is None
#     //     base = torch.Tensor(a.storage())
#     a_updated, out = traced_forward(base)
#     a.copy_(a_updated)
#     return out
#
# This function:
# (1) Merges input views into a synthetic base argument, when any of those input views are mutated
# (2) Returns metadata telling the autograd.Function how to modify their arguments properly,
#     to respect the new calling convention.
#
# The calling convention is as follows.
# Any inputs that were originally views of one another get yanked, and replaced with a synthetic base.
# The argument list ordering goes [base1, ..., baseN], [arg1, ..., argN],
# Where the ordering of the bases is determined from the ordering of the original view args.
# baseA will come before baseB if the earliest original argument coming from baseA
# showed up earlier in the argument list than the earliest original argument coming from baseB.
#
# Example, given some tensors a, b, c, d
# call site:
#   f(a, c.view(-1), b.view(-1), b, c, d)
# Modified argument list:
#   c_base comes first because the first c view came earlier in arg list than the first b view
#   a and d still show up in the modified arg list, but b and c don't- they're regenerated from their bases
#   b_base = torch.Tensor(b.storage())
#   c_base = torch.Tensor(c.storage())
#   f(c_base, b_base, a, d)
def merge_view_inputs(
    aot_config: AOTConfig,
    fwd_inputs: list[Any],
    # This is None when called at runtime from post_compile closure
    fwd_inputs_descs: list[AOTInput] | None,
    mutated_input_info: list[InputAliasInfo],
    *,
    # The autograd case currently has more restrictions than the inference case.
    is_inference: bool,
    inputs_mutated_in_bw: list[int],
    allow_singleton_view: bool = True,
) -> tuple[list[Any], list[AOTInput], list[int | tuple[int, torch.Tensor]] | None]:
    if fwd_inputs_descs is None:
        fwd_inputs_descs = [DummyAOTInput(i) for i in range(len(fwd_inputs))]

    def _are_differentiable_views(view1: torch.Tensor, view2: torch.Tensor) -> bool:
        if view1 is view2:
            return True
        if view1._base is None and view2._base is None:
            return False
        if view1._base is view2._base or view1._base is view2 or view1 is view2._base:
            return True
        return False

    def _same_dtype_views(view1: torch.Tensor, view2: torch.Tensor) -> bool:
        if view1.dtype != view2.dtype:
            return False
        if view1._base is not None and view1.dtype != view1._base.dtype:
            return False
        if view2._base is not None and view2.dtype != view2._base.dtype:
            return False
        return True

    def _format_input(idx: int) -> str:
        if (
            aot_config.aot_autograd_arg_pos_to_source is not None
            and idx < len(aot_config.aot_autograd_arg_pos_to_source)
            and aot_config.aot_autograd_arg_pos_to_source[idx] is not None
        ):
            source = aot_config.aot_autograd_arg_pos_to_source[idx]
            name = getattr(source, "local_name", source.name)
        else:
            name = fwd_inputs_descs[idx].expr()
        return f"input {idx} ({name})"

    def _synthetic_base_error(
        aliased_input_indices: list[int], non_none_bases: list[tuple[int, Tensor]]
    ) -> str | None:
        # These checks are transitive, so we don't need to check every pair.
        for idx1, idx2 in zip(
            aliased_input_indices, aliased_input_indices[1:], strict=False
        ):
            view1 = fwd_inputs[idx1]
            view2 = fwd_inputs[idx2]
            # The "inputs that are aliased but have different differentiable bases" case
            # is more complicated and hopefully pretty rare. Not currently handled.
            if not is_inference and not _are_differentiable_views(view1, view2):
                return (
                    f"aot_autograd() does not yet handle non-differentiable view input mutations. "
                    f"{_format_input(idx1)} and {_format_input(idx2)} share storage but are "
                    f"not differentiable views of each other."
                )
            # Regenerating views when reinterpreting complex / real tensors seems non-trivial,
            # not handling for now
            if not _same_dtype_views(view1, view2):
                return "aot_autograd() does not yet handle input mutations on views with different dtypes."
        if not non_none_bases:
            return None
        i, base = non_none_bases[0]
        for j, other_base in non_none_bases[1:]:
            if other_base is not base:
                return (
                    f"aot_autograd() does not yet handle non-differentiable view input mutations. "
                    f"Aliased inputs share storage but have different autograd ._base tensors: "
                    f"{_format_input(i)} and {_format_input(j)} have ._base fields that point to different tensors."
                )
        none_base_indices = [
            k for k in aliased_input_indices if fwd_inputs[k]._base is None
        ]
        if any(fwd_inputs[k] is not base for k in none_base_indices):
            has_base_names = [_format_input(k) for k, _ in non_none_bases]
            none_base_names = [_format_input(k) for k in none_base_indices]
            return (
                f"aot_autograd() does not yet handle non-differentiable view input mutations. "
                f"Aliased inputs share storage but have mixed autograd ._base states: "
                f"{has_base_names} have ._base set, while "
                f"{none_base_names} have ._base=None (and are not the synthetic base)."
            )
        return None

    if len(fwd_inputs) != len(mutated_input_info):
        raise AssertionError(
            f"expected len(fwd_inputs) == len(mutated_input_info), "
            f"got {len(fwd_inputs)} != {len(mutated_input_info)}"
        )
    mutates_data = [info.mutates_data for info in mutated_input_info]
    fw_mutates_data = any(mutates_data)
    for i in inputs_mutated_in_bw:
        mutates_data[i] = True
    if not any(mutates_data):
        # Return early when there are no mutations.
        return fwd_inputs, fwd_inputs_descs, None
    # Read once, so the two overlap guards below agree on it.
    use_partition_guard = _use_storage_overlap_partition_guard()

    storage_ref_to_idx: dict[StorageWeakRef, list[int]] = collections.defaultdict(list)
    # pyrefly: ignore [implicit-any]
    base_args = []
    # pyrefly: ignore [implicit-any]
    other_args = []
    base_args_descs = []
    other_args_descs = []
    for i, (inpt, source) in enumerate(zip(fwd_inputs, fwd_inputs_descs)):
        if isinstance(inpt, Tensor):
            storage_ref = StorageWeakRef(inpt.untyped_storage())
            storage_ref_to_idx[storage_ref].append(i)
        else:
            other_args.append(inpt)
            other_args_descs.append(source)
    # Note [Synthetic Base Info Metadata]
    # This list contains metadata that tells you what the i'th argument in the inner calling convention should be.
    # It's either:
    # - another int (corresponding to the index in the argument list of the element from the outer calling convention)
    # - idx, view_tensor, where we can generate the new output with view_tensor._view_func(old_args[idx])
    #   idx corresponds to which synthetic base from the outer calling context to view
    inner_calling_convention_meta: dict[int, int | tuple[int, torch.Tensor]] = {}
    for aliased_input_indices in storage_ref_to_idx.values():
        input_view = fwd_inputs[aliased_input_indices[0]]
        singleton_view = (
            len(aliased_input_indices) == 1
            and allow_singleton_view
            and not is_inference
            and aot_config is not None
            and aot_config.preserve_tangent_layout
            # The caller/base relationship must be guarded by Dynamo.
            and aot_config.aot_autograd_arg_pos_to_source is not None
            and input_view.requires_grad
            and not input_view.is_leaf
            and input_view._base is not None
            and input_view._base.is_contiguous()
            and input_view._base.requires_grad
            and input_view.dtype == input_view._base.dtype
            and not mutated_input_info[aliased_input_indices[0]].mutates_metadata
            and (
                mutated_input_info[
                    aliased_input_indices[0]
                ].mutations_under_no_grad_or_inference_mode
                or mutated_input_info[
                    aliased_input_indices[0]
                ].mutations_hidden_from_autograd
            )
            and _can_project_input_view(input_view)
        )
        if (len(aliased_input_indices) <= 1 and not singleton_view) or not any(
            # We only care about mutations that affect all aliases,
            # so metadata mutations on an input doesn't require us to do synthetic base handling.
            mutates_data[inpt_idx]
            for inpt_idx in aliased_input_indices
        ):
            other_args.extend(
                fwd_inputs[curr_idx] for curr_idx in aliased_input_indices
            )
            other_args_descs.extend(
                fwd_inputs_descs[curr_idx] for curr_idx in aliased_input_indices
            )
            continue

        # Here, we attempt to do a more complicated check to detect false aliasing
        # (e.g. if all the tensors have the same storage, but don't actually overlap)
        # In theory, we could have a large group of tensors that all share storages, where only *some* of them
        # have overlapping memory.
        # I don't bother with that case for now: here, we only bail out earlier if we detect that **every** pair
        # of tensors in the current group that shares a storage is non-overlapping.
        aliased_input_indices_no_false_sharing = compute_overlapping_inputs(
            aot_config,
            fwd_inputs,
            aliased_input_indices,
            use_partition_guard=use_partition_guard,
        )
        if len(aliased_input_indices_no_false_sharing) <= 1 and not singleton_view:
            other_args.extend(
                fwd_inputs[curr_idx] for curr_idx in aliased_input_indices
            )
            other_args_descs.extend(
                fwd_inputs_descs[curr_idx] for curr_idx in aliased_input_indices
            )
            continue

        # Trace against the differentiable base to retain native accumulation
        # order; a singleton still crosses CompiledFunction.apply as its view.
        # For now, I'm banning a bunch of cases. We expect dynamo to properly detect these cases
        # and error out. We can fix them later.
        non_none_bases = [
            (i, fwd_inputs[i]._base)
            for i in aliased_input_indices
            if fwd_inputs[i]._base is not None
        ]
        error = _synthetic_base_error(aliased_input_indices, non_none_bases)
        if not any(mutated_input_info[i].mutates_data for i in aliased_input_indices):
            # Mutated only in the backward. If there can't be a synthetic base
            # (create_synthetic_base_metadata also requires uniform leaf-ness,
            # and views regenerated from a base that doesn't require grad lose
            # it), keep the inputs separate, which is only wrong if an alias is
            # read after the mutation.
            is_leaf = {mutated_input_info[i].is_leaf for i in aliased_input_indices}
            base = non_none_bases[0][1] if non_none_bases else None
            drops_grad = any(
                fwd_inputs[i].requires_grad for i in aliased_input_indices
            ) and (base is None or not base.requires_grad)
            if error is not None or len(is_leaf) > 1 or drops_grad:
                other_args.extend(
                    fwd_inputs[curr_idx] for curr_idx in aliased_input_indices
                )
                other_args_descs.extend(
                    fwd_inputs_descs[curr_idx] for curr_idx in aliased_input_indices
                )
                continue
        elif error is not None:
            raise AssertionError(error)
        synthetic_base_desc: AOTInput
        if len(non_none_bases) == 0:
            # Case where none of the aliases have a ._base
            # we generate a synthetic base without gradients, and generate views off of it
            # We hit this case when we have input tensors to the graph that share a storage,
            # but do not have a ._base field.
            # Wondering when we hit this case?
            # The _base field simply says that autograd knows about the aliasing relationship,
            # but sometimes we create tensors which are aliased out of the same storage but guaranteed
            # to be disjoint. In these cases, we will skip setting up the _base relationship
            # for performance reasons (because the fact that the tensors share the same storage
            # is unobservable unless you (1) do naughty things with resize_/as_strided
            # or (2) look at the storage--as we are doing here.)
            # One particular example of this is optimizer steps on the LSTM module:
            # LSTM parameters are packed into a contiguous storage for efficiency reasons when
            # calling cuDNN kernels, so when these parameters get passed to the optimizer we will
            # find they share the same storage, but do not have _base set since they are all disjoint.
            #
            # NOTE: There is one case where this is unsafe:
            # torch.Tensor(storage) will ALWAYS create a 1D tensor, which is not necessarily
            # the same shape as the "actual" base that the tensor came from.
            # For the most part this is fine, because we always use as_strided()
            # to generate the original aliased inputs again.
            # If we were to use view-replay though, this could cause the aliased views
            # to have incorrect sizes.
            example_idx = aliased_input_indices[0]
            example_alias = fwd_inputs[example_idx]
            # Note that this function is reused at both trace time and runtime.
            # At trace time, we're under a FakeMode so synthetic_base becomes a FakeTensor.
            synthetic_base = torch.empty(
                (0,), dtype=example_alias.dtype, device=example_alias.device
            )
            # We don't actually have a convenient way of going from storage -> tensor,
            # So using set_() here (we suffer some minor overhead, but this case is rare).
            synthetic_base.set_(example_alias.untyped_storage())
            synthetic_base_desc = SyntheticBaseAOTInput(fwd_inputs_descs[example_idx])
        else:
            # Case where all of the aliases require gradients, and have the same _base.
            i, synthetic_base = non_none_bases[0]
            synthetic_base_desc = ViewBaseAOTInput(fwd_inputs_descs[i])
        base_args.append(synthetic_base)
        base_args_descs.append(synthetic_base_desc)
        for curr_view_idx in aliased_input_indices:
            curr_view = fwd_inputs[curr_view_idx]
            base_idx = len(base_args) - 1
            # We store just enough info here so that we can regenerate the view later.
            # Regeneration: curr_view._view_func(args[base_idx])
            inner_calling_convention_meta[curr_view_idx] = (base_idx, curr_view)
    if use_partition_guard and fw_mutates_data:
        add_input_mutation_storage_overlap_partition_guard(aot_config, fwd_inputs)
    if len(base_args) == 0:
        if len(other_args) != len(fwd_inputs):
            raise AssertionError(
                f"expected len(other_args) == len(fwd_inputs), "
                f"got {len(other_args)} != {len(fwd_inputs)}"
            )
        # If no synthetic bases are necessary, just return the original inputs.
        return fwd_inputs, fwd_inputs_descs, None
    else:
        from torch.fx.experimental.symbolic_shapes import SymIntEqByExpr

        def make_hashable(arg: Any) -> Any:
            if isinstance(arg, torch.SymInt):
                # Since only nested SymInt objects can be hashed, we wrap them with
                # SymIntEqByExpr, which is a hashable wrapper of SymInts.
                return SymIntEqByExpr(arg)
            return arg

        # Otherwise, return:
        # (1) The new args according to the updated calling convention: (synthetic_bases, other_args)
        # (2) Metadata telling functionalization how to generate the inner argument list given the outer calling convention.
        #     We post-process it into a list, where meta[i] tells you info about the i'th argument in the inner calling convention.
        args_to_functionalization = base_args + other_args
        args_to_functionalization_descs = base_args_descs + other_args_descs

        # Map each argument into its old index.
        # There may be some repeated arguments, so we collect their indices in a list.
        arg_to_old_idx_map = collections.defaultdict(list)
        for i, arg in enumerate(fwd_inputs):
            arg_to_old_idx_map[make_hashable(arg)].append(i)
        # Reverse the list of each argument, so that we can easily pop them one-after-the-other in order.
        for hashable_arg in arg_to_old_idx_map:
            arg_to_old_idx_map[hashable_arg] = list(
                reversed(arg_to_old_idx_map[hashable_arg])
            )

        for i, other_arg in enumerate(other_args):
            new_idx = len(base_args) + i
            old_idx = arg_to_old_idx_map[make_hashable(other_arg)].pop()
            inner_calling_convention_meta[old_idx] = new_idx

        # post process into a list
        post_processed_calling_convention_meta: list[int | tuple[int, torch.Tensor]] = [
            -1 for _ in range(len(inner_calling_convention_meta))
        ]
        for k, v in inner_calling_convention_meta.items():
            post_processed_calling_convention_meta[k] = v
        # Quick assert: every argument in the inner calling convention should be accounted for.
        for x in post_processed_calling_convention_meta:
            if x == -1:
                raise AssertionError(
                    "every argument in the inner calling convention should be accounted for"
                )
        # pyrefly: ignore [bad-return]
        return (
            args_to_functionalization,
            args_to_functionalization_descs,
            post_processed_calling_convention_meta,
        )


# Note: [Backward graph lazy lowering]
# After AOTDispatch traces the backward for graphs requiring autograd, we will lower the graph lazily,
# unless we suspect that inductor might specialize and insert additional guards. When we do lazy
# lowering, we stash the AOT backward graph (bw_module) in this class.
#
# Lowering passes are performed on a deepcopy of this bw_module due to compatibility
# with compiled autograd. See: https://github.com/pytorch/pytorch/pull/149229#discussion_r2002122645.
@dataclass
class AutogradLazyBackwardCompileInfo:
    bw_module: Callable[..., Any]
    placeholder_list: list[Any]
    saved_context: TracingContext | None
    saved_compile_context: CompileContext | None
    nullable_cotangent_plans: collections.OrderedDict[
        tuple[int, ...], tuple[int, ...]
    ] = field(default_factory=collections.OrderedDict)


# On an AOT Autograd cache hit, we already have a lowered backward, so there is usually
# no need to keep information around for a new lazy compilation. Except for compiled autograd,
# which wants to retrace this backward into a larger graph, and it needs the graph module to do so.
@dataclass
class CachedAutogradLazyBackwardCompileInfo:
    bw_module_fn: Callable[..., Any]


def initialize_rng_states(
    num_rng: int,
    graphsafe_idx: int,
    fwd_rng_states: list[torch.Generator],
    bwd_rng_states: list[torch.Generator],
    *,
    device: torch.device,
) -> None:
    """
    Initialize the graphsafe rng states.

    Initialization of rng states should have a few properties:
    - the initialization for each rng state should be independent
    - the initialization should be deterministic
    - the initialization should be based off current rng state, so that independent graphs do not
    have equal rng behavior

    We defer initialization of rng states until runtime because compilation is wrapped
    with preserve_rng_states. Seed initialization should advance the rng states so consecutive compilations
    do not give equal randomness.
    """
    from .utils import get_default_generator

    with torch.utils._python_dispatch._disable_current_modes():
        seeds = torch.randint(0, torch.iinfo(torch.int64).max, (num_rng,), device="cpu")
        generator = get_default_generator(device)
        fwd_rng_states.extend(
            [generator.clone_state().manual_seed(int(seeds[i])) for i in range(num_rng)]
        )
        bwd_rng_states.extend(
            [generator.clone_state().manual_seed(int(seeds[i])) for i in range(num_rng)]
        )


def coerce_to_expected_memory_format(
    x: torch.Tensor, memory_format: MemoryFormatMeta
) -> torch.Tensor:
    if memory_format.memory_format is not None:
        # Coerce to torch.memory_format
        if not x.is_contiguous(memory_format=memory_format.memory_format):
            x = x.contiguous(memory_format=memory_format.memory_format)
        return x

    expected_size = memory_format.size
    if expected_size is None:
        raise AssertionError("memory_format.size must not be None")
    expected_stride = memory_format.stride
    if expected_stride is None:
        raise AssertionError("memory_format.stride must not be None")
    # Expected size and stride are static ints
    # ok to use == to compare runtime tensor strides and shapes

    if x.shape == expected_size and x.stride() == expected_stride:
        # Runtime tangent size and stride are the same as expected, no need to coerce
        return x

    # Empty_strided creates a raw Tensor.
    # We are guaranteed that only raw Tensors has expected size and stride.
    # Subclasses have only expected memory_format.
    restrided = torch.empty_strided(
        size=expected_size,
        stride=expected_stride,
        dtype=x.dtype,
        device=x.device,
        layout=x.layout,
        requires_grad=x.requires_grad,
    )
    restrided.copy_(x)
    return restrided


@contextlib.contextmanager
def _disable_saved_tensors_hooks() -> Generator[None, None, None]:
    error_message = (
        "Saved tensors hooks were specialized as GraphModules."
        "In this case aot_autograd inlines them in forward and backward graph "
        "and disables them during runtime of aot_autograd compiled region."
        "If you see this error, that means that there is some unexpected push or pop manipulation "
        "during aot_autograd compiled region runtime."
        "Compilation with different hooks must result in recompilation."
    )
    fail_if_non_empty = False
    maybe_prev_message = None
    try:
        maybe_prev_message = (
            torch._C._autograd._saved_tensors_hooks_get_disabled_error_message()
        )
        torch._C._autograd._saved_tensors_hooks_disable(
            error_message, fail_if_non_empty
        )
        yield
    finally:
        if maybe_prev_message is None:
            torch._C._autograd._saved_tensors_hooks_enable()
        else:
            torch._C._autograd._saved_tensors_hooks_disable(
                maybe_prev_message, fail_if_non_empty
            )


@dataclass
class SerializableCompiledFunction:
    """
    Represents a result of AOTDispatch after calling the inner compiler
    that can be serialized
    """

    compiled_fn: Callable[..., Any]
    serialize_fn: Callable[[], Any]

    def __init__(
        self, compiled_fn: Callable[..., Any], serialize_fn: Callable[[], Any]
    ) -> None:
        self.compiled_fn = compiled_fn
        self.serialize_fn = serialize_fn
        # Equivalent to functools.wraps
        functools.update_wrapper(
            self,
            compiled_fn,
            assigned=("__doc__", "__annotations__", "__type_params__"),
        )

    def serialize(self) -> Any:
        return self.serialize_fn()

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.compiled_fn(*args, **kwargs)


@dataclass
class AOTDispatchAutogradCompileSpec:
    compiled_fw_func: Callable[..., Any]
    compiled_bw_func: Callable[..., Any] | None
    maybe_subclass_meta: SubclassMeta | None
    num_symints_saved_for_bw: int
    backward_state_indices: list[int]
    disable_amp: bool
    indices_of_inps_to_detach: list[int]
    lazy_backward_info: (
        AutogradLazyBackwardCompileInfo | CachedAutogradLazyBackwardCompileInfo | None
    )
    bw_compiler: Callable[..., Any] | None
    aot_config: AOTConfig
    fw_metadata: ViewAndMutationMeta
    try_save_cache_entry: Callable[..., Any] | None
    backward_input_signature: tuple[Any, ...] | None = None
    original_view_input_indices: tuple[int, ...] = ()
    original_view_output_info: dict[int, OutputAliasInfo] = field(default_factory=dict)


@dataclass
class _AutogradSavedState:
    metadata: ViewAndMutationMeta

    # Readable reference for _codegen_save_from_forward, which replaces it on the
    # hot path. Keep the two in sync.
    def save_from_forward(self, ctx: Any, fw_outs: Sequence[Any]) -> None:
        tensors_saved_with_vc_check = fw_outs[
            self.metadata.tensors_saved_for_backwards_with_vc_check_slice
        ]
        tensors_saved_no_vc_check = fw_outs[
            self.metadata.tensors_saved_for_backwards_no_vc_check_slice
        ]
        if not all(isinstance(x, torch.Tensor) for x in tensors_saved_with_vc_check):
            raise AssertionError(
                "expected all tensors_saved_with_vc_check to be Tensors, "
                f"got types: {[type(x) for x in tensors_saved_with_vc_check]}"
            )
        if not all(isinstance(x, torch.Tensor) for x in tensors_saved_no_vc_check):
            raise AssertionError(
                "expected all tensors_saved_no_vc_check to be Tensors, "
                f"got types: {[type(x) for x in tensors_saved_no_vc_check]}"
            )

        # See Note [Detaching saved tensors in AOTAutograd]
        num_vc_check = len(tensors_saved_with_vc_check)
        is_graph_input = self.metadata.saved_tensor_is_graph_input
        tensors_to_save = [
            x if is_graph_input[i] or not x._is_view() else x.detach()
            for i, x in enumerate(tensors_saved_with_vc_check)
        ]
        tensors_no_vc_check = [
            x if is_graph_input[num_vc_check + i] or not x._is_view() else x.detach()
            for i, x in enumerate(tensors_saved_no_vc_check)
        ]

        # dynamic_saved_tensors_idxs has indices relative to all saved tensors
        # (vc_check + no_vc_check combined). Mark dynamics on the detached tensors.
        for idx, dims in self.metadata.dynamic_saved_tensors_idxs.items():
            if idx < num_vc_check:
                mark_dynamo_propagated_dynamic_indices(tensors_to_save[idx], dims)
            else:
                mark_dynamo_propagated_dynamic_indices(
                    tensors_no_vc_check[idx - num_vc_check], dims
                )

        ctx.save_for_backward(*tensors_to_save)
        ctx._tensors_no_vc_check = tensors_no_vc_check

        symint_outs = fw_outs[self.metadata.symints_saved_for_backwards_slice]
        if not all(
            isinstance(x, (int, float, torch.SymInt, torch.SymFloat))
            for x in symint_outs
        ):
            raise AssertionError(
                "expected all symint_outs to be int/float/SymInt/SymFloat, "
                f"got types: {[type(x) for x in symint_outs]}"
            )
        ctx.symints = symint_outs

        opaque_object_outs = fw_outs[
            self.metadata.opaque_objects_saved_for_backwards_slice
        ]
        if not all(
            is_custom_class(type(obj)) or isinstance(obj, CustomClassBase)
            for obj in opaque_object_outs
        ):
            raise AssertionError(
                "expected all opaque_object_outs to be opaque types, "
                f"got types: {[type(obj) for obj in opaque_object_outs]}"
            )
        ctx.opaque_objects = opaque_object_outs


@dataclass
class _AutogradForwardEpilogue:
    metadata: ViewAndMutationMeta

    def finalize(self, ctx: Any, fw_outs: Sequence[Any]) -> tuple[Any, ...]:
        num_outputs = self.metadata.num_outputs
        num_outputs_aliased = self.metadata.num_outputs_aliased
        num_mutated_runtime_inps = self.metadata.num_mutated_inp_runtime_indices
        num_forward_returns = self.metadata.num_forward_returns

        raw_returns = list(fw_outs[:num_forward_returns])

        # Wrap all autograd.Function.forward() outputs that are aliases
        # so that autograd.Function doesn't treat them as tensors
        if num_mutated_runtime_inps > 0:
            for i, idx in enumerate(self.metadata.mutated_inp_runtime_indices):
                # We could make this faster by only looping over inputs with metadata-only mutations
                # (instead of looping over inputs with either data or metadata mutations), but there shouldn't be many.
                info = self.metadata.input_info[idx]
                if info.mutates_metadata and not info.mutates_data:
                    raw_returns[i] = TensorAlias(raw_returns[i])

        # detach() removes view metadata while sharing the version counter
        # with tensors saved for backward. _unsafe_view would lose that check.
        # The custom Function attaches its backward edge after forward returns.
        for idx in self.metadata.detach_in_forward_indices:
            ri = num_mutated_runtime_inps + idx
            raw_returns[ri] = raw_returns[ri].detach()

        if self.metadata.num_unsafe_view_outputs > 0:
            for idx in self.metadata.unsafe_view_out_indices:
                raw_return_idx = num_mutated_runtime_inps + idx
                o = raw_returns[raw_return_idx]
                raw_returns[raw_return_idx] = torch.ops.aten._unsafe_view(o, o.shape)

        if num_outputs_aliased > 0:
            for idx in self.metadata.aliased_out_indices:
                raw_return_idx = num_mutated_runtime_inps + idx
                raw_returns[raw_return_idx] = TensorAlias(raw_returns[raw_return_idx])

            if config.debug_assert:
                intermediates_raw = raw_returns[
                    num_mutated_runtime_inps + num_outputs :
                ]
                if any(isinstance(x, TensorAlias) for x in intermediates_raw):
                    raise AssertionError("expected no TensorAlias in intermediates_raw")

        # invariant: intermediate bases always require gradients, so we don't have to
        # consider marking them as non-differentiable.
        raw_returns_not_including_intermediate_bases = raw_returns[
            : num_mutated_runtime_inps + num_outputs
        ]
        raw_returns_meta = [
            x
            for x in self.metadata.input_info
            if x.mutation_type == MutationType.MUTATED_OUT_GRAPH
        ] + self.metadata.output_info

        fw_outs_not_requiring_grad = [
            x
            for (i, x) in enumerate(raw_returns_not_including_intermediate_bases)
            if isinstance(x, torch.Tensor) and not raw_returns_meta[i].requires_grad
        ]
        ctx.mark_non_differentiable(*fw_outs_not_requiring_grad)
        ctx._materialize_non_diff_grads = False
        _snapshot_external_objects(ctx)

        return tuple(raw_returns)


@dataclass
class _AutogradRngStateTracker:
    num_rng: int
    graphsafe_idx: int | None
    device: torch.device | None = None
    fwd_rng_states: list[torch.Generator] = field(default_factory=list)
    bwd_rng_states: list[torch.Generator] = field(default_factory=list)
    curr_fwd_iter: Any = field(default_factory=lambda: itertools.count(0))
    backward_state_position: int = 0
    pending_forwards: set[int] = field(default_factory=set)
    saved_backward_tensor_states: dict[int, list[torch.Tensor]] = field(
        default_factory=dict
    )

    def add_forward_args(self, ctx: Any, args: tuple[Any, ...]) -> tuple[Any, ...]:
        if self.num_rng == 0:
            return args

        if len(self.fwd_rng_states) == 0:
            if self.graphsafe_idx is None:
                raise AssertionError("graphsafe_idx must not be None when num_rng > 0")
            if self.device is None:
                raise AssertionError("device must not be None when num_rng > 0")
            initialize_rng_states(
                self.num_rng,
                self.graphsafe_idx,
                self.fwd_rng_states,
                self.bwd_rng_states,
                device=self.device,
            )

        curr_iter = next(self.curr_fwd_iter)
        ctx._curr_iter = curr_iter

        # if this state is not contained in the backward,
        # we need to save it for when its backward pass happens
        if curr_iter != self.backward_state_position:
            self.saved_backward_tensor_states[curr_iter] = [
                rng_state.get_state() for rng_state in self.fwd_rng_states
            ]

        self.pending_forwards.add(curr_iter)
        return (*args, *self.fwd_rng_states)

    def add_backward_args(self, ctx: Any, all_args: list[Any]) -> None:
        if self.num_rng == 0:
            return

        curr_backward_iter = ctx._curr_iter
        retain_graph = torch._C._autograd._get_current_graph_task_keep_graph()

        # Save current state if we have a pending forward that needs this state
        # or this state may be needed again because of retain graph
        if (
            self.backward_state_position in self.pending_forwards
            and self.backward_state_position not in self.saved_backward_tensor_states
            and (self.backward_state_position != curr_backward_iter or retain_graph)
        ):
            self.saved_backward_tensor_states[self.backward_state_position] = [
                rng_state.get_state() for rng_state in self.bwd_rng_states
            ]

        # Restore saved states if needed
        if curr_backward_iter in self.saved_backward_tensor_states:
            if self.backward_state_position != curr_backward_iter:
                for bwd_state, saved_state in zip(
                    self.bwd_rng_states,
                    self.saved_backward_tensor_states[curr_backward_iter],
                ):
                    bwd_state.set_state(saved_state)
            if not retain_graph:
                del self.saved_backward_tensor_states[curr_backward_iter]
        else:
            if self.backward_state_position != curr_backward_iter:
                raise AssertionError(
                    "expected backward_state_position == curr_backward_iter, "
                    f"got {self.backward_state_position} != {curr_backward_iter}"
                )

        self.backward_state_position = curr_backward_iter + 1
        if not retain_graph:
            self.pending_forwards.remove(curr_backward_iter)
        all_args.extend(self.bwd_rng_states)


def _backward_input_aliases(args: Sequence[Any]) -> tuple[tuple[int, int], ...]:
    objects: dict[int, int] = {}
    storages: dict[int, int] = {}
    aliases: list[tuple[int, int]] = []
    for arg in args:
        if isinstance(arg, torch.Tensor):
            object_idx = objects.setdefault(id(arg), len(objects))
            storage_idx = storages.setdefault(
                arg.untyped_storage()._cdata, len(storages)
            )
            aliases.append((object_idx, storage_idx))
    return tuple(aliases)


def _backward_input_signature(args: Sequence[Any]) -> tuple[Any, ...]:
    """Concrete metadata guards for backward variants, without reading tensor data."""
    aliases = iter(_backward_input_aliases(args))
    signature: list[tuple[Any, ...]] = []
    for arg in args:
        if isinstance(arg, torch.Tensor):
            object_idx, storage_idx = next(aliases)
            signature.append(
                (
                    arg.dtype,
                    arg.device,
                    arg.layout,
                    tuple(guarding_hint_or_throw(x) for x in arg.shape),
                    tuple(guarding_hint_or_throw(x) for x in arg.stride()),
                    guarding_hint_or_throw(arg.storage_offset()),
                    object_idx,
                    storage_idx,
                )
            )
        elif isinstance(arg, (bool, torch.SymBool)):
            signature.append((bool, guarding_hint_or_throw(arg)))
        elif isinstance(arg, (int, torch.SymInt)):
            # Saved symbolic sizes become ordinary integers at backward runtime.
            signature.append((int, guarding_hint_or_throw(arg)))
        elif isinstance(arg, (float, torch.SymFloat)):
            signature.append((float, struct.pack("d", float(arg))))
        elif isinstance(arg, (str, bytes)):
            signature.append((type(arg), arg))
        else:
            signature.append((type(arg),))
    return tuple(signature)


@dataclass
class _AutogradBackwardCompiler:
    compiled_bw: Callable[..., Any] | None
    lazy_backward_info: (
        AutogradLazyBackwardCompileInfo | CachedAutogradLazyBackwardCompileInfo | None
    )
    disable_amp: bool
    bw_compiler: Callable[..., Any] | None
    aot_config: AOTConfig
    fw_metadata: ViewAndMutationMeta
    try_save_cache_entry: Callable[..., Any] | None
    backward_input_signature: tuple[Any, ...] | None = None
    compiler_fw_metadata: ViewAndMutationMeta | None = None
    _variants: collections.OrderedDict[tuple[Any, ...], Callable[..., Any]] = field(
        default_factory=collections.OrderedDict
    )
    _context_prepared: bool = False

    def get_or_compile(
        self, *, saved_tensors_use_once: bool, all_args: list[Any]
    ) -> Callable[..., Any]:
        if self.aot_config.preserve_tangent_layout:
            from torch._dynamo.convert_frame import compile_lock

            # Different backward graphs can share their saved FakeTensorMode and
            # TracingContext. Use the existing compiler lock for variant lowering.
            with compile_lock:
                return self._get_or_compile_variant(all_args, saved_tensors_use_once)

        if self.compiled_bw is not None:
            return self.compiled_bw

        if self.lazy_backward_info is None:
            raise AssertionError("lazy_backward_info must not be None")
        if not isinstance(self.lazy_backward_info, AutogradLazyBackwardCompileInfo):
            raise AssertionError(
                "expected AutogradLazyBackwardCompileInfo, "
                f"got {type(self.lazy_backward_info)}"
            )

        self._prepare_lazy_backward_context(saved_tensors_use_once)

        return self._compile_backward(self.lazy_backward_info.placeholder_list)

    def validate_input_aliases(self, all_args: list[Any]) -> None:
        from .autograd_cache import sync_cache_decision_cross_ranks

        compiler_metadata = self.compiler_fw_metadata or self.fw_metadata
        if compiler_metadata.indices_of_inputs_that_requires_grad_with_mutations_in_bw:
            reference_aliases: tuple[tuple[int, int], ...] | None = None
            if self.backward_input_signature is not None:
                reference_aliases = tuple(
                    (signature[-2], signature[-1])
                    for arg, signature in zip(all_args, self.backward_input_signature)
                    if isinstance(arg, torch.Tensor)
                )
            elif isinstance(self.lazy_backward_info, AutogradLazyBackwardCompileInfo):
                reference_aliases = _backward_input_aliases(
                    self.lazy_backward_info.placeholder_list
                )
            aliases_match = (
                reference_aliases is None
                or _backward_input_aliases(all_args) == reference_aliases
            )
            # Reject an invalid alias contract on every rank before cache sync.
            if not sync_cache_decision_cross_ranks(aliases_match):
                raise RuntimeError(
                    "Strict backward input aliasing changed from a graph with "
                    "input mutations. Retracing the backward is required."
                )

    def _get_or_compile_variant(
        self, all_args: list[Any], saved_tensors_use_once: bool
    ) -> Callable[..., Any]:
        from .autograd_cache import sync_cache_decision_cross_ranks

        signature = _backward_input_signature(all_args)
        if not self._context_prepared and self.compiled_bw is not None:
            previous_signature = self.backward_input_signature
            if previous_signature is not None:
                self._variants.setdefault(previous_signature, self.compiled_bw)
            # An eagerly compiled or cache-loaded backward already prepared its
            # forward context. Do not advance DDP's bucket on a later variant.
            self._context_prepared = True
        # A rank with a variant hit must still compile when another rank misses:
        # backward compilation can contain collectives just like forward compile.
        if sync_cache_decision_cross_ranks(signature in self._variants):
            self._variants.move_to_end(signature)
            self.compiled_bw = self._variants[signature]
            self.backward_input_signature = signature
            return self.compiled_bw
        if self.bw_compiler is None:
            raise RuntimeError(
                "This strict backward artifact has no compiled variant for the "
                "runtime input metadata. A compiler callback is required to "
                "compile a new backward input layout."
            )
        if not isinstance(self.lazy_backward_info, AutogradLazyBackwardCompileInfo):
            raise AssertionError("layout variants need the backward compile recipe")
        if not self._context_prepared:
            self._prepare_lazy_backward_context(saved_tensors_use_once)
            self._context_prepared = True

        mode = (
            self.lazy_backward_info.saved_context.fake_mode
            if self.lazy_backward_info.saved_context is not None
            else detect_fake_mode(self.lazy_backward_info.placeholder_list)
        )
        if mode is None:
            mode = FakeTensorMode()
        # A backward compile cannot add new guards to an already executed
        # forward. Specialize runtime metadata here and guard it with the
        # signature above, including the values of saved symbolic sizes.
        placeholders = [
            mode.from_tensor(arg, static_shapes=True)
            if isinstance(arg, torch.Tensor)
            else arg
            for arg in all_args
        ]
        # Deserialized graph modules can contain real lifted tensor constants.
        with allow_non_fake_inputs_temporarily(mode):
            compiled_bw = self._compile_backward(placeholders, signature)
        self._variants[signature] = compiled_bw
        # Shape-specialized variants can otherwise retain an artifact for every
        # batch size. Evicted variants remain available in the backend cache.
        if len(self._variants) > 8:
            self._variants.popitem(last=False)
        return compiled_bw

    def _compile_backward(
        self,
        placeholder_list: list[Any],
        signature: tuple[Any, ...] | None = None,
    ) -> Callable[..., Any]:
        if not isinstance(self.lazy_backward_info, AutogradLazyBackwardCompileInfo):
            raise AssertionError("expected backward compile recipe")

        bw_module = self.lazy_backward_info.bw_module
        saved_context = self.lazy_backward_info.saved_context
        saved_compile_context = self.lazy_backward_info.saved_compile_context

        if self.aot_config.preserve_tangent_layout and saved_context is not None:
            # Other DDP buckets can reuse this tracing context between variants.
            saved_context.fw_metadata = self.compiler_fw_metadata

        context = torch._C._DisableAutocast() if self.disable_amp else _NULL_CONTEXT
        metrics_context = get_metrics_context()
        with (
            # Lazily compiling the backward builds as much graph as the forward
            # did, and it runs outside Dynamo's compile, so it needs its own
            # deferral of full collections.
            deferred_full_gc(),
            tracing(saved_context),
            compile_context(saved_compile_context),
            context,
            track_graph_compiling(self.aot_config, "backward"),
            metrics_context,
            dynamo_timed(
                "backward._backward_impl",
                phase_name="entire_backward_compile",
                log_pt2_compile_event=True,
                dynamo_compile_column_us="backward_cumulative_compile_time_us",
                log_waitcounter=True,
                waitcounter_name_override="entire_backward_compile",
            ),
            callback_handler.install_callbacks(
                CallbackTrigger.LAZY_BACKWARD,
                str(CompileContext.current_compile_id()),
            ),
        ):
            CompileEventLogger.compilation_metric(is_forward=False)
            # See Note: [Backward graph lazy lowering]
            if self.bw_compiler is None:
                raise AssertionError("bw_compiler must not be None")
            graph_name = get_aot_graph_name()
            bw_module_copy = copy.deepcopy(bw_module)
            if (
                self.aot_config.preserve_tangent_layout
                and isinstance(bw_module_copy, fx.GraphModule)
                and any(arg is None for arg in placeholder_list)
            ):
                _specialize_nullable_gradient_accumulation(
                    bw_module_copy, placeholder_list
                )
            compiled_bw = self.bw_compiler(bw_module_copy, placeholder_list)
            self.compiled_bw = maybe_wrap_compiled_graph(
                compiled_bw, "backward", graph_name=graph_name
            )
            self.backward_input_signature = signature

            # Maybe save cache entry
            if self.try_save_cache_entry is not None:
                cache_kwargs: dict[str, Any] = (
                    {"backward_input_signature": signature}
                    if self.aot_config.preserve_tangent_layout
                    else {}
                )
                self.try_save_cache_entry(
                    self.compiled_bw,
                    bw_module,
                    self.fw_metadata,
                    self.aot_config,
                    **cache_kwargs,
                )

        return self.compiled_bw

    def _prepare_lazy_backward_context(self, saved_tensors_use_once: bool) -> None:
        if self.lazy_backward_info is None:
            raise AssertionError("lazy_backward_info must not be None")
        if not isinstance(self.lazy_backward_info, AutogradLazyBackwardCompileInfo):
            raise AssertionError(
                "expected AutogradLazyBackwardCompileInfo, "
                f"got {type(self.lazy_backward_info)}"
            )

        if (
            hasattr(self.lazy_backward_info, "saved_context")
            and self.lazy_backward_info.saved_context is not None
        ):
            if not isinstance(self.lazy_backward_info.saved_context, TracingContext):
                raise AssertionError(
                    f"expected TracingContext, got {type(self.lazy_backward_info.saved_context)}"
                )
            ddp_ctx = self.lazy_backward_info.saved_context.ddp_optimizer_ctx
            if ddp_ctx is not None:
                if ddp_ctx.curr_bucket < 0:
                    raise AssertionError(
                        "expected same # of fw and bw compiles, "
                        f"but found bucket {ddp_ctx.curr_bucket}"
                    )
                curr_fw_meta = ddp_ctx.metadata_per_bucket[ddp_ctx.curr_bucket]
                # Note [DDPOptimizer and fw_metadata]
                # When using the DDPOptimizer, we have a single dynamo graph (and TracingContext),
                # but multiple AOTDispatcher graph.
                #
                # One consequence is that there will be **multiple** fw_metadata objects, one per AOT graph,
                # which we stash the fw_metadata on the TracingContext.
                #
                # Normally what happens is that as we compile AOT graphs 1...N, we clobber the fw_metadata
                # for graph i-1 when we start running AOT for graph i.
                # Ordinarily this is fine, because inductor no longer needs the metadata from graph i-1.
                #
                # However, this is a problem for lazy compilation of the backward. During backward compilation,
                # we compile the backward lazily at backward runtime, meaning that we will first compile
                # backward graph N, N-1, ..., 1.
                # We need to ensure that at the time inductor compiles bw graph N-1, it can access
                # the corresponding fw_metadata for graph N-1.
                #
                # We do this by stashing a DDPOptimizerContext, which tracks:
                # - the metadata of all N graphs
                # - the graph we are currently compiling in our DDPOptimizer region.
                ddp_ctx.curr_bucket -= 1
                self.lazy_backward_info.saved_context.fw_metadata = curr_fw_meta

        if not saved_tensors_use_once:
            self.fw_metadata.bw_donated_idxs = []
            # Update bw_donated_idxs if using lazy_backward_info from `aot_dispatch_autograd`
            if (
                hasattr(self.lazy_backward_info, "saved_context")
                and hasattr(self.lazy_backward_info.saved_context, "fw_metadata")
                and hasattr(
                    self.lazy_backward_info.saved_context.fw_metadata,  # type: ignore[union-attr]
                    "bw_donated_idxs",
                )
            ):
                self.lazy_backward_info.saved_context.fw_metadata.bw_donated_idxs = (  # type: ignore[union-attr]
                    # pyrefly: ignore [implicit-any]
                    []
                )


def _nullable_gradient_replacements(
    gm: fx.GraphModule, inputs: Sequence[Any]
) -> dict[fx.Node, fx.Node | None]:
    # Native InputBuffer skips absent gradients before addition; a Tensor of
    # zeros is an actual contribution and must keep its floating-point behavior.
    replacements: dict[fx.Node, fx.Node | None] = {}
    placeholders = [n for n in gm.graph.nodes if n.op == "placeholder"]
    if len(placeholders) != len(inputs):
        raise RuntimeError("input count changed")
    for n, value in zip(placeholders, inputs):
        if (
            value is None
            and n.name.startswith("tangents_")
            and isinstance(n.meta.get("val"), torch.Tensor)
        ):
            replacements[n] = None

    native_info = gm.meta.get("native_gradient_info")
    disabled: set[fx.Node] = set()
    absent: set[int] = set()
    if isinstance(native_info, NativeGradientInfo):
        tangents = [
            (n, value)
            for n, value in zip(placeholders, inputs)
            if n.name.startswith("tangents_")
        ]
        if len(tangents) != native_info.root_count:
            raise RuntimeError("native cotangent slot count changed")
        absent = {index for index, (_, value) in enumerate(tangents) if value is None}
        for n in gm.graph.nodes:
            if n.op == "output":
                continue
            names = n.meta.get("grad_fn_names", [])
            entry = native_info.nodes.get(n.meta.get("seq_nr"))
            if (
                entry is None
                or not names
                or names[-1] != entry.name
                or not set(entry.roots).issubset(absent)
            ):
                continue
            val = n.meta.get("val")
            values = tree_flatten(val)[0]
            if not values or any(
                not isinstance(value, Tensor) or value.layout != torch.strided
                for value in values
            ):
                raise RuntimeError("opaque inactive native derivative value")
            disabled.add(n)
            replacements[n] = None

    def resolve(node: fx.Node) -> fx.Node | None:
        return replacements.get(node, node)

    for n in gm.graph.nodes:
        if n.op in ("placeholder", "output") or n in disabled:
            continue
        leaves = tree_flatten((n.args, n.kwargs))[0]
        resolved = [resolve(a) if isinstance(a, fx.Node) else a for a in leaves]
        undefined = [
            a
            for a in leaves
            if isinstance(a, fx.Node) and a in replacements and resolve(a) is None
        ]
        if not undefined:
            continue
        if not n.meta.get("is_gradient_acc", False):
            entry = (
                native_info.nodes.get(n.meta.get("seq_nr"))
                if isinstance(native_info, NativeGradientInfo)
                else None
            )
            names = n.meta.get("grad_fn_names", [])
            if (
                entry is not None
                and names
                and names[-1] == entry.name
                and not set(entry.roots).issubset(absent)
            ):
                continue
            raise RuntimeError(f"undefined cotangent reaches derivative {n.name}")
        val = n.meta.get("val")
        if not isinstance(val, torch.Tensor) or val.layout != torch.strided:
            raise RuntimeError("unsupported accumulation output")
        target = n.target
        if not isinstance(target, torch._ops.OpOverload) or target._schema.is_mutable:
            raise RuntimeError("nonfunctional accumulation")
        if n.meta.get("grad_fn_names"):
            raise RuntimeError("accumulation tag appears inside a derivative")
        is_add = (
            target == torch.ops.aten.add.Tensor
            and n.kwargs.get("alpha", 1) == 1
            and len(n.args) == 2
        )
        is_clone = (
            target == torch.ops.aten.clone.default
            and len(n.args) == 1
            and n.kwargs.get("memory_format") in (None, torch.preserve_format)
        )
        if not (is_add or is_clone):
            raise RuntimeError("not native engine accumulation or generated clone")
        if any(isinstance(a, torch.Tensor) for a in resolved):
            raise RuntimeError("uncaptured tensor input")
        live = [
            a
            for a in resolved
            if isinstance(a, fx.Node) and isinstance(a.meta.get("val"), torch.Tensor)
        ]
        if not live:
            replacements[n] = None
        elif len(live) == 1:
            value = live[0].meta["val"]
            if not (
                value.dtype == val.dtype
                and value.device == val.device
                and value.layout == val.layout
                and value.is_neg() == val.is_neg()
                and value.is_conj() == val.is_conj()
                and statically_known_true(sym_eq(value.size(), val.size()))
            ):
                raise RuntimeError("accumulation coercion is required")
            replacements[n] = live[0]
        else:
            raise RuntimeError("multiple live gradients with missing input")
    if disabled and isinstance(native_info, NativeGradientInfo):
        proven = {n.name for n, value in replacements.items() if value is None}
        graph_names = {n.name for n in gm.graph.nodes}
        # Native nodes can forward values whose generating derivative was folded.
        proven.update(
            name
            for entry in native_info.nodes.values()
            if set(entry.roots).issubset(absent)
            for name, generated in entry.outputs
            if generated and name not in graph_names
        )
        for entry in native_info.nodes.values():
            if set(entry.roots).issubset(absent) and (
                not entry.outputs_complete
                or not all(name in proven for name, _ in entry.outputs)
            ):
                raise RuntimeError("native output edge is not proven absent")

        # A generated clone protects a gradient during accumulation. If every
        # original consumer became the same single live gradient, Native never
        # executes that accumulation and preserves the incoming tensor itself.
        for value in list(replacements.values()):
            if not isinstance(value, fx.Node) or value in replacements:
                continue
            if (
                value.meta.get("is_gradient_acc", False)
                and not value.meta.get("grad_fn_names")
                and value.target == torch.ops.aten.clone.default
                and len(value.args) == 1
                and value.kwargs.get("memory_format") in (None, torch.preserve_format)
                and isinstance(value.args[0], fx.Node)
                and value.users
                and all(
                    user in replacements and replacements[user] is value
                    for user in value.users
                )
            ):
                replacements[value] = value.args[0]

        for n, value in list(replacements.items()):
            while isinstance(value, fx.Node) and value in replacements:
                value = replacements[value]
            replacements[n] = value
    return replacements


def _specialize_nullable_gradient_accumulation(
    gm: fx.GraphModule, inputs: Sequence[Any]
) -> None:
    from torch.utils._sympy.interp import sympy_interp
    from torch.utils._sympy.reference import PythonReferenceAnalysis

    replacements = _nullable_gradient_replacements(gm, inputs)
    placeholders = [n for n in gm.graph.nodes if n.op == "placeholder"]
    native_info = gm.meta.get("native_gradient_info")
    tangents = [
        value
        for n, value in zip(placeholders, inputs)
        if n.name.startswith("tangents_")
    ]
    absent = {index for index, value in enumerate(tangents) if value is None}
    dimensions: dict[Any, tuple[fx.Node, int | None]] = {}
    for n, arg in zip(placeholders, inputs):
        if arg is None:
            continue
        value = n.meta.get("val")
        if isinstance(value, torch.SymInt):
            dimensions.setdefault(value.node.expr, (n, None))
        elif isinstance(value, Tensor):
            for axis, dim in enumerate(value.shape):
                if isinstance(dim, torch.SymInt):
                    dimensions.setdefault(dim.node.expr, (n, axis))
    lowered: dict[Any, int | fx.Node] = {}
    zeros: dict[fx.Node, fx.Node] = {}

    def lower_dimension(dim: int | torch.SymInt) -> int | fx.Node:
        if isinstance(dim, int):
            return dim
        expr = dim.node.expr
        if expr.is_Integer:
            return int(expr)
        if expr in lowered:
            return lowered[expr]
        if expr in dimensions:
            node, axis = dimensions[expr]
            result = (
                node
                if axis is None
                else gm.graph.call_function(torch.ops.aten.sym_size.int, (node, axis))
            )
        else:
            if not expr.free_symbols.issubset(dimensions):
                raise RuntimeError("missing gradient shape has no live or saved source")
            env = {}
            for symbol in expr.free_symbols:
                node, axis = dimensions[symbol]
                env[symbol] = fx.Proxy(
                    node
                    if axis is None
                    else gm.graph.call_function(
                        torch.ops.aten.sym_size.int, (node, axis)
                    )
                )
            result = sympy_interp(PythonReferenceAnalysis, env, expr)
            if isinstance(result, fx.Proxy):
                result = result.node
        lowered[expr] = result
        return result

    def zero_for(node: fx.Node) -> fx.Node:
        if node in zeros:
            return zeros[node]
        value = node.meta.get("val")
        if not isinstance(value, Tensor) or value.layout != torch.strided:
            raise RuntimeError("local zero needs a captured dense Tensor edge")
        size = [lower_dimension(dim) for dim in value.shape]
        zero = gm.graph.call_function(
            torch.ops.aten.full.default,
            (size, 0),
            {"dtype": value.dtype, "device": value.device, "pin_memory": False},
        )
        zero.meta["val"] = torch.zeros_like(
            value, memory_format=torch.contiguous_format
        )
        zeros[node] = zero
        return zero

    for n in list(gm.graph.nodes):
        if n.op == "placeholder" or n in replacements:
            continue
        entry = (
            native_info.nodes.get(n.meta.get("seq_nr"))
            if isinstance(native_info, NativeGradientInfo)
            else None
        )
        names = n.meta.get("grad_fn_names", [])
        active_native = (
            entry is not None
            and bool(names)
            and names[-1] == entry.name
            and not set(entry.roots).issubset(absent)
        )

        def replacement(arg: fx.Node) -> fx.Node | None:
            value = replacements.get(arg, arg)
            # A missing root stays absent for inactive branches. Only an active
            # native derivative receives its own materialized zero contribution.
            return zero_for(arg) if value is None and active_native else value

        with gm.graph.inserting_before(n):
            n.args = fx.map_arg(n.args, replacement)
            n.kwargs = fx.map_arg(n.kwargs, replacement)
    gm.graph.eliminate_dead_code()
    gm.graph.lint()
    gm.recompile()


def _backward_surviving_gradient_indices(meta: ViewAndMutationMeta) -> list[int]:
    inputs = [
        i
        for i, index in enumerate(meta.mutated_inp_runtime_indices)
        if meta.input_info[index].mutates_data and meta.input_info[index].requires_grad
    ]
    outputs = [
        meta.num_mutated_inp_runtime_indices + i
        for i, info in enumerate(meta.output_info)
        if info.output_type
        in (
            OutputType.non_alias,
            OutputType.unsafe_view_alias,
            OutputType.custom_function_view,
        )
        and issubclass(info.raw_type, torch.Tensor)
        and info.requires_grad_for_backward
    ]
    start = meta.num_mutated_inp_runtime_indices + meta.num_outputs
    return inputs + outputs + list(range(start, start + meta.num_intermediate_bases))


def _nullable_output_cotangent_positions(
    spec: AOTDispatchAutogradCompileSpec,
) -> dict[tuple[int, ...], tuple[int, ...]]:
    if (
        not spec.aot_config.preserve_tangent_layout
        or spec.maybe_subclass_meta is not None
    ):
        return {}
    recipe = spec.lazy_backward_info
    if not isinstance(recipe, AutogradLazyBackwardCompileInfo) or not isinstance(
        recipe.bw_module, fx.GraphModule
    ):
        return {}
    placeholders = [n for n in recipe.bw_module.graph.nodes if n.op == "placeholder"]
    tangents = [
        (i, n) for i, n in enumerate(placeholders) if n.name.startswith("tangents_")
    ]
    # Preserve ordinary autograd zero materialization for other layouts.
    if any(
        not isinstance(n.meta.get("val"), Tensor)
        or n.meta["val"].layout != torch.strided
        for _, n in tangents
    ):
        return {}
    surviving = _backward_surviving_gradient_indices(spec.fw_metadata)
    if len(tangents) != len(surviving):
        raise AssertionError("cotangent output map mismatch")
    masks: set[tuple[int, ...]] = {(index,) for index in range(len(tangents))}
    native_info = recipe.bw_module.meta.get("native_gradient_info")
    if isinstance(native_info, NativeGradientInfo):
        masks.update(entry.roots for entry in native_info.nodes.values())
    result: dict[tuple[int, ...], tuple[int, ...]] = {}
    for mask in sorted(masks):
        inputs = list(recipe.placeholder_list)
        positions = tuple(tangents[index][0] for index in mask)
        for position in positions:
            inputs[position] = None
        try:
            _specialize_nullable_gradient_accumulation(
                copy.deepcopy(recipe.bw_module), inputs
            )
        except RuntimeError:
            continue
        result[tuple(surviving[index] for index in mask)] = positions
    return result


def _nullable_cotangent_plan(
    values: Sequence[Any],
    meta: ViewAndMutationMeta,
    recipe: AutogradLazyBackwardCompileInfo,
    positions: dict[tuple[int, ...], tuple[int, ...]],
) -> tuple[list[Any], tuple[int, ...]]:
    surviving = _backward_surviving_gradient_indices(meta)
    absent = tuple(index for index in surviving if values[index] is None)
    if not absent:
        return list(recipe.placeholder_list), ()
    bw_module = recipe.bw_module
    if not isinstance(bw_module, fx.GraphModule):
        raise AssertionError("nullable gradients need the captured backward graph")
    plans = recipe.nullable_cotangent_plans
    materialize = plans.get(absent)
    inputs = list(recipe.placeholder_list)
    nullable_for_call: set[int] = set()
    for mask, placeholder_positions in positions.items():
        if all(values[index] is None for index in mask) and (
            materialize is None or all(index not in materialize for index in mask)
        ):
            nullable_for_call.update(mask)
            for position in placeholder_positions:
                inputs[position] = None
    if materialize is not None:
        try:
            plans.move_to_end(absent)
        except KeyError:
            # A concurrent call may evict this immutable decision.
            pass
        return inputs, materialize
    if nullable_for_call and tuple(sorted(nullable_for_call)) not in positions:
        try:
            _specialize_nullable_gradient_accumulation(copy.deepcopy(bw_module), inputs)
        except RuntimeError:
            # Proven groups need not have a nullable joint path.
            nullable_for_call.clear()
            inputs = list(recipe.placeholder_list)
    materialize = tuple(index for index in absent if index not in nullable_for_call)
    plans[absent] = materialize
    # Bound integer-only decisions like the compiled backward variants.
    if len(plans) > 8:
        try:
            plans.popitem(last=False)
        except KeyError:
            # Concurrent evictions may already have emptied the cache.
            pass
    return inputs, materialize


def _materialize_output_cotangents(
    ctx: Any, values: list[Any], indices: tuple[int, ...]
) -> list[Any]:
    for index in indices:
        metadata = ctx._input_metadata[index]
        values[index] = torch.zeros(
            metadata.shape, dtype=metadata.dtype, device=metadata.device
        )
    return values


def _materialize_nonnullable_output_cotangents(
    ctx: Any,
    values: list[Any],
    meta: ViewAndMutationMeta,
    recipe: AutogradLazyBackwardCompileInfo,
    positions: dict[tuple[int, ...], tuple[int, ...]],
) -> None:
    _, indices = _nullable_cotangent_plan(values, meta, recipe, positions)
    _materialize_output_cotangents(ctx, values, indices)


def _codegen_backward_prologue(
    fw_metadata: ViewAndMutationMeta,
    maybe_subclass_meta: SubclassMeta | None,
    codegen_unwrap_fn: Callable[..., Any] | None,
    preserve_tangent_layout: bool = False,
    validate_input_aliases: Callable[[list[Any]], None] | None = None,
) -> Callable[..., Any]:
    from .codegen import PySourceBuilder

    num_mutated_runtime_inps = fw_metadata.num_mutated_inp_runtime_indices
    num_outputs = fw_metadata.num_outputs
    num_intermediate_bases = fw_metadata.num_intermediate_bases
    expected_grad_outs = num_outputs + num_mutated_runtime_inps + num_intermediate_bases
    deterministic = fw_metadata.deterministic
    num_backward_tokens = fw_metadata.num_backward_tokens
    is_rng_op_functionalized = fw_metadata.is_rng_op_functionalized
    has_subclass = maybe_subclass_meta is not None
    has_mutations_in_bw = bool(
        fw_metadata.indices_of_inputs_that_requires_grad_with_mutations_in_bw
    )

    all_surviving = _backward_surviving_gradient_indices(fw_metadata)
    num_flat_bw_args_with_grads = len(all_surviving)

    buf = PySourceBuilder(
        "_backward_prologue",
        args="ctx_saved_tensors, ctx_symints, ctx_opaque_objects, flat_args",
        artifact_name="backward_prologue",
    )
    buf.bind(torch=torch)

    with buf.indent():
        buf.writeline("stack = torch._C._functorch.peek_interpreter_stack()")
        buf.writeline(
            "torch._check(stack is None, lambda: ("
            "\"It looks like you're trying to call a compiled backward "
            'function within vmap/grad/vjp, "'
            " \"which isn't supported. Try wrapping vmap inside "
            'torch.compile, or skip compiling the "'
            ' "backward function."),)'
        )

        if deterministic is not None and not deterministic:
            buf.writeline("_gd = torch.are_deterministic_algorithms_enabled()")
            buf.writeline(
                "torch._check(not _gd, lambda: ("
                "'This compiled backward function is being run with '"
                " 'torch.use_deterministic_algorithms(True), '"
                " 'but it was previously generated during the forward function"
                " while '"
                " 'torch.use_deterministic_algorithms(False) was set.'))"
            )

        buf.writeline(f"if len(flat_args) != {expected_grad_outs}:")
        with buf.indent():
            buf.writeline(
                f"raise AssertionError("
                f"f'expected {expected_grad_outs} grad_outs, "
                f"got {{len(flat_args)}}')"
            )

        if all_surviving:
            items = ", ".join(f"flat_args[{i}]" for i in all_surviving)
            buf.writeline(f"_bw_grads = [{items}]")
        else:
            buf.writeline("_bw_grads = []")

        buf.writeline("if isinstance(flat_args, list):")
        with buf.indent():
            buf.writeline("flat_args.clear()")

        buf.writeline("_n_saved = len(ctx_saved_tensors)")

        parts = [
            "*ctx_symints",
            "*ctx_saved_tensors",
            "*ctx_opaque_objects",
            "*_bw_grads",
        ]
        if num_backward_tokens > 0:
            parts.append(f"*([None] * {num_backward_tokens})")
        if is_rng_op_functionalized:
            buf.bind(_get_rng_state_=CUDARngStateHelper.get_torch_state_as_tuple)
            parts.append("*_get_rng_state_()")
        buf.writeline(f"all_args = [{', '.join(parts)}]")
        buf.writeline("del ctx_saved_tensors")

        buf.writeline("_ts = len(ctx_symints) + _n_saved + len(ctx_opaque_objects)")
        buf.writeline(f"_te = _ts + {num_flat_bw_args_with_grads}")

        buf.bind(
            _process_tangent_=AOTDispatchAutograd.process_runtime_tangent,
            _tangent_metas_=fw_metadata.subclass_tangent_meta,
            _tangent_descs_=fw_metadata.traced_tangents_descs,
            _compile_id_=fw_metadata.compile_id_str,
            _stack_traces_=fw_metadata.tangent_source_stack_traces or (),
            _preserve_layout_=preserve_tangent_layout,
        )

        if has_subclass:
            buf.bind(_chain_=itertools.chain.from_iterable)

            buf.writeline("_tangents = all_args[_ts:_te]")
            buf.writeline(
                f"if len(_tangents) != {len(fw_metadata.subclass_tangent_meta)}:"
            )
            with buf.indent():
                buf.writeline(
                    "raise RuntimeError("
                    "'The grad inputs should be same number as forward output tangents')"
                )
            buf.writeline(
                "_fpt = list(_chain_("
                "_process_tangent_(t, m, idx, desc, _compile_id_, "
                "_stack_traces_[idx] if _stack_traces_ else None, "
                "preserve_layout=_preserve_layout_)[1] "
                "for idx, (t, m, desc) in enumerate("
                "zip(_tangents, _tangent_metas_, _tangent_descs_))))"
            )

            if codegen_unwrap_fn is not None:
                buf.bind(_unwrap_=codegen_unwrap_fn)
            else:
                buf.bind(_unwrap_=_unwrap_no_symints)
            buf.writeline(
                "all_args = _unwrap_(all_args[:_ts]) + _fpt + _unwrap_(all_args[_te:])"
            )
        elif num_flat_bw_args_with_grads > 0:
            buf.writeline(f"for j in range({num_flat_bw_args_with_grads}):")
            with buf.indent():
                buf.writeline("_i = _ts + j")
                buf.writeline(
                    "all_args[_i] = _process_tangent_(all_args[_i], "
                    "_tangent_metas_[j], j, _tangent_descs_[j], _compile_id_, "
                    "_stack_traces_[j] if _stack_traces_ else None, "
                    "preserve_layout=_preserve_layout_)[0]"
                )

        if has_mutations_in_bw:
            buf.writeline("if torch.is_grad_enabled():")
            with buf.indent():
                buf.writeline(
                    "raise RuntimeError("
                    "'aot_autograd does not support input mutations with "
                    "requires_grad in backward for create_graph=True')"
                )

        if validate_input_aliases is not None:
            buf.bind(_validate_input_aliases_=validate_input_aliases)
            buf.writeline("_validate_input_aliases_(all_args)")

        buf.writeline("return all_args")

    return buf.build()


def _codegen_backward_epilogue(
    fw_metadata: ViewAndMutationMeta,
    maybe_subclass_meta: SubclassMeta | None,
    codegen_wrap_fn: Callable[..., Any] | None,
) -> Callable[..., Any]:
    from .codegen import PySourceBuilder

    num_bw_tokens = fw_metadata.num_backward_tokens
    is_rng = fw_metadata.is_rng_op_functionalized
    has_subclass = maybe_subclass_meta is not None

    if has_subclass:
        args = "out, make_subclass_override=None"
    else:
        args = "out"
    buf = PySourceBuilder(
        "_backward_epilogue", args=args, artifact_name="backward_epilogue"
    )

    with buf.indent():
        if num_bw_tokens > 0:
            buf.writeline(f"out = out[:-{num_bw_tokens}]")

        if is_rng:
            if fw_metadata.num_outputs_rng_offset != 1:
                raise AssertionError(
                    f"expected num_outputs_rng_offset == 1, got {fw_metadata.num_outputs_rng_offset}"
                )
            buf.bind(_set_offset_=CUDARngStateHelper.set_new_offset)
            buf.writeline("_oi = len(out) - 1")
            buf.writeline("_set_offset_(out[_oi])")
            buf.writeline("out = out[:_oi] + out[_oi + 1:]")

        buf.writeline("out = tuple(out)")

        if has_subclass:
            buf.bind(_wrap_subclasses_=wrap_tensor_subclasses)
            if (
                maybe_subclass_meta.grad_input_metas is None
            ):  # pyrefly: ignore [missing-attribute]
                raise AssertionError("grad_input_metas must not be None")
            buf.bind(
                _grad_input_metas_=maybe_subclass_meta.grad_input_metas
            )  # pyrefly: ignore [missing-attribute]
            if codegen_wrap_fn is not None:
                buf.bind(_wrap_=codegen_wrap_fn)
                buf.writeline("if make_subclass_override is None:")
                with buf.indent():
                    buf.writeline("return _wrap_(out)")
            buf.writeline(
                "return _wrap_subclasses_(out, "
                "subclass_metas=_grad_input_metas_, "
                "included_subclass_symints=True, is_runtime=True, "
                "make_subclass_override=make_subclass_override)"
            )
        else:
            buf.writeline("return out")

    return buf.build()


def _codegen_compiled_forward(
    fw_metadata: ViewAndMutationMeta,
    backward_state_indices: list[int],
    disable_amp: bool,
    num_rng: int,
) -> Callable[..., Any]:
    from .codegen import PySourceBuilder

    buf = PySourceBuilder(
        "_compiled_forward",
        args="ctx, args, _rng_add_, _save_, _finalize_, _compiled_fw_",
        artifact_name="compiled_function_forward",
    )
    buf.bind(torch=torch, BackwardState=BackwardState)

    with buf.indent():
        if backward_state_indices:
            idx = backward_state_indices[0]
            buf.writeline(f"_bw_state = args[{idx}]")
            buf.writeline("if not isinstance(_bw_state, BackwardState):")
            with buf.indent():
                buf.writeline(
                    "raise AssertionError("
                    "f'expected BackwardState, got {type(_bw_state)}')"
                )
            buf.writeline("ctx._compiled_autograd_backward_state = _bw_state")

        if num_rng > 0:
            buf.writeline("args = _rng_add_(ctx, args)")

        if disable_amp:
            buf.bind(_DisableAutocast_=torch._C._DisableAutocast)
            buf.writeline("with _DisableAutocast_():")
            with buf.indent():
                buf.writeline("fw_outs = _compiled_fw_(list(args))")
                _codegen_normalize_as_list(buf, "fw_outs", indent_level=2)
        else:
            buf.writeline("fw_outs = _compiled_fw_(list(args))")
            _codegen_normalize_as_list(buf, "fw_outs", indent_level=1)

        # Under cudagraphs the compiled forward returns a static copy of an input
        # it reads, so save the caller's tensor for inputs the backward writes to.
        if fw_metadata.saved_tensor_inputs_mutated_in_bw:
            start = fw_metadata.tensors_saved_for_backwards_slice.start
            for k, i in fw_metadata.saved_tensor_inputs_mutated_in_bw.items():
                buf.writeline(f"fw_outs[{start + k}] = args[{i}]")

        buf.writeline("_save_(ctx, fw_outs)")
        buf.writeline("return _finalize_(ctx, fw_outs)")

    return buf.build()


def _codegen_save_from_forward(fw_metadata: ViewAndMutationMeta) -> Callable[..., Any]:
    """Codegen'd _AutogradSavedState.save_from_forward with the saved-output slices
    and per-tensor detach decisions resolved at compile time."""
    from .codegen import PySourceBuilder

    def slice_src(s: slice) -> str:
        start = "" if s.start is None else s.start
        stop = "" if s.stop is None else s.stop
        return f"{start}:{stop}"

    vc_slice = fw_metadata.tensors_saved_for_backwards_with_vc_check_slice
    no_vc_slice = fw_metadata.tensors_saved_for_backwards_no_vc_check_slice
    symints_slice = fw_metadata.symints_saved_for_backwards_slice
    opaque_slice = fw_metadata.opaque_objects_saved_for_backwards_slice
    is_graph_input = fw_metadata.saved_tensor_is_graph_input
    num_no_vc_check = fw_metadata.num_tensors_saved_with_no_vc_check
    if num_no_vc_check is None:
        raise AssertionError("num_tensors_saved_with_no_vc_check must not be None")
    num_vc_check = len(is_graph_input) - num_no_vc_check

    buf = PySourceBuilder(
        "_save_from_forward",
        args="ctx, fw_outs",
        artifact_name="compiled_function_save_from_forward",
    )
    buf.bind(
        torch=torch,
        is_custom_class=is_custom_class,
        CustomClassBase=CustomClassBase,
        _mark_dynamic_=mark_dynamo_propagated_dynamic_indices,
    )

    with buf.indent():
        buf.writeline(f"_symints = fw_outs[{slice_src(symints_slice)}]")
        buf.writeline(f"_opaque = fw_outs[{slice_src(opaque_slice)}]")
        if config.debug_assert:
            buf.writeline(f"_vc = fw_outs[{slice_src(vc_slice)}]")
            buf.writeline(f"_no_vc = fw_outs[{slice_src(no_vc_slice)}]")
            checks = (
                ("_vc", "isinstance(x, torch.Tensor)", "tensors_saved_with_vc_check to be Tensors"),
                ("_no_vc", "isinstance(x, torch.Tensor)", "tensors_saved_no_vc_check to be Tensors"),
                ("_symints", "isinstance(x, (int, float, torch.SymInt, torch.SymFloat))", "symint_outs to be int/float/SymInt/SymFloat"),
                ("_opaque", "is_custom_class(type(x)) or isinstance(x, CustomClassBase)", "opaque_object_outs to be opaque types"),
            )  # fmt: skip
            for name, cond, expected in checks:
                buf.writeline(f"if not all({cond} for x in {name}):")
                with buf.indent():
                    buf.writeline(
                        f"raise AssertionError(f'expected all {expected}, "
                        f"got types: {{[type(x) for x in {name}]}}')"
                    )

        # See Note [Detaching saved tensors in AOTAutograd]
        names = []
        for i, graph_input in enumerate(is_graph_input):
            name = f"_t{i}"
            names.append(name)
            # Saved tensors with and without VC checks are contiguous; see
            # ViewAndMutationMeta.tensors_saved_for_backwards_slice
            buf.writeline(f"{name} = fw_outs[{fw_metadata.num_forward + i}]")
            if not graph_input:
                buf.writeline(f"if {name}._is_view():")
                with buf.indent():
                    buf.writeline(f"{name} = {name}.detach()")

        for idx, dims in fw_metadata.dynamic_saved_tensors_idxs.items():
            dims_name = buf.bind_value("_dyn_dims", dims)
            buf.writeline(f"_mark_dynamic_({names[idx]}, {dims_name})")

        buf.writeline(f"ctx.save_for_backward({', '.join(names[:num_vc_check])})")
        buf.writeline(f"ctx._tensors_no_vc_check = [{', '.join(names[num_vc_check:])}]")
        buf.writeline("ctx.symints = _symints")
        buf.writeline("ctx.opaque_objects = _opaque")

    return buf.build()


def _codegen_compiled_backward(
    num_rng: int,
    num_tensors_no_vc_check: int | None,
    inputs_require_grad: bool,
) -> Callable[..., Any]:
    from .codegen import PySourceBuilder

    buf = PySourceBuilder(
        "_compiled_backward",
        args="_flat_args_, _ctx_, _prologue_,"
        " _rng_add_, _impl_, _epilogue_, _double_bw_",
        artifact_name="compiled_function_backward",
    )
    buf.bind(torch=torch, functools=functools)

    with buf.indent():
        buf.writeline(
            "if len(_flat_args_) != 1 or not isinstance(_flat_args_[0], list):"
        )
        with buf.indent():
            buf.writeline(
                "raise AssertionError("
                "'Compiled backward expects grads as a single mutable list '"
                " f'argument, but got {len(_flat_args_)} args. '"
                " 'Grads must be passed as [grad0, grad1, ...] to allow '"
                " 'freeing individual grads mid-backward.')"
            )
        buf.writeline("grad_args = _flat_args_[0]")
        buf.writeline("del _flat_args_")

        if num_tensors_no_vc_check is not None and num_tensors_no_vc_check > 0:
            buf.writeline(
                "_saved = (*_ctx_.saved_tensors, *_ctx_._tensors_no_vc_check)"
            )
        else:
            buf.writeline("_saved = _ctx_.saved_tensors")

        buf.writeline(
            "all_args = _prologue_(_saved, _ctx_.symints,"
            " _ctx_.opaque_objects, grad_args)"
        )
        buf.writeline("del _saved")

        if num_rng > 0:
            buf.writeline("_rng_add_(_ctx_, all_args)")

        buf.writeline("def impl_fn(double_ctx=None):")
        with buf.indent():
            buf.writeline("out = _impl_(_ctx_, all_args)")
            buf.writeline("return _epilogue_(out)")

        buf.writeline(
            "if (torch._C._is_key_in_tls('context')"
            " and (_cc := torch._C._get_obj_in_tls('context')) is not None):"
        )
        with buf.indent():
            buf.writeline("impl_fn = functools.partial(_cc.copy().run, impl_fn)")

        if inputs_require_grad:
            buf.writeline("if torch.is_grad_enabled():")
        else:
            buf.writeline(
                "_ng = torch.is_grad_enabled() and any("
                "t.requires_grad for t in all_args if isinstance(t, torch.Tensor))"
            )
            buf.writeline("if _ng:")
        with buf.indent():
            buf.writeline("return _double_bw_(_ctx_, impl_fn, all_args)")
        buf.writeline("return impl_fn()")

    return buf.build()


def _project_original_view_gradients(ctx: Any, grads: Sequence[Any]) -> tuple[Any, ...]:
    projected = list(grads)
    for idx, view in ctx.original_input_views.items():
        grad = projected[idx]
        if grad is None:
            continue
        grad = grad.reshape(-1)[view.storage_offset() :]
        grad = grad.as_strided(view.size(), view.stride())
        projected[idx] = grad
    return tuple(projected)


@dataclass
class _AOTDispatchAutogradFunctionFactory:
    spec: AOTDispatchAutogradCompileSpec

    def build(self) -> type[torch.autograd.Function]:
        nullable_cotangent_positions = _nullable_output_cotangent_positions(self.spec)
        compile_id = CompileContext.current_compile_id()
        compile_id_str = str(compile_id) if compile_id is not None else None
        self.spec.fw_metadata.compile_id_str = compile_id_str

        saved_state = _AutogradSavedState(self.spec.fw_metadata)
        forward_epilogue = _AutogradForwardEpilogue(self.spec.fw_metadata)
        rng_state = _AutogradRngStateTracker(
            num_rng=self.spec.fw_metadata.num_graphsafe_rng_states,
            graphsafe_idx=self.spec.fw_metadata.graphsafe_rng_state_index,
            device=self.spec.fw_metadata.graphsafe_rng_device,
        )
        backward_compiler = _AutogradBackwardCompiler(
            compiled_bw=self.spec.compiled_bw_func,
            lazy_backward_info=self.spec.lazy_backward_info,
            disable_amp=self.spec.disable_amp,
            bw_compiler=self.spec.bw_compiler,
            aot_config=self.spec.aot_config,
            fw_metadata=self.spec.fw_metadata,
            try_save_cache_entry=self.spec.try_save_cache_entry,
            backward_input_signature=self.spec.backward_input_signature,
            compiler_fw_metadata=(
                _get_inner_meta(self.spec.maybe_subclass_meta, self.spec.fw_metadata)
                if self.spec.aot_config.preserve_tangent_layout
                else None
            ),
        )

        compiled_fw_func = self.spec.compiled_fw_func
        compiled_bw_func = self.spec.compiled_bw_func
        maybe_subclass_meta = self.spec.maybe_subclass_meta
        num_symints_saved_for_bw_ = self.spec.num_symints_saved_for_bw
        backward_state_indices = self.spec.backward_state_indices
        disable_amp = self.spec.disable_amp
        lazy_backward_info = self.spec.lazy_backward_info
        aot_config = self.spec.aot_config
        fw_metadata = self.spec.fw_metadata

        _codegen_bw_unwrap_fn = None
        _codegen_bw_wrap_fn = None
        if maybe_subclass_meta is not None:
            from .subclass_codegen import codegen_backward_subclass_fns

            _codegen_bw_unwrap_fn, _codegen_bw_wrap_fn = codegen_backward_subclass_fns(
                grad_input_metas=maybe_subclass_meta.grad_input_metas,
            )

        input_alias_validator = (
            backward_compiler.validate_input_aliases
            if backward_compiler.compiler_fw_metadata is not None
            and backward_compiler.compiler_fw_metadata.indices_of_inputs_that_requires_grad_with_mutations_in_bw
            else None
        )
        _codegen_bw_prologue = _codegen_backward_prologue(
            fw_metadata,
            maybe_subclass_meta,
            _codegen_bw_unwrap_fn,
            aot_config.preserve_tangent_layout,
            validate_input_aliases=input_alias_validator,
        )

        _codegen_bw_epilogue = _codegen_backward_epilogue(
            fw_metadata,
            maybe_subclass_meta,
            _codegen_bw_wrap_fn,
        )

        _codegen_fwd = _codegen_compiled_forward(
            fw_metadata,
            backward_state_indices,
            disable_amp,
            rng_state.num_rng,
        )
        saved_state.save_from_forward = _codegen_save_from_forward(fw_metadata)  # type: ignore[method-assign]

        _codegen_bwd = _codegen_compiled_backward(
            rng_state.num_rng,
            fw_metadata.num_tensors_saved_with_no_vc_check,
            any(inp.requires_grad for inp in fw_metadata.input_info),
        )

        # Codegen for CompiledFunction.forward: emit straight-line TensorAlias
        # wrapping, _unsafe_view, and non-differentiable output collection with
        # all indices resolved at compile time.
        num_mutated_runtime_inps = fw_metadata.num_mutated_inp_runtime_indices
        num_outputs = fw_metadata.num_outputs
        num_outputs_aliased = fw_metadata.num_outputs_aliased

        from .codegen import PySourceBuilder

        buf = PySourceBuilder(
            "_transform_raw_returns",
            args="raw_returns",
            artifact_name="compiled_fn_wrapper",
        )
        buf.bind(TensorAlias=TensorAlias, torch=torch, Tensor=Tensor)

        with buf.indent():
            for i, idx in enumerate(fw_metadata.mutated_inp_runtime_indices):
                info = fw_metadata.input_info[idx]
                if info.mutates_metadata and not info.mutates_data:
                    buf.writeline(f"raw_returns[{i}] = TensorAlias(raw_returns[{i}])")

            for idx in fw_metadata.detach_in_forward_indices:
                ri = num_mutated_runtime_inps + idx
                buf.writeline(f"raw_returns[{ri}] = raw_returns[{ri}].detach()")

            if fw_metadata.num_unsafe_view_outputs > 0:
                for idx in fw_metadata.unsafe_view_out_indices:
                    ri = num_mutated_runtime_inps + idx
                    buf.writeline(f"_o = raw_returns[{ri}]")
                    buf.writeline(
                        f"raw_returns[{ri}] = torch.ops.aten._unsafe_view(_o, _o.shape)"
                    )

            if num_outputs_aliased > 0:
                for idx in fw_metadata.aliased_out_indices:
                    ri = num_mutated_runtime_inps + idx
                    buf.writeline(f"raw_returns[{ri}] = TensorAlias(raw_returns[{ri}])")

            # Non-differentiable output collection: build a list of specific indices
            # at compile time rather than iterating at runtime.
            _non_diff_indices: list[int] = []
            _returns_meta = [
                x
                for x in fw_metadata.input_info
                if x.mutation_type == MutationType.MUTATED_OUT_GRAPH
            ] + list(fw_metadata.output_info)
            for i, meta in enumerate(_returns_meta):
                if (
                    i < num_mutated_runtime_inps + num_outputs
                    and not meta.requires_grad
                ):
                    _non_diff_indices.append(i)
            if _non_diff_indices:
                checks = " + ".join(
                    f"([raw_returns[{i}]] if isinstance(raw_returns[{i}], Tensor) else [])"
                    for i in _non_diff_indices
                )
                buf.writeline(f"non_diff = {checks}")
            else:
                buf.writeline("non_diff = []")
            buf.writeline("return non_diff")

        _codegen_transform_raw_returns: Callable[..., list[Any]] = buf.build()  # type: ignore[assignment]
        # Config variable resolution is expensive; get it off the hot path.
        do_debug_assert = config.debug_assert
        num_forward_returns = fw_metadata.num_forward_returns

        # Monkey-patch forward_epilogue.finalize to use codegen'd transform
        def _codegen_finalize(ctx: Any, fw_outs: Any) -> tuple[Any, ...]:
            raw_returns = list(fw_outs[:num_forward_returns])
            fw_outs_not_requiring_grad = _codegen_transform_raw_returns(raw_returns)
            if do_debug_assert:
                if num_outputs_aliased > 0:
                    intermediates_raw = raw_returns[
                        num_mutated_runtime_inps + num_outputs :
                    ]
                    if any(isinstance(x, TensorAlias) for x in intermediates_raw):
                        raise AssertionError(
                            "expected no TensorAlias in intermediates_raw"
                        )
            if fw_outs_not_requiring_grad:
                ctx.mark_non_differentiable(*fw_outs_not_requiring_grad)
            ctx._materialize_non_diff_grads = False
            if nullable_cotangent_positions:
                ctx.set_materialize_grads(False)
            _snapshot_external_objects(ctx)

            return tuple(raw_returns)

        forward_epilogue.finalize = _codegen_finalize  # type: ignore[method-assign]

        def nullable_backward_graph(
            values: Sequence[Any],
        ) -> tuple[fx.GraphModule | None, tuple[int, ...]]:
            if not isinstance(lazy_backward_info, AutogradLazyBackwardCompileInfo):
                raise AssertionError(
                    "nullable gradients need the backward compile recipe"
                )
            inputs, materialize = _nullable_cotangent_plan(
                values, fw_metadata, lazy_backward_info, nullable_cotangent_positions
            )
            if not any(
                values[index] is None and index not in materialize
                for mask in nullable_cotangent_positions
                for index in mask
            ):
                return None, materialize
            bw_module = copy.deepcopy(
                typing.cast(fx.GraphModule, lazy_backward_info.bw_module)
            )
            _specialize_nullable_gradient_accumulation(bw_module, inputs)
            return bw_module, materialize

        class CompiledFunction(torch.autograd.Function):
            compiled_fw = compiled_fw_func
            compiled_bw = compiled_bw_func
            metadata: ViewAndMutationMeta = fw_metadata  # type: ignore[assignment]
            maybe_subclass_metadata: SubclassMeta | None = maybe_subclass_meta
            num_symints_saved_for_bw = num_symints_saved_for_bw_
            _aot_id = aot_config.aot_id
            _lazy_backward_info = lazy_backward_info
            _bw_prologue_fn = _codegen_bw_prologue
            _bw_has_input_alias_validator = input_alias_validator is not None
            _bw_nullable_graph = (
                staticmethod(nullable_backward_graph)
                if nullable_cotangent_positions
                else None
            )
            _bw_epilogue_fn = _codegen_bw_epilogue
            _fwd_fn = _codegen_fwd
            _bwd_fn = _codegen_bwd
            boxed_grads_call = True
            # Unused views arrive as detached bases, retaining the existing
            # optimization without a caller-view gradient edge to project.
            _original_view_input_indices = tuple(
                i
                for i in self.spec.original_view_input_indices
                if i not in self.spec.indices_of_inps_to_detach
            )
            _project_original_view_gradients = staticmethod(
                _project_original_view_gradients
            )

            @staticmethod
            def _compiled_autograd_key(ctx: Any) -> tuple[Any, ...]:
                return (ctx._autograd_function_id, *ctx.symints)

            @staticmethod
            # pyrefly: ignore [bad-override]
            def forward(ctx: Any, *deduped_flat_tensor_args: Any) -> Any:
                if CompiledFunction._original_view_input_indices:
                    args = list(deduped_flat_tensor_args)
                    original_input_views: dict[int, Tensor] = {}
                    ctx.original_input_views = original_input_views
                    for idx in CompiledFunction._original_view_input_indices:
                        view = args[idx]
                        base = view._base
                        meta_base = torch.empty_strided(
                            base.size(), base.stride(), dtype=base.dtype, device="meta"
                        )
                        meta_view = meta_base.as_strided(
                            view.size(),
                            view.stride(),
                            view.storage_offset() - base.storage_offset(),
                        )
                        original_input_views[idx] = meta_view
                        args[idx] = base
                    deduped_flat_tensor_args = tuple(args)
                return CompiledFunction._fwd_fn(
                    ctx,
                    deduped_flat_tensor_args,
                    rng_state.add_forward_args,
                    saved_state.save_from_forward,
                    forward_epilogue.finalize,
                    CompiledFunction.compiled_fw,
                )

            @staticmethod
            def backward(ctx: Any, *flat_args: Any) -> tuple[Any, ...]:
                if nullable_cotangent_positions:
                    if not isinstance(
                        lazy_backward_info, AutogradLazyBackwardCompileInfo
                    ):
                        raise AssertionError(
                            "nullable gradients need the backward compile recipe"
                        )
                    _materialize_nonnullable_output_cotangents(
                        ctx,
                        flat_args[0],
                        fw_metadata,
                        lazy_backward_info,
                        nullable_cotangent_positions,
                    )
                grads = CompiledFunction._bwd_fn(
                    flat_args,
                    ctx,
                    CompiledFunction._bw_prologue_fn,
                    rng_state.add_backward_args,
                    CompiledFunction._backward_impl,
                    CompiledFunction._bw_epilogue_fn,
                    CompiledFunction._double_backward,
                )
                if CompiledFunction._original_view_input_indices:
                    grads = CompiledFunction._project_original_view_gradients(
                        ctx, grads
                    )
                return grads

            @staticmethod
            def _double_backward(
                ctx: Any, impl_fn: Callable[..., Any], all_args: list[Any]
            ) -> Any:
                # Ensure that the graph is connected, and error if double backward is performed.
                # See comment for why once_differentiable is not sufficient:
                # https://github.com/pytorch/pytorch/pull/92348/files#r1072962107
                class CompiledFunctionBackward(torch.autograd.Function):
                    # CompiledFunctionBackward is not yet supported in dynamo skipfiles
                    _aot_id = aot_config.aot_id

                    @staticmethod
                    # pyrefly: ignore [bad-override]
                    def forward(double_ctx: Any, *unused_args: Any) -> Any:
                        return impl_fn(double_ctx)

                    @staticmethod
                    def backward(ctx: Any, *args: Any) -> None:
                        raise RuntimeError(
                            "torch.compile with aot_autograd does not currently support double backward"
                        )

                CompiledFunctionBackward._compiled_autograd_key = (  # type: ignore[method-assign]
                    CompiledFunction._compiled_autograd_key
                )

                # Saved tensors are detached (forward runs under no-grad), so no
                # real arg requires grad.  Prepend a dummy requires_grad=True
                # input so CompiledFunctionBackward.apply attaches a grad_fn and
                # gradient outputs report requires_grad=True for create_graph=True.
                if not any(
                    t.requires_grad for t in all_args if isinstance(t, torch.Tensor)
                ):
                    all_args = [torch.empty(0, requires_grad=True)] + all_args
                return CompiledFunctionBackward.apply(*all_args)

            @staticmethod
            def _backward_impl(ctx: Any, all_args: list[Any]) -> Any:
                # compiled autograd reimplements this function at proxy_call_aot_backward
                if backward_state_indices:
                    raise AssertionError("BackwardState requires CompiledAutograd")
                ctx.maybe_clear_saved_tensors()

                saved_tensors_use_once = (
                    not torch._C._autograd._get_current_graph_task_keep_graph()
                )
                compiled_bw = backward_compiler.get_or_compile(
                    saved_tensors_use_once=saved_tensors_use_once, all_args=all_args
                )
                CompiledFunction.compiled_bw = compiled_bw

                if (
                    torch._functorch.config.donated_buffer
                    and not saved_tensors_use_once
                    and fw_metadata.bw_donated_idxs != []
                ):
                    torch._check(
                        False,
                        lambda: (
                            "This backward function was compiled with non-empty donated "
                            "buffers which requires create_graph=False and retain_graph=False. "
                            "Please keep backward(create_graph=False, retain_graph=False) "
                            "across all backward() function calls, or set "
                            "torch._functorch.config.donated_buffer=False to disable "
                            "donated buffer."
                        ),
                    )

                for idx, obj in getattr(ctx, "_external_objects", {}).items():
                    set_external_object_by_index(idx, obj)

                return call_func_at_runtime_with_args(
                    compiled_bw,
                    all_args,
                    steal_args=True,
                    disable_amp=disable_amp,
                )

        return CompiledFunction


# This is wrapped in a class just for namespacing purposes
# No need to make it into an actual CompilerWrapper because it doesn't fit the abstract as cleanly
class AOTDispatchAutograd:
    @staticmethod
    def _raise_tangent_metadata_error(
        expected_type: type | None,
        expected_meta: object,
        runtime_type: type,
        runtime_meta: object,
        orig_x: torch.Tensor,
        tangent_idx: int | None,
        tangent_desc: AOTInput | None,
        compile_id_str: str | None,
        tangent_stack_trace: str | None,
    ) -> RuntimeError:
        expected_subclass_got_plain_tensor = (
            expected_type is not None
            and expected_type is not torch.Tensor
            and runtime_type is torch.Tensor
        )
        if expected_subclass_got_plain_tensor:
            tangent_msg = ""
            if tangent_idx is not None:
                tangent_msg = f" (tangent index: {tangent_idx})"

            output_hint = ""
            if tangent_desc is not None:
                from .descriptors import PlainAOTOutput, TangentAOTInput

                if isinstance(tangent_desc, TangentAOTInput) and isinstance(
                    tangent_desc.output, PlainAOTOutput
                ):
                    idx = tangent_desc.output.idx
                    output_hint = f"\n\nThe problematic output is: forward output at index {idx} (0-indexed)"
                else:
                    output_hint = (
                        f"\n\nThe problematic output is: {tangent_desc.expr()}"
                    )

            graph_hint = ""
            if compile_id_str is not None:
                graph_hint = (
                    f"\n\nThis error occurred in compiled graph [{compile_id_str}]."
                )

            stack_trace_hint = ""
            if tangent_stack_trace is not None:
                stack_trace_hint = (
                    f"\n\nThe forward output was created here:\n{tangent_stack_trace}"
                )

            return RuntimeError(
                f"""
During the backward, we encountered a tensor subclass where we guessed its
metadata incorrectly.
Expected a {expected_type.__name__} tangent but got a plain Tensor{tangent_msg}.
This happens when a compiled function returns multiple outputs that
require gradients, but .backward() is only called on some of them.
To fix: call .detach() on forward outputs you don't need gradients for.{output_hint}{graph_hint}{stack_trace_hint}

This error is also more likely to occur if your compiled model is suffering
from a large number of graph breaks. For more advice on finding and fixing
graph breaks, see:
https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/compile/programming_model.graph_breaks_index.html

For more info about this error, see:
https://github.com/pytorch/pytorch/issues/172556"""
            )
        else:
            return RuntimeError(
                f"""
During the backward, we encountered a tensor subclass where we guessed its
metadata incorrectly.
Expected: {expected_meta} (type {expected_type}),
got: {runtime_meta} (type {runtime_type}), shape: {orig_x.shape}.
Your tensor subclass must implement __coerce_same_metadata_as_tangent__."""
            )

    @staticmethod
    def process_runtime_tangent(
        x: Any,
        meta: PlainTensorMeta | SubclassCreationMeta,
        tangent_idx: int | None = None,
        tangent_desc: AOTInput | None = None,
        compile_id_str: str | None = None,
        tangent_stack_trace: str | None = None,
        *,
        preserve_layout: bool = False,
    ) -> tuple[Any, list[Any]]:
        if not isinstance(x, torch.Tensor):
            return x, [x]

        if is_fake_tensor(x):
            if not meta.memory_format:
                raise AssertionError(
                    "meta.memory_format must not be None for FakeTensor"
                )
            if not preserve_layout:
                x = coerce_to_expected_memory_format(x, meta.memory_format)
            return x, [x]

        expected_type: type | None = torch.Tensor
        expected_meta = None
        if isinstance(meta, SubclassCreationMeta):
            expected_type = meta.original_subclass_type
            expected_meta = meta.meta

        runtime_type = type(x)
        # When we're inside compiled autograd's AOTDispatcher step,
        # regular Tensors look like FunctionalTensors.
        # Tensor subclasses still look like Tensor subclasses though.
        if isinstance(x, torch._subclasses.functional_tensor.FunctionalTensor):
            runtime_type = torch.Tensor

        runtime_meta = None
        runtime_subclass_keys: Sequence[str] = []

        if is_traceable_wrapper_subclass(x):
            runtime_subclass_keys, runtime_meta = x.__tensor_flatten__()

        def maybe_coerce(x: torch.Tensor) -> torch.Tensor | None:
            same_type: bool = expected_type == runtime_type
            same_meta: bool = expected_meta == runtime_meta

            if same_type and same_meta:
                return x

            if not hasattr(x, "__coerce_same_metadata_as_tangent__"):
                return None

            if same_type:
                # Backward Compatibility, as some Subclass impls can have original 1-arg function.
                return x.__coerce_same_metadata_as_tangent__(expected_meta)

            return x.__coerce_same_metadata_as_tangent__(expected_meta, expected_type)

        # Coerce to expected type and metadata
        orig_x = x
        x = maybe_coerce(x)
        if x is None:
            raise AOTDispatchAutograd._raise_tangent_metadata_error(
                expected_type,
                expected_meta,
                runtime_type,
                runtime_meta,
                orig_x,
                tangent_idx,
                tangent_desc,
                compile_id_str,
                tangent_stack_trace,
            )

        # Coerce to expected memory format
        if not meta.memory_format:
            raise AssertionError("meta.memory_format must not be None")
        if not preserve_layout:
            x = coerce_to_expected_memory_format(x, meta.memory_format)

        if not is_traceable_wrapper_subclass(x):
            return x, [x]

        if not isinstance(meta, SubclassCreationMeta):
            raise AssertionError(f"expected SubclassCreationMeta, got {type(meta)}")
        if orig_x is not x:
            runtime_subclass_keys = x.__tensor_flatten__()[0]

        if len(meta.attrs) != len(runtime_subclass_keys):
            raise AssertionError(
                f"expected len(meta.attrs) == len(runtime_subclass_keys), "
                f"got {len(meta.attrs)} != {len(runtime_subclass_keys)}"
            )
        leaves = []
        for attr, attr_meta in meta.attrs.items():
            if isinstance(attr_meta, OpaqueMeta):
                # Opaques aren't differentiable but occupy a flat arg slot.
                leaves.append(getattr(x, attr))
                continue
            elem = getattr(x, attr)
            new_elem, elem_leaves = AOTDispatchAutograd.process_runtime_tangent(
                elem, attr_meta, preserve_layout=preserve_layout
            )
            if new_elem is not elem:
                setattr(x, attr, new_elem)
            leaves.extend(elem_leaves)

        return x, leaves

    @staticmethod
    def post_compile(spec: AOTDispatchAutogradCompileSpec) -> Callable[..., Any]:
        compiled_function_cls = _AOTDispatchAutogradFunctionFactory(spec).build()
        return RuntimeWrapper(
            indices_of_inps_to_detach=spec.indices_of_inps_to_detach,
            trace_joint=True,
            disable_amp=spec.disable_amp,
            original_view_input_indices=spec.original_view_input_indices,
            original_view_output_info=spec.original_view_output_info,
        ).post_compile(
            compiled_function_cls.apply,
            spec.aot_config,
            runtime_metadata=spec.fw_metadata,
        )


@dataclass
class DebugAssertWrapper(CompilerWrapper):
    flat_requires_grad: list[bool | None] = field(default_factory=list)

    def post_compile(
        self,
        compiled_fn: Callable[..., Any],
        aot_config: AOTConfig,
        *,
        runtime_metadata: ViewAndMutationMeta,
    ) -> Callable[..., Any]:
        from .codegen import PySourceBuilder

        buf = PySourceBuilder(
            "inner_fn", args="args", artifact_name="debug_assert_wrapper"
        )
        buf.bind(compiled_fn=compiled_fn)
        with buf.indent():
            for i, can_require_grad in enumerate(self.flat_requires_grad):
                if can_require_grad is None:
                    buf.writeline(
                        f"if isinstance(args[{i}], Tensor):"
                        f" raise AssertionError("
                        f"'expected non-Tensor for arg {i}, got Tensor')"
                    )
                elif not can_require_grad:
                    msg_name = buf.bind_value(
                        "_msg",
                        format_guard_bug_msg(
                            aot_config,
                            f"{describe_input(i, aot_config)} would not require grad",
                        ),
                    )
                    buf.writeline(
                        f"if args[{i}].requires_grad: raise AssertionError({msg_name})"
                    )
            buf.writeline("return compiled_fn(args)")

        buf.bind(Tensor=Tensor)

        return buf.build(wrapped_fn=compiled_fn)


def pre_compile(
    wrappers: list[CompilerWrapper],
    flat_fn: TraceFn,
    flat_args: list[FxValue],
    flat_args_descs: list[AOTInput],
    aot_config: AOTConfig,
    *,
    fw_metadata: ViewAndMutationMeta,
) -> tuple[TraceFn, list[FxValue], list[AOTInput], ViewAndMutationMeta]:
    """
    Runs a sequence of wrappers on the given function and arguments.
    Mutates wrappers in place.
    """
    for wrapper in wrappers:
        flat_fn, flat_args, flat_args_descs, fw_metadata = wrapper.pre_compile(
            flat_fn, flat_args, flat_args_descs, aot_config, fw_metadata=fw_metadata
        )
    return flat_fn, flat_args, flat_args_descs, fw_metadata


def post_compile(
    wrappers: list[CompilerWrapper],
    compiled_fn: Callable[..., Any],
    aot_config: AOTConfig,
    *,
    runtime_metadata: ViewAndMutationMeta,
) -> tuple[Callable[..., Any], ViewAndMutationMeta]:
    """
    Runs a sequence of wrappers on the given function. Should be called after pre_compile()
    """
    for wrapper in reversed(wrappers):
        compiled_fn = wrapper.post_compile(
            compiled_fn, aot_config, runtime_metadata=runtime_metadata
        )
    return compiled_fn, runtime_metadata


def make_runtime_safe(
    fw_metadata: ViewAndMutationMeta,
    maybe_subclass_meta: SubclassMeta | None,
) -> None:
    """
    Calls make_runtime_safe on all ViewAndMutationMetas.
    Modifies both arguments. Allows ViewAndMutationMetas to
    be safely cached in AOTAutogradCache.
    """
    fw_metadata.make_runtime_safe()
    if maybe_subclass_meta is not None:
        maybe_subclass_meta.fw_metadata.make_runtime_safe()
        if maybe_subclass_meta.grad_input_metas:
            for meta in maybe_subclass_meta.grad_input_metas:
                if isinstance(meta, SubclassCreationMeta):
                    meta.make_runtime_safe()
