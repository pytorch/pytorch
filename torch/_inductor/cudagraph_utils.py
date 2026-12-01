# mypy: disallow-untyped-defs
from __future__ import annotations

import dataclasses
import operator
import re
from collections.abc import Callable
from enum import Enum
from typing import Any, Literal, TYPE_CHECKING, TypeVar

import sympy

import torch
import torch.utils._pytree as pytree
from torch._dynamo.utils import counters, get_metrics_context
from torch._inductor.utils import GraphPartitionMap, InputType
from torch._subclasses.fake_tensor import get_plain_tensors, is_fake
from torch.utils._ordered_set import OrderedSet

from . import config
from .utils import get_first_incompatible_cudagraph_node
from .virtualized import V


if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence, Set as AbstractSet

    from torch._inductor.graph import GraphLowering
    from torch._inductor.output_code import OutputCode

_OC = TypeVar("_OC", bound="OutputCode")


cudagraphs_log = torch._logging.getArtifactLogger(__name__, "cudagraphs")
static_inputs_log = torch._logging.getArtifactLogger(
    __name__, "cudagraph_static_inputs"
)


OutputType = list[int | torch.Tensor | None]
ModelType = Callable[[list[InputType]], OutputType]

_CUDAGRAPH_SUPPORTED_DEVICE_TYPES = frozenset(OrderedSet(["cuda"]))


def cudagraph_trees_generation_cloning() -> Literal["user_visible"] | None:
    mode = config.triton.cudagraph_trees_generation_cloning
    if mode not in (None, "user_visible"):
        raise AssertionError(
            "Expected torch._inductor.config.triton."
            "cudagraph_trees_generation_cloning to be None or 'user_visible', "
            f"got {mode!r}"
        )
    return mode


def cudagraph_trees_clone_live_user_visible_outputs() -> bool:
    return cudagraph_trees_generation_cloning() == "user_visible"


INPUT_STORAGE_MUTATION_TARGETS = (
    torch.ops.aten.set_.default,
    torch.ops.aten.set_.source_Storage,
    torch.ops.aten.set_.source_Storage_storage_offset,
    torch.ops.aten.set_.source_Tensor,
    torch.ops.aten.set_.source_Tensor_storage_offset,
    torch.ops.aten.shallow_copy_data_.default,
)


class CUDAGraphPolicy:
    """Pluggable policy controlling CUDA graph wrapping in Inductor's post_compile.

    Override methods to customize:
      - HOW compiled functions are cudagraph-wrapped (cudagraphify)
      - WHETHER inner CompiledFxGraphs should be wrapped (should_wrap)
      - OUTER wrapping of compound outputs like RegionalOutputCode (wrap_output)

    Set via ``torch._inductor.config.cudagraph_policy``.  When ``None``
    (the default), the existing built-in behaviour is used unchanged.

    Example usage::

        class MyCUDAGraphPolicy(CUDAGraphPolicy):
            def cudagraphify(self, model, example_inputs, static_input_idxs, **kwargs):
                return my_custom_wrapper(model, example_inputs, static_input_idxs)


        with torch._inductor.config.patch("cudagraph_policy", MyCUDAGraphPolicy()):
            compiled_fn = deserialize_artifacts(...)
    """

    def cudagraphify(
        self,
        model: Callable[..., Any],
        example_inputs: Sequence[InputType],
        static_input_idxs: Sequence[int],
        *,
        device_index: int,
        is_backward: bool,
        is_inference: bool,
        **kwargs: Any,
    ) -> Callable[..., Any]:
        """Wrap a single compiled callable with CUDA graph capture/replay.

        Called by ``cudagraph_post_compile`` for each ``CompiledFxGraph``.
        The default delegates to ``compile_fx.cudagraphify`` (cudagraph_trees).

        ``example_inputs`` are the example inputs at post_compile time.
        The default implementation does not forward them because
        ``compile_fx.cudagraphify`` defers graph recording to the first
        real call via an inner closure.  Subclasses that need the
        example inputs for warmup or static-input detection may use them.

        When ``CompiledFxGraph.partition_plan.cudagraphs_per_partition`` is
        True, setting a CUDAGraphPolicy bypasses ``cudagraph_partition_post_compile`` (which wraps
        each partition individually) and routes through ``cudagraph_post_compile``
        instead, so this method wraps the *entire* callable, not individual
        partitions.  Subclasses that need per-partition control should
        handle partitioning internally.
        """
        from torch._inductor.compile_fx import cudagraphify

        return cudagraphify(
            model,
            static_input_idxs,
            device_index=device_index,
            is_backward=is_backward,
            is_inference=is_inference,
            **kwargs,
        )

    def should_wrap(self, compiled_graph: OutputCode) -> bool:
        """Whether to apply cudagraph wrapping to this CompiledFxGraph.

        Called for each inner ``CompiledFxGraph`` during ``post_compile``.
        Return ``False`` to skip wrapping (e.g. when wrapping at the outer
        level via ``wrap_output`` instead).

        Default: ``True`` (wrap everything, same as current behaviour).
        """
        return True

    def wrap_output(self, output_code: _OC) -> _OC:
        """Optional outer-level wrapping after inner post_compile completes.

        Called by ``_compile_fx_inner``, ``BundledOutputCodeLoadable.post_compile``,
        and ``FxGraphCacheLoadable.post_compile`` on the ``OutputCode`` returned
        from ``post_compile``.  Subclasses that only want to wrap specific
        output types should check ``isinstance`` and return the input
        unchanged for types they don't handle.

        Default: identity (no outer wrapping).
        """
        return output_code


@dataclasses.dataclass(frozen=True, slots=True)
class FunctionID:
    "Unique counter of a function wrapped in cudagraphify_impl"

    id: int


@dataclasses.dataclass(frozen=True, slots=True)
class PlaceholderInfo:
    """
    A serializable version of torch.fx.Node that contains information
    pertinent to placeholder stack traces. We use these in logging and error messages
    related to cudagraphs, and will cache these results.
    """

    name: str
    stack_trace: str | None
    # This field is recursive, but never cyclic (since a node never uses itself)
    users: list[PlaceholderInfo]
    mutating_use_stack_trace: str | None


@dataclasses.dataclass(frozen=True, slots=True)
class InputStorageMutationInfo:
    input_idxs: OrderedSet[int]
    stack_trace: str | None


@dataclasses.dataclass(frozen=True, slots=True)
class WrappedFunction:
    """
    Represents a function that you want to record for CUDA graph replay,
    with a little more metadata so we can identify if we have an applicable
    CUDA graph in our CUDA graph tree for it.
    """

    model: Callable[..., Any]
    static_input_idxs: Sequence[int]
    id: FunctionID
    constants: tuple[torch.Tensor, ...]
    placeholders: Sequence[PlaceholderInfo]
    mutated_input_idxs: Sequence[int]
    cudagraph_managed_input_rerecord_limit: int
    cudagraph_managed_input_rerecord_action: Literal["copy", "skip"]
    kernel_free_cudagraph: bool = False
    user_visible_output_idxs: frozenset[int] = dataclasses.field(
        default_factory=frozenset
    )


def get_mutating_use_stack_trace_from_node(
    placeholder_node: torch.fx.Node,
) -> str | None:
    def stack_trace_of(use: torch.fx.Node) -> str | None:
        if stack_trace := use.meta.get("stack_trace", None):
            return stack_trace
        # Functionalization's write-back copy_ has no stack trace, but the op
        # whose result it copies does.
        if use.target is torch.ops.aten.copy_.default:
            src = use.args[1]
            if isinstance(src, torch.fx.Node):
                return src.meta.get("stack_trace", None)
        return None

    # reinplaced uses might have a single, non-copy_ use
    if len(placeholder_node.users) == 1:
        return stack_trace_of(next(iter(placeholder_node.users)))

    for use in placeholder_node.users:
        if use.target is torch.ops.aten.copy_.default and (
            stack_trace := stack_trace_of(use)
        ):
            return stack_trace

    return None


def get_mutating_use_stack_trace(placeholder_info: PlaceholderInfo) -> str | None:
    return placeholder_info.mutating_use_stack_trace


def get_input_storage_mutation_info(
    gm: torch.fx.GraphModule,
) -> InputStorageMutationInfo:
    placeholders = [node for node in gm.graph.nodes if node.op == "placeholder"]
    placeholder_indices = {node: idx for idx, node in enumerate(placeholders)}
    storage_mutation_input_idxs: OrderedSet[int] = OrderedSet()
    stack_trace: str | None = None

    for node in gm.graph.nodes:
        if (
            node.op != "call_function"
            or node.target not in INPUT_STORAGE_MUTATION_TARGETS
        ):
            continue

        mutated_arg = node.args[0] if node.args else None
        # Only direct graph-input set_ rebinds the tensor object that lives
        # outside this graph. set_ on a temporary view/alias does not rebind the
        # input TensorImpl and is handled by the usual mutation checks.
        if (
            isinstance(mutated_arg, torch.fx.Node)
            and mutated_arg in placeholder_indices
        ):
            storage_mutation_input_idxs.add(placeholder_indices[mutated_arg])
            if stack_trace is None:
                stack_trace = node.meta.get("stack_trace", None)

    return InputStorageMutationInfo(storage_mutation_input_idxs, stack_trace)


def get_input_storage_mutation_reason(
    storage_mutation_info: InputStorageMutationInfo,
) -> str | None:
    storage_mutation_input_idxs = storage_mutation_info.input_idxs
    if not storage_mutation_input_idxs:
        return None

    msg = f"input storage mutation ({len(storage_mutation_input_idxs)} instances)"
    if storage_mutation_info.stack_trace:
        return f"{msg}. Found from:\n {storage_mutation_info.stack_trace}"

    return msg


def to_placeholder_info(placeholder_node: torch.fx.Node) -> PlaceholderInfo:
    name = placeholder_node.name
    stack_trace = placeholder_node.meta.get("stack_trace", None)
    users = []
    mutating_use_stack_trace = None
    # Only recurse to users once, since we only care about user's stack traces
    if placeholder_node.op == "placeholder":
        users = [to_placeholder_info(i) for i in placeholder_node.users]
        mutating_use_stack_trace = get_mutating_use_stack_trace_from_node(
            placeholder_node
        )

    return PlaceholderInfo(name, stack_trace, users, mutating_use_stack_trace)


def get_placeholder_info(graph: torch.fx.Graph) -> list[PlaceholderInfo]:
    return [
        to_placeholder_info(node) for node in graph.nodes if node.op == "placeholder"
    ]


def format_default_skip_message(reason: str) -> str:
    return f"skipping cudagraphs due to {reason}"


def get_mutation_stack_trace(
    placeholders: Sequence[PlaceholderInfo],
    mutation_indices: AbstractSet[int] | Sequence[int],
) -> str:
    stack_trace: str | None = ""

    for idx in mutation_indices:
        placeholder = placeholders[idx]
        if stack_trace := get_mutating_use_stack_trace(placeholder):
            break

    msg = format_default_skip_message(
        f"mutated inputs ({len(mutation_indices)} instances)"
    )
    if stack_trace:
        return f"{msg}. Found from : \n {stack_trace}"

    return msg


def check_for_mutation(
    func: WrappedFunction,
    inputs: list[InputType],
    is_cuda_graph_recorded_tensor: Callable[[torch.Tensor], bool],
) -> str | None:
    # Only the tree manager calls this, and tree wrappers allow mutation of static
    # inputs and cudagraph-recorded tensors regardless of triton.cudagraph_trees.
    mutation_indices = [
        idx
        for idx in func.mutated_input_idxs
        if idx not in func.static_input_idxs
        and not is_cuda_graph_recorded_tensor(inputs[idx])  # type: ignore[arg-type]
    ]

    static_inputs_log.debug(
        "check mutation static input indices: %s", func.static_input_idxs
    )
    static_inputs_log.debug("check mutation indices: %s", mutation_indices)

    return (
        get_mutation_stack_trace(func.placeholders, mutation_indices)
        if mutation_indices
        else None
    )


def _get_use_stack_trace(node: torch.fx.Node) -> str | None:
    for use in node.users:
        if stack_trace := use.meta.get("stack_trace", None):
            return stack_trace
    return None


def check_multiple_devices_or_any_cpu_nodes(
    device_node_mapping: dict[torch.device, torch.fx.Node],
    expected_device_type: str | None = None,
    *,
    cpu_nodes_partitioned_out: bool,
) -> str | None:
    # meta tensors are supported since there is no compute
    device_node_mapping.pop(torch.device("meta"), None)

    if cpu_nodes_partitioned_out:
        # Graph partitioning splits cpu ops out of the captured partitions.
        device_node_mapping.pop(torch.device("cpu"), None)

    if cpu_node := device_node_mapping.get(torch.device("cpu")):
        msg = f"cpu device ({cpu_node.name})"
        if stack_trace := _get_use_stack_trace(cpu_node):
            return format_default_skip_message(f"{msg}. Found from : \n {stack_trace}")

        return format_default_skip_message(msg)

    if not device_node_mapping:
        # Everything left was tolerated above (cpu under partitioning, meta), so
        # there is no GPU work to capture. Refuse, but name the real reason
        # rather than falling through to an empty "multiple devices" list.
        return format_default_skip_message("no GPU ops")

    if len(device_node_mapping) == 1 and next(iter(device_node_mapping)).type in (
        _CUDAGRAPH_SUPPORTED_DEVICE_TYPES
        if expected_device_type is None
        else (expected_device_type,)
    ):
        return None

    keys_repr = (repr(key) for key in device_node_mapping)
    return format_default_skip_message(f"multiple devices: {', '.join(keys_repr)}")


def check_caching_allocator_for_cudagraphs() -> str | None:
    """Skip cudagraphs when the CUDA/HIP caching allocator is disabled
    (via ``torch.cuda.caching_allocator_enable(False)`` or the env-var
    bypass ``PYTORCH_NO_(CUDA|HIP)_MEMORY_CACHING``). Cudagraph capture
    pools allocations through the caching allocator; with it bypassed,
    capture appears to succeed but pool tracking diverges (see
    check_memory_pool in cudagraph_trees.py), surfacing as 'storage data
    ptrs not allocated in pool ...' at replay time."""
    if (
        torch.cuda.is_available()
        # pyrefly: ignore [missing-attribute]
        and not torch._C._cuda_cudaCachingAllocator_is_enabled()
    ):
        return format_default_skip_message(
            "cudagraph capture requires the caching allocator; "
            "current allocator is uncached"
        )
    return None


def check_current_accelerator_for_cudagraphs(device_type: str) -> str | None:
    accelerator = torch.accelerator.current_accelerator()
    if accelerator is None:
        return format_default_skip_message(
            f"expected accelerator {device_type!r}, but found none"
        )
    if accelerator.type != device_type:
        return format_default_skip_message(
            f"current accelerator {accelerator.type!r} does not match "
            f"graph device {device_type!r}"
        )
    return None


def check_rng_state_for_cudagraphs(device_type: str) -> str | None:
    device_module = torch.get_device_module(device_type)
    missing = [
        name
        for name in ("get_rng_state", "set_rng_state")
        if not callable(getattr(device_module, name, None))
    ]
    if missing:
        return format_default_skip_message(
            "cudagraph capture requires accelerator RNG state support; "
            f"missing {', '.join(missing)}"
        )
    return None


def check_lowering_disable_cudagraph(
    device_node_mapping: dict[torch.device, torch.fx.Node],
    device_type: str = "cuda",
    *,
    cpu_nodes_partitioned_out: bool,
) -> str | None:
    if device_type == "cuda":
        if reason := check_caching_allocator_for_cudagraphs():
            return reason

    return check_multiple_devices_or_any_cpu_nodes(
        device_node_mapping,
        expected_device_type=device_type,
        cpu_nodes_partitioned_out=cpu_nodes_partitioned_out,
    )


def _with_subgraphs(graph: GraphLowering) -> Iterator[GraphLowering]:
    yield graph
    for subgraph in graph.seen_subgraphs.values():
        if subgraph.graph is not None:
            yield from _with_subgraphs(subgraph.graph)


def _with_fx_subgraphs(
    module: torch.nn.Module, seen: OrderedSet[torch.fx.GraphModule] | None = None
) -> Iterator[torch.fx.GraphModule]:
    # Also covers higher-order ops whose bodies aren't lowered as subgraphs,
    # e.g. the control_deps wrapping stream ops.
    seen = OrderedSet() if seen is None else seen
    if not isinstance(module, torch.fx.GraphModule) or module in seen:
        return
    seen.add(module)
    yield module
    for node in module.graph.find_nodes(op="get_attr"):
        yield from _with_fx_subgraphs(operator.attrgetter(node.target)(module), seen)


def cuda_graph_update_addresses_enabled() -> bool:
    """Whether the AOTI wrapper being generated reports Triton launches to the
    runtime's CudaGraphUpdater and defines _update_input_addresses."""
    # The configs first: with them off, codegen helpers run without a graph.
    return bool(
        config.aot_inductor.cudagraphs
        and config.aot_inductor.cudagraphs_update_addresses
        and V.graph.aot_mode
    )


def _storage_root(graph: GraphLowering, name: str) -> tuple[str, int | None]:
    """The buffer whose storage `name` is, following views (NonOwningLayout)
    and mutations, with the view's byte offset into it; None when the offset
    depends on a symbol."""
    from . import ir

    offset: int | None = 0
    name = graph.scheduler.mutation_real_name.get(name, name)
    seen: OrderedSet[str] = OrderedSet()
    while name not in seen:
        seen.add(name)
        layout = getattr(graph.try_get_buffer(name), "layout", None)
        if isinstance(layout, ir.NonOwningLayout):
            view = layout.view
            elements = sympy.sympify(graph.sizevars.simplify(view.get_layout().offset))
            if offset is not None and elements.is_number:
                offset += int(elements) * view.get_dtype().itemsize
            else:
                offset = None
            name = view.get_name()
        elif isinstance(layout, ir.MutationLayoutSHOULDREMOVE):
            name = layout.target.get_name()
        else:
            break
    return name, offset


# An inline view of a buffer as the C++ wrapper passes it to a kernel:
# [wrap_with_raii_handle_if_needed(]reinterpret_tensor_wrapper(name, ndim,
# sizes, strides, offset)[)].
_REINTERPRET_ARG = re.compile(
    r"(?:wrap_with_raii_handle_if_needed\()?"
    r"reinterpret_tensor_wrapper\((\w+), \d+, \w+, \w+, ((?:[^(),]|\([^()]*\))+)\)\)?"
)


def cuda_graph_update_target(arg: str) -> tuple[int, int | None] | None:
    """The graph input that a kernel argument (a buffer's name, or an inline
    view of one, as user-defined Triton kernels get) points into, as (index,
    byte offset); None for intermediates, outputs and constants, which don't
    move. The offset is None when it depends on a symbol, e.g. a dynamic batch
    size: it is fixed within one captured graph, so the runtime takes it from
    the capture."""
    from .graph import SubgraphLowering

    if isinstance(V.graph, SubgraphLowering):
        # Its inputs aren't the model's; capture fails if a launch here reads one.
        return None
    offset: int | None = 0
    if view := _REINTERPRET_ARG.fullmatch(arg):
        name = view.group(1)
        literal = view.group(2).strip().removesuffix("L")
        if re.fullmatch(r"-?\d+", literal):
            offset = int(literal) * V.graph.get_dtype(name).itemsize
        else:
            offset = None
    elif re.fullmatch(r"\w+", arg):
        name = arg
    else:
        return None
    name, view_offset = _storage_root(V.graph, name)
    if name not in V.graph.graph_inputs:
        return None
    if offset is not None and view_offset is not None:
        offset += view_offset
    else:
        offset = None
    return V.graph.graph_input_names.index(name), offset


def cuda_graph_update_addresses_refusal(graph: GraphLowering) -> str | None:
    """Why the model can't use the update-addresses mode: a replay can only
    repoint Triton kernels, while other device work (library calls, fallback
    and proxy-executor ops, copies, non-Triton templates) keeps its captured
    addresses. Names the first such op that reads or writes a graph input."""
    from . import ir

    updatable = (
        ir.NopKernel,
        ir.UserDefinedTritonKernel,
        ir.TMADescriptor,
        ir.AssertScalar,
    )

    def not_updatable(op: object) -> bool:
        if isinstance(op, ir.TemplateBuffer):
            return not isinstance(op, ir.TritonTemplateBuffer)
        return isinstance(op, ir.ExternKernel) and not isinstance(op, updatable)

    inputs = {_storage_root(graph, name)[0]: name for name in graph.graph_inputs}
    for snode in graph.scheduler.nodes:
        for node in snode.get_nodes():
            op = node.node
            if not not_updatable(op):
                continue
            deps = (*node.read_writes.reads, *node.read_writes.writes)
            names = OrderedSet(dep.name for dep in deps)
            names.update(buf.get_name() for buf in node.get_outputs())
            for name in names:
                root = _storage_root(graph, name)[0]
                if root in inputs:
                    kernel = (
                        getattr(op, "python_kernel_name", None) or type(op).__name__
                    )
                    index = graph.graph_input_names.index(root)
                    return f"{kernel} ({node.get_name()}) uses input {index} ({inputs[root]})"
    return None


def cuda_graph_mutated_inputs(graph: GraphLowering) -> str | None:
    """The graph inputs the model mutates, for the runtime to refuse copy mode,
    whose replays would only mutate their own copies."""
    placeholders = get_placeholder_info(graph.graph)
    mutated = [
        f"input {i} ({p.name})"
        for i, p in enumerate(placeholders)
        if p.name in graph.mutated_buffers
    ]
    return ", ".join(mutated) or None


def check_aot_cudagraphs(graph: GraphLowering) -> None:
    """Fails an AOTInductor compile with aot_inductor.cudagraphs=True unless
    the graph and the subgraphs of its higher-order ops can be captured into a
    CUDA graph and replayed correctly by AOTI's runtime. AOT mode lowers with
    graph_partition off, so CPU nodes and partition-gated lowering reasons
    (e.g. for while_loop) count."""

    def with_stack_trace(msg: str, stack_trace: str | None) -> str:
        return f"{msg}. Found from:\n{stack_trace}" if stack_trace else msg

    def reason_at(msg: str, node: torch.fx.Node) -> str:
        stack_trace = node.meta.get("stack_trace") or _get_use_stack_trace(node)
        return with_stack_trace(msg, stack_trace)

    def first(
        gm: torch.fx.GraphModule, pred: Callable[[torch.fx.Node], bool]
    ) -> torch.fx.Node | None:
        return next((n for n in gm.graph.nodes if pred(n)), None)

    def incompatible_op(gm: torch.fx.GraphModule) -> str | None:
        if node := get_first_incompatible_cudagraph_node(gm):
            return reason_at(f"incompatible op {node.target}", node)
        return None

    def side_effect(gm: torch.fx.GraphModule) -> str | None:
        # A replay wouldn't repeat the side effect.
        if node := first(gm, lambda n: n.target is torch.ops.higher_order.with_effects):
            return reason_at(f"op {node.args[1]} has side effects", node)
        return None

    # The generated code can't use side streams, or sync on the host (e.g.
    # torch.cuda.synchronize), during a capture.
    def stream_op(gm: torch.fx.GraphModule) -> str | None:
        def is_stream_op(n: torch.fx.Node) -> bool:
            target = n.target
            return (
                isinstance(target, torch._ops.OpOverload)
                and target.namespace == "streams"
            )

        if node := first(gm, is_stream_op):
            return reason_at(f"it uses stream op {node.target}", node)
        return None

    def side_stream(gm: torch.fx.GraphModule) -> str | None:
        if node := first(gm, lambda n: graph._get_node_stream(n) is not None):
            return reason_at("it uses a side stream", node)
        return None

    def random_numbers(gm: torch.fx.GraphModule) -> str | None:
        from torch._functorch.partitioners import is_rng_op

        # Random numbers aren't supported yet: concurrent replays race on the
        # generator's offset.
        if node := first(gm, is_rng_op):
            return reason_at(f"it uses random numbers ({node.target})", node)
        return None

    def find_reason() -> str | None:
        if "cuda" not in graph.device_types:
            return "it doesn't run on CUDA"
        if torch.version.hip:
            return "ROCm isn't supported yet, see https://github.com/ROCm/rocm-systems/issues/12677"
        graphs = list(_with_subgraphs(graph))
        for g in graphs:
            if g.disable_cudagraphs_reason:
                return g.disable_cudagraphs_reason
        gms = list(_with_fx_subgraphs(graph.module))
        checks = (incompatible_op, side_effect, stream_op, side_stream, random_numbers)
        for check in checks:
            for gm in gms:
                if reason := check(gm):
                    return reason
        # After the checks above, which name the cause when, e.g., a
        # data-dependent index lowers to an as_strided.
        for g in graphs:
            # The runtime copies only each input's own elements.
            if node := g.input_as_strided_node:
                return reason_at(
                    "it reads a graph input through as_strided, which may reach "
                    "outside the input's own elements",
                    node,
                )
        device_node_mapping: dict[torch.device, torch.fx.Node] = {}
        for g in graphs:
            for device, node in g.device_node_mapping.items():
                device_node_mapping.setdefault(device, node)
        # AOT mode lowers with graph_partition off, so CPU nodes count.
        if reason := check_multiple_devices_or_any_cpu_nodes(
            device_node_mapping, cpu_nodes_partitioned_out=False
        ):
            return reason.removeprefix(format_default_skip_message(""))
        # The runtime checks every input's device, so unused inputs count too.
        (device,) = device_node_mapping
        for i, node in enumerate(graph.graph.find_nodes(op="placeholder")):
            val = node.meta.get("val")
            if isinstance(val, torch.Tensor) and val.device != device:
                return f"input {i} is on {val.device}"
        # e.g. a returned CPU constant, which no node above puts on a device.
        (output,) = graph.graph.find_nodes(op="output")
        for i, out in enumerate(pytree.tree_leaves(output.args[0])):
            val = out.meta.get("val") if isinstance(out, torch.fx.Node) else None
            if isinstance(val, torch.Tensor) and val.device != device:
                return f"output {i} is on {val.device}"
        if config.aot_inductor.cudagraphs_update_addresses:
            if config.triton.autotune_at_compile_time is False:
                return "cudagraphs_update_addresses doesn't support lazy Triton compilation yet"
            # Replays update the kernels that mutate inputs to the caller's
            # inputs; the runtime refuses copy mode for such models.
            return None
        placeholders = get_placeholder_info(graph.graph)
        mutated = [
            i for i, p in enumerate(placeholders) if p.name in graph.mutated_buffers
        ]
        if mutated:
            msg = get_mutation_stack_trace(placeholders, mutated)
            return msg.removeprefix(format_default_skip_message(""))
        return None

    if reason := find_reason():
        raise RuntimeError(
            "aot_inductor.cudagraphs=True, but the model can't be captured "
            f"into a CUDA graph: {reason}"
        )


def log_cudagraph_skip_and_bump_counter(msg: str) -> None:
    cudagraphs_log.warning(msg)
    counters["inductor"]["cudagraph_skips"] += 1

    if torch._inductor.config.triton.cudagraph_or_error:
        raise RuntimeError(msg)

    metrics_context = get_metrics_context()
    if metrics_context.in_progress():
        metrics_context.set("cudagraph_skip_reason", msg, overwrite=True)


@dataclasses.dataclass
class BoxedDeviceIndex:
    value: int | None

    def set(self, device_idx: int | None) -> None:
        if not (device_idx is None or isinstance(device_idx, int)):
            raise AssertionError(
                f"expected device_idx to be None or int, got {device_idx!r}"
            )
        self.value = device_idx


def check_for_mutation_ignore_cuda_graph_managed_tensor(
    gm: torch.fx.GraphModule,
    mutated_inputs: OrderedSet[str],
    mutated_input_idxs: OrderedSet[int],
    static_input_idxs: Sequence[int],
) -> str | None:
    default_msg = format_default_skip_message("mutated inputs")

    # doesn't work for non-trees because the warmup run would apply mutation twice
    if torch._inductor.config.triton.cudagraph_trees:
        unique_idxs = OrderedSet(static_input_idxs)
        # checking if mutation is only on parameters/static inputs
        mutation_indices = [idx for idx in mutated_input_idxs if idx not in unique_idxs]
        has_mutation = len(mutation_indices) != 0
        if not has_mutation:
            return None
        placeholders = get_placeholder_info(gm.graph)
        return get_mutation_stack_trace(placeholders, mutation_indices)

    else:
        has_mutation = len(mutated_inputs) != 0
        return None if not has_mutation else default_msg


def get_placeholder_stack_trace(placeholder: PlaceholderInfo) -> str | None:
    """
    Gets the first non-empty stack trace of a placeholder or its users.
    """
    if placeholder.stack_trace:
        return placeholder.stack_trace

    for user in placeholder.users:
        if user.stack_trace:
            return user.stack_trace

    return None


class CheckInvariantStatus(Enum):
    # Check invariant succeeded
    SUCCESS = 1

    # Previously managed data pointers are not stable
    CudagraphManagedIdxMismatch = 2

    # Static tensor input addresses are not stable
    StaticInputIdxMismatch = 3

    # Expected dead indices before graph are live
    ExpectedDeadIndicesBeforeGraphMismatch = 4

    def __str__(self) -> str:
        if self.name == "CudagraphManagedIdxMismatch":
            return "cudagraph managed tensor data pointer changed"
        elif self.name == "StaticInputIdxMismatch":
            return "static input data pointer changed"
        elif self.name == "ExpectedDeadIndicesBeforeGraphMismatch":
            return "expected dead indices before graph are live"
        else:
            return f"{self.name}: {self.value}"


def log_data_ptr_mismatch(
    placeholders: Sequence[PlaceholderInfo],
    inputs: list[InputType],
    recorded_data_ptr: Sequence[int | None],
    target_idxs: Sequence[int],
    mismatch: CheckInvariantStatus,
) -> str:
    """
    Logs the mismatch between input data pointers and recorded data pointers.
    This checks only idxs in target_idxs.
    """
    if not (len(inputs) == len(recorded_data_ptr) and len(inputs) == len(placeholders)):
        raise AssertionError(
            "length mismatch between inputs, recorded_data_ptr, and placeholders"
        )

    t_tensors = [inputs[i] for i in target_idxs]
    t_data_ptrs = [recorded_data_ptr[i] for i in target_idxs]
    error_msg = f"{mismatch}.\n"
    for i, (tensor, data_ptr) in enumerate(zip(t_tensors, t_data_ptrs)):
        if not isinstance(tensor, torch.Tensor):
            raise AssertionError(f"expected torch.Tensor, got {type(tensor)}")
        index = target_idxs[i]
        if tensor.data_ptr() != data_ptr:
            placeholder = placeholders[index]
            error_msg = (
                f"{error_msg}input name: {placeholder.name}. "
                f"data pointer changed from {data_ptr} to {tensor.data_ptr()}. "
                f"input stack trace: {get_placeholder_stack_trace(placeholder)}\n"
            )
    return error_msg


def maybe_warning_due_to_dynamic_shape(
    fn_cache: dict[tuple[int, ...], Callable[..., Any]],
    new_int_key: Any,
) -> bool:
    num_cudagraphs = len(fn_cache.keys()) + 1

    def warn_msg() -> str:
        return (
            "CUDAGraph supports dynamic shapes by recording a new graph for each "
            "distinct input size. Recording too many CUDAGraphs may lead to "
            f"extra overhead. We have observed {num_cudagraphs} distinct sizes. "
            "Please consider the following options for better performance: "
            "a) padding inputs to a few fixed number of shapes; or b) set "
            "torch._inductor.config.triton.cudagraph_skip_dynamic_graphs=True. "
            "Set torch._inductor.config.triton.cudagraph_dynamic_shape_warn_limit=None "
            "to silence this warning."
        )

    if (
        torch._inductor.config.triton.cudagraph_dynamic_shape_warn_limit
        and num_cudagraphs
        > torch._inductor.config.triton.cudagraph_dynamic_shape_warn_limit
    ):
        cudagraphs_log.warning(warn_msg())
        return True

    return False


@dataclasses.dataclass(frozen=True)
class CudagraphCachedInfo:
    """
    Info needed to realign inputs
    """

    placeholders: Sequence[PlaceholderInfo]
    stack_traces: list[str | None]
    user_visible_output_idxs: Sequence[int]
    cudagraph_fail_reasons: list[str]


@dataclasses.dataclass(frozen=True)
class CudagraphMetadata:
    """
    Metadata for recording a CUDA graph.
    """

    placeholders: Sequence[PlaceholderInfo]
    static_input_idxs: OrderedSet[int]
    mutated_input_idxs: OrderedSet[int]
    stack_traces: list[str | None]
    user_visible_output_idxs: OrderedSet[int]
    constants: dict[str, torch.Tensor]


def get_partition_cudagraph_metadata(
    partition_map: GraphPartitionMap,
    metadata: CudagraphMetadata,
) -> CudagraphMetadata:
    """
    Convert the cudagraph metadata at the graph level to the graph partition level,
    given the graph partition info (i.e., mapping from partition input/output index
    to graph input/output index).
    """

    partition_placeholders = []
    partition_static_input_idxs: OrderedSet[int] = OrderedSet()
    partition_mutated_input_idxs: OrderedSet[int] = OrderedSet()
    for partition_input_idx, graph_input_idx in enumerate(
        partition_map.input_index_mapping
    ):
        if graph_input_idx in metadata.static_input_idxs:
            partition_static_input_idxs.add(partition_input_idx)

        if graph_input_idx in metadata.mutated_input_idxs:
            partition_mutated_input_idxs.add(partition_input_idx)

        if graph_input_idx is not None:
            placeholder = metadata.placeholders[graph_input_idx]
        else:
            # create a dummy placeholder info since this partition input is not a graph input
            placeholder = PlaceholderInfo(
                name=f"partition_{partition_map.id}_placeholder_{partition_input_idx}",
                stack_trace=None,
                users=[],
                mutating_use_stack_trace=None,
            )
        partition_placeholders.append(placeholder)

    partition_stack_traces = []
    partition_user_visible_output_idxs: OrderedSet[int] = OrderedSet()
    # Graph output metadata must be remapped to the partition output indices
    # passed to cudagraphify.
    for partition_output_idx, graph_output_idxs in enumerate(
        partition_map.output_index_mapping
    ):
        if not graph_output_idxs:
            partition_stack_traces.append(None)
            continue

        user_visible_graph_output_idxs = [
            graph_output_idx
            for graph_output_idx in graph_output_idxs
            if graph_output_idx in metadata.user_visible_output_idxs
        ]
        stack_trace_idx = (
            user_visible_graph_output_idxs[0]
            if user_visible_graph_output_idxs
            else graph_output_idxs[0]
        )
        partition_stack_traces.append(metadata.stack_traces[stack_trace_idx])
        if user_visible_graph_output_idxs:
            partition_user_visible_output_idxs.add(partition_output_idx)

    partition_constants = {
        name: metadata.constants[name] for name in partition_map.constant_names
    }

    return CudagraphMetadata(
        partition_placeholders,
        partition_static_input_idxs,
        partition_mutated_input_idxs,
        partition_stack_traces,
        partition_user_visible_output_idxs,
        partition_constants,
    )


def collect_device_data_ptrs(obj: object, device_type: str) -> OrderedSet[int]:
    """Collect data pointers for tensors on the given device type."""
    if not isinstance(obj, torch.Tensor):
        return OrderedSet()

    ptrs: OrderedSet[int] = OrderedSet()
    for base in get_plain_tensors(obj, out=[]):
        if type(base) is not torch.Tensor:
            continue
        if is_fake(base) or base.is_meta or base.device.type != device_type:
            continue
        try:
            ptrs.add(base.data_ptr())
        except Exception:
            pass
    return ptrs
