# mypy: allow-untyped-decorators
# mypy: allow-untyped-defs
import functools
import itertools
import logging
import math
import operator
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator, Sequence
from typing import Any, cast, NamedTuple, TYPE_CHECKING, TypeVar
from typing_extensions import ParamSpec

import torch
import torch._inductor as inductor
import torch.utils._pytree as pytree
from torch import fx
from torch._decomp import register_decomposition
from torch._decomp.decompositions import _normalize_start_end
from torch._dynamo.utils import counters, detect_fake_mode
from torch._functorch import config as functorch_config
from torch._higher_order_ops.flex_gemm import _PRESERVE_FLEX_GEMM_GEMM_OP
from torch._higher_order_ops.user_kernel_hop import (
    is_user_kernel_functional_hop,
    user_kernel_hop_infos,
    UserKernelHOPInfo,
)
from torch._inductor.custom_graph_pass import (
    CustomInferenceAwareGraphPass,
    get_custom_graph_passes,
)
from torch._inductor.virtualized import ops  # noqa: F401
from torch._logging import trace_structured
from torch._prims_common import (
    canonicalize_dim,
    is_boolean_dtype,
    is_expandable_to,
    is_integer_dtype,
    make_contiguous_strides_for,
)
from torch.fx.experimental.symbolic_shapes import (
    _iterate_exprs,
    free_symbols,
    statically_known_true,
    sym_eq,
)
from torch.fx.passes.graph_transform_observer import (
    GraphTransformObserver as GraphTransformObserverBase,
)
from torch.fx.passes.reinplace import _is_view_op
from torch.fx.passes.runtime_assert import _get_sym_val
from torch.utils._ordered_set import OrderedSet

from .. import config, inductor_prims, ir, pattern_matcher  # noqa: F401
from ..codegen.common import BackendFeature, custom_backend_passes, has_backend_feature
from ..fx_utils import (
    FakeTensorUpdater,
    get_fake_args_kwargs,
    get_node_storage,
    same_tensor_meta,
)
from ..kernel.symmetric_mm import quack_symmetric_mm
from ..lowering import foreach_ops, inplace_foreach_ops, lowerings as L
from ..pattern_matcher import (
    _execution_context,
    _return_true,
    Arg,
    CallFunction,
    CallFunctionVarArgs,
    filter_nodes,
    fwd_only,
    get_arg_value,
    get_mutation_region_id,
    Ignored,
    init_once_fakemode,
    KeywordArg,
    ListOf,
    Match,
    MultiOutputPattern,
    MULTIPLE,
    PatternMatcherPass as PatternMatcherPassBase,
    register_graph_pattern,
    register_replacement,
    stable_topological_sort,
)
from ..utils import (
    _use_autotune_backend,
    decode_device,
    ensure_cute_available,
    FOLDED_SCALED_MM_OUTPUT_SCALE,
    get_all_devices,
    get_gpu_type,
    is_bf16x9_matmul,
    is_gpu,
    is_pointwise_use,
    is_view,
    OPTIMUS_EXCLUDE_POST_GRAD,
)
from ..virtualized import V
from .b2b_gemm import B2B_GEMM_PASS
from .control_dependencies import control_deps, preserve_node_ordering
from .ddp_fusion import fuse_ddp_communication
from .group_batch_fusion import group_batch_fusion_passes, POST_GRAD_FUSIONS
from .micro_pipeline_tp import micro_pipeline_tp_pass
from .pre_grad import is_same_dict, save_inductor_dict
from .reduced_atomic_contention import partitioned_scatter_optimization_pass
from .reinplace import reinplace_inplaceable_ops
from .slice_scatter_chunking import slice_scatter_chunking_pass
from .split_cat import POST_GRAD_PATTERNS
from .strided_mm_to_bmm import patterns as strided_mm_to_bmm_patterns


if TYPE_CHECKING:
    import sympy


_T = TypeVar("_T")
_P = ParamSpec("_P")

PatternMatcherPass = functools.partial(
    PatternMatcherPassBase, subsystem="post_grad_passes"
)

log = logging.getLogger(__name__)
aten = torch.ops.aten
prims = torch.ops.prims

# First pass_patterns[0] are applied, then [1], then [2]
pass_patterns = [
    PatternMatcherPass(),
    PatternMatcherPass(),
    PatternMatcherPass(),
]


def decompose_complex_add(graph: fx.Graph) -> None:
    from .joint_graph import remove_no_ops

    def add(a, b, alpha):
        return a + b if alpha is None else torch.add(a, b, alpha=alpha)

    def trace_add(fn, args):
        gm = fwd_only(fn, args)
        # The usual joint-graph pass removes the scalar adds used to resolve conjugation.
        remove_no_ops(gm, OrderedSet(), OrderedSet())
        gm.recompile()
        return gm

    # Forward graphs have already been retraced with ComplexTensor. Any complex
    # adds left here, such as gradient accumulation, use interleaved storage.
    pattern = CallFunctionVarArgs(aten.add.Tensor, users=MULTIPLE)
    for node in graph.find_nodes(op="call_function", target=aten.add.Tensor):
        valid, args, _ = get_fake_args_kwargs(node)
        if not valid or len(args) != 2:
            continue
        x, y = args
        if not (
            isinstance(x, torch.Tensor)
            and isinstance(y, torch.Tensor)
            and x.is_complex()
            and x.dtype == y.dtype
            and x.device == y.device
            and not x.is_neg()
            and not y.is_neg()
        ):
            continue
        match = pattern.match(node)
        if isinstance(match, Match):
            with functorch_config.patch(enable_complex_wrapper=False):
                match.replace_by_example(
                    add, [*node.args, node.kwargs.get("alpha")], trace_fn=trace_add
                )


# Note [CPU flash attention accumulation order]
# Uses the 512-key kv_split_size of aten/src/ATen/native/cpu/FlashAttentionKernel.cpp
# so the per-block max and rescale match native, e.g. a late maximum overflows the same
# way. Each block's weighted sum is reduced on its own and then added, while native's
# GEMM accumulates into the running output, so when large values of opposite sign
# cancel, either side may overflow; native's result also depends on its GEMM.
# NaN scores always propagate; native's scalar-tail std::max can drop one.
_CPU_FLASH_ATTENTION_KV_BLOCK_SIZE = 512

# Applied only when cpp.enable_cpu_flash_attention_decomposition is set, so other
# graphs do not pay for matching its getitem root.
cpu_flash_attention_decomposition_pass = PatternMatcherPass(
    pass_name="cpu_flash_attention_decomposition"
)


def _can_decompose_cpu_flash_attention(match: Match) -> bool:
    if not config.cpp.enable_cpu_flash_attention_decomposition:
        return False
    flash_attention_node = match.output_node().args[0]
    if (
        not isinstance(flash_attention_node, fx.Node)
        or len(flash_attention_node.args) < 3
    ):
        return False
    input_nodes = [
        arg for arg in flash_attention_node.args[:3] if isinstance(arg, fx.Node)
    ]
    if len(input_nodes) != 3:
        return False
    q, k, v = [arg.meta["val"] for arg in input_nodes]
    if (
        any(
            t.device.type != "cpu" or t.dtype != torch.float32 or t.ndim != 4
            for t in (q, k, v)
        )
        or any(type(s) is not int for t in (q, k, v) for s in t.shape[1:])
        or not q.is_contiguous()
        or k.stride(-1) != 1
        or v.stride(-1) != 1
    ):
        return False
    # CPU flash schema: q, k, v, dropout_p, is_causal, *, attn_mask, scale.
    dropout = get_arg_value(flash_attention_node, 3, "dropout_p")
    causal = get_arg_value(flash_attention_node, 4, "is_causal")
    if (
        flash_attention_node.kwargs.get("attn_mask") is not None
        or dropout not in (None, 0.0)
        or causal
    ):
        return False
    batch, heads, queries, features = q.shape
    keys = k.size(2)
    if (
        queries <= 0
        or keys <= 0
        or features <= 0
        or not statically_known_true(sym_eq(k.shape, (batch, heads, keys, features)))
        or not statically_known_true(sym_eq(v.shape, k.shape))
    ):
        return False
    scale = flash_attention_node.kwargs.get("scale")
    return scale is None or (isinstance(scale, (int, float)) and math.isfinite(scale))


@register_graph_pattern(
    CallFunction(
        operator.getitem,
        CallFunctionVarArgs(
            aten._scaled_dot_product_flash_attention_for_cpu.default, users=1
        ),
        0,
    ),
    pass_dict=cpu_flash_attention_decomposition_pass,  # pyrefly: ignore [bad-argument-type]
    extra_check=_can_decompose_cpu_flash_attention,
)
def _decompose_cpu_flash_attention(match: Match, *args, **kwargs):
    flash_attention_node = cast(fx.Node, match.output_node().args[0])
    scale_arg = cast(int | float | None, flash_attention_node.kwargs.get("scale"))
    scale = None if scale_arg is None else float(scale_arg)

    def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        # Materialize Q once rather than recomputing its producer in each key reduction.
        q = cast(torch.Tensor, inductor_prims.force_stride_order(q, q.stride()))
        scaling = 1.0 / math.sqrt(q.size(-1)) if scale is None else scale

        def attention_block(
            key: torch.Tensor,
            value: torch.Tensor,
            previous_max: torch.Tensor | None,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            scores = (q.unsqueeze(-2) * key.unsqueeze(-3)).sum(-1) * scaling
            row_max = scores.amax(-1, keepdim=True)
            if previous_max is not None:
                row_max = torch.maximum(previous_max, row_max)
            safe_max = torch.where(row_max == -math.inf, 0.0, row_max)
            weights = (scores - safe_max).exp()
            denominator = weights.sum(-1, keepdim=True)
            weighted = (weights.unsqueeze(-1) * value.unsqueeze(-3)).sum(-2)
            return row_max, denominator, weighted

        block_size = _CPU_FLASH_ATTENTION_KV_BLOCK_SIZE
        row_max, denominator, weighted = attention_block(
            k[:, :, :block_size], v[:, :, :block_size], None
        )
        for start in range(block_size, k.size(-2), block_size):
            previous_max = row_max
            row_max, block_sum, block_weighted = attention_block(
                k[:, :, start : start + block_size],
                v[:, :, start : start + block_size],
                previous_max,
            )
            rescale = torch.where(
                row_max == -math.inf, 1.0, (previous_max - row_max).exp()
            )
            denominator = block_sum + denominator * rescale
            weighted = block_weighted + weighted * rescale
        denominator = torch.where(denominator == 0.0, 1.0, denominator)
        return weighted * denominator.reciprocal()

    match.replace_by_example(attention, list(flash_attention_node.args[:3]))
    counters["inductor"]["cpu_flash_attention_decomposition"] += 1


_QUACK_SYMMETRIC_ALIGNMENT = 8
_QUACK_SYMMETRIC_MIN_M = 4096


def _is_quack_symmetric_mm(match: Match) -> bool:
    x = match.kwargs["x"].meta["val"]
    if x.ndim not in (2, 3):
        return False
    dims = [1, 0] if x.ndim == 2 else [0, 2, 1]
    # Contiguity and divisibility are TMA requirements. The dtype, architecture,
    # minimum size, and aspect ratio limits are backed by BF16 GB200 benchmarks.
    return (
        match.kwargs["dims"] == dims
        and x.device.type == "cuda"
        and torch.version.hip is None
        and not config.cpp_wrapper
        and not config.fx_wrapper
        and ensure_cute_available()
        and x.dtype == torch.bfloat16
        and statically_known_true(
            sym_eq(x.stride(), make_contiguous_strides_for(x.shape))
        )
        and statically_known_true(x.shape[-2] >= _QUACK_SYMMETRIC_MIN_M)
        and statically_known_true(x.shape[-1] >= x.shape[-2])
        and statically_known_true(x.shape[-2] % _QUACK_SYMMETRIC_ALIGNMENT == 0)
        and statically_known_true(x.shape[-1] % _QUACK_SYMMETRIC_ALIGNMENT == 0)
        and torch.cuda.get_device_capability(x.device)[0] == 10
    )


@register_graph_pattern(
    CallFunction(
        [aten.mm.default, aten.bmm.default],
        KeywordArg("x"),
        CallFunction(
            aten.permute.default,
            KeywordArg("x"),
            KeywordArg("dims"),
        ),
    ),
    pass_dict=pass_patterns[0],  # pyrefly: ignore [bad-argument-type]
    extra_check=_is_quack_symmetric_mm,
)
def _replace_quack_symmetric_mm(match: Match, x, dims):
    match.replace_by_example(quack_symmetric_mm, [x])


def _remove_profiler_ops(graph: torch.fx.Graph) -> None:
    """
    Remove profiler ops (record_function) from the graph.
    These ops are side-effectful but don't affect computation,
    and we don't want them to block fusion.
    """
    profiler_ops = OrderedSet(
        [
            torch.ops.profiler._record_function_enter.default,
            torch.ops.profiler._record_function_enter_new.default,
            torch.ops.profiler._record_function_exit._RecordFunction,
        ]
    )

    nodes_to_remove = []

    for node in graph.nodes:
        if node.op == "call_function" and node.target in profiler_ops:
            nodes_to_remove.append(node)

    for node in reversed(nodes_to_remove):
        graph.erase_node(node)


def _is_nondeterministic_seeded_node(node: torch.fx.Node) -> bool:
    return (
        node.op == "call_function"
        and isinstance(node.target, torch._ops.OpOverload)
        and torch.Tag.nondeterministic_seeded in node.target.tags
    )


def _chain_random_ops_for_ordering(graph: torch.fx.Graph) -> None:
    """Chain nondeterministic_seeded ops with control_deps to preserve program order.

    When fallback_random=True, random ops use the global CUDA RNG and must
    execute in their original program order.
    """
    if not config.fallback_random:
        return

    random_nodes = [n for n in graph.nodes if _is_nondeterministic_seeded_node(n)]
    if len(random_nodes) < 2:
        return

    additional_deps_map: dict[torch.fx.Node, OrderedSet[torch.fx.Node]] = {}
    for i in range(1, len(random_nodes)):
        additional_deps_map[random_nodes[i]] = OrderedSet([random_nodes[i - 1]])

    preserve_node_ordering(graph, additional_deps_map)


def respecialize_current_device_nodes(graph: torch.fx.Graph) -> None:
    """[device-as-parameter] Re-specialize CooR _coor_current_device() device nodes.

    Under compile-on-one-rank, make_fx rewrites a baked accelerator device operand to a
    ``_coor_current_device()`` node so the FX graph is rank-agnostic. Inductor has no
    device-valued IR, so before lowering we replace each use of that node with the node's
    own runtime value -- the concrete current device (``_coor_current_device()``), the
    authoritative source, not the consumer's meta. Runs in post_grad, before GraphLowering,
    so the node never reaches the call_function OpOverload assertion. ``_coor_current_device``
    lives in core fx and only reads torch.accelerator, so this never imports
    torch.distributed for a non-distributed compile.
    """
    # Importing proxy_tensor registers the coor::current_device op (core fx, no
    # torch.distributed) and gives us its impl for the concrete value.
    from torch.fx.experimental.proxy_tensor import _coor_current_device

    target = torch.ops.coor.current_device.default
    nodes = graph.find_nodes(op="call_function", target=target)
    if not nodes:
        return
    device = _coor_current_device()
    for node in nodes:
        for user in list(node.users):
            user.args = torch.fx.map_arg(
                user.args, lambda n: device if n is node else n
            )
            user.kwargs = torch.fx.map_arg(
                user.kwargs, lambda n: device if n is node else n
            )
        graph.erase_node(node)


class _ForeachCopyCandidate(NamedTuple):
    copy_node: torch.fx.Node
    parent: torch.fx.Node
    dst: torch.fx.Node
    src: torch.fx.Node
    lane_index: int


def _is_foreach_op(node: torch.fx.Node) -> bool:
    return (
        node.op == "call_function"
        and isinstance(node.target, torch._ops.OpOverload)
        and node.target in foreach_ops
        and node.target not in inplace_foreach_ops
        and not node.target._schema.is_mutable
        and node.target.name().startswith("aten::_foreach_")
        and isinstance(node.meta.get("val"), (list, tuple))
        and all(isinstance(value, torch.Tensor) for value in node.meta["val"])
    )


def _get_foreach_copy_candidate(
    node: torch.fx.Node,
    mutation_targets: OrderedSet[torch.fx.Node],
    is_foreach_op: Callable[[torch.fx.Node], bool],
) -> _ForeachCopyCandidate | None:
    if (
        node.op != "call_function"
        or node.target is not aten.copy_.default
        or node.kwargs
        or len(node.args) != 2
        or node.users
    ):
        return None

    dst, src = node.args
    if not (
        isinstance(dst, torch.fx.Node)
        and dst in mutation_targets
        and isinstance(src, torch.fx.Node)
    ):
        return None
    if src.op != "call_function" or src.target is not operator.getitem:
        return None

    parent, index = src.args
    if not (isinstance(parent, torch.fx.Node) and isinstance(index, int)):
        return None
    if not is_foreach_op(parent):
        return None

    return _ForeachCopyCandidate(node, parent, dst, src, index)


def _foreach_input_count(parent: torch.fx.Node) -> int | None:
    if not parent.args:
        return None
    tensor_list = parent.args[0]
    if not isinstance(tensor_list, (list, tuple)):
        return None
    return len(tensor_list)


def _device(node: torch.fx.Node) -> torch.device | None:
    val = node.meta.get("val")
    if not isinstance(val, torch.Tensor):
        return None
    return val.device


def _can_fold_foreach_copy_group(
    group: list[_ForeachCopyCandidate],
    is_foreach_op: Callable[[torch.fx.Node], bool],
) -> bool:
    parent = group[0].parent

    context = _execution_context(group[0].copy_node)
    if any(_execution_context(item.copy_node) != context for item in group[1:]):
        return False

    foreach_input_count = _foreach_input_count(parent)
    # Only fold a complete, ordered epilogue. Partial lists have different
    # scheduler semantics and must retain their original copy_ nodes.
    if foreach_input_count is None or foreach_input_count != len(group):
        return False
    if [item.lane_index for item in group] != list(range(foreach_input_count)):
        return False

    dsts = [item.dst for item in group]
    srcs = [item.src for item in group]
    device = _device(dsts[0])
    if device is None or any(_device(n) != device for n in (*dsts, *srcs)):
        return False

    dst_storages = [get_node_storage(dst) for dst in dsts]
    src_storages = [get_node_storage(src) for src in srcs]
    if any(storage is None for storage in (*dst_storages, *src_storages)):
        return False

    dst_storage_set = OrderedSet(dst_storages)
    if len(dst_storage_set) != len(dsts):
        return False
    if not dst_storage_set.isdisjoint(src_storages):
        return False

    # The functional foreach outputs have fresh storage, so checking their
    # storages above cannot detect reads from other destinations. Inspect
    # ancestors of *every* foreach operand, including computed intermediates,
    # before allowing the scheduler to inline a producer into each copy.
    destination_by_storage = {
        storage: index for index, storage in enumerate(dst_storages)
    }
    ancestor_cache: dict[torch.fx.Node, OrderedSet[int]] = {}

    def input_dependencies(node: torch.fx.Node) -> list[torch.fx.Node]:
        # A foreach getitem consumes only its corresponding lane,
        # rather than every input of the list-producing operation.
        if (
            node.op == "call_function"
            and node.target is operator.getitem
            and len(node.args) == 2
        ):
            producer, index = node.args
            if (
                isinstance(producer, torch.fx.Node)
                and isinstance(index, int)
                and is_foreach_op(producer)
            ):
                count = _foreach_input_count(producer)
                if count is not None and 0 <= index < count:
                    operands = [
                        operand[index]
                        if isinstance(operand, (list, tuple)) and len(operand) == count
                        else operand
                        for operand in producer.args
                    ]
                    return [
                        leaf
                        for leaf in pytree.tree_leaves((operands, producer.kwargs))
                        if isinstance(leaf, torch.fx.Node)
                    ]

        return node.all_input_nodes

    def ancestor_node_destinations(
        root: torch.fx.Node,
    ) -> OrderedSet[int]:
        stack = [(root, False)]
        while stack:
            node, expanded = stack.pop()
            if node in ancestor_cache:
                continue

            dependencies = input_dependencies(node)

            if not expanded:
                stack.append((node, True))
                stack.extend(
                    (dependency, False)
                    for dependency in dependencies
                    if dependency not in ancestor_cache
                )
                continue

            hits: OrderedSet[int] = OrderedSet()
            storage = get_node_storage(node)
            if storage in destination_by_storage:
                hits.add(destination_by_storage[storage])

            for dependency in dependencies:
                hits.update(ancestor_cache[dependency])

            ancestor_cache[node] = hits

        return ancestor_cache[root]

    def ancestor_destinations(value: Any) -> OrderedSet[int]:
        hits: OrderedSet[int] = OrderedSet()
        for leaf in pytree.tree_leaves(value):
            if isinstance(leaf, torch.fx.Node):
                hits.update(ancestor_node_destinations(leaf))
        return hits

    for operand in parent.args:
        if isinstance(operand, (list, tuple)) and len(operand) == foreach_input_count:
            # Each list item is consumed by its corresponding foreach lane.
            for index, item in enumerate(operand):
                if any(other != index for other in ancestor_destinations(item)):
                    return False
        elif ancestor_destinations(operand):
            # A tensor operand broadcast to all lanes may read a destination
            # that an earlier lane has already mutated.
            return False
    if any(ancestor_destinations(value) for value in parent.kwargs.values()):
        return False

    return True


def fold_foreach_input_mutation_ops(graph: torch.fx.Graph) -> None:
    """Fold a complete foreach copy_ epilogue into _foreach_copy_.

    Copies must be consecutive in graph order.

    Reject used copy results, partial or interleaved groups, unknown metadata,
    overlapping destinations, and cross-lane (including indirect) reads from
    any destination. Run only after reinplace_inplaceable_ops.
    """
    if not graph.find_nodes(op="call_function", target=aten.copy_.default):
        return

    is_foreach_op = functools.cache(_is_foreach_op)

    mutation_targets = OrderedSet(
        node for node in graph.nodes if node.op in ("placeholder", "get_attr")
    )
    groups: list[list[_ForeachCopyCandidate]] = []
    current_group: list[_ForeachCopyCandidate] = []
    current_key: tuple[torch.fx.Node, str | None] | None = None

    def flush() -> None:
        nonlocal current_key
        if len(current_group) > 1 and _can_fold_foreach_copy_group(
            current_group, is_foreach_op
        ):
            groups.append(current_group.copy())
        current_group.clear()
        current_key = None

    for node in graph.nodes:
        candidate = _get_foreach_copy_candidate(node, mutation_targets, is_foreach_op)
        if candidate is None:
            # All getitem sources must precede the first folded copy.
            flush()
            continue

        candidate_key = (candidate.parent, node.meta.get("partitioner_tag"))
        if current_group and candidate_key != current_key:
            flush()
        if current_key is None:
            current_key = candidate_key
        current_group.append(candidate)

    flush()

    for group in groups:
        first_copy = group[0].copy_node
        dsts = [item.dst for item in group]
        srcs = [item.src for item in group]

        with graph.inserting_before(first_copy):
            foreach_copy = graph.call_function(
                aten._foreach_copy_.default, args=(dsts, srcs)
            )

        # Preserve the first copy's metadata. In particular, never replace
        # its execution context with metadata from a different lane.
        foreach_copy.meta.update(
            (key, value)
            for key, value in first_copy.meta.items()
            if key not in ("from_node", "stack_trace")
        )
        foreach_copy.meta.pop("tensor_meta", None)

        # Track all replaced nodes without overwriting metadata repeatedly.
        if config.effective_provenance_tracking_level() == 1:
            from torch.fx.traceback import NodeSource, NodeSourceAction

            from_nodes = list(foreach_copy.meta.get("from_node", []))
            for candidate in group:
                from_nodes.append(
                    NodeSource(
                        candidate.copy_node,
                        "fold_foreach_input_mutation_ops",
                        NodeSourceAction.REPLACE,
                    )
                )
            foreach_copy.meta["from_node"] = from_nodes

        # The in-place foreach copy has no tensor return value.
        foreach_copy.meta["val"] = None
        foreach_copy.meta["original_aten"] = aten._foreach_copy_.default

        for candidate in group:
            graph.erase_node(candidate.copy_node)


def post_grad_passes(gm: torch.fx.GraphModule, is_inference: bool):
    """
    Passes that run on after grad.  This is called once on the forwards
    graph and once on the backwards graph.

    The IR here has been normalized and functionalized.
    """
    GraphTransformObserver = functools.partial(
        GraphTransformObserverBase,
        subsystem="post_grad_passes",
    )

    if config.dce:
        # has some issues with mutation in inference mode
        gm.graph.eliminate_dead_code()

    if config.reorder_for_locality and (
        is_inference or config.reorder_for_locality_in_training
    ):
        GraphTransformObserver(gm, "reorder_for_locality").apply_graph_pass(
            reorder_for_locality
        )

    fake_tensor_updater = FakeTensorUpdater(gm)

    if functorch_config.enable_complex_wrapper:
        GraphTransformObserver(gm, "decompose_complex_add").apply_graph_pass(
            decompose_complex_add
        )

    for post_grad_custom_pre_pass in get_custom_graph_passes(
        config.post_grad_custom_pre_pass
    ):
        if isinstance(post_grad_custom_pre_pass, CustomInferenceAwareGraphPass):
            post_grad_custom_pre_pass = functools.partial(
                post_grad_custom_pre_pass, is_inference=is_inference
            )
        GraphTransformObserver(gm, "post_grad_custom_pre_pass").apply_graph_pass(
            post_grad_custom_pre_pass
        )

    if torch._C._has_mkldnn:
        if (
            config.cpp.enable_grouped_gemm_template
            and config.max_autotune
            and "CPP" in config.max_autotune_gemm_backends
        ):
            from .mkldnn_fusion import grouped_gemm_pass

            grouped_gemm_pass(gm.graph)

        if config.cpp.enable_concat_linear:
            from .quantization import concat_linear_woq_int4

            # Concat linear optimization for WOQ int4
            concat_linear_woq_int4(gm)

    # Remove profiler ops (record_function) to prevent them blocking fusion
    GraphTransformObserver(gm, "remove_profiler_ops").apply_graph_pass(
        _remove_profiler_ops
    )

    # [device-as-parameter] Re-specialize CooR current_device() device nodes before
    # lowering (inductor has no device-valued IR).
    GraphTransformObserver(gm, "respecialize_current_device").apply_graph_pass(
        respecialize_current_device_nodes
    )

    if config.pattern_matcher:
        lazy_init()
        GraphTransformObserver(gm, "post_grad_custom_pre_pass").apply_graph_pass(
            functools.partial(group_batch_fusion_passes, pre_grad=False)
        )
        GraphTransformObserver(gm, "remove_noop_ops").apply_graph_pass(remove_noop_ops)
        GraphTransformObserver(gm, "remove_assert_ops").apply_graph_pass(
            remove_assert_ops
        )
        if config.cpp.enable_cpu_flash_attention_decomposition:
            GraphTransformObserver(
                gm, "cpu_flash_attention_decomposition"
            ).apply_graph_pass(cpu_flash_attention_decomposition_pass.apply)
        for i, patterns in enumerate(pass_patterns):
            GraphTransformObserver(gm, f"pass_pattern_{i}").apply_graph_pass(
                patterns.apply
            )
        if config.partitioned_scatter_enabled:
            GraphTransformObserver(
                gm, "partitioned_scatter_optimization"
            ).apply_graph_pass(partitioned_scatter_optimization_pass)
        for pass_name in config.post_grad_fusion_options:
            # skip all patterns for group batch fusions or quantization patterns
            if pass_name in POST_GRAD_FUSIONS or pass_name in OPTIMUS_EXCLUDE_POST_GRAD:
                continue
            pattern_matcher_pass = POST_GRAD_PATTERNS[pass_name]
            inductor_before_change = save_inductor_dict(
                [pattern_matcher_pass.pass_name]
            )
            GraphTransformObserver(gm, pass_name).apply_graph_pass(
                pattern_matcher_pass.apply
            )
            if not is_same_dict(counters["inductor"], inductor_before_change):
                trace_structured(
                    "artifact",
                    metadata_fn=lambda: {
                        "name": f"{pattern_matcher_pass.pass_name}_post_grad",
                        "encoding": "string",
                    },
                    payload_fn=lambda: gm.print_readable(
                        print_output=False, include_stride=True, include_device=True
                    ),
                )
        if config.b2b_gemm_pass:
            B2B_GEMM_PASS.apply(gm.graph)  # type: ignore[arg-type]

    if config._micro_pipeline_tp:
        micro_pipeline_tp_pass(gm.graph)

    if config._fuse_ddp_communication:
        GraphTransformObserver(gm, "fuse_ddp_communication").apply_graph_pass(
            lambda graph: fuse_ddp_communication(
                graph,
                config._fuse_ddp_communication_passes,
                config._fuse_ddp_bucket_size,
            )
        )

    for post_grad_custom_post_pass in get_custom_graph_passes(
        config.post_grad_custom_post_pass
    ):
        if isinstance(post_grad_custom_post_pass, CustomInferenceAwareGraphPass):
            post_grad_custom_post_pass = functools.partial(
                post_grad_custom_post_pass, is_inference=is_inference
            )
        GraphTransformObserver(gm, "post_grad_custom_post_pass").apply_graph_pass(
            post_grad_custom_post_pass
        )

    # after user passes, which then see the GEMMs as traced; FakeTensorUpdater below re-aliases its views
    if config.pattern_matcher:
        GraphTransformObserver(gm, "strided_mm_to_bmm").apply_graph_pass(
            strided_mm_to_bmm_patterns.apply
        )

    if config.fallback_random:
        GraphTransformObserver(gm, "chain_random_ops_ordering").apply_graph_pass(
            _chain_random_ops_for_ordering
        )

    GraphTransformObserver(gm, "stable_sort").apply_graph_pass(stable_topological_sort)

    # This pass adds data dependencies, so run it after mandatory ordering
    # dependencies are explicit and the graph is topologically sorted.
    if config.pattern_matcher:
        GraphTransformObserver(gm, "reuse_dtype_conversions").apply_graph_pass(
            reuse_dtype_conversions
        )

    GraphTransformObserver(gm, "move_constructors_to_cuda").apply_graph_pass(
        move_constructors_to_gpu
    )

    fake_tensor_updater.incremental_update()

    for device, custom_backend_pass in custom_backend_passes.items():
        if custom_backend_pass is not None:
            gm_devices = [d.type for d in get_all_devices(gm)]
            if device in gm_devices:
                pass_name = "custom_backend_passes_" + device
                GraphTransformObserver(gm, pass_name).apply_gm_pass(custom_backend_pass)

    # SPMD verification — before collective reordering passes.
    if (
        config.aten_distributed_optimizations.spmd_check
        and _needs_spmd_graph_preservation()
    ):
        from torch._inductor.fx_passes.spmd_check import spmd_check

        spmd_check(gm)

    wait_tensor = getattr(torch.ops._c10d_functional, "wait_tensor", None)
    if wait_tensor is not None:
        waits = gm.graph.find_nodes(
            op="call_function",
            target=wait_tensor.default,
            sort=False,
        )
        if waits:
            from torch._inductor.fx_passes.bucketing import deduplicate_wait_tensors

            GraphTransformObserver(gm, "deduplicate_wait_tensors").apply_graph_pass(
                functools.partial(deduplicate_wait_tensors, waits=waits)
            )

    if config.aten_distributed_optimizations.allow_comms_decompositions:
        from torch._inductor.fx_passes.decomp_comms import decomp_comms

        GraphTransformObserver(gm, "decomp_comms").apply_gm_pass(decomp_comms)

    collectives_bucketing: bool = False

    if config.dedup_reduce_scatters:
        from torch._inductor.fx_passes.fsdp import dedup_fsdp_reduce_scatter

        GraphTransformObserver(gm, "dedup_reduce_scatters").apply_gm_pass(
            dedup_fsdp_reduce_scatter
        )

    if config.bucket_reduce_scatters_fx != "none":
        from torch._inductor.fx_passes.bucketing import bucket_reduce_scatter
        from torch._inductor.fx_passes.fsdp import bucket_fsdp_reduce_scatter

        p = (
            bucket_fsdp_reduce_scatter
            if "fsdp" in config.bucket_reduce_scatters_fx
            else bucket_reduce_scatter
        )
        GraphTransformObserver(gm, "bucket_reduce_scatters").apply_graph_pass(
            lambda graph: p(
                graph.owning_module,  # pyrefly: ignore[bad-argument-type]
                config.bucket_reduce_scatters_fx_bucket_size_determinator,
                config.bucket_reduce_scatters_bucket_mode,  # type: ignore[arg-type]
            )
        )
        collectives_bucketing = True

    if config.bucket_all_reduces_fx != "none":
        from torch._inductor.fx_passes.bucketing import bucket_all_reduce

        GraphTransformObserver(gm, "bucket_all_reduce").apply_graph_pass(
            lambda graph: bucket_all_reduce(
                graph.owning_module,  # pyrefly: ignore[bad-argument-type]
                config.bucket_all_reduces_fx_bucket_size_determinator,
                config.bucket_all_reduces_fx,  # type: ignore[arg-type]
            )
        )
        collectives_bucketing = True

    # Fx all_gather bucketing introduces mutation op
    # Keeping it in the end to keep invariant of functional graph for previous passes.
    if config.bucket_all_gathers_fx != "none":
        from torch._inductor.fx_passes.bucketing import bucket_all_gather
        from torch._inductor.fx_passes.fsdp import bucket_fsdp_all_gather

        p = (
            bucket_fsdp_all_gather  # type: ignore[assignment]
            if "fsdp" in config.bucket_all_gathers_fx
            else bucket_all_gather
        )
        GraphTransformObserver(gm, "bucket_all_gathers").apply_graph_pass(
            lambda graph: p(
                graph.owning_module,  # pyrefly: ignore[bad-argument-type]
                config.bucket_all_gathers_fx_bucket_size_determinator,
                config.bucket_all_gathers_bucket_mode,  # type: ignore[arg-type]
            )
        )
        collectives_bucketing = True

    if collectives_bucketing:
        # Fx collectives bucketing passes require topological sort for the cases:
        # when bucketed collectives have users before the last collective in the bucket
        # AND when inputs of bucketed collective have ancestors after the first collective in the bucket.
        #
        # In this case we can not manually pick the place for bucketed collective insertion.
        # But we are guaranteed by the bucketing (independent collectives in the bucket),
        # that it is possible to reorder nodes to satisfy all ordering requirements.
        #
        # --- before bucketing ---
        # in0 = ...
        # wait_ag0 = ag(in0)
        # user0(wait_ag0)
        # ...
        # pre_in1 = ...
        # in1 = transform(pre_in1)
        # wait_ag1 = ag(in1)
        # user1(wait_ag1)
        #
        # --- after bucketing ---
        #
        # in0 = ...
        # user(wait_ag0) <--- wait_ag0 is defined only after bucketed collective.
        #
        # pre_in1 = ...
        # in1 = transform(pre_in1)
        # ag_bucket(in0+in1)
        # wait_bucket
        # wait_ag0 = wait_bucket[0]
        # wait_ag1 = wait_bucket[1]
        # user1(wait_ag1)
        stable_topological_sort(gm.graph)

    # Apply overlap scheduling if enabled
    if config.aten_distributed_optimizations.enable_overlap_scheduling:
        from torch._inductor.fx_passes.overlap_scheduling import (
            schedule_overlap_bucketing_from_inductor_configs,
        )

        overlap_deps = config.aten_distributed_optimizations.insert_overlap_deps

        # by default, insert overlap deps within inductor
        with config.patch(
            {
                "aten_distributed_optimizations.insert_overlap_deps": (
                    True if overlap_deps is None else overlap_deps
                ),
            }
        ):
            GraphTransformObserver(gm, "overlap_scheduling").apply_graph_pass(
                lambda graph: schedule_overlap_bucketing_from_inductor_configs(
                    graph.owning_module,  # pyrefly: ignore[bad-argument-type]
                )
            )

    if config.aten_distributed_optimizations.enable_low_contention_collectives:
        from torch._inductor.fx_passes.low_contention_collectives import (
            replace_collectives_with_low_contention,
        )

        GraphTransformObserver(
            gm, "replace_collectives_with_low_contention"
        ).apply_graph_pass(replace_collectives_with_low_contention)

    # Keep these last, since they introduce mutation. Look at
    # ./fx_passes/README.md for a discussion of mutation invariants.
    if config.pattern_matcher:
        introduced_mutation = GraphTransformObserver(
            gm, "slice_scatter_chunking"
        ).apply_graph_pass(
            slice_scatter_chunking_pass,
        )
        if introduced_mutation:
            fake_tensor_updater.incremental_update()
    auto_functionalized_decomposition_enabled = (
        not GraphTransformObserverBase.is_pass_disabled(
            "decompose_auto_functionalized", "post_grad_passes"
        )
    )
    GraphTransformObserver(gm, "reinplace_inplaceable_ops").apply_graph_pass(
        functools.partial(
            reinplace_inplaceable_ops,
            fake_tensor_updater,
            rewire_auto_functionalized_outputs=auto_functionalized_decomposition_enabled,
        ),
    )
    GraphTransformObserver(gm, "fold_foreach_input_mutation_ops").apply_graph_pass(
        fold_foreach_input_mutation_ops
    )

    # Fix aliasing detection for dtype views AFTER reinplace determines cloning needs
    GraphTransformObserver(gm, "fix_auto_functionalized_dtype_views").apply_graph_pass(
        fix_auto_functionalized_dtype_views
    )

    # The observer keeps its Triton-era name, so compile-time metrics keep their key;
    # the pass decomposes every registered user-kernel DSL's functional HOP.
    GraphTransformObserver(
        gm, "decompose_triton_kernel_wrapper_functional"
    ).apply_graph_pass(decompose_user_kernel_wrapper_functional)
    if auto_functionalized_decomposition_enabled:
        GraphTransformObserver(
            gm, "decompose_auto_functionalized", subsystem=None
        ).apply_graph_pass(decompose_auto_functionalized)
    GraphTransformObserver(gm, "decompose_scan_to_while_loop").apply_gm_pass(
        decompose_scan_to_while_loop
    )
    GraphTransformObserver(gm, "decompose_map_to_while_loop").apply_gm_pass(
        decompose_map_to_while_loop
    )

    gm.recompile()
    gm.graph.lint()


def prepare_softmax_pattern(x, dim):
    xmax = x.amax(dim=dim, keepdim=True)
    xsub = x - xmax
    xexp = xsub.exp()
    xsum = xexp.sum(dim=dim, keepdim=True)
    return xmax, xsum, xsub, xexp


def prepare_softmax_replacement(x, dim):
    """
    Return xsub since otherwise log-softmax can not be matched
    due to a use of this intermediate node. Same reason to return
    xsub.exp() for softmax.
    """
    from torch._inductor.inductor_prims import prepare_softmax_online

    xmax, xsum = prepare_softmax_online(x, dim)
    xsub = x - xmax
    return xmax, xsum, xsub, xsub.exp()


def prepare_softmax_extra_check(match):
    x = match.kwargs["x"].meta["val"]
    # The lowering of prepare_softmax_online reduces in x's dtype, not a float one
    return (
        config.online_softmax
        and x.dtype.is_floating_point
        and x.device.type in ["cuda", "xpu"]
        and has_backend_feature(x.device, BackendFeature.ONLINE_SOFTMAX)
    )


def _unbound_shape_symbol_bindings(graph: fx.Graph, node: fx.Node) -> list[fx.Node]:
    """
    Return nodes of graph that compute the shape symbols the while_loop replacing node needs but
    none of node's inputs provides. An input provides a symbol if it is that SymInt or has it as a
    size or stride.

    The while_loop carries the whole xs and ys, not per-step slices, so the outer graph has to
    allocate ys and cond_fn/body_fn have to bind every symbol in these shapes. Dynamo only lifts
    the symbols the combine_fn sees on a slice: for xs of shape (s0//64, 64, 64) the inputs give
    s0//64 but not s0. A symbol that is only known as a tensor's size gets a new sym_size node.
    """
    vals = [n.meta["val"] for n in node.all_input_nodes if "val" in n.meta]
    dims = [(v.size(), v.stride()) if isinstance(v, torch.Tensor) else v for v in vals]
    provided = OrderedSet(e for e in _iterate_exprs(dims) if e.is_Symbol)
    missing = free_symbols([*vals, node.meta["val"]]) - provided

    defs: dict[sympy.Symbol, fx.Node] = {}
    size_defs: dict[sympy.Symbol, tuple[fx.Node, int]] = {}
    for n in graph.nodes:
        if n is node:
            break
        if (sym := _get_sym_val(n)) in missing:
            defs.setdefault(sym, n)
        elif isinstance(v := n.meta.get("val"), torch.Tensor):
            for dim, size in enumerate(v.size()):
                if isinstance(size, torch.SymInt) and size.node.expr in missing:
                    size_defs.setdefault(size.node.expr, (n, dim))
    with graph.inserting_before(node):
        for sym, (n, dim) in size_defs.items():
            if sym not in defs:
                defs[sym] = graph.create_size_node(n, dim)
    return [defs[s] for s in sorted(defs, key=lambda s: s.name)]


def decompose_map_to_while_loop(gm: torch.fx.GraphModule):
    """This is similar to decompose_scan_to_while_loop."""
    graph_pass = PatternMatcherPass()

    @register_graph_pattern(
        CallFunctionVarArgs(torch.ops.higher_order.map_impl),
        # pyrefly: ignore [bad-argument-type]
        pass_dict=graph_pass,
    )
    def _(match: Match, *args, **kwargs):
        if len(kwargs) != 0:
            raise AssertionError(
                "kwargs of map are not merged into args before entering decompose_map_to_while_loop_pass"
            )
        subgraph, fx_xs, fx_additional_inputs = args
        sub_gm: torch.fx.GraphModule = getattr(gm, subgraph.target)
        cur_node = match.nodes[0]
        mapped_outputs = cur_node.meta["val"]

        def lower_to_while_loop(*args, **kwargs):
            if len(kwargs) != 0:
                raise AssertionError(f"expected no kwargs, got {kwargs}")
            xs, additional_inputs, shape_symbols = pytree.tree_unflatten(
                args, tree_spec
            )
            if not (
                isinstance(xs, (tuple, list))
                and isinstance(additional_inputs, (tuple, list))
            ):
                raise AssertionError((xs, additional_inputs))
            map_length = xs[0].size(0)
            loop_idx = torch.zeros([], dtype=torch.int64, device=torch.device("cpu"))

            # Similar to NOTE [Pre-allocate scan's output buffer]
            bound_symbols = {
                arg.node.expr: arg
                for arg in pytree.tree_leaves((args, map_length))
                if isinstance(arg, torch.SymInt)
            }
            out_buffers = [
                torch.empty_strided(
                    resolve_shape_to_proxy(out.size(), bound_symbols),
                    resolve_shape_to_proxy(out.stride(), bound_symbols),
                    device=out.device,
                    dtype=out.dtype,
                    layout=out.layout,
                    requires_grad=out.requires_grad,
                )
                for out in mapped_outputs
            ]

            while_loop_operands = (loop_idx, out_buffers, xs)
            while_loop_flat_operands, operands_spec = pytree.tree_flatten(
                while_loop_operands
            )
            while_loop_additional_inputs = (*additional_inputs, *shape_symbols)
            _, operands_and_additional_inputs_spec = pytree.tree_flatten(
                (*while_loop_operands, additional_inputs, shape_symbols)
            )

            def cond_fn(*flat_args):
                loop_idx, _, _, _, _ = pytree.tree_unflatten(
                    flat_args,
                    operands_and_additional_inputs_spec,
                )
                return loop_idx < map_length

            def body_fn(*flat_args):
                loop_idx, out_bufs, xs, additional_inputs, _ = pytree.tree_unflatten(
                    flat_args,
                    operands_and_additional_inputs_spec,
                )

                idx_int = loop_idx.item()
                torch.ops.aten._assert_scalar.default(idx_int >= 0, "")
                torch.ops.aten._assert_scalar.default(idx_int < map_length, "")
                sub_xs = [torch.ops.aten.select.int(x, 0, idx_int) for x in xs]
                outs = sub_gm(*sub_xs, *additional_inputs)

                for out, buffer in zip(outs, out_bufs):
                    buffer_slice = torch.ops.aten.select.int(buffer, 0, idx_int)
                    buffer_slice.copy_(out)
                return loop_idx + 1, *out_bufs, *xs

            _, final_out, _ = pytree.tree_unflatten(
                torch.ops.higher_order.while_loop(
                    cond_fn,
                    body_fn,
                    tuple(while_loop_flat_operands),
                    tuple(while_loop_additional_inputs),
                ),
                operands_spec,
            )
            return (final_out,)

        fx_shape_symbols = _unbound_shape_symbol_bindings(gm.graph, cur_node)
        lower_to_while_loop_args, tree_spec = pytree.tree_flatten(
            (fx_xs, fx_additional_inputs, fx_shape_symbols)
        )
        match.replace_by_example(
            lower_to_while_loop, lower_to_while_loop_args, run_functional_passes=False
        )

    graph_pass.apply(gm)

    for _node in gm.graph.find_nodes(
        op="call_function", target=torch.ops.higher_order.map_impl
    ):
        raise AssertionError("map is not lowered to while_loop")


def resolve_shape_to_proxy(
    shape: list[int | torch.SymInt], bound_symbols: dict[Any, Any]
):
    """
    Given a list of symints/ints, this function returns a calculated expression of bound_symbols' values.
    When we trace this function, we'll get a graph with call_function nodes that describes how the shape expr is
    computed from bound_symbols' values.

    Suppose shape = (s1*s2, s1+s2) and bound_symbols = {s1: arg0, s2: arg1}, the result will be
    (arg0 * arg1, arg0 + arg1).
    """
    from torch.utils._sympy.interp import sympy_interp
    from torch.utils._sympy.reference import PythonReferenceAnalysis

    ret = []
    for s in shape:
        if isinstance(s, torch.SymInt):
            ret.append(
                sympy_interp(
                    PythonReferenceAnalysis,
                    bound_symbols,
                    s.node.expr,
                ),
            )
        else:
            if not isinstance(s, int):
                raise AssertionError(f"expected int, got {type(s).__name__}")
            ret.append(s)
    return ret


def decompose_scan_to_while_loop(gm: torch.fx.GraphModule):
    """
    NOTE [decompose scan to while_loop]
    This pass decomposes `scan` to  `while_loop` by replacing the scan fx_node with a while_loop hop.

    Suppose we have a function f:

        def f():
            init = torch.zeros([])
            xs = torch.arange(4)
            ys = []
            for i in range(xs.size(0)):
                init = xs[i] + init
                ys.append(init)

            # Return the final carry and stack the intermediates
            return init, torch.stack(ys)

    We could rewrite it with a scan with the benefits of reducing compilation time/binary size, reducing
    memory usage, supporting loops over unbacked shapes and cudagraph etc.

        def g():
            def step_fn(init: torch.Tensor, x: torch.Tensor):
                next_init = x + init
                return next_init, next_init

            init = torch.zeros([])
            xs = torch.arange(4)
            final_carry, ys = torch._higher_order.scan(step_fn, init, xs)
            return final_carry, ys

    This pass will rewrite scan into:

        def k():
            init = torch.zeros([])
            xs = torch.arange(4)

            # we create a loop_idx and loop through xs.shape[0]
            loop_idx = torch.zeros([])
            ys = torch.empty_strided(_shape_stride_of_ys)
            def cond_fn(loop_idx, ys, init, xs):
                return loop_idx < xs.shape[0]

            # we pre-allocate the output buffer ys and inplace
            # copy the y of each intermediate into a slice.
            # NOTE [Pre-allocate scan's output buffer].
            def body_fn(loop_idx, ys, init, xs):
                int_idx = loop_idx.item()
                next_init, y = step_fn(init, xs[int_idx])
                ys[int_idx].copy_(y)
                return loop_idx + 1, ys, next_init, xs

            final_carry, _, _, ys = torch._higher_order.while_loop(cond_fn, body_fn, (loop_idx, ys, init, xs))
            return final_carry, ys
    """

    graph_pass = PatternMatcherPass()

    @register_graph_pattern(
        CallFunctionVarArgs(torch.ops.higher_order.scan),
        # pyrefly: ignore [bad-argument-type]
        pass_dict=graph_pass,
    )
    def _(match: Match, *args, **kwargs):
        from torch._higher_order_ops.scan import _extract_carry_and_out

        if len(kwargs) != 0:
            raise AssertionError(
                "kwargs of scan are not merged into args before entering decompose_scan_to_while_loop_pass"
            )

        combine_subgraph, fx_init, fx_xs, fx_additional_inputs = args
        if combine_subgraph.op != "get_attr":
            raise AssertionError("first arg is not combine_subgraph")
        sub_gm: torch.fx.GraphModule = getattr(gm, combine_subgraph.target)
        cur_node = match.nodes[0]
        num_init_leaves = len(fx_init)
        _, ys_outputs = _extract_carry_and_out(cur_node.meta["val"], num_init_leaves)

        # The nesting is what makes replace_by_example treat the list as the scan node's
        # unpacked outputs. Otherwise, a single flat output (one carry,
        # no ys) looks like a 1:1 replacement and leaves getitem on a tensor.
        # TODO: error-prone for any tuple-valued node; disambiguate on its meta["val"].
        def lower_to_while_loop(*args, **kwargs):
            """
            The traced graph of this function will be used to replace the original scan fx_node.
            """
            if len(kwargs) != 0:
                raise AssertionError(f"expected no kwargs, got {kwargs}")

            # Step 1: construct necessary inputs to while_loop based on scan's input.
            (
                init,
                xs,
                additional_inputs,
                shape_symbols,
            ) = pytree.tree_unflatten(args, tree_spec)
            scan_length = xs[0].size(0)
            if scan_length == 0:
                empty_ys = [
                    torch.empty(
                        [0] + list(ys_out.shape[1:]),
                        dtype=ys_out.dtype,
                        device=ys_out.device,
                    )
                    for ys_out in ys_outputs
                ]
                return (list(init) + empty_ys,)

            loop_idx = torch.zeros([], dtype=torch.int64, device=torch.device("cpu"))

            # NOTE [Pre-allocate scan's output buffer]
            # In order to pre-allocate the output buffer for ys, we rely on the meta of scan's fx_node.
            # However, the meta consists of concrete symints, we need to bind those symints with
            # proxies in order to trace the torch.empty_strided call correctly.
            #
            # Also note that basic free symbols of tensor's shapes are guaranteed to be lifted as subgraph inputs
            # in dynamo so we can always re-construct the sym expression from placeholders.
            # See Note [Auto lift basic free symbols when create_graph_input] for how this is done.
            bound_symbols = {
                arg.node.expr: arg
                for arg in pytree.tree_leaves((args, scan_length))
                if isinstance(arg, torch.SymInt)
            }
            ys_outs = [
                torch.empty_strided(
                    resolve_shape_to_proxy(ys_out.size(), bound_symbols),
                    resolve_shape_to_proxy(ys_out.stride(), bound_symbols),
                    device=ys_out.device,
                    dtype=ys_out.dtype,
                    layout=ys_out.layout,
                    requires_grad=ys_out.requires_grad,
                )
                for ys_out in ys_outputs
            ]

            while_loop_operands = (loop_idx, ys_outs, init, xs)
            flat_operands, operands_spec = pytree.tree_flatten(while_loop_operands)
            _, operands_and_additional_inputs_spec = pytree.tree_flatten(
                (*while_loop_operands, additional_inputs, shape_symbols)
            )

            # Step 2: create the cond_fn and body_fn for while_loop
            def cond_fn(*flat_args):
                loop_idx, _, _, _, _, _ = pytree.tree_unflatten(
                    flat_args, operands_and_additional_inputs_spec
                )  # type: ignore[has-type]
                return loop_idx < scan_length  # type: ignore[has-type]

            def body_fn(*flat_args):
                loop_idx, ys_outs, carry, xs, additional_inputs, _ = (
                    pytree.tree_unflatten(
                        flat_args,
                        operands_and_additional_inputs_spec,  # type: ignore[has-type]
                    )
                )

                idx_int = loop_idx.item()
                torch.ops.aten._assert_scalar.default(idx_int >= 0, "")
                torch.ops.aten._assert_scalar.default(idx_int < scan_length, "")
                sub_xs = [torch.ops.aten.select.int(x, 0, idx_int) for x in xs]
                next_carry, ys = _extract_carry_and_out(
                    sub_gm(*(list(carry) + sub_xs + list(additional_inputs))),
                    num_init_leaves,
                )
                for y, y_out in zip(ys, ys_outs):
                    y_out_slice = torch.ops.aten.select.int(y_out, 0, idx_int)
                    y_out_slice.copy_(y)
                return loop_idx + 1, *ys_outs, *next_carry, *xs

            # Step 3: call the while_loop operator
            _, ys_outs, last_carry, _ = pytree.tree_unflatten(
                torch.ops.higher_order.while_loop(
                    cond_fn,
                    body_fn,
                    tuple(flat_operands),
                    (*additional_inputs, *shape_symbols),
                ),
                operands_spec,
            )
            return (list(last_carry) + list(ys_outs),)

        lower_to_while_loop_args, tree_spec = pytree.tree_flatten(
            (
                fx_init,
                fx_xs,
                fx_additional_inputs,
                _unbound_shape_symbol_bindings(gm.graph, cur_node),
            )
        )
        match.replace_by_example(
            lower_to_while_loop,
            lower_to_while_loop_args,
            run_functional_passes=False,
        )

    graph_pass.apply(gm)

    for _node in gm.graph.find_nodes(
        op="call_function", target=torch.ops.higher_order.scan
    ):
        raise AssertionError("scan is not lowered to while_loop")


@init_once_fakemode
def lazy_init(input_device: torch.device | None = None):
    if torch._C._has_mkldnn:
        from . import decompose_mem_bound_mm  # noqa: F401
        from .mkldnn_fusion import _mkldnn_fusion_init

        _mkldnn_fusion_init()
    else:
        from .quantization import _register_woq_lowerings

        _register_woq_lowerings()

    # Put this patterns in post-grad pass rather than joint-graph
    # pass since otherwise there will be perf/peak-memory regression:
    # https://github.com/pytorch/pytorch/issues/148141
    register_replacement(
        # pyrefly: ignore [bad-argument-type]
        prepare_softmax_pattern,
        # pyrefly: ignore [bad-argument-type]
        prepare_softmax_replacement,
        [torch.empty(4, 8)],
        scalar_workaround=dict(dim=-1),
        # pyrefly: ignore [bad-argument-type]
        trace_fn=fwd_only,
        # pyrefly: ignore [bad-argument-type]
        pass_dicts=pass_patterns[1],
        extra_check=prepare_softmax_extra_check,
    )


def reorder_for_locality(graph: torch.fx.Graph):
    if torch.distributed.is_available():

        def check():
            # This is a wait node, and `other_node`` is some collective node.
            # Eager semantics allow waits to be issued in a different order than
            # the collectives. Reordering this wait node might reorder collectives
            # which cause hangs. Once we have SPMD mode, we can safely reorder them.
            # However, increasing the locality between a collective and its wait node
            # is generally worse for performance.
            return node.target not in (
                torch.ops._c10d_functional.wait_tensor.default,
                torch.ops._c10d_functional.wait_tensors.default,
            )
    else:

        def check():
            return True

    def consumes_rng_state(node: torch.fx.Node) -> bool:
        return (
            node.op == "call_function"
            and isinstance(node.target, torch._ops.OpOverload)
            and torch.Tag.nondeterministic_seeded in node.target.tags
        )

    def visit(other_node):
        is_wait_tensors_getitem = (
            other_node.target is operator.getitem
            and torch.distributed.is_available()
            and isinstance(other_node.args[0], torch.fx.Node)
            and other_node.args[0].target
            is torch.ops._c10d_functional.wait_tensors.default
        )
        if (
            other_node.op == "call_function"
            and (other_node.target is not operator.getitem or is_wait_tensors_getitem)
            and all((n in seen_nodes) for n in other_node.users)
            and get_mutation_region_id(graph, node)
            == get_mutation_region_id(graph, other_node)
            and check()
        ):
            # Ops that consume RNG state are order-sensitive and must not be
            # reordered during locality optimization.
            if consumes_rng_state(other_node):
                return

            # move node's producers right before it
            node.prepend(other_node)

    seen_nodes = OrderedSet[torch.fx.Node]()

    # only reorder nodes before the first copy_ in the graph.
    # copy_ will appear at the end of functionalized graphs when there is mutation on inputs,
    # and this reordering doesn't work well with mutation
    first_copy = next(
        iter(graph.find_nodes(op="call_function", target=torch.ops.aten.copy_.default)),
        None,
    )
    past_mutating_epilogue = first_copy is None

    for node in reversed(graph.nodes):
        seen_nodes.add(node)
        if not past_mutating_epilogue:
            past_mutating_epilogue = node is first_copy
            continue

        torch.fx.map_arg((node.args, node.kwargs), visit)


def register_lowering_pattern(
    pattern,
    extra_check=_return_true,
    pass_number=1,
    *,
    output_metadata_ignores_input_storage: bool = True,
    output_metadata_is_input: int | str | None = None,
    output_metadata_fn: Callable[..., Any] | None = None,
) -> Callable[[Callable[_P, _T]], Callable[_P, _T]]:
    """
    Register an aten to inductor IR replacement pattern
    """
    return pattern_matcher.register_lowering_pattern(
        pattern,
        extra_check,
        # pyrefly: ignore [bad-argument-type]
        pass_dict=pass_patterns[pass_number],
        output_metadata_ignores_input_storage=output_metadata_ignores_input_storage,
        output_metadata_is_input=output_metadata_is_input,
        output_metadata_fn=output_metadata_fn,
    )


################################################################################
# Actual patterns below this point.
# Priority of patterns is:
#   - later output nodes first
#   - order patterns are defined in
################################################################################


def is_valid_mm_plus_mm(match: Match):
    if not (config.max_autotune or config.max_autotune_gemm):
        return False

    # Check if all required values exist
    mat1_val = match.kwargs["mat1"].meta.get("val")
    mat2_val = match.kwargs["mat2"].meta.get("val")
    mat3_val = match.kwargs["mat3"].meta.get("val")
    mat4_val = match.kwargs["mat4"].meta.get("val")

    if mat1_val is None or mat2_val is None or mat3_val is None or mat4_val is None:
        return False
    if is_bf16x9_matmul(mat1_val.device.type, mat1_val.dtype) or is_bf16x9_matmul(
        mat3_val.device.type, mat3_val.dtype
    ):
        return False

    *_b1, m1, k1 = mat1_val.shape
    *_b2, k2, n1 = mat2_val.shape
    if k1 != k2:
        return False

    *_b1, m2, k3 = mat3_val.shape
    *_b2, k4, n2 = mat4_val.shape
    if k3 != k4:
        return False

    if m1 != m2 or n1 != n2:
        return False

    return True


@register_lowering_pattern(
    CallFunction(
        aten.add,
        CallFunction(aten.mm, KeywordArg("mat1"), KeywordArg("mat2")),
        CallFunction(aten.mm, KeywordArg("mat3"), KeywordArg("mat4")),
    ),
    extra_check=is_valid_mm_plus_mm,
)
def mm_plus_mm(match: Match, mat1, mat2, mat3, mat4):
    return inductor.kernel.mm_plus_mm.tuned_mm_plus_mm(mat1, mat2, mat3, mat4)


def pointless_cumsum_check(match: Match) -> bool:
    # Scalar cumsum is already handled directly by lowering.cumsum.
    if len(match.kwargs["shape"]) == 0:
        return False
    # A symbolic fill_value arrives as an fx Node, which the replacement's int() and
    # * both reject.
    return not isinstance(match.kwargs["fill_value"], torch.fx.Node)


@register_graph_pattern(
    CallFunction(
        aten.cumsum.default,
        CallFunction(
            torch.ops.aten.full.default,
            KeywordArg("shape"),
            KeywordArg("fill_value"),
            dtype=KeywordArg("dtype"),
            layout=Ignored(),
            device=KeywordArg("device"),
            pin_memory=False,
            _users=MULTIPLE,
        ),
        KeywordArg("dim"),
        dtype=KeywordArg("out_dtype"),
        _users=MULTIPLE,
    ),
    extra_check=pointless_cumsum_check,
    # pyrefly: ignore [bad-argument-type]
    pass_dict=pass_patterns[1],
)
def pointless_cumsum_replacement(
    match: Match, shape, fill_value, device, dtype, dim, out_dtype
):
    """Based on a pattern in OPTForCausalLM"""

    if is_integer_dtype(dtype) or is_boolean_dtype(dtype):
        # match full()'s fill_value cast
        fill_value = int(bool(fill_value) if is_boolean_dtype(dtype) else fill_value)
        # cumsum promotes all integral types to int64
        dtype = torch.int64

    out_dtype = out_dtype or dtype
    bool_out = is_boolean_dtype(out_dtype)  # pyrefly: ignore[bad-argument-type]
    # pyrefly: ignore[bad-argument-type]
    integral_out = bool_out or is_integer_dtype(out_dtype)
    if integral_out:
        fill_value = int(bool(fill_value) if bool_out else fill_value)
    acc_dtype = torch.int64 if integral_out else torch.float64

    def repl(*shape):
        dim_size = shape[dim]
        idx = torch.arange(1, dim_size + 1, device=device, dtype=acc_dtype)

        inter_shape = [1] * len(shape)
        inter_shape[dim] = dim_size
        return (idx * fill_value).view(inter_shape).expand(shape).to(out_dtype)

    # only replace the output node, not all nodes
    match.nodes = [match.output_node()]
    # pyrefly: ignore [bad-argument-type]
    match.replace_by_example(repl, list(shape))


_cat_1 = CallFunction(aten.cat, Arg(), 1, _users=2)


@register_lowering_pattern(
    CallFunction(
        aten.cat,
        [
            _cat_1,
            CallFunction(
                aten.slice,
                _cat_1,
                1,
                0,
                KeywordArg("size"),
            ),
        ],
        1,
    )
)
def cat_slice_cat(match, cat_input, size, dim=1):
    """
    This is an example of a more complex pattern where cat_1 is used
    multiple times inside the pattern.  We fold 2 calls to cat into one.

    Matches:
        cat_1: f32[1024, 4077] = torch.ops.aten.cat.default([add_26, primals_217], 1)
        slice_1: f32[1024, 4077] = torch.ops.aten.slice.Tensor(cat_1, 0, 0, 9223372036854775807)
        slice_2: f32[1024, 19] = torch.ops.aten.slice.Tensor(slice_1, 1, 0, 19)
        cat_2: f32[1024, 4096] = torch.ops.aten.cat.default([cat_1, slice_2], 1)


    Rewrite to:
        slice_2 = torch.ops.aten.slice.Tensor(add_26, 1, 0, 19)
        cat_2 = torch.ops.aten.cat.default([add_26, primals_217, slice2], 1)
    """
    first, *rest = cat_input
    # Optimization is optional, because we can just not fold the cat
    # size should be within first.get_size()[dim] such that the optimization is valid.
    # For negative `end`, we currently fallback to not optimizing.
    if size >= 0 and V.graph.sizevars.statically_known_leq(size, first.get_size()[dim]):
        # fold 2 cats into 1 cat
        return L[aten.cat](
            [
                first,
                *rest,
                L[aten.slice](first, dim, 0, size),
            ],
            dim,
        )
    else:
        # don't expect to hit this case, just fall back
        tmp = L[aten.cat](cat_input, dim)
        return L[aten.cat](
            [
                tmp,
                L[aten.slice](tmp, dim, 0, size),
            ],
            dim,
        )


def is_valid_splitwithsizes_cat(match):
    split_nodes = filter_nodes(match.nodes, aten.split_with_sizes)
    cat_nodes = filter_nodes(match.nodes, aten.cat)
    get_item_nodes = filter_nodes(match.nodes, operator.getitem)
    if len(split_nodes) != 1 or len(cat_nodes) != 1:
        return False
    split_node, cat_node = split_nodes[0], cat_nodes[0]
    # The dim of split and cat should match for passthrough; a negative dim
    # and its positive twin name the same axis
    split_dim = get_arg_value(split_node, 2, "dim")
    cat_dim = get_arg_value(cat_node, 1, "dim")
    rank = cat_node.meta["val"].ndim
    if _canonicalize_dim_arg(rank, split_dim) != _canonicalize_dim_arg(rank, cat_dim):
        return False
    get_item_args = OrderedSet(
        get_arg_value(get_item_node, 1) for get_item_node in get_item_nodes
    )
    if None in get_item_args:
        raise AssertionError(f"expected no None in get_item_args, got {get_item_args}")
    split_sizes = get_arg_value(split_node, 1, "split_sizes")
    # All parts of split should be included in the cat
    if get_item_args != OrderedSet(range(len(split_sizes))):
        return False
    # The order of get_item_args should same with cat_node used.
    # For example, if the split_node like split_with_sizes(input, [2, 2, 3], 1),
    # the cat node should be like cat([get_item(0), get_item(1), get_item(2)], 1).
    cat_items_args_order = [
        get_arg_value(item_node, 1) for item_node in get_arg_value(cat_node, 0)
    ]
    if cat_items_args_order != list(range(len(split_sizes))):
        return False

    # The cat is a fresh copy of the input, like a clone in remove_noop_ops.
    return not _aliased_by_writing_op(cat_node, [match.kwargs["input_"]])


def _canonicalize_dim_arg(rank, dim):
    # a dim left at its default comes through as None; that default is 0
    d = dim if dim is not None else 0
    try:
        return canonicalize_dim(rank, d)
    except IndexError:
        # eager cat tolerates any dim when every input is a legacy (0,)
        # empty, so an out-of-range dim can reach this check; compare raw
        # rather than crash the pattern match
        return d


def same_meta(node1: torch.fx.Node, node2: torch.fx.Node):
    """True if two nodes have the same metadata"""
    val1 = node1.meta.get("val")
    val2 = node2.meta.get("val")
    return (
        val1 is not None
        and val2 is not None
        and isinstance(val1, torch.Tensor)
        and isinstance(val2, torch.Tensor)
        and statically_known_true(sym_eq(val1.size(), val2.size()))
        and val1.layout == val2.layout
        and val1.dtype == val2.dtype
        and val1.device == val2.device
        and (
            val1.layout != torch.strided
            or statically_known_true(sym_eq(val1.stride(), val2.stride()))
        )
        # Check conjugate and negative bits - a clone that resolves these is not a no-op
        and val1.is_conj() == val2.is_conj()
        and val1.is_neg() == val2.is_neg()
    )


noop_registry: dict[Any, Any] = {}


def register_noop_decomp(targets, nop_arg=0):
    def register_fun(cond):
        register_decomposition(targets, registry=noop_registry, unsafe=True)(
            (cond, nop_arg)  # type: ignore[arg-type]
        )
        return cond

    return register_fun


def _needs_spmd_graph_preservation() -> bool:
    """Check if SPMD graph preservation is needed for distributed overlap."""
    return (
        config.aten_distributed_optimizations.enable_overlap_scheduling
        or config.reorder_for_compute_comm_overlap
    )


@register_noop_decomp(aten.slice)
def slice_noop(self, dim=0, start=None, end=None, step=1):
    if _needs_spmd_graph_preservation():
        # Keep no-op slices so all ranks produce identical FX graphs (SPMD)
        # with matching op counts and runtime estimations.
        return False
    if start is None or end is None:
        return False

    slice_dim_size = self.shape[dim]
    if (
        (
            statically_known_true(sym_eq(start, 0))
            # negative starts at or below -slice_dim_size normalize to 0
            or statically_known_true(start <= -slice_dim_size)
        )
        and (
            statically_known_true(end >= 2**63 - 1)
            or statically_known_true(end >= slice_dim_size)
        )
        and statically_known_true(sym_eq(step, 1))
    ):
        return True
    return False


def _clamp_slice_range(x, dim, start, end):
    """(start, end) of a step-1 slice of ``x`` along ``dim`` with None filled
    in. When the bounds and the dim size are static, negative and out-of-range
    bounds are clamped as slicing does."""
    if all(isinstance(v, (int, type(None))) for v in (start, end)) and isinstance(
        x.shape[dim], int
    ):
        return _normalize_start_end(x, dim, start, end)
    start = 0 if start is None else start
    end = 2**63 - 1 if end is None else end
    return start, end


def _src_range_of_self(self, src):
    """The (dim, start, end) of ``self`` that ``src`` is an unmodified view of,
    when ``src`` is ``split_with_sizes(self)[i]`` or ``slice(self)`` with step
    1, else None."""
    if src.target is operator.getitem and isinstance(src.args[0], torch.fx.Node):
        split = src.args[0]
        if (
            split.target is not aten.split_with_sizes.default
            or split.args[0] is not self
        ):
            return None
        split_sizes = get_arg_value(split, 1, "split_sizes")
        dim = get_arg_value(split, 2, "dim")
        index = get_arg_value(src, 1)
        if (
            not isinstance(split_sizes, (list, tuple))
            or not all(isinstance(size, int) for size in split_sizes)
            or not isinstance(index, int)
            or not 0 <= index < len(split_sizes)
        ):
            return None
        start = sum(split_sizes[:index])
        return dim, start, start + split_sizes[index]
    if src.target is aten.slice.Tensor and src.args and src.args[0] is self:
        step = get_arg_value(src, 4, "step")
        if step not in (None, 1):
            return None
        return (
            get_arg_value(src, 1, "dim"),
            get_arg_value(src, 2, "start"),
            get_arg_value(src, 3, "end"),
        )
    return None


def _slice_scatter_noop_replacement(node):
    """Return ``self`` when ``src`` is exactly the slice being overwritten.

    User code that copies an unmodified view of a tensor onto itself
    (``v.copy_(v)``) is functionalized into a scatter of
    ``split_with_sizes(self)[i]`` or ``self.slice(dim, a, b)`` back onto the
    same range of ``self``. Replacing such a scatter with the base avoids
    materializing the whole tensor. Fall back to the historical
    full-replacement behavior (replace with ``src``).
    """
    self = get_arg_value(node, 0)
    src = get_arg_value(node, 1)
    if not isinstance(self, torch.fx.Node) or not isinstance(src, torch.fx.Node):
        return src
    src_range = _src_range_of_self(self, src)
    if src_range is None:
        return src
    src_dim, src_start, src_end = src_range
    scatter_dim = get_arg_value(node, 2, "dim")
    start = get_arg_value(node, 3, "start")
    end = get_arg_value(node, 4, "end")
    step = get_arg_value(node, 5, "step")
    self_val = self.meta.get("val")
    if not isinstance(self_val, torch.Tensor) or self_val.dim() == 0:
        return src
    ndim = self_val.dim()

    def normalize(dim, start, end):
        if not all(isinstance(v, (int, type(None))) for v in (dim, start, end)):
            return None
        dim = _canonicalize_dim_arg(ndim, dim)
        if not 0 <= dim < ndim:
            return None
        return (dim, *_clamp_slice_range(self_val, dim, start, end))

    src_key = normalize(src_dim, src_start, src_end)
    scatter_key = normalize(scatter_dim, start, end)
    if step not in (None, 1) or src_key is None or src_key != scatter_key:
        return src
    return self


@register_noop_decomp(aten.slice_scatter, _slice_scatter_noop_replacement)
def slice_scatter_noop(self, src, dim=0, start=None, end=None, step=1):
    if not -self.dim() <= dim < self.dim():
        return False
    dim %= self.dim()
    slice_scatter_dim_size = self.shape[dim]
    start, end = _clamp_slice_range(self, dim, start, end)
    full_replacement = (
        statically_known_true(sym_eq(self.shape, src.shape))
        and (
            statically_known_true(sym_eq(start, 0))
            # negative starts at or below -slice_scatter_dim_size normalize to 0
            or statically_known_true(start <= -slice_scatter_dim_size)
        )
        and (
            statically_known_true(end >= 2**63 - 1)
            or statically_known_true(end >= slice_scatter_dim_size)
        )
        and statically_known_true(sym_eq(step, 1))
    )
    partial_self_replacement = (
        statically_known_true(sym_eq(step, 1))
        and self.dim() == src.dim()
        and all(
            statically_known_true(sym_eq(src.shape[d], self.shape[d]))
            for d in range(self.dim())
            if d != dim
        )
        and statically_known_true(sym_eq(src.shape[dim], end - start))
    )
    return full_replacement or partial_self_replacement


@register_noop_decomp(aten.repeat)
def repeat_noop(self, repeats):
    return all(r == 1 for r in repeats)


@register_noop_decomp(aten.constant_pad_nd)
def constant_pad_nd(x, padding, fill_value=0):
    if _needs_spmd_graph_preservation():
        # Keep no-op pads so all ranks produce identical FX graphs (SPMD)
        # with matching op counts and runtime estimations.
        return False
    return all(p == 0 for p in padding)


@register_noop_decomp(torch.ops.prims.convert_element_type)
def convert_element_type_noop(x, dtype: torch.dtype):
    return x.dtype == dtype


@register_noop_decomp(torch.ops.prims.device_put)
def device_put_noop(x, device, non_blocking=True):
    return x.device == decode_device(device)


@register_noop_decomp([aten.ceil, aten.floor, aten.round, aten.trunc])
def int_noop(x):
    return is_integer_dtype(x.dtype)


@register_noop_decomp([aten.pow])
def pow_noop(a, b):
    return isinstance(b, int) and b == 1


@register_noop_decomp([aten.cat], lambda node: node.args[0][0])
def cat_noop(inputs, dim=0):
    return len(inputs) == 1


@register_noop_decomp(aten.view.default)
def view_default_noop(arg, size):
    return statically_known_true(sym_eq(arg.shape, tuple(size)))


@register_noop_decomp(aten.view.dtype)
def view_dtype_noop(arg, dtype):
    return arg.dtype == dtype


# Note, we also always have a check for identical metadata, which is why these
# are safe
@register_noop_decomp([aten.copy], nop_arg=1)
@register_noop_decomp([aten.alias, aten.clone])
def true_noop(*args, **kwargs):
    return True


def _collect_output_storage(
    graph: torch.fx.Graph,
    key: Callable[[torch.fx.Node], int | None] = get_node_storage,
) -> OrderedSet[int | None]:
    return OrderedSet(
        key(output)
        for output in pytree.tree_leaves(graph.output_node().args[0])
        if isinstance(output, torch.fx.Node)
    )


def _storage_users(node: torch.fx.Node) -> Iterator[torch.fx.Node]:
    """The users of ``node`` and of its views, each once, followed through view ops and
    pass-through lowerings as in ``_storage_base``."""
    storage = _storage_key(node)
    if storage is None:
        return
    pending = [node]
    seen = OrderedSet([node])
    while pending:
        current = pending.pop()
        for user in current.users:
            if user in seen:
                continue
            seen.add(user)
            yield user
            # A multi-output pass-through lowering has no storage of its own, but the
            # getitems of the inputs it forwards do.
            getitems = [u for u in user.users if u.target is operator.getitem]
            if any(_storage_key(n) == storage for n in [user, *getitems]):
                pending.append(user)


def _storage_key(node: torch.fx.Node) -> int | None:
    return get_node_storage(_storage_base(node))


class _UserVisibleAliasTracker:
    """Tracks user-visible input/output storages across no-op replacements.

    Uses ``_storage_key`` (walking view chains) so views whose ``meta["val"]``
    still names a storage erased by an earlier pass resolve to their live
    storage, and tracks in-pass replacements so later checks stay consistent
    even when ``replace_all_uses_with`` / ``meta.update`` leaves stale metadata.
    """

    def __init__(self, graph: torch.fx.Graph) -> None:
        self.input_storages: OrderedSet[int | None] = OrderedSet(
            _storage_key(n) for n in graph.find_nodes(op="placeholder")
        )
        self.output_storages: OrderedSet[int | None] = _collect_output_storage(
            graph, _storage_key
        )
        self._replaced: dict[int | None, int | None] = {}

    def resolve(self, storage: int | None) -> int | None:
        while storage in self._replaced:
            storage = self._replaced[storage]
        return storage

    def storage_of(self, node: torch.fx.Node) -> int | None:
        return self.resolve(_storage_key(node))

    def creates_user_visible_alias(
        self, node_storage: int | None, src_storage: int | None
    ) -> bool:
        if node_storage is not None and node_storage == src_storage:
            return False
        return node_storage in self.output_storages and (
            src_storage in self.input_storages or src_storage in self.output_storages
        )

    def record_replacement(
        self, node_storage: int | None, src_storage: int | None
    ) -> None:
        if node_storage is not None and node_storage != src_storage:
            self._replaced[node_storage] = src_storage
        if node_storage in self.output_storages:
            self.output_storages.add(src_storage)


def _storage_base(node: torch.fx.Node) -> torch.fx.Node:
    """The node that owns ``node``'s storage, found by walking up views and pass-through
    lowerings rather than from ``node``'s metadata: until fake tensors are updated, a
    view of a copy that a pass replaced with its source still names the copy's
    storage."""
    while node.op == "call_function":
        op, index = node, None
        if node.target is operator.getitem and isinstance(node.args[0], fx.Node):
            op, index = node.args[0], cast(int, node.args[1])
        name = getattr(op.target, "_inductor_lowering_output_metadata_is_input", None)
        if _is_view_op(op.target):
            base = op.args[0]
        elif name is not None:
            base = op.args[name] if isinstance(name, int) else op.kwargs[name]
            if index is not None:
                if not isinstance(base, (list, tuple)):
                    break
                base = base[index]
        else:
            break
        if not isinstance(base, fx.Node):
            break
        node = base
    return node


def _depends_on_storage_offset(node: torch.fx.Node) -> bool:
    """Whether a user of ``node``, or of a view of it, depends on where it sits in its storage.

    This is a denylist of consumers known to observe placement: ``as_strided``, whose
    storage offset is relative to the storage, and user-defined kernels of any DSL,
    which are opaque and may need an aligned base, for example to build a TMA
    descriptor on the host or on the device. Other opaque consumers, such as custom
    ops and extern fallback kernels, are intentionally not included.
    """
    return any(
        user.target is aten.as_strided.default
        or is_user_kernel_functional_hop(user.target)
        for user in _storage_users(node)
    )


def _receive_op(name: str) -> torch._ops.OpOverload | None:
    packet = getattr(torch.ops._c10d_functional, name, None)
    return None if packet is None else packet.default


def _received_into(op: torch.fx.Node) -> list[Any]:
    """The tensors that a receive writes. ``irecv`` and ``batch_p2p_ops`` have
    functional schemas, but their lowerings write the buffers they get in place, so
    nothing else in the graph records these writes."""
    if op.target is _receive_op("irecv"):
        return [op.args[0]]
    if op.target is _receive_op("batch_p2p_ops"):
        kinds, tensors = cast(list[str], op.args[0]), cast(list[Any], op.args[3])
        return [t for kind, t in zip(kinds, tensors) if kind == "irecv"]
    return []


def _reinplaced_writes(op: torch.fx.Node) -> tuple[list[Any], list[Any]] | None:
    """The arguments that ``op`` writes once reinplaced, and all its arguments, for a
    user-kernel functional HOP, ``auto_functionalized`` or ``auto_functionalized_v2``,
    read from the fields that ``reinplace_inplaceable_ops`` uses."""
    kwargs = cast(dict[str, Any], op.kwargs)
    if is_user_kernel_functional_hop(op.target):
        kernel_args = kwargs["kwargs"]
        names = kwargs["tensors_to_clone"]
        return [kernel_args[name] for name in names], list(kernel_args.values())
    if op.target is torch.ops.higher_order.auto_functionalized:
        from torch._higher_order_ops.auto_functionalize import get_mutable_args

        names, _ = get_mutable_args(cast(torch._ops.OpOverload, op.args[0]))
        return [kwargs[name] for name in names], list(kwargs.values())
    if op.target is torch.ops.higher_order.auto_functionalized_v2:
        return kwargs["_all_bases"], list(kwargs.values())
    return None


def _has_writing_op(graph: torch.fx.Graph) -> bool:
    """Whether ``graph`` has an op that ``_received_into`` or ``_reinplaced_writes``
    knows to write its arguments."""
    targets = [
        _receive_op("irecv"),
        _receive_op("batch_p2p_ops"),
        torch.ops.higher_order.auto_functionalized,
        torch.ops.higher_order.auto_functionalized_v2,
        *(info.functional for info in user_kernel_hop_infos()),
    ]
    return any(
        graph.find_nodes(op="call_function", target=target)
        for target in targets
        if target is not None
    )


def _aliased_by_writing_op(node: torch.fx.Node, srcs: Sequence[torch.fx.Node]) -> bool:
    """Whether replacing the fresh storage of ``node`` with that of ``srcs`` would let an
    op write one of them where eager wrote another, or read its own writes. ``srcs`` is
    the source of a copy, or the cat inputs that the outputs of ``cat(...).split(...)``
    become.

    That is the case when a receive (``_received_into``) writes any of these storages,
    or a view of one, or when an op (``_reinplaced_writes``) takes ``node``'s storage
    and a source's as arguments, or only ``node``'s when two sources share a storage,
    and writes one of them: ``w = z.clone(); kernel(w, z.T)``, ``zt = z.clone();
    kernel(z, zt.T)`` and ``p, q = torch.cat([z, z.clone()]).split(...); kernel(p,
    q.T)`` would all become ``kernel(z, z.T)``, which reads its own writes. An op that
    writes one storage and reads no other is safe: reinplacing writes a storage only
    when no later op reads it, the copy's users included.
    """

    def storages(args: list[Any]) -> OrderedSet[int | None]:
        leaves = pytree.tree_leaves(args)
        return OrderedSet(_storage_key(a) for a in leaves if isinstance(a, fx.Node))

    if not _has_writing_op(node.graph):
        return False
    storage = _storage_key(node)
    src_storages = OrderedSet(_storage_key(src) for src in srcs)
    if storage is None or None in src_storages:
        return False
    repeated = len(src_storages) < len(srcs)
    bases = OrderedSet([node, *(_storage_base(src) for src in srcs)])
    seen = OrderedSet[torch.fx.Node]()
    for user in itertools.chain.from_iterable(map(_storage_users, bases)):
        if user in seen:
            continue
        seen.add(user)
        received = storages(_received_into(user))
        if storage in received or any(s in received for s in src_storages):
            return True
        if (accesses := _reinplaced_writes(user)) is None:
            continue
        written, used = map(storages, accesses)
        if storage in used and (
            (repeated and storage in written)
            or any(
                s in used and (storage in written or s in written) for s in src_storages
            )
        ):
            return True
    return False


def remove_noop_ops(graph: torch.fx.Graph):
    """
    Removes both operations that are essentially aten.clone and operations that are essentially aten.alias from the graph.
    """
    inputs = OrderedSet[torch.fx.Node](graph.find_nodes(op="placeholder"))
    partitioner_tags = [node.meta.get("partitioner_tag") for node in graph.nodes]
    is_joint_graph = "is_forward" in partitioner_tags and (
        "is_backward" in partitioner_tags or "must_be_in_backward" in partitioner_tags
    )

    output_node = graph.output_node()
    alias_tracker = _UserVisibleAliasTracker(graph)

    # Storages mutated in this graph. At this point the graph is functional except for
    # the input mutations AOT emits (copy_, plus set_ / resize_storage_bytes_ for FSDP).
    # A non-view noop (aten.copy / aten.clone) of a mutated storage must stay a real copy,
    # otherwise its users can observe the mutated value instead of the snapshot, e.g.
    #   dst[0:, :] = src[0:, :]; src.add_(1)
    # became `copy_(src, add); copy_(dst, src)` and copied the *updated* src into dst.
    # Views and chained noops resolve to the same storage, and this does not depend on
    # node order, so it also holds for the joint graph.
    mutation_targets = (
        aten.copy_.default,
        aten.set_.source_Tensor,
        torch.ops.inductor.resize_storage_bytes_.default,
    )
    mutated_storages = OrderedSet(
        _storage_key(n.args[0])
        for target in mutation_targets
        for n in graph.find_nodes(op="call_function", target=target)
    )

    for node in graph.nodes:
        if node.target in noop_registry:
            cond, src_index = noop_registry[node.target]
            if isinstance(src_index, int):
                src = node.args[src_index]
            else:
                src = src_index(node)
            if not isinstance(src, torch.fx.Node):
                continue

            # AOTAutograd inserts this clone so backward can save the value before
            # the runtime epilogue mutates the input.
            if (
                is_joint_graph
                and node.target is aten.clone.default
                and src.meta.get("aot_runtime_epilogue_input_mutation", False)
            ):
                continue

            if node.target is torch.ops.aten.copy.default:
                dst = node.args[0]
                if (
                    isinstance(dst, torch.fx.Node)
                    and dst.op == "call_function"
                    and dst.kwargs.get("pin_memory") is True
                ):
                    continue

            # Don't introduce new aliasing between inputs and outputs.
            # See fx_passes/README.md for a discussion of why this is
            # necessary.
            node_storage = alias_tracker.storage_of(node)
            src_storage = alias_tracker.storage_of(src)
            node_is_view = node_storage is not None and node_storage == src_storage
            if alias_tracker.creates_user_visible_alias(node_storage, src_storage):
                continue

            # Even if input and outputs are expected to alias,
            # don't make "node is src" True
            if (
                node_is_view
                and node in output_node.args
                and (src in inputs or src in output_node.args)
            ):
                continue

            # Keep a real copy of a storage that is mutated in this graph.
            if not node_is_view and any(
                alias_tracker.resolve(storage) == src_storage
                for storage in mutated_storages
            ):
                continue

            is_valid, args, kwargs = get_fake_args_kwargs(node)
            if not is_valid:
                continue
            # A non-view noop such as clone has fresh storage at offset 0. Replacing it
            # with a source at another offset changes what storage-relative users read,
            # so compare offsets only when such a user exists.
            if (
                same_tensor_meta(
                    node,
                    src,
                    skip_storage_offset=node_is_view
                    or not _depends_on_storage_offset(node),
                )
                and cond(*args, **kwargs)
                # Keep a real copy when an op writes it or its source and uses both.
                and (node_is_view or not _aliased_by_writing_op(node, [src]))
            ):
                node.replace_all_uses_with(src)
                graph.erase_node(node)
                alias_tracker.record_replacement(node_storage, src_storage)


# We can potentially generalize to arbitrary view ops by validating
# compatible storage regions.
_SUPPORTED_DTYPE_CONVERSION_VIEWS = OrderedSet(
    [
        aten.narrow.default,
        aten.permute.default,
        aten.select.int,
        aten.slice.Tensor,
        aten.squeeze.dim,
        aten.t.default,
        aten.transpose.int,
        aten.unsqueeze.default,
        aten.view.default,
    ]
)


def _replay_view(
    view: torch.fx.Node, old: torch.fx.Node, new: torch.Tensor
) -> torch.Tensor:
    target = view.target
    if not callable(target):
        raise AssertionError("expected call_function target")
    args, kwargs = pytree.tree_map(
        lambda value: (
            new
            if value is old
            else value.meta["val"]
            if isinstance(value, torch.fx.Node)
            else value
        ),
        (view.args, view.kwargs),
    )
    fake_mode = detect_fake_mode((args, kwargs))
    if fake_mode is None:
        raise AssertionError("expected FakeTensor inputs")
    with fake_mode:
        return target(*args, **kwargs)


def reuse_dtype_conversions(graph: torch.fx.Graph) -> None:
    """Reuse dtype conversions across supported direct views.

    Finds:
        base_conversion = convert(x, dtype)
        conversion = convert(view_op(x, ...), dtype)

    and replaces the second conversion with:
        replacement = view_op(base_conversion, ...)
    """
    # Skip if the graph contains mutation beyond the copy_ output epilogue.
    if graph.find_nodes(op="call_function", target=aten.set_.default):
        return

    output_storages = _collect_output_storage(graph)

    # Index retained base conversions by
    # (input storage ID, source dtype, destination dtype).
    base_conversions_by_storage: defaultdict[
        tuple[int, torch.dtype, torch.dtype], list[torch.fx.Node]
    ] = defaultdict(list)
    convert = prims.convert_element_type.default

    rewrites = 0
    # For each conversion:
    # identify bucket
    # search earlier retained bases
    # if compatible base exists:
    #     remove conversion
    # else:
    #     retain conversion as another base
    for conversion in graph.find_nodes(op="call_function", target=convert):
        source = cast(torch.fx.Node, get_arg_value(conversion, 0, "a"))
        source_val = source.meta.get("val")
        conversion_val = conversion.meta.get("val")
        source_storage = get_node_storage(source)
        conversion_storage = get_node_storage(conversion)
        if not (
            isinstance(source_val, torch.Tensor)
            and isinstance(conversion_val, torch.Tensor)
            and is_gpu(source_val.device.type)
            and source_storage is not None
            and conversion_storage is not None
        ):
            continue
        key = (source_storage, source_val.dtype, conversion_val.dtype)
        base_conversions = base_conversions_by_storage[key]
        # Find a previous conversion that this conversion can reuse.
        base_conversion = next(
            (
                base_conversion
                for base_conversion in base_conversions
                # first = convert(x, dtype)
                # second = convert(x, dtype)
                if source is get_arg_value(base_conversion, 0, "a")
                # first = convert(x, dtype)
                # second = convert(view_op(x,..), dtype)
                or (
                    source.op == "call_function"
                    and source.target in _SUPPORTED_DTYPE_CONVERSION_VIEWS
                    and source.args[0] is get_arg_value(base_conversion, 0, "a")
                )
            ),
            None,
        )
        if base_conversion is None:
            base_conversions.append(conversion)
            continue

        base_storage = get_node_storage(base_conversion)
        # Do not introduce new aliasing between graph outputs: if both storages
        # reach outputs, reusing the base would merge them.
        if conversion_storage in output_storages and base_storage in output_storages:
            base_conversions.append(conversion)
            continue

        base_source = cast(torch.fx.Node, get_arg_value(base_conversion, 0, "a"))
        if source is base_source:
            # Two identical conversions detected.
            replacement = base_conversion
        else:
            view_target = cast(Callable[..., Any], source.target)
            base_conversion_val = cast(torch.Tensor, base_conversion.meta["val"])
            # Replay view_op(base_conversion) to:
            # 1. Verify that the view is valid for the converted base.
            # 2. Produce FakeTensor metadata for the compatibility check below.
            try:
                replacement_val = _replay_view(source, base_source, base_conversion_val)
            except (RuntimeError, ValueError):
                # RuntimeError includes GuardOnDataDependentSymNode from symbolic
                # views. ValueError occurs when the converted base layout cannot
                # support the original view.
                base_conversions.append(conversion)
                continue

            # Intermediate strides and storage offsets may change, but preserve
            # them when the conversion is visible in the graph outputs.
            if not same_tensor_meta(
                replacement_val,
                conversion_val,
                skip_strides=conversion_storage not in output_storages,
                skip_storage_offset=conversion_storage not in output_storages,
            ):
                base_conversions.append(conversion)
                continue

            replacement_args, replacement_kwargs = pytree.tree_map(
                lambda value: base_conversion if value is base_source else value,
                (source.args, source.kwargs),
            )
            with graph.inserting_before(conversion):
                replacement = graph.call_function(
                    view_target, replacement_args, replacement_kwargs
                )
            replacement.meta = conversion.meta.copy()
            replacement.meta["val"] = replacement_val

        conversion.replace_all_uses_with(replacement)
        graph.erase_node(conversion)

        pending = [source]
        while pending:
            unused = pending.pop()
            if unused.op != "call_function" or unused.users or unused.is_impure():
                continue
            pending.extend(unused.all_input_nodes)
            graph.erase_node(unused)
        rewrites += 1

    if rewrites:
        counters["inductor"]["reuse_dtype_conversions"] += rewrites


def remove_assert_ops(graph: torch.fx.Graph):
    """
    Removes aten._assert_tensor_metadata.default op because
    1) it will be lowered to a no-op in inductor
    2) it can block fusion, such as unfuse_bias_add_to_pointwise fusion.

    This op could come from aten.to functionalization in export.

    For example, if we have a graph like below

    %addmm = aten.addmm.default(%linear_bias, %arg3_1, %permute)
    %_assert_tensor_metadata = aten._assert_tensor_metadata.default(%addmm, None, None, torch.float16)
    %convert_element_type_3 = prims.convert_element_type.default(%addmm, torch.float32)
    %pow_1 = aten.pow.Tensor_Scalar(%convert_element_type_3, 2)

    We still want to fuse add from addmm with pow, instead of fusing add with mm, according to unfuse_bias_add_to_pointwise fusion.

    However, aten._assert_tensor_metadata.default is not a pointwise op, and would fail the should_prefer_unfused_addmm check.

    We remove this op so it doesn't block fusion decisions. It's safe because this op is lowered to a no-op with @register_lowering.

    """
    for node in graph.find_nodes(
        op="call_function", target=torch.ops.aten._assert_tensor_metadata.default
    ):
        graph.erase_node(node)


def apply_pass_to_subgraphs(pass_fn: Callable[[fx.Graph], None], graph: fx.Graph):
    """Recursively apply a pass function to all subgraphs referenced by get_attr nodes."""
    gm = graph.owning_module
    if gm is None:
        return
    subgraph_names: OrderedSet[str] = OrderedSet(
        x.target for x in graph.find_nodes(op="get_attr")
    )
    for child_name, child_mod in gm.named_children():
        if child_name in subgraph_names and isinstance(child_mod, torch.fx.GraphModule):
            pass_fn(child_mod.graph)


def apply_pass_to_control_deps_subgraphs(
    pass_fn: Callable[[fx.Graph], None], graph: fx.Graph
):
    """Recursively apply a pass function to subgraphs referenced by control_deps."""
    gm = graph.owning_module
    if gm is None:
        return

    for node in graph.find_nodes(op="call_function", target=control_deps):
        if len(node.args) < 2:
            continue
        subgraph_attr = node.args[1]
        if (
            not isinstance(subgraph_attr, torch.fx.Node)
            or subgraph_attr.op != "get_attr"
            or not isinstance(subgraph_attr.target, str)
        ):
            continue
        subgraph = getattr(gm, subgraph_attr.target, None)
        if isinstance(subgraph, torch.fx.GraphModule):
            pass_fn(subgraph.graph)


def _get_single_replacement_node(
    replacement_nodes: Sequence[torch.fx.Node], target: torch.fx.node.Target
) -> torch.fx.Node:
    nodes = [
        node
        for node in replacement_nodes
        if node.op == "call_function" and node.target is target
    ]
    if len(nodes) != 1:
        raise AssertionError(f"Expected exactly one replacement node for {target}")
    return nodes[0]


def _propagate_user_kernel_eager_input_vals(
    replacement_nodes: Sequence[torch.fx.Node],
    hop_node: torch.fx.Node,
    mutation_hop: torch._ops.HigherOrderOperator,
) -> None:
    eager_input_vals = hop_node.meta.get("eager_input_vals")
    if eager_input_vals is None:
        return

    _, eager_kwargs = eager_input_vals
    dropped = ("tensors_to_clone", "tensor_bases")
    mutation_eager_kwargs = {
        key: value for key, value in eager_kwargs.items() if key not in dropped
    }
    # The dense decomposition introduces clones plus the mutation HOP, but only
    # the mutation HOP should receive the eager-mode tensor metadata.
    mutation_node = _get_single_replacement_node(replacement_nodes, mutation_hop)
    mutation_node.meta["eager_input_vals"] = ((), mutation_eager_kwargs)


def decompose_user_kernel_wrapper_functional(graph):
    """Decomposes user-kernel functional HOP nodes (triton_kernel_wrapper_functional,
    ...) into clones and the underlying mutation node.

    We assume that the reinplacing pass runs before this; the reinplacing pass
    tells us (via rewriting the arguments or .meta to those nodes) which
    Tensors we should clone and which Tensors are safe to reinplace.
    """
    # First, recursively process any subgraphs
    apply_pass_to_subgraphs(decompose_user_kernel_wrapper_functional, graph)

    graph_pass = PatternMatcherPass()
    user_kernel_hops = user_kernel_hop_infos()

    def register_pattern(user_kernel_hop: UserKernelHOPInfo) -> None:
        # A HOP kwarg of any name reaches the handler as a keyword argument, so the
        # handler closes over the info and takes match as a positional-only argument.
        @register_graph_pattern(
            CallFunctionVarArgs(user_kernel_hop.functional),
            # pyrefly: ignore [bad-argument-type]
            pass_dict=graph_pass,
        )
        def _(match: Match, /, *args, **kwargs):
            hop_node = match.nodes[0]
            flat_args, spec = pytree.tree_flatten((args, kwargs))
            # The impl that eager runs: clones plus the mutation HOP.
            py_kernels = user_kernel_hop.functional.py_kernels
            dense = py_kernels[torch._C.DispatchKey.CompositeExplicitAutograd]

            # NB: we combine (args, kwargs) into flat args for replacing.
            # This is replace_by_example uses make_fx which does not support
            # tracing a function with kwargs.
            def decomp(*flat_args):
                args, kwargs = pytree.tree_unflatten(flat_args, spec)
                return (dense(*args, **kwargs),)

            # pyrefly: ignore [bad-argument-type]
            replacement_nodes = match.replace_by_example(
                decomp, flat_args, run_functional_passes=False
            )
            _propagate_user_kernel_eager_input_vals(
                replacement_nodes, hop_node, user_kernel_hop.mutation
            )

    for user_kernel_hop in user_kernel_hops:
        register_pattern(user_kernel_hop)
    graph_pass.apply(graph)

    for user_kernel_hop in user_kernel_hops:
        for _ in graph.find_nodes(
            op="call_function", target=user_kernel_hop.functional
        ):
            raise AssertionError(f"{user_kernel_hop.functional} was not removed")


def fix_auto_functionalized_dtype_views(graph: torch.fx.Graph) -> None:
    """
    Fix aliasing detection for dtype views in auto_functionalized_v2.

    When a dtype view shares storage with a graph input, we can skip cloning
    it during decomposition because the view can be safely regenerated.

    This pass identifies such cases and updates the reinplace metadata to
    indicate no clone is needed.
    """
    storage_to_input: dict[int, torch.fx.Node] = {}
    for node in graph.find_nodes(op="placeholder"):
        storage = get_node_storage(node)
        if storage is not None:
            storage_to_input[storage] = node

    for node in graph.find_nodes(
        op="call_function", target=torch.ops.higher_order.auto_functionalized_v2
    ):
        all_bases = node.kwargs.get("_all_bases")
        only_clone_these = node.meta.get("only_clone_these_tensors")
        if all_bases is None or only_clone_these is None:
            continue

        keep = []
        for idx in only_clone_these:
            if idx >= len(all_bases):
                keep.append(idx)
                continue
            base = all_bases[idx]
            if not isinstance(base, torch.fx.Node):
                keep.append(idx)
                continue
            base_storage = get_node_storage(base)
            if base_storage is None or base_storage not in storage_to_input:
                keep.append(idx)
                continue
            input_val = storage_to_input[base_storage].meta["val"]
            if input_val.dtype == base.meta["val"].dtype:
                keep.append(idx)
                continue
            counters["inductor"]["fix_auto_functionalized_dtype_views"] += 1

        if len(keep) != len(only_clone_these):
            node.meta["only_clone_these_tensors"] = keep


def decompose_auto_functionalized(graph):
    """Decomposes auto_functionalized nodes into clones and the underlying
    mutation node.

    We assume that the reinplacing pass runs before this; the reinplacing pass
    tells us (via rewriting the arguments or .meta to those nodes) which
    Tensors we should clone and which Tensors are safe to reinplace.
    """
    apply_pass_to_control_deps_subgraphs(decompose_auto_functionalized, graph)

    graph_pass = PatternMatcherPass()

    @register_graph_pattern(
        CallFunctionVarArgs(torch.ops.higher_order.auto_functionalized),
        # pyrefly: ignore [bad-argument-type]
        pass_dict=graph_pass,
    )
    def _(match: Match, *args, **kwargs):
        from torch._higher_order_ops.auto_functionalize import auto_functionalized_dense

        only_clone_these_tensors = match.nodes[0].meta.get("only_clone_these_tensors")
        if only_clone_these_tensors is not None:
            only_clone_these_tensors = tuple(only_clone_these_tensors)

        flat_args, spec = pytree.tree_flatten((args, kwargs))

        # NB: we combine (args, kwargs) into flat args for replacing.
        # This is replace_by_example uses make_fx which does not support
        # tracing a function with kwargs.
        def decomp(*flat_args):
            args, kwargs = pytree.tree_unflatten(flat_args, spec)
            if len(args) != 1:
                raise AssertionError(f"expected 1 arg, got {len(args)}")
            mode = args[0]
            return auto_functionalized_dense(mode, only_clone_these_tensors, **kwargs)

        # pyrefly: ignore [bad-argument-type]
        match.replace_by_example(decomp, flat_args, run_functional_passes=False)

    @register_graph_pattern(
        CallFunctionVarArgs(torch.ops.higher_order.auto_functionalized_v2),
        # pyrefly: ignore [bad-argument-type]
        pass_dict=graph_pass,
    )
    def _(match: Match, *args, **kwargs):
        from torch._higher_order_ops.auto_functionalize import (
            auto_functionalized_v2_dense,
        )

        only_clone_these_bases = match.nodes[0].meta.get("only_clone_these_tensors")
        if only_clone_these_bases is not None:
            only_clone_these_bases = tuple(only_clone_these_bases)

        flat_args, spec = pytree.tree_flatten((args, kwargs))

        def _maybe_resolve_constant_get_attr(node):
            # Resolve getattr node to its value because they don't always have meta["val"]
            if (
                isinstance(node, torch.fx.Node)
                and node.op == "get_attr"
                and "val" not in node.meta
            ):
                const_attr = getattr(graph.owning_module, node.target)  # type: ignore[arg-type]
                if not isinstance(const_attr, (torch.fx.GraphModule, pytree.TreeSpec)):
                    raise AssertionError((type(const_attr), const_attr))
                return const_attr
            return node

        flat_args = [_maybe_resolve_constant_get_attr(arg) for arg in flat_args]

        # NB: we combine (args, kwargs) into flat args for replacing.
        # This is replace_by_example uses make_fx which does not support
        # tracing a function with kwargs.
        def decomp(*flat_args):
            args, kwargs = pytree.tree_unflatten(flat_args, spec)
            if len(args) != 1:
                raise AssertionError(f"expected 1 arg, got {len(args)}")
            mutable_op = args[0]
            return auto_functionalized_v2_dense(
                mutable_op, only_clone_these_bases, **kwargs
            )

        # pyrefly: ignore [bad-argument-type]
        match.replace_by_example(decomp, flat_args, run_functional_passes=False)

    graph_pass.apply(graph)

    # Remove unused get_attr nodes and their corresponding attributes from the graph module.
    # When auto_functionalizing a hop, we need to clean up get_attr nodes for _constant_schema
    # and the auto_functionalized graph module that are no longer referenced.
    unused_get_attr_nodes = []
    removable_attrs: OrderedSet[torch.fx.node.Target] = OrderedSet()
    protected_attrs: OrderedSet[torch.fx.node.Target] = OrderedSet()

    # First pass: identify unused get_attr nodes and track attribute usage
    for node in graph.nodes:
        if node.op != "get_attr":
            continue

        if len(node.users) == 0:
            # Node is unused, mark for removal
            unused_get_attr_nodes.append(node)

            # Check if the attribute can be removed from the module
            if (
                hasattr(graph.owning_module, node.target)
                and isinstance(
                    getattr(graph.owning_module, node.target), torch.fx.GraphModule
                )
                and node.target not in protected_attrs
            ):
                removable_attrs.add(node.target)
        else:
            # Node is used, protect its attribute from removal
            if node.target in removable_attrs:
                removable_attrs.remove(node.target)
            protected_attrs.add(node.target)

    # Second pass: clean up unused nodes and attributes
    for node in unused_get_attr_nodes:
        graph.erase_node(node)

    for attr_name in removable_attrs:
        if not isinstance(attr_name, str):
            raise AssertionError(f"expected str, got {type(attr_name).__name__}")
        delattr(graph.owning_module, attr_name)

    graph.lint()

    for _ in graph.find_nodes(
        op="call_function", target=torch.ops.higher_order.auto_functionalized
    ):
        raise AssertionError("auto_functionalized was not removed")

    for _ in graph.find_nodes(
        op="call_function", target=torch.ops.higher_order.auto_functionalized_v2
    ):
        raise AssertionError("auto_functionalized_v2 was not removed")


# see cat_splitwithsizes below for why both arities are registered
for _cat_arity, _split_arity in itertools.product((1, 2), (2, 3)):

    @register_lowering_pattern(
        CallFunction(
            aten.cat,
            ListOf(
                CallFunction(
                    operator.getitem,
                    CallFunction(
                        aten.split_with_sizes,
                        KeywordArg("input_"),
                        Ignored(),
                        *([Ignored()] * (_split_arity - 2)),
                        _users=MULTIPLE,
                    ),
                    Ignored(),
                ),
            ),
            *([Ignored()] * (_cat_arity - 1)),
        ),
        pass_number=2,
        extra_check=is_valid_splitwithsizes_cat,
        output_metadata_is_input="input_",
    )
    def splitwithsizes_cat_replace(match, input_):
        return input_


def is_valid_cat_splitwithsizes(match):
    cat_nodes = filter_nodes(match.nodes, aten.cat)
    split_nodes = filter_nodes(match.nodes, aten.split_with_sizes)
    if len(split_nodes) != 1 or len(cat_nodes) != 1:
        return False
    split_node, cat_node = split_nodes[0], cat_nodes[0]

    # the cat node has other users: can't eliminate
    if len(cat_node.users) > 1:
        return False

    cat_inputs = list(get_arg_value(cat_node, 0))

    # the dim of the cat and split should match; a negative dim and its
    # positive twin name the same axis. rank comes from the cat output since
    # inputs can be legacy 1D empties
    rank = cat_node.meta["val"].ndim
    dim = _canonicalize_dim_arg(rank, get_arg_value(split_node, 2, "dim"))
    cat_dim = _canonicalize_dim_arg(rank, get_arg_value(cat_node, 1, "dim"))
    if dim != cat_dim:
        return False

    split_sizes = get_arg_value(split_node, 1, "split_sizes")
    # the number of input tensors in cat and the
    # length of the split sizes should match
    if len(cat_inputs) != len(split_sizes):
        return False

    for cat_input, split_size in zip(cat_inputs, split_sizes):
        # each cat input tensor's size along dim
        # should match the corresponding split size
        if "val" not in cat_input.meta:
            return False
        if cat_input.meta["val"].ndim != rank:
            # legacy 1D empties ride along in cat with a lower rank than the
            # output; indexing them on the canonical dim would raise
            return False
        cat_input_size = cat_input.meta["val"].size(dim)
        if cat_input_size != split_size:
            return False

    # Like a clone in remove_noop_ops, each split output is a copy of its cat input,
    # and the outputs of cat inputs that share a storage become one storage.
    return not _aliased_by_writing_op(cat_node, cat_inputs)


# dim defaults to 0 for both ops, and aot autograd does not fill in defaults,
# so every omitted trailing dim arg needs its own pattern arity
for _split_arity, _cat_arity in itertools.product((2, 3), (1, 2)):

    @register_lowering_pattern(
        CallFunction(
            aten.split_with_sizes,
            CallFunction(
                aten.cat,
                KeywordArg("input_"),
                *([Ignored()] * (_cat_arity - 1)),
                _users=MULTIPLE,
            ),
            Ignored(),
            *([Ignored()] * (_split_arity - 2)),
        ),
        pass_number=2,
        extra_check=is_valid_cat_splitwithsizes,
        output_metadata_is_input="input_",
    )
    def cat_splitwithsizes_replace(match, input_):
        return input_


# reciprocal(sqrt(x)) -> rsqrt(x): an unconditional algebraic identity
# (1 / sqrt(x) == rsqrt(x)) that saves one op per element in the generated kernel.
@register_graph_pattern(
    CallFunction(
        aten.reciprocal.default,
        CallFunction(aten.sqrt.default, KeywordArg("x")),
    ),
    # pyrefly: ignore [bad-argument-type]
    pass_dict=pass_patterns[1],
)
def reciprocal_sqrt_to_rsqrt(match: Match, x):
    """reciprocal(sqrt(x)) -> rsqrt(x)"""

    def repl(x):
        return aten.rsqrt(x)

    match.replace_by_example(repl, [x])


def view_to_reshape(gm):
    """
    Replace view ops in the GraphModule to reshape ops.
    """

    def _view_to_reshape_graph(graph):
        for nd in graph.find_nodes(
            op="call_function", target=torch.ops.aten.view.default
        ):
            nd.target = torch.ops.aten.reshape.default

    def _recursive_view_to_reshape(graph):
        apply_pass_to_subgraphs(_recursive_view_to_reshape, graph)
        _view_to_reshape_graph(graph)

    _recursive_view_to_reshape(gm.graph)


def _is_bias_like_addmm_input(inp: torch.fx.Node, output: torch.fx.Node) -> bool:
    if inp.op in ("placeholder", "get_attr"):
        return True

    inp_val = inp.meta.get("val")
    output_val = output.meta.get("val")
    if not (isinstance(inp_val, torch.Tensor) and isinstance(output_val, torch.Tensor)):
        return False

    if len(inp_val.shape) != len(output_val.shape):
        return True

    same_shape = statically_known_true(sym_eq(inp_val.shape, output_val.shape))
    if not same_shape:
        for inp_dim, output_dim in zip(inp_val.shape, output_val.shape):
            if statically_known_true(sym_eq(inp_dim, 1)) and not statically_known_true(
                sym_eq(output_dim, 1)
            ):
                return True
        return False

    return inp_val.layout == torch.strided and any(
        statically_known_true(sym_eq(stride, 0)) for stride in inp_val.stride()
    )


def should_prefer_unfused_addmm(match):
    inp = match.kwargs["inp"]
    if not is_gpu(inp.meta["val"].device.type):
        return False
    if match.output_node().meta.get(_PRESERVE_FLEX_GEMM_GEMM_OP):
        return False
    mat1, mat2 = match.args
    inp_val = inp.meta["val"]
    mat1_val = mat1.meta["val"]
    mat2_val = mat2.meta["val"]
    if inp_val.dtype != mat1_val.dtype or inp_val.dtype != mat2_val.dtype:
        return False
    if inp_val.device != mat1_val.device or inp_val.device != mat2_val.device:
        return False
    # tuned_addmm drops the ignored input when beta == 0.
    if match.kwargs.get("beta", 1) == 0:
        return False
    # Unfusing would propagate matrix NaNs that alpha == 0 ignores.
    if match.kwargs.get("alpha", 1) == 0:
        return False

    output = match.output_node()
    if not _is_bias_like_addmm_input(inp, output):
        return False
    return all(is_pointwise_use(use) for use in output.users)


def should_prefer_unfused_baddbmm(match):
    inp = match.kwargs["inp"]
    if not is_gpu(inp.meta["val"].device.type):
        return False
    if match.output_node().meta.get(_PRESERVE_FLEX_GEMM_GEMM_OP):
        return False
    # tuned_baddbmm drops the ignored input when beta == 0.
    if match.kwargs.get("beta", 1) == 0:
        return False
    # Unfusing would propagate matrix NaNs that alpha == 0 ignores.
    if match.kwargs.get("alpha", 1) == 0:
        return False

    output = match.output_node()
    if not _is_bias_like_addmm_input(inp, output):
        return False
    return all(is_pointwise_use(use) for use in output.users)


@register_graph_pattern(
    CallFunction(
        aten.addmm,
        KeywordArg("inp"),
        Arg(),
        Arg(),
        beta=KeywordArg("beta"),
        alpha=KeywordArg("alpha"),
    ),
    # pyrefly: ignore [bad-argument-type]
    pass_dict=pass_patterns[2],
    extra_check=should_prefer_unfused_addmm,
)
def unfuse_bias_add_to_pointwise(match: Match, mat1, mat2, *, inp, alpha, beta):
    if config.keep_addmm_fused_for_half_dtypes and inp.meta["val"].dtype in (
        torch.bfloat16,
        torch.float16,
    ):
        # Narrowing-cast unfuse (PR #183680) is XPU-only: it preserves
        # precision on XPU pointwise but regresses accuracy on ROCm
        # (basic_gnn_edgecnn training+amp fails on gfx950 otherwise).
        if inp.meta["val"].device.type != "xpu":
            return
        if not (
            inp.op == "call_function"
            and inp.target is torch.ops.prims.convert_element_type.default
            and inp.args[0].meta["val"].dtype.is_floating_point
            and torch.finfo(inp.args[0].meta["val"].dtype).bits
            > torch.finfo(inp.meta["val"].dtype).bits
        ):
            return

    def repl(inp, x1, x2, alpha, beta):
        mm_result = x1 @ x2
        if alpha != 1:
            mm_result = alpha * mm_result
        if beta != 1:
            inp = beta * inp
        return inp + mm_result

    # pyrefly: ignore [bad-argument-type]
    match.replace_by_example(repl, [inp, mat1, mat2, alpha, beta])


@register_graph_pattern(
    CallFunction(
        aten.baddbmm,
        KeywordArg("inp"),
        Arg(),
        Arg(),
        beta=KeywordArg("beta"),
        alpha=KeywordArg("alpha"),
    ),
    # pyrefly: ignore [bad-argument-type]
    pass_dict=pass_patterns[2],
    extra_check=should_prefer_unfused_baddbmm,
)
def unfuse_bias_baddbmm_to_pointwise(match: Match, mat1, mat2, *, inp, alpha, beta):
    if config.keep_addmm_fused_for_half_dtypes and inp.meta["val"].dtype in (
        torch.bfloat16,
        torch.float16,
    ):
        if inp.meta["val"].device.type != "xpu":
            return
        if not (
            inp.op == "call_function"
            and inp.target is torch.ops.prims.convert_element_type.default
            and inp.args[0].meta["val"].dtype.is_floating_point
            and torch.finfo(inp.args[0].meta["val"].dtype).bits
            > torch.finfo(inp.meta["val"].dtype).bits
        ):
            return

    def repl(inp, x1, x2, alpha, beta):
        bmm_result = torch.bmm(x1, x2)
        if alpha != 1:
            bmm_result = alpha * bmm_result
        if beta != 1:
            inp = beta * inp
        return inp + bmm_result

    # pyrefly: ignore [bad-argument-type]
    match.replace_by_example(repl, [inp, mat1, mat2, alpha, beta])


def is_valid_addmm_fusion(match):
    if any(
        node.target is aten.mm.default and node.meta.get(_PRESERVE_FLEX_GEMM_GEMM_OP)
        for node in match.nodes
    ):
        return False

    mat1, mat2 = match.args
    inp = match.kwargs["inp"]

    if not (
        isinstance(inp, torch.fx.Node) and isinstance(inp.meta["val"], torch.Tensor)
    ):
        return False  # Input is a number

    in_shape = inp.meta["val"].shape
    mm_shape = mat1.meta["val"].shape[0], mat2.meta["val"].shape[1]
    matched = is_expandable_to(in_shape, mm_shape)
    if not matched:
        return False  # Shape mismatch

    inp_dtype = inp.meta["val"].dtype

    # aten cublas integration assumes equal dtypes
    if inp_dtype != mat1.meta["val"].dtype or inp_dtype != mat2.meta["val"].dtype:
        return False

    return not should_prefer_unfused_addmm(match)


@register_graph_pattern(
    CallFunction(
        aten.add,
        CallFunction(aten.mm, Arg(), Arg()),
        KeywordArg("inp"),
    ),
    # pyrefly: ignore [bad-argument-type]
    pass_dict=pass_patterns[2],
    extra_check=is_valid_addmm_fusion,
)
@register_graph_pattern(
    CallFunction(
        aten.add,
        KeywordArg("inp"),
        CallFunction(aten.mm, Arg(), Arg()),
    ),
    # pyrefly: ignore [bad-argument-type]
    pass_dict=pass_patterns[2],
    extra_check=is_valid_addmm_fusion,
)
def addmm(match, mat1, mat2, *, inp):
    def repl(inp, mat1, mat2):
        return aten.addmm(inp, mat1, mat2)

    match.replace_by_example(repl, [inp, mat1, mat2])


def _is_addcdiv_fma_eligible(match: Match) -> bool:
    """Guards for the addcdiv FMA re-fusion pass."""
    # aten.addcdiv requires floating-point self; check inp, not output, because
    # aten.div promotes integers to float so the output is float even for int inp.
    inp_val = match.kwargs["inp"].meta.get("val")
    if not (isinstance(inp_val, torch.Tensor) and inp_val.dtype.is_floating_point):
        return False
    # tl.fma / div_rn are Triton GPU-only
    out_val = match.output_node().meta.get("val")
    if not (
        isinstance(out_val, torch.Tensor) and out_val.device.type in ("cuda", "xpu")
    ):
        return False
    # aten.addcdiv requires all tensor args to be floating-point; integer
    # constants and SymInts can appear as t1/t2 in decomposed graphs.
    for key in ("t1", "t2"):
        node = match.kwargs.get(key)
        val = node.meta.get("val") if isinstance(node, torch.fx.Node) else node
        if not (isinstance(val, torch.Tensor) and val.dtype.is_floating_point):
            return False
    # aten.addcdiv requires a scalar value, not a tensor
    return not isinstance(match.kwargs.get("value"), torch.fx.Node)


@register_graph_pattern(
    CallFunction(
        aten.add.Tensor,
        KeywordArg("inp"),
        CallFunction(
            aten.mul.Tensor,
            CallFunction(aten.div.Tensor, KeywordArg("t1"), KeywordArg("t2")),
            KeywordArg("value"),
        ),
    ),
    # pyrefly: ignore [bad-argument-type]
    pass_dict=pass_patterns[2],
    extra_check=_is_addcdiv_fma_eligible,
)
def _fuse_addcdiv_to_fma(match: Match, inp, t1, t2, value) -> None:
    """Re-fuse ``inp + (t1/t2)*value`` back into ``aten.addcdiv``.

    torch.addcdiv is CompositeImplicitAutograd: it decomposes into
    aten.div + aten.mul + aten.add before Inductor sees the graph, making the
    FMA-aware lowering in lowering.py unreachable.  Re-inserting a single
    aten.addcdiv node lets that lowering fire (tl.fma + triton.language.div_rn).
    """

    def repl(
        inp: torch.Tensor, t1: torch.Tensor, t2: torch.Tensor, value
    ) -> torch.Tensor:
        return torch.ops.aten.addcdiv(inp, t1, t2, value=value)

    counters["inductor"]["addcdiv_fma_fused"] += 1
    match.replace_by_example(repl, [inp, t1, t2, value])


def _is_var_std_reduction_dedup_enabled(match: Match) -> bool:
    return config.var_std_reduction_dedup


def register_var_std_reduction_dedup_pattern():
    """
    Merge var and std reductions that have the same dimensions and correction.
    """
    _var_std_inp = KeywordArg("inp")
    _var_std_dims = KeywordArg("dims")
    var_reduc = CallFunction(
        aten.var.correction,
        _var_std_inp,
        _var_std_dims,
        correction=KeywordArg("var_correction"),
        keepdim=KeywordArg("keepdim"),
    )
    # _users=1 (default) means this won't match std_mean/var_mean decompositions
    # where the convert feeds both a var and a mean.
    std_reduc = CallFunction(
        aten.var.correction,
        CallFunction(
            prims.convert_element_type.default, _var_std_inp, KeywordArg("cvt_dtype")
        ),
        _var_std_dims,
        correction=KeywordArg("cvt_correction"),
        keepdim=KeywordArg("cvt_keepdim"),
    )

    @register_graph_pattern(
        MultiOutputPattern([var_reduc, std_reduc]),
        # pyrefly: ignore [bad-argument-type]
        pass_dict=pass_patterns[2],
        extra_check=_is_var_std_reduction_dedup_enabled,
    )
    def merge_std_var(
        match,
        inp,
        dims,
        var_correction,
        cvt_correction,
        cvt_dtype,
        keepdim,
        cvt_keepdim,
    ):
        for correction in (var_correction, cvt_correction):
            if isinstance(correction, torch.fx.Node):
                return
            if isinstance(correction, torch.SymInt | torch.SymFloat):
                return
        var_c = 1.0 if var_correction is None else float(var_correction)
        cvt_c = 1.0 if cvt_correction is None else float(cvt_correction)
        if var_c != cvt_c:
            return
        if keepdim != cvt_keepdim:
            return

        var_node, std_node = match.output_nodes()
        var_dtype = var_node.meta["val"].dtype

        def replacement(inp):
            cvt_inp = prims.convert_element_type.default(inp, cvt_dtype)
            var_result = aten.var.correction(
                cvt_inp, dims, correction=cvt_correction, keepdim=keepdim
            )
            var_casted = prims.convert_element_type.default(var_result, var_dtype)
            return (var_casted, var_result)

        counters["inductor"]["var_std_reduction_dedup"] += 1
        match.replace_by_example(replacement, [inp])


register_var_std_reduction_dedup_pattern()


def _pointwise_chain_can_fuse_to_output(node: torch.fx.Node) -> bool:
    """Whether downstream pointwise work can fuse through to graph output."""

    @functools.cache
    def visit(current: torch.fx.Node) -> tuple[bool, bool]:
        if not current.users:
            return False, False

        has_pointwise = False
        for user in current.users:
            if user.op == "output":
                continue
            if user.op != "call_function":
                return False, False
            target = user.target
            is_pointwise = False
            if target is operator.getitem:
                pass
            elif not isinstance(target, torch._ops.OpOverload):
                return False, False
            elif target not in L or not (
                torch.Tag.pointwise in target.tags or is_view(target)
            ):
                return False, False
            else:
                is_pointwise = torch.Tag.pointwise in target.tags

            reaches_output, child_has_pointwise = visit(user)
            if not reaches_output:
                return False, False
            has_pointwise |= is_pointwise or child_has_pointwise

        return True, has_pointwise

    reaches_output, has_pointwise = visit(node)
    return reaches_output and has_pointwise


def _normalized_scaled_mm(
    match: Match,
) -> tuple[torch.fx.Node, dict[str, Any]] | None:
    scaled_mm = next(
        node
        for node in match.nodes
        if node.op == "call_function" and node.target is aten._scaled_mm.default
    )
    from torch.fx.operator_schemas import normalize_function

    normalized = normalize_function(
        aten._scaled_mm.default,
        scaled_mm.args,
        scaled_mm.kwargs,
        normalize_to_only_use_kwargs=True,
    )
    return None if normalized is None else (scaled_mm, normalized.kwargs)


def _can_fold_scaled_mm_output_scale(match: Match) -> bool:
    """Whether ``_scaled_mm(...) * scale`` can use its native output scale.

    Restrict this rewrite to the NVGEMM path: other scaled-mm backends do not
    uniformly expose ``scale_result`` through Inductor yet.  The vendored
    Blackwell block-scaled kernel consumes one 0-D FP32 value through its alpha
    argument. Restricting the match to a true scalar preserves the original
    multiply's output shape and wrapped-scalar type promotion.
    """
    if not (config.max_autotune or config.max_autotune_gemm):
        return False
    # This rewrite needs to retry ordinary scaled-mm lowering when every
    # native-output-scale choice fails. Pipelined autotuning defers failures
    # until scheduler finalization, after this graph rewrite is irreversible.
    if config.pipeline_max_autotune_gemm:
        return False
    if not _use_autotune_backend("NVGEMM"):
        return False

    normalized = _normalized_scaled_mm(match)
    if normalized is None:
        return False
    _, normalized_kwargs = normalized

    # The native alpha argument is currently implemented only by the vendored
    # NVFP4 provider.  The packed FP4 dtype is shared with MXFP4, so include the
    # scale dtype in the recipe check instead of keying on the operands alone.
    expected_dtypes = {
        "input": torch.float4_e2m1fn_x2,
        "mat2": torch.float4_e2m1fn_x2,
        "scale_a": torch.float8_e4m3fn,
        "scale_b": torch.float8_e4m3fn,
    }
    for name, expected_dtype in expected_dtypes.items():
        arg = normalized_kwargs[name]
        value = arg.meta.get("val") if isinstance(arg, torch.fx.Node) else None
        if not isinstance(value, torch.Tensor) or value.dtype != expected_dtype:
            return False

    output_scale = match.kwargs["output_scale"]
    if not isinstance(output_scale, torch.fx.Node):
        return False
    scale_val = output_scale.meta.get("val")
    if not (
        isinstance(scale_val, torch.Tensor)
        and scale_val.device.type == "cuda"
        and scale_val.dtype == torch.float32
        and scale_val.dim() == 0
    ):
        return False

    # Leave a fully lowerable pointwise chain to scheduler epilogue fusion.
    # Fold early when that chain reaches an opaque/non-pointwise consumer,
    # since the scheduler cannot carry the scale across that boundary.
    output = match.output_node()
    if _pointwise_chain_can_fuse_to_output(output):
        return False

    return (
        normalized_kwargs["bias"] is None
        and normalized_kwargs["scale_result"] is None
        and not normalized_kwargs["use_fast_accum"]
    )


_scaled_mm_call = CallFunctionVarArgs(aten._scaled_mm.default)


@register_graph_pattern(
    CallFunction(
        aten.mul.Tensor,
        _scaled_mm_call,
        KeywordArg("output_scale"),
    ),
    # pyrefly: ignore [bad-argument-type]
    pass_dict=pass_patterns[1],
    extra_check=_can_fold_scaled_mm_output_scale,
)
@register_graph_pattern(
    CallFunction(
        aten.mul.Tensor,
        KeywordArg("output_scale"),
        _scaled_mm_call,
    ),
    # pyrefly: ignore [bad-argument-type]
    pass_dict=pass_patterns[1],
    extra_check=_can_fold_scaled_mm_output_scale,
)
def _fold_scaled_mm_output_scale(
    match: Match,
    *_args,
    output_scale,
    **_kwargs,
) -> None:
    """Move a scalar multiply into ``aten._scaled_mm.scale_result``.

    Doing this before lowering is important for QKV projections: their scaled
    output is split into multiple consumers, which prevents the scheduler's
    ordinary single-consumer template-epilogue fusion from seeing the multiply.
    """

    def repl(
        mat_a,
        mat_b,
        scale_a,
        scale_b,
        out_dtype,
        output_scale,
        use_fast_accum,
    ):
        return aten._scaled_mm.default(
            mat_a,
            mat_b,
            scale_a=scale_a,
            scale_b=scale_b,
            scale_result=output_scale,
            out_dtype=out_dtype,
            use_fast_accum=use_fast_accum,
        )

    counters["inductor"]["scaled_mm_output_scale_fused"] += 1
    normalized = _normalized_scaled_mm(match)
    if normalized is None:
        raise AssertionError("matched _scaled_mm arguments could not be normalized")
    _, normalized_kwargs = normalized
    replacement_nodes = match.replace_by_example(
        repl,
        [
            normalized_kwargs["input"],
            normalized_kwargs["mat2"],
            normalized_kwargs["scale_a"],
            normalized_kwargs["scale_b"],
            normalized_kwargs["out_dtype"],
            output_scale,
            normalized_kwargs["use_fast_accum"],
        ],
    )
    scaled_mm = next(
        node
        for node in replacement_nodes
        if node.op == "call_function" and node.target is aten._scaled_mm.default
    )
    # ``scale_result`` has native ATen semantics (and is ignored for BF16
    # outputs). Mark only the node synthesized from an explicit multiply so the
    # lowering can distinguish our internal alpha contract from a user-provided
    # ``scale_result`` argument.
    scaled_mm.meta[FOLDED_SCALED_MM_OUTPUT_SCALE] = True


def register_partial_reduction_pattern():
    "Reuse partial reductions in complete reductions"

    # post grad equivalents
    equiv_red = {
        aten.amax.default: aten.max.default,
        aten.amin.default: aten.min.default,
    }

    # TODO: to support other reductions like sum, would need to skip
    # lower precision reductions since partial output would need to be kept at fp32.
    for red_op in (aten.amax.default, aten.amin.default):
        inp = KeywordArg("input")
        partial_reduc = CallFunction(
            red_op, inp, KeywordArg("reduced_dims"), KeywordArg("keepdim")
        )
        full_reduc = CallFunction([red_op, equiv_red[red_op]], inp)

        @register_graph_pattern(
            MultiOutputPattern([partial_reduc, full_reduc]),
            # pyrefly: ignore [bad-argument-type]
            pass_dict=pass_patterns[2],
        )
        def reuse_partial(match, input, reduced_dims, keepdim):
            partial_red, full_red = match.output_nodes()

            # if they're small, reuse not worth it
            if not statically_known_true(input.meta["val"].numel() >= 4096):
                return True

            def replacement(inp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                partial = partial_red.target(inp, reduced_dims, keepdim)
                complete = full_red.target(partial)
                return (partial, complete)

            counters["inductor"]["partial_reduction_reuse"] += 1
            match.replace_by_example(replacement, [input])


register_partial_reduction_pattern()


def check_shape_cuda_and_fused_int_mm_mul_enabled(match):
    return (
        config.force_fuse_int_mm_with_mul
        and len(getattr(match.args[2].meta.get("val"), "shape", [])) == 2
        and getattr(match.args[2].meta.get("val"), "is_cuda", False)
    )


def is_index_put_and_requires_h2d_sync_for_gpu_value(node):
    from torch.fx.operator_schemas import normalize_function

    if node.target not in [
        torch.ops.aten.index_put.default,
        torch.ops.aten.index_put_.default,
    ]:
        return False
    # Inductor falls back to aten.index_put_.
    # index_put_ will call nonzero() and perform a H2D sync if
    # any of its indices are bool/byte tensors
    # However, it will short-circuit this H2D sync and run mask_fill_
    # if the value we are putting is a cpu scalar.
    # Therefore, when inductor sees an index_put_ with byte tensor indices,
    # it should *not* convert the cpu scalar value into a gpu tensor.
    args_, _kwargs = normalize_function(node.target, node.args, node.kwargs)  # type: ignore[misc]
    any_byte_bool_indices = False
    indices = args_[1]
    for i in indices:
        if i is not None and i.meta["val"].dtype in [torch.bool, torch.uint8]:
            any_byte_bool_indices = True

    val = args_[2].meta["val"]
    val_is_cpu_scalar = val.device.type == "cpu" and val.numel() == 1
    # If both these conditions hold, then converting the val
    # to a gpu tensor will incur a H2D sync when inductor calls aten.index_put_
    return any_byte_bool_indices and val_is_cpu_scalar


class ConstructorMoverPass:
    def __init__(
        self, target: str, allow_outputs: bool = False, allow_inputs: bool = False
    ) -> None:
        """
        Move constructors from cpu to the target_device.

        Sweeps through the module, looking for constructor nodes that can be moved
        to the target_device.

        A constructor node can be moved to the target_device iff all of its users
        can also be moved (tested by cannot_be_moved). Otherwise, all dependent
        constructor nodes won't be moved.

        - target: target device type
        - allow_outputs: allow outputs to be moved
        - allow_inputs: allow inputs to be moved
        """

        self.target = target
        self.allow_inputs = allow_inputs
        self.allow_outputs = allow_outputs

        if not isinstance(target, str):
            raise AssertionError(
                "target should be a string representing the device type. "
                f"Got: {type(target).__name__}"
            )

    def allow_cpu_device(self, node: fx.Node) -> bool:
        """
        Returns whether a node that returns a tensor on the target device may have
        cpu tensors as input.
        """
        return node.target in (
            torch.ops.aten.index.Tensor,
            torch.ops.aten.index_put.default,
            torch.ops.aten.index_put_.default,
            torch.ops.aten.copy.default,
            torch.ops.aten.copy_.default,
            torch.ops.aten.slice_scatter.default,
        )

    def is_on_target_device(self, node: fx.Node) -> bool:
        """
        Returns whether a node is on the target device.
        """
        node_device = self.get_node_device(node)
        return node_device is not None and node_device.type == self.target

    def is_cpu_scalar_tensor(self, node: fx.Node) -> bool:
        """
        Returns whether a node is a cpu scalar tensor.
        """
        device = self.get_node_device(node)
        is_cpu = device is not None and device.type == "cpu"
        ten = node.meta.get("val")
        is_scalar = isinstance(ten, torch.Tensor) and len(ten.size()) == 0
        return is_cpu and is_scalar

    def all_inputs_are_cpu_scalar_or_on_target_device(self, node: fx.Node) -> bool:
        """
        Returns whether a node's inputs are either cpu scalar tensors or
        on the target device.
        """
        inputs = (
            inp
            for inp in itertools.chain(node.args, node.kwargs.values())
            if isinstance(inp, fx.Node)
        )
        return all(
            self.is_cpu_scalar_tensor(inp) or self.is_on_target_device(inp)
            for inp in inputs
        )

    def cannot_be_moved(self, node: fx.Node) -> bool:
        """
        Returns whether a node can be moved to the target device.

        If this function returns False, it means that this node and all of its users
        won't be moved into the target device.
        """
        if node.target == "output":
            return not self.allow_outputs

        if not (
            isinstance(node.target, torch._ops.OpOverload)
            and node.target.namespace in ("prims", "aten")
        ):
            return True

        if is_index_put_and_requires_h2d_sync_for_gpu_value(node):
            return True

        return False

    def get_node_device(self, node: fx.Node) -> torch.device | None:
        """
        Get the device of a node.
        """
        ten = node.meta.get("val")
        return None if not isinstance(ten, torch.Tensor) else ten.device

    def get_cpu_indeg_count(self, graph: fx.Graph) -> dict[fx.Node, int]:
        """
        Get the number of cpu inputs to a node
        """
        cpu_indeg: dict[fx.Node, int] = Counter()

        for node in graph.nodes:
            cpu_count = 0

            def add_cpu_inp(node):
                nonlocal cpu_count
                device = self.get_node_device(node)
                cpu_count += device is not None and device.type == "cpu"

            pytree.tree_map_only(fx.Node, add_cpu_inp, (node.args, node.kwargs))

            # pyrefly: ignore [redundant-condition]
            if cpu_count:
                cpu_indeg[node] = cpu_count

        return cpu_indeg

    def __call__(self, graph: fx.Graph) -> None:
        target_devices = OrderedSet[torch.device]()
        constructors = []
        cpu_placeholders: OrderedSet[fx.Node] = OrderedSet()

        for node in graph.nodes:
            device = self.get_node_device(node)
            if device and device.type == self.target:
                target_devices.add(device)

            if (
                self.allow_inputs
                and node.op == "placeholder"
                and self.is_cpu_scalar_tensor(node)
            ):
                cpu_placeholders.add(node)
                constructors.append(node)
                continue

            if not (
                isinstance(node.target, torch._ops.OpOverload)
                and node.target.namespace in ("prims", "aten")
            ):
                continue

            if not torch._subclasses.fake_tensor._is_tensor_constructor(node.target):
                continue

            if node.kwargs.get("device") != torch.device("cpu"):
                continue

            if (
                torch._inductor.config.fallback_random
                and torch.Tag.nondeterministic_seeded in node.target.tags
            ):
                continue

            constructors.append(node)

        # not handling multiple target devices initially
        if not constructors or len(target_devices) != 1:
            return

        movable_constructors = self.find_movable_constructors(graph, constructors)

        target_device = next(iter(target_devices))
        movable_cpu_placeholders = movable_constructors & cpu_placeholders
        if movable_cpu_placeholders:
            node = next(iter(reversed(movable_cpu_placeholders)))
            last_node = node
            unsqueezed_nodes = []
            for elem in movable_cpu_placeholders:
                with graph.inserting_after(last_node):
                    unsqueezed_nodes.append(
                        graph.call_function(torch.ops.aten.unsqueeze.default, (elem, 0))
                    )
                    last_node = unsqueezed_nodes[-1]
            with graph.inserting_after(last_node):
                cpu_concat = graph.call_function(
                    torch.ops.aten.cat.default, (unsqueezed_nodes,)
                )
                last_node = cpu_concat
            with graph.inserting_after(last_node):
                gpu_concat = graph.call_function(
                    torch.ops.prims.device_put.default,
                    (cpu_concat, target_device, True),
                )
                last_node = gpu_concat
            with graph.inserting_after(last_node):
                gpu_split = graph.call_function(
                    torch.ops.aten.unbind.int, (gpu_concat,)
                )
                last_node = gpu_split
            for idx, node in enumerate(movable_cpu_placeholders):
                with graph.inserting_after(last_node):
                    gpu_node = graph.call_function(operator.getitem, (gpu_split, idx))
                    node.replace_all_uses_with(
                        gpu_node,
                        lambda x: (
                            x
                            not in [cpu_concat, gpu_concat, gpu_split, gpu_node]
                            + unsqueezed_nodes
                            and x.target != torch.ops.aten.copy_.default
                            and x.target != "output"
                        ),
                    )
                    last_node = gpu_node

                # noop elimination if there are other device_put for gpu_node to
                # target device. Alternatively, we could just move the other device_put
                # earlier in the graph, but that is not supported in fx graph yet.
                noop_device_puts = [
                    user
                    for user in gpu_node.users
                    if user.target is torch.ops.prims.device_put.default
                    and user.args[1] == target_device
                ]
                for noop in noop_device_puts:
                    noop.replace_all_uses_with(gpu_node)
                    graph.erase_node(noop)

        movable_constructors -= movable_cpu_placeholders
        for node in movable_constructors:
            kwargs = node.kwargs.copy()
            kwargs["device"] = target_device
            node.kwargs = kwargs

    def find_movable_constructors(
        self, graph: fx.Graph, constructors: list[fx.Node]
    ) -> OrderedSet[fx.Node]:
        """
        Starting from the cpu constructors, iterate through the graph and test that all of their
        downstream uses can safely be moved to cpu.
        """
        cpu_indeg: dict[fx.Node, int] = self.get_cpu_indeg_count(graph)

        # which constructors cannot be moved to gpu
        cannot_move_to_gpu = OrderedSet[fx.Node]()

        # For any node in the graph, which constructors does it have a dependency on
        constructor_dependencies: dict[fx.Node, OrderedSet[fx.Node]] = defaultdict(
            OrderedSet
        )

        # if a cpu node has a dependency on two different cpu constructors,
        # then if either constructor cannot be moved to gpu, the other cannot as well.
        # In this case any node with a dependency on one will have a dependency on the other
        equal_constructor_sets: dict[fx.Node, OrderedSet[fx.Node]] = {
            c: OrderedSet([c]) for c in constructors
        }

        def make_dependencies_equivalent(
            set1: OrderedSet[fx.Node], set2: OrderedSet[fx.Node]
        ) -> OrderedSet[fx.Node]:
            # could use union find but not worth complexity here
            set1.update(set2)
            for obj in set1:
                equal_constructor_sets[obj] = set1
            return set1

        # a moved cpu placeholder keeps its cpu tensor for the output use, but a
        # moved constructor changes the device the caller sees
        returned_constructors: OrderedSet[fx.Node] = OrderedSet()

        queue: list[fx.Node] = list(constructors)

        for c in queue:
            constructor_dependencies[c].add(c)

        while queue:
            node = queue.pop()
            dependencies = constructor_dependencies[node]

            for user in node.users:
                if self.cannot_be_moved(user):
                    cannot_move_to_gpu.update(dependencies)
                    break

                if user.target == "output":
                    returned_constructors.update(
                        c for c in dependencies if c.op != "placeholder"
                    )

                # this node was used on an op which takes in multiple devices and output a gpu
                # tensor. we can convert its cpu input to gpu without making further changes
                if self.allow_cpu_device(user) and self.is_on_target_device(user):
                    del cpu_indeg[user]
                elif (
                    self.allow_inputs
                    and self.is_on_target_device(user)
                    and self.all_inputs_are_cpu_scalar_or_on_target_device(user)
                ):
                    # this node takes only cpu scalar tensors or gpu tensors as inputs
                    # and outputs a gpu tensor. we can convert its cpu scalar inputs to gpu
                    # without making further changes
                    del cpu_indeg[user]
                else:
                    # otherwise, we should continue look at its downstream uses
                    cpu_indeg[user] -= 1
                    if cpu_indeg[user] == 0:
                        del cpu_indeg[user]
                        queue.append(user)

                unioned_set = make_dependencies_equivalent(
                    dependencies, constructor_dependencies[user]
                )
                constructor_dependencies[user] = unioned_set

        for node in cpu_indeg:
            if constructor_dependencies[node]:
                cannot_move_to_gpu.update(constructor_dependencies[node])

        cannot_move_to_gpu.update(returned_constructors)

        all_cannot_move_to_gpu = cannot_move_to_gpu.copy()
        for constructor in cannot_move_to_gpu:
            all_cannot_move_to_gpu.update(equal_constructor_sets[constructor])

        return OrderedSet(constructors) - all_cannot_move_to_gpu


def move_constructors_to_gpu(graph: fx.Graph) -> None:
    """
    Moves intermediary tensors which are constructed on the cpu to gpu when safe
    """

    # cudagraph does not support cpu tensors. In this pass, we update the graph
    # by explicitly moving cpu scalar tensors to gpu when profitable, relying on
    # graph partition to split off this data copy, and cudagraphifying
    # the remaining gpu ops.
    allow_inputs_outputs = bool(
        torch._inductor.config.triton.cudagraphs
        and torch._inductor.config.graph_partition
    )
    ConstructorMoverPass(
        get_gpu_type(),
        allow_inputs=allow_inputs_outputs,
        allow_outputs=allow_inputs_outputs,
    )(graph)
