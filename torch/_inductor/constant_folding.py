import collections
import logging
import operator
import typing_extensions
from collections.abc import Callable
from typing import Any

import torch
import torch.utils._pytree as pytree
from torch._dynamo.utils import counters
from torch._higher_order_ops.user_kernel_hop import is_user_kernel_functional_hop
from torch._inductor import config
from torch._inductor.freezing_utils import maybe_set_is_frozen_param
from torch._inductor.fx_utils import get_mutated_storages, get_node_storage, get_storage
from torch._prims_common import is_non_overlapping_and_dense_or_false
from torch.fx.experimental.const_fold import get_unique_attr_name_in_module
from torch.fx.experimental.symbolic_shapes import free_symbols
from torch.fx.graph_module import _get_attr
from torch.fx.passes.reinplace import _is_view_op
from torch.utils._ordered_set import OrderedSet


log = logging.getLogger(__name__)

aten = torch.ops.aten
prims = torch.ops.prims

# We would like to split modules into two subgraphs for runtime weight updates to work correctly.
# The use case and more information could be found at:
# https://docs.google.com/document/d/1inZC-8KarJ6gKB7G9egmYLx1V_dKX_apxon0w4zPC0Q/edit?usp=sharing
META_TAG = "MODULE_TYPE"
MODULE_TAG = "_MAIN_MODULE"
CONST_MODULE_TAG = "_CONST_MODULE"

_dont_constant_fold: list[torch.fx.node.Target] = []


def add_dont_constant_fold(op: torch.fx.node.Target) -> None:
    global _dont_constant_fold
    _dont_constant_fold.append(op)


def clear_dont_constant_fold() -> None:
    global _dont_constant_fold
    _dont_constant_fold.clear()


def replace_node_with_constant(
    gm: torch.fx.GraphModule,
    node: torch.fx.Node,
    constant: torch.Tensor | None = None,
    name: str | None = None,
) -> torch.fx.Node:
    g = gm.graph

    if name:
        qualname = name
    else:
        if not hasattr(gm, "_frozen_param_count"):
            gm._frozen_param_count = 0  # type: ignore[assignment]
        i = gm._frozen_param_count
        # pyrefly: ignore [bad-assignment]
        while True:
            qualname = f"_frozen_param{i}"
            if not hasattr(gm, qualname):
                break
            i += 1  # type: ignore[assignment, operator]

        gm._frozen_param_count = i + 1  # type: ignore[assignment, operator]

    with g.inserting_before(node):
        if constant is not None:
            new_input_node = g.create_node("get_attr", qualname, (), {})
        else:
            # this is the case for lifted constants
            new_input_node = g.create_node("placeholder", qualname, (), {})
        node.replace_all_uses_with(new_input_node)
        new_input_node.meta.update(node.meta)
        g.erase_node(node)
        new_input_node.name = node.name

    if constant is not None:
        # needed to suppress `does not reference an nn.Module, nn.Parameter, or buffer` warning
        gm.register_buffer(qualname, constant)
        setattr(gm, qualname, constant)
        # mark any constants created during freezing
        maybe_set_is_frozen_param(constant)
    return new_input_node


def is_const_source(
    node: torch.fx.Node, lifted_constant_names: list[str] | None
) -> bool:
    return node.op == "get_attr" or node.name in (lifted_constant_names or ())


class ConstantFolder(torch.fx.Interpreter):
    """
    Interprets gm to find the values that depend only on constants and records the
    nodes to fold in node_replacements. A value whose storage the graph writes in
    place is unknown, and so is everything computed from it.
    """

    def __init__(
        self,
        gm: torch.fx.GraphModule,
        skip_constructors: bool = False,
        lifted_constant_names: list[str] | None = None,
        skip_folding_node_fn: Callable[[torch.fx.Node], bool] | None = None,
    ) -> None:
        super().__init__(gm)
        self.node_replacements: dict[torch.fx.Node, Any] = {}
        self.replaced_uses: dict[torch.fx.Node, int] = collections.Counter()
        self.unknown_value = object()
        self.skip_constructors: bool = skip_constructors

        # overwrite this to deallocate env values if their only remaining use
        # is the output
        self.user_to_last_uses = self.node_to_last_non_output_use()
        self.lifted_constant_names = lifted_constant_names
        self.deferred_value = object()
        self.skip_folding_node_fn = skip_folding_node_fn
        self.mutated_storages = get_mutated_storages(gm)

    def _support_dynamic_shape(self) -> bool:
        # ConstantFolder not support dynamic shape now
        return False

    def _deduce_value(self, node: torch.fx.Node) -> Any:
        if self.lifted_constant_names is None:
            return super().run_node(node)
        # if lifted_constant_names is passed in, no concrete value is available
        # so we just check if all inputs have values
        if self.skip_folding_node_fn is not None and self.skip_folding_node_fn(node):
            return self.unknown_value
        flattened_node_inps = pytree.arg_tree_leaves(*node.args, **node.kwargs)
        for inp in flattened_node_inps:
            if (
                isinstance(inp, torch.fx.Node)
                and inp.name not in (self.lifted_constant_names or ())
                and self.env[inp] is not self.deferred_value
            ):
                return self.unknown_value
        return self.deferred_value

    def is_impure(self, node: torch.fx.node.Node) -> bool:
        def is_woq_int8_pattern(node: torch.fx.node.Node) -> bool:
            return (
                node.target is torch.ops.prims.convert_element_type.default  # type: ignore[return-value]
                and isinstance(node.args[0], torch.fx.Node)
                and "val" in node.args[0].meta
                and node.args[0].meta["val"].dtype == torch.int8  # type: ignore[union-attr]
                and node.args[1] == torch.bfloat16
            )

        if (
            is_woq_int8_pattern(node)
            or (
                node.target is torch.ops.aten.permute.default
                and len(node.users) == 1
                and is_woq_int8_pattern(next(iter(node.users)))
            )
        ) and is_const_source(
            node.args[0],  # type: ignore[arg-type]
            self.lifted_constant_names,
        ):
            # Case 1: int8_weight -> dq -> bf16_weight
            # Case 2: int8_weight -> permute -> dq -> bf16_weight
            return True

        quant_registered = (
            getattr(torch.ops.quantized_decomposed, "dequantize_per_channel", None)
            is not None
        )
        if quant_registered and node.target in [
            torch.ops.quantized_decomposed.dequantize_per_channel.default,
            torch.ops.quantized_decomposed.dequantize_per_tensor.default,
            torch.ops.quantized_decomposed.dequantize_per_tensor.tensor,
            torch.ops.quantized_decomposed.convert_element_type.no_fuse,
        ]:
            # For the pattern fp32_weight -> q -> dq
            # We only folding fp32_weight -> q
            # int8_weight and leave dq in graph to be fused
            return True

        if node.target in _dont_constant_fold:
            return True
        return False

    def node_to_last_non_output_use(self) -> dict[torch.fx.Node, list[torch.fx.Node]]:
        last_non_output_use = collections.defaultdict(list)
        seen_uses = OrderedSet[torch.fx.Node]()
        output_node = next(iter(reversed(self.module.graph.nodes)))  # type: ignore[arg-type, union-attr]

        for node in reversed(self.module.graph.nodes):  # type: ignore[arg-type, union-attr]
            if node.target == "output":
                continue

            def add_use(inp: torch.fx.Node) -> None:
                if inp in seen_uses:
                    return

                seen_uses.add(inp)
                last_non_output_use[node].append(inp)

            # In-place is fine since we don't mutate
            pytree.tree_map_only_(torch.fx.Node, add_use, (node.args, node.kwargs))

            # if this node is only used in output, we want to gc it right away
            if len(node.users) == 1 and output_node in node.users:
                last_non_output_use[node].append(node)

        return last_non_output_use

    @typing_extensions.override
    def run_node(self, node: torch.fx.Node) -> Any:
        if node.target == "output":
            # because we remove nodes from env on last non output use,
            # re-define them now or we'll get error in interpreter
            def set_env(arg: torch.fx.Node) -> None:
                self.env[arg] = self.unknown_value

            # In-place is fine since we don't mutate
            pytree.tree_map_only_(torch.fx.Node, set_env, node.args)
            return super().run_node(node)

        if self._aliases_mutated_storage(node):
            return self.unknown_value

        args, kwargs = self.fetch_args_kwargs_from_env(node)
        flattened_inputs = pytree.arg_tree_leaves(*args, **kwargs)

        # We need to do this weird thing because in cases where flattened_inputs
        # contains a ScriptObject, equality checking results in a type error if
        # the types are different.
        if any(
            type(self.unknown_value) is type(input_) and self.unknown_value == input_
            for input_ in flattened_inputs
        ):
            return self.unknown_value

        # TODO - fix errors with this
        if (
            node.op == "call_function"
            and node.target is aten._efficientzerotensor.default
        ):
            return self.unknown_value

        # TODO - constant folding a user kernel returns the inputs -- fix this
        if node.op == "call_function" and is_user_kernel_functional_hop(node.target):
            return self.unknown_value

        # skip constructors, since inductor generates optimal code for them already
        # and turning into tensor would result in an additional global memory read
        # TODO - more complicated strategy
        if (
            self.skip_constructors
            and not is_const_source(node, self.lifted_constant_names)
            and not any(isinstance(e, torch.Tensor) for e in flattened_inputs)
        ):
            return self.unknown_value

        # All mutations should either be removed or on inputs which we did not make constant
        if (
            isinstance(node.target, torch._ops.OpOverload)
            and torch.Tag.nondeterministic_seeded in node.target.tags
        ):
            return self.unknown_value

        if node.op == "call_function" and isinstance(
            node.target, torch._ops.HigherOrderOperator
        ):
            return self.unknown_value

        out = self._deduce_value(node)

        if isinstance(
            out,
            (
                torch._C.ScriptObject,
                torch._library.fake_class_registry.FakeScriptObject,
            ),
        ):
            return out

        if out is self.unknown_value:
            return self.unknown_value

        if not is_const_source(node, self.lifted_constant_names) and (
            isinstance(out, torch.Tensor) or out is self.deferred_value
        ):
            if (
                out is not self.deferred_value
                and out.device.type == "meta"  # pyrefly: ignore[missing-attribute]
            ):
                return out

            if not self.insertable_tensor_check(
                out  # pyrefly: ignore[bad-argument-type]
            ):
                return out

            if self.is_impure(node):
                return self.unknown_value

            self.add_node_replacement(node, out)  # pyrefly: ignore[bad-argument-type]

            flattened_node_inps = pytree.arg_tree_leaves(*node.args, **node.kwargs)

            for n in flattened_node_inps:
                if not isinstance(n, torch.fx.Node):
                    continue

                self.replaced_uses[n] += 1

            for to_delete in self.user_to_last_uses.get(node, []):
                if self.replaced_uses[to_delete] == len(to_delete.users):
                    self.node_replacements.pop(to_delete, None)

        return out

    def _aliases_mutated_storage(self, node: torch.fx.Node) -> bool:
        # The graph writes this storage in place, directly or through a view, so
        # its value changes at run time and must not be folded.
        storage = get_node_storage(node)
        return storage is not None and storage in self.mutated_storages

    def insertable_tensor_check(self, tensor: torch.Tensor) -> bool:
        return True

    def add_node_replacement(self, node: torch.fx.Node, tensor: torch.Tensor) -> None:
        self.node_replacements[node] = tensor

    def run(self) -> Any:  # type: ignore[override]
        env: dict[torch.fx.Node, Any] = {}
        self.insert_placerholder_values(env)
        return super().run(initial_env=env)

    def insert_placerholder_values(self, env: dict[torch.fx.Node, Any]) -> None:
        for n in self.module.graph.find_nodes(op="placeholder"):  # type: ignore[operator, union-attr]
            env[n] = self.unknown_value  # type: ignore[assignment]
        names = self.lifted_constant_names
        if names is None:
            return
        for n in self.module.graph.nodes:  # type: ignore[union-attr]
            if n.name in names and not self._aliases_mutated_storage(n):
                env[n] = self.deferred_value


def _is_view_or_cast(node: torch.fx.Node) -> bool:
    target = node.target
    val = node.meta.get("val")
    return (
        node.op == "call_function"
        and isinstance(target, torch._ops.OpOverload)
        and (target.is_view or target is torch.ops.prims.convert_element_type.default)
        and not (isinstance(val, torch.Tensor) and val.is_complex())
    )


def _is_fusible_pointwise(node: torch.fx.Node) -> bool:
    # Inductor falls back to ATen for complex ops and registered fallbacks, so
    # they don't fuse.
    target = node.target
    val = node.meta.get("val")
    if (
        node.op != "call_function"
        or not isinstance(target, torch._ops.OpOverload)
        or target.is_view
        or torch.Tag.pointwise not in target.tags
        or (isinstance(val, torch.Tensor) and val.is_complex())
    ):
        return False
    from torch._inductor.lowering import fallbacks, lowerings

    return target in lowerings and target not in fallbacks


def _cheaper_to_recompute(
    gm: torch.fx.GraphModule, node: torch.fx.Node, constant: Any
) -> OrderedSet[torch.fx.Node] | None:
    """If storing `constant` would only add memory traffic, return the nodes that
    compute it so they can stay in the graph. That holds when it is larger than
    the constants it is computed from, only views and `convert_element_type`
    compute it, and every user is a pointwise op the computation fuses into."""
    if (
        not isinstance(constant, torch.Tensor)
        or constant.is_complex()
        or not node.users
        or not all(_is_fusible_pointwise(user) for user in node.users)
    ):
        return None
    computation = OrderedSet[torch.fx.Node]()
    source_bytes: dict[int, int] = {}
    stack = [node]
    while stack:
        cur = stack.pop()
        if cur.op == "get_attr":
            source = _get_attr(gm, cur.target)  # type: ignore[arg-type]
            if not isinstance(source, torch.Tensor):
                return None
            storage = source.untyped_storage()
            source_bytes[storage.data_ptr()] = storage.nbytes()
        elif cur not in computation:
            if not _is_view_or_cast(cur):
                return None
            computation.add(cur)
            stack.extend(cur.all_input_nodes)
    if constant.untyped_storage().nbytes() <= sum(source_bytes.values()):
        return None
    return computation


def constant_fold(
    gm: torch.fx.GraphModule,
    constraint_fn: Callable[[torch.fx.Node], bool] | None = None,
    *,
    keep_cheap_widenings: bool = False,
) -> OrderedSet[torch.fx.Node]:
    """Replace constant subgraphs with their values. With `keep_cheap_widenings`,
    a widening view/cast subgraph whose stored value would be larger than its
    inputs and whose users are all pointwise stays in the graph instead (see
    `_cheaper_to_recompute`).

    Returns the live nodes left in the graph by `keep_cheap_widenings`."""
    kept = OrderedSet[torch.fx.Node]()
    with torch.utils._python_dispatch._disable_current_modes():
        cf = ConstantFolder(gm, skip_constructors=True)
        cf.run()

        for node, constant in cf.node_replacements.items():
            if constraint_fn is not None and not constraint_fn(node):
                continue
            if keep_cheap_widenings:
                computation = _cheaper_to_recompute(gm, node, constant)
                if computation is not None:
                    kept |= computation
                    continue
            replace_node_with_constant(gm, node, constant)

        erased_params = []
        for node in gm.graph.find_nodes(op="get_attr"):
            if len(node.users) == 0:
                if hasattr(gm, node.target):
                    delattr(gm, node.target)
                erased_params.append(node)

        for node in erased_params:
            gm.graph.erase_node(node)

        gm.graph.eliminate_dead_code()
        gm.graph.lint()
        gm.recompile()

    return kept & OrderedSet(gm.graph.nodes)


def constant_graph_tag(
    gm: torch.fx.GraphModule,
    skip_constructors: bool = True,
    lifted_constant_names: list[str] | None = None,
    skip_folding_node_fn: Callable[[torch.fx.Node], bool] | None = None,
) -> None:
    with torch.utils._python_dispatch._disable_current_modes():
        cf = ConstantFolder(
            gm,
            skip_constructors=skip_constructors,
            lifted_constant_names=lifted_constant_names,
            skip_folding_node_fn=skip_folding_node_fn,
        )
        cf.run()

        for node in gm.graph.nodes:
            if skip_folding_node_fn is not None and skip_folding_node_fn(node):
                node.meta[META_TAG] = MODULE_TAG
                continue
            if (
                is_const_source(node, lifted_constant_names)
                or node in cf.node_replacements
                or node in cf.replaced_uses
            ):
                node.meta[META_TAG] = CONST_MODULE_TAG
            else:
                node.meta[META_TAG] = MODULE_TAG


def run_and_get_constant_graph(
    gm: torch.fx.GraphModule,
    skip_constructors: bool = True,
    lifted_constant_names: list[str] | None = None,
    skip_folding_node_fn: Callable[[torch.fx.Node], bool] | None = None,
) -> torch.fx.GraphModule:
    """
    Construct a GraphModule which corresponds to the part which could be
    constant folded in provided gm.
    """

    constant_graph_tag(
        gm, skip_constructors, lifted_constant_names, skip_folding_node_fn
    )

    def untag(node: torch.fx.Node) -> bool:
        used_to_fold = False
        for u in node.users:
            if u.meta[META_TAG] == CONST_MODULE_TAG:
                used_to_fold = True
                break
        if not used_to_fold:
            node.meta[META_TAG] = MODULE_TAG
        return used_to_fold

    # We rewrite the tags, if it's a constant being directly consumed, without
    # any folding opportunity, we keep it in main gm.
    for node in gm.graph.nodes:
        if node.op == "get_attr" or (node.name in (lifted_constant_names or ())):
            untag(node)

    new_graph = torch.fx.Graph()

    node_remapping: dict[torch.fx.Node, torch.fx.Node] = {}
    output_nodes = []
    for node in gm.graph.nodes:
        if node.meta[META_TAG] == MODULE_TAG:
            continue

        new_node = new_graph.node_copy(node, lambda x: node_remapping[x])
        node_remapping[node] = new_node

        for user in node.users:
            if user.meta[META_TAG] == MODULE_TAG:
                output_nodes.append(new_node)
                break

    new_graph.output(tuple(output_nodes))
    new_graph.lint()
    new_gm = torch.fx.GraphModule(gm, new_graph)

    return new_gm


# Pointwise ops that lower to a math library call (libdevice on GPU). Inductor recomputes a
# pointwise producer inside every consumer thread, so a subgraph with one is worth folding.
_TRANSCENDENTAL_OPS = OrderedSet(
    [
        aten.acos,
        aten.acosh,
        aten.asin,
        aten.asinh,
        aten.atan,
        aten.atan2,
        aten.atanh,
        aten.cos,
        aten.cosh,
        aten.digamma,
        aten.erf,
        aten.erfc,
        aten.erfinv,
        aten.exp,
        aten.exp2,
        aten.expm1,
        aten.lgamma,
        aten.log,
        aten.log10,
        aten.log1p,
        aten.log2,
        aten.logit,
        aten.pow,
        aten.sigmoid,
        aten.sin,
        aten.sinh,
        aten.tan,
        aten.tanh,
    ]
)

# Ops whose output a constant must not capture: uninitialized memory (empty, resize) or the
# bytes of a file (from_file).
_UNFOLDABLE_OPS = OrderedSet(
    [
        aten._resize_output,
        aten.empty,
        aten.empty_like,
        aten.empty_permuted,
        aten.empty_strided,
        aten.from_file,
        aten.new_empty,
        aten.new_empty_strided,
        aten.resize,
        aten.resize_as,
        prims.empty,
        prims.empty_permuted,
        prims.empty_strided,
    ]
)

# Eager computes the folded values, and it has kernels for nearly every op on these dtypes.
# On fp8, uint16-64 or complex it lacks many that Inductor codegen still handles.
_FOLDABLE_DTYPES = OrderedSet(
    [
        torch.bool,
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
    ]
)

_LOW_PRECISION_DTYPES = OrderedSet([torch.float16, torch.bfloat16])

# Ops that are not pointwise but that Inductor still turns into index math in each consumer.
# prims.rev is flip after decomposition.
_INDEX_MATH_OPS = OrderedSet([aten.cat, aten.constant_pad_nd, aten.repeat, prims.rev])

# Random ops, and ops whose output shape or scalar output depends on the input values.
_UNFOLDABLE_TAGS = OrderedSet(
    [
        torch.Tag.nondeterministic_seeded,
        torch.Tag.dynamic_output_shape,
        torch.Tag.data_dependent_output,
    ]
)


def should_fold_constructor_subgraphs(*, is_subgraph: bool) -> bool:
    """Return True if `fold_constructor_subgraphs` should run on the current post-grad graph.

    Skipped where a constant can't live:
    - a HOP subgraph can be a pointwise-only body (flex_attention score_mod) with no buffers;
    - AOTInductor ships constants as named weights that users can load or replace
      (load_constants); folded ones have no name in the user's weights;
    - compile-on-one-rank shares one compiled graph, but a constant is on one rank's device;
    - the FX wrapper keeps graph constants as real tensors in node meta, and its fake
      propagation rejects them.

    Skipped in modes that choose each op's kernel for its numerics, since eager kernels
    compute the constants: batch-invariant, strict numerics, and Inductor's deterministic
    mode while eager can still pick nondeterministic kernels (atomics in scatter_reduce
    prod): deterministic algorithms are off or set with warn_only=True.

    TODO: fold in invoke_subgraph bodies too, e.g. a RoPE table rebuilt by every repeated
    layer. This needs _recursive_post_grad_passes to tell invoke_subgraph bodies from
    pointwise-only ones, and a test that Inductor lowers a get_attr inside them.
    """
    from torch._inductor.virtualized import V
    from torch.fx.experimental.proxy_tensor import _coor_enabled

    return (
        config.constant_fold_constructor_subgraphs
        and not is_subgraph
        and not V.aot_compilation
        and not _coor_enabled()
        and not config.fx_wrapper
        and not config.batch_invariant
        and config.numerics != "strict"
        and (
            not config.deterministic_mode_enabled()
            or (
                torch.are_deterministic_algorithms_enabled()
                and not torch.is_deterministic_algorithms_warn_only_enabled()
            )
        )
    )


def fold_constructor_subgraphs(gm: torch.fx.GraphModule, *, max_bytes: int) -> bool:
    """Replace small subgraphs that read no graph input with constants computed at compile time.

    Example: under deterministic algorithms, `cu_seqlens` for two packed sequences of 1536
    tokens runs 19 kernels per call:

        iota(1536) -> repeat -> eq -> cumsum -> where -> scatter -> slice -> [0, 1536, 3072]

    After this pass, the graph slices `_folded_scatter`, a 4-element int32 constant computed
    once at compile time.

    A node folds when:
    (a) it is a pure aten or prims op: not mutable, random, data-dependent, `empty`, `resize`
        or `from_file`;
    (b) every node it reads folds too, so nothing that reads a placeholder or get_attr folds;
    (c) each output is static, on the CPU or a present accelerator, has a dtype in
        `_FOLDABLE_DTYPES` and is at most `max_bytes`;
    (d) no op in the graph writes its storage in place;
    (e) it is a view or getitem, or it writes no bf16/fp16, or `emulate_precision_casts` is
        set: eager rounds a bf16/fp16 result, while Inductor keeps fp32 between fused ops.
        So in `fp32_table.bfloat16()`, `fp32_table` folds and the cast does not.

    A folded tensor read by a non-folded node becomes a constant if its subgraph holds an op
    that is not cheap to recompute (`_is_cheap_to_recompute`): a lone `arange` stays. The
    constants of one graph hold at most `max_bytes` in total. A constant that the graph
    returns, or a view of it, is cloned, so callers can mutate the output.

    Returns whether the pass changed the graph.
    """
    # Lazy import: post_grad imports this module.
    from torch._inductor.fx_passes.post_grad import _received_into

    graph = gm.graph
    written_storages = get_mutated_storages(gm)
    # irecv and batch_p2p_ops write their buffers in place, though their schemas are functional.
    for node in graph.nodes:
        for received in pytree.tree_leaves(_received_into(node)):
            if (
                isinstance(received, torch.fx.Node)
                and (storage := get_node_storage(received)) is not None
            ):
                written_storages.add(storage)

    # Find the nodes that fold, and those whose subgraph holds an op that is not cheap to
    # recompute.
    foldable = OrderedSet[torch.fx.Node]()
    worth_folding = OrderedSet[torch.fx.Node]()
    for node in graph.nodes:
        if not _is_foldable(node, foldable, written_storages, max_bytes):
            continue

        foldable.add(node)
        if not _is_cheap_to_recompute(node) or any(
            input_node in worth_folding for input_node in node.all_input_nodes
        ):
            worth_folding.add(node)

    # A folded tensor read by a non-folded node becomes a constant, until the graph's
    # constants reach max_bytes. A view stays in the graph and reads the constant of the
    # node that owns its storage.
    to_materialize = OrderedSet[torch.fx.Node]()
    total_bytes = 0
    for node in foldable:
        if not isinstance(node.meta["val"], torch.Tensor) or all(
            user in foldable for user in node.users
        ):
            continue

        base = _view_base(node)
        fake = base.meta["val"]
        if (
            base in to_materialize
            or base not in worth_folding
            or not is_non_overlapping_and_dense_or_false(fake)
        ):
            continue

        num_bytes = fake.numel() * fake.element_size()
        if total_bytes + num_bytes <= max_bytes:
            to_materialize.add(base)
            total_bytes += num_bytes

    if not to_materialize:
        return False

    # Run the subgraphs eagerly, on real tensors. A value is freed after its last use.
    subgraph_nodes = OrderedSet[torch.fx.Node]()
    pending = list(to_materialize)
    while pending:
        node = pending.pop()
        if node not in subgraph_nodes:
            subgraph_nodes.add(node)
            pending.extend(node.all_input_nodes)

    uses_left = {
        node: sum(user in subgraph_nodes for user in node.users)
        for node in subgraph_nodes
    }
    values: dict[torch.fx.Node, Any] = {}
    constants: dict[torch.fx.Node, torch.Tensor] = {}
    with (
        torch.utils._python_dispatch._disable_current_modes(),
        torch._C._DisableAutocast(),
        torch.inference_mode(False),
        torch.no_grad(),
    ):
        used_accel_devices: OrderedSet[torch.device] = OrderedSet()
        for node in graph.nodes:
            if node not in subgraph_nodes:
                continue

            # A node whose input failed in eager is skipped.
            if all(input_node in values for input_node in node.all_input_nodes):
                args, kwargs = torch.fx.node.map_arg(
                    (node.args, node.kwargs), values.__getitem__
                )
                try:
                    result = node.target(*args, **kwargs)  # type: ignore[operator]
                    values[node] = result
                    if isinstance(result, torch.Tensor) and result.device.type != "cpu":
                        used_accel_devices.add(result.device)
                except (RuntimeError, IndexError, ValueError) as error:
                    # E.g. eager has no kernel for this dtype, or no deterministic one, or an
                    # index is out of bounds. The compiled code then runs the op, as it would
                    # without this pass.
                    counters["inductor"]["constructor_fold_eager_errors"] += 1
                    log.debug("Not folding %s: eager raised %s", node, error)

            for input_node in node.all_input_nodes:
                uses_left[input_node] -= 1
                if uses_left[input_node] == 0 and input_node not in to_materialize:
                    values.pop(input_node, None)

        # Complete any async accelerator ops or non-blocking D2H transfers before
        # copying into standalone constants.
        accel = torch.accelerator.current_accelerator()
        if accel is not None:
            for dev in used_accel_devices:
                if dev.type == accel.type:
                    torch.accelerator.synchronize(dev)

        for node in to_materialize:
            if node not in values:
                continue

            # They differ only if the op's meta function disagrees with its eager kernel.
            fake, value = node.meta["val"], values[node]
            if value.shape != fake.shape or value.dtype != fake.dtype:
                log.debug(
                    "Not folding %s: eager returned %s %s, the graph traced %s %s",
                    node,
                    value.dtype,
                    value.shape,
                    fake.dtype,
                    fake.shape,
                )
                continue

            # A compact copy with the traced strides, device and pinning.
            constant = aten.empty_strided.default(
                fake.shape,
                fake.stride(),
                dtype=fake.dtype,
                device=fake.device,
                pin_memory=fake.is_pinned(),
            )
            constants[node] = aten.copy_.default(constant, value)
            if constant.device.type != "cpu":
                used_accel_devices.add(constant.device)

        # Ensure accelerator constants materialized on a side stream are visible to
        # any runtime stream.
        if accel is not None:
            for dev in used_accel_devices:
                if dev.type == accel.type:
                    torch.accelerator.synchronize(dev)

    # Swap in the constants, then erase the subgraphs they replace.
    # TODO: Inductor inlines small folded constants as literals, splitting 3D RoPE from 1
    # kernel into 2 (15.04 vs 13.44 us on GB300 with always_keep_tensor_constants=True).
    # Keeping folded constants as buffers needs a per-constant opt-out from literal inlining.
    output_storages = _output_storages(graph)
    for node, constant in constants.items():
        fake = node.meta["val"]
        name = get_unique_attr_name_in_module(gm, f"_folded_{node.name}")
        constant_node = replace_node_with_constant(gm, node, constant, name=name)

        if _aliases_reach_output(constant_node, output_storages):
            with graph.inserting_after(constant_node):
                clone = graph.call_function(aten.clone.default, (constant_node,))
            clone.meta.update(constant_node.meta)
            clone.meta["val"] = fake.clone()
            constant_node.replace_all_uses_with(
                clone, delete_user_cb=lambda user: user is not clone
            )

    for node in reversed(foldable):
        if node not in constants and not node.users:
            graph.erase_node(node)

    counters["inductor"]["folded_constructor_constants"] += len(constants)
    return bool(constants)


def _is_foldable(
    node: torch.fx.Node,
    foldable: OrderedSet[torch.fx.Node],
    written_storages: OrderedSet[int],
    max_bytes: int,
) -> bool:
    """Whether `node` meets rules (a) to (e) of `fold_constructor_subgraphs`."""
    if node.op != "call_function" or any(
        input_node not in foldable for input_node in node.all_input_nodes
    ):
        return False

    target = node.target
    if target is not operator.getitem and (
        not isinstance(target, torch._ops.OpOverload)
        or target.namespace not in ("aten", "prims")
        or target._schema.is_mutable
        or node.is_impure()
        or any(tag in _UNFOLDABLE_TAGS for tag in target.tags)
        or target.overloadpacket in _UNFOLDABLE_OPS
        or target in _dont_constant_fold
    ):
        return False

    val = node.meta.get("val")
    raw_outputs = val if isinstance(val, (list, tuple)) else [val]
    if not raw_outputs:
        return False

    tensor_outputs: list[torch.Tensor] = []
    for output in raw_outputs:
        if not (
            isinstance(output, torch.Tensor)
            and output.layout == torch.strided
            and not output.is_nested
            and torch._C._has_storage(output)
            and output.dtype in _FOLDABLE_DTYPES
            and _runs_eagerly_on(output.device)
            and not free_symbols(output)
            and output.numel() * output.element_size() <= max_bytes
            and get_storage(output) not in written_storages
        ):
            return False
        tensor_outputs.append(output)

    # Rule (e). A view or getitem does not round.
    if (
        config.emulate_precision_casts
        or target is operator.getitem
        or _is_view_op(target)
    ):
        return True

    return not any(output.dtype in _LOW_PRECISION_DTYPES for output in tensor_outputs)


def _runs_eagerly_on(device: torch.device) -> bool:
    """Whether this process can run eager kernels on `device`: the CPU or a present accelerator.

    Example: on a host with one GPU, `cpu`, `cuda` and `cuda:0` -> True; `cuda:1` and `meta`
    -> False.
    """
    if device.type == "cpu":
        return True

    accelerator = torch.accelerator.current_accelerator()
    return (
        accelerator is not None
        and accelerator.type == device.type
        and (device.index or 0) < torch.accelerator.device_count()
    )


def _is_cheap_to_recompute(node: torch.fx.Node) -> bool:
    """Whether Inductor recomputes `node` in each consumer at about the cost of a load.

        iota, full, view, getitem         -> True
        mul, add, where                   -> True: Inductor inlines them into each consumer
        rev (flip), repeat, cat, pad      -> True: index math (_INDEX_MATH_OPS)
        pow, cos (_TRANSCENDENTAL_OPS)    -> False: a math-library call per element
        cumsum, scatter, sort             -> False: a kernel of their own

    So `iota -> mul -> cumsum` is worth a constant, and `iota -> flip` is not.
    """
    target = node.target
    if target is operator.getitem or _is_view_op(target) or not node.all_input_nodes:
        return True

    return isinstance(target, torch._ops.OpOverload) and (
        target.overloadpacket in _INDEX_MATH_OPS
        or (
            torch.Tag.pointwise in target.tags
            and target.overloadpacket not in _TRANSCENDENTAL_OPS
        )
    )


def _view_base(node: torch.fx.Node) -> torch.fx.Node:
    """Walk up view ops to the node that owns the storage.

    Example: for `cos -> unsqueeze -> expand`, `_view_base(expand)` is `cos`. For
    `getitem(split(cos), 1)`, it is `cos`; for `getitem(sort(x), 0)`, the getitem.
    """
    while True:
        view = node.args[0] if node.target is operator.getitem else node
        if not (
            isinstance(view, torch.fx.Node)
            and _is_view_op(view.target)
            and isinstance(base := view.args[0], torch.fx.Node)
        ):
            return node

        node = base


def _output_storages(graph: torch.fx.Graph) -> OrderedSet[int]:
    """Return the fake-tensor storage ids of all tensor leaves returned by `graph`."""
    storages: OrderedSet[int] = OrderedSet()
    output_node = graph.output_node()
    for out in pytree.tree_leaves(output_node.args):
        if not isinstance(out, torch.fx.Node):
            continue
        for leaf in pytree.tree_leaves(out.meta.get("val")):
            if isinstance(leaf, torch.Tensor) and torch._C._has_storage(leaf):
                storages.add(get_storage(leaf))
    return storages


def _op_may_alias_arg(
    user: torch.fx.Node, target: torch._ops.OpOverload, arg_node: torch.fx.Node
) -> bool:
    """Return True if `target`'s schema aliases an input parameter bound to `arg_node`."""
    for idx, schema_arg in enumerate(target._schema.arguments):
        if schema_arg.alias_info is None:
            continue

        if idx < len(user.args):
            bound = user.args[idx]
        elif schema_arg.name in user.kwargs:
            bound = user.kwargs[schema_arg.name]
        else:
            continue

        if any(leaf is arg_node for leaf in pytree.tree_leaves(bound)):
            return True

    return False


def _aliases_reach_output(
    node: torch.fx.Node, output_storages: OrderedSet[int]
) -> bool:
    """Whether the graph returns `node` or a tensor that may alias it.

    Example: `return constant[:3]` -> True; `return constant + x` -> False.
    """
    if (storage := get_node_storage(node)) is not None and storage in output_storages:
        return True

    visited = OrderedSet([node])
    pending = [node]
    while pending:
        current = pending.pop()
        for user in current.users:
            if user.op == "output":
                return True

            if user in visited:
                continue

            # A mutable op (e.g. `inpt.set_(constant)`) can attach `current`'s
            # storage to an input or external tensor without `alias_info` on `source`.
            target = user.target
            if isinstance(target, torch._ops.OpOverload) and target._schema.is_mutable:
                return True

            # An item of an alias, a HOP that may pass through or alias operands,
            # or an OpOverload whose schema or tags allow aliasing `current`.
            if (
                target is operator.getitem
                or isinstance(target, torch._ops.HigherOrderOperator)
                or (
                    isinstance(target, torch._ops.OpOverload)
                    and (
                        torch.Tag.maybe_aliasing_or_mutating in target.tags
                        or _op_may_alias_arg(user, target, current)
                    )
                )
            ):
                visited.add(user)
                pending.append(user)
    return False
