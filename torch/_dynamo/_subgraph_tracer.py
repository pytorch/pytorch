"""
SubgraphTracer builds one FX graph while Dynamo traces Python code. OutputGraph owns
a root tracer, and one nested tracer for each body function of a higher order operator.
"""

from __future__ import annotations

import logging
import weakref
from typing import Any, TYPE_CHECKING

import sympy

import torch
import torch.utils._pytree as pytree
from torch import fx
from torch._guards import TracingContext
from torch._library.fake_class_registry import FakeScriptObject
from torch.utils._ordered_set import OrderedSet
from torch.utils._python_dispatch import is_traceable_wrapper_subclass

from ._node_metadata import NodeMetadataRecorder
from ._pt2_compliant_ops import check_pt2_compliant_op
from ._subgraph_aliasing import (
    find_aliased_input_mutation,
    find_aliasing,
    find_input_mutation,
)
from ._symbol_binding import LazyProxy, lift_basic_symbols, track_produced_symints
from .current_scope_id import current_scope_id
from .source import GetItemSource, is_from_local_source
from .utils import bytecode_tracing_timed, get_unique_name_wrt, set_example_value


if TYPE_CHECKING:
    import traceback
    from collections.abc import Callable

    from torch._guards import Source
    from torch.fx.node import Target

    from ._subgraph_aliasing import AliasingInfo, MutationInfo
    from .output_graph import OutputGraph
    from .variables.base import VariableTracker

log = logging.getLogger(__name__)


class SubgraphTracer(fx.Tracer):
    """
    Holds an FX graph that is being traced. OutputGraph owns a SubgraphTracer
    and the separation of responsibilities is that SubgraphTracer is
    responsible for building the graph while OutputGraph is responsible for
    compiling and executing the graph.
    """

    def __init__(
        self,
        output_graph: OutputGraph,
        parent: SubgraphTracer | None = None,
        is_export: bool = False,
        source_target: Target | None = None,
        description: str | None = None,
    ) -> None:
        super().__init__()
        self.output_graph = weakref.proxy(output_graph)
        self.graph = torch.fx.Graph()
        self._non_empty_graph_calls: tuple[fx.Node, fx.Node] | None = None

        # See note [Export inputs must be explicitly passed in]
        self.is_export = is_export
        # Map from graph input name to its placeholder proxy object, where the
        # map's keys give all current placeholder node names and can be used to
        # create unique node names
        self.input_name_to_proxy: dict[str, fx.Proxy] = {}
        # Node => computed real value (see utils.get_real_value)
        self.real_value_cache: dict[fx.Node, torch.Tensor] = {}
        # [device-as-parameter] the single coor::current_device_index observation
        # for this tracer, mirroring _current_device_edge's node cache. Per-tracer
        # rather than per-graph: a HOP gives each subgraph its own tracer, and a
        # proxy belonging to a sibling cannot be lifted into this one.
        self.coor_current_device_index_var: VariableTracker | None = None

        # SubgraphTracers can be nested. See NOTE [HigherOrderOperator tracing design]
        self.parent = parent
        self.source_target = source_target
        self.description = description
        # A dict mapping previously free variables (Proxy objects)
        # to new Proxy objects that wrap inputs to this subgraph.
        #
        # This dict maps proxies in outer graphs to placeholders in current graph.
        # It serves two purposes:
        # - Proxies are associated with VariableTrackers. If we see
        # the same VariableTracker twice (and it is a free variable),
        # then we want to use the same Proxy in the current subgraph to
        # record the tracing.
        # - If we are tracing a HigherOrderOperator's body_fn, then we
        # need to keep track of what free variables were lifted so we can
        # rewrite the HigherOrderOperator call using the traced body_fn.
        # Dicts maintain the order of args for the HigherOrderOperator call.
        self.lifted_freevars: dict[fx.Proxy, fx.Proxy] = {}

        # map basic symbols (unbacked and unbacked) to their bound proxies.
        # There are only two cases where bound_symbols will be recorded:
        # 1. when we create_graph_input for a backed SymInt that's basic symbol
        # 2. when we track_produced_symints for intermediate results
        # bound_symbols always map the symbol to the proxy whose
        # tracer is the current tracer that's readily accessible in current tracer's graph.
        self.bound_symbols: dict[sympy.Symbol, torch.fx.Proxy | LazyProxy] = {}

        # Maps _DynamicScalar object ids to allocated SymInt nodes, for symbol reuse
        self.dynamic_scalar_nodes: dict[int, torch.SymInt] = {}

        # True if we want to allow externally visible side-effects (doesn't throw error on their existence)
        # during this tracer's tracing. This is currently only used by experimental AC out-of-tree
        # via torch._dynamo.utils._disable_side_effect_safety_checks_for_current_subtracer.
        # Note: Externally visible side-effects are allowed if this flag OR the above flag is True.
        self.unsafe_allow_externally_visible_side_effects = False
        self.traced_with_externally_visible_side_effects = False
        # True if we want to allow side effects by returning them as extra outputs from the subgraph.
        # This is set when enable_side_effects_in_hop=True for HOPs like invoke_subgraph
        # and checkpoint (when skip_fwd_side_effects_in_bwd_under_checkpoint config is True).
        self.allow_side_effects_in_hop = False
        # User code stack at the point where an externally-visible side effect
        # was first detected and allowed (not raised).  None means no side
        # effect; non-None means one occurred.
        self.side_effect_stack: traceback.StackSummary | None = None
        # All sources accessed via VariableBuilder (and cell loads) during
        # this subtracer's trace. Used by invoke_subgraph reuse to collect
        # guards and detect mutations on captured variables.
        self.traced_sources: OrderedSet[Source] = OrderedSet()
        # Scope ID active when this tracer was entered (1 for root, >= 2 for subtracers).
        self.scope_id: int = current_scope_id()
        # Minimum creation scope among sourceless mutable objects read during
        # this subtracer's trace. Strictly less than scope_id means an outer
        # scope capture with no Source to intersect against mutated_sources.
        self.min_sourceless_mutable_read_scope: int | None = None

        self.debug_level: int = parent.debug_level + 1 if parent is not None else 0

        self.node_metadata = NodeMetadataRecorder(
            self.graph,
            parent.node_metadata if parent is not None else None,
            source_target,
        )

        # This is used to create a unique name for the placeholder
        self._used_names: OrderedSet[str] = OrderedSet()
        # Stores the versions of the input tensors at the time they are inserted
        # as placeholders in the graph. This is used to track input mutation.
        self._input_versions_at_beginning: list[int] = []
        if torch.is_inference_mode_enabled():
            raise RuntimeError(
                "Inference mode is supposed to be disabled during compilation. Please open an issue."
            )

        self.tracked_proxyable_vt: OrderedSet[VariableTracker] = OrderedSet()

    def record_proxyable_vt(self, vt: VariableTracker) -> None:
        self.tracked_proxyable_vt.add(vt)

    @bytecode_tracing_timed("create_proxy")
    def create_proxy(
        self,
        kind: str,
        target: Any,
        args: Any,
        kwargs: Any,
        name: str | None = None,
        type_expr: Any | None = None,
        proxy_factory_fn: Callable[[fx.Node], fx.Proxy] | None = None,
    ) -> fx.Proxy:
        # NOTE: [Nested SubgraphTracer and free_variable handling]
        # --------------------------------------------------------
        # Read NOTE [HigherOrderOperator tracing design] first.
        #
        # Let's say we're in the middle of introspecting the body of a possibly
        # nested HigherOrderOperator, and we see a free variable.
        #
        # There are two cases:
        # 1. We see a free variable that is already tracked by Dynamo.
        # 2. We see a free variable that has not been tracked by Dynamo
        #
        # In case 1, we call `maybe_lift_tracked_freevar_to_input` (below)
        # which will lift the freevar to be an input of this subgraph
        # and also recursively lift it to be an input on the parent(s).
        #
        # In case 2, before the call to `create_proxy`, the InstructionTranslator
        # will see the freevar when it gets loaded by Python bytecode.
        # E.g. for Python 3.11 the bytecodes that may do this are LOAD_DEREF or
        # LOAD_GLOBAL.
        # There, the InstructionTranslator asks Dynamo to begin tracking the
        # freevar by building a new Variable.
        # Building a new Variable automatically lifts the freevar to be an
        # input of the root SubgraphTracer.
        #
        # The implications for the code below are:
        # - We will always be in Case 1 when we get to this code.
        # - Any "free variable" we encounter here is guaranteed to already be
        #   bound, that is, it is either a graph input of the root graph, or
        #   some local variable of the root graph or a subgraph.
        # - The additional work we need to do here is *only* that we need to
        #   lift this free variable into inputs (recursively) of each nested
        #   higher-order-op subgraph until we hit the subgraph where the free
        #   variable is bound
        if self.parent is not None:
            flat_args, tree_spec = pytree.tree_flatten((args, kwargs))
            new_flat_args = []
            for arg in flat_args:
                maybe_new_arg = self.maybe_lift_tracked_freevar_to_input(arg)
                new_flat_args.append(maybe_new_arg)

            args, kwargs = pytree.tree_unflatten(new_flat_args, tree_spec)

        rv = super().create_proxy(
            kind,
            target,
            args,
            kwargs,
            name,
            type_expr,
            proxy_factory_fn,  # type: ignore[arg-type]
        )

        self.node_metadata.record(self.output_graph.current_tx, rv.node, kind, target)

        if self.output_graph.track_nodes_for_deduplication:
            self.output_graph.region_tracker.track_node(
                self.output_graph.current_tx, rv.node
            )
        return rv

    def create_node(
        self,
        kind: str,
        target: Target,
        args: Any = None,
        kwargs: Any = None,
        name: str | None = None,
        type_expr: Any | None = None,
    ) -> fx.Node:
        check_pt2_compliant_op(self.output_graph, kind, target, args, kwargs)
        if self.parent is not None:
            flat_args = pytree.arg_tree_leaves(*args, **kwargs)
            for arg in flat_args:
                if not isinstance(arg, torch.fx.Node):
                    continue
                if arg.graph != self.graph:
                    raise AssertionError(
                        "create_node using arg not from this SubgraphTracer"
                    )

        node = super().create_node(kind, target, args, kwargs, name, type_expr)
        node.meta["creation_timestamp"] = self.output_graph.timestamp
        self._used_names.add(node.name)
        return node

    # Note: we did not override erase_node since
    # we call self.graph.erase_node elsewhere
    def remove_node(self, node: fx.Node) -> None:
        if len(node.users) > 0:
            user_graph_nodes: list[torch.fx.Node] = []
            for user in node.users:
                # For the case where user.graph == self.graph, that is a real bug and will raise
                # properly.
                if user.graph != self.graph:
                    # This is a nested graph, which needs to be deleted.
                    # If we do not do this, we will raise on attempting to remove this.
                    # As we only get here during restoration cleanup, this is sound.
                    user_graph_nodes.extend(reversed(list(user.graph.nodes)))
            for other_graph_node in user_graph_nodes:
                other_graph_node.graph.erase_node(other_graph_node)
        self.graph.erase_node(node)
        self.input_name_to_proxy.pop(node.name, None)

    # when before=True, we will insert this input before the most recent
    # inserted proxy.  This is a hack to get around an ordering problem,
    # where we first insert a tensor argument, and then insert bindings
    # for SymInts that may occur in the tensor argument.
    # Remove this if https://github.com/pytorch/pytorch/issues/99007 gets
    # fixed.
    def create_graph_input(
        self,
        name: str,
        type_expr: Any,
        example_value: Any,
        before: bool = False,
        source: Source | None = None,
    ) -> fx.Proxy:
        if isinstance(example_value, torch.Tensor):
            self._input_versions_at_beginning.append(example_value._version)
        log.debug(
            "create_graph_input %s %s %s at debug_level %s before=%s",
            name,
            source.name if source is not None else "(none)",
            example_value,
            self.debug_level,
            before,
        )
        if source is None:
            if self.parent is None:
                raise AssertionError(
                    f"you are required to provide a source for inputs {name} example_val {example_value} on the root tracer"
                )

        # Note [Export inputs must be explicitly passed in]
        # In eager, we are generally OK with adding graph inputs whenever we
        # want, because we take care of writing the bytecode that knows how
        # to source all the inputs.
        #
        # In export, this is bad, because you want a self-contained export
        # object which only depends on the inputs you explicitly passed to it.
        # So we are a bit more strict about what sources can become inputs
        # in export
        if self.is_export and self.parent is None:
            if source is None:
                raise AssertionError(
                    "source must not be None for export root tracer inputs"
                )
            if not is_from_local_source(source, only_allow_input=True):
                self.output_graph.source_to_user_stacks.setdefault(source, []).append(
                    TracingContext.extract_stack()
                )

        # _used_names contains the names of all the nodes in the graph,
        # including intermediates. This ensures that we do not have a name
        # collision.
        name = get_unique_name_wrt(name, self._used_names)
        if self.input_name_to_proxy:
            prev_name = next(reversed(self.input_name_to_proxy))
            node = self.input_name_to_proxy[prev_name].node
            if before:
                ctx = self.graph.inserting_before(node)
            else:
                ctx = self.graph.inserting_after(node)
        else:
            ctx = self.graph.inserting_before(None)
        with ctx:
            proxy = self.create_proxy("placeholder", name, (), {}, type_expr=type_expr)
            set_example_value(proxy.node, example_value)
            if self.input_name_to_proxy and before:
                k, v = self.input_name_to_proxy.popitem()
                self.input_name_to_proxy[name] = proxy
                self.input_name_to_proxy[k] = v
            else:
                self.input_name_to_proxy[name] = proxy

            # For placeholder nodes, `name` is passed as a str to the target,
            # and then torch.fx decides the node.name. So, record the `target`
            # name as well in the _used_names to prevent any collision.
            self._used_names.add(name)

            # NOTE: [Auto lift basic free symbols when create_graph_input]
            # There are two sources of basic symbols:
            #
            # - They can come from inputs, e.g. when an input tensor is specified as dynamic. We handle
            # this case by intercepting at create_graph_input. Whenever we call create_graph_input, we
            # try to also lift the basic symbols in example values as graph input.
            #
            #  1. When create_graph_input for a tensor that has symbolic shapes,
            #     we look for basic symbols in its size and stride, we check if the symbol is bound
            #     in current graph (i.e. bound_symbols), if it's not bound, we'll create a placeholder
            #     for it then recursively check its parent, creates ph if not bound at parent until.
            #     reachting the top-level, where we require a source is attached to the proxy.
            #
            #  2. When create_graph_input for a tensor that contains compound exprs,
            #     for example, if an input to subgraph takes size [s1+s2//8], we'll look for the
            #     the free basic symbols in the sizes and lift all of them following 1.
            #
            #  3. When create_graph_input for a symint. The following invariants hold:
            #     a. if symint's expr is a basic symbol, we only lift it once.
            #     b. if symint's expr is compuned, we lift the expr as a single input. We won't lift The basic symbols
            #       in the compuned expr are NOT lifted. Because if the basic symbols are used inside the subgraph
            #       they will be lifted according to 3.a
            #
            # - They can come from intermediate results:
            # For example, data-dependent operators such as t.item(), t.nonzero(), where basic symbols
            # might be created. For this purpose, we track the basic symbols of intermediate results
            # immediately after they're created at wrap_fx_proxy with track_produced_symints. Notice
            # that for basic symbols that're already tracked by create_graph_input, we won't track it again.
            #
            # Also see NOTE: [Export inputs must be explicitly passed in]
            is_strict_export = self.is_export
            # Use is_exporting() (not is_compiling()) to detect non-strict
            # export. is_compiling() is now also True during regular
            # torch.compile sessions, but only export sets is_exporting().
            is_non_strict_export = torch.compiler.is_exporting()
            if not is_strict_export and not is_non_strict_export:
                if isinstance(example_value, torch.Tensor):
                    lift_basic_symbols(self, example_value, source)
                elif isinstance(example_value, (list, tuple)):
                    for i, e in enumerate(example_value):
                        if not isinstance(e, torch.Tensor):
                            continue

                        e_source = None
                        if source:
                            e_source = GetItemSource(
                                base=source,
                                index=i,
                                index_is_slice=False,
                            )

                        lift_basic_symbols(self, e, e_source)

            # Bound the symbol to ph if example_value is a SymInt with basic symbol.
            if isinstance(example_value, torch.SymInt) and isinstance(
                example_value.node.expr, sympy.Symbol
            ):
                self.bound_symbols[example_value.node.expr] = proxy
            return proxy

    # See NOTE: [Nested SubgraphTracer and free_variable handling] for more details
    def lift_tracked_freevar_to_input(self, proxy: fx.Proxy) -> LazyProxy | fx.Proxy:
        # You're doing something wrong if we are the root SubgraphTracer because
        # Dynamo adds tensors to graph inputs before creating a proxy for them.
        # (A stale cross-tracer cached proxy used to reach this via
        # wrap_symfloat; see the fix in
        # https://github.com/pytorch/pytorch/issues/193194.)
        if self.parent is None:
            raise AssertionError(
                "lift_tracked_freevar_to_input should not be called on root SubgraphTracer"
            )

        example_value = proxy.node.meta["example_value"]

        # To avoid lifting the same symbol twice, we check whether basic symbols has been tracked.
        # For example, the basic symbols may have already been lifted for current subgraph when
        # we automatically lift basic symbols in the sizes/strides of a tensor t.
        # Suppose parent graph calls sz = t.size()[0], it creates
        # a proxy in parent and the subgraph accesses sz via closure. sz's proxy is not tracked
        # in current sub-tracer so we may lift the same symbol twice.
        if (
            isinstance(example_value, torch.SymInt)
            and example_value.node.expr in self.bound_symbols
        ):
            return self.bound_symbols[example_value.node.expr]

        # Proxies are associated with VariableTracker.
        # It is possible that we've already lifted the Proxy to be an input.
        # If that is the case, just return the already lifted Proxy.
        if proxy in self.lifted_freevars:
            return self.lifted_freevars[proxy]

        # We first lift proxy to parent's graph then lift to current graph's input
        # so that when we bind symints of the sizes in current graph, those symints
        # would already be lifted as inputs to parent graph.
        if proxy.tracer != self.parent:
            self.parent.lift_tracked_freevar_to_input(proxy)

        # Wrapper subclasses (e.g. DTensor) from dynamo-disabled regions may not
        # have had track_produced_symints called, causing lift_basic_symbols to
        # hit "Source of 'sN' is None" when lifting inner tensor symbols.
        if (
            isinstance(example_value, torch.Tensor)
            and is_traceable_wrapper_subclass(example_value)
            and proxy.tracer is self.parent
        ):
            self.parent.track_produced_symints(example_value, proxy)

        example_value = proxy.node.meta["example_value"]
        type_expr = (
            type(example_value.real_obj)
            if isinstance(example_value, FakeScriptObject)
            else type(example_value)
        )
        new_proxy = self.create_graph_input(proxy.node.name, type_expr, example_value)
        self.lifted_freevars[proxy] = new_proxy
        return new_proxy

    def maybe_lift_tracked_freevar_to_input(self, arg: Any) -> Any:
        """
        If arg is a free variable, then lift it to be an input.
        Returns the new lifted arg (if arg was a freevar), else the
        original arg.
        """
        if not isinstance(arg, torch.fx.Proxy):
            # Note: arg can be a python built-in slice type e.g.
            # x[:max_seq] is represented as get_item(t, (slice(None, max_seq, None)))
            # we need to also look into the slice variable itself to lift the
            # proxies there.
            if isinstance(arg, slice):
                return slice(
                    *(
                        self.maybe_lift_tracked_freevar_to_input(sub_arg)
                        for sub_arg in (arg.start, arg.stop, arg.step)
                    )
                )
            else:
                return arg
        elif arg.tracer == self:
            return arg
        return self.lift_tracked_freevar_to_input(arg)

    def track_produced_symints(
        self, example_value: Any, e_proxy: LazyProxy | torch.fx.Proxy
    ) -> None:
        tracer = e_proxy.tracer
        if not isinstance(tracer, SubgraphTracer):
            raise AssertionError(f"tracer must be a SubgraphTracer, got {type(tracer)}")
        track_produced_symints(self, tracer, example_value, e_proxy)

    def has_input_mutation(self) -> MutationInfo:
        return find_input_mutation(self.graph, self._input_versions_at_beginning)

    def has_aliased_input_mutation(self) -> MutationInfo:
        return find_aliased_input_mutation(
            self.graph, self._input_versions_at_beginning
        )

    def has_aliasing(self, *, allow_input_input_aliasing: bool = False) -> AliasingInfo:
        return find_aliasing(
            self.graph, allow_input_input_aliasing=allow_input_input_aliasing
        )


# NOTE: [HigherOrderOperator tracing design]
# Ignoring HigherOrderOperators for a moment,
# OutputGraph represents the graph being built by Dynamo that may be compiled
# and executed. It holds a root SubgraphTracer where the FX graph is built.
#
# HigherOrderOperators are operators that take functions as their arguments.
# When Dynamo encounters a HigherOrderOperator, then it attempts to introspect
# the function passed to it (call this the "body function"), capture it into a
# GraphModule, and rewrite the call to the HigherOrderOperator to use the
# GraphModule.
#
# The way we handle the capture of body functions is through having
# (possibly nested) SubgraphTracers, one per body function.
#
# Mechanically, we do the introspection by:
# - Creating a new SubgraphTracer via OutputGraph.subtracer
# - Executing the body function.
# This constructs the graph of the body function in the new SubgraphTracer
# while modifying the state of the OutputGraph. For example:
# - the OutputGraph can receive new GraphArgs (if we discover any new
#   untracked Tensors)
# - side effects from the body function get accumulated into
#   OutputGraph.side_effects
# - guards produced by the body function get accumulated into OutputGraph.guards
#
# The traced function has some special properties that make it easier for us
# to transform later down the line:
# - we lift all free variables to being inputs.
#
# If the introspection fails (due to the existence of graph breaks), then
# we roll back the current OutputGraph state and graph break on the
# HigherOrderOperator.
