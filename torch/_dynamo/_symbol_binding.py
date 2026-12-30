"""
How the symbols in the shapes of a graph's tensors get a node in that graph.

track_produced_symints records where a new symbol can be read from, as a LazyProxy
that only creates the node when the symbol is needed. lift_basic_symbols makes the
symbols of a graph input inputs as well, in the graph itself and in its parents.
"""

from __future__ import annotations

import logging
from typing import Any, TYPE_CHECKING

import sympy

import torch
from torch import fx
from torch.fx.experimental.symbolic_shapes import is_symbolic
from torch.utils._python_dispatch import is_traceable_wrapper_subclass

from .source import AttrSource, TensorProperty, TensorPropertySource
from .utils import set_example_value
from .variables.builder import GraphArg


if TYPE_CHECKING:
    from collections.abc import Callable

    from torch._guards import Source

    from .output_graph import SubgraphTracer

log = logging.getLogger(__name__)


class LazyProxy:
    def __init__(self, tracer: SubgraphTracer, fn: Callable[[], fx.Proxy]) -> None:
        self.tracer = tracer
        self.fn = fn

    def __call__(self) -> fx.Proxy:
        return self.fn()


# See NOTE: [Auto lift basic free symbols when create_graph_input] for overall design
# You MUST call this API every time when creating a proxy in wrap_fx_proxy for a call
# that produced symints or tensors with unbacked symint shapes.
# This function is used to track the symints with its proxies created during
# dynamo tracing so that subgraph knows how to bind a symbol input with parent's proxy.
# LazyProxy are created for tensor shapes that're unbacked so that we don't create proxies
# for symbols that're not going to be used, the LazyProxy will be turned into a proxy
# when it's lifted as input to subgraph.
def track_produced_symints(
    current_tracer: SubgraphTracer,
    tracer: SubgraphTracer,
    example_value: Any,
    e_proxy: LazyProxy | fx.Proxy,
) -> None:
    # When binding the symbols in an example_value, we bind the symbols
    # to the proxy's associated Tracer instead of current tracer.
    # This is because:
    # 1. We may be calling wrap_tensors during speculate_subgraph because
    # the variables are lazily realized. The proxy are top-level phs but
    # current tracer is a subtracer.
    # 2. For autograd.Function, we trace the backward graph with a new tracer
    # whose parent is the forward tracer, but we're using all the proxies created
    # in forward tracer to trace the backward.
    # For example, forward calls save_for_backward for a input tensor t.
    # Backward calls t.tolist(). In this case, all the proxies that backward tracer
    # sees are from parent tracer (i.e. the forward tracer). (e.g. t[0].item())
    # See test_validate_outputs_unbacked for repro on 2.

    def need_bind(s: Any) -> bool:
        return (
            is_symbolic(s)
            and isinstance(s.node.expr, sympy.Symbol)
            and s.node.expr not in current_tracer.bound_symbols
        )

    def bind(s: Any, method: str, op: Any, *op_args: int) -> None:
        log.debug(
            "track_produced_symints %s for %s.%s%s at debug_level %s",
            s,
            e_proxy,
            method,
            list(op_args) or "",
            tracer.debug_level,
        )

        def create_symint_proxy() -> fx.Proxy:
            # We need to insert proxy for creating sym_size/sym_stride/sym_storage right after e_proxy
            if not isinstance(e_proxy, torch.fx.Proxy):
                raise AssertionError(
                    f"e_proxy must be an fx.Proxy, got {type(e_proxy)}"
                )
            with tracer.graph.inserting_after(e_proxy.node):
                proxy = tracer.create_proxy(
                    "call_function", op, (e_proxy, *op_args), {}, type_expr=type(s)
                )
                set_example_value(proxy.node, s)
                return proxy

        track_produced_symints(
            current_tracer, tracer, s, LazyProxy(tracer, create_symint_proxy)
        )

    if isinstance(example_value, torch.Tensor):
        aten = torch.ops.aten
        for i, s in enumerate(example_value.size()):
            if need_bind(s):
                bind(s, "size()", aten.sym_size.int, i)

        storage_offset = example_value.storage_offset()
        if need_bind(storage_offset):
            bind(storage_offset, "storage_offset()", aten.sym_storage_offset)

        if example_value.layout is torch.strided:
            for i, s in enumerate(example_value.stride()):
                if need_bind(s):
                    bind(s, "stride()", aten.sym_stride.int, i)

        elif example_value.layout is torch.sparse_coo:
            track_produced_symints(
                current_tracer, tracer, example_value._indices(), e_proxy
            )
            track_produced_symints(
                current_tracer, tracer, example_value._values(), e_proxy
            )
        elif example_value.layout in {torch.sparse_csr, torch.sparse_bsr}:
            track_produced_symints(
                current_tracer, tracer, example_value.crow_indices(), e_proxy
            )
            track_produced_symints(
                current_tracer, tracer, example_value.col_indices(), e_proxy
            )
        elif example_value.layout in {torch.sparse_csc, torch.sparse_bsc}:
            track_produced_symints(
                current_tracer, tracer, example_value.ccol_indices(), e_proxy
            )
            track_produced_symints(
                current_tracer, tracer, example_value.row_indices(), e_proxy
            )
        if is_traceable_wrapper_subclass(example_value):
            attrs, ctx = example_value.__tensor_flatten__()
            for attr in attrs:
                inner_t = getattr(example_value, attr)
                track_produced_symints(
                    current_tracer, tracer, inner_t, getattr(e_proxy, attr)
                )
    elif isinstance(example_value, torch.SymInt):
        if need_bind(example_value):
            expr = example_value.node.expr
            tracer.bound_symbols[expr] = e_proxy


# See Note [Auto lift basic free symbols when create_graph_input]
def lift_basic_symbols(
    tracer: SubgraphTracer,
    example_value: torch.SymInt | torch.Tensor,
    src: Source | None,
) -> None:
    # The before arg is for inserting symints in the sizes/strides of a tensor
    # before the tensor. This ordering ensures that when we look at the tensor's
    # symbols, they're already lifted/tracked. E.g. this assumption is used
    # in insert_deferred_runtime_asserts.
    def _lift_symbols_in_symint(
        s: int | torch.SymInt,
        source: Source | None,
        before: bool = False,
    ) -> None:
        if not is_symbolic(s):
            return

        if not isinstance(s, torch.SymInt):
            raise AssertionError(f"s must be a SymInt, got {type(s)}")
        to_be_bound = lookup_unbound_symbols(tracer, s)
        if len(to_be_bound) == 0:
            return

        # For subgraph
        if tracer.parent is not None:
            # Recursively lift symbols in symint until top-level.
            lift_basic_symbols(tracer.parent, s, source)
            for s0 in to_be_bound:
                parent_proxy = tracer.parent.bound_symbols[s0]
                example_val = parent_proxy.node.meta["example_value"]  # type: ignore[union-attr]
                if not isinstance(example_val, torch.SymInt):
                    raise AssertionError(
                        f"example_val must be a SymInt, got {type(example_val)}"
                    )
                ph = tracer.create_graph_input(
                    str(s0),
                    type(example_val),
                    example_val,
                    before=before,
                    source=source,
                )
                log.debug(
                    "_lift_symbols_in_symint %s from %s at debug_level %s",
                    s0,
                    source.name if source is not None else "subgraph inputs",
                    tracer.debug_level,
                )
                tracer.lifted_freevars[parent_proxy] = ph  # type: ignore[index]
        # For root_tracer:
        else:
            if len(to_be_bound) != 1:
                raise AssertionError(
                    f"For root tracer, we only expect to bind basic symbols (compound symbols "
                    f"should be cached before) but got unbound symbols {to_be_bound} in {s}"
                )
            if source is None:
                raise AssertionError(
                    f"Source of '{s}' is None when lifting it to input of top-level. If it's an unbacked symbol, "
                    "this could be because it's not tracked with lazy_bind_unbacked_symbols. "
                    f"Otherwise, should provide a source when create_graph_input for `{s}` at root tracer."
                )
            s0 = next(iter(to_be_bound))
            ph = tracer.create_graph_input(
                str(s0),
                type(s),
                s,
                before=before,
                source=source,
            )
            log.debug(
                "_lift_symbols_in_symint %s from %s at debug_level %s",
                s,
                source.name if source is not None else "subgraph inputs",
                tracer.debug_level,
            )
            ph.node.meta["grapharg"] = GraphArg(
                source,
                s,
                pass_arg_as_tensor=False,
                fake_tensor=None,
                is_tensor=False,
            )

    if isinstance(example_value, torch.Tensor):
        for i, s in enumerate(example_value.size()):
            _lift_symbols_in_symint(
                s,
                (
                    TensorPropertySource(src, TensorProperty.SIZE, i)
                    if src is not None
                    else None
                ),
                before=True,
            )
        if example_value.layout is torch.strided:
            for i, s in enumerate(example_value.stride()):
                _lift_symbols_in_symint(
                    s,
                    (
                        TensorPropertySource(src, TensorProperty.STRIDE, i)
                        if src is not None
                        else None
                    ),
                    before=True,
                )
            _lift_symbols_in_symint(
                example_value.storage_offset(),
                (
                    TensorPropertySource(src, TensorProperty.STORAGE_OFFSET)
                    if src is not None
                    else None
                ),
                before=True,
            )
        elif example_value.layout is torch.sparse_coo:
            lift_basic_symbols(tracer, example_value._indices(), src)
            lift_basic_symbols(tracer, example_value._values(), src)
        elif example_value.layout in {torch.sparse_csr, torch.sparse_bsr}:
            lift_basic_symbols(tracer, example_value.crow_indices(), src)
            lift_basic_symbols(tracer, example_value.col_indices(), src)
        elif example_value.layout in {torch.sparse_csc, torch.sparse_bsc}:
            lift_basic_symbols(tracer, example_value.ccol_indices(), src)
            lift_basic_symbols(tracer, example_value.row_indices(), src)
        if is_traceable_wrapper_subclass(example_value):
            attrs, ctx = example_value.__tensor_flatten__()
            for attr in attrs:
                inner_t = getattr(example_value, attr)
                lift_basic_symbols(
                    tracer, inner_t, AttrSource(src, attr) if src is not None else None
                )
    elif isinstance(example_value, torch.SymInt):
        _lift_symbols_in_symint(
            example_value,
            src,
        )


# Lookup the proxy in current tracer for each symbol in expressions of s,
# See Note [Auto lift basic free symbols when create_graph_input]
def lookup_unbound_symbols(
    tracer: SubgraphTracer, s: torch.SymInt
) -> list[sympy.Symbol]:
    free_symbols = s.node.expr.free_symbols
    if len(free_symbols) == 0:
        return []

    to_be_bound = []
    for s0 in free_symbols:
        if s0 not in tracer.bound_symbols:
            to_be_bound.append(s0)
            continue

        proxy = tracer.bound_symbols[s0]
        if isinstance(proxy, LazyProxy):
            proxy = proxy()
            tracer.bound_symbols[s0] = proxy
        if not isinstance(proxy, torch.fx.Proxy) or proxy.tracer is not tracer:
            raise AssertionError(
                f"The proxy of symbol {s0} doesn't belong to current tracer."
            )
    # Sort the symbols so that we can have a deterministic lifting order
    return sorted(to_be_bound, key=lambda s: s.name)
