"""
Graph pass to decompose complex-valued operations into real-valued operations.

This pass runs AFTER functionalization, so the only remaining mutations are `copy_`
nodes into graph inputs, and the only aliasing is outputs that view inputs or other
outputs. It retraces the graph with ComplexTensor dispatch active, which decomposes each
complex op into real-valued sub-ops. The graph signature (input/output count and dtypes)
is preserved: complex inputs get unpacked via aten.real/aten.imag at the top, and complex
outputs get repacked into interleaved complex tensors at the bottom. Inputs that are
mutated or aliased by an output are wrapped in InterleavedComplexTensor instead, which
views the input's storage. Outputs that view another output are rebuilt by replaying
their view ops on the repacked base output.
"""

from __future__ import annotations

import operator
from typing import Any, TYPE_CHECKING

import torch
import torch.fx as fx
import torch.fx.traceback as fx_traceback
import torch.utils._pytree as pytree
from torch import Tensor
from torch._prims_common import is_non_overlapping_and_dense_or_false
from torch._subclasses.complex_tensor import (
    ComplexTensor,
    InterleavedComplexTensor,
    WrapComplexMode,
)
from torch._subclasses.complex_tensor._ops.common import (
    complex_to_real_dtype,
    INDUCTOR_OVERLOADS,
)
from torch._subclasses.fake_tensor import unset_fake_temporarily
from torch.fx.experimental.proxy_tensor import disable_proxy_modes_tracing, make_fx
from torch.fx.experimental.symbolic_shapes import (
    free_unbacked_symbols,
    statically_known_true,
    sym_eq,
)


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from torch._ops import OpOverload


def _can_wrap(value: Any) -> bool:
    return (
        isinstance(value, Tensor)
        and value.dtype.is_complex
        and not isinstance(value, ComplexTensor | InterleavedComplexTensor)
    )


def _maybe_wrap(value: Any, interleaved: bool) -> Any:
    if not _can_wrap(value):
        return value
    if interleaved:
        return InterleavedComplexTensor(value)
    value = torch.resolve_neg(value)
    return ComplexTensor(torch.real(value), torch.imag(value))


def _maybe_unwrap(value: Any) -> Any:
    if isinstance(value, ComplexTensor | InterleavedComplexTensor):
        return value.as_interleaved()
    return value


def _unwrap_output(value: Any, meta: Any) -> Any:
    """
    Unwrap a graph output, restoring the conj/neg bits of `ComplexTensor` outputs, and the
    strides of non-contiguous, non-overlapping and dense ones. The storage offset is not
    restored, and Inductor only matches the stride order.
    """
    if (
        isinstance(value, InterleavedComplexTensor)
        and isinstance(meta, Tensor)
        and not statically_known_true(sym_eq(value.stride(), meta.stride()))
    ):
        # e.g. results of `register_inductor` ops, whose strides follow the interleaved
        # inputs rather than the original graph's.
        value = value.to_complex_tensor()
    if not isinstance(value, ComplexTensor) or not isinstance(meta, Tensor):
        return _maybe_unwrap(value)
    # The storage of a conj/neg view holds the conjugated/negated values, which the view
    # bits then undo.
    re, im = value.re, value.im
    if meta.is_neg():
        re, im = -re, -im
    if meta.is_conj():
        im = -im
    if (
        free_unbacked_symbols(meta)
        or meta.is_contiguous()
        or not is_non_overlapping_and_dense_or_false(meta)
    ):
        # Contiguous outputs skip `copy_strided`: its Inductor lowering fails on symbolic
        # strides such as `2*Max(1, s0)`.
        out = torch.complex(torch.resolve_neg(re), torch.resolve_neg(im))
    else:
        real = torch.stack([re, im], dim=-1)
        real = torch.ops.prims.copy_strided(real, [2 * s for s in meta.stride()] + [1])
        out = torch.view_as_complex(real)
    if meta.is_neg():
        out = torch.ops.aten._neg_view(out)
    if meta.is_conj():
        out = torch.ops.aten._conj(out)
    if out._is_view():
        # Hide the alias of the temporary, so the output is not an autograd view.
        out = torch.ops.aten._unsafe_view(out, out.shape)
    return out


def _is_view(node: Any) -> bool:
    return (
        isinstance(node, fx.Node)
        and isinstance(node.target, torch._ops.OpOverload)
        and node.target.is_view
    )


def _viewed_node(node: Any) -> Any:
    """The node that `node` is a view of, or `None`. Sees through `getitem` of e.g. `split`."""
    if isinstance(node, fx.Node) and node.target is operator.getitem:
        node = node.args[0]
    return node.args[0] if _is_view(node) else None


def _view_base(node: Any) -> Any:
    while (viewed := _viewed_node(node)) is not None:
        node = viewed
    return node


def _needs_interleaved(gm: fx.GraphModule) -> list[bool]:
    """
    For each graph input, whether it must stay an `InterleavedComplexTensor`.

    That is required for inputs mutated in the graph (the `copy_` must reach the caller's
    storage) and for inputs aliased by an output. `ComplexTensor` copies its input,
    so it is used for all other inputs.
    """
    keep = set()
    for n in gm.graph.nodes:
        if (
            isinstance(n.target, torch._ops.OpOverload)
            and n.target.overloadpacket == torch.ops.aten.copy_
        ):
            keep.add(_view_base(n.args[0]))
    for out in pytree.tree_leaves(gm.graph.output_node().args[0]):
        keep.add(_view_base(out))
    return [p in keep for p in gm.graph.find_nodes(op="placeholder")]


def _output_view_bases(
    out_nodes: list[Any], out_metas: list[Any]
) -> dict[int, tuple[int, list[fx.Node]]]:
    """
    Map each output that views (or duplicates) a complex output to the outermost such
    output, and the view nodes leading from it, outermost first.

    Each `ComplexTensor` output is materialized separately, so views between outputs must be
    rebuilt from the base output to keep sharing its storage. Aliases of graph inputs are
    regenerated by AOTAutograd and are skipped here. The pass only sees the forward graph,
    so it rebuilds these views even when AOTAutograd would regenerate them too.
    """
    out_index: dict[Any, int] = {}
    for i, n in enumerate(out_nodes):
        if isinstance(n, fx.Node) and n.op != "placeholder":
            out_index.setdefault(n, i)
    bases: dict[int, tuple[int, list[fx.Node]]] = {}
    for i, n in enumerate(out_nodes):
        first = out_index.get(n, i)
        if first != i:
            if isinstance(out_metas[i], Tensor) and out_metas[i].dtype.is_complex:
                bases[i] = (first, [])
            continue
        base, base_depth = None, 0
        chain: list[fx.Node] = []
        node = n
        while (viewed := _viewed_node(node)) is not None:
            chain.append(node)
            if node.target is operator.getitem:
                chain.append(node.args[0])
            node = viewed
            if node in out_index:
                base, base_depth = out_index[node], len(chain)
        chain = chain[:base_depth][::-1]
        base_meta = out_metas[base] if base is not None else None
        if (
            base is not None
            and getattr(node, "op", None) != "placeholder"
            and isinstance(out_metas[i], Tensor)
            and isinstance(base_meta, Tensor)
            and base_meta.dtype.is_complex
            # `as_strided` may reach past the extent of the materialized base.
            and all(c.target is not torch.ops.aten.as_strided.default for c in chain)
        ):
            bases[i] = (base, chain)
    return bases


def _replay_views(
    base_node: fx.Node, base: Tensor, chain: list[fx.Node], env: dict[fx.Node, Any]
) -> Tensor:
    """Replay the view nodes in `chain` on `base`, the unwrapped value of `base_node`."""
    vals: dict[fx.Node, Any] = {base_node: base}

    def arg(a: Any) -> Any:
        if not isinstance(a, fx.Node):
            return a
        return vals[a] if a in vals else _maybe_unwrap(env[a])

    for node in chain:
        args, kwargs = pytree.tree_map(arg, (node.args, node.kwargs))
        vals[node] = node.target(*args, **kwargs)  # pyrefly: ignore [not-callable]
    return vals[chain[-1]] if chain else base


def _has_complex(gm: fx.GraphModule, flat_args: list[Any]) -> bool:
    for arg in flat_args:
        if _can_wrap(arg):
            return True
    for node in gm.graph.nodes:
        if node.op == "call_function":
            val = node.meta.get("val")
            if _can_wrap(val):
                return True
    return False


class _ComplexInterpreter(fx.Interpreter):
    def __init__(self, gm: fx.GraphModule, raw_inputs: dict[int, Tensor]) -> None:
        # Keep all values, so views of outputs can be replayed with their original args.
        super().__init__(gm, garbage_collect_values=False)
        # Maps id() of each wrapped InterleavedComplexTensor input to the unwrapped input.
        self.raw_inputs = raw_inputs
        self.current_node: fx.Node | None = None

    def run_node(self, n: fx.Node) -> Any:
        self.current_node = n
        return super().run_node(n)

    def call_function(self, target: Any, args: Any, kwargs: Any) -> Any:
        if (
            isinstance(target, torch._ops.OpOverload)
            and target.overloadpacket == torch.ops.aten.copy_
            and id(args[0]) in self.raw_inputs
        ):
            # Inductor only applies input mutations that `copy_` into the graph input
            # itself; InterleavedComplexTensor would write into a view of it instead.
            raw = self.raw_inputs[id(args[0])]
            raw.copy_(_maybe_unwrap(args[1]), *args[2:], **kwargs)
            return args[0]
        if (
            isinstance(target, torch._ops.OpOverload)
            and args
            and isinstance(args[0], complex)
            and not pytree.tree_any(lambda a: isinstance(a, Tensor), (args, kwargs))
        ):
            # Ops on complex literals, e.g. the backward's `_conj((2+1j))`: fake tensors
            # drop the conj bit of the result, so trace the resolved value instead.
            with disable_proxy_modes_tracing(), unset_fake_temporarily():
                out = target(*args, **kwargs)
                is_conj = isinstance(out, Tensor) and out.ndim == 0 and out.is_conj()
                value = out.resolve_conj().item() if is_conj else None
            if value is not None:
                kw = {"dtype": complex_to_real_dtype(out.dtype), "device": out.device}
                scalar_tensor = torch.ops.aten.scalar_tensor.default
                return ComplexTensor(
                    scalar_tensor(value.real, **kw), scalar_tensor(value.imag, **kw)
                )
        if target is torch.ops.aten.view.dtype and isinstance(args[0], ComplexTensor):
            # `ComplexTensor` can't be viewed as another dtype, but the graph is functional,
            # so viewing an interleaved copy is equivalent.
            args = (InterleavedComplexTensor(args[0].as_interleaved()), *args[1:])
        if target in INDUCTOR_OVERLOADS and (node := self.current_node) is not None:
            # These run on interleaved inputs, and their output layout may depend on the
            # input layout and conj bit, so match those to the original graph's.
            args, kwargs = pytree.tree_map(
                lambda a, n: InterleavedComplexTensor(
                    _unwrap_output(a, n.meta.get("val"))
                )
                if isinstance(a, ComplexTensor) and isinstance(n, fx.Node)
                else a,
                (args, kwargs),
                (node.args, node.kwargs),
            )
        if isinstance(target, torch._ops.HigherOrderOperator):
            # HOP subgraphs are not decomposed; run them on plain complex tensors.
            args, kwargs = pytree.tree_map(_maybe_unwrap, (args, kwargs))
            return super().call_function(target, args, kwargs)
        with WrapComplexMode():
            return super().call_function(target, args, kwargs)


def decompose_complex_in_graph(
    gm: fx.GraphModule,
    flat_args: list[Any],
    decompositions: Mapping[OpOverload, Callable[..., Any]] | None = None,
) -> fx.GraphModule:
    if not _has_complex(gm, flat_args):
        return gm

    interleaved = _needs_interleaved(gm)
    out_nodes, out_spec = pytree.tree_flatten(gm.graph.output_node().args[0])
    out_metas = [
        n.meta.get("val") if isinstance(n, fx.Node) else None for n in out_nodes
    ]
    view_bases = _output_view_bases(out_nodes, out_metas)

    def wrapper(*args: Any) -> Any:
        wrapped = tuple(
            _maybe_wrap(a, i) for a, i in zip(args, interleaved, strict=True)
        )
        raw_inputs = {
            id(w): a
            for w, a in zip(wrapped, args, strict=True)
            if isinstance(w, InterleavedComplexTensor)
        }
        interp = _ComplexInterpreter(gm, raw_inputs)
        flat_result = pytree.tree_leaves(interp.run(*wrapped))
        outs: list[Any] = [
            None if i in view_bases else _unwrap_output(v, m)
            for i, (v, m) in enumerate(zip(flat_result, out_metas, strict=True))
        ]
        for i, (j, chain) in view_bases.items():
            outs[i] = _replay_views(out_nodes[j], outs[j], chain, interp.env)
        return pytree.tree_unflatten(outs, out_spec)

    with fx_traceback.preserve_node_meta():
        out = make_fx(wrapper, decomposition_table=decompositions)(*flat_args)
    # Inductor classifies backward inputs by placeholder name, e.g. `tangents_*`.
    # Free those names first, since `_rename` uniquifies names that are already taken.
    names = {n.name for n in gm.graph.find_nodes(op="placeholder")}
    for n in out.graph.nodes:
        if n.name in names:
            n._rename(f"{n.name}_retraced")
    out.graph._graph_namespace._used_names -= names
    for old, new in zip(
        gm.graph.find_nodes(op="placeholder"),
        out.graph.find_nodes(op="placeholder"),
        strict=True,
    ):
        new.target = old.target
        new._rename(old.name)
        new.meta = {**old.meta, **new.meta}
    # Tracing subclass construction records unused metadata queries (e.g. `aten.is_pinned`)
    # that Inductor has no lowering for.
    out.graph.eliminate_dead_code()
    out.recompile()
    return out
