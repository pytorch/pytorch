# mypy: allow-untyped-defs
"""
Avoid host syncs from data-dependent-size ops whose output size the graph already knows.

* ``repeat_interleave(repeats)`` without ``output_size``: if the ShapeEnv has already
  replaced the unbacked output size by a backed expression (e.g. because a later
  ``y[mask]`` requires ``y.numel() == mask.numel()``), pass it as ``output_size``.
  The kernels still check ``repeats`` against ``output_size``.
* ``index_put(dst, [a[mask]], v, accumulate=True)`` on a GPU, with ``dst`` and
  ``mask`` 1-D, ``a`` an integer index and ``v`` a scalar fill or ``b[mask]``:
  accumulate ``where(mask, v, 0)`` at ``where(mask, a, arange(N) % dst.numel())``, so
  the ``nonzero`` behind ``a[mask]`` is not needed. Masked-out rows add ``+0`` at
  spread-out positions (not all at index 0, which would serialize the atomics), so
  this is limited to destinations that cannot hold ``-0.0``.
"""

import math

import torch
from torch._inductor.virtualized import V
from torch.fx.experimental.symbolic_shapes import (
    free_unbacked_symbols,
    statically_known_true,
)
from torch.utils._ordered_set import OrderedSet


aten = torch.ops.aten


def _call(graph, target, args, kwargs=None):
    """Insert a call and fill in meta["val"], which later post-grad passes read."""
    kwargs = kwargs or {}
    node = graph.call_function(target, args, kwargs)
    fake_args, fake_kwargs = torch.fx.map_arg((args, kwargs), lambda a: a.meta["val"])
    with V.fake_mode:
        node.meta["val"] = target(*fake_args, **fake_kwargs)
    return node


def _is_1d_bool_mask_index(n):
    if getattr(n, "target", None) is not aten.index.Tensor:
        return False
    src, indices = n.args
    if len(indices) != 1 or getattr(indices[0], "meta", None) is None:
        return False
    src, mask = src.meta.get("val"), indices[0].meta.get("val")
    return (
        isinstance(src, torch.Tensor)
        and isinstance(mask, torch.Tensor)
        and mask.dtype == torch.bool
        and src.dim() == 1
        and mask.dim() == 1
    )


def _size_arg(graph, t):
    """``t.shape[0]`` as an int, or as a graph value if it is symbolic."""
    size = t.meta["val"].shape[0]
    if isinstance(size, torch.SymInt):
        return _call(graph, aten.sym_size.int, (t, 0))
    return size


def _size_node(graph, expr):
    """An int or a graph value equal to the backed expression ``expr``, if one exists."""
    if expr.is_Integer:
        return int(expr)
    for p in graph.find_nodes(op="placeholder"):
        val = p.meta.get("val")
        if isinstance(val, torch.SymInt) and val.node.expr == expr:
            return p
        if isinstance(val, torch.Tensor):
            for d, s in enumerate(val.shape):
                if isinstance(s, torch.SymInt) and s.node.expr == expr:
                    with graph.inserting_after(p):
                        node = graph.call_function(aten.sym_size.int, (p, d))
                        node.meta["val"] = s
                        return node
    return None


def _rewrite_repeat_interleave(graph, n):
    if len(n.args) != 1 or n.kwargs.get("output_size") is not None:
        return False
    size = n.meta["val"].shape[0]
    if not isinstance(size, torch.SymInt):
        return False
    shape_env = size.node.shape_env
    if shape_env is None:
        return False
    expr = shape_env.replace(size.node.expr)
    if free_unbacked_symbols(expr):
        return False
    size_arg = _size_node(graph, expr)
    if size_arg is None:
        return False
    n.kwargs = {**n.kwargs, "output_size": size_arg}
    # The output size is no longer data-dependent, so this node stops binding it.
    n.meta.pop("unbacked_bindings", None)
    return True


def _rewrite_masked_index_put(graph, n, orphans):
    if len(n.args) < 4 or n.args[3] is not True:
        return False
    dst, indices, values = n.args[0], n.args[1], n.args[2]
    if len(indices) != 1 or not _is_1d_bool_mask_index(indices[0]):
        return False
    a, mask = indices[0].args[0], indices[0].args[1][0]
    # A bool or byte ``a`` would itself be a mask, not an index.
    if a.meta["val"].dtype not in (torch.int32, torch.int64):
        return False
    dst_val = dst.meta["val"]
    # Masked-out rows accumulate +0 somewhere in dst, so dst must not be empty.
    if (
        dst_val.device.type == "cpu"
        or dst_val.dim() != 1
        or not statically_known_true(dst_val.shape[0] > 0)
    ):
        return False
    if dst_val.dtype.is_floating_point or dst_val.dtype.is_complex:
        fill = dst.args[1] if dst.target is aten.full.default else None
        if not isinstance(fill, (int, float)) or math.copysign(1.0, fill) < 0 or fill:
            return False
    length = None
    if values.target is aten.full.default and len(values.args[0]) == 1:
        length = values.args[0][0]
        if isinstance(length, torch.fx.Node):
            length = length.meta["val"]
    count = indices[0].meta["val"].shape[0]
    if length is not None and (
        statically_known_true(length == 1) or statically_known_true(length == count)
    ):
        kept = None
    elif _is_1d_bool_mask_index(values) and values.args[1][0] is mask:
        kept = values.args[0]
    else:
        return False
    devices = OrderedSet(
        x.meta["val"].device for x in (dst, a, mask, kept) if x is not None
    )
    if len(devices) != 1:
        return False
    dtype = values.meta["val"].dtype
    with graph.inserting_before(n):
        if kept is None:
            kept = _call(
                graph,
                aten.scalar_tensor.default,
                (values.args[1],),
                {"dtype": dtype, "device": dst_val.device},
            )
        zero = _call(
            graph,
            aten.scalar_tensor.default,
            (0,),
            {"dtype": dtype, "device": dst_val.device},
        )
        rows = _call(
            graph,
            torch.ops.prims.iota.default,
            (_size_arg(graph, mask),),
            {
                "start": 0,
                "step": 1,
                "dtype": a.meta["val"].dtype,
                "device": dst_val.device,
                "requires_grad": False,
            },
        )
        spread = _call(graph, aten.remainder.Scalar, (rows, _size_arg(graph, dst)))
        new_values = _call(graph, aten.where.self, (mask, kept, zero))
        new_index = _call(graph, aten.where.self, (mask, a, spread))
    n.args = (dst, [new_index], new_values, True, *n.args[4:])
    orphans.add(indices[0])
    if values.target is aten.index.Tensor:
        orphans.add(values)
    return True


def _drop_range_asserts(graph, index):
    """If ``index`` (a[mask]) now only feeds the auto-generated ``0 <= u <= mask.numel()``
    asserts on its unbacked size, drop them so the index and its nonzero are DCE'd.
    Any other use (including a user's torch._check) keeps everything in place."""
    numel = index.args[1][0].meta["val"].shape[0]
    asserts = []
    for size in index.users:
        if size.target is not aten.sym_size.int:
            return
        for cmp in size.users:
            args = cmp.args if cmp.op == "call_function" else ()
            if len(args) != 2 or args[0] is not size:
                return
            other = args[1]
            other = other.meta["val"] if isinstance(other, torch.fx.Node) else other
            if not (
                (cmp.target.__name__ == "ge" and other == 0)
                or (
                    cmp.target.__name__ == "le"
                    and statically_known_true(other == numel)
                )
            ):
                return
            if any(u.target is not aten._assert_scalar.default for u in cmp.users):
                return
            asserts.extend(cmp.users)
    for a in asserts:
        graph.erase_node(a)


def avoid_data_dependent_size_syncs(graph):
    changed = False
    orphans = OrderedSet()
    for n in list(graph.nodes):
        if n.op != "call_function":
            continue
        if n.target is aten.repeat_interleave.Tensor:
            changed |= _rewrite_repeat_interleave(graph, n)
        elif n.target is aten.index_put.default:
            changed |= _rewrite_masked_index_put(graph, n, orphans)
    if not changed:
        return
    graph.eliminate_dead_code()
    for index in orphans:
        if not index._erased:
            _drop_range_asserts(graph, index)
    graph.eliminate_dead_code()
    graph.lint()
