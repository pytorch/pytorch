"""
Rewrite token-axis linears into a bmm with a broadcast weight.

A linear over the token axis N of x[B, N, D] traces to a transpose copy of x and a 2D GEMM:

    t = clone(permute(x, [0, 2, 1]))         # [B, D, N]
    y = mm(reshape(t, [B * D, N]), w)        # w: [N, M]; addmm adds bias[M]; pad_mm may pad K
    out = reshape(y, [B, D, M])

and the model then transposes `out` back. nn.Linear on x.transpose(1, 2) produces exactly this when
the weight requires grad, even under no_grad, because matmul folds the batch into the rows (one big
mm) instead of using a bmm. We compute the same values without the copy of x:

    out = permute(baddbmm(bias[:, None], w.T.expand(B, M, N), x), [0, 2, 1])

The transpose back of `out` is now the contiguous bmm result, so copies of it that only feed GEMMs
through views are dropped as well (e.g. the copy feeding a following feature linear).

Both steps change the strides seen by downstream nodes, which can turn a view into a copy or reach an
op that depends on strides. So each change first re-propagates fake tensors through the nodes it
affects, and is skipped if that fails, adds a shape guard, changes a shape, or reaches a non-aten op,
a mutating or data-dependent op, an op that reads storage directly (as_strided) or a graph output.
"""

import contextlib
import heapq
import operator
from dataclasses import dataclass
from typing import Any

import torch
from torch._dynamo.utils import counters
from torch.fx.experimental.symbolic_shapes import statically_known_true, sym_eq
from torch.utils._ordered_set import OrderedSet

from ..fx_utils import get_storage
from ..pattern_matcher import (
    CallFunction,
    KeywordArg,
    Match,
    MULTIPLE,
    PatternMatcherPass,
    register_graph_pattern,
)


aten = torch.ops.aten
prims = torch.ops.prims

TOKEN_LINEAR_PASS = PatternMatcherPass(pass_name="token_linear_bmm_rewrite")

# Measured on CUDA only (H100, GH200; ROCm is off by default through the config). MTIA, XPU and MPS
# also count as GPUs (is_gpu), but their batched GEMM with a stride-0 weight is unmeasured.
_DEVICE_TYPE = "cuda"

# GEMM kernels tile each batch's [M, D] output in 64-128 wide blocks, so for small D the B per-batch
# GEMMs waste most of their tensor-core work, which the one [B * D, N] x [N, M] mm does not. Below this
# that costs more than the copy saves (H100 region sweep: D = 8 and 16 regress, 32 wins).
MIN_TOKEN_LINEAR_D = 32

_VIEWS = OrderedSet(
    [aten.reshape.default, aten.view.default, aten._unsafe_view.default]
)
_GEMMS = OrderedSet(
    [aten.mm.default, aten.addmm.default, aten.bmm.default, aten.baddbmm.default]
)
_GEMM_OPERAND_VIEWS = _VIEWS | OrderedSet(
    [aten.slice.Tensor, aten.squeeze.dim, aten.unsqueeze.default, aten.expand.default]
)
# These read their input's storage with explicit strides, so their values depend on its layout
_READS_STORAGE = OrderedSet(
    [
        aten.as_strided.default,
        aten.as_strided_.default,
        aten.as_strided_scatter.default,
        aten._reshape_alias.default,
        prims.as_strided.default,
    ]
)


@dataclass
class _Site:
    gemm: torch.fx.Node
    out: torch.fx.Node  # reshape(gemm, [B, D, M]), or the bias add after it
    weight: torch.fx.Node  # [N, M], or [N + pad, M] if K is padded
    bias: torch.fx.Node | None


def _val(n: torch.fx.Node) -> Any:
    return n.meta.get("val")


def _shape(n: Any) -> list[Any] | None:
    v = _val(n) if isinstance(n, torch.fx.Node) else None
    return list(v.shape) if isinstance(v, torch.Tensor) else None


def _eq(a: Any, b: Any) -> bool:
    """a == b for shapes/strides, without guarding on symbolic sizes."""
    return a is not None and len(a) == len(b) and statically_known_true(sym_eq(a, b))


def _no_new_guards(t: torch.Tensor) -> contextlib.AbstractContextManager[None]:
    """Raise instead of adding a guard: a rewrite must not specialize a dynamic batch."""
    env = getattr(getattr(t, "fake_mode", None), "shape_env", None)
    return contextlib.nullcontext() if env is None else env.error_on_new_guards()


def _gemm_mats(gemm: torch.fx.Node) -> tuple[Any, ...]:
    if gemm.target in (aten.addmm.default, aten.baddbmm.default):
        return gemm.args[1:3]
    return gemm.args[:2]


def _is_k_pad(n: torch.fx.Node) -> bool:
    """constant_pad_nd(x, [0, p] or [0, p, 0, 0], 0) with p >= 0: pad_mm padding K of a 2D x."""
    if n.target is not aten.constant_pad_nd.default:
        return False
    value = n.args[2] if len(n.args) > 2 else n.kwargs.get("value", 0)
    pad = list(n.args[1])
    return (
        value == 0
        and pad[0] == 0
        and isinstance(pad[1], int)
        and pad[1] >= 0
        and pad[2:] in ([], [0, 0])
    )


def _transposes_back(n: torch.fx.Node) -> bool:
    """Every use of n [B, D, M] swaps D and M back, possibly after slicing B or M."""
    for u in n.users:
        if u.target is aten.sym_size.int:  # reads a size, which the rewrite keeps
            continue
        if u.target is aten.permute.default and list(u.args[1]) == [0, 2, 1]:
            continue
        dim = u.args[1] if len(u.args) > 1 else u.kwargs.get("dim", 0)
        if u.target is aten.slice.Tensor and dim in (0, 2, -1) and _transposes_back(u):
            continue
        return False
    return True


def _match_site(
    gemm: torch.fx.Node, act: torch.fx.Node, B: Any, N: int, D: int
) -> _Site | None:
    if gemm.target not in (aten.mm.default, aten.addmm.default):
        return None
    if _gemm_mats(gemm)[0] is not act or gemm.kwargs or len(gemm.users) != 1:
        return None
    is_addmm = gemm.target is aten.addmm.default
    bias, w = (gemm.args[0], gemm.args[2]) if is_addmm else (None, gemm.args[1])
    w_shape, dtype = _shape(w), _val(act).dtype
    if w_shape is None or len(w_shape) != 2 or w is act or _val(w).dtype != dtype:
        return None
    M = w_shape[1]
    out = next(iter(gemm.users))
    if out.target not in _VIEWS or not _eq(_shape(out), [B, D, M]):
        return None
    add = next(iter(out.users)) if len(out.users) == 1 else None
    if (
        bias is None
        and add is not None
        and add.target is aten.add.Tensor
        and add.args[0] is out
    ):
        # nn.Linear on a non-contiguous 3D input adds the bias after the reshape
        bias, out = add.args[1], add
    if bias is not None and (
        _shape(bias) not in ([M], [1, M], [1, 1, M]) or _val(bias).dtype != dtype
    ):
        return None
    # baddbmm first writes the broadcast bias into its [B, M, D] output and reads it back, which
    # costs more than the [B, N, D] copy it saves when M > N
    if bias is not None and M > N:
        return None
    if len(out.args) != 2 or out.kwargs or not _transposes_back(out):
        return None
    return _Site(gemm, out, w, bias)


def _match_sites(clone: torch.fx.Node, x: torch.fx.Node) -> list[_Site]:
    """The token linears reading clone; empty unless every use of the copy is one."""
    x_val = _val(x)
    if not isinstance(x_val, torch.Tensor) or x_val.dim() != 3:
        return []
    B, N, D = x_val.shape
    # B may be symbolic (production exports a dynamic batch); N and D pick the GEMM shapes.
    if (
        x_val.device.type != _DEVICE_TYPE
        or not x_val.is_floating_point()
        or not isinstance(N, int)
        or not isinstance(D, int)
        or D < MIN_TOKEN_LINEAR_D
    ):
        return []
    sites = []
    for view in clone.users:
        if view.target not in _VIEWS or not _eq(_shape(view), [B * D, N]):
            return []
        for user in view.users:
            act, gemms = view, [user]
            if _is_k_pad(user):  # zero columns times the extra weight rows
                act, gemms = user, list(user.users)
            for gemm in gemms:
                site = _match_site(gemm, act, B, N, D)
                if site is None:
                    return []
                sites.append(site)
    return sites


def _same_shape(a: Any, b: Any) -> bool:
    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        return a.dtype == b.dtype and _eq(a.shape, b.shape)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(map(_same_shape, a, b))
    return _same_layout(a, b)


def _same_layout(a: Any, b: Any) -> bool:
    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        return (
            a.dtype == b.dtype
            and _eq(a.shape, b.shape)
            and _eq(a.stride(), b.stride())
            and statically_known_true(a.storage_offset() == b.storage_offset())
        )
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(map(_same_layout, a, b))
    return type(a) is type(b) and a == b


def _propagate(seeds: dict[torch.fx.Node, Any]) -> dict[torch.fx.Node, Any] | None:
    """
    Fake-tensor propagation from nodes given new values, without changing the graph. Returns the new
    value of every node whose strides change, or None if an op fails, a shape changes, or a changed
    layout reaches a non-aten op, a mutating or data-dependent op, an op that reads storage directly,
    or a graph output.
    """
    vals = dict(seeds)
    done = OrderedSet(seeds)
    work = [u for n in seeds for u in n.users]
    heapq.heapify(work)
    while work:
        n = heapq.heappop(work)
        if n in done:
            continue
        done.add(n)
        if n.op == "output":
            # Inductor would write the output in its original layout, i.e. move the transpose
            # into the output kernel instead of removing it
            if any(a in vals for a in n.all_input_nodes):
                return None
            continue
        layout_agnostic = n.op == "call_function" and (
            n.target is operator.getitem
            or (
                isinstance(n.target, torch._ops.OpOverload)
                and n.target.namespace in ("aten", "prims")
                and n.target not in _READS_STORAGE
            )
        )
        if not layout_agnostic or "val" not in n.meta:
            return None
        if isinstance(n.target, torch._ops.OpOverload) and (
            # would mutate a value that is committed later
            n.target._schema.is_mutable
            # would allocate fresh unbacked symbols that meta["unbacked_bindings"] doesn't name
            or n.meta.get("unbacked_bindings")
            or torch.Tag.dynamic_output_shape in n.target.tags
            or torch.Tag.data_dependent_output in n.target.tags
        ):
            return None
        args, kwargs = torch.fx.map_arg(
            (n.args, n.kwargs), lambda a: vals[a] if a in vals else _val(a)
        )
        try:
            val = n.target(*args, **kwargs)  # pyrefly: ignore[not-callable]
        except Exception:
            return None
        if not _same_layout(val, _val(n)):
            if not _same_shape(val, _val(n)):
                return None
            vals[n] = val
            for u in n.users:
                heapq.heappush(work, u)
    return vals


def _commit(vals: dict[torch.fx.Node, Any]) -> None:
    for n, v in vals.items():
        if not n._erased:
            n.meta["val"] = v


def _erase_dead(nodes: list[torch.fx.Node]) -> None:
    for n in nodes:
        if n.op == "call_function" and not n._erased and not n.users:
            n.graph.erase_node(n)


def _gemm_operands(
    n: torch.fx.Node, views: list[torch.fx.Node], operands: list[torch.fx.Node]
) -> bool:
    """Collect the views and GEMM operands n reaches; False if n has any other use."""
    for u in n.users:
        if u.target is aten.sym_size.int:
            continue
        if u.target in _GEMMS and n in _gemm_mats(u) and n not in u.args[:-2]:
            operands.append(n)
        elif u.target in _GEMM_OPERAND_VIEWS:
            views.append(u)
            if not _gemm_operands(u, views, operands):
                return False
        else:
            return False
    return True


def _cublas_layout(t: torch.Tensor) -> bool:
    """A GEMM operand cuBLAS reads in place: unit stride in one of the last two dims."""
    (rows, cols), (row_stride, col_stride) = t.shape[-2:], t.stride()[-2:]
    known = statically_known_true
    return (known(col_stride == 1) and known(row_stride >= torch.sym_max(1, cols))) or (
        known(row_stride == 1) and known(col_stride >= torch.sym_max(1, rows))
    )


def _try_remove_copy(clone: torch.fx.Node) -> bool:
    """Drop a copy that only feeds GEMMs through views, if those stay views of its input."""
    src = clone.args[0]
    views: list[torch.fx.Node] = []
    operands: list[torch.fx.Node] = []
    if not isinstance(src, torch.fx.Node) or not _gemm_operands(clone, views, operands):
        return False
    vals = {clone: _val(src)}
    storage = get_storage(_val(src))
    for n in sorted(OrderedSet(views)):
        args, kwargs = torch.fx.map_arg(
            (n.args, n.kwargs), lambda a: vals[a] if a in vals else _val(a)
        )
        try:
            with _no_new_guards(_val(src)):
                vals[n] = n.target(*args, **kwargs)  # pyrefly: ignore[not-callable]
        except Exception:
            return False
        if get_storage(vals[n]) != storage:
            return False
    if not all(_cublas_layout(vals[op]) for op in operands):
        return False
    del vals[clone]
    clone.replace_all_uses_with(src)
    clone.graph.erase_node(clone)
    _commit(vals)
    return True


def _has_sites(match: Match) -> bool:
    # Most transpose copies are not token linears; keep them out of the pattern_matcher counters.
    return bool(_match_sites(match.output_node(), match.kwargs["x"]))


@register_graph_pattern(
    CallFunction(
        aten.clone.default,
        CallFunction(aten.permute.default, KeywordArg("x"), [0, 2, 1], _users=MULTIPLE),
        memory_format=KeywordArg("memory_format"),
    ),
    # pyrefly: ignore [bad-argument-type]
    pass_dict=TOKEN_LINEAR_PASS,
    extra_check=_has_sites,
)
def token_linear_to_bmm(match: Match, x: torch.fx.Node, memory_format: Any) -> None:
    clone = match.output_node()
    sites = _match_sites(clone, x)
    graph = clone.graph
    x_val = _val(x)
    B, N, _ = x_val.shape
    new_nodes: list[torch.fx.Node] = []

    def call(target: Any, *args: Any) -> torch.fx.Node:
        node = graph.call_function(target, args)
        new_nodes.append(node)
        node.meta["val"] = target(*torch.fx.map_arg(args, _val))
        return node

    outs = []
    vals = None
    try:
        with _no_new_guards(x_val):
            batch: Any = B
            if isinstance(B, torch.SymInt):
                # graph args carry symbolic sizes as sym_size nodes
                with graph.inserting_after(x):
                    batch = call(aten.sym_size.int, x, 0)
            for site in sites:
                # site.out comes after x, the weight and the bias in every form; the bias of a later
                # add can be defined after the gemm
                with graph.inserting_before(site.out):
                    w = site.weight
                    if _val(w).shape[0] != N:
                        # slice rather than unpad: the padded weight has an aligned row stride
                        w = call(aten.slice.Tensor, w, 0, 0, N)
                    M = _val(w).shape[1]
                    w = call(aten.permute.default, w, [1, 0])
                    w = call(aten.expand.default, w, [batch, M, N])
                    if site.bias is None:
                        y = call(aten.bmm.default, w, x)
                    else:
                        # baddbmm adds the bias before rounding to the output dtype, like addmm
                        bias = call(aten.reshape.default, site.bias, [M, 1])
                        y = call(aten.baddbmm.default, bias, w, x)
                    outs.append(call(aten.permute.default, y, [0, 2, 1]))
            vals = _propagate({site.out: _val(out) for site, out in zip(sites, outs)})
    except (
        Exception
    ):  # a meta function rejects the new nodes, or they would add a guard
        vals = None
    if vals is None:
        for n in reversed(new_nodes):
            graph.erase_node(n)
        return

    copies = OrderedSet(
        u for n in vals for u in n.users if u.target is aten.clone.default
    )
    maybe_dead = []
    for site, out in zip(sites, outs):
        act = _gemm_mats(site.gemm)[0]
        site.out.replace_all_uses_with(out)
        maybe_dead += [site.out, *site.gemm.users, site.gemm, act, act.args[0]]
    _erase_dead([*maybe_dead, clone, clone.args[0]])
    _commit(vals)
    counters["inductor"]["token_linear_bmm_rewrite"] += len(sites)

    for copy in sorted(copies):
        if not copy._erased and _try_remove_copy(copy):
            counters["inductor"]["token_linear_copy_removed"] += 1
