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
import logging
import operator
from dataclasses import dataclass
from typing import Any

import torch
from torch._dynamo.utils import counters
from torch.fx.experimental.symbolic_shapes import statically_known_true, sym_eq
from torch.utils import _pytree as pytree
from torch.utils._ordered_set import OrderedSet

from ..fx_utils import get_storage
from ..lowering import fallbacks as lowering_fallbacks
from ..utils import is_pointwise_use, is_view
from ..pattern_matcher import (
    _transfer_meta,
    CallFunction,
    KeywordArg,
    Match,
    MULTIPLE,
    PatternMatcherPass,
    register_graph_pattern,
)


log = logging.getLogger(__name__)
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

# Byte model, per batch in elements (B and the itemsize cancel). The rewrite saves the transpose copy of
# x (_copy_saved). It adds a re-read of the [N, M] weight, mostly from L2, and, if Inductor keeps the
# baddbmm's bias fused (_bias_stays_fused), a write of the bias broadcast to its [B, M, D] output and
# its read back (counted as 1.5 * M * D: the read partly hits L2). It fires when
#     copy_saved > 2 * N * M / C + (1.5 * M * D if the bias stays fused),
# i.e. M < C * D without a bias for a materialized x. C = 2 * (cost of an HBM byte / cost of a re-read
# weight byte). Peak bandwidths (L2 about 2x HBM on H100) suggest C = 4, but the mm re-reads the weight
# too, once per row tile, so only part of the bmm's reads are extra; fit on an H100 sweep: C = 32.
TOKEN_LINEAR_C = 32

# Without TF32, fp32 GEMMs run on CUDA cores and are compute-bound, so the copy matters less than which
# cuBLAS kernel each form gets, and the bmm loses when D is not a multiple of its tile: an empirical
# guard. H100, D = 48: B = 16, N = 1024, M = 256: the mm gets a 64x64 tile plus split-K (18 us), the bmm
# a 32x32 tile without (25 us); N = M = 768: both 64x64, the bmm wastes a quarter of each (234 vs 191 us).
FP32_CUDA_CORE_D_MULTIPLE = 64

# What a fake-tensor dry run raises when a meta function rejects its inputs or a guard is attempted
_DRY_RUN_ERRORS = (RuntimeError, ValueError, TypeError, IndexError)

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
    gemm: torch.fx.Node, act: torch.fx.Node, B: Any, N: int, D: int, copy_saved: int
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
    # A symbolic M would need guards for the gates below and sym_size nodes for the new view sizes
    K, M = w_shape
    if not isinstance(K, int) or not isinstance(M, int):
        return None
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
        not any(_eq(_shape(bias), s) for s in ([M], [1, M], [1, 1, M]))
        or _val(bias).dtype != dtype
    ):
        return None
    bias_bytes = 1.5 * M * D if bias is not None and _bias_stays_fused(bias, out) else 0
    if copy_saved <= 2 * N * M / TOKEN_LINEAR_C + bias_bytes:
        return None
    if len(out.args) != 2 or out.kwargs or not _transposes_back(out):
        return None
    return _Site(gemm, out, w, bias)


def _pointwise_use(n: torch.fx.Node) -> bool:
    """is_pointwise_use, seeing the graph after the copy removal below: such a copy leaves GEMM users."""
    if n.target is operator.getitem or (
        isinstance(n.target, torch._ops.OpOverload) and is_view(n.target)
    ):
        return all(map(_pointwise_use, n.users))
    if n.target is aten.clone.default and _gemm_operands(n, [], []):
        return False
    return is_pointwise_use(n)


def _bias_stays_fused(bias: torch.fx.Node, out: torch.fx.Node) -> bool:
    """
    Whether Inductor keeps the bias inside the baddbmm replacing out, as post_grad's
    unfuse_bias_baddbmm_to_pointwise decides: unless the dtype keeps it fused, it moves the bias into
    the pointwise users if out has only those.
    """
    from .post_grad import keep_bias_fused_for_dtype  # post_grad imports this module

    return keep_bias_fused_for_dtype(bias) or not all(map(_pointwise_use, out.users))


def _copy_saved(x: torch.fx.Node, N: int, D: int) -> int:
    """
    HBM elements per batch the rewrite saves by not copying x: the copy's read and write, unless x's
    producer is an Inductor pointwise kernel, which the copy fuses into. Then the copy costs only its
    write, and only if x is materialized anyway for another user. A copy fused into a reduction
    kernel still costs at least as much as a separate one (H100: with x from a sum the rewrite wins
    0.57-0.91x), so reductions count as materializing x.
    """
    n, shared = x, len(x.users) > 1
    while n.target in _GEMM_OPERAND_VIEWS:
        n = n.args[0]
        shared = shared or len(n.users) > 1
    # the other outputs of a multi-output op don't materialize this one
    if n.target is operator.getitem:
        n = n.args[0]
    fusible = n.op == "call_function" and n.target not in lowering_fallbacks
    fusible = fusible and torch.Tag.pointwise in getattr(n.target, "tags", ())
    if not fusible:
        return 2 * N * D
    return N * D if shared else 0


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
    # the precision Inductor's bmm lowering reads (kernel/bmm.py)
    tf32 = torch.backends.cuda.matmul.allow_tf32
    if x_val.dtype == torch.float32 and not tf32 and D % FP32_CUDA_CORE_D_MULTIPLE:
        return []
    copy_saved = _copy_saved(x, N, D)
    sites = []
    for view in clone.users:
        if view.target not in _VIEWS or not _eq(_shape(view), [B * D, N]):
            return []
        for user in view.users:
            act, gemms = view, [user]
            if _is_k_pad(user):  # zero columns times the extra weight rows
                act, gemms = user, list(user.users)
            for gemm in gemms:
                site = _match_site(gemm, act, B, N, D, copy_saved)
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


def _storages(v: Any) -> OrderedSet[int]:
    return OrderedSet(
        get_storage(t) for t in pytree.tree_leaves(v) if isinstance(t, torch.Tensor)
    )


def _propagate(seeds: dict[torch.fx.Node, Any]) -> dict[torch.fx.Node, Any] | None:
    """
    Fake-tensor propagation from nodes given new values, without changing the graph. Returns the new
    value of every node it reaches, i.e. users of nodes whose strides change or that alias a changed
    value, or None if a shape changes, or a changed layout reaches a non-aten op, a mutating or
    data-dependent op, an op that reads storage directly, or a graph output. Raises if an op fails.
    """
    vals = dict(seeds)
    relaid = OrderedSet(seeds)  # nodes whose strides change
    done = OrderedSet(seeds)
    work = [u for n in seeds for u in n.users]
    heapq.heapify(work)
    while work:
        n = heapq.heappop(work)
        if n in done:
            continue
        done.add(n)
        relaid_input = any(a in relaid for a in n.all_input_nodes)
        # Inductor would write a graph output in its original layout, i.e. move the transpose into
        # the output kernel instead of removing it
        if n.op == "output" and relaid_input:
            return None
        is_aten = isinstance(n.target, torch._ops.OpOverload) and (
            n.target.namespace in ("aten", "prims")
        )
        if n.target in _READS_STORAGE or (
            is_aten
            and (
                # would mutate a value that is committed later
                n.target._schema.is_mutable
                # would allocate fresh unbacked symbols that meta["unbacked_bindings"] doesn't name
                or n.meta.get("unbacked_bindings")
                or torch.Tag.dynamic_output_shape in n.target.tags
                or torch.Tag.data_dependent_output in n.target.tags
            )
        ):
            return None
        if not (is_aten or n.target is operator.getitem) or "val" not in n.meta:
            if relaid_input:
                return None
            continue  # reads the same values in the same layout
        inputs = [vals[a] for a in n.all_input_nodes if a in vals]
        args, kwargs = torch.fx.map_arg(
            (n.args, n.kwargs), lambda a: vals[a] if a in vals else _val(a)
        )
        val = n.target(*args, **kwargs)  # pyrefly: ignore[not-callable]
        if not _same_shape(val, _val(n)):
            return None
        vals[n] = val
        if not _same_layout(val, _val(n)):
            relaid.add(n)
        elif not (_storages(val) & _storages(inputs)):
            continue
        # A view keeps its layout but now aliases the new storage, which reinplacing keys on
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
        except _DRY_RUN_ERRORS:
            log.debug("token_linear: keeping %s, %s failed", clone, n, exc_info=True)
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


def _rewrite(sites: list[_Site], x: torch.fx.Node, emit: Any) -> list[Any]:
    """
    Emit the bmm form of each site; returns the new values of the sites' outs. emit(anchor, target,
    *args) either adds a node before anchor or only computes the fake value.
    """
    B, N, _ = _val(x).shape
    # graph args carry symbolic sizes as sym_size nodes
    first = min(site.out for site in sites)
    batch = emit(first, aten.sym_size.int, x, 0) if isinstance(B, torch.SymInt) else B
    outs = []
    for site in sites:
        # site.out comes after x, the weight and the bias in every form; the bias of a later add
        # can be defined after the gemm
        w, at = site.weight, site.out
        K, M = _val(w).shape
        if K != N:
            # slice rather than unpad: the padded weight has an aligned row stride
            w = emit(at, aten.slice.Tensor, w, 0, 0, N)
        w = emit(at, aten.permute.default, w, [1, 0])
        w = emit(at, aten.expand.default, w, [batch, M, N])
        if site.bias is None:
            y = emit(at, aten.bmm.default, w, x)
        else:
            # baddbmm adds the bias before rounding to the output dtype, like addmm
            bias = emit(at, aten.reshape.default, site.bias, [M, 1])
            y = emit(at, aten.baddbmm.default, bias, w, x)
        outs.append(emit(at, aten.permute.default, y, [0, 2, 1]))
    return outs


def _dry_run(
    sites: list[_Site], x: torch.fx.Node, emit: Any
) -> tuple[list[Any], dict[torch.fx.Node, Any]] | None:
    """The new outs and the new values of the nodes they reach, or None if the rewrite is unsafe."""
    try:
        with _no_new_guards(_val(x)):
            outs = _rewrite(sites, x, emit)
            new_vals = [_val(o) if isinstance(o, torch.fx.Node) else o for o in outs]
            vals = _propagate({site.out: v for site, v in zip(sites, new_vals)})
    except _DRY_RUN_ERRORS:
        # a meta function rejects the new values, or they would add a guard
        log.debug("token_linear: skipping %s", x, exc_info=True)
        return None
    return None if vals is None else (outs, vals)


def _fake_emit(anchor: torch.fx.Node, target: Any, *args: Any) -> Any:
    return target(*torch.fx.map_arg(args, _val))


def _check(match: Match) -> bool:
    # Most transpose copies are not token linears; keep them, and rewrites the dry run rejects, out of
    # the pattern_matcher counters.
    x = match.kwargs["x"]
    sites = _match_sites(match.output_node(), x)
    return bool(sites) and _dry_run(sites, x, _fake_emit) is not None


@register_graph_pattern(
    CallFunction(
        aten.clone.default,
        CallFunction(aten.permute.default, KeywordArg("x"), [0, 2, 1], _users=MULTIPLE),
        memory_format=KeywordArg("memory_format"),
    ),
    # pyrefly: ignore [bad-argument-type]
    pass_dict=TOKEN_LINEAR_PASS,
    extra_check=_check,
)
def token_linear_to_bmm(match: Match, x: torch.fx.Node, memory_format: Any) -> None:
    clone = match.output_node()
    sites = _match_sites(clone, x)
    graph = clone.graph
    new_nodes: list[torch.fx.Node] = []

    def emit(anchor: torch.fx.Node, target: Any, *args: Any) -> torch.fx.Node:
        with graph.inserting_before(anchor):
            node = graph.call_function(target, args)
        new_nodes.append(node)
        node.meta["val"] = _fake_emit(anchor, target, *args)
        _transfer_meta(node.meta, anchor, TOKEN_LINEAR_PASS.pass_name)
        return node

    # Repeats _check's dry run, now with the new values on nodes, so the values it commits alias them
    plan = _dry_run(sites, x, emit)
    if plan is None:
        for n in reversed(new_nodes):
            graph.erase_node(n)
        return
    outs, vals = plan

    relaid = [n for n, v in vals.items() if not _same_layout(v, _val(n))]
    copies = OrderedSet(
        u for n in relaid for u in n.users if u.target is aten.clone.default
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
