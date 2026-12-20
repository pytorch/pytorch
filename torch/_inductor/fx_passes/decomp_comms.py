"""
Decompose collective communication patterns into mathematically equivalent
local computation + lighter collectives.

Current passes:
- decomp_gram_matrix_all_gather:
    all_gather + mm(X.T, X) -> local mm(Xi.T, Xi) + all_reduce(sum)
    Exploits X.T @ X = sum_i(Xi.T @ Xi).

Gated by config.aten_distributed_optimizations.allow_comms_decompositions.
"""

import logging
import operator
from typing import NamedTuple, TypeGuard

import torch
import torch.fx as fx
from torch._inductor.fx_passes.bucketing import get_collective_type, is_wait_tensor
from torch._inductor.fx_utils import get_fake_args_kwargs
from torch._inductor.utils import get_collective_config
from torch._inductor.virtualized import V
from torch._subclasses.fake_tensor import (
    CppFakeTensorMode,
    FakeTensorMode,
    maybe_get_fake_mode,
)
from torch.utils._ordered_set import OrderedSet


aten = torch.ops.aten
c10d = torch.ops._c10d_functional
logger = logging.getLogger(__name__)

# Require >= 2 Gram mms: targets iterative optimizers (Newton-Schulz),
# skips single fwd/bwd Grams (decomposable but not yet validated).
# TODO: validate single-Gram fwd/bwd decomposition on a real model.
_MIN_GRAM_MMS = 2


def _get_fake_mode(node: fx.Node) -> FakeTensorMode | CppFakeTensorMode:
    """Get FakeTensorMode: V.fake_mode during compilation, from node meta in tests."""
    mode = V.fake_mode
    if isinstance(mode, (FakeTensorMode, CppFakeTensorMode)):
        return mode
    # Standalone call (tests) -- extract from node metadata
    for inp in node.all_input_nodes:
        val = inp.meta.get("val")
        fake_mode = maybe_get_fake_mode(val)
        if fake_mode is not None:
            return fake_mode
    raise RuntimeError(f"No FakeTensorMode available for {node.name}")


def _retrace_node_meta(node: fx.Node) -> None:
    """Recompute node.meta["val"] by running the op on input FakeTensors."""
    if node.op != "call_function":
        return
    valid, args, kwargs = get_fake_args_kwargs(node)
    if not valid:
        return
    target = node.target
    if not callable(target):
        raise AssertionError(f"node target is not callable: {target}")
    with _get_fake_mode(node):
        node.meta["val"] = target(*args, **kwargs)


def _is_2d_transpose(node: fx.Node) -> bool:
    """True if node is aten.t, permute([1,0]), or transpose(0,1) on a 2D input."""
    if node.op != "call_function":
        return False
    if node.target is aten.t.default:
        is_t = True
    elif node.target is aten.permute.default:
        dims = node.args[1] if len(node.args) > 1 else None
        is_t = isinstance(dims, (list, tuple)) and list(dims) == [1, 0]
    elif node.target is aten.transpose.int and len(node.args) >= 3:
        d0, d1 = node.args[1], node.args[2]
        is_t = (d0, d1) in ((0, 1), (1, 0), (-2, -1), (-1, -2))
    else:
        return False
    if not is_t:
        return False
    inp_val = (
        node.args[0].meta.get("val")
        if node.args and isinstance(node.args[0], fx.Node)
        else None
    )
    return not isinstance(inp_val, torch.Tensor) or inp_val.dim() == 2


def is_gram_mm(node: fx.Node) -> bool:
    """True if node computes mm(X, X.T) or mm(X.T, X)."""
    if node.op != "call_function" or node.target is not aten.mm.default:
        return False
    a, b = node.args[0], node.args[1]
    if not isinstance(a, fx.Node) or not isinstance(b, fx.Node):
        return False
    return (_is_2d_transpose(a) and a.args[0] is b) or (
        _is_2d_transpose(b) and b.args[0] is a
    )


def gram_source(gram_node: fx.Node) -> fx.Node:
    """Return the base tensor X (non-transposed arg) from a Gram mm."""
    a = gram_node.args[0]
    b = gram_node.args[1]
    if not (isinstance(a, fx.Node) and isinstance(b, fx.Node)):
        raise AssertionError("gram mm args must both be fx.Node")
    return b if _is_2d_transpose(a) else a


class AllGatherInfo(NamedTuple):
    group_name: str
    ag_node: fx.Node
    wait_node: fx.Node
    # Full gathered tensor consumed downstream: an identity slice wrapping
    # the wait when present, else the wait itself.
    entry_node: fx.Node


# Fast candidate-pruning filter for find_all_gather_ancestor: stops backward
# search at common un-gathering ops so post-split local Grams do not enqueue
# unrelated all_gather candidates. Correctness is enforced by
# _analyze_sharded_chain, not by this list.
_ANCESTOR_STOP_OPS = (
    aten.split.Tensor,
    aten.split_copy.Tensor,
    aten.split_with_sizes.default,
    aten.split_with_sizes_copy.default,
    aten.select.int,
    aten.select_copy.int,
    aten.unbind.int,
    aten.slice_copy.Tensor,
)


def find_all_gather_ancestor(
    node: fx.Node, max_depth: int = 30
) -> AllGatherInfo | None:
    """Walk backward from node to find a candidate all_gather -> wait [-> slice].

    The trailing slice is optional. Inductor folds the FSDP identity slice
    slice(wait, 0, 0, gathered_rows) when sharding is even, so we anchor on
    the wait and use a single-user slice directly on the wait as entry_node
    when present.

    Stops traversal at other collectives, wait_tensors, _ANCESTOR_STOP_OPS,
    and any aten.slice.Tensor that is not a single-user slice directly on
    wait_tensor (performance pruning; _analyze_sharded_chain enforces safety).
    """
    visited: OrderedSet[fx.Node] = OrderedSet()
    queue = [(node, 0)]
    while queue:
        n, depth = queue.pop(0)
        if n in visited or depth > max_depth or n.op == "placeholder":
            continue
        visited.add(n)
        if n.op == "call_function":
            if n.target is c10d.wait_tensor.default:
                ag_node = n.args[0]
                if (
                    isinstance(ag_node, fx.Node)
                    and ag_node.target is c10d.all_gather_into_tensor.default
                    # Configs are specific to the all_gather.
                    and get_collective_config(ag_node) is None
                ):
                    # all_gather_into_tensor(shard, world_size, group_name)
                    shard, group_name = ag_node.args[0], ag_node.args[2]
                    if isinstance(shard, fx.Node) and isinstance(group_name, str):
                        entry_node = n
                        if len(n.users) == 1:
                            (only_user,) = n.users
                            if (
                                only_user.op == "call_function"
                                and only_user.target is aten.slice.Tensor
                            ):
                                entry_node = only_user
                        return AllGatherInfo(
                            group_name=group_name,
                            ag_node=ag_node,
                            wait_node=n,
                            entry_node=entry_node,
                        )
                # Do not traverse past a wait_tensor into an earlier collective.
                continue
            if get_collective_type(n) != "" or n.target in _ANCESTOR_STOP_OPS:
                continue
            if n.target is aten.slice.Tensor:
                src = n.args[0] if n.args else None
                # Only traverse the optional FSDP entry slice directly on wait_tensor.
                if not (
                    isinstance(src, fx.Node)
                    and src.op == "call_function"
                    and src.target is c10d.wait_tensor.default
                    and len(src.users) == 1
                ):
                    continue
        for inp in n.all_input_nodes:
            queue.append((inp, depth + 1))
    return None


def _select_getitem(split_node: fx.Node, rank: int | None) -> fx.Node | None:
    """Pick getitem from a split: by rank if known, else lowest-index with users."""
    getitems = [
        u
        for u in split_node.users
        if u.op == "call_function" and u.target is operator.getitem
    ]
    if not getitems:
        return None
    if rank is not None:
        matches = [g for g in getitems if len(g.args) > 1 and g.args[1] == rank]
        return matches[0] if matches else None
    used = sorted(
        (g for g in getitems if g.users),
        key=lambda g: g.args[1] if len(g.args) > 1 else 0,
    )
    return used[0] if used else None


def find_split_getitem(
    start: fx.Node, rank: int | None = None, max_search: int = 3000
) -> tuple[fx.Node, fx.Node] | None:
    """Walk forward from start to find split(dim=0) -> getitem[rank]."""
    chain: OrderedSet[fx.Node] = OrderedSet([start])
    searched = 0
    node = start.next
    while node is not None and searched < max_search:
        searched += 1
        if node.op != "call_function" or not any(
            inp in chain for inp in node.all_input_nodes
        ):
            node = node.next
            continue
        if get_collective_type(node) != "" or is_wait_tensor(node):
            return None
        if node.target is aten.split.Tensor:
            if (node.args[2] if len(node.args) > 2 else 0) != 0:
                return None
            gi = _select_getitem(node, rank)
            return (node, gi) if gi else None
        chain.add(node)
        node = node.next
    return None


def _static_shape(val: object) -> tuple[int, ...] | None:
    """Return concrete int shape if val is a Tensor with all-int dims, else None."""
    if not isinstance(val, torch.Tensor):
        return None
    dims: list[int] = []
    for d in val.shape:
        if not _is_int_arg(d):
            return None
        dims.append(d)
    return tuple(dims)


def _static_2d_shape(node: fx.Node) -> tuple[int, int] | None:
    """Return concrete (rows, cols) if node's val is a static 2-D Tensor."""
    shape = _static_shape(node.meta.get("val"))
    if shape is None or len(shape) != 2:
        return None
    return (shape[0], shape[1])


def _is_int_arg(val: object) -> TypeGuard[int]:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_reduction(node: fx.Node) -> bool:
    """True if node is a reduction op (sum, mean, norm, etc.)."""
    if node.op != "call_function" or not isinstance(node.target, torch._ops.OpOverload):
        return False
    return torch.Tag.reduction in node.target.tags


def _is_l2_norm_op(node: fx.Node) -> bool:
    """True if node computes an L2 (Frobenius) norm."""
    if node.op != "call_function":
        return False
    if node.target in (
        aten.linalg_vector_norm.default,
        aten.norm.ScalarOpt_dim,
        aten.norm.Scalar,
    ):
        ord_arg = node.args[1] if len(node.args) > 1 else 2
        if ord_arg is None and node.target is aten.norm.ScalarOpt_dim:
            return True
        return ord_arg in (2, 2.0) and not isinstance(ord_arg, bool)
    return False


# Non-pointwise ops that preserve elementwise positions without changing shape.
_SHARD_PRESERVING_OPS = (
    aten._to_copy.default,
    aten.alias.default,
    aten.detach.default,
    aten.copy.default,
)


def _is_shard_preserving_elementwise(node: fx.Node) -> bool:
    """True if node is a functional elementwise/cast/copy op."""
    if node.op != "call_function" or not isinstance(node.target, torch._ops.OpOverload):
        return False
    if node.target._schema.is_mutable:
        return False
    if node.target in _SHARD_PRESERVING_OPS:
        return True
    return (
        torch.Tag.pointwise in node.target.tags
        and torch.Tag.nondeterministic_seeded not in node.target.tags
    )


def _valid_entry_slice(node: fx.Node, wait_node: fx.Node) -> bool:
    """True if node is an identity slice over dim 0 of wait_node (no rows dropped)."""
    wait_shape = _static_shape(wait_node.meta.get("val"))
    out_shape = _static_shape(node.meta.get("val"))
    dim = node.args[1] if len(node.args) > 1 else node.kwargs.get("dim", 0)
    start = node.args[2] if len(node.args) > 2 else node.kwargs.get("start", 0)
    end = node.args[3] if len(node.args) > 3 else node.kwargs.get("end", None)
    step = node.args[4] if len(node.args) > 4 else node.kwargs.get("step", 1)
    if (
        wait_shape is None
        or out_shape is None
        or len(wait_shape) == 0
        or out_shape != wait_shape
        or not _is_int_arg(dim)
        or not _is_int_arg(start)
        or not _is_int_arg(step)
        or (end is not None and not _is_int_arg(end))
    ):
        return False
    return (
        -len(wait_shape) <= dim < len(wait_shape)
        and dim % len(wait_shape) == 0
        and start == 0
        and step == 1
        and (end is None or end >= wait_shape[0])
    )


def _reduction_dims_and_keepdim(
    node: fx.Node, ndim: int
) -> tuple[set[int], bool] | None:
    """Extract normalized reduced dims and keepdim for known reduction ops."""
    if node.target in (aten.sum.default, aten.norm.Scalar):
        return (set(range(ndim)), False)

    if node.target in (aten.linalg_vector_norm.default, aten.norm.ScalarOpt_dim):
        dims = node.args[2] if len(node.args) > 2 else node.kwargs.get("dim", None)
        keepdim = (
            node.args[3] if len(node.args) > 3 else node.kwargs.get("keepdim", False)
        )
    elif node.target in (
        aten.sum.dim_IntList,
        aten.mean.dim,
        aten.amax.default,
        aten.amin.default,
    ):
        dims = node.args[1] if len(node.args) > 1 else node.kwargs.get("dim", None)
        keepdim = (
            node.args[2] if len(node.args) > 2 else node.kwargs.get("keepdim", False)
        )
    else:
        return None

    if not isinstance(keepdim, bool):
        return None
    if dims is None or dims == [] or dims == ():
        return (set(range(ndim)), keepdim)
    dims_list: list[int] = []
    if _is_int_arg(dims):
        dims_list.append(dims)
    elif isinstance(dims, (list, tuple)):
        for d in dims:
            if not _is_int_arg(d):
                return None
            dims_list.append(d)
    else:
        return None
    if any(not (-ndim <= d < ndim) for d in dims_list):
        return None
    return ({d % ndim for d in dims_list}, keepdim)


def _depends_on_node(
    node: fx.Node, target: fx.Node, cache: dict[fx.Node, bool]
) -> bool:
    """True if node is target or transitively consumes target."""
    if node in cache:
        return cache[node]
    stack: list[tuple[fx.Node, bool]] = [(node, False)]
    while stack:
        cur, expanded = stack.pop()
        if cur in cache:
            continue
        if cur is target:
            cache[cur] = True
            continue
        if expanded:
            cache[cur] = any(cache[inp] for inp in cur.all_input_nodes)
            continue
        stack.append((cur, True))
        for inp in cur.all_input_nodes:
            if inp not in cache:
                stack.append((inp, False))
    return cache[node]


def _insert_all_reduce_wait(graph: fx.Graph, node: fx.Node, group_name: str) -> fx.Node:
    """Insert all_reduce(sum) + wait_tensor after node, rewire users."""
    with graph.inserting_before(node.next):
        ar = graph.call_function(
            c10d.all_reduce.default, args=(node, "sum", group_name)
        )
        wait_ar = graph.call_function(c10d.wait_tensor.default, args=(ar,))
    for user in list(node.users):
        if user is not ar:
            user.replace_input_with(node, wait_ar)
    return wait_ar


def _collect_dependent_chain(start: fx.Node, stop: fx.Node) -> OrderedSet[fx.Node]:
    """Collect call_function nodes transitively dependent on start, up to stop."""
    chain: OrderedSet[fx.Node] = OrderedSet([start])
    n = start.next
    while n is not None and n is not stop:
        if n.op == "call_function" and any(inp in chain for inp in n.all_input_nodes):
            chain.add(n)
        n = n.next
    return chain


def _collect_split_path_chain(start: fx.Node, stop: fx.Node) -> OrderedSet[fx.Node]:
    chain = _collect_dependent_chain(start, stop)
    path: OrderedSet[fx.Node] = OrderedSet()
    stack = [stop]
    while stack:
        node = stack.pop()
        if node in path:
            continue
        path.add(node)
        stack.extend(inp for inp in node.all_input_nodes if inp in chain)
    return OrderedSet(n for n in chain if n in path)


class _ChainAnalysis(NamedTuple):
    """Result of forward sharded-dimension provenance analysis over a pre-split chain.

    ``sharded_dim[n]`` is the axis ``d`` along which ``n`` is row-sharded across
    ranks (size ``gathered_rows``), or ``None`` if ``n`` is replicated. Inputs
    outside ``chain`` that do not depend on ``shard`` are assumed replicated
    across ranks under SPMD execution.
    """

    gram_mms: list[fx.Node]
    sharded_reductions: list[fx.Node]
    sharded_dim: dict[fx.Node, int | None]


def _propagate_transpose_sharded_dim(
    node: fx.Node, inp_sdim: int, ndim: int
) -> int | None:
    """Map sharded_dim across t, transpose.int, or permute."""
    if node.target is aten.t.default:
        return (1 - inp_sdim) if ndim == 2 else None
    if node.target is aten.transpose.int and len(node.args) >= 3:
        d0, d1 = node.args[1], node.args[2]
        if not (_is_int_arg(d0) and _is_int_arg(d1)):
            return None
        if not (-ndim <= d0 < ndim and -ndim <= d1 < ndim):
            return None
        d0, d1 = d0 % ndim, d1 % ndim
        if inp_sdim == d0:
            return d1
        if inp_sdim == d1:
            return d0
        return inp_sdim
    if node.target is aten.permute.default and len(node.args) >= 2:
        dims = node.args[1]
        if not isinstance(dims, (list, tuple)) or len(dims) != ndim:
            return None
        norm_dims: list[int] = []
        for d in dims:
            if not _is_int_arg(d) or not (-ndim <= d < ndim):
                return None
            norm_dims.append(d % ndim)
        if len(set(norm_dims)) != ndim:
            return None
        return norm_dims.index(inp_sdim)
    return None


def _analyze_sharded_chain(
    chain: OrderedSet[fx.Node],
    entry_node: fx.Node,
    shard: fx.Node,
    gathered_rows: int,
) -> _ChainAnalysis | None:
    """Track sharded_dim provenance in topological order across the pre-split chain.

    Lightweight post-grad analysis on plain aten FX graphs (no DeviceMesh or
    DTensor placement/strategy overhead): tracks only a single Shard(d) axis vs
    replicated. Starts with sharded_dim[entry_node] = 0, rejects any out-of-chain
    operand that transitively depends on shard (rank-local), collects every
    decomposable sharded Gram mm and sharded L2-norm/sum reduction in chain, and
    returns None if any op on a sharded tensor cannot be safely rewritten.
    """
    sharded_dim: dict[fx.Node, int | None] = {entry_node: 0}
    shard_dep_cache: dict[fx.Node, bool] = {}
    gram_mms: list[fx.Node] = []
    sharded_reductions: list[fx.Node] = []

    for node in chain:
        if node is entry_node:
            continue
        if (
            node.op != "call_function"
            or get_collective_type(node) != ""
            or is_wait_tensor(node)
        ):
            return None

        input_nodes = node.all_input_nodes
        # Out-of-chain inputs are assumed replicated under SPMD; bail if any
        # transitively reads the rank-local shard (e.g. mul(waited, sum(shard))).
        for inp in input_nodes:
            if inp not in chain and _depends_on_node(inp, shard, shard_dep_cache):
                return None

        sharded_inputs = [
            inp for inp in input_nodes if sharded_dim.get(inp) is not None
        ]

        # Purely replicated subgraphs stay replicated and need no collective.
        if not sharded_inputs:
            sharded_dim[node] = None
            continue

        out_shape = _static_shape(node.meta.get("val"))
        if out_shape is None:
            return None

        if node.target in (
            aten.t.default,
            aten.transpose.int,
            aten.permute.default,
        ):
            if len(input_nodes) != 1 or not isinstance(node.args[0], fx.Node):
                return None
            inp = node.args[0]
            inp_shape = _static_shape(inp.meta.get("val"))
            inp_sdim = sharded_dim.get(inp)
            if inp_shape is None or inp_sdim is None:
                return None
            out_sdim = _propagate_transpose_sharded_dim(node, inp_sdim, len(inp_shape))
            if (
                out_sdim is None
                or out_sdim >= len(out_shape)
                or out_shape[out_sdim] != gathered_rows
            ):
                return None
            sharded_dim[node] = out_sdim
            continue

        if node.target is aten.mm.default:
            if len(node.args) < 2:
                return None
            a, b = node.args[0], node.args[1]
            if not (isinstance(a, fx.Node) and isinstance(b, fx.Node)):
                return None
            a_shape = _static_2d_shape(a)
            b_shape = _static_2d_shape(b)
            if a_shape is None or b_shape is None or len(out_shape) != 2:
                return None
            sa, sb = sharded_dim.get(a), sharded_dim.get(b)
            if sa == 1 and sb == 0:
                if (
                    not is_gram_mm(node)
                    or a_shape[1] != gathered_rows
                    or b_shape[0] != gathered_rows
                ):
                    return None
                gram_mms.append(node)
                sharded_dim[node] = None
                continue
            if sa == 0 and sb is None:
                if a_shape[0] != gathered_rows or out_shape[0] != gathered_rows:
                    return None
                sharded_dim[node] = 0
                continue
            if sa is None and sb == 1:
                if b_shape[1] != gathered_rows or out_shape[1] != gathered_rows:
                    return None
                sharded_dim[node] = 1
                continue
            return None

        if node.target is aten.addmm.default:
            if len(node.args) < 3:
                return None
            bias, a, b = node.args[0], node.args[1], node.args[2]
            if not (
                isinstance(bias, fx.Node)
                and isinstance(a, fx.Node)
                and isinstance(b, fx.Node)
            ):
                return None
            bias_shape = _static_shape(bias.meta.get("val"))
            a_shape = _static_2d_shape(a)
            b_shape = _static_2d_shape(b)
            if (
                bias_shape is None
                or a_shape is None
                or b_shape is None
                or len(out_shape) != 2
                or len(bias_shape) > 2
            ):
                return None
            sa, sb = sharded_dim.get(a), sharded_dim.get(b)
            if sa == 0 and sb is None:
                if a_shape[0] != gathered_rows or out_shape[0] != gathered_rows:
                    return None
                mm_sdim = 0
            elif sa is None and sb == 1:
                if b_shape[1] != gathered_rows or out_shape[1] != gathered_rows:
                    return None
                mm_sdim = 1
            else:
                return None
            bias_sdim = sharded_dim.get(bias)
            aligned_bias_dim = mm_sdim - (2 - len(bias_shape))
            if bias_sdim is not None:
                if (
                    aligned_bias_dim != bias_sdim
                    or bias_shape[bias_sdim] != gathered_rows
                ):
                    return None
            elif aligned_bias_dim >= 0 and bias_shape[aligned_bias_dim] != 1:
                return None
            sharded_dim[node] = mm_sdim
            continue

        if _is_reduction(node):
            if len(input_nodes) != 1 or not isinstance(node.args[0], fx.Node):
                return None
            inp = node.args[0]
            inp_shape = _static_shape(inp.meta.get("val"))
            inp_sdim = sharded_dim.get(inp)
            if inp_shape is None or inp_sdim is None:
                return None
            red_info = _reduction_dims_and_keepdim(node, len(inp_shape))
            if red_info is None:
                return None
            reduced_dims, keepdim = red_info
            if inp_sdim in reduced_dims:
                if not (
                    _is_l2_norm_op(node)
                    or node.target in (aten.sum.default, aten.sum.dim_IntList)
                ):
                    logger.debug(
                        "decomp_gram: unsupported reduction %s (%s)",
                        node.name,
                        node.target,
                    )
                    return None
                sharded_reductions.append(node)
                sharded_dim[node] = None
                continue
            out_sdim = (
                inp_sdim
                if keepdim
                else inp_sdim - sum(1 for d in reduced_dims if d < inp_sdim)
            )
            if not (0 <= out_sdim < len(out_shape)) or (
                out_shape[out_sdim] != gathered_rows
            ):
                return None
            sharded_dim[node] = out_sdim
            continue

        if _is_shard_preserving_elementwise(node):
            out_ndim = len(out_shape)
            inp0 = sharded_inputs[0]
            inp0_shape = _static_shape(inp0.meta.get("val"))
            inp0_sdim = sharded_dim[inp0]
            if inp0_shape is None or inp0_sdim is None or len(inp0_shape) > out_ndim:
                return None
            out_sdim = inp0_sdim + (out_ndim - len(inp0_shape))
            if not (0 <= out_sdim < out_ndim) or out_shape[out_sdim] != gathered_rows:
                return None
            for inp in input_nodes:
                inp_shape = _static_shape(inp.meta.get("val"))
                if inp_shape is None or len(inp_shape) > out_ndim:
                    return None
                aligned_dim = out_sdim - (out_ndim - len(inp_shape))
                inp_sdim = sharded_dim.get(inp)
                if inp_sdim is not None:
                    if aligned_dim != inp_sdim or inp_shape[inp_sdim] != gathered_rows:
                        return None
                elif aligned_dim >= 0 and inp_shape[aligned_dim] != 1:
                    return None
            sharded_dim[node] = out_sdim
            continue

        logger.debug(
            "decomp_gram: unsupported op %s (%s) on sharded tensor",
            node.name,
            node.target,
        )
        return None

    return _ChainAnalysis(
        gram_mms=gram_mms,
        sharded_reductions=sharded_reductions,
        sharded_dim=sharded_dim,
    )


def decomp_gram_matrix_all_gather(gm: fx.GraphModule) -> fx.GraphModule:
    """Eliminate all_gather when the gathered tensor feeds Gram matrix computation.

    Replaces all_gather + mm(X.T, X) with local mm(Xi.T, Xi) + all_reduce(sum).
    The Gram identity X.T @ X = sum(Xi.T @ Xi) makes each rank's partial
    Gram summable via all_reduce, eliminating the O(S*W*K) all_gather in
    favor of O(K^2) all_reduces.

    Also corrects reductions over the sharded dim: L2 norms become
    pow(2) + all_reduce(sum) + sqrt, sums become all_reduce(sum).
    """
    # Lazy: a module-level distributed import breaks test_circular_dependencies.
    from torch.distributed.distributed_c10d import _resolve_process_group, GroupName

    graph = gm.graph
    transformed = 0

    # Anchor candidate all_gathers on Gram mms; all Gram mms inside each
    # candidate's pre-split chain are then discovered via forward analysis.
    ag_infos: dict[fx.Node, AllGatherInfo] = {}

    for mm_node in graph.find_nodes(op="call_function", target=aten.mm.default):
        if not is_gram_mm(mm_node):
            continue
        info = find_all_gather_ancestor(gram_source(mm_node))
        if info is None:
            continue
        ag_infos[info.ag_node] = info

    for ag_node, info in ag_infos.items():
        # ag must feed only its wait. The wait may have multiple users when no
        # slice wraps it (the gathered tensor feeds the chain directly); those
        # users are validated inside chain below.
        if len(ag_node.users) != 1:
            continue

        shard = ag_node.args[0] if ag_node.args else None
        if not isinstance(shard, fx.Node):
            continue

        pg = _resolve_process_group(GroupName(info.group_name))
        rank = pg.rank()
        world_size = pg.size()
        split_result = find_split_getitem(info.entry_node, rank=rank)
        if split_result is None:
            continue
        split_node, getitem_node = split_result

        # Cheap O(1) shape and SPMD getitem checks before linear chain analysis.
        split_size = split_node.args[1] if len(split_node.args) > 1 else None
        if not _is_int_arg(split_size):
            continue

        entry_shape = _static_shape(info.entry_node.meta.get("val"))
        shard_shape = _static_shape(shard.meta.get("val"))
        if (
            entry_shape is None
            or shard_shape is None
            or len(entry_shape) == 0
            or len(shard_shape) == 0
        ):
            continue
        gathered_rows = entry_shape[0]
        shard_rows = shard_shape[0]
        if gathered_rows <= shard_rows:
            continue
        if info.entry_node is not info.wait_node and not _valid_entry_slice(
            info.entry_node, info.wait_node
        ):
            continue

        pre_split = split_node.args[0] if split_node.args else None
        if not isinstance(pre_split, fx.Node):
            continue
        pre_split_shape = _static_shape(pre_split.meta.get("val"))
        if (
            pre_split_shape is None
            or len(pre_split_shape) == 0
            or pre_split_shape[0] != gathered_rows
        ):
            continue

        # Even split: all getitems must have the same shape (SPMD constraint).
        all_getitems = [
            u
            for u in split_node.users
            if u.op == "call_function" and u.target is operator.getitem
        ]

        # Collapsing the split into the rank-local result invalidates sibling
        # getitems; in real SPMD only the rank's own getitem is consumed, so bail.
        if any(g is not getitem_node and len(g.users) > 0 for g in all_getitems):
            logger.debug(
                "decomp_gram: skip %s -- split has other consumed getitems",
                ag_node.name,
            )
            continue

        shapes: list[tuple[int, ...]] = []
        has_non_static = False
        for u in all_getitems:
            if u.meta.get("val") is None:
                continue
            u_shape = _static_shape(u.meta["val"])
            if u_shape is None:
                has_non_static = True
                break
            shapes.append(u_shape)
        if has_non_static or len(OrderedSet(shapes)) > 1:
            logger.debug("decomp_gram: skip -- uneven split shapes %s", shapes[:3])
            continue

        getitem_shape = _static_shape(getitem_node.meta.get("val"))
        if getitem_shape is None or len(getitem_shape) == 0:
            continue
        expected_rows = getitem_shape[0]
        # Each rank's slice must match its exact all_gather shard (S == E);
        # splitting a trimmed gathered tensor into E < S crosses shard
        # boundaries for ranks > 0 and cannot be replaced by shard[:E].
        if (
            expected_rows != shard_rows
            or split_size != expected_rows
            or expected_rows * world_size != gathered_rows
        ):
            continue

        # Linear-time checks: region closure and forward sharded_dim provenance.
        chain = _collect_split_path_chain(info.entry_node, split_node)
        if any(u is not split_node and u not in chain for n in chain for u in n.users):
            continue

        analysis = _analyze_sharded_chain(chain, info.entry_node, shard, gathered_rows)
        if analysis is None or analysis.sharded_dim.get(pre_split) != 0:
            logger.debug(
                "decomp_gram: skip %s -- sharded chain analysis failed",
                ag_node.name,
            )
            continue

        gram_mms = analysis.gram_mms
        if len(gram_mms) < _MIN_GRAM_MMS:
            logger.debug(
                "decomp_gram: skip %s -- %d < %d decomposable Gram mms",
                ag_node.name,
                len(gram_mms),
                _MIN_GRAM_MMS,
            )
            continue

        # === Transform ===

        info.entry_node.replace_all_uses_with(shard)

        for mm_node in gram_mms:
            _insert_all_reduce_wait(graph, mm_node, info.group_name)

        # Correct reductions over the sharded dim
        for node in analysis.sharded_reductions:
            if _is_l2_norm_op(node):
                # L2: global = sqrt(all_reduce_sum(local^2))
                with graph.inserting_before(node.next):
                    sq = graph.call_function(aten.pow.Tensor_Scalar, args=(node, 2.0))
                    ar = graph.call_function(
                        c10d.all_reduce.default,
                        args=(sq, "sum", info.group_name),
                    )
                    wait_ar = graph.call_function(c10d.wait_tensor.default, args=(ar,))
                    corrected = graph.call_function(
                        aten.pow.Tensor_Scalar, args=(wait_ar, 0.5)
                    )
                for user in list(node.users):
                    if user is not sq:
                        user.replace_input_with(node, corrected)
            else:
                _insert_all_reduce_wait(graph, node, info.group_name)

        # Result is already shard-sized, bypass split+getitem
        getitem_node.replace_all_uses_with(pre_split)

        # Retrace meta["val"] for nodes whose shapes changed; all rewritten
        # users of info.entry_node strictly follow info.entry_node.
        affected: OrderedSet[fx.Node] = OrderedSet([shard])
        n = info.entry_node.next
        while n is not None and n is not split_node:
            if n.op == "call_function" and any(
                inp in affected for inp in n.all_input_nodes
            ):
                _retrace_node_meta(n)
                affected.add(n)
            n = n.next

        # entry_node may be the wait itself; dedup so we don't erase twice.
        for dead in OrderedSet(
            [*all_getitems, split_node, info.entry_node, info.wait_node, ag_node]
        ):
            if len(dead.users) == 0:
                graph.erase_node(dead)

        transformed += 1

    if transformed > 0:
        graph.eliminate_dead_code()
        graph.lint()
        gm.recompile()
        logger.info("decomp_gram: transformed %d pattern(s)", transformed)

    return gm


def decomp_comms(gm: fx.GraphModule) -> fx.GraphModule:
    """Run all collective decomposition passes."""
    from torch._logging import trace_structured

    logger.info(
        "decomp_comms: running on graph with %d nodes",
        len(list(gm.graph.nodes)),
    )

    trace_structured(
        "artifact",
        metadata_fn=lambda: {
            "name": "pre_decomp_comms",
            "encoding": "string",
        },
        payload_fn=lambda: gm.print_readable(
            print_output=False, include_stride=True, include_device=True
        ),
    )

    decomp_gram_matrix_all_gather(gm)

    trace_structured(
        "artifact",
        metadata_fn=lambda: {
            "name": "post_decomp_comms",
            "encoding": "string",
        },
        payload_fn=lambda: gm.print_readable(
            print_output=False, include_stride=True, include_device=True
        ),
    )
    return gm
