# mypy: allow-untyped-defs
import logging
import operator
from collections import defaultdict
from dataclasses import dataclass, field
from math import prod
from typing import Any, cast

import torch
from torch._inductor.utils import get_collective_config, infer_scale_swizzle
from torch.fx.experimental.symbolic_shapes import statically_known_true
from torch.nn.functional import ScalingType, SwizzleType
from torch.utils._ordered_set import OrderedSet

from .. import config, inductor_prims
from ..pattern_matcher import (
    CallFunction,
    get_arg_value,
    Ignored,
    KeywordArg,
    ListOf,
    Match,
    MULTIPLE,
    PatternExpr,
    PatternMatcherPass,
)


log = logging.getLogger(__name__)
aten = torch.ops.aten
patterns = PatternMatcherPass()


def _is_last_dim(t: torch.Tensor, dim: int) -> bool:
    return dim == t.ndim - 1 or dim == -1


def _is_backward(graph: torch.fx.Graph) -> bool:
    placeholders = []
    for node in graph.nodes:
        if node.op != "placeholder":
            break
        placeholders.append(node)
    return not all(node.name.startswith("primal") for node in placeholders)


def _compute_mm_arithmetic_intensity(M: int, N: int, K: int) -> float:
    return M * N * K / (M * K + N * K + M * N)


def _filter_nodes_by_target(nodes: list[torch.fx.Node], target) -> list[torch.fx.Node]:
    return [x for x in nodes if x.target == target]


def _find_ancestors(node: torch.fx.Node) -> OrderedSet[torch.fx.Node]:
    ancestors = OrderedSet[torch.fx.Node]()
    ancestors.add(node)
    cur_nodes = [node]
    while len(cur_nodes) > 0:
        new_nodes = []
        for node in cur_nodes:
            for inp in node.all_input_nodes:
                if inp not in ancestors:
                    ancestors.add(inp)
                    new_nodes.append(inp)
        cur_nodes = new_nodes
    return OrderedSet(node for node in ancestors if node.op != "placeholder")


def _get_tensor(node: torch.fx.Node) -> torch.Tensor:
    val = node.meta["val"]
    if not isinstance(val, torch.Tensor):
        raise AssertionError(f"expected node val to be a Tensor, got {type(val)}")
    return val


def _infer_scaled_mm_scaling_types(
    mm_node: torch.fx.Node,
) -> tuple[ScalingType | None, ScalingType | None]:
    A, B, A_scale, B_scale = (
        _get_tensor(cast("torch.fx.Node", n)) for n in mm_node.args[:4]
    )
    return infer_scale_swizzle(A, A_scale)[0], infer_scale_swizzle(B, B_scale)[0]


def _is_unfusible_scaled_mm(node: torch.fx.Node) -> bool:
    """The symm_mem scaled-matmul ops take no ``scale_result`` and only support
    matching tensor-wise or row-wise scaling types, so leave other ``_scaled_mm`` nodes unfused."""
    if node.target is not aten._scaled_mm.default:
        return False
    args, kwargs = node.args, node.kwargs
    scale_result = args[5] if len(args) > 5 else kwargs.get("scale_result")
    if scale_result is not None:
        log.debug("async TP: not fusing %s, it has a scale_result", node)
        return True
    scaling_type_a, scaling_type_b = _infer_scaled_mm_scaling_types(node)
    fusible = (ScalingType.TensorWise, ScalingType.RowWise)
    if scaling_type_a != scaling_type_b or scaling_type_a not in fusible:
        log.debug(
            "async TP: not fusing %s, scaling types %s/%s",
            node,
            scaling_type_a,
            scaling_type_b,
        )
        return True
    return False


@dataclass
class _AllGatherMatch:
    match: Match | list[torch.fx.Node]
    shard_node: torch.fx.Node
    ag_node: torch.fx.Node
    res_node: torch.fx.Node
    gather_dim: int
    group_name: "torch.distributed.distributed_c10d.GroupName"

    def replace_with(self, new_node: torch.fx.Node) -> None:
        self.res_node.replace_all_uses_with(new_node)

    def erase(self) -> None:
        nodes = self.match.nodes if isinstance(self.match, Match) else self.match
        for node in reversed(nodes):
            if len(node.users) == 0:
                node.graph.erase_node(node)


def find_all_gather_patterns(graph: torch.fx.Graph):
    """Find all-gather outputs that can fuse with downstream matmul users.

    This recognizes both the direct all-gather form and slice/cat reassembly
    forms that preserve the same tensor-parallel communication contract.
    """
    c10d = torch.ops._c10d_functional
    split_targets = [aten.split.Tensor, aten.split.sizes, aten.split_with_sizes.default]

    def make_zero_dim_all_gather_pattern(shard):
        return CallFunction(
            c10d.wait_tensor.default,
            CallFunction(
                c10d.all_gather_into_tensor.default,
                shard,
                Ignored(),
                KeywordArg("group_name"),
            ),
        )

    # Matches funcol.all_gather_single with gather_dim == 0
    zero_dim_all_gather_pattern = make_zero_dim_all_gather_pattern(KeywordArg("shard"))

    def make_all_gather_split_pattern(shard):
        return CallFunction(
            operator.getitem,
            CallFunction(
                split_targets,
                make_zero_dim_all_gather_pattern(shard),
                Ignored(),
                _users=MULTIPLE,
            ),
            Ignored(),
        )

    def make_cat_pattern(splits):
        return CallFunction(
            aten.cat.default,
            ListOf(splits),
            KeywordArg("gather_dim"),
        )

    # Matches funcol.all_gather_single with gather_dim > 0
    non_zero_dim_all_gather_pattern = make_cat_pattern(
        make_all_gather_split_pattern(KeywordArg("shard")),
    )

    # Matches funcol.all_gather_single when _maybe_view_chunk_cat optimizes
    # split+cat to a reshape over leading singleton dimensions.
    reshape_all_gather_pattern = CallFunction(
        aten.reshape.default,
        make_zero_dim_all_gather_pattern(KeywordArg("shard")),
        Ignored(),
    )

    # Match a zero-dim all-gather in which the data is transferred as uint8 and
    # viewed back as the original dtype.
    zero_dim_type_erased_all_gather_pattern = CallFunction(
        aten.view.dtype,
        make_zero_dim_all_gather_pattern(
            KeywordArg("shard"),
        ),
        Ignored(),
    )

    # Match a non-zero dim all-gather in which the data is transferred as uint8
    # and viewed back as the original dtype.
    non_zero_dim_type_erased_all_gather_pattern = CallFunction(
        aten.view.dtype,
        make_cat_pattern(
            CallFunction(
                aten.view.dtype,
                make_all_gather_split_pattern(
                    KeywordArg("shard"),
                ),
                Ignored(),
            ),
        ),
        Ignored(),
    )

    # If two patterns with the same res_node_target have the same suffix, the
    # longer pattern should appear first in the list.
    # e.g. supposed we have (1) A -> B -> C -> D and (2) B -> C -> D, (1)
    # should appear before (2) in the list.
    res_node_target_to_patterns = {
        aten.cat.default: [
            (non_zero_dim_all_gather_pattern, 0),
        ],
        aten.reshape.default: [
            (reshape_all_gather_pattern, 0),
        ],
        aten.view.dtype: [
            (non_zero_dim_type_erased_all_gather_pattern, 0),
            (zero_dim_type_erased_all_gather_pattern, 0),
        ],
        c10d.wait_tensor.default: [
            (zero_dim_all_gather_pattern, 0),
        ],
    }

    # Match in reverse to ensure longer patterns is prioritized
    all_gathers = []
    visited_ag_nodes = OrderedSet[torch.fx.Node]()

    def _match_slice_cat_all_gather(
        node: torch.fx.Node,
    ) -> _AllGatherMatch | None:
        res_node = node
        trim_node = None
        if node.target is aten.slice.Tensor:
            if len(node.args) < 4 or not isinstance(node.args[0], torch.fx.Node):
                return None
            trim_node = node
            node = node.args[0]

        if node.target is not aten.cat.default:
            return None
        cat_inputs = node.args[0]
        if not isinstance(cat_inputs, (list, tuple)) or len(cat_inputs) == 0:
            return None
        gather_dim = node.args[1] if len(node.args) > 1 else node.kwargs.get("dim", 0)
        if not isinstance(gather_dim, int):
            return None
        if trim_node is not None and (
            len(trim_node.args) < 4
            or trim_node.args[1] != gather_dim
            or trim_node.args[2] != 0
        ):
            return None

        slice_nodes: list[torch.fx.Node] = []
        wait_node = None
        for inp in cat_inputs:
            if not (
                isinstance(inp, torch.fx.Node)
                and inp.target is aten.slice.Tensor
                and len(inp.args) >= 2
                and inp.args[1] == 0
            ):
                return None
            cur_wait = inp.args[0]
            if not (
                isinstance(cur_wait, torch.fx.Node)
                and cur_wait.target is c10d.wait_tensor.default
            ):
                return None
            if wait_node is None:
                wait_node = cur_wait
            elif wait_node is not cur_wait:
                return None
            slice_nodes.append(inp)

        if wait_node is None:
            return None
        ag_node = wait_node.args[0]
        if not (
            isinstance(ag_node, torch.fx.Node)
            and ag_node.target is c10d.all_gather_into_tensor.default
            and get_collective_config(ag_node) is None
        ):
            return None
        group_name = ag_node.kwargs.get("group_name")
        if group_name is None and len(ag_node.args) >= 3:
            group_name = ag_node.args[2]
        if group_name is None:
            return None

        return _AllGatherMatch(
            match=[
                ag_node,
                wait_node,
                *slice_nodes,
                node,
                *((trim_node,) if trim_node is not None else ()),
            ],
            shard_node=cast("torch.fx.Node", ag_node.args[0]),
            ag_node=ag_node,
            res_node=res_node,
            gather_dim=gather_dim,
            group_name=cast("torch.distributed.distributed_c10d.GroupName", group_name),
        )

    def _infer_reshape_gather_dim(
        shard_node: torch.fx.Node,
        res_node: torch.fx.Node,
        group_name: "torch.distributed.distributed_c10d.GroupName",
    ) -> int | None:
        from torch.distributed.distributed_c10d import _get_group_size_by_name

        shard_val = shard_node.meta.get("val")
        res_val = res_node.meta.get("val")
        if not isinstance(shard_val, torch.Tensor) or not isinstance(
            res_val, torch.Tensor
        ):
            return None

        shard_shape = shard_val.shape
        res_shape = res_val.shape
        if len(shard_shape) != len(res_shape) or len(shard_shape) < 2:
            return None
        if any(not isinstance(d, int) or d <= 0 for d in shard_shape) or any(
            not isinstance(d, int) or d <= 0 for d in res_shape
        ):
            return None

        try:
            group_size = _get_group_size_by_name(group_name)
        except Exception:
            return None
        if group_size <= 1:
            return None

        changed_dims = [
            i
            for i, (s_dim, r_dim) in enumerate(zip(shard_shape, res_shape))
            if s_dim != r_dim
        ]
        if len(changed_dims) != 1:
            return None

        gather_dim = changed_dims[0]
        if (
            gather_dim == 0
            or res_shape[gather_dim] != shard_shape[gather_dim] * group_size
            or any(d != 1 for d in shard_shape[:gather_dim])
        ):
            return None
        return gather_dim

    for node in reversed(graph.nodes):
        if ag_match := _match_slice_cat_all_gather(node):
            if ag_match.ag_node not in visited_ag_nodes:
                visited_ag_nodes.add(ag_match.ag_node)
                all_gathers.append(ag_match)
            continue
        for target, patterns in res_node_target_to_patterns.items():
            if node.target != target:
                continue
            for pattern, ag_node_idx in patterns:
                match = pattern.match(node)
                if not match:
                    continue

                if not isinstance(match, Match):
                    raise AssertionError(f"expected a Match, got {type(match)}")
                ag_node = match.nodes[ag_node_idx]
                # symm_mem fused ops can't carry a collective config.
                if get_collective_config(ag_node) is not None:
                    continue
                if ag_node.target != c10d.all_gather_into_tensor.default:
                    raise AssertionError(
                        "expected ag_node target to be "
                        f"all_gather_into_tensor, got {ag_node.target}"
                    )

                if ag_node in visited_ag_nodes:
                    continue

                if node.target is aten.reshape.default:
                    gather_dim = _infer_reshape_gather_dim(
                        match.kwargs["shard"],
                        node,
                        match.kwargs["group_name"],
                    )
                    if gather_dim is None:
                        continue
                else:
                    gather_dim = match.kwargs.get("gather_dim", 0)

                visited_ag_nodes.add(ag_node)

                ag_match = _AllGatherMatch(
                    match=match,
                    shard_node=match.kwargs["shard"],
                    ag_node=ag_node,
                    res_node=node,
                    gather_dim=gather_dim,
                    group_name=match.kwargs["group_name"],
                )
                all_gathers.append(ag_match)

    return list(reversed(all_gathers))


@dataclass
class _ReduceScatterMatch:
    match: Match | list[torch.fx.Node]
    input_node: torch.fx.Node
    reduce_scatter_node: torch.fx.Node
    wait_tensor_node: torch.fx.Node
    reduce_op: str
    scatter_dim: int
    group_name: "torch.distributed.distributed_c10d.GroupName"

    def replace_with(self, new_node: torch.fx.Node) -> None:
        # Replace all uses of the result node (wait_tensor) with the fused node.
        self.wait_tensor_node.replace_all_uses_with(new_node)

        # If the reduce-scatter result is saved for backward, save the fused node for backward instead.
        self._update_save_for_backward(new_node)

    def _update_save_for_backward(self, new_node: torch.fx.Node) -> None:
        """
        If the output node is a user of the reduce_scatter node (indicating the reduce_scatter
        result is saved for backward), this method will update the output node to use the fused node instead.
        """
        output_node = None
        for user in self.reduce_scatter_node.users:
            if user.target == "output":
                output_node = user
                break
        if output_node is not None:
            output_node.replace_input_with(self.reduce_scatter_node, new_node)

            # Assert that now the reduce scatter node has only one user (the wait_tensor) and it's not
            # saved for backward anymore.
            if len(self.reduce_scatter_node.users) != 1:
                raise AssertionError(
                    "Reduce scatter node has multiple users, this is not expected"
                )

    def erase(self) -> None:
        nodes = self.match.nodes if isinstance(self.match, Match) else self.match
        for node in reversed(nodes):
            if len(node.users) == 0:
                node.graph.erase_node(node)


def _is_rank_ordered_partition(
    pieces: list[torch.fx.Node], dim: int, group_size: int
) -> bool:
    """
    Check that `pieces` are the `group_size` equal chunks of their source along
    `dim`, in rank order. The fused ops always send chunk i to rank i, so
    reduce_scatter(cat(pieces)) can only be fused if this holds.
    """
    if len(pieces) != group_size:
        return False

    if pieces[0].target is operator.getitem:
        # The chunks of a split cover its input, and cat requires them to have the
        # same size, so only their number and order are left to check.
        split_node = cast(torch.fx.Node, pieces[0].args[0])
        return len(split_node.meta["val"]) == group_size and all(
            piece.args == (split_node, rank) for rank, piece in enumerate(pieces)
        )

    source_size = _get_tensor(cast(torch.fx.Node, pieces[0].args[0])).size(dim)
    # reduce_scatter_single asserts this, so it is known for dynamic sizes too.
    if not statically_known_true(source_size % group_size == 0):
        return False
    chunk_size = source_size // group_size

    for rank, piece in enumerate(pieces):
        start = get_arg_value(piece, 2, "start")
        step = get_arg_value(piece, 4, "step")
        if isinstance(start, torch.fx.Node):
            start = start.meta["val"]
        if start is None:
            start = 0
        elif isinstance(start, int) and start < 0:
            start += source_size
        if not (
            step in (None, 1)
            and statically_known_true(start == rank * chunk_size)
            and statically_known_true(_get_tensor(piece).size(dim) == chunk_size)
        ):
            return False
    return True


def find_reduce_scatter_patterns(graph: torch.fx.Graph):
    """Find matmul outputs that can fuse with downstream reduce-scatter users.

    This recognizes both the direct reduce-scatter form and slice/cat forms
    that reassemble the same tensor-parallel communication payload.
    """
    c10d = torch.ops._c10d_functional
    split_targets = [aten.split.Tensor, aten.split.sizes, aten.split_with_sizes.default]

    def reduce_scatter_template(inp: PatternExpr, users: int):
        return CallFunction(
            c10d.wait_tensor.default,
            CallFunction(
                c10d.reduce_scatter_tensor.default,
                inp,
                KeywordArg("reduce_op"),
                Ignored(),
                KeywordArg("group_name"),
                _users=users,
            ),
        )

    # Matches funcol.reduce_scatter_single with scatter_dim == 0
    zero_dim_reduce_scatter_pattern_single_user = reduce_scatter_template(
        KeywordArg("input"), users=1
    )

    # Two users will occur when the reduce-scatter result is saved for backward
    zero_dim_reduce_scatter_pattern_multi_user = reduce_scatter_template(
        KeywordArg("input"), users=2
    )

    # Matches funcol.reduce_scatter_single with scatter_dim > 0
    non_zero_dim_reduce_scatter_pattern_single_user = reduce_scatter_template(
        CallFunction(
            aten.cat.default,
            ListOf(
                CallFunction(
                    operator.getitem,
                    CallFunction(
                        split_targets,
                        KeywordArg("input"),
                        Ignored(),
                        KeywordArg("scatter_dim"),
                        _users=MULTIPLE,
                    ),
                    Ignored(),
                )
            ),
        ),
        users=1,
    )

    # Two users will occur when the reduce-scatter result is saved for backward
    non_zero_dim_reduce_scatter_pattern_multi_user = reduce_scatter_template(
        CallFunction(
            aten.cat.default,
            ListOf(
                CallFunction(
                    operator.getitem,
                    CallFunction(
                        split_targets,
                        KeywordArg("input"),
                        Ignored(),
                        KeywordArg("scatter_dim"),
                        _users=MULTIPLE,
                    ),
                    Ignored(),
                )
            ),
        ),
        users=2,
    )

    reduce_scatters = []

    def _match_slice_cat_reduce_scatter(
        wait_node: torch.fx.Node,
    ) -> _ReduceScatterMatch | None:
        if wait_node.target is not c10d.wait_tensor.default:
            return None
        reduce_scatter_node = wait_node.args[0]
        if not (
            isinstance(reduce_scatter_node, torch.fx.Node)
            and reduce_scatter_node.target is c10d.reduce_scatter_tensor.default
            and get_collective_config(reduce_scatter_node) is None
        ):
            return None
        cat_node = reduce_scatter_node.args[0]
        if not (
            isinstance(cat_node, torch.fx.Node) and cat_node.target is aten.cat.default
        ):
            return None
        cat_dim = (
            cat_node.args[1]
            if len(cat_node.args) > 1
            else cat_node.kwargs.get("dim", 0)
        )
        if cat_dim != 0:
            return None
        cat_inputs = cat_node.args[0]
        if not isinstance(cat_inputs, (list, tuple)) or len(cat_inputs) == 0:
            return None

        slice_nodes: list[torch.fx.Node] = []
        input_node = None
        scatter_dim = None
        for inp in cat_inputs:
            if not (
                isinstance(inp, torch.fx.Node)
                and inp.target is aten.slice.Tensor
                and len(inp.args) >= 2
            ):
                return None
            cur_input = inp.args[0]
            cur_dim = inp.args[1]
            if not isinstance(cur_input, torch.fx.Node) or not isinstance(cur_dim, int):
                return None
            if input_node is None:
                input_node = cur_input
                scatter_dim = cur_dim
            elif input_node is not cur_input or scatter_dim != cur_dim:
                return None
            slice_nodes.append(inp)

        if input_node is None or scatter_dim is None:
            return None
        group_name = reduce_scatter_node.kwargs.get("group_name")
        if group_name is None and len(reduce_scatter_node.args) >= 4:
            group_name = reduce_scatter_node.args[3]
        reduce_op = reduce_scatter_node.kwargs.get("reduce_op")
        if reduce_op is None and len(reduce_scatter_node.args) >= 2:
            reduce_op = reduce_scatter_node.args[1]
        if group_name is None or reduce_op is None:
            return None
        group_size = get_arg_value(reduce_scatter_node, 2, "group_size")
        if not _is_rank_ordered_partition(slice_nodes, scatter_dim, group_size):
            return None

        return _ReduceScatterMatch(
            match=[*slice_nodes, cat_node, reduce_scatter_node, wait_node],
            input_node=input_node,
            reduce_scatter_node=reduce_scatter_node,
            wait_tensor_node=wait_node,
            reduce_op=cast(str, reduce_op),
            scatter_dim=scatter_dim,
            group_name=cast("torch.distributed.distributed_c10d.GroupName", group_name),
        )

    def _match_split_cat_reduce_scatter(
        wait_node: torch.fx.Node,
    ) -> _ReduceScatterMatch | None:
        for pattern in (
            non_zero_dim_reduce_scatter_pattern_single_user,
            non_zero_dim_reduce_scatter_pattern_multi_user,
        ):
            match = pattern.match(wait_node)
            if isinstance(match, Match):
                break
        else:
            return None

        reduce_scatter_node = match.nodes[-2]
        cat_node = cast(torch.fx.Node, reduce_scatter_node.args[0])
        if not _is_rank_ordered_partition(
            cast("list[torch.fx.Node]", cat_node.args[0]),
            match.kwargs["scatter_dim"],
            get_arg_value(reduce_scatter_node, 2, "group_size"),
        ):
            return None

        return _ReduceScatterMatch(
            match=match,
            input_node=match.kwargs["input"],
            reduce_scatter_node=reduce_scatter_node,
            wait_tensor_node=wait_node,
            reduce_op=match.kwargs["reduce_op"],
            scatter_dim=match.kwargs["scatter_dim"],
            group_name=match.kwargs["group_name"],
        )

    for node in reversed(graph.nodes):
        if node.target == c10d.wait_tensor.default:
            if rs_match := _match_slice_cat_reduce_scatter(node):
                reduce_scatters.append(rs_match)
            elif rs_match := _match_split_cat_reduce_scatter(node):
                reduce_scatters.append(rs_match)
            elif match := zero_dim_reduce_scatter_pattern_single_user.match(node):
                if not isinstance(match, Match):
                    raise AssertionError(f"expected a Match, got {type(match)}")
                reduce_scatters.append(
                    _ReduceScatterMatch(
                        match=match,
                        input_node=match.kwargs["input"],
                        reduce_scatter_node=match.nodes[0],
                        wait_tensor_node=node,
                        reduce_op=match.kwargs["reduce_op"],
                        scatter_dim=0,
                        group_name=match.kwargs["group_name"],
                    )
                )
            elif match := zero_dim_reduce_scatter_pattern_multi_user.match(node):
                if not isinstance(match, Match):
                    raise AssertionError(f"expected a Match, got {type(match)}")
                reduce_scatters.append(
                    _ReduceScatterMatch(
                        match=match,
                        input_node=match.kwargs["input"],
                        reduce_scatter_node=match.nodes[0],
                        wait_tensor_node=node,
                        reduce_op=match.kwargs["reduce_op"],
                        scatter_dim=0,
                        group_name=match.kwargs["group_name"],
                    )
                )
    # symm_mem fused ops can't carry a collective config.
    return [
        rs
        for rs in reversed(reduce_scatters)
        if get_collective_config(rs.reduce_scatter_node) is None
    ]


@dataclass
class _Matmul:
    nodes: list[torch.fx.Node]
    arg_ancestor_nodes: OrderedSet[torch.fx.Node] = field(init=False)
    A_node: torch.fx.Node
    B_node: torch.fx.Node
    pre_mm_reshape: torch.fx.Node | None
    post_mm_reshape: torch.fx.Node | None

    def __post_init__(self):
        if len(self.nodes) not in (1, 3):
            raise AssertionError(f"expected 1 or 3 nodes, got {len(self.nodes)}")
        if len(self.nodes) == 1:
            if self.nodes[0].target not in (aten.mm.default, aten._scaled_mm.default):
                raise AssertionError(
                    f"expected mm or _scaled_mm, got {self.nodes[0].target}"
                )
        else:
            if self.nodes[0].target is not aten.reshape.default:
                raise AssertionError(f"expected reshape, got {self.nodes[0].target}")
            if self.nodes[1].target not in (aten.mm.default, aten._scaled_mm.default):
                raise AssertionError(
                    f"expected mm or _scaled_mm, got {self.nodes[1].target}"
                )
            if self.nodes[2].target is not aten.reshape.default:
                raise AssertionError(f"expected reshape, got {self.nodes[2].target}")
        self.arg_ancestor_nodes = _find_ancestors(self.B_node)

    def replace_with(self, new_node: torch.fx.Node) -> None:
        """
        Replace the matmul with the new node.
        """
        graph = new_node.graph

        # For 2D-matmuls, we simply replace the mm node with `new_node`.
        if len(self.nodes) == 1:
            mm_node = self.nodes[0]
            if mm_node.target not in (aten.mm.default, aten._scaled_mm.default):
                raise AssertionError(f"expected mm or _scaled_mm, got {mm_node.target}")
            mm_node.replace_all_uses_with(new_node)
            return

        # An ND-matmul is reshape -> mm -> reshape sequence. We first replace
        # the second reshape node with `new_node`. Then, we ensure that the
        # original mm node in the sequence ends up with zero users by replacing
        # it with a reverse reshape of `new_node`.
        graph = new_node.graph
        if len(self.nodes) != 3:
            raise AssertionError(f"expected 3 nodes, got {len(self.nodes)}")
        mm_node = self.nodes[1]
        output_reshape_node = self.nodes[2]

        if mm_node.target not in (aten.mm.default, aten._scaled_mm.default):
            raise AssertionError(f"expected mm or _scaled_mm, got {mm_node.target}")
        if output_reshape_node.target is not aten.reshape.default:
            raise AssertionError(f"expected reshape, got {output_reshape_node.target}")

        output_reshape_node.replace_all_uses_with(new_node)
        if len(mm_node.users) > 1:
            with graph.inserting_after(new_node):
                new_mm_node = graph.call_function(
                    aten.reshape.default,
                    args=(new_node, list(_get_tensor(mm_node).shape)),
                )
            mm_node.replace_all_uses_with(new_mm_node)

    def erase(self) -> None:
        for node in reversed(self.nodes):
            if len(node.users) == 0:
                node.graph.erase_node(node)

    @classmethod
    def from_match(cls, match: list[torch.fx.Node]) -> "_Matmul":
        if len(match) not in (1, 3):
            raise AssertionError(f"expected 1 or 3 nodes, got {len(match)}")
        if match[0].target not in (
            aten.mm.default,
            aten.reshape.default,
        ):
            raise AssertionError(f"expected mm or reshape, got {match[0].target}")
        mm_node = match[0] if len(match) == 1 else match[1]
        return _Matmul(
            nodes=match,
            A_node=cast("torch.fx.Node", match[0].args[0]),
            B_node=cast("torch.fx.Node", mm_node.args[1]),
            # _Matmul handles reshapes via custom graph manipulation logic, see `replace_with()` method.
            # TODO: explore unifying the _Matmul and _ScaledMatmul approaches to handling reshapes.
            pre_mm_reshape=None,
            post_mm_reshape=None,
        )


@dataclass
class _ScaledMatmul(_Matmul):
    A_scale_node: torch.fx.Node
    B_scale_node: torch.fx.Node
    scaling_type: ScalingType
    bias_node: torch.fx.Node | None
    out_dtype: torch.dtype | None
    use_fast_accum: bool
    pre_mm_reshape: torch.fx.Node | None
    post_mm_reshape: torch.fx.Node | None

    def __post_init__(self):
        super().__post_init__()
        self.arg_ancestor_nodes |= _find_ancestors(self.A_scale_node)
        self.arg_ancestor_nodes |= _find_ancestors(self.B_scale_node)

    @classmethod
    def from_match(cls, match: list[torch.fx.Node]) -> "_ScaledMatmul":
        if len(match) not in (1, 3):
            raise AssertionError(f"expected 1 or 3 nodes, got {len(match)}")
        if match[0].target not in (
            aten._scaled_mm.default,
            aten.reshape.default,
        ):
            raise AssertionError(
                f"expected _scaled_mm or reshape, got {match[0].target}"
            )

        def get_arg(node: torch.fx.Node, idx: int, default: Any) -> Any:
            if idx >= len(node.args):
                return default
            return node.args[idx]

        # Use mm_node with 2D args for both A and B, even if this is a "reshape -> mm -> reshape" pattern.
        # We will store the reshapes in pre_mm_reshape and post_mm_reshape, to be referenced later to
        # produce the correct output shapes, reduce-scatter along the correct dimensions, etc.
        is_reshape_mm_reshape_pattern = match[0].target is aten.reshape.default
        mm_node = match[1] if is_reshape_mm_reshape_pattern else match[0]
        pre_mm_reshape = match[0] if is_reshape_mm_reshape_pattern else None
        post_mm_reshape = match[-1] if is_reshape_mm_reshape_pattern else None
        A_node = cast("torch.fx.Node", mm_node.args[0])
        B_node = cast("torch.fx.Node", mm_node.args[1])
        A_scale_node = cast("torch.fx.Node", mm_node.args[2])
        B_scale_node = cast("torch.fx.Node", mm_node.args[3])
        scaling_type = _infer_scaled_mm_scaling_types(mm_node)[0]
        if scaling_type is None:
            raise AssertionError(f"from_match on an unfusible _scaled_mm: {mm_node}")

        return _ScaledMatmul(
            nodes=match,
            A_node=A_node,
            B_node=B_node,
            A_scale_node=A_scale_node,
            B_scale_node=B_scale_node,
            scaling_type=scaling_type,
            bias_node=get_arg(mm_node, 4, None),
            out_dtype=get_arg(mm_node, 6, None),
            use_fast_accum=get_arg(mm_node, 7, False),
            pre_mm_reshape=pre_mm_reshape,
            post_mm_reshape=post_mm_reshape,
        )


def _find_reshape_mm_reshape(node: torch.fx.Node) -> list[_Matmul]:
    if node.target != aten.reshape.default:
        return []

    matches = []
    for mm_node in node.users:
        if mm_node.target not in (aten.mm.default, aten._scaled_mm.default):
            continue
        if _is_unfusible_scaled_mm(mm_node):
            continue
        for reshape_node in mm_node.users:
            if reshape_node.target != aten.reshape.default:
                continue

            # Since the reshape -> mm -> reshape pattern would be subsumed into
            # the fused op, we only match the patterns where the shape of the
            # second reshape is matches the mm result produced by the fused op.
            matmul_input_node = cast("torch.fx.Node", node.args[0])
            B_node = cast("torch.fx.Node", mm_node.args[1])
            matmul_out_shape = torch.Size(
                [
                    *_get_tensor(matmul_input_node).shape[:-1],
                    _get_tensor(B_node).shape[-1],
                ]
            )
            if _get_tensor(reshape_node).shape != matmul_out_shape:
                continue
            matches.append([node, mm_node, reshape_node])
            # If for some rare reason mm_node is being reshaped by two
            # different reshape nodes, we only include mm_node once in the
            # parsing result.
            break

    matmuls = []
    for match in matches:
        mm_node = match[1]
        if mm_node.target is aten.mm.default:
            matmul = _Matmul.from_match(match)
            matmuls.append(matmul)
        elif mm_node.target is aten._scaled_mm.default:
            matmul = _ScaledMatmul.from_match(match)
            matmuls.append(matmul)
        else:
            raise AssertionError(
                "Expect the node's target to be either aten.mm.default or "
                f"aten._scaled_mm.default. Got {mm_node.target}."
            )
    return matmuls


def _find_consumer_matmuls(node: torch.fx.Node) -> list[_Matmul]:
    """
    Find the matmuls that use `node` as the lhs argument.
    """
    matmuls = []
    for user in node.users:
        # ND matmuls
        if user.target is aten.reshape.default:
            matmuls.extend(_find_reshape_mm_reshape(user))
        # 2D matmuls
        elif user.target is aten.mm.default:
            matmul = _Matmul.from_match(match=[user])
            matmuls.append(matmul)
        elif user.target is aten._scaled_mm.default:
            if _is_unfusible_scaled_mm(user):
                continue
            matmul = _ScaledMatmul.from_match([user])
            matmuls.append(matmul)
    return matmuls


def _get_fusible_all_gather_matmuls(
    all_gather: _AllGatherMatch,
) -> list[_Matmul]:
    """Return the consumer matmuls accepted by all-gather fusion."""

    shard_node = all_gather.shard_node
    gather_dim = all_gather.gather_dim
    last_dim = _is_last_dim(_get_tensor(shard_node), gather_dim)
    if last_dim and _get_tensor(shard_node).shape[-1] < 1024:
        return []

    matmuls = [
        matmul
        for matmul in _find_consumer_matmuls(all_gather.res_node)
        if all_gather.res_node not in matmul.arg_ancestor_nodes
    ]
    if len(matmuls) == 0 or len(OrderedSet(map(type, matmuls))) != 1:
        return []
    if last_dim and len(all_gather.res_node.users) > len(matmuls):
        return []
    if last_dim and isinstance(matmuls[0], _ScaledMatmul):
        return []
    if isinstance(matmuls[0], _ScaledMatmul):
        # The fused op takes a single A scale and a single scaling type for every B.
        scaled_matmuls = cast("list[_ScaledMatmul]", matmuls)
        if (
            len(OrderedSet((m.A_scale_node, m.scaling_type) for m in scaled_matmuls))
            != 1
        ):
            return []
    return matmuls


def _insert_fused_all_gather_matmul(
    graph: torch.fx.Graph,
    matmuls: list[_Matmul],
    shard_node: torch.fx.Node,
    gather_dim: int,
    group_name: "torch.distributed.distributed_c10d.GroupName",
) -> torch.fx.Node:
    mm_types = OrderedSet(map(type, matmuls))
    if len(mm_types) != 1:
        raise AssertionError(f"expected exactly one matmul type, got {len(mm_types)}")
    mm_type = next(iter(mm_types))
    if mm_type == _Matmul:
        B_nodes = [matmul.B_node for matmul in matmuls]
        return graph.call_function(
            torch.ops.symm_mem.fused_all_gather_matmul.default,
            args=(shard_node, B_nodes, gather_dim, group_name),
            kwargs={"return_A": True},
        )
    elif mm_type == _ScaledMatmul:
        scaled_matmuls = cast("list[_ScaledMatmul]", matmuls)
        # One scaling type for all matmuls (_get_fusible_all_gather_matmuls), and
        # _is_unfusible_scaled_mm requires B's scaling type to match A's.
        scaling_type = scaled_matmuls[0].scaling_type.value
        no_swizzle = SwizzleType.NO_SWIZZLE.value
        return graph.call_function(
            torch.ops.symm_mem.fused_all_gather_scaled_matmul.default,
            args=(
                shard_node,
                [matmul.B_node for matmul in scaled_matmuls],
                scaled_matmuls[0].A_scale_node,
                scaling_type,
                no_swizzle,
                [matmul.B_scale_node for matmul in scaled_matmuls],
                scaling_type,
                no_swizzle,
                gather_dim,
                group_name,
                [matmul.bias_node for matmul in scaled_matmuls],
                [matmul.out_dtype for matmul in scaled_matmuls],
                [matmul.use_fast_accum for matmul in scaled_matmuls],
            ),
        )
    else:
        raise AssertionError(f"Unexpected matmul match type: {mm_type}")


def fuse_all_gather_matmul(all_gather: _AllGatherMatch) -> None:
    """
    Fused the pattern

        A = all_gather_single(A_shard, gather_dim, group_name)
        C_0 = torch.matmul(A, B_0)
        C_1 = torch.matmul(A, B_1)
        C_2 = torch.matmul(A, B_2)
        ...

    into

        A, Cs = torch.ops.symm_mem.fused_all_gather_matmul(
            A_shard, [B_0, B_1, B_2, ...], gather_dim, group_name,
        )
    """
    if not (
        torch.distributed.is_available()
        and (
            torch.distributed.is_nccl_available()
            or torch.distributed.is_xccl_available()
        )
    ):
        return

    from torch.distributed._symmetric_memory import (
        is_symm_mem_enabled_for_group,
        restride_A_shard_for_fused_all_gather_matmul,
    )

    shard_node, ag_node, gather_dim, group_name = (
        all_gather.shard_node,
        all_gather.ag_node,
        all_gather.gather_dim,
        all_gather.group_name,
    )

    if not is_symm_mem_enabled_for_group(group_name):
        return

    matmuls = _get_fusible_all_gather_matmuls(all_gather)
    if not matmuls:
        return

    # Fuse the all_gather_single with the eligible matmuls
    graph = ag_node.graph
    with graph.inserting_before(ag_node):
        if not _is_last_dim(_get_tensor(shard_node), gather_dim):
            if "val" in shard_node.meta:
                restrided = restride_A_shard_for_fused_all_gather_matmul(
                    _get_tensor(shard_node),
                    gather_dim,
                )
                shard_node = graph.call_function(
                    inductor_prims.force_stride_order,
                    args=(shard_node, restrided.stride()),
                )

        fused_node = _insert_fused_all_gather_matmul(
            graph, matmuls, shard_node, gather_dim, group_name
        )
        new_ag_node = graph.call_function(
            operator.getitem,
            args=(fused_node, 0),
        )
        new_out_nodes = graph.call_function(
            operator.getitem,
            args=(fused_node, 1),
        )
        for idx, matmul in enumerate(matmuls):
            new_out_node = graph.call_function(
                operator.getitem,
                args=(new_out_nodes, idx),
            )
            matmul.replace_with(new_out_node)
            matmul.erase()
        all_gather.replace_with(new_ag_node)
        all_gather.erase()

        # If the new_ag_node has no users, we tell the fused op to not return
        # it. This creates more optimization opportunities.
        if len(new_ag_node.users) == 0:
            graph.erase_node(new_ag_node)
            kwargs = dict(fused_node.kwargs)
            if "return_A" in kwargs:
                kwargs["return_A"] = False
                fused_node.kwargs = kwargs

    # Raise ancestors of non-A args that are topologically ordered between
    # ag_res_node and the matmul above fused_node.
    order = {node: idx for idx, node in enumerate(graph.nodes)}
    nodes_to_raise = sorted(
        OrderedSet(x for matmul in matmuls for x in matmul.arg_ancestor_nodes),
        key=lambda x: order[x],
    )
    for node in nodes_to_raise:
        if order[node] > order[fused_node]:
            fused_node.prepend(node)


def _scatter_dim_after_reshape(
    reshape_node: torch.fx.Node, orig_scatter_dim: int
) -> int:
    """
    Given a reshape node and the original scatter dim for the target tensor,
    returns the new scatter dim for the reshaped tensor.
    """
    # if there was no pre-mm reshape, scatter dim will not change.
    if not reshape_node:
        return orig_scatter_dim

    reshape_op_output_tensor = _get_tensor(reshape_node)
    if reshape_op_output_tensor.ndim != 2:
        raise AssertionError("reshape must produce 2D tensor for scaled_mm")

    if len(reshape_node.args) < 1:
        raise AssertionError("reshape node must have at least 1 arg")
    input_tensor_node = cast(torch.fx.Node, reshape_node.args[0])
    reshape_op_input_tensor = _get_tensor(input_tensor_node)
    if reshape_op_input_tensor.ndim <= reshape_op_output_tensor.ndim:
        raise AssertionError("reshape must be from 3D+ to 2D")

    # Note: for a N-D tensor to be reshaped into 2D, either the leading dims or ending dims must
    # be collapsed to a single dim. First determine which of these happened.
    input_shape = reshape_op_input_tensor.shape
    output_shape = reshape_op_output_tensor.shape
    leading_dims_collapsed = output_shape[0] == prod(input_shape[:-1])

    # Case 1: scatter dim 0 always maps to 0 after any reshape from 3D+ to 2D, regardless if
    # leading dims or ending dims were collapsed.
    if orig_scatter_dim == 0:
        return 0

    # Case 2: scatter dim "ndim-1" always maps to 1 after any reshape from 3D+ to 2D, regardless if
    # leading dims or ending dims were collapsed.
    if orig_scatter_dim == reshape_op_input_tensor.ndim - 1:
        return 1

    # Case 3: scatter dim was one of the middle dims (between 0 and ndim-1).
    # if the leading dims were collapsed, the new scatter dim will be 0.
    # if the ending dims were collapsed, the new scatter dim will be 1.
    return 0 if leading_dims_collapsed else 1


def _find_producer_matmul(node: torch.fx.Node) -> _Matmul | None:
    """
    Returns producer matmul node if found, otherwise returns None.
    """
    if node.target is aten.mm.default:
        return _Matmul.from_match(match=[node])
    elif node.target is aten._scaled_mm.default:
        if _is_unfusible_scaled_mm(node):
            return None
        return _ScaledMatmul.from_match(match=[node])
    elif node.target is aten.reshape.default:
        reshape_node_1 = node

        mm_node = reshape_node_1.args[0]
        if not isinstance(mm_node, torch.fx.Node):
            raise AssertionError(f"expected an fx Node, got {type(mm_node)}")
        if mm_node.target not in (aten.mm.default, aten._scaled_mm.default):
            return None
        if _is_unfusible_scaled_mm(mm_node):
            return None

        reshape_node_0 = mm_node.args[0]
        if not isinstance(reshape_node_0, torch.fx.Node):
            raise AssertionError(f"expected an fx Node, got {type(reshape_node_0)}")
        if reshape_node_0.target != aten.reshape.default:
            return None

        if mm_node.target is aten.mm.default:
            return _Matmul.from_match(match=[reshape_node_0, mm_node, reshape_node_1])
        elif mm_node.target is aten._scaled_mm.default:
            return _ScaledMatmul.from_match(
                match=[reshape_node_0, mm_node, reshape_node_1]
            )
    return None


def _get_fusible_reduce_scatter_matmul(
    reduce_scatter: _ReduceScatterMatch,
) -> _Matmul | None:
    """Return the producer matmul accepted by reduce-scatter fusion."""

    input_node = reduce_scatter.input_node
    matmul = _find_producer_matmul(input_node)
    if matmul is None:
        return None

    match_nodes = (
        reduce_scatter.match.nodes
        if isinstance(reduce_scatter.match, Match)
        else reduce_scatter.match
    )
    if len(input_node.users) != 1 and not all(
        user in match_nodes for user in input_node.users
    ):
        return None
    if _is_last_dim(_get_tensor(input_node), reduce_scatter.scatter_dim) and isinstance(
        matmul, _ScaledMatmul
    ):
        return None
    if reduce_scatter.wait_tensor_node in matmul.arg_ancestor_nodes:
        return None
    return matmul


def _insert_fused_matmul_reduce_scatter(
    graph: torch.fx.Graph,
    matmul: _Matmul,
    reduce_op: str,
    orig_scatter_dim: int,
    group_name: "torch.distributed.distributed_c10d.GroupName",
    scatter_dim_after_reshape: int,  # only used for reshape -> scaled_mm -> reshape pattern
    output_shape: list[int],  # only used for reshape -> scaled_mm -> reshape pattern
) -> torch.fx.Node:
    if type(matmul) is _Matmul:
        return graph.call_function(
            torch.ops.symm_mem.fused_matmul_reduce_scatter.default,
            args=(
                matmul.A_node,
                matmul.B_node,
                reduce_op,
                orig_scatter_dim,
                group_name,
            ),
        )
    elif type(matmul) is _ScaledMatmul:
        return graph.call_function(
            torch.ops.symm_mem.fused_scaled_matmul_reduce_scatter.default,
            args=(
                matmul.A_node,
                matmul.B_node,
                matmul.A_scale_node,
                matmul.scaling_type.value,
                SwizzleType.NO_SWIZZLE.value,
                matmul.B_scale_node,
                matmul.scaling_type.value,
                SwizzleType.NO_SWIZZLE.value,
                reduce_op,
                orig_scatter_dim,
                scatter_dim_after_reshape,
                group_name,
                output_shape,
                matmul.bias_node,
                matmul.out_dtype,
                matmul.use_fast_accum,
            ),
        )
    else:
        raise AssertionError(f"Unexpected matmul match type: {type(matmul)}")


def fuse_matmul_reduce_scatter(reduce_scatter: _ReduceScatterMatch) -> None:
    """
    Fused the pattern

        reduce_scatter_single(A @ B, scatter_dim, group_name)

    into

        torch.ops.symm_mem.fused_matmul_reduce_scatter(
            A, B, scatter_dim, group_name,
        )

    Returns boolean indicating if fusion was successful or not.
    """
    if not (
        torch.distributed.is_available()
        and (
            torch.distributed.is_nccl_available()
            or torch.distributed.is_xccl_available()
        )
    ):
        return

    from torch.distributed._symmetric_memory import (
        is_symm_mem_enabled_for_group,
        restride_A_for_fused_matmul_reduce_scatter,
    )

    (
        rs_wait_tensor_node,
        reduce_op,
        orig_scatter_dim,
        group_name,
    ) = (
        reduce_scatter.wait_tensor_node,
        reduce_scatter.reduce_op,
        reduce_scatter.scatter_dim,
        reduce_scatter.group_name,
    )

    if not is_symm_mem_enabled_for_group(group_name):
        return

    matmul = _get_fusible_reduce_scatter_matmul(reduce_scatter)
    if matmul is None:
        log.debug(
            "no fusible producer matmul found for reduce scatter, skipping fusion"
        )
        return

    # We need to track 3 values for the fused scaled mm reduce scatter implementation:
    #   1. The scatter dim before the reshape, which was assigned using the original (a,b,c) @ (c,d) = (a,b,d) dims.
    #   2. The scatter dim after the reshape, to use when we are doing the 2D (a*b,c) @ (c,d) = (a,b,d) scaled mm op.
    #   3. Store expected potentially 3D+ mm output shape, so we can reshape the 2D mm output to the intended
    #      3D+ shape before applying reduce-scatter, and to prevent shape errors with subsequent ops.

    # If 'A' was reshaped from 3D+ -> 2D for the mm, we need to determine the new scattter dim after the reshape
    # for the fused matmul reduce scatter implementation to use.
    if matmul.pre_mm_reshape:
        scatter_dim_after_maybe_reshape = _scatter_dim_after_reshape(
            matmul.pre_mm_reshape, orig_scatter_dim
        )
    else:
        scatter_dim_after_maybe_reshape = orig_scatter_dim

    # If the 2D mm output was reshaped from 2D -> 3D+, we need to store the intended output shape for the
    # fused matmul reduce scatter implementation to use.
    if matmul.post_mm_reshape:
        output_shape = list(_get_tensor(matmul.post_mm_reshape).shape)
    else:
        A_orig_shape = list(_get_tensor(matmul.A_node).shape)
        B_shape = list(_get_tensor(matmul.B_node).shape)
        output_shape = [*A_orig_shape[:-1], B_shape[-1]]

    graph = rs_wait_tensor_node.graph
    with graph.inserting_before(rs_wait_tensor_node):
        # Restride A tensor before fused op, for optimal perf in fused matmul reduce scatter
        if "val" in matmul.A_node.meta:
            restrided = restride_A_for_fused_matmul_reduce_scatter(
                _get_tensor(matmul.A_node),
                scatter_dim_after_maybe_reshape,
            )
            matmul.A_node = graph.call_function(
                inductor_prims.force_stride_order,
                args=(matmul.A_node, restrided.stride()),
            )

        # Replace matched subgraph with fused matmul reduce scatter node
        fused_node = _insert_fused_matmul_reduce_scatter(
            graph,
            matmul,
            reduce_op,
            orig_scatter_dim,
            group_name,
            scatter_dim_after_maybe_reshape,
            output_shape,
        )
        reduce_scatter.replace_with(fused_node)
        reduce_scatter.erase()
        matmul.erase()

    order = {node: idx for idx, node in enumerate(graph.nodes)}
    nodes_to_raise = sorted(
        matmul.arg_ancestor_nodes,
        key=lambda x: order[x],
    )
    for node in nodes_to_raise:
        if order[node] > order[fused_node]:
            fused_node.prepend(node)

    log.debug("successfully fused matmul reduce scatter")


def _get_node_to_ancestors(
    graph: torch.fx.Graph,
) -> dict[torch.fx.Node, OrderedSet[torch.fx.Node]]:
    """
    Compute the ancestors for all nodes in a graph.
    """
    node_to_ancestors = defaultdict(OrderedSet[torch.fx.Node])  # type: ignore[var-annotated]
    for node in graph.nodes:
        node_to_ancestors[node] = OrderedSet(node.all_input_nodes)
        for dep in node.all_input_nodes:
            node_to_ancestors[node] |= node_to_ancestors[dep]

    return node_to_ancestors


def _get_collective_to_overlappable_nodes(
    graph: torch.fx.Graph,
) -> dict[torch.fx.Node, list[torch.fx.Node]]:
    """
    For each collective in the graph, find nodes that are neither ancestors nor
    descendants of the collective.
    """

    def is_collective(node) -> bool:
        # Only consider all-gather and reduce-scatter in the context of
        # micro-pipeline TP.
        return node.target in [
            torch.ops._c10d_functional.all_gather_into_tensor.default,
            torch.ops._c10d_functional.reduce_scatter_tensor.default,
        ]

    node_to_ancestors = _get_node_to_ancestors(graph)
    collective_to_overlappable_nodes = defaultdict(list)
    for node in graph.nodes:
        if not is_collective(node):
            continue
        for x in graph.nodes:
            if (
                node not in node_to_ancestors[x]
                and x not in node_to_ancestors[node]
                and x.op == "call_function"
            ):
                collective_to_overlappable_nodes[node].append(x)

    return collective_to_overlappable_nodes


def _get_unexposed_collectives(graph: torch.fx.Graph) -> list[torch.fx.Node]:
    """
    Find all unexposed collectives in the graph.

    Because we don't have the runtime estimate, this function is a rough
    estimation using the following strong/hand-wavy assumptions:

    - Only a predefined set of "compute intensive" operation can hide a collective.
    - Any "compute intensive" operation can hide exactly one collective.
    """

    def _is_compute_intensive(node: torch.fx.Node) -> bool:
        return node.target is torch.ops.aten.mm.default

    collective_to_overlapping_candidates = defaultdict(list)
    available_nodes = OrderedSet[torch.fx.Node]()
    collective_to_overlappable_nodes = _get_collective_to_overlappable_nodes(graph)
    for collective, overlappable_nodes in collective_to_overlappable_nodes.items():
        candidates = [x for x in overlappable_nodes if _is_compute_intensive(x)]
        collective_to_overlapping_candidates[collective] = candidates
        available_nodes.update(candidates)

    unexposed_collectives = []
    for (
        collective,
        overlapping_candidates,
    ) in collective_to_overlapping_candidates.items():
        # Each collective consumes exactly one overlapping candidate
        for x in overlapping_candidates:
            if x in available_nodes:
                unexposed_collectives.append(collective)
                available_nodes.remove(x)
                break
    return unexposed_collectives


def _get_micro_pipeline_tp_patterns(
    graph: torch.fx.Graph,
) -> tuple[list[_AllGatherMatch], list[_ReduceScatterMatch]]:
    all_gathers = find_all_gather_patterns(graph)
    reduce_scatters = find_reduce_scatter_patterns(graph)

    # When a collective can be hidden through either simple overlapping or
    # micro-pipeline TP, we prefer simple overlapping to avoid the overhead
    # associated with decomposition. If reorder_for_compute_comm_overlap is
    # enabled, we identify collectives that can be hidden through simple
    # overlapping and exclude them from micro-pipeline TP candidates.
    if config.reorder_for_compute_comm_overlap:
        unexposed_collectives = _get_unexposed_collectives(graph)
        all_gathers = [x for x in all_gathers if x.ag_node not in unexposed_collectives]
        reduce_scatters = [
            x
            for x in reduce_scatters
            if x.reduce_scatter_node not in unexposed_collectives
        ]
    return all_gathers, reduce_scatters


def micro_pipeline_tp_pass(graph: torch.fx.Graph):
    all_gathers, reduce_scatters = _get_micro_pipeline_tp_patterns(graph)

    if not all_gathers and not reduce_scatters:
        log.warning(
            "async TP found no matching all-gather/reduce-scatter patterns for fusion"
        )

    for all_gather in all_gathers:
        fuse_all_gather_matmul(all_gather)

    for reduce_scatter in reduce_scatters:
        fuse_matmul_reduce_scatter(reduce_scatter)
