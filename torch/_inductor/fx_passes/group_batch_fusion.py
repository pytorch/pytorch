# mypy: allow-untyped-defs
import collections
import logging
import operator
from collections import OrderedDict
from collections.abc import Iterable, Iterator, Set as AbstractSet
from typing import Any

import torch
from torch._dynamo.utils import counters, is_node_meta_valid
from torch._higher_order_ops.user_kernel_hop import is_user_kernel_functional_hop
from torch._logging import trace_structured, warning_once
from torch.fx.experimental.symbolic_shapes import (
    find_symbol_binding_fx_nodes,
    free_symbols,
    statically_known_true,
)
from torch.fx.operator_schemas import normalize_function
from torch.fx.passes.graph_transform_observer import GraphTransformObserver
from torch.fx.passes.reinplace import _get_view_type, _is_view_op, _ViewType
from torch.utils import _pytree as pytree
from torch.utils._ordered_set import OrderedSet

from .. import config
from ..pattern_matcher import (
    _common_custom_context,
    _merge_custom_context,
    CallFunctionVarArgs,
    CallMethodVarArgs,
    compute_mutation_region_ids,
    get_arg_value,
    get_mutation_region_id,
    MatchResult,
    stable_topological_sort,
)
from ..utils import get_dtype_size, is_bf16x9_matmul, OPTIMUS_EXCLUDE_POST_GRAD
from .pad_mm import _pad_pass_measured, get_alignment_size_dtype


try:
    # importing this will register fbgemm lowerings for inductor
    import deeplearning.fbgemm.fbgemm_gpu.fb.inductor_lowerings  # noqa: F401

    has_fbgemm = True
except Exception:
    has_fbgemm = False

aten = torch.ops.aten

log = logging.getLogger(__name__)

DEFAULT_BETA = 1
DEFAULT_ALPHA = 1

MIN_FUSE_SET_SIZE = 5
MAX_FUSE_SET_SIZE = 300
MAX_FUSE_SEARCH_DEPTH = 5
# The maximum tensor size that can go into the fusion group
MAX_FUSE_TENSOR_SIZE_GROUP_LINEAR = 4096
# Whether we only fuse nodes with same parent node
FUSE_NODES_WITH_SAME_PARENT = False
# Whether we enable the add broadcast in batch linear
SHAPE_BROADCAST_BATCH_LINEAR = False
# Whether we enable the fuse nodes with same users
Fuse_NODES_WITH_SAME_USERS = False

# exclude these nodes from BFS
# excluding get item improves optimizer compilation time by 60s
SEARCH_EXCLUSIONS = OrderedSet([operator.getitem])


default_graph_search_options = {
    "min_fuse_set_size": MIN_FUSE_SET_SIZE,
    "max_fuse_set_size": MAX_FUSE_SET_SIZE,
    "max_fuse_search_depth": MAX_FUSE_SEARCH_DEPTH,
    "max_fuse_tensor_size_group_linear": MAX_FUSE_TENSOR_SIZE_GROUP_LINEAR,
    "fuse_nodes_with_same_parent": FUSE_NODES_WITH_SAME_PARENT,
    "shape_broadcast_batch_linear": SHAPE_BROADCAST_BATCH_LINEAR,
    "fuse_nodes_with_same_users": Fuse_NODES_WITH_SAME_USERS,
}

graph_search_options = default_graph_search_options


def _normalize_devices(
    devices: object, context: str = "devices"
) -> OrderedSet[str] | None:
    if devices is None:
        return None
    if isinstance(devices, (str, torch.device)):
        devices = (devices,)
    if not isinstance(devices, (list, tuple, AbstractSet, OrderedSet)):
        raise ValueError(
            f"{context}: invalid devices {devices!r}: expected a device type, a "
            "torch.device, or a sequence of them"
        )
    normalized = OrderedSet()
    for device in devices:
        if isinstance(device, torch.device):
            normalized.add(device.type)
        elif isinstance(device, str):
            for part in device.split(","):
                part = part.strip()
                if not part:
                    raise ValueError(f"{context}: empty device in {device!r}")
                normalized.add(part.split(":", 1)[0])
        else:
            raise ValueError(
                f"{context}: invalid devices entry {device!r}: expected a device "
                "type or torch.device"
            )
    return normalized


def update_stack_example_value(node, metadata, dim=0, op=torch.stack):
    """
    Update the example value of the node in the graph to enable followup split cat opt.
    """
    if node is not None and hasattr(node, "meta"):
        if op is torch.stack:
            example_value = torch.stack(metadata, dim=dim)
        elif op is torch.unbind:
            example_value = torch.unbind(metadata, dim=dim)  # type: ignore[assignment]
        else:
            return
        node.meta["example_value"] = example_value


def update_pointwise_example_value(pointwise_node, input, other, op):
    """
    Update the example value of the add node in the graph to enable followup split cat opt.
    """
    if pointwise_node is not None and hasattr(pointwise_node, "meta"):
        if op is torch.add:
            example_value = torch.add(input, other)
        elif op is torch.mul:
            example_value = torch.mul(input, other)
        else:
            return
        pointwise_node.meta["example_value"] = example_value


class GroupBatchFusionBase:
    def __init__(self, **kwargs) -> None:
        self.graph_search_options = kwargs.pop(
            "graph_search_options", default_graph_search_options
        )

    def match(self, node):
        raise NotImplementedError("match called on base")

    def fuse(self, graph, subset):
        """
        Fuse the subset. A subclass may return False to decline the subset
        without fusing; apply_group_batch_fusion then leaves it alone.
        """
        raise NotImplementedError("fuse called on base")


PRE_GRAD_FUSIONS: dict[str, GroupBatchFusionBase] = {}
POST_GRAD_FUSIONS: dict[str, GroupBatchFusionBase] = {}

# Fusions whose option moved from pre_grad_fusion_options to
# post_grad_fusion_options. The old key keeps working by forwarding the option
# to the post-grad pass; see group_batch_fusion_passes.
_PRE_GRAD_OPTIONS_FORWARDED_TO_POST_GRAD = OrderedSet(["batch_linear_lhs"])


def register_fusion(name: str, pre_grad=True):
    def decorator(fusion_cls: GroupBatchFusionBase):
        if pre_grad:
            PRE_GRAD_FUSIONS[name] = fusion_cls
        else:
            POST_GRAD_FUSIONS[name] = fusion_cls
        return fusion_cls

    return decorator


def list_group_batch_fusions(pre_grad=True) -> list[str]:
    if pre_grad:
        return list(PRE_GRAD_FUSIONS.keys())
    else:
        return list(POST_GRAD_FUSIONS.keys())


def decompose_stack(graph: torch.fx.GraphModule, input_tensors: list[Any]) -> Any:
    unsqueezed_inputs = []
    unsqueezed_inputs_meta = []
    for input_tensor in input_tensors:
        unsqueezed_input = graph.call_function(  # type: ignore[operator]
            aten.unsqueeze, args=(input_tensor,), kwargs={"dim": 0}
        )
        unsqueezed_inputs.append(unsqueezed_input)
        unsqueezed_input.meta["val"] = aten.unsqueeze(input_tensor.meta["val"], dim=0)  # type: ignore[assignment]
        unsqueezed_inputs_meta.append(unsqueezed_input.meta["val"])
    stacked_inputs = graph.call_function(  # type: ignore[operator]
        aten.cat, args=(unsqueezed_inputs,), kwargs={"dim": 0}
    )
    stacked_inputs.meta["val"] = aten.cat(unsqueezed_inputs_meta, dim=0)  # type: ignore[assignment]
    return stacked_inputs


class GroupFusion(GroupBatchFusionBase):
    """
    Fuse ops in a group way, e.g, fuse mm/addmm of arbitrary input shapes with fbgemm.gmm.
    """


class BatchFusion(GroupBatchFusionBase):
    """
    Fuse ops in a batch way, e.g, fuse mm/addmm of same input shapes with bmm.
    """


class BatchPointwiseOpsFusionFactory(BatchFusion):
    def __init__(self, op, **kwargs) -> None:
        super().__init__(**kwargs)
        self.op = op


@register_fusion("batch_linear_post_grad", pre_grad=False)
class PostGradBatchLinearFusion(BatchFusion):
    """
    Fuse ops in a batch way in post grad (aten level).
    """

    def _addmm_node_can_be_fused(self, node: torch.fx.Node) -> bool:
        # pyre-fixme[7]: Incompatible return type
        return (
            # pyrefly: ignore [bad-return]
            node.kwargs.get("beta", DEFAULT_BETA) == DEFAULT_BETA
            and node.kwargs.get("alpha", DEFAULT_ALPHA) == DEFAULT_ALPHA  # type: ignore[return-value]
        )

    def _is_input_2d(self, input: torch.fx.Node) -> bool:
        input_shapes = input.meta["val"].shape
        return (
            len(input_shapes) == 2
            and isinstance(input_shapes[0], int)
            and isinstance(input_shapes[1], int)
        )

    def match(
        self, node: torch.fx.Node
    ) -> tuple[str, int, int, int, bool, str, str] | None:
        if CallFunctionVarArgs(aten.mm).match(node):
            input_m, weight_m = node.args
            bias_m = None

        elif CallFunctionVarArgs(aten.addmm.default).match(
            node
        ) and self._addmm_node_can_be_fused(node):
            bias_m, input_m, weight_m = node.args
        else:
            return None
        # get the user of the node
        if self.graph_search_options.get("fuse_nodes_with_same_users", False):
            users = [user.target for user in node.users]
        else:
            users = ""  # type: ignore[assignment]
        # only handle the cases where inputs are 2D tensors
        if not self._is_input_2d(input_m) or not self._is_input_2d(weight_m):  # type: ignore[arg-type]
            return None
        m, k = input_m.meta["val"].shape  # type: ignore[union-attr]
        n = weight_m.meta["val"].shape[1]  # type: ignore[union-attr]
        batch_key = (
            "batch_linear_post_grad",
            m,
            k,
            n,
            bias_m is not None,
            str(users),
            # mm/addmm operands share a dtype, so mixing an autocast-exempt fp32
            # linear with bf16 ones would make the stack in fuse() fail.
            str(input_m.meta["val"].dtype),  # type: ignore[union-attr]
        )
        return batch_key

    def fuse(self, graph: torch.fx.GraphModule, subset: list[torch.fx.Node]):
        batch_inputs = []
        batch_weights = []
        batch_biases = []
        batch_nodes = []
        batch_inputs_meta = []
        batch_weights_meta = []
        batch_biases_meta = []

        for node in subset:
            if CallFunctionVarArgs(aten.addmm.default).match(node):
                bias, input, weight = node.args
            elif CallFunctionVarArgs(aten.mm.default).match(node):
                input, weight = node.args
                bias = None
            batch_nodes.append(node)
            batch_inputs.append(input)  # type: ignore[possibly-undefined]
            batch_weights.append(weight)  # type: ignore[possibly-undefined]
            batch_biases.append(bias)  # type: ignore[possibly-undefined]
            batch_inputs_meta.append(input.meta)  # type: ignore[possibly-undefined, union-attr]
            batch_weights_meta.append(weight.meta)  # type: ignore[possibly-undefined, union-attr]
            if bias is not None:  # type: ignore[possibly-undefined]
                batch_biases_meta.append(bias.meta)  # type: ignore[possibly-undefined, union-attr]
            else:
                batch_biases_meta.append(None)

        with graph.inserting_before(subset[-1]):  # type: ignore[operator]
            fused_inputs = decompose_stack(graph, batch_inputs)
            fused_weights = decompose_stack(graph, batch_weights)
            fused_inputs_meta_val = torch.stack(
                [input["val"] for input in batch_inputs_meta]
            )
            fused_weights_meta_val = torch.stack(
                [weight["val"] for weight in batch_weights_meta]
            )
            fused_bmm = graph.call_function(  # type: ignore[operator]
                aten.bmm,
                args=(fused_inputs, fused_weights),
            )
            fused_bmm.meta["val"] = aten.bmm(
                fused_inputs_meta_val, fused_weights_meta_val
            )
        for i, original_mm in enumerate(batch_nodes):
            has_bias = False
            with graph.inserting_after(fused_bmm):  # type: ignore[operator]
                new_mm = graph.call_function(aten.select, args=((fused_bmm, 0, i)))  # type: ignore[operator]
                new_mm.meta["val"] = aten.select(fused_bmm.meta["val"], 0, i)
                if batch_biases[i]:
                    has_bias = True
                    # broadcast the bias to the same shape as the mm output
                    if self.graph_search_options.get(
                        "shape_broadcast_batch_linear", False
                    ):
                        broadcast_shape = torch.broadcast_shapes(
                            batch_biases_meta[i]["val"].shape, new_mm.meta["val"].shape
                        )
                        broadcast_bias = graph.call_function(  # type: ignore[operator]
                            aten.broadcast_to.default,
                            args=(batch_biases[i],),
                            kwargs={"size": broadcast_shape},
                        )
                        broadcast_bias.meta["val"] = aten.broadcast_to(
                            batch_biases_meta[i]["val"], broadcast_shape
                        )  # type: ignore[assignment]
                        new_bias_add = graph.call_function(  # type: ignore[operator]
                            aten.add.Tensor, args=((broadcast_bias, new_mm))
                        )
                        new_bias_add.meta["val"] = aten.add.Tensor(
                            broadcast_bias.meta["val"], new_mm.meta["val"]
                        )
                    else:
                        new_bias_add = graph.call_function(  # type: ignore[operator]
                            aten.add, args=((batch_biases[i], new_mm))
                        )
                        new_bias_add.meta["val"] = aten.add.Tensor(
                            batch_biases_meta[i]["val"], new_mm.meta["val"]
                        )
            new_mm_cont = new_bias_add if has_bias else new_mm  # type: ignore[possibly-undefined]
            original_mm.replace_all_uses_with(new_mm_cont)
            new_mm_cont.meta.update(original_mm.meta)
            graph.erase_node(original_mm)  # type: ignore[operator]
        counters["inductor"]["batch_linear_post_grad"] += 1


@register_fusion("group_linear", pre_grad=False)
class GroupLinearFusion(GroupFusion):
    def _addmm_node_can_be_fused(self, node: torch.fx.Node):
        input_value = node.args[1].meta["val"]  # type: ignore[union-attr]
        # fbgemm.gmm has no precision argument and bypasses ATen/cuBLAS.
        # See Note [BF16x9 precision] in torch/_inductor/utils.py.
        if is_bf16x9_matmul(input_value.device.type, input_value.dtype):
            return False
        input_shape = input_value.shape
        weight_shape = node.args[2].meta["val"].shape  # type: ignore[union-attr]
        return (
            node.kwargs.get("beta", DEFAULT_BETA) == DEFAULT_BETA
            and node.kwargs.get("alpha", DEFAULT_ALPHA) == DEFAULT_ALPHA
            and len(input_shape) == 2
            and len(weight_shape) == 2
            and all(x % 2 == 0 for x in input_shape + weight_shape)
            and all(
                shape <= self.graph_search_options["max_fuse_tensor_size_group_linear"]
                for shape in input_shape + weight_shape
            )
        )

    def _mm_node_can_be_fused(self, node: torch.fx.Node):
        input_value = node.args[0].meta["val"]  # type: ignore[union-attr]
        if is_bf16x9_matmul(input_value.device.type, input_value.dtype):
            return False
        input_shape = input_value.shape
        weight_shape = node.args[1].meta["val"].shape  # type: ignore[union-attr]
        return (
            len(input_shape) == 2
            and len(weight_shape) == 2
            and all(x % 2 == 0 for x in input_shape + weight_shape)
            and all(
                shape <= self.graph_search_options["max_fuse_tensor_size_group_linear"]
                for shape in input_shape + weight_shape
            )
        )

    def match(self, node: torch.fx.Node) -> tuple[str, bool] | None:
        if CallFunctionVarArgs(aten.mm.default).match(
            node
        ) and self._mm_node_can_be_fused(node):
            group_key = ("group_linear", True)
        elif CallFunctionVarArgs(aten.addmm.default).match(
            node
        ) and self._addmm_node_can_be_fused(node):
            bias = node.args[0]
            group_key = ("group_linear", bias is None)
        else:
            group_key = None
        return group_key

    def fuse(self, graph: torch.fx.GraphModule, subset: list[torch.fx.Node]):
        group_inputs = []
        group_weights = []
        group_biases = []
        group_nodes = []
        for node in subset:
            if CallFunctionVarArgs(aten.addmm.default).match(node):
                bias, input, weight = node.args
            else:
                if not CallFunctionVarArgs(aten.mm.default).match(node):
                    raise AssertionError(f"expected aten.mm node, got {node}")
                input, weight = node.args
                bias = None

            group_nodes.append(node)
            group_inputs.append(input)
            group_weights.append(weight)
            group_biases.append(bias)

        if all(bias is None for bias in group_biases):
            group_biases = None  # type: ignore[assignment]

        with graph.inserting_before(subset[0]):  # type: ignore[operator]
            fused_mm = graph.call_function(  # type: ignore[operator]
                torch.ops.fbgemm.gmm.default,
                args=(group_inputs, group_weights, group_biases),
                kwargs={"smart_fused": True},
            )

        for i, original_mm in enumerate(group_nodes):
            with graph.inserting_after(fused_mm):  # type: ignore[operator]
                new_mm = graph.call_function(operator.getitem, args=(fused_mm, i))  # type: ignore[operator]
            original_mm.replace_all_uses_with(new_mm)
            new_mm.meta.update(original_mm.meta)
            graph.erase_node(original_mm)  # type: ignore[operator]
        counters["inductor"]["group_linear"] += 1


class BatchPointwiseMathOpsPostGradFusion(BatchPointwiseOpsFusionFactory):
    """
    Batch pointwise math operator (e.g., add, mul) in post grad pass.
    """

    def __init__(self, op, **kwargs) -> None:
        super().__init__(op, **kwargs)
        self.op = op

    def _pointwise_node_can_be_fused(self, node: torch.fx.Node):
        # note: we only consider the case where the inputs are tensors
        # for mixed precision training, we need to make sure the inputs
        # of the aten.cat when do the stack should be the same dtype
        # otherwise, the output of the aten.cat may be not the same as
        # its inputs, and cause dtype not same error in mm or addmm
        input, other = node.args
        return (
            input.meta["val"].shape == other.meta["val"].shape  # type: ignore[union-attr]
            # input and other can be scalars, where they have no attribute 'meta'
            if hasattr(input, "meta")
            and hasattr(other, "meta")
            and is_node_meta_valid(input)  # type: ignore[arg-type, union-attr]
            and is_node_meta_valid(other)  # type: ignore[arg-type, union-attr]
            # torch.SymInt or torch.SymFloat object has no attribute 'shape'
            and isinstance(input.meta["val"], torch.Tensor)  # type: ignore[union-attr]
            and isinstance(other.meta["val"], torch.Tensor)  # type: ignore[union-attr]
            else False
        )

    def match(self, node: torch.fx.Node):
        if CallFunctionVarArgs(self.op).match(
            node
        ) and self._pointwise_node_can_be_fused(node):
            # NOTE: fuse() propagates subset[0].kwargs verbatim onto the
            # fused node, so the group key must encode everything that is
            # copied; key on node.kwargs rather than individual fields.
            input, other = node.args
            shape = list(input.meta["val"].shape)  # type: ignore[union-attr]
            if self.graph_search_options.get("fuse_nodes_with_same_parent", False):
                # only consider the linear case so far
                # pyre-fixme[16]
                if input.target is aten.select or other.target is aten.select:  # type: ignore[union-attr]
                    parent = (
                        # pyre-fixme[16]
                        input.args[0]  # type: ignore[union-attr]
                        # pyre-fixme[16]
                        if input.target is aten.select  # type: ignore[union-attr]
                        else other.args[0]  # type: ignore[union-attr]
                    )
                else:
                    parent = ""
            else:
                parent = ""
            group_key = (
                "batch_aten_" + self.op.__name__.lower().split(".")[0],
                str(shape),
                str(input.meta["val"].dtype),  # type: ignore[union-attr]
                str(other.meta["val"].dtype),  # type: ignore[union-attr]
                str(node.kwargs),
                str(parent),
            )
        else:
            group_key = None
        return group_key

    def fuse(self, graph: torch.fx.GraphModule, subset: list[torch.fx.Node]):
        batch_inputs, batch_others = [], []
        # Safe because match() keys the group on str(node.kwargs): every
        # node in the subset shares the same kwargs.
        kwargs = subset[0].kwargs
        batch_inputs_meta, batch_others_meta = [], []

        for node in subset:
            input, other = node.args
            batch_inputs.append(input)
            batch_others.append(other)
            batch_inputs_meta.append(input.meta)  # type: ignore[possibly-undefined, union-attr]
            batch_others_meta.append(other.meta)  # type: ignore[possibly-undefined, union-attr]

        with graph.inserting_before(subset[0]):  # type: ignore[operator]
            stack_inputs = decompose_stack(graph, batch_inputs)
            stack_others = decompose_stack(graph, batch_others)
            stack_inputs_meta = torch.stack(
                [input["val"] for input in batch_inputs_meta]
            )
            stack_others_meta = torch.stack(
                [other["val"] for other in batch_others_meta]
            )

            batch_op = graph.call_function(  # type: ignore[operator]
                self.op,
                args=(stack_inputs, stack_others),
                kwargs=kwargs,
            )
            batch_op.meta["val"] = self.op(
                stack_inputs_meta, stack_others_meta, **kwargs
            )
            for i, original_node in enumerate(subset):
                with graph.inserting_after(batch_op):  # type: ignore[operator]
                    new_node = graph.call_function(  # type: ignore[operator]
                        torch.ops.aten.select, args=((batch_op, 0, i))
                    )
                original_node.replace_all_uses_with(new_node)
                new_node.meta.update(original_node.meta)
                graph.erase_node(original_node)  # type: ignore[operator]
        counters["inductor"][
            "batch_aten_" + self.op.__name__.lower().split(".")[0]
        ] += 1


@register_fusion("batch_linear_lhs", pre_grad=False)
class BatchLinearLHSFusion(BatchFusion):
    """
    Post-grad batch linear left-hand side fusion. Fuses mm/addmm calls that
    share an input into one wide GEMM, then splits the result. Split widths
    are static only when the static_widths_only option is set. Enabled by
    default on XPU with a byte cap on the fused weights plus the copies added
    for returned outputs.
    """

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._bound_symbols_graph: torch.fx.Graph | None = None
        self._bound_symbols: OrderedSet = OrderedSet()
        self._visible_output_graph: torch.fx.Graph | None = None
        self._visible_output_nodes: OrderedSet = OrderedSet()
        self._devices = _normalize_devices(
            self.graph_search_options.get("devices"), "batch_linear_lhs"
        )
        max_bytes = self.graph_search_options.get(
            "max_fuse_tensor_bytes_batch_linear_lhs"
        )
        if max_bytes is not None and (
            isinstance(max_bytes, bool)
            or not isinstance(max_bytes, int)
            or max_bytes <= 0
        ):
            raise ValueError(
                "max_fuse_tensor_bytes_batch_linear_lhs must be a positive int in "
                f"bytes, got {max_bytes!r}"
            )

    def _addmm_node_can_be_fused(self, node: torch.fx.Node) -> bool:
        # pyre-fixme[7]: Incompatible return type
        return (
            # pyrefly: ignore [bad-return]
            node.kwargs.get("beta", DEFAULT_BETA) == DEFAULT_BETA
            and node.kwargs.get("alpha", DEFAULT_ALPHA) == DEFAULT_ALPHA  # type: ignore[return-value]
        )

    @staticmethod
    def _is_input_2d(node: torch.fx.Node) -> bool:
        value = node.meta.get("val", node.meta.get("example_value"))
        return value is not None and len(value.shape) == 2

    @staticmethod
    def _collect_bound_symbols(graph: torch.fx.Graph) -> OrderedSet:
        # Placeholder bindings: SymInt placeholders and unbacked bindings
        # via the canonical helper, plus tensor inputs binding the dynamic
        # shape and stride symbols of their values.
        bound = OrderedSet(find_symbol_binding_fx_nodes(graph))
        for node in graph.nodes:
            if node.op != "placeholder":
                continue
            value = node.meta.get("val")
            if isinstance(value, torch.Tensor):
                bound |= free_symbols(list(value.shape))
                bound |= free_symbols(list(value.stride()))
        return bound

    def _section_symbols_are_bound(
        self, graph: torch.fx.Graph, section: object
    ) -> bool:
        symbols = free_symbols(section)
        if not symbols:
            return True
        bound = self._bound_symbols if self._bound_symbols_graph is graph else None
        if bound is None:
            bound = self._collect_bound_symbols(graph)
            self._bound_symbols_graph = graph
            self._bound_symbols = bound
        return symbols <= bound

    @staticmethod
    def _is_quantized_weight_conversion(node: torch.fx.Node) -> bool:
        # Keep int8 weight-only quantization patterns for the WOQ matcher.
        pending = [node]
        seen = OrderedSet()
        while pending:
            cur = pending.pop()
            if cur in seen:
                continue
            seen.add(cur)
            target = cur.target
            if target in (
                torch.ops.prims.convert_element_type.default,
                aten._to_copy.default,
                aten.to.dtype,
                aten.type_as.default,
            ):
                src = cur.args[0]
                if isinstance(src, torch.fx.Node):
                    value = src.meta.get("val")
                    if isinstance(value, torch.Tensor) and not (
                        value.dtype.is_floating_point or value.dtype.is_complex
                    ):
                        return True
            if _is_view_op(target):
                src = cur.args[0]
                if isinstance(src, torch.fx.Node):
                    pending.append(src)
        return False

    @staticmethod
    def _user_visible_outputs(graph: torch.fx.Graph) -> OrderedSet[torch.fx.Node]:
        output_node = graph.output_node()
        args = output_node.args[0]
        if not isinstance(args, (tuple, list)):
            args = (args,)
        visible_idxs = output_node.meta.get("user_visible_output_idxs")
        if visible_idxs is None:
            return OrderedSet(arg for arg in args if isinstance(arg, torch.fx.Node))
        return OrderedSet(
            args[i]
            for i in visible_idxs
            if i < len(args) and isinstance(args[i], torch.fx.Node)
        )

    @staticmethod
    def _reaches_user_visible_output(
        node: torch.fx.Node,
        graph: torch.fx.Graph,
        visible: OrderedSet[torch.fx.Node] | None = None,
    ) -> bool:
        if visible is None:
            visible = BatchLinearLHSFusion._user_visible_outputs(graph)
        pending = [node]
        seen = OrderedSet([node])
        while pending:
            cur = pending.pop()
            multi_output_view = _get_view_type(cur.target) is _ViewType.MultiOutputView
            for user in cur.users:
                if user.op == "output" and cur in visible:
                    return True
                if _is_view_op(user.target) or (
                    multi_output_view and user.target is operator.getitem
                ):
                    if user not in seen:
                        seen.add(user)
                        pending.append(user)
        return False

    def _cached_user_visible_outputs(
        self, graph: torch.fx.Graph
    ) -> OrderedSet[torch.fx.Node]:
        if self._visible_output_graph is not graph:
            self._visible_output_graph = graph
            self._visible_output_nodes = self._user_visible_outputs(graph)
        return self._visible_output_nodes

    @staticmethod
    def _reaches_raw_storage_op(node: torch.fx.Node) -> bool:
        raw_storage_ops = (
            aten.as_strided.default,
            aten.as_strided_.default,
            aten.as_strided_copy.default,
            aten.as_strided_scatter.default,
            aten.resize.default,
            aten.resize_as.default,
        )
        pending = [node]
        seen = OrderedSet([node])
        while pending:
            cur = pending.pop()
            multi_output_view = _get_view_type(cur.target) is _ViewType.MultiOutputView
            for user in cur.users:
                if user.target in raw_storage_ops:
                    return True
                if _is_view_op(user.target) or (
                    multi_output_view and user.target is operator.getitem
                ):
                    if user not in seen:
                        seen.add(user)
                        pending.append(user)
        return False

    @staticmethod
    def _consumes_multiple_aliases(node: torch.fx.Node) -> bool:
        # Opaque consumers can observe that two inputs are aliases of the same
        # projection, and auto_functionalized rebuilds a mutated view from the
        # base with eager strides. Value-only aten ops and the graph output
        # cannot observe aliasing, so keep fusing across those.
        closure = OrderedSet([node])
        pending = [node]
        while pending:
            cur = pending.pop()
            multi_output_view = _get_view_type(cur.target) is _ViewType.MultiOutputView
            for user in cur.users:
                if _is_view_op(user.target) or (
                    multi_output_view and user.target is operator.getitem
                ):
                    if user not in closure:
                        closure.add(user)
                        pending.append(user)
        for cur in closure:
            for user in cur.users:
                if user in closure or user.op == "output":
                    continue
                target = user.target
                writes_through_base = (
                    is_user_kernel_functional_hop(target)
                    or target is torch.ops.higher_order.auto_functionalized
                    or target is torch.ops.higher_order.auto_functionalized_v2
                )
                if isinstance(target, torch._ops.OpOverload):
                    if target.namespace == "aten":
                        continue
                elif isinstance(target, torch._ops.OpOverloadPacket):
                    default = getattr(target, "default", None)
                    if default is not None and default.namespace == "aten":
                        continue
                count = 0
                for arg in pytree.arg_tree_leaves(*user.args, **user.kwargs):
                    if isinstance(arg, torch.fx.Node) and arg in closure:
                        count += 1
                # These HOPs rebuild a mutated view from its base, so even one
                # aliased input is unsafe. Read-only HOPs such as
                # flex_attention read the slice with its real strides.
                if count > 1 or (writes_through_base and count > 0):
                    return True
        return False

    def match(self, node: torch.fx.Node):
        """
        Return a group key for fusable mm/addmm nodes, or None to skip.

        The guards keep the fusion from stealing addmm, WOQ, or cat buffer-reuse
        patterns and from crossing storage, alias, and stream boundaries. The
        wide GEMM this pass created is marked and never re-matched, so fusions
        stay flat.
        """
        if node.meta.get("from_batch_linear_lhs"):
            return None
        # The mms only feed cat(s). Keep the zero-copy cat-mm buffer reuse
        # when each cat feeds the graph output directly; fusing here would
        # lower to cat + split_with_sizes and add copy kernels around the
        # strided splits. A cat with further consumers can still fuse: its
        # split sections cancel with the downstream split_with_sizes.
        if node.users and all(user.target is aten.cat.default for user in node.users):
            if all(
                cat_node.users and all(user.op == "output" for user in cat_node.users)
                for cat_node in node.users
            ):
                return None
        devices = self._devices
        if devices is not None:
            value = node.meta.get("val")
            if not (isinstance(value, torch.Tensor) and value.device.type in devices):
                return None
        if CallFunctionVarArgs(aten.mm.default).match(node):
            input_m, weight_m = node.args
            bias_m = None
            # Leave add(mm(...), bias) for the addmm pattern matcher. Any add
            # user blocks the fusion here, including scalar adds.
            if any(user.target is aten.add.Tensor for user in node.users):
                return None
        elif CallFunctionVarArgs(aten.addmm.default).match(
            node
        ) and self._addmm_node_can_be_fused(node):
            bias_m, input_m, weight_m = node.args[:3]
        else:
            return None
        if not self._is_input_2d(input_m) or not self._is_input_2d(weight_m):  # type: ignore[arg-type]
            return None
        weight_val = weight_m.meta["val"]  # type: ignore[union-attr]
        if not statically_known_true(weight_val.shape[1] > 0):
            return None
        if self.graph_search_options.get(
            "static_widths_only", False
        ) and not isinstance(weight_val.shape[1], int):
            return None
        # A symbolic split section must be bound by this graph's inputs;
        # otherwise it is a free symbol in a body subgraph and cannot lower.
        if not self._section_symbols_are_bound(node.graph, weight_val.shape[1]):
            return None
        # Decline a single weight over the cap here: it is cheap, and the
        # per-subset cap in fuse() then rarely fires.
        max_bytes = self.graph_search_options.get(
            "max_fuse_tensor_bytes_batch_linear_lhs"
        )
        if max_bytes is not None and not statically_known_true(
            weight_val.numel() * weight_val.element_size() <= max_bytes
        ):
            return None
        if self.graph_search_options.get(
            "skip_user_visible", False
        ) and self._reaches_user_visible_output(
            node, node.graph, self._cached_user_visible_outputs(node.graph)
        ):
            return None
        # Leave int8 weight-only quantization patterns for the WOQ matcher.
        if self._is_quantized_weight_conversion(weight_m):  # type: ignore[arg-type]
            return None
        # Replacing a mutated mm output with a split view can break autograd.
        if any(_is_mutable_node(user.target) for user in node.users):
            return None
        # Raw-storage consumers reinterpret physical storage and would observe
        # the wide GEMM row stride instead of the eager slice. Follow views so
        # an aliased consumer such as t().as_strided() also blocks the fusion.
        if self._reaches_raw_storage_op(node):
            return None
        # Aliases copied separately during lowering, or a mutated view rebuilt
        # by auto_functionalized, would observe changed storage. Do not fuse
        # across such consumers.
        if self._consumes_multiple_aliases(node):
            return None
        if bias_m is not None:
            if not isinstance(bias_m, torch.fx.Node):
                return None
            bias_val = bias_m.meta["val"]
            if not (
                isinstance(bias_val, torch.Tensor)
                and bias_val.ndim == 1
                and statically_known_true(bias_val.shape[0] == weight_val.shape[1])
            ):
                return None
        custom = node.meta.get("custom", {})
        group_key = (
            "batch_linear_lhs",
            input_m,
            bias_m is not None,
            str(weight_val.dtype),
            str(weight_val.device),
            str(weight_val.shape[0]),
            custom.get("stream", 0),
            custom.get("mempool"),
            custom.get("mempool_device"),
            # The wide GEMM reads all operands at the group's last node, so no
            # in-place write may sit between the grouped nodes.
            get_mutation_region_id(node.graph, node),
        )
        return group_key

    @staticmethod
    def _feeds_single_dim1_cat(batch_nodes: list[torch.fx.Node]) -> bool:
        """True when all nodes only feed one shared dim=1 cat in their current order."""
        shared_cat: torch.fx.Node | None = None
        for node in batch_nodes:
            if len(node.users) != 1:
                return False
            user = next(iter(node.users))
            if user.target is not aten.cat.default:
                return False
            if shared_cat is None:
                shared_cat = user
            elif user is not shared_cat:
                return False

        if shared_cat is None:
            return False

        cat_dim = (
            shared_cat.args[1]
            if len(shared_cat.args) > 1
            else shared_cat.kwargs.get("dim", 0)
        )
        if cat_dim not in (1, -1):
            return False

        cat_inputs = shared_cat.args[0]
        return list(cat_inputs) == batch_nodes  # type: ignore[arg-type]

    def fuse(self, graph: torch.fx.Graph, subset: list[torch.fx.Node]):
        """
        Fuse linear nodes into one wide GEMM and split the result. On backends
        that opt in to pad_mm, aligned slices go first and the fused width is
        padded to 16 bytes when config.shape_padding is set (skipped when all
        nodes feed one dim=1 cat).
        Returns False to decline the subset when its fused weights plus the
        copies added for returned outputs exceed the byte cap.
        """
        batch_nodes = []
        batch_input = None
        batch_weights = []
        batch_biases = []
        split_sections = []
        for node in subset:
            if CallFunctionVarArgs(aten.addmm.default).match(node):
                bias, input, weight = node.args[:3]
            else:
                input, weight = node.args
                bias = None
            if batch_input is None:
                batch_input = input
            elif batch_input is not input:
                raise AssertionError(
                    f"expected batch_input to be input, got {batch_input}"
                )
            batch_nodes.append(node)
            batch_weights.append(weight)
            batch_biases.append(bias)
            split_sections.append(weight.meta["val"].shape[1])  # type: ignore[union-attr]

        first_weight_val = batch_weights[0].meta["val"]  # type: ignore[union-attr]
        # Group key fixes device, dtype, and bias presence across batch_nodes.
        # Only reorder/pad on backends where 16B GEMM padding is measured to help
        # (supports_pad_mm), and skip when all slices feed one dim=1 cat so
        # split_with_sizes + cat still cancels.
        align = (
            get_alignment_size_dtype(first_weight_val.dtype)
            if _pad_pass_measured(first_weight_val.device)
            and all(isinstance(s, int) for s in split_sections)
            and not self._feeds_single_dim1_cat(batch_nodes)
            else 0
        )

        # Put aligned slices first so they start at aligned storage offsets.
        if align > 1:
            order = sorted(
                range(len(batch_nodes)),
                key=lambda i: (split_sections[i] % align != 0, i),
            )
            batch_nodes = [batch_nodes[i] for i in order]
            batch_weights = [batch_weights[i] for i in order]
            batch_biases = [batch_biases[i] for i in order]
            split_sections = [split_sections[i] for i in order]

        pad = 0
        if align > 1 and config.shape_padding:
            # Avoid bloating tiny unaligned sums (e.g. 1 + 1 -> 8).
            total_n = sum(split_sections)
            pad = (-total_n) % align if total_n >= align else 0

        visible_outputs = self._cached_user_visible_outputs(graph)
        visible_flags = [
            self._reaches_user_visible_output(node, graph, visible_outputs)
            for node in batch_nodes
        ]
        max_bytes = self.graph_search_options.get(
            "max_fuse_tensor_bytes_batch_linear_lhs"
        )
        if max_bytes is not None:
            # Count concatenated weights plus one contiguous copy of each
            # user-visible split section. Under batch_invariant, omit the
            # batch-dependent copy bytes so neither fusion nor padding flips
            # with batch size.
            total_bytes = 0
            for node, weight, visible in zip(batch_nodes, batch_weights, visible_flags):
                weight_val = weight.meta["val"]  # type: ignore[union-attr]
                total_bytes += weight_val.numel() * weight_val.element_size()
                if visible and not config.batch_invariant:
                    input_val = batch_input.meta["val"]  # type: ignore[union-attr]
                    out_dtype = torch.promote_types(input_val.dtype, weight_val.dtype)
                    out_elem = get_dtype_size(out_dtype)
                    total_bytes += input_val.shape[0] * weight_val.shape[1] * out_elem

            if not statically_known_true(total_bytes <= max_bytes):
                counters["inductor"]["batch_linear_lhs_declined"] += 1
                log.debug(
                    "batch_linear_lhs declined: %s fused bytes exceed cap %s",
                    total_bytes,
                    max_bytes,
                )
                return False

            if pad > 0:
                pad_bytes = (
                    first_weight_val.shape[0] * pad * first_weight_val.element_size()
                )
                if batch_biases[0] is not None:
                    pad_bytes += pad * batch_biases[0].meta["val"].element_size()  # type: ignore[union-attr]
                if not statically_known_true(total_bytes + pad_bytes <= max_bytes):
                    counters["inductor"]["batch_linear_lhs_pad_declined"] += 1
                    log.debug(
                        "batch_linear_lhs pad declined: %s + %s bytes exceed cap %s",
                        total_bytes,
                        pad_bytes,
                        max_bytes,
                    )
                    pad = 0

        custom_context = _common_custom_context(batch_nodes)

        def _copy_custom(new_node: torch.fx.Node) -> None:
            _merge_custom_context(new_node.meta, custom_context)

        def _pad_last(nodes: list[Any]) -> list[Any]:
            # Pad only the last (unaligned) slice before cat so we avoid copying
            # the entire fused tensor a second time.
            if pad == 0:
                return nodes
            last = graph.call_function(  # type: ignore[operator]
                aten.constant_pad_nd.default,
                args=(nodes[-1], [0, pad]),
            )
            _copy_custom(last)
            last.meta["val"] = aten.constant_pad_nd(
                nodes[-1].meta["val"],
                [0, pad],
            )
            return nodes[:-1] + [last]

        with graph.inserting_before(max(subset)):  # type: ignore[operator]
            cat_weight_inputs = _pad_last(batch_weights)

            cat_weights = graph.call_function(  # type: ignore[operator]
                aten.cat.default, args=(cat_weight_inputs,), kwargs={"dim": 1}
            )
            _copy_custom(cat_weights)
            cat_weights.meta["val"] = aten.cat(
                [weight.meta["val"] for weight in cat_weight_inputs], dim=1
            )

            if batch_biases[0] is not None:
                cat_bias_inputs = _pad_last(batch_biases)

                cat_biases = graph.call_function(  # type: ignore[operator]
                    aten.cat.default, args=(cat_bias_inputs,), kwargs={"dim": 0}
                )
                _copy_custom(cat_biases)
                cat_biases.meta["val"] = aten.cat(
                    [bias.meta["val"] for bias in cat_bias_inputs], dim=0
                )
                fused_lhs = graph.call_function(  # type: ignore[operator]
                    aten.addmm.default,
                    args=(cat_biases, batch_input, cat_weights),
                )
                _copy_custom(fused_lhs)
                fused_lhs.meta["val"] = aten.addmm(
                    cat_biases.meta["val"],
                    batch_input.meta["val"],  # type: ignore[union-attr]
                    cat_weights.meta["val"],
                )
            else:
                fused_lhs = graph.call_function(  # type: ignore[operator]
                    aten.mm.default,
                    args=(batch_input, cat_weights),
                )
                _copy_custom(fused_lhs)
                fused_lhs.meta["val"] = aten.mm(
                    batch_input.meta["val"],  # type: ignore[union-attr]
                    cat_weights.meta["val"],
                )
            # Do not re-match the wide GEMM this pass created into another
            # group; that would build nested cats.
            fused_lhs.meta["from_batch_linear_lhs"] = True
            split_sizes = split_sections + ([pad] if pad > 0 else [])
            fused_lhs_list = graph.call_function(  # type: ignore[operator]
                aten.split_with_sizes.default,
                args=(fused_lhs, split_sizes, 1),
            )
            _copy_custom(fused_lhs_list)
            split_values = aten.split_with_sizes(fused_lhs.meta["val"], split_sizes, 1)
            fused_lhs_list.meta["val"] = split_values

        for i, node in enumerate(batch_nodes):
            with graph.inserting_after(fused_lhs_list):  # type: ignore[operator]
                getitem = graph.call_function(  # type: ignore[operator]
                    operator.getitem, args=(fused_lhs_list, i)
                )
            getitem.meta.update(node.meta)
            # The split slice keeps the wide GEMM row stride. Report it as-is
            # so lowering materializes a copy when a consumer needs another
            # layout, and never claim the eager contiguous (N_i, 1) stride.
            getitem.meta["val"] = split_values[i]
            if "example_value" in getitem.meta:
                getitem.meta["example_value"] = split_values[i]

            new_node = getitem
            if visible_flags[i]:
                # A user-visible output, possibly through a view chain, must
                # keep eager strides and own storage. Lowering only enforces
                # stride order for views and would accept the wide row stride,
                # so materialize the slice here.
                with graph.inserting_after(getitem):  # type: ignore[operator]
                    new_node = graph.call_function(  # type: ignore[operator]
                        aten.clone.default,
                        args=(getitem,),
                        kwargs={"memory_format": torch.contiguous_format},
                    )
                new_node.meta.update(node.meta)
            node.replace_all_uses_with(new_node)
            graph.erase_node(node)  # type: ignore[operator]
        counters["inductor"]["batch_linear_lhs"] += 1


# TODO: add a cost gate shared by batch_linear_lhs, batch_linear_rhs and
# mm_add_k_cat. With all three on, a 1024-wide plus a 1-wide sibling linear
# (4096 tokens, 2048 features) runs 0.82x vs unfused on H100, and the byte caps
# cannot catch it. A gate needs timings on more shapes than measured so far.
@register_fusion("batch_linear_rhs", pre_grad=False)
class BatchLinearRHSFusion(BatchFusion):
    """
    Post-grad batch linear right-hand side fusion. Fuses mm(A_i, X) calls that
    share a right-hand input X (for example backward weight gradients
    dW_i = dY_i^T @ X of sibling linears) into one GEMM mm(cat(A_i, 0), X) and
    splits the result along dim 0.

    Concatenates along the independent output-row dimension M (never the
    contraction dimension K); BLAS tiling can still vary with M. Off under
    config.batch_invariant: when M is a batch dim (two inputs through one
    weight), the fused M grows with the batch size.
    """

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._bound_symbols_graph: torch.fx.Graph | None = None
        self._bound_symbols: OrderedSet = OrderedSet()
        self._devices = _normalize_devices(
            self.graph_search_options.get("devices"), "batch_linear_rhs"
        )
        max_bytes = self.graph_search_options.get(
            "max_fuse_tensor_bytes_batch_linear_rhs"
        )
        if max_bytes is not None and (
            isinstance(max_bytes, bool)
            or not isinstance(max_bytes, int)
            or max_bytes <= 0
        ):
            raise ValueError(
                "max_fuse_tensor_bytes_batch_linear_rhs must be a positive int in "
                f"bytes, got {max_bytes!r}"
            )

    def _section_symbols_are_bound(
        self, graph: torch.fx.Graph, section: object
    ) -> bool:
        symbols = free_symbols(section)
        if not symbols:
            return True
        bound = self._bound_symbols if self._bound_symbols_graph is graph else None
        if bound is None:
            bound = BatchLinearLHSFusion._collect_bound_symbols(graph)
            self._bound_symbols_graph = graph
            self._bound_symbols = bound
        return symbols <= bound

    def match(self, node: torch.fx.Node):
        if config.batch_invariant or node.meta.get("from_batch_linear_rhs"):
            return None
        devices = self._devices
        if devices is not None:
            value = node.meta.get("val")
            if not (isinstance(value, torch.Tensor) and value.device.type in devices):
                return None
        if not CallFunctionVarArgs(aten.mm.default).match(node):
            return None
        lhs_m, rhs_m = node.args
        # Leave mm chains feeding add/addmm for MMAddKCatFusion.
        if any(
            user.target is aten.add.Tensor
            or (
                user.target is aten.addmm.default and user.args and user.args[0] is node
            )
            for user in node.users
        ):
            return None
        if not (
            isinstance(lhs_m, torch.fx.Node)
            and isinstance(rhs_m, torch.fx.Node)
            and BatchLinearLHSFusion._is_input_2d(lhs_m)
            and BatchLinearLHSFusion._is_input_2d(rhs_m)
        ):
            return None
        lhs_val = lhs_m.meta["val"]
        if not statically_known_true(lhs_val.shape[0] > 0):
            return None
        if self.graph_search_options.get(
            "static_widths_only", False
        ) and not isinstance(lhs_val.shape[0], int):
            return None
        if not self._section_symbols_are_bound(node.graph, lhs_val.shape[0]):
            return None
        max_bytes = self.graph_search_options.get(
            "max_fuse_tensor_bytes_batch_linear_rhs"
        )
        if max_bytes is not None and not statically_known_true(
            lhs_val.numel() * lhs_val.element_size() <= max_bytes
        ):
            return None
        if self.graph_search_options.get(
            "skip_user_visible", False
        ) and BatchLinearLHSFusion._reaches_user_visible_output(
            node,
            node.graph,
            BatchLinearLHSFusion._user_visible_outputs(node.graph),
        ):
            return None
        if BatchLinearLHSFusion._is_quantized_weight_conversion(
            lhs_m  # type: ignore[arg-type]
        ) or BatchLinearLHSFusion._is_quantized_weight_conversion(
            rhs_m  # type: ignore[arg-type]
        ):
            return None
        if any(_is_mutable_node(user.target) for user in node.users):
            return None
        if BatchLinearLHSFusion._reaches_raw_storage_op(node):
            return None
        if BatchLinearLHSFusion._consumes_multiple_aliases(node):
            return None
        rhs_val = rhs_m.meta["val"]  # type: ignore[union-attr]
        custom = node.meta.get("custom", {})
        return (
            "batch_linear_rhs",
            rhs_m,
            str(lhs_val.dtype),
            str(rhs_val.dtype),
            str(rhs_val.device),
            custom.get("stream", 0),
            custom.get("mempool"),
            custom.get("mempool_device"),
            # The fused GEMM reads all operands at the group's last node, so no
            # in-place write may sit between the grouped nodes.
            get_mutation_region_id(node.graph, node),
        )

    def fuse(self, graph: torch.fx.Graph, subset: list[torch.fx.Node]):
        """Fuse sibling mm(A_i, X) nodes into mm(cat(A_i, 0), X) + split along dim 0,
        preserving distinct storage for user-visible slices and optional alignment padding."""
        batch_nodes: list[torch.fx.Node] = []
        batch_lhs: list[torch.fx.Node] = []
        shared_rhs: torch.fx.Node | None = None
        split_sections: list[Any] = []
        for node in subset:
            lhs, rhs = node.args
            if shared_rhs is None:
                shared_rhs = rhs  # type: ignore[assignment]
            elif shared_rhs is not rhs:
                raise AssertionError(f"expected shared_rhs to be rhs, got {shared_rhs}")
            batch_nodes.append(node)
            batch_lhs.append(lhs)  # type: ignore[arg-type]
            split_sections.append(lhs.meta["val"].shape[0])  # type: ignore[union-attr]

        first_lhs_val = batch_lhs[0].meta["val"]  # type: ignore[union-attr]
        align = (
            get_alignment_size_dtype(first_lhs_val.dtype)
            if _pad_pass_measured(first_lhs_val.device)
            and all(isinstance(s, int) for s in split_sections)
            else 0
        )
        pad = 0
        if align > 1 and config.shape_padding:
            total_m = sum(split_sections)
            cand_pad = (-total_m) % align
            if cand_pad > 0 and total_m >= align:
                pad = cand_pad

        visible_outputs = BatchLinearLHSFusion._user_visible_outputs(graph)
        visible_flags = [
            BatchLinearLHSFusion._reaches_user_visible_output(
                node, graph, visible_outputs
            )
            for node in batch_nodes
        ]
        max_bytes = self.graph_search_options.get(
            "max_fuse_tensor_bytes_batch_linear_rhs"
        )
        if max_bytes is not None:
            total_bytes = 0
            rhs_val = shared_rhs.meta["val"]  # type: ignore[union-attr]
            for lhs, visible in zip(batch_lhs, visible_flags):
                lhs_val = lhs.meta["val"]  # type: ignore[union-attr]
                total_bytes += lhs_val.numel() * lhs_val.element_size()
                if visible:
                    out_dtype = torch.promote_types(lhs_val.dtype, rhs_val.dtype)
                    total_bytes += (
                        lhs_val.shape[0] * rhs_val.shape[1] * get_dtype_size(out_dtype)
                    )
            if not statically_known_true(total_bytes <= max_bytes):
                counters["inductor"]["batch_linear_rhs_declined"] += 1
                return False
            if pad > 0:
                pad_bytes = pad * first_lhs_val.shape[1] * first_lhs_val.element_size()
                if not statically_known_true(total_bytes + pad_bytes <= max_bytes):
                    pad = 0

        custom_context = _common_custom_context(batch_nodes)

        def _copy_custom(new_node: torch.fx.Node) -> None:
            _merge_custom_context(new_node.meta, custom_context)

        with graph.inserting_before(max(subset)):
            if pad > 0:
                last_lhs = graph.call_function(
                    aten.constant_pad_nd.default,
                    args=(batch_lhs[-1], [0, 0, 0, pad]),
                )
                _copy_custom(last_lhs)
                last_lhs.meta["val"] = aten.constant_pad_nd(
                    batch_lhs[-1].meta["val"],
                    [0, 0, 0, pad],  # type: ignore[union-attr]
                )
                cat_lhs_inputs = batch_lhs[:-1] + [last_lhs]
            else:
                cat_lhs_inputs = batch_lhs
            cat_lhs = graph.call_function(
                aten.cat.default, args=(cat_lhs_inputs,), kwargs={"dim": 0}
            )
            _copy_custom(cat_lhs)
            cat_lhs.meta["val"] = aten.cat(
                [lhs.meta["val"] for lhs in cat_lhs_inputs], dim=0
            )
            fused_rhs = graph.call_function(
                aten.mm.default,
                args=(cat_lhs, shared_rhs),
            )
            _copy_custom(fused_rhs)
            fused_rhs.meta["val"] = aten.mm(
                cat_lhs.meta["val"],
                shared_rhs.meta["val"],  # type: ignore[union-attr]
            )
            fused_rhs.meta["from_batch_linear_rhs"] = True
            split_sizes = (
                list(split_sections) + [pad] if pad > 0 else list(split_sections)
            )
            fused_rhs_list = graph.call_function(
                aten.split_with_sizes.default,
                args=(fused_rhs, split_sizes, 0),
            )
            _copy_custom(fused_rhs_list)
            split_values = aten.split_with_sizes(fused_rhs.meta["val"], split_sizes, 0)
            fused_rhs_list.meta["val"] = split_values

        # Each getitem is inserted directly after fused_rhs_list (LIFO), so the
        # last slice emitted here lands first in graph order and remove_noop_ops
        # drops the largest clone while keeping distinct storage across siblings.
        emit_order = sorted(
            range(len(batch_nodes)),
            key=lambda idx: (
                int(split_sections[idx]) if isinstance(split_sections[idx], int) else 0
            ),
        )
        for i in emit_order:
            node = batch_nodes[i]
            with graph.inserting_after(fused_rhs_list):
                getitem = graph.call_function(
                    operator.getitem, args=(fused_rhs_list, i)
                )
            getitem.meta.update(node.meta)
            getitem.meta["val"] = split_values[i]
            if "example_value" in getitem.meta:
                getitem.meta["example_value"] = split_values[i]

            new_node = getitem
            if visible_flags[i]:
                # Keep returned dim-0 slices non-aliasing with each other;
                # remove_noop_ops may still fold one clone while preserving
                # distinct storage across sibling graph outputs.
                with graph.inserting_after(getitem):
                    new_node = graph.call_function(
                        aten.clone.default,
                        args=(getitem,),
                        kwargs={"memory_format": torch.contiguous_format},
                    )
                new_node.meta.update(node.meta)
            node.replace_all_uses_with(new_node)
            graph.erase_node(node)
        counters["inductor"]["batch_linear_rhs"] += 1


@register_fusion("mm_add_k_cat", pre_grad=False)
class MMAddKCatFusion(BatchFusion):
    """
    Post-grad K-concatenation fusion for sums of matrix multiplies:
    ``addmm(mm(A1, B1), A2, B2)`` or ``add(mm(A1, B1), mm(A2, B2))``
    (e.g. backward dX = dY1 @ W1 + dY2 @ W2 of sibling linears) ->
    ``mm(cat([A1, A2], dim=1), cat([B1, B2], dim=0))``.

    Guard memory traffic with ``max_fuse_tensor_bytes_mm_add_k_cat``.
    """

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.graph_search_options = {
            **self.graph_search_options,
            "min_fuse_set_size": 1,
        }
        self._devices = _normalize_devices(
            self.graph_search_options.get("devices"), "mm_add_k_cat"
        )
        max_bytes = self.graph_search_options.get("max_fuse_tensor_bytes_mm_add_k_cat")
        if max_bytes is not None and (
            isinstance(max_bytes, bool)
            or not isinstance(max_bytes, int)
            or max_bytes <= 0
        ):
            raise ValueError(
                "max_fuse_tensor_bytes_mm_add_k_cat must be a positive int in "
                f"bytes, got {max_bytes!r}"
            )

    @staticmethod
    def _is_concrete_unit(val: Any) -> bool:
        return isinstance(val, (int, float)) and not isinstance(val, bool) and val == 1

    @classmethod
    def _is_unit_addmm(cls, node: torch.fx.Node) -> bool:
        return (
            node.target is aten.addmm.default
            and len(node.args) == 3
            and cls._is_concrete_unit(node.kwargs.get("beta", DEFAULT_BETA))
            and cls._is_concrete_unit(node.kwargs.get("alpha", DEFAULT_ALPHA))
        )

    @classmethod
    def _is_unit_add(cls, node: torch.fx.Node) -> bool:
        return (
            node.target is aten.add.Tensor
            and len(node.args) == 2
            and cls._is_concrete_unit(node.kwargs.get("alpha", DEFAULT_ALPHA))
        )

    def _collect_mm_chain(
        self, root: torch.fx.Node
    ) -> tuple[list[tuple[torch.fx.Node, torch.fx.Node]], list[torch.fx.Node]] | None:
        """Collect >= 2 distinct (A_i, B_i) matmul terms summed into `root`."""
        terms: list[tuple[torch.fx.Node, torch.fx.Node]] = []
        dead_nodes: list[torch.fx.Node] = []
        visited: OrderedSet[torch.fx.Node] = OrderedSet()

        def visit(n: torch.fx.Node, is_root: bool) -> bool:
            if n in visited:
                return False
            visited.add(n)
            if not is_root and len(n.users) != 1:
                return False
            if n.target is aten.mm.default and len(n.args) == 2:
                a, b = n.args
                if isinstance(a, torch.fx.Node) and isinstance(b, torch.fx.Node):
                    terms.append((a, b))
                    if not is_root:
                        dead_nodes.append(n)
                    return True
                return False
            if self._is_unit_addmm(n):
                bias, a, b = n.args
                if not (
                    isinstance(bias, torch.fx.Node)
                    and isinstance(a, torch.fx.Node)
                    and isinstance(b, torch.fx.Node)
                ):
                    return False
                if bias is a or bias is b:
                    return False
                if not visit(bias, False):
                    return False
                terms.append((a, b))
                if not is_root:
                    dead_nodes.append(n)
                return True
            if self._is_unit_add(n):
                lhs, rhs = n.args
                if not (
                    isinstance(lhs, torch.fx.Node) and isinstance(rhs, torch.fx.Node)
                ):
                    return False
                if lhs is rhs:
                    return False
                if not (visit(lhs, False) and visit(rhs, False)):
                    return False
                if not is_root:
                    dead_nodes.append(n)
                return True
            return False

        if not visit(root, True) or len(terms) < 2:
            return None
        dead_set = OrderedSet(dead_nodes)
        if any(a in dead_set or b in dead_set for a, b in terms):
            return None
        return terms, dead_nodes

    def match(self, node: torch.fx.Node):
        # Changing K-reduction order can change floating-point rounding under
        # deterministic or batch-invariant execution.
        if config.deterministic_mode_enabled() or config.batch_invariant:
            return None
        if not (self._is_unit_addmm(node) or self._is_unit_add(node)):
            return None
        # Only match the outermost root of a single-use addmm/add chain.
        if len(node.users) == 1:
            only_user = next(iter(node.users))
            if (
                self._is_unit_addmm(only_user) and only_user.args[0] is node
            ) or self._is_unit_add(only_user):
                if self._collect_mm_chain(only_user) is not None:
                    return None
        out_val = node.meta.get("val")
        if not (
            isinstance(out_val, torch.Tensor)
            and out_val.ndim == 2
            and out_val.dtype in (torch.bfloat16, torch.float16, torch.float32)
        ):
            return None
        if self._devices is not None and out_val.device.type not in self._devices:
            return None
        if self._collect_mm_chain(node) is None:
            return None
        return ("mm_add_k_cat", node)

    def fuse(self, graph: torch.fx.Graph, subset: list[torch.fx.Node]):
        """Fuse add/addmm chains of sibling mm(A_i, B_i) nodes into a single
        K-concatenated mm(cat(A_i, 1), cat(B_i, 0)) with optional K padding."""
        if len(subset) != 1:
            return False
        node = subset[0]
        if node.graph is not graph:
            return False
        out_val = node.meta.get("val")
        if not isinstance(out_val, torch.Tensor):
            return False
        collected = self._collect_mm_chain(node)
        if collected is None:
            return False
        terms, dead_nodes = collected

        def _ctx_key(n: torch.fx.Node):
            c = n.meta.get("custom", {})
            return (c.get("stream", 0), c.get("mempool"), c.get("mempool_device"))

        ctx_key = _ctx_key(node)
        if any(_ctx_key(dn) != ctx_key for dn in dead_nodes):
            return False

        # The fused mm reads every term's operands at the root, so no in-place
        # write may sit between a term and the root.
        root_region = get_mutation_region_id(graph, node)
        if any(get_mutation_region_id(graph, dn) != root_region for dn in dead_nodes):
            return False

        k_sizes: list[int] = []
        a_list: list[torch.fx.Node] = []
        b_list: list[torch.fx.Node] = []
        total_bytes = 0
        for a_node, b_node in terms:
            if BatchLinearLHSFusion._is_quantized_weight_conversion(
                a_node
            ) or BatchLinearLHSFusion._is_quantized_weight_conversion(b_node):
                return False
            av = a_node.meta.get("val")
            bv = b_node.meta.get("val")
            if not (
                isinstance(av, torch.Tensor)
                and isinstance(bv, torch.Tensor)
                and av.ndim == 2
                and bv.ndim == 2
                and av.dtype == out_val.dtype
                and bv.dtype == out_val.dtype
                and av.device == out_val.device
                and bv.device == out_val.device
                and type(av.shape[1]) is int
                and type(bv.shape[0]) is int
                and av.shape[1] == bv.shape[0]
                and av.shape[1] > 0
                and statically_known_true(av.shape[0] == out_val.shape[0])
                and statically_known_true(bv.shape[1] == out_val.shape[1])
            ):
                return False
            k_sizes.append(av.shape[1])
            a_list.append(a_node)
            b_list.append(b_node)
            total_bytes += (
                av.numel() * av.element_size() + bv.numel() * bv.element_size()
            )

        max_bytes = self.graph_search_options.get("max_fuse_tensor_bytes_mm_add_k_cat")
        if max_bytes is not None and not statically_known_true(
            total_bytes <= max_bytes
        ):
            counters["inductor"]["mm_add_k_cat_declined"] += 1
            return False

        align = (
            get_alignment_size_dtype(out_val.dtype)
            if _pad_pass_measured(out_val.device)
            else 0
        )
        pad = 0
        if align > 1 and config.shape_padding:
            total_k = sum(k_sizes)
            cand_pad = (-total_k) % align
            if cand_pad > 0 and total_k >= align:
                pad = cand_pad
                if max_bytes is not None:
                    pad_bytes = (
                        a_list[-1].meta["val"].shape[0]
                        * pad
                        * a_list[-1].meta["val"].element_size()
                        + pad
                        * b_list[-1].meta["val"].shape[1]
                        * b_list[-1].meta["val"].element_size()
                    )
                    if not statically_known_true(total_bytes + pad_bytes <= max_bytes):
                        pad = 0

        custom_context = _common_custom_context([node, *dead_nodes])

        def _copy_custom(new_node: torch.fx.Node) -> None:
            _merge_custom_context(new_node.meta, custom_context)

        with graph.inserting_before(node):
            if pad > 0:
                last_a = graph.call_function(
                    aten.constant_pad_nd.default, args=(a_list[-1], [0, pad])
                )
                _copy_custom(last_a)
                last_a.meta["val"] = aten.constant_pad_nd(
                    a_list[-1].meta["val"],
                    [0, pad],  # type: ignore[union-attr]
                )
                last_b = graph.call_function(
                    aten.constant_pad_nd.default, args=(b_list[-1], [0, 0, 0, pad])
                )
                _copy_custom(last_b)
                last_b.meta["val"] = aten.constant_pad_nd(
                    b_list[-1].meta["val"],
                    [0, 0, 0, pad],  # type: ignore[union-attr]
                )
                cat_a_in = a_list[:-1] + [last_a]
                cat_b_in = b_list[:-1] + [last_b]
            else:
                cat_a_in = a_list
                cat_b_in = b_list
            cat_a = graph.call_function(
                aten.cat.default, args=(cat_a_in,), kwargs={"dim": 1}
            )
            _copy_custom(cat_a)
            cat_a.meta["val"] = aten.cat([t.meta["val"] for t in cat_a_in], dim=1)
            cat_b = graph.call_function(
                aten.cat.default, args=(cat_b_in,), kwargs={"dim": 0}
            )
            _copy_custom(cat_b)
            cat_b.meta["val"] = aten.cat([t.meta["val"] for t in cat_b_in], dim=0)
            fused_mm = graph.call_function(aten.mm.default, args=(cat_a, cat_b))
            fused_mm.meta.update(node.meta)
            fused_mm.meta["val"] = aten.mm(cat_a.meta["val"], cat_b.meta["val"])

        node.replace_all_uses_with(fused_mm)
        graph.erase_node(node)
        # Erase parents before children so 3+ term chains leave no dead mm nodes.
        for dn in reversed(dead_nodes):
            if not dn.users:
                graph.erase_node(dn)
        counters["inductor"]["mm_add_k_cat"] += 1


# Poor person's check for if a node in the graph mutates its input.
# (the graph is torch IR, so we will see torch fns and python operators)
def _is_mutable_node(tgt):
    if str(tgt).endswith("_"):
        # e.g. torch.mul_, torch.Tensor.mul_
        return True
    if (
        hasattr(tgt, "__module__")
        and tgt.__module__ == "_operator"
        and tgt.__name__.startswith("i")
    ):
        # e.g. operator.iand, operator.imul
        return True
    return False


def is_linear_node_can_be_fused(node: torch.fx.Node):
    input = get_arg_value(node, 0, "input")
    weight = get_arg_value(node, 1, "weight")
    return (
        is_node_meta_valid(node)
        and is_node_meta_valid(input)
        and is_node_meta_valid(weight)
        and len(input.meta["example_value"].shape) == 2
        and len(weight.meta["example_value"].shape) == 2
        # the mm -> bmm transform adds an unbind() op,
        # which is not safe for autograd when the output of the mm is mutated.
        # don't pattern match if any users of the mm mutate the input.
        and not any(_is_mutable_node(user.target) for user in node.users)
    )


@register_fusion("batch_linear")
class PreGradBatchLinearFusion(BatchFusion):
    """
    Batch linear fusion in pre grad pass.
    Fuse linear with same size with torch.baddbmm
    """

    def _getitem_args(self, getitem_node: torch.fx.Node):
        if getitem_node.target != operator.__getitem__ or (
            getitem_node.op != "call_function"
        ):
            return None
        return getitem_node.args[0]

    def match(self, node: torch.fx.Node):
        if CallFunctionVarArgs([torch.nn.functional.linear, torch._C._nn.linear]).match(
            node
        ) and is_linear_node_can_be_fused(node):
            input = get_arg_value(node, 0, "input")
            weight = get_arg_value(node, 1, "weight")
            bias = get_arg_value(node, 2, "bias")
            if self.graph_search_options.get("fuse_nodes_with_same_users", False):
                users = [user.target for user in node.users]
            else:
                users = ""  # type: ignore[assignment]
            group_key = (
                "batch_linear",
                self._getitem_args(input),
                str(input.meta["example_value"].shape),
                str(weight.meta["example_value"].shape),
                bias is None,
                str(users),
            )
        else:
            group_key = None
        return group_key

    def fuse(self, graph: torch.fx.GraphModule, subset: list[torch.fx.Node]):
        batch_nodes = []
        batch_inputs = []
        batch_weights = []
        batch_biases = []
        batch_inputs_metadata = []
        batch_weights_metadata = []
        batch_biases_metadata = []
        for node in subset:
            batch_nodes.append(node)
            input = get_arg_value(node, 0, "input")
            batch_inputs.append(input)
            batch_inputs_metadata.append(input.meta["example_value"])
            weight = get_arg_value(node, 1, "weight")
            batch_weights.append(weight)
            batch_weights_metadata.append(weight.meta["example_value"])
            bias = get_arg_value(node, 2, "bias")
            batch_biases.append(bias)
            if bias is not None and hasattr(bias, "meta"):
                batch_biases_metadata.append(bias.meta["example_value"])

        with graph.inserting_before(subset[0]):  # type: ignore[operator]
            stack_inputs = graph.call_function(  # type: ignore[operator]
                torch.stack, args=(batch_inputs,), kwargs={"dim": 0}
            )
            update_stack_example_value(stack_inputs, batch_inputs_metadata)
            stack_weights = graph.call_function(  # type: ignore[operator]
                torch.stack, args=(batch_weights,), kwargs={"dim": 0}
            )
            update_stack_example_value(stack_weights, batch_weights_metadata)
            transpose_weight = graph.call_function(  # type: ignore[operator]
                torch.transpose, args=(stack_weights, 1, 2)
            )
            transpose_weight.meta["example_value"] = torch.transpose(
                stack_weights.meta["example_value"], 1, 2
            )
            if all(bias is None for bias in batch_biases):
                bmm = graph.call_function(  # type: ignore[operator]
                    torch.bmm,
                    args=(stack_inputs, transpose_weight),
                )
                bmm.meta["example_value"] = torch.bmm(
                    stack_inputs.meta["example_value"],
                    transpose_weight.meta["example_value"],
                )
                bmm_meta = bmm.meta["example_value"]
            else:
                stack_biases = graph.call_function(  # type: ignore[operator]
                    torch.stack, args=(batch_biases,), kwargs={"dim": 0}
                )
                update_stack_example_value(stack_biases, batch_biases_metadata)
                unsqueeze_biases = graph.call_function(  # type: ignore[operator]
                    torch.unsqueeze, args=(stack_biases, 1)
                )
                unsqueeze_biases.meta["example_value"] = torch.unsqueeze(
                    stack_biases.meta["example_value"], 1
                )
                bmm = graph.call_function(  # type: ignore[operator]
                    torch.baddbmm,
                    args=(unsqueeze_biases, stack_inputs, transpose_weight),
                )
                try:
                    # it will have runtime error to broadcast when it has dynamic shape included
                    # in the meta data, so we need to skip the update meta data
                    bmm.meta["example_value"] = torch.baddbmm(
                        unsqueeze_biases.meta["example_value"],
                        stack_inputs.meta["example_value"],
                        transpose_weight.meta["example_value"],
                    )
                    bmm_meta = bmm.meta["example_value"]
                except Exception as e:
                    log.debug(
                        f" exception when update bmm meta data with stack error traceback {e}"  # noqa: G004
                    )
                    bmm_meta = None

            bmm = graph.call_function(torch.unbind, args=(bmm,), kwargs={"dim": 0})  # type: ignore[operator]
            if bmm_meta is not None:
                bmm.meta["example_value"] = torch.unbind(bmm_meta, dim=0)
            for i, linear in enumerate(batch_nodes):
                with graph.inserting_after(bmm):  # type: ignore[operator]
                    getitem = graph.call_function(operator.getitem, args=(bmm, i))  # type: ignore[operator]
                linear.replace_all_uses_with(getitem)
                getitem.meta.update(linear.meta)
                graph.erase_node(linear)  # type: ignore[operator]
        counters["inductor"]["batch_linear"] += 1


# Profitability gates for cat_linear (opt-in; numbers come from the sweep in the
# PR description). The split only wins for a narrow output fed by a large,
# memory-bound concat, so gate on output width and concat traffic.
# Widest win output is 96; first loss at N=128.
CAT_LINEAR_MAX_OUTPUT_WIDTH = 96
# Only the concat's M*K_total*dtype_bytes of HBM traffic is removed, so it has to
# cover the per-piece launch + reduce. Bytes, so fp32 trips it at half the bf16
# element count.
CAT_LINEAR_CAT_TRAFFIC_FLOOR_BYTES = 512 * 1024 * 1024
# Skip slivers: a piece this thin is a launch-bound matmul with no upside.
CAT_LINEAR_MIN_PIECE_WIDTH = 8
# More parts means more launches and reduce-adds; >3 lost in the sweep.
CAT_LINEAR_MAX_PARTS = 3


def _weight_hoist_anchor(graph, weight):
    # Insert hoisted slices after the weight's own def, or after the last
    # placeholder when it's a lifted input (can't insert a call between placeholders).
    if weight.op == "placeholder":
        anchor = weight
        for n in graph.nodes:
            if n.op == "placeholder":
                anchor = n
            else:
                break
        return anchor
    return weight


def _meta_shape(node):
    if not isinstance(node, torch.fx.Node) or not is_node_meta_valid(node):
        return None
    val = node.meta.get("example_value")
    if val is None:
        val = node.meta.get("val")
    if val is None or not hasattr(val, "shape"):
        return None
    shape = val.shape
    # static shapes only: bail on symbolic so we never specialize a backed
    # SymInt or trip over an unbacked one (same free_symbols guard split_cat uses)
    if free_symbols(shape):
        return None
    return tuple(int(s) for s in shape)


def match_cat_linear(node: torch.fx.Node):
    """Match linear(cat([parts...], dim=-1), weight, bias).

    Returns (parts, weight, bias, offsets) or None. Conservative on purpose:
    last-dim cat only, total width and part count capped, no thin slivers, and
    a weight whose contraction dim lines up with the cat. The cat must have a
    single user so it can actually be erased once the linear is rewritten.
    """
    cat_in = get_arg_value(node, 0, "input")
    weight = get_arg_value(node, 1, "weight")
    bias = get_arg_value(node, 2, "bias")
    if not isinstance(cat_in, torch.fx.Node) or not CallFunctionVarArgs(
        [torch.cat]
    ).match(cat_in):
        return None
    if len(cat_in.users) != 1:
        return None

    parts = get_arg_value(cat_in, 0, "tensors")
    if not isinstance(parts, (list, tuple)) or not (
        2 <= len(parts) <= CAT_LINEAR_MAX_PARTS
    ):
        return None
    if not all(isinstance(p, torch.fx.Node) for p in parts):
        return None

    cat_shape = _meta_shape(cat_in)
    if cat_shape is None or len(cat_shape) < 2:
        return None
    rank = len(cat_shape)
    cat_dim = get_arg_value(cat_in, 1, "dim")
    if cat_dim is None:
        cat_dim = 0
    if not isinstance(cat_dim, int):
        return None
    if (cat_dim + rank if cat_dim < 0 else cat_dim) != rank - 1:
        return None

    k_total = int(cat_shape[-1])

    offsets = [0]
    for p in parts:
        sh = _meta_shape(p)
        if sh is None or len(sh) != rank:
            return None
        k_i = int(sh[-1])
        if k_i < CAT_LINEAR_MIN_PIECE_WIDTH:
            return None
        offsets.append(offsets[-1] + k_i)
    if offsets[-1] != k_total:
        return None

    w_shape = _meta_shape(weight)
    if w_shape is None or len(w_shape) != 2 or int(w_shape[-1]) != k_total:
        return None

    # N is the profit variable; wide outputs are compute-bound and lose the split.
    n_out = int(w_shape[0])
    if n_out > CAT_LINEAR_MAX_OUTPUT_WIDTH:
        return None

    # traffic = prod(leading dims) * k_total * dtype_bytes.
    cat_val = cat_in.meta.get("example_value")
    if cat_val is None:
        cat_val = cat_in.meta.get("val")
    item_bytes = getattr(getattr(cat_val, "dtype", None), "itemsize", 2)
    m_lead = 1
    for d in cat_shape[:-1]:
        m_lead *= int(d)
    if m_lead * k_total * item_bytes < CAT_LINEAR_CAT_TRAFFIC_FLOOR_BYTES:
        return None

    return parts, weight, bias, offsets


@register_fusion("cat_linear")
class CatLinearFusion(BatchFusion):
    """
    Rewrite linear(cat([x0, x1, ...], dim=-1), weight, bias) into a sum of
    per-piece linears on contiguous last-dim weight slices, so the concatenated
    activation is never materialised in forward or backward.

    Unlike the other fusions here this is a per-node rewrite (one linear(cat)
    splits into several smaller linears) rather than a batch of like-shaped ops,
    so every match forms its own group of one. Off by default; opt in via
    pre_grad_fusion_options["cat_linear"].
    """

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.graph_search_options = {
            **self.graph_search_options,
            "min_fuse_set_size": 1,
        }
        # Dedup hoisted weight slices across the several fuse() calls this rule
        # makes on one graph (weight-tied blocks match at multiple sites). A fresh
        # rule instance is built per compile in generate_fusion_from_config and
        # only ever runs on a single graph, so an instance-level cache is safe.
        self._piece_cache: dict = {}

    def match(self, node: torch.fx.Node):
        if not CallFunctionVarArgs(
            [torch.nn.functional.linear, torch._C._nn.linear]
        ).match(node):
            return None
        if not is_node_meta_valid(node):
            return None
        # match() runs on every linear during the candidate BFS, including nodes
        # that never fuse, so keep it side-effect-free: recompute in fuse() rather
        # than stashing on node.meta (which would leave stale meta behind).
        if match_cat_linear(node) is None:
            return None
        return ("cat_linear", node)

    def fuse(self, graph: torch.fx.GraphModule, subset: list[torch.fx.Node]):
        # Slice+clone each weight once and hoist to entry, so a weight matched by
        # several cat_linears (weight-tied blocks) isn't re-sliced at every site.
        cache = self._piece_cache

        for node in subset:
            matched = match_cat_linear(node)
            if matched is None:
                continue
            parts, weight, bias, offsets = matched
            weight_val = weight.meta.get("example_value", weight.meta.get("val"))
            bias_val = None
            if bias is not None:
                bias_val = bias.meta.get("example_value", bias.meta.get("val"))
            anchor = _weight_hoist_anchor(graph, weight)

            with graph.inserting_before(node):  # type: ignore[operator]
                partials = []
                for i, part in enumerate(parts):
                    key = (weight, offsets[i], offsets[i + 1])
                    w_cont = cache.get(key)
                    if w_cont is None:
                        # slice is a differentiable view of the full weight; the
                        # clone makes each GEMM operand contiguous. Folds to a const
                        # when frozen; in training it's a cheap weight-only op.
                        # pyrefly: ignore [not-callable]
                        with graph.inserting_after(anchor):
                            w_slice = graph.call_function(  # type: ignore[operator]
                                aten.slice.Tensor,
                                args=(weight, 1, offsets[i], offsets[i + 1]),
                            )
                        # pyrefly: ignore [not-callable]
                        with graph.inserting_after(w_slice):
                            w_cont = graph.call_function(  # type: ignore[operator]
                                aten.clone.default,
                                args=(w_slice,),
                                kwargs={"memory_format": torch.contiguous_format},
                            )
                        if weight_val is not None:
                            sv = aten.slice.Tensor(  # type: ignore[operator]
                                weight_val, 1, offsets[i], offsets[i + 1]
                            )
                            w_slice.meta["example_value"] = sv
                            w_cont.meta["example_value"] = sv.contiguous()  # type: ignore[operator]
                        cache[key] = w_cont
                    # bias rides on the first piece only; folding it into the
                    # reduce-add would just be an extra node.
                    out_i = graph.call_function(  # type: ignore[operator]
                        torch.nn.functional.linear,
                        args=(part, w_cont, bias if i == 0 else None),
                    )
                    # Each synthesized node gets its own fake val computed from its
                    # own operands, the way BatchLinearLHSFusion does. The old code
                    # aliased the whole linear's fake tensor onto every piece and
                    # every reduce-add, sharing one FakeTensor object across
                    # distinct nodes.
                    part_val = part.meta.get("example_value", part.meta.get("val"))
                    w_cont_val = w_cont.meta.get("example_value")
                    if part_val is not None and w_cont_val is not None:
                        out_i.meta["example_value"] = torch.nn.functional.linear(
                            part_val, w_cont_val, bias_val if i == 0 else None
                        )
                    partials.append(out_i)

                acc = partials[0]
                for out_i in partials[1:]:
                    prev = acc
                    acc = graph.call_function(operator.add, args=(prev, out_i))  # type: ignore[operator]
                    prev_val = prev.meta.get("example_value")
                    out_val = out_i.meta.get("example_value")
                    if prev_val is not None and out_val is not None:
                        acc.meta["example_value"] = torch.add(prev_val, out_val)

            node.replace_all_uses_with(acc)
            graph.erase_node(node)  # type: ignore[operator]
            counters["inductor"]["cat_linear"] += 1


@register_fusion("batch_layernorm")
class BatchLayernormFusion(BatchFusion):
    """
    Batch layer norm fusion in pre grad pass
    """

    def match(self, node: torch.fx.Node):
        if CallFunctionVarArgs(torch.nn.functional.layer_norm).match(node):
            input = get_arg_value(node, 0, "input")
            weight = get_arg_value(node, 2, "weight")
            bias = get_arg_value(node, 3, "bias")
            if self.graph_search_options.get("fuse_nodes_with_same_users", False):
                users = [user.target for user in node.users]
            else:
                users = ""  # type: ignore[assignment]
            group_key = (
                (
                    "batch_layernorm",
                    str(input.meta["example_value"].shape),
                    str(weight.meta["example_value"].shape)
                    if weight is not None
                    else "",
                    str(bias.meta["example_value"].shape) if bias is not None else "",
                    str(get_arg_value(node, 1, "normalized_shape")),
                    str(get_arg_value(node, 4, "eps")),
                    str(users),
                )
                if "example_value" in input.meta
                and is_node_meta_valid(weight)
                and is_node_meta_valid(bias)
                else None
            )
        else:
            group_key = None
        return group_key

    def fuse(self, graph: torch.fx.GraphModule, subset: list[torch.fx.Node]):
        group_inputs = []
        group_shapes = []
        group_weights = []
        group_biases = []
        group_epss = []
        group_nodes = []
        group_inputs_metadata = []
        group_biases_metadata = []
        group_weights_metadata = []
        for node in subset:
            group_nodes.append(node)
            input = get_arg_value(node, 0, "input")
            group_inputs.append(input)
            group_inputs_metadata.append(input.meta["example_value"])
            group_shapes.append(get_arg_value(node, 1, "normalized_shape"))
            weight = get_arg_value(node, 2, "weight")
            group_weights.append(weight)
            if weight is not None and hasattr(weight, "meta"):
                group_weights_metadata.append(weight.meta["example_value"])
            bias = get_arg_value(node, 3, "bias")
            group_biases.append(bias)
            if bias is not None and hasattr(bias, "meta"):
                group_biases_metadata.append(bias.meta["example_value"])
            eps = get_arg_value(node, 4, "eps")
            if eps is None:
                eps = 1e-5
            group_epss.append(eps)
        stack_dim = -1 - len(group_shapes[-1])

        if all(bias is None for bias in group_biases):
            group_biases = None  # type: ignore[assignment]
        if all(weight is None for weight in group_weights):
            group_weights = None  # type: ignore[assignment]
        if not all(eps == group_epss[0] for eps in group_epss):
            raise AssertionError("all epsilon values must be equal")

        with graph.inserting_before(subset[0]):  # type: ignore[operator]
            stack_input = graph.call_function(  # type: ignore[operator]
                torch.stack, args=(group_inputs,), kwargs={"dim": stack_dim}
            )
            update_stack_example_value(stack_input, group_inputs_metadata, stack_dim)
            if group_weights is not None:
                stack_weight = graph.call_function(  # type: ignore[operator]
                    torch.stack, args=(group_weights,), kwargs={"dim": 0}
                )
                update_stack_example_value(stack_weight, group_weights_metadata)
            else:
                stack_weight = None
            if group_biases is not None:
                stack_bias = graph.call_function(  # type: ignore[operator]
                    torch.stack, args=(group_biases,), kwargs={"dim": 0}
                )
                update_stack_example_value(stack_bias, group_biases_metadata)
            else:
                stack_bias = None

            batch_layer_norm = graph.call_function(  # type: ignore[operator]
                torch.nn.functional.layer_norm,
                args=(stack_input, group_shapes[-1]),
                kwargs={"eps": group_epss[-1]},
            )
            batch_layer_norm.meta["example_value"] = stack_input.meta["example_value"]

            if group_weights is not None and group_biases is not None:
                previous_batch_layer_norm_meta = batch_layer_norm.meta["example_value"]
                batch_layer_norm = graph.call_function(  # type: ignore[operator]
                    torch.mul, args=(stack_weight, batch_layer_norm)
                )
                update_pointwise_example_value(
                    batch_layer_norm,
                    # pyrefly: ignore [missing-attribute]
                    stack_weight.meta["example_value"],
                    previous_batch_layer_norm_meta,
                    torch.mul,
                )
                previous_batch_layer_norm_meta = batch_layer_norm.meta["example_value"]
                batch_layer_norm = graph.call_function(  # type: ignore[operator]
                    torch.add, args=(stack_bias, batch_layer_norm)
                )
                update_pointwise_example_value(
                    batch_layer_norm,
                    # pyrefly: ignore [missing-attribute]
                    stack_bias.meta["example_value"],
                    previous_batch_layer_norm_meta,
                    torch.add,
                )
            elif group_weights is not None and group_biases is None:
                previous_batch_layer_norm_meta = batch_layer_norm.meta["example_value"]
                # pyrefly: ignore [not-callable]
                batch_layer_norm = graph.call_function(
                    torch.mul, args=(stack_weight, batch_layer_norm)
                )
                update_pointwise_example_value(
                    batch_layer_norm,
                    # pyrefly: ignore [missing-attribute]
                    stack_weight.meta["example_value"],
                    previous_batch_layer_norm_meta,
                    torch.mul,
                )
            elif group_weights is None and group_biases is not None:
                previous_batch_layer_norm_meta = batch_layer_norm.meta["example_value"]
                # pyrefly: ignore [not-callable]
                batch_layer_norm = graph.call_function(
                    torch.add, args=(stack_bias, batch_layer_norm)
                )
                update_pointwise_example_value(
                    batch_layer_norm,
                    # pyrefly: ignore [missing-attribute]
                    stack_bias.meta["example_value"],
                    previous_batch_layer_norm_meta,
                    torch.add,
                )

            batch_layer_norm_unbind = graph.call_function(  # type: ignore[operator]
                torch.unbind,
                args=(batch_layer_norm,),
                kwargs={"dim": stack_dim},
            )
            update_stack_example_value(
                batch_layer_norm_unbind,
                batch_layer_norm.meta["example_value"],
                op=torch.unbind,
                dim=stack_dim,
            )

        for i, node in enumerate(group_nodes):
            with graph.inserting_after(batch_layer_norm_unbind):  # type: ignore[operator]
                new_node = graph.call_function(  # type: ignore[operator]
                    operator.getitem, args=(batch_layer_norm_unbind, i)
                )
            node.replace_all_uses_with(new_node)
            new_node.meta.update(node.meta)
            graph.erase_node(node)  # type: ignore[operator]
        counters["inductor"]["batch_layernorm"] += 1


class BatchPointwiseOpsPreGradFusion(BatchPointwiseOpsFusionFactory):
    """
    Batch pointwise ops (e.g., sigmoid, relu, tanh) fusion in pre grad pass.
    We fuse it in random place, and the introduced stack node may be merged in split cat.
    """

    def __init__(self, op, **kwargs) -> None:
        super().__init__(op, **kwargs)
        self.op = op

    def match(self, node: torch.fx.Node):
        input = get_arg_value(node, 0, "input")
        if CallFunctionVarArgs(self.op).match(node) and is_node_meta_valid(node):
            if self.graph_search_options.get("fuse_nodes_with_same_parent", False):
                # pyre-fixme[16]
                parent = node.args[0]
                parent = parent.target if parent is not None else ""  # type: ignore[union-attr]
            else:
                parent = ""
            # for relu op, we also use the inplace to construct the key
            group_key = (
                "batch_" + self.op.__name__.lower().split(".")[0],
                str(input.meta["example_value"].shape),
                str(node.kwargs.get("inplace", False)),
                str(parent),
            )
        else:
            group_key = None
        return group_key

    def fuse(self, graph: torch.fx.GraphModule, subset: list[torch.fx.Node]):
        batch_nodes = []
        batch_inputs = []
        batch_inputs_metadata = []

        for node in subset:
            batch_nodes.append(node)
            input = get_arg_value(node, 0, "input")
            batch_inputs.append(input)
            batch_inputs_metadata.append(input.meta["example_value"])

        with graph.inserting_before(subset[0]):  # type: ignore[operator]
            stack_inputs = graph.call_function(  # type: ignore[operator]
                torch.stack, args=(batch_inputs,), kwargs={"dim": 0}
            )
            update_stack_example_value(stack_inputs, batch_inputs_metadata)
            if self.op is torch.nn.functional.relu:
                batch_op = graph.call_function(  # type: ignore[operator]
                    self.op,
                    args=(stack_inputs,),
                    kwargs={"inplace": subset[0].kwargs.get("inplace", False)},
                )
                batch_op.meta["example_value"] = self.op(
                    stack_inputs.meta["example_value"],
                    # pyrefly: ignore [bad-argument-type]
                    inplace=subset[0].kwargs.get("inplace", False),
                )
            else:
                batch_op = graph.call_function(  # type: ignore[operator]
                    self.op,
                    args=(stack_inputs,),
                )
                batch_op.meta["example_value"] = self.op(
                    stack_inputs.meta["example_value"]
                )
            unbind_op = graph.call_function(  # type: ignore[operator]
                torch.unbind, args=(batch_op,), kwargs={"dim": 0}
            )
            unbind_op.meta["example_value"] = torch.unbind(
                batch_op.meta["example_value"], dim=0
            )
            for i, node in enumerate(batch_nodes):
                with graph.inserting_after(unbind_op):  # type: ignore[operator]
                    getitem = graph.call_function(operator.getitem, args=(unbind_op, i))  # type: ignore[operator]
                node.replace_all_uses_with(getitem)
                getitem.meta.update(node.meta)
                graph.erase_node(node)  # type: ignore[operator]
        counters["inductor"]["batch_" + self.op.__name__.lower().split(".")[0]] += 1


class BatchPointwiseOpsPostGradFusion(BatchPointwiseOpsFusionFactory):
    """
    Batch pointwise ops (e.g., sigmoid, relu, tanh) fusion in post grad pass.
    The introduced stack node may be merged in split cat.
    """

    def __init__(self, op, **kwargs) -> None:
        super().__init__(op, **kwargs)
        self.op = op

    def match(self, node: torch.fx.Node):
        input = get_arg_value(node, 0, "input")
        if CallFunctionVarArgs(self.op).match(node) and is_node_meta_valid(node):
            # for relu op, we also use the inplace to construct the key
            # we batch the ops with same parent to enable followup split cat
            parent = node.args[0]
            parent = (
                parent.target  # type: ignore[union-attr]
                if self.graph_search_options.get("fuse_nodes_with_same_parent", False)
                else ""
            )
            group_key = (
                "batch_aten_" + self.op.__name__.lower().split(".")[0],
                str(input.meta["val"].shape),
                str(node.kwargs.get("inplace", False)),
                # pyre-fixme[16]
                str(parent),
            )
        else:
            group_key = None
        return group_key

    def fuse(self, graph: torch.fx.GraphModule, subset: list[torch.fx.Node]):
        batch_nodes = []
        batch_inputs = []
        batch_inputs_metadata = []

        for node in subset:
            batch_nodes.append(node)
            input = get_arg_value(node, 0, "input")
            batch_inputs.append(input)
            batch_inputs_metadata.append(input.meta["val"])

        with graph.inserting_before(subset[0]):  # type: ignore[operator]
            stack_inputs = decompose_stack(graph, batch_inputs)
            update_stack_example_value(stack_inputs, batch_inputs_metadata)
            batch_op = graph.call_function(  # type: ignore[operator]
                self.op,
                args=(stack_inputs,),
            )
            for i, node in enumerate(batch_nodes):
                with graph.inserting_after(batch_op):  # type: ignore[operator]
                    getitem = graph.call_function(aten.select, args=(batch_op, 0, i))  # type: ignore[operator]
                node.replace_all_uses_with(getitem)
                getitem.meta.update(node.meta)
                graph.erase_node(node)  # type: ignore[operator]
        counters["inductor"][
            "batch_aten_" + self.op.__name__.lower().split(".")[0]
        ] += 1


class BatchMathOpsPreGradFusion(BatchPointwiseOpsFusionFactory):
    """
    Batch simple math related ops such as nan_to_num in pre grad pass.
    """

    def __init__(self, op, **kwargs):
        super().__init__(op, **kwargs)
        self.op = op

    def _get_non_input_kwargs(self, node: torch.fx.Node) -> dict[str, Any] | None:
        """All arguments except `input` as kwargs, with defaults filled in."""
        try:
            normalized = normalize_function(
                self.op,
                node.args,
                node.kwargs,
                # otherwise clamp's Scalar and Tensor overloads are ambiguous
                arg_types=(torch.Tensor,),
                normalize_to_only_use_kwargs=True,
            )
        except TypeError:
            return None
        if normalized is None:
            return None
        normalized.kwargs.pop("input")
        return normalized.kwargs

    def match(self, node: torch.fx.Node):
        if not self._match_op(node) or not is_node_meta_valid(node):
            return None

        kwargs = self._get_non_input_kwargs(node)
        # one batched call can't replay per-node mutation or tensor arguments
        if (
            kwargs is None
            or kwargs.get("inplace")
            or any(isinstance(v, torch.fx.Node) for v in kwargs.values())
        ):
            return None

        input = get_arg_value(node, 0, "input")
        # check the input has the same shape and its users have the same target
        # check all clamp operators have the same min and max values, and
        # nan_to_num operators use the same default value.
        child = next(iter(node.users.keys()))
        return (
            str(input.meta["example_value"].shape),
            str(kwargs),
            str(child.target),
        )

    def _match_op(self, node: torch.fx.Node) -> MatchResult:
        return CallFunctionVarArgs(self.op).match(node)

    def fuse(self, graph: torch.fx.GraphModule, subset: list[torch.fx.Node]):
        batch_nodes = []
        batch_inputs = []
        batch_inputs_metadata = []
        kwargs = self._get_non_input_kwargs(subset[0])
        if kwargs is None:
            raise AssertionError("matched node could not be normalized")

        for node in subset:
            batch_nodes.append(node)
            input = get_arg_value(node, 0, "input")
            batch_inputs.append(input)
            batch_inputs_metadata.append(input.meta["example_value"])

        with graph.inserting_before(subset[0]):  # type: ignore[operator]
            stack_inputs = graph.call_function(  # type: ignore[operator]
                torch.stack, args=(batch_inputs,), kwargs={"dim": 0}
            )
            update_stack_example_value(stack_inputs, batch_inputs_metadata)
            batch_op = graph.call_function(  # type: ignore[operator]
                self.op,
                args=(stack_inputs,),
                kwargs=kwargs,
            )
            batch_op.meta["example_value"] = self.op(
                stack_inputs.meta["example_value"], **kwargs
            )
            unbind_op = graph.call_function(  # type: ignore[operator]
                torch.unbind, args=(batch_op,), kwargs={"dim": 0}
            )
            unbind_op.meta["example_value"] = torch.unbind(
                batch_op.meta["example_value"], dim=0
            )
            for i, node in enumerate(batch_nodes):
                with graph.inserting_after(unbind_op):  # type: ignore[operator]
                    getitem = graph.call_function(operator.getitem, args=(unbind_op, i))  # type: ignore[operator]
                node.replace_all_uses_with(getitem)
                getitem.meta.update(node.meta)
                graph.erase_node(node)  # type: ignore[operator]
        counters["inductor"]["batch_" + self.op.__name__.lower().split(".")[0]] += 1


@register_fusion("batch_tanh")
class BatchTanhPreGradFusion(BatchPointwiseOpsPreGradFusion):
    def __init__(self, **kwargs) -> None:
        super().__init__(torch.tanh, **kwargs)


@register_fusion("batch_sigmoid")
class BatchSigmoidPreGradFusion(BatchPointwiseOpsPreGradFusion):
    def __init__(self, **kwargs) -> None:
        super().__init__(torch.sigmoid, **kwargs)


@register_fusion("batch_relu")
class BatchReLuPreGradFusion(BatchPointwiseOpsPreGradFusion):
    def __init__(self, **kwargs) -> None:
        super().__init__(torch.nn.functional.relu, **kwargs)


@register_fusion("batch_detach")
class BatchDetachPreGradFusion(BatchMathOpsPreGradFusion):
    def __init__(self, **kwargs):
        super().__init__(torch.detach, **kwargs)

    def _match_op(self, node: torch.fx.Node) -> MatchResult:
        return CallFunctionVarArgs(torch.detach).match(node) or CallMethodVarArgs(
            "detach"
        ).match(node)


@register_fusion("batch_nan_to_num")
class BatchNanToNumPreGradFusion(BatchMathOpsPreGradFusion):
    def __init__(self, **kwargs):
        super().__init__(torch.nan_to_num, **kwargs)


@register_fusion("batch_clamp")
class BatchClampPreGradFusion(BatchMathOpsPreGradFusion):
    def __init__(self, **kwargs):
        super().__init__(torch.clamp, **kwargs)


@register_fusion("batch_dropout")
class BatchDropoutPreGradFusion(BatchMathOpsPreGradFusion):
    def __init__(self, **kwargs):
        super().__init__(torch.nn.functional.dropout, **kwargs)


@register_fusion("batch_aten_tanh", pre_grad=False)
class BatchTanhPostGradFusion(BatchPointwiseOpsPostGradFusion):
    def __init__(self, **kwargs) -> None:
        super().__init__(aten.tanh.default, **kwargs)


@register_fusion("batch_aten_sigmoid", pre_grad=False)
class BatchSigmoidPostGradFusion(BatchPointwiseOpsPostGradFusion):
    def __init__(self, **kwargs) -> None:
        super().__init__(aten.sigmoid.default, **kwargs)


@register_fusion("batch_aten_relu", pre_grad=False)
class BatchReLuPostGradFusion(BatchPointwiseOpsPostGradFusion):
    def __init__(self, **kwargs) -> None:
        super().__init__(aten.relu.default, **kwargs)


@register_fusion("batch_aten_add", pre_grad=False)
class BatchAddPostGradFusion(BatchPointwiseMathOpsPostGradFusion):
    def __init__(self, **kwargs) -> None:
        super().__init__(aten.add.Tensor, **kwargs)


@register_fusion("batch_aten_sub", pre_grad=False)
class BatchSubPostGradFusion(BatchPointwiseMathOpsPostGradFusion):
    def __init__(self, **kwargs) -> None:
        super().__init__(aten.sub.Tensor, **kwargs)


@register_fusion("batch_aten_div", pre_grad=False)
class BatchDivPostGradFusion(BatchPointwiseMathOpsPostGradFusion):
    def __init__(self, **kwargs) -> None:
        super().__init__(aten.div.Tensor, **kwargs)


@register_fusion("batch_aten_mul", pre_grad=False)
class BatchMulPostGradFusion(BatchPointwiseMathOpsPostGradFusion):
    def __init__(self, **kwargs) -> None:
        super().__init__(aten.mul.Tensor, **kwargs)


class _OrderedSet:
    def __init__(self, param=None) -> None:
        if param:
            self.rep = OrderedDict(dict.fromkeys(param))
        else:
            self.rep = OrderedDict()

    def __contains__(self, o) -> bool:
        return o in self.rep

    def __len__(self) -> int:
        return self.rep.__len__()

    def append(self, o):
        self.rep[o] = None

    def __iter__(self):
        return self.rep.keys().__iter__()


def find_independent_subset_greedy(
    node_list: Iterable[torch.fx.Node],
    graph_search_options: dict[str, Any],
) -> Iterator[Iterable[torch.fx.Node]]:
    """
    Yields a list of subsets of `node_list` where no element in the subset
    depends on any other element in the subset. This results in a set of
    independent nodes which can be fused together.

    The order of `node_list` is preserved within each subset so we can benefit
    from split-cat elimination in later passes.

    During iteration it is only safe to mutate the graph by changing the nodes
    that have been returned.

    graph_search_options:
      - min_fuse_set_size: Minimum size of the subset to consider. Subsets below
        this size will be ignored.
      - max_fuse_set_size: Maximum size of the subset to consider. Subsets will
        be broken to be at most this size.
    """

    # Compute all the children of `node` which are members of
    # `interesting_nodes`.
    def find_dependent_nodes(node, interesting_nodes):
        visited_node_set = OrderedSet[torch.fx.Node]()
        dep_set = OrderedSet[torch.fx.Node]()

        work = [node]
        while work:
            node = work.pop()
            for input_node in node.all_input_nodes:
                if input_node in interesting_nodes:
                    dep_set.add(input_node)

                if input_node not in visited_node_set:
                    visited_node_set.add(input_node)
                    work.append(input_node)

        return dep_set

    min_fuse_set_size = graph_search_options["min_fuse_set_size"]
    max_fuse_set_size = graph_search_options["max_fuse_set_size"]

    # node_list needs to be a set because we only track the nodes that are left
    # in it (and we want to do the `in` on a set, not a list). But we want to
    # keep the correct order.
    node_list = _OrderedSet(node_list)

    cache: dict[torch.fx.Node, OrderedSet[torch.fx.Node]] = {}
    while node_list:
        subset: list[torch.fx.Node] = []
        subset_deps = OrderedSet[torch.fx.Node]()

        next_round_node_list = _OrderedSet()
        for node in node_list:
            if len(subset) >= max_fuse_set_size or node in subset_deps:
                next_round_node_list.append(node)
                continue

            dep_set = cache.pop(node, None)
            if dep_set is None:
                dep_set = find_dependent_nodes(node, node_list)

            if not dep_set.intersection(subset):
                subset.append(node)
                subset_deps.update(dep_set)
            else:
                next_round_node_list.append(node)
                cache[node] = dep_set

        if len(subset) >= min_fuse_set_size:
            # Careful here - the caller uses the subsets to fuse nodes together
            # so we need to clear any cache entry that contains one of the
            # returned nodes because the dependency list could be different
            # (larger) after the merge.
            cache = {k: v for k, v in cache.items() if v.isdisjoint(subset)}
            yield subset

        node_list = next_round_node_list


def get_fusion_candidates(
    rule: GroupBatchFusionBase,
    root_node: torch.fx.Node,
    fused_set: OrderedSet[torch.fx.Node],
) -> collections.defaultdict[Any, list[torch.fx.Node]]:
    """
    Search fusion candidates for a specific rule using BFS starting from the root node.
    We only search the subgraph within graph_search_options["max_fuse_search_depth"].
    """
    q: collections.deque[tuple[int, torch.fx.Node]] = collections.deque()

    candidate_dict: collections.defaultdict[Any, list[torch.fx.Node]] = (
        collections.defaultdict(list)
    )

    if root_node.target in SEARCH_EXCLUSIONS:
        return candidate_dict

    visited_set = OrderedSet[torch.fx.Node]()

    for next_node in root_node.all_input_nodes:
        q.append((1, next_node))
        visited_set.add(next_node)

    while len(q) > 0:
        depth, node = q.popleft()

        if node in fused_set:
            continue

        key = rule.match(node)
        if key is not None:
            candidate_nodes = candidate_dict[key]
            if node not in candidate_nodes:
                candidate_nodes.append(node)
        else:
            if depth < rule.graph_search_options["max_fuse_search_depth"]:
                for next_node in node.all_input_nodes:
                    if next_node not in visited_set:
                        visited_set.add(next_node)
                        q.append((depth + 1, next_node))

    return candidate_dict


def apply_group_batch_fusion(graph: torch.fx.GraphModule, rule: GroupBatchFusionBase):
    stable_topological_sort(graph)  # type: ignore[arg-type]
    # Rules group nodes by mutation region; the ids must follow the sorted order.
    compute_mutation_region_ids(graph)  # type: ignore[arg-type]
    fused_set = OrderedSet[torch.fx.Node]()
    declined = OrderedSet()
    log_to_scuba = False

    for node in reversed(graph.nodes):  # type: ignore[arg-type]
        candidates = get_fusion_candidates(rule, node, fused_set)

        for key, candidate_nodes in candidates.items():
            if len(candidate_nodes) < rule.graph_search_options["min_fuse_set_size"]:
                continue

            for subset in find_independent_subset_greedy(
                candidate_nodes, rule.graph_search_options
            ):
                subset_key = frozenset(subset)
                if subset_key in declined:
                    # This exact subset was declined; skip the re-match and
                    # the full-ancestor walk for it.
                    continue
                if rule.fuse(graph, subset) is False:
                    declined.add(subset_key)
                    log.debug(
                        "%s declined a subset of %s nodes",
                        rule.__class__.__name__,
                        len(list(subset)),
                    )
                    continue
                fused_set.update(subset)
                log.debug(
                    f"{rule.__class__.__name__}: key = {key}; subset size = {len(list(subset))}"  # noqa: G004
                )
                log_to_scuba = True
    if log_to_scuba:
        # A fused node is inserted at its group's last member, which can follow
        # users of the earlier members. Move those users after it.
        stable_topological_sort(graph)  # type: ignore[arg-type]

        from torch.fx._lazy_graph_module import _LazyGraphModule

        # Force graph to re-compile otherwise the output python code may be broken
        gm = graph._owning_module
        if isinstance(gm, _LazyGraphModule):
            _LazyGraphModule.recompile()
        else:
            if not isinstance(gm, torch.fx.GraphModule):
                raise AssertionError(f"expected torch.fx.GraphModule, got {type(gm)}")
            gm.recompile()
        name = f"optimus_{str(rule.__class__.__name__)}"
        if "MTIA" in name:
            name = f"cff_{str(rule.__class__.__name__)}"
        trace_structured(
            "artifact",
            metadata_fn=lambda: {
                "name": name,
                "encoding": "string",
            },
            payload_fn=lambda: gm.print_readable(
                print_output=False, include_stride=True, include_device=True
            ),
        )


def generate_fusion_from_config(config_options: dict[str, Any], pre_grad=True):
    fusions: list[GroupBatchFusionBase] = []
    registry = PRE_GRAD_FUSIONS if pre_grad else POST_GRAD_FUSIONS
    for name, options in config_options.items():
        # we skip all patterns from pattern_matcher passes (e.g., split_cat)
        if name not in PRE_GRAD_FUSIONS and name not in POST_GRAD_FUSIONS:
            continue
        fusion_cls = registry.get(name)
        if fusion_cls is None:
            if pre_grad and name in _PRE_GRAD_OPTIONS_FORWARDED_TO_POST_GRAD:
                # The post-grad pass honors this option; see
                # group_batch_fusion_passes.
                continue
            other = (
                "post_grad_fusion_options" if pre_grad else "pre_grad_fusion_options"
            )
            raise KeyError(
                f"{name} is not a {'pre-grad' if pre_grad else 'post-grad'} "
                f"fusion; set it in {other}."
            )
        _options = graph_search_options.copy()
        _options.update(options)
        fusions.append(fusion_cls(graph_search_options=_options))  # type: ignore[operator]
    return fusions


def _option_matches_graph_devices(
    options: dict[str, Any],
    graph_devices: OrderedSet[str],
    name: str = "devices",
) -> bool:
    devices = _normalize_devices(options.get("devices"), name)
    if devices is None:
        return True
    return not graph_devices.isdisjoint(devices)


def group_batch_fusion_passes(
    graph: torch.fx.Graph, pre_grad=True, fusion_options=None
):
    """
    Build the group/batch fusion rules from the configured options and apply
    them to the graph. Pre-grad keys that moved post grad keep working with a
    warning.
    """
    fusions: list[GroupBatchFusionBase] = []
    # we keep all current pre grad fusions to keep
    # current implementation, will remove this later
    if pre_grad:
        fusions += generate_fusion_from_config(
            fusion_options
            if fusion_options is not None
            else config.pre_grad_fusion_options,
            pre_grad=True,
        )
    else:
        post_grad_options = dict(config.post_grad_fusion_options)
        # Keep the old pre-grad key working for fusions that moved post grad.
        # The pristine default is the option's registered default, not a
        # module-level dict that users could patch.
        pristine = config._config["post_grad_fusion_options"].default  # type: ignore[attr-defined]
        for name in _PRE_GRAD_OPTIONS_FORWARDED_TO_POST_GRAD:
            if name not in config.pre_grad_fusion_options:
                continue
            if name in post_grad_options and post_grad_options[name] != pristine.get(
                name
            ):
                warning_once(
                    log,
                    "Fusion option %s is post-grad; the explicit "
                    "post_grad_fusion_options entry was kept. Remove the "
                    "pre_grad_fusion_options entry.",
                    name,
                )
                continue
            if name in post_grad_options:
                warning_once(
                    log,
                    "Fusion option %s is post-grad; the post_grad_fusion_options "
                    "entry matching the shipped default was discarded in favor "
                    "of pre_grad_fusion_options. Remove the "
                    "pre_grad_fusion_options entry.",
                    name,
                )
            else:
                warning_once(
                    log,
                    "Fusion option %s is post-grad; running it post grad. "
                    "Move it from pre_grad_fusion_options to "
                    "post_grad_fusion_options.",
                    name,
                )
            post_grad_options[name] = config.pre_grad_fusion_options[name]
        # Device-scoped defaults must not pay for the search on other
        # devices. The filter applies to every group/batch fusion option. When
        # batch_linear_lhs is the only device-scoped entry (shipped default or
        # explicit opt-in), derive the devices from mm/addmm nodes and drop the
        # option when there are none; other device-scoped options still scan
        # the graph.
        device_scoped = [
            name for name, options in post_grad_options.items() if "devices" in options
        ]
        if device_scoped:
            batch_only = all(name == "batch_linear_lhs" for name in device_scoped)
            if batch_only:
                matmul_nodes = graph.find_nodes(
                    op="call_function", target=aten.mm.default, sort=False
                ) + graph.find_nodes(
                    op="call_function", target=aten.addmm.default, sort=False
                )
                graph_devices = OrderedSet()
                for node in matmul_nodes:
                    value = node.meta.get("val")
                    if isinstance(value, torch.Tensor):
                        graph_devices.add(value.device.type)
            else:
                graph_devices = OrderedSet()
                for node in graph.nodes:
                    value = node.meta.get("val")
                    if isinstance(value, torch.Tensor):
                        graph_devices.add(value.device.type)
            post_grad_options = {
                name: options
                for name, options in post_grad_options.items()
                if _option_matches_graph_devices(options, graph_devices, name)
            }
        fbgemm_fusion_keys = [
            x
            for x in post_grad_options
            if (
                x not in OPTIMUS_EXCLUDE_POST_GRAD
                and post_grad_options[x].get("require_fbgemm", False)
            )
        ]
        fbgemm_fusions = {
            fusion: post_grad_options[fusion] for fusion in fbgemm_fusion_keys
        }
        non_fbgemm_fusions = {
            fusion: post_grad_options[fusion]
            for fusion in post_grad_options
            if fusion not in fbgemm_fusion_keys
        }
        fusions += generate_fusion_from_config(non_fbgemm_fusions, pre_grad=False)
        if has_fbgemm:
            fusions += generate_fusion_from_config(fbgemm_fusions, pre_grad=False)

    for i, rule in enumerate(fusions):
        with GraphTransformObserver(
            graph.owning_module,  # pyrefly: ignore[bad-argument-type]
            f"group_batch_fusion_{i}",
        ):
            apply_group_batch_fusion(graph, rule)  # type: ignore[arg-type]
