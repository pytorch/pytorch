# mypy: allow-untyped-defs
import copy
import operator
from collections.abc import Sequence
from typing import Any, cast, TYPE_CHECKING

import torch
from torch._subclasses.fake_tensor import is_fake_tensor
from torch.distributed.tensor import DeviceMesh, distribute_tensor, DTensor
from torch.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta
from torch.distributed.tensor._op_schema import (
    OpSchema,
    OpSpec,
    OutputSharding,
    OutputSpecType,
)
from torch.distributed.tensor._redistribute import redistribute_local_tensor
from torch.distributed.tensor._sharding_prop import _squeeze_candidate_dims
from torch.distributed.tensor.parallel.style import ColwiseParallel, ParallelStyle
from torch.distributed.tensor.placement_types import (
    _is_shard_like,
    _MaskPartial,
    _StridedShard,
    Placement,
    Replicate,
    Shard,
)
from torch.export import ExportedProgram
from torch.export.exported_program import ExportGraphSignature
from torch.fx import GraphModule
from torch.fx.experimental.proxy_tensor import make_fx
from torch.fx.node import Argument, Node
from torch.fx.passes.infra.pass_base import PassBase, PassResult
from torch.fx.passes.shape_prop import _extract_tensor_metadata
from torch.utils import _pytree as pytree


if TYPE_CHECKING:
    import sympy

    from torch.utils._sympy.value_ranges import ValueRanges


__all__ = ["tensor_parallel_transformation"]

aten = torch.ops.aten


def tensor_parallel_transformation(
    exported_program: ExportedProgram,
    rank: int,
    world_size: int,
    device_type: str,
    parallel_strategies: dict[str, ParallelStyle],
) -> ExportedProgram:
    """
    The entry point function to perform graph transformations on an exported program
    to transform a single-device graph into a tensor parallel graph.

    .. warning::
        This API is experimental and subject to change.
    """

    gm = exported_program.graph_module
    sig = copy.deepcopy(exported_program.graph_signature)
    state_dict = copy.copy(exported_program.state_dict)

    with gm._set_replace_hook(sig.get_replace_hook()):
        res = _TensorParallelTransformPass(
            rank,
            world_size,
            device_type,
            state_dict,
            exported_program.graph_signature,
            parallel_strategies,
            range_constraints=exported_program.range_constraints,
        )(gm)
        if res is None:
            raise AssertionError
        gm = res.graph_module

    return exported_program._update(gm, sig, state_dict=state_dict)


class _TensorParallelTransformPass(PassBase):
    """
    This pass is responsible for transforming a single-device graph into a tensor parallel
    graph. It will mark the OpSpec of each node in the graph, partition the graph into
    distributed graph, then shard the parameters/buffers accordingly.
    """

    def __init__(
        self,
        rank: int,
        world_size: int,
        device_type: str,
        state_dict: dict[str, torch.Tensor],
        graph_signature: ExportGraphSignature,
        parallel_strategies: dict[str, ParallelStyle],
        range_constraints: "dict[sympy.Symbol, ValueRanges] | None" = None,
    ) -> None:
        super().__init__()
        self.rank = rank
        self.mesh = DeviceMesh(device_type, torch.arange(world_size))
        self.state_dict: dict[str, torch.Tensor] = state_dict
        self.graph_signature = graph_signature
        self.parallel_strategies = parallel_strategies
        self.range_constraints = range_constraints

    def call(self, graph_module) -> PassResult:
        gm = copy.deepcopy(graph_module)

        parameter_placements = _generate_parameter_and_buffer_placements(
            list(self.state_dict.keys()), self.parallel_strategies
        )
        placement_strategies = _mark_sharding(
            gm,
            self.graph_signature,
            self.mesh,
            parameter_placements,
            range_constraints=self.range_constraints,
        )
        _partitioner(gm)
        _shard_state_dict(
            self.state_dict, placement_strategies, self.graph_signature, self.mesh
        )
        return PassResult(gm, True)


def _generate_parameter_and_buffer_placements(
    params_and_buffers: list[str],
    parallel_strategies: dict[str, ParallelStyle],
) -> dict[str, Placement]:
    """
    Build parameter placements based on the give parallel style of linear layers.
    """
    parameter_placements: dict[str, Placement] = {}
    for linear_fqn, parallel_style in parallel_strategies.items():
        weight_fqn = f"{linear_fqn}.weight"
        bias_fqn = f"{linear_fqn}.bias"
        if weight_fqn not in params_and_buffers:
            raise AssertionError
        parameter_placements[weight_fqn] = (
            Shard(0) if parallel_style == ColwiseParallel else Shard(1)
        )
        if bias_fqn in params_and_buffers:
            parameter_placements[bias_fqn] = (
                Shard(0) if parallel_style == ColwiseParallel else Replicate()
            )
    return parameter_placements


def _mark_tensor_parallel_shardings(
    gm: GraphModule,
    graph_signature: ExportGraphSignature,
    mesh: DeviceMesh,
    parameter_placements: dict[str, Placement],
) -> dict[Node, OpSpec]:
    """
    Mark the placement strategies of the parameter and buffer placeholder nodes.
    """
    placement_strategies: dict[Node, OpSpec] = {}
    num_params_and_buffers = len(graph_signature.inputs_to_parameters) + len(
        graph_signature.inputs_to_buffers
    )
    placeholder_idx: int = 0
    for node in gm.graph.nodes:
        if node.op == "placeholder":
            if placeholder_idx < num_params_and_buffers:
                fqn: str = _get_input_node_fqn(node.name, graph_signature)
                placement: Placement = (
                    parameter_placements[fqn]
                    if fqn in parameter_placements
                    else Replicate()
                )
                placement_strategies[node] = _create_placement_strategy(
                    node,
                    mesh,
                    placements=(placement,),
                )
                placeholder_idx += 1
            else:
                placement_strategies[node] = _create_placement_strategy(
                    node,
                    mesh,
                    placements=(Replicate(),),
                )
    return placement_strategies


def _get_input_node_fqn(input_name: str, graph_signature: ExportGraphSignature) -> str:
    """
    Return the FQN of an input node.
    """
    if input_name in graph_signature.inputs_to_parameters:
        return graph_signature.inputs_to_parameters[input_name]
    elif input_name in graph_signature.inputs_to_buffers:
        return graph_signature.inputs_to_buffers[input_name]
    else:
        raise ValueError(
            f"{input_name} not found in inputs_to_parameters or inputs_to_buffers"
        )


def _mark_sharding(
    gm: GraphModule,
    graph_signature: ExportGraphSignature,
    mesh: DeviceMesh,
    parameter_placements: dict[str, Placement],
    range_constraints: "dict[sympy.Symbol, ValueRanges] | None" = None,
) -> dict[Node, OpSpec]:
    """
    Mark the sharding strategy for each node in the graph module.
    """
    placement_strategies: dict[Node, OpSpec] = _mark_tensor_parallel_shardings(
        gm,
        graph_signature,
        mesh,
        parameter_placements,
    )

    for node in gm.graph.nodes:
        if node.op == "placeholder":
            if node not in placement_strategies:
                placement_strategies[node] = _create_placement_strategy(
                    node, mesh, placements=(Replicate(),)
                )
            node.meta["sharding"] = placement_strategies[node]
        elif node.op == "call_function":
            if node.target is operator.getitem:
                input_nodes = node.all_input_nodes
                if len(input_nodes) != 1:
                    raise AssertionError(
                        f"non-compute op only support one input now, found node: {node} "
                        f"with length of inputs: {len(node.args)}"
                    )
                arg_strategy = placement_strategies[input_nodes[0]]
                placement_strategies[node] = _create_placement_strategy(
                    node,
                    mesh,
                    placements=arg_strategy.output_spec.placements,
                    input_specs=_get_input_node_specs(node, placement_strategies),
                )
                node.meta["sharding"] = placement_strategies[node]
                node.meta["sharding_input_nodes"] = list(node.all_input_nodes)
            else:
                op_schema = _get_op_schema(node, placement_strategies)

                # get DTensor specs for inputs and outputs
                sharding_propagator = DTensor._op_dispatcher.sharding_propagator
                if (
                    op_schema.op not in sharding_propagator.op_strategy_funcs
                    and op_schema.op not in sharding_propagator.op_to_rules
                    and op_schema.op
                    not in sharding_propagator.op_single_dim_strategy_funcs
                ):
                    # Mark all as replicated
                    output_sharding = _generate_default_output_sharding(
                        node,
                        mesh,
                        op_schema,
                    )
                else:
                    if _op_schema_has_symint(op_schema):
                        output_sharding = (
                            sharding_propagator.propagate_op_sharding_non_cached(
                                op_schema
                            )
                        )
                    else:
                        output_sharding = cast(
                            OutputSharding,
                            sharding_propagator.propagate_op_sharding(op_schema),
                        )
                    _apply_rewritten_args(
                        node, output_sharding, op_schema, range_constraints
                    )
                redistribute_schema = cast(
                    OutputSharding, output_sharding
                ).redistribute_schema
                if redistribute_schema is not None:
                    input_specs = redistribute_schema.args_spec
                    # args_spec has one spec per tensor arg occurrence, in
                    # order (flattening list args when the op needs pytree),
                    # so a node passed twice (e.g. cat([a, a])) has two
                    # entries.
                    input_nodes = [
                        a for a in pytree.tree_leaves(node.args) if isinstance(a, Node)
                    ]
                    if len(input_nodes) != len(input_specs):
                        input_nodes = [a for a in node.args if isinstance(a, Node)]
                    if len(input_nodes) != len(input_specs):
                        raise AssertionError(
                            f"{node}: {len(input_specs)} input specs for "
                            f"{len(input_nodes)} tensor args"
                        )
                else:
                    input_specs = _get_input_node_specs(node, placement_strategies)
                    input_nodes = list(node.all_input_nodes)
                placement_strategies[node] = OpSpec(
                    # pyrefly: ignore [bad-argument-type]
                    output_specs=_get_output_spec_from_output_sharding(output_sharding),
                    input_specs=input_specs,
                )
                node.meta["sharding"] = placement_strategies[node]
                node.meta["sharding_input_nodes"] = input_nodes
        elif node.op == "output":
            node.meta["sharding"] = None
        else:
            raise RuntimeError(f"op code {node.op} not supported")
    return placement_strategies


def _op_schema_has_symint(op_schema: OpSchema) -> bool:
    """Return whether ``op_schema`` carries any symbolic scalar, shape, stride, or placement."""

    def has_sym(arg: object) -> bool:
        if isinstance(arg, (torch.SymInt, torch.SymFloat, torch.SymBool)):
            return True
        if isinstance(arg, DTensorSpec):
            meta = arg.tensor_meta
            if meta is not None and (
                any(isinstance(s, torch.SymInt) for s in meta.shape)
                or any(isinstance(s, torch.SymInt) for s in meta.stride)
            ):
                return True
            for p in arg.placements:
                if isinstance(p, _StridedShard) and isinstance(
                    p.split_factor, torch.SymInt
                ):
                    return True
                if (
                    isinstance(p, _MaskPartial)
                    and p.offset_shape is not None
                    and any(isinstance(s, torch.SymInt) for s in p.offset_shape)
                ):
                    return True
            return False
        if isinstance(arg, (list, tuple)):
            return any(has_sym(x) for x in arg)
        if isinstance(arg, dict):
            return any(has_sym(v) for v in arg.values())
        return False

    return any(has_sym(a) for a in op_schema.args_schema) or (
        bool(op_schema.kwargs_schema)
        and any(has_sym(v) for v in op_schema.kwargs_schema.values())
    )


def _symint_could_be_one(
    size: object,
    range_constraints: "dict[sympy.Symbol, ValueRanges] | None",
) -> bool:
    if not isinstance(size, torch.SymInt):
        return False
    if range_constraints is None:
        return True
    from torch.utils._sympy.value_ranges import bound_sympy

    expr = size.node.expr
    if any(sym not in range_constraints for sym in expr.free_symbols):
        return True
    vr = bound_sympy(expr, range_constraints)
    return bool(vr.lower <= 1 and 1 <= vr.upper)


def _apply_rewritten_args(
    node: Node,
    output_sharding: OutputSharding,
    op_schema: OpSchema,
    range_constraints: "dict[sympy.Symbol, ValueRanges] | None" = None,
) -> None:
    """
    Make ``node`` call the op and non-tensor args that sharding propagation rewrote
    for local shards (e.g. squeeze dims or view shapes), as DTensor dispatch does.
    Raises ``NotImplementedError`` when rewritten args contain symbolic values, or
    when a squeeze op targets a symbolic dim whose range may include 1 and either
    would be frozen by a ``.dims`` rewrite or precedes a sharded dim whose index
    would shift at runtime.
    """
    schema = output_sharding.redistribute_schema
    sharding_propagator = DTensor._op_dispatcher.sharding_propagator
    if op_schema.op in sharding_propagator.squeeze_op_to_dims_variant:
        post_spec = cast(
            DTensorSpec,
            schema.args_schema[0] if schema is not None else op_schema.args_schema[0],
        )
        if post_spec.tensor_meta is not None:
            global_shape = post_spec.tensor_meta.shape
            ndim = len(global_shape)
            candidate_dims = _squeeze_candidate_dims(
                op_schema.op, op_schema.args_schema, ndim
            )
            sharded_dims = {
                p.dim
                for p in post_spec.placements
                if _is_shard_like(p)  # type: ignore[union-attr]
            }
            for d in candidate_dims:
                if 0 <= d < ndim and _symint_could_be_one(
                    global_shape[d], range_constraints
                ):
                    if output_sharding.use_val_from_redistribute_schema or any(
                        k > d for k in sharded_dims
                    ):
                        raise NotImplementedError(
                            f"{node}: {op_schema.op} with symbolic candidate dim {d} "
                            f"whose range may include 1 (shape={global_shape}, "
                            f"placements={post_spec.placements}) is not supported in "
                            "tensor_parallel_transformation."
                        )

    if not output_sharding.use_val_from_redistribute_schema or schema is None:
        return

    def has_spec(arg: object) -> bool:
        return pytree.tree_any(lambda a: isinstance(a, DTensorSpec), arg)

    def has_symbolic_non_spec(arg: object) -> bool:
        if has_spec(arg):
            return False
        return pytree.tree_any(
            lambda a: isinstance(a, (torch.SymInt, torch.SymFloat, torch.SymBool)), arg
        )

    if any(has_symbolic_non_spec(a) for a in schema.args_schema) or any(
        has_symbolic_non_spec(v) for v in schema.kwargs_schema.values()
    ):
        raise NotImplementedError(
            f"{node}: rewriting local args to symbolic values "
            f"({schema.args_schema}, {schema.kwargs_schema}) is not supported in "
            "tensor_parallel_transformation."
        )

    node.target = schema.op
    node.args = tuple(
        node.args[i] if has_spec(arg) else cast(Argument, arg)
        for i, arg in enumerate(schema.args_schema)
    )
    node.kwargs = {
        k: node.kwargs[k] if has_spec(v) else cast(Argument, v)
        for k, v in schema.kwargs_schema.items()
    }


def _get_output_spec_from_output_sharding(
    output_sharding: OutputSharding,
) -> DTensorSpec:
    """
    Util function to extract output spec from output sharding.
    """
    if isinstance(output_sharding.output_spec, DTensorSpec):
        return output_sharding.output_spec
    else:
        # For ops that return multiple outputs, the outputs should have the same output spec
        if not isinstance(output_sharding.output_spec, Sequence):
            raise AssertionError
        if output_sharding.output_spec[0] is None:
            raise AssertionError
        spec = copy.copy(output_sharding.output_spec[0])
        spec.tensor_meta = None
        return spec


def _create_placement_strategy(
    node: Node,
    mesh: DeviceMesh,
    placements: tuple[Placement, ...],
    input_specs: Sequence[DTensorSpec] | None = None,
) -> OpSpec:
    """
    Util function to construct an OpSpec for a given node.
    """
    placement = OpSpec(
        input_specs=input_specs,
        output_specs=DTensorSpec(
            mesh=mesh,
            placements=placements,
        ),
    )
    _populate_tensor_meta(node, placement.output_specs)
    return placement


def _populate_tensor_meta(node: Node, output_spec: OutputSpecType) -> None:
    """
    Util function to populate tensor meta of output_spec based on node metadata.
    """
    if isinstance(node.meta["val"], Sequence):
        if not isinstance(output_spec, Sequence):
            raise AssertionError
        for spec, fake_tensor in zip(output_spec, node.meta["val"]):
            if spec is None:
                raise AssertionError
            spec.tensor_meta = TensorMeta(
                shape=fake_tensor.shape,
                stride=fake_tensor.stride(),
                dtype=fake_tensor.dtype,
            )
    else:
        if not isinstance(output_spec, DTensorSpec):
            raise AssertionError
        output_spec.tensor_meta = TensorMeta(
            shape=node.meta["val"].shape,
            stride=node.meta["val"].stride(),
            dtype=node.meta["val"].dtype,
        )


def _generate_default_output_sharding(
    node: Node,
    mesh: DeviceMesh,
    op_schema: OpSchema,
) -> OutputSharding:
    """
    Util function to create a default output sharding that suggests Replicate placement for both args and outputs.
    """

    def update_arg_spec(arg_spec: DTensorSpec) -> DTensorSpec:
        return DTensorSpec(
            mesh=arg_spec.mesh,
            placements=(Replicate(),),
            tensor_meta=arg_spec.tensor_meta,
        )

    new_op_schema = OpSchema(
        op=op_schema.op,
        args_schema=pytree.tree_map_only(
            DTensorSpec, update_arg_spec, op_schema.args_schema
        ),
        kwargs_schema=op_schema.kwargs_schema,
    )

    def create_output_spec(tensor: torch.Tensor) -> DTensorSpec:
        return DTensorSpec(
            mesh=mesh,
            placements=(Replicate(),),
            tensor_meta=TensorMeta(
                shape=tensor.shape,
                stride=tensor.stride(),
                dtype=tensor.dtype,
            ),
        )

    return OutputSharding(
        output_spec=pytree.tree_map_only(
            is_fake_tensor, create_output_spec, node.meta["val"]
        ),
        redistribute_schema=new_op_schema,
        needs_redistribute=True,
    )


def _partitioner(gm: torch.fx.GraphModule) -> torch.fx.GraphModule:
    """
    Graph partitioner that partitions the single device graph
    to distributed graph
    """
    for node in gm.graph.nodes:
        node_sharding = node.meta["sharding"]
        if node.op == "placeholder":
            out_spec = node_sharding.output_spec
            local_val = _partition_val(node.meta["val"], out_spec)
            # update node value
            node.meta["val"] = local_val
        elif node.op == "call_function":
            out_spec = node_sharding.output_spec
            # check if there's misaligned sharding, insert reshard if there is
            expected_input_specs = node_sharding.input_specs
            # Map each input node to the spec its uses expect; input_specs is
            # aligned with node.meta["sharding_input_nodes"], which can list a
            # node more than once.
            desired_specs: dict[Node, DTensorSpec] = {}
            if expected_input_specs is None:
                desired_specs = dict.fromkeys(
                    node.all_input_nodes, cast(DTensorSpec, out_spec)
                )
            else:
                for input_arg, spec in zip(
                    node.meta["sharding_input_nodes"],
                    expected_input_specs,
                    strict=True,
                ):
                    if desired_specs.setdefault(input_arg, spec) != spec:
                        raise NotImplementedError(
                            f"{node}: input {input_arg} is used with different "
                            f"shardings ({desired_specs[input_arg]} and {spec})"
                        )
            for input_arg, desired_spec in desired_specs.items():
                input_arg_spec = input_arg.meta["sharding"].output_spec
                if input_arg_spec != desired_spec:
                    _insert_reshard_gm(
                        gm, node, input_arg, input_arg_spec, desired_spec
                    )
            # convert output val to its local component
            output_val = node.meta["val"]
            node.meta["val"] = _partition_val(output_val, out_spec)
        elif node.op == "output":
            for input_arg in node.all_input_nodes:
                # input args of output should be Replicate, otherwise redistribution is needed.
                input_args_to_check: Sequence[Node] = (
                    input_arg if isinstance(input_arg, Sequence) else [input_arg]
                )
                for arg in input_args_to_check:
                    arg_sharding = arg.meta["sharding"]
                    arg_spec = arg_sharding.output_spec
                    desired_spec = copy.copy(arg_spec)
                    desired_spec.placements = (Replicate(),)
                    if arg_spec != desired_spec:
                        _insert_reshard_gm(gm, node, arg, arg_spec, desired_spec)
        else:
            raise RuntimeError(f"op code {node} not supported")

    _clean_up_graph_metadata(gm)
    gm.graph.lint()
    gm.recompile()
    return gm


def _partition_val(val: Any, spec: DTensorSpec) -> Any:
    """
    util function to convert a full tensor val to its local component
    """
    if isinstance(val, torch.Tensor):
        local_shard = val
        if val.ndim == 0:
            # If it's already a scalar tensor, it is already local, we don't
            # need to do anything
            return local_shard

        for idx, placement in enumerate(spec.placements):
            # NOTE: is_shard() does not match _StridedShard; see _is_shard_like().
            if placement.is_shard():
                placement = cast(Shard, placement)
                num_chunks = spec.mesh.size(mesh_dim=idx)
                my_coord = spec.mesh.get_coordinate()
                if my_coord is None:
                    raise AssertionError("current rank not in mesh!")
                my_coord_on_mesh_dim = my_coord[idx]
                local_shard = placement._select_split_tensor(
                    local_shard,
                    num_chunks,
                    my_coord_on_mesh_dim,
                    with_padding=False,
                    contiguous=True,
                    clone=False,
                )
        return local_shard
    elif isinstance(val, (list, tuple)):
        return val.__class__(_partition_val(v, spec) for v in val)
    else:
        raise RuntimeError(f"val type {type(val)} not supported")


def _insert_reshard_gm(
    gm: torch.fx.GraphModule,
    node: Node,
    input_arg: Node,
    input_arg_spec: DTensorSpec,
    desired_spec: DTensorSpec,
) -> None:
    """
    Transform the graph for tensor redistribution.
    """
    input_arg_spec = input_arg_spec.shallow_copy_with_tensor_meta(
        input_arg.meta["tensor_meta"]
    )
    desired_spec = desired_spec.shallow_copy_with_tensor_meta(
        input_arg.meta["tensor_meta"]
    )
    input_arg_tensor = input_arg.meta["val"]

    # insert reshard operation
    def reshard_fn(local_tensor: torch.Tensor) -> torch.Tensor:
        return redistribute_local_tensor(
            local_tensor,
            input_arg_spec,
            desired_spec,
        )

    reshard_gm = make_fx(reshard_fn)(input_arg_tensor)
    reshard_gm_nodes = list(reshard_gm.graph.nodes)
    input_node = reshard_gm_nodes[0]
    with gm.graph.inserting_before(node):
        # copy nn_module_stack metadata for output, all-reduce nodes
        for reshard_node in reshard_gm.graph.nodes:
            if reshard_node.op not in ["placeholder", "output"]:
                reshard_node.meta["nn_module_stack"] = (
                    copy.copy(input_arg.meta["nn_module_stack"])
                    if input_arg.op != "placeholder"
                    else copy.copy(node.meta["nn_module_stack"])
                )
        output_node = gm.graph.graph_copy(
            reshard_gm.graph,
            val_map={
                input_node: input_arg,
            },
        )
    node.replace_input_with(input_arg, output_node)  # type: ignore[arg-type]


def _clean_up_graph_metadata(gm: torch.fx.GraphModule) -> None:
    """
    Clean up the graph by removing sharding and partitioning related metadata
    """
    for node in gm.graph.nodes:
        if "sharding" in node.meta:
            del node.meta["sharding"]
        node.meta.pop("sharding_input_nodes", None)
        if "val" in node.meta and isinstance(node.meta["val"], torch.Tensor):
            local_tensor_meta = _extract_tensor_metadata(node.meta["val"])
            node.meta["tensor_meta"] = local_tensor_meta


def _get_input_node_specs(
    node: Node, placement_strategies: dict[Node, OpSpec]
) -> tuple[DTensorSpec, ...]:
    """
    Get the input specs of a node.
    """
    input_specs_list: list[DTensorSpec] = []
    for input_arg in node.all_input_nodes:
        if input_arg in placement_strategies:
            output_spec = placement_strategies[input_arg].output_specs
            if not isinstance(output_spec, DTensorSpec):
                raise AssertionError
            input_specs_list.append(output_spec)
        else:
            raise ValueError(f"{input_arg} does not have output_spec populated.")
    return tuple(input_specs_list)


def _get_op_schema(node: Node, placement_strategies: dict[Node, OpSpec]) -> OpSchema:
    """
    Util function to construct the operator schema of a node.
    """
    op = cast(torch._ops.OpOverload, node.target)
    args_schema_list = pytree.tree_map_only(
        Node, lambda arg: placement_strategies[arg].output_specs, node.args
    )
    # Use the op's registered RuntimeSchemaInfo, as DTensor dispatch does, so
    # needs_pytree lets propagation see tensor specs inside list args (e.g.
    # cat, index.Tensor) and static_argnum / static_kwargkey match dispatch.
    sharding_propagator = DTensor._op_dispatcher.sharding_propagator
    schema_info = sharding_propagator.op_to_schema_info.get(op)
    if schema_info is None:
        schema_info = sharding_propagator.op_to_schema_info_for_single_dim_strategy.get(
            op
        )
    op_schema = OpSchema(
        op=op,
        args_schema=tuple(args_schema_list),
        kwargs_schema=cast(dict[str, object], node.kwargs),
        schema_info=schema_info,
    )
    return op_schema


def _shard_state_dict(
    state_dict: dict[str, torch.Tensor],
    placement_strategies: dict[Node, OpSpec],
    graph_signature: ExportGraphSignature,
    mesh: DeviceMesh,
) -> None:
    """
    Inplace partition the weights based on the OpSpec
    """
    for node, op_spec in placement_strategies.items():
        if node.op != "placeholder":
            continue
        if node.name in graph_signature.inputs_to_parameters:
            fqn = graph_signature.inputs_to_parameters[node.name]
        elif node.name in graph_signature.inputs_to_buffers:
            fqn = graph_signature.inputs_to_buffers[node.name]
        else:
            continue
        if fqn not in state_dict:
            raise AssertionError(f"{fqn} not found in state dict: {state_dict.keys()}")

        original_param = state_dict[fqn]
        dtensor_param = distribute_tensor(
            original_param,
            mesh,
            op_spec.output_spec.placements,
        )
        local_param = dtensor_param.to_local()
        state_dict[fqn] = (
            torch.nn.Parameter(local_param)
            if isinstance(original_param, torch.nn.Parameter)
            else local_param
        )
