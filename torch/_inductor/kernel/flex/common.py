# mypy: allow-untyped-defs
"""Common utilities and functions for flex attention kernels"""

import math
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from typing import Any, cast, TYPE_CHECKING, TypeVar

import sympy

import torch
from torch._inductor.virtualized import V
from torch.utils._ordered_set import OrderedSet
from torch.utils._pytree import tree_map, tree_map_only
from torch.utils._sympy.functions import FloorDiv, Mod


if TYPE_CHECKING:
    from torch._inductor.codegen.cuda_combined_scheduling import _IntLike
else:
    _IntLike = int | sympy.Expr


from ...ir import (
    ComputedBuffer,
    ExternKernel,
    FixedLayout,
    FlexibleLayout,
    get_fill_order,
    InputBuffer,
    IRNode,
    MutationLayoutSHOULDREMOVE,
    Scatter,
    StorageBox,
    Subgraph,
    TensorBox,
)
from ...lowering import (
    _full,
    check_and_broadcast_indices,
    expand,
    index_output_size_and_inner_fn,
    to_dtype,
)
from ...select_algorithm import AlgorithmSelectorCache, realize_inputs
from ...utils import load_template


SubgraphResults = list[ComputedBuffer | None] | ComputedBuffer | None


def can_skip_boundary_checks(seq_len, sparse_block_size) -> bool:
    """True when per-tile bounds masking can be skipped along this dim.

    This is decided before a config is chosen, so divisibility is checked
    against 128, the max (and LCM) of all candidate pow2 tile sizes for
    inner block_m/n.
    """
    return V.graph.sizevars.statically_known_true(
        sympy.And(
            sympy.Eq(Mod(seq_len, 128), 0),
            sympy.Or(
                sympy.Eq(Mod(seq_len, sparse_block_size), 0),
                sympy.Ge(sparse_block_size, seq_len),
            ),
        )
    )


def is_tensor_ir_node(node: object) -> bool:
    return isinstance(node, IRNode) and node.has_tensor_output()


def _flex_kernel_options_example(kind: str) -> str:
    match kind:
        case "backward":
            return (
                "kernel_options={'bwd_BLOCK_M1': 32, 'bwd_BLOCK_N1': 32, "
                "'bwd_BLOCK_M2': 32, 'bwd_BLOCK_N2': 32, "
                "'bwd_num_stages': 1, 'bwd_num_warps': 4}"
            )
        case _:
            return (
                "kernel_options={'fwd_BLOCK_M': 32, 'fwd_BLOCK_N': 64, "
                "'fwd_num_stages': 1, 'fwd_num_warps': 4}"
            )


def _flex_kernel_tuning_options(kind: str) -> str:
    match kind:
        case "backward":
            return (
                "BLOCK_M1, BLOCK_N1, BLOCK_M2, BLOCK_N2, num_warps, and "
                "num_stages; use the bwd_ prefix to set backward-only options"
            )
        case "decode":
            return (
                "BLOCK_M, BLOCK_N, num_warps, and num_stages; use the fwd_ "
                "prefix to set decode-only options"
            )
        case _:
            return (
                "BLOCK_M, BLOCK_N, num_warps, and num_stages; use the fwd_ "
                "prefix to set forward-only options"
            )


def zeros_and_scatter_lowering(shape: list[int], indices, values):
    """To support backwards on captured buffers we register a specific lowering for our specific custom up"""
    # Always accumulate into fp32 then cast
    grad = _full(0, values.get_device(), torch.float32, shape)
    if not isinstance(grad, TensorBox):
        raise AssertionError(f"Expected TensorBox, got {type(grad)}")
    grad.realize()
    x_size = grad.get_size()
    values = to_dtype(values, grad.get_dtype())
    device = grad.get_device()
    if device is None:
        raise AssertionError("device must not be None")
    if not indices:
        if shape:
            raise AssertionError(
                "zeros_and_scatter with no indices only supports scalar outputs"
            )
        expected_vals_size = values.get_size()

        def inner_fn(index):
            return []

    else:
        indices_loaders = [i.make_loader() if i is not None else None for i in indices]
        indices, tensor_indices = check_and_broadcast_indices(
            indices, grad.get_device()
        )
        # We can use the first one since they are all required to be the same size
        tensor_size = list(indices[tensor_indices[0]].get_size())
        indexed_size = [x_size[i] for i in range(len(indices))]

        expected_vals_size, inner_fn = index_output_size_and_inner_fn(
            x_size,
            indices,
            tensor_indices,
            tensor_size,
            indices_loaders,
            indexed_size,
            None,
            check=True,
        )
        values = expand(values, expected_vals_size)
    scatter = Scatter(
        device=device,
        dtype=grad.get_dtype(),
        inner_fn=values.make_loader(),
        ranges=expected_vals_size,  # iter_ranges,
        output_indexer=inner_fn,
        scatter_mode="atomic_add",
    )

    buffer = ComputedBuffer(
        name=grad.data.data.name,  # type: ignore[attr-defined]
        layout=MutationLayoutSHOULDREMOVE(grad),
        data=scatter,
    )
    return buffer


def get_fwd_subgraph_outputs(
    subgraph_buffer: SubgraphResults, mask_graph_buffer: SubgraphResults
) -> list[ComputedBuffer | None]:
    subgraph_buffer = (
        subgraph_buffer if isinstance(subgraph_buffer, Sequence) else [subgraph_buffer]
    )
    mask_graph_buffer = (
        mask_graph_buffer
        if isinstance(mask_graph_buffer, Sequence)
        else [mask_graph_buffer]
    )

    return [*subgraph_buffer, *mask_graph_buffer]


def build_subgraph_module_buffer(
    args: list[TensorBox],
    graph_module: torch.fx.GraphModule,
) -> SubgraphResults:
    """This function's goal is to take in the required args and produce the subgraph buffer
    The subgraph buffer is a ComputedBuffer that will be inlined into the triton template

    Args:
        args: The args that are passed into the subgraph. Contains both fixed and lifted inputs.
        subgraph: The Subgraph ir for which to produce the output node
    """
    # This one we gotta keep lazy
    from ...subgraph_lowering import PointwiseSubgraphLowering

    pw_subgraph = PointwiseSubgraphLowering(
        graph_module,
        root_graph_lowering=V.graph,
        allowed_mutations=OrderedSet([torch.ops.flex_lib.zeros_and_scatter.default]),
        additional_lowerings={
            torch.ops.flex_lib.zeros_and_scatter.default: zeros_and_scatter_lowering
        },
    )
    with V.set_graph_handler(pw_subgraph):  # type: ignore[arg-type]
        pw_subgraph.run(*args)

    def convert_output_node_to_buffer(output_buffer) -> ComputedBuffer | None:
        if output_buffer is None:
            return None
        if isinstance(output_buffer, ComputedBuffer):
            # These nodes are coming from the output of zeros_and_scatter
            return output_buffer
        if not isinstance(output_buffer, TensorBox):
            raise AssertionError(
                f"The output node for flex attention's subgraph must be a TensorBox, but got: {type(output_buffer)}"
            )
        if not isinstance(output_buffer.data, StorageBox):
            raise AssertionError(
                f"The output node for the flex attention subgraph must be a StorageBox, but got: {type(output_buffer.data)}"
            )
        device = output_buffer.data.get_device()
        if device is None:
            raise AssertionError("device must not be None for output buffer")
        subgraph_buffer = ComputedBuffer(
            name=None,
            layout=FlexibleLayout(
                device=device,
                dtype=output_buffer.data.get_dtype(),
                size=output_buffer.data.get_size(),
            ),
            data=output_buffer.data.data,  # type: ignore[arg-type]
        )
        return subgraph_buffer

    return tree_map(convert_output_node_to_buffer, pw_subgraph.graph_outputs)


def build_subgraph_buffer(args: list[TensorBox], subgraph: Subgraph) -> SubgraphResults:
    return build_subgraph_module_buffer(args, subgraph.graph_module)


def maybe_realize(args: list[IRNode | None]):
    """Accepts a list of optional IRNodes and returns a list of realized IRNodes"""
    return tree_map(
        lambda x: (
            realize_inputs(x) if x is not None and not isinstance(x, sympy.Expr) else x
        ),
        args,
    )


def realize_captures_for_cutedsl(buffers):
    """Realize captured buffers for CuteDSL, preserving views and plain inputs.

    Unlike maybe_realize (used by the Triton path), CuteDSL needs physical
    tensors passed at runtime. Pointwise/computed captures must be materialized
    into a fresh buffer whose layout matches the logical shape the subgraph
    indexes. ReinterpretView captures use unique synthetic inputs so aliased
    views keep distinct call-site size/stride/offset metadata while the kernel
    indexes each captured view argument from offset zero.

    Realized captures are registered on V.graph so the CuteDSL template can
    resolve view nodes without explicit plumbing from callers.
    """
    from ...ir import ExternKernel, FixedLayout, InputBuffer, ReinterpretView

    view_captures: dict[str, ReinterpretView] = {}

    def _add_alignment_check_for_input(input_buffer: InputBuffer) -> None:
        # Preserved captures can be used by vectorized CuteDSL loads, so make
        # sure the wrapper still emits copy_if_misaligned for graph inputs.
        # Normal template inputs are already in inputs_to_check; captures need
        # to be added explicitly because they were not direct template inputs
        # when alignment-check inputs were selected.
        name = input_buffer.get_name()
        graph_input_names = getattr(V.graph, "graph_input_names", [])
        if name in graph_input_names:
            idx = graph_input_names.index(name)
            inputs_to_check = list(V.graph.inputs_to_check or ())
            if idx not in inputs_to_check:
                V.graph.inputs_to_check = [*inputs_to_check, idx]

    def _realize(x):
        if x is None or isinstance(x, sympy.Expr):
            return x
        realized = ExternKernel.realize_input(x)
        if isinstance(realized, StorageBox) and realized.is_input_buffer():
            # Plain graph inputs are commonly represented as
            # TensorBox(StorageBox(InputBuffer(...))).  Preserve the underlying
            # input/view instead of materializing it with ExternKernel.copy_input.
            realized = realized.data
        if isinstance(realized, ReinterpretView):
            layout = realized.get_layout()
            capture_index = len(V.graph._cutedsl_capture_nodes) + len(view_captures)
            name = V.graph.qualify_name(f"cutedsl_capture{capture_index}")
            view_captures[name] = realized
            # Give each captured view a logical input name so aliasing views do
            # not collapse to their shared base buffer.
            return InputBuffer(
                name=name,
                layout=FixedLayout(
                    layout.device,
                    layout.dtype,
                    layout.size,
                    layout.stride,
                    is_pinned=layout.is_pinned,
                ),
            )
        if isinstance(realized, InputBuffer):
            _add_alignment_check_for_input(realized)
            return realized
        return ExternKernel.copy_input(realized)

    buffers = tree_map(_realize, buffers)
    freeze_irnodes(buffers)

    for buf in tree_map_only(IRNode, lambda x: x, buffers) if buffers else []:
        if isinstance(buf, IRNode) and (name := buf.maybe_get_name()):
            V.graph._cutedsl_capture_nodes[name] = buf
    # Keep the original view nodes for call-site reinterpret_tensor emission.
    V.graph._cutedsl_capture_nodes.update(view_captures)

    return buffers


def freeze_irnodes(tree: Any) -> Any:
    """Freeze layouts for every IRNode contained in a pytree."""

    if tree is None:
        return None

    def _freeze(node: IRNode) -> IRNode:
        try:
            node.freeze_layout()
        except NotImplementedError:
            pass
        return node

    return tree_map_only(IRNode, _freeze, tree)


def create_placeholder(
    name: str,
    dtype: torch.dtype,
    device: torch.device,
    size: list[int] | None = None,
) -> TensorBox:
    """Creates a placeholder input buffers for producing subgraph_output."""
    input_buffer = InputBuffer(
        name=name,
        layout=FixedLayout(
            device,
            dtype,
            size if size else [],
            FlexibleLayout.contiguous_strides(size) if size else [],
        ),
    )
    return TensorBox.create(input_buffer)


def construct_strides(
    sizes: Sequence[_IntLike],
    fill_order: Sequence[int],
) -> Sequence[_IntLike]:
    """From a list of sizes and a fill order, construct the strides of the permuted tensor."""
    # Initialize strides
    if len(sizes) != len(fill_order):
        raise AssertionError("Length of sizes must match the length of the fill order")
    strides: list[_IntLike] = [0] * len(sizes)

    # Start with stride 1 for the innermost dimension
    current_stride: _IntLike = 1

    # Iterate through the fill order populating strides
    for dim in fill_order:
        strides[dim] = current_stride
        current_stride *= sizes[dim]

    return strides


def infer_dense_strides(
    size: Sequence[_IntLike],
    orig_strides: Sequence[_IntLike],
):
    """This is a mirror of the same function in aten/src/ATen/ExpandUtils.cpp

    Args:
        size: The size of the output tensor
        orig_strides: The strides of the input tensor
    Returns:
        List[int]: Dense non-overlapping strides that preserve the input tensor's layout permutation.
        The returned strides follow the same stride propagation rules as TensorIterator. This matches
        The behavior of empty_like()
    """
    fill_order = get_fill_order(orig_strides, V.graph.sizevars.shape_env)
    strides = construct_strides(size, fill_order)

    # Attention kernels require stride[-1]=1 for efficient memory access.
    # Ensure this by moving last dim to front of fill_order if needed.
    if strides[-1] != 1:
        last_dim = len(size) - 1
        fill_order = list(fill_order)
        fill_order.remove(last_dim)
        fill_order = [last_dim] + fill_order
        strides = construct_strides(size, fill_order)

    return strides


def _fake_with_node_strides(x, values: torch.Tensor) -> torch.Tensor:
    """Build a benchmark input for x: x's view, holding `values`.

    The templates compile in the node's real strides and offset, so the fake
    must have x's layout; a dense fake would be read out of bounds when the
    node is strided (e.g. a head-sliced block mask). `values` is broadcast to
    x's size. The view sits in a buffer allocated like the default benchmark
    input, which autotuning passes to templates that take the buffer.
    """
    view = AlgorithmSelectorCache.benchmark_example_view(
        x, AlgorithmSelectorCache.benchmark_example_value(x)
    )
    # Broadcast (stride 0) dims alias one element; write through a view without them.
    idx = tuple(
        0 if s == 0 and n > 0 else slice(None)
        for n, s in zip(view.shape, view.stride())
    )
    view[idx].copy_(values.expand(view.shape)[idx])
    return view


def create_indices_fake(x) -> torch.Tensor:
    """Create a fake indices that is used for autotuning."""
    size = V.graph.sizevars.optimization_hints(x.get_size())
    indices = torch.arange(0, size[-1], dtype=x.get_dtype(), device=x.get_device())
    return _fake_with_node_strides(x, indices)


def create_num_blocks_fake_generator(sparse_indices):
    """Create a fake num_blocks that is used for autotuning.

    The idea here is that we need to create a real tensor with real data
    that's representative for benchmarking.
    For example, returning all zeros for the `kv_num_blocks` input would mean
    that we are computing 0 blocks for each row, which would provide bogus
    autotuning results.

    In this case, we choose to use min(16, max_block) blocks, because I
    (Horace) think it'll probably result in pretty representative performance.
    If it's too short then prefetching won't help. If it's too long then
    autotuning will take longer for no good reason.
    """

    def create_num_blocks_fake(x) -> torch.Tensor:
        num_blocks_for_autotuning = V.graph.sizevars.optimization_hint(
            sparse_indices.shape[-1]
        )
        num_blocks = torch.tensor(
            num_blocks_for_autotuning, dtype=x.get_dtype(), device=x.get_device()
        )
        return _fake_with_node_strides(x, num_blocks)

    return create_num_blocks_fake


def block_mask_input_gen_fns(
    first_index: int, sparse_indices: Sequence[IRNode | None]
) -> dict[int, Callable[[Any], torch.Tensor]]:
    """Autotune fakes for consecutive (num_blocks, indices) template inputs.

    Inputs first_index + 2 * i and first_index + 2 * i + 1 are the num_blocks
    and indices tensors of sparse_indices[i].
    """
    input_gen_fns: dict[int, Callable[[Any], torch.Tensor]] = {}
    for i, indices in enumerate(sparse_indices):
        input_gen_fns[first_index + 2 * i] = create_num_blocks_fake_generator(indices)
        input_gen_fns[first_index + 2 * i + 1] = create_indices_fake
    return input_gen_fns


_IRNodeT = TypeVar("_IRNodeT", bound=IRNode)


def contiguous_last_dim(x: _IRNodeT) -> _IRNodeT:
    """Ensure that a realized IR node has stride 1 in its last dimension.

    A size-1 last dim needs no stride. Otherwise a node with another last stride
    is copied to dense strides that keep its outer dims' order.
    """
    strides = x.maybe_get_stride()
    sizevars = V.graph.sizevars
    if (
        strides
        and not sizevars.statically_known_equals(strides[-1], 1)
        and not sizevars.statically_known_equals(x.get_size()[-1], 1)
    ):
        # Exact strides: require_stride_order ignores size-1 dims, so it would
        # keep e.g. strides (2M, 1, 2) for size (B, 1, M).
        dense_strides = infer_dense_strides(x.get_size(), strides)
        return cast(_IRNodeT, ExternKernel.require_exact_strides(x, dense_strides))
    return x


def set_head_dim_values(
    kernel_options: dict[str, Any], qk_head_dim, v_head_dim, graph_sizevars
):
    """
    Mutates kernel options, adding head dimension calculations.

    Args:
        kernel_options: Dictionary to populate with options
        qk_head_dim: Query/Key head dimension
        v_head_dim: Value head dimension
        graph_sizevars: Graph size variables object with guard_int method

    """
    # QK dimensions
    qk_head_dim_static = graph_sizevars.guard_int(qk_head_dim)
    kernel_options.setdefault("QK_HEAD_DIM", qk_head_dim_static)
    kernel_options.setdefault(
        "QK_HEAD_DIM_ROUNDED", next_power_of_two(qk_head_dim_static)
    )

    # V dimensions
    v_head_dim_static = graph_sizevars.guard_int(v_head_dim)
    kernel_options.setdefault("V_HEAD_DIM", v_head_dim_static)
    kernel_options.setdefault(
        "V_HEAD_DIM_ROUNDED", next_power_of_two(v_head_dim_static)
    )

    # Safety flag
    kernel_options.setdefault(
        "SAFE_HEAD_DIM",
        is_power_of_2(qk_head_dim_static) and is_power_of_2(v_head_dim_static),
    )


def get_gqa_shared_heads(num_q_heads: _IntLike, num_kv_heads: _IntLike) -> int:
    """Return Hq // Hkv as a concrete int, guarding on it when the heads are symbolic.

    GQA_SHARED_HEADS is a template constexpr, so the ratio must be static even when
    Hq or Hkv are dynamic; the graph recompiles once per distinct GQA ratio.
    """
    return V.graph.sizevars.guard_int(FloorDiv(num_q_heads, num_kv_heads))


def is_power_of_2(n):
    return n != 0 and ((n & (n - 1)) == 0)


MIN_HEAD_DIM_CHUNK = 16


def exact_power_of_2_split(n):
    """Return (c0, c1) when n is the sum of two powers of two c0 > c1 >= MIN_HEAD_DIM_CHUNK, else None."""
    if n <= 0 or is_power_of_2(n):
        return None
    c0 = 1 << (n.bit_length() - 1)
    c1 = n - c0
    if not is_power_of_2(c1) or c1 < MIN_HEAD_DIM_CHUNK:
        return None
    return (c0, c1)


def set_qk_head_dim_chunks(
    kernel_options: dict[str, Any], qk_head_dim: int, allow_split: bool
) -> None:
    """
    Sets the widths of the QK tile: two exact chunks when allow_split is set and
    the head dim splits, else one padded chunk (QK_HEAD_DIM_CHUNK1 == 0). The
    split follows from qk_head_dim; user-passed chunk widths are overwritten.
    """
    chunks = exact_power_of_2_split(qk_head_dim) if allow_split else None
    if chunks is None:
        chunks = (kernel_options["QK_HEAD_DIM_ROUNDED"], 0)
    else:
        # Exact QK chunks need no mask; a split implies descriptors, which bound V.
        kernel_options["SAFE_HEAD_DIM"] = True
    kernel_options["QK_HEAD_DIM_CHUNK0"], kernel_options["QK_HEAD_DIM_CHUNK1"] = chunks


def resolve_fwd_kernel_options(kernel_options: dict[str, Any]) -> dict[str, Any]:
    """Returns a copy with the fwd_ overrides applied and the bwd_ options dropped."""
    resolved = kernel_options.copy()
    for k in kernel_options:
        if k.startswith("fwd_"):
            resolved[k[4:]] = resolved.pop(k)
        elif k.startswith("bwd_"):
            resolved.pop(k)
    return resolved


def next_power_of_two(n):
    if n <= 0:
        return 1
    return 2 ** math.ceil(math.log2(n))


_FLEX_TEMPLATE_DIR = Path(__file__).parent / "templates"
load_flex_template = partial(load_template, template_dir=_FLEX_TEMPLATE_DIR)


# Template strings have been moved to templates/common.py.jinja
