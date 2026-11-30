from __future__ import annotations

import contextlib
import dataclasses
import functools
import itertools
import logging
import math
import operator
import os
import sys
import warnings
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, cast, Literal, TYPE_CHECKING, TypeGuard, TypeVar
from typing_extensions import ParamSpec
from unittest.mock import patch

import sympy

import torch
import torch.ao.quantization.fx._decomposed
import torch.fx
import torch.utils._pytree as pytree
from torch._dynamo.utils import counters
from torch._functorch._aot_autograd.descriptors import (
    SavedForBackwardsAOTOutput,
    SavedForBackwardsNoVcCheckAOTOutput,
)
from torch._higher_order_ops.associative_scan import associative_scan_op
from torch._higher_order_ops.triton_kernel_wrap import triton_kernel_wrapper_mutation
from torch._higher_order_ops.user_kernel_hop import (
    get_user_kernel_hop_info,
    is_user_kernel_functional_hop,
)
from torch._library.fake_class_registry import FakeScriptObject
from torch._library.opaque_object import is_custom_class_obj
from torch._library.utils import get_layout_constraint_tag
from torch._prims_common import (
    canonicalize_dim,
    canonicalize_dims,
    check,
    dtype_to_type,
    elementwise_dtypes,
    ELEMENTWISE_TYPE_PROMOTION_KIND,
    get_computation_dtype,
    is_boolean_dtype,
    is_float_dtype,
    is_integer_dtype,
    Number,
)
from torch.fx.experimental.sym_node import magic_methods, method_to_operator
from torch.fx.experimental.symbolic_shapes import (
    free_unbacked_symbols,
    has_free_unbacked_symbols,
    resolve_unbacked_bindings,
    SymTypes,
)
from torch.utils._ordered_set import OrderedSet
from torch.utils._sympy.functions import (
    CeilDiv,
    FloorDiv,
    Identity,
    Max,
    Min,
    Mod,
    ModularIndexing,
)
from torch.utils._triton import has_triton_reduction_ordering

from .._dynamo.utils import import_submodule
from . import config, inductor_prims, ir, test_operators  # NOQA: F401
from .decomposition import decompositions, get_decompositions, NATIVE_BATCH_NORM_OPS
from .fx_utils import get_mutated_schema_args
from .ir import (
    BaseView,
    DtypeView,
    ExpandView,
    IndexingConstant,
    IRNode,
    is_triton,
    MutableBox,
    OnlineSoftmaxReduction,
    ops_wrapper,
    PermuteView,
    Pointwise,
    Reduction,
    SqueezeView,
    TensorBox,
    validate_ir,
    View,
)
from .ops_handler import register_pointwise_op
from .utils import (
    ceildiv,
    convert_symint_to_expr,
    decode_device,
    get_current_backend,
    is_dynamic,
    is_gpu,
    is_nvidia_sm100_or_later,
    is_pointwise_use,
    is_strict_cuda_triton,
    is_triton_fp8_dtype_supported,
    is_view,
    needs_fallback_due_to_atomic_add_limitations,
    pad_listlike,
    register_op_dtype_propagation_rules,
    register_op_requires_libdevice_fp64,
    round_scalar_to_dtype,
    sympy_product,
    use_scatter_fallback,
)
from .virtualized import ops, V


if TYPE_CHECKING:
    from .ir import BaseConstant
    from .ops_handler import ReductionType


_T = TypeVar("_T")
_P = ParamSpec("_P")

# TODO(jansel): we should implement decomps or lowerings for these
# https://github.com/pytorch/torchdynamo/issues/327
FALLBACK_ALLOW_LIST = OrderedSet(
    [
        "torchvision::roi_align",
        "aten::index_add",
    ]
)

log = logging.getLogger(__name__)
lowerings: dict[Callable[..., Any] | str, Callable[..., Any]] = {}
# User-registered lowerings that take priority over built-in lowerings.
user_lowerings: dict[torch._ops.OpOverload, Callable[..., Any]] = {}
# Use maybe_layout_constraints to access this dict, we lazily register tag-based layout constraints
_maybe_layout_constraints: dict[torch._ops.OpOverload, Callable[..., Any] | None] = {}
fallbacks = OrderedSet[torch._ops.OpOverload]()
aten = torch.ops.aten
tr_c10d = torch.ops.tr_c10d
prims = torch.ops.prims
needs_realized_inputs = OrderedSet[torch._ops.OpOverload]()
foreach_ops = OrderedSet[torch._ops.OpOverload](
    [torch._higher_order_ops._foreach_map]  # type: ignore[list-item]
)
# TODO(rec): torch._higher_order_ops._foreach_map is not an OpOverload
# so why is it in foreach_ops?
inplace_foreach_ops = OrderedSet[torch._ops.OpOverload]()
inplaceable_foreach_ops: dict[torch._ops.OpOverload, torch._ops.OpOverload] = {}
quantized_decomposed = torch.ops.quantized_decomposed
_SAVED_FOR_BACKWARDS_OUTPUT_DESC_TYPES = (
    SavedForBackwardsAOTOutput,
    SavedForBackwardsNoVcCheckAOTOutput,
)


def cur_node_has_non_foreach_users() -> bool:
    for node in V.graph.current_node.users:
        for user in node.users:
            if not (user.op == "call_function" and (user.target in foreach_ops)):
                return True

    return False


# group by device, whether any of the inputs are dynamic
# note arg_pairs may or may not be a pair
# foreach_map for example just passes output buffers here
def group_foreach_args(
    arg_pairs: Iterable[Any],
) -> defaultdict[tuple[Any, bool], list[tuple[int, Any]]]:
    out = defaultdict(list)
    unpack_args = False
    for i, args in enumerate(arg_pairs):
        if not isinstance(args, Iterable):
            unpack_args = True
            args = (args,)
        use_foreach = (
            not is_dynamic(*args) or config.combo_kernel_foreach_dynamic_shapes
        )
        device = None
        for t in args:
            if isinstance(t, TensorBox):
                device = t.data.get_device()
                break
        if device is None:
            raise AssertionError("foreach op should have at least one tensor arg")
        if unpack_args:
            (args,) = args
        out[(device, use_foreach)].append((i, args))
    return out


def maybe_layout_constraints(fn: Callable[..., Any]) -> Callable[..., Any] | None:
    """Get layout constraints. Returns None if there are no layout constraints."""
    if not isinstance(fn, torch._ops.OpOverload):
        # Only OpOverloads have layout constraints.
        return None

    if maybe_layout_tag := get_layout_constraint_tag(fn, with_default=False):
        return tag_to_layout_constraint(maybe_layout_tag)

    if fn in _maybe_layout_constraints:
        return _maybe_layout_constraints[fn]
    return None


def tag_to_layout_constraint(
    tag: torch._C.Tag,
) -> Callable[..., tuple[Any, Any]] | None:
    if tag == torch._C.Tag.needs_exact_strides:
        return constrain_to_fake_tensors
    if tag == torch._C.Tag.needs_contiguous_strides:  # type: ignore[attr-defined]
        return require_contiguous_strides
    if tag == torch._C.Tag.needs_fixed_stride_order:
        return constrain_to_fx_strides
    if tag == torch._C.Tag.flexible_layout:
        return None
    raise AssertionError(f"Unknown layout constraint tag: {tag}")


def assert_nyi(cond: bool, msg: str) -> None:
    if not cond:
        raise NotImplementedError(f"inductor does not support {msg}")


def add_needs_realized_inputs(fn):
    if isinstance(fn, (list, set, tuple, OrderedSet)):  # noqa: set_linter
        return [add_needs_realized_inputs(x) for x in fn]
    needs_realized_inputs.add(fn)
    if isinstance(fn, torch._ops.OpOverloadPacket):
        needs_realized_inputs.update(fn.op_overloads())


def add_layout_constraint(
    fn: torch._ops.OpOverloadPacket | torch._ops.OpOverload,
    constraint: Callable[..., tuple[Any, Any]],
) -> None:
    if isinstance(fn, torch._ops.OpOverloadPacket):
        for overload in fn.op_overloads():
            _maybe_layout_constraints[overload] = constraint
    else:
        _maybe_layout_constraints[fn] = constraint


add_needs_realized_inputs(
    [
        aten.as_strided,
        aten.as_strided_copy,
        aten.avg_pool2d,
        aten.avg_pool2d_backward,
        aten.bmm,
        aten.convolution,
        aten.convolution_backward,
        aten.max_pool2d_with_indices,
        aten.max_pool3d_with_indices,
        aten.max_pool2d_with_indices_backward,
        aten.mm,
        aten.upsample_nearest2d,
        aten._upsample_nearest_exact2d,
        aten._int_mm,
    ]
)

# TODO(jansel): ezyang says we won't need this in the future, try removing it
# based on https://github.com/pytorch/pytorch/blob/9e3eb329df8f701/c10/core/ScalarType.h#L28
DTYPE_ID_LOOKUP = {
    0: torch.uint8,
    1: torch.int8,
    2: torch.int16,
    3: torch.int32,
    4: torch.int64,
    5: torch.float16,
    6: torch.float32,
    7: torch.float64,
    8: torch.complex32,
    9: torch.complex64,
    10: torch.complex32,
    11: torch.bool,
    15: torch.bfloat16,
    # TODO(jansel): add quantized types?
    #  _(c10::qint8, QInt8) /* 12 */
    # _(c10::quint8, QUInt8) /* 13 */
    # _(c10::qint32, QInt32) /* 14 */
    # _(c10::quint4x2, QUInt4x2) /* 16 */
    # _(c10::quint2x4, QUInt2x4) /* 17 */
}


def decode_dtype(dtype: int | torch.dtype) -> torch.dtype:
    if not isinstance(dtype, int):
        return dtype
    if dtype not in DTYPE_ID_LOOKUP:
        raise AssertionError(f"id {dtype} missing from DTYPE_ID_LOOKUP")

    dtype = DTYPE_ID_LOOKUP[dtype]
    return dtype


def is_integer_type(x: object) -> TypeGuard[TensorBox | IRNode | sympy.Expr | int]:
    if isinstance(x, (TensorBox, IRNode)):
        return is_integer_dtype(x.get_dtype()) or is_boolean_dtype(x.get_dtype())
    elif isinstance(x, sympy.Expr):
        return x.is_integer is True  # type: ignore[attr-defined]
    else:
        return isinstance(x, int)


def is_boolean_type(x: object) -> TypeGuard[TensorBox | IRNode | bool]:
    if isinstance(x, (TensorBox, IRNode)):
        return is_boolean_dtype(x.get_dtype())
    else:
        return isinstance(x, bool)


def get_promoted_dtype(
    *args: Any,
    type_promotion_kind: ELEMENTWISE_TYPE_PROMOTION_KIND,
    return_compute_dtype: bool = False,
) -> torch.dtype:
    def construct_input(inp: Any) -> Any:
        if isinstance(inp, (Number, sympy.Basic)):
            return inp
        else:
            dim = len(inp.get_size())
            # construct a tmp tensor to feed into torch.result_type
            return torch.zeros([1] * dim, dtype=inp.get_dtype())

    inps = [construct_input(arg) for arg in args]
    compute_dtype, result_dtype = elementwise_dtypes(
        *inps, type_promotion_kind=type_promotion_kind
    )
    return compute_dtype if return_compute_dtype else result_dtype


def get_overloads(aten_fn):
    if not isinstance(aten_fn, (list, tuple)):
        aten_fn = [aten_fn]
    else:
        aten_fn = list(aten_fn)

    for fn in list(aten_fn):
        if isinstance(fn, torch._ops.OpOverloadPacket):
            for other_fn in fn.op_overloads():
                if other_fn not in lowerings:
                    aten_fn.append(other_fn)

    return aten_fn


def in_namespace(
    op: Any | torch._ops.OpOverloadPacket | torch._ops.OpOverload, namespace: str
) -> bool:
    if isinstance(op, torch._ops.OpOverloadPacket):
        return namespace in op._qualified_op_name
    elif isinstance(op, torch._ops.OpOverload):
        return namespace in op.name()
    return False


def _get_pointwise_device(
    inputs: Sequence[IRNode], override_device: torch.device | None = None
) -> torch.device:
    if override_device is not None:
        return override_device
    for arg in inputs:
        device = arg.get_device()
        if device is not None and is_gpu(device.type):
            return device
    device = inputs[0].get_device()
    if device is None:
        raise AssertionError("Pointwise inputs must have a device")
    return device


def maybe_copy_cpu_scalar(x: TensorBox, device: torch.device) -> TensorBox:
    """Prepare CPU scalar operands for pointwise codegen on another device.

    Inlining an expression over non-scalar CPU storage would pass a CPU pointer
    to Triton. Realized zero-dimensional CPU buffers can instead be registered
    by the scheduler and unwrapped by `should_unwrap_unspec_arg`. Immutable
    tensor constants are already safe: codegen loads a copy on the kernel's device.
    """
    cur_device = x.get_device()
    if not isinstance(x.data, ir.ReinterpretView):
        if (
            cur_device is not None
            and cur_device.type == "cpu"
            and device.type != "cpu"
            and len(x.get_size()) == 0
            and not ir.is_storage_and_layout(x)
            and any(
                (
                    name not in V.graph.constants
                    or V.graph.allocated_constant_name.get(name, name)
                    in V.graph.mutated_named_buffers
                )
                and not V.graph.is_zero_dim_cpu_buffer(name)
                for name in x.get_read_names()
            )
        ):
            if isinstance(x.data, ir.StorageBox):
                x.realize()
            else:
                # Preserve the scalar view's shape, not its backing buffer's.
                return ir.ExternKernel.copy_input(x)
        return x
    if has_free_unbacked_symbols(x.get_size()):
        return x
    size = V.graph.sizevars.guarding_hints_or_throw(x.get_size())
    if (
        cur_device is not None
        and cur_device.type == "cpu"
        and cur_device != device
        and (len(size) == 0 or (len(size) == 1 and size[0] == 1))
    ):
        return TensorBox(ir.StorageBox(ir.DeviceCopy.create(x, cur_device, False)))
    return x


def transform_args(
    args: list[Any],
    kwargs: dict[str, Any],
    broadcast: bool,
    type_promotion_kind: ELEMENTWISE_TYPE_PROMOTION_KIND | None,
    convert_input_to_bool: bool,
    *,
    preserve_cpu_scalar_dtype: bool = False,
) -> tuple[list[Any], dict[str, Any]]:
    """
    Transforms arguments for broadcasting and type promotion
    """

    args_indices = [i for i, x in enumerate(args) if isinstance(x, TensorBox)]
    kwargs_indices = [k for k, v in kwargs.items() if isinstance(v, TensorBox)]
    # check that there's something to transform
    if not args_indices and not kwargs_indices:
        return args, kwargs

    if type_promotion_kind or convert_input_to_bool:
        if convert_input_to_bool:
            dtype = torch.bool
        else:
            # FIXME this is a crude approximation for promoting args
            promoting_args = [
                a
                for a in args
                if isinstance(a, (Number, sympy.Basic)) or hasattr(a, "dtype")
            ]
            # only consider tensor kwargs for promotion, for now
            promoting_args.extend(a for a in kwargs.values() if hasattr(a, "dtype"))
            dtype = get_promoted_dtype(
                *promoting_args,
                type_promotion_kind=type_promotion_kind,  # type: ignore[arg-type]
            )

        device = _get_pointwise_device(
            [args[i] for i in args_indices] + [kwargs[k] for k in kwargs_indices]
        )

        for i in args_indices:
            args[i] = maybe_copy_cpu_scalar(args[i], device)

        for k in kwargs_indices:
            kwargs[k] = maybe_copy_cpu_scalar(kwargs[k], device)

        # sometimes args are an immutable list so we can't mutate them
        def promote(arg: Any, preserve_cpu_scalar: bool = False) -> Any:
            if isinstance(arg, TensorBox):
                if (
                    preserve_cpu_scalar
                    and device.type == "cuda"
                    and arg.get_device() == torch.device("cpu")
                    and not arg.get_size()
                ):
                    return arg
                return to_dtype(arg, dtype)
            elif isinstance(arg, ir.Constant):
                return ir.Constant(value=arg.value, dtype=dtype, device=device)
            else:
                return arg

        args = [
            promote(a, preserve_cpu_scalar_dtype and i == 1) for i, a in enumerate(args)
        ]
        kwargs = {k: promote(v) for k, v in kwargs.items()}

    if broadcast:
        broadcasted = broadcast_tensors(
            *list(
                itertools.chain(
                    (args[i] for i in args_indices),
                    (kwargs[k] for k in kwargs_indices),
                )
            )
        )
        size = list(broadcasted[0].get_size())

        for i, x in zip(args_indices, broadcasted[: len(args_indices)]):
            args[i] = x
        for k, x in zip(kwargs_indices, broadcasted[len(args_indices) :]):
            kwargs[k] = x

        for i in range(len(args)):
            if isinstance(args[i], ir.Constant):
                args[i] = ExpandView.create(args[i], size)
        for k in kwargs:
            if isinstance(kwargs[k], ir.Constant):
                kwargs[k] = ExpandView.create(kwargs[k], size)

    return args, kwargs


def _register_foreach_lowering(
    aten_fn: torch._ops.OpOverload, decomp_fn: Callable[..., Any]
) -> Callable[..., Any]:
    """
    Add a foreach lowering to lowerings dict.

    Arguments:
        aten_fn: torch.ops.aten.* fn we are lowering
        decomp_fn: alternate implementation on our IR
        broadcast: True to apply broadcasting to tensor inputs
        type_promotion_kind: kind of type promotion applied to tensor inputs, `None` means no type promotion
        convert_input_to_bool: some logical ops require inputs are converted to bool
    """

    @functools.wraps(decomp_fn)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        out = decomp_fn(*args, **kwargs)
        validate_ir(out)
        return out

    aten_fns = get_overloads(aten_fn)
    foreach_ops.update(aten_fns)
    lowerings.update(dict.fromkeys(aten_fns, wrapped))
    return wrapped


def _register_lowering(
    aten_fn,
    decomp_fn: Callable[..., Any],
    broadcast: bool,
    type_promotion_kind: ELEMENTWISE_TYPE_PROMOTION_KIND | None,
    convert_input_to_bool: bool,
    lowering_dict: dict[Callable[..., Any] | str, Callable[..., Any]],
):
    """
    Add a lowering to lowerings dict

    Arguments:
        aten_fn: torch.ops.aten.* fn we are lowering
        decomp_fn: alternate implementation on our IR
        broadcast: True to apply broadcasting to tensor inputs
        type_promotion_kind: kind of type promotion applied to tensor inputs, `None` means no type promotion
        convert_input_to_bool: some logical ops require inputs are converted to bool
    """

    @functools.wraps(decomp_fn)
    def wrapped(*args, **kwargs):
        args: list[Any] = list(args)
        kwargs: dict[str, Any] = dict(kwargs)
        unpacked = False
        # TODO maybe we need to use pytrees here
        if len(args) == 1 and isinstance(args[0], (list, tuple)):
            unpacked = True
            args = list(args[0])

        if not all(
            (fn in fallbacks or in_namespace(fn, "_c10d_functional")) for fn in aten_fn
        ):
            # explicitly assert for "out=" ops for better error messages
            if any(x == "out" for x in kwargs):
                raise AssertionError("out= ops aren't yet supported")

        args, kwargs = transform_args(
            args, kwargs, broadcast, type_promotion_kind, convert_input_to_bool
        )

        if unpacked:
            args = [args]

        out = decomp_fn(*args, **kwargs)
        validate_ir(out)

        if (
            isinstance(out, TensorBox)
            and is_strict_cuda_triton(out.get_device())
            and V.graph.current_node.target in aten_fn
            and V.graph.current_node in V.graph.cuda_mul_mutation_storage_nodes
        ):
            # Native mutations must retain their storage for saved activations too.
            native_destination = _cuda_native_mutation_destination(V.graph.current_node)
            if native_destination is not None:
                destination, metadata = native_destination
                if (
                    isinstance(out.data, ir.StorageBox)
                    and isinstance(out.data.data, ir.Buffer)
                    and isinstance(out.data.data.get_layout(), ir.FixedLayout)
                ):
                    # External conversions already own a fixed allocation.
                    out = copy_(destination, out)
                else:
                    out = mutate_to(destination, out, unsafe_alias=True)
                V.graph.preserve_input_alignment((out.get_name(),))
                V.graph.current_node.meta["val"] = metadata

        return out

    aten_fn = get_overloads(aten_fn)

    lowering_dict.update(dict.fromkeys(aten_fn, wrapped))
    return wrapped


def register_lowering(
    aten_fn,
    broadcast=False,
    type_promotion_kind: ELEMENTWISE_TYPE_PROMOTION_KIND
    | None = ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT,
    convert_input_to_bool=False,
    lowering_dict=lowerings,
) -> Callable[[Callable[_P, _T]], Callable[_P, _T]]:
    """
    Shim to support decorator syntax.
    """
    return functools.partial(
        _register_lowering,
        aten_fn,
        broadcast=broadcast,
        type_promotion_kind=type_promotion_kind,
        convert_input_to_bool=convert_input_to_bool,
        lowering_dict=lowering_dict,
    )


def broadcast_symbolic_shapes(a, b):
    """
    Broadcasting logic based on symbolic shapes.

    We give the shapes 0 and 1 concrete values, while all other shapes
    are symbolic sympy formulas.
    """
    b = tuple(b)
    if not a or a == b:
        return b

    output = []
    for x, y in itertools.zip_longest(reversed(a), reversed(b), fillvalue=sympy.S.One):
        if V.graph.sizevars.is_size_one_or_false(y):
            output.append(x)
        elif V.graph.sizevars.is_size_one_or_false(x):
            output.append(y)
        else:
            V.graph.sizevars.check_equals(x, y)
            if len(sympy.expand(y).free_symbols) < len(sympy.expand(x).free_symbols):
                output.append(y)  # prefer shorter formula
            else:
                output.append(x)
    return tuple(reversed(output))


def promote_constants(
    inputs: Sequence[_T],
    override_return_dtype: torch.dtype | None = None,
    type_promotion_kind: ELEMENTWISE_TYPE_PROMOTION_KIND | None = None,
    round_scalar_constants: bool = False,
    round_scalars_to_tensor_dtype: bool = False,
    preserve_scalar_precision: bool = False,
) -> Sequence[_T | BaseView | BaseConstant]:
    """Convert raw Python scalars and sympy expressions in inputs to IR constants.

    When a tensor input is present, scalars become Constants of the tensor's
    dtype, broadcast to its size. For bf16/fp16 tensors, the scalar value is
    additionally rounded to the tensor dtype to match eager kernels that cast
    scalar operands to the common dtype: always for comparison ops
    (override_return_dtype == torch.bool) and for callers passing
    round_scalar_constants (e.g. remainder); on CPU and MPS only for ops
    passing round_scalars_to_tensor_dtype, unless preserve_scalar_precision
    opts into the backend's OPMATH_SCALAR_CASTING contract.
    Strict CUDA add/sub/mul use float32 Constants for narrow tensor dtypes
    so precision barriers retain that scalar opmath precision.
    """
    if not (override_return_dtype is None or type_promotion_kind is None):
        raise AssertionError(
            "only one of override_return_dtype or type_promotion_kind may be given"
        )

    if override_return_dtype is None and type_promotion_kind is None:
        type_promotion_kind = ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT

    if not any(isinstance(x, (sympy.Basic, int, float)) for x in inputs):
        return inputs
    if all(isinstance(x, (int, float, sympy.Basic)) for x in inputs):
        dtype = override_return_dtype or get_promoted_dtype(
            *inputs,
            # pyrefly: ignore [bad-argument-type]
            type_promotion_kind=type_promotion_kind,
        )

        def const_func(x):
            if isinstance(x, sympy.Basic):
                return ir.IndexingConstant(
                    index=x, dtype=dtype, device=decode_device(None)
                )
            else:
                return ir.Constant(value=x, dtype=dtype, device=decode_device(None))

        return [const_func(x) for x in inputs]
    ex = next(x for x in inputs if isinstance(x, (TensorBox, ExpandView, ir.Constant)))
    tensor_dtype = ex.get_dtype()
    scalar_dtype = tensor_dtype
    if (
        round_scalars_to_tensor_dtype
        and tensor_dtype in (torch.float16, torch.bfloat16)
        and is_strict_cuda_triton(ex.get_device())
    ):
        scalar_dtype = torch.float32

    # Round scalars to the tensor's dtype where eager does; see docstring.
    should_round_scalar = tensor_dtype in (
        torch.bfloat16,
        torch.float16,
    ) and (
        override_return_dtype == torch.bool
        or round_scalar_constants
        or (
            round_scalars_to_tensor_dtype
            and ex.get_device_or_error().type in ("cpu", "mps")
            and not (
                preserve_scalar_precision
                and V.graph.has_feature(ex, BackendFeature.OPMATH_SCALAR_CASTING)
            )
        )
    )

    out = []
    for x in inputs:
        if isinstance(x, (int, float)):
            out.append(
                ExpandView.create(
                    ir.Constant(
                        value=round_scalar_to_dtype(x, tensor_dtype)
                        if should_round_scalar
                        else x,
                        dtype=scalar_dtype,
                        device=ex.get_device_or_error(),
                    ),
                    list(ex.get_size()),
                )
            )
        elif isinstance(x, sympy.Basic):
            out.append(
                ExpandView.create(
                    IndexingConstant(
                        index=x, dtype=scalar_dtype, device=ex.get_device_or_error()
                    ),
                    list(ex.get_size()),
                )
            )
        else:
            out.append(x)

    return out


def _add_with_alpha_fma(a, b, alpha):
    """Compute a + alpha * b using FMA for CUDA floating-point precision."""
    dtype = get_promoted_dtype(
        a,
        b,
        type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT,
    )
    a_loader = a.make_loader()
    b_loader = b.make_loader()

    def inner_fn(idx):
        a_val = a_loader(idx)
        b_val = b_loader(idx)
        if isinstance(alpha, sympy.Basic):
            alpha_expr = ops.index_expr(alpha, dtype)
        else:
            alpha_expr = ops.constant(alpha, dtype)
        return ops.fma(b_val, alpha_expr, a_val)

    return Pointwise.create(
        device=a.get_device(),
        dtype=dtype,
        inner_fn=inner_fn,
        ranges=a.get_size(),
    )


def _has_saved_lowp_output_use(node: torch.fx.Node | None) -> bool:
    if node is None:
        return False

    has_non_output_user = False
    for user in node.users:
        if user.op != "output":
            has_non_output_user = True
            break

    if not has_non_output_user:
        return False

    for user in node.users:
        if user.op != "output":
            continue

        descs = user.meta.get("desc")
        if descs is None:
            continue

        output_values = pytree.tree_leaves(user.args[0])
        for output_value, desc in zip(output_values, descs):
            if output_value is node and isinstance(
                desc, _SAVED_FOR_BACKWARDS_OUTPUT_DESC_TYPES
            ):
                return True

    return False


def _has_lowp_pointwise_barrier(node: torch.fx.Node | None) -> bool:
    return (
        node is not None
        and node.meta is not None
        and node.meta.get("low_precision_pointwise_barrier", False)
    )


def emulate_lowp_output_cast(x: TensorBox) -> TensorBox:
    """Round a low-precision value in registers without materializing it.

    A lowering that splits one user-visible low-precision op into several IR
    nodes (e.g. peeling the bias off a convolution) must reproduce the rounding
    of the op's declared output, else a fused consumer can observe a value
    eager never produces.  make_pointwise already rounds this value under the
    emulate_precision_casts barrier or when it is saved for backward; this
    covers the remaining unsaved case under the same gate
    (emulate_precision_casts_on_saved_tensors), so the value no longer depends
    on whether backward saves it.
    """
    dtype = x.get_dtype()
    if dtype not in (torch.bfloat16, torch.float16):
        return x

    if not config.emulate_precision_casts_on_saved_tensors:
        # The gate owns the saved-vs-unsaved rounding policy; off means this
        # rounding is elided for every op, saved or not.
        return x

    node = getattr(V.graph, "current_node", None) if V.graph is not None else None
    if _has_lowp_pointwise_barrier(node) or _has_saved_lowp_output_use(node):
        # make_pointwise already rounds this value for the current node.
        return x

    return make_pointwise(lambda out: out, force_output_cast=True)(x)


def make_pointwise(
    fn: Callable[..., Any],
    override_return_dtype: torch.dtype | None = None,
    override_device: torch.device | None = None,
    override_fn_when_input_bool: Callable[..., Any] | None = None,
    allow_alpha: bool = False,
    use_fma_for_alpha: bool = False,
    strict_sub_alpha: bool = False,
    triton_fallback: Callable[..., _T] | None = None,
    round_scalars_to_tensor_dtype: bool = False,
    force_output_cast: bool = False,
    preserve_scalar_precision: bool = False,
) -> Callable[..., TensorBox | _T]:
    """Wraps a pointwise fn and returns a function representing the pointwise in
    the define-by-run IR.

    force_output_cast rounds a bf16/fp16 result down and back up in registers,
    emulating the rounding eager applies at the op's output; see
    emulate_lowp_output_cast.

    preserve_scalar_precision avoids rounding original bf16/fp16 arithmetic
    scalars before computation on backends declaring OPMATH_SCALAR_CASTING.
    Emulation uses FP32 scalars; otherwise they use the backend compute dtype.
    Tensor constants retain input casts. Generic alpha scaling is not routed
    through the FP32 scalar bypass.
    """

    def inner(*inputs: Any, alpha=None) -> TensorBox | _T:  # noqa: docstring_linter
        if triton_fallback is not None and any(
            isinstance(inp, IRNode) and is_triton(inp) for inp in inputs
        ):
            if allow_alpha:  # not implemented
                raise AssertionError("expected: not allow_alpha")
            return triton_fallback(*inputs)

        # Preserve scalar provenance before promotion assigns a tensor dtype.
        original_inputs = inputs
        scalar_inputs = (
            {
                index: inp
                for index, inp in enumerate(inputs)
                if isinstance(inp, (int, float, sympy.Basic))
            }
            if preserve_scalar_precision
            else {}
        )
        current_node = (
            getattr(V.graph, "current_node", None) if V.graph is not None else None
        )
        input_dtype = next(
            (x.get_dtype() for x in inputs if isinstance(x, IRNode)), None
        )
        # pyrefly: ignore [bad-assignment]
        inputs = promote_constants(
            inputs,
            override_return_dtype,
            round_scalars_to_tensor_dtype=round_scalars_to_tensor_dtype,
            preserve_scalar_precision=preserve_scalar_precision,
        )
        dtype = override_return_dtype or input_dtype or inputs[0].get_dtype()
        if (
            round_scalars_to_tensor_dtype
            and dtype in (torch.float16, torch.bfloat16)
            and any(inp.get_dtype() == torch.float32 for inp in inputs)
            and any(is_strict_cuda_triton(inp.get_device()) for inp in inputs)
        ):
            # CUDA scalar arithmetic computes in opmath before the narrow cast.
            result = make_pointwise(
                fn,
                override_device=override_device,
                allow_alpha=allow_alpha,
                use_fma_for_alpha=use_fma_for_alpha,
                strict_sub_alpha=strict_sub_alpha,
            )(*(to_dtype(inp, torch.float32) for inp in inputs), alpha=alpha)
            return to_dtype(result, dtype)
        if allow_alpha:
            if alpha is not None and alpha != 1:
                if strict_sub_alpha and any(
                    is_strict_cuda_triton(inp.get_device()) for inp in inputs
                ):
                    if dtype.is_floating_point:
                        compute_dtype = (
                            torch.float32
                            if dtype in (torch.float16, torch.bfloat16)
                            else dtype
                        )

                        def sub_fma(a, b):
                            scale = (
                                ops.index_expr(-alpha, compute_dtype)
                                if isinstance(alpha, sympy.Basic)
                                else ops.constant(-alpha, compute_dtype)
                            )
                            return ops.fma(
                                ops.to_dtype(b, compute_dtype),
                                scale,
                                ops.to_dtype(a, compute_dtype),
                            )

                        return to_dtype(make_pointwise(sub_fma)(*inputs), dtype)
                # Use FMA for add-with-alpha on Triton GPU floating-point.
                # Eager CUDA/ROCm computes a + alpha * b as fma(b, alpha, a).
                if use_fma_for_alpha and isinstance(inputs[0], IRNode):
                    inp_device = inputs[0].get_device()
                    if (
                        inputs[0].get_dtype().is_floating_point
                        and inp_device is not None
                        and inp_device.type == "cuda"
                    ):
                        if (
                            scalar_inputs
                            and inputs[0].get_dtype() in (torch.bfloat16, torch.float16)
                            and _has_lowp_pointwise_barrier(current_node)
                        ):
                            return make_pointwise(
                                lambda a, b, scale: ops.fma(b, scale, a),
                                preserve_scalar_precision=True,
                            )(*original_inputs, alpha)
                        return to_dtype(
                            _add_with_alpha_fma(inputs[0], inputs[1], alpha), dtype
                        )

                # pyrefly: ignore [bad-assignment]
                inputs = list(inputs)
                # pyrefly: ignore [unsupported-operation]
                inputs[-1] = mul(inputs[-1], alpha)
                # Preserve the existing rounding path for generic alpha scaling.
                scalar_inputs.clear()
        else:
            if alpha is not None:
                raise AssertionError("expected: alpha is None")
        loaders = [x.make_loader() for x in inputs]
        ranges = inputs[0].get_size()

        for other in inputs[1:]:
            if not (
                isinstance(other, ir.BaseConstant)
                or len(ranges) == len(other.get_size())
            ):
                raise AssertionError(f"ndim mismatch {fn} {ranges} {other.get_size()}")

        # in tracing, we will annotate pointwise nodes that correspond to the output of
        # a pointwise node that would have been run in eager. intermediary pointwise nodes
        # during decompositions are not annotated.
        low_pr_fp = (torch.bfloat16, torch.float16)
        emulate_precision_casts = _has_lowp_pointwise_barrier(current_node)
        truncate_saved_output = (
            config.emulate_precision_casts_on_saved_tensors
            and not emulate_precision_casts
            and dtype in low_pr_fp
            and _has_saved_lowp_output_use(current_node)
        )
        emulate_output_cast = (
            emulate_precision_casts or truncate_saved_output or force_output_cast
        ) and dtype in low_pr_fp

        def inner_fn(index):
            if len(index) != len(ranges):
                raise AssertionError(f"wrong ndim {index} {ranges}")
            if dtype == torch.bool and override_fn_when_input_bool is not None:
                return override_fn_when_input_bool(*[load(index) for load in loaders])
            else:
                inputs_loaded = []
                for inp_index, load in enumerate(loaders):
                    inp = inputs[inp_index]
                    inp_dtype = inp.get_dtype()
                    if (
                        emulate_precision_casts
                        and inp_dtype in low_pr_fp
                        and inp_index in scalar_inputs
                        and V.graph.has_feature(
                            inp, BackendFeature.OPMATH_SCALAR_CASTING
                        )
                    ):
                        # Eager converts these arithmetic scalars directly to FP32.
                        # Bypass the promoted loader and tensor input-rounding casts.
                        scalar = scalar_inputs[inp_index]
                        if isinstance(scalar, sympy.Basic):
                            out = ops.index_expr(scalar, torch.float32)
                        else:
                            out = ops.constant(scalar, torch.float32)
                    else:
                        out = load(index)
                        if emulate_precision_casts and inp_dtype in low_pr_fp:
                            downcast = ops.to_dtype(
                                out, inp_dtype, use_compute_types=False
                            )
                            out = ops.to_dtype(downcast, inp_dtype)
                    inputs_loaded.append(out)

                out = fn(*inputs_loaded)
                if emulate_output_cast:
                    # fp16/bf16 kernels are computed in fp32. Casting down to fp16/bf16 here,
                    # then upcasting again, to emulate casts that eager would do.
                    downcast = ops.to_dtype(out, dtype, use_compute_types=False)
                    return ops.to_dtype(downcast, dtype)
                return out

        device = _get_pointwise_device(inputs, override_device)

        return Pointwise.create(
            device=device,  # type: ignore[arg-type]
            dtype=dtype,
            inner_fn=inner_fn,
            ranges=ranges,
        )

    return inner


foreach_node_t = TypeVar("foreach_node_t", bound=IRNode)


def make_foreach_pointwise(
    pw_fn: Callable[..., foreach_node_t],
    allow_alpha: bool = False,
    scalar_kwarg: str = "alpha",
) -> Callable[..., list[foreach_node_t]]:
    def inner(*inputs: list[list[TensorBox]], alpha=1, value=1) -> list[foreach_node_t]:
        # For ops like addcmul/addcdiv, the scalar `value` arrives as a
        # positional arg (not keyword) due to the ATen schema. Extract it
        # from the end of inputs if present.
        # pyrefly: ignore [bad-assignment]
        inputs = list(inputs)
        if (
            scalar_kwarg == "value"
            and inputs
            and not isinstance(inputs[-1], (list, tuple))
        ):
            # pyrefly: ignore [missing-attribute]
            scalar_val = inputs.pop()
        elif scalar_kwarg == "value":
            scalar_val = value
        else:
            scalar_val = alpha

        realize_outputs = (
            len(V.graph.current_node.users) == 0
            or V.graph.current_node.target in inplace_foreach_ops
            or cur_node_has_non_foreach_users()
        )

        a_list_input = None
        for input in inputs:
            if isinstance(input, (list, tuple)):
                a_list_input = input
                break
        if a_list_input is None:
            raise AssertionError("at least one input must be a list to a foreach op")

        # broadcast scalar inputs to match length of list inputs
        broadcast_inputs = []
        for input in inputs:
            if not isinstance(input, (list, tuple)):
                broadcast_inputs.append([input] * len(a_list_input))
            else:
                # pyrefly: ignore [bad-argument-type]
                broadcast_inputs.append(input)

        groups = group_foreach_args(zip(*broadcast_inputs))

        def apply_fn(args) -> foreach_node_t:
            if allow_alpha:
                return pw_fn(*args, **{scalar_kwarg: scalar_val})
            else:
                return pw_fn(*args)

        return foreach_group_loop(groups, len(a_list_input), apply_fn, realize_outputs)

    return inner


def foreach_group_loop(
    groups: Mapping[tuple[Any, bool], list[tuple[int, Any]]],
    num_outputs: int,
    apply_fn: Callable[..., foreach_node_t],
    realize_outputs: bool,
) -> list[foreach_node_t]:
    """
    Common loop over grouped foreach arguments.

    Args:
        groups: Result of group_foreach_args - dict mapping (device, use_foreach) to groups
        num_outputs: Number of outputs to produce
        apply_fn: Function to apply to each set of args, returns the output
        realize_outputs: Whether to realize outputs for foreach fusion
    """
    outputs: list[foreach_node_t | None] = [None] * num_outputs
    for (device, use_foreach), group in groups.items():
        operation_list: list[str] = []
        for output_ind, args in group:
            output = apply_fn(args)
            outputs[output_ind] = output

            if (
                V.graph.has_feature(device, BackendFeature.FOREACH)
                and use_foreach
                and realize_outputs
            ):
                output.realize()
                operation_list.append(output.get_operation_name())

        if operation_list:
            V.graph.register_operation_list(operation_list)

    if not all(x is not None for x in outputs):
        raise AssertionError("expected: all(x is not None for x in outputs)")

    return cast(list[foreach_node_t], outputs)


def to_dtype(
    x: TensorBox, dtype: torch.dtype, copy: bool = False, use_compute_types: bool = True
):
    src_dtype = x.get_dtype()
    if src_dtype == dtype:
        return clone(x) if copy else x
    if (dtype.is_complex or src_dtype.is_complex) and is_strict_cuda_triton(
        x.get_device()
    ):
        if src_dtype.is_complex:
            real, imag = complex_components(x)
        else:
            real = x
            imag = full(x.get_size(), 0, device=x.get_device(), dtype=src_dtype)
        if not dtype.is_complex:
            if dtype == torch.bool:
                return logical_or(to_dtype(real, dtype), to_dtype(imag, dtype))
            return to_dtype(real, dtype, copy=copy, use_compute_types=use_compute_types)
        component_dtype = (
            torch.float64
            if dtype == torch.complex128
            else torch.float16
            if dtype == torch.complex32
            else torch.float32
        )
        real = to_dtype(real, component_dtype, use_compute_types=use_compute_types)
        imag = to_dtype(imag, component_dtype, use_compute_types=use_compute_types)
        parts = ir.ExternKernel.require_contiguous_strides(
            cat((unsqueeze(real, -1), unsqueeze(imag, -1)), -1)
        )
        return TensorBox.create(
            ir.ComplexView.create(aten.view_as_complex.default, parts)
        )

    def _to_dtype(x):
        result = ops.to_dtype(
            x,
            dtype,
            src_dtype=src_dtype,
            use_compute_types=use_compute_types,
        )
        low_pr_fp = (torch.bfloat16, torch.float16)
        if not use_compute_types and dtype in low_pr_fp:
            # Upcast back to compute type so fused consumers see a compute-type
            # value. Without this, a raw low-precision value gets a redundant
            # downcast from the consumer's input emulation.
            result = ops.to_dtype(result, dtype)
        return result

    return make_pointwise(_to_dtype, override_return_dtype=dtype)(x)


register_pointwise_op("to_dtype")

# Reached through custom lowerings or codegen itself rather than
# register_pointwise; they commute with broadcasting all the same.
for _pointwise_name in (
    "where",
    "pow",
    "floor",
    "round",
    "trunc",
    "fmod",
    "remainder",
    "identity",
    "isnan",
    "isinf",
    "signbit",
    "to_dtype_bitcast",
):
    register_pointwise_op(_pointwise_name)


_FLOAT8_E8M0FNU_TO_FLOAT_DTYPES = (
    torch.float32,
    torch.float64,
    torch.float16,
    torch.bfloat16,
)


def _float8_e8m0fnu_to_dtype(x: TensorBox, dtype: torch.dtype) -> TensorBox:
    x_u8 = to_dtype_bitcast(x, torch.uint8)

    def _to_float(value):
        # E8M0's exponent bits map directly to FP32; only encodings 0 and 255
        # need special handling for 2^-127 and NaN, respectively.
        value_i32 = ops.to_dtype(value, torch.int32)
        f32_bits = ops.bitwise_left_shift(value_i32, ops.constant(23, torch.int32))
        f32_bits = ops.where(
            ops.eq(value, ops.constant(0, torch.uint8)),
            ops.constant(0x00400000, torch.int32),
            f32_bits,
        )
        f32_bits = ops.where(
            ops.eq(value, ops.constant(255, torch.uint8)),
            ops.constant(0x7F800001, torch.int32),
            f32_bits,
        )
        dequant = ops.to_dtype_bitcast(f32_bits, torch.float32, src_dtype=torch.int32)
        if dtype != torch.float32:
            return ops.to_dtype(dequant, dtype)
        return dequant

    return make_pointwise(_to_float, override_return_dtype=dtype)(x_u8)


@register_lowering(torch._higher_order_ops._foreach_map, type_promotion_kind=None)
def _foreach_map(subgraph, *args, **kwargs):
    """
    This lowers an invocation of foreach_map
    The way this works is that an arbitrary N-arg func is provided by the user, looped over by the
    polyfill with the same semantics as a foreach op (a loop applying an n-ary function to n args)
    and then traced into a subgraph by dynamo.
    This code allows us to inline the subgraph into the main graph lowering using the PontwiseSubgraphLowering.
    The graph outputs represent the vertically fused sequence of ops, and then register_operation_list
    below registers the buffers as horizontally fuseable in the scheduler.
    """
    from .subgraph_lowering import PointwiseSubgraphLowering

    inputs = args

    gm = subgraph.graph_module
    pw_subgraph = PointwiseSubgraphLowering(gm, root_graph_lowering=V.graph)
    with V.set_graph_handler(pw_subgraph):  # type: ignore[arg-type]
        pw_subgraph.run(*inputs)

    sub_outputs = pw_subgraph.graph_outputs
    # group outputs by device and register as foreach
    if not (sub_outputs):  # mypy lol
        raise AssertionError("expected: sub_outputs")
    groups = group_foreach_args(sub_outputs)

    outputs = [None] * len(sub_outputs)
    for (device, use_foreach), group in groups.items():
        operation_list: list[str] = []
        for (
            output_ind,
            output,
        ) in group:
            outputs[output_ind] = output

            if V.graph.has_feature(device, BackendFeature.FOREACH) and use_foreach:
                output.realize()
                operation_list.append(output.get_operation_name())

        if operation_list:
            V.graph.register_operation_list(operation_list)

    if not (all(x is not None for x in outputs)):
        raise AssertionError("expected: all(x is not None for x in outputs)")
    return outputs


@register_lowering(prims.convert_element_type, type_promotion_kind=None)
def _convert_element_type(x: TensorBox, dtype: torch.dtype):
    if dtype.is_complex or x.get_dtype().is_complex:
        if (
            is_strict_cuda_triton(x.get_device())
            and dtype != torch.bcomplex32
            and x.get_dtype() != torch.bcomplex32
        ):
            result = to_dtype(x, dtype, copy=True, use_compute_types=False)
            node = V.graph.current_node
            return (
                constrain_to_fake_tensor(result, node.meta.get("val"))
                if node is not None
                else result
            )
        if x.get_size():
            # Decompose since aa aten fallback is more friendly for c++ codegen.
            # This decomposition doesn't work for empty tensor, which needs more investigation.
            dst = empty_like(x, dtype=dtype)
            ir.InplaceCopyFallback.create(dst, x)
            return dst
        else:
            return fallback_handler(
                prims.convert_element_type.default, add_to_fallback_set=False
            )(x, dtype)
    src_dtype = x.get_dtype()
    if src_dtype == torch.float8_e8m0fnu and dtype in _FLOAT8_E8M0FNU_TO_FLOAT_DTYPES:
        return _float8_e8m0fnu_to_dtype(x, dtype)

    low_pr_fp = (torch.bfloat16, torch.float16)
    # In precision-emulation mode, explicit lowp casts must materialize the
    # storage dtype. Later pointwise barriers will widen from that rounded value.
    use_compute_types = not (
        config.emulate_precision_casts
        and (src_dtype in low_pr_fp or dtype in low_pr_fp)
    )
    return to_dtype(x, dtype, copy=True, use_compute_types=use_compute_types)


def to_dtype_bitcast(x: TensorBox, dtype: torch.dtype, *, copy=False):
    x_dtype = x.get_dtype()
    if x_dtype == dtype:
        return clone(x) if copy else x

    def _get_primitive_bitwidth(dtype):
        if dtype.is_floating_point:
            return torch.finfo(dtype).bits
        elif dtype == torch.bool:
            # torch.iinfo doesn't support bool; bools are stored as uint8 (8 bits)
            return 8
        else:
            return torch.iinfo(dtype).bits

    src_bits = _get_primitive_bitwidth(x_dtype)
    dst_bits = _get_primitive_bitwidth(dtype)
    if src_bits != dst_bits:
        # fallback to aten eager implementation for differing bitwidths
        x_cont = ir.ExternKernel.require_contiguous_strides(x)
        return fallback_handler(aten.view.dtype)(x_cont, dtype)
    else:
        return TensorBox(DtypeView.create(x, dtype))


@register_lowering(aten.view.dtype, type_promotion_kind=None)
def _view_dtype(x: TensorBox, dtype: torch.dtype):
    if dtype.is_complex or x.get_dtype().is_complex:
        return TensorBox.create(
            ir.ComplexView.create(torch.ops.aten.view.dtype, x, dtype)
        )
    return to_dtype_bitcast(x, dtype)


def to_device(x: TensorBox, device: torch.device, *, copy=False, non_blocking=False):
    device = decode_device(device)
    if x.get_device() == device:
        return clone(x) if copy else x
    return TensorBox.create(ir.DeviceCopy.create(x, device, non_blocking))


@register_lowering(prims.device_put, type_promotion_kind=None)
def _device_put(x: TensorBox, device: torch.device, non_blocking=False):
    return to_device(x, device, copy=True, non_blocking=non_blocking)


def register_pointwise(
    aten_fn,
    name=None,
    broadcast=True,
    type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT,
    convert_input_to_bool=False,
    override_return_dtype=None,
    override_fn_when_input_bool=None,
    allow_alpha=False,
    use_fma_for_alpha=False,
    strict_sub_alpha=False,
    triton_fallback=None,
    round_scalars_to_tensor_dtype=False,
    preserve_scalar_precision=False,
):
    """A pointwise function that maps ops.{name} to inputs"""
    name = name or aten_fn.__name__
    register_pointwise_op(name)
    fn = ops_wrapper(name)

    register_op_dtype_propagation_rules(
        name, type_promotion_kind, override_return_dtype
    )

    if override_fn_when_input_bool is not None:
        override_fn_when_input_bool = ops_wrapper(override_fn_when_input_bool)

    fn = make_pointwise(
        fn,
        override_return_dtype=override_return_dtype,
        override_fn_when_input_bool=override_fn_when_input_bool,
        allow_alpha=allow_alpha,
        use_fma_for_alpha=use_fma_for_alpha,
        strict_sub_alpha=strict_sub_alpha,
        triton_fallback=triton_fallback,
        round_scalars_to_tensor_dtype=round_scalars_to_tensor_dtype,
        preserve_scalar_precision=preserve_scalar_precision,
    )
    fn = register_lowering(
        aten_fn,
        broadcast=broadcast,
        type_promotion_kind=type_promotion_kind,
        convert_input_to_bool=convert_input_to_bool,
    )(fn)

    if hasattr(prims, name):
        register_lowering(
            getattr(prims, name),
            type_promotion_kind=None,
            convert_input_to_bool=convert_input_to_bool,
        )(fn)
    return fn


register_op_dtype_propagation_rules(
    "ldexp",
    type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.INT_TO_FLOAT,
    override_return_dtype=None,
)


@register_lowering(aten.ldexp, broadcast=True, type_promotion_kind=None)
def ldexp_lowering(x: TensorBox, n: TensorBox):
    ldexp_fn = ops_wrapper("ldexp")

    x_dtype = x.get_dtype()
    n_dtype = n.get_dtype()

    if (
        is_strict_cuda_triton(x.get_device())
        and x_dtype in (torch.float16, torch.bfloat16)
        and n_dtype == x_dtype
    ):
        return mul(x, pow(full_like(n, 2), n))

    x_is_float = x_dtype.is_floating_point
    n_is_int = not n_dtype.is_floating_point and n_dtype != torch.bool

    if x_is_float and n_is_int:
        # Use native ldexp
        def compute_ldexp(x, n):
            return ldexp_fn(x, n)

        return make_pointwise(compute_ldexp)(x, n)
    else:
        # Fall back to decomposition: x * pow(2, n)
        out_dtype = torch.float32 if is_integer_type(x) else x_dtype

        def compute_fallback(x, n):
            n_out_type = ops.to_dtype(n, out_dtype)
            two = ops.constant(2.0, out_dtype)
            pow_result = ops.pow(two, n_out_type)
            return ops.mul(x, pow_result)

        return make_pointwise(
            compute_fallback,
            override_return_dtype=out_dtype,
        )(x, n)


def register_frexp():
    """A pointwise function that maps ops.frexp to inputs"""
    name = "frexp"
    frexp = ops_wrapper("frexp")

    def frexp0(*args, **kwargs):
        return frexp(*args, **kwargs)[0]  # type: ignore[index]

    def frexp1(*args, **kwargs):
        return frexp(*args, **kwargs)[1]  # type: ignore[index]

    pw_fns = [
        make_pointwise(frexp0),
        make_pointwise(frexp1, override_return_dtype=torch.int32),
    ]

    def fn(*args, **kwargs):
        return pw_fns[0](*args, **kwargs), pw_fns[1](*args, **kwargs)

    fn = register_lowering(
        aten.frexp,
    )(fn)

    if hasattr(prims, name):
        register_lowering(
            getattr(prims, name),
            type_promotion_kind=None,
        )(fn)
    return fn


register_frexp()


def register_foreach_pointwise(
    aten_fn,
    pointwise_lowering_fn,
    allow_alpha=False,
    scalar_kwarg="alpha",
):
    fn = make_foreach_pointwise(
        pointwise_lowering_fn, allow_alpha=allow_alpha, scalar_kwarg=scalar_kwarg
    )
    fn = _register_foreach_lowering(aten_fn, fn)
    return fn


@register_lowering([aten.where, prims.where], broadcast=False, type_promotion_kind=None)
def where(cond, a, b):
    r"""Lower selection while preserving native operand precision and strides."""
    if cond.get_dtype() not in (torch.bool, torch.uint8):
        raise RuntimeError("where expected condition to be a boolean tensor")
    cond = to_dtype(cond, torch.bool)

    def fn(*args):
        return ops.where(*args)

    if isinstance(a, (float, int)):
        a = constant_like(a)(b)
    if isinstance(b, (float, int)):
        b = constant_like(b)(a)

    args = [cond, a, b]
    dtype = get_promoted_dtype(
        args[1], args[2], type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT
    )
    device = next(
        (
            x.get_device_or_error()
            for x in args
            if isinstance(x, TensorBox) and is_gpu(x.get_device_or_error().type)
        ),
        cond.get_device_or_error(),
    )
    if dtype in (
        torch.complex32,
        torch.complex64,
        torch.complex128,
    ) and is_strict_cuda_triton(device):
        cond = to_device(cond, device)
        real_dtype = {
            torch.complex32: torch.float16,
            torch.complex64: torch.float32,
            torch.complex128: torch.float64,
        }[dtype]
        int_dtype = {2: torch.int16, 4: torch.int32, 8: torch.int64}[
            real_dtype.itemsize
        ]

        def component_bits(x):
            # Eager promotes on the original device before copying CPU scalars.
            if (
                x.get_device().type == "cpu"
                and not x.get_size()
                and x.get_dtype() != dtype
            ):
                if x.get_dtype().is_complex:
                    real, imag = complex_components(x)
                else:
                    real, imag = (
                        x,
                        full([], 0, dtype=x.get_dtype(), device=x.get_device()),
                    )
                real, imag = to_dtype(real, real_dtype), to_dtype(imag, real_dtype)
                components = cat(
                    (
                        unsqueeze(to_device(real, device), -1),
                        unsqueeze(to_device(imag, device), -1),
                    ),
                    -1,
                )
                return to_dtype_bitcast(components, int_dtype)
            if x.get_dtype() != dtype:
                x = _convert_element_type(x, dtype)
            x = to_device(x, device)
            components = TensorBox.create(
                ir.ComplexView.create(aten.view_as_real.default, x)
            )
            return to_dtype_bitcast(components, int_dtype)

        # Integer selection preserves signed zeros and signaling NaN payloads.
        selected = where(unsqueeze(cond, -1), component_bits(a), component_bits(b))
        components = to_dtype_bitcast(selected, real_dtype)
        return TensorBox.create(
            ir.ComplexView.create(
                aten.view_as_complex.default,
                ir.ExternKernel.require_contiguous_strides(components),
            )
        )
    indices = [i for i, x in enumerate(args) if isinstance(x, TensorBox)]
    for i, x in zip(indices, broadcast_tensors(*[args[i] for i in indices])):
        args[i] = x
    for i in range(len(args)):
        if isinstance(args[i], ir.Constant):
            args[i] = ExpandView.create(args[i], list(args[indices[0]].get_size()))
    return make_pointwise(fn, override_return_dtype=dtype)(
        args[0], to_dtype(args[1], dtype), to_dtype(args[2], dtype)
    )


@register_lowering(aten.broadcast_tensors, broadcast=False, type_promotion_kind=None)
def broadcast_tensors(*inputs):
    if len(inputs) == 1:
        if isinstance(inputs[0], (list, tuple)):
            return broadcast_tensors(*inputs[0])
        return inputs
    target: list[sympy.Expr] = functools.reduce(
        broadcast_symbolic_shapes, (x.get_size() for x in inputs), ()
    )
    outputs = []
    for x in inputs:
        if (sizes := tuple(x.get_size())) == target:
            pass

        elif len(sizes) != len(target) or any(
            V.graph.sizevars.is_size_one_or_false(a)
            != V.graph.sizevars.is_size_one_or_false(b)
            for a, b in zip(sizes, target)
        ):
            x = expand(x, target)
        outputs.append(x)
    return outputs


@register_lowering([aten.alias, aten.detach, aten.detach_, aten.lift, prims.view_of])
def nop(x):
    return x  # AOT autograd handles this for us


if hasattr(aten, "lift_fresh"):
    register_lowering(aten.lift_fresh)(nop)


@register_lowering(aten.squeeze, type_promotion_kind=None)
def squeeze(x, dim=None):
    if not (isinstance(x, TensorBox)):
        raise AssertionError("expected: isinstance(x, TensorBox)")
    if dim is None:
        return TensorBox(SqueezeView.create(x.data))

    dim = (
        V.graph.sizevars.guard_int(dim)
        if isinstance(dim, (int, sympy.Expr))
        else tuple(V.graph.sizevars.guard_int(d) for d in dim)
    )
    dim = canonicalize_dims(len(x.get_size()), dim)  # type: ignore[call-overload]
    dims = OrderedSet((dim,) if not isinstance(dim, tuple) else dim)

    new_shape = []
    for d, s in enumerate(x.get_size()):
        if not (d in dims and V.graph.sizevars.guard_or_false(sympy.Eq(s, 1))):
            new_shape.append(s)

    # squeeze does nothing if the size isn't 1
    return view(x, new_shape) if new_shape != x.get_size() else x


@register_lowering(aten.squeeze_copy, type_promotion_kind=None)
def squeeze_copy(x, dim=None):
    return clone(squeeze(x, dim))


@register_lowering([aten.squeeze_])
def squeeze_(x, dim=None):
    val = squeeze(x, dim)
    if not (isinstance(x, TensorBox)):
        raise AssertionError("expected: isinstance(x, TensorBox)")
    if not (isinstance(val, TensorBox)):
        raise AssertionError("expected: isinstance(val, TensorBox)")
    x.data = val.data
    return x


@register_lowering(aten.isinf)
def isinf(x):
    if is_integer_type(x):
        return full_like(x, False, dtype=torch.bool)
    fn = ops_wrapper("isinf")
    return make_pointwise(fn, override_return_dtype=torch.bool)(x)


@register_lowering(aten.isnan)
def isnan(x):
    if is_integer_type(x):
        return full_like(x, False, dtype=torch.bool)
    fn = ops_wrapper("isnan")
    return make_pointwise(fn, override_return_dtype=torch.bool)(x)


@register_lowering(aten.ceil)
def ceil(x):
    if is_integer_type(x):
        return clone(x)
    fn = ops_wrapper("ceil")
    return make_pointwise(fn)(x)


@register_lowering(aten.floor)
def floor(x):
    if is_integer_type(x):
        return clone(x)
    fn = ops_wrapper("floor")
    return make_pointwise(fn)(x)


@register_lowering(aten.round.default)
def round(x):
    if is_integer_type(x):
        return clone(x)
    else:
        fn = ops_wrapper("round")
        return make_pointwise(fn)(x)


@register_lowering(aten.round.decimals)
def round_decimals(x, decimals=0):
    if not is_strict_cuda_triton(x.get_device()):
        return fallback_handler(aten.round.decimals, add_to_fallback_set=False)(
            x, decimals=decimals
        )
    dtype = x.get_dtype()
    try:
        scale = 10.0 ** (-decimals if decimals < 0 else decimals)
    except OverflowError:
        scale = float("inf")
    scale = torch.tensor(scale, dtype=dtype).item()
    narrow = dtype in (torch.float16, torch.bfloat16)

    def fn(value):
        factor = ops.constant(scale, get_computation_dtype(dtype))
        scaled = ops.div_rn(value, factor) if decimals < 0 else ops.mul(value, factor)
        if narrow:
            # CUDA rounds the scalar_t product/quotient before nearbyint promotes it.
            scaled = ops.to_dtype(scaled, dtype, use_compute_types=False)
            scaled = ops.to_dtype(scaled, torch.float32)
        rounded = ops.round(scaled)
        return ops.mul(rounded, factor) if decimals < 0 else ops.div_rn(rounded, factor)

    return make_pointwise(fn)(x)


@register_lowering(aten.trunc)
def trunc(x):
    if is_integer_type(x):
        return clone(x)
    fn = ops_wrapper("trunc")
    return make_pointwise(fn)(x)


@register_lowering(aten.expand, type_promotion_kind=None)
def expand(x, sizes, *, implicit=False, graph_fanout=False):
    # `implicit` is autograd-internal metadata (see aten::expand schema); it
    # does not affect the produced tensor, so the lowering ignores it. Without
    # this kwarg the lowering rejects graphs produced by dynamo autograd where
    # aten.expand.default is emitted with implicit=False.
    del implicit
    (x,) = promote_constants([x])
    if isinstance(x, ir.BaseConstant):
        return ExpandView.create(x, tuple(sizes))
    if not (isinstance(x, TensorBox)):
        raise AssertionError("expected: isinstance(x, TensorBox)")
    if not (isinstance(sizes, (list, tuple))):
        raise AssertionError("expected: isinstance(sizes, (list, tuple))")
    if tuple(x.get_size()) == tuple(sizes):
        return x

    if not free_unbacked_symbols(x.get_size()):
        x_size_product = int(
            V.graph.sizevars.guarding_hint_or_throw(sympy_product(x.get_size()))
        )
        # TODO: It would be better to realize the input if any of its sizes
        # are unbacked, because typically the size will be non-zero.  However,
        # this cannot be done directly as below as we'll choke on the size_hint
        # here
        if x_size_product > 0 and not free_unbacked_symbols(sizes):
            # Broadcast loop reuse is not graph fanout; keep the graph-fanout
            # read-count heuristic from materializing cheap expanded producers.
            # graph_fanout=True is for consumers that cannot hoist the broadcast
            # load out of their loop: a reduction over the broadcast dim can, but
            # a pointwise or scatter loop over the expanded size folds that dim
            # into its own index space and so reloads x at every position.
            # In deterministic modes, preserve the old materialization boundary
            # since fusing through expanded inputs can change reduction numerics.
            x.mark_reuse(
                int(V.graph.sizevars.guarding_hint_or_throw(sympy_product(sizes)))
                // x_size_product,
                graph_reuse=graph_fanout
                or config.deterministic
                or torch.are_deterministic_algorithms_enabled(),
            )
    return TensorBox(ExpandView.create(x.data, tuple(sizes)))


@register_lowering(prims.broadcast_in_dim, type_promotion_kind=None)
def broadcast_in_dim(a, shape, broadcast_dimensions):
    s = list(shape)
    for broadcast_dimension in broadcast_dimensions:
        s[broadcast_dimension] = -1

    v = a
    for idx, x in enumerate(s):
        if x != -1:
            v = unsqueeze(v, idx)

    return expand(v, shape)


@register_lowering(aten.expand_as, type_promotion_kind=None)
def expand_as(x, y):
    return expand(x, y.get_size())


@register_lowering(aten.repeat)
def repeat(x, repeats):
    old_size = list(x.get_size())
    if len(repeats) > len(old_size):
        old_size = [sympy.S.One] * (len(repeats) - len(old_size)) + old_size
        x = view(x, list(old_size))
    if len(repeats) != len(x.get_size()):
        raise AssertionError("expected: len(repeats) == len(x.get_size())")

    new_size = list(x.get_size())

    zero_tensor = False
    for i in range(len(repeats)):
        if repeats[i] == 0:
            zero_tensor = True
        new_size[i] = new_size[i] * repeats[i]

    if zero_tensor:
        return empty(new_size, dtype=x.get_dtype(), device=x.get_device())
    if all((a == 1 or b == 1) for a, b in zip(repeats, old_size)):
        return clone(expand(x, new_size))
    if not V.choices.use_modular_indexing(
        x.get_device(), numel=sympy_product(new_size), kind="repeat"
    ):
        # Interleave [r0, n0, r1, n1, ...] so the merge of each pair is handled
        # by View.create, which realizes the expanded copy instead of indexing
        # the input with ModularIndexing.
        expand_size = [s for pair in zip(repeats, old_size) for s in pair]
        unit_size = [s for n in old_size for s in (1, n)]
        return view(expand(view(x, unit_size), expand_size), new_size)

    x_loader: Callable[[Any], Any]

    def inner_fn(index):
        if len(index) != len(repeats):
            raise AssertionError("expected: len(index) == len(repeats)")
        index = list(index)
        for i in range(len(repeats)):
            if repeats[i] != 1:
                if old_size[i] == 1:
                    index[i] = sympy.S.Zero
                else:
                    index[i] = ModularIndexing(index[i], 1, old_size[i])
        return x_loader(index)

    # TODO Laith is there better check
    if not free_unbacked_symbols(old_size) and not free_unbacked_symbols(new_size):
        old_size_product = V.graph.sizevars.guarding_hint_or_throw(
            sympy_product(old_size)
        )
        if old_size_product > 0:
            # maybe realize the input but skip for unbacked symints since it'll
            # choke on the size hint.
            x.mark_reuse(
                V.graph.sizevars.guarding_hint_or_throw(sympy_product(new_size))
                // old_size_product
            )

    x_loader = x.make_loader()
    return Pointwise.create(
        device=x.get_device(),
        dtype=x.get_dtype(),
        inner_fn=inner_fn,
        ranges=list(new_size),
    )


@register_lowering(aten._unsafe_view, type_promotion_kind=None)
@register_lowering(aten.view, type_promotion_kind=None)
@register_lowering(aten.reshape, type_promotion_kind=None)
def view(x: ir.IRNode, sizes: Sequence[sympy.Expr]) -> TensorBox:
    # post-mm_args operands are raw ReinterpretView/StorageBox nodes, and taking
    # .data on those would drop the view itself
    data = x.data if isinstance(x, TensorBox) else x
    return TensorBox(View.create(data, sizes))


@register_lowering(aten.permute, type_promotion_kind=None)
def permute(x, dims):
    if not (isinstance(x, TensorBox)):
        raise AssertionError("expected: isinstance(x, TensorBox)")
    if not (isinstance(dims, (list, tuple))):
        raise AssertionError("expected: isinstance(dims, (list, tuple))")
    return TensorBox(PermuteView.create(x.data, tuple(dims)))


# Note: logic in this function need to be always synchronized with
# slice_forward in fake implementation.
def _register_unbacked_slice_size_bindings(dim, start, end, step, size):
    """Register DynamicSliceSize for any unbacked size bindings on the current FX node.

    Unbacked symbols may have been allocated at trace time of the slice
    that inductor must define so the assertion
    new_unbacked_defs >= renamed_unbacked_bindings passes in run_node.

    Returns (sym_size, sym_storage) parsed from the bindings, or (None, None).
    """
    from torch.fx.experimental.symbolic_shapes import (
        CallMethodKey,
        resolve_unbacked_bindings,
    )

    # current_node may be None when slice_ is called from template rendering
    # (e.g. cpp_template_kernel.slice_nd) rather than FX graph lowering.
    current_node = V.graph.current_node
    node_unbacked_bindings = resolve_unbacked_bindings(
        V.graph.sizevars.shape_env,
        current_node.meta.get("unbacked_bindings", {})
        if current_node is not None
        else {},
    )
    sym_size, sym_storage = None, None
    if node_unbacked_bindings:
        if len(node_unbacked_bindings) > 2:
            raise AssertionError(node_unbacked_bindings)
        for sym, keypath in node_unbacked_bindings.items():
            if keypath == (CallMethodKey("size"), pytree.SequenceKey(dim)):
                sym_size = sym
            elif keypath == (CallMethodKey("storage_offset"),):
                sym_storage = sym
        if sym_size is not None:
            b_size = ir.DynamicSliceSize(sym_size, start, end, step, size)
            b_size.name = V.graph.register_buffer(b_size)
            V.graph.register_operation(b_size)
        # NOTE: storage_offset registration is not handled here — it is only
        # needed in the ambiguous (unbacked start/end) path, where it is
        # handled via DynamicSelectStorageOffset after this helper returns.
    return sym_size, sym_storage


def _compute_slice_index(index, size, default=None):
    if index is None:
        return default

    guard = V.graph.sizevars.guard_or_false
    index = sympy.expand(index)
    size = sympy.expand(size)
    if guard(sympy.And(sympy.Ge(index, 0), sympy.Le(index, size))):
        return index
    elif guard(sympy.And(sympy.Lt(index, 0), sympy.Ge(index, -size))):
        return index + size
    elif guard(sympy.Gt(index, size)):
        return size
    elif guard(sympy.Lt(index, -size)):
        return 0
    elif guard(sympy.Ge(index, 0)):
        # If index >= 0, the resolved index is at most min(index, size).
        return Min(index, size)
    elif guard(sympy.Lt(index, 0)):
        # If index < 0, wrap and clamp: the resolved index is at least 0.
        return Max(index + size, 0)
    return None


def _clamp_slice_end_to_start(end, start):
    if V.graph.sizevars.statically_known_geq(end, start):
        return end
    if V.graph.sizevars.statically_known_leq(end, start):
        return start
    return Max(end, start)


def _dynamic_view_storage_offset(x, dim, index, symbol, *, clamp):
    # A graph binding describes captured reference metadata, even if lowering
    # restored a producer's native layout. Bind that offset in its own geometry;
    # the physical view address uses the lowered base's geometry separately.
    from torch.fx.experimental.proxy_tensor import _normalize_original_aten_index

    dim = int(dim)
    reference = _original_aten_reference_value(V.graph.current_node.args[0])
    buffer = ir.DynamicSelectStorageOffset(
        symbol,
        index,
        convert_symint_to_expr(reference.storage_offset()),
        convert_symint_to_expr(reference.stride(dim)),
        convert_symint_to_expr(reference.size(dim)),
        clamp=clamp,
    )
    buffer.name = V.graph.register_buffer(buffer)
    V.graph.register_operation(buffer)
    size = x.get_size()[dim]
    normalized = _normalize_original_aten_index(index, size, clamp=clamp)
    return x.get_layout().offset + x.get_stride()[dim] * normalized


@register_lowering(aten.slice, type_promotion_kind=None)
def slice_(x, dim=0, start=0, end=sys.maxsize, step=1, clamp=True):
    """
    Lowers a slice call, creating ExternKernels for the output size & storage offset symbols,
    if the indices are unbacked and appropriate semantics aren't known.
    If they are known (indices are static/backed/unbacked with info), a SliceView is created.
    """

    if not (isinstance(x, TensorBox)):
        raise AssertionError("expected: isinstance(x, TensorBox)")
    dim = _validate_dim(x, dim, 0)
    size = x.get_size()[dim]
    step = sympy.expand(step)
    if not (isinstance(step, sympy.Expr) or step > 0):
        raise AssertionError(step)

    # maybe apply slice optimization
    try:
        if (
            start == 0
            and V.graph.sizevars.statically_known_leq(size, end)
            and step == 1
        ):
            _, sym_storage = _register_unbacked_slice_size_bindings(
                dim, start, end, step, size
            )
            if sym_storage is not None:
                raise AssertionError(
                    "Unexpected storage_offset unbacked binding for no-op slice"
                )
            return x
    except TypeError:
        pass

    start_index, end_index = None, None
    # ambiguous_slice=False means we know what semantics this slice call follows,
    # and don't need to generate an extern kernel to represent the output size.
    # This is assumed True for clamp=False
    # (meant to follow standard indexing semantics: 0 <= index < size)
    ambiguous_slice = clamp
    if ambiguous_slice:
        start_index = _compute_slice_index(start, size, 0)
        # Special case: if end is maxsize (unbounded), use size directly
        # This matches the logic in fake_impls.py
        if end is not None and V.graph.sizevars.statically_known_equals(
            end, sys.maxsize
        ):
            end_index = size
        else:
            end_index = _compute_slice_index(end, size, size)
        if start_index is not None and end_index is not None:
            start, end = start_index, end_index
            ambiguous_slice = False

    if not ambiguous_slice:
        _, sym_storage = _register_unbacked_slice_size_bindings(
            dim, start, end, step, size
        )
        if sym_storage is not None:
            raise AssertionError(
                "Unexpected storage_offset unbacked binding when both "
                "start and end indices are resolved"
            )

        return TensorBox(
            ir.SliceView.create(x.data, dim, start, end, step, clamp=clamp)
        )  # go to SliceView/ReinterpretView

    # unbacked territory: unbacked start / end
    if not (clamp):
        raise AssertionError("expected: clamp")
    if not (start_index is None or end_index is None):
        raise AssertionError("expected: start_index is None or end_index is None")
    sym_size, sym_storage = _register_unbacked_slice_size_bindings(
        dim, start, end, step, x.get_size()[dim]
    )
    if sym_size is None:
        raise AssertionError("expected: sym_size is not None")

    if x.maybe_get_layout() is None:
        # realize tensor before accessing layout
        x.realize()
    stride = x.maybe_get_stride()

    if start_index is not None:
        # we shouldn't have allocated storage offset symbol if start index was determinable
        if sym_storage is not None:
            raise AssertionError("expected: sym_storage is None")
        if stride is None:
            return TensorBox(
                ir.SliceView.create_with_size(x.data, dim, start_index, sym_size, step)
            )
        new_storage_offset = x.get_layout().offset + start_index * stride[dim]
    else:
        if stride is None:
            raise AssertionError("expected: stride is not None")
        new_storage_offset = _dynamic_view_storage_offset(
            x, dim, start, sym_storage, clamp=True
        )

    new_sizes = list(x.get_size())
    new_strides = list(stride)
    new_sizes[dim] = sym_size
    new_strides[dim] *= step
    return as_strided(
        x,
        new_sizes,
        new_strides,
        new_storage_offset,
        storage_offset_relative_to_input_storage=False,
    )


def _record_input_as_strided(
    data: ir.IRNode, layout: ir.FixedLayout, needed: sympy.Expr
) -> None:
    """For aot_inductor.cudagraphs, records the first as_strided view of a
    graph input that may read outside the input's own elements (`needed` is
    the view's storage size), which AOTI's CUDA graphs copy alone."""
    if not (
        V.graph.aot_mode
        and config.aot_inductor.cudagraphs
        and V.graph.input_as_strided_node is None
        and isinstance(data, ir.InputBuffer)
        and data.get_name() in V.graph.graph_inputs
    ):
        return
    input_layout = data.get_layout()
    numel = sympy_product(input_layout.size)
    sizevars = V.graph.sizevars
    if not (
        sizevars.statically_known_equals(input_layout.storage_size(), numel)
        and sizevars.statically_known_geq(layout.offset, 0)
        and sizevars.statically_known_leq(needed, numel)
    ):
        V.graph.input_as_strided_node = V.graph.current_node


@register_lowering(aten.as_strided, type_promotion_kind=None)
def as_strided(
    x,
    size,
    stride,
    storage_offset=None,
    *,
    storage_offset_relative_to_input_storage=True,
):
    """Lower aten.as_strided to a ReinterpretView of ``x``'s underlying storage."""
    explicit_storage_offset = (
        storage_offset is not None and storage_offset_relative_to_input_storage
    )
    new_device = None
    new_dtype = None
    if isinstance(x, TensorBox) and isinstance(x.data, ir.BaseView):
        # Note: Merging views
        # When we use as_strided, we can rewrite the size/stride/offset
        # of the incoming buffer x. If x is a view, we would overwrite
        # its metadata. Except for dtype, which we need to propagate.

        # Technically device is not needed because it is not possible
        # to have a cross-device view today.
        new_device = x.get_device()
        new_dtype = x.dtype
        if storage_offset is None and x.maybe_get_layout() is not None:
            storage_offset = x.get_layout().offset
        x = x.data.unwrap_view()
    x.realize()
    if not ir.is_storage_and_layout(x):
        raise NotImplementedError(f"unrealized as_strided({x}, ...)")
    storage, old_layout = ir.as_storage_and_layout(x)
    storage_offset = (
        convert_symint_to_expr(storage_offset) if storage_offset is not None else 0
    )
    storage_data = storage.data if isinstance(storage, ir.StorageBox) else storage
    if explicit_storage_offset and isinstance(storage_data, ir.InputBuffer):
        # Runtime graph input pointers already include the input tensor's
        # storage_offset(), but explicit as_strided offsets are storage-relative.
        storage_offset = sympy.expand(
            storage_offset
            - V.graph.graph_input_storage_offsets.get(storage_data.get_name(), 0)
        )
        if torch.version.hip is not None and not V.graph.sizevars.statically_known_geq(
            storage_offset, 0
        ):
            # Unlike padding's masked negative indices, this rebase can access
            # storage before the incoming pointer, even inside a masked load.
            V.graph.inputs_with_negative_as_strided_offset.add(storage_data.get_name())
    new_layout = ir.FixedLayout(
        new_device if new_device else old_layout.device,
        new_dtype if new_dtype else old_layout.dtype,
        [sympy.expand(s) for s in size],
        [sympy.expand(s) for s in stride],
        sympy.expand(storage_offset),
    )
    # aten.as_strided offsets are storage-relative, but a realized buffer holds only
    # what was allocated for it: whatever else the original tensor aliased is simply
    # not there, so reinterpreting past the buffer would codegen an unmasked
    # out-of-bounds read. The bound is the allocation and not the layout, because
    # inplace padding deliberately over-allocates and records that in
    # buffer_to_padded_size, which is what codegen sizes the buffer by. InputBuffers
    # are exempt -- their real storage may legitimately extend past the layout, and
    # the adjustment above has already rebased the offset onto the incoming pointer.
    needed = new_layout.storage_size()
    _record_input_as_strided(storage_data, new_layout, needed)
    buffer = storage_data if isinstance(storage_data, ir.Buffer) else None
    if buffer is not None and not isinstance(buffer, ir.InputBuffer):
        allocated = V.graph.get_allocation_storage_size(buffer)
        if V.graph.sizevars.statically_known_gt(needed, allocated):
            raise NotImplementedError(
                f"as_strided({size}, {stride}, {storage_offset}) requires {needed} "
                f"elements but {buffer.get_name()} holds only {allocated}. This "
                f"happens when a tensor aliasing a larger storage is realized as its own "
                f"buffer; clone the base and re-derive the view instead."
            )
        # Symbolic extents are not always statically comparable: check_leq raises
        # when the shape env can refute this, and otherwise defers a runtime
        # assertion. A warm FX graph cache replays the artifact without re-running
        # this lowering, so the deferred half does not survive a cache hit -- backed
        # shapes fail loudly either way, an unbacked over-extent may not.
        V.graph.sizevars.check_leq(needed, allocated)
    return TensorBox(ir.ReinterpretView(data=storage, layout=new_layout))


@register_lowering(aten.as_strided_, type_promotion_kind=None)
def as_strided_(x, size, stride, storage_offset=None):
    if not (isinstance(x, TensorBox)):
        raise AssertionError("expected: isinstance(x, TensorBox)")
    x.data = as_strided(x, size, stride, storage_offset).data
    return x


@register_lowering(aten.as_strided_copy, type_promotion_kind=None)
def as_strided_copy(x, size, stride, storage_offset=None):
    result = as_strided(x, size, stride, storage_offset)
    return clone(result)


def pointwise_cat(inputs, dim=0):
    # (inclusive, exclusive)
    inputs_ranges: list[tuple[sympy.Expr, sympy.Expr]] = []
    prev_end = 0
    for inp in inputs:
        inputs_ranges.append((prev_end, prev_end + inp.get_size()[dim]))  # type: ignore[arg-type]
        prev_end = inputs_ranges[-1][-1]  # type: ignore[assignment]

    inputs_loaders = [inp.make_loader() for inp in inputs]

    def inner_fn(idx):
        idx_dim = ops.index_expr(idx[dim], torch.int64)

        masks = []
        masked_loads = []
        for i in range(len(inputs)):
            start = (
                ops.constant(0, torch.int64)
                if i == 0
                else ops.index_expr(inputs_ranges[i][0], torch.int64)
            )
            end = ops.index_expr(inputs_ranges[i][1], torch.int64)

            start_cond = ops.ge(idx_dim, start)
            end_cond = ops.lt(idx_dim, end)
            if i == 0:
                mask = end_cond
            elif i == len(inputs) - 1:
                mask = start_cond
            else:
                mask = ops.and_(start_cond, end_cond)

            masks.append(mask)
            idx_load = list(idx)

            # if we're concatting [4], [2]
            # when we index the second tensor for 5 we want to index 5 - 4
            # Use Identity to prevent expansion of index * stride to keep expression
            # in same int bitwidth as shape
            idx_load[dim] = Identity(idx_load[dim] - inputs_ranges[i][0])

            masked_loads.append(
                ops.masked(
                    mask,
                    lambda: inputs_loaders[i](idx_load),
                    0.0,  # this value should be unused
                ),
            )

        next_val = masked_loads[-1]
        for i in range((len(inputs)) - 2, -1, -1):
            next_val = ops.where(
                masks[i],
                masked_loads[i],
                next_val,
            )
        return next_val

    new_size = list(inputs[0].get_size())
    new_size[dim] = inputs_ranges[-1][-1]

    return Pointwise.create(
        device=inputs[0].get_device(),
        dtype=inputs[0].get_dtype(),
        inner_fn=inner_fn,
        ranges=new_size,
    )


@register_lowering(quantized_decomposed.quantize_per_channel, type_promotion_kind=None)
def quantized_decomposed_quantize_per_channel(
    input: TensorBox,
    scales: TensorBox,
    zero_points: TensorBox,
    axis: int,
    quant_min: int,
    quant_max: int,
    dtype: torch.dtype,
) -> TensorBox:
    if len(scales.get_size()) != 1:
        raise AssertionError("expect scales 1 dim")
    if len(zero_points.get_size()) != 1:
        raise AssertionError("expect zero_points 1 dim")

    if input.get_dtype() == torch.bfloat16:
        input = to_dtype(input, torch.float32)
    if input.get_dtype() != torch.float32:
        raise AssertionError(
            f"Expecting input to have dtype torch.float32, but got dtype: {input.get_dtype()}"
        )
    if axis >= len(input.get_size()):
        raise AssertionError(f"Expecting axis to be < {len(input.get_size())}")

    input_loader = input.make_loader()
    scales_loader = scales.make_loader()
    zero_points_loader = zero_points.make_loader()

    def inner_fn(idx):
        channel_idx = (idx[axis],)

        input = input_loader(idx)
        scale = scales_loader(channel_idx)
        zero_point = zero_points_loader(channel_idx)
        qmin, qmax = _create_constants(quant_min, quant_max, dtype=torch.float32)

        if scales.dtype != torch.float32:
            scale = ops.to_dtype(scale, torch.float32)
        if zero_points.dtype != torch.int32:
            zero_point = ops.to_dtype(zero_point, torch.int32)
        inv_scale = ops.reciprocal(scale)
        val = ops.round(input * inv_scale) + zero_point
        clamped = ops.maximum(qmin, ops.minimum(qmax, val))
        return ops.to_dtype(clamped, dtype)

    return Pointwise.create(
        device=input.get_device(),
        dtype=dtype,
        inner_fn=inner_fn,
        ranges=input.get_size(),
    )


def _assert_async(cond, msg):
    cond.realize()
    cond = to_dtype(cond, torch.bool)

    def inner_fn(index):
        with ir.ComputedBuffer.force_realize():
            return ops.device_assert_async(cond.make_loader()(index), msg)

    assertion_op = Pointwise.create(
        device=cond.get_device(),
        dtype=cond.get_dtype(),
        inner_fn=inner_fn,
        ranges=list(cond.get_size()),
    )
    assertion_op.realize()
    return assertion_op


@register_lowering(aten._assert_async.msg)
def lower_assert_async(cond, msg):
    return _assert_async(cond, msg)


@register_lowering(aten._functional_assert_async.msg)
def lower_assert_functional_async(cond, msg):
    return _assert_async(cond, msg)


@register_lowering(
    quantized_decomposed.dequantize_per_channel, type_promotion_kind=None
)
def quantized_decomposed_dequantize_per_channel(
    input: TensorBox,
    scales: TensorBox,
    zero_points: TensorBox,
    axis: int,
    quant_min: int,
    quant_max: int,
    dtype: torch.dtype,
    *,
    out_dtype: torch.dtype | None = None,
) -> TensorBox:
    if len(scales.get_size()) != 1:
        raise AssertionError("expect scales 1 dim")
    if len(zero_points.get_size()) != 1:
        raise AssertionError("expect zero_points 1 dim")
    if input.get_dtype() != dtype:
        raise AssertionError(
            f"Expecting input to have dtype {dtype}, but got dtype: {input.get_dtype()}"
        )
    if axis >= len(input.get_size()):
        raise AssertionError(f"Expecting axis to be < {len(input.get_size())}")

    if out_dtype is None:
        out_dtype = torch.float32

    input_loader = input.make_loader()
    scales_loader = scales.make_loader()
    zero_points_loader = zero_points.make_loader()

    def inner_fn(idx):
        channel_idx = (idx[axis],)

        input = input_loader(idx)
        scale = scales_loader(channel_idx)
        zero_point = zero_points_loader(channel_idx)

        if scales.dtype != torch.float32:
            scale = ops.to_dtype(scale, torch.float32)
        if zero_points.dtype != torch.float32:
            zero_point = ops.to_dtype(zero_point, torch.float32)
        val = ops.sub(ops.to_dtype(input, torch.float32), zero_point) * scale
        val = ops.to_dtype(val, out_dtype)
        return val

    return Pointwise.create(
        device=input.get_device(),
        dtype=out_dtype,
        inner_fn=inner_fn,
        ranges=input.get_size(),
    )


@register_lowering(
    quantized_decomposed.quantize_per_tensor.default, type_promotion_kind=None
)
def quantized_decomposed_quantize_per_tensor_default(
    input: TensorBox,
    scale: float,
    zero_point: int,
    quant_min: int,
    quant_max: int,
    dtype: torch.dtype,
) -> TensorBox:
    if input.get_dtype() == torch.bfloat16:
        input = to_dtype(input, torch.float32)
    if input.get_dtype() != torch.float32:
        raise AssertionError(
            f"Expecting input to have dtype torch.float32, but got dtype: {input.get_dtype()}"
        )

    input_loader = input.make_loader()

    def inner_fn(idx, scale, zero_point):
        input = input_loader(idx)
        inv_scale, zero_point = _create_constants(
            1.0 / scale, zero_point, dtype=torch.float32
        )
        val = ops.round(input * inv_scale) + zero_point
        qmin, qmax = _create_constants(quant_min, quant_max, dtype=torch.float32)
        clamped = ops.minimum(ops.maximum(val, qmin), qmax)
        return ops.to_dtype(clamped, dtype)

    return Pointwise.create(
        device=input.get_device(),
        dtype=dtype,
        inner_fn=functools.partial(
            inner_fn, scale=float(scale), zero_point=int(zero_point)
        ),
        ranges=input.get_size(),
    )


@register_lowering(
    quantized_decomposed.dequantize_per_tensor.default, type_promotion_kind=None
)
def quantized_decomposed_dequantize_per_tensor_default(
    input: TensorBox,
    scale: float,
    zero_point: int,
    quant_min: int,
    quant_max: int,
    dtype: torch.dtype,
    *,
    out_dtype: torch.dtype | None = None,
) -> TensorBox:
    if input.get_dtype() != dtype:
        raise AssertionError(
            f"Expecting input to have dtype {dtype}, but got dtype: {input.get_dtype()}"
        )

    if out_dtype is None:
        out_dtype = torch.float32

    input_loader = input.make_loader()

    def inner_fn(idx, scale, zero_point):
        input = input_loader(idx)
        scale, zero_point = _create_constants(scale, zero_point, dtype=torch.float32)
        val = ops.sub(ops.to_dtype(input, torch.float32), zero_point) * scale
        val = ops.to_dtype(val, out_dtype)
        return val

    return Pointwise.create(
        device=input.get_device(),
        dtype=out_dtype,
        inner_fn=functools.partial(
            inner_fn, scale=float(scale), zero_point=int(zero_point)
        ),
        ranges=input.get_size(),
    )


@register_lowering(
    quantized_decomposed.quantize_per_tensor.tensor, type_promotion_kind=None
)
def quantized_decomposed_quantize_per_tensor_tensor(
    input: TensorBox,
    scale: TensorBox,
    zero_point: TensorBox,
    quant_min: int,
    quant_max: int,
    dtype: torch.dtype,
) -> TensorBox:
    if input.get_dtype() == torch.bfloat16:
        input = to_dtype(input, torch.float32)
    if input.get_dtype() != torch.float32:
        raise AssertionError(
            f"Expecting input to have dtype torch.float32, but got dtype: {input.get_dtype()}"
        )
    if not (
        len(scale.get_size()) == 0
        or (len(scale.get_size()) == 1 and scale.get_size()[0] == 1)
    ):
        raise AssertionError("expect scale as scalar tensor")
    if not (
        len(zero_point.get_size()) == 0
        or (len(zero_point.get_size()) == 1 and zero_point.get_size()[0] == 1)
    ):
        raise AssertionError("expect zero_point as scalar tensor")

    input_loader = input.make_loader()
    scale_loader = scale.make_loader()
    zero_point_loader = zero_point.make_loader()

    device = input.get_device()

    def inner_fn(idx):
        input = input_loader(idx)
        _scale = scale_loader((0,) if len(scale.get_size()) == 1 else ())
        _zero_point = zero_point_loader((0,) if len(scale.get_size()) == 1 else ())
        if scale.dtype != torch.float32:
            _scale = ops.to_dtype(_scale, torch.float32)
        if zero_point.dtype != torch.float32:
            _zero_point = ops.to_dtype(_zero_point, torch.float32)
        if device and device.type == "cpu":
            val = ops.fma(input, ops.reciprocal(_scale), _zero_point)
            return ops.round_to_int(val, dtype)
        val = ops.round(input * ops.reciprocal(_scale)) + _zero_point
        qmin, qmax = _create_constants(quant_min, quant_max, dtype=torch.float32)
        clamped = ops.minimum(ops.maximum(val, qmin), qmax)
        return ops.to_dtype(clamped, dtype)

    return Pointwise.create(
        device=input.get_device(),
        dtype=dtype,
        inner_fn=inner_fn,
        ranges=input.get_size(),
    )


@register_lowering(
    quantized_decomposed.dequantize_per_tensor.tensor, type_promotion_kind=None
)
def quantized_decomposed_dequantize_per_tensor_tensor(
    input: TensorBox,
    scale: TensorBox,
    zero_point: TensorBox,
    quant_min: int,
    quant_max: int,
    dtype: torch.dtype,
    *,
    out_dtype: torch.dtype | None = None,
) -> TensorBox:
    if not (
        len(scale.get_size()) == 0
        or (len(scale.get_size()) == 1 and scale.get_size()[0] == 1)
    ):
        raise AssertionError("expect scale as scalar tensor")
    if not (
        len(zero_point.get_size()) == 0
        or (len(zero_point.get_size()) == 1 and zero_point.get_size()[0] == 1)
    ):
        raise AssertionError("expect zero_point as scalar tensor")
    if input.get_dtype() != dtype:
        raise AssertionError(
            f"Expecting input to have dtype {dtype}, but got dtype: {input.get_dtype()}"
        )

    if out_dtype is None:
        out_dtype = torch.float32

    input_loader = input.make_loader()
    scale_loader = scale.make_loader()
    zero_point_loader = zero_point.make_loader()

    def inner_fn(idx):
        input = input_loader(idx)
        _scale = scale_loader((0,) if len(scale.get_size()) == 1 else ())
        _zero_point = zero_point_loader((0,) if len(scale.get_size()) == 1 else ())
        if scale.dtype != torch.float32:
            _scale = ops.to_dtype(_scale, torch.float32)
        if zero_point.dtype != torch.float32:
            _zero_point = ops.to_dtype(_zero_point, torch.float32)
        val = ops.sub(ops.to_dtype(input, torch.float32), _zero_point) * _scale
        val = ops.to_dtype(val, out_dtype)
        return val

    return Pointwise.create(
        device=input.get_device(),
        dtype=out_dtype,
        inner_fn=inner_fn,
        ranges=input.get_size(),
    )


def _cat_inputs_recombine_reduction(inputs: list[TensorBox], dim: int) -> str | None:
    """If all cat inputs share a common upstream reduction buffer whose
    only consumers feed into this cat, return its name so it can be
    excluded from the can_fuse_reduction check.

    Checks common reads for an IR reduction whose numel matches the cat
    output, then verifies via FX origins that all of the reduction's
    consumers feed into the cat inputs."""
    if len(inputs) < 2:
        return None

    common_reads = inputs[0].get_read_names()
    for inp in inputs[1:]:
        common_reads = common_reads & inp.get_read_names()
    if not common_reads:
        return None

    # Find a common read that is an IR reduction buffer whose input
    # numel matches the cat output numel.
    cat_out_numel = convert_symint_to_expr(V.graph.current_node.meta["val"].numel())
    reduction_name = None
    reduction_buf = None
    for name in common_reads:
        buf = V.graph.try_get_buffer(name)
        if (
            buf is not None
            and isinstance(buf, ir.ComputedBuffer)
            and isinstance(buf.data, ir.Reduction)
        ):
            reduction_numel = sympy_product(buf.data.get_size()) * sympy_product(
                buf.data.get_reduction_size()
            )
            if V.graph.sizevars.statically_known_equals(cat_out_numel, reduction_numel):
                reduction_name = name
                reduction_buf = buf
                break

    if reduction_name is None:
        return None

    # Verify the reduction doesn't have consumers outside this cat's
    # computation. Each IR node tracks which FX nodes produced it
    # (origins). Collect the FX origins of all cat inputs, then check
    # that every FX user of the reduction's origins feeds into one of
    # the cat inputs.
    #
    # We also tried checking IR-level users via V.graph.name_to_users,
    # but at lowering time the cat inputs are unrealized TensorBox
    # wrappers (not named buffers), so name_to_users entries can't be
    # correlated back to the cat's input chain.
    #
    # TODO: origins is a set of FX nodes attached to IR nodes during
    # lowering — using it for correctness is fragile. A proper
    # buffer→FX node mapping would be better.
    origins = getattr(reduction_buf, "origins", None)
    if not origins:
        return None

    cat_input_origins: OrderedSet[torch.fx.Node] = OrderedSet()
    for inp in inputs:
        inp_origins = getattr(inp, "origins", None)
        if inp_origins:
            cat_input_origins.update(inp_origins)

    # Check that the reduction FX node's users all feed into the cat.
    # origins may include non-reduction nodes (e.g. pow that feeds into
    # mean), so filter to only reduction ops via torch.Tag.reduction.
    for origin in origins:
        if (
            origin.op == "call_function"
            and isinstance(origin.target, torch._ops.OpOverload)
            and torch.Tag.reduction in origin.target.tags
            and not all(u in cat_input_origins for u in origin.users)
        ):
            return None

    return reduction_name


@register_lowering(aten.cat)
def cat(inputs, dim=0):
    """Lower aten.cat, choosing between pointwise_cat and ConcatKernel."""
    cpu_device = inputs[0].get_device().type == "cpu"
    if cpu_device and all(
        input.get_dtype() in [torch.int8, torch.uint8] for input in inputs
    ):
        # TODO <leslie> Remove this fallback when we support vectorization
        # code gen with uint8 data type directly.
        for input in inputs:
            input.realize()
        if all(len(input.get_size()) == 4 for input in inputs):
            inputs, _ = require_channels_last(aten.cat, *inputs)
        return fallback_handler(aten.cat.default)(inputs, dim)

    if len(inputs) == 1:
        return clone(inputs[0])

    # ATen's cat skips 1-D empty tensors (cat_should_skip_tensor) during
    # dimension validation and concatenation. Replicate that here.
    def _cat_should_skip(t):
        size = t.get_size()
        return len(size) == 1 and V.graph.sizevars.statically_known_equals(size[0], 0)

    skip_mask = [_cat_should_skip(t) for t in inputs]
    if any(skip_mask):
        valid_inputs = [t for t, skip in zip(inputs, skip_mask) if not skip]
        if not valid_inputs:
            return clone(inputs[0])
        if len(valid_inputs) == 1:
            return clone(valid_inputs[0])
        inputs = valid_inputs

    dim = _validate_dim(inputs[0], dim, 0)
    dtype = get_promoted_dtype(
        *inputs, type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT
    )
    inputs = [to_dtype(inp, dtype) for inp in inputs]

    def unwrap_tensor(x: TensorBox | ir.StorageBox) -> ir.IRNode:
        if isinstance(x, TensorBox):
            if isinstance(x.data, ir.BaseView):
                return x.data.unwrap_view()
            else:
                return x.data

        if isinstance(x, ir.StorageBox):
            return x.data

        return x

    def is_reduction(t):
        return isinstance(t, ir.ComputedBuffer) and isinstance(t.data, ir.Reduction)

    def can_fuse_reduction(t, exclude: OrderedSet[str] = OrderedSet()):
        if isinstance(t, (TensorBox, ir.StorageBox)):
            return can_fuse_reduction(unwrap_tensor(t), exclude)
        return (
            is_reduction(t)
            or isinstance(t, ir.Pointwise)
            and any(
                read not in exclude
                and can_fuse_reduction(V.graph.get_buffer(read), exclude)
                for read in t.get_read_names()
            )
        )

    # Pointwise cat evaluates every input's computation for each
    # output element (masked), so fusing reductions in is wasteful.
    # Exception: when inputs just recombine a reduction's output
    # (e.g. qknorm → RoPE → cat), we do not duplicate computation
    recombined = _cat_inputs_recombine_reduction(inputs, dim)
    exclude: OrderedSet[str] = OrderedSet([recombined]) if recombined else OrderedSet()
    fusable_reduction = any(can_fuse_reduction(t, exclude) for t in inputs)

    def should_lower_cat_input(x, numel=None) -> bool:
        # The cat input's own numel; unwrapping a view below reaches its base.
        if numel is None:
            numel = x.get_numel()
        # Unrealized inputs will not be storage and layouts, and we don't want to realize
        # them in case we want to fuse
        if ir.is_storage_and_layout(x):
            storage, _ = ir.as_storage_and_layout(x, freeze=False)
            if ir.ConcatKernel.can_realize_into_without_copy(storage):
                return False
            # Copying all of a buffer Inductor computes can fuse into its
            # producer, which is cheaper than re-reading it in a pointwise cat.
            return not (
                config.cat_fuse_computed_input_copies
                and isinstance(storage.data, ir.ComputedBuffer)
                and not storage.data.is_no_op()
                and V.graph.sizevars.statically_known_equals(numel, storage.get_numel())
            )

        if isinstance(x, (TensorBox, ir.StorageBox)):
            return should_lower_cat_input(unwrap_tensor(x), numel)

        if isinstance(x, ir.Pointwise):
            return True

        return False

    if config.force_pointwise_cat:
        return pointwise_cat(inputs, dim)

    # TODO: We observed negative performance impact of pointwise_cat optimization on CPU so disabled it.
    #             We will revisit this later after enabling vectorization on index_expr.
    if cpu_device:
        return TensorBox(ir.ConcatKernel.create(inputs, dim))

    def op_count(x):
        if isinstance(x, (TensorBox, ir.StorageBox)):
            return op_count(unwrap_tensor(x))

        # this will correspond to a direct memory read
        if not isinstance(x, ir.Pointwise):
            return 0

        count = x.inner_fn_opcount().num_ops
        for read in x.get_read_names():
            count += op_count(V.graph.get_buffer(read))

        return count

    # as inputs increase, possibility for register spilling also increases.
    # Past a certain threshold we only fuse if the input kernels are simple.
    MAX_SIMPLE_OP_COUNT = 2

    def additional_pointwise_ops(op: torch._ops.OpOverload):
        return op in (aten.cat.default, aten.constant_pad_nd.default)

    if len(inputs) <= config.max_complex_pointwise_cat_inputs or (
        (len(inputs) <= config.max_pointwise_cat_inputs)
        and all(op_count(t) <= MAX_SIMPLE_OP_COUNT for t in inputs)
    ):
        pointwise_uses = all(
            is_pointwise_use(use, additional_pointwise_ops)
            for use in V.current_node.users
        )
        # fuse in case we will be used in a pointwise node, and there are any inputs we
        # we can prevent materialization of.
        fuse_pointwise_use = (
            any(should_lower_cat_input(inp) for inp in inputs) and pointwise_uses
        )

        # horizontal fuse in case all inputs will require a copy kernel anyway.
        # only horizontally fuse pointwise kernels

        # Skip pointwise_cat when any cat input has a fusible (pointwise)
        # multi-consumer — ConcatKernel + NonOwningLayout avoids redundant
        # reads. Also skip when input is an unrealized Pointwise with
        # multiple consumers to avoid recomputation (e.g. pad-as-cat).
        def any_input_has_multi_consumers() -> bool:
            current_node = V.current_node
            if current_node is None:
                return False
            fx_args = current_node.args[0]
            if isinstance(fx_args, (list, tuple)):
                input_nodes = fx_args
            elif isinstance(fx_args, torch.fx.Node):
                input_nodes = [fx_args]
            else:
                return False

            if any(skip_mask):
                input_nodes = [n for n, skip in zip(input_nodes, skip_mask) if not skip]

            # A cat input can be consumed by another input to the same cat, for
            # example cat((rotated, -rotated)).  That use is internal to this
            # cat and should not make rotated a multi-consumer input.
            cat_input_nodes = OrderedSet(input_nodes)

            def is_unrealized_pointwise(x):
                if isinstance(x, (TensorBox, ir.StorageBox)):
                    return is_unrealized_pointwise(unwrap_tensor(x))
                return isinstance(x, ir.Pointwise)

            for arg, ir_input in zip(input_nodes, inputs):
                if not hasattr(arg, "users") or len(arg.users) <= 1:
                    continue
                external_users = [
                    u
                    for u in arg.users
                    if u is not current_node and u not in cat_input_nodes
                ]
                if not external_users:
                    continue
                # input will be computed multiple times because other consumers
                # (eg. pointwise) will also inline it. So we should realize-in-place via ConcatKernel
                if any(is_pointwise_use(u) for u in external_users):
                    return True
                # If input is an unrealized Pointwise with multiple consumers, pointwise_cat
                # will inline input without realizing it to memory, causing separate
                # realization cost for input. So we should realize-in-place via ConcatKernel
                if is_unrealized_pointwise(ir_input):
                    return True
            return False

        has_multi_consumers = any_input_has_multi_consumers()

        horizontal_fuse_cat = (
            all(should_lower_cat_input(inp) for inp in inputs) and not fusable_reduction
        )

        if not has_multi_consumers and (fuse_pointwise_use or horizontal_fuse_cat):
            return pointwise_cat(inputs, dim)

    return TensorBox(ir.ConcatKernel.create(inputs, dim))


@register_lowering(aten.diagonal, type_promotion_kind=None)
def diagonal(input, offset: int = 0, dim1: int = 0, dim2: int = 1):
    original_shape = input.get_size()
    num_dims = len(original_shape)
    dim1 = canonicalize_dim(idx=dim1, rank=num_dims)
    dim2 = canonicalize_dim(idx=dim2, rank=num_dims)

    check(
        dim1 != dim2, lambda: f"diagonal dimensions cannot be identical {dim1}, {dim2}"
    )

    offset_negative = V.graph.sizevars.evaluate_expr(sympy.Lt(offset, 0))
    if offset_negative:
        diag_size = V.graph.sizevars.evaluate_max(
            V.graph.sizevars.evaluate_min(
                original_shape[dim1] + offset,
                original_shape[dim2],
            ),
            0,  # type: ignore[arg-type]
        )
    else:
        diag_size = V.graph.sizevars.evaluate_max(
            V.graph.sizevars.evaluate_min(
                original_shape[dim1],
                original_shape[dim2] - offset,
            ),
            0,  # type: ignore[arg-type]
        )

    base_idx = (0, 0)
    if offset_negative:
        base_idx = (-offset, 0)
    else:
        base_idx = (0, offset)

    sizes = [s for i, s in enumerate(original_shape) if i not in (dim1, dim2)]
    sizes.append(diag_size)

    def reindexer(idx):
        diag_idx = idx[-1]
        original_idx = [0] * len(original_shape)
        cur_dim = 0
        for d in range(num_dims):
            if d == dim1:
                original_idx[d] = diag_idx + base_idx[0]
            elif d == dim2:
                original_idx[d] = diag_idx + base_idx[1]
            else:
                original_idx[d] = idx[cur_dim]
                cur_dim += 1

        if cur_dim != len(original_shape) - 2:
            raise AssertionError("expected: cur_dim == len(original_shape) - 2")
        return original_idx

    return TensorBox(ir.GenericView.create(input, sizes, reindexer))


@register_lowering(aten.diagonal_copy, type_promotion_kind=None)
def diagonal_copy(input, offset: int = 0, dim1: int = 0, dim2: int = 1):
    return clone(diagonal(input, offset, dim1, dim2))


@register_lowering(aten.diagonal_scatter, type_promotion_kind=None)
def diagonal_scatter(input, src, offset: int = 0, dim1: int = 0, dim2: int = 1):
    output = clone(input)
    target = diagonal(output, offset, dim1, dim2)
    mutate_to(target, src)
    return output


@register_lowering(aten.select, type_promotion_kind=None)
def select(x, dim, idx):
    idx = sympy.expand(idx)
    size = sympy.expand(x.get_size()[dim])
    actual_index = None

    if V.graph.sizevars.guard_or_false(sympy.Lt(idx, 0)):
        actual_index = idx + size
    elif V.graph.sizevars.guard_or_false(sympy.Ge(idx, 0)):
        actual_index = idx

    if actual_index is not None:
        if has_free_unbacked_symbols(idx):
            # Inductor could generate incorrect views for tensors with unbacked symbols here;
            # Squeeze operations are translated to views, resulting in incorrect strides.
            # Additionally, we want to avoid accidental unbacked unsqueeze semantics. To resolve this,
            # we use as_strided instead.
            # Removing this branch will cause test_unbacked_select_index_with_check to fail.

            # before accessing size, stride, and offset we need to realize.
            x.realize()
            new_size = x.get_size()
            new_stride = x.get_stride()
            new_storage_offset = x.get_layout().offset + new_stride[dim] * actual_index

            del new_size[dim]
            del new_stride[dim]
            return as_strided(
                x,
                new_size,
                new_stride,
                new_storage_offset,
                storage_offset_relative_to_input_storage=False,
            )
        else:
            # no need to clamp, this function handles negative indexing itself
            slice_result = slice_(x, dim, actual_index, actual_index + 1, clamp=False)
            return squeeze(slice_result, dim)

    # Unbacked Semantics:
    # When the index idx is unbacked (e.g., u0), we compute the index dynamically
    # during the lowering of the select operation using DynamicSelectStorageOffset.

    unbacked_bindings = resolve_unbacked_bindings(
        V.graph.sizevars.shape_env, V.graph.current_node.meta["unbacked_bindings"]
    )
    if unbacked_bindings is None:
        raise AssertionError("expected: unbacked_bindings is not None")
    if len(unbacked_bindings) != 1:
        raise AssertionError(unbacked_bindings)
    unbacked_offset_sym, _ = next(iter(unbacked_bindings.items()))

    # before accessing size, stride, and offset we need to realize.
    x.realize()
    new_size = x.get_size()
    new_stride = x.get_stride()
    new_storage_offset = _dynamic_view_storage_offset(
        x, dim, idx, unbacked_offset_sym, clamp=False
    )

    del new_size[dim]
    del new_stride[dim]
    return as_strided(
        x,
        new_size,
        new_stride,
        new_storage_offset,
        storage_offset_relative_to_input_storage=False,
    )


@register_lowering(aten.split, type_promotion_kind=None)
def split(x, sizes, dim=0):
    dim = _validate_dim(x, dim, 0)
    sizes_ = sizes

    # If sizes is an integer (or a SymInt), we turn it into a list of sizes
    # by computing what the actual size of each chunk should be.
    if not isinstance(sizes, (list, tuple)):
        sizevars = V.graph.sizevars
        if sizevars.statically_known_lt(sizes, 0):
            raise RuntimeError(
                f"split expects split_size be non-negative, but got split_size={sizes}"
            )

        x_size = x.get_size()[dim]
        if sizevars.statically_known_equals(x_size, 0):
            return [slice_(x, dim, 0, 0, clamp=False)]

        if sizevars.statically_known_equals(sizes, 0):
            raise RuntimeError(
                "split_size can only be 0 if dimension size is 0, "
                f"but got dimension size of {x_size}"
            )

        chunks = sizevars.guard_int(FloorDiv(x_size + sizes - 1, sizes))
        sizes_ = [sizes] * chunks
        # The last chunk might have a smaller size than the rest.
        sizes_[-1] = x_size - (chunks - 1) * sizes

    # From this point, we assume that the sum of the sizes of all chunks
    # equals the size of the base tensor.
    result = []
    start = 0
    for size in sizes_:
        end = start + size
        # No need for clamping here, since we compute the exact
        # start and end values.
        result.append(slice_(x, dim, start, end, clamp=False))
        start = end
    return result


@register_lowering(aten.split_with_sizes, type_promotion_kind=None)
def split_with_sizes(x, sizes, dim=0):
    return split(x, sizes, dim)


@register_lowering(aten.unbind, type_promotion_kind=None)
def unbind(x, dim=0):
    dim = _validate_dim(x, dim, 0)
    x_size = V.graph.sizevars.guard_int(x.get_size()[dim])
    result = [select(x, dim, i) for i in range(x_size)]
    return result


@register_lowering(aten.unfold, type_promotion_kind=None)
def unfold(x, dimension, size, step):
    sizes = x.get_size()
    ndim = len(sizes)
    dim = canonicalize_dim(ndim, dimension)

    if ndim == 0:
        return slice_(unsqueeze(x, 0), end=size, clamp=False)

    dim_size = sizes[dim]
    sizevars = V.graph.sizevars
    sizevars.check_leq(size, dim_size)
    sizevars.check_lt(0, step)  # type: ignore[arg-type]

    new_dim_size = FloorDiv(dim_size - size, step) + 1
    if sizevars.guarding_hint_or_throw(dim_size) > 0:
        x.mark_reuse(
            sizevars.guarding_hint_or_throw(CeilDiv(new_dim_size * size, dim_size))
        )

    out_size = [*sizes[:dim], new_dim_size, *sizes[dim + 1 :], size]

    def reindexer(idx):
        dim_idx = idx[-1] + idx[dim] * step
        return (*idx[:dim], dim_idx, *idx[dim + 1 : -1])

    return TensorBox(ir.GenericView.create(x, out_size, reindexer))


@register_lowering(aten.unsqueeze, type_promotion_kind=None)
def unsqueeze(x, dim):
    dim = _validate_dim(x, dim, 1)
    new_shape = list(x.get_size())
    new_shape.insert(dim, sympy.S.One)
    return view(x, new_shape)


@register_lowering(aten.unsqueeze_, type_promotion_kind=None)
def unsqueeze_(x, dim):
    val = unsqueeze(x, dim)
    if not (isinstance(x, TensorBox)):
        raise AssertionError("expected: isinstance(x, TensorBox)")
    if not (isinstance(val, TensorBox)):
        raise AssertionError("expected: isinstance(val, TensorBox)")
    x.data = val.data
    return x


def _validate_dim(x, dim, offset=0):
    dim = V.graph.sizevars.shape_env.evaluate_expr(sympy.sympify(dim))
    ndim = len(x.get_size())
    if dim < 0:
        dim += ndim + offset
    if not (0 <= dim < ndim + offset):
        raise AssertionError("expected: 0 <= dim < ndim + offset")
    return dim


@register_lowering(aten.glu)
def glu(x, dim=-1):
    dim = _validate_dim(x, dim, 0)
    # TODO: don't guard on static shape here
    new_len = V.graph.sizevars.guard_int(x.get_size()[dim]) // 2
    # no need to clamp, index is int based on input size
    a = slice_(x, dim, 0, new_len, clamp=False)
    b = slice_(x, dim, new_len, new_len * 2, clamp=False)
    if is_strict_cuda_triton(x.get_device()):
        dtype = get_computation_dtype(x.get_dtype())
        a, b = to_dtype(a, dtype), to_dtype(b, dtype)
        return to_dtype(mul(a, sigmoid(b)), x.get_dtype())
    return mul(a, sigmoid(b))


def fallback_handler(kernel, add_to_fallback_set=True):
    if add_to_fallback_set:
        fallbacks.add(kernel)

    def handler(*args, **kwargs):
        def wrap_tensors(x):
            return x.wrap_for_lowering() if isinstance(x, ir.IRNode) else x

        out = ir.FallbackKernel.create(kernel, *args, **kwargs)
        # The reinplace pass replaces the out-of-place overload with its
        # in-place equivalent, which returns () but retains the original
        # operator.getitem users. Return the mutated input list to preserve
        # the expected outputs for these reinplaced foreach ops.
        if kernel in inplace_foreach_ops:
            return list(args[0])
        return pytree.tree_map(wrap_tensors, out)

    # This lets us detect that a lowering is a fallback handler.
    handler._is_fallback_handler = True  # type: ignore[attr-defined]

    return handler


@functools.cache
def _warn_complex_not_supported():
    warnings.warn(
        "Torchinductor does not support code generation for complex operators. Performance may be worse than eager."
    )


# There are some types (CPU) which we accept as input but not as
# output.
def unsupported_input_tensor(t: torch.Tensor, node=None):
    "Do not support reading or writing to this tensor"
    if t.is_complex():
        # Complex views are supported with IR ComplexView
        _warn_complex_not_supported()
        return True

    if t.is_meta:
        return True

    if t.is_sparse:
        return True

    if not is_triton_fp8_dtype_supported(t.dtype, t.device):
        from .codegen.triton_utils import (
            use_uint8_triton_storage_for_cuda_float8_e4m3fn,
        )

        if not use_uint8_triton_storage_for_cuda_float8_e4m3fn(
            t.dtype, device=t.device
        ):
            return True

        # uint8 storage reinterprets fp8 bytes: allow bitcast, views, memory
        # movement, and dequant (convert out of fp8)
        if not node:
            return True
        return not (
            isinstance(node.target, torch._ops.OpOverload)
            and node.target
            in (
                aten.view.dtype,
                aten.cat.default,
                aten.clone.default,
                aten._scaled_mm.default,
                aten._scaled_mm_v2.default,
                aten._scaled_grouped_mm_v2.default,
                prims.convert_element_type.default,
            )
            or (isinstance(node.target, torch._ops.OpOverload) and is_view(node.target))
        )

    if t.dtype == torch.float8_e8m0fnu:
        if not node:
            return True

        # Allow bitcasts, views, memory movement, and supported conversions,
        # but not arithmetic.
        # TODO: delete once triton adds native support
        if not isinstance(node.target, torch._ops.OpOverload):
            return True
        if node.target in (
            aten.view.dtype,
            aten.cat.default,
            aten.clone.default,
            aten._scaled_mm.default,
            aten._scaled_mm_v2.default,
            # MXFP8 grouped GEMM: the e8m0 scales are consumed by the kernel,
            # never read arithmetically by generated Triton.
            aten._scaled_grouped_mm_v2.default,
        ) or is_view(node.target):
            return False
        if node.target == torch.ops.prims.convert_element_type.default:
            return not (
                len(node.args) >= 2 and node.args[1] in _FLOAT8_E8M0FNU_TO_FLOAT_DTYPES
            )
        return True

    return False


def unsupported_output_tensor(t: torch.Tensor, node=None):
    "Do not support writing tensor but can read from it"
    supported_complex_views = (
        aten.view.dtype,
        torch.ops.prims.convert_element_type.default,
    )
    if node is not None and node.target in supported_complex_views and t.is_complex():
        return False
    if unsupported_input_tensor(t, node):
        return True
    if not is_triton_fp8_dtype_supported(t.dtype, t.device):
        return True
    return t.is_cpu and config.disable_cpp_codegen


def fallback_node_due_to_unsupported_type(node: torch.fx.Node, allow_cpu_inputs=True):
    r"""Identify input and output types that require native execution."""
    # These wrappers must be decomposed regardless of tensor type. The resulting
    # operators are checked independently for unsupported types during lowering.
    if node.target in (
        torch.ops.higher_order.auto_functionalized,
        torch.ops.higher_order.auto_functionalized_v2,
    ) or is_user_kernel_functional_hop(node.target):
        return False

    # Custom fallback lowering
    if node.target is aten.view_as_complex.default:
        return False

    if node.target == prims.convert_element_type.default:
        value = node.meta.get("val")
        input = node.args[0]
        source = input.meta.get("val") if isinstance(input, torch.fx.Node) else None
        if (
            isinstance(value, torch.Tensor)
            and value.dtype != torch.bcomplex32
            and not (
                isinstance(source, torch.Tensor) and source.dtype == torch.bcomplex32
            )
            and is_strict_cuda_triton(value.device)
        ):
            return False

    if node.target in (
        aten.mv.default,
        aten.clone.default,
        aten.full.default,
        aten.complex.default,
        aten.lerp.Scalar,
        aten.lerp.Tensor,
        aten.addcdiv.default,
        aten.addr.default,
        inductor_prims.masked_sum,
        inductor_prims.force_stride_order,
    ) or (node.target == aten.add.Tensor and node.meta.get("is_gradient_acc", False)):
        value = node.meta.get("val")
        if (
            isinstance(value, torch.Tensor)
            and (
                value.dtype in (torch.complex64, torch.complex128)
                or (
                    node.target
                    in (
                        inductor_prims.masked_sum,
                        inductor_prims.force_stride_order,
                        aten.clone.default,
                        aten.full.default,
                        aten.complex.default,
                        aten.lerp.Scalar,
                        aten.lerp.Tensor,
                        aten.add.Tensor,
                    )
                    and value.dtype == torch.complex32
                )
            )
            and is_strict_cuda_triton(value.device)
        ):
            return False

    if node.target in (aten.mul.Tensor, aten.mul.Scalar):
        value = node.meta.get("val")
        if (
            isinstance(value, torch.Tensor)
            and value.dtype in (torch.complex64, torch.complex128)
            and is_strict_cuda_triton(value.device)
            and any(isinstance(arg, (int, float, complex)) for arg in node.args)
        ):
            return False

    if node.target in (aten.where.self, prims.where.default):
        value = node.meta.get("val")
        if (
            isinstance(value, torch.Tensor)
            and value.dtype in (torch.complex32, torch.complex64, torch.complex128)
            and is_strict_cuda_triton(value.device)
        ):
            return False

    if node.target == inductor_prims.cuda_pointwise_iteration:
        values = [
            arg.meta.get("val") for arg in cast(list[torch.fx.Node], node.args[0])
        ]
        if values and all(
            isinstance(value, torch.Tensor)
            and value.dtype
            in (torch.float64, torch.complex32, torch.complex64, torch.complex128)
            and is_strict_cuda_triton(value.device)
            for value in values
        ):
            return False

    if node.op == "placeholder":
        return False

    # We should be able to remove this special case once `disable_cpp_codegen` is killed.
    if node.target is aten.lift_fresh_copy.default:
        return False

    def check_skip_condition(inp_out_node, is_output):
        if not isinstance(inp_out_node, torch.fx.Node):
            return False

        if "val" not in inp_out_node.meta:
            return False

        for meta in pytree.tree_leaves(inp_out_node.meta["val"]):
            if not torch._subclasses.fake_tensor.is_fake_tensor(meta):
                continue

            if is_output:
                if unsupported_output_tensor(meta, node):
                    return True
            else:
                if unsupported_input_tensor(meta, node):
                    return True

        return False

    # only skip codegen if there is a cpu output, not input
    for arg in pytree.arg_tree_leaves(*node.args, **node.kwargs):
        if check_skip_condition(arg, is_output=False):
            return True

    return check_skip_condition(node, is_output=True)


def make_fallback(
    op,
    layout_constraint=None,
    warn=True,
    override_decomp=False,
    get_decomp_fn=None,
):
    check_decomps = get_decomp_fn() if get_decomp_fn is not None else decompositions
    if op in check_decomps and not override_decomp:
        raise AssertionError(f"both a fallback and a decomp for same op: {op}")
    if (
        warn
        and bool(os.getenv("CI"))
        and get_decompositions([op])
        # if fallback_random, we allow not decomposing random
        and not (
            config.fallback_random
            and op in torch._decomp.decompositions_for_rng.extra_random_decomps
        )
        and not override_decomp
    ):
        # Note: 'warn' is holdover from when this was a warning, but for ops that previously
        # set warn=False we do not want a CI error.
        # Ignore the 'suppress errors' configs in CI, as this particular warning happens on startup anyway and is not
        # likely to be triggered preferentially on one CI config over another.
        if torch._dynamo.config.suppress_errors:
            torch._dynamo.config.suppress_errors = False
            log.warning(
                "A make_fallback error occurred in suppress_errors config,"
                " and suppress_errors is being disabled to surface it."
            )
        raise AssertionError(
            f"make_fallback({op}): a decomposition exists, we should switch to it."
            " To fix this error, either add a decomposition to core_aten_decompositions (preferred)"
            " or inductor_decompositions, and delete the corresponding `make_fallback` line."
            " Get help from the inductor team if unsure, don't pick arbitrarily to unblock yourself.",
        )

    def register_fallback(op_overload):
        add_needs_realized_inputs(op_overload)
        if layout_constraint is not None:
            add_layout_constraint(op_overload, layout_constraint)
        return register_lowering(op_overload, type_promotion_kind=None)(
            fallback_handler(op_overload)
        )

    if isinstance(op, torch._ops.OpOverloadPacket):
        for op_overload in op.op_overloads():
            register_fallback(op_overload)
    elif isinstance(op, (torch._ops.OpOverload, torch._ops.HigherOrderOperator)):
        register_fallback(op)
    else:
        raise RuntimeError(f"Unsupported fallback {op} with type {type(op)}")


def philox_rand_offset(shape):
    """
    TorchInductor offset calculation differs from PyTorch eager offset
    calculation for random ops (tl.rand vs torch.rand). In future, we should
    strive for same impl for tl.rand and torch.rand.
    """
    numel = 1
    for s in shape:
        numel = numel * s
    return tensor(numel, dtype=torch.int64)


@register_lowering(torch.ops.rngprims.philox_rand, type_promotion_kind=None)
def philox_rand(size, seed, offset, stride, device, dtype):
    # stride arg is optional and will be used in future for distributed random
    # ops. Currently, its unused.
    random_pos = ir.FixedLayout(
        device,
        dtype,
        size,
        ir.FlexibleLayout.contiguous_strides(size),
    ).make_indexer()
    seed_loader = seed.make_loader()
    offset_loader = offset.make_loader()

    def inner_fn(index):
        # Both seed and offset in the philox_rand op are tensors.
        # torch seed and offsets are of type int64, but tl.rand accepts int32
        seed_index_expr = ops.to_dtype(seed_loader([]), torch.int32)
        offset_index_expr = ops.to_dtype(offset_loader([]), torch.int32)
        # Get the offset'd position
        rand_index_expr = ops.add(
            ops.index_expr(random_pos(index), torch.int32), offset_index_expr
        )
        result = ops.rand(
            seed_index_expr,
            rand_index_expr,
        )
        return ops.to_dtype(result, dtype)

    random_values_node = Pointwise.create(
        device=device,
        dtype=dtype,
        inner_fn=inner_fn,
        ranges=list(size),
    )

    offset_node = philox_rand_offset(size)
    return random_values_node, offset_node


@register_lowering(aten.native_dropout, type_promotion_kind=None)
def native_dropout(x, p, train):
    if config.fallback_random:
        return pytree.tree_map(
            TensorBox.create,
            ir.FallbackKernel.create(aten.native_dropout.default, x, p, train),
        )
    else:
        raise AssertionError("should be handled in replace_random.py")


@register_lowering(aten.bernoulli_, type_promotion_kind=None)
def bernoulli_(x, *args):
    if not (config.fallback_random or x.get_device() == torch.device("cpu")):
        raise AssertionError(
            "this should be handled in decomps unless config.fallback_random or the device is CPU"
        )
    x.realize()
    op_overload = (
        aten.bernoulli_.float
        if len(args) == 0 or isinstance(args[0], float)
        else aten.bernoulli_.Tensor
    )
    ir.InplaceBernoulliFallback(op_overload, x, *args)
    return x


@register_lowering(aten.bernoulli.p, type_promotion_kind=None)
def bernoulli_p(x, *args):
    if not (config.fallback_random or x.get_device() == torch.device("cpu")):
        raise AssertionError(
            "this should be handled in decomps unless config.fallback_random or the device is CPU"
        )
    return bernoulli_(clone(x), *args)


# This shouldn't be called in general
@register_lowering(aten._foobar)
def _foobar(_):
    raise AssertionError


@functools.lru_cache(1)
def _warn_triton_random(salt):
    log.info("using triton random, expect difference from eager")


def warn_triton_random():
    # only warn once per graph
    _warn_triton_random(V.graph.creation_time)


fallback_rand_default = fallback_handler(aten.rand.default)
fallback_rand_generator = fallback_handler(aten.rand.generator)
fallback_randn_default = fallback_handler(aten.randn.default)
fallback_randn_generator = fallback_handler(aten.randn.generator)
make_fallback(aten.randint)
make_fallback(aten.rand_like, override_decomp=True)
make_fallback(aten.randn_like, override_decomp=True)
make_fallback(aten.randint_like, override_decomp=True)
make_fallback(aten.normal, override_decomp=True)
make_fallback(aten.rrelu_with_noise_functional)

# TODO: mlazos reevaluate if we want to codegen something different
make_fallback(torch.ops.streams.record_event.default)
make_fallback(torch.ops.streams.wait_event.default)
make_fallback(torch.ops.streams.synchronize_event.default)
make_fallback(torch.ops.streams.synchronize_device.default)
make_fallback(torch.ops.streams.synchronize_stream.default)
make_fallback(torch.ops.streams.wait_stream.default)


@register_lowering(aten.rand)
def rand(*args, **kwargs):
    if kwargs.get("generator") is not None:
        return fallback_rand_generator(*args, **kwargs)
    elif config.fallback_random or kwargs.get("pin_memory"):
        kwargs.pop("generator", None)
        return fallback_rand_default(*args, **kwargs)
    raise AssertionError("should have been handled in replace_random.py")


@register_lowering(aten.randn)
def randn(*args, **kwargs):
    if kwargs.get("generator") is not None:
        return fallback_randn_generator(*args, **kwargs)
    elif config.fallback_random or kwargs.get("pin_memory"):
        kwargs.pop("generator", None)
        return fallback_randn_default(*args, **kwargs)
    raise AssertionError("should have been handled in replace_random.py")


@register_lowering(inductor_prims.force_stride_order, type_promotion_kind=None)
def inductor_force_stride_order(input_tensor, stride):
    stride_order = ir.get_stride_order(stride, V.graph.sizevars.shape_env)
    if input_tensor.get_dtype().is_complex and is_strict_cuda_triton(
        input_tensor.get_device()
    ):
        real, imag = complex_components(input_tensor)
        parts = cat((unsqueeze(real, -1), unsqueeze(imag, -1)), -1)
        parts = ir.ExternKernel.require_stride_order(
            parts, [*[s + 1 for s in stride_order], 0]
        )
        return TensorBox.create(
            ir.ComplexView.create(aten.view_as_complex.default, parts)
        )
    return ir.ExternKernel.require_stride_order(input_tensor, stride_order)


@register_lowering(inductor_prims.seed, type_promotion_kind=None)
def inductor_seed(device: torch.device):
    raise AssertionError("should be handled in fuse_seed_creation_pass()")


@register_lowering(inductor_prims.seeds, type_promotion_kind=None)
def inductor_seeds(count, device):
    warn_triton_random()
    return TensorBox.create(ir.RandomSeeds(count, decode_device(device)))


@register_lowering(inductor_prims.lookup_seed, type_promotion_kind=None)
def inductor_lookup_seed(seeds, index):
    def inner_fn(_):
        return ops.load_seed(seeds.get_name(), index)

    return Pointwise.create(
        device=seeds.get_device(),
        dtype=seeds.get_dtype(),
        inner_fn=inner_fn,
        ranges=[],
    )


def get_threads_per_round(device: torch.device):
    if not isinstance(device, torch.device):
        device = torch.device(device)

    if device.type == "cuda":
        idx = device.index
        if idx is None:
            idx = torch.cuda.current_device()

        prop = torch.cuda.get_device_properties(idx)
        threads_per_round = (
            prop.multi_processor_count * prop.max_threads_per_multi_processor
        )
    else:
        _CPU_GRAIN_SIZE = 32768
        threads_per_round = _CPU_GRAIN_SIZE

    return threads_per_round


@register_lowering(inductor_prims.random, type_promotion_kind=None)
def inductor_random(
    size: list[int],
    seed: TensorBox,
    mode: str,
    *,
    offset: int = 0,
    align_dtype: torch.dtype = torch.float32,
):
    if config.fallback_random:
        raise AssertionError("expected: not config.fallback_random")
    if mode not in ("rand", "randn"):
        raise AssertionError('expected: mode in ("rand", "randn")')
    size = [*size]
    dtype = torch.float32
    device = seed.get_device_or_error()
    random_pos = ir.FixedLayout(
        device, dtype, size, ir.FlexibleLayout.contiguous_strides(size), offset=offset
    ).make_indexer()
    seed_loader = seed.make_loader()

    if config.align_random_eager and device.type == "cuda" and mode == "rand":
        threads_per_round = get_threads_per_round(device)

        vec = inductor_prims.rand_eager_vec(align_dtype)

        def inner_fn(index):
            rng_seed = seed_loader([0])
            base_offset = seed_loader([1])
            return ops.rand_eager(
                rng_seed,
                base_offset,
                threads_per_round,
                ops.index_expr(random_pos(index), torch.int32),
                vec=int(vec),
            )
    else:

        def inner_fn(index):
            return getattr(ops, mode)(
                seed_loader([]),
                ops.index_expr(random_pos(index), torch.int32),
            )

    result = Pointwise.create(
        device=device,
        dtype=dtype,
        inner_fn=inner_fn,
        ranges=[*size],
    )
    result.realize()
    return result


make_fallback(inductor_prims.rand_eager_offset)
make_fallback(inductor_prims.rand_eager_offsets)
fallback_masked_sum = fallback_handler(inductor_prims.masked_sum)


@register_lowering(inductor_prims.masked_sum, type_promotion_kind=None)
def masked_sum(input, mask):
    if is_strict_cuda_triton(input.get_device()) and (
        is_float_dtype(input.get_dtype())
        or input.get_dtype() in (torch.complex32, torch.complex64, torch.complex128)
    ):
        from .kernel.cuda_masked_sum import cuda_masked_sum

        return cuda_masked_sum(input, mask)
    return fallback_masked_sum(input, mask)


make_fallback(torch.ops.prims._assert_nonnegative.default)


@register_lowering(inductor_prims.randint, type_promotion_kind=None)
def inductor_randint(
    low: int, high: int, size: list[int], seed: TensorBox, *, offset: int = 0
):
    if config.fallback_random:
        raise AssertionError("expected: not config.fallback_random")
    size = [*size]
    dtype = torch.int64
    device = seed.get_device_or_error()
    random_pos = ir.FixedLayout(
        device, dtype, size, ir.FlexibleLayout.contiguous_strides(size), offset=offset
    ).make_indexer()
    seed_loader = seed.make_loader()

    def inner_fn(index):
        return ops.randint64(
            seed_loader([]),
            ops.index_expr(random_pos(index), torch.int32),
            ops.value_expr(low, torch.int64),
            ops.value_expr(high, torch.int64),
        )

    return Pointwise.create(
        device=device,
        dtype=dtype,
        inner_fn=inner_fn,
        ranges=[*size],
    )


def _boundaries_helper(tb: TensorBox) -> tuple[str, sympy.Expr, sympy.Expr, sympy.Expr]:
    size = tb.get_size()
    stride = tb.get_stride()
    return (
        tb.get_name(),
        size[-1],
        tb.get_layout().storage_size(),
        stride[-1],
    )


def _realize_bucketize_lookup_tensor(tb: TensorBox) -> TensorBox:
    # ops.bucketize needs a named strided tensor.  realize_input() also replays
    # affine views over newly-realized inputs as ReinterpretViews when possible.
    return TensorBox(ir.ExternKernel.realize_input(tb))


def _sorter_helper(tb: TensorBox) -> tuple[str, sympy.Expr]:
    return tb.get_name(), tb.get_stride()[-1]


def _bucketize_indices(
    tb: TensorBox, index: Sequence[sympy.Expr], index_dtype: torch.dtype
) -> Any:
    strides = tb.get_stride()
    flattened_index = tb.get_layout().offset + sum(
        (s * i for s, i in zip(strides[:-1], index[:-1])), sympy.S.Zero
    )
    if not index and isinstance(flattened_index, sympy.Integer):
        return int(flattened_index)
    return ops.index_expr(flattened_index, index_dtype)


@register_lowering(aten.searchsorted.Tensor, type_promotion_kind=None)
def searchsorted(
    sorted_sequence: TensorBox,
    self: TensorBox,
    *,
    out_int32: bool = False,
    right: bool = False,
    side: str | None = None,
    sorter: TensorBox | None = None,
) -> TensorBox:
    validate_bucketize = lambda tb: V.graph.has_feature(  # noqa: E731
        tb, BackendFeature.BUCKETIZE
    )
    if (
        not validate_bucketize(sorted_sequence)
        or not validate_bucketize(self)
        or (sorter is not None and not validate_bucketize(sorter))
    ):
        return fallback_handler(aten.searchsorted.Tensor, add_to_fallback_set=False)(
            sorted_sequence,
            self,
            out_int32=out_int32,
            right=right,
            side=side,
            sorter=sorter,
        )

    # If side is present, override the value of right if needed.  This assumes that
    # validation of the two options being non-contradictory is already done by the
    # searchsorted meta-function.
    if side is not None and side == "right":
        right = True

    index_dtype = torch.int32 if out_int32 else torch.int64
    values_loader = self.make_loader()

    # The entire sorted_sequence tensor needs to be used by ops.bucketize, so we
    # need a named strided tensor for codegen below.
    sorted_sequence = _realize_bucketize_lookup_tensor(sorted_sequence)

    if sorter is not None:
        sorter = _realize_bucketize_lookup_tensor(sorter)

    if len(sorted_sequence.get_size()) == 1:

        def inner_fn(idx):
            val = values_loader(idx)
            return ops.bucketize(
                val,
                _boundaries_helper(sorted_sequence),
                _bucketize_indices(sorted_sequence, (), index_dtype),
                index_dtype,
                right,
                sorter=None if sorter is None else _sorter_helper(sorter),
                sorter_indices=(
                    None
                    if sorter is None
                    else _bucketize_indices(sorter, (), index_dtype)
                ),
            )

    else:

        def inner_fn(idx):
            val = values_loader(idx)

            # Get index to the beginning of the sorted sequence within a flattened
            # version of the array.
            def get_flattened_index(tb: TensorBox):
                return _bucketize_indices(tb, idx, index_dtype)

            return ops.bucketize(
                val,
                _boundaries_helper(sorted_sequence),
                get_flattened_index(sorted_sequence),
                index_dtype,
                right,
                sorter=None if sorter is None else _sorter_helper(sorter),
                sorter_indices=None if sorter is None else get_flattened_index(sorter),
            )

    device = self.get_device()
    result = Pointwise.create(
        device=device,
        dtype=index_dtype,
        inner_fn=inner_fn,
        ranges=self.shape,
    )
    # see [NOTE: inductor bucketize realize]
    result.realize()

    return result


@register_lowering(
    aten.bucketize.Tensor, type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.NO_OPMATH
)
def bucketize(
    input: TensorBox,
    boundaries: TensorBox,
    *,
    out_int32: bool = False,
    right: bool = False,
):
    if len(boundaries.get_size()) != 1:
        raise AssertionError("expected: len(boundaries.get_size()) == 1")

    if not (
        V.graph.has_feature(input, BackendFeature.BUCKETIZE)
        and V.graph.has_feature(boundaries, BackendFeature.BUCKETIZE)
    ):
        return fallback_handler(aten.bucketize.Tensor, add_to_fallback_set=False)(
            input, boundaries, out_int32=out_int32, right=right
        )

    # The entire boundaries tensor needs to be used by ops.bucketize, so we
    # need a named strided tensor for codegen below.
    boundaries = _realize_bucketize_lookup_tensor(boundaries)
    device = input.get_device()
    input_loader = input.make_loader()

    index_dtype = torch.int32 if out_int32 else torch.int64

    def inner_fn(index):
        val = input_loader(index)
        indices = ops.bucketize(
            val,
            _boundaries_helper(boundaries),
            _bucketize_indices(boundaries, (), index_dtype),
            index_dtype,
            right,
        )

        return indices

    result = Pointwise.create(
        device=device,
        dtype=index_dtype,
        inner_fn=inner_fn,
        ranges=input.get_size(),
    )

    # [NOTE: inductor bucketize realize]
    # bucketize_binary_search is relatively expensive, so we don't want to re-compute
    # it unnecessarily. If we run bucketize() and then broadcast the result, we don't
    # want this to be fused into a large number of duplicate bucketize() computations
    # for each of the elements in the result.
    #
    # If no broadcasting occurs, fusions can still occur in scheduler.py
    result.realize()

    return result


def _is_tensor_irnode(x):
    return isinstance(x, ir.IRNode) and not isinstance(
        x, (ir.NonTensorObj, ir.OpaqueMultiOutput)
    )


def require_dense(_, *args, **kwargs):
    args, kwargs = pytree.tree_map_only(
        _is_tensor_irnode, ir.ExternKernel.require_stride1, (args, kwargs)
    )
    return args, kwargs


def require_contiguous(_, *args, **kwargs):
    args, kwargs = pytree.tree_map_only(
        _is_tensor_irnode,
        ir.ExternKernel.require_contiguous,
        (args, kwargs),
    )
    return args, kwargs


def require_contiguous_adaptive_max_pool3d_indices(_, *args, **kwargs):
    # Native adaptive max-pool 3D backward reads indices as packed memory.
    args = list(args)
    if len(args) >= 3:
        args[2] = ir.ExternKernel.require_contiguous(args[2])
    else:
        kwargs["indices"] = ir.ExternKernel.require_contiguous(kwargs["indices"])
    return args, kwargs


def require_contiguous_strides(_, *args, **kwargs):
    # TODO: combine this with require_contiguous after
    # https://github.com/pytorch/pytorch/pull/148235 lands.
    args, kwargs = pytree.tree_map_only(
        _is_tensor_irnode,
        ir.ExternKernel.require_contiguous_strides,
        (args, kwargs),
    )
    return args, kwargs


def require_channels_last(_, *args, **kwargs):
    args, kwargs = pytree.tree_map_only(
        _is_tensor_irnode,
        ir.ExternKernel.require_channels_last,
        (args, kwargs),
    )
    return args, kwargs


def constrain_to_fake_tensor(arg, fake_arg):
    if fake_arg is None:
        return arg
    if isinstance(fake_arg, FakeScriptObject) or is_custom_class_obj(fake_arg):
        return arg
    if isinstance(arg, ir.IRNode):
        return ir.ExternKernel.require_exact_strides(arg, fake_arg.stride())
    if isinstance(arg, dict):
        return {key: constrain_to_fake_tensor(arg[key], fake_arg[key]) for key in arg}
    elif isinstance(arg, (tuple, list)):
        return type(arg)(
            constrain_to_fake_tensor(a, f_a) for (a, f_a) in zip(arg, fake_arg)
        )
    return arg


# Note [Constrain shared storage inputs first]
# require_strides copies an unrealized StorageBox (copy_input), except a 0/1-element
# tensor under a stride order, so an op that reads one pointwise result through
# several arguments, e.g. op(z, z) or op(z, z.T), materializes it once per argument.
# The constraint helpers therefore first realize and constrain an argument that is a
# storage TensorBox when more than one tensor argument reads its storage: they then
# share its buffer, and views of it are constrained against its final layout instead
# of freezing a FlexibleLayout to the default one (convert_to_reinterpret_view).
# Storage reached only through views, as in op(z.T, z.T), keeps one copy per argument.
# The constrain callback gets the realized TensorBox and its fake tensor; the
# per-argument pass applies it again, so it must be idempotent. Storage that the op
# writes through any argument is left to the per-argument constraints, so this pass
# never makes a written argument share a buffer with another argument. A storage it
# realizes stays realized for later ops, which then share it as on any realized
# input, so a graph pass must not leave an op writing a storage that it also reads
# through another argument, or a receive writing a storage, where eager had a separate
# copy. remove_noop_ops, joint_graph.remove_no_ops and the split/cat lowering patterns
# in post_grad.py check this with _aliased_by_writing_op.
def _constrain_shared_storage_inputs_first(
    fx_node, args, kwargs, fake_args, fake_kwargs, constrain
):
    def storage_ids(tree):
        ids = []
        for x in pytree.tree_leaves(tree):
            while isinstance(x, (TensorBox, ir.BaseView)):
                x = x.data
            if isinstance(x, ir.StorageBox):
                ids.append(id(x))
        return ids

    leaves = pytree.tree_leaves((args, kwargs))
    counts = Counter(storage_ids(leaves))
    shared = OrderedSet(
        id(x.data)
        for x in leaves
        if isinstance(x, TensorBox)
        and isinstance(x.data, ir.StorageBox)
        and counts[id(x.data)] > 1
    )
    if shared:
        written = _written_args(fx_node, args, kwargs, fake_kwargs)
        shared -= OrderedSet(storage_ids(written))
    if not shared:
        return args, kwargs

    def visit(arg, fake_arg):
        if (
            isinstance(arg, TensorBox)
            and id(arg.data) in shared
            and isinstance(fake_arg, torch.Tensor)
        ):
            arg.realize()
            return constrain(arg, fake_arg)
        if isinstance(arg, dict) and isinstance(fake_arg, dict):
            return {k: visit(v, fake_arg[k]) for k, v in arg.items()}
        if isinstance(arg, (tuple, list)) and isinstance(fake_arg, (tuple, list)):
            return type(arg)(visit(a, f_a) for a, f_a in zip(arg, fake_arg))
        return arg

    return visit(args, fake_args), visit(kwargs, fake_kwargs)


def _written_args(fx_node, args, kwargs, fake_kwargs):
    """The arguments that fx_node's op writes; all of them for an unknown op."""
    target = fx_node.target
    if (info := get_user_kernel_hop_info(target, "mutation")) is not None:
        names = info.get_mutated_tensors(kwargs, fake_kwargs["kwargs"])
        return [kwargs["kwargs"][name] for name in names]
    if isinstance(target, torch._ops.OpOverload):
        # A collective's lowering can write tensors that its schema does not mark,
        # like the irecv tensors of batch_p2p_ops (_c10d_functional_autograd too).
        if in_namespace(target, "_c10d_functional"):
            return [args, kwargs]
        return get_mutated_schema_args(target._schema, args, kwargs)
    return [args, kwargs]


def constrain_to_fake_tensors(args, kwargs, fake_args, fake_kwargs, *, fx_node):
    # See Note [Constrain shared storage inputs first]
    args, kwargs = _constrain_shared_storage_inputs_first(
        fx_node, args, kwargs, fake_args, fake_kwargs, constrain_to_fake_tensor
    )
    args = tuple(
        constrain_to_fake_tensor(arg, fake_arg)
        for arg, fake_arg in zip(args, fake_args)
    )
    kwargs = {k: constrain_to_fake_tensor(v, fake_kwargs[k]) for k, v in kwargs.items()}
    for arg in pytree.tree_leaves((args, kwargs)):
        if _is_tensor_irnode(arg) and is_strict_cuda_triton(arg.get_device()):
            arg.realize()
            V.graph.preserve_input_alignment(
                (arg.get_name(),),
                "strict CUDA exact-stride kernels require original input pointer alignment",
            )
    return args, kwargs


def constrain_to_fx_strides(fx_node, *args, **kwargs):
    def require_fake_stride_order(arg, fake_val):
        shape_env = V.graph.sizevars.shape_env
        stride_order = ir.get_stride_order(fake_val.stride(), shape_env)
        return ir.ExternKernel.require_stride_order(arg, stride_order)

    def apply_constraint(arg, fake_val):
        if _is_tensor_irnode(arg):
            if not isinstance(fake_val, torch.Tensor):
                return arg
            return require_fake_stride_order(arg, fake_val)
        if isinstance(arg, dict):
            if not isinstance(fake_val, dict):
                return arg
            return {key: apply_constraint(arg[key], fake_val[key]) for key in arg}
        if isinstance(arg, (tuple, list)):
            if not isinstance(fake_val, (tuple, list)):
                return arg
            return type(arg)(apply_constraint(a, f_a) for a, f_a in zip(arg, fake_val))
        return arg

    fake_args, fake_kwargs = torch.fx.map_arg(
        (fx_node.args, fx_node.kwargs), lambda n: n.meta.get("val")
    )
    # See Note [Constrain shared storage inputs first]
    args, kwargs = _constrain_shared_storage_inputs_first(
        fx_node, args, kwargs, fake_args, fake_kwargs, require_fake_stride_order
    )
    args = tuple(apply_constraint(arg, f_a) for arg, f_a in zip(args, fake_args))
    kwargs = {k: apply_constraint(v, fake_kwargs[k]) for k, v in kwargs.items()}
    return args, kwargs


def constrain_to_fx_exact_strides(fx_node, *args, **kwargs):
    fake_args, fake_kwargs = pytree.tree_map_only(
        torch.fx.Node,
        lambda node: node.meta.get("val"),
        (fx_node.args, fx_node.kwargs),
    )
    return constrain_to_fake_tensors(
        args, kwargs, fake_args, fake_kwargs, fx_node=fx_node
    )


fallback_mv = fallback_handler(aten.mv.default)
_maybe_layout_constraints[aten.mv.default] = constrain_to_fx_exact_strides


@register_lowering(aten.mv.default, type_promotion_kind=None)
def mv(input, vector):
    if is_strict_cuda_triton(input.get_device()) and input.get_dtype() in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
        torch.complex64,
        torch.complex128,
    ):
        from .kernel.cuda_native_mv import cuda_native_mv

        return cuda_native_mv(input, vector)
    return fallback_mv(input, vector)


fallback_batch_norm_update_stats = fallback_handler(
    aten.batch_norm_update_stats.default
)


@register_lowering(inductor_prims.cudnn_batch_norm_statistics, type_promotion_kind=None)
def cudnn_batch_norm_statistics(input, running_mean, running_var, momentum, eps):
    from .kernel.cuda_cudnn_batch_norm import cudnn_bn_statistics

    return cudnn_bn_statistics(input, running_mean, running_var, momentum, eps)


@register_lowering(aten.batch_norm_update_stats.default, type_promotion_kind=None)
def batch_norm_update_stats(input, running_mean, running_var, momentum):
    if (
        config.strict_reduction
        and is_strict_cuda_triton(input.get_device())
        and running_mean is None
        and running_var is None
    ):
        input_node = V.graph.current_node.args[0]
        if not isinstance(input_node, torch.fx.Node):
            raise AssertionError(f"Expected torch.fx.Node, got {type(input_node)!r}")
        value = input_node.meta["val"]
        if value.is_neg():
            input = clone(input)
            value = value.clone()
        channels_last = (
            value.is_contiguous()
            and value.stride(1) == 1
            or value.is_contiguous(memory_format=torch.channels_last)
        )
        if channels_last:
            from .kernel.cuda_batch_norm import cuda_bn_channels_last_statistics

            return cuda_bn_channels_last_statistics(input, value)
        if value.is_contiguous():
            from .kernel.cuda_batch_norm import cuda_bn_statistics

            return cuda_bn_statistics(input)
        from .kernel.cuda_native_welford import cuda_native_bn_welford

        return cuda_native_bn_welford(input, value)
    return fallback_batch_norm_update_stats(input, running_mean, running_var, momentum)


for _batch_norm_op in NATIVE_BATCH_NORM_OPS:
    if not isinstance(_batch_norm_op, torch._ops.OpOverload):
        raise AssertionError(
            f"Expected torch._ops.OpOverload, got {type(_batch_norm_op)!r}"
        )
    make_fallback(
        _batch_norm_op,
        layout_constraint=constrain_to_fx_exact_strides,
        override_decomp=True,
    )


fallback_native_batch_norm_backward = fallback_handler(
    aten.native_batch_norm_backward.default
)


@register_lowering(aten.native_batch_norm_backward.default, type_promotion_kind=None)
def native_batch_norm_backward(
    grad_out,
    input,
    weight,
    running_mean,
    running_var,
    save_mean,
    save_invstd,
    train,
    eps,
    output_mask,
):
    r"""Generate CUDA batch norm gradients with native reduction order."""
    if config.strict_reduction and is_strict_cuda_triton(input.get_device()):
        from .kernel.cuda_batch_norm import (
            cuda_bn_backward_eval_input,
            cuda_bn_backward_fused,
        )

        if not any(output_mask) and not train:
            return None, None, None
        if not train and not output_mask[1] and not output_mask[2]:
            return cuda_bn_backward_eval_input(
                grad_out, input, weight, running_var, save_invstd, eps
            )
        node = V.graph.current_node
        grad_node, input_node = node.args[:2]
        if not isinstance(grad_node, torch.fx.Node) or not isinstance(
            input_node, torch.fx.Node
        ):
            raise AssertionError(
                f"Expected non-None values, got {isinstance=}, {grad_node=}, {input_node=}, {torch=}"
            )
        value = input_node.meta["val"]
        grad_value = grad_node.meta["val"]
        input_channels_last = (
            value.is_contiguous()
            and value.stride(1) == 1
            or value.is_contiguous(memory_format=torch.channels_last)
            or value.is_contiguous(memory_format=torch.channels_last_3d)
        )
        grad_channels_last = (
            grad_value.is_contiguous()
            and grad_value.stride(1) == 1
            or grad_value.is_contiguous(memory_format=torch.channels_last)
            or grad_value.is_contiguous(memory_format=torch.channels_last_3d)
        )
        can_index = all(
            tensor.numel() < 2**31
            and sum(
                (size - 1) * stride
                for size, stride in zip(tensor.shape, tensor.stride())
            )
            < 2**31
            for tensor in (value, grad_value)
        )
        fused = bool(output_mask[0] and not input_channels_last and can_index)
        channels_last = False
        if not fused and input_channels_last and grad_channels_last and can_index:
            dtype = torch.float64 if value.dtype == torch.float64 else torch.float32
            mean_node, invstd_node = node.args[5:7]
            mean = (
                mean_node.meta["val"] if isinstance(mean_node, torch.fx.Node) else None
            )
            invstd = (
                invstd_node.meta["val"]
                if isinstance(invstd_node, torch.fx.Node)
                else None
            )
            if not train and (mean is None or mean.numel() == 0):
                running_mean_node = node.args[3]
                if not isinstance(running_mean_node, torch.fx.Node):
                    raise AssertionError(
                        f"Expected torch.fx.Node, got {type(running_mean_node)!r}"
                    )
                mean = running_mean_node.meta["val"].to(dtype)
            weight_node = node.args[2]
            weight_contiguous = weight is None or (
                isinstance(weight_node, torch.fx.Node)
                and weight_node.meta["val"].is_contiguous()
            )
            channels_last = (
                weight_contiguous
                and mean is not None
                and mean.is_contiguous()
                and (invstd is None or invstd.is_contiguous())
            )
        return cuda_bn_backward_fused(
            grad_out,
            input,
            weight,
            running_mean,
            running_var,
            save_mean,
            save_invstd,
            train,
            eps,
            output_mask,
            channels_last=channels_last,
            value=value,
            grad_value=grad_value,
            fused=fused,
        )
    return fallback_native_batch_norm_backward(
        grad_out,
        input,
        weight,
        running_mean,
        running_var,
        save_mean,
        save_invstd,
        train,
        eps,
        output_mask,
    )


fallback_batch_norm_backward = fallback_handler(aten.batch_norm_backward.default)


@register_lowering(aten.batch_norm_backward.default, type_promotion_kind=None)
def batch_norm_backward(
    grad_out,
    input,
    weight,
    running_mean,
    running_var,
    save_mean,
    save_invstd,
    train,
    eps,
    output_mask,
    reserve,
):
    if config.strict_reduction and is_strict_cuda_triton(input.get_device()):
        node = V.graph.current_node
        input_node = node.args[1]
        if not isinstance(input_node, torch.fx.Node):
            raise AssertionError(f"Expected torch.fx.Node, got {type(input_node)!r}")
        input_value = input_node.meta["val"]
        weight_value = (
            node.args[2].meta["val"]
            if isinstance(node.args[2], torch.fx.Node)
            else None
        )
        running_mean_value = (
            node.args[3].meta["val"]
            if isinstance(node.args[3], torch.fx.Node)
            else None
        )
        running_var_value = (
            node.args[4].meta["val"]
            if isinstance(node.args[4], torch.fx.Node)
            else None
        )
        backend = torch._C._select_batch_norm_backend(
            input_value,
            weight_value,
            torch.empty(1, device="cpu"),
            running_mean_value,
            running_var_value,
            True,
            eps,
        )
        if backend == torch._C._BatchNormBackend.Cudnn:
            from .kernel.cuda_cudnn_batch_norm import cudnn_bn_backward

            return cudnn_bn_backward(grad_out, input, weight, save_mean, save_invstd)
        return native_batch_norm_backward(
            grad_out,
            input,
            weight,
            running_mean,
            running_var,
            save_mean,
            save_invstd,
            train,
            eps,
            output_mask,
        )
    return fallback_batch_norm_backward(
        grad_out,
        input,
        weight,
        running_mean,
        running_var,
        save_mean,
        save_invstd,
        train,
        eps,
        output_mask,
        reserve,
    )


def constrain_to_fx_strides_if_fallback_random(fx_node, *args, **kwargs):
    if not config.fallback_random:
        return args, kwargs
    return constrain_to_fx_strides(fx_node, *args, **kwargs)


# native_dropout uses empty_like(input) internally, so bernoulli_ consumes
# RNG values in the input's stride order. Constrain input strides to match
# the FX graph (i.e. eager) so the dropout mask is identical.
add_layout_constraint(
    aten.native_dropout.default, constrain_to_fx_strides_if_fallback_random
)


def sdpa_constraint(fx_node, *args, **kwargs):
    """Apply stride constraints to SDPA inputs, ensuring dense last dimension."""

    def apply_constraint(idx, arg, fx_arg):
        if not _is_tensor_irnode(arg):
            return arg

        meta_val = fx_arg.meta["val"]
        meta_stride_expr = [
            s.node.expr if isinstance(s, torch.SymInt) else s for s in meta_val.stride()
        ]
        shape_env = V.graph.sizevars.shape_env
        stride_order = ir.get_stride_order(meta_val.stride(), shape_env)

        if stride_order and stride_order[-1] != 0:
            # contiguous stride order
            stride_order = list(reversed(range(len(arg.get_size()))))

        if (
            fx_node.target
            == aten._scaled_dot_product_efficient_attention_backward.default
            and idx in (0, 5)
            and (meta_val.is_cuda or meta_val.is_xpu)
        ):
            if len(stride_order) != 4:
                raise AssertionError("expected: len(stride_order) == 4")
            # The 0 and 5th arguments for aten._scaled_dot_product_efficient_attention_backward.default
            # are for out and gradient_out. They have to be in
            # (3, 1, 2, 0) stride order. Otherwise the kernel will crash.
            # Check https://github.com/pytorch/pytorch/issues/138772
            stride_order = (3, 1, 2, 0)

        # Cache keyed by (id(arg), arg_name, stride_order) to avoid
        # duplicate copy_input when the same tensor feeds multiple SDPA
        # positions (e.g., key=value).  Including arg_name handles
        # mutation: mark_buffer_mutated() renames the buffer in place,
        # so a mutated tensor has the same id but a different name,
        # causing a cache miss.
        cache_key = None
        if config.cache_sdpa_constraint:
            arg_name = arg.maybe_get_name()
            cache_key = (
                id(arg),
                arg_name,
                tuple(stride_order) if stride_order else None,
            )
            if cache_key in V.graph.sdpa_constraint_cache:
                return V.graph.sdpa_constraint_cache[cache_key]

        result = _apply_constraint_inner(
            idx, arg, meta_val, meta_stride_expr, stride_order
        )
        if cache_key is not None:
            V.graph.sdpa_constraint_cache[cache_key] = result
        return result

    def _apply_constraint_inner(idx, arg, meta_val, meta_stride_expr, stride_order):
        if not (meta_val.is_cuda or meta_val.is_xpu or meta_val.is_mps):
            return ir.ExternKernel.require_stride_order(arg, stride_order)

        # This is the minimum alignment required by SDPA kernels for attention_bias.
        # This value can be found in pytorch/aten/src/ATen/native/transformers/attention.cpp preprocess_mask
        ALIGNMENT = 8

        # effn_attn_fwd does requires dense last dim, not just alignment
        effn_attn_fwd_bias = (
            fx_node.target
            == torch.ops.aten._scaled_dot_product_efficient_attention.default
            and idx == 3
        )

        # SDPA kernels require 16-byte aligned data pointers, which the stride
        # checks below do not cover.
        if ir.is_unaligned(arg):
            arg = ir.ExternKernel.copy_input(arg)
            arg = ir.ExternKernel.require_stride_order(arg, stride_order)
        if not (isinstance(arg, TensorBox)):
            raise AssertionError("expected: isinstance(arg, TensorBox)")
        if len(arg.get_size()) not in (3, 4):
            return arg

        is_aligned_tensor = ir.is_aligned_realized_tensor(arg, ALIGNMENT)
        if is_aligned_tensor:
            return ir.try_match_insignificant_strides(
                ir.ExternKernel.realize_input(arg), meta_stride_expr
            )

        if (
            isinstance(arg, IRNode)
            and arg.maybe_get_stride() is not None
            and is_aligned_tensor
        ):
            return ir.try_match_insignificant_strides(
                ir.ExternKernel.realize_input(arg), meta_stride_expr
            )

        if effn_attn_fwd_bias:
            out_size = list(arg.get_size())

            expanded_dims = []
            # We require a dense last dimension, but the other strides
            # can be expanded, which results in a smaller tensor
            maybe_stride = arg.maybe_get_stride()
            for i in range(len(arg.get_size()) - 1):
                if V.graph.sizevars.statically_known_equals(meta_stride_expr[i], 0) or (
                    maybe_stride is not None
                    and V.graph.sizevars.statically_known_equals(maybe_stride[i], 0)
                ):
                    expanded_dims.append(i)

            # Now, pad strides to alignment
            out_strides = [-1] * len(out_size)
            out_strides[-1] = 1
            stride = 1
            for i in range(len(out_size) - 2, -1, -1):
                if out_strides[i + 1] != 0:
                    stride = stride * out_size[i + 1]

                # the expanded dims still need to be aligned, if they are,
                # we can make them expanded by setting the stride equal to 0
                if i in expanded_dims:
                    if V.graph.sizevars.statically_known_equals(
                        Mod(out_strides[i + 1], ALIGNMENT), 0
                    ):
                        out_strides[i] = 0
                        continue

                if not V.graph.sizevars.statically_known_equals(
                    Mod(stride, ALIGNMENT), 0
                ):
                    stride = ceildiv(stride, ALIGNMENT) * ALIGNMENT

                out_strides[i] = stride

            return ir.ExternKernel.require_exact_strides(arg, out_strides)

        if is_aligned_tensor:
            return ir.try_match_insignificant_strides(
                ir.ExternKernel.realize_input(arg), meta_stride_expr
            )

        if (
            isinstance(arg, IRNode)
            and arg.maybe_get_stride() is not None
            and is_aligned_tensor
        ):
            return ir.try_match_insignificant_strides(
                ir.ExternKernel.realize_input(arg), meta_stride_expr
            )

        def is_aligned(x):
            size = x.get_size()
            if len(size) == 0:
                return False
            return V.graph.sizevars.guard_or_false(
                sympy.Eq(Mod(size[-1], ALIGNMENT), 0)
            )

        if isinstance(arg.data, ir.BaseView):
            if not is_aligned(arg):
                if is_aligned(arg.unwrap_view()):
                    return ir.try_match_insignificant_strides(
                        ir.ExternKernel.realize_input(arg), meta_stride_expr
                    )

        return ir.ExternKernel.require_stride_order(arg, stride_order)

    args = tuple(
        apply_constraint(idx, arg, fx_arg)
        for idx, (arg, fx_arg) in enumerate(zip(args, fx_node.args))
    )
    kwargs = {k: apply_constraint(-1, v, fx_node.kwargs[k]) for k, v in kwargs.items()}
    return args, kwargs


# WIP
make_fallback(aten._adaptive_avg_pool3d)  # @isuruf
make_fallback(aten.adaptive_max_pool3d, override_decomp=True)
make_fallback(aten._scaled_dot_product_attention_math_for_mps)  # @malfet
make_fallback(aten._scaled_addmm.default, warn=False)
make_fallback(aten._scaled_addmm_.default, warn=False)
make_fallback(aten._quantize_tensor.default, warn=False)
make_fallback(aten._quantize_tensor_dual.default, warn=False)


# 1) Easy
make_fallback(aten.uniform, override_decomp=True)
make_fallback(aten.exponential.default, warn=False)  # (fails accuracy on test_torch.py)
make_fallback(aten._pdist_forward, require_contiguous)  # Has decomp. Needs benchmarks
make_fallback(aten.soft_margin_loss_backward, warn=False)  # py_impl?
make_fallback(aten._fused_rms_norm, warn=False)  # (MPS-only and faster than decomp)
if torch.xpu._is_compiled():
    make_fallback(
        aten.embedding_dense_backward, warn=False
    )  # (XPU-only and faster than decomp)

if torch.mtia._is_compiled():
    make_fallback(
        aten.native_layer_norm, warn=False
    )  # (MTIA-only and faster than decomp)

# 1.5) Easy or Impossible
make_fallback(aten._cdist_forward)  # p=2 should be feasible
make_fallback(aten._cdist_backward)
make_fallback(aten._upsample_inter_area2d.default)  # CPU only


# 3) Difficult
# Scans
# See the discussion at
# https://dev-discuss.pytorch.org/t/pytorch-sparse-gnn-compiler-rfc/1644/19
make_fallback(aten.segment_reduce.default)
make_fallback(aten._segment_reduce_backward.default)

# Histogram (need to implement Histogram IR)
make_fallback(aten.histc)
make_fallback(aten.histogram.bin_ct)
make_fallback(aten._histogramdd_bin_edges.default)
make_fallback(aten._histogramdd_from_bin_cts.default)
make_fallback(aten._histogramdd_from_bin_tensors.default)


# Need templated kernel
@register_lowering(aten.addr.default, type_promotion_kind=None)
def addr(self, vec1, vec2, *, beta=1, alpha=1):
    r"""Lower the outer product using native CUDA arithmetic in strict mode."""
    dtype = get_promoted_dtype(
        self, vec1, vec2, type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT
    )
    if dtype.is_complex and not is_strict_cuda_triton(self.get_device()):
        return fallback_handler(aten.addr.default, add_to_fallback_set=False)(
            self, vec1, vec2, beta=beta, alpha=alpha
        )
    shape = [vec1.get_size()[0], vec2.get_size()[0]]
    self = expand(to_dtype(self, dtype), shape)
    vec1 = expand(view(to_dtype(vec1, dtype), [shape[0], 1]), shape)
    vec2 = expand(view(to_dtype(vec2, dtype), [1, shape[1]]), shape)
    if dtype.is_complex:
        sr, si = complex_components(self)
        vr, vi = complex_components(vec1)
        wr, wi = complex_components(vec2)
        component_dtype = sr.get_dtype()
        alpha, beta = complex(alpha), complex(beta)

        def component(a, b, c, d, e, f, imaginary):
            ar, ai = (
                ops.constant(alpha.real, component_dtype),
                ops.constant(alpha.imag, component_dtype),
            )
            real = ops.fma(ar, c, ops.neg(ops.mul(ai, d)))
            imag = ops.fma(ar, d, ops.mul(ai, c))
            product_real = ops.fma(real, e, ops.neg(ops.mul(imag, f)))
            product_imag = ops.fma(real, f, ops.mul(imag, e))
            if beta == 0:
                return product_imag if imaginary else product_real
            br, bi = (
                ops.constant(beta.real, component_dtype),
                ops.constant(beta.imag, component_dtype),
            )
            accumulator_real = ops.fma(br, a, ops.neg(ops.mul(bi, b)))
            accumulator_imag = ops.fma(br, b, ops.mul(bi, a))
            return (
                ops.add(accumulator_imag, product_imag)
                if imaginary
                else ops.add(accumulator_real, product_real)
            )

        inputs = (sr, si, vr, vi, wr, wi)
        real = make_pointwise(
            lambda a, b, c, d, e, f: component(a, b, c, d, e, f, False)
        )(*inputs)
        imag = make_pointwise(
            lambda a, b, c, d, e, f: component(a, b, c, d, e, f, True)
        )(*inputs)
        parts = ir.ExternKernel.require_contiguous_strides(
            cat((unsqueeze(real, -1), unsqueeze(imag, -1)), -1)
        )
        return TensorBox.create(
            ir.ComplexView.create(aten.view_as_complex.default, parts)
        )
    lowp = dtype in (torch.float16, torch.bfloat16)
    compute_dtype = torch.float32 if lowp else dtype

    def round_lowp(value):
        if lowp:
            value = ops.to_dtype(value, dtype, use_compute_types=False)
            value = ops.to_dtype(value, compute_dtype)
        return value

    def inner(a, b, c):
        scale = round_lowp(
            ops.index_expr(alpha, compute_dtype)
            if isinstance(alpha, sympy.Basic)
            else ops.constant(alpha, compute_dtype)
        )
        product = round_lowp(ops.mul(scale, b))
        product = round_lowp(ops.mul(product, c))
        if beta == 0:
            return product
        scale = round_lowp(
            ops.index_expr(beta, compute_dtype)
            if isinstance(beta, sympy.Basic)
            else ops.constant(beta, compute_dtype)
        )
        result = (
            ops.fma(scale, a, product)
            if dtype.is_floating_point and not lowp
            else ops.add(round_lowp(ops.mul(scale, a)), product)
        )
        return ops.where(ops.eq(scale, ops.constant(0, compute_dtype)), product, result)

    return make_pointwise(inner, override_return_dtype=dtype)(self, vec1, vec2)


make_fallback(aten.addbmm)
make_fallback(aten._addmm_activation, warn=False)

make_fallback(aten._grouped_mm, require_dense)

# Need templated kernel. Probably impossible to write efficiently
make_fallback(aten._cudnn_rnn, require_dense)
make_fallback(aten._cudnn_rnn_backward, require_contiguous)
make_fallback(aten.miopen_rnn, require_dense)
make_fallback(aten.miopen_rnn_backward, require_contiguous)

# Haven't checked but sound difficult / impossible
make_fallback(aten._embedding_bag, require_contiguous)
make_fallback(aten._embedding_bag_forward_only, require_contiguous)
make_fallback(aten._embedding_bag_backward)
make_fallback(aten._embedding_bag_per_sample_weights_backward)
make_fallback(aten._embedding_bag_per_sample_weights_backward)
make_fallback(aten._fused_moving_avg_obs_fq_helper)
make_fallback(aten._fused_moving_avg_obs_fq_helper_functional)


# 4) Backwards (try py_impl'ing them) when fwd is written as a decomp
make_fallback(aten.max_pool3d_with_indices_backward)
make_fallback(aten._adaptive_avg_pool3d_backward)
make_fallback(aten.adaptive_max_pool2d_backward)
make_fallback(
    aten.adaptive_max_pool3d_backward,
    require_contiguous_adaptive_max_pool3d_indices,
)
make_fallback(aten.fractional_max_pool2d_backward)
make_fallback(aten.fractional_max_pool3d_backward)
make_fallback(aten.replication_pad1d_backward)
make_fallback(aten.replication_pad2d_backward)
make_fallback(aten.upsample_linear1d_backward)
make_fallback(aten.upsample_bicubic2d_backward, require_contiguous)
make_fallback(aten.upsample_trilinear3d_backward)
make_fallback(aten.grid_sampler_2d_backward)
make_fallback(aten._pdist_backward, require_contiguous)


# 5) Impossible (missing triton/CPU features)

# Sorting / Sorting-like
make_fallback(aten.nanmedian)
make_fallback(aten.multinomial.default, warn=False)
make_fallback(aten.randperm)
# see: https://github.com/pytorch/pytorch/pull/121354
make_fallback(aten.resize_)
make_fallback(aten.resize_as_)

# Linalg
make_fallback(aten._linalg_det)
make_fallback(aten.linalg_householder_product)
make_fallback(aten.linalg_inv_ex)
make_fallback(aten.linalg_ldl_factor_ex)
make_fallback(aten.linalg_ldl_solve)
make_fallback(aten.linalg_lu)
make_fallback(aten.linalg_lu_factor_ex)
make_fallback(aten.linalg_lu_solve)
make_fallback(aten.linalg_matrix_exp)
make_fallback(aten.linalg_matrix_sqrth)
make_fallback(aten.linalg_polar)
make_fallback(aten.linalg_qr)
make_fallback(aten._linalg_slogdet)
make_fallback(aten._linalg_solve_ex)
make_fallback(aten.linalg_solve_triangular)
make_fallback(aten._linalg_svd)
make_fallback(aten.lu_unpack)
make_fallback(aten.ormqr)
make_fallback(aten._linalg_check_errors)
make_fallback(aten.linalg_pinv.atol_rtol_tensor)
make_fallback(aten._linalg_eigh)
make_fallback(aten.triangular_solve)
make_fallback(aten.linalg_cholesky_ex)
make_fallback(aten.cholesky_inverse)
make_fallback(aten.cholesky_solve)
make_fallback(aten.geqrf)
make_fallback(aten._fft_r2c)  # needs complex as well

# Data dependent (are these necessary?)
make_fallback(aten.nonzero.default)
# Not data-dependent, but still using fallback
make_fallback(aten.nonzero_static.default)
# Data-dependent output size; route to ATen eager kernel (CPU/CUDA/XPU all have
# native implementations)
make_fallback(aten.bincount.default, warn=False)
make_fallback(aten._unique2.default, warn=False)
make_fallback(aten.unique_dim.default, warn=False)
make_fallback(aten.unique_consecutive.default, warn=False)
make_fallback(aten.unique_dim_consecutive.default, warn=False)

# Misc
make_fallback(aten.gcd.default, warn=False)
make_fallback(aten.split_with_sizes_copy.out, override_decomp=True)
make_fallback(aten._thnn_fused_lstm_cell, require_dense)
make_fallback(torch._prims.rng_prims.run_and_save_rng_state)
make_fallback(torch._prims.rng_prims.run_with_rng_state)
make_fallback(torch._prims.rng_prims.graphsafe_run_with_rng_state)
make_fallback(torch._prims.rng_prims.run_dtensor_rng_op)

# AMP / GradScaler ops: both the in-place (_amp_update_scale_) and functional
# (_amp_update_scale) variants need explicit fallbacks.  Inductor uses the
# functional form when the input tensor is a computed (non-leaf) value.
make_fallback(aten._amp_update_scale_.default, warn=False)
make_fallback(aten._amp_update_scale.default, warn=False)


# Implemented / Half implemented
# Scans. Implemented for CUDA, missing CPU
make_fallback(aten.masked_scatter)
make_fallback(aten.masked_scatter_backward)

# Complex number support
make_fallback(aten.view_as_complex, require_contiguous)
make_fallback(aten.angle)  # needs complex

# Needs Sparse
make_fallback(aten._sparse_coo_tensor_with_dims_and_tensors)
make_fallback(aten.to_sparse)
make_fallback(aten._to_sparse)


@register_lowering(aten._to_dense.default, type_promotion_kind=None)
def _to_dense(x, dtype=None, masked_grad=None):
    x = ir.ExternKernel.realize_input(x)
    size = x.get_size()
    device = x.get_device()
    if device is None:
        raise AssertionError("realized _to_dense input must have a device")
    output_dtype = dtype if dtype is not None else x.get_dtype()

    def unflatten_args(tensor_args, non_tensor_args):
        return [tensor_args[0], *non_tensor_args], {}

    # cpp_wrapper has no direct AOTI C shim for _to_dense, so route through the
    # proxy-executor fallback while still describing the single dense output.
    # MultiOutput lets this single-output op force a contiguous strided output
    # layout instead of inheriting anything from the opaque MKLDNN input.
    packed = ir.FallbackKernel(
        ir.MultiOutputLayout(device=device),
        aten._to_dense.default,
        [x],
        [dtype, masked_grad],
        unflatten_args,
    )
    out = ir.MultiOutput(
        ir.FixedLayout(
            device,
            output_dtype,
            size,
            ir.FlexibleLayout.contiguous_strides(size),
        ),
        packed,
        [],
    )
    packed.outputs = [out]
    return TensorBox.create(out)


# 6) Pattern-matched
make_fallback(
    aten._scaled_dot_product_efficient_attention.default,
    sdpa_constraint,
    warn=False,
)
make_fallback(
    aten._scaled_dot_product_efficient_attention_backward.default,
    sdpa_constraint,
    warn=False,
)
make_fallback(
    aten._scaled_dot_product_flash_attention.default,
    sdpa_constraint,
    warn=False,
)
make_fallback(
    aten._scaled_dot_product_flash_attention.quantized,
    warn=False,
)
make_fallback(
    aten._scaled_dot_product_flash_attention_backward.default,
    sdpa_constraint,
    warn=False,
)
make_fallback(
    aten._scaled_dot_product_cudnn_attention.default,
    sdpa_constraint,
    warn=False,
)
make_fallback(
    aten._scaled_dot_product_cudnn_attention_backward.default,
    sdpa_constraint,
    warn=False,
)
make_fallback(
    aten._scaled_dot_product_flash_attention_for_cpu.default,
    sdpa_constraint,
    warn=False,
)
make_fallback(
    aten._scaled_dot_product_flash_attention_for_cpu_backward.default,
    sdpa_constraint,
    warn=False,
)
make_fallback(
    aten._scaled_dot_product_fused_attention_overrideable.default,
    sdpa_constraint,
    warn=False,
)
make_fallback(
    aten._scaled_dot_product_fused_attention_overrideable_backward.default,
    sdpa_constraint,
    warn=False,
)
make_fallback(aten._flash_attention_forward.default, sdpa_constraint)
make_fallback(aten._flash_attention_forward.quantized)
make_fallback(aten._flash_attention_backward.default, sdpa_constraint)
make_fallback(aten._efficient_attention_forward.default, sdpa_constraint)
make_fallback(aten._efficient_attention_backward.default, sdpa_constraint)

# index_reduce requires fallback when use_scatter_fallback(...) returns True
make_fallback(aten.index_reduce)
make_fallback(aten.repeat_interleave.Tensor, override_decomp=True)

make_fallback(aten._weight_norm_interface_backward.default, require_contiguous)


# Register with type_promotion_kind None.
# For example, fp16.copy_(fp32) should **not** promote the first input's dtype.
@register_lowering(aten.copy, type_promotion_kind=None)
def copy(self, src, non_blocking=False):
    if not isinstance(src, ir.IRNode):
        src = tensor(src, dtype=self.get_dtype(), device=self.get_device())
    from torch.fx.experimental.proxy_tensor import _is_original_aten_mutation

    node = V.graph.current_node
    if is_strict_cuda_triton(self.get_device()) and _is_original_aten_mutation(node):
        mutation = node.meta.get("original_aten_mutation")
        native = mutation[0] if isinstance(mutation, tuple) else None
        if isinstance(native, torch.Tensor):
            destination = _cuda_consistent_alias_destination(
                _cuda_native_typed_destinations(native, native)
            )
            if destination is not None:
                return copy_(destination, src, non_blocking)
    x = src
    if self.get_device() != src.get_device():
        x = to_device(x, self.get_device())
    if self.get_dtype() != src.get_dtype():
        x = to_dtype(x, self.get_dtype())

    if self.get_size() != src.get_size():
        out = expand(x, self.get_size())
        result = clone(out)
    else:
        result = clone(x)

    self_layout = self.maybe_get_layout()
    if self_layout is not None and self_layout.is_pinned:
        _realize_as_pinned(result)
    return result


@register_lowering(aten.clone)
def clone(x, *, memory_format=None):
    if x.get_dtype().is_complex and is_strict_cuda_triton(x.get_device()):
        real, imag = complex_components(x)
        parts = cat((unsqueeze(real, -1), unsqueeze(imag, -1)), -1)
        with V.graph.fake_mode:
            example = ir.ir_node_to_tensor(x).clone(
                memory_format=memory_format or torch.preserve_format
            )
            parts_example = torch.view_as_real(example)
        parts = constrain_to_fake_tensor(parts, parts_example)
        return TensorBox.create(
            ir.ComplexView.create(aten.view_as_complex.default, parts)
        )

    # Don't materialize the layout here based on memory_format,
    # as we want to give the scheduler opportunity to perform layout optimization.
    # Let the downstream op handle the input stride as needed.
    return Pointwise.create(
        device=x.get_device(),
        dtype=x.get_dtype(),
        inner_fn=x.make_loader(),
        ranges=list(x.get_size()),
    )


def _realize_as_pinned(result):
    result.realize()
    result.data.data.get_layout().is_pinned = True


def clone_preserve_reinterpret_view(x):
    reinterpret_view_layouts = []
    if isinstance(x, TensorBox) and isinstance(x.data, ir.ReinterpretView):
        x = x.data  # unwrap TensorBox
        # pyrefly: ignore [bad-assignment]
        while isinstance(x, ir.ReinterpretView):
            reinterpret_view_layouts.append(x.get_layout())
            x = x.data
        x = TensorBox(x)

    x = clone(x)

    if reinterpret_view_layouts:
        x = x.data  # unwrap TensorBox
        for layout in reinterpret_view_layouts[::-1]:
            x = ir.ReinterpretView(data=x, layout=layout)
        x = TensorBox(x)

    return x


def lift_fresh_copy(x):
    result = clone(x)
    input_layout = x.maybe_get_layout()
    if input_layout is not None and input_layout.is_pinned:
        # torch.tensor(..., pin_memory=True) constants reach Inductor as a
        # pinned constant followed by lift_fresh_copy.
        _realize_as_pinned(result)
    return result


if hasattr(aten, "lift_fresh_copy"):
    register_lowering(aten.lift_fresh_copy)(lift_fresh_copy)


@register_lowering(prims.iota)
def iota(
    length,
    *,
    start,
    step,
    dtype,
    device,
    requires_grad,
):
    def fn(index):
        return ops.index_expr(step * index[0] + start, dtype=dtype)

    return Pointwise.create(
        device=decode_device(device),
        dtype=dtype,
        inner_fn=fn,
        ranges=[length],
    )


@register_lowering(aten.arange.start_step, type_promotion_kind=None)
def arange_start_step(
    start,
    end,
    step=1,
    *,
    dtype=None,
    device=None,
    layout=None,
    pin_memory=None,
    requires_grad=False,
):
    if dtype is None:
        raise AssertionError("expected: dtype is not None")
    length = ceildiv(end - start, step)
    return iota(
        length,
        start=start,
        step=step,
        dtype=dtype,
        device=device if device is not None else "cpu",
        requires_grad=requires_grad,
    )


@register_lowering(aten.select_scatter, type_promotion_kind=None)
def select_scatter(x, src, dim: int, index: int):
    src = to_dtype(src, x.get_dtype())
    x_loader = x.make_loader()
    dim = _validate_dim(x, dim, 0)
    if V.graph.sizevars.guard_or_false(sympy.Lt(index, 0)):
        index = index + x.get_size()[dim]
    elif V.graph.sizevars.guard_or_false(sympy.Ge(index, 0)):
        pass
    else:
        # unbacked index
        return fallback_handler(aten.select_scatter.default)(x, src, dim, index)

    V.graph.sizevars.check_leq(0, index)  # type: ignore[arg-type]
    V.graph.sizevars.check_lt(index, x.get_size()[dim])  # type: ignore[arg-type]
    # inner_fn below loads src at every position of `dim`; see expand()
    src = expand(unsqueeze(src, dim), x.get_size(), graph_fanout=True)
    src_loader = src.make_loader()

    def inner_fn(idx):
        return ops.where(
            ops.eq(
                ops.index_expr(idx[dim], torch.int32),
                ops.index_expr(index, torch.int32),
            ),
            src_loader(idx),
            x_loader(idx),
        )

    return Pointwise.create(
        device=x.get_device(),
        dtype=x.get_dtype(),
        inner_fn=inner_fn,
        ranges=list(x.get_size()),
    )


@register_lowering(aten.slice_scatter, type_promotion_kind=None)
def slice_scatter(x, src, dim=0, start=None, end=None, step=1):
    """Lower slice_scatter with exact source shape checks."""
    src = to_dtype(src, x.get_dtype())
    x_loader = x.make_loader()
    dim = _validate_dim(x, dim, 0)
    dim_size = x.get_size()[dim]

    if any(free_unbacked_symbols(x) for x in (start, end, dim_size)):
        start_index = _compute_slice_index(start, dim_size, 0)
        if end is not None and V.graph.sizevars.statically_known_equals(
            end, sys.maxsize
        ):
            end_index = dim_size
        else:
            end_index = _compute_slice_index(end, dim_size, dim_size)

        if start_index is None or end_index is None:
            return fallback_handler(aten.slice_scatter.default)(
                x, src, dim, start, end, step
            )

        start = start_index
        end = _clamp_slice_end_to_start(end_index, start)
    else:
        # pyrefly: ignore [bad-argument-type]
        start, end = ir.SliceView.normalize_start_end(x, dim, start, end)

    src_size = list(x.get_size())
    src_size[dim] = FloorDiv(end - start + (step - 1), step)
    if len(src.get_size()) != len(src_size):
        raise AssertionError("expected src and slice to have the same rank")
    for actual, expected in zip(src.get_size(), src_size):
        V.graph.sizevars.check_equals(actual, expected)
    src = expand(src, src_size)
    src_loader = src.make_loader()

    if (
        step != 1
        and V.graph.sizevars.statically_known_multiple_of(dim_size, step)
        and not V.choices.use_modular_indexing(
            x.get_device(), numel=sympy_product(x.get_size()), kind="slice_scatter"
        )
    ):
        # Iterate [..., dim_size // step, step, ...] so the scattered position
        # j * step + r and the src index j are linear, realize that, and
        # reinterpret the contiguous result in x's shape (inlining the merge
        # would bring FloorDiv(i, step) back).
        first, offset = FloorDiv(start, step), ModularIndexing(start, 1, step)

        def split_inner_fn(idx):
            j, r = idx[dim], idx[dim + 1]
            pos = j * step + r
            index_expr = functools.partial(ops.index_expr, dtype=torch.int64)
            mask = [ops.eq(index_expr(r), index_expr(offset))]
            if start != 0:
                mask.append(ops.ge(index_expr(j), index_expr(first)))
            if end != dim_size:
                mask.append(ops.lt(index_expr(pos), index_expr(sympy.expand(end))))
            mask = functools.reduce(ops.and_, mask)
            src_idx = [*idx[:dim], j - first, *idx[dim + 2 :]]
            src_val = ops.masked(
                mask, lambda: src_loader(src_idx), 0 if is_integer_type(x) else 0.0
            )
            return ops.where(
                mask, src_val, x_loader([*idx[:dim], pos, *idx[dim + 2 :]])
            )

        split_size = list(x.get_size())
        split_size[dim : dim + 1] = [FloorDiv(dim_size, step), step]
        out = Pointwise.create(
            device=x.get_device(),
            dtype=x.get_dtype(),
            inner_fn=split_inner_fn,
            ranges=split_size,
        )
        out.realize()
        return view(out, list(x.get_size()))

    def inner_fn(idx):
        if start == 0 and end == dim_size and step == 1:
            # selecting every element is the same as just src.clone()
            return src_loader(idx)

        idx_dim = ops.index_expr(idx[dim], torch.int64)
        src_idx = list(idx)
        src_idx[dim] = FloorDiv(idx[dim] - start, step)

        mask = []
        if start != 0:
            mask.append(
                ops.ge(
                    idx_dim,
                    ops.index_expr(sympy.expand(start), torch.int64),
                )
            )
        if end != dim_size:
            mask.append(
                ops.lt(
                    idx_dim,
                    ops.index_expr(sympy.expand(end), torch.int64),
                )
            )
        if step != 1:
            mask.append(
                ops.eq(
                    ops.index_expr(
                        ModularIndexing(idx[dim] - start, 1, step), torch.int64
                    ),
                    ops.constant(0, torch.int64),
                )
            )
        if not (mask):
            raise AssertionError("expected: mask")
        mask = functools.reduce(ops.and_, mask)
        src_val = ops.masked(
            mask,
            lambda: src_loader(src_idx),
            0 if is_integer_type(x) else 0.0,
        )
        return ops.where(
            mask,
            src_val,
            x_loader(idx),
        )

    return Pointwise.create(
        device=x.get_device(),
        dtype=x.get_dtype(),
        inner_fn=inner_fn,
        ranges=list(x.get_size()),
    )


def _unwrap(x):
    if isinstance(x, (list, tuple)) and len(x) > 0:
        return _unwrap(x[0])
    return x


@register_lowering([torch.tensor, aten.scalar_tensor, prims.scalar_tensor])
def tensor(data, *, dtype=None, device=None, layout=None, pin_memory=False):
    # Match eager/meta scalar_tensor behavior; NJT handles scalar broadcasting.
    if layout == torch.jagged:
        layout = torch.strided
    assert_nyi(layout in (None, torch.strided), f"layout={layout}")
    if isinstance(_unwrap(data), int):
        dtype = dtype or torch.int64
    else:
        dtype = dtype or torch.get_default_dtype()

    ranges: list[sympy.Expr] = []

    _truncate_fp = dtype in (torch.bfloat16, torch.float16)

    if isinstance(data, sympy.Basic):

        def inner_fn(index):
            result = ops.index_expr(data, dtype)
            if _truncate_fp:
                result = ops.to_dtype(result, dtype, use_compute_types=False)
                result = ops.to_dtype(result, dtype)
            return result

    elif isinstance(data, (float, int)):
        if _truncate_fp and isinstance(data, float):
            data = cast(float, round_scalar_to_dtype(data, dtype))

        def inner_fn(index):
            return ops.constant(data, dtype)

    elif len(data) == 0 or isinstance(data[0], (float, int)) and len(data) <= 8:
        # inline small tensors
        ranges.append(sympy.Integer(len(data)))

        def inner_fn(index):
            def binary_search(start, end):
                if start >= end:
                    raise AssertionError("expected: start < end")
                if end - start == 1:
                    return ops.constant(data[start], dtype)
                mid = (end - start) // 2 + start
                return ops.where(
                    ops.lt(
                        ops.index_expr(index[0], torch.int64),
                        ops.constant(mid, torch.int64),
                    ),
                    binary_search(start, mid),
                    binary_search(mid, end),
                )

            if len(data) == 0:
                return ops.constant(0, dtype)
            return binary_search(0, len(data))

    else:
        return V.graph.add_tensor_constant(
            torch.tensor(
                data, dtype=dtype, device=device, pin_memory=pin_memory or False
            )
        )

    result = Pointwise.create(
        device=decode_device(device),
        dtype=dtype,
        inner_fn=inner_fn,
        ranges=ranges,
    )
    if pin_memory:
        _realize_as_pinned(result)
    return result


@register_lowering(torch.as_tensor)
def as_tensor(data, dtype=None, device=None):
    if isinstance(data, TensorBox):
        if dtype is not None:
            data = to_dtype(data, dtype)
        if device is not None:
            data = to_device(data, device)
        return data
    return tensor(data, dtype=dtype, device=device)


@register_lowering(torch.LongTensor)
def long_tensor(data):
    return tensor(data, dtype=torch.int64)


@register_lowering(aten._local_scalar_dense)
def _local_scalar_dense(data):
    # This is interesting!  Most lowerings return tensors, so you can just
    # return the buffer you allocated and it will get used (or not used, if
    # it's dead.)  But _local_scalar_dense (aka item) returns an int,
    # not a Tensor, so you would have a type mismatch if you return a buffer;
    # we are obligated to return a sympy expression instead.  However,
    # we need to actually codegen the .item() call somehow.  We do this
    # by registering a faux buffer for the DynamicScalar IR node, which is
    # solely responsible for generating this .item().  The buffer is
    # not used for anything (notice we discard it); at codegen time,
    # the "buffer" just gets assigned None.
    unbacked_bindings = resolve_unbacked_bindings(
        V.graph.sizevars.shape_env, V.graph.current_node.meta["unbacked_bindings"]
    )
    if unbacked_bindings is None:
        raise AssertionError("expected: unbacked_bindings is not None")
    if len(unbacked_bindings) != 1:
        raise AssertionError(unbacked_bindings)
    # NB: Have to be very careful here.  V.graph.current_node.meta["val"]
    # seemingly also contains a symbol which you want to do binding for,
    # but it actually isn't.  In particular, if we have later performed
    # a deferred runtime assert saying that u0 == s0, you will actually
    # see s0 from expr!  This is bad because we need to actually generate
    # the assert that says u0 == s0, so we need to know where to get u0
    # from (this call).  In particular, we must use unbacked_bindings, which
    # is guaranteed to have the original, unreplaced symbol in question.
    #
    # NB2: Another thing we have to be very careful about are symbol bindings
    # that require nontrivial refinement, e.g., when you have a binding site
    # x: Sym(u0 * 4) = y.item().  Here, the code generation must do a division
    # in order to appropriately bind u0.  This is communicated via the keypath
    # in unbacked_bindings, and we need to hold onto it in order to generate
    # code appropriately for this case.
    binding_sym, keypath = next(iter(unbacked_bindings.items()))
    buffer = ir.DynamicScalar(binding_sym, keypath, data)
    buffer.name = V.graph.register_buffer(buffer)
    V.graph.register_operation(buffer)
    # NB: the replaced expr is OK to use directly downstream, we want
    # simplifications in this case!
    val = V.graph.current_node.meta["val"]
    if isinstance(val, (torch.SymInt, torch.SymFloat, torch.SymBool)):
        return val.node.expr
    else:
        return sympy.sympify(val)


@register_lowering(aten._assert_scalar)
def _assert_scalar(data, msg):
    # NB: These will be handled at codegen time
    # Not sure if we are guaranteed to be able to serve out truth from the
    # deferred_runtime_asserts, TODO: try this assert out
    # See [NOTE] Codegen runtime asserts in Inductor
    # assert bool(data.scalar), data
    return None


@register_lowering(aten._assert_tensor_metadata)
def _assert_tensor_metadata(
    a, size=None, stride=None, dtype=None, *, device=None, layout=None
):
    return None


def _full(fill_value, device, dtype, size):
    value = fill_value
    if not isinstance(fill_value, (int, float)) and hasattr(value, "value"):
        value = value.value

    if isinstance(value, (int, float)):

        def inner_fn(index):
            return ops.constant(value, dtype)

    elif isinstance(value, sympy.Basic):

        def inner_fn(index):
            if dtype in (torch.int32, torch.int64):
                return ops.index_expr(value, dtype)
            return ops.value_expr(value, dtype)

    else:
        if len(value.get_size()) != 0:
            raise AssertionError("expected: len(value.get_size()) == 0")
        value_loader = value.make_loader()

        def inner_fn(index):
            return value_loader([])

    return Pointwise.create(
        device=device,
        dtype=dtype,
        inner_fn=inner_fn,
        ranges=list(size),
    )


def full_like(x, fill_value, **kwargs):
    return create_tensor_like(tensor_constructor(fill_value))(x, **kwargs)


def tensor_constructor(fill_value):
    # torch.zeros, torch.ones, etc
    def inner(
        *size,
        dtype=None,
        device=None,
        layout=None,
        pin_memory=False,
        memory_format=None,
    ):
        assert_nyi(layout in (None, torch.strided), f"layout={layout}")
        assert_nyi(not memory_format, "memory_format")
        device = decode_device(device)
        dtype = dtype or torch.get_default_dtype()
        if len(size) == 1 and isinstance(size[0], (list, tuple, torch.Size)):
            size = tuple(size[0])
        # See https://github.com/pytorch/pytorch/issues/118102
        # All sizes at lowering time should be sympy.Symbol, not SymInt!
        for s in size:
            if isinstance(s, torch.SymInt):
                raise AssertionError("expected: not isinstance(s, torch.SymInt)")
        size = [sympy.expand(s) for s in size]
        full_pointwise = _full(fill_value, decode_device(device), dtype, size)

        if pin_memory:
            _realize_as_pinned(full_pointwise)

        return full_pointwise

    return inner


@register_lowering([torch.empty, aten.empty])
def empty(
    *size,
    dtype=None,
    layout=None,
    device=None,
    pin_memory=None,
    memory_format=None,
):
    device = decode_device(device)
    if len(size) == 1 and isinstance(size[0], (list, tuple, torch.Size)):
        size = tuple(size[0])
    return empty_strided(
        size, None, dtype=dtype, layout=layout, device=device, pin_memory=pin_memory
    )


def create_tensor_like(creation_fn):
    """
    Shim to convert X_like(...) into X(...).  For example zeros_like() into zeros().
    """

    def _constant_like(
        x, *, dtype=None, device=None, layout=None, pin_memory=False, memory_format=None
    ):
        assert_nyi(not pin_memory, "pin_memory")
        assert_nyi(layout in (None, torch.strided), f"layout={layout}")
        if dtype is None:
            dtype = x.get_dtype()
        else:
            dtype = decode_dtype(dtype)
        device = device or x.get_device()
        size = list(x.get_size())
        return creation_fn(
            size, dtype=dtype, device=device, layout=layout, pin_memory=pin_memory
        )

    return _constant_like


def constant_like(fill_value):
    return create_tensor_like(tensor_constructor(fill_value))


empty_like = register_lowering(aten.empty_like)(create_tensor_like(empty))
ones_like = create_tensor_like(tensor_constructor(1))
zeros_like = create_tensor_like(tensor_constructor(0))


def new_constant(fill_value):
    def _new_constant(
        x, size, *, dtype=None, layout=None, device=None, pin_memory=None
    ):
        if not (isinstance(size, (list, tuple))):
            raise AssertionError("expected: isinstance(size, (list, tuple))")
        assert_nyi(not pin_memory, "pin_memory")
        assert_nyi(layout in (None, torch.strided), f"layout={layout}")
        # pyrefly: ignore [bad-argument-type]
        dtype = decode_dtype(dtype) or x.get_dtype()
        device = device or x.get_device()
        size = [sympy.Integer(s) for s in size]
        return _full(fill_value, decode_device(device), dtype, size)

    return _new_constant


@register_lowering(aten.new_empty)
def new_empty(x, size, *, dtype=None, layout=None, device=None, pin_memory=None):
    if dtype is None:
        dtype = x.get_dtype()
    if device is None:
        device = x.get_device()
    return empty_strided(
        size,
        None,
        dtype=dtype,
        layout=layout,
        device=decode_device(device),
        pin_memory=pin_memory,
    )


@register_lowering(aten.empty_strided)
def empty_strided(
    size, stride, *, dtype=None, layout=None, device=None, pin_memory=None
):
    if not (isinstance(size, (list, tuple))):
        raise AssertionError("expected: isinstance(size, (list, tuple))")
    if not (isinstance(stride, (list, tuple, type(None)))):
        raise AssertionError("expected: isinstance(stride, (list, tuple, type(None)))")
    assert_nyi(layout in (None, torch.strided), f"layout={layout}")
    # pyrefly: ignore [bad-argument-type]
    dtype = decode_dtype(dtype) or torch.get_default_dtype()
    device = device or torch.tensor(0.0).device
    device = decode_device(device)
    pointwise = _full(fill_value=0, device=device, dtype=dtype, size=size)
    pointwise.realize()
    buffer = pointwise.data.data
    # explicitly set ranges to zeros in order to make a NopKernelSchedulerNode
    buffer.data = dataclasses.replace(buffer.data, ranges=[0] * len(size))
    if not (isinstance(buffer, ir.ComputedBuffer)):
        raise AssertionError("expected: isinstance(buffer, ir.ComputedBuffer)")
    size = [sympy.expand(s) for s in size]
    stride = (
        [sympy.expand(s) for s in stride]
        if stride
        else ir.FlexibleLayout.contiguous_strides(size)
    )
    buffer.layout = ir.FixedLayout(
        device=device,
        dtype=dtype,
        size=size,
        stride=stride,
        is_pinned=pin_memory or False,
    )
    return pointwise


@register_lowering(aten.new_empty_strided)
def new_empty_strided(
    x, size, stride, *, dtype=None, layout=None, device=None, pin_memory=None
):
    if dtype is None:
        dtype = x.get_dtype()
    if device is None:
        device = x.get_device()
    return empty_strided(
        size,
        stride,
        dtype=dtype,
        layout=layout,
        device=decode_device(device),
        pin_memory=pin_memory,
    )


@register_lowering(prims.copy_strided.default)
def copy_strided(x, stride):
    stride = V.graph.sizevars.guarding_hints_or_throw(stride)
    stride_order = sorted(range(len(stride)), key=stride.__getitem__)
    return ir.ExternKernel.require_stride_order(x, stride_order)


@register_lowering([torch.full, aten.full])
def full(size, fill_value, **kwargs):
    if kwargs.get("dtype") is None:
        raise AssertionError("dtype should be handled by decomposition")
    dtype = decode_dtype(kwargs["dtype"])
    if dtype.is_complex and is_strict_cuda_triton(decode_device(kwargs.get("device"))):
        value = (
            complex(fill_value)
            if isinstance(fill_value, (int, float, complex))
            else None
        )
        real_dtype = (
            torch.float64
            if dtype == torch.complex128
            else torch.float16
            if dtype == torch.complex32
            else torch.float32
        )
        component_kwargs = {**kwargs, "dtype": real_dtype}
        real = full(
            size, value.real if value is not None else fill_value, **component_kwargs
        )
        imag = full(size, value.imag if value is not None else 0.0, **component_kwargs)
        parts = cat((unsqueeze(real, -1), unsqueeze(imag, -1)), -1)
        parts = ir.ExternKernel.require_contiguous(parts)
        return TensorBox.create(
            ir.ComplexView.create(aten.view_as_complex.default, parts)
        )
    return tensor_constructor(fill_value)(size, **kwargs)


@register_lowering(aten._efficientzerotensor, type_promotion_kind=None)
def _efficientzerotensor(
    size, *, dtype=None, layout=None, device=None, pin_memory=False
):
    assert_nyi(layout in (None, torch.strided), f"layout={layout}")
    dtype = torch.get_default_dtype() if dtype is None else decode_dtype(dtype)
    with torch.utils._python_dispatch._disable_current_modes():
        scalar = torch.zeros((), dtype=dtype, device=decode_device(device))
    return expand(V.graph.add_tensor_constant(scalar), size)


@register_lowering(aten.gather, type_promotion_kind=None)
def gather(x, dim, index, sparse_grad=False):
    # sparse_grad doesn't affect forward computation,
    # and backward tracing is taken care of by AOT Autograd
    if not (isinstance(x, TensorBox)):
        raise AssertionError("expected: isinstance(x, TensorBox)")
    if index.get_numel() == 0:
        # Empty index case. Return an empty array with the same shape
        return new_empty(x, index.get_size())

    size = x.get_size()
    offset = len(size) == 0
    dim = _validate_dim(x, dim, offset)

    if offset:
        x = expand(x, [1])
        size = [1]

    x_loader = x.make_loader()
    index_loader = index.make_loader()

    def fn(idx):
        idx = list(idx)
        gather_idx = ops.indirect_indexing(index_loader(idx), size[dim], wrap_neg=False)
        if len(idx) == 0:
            idx = [gather_idx]
        else:
            idx[dim] = gather_idx
        return x_loader(idx)

    return Pointwise.create(
        device=x.get_device(),
        dtype=x.get_dtype(),
        inner_fn=fn,
        ranges=index.get_size(),
    )


@register_lowering(aten.embedding, type_promotion_kind=None)
def embedding(weight, indices, padding_idx=-1, scale_grad_by_freq=False, sparse=False):
    if sparse:
        return fallback_handler(aten.embedding.default)(
            weight, indices, padding_idx, scale_grad_by_freq, sparse
        )

    if sparse:
        raise AssertionError("expected: not sparse")
    if not (isinstance(weight, TensorBox)):
        raise AssertionError("expected: isinstance(weight, TensorBox)")
    if not (isinstance(indices, TensorBox)):
        raise AssertionError("expected: isinstance(indices, TensorBox)")
    if "int" not in str(indices.get_dtype()):
        raise AssertionError('expected: "int" in str(indices.get_dtype())')

    weight_loader = weight.make_loader()
    indices_loader = indices.make_loader()
    indices_ndim = len(indices.get_size())
    weight_size = weight.get_size()
    new_size = [*indices.get_size(), *weight_size[1:]]

    def fn(idx):
        if len(idx) != len(new_size):
            raise AssertionError(f"{idx} != {new_size}")
        var_index = indices_loader(idx[:indices_ndim])
        weight_idx = [
            ops.indirect_indexing(var_index, weight_size[0], wrap_neg=False)
        ] + [*idx[indices_ndim:]]
        return weight_loader(weight_idx)

    return Pointwise.create(
        device=weight.get_device(),
        dtype=weight.get_dtype(),
        inner_fn=fn,
        ranges=new_size,
    )


def check_and_broadcast_indices(indices, device):
    if not (
        all(
            i.get_dtype() in (torch.int64, torch.int32, torch.bool, torch.uint8)
            for i in indices
            if i is not None
        )
    ):
        raise AssertionError(
            f"indices must be int64, byte or bool. Got {[i.get_dtype() for i in indices if i is not None]}"
        )
    if any(
        i.get_dtype() in (torch.bool, torch.uint8) for i in indices if i is not None
    ):
        raise NotImplementedError("Fallback for bool indices")

    valid_idxs = [i for i, x in enumerate(indices) if isinstance(x, TensorBox)]
    if len(valid_idxs) <= 0:
        raise AssertionError("requires at least 1 non-None index")
    new_indices = [None] * len(indices)
    for i, x in zip(valid_idxs, broadcast_tensors(*[indices[i] for i in valid_idxs])):
        # Eager allows indices to be CPU tensor when running on CUDA
        # FIXME: Calling to_device(x, device) should work but
        # test_advancedindex_mixed_cpu_devices still fails
        if x.get_device() != device:
            raise NotImplementedError("Fallback when indices is on a different device")
        new_indices[i] = x
    return new_indices, valid_idxs


def index_output_size_and_inner_fn(
    x_size,
    indices,
    tensor_indices,
    tensor_size,
    indices_loaders,
    indexed_size,
    x_loader,
    check,
    wrap_neg=True,
):
    # Note that behavior of indexing differs when there are non consecutive
    # tensors. In this case, the tensor index is pulled to the beginning.
    #
    # Suppose a = torch.arange(3 * 4 * 5 * 6 * 7).view(3, 4, 5, 6, 7)
    #         x = torch.tensor[1,2]
    # Then, a[:,x,:,x,:] will have shape 2,3,5,7 as due to x,:,x then 2 will
    # be pulled to the front.
    non_consecutive_tensors = False
    for previous, current in itertools.pairwise(tensor_indices):
        if current - previous != 1:
            non_consecutive_tensors = True

    output_size = [x_size[i] for i, val in enumerate(indices) if val is None]
    output_size = [*output_size, *x_size[len(output_size) + len(tensor_indices) :]]

    first_tensor_index = tensor_indices[0]
    if non_consecutive_tensors:
        output_size = tensor_size + output_size
    else:
        output_size = (
            output_size[:first_tensor_index]
            + tensor_size
            + output_size[first_tensor_index:]
        )

    def fn(idx):
        if len(idx) != len(output_size):
            raise AssertionError("expected: len(idx) == len(output_size)")
        if len(indices_loaders) != len(indexed_size):
            raise AssertionError("expected: len(indices_loaders) == len(indexed_size)")

        rank = len(tensor_size)
        new_index = []
        first_tensor_index = tensor_indices[0]
        start_offset = 0 if non_consecutive_tensors else first_tensor_index
        next_idx = 0
        for i in range(tensor_indices[-1] + 1):
            if i == start_offset:
                next_idx += rank
            if indices[i] is None:
                if next_idx >= len(idx):
                    raise AssertionError("expected: next_idx < len(idx)")
                new_index.append(idx[next_idx])
                next_idx += 1
            else:
                loader = indices_loaders[i]
                if loader is None:
                    raise AssertionError("expected: loader is not None")
                size = indexed_size[i]
                new_index.append(
                    ops.indirect_indexing(
                        loader(idx[start_offset : start_offset + rank]),
                        size,
                        check=check,
                        wrap_neg=wrap_neg,
                    )
                )
        new_index = [
            *new_index,
            *idx[next_idx:],
        ]
        return new_index if x_loader is None else x_loader(new_index)

    return output_size, fn


def index_impl(x, indices, check):
    output_size, inner_fn, _ = index_impl_helper(x, indices, check)

    return Pointwise.create(
        device=x.get_device(),
        dtype=x.get_dtype(),
        inner_fn=inner_fn,
        ranges=output_size,
    )


def index_impl_helper(x, indices, check, wrap_neg=True):
    if not (isinstance(indices, (list, tuple))):
        raise AssertionError("expected: isinstance(indices, (list, tuple))")
    x_loader = x.make_loader()
    indices, tensor_indices = check_and_broadcast_indices(indices, x.get_device())
    if len(tensor_indices) <= 0:
        raise AssertionError("Must have at least one valid idx")

    indices_loaders = [i.make_loader() if i is not None else None for i in indices]
    # no guards on output size, all the guards are set in broadcast_tensors

    # We can use the first one since they are all required to be the same size
    tensor_size = list(indices[tensor_indices[0]].get_size())

    x_size = x.get_size()

    indexed_size = [x_size[i] for i in range(len(indices)) if indices[i] is not None]
    if check and 0 in indexed_size and 0 not in tensor_size:
        raise IndexError("index is out of bounds for dimension with size 0")

    indexed_size = [x_size[i] for i in range(len(indices))]
    output_size, index_inner_fn = index_output_size_and_inner_fn(
        x_size,
        indices,
        tensor_indices,
        tensor_size,
        indices_loaders,
        indexed_size,
        None,
        check=check,
        wrap_neg=wrap_neg,
    )

    def inner_fn(idx):
        return x_loader(index_inner_fn(idx))

    return output_size, inner_fn, index_inner_fn


@register_lowering(aten.index, type_promotion_kind=None)
def index(x, indices):
    try:
        return index_impl(x, indices, check=True)
    except NotImplementedError:
        # Fallback to ATen for boolean indexing
        x.realize()
        return fallback_handler(aten.index.Tensor, add_to_fallback_set=False)(
            x, indices
        )


@register_lowering(aten._unsafe_index, type_promotion_kind=None)
def _unsafe_index(x, indices):
    return index_impl(x, indices, check=False)


# All the indexing decompositions are written in terms of index, index_put, and index_put_
# We cannot have this lowering as a decomposition as it introduces
# mutation in the graph, which is bad for Aot Autograd. Aot Autograd runs dead
# code elimination and common subexpression elimination optimizations, which
# assume graphs to be side-effect free. More details at
# https://github.com/pytorch/torchdynamo/issues/1235
# and
# https://github.com/pytorch/torchdynamo/issues/1863
@register_lowering(aten.index_put, type_promotion_kind=None)
def index_put(x, indices, values, accumulate=False):
    return index_put_impl_(
        clone(x), indices, values, accumulate, check=True, may_realize=False
    )


@register_lowering(aten._unsafe_index_put)
def _unsafe_index_put(x, indices, values, accumulate=False):
    return index_put_impl_(
        clone(x), indices, values, accumulate, check=False, may_realize=False
    )


def index_put_as_masked_fill(self, indices, value, accumulate):
    if value.get_device() != self.get_device():
        value = to_device(value, self.get_device())
    if accumulate:
        value = add(self, value)
    return mutate_to(self, where(indices[0], value, self))


def index_put_fallback(self, indices, values, accumulate):
    from .utils import _fx_node_is_input_dependent_cudagraph_unsafe

    op_overload = getattr(aten.index_put_, V.graph.current_node.target._overloadname)  # type: ignore[union-attr]

    # Check if any index is a boolean tensor - if so, mark as cudagraph-unsafe
    # because boolean indices trigger .nonzero() during CUDA graph capture
    # Skip when partitioning splits off cudagraph-unsafe ops: it handles this.
    fx_node = V.graph.current_node
    if (
        not V.graph.partition_plan.cudagraphs_per_partition
        and fx_node is not None
        and _fx_node_is_input_dependent_cudagraph_unsafe(fx_node)
    ):
        msg = "index_put_ fallback with boolean indexing is not compatible with CUDA graphs"
        if stack_trace := fx_node.meta.get("stack_trace", None):
            msg = f"{msg} Found from : \n {stack_trace}"
        V.graph.disable_cudagraphs_reason = msg

    ir.IndexPutFallback(op_overload, self, indices, values, accumulate)
    return self


@register_lowering(aten.index_put_, type_promotion_kind=None)
def index_put_(self, indices, values, accumulate=False):
    return index_put_impl_(
        self, indices, values, accumulate, check=True, may_realize=True
    )


@register_lowering(inductor_prims._unsafe_index_put_, type_promotion_kind=None)
def _unsafe_index_put_(self, indices, values, accumulate=False):
    return index_put_impl_(
        self, indices, values, accumulate, check=False, may_realize=True
    )


def index_put_impl_(self, indices, values, accumulate, check, may_realize=False):
    if may_realize:

        def indice_slice_from_randperm(indice):
            # Refer to: https://github.com/pytorch/pytorch/pull/139366#discussion_r1825424660
            # For this specific pattern, indices is unique as coming from torch.randperm.
            # However, as the content of the indices is unknown, we have to check this specific pattern.
            if isinstance(indice, TensorBox) and isinstance(indice.data, ir.BaseView):
                indice = indice.data.unwrap_view()
                return (
                    isinstance(indice, ir.StorageBox)
                    and isinstance(indice.data, ir.ExternKernel)
                    and getattr(indice.data, "fx_node", None)
                    and indice.data.fx_node.target is torch.ops.aten.randperm.default
                )
            return False

        if ir.try_get_name(self) in values.get_read_names() and not all(
            indice_slice_from_randperm(indice) for indice in indices
        ):
            # Fix issue: https://github.com/pytorch/pytorch/issues/138908
            # When self and values have memory overlapping, indices may
            # contain duplicate values, potentially causing incorrect results since
            # the load of `values` might contain modified value from the store of `self`.
            # To address this, store values in a temporary buffer in such cases.
            values.realize()

    # Dispatch to masked fill for single boolean index with single value
    if (
        values.get_numel() == 1
        and len(indices) == 1
        and indices[0].get_dtype() in (torch.bool, torch.uint8)
    ):
        mask = indices[0]
        for _ in range(len(mask.get_size()), len(self.get_size())):
            mask = unsqueeze(mask, -1)
        return index_put_as_masked_fill(self, [mask], values, accumulate)

    # Fallback in torch deterministic mode
    if torch.are_deterministic_algorithms_enabled():
        return index_put_fallback(self, indices, values, accumulate)

    # Fallback if there is a boolean index
    for index in indices:
        if index is not None and index.get_dtype() in (torch.bool, torch.uint8):
            return index_put_fallback(self, indices, values, accumulate)

    x_size = self.get_size()
    x_ndim = len(x_size)

    device = self.get_device()
    if (
        accumulate
        and device is not None
        and is_gpu(device.type)
        and needs_fallback_due_to_atomic_add_limitations(self.get_dtype())
    ):
        # self is an scalar Tensor
        if x_ndim == 0:
            self = view(self, [1])
        self = index_put_fallback(self, indices, values, accumulate)
        if x_ndim == 0:
            self = view(self, [])
        return self

    values = to_dtype(values, self.get_dtype())

    try:
        indices, tensor_indices = check_and_broadcast_indices(
            indices, self.get_device()
        )
    except NotImplementedError:
        return index_put_fallback(self, indices, values, accumulate)

    indices_loaders = [i.make_loader() if i is not None else None for i in indices]

    if not (isinstance(self, TensorBox)):
        raise AssertionError("expected: isinstance(self, TensorBox)")
    self.realize()

    # self is an scalar Tensor
    if x_ndim == 0:
        self = view(self, [1])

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
        check=check,
    )
    # the Scatter below loads values at every position of expected_vals_size;
    # see expand()
    values = expand(values, expected_vals_size, graph_fanout=True)
    # all guards are set above during broadcast_tensors and expand

    device = self.get_device()
    if device is None:
        raise AssertionError("expected: device is not None")
    scatter = ir.Scatter(
        device=device,
        dtype=self.get_dtype(),
        inner_fn=values.make_loader(),
        ranges=expected_vals_size,  # iter_ranges,
        output_indexer=inner_fn,
        scatter_mode="atomic_add" if accumulate else None,
    )
    buffer = ir.ComputedBuffer(
        name=None,
        layout=ir.MutationLayoutSHOULDREMOVE(self),
        data=scatter,
    )
    buffer.name = V.graph.register_buffer(buffer)
    V.graph.register_operation(buffer)

    if x_ndim == 0:
        self = view(self, [])
    return self


fallback__unsafe_masked_index = fallback_handler(
    aten._unsafe_masked_index.default, add_to_fallback_set=False
)

fallback__unsafe_masked_index_put_accumulate = fallback_handler(
    aten._unsafe_masked_index_put_accumulate.default, add_to_fallback_set=False
)


@register_lowering(aten._unsafe_masked_index, type_promotion_kind=None)
def _unsafe_masked_index(self, mask, indices, fill):
    ranges, _, _unsafe_index_fn = index_impl_helper(
        self, indices, check=False, wrap_neg=False
    )
    mask_loader = mask.make_loader()
    self_loader = self.make_loader()

    def inner_fn(idx):
        if mask.dtype != torch.bool:
            mask_val = ops.to_dtype(mask_loader(idx), torch.bool)
        else:
            mask_val = mask_loader(idx)
        return ops.masked(mask_val, lambda: self_loader(_unsafe_index_fn(idx)), fill)

    return Pointwise.create(
        device=self.get_device(),
        dtype=self.get_dtype(),
        inner_fn=inner_fn,
        ranges=ranges,
    )


@register_lowering(aten._unsafe_masked_index_put_accumulate, type_promotion_kind=None)
def _unsafe_masked_index_put_accumulate(x, mask, indices, values):
    masked_value = where(mask, values, 0)
    shape = x.get_size()
    clamped_indices = [
        clamp(indices[i], -shape[i], shape[i] - 1) if indices[i] else None
        for i in range(len(indices))
    ]
    # TODO: use a masked store for this. currently only triton
    # supports masked stores and cpp backend does not.
    return _unsafe_index_put(x, clamped_indices, masked_value, accumulate=True)


@make_pointwise
def clamp(a, min, max):
    return ops.maximum(min, ops.minimum(max, a))


@register_lowering(aten.as_strided_scatter, type_promotion_kind=None)
def as_strided_scatter(self, src, size, stride, storage_offset=None):
    output = clone(self)
    output_view = as_strided(output, size, stride, storage_offset)
    copy_(output_view, src)
    return output


@register_lowering(aten.scatter, type_promotion_kind=None)
def scatter(x, dim: int, index, src, **kwargs):
    return scatter_(clone(x), dim, index, src, **kwargs)


def scatter_fallback(
    op_overload: torch._ops.OpOverload,
    self,
    dim: int,
    index,
    src,
    *,
    reduce: str | None = None,
    include_self: bool = True,
):
    src_is_tensor = isinstance(src, TensorBox)
    if use_scatter_fallback(
        op_overload,
        reduce,
        self.get_dtype(),
        cast(torch.dtype, src.get_dtype() if src_is_tensor else type(src)),
        # pyrefly: ignore [missing-attribute]
        src.get_device().type if src_is_tensor else "not impl",
        src_is_tensor,
    ):
        ir.ScatterFallback(
            op_overload,
            self,
            dim,
            index,
            src,
            reduce=reduce,
            include_self=include_self,
        )
        return self

    return None


@register_lowering(aten.scatter_, type_promotion_kind=None)
def scatter_(self, dim: int, index, src, *, reduce: str | None = None):
    if reduce not in (None, "add", "multiply"):
        raise AssertionError('expected: reduce in (None, "add", "multiply")')
    # Early return when index is empty to avoid generating a no-op fallback kernel
    if index.get_numel() == 0:
        return self
    if reduce is None:
        op_overload = getattr(aten.scatter_, V.graph.current_node.target._overloadname)  # type: ignore[union-attr]
        fallback_result = scatter_fallback(
            op_overload, self, dim, index, src, reduce=reduce
        )
        if fallback_result is not None:
            return fallback_result

    if reduce == "add":
        reduce = "sum"
    elif reduce == "multiply":
        reduce = "prod"
    return scatter_reduce_(self, dim, index, src, reduce)


@register_lowering(aten.scatter_add, type_promotion_kind=None)
def scatter_add(x, dim: int, index, src):
    return scatter_add_(clone(x), dim, index, src)


@register_lowering(aten.scatter_add_, type_promotion_kind=None)
def scatter_add_(x, dim: int, index, src):
    return scatter_reduce_(x, dim, index, src, "sum")


@register_lowering(aten.scatter_reduce, type_promotion_kind=None)
def scatter_reduce(x, dim: int, index, src, reduction_type, **kwargs):
    return scatter_reduce_(clone(x), dim, index, src, reduction_type, **kwargs)


@register_lowering(aten.scatter_reduce_, type_promotion_kind=None)
def scatter_reduce_(self, dim: int, index, src, reduce, *, include_self: bool = True):
    if reduce not in (None, "sum", "prod", "mean", "amax", "amin"):
        raise AssertionError(
            'expected: reduce in (None, "sum", "prod", "mean", "amax", "amin")'
        )
    if not (
        len(aten.scatter_reduce_.overloads()) == 1
        and "two" in aten.scatter_reduce_.overloads()
    ):
        raise AssertionError(
            "aten.scatter_reduce_.two is not the unique overload of aten.scatter_reduce_"
        )

    if isinstance(src, Number):
        src = full_like(self, src)

    fallback_result = scatter_fallback(
        aten.scatter_reduce_.two,
        self,
        dim,
        index,
        src,
        reduce=reduce,
        include_self=include_self,
    )

    if fallback_result:
        return fallback_result

    if not (isinstance(self, TensorBox)):
        raise AssertionError("expected: isinstance(self, TensorBox)")

    if index.get_numel() == 0:
        return self

    ndim = len(self.get_size())
    if ndim == 0:
        self = view(self, [1])

    if isinstance(src, TensorBox) and len(src.get_size()) == 0:
        src = view(src, [1])

    if isinstance(index, TensorBox) and len(index.get_size()) == 0:
        index = view(index, [1])

    if "int" not in str(index.get_dtype()):
        raise AssertionError('expected: "int" in str(index.get_dtype())')

    dim = _validate_dim(self, dim)

    self.realize()
    index_loader = index.make_loader()
    src_loader = src.make_loader() if isinstance(src, TensorBox) else None

    def output_indexer(idx):
        # self is captured from the end of the function, so it may have 0 dim
        shape = self.get_size()
        ndim = len(shape)
        indirect_idx = list(idx)
        indirect_idx[dim] = ops.indirect_indexing(
            index_loader(idx), 1 if ndim == 0 else shape[dim], wrap_neg=False
        )
        return indirect_idx

    def fn(idx):
        if src_loader:
            return src_loader(idx)
        else:
            # src is a scalar
            # pyrefly: ignore [bad-argument-type]
            return ops.constant(src, self.get_dtype())

    def backend_reduce_str(reduce):
        if reduce == "sum":
            return "atomic_add"
        else:
            # TODO: Need to support more reduction type
            if reduce is not None:
                raise AssertionError("expected: reduce is None")
            return None

    device = self.get_device()
    if device is None:
        raise AssertionError("expected: device is not None")

    if not include_self:
        # zero out the corresponding elements first
        zero_out = ir.Scatter(
            device=device,
            dtype=self.get_dtype(),
            inner_fn=lambda index: ops.constant(0, self.get_dtype()),
            ranges=index.get_size(),
            output_indexer=output_indexer,
            scatter_mode=None,
        )
        buffer = ir.ComputedBuffer(
            name=None,
            layout=ir.MutationLayoutSHOULDREMOVE(self),
            data=zero_out,
        )
        buffer.name = V.graph.register_buffer(buffer)
        V.graph.register_operation(buffer)

    # self[index[i][j][k]][j][k] += src[i][j][k]  # if dim == 0
    # self[i][index[i][j][k]][k] += src[i][j][k]  # if dim == 1
    # self[i][j][index[i][j][k]] += src[i][j][k]  # if dim == 2
    scatter = ir.Scatter(
        device=device,
        dtype=self.get_dtype(),
        inner_fn=fn,
        ranges=index.get_size(),
        output_indexer=output_indexer,
        scatter_mode=backend_reduce_str(reduce),
    )
    buffer = ir.ComputedBuffer(
        name=None,
        layout=ir.MutationLayoutSHOULDREMOVE(self),
        data=scatter,
    )
    buffer.name = V.graph.register_buffer(buffer)
    V.graph.register_operation(buffer)

    if ndim == 0:
        self = view(self, [])
    return self


def upsample_nearestnd(
    x,
    output_size,
    scales_x: tuple[float | None, ...],
    n: int = 2,
    exact: bool = False,
):
    x.realize_hint()  # elements are reused
    x_loader = x.make_loader()
    i_sizes = x.get_size()[-n:]
    batch = x.get_size()[:-n]
    i_sizes = [V.graph.sizevars.guard_int(i) for i in i_sizes]

    if len(scales_x) != n:
        raise AssertionError("expected: len(scales_x) == n")
    o_sizes = output_size

    inv_scales = [i / o for i, o in zip(i_sizes, o_sizes)]
    for i, scale in enumerate(scales_x):
        if scale is not None:
            inv_scales[i] = 1.0 / scale

    def scale_fn(x, scale, size):
        # Nearest Exact: input_index = round(scale * (output_index + 0.5) - 0.5)
        #                            = floor(scale * (output_index + 0.5))
        # Nearest: input_index = floor(scale * output_index)
        x = ops.index_expr(x, torch.float32)
        if exact:
            x = ops.add(x, ops.constant(0.5, torch.float32))
        x = ops.mul(x, ops.constant(scale, torch.float32))
        x = ops.to_dtype(x, torch.int32)
        return ops.indirect_indexing(x, size, check=False)

    def fn(idx):
        x = idx[-n:]
        b = idx[:-n]
        return x_loader(
            [*b, *[scale_fn(i, s, size) for i, s, size in zip(x, inv_scales, i_sizes)]]
        )

    return Pointwise.create(
        device=x.get_device(),
        dtype=x.get_dtype(),
        inner_fn=fn,
        ranges=[*batch, *o_sizes],
    )


@register_lowering(aten.upsample_nearest1d.default)
def upsample_nearest1d(x, output_size, scales: float | None = None):
    return upsample_nearestnd(x, output_size, (scales,), n=1)


@register_lowering(aten._upsample_nearest_exact1d.default)
def _upsample_nearest_exact1d(x, output_size, scales: float | None = None):
    return upsample_nearestnd(x, output_size, (scales,), n=1, exact=True)


@register_lowering(aten.upsample_nearest2d.default)
def upsample_nearest2d(
    x, output_size, scales_h: float | None = None, scales_w: float | None = None
):
    return upsample_nearestnd(x, output_size, (scales_h, scales_w), n=2)


@register_lowering(aten._upsample_nearest_exact2d.default)
def _upsample_nearest_exact2d(
    x, output_size, scales_h: float | None = None, scales_w: float | None = None
):
    return upsample_nearestnd(x, output_size, (scales_h, scales_w), n=2, exact=True)


@register_lowering(aten.upsample_nearest3d.default)
def upsample_nearest3d(
    x,
    output_size,
    scales_d: float | None = None,
    scales_h: float | None = None,
    scales_w: float | None = None,
):
    return upsample_nearestnd(x, output_size, (scales_d, scales_h, scales_w), n=3)


@register_lowering(aten._upsample_nearest_exact3d.default)
def _upsample_nearest_exact3d(
    x,
    output_size,
    scales_d: float | None = None,
    scales_h: float | None = None,
    scales_w: float | None = None,
):
    return upsample_nearestnd(
        x, output_size, (scales_d, scales_h, scales_w), n=3, exact=True
    )


def _create_constants(*args, dtype):
    return tuple(ops.constant(a, dtype) for a in args)


@register_lowering(prims.rev.default)
def rev(x, dims):
    # note - dims pre-canonicalized
    x_loader = x.make_loader()
    sizes = x.get_size()

    def loader(idx):
        idx = list(idx)
        if len(idx) != len(sizes):
            raise AssertionError("expected: len(idx) == len(sizes)")
        for dim in dims:
            idx[dim] = (sizes[dim] - 1) - idx[dim]

        return x_loader(idx)

    return Pointwise.create(
        device=x.get_device(),
        dtype=x.get_dtype(),
        inner_fn=loader,
        ranges=sizes,
    )


def inplace_constant_pad_nd(
    x: TensorBox, padding: Sequence[int], fill_value: float
) -> TensorBox | None:
    """
    This optimization changes the semantics of padding from 'clone'
    style to 'view' style.

    Thanks to functionalization, this change can still maintain numerical
    correctness.
    """

    def _padding_can_be_fused():
        """
        Conservatively check if padding can be fused with downstream op.
        1. if the downstream op is a sum, then there is little benefit to
           do inplace padding
        2. if the downstream op is a matmul, doing inplace padding can
           save membw.
        """
        current_node = V.graph.current_node
        if current_node is None:
            return True  # be conservative
        users = tuple(current_node.users)
        if len(users) == 1 and users[0].target in (
            aten.mm.default,
            aten.addmm.default,
        ):
            return False

        return True  # be conservative

    if _padding_can_be_fused():
        return None

    # Only handle 2D case for now
    if len(padding) != 4 or len(x.get_size()) != 2:
        return None

    # No harm to realize since we already know that
    # the op can not be fused into the single user.
    # It need to be realized later anyways.
    x.realize()

    # If x is a view (e.g. a SliceView), realizing it just realizing the
    # underlying storage. x itself is still a view.
    if (
        not isinstance(x, ir.TensorBox)
        or not isinstance(x.data, ir.StorageBox)
        or not (
            isinstance(x.data.data, ir.ComputedBuffer)
            or (
                config.can_inplace_pad_graph_input
                and isinstance(x.data.data, ir.InputBuffer)
            )
        )
        or not x.data.data.name
    ):
        return None
    x.freeze_layout()

    _, layout = ir.as_storage_and_layout(x)
    strides = layout.stride
    if strides[1] != 1:
        return None

    if padding[0] != 0 or padding[2] != 0 or padding[3] != 0:
        return None

    npad = padding[1]
    if not V.graph.sizevars.statically_known_gt(npad, 0):
        return None

    stride0 = strides[0]
    rowsize = layout.size[1]

    if stride0 < rowsize + npad:
        return None

    bufname = x.data.data.name
    padded_size = [layout.size[0], layout.size[1] + npad]
    V.graph.buffer_to_padded_size[bufname] = padded_size
    resized_x = as_strided(
        x,
        padded_size,
        layout.stride,
        layout.offset,
        storage_offset_relative_to_input_storage=False,
    )

    sliced_x = slice_(resized_x, dim=1, start=rowsize, end=rowsize + npad, clamp=False)
    fill_(sliced_x, fill_value)

    counters["inductor"]["inplace_padding"] += 1
    return resized_x


def _pad_as_cat(
    x: TensorBox, padding: Sequence[int], fill_value: float
) -> TensorBox | None:
    """Decompose right-pad into cat([x, fill], dim) and delegate to cat lowering.

    The cat lowering already has heuristics for choosing between pointwise_cat
    (fusion) and ConcatKernel (memory planning / zero-copy).  By routing through
    cat() we reuse those heuristics rather than duplicating them here.
    """
    # Bail out for symbolic padding, dynamic shapes
    if not all(isinstance(p, int) for p in padding):
        return None

    sizes = x.get_size()
    ndim = len(sizes)
    pad_pairs = list(zip(padding[::2], padding[1::2]))

    # Only support single-dimension right-pad
    pad_dim = None
    pad_amount = None
    for i, (left, right) in enumerate(pad_pairs):
        if left != 0:
            return None
        if right > 0:
            if pad_dim is not None:
                return None  # multi-dim pad
            pad_dim = ndim - 1 - i  # padding format is reversed dim order
            pad_amount = right
        elif right < 0:
            return None  # trim, not pad

    if pad_dim is None:
        return None

    # CPU cat always uses ConcatKernel (no pointwise_cat), which adds
    # extra kernel launches for the fill.  Skip pad-as-cat on CPU.
    device = x.get_device()
    if device is not None and device.type == "cpu":
        return None

    # Build the fill tensor for the padding region
    pad_shape = list(sizes)
    pad_shape[pad_dim] = pad_amount
    dtype = x.get_dtype()
    fill_value_typed = dtype_to_type(dtype)(fill_value)
    pad_tensor = tensor_constructor(fill_value_typed)(
        pad_shape, dtype=dtype, device=device
    )

    counters["inductor"]["pad_rewritten_as_cat"] += 1
    return cat([x, pad_tensor], pad_dim)


@register_lowering(aten.constant_pad_nd, type_promotion_kind=None)
def constant_pad_nd(x, padding, fill_value=0):
    if len(padding) % 2 != 0:
        raise AssertionError("expected: (len(padding) % 2) == 0")
    if all(p == 0 for p in padding):
        return clone(x)

    if config.inplace_padding:
        out = inplace_constant_pad_nd(x, padding, fill_value)
        if out:
            return out
            # fall through if can not inplace the padding

    out = _pad_as_cat(x, padding, fill_value)
    if out is not None:
        return out

    sizes = x.get_size()

    bounds = list(reversed(list(zip(padding[::2], padding[1::2]))))
    n = len(sizes) - len(bounds)

    # if padding is a complicated expression, hoist it
    bounds_precomp: list[tuple[sympy.Symbol, Any]] = []
    for l, h in bounds:
        bounds_precomp.append((V.graph.sizevars.lookup_precomputed_size(l), h))  # type: ignore[arg-type]

    output_size = list(sizes[:n])
    mask_sizes = []
    for (low, high), size in zip(bounds, sizes[n:]):
        mask_sizes.append(size)
        output_size.append(sympy.expand(size + low + high))
    if len(output_size) != len(sizes):
        raise AssertionError("expected: len(output_size) == len(sizes)")
    fill_value = dtype_to_type(x.get_dtype())(fill_value)

    def mask(index):
        mask = []
        for idx, (low, high), length in zip(index[n:], bounds, mask_sizes):
            if low != 0:
                mask.append(range_mask_low(idx, 0))
            if high != 0:
                mask.append(range_mask_high(idx, length))
        mask = functools.reduce(ops.and_, mask)
        return ops.masked(mask, lambda: x_loader(index), fill_value)

    def offset_fn(index):
        new_index = list(index[:n])
        for idx, (low, _high) in zip(index[n:], bounds_precomp):
            new_index.append(idx - low)
        if len(new_index) != len(index):
            raise AssertionError("expected: len(new_index) == len(index)")
        return mask(new_index)

    x_loader = x.make_loader()
    return Pointwise.create(
        device=x.get_device(),
        dtype=x.get_dtype(),
        inner_fn=offset_fn,
        ranges=output_size,
    )


def range_mask_low(i: sympy.Expr, low: sympy.Expr | int):
    return ops.ge(
        ops.index_expr(i, torch.int64),
        ops.index_expr(sympy.Integer(low), torch.int64),
    )


def range_mask_high(i: sympy.Expr, high: sympy.Expr):
    return ops.lt(
        ops.index_expr(i, torch.int64),
        ops.index_expr(high, torch.int64),
    )


def range_mask(i: sympy.Expr, high: sympy.Expr, low: sympy.Expr):
    return ops.and_(
        range_mask_low(i, low),
        range_mask_high(i, high),
    )


def constant_boundary_condition(
    x, fill_value, padding=None, pad_fill_value=1.0, dim=None
):
    h = x.get_size()[-dim:]
    x_loader = x.make_loader()
    # pyrefly: ignore [unsupported-operation]
    padding_h = padding or [0] * dim

    def load(index):
        prefix = index[:-dim]
        ih = index[-dim:]

        mask = functools.reduce(
            ops.and_,
            # pyrefly: ignore [bad-argument-type, no-matching-overload]
            [range_mask(ih[i], h[i] + padding_h[i], -padding_h[i]) for i in range(dim)],
        )
        return (
            ops.masked(
                mask,
                lambda: constant_boundary_condition(x, pad_fill_value, dim=dim)(
                    [*prefix, *ih]
                ),
                fill_value,
            )
            if padding
            else ops.masked(mask, lambda: x_loader([*prefix, *ih]), fill_value)
        )

    return load


def pooling_size(x, i, kernel_size, stride, padding, ceil_mode, *, dilation=None):
    if dilation is None:
        dilation = [1] * len(padding)

    x_out = FloorDiv(
        x + 2 * padding[i] - dilation[i] * (kernel_size[i] - 1) + (stride[i] - 1),
        stride[i],
    )

    if ceil_mode:
        x_alt = FloorDiv(
            x
            + 2 * padding[i]
            - dilation[i] * (kernel_size[i] - 1)
            + 2 * (stride[i] - 1),
            stride[i],
        )
        if V.graph.sizevars.guard_or_false(
            sympy.Ge((x_alt - 1) * stride[i] - x - padding[i], 0)
        ):
            # Sliding windows must start within the input or left padding
            x_alt -= 1  # type: ignore[assignment]
        if V.graph.sizevars.guard_or_false(sympy.Eq(x_out, x_alt)):
            # ceil mode is actually a no-op, lets guard on that
            ceil_mode = False
        else:
            x_out = x_alt
    return x_out, ceil_mode


def should_fallback_max_pool_with_indices(kernel_size, *, n_dim):
    kernel_size = pad_listlike(kernel_size, n_dim)
    window_size = functools.reduce(operator.mul, kernel_size)
    return window_size > 25


def max_pool_checks(
    x, kernel_size, stride, padding, dilation, n_dim, *, assert_fallback=None
):
    if padding == 0:
        padding = [0] * n_dim
    if dilation == 1:
        dilation = [1] * n_dim
    if not stride:
        stride = kernel_size

    kernel_size = pad_listlike(kernel_size, n_dim)
    stride = pad_listlike(stride, n_dim)
    padding = pad_listlike(padding, n_dim)
    dilation = pad_listlike(dilation, n_dim)

    if not (isinstance(x, TensorBox)):
        raise AssertionError("expected: isinstance(x, TensorBox)")
    if len(kernel_size) != n_dim:
        raise AssertionError("expected: len(kernel_size) == n_dim")
    if len(stride) != n_dim:
        raise AssertionError("expected: len(stride) == n_dim")
    if len(padding) != n_dim:
        raise AssertionError("expected: len(padding) == n_dim")
    if len(dilation) != n_dim:
        raise AssertionError("expected: len(dilation) == n_dim")
    if len(x.get_size()) not in (n_dim + 1, n_dim + 2):
        raise AssertionError("expected: len(x.get_size()) in (n_dim + 1, n_dim + 2)")

    use_fallback = should_fallback_max_pool_with_indices(kernel_size, n_dim=n_dim)
    if assert_fallback is not None:
        if use_fallback != assert_fallback:
            raise AssertionError("expected: use_fallback == assert_fallback")

    return kernel_size, stride, padding, dilation, use_fallback


def _pool_argmax_inner_fn(x, kernel_size, inner_fn):
    # Loop reordering runs after lowering and may permute the reduction ranges, so
    # the offset is returned as an explicit row-major index into the window.
    supports_logical_index_argreduce = (
        is_triton(x)
        or ir.get_device_type(x) == "mps"
        or (ir.get_device_type(x) == "cpu" and config.cpu_backend == "cpp")
    )
    if len(kernel_size) == 1 or not supports_logical_index_argreduce:
        return inner_fn

    def inner_fn_with_index(idx, reduction_idx):
        logical_index = inductor_prims._flatten_index(reduction_idx, kernel_size)
        return inner_fn(idx, reduction_idx), ops.index_expr(logical_index, torch.int64)

    return inner_fn_with_index


def _max_pool_with_offsets(
    x,
    kernel_size,
    stride,
    padding,
    dilation,
    ceil_mode,
    *,
    n_dim,
):
    x.realize_hint()
    batch = x.shape[:-n_dim]
    dhw = x.shape[-n_dim:]

    dhw_out, ceil_mode = zip(
        *[
            pooling_size(
                dhw[d], d, kernel_size, stride, padding, ceil_mode, dilation=dilation
            )
            for d in range(n_dim)
        ]
    )

    dtype = x.dtype
    min_value = (
        False
        if dtype is torch.bool
        else (float("-inf") if dtype.is_floating_point else torch.iinfo(dtype).min)
    )

    new_size = list(batch) + list(dhw_out)
    if any(padding) or any(ceil_mode) or any(d > 1 for d in dilation):
        x_loader = constant_boundary_condition(x, min_value, dim=n_dim)
    else:
        x_loader = x.make_loader()

    def fn_inner(idx, reduction_idx):
        prefix = idx[:-n_dim]
        bh = idx[-n_dim:]
        ih = [
            (bh[i] * stride[i]) + (reduction_idx[i] * dilation[i]) - padding[i]
            for i in range(n_dim)
        ]
        return x_loader([*prefix, *ih])

    result = Reduction.create(
        reduction_type="max",
        input_node=x,
        device=x.get_device(),
        dst_dtype=dtype,
        src_dtype=dtype,
        inner_fn=fn_inner,
        ranges=new_size,
        reduction_ranges=kernel_size,
    )
    offsets = Reduction.create(
        reduction_type="argmax",
        input_node=x,
        device=x.get_device(),
        dst_dtype=torch.int64,
        src_dtype=dtype,
        inner_fn=_pool_argmax_inner_fn(x, kernel_size, fn_inner),
        ranges=new_size,
        reduction_ranges=kernel_size,
    )
    if isinstance(result.data.data, Reduction):  # type: ignore[attr-defined, union-attr]
        # Only realize if reduction isn't unrolled
        result.realize()
    if isinstance(offsets.data.data, Reduction):  # type: ignore[attr-defined, union-attr]
        # Only realize if reduction isn't unrolled
        offsets.realize()

    return result, offsets


@register_lowering(prims._low_memory_max_pool_with_offsets, type_promotion_kind=None)
def _low_memory_max_pool_with_offsets(
    x,
    kernel_size,
    stride,
    padding,
    dilation,
    ceil_mode=False,
):
    n_dim = len(kernel_size)

    # assert we are not on a fallback path, the inductor decomp should have guaranteed this
    kernel_size, stride, padding, dilation, _ = max_pool_checks(
        x,
        kernel_size,
        stride,
        padding,
        dilation,
        n_dim,
        assert_fallback=False,
    )

    with config.patch(unroll_reductions_threshold=25):
        result, offsets = _max_pool_with_offsets(
            x,
            kernel_size,
            stride,
            padding,
            dilation,
            ceil_mode,
            n_dim=n_dim,
        )
        return result, to_dtype(offsets, torch.int8)


def _pool_offsets_to_indices(
    offsets: TensorBox,
    kernel_size: Sequence[int | torch.SymInt],
    input_size: Sequence[int | torch.SymInt],
    increments_to_index: Callable[
        [Sequence[int | torch.SymInt], Sequence[int | torch.SymInt]],
        torch._inductor.virtualized.OpsValue,
    ],
) -> TensorBox:
    n_dim = len(kernel_size)
    offsets_loader = offsets.make_loader()
    window_size = sympy.sympify(functools.reduce(operator.mul, kernel_size))

    def offsets_to_indices(idx):
        offset = offsets_loader(idx)
        offset_sympy = ops.indirect_indexing(offset, window_size)
        reduction_idx = inductor_prims._flattened_index_to_nd(offset_sympy, kernel_size)
        idhw = increments_to_index(idx, reduction_idx)
        return ops.index_expr(
            inductor_prims._flatten_index(idhw, input_size[-n_dim:]), torch.int64
        )

    indices = Pointwise.create(
        device=offsets.get_device(),
        dtype=torch.int64,
        inner_fn=offsets_to_indices,
        ranges=offsets.get_size(),
    )
    return indices


@register_lowering(
    prims._low_memory_max_pool_offsets_to_indices, type_promotion_kind=None
)
def _low_memory_max_pool_offsets_to_indices(
    offsets, kernel_size, input_size, stride, padding, dilation
):
    # TODO: Generalize to other max pooling flavors
    n_dim = len(kernel_size)

    def increments_to_index(idx, reduction_idx):
        bh = idx[-n_dim:]
        return [
            (bh[i] * stride[i]) + (reduction_idx[i] * dilation[i]) - padding[i]
            for i in range(n_dim)
        ]

    return _pool_offsets_to_indices(
        offsets, kernel_size, input_size, increments_to_index
    )


def _max_pool_with_indices(
    x,
    kernel_size,
    stride,
    padding,
    dilation,
    ceil_mode,
    n_dim,
):
    kernel_size, stride, padding, dilation, _ = max_pool_checks(
        x, kernel_size, stride, padding, dilation, n_dim=n_dim
    )

    out, offsets = _max_pool_with_offsets(
        x, kernel_size, stride, padding, dilation, ceil_mode, n_dim=n_dim
    )

    indices = _low_memory_max_pool_offsets_to_indices(
        offsets,
        kernel_size,
        x.shape[-n_dim:],
        stride,
        padding,
        dilation,
    )

    return out, indices


# Fallback when we do not decompose to the low-memory path.
@register_lowering(aten.max_pool2d_with_indices, type_promotion_kind=None)
def max_pool2d_with_indices(
    x,
    kernel_size,
    stride=None,
    padding=0,
    dilation=1,
    ceil_mode=False,
):
    return _max_pool_with_indices(
        x, kernel_size, stride, padding, dilation, ceil_mode, n_dim=2
    )


# Fallback when we do not decompose to the low-memory path.
@register_lowering(aten.max_pool3d_with_indices, type_promotion_kind=None)
def max_pool3d_with_indices(
    x,
    kernel_size,
    stride=None,
    padding=0,
    dilation=1,
    ceil_mode=False,
):
    return _max_pool_with_indices(
        x, kernel_size, stride, padding, dilation, ceil_mode, n_dim=3
    )


fallback_max_pool2d_with_indices_backward = fallback_handler(
    aten.max_pool2d_with_indices_backward.default,
    add_to_fallback_set=False,
)


@register_lowering(aten.max_pool2d_with_indices_backward, type_promotion_kind=None)
def max_pool2d_with_indices_backward(
    grad_output, x, kernel_size, stride, padding, dilation, ceil_mode, indices
):
    if x.get_device().type == "xpu":
        return fallback_max_pool2d_with_indices_backward(
            grad_output, x, kernel_size, stride, padding, dilation, ceil_mode, indices
        )

    if padding == 0:
        padding = [0, 0]
    if dilation == 1:
        dilation = [1, 1]
    if not stride:
        stride = kernel_size

    if not (isinstance(x, TensorBox)):
        raise AssertionError("expected: isinstance(x, TensorBox)")
    if len(kernel_size) != 2:
        raise AssertionError("expected: len(kernel_size) == 2")
    if len(stride) != 2:
        raise AssertionError("expected: len(stride) == 2")
    if len(padding) != 2:
        raise AssertionError("expected: len(padding) == 2")
    if len(dilation) != 2:
        raise AssertionError("expected: len(dilation) == 2")
    if len(x.get_size()) not in (3, 4):
        raise AssertionError("expected: len(x.get_size()) in (3, 4)")

    # we will read this many times, so make sure it is computed
    grad_output.realize_hint()
    gO_stride = grad_output.maybe_get_stride()
    x_stride: Sequence[Any] | None
    if isinstance(x, TensorBox) and isinstance(x.data.data, Pointwise):  # type: ignore[attr-defined]
        data = x.data.data  # type: ignore[attr-defined]
        device = data.get_device()
        if device is None:
            raise AssertionError("expected: device is not None")
        x_buffer = ir.ComputedBuffer(
            name=None,
            layout=ir.FlexibleLayout(
                device=device,
                dtype=data.get_dtype(),
                size=data.get_size(),
            ),
            data=data,
        )
        x_buffer.decide_layout()
        x_stride = x_buffer.get_stride()
    else:
        x_stride = x.maybe_get_stride()

    is_channels_last = (x_stride is not None and x_stride[1] == 1) or (
        gO_stride is not None and gO_stride[1] == 1
    )
    if any(d != 1 for d in dilation):
        # dilation NYI
        return fallback_max_pool2d_with_indices_backward(
            grad_output, x, kernel_size, stride, padding, dilation, ceil_mode, indices
        )

    *_batch, _height, width = x.get_size()
    *_, pooled_height, pooled_width = grad_output.get_size()

    indices_loader = indices.make_loader()
    grad_loader = grad_output.make_loader()
    new_size = list(x.get_size())

    h_window_size = max(
        max(FloorDiv(h, stride[0]) - max(0, FloorDiv(h - kernel_size[0], stride[0])), 1)
        for h in range(kernel_size[0] * 2)
    )
    w_window_size = max(
        max(FloorDiv(w, stride[1]) - max(0, FloorDiv(w - kernel_size[1], stride[1])), 1)
        for w in range(kernel_size[1] * 2)
    )

    window_size = h_window_size * w_window_size

    if window_size > 25:
        # Kernel size too big. Results in hard-to-optimize Triton code. Use fallback.
        return fallback_max_pool2d_with_indices_backward(
            grad_output, x, kernel_size, stride, padding, dilation, ceil_mode, indices
        )

    indices_size = indices.get_size()

    def fn(idx):
        *prefix, h, w = idx
        index_test = ops.index_expr(h * width + w, torch.int32)
        h = h + padding[0]
        w = w + padding[1]
        phstart = ops.index_expr(
            FloorDiv(h - kernel_size[0] + stride[0], stride[0]), torch.int32
        )
        pwstart = ops.index_expr(
            FloorDiv(w - kernel_size[1] + stride[1], stride[1]), torch.int32
        )
        phend = ops.index_expr(FloorDiv(h, stride[0]) + 1, torch.int32)
        pwend = ops.index_expr(FloorDiv(w, stride[1]) + 1, torch.int32)

        phstart = ops.maximum(phstart, ops.constant(0, torch.int32))
        pwstart = ops.maximum(pwstart, ops.constant(0, torch.int32))
        phend = ops.minimum(phend, ops.index_expr(pooled_height, torch.int32))
        pwend = ops.minimum(pwend, ops.index_expr(pooled_width, torch.int32))

        gradient = None
        for ph_ in range(h_window_size):
            for pw_ in range(w_window_size):
                ph = ops.add(phstart, ops.constant(ph_, torch.int32))
                pw = ops.add(pwstart, ops.constant(pw_, torch.int32))
                grad_index = [
                    *prefix,
                    ops.indirect_indexing(
                        ops.minimum(ph, ops.sub(phend, ops.constant(1, torch.int32))),
                        indices_size[-2],
                        check=False,
                    ),
                    ops.indirect_indexing(
                        ops.minimum(pw, ops.sub(pwend, ops.constant(1, torch.int32))),
                        indices_size[-1],
                        check=False,
                    ),
                ]

                index_actual = indices_loader(grad_index)
                grad_part = grad_loader(grad_index)
                check = ops.eq(index_actual, index_test)

                if gradient is None:
                    # don't need mask for 0, 0
                    gradient = ops.where(
                        check, grad_part, ops.constant(0.0, torch.float32)
                    )
                else:
                    mask = ops.and_(
                        ops.and_(
                            ops.lt(ph, phend),
                            ops.lt(pw, pwend),
                        ),
                        check,
                    )
                    gradient = ops.where(mask, ops.add(gradient, grad_part), gradient)
        if gradient is None:
            raise AssertionError("expected: gradient is not None")
        return gradient

    out = Pointwise.create(
        device=grad_output.get_device(),
        dtype=grad_output.get_dtype(),
        inner_fn=fn,
        ranges=new_size,
    )
    if is_channels_last:
        return ir.ExternKernel.require_channels_last(out)
    else:
        return out


def pad_adaptive_loader(x, pad_val=0.0):
    x_loader = x.make_loader()

    def load(prefix, increments, start_indices, end_indices):
        ih, iw = increments
        h_start_index, w_start_index = start_indices
        h_end_index, w_end_index = end_indices

        mask = ops.and_(
            ops.lt(
                ops.index_expr(h_start_index + ih, torch.int64),
                ops.index_expr(h_end_index, torch.int64),
            ),
            ops.lt(
                ops.index_expr(w_start_index + iw, torch.int64),
                ops.index_expr(w_end_index, torch.int64),
            ),
        )

        return ops.masked(
            mask,
            lambda: x_loader([*prefix, h_start_index + ih, w_start_index + iw]),
            pad_val,
        )

    return load


def _adaptive_pooling_start_index(index, out_dim, inp_dim):
    return FloorDiv(index * inp_dim, out_dim)


def _adaptive_pooling_end_index(index, out_dim, inp_dim):
    return FloorDiv((index + 1) * inp_dim + out_dim - 1, out_dim)


def compute_indices_adaptive_pooling(start_index, end_index, h_in, w_in, h_out, w_out):
    h_start_index = functools.partial(start_index, out_dim=h_out, inp_dim=h_in)
    h_end_index = functools.partial(end_index, out_dim=h_out, inp_dim=h_in)

    w_start_index = functools.partial(start_index, out_dim=w_out, inp_dim=w_in)
    w_end_index = functools.partial(end_index, out_dim=w_out, inp_dim=w_in)

    return h_start_index, h_end_index, w_start_index, w_end_index


def _adaptive_pooling_fn(
    start_index, end_index, kernel_maxes, in_sizes, out_sizes, pooling_fn
):
    h_in, w_in = in_sizes
    h_out, w_out = out_sizes

    (
        h_start_index_fn,
        h_end_index_fn,
        w_start_index_fn,
        w_end_index_fn,
    ) = compute_indices_adaptive_pooling(
        start_index, end_index, h_in, w_in, h_out, w_out
    )

    def fn(idx, loader):
        *prefix, bh, bw = idx

        h_start_index = h_start_index_fn(bh)
        h_end_index = h_end_index_fn(bh)

        w_start_index = w_start_index_fn(bw)
        w_end_index = w_end_index_fn(bw)

        result = None
        for ih, iw in itertools.product(range(kernel_maxes[0]), range(kernel_maxes[1])):
            val = loader(
                prefix,
                [ih, iw],
                [h_start_index, w_start_index],
                [h_end_index, w_end_index],
            )
            if result is None:
                result = val
            else:
                result = pooling_fn(val, result)
        return result

    return fn


def _adaptive_pooling_fn_with_idx(
    start_index, end_index, kernel_maxes, in_sizes, out_sizes, pooling_fn
):
    h_in, w_in = in_sizes
    h_out, w_out = out_sizes

    (
        h_start_index_fn,
        h_end_index_fn,
        w_start_index_fn,
        w_end_index_fn,
    ) = compute_indices_adaptive_pooling(
        start_index, end_index, h_in, w_in, h_out, w_out
    )

    def fn(idx, loader):
        *prefix, bh, bw = idx

        h_start_index = h_start_index_fn(bh)
        h_end_index = h_end_index_fn(bh)

        w_start_index = w_start_index_fn(bw)
        w_end_index = w_end_index_fn(bw)

        maxval = None
        maxindex = None
        for ih, iw in itertools.product(range(kernel_maxes[0]), range(kernel_maxes[1])):
            val = loader(
                prefix,
                [ih, iw],
                [h_start_index, w_start_index],
                [h_end_index, w_end_index],
            )

            index = ops.index_expr(
                (h_start_index + ih) * w_in + w_start_index + iw, torch.int64
            )

            if maxindex is None:
                maxindex = index
            else:
                maxindex = ops.where(ops.gt(val, maxval), index, maxindex)

            if maxval is None:
                maxval = val
            else:
                maxval = pooling_fn(val, maxval)

        return maxindex

    return fn


fallback_adaptive_avg_pool2d = fallback_handler(
    aten._adaptive_avg_pool2d.default, add_to_fallback_set=False
)


@register_lowering(aten._adaptive_avg_pool2d)
def _adaptive_avg_pool2d(x, output_size):
    if not (isinstance(x, TensorBox)):
        raise AssertionError("expected: isinstance(x, TensorBox)")
    if len(output_size) != 2:
        raise AssertionError("expected: len(output_size) == 2")
    x.realize_hint()

    *batch, h_in, w_in = x.get_size()

    h_in = V.graph.sizevars.guard_int(h_in)
    w_in = V.graph.sizevars.guard_int(w_in)

    h_out, w_out = output_size

    if h_out == 0 or w_out == 0:
        o_size = [*batch, h_out, w_out]
        return empty(o_size, dtype=x.get_dtype(), device=x.get_device())

    if x.get_dtype() == torch.int64:
        # not supported in eager
        raise RuntimeError("'adaptive_avg_pool2d' not implemented for 'Long'")

    # no-op if the same input and output
    if h_in == h_out and w_in == w_out:
        return clone(x)

    if h_in % h_out == 0 and w_in % w_out == 0:
        kernel_size = [FloorDiv(h_in, h_out), FloorDiv(w_in, w_out)]
        return avg_pool2d(x, kernel_size)

    h_kernel_max = ceildiv((h_in + h_out - 1), h_out)
    w_kernel_max = ceildiv((w_in + w_out - 1), w_out)

    new_size = list(batch) + [h_out, w_out]
    dtype = x.get_dtype()

    window_size = h_kernel_max * w_kernel_max
    if V.graph.sizevars.guard_or_true(sympy.Gt(window_size, 25)):
        # Kernel size too big. Results in hard-to-optimize Triton code. Use fallback.
        return fallback_adaptive_avg_pool2d(x, output_size)

    h_kernel_max = V.graph.sizevars.guard_int(h_kernel_max)
    w_kernel_max = V.graph.sizevars.guard_int(w_kernel_max)

    fn_sum = _adaptive_pooling_fn(
        start_index=_adaptive_pooling_start_index,
        end_index=_adaptive_pooling_end_index,
        kernel_maxes=[h_kernel_max, w_kernel_max],
        in_sizes=[h_in, w_in],
        out_sizes=[h_out, w_out],
        pooling_fn=ops.add,
    )

    ones_loader = pad_adaptive_loader(ones_like(x))

    def fn(idx):
        return ops.truediv(
            fn_sum(idx, pad_adaptive_loader(x)), fn_sum(idx, ones_loader)
        )

    rv = Pointwise.create(
        device=x.get_device(),
        dtype=dtype,
        inner_fn=fn,
        ranges=new_size,
    )
    # TODO: should we force these to be realized?
    return rv


fallback_adaptive_avg_pool2d_backward = fallback_handler(
    aten._adaptive_avg_pool2d_backward.default, add_to_fallback_set=False
)


@register_lowering(aten._adaptive_avg_pool2d_backward, type_promotion_kind=None)
def _adaptive_avg_pool2d_backward(grad_output, x):
    if not isinstance(grad_output, TensorBox):
        raise AssertionError("expected: isinstance(grad_output, TensorBox)")
    if not isinstance(x, TensorBox):
        raise AssertionError("expected: isinstance(x, TensorBox)")
    if len(x.get_size()) not in (3, 4):
        raise AssertionError("expected: len(x.get_size()) in (3, 4)")

    grad_output.realize_hint()

    *_, height, width = x.get_size()
    *_, pooled_height, pooled_width = grad_output.get_size()
    new_size = list(x.get_size())
    dtype = x.get_dtype()

    if x.get_numel() == 0:
        return empty(new_size, dtype=dtype, device=grad_output.get_device())

    h_window_size = ceildiv(pooled_height + height - 1, height)
    w_window_size = ceildiv(pooled_width + width - 1, width)
    if V.graph.sizevars.statically_known_multiple_of(height, pooled_height):
        h_window_size = 1
    elif V.graph.sizevars.statically_known_multiple_of(pooled_height, height):
        h_window_size = pooled_height // height
    if V.graph.sizevars.statically_known_multiple_of(width, pooled_width):
        w_window_size = 1
    elif V.graph.sizevars.statically_known_multiple_of(pooled_width, width):
        w_window_size = pooled_width // width

    window_size = h_window_size * w_window_size
    if V.graph.sizevars.guard_or_true(sympy.Gt(window_size, 25)):
        # Kernel size too big. Results in hard-to-optimize Triton code. Use fallback.
        args, _ = require_dense(None, grad_output, x)
        return fallback_adaptive_avg_pool2d_backward(*args)

    # Only the unrolled overlap bounds need to be specialized.
    h_window_size = V.graph.sizevars.guard_int(h_window_size)
    w_window_size = V.graph.sizevars.guard_int(w_window_size)
    grad_loader = grad_output.make_loader()

    def round_to_input_dtype(value):
        if dtype == torch.float16:
            value = ops.to_dtype(value, dtype, use_compute_types=False)
            value = ops.to_dtype(value, dtype)
        return value

    def fn(idx):
        *prefix, h, w = idx
        # Invert the forward bounds to find pooled indices covering this pixel.
        pooled_h_start = _adaptive_pooling_start_index(h, height, pooled_height)
        pooled_w_start = _adaptive_pooling_start_index(w, width, pooled_width)
        pooled_h_end = ops.index_expr(
            _adaptive_pooling_end_index(h, height, pooled_height),
            torch.int64,
        )
        pooled_w_end = ops.index_expr(
            _adaptive_pooling_end_index(w, width, pooled_width),
            torch.int64,
        )
        gradient = None

        for h_offset in range(h_window_size):
            for w_offset in range(w_window_size):
                pooled_h_expr = pooled_h_start + h_offset
                pooled_w_expr = pooled_w_start + w_offset
                pooled_h = ops.index_expr(pooled_h_expr, torch.int64)
                pooled_w = ops.index_expr(pooled_w_expr, torch.int64)
                mask = ops.and_(
                    ops.lt(pooled_h, pooled_h_end), ops.lt(pooled_w, pooled_w_end)
                )
                grad_value = ops.masked(
                    mask,
                    lambda: grad_loader([*prefix, pooled_h_expr, pooled_w_expr]),
                    0.0,
                )

                region_h = ops.index_expr(
                    _adaptive_pooling_end_index(pooled_h_expr, pooled_height, height)
                    - _adaptive_pooling_start_index(
                        pooled_h_expr, pooled_height, height
                    ),
                    torch.int64,
                )
                region_w = ops.index_expr(
                    _adaptive_pooling_end_index(pooled_w_expr, pooled_width, width)
                    - _adaptive_pooling_start_index(pooled_w_expr, pooled_width, width),
                    torch.int64,
                )
                # Eager rounds each division and accumulation to the input dtype.
                contribution = round_to_input_dtype(
                    ops.truediv(grad_value, round_to_input_dtype(region_h))
                )
                contribution = round_to_input_dtype(
                    ops.truediv(contribution, round_to_input_dtype(region_w))
                )
                if gradient is None:
                    gradient = contribution
                else:
                    gradient = round_to_input_dtype(ops.add(gradient, contribution))

        if gradient is None:
            raise AssertionError("expected: gradient is not None")
        return gradient

    return Pointwise.create(
        device=grad_output.get_device(),
        dtype=dtype,
        inner_fn=fn,
        ranges=new_size,
    )


fallback_adaptive_max_pool2d = fallback_handler(
    aten.adaptive_max_pool2d.default, add_to_fallback_set=False
)


@register_lowering(aten.adaptive_max_pool2d)
def adaptive_max_pool2d(x, output_size):
    if x.get_dtype() == torch.int64:
        # not supported in eager
        raise RuntimeError("adaptive_max_pool2d not implemented for Long")
    if not (isinstance(x, TensorBox)):
        raise AssertionError("expected: isinstance(x, TensorBox)")
    if len(output_size) != 2:
        raise AssertionError("expected: len(output_size) == 2")
    x.realize_hint()

    *batch, h_in, w_in = x.get_size()

    h_in = V.graph.sizevars.guard_int(h_in)
    w_in = V.graph.sizevars.guard_int(w_in)

    h_out, w_out = output_size

    if h_out == 0 or w_out == 0:
        o_size = [*batch, h_out, w_out]
        return empty(o_size, dtype=x.get_dtype(), device=x.get_device()), empty(
            o_size, dtype=torch.int64, device=x.get_device()
        )

    if h_in % h_out == 0 and w_in % w_out == 0:
        # This is handled by a decomposition
        raise ValueError

    h_kernel_max = ceildiv((h_in + h_out - 1), h_out)
    w_kernel_max = ceildiv((w_in + w_out - 1), w_out)

    new_size = list(batch) + [h_out, w_out]
    dtype = x.get_dtype()

    window_size = h_kernel_max * w_kernel_max
    if window_size > 25:
        # Kernel size too big. Results in hard-to-optimize Triton code. Use fallback.
        return fallback_adaptive_max_pool2d(x, output_size)

    inner_func_max_val = _adaptive_pooling_fn(
        start_index=_adaptive_pooling_start_index,
        end_index=_adaptive_pooling_end_index,
        kernel_maxes=[h_kernel_max, w_kernel_max],
        in_sizes=[h_in, w_in],
        out_sizes=[h_out, w_out],
        pooling_fn=ops.maximum,
    )

    inner_func_max_idx = _adaptive_pooling_fn_with_idx(
        start_index=_adaptive_pooling_start_index,
        end_index=_adaptive_pooling_end_index,
        kernel_maxes=[h_kernel_max, w_kernel_max],
        in_sizes=[h_in, w_in],
        out_sizes=[h_out, w_out],
        pooling_fn=ops.maximum,
    )

    def inner_fn_max_val(idx):
        return inner_func_max_val(idx, pad_adaptive_loader(x, float("-inf")))

    def inner_fn_max_idx(idx):
        return inner_func_max_idx(idx, pad_adaptive_loader(x, float("-inf")))

    rv = Pointwise.create(
        device=x.get_device(),
        dtype=dtype,
        inner_fn=inner_fn_max_val,
        ranges=new_size,
    )
    ri = Pointwise.create(
        device=x.get_device(),
        dtype=torch.int64,
        inner_fn=inner_fn_max_idx,
        ranges=new_size,
    )
    return rv, ri


def _fractional_pooling_offsets(samples, in_sz, out_sz, kernel_sz, dim, ndims):
    out_sz = out_sz[dim]
    in_sz = in_sz[dim]
    kernel_sz = kernel_sz[dim]
    samples_loader = samples.make_loader()

    def load(prefix, i):
        # Handle indexing for samples tensor correctly for different input dimensions
        # samples tensor always has shape (N, C, 2) for fractional_max_pool2d where:
        # - N=1 for 3D inputs (C,H,W), N=batch_size for 4D inputs (N,C,H,W)
        # - C=num_channels
        # - 2 for the two spatial dimensions (height, width)
        samples_shape = samples.get_size()

        if len(samples_shape) == 3:  # Expected: (N, C, 2)
            if len(prefix) == 1:
                # 3D input case: prefix=(channel,), samples=(1, C, 2)
                # Access: samples[0, channel, dim]
                sample = samples_loader([0, prefix[0], ndims - 1 - dim])
            elif len(prefix) >= 2:
                # 4D+ input case: prefix=(batch, channel, ...), samples=(batch, C, 2)
                # Access: samples[batch, channel, dim]
                sample = samples_loader([prefix[0], prefix[1], ndims - 1 - dim])
            else:
                # Edge case - shouldn't happen for valid fractional pooling
                sample = samples_loader([0, 0, ndims - 1 - dim])
        else:
            # Fallback for unexpected tensor shapes
            sample = samples_loader([*prefix, ndims - 1 - dim])
        i_expr = ops.index_expr(i, samples.get_dtype())
        diff = ops.index_expr(in_sz - kernel_sz, torch.int64)
        out_sz_expr = ops.index_expr(out_sz - 1, torch.int64)
        alpha = ops.truediv(
            ops.to_dtype(diff, torch.float64), ops.to_dtype(out_sz_expr, torch.float64)
        )
        alpha = ops.where(ops.eq(out_sz_expr, 0), 0, alpha)
        seq_i = ops.trunc((i_expr + sample) * alpha) - ops.trunc(sample * alpha)
        seq_i = ops.to_dtype(seq_i, torch.int64)
        mask = ops.lt(i_expr, out_sz_expr)
        return ops.indirect_indexing(ops.where(mask, seq_i, diff), sympy.sympify(in_sz))

    return load


@register_lowering(aten.fractional_max_pool2d)
def fractional_max_pool2d(x, kernel_size, output_size, random_samples):
    return _fractional_max_pool(x, kernel_size, output_size, random_samples, n_dim=2)


@register_lowering(aten.fractional_max_pool3d)
def fractional_max_pool3d(x, kernel_size, output_size, random_samples):
    return _fractional_max_pool(x, kernel_size, output_size, random_samples, n_dim=3)


def _fractional_max_pool(x, kernel_size, output_size, random_samples, n_dim):
    x.realize_hint()
    batch, inp_dhw = x.shape[:-n_dim], x.shape[-n_dim:]

    with config.patch(unroll_reductions_threshold=25):
        dhw_index_fn = [
            _fractional_pooling_offsets(
                samples=random_samples,
                in_sz=inp_dhw,
                out_sz=output_size,
                kernel_sz=kernel_size,
                ndims=n_dim,
                dim=d,
            )
            for d in range(n_dim)
        ]

        x_loader = x.make_loader()

        def fn_inner(idx, reduction_idx):
            prefix = idx[:-n_dim]
            return x_loader([*prefix, *increments_to_index(idx, reduction_idx)])

        def increments_to_index(idx, reduction_idx):
            prefix = idx[:-n_dim]
            bdhw = idx[-n_dim:]
            return [
                dhw_index_fn[d](prefix, bdhw[d]) + reduction_idx[d]
                for d in range(n_dim)
            ]

        new_size = list(batch) + list(output_size)
        dtype = x.get_dtype()
        result = Reduction.create(
            reduction_type="max",
            input_node=x,
            device=x.get_device(),
            dst_dtype=dtype,
            src_dtype=dtype,
            inner_fn=fn_inner,
            ranges=new_size,
            reduction_ranges=kernel_size,
        )
        offsets = Reduction.create(
            reduction_type="argmax",
            input_node=x,
            device=x.get_device(),
            dst_dtype=torch.int64,
            src_dtype=dtype,
            inner_fn=_pool_argmax_inner_fn(x, kernel_size, fn_inner),
            ranges=new_size,
            reduction_ranges=kernel_size,
        )
        if not (isinstance(result, TensorBox)):
            raise AssertionError(result)
        if isinstance(result.data.data, Reduction):  # type: ignore[attr-defined]
            # Only realize if reduction isn't unrolled
            result.realize()
        if not (isinstance(offsets, TensorBox)):
            raise AssertionError(offsets)
        if isinstance(offsets.data.data, Reduction):  # type: ignore[attr-defined]
            # Only realize if reduction isn't unrolled
            offsets.realize()

        indices = _pool_offsets_to_indices(
            offsets, kernel_size, x.shape, increments_to_index
        )
        return result, indices


@register_lowering(aten.upsample_nearest2d_backward.default)
def upsample_nearest2d_backward(
    x, output_size=None, input_size=None, scales_h=None, scales_w=None
):
    x.realize_hint()

    *_batch, inp_h, inp_w = x.get_size()
    inp_h = V.graph.sizevars.guard_int(inp_h)
    inp_w = V.graph.sizevars.guard_int(inp_w)

    # pyrefly: ignore [not-iterable]
    *_batch, out_h, out_w = input_size

    if inp_h % out_h == 0 and inp_w % out_w == 0:
        return avg_pool2d(
            x, [FloorDiv(inp_h, out_h), FloorDiv(inp_w, out_w)], divisor_override=1
        )

    h_kernel_max = ceildiv(inp_h, out_h)
    w_kernel_max = ceildiv(inp_w, out_w)

    def start_index(index, out_dim, inp_dim):
        return CeilDiv(index * inp_dim, sympy.sympify(out_dim))

    def end_index(index, out_dim, inp_dim):
        return start_index((index + 1), out_dim, inp_dim)

    fn_sum = _adaptive_pooling_fn(
        start_index=start_index,
        end_index=end_index,
        kernel_maxes=[h_kernel_max, w_kernel_max],
        in_sizes=[inp_h, inp_w],
        out_sizes=[out_h, out_w],
        pooling_fn=ops.add,
    )

    def fn(idx):
        return fn_sum(idx, pad_adaptive_loader(x))

    rv = Pointwise.create(
        device=x.get_device(),
        dtype=x.get_dtype(),
        inner_fn=fn,
        # pyrefly: ignore [bad-argument-type, no-matching-overload]
        ranges=list(input_size),
    )

    return rv


@register_lowering(aten.avg_pool2d, type_promotion_kind=None)
def avg_pool2d(
    x,
    kernel_size,
    stride=(),
    padding=0,
    ceil_mode=False,
    count_include_pad=True,
    divisor_override=None,
):
    return _avg_poolnd(
        x,
        kernel_size,
        stride,
        padding,
        ceil_mode,
        count_include_pad,
        divisor_override,
        dim=2,
    )


@register_lowering(aten.avg_pool3d, type_promotion_kind=None)
def avg_pool3d(
    x,
    kernel_size,
    stride=(),
    padding=0,
    ceil_mode=False,
    count_include_pad=True,
    divisor_override=None,
):
    return _avg_poolnd(
        x,
        kernel_size,
        stride,
        padding,
        ceil_mode,
        count_include_pad,
        divisor_override,
        dim=3,
    )


fallbacks_avg_poolnd = [
    fallback_handler(aten.avg_pool1d.default, add_to_fallback_set=False),
    fallback_handler(aten.avg_pool2d.default, add_to_fallback_set=False),
    fallback_handler(aten.avg_pool3d.default, add_to_fallback_set=False),
]


def _avg_poolnd(
    x,
    kernel_size,
    stride,
    padding,
    ceil_mode,
    count_include_pad,
    divisor_override,
    dim,
):
    if not stride:
        stride = kernel_size
    if not padding:
        padding = [0] * dim
    kernel_size = pad_listlike(kernel_size, dim)
    stride = pad_listlike(stride, dim)
    padding = pad_listlike(padding, dim)

    if not (isinstance(x, TensorBox)):
        raise AssertionError("expected: isinstance(x, TensorBox)")
    if len(kernel_size) != dim:
        raise AssertionError("expected: len(kernel_size) == dim")
    if len(stride) != dim:
        raise AssertionError("expected: len(stride) == dim")
    if len(padding) != dim:
        raise AssertionError("expected: len(padding) == dim")
    if len(x.get_size()) not in (dim + 1, dim + 2):
        raise AssertionError("expected: len(x.get_size()) in (dim + 1, dim + 2)")

    x.realize_hint()
    batch = x.get_size()[:-dim]
    h = x.get_size()[-dim:]

    h_out, ceil_modes = zip(
        *[
            pooling_size(h[i], i, kernel_size, stride, padding, ceil_mode)
            for i in range(dim)
        ]
    )

    if any(padding) or any(ceil_modes):
        x_loader = constant_boundary_condition(x, 0.0, dim=dim)
        had_padding = True
    else:
        x_loader = x.make_loader()
        had_padding = False

    new_size = list(batch) + list(h_out)
    dtype = x.get_dtype()
    # compute in higher-precision until scaling
    output_dtype = get_promoted_dtype(
        x,
        type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT,
        return_compute_dtype=True,
    )

    def fn_inner(idx, reduction_idx):
        prefix = idx[:-dim]
        bh = idx[-dim:]
        ih = reduction_idx
        ih = [bh[i] * stride[i] + ih[i] - padding[i] for i in range(dim)]
        return x_loader([*prefix, *ih])

    window_size = functools.reduce(operator.mul, kernel_size)

    if window_size > 25 and any(
        V.graph.sizevars.statically_known_true(sympy.Ne(k, s))
        for k, s in zip(kernel_size, stride)
    ):
        fallback = fallbacks_avg_poolnd[dim - 1]
        return fallback(
            x,
            kernel_size,
            stride,
            padding,
            ceil_mode,
            count_include_pad,
            divisor_override,
        )

    # TODO: remove this when #100331 is merged. We only do this
    # for window_size <=25 to avoid performance regressions compared
    # to the previous algorithm which unrolled manually for <=25
    context = (
        config.patch(unroll_reductions_threshold=25)
        if window_size <= 25
        else contextlib.nullcontext()
    )

    device = x.get_device()
    if device is None:
        raise AssertionError("expected: device is not None")

    with context:
        rv = Reduction.create(
            reduction_type="sum",
            input_node=x,
            device=device,
            dst_dtype=output_dtype,
            src_dtype=dtype,
            inner_fn=fn_inner,
            ranges=new_size,
            reduction_ranges=kernel_size,
        )
    if hasattr(rv.data, "data") and isinstance(rv.data.data, Reduction):
        # Only realize if reduction isn't unrolled
        rv.realize()

    if not had_padding or divisor_override:
        divisor = divisor_override if divisor_override else window_size
        result = div_prim(rv, divisor)
    else:

        def fn_count(idx):
            bh = idx[-dim:]

            divide_factors = []
            for i in range(dim):
                hstart = bh[i] * stride[i] - padding[i]
                hend = Min(hstart + kernel_size[i], h[i] + padding[i])
                if not count_include_pad:
                    hstart = Max(hstart, 0)
                    hend = Min(hend, h[i])
                factor = ops.index_expr(hend - hstart, torch.int32)
                divide_factors.append(factor)
            return functools.reduce(ops.mul, divide_factors)

        divide_factor = Pointwise.create(
            device=x.get_device(),
            dtype=dtype,
            inner_fn=fn_count,
            ranges=new_size,
        )
        result = div_prim(rv, divide_factor)

    return to_dtype(result, dtype)


fallback_avg_pool2d_backward = fallback_handler(
    aten.avg_pool2d_backward.default, add_to_fallback_set=False
)


@register_lowering(aten.avg_pool2d_backward, type_promotion_kind=None)
def avg_pool2d_backward(
    grad_output,
    x,
    kernel_size,
    stride,
    padding,
    ceil_mode,
    count_include_pad,
    divisor_override=None,
):
    if divisor_override is not None and divisor_override == 0:
        raise AssertionError("divisor must be not zero")
    if not stride:
        stride = kernel_size
    if not padding:
        padding = [0, 0]

    if not (isinstance(grad_output, TensorBox)):
        raise AssertionError("expected: isinstance(grad_output, TensorBox)")
    if not (isinstance(x, TensorBox)):
        raise AssertionError("expected: isinstance(x, TensorBox)")
    if len(kernel_size) != 2:
        raise AssertionError("expected: len(kernel_size) == 2")
    if len(stride) != 2:
        raise AssertionError("expected: len(stride) == 2")
    if len(padding) != 2:
        raise AssertionError("expected: len(padding) == 2")
    if len(x.get_size()) not in (3, 4):
        raise AssertionError("expected: len(x.get_size()) in (3, 4)")

    grad_output.realize_hint()  # we will read this many times, so make sure it is computed

    *_, height, width = x.get_size()

    _h_out, ceil_mode1 = pooling_size(
        height, 0, kernel_size, stride, padding, ceil_mode
    )
    _w_out, ceil_mode2 = pooling_size(width, 1, kernel_size, stride, padding, ceil_mode)

    grad_loader = grad_output.make_loader()

    had_padding = padding[0] or padding[1] or ceil_mode1 or ceil_mode2

    *_, pooled_height, pooled_width = grad_output.get_size()
    new_size = list(x.get_size())
    dtype = x.get_dtype()

    h_window_size = max(
        max(FloorDiv(h, stride[0]) - max(0, FloorDiv(h - kernel_size[0], stride[0])), 1)
        for h in range(kernel_size[0] * 2)
    )
    w_window_size = max(
        max(FloorDiv(w, stride[1]) - max(0, FloorDiv(w - kernel_size[1], stride[1])), 1)
        for w in range(kernel_size[1] * 2)
    )

    window_size = h_window_size * w_window_size
    if window_size > 25:
        # Kernel size too big. Results in hard-to-optimize Triton code. Use fallback.
        return fallback_avg_pool2d_backward(
            grad_output,
            x,
            kernel_size,
            stride,
            padding,
            ceil_mode,
            count_include_pad,
            divisor_override,
        )

    def compute_pool_size_without_padding(ph, pw):
        """
        This computes the scaling factor that we will divide an element
        by when `count_include_pad=False`
        """
        stride_h = ops.constant(stride[0], torch.int32)
        stride_w = ops.constant(stride[1], torch.int32)
        pad_h = ops.constant(padding[0], torch.int32)
        pad_w = ops.constant(padding[1], torch.int32)
        kernel_h = ops.constant(kernel_size[0], torch.int32)
        kernel_w = ops.constant(kernel_size[1], torch.int32)
        hstart = ops.sub(ops.mul(ph, stride_h), pad_h)
        wstart = ops.sub(ops.mul(pw, stride_w), pad_w)
        hend = ops.minimum(
            ops.add(hstart, kernel_h),
            ops.add(ops.index_expr(height, torch.int32), pad_h),
        )
        wend = ops.minimum(
            ops.add(wstart, kernel_w),
            ops.add(ops.index_expr(width, torch.int32), pad_w),
        )
        hstart = ops.maximum(hstart, ops.constant(0, torch.int32))
        wstart = ops.maximum(wstart, ops.constant(0, torch.int32))
        hend = ops.minimum(hend, ops.index_expr(height, torch.int32))
        wend = ops.minimum(wend, ops.index_expr(width, torch.int32))
        divide_factor = ops.mul(ops.sub(hend, hstart), ops.sub(wend, wstart))
        return divide_factor

    def fn(idx):
        *prefix, h, w = idx
        h = h + padding[0]
        w = w + padding[1]
        phstart = ops.index_expr(
            FloorDiv(h - kernel_size[0] + stride[0], stride[0]), torch.int32
        )
        pwstart = ops.index_expr(
            FloorDiv(w - kernel_size[1] + stride[1], stride[1]), torch.int32
        )
        phend = ops.index_expr(FloorDiv(h, stride[0]) + 1, torch.int32)
        pwend = ops.index_expr(FloorDiv(w, stride[1]) + 1, torch.int32)

        phstart = ops.maximum(phstart, ops.constant(0, torch.int32))
        pwstart = ops.maximum(pwstart, ops.constant(0, torch.int32))
        phend = ops.minimum(phend, ops.index_expr(pooled_height, torch.int32))
        pwend = ops.minimum(pwend, ops.index_expr(pooled_width, torch.int32))

        gradient = None
        for ph_ in range(h_window_size):
            for pw_ in range(w_window_size):
                ph = ops.add(phstart, ops.constant(ph_, torch.int32))
                pw = ops.add(pwstart, ops.constant(pw_, torch.int32))

                if divisor_override is not None:
                    scale = divisor_override
                elif count_include_pad or not had_padding:
                    scale = kernel_size[0] * kernel_size[1]
                else:
                    scale = compute_pool_size_without_padding(ph, pw)

                part = ops.truediv(
                    grad_loader(
                        [
                            *prefix,
                            ops.indirect_indexing(
                                ops.minimum(
                                    ph, ops.sub(phend, ops.constant(1, torch.int32))
                                ),
                                pooled_height,
                                check=False,
                            ),
                            ops.indirect_indexing(
                                ops.minimum(
                                    pw, ops.sub(pwend, ops.constant(1, torch.int32))
                                ),
                                pooled_width,
                                check=False,
                            ),
                        ]
                    ),
                    scale,
                )

                mask = ops.and_(
                    ops.lt(ph, phend),
                    ops.lt(pw, pwend),
                )
                if gradient is None:
                    gradient = ops.where(mask, part, ops.constant(0.0, torch.float32))
                else:
                    gradient = ops.where(mask, ops.add(gradient, part), gradient)
        if gradient is None:
            raise AssertionError("expected: gradient is not None")
        return gradient

    rv = Pointwise.create(
        device=grad_output.get_device(),
        dtype=dtype,
        inner_fn=fn,
        ranges=new_size,
    )
    return rv


fallback_avg_pool3d_backward = fallback_handler(
    aten.avg_pool3d_backward.default, add_to_fallback_set=False
)


@register_lowering(aten.avg_pool3d_backward, type_promotion_kind=None)
def avg_pool3d_backward(
    grad_output,
    x,
    kernel_size,
    stride,
    padding,
    ceil_mode,
    count_include_pad,
    divisor_override=None,
):
    if divisor_override is not None and divisor_override == 0:
        raise AssertionError("divisor must be not zero")
    if not stride:
        stride = kernel_size
    if not padding:
        padding = [0, 0, 0]

    if not (isinstance(grad_output, TensorBox)):
        raise AssertionError("expected: isinstance(grad_output, TensorBox)")
    if not (isinstance(x, TensorBox)):
        raise AssertionError("expected: isinstance(x, TensorBox)")
    if len(kernel_size) != 3:
        raise AssertionError("expected: len(kernel_size) == 3")
    if len(stride) != 3:
        raise AssertionError("expected: len(stride) == 3")
    if len(padding) != 3:
        raise AssertionError("expected: len(padding) == 3")
    if len(x.get_size()) not in (4, 5):
        raise AssertionError("expected: len(x.get_size()) in (4, 5)")

    grad_output.realize_hint()

    *_batch, depth, height, width = x.get_size()

    _d_out, ceil_mode_d = pooling_size(
        depth, 0, kernel_size, stride, padding, ceil_mode
    )
    _h_out, ceil_mode_h = pooling_size(
        height, 1, kernel_size, stride, padding, ceil_mode
    )
    _w_out, ceil_mode_w = pooling_size(
        width, 2, kernel_size, stride, padding, ceil_mode
    )

    grad_loader = grad_output.make_loader()
    had_padding = any(padding) or ceil_mode_d or ceil_mode_h or ceil_mode_w

    *_, pooled_depth, pooled_height, pooled_width = grad_output.get_size()
    new_size = list(x.get_size())
    dtype = x.get_dtype()

    d_window_size, h_window_size, w_window_size = (
        max(
            max(d // stride[i] - max(0, (d - kernel_size[i]) // stride[i]), 1)
            for d in range(kernel_size[i] * 2)
        )
        for i in range(3)
    )

    window_size = d_window_size * h_window_size * w_window_size
    if window_size > 125:
        # Kernel size too big. Results in hard-to-optimize Triton code.
        return fallback_avg_pool3d_backward(
            grad_output,
            x,
            kernel_size,
            stride,
            padding,
            ceil_mode,
            count_include_pad,
            divisor_override,
        )

    def compute_pool_size_without_padding(pd, ph, pw):
        stride_d, stride_h, stride_w = (ops.constant(s, torch.int32) for s in stride)
        pad_d, pad_h, pad_w = (ops.constant(p, torch.int32) for p in padding)
        kernel_d, kernel_h, kernel_w = (
            ops.constant(k, torch.int32) for k in kernel_size
        )

        dstart, hstart, wstart = (
            ops.sub(ops.mul(p, s), pad)
            for p, s, pad in zip(
                [pd, ph, pw], [stride_d, stride_h, stride_w], [pad_d, pad_h, pad_w]
            )
        )
        dend, hend, wend = (
            ops.minimum(
                ops.add(start, k), ops.add(ops.index_expr(dim, torch.int32), pad)
            )
            for start, k, dim, pad in zip(
                [dstart, hstart, wstart],
                [kernel_d, kernel_h, kernel_w],
                [depth, height, width],
                [pad_d, pad_h, pad_w],
            )
        )
        dstart, hstart, wstart = (
            ops.maximum(start, ops.constant(0, torch.int32))
            for start in [dstart, hstart, wstart]
        )
        dend, hend, wend = (
            ops.minimum(end, ops.index_expr(dim, torch.int32))
            for end, dim in zip([dend, hend, wend], [depth, height, width])
        )
        divide_factor = ops.mul(
            ops.mul(ops.sub(dend, dstart), ops.sub(hend, hstart)), ops.sub(wend, wstart)
        )
        return divide_factor

    def fn(idx):
        *prefix, d, h, w = idx
        d, h, w = (v + pad for v, pad in zip([d, h, w], padding))

        pdstart, phstart, pwstart = (
            ops.index_expr(FloorDiv(v - k + s, s), torch.int32)
            for v, k, s in zip([d, h, w], kernel_size, stride)
        )

        pdend, phend, pwend = (
            ops.index_expr(FloorDiv(v, s) + 1, torch.int32)
            for v, s in zip([d, h, w], stride)
        )

        pdstart, phstart, pwstart = (
            ops.maximum(pstart, ops.constant(0, torch.int32))
            for pstart in [pdstart, phstart, pwstart]
        )
        pdend, phend, pwend = (
            ops.minimum(pend, ops.index_expr(pooled_dim, torch.int32))
            for pend, pooled_dim in zip(
                [pdend, phend, pwend], [pooled_depth, pooled_height, pooled_width]
            )
        )

        gradient = None
        # Iterate over the 3D region to accumulate gradients
        for pd_ in range(d_window_size):
            for ph_ in range(h_window_size):
                for pw_ in range(w_window_size):
                    pd, ph, pw = (
                        ops.add(pstart, ops.constant(p_, torch.int32))
                        for pstart, p_ in zip(
                            [pdstart, phstart, pwstart], [pd_, ph_, pw_]
                        )
                    )

                    if divisor_override is not None:
                        scale = divisor_override
                    elif count_include_pad or not had_padding:
                        scale = kernel_size[0] * kernel_size[1] * kernel_size[2]
                    else:
                        scale = compute_pool_size_without_padding(pd, ph, pw)

                    part = ops.truediv(
                        grad_loader(
                            [
                                *prefix,
                                ops.indirect_indexing(
                                    ops.minimum(
                                        pd, ops.sub(pdend, ops.constant(1, torch.int32))
                                    ),
                                    pooled_depth,
                                    check=False,
                                ),
                                ops.indirect_indexing(
                                    ops.minimum(
                                        ph, ops.sub(phend, ops.constant(1, torch.int32))
                                    ),
                                    pooled_height,
                                    check=False,
                                ),
                                ops.indirect_indexing(
                                    ops.minimum(
                                        pw, ops.sub(pwend, ops.constant(1, torch.int32))
                                    ),
                                    pooled_width,
                                    check=False,
                                ),
                            ]
                        ),
                        scale,
                    )

                    mask = ops.and_(
                        ops.and_(ops.lt(pd, pdend), ops.lt(ph, phend)),
                        ops.lt(pw, pwend),
                    )
                    if gradient is None:
                        gradient = ops.where(
                            mask, part, ops.constant(0.0, torch.float32)
                        )
                    else:
                        gradient = ops.where(mask, ops.add(gradient, part), gradient)
        if gradient is None:
            raise AssertionError("expected: gradient is not None")
        return gradient

    rv = Pointwise.create(
        device=grad_output.get_device(),
        dtype=dtype,
        inner_fn=fn,
        ranges=new_size,
    )
    return rv


def _validate_reduction_axis(x, axis):
    size = x.get_size()
    if isinstance(axis, int):
        axis = [axis]
    elif not axis:
        axis = range(len(size))
    if len(size) == 0:
        if tuple(axis) not in [(), (0,), (-1,)]:
            raise AssertionError(f"invalid axis: {axis}")
        return []
    axis = list(axis)
    for i in range(len(axis)):
        if axis[i] < 0:
            axis[i] += len(size) if len(size) else 1
        if not (0 <= axis[i] < len(size) or (len(size) == 0 and axis[i] == 0)):
            raise AssertionError(
                "expected: 0 <= axis[i] < len(size) or (len(size) == 0 and axis..."
            )
    if len(OrderedSet(axis)) != len(axis):
        raise AssertionError("reduction axis not unique")
    return axis


def _make_reduction_inner(
    x, *, axis, keepdims, dtype, override_return_dtype, reduction_type=None
):
    if dtype is not None:
        x = to_dtype(x, dtype)
    size = x.get_size()
    axis = OrderedSet[int](_validate_reduction_axis(x, axis))

    kept_sizes = []
    kept_idx = []
    reduced_sizes = []
    reduced_idx = []
    for i in range(len(size)):
        if i in axis:
            reduced_idx.append(i)
            reduced_sizes.append(size[i])
        else:
            kept_idx.append(i)
            kept_sizes.append(size[i])

    # Loop reordering happens after lowering, so the input IR cannot reliably predict
    # when the physical reduction order will differ from the logical order.
    supports_logical_index_argreduce = (
        is_triton(x)
        or ir.get_device_type(x) == "mps"
        or (ir.get_device_type(x) == "cpu" and config.cpu_backend == "cpp")
    )
    should_compute_logical_index = (
        reduction_type
        in (
            "argmax",
            "argmin",
            "argmax_value",
            "argmin_value",
            "argmax_with_value",
            "argmin_with_value",
        )
        and len(reduced_sizes) > 1
        and supports_logical_index_argreduce
    )

    def loader(index, reduction_index):
        if len(reduction_index) != len(reduced_idx):
            raise AssertionError("expected: len(reduction_index) == len(reduced_idx)")
        if keepdims:
            if len(index) != len(size):
                raise AssertionError("expected: len(index) == len(size)")
            index = [index[i] for i in kept_idx]
        if len(index) != len(kept_idx):
            raise AssertionError("expected: len(index) == len(kept_idx)")
        new_index = [None] * (len(index) + len(reduction_index))
        for idx, var in itertools.chain(
            zip(kept_idx, index), zip(reduced_idx, reduction_index)
        ):
            new_index[idx] = var
        value = inner_loader(new_index)

        # For argmax/argmin reductions, return tuple with logical linear index if needed
        if should_compute_logical_index:
            rindex = [sympy.expand(i) for i in reduction_index]

            # Compute linear index in row-major order
            # For reduction_ranges = [4, 6]: linear_index = r0 * 6 + r1
            linear_idx = rindex[0]
            for i in range(1, len(rindex)):
                linear_idx = linear_idx * reduced_sizes[i] + rindex[i]

            return (value, ops.index_expr(linear_idx, torch.int64))

        return value

    if keepdims:
        new_size = list(size)
        for i in reduced_idx:
            new_size[i] = sympy.S.One
    else:
        new_size = kept_sizes

    inner_loader = x.make_loader()
    return dict(
        device=x.get_device(),
        dst_dtype=override_return_dtype or x.get_dtype(),
        src_dtype=x.get_dtype(),
        inner_fn=loader,
        ranges=new_size,
        reduction_ranges=reduced_sizes,
    )


def make_reduction(
    reduction_type: ReductionType,
    override_return_dtype=None,
    *,
    strict_reduction: bool = False,
) -> Callable[..., TensorBox]:
    def inner(x, axis=None, keepdims=False, *, dtype=None) -> TensorBox:
        # For argmax/argmin on boolean tensors, cast to int32 first to ensure
        # correct comparison. Boolean comparisons can produce incorrect indices
        # on multiple backends (Triton, CPU, etc.).
        # See https://github.com/pytorch/pytorch/issues/174069
        # and https://github.com/pytorch/pytorch/issues/184893
        if reduction_type in ("argmax", "argmin") and x.get_dtype() == torch.bool:
            x = to_dtype(x, torch.int32)
        kwargs = _make_reduction_inner(
            x,
            axis=axis,
            keepdims=keepdims,
            dtype=dtype,
            override_return_dtype=override_return_dtype,
            reduction_type=reduction_type,
        )
        result = Reduction.create(
            reduction_type=reduction_type,
            input_node=x,
            strict_reduction=strict_reduction,
            **kwargs,
        )
        if isinstance(
            result.data.data,  # type: ignore[attr-defined, attr-type, union-attr]
            Reduction,
        ):  # Only realize if reduction isn't unrolled
            result.realize()
        return result

    return inner


def make_arg_with_value_reduction(
    reduction_type: ReductionType,
) -> Callable[..., Sequence[TensorBox]]:
    def inner(x, axis=None, keepdims=False) -> Sequence[TensorBox]:
        kwargs = _make_reduction_inner(
            x,
            axis=axis,
            keepdims=keepdims,
            dtype=None,
            override_return_dtype=x.get_dtype(),
            reduction_type=reduction_type,
        )
        return ir.ArgReduction.create(
            reduction_type=reduction_type, input_node=x, **kwargs
        )

    return inner


def _make_scan_inner(x, *, axis, dtype):
    if dtype is not None:
        x = to_dtype(x, dtype)
    axis = _validate_dim(x, axis)

    return dict(
        device=x.get_device(),
        dtypes=(x.get_dtype(),),
        inner_fns=(x.make_loader(),),
        size=x.get_size(),
        axis=axis,
    )


@register_lowering(aten.mean)
def mean(x, axis=None, keepdim=False, *, dtype=None):
    if dtype is not None:
        x = to_dtype(x, dtype)
    size = x.get_size()
    axis = _validate_reduction_axis(x, axis)
    # compute in higher-precision until end of mean lowering
    output_dtype = x.get_dtype()
    if output_dtype in (torch.float16, torch.bfloat16):
        x = to_dtype(x, torch.float)
    sum_result = sum_(x, axis, keepdim)
    denom = sympy_product(size[i] for i in axis)
    denom = ir.IndexingConstant(index=denom, dtype=x.get_dtype(), device=x.get_device())
    denom = ExpandView.create(denom, list(sum_result.get_size()))
    return to_dtype(div(sum_result, denom), output_dtype)


def var_mean_sum_(x, axis, correction, keepdim, return_mean):
    if correction is None:
        correction = 1

    size = x.get_size()
    axis = _validate_reduction_axis(x, axis)
    x_mean = mean(x, axis, keepdim=True)
    if return_mean:
        x_mean.realize()

    diffs = square(sub(x, x_mean))
    sum_result = sum_(diffs, axis, keepdim)

    denom = sympy_product(size[i] for i in axis)
    if correction:
        denom = Max(denom - correction, 0)
    denom = ir.IndexingConstant(index=denom, dtype=x.get_dtype(), device=x.get_device())
    denom = ExpandView.create(denom, list(sum_result.get_size()))
    x_var = div(sum_result, denom)
    if not return_mean:
        return (x_var,)

    x_mean = x_mean if keepdim else squeeze(x_mean, axis)
    return x_var, x_mean


def use_two_step_variance(x, axis, keepdim, input_dtype):
    # The two-step algorithm can be faster for non-split reductions because
    # Welford does more work per element. Preserve the old tiny-reduction
    # two-step path, keep Welford for the rest of the small reductions where
    # the speedup is limited and training gradients are more sensitive to the
    # different accumulation order, and keep Welford for larger or split
    # reductions where avoiding another full pass over the data is profitable.
    axis = _validate_reduction_axis(x, axis)
    kwargs = _make_reduction_inner(
        x, axis=axis, keepdims=keepdim, dtype=None, override_return_dtype=None
    )

    ranges = kwargs["ranges"]
    reduction_numel = sympy_product(kwargs["reduction_ranges"])
    device = x.get_device()
    check_for_split = False
    min_numel = 0
    is_cuda_two_step_dtype = input_dtype in (torch.bfloat16, torch.float16)
    if device and device.type == "cpu":
        # 1024 is a default value to pass all the UTs about accuracy.
        # A larger threshold can still get performance benefits.
        threshold = config.cpp.use_two_step_variance_threshold
    elif device and device.type == "cuda" and is_triton(x) and is_cuda_two_step_dtype:
        min_numel = config.triton.use_two_step_variance_min_numel
        threshold = config.triton.use_two_step_variance_threshold
        check_for_split = True
    else:
        threshold = config.unroll_reductions_threshold

    if not isinstance(reduction_numel, sympy.Integer):
        return False

    reduction_numel = int(reduction_numel)
    if reduction_numel > threshold or sympy_product(ranges) == 1:
        return False

    if min_numel and config.unroll_reductions_threshold < reduction_numel < min_numel:
        return False

    if not check_for_split:
        return True

    _, split = ir.Reduction.num_splits(
        reduction_numel=reduction_numel,
        reduction_type="sum",
        **kwargs,
    )
    return V.graph.sizevars.statically_known_leq(split, 1)


def var_mean_welford_(x, axis, *, correction, keepdim, return_mean):
    if correction is None:
        correction = 1

    kwargs = _make_reduction_inner(
        x, axis=axis, keepdims=keepdim, dtype=None, override_return_dtype=None
    )
    loader = kwargs.pop("inner_fn")
    kwargs.pop("dst_dtype")
    kwargs.pop("src_dtype")

    mean, m2, _ = ir.WelfordReduction.create(
        inner_fns=(loader,),
        reduction_type="welford_reduce",
        dtype=x.get_dtype(),
        **kwargs,
    )
    m2.realize()

    dtype = x.get_dtype()
    size = x.get_size()
    axis = _validate_reduction_axis(x, axis)
    rnumel = sympy_product(size[i] for i in axis)

    def get_constant_or_index_expr(x, dtype):
        if isinstance(x, sympy.Expr) and not x.is_number:
            return ops.to_dtype(ops.index_expr(x, torch.int64), dtype)
        return ops.constant(x, dtype)

    def scale_fn(data):
        c = get_constant_or_index_expr(correction, dtype)
        N = get_constant_or_index_expr(rnumel, dtype)
        zero = ops.constant(0, dtype)
        return data / ops.maximum(zero, N - c)

    var = make_pointwise(scale_fn)(m2)

    if return_mean:
        mean.realize()
        return var, mean
    return (var,)


def var_mean_helper_(x, *, axis, correction, keepdim, return_mean):
    out_dtype = x.get_dtype()
    compute_dtype = get_computation_dtype(out_dtype)
    x = to_dtype(x, compute_dtype, copy=False)
    kwargs = dict(
        x=x,
        axis=axis,
        correction=correction,
        keepdim=keepdim,
        return_mean=return_mean,
    )
    output = (
        var_mean_sum_(**kwargs)
        if (
            config.mtia.disable_welford_reduction
            or use_two_step_variance(
                x, axis=axis, keepdim=keepdim, input_dtype=out_dtype
            )
        )
        else var_mean_welford_(**kwargs)
    )
    output = tuple(to_dtype(x, out_dtype, copy=False) for x in output)
    return output[0] if not return_mean else output


# prims.var's schema takes correction as a positional-or-keyword argument, so a
# traced node may pass it positionally; keep it out of the keyword-only section.
@register_lowering([aten.var, prims.var])
def var_(x, axis=None, correction=None, *, keepdim=False):
    return var_mean_helper_(
        x, axis=axis, correction=correction, keepdim=keepdim, return_mean=False
    )


@register_lowering(aten.var_mean)
def var_mean(x, axis=None, *, correction=None, keepdim=False):
    return var_mean_helper_(
        x, axis=axis, correction=correction, keepdim=keepdim, return_mean=True
    )


def pow_recursive(x, y, dtype):
    if y < 0:
        return pow_recursive(ops.reciprocal(x), -y, dtype)
    if y == 0:
        return ops.constant(1, dtype)
    if y == 1:
        return x

    result = pow_recursive(x, y // 2, dtype)
    result = ops.mul(result, result)
    if (y % 2) == 1:
        result = ops.mul(result, x)
    return result


@make_pointwise
def pow_native(a, b):
    return ops.pow(a, b)


fallback_pow_tensor_tensor = fallback_handler(
    aten.pow.Tensor_Tensor, add_to_fallback_set=False
)
fallback_pow_scalar = fallback_handler(aten.pow.Scalar, add_to_fallback_set=False)
fallback_pow_tensor_scalar = fallback_handler(
    aten.pow.Tensor_Scalar, add_to_fallback_set=False
)


@register_lowering(aten.pow, broadcast=True)
def pow(a, b):
    r"""pow(a, b) -> TensorBox

    Lower powers, preserving CUDA scalar exponent specializations in strict mode.
    """
    if (
        isinstance(a, TensorBox)
        and isinstance(b, TensorBox)
        and is_strict_cuda_triton(a.get_device())
        and b.get_device() == torch.device("cpu")
        and a.get_dtype()
        in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
    ):
        dtype = a.get_dtype()
        opmath = get_computation_dtype(dtype)

        def scalar_power(value, exponent):
            value = ops.to_dtype(value, opmath)
            exponent = ops.to_dtype(exponent, opmath)
            square = ops.to_dtype(ops.mul(value, value), dtype, use_compute_types=False)
            square = ops.to_dtype(square, opmath)
            cube = ops.mul(square, value)
            inverse_square = ops.div_rn(
                ops.constant(1.0, torch.float64), ops.to_dtype(square, torch.float64)
            )
            inverse_square = ops.to_dtype(
                inverse_square, dtype, use_compute_types=False, src_dtype=torch.float64
            )
            inverse_square = ops.to_dtype(inverse_square, opmath)
            result = ops.pow(value, exponent)
            for power, specialized in (
                (2.0, square),
                (3.0, cube),
                (-2.0, inverse_square),
                (-1.0, ops.div_rn(ops.constant(1.0, opmath), value)),
                (0.5, ops.sqrt(value)),
                (-0.5, ops.rsqrt(value)),
            ):
                result = ops.where(
                    ops.eq(exponent, ops.constant(power, opmath)), specialized, result
                )
            return result

        return make_pointwise(scalar_power, force_output_cast=True)(a, b)
    if isinstance(b, float) and b.is_integer():
        return pow(a, int(b))
    elif isinstance(b, float) and b == 0.5:
        return sqrt(a)
    elif isinstance(b, int) and b == 1:
        return clone(a)

    # Type promotion ensures all tensor arguments have the same type
    dtype = next(x.get_dtype() for x in (a, b) if isinstance(x, ir.TensorBox))
    is_integer_pow = is_integer_dtype(dtype)

    # Optimize away small fixed powers, or for integers avoid falling back to ATen
    embed_exponent = isinstance(b, int) and (
        -32 < b < 32 or (is_integer_pow and b >= 0)
    )
    if (
        embed_exponent
        and is_float_dtype(dtype)
        and is_strict_cuda_triton(a.get_device())
    ):
        embed_exponent = b in (0, 2, 3, -1, -2)
    if embed_exponent:
        loader = a.make_loader()
        round_cube = (
            b == 3
            and dtype in (torch.float16, torch.bfloat16)
            and is_strict_cuda_triton(a.get_device())
        )

        def fn(idx):
            if round_cube:
                # PowKernel's cube specialization rounds the intermediate in scalar_t.
                value = loader(idx)
                square = ops.to_dtype(
                    ops.mul(value, value), dtype, use_compute_types=False
                )
                cube = ops.mul(ops.to_dtype(square, dtype), value)
                rounded = ops.to_dtype(cube, dtype, use_compute_types=False)
                return ops.to_dtype(rounded, dtype)
            if (
                b == -2
                and is_float_dtype(dtype)
                and is_strict_cuda_triton(a.get_device())
            ):
                value = loader(idx)
                square = ops.to_dtype(
                    ops.mul(value, value), dtype, use_compute_types=False
                )
                # PowKernel rounds the square in scalar_t before double division.
                reciprocal = ops.truediv(
                    ops.constant(1.0, torch.float64),
                    ops.to_dtype(square, torch.float64),
                )
                rounded = ops.to_dtype(
                    reciprocal, dtype, use_compute_types=False, src_dtype=torch.float64
                )
                return ops.to_dtype(rounded, dtype)
            return pow_recursive(loader(idx), b, dtype)

        return Pointwise.create(
            device=a.get_device(),
            dtype=a.get_dtype(),
            inner_fn=fn,
            ranges=a.get_size(),
        )

    if isinstance(a, Number):
        if a == 1:
            return full_like(b, 1)

        if (
            a == 2
            and is_float_dtype(b.get_dtype())
            and not is_strict_cuda_triton(b.get_device())
        ):
            return exp2(b)

    if is_integer_pow:
        # ops.pow doesn't work for integers
        if isinstance(a, Number):
            return fallback_pow_scalar(a, b)
        elif isinstance(b, Number):
            return fallback_pow_tensor_scalar(a, b)
        else:
            return fallback_pow_tensor_tensor(a, b)

    return pow_native(a, b)


def mutate_to(changed, val, unsafe_alias=False, share_value=True):
    if isinstance(changed, TensorBox):
        changed_data = changed.data
    else:
        changed_data = changed
    if isinstance(val, TensorBox):
        val = val.data

    # Fast path, just swing the data pointer. Not for a realized StorageBox
    # (inputs and module buffers included): it may already be referenced by
    # name (views, extern kernel inputs), so its data can't be replaced.
    # Except an empty buffer nothing has written yet: it holds no data, and
    # its views only need the new value in its layout.
    swing: ir.StorageBox | None = None
    empty: ir.ComputedBuffer | None = None
    if isinstance(changed_data, ir.StorageBox):
        target = changed_data.data
        if (
            not unsafe_alias
            and isinstance(target, ir.ComputedBuffer)
            and target.is_no_op()
            and changed_data.get_name() not in V.graph.mutated_buffers
        ):
            empty = target
        if empty is not None or not IRNode.is_realized_node(target):
            swing = changed_data

    # Introduce a copy to handle views, and on the fast path to lay the value
    # out as the empty buffer is, or when val is another tensor's (the copy_
    # lowerings pass share_value=False): if changed took its buffer, an
    # in-place write to either would change both.
    if (
        not isinstance(val, ir.StorageBox)
        or empty is not None
        or (swing is not None and not share_value)
    ):
        node = Pointwise.create(
            device=changed.get_device(),
            dtype=changed.get_dtype(),
            inner_fn=val.make_loader(),
            ranges=changed.get_size(),
        )
        if not (isinstance(node, (BaseView, MutableBox))):
            raise AssertionError("expected: isinstance(node, (BaseView, MutableBox))")
        val = node.data
        if not (isinstance(val, ir.StorageBox)):
            raise AssertionError("expected: isinstance(val, ir.StorageBox)")

    if swing is not None:
        val.realize()
        if empty is not None:
            if not isinstance(val.data, ir.ComputedBuffer):
                raise AssertionError("expected: isinstance(val.data, ComputedBuffer)")
            val.data.layout = empty.layout
        swing.data = val.data
        return changed

    ir.MutationLayoutSHOULDREMOVE.realize_into(
        val, changed_data, unsafe_alias=unsafe_alias
    )
    return changed


@register_lowering(aten.fill_)
def fill_(x, fill_value):
    return mutate_to(x, full_like(x, fill_value))


@register_lowering(aten.copy_, type_promotion_kind=None)
def copy_(dst, src, non_blocking=False):
    if dst is src:
        # dst.copy_(dst) can happen from the reinplacing pass
        return dst
    src = to_device(src, dst.get_device())
    src = to_dtype(src, dst.get_dtype())
    src = expand(src, dst.get_size())
    return mutate_to(dst, src, share_value=False)


@make_pointwise
def floordiv(a, b):
    return ops.floordiv(a, b)


@make_pointwise
def truncdiv(a, b):
    return ops.truncdiv(a, b)


@make_pointwise
def _div_rn(a, b):
    return ops.div_rn(a, b)


def _strict_div_dtype(a, b) -> torch.dtype | None:
    tensors = [x for x in (a, b) if isinstance(x, (TensorBox, ExpandView))]
    if not tensors or not any(is_strict_cuda_triton(x.get_device()) for x in tensors):
        return None
    dtype = tensors[0].get_dtype()
    return (
        dtype
        if dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
        else None
    )


def _strict_scalar_divisor(b):
    # Broadcasting preserves the device of accepted zero-dimensional CPU operands.
    return isinstance(b, (int, float, sympy.Basic)) or (
        isinstance(b, IRNode) and b.get_device() == torch.device("cpu")
    )


def _strict_dynamic_scalar_div(a, b, dtype, *, truncate=False):
    opmath = get_computation_dtype(dtype)

    def fn(value, divisor):
        if truncate:
            divisor = ops.to_dtype(divisor, opmath)
            inverse = ops.div_rn(ops.constant(1.0, opmath), divisor)
        else:
            # True division reads the host scalar in double before its reciprocal.
            inverse = ops.div_rn(
                ops.constant(1.0, torch.float64), ops.to_dtype(divisor, torch.float64)
            )
            inverse = ops.to_dtype(inverse, opmath)
        product = ops.mul(ops.to_dtype(value, opmath), inverse)
        return ops.trunc(product) if truncate else product

    # Promoting symbolic scalars against a double input retains their host precision.
    return make_pointwise(fn, override_return_dtype=dtype, force_output_cast=True)(
        to_dtype(a, torch.float64), b
    )


def _strict_floor_div_floating(a, b, dtype):
    # Match c10::div_floor_floating and CUDA's separate CPU-scalar divisor path.
    scalar_divisor = _strict_scalar_divisor(b)
    constant_divisor = isinstance(b, (int, float))
    narrow = dtype in (torch.float16, torch.bfloat16)
    int_dtype = {2: torch.int16, 4: torch.int32, 8: torch.int64}[dtype.itemsize]
    nan_bits = (1 << (dtype.itemsize * 8 - 1)) - 1

    scalar_value = b
    opmath = get_computation_dtype(dtype)

    def fn(a, b=None):
        if constant_divisor:
            b = ops.constant(scalar_value, opmath)
        a = ops.to_dtype(a, opmath)
        b = ops.to_dtype(b, opmath)
        zero = ops.constant(0.0, opmath)
        one = ops.constant(1.0, opmath)
        half = ops.constant(0.5, opmath)
        mod = ops.fmod(a, b)
        if scalar_divisor:
            inv_b = ops.div_rn(one, b)
            quotient = ops.mul(ops.sub(a, mod), inv_b)
            direct = ops.mul(a, inv_b)
        else:
            quotient = ops.div_rn(ops.sub(a, mod), b)
            direct = ops.div_rn(a, b)
        correction = ops.logical_and(
            ops.ne(mod, zero), ops.ne(ops.lt(b, zero), ops.lt(mod, zero))
        )
        quotient = ops.where(correction, ops.sub(quotient, one), quotient)
        floored = ops.floor(quotient)
        if narrow:
            floored = ops.to_dtype(floored, dtype, use_compute_types=False)
            floored = ops.to_dtype(floored, torch.float32)
        rounded = ops.where(
            ops.gt(ops.sub(quotient, floored), half), ops.add(floored, one), floored
        )
        signed_zero = ops.copysign(zero, direct)
        result = ops.where(ops.eq(quotient, zero), signed_zero, rounded)
        result = ops.where(ops.eq(b, zero), direct, result)
        if dtype == torch.float64:
            return result
        nan = ops.to_dtype_bitcast(
            ops.constant(nan_bits, int_dtype), dtype, src_dtype=int_dtype
        )
        return ops.where(ops.isnan(result), nan, result)

    if constant_divisor:
        return make_pointwise(fn)(a)
    if scalar_divisor:
        opmath = get_computation_dtype(dtype)
        return make_pointwise(fn, override_return_dtype=dtype, force_output_cast=True)(
            to_dtype(a, opmath), b
        )
    return make_pointwise(fn)(a, b)


def _floor_div_floating(a, b):
    # Either operand may be a python scalar (e.g. torch.floor_divide(scalar,
    # tensor)); constant_like needs a tensor for dtype/device/size, so seed the
    # constants from whichever operand is a tensor.
    ref = a if isinstance(a, (TensorBox, IRNode)) else b
    dtype = _strict_div_dtype(a, b)
    if dtype is not None:
        return _strict_floor_div_floating(a, b, dtype)
    nan = constant_like(float("nan"))(ref)
    neg_one = constant_like(-1.0)(ref)
    zero = constant_like(0.0)(ref)

    def fn(a, b, nan, neg_one, zero):
        quotient = ops.div_rn(a, b)
        result = ops.floor(quotient)
        a_is_inf = ops.isinf(a)
        a_is_finite = ops.logical_and(
            ops.logical_not(a_is_inf), ops.logical_not(ops.isnan(a))
        )
        # Eager floor division uses a fmod-based implementation. For +/-inf
        # divided by a nonzero divisor, fmod produces NaN. Keep divisor == 0
        # unchanged because eager returns a / b directly.
        a_inf_nonzero_b = ops.logical_and(a_is_inf, ops.ne(b, zero))

        # For finite nonzero a divided by +/-inf, floor(a / b) can produce
        # signed zero. Eager applies Python-style floor-division sign correction,
        # so negative zero direction results become -1.
        finite_nonzero_a_inf_b = ops.logical_and(
            ops.logical_and(a_is_finite, ops.ne(a, zero)),
            ops.logical_and(ops.isinf(b), ops.ne(ops.lt(a, zero), ops.lt(b, zero))),
        )
        result = ops.where(finite_nonzero_a_inf_b, neg_one, result)
        return ops.where(a_inf_nonzero_b, nan, result)

    return make_pointwise(fn)(a, b, nan, neg_one, zero)


@register_lowering(aten.div, type_promotion_kind=None)
def div_mode(a, b, rounding_mode=None):
    if rounding_mode is None:
        return div(a, b)
    (a, b), _ = transform_args(
        [a, b],
        {},
        True,
        ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT,
        False,
        preserve_cpu_scalar_dtype=_strict_div_dtype(a, b) is not None,
    )
    both_integer = is_integer_type(a) and is_integer_type(b)
    both_boolean = is_boolean_type(a) and is_boolean_type(b)

    # floordiv and truncdiv need special handling for integer tensors on Triton,
    # see the discussion at https://github.com/triton-lang/triton/issues/605
    if rounding_mode == "floor":
        if both_boolean:
            raise AssertionError(
                "floordiv operands can not be boolean at the same time"
            )
        # Use div_rn (IEEE round-to-nearest) instead of truediv here because
        # Triton's default division uses an approximate reciprocal, which can
        # produce a result slightly below the true quotient and cause floor()
        # to round down by one.
        return floordiv(a, b) if both_integer else _floor_div_floating(a, b)
    if rounding_mode == "trunc":
        if both_boolean:
            raise AssertionError(
                "truncdiv operands can not be boolean at the same time"
            )
        dtype = _strict_div_dtype(a, b)
        if dtype is not None and _strict_scalar_divisor(b):
            if not isinstance(b, (int, float)):
                return _strict_dynamic_scalar_div(a, b, dtype, truncate=True)
            opmath = torch.float64 if dtype == torch.float64 else torch.float32
            divisor = torch.tensor(b, dtype=opmath).item()
            inv = (
                math.copysign(float("inf"), divisor) if divisor == 0 else 1.0 / divisor
            )
            inv = torch.tensor(inv, dtype=opmath).item()

            def fn(a):
                return ops.trunc(ops.mul(a, ops.constant(inv, opmath)))

            return make_pointwise(fn)(a)
        return truncdiv(a, b) if both_integer else trunc(div(a, b))
    return div(a, b)


def _cuda_mul_native_mutation(node):
    from torch.fx.experimental.proxy_tensor import (
        _is_original_aten_mutation,
        _original_aten_view_mutation_base,
    )

    mutation = node.meta.get("original_aten_mutation")
    return (
        _is_original_aten_mutation(node)
        or _original_aten_view_mutation_base(node) is not None
    ) and (
        not isinstance(mutation, tuple) or node.meta["val"].dtype == mutation[0].dtype
    )


def _original_aten_reference_value(node):
    mutation = node.meta.get("original_aten_mutation")
    return mutation[1] if isinstance(mutation, tuple) else node.meta.get("val")


def _cuda_native_typed_destinations(native, source_value, view_path=()):
    from torch.fx.experimental.proxy_tensor import (
        _replay_original_aten_view,
        disable_proxy_modes_tracing,
    )
    from torch.fx.experimental.symbolic_shapes import (
        _ignore_fresh_unbacked_symbols_tls_context,
        statically_known_true,
        sym_eq,
    )
    from torch.utils._python_dispatch import _disable_current_modes

    from .fx_utils import get_storage

    # A native dtype view can outlive its FX value in the interpreter env.
    typed_sources = (
        (buffer.fx_node, TensorBox.create(buffer))
        for buffer in V.graph.buffers
        if isinstance(buffer, ir.ExternKernel)
        and buffer.fx_node is not None
        and isinstance(buffer.layout, ir.Layout)
    )
    exact = []
    for source, destination in itertools.chain(V.graph.env.items(), typed_sources):
        value = _original_aten_reference_value(source)
        if not (
            isinstance(value, torch.Tensor)
            and isinstance(destination, TensorBox)
            and value.dtype == native.dtype == destination.get_dtype()
            and value.device == native.device
            and get_storage(value) == get_storage(native)
            and statically_known_true(sym_eq(value.size(), source_value.size()))
        ):
            continue
        with (
            disable_proxy_modes_tracing(),
            _disable_current_modes(),
            _ignore_fresh_unbacked_symbols_tls_context(),
        ):
            for view_op, args, kwargs in view_path:
                value = _replay_original_aten_view(value, view_op, args, kwargs, None)
        if (
            value.dtype == native.dtype
            and value.device == native.device
            and value.is_neg() == native.is_neg()
            and value.is_conj() == native.is_conj()
            and get_storage(value) == get_storage(native)
            and statically_known_true(sym_eq(value.size(), native.size()))
            and statically_known_true(sym_eq(value.stride(), native.stride()))
            and statically_known_true(value.storage_offset() == native.storage_offset())
        ):
            destination.realize()
            exact.append(destination)
    return exact


def _cuda_consistent_alias_destination(destinations):
    def alias_root(destination):
        name = destination.get_name()
        seen = OrderedSet()
        while name not in seen:
            seen.add(name)
            buffer = V.graph.try_get_buffer(name)
            if buffer is None:
                return None
            if not isinstance(buffer, ir.Buffer):
                return name
            aliases = buffer.get_inputs_that_alias_output()
            if not aliases:
                return name
            if len(aliases) != 1:
                return None
            name = aliases[0]
        return None

    if not destinations:
        return None
    first = destinations[0]
    root = alias_root(first)
    if root is None or any(
        alias_root(destination) != root
        or destination.get_layout() != first.get_layout()
        for destination in destinations[1:]
    ):
        return None
    return first


def _cuda_native_mutation_destination(node, native_destination=None, input_node=None):
    from torch.fx.experimental.symbolic_shapes import statically_known_true, sym_eq

    from .fx_utils import get_storage

    if native_destination is None:
        mutation = node.meta.get("original_aten_mutation")
        if not isinstance(mutation, tuple) or not isinstance(mutation[0], torch.Tensor):
            return None
        native_destination = mutation[0]
    if not statically_known_true(
        sym_eq(native_destination.size(), node.meta["val"].size())
    ):
        # Resizing an out= tensor is not a write into its existing layout.
        return None
    if V.graph.sizevars.statically_known_equals(
        sympy.prod(convert_symint_to_expr(s) for s in native_destination.size()), 0
    ):
        return None
    exact = _cuda_native_typed_destinations(native_destination, native_destination)
    if exact:
        typed = _cuda_consistent_alias_destination(exact)
        return (typed, native_destination) if typed is not None else None

    destinations = []
    sources = V.graph.env.items()
    if input_node is not None:
        sources = itertools.chain(
            sources, ((input_node, V.graph.graph_inputs[input_node.target]),)
        )
    for source, destination in sources:
        value = _original_aten_reference_value(source)
        if isinstance(value, torch.Tensor) and get_storage(value) == get_storage(
            native_destination
        ):
            destination.realize()
            storage, layout = ir.as_storage_and_layout(destination, freeze=False)
            offset_bytes = (
                layout.offset * value.element_size()
                + convert_symint_to_expr(native_destination.storage_offset())
                * native_destination.element_size()
                - convert_symint_to_expr(value.storage_offset()) * value.element_size()
            )
            native_layout = ir.FixedLayout(
                native_destination.device,
                native_destination.dtype,
                [convert_symint_to_expr(s) for s in native_destination.size()],
                [convert_symint_to_expr(s) for s in native_destination.stride()],
                sympy.expand(offset_bytes / native_destination.element_size()),
            )
            destinations.append(
                TensorBox(ir.ReinterpretView(data=storage, layout=native_layout))
            )
    if not destinations or any(
        destination.get_name() != destinations[0].get_name()
        or destination.get_layout() != destinations[0].get_layout()
        for destination in destinations[1:]
    ):
        return None
    destination = destinations[0]
    storage, layout = ir.as_storage_and_layout(destination, freeze=False)
    if storage.dtype != native_destination.dtype:
        # A write needs a tensor pointer with the native dtype. A bitcast view
        # only changes loaded values and cannot change the destination pointer.
        offset_bytes = layout.offset * native_destination.element_size()
        base_offset = sympy.floor(offset_bytes / storage.dtype.itemsize)
        base = as_strided(
            TensorBox(storage),
            [math.ceil(native_destination.element_size() / storage.dtype.itemsize)],
            [1],
            base_offset,
            storage_offset_relative_to_input_storage=False,
        )
        typed = TensorBox.create(
            ir.ComplexView.create(aten.view.dtype, base, native_destination.dtype)
        )
        typed.realize()
        typed_storage, typed_layout = ir.as_storage_and_layout(typed, freeze=False)
        destination = TensorBox(
            ir.ReinterpretView(
                data=typed_storage,
                layout=ir.FixedLayout(
                    layout.device,
                    layout.dtype,
                    layout.size,
                    layout.stride,
                    typed_layout.offset
                    + (offset_bytes - base_offset * storage.dtype.itemsize)
                    / native_destination.element_size(),
                ),
            )
        )
    return destination, native_destination


def _cuda_view_copy_destination(node):
    from torch.fx.experimental.symbolic_shapes import statically_known_true, sym_eq
    from torch.fx.passes.reinplace import _is_view_op, _VIEW_INVERSE_MAP

    from .fx_utils import get_node_storage

    mutation = node.meta.get("original_aten_mutation")
    value = node.meta.get("val")
    if not (
        config.strict_pointwise
        and isinstance(
            original := node.meta.get("original_aten"), torch._ops.OpOverload
        )
        and original._schema.is_mutable
        and isinstance(node.target, torch._ops.OpOverload)
        and _is_view_op(node.target)
        and isinstance(mutation, tuple)
        and isinstance(native := mutation[0], torch.Tensor)
        and is_strict_cuda_triton(native.device)
        and isinstance(value, torch.Tensor)
        and value.dtype != native.dtype
        and node.args
        and isinstance(source := node.args[0], torch.fx.Node)
        and isinstance(source_value := source.meta.get("val"), torch.Tensor)
        and source_value.dtype == native.dtype
    ):
        return None
    view_path = []
    leaf = source
    while isinstance(leaf, torch.fx.Node) and leaf.target in _VIEW_INVERSE_MAP:
        args, kwargs = pytree.tree_map(
            lambda arg: arg.meta["val"] if isinstance(arg, torch.fx.Node) else arg,
            (leaf.args[2:], leaf.kwargs),
        )
        view_path.append((_VIEW_INVERSE_MAP[leaf.target], args, kwargs))
        leaf = leaf.args[1]
    from torch.fx.experimental.proxy_tensor import _is_original_aten_mutation

    producer = leaf
    while isinstance(producer, torch.fx.Node):
        if _is_original_aten_mutation(producer):
            break
        if (
            _is_view_op(producer.target)
            or producer.meta.get("original_aten") != original
            or not producer.args
            or not isinstance(producer.args[0], torch.fx.Node)
        ):
            break
        producer = producer.args[0]
    if not isinstance(producer, torch.fx.Node) or not _is_original_aten_mutation(
        producer
    ):
        # A decomposed inverse writes through schema views of a fresh clone.
        writes = []
        for writer in node.graph.find_nodes(
            op="call_function", target=aten.copy_.default
        ):
            if len(writer.args) < 2:
                continue
            destination = writer.args[0]
            path = []
            while (
                destination is not source
                and isinstance(destination, torch.fx.Node)
                and isinstance(destination.target, torch._ops.OpOverload)
                and _is_view_op(destination.target)
                and destination.args
                and get_node_storage(destination) == get_node_storage(source)
            ):
                args, kwargs = pytree.tree_map(
                    lambda arg: arg.meta["val"]
                    if isinstance(arg, torch.fx.Node)
                    else arg,
                    (destination.args[1:], destination.kwargs),
                )
                path.append((destination.target, args, kwargs))
                destination = destination.args[0]
            if destination is source:
                writes.append((writer.args[1], path[::-1]))
        if len(writes) != 1 or view_path:
            return None
        producer, view_path = writes[0]
        producer_mutation = (
            producer.meta.get("original_aten_mutation")
            if isinstance(producer, torch.fx.Node)
            else None
        )
        if not (
            isinstance(producer, torch.fx.Node)
            and _is_original_aten_mutation(producer)
            and producer.meta.get("original_aten") == original
            and isinstance(producer_mutation, tuple)
            and isinstance(partial := producer_mutation[0], torch.Tensor)
            and partial.dtype == native.dtype
            and partial.device == native.device
            and get_node_storage(source) is not None
            and partial.untyped_storage() == native.untyped_storage()
        ):
            return None
        native = partial
    if view_path:
        destination = _cuda_consistent_alias_destination(
            _cuda_native_typed_destinations(native, source_value, view_path)
        )
    else:
        if not statically_known_true(
            sym_eq(source_value.size(), native.size())
        ) or get_node_storage(node) != get_node_storage(source):
            return None
        recovered = _cuda_native_mutation_destination(source, native)
        destination = recovered[0] if recovered is not None else None
    return (destination, view_path) if destination is not None else None


def _cuda_replay_view_path(value, view_path):
    for view_op, args, kwargs in view_path:
        args, kwargs = pytree.tree_map(
            lambda arg: convert_symint_to_expr(arg)
            if isinstance(arg, torch.SymInt)
            else arg,
            (args, kwargs),
        )
        value = lowerings[view_op](value, *args, **kwargs)
    return value


def _cuda_mul_mutation_storage_nodes(graph):
    from torch.fx.experimental.proxy_tensor import _original_aten_view_mutation_base

    from .fx_utils import get_node_storage, get_storage

    nodes = list(graph.nodes)
    reaches_mul = OrderedSet()
    for current in reversed(nodes):
        for user in current.users:
            if (
                user.target == aten.mul.Tensor
                and user.meta.get("original_aten", user.target)
                in (aten.mul.Tensor, aten.mul_.Tensor)
                and all(
                    isinstance(arg, torch.fx.Node)
                    and isinstance(value := arg.meta.get("val"), torch.Tensor)
                    and value.dtype == torch.float64
                    and (
                        value.device.type == "cuda"
                        or (value.device.type == "cpu" and value.ndim == 0)
                    )
                    for arg in user.args[:2]
                )
            ):
                reaches_mul.add(current)
                break
            if user not in reaches_mul or not user.args:
                continue
            if user.args[0] is not current:
                if (
                    len(user.args) > 1
                    and user.args[1] is current
                    and _original_aten_view_mutation_base(user) is not None
                ):
                    reaches_mul.add(current)
                    break
                continue
            mutation = user.meta.get("original_aten_mutation")
            current_mutation = current.meta.get("original_aten_mutation")
            value = (
                current_mutation[0]
                if isinstance(current_mutation, tuple)
                and _cuda_mul_native_mutation(current)
                else _original_aten_reference_value(current)
            )
            native_alias = (
                isinstance(mutation, tuple)
                and isinstance(value, torch.Tensor)
                and isinstance(mutation[0], torch.Tensor)
                and get_storage(value) == get_storage(mutation[0])
            )
            if (_cuda_mul_native_mutation(user) and native_alias) or (
                get_node_storage(current) is not None
                and get_node_storage(current) == get_node_storage(user)
            ):
                reaches_mul.add(current)
                break
    return OrderedSet(
        node
        for node in nodes
        if node in reaches_mul
        and isinstance(value := node.meta.get("val"), torch.Tensor)
        and _cuda_mul_native_mutation(node)
        and is_strict_cuda_triton(value.device)
    )


def _cuda_pointwise_execution(inputs, values, *, native_output=None, with_chunks=False):
    from torch._tensor_iterator import binary_op, TensorIterator
    from torch.utils._python_dispatch import _disable_current_modes

    chunks = None
    geometry = []
    for inp, value in zip(inputs, values):
        data = inp
        while isinstance(data, (MutableBox, BaseView)):
            data = data.data
        if isinstance(data, ir.Buffer) and not isinstance(data, ir.ComputedBuffer):
            _, layout = ir.as_storage_and_layout(inp, freeze=False)
            geometry.append((inp.get_size(), layout.stride))
        else:
            geometry.append((value.shape, value.stride()))
    if with_chunks:
        # Native's recursive split decisions require concrete byte extents.
        # Guard backed symbolic geometry so a different shape recompiles.
        geometry = [
            (
                V.graph.sizevars.guard_int_seq(
                    [convert_symint_to_expr(s) for s in size]
                ),
                V.graph.sizevars.guard_int_seq(
                    [convert_symint_to_expr(s) for s in stride]
                ),
            )
            for size, stride in geometry
        ]
    if any(
        isinstance(s, torch.SymInt)
        or (isinstance(s, sympy.Expr) and bool(s.free_symbols))
        for size, stride in geometry
        for s in (*size, *stride)
    ):
        # For symbolic geometry, match TensorIterator's byte strides to the fresh
        # dense output. Singleton dimensions do not constrain coalescing.
        output = (
            native_output
            if native_output is not None
            else V.graph.current_node.meta["val"]
        )
        strides = tuple(convert_symint_to_expr(s) for s in output.stride())
        shape = tuple(convert_symint_to_expr(s) for s in output.shape)
        conditions = []
        for size, stride in geometry:
            pad = len(shape) - len(size)
            in_shape = (sympy.Integer(1),) * pad + tuple(
                convert_symint_to_expr(s) for s in size
            )
            in_stride = (sympy.Integer(0),) * pad + tuple(
                convert_symint_to_expr(s) for s in stride
            )
            conditions.extend(
                sympy.Or(
                    sympy.Eq(size, 1),
                    sympy.And(sympy.Eq(size, inp_size), sympy.Eq(stride, inp_stride)),
                )
                for size, inp_size, stride, inp_stride in zip(
                    shape, in_shape, strides, in_stride
                )
            )
        contiguous = sympy.And(*conditions)
    else:
        with _disable_current_modes():
            meta_inputs = [
                torch.empty_strided(
                    tuple(int(s) for s in size),
                    tuple(int(s) for s in stride),
                    dtype=value.dtype,
                    device="meta",
                )
                for value, (size, stride) in zip(values, geometry)
            ]
            if native_output is None:
                iterator = binary_op(None, *meta_inputs)
            else:
                output = torch.empty_strided(
                    V.graph.sizevars.guard_int_seq(
                        [convert_symint_to_expr(s) for s in native_output.shape]
                    )
                    if with_chunks
                    else native_output.shape,
                    V.graph.sizevars.guard_int_seq(
                        [convert_symint_to_expr(s) for s in native_output.stride()]
                    )
                    if with_chunks
                    else native_output.stride(),
                    dtype=values[0].dtype,
                    device="meta",
                )
                iterator = TensorIterator(
                    outputs=[output],
                    const_inputs=meta_inputs,
                    promote_inputs_to_common_dtype=True,
                    cast_common_dtype_to_outputs=True,
                    enforce_safe_casting_to_output=True,
                )
        if not iterator.is_contiguous and not with_chunks:
            return None
        strides = tuple(iterator.output().stride())
        contiguous = sympy.true if iterator.is_contiguous else sympy.false
        if with_chunks:
            chunks = inductor_prims._cuda_pointwise_chunks(
                tuple(iterator.shape),
                [tuple(iterator.strides(i)) for i in range(iterator.ntensors)],
            )
    alignments: list[tuple[str | None, sympy.Expr]] = []
    for inp, value in zip(inputs, values):
        data = inp
        while isinstance(data, (MutableBox, BaseView)):
            data = data.data
        if isinstance(data, (ir.Loops, ir.ComputedBuffer)):
            # A fused native pointwise result has a fresh allocator-aligned base.
            alignments.append((None, convert_symint_to_expr(value.storage_offset())))
        elif isinstance(data, ir.Buffer):
            # IR input pointers already include their own runtime storage offset.
            storage, layout = ir.as_storage_and_layout(inp, freeze=False)
            alignments.append((storage.get_name(), layout.offset))
        else:
            raise NotImplementedError(
                "strict CUDA pointwise execution requires original operand pointer provenance"
            )
    V.graph.preserve_input_alignment(name for name, _ in alignments if name is not None)
    if with_chunks:
        if chunks is None:
            raise AssertionError("native pointwise chunks require concrete geometry")
        return strides, alignments, contiguous, chunks
    return strides, alignments, contiguous


def _cuda_pointwise_iteration(index, ranges, execution):
    strides, alignments, contiguous = execution

    def native_contiguous(expr):
        if expr in (sympy.true, sympy.false):
            return ops.constant(bool(expr), torch.bool)
        if isinstance(expr, sympy.Equality):
            return ops.eq(*(ops.index_expr(arg, torch.int64) for arg in expr.args))
        operation = ops.logical_and if isinstance(expr, sympy.And) else ops.logical_or
        result = native_contiguous(expr.args[0])
        for arg in expr.args[1:]:
            result = operation(result, native_contiguous(arg))
        return result

    for name, _ in alignments:
        if name is not None:
            # Alignment observes the backing pointer even when values come from
            # a clone. Retain its lifetime before scheduling.
            ops.load(name, sympy.Integer(0))
    return (
        ops.index_expr(sum(i * s for i, s in zip(index, strides)), torch.int64),
        ops.index_expr(sympy_product(ranges), torch.int64),
        tuple(
            (name, ops.index_expr(offset, torch.int64)) for name, offset in alignments
        ),
        native_contiguous(contiguous),
    )


@register_lowering(inductor_prims.cuda_pointwise_iteration, type_promotion_kind=None)
def cuda_pointwise_iteration(
    inputs, contiguous_output=True, *, vectorized_tail=False, unroll_prefix=0
):
    if not all(
        inp.get_dtype() == inputs[0].get_dtype()
        and inp.get_dtype()
        in (torch.float64, torch.complex32, torch.complex64, torch.complex128)
        and is_strict_cuda_triton(inp.get_device())
        for inp in inputs
    ):
        raise NotImplementedError(
            "native CUDA pointwise geometry requires matching strict float64 or complex inputs"
        )
    node = V.graph.current_node
    values = [arg.meta["val"] for arg in cast(list[torch.fx.Node], node.args[0])]
    output = node.meta["val"][0]
    if vectorized_tail or unroll_prefix or inputs[0].get_dtype().is_complex:
        return _cuda_pointwise_prefix_masks(
            inputs, values, output, vectorized_tail, unroll_prefix
        )
    execution = _cuda_pointwise_execution(inputs, values, native_output=output)
    ranges = [convert_symint_to_expr(size) for size in output.shape]

    def mask(vectorized):
        def inner_fn(index):
            if execution is None:
                return ops.constant(False, torch.bool)
            native_index, numel, alignments, contiguous = _cuda_pointwise_iteration(
                index, ranges, execution
            )
            operation = (
                ops.cuda_pointwise_vectorized
                if vectorized
                else ops.cuda_pointwise_unrolled
            )
            return operation(native_index, numel, contiguous, alignments=alignments)

        return Pointwise.create(
            device=inputs[0].get_device(),
            dtype=torch.bool,
            ranges=ranges,
            inner_fn=inner_fn,
        )

    return mask(False), mask(True)


def _cuda_pointwise_prefix_masks(
    inputs, values, output, vectorized_tail, unroll_prefix
):
    strides, alignments, contiguous, chunks = _cuda_pointwise_execution(
        inputs, values, native_output=output, with_chunks=True
    )
    itemsize = inputs[0].get_dtype().itemsize
    # A complex pointer cannot be loaded by Triton. Bind the same storage through
    # a supported real view while keeping geometry in original complex bytes.
    if inputs[0].get_dtype().is_complex:
        for i, (name, offset) in enumerate(alignments):
            if name is not None:
                components = TensorBox.create(
                    ir.ComplexView.create(aten.view_as_real.default, inputs[i])
                )
                storage, _ = ir.as_storage_and_layout(components, freeze=False)
                alignments[i] = (storage.get_name(), sympy.Integer(0))
    ranges = [convert_symint_to_expr(size) for size in output.shape]

    def mask(vectorized):
        def inner_fn(index):
            result = ops.constant(False, torch.bool)
            physical = sum(i * s for i, s in zip(index, strides)) * itemsize
            for chunk in chunks:
                coordinates, remainder, local, count = (
                    inductor_prims._cuda_pointwise_chunk_index(
                        physical, chunk, floor_div=FloorDiv, mod=sympy.Mod
                    )
                )
                active = ops.ge(
                    ops.index_expr(physical, torch.int64),
                    ops.constant(chunk.offsets[0], torch.int64),
                )
                active = ops.logical_and(
                    active,
                    ops.eq(
                        ops.index_expr(remainder, torch.int64),
                        ops.constant(0, torch.int64),
                    ),
                )
                for coord, size in zip(coordinates, chunk.shape):
                    active = ops.logical_and(
                        active,
                        ops.lt(
                            ops.index_expr(coord, torch.int64),
                            ops.constant(size, torch.int64),
                        ),
                    )
                dense = (
                    count == 1
                    or len(chunk.shape) == 1
                    and all(s[0] == itemsize for s in chunk.strides)
                )
                chunk_alignments = [
                    (name, ops.index_expr(offset + advance // itemsize, torch.int64))
                    for (name, offset), advance in zip(alignments, chunk.offsets[1:])
                ]
                chunk_alignments.append(
                    (None, ops.constant(chunk.offsets[0] // itemsize, torch.int64))
                )
                for name, _ in alignments:
                    if name is not None:
                        ops.load(name, sympy.Integer(0))
                operation = (
                    ops.cuda_pointwise_vectorized
                    if vectorized
                    else ops.cuda_pointwise_unrolled
                )
                selected = operation(
                    ops.index_expr(local, torch.int64),
                    ops.constant(count, torch.int64),
                    ops.constant(dense, torch.bool),
                    alignments=tuple(chunk_alignments),
                    itemsize=itemsize,
                    vectorized_tail=vectorized_tail,
                    unroll_prefix=unroll_prefix,
                )
                result = ops.logical_or(result, ops.logical_and(active, selected))
            return result

        return Pointwise.create(
            device=inputs[0].get_device(),
            dtype=torch.bool,
            ranges=ranges,
            inner_fn=inner_fn,
        )

    return mask(False), mask(True)


@register_lowering([aten.mul], type_promotion_kind=None)
def mul(a, b):
    (a, b), _ = transform_args(
        [a, b], {}, True, ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT, False
    )
    for tensor, scalar in ((a, b), (b, a)):
        if (
            isinstance(tensor, TensorBox)
            and isinstance(scalar, (int, float, sympy.Basic))
            and is_strict_cuda_triton(tensor.get_device())
            and tensor.get_dtype() in (torch.float16, torch.bfloat16)
        ):
            return make_pointwise(ops.mul, round_scalars_to_tensor_dtype=True)(
                tensor, scalar
            )
    for tensor, scalar in ((a, b), (b, a)):
        if (
            isinstance(tensor, TensorBox)
            and isinstance(scalar, (int, float, complex))
            and tensor.get_dtype() in (torch.complex64, torch.complex128)
            and is_strict_cuda_triton(tensor.get_device())
        ):
            real, imag = complex_components(tensor)
            dtype = real.get_dtype()
            scale = complex(scalar)

            def real_product(x, y):
                return ops.fma(
                    x,
                    ops.constant(scale.real, dtype),
                    ops.neg(ops.mul(y, ops.constant(scale.imag, dtype))),
                )

            def imag_product(x, y):
                return ops.fma(
                    ops.constant(scale.real, dtype),
                    y,
                    ops.mul(ops.constant(scale.imag, dtype), x),
                )

            parts = cat(
                (
                    unsqueeze(make_pointwise(real_product)(real, imag), -1),
                    unsqueeze(make_pointwise(imag_product)(real, imag), -1),
                ),
                -1,
            )
            node = V.graph.current_node
            fake = node.meta.get("val") if node is not None else None
            strides = (
                [s * 2 for s in fake.stride()] + [1]
                if fake is not None
                else ir.FlexibleLayout.contiguous_strides(parts.get_size())
            )
            parts = ir.ExternKernel.require_exact_strides(parts, strides)
            return TensorBox.create(
                ir.ComplexView.create(aten.view_as_complex.default, parts)
            )
    if is_boolean_type(a) and is_boolean_type(b):
        return logical_and(a, b)
    return make_pointwise(ops_wrapper(aten.mul.__name__))(a, b)


register_pointwise_op("mul")


def get_constant_value(x: ir.IRNode) -> ir.Constant | None:
    """Try convert an arbitrary IR node into an ir.Constant value"""

    # First try unwrapping the IRNode to see if it is already an ir.Constant
    # Optional step, but avoids unnecessary inner_fn evaluation.
    if isinstance(x, ir.MutableBox):
        return get_constant_value(x.data)
    if isinstance(x, ir.BaseView):
        return get_constant_value(x.unwrap_view())
    if isinstance(x, ir.Constant):
        return x

    # If the unwrapped node is not an ir.Constant, try evaluating inner_fn
    # to see if the returned value is from an `ops.constant` call
    if not isinstance(x, ir.Loops):
        return None

    handler = torch._inductor.ops_handler.ExtractConstantsHandler(x.get_device())
    with (
        V.set_ops_handler(handler),
        patch.object(ir.FlexibleLayout, "allow_indexing", True),
    ):
        out = x.inner_fn(*x.inner_fn_args())

    if not (isinstance(out, torch._inductor.virtualized.OpsValue)):
        raise AssertionError(
            "expected: isinstance(out, torch._inductor.virtualized.OpsValue)"
        )
    if isinstance(out.value, ir.Constant):
        return out.value
    return None


# NOTE: prims.div maps to a / b in C, so performs truncation division on
#   integer inputs and true division for floating and complex inputs.
@register_lowering([prims.div], broadcast=True)
def div_prim(a, b):
    is_integral = all(is_boolean_type(x) or is_integer_type(x) for x in [a, b])

    if is_integral:
        return truncdiv(a, b)

    # Disable CPU optimization to avoid precision issues.
    # see https://github.com/pytorch/pytorch/issues/157959
    if (
        (divisor := get_constant_value(b)) is not None
        and a.get_device().type != "cpu"
        and _strict_div_dtype(a, b) is None
    ):
        # Replace divide by constant with multiply by reciprocal

        if divisor.value == 0:
            reciprocal = math.copysign(float("inf"), divisor.value)
        else:
            reciprocal = 1.0 / divisor.value
        return mul(a, reciprocal)

    def fn(*args):
        return ops.truediv(*args)

    return make_pointwise(fn)(a, b)


register_pointwise_op("truediv")


@register_lowering(
    [aten.true_divide, aten.div.Tensor],
    type_promotion_kind=None,
)
def div(a, b):
    (a, b), _ = transform_args(
        [a, b],
        {},
        True,
        ELEMENTWISE_TYPE_PROMOTION_KIND.INT_TO_FLOAT,
        False,
        preserve_cpu_scalar_dtype=_strict_div_dtype(a, b) is not None,
    )
    dtype = _strict_div_dtype(a, b)
    if dtype is not None and isinstance(b, (int, float)):
        # Eager computes the reciprocal on the host in double, then casts to opmath.
        reciprocal = math.copysign(float("inf"), b) if b == 0 else 1.0 / b
        return mul(a, reciprocal)
    if dtype is not None and _strict_scalar_divisor(b):
        return _strict_dynamic_scalar_div(a, b, dtype)
    a, b = promote_constants(
        (a, b), type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.INT_TO_FLOAT
    )
    if dtype is not None and dtype in (torch.float16, torch.bfloat16):

        def narrow_div(a, b):
            return ops.div_rn(
                ops.to_dtype(a, torch.float32), ops.to_dtype(b, torch.float32)
            )

        return make_pointwise(narrow_div, force_output_cast=True)(a, b)
    return div_prim(a, b)


@register_lowering([aten.fmod, prims.fmod], broadcast=True)
def fmod(a, b):
    is_integral = is_boolean_type(a) or is_integer_type(a)

    if is_integral:

        def fn(a, b):
            return ops.mod(a, b)

    else:

        def fn(a, b):
            return ops.fmod(a, b)

    return make_pointwise(fn)(a, b)


def _strict_reduction_layout_eligible(axis, dtype) -> bool:
    current_node = V.graph.current_node
    if (
        current_node is None
        or config.numerics != "strict"
        or current_node.target not in (aten.sum.dim_IntList, aten.prod.dim_int)
        or dtype is not None
        or axis is None
        or not has_triton_reduction_ordering()
    ):
        return False
    dims = [axis] if isinstance(axis, int) else list(axis)
    if len(dims) != 1:
        return False

    fx_input = current_node.args[0]
    if not isinstance(fx_input, torch.fx.Node):
        return False
    value = fx_input.meta.get("val")
    if not isinstance(value, torch.Tensor) or value.dtype not in {
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
    }:
        return False
    if (
        not value.is_cuda
        or torch.version.hip is not None
        or not is_triton(value.device)
    ):
        return False

    dim = dims[0] + value.ndim if dims[0] < 0 else dims[0]
    if not 0 <= dim < value.ndim:
        return False
    sizes = [convert_symint_to_expr(size) for size in value.shape]
    strides = [convert_symint_to_expr(stride) for stride in value.stride()]
    sizevars = V.graph.sizevars
    outer = [
        (size, stride)
        for i, (size, stride) in enumerate(zip(sizes, strides))
        if i != dim and not sizevars.statically_known_equals(size, 1)
    ]
    collapsible = all(
        sizevars.statically_known_equals(slow_stride, fast_stride * fast_size)
        for (_, slow_stride), (fast_size, fast_stride) in itertools.pairwise(outer)
    )
    if sizevars.statically_known_equals(sizes[dim], 1):
        if not outer:
            return sizevars.statically_known_equals(strides[0], 1) and all(
                sizevars.statically_known_equals(stride, 0)
                or sizevars.statically_known_equals(stride, 1)
                for stride in strides[1:]
            )
        return collapsible and sizevars.statically_known_equals(outer[-1][1], 1)
    if not sizevars.statically_known_equals(strides[dim], 1):
        return False
    if any(
        not sizevars.statically_known_true(sympy.Gt(stride, 1)) for _, stride in outer
    ):
        return False
    return collapsible


fallback_sum = fallback_handler(aten.sum.dim_IntList, add_to_fallback_set=False)


@register_lowering([aten.sum, prims.sum])
def sum_(x, axis=None, keepdims=False, *, dtype=None):
    if (
        config.strict_reduction
        and is_strict_cuda_triton(x.get_device())
        and x.get_dtype()
        in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
        and (
            dtype is None
            or dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
        )
    ):
        from torch._native.registry import native_decomp_table

        if aten.sum.dim_IntList in native_decomp_table(
            overrides_only=True
        ) and _strict_reduction_layout_eligible(axis, dtype):
            fn = make_reduction(
                "sum", override_return_dtype=dtype, strict_reduction=True
            )
            return fn(x, axis, keepdims, dtype=dtype)

        from .kernel.cuda_native_sum import cuda_native_sum

        return cuda_native_sum(x, axis, keepdims, dtype)
    strict_reduction = _strict_reduction_layout_eligible(axis, dtype)
    if (
        config.strict_reduction
        and not strict_reduction
        and x.get_device().type == "cuda"
        and torch.version.hip is None
        and (x.get_dtype().is_floating_point or x.get_dtype().is_complex)
        and (dtype is None or dtype.is_floating_point or dtype.is_complex)
    ):
        if (
            dtype is None
            or dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
        ) and x.get_dtype() in (
            torch.float16,
            torch.bfloat16,
            torch.float32,
            torch.float64,
        ):
            from .kernel.cuda_native_sum import cuda_native_sum

            return cuda_native_sum(x, axis, keepdims, dtype)
        node = V.graph.current_node
        if (
            node is not None
            and node.target
            in (
                aten.sum.default,
                aten.sum.dim_IntList,
                prims.sum.default,
            )
            and isinstance(node.args[0], torch.fx.Node)
        ):
            x = constrain_to_fake_tensor(x, node.args[0].meta.get("val"))
        dims = [axis] if isinstance(axis, int) else axis
        return fallback_sum(x, dims, keepdims, dtype=dtype)
    if (
        is_integer_dtype(x.get_dtype()) or is_boolean_dtype(x.get_dtype())
    ) and dtype is None:
        dtype = torch.int64

    fn = make_reduction(
        "sum", override_return_dtype=dtype, strict_reduction=strict_reduction
    )
    return fn(x, axis, keepdims, dtype=dtype)


fallback_cumsum = fallback_handler(aten.cumsum.default)
fallback_cumprod = fallback_handler(aten.cumprod.default)
fallback_logcumsumexp = fallback_handler(aten.logcumsumexp.default)
fallback_cummax = fallback_handler(aten.cummax.default)
fallback_cummin = fallback_handler(aten.cummin.default)


@register_lowering(aten.cumsum)
def cumsum(x, axis=None, dtype=None):
    if (
        is_integer_dtype(x.get_dtype()) or is_boolean_dtype(x.get_dtype())
    ) and dtype is None:
        dtype = torch.int64

    if len(x.get_size()) == 0:
        if axis not in [0, -1]:
            raise AssertionError("expected: axis in [0, -1]")
        dtype = dtype or x.get_dtype()
        return to_dtype(x, dtype, copy=True)

    def combine_fn(a_tuple, b_tuple):
        (a,) = a_tuple
        (b,) = b_tuple
        return (ops.add(a, b),)

    kwargs = _make_scan_inner(x, axis=axis, dtype=dtype)
    (result,) = ir.Scan.create(**kwargs, combine_fn=combine_fn)
    if result is None:
        return fallback_cumsum(x, dim=axis, dtype=dtype)
    return result


@register_lowering(aten.cumprod)
def cumprod(x, axis=None, dtype=None):
    if (
        is_integer_dtype(x.get_dtype()) or is_boolean_dtype(x.get_dtype())
    ) and dtype is None:
        dtype = torch.int64

    if len(x.get_size()) == 0:
        if axis not in [0, -1]:
            raise AssertionError("expected: axis in [0, -1]")
        dtype = dtype or x.get_dtype()
        return to_dtype(x, dtype, copy=True)

    def combine_fn(a_tuple, b_tuple):
        (a,) = a_tuple
        (b,) = b_tuple
        return (ops.mul(a, b),)

    kwargs = _make_scan_inner(x, axis=axis, dtype=dtype)
    (result,) = ir.Scan.create(**kwargs, combine_fn=combine_fn)
    if result is None:
        return fallback_cumprod(x, dim=axis, dtype=dtype)
    return result


@register_lowering(aten.logcumsumexp)
def logcumsumexp(x, dim):
    def log_add_exp_helper(a_tuple, b_tuple):
        (a,) = a_tuple
        (b,) = b_tuple
        min_v = ops.minimum(a, b)
        max_v = ops.maximum(a, b)
        mask = (min_v != max_v) | (~ops.isinf(min_v))
        return (ops.where(mask, ops.log1p(ops.exp(min_v - max_v)) + max_v, a),)

    dtype = x.get_dtype()
    if len(x.get_size()) == 0:
        if dim not in [0, -1]:
            raise AssertionError("expected: dim in [0, -1]")
        return clone(x)

    kwargs = _make_scan_inner(x, axis=dim, dtype=dtype)
    (result,) = ir.Scan.create(**kwargs, combine_fn=log_add_exp_helper)
    if result is None:
        return fallback_logcumsumexp(x, dim=dim)
    return result


@register_lowering(aten.cummax, type_promotion_kind=None)
def cummax(x, axis=None):
    if len(x.get_size()) == 0:
        if axis not in [0, -1]:
            raise AssertionError("expected: axis in [0, -1]")
        return clone(x), empty_like(x, dtype=torch.int64)

    dtype = x.get_dtype()
    combine_fn = ir.get_reduction_combine_fn(
        "argmax", dtype=dtype, arg_break_ties_left=False
    )

    kwargs = _make_scan_inner(x, axis=axis, dtype=dtype)
    kwargs["dtypes"] = (dtype, torch.int64)
    kwargs["inner_fns"] = (
        x.make_loader(),
        lambda idx: ops.index_expr(idx[axis], torch.int64),
    )
    values, indices = ir.Scan.create(**kwargs, combine_fn=combine_fn)  # type: ignore[arg-type]
    if values is None:
        return fallback_cummax(x, dim=axis)
    return values, indices


@register_lowering(aten.cummin, type_promotion_kind=None)
def cummin(x, axis=None):
    if len(x.get_size()) == 0:
        if axis not in [0, -1]:
            raise AssertionError("expected: axis in [0, -1]")
        return clone(x), empty_like(x, dtype=torch.int64)

    dtype = x.get_dtype()
    combine_fn = ir.get_reduction_combine_fn(
        "argmin", dtype=dtype, arg_break_ties_left=False
    )

    kwargs = _make_scan_inner(x, axis=axis, dtype=dtype)
    kwargs["dtypes"] = (dtype, torch.int64)
    kwargs["inner_fns"] = (
        x.make_loader(),
        lambda idx: ops.index_expr(idx[axis], torch.int64),
    )
    values, indices = ir.Scan.create(**kwargs, combine_fn=combine_fn)  # type: ignore[arg-type]
    if values is None:
        return fallback_cummin(x, dim=axis)
    return values, indices


@register_lowering(aten.prod)
def prod(x, axis=None, keepdims=False, *, dtype=None):
    strict_reduction = _strict_reduction_layout_eligible(axis, dtype)
    if (
        is_integer_dtype(x.get_dtype()) or is_boolean_dtype(x.get_dtype())
    ) and dtype is None:
        dtype = torch.int64

    fn = make_reduction(
        "prod", override_return_dtype=dtype, strict_reduction=strict_reduction
    )
    return fn(x, axis, keepdims, dtype=dtype)


def _current_node_uses_all_tuple_outputs(indices: tuple[int, ...]) -> bool:
    current_node = V.graph.current_node
    if current_node is None:
        return True

    used_indices: OrderedSet[int] = OrderedSet()
    for user in current_node.users:
        if (
            user.op == "call_function"
            and user.target is operator.getitem
            and len(user.args) >= 2
            and isinstance(user.args[1], int)
        ):
            if len(user.users) > 0:
                used_indices.add(user.args[1])
        else:
            return True

    return all(index in used_indices for index in indices)


@register_lowering(aten.any)
def reduce_any(x, dim=None, keepdim=False):
    x = to_dtype(x, torch.bool)
    return make_reduction("any")(x, axis=dim, keepdims=keepdim)


@register_lowering(aten.max, type_promotion_kind=None)
def reduce_max(x, dim=None, keepdim=False):
    if dim is not None:
        if is_triton(x) and x.get_dtype() != torch.bool:
            if _current_node_uses_all_tuple_outputs((0, 1)):
                return reduce_argmax_with_value(x, axis=dim, keepdims=keepdim)
            return (
                reduce_argmax_value(x, axis=dim, keepdims=keepdim),
                reduce_argmax(x, axis=dim, keepdims=keepdim),
            )
        return (
            reduce_amax(x, axis=dim, keepdims=keepdim),
            reduce_argmax(x, axis=dim, keepdims=keepdim),
        )

    return reduce_amax(x, axis=None, keepdims=keepdim)


@register_lowering(aten.min, type_promotion_kind=None)
def reduce_min(x, dim=None, keepdim=False):
    if dim is not None:
        if is_triton(x) and x.get_dtype() != torch.bool:
            if _current_node_uses_all_tuple_outputs((0, 1)):
                return reduce_argmin_with_value(x, axis=dim, keepdims=keepdim)
            return (
                reduce_argmin_value(x, axis=dim, keepdims=keepdim),
                reduce_argmin(x, axis=dim, keepdims=keepdim),
            )
        return (
            reduce_amin(x, axis=dim, keepdims=keepdim),
            reduce_argmin(x, axis=dim, keepdims=keepdim),
        )

    return reduce_amin(x, axis=None, keepdims=keepdim)


register_lowering(prims.xor_sum)(make_reduction("xor_sum"))
reduce_amax = register_lowering(aten.amax)(make_reduction("max"))
reduce_amin = register_lowering(aten.amin)(make_reduction("min"))
reduce_argmax = register_lowering(aten.argmax)(
    make_reduction("argmax", override_return_dtype=torch.int64)
)
reduce_argmin = register_lowering(aten.argmin)(
    make_reduction("argmin", override_return_dtype=torch.int64)
)
reduce_argmax_value = make_reduction("argmax_value")
reduce_argmin_value = make_reduction("argmin_value")
reduce_argmax_with_value = make_arg_with_value_reduction("argmax_with_value")
reduce_argmin_with_value = make_arg_with_value_reduction("argmin_with_value")

add = register_pointwise(
    aten.add,
    allow_alpha=True,
    use_fma_for_alpha=True,
    override_fn_when_input_bool="logical_or",
    round_scalars_to_tensor_dtype=True,
    preserve_scalar_precision=True,
)


@register_lowering(aten.complex, type_promotion_kind=None)
def complex_tensor(real, imag):
    if not is_strict_cuda_triton(real.get_device()):
        return fallback_handler(aten.complex.default, add_to_fallback_set=False)(
            real, imag
        )
    real, imag = broadcast_tensors(real, imag)
    parts = ir.ExternKernel.require_contiguous_strides(
        cat((unsqueeze(real, -1), unsqueeze(imag, -1)), -1)
    )
    result = TensorBox.create(
        ir.ComplexView.create(aten.view_as_complex.default, parts)
    )
    node = V.graph.current_node
    return (
        constrain_to_fake_tensor(result, node.meta.get("val"))
        if node is not None
        else result
    )


def complex_components(x):
    x.realize()
    conjugate = V.graph.is_conjugate_buffer(x.get_name())
    if conjugate:
        x = TensorBox.create(ir.ComplexView.create(aten._conj.default, x))
    components = TensorBox.create(ir.ComplexView.create(aten.view_as_real.default, x))
    real, imag = select(components, -1, 0), select(components, -1, 1)
    return real, neg(imag) if conjugate else imag


def _jiterator_complex_mul(a, b, c, d, dtype, fused=None, reverse_imag=False):
    ac, bd, ad, bc = ops.mul(a, c), ops.mul(b, d), ops.mul(a, d), ops.mul(b, c)
    real = ops.sub(ac, bd)
    imag = ops.add(ad, bc)
    if fused is not None:
        real = ops.where(fused, ops.fma(a, c, ops.neg(bd)), real)
        fused_imag = ops.fma(b, c, ad) if reverse_imag else ops.fma(a, d, bc)
        imag = ops.where(fused, fused_imag, imag)
    both_nan = ops.logical_and(ops.isnan(real), ops.isnan(imag))
    zero, one = ops.constant(0.0, dtype), ops.constant(1.0, dtype)
    left_inf = ops.logical_or(ops.isinf(a), ops.isinf(b))
    right_inf = ops.logical_or(ops.isinf(c), ops.isinf(d))

    def normalized(x):
        return ops.copysign(ops.where(ops.isinf(x), one, zero), x)

    def without_nan(x):
        return ops.where(ops.isnan(x), ops.copysign(zero, x), x)

    a = ops.where(left_inf, normalized(a), a)
    b = ops.where(left_inf, normalized(b), b)
    c = ops.where(left_inf, without_nan(c), c)
    d = ops.where(left_inf, without_nan(d), d)
    c = ops.where(right_inf, normalized(c), c)
    d = ops.where(right_inf, normalized(d), d)
    a = ops.where(right_inf, without_nan(a), a)
    b = ops.where(right_inf, without_nan(b), b)
    recalc = ops.logical_or(left_inf, right_inf)
    overflow = ops.logical_or(
        ops.logical_or(ops.isinf(ac), ops.isinf(bd)),
        ops.logical_or(ops.isinf(ad), ops.isinf(bc)),
    )
    overflow = ops.logical_and(ops.logical_not(recalc), overflow)
    a = ops.where(overflow, without_nan(a), a)
    b = ops.where(overflow, without_nan(b), b)
    c = ops.where(overflow, without_nan(c), c)
    d = ops.where(overflow, without_nan(d), d)
    repair = ops.logical_and(both_nan, ops.logical_or(recalc, overflow))
    infinity = ops.constant(float("inf"), dtype)
    fixed_real = ops.mul(infinity, ops.sub(ops.mul(a, c), ops.mul(b, d)))
    fixed_imag = ops.mul(infinity, ops.add(ops.mul(a, d), ops.mul(b, c)))
    return ops.where(repair, fixed_real, real), ops.where(repair, fixed_imag, imag)


@register_lowering([aten.lerp.Scalar, aten.lerp.Tensor], type_promotion_kind=None)
def complex_lerp(start, end, weight):
    r"""Generate complex CUDA lerp with the native Jiterator formulas."""
    if not (start.get_dtype().is_complex and is_strict_cuda_triton(start.get_device())):
        overload = (
            aten.lerp.Tensor if isinstance(weight, TensorBox) else aten.lerp.Scalar
        )
        return fallback_handler(overload)(start, end, weight)
    dtype = torch.float64 if start.get_dtype() == torch.complex128 else torch.float32
    scalar_weight = not isinstance(weight, TensorBox)
    fused = None
    if start.get_dtype() in (torch.complex32, torch.complex64):
        node = V.graph.current_node
        operands = [start, end] if scalar_weight else [start, end, weight]
        values = [
            arg.meta["val"]
            for arg in cast(tuple[torch.fx.Node, ...], node.args[: len(operands)])
        ]
        fused, _ = _cuda_pointwise_prefix_masks(
            operands, values, node.meta["val"], True, 128
        )
    sr, si = complex_components(start)
    er, ei = complex_components(end)
    inputs = [to_dtype(x, dtype) for x in (sr, si, er, ei)]
    if scalar_weight:
        weight_dtype = torch.complex128 if dtype == torch.float64 else torch.complex64
        scale = complex(torch.tensor(weight, dtype=weight_dtype).item())
        wr = full([], scale.real, dtype=dtype, device=start.get_device())
        wi = full([], scale.imag, dtype=dtype, device=start.get_device())
    else:
        wr, wi = complex_components(to_device(weight, start.get_device()))
        wr, wi = to_dtype(wr, dtype), to_dtype(wi, dtype)
    inputs.extend((wr, wi))
    if fused is not None:
        inputs.append(fused)
    inputs = broadcast_tensors(*inputs)

    def component(imaginary):
        def fn(sr, si, er, ei, wr, wi, fused=None):
            dr, di = ops.sub(er, sr), ops.sub(ei, si)
            small = ops.lt(ops.hypot(wr, wi), ops.constant(0.5, dtype))
            lr, li = _jiterator_complex_mul(
                wr, wi, dr, di, dtype, fused, reverse_imag=scalar_weight
            )
            hr, hi = _jiterator_complex_mul(
                dr,
                di,
                ops.sub(ops.constant(1.0, dtype), wr),
                ops.sub(ops.constant(0.0, dtype), wi),
                dtype,
                fused if scalar_weight else None,
            )
            return (
                ops.where(small, ops.add(si, li), ops.sub(ei, hi))
                if imaginary
                else ops.where(small, ops.add(sr, lr), ops.sub(er, hr))
            )

        return make_pointwise(fn)(*inputs)

    real, imag = component(False), component(True)
    component_dtype = sr.get_dtype()
    parts = cat(
        (
            unsqueeze(to_dtype(real, component_dtype), -1),
            unsqueeze(to_dtype(imag, component_dtype), -1),
        ),
        -1,
    )
    parts = ir.ExternKernel.require_contiguous_strides(parts)
    result = TensorBox.create(
        ir.ComplexView.create(aten.view_as_complex.default, parts)
    )
    node = V.graph.current_node
    return (
        constrain_to_fake_tensor(result, node.meta.get("val"))
        if node is not None
        else result
    )


pointwise_add = add


@register_lowering(aten.add.Tensor, type_promotion_kind=None)
def add(a, b, *, alpha=1):
    if (
        isinstance(a, TensorBox)
        and isinstance(b, TensorBox)
        and a.get_dtype() in (torch.complex32, torch.complex64, torch.complex128)
        and b.get_dtype() == a.get_dtype()
        and is_strict_cuda_triton(a.get_device())
    ):
        ar, ai = complex_components(a)
        br, bi = complex_components(b)
        component_dtype = ar.get_dtype()
        dtype = torch.float32 if component_dtype == torch.float16 else component_dtype
        ar, ai, br, bi = broadcast_tensors(
            *(to_dtype(x, dtype) for x in (ar, ai, br, bi))
        )
        scale = complex(alpha)

        def real(x, y, z):
            product = ops.fma(
                ops.constant(scale.real, dtype),
                y,
                ops.neg(ops.mul(ops.constant(scale.imag, dtype), z)),
            )
            return ops.add(x, product)

        def imag(x, y, z):
            product = ops.fma(
                ops.constant(scale.real, dtype),
                y,
                ops.mul(ops.constant(scale.imag, dtype), z),
            )
            return ops.add(x, product)

        parts = cat(
            (
                unsqueeze(
                    to_dtype(make_pointwise(real)(ar, br, bi), component_dtype), -1
                ),
                unsqueeze(
                    to_dtype(make_pointwise(imag)(ai, bi, br), component_dtype), -1
                ),
            ),
            -1,
        )
        parts = ir.ExternKernel.require_contiguous_strides(parts)
        result = TensorBox.create(
            ir.ComplexView.create(aten.view_as_complex.default, parts)
        )
        node = V.graph.current_node
        return (
            constrain_to_fake_tensor(result, node.meta.get("val"))
            if node is not None
            else result
        )
    return pointwise_add(a, b, alpha=alpha)


sort_fallback = fallback_handler(aten.sort.stable, add_to_fallback_set=False)


@register_lowering(aten.sort.stable, type_promotion_kind=None)
def sort_stable(x, *, stable=None, dim=-1, descending=False):
    if stable is None:
        stable = False

    shape = x.get_size()
    device = x.get_device()
    dim = canonicalize_dim(len(shape), dim)
    if len(shape) == 0:
        return clone(x), _full(0, device, torch.int64, shape)

    dim_size = shape[dim] if len(shape) else 1
    # Use int32 indices when decompose_sort_ops is enabled, allowing sort
    # dimensions up to 2^31-1.  Default int16 keeps register pressure low
    # on GPU where the bitonic network holds all indices in-block.
    if config.triton.decompose_sort_ops:
        idx_dtype = torch.int32
    else:
        idx_dtype = torch.int16
    if not V.graph.sizevars.guard_or_false(
        sympy.Lt(dim_size, torch.iinfo(idx_dtype).max)
    ):
        return sort_fallback(x, stable=stable, dim=dim, descending=descending)

    indices = iota(
        dim_size, start=0, step=1, dtype=idx_dtype, device=device, requires_grad=False
    )
    view_shape = [1] * len(shape)
    if len(shape):
        view_shape[dim] = dim_size
    indices = view(indices, view_shape)
    indices = expand(indices, shape)

    values, indices = ir.Sort.create(
        device=device,
        dtypes=(x.dtype, indices.dtype),
        inner_fns=(x.make_loader(), indices.make_loader()),
        size=shape,
        axis=dim,
        stable=stable,
        descending=descending,
    )
    if values is None:
        return sort_fallback(x, stable=stable, dim=dim, descending=descending)

    if indices is None:
        raise AssertionError("expected: indices is not None")
    return values, to_dtype(indices, torch.int64)


@register_lowering(aten.sort.default, type_promotion_kind=None)
def sort(x, dim=-1, descending=False):
    return sort_stable(x, stable=False, dim=dim, descending=descending)


# Sort-based op lowerings
# When config.triton.decompose_sort_ops is enabled, decompose into sort-based
# ops so Inductor generates Triton kernels via ir.Sort.
# Otherwise, fall back to ATen eager.
topk_fallback = fallback_handler(aten.topk.default, add_to_fallback_set=False)
kthvalue_fallback = fallback_handler(aten.kthvalue.default, add_to_fallback_set=False)
median_fallback = fallback_handler(aten.median.default, add_to_fallback_set=False)
median_dim_fallback = fallback_handler(aten.median.dim, add_to_fallback_set=False)
mode_fallback = fallback_handler(aten.mode.default, add_to_fallback_set=False)

# sort/sort.stable already have register_lowering above (sort_stable, sort).
# They use ir.Sort directly and fall back when the dimension is too large.
# When decompose_sort_ops is enabled, the size limit is lifted (int32 indices).


@register_lowering(aten.median.default, type_promotion_kind=None)
def median_default(self):
    if not config.triton.decompose_sort_ops:
        return median_fallback(self)
    size = self.get_size()
    numel = functools.reduce(operator.mul, size, sympy.Integer(1))
    flat = view(self, [numel])
    sorted_vals, _ = sort_stable(flat, dim=0)
    k = (numel - 1) // 2
    return select(sorted_vals, 0, k)


@register_lowering(aten.median.dim, type_promotion_kind=None)
def median_dim(self, dim, keepdim=False):
    if not config.triton.decompose_sort_ops:
        return median_dim_fallback(self, dim, keepdim)
    shape = self.get_size()
    ndim = len(shape)
    if ndim == 0:
        return clone(self), _full(0, self.get_device(), torch.int64, shape)
    dim = canonicalize_dim(ndim, dim)
    sorted_vals, sorted_idxs = sort_stable(self, stable=True, dim=dim)
    n = shape[dim]
    k = (n - 1) // 2
    values = select(sorted_vals, dim, k)
    indices = select(sorted_idxs, dim, k)
    if keepdim:
        values = unsqueeze(values, dim)
        indices = unsqueeze(indices, dim)
    return values, indices


@register_lowering(aten.mode.default, type_promotion_kind=None)
def mode_default(self, dim=-1, keepdim=False):
    """Lower aten.mode via sort-based decomposition or fallback."""
    if not config.triton.decompose_sort_ops:
        return mode_fallback(self, dim, keepdim)
    shape = self.get_size()
    ndim = len(shape)
    device = self.get_device()
    if ndim == 0:
        return clone(self), _full(0, device, torch.int64, shape)
    dim = canonicalize_dim(ndim, dim)
    sorted_vals, sorted_idxs = sort_stable(self, stable=True, dim=dim)
    n = shape[dim]

    # Position indices along dim: [0, 1, ..., n-1]
    positions = iota(
        n, start=0, step=1, dtype=torch.int64, device=device, requires_grad=False
    )
    pos_view_shape = [sympy.Integer(1)] * ndim
    pos_view_shape[dim] = n
    positions = view(positions, pos_view_shape)
    positions = expand(positions, shape)

    # Shift positions by -1, clamp to 0 for position 0
    positions_loader0 = positions.make_loader()

    def prev_pos_fn(idx):
        return ops.maximum(
            ops.sub(positions_loader0(idx), ops.constant(1, torch.int64)),
            ops.constant(0, torch.int64),
        )

    prev_positions = Pointwise.create(
        device=decode_device(device),
        dtype=torch.int64,
        inner_fn=prev_pos_fn,
        ranges=shape,
    )

    # Gather shifted values and compare for run boundaries
    shifted_vals = gather(sorted_vals, dim, prev_positions)

    sorted_loader = sorted_vals.make_loader()
    shifted_loader = shifted_vals.make_loader()
    positions_loader = positions.make_loader()

    # is_boundary = (sorted != shifted) | (position == 0)
    def is_boundary_fn(idx):
        return ops.or_(
            ops.ne(sorted_loader(idx), shifted_loader(idx)),
            ops.eq(positions_loader(idx), ops.constant(0, torch.int64)),
        )

    is_boundary = Pointwise.create(
        device=decode_device(device),
        dtype=torch.bool,
        inner_fn=is_boundary_fn,
        ranges=shape,
    )

    # boundary_pos = where(is_boundary, position, -1)
    is_boundary_loader = is_boundary.make_loader()
    positions_loader2 = positions.make_loader()

    def boundary_pos_fn(idx):
        return ops.where(
            is_boundary_loader(idx),
            positions_loader2(idx),
            ops.constant(-1, torch.int64),
        )

    boundary_pos = Pointwise.create(
        device=decode_device(device),
        dtype=torch.int64,
        inner_fn=boundary_pos_fn,
        ranges=shape,
    )

    # Propagate boundary positions forward with cummax
    last_boundary, _ = cummax(boundary_pos, dim)

    # run_len = position - last_boundary + 1
    positions_loader3 = positions.make_loader()
    last_boundary_loader = last_boundary.make_loader()

    def run_len_fn(idx):
        return ops.add(
            ops.sub(positions_loader3(idx), last_boundary_loader(idx)),
            ops.constant(1, torch.int64),
        )

    run_len = Pointwise.create(
        device=decode_device(device),
        dtype=torch.int64,
        inner_fn=run_len_fn,
        ranges=shape,
    )

    # argmax returns first maximum -> end of leftmost longest run
    max_pos = reduce_argmax(run_len, axis=dim, keepdims=True)
    mode_vals = gather(sorted_vals, dim, max_pos)
    mode_idxs = gather(sorted_idxs, dim, max_pos)

    if not keepdim:
        mode_vals = squeeze(mode_vals, dim)
        mode_idxs = squeeze(mode_idxs, dim)

    return mode_vals, mode_idxs


@register_lowering(aten.topk.default, type_promotion_kind=None)
def topk(self, k, dim=-1, largest=True, sorted=True):
    if not config.triton.decompose_sort_ops:
        return topk_fallback(self, k, dim, largest, sorted)
    shape = self.get_size()
    ndim = len(shape)
    if ndim == 0:
        return clone(self), _full(0, self.get_device(), torch.int64, shape)
    dim = canonicalize_dim(ndim, dim)
    sorted_vals, sorted_idxs = sort_stable(
        self, stable=True, dim=dim, descending=largest
    )
    values = slice_(sorted_vals, dim, 0, k)
    indices = slice_(sorted_idxs, dim, 0, k)
    return values, indices


@register_lowering(aten.kthvalue.default, type_promotion_kind=None)
def kthvalue(self, k, dim=-1, keepdim=False):
    if not config.triton.decompose_sort_ops:
        return kthvalue_fallback(self, k, dim, keepdim)
    shape = self.get_size()
    ndim = len(shape)
    if ndim == 0:
        return clone(self), _full(0, self.get_device(), torch.int64, shape)
    dim = canonicalize_dim(ndim, dim)
    sorted_vals, sorted_idxs = sort_stable(self, stable=True, dim=dim)
    # k is 1-based
    values = select(sorted_vals, dim, k - 1)
    indices = select(sorted_idxs, dim, k - 1)
    if keepdim:
        values = unsqueeze(values, dim)
        indices = unsqueeze(indices, dim)
    return values, indices


def register_pointwise_numeric(op, name=None, triton_fallback=None):
    return register_pointwise(
        op,
        name=name,
        type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.INT_TO_FLOAT,
        triton_fallback=triton_fallback,
    )


def register_pointwise_numeric_ldf64(op: torch._ops.OpOverloadPacket):
    register_op_requires_libdevice_fp64(op.__name__)
    return register_pointwise(
        op,
        type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.INT_TO_FLOAT,
    )


rsqrt = register_pointwise_numeric(aten.rsqrt)
exp = register_pointwise_numeric_ldf64(aten.exp)
exp2 = register_pointwise_numeric(aten.exp2)
expm1 = register_pointwise_numeric(aten.expm1)
relu = register_pointwise(aten.relu)
sigmoid = register_pointwise_numeric_ldf64(aten.sigmoid)
sqrt = register_pointwise_numeric_ldf64(aten.sqrt)
square = register_pointwise(aten.square)
sub = register_pointwise(
    aten.sub,
    allow_alpha=True,
    round_scalars_to_tensor_dtype=True,
    preserve_scalar_precision=True,
    strict_sub_alpha=True,
)


def _with_positional_alpha(lowering, self, other, alpha=1):
    return lowering(self, other, alpha=alpha)


# The Scalar schemas declare alpha positionally, so make_pointwise would
# otherwise receive it as a third operand.
register_lowering(aten.add.Scalar, type_promotion_kind=None)(
    functools.partial(_with_positional_alpha, add)
)
register_lowering(aten.sub.Scalar, type_promotion_kind=None)(
    functools.partial(_with_positional_alpha, sub)
)


def _addc_pointwise(self, tensor1, tensor2, value, multiply):
    dtype = get_promoted_dtype(
        self,
        tensor1,
        tensor2,
        type_promotion_kind=(
            ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT
            if multiply
            else ELEMENTWISE_TYPE_PROMOTION_KIND.INT_TO_FLOAT
        ),
    )
    loaders = tuple(inp.make_loader() for inp in (self, tensor1, tensor2))
    device = self.get_device()
    use_fma = (
        dtype.is_floating_point
        and device is not None
        and device.type in ("cuda", "xpu")
    )

    def inner_fn(index):
        accumulator, a, b = (load(index) for load in loaders)
        if multiply and use_fma and value == 1:
            return ops.fma(a, b, accumulator)
        operation = (
            (ops.mul_rn if multiply else ops.div_rn)
            if use_fma
            else (ops.mul if multiply else ops.truediv)
        )
        combined = operation(a, b)
        if not multiply and value == 1:
            return ops.add(accumulator, combined)
        scale = (
            ops.index_expr(value, dtype)
            if isinstance(value, sympy.Basic)
            else ops.constant(value, dtype)
        )
        result = (
            ops.fma(scale, combined, accumulator)
            if use_fma
            else ops.add(accumulator, ops.mul(scale, combined))
        )
        if isinstance(value, sympy.Basic) and is_strict_cuda_triton(device):
            # The unit scale uses a direct FMA for addcmul, and plain addition for addcdiv.
            unit = (
                ops.fma(a, b, accumulator)
                if multiply and use_fma
                else ops.add(accumulator, combined)
            )
            result = ops.where(ops.eq(scale, ops.constant(1, dtype)), unit, result)
        return result

    return Pointwise.create(
        device=device, dtype=dtype, ranges=self.get_size(), inner_fn=inner_fn
    )


@register_lowering(aten.addcmul, broadcast=True)
def addcmul(self, tensor1, tensor2, *, value=1):
    return _addc_pointwise(self, tensor1, tensor2, value, True)


@register_lowering(aten.addcdiv, broadcast=True)
def addcdiv(self, tensor1, tensor2, *, value=1):
    r"""Lower scaled division using native real or complex CUDA arithmetic."""
    if self.get_dtype() in (
        torch.complex64,
        torch.complex128,
    ) and is_strict_cuda_triton(self.get_device()):
        ar, ai = complex_components(self)
        br, bi = complex_components(tensor1)
        cr, ci = complex_components(tensor2)
        dtype = ar.get_dtype()
        scale = complex(value)

        def component(a, b, c, d, e, f, imaginary):
            zero = ops.constant(0, dtype)
            one = ops.constant(1, dtype)
            inf = ops.constant(float("inf"), dtype)
            largest = ops.maximum(ops.abs(e), ops.abs(f))
            _, exponent = ops.frexp(largest)
            exponent = ops.where(
                ops.and_(ops.lt(ops.abs(largest), inf), ops.ne(largest, zero)),
                ops.sub(exponent, ops.constant(1, torch.int32)),
                ops.constant(0, torch.int32),
            )
            e, f = ops.ldexp(e, ops.neg(exponent)), ops.ldexp(f, ops.neg(exponent))
            denominator = ops.fma(e, e, ops.mul(f, f))
            real = ops.ldexp(
                ops.div_rn(ops.fma(c, e, ops.mul(d, f)), denominator), ops.neg(exponent)
            )
            imag = ops.ldexp(
                ops.div_rn(ops.fma(d, e, ops.neg(ops.mul(c, f))), denominator),
                ops.neg(exponent),
            )
            both_nan = ops.and_(ops.isnan(real), ops.isnan(imag))
            divide_zero = ops.and_(
                ops.eq(denominator, zero),
                ops.or_(ops.logical_not(ops.isnan(c)), ops.logical_not(ops.isnan(d))),
            )
            numerator_inf = ops.and_(
                ops.or_(ops.isinf(c), ops.isinf(d)),
                ops.and_(ops.lt(ops.abs(e), inf), ops.lt(ops.abs(f), inf)),
            )
            denominator_inf = ops.and_(
                ops.isinf(largest),
                ops.and_(ops.lt(ops.abs(c), inf), ops.lt(ops.abs(d), inf)),
            )
            cn = ops.copysign(ops.where(ops.isinf(c), one, zero), c)
            dn = ops.copysign(ops.where(ops.isinf(d), one, zero), d)
            en = ops.copysign(ops.where(ops.isinf(e), one, zero), e)
            fn = ops.copysign(ops.where(ops.isinf(f), one, zero), f)
            real = ops.where(
                ops.and_(both_nan, divide_zero), ops.mul(ops.copysign(inf, e), c), real
            )
            imag = ops.where(
                ops.and_(both_nan, divide_zero), ops.mul(ops.copysign(inf, e), d), imag
            )
            real = ops.where(
                ops.and_(both_nan, numerator_inf),
                ops.mul(inf, ops.fma(cn, e, ops.mul(dn, f))),
                real,
            )
            imag = ops.where(
                ops.and_(both_nan, numerator_inf),
                ops.mul(inf, ops.fma(dn, e, ops.neg(ops.mul(cn, f)))),
                imag,
            )
            real = ops.where(
                ops.and_(both_nan, denominator_inf),
                ops.mul(zero, ops.fma(c, en, ops.mul(d, fn))),
                real,
            )
            imag = ops.where(
                ops.and_(both_nan, denominator_inf),
                ops.mul(zero, ops.fma(d, en, ops.neg(ops.mul(c, fn)))),
                imag,
            )
            sr, si = ops.constant(scale.real, dtype), ops.constant(scale.imag, dtype)
            product_real = ops.fma(sr, real, ops.neg(ops.mul(si, imag)))
            product_imag = ops.fma(sr, imag, ops.mul(si, real))
            recalculate = ops.and_(
                ops.and_(ops.isnan(product_real), ops.isnan(product_imag)),
                ops.or_(ops.isinf(real), ops.isinf(imag)),
            )
            rn = ops.copysign(ops.where(ops.isinf(real), one, zero), real)
            im = ops.copysign(ops.where(ops.isinf(imag), one, zero), imag)
            product_real = ops.where(
                recalculate,
                ops.mul(inf, ops.fma(sr, rn, ops.neg(ops.mul(si, im)))),
                product_real,
            )
            product_imag = ops.where(
                recalculate,
                ops.mul(inf, ops.fma(sr, im, ops.mul(si, rn))),
                product_imag,
            )
            return ops.add(b, product_imag) if imaginary else ops.add(a, product_real)

        inputs = (ar, ai, br, bi, cr, ci)
        real = make_pointwise(
            lambda a, b, c, d, e, f: component(a, b, c, d, e, f, False)
        )(*inputs)
        imag = make_pointwise(
            lambda a, b, c, d, e, f: component(a, b, c, d, e, f, True)
        )(*inputs)
        parts = ir.ExternKernel.require_contiguous_strides(
            cat((unsqueeze(real, -1), unsqueeze(imag, -1)), -1)
        )
        return TensorBox.create(
            ir.ComplexView.create(aten.view_as_complex.default, parts)
        )
    return _addc_pointwise(self, tensor1, tensor2, value, False)


_foreach_addcmul_scalar = register_foreach_pointwise(
    aten._foreach_addcmul.Scalar, addcmul, allow_alpha=True, scalar_kwarg="value"
)
_foreach_addcdiv_scalar = register_foreach_pointwise(
    aten._foreach_addcdiv.Scalar, addcdiv, allow_alpha=True, scalar_kwarg="value"
)


register_pointwise_numeric_ldf64(aten.cos)
register_pointwise_numeric_ldf64(aten.sin)
abs = register_pointwise(aten.abs)
bitwise_and = register_pointwise(aten.bitwise_and)
bitwise_left_shift = register_pointwise(aten.bitwise_left_shift)
bitwise_not = register_pointwise(
    aten.bitwise_not, override_fn_when_input_bool="logical_not"
)
bitwise_or = register_pointwise(aten.bitwise_or)
bitwise_right_shift = register_pointwise(aten.bitwise_right_shift)
bitwise_xor = register_pointwise(aten.bitwise_xor)
register_pointwise_numeric(aten.lgamma)
erf = register_pointwise_numeric(aten.erf)
register_lowering(
    aten.special_erf, type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.INT_TO_FLOAT
)(erf)

register_pointwise_numeric(aten.log1p)
register_pointwise_numeric(aten.tan)
register_pointwise_numeric(aten.tanh)
register_pointwise_numeric_ldf64(aten.log)
logical_and = register_pointwise(
    aten.logical_and,
    type_promotion_kind=None,
    convert_input_to_bool=True,
    override_return_dtype=torch.bool,
)
logical_not = register_pointwise(
    aten.logical_not,
    type_promotion_kind=None,
    convert_input_to_bool=True,
    override_return_dtype=torch.bool,
)
logical_or = register_pointwise(
    aten.logical_or,
    type_promotion_kind=None,
    convert_input_to_bool=True,
    override_return_dtype=torch.bool,
)
logical_xor = register_pointwise(
    aten.logical_xor,
    type_promotion_kind=None,
    convert_input_to_bool=True,
    override_return_dtype=torch.bool,
)


def _register_minmax(aten_fn):
    pointwise = register_pointwise(aten_fn)
    prim = getattr(prims, aten_fn.__name__)
    fn = ops_wrapper(aten_fn.__name__)
    selects_nan = aten_fn in (aten.minimum, aten.maximum)

    @register_lowering(
        [aten_fn, *aten_fn.op_overloads(), prim, *prim.op_overloads()],
        type_promotion_kind=None,
    )
    def inner(a, b):
        if not any(
            isinstance(x, TensorBox) and is_strict_cuda_triton(x.get_device())
            for x in (a, b)
        ):
            if not selects_nan:
                return fallback_handler(aten_fn.default, add_to_fallback_set=False)(
                    a, b
                )
            return pointwise(a, b)
        dtype = get_promoted_dtype(
            a, b, type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT
        )
        if dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            return pointwise(a, b)
        for scalar, tensor in ((a, b), (b, a)):
            if not (
                isinstance(scalar, TensorBox)
                and isinstance(tensor, TensorBox)
                and scalar.get_device_or_error().type == "cpu"
                and not scalar.get_size()
            ):
                continue
            scalar = to_dtype(scalar, dtype)
            scalar.realize()
            a, b = scalar, tensor
            break
        args, _ = transform_args(
            [a, b], {}, True, ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT, False
        )
        return make_pointwise(fn)(*args)

    # Keep the existing helper semantics for foreach and clamp callers.
    return pointwise


maximum = _register_minmax(aten.maximum)
minimum = _register_minmax(aten.minimum)
fmax = _register_minmax(aten.fmax)
fmin = _register_minmax(aten.fmin)
register_lowering(aten.clamp_min)(maximum)
register_lowering(aten.clamp_max)(minimum)
register_op_dtype_propagation_rules(
    "fmaximum",
    type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT,
    override_return_dtype=None,
)
neg = register_pointwise(aten.neg)
abs = register_pointwise(aten.abs)
reciprocal = register_pointwise_numeric(aten.reciprocal)

register_op_dtype_propagation_rules(
    "remainder",
    type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT,
    override_return_dtype=None,
)


@register_lowering(aten.remainder, broadcast=True)
def remainder(a, b):
    a, b = promote_constants((a, b), round_scalar_constants=True)
    if _strict_div_dtype(a, b) is not None:

        def fn(a, b):
            result = ops.fmod(a, b)
            nonzero = ops.ne(result, ops.constant(0, torch.int32))
            zero = ops.constant(0, torch.int32)
            opposite_signs = ops.ne(ops.lt(result, zero), ops.lt(b, zero))
            return ops.where(
                ops.logical_and(nonzero, opposite_signs), ops.add(result, b), result
            )

        return make_pointwise(fn)(a, b)
    fn = ops_wrapper("remainder")
    return make_pointwise(fn)(a, b)


sign = register_pointwise(aten.sign, override_fn_when_input_bool="identity")
register_pointwise(aten.ceil)


@register_lowering(aten.signbit)
def signbit(x):
    if x.get_dtype() in (
        torch.bool,
        torch.uint8,
        torch.uint16,
        torch.uint32,
        torch.uint64,
    ):
        return full_like(x, False, dtype=torch.bool)
    if is_strict_cuda_triton(x.get_device()) and x.get_dtype() in (
        torch.float16,
        torch.bfloat16,
    ):
        return make_pointwise(
            lambda bits: ops.lt(bits, ops.constant(0, torch.int16)),
            override_return_dtype=torch.bool,
        )(to_dtype_bitcast(x, torch.int16))
    fn = ops_wrapper("signbit")
    return make_pointwise(fn, override_return_dtype=torch.bool)(x)


@register_lowering(aten._neg_view, type_promotion_kind=None)
def neg_view(x):
    if is_strict_cuda_triton(x.get_device()):
        return TensorBox.create(ir.NegativeView(x))
    return neg(x)


register_pointwise(aten.le, override_return_dtype=torch.bool)
register_pointwise(aten.lt, override_return_dtype=torch.bool)
register_pointwise(aten.ge, override_return_dtype=torch.bool)
gt = register_pointwise(aten.gt, override_return_dtype=torch.bool)
register_pointwise(aten.eq, override_return_dtype=torch.bool)
register_pointwise(aten.ne, override_return_dtype=torch.bool)

register_pointwise_numeric(aten.cosh)
register_pointwise_numeric(aten.sinh)
register_pointwise_numeric(aten.acos)
register_pointwise_numeric(aten.acosh)
register_pointwise_numeric(aten.asin)
register_pointwise_numeric(aten.asinh)
register_pointwise_numeric(aten.atan2)
register_pointwise_numeric(aten.atan)
register_pointwise_numeric(aten.atanh)
_copysign_default = register_pointwise_numeric(aten.copysign)


@register_lowering(
    [aten.copysign, *aten.copysign.op_overloads()],
    broadcast=True,
    type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.INT_TO_FLOAT,
)
def copysign(a, b):
    tensor = a if isinstance(a, (TensorBox, ExpandView)) else b
    if not isinstance(tensor, (TensorBox, ExpandView)):
        return _copysign_default(a, b)
    dtype = tensor.get_dtype()
    if not is_strict_cuda_triton(tensor.get_device()):
        return _copysign_default(a, b)
    if isinstance(b, (int, float)):
        b = math.copysign(1.0, torch.tensor(b, dtype=dtype).item())
    if dtype not in (torch.float16, torch.bfloat16):
        return _copysign_default(a, b)

    def fn(a, b):
        # CUDA's low-precision copysign splices the storage bits directly.
        magnitude = ops.to_dtype_bitcast(a, torch.int16, src_dtype=dtype)
        sign = ops.to_dtype_bitcast(b, torch.int16, src_dtype=dtype)
        bits = ops.bitwise_or(
            ops.bitwise_and(magnitude, ops.constant(0x7FFF, torch.int16)),
            ops.bitwise_and(sign, ops.constant(-0x8000, torch.int16)),
        )
        return ops.to_dtype_bitcast(bits, dtype, src_dtype=torch.int16)

    return make_pointwise(fn)(a, b)


register_pointwise_numeric(aten.erfc)
register_pointwise_numeric(aten.erfinv)
register_pointwise_numeric(aten.hypot)
register_pointwise_numeric(aten.log10)
register_pointwise_numeric(aten.log2)

register_op_dtype_propagation_rules(
    "nextafter",
    type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.NO_OPMATH,
    override_return_dtype=None,
)
register_pointwise_op("nextafter")


def nextafter(x, y):
    dtype = x.get_dtype()
    is_low_precision = dtype in (torch.float16, torch.bfloat16)
    device = x.get_device()
    is_halide = (
        device.type in ("cpu", "cuda") and get_current_backend(device.type) == "halide"
    )
    if dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
    ) or (
        device.type == "mps"
        or is_halide
        or (is_low_precision and not is_triton(device))
    ):
        return fallback_handler(aten.nextafter.default, add_to_fallback_set=False)(x, y)

    def inner_fn(x, y):
        if is_low_precision:
            x = ops.to_dtype(x, dtype, use_compute_types=False)
            y = ops.to_dtype(y, dtype, use_compute_types=False)
            return ops.to_dtype(ops.nextafter(x, y), dtype)
        return ops.nextafter(x, y)

    return make_pointwise(inner_fn)(x, y)


register_lowering(
    aten.nextafter,
    broadcast=True,
    type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.NO_OPMATH,
)(nextafter)
register_lowering(prims.nextafter, broadcast=True, type_promotion_kind=None)(nextafter)


from .codegen.common import BackendFeature, pointwise_overrides_data


def _get_pointwise_overrides(ns, name):
    data = pointwise_overrides_data[name]
    op = getattr(ns, data.name, None)
    if op is None:
        return

    def make_triton_fallback(op):
        if data.triton is None:
            return fallback_handler(op)

    if isinstance(op, torch._ops.OpOverloadPacket):
        for ol in op.op_overloads():
            yield ol, data.type_promotion_kind, make_triton_fallback(ol)
    else:
        yield op, data.type_promotion_kind, make_triton_fallback(op)


for name in pointwise_overrides_data:
    for op, type_promotion_kind, triton_fallback in _get_pointwise_overrides(
        aten, name
    ):
        register_pointwise(
            op,
            name=name,
            type_promotion_kind=type_promotion_kind,
            triton_fallback=triton_fallback,
        )

    for op, type_promotion_kind, triton_fallback in _get_pointwise_overrides(
        prims, name
    ):
        register_pointwise(
            op,
            name=name,
            type_promotion_kind=type_promotion_kind,
            triton_fallback=triton_fallback,
        )


_log_ndtr_default = lowerings[aten.special_log_ndtr.default]


@register_lowering(aten.special_log_ndtr.default, type_promotion_kind=None)
def log_ndtr(x):
    if is_strict_cuda_triton(x.get_device()) and x.get_dtype() in (
        torch.float32,
        torch.float64,
    ):
        return make_pointwise(ops_wrapper("log_ndtr"))(x)
    return _log_ndtr_default(x)


foreach_add_list = register_foreach_pointwise(
    aten._foreach_add.List, add, allow_alpha=True
)
foreach_add_scalar = register_foreach_pointwise(
    aten._foreach_add.Scalar, add, allow_alpha=True
)
register_foreach_pointwise(aten._foreach_add.Tensor, add, allow_alpha=True)
foreach_mul_list = register_foreach_pointwise(aten._foreach_mul.List, mul)
register_foreach_pointwise(aten._foreach_mul.Tensor, mul)
foreach_mul_scalar = register_foreach_pointwise(aten._foreach_mul.Scalar, mul)
register_foreach_pointwise(aten._foreach_sub.List, sub, allow_alpha=True)
register_foreach_pointwise(aten._foreach_sub.Scalar, sub, allow_alpha=True)
register_foreach_pointwise(aten._foreach_neg.default, neg)
register_foreach_pointwise(aten._foreach_abs.default, abs)
register_foreach_pointwise(aten._foreach_pow.Scalar, pow)
register_foreach_pointwise(aten._foreach_pow.List, pow)
register_foreach_pointwise(aten._foreach_pow.ScalarAndTensor, pow)
foreach_div_list = register_foreach_pointwise(aten._foreach_div.List, div)
register_foreach_pointwise(aten._foreach_div.Tensor, div)
foreach_div_scalar = register_foreach_pointwise(aten._foreach_div.Scalar, div)
register_foreach_pointwise(aten._foreach_sqrt, sqrt)
register_foreach_pointwise(aten._foreach_rsqrt, rsqrt)
register_foreach_pointwise(aten._foreach_maximum.List, maximum)
register_foreach_pointwise(aten._foreach_maximum.Scalar, maximum)
register_foreach_pointwise(aten._foreach_minimum.List, minimum)
register_foreach_pointwise(aten._foreach_minimum.Scalar, minimum)
register_foreach_pointwise(aten._foreach_clamp_min.List, maximum)
register_foreach_pointwise(aten._foreach_clamp_min.Scalar, maximum)
register_foreach_pointwise(aten._foreach_clamp_max.List, minimum)
register_foreach_pointwise(aten._foreach_clamp_max.Scalar, minimum)
register_foreach_pointwise(aten._foreach_reciprocal, reciprocal)
register_foreach_pointwise(aten._foreach_sign, sign)
register_foreach_pointwise(aten._foreach_clone, clone)
foreach_copy = register_foreach_pointwise(aten._foreach_copy, copy)


# these are only encountered as outputs of the graph
# reinplacing epilogue copies improves compile time
# by removing extra buffers sent to the scheduler.
def register_foreach_inplace(aten_op, outplace_aten_op, outplace_op):
    inplaceable_foreach_ops[outplace_aten_op] = aten_op
    inplace_foreach_ops.add(aten_op)

    def fn(*args, **kwargs):
        results = outplace_op(*args, **kwargs)
        mut_results = []
        for arg, result in zip(args[0], results):
            mut_results.append(mutate_to(arg, result, unsafe_alias=True))

        return mut_results

    _register_foreach_lowering(aten_op, fn)


register_foreach_inplace(
    aten._foreach_add_.List, aten._foreach_add.List, foreach_add_list
)
register_foreach_inplace(
    aten._foreach_add_.Scalar, aten._foreach_add.Scalar, foreach_add_scalar
)
register_foreach_inplace(
    aten._foreach_mul_.List, aten._foreach_mul.List, foreach_mul_list
)
register_foreach_inplace(
    aten._foreach_mul_.Scalar, aten._foreach_mul.Scalar, foreach_mul_scalar
)
register_foreach_inplace(
    aten._foreach_div_.List, aten._foreach_div.List, foreach_div_list
)
register_foreach_inplace(
    aten._foreach_div_.Scalar, aten._foreach_div.Scalar, foreach_div_scalar
)
register_foreach_inplace(
    aten._foreach_copy_.default, aten._foreach_copy.default, foreach_copy
)
register_foreach_inplace(
    aten._foreach_addcmul_.Scalar,
    aten._foreach_addcmul.Scalar,
    _foreach_addcmul_scalar,
)
register_foreach_inplace(
    aten._foreach_addcdiv_.Scalar,
    aten._foreach_addcdiv.Scalar,
    _foreach_addcdiv_scalar,
)


def register_inplace(aten_op, outplace_op):
    @register_lowering(aten_op, type_promotion_kind=None)
    def fn(*args, **kwargs):
        result = outplace_op(*args, **kwargs)
        result = to_dtype(result, args[0].get_dtype())
        return mutate_to(args[0], result)

    return fn


register_inplace(aten.add_, add)
register_inplace(aten.bitwise_and_, bitwise_and)
register_inplace(aten.bitwise_left_shift_, bitwise_left_shift)
register_inplace(aten.bitwise_not_, bitwise_not)
register_inplace(aten.bitwise_or_, bitwise_or)
register_inplace(aten.bitwise_right_shift_, bitwise_right_shift)
register_inplace(aten.bitwise_xor_, bitwise_xor)
register_inplace(aten.mul_, mul)
register_inplace(aten.div_.Tensor, div)
register_inplace(aten.div_.Tensor_mode, div_mode)
register_inplace(aten.logical_and_, logical_and)
register_inplace(aten.logical_not_, logical_not)
register_inplace(aten.logical_or_, logical_or)
register_inplace(aten.logical_xor_, logical_xor)
register_inplace(aten.sub_, sub)
register_inplace(aten.relu_, relu)
register_inplace(aten.sigmoid_, sigmoid)


register_lowering(aten.__and__)(bitwise_and)
register_lowering(aten.__lshift__)(bitwise_left_shift)
register_lowering(aten.__or__)(bitwise_or)
register_lowering(aten.__rshift__)(bitwise_right_shift)
register_lowering(aten.__xor__)(bitwise_xor)

register_inplace(aten.__iand__, aten.__and__)
register_inplace(aten.__ilshift__, aten.__lshift__)
register_inplace(aten.__ior__, aten.__or__)
register_inplace(aten.__irshift__, aten.__rshift__)
register_inplace(aten.__ixor__, aten.__xor__)


@register_lowering(aten.sym_constrain_range)
def sym_constrain_range(a, min=None, max=None):
    return None


def _record_symbolic_input_source(
    tensor: Any,
    dim: int,
    expr: sympy.Expr,
    kind: Literal["size", "stride"],
) -> None:
    if not isinstance(expr, sympy.Symbol) or not isinstance(tensor, TensorBox):
        return

    if not isinstance(tensor.data, ir.StorageBox) or not isinstance(
        tensor.data.data, ir.InputBuffer
    ):
        return

    name = tensor.get_name()
    if name not in V.graph.graph_inputs:
        return

    V.graph.symbolic_input_sources.setdefault(expr, (name, kind, int(dim)))


@register_lowering(aten.sym_size.int)
def sym_size(a, dim):
    val = V.graph.current_node.meta["val"]
    if isinstance(val, torch.SymInt):
        expr = val.node.expr
        _record_symbolic_input_source(a, dim, expr, "size")
        return expr
    else:
        return int(val)


@register_lowering(aten.sym_stride.int)
def sym_stride(a, dim):
    val = V.graph.current_node.meta["val"]
    if isinstance(val, torch.SymInt):
        expr = val.node.expr
        _record_symbolic_input_source(a, dim, expr, "stride")
        return expr
    else:
        return int(val)


@register_lowering(aten.sym_numel)
def sym_numel(a):
    return a.get_numel()


def _unwrap_symbolic_magic_arg(x):
    if isinstance(x, SymTypes):
        return x.node.expr
    if isinstance(x, (int, float, bool)):
        return sympy.sympify(x)
    return x


for method, func in magic_methods.items():

    @register_lowering(method_to_operator(method))
    def wrapped(*args, _func=func, **kwargs):
        node = V.graph.current_node
        meta_val = node.meta.get("val") if node is not None else None
        if isinstance(meta_val, SymTypes):
            return meta_val.node.expr
        if any(
            isinstance(x, (SymTypes, sympy.Basic))
            for x in itertools.chain(args, kwargs.values())
        ):
            return _func(
                *(_unwrap_symbolic_magic_arg(x) for x in args),
                **{k: _unwrap_symbolic_magic_arg(v) for k, v in kwargs.items()},
            )
        return _func(*args, **kwargs)


@register_lowering(torch.sym_sum)
def sym_sum(*args):
    # sym_sum can be called as sym_sum([a, b]) or sym_sum(a, b).
    # Normalize to a flat list before summing.
    if len(args) == 1 and isinstance(args[0], (list, tuple)):
        args = args[0]
    return sympy.Add(*args)


@register_lowering(aten._foobar)
def foobar(self, *args, **kwargs):
    raise NotImplementedError("Helpful for debugging")


@register_lowering(torch.ops._inductor_test.realize)
def _realize(x):
    x.realize()
    return clone(x)


@register_lowering(torch.ops.inductor.resize_storage_bytes_)
def resize_storage_bytes_(variable, new_size):
    variable.realize()
    ir.ResizeStorageBytes(variable, new_size)
    return variable


@register_lowering(torch.ops.aten.set_.source_Tensor)
def set__source_tensor(self, source_tensor):
    self.realize()
    source_tensor.realize()
    return TensorBox.create(ir.SetSourceTensorKernel(self, source_tensor))


@register_lowering(torch.ops.aten.shallow_copy_data_.default)
def shallow_copy_data_(self, source_tensor):
    self.realize()
    source_tensor.realize()
    return TensorBox.create(ir.ShallowCopyDataKernel(self, source_tensor))


if hasattr(torch.ops.fsdp, "copy_"):

    @register_lowering(torch.ops.fsdp.copy_.default)
    def fsdp_copy_(dst, src):
        if dst is src:
            # dst.copy_(dst) can happen from the reinplacing pass
            return dst
        src = to_device(src, dst.get_device())
        src = to_dtype(src, dst.get_dtype())
        src = expand(src, dst.get_size())
        return mutate_to(dst, src, share_value=False)


@register_lowering(torch.ops.aten.resize)
def resize(x, size, *, memory_format=None):
    if not (isinstance(x, TensorBox)):
        raise AssertionError("expected: isinstance(x, TensorBox)")
    if not (isinstance(size, (list, tuple))):
        raise AssertionError("expected: isinstance(size, (list, tuple))")

    # Functional resize clones first; a same-shape resize preserves that clone's
    # logical values and dimension order.
    if memory_format is None and V.graph.sizevars.statically_known_list_equals(
        x.get_size(), size
    ):
        return clone(x)

    if memory_format is None:
        memory_format = torch.contiguous_format
    if memory_format == torch.preserve_format:
        raise RuntimeError(f"unsupported memory format: {memory_format}")

    if memory_format == torch.channels_last:
        if len(size) != 4:
            raise AssertionError("expected: len(size) == 4")
    if memory_format == torch.channels_last_3d:
        if len(size) != 5:
            raise AssertionError("expected: len(size) == 5")

    old_numel = x.get_numel()
    dtype = x.get_dtype()
    device = x.get_device_or_error()

    if (
        torch.are_deterministic_algorithms_enabled()
        and torch.utils.deterministic.fill_uninitialized_memory  # type: ignore[attr-defined]
    ):
        if is_float_dtype(dtype):
            uninitialized_val = float("nan")
        elif is_integer_dtype(dtype):
            uninitialized_val = torch.iinfo(dtype).max
        else:
            uninitialized_val = True
    else:
        # using zero as that is what empty does
        uninitialized_val = 0.0

    if V.graph.sizevars.statically_known_equals(old_numel, 0):  # type: ignore[arg-type]
        return full(size, uninitialized_val, dtype=dtype, device=device)

    strides = x.maybe_get_stride()
    has_overlapping = strides is not None and any(
        V.graph.sizevars.statically_known_equals(s, 0) for s in strides
    )
    if strides is not None and not has_overlapping:
        # The preserve-format clone removes storage gaps but retains dimension
        # order. Flatten logical elements in that order, preserving view offsets.
        fill_order = ir.stride_order2fill_order(ir.get_stride_order(strides))
        x = permute(x, list(reversed(fill_order)))
    x_flat = view(x, [old_numel])
    flat_loader = x_flat.make_loader()
    out_stride = ir.FlexibleLayout.stride_ordered_for_memory_format(size, memory_format)
    out_indexer = ir.FixedLayout(device, dtype, size, out_stride).make_indexer()

    def inner_fn(idx):
        flat_index = out_indexer(idx)
        flat_index_expr = ops.index_expr(flat_index, torch.int64)
        limit = ops.index_expr(old_numel, torch.int64)
        mask = ops.lt(flat_index_expr, limit)
        return ops.masked(mask, lambda: flat_loader([flat_index]), uninitialized_val)

    out = Pointwise.create(
        device=device, dtype=dtype, inner_fn=inner_fn, ranges=list(size)
    )
    return out


from torch._higher_order_ops.auto_functionalize import auto_functionalized


make_fallback(auto_functionalized)


@register_lowering(triton_kernel_wrapper_mutation)
def triton_kernel_wrap_(
    *,
    kernel_idx,
    constant_args_idx,
    grid,
    tma_descriptor_metadata,
    kwargs,
    launch_kwargs=None,
):
    from torch._higher_order_ops.triton_kernel_wrap import kernel_side_table

    constant_args = kernel_side_table.get_constant_args(constant_args_idx)
    ir.UserDefinedTritonKernel(
        kernel_idx=kernel_idx,
        grid=grid,
        tma_descriptor_metadata=tma_descriptor_metadata,
        kernel_args={**kwargs, **constant_args},
        launch_kwargs=() if launch_kwargs is None else launch_kwargs,
    )
    return {key: val for key, val in kwargs.items() if isinstance(val, TensorBox)}


@register_lowering(torch.ops.higher_order.cond, type_promotion_kind=None)
def cond(
    pred, true_fn, false_fn, operands
) -> list[ir.TensorBox | ir.ShapeAsConstantBuffer]:
    # TODO: when graph_partition is enabled, skip - partitioning handles control flow
    # we run into memory cleanup issue
    if any(isinstance(x, IRNode) and is_triton(x) for x in [pred, *operands]):
        msg = "control flow operator: torch.cond."
        if stack_trace := V.graph.current_node.meta.get("stack_trace", None):
            msg = f"{msg} Found from : \n {stack_trace}"
        V.graph.disable_cudagraphs_reason = msg

    # The branches are reordered to [false_fn, true_fn]
    # because during codegen the pred is converted to an integer with True -> 1 and False -> 0.
    # When iterating over the branches the false_fn is associated index 0.
    result = ir.Switch.create(pred, [false_fn, true_fn], operands, is_cond=True)
    return list(map(TensorBox.create, result))  # pyrefly: ignore no-matching-overload


@register_lowering(torch.ops.higher_order.switch, type_promotion_kind=None)
def switch(index, branches, operands) -> list[ir.TensorBox | ir.ShapeAsConstantBuffer]:
    # TODO: cudagraph support for torch.switch is not yet implemented; always disable.
    msg = "control flow operator: torch.switch."
    if stack_trace := V.graph.current_node.meta.get("stack_trace", None):
        msg = f"{msg} Found from : \n {stack_trace}"
    V.graph.disable_cudagraphs_reason = msg

    result = ir.Switch.create(index, branches, operands)
    return list(map(TensorBox.create, result))  # pyrefly: ignore no-matching-overload


@register_lowering(torch.ops.higher_order.while_loop, type_promotion_kind=None)
def while_loop(cond_fn, body_fn, carried_inputs, additional_inputs, stack_output=False):
    # Skip when partitioning splits off cudagraph-unsafe ops: it handles control
    # flow.
    if not V.graph.partition_plan.cudagraphs_per_partition and any(
        isinstance(x, IRNode) and is_triton(x)
        for x in carried_inputs + additional_inputs
    ):
        msg = "control flow operator: torch.while_loop."
        if stack_trace := V.graph.current_node.meta.get("stack_trace", None):
            msg = f"{msg} Found from : \n {stack_trace}"
        V.graph.disable_cudagraphs_reason = msg

    result = ir.WhileLoop.create(
        cond_fn, body_fn, carried_inputs, additional_inputs, stack_output
    )
    if not (isinstance(result, Sequence)):
        raise AssertionError("expected: isinstance(result, Sequence)")
    return list(map(ir.WhileLoop._maybe_wrap_as_tensor_box, result))


register_lowering(
    torch.ops.higher_order.while_loop_stack_output, type_promotion_kind=None
)(functools.partial(while_loop, stack_output=True))


@register_lowering(torch.ops.higher_order.invoke_subgraph, type_promotion_kind=None)
def invoke_subgraph(subgraph_fn: ir.Subgraph, identifier: str, *operands):
    result = ir.InvokeSubgraph.create(subgraph_fn, *operands)
    return list(map(TensorBox.create, result))  # type: ignore[call-overload]


_MISSING = object()


def process_subgraph_nodes(graph_module: torch.fx.GraphModule, args: list[Any]):
    """Process nodes from a FX graph by executing them through V.graph.

    This is a common pattern for executing a subgraph's nodes:
    - Placeholder nodes are mapped to the provided args
    - Output nodes return their result
    - Other nodes are executed via V.graph.run_node

    ``args`` holds one entry per placeholder, so placeholders are counted
    separately from nodes.  fx does not require placeholders to be a
    contiguous prefix of the graph, and a decomposition running over the
    subgraph can leave ops between them; indexing ``args`` by node position
    would then read past its end.
    """
    output = _MISSING

    placeholder_idx = 0
    for node in graph_module.graph.nodes:
        if node.op == "placeholder":
            if node in V.graph.env:
                raise AssertionError("expected: node not in V.graph.env")
            V.graph.env[node] = args[placeholder_idx]
            placeholder_idx += 1
            continue
        elif node.op == "output":
            output_args, kwargs = V.graph.fetch_args_kwargs_from_env(node)
            output = torch.fx.Interpreter.output(V.graph, node, output_args, kwargs)
        else:
            if node in V.graph.env:
                raise AssertionError("expected: node not in V.graph.env")
            # Track current node for error diagnostics; restore after run_node to handle nested calls correctly
            saved_current_node = V.graph.current_node
            try:
                V.graph.current_node = node
                V.graph.env[node] = V.graph.run_node(node)
            finally:
                V.graph.current_node = saved_current_node

    if output is _MISSING:
        raise RuntimeError("No output node found in graph")

    return output


# Import the control_deps_op HOP for lowering
from torch._inductor.fx_passes.control_dependencies import control_deps


@register_lowering(control_deps, type_promotion_kind=None)
def control_deps_op_lowering(additional_deps, subgraph_fn, *args):
    """
    Lower control_deps_op by ensuring dependencies are realized and tracking them.

    The control_deps_op HOP makes dependencies explicit in the graph. During lowering:
    1. Realize all additional dependencies to ensure they're computed
    2. Execute the target operation normally
    3. Track the dependencies for the scheduler
    """
    # Pair lowered deps with their original FX nodes so we can handle void ops
    # (e.g. record_event) that lower to None but still create operations that
    # subsequent control_deps nodes (e.g. wait_event) must be ordered after.
    original_dep_nodes = V.graph.current_node.args[0]
    if not (isinstance(original_dep_nodes, tuple)):
        raise AssertionError("expected: isinstance(original_dep_nodes, tuple)")

    dep_names: list[str] = []
    for dep, orig_node in zip(additional_deps, original_dep_nodes, strict=True):
        dep_ir_nodes = [
            dep_leaf
            for dep_leaf in pytree.tree_leaves(dep)
            if isinstance(dep_leaf, IRNode)
        ]
        for dep_ir_node in dep_ir_nodes:
            dep_ir_node.realize()
            dep_names.append(dep_ir_node.get_name())
        if isinstance(orig_node, torch.fx.Node):
            found = V.graph._void_ctrl_dep_op_names.get(orig_node, [])
            dep_names.extend(found)

    original_args = V.graph.current_node.args
    arg_offset = 2  # first two args (additional_deps, subgraph)
    if len(args) + arg_offset != len(original_args):
        raise AssertionError("expected: len(args) + arg_offset == len(original_args)")

    operation_len = len(V.graph.operations)
    if len(subgraph_fn.graph_module.graph.find_nodes(op="placeholder")) != len(args):
        raise AssertionError(
            'expected: len(subgraph_fn.graph_module.graph.find_nodes(op="pl...'
        )

    # Process subgraph nodes using the shared helper
    output = process_subgraph_nodes(subgraph_fn.graph_module, list(args))

    if not (additional_deps):
        raise AssertionError("expected: additional_deps")

    new_ops = V.graph.operations[operation_len:]

    # Store buffer names of void ops (e.g. record_event has NoneLayout) so that
    # subsequent control_deps nodes (e.g. wait_event) can depend on them even
    # though void ops don't produce a usable tensor value.  We detect void ops
    # by NoneLayout rather than checking `output is None`, because the overall
    # control_deps output may be a passthrough tuple (not None) even when the
    # subgraph contains a void op.
    #
    # Skip ops that are not themselves named buffers (op.name is None).  This
    # excludes multi-output kernels like UserDefinedTritonKernel, whose buffer
    # identity lives on their MutationOutput children rather than the op: the
    # op is registered only as an Operation, and Buffer.get_name() asserts on
    # the missing self.name.  Downstream ordering for those ops is already
    # captured through the named MutationOutput buffers they produce.
    void_names = [
        op.get_name()
        for op in new_ops
        if isinstance(op, ir.Buffer)
        and op.name is not None
        and isinstance(op.layout, ir.NoneLayout)
    ]
    if void_names:
        V.graph._void_ctrl_dep_op_names[V.graph.current_node] = void_names

    # some operators, like wait_tensor, just return their input,
    # so its more robust to add dep to the operation itself,
    # otherwise you can have a cycle of
    # a = coll
    # b = control_deps(a, mm, ...)
    # c = control_deps(b, wait, ...)
    # if c == a, then you have a cycle.
    subgraph_ops = V.graph.operations[operation_len:]
    for op in subgraph_ops:
        for dep_name in dep_names:
            op_name = op.operation_name
            if op_name is None:
                raise AssertionError("expected: op_name is not None")
            V.graph.additional_buffer_deps[op_name].add(dep_name)

    # Pass-through versioning: inputs that are also outputs get an
    # OrderingOutput so future readers are ordered after all subgraph ops.
    # TODO: if control_deps ever wraps ops that truly mutate a pass-through
    # (not just ordering), this needs MutationOutput instead of OrderingOutput.
    input_names = OrderedSet()
    for a in args:
        if isinstance(a, IRNode):
            a.realize()
            input_names.add(a.get_name())
    output_leaves = list(pytree.tree_leaves(output)) if output is not None else []
    passthrough_vals = []
    for v in output_leaves:
        if isinstance(v, IRNode):
            v.realize()
            if v.get_name() in input_names:
                passthrough_vals.append(v)
    for val in passthrough_vals:
        barrier = ir.OrderingBarrier(val)
        barrier_op = barrier.get_operation_name()
        for op in subgraph_ops:
            op_name = op.operation_name
            if op_name is not None:
                buf_name = op.get_buffer_name()
                if buf_name is not None:
                    V.graph.additional_buffer_deps[barrier_op].add(buf_name)

    return output


@register_lowering(torch._higher_order_ops.invoke_quant, type_promotion_kind=None)
def invoke_quant_tracer(subgraph_fn: ir.Subgraph, *operands, scheme=None):
    output = None
    quant_options = V.graph.current_node.meta.get("quant_options", None)
    if quant_options is None:
        raise AssertionError("expected: quant_options is not None")

    for i, node in enumerate(subgraph_fn.graph_module.graph.nodes):
        if node.op == "placeholder":
            V.graph.env[node] = operands[i]
            continue
        # todo getattr
        elif node.op == "output":
            args, kwargs = V.graph.fetch_args_kwargs_from_env(node)

            for v in itertools.chain(args, kwargs.values()):
                v.realize()

                if quant_options.codegen_low_precision:
                    V.graph.low_precision_codegen_ops.add(v.get_operation_name())

                V.graph.invoke_quant_ops.add(v.get_operation_name())

            output = torch.fx.Interpreter.output(V.graph, node, args, kwargs)
        else:
            V.graph.env[node] = V.graph.run_node(node)

    return output


@register_lowering(associative_scan_op, type_promotion_kind=None)
def associative_scan(combine_fn: ir.Subgraph, xs, additional_inputs: tuple[Any, ...]):
    from .subgraph_lowering import InputDescriptor, lower_pointwise_subgraph

    # combine_mode="pointwise" codegen requires a backend with scan support
    # (e.g. Triton on CUDA/XPU). The eager wrapper no longer enforces a device
    # requirement, so check every leaf here -- before lower_pointwise_subgraph
    # runs -- to raise a clear device-specific error. ir.Scan.create re-checks
    # the same feature on xs[0] below and otherwise fails with a generic "Unable
    # to generate code" error. See https://github.com/pytorch/pytorch/issues/186594.
    for x in xs:
        device = x.get_device()
        if not V.graph.has_feature(device, BackendFeature.SCAN):
            device_str = device.type if device is not None else "unknown device"
            raise RuntimeError(
                "associative_scan with combine_mode='pointwise' is not supported "
                f"on {device_str}. Try to use combine_mode='generic'."
            )

    num_scan_inputs = 2 * len(xs)
    placeholders = [
        node for node in combine_fn.graph_module.graph.nodes if node.op == "placeholder"
    ]
    additional_placeholders = placeholders[num_scan_inputs:]
    if len(additional_placeholders) != len(additional_inputs):
        raise RuntimeError("Unable to generate code for associative_scan op")

    # Dynamic shapes can lift symbols from the scan element metadata into the
    # combine graph even when the combine function does not read them.
    unsupported_inputs = []
    for arg, placeholder in zip(additional_inputs, additional_placeholders):
        if not isinstance(arg, (int, sympy.Basic)) or placeholder.users:
            unsupported_inputs.append(arg)
    if unsupported_inputs:
        raise RuntimeError(
            "Unable to generate code for associative_scan op, because there are "
            "unsupported lifted arguments"
        )

    subgraph_inputs = [
        InputDescriptor(dtype=x.get_dtype(), device=x.get_device())
        for x in itertools.chain(xs, xs)
    ]
    subgraph_inputs.extend(additional_inputs)
    lowered_combine_fn = lower_pointwise_subgraph(combine_fn, subgraph_inputs)

    def wrapped_combine_fn(lhs, rhs):
        return lowered_combine_fn(
            *pytree.tree_leaves(lhs),
            *pytree.tree_leaves(rhs),
            *additional_inputs,
        )

    kwargs = _make_scan_inner(xs[0], axis=0, dtype=None)
    kwargs["dtypes"] = tuple(x.get_dtype() for x in xs)
    kwargs["inner_fns"] = tuple(x.make_loader() for x in xs)
    result = ir.Scan.create(
        combine_fn=wrapped_combine_fn,
        can_fallback_to_aten=False,
        **kwargs,
    )
    if result[0] is None:
        raise RuntimeError("Unable to generate code for associative_scan op")
    return result


@register_lowering(torch.ops.prims._sink_tokens.default)
def _sink_tokens(tokens):
    return None


@register_lowering(torch.ops.prims._make_token.default)
def _make_token():
    return None


@register_lowering(torch.ops.higher_order.with_effects, type_promotion_kind=None)
def with_effects(token, op, *args, **kwargs):
    """
    We lower the operator directly, and then we add StarDep dependencies to all
    the newly created nodes in the graph.
    """
    from torch._higher_order_ops.effects import _get_effect, _get_schema

    # Get effect type
    effect_type = _get_effect(op)
    if effect_type is None and op is torch.ops.higher_order.invoke_subgraph:
        from torch._guards import InvokeSubgraphCache, TracingContext

        tracing_ctx = TracingContext.try_get()
        if tracing_ctx:
            invoke_subgraph_cache = tracing_ctx.hop_dispatch_set_cache.get_cache(
                torch.ops.higher_order.invoke_subgraph
            )
            if invoke_subgraph_cache:
                if not (isinstance(invoke_subgraph_cache, InvokeSubgraphCache)):
                    raise AssertionError(
                        "expected: isinstance(invoke_subgraph_cache, InvokeSubgraphCache)"
                    )
                # args[1] is identifier
                effects = invoke_subgraph_cache.get_effects(args[1])
                if effects:
                    if len(effects) != 1:
                        raise AssertionError("Multiple effects NYI")
                    effect_type = next(iter(effects))

    # An effectful op may retain its tensor inputs in state inductor cannot see
    # (e.g. pushing a tensor onto a torchbind queue), so the input buffers must
    # never have their storage recycled for another buffer. This is retention,
    # not ordering: no dependency edge can express "the callee kept a reference",
    # so the ordering dep below (deliberately weak) does not cover it. We pin the
    # inputs of every ORDERED op rather than only those that can actually retain
    # them, since there is no reliable "retains inputs" signal: retention happens
    # inside the op implementation, so it is absent from the schema (queue_push
    # reports alias_info=None), the EffectType enum only encodes ordering, and a
    # ScriptObject argument merely triggers the default effect. Under-pinning
    # silently miscompiles, so the bounded over-pinning is the intended tradeoff.
    # never_reuse_but_free_buffers rather than never_reuse_buffers: dropping
    # inductor's own reference is safe here, only recycling the storage is not.
    if effect_type:
        for arg in pytree.tree_leaves((args, kwargs)):
            if isinstance(arg, TensorBox):
                arg.realize()
                V.graph.never_reuse_but_free_buffers.add(arg.get_name())

    # Track operations before
    operation_len = len(V.graph.operations)

    # Lower the op
    if op in lowerings:
        result = lowerings[op](*args, **kwargs)
        # Realize so that we can get the ops to show up in V.graph.operations
        pytree.tree_map_only(TensorBox, lambda a: a.realize(), result)
    else:

        def wrap_tensors(x):
            return x.wrap_for_lowering() if isinstance(x, ir.IRNode) else x

        result = pytree.tree_map(
            wrap_tensors, ir.FallbackKernel.create(op, *args, **kwargs)
        )

    # Get all the operations created during the lowering above, and order them
    # after the previous op with the same effect. This is an ordering constraint
    # only: an effect edge says nothing about whether this op reads the previous
    # one's buffer, so it goes through additional_buffer_deps, which the
    # scheduler installs as WeakDep(is_fake=True). A strong dep would be counted
    # as a real read and would extend the previous buffer's lifetime past its
    # last true use, defeating both reuse and deallocation.
    if len(V.graph.operations[operation_len:]) <= 0:
        raise AssertionError(
            f"No operation nodes were generated when lowering effectful operator {op}."
        )
    if effect_type:
        prev_effect_buffer = V.graph.effectful_ops.get(effect_type)
        for new_op in V.graph.operations[operation_len:]:
            # Patch has_side_effects to return True
            new_op.has_side_effects = lambda: True  # pyrefly: ignore[missing-attribute]
            if prev_effect_buffer:
                op_name = (
                    new_op.get_operation_name()
                )  # pyrefly: ignore[missing-attribute]
                V.graph.additional_buffer_deps[op_name].add(
                    prev_effect_buffer.get_name()
                )
        # Update the effectful ops chain to point to the latest operation
        V.graph.effectful_ops[effect_type] = (
            new_op  # pyrefly: ignore[unsupported-operation]
        )

    try:

        def convert_ir_to_value(a):
            if isinstance(a, ir.TorchBindObject):
                return a.get_value()
            elif isinstance(a, TensorBox):
                # TensorBox wraps StorageBox, which wraps the actual buffer
                # We need to get the example tensor from the inner buffer
                try:
                    storage = a.data
                    if hasattr(storage, "data") and hasattr(
                        storage.data, "get_example"
                    ):
                        return storage.data.get_example()
                except (AttributeError, NotImplementedError):
                    pass
                # Fall back to returning the TensorBox itself if get_example fails
                return a
            return a

        schema_args, schema_kwargs = pytree.tree_map(
            convert_ir_to_value, (args, kwargs)
        )
        schema = _get_schema(op, schema_args, schema_kwargs)
    except RuntimeError as e:
        error_msg = str(e)
        log.warning(
            "Failed to get schema for %s: %s. Assuming list output", op, error_msg
        )
        if isinstance(result, (tuple, list)):
            return (token, *result)
        else:
            return (token, result)

    if len(schema.returns) == 0:
        return (token, result)
    elif len(schema.returns) == 1:
        return (token, result)
    else:
        return (token, *result)


from .comm_lowering import register_comm_lowerings, register_symm_mem_lowerings


register_comm_lowerings()
register_symm_mem_lowerings()


@register_lowering(inductor_prims.prepare_softmax_online, type_promotion_kind=None)
def prepare_softmax_online(x, dim):
    """
    Lowering inductor_prims.prepare_softmax_online to compute max/sum with
    online softmax reductions when profitable.
    """
    kwargs = _make_reduction_inner(
        x, axis=dim, keepdims=True, dtype=None, override_return_dtype=None
    )

    rnumel = V.graph.sizevars.simplify(sympy_product(kwargs["reduction_ranges"]))

    if V.graph.sizevars.statically_known_geq(
        rnumel, config.unroll_reductions_threshold
    ):
        max_tensor, sum_tensor = OnlineSoftmaxReduction.create(
            input_node=x, num_output=2, **kwargs
        )
        return max_tensor, sum_tensor
    else:
        amax = reduce_amax(x, dim, keepdims=True)
        exp = lowerings[aten.exp](sub(x, amax))
        xsum = sum_(exp, dim, keepdims=True)
        return amax, xsum


@register_lowering(inductor_prims.cvt_e8m0_rceil, type_promotion_kind=None)
def cvt_e8m0_rceil_lowering(inp):
    """
    Lowering for cvt_e8m0_rceil. Uses PTX cvt.rp.satfinite.ue8m0x2.f32 on NVIDIA SM100+.

    The PTX instruction takes 2 float32 and outputs 2 e8m0 packed in uint16.
    Currently we pass 0.0 as the second input and only use the low byte result.
    """
    # TODO: Optimize to process pairs (pack=2) by creating a custom Pointwise
    # that loads adjacent elements, applies PTX to both, and uses a follow-up
    # kernel to extract the packed uint16 results as uint8.
    if not is_nvidia_sm100_or_later():
        raise NotImplementedError(
            "cvt_e8m0_rceil requires NVIDIA SM100+ (Blackwell) for PTX instruction support"
        )

    dtype = inp.get_dtype()
    if dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError(
            f"cvt_e8m0_rceil requires float32, float16, or bfloat16 input, got {dtype}"
        )

    # Upcast bf16/fp16 to float32 for PTX instruction
    if dtype != torch.float32:
        inp = to_dtype(inp, torch.float32)

    fn = functools.partial(
        ops.inline_asm_elementwise,
        asm="cvt.rp.satfinite.ue8m0x2.f32 $0, 0.0, $1;",
        constraints="=h,r",
        dtype=torch.uint16,
        is_pure=True,
        pack=1,
    )
    result = make_pointwise(fn)(inp)
    return to_dtype(result, torch.uint8)


@register_lowering(
    torch._higher_order_ops.inline_asm_elementwise, type_promotion_kind=None
)
def lower_inline_asm_elementwise(
    *inputs, asm_str, constraints, dtype, is_pure=True, pack=1
):
    inputs = broadcast_tensors(*inputs)

    input_dtypes = tuple(inp.get_dtype() for inp in inputs)
    output_dtypes = dtype if isinstance(dtype, tuple) else (dtype,)
    loaders = [inp.make_loader() for inp in inputs]

    def make_output(output_index):
        output_dtype = output_dtypes[output_index]

        def inner_fn(idx):
            vals = tuple(loader(idx) for loader in loaders)
            result = ops.inline_asm_elementwise(
                *vals,
                asm=asm_str,
                constraints=constraints,
                dtype=output_dtype,
                is_pure=is_pure,
                pack=pack,
                input_dtypes=input_dtypes,
                output_dtypes=output_dtypes if len(output_dtypes) > 1 else None,
                output_index=output_index,
            )
            # Inductor computes bf16/fp16 in fp32. Upcast so fused downstream
            # ops (reductions, etc.) see fp32 values. The Pointwise's storage dtype
            # handles the final downcast on store.
            if output_dtype in (torch.float16, torch.bfloat16):
                result = ops.to_dtype(result, torch.float32)
            return result

        return ir.Pointwise.create(
            device=inputs[0].get_device(),
            dtype=output_dtype,
            inner_fn=inner_fn,
            ranges=list(inputs[0].get_size()),
        )

    outputs = tuple(make_output(i) for i in range(len(output_dtypes)))
    return outputs if isinstance(dtype, tuple) else outputs[0]


# populate lowerings defined in kernel/*
from . import kernel


import_submodule(kernel)

from . import (
    jagged_lowerings,
    mkldnn_lowerings,  # noqa: F401  # registers oneDNN fusion ops on import
    quantized_lowerings,
)


jagged_lowerings.register_jagged_ops()
quantized_lowerings.register_quantized_ops()
quantized_lowerings.register_woq_mm_ops()


@contextlib.contextmanager
def force_fallback(op: torch._ops.OpOverload):
    """
    A context manager to force fallback an op. Used in unit test
    for FallbackKernel.
    """
    if not (isinstance(op, torch._ops.OpOverload)):
        raise AssertionError("Only OpOverload to make the clean up easier")
    old_handler = lowerings.get(op)
    try:
        register_lowering(op)(fallback_handler(op))
        yield
    finally:
        if old_handler:
            lowerings[op] = old_handler
        else:
            lowerings.pop(op)
