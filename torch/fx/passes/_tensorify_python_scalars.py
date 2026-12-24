from __future__ import annotations

import logging
import operator
from typing import Any, TYPE_CHECKING

from sympy import Integer, Number, Symbol
from sympy.logic.boolalg import BooleanAtom

import torch
import torch.fx as fx
from torch._dynamo.exc import TensorifyScalarRestartAnalysis
from torch._dynamo.symbolic_convert import TensorifyState
from torch._dynamo.utils import _is_tensorify_enabled, get_metrics_context
from torch._prims_common import (
    corresponding_real_dtype,
    elementwise_dtypes,
    ELEMENTWISE_TYPE_PROMOTION_KIND,
    get_computation_dtype,
)
from torch._subclasses.fake_tensor import is_fake_tensor
from torch.fx._utils import lazy_format_graph_code
from torch.fx.experimental.symbolic_shapes import (
    guard_scalar,
    has_free_symbols,
    ShapeEnv,
)

# TODO: refactor
from torch.fx.passes.runtime_assert import _get_sym_val
from torch.fx.proxy import MetaProxy
from torch.utils._sympy.interp import _run_sympy_handler, sympy_interp
from torch.utils._sympy.reference import TensorReferenceAnalysis
from torch.utils._sympy.symbol import symbol_is_type, SymT


if TYPE_CHECKING:
    from torch._subclasses import fake_tensor
    from torch.fx.graph_module import GraphModule


__all__: list[str] = []

log = logging.getLogger(__name__)
graph_code_log = torch._logging.getArtifactLogger(__name__, "graph_code_verbose")

# The general shape of this transformation is to look for Tensor operations
# that take a backed SymFloat as an argument, and then redo them as tensor
# compute (with ints and tensors as inputs). For example, add(Tensor, Scalar)
# can be translated into add(Tensor, Tensor). Because Dynamo has already
# arranged for floats to be Tensor inputs to the graph, for typical float
# compute you can entirely translate the Python float operations into Tensor
# operations with only Tensor inputs.
#
# This pass is also responsible for doing CSE on the fly as we do this, since
# you don't want to keep recomputing the same quantity over and over again if
# it's used multiple times.
#
# This pass runs on the JOINT graph produced by AOT Autograd, prior to partitioning.
# The primary goal of this pass is to eliminate floats by replacing TensorScalar
# operations with TensorTensor operations and then Dead Code Elimination (DCE) of
# the item calls, which effectively removes the floats.
#
# This needs to happen before partitioning because it influences partitioning decisions,
# specifically by ensuring that we don't need to save floats across partitions.
# Additionally, there is a separate pass that changes which device computations
# occur on. That pass must be run after this one, but still before partitioning.
#
# HISTORY NOTE: Originally, I wanted to formulate this pass as pushing item()
# calls down, transforming float compute into int compute as we went. If you
# manage to eliminate all float compute, this ends up being equivalent, but
# there is a critical difference when some floats cannot be eliminated: when
# we call item() on them, what should it's SymFloat be? Ideally, it would
# be the same backed SymFloat we had before. But without symbolic expression
# propagation on tensor quantities, repropagating would instead give you an
# unbacked SymFloat. Maybe it is a good idea to implement symbolic propagation
# on 0d scalar tensors, but I decided to go for something simpler to start.
#
# The boring stuff:
#
# * What operators can I Tensor-ify? (Anything with a Scalar argument)
# * How do I Tensor-ify a SymFloat sympy expression (Sympy -> Op Handler -> Tensor)
#
# TODO: make sure this runs before CPU->CUDA pass for cudagraph friendliness


SUPPORTED_OPS = {
    torch.ops.aten.mul.Tensor: torch.ops.aten.mul.Tensor,
    torch.ops.aten.mul.Scalar: torch.ops.aten.mul.Tensor,
    torch.ops.aten.add.Tensor: torch.ops.aten.add.Tensor,
    torch.ops.aten.sub.Tensor: torch.ops.aten.sub.Tensor,
    torch.ops.aten.div.Tensor: torch.ops.aten.div.Tensor,
    torch.ops.aten.pow.Tensor_Tensor: torch.ops.aten.pow.Tensor_Tensor,
    torch.ops.aten.lerp.Scalar: torch.ops.aten.lerp.Tensor,
    torch.ops.aten.addcmul.default: torch.ops.aten.addcmul.default,
    operator.mul: torch.ops.aten.mul.Tensor,
    operator.add: torch.ops.aten.add.Tensor,
    operator.sub: torch.ops.aten.sub.Tensor,
    operator.truediv: torch.ops.aten.div.Tensor,
    operator.pow: torch.ops.aten.pow.Tensor_Tensor,
    torch.ops.aten.gt.Scalar: torch.ops.aten.gt.Tensor,
    torch.ops.aten.lt.Scalar: torch.ops.aten.lt.Tensor,
    torch.ops.aten.ge.Scalar: torch.ops.aten.ge.Tensor,
    torch.ops.aten.le.Scalar: torch.ops.aten.le.Tensor,
    torch.ops.aten.eq.Scalar: torch.ops.aten.eq.Tensor,
    torch.ops.aten.ne.Scalar: torch.ops.aten.ne.Tensor,
    operator.gt: torch.ops.aten.gt.Tensor,
    operator.lt: torch.ops.aten.lt.Tensor,
    operator.ge: torch.ops.aten.ge.Tensor,
    operator.le: torch.ops.aten.le.Tensor,
    operator.eq: torch.ops.aten.eq.Tensor,
    operator.ne: torch.ops.aten.ne.Tensor,
    torch.ops.aten.clamp_min.default: torch.ops.aten.clamp_min.Tensor,
    torch.ops.aten.clamp_max.default: torch.ops.aten.clamp_max.Tensor,
    # CUDA `_foreach_add.Tensor` rejects a CPU 0-d tensor; `_foreach_add.List` broadcasts it.
    torch.ops.aten._foreach_add.Scalar: torch.ops.aten._foreach_add.List,
    torch.ops.aten._foreach_mul.Scalar: torch.ops.aten._foreach_mul.Tensor,
    torch.ops.aten._foreach_div.Scalar: torch.ops.aten._foreach_div.Tensor,
    # TODO: SymFloat `alpha=` on `_foreach_add.List` (foreach SGD, Adadelta) and `value=`
    # on `_foreach_addcdiv.Scalar` (foreach RMSprop) still specialize lr, so a schedule
    # recompiles until recompile_limit. They need an FMA-exact lowering, like the
    # `aten.addcmul` one for `alpha=` below.
    # TODO: the backward of `_foreach_div.Scalar` calls `aten.div.Scalar(grad, s)`,
    # which is not supported here, so foreach div on lists that require grad still
    # specializes s. It needs the CUDA reciprocal rewrite used for `_foreach_div.Scalar`.
}

# Ops whose keyword-only `alpha` scalar multiplies args[1] before add/sub.
_ALPHA_KWARG_OPS: frozenset[torch._ops.OpOverload] = frozenset(
    {
        torch.ops.aten.add.Tensor,
        torch.ops.aten.sub.Tensor,
    }
)

# Ops computing `self + value * op(tensor1, tensor2)` with keyword-only `value`,
# mapped to `op`. `aten.addcdiv.default` is omitted because its CUDA lowering
# uses IEEE `div_rn`, whereas `aten.div.Tensor` lowers to approximate division
# unless `eager_numerics.division_rounding` is enabled.
_VALUE_KWARG_OPS: dict[torch._ops.OpOverload, torch._ops.OpOverload] = {
    torch.ops.aten.addcmul.default: torch.ops.aten.mul.Tensor,
}

SUPPORTED_METHOD_OPS = {
    "mul_": torch.ops.aten.mul_.Tensor,
    "add_": torch.ops.aten.add_.Tensor,
    "sub_": torch.ops.aten.sub_.Tensor,
    "div_": torch.ops.aten.div_.Tensor,
}


@torch.fx._compatibility.compatibility(is_backward_compatible=False)
def tensorify_python_scalars(
    gm: GraphModule,
    shape_env: ShapeEnv,
    fake_mode: fake_tensor.FakeTensorMode | fake_tensor.CppFakeTensorMode,
) -> None:
    """
    Converts Python scalar operations into Tensor operations within the graph. This pass looks for
    Tensor operations that involve SymFloat arguments and transforms them into equivalent operations
    that use only Tensor inputs.

    Args:
        gm: The FX graph module representing the computation graph.
        shape_env: The shape environment responsible for symbolic shape tracking and propagation
        during graph transformations.

    Returns:
        None
    """

    if not _is_tensorify_enabled():
        return None

    # This pass uses MetaProxy which relies on __torch_function__.
    # DisableTorchFunctionSubclass may be active here (see #177088),
    # so re-enable dispatch for MetaProxy ops.
    with torch._C._EnableTorchFunction():
        return _tensorify_impl(gm, shape_env, fake_mode)


def _tensorify_impl(
    gm: GraphModule,
    shape_env: ShapeEnv,
    fake_mode: fake_tensor.FakeTensorMode | fake_tensor.CppFakeTensorMode,
) -> None:
    """Helper fn in tensorify_python_scalars so the caller can wrap
    with _EnableTorchFunction (#180906).
    """
    import sympy

    graph = gm.graph
    tracer = fx.proxy.GraphAppendingTracer(graph)
    expr_to_sym_proxy: dict[sympy.Expr, MetaProxy] = {}
    expr_to_tensor_proxy: dict[sympy.Expr, MetaProxy] = {}
    tensorified_symbols: set[sympy.Symbol] = set()
    should_restart = False

    first_non_placeholder = None
    placeholders = set()
    for node in graph.nodes:
        if node.op != "placeholder":
            first_non_placeholder = node
            break
        else:
            placeholders.add(node)

    Analysis = TensorReferenceAnalysis

    def _sympy_interp(expr: sympy.Expr) -> MetaProxy:
        # sympy_interp() with hash consing, and special handling for
        # generating constants correctly

        # hash cons
        if isinstance(expr, Symbol) and expr not in expr_to_tensor_proxy:
            # This is guaranteed to be populated by invariant established by
            # insert_deferred_runtime_asserts
            expr_to_tensor_proxy[expr] = torch.ops.aten.scalar_tensor.default(
                expr_to_sym_proxy[expr]
            )

        # cache constants, why not
        if isinstance(expr, (Integer, Number, BooleanAtom)):
            dtype = None
            c: bool | int | float
            if isinstance(expr, BooleanAtom):
                dtype = torch.bool
                c = bool(expr)
            elif isinstance(expr, sympy.Integer):
                dtype = torch.int64
                c = int(expr)
            elif isinstance(expr, sympy.Number):
                dtype = torch.float64
                c = float(expr)

            node = graph.call_function(
                torch.ops.aten.scalar_tensor.default,
                # pyrefly: ignore [unbound-name]
                (c,),
                {"dtype": dtype},
            )
            with fake_mode:
                # pyrefly: ignore [unbound-name]
                node.meta["val"] = torch.ops.aten.scalar_tensor.default(c, dtype=dtype)
            expr_to_tensor_proxy[expr] = MetaProxy(
                node,
                tracer=tracer,
                fake_mode=fake_mode,
            )

        if expr in expr_to_tensor_proxy:
            return expr_to_tensor_proxy[expr]

        # don't cache
        if isinstance(expr, Symbol):
            return sympy_interp(Analysis, expr_to_tensor_proxy, expr)  # type: ignore[arg-type]

        # hash cons on arguments, run expr handler
        expr_to_tensor_proxy[expr] = _run_sympy_handler(
            Analysis,
            [_sympy_interp(arg) for arg in expr.args],  # type: ignore[arg-type]
            expr,
        )

        return expr_to_tensor_proxy[expr]

    # Float symbols with a ShapeEnv replacement or a non-integer Eq guard
    # (e.g. C++ weight.toDouble() in lerp backward) must specialize so
    # AOTAutogradCache is not poisoned (#194976). Inequality, Ne, and integer Eq
    # guards stay eligible.
    # Lazily scan ShapeEnv float guards only when a SymFloat is actually tensorified.
    guarded_float_symbols: set[sympy.Symbol] | None = None

    def _get_guarded_float_symbols() -> set[sympy.Symbol]:
        nonlocal guarded_float_symbols
        if guarded_float_symbols is None:
            syms: set[sympy.Symbol] = {
                symbol
                for symbol in shape_env.replacements
                if isinstance(symbol, sympy.Symbol)
                and symbol_is_type(symbol, SymT.FLOAT)
            }
            for guard in shape_env.guards:
                if not isinstance(guard.expr, sympy.Eq):
                    continue
                if not any(
                    symbol_is_type(symbol, SymT.FLOAT)
                    for symbol in guard.expr.free_symbols
                ):
                    continue
                if guard.expr.lhs.is_integer and guard.expr.rhs.is_integer:
                    continue
                for symbol in guard.expr.free_symbols:
                    if symbol_is_type(symbol, SymT.FLOAT):
                        syms.add(symbol)
            guarded_float_symbols = syms
        return guarded_float_symbols

    def _tensorify_symfloat(
        sym_node: fx.Node,
        compute_dtype: torch.dtype,
        out_device: torch.device | None,
        local_symbols: set[sympy.Symbol],
    ) -> MetaProxy:
        sym_val = sym_node.meta["val"]
        orig_float_syms = {
            symbol
            # pyrefly: ignore [missing-attribute]
            for symbol in sym_val.node._expr.free_symbols
            if symbol_is_type(symbol, SymT.FLOAT)
        }
        if orig_float_syms and (orig_float_syms & _get_guarded_float_symbols()):
            raise NotImplementedError("float symbol already guarded in ShapeEnv")

        # An aot_function graph can use a size that no node of the graph computes.
        undefined_symbols = (
            sym_val.node.expr.free_symbols
            - expr_to_sym_proxy.keys()
            - expr_to_tensor_proxy.keys()
        )
        if undefined_symbols:
            raise NotImplementedError(f"no node computes {undefined_symbols}")

        try:
            proxy = _sympy_interp(sym_val.node.expr)
        except AttributeError as exc:
            # TensorReferenceAnalysis lacks handlers for some SymPy ops (e.g. Mod).
            raise NotImplementedError(str(exc)) from exc

        local_symbols.update(orig_float_syms)

        # Upcast is irrelevant for bool outputs. Keep complex targets' real dtype.
        if compute_dtype != torch.bool:
            # TODO: eager CPU add rounds the scalar to a bf16/fp16 tensor's dtype; here it
            # stays fp32, so CPU `add.Tensor` can be off by half the scalar's ulp (bf16
            # [-2.0] + 2.003: 0.003, eager 0.0). Inductor's CPU add should round it.
            target_dtype = (
                corresponding_real_dtype(compute_dtype)
                if compute_dtype.is_complex
                else compute_dtype
            )
            if proxy.node.meta["val"].dtype != target_dtype:
                proxy = torch.ops.prims.convert_element_type.default(
                    proxy, target_dtype
                )

        # Move non-CPU scalar proxies (from `.item()` on an accelerator) onto the
        # consumer device so CPU ops never crash or silently promote 0-d outputs.
        proxy_device = proxy.node.meta["val"].device
        if (
            out_device is not None
            and proxy_device.type != "cpu"
            and proxy_device != out_device
        ):
            proxy = torch.ops.prims.device_put.default(proxy, out_device)

        return proxy

    def _upcast_tensor_proxy(
        arg: Any,
        target_dtype: torch.dtype,
    ) -> Any:
        if (
            isinstance(arg, MetaProxy)
            and isinstance(val := arg.node.meta.get("val"), torch.Tensor)
            and val.dtype != target_dtype
        ):
            return torch.ops.prims.convert_element_type.default(arg, target_dtype)
        return arg

    def _lower_lerp_scalar(
        args: list[Any],
        compute_dtype: torch.dtype,
    ) -> MetaProxy:
        # See Note [lerp dual formula] in torch/_inductor/decomposition.py.
        start_compute = _upcast_tensor_proxy(args[0], compute_dtype)
        end_compute = _upcast_tensor_proxy(args[1], compute_dtype)
        weight_compute = args[2]

        diff = torch.ops.aten.sub.Tensor(end_compute, start_compute)
        is_small_weight = torch.ops.aten.lt.Scalar(
            torch.ops.aten.abs.default(weight_compute), 0.5
        )
        neg_one_minus_weight = torch.ops.aten.neg.default(
            torch.ops.aten.add.Tensor(torch.ops.aten.neg.default(weight_compute), 1.0)
        )
        scale = torch.ops.aten.where.self(
            is_small_weight, weight_compute, neg_one_minus_weight
        )

        # Put start_compute first in where so the output inherits start's strides.
        base = torch.ops.aten.where.self(is_small_weight, start_compute, end_compute)
        return torch.ops.aten.addcmul.default(base, diff, scale)

    def _lower_alpha_kwarg(
        replacement_op: Any,
        args: list[Any],
        alpha_proxy: MetaProxy,
        compute_dtype: torch.dtype,
    ) -> tuple[Any, list[Any]]:
        # Fold SymFloat alpha= on floating add/sub into addcmul(a, b, +-alpha)
        # when devices allow it, preserving CUDA FMA rounding order.
        self_arg, other_arg = args[0], args[1]
        self_val = (
            self_arg.node.meta.get("val") if isinstance(self_arg, MetaProxy) else None
        )
        other_val = (
            other_arg.node.meta.get("val") if isinstance(other_arg, MetaProxy) else None
        )

        if not isinstance(other_val, torch.Tensor):
            # Keep the Tensor first when `other` is a Python number or SymInt.
            return (
                replacement_op,
                [
                    _upcast_tensor_proxy(self_arg, compute_dtype),
                    torch.ops.aten.mul.Scalar(alpha_proxy, other_arg),
                ],
            )

        self_compute = _upcast_tensor_proxy(self_arg, compute_dtype)
        other_compute = _upcast_tensor_proxy(other_arg, compute_dtype)

        # CUDA addcmul accepts a 0-d CPU scalar only in tensor2 (scale), not in
        # self/tensor1, so require self and other to share a device.
        can_use_addcmul = (
            isinstance(self_val, torch.Tensor)
            and self_val.device == other_val.device
            and (
                self_val.device.type != "cpu"
                or alpha_proxy.node.meta["val"].device.type == "cpu"
            )
        )
        if can_use_addcmul:
            scale = (
                torch.ops.aten.neg.default(alpha_proxy)
                if replacement_op is torch.ops.aten.sub.Tensor
                else alpha_proxy
            )
            return torch.ops.aten.addcmul.default, [self_compute, other_compute, scale]

        return (
            replacement_op,
            [self_compute, torch.ops.aten.mul.Tensor(other_compute, alpha_proxy)],
        )

    def _lower_value_kwarg(
        inner_op: Any,
        args: list[Any],
        val_proxy: MetaProxy,
        compute_dtype: torch.dtype,
    ) -> tuple[Any, list[Any]]:
        # Match eager's rounding for a value only known at run time:
        #   value = +-1  -> fma(value * t1, t2, self), and value * t1 is exact
        #   other values -> fma(value, op(t1, t2), self)
        self_compute = _upcast_tensor_proxy(args[0], compute_dtype)
        tensor1_compute = _upcast_tensor_proxy(args[1], compute_dtype)
        tensor2_compute = _upcast_tensor_proxy(args[2], compute_dtype)
        inner = inner_op(tensor1_compute, tensor2_compute)

        # XPU eager uses one FMA for 1 but not for -1 (see addcmul_uses_single_fma).
        is_xpu = self_compute.node.meta["val"].device.type == "xpu"
        magnitude = val_proxy if is_xpu else torch.ops.aten.abs.default(val_proxy)
        is_unit = torch.ops.aten.eq.Scalar(magnitude, 1.0)
        signed_tensor1 = torch.ops.aten.mul.Tensor(tensor1_compute, val_proxy)
        factor1 = torch.ops.aten.where.self(is_unit, signed_tensor1, val_proxy)
        factor2 = torch.ops.aten.where.self(is_unit, tensor2_compute, inner)
        return torch.ops.aten.addcmul.default, [self_compute, factor1, factor2]

    failed_tensorify_ops: set[str] = set()
    nodes = list(graph.nodes)
    for i, node in enumerate(nodes[:-1]):
        with graph.inserting_before(
            nodes[i + 1] if node not in placeholders else first_non_placeholder
        ):
            # Look for tensor.item() calls on placeholders
            if (
                node is not None
                and node.op == "call_function"
                and node.target is torch.ops.aten._local_scalar_dense.default
            ):
                source_tensor = node.args[0].meta["val"]
                dtype = source_tensor.dtype

                if not isinstance(node.args[0], fx.Node):
                    raise AssertionError(f"Expected fx.Node, got {node.args[0]}")

                s = node.meta["val"].node.expr

                expr_to_sym_proxy[s] = MetaProxy(
                    node, tracer=tracer, fake_mode=fake_mode
                )

                # only tensorify if the dtype is floating point
                if not dtype.is_floating_point:
                    continue

                expr_to_tensor_proxy[s] = MetaProxy(
                    node.args[0], tracer=tracer, fake_mode=fake_mode
                )
                if len(source_tensor.shape) != 0:
                    # .item() always produces a scalar value, even when it is
                    # called on a size-1 tensor with rank > 0. Preserve that 0-d
                    # semantics before tensorifying the scalar expression so
                    # later tensor math and autograd tangents do not keep an
                    # accidental length-1 dimension.
                    expr_to_tensor_proxy[s] = torch.ops.aten.reshape.default(
                        expr_to_tensor_proxy[s], []
                    )
                # Upcast the float tensor to torch.float64 to avoid precision problem
                expr_to_tensor_proxy[s] = torch.ops.prims.convert_element_type.default(
                    expr_to_tensor_proxy[s], torch.float64
                )

            # pyrefly: ignore [bad-argument-type]
            elif (sym_expr := _get_sym_val(node)) is not None:
                if sym_expr not in expr_to_sym_proxy and not isinstance(
                    sym_expr, (sympy.Number, sympy.logic.boolalg.BooleanAtom)
                ):
                    expr_to_sym_proxy[sym_expr] = MetaProxy(
                        # pyrefly: ignore [bad-argument-type]
                        node,
                        tracer=tracer,
                        fake_mode=fake_mode,
                    )

            # Specialize all dimensions that contain symfloats. Here's
            # an example test that requires this:
            # PYTORCH_OPINFO_SAMPLE_INPUT_INDEX=4 python test/inductor/test_torchinductor_opinfo.py TestInductorOpInfoCUDA.test_comprehensive_nn_functional_interpolate_bicubic_cuda_float32

            val = node.meta.get("val")
            if is_fake_tensor(val):
                for dim in val.shape:
                    if isinstance(dim, torch.SymInt):
                        for s in dim.node.expr.free_symbols:
                            name = str(s)
                            if symbol_is_type(
                                s, SymT.FLOAT
                            ) and not TensorifyState.should_specialize(name):
                                # In principle, we could support float input that
                                # is used to do size compute. The problem is that
                                # we don't actually want to tensorify the compute
                                # in this case, which means we need codegen support for
                                # all symfloats.
                                TensorifyState.specialize(name)
                                should_restart = True

            # Look for functions to convert

            replacement_op = None
            is_inplace_method = False
            if node.op == "call_function":
                replacement_op = SUPPORTED_OPS.get(node.target)
                # prims::fma is registered lazily by torch._inductor.inductor_prims,
                # so match by op name rather than referencing torch.ops.prims.fma at import.
                if (
                    replacement_op is None
                    and isinstance(node.target, torch._ops.OpOverload)
                    and node.target.name() == "prims::fma"
                ):
                    replacement_op = node.target
            elif node.op == "call_method":
                replacement_op = SUPPORTED_METHOD_OPS.get(node.target)
                is_inplace_method = replacement_op is not None

            if replacement_op is not None:
                # Pure SymFloat/SymBool expression nodes are scalar intermediates,
                # not tensor-valued ops. Let later tensor uses consume their
                # symbolic expression instead of treating them as a tensorify
                # failure here.
                out_val = node.meta.get("val")
                if isinstance(out_val, list) and out_val:
                    is_foreach = True
                    out_dtypes = [v.dtype for v in out_val]
                    out_device: torch.device | None = None
                elif isinstance(out_val, torch.Tensor):
                    is_foreach = False
                    out_dtypes = [out_val.dtype]
                    out_device = out_val.device
                else:
                    continue

                out_dtype = out_dtypes[0]
                compute_dtype = get_computation_dtype(out_dtype)

                use_foreach_div_reciprocal = (
                    is_foreach
                    and replacement_op is torch.ops.aten._foreach_div.Tensor
                    and any(v.device.type == "cuda" for v in out_val)
                )

                args: list[Any] = []
                local_symbols: set[sympy.Symbol] = set()
                transform = False
                failed = False

                for a in node.args:
                    if (
                        isinstance(a, fx.Node)
                        and "val" in a.meta
                        and isinstance(a.meta["val"], torch.SymFloat)
                    ):
                        # A foreach op returns one tensor per list entry, and one 0-d tensor
                        # in compute_dtype serves them all. Each entry must keep the dtype
                        # the Python scalar gave it, or the float specializes:
                        #   [bf16 2-D, fp32 1-D]        fp32 scalar                OK
                        #   [fp32, fp64]                fp64 needs an fp64 scalar  specialize
                        #   [bf16 0-d]                  bf16 * fp32 0-d -> fp32    specialize
                        #   [int32] under bf16 default  int32 * fp32 0-d -> fp32   specialize
                        if is_foreach:
                            scalar_like = torch.empty(
                                (), dtype=compute_dtype, device="meta"
                            )
                            scalar_keeps_out_dtypes = all(
                                elementwise_dtypes(
                                    entry.meta["val"],
                                    scalar_like,
                                    type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT,
                                )[1]
                                == entry_out_dtype
                                and get_computation_dtype(entry_out_dtype)
                                == compute_dtype
                                for entry, entry_out_dtype in zip(
                                    node.args[0], out_dtypes
                                )
                            )
                            if not scalar_keeps_out_dtypes:
                                failed = True
                                break

                        transform = True
                        scalar_compute_dtype = (
                            torch.float64
                            if use_foreach_div_reciprocal
                            else compute_dtype
                        )
                        try:
                            proxy = _tensorify_symfloat(
                                a, scalar_compute_dtype, out_device, local_symbols
                            )
                        except NotImplementedError:
                            # The sweep at the end specializes a weight made of float
                            # inputs. It can't specialize an `.item()` weight, and no
                            # decomposition can branch on one, so keep lerp branchless.
                            weight_symbols = a.meta["val"].node.expr.free_symbols
                            if (
                                node.target is not torch.ops.aten.lerp.Scalar
                                or not compute_dtype.is_floating_point
                                or all(
                                    symbol_is_type(symbol, SymT.FLOAT)
                                    for symbol in weight_symbols
                                )
                            ):
                                transform = False
                                failed = True
                                break
                            proxy = torch.ops.aten.scalar_tensor.default(
                                MetaProxy(a, tracer=tracer, fake_mode=fake_mode),
                                dtype=compute_dtype,
                            )
                        args.append(proxy)
                    elif isinstance(a, fx.Node):
                        args.append(MetaProxy(a, tracer=tracer, fake_mode=fake_mode))
                    elif is_foreach and isinstance(a, list):
                        args.append(
                            [
                                MetaProxy(t, tracer=tracer, fake_mode=fake_mode)
                                for t in a
                            ]
                        )
                    else:
                        args.append(a)

                if failed:
                    failed_tensorify_ops.add(str(node.target))
                    continue

                if transform and is_foreach:
                    # A CPU 0-d tensor works with entries on any device. A device 0-d
                    # tensor (e.g. CUDA `.item()`) only works on its own device, and
                    # eager rounds it to a bf16/fp16 entry's dtype: 70000 -> inf in fp16.
                    scalar_device = args[1].node.meta["val"].device
                    if scalar_device.type != "cpu" and any(
                        v.device != scalar_device
                        or v.dtype in (torch.bfloat16, torch.float16)
                        for v in out_val
                    ):
                        failed_tensorify_ops.add(str(node.target))
                        continue

                    # Eager CPU add rounds the scalar to a bf16/fp16 entry's dtype,
                    # but Inductor's CPU add of an fp32 0-d tensor does not.
                    if replacement_op is torch.ops.aten._foreach_add.List and any(
                        v.device.type == "cpu"
                        and v.dtype in (torch.bfloat16, torch.float16)
                        for v in out_val
                    ):
                        failed_tensorify_ops.add(str(node.target))
                        continue

                    # `_foreach_add.List` takes one scalar tensor per list entry.
                    if replacement_op is torch.ops.aten._foreach_add.List:
                        args[1] = [args[1]] * len(args[0])

                    # Eager CUDA `_foreach_div.Scalar` multiplies by the fp64
                    # reciprocal (`scalar_reciprocal`); CPU and slow-path backends
                    # (MPS/MTIA) divide via `_foreach_div.Tensor`.
                    if use_foreach_div_reciprocal:
                        args[1] = torch.ops.aten.reciprocal.default(args[1])
                        target_scalar_dtype = (
                            corresponding_real_dtype(compute_dtype)
                            if compute_dtype.is_complex
                            else compute_dtype
                        )
                        if target_scalar_dtype != torch.float64:
                            args[1] = torch.ops.prims.convert_element_type.default(
                                args[1], target_scalar_dtype
                            )
                        replacement_op = torch.ops.aten._foreach_mul.Tensor

                lerp_proxy: MetaProxy | None = None
                if (
                    transform
                    and node.target is torch.ops.aten.lerp.Scalar
                    and len(args) == 3
                ):
                    if not compute_dtype.is_floating_point:
                        # Bail out on complex32 (compute_dtype=complex64 != out_dtype);
                        # complex64/128 fall through to aten.lerp.Tensor fallback.
                        if compute_dtype != out_dtype:
                            failed_tensorify_ops.add(str(node.target))
                            continue
                    else:
                        lerp_proxy = _lower_lerp_scalar(args, compute_dtype)

                kwargs = dict(node.kwargs)
                if (
                    replacement_op in _ALPHA_KWARG_OPS
                    and compute_dtype.is_floating_point
                    and len(args) == 2
                    and isinstance(alpha_node := kwargs.get("alpha"), fx.Node)
                    and "val" in alpha_node.meta
                    and isinstance(alpha_node.meta["val"], torch.SymFloat)
                ):
                    try:
                        alpha_proxy = _tensorify_symfloat(
                            alpha_node, compute_dtype, out_device, local_symbols
                        )
                    except NotImplementedError:
                        failed_tensorify_ops.add(str(node.target))
                        continue

                    transform = True
                    kwargs.pop("alpha")
                    replacement_op, args = _lower_alpha_kwarg(
                        replacement_op, args, alpha_proxy, compute_dtype
                    )
                elif (
                    (inner_op := _VALUE_KWARG_OPS.get(replacement_op)) is not None
                    and compute_dtype.is_floating_point
                    and len(args) == 3
                    and isinstance(val_node := kwargs.get("value"), fx.Node)
                    and "val" in val_node.meta
                    and isinstance(val_node.meta["val"], torch.SymFloat)
                ):
                    try:
                        val_proxy = _tensorify_symfloat(
                            val_node, compute_dtype, out_device, local_symbols
                        )
                    except NotImplementedError:
                        failed_tensorify_ops.add(str(node.target))
                        continue

                    transform = True
                    kwargs.pop("value")
                    replacement_op, args = _lower_value_kwarg(
                        inner_op, args, val_proxy, compute_dtype
                    )

                # MetaProxy.__torch_function__ only unwraps positional args; bail out
                # if an unhandled fx.Node remains in kwargs (e.g. SymInt `alpha=x.shape[0]`).
                if any(isinstance(kwarg_val, fx.Node) for kwarg_val in kwargs.values()):
                    if transform or any(
                        isinstance(kwarg_val, fx.Node)
                        and isinstance(kwarg_val.meta.get("val"), torch.SymFloat)
                        for kwarg_val in kwargs.values()
                    ):
                        failed_tensorify_ops.add(str(node.target))
                    continue

                if transform:
                    tensorified_symbols.update(local_symbols)
                    # Preserve keyword-only args (e.g. constant `alpha`) which
                    # live in node.kwargs; the loop above only rebuilds
                    # positional args, so without this they are dropped.
                    replacement_proxy = (
                        lerp_proxy
                        if lerp_proxy is not None
                        else replacement_op(*args, **kwargs)
                    )

                    # Foreach outputs need no cast: `scalar_keeps_out_dtypes`
                    # checked that each entry keeps its dtype.
                    if (
                        not is_inplace_method
                        and not is_foreach
                        and replacement_proxy.node.meta["val"].dtype != out_dtype
                    ):
                        replacement_proxy = (
                            torch.ops.prims.convert_element_type.default(
                                replacement_proxy,
                                out_dtype,
                            )
                        )

                    node.replace_all_uses_with(replacement_proxy.node)

                    graph.erase_node(node)

                    metrics_context = get_metrics_context()
                    if metrics_context.in_progress():
                        metrics_context.set(
                            "tensorify_float_success", True, overwrite=True
                        )
            else:
                for a in (*node.args, *node.kwargs.values()):
                    if (
                        isinstance(a, fx.Node)
                        and "val" in a.meta
                        and isinstance(a.meta["val"], torch.SymFloat)
                    ):
                        failed_tensorify_ops.add(str(node.target))

                        log.info("Failed to tensorify %s", node.target)

    # Now do one more pass that specializes all symfloats we didn't manage
    # to tensorify away.
    for node in reversed(graph.nodes):
        if node.op == "output" or node.op == "placeholder":
            continue

        with graph.inserting_before(node):
            if len(node.users) == 0 and not node.is_impure():
                graph.erase_node(node)
                continue

            if isinstance(
                (val := node.meta.get("val")),
                (torch.SymFloat, torch.SymInt, torch.SymBool),
            ):
                if has_free_symbols(val.node.expr) and all(
                    symbol_is_type(s, SymT.FLOAT) for s in val.node.expr.free_symbols
                ):
                    # This node has a live use we could not tensorify, so its
                    # symfloats must be specialized by restarting analysis and
                    # letting Dynamo bake the values into its output graph,
                    # even if other uses of the same symbol were tensorified.
                    # Specializing only here, by burning the hint into this
                    # joint graph with a local ShapeEnv guard, is unsound with
                    # caching: AOTAutogradCache keys on the graph, which is
                    # identical for any value of the float, and prunes guards
                    # on symbols that are not placeholder symints, so the
                    # cached artifact would be silently reused for other
                    # values of the float (#194976).
                    for s in val.node.expr.free_symbols:
                        name = str(s)
                        if not TensorifyState.should_specialize(name):
                            TensorifyState.specialize(name)
                            should_restart = True

                    node.replace_all_uses_with(guard_scalar(val))
                    graph.erase_node(node)

    # Sometimes by the time we get to tensorify, there have already been
    # specializations, eg. in python_arg_parser.h. In these cases,
    # placeholder nodes no longer have a reference to their original
    # symfloat and thus we need to deduce specializations have happened
    # via shape_env.replacements. NB: there's an important invariant here
    # that symfloats keep consistent names across restarts.
    for k, v in shape_env.backed_var_to_val.items():
        if symbol_is_type(k, SymT.FLOAT) and isinstance(v, sympy.core.numbers.Float):
            name = str(k)
            if (
                not TensorifyState.should_specialize(name)
                and k not in tensorified_symbols
            ):
                TensorifyState.specialize(name)
                should_restart = True

    if should_restart:
        # Sledgehammer time. Restart dynamo analysis, keeping track of which input sources
        # are no longer needed and should be specialized. Restarting analysis is necessary
        # because we need to instruct Dynamo to NOT make these as inputs.
        metrics_context = get_metrics_context()
        if metrics_context.in_progress():
            metrics_context.set(
                "tensorify_float_failure", failed_tensorify_ops, overwrite=True
            )
            metrics_context.set("tensorify_float_success", True, overwrite=True)
        raise TensorifyScalarRestartAnalysis

    graph_code_log.debug(
        "%s", lazy_format_graph_code("tensorify_python_scalars", gm, colored=True)
    )
