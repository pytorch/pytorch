"""The steps of ShapeEnv.produce_guards_verbose and the state that they share."""

from __future__ import annotations

import collections
import functools
from typing import Any, TYPE_CHECKING, TypeGuard

import sympy

import torch
from torch import SymFloat, SymInt
from torch._custom_class_base import CustomClassBase
from torch._dynamo.source import TensorProperty, TensorPropertySource
from torch._guards import Source
from torch._logging import LazyString
from torch._subclasses.meta_utils import is_sparse_any
from torch.fx.experimental._shape_guard_printers import (
    _ShapeGuardCppPrinter,
    ShapeGuardPythonPrinter,
)
from torch.fx.experimental.recording import FakeTensorMeta
from torch.fx.experimental.symbolic_shapes import (
    ConstraintViolationError,
    is_symbolic,
    log,
    RelaxedUnspecConstraint,
    StrictMinMaxConstraint,
    SubclassSymbolicContext,
)
from torch.utils._python_dispatch import is_traceable_wrapper_subclass
from torch.utils._sympy.singleton_int import SingletonInt


if TYPE_CHECKING:
    from collections import defaultdict
    from collections.abc import Callable, Sequence

    from torch._subclasses.fake_tensor import FakeTensor
    from torch.fx.experimental._shape_guard_printers import _ShapeGuardPrinter
    from torch.fx.experimental.symbolic_shapes import (
        Constraint,
        DimConstraint,
        EqualityConstraint,
        ShapeEnv,
        SymbolicContext,
    )
    from torch.types import FloatLikeType, IntLikeType


Tensorlike = (torch.Tensor, FakeTensorMeta)


def _is_dim(src: object) -> TypeGuard[TensorPropertySource]:
    return isinstance(src, TensorPropertySource) and src.prop is TensorProperty.SIZE


class _GuardProducer:
    """What one call of ShapeEnv.produce_guards_verbose collects about its inputs."""

    def __init__(
        self,
        shape_env: ShapeEnv,
        source_ref: Callable[[Source], str],
        langs: tuple[str, ...],
    ) -> None:
        self.shape_env = shape_env
        # Actual codegen must be delayed as we don't necessarily know what
        # the symbol mapping is
        self.input_guards: list[tuple[Source, sympy.Expr]] = []

        self.symbol_to_source: dict[sympy.Symbol, list[Source]] = (
            collections.defaultdict(list)
        )
        self.symbol_to_constraints: defaultdict[sympy.Symbol, set[Constraint]] = (
            collections.defaultdict(set)
        )
        self.constraint_violations: list[tuple[bool, str, Callable[[], str]]] = []

        self.printers: list[_ShapeGuardPrinter] = []
        self.py_printer = ShapeGuardPythonPrinter(
            self.symbol_to_source, source_ref, shape_env.var_to_sources
        )
        for lang in langs:
            if lang in ["python", "verbose_python"]:
                self.printers.append(self.py_printer)
            elif lang == "cpp":
                self.printers.append(
                    _ShapeGuardCppPrinter(
                        self.symbol_to_source, source_ref, shape_env.var_to_sources
                    )
                )
            else:
                raise NotImplementedError(f"Unknown lang: {lang}")

    def record_constraint_violation(
        self,
        warn_only: bool,
        debug_name: str,
        msg: str,
        hint: Callable[[], str] | None = None,
    ) -> None:
        self.constraint_violations.append(
            (warn_only, debug_name, lambda: f"{msg}{hint()}" if hint else msg)
        )

    def check_equalities_inputs(
        self,
        placeholders: Sequence[FakeTensor],
        sources: Sequence[Source],
        equalities_inputs: EqualityConstraint,
    ) -> None:
        shape_env = self.shape_env
        source_index = {}
        for i, src in enumerate(sources):
            source_index[src.name] = i

        def get_expression(tensor_dim_src: Source) -> sympy.Expr:
            fake = placeholders[source_index[tensor_dim_src.base.name]]  # type: ignore[attr-defined]
            if tensor_dim_src.idx is None:  # type: ignore[attr-defined]
                raise AssertionError("tensor_dim_src.idx must not be None")
            symint = fake.shape[tensor_dim_src.idx]  # type: ignore[attr-defined]
            if isinstance(symint, torch.SymInt):
                return symint.node.expr
            else:
                if type(symint) is not int:
                    raise AssertionError(f"Expected int, got {type(symint)}")
                return sympy.Integer(symint)

        for src1, src2 in equalities_inputs.source_pairs:
            expr1, expr2 = get_expression(src1), get_expression(src2)  # type: ignore[]
            # Check whether given input shape values satisfy a specified equation s = s'.
            # - Raise when the equation was violated by the given input shape values.
            # - Otherwise issue a guard to constrain them.
            concrete_val = shape_env.evaluate_expr(sympy.Eq(expr1, expr2))
            if not concrete_val:
                raise ConstraintViolationError(
                    f"{src1.name} = {expr1 if isinstance(expr1, int) else expr1.xreplace(shape_env.backed_var_to_val)}"
                    " is not equal to "
                    f"{src2.name} = {expr2 if isinstance(expr2, int) else expr2.xreplace(shape_env.backed_var_to_val)}"
                )

        for srcEq, root, fn in equalities_inputs.derived_equalities:
            expr1 = get_expression(srcEq)
            # recall that root is either a phantom symbol or an input source
            if isinstance(root, sympy.Symbol):
                expr2, debug_name = root, shape_env.var_to_sources[root][0].name
            elif isinstance(root, sympy.Integer):
                expr2, debug_name = root, str(root)
            else:
                expr2, debug_name = get_expression(root), shape_env._debug_name(root)
            expr2_ = fn(expr2)
            # Check whether given input shape values satisfy a specified equation s = fn(s').
            # - Raise when the equation was violated by the given input shape values.
            # - Otherwise issue a guard to constrain them.
            concrete_val = shape_env.evaluate_expr(sympy.Eq(expr1, expr2_))
            if not concrete_val:
                raise ConstraintViolationError(
                    f"Expected input {srcEq.name} to be equal to "
                    f"{fn(sympy.Symbol(debug_name))}, "
                    f"where {debug_name} = {expr2.xreplace(shape_env.backed_var_to_val)}, "
                    f"but got {expr1.xreplace(shape_env.backed_var_to_val)}"
                )

        for phantom_symbol in equalities_inputs.phantom_symbols:
            if isinstance(phantom_symbol, sympy.Symbol):
                # we created additional phantom symbols that are not input shape dimensions
                self.symbol_to_source[phantom_symbol].extend(
                    shape_env.var_to_sources[phantom_symbol]
                )

    # How do we know what the value of s0 is?  Fresh variables can only be
    # bound by inputs, so there MUST be some other input which binds the
    # variable.  If there is no such input, this is an error in our
    # system.  We record where all symbols come from, to help you diagnose
    # why those symbols didn't occur.
    #
    # In fact, generally speaking it is only possible for the "outermost"
    # user of a ShapeEnv to evaluate the guards, because some inputs may
    # not be available to inner levels.  For example, Dynamo can guard on
    # tensors that never actually become graph arguments (they are
    # pruned).  In this case, only Dynamo knows about these arguments.
    def track_symint(
        self, source: Source, val: IntLikeType, constraint: DimConstraint = None
    ) -> None:
        shape_env = self.shape_env
        py_printer = self.py_printer
        log.debug(
            "track_symint %s %s %s",
            LazyString(lambda: source.name),
            val,
            constraint,
        )
        if isinstance(val, SymInt) and not is_symbolic(val):
            raise AssertionError("val must be symbolic if it is a SymInt")

        if isinstance(val, SymInt) and (i := val.node.maybe_as_int()) is not None:
            val = i

        if isinstance(val, SymInt):
            s = val.node.expr
            if isinstance(s, sympy.Symbol):
                self.symbol_to_source[s].append(source)
                if constraint is not None and not isinstance(
                    constraint, RelaxedUnspecConstraint
                ):
                    self.symbol_to_constraints[s].add(constraint)
            else:
                constraint_violated = False
                if isinstance(constraint, StrictMinMaxConstraint):
                    # try inferring the ranges of the expr s
                    sym_vrs = {
                        x: shape_env.var_to_range.get(x, None) for x in s.free_symbols
                    }
                    if any(vr is None for vr in sym_vrs.values()):
                        # some of the free symbols in s don't have ranges
                        constraint_violated = True
                elif isinstance(constraint, RelaxedUnspecConstraint):
                    if s.is_number:
                        i = int(s)
                        # Don't complain about 0/1 specialization, we
                        # expect to have to compile in this case anyway
                        if i not in (0, 1):
                            constraint_violated = True
                if constraint_violated:
                    if constraint is None:
                        raise AssertionError("constraint must not be None")

                    def hint(s: sympy.Expr) -> str:
                        sexpr = py_printer.doprint(s)
                        return f"{sexpr}."

                    var_with_range = shape_env._render_range_for_constraint_violation(
                        source, constraint
                    )
                    msg = (
                        f"Not all values of {var_with_range} are valid because "
                        f"{shape_env._debug_name(source)} was inferred to be equal to "
                    )
                    self.record_constraint_violation(
                        constraint.warn_only,
                        shape_env._debug_name(source),
                        msg,
                        hint=functools.partial(hint, s),
                    )

            self.input_guards.append((source, s))
        else:
            s = sympy.Integer(val)
            self.input_guards.append((source, s))
            constraint_violated = False
            if isinstance(constraint, StrictMinMaxConstraint):
                if not (
                    s == constraint.vr.lower == constraint.vr.upper
                ):  # allow static constraints
                    constraint_violated = True
            elif isinstance(constraint, RelaxedUnspecConstraint):
                # Don't complain about 0/1 specialization, we
                # expect to have to compile in this case anyway
                if val not in (0, 1):
                    constraint_violated = True
            if constraint_violated:
                if constraint is None:
                    raise AssertionError("constraint must not be None")
                var_with_range = shape_env._render_range_for_constraint_violation(
                    source, constraint
                )
                user_stack = shape_env.specialization_stacks.get(source, None)
                msg = (
                    f"You marked {shape_env._debug_name(source)} as dynamic but your code "
                    f"specialized it to be a constant ({val}). If you're using mark_dynamic, "
                    f"either remove it or use maybe_mark_dynamic. If you're using Dim.DYNAMIC, "
                    f"replace it with either Dim.STATIC or Dim.AUTO."
                    + (
                        "\n\nUser stack:\n" + "".join(user_stack.format())
                        if user_stack
                        else ""
                    )
                )
                self.record_constraint_violation(
                    constraint.warn_only, shape_env._debug_name(source), msg
                )

    def track_singletonint_source(self, source: Source, val: IntLikeType) -> None:
        if isinstance(val, SymInt) and is_symbolic(val):
            s = val.node.expr
            if isinstance(s, sympy.Symbol) and isinstance(
                self.shape_env.backed_var_to_val.get(s), SingletonInt
            ):
                self.symbol_to_source[s].append(source)

    def track_symfloat(self, source: Source, val: FloatLikeType) -> None:
        log.debug("track_symfloat %s %s", LazyString(lambda: source.name), val)
        if isinstance(val, SymFloat) and not is_symbolic(val):
            raise AssertionError("val must be symbolic if it is a SymFloat")

        if isinstance(val, SymFloat) and (f := val.node.maybe_as_float()) is not None:
            val = f

        if isinstance(val, SymFloat):
            s = val.node.expr
            if isinstance(s, sympy.Symbol):
                self.symbol_to_source[s].append(source)
            self.input_guards.append((source, s))
        else:
            s = sympy.Float(val)
            self.input_guards.append((source, s))

    def track_inputs(
        self,
        placeholders: Sequence[FakeTensor],
        sources: Sequence[Source],
        input_contexts: list[SymbolicContext] | None,
    ) -> None:
        # pyrefly: ignore [bad-argument-type, no-matching-overload]
        for t, source, context in zip(placeholders, sources, input_contexts):
            if isinstance(source, str):
                from torch._dynamo.source import LocalSource

                source = LocalSource(source)
            if not isinstance(source, Source):
                raise AssertionError(f"Expected Source, got {type(source)}")
            if t is None:
                continue
            if isinstance(t, (SymInt, int)):
                constraint = (
                    None if context is None else getattr(context, "constraint", None)
                )
                self.track_symint(source, t, constraint)
                continue
            elif isinstance(t, (SymFloat, float)):
                self.track_symfloat(source, t)
                continue
            if not isinstance(t, Tensorlike):
                raise AssertionError(f"Expected Tensorlike, got {type(t)}")
            if is_traceable_wrapper_subclass(t):
                from torch._dynamo.source import AttrSource

                if not isinstance(context, SubclassSymbolicContext):
                    raise AssertionError(
                        f"Expected SubclassSymbolicContext, got {type(context)}"
                    )

                # For most subclasses, we need to track symints on BOTH the
                # outer and inner tensors.  Some wrapper subclasses expose an
                # outer size/stride that is fully derived from inner tensors
                # and metadata; for those, the outer guards are redundant and
                # can be costly to evaluate on small compiled graphs.
                # TODO: type this better
                sources_tensors_constraints: list[tuple[Source, Any, Any, Any]] = []
                if context.track_outer_size_stride:
                    sources_tensors_constraints.append(
                        (
                            source,
                            t,
                            context.constraint_sizes,
                            context.constraint_strides,
                        )
                    )
                else:
                    for i, ss in enumerate(t.size()):
                        self.track_singletonint_source(
                            TensorPropertySource(source, TensorProperty.SIZE, i), ss
                        )
                    for i, ss in enumerate(t.stride()):
                        self.track_singletonint_source(
                            TensorPropertySource(source, TensorProperty.STRIDE, i), ss
                        )
                attrs, _ = t.__tensor_flatten__()
                for attr in attrs:
                    match getattr(t, attr):
                        case torch.Tensor() as inner_t:
                            inner_context = context.inner_contexts[attr]
                            sources_tensors_constraints.append(
                                (
                                    AttrSource(source, attr),
                                    inner_t,
                                    inner_context.constraint_sizes,  # type: ignore[attr-defined]
                                    inner_context.constraint_strides,  # type: ignore[attr-defined]
                                )
                            )
                        case CustomClassBase():
                            pass
                        case unexpected:
                            raise AssertionError(
                                f"expected Tensor or CustomClassBase, got {type(unexpected)}"
                            )
            else:
                sources_tensors_constraints = [
                    (source, t, context.constraint_sizes, context.constraint_strides)  # type: ignore[attr-defined]
                ]

            for (
                src,
                curr_t,
                constraint_size,
                constraint_stride,
            ) in sources_tensors_constraints:
                if is_sparse_any(curr_t):
                    for i, ss in enumerate(curr_t.size()):
                        property_source = TensorPropertySource(
                            src, TensorProperty.SIZE, i
                        )
                        self.track_symint(property_source, ss, constraint_size[i])
                else:
                    for i, ss in enumerate(curr_t.size()):
                        property_source = TensorPropertySource(
                            src, TensorProperty.SIZE, i
                        )
                        self.track_symint(property_source, ss, constraint_size[i])

                    for i, ss in enumerate(curr_t.stride()):
                        property_source = TensorPropertySource(
                            src, TensorProperty.STRIDE, i
                        )
                        self.track_symint(property_source, ss, constraint_stride[i])
                    self.track_symint(
                        TensorPropertySource(src, TensorProperty.STORAGE_OFFSET),
                        curr_t.storage_offset(),
                    )
