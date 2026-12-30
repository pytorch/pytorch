"""The steps of ShapeEnv.produce_guards_verbose and the state that they share."""

from __future__ import annotations

import collections
import functools
import logging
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
    _CppShapeGuardsHelper,
    _ShapeGuardsHelper,
    ConstraintViolationError,
    is_symbolic,
    log,
    RelaxedUnspecConstraint,
    StrictMinMaxConstraint,
    SubclassSymbolicContext,
)
from torch.utils._python_dispatch import is_traceable_wrapper_subclass
from torch.utils._sympy.numbers import int_oo
from torch.utils._sympy.singleton_int import SingletonInt
from torch.utils._sympy.symbol import symbol_is_type, SymT


if TYPE_CHECKING:
    from collections import defaultdict
    from collections.abc import Callable, Sequence

    from torch._guards import ShapeGuard
    from torch._subclasses.fake_tensor import FakeTensor
    from torch.fx.experimental._shape_guard_printers import _ShapeGuardPrinter
    from torch.fx.experimental.symbolic_shapes import (
        Constraint,
        DimConstraint,
        DimConstraints,
        EqualityConstraint,
        ShapeEnv,
        SymbolicContext,
    )
    from torch.types import FloatLikeType, IntLikeType


Tensorlike = (torch.Tensor, FakeTensorMeta)


def _is_dim(src: object) -> TypeGuard[TensorPropertySource]:
    return isinstance(src, TensorPropertySource) and src.prop is TensorProperty.SIZE


class _GuardProducer:
    """The state of one ShapeEnv.produce_guards_verbose call: which sources bind each
    symbol, the constraints on the symbols, and the guards printed so far."""

    def __init__(
        self,
        shape_env: ShapeEnv,
        source_ref: Callable[[Source], str],
        langs: tuple[str, ...],
    ) -> None:
        self.shape_env = shape_env
        self.source_ref = source_ref
        self.langs = langs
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
        self.all_exprs: list[list[str]] = [[] for _ in langs]
        self.issued: set[sympy.Basic] = set()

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

    def emit_input_guards(
        self,
        dim_constraints: DimConstraints,
        ignore_static: bool,
        equalities_inputs: EqualityConstraint | None,
    ) -> None:
        # 1. Every input must equal the final simplified symbolic expression
        #    stored on the placeholder.  Given a placeholder (s0*2, s1),
        #    if we have an input (2, 3), we must show s0*2 == 2 and s1 == 3.
        #    This does a lot of work: it covers duck sizing and equality guards.
        shape_env = self.shape_env
        for source, expr in self.input_guards:
            srcname = source.name
            if shape_env._translation_validation_enabled:
                # Ignore sources that were not turned into SymInts.
                if srcname in shape_env.source_to_symbol:
                    shape_env._add_target_expr(
                        sympy.Eq(shape_env.source_to_symbol[srcname], expr)
                    )

            # Small optimization
            if (
                isinstance(expr, sympy.Symbol)
                and self.symbol_to_source.get(expr)
                and source == self.symbol_to_source[expr][0]
            ):
                continue

            # This logic excludes static values found on tensors from guarding, because
            # dynamo's check_tensor_fn does that (see guards.cpp).
            # However, for non tensor sources, we still need to guard here.
            if ignore_static and isinstance(source, TensorPropertySource):
                if expr.is_number:
                    if shape_env.log.isEnabledFor(logging.DEBUG):
                        shape_env.log.debug(
                            "Skipping guard %s == %s", self.source_ref(source), expr
                        )
                    continue

            if _is_dim(source):
                dim_constraints.add_equality(source, expr)

            for exprs, printer, lang in zip(self.all_exprs, self.printers, self.langs):
                res = f"{printer.print_source(source)} == {printer.doprint(expr)}"

                if lang == "verbose_python":
                    if (s0 := shape_env.source_to_var.get(srcname)) is not None:
                        if source != shape_env.var_to_sources[s0][0]:
                            res = (
                                f"{res}  # duck sizing added this equality because these "
                                f"variables had the same size {shape_env.backed_var_to_val[s0]} "
                                "(to avoid this specialization, set torch.fx.experimental._config.use_duck_shape = False)"
                            )
                        elif (sloc := shape_env.replacements_slocs.get(s0)) is not None:
                            res = f"{res}  # {sloc}"
                        else:
                            res = f"{res}  # (unknown var {s0}, please file a bug)"
                    else:
                        res = f"{res}  # (unknown source {srcname}, please file a bug)"
                exprs.append(res)

            if (
                isinstance(source, TensorPropertySource)
                and source.prop is TensorProperty.SIZE
                and equalities_inputs
                and len(expr.free_symbols) == 1
            ):
                symbol = next(iter(expr.free_symbols))
                if (
                    isinstance(expr, sympy.Symbol)
                    and expr in self.symbol_to_constraints
                    and not equalities_inputs.is_equal(
                        source, self.symbol_to_source[expr][0]
                    )
                ):
                    msg = (
                        f"The values of {shape_env._debug_name(source)} = {source.name} and "
                        f"{shape_env._debug_name(self.symbol_to_source[expr][0])} = {self.symbol_to_source[expr][0].name} "
                        "must always be equal."
                    )
                    self.record_constraint_violation(
                        equalities_inputs.warn_only, shape_env._debug_name(source), msg
                    )

                if (
                    not isinstance(expr, sympy.Symbol)
                    and symbol in self.symbol_to_constraints
                    and not equalities_inputs.is_derived(
                        source,
                        self.symbol_to_source[symbol][0],
                        lambda x: expr.xreplace({symbol: x}),
                    )
                ):
                    src = self.symbol_to_source[symbol][0]
                    msg = (
                        f"The values of {shape_env._debug_name(source)} = {source.name} must always be related to "
                        f"the values of {shape_env._debug_name(src)} = {src.name} by "
                        f"{shape_env._debug_name(source)} = {expr.xreplace({symbol: sympy.sympify(shape_env._debug_name(src))})}."
                    )
                    self.record_constraint_violation(
                        equalities_inputs.warn_only, shape_env._debug_name(source), msg
                    )

            # NB: Not necessary to report constraint violations here:
            # constraints are guaranteed to be on symbols (we've already
            # caught constants and non-atomic expressions), so we only
            # have relational constraints, but we don't support those
            # at the moment

    def issue_guard(self, dim_constraints: DimConstraints, guard: ShapeGuard) -> None:
        # 2. Every guard must evaluate to True (but remember many guards
        #    like s0 == s1*2 because trivial due to simplification)
        shape_env = self.shape_env
        expr = shape_env.simplify(guard.expr)

        # Avoid re-issuing the same guard.
        if expr in self.issued:
            return

        self.issued.add(expr)

        try:
            is_trivial = False
            if any(
                _is_dim(source)
                for s in expr.free_symbols
                for source in self.symbol_to_source.get(s, ())
            ):
                is_trivial = dim_constraints.add(expr)

            for exprs, printer, lang in zip(self.all_exprs, self.printers, self.langs):
                guard_expr = printer.doprint(expr)
                if lang == "verbose_python":
                    guard_expr = f"{guard_expr}  # {guard.sloc}"
                exprs.append(guard_expr)

            shape_env._add_target_expr(expr)
            # A non-relational constraint on a single sizevar can violate
            # a constraint
            if not is_trivial and len(expr.free_symbols) == 1:
                symbol = next(iter(expr.free_symbols))
                # Subclasses opting out of outer size/stride tracking leave their
                # outer dims out of symbol_to_source; fall back as _print_Symbol does.
                sources = self.symbol_to_source.get(
                    symbol
                ) or shape_env.var_to_sources.get(symbol)
                if not sources:
                    return
                source = sources[0]
                constraints = self.symbol_to_constraints[symbol]
                for c in constraints:
                    if isinstance(c, StrictMinMaxConstraint):
                        var_with_range = (
                            shape_env._render_range_for_constraint_violation(source, c)
                        )
                        msg = (
                            f"Not all values of {var_with_range} "
                            f"satisfy the generated guard {self.py_printer.doprint(expr)}."
                        )
                        self.record_constraint_violation(
                            c.warn_only, shape_env._debug_name(source), msg
                        )
                    elif isinstance(c, RelaxedUnspecConstraint):
                        # This is fine, we allow guards here as long as it
                        # didn't constrain it to one value  (we don't
                        # actually know this; this depends on our
                        # ValueRanges reasoning capability)
                        pass
                    else:
                        raise AssertionError(f"unrecognized constraint {c}")
        except Exception:
            shape_env.log.warning("Failing guard allocated at %s", guard.sloc)
            raise

    def issue_guards(
        self, dim_constraints: DimConstraints, guards: list[ShapeGuard] | None
    ) -> None:
        shape_env = self.shape_env
        # First, issue all guards.
        # This removes all the checks that follow from bounds
        # We could simply emit those and also the bounds 2 <= size when necessary
        for guard in guards if guards is not None else shape_env.guards:
            if shape_env._maybe_evaluate_static(guard.expr, axioms=()) is not None:
                continue

            self.issue_guard(dim_constraints, guard)

    def add_runtime_asserts_to_dim_constraints(
        self, dim_constraints: DimConstraints
    ) -> None:
        shape_env = self.shape_env
        # Because there are guards that export's constraint solver can suggest good fixes for, that we may have
        # deferred as runtime asserts, and that produce_guards() alone won't do anything with (e.g. divisiblity guards),
        # we want to send runtime asserts to export's constraint solver too. These will still stay in the graph as asserts,
        # but export's constraint solver can decide whether to do anything with them (i.e. raise an error and provide
        # suggested fixes, or decide it's out of scope and leave as a runtime assert in the graph).
        for ra in shape_env.deferred_runtime_asserts.get(None, []):
            if shape_env._maybe_evaluate_static(ra.expr, axioms=()) is not None:
                continue
            expr = shape_env.simplify(ra.expr)

            dim_constraints.add(expr)

    def emit_value_range_guards(
        self, dim_constraints: DimConstraints, _simplified: bool
    ) -> None:
        shape_env = self.shape_env
        # 3. Every symbol must be within its value range (this handles 0/1
        # specialization too).
        for symbol, sources in self.symbol_to_source.items():
            r = shape_env.var_to_range.get(symbol)
            if r is None:
                continue
            vr_sloc = shape_env.var_to_range_sloc[symbol]

            if not sources:
                raise AssertionError(f"sources must not be empty for symbol {symbol}")
            bounds: list[sympy.Basic] = []
            rf = self.source_ref(sources[0])
            verbose_expr = ""
            if r.lower not in (-sympy.oo, -int_oo):
                if any(_is_dim(source) for source in sources):
                    dim_constraints.add(sympy.Ge(symbol, r.lower))
                # Only print lower bound in simplified mode if it is not the
                # default
                if not _simplified or r.lower != shape_env._default_value_range().lower:
                    bounds.append(sympy.Le(r.lower, symbol, evaluate=False))
                verbose_expr = f"{r.lower} <= {rf}  # {vr_sloc.lower}"
            if r.upper not in (sympy.oo, int_oo):
                if any(_is_dim(source) for source in sources):
                    dim_constraints.add(sympy.Le(symbol, r.upper))
                # nontrivial upper bound is always interesting
                bounds.append(sympy.Le(symbol, r.upper, evaluate=False))
                if verbose_expr:
                    verbose_expr = f"{r.lower} <= {rf} <= {r.upper}  # {vr_sloc.lower} and {vr_sloc.upper}"
                else:
                    verbose_expr = f"{rf} <= {r.upper}  # {vr_sloc.upper}"
            if bounds:
                bound = sympy.And(*bounds, evaluate=False)

                for exprs, printer, lang in zip(
                    self.all_exprs, self.printers, self.langs
                ):
                    if lang == "verbose_python":
                        exprs.append(verbose_expr)
                    else:
                        exprs.append(printer.doprint(bound))
                # NB: verbose_exprs are done above

                # Check constraints
                constraints = self.symbol_to_constraints[symbol]
                for c in constraints:
                    if isinstance(c, StrictMinMaxConstraint):
                        # TODO: With int_oo, I think this condition is a noop
                        # now
                        if not (c.vr & shape_env._default_value_range()).issubset(r):
                            source = sources[0]

                            expr = sympy.And(
                                sympy.Le(r.lower, symbol), sympy.Le(symbol, r.upper)
                            )
                            guard_expr = self.py_printer.doprint(expr)
                            var_with_range = (
                                shape_env._render_range_for_constraint_violation(
                                    source, c
                                )
                            )
                            msg = f"Not all values of {var_with_range} satisfy the generated guard {guard_expr}"
                            self.record_constraint_violation(
                                c.warn_only,
                                shape_env._debug_name(source),
                                msg,
                            )
            # We NaN specialize, which means similar to 0/1 specialization we
            # should assume that the float is NOT nan.  This is load bearing
            # if you have something like an equality guard, nan will play
            # merry hell with the reasoning.
            if symbol_is_type(symbol, SymT.FLOAT):
                res = f"not math.isnan({self.py_printer.print_source(sources[0])})"
                for exprs, printer, lang in zip(
                    self.all_exprs, self.printers, self.langs
                ):
                    if lang == "verbose_python":
                        exprs.append(
                            f"{res}  # implicit guard for float input due to NaN specialization in the framework"
                        )
                    elif lang == "python":
                        exprs.append(res)
                    elif lang == "cpp":
                        exprs.append(f"~std::isnan({printer.print_source(sources[0])})")
                    else:
                        raise NotImplementedError(f"Unimplemented for lang: {lang}")

    def emit_exclusion_guard(self) -> None:
        shape_env = self.shape_env
        # Exclusion guard for stable graph selection with automatic dynamic.
        #
        # When automatic_dynamic promotes a static dim to dynamic, the new
        # (more general) graph is inserted *before* the old (specialized) graph
        # in the guard cache.  Without an exclusion guard, inputs that exactly
        # match the old graph's static sizes would be captured by the new
        # dynamic graph instead, violating the invariant "once an input is
        # served by graph X it is always served by graph X". This condition
        # is true iff there is no branching on dynamic shapes.
        #
        # Soundness argument (cache-flip / LIFO order):
        #   Graph_new sits before Graph_old in the cache.  Graph_old accepts
        #   only inputs whose sizes match its static constraints exactly.
        #   Graph_new must therefore reject exactly that set of inputs so they
        #   fall through to Graph_old.  The excluded values are the static
        #   sizes from Graph_old, so the guard
        #       Or(Ne(s0, v0), Ne(s1, v1), ...)
        #   passes iff at least one dim differs from the old sizes — i.e. the
        #   input does NOT fully match Graph_old.  Conversely, when every dim
        #   matches the old sizes the guard fails and the input falls through
        #   to Graph_old, which is guaranteed to accept it.
        #
        # Theorem: For graphs G0, ..., Gn compiled via progressive dynamism
        # (one dim per step), each input is accepted by at most one graph.
        #
        #   Setup: G0 is all-static with shape S. Gk is created by making
        #   dim d_k dynamic, with exclusion guard d_k != S[d_k].
        #
        #   Proof by induction on n:
        #
        #   Base case (n=0): Only G0, all-static. Trivially unique.
        #
        #   Inductive step: Assume the property holds for G0, ..., G_{n-1}.
        #   We add Gn with newly-dynamic dim d_n and exclusion d_n != S[d_n].
        #
        #   For any input X that passes Gn's shape guards, exactly one of:
        #
        #   Case A — exclusion passes (X[d_n] != S[d_n]):
        #     Dim d_n is static in all G0, ..., G_{n-1} with value S[d_n],
        #     so X fails all prior graphs on that dim. Only Gn accepts X.
        #
        #   Case B — exclusion rejects (X[d_n] == S[d_n]):
        #     X matches Gn's shape guards on all other dims, and matches
        #     the static value for d_n. So X satisfies G_{n-1}'s shape
        #     guards. By the inductive hypothesis, exactly one of
        #     G0, ..., G_{n-1} accepts X. Gn rejects X.
        #
        #   Corollary: Evaluation order does not affect correctness.
        #
        # All exclusion pairs across all tensors and scalars are flattened
        # into a single list — each pair is just (symbol, excluded_int),
        # and the multi-tensor case is the same logic as multi-dim within
        # one tensor.  The combined Or rejects only when ALL pairs match
        # simultaneously, which is the exact condition for Graph_old to
        # accept.  If the current concrete values already match every
        # excluded value the guard is skipped (it would fail on creation).
        import torch._dynamo.config as dynamo_config

        if (
            dynamo_config.automatic_dynamic_exclusion_guard
            and not dynamo_config.enable_compiler_collectives
            and shape_env.exclusion_constraints
        ):
            all_pairs = [
                (sym, val)
                for sym, val in shape_env.exclusion_constraints
                if self.symbol_to_source.get(sym)
            ]
            if all_pairs and not all(
                shape_env.backed_var_to_val.get(sym) == val for sym, val in all_pairs
            ):
                if len(all_pairs) == 1:
                    excl_expr = sympy.Ne(
                        all_pairs[0][0], all_pairs[0][1], evaluate=False
                    )
                else:
                    excl_expr = sympy.Or(
                        *[sympy.Ne(sym, val, evaluate=False) for sym, val in all_pairs]
                    )
                for exprs, printer, lang in zip(
                    self.all_exprs, self.printers, self.langs
                ):
                    guard_expr = printer.doprint(excl_expr)
                    if lang == "verbose_python":
                        guard_expr = (
                            f"{guard_expr}  # exclusion guard for automatic dynamic"
                        )
                    exprs.append(guard_expr)

    def raise_constraint_violations(self) -> None:
        if self.constraint_violations:
            warn_msgs: list[str] = []
            error_msgs: list[str] = []
            debug_names = set()
            for warn_only, debug_name, msg_cb in self.constraint_violations:
                if warn_only:
                    str_msg = f"  {len(warn_msgs) + 1}. {msg_cb()}"
                    warn_msgs.append(str_msg)
                else:
                    str_msg = f"  - {msg_cb()}"
                    error_msgs.append(str_msg)
                    # pyrefly: ignore [bad-argument-type]
                    debug_names.add(debug_name)
            if len(error_msgs) > 0:
                debug_names_str = ", ".join(sorted(debug_names))
                err = "\n".join(error_msgs)
                raise ConstraintViolationError(
                    f"Constraints violated ({debug_names_str})! "
                    'For more information, run with TORCH_LOGS="+dynamic".\n'
                    f"{err}"
                )
            elif len(warn_msgs) > 0:
                log.debug("%s Warning only constraints violated", len(warn_msgs))

    def helpers(self) -> list[_ShapeGuardsHelper]:
        helpers: list[_ShapeGuardsHelper] = []
        for exprs, printer, lang in zip(self.all_exprs, self.printers, self.langs):
            if lang == "cpp":
                if not isinstance(printer, _ShapeGuardCppPrinter):
                    raise AssertionError(
                        f"Expected _ShapeGuardCppPrinter, got {type(printer)}"
                    )
                helpers.append(_CppShapeGuardsHelper(exprs, printer.source_to_symbol))
            else:
                helpers.append(_ShapeGuardsHelper(exprs))
        return helpers
