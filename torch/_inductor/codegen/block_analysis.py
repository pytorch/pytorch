import collections
import dataclasses
import functools
import itertools
from collections.abc import Mapping

import sympy
from sympy import Expr, Symbol

from torch.utils._ordered_set import OrderedSet
from torch.utils._sympy.functions import (
    _is_integer,
    FloorDiv,
    ModularIndexing,
    safe_gcd,
)

from ..utils import sympy_dot, sympy_subs
from ..virtualized import V


@dataclasses.dataclass
class BlockIndex:
    dims: dict[Symbol, list[Expr]]
    strides: dict[Symbol, list[Expr]]
    offset: Expr


@dataclasses.dataclass
class PeriodicAccess:
    periods: dict[Symbol, OrderedSet[Expr]]
    blocked: OrderedSet[Symbol]


@dataclasses.dataclass
class BlockCoordinates:
    ranges: dict[Symbol, Expr]
    axes: dict[Symbol, list[Symbol]]
    units: dict[Symbol, Expr]
    substitutions: dict[Symbol, Expr]

    def rewrite(self, index: Expr) -> Expr:
        """Substitute ND coordinates and simplify using their bounds."""

        def remove_multiples(node: Expr) -> Expr:
            base, divisor, modulus = node.args
            period = divisor * modulus
            # A symbolic multiple can span several expanded terms.
            grouped_base = sympy.collect(sympy.expand(base), list(self.ranges))
            if grouped_base.is_nonnegative is not True:
                return node
            terms = sympy.Add.make_args(grouped_base)
            remaining = [term for term in terms if not _is_integer(term / period)]
            if len(remaining) < len(terms) and all(
                term.is_nonnegative is True for term in remaining
            ):
                return ModularIndexing(sympy.Add(*remaining), divisor, modulus)
            return node

        index = sympy_subs(index, self.substitutions)
        index = index.replace(
            lambda node: isinstance(node, ModularIndexing), remove_multiples
        )
        return V.graph.sizevars.simplify_with_ranges(index, dict(self.ranges))


class BlockPatternMatcher:
    """Decompose block indexing expressions into affine coordinates and a residual.

    Each coordinate produced by a split has two parameters.

    - Period is the step in the original coordinate when the new coordinate
      increases by one.
    - Extent is the number of values the coordinate can take. Its domain is
      the integers in [0, extent).

    Walk the expression tree in postorder to collect candidate periods for
    each original coordinate. Arrange compatible periods into a divisibility
    chain. The ratios of adjacent boundaries give the new coordinate extents.
    Substitute the new coordinates and simplify the index using their bounds.

    For 0 <= x < 32, consider the index expression

        16*(x // 8) + 4*((x % 8) // 2) + x % 2

    Splitting at periods 8 and 2 gives x = 8*q + 2*h + l, with
    (period, extent) pairs (8, 4), (2, 4), and (1, 2).
    The index becomes 16*q + 4*h + l.

    Keep a split only if each new coordinate has a constant integer stride.
    The residual may depend on unsplit coordinates. Strict block matching
    requires the residual to be independent of iteration coordinates.
    """

    _indexing_wild_signed_int = functools.partial(
        sympy.Wild, properties=[lambda x: x.is_integer]
    )
    _indexing_wild_unsigned_int = functools.partial(
        sympy.Wild, properties=[lambda x: x.is_integer and x.is_nonnegative]
    )

    @classmethod
    def get_subexpr_involving_symbol(cls, expr: Expr, symbol: Symbol) -> Expr:
        """
        Given a sympy expression, return the subexpression comprised only of terms
        involving the specified symbol.

        For example, if `expr` is `x * 5 + x ** 2 + y * 2 + 5`, and `symbol` is `x`,
        this returns `x * 5 + x ** 2`.
        """
        expr = cls._preprocess(expr)
        return sympy.S.Zero + sum(
            term for term in sympy.Add.make_args(expr) if symbol in term.free_symbols
        )

    @staticmethod
    def factor_index_expr(expr: sympy.Expr, index_var: Symbol) -> sympy.Expr:
        """
        Given an index expression, factor the expression around
        - FloorDiv(index_var, ...)
        - ModularIndexing(index_var, ...)
        - xindex

        e.g. FloorDiv(index_var, d0)*s0 + FloorDiv(index_var, d0)*s1 ->
        FloorDiv(index_var, d0) * (s0 + s1)
        """
        centres = OrderedSet()
        for sub in sympy.preorder_traversal(expr):
            if isinstance(sub, FloorDiv) and sub.args[0] == index_var:
                centres.add(sub)
            elif isinstance(sub, ModularIndexing) and sub.args[0] == index_var:
                centres.add(sub)
        centres.add(index_var)

        expr_out = expr
        for c in centres:
            expr_out = sympy.collect(expr_out, c)
        return expr_out

    @staticmethod
    def get_slice_numels(dims: list[Expr]) -> list[Expr]:
        """
        Compute the cumulative size of each dimension's slice.
        This proceeds from the last dim up to the second.
        """
        numels = collections.deque([sympy.S.One])
        for dim in dims[:0:-1]:
            numel = dim * numels[0]
            numels.appendleft(numel)
        return [*numels]

    @staticmethod
    def _preprocess(expr: Expr) -> Expr:
        # Remove any Identity nodes, e.g. expand x + (5 * y) to x + 5 * y.
        # Disable mul and multinomial as those expansions affect op trees:
        # e.g. sympy expects to match Mul(a, b), but expansion has simplified
        # to Add(...). Even though they may be algebraically equivalent,
        # sympy `match` performs structural pattern matching
        return expr.expand(mul=False, multinomial=False, identity=True)

    @classmethod
    def match_mod_div_block_expr(
        cls,
        index: Expr,
        ranges: Mapping[Symbol, Expr],
    ) -> BlockIndex | None:
        """Decompose mod/div indexing into affine block coordinates plus a residual.

        Return dimensions and integer strides for each axis in ranges, with
        residual terms on unsplit axes in offset, or None if no valid layout fits.
        Each axis's dimensions multiply to its extent.

        Inputs must not contain precomputed replacements; see
        [Note: Precomputed replacements with BlockPatternMatch].
        """
        replacements = {
            var: sympy.Dummy(integer=True, nonnegative=True) for var in ranges
        }
        ranges = {
            replacements[var]: sympy.sympify(extent) for var, extent in ranges.items()
        }
        index = sympy_subs(cls._preprocess(index), replacements)
        summary = cls._walk_tree_for_split_boundaries(index, ranges)
        match = cls._build_and_validate_block_index(index, ranges, summary)
        if match is None:
            return None
        return BlockIndex(
            {var: match.dims[replacement] for var, replacement in replacements.items()},
            {
                var: match.strides[replacement]
                for var, replacement in replacements.items()
            },
            sympy_subs(
                match.offset, {value: key for key, value in replacements.items()}
            ),
        )

    @classmethod
    def _walk_tree_for_split_boundaries(
        cls, index: Expr, ranges: Mapping[Symbol, Expr]
    ) -> PeriodicAccess:
        """Collect candidate periods for each original iteration coordinate.

        We walk the expression tree in postorder, and merge periods based on
        the following rules:

        - Addition merges periods by coordinate. In x + y, the period sets
          for x and y stay separate. In 2*x + x, any periods from either term
          go into the same set for x. Addition itself introduces no periods.
        - Multiplication preserves existing periods when at most one factor
          depends on the iteration coordinates. Otherwise, it rejects splits
          for every coordinate used by the product.
        - FloorDiv and ModularIndexing can introduce periods when the
          divisor and, where present, the modulus are independent of the
          iteration coordinates. Rewrite the base using the child's bounded
          coordinates and infer periods from its affine coefficients.
        - Unsupported operations reject splits for the iteration coordinates
          they use. That rejection carries through to parent expressions.
        """
        summaries: dict[Expr, PeriodicAccess] = {}
        for node in sympy.postorder_traversal(index):
            if node in summaries:
                continue
            summary = PeriodicAccess({}, OrderedSet())
            for child in node.args:
                summary.blocked.update(summaries[child].blocked)
                for var, periods in summaries[child].periods.items():
                    summary.periods.setdefault(var, OrderedSet()).update(periods)
            iteration_vars = node.free_symbols.intersection(ranges)
            supported = isinstance(
                node, (Symbol, sympy.Add, sympy.Mul, FloorDiv, ModularIndexing)
            )
            if isinstance(node, sympy.Mul):
                supported = (
                    sum(
                        bool(child.free_symbols.intersection(ranges))
                        for child in node.args
                    )
                    <= 1
                )
            if isinstance(node, (FloorDiv, ModularIndexing)):
                supported = not any(
                    arg.free_symbols.intersection(ranges) for arg in node.args[1:]
                )
            if iteration_vars and not supported:
                summary.blocked.update(iteration_vars)
            summary.periods = {
                var: periods
                for var, periods in summary.periods.items()
                if var not in summary.blocked
            }
            if isinstance(node, (FloorDiv, ModularIndexing)) and supported:
                cls._infer_mod_div_boundaries(node, ranges, summary.periods)
                for var in summary.blocked:
                    summary.periods.pop(var, None)
            summaries[node] = summary
        return summaries[index]

    @classmethod
    def _build_and_validate_block_index(
        cls,
        index: Expr,
        ranges: Mapping[Symbol, Expr],
        summary: PeriodicAccess,
    ) -> BlockIndex | None:
        """Validate the merged layout, retaining only affine splits around residuals."""
        coordinates = cls._build_nd_coordinates(ranges, summary.periods)
        rewritten = coordinates.rewrite(index)
        invalid_axes = cls._find_invalid_split_axes(rewritten, coordinates)
        if invalid_axes:
            periods = {
                var: value
                for var, value in summary.periods.items()
                if var not in invalid_axes
            }
            coordinates = cls._build_nd_coordinates(ranges, periods)
            rewritten = coordinates.rewrite(index)
        residual_vars = frozenset(
            var for var, axis in coordinates.axes.items() if axis == [var]
        )
        strides, residual = cls._extract_affine_strides(rewritten, coordinates.ranges)
        if residual.free_symbols.intersection(coordinates.ranges).difference(
            residual_vars
        ):
            return None
        return BlockIndex(
            {
                var: [coordinates.ranges[coordinate] for coordinate in axis]
                for var, axis in coordinates.axes.items()
            },
            {
                var: [strides[coordinate] for coordinate in axis]
                for var, axis in coordinates.axes.items()
            },
            residual,
        )

    @classmethod
    def _infer_mod_div_boundaries(
        cls,
        node: Expr,
        ranges: Mapping[Symbol, Expr],
        periods: dict[Symbol, OrderedSet[Expr]],
    ) -> None:
        """Pull mod/div boundaries through the child's bounded affine coordinates."""
        coordinates = cls._build_nd_coordinates(ranges, periods)
        base, divisor = node.args[:2]
        base = sympy.expand(coordinates.rewrite(base))
        boundaries = [divisor]
        if isinstance(node, ModularIndexing):
            boundaries.append(divisor * node.args[2])
        for var, axis in coordinates.axes.items():
            for coordinate in axis:
                coefficient = base.coeff(coordinate)
                if (
                    coefficient == 0
                    or coefficient.is_integer is not True
                    or coefficient.free_symbols.intersection(coordinates.ranges)
                    or coordinate in (base - coefficient * coordinate).free_symbols
                ):
                    continue
                for boundary in boundaries:
                    if boundary.free_symbols.intersection(ranges):
                        continue
                    period = sympy.cancel(boundary / safe_gcd(coefficient, boundary))
                    if period.is_integer is True and period.is_positive is True:
                        periods.setdefault(var, OrderedSet()).add(
                            sympy.cancel(period * coordinates.units[coordinate])
                        )

    @classmethod
    def _build_nd_coordinates(
        cls, ranges: Mapping[Symbol, Expr], periods: Mapping[Symbol, OrderedSet[Expr]]
    ) -> BlockCoordinates:
        """Construct bounded coordinates from each divisibility chain."""
        coordinates = BlockCoordinates({}, {}, {}, {})
        for var, extent in ranges.items():
            boundaries = cls._compatible_boundary_chain(
                periods.get(var, OrderedSet()), extent
            )
            if not boundaries:
                coordinates.axes[var] = [var]
                coordinates.ranges[var] = extent
                coordinates.units[var] = sympy.S.One
                continue
            upper = extent
            axis = []
            for lower in [*boundaries, sympy.S.One]:
                coordinate = sympy.Dummy(integer=True, nonnegative=True)
                coordinates.ranges[coordinate] = sympy.cancel(upper / lower)
                coordinates.units[coordinate] = lower
                axis.append(coordinate)
                upper = lower
            coordinates.axes[var] = axis
            coordinates.substitutions[var] = sympy_dot(
                axis, [coordinates.units[coordinate] for coordinate in axis]
            )
        return coordinates

    @staticmethod
    def _compatible_boundary_chain(
        periods: OrderedSet[Expr], extent: Expr
    ) -> list[Expr]:
        """Return the legal split boundaries in outermost-to-innermost order.

        A boundary must divide the coordinate's extent, and each boundary in
        the chain must divide the one before it. Return an empty list if there
        are no legal boundaries or if they cannot form a single chain. For
        example, periods 2 and 3 both divide extent 12 but cannot form a chain.

        Periods equal to 1 or to the extent do not create splits. A coordinate
        of extent 1 therefore always returns an empty list and stays unsplit.
        """
        sizevars = V.graph.sizevars
        boundaries = [
            period
            for period in periods
            if period != 1
            and not sizevars.statically_known_equals(period, extent)
            and sizevars.statically_known_multiple_of(extent, period)
            and not sizevars.statically_known_gt(period, extent)
        ]

        def compare(lhs: Expr, rhs: Expr) -> int:
            if sizevars.statically_known_multiple_of(lhs, rhs):
                return -1
            if sizevars.statically_known_multiple_of(rhs, lhs):
                return 1
            return 0

        boundaries.sort(key=functools.cmp_to_key(compare))
        if any(
            not sizevars.statically_known_multiple_of(outer, inner)
            for outer, inner in itertools.pairwise(boundaries)
        ):
            return []
        return boundaries

    @classmethod
    def _find_invalid_split_axes(
        cls, index: Expr, coordinates: BlockCoordinates
    ) -> OrderedSet[Symbol]:
        """Identify axes whose proposed splits leave nonlinear or variable strides."""
        _, residual = cls._extract_affine_strides(index, coordinates.ranges)
        return OrderedSet(
            [
                var
                for var, axis in coordinates.axes.items()
                if axis != [var] and residual.free_symbols.intersection(axis)
            ]
        )

    @staticmethod
    def _extract_affine_strides(
        index: Expr,
        ranges: Mapping[Symbol, Expr],
    ) -> tuple[dict[Symbol, Expr], Expr]:
        """Extract constant integer strides, leaving other terms in the residual."""
        index = sympy.expand(index)
        strides = {var: index.coeff(var) for var in ranges}
        for var, stride in strides.items():
            if stride.is_integer is not True or stride.free_symbols.intersection(
                ranges
            ):
                strides[var] = sympy.S.Zero
        offset = sympy.expand(index - sympy_dot(list(strides.values()), list(ranges)))
        return strides, offset

    @classmethod
    def match_affine_block_expr(
        cls,
        index: Expr,
        index_var: Symbol,
    ) -> Expr | None:
        """
        Matches simple expressions of the form stride * index, returning the
        stride.
        """
        index = cls._preprocess(index)
        stride = cls._indexing_wild_signed_int(name="stride", exclude=[index_var])
        m = index.match(index_var * stride)
        if m is None:
            return None

        return m[stride]
