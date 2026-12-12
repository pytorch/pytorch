# Owner(s): ["module: inductor"]

import unittest
from unittest import mock

import sympy

import torch
from torch._inductor import config
from torch._inductor.codegen.block_analysis import BlockCoordinates, BlockPatternMatcher
from torch._inductor.codegen.triton import TritonScheduling
from torch._inductor.utils import sympy_dot
from torch._inductor.virtualized import V
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    TestCase,
)
from torch.testing._internal.inductor_utils import (
    dummy_graph,
    HAS_CUDA_AND_TRITON,
    TRITON_HAS_CPU,
)
from torch.utils._sympy.functions import FloorDiv, Identity, ModularIndexing


# Some useful symbols
x, y = sympy.symbols("x y")


@instantiate_parametrized_tests
class BlockAnalysisTest(TestCase):
    hw_classification = HardwareClassification.GENERIC

    @staticmethod
    def coordinate_exprs(dims, symbol):
        return [FloorDiv(symbol, sympy.prod(dims[1:]))] + [
            ModularIndexing(symbol, sympy.prod(dims[i + 1 :]), dim)
            for i, dim in enumerate(dims[1:], start=1)
        ]

    @classmethod
    def setUpClass(cls):
        super().setUpClass()

        # Create a GraphLowering, so we can access V.graph.
        cls.graph = dummy_graph()

    @parametrize(
        "stride,symbol,expr",
        [
            (5, x, Identity(5 * x)),
            (4, y, 4 * Identity(y)),
            (3, x, Identity(3, evaluate=False) * x),
        ],
    )
    def test_affine_identity(self, stride: int, symbol: sympy.Symbol, expr: sympy.Expr):
        # Test that we can handle an identity expression in affine indexing.
        matched_stride = BlockPatternMatcher.match_affine_block_expr(expr, symbol)
        self.assertEqual(matched_stride, stride)

    @parametrize(
        "dims,strides,symbol,expr",
        [
            (
                (2, 4),
                (4, 1),
                x,
                4 * FloorDiv(Identity(x), 4) + ModularIndexing(x, 1, 4),
            ),
            (
                (3, 9),
                (5, 2),
                x,
                5 * FloorDiv(x, 9) + 2 * ModularIndexing(Identity(x), 1, 9),
            ),
            ((2, 7), (1, 1), x, Identity(FloorDiv(x, 7) + ModularIndexing(x, 1, 7))),
        ],
    )
    def test_mod_div_identity(
        self,
        dims: tuple[int],
        strides: tuple[int],
        symbol: sympy.Symbol,
        expr: sympy.Expr,
    ):
        # Test that we can handle an identity expression in modular indexing.
        numel = int(torch.prod(torch.Tensor(dims)))
        with V.set_graph_handler(self.graph):
            match_result = BlockPatternMatcher.match_mod_div_block_expr(
                expr, {symbol: numel}
            )

        # Check the matched block dimensions.
        self.assertNotEqual(match_result, None)
        matched_dims = match_result.dims[symbol]
        matched_strides = match_result.strides[symbol]
        self.assertEqual(match_result.offset, 0)
        self.assertEqual(matched_dims, dims)
        self.assertEqual(matched_strides, strides)

    @parametrize(
        "symbol,expr,subexpr",
        [
            (x, Identity(x), x),
            (x, Identity(x + 5), x),
            (y, Identity(x + 2 * y) + 5, 2 * y),
        ],
    )
    def test_subexpr_identity(
        self,
        symbol: sympy.Symbol,
        expr: sympy.Expr,
        subexpr: sympy.Expr,
    ):
        matched_subexpr = BlockPatternMatcher.get_subexpr_involving_symbol(expr, symbol)
        self.assertEqual(matched_subexpr, subexpr)

    def test_index_with_dynamic_shapes(self):
        s0 = sympy.var("s0", integer=True)
        s1 = sympy.var("s1", integer=True)

        dims = [s1, sympy.Integer(3)]
        numel = dims[0] * dims[1]
        strides = [sympy.Integer(3) * s0, sympy.Integer(1)]
        block_index_exprs = [
            FloorDiv(y, sympy.Integer(3)),
            ModularIndexing(y, sympy.Integer(1), sympy.Integer(3)),
        ]
        index = sympy_dot(strides, block_index_exprs)

        with V.set_graph_handler(self.graph):
            match = BlockPatternMatcher.match_mod_div_block_expr(index, {y: numel})
            sizevars = V.graph.sizevars
            for expected, actual in zip(
                (dims, strides, block_index_exprs),
                (
                    match.dims[y],
                    match.strides[y],
                    self.coordinate_exprs(match.dims[y], y),
                ),
            ):
                if not (
                    isinstance(expected, (list, tuple))
                    and isinstance(actual, (list, tuple))
                ):
                    raise AssertionError(
                        f"Expected list/tuple types, got {type(expected)} and {type(actual)}"
                    )
                for expected_expr, actual_expr in zip(expected, actual):
                    if not (
                        isinstance(expected_expr, sympy.Expr)
                        and isinstance(actual_expr, sympy.Expr)
                    ):
                        raise AssertionError(
                            f"Expected sympy.Expr types, got {type(expected_expr)} and {type(actual_expr)}"
                        )
                    self.assertTrue(
                        sizevars.statically_known_equals(
                            sizevars.remove_precomputed_replacements(expected_expr),
                            sizevars.remove_precomputed_replacements(actual_expr),
                        )
                    )

    @unittest.skipUnless(
        HAS_CUDA_AND_TRITON or TRITON_HAS_CPU, "requires CUDA or CPU Triton"
    )
    @parametrize("constant_padding", [False, True])
    @config.patch(
        {
            "cpu_backend": "triton",
            "force_disable_caches": True,
            "triton.max_tiles": 3,
            "triton.prefer_nd_tiling": True,
            "triton.use_block_ptr": False,
            "triton.use_tensor_descriptor": False,
        }
    )
    def test_nd_tilings_dynamic_padded_affine_indices(self, constant_padding: bool):
        def fn(base, storage):
            _, depth, height, width = base.shape
            row_stride = width + 2 if constant_padding else 32 * ((width + 31) // 32)
            padded = torch.as_strided(
                storage,
                base.shape,
                (depth * height * row_stride, height * row_stride, row_stride, 1),
            )
            # Center-window load pattern from max_pool3d(kernel_size=(3, 2, 3)).
            return padded[:, ::3, ::2, ::3] * 2

        device = "cuda" if HAS_CUDA_AND_TRITON else "cpu"
        base = torch.empty(2, 10, 9, 11, device=device)
        storage = torch.randn(
            2 * 10 * 9 * (13 if constant_padding else 32), device=device
        )
        with (
            mock.patch.object(
                TritonScheduling,
                "get_nd_tilings",
                wraps=TritonScheduling.get_nd_tilings,
            ) as get_nd_tilings,
            mock.patch.object(
                BlockPatternMatcher,
                "match_mod_div_block_expr",
                wraps=BlockPatternMatcher.match_mod_div_block_expr,
            ) as match_mod_div,
        ):
            actual = torch.compile(fn, fullgraph=True, dynamic=True)(base, storage)

        get_nd_tilings.assert_called()
        match_mod_div.assert_not_called()
        self.assertEqual(actual, fn(base, storage))

    @parametrize(
        "dims,strides,expr",
        [
            (
                (2, 8, 8),
                (100, 10, 1),
                100 * FloorDiv(x, 64)
                + 10 * ModularIndexing(x, 8, 8)
                + ModularIndexing(x, 1, 8),
            ),
            ((4, 4, 2), (17, 1, 0), FloorDiv(x, 2) + 13 * FloorDiv(x, 8)),
            ((4, 2), (0, 3), ModularIndexing(3 * x, 1, 6)),
            ((2, 4, 2), (0, 1, 0), ModularIndexing(ModularIndexing(x, 1, 32), 2, 4)),
            (
                (2, 8, 8),
                (-256, -16, -1),
                -256 * FloorDiv(x, 64)
                - 16 * ModularIndexing(x, 8, 8)
                - ModularIndexing(x, 1, 8),
            ),
        ],
    )
    def test_hierarchical_periods(self, dims, strides, expr):
        numel = sympy.prod(dims)
        with V.set_graph_handler(self.graph):
            match = BlockPatternMatcher.match_mod_div_block_expr(expr, {x: numel})
        self.assertIsNotNone(match)
        actual_dims = match.dims[x]
        actual_strides = match.strides[x]
        indices = self.coordinate_exprs(actual_dims, x)
        self.assertEqual(match.offset, 0)
        self.assertEqual(actual_dims, dims)
        self.assertEqual(actual_strides, strides)
        reconstructed = sympy_dot(actual_strides, indices)
        for value in range(int(numel)):
            self.assertEqual(expr.subs(x, value), reconstructed.subs(x, value))

    @parametrize("with_remainder", [False, True])
    def test_divisibility_chain_2_to_8(self, with_remainder):
        expr = 11 * FloorDiv(x, 8) + 3 * FloorDiv(x, 2)
        if with_remainder:
            expr += ModularIndexing(x, 1, 2)
        with V.set_graph_handler(self.graph):
            match = BlockPatternMatcher.match_mod_div_block_expr(expr, {x: 32})
        self.assertIsNotNone(match)
        dims = match.dims[x]
        strides = match.strides[x]
        indices = self.coordinate_exprs(dims, x)
        self.assertEqual(match.offset, 0)
        self.assertEqual(dims, [4, 4, 2])
        self.assertEqual(strides, [23, 3, int(with_remainder)])
        self.assertEqual(
            indices,
            [FloorDiv(x, 8), ModularIndexing(x, 2, 4), ModularIndexing(x, 1, 2)],
        )
        reconstructed = sympy_dot(strides, indices)
        for value in range(32):
            self.assertEqual(expr.subs(x, value), reconstructed.subs(x, value))

    @parametrize("with_independent_term", [False, True])
    @parametrize("with_residual", [False, True])
    def test_coupled_coordinate_periods(self, with_independent_term, with_residual):
        """Coupled batch/head indexing from an SDPA QKV projection."""
        expr = 256 + ModularIndexing(x + 64 * y, 1, 128)
        if with_independent_term:
            expr += 384 * FloorDiv(y, 2)
        ranges = {y: sympy.Integer(2048), x: sympy.Integer(64)}
        expected = {y: [1024, 2], x: [64]}
        if with_residual:
            sequence = sympy.Symbol("sequence", integer=True, nonnegative=True)
            expr += sequence**2
            ranges[sequence] = sympy.Integer(20)
            expected[sequence] = [20]
        with V.set_graph_handler(self.graph):
            match = BlockPatternMatcher.match_mod_div_block_expr(expr, ranges)
        self.assertIsNotNone(match)
        self.assertEqual(match.dims, expected)
        self.assertEqual(match.offset, 256 + sequence**2 if with_residual else 256)
        self.assertEqual(match.strides[x], [1])
        self.assertEqual(match.strides[y], [384 if with_independent_term else 0, 64])

    def test_non_affine_residual(self):
        expr = 16 * FloorDiv(x, 4) + ModularIndexing(x, 1, 4) + y**2
        ranges = {x: sympy.Integer(16), y: sympy.Integer(8)}
        flat = sympy.Symbol("flat", integer=True, nonnegative=True)
        flat_expr = expr.subs({x: FloorDiv(flat, 8), y: ModularIndexing(flat, 1, 8)})
        with V.set_graph_handler(self.graph):
            match = BlockPatternMatcher.match_mod_div_block_expr(expr, ranges)
            flattened = BlockPatternMatcher.match_mod_div_block_expr(
                flat_expr, {flat: 128}
            )
        self.assertIsNotNone(match)
        self.assertEqual(match.dims, {x: [4, 4], y: [8]})
        self.assertEqual(match.strides, {x: [16, 1], y: [0]})
        self.assertEqual(match.offset, y**2)
        self.assertIsNotNone(flattened)
        self.assertNotEqual(flattened.offset, 0)
        reconstructed = match.offset + sympy_dot(
            match.strides[x], self.coordinate_exprs(match.dims[x], x)
        )
        for xv in range(16):
            for yv in range(8):
                self.assertEqual(
                    expr.subs({x: xv, y: yv}), reconstructed.subs({x: xv, y: yv})
                )

    def test_periodic_residual(self):
        expr = 16 * FloorDiv(x, 4) + ModularIndexing(x, 1, 4)
        residual = ModularIndexing(y, 1, 2) + ModularIndexing(y, 1, 3)
        with V.set_graph_handler(self.graph):
            match = BlockPatternMatcher.match_mod_div_block_expr(
                expr + residual, {x: 16, y: 12}
            )
        self.assertIsNotNone(match)
        self.assertEqual(match.dims, {x: [4, 4], y: [12]})
        self.assertEqual(match.strides, {x: [16, 1], y: [0]})
        self.assertEqual(match.offset, residual)

    @parametrize(
        "expr",
        [
            ModularIndexing(x, 1, 2) + ModularIndexing(x, 1, 3) + y**2,
            y * (16 * FloorDiv(x, 4) + ModularIndexing(x, 1, 4)),
        ],
    )
    def test_residual_cannot_depend_on_split_coordinates(self, expr):
        ranges = {x: sympy.Integer(12), y: sympy.Integer(8)}
        with V.set_graph_handler(self.graph):
            match = BlockPatternMatcher.match_mod_div_block_expr(expr, ranges)
        self.assertIsNotNone(match)
        self.assertEqual(match.dims, {x: [12], y: [8]})
        self.assertNotEqual(match.offset, 0)

    def test_complete_affine_match_preferred_over_residual(self):
        expr = (
            16 * FloorDiv(x, 4)
            + ModularIndexing(x, 1, 4)
            + 3 * FloorDiv(y, 2)
            + ModularIndexing(y, 1, 2)
        )
        with V.set_graph_handler(self.graph):
            match = BlockPatternMatcher.match_mod_div_block_expr(
                expr, {x: sympy.Integer(16), y: sympy.Integer(8)}
            )
        self.assertIsNotNone(match)
        self.assertEqual(match.dims, {x: [4, 4], y: [4, 2]})
        self.assertEqual(match.offset, 0)

    def test_symbolic_period(self):
        period = sympy.Symbol("period", integer=True, positive=True)
        expr = 7 * FloorDiv(x, period) + 2 * ModularIndexing(x, 1, period)
        with V.set_graph_handler(self.graph):
            match = BlockPatternMatcher.match_mod_div_block_expr(expr, {x: 6 * period})
        self.assertIsNotNone(match)
        self.assertEqual(match.dims[x], [6, period])
        self.assertEqual(match.strides[x], [7, 2])
        self.assertEqual(match.offset, 0)

    def test_modulo_preserves_negative_base(self):
        source = sympy.Symbol("source", integer=True, nonpositive=True)
        outer, inner = sympy.symbols("outer inner", integer=True, nonnegative=True)
        period = 16 * (1 - source)
        expr = ModularIndexing(sympy.expand(inner - outer * period), 1, period)
        coordinates = BlockCoordinates(
            {outer: sympy.Integer(2), inner: period}, {}, {}, {}
        )
        with V.set_graph_handler(self.graph):
            self.assertEqual(coordinates.rewrite(expr), expr)

    @parametrize(
        "expr,dims,strides",
        [
            (
                FloorDiv(ModularIndexing(2 * x, 1, 16), 4),
                [4, 4, 2],
                [0, 1, 0],
            ),
            (
                FloorDiv(4 * FloorDiv(x, 8) + ModularIndexing(x, 1, 8), 4),
                [4, 2, 4],
                [1, 1, 0],
            ),
            (
                ModularIndexing(2 * ModularIndexing(x, 1, 16), 1, 8),
                [2, 4, 4],
                [0, 0, 2],
            ),
            (
                FloorDiv(ModularIndexing(2 * ModularIndexing(x, 1, 16), 1, 8), 4),
                [2, 4, 2, 2],
                [0, 0, 1, 0],
            ),
            (
                3 * FloorDiv(ModularIndexing(2 * x, 1, 16), 4)
                + ModularIndexing(x, 1, 2),
                [4, 4, 2],
                [0, 3, 1],
            ),
        ],
    )
    def test_composed_periodic_operations(self, expr, dims, strides):
        with V.set_graph_handler(self.graph):
            match = BlockPatternMatcher.match_mod_div_block_expr(expr, {x: 32})
        self.assertIsNotNone(match)
        actual_dims = match.dims[x]
        actual_strides = match.strides[x]
        indices = self.coordinate_exprs(actual_dims, x)
        self.assertEqual(match.offset, 0)
        self.assertEqual(actual_dims, dims)
        self.assertEqual(actual_strides, strides)
        reconstructed = sympy_dot(actual_strides, indices)
        for value in range(32):
            self.assertEqual(expr.subs(x, value), reconstructed.subs(x, value))

    def test_long_divisibility_chain(self):
        boundaries = 33
        numel = 2 ** (boundaries + 1)
        expr = sum(FloorDiv(x, 2**power) for power in range(1, boundaries + 1))
        expr += ModularIndexing(x, 1, 2)
        with V.set_graph_handler(self.graph):
            match = BlockPatternMatcher.match_mod_div_block_expr(expr, {x: numel})
        self.assertIsNotNone(match)
        dims = match.dims[x]
        strides = match.strides[x]
        indices = self.coordinate_exprs(dims, x)
        self.assertEqual(match.offset, 0)
        self.assertEqual(dims, [2] * (boundaries + 1))
        self.assertEqual(
            strides,
            [2**power - 1 for power in range(boundaries, 0, -1)] + [1],
        )
        reconstructed = sympy_dot(strides, indices)
        for value in [0, 1, 2, 3, numel // 2, numel - 1]:
            self.assertEqual(expr.subs(x, value), reconstructed.subs(x, value))

    @parametrize("divisor", [2, 3, 4])
    def test_floor_div_modulo_requires_integral_splits(self, divisor):
        expr = FloorDiv(ModularIndexing(x, 1, 8), divisor)
        with V.set_graph_handler(self.graph):
            match = BlockPatternMatcher.match_mod_div_block_expr(expr, {x: 32})
        if divisor == 3:
            self.assertIsNotNone(match)
            self.assertEqual(match.dims[x], [32])
            self.assertEqual(match.offset, expr)
        else:
            self.assertIsNotNone(match)
            dims = match.dims[x]
            strides = match.strides[x]
            indices = self.coordinate_exprs(dims, x)
            self.assertEqual(match.offset, 0)
            self.assertEqual(dims, [4, 8 // divisor, divisor])
            self.assertEqual(strides, [0, 1, 0])
            reconstructed = sympy_dot(strides, indices)
            for value in range(32):
                self.assertEqual(expr.subs(x, value), reconstructed.subs(x, value))

    def test_symbolic_affine_composition(self):
        scale = sympy.Symbol("scale", integer=True)
        expr = scale * FloorDiv(ModularIndexing(2 * x, 1, 16), 4)
        expr += ModularIndexing(x, 1, 2)
        with V.set_graph_handler(self.graph):
            match = BlockPatternMatcher.match_mod_div_block_expr(expr, {x: 32})
        self.assertIsNotNone(match)
        dims = match.dims[x]
        strides = match.strides[x]
        indices = self.coordinate_exprs(dims, x)
        self.assertEqual(match.offset, 0)
        self.assertEqual(dims, [4, 4, 2])
        self.assertEqual(strides, [0, scale, 1])
        reconstructed = sympy_dot(strides, indices)
        for value in range(32):
            self.assertEqual(expr.subs(x, value), reconstructed.subs(x, value))

    @parametrize(
        "unsupported",
        [
            sympy.sin(FloorDiv(x, 4) + ModularIndexing(x, 1, 4)),
            (FloorDiv(x, 4) + ModularIndexing(x, 1, 4)) ** 2,
            ModularIndexing(x, 1, 2) + ModularIndexing(x, 1, 3),
        ],
    )
    def test_unsupported_composition_preserves_other_axis_splits(self, unsupported):
        expr = unsupported + 16 * FloorDiv(y, 4) + ModularIndexing(y, 1, 4)
        ranges = {x: sympy.Integer(12), y: sympy.Integer(16)}
        flat = sympy.Symbol("flat", integer=True, nonnegative=True)
        flat_expr = expr.subs({x: FloorDiv(flat, 16), y: ModularIndexing(flat, 1, 16)})
        with V.set_graph_handler(self.graph):
            match = BlockPatternMatcher.match_mod_div_block_expr(expr, ranges)
            flattened = BlockPatternMatcher.match_mod_div_block_expr(
                flat_expr, {flat: 192}
            )
        self.assertIsNotNone(match)
        self.assertEqual(match.dims, {x: [12], y: [4, 4]})
        self.assertEqual(sympy.expand(match.offset - unsupported), 0)
        self.assertIsNotNone(flattened)
        self.assertNotEqual(flattened.offset, 0)

    def test_output_rank_is_not_limited_by_operator_count(self):
        expr = FloorDiv(x, 64) + ModularIndexing(x, 8, 8)
        with V.set_graph_handler(self.graph):
            match = BlockPatternMatcher.match_mod_div_block_expr(expr, {x: 128})
        self.assertIsNotNone(match)
        self.assertEqual(match.dims[x], [2, 8, 8])
        self.assertEqual(match.strides[x], [1, 1, 0])
        self.assertEqual(match.offset, 0)

    @parametrize(
        "expr,numel",
        [
            (ModularIndexing(x, 1, 2) + ModularIndexing(x, 1, 3), 12),
            (ModularIndexing(x + 1, 1, 8), 16),
            (ModularIndexing(x * x, 1, 8), 16),
            (FloorDiv(x, 4), 15),
        ],
    )
    def test_non_rectangular_or_illegal_splits_remain_residual(self, expr, numel):
        with V.set_graph_handler(self.graph):
            match = BlockPatternMatcher.match_mod_div_block_expr(
                expr, {x: sympy.Integer(numel)}
            )
        self.assertIsNotNone(match)
        self.assertEqual(match.dims[x], [numel])
        self.assertEqual(match.strides[x], [0])
        self.assertEqual(match.offset, expr)


if __name__ == "__main__":
    run_tests()
