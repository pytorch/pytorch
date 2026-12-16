# Owner(s): ["module: inductor"]

import contextlib
import functools
from concurrent.futures import Future
from types import SimpleNamespace
from unittest import skipIf
from unittest.mock import call, Mock, patch, PropertyMock

import sympy

import torch
import torch._inductor.config as inductor_config
import torch._inductor.ir as ir
import torch._inductor.memory as inductor_memory
import torch._inductor.metrics as metrics
import torch.utils.flop_counter
from torch._dynamo.source import LocalSource
from torch._dynamo.utils import counters
from torch._inductor.codegen.common import CSEVariable
from torch._inductor.codegen.simd import (
    _GroupedReductionLayout,
    _PointwiseRemapHandler,
    _SubParentValueResolver,
    BATCH_COLUMN_AXIS,
    BATCH_MATRIX_AXIS,
    CandidateTiling,
    finished_after_kernel,
    SIMDKernel,
    SIMDScheduling,
    template_reduction_axis,
    tile_fits_reduction_epilogue,
)
from torch._inductor.codegen.simd_kernel_features import (
    DisableReduction,
    EnableReduction,
)
from torch._inductor.dependencies import Dep, MemoryDep, ReadWrites, StarDep, WeakDep
from torch._inductor.ir import GraphPartitionSignature
from torch._inductor.loop_body import LoopBody, MemoryEntry, MemoryUsageType
from torch._inductor.scheduler import (
    _get_benchmarkable_extern_fn,
    _order_reduction_epilogue_candidates,
    _producer_fusion_enabled_inputs,
    BaseSchedulerNode,
    ExternKernelSchedulerNode,
    ForeachKernelSchedulerNode,
    FusedNestedReductions,
    FusionMemoryState,
    FusionResult,
    MemoryDepMatch,
    NestedReduction,
    NodeUser,
    OrderedParentNodes,
    PendingFusion,
    Scheduler,
    SchedulerNode,
    SubParentAccessRelation,
    SubParentEpilogueCandidate,
    SubParentEpilogueGrouping,
    SubParentOutputGroup,
    WhyNoFuse,
)
from torch._inductor.select_algorithm import (
    row_tile_element,
    same_template_element,
    tma_store_outputs_within_budget,
    TritonTemplateKernel,
)
from torch._inductor.sizevars import SizeVarAllocator
from torch._inductor.utils import (
    fresh_inductor_cache,
    run_and_get_code,
    snode_args_kwargs,
)
from torch._inductor.virtualized import V
from torch.fx.experimental.symbolic_shapes import DimDynamic, ShapeEnv
from torch.testing._internal.common_cuda import PLATFORM_SUPPORTS_TRITON
from torch.testing._internal.common_device_type import (
    dtypes,
    instantiate_device_type_tests,
    onlyAccelerator,
    onlyCUDA,
    skipCUDAIf,
)
from torch.testing._internal.common_utils import (
    DeterministicGuard,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    skipIfMPS,
    subtest,
    TestCase,
    xfailIfNoAcceleratorTriton,
)
from torch.testing._internal.inductor_utils import GPU_TYPE, HAS_GPU, IS_BIG_GPU
from torch.utils._ordered_set import OrderedSet
from torch.utils._sympy.functions import FloorDiv, ModularIndexing
from torch.utils._sympy.symbol import make_symbol, SymT
from torch.utils._sympy.value_ranges import ValueRanges


def FlopCounterMode(*args, **kwargs):
    return torch.utils.flop_counter.FlopCounterMode(*args, **kwargs, display=False)


def get_total_flops(mode):
    return sum(v for _, v in mode.flop_counts["Global"].items())


def random_tensor(size, dtype, **kwargs):
    if dtype in [torch.half, torch.bfloat16, torch.float, torch.double]:
        return torch.randn(size, dtype=dtype, **kwargs)
    elif dtype in [torch.uint8, torch.int8, torch.short, torch.int, torch.long]:
        return torch.randint(0, 100, size, dtype=dtype, **kwargs)
    else:
        raise ValueError("Unsupported data type")


def cT(device, dtype):
    def T(*shape, requires_grad=False):
        return random_tensor(
            shape, requires_grad=requires_grad, device=device, dtype=dtype
        )

    return T


inductor_metrics_log = torch._logging.getArtifactLogger(__name__, "inductor_metrics")


def _test_cases(device, dtype):
    T = cT(device, dtype)

    def composite(x, y, z):
        tmp = torch.mm(x + 10, y / 12)
        return torch.mm(tmp, z)

    def composite_relu(x, y):
        tmp = torch.mm(x, y)
        return torch.relu(tmp)

    test_cases = [
        (torch.mm, [T(4, 5), T(5, 6)], {}),
        (torch.add, [T(4, 5), T(4, 5)], {}),
        (composite, [T(5, 4), T(4, 3), T(3, 12)], {}),
        (composite_relu, [T(5, 4), T(4, 3)], {}),
    ]
    return test_cases


@instantiate_parametrized_tests
class TestUnbackedTiling(TestCase):
    def _shape_env(self, unbacked, minimum=2, hint=1843):
        env = ShapeEnv()
        if unbacked:
            rows_symint = env.create_unbacked_symint()
            rows = rows_symint.node.expr
            env._set_unbacked_var_to_hint_override(rows_symint, hint)
        else:
            rows = env.create_symbol(hint, LocalSource("rows"), DimDynamic.DYNAMIC)
        env.constrain_symbol_range(rows, minimum, 2046)
        return env, rows

    def _select_3d_tiling(self, numel, first, second, /, *, reverse):
        node = Mock(spec=SchedulerNode)
        node.node = Mock()
        node.get_ranges.return_value = ([numel], [])
        if reverse:
            first, second = second, first
        candidates = [
            CandidateTiling(first, 2, "first"),
            CandidateTiling(second, 1, "second"),
        ]
        with (
            inductor_config.patch(
                {
                    "triton.max_tiles": 3,
                    "triton.coalesce_tiling_analysis": False,
                    "triton.prefer_nd_tiling": False,
                }
            ),
            patch.object(SIMDScheduling, "candidate_tilings", return_value=candidates),
        ):
            return SIMDScheduling.select_tiling_with_memory([node], numel)

    @parametrize("pointwise,reduction", (([8], []), ([], [8]), ([8], [16])))
    def test_trivial_tiling_does_not_require_graph_context(self, pointwise, reduction):
        from torch._inductor.virtualized import NullHandler

        node = Mock()
        node.get_ranges.return_value = (pointwise, reduction)
        node.pointwise_or_reduction_read_writes.side_effect = AssertionError(
            "unexpected tiling analysis"
        )
        self.addCleanup(SIMDScheduling.candidate_tilings.cache_clear)
        with V.set_graph_handler(NullHandler()):
            self.assertEqual(
                SIMDScheduling.candidate_tilings(
                    node, sympy.prod(pointwise), sympy.prod(reduction)
                ),
                [],
            )

    def test_candidate_tilings_match_without_guards(self):
        import torch.fx.experimental._config as fx_config

        # Match the size-oblivious, guardless contract used by the model replay.
        self.addCleanup(SIMDScheduling.candidate_tilings.cache_clear)
        results = []
        for unbacked in (False, True):
            env, rows = self._shape_env(unbacked)
            p0, p1, p2 = sympy.symbols("p0 p1 p2", integer=True)
            ranges = (rows, sympy.Integer(128), sympy.Integer(609))
            variables = (p0, p1, p2)
            rw = ReadWrites(
                OrderedSet(
                    [MemoryDep("input", 77952 * p0 + p1 + 128 * p2, variables, ranges)]
                ),
                OrderedSet(
                    [MemoryDep("output", 77952 * p0 + 609 * p1 + p2, variables, ranges)]
                ),
                OrderedSet(),
                list(variables),
                dict(zip(variables, ranges)),
            )
            node = Mock()
            node.get_ranges.return_value = (list(ranges), [])
            node.pointwise_or_reduction_read_writes.return_value = rw
            graph = Mock(sizevars=SizeVarAllocator(env), removed_buffers=OrderedSet())
            assertions = sum(len(v) for v in env.deferred_runtime_asserts.values())
            guards = len(env.guards)
            with (
                fx_config.patch(backed_size_oblivious=True),
                V.set_graph_handler(graph),
            ):
                SIMDScheduling.candidate_tilings.cache_clear()
                candidates = SIMDScheduling.candidate_tilings(
                    node, 77952 * rows, sympy.S.One
                )
            canonical = sympy.Symbol("rows")
            results.append(
                [
                    (
                        {
                            k: sympy.sympify(v).xreplace({rows: canonical})
                            for k, v in c.tiling.items()
                        },
                        c.score,
                    )
                    for c in candidates
                ]
            )
            self.assertEqual(len(env.guards), guards)
            self.assertEqual(
                sum(len(v) for v in env.deferred_runtime_asserts.values()), assertions
            )
            SIMDScheduling.candidate_tilings.cache_clear()
        self.assertEqual(results[0], results[1])
        self.assertIn(
            {"y": 128 * canonical, "x": 609, "r0_": 1}, [t for t, _ in results[1]]
        )

    @parametrize("factor", (8, 128, -128))
    def test_multiple_of_accepts_signed_gcd_associates(self, factor):
        from torch._inductor.codegen.simd import SIMDKernel
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        env = ShapeEnv()
        start = env.create_unbacked_symint().node.expr
        env.var_to_range[start] = ValueRanges(2, 2046)
        env.var_to_hint_override[start] = 1843
        heavy = 2048 - start
        numerator = sympy.expand(factor * heavy)
        sizevars = SizeVarAllocator(env)
        with V.set_graph_handler(Mock(sizevars=sizevars)):
            self.assertTrue(sizevars.statically_known_multiple_of(numerator, heavy))
            self.assertTrue(sizevars.statically_known_multiple_of(numerator, -heavy))
            self.assertFalse(
                sizevars.statically_known_multiple_of(numerator + 1, heavy)
            )
            self.assertTrue(
                SIMDKernel.is_compatible([128 * heavy, 593, 1], [[heavy, 128, 593], []])
            )
        self.assertEqual(env.guards, [])
        self.assertEqual(env.deferred_runtime_asserts, {})

    @parametrize("factor", (sympy.Rational(1, 2), sympy.Rational(-1, 2)))
    def test_rational_factor_is_not_an_integer_multiple(self, factor):
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        env = ShapeEnv()
        start = env.create_unbacked_symint().node.expr
        env.var_to_range[start] = ValueRanges(2, 2046)
        heavy = 2048 - start
        sizevars = SizeVarAllocator(env)
        self.assertFalse(sizevars.statically_known_multiple_of(factor * heavy, heavy))
        self.assertFalse(sizevars.statically_known_multiple_of(factor * heavy, -heavy))
        self.assertEqual(env.guards, [])
        self.assertEqual(env.deferred_runtime_asserts, {})

    def test_wide_structural_quotient_avoids_polynomial_cancellation(self):
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        env = ShapeEnv()
        value = env.create_unbacked_symint().node.expr
        env.var_to_range[value] = ValueRanges(2, 2046)
        denominator = sum(value**degree for degree in range(25))
        sizevars = SizeVarAllocator(env)
        numerator = sympy.Mul(sympy.Integer(128), denominator, evaluate=False)
        with patch(
            "torch._inductor.sizevars.sympy.cancel",
            side_effect=AssertionError("unnecessary polynomial cancellation"),
        ):
            self.assertTrue(
                sizevars.statically_known_multiple_of(numerator, denominator)
            )
        self.assertEqual(env.guards, [])
        self.assertEqual(env.deferred_runtime_asserts, {})

    def test_signed_gcd_does_not_equate_independent_hints(self):
        from torch._inductor.codegen.simd import SIMDKernel
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        env = ShapeEnv()
        start = env.create_unbacked_symint().node.expr
        other = env.create_unbacked_symint().node.expr
        env.var_to_range[start] = ValueRanges(2, 2046)
        env.var_to_range[other] = ValueRanges(2, 2046)
        env.var_to_hint_override[start] = 1843
        env.var_to_hint_override[other] = 205
        heavy = 2048 - start
        sizevars = SizeVarAllocator(env)
        with V.set_graph_handler(Mock(sizevars=sizevars)):
            self.assertFalse(sizevars.statically_known_multiple_of(128 * heavy, other))
            self.assertFalse(
                SIMDKernel.is_compatible([128 * heavy, 593, 1], [[other, 128, 593], []])
            )
        self.assertEqual(env.guards, [])
        self.assertEqual(env.deferred_runtime_asserts, {})

    def test_equal_hints_do_not_establish_compatibility(self):
        from torch._inductor.codegen.simd import SIMDKernel

        env, rows = self._shape_env(True)
        other = env.create_unbacked_symint().node.expr
        env.var_to_hint_override[other] = 1843
        env.var_to_range[other] = ValueRanges(2, 2046)
        graph = Mock(sizevars=SizeVarAllocator(env))
        with V.set_graph_handler(graph):
            self.assertFalse(
                SIMDKernel.is_compatible([128 * rows, 609, 1], [[128 * other, 609], []])
            )
        self.assertEqual(env.guards, [])
        self.assertEqual(env.deferred_runtime_asserts, {})

    @parametrize("hint", (0, 1))
    def test_zero_one_hints_do_not_prefer_good_size(self, hint):
        from torch._inductor.codegen.simd import CandidateTiling

        env, rows = self._shape_env(True, minimum=0, hint=hint)
        with V.set_graph_handler(Mock(sizevars=SizeVarAllocator(env))):
            self.assertFalse(CandidateTiling.is_good_size(rows))
        self.assertEqual(env.guards, [])

    @parametrize("unbacked", (False, True))
    def test_unbacked_floor_division_is_precomputed_without_guards(self, unbacked):
        from torch._inductor.codegen.simd import SIMDKernel
        from torch.utils._sympy.functions import FloorDiv

        env, rows = self._shape_env(unbacked)
        graph = self._graph_for_inputs(env, {"rows": rows})
        sizevars = graph.sizevars
        kernel = Mock(spec=SIMDKernel)
        kernel.simplify_indexing = Mock(side_effect=lambda expr: expr)
        kernel.codegen_indexing.side_effect = lambda expr: expr
        kernel.active_range_trees.return_value = []
        kernel._should_precompute_size_expr = SIMDKernel._should_precompute_size_expr
        expr = FloorDiv(128 * rows + 28, 29)
        with V.set_graph_handler(graph):
            result = SIMDKernel.prepare_indexing(kernel, expr)
        self.assertIn(result, sizevars.inv_precomputed_replacements)
        self.assertEqual(sizevars.inv_precomputed_replacements[result], expr)
        self.assertEqual(env.guards, [])
        self.assertEqual(env.deferred_runtime_asserts, {})

    def test_late_unbacked_floor_division_is_not_newly_hoisted(self):
        from torch._inductor.codegen.simd import SIMDKernel
        from torch.utils._sympy.functions import FloorDiv

        env, rows = self._shape_env(True)
        kernel = Mock(spec=SIMDKernel)
        kernel.simplify_indexing = Mock(side_effect=lambda expr: expr)
        kernel.codegen_indexing.side_effect = lambda expr: expr
        kernel.active_range_trees.return_value = []
        kernel._should_precompute_size_expr = SIMDKernel._should_precompute_size_expr
        expr = FloorDiv(128 * rows + 28, 29)
        graph = self._graph_for_inputs(env, {})
        sizevars = graph.sizevars
        with V.set_graph_handler(graph):
            result = SIMDKernel.prepare_indexing(kernel, expr)
        self.assertEqual(result, expr)
        self.assertEqual(sizevars.precomputed_replacements, {})
        self.assertEqual(env.guards, [])

    @parametrize("binding", ("symbol", "tensor", "stride", "late", "composite"))
    def test_iteration_range_precomputes_only_input_bound_unbacked(self, binding):
        from torch._inductor.codegen.simd import IterationRangesEntry

        env, rows = self._shape_env(True)
        tensor = ir.TensorBox.create(
            ir.Buffer(
                name="input",
                layout=ir.FixedLayout(
                    torch.device("cuda"), torch.float32, [rows, 64], [64, 1]
                ),
            )
        )
        inputs = {
            "symbol": {"rows": rows},
            "tensor": {"input": tensor},
            "stride": {
                "input": ir.TensorBox.create(
                    ir.Buffer(
                        name="stride_input",
                        layout=ir.FixedLayout(
                            torch.device("cpu"), torch.float32, [64, 64], [rows, 1]
                        ),
                    )
                )
            },
            "late": {},
            "composite": {"size": 2 * rows},
        }[binding]
        entry = Mock(spec=IterationRangesEntry)
        entry.expr = FloorDiv(sympy.Symbol("i", integer=True), 2 * rows + 1)
        with V.set_graph_handler(self._graph_for_inputs(env, inputs)):
            result = IterationRangesEntry.precomputed_args(entry)
        self.assertEqual(
            result, [2 * rows + 1] if binding in ("symbol", "tensor", "stride") else []
        )
        self.assertEqual(env.guards, [])
        self.assertEqual(env.deferred_runtime_asserts, {})

    @parametrize("output_kind", ("scalar", "unit", "proven", "hinted"))
    def test_reduction_reuse_requires_unit_output_ranges(self, output_kind):
        from torch._inductor.runtime.hints import ReductionHint

        env, rows = self._shape_env(True)
        output_symint = env.create_unbacked_symint()
        output_rows = output_symint.node.expr
        if output_kind == "proven":
            env.constrain_symbol_range(output_rows, 1, 1)
        else:
            env.constrain_symbol_range(output_rows, 0, 4)
        env._set_unbacked_var_to_hint_override(output_symint, 1)
        output_ranges = {
            "scalar": [],
            "unit": [sympy.S.One],
            "proven": [output_rows],
            "hinted": [output_rows],
        }[output_kind]
        graph = Mock(sizevars=SizeVarAllocator(env))
        if output_kind in ("proven", "hinted"):
            self.assertIsInstance(output_rows, sympy.Symbol)
            self.assertFalse(output_rows == 1)
            self.assertEqual(
                graph.sizevars.statically_known_equals(output_rows, 1),
                output_kind == "proven",
            )
        graph.has_feature.return_value = False
        choices = Mock()
        choices.reduction_split_factor.return_value = 2
        device = torch.device("cuda")
        producer = ir.TensorBox.create(
            ir.Buffer(
                name="producer",
                layout=ir.FixedLayout(device, torch.float32, [rows, 64], [64, 1]),
            )
        )
        with (
            V.set_graph_handler(graph),
            V.set_choices_handler(choices),
            inductor_config.patch(split_reductions=True),
            patch(
                "torch._inductor.ir.DeviceProperties.create",
                return_value=Mock(multi_processor_count=108),
            ),
            patch(
                "torch._inductor.ir.extract_input_node_reduction_ranges",
                return_value=([rows], [sympy.Integer(64)]),
            ),
        ):
            result = ir.Reduction.num_splits(
                device,
                torch.float32,
                torch.float32,
                lambda index, rindex: 0,
                output_ranges,
                [64 * rows],
                "sum",
                64 * rows,
                producer,
            )
        expected_split = 2 if output_kind == "hinted" else -1
        self.assertEqual(result, (ReductionHint.INNER, expected_split))
        self.assertEqual(env.guards, [])
        self.assertEqual(env.deferred_runtime_asserts, {})

    @parametrize("output_kind", ("unit", "proven", "hinted"))
    def test_reuse_loader_requires_proven_unit_output_ranges(self, output_kind):
        env = ShapeEnv()
        output_symint = env.create_unbacked_symint()
        output_rows = output_symint.node.expr
        lower, upper = (1, 1) if output_kind == "proven" else (0, 4)
        env.constrain_symbol_range(output_rows, lower, upper)
        env._set_unbacked_var_to_hint_override(output_symint, 1)
        original_ranges = [sympy.S.One if output_kind == "unit" else output_rows]
        sizevars = SizeVarAllocator(env)
        loader = Mock(return_value="loaded")
        args = (
            loader,
            original_ranges,
            [sympy.Integer(6)],
            [sympy.Integer(2)],
            [sympy.Integer(3)],
        )
        with V.set_graph_handler(Mock(sizevars=sizevars)):
            if output_kind == "hinted":
                with self.assertRaisesRegex(
                    AssertionError, "statically unit output ranges"
                ):
                    ir.Reduction._multilayer_wrap_loader_existing_ranges(*args)
                loader.assert_not_called()
            else:
                if output_kind == "proven":
                    self.assertFalse(output_rows == 1)
                    self.assertTrue(sizevars.statically_known_equals(output_rows, 1))
                wrapped = ir.Reduction._multilayer_wrap_loader_existing_ranges(*args)
                self.assertEqual(
                    wrapped([sympy.S.Zero, sympy.S.One], [sympy.Integer(2)]), "loaded"
                )
                loader.assert_called_once_with([sympy.S.Zero], (sympy.Integer(5),))
        self.assertEqual(env.guards, [])
        self.assertEqual(env.deferred_runtime_asserts, {})

    def test_reduction_reuses_only_proven_producer_ranges(self):
        from torch._dynamo.source import LocalSource
        from torch._inductor.runtime.hints import ReductionHint
        from torch.fx.experimental.symbolic_shapes import DimDynamic

        for unbacked in (False, True):
            env, rows = self._shape_env(unbacked)
            if unbacked:
                other = env.create_unbacked_symint().node.expr
                env.var_to_hint_override[other] = 1843
            else:
                other = env.create_symbol(
                    1843, LocalSource("other"), DimDynamic.DYNAMIC
                )
            env.var_to_range[other] = ValueRanges(2, 2046)
            graph = Mock(sizevars=SizeVarAllocator(env))
            graph.has_feature.return_value = False
            choices = Mock()
            choices.reduction_split_factor.return_value = 2
            device = torch.device("cuda")
            producer = ir.TensorBox.create(
                ir.Buffer(
                    name="producer",
                    layout=ir.FixedLayout(device, torch.float32, [rows, 64], [64, 1]),
                )
            )
            for extent, expected_split in ((rows, -1), (other, 2)):
                with (
                    V.set_graph_handler(graph),
                    V.set_choices_handler(choices),
                    inductor_config.patch(split_reductions=True),
                    patch(
                        "torch._inductor.ir.DeviceProperties.create",
                        return_value=Mock(multi_processor_count=108),
                    ),
                    patch(
                        "torch._inductor.ir.extract_input_node_reduction_ranges",
                        return_value=([extent], [sympy.Integer(64)]),
                    ),
                ):
                    result = ir.Reduction.num_splits(
                        device,
                        torch.float32,
                        torch.float32,
                        lambda index, rindex: 0,
                        [],
                        [64 * rows],
                        "sum",
                        64 * rows,
                        producer,
                    )
                self.assertEqual(result, (ReductionHint.INNER, expected_split))
            self.assertEqual(env.guards, [])
            self.assertEqual(env.deferred_runtime_asserts, {})

    @parametrize("reverse", (False, True))
    @parametrize("minimum", (-1, 0))
    @parametrize("extra_hint", (0, 2))
    def test_three_dimensional_orientation_does_not_require_static_order(
        self, reverse, minimum, extra_hint
    ):
        env, rows = self._shape_env(True)
        extra_symint = env.create_unbacked_symint()
        extra = extra_symint.node.expr
        env.constrain_symbol_range(extra, minimum, 4)
        env._set_unbacked_var_to_hint_override(extra_symint, extra_hint)
        factor = extra + 1
        sizevars = SizeVarAllocator(env)
        graph = Mock(sizevars=sizevars)
        numel = 609 * rows * factor
        first = SIMDScheduling.create_tiling([rows * factor, 609], [sympy.S.One])
        second = SIMDScheduling.create_tiling([rows, 609 * factor], [sympy.S.One])
        with V.set_graph_handler(graph):
            self.assertFalse(sizevars.statically_known_gt(rows * factor, rows))
            self.assertFalse(sizevars.statically_known_lt(rows * factor, rows))
            self.assertTrue(sizevars.statically_known_multiple_of(rows * factor, rows))
            selection = self._select_3d_tiling(numel, first, second, reverse=reverse)
            if minimum == 0 and extra_hint != 0:
                self.assertEqual(
                    selection.tiling, {"z0_": 609, "y": factor, "x": rows, "r0_": 1}
                )
                _, getters = SIMDKernel._split_iteration_ranges(
                    list(selection.tiling.values()), [[numel], []]
                )
                z, y, x = sympy.symbols("z y x", integer=True)
                flattened = getters[0][0]([z, y, x])
                self.assertEqual(
                    sympy.expand(flattened), sympy.expand((z * factor + y) * rows + x)
                )
                self.assertEqual(
                    sympy.expand(flattened.xreplace({extra: 0, y: 0})), z * rows + x
                )
            else:
                self.assertNotIn("z0_", selection.tiling)
        self.assertEqual(env.guards, [])
        self.assertEqual(env.deferred_runtime_asserts, {})

    @parametrize("unbacked", (False, True))
    @parametrize("reverse", (False, True))
    @parametrize(
        "case",
        (
            "related",
            "equal",
            "nondivisible",
            "independent_equal_hint",
            "independent_distinct_hint",
            "independent_unhinted",
        ),
    )
    def test_three_dimensional_combination_requires_proof(
        self, unbacked, reverse, case
    ):
        env, rows = self._shape_env(unbacked)
        other_symint = env.create_unbacked_symint()
        other = other_symint.node.expr
        if case != "independent_unhinted":
            env._set_unbacked_var_to_hint_override(
                other_symint, 1000 if case == "independent_distinct_hint" else 1843
            )
        env.constrain_symbol_range(other, 2, 2046)
        sizevars = SizeVarAllocator(env)
        graph = Mock(sizevars=sizevars)
        second_y = {
            "related": rows,
            "equal": 128 * rows,
            "nondivisible": 3 * rows,
            "independent_equal_hint": 128 * other,
            "independent_distinct_hint": 128 * other,
            "independent_unhinted": 128 * other,
        }[case]
        first = SIMDScheduling.create_tiling([128 * rows, 609], [sympy.S.One])
        second = SIMDScheduling.create_tiling(
            [second_y, 77952 * rows / second_y], [sympy.S.One]
        )
        with V.set_graph_handler(graph):
            if case.startswith("independent"):
                self.assertFalse(
                    sizevars.statically_known_multiple_of(128 * rows, second_y)
                )
                self.assertFalse(
                    sizevars.statically_known_multiple_of(second_y, 128 * rows)
                )
                if case == "independent_distinct_hint":
                    self.assertNotEqual(
                        sizevars.optimization_hint(128 * rows - second_y), 0
                    )
            selection = self._select_3d_tiling(
                77952 * rows, first, second, reverse=reverse
            )
        if case == "related":
            self.assertEqual(
                selection.tiling, {"z0_": 609, "y": 128, "x": rows, "r0_": 1}
            )
        else:
            self.assertNotIn("z0_", selection.tiling)
        self.assertEqual(env.guards, [])
        self.assertEqual(env.deferred_runtime_asserts, {})

    def test_unhinted_unbacked_tiling_keeps_previous_behavior(self):
        env = ShapeEnv()
        rows_symint = env.create_unbacked_symint()
        rows = rows_symint.node.expr
        env.constrain_symbol_range(rows, 2, 2046)
        node = Mock()
        node.get_ranges.return_value = (
            [rows, sympy.Integer(128), sympy.Integer(609)],
            [],
        )
        node.pointwise_or_reduction_read_writes.side_effect = AssertionError(
            "unhinted tiling analysis"
        )
        self.addCleanup(SIMDScheduling.candidate_tilings.cache_clear)
        with V.set_graph_handler(Mock(sizevars=SizeVarAllocator(env))):
            self.assertFalse(V.graph.sizevars.all_unbacked_explicitly_hinted([rows]))
            self.assertEqual(
                SIMDScheduling.candidate_tilings(node, 77952 * rows, sympy.S.One), []
            )
        self.assertEqual(env.guards, [])
        self.assertEqual(env.deferred_runtime_asserts, {})

    def _graph_for_inputs(self, env, inputs):
        from torch._inductor.graph import GraphLowering

        graph = GraphLowering.__new__(GraphLowering)
        graph.graph_inputs = inputs
        graph.graph_inputs_original = {
            name: value.data.data
            for name, value in inputs.items()
            if isinstance(value, ir.TensorBox)
        }
        graph.sizevars = SizeVarAllocator(env)
        return graph

    @parametrize("unbacked", (False, True))
    def test_symbolic_block_quotient_is_integer_index_expression(self, unbacked):
        from torch._inductor.codegen.block_analysis import BlockPatternMatcher
        from torch.utils._sympy.functions import ModularIndexing
        from torch.utils._sympy.printers import PythonPrinter

        kind = SymT.UNBACKED_INT if unbacked else SymT.SIZE
        source = make_symbol(kind, 900, integer=True, nonpositive=True)
        leading = make_symbol(kind, 901, integer=True, positive=True)
        index = sympy.Symbol("xindex", integer=True, nonnegative=True)
        divisor = 4096 * (1 - source)
        numel = sympy.expand(leading * divisor)
        indexing = divisor * FloorDiv(index, divisor) + ModularIndexing(
            index, 1, divisor
        )
        env, _ = self._shape_env(unbacked)
        with V.set_graph_handler(Mock(sizevars=SizeVarAllocator(env))):
            result = BlockPatternMatcher.match_mod_div_block_expr(
                indexing, {index: numel}
            )
        self.assertIsNotNone(result)
        self.assertEqual(result.dims[index], [leading, divisor])
        self.assertEqual(result.strides[index], [divisor, 1])
        self.assertEqual(result.offset, 0)
        self.assertEqual(PythonPrinter().doprint(result.dims[index][0]), str(leading))
        self.assertEqual(env.guards, [])
        self.assertEqual(env.deferred_runtime_asserts, {})

    @parametrize("minimum", (0, 1))
    @parametrize("derived", (False, True))
    def test_stride_multiple_requires_positive_multiplier(self, minimum, derived):
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        env = ShapeEnv()
        start = env.create_unbacked_symint().node.expr
        multiplier = env.create_unbacked_symint().node.expr
        env.var_to_range[start] = ValueRanges(2, 2046)
        env.var_to_range[multiplier] = ValueRanges(minimum, 4)
        env.var_to_hint_override[start] = 1843
        env.var_to_hint_override[multiplier] = 2
        right = 2048 - start if derived else start
        left = sympy.expand(multiplier * right)
        with V.set_graph_handler(Mock(sizevars=SizeVarAllocator(env))):
            result = ir.Layout._stride_expr_ge_or_false(left, right)
            layout = ir.FixedLayout(
                torch.device("cpu"), torch.float32, [2, 2], [right, left]
            )
            self.assertEqual(layout.is_stride_ordered([0, 1]), minimum == 1)
        self.assertEqual(result, minimum == 1)
        self.assertEqual(env.guards, [])
        self.assertEqual(env.deferred_runtime_asserts, {})

    def test_wide_expanded_integer_multiple_preserves_proof(self):
        env = ShapeEnv()
        x = env.create_unbacked_symint().node.expr
        y = env.create_unbacked_symint().node.expr
        env.constrain_symbol_range(x, 2, 2046)
        env.constrain_symbol_range(y, 2, 2046)
        numerator = sum(x * y**degree for degree in range(25))
        sizevars = SizeVarAllocator(env)
        self.assertIsNone((numerator / x).is_integer)
        with patch(
            "torch._inductor.sizevars.sympy.cancel",
            side_effect=AssertionError("wide polynomial cancellation"),
        ):
            self.assertTrue(sizevars.statically_known_multiple_of(numerator, x))
            self.assertTrue(sizevars.statically_known_multiple_of(numerator, -x))
            self.assertTrue(sizevars.statically_known_multiple_of(4 * numerator, 4 * x))
            self.assertFalse(
                sizevars.statically_known_multiple_of(4 * numerator, 8 * x)
            )
            self.assertFalse(sizevars.statically_known_multiple_of(numerator / 2, x))
            self.assertFalse(sizevars.statically_known_multiple_of(numerator + 1, x))
        self.assertEqual(env.guards, [])
        self.assertEqual(env.deferred_runtime_asserts, {})


class TestScheduler(TestCase):
    def test_why_no_fuse_names_are_lazy(self):
        node1 = Mock()
        node2 = Mock()
        node1.get_name.return_value = "node1"
        node2.get_name.return_value = "node2"

        why = WhyNoFuse(node1, node2)
        with patch("torch._inductor.scheduler.fusion_log.debug") as debug:
            why("reason %s", "details")
        debug.assert_called_once_with(why)
        node1.get_name.assert_not_called()
        node2.get_name.assert_not_called()

        self.assertEqual(str(why), "cannot fuse node1 with node2: reason details")

    def _mock_base_snode(self, name, device=None):
        node = Mock()
        node.get_name.return_value = name
        node.get_first_name.return_value = name
        node.get_device.return_value = device
        node.get_nodes.return_value = [node]
        node.get_buffer_names.return_value = OrderedSet()
        node.used_buffer_names.return_value = OrderedSet()
        node.is_template.return_value = False
        node.is_reduction.return_value = False
        return node

    def _extern_snode_for_op(self, op_overload, python_kernel_name):
        node = object.__new__(ir.ExternKernel)
        node.op_overload = op_overload
        node.python_kernel_name = python_kernel_name
        snode = object.__new__(ExternKernelSchedulerNode)
        snode.node = node
        return snode

    @skipIf(not HAS_GPU, "candidate_tilings is used by the GPU scheduling backends")
    @inductor_config.patch({"triton.coalesce_tiling_analysis": False})
    def test_candidate_tilings_cache_cleared_after_codegen(self):
        # The cache is keyed on scheduler nodes; leaving entries behind keeps
        # the compiled graph (and e.g. frozen constants) alive after compile.
        def fn(x):
            return x.t() + x

        # Record the cache size after each codegen, before it is cleared, to
        # check that the tiling analysis actually ran in this compile.
        sizes_before_clear = []
        orig_codegen = Scheduler._codegen

        def codegen(self, *args, **kwargs):
            out = orig_codegen(self, *args, **kwargs)
            info = SIMDScheduling.candidate_tilings.cache_info()
            sizes_before_clear.append(info.currsize)
            return out

        torch._dynamo.reset()
        # A warm FX graph cache would skip scheduler codegen entirely.
        with fresh_inductor_cache(), patch.object(Scheduler, "_codegen", codegen):
            torch.compile(fn)(torch.randn(64, 64, device=GPU_TYPE))
        self.assertGreater(max(sizes_before_clear, default=0), 0)
        self.assertEqual(SIMDScheduling.candidate_tilings.cache_info().currsize, 0)

    def test_is_native_matmul_template(self):
        """A fused group holding a template (e.g. one with a reduction
        epilogue) is asked is_native_matmul when it fuses with a reduction."""
        template, matmul = object.__new__(SchedulerNode), object.__new__(SchedulerNode)
        template.node = Mock(spec=ir.TemplateBuffer)
        matmul.node = Mock(spec=ir.ComputedBuffer)
        matmul.node.get_reduction_type.return_value = "dot"
        self.assertFalse(template.is_native_matmul())
        self.assertTrue(matmul.is_native_matmul())

    def test_config_supports_reduction_epilogue(self):
        """Template configs that partition data, run the mm template as a 2CTA
        cluster, or flatten the bmm output to rank 2 don't host a reduction
        epilogue."""

        def supports(**meta):
            kernel = SimpleNamespace(meta=meta)
            return TritonTemplateKernel._config_supports_reduction_epilogue(kernel)

        self.assertTrue(supports())
        self.assertTrue(
            supports(DATA_PARTITION_FACTOR=1, TWO_CTAS=False, FLATTEN_OUTPUT=False)
        )
        self.assertFalse(supports(DATA_PARTITION_FACTOR=2))
        self.assertFalse(supports(TWO_CTAS=True))
        # The bmm template, the only one that sets LOGICAL_N, hosts one on 2CTA.
        self.assertTrue(supports(TWO_CTAS=True, LOGICAL_N=128))
        self.assertFalse(supports(FLATTEN_OUTPUT=True))

    def test_stable_topological_sort_schedule(self):
        consumer = self._mock_base_snode("consumer")
        independent = self._mock_base_snode("independent")
        producer = self._mock_base_snode("producer")
        producer.get_buffer_names.return_value = OrderedSet(["producer_buf"])
        consumer.unmet_dependencies = OrderedSet(
            [MemoryDep("producer_buf", sympy.S.Zero, (), ())]
        )
        independent.unmet_dependencies = OrderedSet(
            [MemoryDep("outside_region", sympy.S.Zero, (), ())]
        )
        producer.unmet_dependencies = OrderedSet()

        result = Scheduler._stable_topological_sort_schedule(
            [consumer, independent, producer]
        )

        self.assertEqual(result, [independent, producer, consumer])

    def _mock_schedule_node(
        self,
        name,
        *,
        reads=(),
        writes=(),
        ancestors=(),
        group=(8, 16),
        is_reduction=False,
    ):
        node = self._mock_base_snode(name)
        node.group = (None, group)
        node.ancestors = OrderedSet(ancestors)
        node.get_operation_names.return_value = OrderedSet([name])
        node.get_buffer_names.return_value = OrderedSet(writes)

        def make_output(buf_name):
            buf = Mock()
            buf.get_name.return_value = buf_name
            buf.get_aliases.return_value = ()
            buf.get_mutations.return_value = ()
            return buf

        node.get_outputs.return_value = tuple(make_output(w) for w in writes)
        node.is_reduction.return_value = is_reduction
        if is_reduction:
            node.__class__ = SchedulerNode
            node.node = Mock(spec=ir.ComputedBuffer)
            node.node.data = Mock()

        def make_dep(dep_name):
            return MemoryDep(dep_name, sympy.S.Zero, (), ())

        node.read_writes = ReadWrites(
            OrderedSet(make_dep(dep_name) for dep_name in reads),
            OrderedSet(make_dep(dep_name) for dep_name in writes),
            OrderedSet(),
        )
        return node

    def _make_sub_parent_value_resolver(
        self,
        access_relations,
        *,
        kernel=None,
        family=None,
        factor=2,
    ):
        """Build a resolver with only the collaborators relevant to a unit case."""
        if kernel is None:
            kernel = Mock(_load_mask=None, _load_other=None)
        return _SubParentValueResolver(
            Mock(),
            kernel,
            Mock(),
            Mock() if family is None else family,
            access_relations=access_relations,
            sub_parent_factor=factor,
        )

    def test_generate_node_schedule_required_boundary_discards_optional_split(self):
        first = self._mock_schedule_node(
            "first", reads=("x",), writes=("a",), is_reduction=True
        )
        second = self._mock_schedule_node("second", reads=("y",), writes=("b",))
        final = self._mock_schedule_node("final", reads=("z",), writes=("c",))

        schedule = SIMDScheduling(None).generate_node_schedule(
            [first, second, final], 8, 16, required_post_reduction_index=2
        )

        self.assertEqual(
            schedule, [first, second, DisableReduction, EnableReduction, final]
        )

    def test_generate_node_schedule_required_boundary_reuses_enable_marker(self):
        first = self._mock_schedule_node("first", is_reduction=True)
        outside = self._mock_schedule_node("outside", group=(8, 1))
        final = self._mock_schedule_node("final")

        schedule = SIMDScheduling(None).generate_node_schedule(
            [first, outside, final], 8, 16, required_post_reduction_index=2
        )

        self.assertEqual(
            schedule, [first, DisableReduction, outside, EnableReduction, final]
        )

    def test_generate_node_schedule_required_boundary_reuses_final_loop(self):
        reduction = self._mock_schedule_node("reduction", is_reduction=True)
        post_reduction = self._mock_schedule_node(
            "post_reduction", ancestors=("reduction",)
        )
        final = self._mock_schedule_node("final")

        schedule = SIMDScheduling(None).generate_node_schedule(
            [reduction, post_reduction, final],
            8,
            16,
            required_post_reduction_index=2,
        )

        self.assertEqual(
            schedule,
            [reduction, DisableReduction, EnableReduction, post_reduction, final],
        )

    def test_generate_node_schedule_rejects_invalid_required_boundary(self):
        first = self._mock_schedule_node("first")
        outside = self._mock_schedule_node("outside", group=(8, 1))

        with self.assertRaisesRegex(AssertionError, "unique main-body node"):
            SIMDScheduling(None).generate_node_schedule(
                [first, outside], 8, 16, required_post_reduction_index=1
            )

        second = self._mock_schedule_node("second")
        with self.assertRaisesRegex(AssertionError, "follow a reduction loop"):
            SIMDScheduling(None).generate_node_schedule(
                [first, second], 8, 16, required_post_reduction_index=1
            )

        reduction = self._mock_schedule_node("reduction", is_reduction=True)
        later_reduction = self._mock_schedule_node("later_reduction", is_reduction=True)
        with self.assertRaisesRegex(AssertionError, "main-body pointwise nodes"):
            SIMDScheduling(None).generate_node_schedule(
                [reduction, second, later_reduction],
                8,
                16,
                required_post_reduction_index=1,
            )

    def _make_pointwise_node(self, name, numel, ancestors=(), reads=()):
        """Create a minimal pointwise scheduler node for domain classification."""
        node = SchedulerNode.__new__(SchedulerNode)
        node.group = (None, (sympy.Integer(numel), sympy.Integer(1)))
        node.ancestors = OrderedSet(ancestors)
        node.read_writes = ReadWrites(
            OrderedSet(StarDep(read) for read in reads), OrderedSet(), OrderedSet()
        )
        node.is_reduction = Mock(return_value=False)
        node.get_operation_names = Mock(return_value=OrderedSet([name]))
        node.get_buffer_names = Mock(return_value=OrderedSet())
        node.get_ranges = Mock(return_value=([sympy.Integer(numel)], []))
        return node

    @parametrize(
        "kwargs",
        [
            {},
            {"should_fuse": True, "callable_fn": Mock(return_value=True)},
        ],
    )
    def test_fusion_result_requires_exactly_one_result(self, kwargs):
        """A result must hold exactly one immediate or deferred decision."""
        with self.assertRaisesRegex(
            AssertionError,
            "Fusion result should contain either fusion decision or callable_fn",
        ):
            FusionResult(**kwargs)

    def test_node_user_identity(self):
        """User identity should include the node name and usage properties."""
        node = Mock(spec=BaseSchedulerNode)
        node.get_name.return_value = "node"
        same_name_node = Mock(spec=BaseSchedulerNode)
        same_name_node.get_name.return_value = "node"

        user = NodeUser(node, can_inplace=True, is_weak=False)
        equivalent_user = NodeUser(same_name_node, can_inplace=True, is_weak=False)

        self.assertEqual(user.get_name(), "node")
        self.assertEqual(user, equivalent_user)
        self.assertEqual(hash(user), hash(equivalent_user))

    @parametrize(
        "other",
        [
            NodeUser(Mock(get_name=Mock(return_value="other")), True, False),
            NodeUser(Mock(get_name=Mock(return_value="node")), False, False),
            NodeUser(Mock(get_name=Mock(return_value="node")), True, True),
            "node",
        ],
    )
    def test_node_user_inequality(self, other):
        """Changing any usage property should produce a different user."""
        node = Mock(spec=BaseSchedulerNode)
        node.get_name.return_value = "node"

        self.assertNotEqual(NodeUser(node, True, False), other)

    @parametrize(
        "lhs,rhs,expected",
        [
            ((True, True), (True, True), (True, True)),
            ((True, True), (False, True), (False, True)),
            ((True, True), (True, False), (True, False)),
            ((False, False), (True, True), (False, False)),
        ],
    )
    def test_node_user_merge_is_conservative(self, lhs, rhs, expected):
        """Merged permissions should survive only when both users allow them."""
        node = Mock(spec=BaseSchedulerNode)

        merged = NodeUser(node, *lhs).merge(NodeUser(node, *rhs))

        self.assertIs(merged.node, node)
        self.assertEqual((merged.can_inplace, merged.is_weak), expected)

    def test_node_user_merge_requires_same_node(self):
        """Users of distinct node objects cannot be merged."""
        node1 = Mock(spec=BaseSchedulerNode)
        node2 = Mock(spec=BaseSchedulerNode)

        with self.assertRaisesRegex(
            AssertionError, "expected self.node to be other.node"
        ):
            NodeUser(node1).merge(NodeUser(node2))

    @parametrize(
        "enabled,dependent,rnumel1,rnumel2,expected",
        [
            subtest((True, True, 512, 16, True), name="valid"),
            subtest((False, True, 512, 16, False), name="disabled"),
            subtest((True, False, 512, 16, False), name="independent"),
            subtest((True, True, 16, 16, False), name="same_reduction_size"),
        ],
    )
    def test_nested_reduction_candidate(
        self, enabled, dependent, rnumel1, rnumel2, expected
    ):
        """Candidates must be enabled dependent reductions of different sizes."""
        node1 = Mock(spec=BaseSchedulerNode)
        node2 = Mock(spec=BaseSchedulerNode)
        node1.group = (None, (128, rnumel1))
        node2.group = (None, (128, rnumel2))
        graph = Mock(sizevars=SizeVarAllocator())

        with (
            V.set_graph_handler(graph),
            patch.object(NestedReduction, "_is_enabled_for", return_value=enabled),
            patch.object(
                NestedReduction,
                "_is_dependent_reduction_pair",
                return_value=dependent,
            ),
        ):
            self.assertEqual(NestedReduction.is_candidate(node1, node2), expected)

    @parametrize("outer_is_template", (False, True))
    def test_nested_reduction_not_enabled_for_template(self, outer_is_template):
        """A template's epilogue reductions are generated over its output tiles,
        so a template can't be a nested reduction's outer node."""
        outer = Mock(spec=BaseSchedulerNode)
        grouped = Mock(spec=BaseSchedulerNode)
        outer.is_template.return_value = outer_is_template
        for node in (outer, grouped):
            node.has_strict_reduction.return_value = False
        with (
            inductor_config.patch({"triton.nested_reduction": True}),
            patch(
                "torch._inductor.scheduler._is_gpu_triton_backend", return_value=True
            ),
        ):
            self.assertEqual(
                NestedReduction._is_enabled_for(outer, grouped), not outer_is_template
            )

    @parametrize(
        "outer_group,grouped_group,group_size,expected",
        [
            subtest(((8, 128), (64, 16), 16, True), name="valid"),
            subtest(
                ((8, 16), (8, 16), 16, False),
                name="same_reduction_size",
            ),
            subtest(
                ((8, 128), (63, 16), 16, False),
                name="different_total",
            ),
            subtest(
                ((8, 120), (80, 12), 12, False),
                name="non_power_of_two_group",
            ),
        ],
    )
    def test_nested_reduction_can_fuse_legality(
        self, outer_group, grouped_group, group_size, expected
    ):
        """Nested fusion requires compatible geometry and a valid staged plan."""
        outer_node = Mock(spec=BaseSchedulerNode)
        outer_node.group = (None, outer_group)
        grouped_node = Mock(spec=BaseSchedulerNode)
        grouped_node.group = (None, grouped_group)
        grouped_reduction = Mock(spec=SchedulerNode)
        grouped_reduction.get_ranges.return_value = (
            [outer_group[0], outer_group[1] // group_size],
            [group_size],
        )
        grouped_info = (grouped_reduction, sympy.Integer(group_size))
        graph = Mock(sizevars=SizeVarAllocator())

        with (
            V.set_graph_handler(graph),
            patch.object(NestedReduction, "_is_enabled_for", return_value=True),
            patch.object(
                NestedReduction,
                "_is_dependent_reduction_pair",
                return_value=True,
            ),
            patch.object(
                NestedReduction,
                "_get_grouped_reduction_and_size",
                return_value=grouped_info,
            ),
            patch.object(
                NestedReduction,
                "get_grouped_axis",
                return_value=NestedReduction.GroupedAxis.R,
            ),
            patch.object(
                NestedReduction,
                "_min_block_unprofitable_for_kernel",
                return_value=False,
            ),
            patch.object(NestedReduction, "plan_from_topology", return_value=Mock()),
        ):
            self.assertEqual(
                NestedReduction.can_fuse(outer_node, grouped_node), expected
            )

    @parametrize(
        "name,numel,ancestors,reads,group_size,expected_domain",
        [
            subtest(
                (
                    "producer",
                    128,
                    (),
                    (),
                    16,
                    NestedReduction.PointwiseDomain.LOCAL_REDUCTION_INPUT,
                ),
                name="producer",
            ),
            subtest(
                (
                    "consumer",
                    8,
                    ("reduction",),
                    (),
                    16,
                    NestedReduction.PointwiseDomain.REDUCED,
                ),
                name="reduced_consumer",
            ),
            subtest(
                (
                    "consumer",
                    128,
                    ("reduction",),
                    (),
                    16,
                    NestedReduction.PointwiseDomain.PARENT_FULL,
                ),
                name="parent_consumer",
            ),
            subtest(
                (
                    "consumer",
                    8,
                    (),
                    ("reduction_buffer",),
                    16,
                    NestedReduction.PointwiseDomain.REDUCED,
                ),
                name="reduced_consumer_via_read",
            ),
            subtest(
                (
                    "consumer",
                    64,
                    ("reduction",),
                    (),
                    16,
                    NestedReduction.PointwiseDomain.SUB_PARENT,
                ),
                name="sub_parent_consumer",
            ),
            subtest(
                ("consumer", 8, ("reduction",), (), 2, None),
                name="reduced_and_sub_parent_compatible",
            ),
            subtest(("producer", 128, ("reduction",), (), 16, None), name="ambiguous"),
            subtest(("unrelated", 128, (), (), 16, None), name="unrelated"),
            subtest(
                ("consumer", 7, ("reduction",), (), 16, None), name="incorrect_size"
            ),
        ],
    )
    def test_nested_reduction_classifies_pointwise_domains(
        self, name, numel, ancestors, reads, group_size, expected_domain
    ):
        """Pointwise nodes should be placed on their nested pipeline stage."""
        grouped_reduction = SchedulerNode.__new__(SchedulerNode)
        grouped_reduction.ancestors = OrderedSet(["producer"])
        grouped_reduction.read_writes = ReadWrites(
            OrderedSet(), OrderedSet(), OrderedSet()
        )
        grouped_reduction.is_reduction = Mock(return_value=True)
        grouped_reduction.get_operation_names = Mock(
            return_value=OrderedSet(["reduction"])
        )
        grouped_reduction.get_buffer_names = Mock(
            return_value=OrderedSet(["reduction_buffer"])
        )
        grouped_reduction.get_ranges = Mock(return_value=([8], [group_size]))
        context = NestedReduction.PointwiseDomainContext(
            grouped_reduction=grouped_reduction,
            grouped_numel=sympy.Integer(8),
            grouped_rnumel=sympy.Integer(group_size),
            local_reduction_domain=(8, group_size),
            parent_full_domain=(8, group_size),
            grouped_axis=NestedReduction.GroupedAxis.R,
            group_size=group_size,
        )
        node = self._make_pointwise_node(name, numel, ancestors, reads)
        graph = Mock(sizevars=SizeVarAllocator())

        with V.set_graph_handler(graph):
            result = NestedReduction._classify_grouped_pointwise_nodes(context, [node])
        expected = None if expected_domain is None else [(node, expected_domain)]
        self.assertEqual(result, expected)

    @parametrize(
        "case,expected",
        [
            subtest(("exact", True), name="exact"),
            subtest(("reordered_loops", True), name="reordered_loops"),
            subtest(("merged_loops", True), name="merged_loops"),
            subtest(("different_offset", False), name="different_offset"),
            subtest(("different_buffer", False), name="different_buffer"),
            subtest(
                ("non_memory_second_dependency", False),
                name="non_memory_second_dependency",
            ),
            subtest(
                ("non_memory_first_dependency", False),
                name="non_memory_first_dependency",
            ),
        ],
    )
    def test_deps_match_normalized(self, case, expected):
        """Equivalent memory accesses should match after loop normalization."""
        d0, d1, d2 = sympy.symbols("d0 d1 d2", integer=True, nonnegative=True)
        dense_2d = MemoryDep("buf", 4 * d0 + d1, (d0, d1), (3, 4))
        deps = {
            "exact": (dense_2d, dense_2d),
            "reordered_loops": (
                dense_2d,
                MemoryDep("buf", d0 + 4 * d1, (d0, d1), (4, 3)),
            ),
            "merged_loops": (dense_2d, MemoryDep("buf", d2, (d2,), (12,))),
            "different_offset": (
                dense_2d,
                MemoryDep("buf", 4 * d0 + d1 + 1, (d0, d1), (3, 4)),
            ),
            "different_buffer": (
                dense_2d,
                MemoryDep("other", 4 * d0 + d1, (d0, d1), (3, 4)),
            ),
            "non_memory_second_dependency": (dense_2d, StarDep("buf")),
            "non_memory_first_dependency": (StarDep("buf"), dense_2d),
        }
        dep1, dep2 = deps[case]

        graph = Mock(sizevars=SizeVarAllocator())
        with V.set_graph_handler(graph):
            self.assertEqual(Scheduler.deps_match_normalized(dep1, dep2), expected)

    def test_order_reduction_epilogue_candidates(self):
        """The choice fusion-benchmarked first for a row reduction epilogue: the
        fastest one whose tile spans N, if within the tie of the fastest host."""

        def choice(name, cols):
            c = ir.TritonTemplateCallerBase(name, [], Mock(), "")
            c.output_tile = (128, cols, 1)
            return c

        n = sympy.Integer(128)
        narrow = choice("narrow", 64)
        wide = choice("wide", 128)
        wide_slow = choice("wide_slow", 128)
        extern = ir.ChoiceCaller("extern", [], Mock(), "")

        def order(timings, hosts=lambda c: True):
            with V.set_graph_handler(Mock(sizevars=SizeVarAllocator())):
                ordered, first = _order_reduction_epilogue_candidates(timings, n, hosts)
            names = [c.name for c, _ in ordered]
            # The choice moved first is reported, so it bypasses the early-out.
            self.assertIs(first is None, names == [c.name for c, _ in timings])
            return names

        def triton_only(c):
            return isinstance(c, ir.TritonTemplateCallerBase)

        # A spanning choice within the tie goes first, past a faster choice
        # that can't host the epilogue.
        self.assertEqual(
            order([(extern, 0.9), (narrow, 1.0), (wide, 1.1)], triton_only),
            ["wide", "extern", "narrow"],
        )
        # Another backend's fastest host keeps its place.
        timings = [(extern, 0.9), (narrow, 1.0), (wide, 1.1)]
        self.assertEqual(order(timings), ["extern", "narrow", "wide"])
        # Past the tie, or with a spanning fastest host, the order is kept.
        timings = [(narrow, 1.0), (wide, 1.2)]
        self.assertEqual(order(timings), ["narrow", "wide"])
        timings = [(wide, 1.0), (narrow, 1.1), (wide_slow, 1.2)]
        self.assertEqual(order(timings), ["wide", "narrow", "wide_slow"])
        # Choices that can't host the epilogue are never moved first.
        timings = [(narrow, 1.0), (wide, 1.01)]
        self.assertEqual(
            order(timings, hosts=lambda c: c is not wide), ["narrow", "wide"]
        )

    def test_get_benchmarkable_extern_fn_uses_op_overload(self):
        self.assertIsNone(_get_benchmarkable_extern_fn(Mock(spec=BaseSchedulerNode)))
        self.assertIs(
            _get_benchmarkable_extern_fn(
                self._extern_snode_for_op(torch.ops.aten.mm.out, "renamed_mm")
            ),
            torch.ops.aten.mm,
        )
        self.assertIs(
            _get_benchmarkable_extern_fn(
                self._extern_snode_for_op(
                    torch.ops.aten._scaled_mm.out, "extern_kernels.mm"
                )
            ),
            torch.ops.aten._scaled_mm,
        )
        self.assertIsNone(
            _get_benchmarkable_extern_fn(
                self._extern_snode_for_op(None, "extern_kernels.mm")
            )
        )
        self.assertIsNone(
            _get_benchmarkable_extern_fn(
                self._extern_snode_for_op(
                    torch.ops.aten.relu.out, "extern_kernels.relu"
                )
            )
        )

    def test_fuse_two_nodes_propagates_mempool(self):
        scheduler = object.__new__(Scheduler)
        device = torch.device(GPU_TYPE, 0)
        node1 = self._mock_base_snode("node1", device)
        node2 = self._mock_base_snode("node2", device)
        node3 = self._mock_base_snode("node3", device)
        node3.get_nodes.return_value = [node1, node2]
        backend = Mock()
        backend.fuse.return_value = node3
        scheduler.get_backend = Mock(return_value=backend)
        scheduler.node_to_stream = {node1: 0, node2: 0}
        scheduler.node_to_mempool = {node1: (7, 0), node2: (7, 0)}
        scheduler.name_to_fused_node = {}
        fused_nodes = OrderedSet([node1, node2])

        self.assertIs(
            Scheduler.fuse_two_nodes(scheduler, node1, node2, fused_nodes), node3
        )

        self.assertEqual(scheduler.node_to_mempool[node3], (7, 0))
        self.assertEqual(scheduler.node_to_stream[node3], 0)
        self.assertIn(node3, fused_nodes)
        self.assertNotIn(node1, fused_nodes)
        self.assertNotIn(node2, fused_nodes)

    @skipIf(not IS_BIG_GPU, "we can't use Triton only as a backend for max autotune")
    @inductor_config.patch(
        max_autotune=True,
        max_autotune_gemm_backends="TRITON",
        force_disable_caches=True,
    )
    def test_reduction_over_template_input_is_not_an_epilogue(self):
        # x.sum(0) only reads the mm's input x, but its first split stage has the
        # output's (M, N) group (8 * 128, 128) and x has M * N elements, so it
        # looked like an in-place row reduction of the output. Row and column
        # sums of the output must still classify.
        from torch._inductor.codegen.simd import template_reduction_axis
        from torch._inductor.scheduler import MixOrderReduction

        axes = {}
        fusable = {}
        fuse_nodes = Scheduler.fuse_nodes

        def record_axes(self, nodes):
            for template in (n for n in nodes if n.is_template()):
                produced = OrderedSet(template.get_buffer_names())
                for node in nodes:
                    if node.is_reduction() and not node.is_template():
                        if not produced & node.used_buffer_names():
                            expected = None
                        elif MixOrderReduction.is_split_reduction(node):
                            expected = 1  # y.sum(0)'s first stage
                        else:
                            expected = 0  # y.sum(1)
                        axes[node.get_name()] = (
                            template_reduction_axis(node, template.node, produced),
                            expected,
                        )
                        if not template.get_operation_names() & node.ancestors:
                            fusable[node.get_name()] = self.can_fuse(template, node)
            return fuse_nodes(self, nodes)

        x = torch.randn(1024, 128, device=GPU_TYPE, dtype=torch.bfloat16)
        w = torch.randn(128, 128, device=GPU_TYPE, dtype=torch.bfloat16)

        def f(x, w):
            y = x @ w.t()
            return y, x.sum(0, keepdim=True), y.sum(1), y.sum(0)

        torch._dynamo.reset()
        with patch.object(Scheduler, "fuse_nodes", record_axes):
            out = torch.compile(f)(x, w)
        self.assertEqual(out, f(x, w), atol=1e-1, rtol=1e-2)
        self.assertEqual(sorted(e for _, e in axes.values() if e is not None), [0, 1])
        for name, (axis, expected) in axes.items():
            self.assertEqual(axis, expected, name)
        # Nor can it fuse into the template some other way.
        self.assertTrue(fusable)
        self.assertFalse(any(fusable.values()), fusable)

    def test_pending_fusion_does_not_repeat_legality_check(self):
        scheduler = object.__new__(Scheduler)
        pending_node1 = self._mock_base_snode("pending_node1")
        pending_node2 = self._mock_base_snode("pending_node2")
        next_node = self._mock_base_snode("next_node")
        fused = self._mock_base_snode("fused")
        scheduler.name_to_fused_node = {
            "pending_node1": pending_node1,
            "pending_node2": pending_node2,
            "next_node": next_node,
        }
        scheduler._fusion_memory_state = None
        scheduler.seen_template_fusions = OrderedSet()
        scheduler.can_fuse = Mock(return_value=False)
        scheduler.will_fusion_create_cycle = Mock(return_value=False)

        def fuse_two_nodes(node1, node2, fused_nodes):
            fused_nodes.difference_update((node1, node2))
            fused_nodes.add(fused)
            scheduler.name_to_fused_node.update(
                {node1.get_first_name(): fused, node2.get_first_name(): fused}
            )
            return fused

        scheduler.fuse_two_nodes = Mock(side_effect=fuse_two_nodes)
        speedup = Mock(return_value=True)
        pending = PendingFusion(speedup, pending_node1, pending_node2)
        fused_nodes = OrderedSet([pending_node1, pending_node2, next_node])

        scheduler._try_fusion_pairs(
            [(pending_node1, next_node)],
            {pending_node1: pending, pending_node2: pending},
            {},
            fused_nodes,
            is_reorder_round=True,
        )

        speedup.assert_called_once()
        scheduler.will_fusion_create_cycle.assert_called_once_with(
            pending_node1, next_node
        )
        scheduler.can_fuse.assert_called_once_with(fused, next_node, can_reorder=True)
        scheduler.fuse_two_nodes.assert_called_once_with(
            pending_node1, pending_node2, fused_nodes
        )

    @parametrize("memory_guard_enabled", (False, True))
    def test_pending_template_fusion_resolves_retired_operand(
        self, memory_guard_enabled
    ):
        scheduler = object.__new__(Scheduler)
        template = self._mock_base_snode("template")
        retired = self._mock_base_snode("retired")
        current = self._mock_base_snode("current")
        template.is_template.return_value = True
        template.get_template_node.return_value = None
        scheduler.name_to_fused_node = {
            "template": template,
            "retired": current,
            "current": current,
        }
        scheduler._fusion_memory_state = Mock() if memory_guard_enabled else None
        scheduler.fuse_if_speedup = Mock(return_value=False)
        speedup = Mock(return_value=True)
        pending = PendingFusion(speedup, template, retired)
        fused_nodes = OrderedSet([template, current])

        scheduler._evaluate_pending_template_fusions({retired: [pending]}, fused_nodes)

        expected = current if memory_guard_enabled else retired
        scheduler.fuse_if_speedup.assert_called_once_with(
            template, expected, speedup, fused_nodes
        )

    def test_pending_template_fusions_sharing_a_compile_future(self):
        # Two identical template + epilogue pairs render the same fused kernel
        # source, so async compile hands both pending fusions one future.
        scheduler = object.__new__(Scheduler)
        nodes = {
            name: self._mock_base_snode(name)
            for name in ("template1", "epilogue1", "template2", "epilogue2")
        }
        for name in ("template1", "template2"):
            nodes[name].is_template.return_value = True
            nodes[name].get_template_node.return_value = None
        scheduler.name_to_fused_node = dict(nodes)
        scheduler._fusion_memory_state = None
        scheduler.fuse_if_speedup = Mock(return_value=True)
        future = Future()
        future.set_result(None)
        pending = {
            i: PendingFusion(
                Mock(),
                nodes[f"template{i}"],
                nodes[f"epilogue{i}"],
                Mock(future=future),
            )
            for i in (1, 2)
        }
        fused_nodes = OrderedSet(nodes.values())

        scheduler._evaluate_pending_template_fusions(
            {nodes[f"epilogue{i}"]: [pending[i]] for i in (1, 2)}, fused_nodes
        )

        self.assertEqual(scheduler.fuse_if_speedup.call_count, 2)
        scheduler.fuse_if_speedup.assert_has_calls(
            [
                call(
                    nodes[f"template{i}"],
                    nodes[f"epilogue{i}"],
                    pending[i].callable_fn,
                    fused_nodes,
                )
                for i in (1, 2)
            ]
        )

    @parametrize("template_reduction_epilogue", (False, True))
    def test_pending_template_fusion_skips_operand_fused_with_reduction(
        self, template_reduction_epilogue
    ):
        scheduler = object.__new__(Scheduler)
        template = self._mock_base_snode("template")
        retired = self._mock_base_snode("retired")
        current = self._mock_base_snode("current")
        template.is_template.return_value = True
        template.get_template_node.return_value = None
        current.is_reduction.return_value = True
        scheduler.name_to_fused_node = {
            "template": template,
            "retired": current,
            "current": current,
        }
        scheduler._fusion_memory_state = None
        scheduler.fuse_if_speedup = Mock(return_value=False)
        speedup = Mock(return_value=True)
        pending = PendingFusion(speedup, template, retired)
        fused_nodes = OrderedSet([template, current])

        with inductor_config.patch(
            {"triton.template_reduction_epilogue": template_reduction_epilogue}
        ):
            scheduler._evaluate_pending_template_fusions(
                {retired: [pending]}, fused_nodes
            )

        if template_reduction_epilogue:
            # The speedup was benchmarked without the reduction retired fused
            # with since, so its template choice may not fit it.
            scheduler.fuse_if_speedup.assert_not_called()
        else:
            scheduler.fuse_if_speedup.assert_called_once_with(
                template, retired, speedup, fused_nodes
            )

    def test_defer_template_reduction_epilogues(self):
        scheduler = object.__new__(Scheduler)
        scheduler.get_backend = Mock(
            return_value=Mock(can_fuse_reduction_epilogue=Mock(return_value=False))
        )
        template = self._mock_base_snode("template")
        template.is_template.return_value = True
        template.get_template_node.return_value = object.__new__(ir.MultiTemplateBuffer)
        reduction = self._mock_base_snode("reduction")
        reduction.is_reduction.return_value = True
        pointwise = self._mock_base_snode("pointwise")
        pointwise.get_template_node.return_value = None
        fusions = [(template, reduction), (template, pointwise), (reduction, pointwise)]

        with inductor_config.patch(
            {
                "benchmark_template_fusion": True,
                "triton.template_reduction_epilogue": True,
            }
        ):
            # Only the template reduction epilogue waits.
            scheduler._template_reduction_deferral_on = True
            self.assertEqual(
                scheduler._defer_benchmarked_template_reductions(fusions),
                fusions[1:],
            )
            self.assertTrue(scheduler._template_reductions_deferred_this_round)

            scheduler._template_reduction_deferral_on = False
            self.assertEqual(
                scheduler._defer_benchmarked_template_reductions(fusions), fusions
            )
            self.assertFalse(scheduler._template_reductions_deferred_this_round)

    def test_fuse_nodes_runs_deferred_template_reduction_epilogues_last(self):
        """A GEMM followed by sum, rsqrt and mul, as in RMSNorm: rsqrt has to
        fuse with sum before mul can join them, so the template reduction
        epilogue waits for both rounds. It's then tried once with deferral off."""
        scheduler = object.__new__(Scheduler)
        rounds = []
        # Node counts after each round, while deferred and then not.
        lengths = iter([3, 2, 2, 2])

        def fuse_nodes_once(nodes, is_reorder_round):
            defer = scheduler._template_reduction_deferral_on
            rounds.append(defer)
            scheduler._template_reductions_deferred_this_round = defer
            return [Mock()] * next(lengths)

        scheduler.fuse_nodes_once = fuse_nodes_once
        with inductor_config.patch(
            loop_ordering_after_fusion=False, loop_index_inversion_in_fusion=False
        ):
            nodes = scheduler.fuse_nodes([Mock()] * 4)
        self.assertEqual(len(nodes), 2)
        self.assertEqual(rounds, [True, True, True, False])
        self.assertFalse(scheduler._template_reduction_deferral_on)

    def test_fuse_nodes_tries_deferred_template_reductions_after_last_round(self):
        """If every round fuses something, the rounds run out with template
        reduction epilogues still held back, so they get one more round."""
        scheduler = object.__new__(Scheduler)
        rounds = []
        lengths = iter(range(20, 0, -1))

        def fuse_nodes_once(nodes, is_reorder_round):
            defer = scheduler._template_reduction_deferral_on
            rounds.append(defer)
            scheduler._template_reductions_deferred_this_round = defer
            return [Mock()] * next(lengths)

        scheduler.fuse_nodes_once = fuse_nodes_once
        with inductor_config.patch(
            loop_ordering_after_fusion=False, loop_index_inversion_in_fusion=False
        ):
            nodes = scheduler.fuse_nodes([Mock()] * 21)
        self.assertEqual(len(nodes), 10)
        self.assertEqual(rounds, [True] * 10 + [False])
        self.assertFalse(scheduler._template_reduction_deferral_on)

    def test_defer_template_reductions_before_fusion_priority(self):
        """A backend may rank a template reduction epilogue above every other
        fusion, as NVGEMM does. Deferring it must leave the other fusions."""
        scheduler = object.__new__(Scheduler)
        template = self._mock_base_snode("template")
        template.is_template.return_value = True
        template.get_template_node.return_value = object.__new__(ir.MultiTemplateBuffer)
        reduction = self._mock_base_snode("reduction")
        reduction.is_reduction.return_value = True
        reduction.get_template_node.return_value = None
        pointwise = self._mock_base_snode("pointwise")
        pointwise.get_template_node.return_value = None
        nodes = [template, reduction, pointwise]
        for node in nodes:
            node.used_buffer_names.return_value = OrderedSet(["buf"])
        backend = Mock(can_fuse_reduction_epilogue=Mock(return_value=False))
        backend.get_fusion_pair_priority.side_effect = lambda node1, node2: (
            1 if (node1, node2) == (template, reduction) else 2
        )
        scheduler.get_backend = Mock(return_value=backend)
        scheduler._template_reduction_deferral_on = True
        scheduler.can_fuse = Mock(return_value=True)
        scheduler.unfusable_node = Mock(return_value=False)
        scheduler.score_fusion_key = Mock(return_value=(0,))

        with inductor_config.patch(
            {
                "aggressive_fusion": False,
                "benchmark_template_fusion": True,
                "triton.template_reduction_epilogue": True,
            }
        ):
            possible = scheduler.get_possible_fusions(nodes, False)
        self.assertEqual(possible, [(template, pointwise), (reduction, pointwise)])
        self.assertTrue(scheduler._template_reductions_deferred_this_round)

    def test_order_reduction_epilogue_candidates_two_ctas(self):
        """The choice fusion-benchmarked first for a reduction epilogue: one
        whose tile spans N and so finishes row reductions in the tile, when it
        ties the fastest; else, when the fastest is 2-CTA, the fastest 1-CTA."""

        def choice(name, cols, two_ctas):
            c = ir.TritonTemplateCallerBase(name, [], Mock(), "")
            c.output_tile = (128, cols, 1)
            c.output_two_ctas = two_ctas
            return c

        n = sympy.Integer(256)
        narrow_2cta = choice("narrow_2cta", 128, True)
        wide_2cta = choice("wide_2cta", 256, True)
        narrow_1cta = choice("narrow_1cta", 128, False)
        extern = ir.ChoiceCaller("extern", [], Mock(), "")

        def order(timings, hosts=lambda c: True):
            with V.set_graph_handler(Mock(sizevars=SizeVarAllocator())):
                ordered, first = _order_reduction_epilogue_candidates(timings, n, hosts)
            names = [c.name for c, _ in ordered]
            # The choice moved first is reported, so it bypasses the early-out.
            self.assertIs(first is None, names == [c.name for c, _ in timings])
            return names

        # A spanning choice within the tie goes first, past a faster choice
        # that can't host the epilogue.
        def triton_only(c):
            return isinstance(c, ir.TritonTemplateCallerBase)

        self.assertEqual(
            order([(extern, 0.9), (narrow_2cta, 1.0), (wide_2cta, 1.03)], triton_only)[
                :2
            ],
            ["wide_2cta", "extern"],
        )
        # Another backend's fastest host (e.g. NVGEMM) keeps its place.
        timings = [(extern, 0.9), (narrow_2cta, 1.0), (wide_2cta, 1.03)]
        self.assertEqual(order(timings), ["extern", "narrow_2cta", "wide_2cta"])
        # Past the tie, a 2-CTA fastest gives way to the fastest 1-CTA.
        self.assertEqual(
            order([(narrow_2cta, 1.0), (wide_2cta, 1.2), (narrow_1cta, 1.1)])[0],
            "narrow_1cta",
        )
        # A spanning fastest, or a 1-CTA fastest, keeps the timing order.
        timings = [(wide_2cta, 1.0), (narrow_1cta, 1.1)]
        self.assertEqual(order(timings), ["wide_2cta", "narrow_1cta"])
        timings = [(narrow_1cta, 1.0), (narrow_2cta, 1.2)]
        self.assertEqual(order(timings), ["narrow_1cta", "narrow_2cta"])
        # Choices that can't host the epilogue are never moved first.
        self.assertEqual(
            order(
                [(narrow_2cta, 1.0), (wide_2cta, 1.01)],
                hosts=lambda c: c is not wide_2cta,
            )[0],
            "narrow_2cta",
        )

    def test_choice_supports_reduction_epilogue(self):
        template = self._mock_base_snode("template")
        template.is_template.return_value = True
        reduction = self._mock_base_snode("reduction")
        reduction.is_reduction.return_value = True
        epilogue = ir.ReductionEpilogue(template, reduction)
        self.assertEqual(epilogue.nodes, [reduction])

        extern = ir.ChoiceCaller("extern", [], Mock(), "")
        self.assertFalse(extern.supports_reduction_epilogue(epilogue))

        # Triton choices are judged by their output tiles, once per tile.
        tiles = [(128, 256, 1), (128, 256, 1), (128, 128, 1)]
        choices = [ir.TritonTemplateCallerBase("triton", [], Mock(), "") for _ in tiles]
        for choice, tile in zip(choices, tiles):
            choice.output_tile = tile
        with (
            patch(
                "torch._inductor.codegen.triton.template_reduction_epilogue_supported",
                return_value=True,
            ) as supported,
            patch(
                "torch._inductor.codegen.simd.tile_fits_reduction_epilogue",
                side_effect=lambda tile, template, nodes, two_ctas: tile[1] >= 256,
            ) as fits,
        ):
            self.assertEqual(
                [choice.supports_reduction_epilogue(epilogue) for choice in choices],
                [True, True, False],
            )
        supported.assert_called_once()
        self.assertEqual(fits.call_count, 2)

    def test_tile_fits_reduction_epilogue(self):
        M = N = 64
        x, r = sympy.symbols("x r", integer=True, nonnegative=True)
        template = Mock()
        template.get_size.return_value = [sympy.Integer(M), sympy.Integer(N)]
        template.get_name.return_value = "buf0"

        def reduction(index, group=(M, N)):
            node = self._mock_base_snode("buf1")
            node.get_buffer_names.return_value = OrderedSet(["buf1"])
            node.is_reduction.return_value = True
            node.group = ("cuda", group)
            node.read_writes.reads = OrderedSet(
                [MemoryDep("buf0", index, (x, r), (M, N))]
            )
            return node

        row = reduction(N * x + r)
        # Reads row's result back over the tile, as LayerNorm does.
        reader = self._mock_base_snode("buf2")
        reader.group = ("cuda", (M * N, 1))
        reader.used_buffer_names.return_value = OrderedSet(["buf0", "buf1"])
        reader.read_writes.reads = OrderedSet(
            [
                MemoryDep("buf0", N * x + r, (x, r), (M, N)),
                MemoryDep("buf1", x, (x, r), (M, N)),
            ]
        )
        cases = [
            (None, [row], False),
            # Across epilogue subtiles.
            ((128, 32, 2), [row], True),
            # A row result is only complete after the last subtile.
            ((128, 32, 2), [row, reader], False),
            ((128, N, 1), [row, reader], True),
            # Across column tiles, only reductions that finish from partials fit.
            ((128, 32, 1), [row], False),
            # A column read: (M, N) matches (N, M), but the read isn't row-major.
            ((128, N, 1), [reduction(x + N * r)], False),
            ((128, N, 1), [reduction(N * x + r, group=(M * N, 1))], False),
            ((128, N, 1), [row], True),
        ]
        with V.set_graph_handler(Mock(sizevars=SizeVarAllocator())):
            for tile, nodes, expected in cases:
                self.assertEqual(
                    tile_fits_reduction_epilogue(tile, template, nodes),
                    expected,
                    (tile, [node.read_writes.reads for node in nodes]),
                )

    def _mock_reduction_epilogue_snode(self, name, reads, group, reduction=False):
        node = Mock(spec=SchedulerNode)
        node.get_buffer_names.return_value = OrderedSet([name])
        node.used_buffer_names.return_value = OrderedSet(dep.name for dep in reads)
        node.get_nodes.return_value = [node]
        node.is_reduction.return_value = reduction
        node.unsplit_reduction.return_value = node
        node.group = ("cuda", group)
        node.read_writes = Mock(reads=OrderedSet(reads))
        node.node = Mock(spec=ir.ComputedBuffer)
        node.node.get_reduction_type.return_value = "sum"
        node.node.get_dtype.return_value = torch.float32
        node.node._split_size = None
        node.node.get_output_spec.return_value = ir.FixedLayout(
            torch.device("cuda"), torch.float32, [8], [1]
        )
        return node

    def test_unsplit_reduction_cached_per_loop_state(self):
        snode = object.__new__(SchedulerNode)
        snode.node = object.__new__(ir.ComputedBuffer)
        snode._body = object()
        snode._loop_state_gen = 0
        with (
            patch(
                "torch._inductor.scheduler.MixOrderReduction.is_split_reduction",
                side_effect=lambda node: node is snode,
            ),
            patch.object(SchedulerNode, "cancel_reduction_split") as cancel,
            patch.object(
                SchedulerNode, "_cancelled_split_layout", return_value=Mock()
            ) as layout,
            patch.object(ir.ComputedBuffer, "get_default_sizes_body"),
        ):
            unsplit = snode.unsplit_reduction()
            self.assertIsNot(unsplit, snode)
            self.assertIs(snode.unsplit_reduction(), unsplit)
            snode._loop_state_gen += 1
            self.assertIsNot(snode.unsplit_reduction(), unsplit)
            unsplit = snode.unsplit_reduction()
            snode._body = object()
            self.assertIsNot(snode.unsplit_reduction(), unsplit)
            self.assertEqual(cancel.call_count, 3)
            # A split that can't be cancelled, e.g. with several second stages.
            layout.return_value = None
            snode._body = object()
            self.assertIs(snode.unsplit_reduction(), snode)
        self.assertEqual(cancel.call_count, 3)

    def test_tile_fits_reduction_epilogue_columns(self):
        M, N = 128, 64
        x, r = sympy.symbols("x r", integer=True, nonnegative=True)
        template = Mock()
        template.get_size.return_value = [sympy.Integer(M), sympy.Integer(N)]
        template.get_name.return_value = "buf0"
        column = self._mock_reduction_epilogue_snode(
            "buf1", [MemoryDep("buf0", x + N * r, (x, r), (N, M))], (N, M), True
        )

        def pointwise(*reads):
            return self._mock_reduction_epilogue_snode("buf2", reads, (M * N, 1))

        row_major = MemoryDep("buf0", x, (x,), (M * N,))
        cases = [
            ([column], True),
            ([pointwise(row_major), column], True),
            # The column pass transposes the stored tile.
            ([pointwise(MemoryDep("buf0", x + N * r, (x, r), (N, M))), column], False),
            # A reader of the column result runs after the kernel.
            (
                [column, pointwise(row_major, MemoryDep("buf1", r, (x, r), (M, N)))],
                True,
            ),
        ]
        graph = Mock(sizevars=SizeVarAllocator(), cpp_wrapper=False)
        with V.set_graph_handler(graph):
            for nodes, expected in cases:
                self.assertEqual(
                    tile_fits_reduction_epilogue((M, N, 1), template, nodes),
                    expected,
                    [node.read_writes.reads for node in nodes],
                )

    @parametrize(
        "case", ("split_column", "split_shifted", "split_partial", "unsplit_column")
    )
    def test_template_reduction_epilogue_matches_split_column(self, case):
        """A split column reduction's stage-1 reads match the template write
        only if the unsplit reduction reads all of it in place."""
        # M = 5139 is split as 41 x 126 = 5166, so stage 1 masks a padded range.
        M, N = 5139, 64
        x, y, r = sympy.symbols("x y r", integer=True, nonnegative=True)
        write = MemoryDep("buf0", N * x + r, (x, r), (M, N))
        split_read = MemoryDep("buf0", x + N * (126 * y + r), (x, y, r), (N, 41, 126))
        unsplit_read = {
            "split_column": MemoryDep("buf0", x + N * r, (x, r), (N, M)),
            "split_shifted": MemoryDep("buf0", x + N * r + 1, (x, r), (N, M)),
            "split_partial": MemoryDep("buf0", x + N * r, (x, r), (N, M - 1)),
            "unsplit_column": MemoryDep("buf0", x + N * r, (x, r), (N, M)),
        }[case]
        template = self._mock_base_snode("buf0")
        template.read_writes.writes = OrderedSet([write])
        if case == "unsplit_column":
            reduction = self._mock_reduction_epilogue_snode(
                "buf1", [unsplit_read], (N, M), True
            )
            expected = (MemoryDepMatch(write, unsplit_read),)
        else:
            reduction = self._mock_reduction_epilogue_snode(
                "buf1", [split_read], (N * 41, 126), True
            )
            reduction.unsplit_reduction.return_value = (
                self._mock_reduction_epilogue_snode(
                    "buf1", [unsplit_read], (N, M), True
                )
            )
            expected = (
                (MemoryDepMatch(write, split_read),) if case == "split_column" else ()
            )
        scheduler = object.__new__(Scheduler)
        scheduler.mutation_renames = {}
        with V.set_graph_handler(Mock(sizevars=SizeVarAllocator())):
            self.assertEqual(
                scheduler._template_reduction_epilogue_matches(template, reduction),
                expected,
            )

    def test_mix_order_benchmark_uses_codegen_split_size(self):
        """benchmark_mix_order_reduction times the mix-order kernel at the
        split size codegen_mix_order_reduction picks, including autotuning."""
        scheduling = object.__new__(SIMDScheduling)
        node = Mock(node1=self._mock_base_snode("node1"), row_groups=1)
        split_sizes = []

        def create_kernel(kernel_features, split_size, *, row_groups=1):
            split_sizes.append(split_size)
            return Mock(fixed_config=None, rsplit_size=split_size)

        simd = "torch._inductor.codegen.simd"
        with (
            patch(
                "torch._inductor.scheduler.MixOrderReduction.get_numel_rnumel",
                return_value=(4096, 128),
            ),
            patch("torch._inductor.scheduler._LoopStateSnapshot.create"),
            patch.multiple(
                SIMDScheduling,
                _split_mix_order_reduction_epilogue=Mock(return_value=([], [])),
                _mix_order_kernel_features=Mock(return_value=([], {}, Mock())),
                _pick_mix_order_split_size=Mock(return_value=16),
                _create_kernel_for_mix_order_reduction=Mock(side_effect=create_kernel),
                _generate_kernel_code_for_mix_order_reduction=Mock(
                    return_value=("ws", "src")
                ),
                benchmark_codegened_module=Mock(return_value=(1.0, "path")),
            ),
            patch(f"{simd}.PyCodeCache.load"),
            patch(
                f"{simd}.CoordescTuner.autotune_single_field", return_value=64
            ) as autotune,
            inductor_config.patch(
                {
                    "deterministic": False,
                    "triton.mix_order_reduction_split_size": None,
                    "triton.mix_order_reduction_autotune_split_size": True,
                }
            ),
        ):
            self.assertEqual(
                scheduling.benchmark_mix_order_reduction(node), (1.0, "path")
            )
        autotune.assert_called_once()
        self.assertEqual(split_sizes[-1], 64)

    def test_tile_fits_reduction_epilogue_chained_partials(self):
        M = N = 64
        x, r = sympy.symbols("x r", integer=True, nonnegative=True)
        template = Mock()
        template.get_size.return_value = [sympy.Integer(M), sympy.Integer(N)]
        template.get_name.return_value = "buf0"

        def node(name, reads, reduction):
            node = self._mock_base_snode(name)
            node.is_reduction.return_value = reduction
            node.group = ("cuda", (M, N) if reduction else (M * N, sympy.S.One))
            node.get_buffer_names.return_value = OrderedSet([name])
            node.read_writes.reads = OrderedSet(
                MemoryDep(dep, index, (x, r), (M, N)) for dep, index in reads
            )
            return node

        mean = node("buf1", [("buf0", N * x + r)], True)
        center = node("buf2", [("buf0", N * x + r), ("buf1", x)], False)
        sq_sum = node("buf3", [("buf2", N * x + r)], True)
        # Row reductions of tiles narrower than N store partials, so center (reading
        # mean's result) and sq_sum (reading center) run after the kernel.
        tile = (128, 32, 1)
        with (
            V.set_graph_handler(Mock(sizevars=SizeVarAllocator())),
            patch(
                "torch._inductor.codegen.simd.finishes_from_partials",
                return_value=True,
            ),
        ):
            self.assertTrue(
                tile_fits_reduction_epilogue(tile, template, [mean, center])
            )
            self.assertFalse(
                tile_fits_reduction_epilogue(tile, template, [mean, center, sq_sum])
            )

    def test_tma_store_outputs_within_budget(self):
        outputs = [("bf16", 32768), ("fp32_a", 65536), ("fp32_b", 65536)]
        # The largest go first; an output that no longer fits doesn't stop a
        # smaller one that does.
        self.assertEqual(
            list(tma_store_outputs_within_budget(outputs, 100000)), ["fp32_a", "bf16"]
        )
        self.assertEqual(
            list(tma_store_outputs_within_budget(outputs, 200000)),
            ["fp32_a", "fp32_b", "bf16"],
        )
        self.assertEqual(list(tma_store_outputs_within_budget(outputs, 32767)), [])
        self.assertEqual(list(tma_store_outputs_within_budget(outputs, -1)), [])

    def test_epilogue_tma_store_budget(self):
        def budget(
            meta,
            num_stages,
            dtypes=(torch.bfloat16, torch.bfloat16),
            props=SimpleNamespace(shared_memory_per_block_optin=232448),
            template_stored=True,
        ):
            kernel = Mock(
                meta=meta,
                num_stages=num_stages,
                input_nodes=[Mock(get_dtype=Mock(return_value=d)) for d in dtypes],
                prefix_args=0,
                suffix_args=0,
            )
            kernel._staged_tile_elems = lambda: (
                TritonTemplateKernel._staged_tile_elems(kernel)
            )
            kernel.output_node.get_device.return_value = torch.device("cuda", 0)
            kernel.output_node.get_dtype.return_value = torch.bfloat16
            with patch("torch.cuda.get_device_properties", return_value=props):
                return TritonTemplateKernel._epilogue_tma_store_budget(
                    kernel, template_stored
                )

        tile = {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64}
        # 232448 - operand ring 3 * (128 * 64 + 64 * 128) * 2 - template output
        # 128 * 128 * 2 - margin 2 KB.
        self.assertEqual(budget(tile, 3), 99328)
        # A removed template output stages nothing.
        self.assertEqual(budget(tile, 3, template_stored=False), 99328 + 32768)
        # fp32 operands double the ring.
        self.assertEqual(budget(tile, 3, (torch.float32, torch.float32)), 99328 - 98304)
        # A full-tile tl.store or load needs a quarter subtile per dtype byte
        # of layout scratch, at least 8 KB, once.
        for itemsizes, subtile, scratch in (
            ([], 1, 0),
            ([4], 1, 16384),
            ([2], 1, 8192),
            ([2, 4, 4], 1, 16384),
            ([2], 4, 8192),
        ):
            subtiled = Mock(meta={**tile, "EPILOGUE_SUBTILE": subtile})
            subtiled._staged_tile_elems = lambda k=subtiled: (
                TritonTemplateKernel._staged_tile_elems(k)
            )
            self.assertEqual(
                TritonTemplateKernel._plain_store_scratch(subtiled, itemsizes), scratch
            )
        # The ring is what Triton allocates: num_stages A and B tiles.
        self.assertEqual(budget({**tile, "BLOCK_K": 128}, 3), 1024)
        # A TMA store stages one 128 x (128 / EPILOGUE_SUBTILE) subtile.
        for subtile in (2, 4):
            subtiled = {**tile, "EPILOGUE_SUBTILE": subtile}
            self.assertEqual(
                TritonTemplateKernel._staged_tile_elems(Mock(meta=subtiled)),
                128 * 128 // subtile,
            )
            self.assertEqual(
                budget(subtiled, 3), 99328 + 128 * 128 * 2 * (subtile - 1) // subtile
            )
        # ROCm reports only shared_memory_per_block.
        self.assertEqual(
            budget(tile, 3, props=SimpleNamespace(shared_memory_per_block=65536)),
            99328 - (232448 - 65536),
        )
        # Without a shared memory size or the tile sizes, nothing is budgeted.
        self.assertLess(budget(tile, 3, props=SimpleNamespace()), 0)
        self.assertEqual(budget({}, 3), 0)

    def test_tile_tma_store_int32_coordinates(self):
        """A post-reduction TMA store uses int32 tile-origin coordinates even when
        the kernel indexes in int64, and falls back to tl.store past int32 shapes."""
        x, r, cm, cn = sympy.symbols("xtile r0_tile offs_cm offs_cn_i", integer=True)

        def store_line(rows, index_dtype, view=None):
            size = [*(view or [rows]), 128]
            layout = ir.FixedLayout(
                torch.device("cuda"),
                torch.bfloat16,
                size,
                ir.FlexibleLayout.contiguous_strides(size),
            )
            kernel = Mock(
                _tile_tma_store_ctx=((x, r), [cm, cn], (128, 128), None),
                tma_store_epilogue_outputs={"buf1"},
                range_tree_nodes={},
                prologue_cache={},
                block_ptr_id=iter([1]),
                index_dtype=index_dtype,
                _tma_dim_fits_int32=TritonTemplateKernel._tma_dim_fits_int32,
                index_to_str=lambda sizes: str(list(sizes)),
            )
            kernel._tile_tma_descriptor = lambda *args: (
                TritonTemplateKernel._tile_tma_descriptor(kernel, *args)
            )
            graph = Mock(sizevars=SizeVarAllocator())
            graph.get_buffer.return_value.get_layout.return_value = layout
            with V.set_graph_handler(graph):
                if not TritonTemplateKernel._tile_tma_store(
                    kernel, "buf1", 128 * x + r, "tmp0"
                ):
                    return None
            return "\n".join(
                buf.writeline.call_args.args[0].line
                for buf in (kernel.prologue, kernel.stores)
            )

        self.assertIn(".store([offs_cm, offs_cn_i], ", store_line(4096, "tl.int32"))
        self.assertIn(
            ".store([(offs_cm).to(tl.int32), (offs_cn_i).to(tl.int32)], ",
            store_line(2**24, "tl.int64"),
        )
        self.assertIsNone(store_line(2**31, "tl.int64"))
        # A [B, S, N] view gets the same [M, N] descriptor.
        self.assertIn(
            "shape=[4096, 128], strides=[128, 1]",
            store_line(4096, "tl.int32", view=[4, 1024]),
        )

    def test_tma_store_epilogue_outputs(self):
        def kept(
            outputs,
            plain,
            budget,
            template_removed=False,
            columns=False,
            reads_tile=False,
            tma_load=False,
            readers=1,
            inputs=(),
            ring_slack=0,
            which=0,
        ):
            kernel = Mock(
                meta={"BLOCK_M": 128, "BLOCK_N": 128},
                input_nodes=[Mock(), Mock()],
                prefix_args=0,
                suffix_args=0,
                tma_load_for_template_epilogue=tma_load,
            )
            kernel._staged_tile_elems.return_value = 128 * 128
            kernel._operand_ring_slack.return_value = ring_slack
            kernel._full_tile_epilogue_outputs.return_value = (outputs, plain)
            kernel._full_tile_epilogue_inputs.return_value = list(inputs)
            kernel._epilogue_tma_store_budget = lambda stored: budget + (
                0 if stored else 32768
            )
            kernel._plain_store_scratch = lambda itemsizes: 16384 if itemsizes else 0
            graph = Mock()
            graph.scheduler.can_buffer_be_removed_through_fusion.return_value = (
                template_removed
            )
            reduction = Mock()
            reduction.is_reduction.return_value = True
            reduction.get_buffer_names.return_value = ["r"]
            read = Mock(spec=MemoryDep)
            read.name = "e"
            read.get_numel.return_value = 128 * (128 if reads_tile else 1)
            reduction.read_writes.reads = [read]
            # More epilogue nodes reading the same buffer.
            others = [
                Mock(
                    is_reduction=Mock(return_value=False),
                    get_buffer_names=Mock(return_value=[f"p{i}"]),
                    read_writes=Mock(reads=[read]),
                )
                for i in range(readers - 1)
            ]
            template_node = Mock()
            template_node.node.get_size.return_value = [128, 128]
            graph.try_get_buffer.return_value = Mock(
                get_size=Mock(return_value=[128, 128]),
                get_dtype=Mock(return_value=torch.bfloat16),
            )
            graph.sizevars = SizeVarAllocator()
            with (
                V.set_graph_handler(graph),
                patch(
                    "torch._inductor.select_algorithm.finished_after_kernel",
                    return_value=([], []),
                ),
                patch(
                    "torch._inductor.select_algorithm.template_reduction_axis",
                    return_value=1 if columns else 0,
                ),
            ):
                return list(
                    TritonTemplateKernel._tma_epilogue_accesses(
                        kernel, template_node, [reduction, *others]
                    )[which]
                )

        fp32, bf16 = 65536, 32768
        # Everything fits, so nothing pays the tl.store scratch.
        self.assertEqual(kept([("a", fp32), ("b", bf16)], [], 98304), ["a", "b"])
        # Once one output is plain, its layout scratch comes out of the budget,
        # which can change what else fits.
        self.assertEqual(kept([("a", fp32), ("b", bf16)], [], 98303), ["a"])
        self.assertEqual(kept([("a", fp32), ("b", bf16)], [], 70000), ["b"])
        self.assertEqual(kept([("a", fp32)], [4], 81919), [])
        # So does reading a full-tile input in the epilogue.
        self.assertEqual(kept([("a", fp32)], [], 81919, reads_tile=True), [])
        self.assertEqual(kept([("a", fp32)], [], 81920, reads_tile=True), ["a"])

        # Full-tile inputs are TMA-loaded largest first in what the kept TMA
        # stores leave, plus what autoWS frees from the operand ring.
        def tma_inputs(budget, ring_slack=0):
            return kept(
                [("a", fp32)],
                [],
                budget,
                reads_tile=True,
                tma_load=True,
                inputs=[("x", bf16), ("y", fp32)],
                ring_slack=ring_slack,
                which=1,
            )

        self.assertEqual(tma_inputs(81920), [])
        self.assertEqual(tma_inputs(81920 + bf16), ["x"])
        self.assertEqual(tma_inputs(81920 + fp32), ["y"])
        self.assertEqual(tma_inputs(81920, ring_slack=fp32 + bf16), ["y", "x"])
        # TMA-loaded inputs only take what the kept TMA stores leave.
        for readers in (1, 2):
            self.assertEqual(
                kept(
                    [("a", fp32)],
                    [],
                    81920,
                    reads_tile=True,
                    tma_load=True,
                    readers=readers,
                ),
                ["a"],
            )
        # A removed template output frees its staging, unless a column pass
        # keeps it, and the column pass stages a transposed subtile.
        self.assertEqual(kept([("a", fp32)], [], 40000, template_removed=True), ["a"])
        self.assertEqual(
            kept([("a", fp32)], [], 81920, template_removed=True, columns=True), ["a"]
        )
        self.assertEqual(
            kept([("a", fp32)], [], 81919, template_removed=True, columns=True), []
        )

    def test_operand_ring_slack(self):
        """autoWS can shorten a meta-WS template's operand ring to 2 copies,
        freeing the other stages' A and B tiles for epilogue staging."""

        def slack(num_stages, meta_ws=True, dtype=torch.bfloat16):
            kernel = Mock(
                meta={
                    "BLOCK_M": 128,
                    "BLOCK_N": 64,
                    "BLOCK_K": 64,
                    "USE_META_WS": meta_ws,
                },
                input_nodes=[Mock(get_dtype=Mock(return_value=dtype))] * 2,
                prefix_args=0,
                suffix_args=0,
                num_stages=num_stages,
            )
            return TritonTemplateKernel._operand_ring_slack(kernel)

        stage = (128 * 64 + 64 * 64) * 2
        self.assertEqual(slack(8), 6 * stage)
        self.assertEqual(slack(2), 0)
        self.assertEqual(slack(1), 0)
        self.assertEqual(slack(8, meta_ws=False), 0)
        self.assertEqual(slack(8, dtype=torch.float32), 12 * stage)

    def test_full_tile_epilogue_outputs(self):
        m, n = 64, 32
        layouts = {
            "full": ([m, n], [n, 1]),
            "padded_rows": ([m, n], [n + 8, 1]),
            "view_3d": ([4, 16, n], [16 * n, n, 1]),
            "size_1": ([m, 1, n], [n, n, 1]),
            "batched": ([2, m, n], [m * n, n, 1]),
            "transposed": ([m, n], [1, m]),
            "gap_between_batches": ([4, 16, n], [32 * n, n, 1]),
            "other_last_dim": ([n, m], [m, 1]),
            "row_result": ([m, 1], [1, 1]),
        }
        device = torch.device("cuda", 0)
        buffers = {
            name: Mock(
                get_layout=Mock(
                    return_value=ir.FixedLayout(device, torch.bfloat16, size, stride)
                )
            )
            for name, (size, stride) in layouts.items()
        }
        kernel = Mock(meta={"BLOCK_M": 32, "BLOCK_N": 32})
        kernel._staged_tile_elems = lambda: 32 * 32
        kernel._is_full_tile_tma_layout = lambda *args: (
            TritonTemplateKernel._is_full_tile_tma_layout(kernel, *args)
        )
        kernel.output_node.get_size.return_value = [sympy.Integer(m), sympy.Integer(n)]
        epilogue = Mock(get_buffer_names=Mock(return_value=list(layouts)))
        epilogue.is_reduction.return_value = False
        graph = Mock(get_buffer=lambda name: buffers[name])
        graph.scheduler.can_buffer_be_removed_through_fusion.return_value = False
        with (
            V.set_graph_handler(graph),
            patch("torch._inductor.select_algorithm.can_use_tma", return_value=True),
        ):
            outputs, plain = TritonTemplateKernel._full_tile_epilogue_outputs(
                kernel, Mock(), [epilogue]
            )
        # The transposed, gapped and [N, M] outputs hold the template output's
        # elements, so they're plain full-tile stores.
        self.assertEqual(plain, [2, 2, 2])
        self.assertEqual(
            outputs,
            [
                (name, 32 * 32 * 2)
                for name in ("full", "padded_rows", "view_3d", "size_1")
            ],
        )

    def test_tma_dim_fits_int32_guards_dynamic_size(self):
        """A dynamic TMA descriptor dim is guarded below 2**31; a size whose hint
        is past it, or an unbacked one, uses tl.store without a guard."""
        from torch._dynamo.source import ConstantSource
        from torch.fx.experimental.symbolic_shapes import DimDynamic, ShapeEnv

        shape_env = ShapeEnv()
        graph = Mock(sizevars=SizeVarAllocator(shape_env))

        def fits(size):
            with V.set_graph_handler(graph):
                return TritonTemplateKernel._tma_dim_fits_int32("buf1", size)

        def symbol(hint):
            return shape_env.create_symbol(
                hint, ConstantSource(f"m{hint}"), dynamic_dim=DimDynamic.DYNAMIC
            )

        m = symbol(4096)
        self.assertTrue(fits(m))
        self.assertIn(sympy.Lt(m, 2**31), [guard.expr for guard in shape_env.guards])
        num_guards = len(shape_env.guards)
        self.assertFalse(fits(symbol(2**31)))
        self.assertFalse(fits(shape_env.create_unbacked_symint().node.expr))
        self.assertTrue(fits(sympy.Integer(2**31 - 1)))
        self.assertFalse(fits(sympy.Integer(2**31)))
        self.assertEqual(len(shape_env.guards), num_guards)

    def test_nested_reduction_fuse_with_propagates_mempool(self):
        scheduler = object.__new__(Scheduler)
        node1 = self._mock_base_snode("node1")
        node2 = self._mock_base_snode("node2")
        other = self._mock_base_snode("other")
        grouped_node = self._mock_base_snode("grouped_node")
        stage = Mock()
        plan = Mock(nested_stage=stage)
        scheduler.node_to_mempool = {node2: (7, 0)}

        nested = object.__new__(FusedNestedReductions)
        nested.scheduler = scheduler
        nested.node1 = node1
        nested.node2 = node2
        with (
            patch.object(
                FusedNestedReductions,
                "_plan_append",
                return_value=(grouped_node, plan),
            ),
            patch.object(FusedNestedReductions, "__init__", return_value=None),
        ):
            FusedNestedReductions.fuse_with(nested, other)

        self.assertEqual(scheduler.node_to_mempool[grouped_node], (7, 0))

    def test_nested_reduction_append_requires_complete_domains(self):
        scheduler = Mock()
        nested = object.__new__(FusedNestedReductions)
        nested.scheduler = scheduler
        nested.node1 = self._mock_base_snode("parent")
        nested.node2 = self._mock_base_snode("grouped")
        nested.node2.get_operation_names.return_value = OrderedSet(["grouped"])

        first = self._mock_base_snode("first")
        second = self._mock_base_snode("second")
        other = self._mock_base_snode("other")
        other.get_nodes.return_value = [first, second]
        other.ancestors = OrderedSet(["grouped"])
        domains = ((first, NestedReduction.PointwiseDomain.REDUCED),)
        plan = Mock(nested_stage=Mock(pointwise_domains=domains))

        with patch.object(
            FusedNestedReductions,
            "_plan_append",
            return_value=(Mock(), plan),
        ):
            result = nested._plan_fusion_with(other)

        self.assertIsNone(result)

    @skipIfMPS  # MPS is filtered by _filter_nodes_for_combo_kernel_grouping
    @inductor_config.patch(combo_kernel_max_num_nodes=16)
    def test_combo_kernel_grouping_respects_mempool(self):
        scheduler = Mock()
        device = torch.device(GPU_TYPE, 0)
        pool_node1 = self._mock_base_snode("pool_node1", device)
        pool_node2 = self._mock_base_snode("pool_node2", device)
        default_node = self._mock_base_snode("default_node", device)
        other_pool_node = self._mock_base_snode("other_pool_node", device)
        scheduler._topological_sort_nodes.return_value = [
            [pool_node1, default_node, pool_node2, other_pool_node]
        ]
        scheduler.node_to_stream = {
            pool_node1: 0,
            pool_node2: 0,
            default_node: 0,
            other_pool_node: 0,
        }
        scheduler.get_node_stream.side_effect = scheduler.node_to_stream.__getitem__
        scheduler.node_to_mempool = {
            pool_node1: (7, 0),
            pool_node2: (7, 0),
            default_node: None,
            other_pool_node: (8, 0),
        }

        groups = ForeachKernelSchedulerNode._default_group_nodes_for_combo_kernels(
            scheduler
        )

        self.assertEqual(
            groups, [[pool_node1, pool_node2], [default_node], [other_pool_node]]
        )

    @xfailIfNoAcceleratorTriton
    @onlyCUDA
    def test_fusion_memory_guard_rejects_in_torch_compile(self, device):
        def fn(x, weight):
            early = torch.mm(torch.sin(x).sum(dim=0)[None, :], weight)
            late = torch.cos(x).sum(dim=0)
            return early, late

        x = torch.testing.make_tensor((1, 4096), device=device, dtype=torch.bool)
        weight = torch.testing.make_tensor(
            (4096, 1), device=device, dtype=torch.float32
        )

        def compile_and_measure(increase_gb, pct_threshold):
            torch._dynamo.reset()
            metrics.reset()
            final_peaks = []
            original_fuse_nodes = Scheduler.fuse_nodes

            def fuse_nodes_and_record(scheduler, nodes):
                nodes = original_fuse_nodes(scheduler, nodes)
                buffer_to_step = {
                    name: step
                    for step, node in enumerate(nodes)
                    for name in node.get_buffer_names()
                }
                for step, node in enumerate(nodes):
                    for dep in node.unmet_dependencies:
                        if dep.name in buffer_to_step:
                            self.assertLessEqual(buffer_to_step[dep.name], step)
                graph_inputs = OrderedSet(V.graph.graph_inputs.keys())
                graph_outputs = OrderedSet(V.graph.get_output_names())
                freeable = inductor_memory.get_freeable_input_buf(nodes, graph_inputs)
                inductor_memory.assign_memory_planning_info_for_scheduler_buffers(
                    nodes, scheduler.name_to_buf
                )
                inductor_memory.assign_memory_planning_info_for_scheduler_nodes(
                    nodes,
                    scheduler.name_to_fused_node,
                    scheduler.name_to_buf,
                    freeable,
                )
                peak, _ = inductor_memory.estimate_peak_memory(
                    nodes, freeable, graph_outputs
                )
                final_peaks.append(peak)
                return nodes

            with patch.object(Scheduler, "fuse_nodes", fuse_nodes_and_record):
                compiled = torch.compile(
                    fn,
                    backend="inductor",
                    fullgraph=True,
                    options={
                        "fx_graph_cache": False,
                        "reorder_for_peak_memory": False,
                        "fusion_memory_timeline_peak_memory_increase_gb": increase_gb,
                        "fusion_memory_timeline_peak_memory_pct_threshold": pct_threshold,
                    },
                )
                self.assertEqual(compiled(x, weight), fn(x, weight))

            self.assertEqual(len(final_peaks), 1)
            return metrics.generated_kernel_count, final_peaks[0]

        unrestricted_count, unrestricted_peak = compile_and_measure(None, None)
        guarded_count, guarded_peak = compile_and_measure(0.0, None)

        self.assertEqual(unrestricted_count, 1)
        self.assertEqual(guarded_count, 2)
        self.assertLess(guarded_peak, unrestricted_peak)
        self.assertEqual(compile_and_measure(1000.0, None)[0], 1)
        self.assertEqual(compile_and_measure(None, 1000.0)[0], 1)
        self.assertEqual(compile_and_measure(1000.0, 0.0)[0], 2)

    @xfailIfNoAcceleratorTriton
    @onlyCUDA
    def test_fusion_memory_guard_foreach(self, device):
        def fn(a, b):
            values = torch._foreach_abs([a, b])
            return values, torch._foreach_sqrt(values)

        args = (
            torch.testing.make_tensor((10, 10), device=device, dtype=torch.float32),
            torch.testing.make_tensor((20, 20), device=device, dtype=torch.float32),
        )
        expected = fn(*args)
        compiled = torch.compile(
            fn,
            fullgraph=True,
            options={
                "fx_graph_cache": False,
                "fusion_memory_timeline_peak_memory_increase_gb": 1000.0,
            },
        )
        self.assertEqual(compiled(*args), expected)

    def test_fusion_memory_update_resolves_retired_consumer(self):
        scheduler = object.__new__(Scheduler)
        d = self._mock_base_snode("d")
        a = self._mock_base_snode("a")
        b = self._mock_base_snode("b")
        e = self._mock_base_snode("e")
        a1 = self._mock_base_snode("a1")
        a2 = self._mock_base_snode("a2")
        c = self._mock_base_snode("c")
        f = self._mock_base_snode("f")

        a.get_first_name.return_value = "a1"
        a.get_nodes.return_value = [a1, a2]
        c.get_first_name.return_value = "a1"
        c.get_nodes.return_value = [a1, a2, b]

        c_output = Mock()
        c_output.get_name.return_value = "c_out"
        c_output.mpi_buffer = inductor_memory.MemoryPlanningInfoForBuffer(
            size_alloc=8,
            size_free=8,
            succ_nodes=OrderedSet([e, f]),
            succ_nodes_for_ordering=OrderedSet([e, f]),
        )
        c.get_buffer_names.return_value = OrderedSet(["c_out"])
        c.get_outputs.return_value = (c_output,)

        input_buffer = inductor_memory.FreeableInputBuffer(
            "input",
            inductor_memory.MemoryPlanningInfoForBuffer(
                size_free=100,
                succ_nodes=OrderedSet([a]),
                succ_nodes_for_ordering=OrderedSet([a]),
            ),
        )
        c.mpi_node = inductor_memory.MemoryPlanningInfoForNode(
            pred_buffers=OrderedSet([input_buffer])
        )

        for node in (d, e):
            node.get_outputs.return_value = ()
            node.mpi_node = inductor_memory.MemoryPlanningInfoForNode()
        d.unmet_dependencies = OrderedSet()
        e.unmet_dependencies = OrderedSet([MemoryDep("c_out", sympy.S.Zero, (), ())])
        c.unmet_dependencies = OrderedSet()

        scheduler.name_to_fused_node = {
            "d": d,
            "a1": c,
            "a2": c,
            "b": c,
            "e": e,
            "f": f,
        }
        state = FusionMemoryState(
            nodes=[d, c, None, e, f],
            graph_outputs=OrderedSet(),
            node_to_idx={d: 0, a: 1, b: 1, c: 1, a1: 1, a2: 1, e: 3, f: 4},
            baseline_peak=108,
            baseline_live_before=[100, 100, 8, 8, 8, 0],
            baseline_live_after=[100, 8, 8, 8, 0],
            peak_limit=108,
        )

        update = scheduler._fusion_memory_update(state, d, e)

        self.assertIsNotNone(update)
        self.assertEqual(update.live_before[-1], 8)

        state.baseline_live_before[4] = 9
        scheduler._fusion_memory_state = state
        scheduler._fusion_memory_guard_disabled = False
        with patch("torch._logging.warning_once") as warning_once:
            can_fuse, update = scheduler._can_fuse_peak_memory_check(state, d, e)

        self.assertTrue(can_fuse)
        self.assertIsNone(update)
        self.assertTrue(scheduler._fusion_memory_guard_disabled)
        self.assertIsNone(scheduler._fusion_memory_state)
        warning_once.assert_called_once()

    def test_possible_fusions_defer_cycle_check(self):
        scheduler = object.__new__(Scheduler)
        node1 = self._mock_base_snode("node1")
        node2 = self._mock_base_snode("node2")
        node1.used_buffer_names.return_value = OrderedSet(["buf"])
        node2.used_buffer_names.return_value = OrderedSet(["buf"])

        scheduler.name_to_fused_node = {"node1": node1, "node2": node2}
        scheduler._fusion_memory_state = None
        scheduler._loop_mutation_trackers = []
        scheduler._template_reduction_deferral_on = False
        scheduler._can_fuse_impl = Mock(return_value=True)
        scheduler.will_fusion_create_cycle = Mock(return_value=True)
        scheduler.unfusable_node = Mock(return_value=False)
        scheduler.get_possible_fusions_with_highest_priority = Mock(
            side_effect=lambda fusions: fusions
        )
        scheduler.score_fusion_key = Mock(return_value=(0,))

        with inductor_config.patch(aggressive_fusion=False):
            possible = scheduler.get_possible_fusions([node1, node2], False)

        self.assertEqual(possible, [(node1, node2)])
        scheduler.will_fusion_create_cycle.assert_not_called()
        speedup = Mock(return_value=True)
        self.assertFalse(
            scheduler.fuse_if_speedup(node1, node2, speedup, OrderedSet([node1, node2]))
        )
        scheduler.will_fusion_create_cycle.assert_called_once_with(node1, node2)
        speedup.assert_not_called()

        scheduler._fusion_memory_state = Mock()
        scheduler.will_fusion_create_cycle.reset_mock()
        self.assertFalse(scheduler.can_fuse(node1, node2))
        scheduler.will_fusion_create_cycle.assert_called_once_with(node1, node2)

    def test_snode_args_kwargs_removes_filled_positional_kwargs(self):
        snode = Mock()
        snode.node = Mock()
        snode.node.inputs = [torch.empty(2, 2), torch.empty(2, 2)]
        snode.node.constant_args = ()
        snode.node.kwargs = {"out_dtype": torch.float16}
        snode.node.op_overload = torch.ops.aten.mm.dtype_out
        snode.node.fill_non_provided_args.side_effect = lambda args, kwargs: [
            *args,
            kwargs["out_dtype"],
        ]

        args, kwargs = snode_args_kwargs(snode)

        self.assertEqual(args[2], torch.float16)
        self.assertEqual(kwargs, {})

    def test_snode_args_kwargs_preserves_keyword_only_kwargs(self):
        snode = Mock()
        snode.node = Mock()
        snode.node.inputs = [
            torch.empty(2, 2),
            torch.empty(2, 2),
            torch.empty(2, 2),
        ]
        snode.node.constant_args = ()
        snode.node.kwargs = {"alpha": 2}
        snode.node.op_overload = torch.ops.aten.addmm.out
        snode.node.fill_non_provided_args.side_effect = lambda args, kwargs: args

        args, kwargs = snode_args_kwargs(snode)

        self.assertEqual(len(args), 3)
        self.assertEqual(kwargs, {"alpha": 2})

    def test_snode_args_kwargs_unflattens_fallback_kernel_args(self):
        node = object.__new__(ir.FallbackKernel)
        node.inputs = [torch.empty(2, 3), torch.empty(2, 3)]
        node.constant_args = (1,)
        node.kwargs = {}
        node.op_overload = torch.ops.aten.cat.default
        node.unflatten_args = lambda tensor_args, constant_args: (
            [list(tensor_args)],
            {"dim": constant_args[0]},
        )
        node.fill_non_provided_args = lambda args, kwargs: [*args, kwargs["dim"]]
        snode = Mock()
        snode.node = node

        args, kwargs = snode_args_kwargs(snode)

        self.assertEqual([tuple(t.shape) for t in args[0]], [(2, 3), (2, 3)])
        self.assertEqual(args[1], 1)
        self.assertEqual(kwargs, {})

    def test_sub_parent_resolver_rejects_inconsistent_name_contract(self):
        d0 = sympy.Symbol("d0", integer=True)
        access = MemoryDep("buf0", d0, (d0,), (sympy.Integer(16),))
        direct = SubParentAccessRelation((access,), access, None, False)
        lane = SubParentAccessRelation((access,), access, 0, False)
        other_lane = SubParentAccessRelation((access,), access, 1, False)
        required = SubParentAccessRelation((access,), access, 0, True)
        other_source = MemoryDep("buf0", d0 + 1, (d0,), (sympy.Integer(16),))
        other = SubParentAccessRelation((other_source,), access, 0, False)
        with V.set_graph_handler(Mock(sizevars=SizeVarAllocator())):
            with self.assertRaisesRegex(AssertionError, "mixed direct and lane"):
                self._make_sub_parent_value_resolver((direct, lane))
            with self.assertRaisesRegex(
                AssertionError, "consumer access has multiple lanes"
            ):
                self._make_sub_parent_value_resolver((lane, other_lane))
            with self.assertRaisesRegex(AssertionError, "mixed source roles"):
                self._make_sub_parent_value_resolver((lane, required))
            with self.assertRaisesRegex(AssertionError, "mixed source accesses"):
                self._make_sub_parent_value_resolver((lane, other))

    def test_sub_parent_resolver_uses_planned_lane_set(self):
        d0 = sympy.Symbol("d0", integer=True, nonnegative=True)
        source = MemoryDep("buf0", d0, (d0,), (sympy.Integer(16),))
        relations = tuple(
            SubParentAccessRelation(
                (source,),
                MemoryDep("buf0", 4 * d0 + lane, (d0,), (sympy.Integer(4),)),
                lane,
                True,
            )
            for lane in (0, 2)
        )
        kernel = Mock(_load_mask=None, _load_other=None)
        kernel.cse.contains_value.return_value = True
        with V.set_graph_handler(Mock(sizevars=SizeVarAllocator())):
            resolver = self._make_sub_parent_value_resolver(
                relations,
                kernel=kernel,
                family=Mock(lane_index_subs={}, lane_source_sizes=()),
                factor=4,
            )
            source_value = Mock(shape=("X", "PARENT"))
            lane_values = tuple(Mock() for _ in range(4))
            resolver._values = {"buf0": [source_value]}
            resolver._materialize = Mock(return_value=lane_values)
            self.assertIs(resolver.resolve_load("buf0", 4 * d0), lane_values[0])
            self.assertIs(resolver.resolve_load("buf0", 4 * d0 + 2), lane_values[2])
            with self.assertRaisesRegex(AssertionError, "unplanned lane 1"):
                resolver.resolve_load("buf0", 4 * d0 + 1)

    def test_sub_parent_source_capture_is_role_aware(self):
        d0 = sympy.Symbol("d0", integer=True)
        external = MemoryDep("external", d0, (d0,), (sympy.Integer(16),))
        internal = MemoryDep("internal", d0, (d0,), (sympy.Integer(16),))
        relations = (
            SubParentAccessRelation((external,), external, None, False),
            SubParentAccessRelation((internal,), internal, None, True),
        )
        kernel = Mock(_load_mask=None, _load_other=None)
        resolver = self._make_sub_parent_value_resolver(
            relations,
            kernel=kernel,
        )
        external_parent = Mock(shape=("X", "PARENT"))
        external_group = Mock(shape=("X", "GROUP"))
        external_replacement = Mock(shape=("X", "PARENT"))
        internal_store = Mock(shape=("X", "GROUP"))
        internal_replay = Mock(shape=("X", "GROUP"))

        resolver._record("external", external_parent, store=False)
        resolver._record("external", external_group, store=False)
        resolver._record("external", Mock(shape=("X", "STORE")), store=True)
        resolver._record("internal", Mock(shape=("X", "LOAD")), store=False)
        resolver._record("unplanned", Mock(shape=("X", "OTHER")), store=False)
        self.assertEqual(
            resolver._values,
            {"external": OrderedSet([external_parent, external_group])},
        )

        resolver._record("external", external_replacement, store=False)
        resolver._record("internal", internal_store, store=True)
        self.assertEqual(
            resolver._values["external"],
            OrderedSet([external_parent, external_group, external_replacement]),
        )
        self.assertEqual(resolver._values["internal"], OrderedSet([internal_store]))
        resolver._materialized[internal_store] = Mock()
        resolver._record("internal", internal_replay, store=True)
        self.assertEqual(resolver._values["internal"], OrderedSet([internal_replay]))
        self.assertNotIn(internal_store, resolver._materialized)

        materialized = Mock()
        resolver._kernel.cse.contains_value.return_value = True
        resolver._materialize = Mock(side_effect=(None, materialized))
        self.assertIs(resolver.resolve_load("external", sympy.Integer(0)), materialized)

    def test_sub_parent_required_source_must_remain_live(self):
        d0 = sympy.Symbol("d0", integer=True)
        access = MemoryDep("buf0", d0, (d0,), (sympy.Integer(16),))
        relation = SubParentAccessRelation((access,), access, None, True)
        kernel = Mock(_load_mask=None, _load_other=None)
        kernel.cse.contains_value.return_value = False
        resolver = self._make_sub_parent_value_resolver(
            (relation,),
            kernel=kernel,
        )

        with self.assertRaisesRegex(AssertionError, "lost required .*source 'buf0'"):
            resolver.resolve_load("buf0", sympy.Integer(0))
        resolver._values = {"buf0": [Mock(shape=("X", "GROUP"))]}
        with self.assertRaisesRegex(AssertionError, "lost required .*source 'buf0'"):
            resolver.check_sources((relation,))

    def test_sub_parent_resolver_uses_masked_load_ownership(self):
        d0 = sympy.Symbol("d0", integer=True)
        graph_handler = Mock(sizevars=SizeVarAllocator())
        with V.set_graph_handler(graph_handler):
            access = MemoryDep("buf0", d0, (d0,), (sympy.Integer(16),)).normalize()
        relation = SubParentAccessRelation((access,), access, None, False)
        value = Mock()
        resolver = self._make_sub_parent_value_resolver(
            (relation,),
            kernel=Mock(_load_mask="source_mask", _load_other=0.0),
        )
        resolver._inner.load.return_value = value
        with V.set_graph_handler(graph_handler):
            self.assertIs(resolver.load("buf0", sympy.Integer(0)), value)
        self.assertEqual(resolver._values, {})

        resolver._values["buf0"] = [value]
        resolver._kernel.cse.contains_value.return_value = True
        resolver._kernel._load_mask = "consumer_mask"
        resolver._kernel._load_other = None
        (resolved,) = resolver.resolve_sources("buf0")
        self.assertIs(resolved, value)

        resolver._kernel._load_other = 7.0
        self.assertEqual(resolver.resolve_sources("buf0"), ())

    def test_sub_parent_external_fallback_and_atomic_store(self):
        resolver = Mock()
        resolver.is_planned.return_value = True
        resolver.resolve_load.return_value = None
        family = Mock()
        family.remap_index.return_value = sympy.Integer(7)
        family.ensure_active.return_value = contextlib.nullcontext()
        value = Mock(use_count=1)
        kernel = Mock(num_load=0)
        kernel.cse.invalidated_stores = OrderedSet()
        kernel.load.return_value = value
        inner = Mock()
        handler = _PointwiseRemapHandler(
            inner,
            kernel,
            family=family,
            value_resolver=resolver,
        )

        self.assertIs(handler.load("buf0", sympy.Integer(3)), value)
        resolver.resolve_load.assert_called_once_with("buf0", sympy.Integer(3))
        inner.load.assert_not_called()
        kernel.load.assert_called_once_with("buf0", sympy.Integer(7))
        resolver = object.__new__(_SubParentValueResolver)
        resolver._record = Mock()
        resolver._inner = Mock()
        for mode in ("atomic_add", "atomic_xchg", "tma"):
            resolver.store("buf0", sympy.Integer(0), Mock(), mode)
        resolver._record.assert_not_called()

    def test_group_width_equal_to_child_width_is_direct(self):
        x_tree, r_tree = Mock(), Mock()
        layout = _GroupedReductionLayout(x_tree, r_tree, sympy.Integer(2), True)
        value = Mock(dtype=torch.float32, shape=("X", "CHILD"))
        family = Mock()
        kernel = Mock()

        with (
            patch.object(_GroupedReductionLayout, "child_block", return_value="CHILD"),
            patch.object(
                _GroupedReductionLayout,
                "num_groups_str",
                new_callable=PropertyMock,
                return_value="CHILD",
            ),
        ):
            result = layout.materialize_value_at_sub_parent_resolution(
                kernel, family, 2, value
            )

        self.assertIs(result, value)
        family.set_value_masks.assert_called_once_with(kernel, (value,))
        kernel.emit_broadcast_via_reshape.assert_not_called()

    @parametrize(
        "load_mask,parent_lanes,shape,returns_raw",
        (
            (None, None, ("XBLOCK", "GROUP"), True),
            ("mask", None, ("XBLOCK", "GROUP"), False),
            (None, frozenset({0}), ("XBLOCK", "GROUP"), False),
            (None, None, ("XBLOCK", "CHILD"), False),
            (None, None, None, False),
        ),
    )
    def test_sub_parent_group_width_raw_resolution(
        self, load_mask, parent_lanes, shape, returns_raw
    ):
        source = CSEVariable(
            "source", ValueRanges.unknown(), torch.float32, shape=shape
        )
        child = CSEVariable(
            "child", ValueRanges.unknown(), torch.float32, shape=("XBLOCK", "CHILD")
        )
        resolver = object.__new__(_SubParentValueResolver)
        resolver._contracts = {
            "buf0": Mock(parent_lanes=parent_lanes, source_is_internal=False)
        }
        resolver._kernel = Mock(_load_mask=load_mask)
        resolver._layout = Mock(num_groups_str="GROUP")
        resolver._layout.parent_dim.side_effect = (
            lambda candidate: None if candidate is None else str(candidate[-1])
        )
        resolver._layout.child_block.return_value = "CHILD"
        resolver._sub_parent_factor = 2
        resolver.resolve_sources = Mock(return_value=(source,))
        resolver.materialize_source = Mock(return_value=child)

        result = resolver.resolve_load("buf0", sympy.Integer(0))

        self.assertIs(result, source if returns_raw else child)
        if returns_raw:
            resolver.materialize_source.assert_not_called()
        else:
            resolver.materialize_source.assert_called_once_with(
                "buf0", source, sympy.Integer(0)
            )

        resolver._layout.child_block.return_value = "GROUP"
        self.assertFalse(resolver.is_group_width_shape(("XBLOCK", "GROUP")))

    def test_sub_parent_group_width_materialization_boundaries(self):
        group_shape = ("XBLOCK", "GROUP")
        child_shape = ("XBLOCK", "CHILD")
        group = CSEVariable(
            "group", ValueRanges.unknown(), torch.float32, shape=group_shape
        )
        group_product = CSEVariable(
            "group_product", ValueRanges.unknown(), torch.float32, shape=group_shape
        )
        scalar = CSEVariable(
            "scalar", ValueRanges.unknown(), torch.float32, shape=(1, 1)
        )
        fp8 = CSEVariable(
            "fp8", ValueRanges.unknown(), torch.float8_e4m3fn, shape=group_shape
        )
        decoded = CSEVariable(
            "decoded", ValueRanges.unknown(), torch.float32, shape=group_shape
        )
        child = CSEVariable(
            "child", ValueRanges.unknown(), torch.float16, shape=child_shape
        )
        resolver = Mock()
        resolver.is_group_width_shape.side_effect = lambda shape: shape == group_shape
        resolver.materialize_group_width.side_effect = (
            lambda value: child if value is group else value
        )
        family = Mock()
        family.remap_index.return_value = sympy.Integer(7)
        family.ensure_active.return_value = contextlib.nullcontext()
        inner = Mock()
        handler = _PointwiseRemapHandler(
            inner,
            Mock(),
            family=family,
            value_resolver=resolver,
        )

        operation_result = Mock()
        inner.rand.return_value = operation_result
        self.assertIs(handler.rand(scalar, group), operation_result)
        self.assertEqual(resolver.materialize_group_width.call_count, 2)
        resolver.materialize_group_width.assert_any_call(group)
        inner.rand.assert_called_once_with(scalar, child)

        resolver.materialize_group_width.reset_mock()
        inner.abs.return_value = group_product
        self.assertIs(handler.abs(group), group_product)
        resolver.materialize_group_width.assert_not_called()
        inner.abs.assert_called_once_with(group)

        resolver.materialize_group_width.reset_mock()
        handler.store("buf0", sympy.Integer(3), group)
        resolver.materialize_group_width.assert_called_once_with(group)
        inner.store.assert_called_once_with("buf0", sympy.Integer(7), child, mode=None)

        resolver.materialize_group_width.reset_mock()

        body = Mock(return_value=group)
        body.graph = object()
        inner.masked.side_effect = lambda mask, callback, other: callback()
        self.assertIs(handler.masked(child, body, 0.0), child)
        masked_body = inner.masked.call_args.args[1]
        self.assertIs(masked_body.graph, body.graph)
        resolver.materialize_group_width.assert_any_call(group)

        resolver.materialize_group_width.reset_mock()
        inner.mul.return_value = group_product
        self.assertIs(handler.mul(group, 2.0), group_product)
        resolver.materialize_group_width.assert_not_called()
        inner.mul.assert_called_once_with(group, 2.0)

        inner.reciprocal.return_value = group_product
        self.assertIs(handler.reciprocal(group), group_product)
        resolver.materialize_group_width.assert_not_called()
        inner.reciprocal.assert_called_once_with(group)

        inner.truediv.return_value = group_product
        self.assertIs(handler.truediv(scalar, group), group_product)
        resolver.materialize_group_width.assert_not_called()
        inner.truediv.assert_called_once_with(scalar, group)

        inner.mul.reset_mock()
        inner.mul.return_value = child
        self.assertIs(handler.mul(group, child), child)
        resolver.materialize_group_width.assert_any_call(group)
        inner.mul.assert_called_once_with(child, child)

        resolver.materialize_group_width.reset_mock()
        inner.to_dtype.return_value = fp8
        self.assertIs(
            handler.to_dtype(group, torch.float8_e4m3fn, torch.float32, False), fp8
        )
        inner.to_dtype.assert_called_once_with(
            group, torch.float8_e4m3fn, torch.float32, False
        )
        resolver.materialize_group_width.assert_not_called()

        inner.to_dtype.reset_mock()
        inner.to_dtype.return_value = decoded
        self.assertIs(
            handler.to_dtype(fp8, torch.float32, torch.float8_e4m3fn, False), decoded
        )
        resolver.materialize_group_width.assert_not_called()

        inner.to_dtype.reset_mock()
        inner.to_dtype.return_value = child
        with self.assertRaisesRegex(AssertionError, "did not preserve group width"):
            handler.to_dtype(group, torch.float16)
        resolver.materialize_group_width.assert_not_called()

    @parametrize("loop_ordering", [False, True])
    def test_fusable_read_and_write_requires_exact_index_match(self, loop_ordering):
        d0, d1, d2 = sympy.symbols("d0 d1 d2", integer=True, nonnegative=True)
        w0, w1 = sympy.symbols("w0 w1", integer=True, nonnegative=True)
        scheduler = Scheduler.__new__(Scheduler)

        # Gapped (stride 33 across a 32 wide dim) so loop merging cannot
        # collapse these deps and hide which branch accepted them.
        gapped = MemoryDep("buf", 33 * d0 + d1, (d0, d1), (128, 32))
        extended = MemoryDep("buf", 33 * d0 + d1, (d0, d1, d2), (128, 32, 7))
        narrowed = MemoryDep("buf", 33 * d0 + d1, (d0, d1), (64, 32))
        renamed = MemoryDep("buf", 33 * w0 + w1, (w0, w1), (128, 32))
        simple_write = MemoryDep("buf", w0, (w0,), (16,))
        equivalent_only = MemoryDep("buf", d1, (d0, d1), (1024, 16))
        non_equivalent = MemoryDep("buf", d0 + d1, (d0, d1), (2, 2))
        aliased_write = MemoryDep("buf", w0 + w1, (w0, w1), (2, 2))
        quotient_write = MemoryDep("buf", 32 * w0 + w1, (w0, w1), (128, 32))
        quotient = MemoryDep("buf", 32 * d0 + FloorDiv(d1, 128), (d0, d1), (128, 4096))
        quotient_tail = MemoryDep("buf", quotient.index + d1, (d0, d1), (128, 4096))
        s0, s1 = sympy.symbols("s0 s1", integer=True, positive=True)
        dense_read = MemoryDep("buf", s1 * d0 + d1, (d0, d1), (s0, s1))
        dense_write = MemoryDep("buf", s1 * w0 + w1, (w0, w1), (s0, s1))

        graph = Mock(sizevars=SizeVarAllocator())
        with (
            V.set_graph_handler(graph),
            inductor_config.patch(loop_ordering_after_fusion=loop_ordering),
        ):
            # _same_index_with_prefix_size: identical index, and read sizes
            # that cover the write sizes as a prefix.
            self.assertTrue(scheduler.fusable_read_and_write(gapped, gapped))
            self.assertTrue(scheduler.fusable_read_and_write(extended, gapped))
            self.assertFalse(scheduler.fusable_read_and_write(narrowed, gapped))
            # Normalization drops the unused d2 loop and canonicalizes symbols.
            self.assertEqual(
                scheduler.fusable_read_and_write(extended, renamed),
                loop_ordering,
            )
            self.assertFalse(
                scheduler.fusable_read_and_write(equivalent_only, simple_write)
            )
            self.assertTrue(
                scheduler._fusable_read_after_index_equivalence(
                    equivalent_only, simple_write
                )
            )
            self.assertFalse(
                scheduler._fusable_read_after_index_equivalence(
                    non_equivalent, aliased_write
                )
            )
            self.assertTrue(
                scheduler._fusable_read_after_index_equivalence(dense_read, dense_write)
            )
            self.assertTrue(
                scheduler._fusable_read_after_index_equivalence(
                    quotient, quotient_write
                )
            )
            self.assertFalse(
                scheduler._fusable_read_after_index_equivalence(
                    quotient_tail, quotient_write
                )
            )

    def test_sub_parent_broadcast_access_relation_frame_contract(self):
        s0, s1 = sympy.symbols("s0 s1", integer=True, nonnegative=True)
        d0, d1, d2 = sympy.symbols("d0 d1 d2", integer=True, nonnegative=True)
        source = MemoryDep("buf", 4 * s0 + s1, (s0, s1), (2, 4))
        good = MemoryDep("buf", 4 * d0 + d1, (d0, d1), (2, 4))
        used_extra_axis = MemoryDep(
            "buf", 8 * d0 + 2 * d1 + d2, (d0, d1, d2), (2, 4, 2)
        )
        regrouped = MemoryDep("buf", 2 * d0 + d1, (d0, d1), (4, 2))

        source_node = Mock()
        source_node.read_writes.writes = OrderedSet([source])
        graph = Mock(sizevars=SizeVarAllocator())
        with V.set_graph_handler(graph):
            for read, expected in (
                (good, True),
                (used_extra_axis, False),
                (regrouped, False),
            ):
                consumer_node = Mock()
                consumer_node.read_writes.reads = OrderedSet([read])
                relation = NestedReduction._sub_parent_broadcast_access_relations(
                    (source_node,), (consumer_node,), OrderedSet(["buf"])
                )
                self.assertEqual(relation is not None, expected)

            source_node.read_writes.writes = OrderedSet([source.normalize()])
            consumer_node.read_writes.reads = OrderedSet([regrouped.normalize()])
            self.assertIsNotNone(
                NestedReduction._sub_parent_broadcast_access_relations(
                    (source_node,), (consumer_node,), OrderedSet(["buf"])
                )
            )

            source_node.read_writes.writes.add(
                MemoryDep("buf", 4 * s0 + s1 + 1, (s0, s1), (2, 4))
            )
            self.assertIsNone(
                NestedReduction._sub_parent_broadcast_access_relations(
                    (source_node,), (consumer_node,), OrderedSet(["buf"])
                )
            )

            source_node.read_writes.writes = OrderedSet([source])
            consumer_node.read_writes.reads = OrderedSet([StarDep("buf")])
            self.assertIsNone(
                NestedReduction._sub_parent_broadcast_access_relations(
                    (source_node,), (consumer_node,), OrderedSet(["buf"])
                )
            )

    def test_sub_parent_internal_access_relation_preserves_emission_frame(self):
        s0, s1 = sympy.symbols("s0 s1", integer=True, nonnegative=True)
        d0, d1 = sympy.symbols("d0 d1", integer=True, nonnegative=True)

        def node(*, reads=(), writes=()):
            result = Mock()
            result.read_writes.reads = OrderedSet(reads)
            result.read_writes.writes = OrderedSet(writes)
            return result

        def group(output_lanes, *nodes):
            return SubParentOutputGroup(output_lanes=output_lanes, nodes=nodes)

        def relations(*groups):
            return NestedReduction._sub_parent_internal_access_relations(groups)

        source = MemoryDep("same", 4 * s0 + s1, (s0, s1), (2, 4))
        flattened = MemoryDep("same", d0, (d0,), (8,))
        broadcast_source = MemoryDep("cross", s0, (s0,), (8,))
        broadcast_read = MemoryDep("cross", d0, (d0, d1), (8, 3))
        graph = Mock(sizevars=SizeVarAllocator())
        with V.set_graph_handler(graph):
            same_group = relations(
                group(1, node(writes=(source,)), node(reads=(flattened,)))
            )
            self.assertIsNotNone(same_group)

            cross_group = relations(
                group(1, node(writes=(broadcast_source,))),
                group(3, node(reads=(broadcast_read,))),
            )
            self.assertIsNotNone(cross_group)

            wrong_frame = relations(
                group(1, node(writes=(source,))),
                group(3, node(reads=(flattened,))),
            )
            self.assertIsNone(wrong_frame)

            duplicate_writer = relations(
                group(
                    1,
                    node(writes=(source,)),
                    node(writes=(source,)),
                    node(reads=(flattened,)),
                )
            )
            self.assertIsNone(duplicate_writer)

            consumer_before_writer = relations(
                group(1, node(reads=(broadcast_read,))),
                group(3, node(writes=(broadcast_source,))),
            )
            self.assertIsNone(consumer_before_writer)

            self.assertIsNone(
                relations(
                    group(
                        1,
                        node(reads=(flattened,)),
                        node(writes=(source,)),
                    )
                )
            )

    def test_group_sub_parent_epilogue_nodes(self):
        first, second, third = Mock(), Mock(), Mock()
        self.assertEqual(
            NestedReduction._group_sub_parent_epilogue_nodes(
                (
                    SubParentEpilogueCandidate(first, 4, 1),
                    SubParentEpilogueCandidate(second, 4, 3),
                    SubParentEpilogueCandidate(third, 4, 3),
                )
            ),
            SubParentEpilogueGrouping(
                factor=4,
                output_groups=(
                    SubParentOutputGroup(1, (first,)),
                    SubParentOutputGroup(3, (second, third)),
                ),
            ),
        )
        self.assertIsNone(
            NestedReduction._group_sub_parent_epilogue_nodes(
                (
                    SubParentEpilogueCandidate(first, 2, 1),
                    SubParentEpilogueCandidate(second, 4, 3),
                )
            )
        )
        self.assertIsNone(
            NestedReduction._group_sub_parent_epilogue_nodes(
                (
                    SubParentEpilogueCandidate(first, 4, 3),
                    SubParentEpilogueCandidate(second, 4, 1),
                )
            )
        )

    @parametrize("extra_dep", [None, "memory", "star", "weak"])
    def test_planned_dependency_matches_only_relax_memory_deps(self, extra_dep):
        read_var, write_var = sympy.symbols(
            "read_var write_var", integer=True, nonnegative=True
        )
        read = MemoryDep("buf", read_var + 1, (read_var,), (4,))
        write = MemoryDep("buf", write_var, (write_var,), (4,))
        deps = OrderedSet([read])
        if extra_dep == "memory":
            deps.add(MemoryDep("buf", read_var + 2, (read_var,), (4,)))
        elif extra_dep == "star":
            deps.add(StarDep("buf"))
        elif extra_dep == "weak":
            deps.add(WeakDep("buf", "mutated"))

        producer = Mock()
        producer.get_name.return_value = "producer"
        producer.get_buffer_names.return_value = OrderedSet(["buf"])
        producer.get_operation_names.return_value = OrderedSet()
        producer.read_writes.writes = OrderedSet([write])
        consumer = Mock()
        consumer.get_name.return_value = "consumer"
        consumer.unmet_dependencies = deps
        consumer.read_writes.writes = OrderedSet()

        scheduler = Scheduler.__new__(Scheduler)
        scheduler.mutation_renames = {}
        scheduler.fusable_weak_dep = Mock(return_value=False)
        scheduler.name_to_buf = {}
        scheduler.name_to_fused_node = {}

        self.assertFalse(scheduler.can_fuse_vertical(producer, consumer))
        self.assertEqual(
            scheduler._can_fuse_vertical_impl(
                producer,
                consumer,
                (MemoryDepMatch(write, read),),
            ),
            extra_dep is None,
        )

    @parametrize(
        "write_kind,planned_name",
        (("dense", "buf"), ("alias", "buf"), ("dense", "other"), ("pitched", "buf")),
    )
    def test_nested_dependency_matches_require_injective_producer(
        self, write_kind, planned_name
    ):
        d0, d1 = sympy.symbols("d0 d1", integer=True, nonnegative=True)
        index = {"dense": 2 * d0 + d1, "alias": d0 + d1, "pitched": 4 * d0 + d1}[
            write_kind
        ]
        write = MemoryDep("buf", index, (d0, d1), (2, 2))
        read = (
            MemoryDep("buf", 4 * d0, (d0,), (2,))
            if write_kind == "pitched"
            else MemoryDep("buf", d0 + 1, (d0,), (4,))
        )
        planned_write = write.rename({"buf": planned_name})
        planned_read = read.rename({"buf": planned_name})
        producer = Mock()
        producer.get_buffer_names.return_value = OrderedSet(["buf"])
        producer.read_writes.writes = OrderedSet([write])
        consumer = Mock()
        consumer.read_writes.reads = OrderedSet([read])
        consumer.unmet_dependencies = OrderedSet([read])
        relation = SubParentAccessRelation((planned_write,), planned_read, None, True)
        plan = Mock(
            requires_persistent=False,
            nested_stage=None,
            sub_parent_stages=(
                Mock(access_relations=(relation,), epilogue_nodes=(consumer,)),
            ),
        )
        plan.sub_parent_access_pairs.return_value = ((planned_write, planned_read),)
        scheduler = Scheduler.__new__(Scheduler)
        # Plans retain temporal names; mutation aliases are applied only while
        # matching the producer/read pair for fusion.
        scheduler.mutation_renames = {"buf": "renamed_buf", "other": "renamed_buf"}
        graph = Mock(sizevars=SizeVarAllocator())
        with V.set_graph_handler(graph):
            matches = scheduler._prove_staged_fusion_dependencies(
                producer, consumer, plan
            )
        expected = (
            (
                MemoryDepMatch(
                    write.rename(scheduler.mutation_renames),
                    read.rename(scheduler.mutation_renames),
                ),
            )
            if write_kind in ("dense", "pitched") and planned_name == "buf"
            else None
        )
        self.assertEqual(matches, expected)

    def test_pitched_write_still_requires_matching_read(self):
        s0, s1, d0, d1 = sympy.symbols("s0 s1 d0 d1", integer=True, nonnegative=True)
        write = MemoryDep("buf", 8 * s0 + s1, (s0, s1), (2, 4))
        scheduler = Scheduler.__new__(Scheduler)
        with V.set_graph_handler(Mock(sizevars=SizeVarAllocator())):
            self.assertTrue(write.is_non_overlapping())
            for index, expected in (
                (8 * d0 + FloorDiv(d1, 2), True),
                (8 * d0 + FloorDiv(d1, 2) + 1, False),
                (8 * (1 - d0) + FloorDiv(d1, 2), False),
                (8 * FloorDiv(d1, 4) + d0, False),
            ):
                read = MemoryDep("buf", index, (d0, d1), (2, 8))
                self.assertEqual(
                    scheduler._fusable_read_after_index_equivalence(read, write),
                    expected,
                )

    @parametrize("ownership", ["nested", "both", "none"])
    def test_nested_dependency_matches_scope_index_equivalence(self, ownership):
        d0, d1, w0 = sympy.symbols("d0 d1 w0", integer=True, nonnegative=True)
        write = MemoryDep("buf", w0, (w0,), (16,))
        read = MemoryDep("buf", d1, (d0, d1), (1024, 16))
        producer = Mock()
        producer.get_buffer_names.return_value = OrderedSet(["buf"])
        producer.read_writes.writes = OrderedSet([write])
        consumer = Mock()
        consumer.read_writes.reads = OrderedSet([read])
        consumer.unmet_dependencies = OrderedSet([read])
        plan = Mock(
            requires_persistent=False,
            nested_stage=Mock(grouped_nodes=(consumer,), lane_accesses=())
            if ownership != "none"
            else None,
            sub_parent_stages=(Mock(access_relations=(), epilogue_nodes=(consumer,)),)
            if ownership == "both"
            else (),
        )
        plan.sub_parent_access_pairs.return_value = ()
        scheduler = Scheduler.__new__(Scheduler)
        scheduler.mutation_renames = {}
        graph = Mock(sizevars=SizeVarAllocator())
        with V.set_graph_handler(graph):
            matches = scheduler._prove_staged_fusion_dependencies(
                producer, consumer, plan
            )
        expected = (MemoryDepMatch(write, read),) if ownership == "nested" else None
        self.assertEqual(matches, expected)

    @parametrize("planned_lanes", [(3,), (4,), ()])
    def test_nested_dependency_matches_require_planned_lane(self, planned_lanes):
        d0, w0 = sympy.symbols("d0 w0", integer=True, nonnegative=True)
        write = MemoryDep("buf", w0, (w0,), (64,))
        read = MemoryDep("buf", 16 * d0 + 3, (d0,), (4,))
        producer = Mock()
        producer.get_buffer_names.return_value = OrderedSet(["buf"])
        producer.read_writes.writes = OrderedSet([write])
        consumer = Mock()
        consumer.read_writes.reads = OrderedSet([read])
        consumer.unmet_dependencies = OrderedSet([read])
        lanes = tuple(
            SubParentAccessRelation(
                (write,), MemoryDep("buf", 16 * d0 + lane, (d0,), (4,)), lane, True
            )
            for lane in planned_lanes
        )
        plan = Mock(
            requires_persistent=False,
            nested_stage=Mock(grouped_nodes=(consumer,), lane_accesses=lanes),
            sub_parent_stages=(),
        )
        plan.sub_parent_access_pairs.return_value = ()
        scheduler = Scheduler.__new__(Scheduler)
        scheduler.mutation_renames = {}
        with V.set_graph_handler(Mock(sizevars=SizeVarAllocator())):
            matches = scheduler._prove_staged_fusion_dependencies(
                producer, consumer, plan
            )
        expected = (MemoryDepMatch(write, read),) if planned_lanes == (3,) else None
        self.assertEqual(matches, expected)

    @parametrize("reason", ["multiwrite", "tmp", "atomic", "missing_axis"])
    def test_planned_dependency_matches_reject_unsafe_write(self, reason):
        d0 = sympy.Symbol("d0", integer=True, nonnegative=True)
        index = make_symbol(SymT.TMP, 0) if reason == "tmp" else d0
        if reason == "missing_axis":
            index = sympy.S.Zero
        mode = "atomic_add" if reason == "atomic" else None
        write = MemoryDep("buf", index, (d0,), (4,), mode)
        read = MemoryDep("buf", index + 1, (d0,), (4,), mode)
        writes = OrderedSet([write])
        if reason == "multiwrite":
            writes.add(MemoryDep("buf", d0 + 2, (d0,), (4,)))

        producer = Mock()
        producer.get_buffer_names.return_value = OrderedSet(["buf"])
        producer.read_writes.writes = writes
        consumer = Mock()
        consumer.read_writes.reads = OrderedSet([read])
        consumer.unmet_dependencies = OrderedSet([read])
        plan = Mock(
            requires_persistent=False,
            nested_stage=None,
            sub_parent_stages=(Mock(access_relations=(), epilogue_nodes=(consumer,)),),
        )
        plan.sub_parent_access_pairs.return_value = ((write, read),)
        scheduler = Scheduler.__new__(Scheduler)
        scheduler.mutation_renames = {}

        self.assertIsNone(
            scheduler._prove_staged_fusion_dependencies(producer, consumer, plan)
        )

    @parametrize("vertical_fusion_legal", [False, True])
    def test_empty_planned_dependency_matches_prevent_later_loop_rewrites(
        self, vertical_fusion_legal
    ):
        producer = self._mock_base_snode("producer", torch.device("cpu"))
        consumer = self._mock_base_snode("consumer", torch.device("cpu"))
        producer.has_strict_reduction.return_value = False
        consumer.has_strict_reduction.return_value = False
        producer.ancestors = OrderedSet()
        consumer.ancestors = OrderedSet(["producer"])
        producer.get_operation_names.return_value = OrderedSet(["producer"])
        consumer.get_operation_names.return_value = OrderedSet(["consumer"])

        scheduler = Scheduler.__new__(Scheduler)
        scheduler._fusion_blocked_by_placement = Mock(return_value=False)
        scheduler._prove_staged_fusion_dependencies = Mock(return_value=())
        scheduler._score_fusion_memory_for_can_fuse = Mock(
            side_effect=AssertionError("staged fusion must use staged scoring")
        )
        scheduler._score_staged_fusion_memory_for_can_fuse = Mock(return_value=0)
        scheduler.get_expand_dim_for_pointwise_nodes = Mock(
            side_effect=AssertionError("staged plan must prevent expansion")
        )
        scheduler.shared_data_after_reordering_loop = Mock(
            side_effect=AssertionError("staged plan must prevent reordering")
        )
        scheduler.shared_data_after_inverting_indexing = Mock(
            side_effect=AssertionError("staged plan must prevent inversion")
        )
        scheduler.can_fuse_vertical = Mock(
            side_effect=AssertionError("staged fusion must use staged legality")
        )
        scheduler._can_fuse_vertical_impl = Mock(return_value=vertical_fusion_legal)
        scheduler._try_reindex_pointwise_for_reduction = Mock(
            side_effect=AssertionError("staged plan must prevent reindexing")
        )
        backend = Mock()
        backend.can_fuse_vertical.return_value = True
        scheduler.get_backend = Mock(return_value=backend)
        graph = Mock(no_fuse_buffer_names=OrderedSet())
        choices = Mock()
        choices.can_fuse.return_value = True
        choices.can_fuse_vertical.return_value = True

        with (
            V.set_graph_handler(graph),
            V.set_choices_handler(choices),
            patch.object(NestedReduction, "is_candidate", return_value=True),
            patch.object(NestedReduction, "plan", return_value=Mock()),
            inductor_config.patch(
                {
                    "expand_dimension_for_pointwise_nodes": True,
                    "loop_ordering_after_fusion": True,
                    "loop_reindexing_after_fusion": True,
                    "loop_index_inversion_in_fusion": True,
                }
            ),
        ):
            self.assertEqual(
                scheduler._can_fuse(
                    producer,
                    consumer,
                    can_reorder=True,
                ),
                vertical_fusion_legal,
            )

        scheduler.get_expand_dim_for_pointwise_nodes.assert_not_called()
        scheduler.shared_data_after_reordering_loop.assert_not_called()
        scheduler.shared_data_after_inverting_indexing.assert_not_called()
        scheduler._try_reindex_pointwise_for_reduction.assert_not_called()

    def test_vertical_fusion_retries_after_reindexing(self):
        producer = self._mock_base_snode("producer", torch.device("cuda"))
        consumer = self._mock_base_snode("consumer", torch.device("cuda"))
        producer.has_strict_reduction.return_value = False
        consumer.has_strict_reduction.return_value = False
        producer.ancestors = OrderedSet()
        consumer.ancestors = OrderedSet(["producer"])
        producer.get_operation_names.return_value = OrderedSet(["producer"])
        consumer.get_operation_names.return_value = OrderedSet(["consumer"])

        scheduler = Scheduler.__new__(Scheduler)
        scheduler._fusion_blocked_by_placement = Mock(return_value=False)
        scheduler._score_fusion_memory_for_can_fuse = Mock(return_value=1_000_000)
        scheduler.can_fuse_vertical = Mock(side_effect=[False, True])
        scheduler._try_reindex_pointwise_for_reduction = Mock(return_value=True)
        backend = Mock()
        backend.can_fuse_vertical.return_value = True
        scheduler.get_backend = Mock(return_value=backend)
        graph = Mock(no_fuse_buffer_names=OrderedSet())
        choices = Mock()
        choices.can_fuse.return_value = True
        choices.can_fuse_vertical.return_value = True

        with (
            V.set_graph_handler(graph),
            V.set_choices_handler(choices),
            patch.object(NestedReduction, "is_candidate", return_value=False),
            patch.object(NestedReduction, "_is_enabled_for", return_value=False),
            inductor_config.patch(loop_reindexing_after_fusion=True),
        ):
            self.assertTrue(Scheduler._can_fuse(scheduler, producer, consumer))

        self.assertEqual(scheduler.can_fuse_vertical.call_count, 2)
        scheduler._try_reindex_pointwise_for_reduction.assert_called_once_with(
            producer, consumer
        )

    def test_nested_reduction_sub_parent_rate_preserves_group_axis(self):
        grouped = Mock()
        grouped.get_ranges.return_value = ([3, 6], [16])
        sub_parent = Mock()
        sub_parent.group = (None, (144, 1))
        sub_parent.get_ranges.return_value = ([3, 6, 8], [])
        graph = Mock(sizevars=SizeVarAllocator())

        with V.set_graph_handler(graph):
            context = NestedReduction.PointwiseDomainContext.create(
                grouped,
                grouped_numel=18,
                grouped_rnumel=16,
                grouped_axis=NestedReduction.GroupedAxis.R,
                group_size=16,
                parent_numel=3,
                parent_rnumel=96,
            )
            x_grouped_context = NestedReduction.PointwiseDomainContext.create(
                grouped,
                grouped_numel=18,
                grouped_rnumel=16,
                grouped_axis=NestedReduction.GroupedAxis.X,
                group_size=16,
                parent_numel=3,
                parent_rnumel=96,
            )
            rate = NestedReduction._nested_sub_parent_rate(sub_parent, context)
            sub_parent.get_ranges.return_value = ([3, 8, 6], [])
            cross_group_rate = NestedReduction._nested_sub_parent_rate(
                sub_parent, context
            )
            x_grouped_rate = NestedReduction._nested_sub_parent_rate(
                sub_parent, x_grouped_context
            )
        self.assertEqual(rate, (2, 1))
        self.assertIsNone(cross_group_rate)
        self.assertIsNone(x_grouped_rate)

    def test_nested_reduction_rejects_ambiguous_pointwise_domain(self):
        grouped = self._mock_schedule_node(
            "grouped", reads=("source",), writes=("reduced",), is_reduction=True
        )
        grouped.get_ranges.return_value = ([8], [2])
        consumer = self._mock_schedule_node(
            "consumer", reads=("reduced",), ancestors=("grouped",)
        )
        consumer.__class__ = SchedulerNode
        context = Mock(grouped_reduction=grouped, grouped_numel=8, grouped_rnumel=2)
        graph = Mock(sizevars=SizeVarAllocator())

        with (
            V.set_graph_handler(graph),
            patch.object(
                NestedReduction, "_pointwise_node_matches_domain", return_value=True
            ),
            patch.object(
                NestedReduction, "_nested_sub_parent_rate", return_value=(2, 1)
            ),
        ):
            result = NestedReduction._classify_grouped_pointwise_nodes(
                context, (grouped, consumer)
            )

        self.assertIsNone(result)

    def test_nested_reduction_rejects_template_nodes(self):
        outer = self._mock_schedule_node("outer", is_reduction=True)
        outer.node = Mock(spec=ir.TemplateBuffer)
        outer.get_nodes.return_value = (outer,)
        grouped = self._mock_schedule_node("grouped", is_reduction=True)
        grouped.get_nodes.return_value = (grouped,)
        context = Mock(grouped_axis=NestedReduction.GroupedAxis.R)

        self.assertIsNone(
            NestedReduction._try_get_r_grouped_lane_accesses(
                outer, grouped, context, ()
            )
        )

    @parametrize(
        "case",
        [
            "local_writer",
            "parent_writer",
            "early_parent_writer",
            "unaligned_base",
            "strided_write",
            "not_reduced",
            "two_writes",
            "atomic",
            "reduction_writer",
            "lane_out_of_range",
            "symbolic_lane",
            "row_boundary",
        ],
    )
    def test_nested_grouped_lane_access_conditions(self, case):
        # Parent [4, 64] in groups of 16; the consumer reads lane 3 of each group.
        d0, d1, d2, e0, e1 = sympy.symbols("d:3 e:2", integer=True, nonnegative=True)
        local_ranges, reduced_ranges = {d0: 4, d1: 4, d2: 16}, {d0: 4, d1: 4}
        base = 64 * d0 + 16 * d1
        write_index, read_index = {
            "unaligned_base": (base + d2 + 1, base + 4),
            "strided_write": (2 * (base + d2), 2 * base + 6),
            "lane_out_of_range": (base + d2, base + 16),
            "symbolic_lane": (base + d2, 64 * d0 + 17 * d1),
        }.get(case, (base + d2, base + 3))
        mode = "atomic_add" if case == "atomic" else None
        write = MemoryDep("src", write_index, (d0, d1, d2), (4, 4, 16), mode)
        writes, writer_ranges = [write], local_ranges
        if case == "two_writes":
            writes.append(MemoryDep("src", write_index + 256, (d0, d1, d2), (4, 4, 16)))
        elif case in ("parent_writer", "early_parent_writer"):
            write = MemoryDep("src", 64 * e0 + e1, (e0, e1), (4, 64))
            writes, writer_ranges = [write], {e0: 4, e1: 64}
        read = MemoryDep("src", read_index, (d0, d1), (4, 4))
        consumer_ranges = local_ranges if case == "not_reduced" else reduced_ranges
        if case == "row_boundary":
            read = MemoryDep("src", 128 * d0 + 16 * d1 + 3, (d0, d1), (2, 8))
            consumer_ranges = {d0: 2, d1: 8}

        read_writes = {}

        def snode(name, var_ranges, reads, writes, is_reduction=False):
            node = self._mock_base_snode(name)
            node.__class__ = SchedulerNode
            node.node = Mock(spec=ir.ComputedBuffer)
            node._sizes = ()
            node.mutation_renames = {}
            node.is_reduction.return_value = is_reduction
            node.get_buffer_names.return_value = OrderedSet(dep.name for dep in writes)
            deps = (OrderedSet(reads), OrderedSet(writes), OrderedSet())
            read_writes[node._body] = ReadWrites(*deps, var_ranges=var_ranges)
            return node

        writer = snode("writer", writer_ranges, (), writes, case == "reduction_writer")
        grouped_read = MemoryDep("src", write_index, (d0, d1, d2), (4, 4, 16))
        grouped = snode("grouped", local_ranges, (grouped_read,), (), True)
        grouped.get_ranges.return_value = ([4, 4], [16])
        consumer = snode("consumer", consumer_ranges, (read,), ())
        Domain = NestedReduction.PointwiseDomain
        local, reduced = Domain.LOCAL_REDUCTION_INPUT, Domain.REDUCED
        domains = [(consumer, local if case == "not_reduced" else reduced)]
        outer, grouped_node = Mock(), Mock()
        if case == "parent_writer":
            outer.get_nodes.return_value = ()
            grouped_node.get_nodes.return_value = (writer, grouped, consumer)
            domains.append((writer, Domain.PARENT_FULL))
        else:
            outer.get_nodes.return_value = (writer,)
            grouped_node.get_nodes.return_value = (grouped, consumer)
            if case != "early_parent_writer":
                domains.append((writer, local))
        context = Mock(
            grouped_axis=NestedReduction.GroupedAxis.R,
            grouped_reduction=grouped,
            parent_full_domain=(4, 64),
            group_size=16,
        )

        with (
            V.set_graph_handler(Mock(sizevars=SizeVarAllocator())),
            patch(
                "torch._inductor.dependencies.extract_read_writes",
                side_effect=lambda body, *sizes, normalize: read_writes[body],
            ),
        ):
            result = NestedReduction._try_get_r_grouped_lane_accesses(
                outer, grouped_node, context, domains
            )

        if case in ("local_writer", "parent_writer"):
            self.assertEqual(
                result, (SubParentAccessRelation((write,), read, 3, True),)
            )
        else:
            self.assertIsNone(result)

    @parametrize("case", ["local_source", "sub_parent", "sub_parent_no_lanes"])
    def test_nested_plan_restricts_lane_sources(self, case):
        writer = self._mock_schedule_node("writer", writes=("src",))
        outer_reduction = self._mock_schedule_node(
            "outer_reduction", writes=("rstd",), is_reduction=True
        )
        outer = Mock(group=(None, (4, 64)))
        outer.get_nodes.return_value = (outer_reduction, writer)
        grouped = self._mock_schedule_node(
            "grouped", reads=("src",), writes=("amax",), is_reduction=True
        )
        consumer = self._mock_schedule_node("consumer", reads=("src", "amax"))
        epilogue = self._mock_schedule_node("epilogue", reads=("amax",))
        grouped_node = Mock(group=(None, (16, 16)))
        grouped_node.get_nodes.return_value = (grouped, consumer, epilogue)
        Domain = NestedReduction.PointwiseDomain
        domains = [(consumer, Domain.REDUCED), (writer, Domain.LOCAL_REDUCTION_INPUT)]
        if case.startswith("sub_parent"):
            domains.append((epilogue, Domain.SUB_PARENT))
        lanes = () if case == "sub_parent_no_lanes" else (Mock(),)

        with (
            patch.object(NestedReduction.PointwiseDomainContext, "create"),
            patch.object(
                NestedReduction,
                "_classify_nested_pointwise_nodes",
                return_value=domains,
            ),
            patch.object(
                NestedReduction, "_try_get_r_grouped_lane_accesses", return_value=lanes
            ),
            patch.object(NestedReduction, "_plan_nested_sub_parent_stage"),
        ):
            plan = NestedReduction.plan_from_topology(
                outer, grouped_node, grouped, 16, NestedReduction.GroupedAxis.R
            )

        if case in ("local_source", "sub_parent_no_lanes"):
            self.assertEqual(plan.nested_stage.lane_accesses, lanes)
        else:
            self.assertIsNone(plan)

    @parametrize("writer_role", ["parent_stage", "local_input", "reduction"])
    def test_nested_sub_parent_rejects_parent_stage_live_source(self, writer_role):
        outer_reduction = self._mock_schedule_node(
            "outer_reduction", writes=("rstd",), is_reduction=True
        )
        writer = self._mock_schedule_node(
            "writer", writes=("source",), is_reduction=writer_role == "reduction"
        )
        grouped = self._mock_schedule_node(
            "grouped", reads=("source",), writes=("scale",), is_reduction=True
        )
        epilogue = self._mock_schedule_node(
            "epilogue",
            reads=("source", "scale"),
            writes=("packed",),
            ancestors=("writer", "grouped"),
        )
        outer = Mock()
        outer.get_nodes.return_value = (outer_reduction, writer)
        outer.group = (None, (8, 16))
        context = Mock(grouped_reduction=grouped, grouped_rnumel=2)
        domains = [(epilogue, NestedReduction.PointwiseDomain.SUB_PARENT)]
        if writer_role == "local_input":
            domains.append(
                (writer, NestedReduction.PointwiseDomain.LOCAL_REDUCTION_INPUT)
            )
        relation = Mock(requires_live_source=True)
        relation.consumer_access.name = "source"
        grouping = Mock(output_groups=(Mock(output_lanes=1, nodes=(epilogue,)),))
        grouping.factor = 2
        graph = Mock(sizevars=SizeVarAllocator())

        with (
            V.set_graph_handler(graph),
            patch.object(
                NestedReduction, "_nested_sub_parent_rate", return_value=(2, 1)
            ),
            patch.object(
                NestedReduction,
                "_group_sub_parent_epilogue_nodes",
                return_value=grouping,
            ),
            patch.object(
                NestedReduction,
                "_sub_parent_internal_access_relations",
                return_value=(),
            ),
            patch.object(
                NestedReduction,
                "_sub_parent_epilogue_outputs_unread",
                return_value=True,
            ),
            patch.object(
                NestedReduction,
                "_try_get_sub_parent_access_relations",
                return_value=(relation,),
            ),
            patch.object(
                NestedReduction,
                "_sub_parent_broadcast_access_relations",
                return_value=(),
            ),
        ):
            stage = NestedReduction._plan_nested_sub_parent_stage(
                outer, (grouped, epilogue), context, domains
            )

        # Only a value produced inside the parent loop is dead once a looped
        # parent closes it; displaced and reduction writers stay live.
        if writer_role == "parent_stage":
            self.assertIsNone(stage)
        else:
            self.assertIsNotNone(stage)

    def test_sub_parent_parent_order_closes_final_loop_dependencies(self):
        source = self._mock_schedule_node("source", writes=("source",))
        sibling = self._mock_schedule_node("sibling", writes=("sibling",))
        reduction = self._mock_schedule_node(
            "reduction", writes=("reduction",), is_reduction=True
        )
        output = self._mock_schedule_node(
            "output",
            reads=("source", "sibling"),
            writes=("output",),
            ancestors=("source", "sibling"),
        )
        graph = Mock(sizevars=SizeVarAllocator())

        with (
            V.set_graph_handler(graph),
            patch.object(
                NestedReduction, "_pointwise_node_matches_domain", return_value=True
            ),
        ):
            result = NestedReduction._order_sub_parent_parent_nodes(
                (source, sibling, reduction, output),
                OrderedSet(["source"]),
                8,
                16,
            )

        self.assertEqual(
            result,
            OrderedParentNodes(
                nodes=(reduction, source, sibling, output),
                required_post_reduction_index=1,
            ),
        )

    def test_sub_parent_parent_order_stops_at_reduced_output(self):
        source_input = self._mock_schedule_node(
            "source_input", writes=("source_input",)
        )
        reduction = self._mock_schedule_node(
            "reduction", writes=("reduction",), is_reduction=True
        )
        source = self._mock_schedule_node(
            "source",
            reads=("source_input", "reduction"),
            writes=("source",),
            ancestors=("source_input", "reduction"),
        )
        graph = Mock(sizevars=SizeVarAllocator())

        with (
            V.set_graph_handler(graph),
            patch.object(
                NestedReduction, "_pointwise_node_matches_domain", return_value=True
            ),
        ):
            result = NestedReduction._order_sub_parent_parent_nodes(
                (source_input, reduction, source),
                OrderedSet(["source"]),
                8,
                16,
            )

        self.assertEqual(
            result,
            OrderedParentNodes(
                nodes=(reduction, source_input, source),
                required_post_reduction_index=1,
            ),
        )

    def test_nested_reduction_grouped_axis_from_ranges(self):
        grouped = Mock()
        graph = Mock(sizevars=SizeVarAllocator())

        with V.set_graph_handler(graph):
            grouped.get_ranges.return_value = ([128, 32], [16])
            self.assertEqual(
                NestedReduction.get_grouped_axis(
                    grouped,
                    outer_numel=128,
                    outer_rnumel=512,
                    group_size=16,
                ),
                NestedReduction.GroupedAxis.R,
            )

            grouped.get_ranges.return_value = ([8, 512], [16])
            self.assertEqual(
                NestedReduction.get_grouped_axis(
                    grouped,
                    outer_numel=128,
                    outer_rnumel=512,
                    group_size=16,
                ),
                NestedReduction.GroupedAxis.X,
            )

            grouped.get_ranges.return_value = ([32], [16])
            self.assertEqual(
                NestedReduction.get_grouped_axis(
                    grouped,
                    outer_numel=1,
                    outer_rnumel=512,
                    group_size=16,
                ),
                NestedReduction.GroupedAxis.R,
            )

            grouped.get_ranges.return_value = ([512], [16])
            self.assertEqual(
                NestedReduction.get_grouped_axis(
                    grouped,
                    outer_numel=16,
                    outer_rnumel=512,
                    group_size=16,
                ),
                NestedReduction.GroupedAxis.X,
            )

            grouped.get_ranges.return_value = ([32, 128], [16])
            self.assertIsNone(
                NestedReduction.get_grouped_axis(
                    grouped,
                    outer_numel=128,
                    outer_rnumel=512,
                    group_size=16,
                )
            )

            grouped.get_ranges.return_value = ([4096], [16])
            self.assertIsNone(
                NestedReduction.get_grouped_axis(
                    grouped,
                    outer_numel=128,
                    outer_rnumel=512,
                    group_size=16,
                )
            )

    def test_nested_reduction_axis_from_loop_body(self):
        outer_x0, outer_x1, outer_r = sympy.symbols("outer_x0 outer_x1 outer_r")
        grouped_x0, grouped_x1, grouped_r = sympy.symbols(
            "grouped_x0 grouped_x1 grouped_r"
        )

        def make_body(index, iter_vars, reduce_vars):
            body = Mock()
            body.iter_vars = iter_vars
            body.reduce_vars = reduce_vars
            body.indexing_exprs = {"load": index}
            body.memory_usage = {
                MemoryUsageType.LOAD: [MemoryEntry("load", "arg0_1", None)]
            }
            return body

        def make_reduction(index, iter_vars, reduce_vars):
            node = Mock()
            node.is_reduction.return_value = True
            node.get_ranges.return_value = ([16, 16], [16])
            node._body = make_body(index, iter_vars, reduce_vars)
            return node

        def classify(outer_index, grouped_index):
            outer = make_reduction(outer_index, (outer_x0, outer_x1), (outer_r,))
            grouped = make_reduction(
                grouped_index, (grouped_x0, grouped_x1), (grouped_r,)
            )
            outer_node = Mock()
            outer_node.get_nodes.return_value = [outer]
            return NestedReduction._get_grouped_axis_from_loop_body(outer_node, grouped)

        self.assertEqual(
            classify(
                256 * outer_x0 + 16 * outer_x1 + outer_r,
                256 * grouped_x0 + 16 * grouped_x1 + grouped_r,
            ),
            NestedReduction.GroupedAxis.R,
        )
        self.assertEqual(
            classify(
                outer_x0 + 16 * outer_x1 + 256 * outer_r,
                grouped_x0 + 16 * grouped_x1 + 256 * grouped_r,
            ),
            NestedReduction.GroupedAxis.R,
        )
        self.assertEqual(
            classify(
                256 * outer_x0 + 16 * outer_x1 + outer_r,
                256 * grouped_x0 + grouped_x1 + 16 * grouped_r,
            ),
            NestedReduction.GroupedAxis.X,
        )
        self.assertEqual(
            classify(
                outer_x0 + 16 * outer_x1 + outer_r,
                grouped_x0 + 16 * grouped_x1 + grouped_r,
            ),
            None,
        )

    @inductor_config.patch(reorder_for_peak_memory=True)
    @parametrize("cpp_wrapper", (False, True))
    @dtypes(torch.complex64, torch.complex128)
    @xfailIfNoAcceleratorTriton
    def test_mutating_fallback_returned_alias_ordering(
        self, device, dtype, cpp_wrapper
    ):
        def fn(x, index, values, replacement):
            x.index_put_((index,), values)
            result = x.real[:, None].expand(-1, 128).square()
            x.copy_(torch.cat((replacement, replacement)))
            return result, x

        args = (
            torch.zeros(32, device=device, dtype=dtype),
            torch.arange(0, 32, 2, device=device),
            torch.full((16,), 1 + 2j, device=device, dtype=dtype),
            torch.full((16,), 3 + 4j, device=device, dtype=dtype),
        )
        expected = fn(*(arg.clone() for arg in args))
        with (
            fresh_inductor_cache(),
            inductor_config.patch(cpp_wrapper=cpp_wrapper),
        ):
            actual, code = run_and_get_code(
                torch.compile(fn, fullgraph=True), *(arg.clone() for arg in args)
            )
        self.assertEqual(actual, expected)
        fallback_call = (
            'findSchemaOrThrow("aten::index_put_", "")'
            if cpp_wrapper
            else "= torch.ops.aten.index_put_.default("
        )
        self.assertIn(fallback_call, "\n".join(code))

    def test_partition_signature_cleaning_only_removes_current_codegen_buffers(self):
        scheduler = Scheduler.__new__(Scheduler)

        live_input = Mock()
        preexisting_removed_input = Mock()
        codegen_removed_input = Mock()

        live_output = Mock()
        live_output.maybe_get_name.return_value = "live_output"
        preexisting_removed_output = Mock()
        preexisting_removed_output.maybe_get_name.return_value = (
            "preexisting_removed_output"
        )
        codegen_removed_output = Mock()
        codegen_removed_output.maybe_get_name.return_value = "codegen_removed_output"

        signature = GraphPartitionSignature(
            symbol_inputs=OrderedSet(),
            input_nodes={
                "live_input": live_input,
                "preexisting_removed_input": preexisting_removed_input,
                "codegen_removed_input": codegen_removed_input,
            },
            output_nodes=[
                live_output,
                preexisting_removed_output,
                codegen_removed_output,
            ],
            input_deallocation={
                "live_input": False,
                "preexisting_removed_input": True,
                "codegen_removed_input": False,
            },
            skip_cudagraph=False,
            constant_names=[
                "live_constant",
                "preexisting_removed_constant",
                "codegen_removed_constant",
            ],
        )

        removed_buffers_before_codegen = OrderedSet(
            [
                "preexisting_removed_input",
                "preexisting_removed_output",
                "preexisting_removed_constant",
            ]
        )
        removed_buffers_after_codegen = removed_buffers_before_codegen | OrderedSet(
            [
                "codegen_removed_input",
                "codegen_removed_output",
                "codegen_removed_constant",
            ]
        )
        removed_buffers_during_codegen = (
            removed_buffers_after_codegen - removed_buffers_before_codegen
        )

        cleaned = scheduler.clean_removed_buffer_from_partition_signatures(
            signature, removed_buffers_during_codegen
        )

        self.assertEqual(
            cleaned.input_nodes,
            {
                "live_input": live_input,
                "preexisting_removed_input": preexisting_removed_input,
            },
        )
        self.assertEqual(
            cleaned.input_deallocation,
            {"live_input": False, "preexisting_removed_input": True},
        )
        self.assertEqual(
            cleaned.output_nodes,
            [live_output, preexisting_removed_output],
        )
        self.assertEqual(
            cleaned.constant_names,
            ["live_constant", "preexisting_removed_constant"],
        )
        self.assertFalse(cleaned.skip_cudagraph)

    @dtypes(torch.float, torch.float16)
    @skipCUDAIf(not PLATFORM_SUPPORTS_TRITON, "GPU capability is < SM70")
    @xfailIfNoAcceleratorTriton
    def test_disable_get_estimated_runtime_logging(self, device, dtype):
        if device == "cpu":
            return
        tc = _test_cases(device, dtype)
        # turn off logging of inductor metrics so that they don't get logged
        torch._logging.set_logs(inductor_metrics=False)
        metrics.reset()
        for op, example_inputs, kwargs in tc:
            comp = torch.compile(op)
            torch._dynamo.reset()
            with fresh_inductor_cache():
                comp(*example_inputs, **kwargs)
            self.assertEqual(metrics.num_bytes_accessed, 0)
            self.assertEqual(any(m[1] for m in metrics.node_runtimes), False)
            self.assertEqual(any(m[1] for m in metrics.nodes_num_elem), False)
            metrics.reset()
        torch._logging.set_logs()

    @xfailIfNoAcceleratorTriton
    @dtypes(torch.float, torch.float16)
    @skipCUDAIf(not PLATFORM_SUPPORTS_TRITON, "GPU capability is < SM70")
    @parametrize(
        "options",
        [
            {
                "max_autotune": True,
                "max_autotune_gemm_backends": "TRITON",
            },
            {
                "max_autotune": True,
                "max_autotune_gemm_backends": "TRITON,ATEN",
            },
        ],
    )
    @torch._inductor.config.patch(
        {"force_disable_caches": True, "shape_padding": False}
    )
    @skipIf(not IS_BIG_GPU, "we can't use Triton only as a backend for max autotune")
    def test_flop_counter_op(self, device, dtype, options):
        if device == "cpu":
            return

        tc = _test_cases(device, dtype)

        torch._logging.set_logs(inductor_metrics=True)
        for op, example_inputs, kwargs in tc:
            comp = torch.compile(op, options=options)
            # next two lines are required, otherwise the flops will be cached from previous runs of this function.
            torch._dynamo.reset()
            with fresh_inductor_cache():
                # actually run to set the counters
                comp(*example_inputs, **kwargs)
                with FlopCounterMode() as mode:
                    comp(*example_inputs, **kwargs)
            reference_flops = get_total_flops(mode)

            self.assertEqual(
                reference_flops,
                counters["inductor"]["flop_count"],
                msg=lambda msg: f"{msg}\nop = {op} reference flops = {reference_flops} != counters {counters['inductor']['flop_count']}",
            )
            if op != torch.add:
                self.assertNotEqual(
                    reference_flops, 0, msg=lambda msg: f"{msg}\nop = {op} is 0 flops"
                )
            counters["inductor"]["flop_count"] = 0
        torch._logging.set_logs()

    def test_fusion_prevent_too_many_reads_and_writes_prevents_fusion(self):
        """Test that fusion is prevented when unique I/O buffers exceed threshold"""
        # Setup: Create nodes with many unique I/O buffers
        # node1: reads [A, B, C], writes [D]
        # node2: reads [D, E, F], writes [G]
        # D becomes internal (node2 reads node1's write)
        # After fusion: unique I/O = {A, B, C, E, F, G} = 6 buffers
        scheduler = Mock(spec=Scheduler)
        scheduler.can_buffer_be_removed_through_fusion = Mock(return_value=False)

        node1 = self._create_mock_node(
            name="node1", reads=["A", "B", "C"], writes=["D"]
        )
        node2 = self._create_mock_node(
            name="node2", reads=["D", "E", "F"], writes=["G"]
        )

        # Execute: Check with threshold of 5 (should prevent fusion since 6 > 5)
        result = Scheduler.fusion_prevent_too_many_reads_and_writes(
            scheduler, node1, node2, threshold=5
        )

        # Assert: Fusion should be prevented (6 unique buffers > 5 threshold)
        self.assertTrue(result)

    def test_fusion_prevent_too_many_reads_and_writes_allows_fusion(self):
        """Test that fusion is allowed when intermediate buffers are removed"""
        # Setup: Create nodes where node2 reads node1's output
        # node1: reads [A, B], writes [C]
        # node2: reads [C, D], writes [E]
        # C becomes internal (node2 reads node1's write)
        # After fusion: unique I/O = {A, B, D, E} = 4 buffers
        scheduler = Mock(spec=Scheduler)
        scheduler.can_buffer_be_removed_through_fusion = Mock(return_value=False)

        node1 = self._create_mock_node(name="node1", reads=["A", "B"], writes=["C"])
        node2 = self._create_mock_node(name="node2", reads=["C", "D"], writes=["E"])

        # Execute: Check with threshold of 5 (should allow fusion since 4 <= 5)
        result = Scheduler.fusion_prevent_too_many_reads_and_writes(
            scheduler, node1, node2, threshold=5
        )

        # Assert: Fusion should be allowed (4 unique buffers <= 5 threshold)
        self.assertFalse(result)

    def _create_mock_node(self, name: str, reads: list[str], writes: list[str]) -> Mock:
        """Helper method to create a mock scheduler node with specified reads/writes"""
        node = Mock(spec=BaseSchedulerNode)
        node.get_name = Mock(return_value=name)
        node.get_nodes = Mock(return_value=[node])

        # Create mock Dep objects for reads and writes
        read_deps = OrderedSet()
        for read_name in reads:
            dep = Mock(spec=Dep)
            dep.name = read_name
            read_deps.add(dep)

        write_deps = OrderedSet()
        for write_name in writes:
            dep = Mock(spec=Dep)
            dep.name = write_name
            write_deps.add(dep)

        # Create mock ReadWrites object
        read_writes = Mock(spec=ReadWrites)
        read_writes.reads = read_deps
        read_writes.writes = write_deps

        node.read_writes = read_writes
        return node

    @parametrize(
        "prologue_enabled,epilogue_enabled,expected",
        (
            (True, True, ("load", "both", "store")),
            (True, False, ("load",)),
            (False, True, ("store",)),
            (False, False, ()),
        ),
    )
    def test_producer_fusion_allowed_inputs_respect_placement_flags(
        self,
        prologue_enabled: bool,
        epilogue_enabled: bool,
        expected: tuple[str, ...],
    ):
        template = Mock()
        template.allow_prologue_fusion = prologue_enabled
        template.allow_epilogue_fusion = epilogue_enabled
        template.load_input_fusion_allowed_inputs = OrderedSet(("load", "both"))
        template.store_output_fusion_allowed_inputs = OrderedSet(("store", "both"))

        template_node = Mock()
        template_node.get_template_node.return_value = template

        self.assertEqual(
            _producer_fusion_enabled_inputs(template_node),
            OrderedSet(expected),
        )

    def test_prologue_fusion_uses_template_aliasing_hook(self):
        def make_prologue_and_template(hook_blocks: bool):
            prologue_node = Mock()
            template_node = Mock()
            template = Mock()

            prologue_node.get_name.return_value = "prologue"
            template_node.get_name.return_value = "template"
            prologue_node.is_template.return_value = False
            template_node.is_template.return_value = True
            prologue_node.is_reduction.return_value = False
            prologue_node.ancestors = OrderedSet()
            template_node.ancestors = OrderedSet(["prologue"])
            prologue_node.get_operation_names.return_value = OrderedSet(["prologue"])
            template_node.get_operation_names.return_value = OrderedSet(["template"])
            prologue_node.get_buffer_names.return_value = OrderedSet(["x"])
            template_node.get_buffer_names.return_value = OrderedSet(["out"])
            prologue_node.get_device.return_value = torch.device("cpu")
            template_node.get_device.return_value = torch.device("cpu")
            prologue_node.has_aliasing_or_mutation.return_value = False
            template_node.has_aliasing_or_mutation.return_value = True

            input_node = Mock()
            input_node.get_name.return_value = "x"
            template.inputs = [input_node]
            template.allow_prologue_fusion = True
            template.allow_epilogue_fusion = False
            template.load_input_fusion_allowed_inputs = OrderedSet(["x"])
            template.store_output_fusion_allowed_inputs = OrderedSet()
            template.has_aliasing_or_mutation_for_producer_fusion.return_value = (
                hook_blocks
            )
            template_node.get_template_node.return_value = template
            template_node.get_template_node_or_throw.return_value = template

            user = Mock()
            user.node = template_node
            output = Mock()
            output.users = [user]
            prologue_node.outputs = [output]
            prologue_node.get_nodes.return_value = [prologue_node]

            return prologue_node, template_node, template

        def can_fuse_prologue(hook_blocks: bool) -> bool:
            scheduler = Scheduler.__new__(Scheduler)
            scheduler.mutation_renames = {}
            scheduler._has_multi_stream_nodes = Mock(return_value=False)
            scheduler._mempool_nodes = False
            scheduler.node_to_mempool = {}
            scheduler._score_fusion_memory_for_can_fuse = Mock(return_value=1_000_000)
            scheduler.check_prologue_fusion_heuristics_fusable = Mock(return_value=True)
            scheduler.can_fuse_vertical = Mock(return_value=True)
            backend = Mock()
            backend.can_fuse_vertical.return_value = True
            backend.can_fuse_horizontal.return_value = True
            scheduler.get_backend = Mock(return_value=backend)

            choices = Mock()
            choices.can_fuse.return_value = True
            choices.can_fuse_vertical.return_value = True
            choices.can_fuse_horizontal.return_value = True

            graph = Mock()
            graph.no_fuse_buffer_names = OrderedSet()

            prologue_node, template_node, template = make_prologue_and_template(
                hook_blocks
            )
            with V.set_graph_handler(graph), V.set_choices_handler(choices):
                result = Scheduler._can_fuse(scheduler, prologue_node, template_node)

            template.has_aliasing_or_mutation_for_producer_fusion.assert_called_once_with(
                template_node
            )
            template_node.has_aliasing_or_mutation.assert_not_called()
            return result

        self.assertTrue(can_fuse_prologue(hook_blocks=False))
        self.assertFalse(can_fuse_prologue(hook_blocks=True))

    @xfailIfNoAcceleratorTriton
    @onlyAccelerator
    def test_index_add_fusion_prevented(self):
        """
        Test that index_add_ (scatter with atomic_add mode) is not fused with
        subsequent reads from the same buffer, preventing read-after-write hazards.

        Regression test for: index_add_ followed by indexing was incorrectly fused,
        causing reads to occur before atomic writes completed.
        """

        def fn(f, batch):
            # Scatter: atomic writes to shared location
            f_u = f**2 + 0.00987654321
            n_batch = batch.max() + 1
            F_u_mol = torch.zeros((n_batch, f.shape[1]), device=f.device, dtype=f.dtype)
            F_u_mol.index_add_(0, batch, f_u)

            # Gather: reads from same buffer (requires synchronization)
            F_u_at_atom = F_u_mol[batch] + 1e-6
            return f_u / F_u_at_atom

        device = GPU_TYPE
        f = torch.ones(1024, 1, device=device)
        batch = torch.zeros(1024, dtype=torch.long, device=device)

        # Eager execution (ground truth)
        eager_result = fn(f, batch)

        # Compiled execution (should match eager)
        compiled_fn = torch.compile(fn)
        compiled_result = compiled_fn(f, batch)

        # Verify results match (no fusion bug)
        self.assertTrue(
            torch.allclose(eager_result, compiled_result, rtol=1e-4, atol=1e-4),
            msg=lambda msg: f"{msg}\nindex_add_ fusion bug detected: "
            f"eager={eager_result.mean().item():.6f}, "
            f"compiled={compiled_result.mean().item():.6f}",
        )

    @xfailIfNoAcceleratorTriton
    @onlyAccelerator
    def test_atomic_add_no_fusion_correctness(self):
        """
        Test that atomic_add operations produce correct results.
        """

        def fn(x, idx):
            out = torch.zeros(10, device=x.device)
            out.index_add_(0, idx, x)  # atomic_add: scatter to shared locations
            return out[idx] + 1.0  # read from same buffer: requires sync

        device = GPU_TYPE
        x = torch.ones(5, device=device)
        idx = torch.tensor([0, 1, 0, 1, 0], device=device, dtype=torch.long)

        # Eager (correct) result
        expected = fn(x, idx)

        # Compiled result: will be wrong if fusion bug exists
        compiled_fn = torch.compile(fn)
        torch._dynamo.reset()
        with fresh_inductor_cache():
            result = compiled_fn(x, idx)

        # This test will FAIL without the fusion prevention fix
        self.assertTrue(
            torch.allclose(expected, result),
            msg=lambda msg: f"{msg}\nFusion bug detected! Expected {expected}, got {result}",
        )

    @xfailIfNoAcceleratorTriton
    @onlyAccelerator
    def test_expand_reuse_does_not_realize_before_reduction(self):
        def fn(icrd1, icrd2, wcrd, ocrd, meta, input1, input2, weight, output):
            input1_selected = torch.index_select(input1, 2, icrd1)
            input2_selected = torch.index_select(input2, 2, icrd2)
            weight_selected = torch.index_select(weight, 3, wcrd)

            input1_expanded = input1_selected.view(B, U, 1, 1, -1)
            input2_expanded = input2_selected.view(B, 1, V, 1, -1)
            weight_expanded = weight_selected.view(1, U, V, W, -1)
            meta_expanded = meta.view(1, 1, 1, 1, -1)

            product = (
                meta_expanded * input1_expanded * input2_expanded * weight_expanded
            )
            product = torch.sum(product, dim=(1, 2))
            output.index_add_(2, ocrd, product)
            return output

        P = 20
        M = 10
        B = 10
        L = 23
        U = 4
        V = 4
        W = 4
        device = GPU_TYPE

        torch.manual_seed(0)
        input1 = torch.rand((B, U, L), dtype=torch.float32, device=device)
        input2 = torch.rand((B, V, L), dtype=torch.float32, device=device)
        weight = torch.rand((U, V, W, M), dtype=torch.float32, device=device)
        output = torch.zeros((B, W, L), dtype=torch.float32, device=device)
        meta = torch.rand((P,), dtype=torch.float32, device=device)
        icrd1 = torch.randint(L, (P,), device=device)
        icrd2 = torch.randint(L, (P,), device=device)
        wcrd = torch.randint(M, (P,), device=device)
        ocrd = torch.arange(P, device=device)

        expected = fn(
            icrd1,
            icrd2,
            wcrd,
            ocrd,
            meta,
            input1,
            input2,
            weight,
            output.clone(),
        )

        torch._dynamo.reset()
        metrics.reset()
        with fresh_inductor_cache():
            actual = torch.compile(fn, backend="inductor", fullgraph=True)(
                icrd1,
                icrd2,
                wcrd,
                ocrd,
                meta,
                input1,
                input2,
                weight,
                output.clone(),
            )

        self.assertTrue(torch.allclose(expected, actual, atol=1e-4, rtol=1e-4))
        self.assertEqual(metrics.ir_nodes_pre_fusion, 2)
        self.assertEqual(metrics.generated_kernel_count, 1)

    @xfailIfNoAcceleratorTriton
    @onlyAccelerator
    @parametrize("width,kernel_count", [(32, 1), (512, 2)])
    def test_wide_broadcast_realizes_expensive_producer(self, width, kernel_count):
        def fn(x, logits, idx):
            weight = torch.softmax(logits.float(), dim=-1).to(x.dtype).view(-1)[idx]
            return x * weight.unsqueeze(-1)

        device = GPU_TYPE
        x = torch.randn((256, width), dtype=torch.bfloat16, device=device)
        logits = torch.randn((64, 4), dtype=torch.bfloat16, device=device)
        idx = torch.randperm(256, device=device)

        torch._dynamo.reset()
        metrics.reset()
        with fresh_inductor_cache():
            actual = torch.compile(fn, backend="inductor", fullgraph=True)(
                x, logits, idx
            )

        self.assertEqual(actual, fn(x, logits, idx))
        self.assertEqual(metrics.generated_kernel_count, kernel_count)

    @xfailIfNoAcceleratorTriton
    @onlyAccelerator
    def test_expand_reuse_realizes_in_deterministic_mode(self):
        def fn(a, b, c, d, e):
            x = a * b * c * d * e
            y = x.view(8, 8, 1).expand(8, 8, 16)
            return y.sum(dim=1)

        def check_realizes():
            torch._dynamo.reset()
            metrics.reset()
            with fresh_inductor_cache():
                actual = torch.compile(fn, backend="inductor", fullgraph=True)(*args)

            self.assertTrue(torch.allclose(expected, actual, atol=1e-4, rtol=1e-4))
            self.assertEqual(metrics.ir_nodes_pre_fusion, 2)
            self.assertEqual(metrics.generated_kernel_count, 2)

        device = GPU_TYPE
        torch.manual_seed(0)
        args = [
            torch.rand((8, 8), dtype=torch.float32, device=device) for _ in range(5)
        ]
        expected = fn(*args)

        prev_deterministic = torch.are_deterministic_algorithms_enabled()
        prev_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        torch.use_deterministic_algorithms(True, warn_only=True)
        try:
            check_realizes()
        finally:
            torch.use_deterministic_algorithms(
                prev_deterministic, warn_only=prev_warn_only
            )

        with inductor_config.patch(deterministic=True):
            check_realizes()

    @xfailIfNoAcceleratorTriton
    @onlyCUDA
    @parametrize("op", ["select_scatter", "index_put"])
    # Both settings are pinned so the test can only pass via graph_fanout:
    # deterministic mode makes expand realize src on its own, and the read
    # threshold decides whether src counts as expensive at all.
    @inductor_config.patch(deterministic=False, realize_reads_threshold=4)
    def test_scatter_realizes_expensive_src(self, op):
        def src(a, b, c, d, e):
            return a[..., 1] * b[..., 0] + c[..., 1] * d[..., 0] + e[..., 2]

        if op == "select_scatter":

            def fn(base, *args):
                return torch.select_scatter(base, src(*args), dim=2, index=1)
        else:

            def fn(base, *args):
                index = torch.arange(base.shape[0], device=base.device)
                base.index_put_((index,), src(*args))
                return base

        device = "cuda"
        torch.manual_seed(0)
        base_size = (32, 32, 26) if op == "select_scatter" else (26, 32, 32)
        base = torch.rand(base_size, dtype=torch.float32, device=device)
        args = [
            torch.rand((32, 32, 26), dtype=torch.float32, device=device)
            for _ in range(5)
        ]
        expected = fn(base.clone(), *args)

        torch._dynamo.reset()
        metrics.reset()
        with DeterministicGuard(False), fresh_inductor_cache():
            compiled = torch.compile(fn, backend="inductor", fullgraph=True)
            actual = compiled(base.clone(), *args)

        self.assertEqual(expected, actual)
        # src must not be inlined into the scatter loop, which would recompute it
        # once per element of the broadcast dim.
        self.assertEqual(metrics.ir_nodes_pre_fusion, 2)
        self.assertEqual(metrics.generated_kernel_count, 2)


class TestScoreFusionMemory(TestCase):
    """
    Tests for _score_fusion_memory_by_buffer_overlap.

    These tests validate the fusion scoring logic that determines when nodes
    should be fused together based on their memory access patterns.

    Key scenarios:
    1. Exact matches: read/write has exact matches → should fuse (1 kernel)
    2. Large overlap (split/cat): reads on different offset but overlap is huge
       → should fuse because the benefit is large (1 kernel)
    3. Small overlap: reads on different offset but overlap is small → don't fuse (2 kernels)
    """

    @skipIf(not HAS_GPU, "GPU not available")
    @inductor_config.patch("score_fusion_memory_threshold", 1)
    @inductor_config.patch("min_overlap_ratio", 0.5)
    def test_exact_same_reads_should_fuse(self) -> None:
        """
        Case 1: Exact matches in read/write → should fuse into 1 kernel.

        Two operations reading from the exact same input tensor should be
        fused together since they can share the data read from memory.
        """

        def exact_reads(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            # Both operations read the exact same input
            out1 = x * 2
            out2 = x + 1
            return out1, out2

        torch._dynamo.reset()
        metrics.reset()

        x = torch.randn(8, 512, device=GPU_TYPE, dtype=torch.float16)

        compiled_fn = torch.compile(exact_reads, backend="inductor", fullgraph=True)
        out1_eager, out2_eager = exact_reads(x)
        out1_compiled, out2_compiled = compiled_fn(x)

        self.assertTrue(torch.allclose(out1_eager, out1_compiled, atol=1e-3, rtol=1e-3))
        self.assertTrue(torch.allclose(out2_eager, out2_compiled, atol=1e-3, rtol=1e-3))
        # Should fuse into 1 kernel since both ops read exact same buffer
        self.assertEqual(metrics.generated_kernel_count, 1)

    @skipIf(not HAS_GPU, "GPU not available")
    @inductor_config.patch("score_fusion_memory_threshold", 1)
    @inductor_config.patch("min_overlap_ratio", 0.5)
    def test_split_cat_large_overlap_should_fuse(self) -> None:
        """
        Case 2: Reads on different offset but overlap is huge (split/cat) → should fuse into 1 kernel.

        Split operations read from the same input buffer at different offsets.
        Since the overlap is large (same underlying buffer), fusing these
        operations together saves reads and kernel launches.
        """

        def split_and_process(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            s1, s2, s3, s4 = torch.split(x, x.shape[-1] // 4, dim=-1)
            out1 = torch.cat([s4, s3], dim=-1)
            out2 = torch.cat([s2, s1], dim=-1)
            return out1, out2

        torch._dynamo.reset()
        metrics.reset()

        x = torch.randn(8, 512, device=GPU_TYPE, dtype=torch.float16)

        compiled_fn = torch.compile(
            split_and_process, backend="inductor", fullgraph=True
        )
        out1_eager, out2_eager = split_and_process(x)
        out1_compiled, out2_compiled = compiled_fn(x)

        self.assertTrue(torch.allclose(out1_eager, out1_compiled, atol=1e-3, rtol=1e-3))
        self.assertTrue(torch.allclose(out2_eager, out2_compiled, atol=1e-3, rtol=1e-3))
        # Should fuse into 1 kernel since all ops read from the same underlying buffer
        self.assertEqual(metrics.generated_kernel_count, 1)

    @skipIf(not HAS_GPU, "GPU not available")
    @inductor_config.patch("score_fusion_memory_threshold", 1)
    def test_partial_overlap_below_threshold(self) -> None:
        """
        Case 3: Partial overlap below the 0.5 threshold → should NOT fuse (2 kernels).

        Similar to test_split_cat_large_overlap_should_fuse, but each operation
        also reads from a separate large tensor, making the shared buffer portion
        less than 50% of total reads.

        Example scenario:
        - Split x into 4 slices: s1, s2, s3, s4 (each 25% of x)
        - op1 reads: s1 (from x, ~25%) + y (separate tensor, ~75%) → total 100%
        - op2 reads: s2 (from x, ~25%) + z (separate tensor, ~75%) → total 100%
        - Common buffer is x, but each op only reads 25% of their total from x
        - overlap_ratio = 25% / 100% = 0.25 < 0.5 threshold → score = 0
        - Result: 2 separate kernels (not fused)
        """

        def partial_overlap_split(
            x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            # Split x into 4 parts, use different slices in each output
            s1, s2, _, _ = torch.split(x, x.shape[-1] // 4, dim=-1)
            # op1 reads: s1 (small slice of x) + y (large separate tensor)
            # op2 reads: s2 (small slice of x) + z (large separate tensor)
            # The slices s1 and s2 come from the same buffer x,
            # but each is only ~25% of total reads for that op
            out1 = torch.cat([s1, y, y, y], dim=-1)
            out2 = torch.cat([s2, z, z, z], dim=-1)
            return out1, out2

        torch._dynamo.reset()
        metrics.reset()

        # x is split into 4 parts (each 128 elements)
        # y and z are 3x larger (384 elements each)
        # So each op reads: 128 (from x slice) + 384 (from y or z) = 512 total
        # overlap_ratio = 128 / 512 = 0.25 < 0.5 threshold
        x = torch.randn(8, 512, device=GPU_TYPE, dtype=torch.float16)
        y = torch.randn(8, 128, device=GPU_TYPE, dtype=torch.float16)
        z = torch.randn(8, 128, device=GPU_TYPE, dtype=torch.float16)

        compiled_fn = torch.compile(
            partial_overlap_split, backend="inductor", fullgraph=True
        )
        out1_eager, out2_eager = partial_overlap_split(x, y, z)
        out1_compiled, out2_compiled = compiled_fn(x, y, z)

        self.assertTrue(torch.allclose(out1_eager, out1_compiled, atol=1e-3, rtol=1e-3))
        self.assertTrue(torch.allclose(out2_eager, out2_compiled, atol=1e-3, rtol=1e-3))
        # Should NOT fuse (2 kernels) because overlap_ratio = 0.25 < 0.5 threshold
        # The _score_fusion_memory_by_buffer_overlap returns 0 for this case
        self.assertEqual(metrics.generated_kernel_count, 2)


class TestExtractPointwiseFromReduction(TestCase):
    def test_leaves_original_body(self):
        """Mix-order benchmarking must not mutate the body it converts to a
        partial accumulate."""
        x, r = sympy.symbols("x r", integer=True, nonnegative=True)

        def fn(index, rindex):
            value = V.ops.load("buf0", 8 * index[0] + rindex[0])
            reduced = V.ops.reduction(torch.float32, torch.float32, "sum", value)
            V.ops.store_reduction("buf1", index[0], reduced)

        graph = Mock(sizevars=SizeVarAllocator(), cpp_wrapper=False)
        with V.set_graph_handler(graph):
            body = LoopBody(fn, ([x], [r]), {x: 4, r: 8}, [x], [r])
            converted = body.extract_pw_from_reduction()

        def targets(b):
            return [n.target for n in b.root_block.graph.nodes]

        self.assertIn("reduction", targets(body))
        self.assertFalse(body.has_partial_accumulate)
        self.assertEqual((body.iter_vars, body.reduce_vars), ([x], [r]))
        self.assertIn("partial_accumulate", targets(converted))
        self.assertNotIn("reduction", targets(converted))
        self.assertEqual((converted.iter_vars, converted.reduce_vars), ([x, r], []))


class TestBMMMatrixReductionEpilogue(TestCase):
    """Gates of reductions over each batch's (M, N) matrix of a (B, M, N)
    template output, fused as per-tile partials."""

    B, M, N = 6, 176, 64

    def setUp(self):
        super().setUp()
        self.template = Mock()
        self.set_shape(self.M, self.N)
        self.template.get_name.return_value = "buf0"
        graph = Mock(sizevars=SizeVarAllocator(), cpp_wrapper=False)
        self.enterContext(V.set_graph_handler(graph))
        # The mock epilogue nodes have no loop bodies; they write in place.
        self.enterContext(
            patch(
                "torch._inductor.codegen.simd.epilogue_writes_in_place",
                return_value=True,
            )
        )

    def set_shape(self, M, N):
        self.M, self.N = M, N
        self.template.get_size.return_value = [
            sympy.Integer(s) for s in (self.B, self.M, self.N)
        ]

    def snode(self, name, group, reads, sizes=None, reduction_type=None):
        node = Mock(spec=SchedulerNode)
        node.get_name.return_value = name
        node.get_buffer_names.return_value = OrderedSet([name])
        node.used_buffer_names.return_value = OrderedSet(dep.name for dep in reads)
        node.group = ("cuda", group)
        node.read_writes = Mock(reads=OrderedSet(reads))
        node.is_reduction.return_value = reduction_type is not None
        node.unsplit_reduction.return_value = node
        node.get_nodes.return_value = [node]
        node.get_ranges.return_value = sizes
        node.node = Mock(spec=ir.ComputedBuffer)
        node.node.get_reduction_type.return_value = reduction_type
        node.node.get_dtype.return_value = torch.float32
        node.node._split_size = None
        node.node.get_output_spec.return_value = ir.FixedLayout(
            torch.device("cuda"), torch.float32, [8], [1]
        )
        return node

    def matrix(self, name="buf1", reduction_type="sum", flat=True, reads="buf0"):
        """A reduction over each batch's (M, N) matrix of reads, read row-major."""
        B, M, N = self.B, self.M, self.N
        x, r0, r1 = sympy.symbols("x r0 r1", integer=True, nonnegative=True)
        if flat:
            dep = MemoryDep(reads, M * N * x + r0, (x, r0), (B, M * N))
            sizes = ([B], [M * N])
        else:
            dep = MemoryDep(reads, M * N * x + N * r0 + r1, (x, r0, r1), (B, M, N))
            sizes = ([B], [M, N])
        return self.snode(name, (B, M * N), [dep], sizes, reduction_type)

    def axis(self, node, produced=("buf0",)):
        return template_reduction_axis(node, self.template, OrderedSet(produced))

    def test_axis(self):
        self.assertEqual(self.axis(self.matrix()), BATCH_MATRIX_AXIS)
        self.assertEqual(self.axis(self.matrix(flat=False)), BATCH_MATRIX_AXIS)
        self.assertEqual(
            self.axis(self.matrix(reduction_type="max")), BATCH_MATRIX_AXIS
        )
        # The wrapper can't finish other reductions from partials.
        self.assertIsNone(self.axis(self.matrix(reduction_type="prod")))
        self.assertIsNone(self.axis(self.matrix(reduction_type="argmax")))

    def test_axis_rejects_non_row_major_reads(self):
        B, M, N = self.B, self.M, self.N
        x, r0, r1 = sympy.symbols("x r0 r1", integer=True, nonnegative=True)
        # Each batch's matrix read transposed: same ranges, wrong elements.
        transposed = self.snode(
            "buf1",
            (B, M * N),
            [MemoryDep("buf0", M * N * x + r0 + M * r1, (x, r0, r1), (B, M, N))],
            ([B], [M, N]),
            "sum",
        )
        self.assertIsNone(self.axis(transposed))
        # Batches innermost: a sum over the batch dim, not over each matrix.
        self.assertIsNone(
            self.axis(
                self.snode(
                    "buf1",
                    (B, M * N),
                    [MemoryDep("buf0", x + B * r0, (x, r0), (B, M * N))],
                    ([B], [M * N]),
                    "sum",
                )
            )
        )
        # A per-batch column sum keeps its own axis.
        y = sympy.Symbol("y", integer=True, nonnegative=True)
        column = self.snode(
            "buf1",
            (B * N, M),
            [MemoryDep("buf0", M * N * x + y + N * r0, (x, y, r0), (B, N, M))],
            ([B, N], [M]),
            "sum",
        )
        self.assertEqual(self.axis(column), BATCH_COLUMN_AXIS)

    def test_tile_fits(self):
        node = self.matrix()
        for tile in ((128, 64, 1), (128, 128, 1), (64, 32, 1)):
            self.assertTrue(
                tile_fits_reduction_epilogue(tile, self.template, [node]), tile
            )
        # Partials are per subtile.
        self.assertTrue(
            tile_fits_reduction_epilogue((128, 32, 2), self.template, [node])
        )

    def normalize(self, name="buf2", stat="buf1"):
        """A node over the whole output reading it and a per-batch result."""
        B, M, N = self.B, self.M, self.N
        x, y = sympy.symbols("x y", integer=True, nonnegative=True)
        return self.snode(
            name,
            (B * M * N, sympy.S.One),
            [
                MemoryDep("buf0", M * N * x + y, (x, y), (B, M * N)),
                MemoryDep(stat, x, (x, y), (B, M * N)),
            ],
            ([B, M * N], []),
        )

    def test_one_tile_per_batch_finishes_in_kernel(self):
        """When a tile holds a batch's whole matrix, RMSNorm's normalize reads
        the finished statistic in the same kernel."""
        B, M, N = self.B, 128, 64
        self.set_shape(M, N)
        x, r = sympy.symbols("x r", integer=True, nonnegative=True)
        stat, normalize = self.matrix(), self.normalize()
        tile = (128, 64, 1)
        self.assertEqual(
            finished_after_kernel(tile, self.template, [stat, normalize]), ([], [])
        )
        fits = functools.partial(tile_fits_reduction_epilogue, tile, self.template)
        self.assertTrue(fits([stat]))
        self.assertTrue(fits([stat, normalize]))
        # A row reduction of the normalized output runs after it.
        row = self.snode(
            "buf3",
            (B * M, N),
            [MemoryDep("buf2", N * x + r, (x, r), (B * M, N))],
            ([B * M], [N]),
            "sum",
        )
        self.assertTrue(fits([stat, normalize, row]))
        # Matrix and per-batch column reductions run before it.
        self.assertFalse(fits([stat, normalize, self.matrix("buf3", reads="buf2")]))
        y = sympy.Symbol("y", integer=True, nonnegative=True)
        column = self.snode(
            "buf3",
            (B * N, M),
            [MemoryDep("buf2", M * N * x + y + N * r, (x, y, r), (B, N, M))],
            ([B, N], [M]),
            "sum",
        )
        self.assertFalse(fits([stat, normalize, column]))
        # Readers over the batches only aren't generated over the tile, so the
        # matrix reduces from partials and they run after the kernel.
        per_batch = self.snode(
            "buf3", (B, sympy.S.One), [MemoryDep("buf1", x, (x,), (B,))], ([B], [])
        )
        self.assertTrue(fits([stat, per_batch]))
        self.assertEqual(
            finished_after_kernel(tile, self.template, [stat, per_batch]),
            ([stat], [per_batch]),
        )
        # Across subtiles, only the first holds the matrix.
        self.assertFalse(
            tile_fits_reduction_epilogue((128, 64, 2), self.template, [stat, normalize])
        )

    def test_two_pass_runs_after_kernel(self):
        """RMSNorm's normalize reads the finished per-batch statistic, so it
        runs after the kernel; a second reduction over it can't."""
        B, M, N = self.B, self.M, self.N
        x, y = sympy.symbols("x y", integer=True, nonnegative=True)
        stat = self.matrix()
        normalize = self.snode(
            "buf2",
            (B * M * N, sympy.S.One),
            [
                MemoryDep("buf0", y, (y,), (B * M * N,)),
                MemoryDep("buf1", x, (x, y), (B, M * N)),
            ],
        )
        tile = (128, 64, 1)
        partials, after = finished_after_kernel(tile, self.template, [stat, normalize])
        self.assertEqual(partials, [stat])
        self.assertEqual(after, [normalize])
        self.assertTrue(
            tile_fits_reduction_epilogue(tile, self.template, [stat, normalize])
        )
        # The second reduction reads the normalized output, so it can't store
        # partials during the kernel either.
        second = self.matrix(name="buf3", reads="buf2")
        self.assertEqual(
            finished_after_kernel(tile, self.template, [stat, normalize, second]),
            ([stat], [normalize, second]),
        )
        self.assertFalse(
            tile_fits_reduction_epilogue(tile, self.template, [stat, normalize, second])
        )


class TestBMMRowPassLoadReuse(TestCase):
    """The row pass of a batched template output reuses loads that epilogue
    nodes before it made over the template's own indices, rather than reload
    them. Index forms are those of an RMSNorm backward epilogue on a
    (5247, 64, 128) output with 64x64 tiles."""

    B, M, N = 5247, 64, 128

    def setUp(self):
        super().setUp()
        graph = Mock(sizevars=SizeVarAllocator(), cpp_wrapper=False)
        self.enterContext(V.set_graph_handler(graph))
        self.X, self.R = sympy.symbols("tile_xindex tile_r0_index", integer=True)
        self.sizes = [sympy.Integer(s) for s in (self.B, self.M, self.N)]

    def kernel(self, out_syms, range_tree_nodes, root):
        output_node = Mock()
        output_node.get_size.return_value = self.sizes
        return SimpleNamespace(
            output_index_symbols={0: out_syms},
            range_tree_nodes=range_tree_nodes,
            range_trees=[Mock(index_sym=Mock(return_value=root))],
            output_node=output_node,
        )

    def matches(self, kernel, template_index, row_index):
        recorded = TritonTemplateKernel._template_element_index(
            kernel, template_index, 0
        )
        element = row_tile_element(row_index, (self.X, self.R), self.M)
        self.assertIsNotNone(recorded)
        self.assertIsNotNone(element)
        return same_template_element(element, recorded, self.sizes)

    def test_tma_store_indices(self):
        M, N = self.M, self.N
        x, y, z = sympy.symbols("xindex yindex zindex", integer=True)
        kernel = self.kernel([x, y, z], {}, x)
        X, R = self.X, self.R
        out = z + N * y + M * N * x
        weight = z + N * y  # broadcast over batches
        stat = y + M * x  # one per row
        self.assertTrue(self.matches(kernel, out, R + N * X))
        self.assertTrue(self.matches(kernel, weight, R + N * ModularIndexing(X, 1, M)))
        self.assertTrue(self.matches(kernel, stat, X))
        self.assertFalse(self.matches(kernel, out, R + N * ModularIndexing(X, 1, M)))
        self.assertFalse(self.matches(kernel, weight, R + N * X))
        self.assertFalse(self.matches(kernel, stat, R))

    def test_contiguous_indices(self):
        """The masked tl.store path: one range tree over the contiguous output,
        with the template's batch, row and col indices derived from it."""
        M, N = self.M, self.N
        root = sympy.Symbol("xindex", integer=True)
        batch, rm, rn = sympy.symbols("batch rm rn", integer=True)
        nodes = {
            batch: Mock(expr=FloorDiv(root, M * N)),
            rm: Mock(expr=ModularIndexing(root, N, M)),
            rn: Mock(expr=ModularIndexing(root, 1, N)),
        }
        kernel = self.kernel([batch, rm, rn], nodes, root)
        X, R = self.X, self.R
        self.assertTrue(self.matches(kernel, rn + N * rm + M * N * batch, R + N * X))
        self.assertTrue(
            self.matches(kernel, rn + N * rm, R + N * ModularIndexing(X, 1, M))
        )
        self.assertFalse(self.matches(kernel, rn + N * rm, R + N * X))

    def test_masked_store_indices(self):
        """The masked tl.store path as generated: the template's batch, row and
        col indices are its own variables, and loads index xindex."""
        M, N = self.M, self.N
        root = sympy.Symbol("xindex", integer=True)
        batch, rm, rn = sympy.symbols("batch rm rn", integer=True)
        kernel = self.kernel([batch, rm, rn], {}, root)
        X, R = self.X, self.R
        self.assertTrue(self.matches(kernel, root, R + N * X))
        self.assertTrue(
            self.matches(
                kernel,
                ModularIndexing(root, 1, M * N),
                R + N * ModularIndexing(X, 1, M),
            )
        )
        self.assertFalse(self.matches(kernel, root, R + N * ModularIndexing(X, 1, M)))


instantiate_device_type_tests(TestScheduler, globals(), allow_xpu=True)
instantiate_device_type_tests(TestScoreFusionMemory, globals(), allow_xpu=True)

if __name__ == "__main__":
    run_tests()
