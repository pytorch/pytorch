# Owner(s): ["module: dynamo"]
import operator
from functools import cache

import torch
import torch._dynamo
import torch._dynamo.config
import torch._dynamo.test_case
import torch._dynamo.testing
from torch._dynamo.eval_frame import (
    _get_cache_entries_for_region,
    _get_total_cache_entry_count,
)
from torch._dynamo.exc import FailOnRecompileLimitHit
from torch._dynamo.types import FrameAction, FrameExecStrategy
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
)


def _count_graphs(graphs, node_op, target):
    return sum(
        any(n.op == node_op and n.target == target for n in gm.graph.nodes)
        for gm in graphs
    )


def _count_sin_graphs(graphs):
    # Graphs with a `call_method` "sin" node (`x.sin()`, the main frame).
    return _count_graphs(graphs, "call_method", "sin")


def _count_add_graphs(graphs):
    # Graphs with an `operator.add` call_function node (`a + 1`, the resume frame).
    return _count_graphs(graphs, "call_function", operator.add)


class IsolateRecompilesTests(torch._dynamo.test_case.TestCase):
    """Tests for isolate_recompiles=True on torch.compile().

    Each torch.compile() call with isolate_recompiles=True gets its own
    isolated cache bucket via the per-compile cache map in ExtraState.
    Without isolation, all compile calls on the same code object share a
    single cache — entries from one call interfere with another's lookup,
    recompile limit, and FrameExecStrategy.
    """

    hw_classification = HardwareClassification.GENERIC

    @staticmethod
    def _num_cache_entries(code):
        return len(torch._dynamo.eval_frame._debug_get_cache_entry_list(code))

    # ===== Basic isolation: independent caches per compile call =====

    @torch._dynamo.config.patch(
        recompile_limit=1,
        fail_on_recompile_limit_hit=True,
        automatic_dynamic_shapes=False,
    )
    def test_isolate_recompiles_basic(self):
        """Each isolated region has its own recompile limit: region A hitting
        its limit (recompile_limit=1) does not consume region B's budget."""

        def f(x):
            return x.sin()

        opt_a = torch.compile(
            f, backend="eager", dynamic=False, isolate_recompiles=True
        )
        opt_b = torch.compile(
            f, backend="eager", dynamic=False, isolate_recompiles=True
        )
        self.assertNotEqual(opt_a._isolate_recompiles_id, opt_b._isolate_recompiles_id)

        opt_a(torch.randn(3))
        with self.assertRaises(FailOnRecompileLimitHit):
            opt_a(torch.randn(4))  # region A exhausts its own limit

        # Region B is unaffected: its own budget still allows one compile.
        opt_b(torch.randn(5))
        self.assertEqual(
            len(_get_cache_entries_for_region(f, opt_a._isolate_recompiles_id)), 1
        )
        self.assertEqual(
            len(_get_cache_entries_for_region(f, opt_b._isolate_recompiles_id)), 1
        )
        self.assertEqual(len(_get_cache_entries_for_region(f, -1)), 0)

    @torch._dynamo.config.patch(
        recompile_limit=1,
        fail_on_recompile_limit_hit=True,
        automatic_dynamic_shapes=False,
    )
    def test_isolate_recompiles_same_function_different_regions(self):
        """Two compile calls on the same function get independent caches.
        Each can compile once without the other's entry causing a limit hit."""
        cnt = torch._dynamo.testing.CompileCounter()

        def f(x):
            return x.sin()

        opt_a = torch.compile(f, backend=cnt, dynamic=False, isolate_recompiles=True)
        opt_b = torch.compile(f, backend=cnt, dynamic=False, isolate_recompiles=True)

        opt_a(torch.randn(3))
        opt_b(torch.randn(4))

        self.assertEqual(cnt.frame_count, 2)

    @torch._dynamo.config.patch(
        recompile_limit=1,
        fail_on_recompile_limit_hit=True,
        automatic_dynamic_shapes=False,
    )
    def test_isolate_recompiles_factory_pattern(self):
        """Factory creates multiple torch.compile wrappers around the same
        inner function. Each gets its own isolated cache bucket."""

        def core(x):
            return x.sum()

        @cache
        def factory(key):
            @torch.compile(fullgraph=True, dynamic=False, isolate_recompiles=True)  # noqa: UNSPECIFIED_BACKEND
            def frontend(x, n):
                return core(x) + n

            return frontend

        factory("foo")(torch.ones(3), 3)
        factory("bar")(torch.ones(4), 3)
        factory("baz")(torch.ones(5), 3)

    @torch._dynamo.config.patch(automatic_dynamic_shapes=False)
    def test_isolate_recompiles_same_backend_different_regions(self):
        """Two isolated regions sharing the SAME CompileCounter backend.
        Without per-region bucketing, the second region would get a cache
        hit from the first (same backend, same guards). Verifies the
        per-region cache map routes entries to the correct bucket, that each
        region recompiles independently for a new shape, and that both produce
        correct outputs."""
        cnt = torch._dynamo.testing.CompileCounter()

        def f(x):
            return x.sin()

        opt_a = torch.compile(f, backend=cnt, dynamic=False, isolate_recompiles=True)
        opt_b = torch.compile(f, backend=cnt, dynamic=False, isolate_recompiles=True)

        x3 = torch.randn(3)
        x4 = torch.randn(4)

        self.assertEqual(opt_a(x3), f(x3))
        self.assertEqual(cnt.frame_count, 1)

        # Must compile again — different region, even though same backend + input
        self.assertEqual(opt_b(x3), f(x3))
        self.assertEqual(cnt.frame_count, 2)

        # Cache hits within each region for the same shape
        opt_a(x3)
        opt_b(x3)
        self.assertEqual(cnt.frame_count, 2)

        # A new shape recompiles per-region, independently in each bucket
        self.assertEqual(opt_a(x4), f(x4))
        self.assertEqual(cnt.frame_count, 3)
        self.assertEqual(opt_b(x4), f(x4))
        self.assertEqual(cnt.frame_count, 4)

    @parametrize("backend", ["eager", "aot_eager"])
    def test_isolate_recompiles_string_backends(self, backend):
        """Two isolated regions with the same string backend compile
        independently — verified by total cache entry count."""

        def f(x):
            return x.sin()

        opt_a = torch.compile(f, backend=backend, isolate_recompiles=True)
        opt_b = torch.compile(f, backend=backend, isolate_recompiles=True)

        opt_a(torch.randn(3))
        self.assertEqual(self._num_cache_entries(f), 1)

        opt_b(torch.randn(3))
        self.assertEqual(self._num_cache_entries(f), 2)

        opt_a(torch.randn(3))
        opt_b(torch.randn(3))
        self.assertEqual(self._num_cache_entries(f), 2)

    # ===== Static vs dynamic: independent compilation strategies =====

    @torch._dynamo.config.patch(automatic_dynamic_shapes=False)
    def test_isolate_recompiles_static_and_dynamic(self):
        """Two regions on the same function: one static, one dynamic.
        isolate_recompiles keeps their cache entries separate so static
        recompiles don't count against the dynamic region."""
        cnt = torch._dynamo.testing.CompileCounter()

        def f(x):
            return x.sum()

        opt_static = torch.compile(
            f, backend=cnt, dynamic=False, isolate_recompiles=True
        )
        opt_dynamic = torch.compile(
            f, backend=cnt, dynamic=True, isolate_recompiles=True
        )

        opt_static(torch.randn(4, 8))
        self.assertEqual(cnt.frame_count, 1)

        opt_dynamic(torch.randn(5, 9))
        self.assertEqual(cnt.frame_count, 2)

        # Static cache hit
        opt_static(torch.randn(4, 8))
        self.assertEqual(cnt.frame_count, 2)

        # Dynamic cache hit with different shape
        opt_dynamic(torch.randn(6, 10))
        self.assertEqual(cnt.frame_count, 2)

        # Static recompile with new shape
        opt_static(torch.randn(5, 9))
        self.assertEqual(cnt.frame_count, 3)

        # Entries are bucketed per region, not pooled: the static region holds
        # its 2 shapes, the dynamic region its 1, and nothing leaked to the
        # default (-1) bucket.
        self.assertNotEqual(
            opt_static._isolate_recompiles_id, opt_dynamic._isolate_recompiles_id
        )
        self.assertEqual(
            len(_get_cache_entries_for_region(f, opt_static._isolate_recompiles_id)), 2
        )
        self.assertEqual(
            len(_get_cache_entries_for_region(f, opt_dynamic._isolate_recompiles_id)),
            1,
        )
        self.assertEqual(len(_get_cache_entries_for_region(f, -1)), 0)

    @torch._dynamo.config.patch(automatic_dynamic_shapes=False)
    def test_isolate_recompiles_mark_dynamic_vs_static(self):
        """Two regions: one with mark_static, one with mark_dynamic.
        Their guards don't interfere across regions."""
        cnt_static = torch._dynamo.testing.CompileCounter()
        cnt_dynamic = torch._dynamo.testing.CompileCounter()

        def f(x):
            return x.sin()

        opt_static = torch.compile(f, backend=cnt_static, isolate_recompiles=True)
        opt_dynamic = torch.compile(f, backend=cnt_dynamic, isolate_recompiles=True)

        x_static = torch.randn(4, 8)
        torch._dynamo.mark_static(x_static, 0)
        opt_static(x_static)
        self.assertEqual(cnt_static.frame_count, 1)

        x_dynamic = torch.randn(4, 8)
        torch._dynamo.mark_dynamic(x_dynamic, 0)
        opt_dynamic(x_dynamic)
        self.assertEqual(cnt_dynamic.frame_count, 1)

        # Static cache hit — same shape
        x_static2 = torch.randn(4, 8)
        torch._dynamo.mark_static(x_static2, 0)
        opt_static(x_static2)
        self.assertEqual(cnt_static.frame_count, 1)

        # Dynamic cache hit — different shape, same dynamic dim
        x_dynamic2 = torch.randn(7, 8)
        opt_dynamic(x_dynamic2)
        self.assertEqual(cnt_dynamic.frame_count, 1)

        # Static recompile — different shape
        x_static3 = torch.randn(7, 8)
        torch._dynamo.mark_static(x_static3, 0)
        opt_static(x_static3)
        self.assertEqual(cnt_static.frame_count, 2)

        # Per-region buckets: static holds its 2 shapes, dynamic its 1, and the
        # default (-1) bucket stays empty.
        self.assertNotEqual(
            opt_static._isolate_recompiles_id, opt_dynamic._isolate_recompiles_id
        )
        self.assertEqual(
            len(_get_cache_entries_for_region(f, opt_static._isolate_recompiles_id)), 2
        )
        self.assertEqual(
            len(_get_cache_entries_for_region(f, opt_dynamic._isolate_recompiles_id)),
            1,
        )
        self.assertEqual(len(_get_cache_entries_for_region(f, -1)), 0)

    @torch._dynamo.config.patch(automatic_dynamic_shapes=True)
    def test_isolate_recompiles_auto_dynamic_shared_pgo(self):
        """PGO (frame_state) is shared across isolated regions. Region B
        benefits from region A's shape observations — compiles with dynamic
        shapes immediately without redundant static-then-dynamic recompilation."""
        cnt_a = torch._dynamo.testing.CompileCounter()
        cnt_b = torch._dynamo.testing.CompileCounter()

        def f(x):
            return x.sin()

        opt_a = torch.compile(f, backend=cnt_a, isolate_recompiles=True)
        opt_b = torch.compile(f, backend=cnt_b, isolate_recompiles=True)

        opt_a(torch.randn(3, 4))
        opt_a(torch.randn(5, 4))
        self.assertEqual(cnt_a.frame_count, 2)

        # Region B benefits from A's PGO — compiles dynamic immediately
        opt_b(torch.randn(7, 4))
        self.assertEqual(cnt_b.frame_count, 1)

        opt_b(torch.randn(9, 4))
        self.assertEqual(cnt_b.frame_count, 1)

        # PGO is shared, but cache entries are bucketed per region: region B's
        # single entry lives in its own bucket, not the default and not A's.
        self.assertNotEqual(opt_a._isolate_recompiles_id, opt_b._isolate_recompiles_id)
        self.assertEqual(
            len(_get_cache_entries_for_region(f, opt_b._isolate_recompiles_id)), 1
        )
        self.assertEqual(len(_get_cache_entries_for_region(f, -1)), 0)

    @torch._dynamo.config.patch(
        recompile_limit=2,
        fail_on_recompile_limit_hit=True,
        automatic_dynamic_shapes=False,
    )
    def test_isolate_recompiles_same_backend_different_dynamic_independent_limits(self):
        """Two regions with the same backend, one static and one dynamic.
        Each exhausts its recompile_limit independently."""
        cnt = torch._dynamo.testing.CompileCounter()

        def f(x):
            return x.sin()

        opt_static = torch.compile(
            f, backend=cnt, dynamic=False, isolate_recompiles=True
        )
        opt_dynamic = torch.compile(
            f, backend=cnt, dynamic=True, isolate_recompiles=True
        )

        # Static region: two shapes fill recompile_limit=2
        opt_static(torch.randn(3))
        opt_static(torch.randn(4))
        self.assertEqual(cnt.frame_count, 2)

        # Dynamic region: compiles once, different shapes are cache hits
        opt_dynamic(torch.randn(5))
        self.assertEqual(cnt.frame_count, 3)
        opt_dynamic(torch.randn(6))
        self.assertEqual(cnt.frame_count, 3)

        # Static region hits its limit
        with self.assertRaises(FailOnRecompileLimitHit):
            opt_static(torch.randn(5))

        # Dynamic region still works — independent limit
        opt_dynamic(torch.randn(7))
        self.assertEqual(cnt.frame_count, 3)

    # ===== Recompile limits: per-region and accumulated =====

    @torch._dynamo.config.patch(recompile_limit=1)
    def test_isolate_recompiles_fullgraph_raises(self):
        """With fullgraph=True, hitting a region's recompile limit raises
        FailOnRecompileLimitHit regardless of fail_on_recompile_limit_hit. The
        limit is per-region: region A raising does not stop region B from
        compiling its first graph."""

        def f(x):
            return x.sin()

        opt_a = torch.compile(
            f, backend="eager", fullgraph=True, dynamic=False, isolate_recompiles=True
        )
        opt_b = torch.compile(
            f, backend="eager", fullgraph=True, dynamic=False, isolate_recompiles=True
        )
        self.assertNotEqual(opt_a._isolate_recompiles_id, opt_b._isolate_recompiles_id)

        opt_a(torch.randn(3))
        with self.assertRaisesRegex(FailOnRecompileLimitHit, "fullgraph=True"):
            opt_a(torch.randn(4))

        # Region B has its own budget: its first compile must succeed, not raise.
        opt_b(torch.randn(5))
        self.assertEqual(
            len(_get_cache_entries_for_region(f, opt_b._isolate_recompiles_id)), 1
        )
        self.assertEqual(len(_get_cache_entries_for_region(f, -1)), 0)

    @torch._dynamo.config.patch(automatic_dynamic_shapes=False)
    def test_isolate_recompiles_graph_break_independent_regions(self):
        """fullgraph=False with isolate_recompiles=True and a graph break:
        each region keeps independent buckets for both the main frame and
        the resume frame."""
        backend = torch._dynamo.testing.EagerAndRecordGraphs()

        def f(x):
            a = x.sin()
            torch._dynamo.graph_break()
            return a + 1

        opt_a = torch.compile(
            f, backend=backend, dynamic=False, isolate_recompiles=True
        )
        opt_b = torch.compile(
            f, backend=backend, dynamic=False, isolate_recompiles=True
        )

        x3 = torch.randn(3)
        x4 = torch.randn(4)
        expected3 = x3.sin() + 1
        expected4 = x4.sin() + 1

        self.assertEqual(opt_a(x3), expected3)
        self.assertEqual(opt_b(x3), expected3)
        self.assertEqual(opt_a(x4), expected4)
        self.assertEqual(opt_b(x4), expected4)

        # 8 graphs: 2 regions x 2 shapes x 2 frames (main + resume). Static
        # shapes (automatic_dynamic_shapes=False) make each new shape recompile.
        # Main frames trace `x.sin()`, resume frames trace `a + 1`.
        self.assertEqual(len(backend.graphs), 8)
        self.assertEqual(_count_sin_graphs(backend.graphs), 4)
        self.assertEqual(_count_add_graphs(backend.graphs), 4)

    @torch._dynamo.config.patch(recompile_limit=2, automatic_dynamic_shapes=False)
    def test_isolate_recompiles_graph_break_per_region_limit(self):
        """Graph-break function with two regions: each region independently
        tracks and limits both its main frame (sin) and its resume frame (add).
        Region a exhausts its per-region recompile_limit; region b continues
        compiling unaffected. Static shapes (automatic_dynamic_shapes=False)
        make each new shape recompile until the limit is hit."""
        backend = torch._dynamo.testing.EagerAndRecordGraphs()

        def f(x):
            a = x.sin()
            torch._dynamo.graph_break()
            return a + 1

        opt_a = torch.compile(
            f, backend=backend, dynamic=False, isolate_recompiles=True
        )
        opt_b = torch.compile(
            f, backend=backend, dynamic=False, isolate_recompiles=True
        )

        # Fill region a up to its limit with 2 distinct shapes. Both frames
        # reach the limit: 2 main (sin) + 2 resume (add).
        opt_a(torch.randn(3))
        opt_a(torch.randn(4))
        self.assertEqual(len(backend.graphs), 4)
        self.assertEqual(_count_sin_graphs(backend.graphs), 2)
        self.assertEqual(_count_add_graphs(backend.graphs), 2)

        # Third shape in region a hits the per-region limit -> the main frame
        # goes RUN_ONLY and runs eagerly. The post-break code still executes
        # eagerly, but no compiled resume function is invoked, so neither frame
        # produces a new graph.
        opt_a(torch.randn(5))
        self.assertEqual(len(backend.graphs), 4)
        self.assertEqual(_count_sin_graphs(backend.graphs), 2)
        self.assertEqual(_count_add_graphs(backend.graphs), 2)

        # Region b is independent: both its main and resume frames compile.
        opt_b(torch.randn(3))
        self.assertEqual(len(backend.graphs), 6)
        self.assertEqual(_count_sin_graphs(backend.graphs), 3)
        self.assertEqual(_count_add_graphs(backend.graphs), 3)

    @torch._dynamo.config.patch(
        accumulated_recompile_limit=6,
        recompile_limit=4,
        automatic_dynamic_shapes=False,
    )
    def test_isolate_recompiles_accumulated_limit(self):
        """accumulated_recompile_limit is a global safety cap across all
        regions on the same code object. Three regions collectively contribute
        6 entries (2 each), hitting the global cap even though each region
        is below its per-region recompile_limit of 4. New shapes fall back
        to eager via RUN_ONLY."""

        def f(x):
            return x.sin()

        opt_a = torch.compile(
            f, backend="eager", dynamic=False, isolate_recompiles=True
        )
        opt_b = torch.compile(
            f, backend="eager", dynamic=False, isolate_recompiles=True
        )
        opt_c = torch.compile(
            f, backend="eager", dynamic=False, isolate_recompiles=True
        )

        id_a = opt_a._isolate_recompiles_id
        id_b = opt_b._isolate_recompiles_id
        id_c = opt_c._isolate_recompiles_id

        # Region A: 2 compilations (total 2)
        opt_a(torch.randn(1))
        opt_a(torch.randn(2))
        self.assertEqual(len(_get_cache_entries_for_region(f, id_a)), 2)
        self.assertEqual(len(_get_cache_entries_for_region(f, id_b)), 0)
        self.assertEqual(len(_get_cache_entries_for_region(f, id_c)), 0)
        self.assertEqual(_get_total_cache_entry_count(f), 2)

        # Region B: 2 compilations (total 4)
        opt_b(torch.randn(3))
        opt_b(torch.randn(4))
        self.assertEqual(len(_get_cache_entries_for_region(f, id_a)), 2)
        self.assertEqual(len(_get_cache_entries_for_region(f, id_b)), 2)
        self.assertEqual(len(_get_cache_entries_for_region(f, id_c)), 0)
        self.assertEqual(_get_total_cache_entry_count(f), 4)

        # Region C: 2 compilations (total 6 = accumulated_recompile_limit)
        opt_c(torch.randn(5))
        opt_c(torch.randn(6))
        self.assertEqual(len(_get_cache_entries_for_region(f, id_a)), 2)
        self.assertEqual(len(_get_cache_entries_for_region(f, id_b)), 2)
        self.assertEqual(len(_get_cache_entries_for_region(f, id_c)), 2)
        self.assertEqual(_get_total_cache_entry_count(f), 6)

        # All three regions blocked — new shapes fall back to eager
        x7 = torch.randn(7)
        self.assertEqual(opt_a(x7), f(x7))
        self.assertEqual(len(_get_cache_entries_for_region(f, id_a)), 2)

        x8 = torch.randn(8)
        self.assertEqual(opt_b(x8), f(x8))
        self.assertEqual(len(_get_cache_entries_for_region(f, id_b)), 2)

        x9 = torch.randn(9)
        self.assertEqual(opt_c(x9), f(x9))
        self.assertEqual(len(_get_cache_entries_for_region(f, id_c)), 2)
        self.assertEqual(_get_total_cache_entry_count(f), 6)

        # Existing cached shapes still hit cache
        x1 = torch.randn(1)
        self.assertEqual(opt_a(x1), f(x1))

    @torch._dynamo.config.patch(
        accumulated_recompile_limit=4,
        recompile_limit=8,
        automatic_dynamic_shapes=False,
        fail_on_recompile_limit_hit=True,
    )
    def test_isolate_recompiles_accumulated_limit_hard_fail(self):
        """With fail_on_recompile_limit_hit=True, exceeding accumulated_recompile_limit
        across isolated regions raises FailOnRecompileLimitHit."""

        def f(x):
            return x.cos()

        opt_a = torch.compile(
            f, backend="eager", dynamic=False, isolate_recompiles=True
        )
        opt_b = torch.compile(
            f, backend="eager", dynamic=False, isolate_recompiles=True
        )

        id_a = opt_a._isolate_recompiles_id
        id_b = opt_b._isolate_recompiles_id

        # 2 entries each = 4 total = accumulated_recompile_limit
        opt_a(torch.randn(1))
        opt_a(torch.randn(2))
        opt_b(torch.randn(3))
        opt_b(torch.randn(4))
        self.assertEqual(len(_get_cache_entries_for_region(f, id_a)), 2)
        self.assertEqual(len(_get_cache_entries_for_region(f, id_b)), 2)

        with self.assertRaises(FailOnRecompileLimitHit):
            opt_a(torch.randn(5))
        with self.assertRaises(FailOnRecompileLimitHit):
            opt_b(torch.randn(6))

    # ===== RUN_ONLY strategy: per-region persistence after limit hit =====

    @torch._dynamo.config.patch(
        recompile_limit=1,
        automatic_dynamic_shapes=False,
    )
    def test_isolate_recompiles_limit_does_not_skip_other_regions(self):
        """When one region hits its recompile limit and goes RUN_ONLY,
        other regions (both isolated and non-isolated) can still compile."""

        def f(x):
            return x.sin()

        opt_a = torch.compile(
            f, backend="eager", dynamic=False, isolate_recompiles=True
        )
        opt_b = torch.compile(
            f, backend="eager", dynamic=False, isolate_recompiles=True
        )
        opt_default = torch.compile(f, backend="eager", dynamic=False)

        id_a = opt_a._isolate_recompiles_id
        id_b = opt_b._isolate_recompiles_id
        # The two regions and the default bucket are genuinely distinct.
        self.assertNotEqual(id_a, id_b)
        self.assertNotEqual(id_a, -1)

        # Region A compiles once, then hits limit
        opt_a(torch.randn(3))
        self.assertEqual(len(_get_cache_entries_for_region(f, id_a)), 1)
        opt_a(torch.randn(4))
        self.assertEqual(len(_get_cache_entries_for_region(f, id_a)), 1)

        # Region B still compiles
        opt_b(torch.randn(5))
        self.assertEqual(len(_get_cache_entries_for_region(f, id_b)), 1)

        # Default (non-isolated) region still compiles
        opt_default(torch.randn(6))
        self.assertEqual(len(_get_cache_entries_for_region(f, -1)), 1)

    @torch._dynamo.config.patch(
        recompile_limit=1,
        automatic_dynamic_shapes=False,
    )
    def test_isolate_recompiles_region_run_only_persists(self):
        """After hitting the recompile limit, RUN_ONLY is persisted per-region
        in ExtraState.region_strategy_map. Subsequent calls skip the callback
        entirely (no repeated limit-hit warnings). Cached shapes still work."""
        cnt = torch._dynamo.testing.CompileCounter()

        def f(x):
            return x.sin()

        opt_a = torch.compile(f, backend=cnt, dynamic=False, isolate_recompiles=True)
        opt_b = torch.compile(f, backend=cnt, dynamic=False, isolate_recompiles=True)
        id_a = opt_a._isolate_recompiles_id
        id_b = opt_b._isolate_recompiles_id

        # Region A compiles shape 3
        opt_a(torch.randn(3))
        self.assertEqual(cnt.frame_count, 1)
        self.assertEqual(len(_get_cache_entries_for_region(f, id_a)), 1)

        # Region A hits limit — RUN_ONLY set for this region
        opt_a(torch.randn(4))
        self.assertEqual(cnt.frame_count, 1)
        self.assertEqual(len(_get_cache_entries_for_region(f, id_a)), 1)

        # RUN_ONLY persists — callback not re-entered on new shapes
        opt_a(torch.randn(5))
        self.assertEqual(cnt.frame_count, 1)
        self.assertEqual(len(_get_cache_entries_for_region(f, id_a)), 1)

        # Cached shape 3 still produces correct result
        x3 = torch.randn(3)
        self.assertEqual(opt_a(x3), f(x3))
        self.assertEqual(cnt.frame_count, 1)

        # Region B is unaffected
        opt_b(torch.randn(6))
        self.assertEqual(cnt.frame_count, 2)
        self.assertEqual(len(_get_cache_entries_for_region(f, id_b)), 1)

    # ===== Default strategy × region: SKIP inherited, RUN_ONLY not =====

    def test_isolate_recompiles_late_global_skip_overrides_region(self):
        cnt = torch._dynamo.testing.CompileCounter()

        def f(x):
            return x.sin()

        opt = torch.compile(f, backend=cnt, dynamic=False, isolate_recompiles=True)
        region = opt._isolate_recompiles_id
        self.assertNotEqual(region, -1)
        opt(torch.randn(3))
        self.assertEqual(cnt.frame_count, 1)
        self.assertEqual(len(_get_cache_entries_for_region(f, region)), 1)

        torch._dynamo.eval_frame.skip_code(f.__code__)
        x = torch.randn(4)
        self.assertEqual(opt(x), f(x))
        self.assertEqual(cnt.frame_count, 1)
        self.assertEqual(len(_get_cache_entries_for_region(f, region)), 1)

    def test_isolate_recompiles_global_recursive_skip_precedence(self):
        cnt = torch._dynamo.testing.CompileCounter()

        def f(x):
            y = x.sin()
            torch._dynamo.graph_break()
            return y.cos()

        opt = torch.compile(f, backend=cnt, dynamic=False, isolate_recompiles=True)
        self.assertNotEqual(opt._isolate_recompiles_id, -1)
        opt(torch.randn(3))
        self.assertEqual(cnt.frame_count, 2)

        torch._dynamo.eval_frame.set_code_exec_strategy(
            f.__code__,
            FrameExecStrategy(FrameAction.DEFAULT, FrameAction.SKIP),
        )
        opt(torch.randn(4))

        self.assertEqual(cnt.frame_count, 3)

    def test_isolate_recompiles_inherits_default_skip(self):
        """Global SKIP (from skip_code / @torch._dynamo.skip / FX plumbing /
        TorchScript __init__ / etc.) is a correctness decision — the code
        must not be traced. Isolated regions inherit this SKIP, so neither
        the default nor isolated wrapper compiles a skip_code-marked code
        object. Only the automatic RUN_ONLY (from a prior non-isolated
        recompile-limit hit) is prevented from bleeding into regions."""
        cnt = torch._dynamo.testing.CompileCounter()

        def f(x):
            return x.sin()

        torch._dynamo.eval_frame.skip_code(f.__code__)

        opt_default = torch.compile(f, backend=cnt)
        opt_default(torch.randn(3))
        self.assertEqual(cnt.frame_count, 0)
        self.assertEqual(len(_get_cache_entries_for_region(f, -1)), 0)

        opt_iso = torch.compile(f, backend=cnt, isolate_recompiles=True)
        id_iso = opt_iso._isolate_recompiles_id
        # A genuine isolated region (distinct from the default bucket) that
        # nonetheless inherits the global SKIP.
        self.assertNotEqual(id_iso, -1)

        x = torch.randn(3)
        self.assertEqual(opt_iso(x), f(x))
        self.assertEqual(cnt.frame_count, 0)
        self.assertEqual(len(_get_cache_entries_for_region(f, id_iso)), 0)

    def test_isolate_recompiles_ignores_default_run_only(self):
        """Regression for the RUN_ONLY-bleed case: a prior non-isolated
        recompile-limit hit sets RUN_ONLY on extra->strategy. A later
        isolated region on the same code object must not inherit that
        RUN_ONLY and must compile normally."""
        cnt = torch._dynamo.testing.CompileCounter()

        def f(x):
            return x.sin()

        # Trip the non-isolated recompile limit so RUN_ONLY is persisted
        # to extra->strategy (non-isolated bucket).
        with torch._dynamo.config.patch(
            recompile_limit=1, automatic_dynamic_shapes=False
        ):
            opt_default = torch.compile(f, backend=cnt, dynamic=False)
            opt_default(torch.randn(3))
            opt_default(torch.randn(4))  # hits limit → RUN_ONLY persisted
            opt_default(torch.randn(5))  # RUN_ONLY path, no compile
        self.assertEqual(cnt.frame_count, 1)

        # Isolated region must ignore the persisted RUN_ONLY.
        opt_iso = torch.compile(f, backend=cnt, isolate_recompiles=True)
        id_iso = opt_iso._isolate_recompiles_id
        opt_iso(torch.randn(6))
        self.assertEqual(cnt.frame_count, 2)
        self.assertEqual(len(_get_cache_entries_for_region(f, id_iso)), 1)

    # ===== Cache internals: insertion order, fallback, shared bucket =====

    @torch._dynamo.config.patch(recompile_limit=2, automatic_dynamic_shapes=False)
    @torch._dynamo.testing.lru_cache_reordering(True)
    def test_isolate_recompiles_insertion_order_per_region(self):
        """New entries are added at the front of their region's list.
        Interleaved compilations across regions don't mix ordering.
        After hitting recompile_limit, entries are frozen."""

        def f(x):
            return x.sin()

        opt_a = torch.compile(
            f, backend="eager", dynamic=False, isolate_recompiles=True
        )
        opt_b = torch.compile(
            f, backend="eager", dynamic=False, isolate_recompiles=True
        )
        id_a = opt_a._isolate_recompiles_id
        id_b = opt_b._isolate_recompiles_id
        self.assertNotEqual(id_a, id_b)

        # Interleave compilations
        opt_a(torch.randn(3))
        opt_b(torch.randn(10))
        opt_a(torch.randn(4))
        opt_b(torch.randn(11))

        # 4 entries total across the two regions (2 each), not pooled into one.
        self.assertEqual(_get_total_cache_entry_count(f), 4)

        # Newest at front in each region
        entries_a = _get_cache_entries_for_region(f, id_a)
        self.assertEqual(len(entries_a), 2)
        self.assertGreater(
            entries_a[0].compile_id.frame_compile_id,
            entries_a[1].compile_id.frame_compile_id,
        )

        entries_b = _get_cache_entries_for_region(f, id_b)
        self.assertEqual(len(entries_b), 2)
        self.assertGreater(
            entries_b[0].compile_id.frame_compile_id,
            entries_b[1].compile_id.frame_compile_id,
        )

        # Both at limit — no new entries
        opt_a(torch.randn(5))
        self.assertEqual(len(_get_cache_entries_for_region(f, id_a)), 2)
        opt_b(torch.randn(12))
        self.assertEqual(len(_get_cache_entries_for_region(f, id_b)), 2)

    @torch._dynamo.config.patch(automatic_dynamic_shapes=False)
    @torch._dynamo.testing.lru_cache_reordering(True)
    def test_isolate_recompiles_lru_move_to_front(self):
        """On a cache hit, the matched entry moves to the front of its
        region's list (LRU). Verify by inspecting compile_id ordering
        before and after the hit. Also verify cross-region independence."""

        def f(x):
            return x.sin()

        opt_a = torch.compile(
            f, backend="eager", dynamic=False, isolate_recompiles=True
        )
        opt_b = torch.compile(
            f, backend="eager", dynamic=False, isolate_recompiles=True
        )
        id_a = opt_a._isolate_recompiles_id
        id_b = opt_b._isolate_recompiles_id

        # Region A: compile shapes 3, 4, 5.
        # Insertion order (newest at front): [5, 4, 3]
        opt_a(torch.randn(3))
        opt_a(torch.randn(4))
        opt_a(torch.randn(5))

        entries_a = _get_cache_entries_for_region(f, id_a)
        self.assertEqual(len(entries_a), 3)
        ids_before = [e.compile_id for e in entries_a]

        # Region B: compile shapes 6, 7.
        opt_b(torch.randn(6))
        opt_b(torch.randn(7))
        entries_b = _get_cache_entries_for_region(f, id_b)

        # Hit region A with shape 3 (oldest entry, at back) — LRU moves to front
        opt_a(torch.randn(3))
        entries_a_after = _get_cache_entries_for_region(f, id_a)
        ids_after = [e.compile_id for e in entries_a_after]

        # shape-3 entry was last, now first
        self.assertEqual(ids_after[0], ids_before[-1])
        self.assertEqual(ids_after[1], ids_before[0])
        self.assertEqual(ids_after[2], ids_before[1])

        # No new entries — cache hit, not recompilation
        self.assertEqual(len(entries_a_after), 3)

        # Region B order unchanged — LRU on A doesn't affect B
        entries_b_after = _get_cache_entries_for_region(f, id_b)
        self.assertEqual(
            [e.compile_id for e in entries_b_after],
            [e.compile_id for e in entries_b],
        )

    def test_non_isolated_entries_visible_to_isolated(self):
        """Non-isolated entries (bucket -1) are visible to isolated regions
        via read-only fallback when the backend matches. BC friendly —
        isolated compiles reuse existing non-isolated compilations."""
        cnt = torch._dynamo.testing.CompileCounter()

        def f(x):
            return x.exp()

        opt_global = torch.compile(f, backend=cnt)
        opt_global(torch.randn(3))
        self.assertEqual(cnt.frame_count, 1)

        opt_isolated = torch.compile(f, backend=cnt, isolate_recompiles=True)
        opt_isolated(torch.randn(3))
        self.assertEqual(cnt.frame_count, 1)

        # The reuse is genuine cross-bucket fallback: opt_isolated is a real
        # region (not the default), it added no entry of its own, and the reused
        # entry lives in the default (-1) bucket.
        self.assertNotEqual(opt_isolated._isolate_recompiles_id, -1)
        self.assertEqual(
            len(_get_cache_entries_for_region(f, opt_isolated._isolate_recompiles_id)),
            0,
        )
        self.assertEqual(len(_get_cache_entries_for_region(f, -1)), 1)

    @torch._dynamo.config.patch(recompile_limit=8)
    def test_isolate_recompiles_reasons_include_default_bucket(self):
        """Recompile-reason logging for an isolated region must also walk
        the default (-1) bucket. lookup() checks default entries as a
        fallback for isolated regions, so their guard failures are real
        and must not be dropped from the recompile-reason log."""
        default_fails: list[str] = []
        region_fails: list[str] = []

        def record_default(failure):
            default_fails.append(failure.reason)

        def record_region(failure):
            region_fails.append(failure.reason)

        def f(x):
            return x.sum()

        opt_default = torch._dynamo.optimize(
            "eager", guard_fail_fn=record_default, dynamic=False
        )(f)
        opt_isolated = torch._dynamo.optimize(
            "eager",
            guard_fail_fn=record_region,
            dynamic=False,
            isolate_recompiles=True,
        )(f)

        # Populate default bucket with a shape-3 entry.
        opt_default(torch.randn(3))
        # Populate region bucket with a shape-4 entry.
        opt_isolated(torch.randn(4))
        # Recompile in the region: shape-5 misses both buckets.
        # The logging path must report guard failures for BOTH the
        # region's shape-4 entry and the default bucket's shape-3 entry.
        opt_isolated(torch.randn(5))

        self.assertTrue(
            region_fails,
            lambda msg: f"{msg}\nregion entries' guard failures missing: {region_fails}",
        )
        self.assertTrue(
            default_fails,
            lambda msg: f"{msg}\ndefault-bucket entries' guard failures dropped from "
            f"recompile reasons (bug): {default_fails}",
        )
        # Region and default are separate buckets: only shape-3 is in the
        # default bucket; the region holds its own shape-4/5 entries.
        self.assertNotEqual(opt_isolated._isolate_recompiles_id, -1)
        self.assertEqual(len(_get_cache_entries_for_region(f, -1)), 1)
        self.assertEqual(
            len(_get_cache_entries_for_region(f, opt_isolated._isolate_recompiles_id)),
            2,
        )

    @torch._dynamo.config.patch(recompile_limit=8)
    def test_non_isolated_reasons_unchanged(self):
        """Regression: recompile-reason logging for non-isolated compiles
        (id=-1) must still work. The split between cache_entries and
        cache_entries_for_reasons should not have changed this path."""
        fails: list[str] = []

        def f(x):
            return x.sum()

        opt = torch._dynamo.optimize(
            "eager",
            guard_fail_fn=lambda failure: fails.append(failure.reason),
            dynamic=False,
        )(f)

        opt(torch.randn(3))
        opt(torch.randn(4))
        self.assertTrue(
            fails, lambda msg: f"{msg}\nno recompile reasons logged: {fails}"
        )

    @torch._dynamo.config.patch(recompile_limit=8)
    def test_isolate_recompiles_reasons_include_all_default_entries(self):
        """When the default bucket has multiple entries, recompile-reason
        logging from an isolated region must report guard failures from
        each of them, not just one."""
        default_fails: list[str] = []

        def f(x):
            return x.sum()

        opt_default = torch._dynamo.optimize(
            "eager",
            guard_fail_fn=lambda failure: default_fails.append(failure.reason),
            dynamic=False,
        )(f)
        opt_default(torch.randn(3))
        opt_default(torch.randn(4))

        # Prime the region with one entry — recompile-reason logging only
        # fires on subsequent calls (is_recompilation requires the region
        # to already have ≥1 entry).
        opt_iso = torch._dynamo.optimize(
            "eager", dynamic=False, isolate_recompiles=True
        )(f)
        opt_iso(torch.randn(5))
        default_fails.clear()

        # Recompile in the region — shape 6 misses the region entry and
        # both default entries. All three should contribute guard-failure
        # reasons; default_fails must receive both default entries' fails.
        opt_iso(torch.randn(6))

        self.assertGreaterEqual(
            len(default_fails),
            2,
            lambda msg: f"{msg}\nexpected guard failures for both default entries, got {default_fails}",
        )
        # The two default entries (shapes 3, 4) stay in the default bucket; the
        # region's shape-5/6 entries live in its own bucket.
        self.assertNotEqual(opt_iso._isolate_recompiles_id, -1)
        self.assertEqual(len(_get_cache_entries_for_region(f, -1)), 2)

    def test_isolate_recompiles_reset_clears_region_strategy(self):
        """torch._dynamo.reset() must clear region_strategy_map on
        ExtraState. Otherwise a RUN_ONLY persisted by a prior region
        would survive reset and prevent the new region from compiling."""
        cnt = torch._dynamo.testing.CompileCounter()

        def f(x):
            return x.sin()

        with torch._dynamo.config.patch(
            recompile_limit=1, automatic_dynamic_shapes=False
        ):
            opt_a = torch.compile(
                f, backend=cnt, dynamic=False, isolate_recompiles=True
            )
            opt_a(torch.randn(3))
            opt_a(torch.randn(4))  # hits limit → region RUN_ONLY persisted
            self.assertEqual(cnt.frame_count, 1)

        torch._dynamo.reset()

        opt_b = torch.compile(f, backend=cnt, isolate_recompiles=True)
        # Both are genuine isolated regions (distinct from the default bucket);
        # the RUN_ONLY persisted for opt_a's region must not survive reset.
        self.assertNotEqual(opt_a._isolate_recompiles_id, -1)
        self.assertNotEqual(opt_b._isolate_recompiles_id, -1)
        opt_b(torch.randn(5))
        self.assertEqual(cnt.frame_count, 2)

    @torch._dynamo.config.patch(
        recompile_limit=2,
        fail_on_recompile_limit_hit=True,
        automatic_dynamic_shapes=False,
    )
    def test_non_isolated_compiles_share_cache(self):
        """Without isolate_recompiles, two compile calls share bucket -1.
        They share cache hits AND recompile limits."""
        cnt = torch._dynamo.testing.CompileCounter()

        def f(x):
            return x.exp()

        opt_a = torch.compile(f, backend=cnt, dynamic=False)
        opt_b = torch.compile(f, backend=cnt, dynamic=False)

        opt_a(torch.randn(3))
        self.assertEqual(cnt.frame_count, 1)

        # Cache hit from opt_a's entry
        opt_b(torch.randn(3))
        self.assertEqual(cnt.frame_count, 1)

        # New shape from opt_b counts toward shared limit
        opt_b(torch.randn(4))
        self.assertEqual(cnt.frame_count, 2)

        opt_a(torch.randn(4))
        self.assertEqual(cnt.frame_count, 2)

        # Shared limit exceeded
        with self.assertRaises(FailOnRecompileLimitHit):
            opt_a(torch.randn(5))

    @torch._dynamo.config.patch(
        recompile_limit=2,
        fail_on_recompile_limit_hit=True,
        automatic_dynamic_shapes=False,
    )
    def test_different_backends_shared_cache_without_isolate(self):
        """Baseline: without isolate_recompiles, different backends share the
        cache. Entries from backend A count against backend B's limit."""
        cnt_a = torch._dynamo.testing.CompileCounter()
        cnt_b = torch._dynamo.testing.CompileCounter()

        def f(x):
            return x.sum()

        opt_a = torch.compile(f, backend=cnt_a, dynamic=False)
        opt_b = torch.compile(f, backend=cnt_b, dynamic=False)

        opt_a(torch.randn(3))
        opt_a(torch.randn(4))
        self.assertEqual(cnt_a.frame_count, 2)

        with self.assertRaises(FailOnRecompileLimitHit):
            opt_b(torch.randn(5))

    @torch._dynamo.config.patch(
        recompile_limit=2,
        fail_on_recompile_limit_hit=True,
        automatic_dynamic_shapes=False,
    )
    def test_different_backends_independent_with_isolate(self):
        """With isolate_recompiles, different backends get independent buckets."""
        cnt_a = torch._dynamo.testing.CompileCounter()
        cnt_b = torch._dynamo.testing.CompileCounter()

        def f(x):
            return x.sum()

        opt_a = torch.compile(f, backend=cnt_a, dynamic=False, isolate_recompiles=True)
        opt_b = torch.compile(f, backend=cnt_b, dynamic=False, isolate_recompiles=True)

        opt_a(torch.randn(3))
        opt_a(torch.randn(4))
        self.assertEqual(cnt_a.frame_count, 2)

        # B compiles independently
        opt_b(torch.randn(5))
        self.assertEqual(cnt_b.frame_count, 1)
        opt_b(torch.randn(6))
        self.assertEqual(cnt_b.frame_count, 2)

    # ===== Lifecycle: reset, resume functions, GC =====

    def test_isolate_recompiles_reset(self):
        """torch._dynamo.reset() clears all regions."""
        cnt_a = torch._dynamo.testing.CompileCounter()
        cnt_b = torch._dynamo.testing.CompileCounter()

        def f(x):
            return x.cos()

        opt_a = torch.compile(f, backend=cnt_a, isolate_recompiles=True)
        opt_b = torch.compile(f, backend=cnt_b, isolate_recompiles=True)

        opt_a(torch.randn(3))
        opt_b(torch.randn(4))
        self.assertEqual(cnt_a.frame_count, 1)
        self.assertEqual(cnt_b.frame_count, 1)
        # Each region owns one entry; nothing leaked to the default bucket.
        self.assertNotEqual(opt_a._isolate_recompiles_id, opt_b._isolate_recompiles_id)
        self.assertEqual(
            len(_get_cache_entries_for_region(f, opt_a._isolate_recompiles_id)), 1
        )
        self.assertEqual(
            len(_get_cache_entries_for_region(f, opt_b._isolate_recompiles_id)), 1
        )
        self.assertEqual(len(_get_cache_entries_for_region(f, -1)), 0)

        torch._dynamo.reset()

        opt_a(torch.randn(3))
        opt_b(torch.randn(4))
        self.assertEqual(cnt_a.frame_count, 2)
        self.assertEqual(cnt_b.frame_count, 2)

    @torch._dynamo.config.patch(recompile_limit=3)
    def test_isolate_recompiles_resume_function(self):
        """Resume functions from a graph break are bucketed by their region's
        isolate_recompiles_id, both for cache lookup and for the per-region
        recompile limit. Region A exhausting its resume-frame limit leaves
        region B free to compile the same main/resume frames independently
        (they share the backend, so without isolation B would cache-hit A)."""
        cnt = torch._dynamo.testing.CompileCounter()

        mode = {"value": "a"}

        def f(x):
            a = x.sin()
            torch._dynamo.graph_break()
            if mode["value"] == "a":
                return a.cos()
            elif mode["value"] == "b":
                return a.tan()
            elif mode["value"] == "c":
                return a.exp()
            else:
                return a + 1

        opt_a = torch.compile(f, backend=cnt, isolate_recompiles=True)
        opt_b = torch.compile(f, backend=cnt, isolate_recompiles=True)
        self.assertNotEqual(opt_a._isolate_recompiles_id, opt_b._isolate_recompiles_id)

        # Region A, first call: main frame (sin) + resume frame (cos) = 2.
        opt_a(torch.randn(4))
        self.assertEqual(cnt.frame_count, 2)

        # Each new mode recompiles only region A's resume frame (main cached).
        for m, expected in (("b", 3), ("c", 4)):
            mode["value"] = m
            opt_a(torch.randn(4))
            self.assertEqual(cnt.frame_count, expected)

        # Region A's resume frame has 3 entries = recompile_limit. A fourth
        # mode is blocked (runs eager), so no new compile.
        mode["value"] = "d"
        opt_a(torch.randn(4))
        self.assertEqual(cnt.frame_count, 4)

        # Region B is independent: mode "a" would cache-hit region A's main and
        # resume frames without isolation, but here both recompile (+2).
        mode["value"] = "a"
        opt_b(torch.randn(4))
        self.assertEqual(cnt.frame_count, 6)

    def test_isolate_recompiles_gc_wrapper(self):
        """When an isolated compile wrapper is GC'd, orphaned cache entries
        remain. A new torch.compile gets a fresh region and compiles
        independently. reset() clears everything including orphans."""
        import gc

        cnt = torch._dynamo.testing.CompileCounter()

        def f(x):
            return x.sin()

        opt_a = torch.compile(f, backend=cnt, isolate_recompiles=True)
        opt_a(torch.randn(3))
        self.assertEqual(cnt.frame_count, 1)
        self.assertEqual(self._num_cache_entries(f), 1)

        del opt_a
        gc.collect()

        # Orphaned entry persists
        self.assertEqual(self._num_cache_entries(f), 1)

        # Fresh region compiles independently
        opt_b = torch.compile(f, backend=cnt, isolate_recompiles=True)
        opt_b(torch.randn(3))
        self.assertEqual(cnt.frame_count, 2)
        self.assertEqual(self._num_cache_entries(f), 2)

        torch._dynamo.reset()
        self.assertEqual(self._num_cache_entries(f), 0)

    # ===== Debug / introspection =====

    def test_isolate_recompiles_debug_cache_entry_list_deterministic_order(self):
        """_debug_get_cache_entry_list returns entries sorted by
        isolate_recompiles_id for deterministic output."""
        cnt = torch._dynamo.testing.CompileCounter()

        def f(x):
            return x.sin()

        opts = [
            torch.compile(f, backend=cnt, isolate_recompiles=True) for _ in range(6)
        ]
        for opt in reversed(opts):
            opt(torch.randn(3))

        entries = torch._dynamo.eval_frame._debug_get_cache_entry_list(f)
        self.assertEqual(len(entries), 6)

        ids = [e.isolate_recompiles_id for e in entries]
        self.assertEqual(ids, sorted(ids))


instantiate_parametrized_tests(IsolateRecompilesTests)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
