# Owner(s): ["oncall: jit"]
import copy
import gc
import io
import pickle
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from threading import Barrier
from unittest.mock import patch

import sympy

import torch
from torch._dispatch.python import enable_python_dispatcher
from torch._dynamo.source import LocalSource
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx._graph_pickler import _ShapeEnvPickleData, _UnpickleState, GraphPickler
from torch.fx.experimental.proxy_tensor import (
    get_proxy_mode,
    get_proxy_slot,
    make_fx,
    ProxyTorchDispatchMode,
    PythonKeyTracer,
    set_proxy_slot,
    thunkify,
)
from torch.fx.experimental.sym_node import SymNode
from torch.fx.experimental.symbolic_shapes import (
    DimDynamic,
    ShapeEnv,
    StatelessSymbolicContext,
)
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    TestCase,
)
from torch.utils._sympy.value_ranges import ValueRanges


class TestSymNodeCache(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def setUp(self):
        super().setUp()
        self.enterContext(torch._dynamo.config.patch(use_cpp_fake_tensor=True))

    def symbol(self, env, name, hint):
        expr = env.create_symbol(
            hint, LocalSource(name), dynamic_dim=DimDynamic.DYNAMIC
        )
        return env.create_symintnode(expr, hint=hint)

    @parametrize("enabled", (False, True))
    @parametrize("fake_mode", (False, True))
    def test_cpp_fake_tensor_flag_controls_cache(self, enabled, fake_mode):
        with torch._dynamo.config.patch(use_cpp_fake_tensor=enabled):
            env = ShapeEnv()
            size = self.symbol(env, "size", 7)
            if enabled:
                self.assertIsInstance(env._native_symnode_cache, torch._C._SymNodeCache)
            else:
                self.assertIsNone(env._native_symnode_cache)
            mode = FakeTensorMode(shape_env=env) if fake_mode else nullcontext()
            before = torch._C._symnode_cache_stats()
            with mode:
                for _ in range(3):
                    result = torch.empty((size, 3), device="meta").numel()
            after = torch._C._symnode_cache_stats()
            self.assertEqual(result.node.expr, size.node.expr * 3)
            if enabled:
                self.assertGreater(after["hits"], before["hits"])
            else:
                self.assertEqual(after, before)

    def test_hits_preserve_result_identity(self):
        env = ShapeEnv()
        size = self.symbol(env, "size", 7)
        before = torch._C._symnode_cache_stats()["hits"]
        results = [torch.empty((size, 3), device="meta").numel() for _ in range(8)]
        self.assertGreater(torch._C._symnode_cache_stats()["hits"], before)
        self.assertEqual(
            [value.node.expr for value in results], [size.node.expr * 3] * 8
        )
        self.assertEqual(len({id(value.node) for value in results}), 8)

    @parametrize("other_backed", (False, True))
    def test_unbacked_cache_hits(self, other_backed):
        env = ShapeEnv()
        size = env.create_unbacked_symint()
        other = (
            self.symbol(env, "other", 7)
            if other_backed
            else env.create_unbacked_symint()
        )
        tensor = torch.empty((size, other), device="meta")
        tensor.numel()
        before = torch._C._symnode_cache_stats()["hits"]
        results = [tensor.clone().numel() for _ in range(3)]
        self.assertGreater(torch._C._symnode_cache_stats()["hits"], before)
        for result in results:
            self.assertEqual(result.node.expr, size.node.expr * other.node.expr)
            self.assertIsNone(result.node.hint)
        self.assertEqual(len({id(result.node) for result in results}), 3)

    @parametrize("hints", ((None, 0), (0, None)))
    def test_absent_and_zero_hints_do_not_share_results(self, hints):
        env = ShapeEnv()
        expr = env.create_unbacked_symint().node.expr
        for hint in hints:
            size = torch.SymInt(SymNode(expr, env, int, hint))
            tensor = torch.empty_strided((2,), (size,), device="meta")
            tensor.unsqueeze(0).stride(0)
            before = torch._C._symnode_cache_stats()["hits"]
            result = tensor.unsqueeze(0).stride(0)
            self.assertGreater(torch._C._symnode_cache_stats()["hits"], before)
            self.assertEqual(result.node.expr, 2 * expr)
            self.assertEqual(result.node.hint, hint)

    @parametrize("pytype,expr", ((int, sympy.Integer(0)), (bool, sympy.false)))
    def test_materialize_constant_without_hint(self, pytype, expr):
        env = ShapeEnv()
        node = SymNode._from_native_cache(expr, env, pytype, None, None, False)
        self.assertEqual(node.expr, expr)
        self.assertIsNone(node.hint)
        self.assertIs(node.shape_env, env)

    def test_unbacked_comparison_cache_hits(self):
        env = ShapeEnv()
        stride = env.create_unbacked_symint()
        env._update_var_to_range(stride.node.expr, ValueRanges(4, 8))
        tensor = torch.empty_strided((2, 3), (stride, 1), device="meta")
        self.assertFalse(tensor.is_contiguous())
        tensor = torch.empty_strided((2, 3), (stride, 1), device="meta")
        before = torch._C._symnode_cache_stats()["hits"]
        with patch.object(
            SymNode, "eq", side_effect=AssertionError("Expected cached comparison")
        ):
            self.assertFalse(tensor.is_contiguous())
        self.assertGreater(torch._C._symnode_cache_stats()["hits"], before)

    def test_unbacked_replacement_invalidates_concrete_query(self):
        env = ShapeEnv()
        size = env.create_unbacked_symint()
        tensor = torch.empty((size, 3), device="meta")
        for _ in range(3):
            self.assertIsInstance(tensor.clone().numel(), torch.SymInt)
        env._set_replacement(size.node.expr, sympy.Integer(7), "cache test")
        self.assertEqual(tensor.clone().numel(), 21)

    @parametrize("optimized", (False, True))
    @parametrize("operand", ("offset", "stride"))
    def test_summation_flags_share_cache(self, optimized, operand):
        env = ShapeEnv()
        a = self.symbol(env, "a", 3)
        b = self.symbol(env, "b", 5)
        c = self.symbol(env, "c", 7)
        other = self.symbol(env, "other", 11)
        expr = a.node._expr + b.node._expr + c.node._expr
        for flag in (optimized, not optimized):
            node = SymNode(expr, env, int, 15, optimized_summation=flag)
            size = torch.SymInt(node)
            offset, stride = (size, other) if operand == "offset" else (other, size)
            tensor = torch.empty_strided((2,), (stride,), device="meta")
            tensor = tensor.as_strided((2,), (stride,), offset)
            before = torch._C._symnode_cache_stats()
            result = tensor.select(0, 1).storage_offset()
            after = torch._C._symnode_cache_stats()
            self.assertEqual(result.node._expr, expr + other.node._expr)
            self.assertEqual(result.node.hint, 26)
            if flag != optimized:
                self.assertEqual(after["misses"], before["misses"])
                self.assertGreater(after["hits"], before["hits"])

    @parametrize("lhs_hint", (7, 13))
    @parametrize("rhs_hint", (11, 17))
    def test_cached_result_preserves_operand_hints(self, lhs_hint, rhs_hint):
        env = ShapeEnv()
        lhs = self.symbol(env, "lhs", 7)
        rhs = self.symbol(env, "rhs", 11)
        for _ in range(3):
            torch.empty((lhs, rhs), device="meta").numel()
        lhs = env.create_symintnode(lhs.node._expr, hint=lhs_hint)
        rhs = env.create_symintnode(rhs.node._expr, hint=rhs_hint)
        for _ in range(3):
            result = torch.empty((lhs, rhs), device="meta").numel()
            self.assertEqual(result.node._expr, lhs.node._expr * rhs.node._expr)
            self.assertEqual(result.node.hint, lhs_hint * rhs_hint)

    @parametrize("backed", (False, True))
    @parametrize("translation_validation", (False, True))
    def test_materialization_after_replacement(self, backed, translation_validation):
        env = ShapeEnv()
        size = self.symbol(env, "size", 7) if backed else env.create_unbacked_symint()
        other = self.symbol(env, "other", 7) if backed else env.create_unbacked_symint()
        expected = torch.empty((2, size), device="meta").stride(0).node
        tensor = torch.empty((2, size), device="meta")
        before = torch._C._symnode_cache_stats()["materializations"]
        env._set_replacement(size.node._expr, other.node._expr, "cache test")
        with (
            patch.object(
                env, "_translation_validation_enabled", translation_validation
            ),
            patch.object(
                env,
                "_maybe_evaluate_static",
                side_effect=AssertionError("Cached hints must not be recomputed"),
            ),
        ):
            result = tensor.stride(0)
        self.assertEqual(
            torch._C._symnode_cache_stats()["materializations"], before + 1
        )
        self.assertEqual(result.node._expr, expected._expr)
        self.assertEqual(result.node.expr, expected.expr)
        self.assertEqual(result.node.hint, 7 if backed else None)
        self.assertIsNone(result.node.constant)
        self.assertIs(result.node.fx_node, False)

    def test_cache_does_not_retain_operand_attributes(self):
        class Marker:
            pass

        env = ShapeEnv()
        size = self.symbol(env, "size", 7)
        marker = Marker()
        reference = weakref.ref(marker)
        size.node.marker = marker
        tensor = torch.empty_strided((2,), (size,), device="meta")
        for _ in range(3):
            tensor.unsqueeze(0).stride(0)
        del tensor, size, marker
        gc.collect()
        self.assertIsNone(reference())

    @parametrize("change", ("replacement", "range"))
    def test_invalidation_preserves_wrapped_integers(self, change):
        env = ShapeEnv()
        size = self.symbol(env, "size", 7)
        other = self.symbol(env, "other", 7)
        tensor = torch.empty_strided((2,), (size,), device="meta")
        for _ in range(3):
            tensor.unsqueeze(0).stride(0)
        if change == "replacement":
            env._set_replacement(size.node._expr, other.node._expr, "cache test")
        else:
            env._update_var_to_range(size.node._expr, ValueRanges(2, 20))
        with patch.object(
            SymNode, "wrap_int", autospec=True, side_effect=SymNode.wrap_int
        ) as wrap_int:
            result = tensor.unsqueeze(0).stride(0)
        self.assertEqual(wrap_int.call_count, 0)
        self.assertEqual(result.node.expr, 2 * size.node.expr)

    @parametrize("operation", ("permute", "split"))
    def test_views_do_not_snapshot_cache_metadata(self, operation):
        sample = torch.empty(5, 5, 5)
        with torch._dynamo.config.patch(use_cpp_fake_tensor=True):
            mode = FakeTensorMode(shape_env=ShapeEnv(), static_shapes=False)
            tensor = mode.from_tensor(
                sample,
                source=LocalSource("input"),
                symbolic_context=StatelessSymbolicContext(
                    dynamic_sizes=[DimDynamic.DYNAMIC] * sample.ndim
                ),
            )
            with mode, enable_python_dispatcher():
                before = torch._C._symnode_cache_stats()["metadata_snapshots"]
                for _ in range(5):
                    if operation == "permute":
                        result = tensor.permute(2, 0, 1)
                    else:
                        result = tensor.split([1, 3, 1])
                self.assertEqual(
                    torch._C._symnode_cache_stats()["metadata_snapshots"], before
                )
                if operation == "permute":
                    self.assertEqual(result.shape, (5, 5, 5))
                else:
                    self.assertEqual(
                        [part.shape for part in result],
                        [(1, 5, 5), (3, 5, 5), (1, 5, 5)],
                    )

    def test_replacement_invalidates_cached_result(self):
        env = ShapeEnv()
        size = self.symbol(env, "size", 7)
        other = self.symbol(env, "other", 7)
        for _ in range(3):
            torch.empty((size, 3), device="meta").numel()
        env._set_replacement(size.node.expr, other.node.expr, "cache test")
        actual = torch.empty((size, 3), device="meta").numel()
        self.assertEqual(actual.node._expr, other.node._expr * 3)

    @parametrize("backed", (False, True))
    def test_range_invalidates_cached_result(self, backed):
        env = ShapeEnv()
        size = self.symbol(env, "size", 10) if backed else env.create_unbacked_symint()
        a = size.node._expr
        operands = [
            self.symbol(env, name, hint) if backed else env.create_unbacked_symint()
            for name, hint in (("b", 9), ("c", 4), ("d", 5))
        ]
        b, c, d = [operand.node._expr for operand in operands]
        if not backed:
            for expr in (b, c, d):
                env._constrain_range_for_size(expr, min=2)
        env._set_replacement(b, c + d, "cache test")
        env._update_var_to_range(a, ValueRanges(2, 100))
        env._set_replacement(a, b + 1, "cache test")

        # Resolving a to c + d + 1 is rejected until it fits a's range.
        tensor = torch.empty_strided((2,), (size,), device="meta")
        for _ in range(3):
            self.assertEqual(tensor.unsqueeze(0).stride(0).node._expr, 2 * b + 2)
        env._update_var_to_range(c, ValueRanges(2, 50))
        env._update_var_to_range(d, ValueRanges(2, 49))
        result = tensor.unsqueeze(0).stride(0)
        self.assertEqual(result.node._expr, 2 * c + 2 * d + 2)

    def test_range_and_guard_parity(self):
        expressions = []
        guards = []
        for enabled in (False, True):
            with torch._dynamo.config.patch(use_cpp_fake_tensor=enabled):
                env = ShapeEnv()
                size = self.symbol(env, "size", 7)
                for _ in range(3):
                    torch.empty((size, 3), device="meta").numel()
                env._update_var_to_range(size.node.expr, ValueRanges(2, 20))
                result = torch.empty((size, 3), device="meta").numel()
                self.assertTrue(result > 10)
                expressions.append(str(result.node.expr))
                guards.append([str(guard.expr) for guard in env.guards])
        self.assertEqual(expressions[0], expressions[1])
        self.assertEqual(guards[0], guards[1])

    def test_cached_concrete_query_is_invalidated(self):
        env = ShapeEnv()
        size = self.symbol(env, "size", 7)
        tensor = torch.empty((size, 3), device="meta")
        for _ in range(3):
            self.assertIsInstance(tensor.clone().numel(), torch.SymInt)
        with env.patch_source_specialization(LocalSource("size"), lambda s: s == 7):
            for _ in range(3):
                self.assertEqual(tensor.clone().numel(), 21)
        result = tensor.clone().numel()
        self.assertIsInstance(result, torch.SymInt)
        self.assertEqual(result.node.expr, size.node.expr * 3)

    @parametrize("enabled", (False, True))
    @parametrize("legacy", (False, True))
    @parametrize("serializer", ("pickle", "torch"))
    def test_pickle_restarts_cache(self, enabled, legacy, serializer):
        env = ShapeEnv()
        original_cache = env._native_symnode_cache
        size = self.symbol(env, "size", 7)
        for _ in range(3):
            torch.empty((size, 3), device="meta").numel()
        if legacy:
            del env._native_symnode_cache

        buffer = io.BytesIO()
        if serializer == "pickle":
            pickle.dump(size, buffer)
        else:
            torch.save(size, buffer)
        buffer.seek(0)
        self.enterContext(torch._dynamo.config.patch(use_cpp_fake_tensor=enabled))
        if serializer == "pickle":
            restored = pickle.load(buffer)
        else:
            restored = torch.load(buffer, weights_only=False)

        restored_env = restored.node.shape_env
        cache = restored_env._native_symnode_cache
        if enabled:
            self.assertIsInstance(cache, torch._C._SymNodeCache)
            self.assertIsNot(cache, original_cache)
        else:
            self.assertIsNone(cache)
        self.assertTrue(restored > 3)
        result = torch.empty((restored, 3), device="meta").numel()
        self.assertEqual(result.node.expr, 3 * size.node._expr)
        data = _ShapeEnvPickleData(restored_env).data
        self.assertNotIn("_native_symnode_cache", data)

    def test_graph_pickler_invalidates_retained_tensor(self):
        env = ShapeEnv()
        mode = FakeTensorMode(shape_env=env)
        cache = env._native_symnode_cache
        size = self.symbol(env, "size", 7)
        tensor = torch.empty((size, 3), device="meta")
        for _ in range(3):
            self.assertIsInstance(tensor.clone().numel(), torch.SymInt)
        with env.patch_source_specialization(LocalSource("size"), lambda s: s == 7):
            for _ in range(3):
                self.assertEqual(tensor.clone().numel(), 21)
            self.assertIs(GraphPickler.loads(GraphPickler.dumps(env), mode), env)
            self.assertIs(env._native_symnode_cache, cache)
            for _ in range(3):
                self.assertEqual(tensor.clone().numel(), 21)
        result = tensor.clone().numel()
        self.assertIsInstance(result, torch.SymInt)
        self.assertEqual(result.node._expr, 3 * size.node._expr)

    def test_graph_pickler_restore_clears_concrete_query(self):
        env = ShapeEnv()
        mode = FakeTensorMode(shape_env=env)
        size = self.symbol(env, "size", 7)
        tensor = torch.empty((size, 3), device="meta")
        for _ in range(3):
            self.assertIsInstance(tensor.clone().numel(), torch.SymInt)
        data = GraphPickler.dumps(env)
        env._set_replacement(size.node._expr, sympy.Integer(7), "cache test")
        for _ in range(3):
            self.assertEqual(tensor.clone().numel(), 21)
        self.assertIs(GraphPickler.loads(data, mode), env)
        result = tensor.clone().numel()
        self.assertIsInstance(result, torch.SymInt)
        self.assertEqual(result.node._expr, 3 * size.node._expr)

    @parametrize("enabled", (False, True))
    def test_graph_pickler_ignores_serialized_native_cache(self, enabled):
        self.enterContext(torch._dynamo.config.patch(use_cpp_fake_tensor=enabled))
        env = ShapeEnv()
        mode = FakeTensorMode(shape_env=env)
        cache = env._native_symnode_cache
        data = _ShapeEnvPickleData(env)
        self.assertNotIn("_native_symnode_cache", data.data)
        data.data["_native_symnode_cache"] = torch._C._SymNodeCache()
        self.assertIs(data.unpickle(_UnpickleState(mode)), env)
        self.assertIs(env._native_symnode_cache, cache)

    def test_concurrent_shared_adapter_initialization(self):
        env = ShapeEnv()
        size = self.symbol(env, "size", 7)
        torch.empty_strided((2,), (size,), device="meta").unsqueeze(0).stride(0)
        # empty_strided clones the stride adapter after computing storage size.
        tensor = torch.empty_strided((2,), (size,), device="meta")
        before = torch._C._symnode_cache_stats()
        barrier = Barrier(4)

        def query(_):
            barrier.wait(timeout=30)
            return tensor.unsqueeze(0).stride(0)

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(query, range(4)))
        after = torch._C._symnode_cache_stats()
        self.assertEqual(after["metadata_snapshots"], before["metadata_snapshots"] + 1)
        self.assertEqual(after["misses"], before["misses"])
        self.assertEqual(
            [value.node._expr for value in results], [2 * size.node._expr] * 4
        )
        self.assertEqual(len({id(value.node) for value in results}), 4)

    def test_concurrent_shared_adapter_materialization(self):
        env = ShapeEnv()
        size = self.symbol(env, "size", 7)
        torch.empty((2, size), device="meta").stride(0)
        # The contiguous stride is a lazy native multiplication cache hit.
        tensor = torch.empty((2, size), device="meta")
        before = torch._C._symnode_cache_stats()["materializations"]
        barrier = Barrier(4)

        def query(_):
            barrier.wait(timeout=30)
            return tensor.stride(0)

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(query, range(4)))
        self.assertEqual(
            torch._C._symnode_cache_stats()["materializations"], before + 1
        )
        self.assertEqual([value.node._expr for value in results], [size.node._expr] * 4)
        self.assertEqual(len({id(value.node) for value in results}), 1)

    def test_proxy_and_unbacked_paths(self):
        def fn(x):
            first = x.view(x.shape[0], -1)
            second = x.view(x.shape[0], -1)
            return first + second

        sample = torch.randn(5, 3, 2)
        graph = make_fx(fn, tracing_mode="symbolic")(sample)
        self.assertEqual(graph(sample), fn(sample))
        changed = torch.randn(8, 3, 2)
        self.assertEqual(graph(changed), fn(changed))
        env = ShapeEnv()
        size = env.create_unbacked_symint()
        result = torch.empty((size, 3), device="meta").numel()
        self.assertEqual(result.node.expr, size.node.expr * sympy.Integer(3))

    @parametrize("backed", (False, True))
    def test_warm_cache_preserves_provenance(self, backed):
        import torch._logging._internal as logging_internal
        import torch.fx.experimental.sym_node as sym_node

        env = ShapeEnv()
        size = self.symbol(env, "size", 7) if backed else env.create_unbacked_symint()
        tensor = torch.empty_strided((2,), (size,), device="meta")
        for _ in range(3):
            tensor.unsqueeze(0).stride(0)
        before = torch._C._symnode_cache_stats()["hits"]
        with (
            patch.object(logging_internal, "GET_DTRACE_STRUCTURED", True),
            patch.object(logging_internal, "trace_structured"),
            patch.object(sym_node, "dtrace_structured") as recorded,
        ):
            result = tensor.unsqueeze(0).stride(0)
        self.assertEqual(torch._C._symnode_cache_stats()["hits"], before)
        self.assertIn(
            "expression_created", [call.args[0] for call in recorded.call_args_list]
        )
        self.assertEqual(result.node.expr, 2 * size.node.expr)

    def test_warm_cache_preserves_literal_validation(self):
        env = ShapeEnv()
        size = self.symbol(env, "size", 7)
        tensor = torch.empty_strided((2,), (size,), device="meta")
        for _ in range(3):
            tensor.unsqueeze(0).stride(0)
        wrap_int = SymNode.wrap_int
        literals = []

        def checked_wrap(node, value):
            result = wrap_int(node, value)
            literals.append(result)
            return result

        with (
            patch.object(env, "_translation_validation_enabled", True),
            patch.object(env, "_create_fx_call_function", return_value=(None, False)),
            patch.object(SymNode, "wrap_int", checked_wrap),
        ):
            result = tensor.unsqueeze(0).stride(0)
        self.assertTrue(literals)
        for literal in literals:
            self.assertEqual(literal.fx_node, literal.constant)
        self.assertEqual(result.node.expr, 2 * size.node.expr)

    def test_warm_cache_preserves_predispatch_proxy(self):
        env = ShapeEnv()
        a = self.symbol(env, "a", 7)
        b = self.symbol(env, "b", 11)
        size = env.create_symintnode(a.node._expr * b.node._expr, hint=77)
        tensor = torch.empty_strided((2,), (size,), device="meta")
        for _ in range(3):
            tensor.unsqueeze(0).stride(0)

        tracer = PythonKeyTracer()
        tracer.graph = torch.fx.Graph()
        tracer.root = torch.nn.Module()
        proxy = tracer.create_proxy("placeholder", "stride", (), {})
        set_proxy_slot(tensor.stride(0), tracer, thunkify(tracer, lambda: proxy))
        mode = ProxyTorchDispatchMode(tracer, "symbolic", pre_dispatch=True)
        with mode:
            # The proxy stays active when a higher-order op masks dispatch keys.
            key = torch._C.DispatchKey.PreDispatch
            include = torch._C._dispatch_tls_local_include_set().remove(key)
            exclude = (
                torch._C._dispatch_tls_local_exclude_set()
                | torch._C.DispatchKeySet(key)
            )
            before = torch._C._symnode_cache_stats()["hits"]
            with torch._C._ForceDispatchKeyGuard(include, exclude):
                self.assertIs(get_proxy_mode(), mode)
                result = tensor.unsqueeze(0).stride(0)
                node = get_proxy_slot(result, tracer).force().node
                self.assertIn(proxy.node, node.all_input_nodes)
            self.assertEqual(torch._C._symnode_cache_stats()["hits"], before)
        self.assertEqual(result.node.expr, 2 * size.node.expr)

    def test_cache_does_not_retain_environment(self):
        env = ShapeEnv()
        size = self.symbol(env, "size", 7)
        for _ in range(3):
            torch.empty((size, 3), device="meta").numel()
        duplicate = copy.deepcopy(env._native_symnode_cache)
        duplicate.clear()
        reference = weakref.ref(env)
        del size, env
        ShapeEnv._inner_evaluate_expr.cache_clear()
        gc.collect()
        self.assertIsNone(reference())


instantiate_parametrized_tests(TestSymNodeCache)

if __name__ == "__main__":
    run_tests()
