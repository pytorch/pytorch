# Owner(s): ["module: dynamo"]
import gc
import weakref

import torch
import torch._dynamo.testing
import torch._inductor.test_case
from torch._dynamo.eval_frame import _debug_get_cache_entry_list
from torch._dynamo.utils import call_size
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    skipIfCppFakeTensor,
)


class CacheEntryTests(torch._inductor.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_get_cache_entry(self):
        def f(x):
            return x + 1

        torch.compile(f, backend="eager")(torch.randn(5, 5, 5))
        entries = _debug_get_cache_entry_list(f)
        self.assertTrue(len(entries) > 0)

        def g(x):
            return x + 2

        entries = _debug_get_cache_entry_list(g)
        self.assertTrue(len(entries) == 0)

        try:
            _debug_get_cache_entry_list(1)
        except TypeError as e:
            self.assertIn("expected a code object!", str(e))

        # test get cache entry on skipped code object
        def h(x):
            x = x + 1
            torch._dynamo.graph_break()
            return x + 1

        torch.compile(h, backend="eager")(torch.randn(3, 3))

        entries = _debug_get_cache_entry_list(torch._dynamo.graph_break)
        self.assertEqual(len(entries), 0)

    def test_precompile_entry_survives_reset(self):
        from torch._C._dynamo.eval_frame import (
            _debug_get_precompile_entries,
            _load_precompile_entry,
        )

        def fn(x):
            return x + 1

        opt_fn = torch.compile(fn, backend="eager")
        x = torch.randn(3)
        self.assertEqual(opt_fn(x), fn(x))
        guard_manager = torch._dynamo.guards.GuardManagerWrapper()
        guard_ref = weakref.ref(guard_manager)
        _load_precompile_entry(fn.__code__, guard_manager, fn.__code__)
        del guard_manager
        entries = _debug_get_precompile_entries(fn.__code__)
        self.assertEqual(len(entries), 1)

        torch._dynamo.reset()
        self.assertEqual(_debug_get_precompile_entries(fn.__code__), [])
        gc.collect()
        self.assertIsNotNone(guard_ref())
        self.assertIs(entries[0].guard_manager, guard_ref())

    def test_precompile_entry_hit(self):
        from torch._C._dynamo.eval_frame import (
            _load_precompile_entry,
            _reset_precompile_entries,
        )

        def fn(x):
            return x + 1

        def injected(x):
            return x + 42

        args = (torch.randn(3, 2),)

        compiled_fn = torch.compile(fn, backend="eager")
        _load_precompile_entry(
            fn.__code__,
            torch._dynamo.guards.GuardManagerWrapper(),
            injected.__code__,
        )
        self.assertEqual(compiled_fn(*args), injected(*args))
        _reset_precompile_entries(fn.__code__)

        self.assertEqual(compiled_fn(*args), fn(*args))

    def test_precompile_entry_miss(self):
        from torch._C._dynamo.eval_frame import _load_precompile_entry

        def fn(x):
            return x + 1

        guard_manager = torch._C._dynamo.guards.RootGuardManager()
        guard_manager.add_lambda_guard(lambda L: isinstance(L["x"], int), [], None)

        def injected(x):
            return x + 42

        args = (torch.randn(3, 2),)

        compiled_fn = torch.compile(fn, backend="eager")
        _load_precompile_entry(
            fn.__code__,
            torch._dynamo.guards.GuardManagerWrapper(guard_manager),
            injected.__code__,
        )
        self.assertEqual(compiled_fn(*args), fn(*args))

    def test_precompile_entries(self):
        from torch._C._dynamo.eval_frame import (
            _load_precompile_entry,
            _reset_precompile_entries,
        )

        def fn(x):
            return x + 1

        guard_manager_bool = torch._C._dynamo.guards.RootGuardManager()
        guard_manager_bool.add_lambda_guard(
            lambda L: isinstance(L["x"], bool), [], None
        )

        def injected_bool(x: bool):
            return x + 102

        guard_manager_int = torch._C._dynamo.guards.RootGuardManager()
        guard_manager_int.add_lambda_guard(lambda L: isinstance(L["x"], int), [], None)

        def injected_int(x: int):
            return x + 42

        guard_manager_tensor = torch._C._dynamo.guards.RootGuardManager()
        guard_manager_tensor.add_lambda_guard(
            lambda L: isinstance(L["x"], torch.Tensor), [], None
        )

        def injected_tensor(x: torch.Tensor):
            return x + 100

        guard_manager_str = torch._C._dynamo.guards.RootGuardManager()
        guard_manager_str.add_lambda_guard(lambda L: isinstance(L["x"], str), [], None)

        def injected_str(x: str):
            return x + "1"

        args = (torch.randn(3, 2),)

        compiled_fn = torch.compile(fn, backend="eager")
        _load_precompile_entry(
            fn.__code__,
            torch._dynamo.guards.GuardManagerWrapper(guard_manager_bool),
            injected_bool.__code__,
        )

        _load_precompile_entry(
            fn.__code__,
            torch._dynamo.guards.GuardManagerWrapper(guard_manager_int),
            injected_int.__code__,
        )

        _load_precompile_entry(
            fn.__code__,
            torch._dynamo.guards.GuardManagerWrapper(guard_manager_tensor),
            injected_tensor.__code__,
        )

        _load_precompile_entry(
            fn.__code__,
            torch._dynamo.guards.GuardManagerWrapper(guard_manager_str),
            injected_str.__code__,
        )

        self.assertEqual(compiled_fn(*args), injected_tensor(*args))
        self.assertEqual(compiled_fn(True), injected_bool(True))
        self.assertEqual(compiled_fn(10), injected_int(10))
        self.assertEqual(compiled_fn("10"), injected_str("10"))
        _reset_precompile_entries(fn.__code__)

        self.assertEqual(compiled_fn(*args), fn(*args))

    def test_precompile_fail_on_recompile(self):
        from torch._C._dynamo.eval_frame import _load_precompile_entry

        @torch.compiler.disable
        def graph(x, s0):
            return x + s0

        def fn(x):
            nonlocal graph  # Forcing fn and injected to have the same closure.
            return x - 1

        def injected(x):
            s0 = call_size(x, 0)
            return graph(x, s0)

        args = (torch.randn(3, 2),)

        compiled_fn = torch.compile(fn, backend="eager")
        _load_precompile_entry(
            fn.__code__,
            torch._dynamo.guards.GuardManagerWrapper(),
            injected.__code__,
        )
        with torch.compiler.set_stance("fail_on_recompile"):
            self.assertEqual(compiled_fn(*args), injected(*args))

    def test_fail_on_recompile_error_message(self):
        from torch._C._dynamo.eval_frame import (
            _load_precompile_entry,
            _reset_precompile_entries,
        )

        def fn(x):
            return x + 1

        guard_manager_bool = torch._C._dynamo.guards.RootGuardManager()
        guard_manager_bool.add_lambda_guard(
            lambda L: isinstance(L["x"], bool), ["isinstance(L['x'], bool)"], None
        )

        def injected_bool(x: bool):
            return x + 102

        args = (torch.randn(3, 2),)

        compiled_fn = torch.compile(fn, backend="eager")
        _load_precompile_entry(
            fn.__code__,
            torch._dynamo.guards.GuardManagerWrapper(guard_manager_bool),
            injected_bool.__code__,
        )

        try:
            with torch.compiler.set_stance("fail_on_recompile"):
                with self.assertRaisesRegex(
                    RuntimeError, "Failed on the following precompiled guards:"
                ):
                    compiled_fn(*args)
        finally:
            _reset_precompile_entries(fn.__code__)

    @skipIfCppFakeTensor("no Python dispatch cache support")
    def test_dynamo_reset_clears_cache(self):
        """Test that dynamo bytecode and fake tensor caches are freed
        when dynamo reset is called
        """
        from torch._subclasses.fake_tensor import FakeTensorMode

        def fn(x):
            return torch.sin(x)

        opt_fn = torch.compile(backend="eager")(fn)
        opt_fn(torch.randn(3, 3))

        c1 = _debug_get_cache_entry_list(fn.__code__)
        self.assertEqual(len(c1), 1)

        # Under symbolic shapes the dispatch cache lives on the ShapeEnv rather
        # than the process-global FakeTensorMode.cache, so only check the latter
        # is populated when shapes are static.
        if torch._dynamo.config.assume_static_by_default:
            self.assertGreater(len(FakeTensorMode.cache), 0)

        torch._dynamo.reset()
        c2 = _debug_get_cache_entry_list(fn.__code__)
        self.assertEqual(len(c2), 0)
        self.assertEqual(len(FakeTensorMode.cache), 0)

    @torch._dynamo.testing.lru_cache_reordering(True)
    def test_dynamo_cache_move_to_front(self):
        def fn(x, const):
            return x + const

        # dynamic=False forces Dynamo to recompile
        opt_fn = torch.compile(fn, backend="eager", dynamic=False)

        inp = torch.randn(3, 3)

        # NOTE: assumes that each cache entry is guarded
        # on unique Mod instance
        opt_fn(inp, 1)
        opt_fn(inp, 2)
        opt_fn(inp, 3)

        c1 = _debug_get_cache_entry_list(fn.__code__)
        self.assertEqual(len(c1), 3)

        # move cache entry to front
        opt_fn(inp, 2)
        c2 = _debug_get_cache_entry_list(fn.__code__)
        self.assertEqual(c2, [c1[1], c1[0], c1[2]])

    @parametrize("getter", ("debug", "region"))
    @parametrize("isolate_recompiles", (False, True))
    def test_cache_entry_survives_reset(self, getter, isolate_recompiles):
        def fn(x):
            return x + 1

        opt_fn = torch.compile(
            fn, backend="eager", isolate_recompiles=isolate_recompiles
        )
        x = torch.randn(3)
        self.assertEqual(opt_fn(x), fn(x))
        region_id = opt_fn._isolate_recompiles_id
        if getter == "debug":
            entries = _debug_get_cache_entry_list(fn)
        else:
            entries = torch._dynamo.eval_frame._get_cache_entries_for_region(
                fn, region_id
            )
        self.assertEqual(len(entries), 1)
        entry = entries[0]
        code_ref = weakref.ref(entry.code)
        guard_ref = weakref.ref(entry.guard_manager)
        compile_id = entry.compile_id
        trace_annotation = entry.trace_annotation
        entry_hash = hash(entry)

        torch._dynamo.reset()
        self.assertEqual(_debug_get_cache_entry_list(fn), [])
        self.assertEqual(
            torch._dynamo.eval_frame._get_cache_entries_for_region(fn, region_id), []
        )
        gc.collect()
        # Check liveness before dereferencing a potentially freed C++ entry.
        self.assertIsNotNone(code_ref())
        self.assertIsNotNone(guard_ref())
        self.assertIs(entry.code, code_ref())
        self.assertIs(entry.guard_manager, guard_ref())
        self.assertIs(entry.compile_id, compile_id)
        self.assertEqual(entry.trace_annotation, trace_annotation)
        self.assertEqual(entry.isolate_recompiles_id, region_id)
        self.assertEqual(hash(entry), entry_hash)
        # The guard manager outlives its entry, and finds nothing to update.
        eval_frame = torch._C._dynamo.eval_frame
        eval_frame._update_diff_guard_root_manager(entry.guard_manager)
        deleted = torch._dynamo.guards.DeletedGuardManagerWrapper("test")
        self.assertFalse(
            eval_frame._invalidate_cache_entry(entry.guard_manager, deleted)
        )


instantiate_parametrized_tests(CacheEntryTests)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
