# Owner(s): ["module: dsl-native-ops"]

import contextlib
import warnings
from threading import Event, Thread
from unittest.mock import patch

import torch
import torch._dynamo.trace_rules as trace_rules
import torch._native.registry as registry_module
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    set_warn_always_context,
    skipIfTorchDynamo,
    TestCase,
)


class _CowStateWrapperTensor(torch.Tensor):
    elem: torch.Tensor

    __slots__ = ["elem"]

    @staticmethod
    def __new__(cls, elem):
        out = torch.Tensor._make_wrapper_subclass(
            cls,
            elem.size(),
            dtype=elem.dtype,
            layout=elem.layout,
            device=elem.device,
            requires_grad=elem.requires_grad,
            strides=elem.stride(),
            storage_offset=elem.storage_offset(),
        )
        out.elem = elem
        return out

    def __tensor_flatten__(self):
        return ["elem"], None

    @staticmethod
    def __tensor_unflatten__(inner_tensors, metadata, outer_size, outer_stride):
        return _CowStateWrapperTensor(inner_tensors["elem"])

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        raise AssertionError("unexpected dispatch")


def _restore_override_libs(registry, saved):
    r"""Restore surviving libraries; return whether destroyed handles need rebuilding."""
    clobbered = [
        key for key, lib in saved.items() if registry._override_libs.get(key) is not lib
    ]
    registry._override_libs.clear()
    registry._override_libs.update(
        {key: lib for key, lib in saved.items() if key not in clobbered}
    )
    return bool(clobbered)


class _RegistryFixture(TestCase):
    def setUp(self):
        super().setUp()
        self.registry = registry_module

        self._filters = self.enterContext(contextlib.ExitStack())
        self._filters.enter_context(
            torch.backends.python_native.m._preserve_filter_state()
        )
        self._saved = {
            "graphs": dict(self.registry._graphs),
            "libs": dict(self.registry._libs),
            "override_libs": dict(self.registry._override_libs),
            "eager_overrides": dict(self.registry._eager_overrides),
            # Restore compile routes before their scoped operators disappear.
            "decomp_overrides": dict(self.registry._native_decomp_overrides),
            "dsl_map": {
                k: list(v) for k, v in self.registry._dsl_name_to_lib_graph.items()
            },
            "op_map": {
                k: list(v) for k, v in self.registry._op_symbol_to_lib_graph.items()
            },
            "dk_map": {
                k: list(v) for k, v in self.registry._dispatch_key_to_lib_graph.items()
            },
        }

        self.registry._graphs.clear()
        self.registry._dsl_name_to_lib_graph.clear()
        self.registry._op_symbol_to_lib_graph.clear()
        self.registry._dispatch_key_to_lib_graph.clear()

    def tearDown(self):
        # Preserve production libraries; destroy test replacements before rebuilding fallbacks.
        saved_override_libs = self._saved["override_libs"]
        for key, lib in list(self.registry._override_libs.items()):
            if saved_override_libs.get(key) is not lib:
                lib._destroy()
        rebuild = _restore_override_libs(self.registry, saved_override_libs)

        # Keep cached _native definitions and fake kernels alive for later registrations.
        self.registry._graphs.clear()
        self.registry._graphs.update(self._saved["graphs"])
        self.registry._libs.clear()
        self.registry._libs.update(self._saved["libs"])
        self.registry._dsl_name_to_lib_graph.clear()
        for k, v in self._saved["dsl_map"].items():
            self.registry._dsl_name_to_lib_graph[k] = list(v)
        self.registry._op_symbol_to_lib_graph.clear()
        for k, v in self._saved["op_map"].items():
            self.registry._op_symbol_to_lib_graph[k] = list(v)
        self.registry._dispatch_key_to_lib_graph.clear()
        for k, v in self._saved["dk_map"].items():
            self.registry._dispatch_key_to_lib_graph[k] = list(v)
        self.registry._native_decomp_overrides.clear()
        self.registry._native_decomp_overrides.update(self._saved["decomp_overrides"])
        self.registry._eager_overrides.clear()
        self.registry._eager_overrides.update(self._saved["eager_overrides"])
        self._filters.close()
        if rebuild:
            self.registry._register_all_overrides()


@instantiate_parametrized_tests
@skipIfTorchDynamo("Runtime registry tests exercise the dispatcher directly")
class TestRegistryRuntime(_RegistryFixture):
    r"""Exercise real dispatcher routes with isolated registration state."""

    def _install(self, op_symbol, dispatch_key, lib_symbol="aten"):
        """Build the graph then push it through the real registration path."""
        self.registry._register_overrides_from_graph(
            lib_symbol,
            op_symbol,
            dispatch_key,
            self.registry._graphs[(lib_symbol, op_symbol, dispatch_key)],
        )

    def _deferred_op(self, suffix: str) -> tuple[str, torch._ops.OpOverload]:
        name = "_test_deferred_" + suffix
        definition = self.enterContext(
            torch.library._scoped_library("torch_nn", "FRAGMENT")
        )
        definition.define(f"{name}(Tensor x) -> Tensor")
        native = self.enterContext(
            torch.library._scoped_library("torch_nn", "IMPL", "CPU")
        )
        native.impl(name, lambda x: x + 1)
        return name, getattr(torch.ops.torch_nn, name).default

    def _register_unary_override(
        self,
        name: str,
        group: registry_module.DeferredInstallation | None = None,
        *,
        required: bool = False,
        dsl: str = "deferred",
        cond: registry_module._OpCondFn | None = None,
        impl: registry_module._OpImplFn | None = None,
        eager_guard: registry_module._OpCondFn | None = None,
    ) -> None:
        if cond is None and not required:
            cond = self.registry._always_true
        self.registry.register_op_override(
            dsl,
            "torch_nn",
            name,
            "CPU",
            cond,
            impl if impl is not None else lambda x: x + 2,
            installation=group,
            unconditional_override=required,
            eager_guard=eager_guard,
        )

    def test_reorder_graphs_from_user_function_basic(self) -> None:
        name, op = self._deferred_op("ordering")
        for dsl, offset in (("dsl_c", 3), ("dsl_a", 1), ("dsl_b", 2)):
            self._register_unary_override(
                name, dsl=dsl, impl=lambda x, offset=offset: x + offset
            )
        self._install(name, "CPU", "torch_nn")
        x = torch.tensor([2.0])
        self.assertEqual(op(x), x + 3)

        def alphabetical(op, key, graph):
            return sorted(graph, key=lambda node: node.dsl_name)

        self.registry.reorder_graphs_from_user_function(
            alphabetical, reregister_overrides=True
        )
        self.assertEqual(op(x), x + 1)

    def test_reorder_graphs_from_user_function_error_handling(self) -> None:
        name, op = self._deferred_op("ordering_error")
        self._register_unary_override(name)
        self._install(name, "CPU", "torch_nn")

        def fail(op, key, graph):
            raise ValueError("ordering failed")

        with self.assertLogs("torch._native.registry", level="WARNING") as log:
            self.registry.reorder_graphs_from_user_function(
                fail, reregister_overrides=True
            )
        self.assertIn("Graph transformation failed", log.records[0].getMessage())
        self.assertEqual(op(torch.tensor([2.0])), torch.tensor([4.0]))

    @parametrize("value", (None, "nonexistent.module.function"))
    def test_get_user_ordering_fn(self, value: str | None) -> None:
        from torch._native import get_user_ordering_fn

        self.addCleanup(get_user_ordering_fn.cache_clear)
        env = (
            {} if value is None else {"TORCH_PYTHON_NATIVE_USER_GRAPH_ORDER_FN": value}
        )
        with patch.dict("os.environ", env, clear=True):
            get_user_ordering_fn.cache_clear()
            if value is None:
                self.assertIsNone(get_user_ordering_fn())
            else:
                with self.assertRaisesRegex(ValueError, "Could not resolve"):
                    get_user_ordering_fn()

    def test_aot_coverage_precedes_operator_predicates(self) -> None:
        from torch._native import aot_manifest

        name, op = self._deferred_op("aot")
        calls = []

        class Coverage:
            def covers(self, args, kwargs) -> bool:
                size = args[0].numel()
                calls.append(size)
                return size == 1

        for matches in (False, True):

            def cond(x: torch.Tensor, matches: bool = matches) -> bool:
                if x.numel() == 1:
                    raise AssertionError("predicate ran for an AOT-covered call")
                return matches

            self._register_unary_override(
                name, dsl="test_dsl", cond=cond, impl=lambda x: torch.full_like(x, 42)
            )
        with patch.object(aot_manifest, "get_coverage", return_value=Coverage()):
            self._install(name, "CPU", "torch_nn")
        self.assertEqual(op(torch.ones(1)), torch.full((1,), 2.0))
        self.assertEqual(op(torch.ones(2)), torch.full((2,), 42.0))
        self.assertEqual(calls, [1, 2])

    def test_deferred_installation_preserves_preinit_controls(self) -> None:
        name, op = self._deferred_op("controls")
        callbacks = []
        started, release = Event(), Event()

        def resolve() -> tuple[bool, None]:
            started.set()
            if not release.wait(5):
                raise RuntimeError("support resolution was blocked")
            return True, None

        group = self.registry.DeferredInstallation(
            schedule=callbacks.append, resolve=resolve
        )
        for value in (2, 3):
            self._register_unary_override(
                name, group, impl=lambda x, value=value: x + value
            )

        def reverse(op, key, graph):
            return list(reversed(graph))

        self.registry.reorder_graphs_from_user_function(
            reverse, reregister_overrides=True
        )
        cached = self.registry.native_decomp_table(overrides_only=True)[op]
        self.registry.reorder_graphs_from_user_function(
            reverse, reregister_overrides=True
        )
        thread = Thread(target=callbacks[0], daemon=True)
        thread.start()
        try:
            self.assertTrue(started.wait(5))
            self.registry.deregister_op_overrides(disable_dsl_names="deferred")
        finally:
            release.set()
            thread.join(5)
        self.assertFalse(thread.is_alive())
        x = torch.tensor([2.0])
        self.assertEqual(op(x), x + 1)
        self.registry.reenable_op_overrides(enable_dsl_names="deferred")
        self.assertEqual(op(x), x + 2)
        self.assertEqual(cached(x), x + 3)

    @parametrize("outcome", ("ready", "unavailable", "resolve_error", "schedule_error"))
    def test_deferred_installation_resolves_once(self, outcome: str) -> None:
        self.enterContext(set_warn_always_context(True))
        self.enterContext(warnings.catch_warnings())
        warnings.simplefilter("error")
        name, op = self._deferred_op("once")
        calls, plans = [], []

        def resolve():
            calls.append(None)
            if outcome == "resolve_error":
                raise RuntimeError("backend unavailable")
            return outcome == "ready", lambda x: x.numel() == 1

        def schedule(callback):
            plans.append(self.registry.native_decomp_table(overrides_only=True)[op])
            if outcome == "schedule_error":
                raise RuntimeError("backend unavailable")
            callback()

        group = self.registry.DeferredInstallation(schedule=schedule, resolve=resolve)
        self._register_unary_override(name, group)
        self.registry._register_all_overrides()
        if outcome == "ready":
            from torch._native import aot_manifest

            with patch.object(
                aot_manifest, "get_coverage", side_effect=RuntimeError("routing failed")
            ):
                with self.assertRaisesRegex(RuntimeError, "routing failed"):
                    self.registry.reenable_op_overrides(enable_dsl_names="deferred")
        group._activate()
        group._start()
        self.registry.deregister_op_overrides(disable_dsl_names="deferred")
        self.registry.reenable_op_overrides(enable_dsl_names="deferred")
        x = torch.tensor([2.0])
        self.assertEqual(op(x), x + (2 if outcome == "ready" else 1))
        self.assertEqual(op(x.expand(2)), x.expand(2) + 1)
        if outcome == "ready":
            self.assertEqual(plans[0](x), x + 2)
        else:
            self.assertIs(plans[0](x), NotImplemented)
        self.assertEqual(calls, [] if outcome == "schedule_error" else [None])

    @parametrize("phase", ("prepare", "schedule"))
    def test_required_deferred_failure_precedes_routing(self, phase: str) -> None:
        name, op = self._deferred_op("required_failure")

        def schedule(callback):
            if phase == "schedule":
                raise RuntimeError("backend unavailable")

        group = self.registry.DeferredInstallation(schedule=schedule)
        self._register_unary_override(name, group, required=True)
        self._register_unary_override(
            name,
            dsl="guarded",
            impl=lambda x: x,
            eager_guard=lambda x: self.fail("guard ran before required failure"),
        )
        if phase == "prepare":
            with patch.object(
                self.registry,
                "_register_node_impl",
                side_effect=RuntimeError("backend unavailable"),
            ):
                with self.assertRaisesRegex(RuntimeError, "backend unavailable"):
                    self.registry._register_all_overrides()
        self.registry._register_all_overrides()
        compile = self.registry.native_decomp_table(overrides_only=True)[op]
        for route in (op, compile):
            with self.assertRaisesRegex(
                RuntimeError, "Required deferred installation"
            ) as error:
                route(torch.tensor([2.0]))
            self.assertEqual(str(error.exception.__cause__), "backend unavailable")

    @parametrize("inline", (False, True))
    def test_foreign_failure_disables_its_owner_and_activating_group(
        self, inline: bool
    ) -> None:
        name, op = self._deferred_op("foreign_failure")
        second, op2 = self._deferred_op("foreign_secondary")
        callbacks = []

        def schedule(callback):
            callbacks.append(callback)
            if inline:
                callback()

        def resolve():
            foreign_node.node_id = ""
            return True, None

        group = self.registry.DeferredInstallation(schedule=schedule, resolve=resolve)
        foreign = self.registry.DeferredInstallation(schedule=schedule)
        self._register_unary_override(name, group)
        self._register_unary_override(second, group)
        self._register_unary_override(name, foreign, dsl="foreign", required=True)
        foreign_node = self.registry._graphs[("torch_nn", name, "CPU")][-1]
        self.registry._register_all_overrides()
        cached = self.registry.native_decomp_table(overrides_only=True)[op2]
        if not inline:
            for callback in callbacks:
                callback()
        x = torch.tensor([2.0])
        with self.assertRaisesRegex(RuntimeError, "Required deferred installation"):
            op(x)
        self.assertEqual(op2(x), x + 1)
        self.assertIs(cached(x), NotImplemented)
        healthy_name, healthy_op = self._deferred_op("after_foreign_failure")
        healthy = self.registry.DeferredInstallation(schedule=schedule)
        self._register_unary_override(healthy_name, healthy)
        self._install(healthy_name, "CPU", "torch_nn")
        if not inline:
            callbacks[-1]()
        self.assertEqual(healthy_op(x), x + 2)

    @parametrize("inline", (False, True))
    def test_failed_repair_does_not_block_callback_activation(
        self, inline: bool
    ) -> None:
        name, op = self._deferred_op("repair_failure")
        callbacks, keys = [], []

        def schedule(callback):
            callbacks.append(callback)
            if inline:
                callback()

        def resolve():
            bad, _ = self._deferred_op("bad_repair")
            self._register_unary_override(bad, dsl="broken", impl=lambda x: x)
            key = ("torch_nn", bad, "CPU")
            keys.append(key)
            self.registry._graphs[key][-1].node_id = ""
            self.registry._activation_context.rebuild.add(key)
            return True, None

        group = self.registry.DeferredInstallation(schedule=schedule, resolve=resolve)
        self._register_unary_override(name, group)
        self.registry._register_all_overrides()
        if not inline:
            callbacks[0]()
        x = torch.tensor([2.0])
        self.assertEqual(op(x), x + 2)
        with self.assertRaisesRegex(ValueError, "non-empty node_id"):
            self.registry._register_overrides_from_graph(
                *keys[0], self.registry._graphs[keys[0]]
            )
        healthy_name, healthy_op = self._deferred_op("after_failed_repair")
        healthy = self.registry.DeferredInstallation(schedule=schedule)
        self._register_unary_override(healthy_name, healthy)
        self._install(healthy_name, "CPU", "torch_nn")
        if not inline:
            callbacks[-1]()
        self.assertEqual(healthy_op(x), x + 2)

    @parametrize("phase", ("prepare", "install", "late_prepare", "required_install"))
    def test_deferred_installation_rolls_back_partial_installation(
        self, phase: str
    ) -> None:
        first, op1 = self._deferred_op("partial_a")
        second, op2 = self._deferred_op("partial_b")
        callbacks = []
        broken, required = False, phase == "required_install"

        def compatible(*args: object, **kwargs: object) -> bool:
            if broken:
                raise AssertionError("failed installation's guard was called")
            return True

        group = self.registry.DeferredInstallation(
            schedule=callbacks.append,
            resolve=None if required else lambda: (True, compatible),
        )
        self._register_unary_override(first, dsl="other", impl=lambda x: x + 4)
        for name in (first, second):
            self._register_unary_override(name, group, required=required)
        if phase != "prepare":
            self.registry._register_all_overrides()
            cached = self.registry.native_decomp_table(overrides_only=True)
        if phase == "late_prepare":
            callbacks[0]()
            self._register_unary_override(
                second, dsl="broken_ordinary", cond=lambda x: False
            )
        target = (
            "_register_graph" if phase.endswith("install") else "_register_node_impl"
        )
        original = getattr(self.registry, target)

        def fail(*args, **kwargs):
            nonlocal broken
            if target == "_register_graph":
                original(*args, **kwargs)
                if args[1] != second:
                    return
            else:
                node = args[1]
                if node.dsl_name == "broken_ordinary":
                    raise RuntimeError("ordinary preparation failed")
                if node.installation is not group:
                    return original(*args, **kwargs)
            broken = True
            raise RuntimeError("installation failed")

        with patch.object(self.registry, target, side_effect=fail):
            if phase == "prepare":
                self.registry._register_all_overrides()
            elif phase == "late_prepare":
                with self.assertRaisesRegex(
                    RuntimeError, "ordinary preparation failed"
                ):
                    self.registry.reenable_op_overrides(enable_dsl_names="deferred")
            else:
                callbacks[0]()
        x = torch.tensor([2.0])
        if required:
            for route in (op1, op2, cached[op1], cached[op2]):
                with self.assertRaisesRegex(
                    RuntimeError, "Required deferred installation"
                ):
                    route(x)
        else:
            self.assertEqual(op1(x), x + 4)
            self.assertEqual(op2(x), x + 1)
        if phase == "late_prepare":
            self.assertEqual(cached[op1](x), x + 4)
            self.assertIs(cached[op2](x), NotImplemented)
        self.registry.deregister_op_overrides(disable_dsl_names="other")
        self.registry.reenable_op_overrides(enable_dsl_names="deferred")
        for route in (op1, op2):
            if required:
                with self.assertRaisesRegex(
                    RuntimeError, "Required deferred installation"
                ):
                    route(x)
            else:
                self.assertEqual(route(x), x + 1)

    def test_teardown_restores_the_fallback_of_a_replaced_override(self):
        r"""Rebuilding a replaced library must capture the original fallback."""

        # `torch.equal`, not `assertEqual`: the latter compares through
        # `torch.isclose`, which multiplies by rtol and re-enters the very
        # override under test with a float argument the captured Tensor-overload
        # fallback cannot take.
        def mul():
            return torch.ops.aten.mul.Tensor(torch.tensor([2.0]), torch.tensor([4.0]))

        key = ("aten", "mul.Tensor", "CPU")
        try:
            # Stands in for an override that was live before setUp. It declines
            # every call, so what the op returns is entirely its fallback.
            self.registry.register_op_override(
                "test_dsl",
                "aten",
                "mul.Tensor",
                "CPU",
                lambda *a, **k: False,
                lambda a, b: torch.full_like(a, 11.0),
            )
            self._install("mul.Tensor", "CPU")
            self._saved["override_libs"][key] = self.registry._override_libs[key]
            self._saved["graphs"][key] = list(self.registry._graphs[key])
            self.assertTrue(torch.equal(mul(), torch.tensor([8.0])))

            # The test's own override replaces it at the same key.
            self.registry.register_op_override(
                "test_dsl",
                "aten",
                "mul.Tensor",
                "CPU",
                lambda *a, **k: True,
                lambda a, b: torch.full_like(a, 99.0),
            )
            self._install("mul.Tensor", "CPU")
            self.assertTrue(torch.equal(mul(), torch.tensor([99.0])))

            # What tearDown does, in the order it does it.
            saved_override_libs = self._saved["override_libs"]
            for k, lib in list(self.registry._override_libs.items()):
                if saved_override_libs.get(k) is not lib:
                    lib._destroy()
            rebuild = _restore_override_libs(self.registry, saved_override_libs)
            self.registry._graphs.clear()
            self.registry._graphs.update(self._saved["graphs"])
            if rebuild:
                self.registry._register_all_overrides()

            self.assertTrue(torch.equal(mul(), torch.tensor([8.0])))
        finally:
            # The stand-in was added to the snapshot, so drop it again or the
            # real tearDown would preserve it for the rest of the process.
            self._saved["override_libs"].pop(key, None)
            self._saved["graphs"].pop(key, None)

    def test_native_binding_tracks_library_replacement_and_cleanup(self) -> None:
        routes = []
        for offset in (2, 20):
            name, op = self._deferred_op(f"binding_{offset}")
            self._register_unary_override(
                name, impl=lambda x, offset=offset: x + offset
            )
            self._install(name, "CPU", "torch_nn")
            node = self.registry._graphs[("torch_nn", name, "CPU")][0]
            compile = self.registry.native_decomp_table(overrides_only=True)[op]
            routes.append((name, op, node.node_id, compile, offset))
        x = torch.tensor([2.0])
        for name, op, node_id, compile, offset in routes:
            self.assertEqual(op(x), x + offset)
            self.assertEqual(compile(x), x + offset)
            with torch.library._scoped_library("_native", "IMPL", "CPU") as lib:
                lib.impl(node_id, lambda x: x + 70)
                self.assertEqual(op(x), x + 70)
                self.assertEqual(compile(x), x + 70)
            self.assertEqual(op(x), x + offset)
            self.assertEqual(compile(x), x + offset)
            self.registry._destroy_override("torch_nn", name, "CPU")
            self.assertEqual(op(x), x + 1)
            self.assertEqual(compile(x), x + offset)

    @parametrize("mode", ("true", "false", "raise", "miss", "cond_error"))
    def test_runtime_initialization_falls_through(self, mode: str) -> None:
        name, op = self._deferred_op("runtime_plan")
        calls = []

        def cond(x, dsl):
            if dsl == "first" and mode == "cond_error":
                raise RuntimeError("predicate failed")
            return mode != "miss" if dsl == "first" else x.numel() == 1

        def initialize(dsl):
            calls.append(dsl)
            if dsl == "first" and mode == "raise":
                raise RuntimeError("runtime hook failed")
            return dsl != "first" or mode != "false"

        for dsl, offset in (("first", 2), ("second", 20)):
            self.registry.register_op_override(
                dsl,
                "torch_nn",
                name,
                "CPU",
                lambda x, dsl=dsl: cond(x, dsl),
                lambda x, offset=offset: x + offset,
                try_initialize_runtime=lambda dsl=dsl: initialize(dsl),
            )
        self._install(name, "CPU", "torch_nn")
        compile = self.registry.native_decomp_table(overrides_only=True)[op]
        x = torch.tensor([2.0])
        expected_compile = 20 if mode in ("miss", "cond_error") else 2
        self.assertEqual(compile(x), x + expected_compile)
        self.assertEqual(calls, [])
        if mode in ("raise", "cond_error"):
            message = "runtime hook failed" if mode == "raise" else "predicate failed"
            with self.assertRaisesRegex(RuntimeError, message):
                op(x)
        else:
            self.assertEqual(op(x), x + (2 if mode == "true" else 20))
        expected = [] if mode in ("miss", "cond_error") else ["first"]
        if mode in ("false", "miss"):
            expected.append("second")
        self.assertEqual(calls, expected)
        self.assertEqual(compile(x), x + expected_compile)
        self.assertEqual(calls, expected)
        if mode == "false":
            self.assertEqual(op(x.expand(2)), x.expand(2) + 1)

    @parametrize(
        "state,guard,matched",
        [
            ("folded", False, True),
            ("folded", True, True),
            ("folded", True, False),
            ("session", None, False),
        ],
    )
    def test_compiler_state_preserves_eager_routing(
        self, state, guard, matched
    ) -> None:
        cond_calls = []

        def cond(*args):
            self.assertEqual(
                getattr(self.registry._router_active, "on", False), state == "folded"
            )
            cond_calls.append(None)
            return matched

        self.registry.register_op_override(
            "test_dsl",
            "aten",
            "mul.Tensor",
            "CPU",
            cond,
            lambda a, b: torch.full_like(a, 42.0),
            eager_guard=None if guard is None else lambda *args: guard,
        )
        self._install("mul.Tensor", "CPU")
        context = (
            patch.object(torch.compiler, "is_dynamo_compiling", return_value=True)
            if state == "folded"
            else torch.compiler._compile_session_context()
        )
        with context:
            out = torch.ops.aten.mul.Tensor(
                torch.tensor([2.0, 3.0]), torch.tensor([4.0, 5.0])
            )
        self.assertEqual(
            out.tolist(),
            [42.0, 42.0] if matched and guard is not False else [8.0, 15.0],
        )
        self.assertEqual(len(cond_calls), int(guard is not False))
        self.assertFalse(getattr(self.registry._router_active, "on", False))

    @parametrize("allow_guard", (None, False, True))
    def test_dynamo_shortcut_preserves_cow_fallback(
        self, allow_guard: bool | None
    ) -> None:
        r"""COW inputs retain their storage state through guarded compiled calls."""
        sentinel_called = [False]

        def cond(*a: object, **k: object) -> bool:
            sentinel_called[0] = True
            return allow_guard is True

        def impl(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return torch.full_like(a, 42.0)

        def guard(a: torch.Tensor, b: torch.Tensor) -> bool:
            self.assertTrue(torch._C._is_cow_tensor(a))
            return bool(allow_guard)

        self.registry.register_op_override(
            "test_dsl",
            "aten",
            "mul.Tensor",
            "CPU",
            cond,
            impl,
            eager_guard=guard if allow_guard is not None else None,
        )
        self._install("mul.Tensor", "CPU")

        @torch.compile(backend="eager")
        def fn(a, b):
            with torch.device("cpu"):
                return torch.mul(a, b)

        a = torch._lazy_clone(torch.tensor([2.0, 3.0]))
        b = torch._lazy_clone(torch.tensor([4.0, 5.0]))
        self.assertTrue(torch._C._is_cow_tensor(a))
        self.assertTrue(torch._C._is_cow_tensor(b))

        out = fn(a, b)

        expected = [42.0, 42.0] if allow_guard else [8.0, 15.0]
        self.assertEqual(out.tolist(), expected)
        self.assertEqual(sentinel_called[0], allow_guard is not False)
        self.assertTrue(torch._C._is_cow_tensor(a))
        self.assertTrue(torch._C._is_cow_tensor(b))

    def test_dynamo_guards_on_cow_state(self):
        @torch.compile(backend="eager")
        def fn(a):
            return torch._C._is_cow_tensor(a)

        self.assertFalse(fn(torch.tensor([2.0, 3.0])))
        self.assertTrue(fn(torch._lazy_clone(torch.tensor([2.0, 3.0]))))

    def test_dynamo_graph_breaks_on_sourceless_cow_state(self):
        @torch.compile(backend="eager")
        def fn(a):
            return torch._C._is_cow_tensor(a.view_as(a))

        self.assertFalse(fn(torch.tensor([2.0, 3.0])))
        self.assertTrue(fn(torch._lazy_clone(torch.tensor([2.0, 3.0]))))

    def test_dynamo_graph_breaks_on_mutated_cow_state(self):
        @torch.compile(backend="eager")
        def fn(a):
            a.add_(1)
            return torch._C._is_cow_tensor(a)

        self.assertFalse(fn(torch._lazy_clone(torch.tensor([2.0, 3.0]))))

    def test_dynamo_graph_breaks_after_lazy_clone_changes_cow_state(self):
        @torch.compile(backend="inductor")
        def fn(a):
            clone = a._lazy_clone()
            return torch._C._is_cow_tensor(a), torch._C._is_cow_tensor(clone)

        self.assertEqual(
            fn(torch.tensor([2.0, 3.0])),
            (True, True),
        )

    def test_dynamo_graph_breaks_after_lazy_clone_function_changes_cow_state(self):
        fn_id = id(torch._lazy_clone)
        prior_trace_rule_state = (
            fn_id in trace_rules._allowed_callable_ids,
            fn_id in trace_rules._disallowed_callable_ids,
            fn_id in trace_rules._nonstrict_trace_callable_ids,
        )
        # torch._lazy_clone normally stays out of the FX graph. Force it into
        # the graph here to cover the defensive call_function scan.
        if fn_id in trace_rules._disallowed_callable_ids:
            trace_rules._disallowed_callable_ids.remove(fn_id)
        trace_rules._allowed_callable_ids.add(fn_id)
        try:
            torch._dynamo.reset()

            @torch.compile(backend="eager")
            def fn(a):
                clone = torch._lazy_clone(a)
                return torch._C._is_cow_tensor(a), torch._C._is_cow_tensor(clone)

            self.assertEqual(
                fn(torch.tensor([2.0, 3.0])),
                (True, True),
            )
        finally:
            if fn_id in trace_rules._allowed_callable_ids:
                trace_rules._allowed_callable_ids.remove(fn_id)
            if fn_id in trace_rules._disallowed_callable_ids:
                trace_rules._disallowed_callable_ids.remove(fn_id)
            if fn_id in trace_rules._nonstrict_trace_callable_ids:
                trace_rules._nonstrict_trace_callable_ids.remove(fn_id)
            if prior_trace_rule_state[0]:
                trace_rules._allowed_callable_ids.add(fn_id)
            if prior_trace_rule_state[1]:
                trace_rules._disallowed_callable_ids.add(fn_id)
            if prior_trace_rule_state[2]:
                trace_rules._nonstrict_trace_callable_ids.add(fn_id)
            torch._dynamo.reset()

    def test_dynamo_graph_breaks_after_lazy_clone_view_changes_cow_state(self):
        @torch.compile(backend="eager")
        def fn(a):
            view = a.view(-1)
            clone = view._lazy_clone()
            return (
                torch._C._is_cow_tensor(a),
                torch._C._is_cow_tensor(view),
                torch._C._is_cow_tensor(clone),
            )

        self.assertEqual(
            fn(torch.tensor([2.0, 3.0])),
            (True, True, True),
        )

    def test_cow_guard_misses_on_fake_tensor(self):
        from torch._dynamo.guards import _cow_tensor_matches

        with FakeTensorMode():
            fake = torch.empty(2)

        self.assertFalse(_cow_tensor_matches(fake, False))
        self.assertFalse(_cow_tensor_matches(fake, True))

    def test_is_cow_tensor_rejects_python_tensor_subclasses(self):
        x = _CowStateWrapperTensor(torch.tensor([2.0, 3.0]))
        with self.assertRaisesRegex(
            RuntimeError, "_is_cow_tensor is not defined for Python tensor subclasses"
        ):
            torch._C._is_cow_tensor(x)

    def test_dynamo_graph_breaks_on_subclass_cow_state(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(a):
            return torch._C._is_cow_tensor(a)

        x = _CowStateWrapperTensor(torch.tensor([2.0, 3.0]))
        with self.assertRaisesRegex(
            Exception, "COW tensor check on Python tensor subclass"
        ):
            fn(x)

    def test_dynamo_allows_previously_mutated_cow_state(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(a):
            return torch._C._is_cow_tensor(a)

        x = torch.tensor([2.0, 3.0])
        x.add_(1)
        self.assertFalse(fn(x))

    @parametrize("strict", (True, False))
    def test_export_rejects_cow_state(self, strict: bool) -> None:
        class Mod(torch.nn.Module):
            def forward(self, a: torch.Tensor) -> torch.Tensor:
                if torch._C._is_cow_tensor(a):
                    return a + 1
                return a + 2

        error = (
            "COW tensor check during export"
            if strict
            else "_is_cow_tensor is not defined for Python tensor subclasses"
        )
        with self.assertRaisesRegex(Exception, error):
            torch.export.export(
                Mod(),
                (torch._lazy_clone(torch.tensor([2.0, 3.0])),),
                strict=strict,
            )

    def test_no_recursion_in_aten_backward_formula(self):
        r"""The bmm backward fallback must bypass its override router."""

        def cond(*a, **k):
            # False so every call hits the fallback — this isolates the
            # "native kernel called via fallback must not re-enter the router"
            # property.
            return False

        def impl(a, b):
            raise AssertionError("impl should not be called when cond=False")

        self.registry.register_op_override("test_dsl", "aten", "bmm", "CPU", cond, impl)
        self._install("bmm", "CPU")

        a = torch.randn(2, 3, 4, requires_grad=True)
        b = torch.randn(2, 4, 5, requires_grad=True)
        expected = a.detach() @ b.detach()
        out = torch.bmm(a, b)
        self.assertEqual(out, expected)

        out.sum().backward()
        self.assertEqual(a.grad.shape, a.shape)
        self.assertEqual(b.grad.shape, b.shape)
        self.assertTrue((a.grad != 0).any())
        self.assertTrue((b.grad != 0).any())

    @parametrize("control", ("disable", "empty"))
    def test_registry_controls_restore_native_dispatch(self, control: str) -> None:
        name, op = self._deferred_op("controls_plain")
        self._register_unary_override(name, dsl="test_dsl")
        self._install(name, "CPU", "torch_nn")
        x = torch.tensor([2.0])
        self.assertEqual(op(x), x + 2)
        if control == "disable":
            self.registry.deregister_op_overrides(disable_dsl_names="test_dsl")
        else:
            key = ("torch_nn", name, "CPU")
            self.registry._graphs[key] = []
            self.registry._cleanup_and_reregister_graph(*key, [])
        self.assertEqual(op(x), x + 1)
        if control == "disable":
            self.registry.reenable_op_overrides(enable_dsl_names="test_dsl")
            self.assertEqual(op(x), x + 2)

    def test_fake_tensor_shape_inference(self) -> None:
        def fail(*args):
            raise AssertionError("implementation or runtime initialization ran")

        self.registry.register_op_override(
            "test_dsl",
            "aten",
            "mul.Tensor",
            "CPU",
            self.registry._always_true,
            fail,
            try_initialize_runtime=fail,
        )
        self._install("mul.Tensor", "CPU")
        with FakeTensorMode():
            a = torch.empty(3, 4, dtype=torch.float32)
            b = torch.empty(3, 4, dtype=torch.float32)
            out = torch.ops.aten.mul.Tensor(a, b)
        self.assertEqual(out.shape, torch.Size([3, 4]))
        self.assertEqual(out.dtype, torch.float32)

    @parametrize("deferred", (False, True))
    def test_unconditional_override_cond_none(self, deferred: bool) -> None:
        r"""Required routes compile before readiness and survive filters except masking."""
        callbacks = []
        group = (
            self.registry.DeferredInstallation(schedule=callbacks.append)
            if deferred
            else None
        )

        def impl(a, b):
            if a.numel() > 2:
                raise RuntimeError("unsupported input")
            return torch.full_like(a, 5.0)

        self.registry.register_op_override(
            "test_dsl",
            "aten",
            "mul.Tensor",
            "CPU",
            None,
            impl,
            installation=group,
            unconditional_override=True,
        )
        self._install("mul.Tensor", "CPU")
        a, b = torch.tensor([2.0, 3.0]), torch.tensor([4.0, 5.0])
        mul = torch.ops.aten.mul.Tensor
        compile = self.registry.native_decomp_table(overrides_only=True)[mul]
        self.assertEqual(compile(a, b).tolist(), [5.0, 5.0])
        if deferred:
            callbacks[0]()
        self.assertEqual(mul(a, b).tolist(), [5.0, 5.0])
        self.registry.deregister_op_overrides(disable_dsl_names="test_dsl")
        self.assertEqual(mul(a, b).tolist(), [5.0, 5.0])
        with torch._native._unconditional_masked():
            self.assertEqual(mul(a, b).tolist(), [8.0, 15.0])
        self.assertEqual(mul(a, b).tolist(), [5.0, 5.0])
        with self.assertRaisesRegex(RuntimeError, "unsupported input"):
            mul(torch.ones(3), torch.ones(3))

    @parametrize(
        "option",
        (
            "runtime",
            "support",
            "guard",
            "unconditional_guard",
            "meta",
            "composite_implicit",
            "composite_explicit",
            "namespace",
            "missing_cond",
        ),
    )
    def test_incompatible_override_options_are_rejected(self, option: str) -> None:
        group = self.registry.DeferredInstallation(
            schedule=lambda fn: fn(), resolve=lambda: (True, None)
        )
        options, message = {
            "runtime": (
                dict(unconditional_override=True, try_initialize_runtime=lambda: True),
                "try_initialize_runtime cannot be provided",
            ),
            "support": (
                dict(unconditional_override=True, installation=group),
                "Unconditional overrides cannot use",
            ),
            "guard": (
                dict(installation=group, eager_guard=lambda *args: True),
                "Deferred installation supplies its own eager guard",
            ),
            "unconditional_guard": (
                dict(unconditional_override=True, eager_guard=lambda *args: True),
                "Unconditional overrides cannot use",
            ),
            "meta": (dict(dispatch_key="Meta"), "dispatch_key="),
            "composite_implicit": (
                dict(dispatch_key="CompositeImplicitAutograd"),
                "dispatch_key=",
            ),
            "composite_explicit": (
                dict(dispatch_key="CompositeExplicitAutograd"),
                "dispatch_key=",
            ),
            "namespace": (dict(lib_symbol="_native"), "is not overridable"),
            "missing_cond": (dict(cond=None), "cond must be provided"),
        }[option]
        namespace = options.pop("lib_symbol", "aten")
        key = options.pop("dispatch_key", "CPU")
        cond = options.pop("cond", self.registry._always_true)
        with self.assertRaisesRegex(ValueError, message):
            self.registry.register_op_override(
                "test_dsl",
                namespace,
                "mul.Tensor",
                key,
                cond,
                lambda a, b: a,
                **options,
            )


@instantiate_parametrized_tests
@skipIfTorchDynamo("Runtime registry tests exercise the dispatcher directly")
class TestRegistryNonAtenNamespace(_RegistryFixture):
    r"""Exercise backend overrides of scoped CompositeExplicitAutograd operators."""

    NS = "_native_registry_test"
    NS2 = "_native_registry_test2"
    MISSING_NS = "_native_registry_missing_ns"

    def setUp(self):
        super().setUp()

        # These throwaway namespaces are not on the production allowlist.
        self._stack = self.enterContext(contextlib.ExitStack())
        self._stack.enter_context(
            patch.object(
                self.registry,
                "_ALLOWED_LIB_SYMBOLS",
                self.registry._ALLOWED_LIB_SYMBOLS
                | {self.NS, self.NS2, self.MISSING_NS},
            )
        )

        # A throwaway namespace with one op whose only kernel is composite,
        # matching the shape of a `torch.library.custom_op` definition.
        self.lib = self._stack.enter_context(
            torch.library._scoped_library(self.NS, "DEF")
        )
        self.lib.define("twice(Tensor self) -> Tensor")
        self.lib.impl("twice", lambda x: x * 2, "CompositeExplicitAutograd")
        self.op = getattr(torch.ops, self.NS).twice.default

        # A second namespace defining the SAME op symbol, so the tests below
        # exercise the per-op-symbol maps the widened keys share. Its
        # fallback triples rather than doubles, to tell the two apart.
        self.lib2 = self._stack.enter_context(
            torch.library._scoped_library(self.NS2, "DEF")
        )
        self.lib2.define("twice(Tensor self) -> Tensor")
        self.lib2.impl("twice", lambda x: x * 3, "CompositeExplicitAutograd")
        self.op2 = getattr(torch.ops, self.NS2).twice.default

    def _install(self, lib_symbol, op_symbol="twice", dispatch_key="CPU"):
        key = (lib_symbol, op_symbol, dispatch_key)
        self.registry._register_overrides_from_graph(
            lib_symbol, op_symbol, dispatch_key, self.registry._graphs[key]
        )

    def _register(
        self,
        cond,
        impl,
        lib_symbol: str | None = None,
        *,
        installation: registry_module.DeferredInstallation | None = None,
    ) -> None:
        self.registry.register_op_override(
            "test_dsl",
            lib_symbol or self.NS,
            "twice",
            "CPU",
            cond,
            impl,
            installation=installation,
        )

    def test_deferred_namespace_routes_and_teardown(self) -> None:
        callbacks = []
        group = self.registry.DeferredInstallation(schedule=callbacks.append)
        self._register(
            lambda x: True, lambda x: torch.full_like(x, 99.0), installation=group
        )
        self._install(self.NS)
        x = torch.tensor([1.0, 2.0])
        self.assertEqual(self.op(x), x * 2)
        self.assertEqual(
            self.registry.native_decomp_table(overrides_only=True)[self.op](x),
            torch.full_like(x, 99.0),
        )
        callbacks[0]()
        self.assertEqual(self.op(x), torch.full_like(x, 99.0))
        self.registry._graphs[(self.NS, "twice", "CPU")] = []
        self._install(self.NS)
        self.assertEqual(self.op(x), x * 2)
        self.assertNotIn(
            self.op, self.registry.native_decomp_table(overrides_only=True)
        )

    def test_cond_false_falls_back_to_composite_kernel(self):
        def impl(x):
            raise AssertionError("impl must not run when cond is False")

        self._register(lambda *a, **k: False, impl)
        self._install(self.NS)
        self.assertEqual(self.op(torch.tensor([1.0, 2.0])), torch.tensor([2.0, 4.0]))

    def test_teardown_leaves_no_decomposition_router(self):
        before = self.registry.native_decomp_table(overrides_only=True)
        self._register(lambda x: True, lambda x: torch.full_like(x, 99.0))
        self._install(self.NS)
        x = torch.tensor([1.0])
        self.assertEqual(
            self.registry.native_decomp_table(overrides_only=True)[self.op](x),
            torch.full_like(x, 99.0),
        )
        self.tearDown()
        self.assertEqual(self.op(x), x * 2)
        after = self.registry.native_decomp_table(overrides_only=True)
        self.assertNotIn(self.op, after)
        self.assertEqual(after.keys(), before.keys())

    def _register_both(self):
        self._register(lambda *a, **k: True, lambda x: torch.full_like(x, 99.0))
        self._register(
            lambda *a, **k: True,
            lambda x: torch.full_like(x, 7.0),
            lib_symbol=self.NS2,
        )
        self._install(self.NS)
        self._install(self.NS2)

    def test_op_symbol_filters_are_namespace_blind(self):
        r"""Symbol filters match bare names across namespaces, never qualified names."""
        self._register_both()
        x = torch.tensor([1.0, 2.0])

        self.registry.deregister_op_overrides(disable_op_symbols=[f"{self.NS}::twice"])
        self.assertEqual(self.op(x), torch.full_like(x, 99.0))
        self.assertEqual(self.op2(x), torch.full_like(x, 7.0))

        self.registry.deregister_op_overrides(disable_op_symbols=["twice"])
        self.assertEqual(self.op(x), x * 2)
        self.assertEqual(self.op2(x), x * 3)

        self.registry.reenable_op_overrides(enable_op_symbols=["twice"])
        self.assertEqual(self.op(x), torch.full_like(x, 99.0))
        self.assertEqual(self.op2(x), torch.full_like(x, 7.0))

    def test_get_dsl_operations_reports_one_namespace(self):
        """Reporting is scoped: the throwaway namespace's op appears only when
        asked for, and never in the default `aten` view."""
        self._register(lambda *a, **k: True, lambda x: x)
        self.assertEqual(
            self.registry.get_dsl_operations("test_dsl", lib_symbol=self.NS),
            ["twice"],
        )
        self.assertNotIn("twice", self.registry.get_dsl_operations("test_dsl"))

    @parametrize("order", ("ordinary_first", "deferred_first"))
    def test_undefined_op_raises_on_install(self, order: str) -> None:
        r"""Ordinary nodes propagate missing-symbol errors in either node order."""
        group = self.registry.DeferredInstallation(schedule=lambda fn: fn())
        nodes = [("test_dsl", None), ("deferred", group)]
        if order == "deferred_first":
            nodes.reverse()
        for backend, installation in nodes:
            self.registry.register_op_override(
                backend,
                self.MISSING_NS,
                "twice",
                "CPU",
                lambda x: True,
                lambda x: x,
                installation=installation,
            )
        with self.assertRaisesRegex(AttributeError, "not found; is the namespace"):
            self._install(self.MISSING_NS)


if __name__ == "__main__":
    run_tests()
