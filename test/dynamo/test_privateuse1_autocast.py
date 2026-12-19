# Owner(s): ["module: dynamo"]

import sys
import types
import typing
import unittest
from unittest import mock

import torch
from torch._dynamo.test_case import run_tests, TestCase
from torch._dynamo.testing import EagerAndRecordGraphs
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
)


BACKEND = torch._C._get_privateuse1_backend_name()


class PassthroughAutocast(torch.amp.autocast_mode.autocast):
    _dynamo_autocast_passthrough = True

    def __init__(self, dtype=None, enabled=True, cache_enabled=None):
        super().__init__(
            BACKEND, dtype=dtype, enabled=enabled, cache_enabled=cache_enabled
        )


class TestPrivateUse1Autocast(TestCase):
    hw_classification = HardwareClassification.GENERIC

    @classmethod
    def setUpClass(cls):
        # Device-module registration is process-global, so keep these tests in
        # a dedicated file and process.
        if hasattr(torch, BACKEND):
            raise unittest.SkipTest(f"torch.{BACKEND} is already registered")
        super().setUpClass()
        device_module = types.ModuleType(f"torch.{BACKEND}")
        device_module.amp = types.SimpleNamespace()
        device_module.get_amp_supported_dtype = lambda: [
            torch.float16,
            torch.bfloat16,
        ]
        device_module._is_in_bad_fork = lambda: False
        device_module.manual_seed_all = lambda seed: None
        torch._register_device_module(BACKEND, device_module)
        cls.device_module = device_module
        cls._registered_device_module = True

    @classmethod
    def tearDownClass(cls):
        try:
            if cls._registered_device_module:
                # _register_device_module has no unregister API; these tests
                # own their temporary registration and clean it up directly.
                delattr(torch, BACKEND)
                sys.modules.pop(f"torch.{BACKEND}", None)
        finally:
            super().tearDownClass()

    def assert_enter_autocast_args(self, backend, expected):
        nodes = [
            node
            for node in backend.graphs[0].graph.nodes
            if node.target is torch.amp._enter_autocast
        ]
        self.assertEqual(len(nodes), 1)
        self.assertEqual(nodes[0].args, expected)

    def assert_no_enter_autocast(self, graph):
        self.assertFalse(
            any(node.target is torch.amp._enter_autocast for node in graph.graph.nodes)
        )

    def test_non_autocast_fast_path_does_not_query_backend(self):
        from torch._dynamo.variables import torch as torch_variables

        with mock.patch.object(
            torch_variables, "_get_privateuse1_autocast"
        ) as get_privateuse1_autocast:
            self.assertFalse(torch_variables._is_privateuse1_autocast(object))
            get_privateuse1_autocast.assert_not_called()

    def test_registered_wrapper_routes_in_graph(self):
        class BackendAutocast(torch.amp.autocast_mode.autocast):
            _dynamo_autocast_passthrough = True

            def __init__(self, enabled=True, dtype=torch.float16, cache_enabled=True):
                super().__init__(
                    BACKEND,
                    dtype=dtype,
                    enabled=enabled,
                    cache_enabled=cache_enabled,
                )

        device_module = self.device_module
        with mock.patch.object(
            device_module.amp, "autocast", BackendAutocast, create=True
        ):
            backend = EagerAndRecordGraphs()

            @torch.compile(backend=backend, fullgraph=True)
            def fn(x):
                with device_module.amp.autocast():
                    return x + 1

            x = torch.randn(4)
            self.assertEqual(fn(x), x + 1)

        self.assert_enter_autocast_args(backend, (BACKEND, torch.float16, True, True))

    def test_registered_module_entrypoint_routes_in_graph(self):
        class BackendAutocast(torch.amp.autocast_mode.autocast):
            _dynamo_autocast_passthrough = True

            def __init__(self, enabled=True, dtype=torch.float16, cache_enabled=True):
                super().__init__(
                    BACKEND,
                    dtype=dtype,
                    enabled=enabled,
                    cache_enabled=cache_enabled,
                )

        device_module = self.device_module
        with mock.patch.object(
            device_module.amp, "autocast", BackendAutocast, create=True
        ):
            backend = EagerAndRecordGraphs()

            @torch.compile(backend=backend, fullgraph=True)
            def fn(x):
                with getattr(torch, BACKEND).amp.autocast():
                    return x + 1

            x = torch.randn(4)
            self.assertEqual(fn(x), x + 1)

        self.assert_enter_autocast_args(backend, (BACKEND, torch.float16, True, True))

    def test_wrapper_argument_binding(self):
        class BackendAutocast(torch.amp.autocast_mode.autocast):
            _dynamo_autocast_passthrough = True

            def __init__(self, enabled=True, dtype=torch.float16, cache_enabled=True):
                super().__init__(
                    BACKEND, dtype=dtype, enabled=enabled, cache_enabled=cache_enabled
                )

        calls = [
            ((False, torch.bfloat16, False), {}),
            ((), {"dtype": torch.bfloat16, "enabled": False, "cache_enabled": False}),
        ]
        with mock.patch.object(
            self.device_module.amp, "autocast", BackendAutocast, create=True
        ):
            for args, kwargs in calls:
                with self.subTest(args=args, kwargs=kwargs):
                    torch._dynamo.reset()
                    backend = EagerAndRecordGraphs()

                    def fn(x):
                        with BackendAutocast(*args, **kwargs):
                            return x + 1, torch.is_autocast_enabled(BACKEND)

                    x = torch.randn(4)
                    expected = fn(x)
                    actual = torch.compile(backend=backend, fullgraph=True)(fn)(x)
                    self.assertEqual(actual, expected)
                    self.assert_enter_autocast_args(
                        backend, (BACKEND, torch.bfloat16, False, False)
                    )

    def test_invalid_wrapper_arguments_raise_observed_type_error(self):
        class BackendAutocast(torch.amp.autocast_mode.autocast):
            _dynamo_autocast_passthrough = True

            def __init__(self, dtype=None, enabled=True, cache_enabled=None):
                super().__init__(
                    BACKEND,
                    dtype=dtype,
                    enabled=enabled,
                    cache_enabled=cache_enabled,
                )

        with mock.patch.object(
            self.device_module.amp, "autocast", BackendAutocast, create=True
        ):
            for args, kwargs in [
                ((), {"device_type": "cpu"}),
                ((None, True, None, False), {}),
                ((None,), {"dtype": torch.float16}),
            ]:
                with self.subTest(args=args, kwargs=kwargs):
                    torch._dynamo.reset()

                    def fn(x):
                        try:
                            with getattr(torch, BACKEND).amp.autocast(*args, **kwargs):
                                return x + 1
                        except TypeError:
                            return x - 1

                    x = torch.zeros(4)
                    self.assertEqual(fn(x), x - 1)
                    compiled_fn = torch.compile(fn, backend="eager", fullgraph=True)
                    self.assertEqual(compiled_fn(x), x - 1)

    def test_omitted_defaults_remain_deferred(self):
        class DeferredDefaultsAutocast(torch.amp.autocast_mode.autocast):
            _dynamo_autocast_passthrough = True

            def __init__(self, dtype=None, enabled=True, cache_enabled=None):
                super().__init__(
                    BACKEND,
                    dtype=dtype,
                    enabled=enabled,
                    cache_enabled=cache_enabled,
                )

        device_module = self.device_module
        with mock.patch.object(
            device_module.amp, "autocast", DeferredDefaultsAutocast, create=True
        ):
            backend = EagerAndRecordGraphs()

            @torch.compile(backend=backend, fullgraph=True)
            def fn(x):
                with device_module.amp.autocast():
                    return x + 1

            x = torch.randn(4)
            self.assertEqual(fn(x), x + 1)

        self.assert_enter_autocast_args(backend, (BACKEND, None, True, None))

    @parametrize(
        "dtype,cache_enabled,outer_dtype,outer_cache_enabled",
        [
            (None, None, torch.bfloat16, False),
            (None, True, torch.bfloat16, False),
            (torch.float16, None, torch.bfloat16, False),
            (torch.float16, True, torch.bfloat16, False),
            (None, True, torch.float16, True),
        ],
    )
    def test_delayed_wrapper_defaults(
        self, dtype, cache_enabled, outer_dtype, outer_cache_enabled
    ):
        def fn(x):
            cm = PassthroughAutocast(dtype=dtype, cache_enabled=cache_enabled)
            with PassthroughAutocast(
                dtype=outer_dtype, cache_enabled=outer_cache_enabled
            ):
                with cm:
                    return (
                        x + 1,
                        torch.get_autocast_dtype(BACKEND),
                        torch.is_autocast_cache_enabled(),
                    )

        backend = EagerAndRecordGraphs()
        with (
            mock.patch.object(
                self.device_module.amp, "autocast", PassthroughAutocast, create=True
            ),
            torch.autocast(BACKEND, dtype=torch.float16, cache_enabled=True),
        ):
            x = torch.zeros(1)
            actual = torch.compile(fn, backend=backend, fullgraph=True)(x)
            self.assertEqual(actual, fn(x))

        self.assertEqual(len(backend.graphs), 1)
        enters = [
            node.args
            for node in backend.graphs[0].graph.nodes
            if node.target is torch.amp._enter_autocast
        ]
        expected = []
        if dtype is not None and cache_enabled is not None:
            expected = [
                (BACKEND, outer_dtype, True, outer_cache_enabled),
                (BACKEND, dtype, True, cache_enabled),
            ]
        self.assertEqual(enters, expected)

    def test_wrapper_defaults_match_eager(self):
        class WrapperDefaultsAutocast(torch.amp.autocast_mode.autocast):
            _dynamo_autocast_passthrough = True

            def __init__(
                self,
                dtype=torch.bfloat16,
                enabled=False,
                cache_enabled=None,
            ):
                super().__init__(
                    BACKEND,
                    dtype=dtype,
                    enabled=enabled,
                    cache_enabled=cache_enabled,
                )

        device_module = self.device_module
        with mock.patch.object(
            device_module.amp, "autocast", WrapperDefaultsAutocast, create=True
        ):
            backend = EagerAndRecordGraphs()

            def fn(x):
                with device_module.amp.autocast():
                    return (
                        x + 1,
                        torch.is_autocast_enabled(BACKEND),
                        torch.get_autocast_dtype(BACKEND),
                    )

            x = torch.randn(4)
            expected = fn(x)
            actual = torch.compile(backend=backend, fullgraph=True)(fn)(x)
            self.assertEqual(actual, expected)

        self.assert_enter_autocast_args(backend, (BACKEND, torch.bfloat16, False, None))

    def test_registered_wrapper_class_attributes(self):
        class BackendAutocast(torch.amp.autocast_mode.autocast):
            _dynamo_autocast_passthrough = True

            def __init__(self, dtype=None, enabled=True, cache_enabled=None):
                super().__init__(
                    BACKEND,
                    dtype=dtype,
                    enabled=enabled,
                    cache_enabled=cache_enabled,
                )

            @staticmethod
            def scale(t):
                return t * 3

            @classmethod
            def bfloat16(cls):
                return cls(dtype=torch.bfloat16)

        device_module = self.device_module
        with mock.patch.object(
            device_module.amp, "autocast", BackendAutocast, create=True
        ):
            backend = EagerAndRecordGraphs()

            @torch.compile(backend=backend, fullgraph=True)
            def fn(x):
                device_module.amp.autocast.flag = 7
                with device_module.amp.autocast.bfloat16():
                    return (
                        device_module.amp.autocast.scale(x),
                        torch.get_autocast_dtype(BACKEND),
                    )

            x = torch.randn(4)
            self.assertEqual(fn(x), (x * 3, torch.bfloat16))
            self.assertEqual(BackendAutocast.flag, 7)

        self.assert_enter_autocast_args(backend, (BACKEND, torch.bfloat16, True, None))

    def test_wrapper_binding_keeps_user_object(self):
        def advance(x):
            return x + 1

        def fn(x):
            cm = PassthroughAutocast(dtype=torch.bfloat16)
            y = advance(x)
            with cm as ctx:
                if ctx is None:
                    return y - 1, False, False
                ctx.marker = 5
                return y + cm.marker, ctx is cm, isinstance(ctx, PassthroughAutocast)

        backend = EagerAndRecordGraphs()
        with mock.patch.object(
            self.device_module.amp, "autocast", PassthroughAutocast, create=True
        ):
            x = torch.zeros(1)
            actual = torch.compile(fn, backend=backend, fullgraph=True)(x)
            self.assertEqual(actual, fn(x))

        self.assertEqual(len(backend.graphs), 1)
        self.assert_no_enter_autocast(backend.graphs[0])

    def test_wrapper_type_before_entering(self):
        def fn(x):
            cm = PassthroughAutocast(dtype=torch.bfloat16)
            wrapper_type = type(cm) is PassthroughAutocast
            with cm:
                return x + 1, wrapper_type, isinstance(cm, PassthroughAutocast)

        with mock.patch.object(
            self.device_module.amp, "autocast", PassthroughAutocast, create=True
        ):
            x = torch.zeros(1)
            self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    def test_reentering_same_wrapper_matches_eager(self):
        def fn(x):
            cm = PassthroughAutocast(dtype=torch.bfloat16, cache_enabled=False)
            with cm:
                with cm:
                    y = x + 1
                dtype = torch.get_autocast_dtype(BACKEND)
            return y + 1, dtype, torch.is_autocast_cache_enabled()

        with mock.patch.object(
            self.device_module.amp, "autocast", PassthroughAutocast, create=True
        ):
            x = torch.zeros(1)
            with torch.autocast(BACKEND, dtype=torch.float16, cache_enabled=True):
                expected = fn(x)
            with torch.autocast(BACKEND, dtype=torch.float16, cache_enabled=True):
                actual = torch.compile(fn, backend="eager", fullgraph=True)(x)
            self.assertEqual(actual, expected)

    def test_wrapper_context_methods_called_directly(self):
        def fn(x):
            cm = PassthroughAutocast(dtype=torch.bfloat16)
            ctx = cm.__enter__()
            enabled = torch.is_autocast_enabled(BACKEND)
            cm.__exit__(None, None, None)
            return x + 1, ctx is cm, enabled

        with mock.patch.object(
            self.device_module.amp, "autocast", PassthroughAutocast, create=True
        ):
            x = torch.zeros(1)
            self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    @parametrize("bind_before_nesting", [False, True])
    def test_nested_wrapper_binding_restores_state(self, bind_before_nesting):
        def fn(x):
            cm = PassthroughAutocast(dtype=torch.float16, cache_enabled=True)
            if bind_before_nesting:
                with cm as ctx:
                    y = x + (1 if ctx is cm else -1)
                with PassthroughAutocast(dtype=torch.bfloat16, cache_enabled=False):
                    with cm:
                        return y + 1, torch.get_autocast_dtype(BACKEND)
            with PassthroughAutocast(dtype=torch.bfloat16, cache_enabled=False):
                with cm as ctx:
                    return x + (1 if ctx is cm else -1), torch.get_autocast_dtype(
                        BACKEND
                    )

        with mock.patch.object(
            self.device_module.amp, "autocast", PassthroughAutocast, create=True
        ):
            x = torch.zeros(1)
            compiled = torch.compile(fn, backend="eager", fullgraph=True)
            self.assertEqual(compiled(x), fn(x))

    @parametrize("use", ["bound", "delayed", "escaped"])
    @parametrize("sourced", [False, True])
    def test_wrapper_inside_native_autocast_preserves_caller_state(self, use, sourced):
        native = torch.autocast(
            BACKEND, dtype=torch.bfloat16, enabled=False, cache_enabled=False
        )

        def fn(x):
            with PassthroughAutocast(dtype=torch.float16, cache_enabled=True):
                y = x + 1
            if use == "delayed":
                cm = PassthroughAutocast(enabled=False)
            else:
                cm = PassthroughAutocast(
                    dtype=torch.float16, enabled=False, cache_enabled=True
                )
            native_context = (
                native
                if sourced
                else torch.autocast(
                    BACKEND, dtype=torch.bfloat16, enabled=False, cache_enabled=False
                )
            )
            with native_context:
                if use == "bound":
                    with cm as ctx:
                        y = y + (1 if ctx is cm else -1)
                else:
                    with cm:
                        y = y + 1
            return y, cm if use == "escaped" else None

        backend = EagerAndRecordGraphs()
        with (
            mock.patch.object(
                self.device_module.amp, "autocast", PassthroughAutocast, create=True
            ),
            torch.autocast(
                BACKEND, dtype=torch.float16, enabled=False, cache_enabled=True
            ),
        ):
            x = torch.ones(1)
            expected, _ = fn(x)
            compiled = torch.compile(fn, backend=backend, fullgraph=True)
            for _ in range(2):
                actual, escaped = compiled(x)
                self.assertEqual(actual, expected)
                self.assertEqual(torch.get_autocast_dtype(BACKEND), torch.float16)
                self.assertTrue(torch.is_autocast_cache_enabled())
                if use == "escaped":
                    self.assertIsInstance(escaped, PassthroughAutocast)

        self.assertEqual(len(backend.graphs), 1)

    @parametrize("bound", [False, True])
    def test_many_wrapper_fallback_sites_compile_fullgraph(self, bound):
        class Layer(torch.nn.Module):
            def forward(self, x):
                if bound:
                    with PassthroughAutocast(dtype=torch.float16) as _:
                        return x + 1
                cm = PassthroughAutocast(dtype=torch.float16)
                y = x.relu()
                with cm:
                    return y + 1

        graph = torch.fx.Graph()
        value = graph.placeholder("x")
        for _ in range(102):
            value = graph.call_module("layer", (value,))
        graph.output(value)
        fn = torch.fx.GraphModule({"layer": Layer()}, graph)

        backend = EagerAndRecordGraphs()
        with mock.patch.object(
            self.device_module.amp, "autocast", PassthroughAutocast, create=True
        ):
            x = torch.ones(1)
            actual = torch.compile(fn, backend=backend, fullgraph=True)(x)
            self.assertEqual(actual, fn(x))

        self.assertEqual(len(backend.graphs), 1)

    def test_bound_and_unbound_wrapper_calls_share_factory(self):
        def make_context():
            return PassthroughAutocast(dtype=torch.bfloat16)

        def fn(x):
            with make_context() as ctx:
                y = x + (1 if isinstance(ctx, PassthroughAutocast) else -1)
            with make_context():
                y = y + 1
                torch._dynamo.graph_break()
                return y + 1, torch.is_autocast_enabled(BACKEND)

        backend = EagerAndRecordGraphs()
        with mock.patch.object(
            self.device_module.amp, "autocast", PassthroughAutocast, create=True
        ):
            x = torch.zeros(1)
            self.assertEqual(torch.compile(fn, backend=backend)(x), fn(x))

        self.assertEqual(len(backend.graphs), 2)
        self.assert_enter_autocast_args(backend, (BACKEND, torch.bfloat16, True, None))

    def test_wrapper_reused_after_graph_break_keeps_type(self):
        def fn(x):
            cm = PassthroughAutocast(dtype=torch.bfloat16)
            with cm:
                y = x + 1
                torch._dynamo.graph_break()
                y = y + 1
            with cm as ctx:
                return y + (1 if ctx is cm else -1), isinstance(
                    ctx, PassthroughAutocast
                )

        with mock.patch.object(
            self.device_module.amp, "autocast", PassthroughAutocast, create=True
        ):
            x = torch.zeros(1)
            self.assertEqual(torch.compile(fn, backend="eager")(x), fn(x))

    def test_graph_break_inside_wrapper_resumes(self):
        class BackendAutocast(torch.amp.autocast_mode.autocast):
            _dynamo_autocast_passthrough = True

            def __init__(self, dtype=None, enabled=True, cache_enabled=None):
                super().__init__(
                    BACKEND,
                    dtype=dtype,
                    enabled=enabled,
                    cache_enabled=cache_enabled,
                )

        device_module = self.device_module
        with mock.patch.object(
            device_module.amp, "autocast", BackendAutocast, create=True
        ):
            backend = EagerAndRecordGraphs()

            def fn(x):
                with device_module.amp.autocast(dtype=torch.bfloat16):
                    y = x + 1
                    torch._dynamo.graph_break()
                    return (
                        y * 2,
                        torch.is_autocast_enabled(BACKEND),
                        torch.get_autocast_dtype(BACKEND),
                    )

            x = torch.randn(4)
            expected = fn(x)
            actual = torch.compile(fn, backend=backend)(x)
            self.assertEqual(actual, expected)

        self.assertEqual(len(backend.graphs), 2)
        for graph in backend.graphs:
            nodes = [
                node
                for node in graph.graph.nodes
                if node.target is torch.amp._enter_autocast
            ]
            self.assertEqual(len(nodes), 1)
            self.assertEqual(nodes[0].args, (BACKEND, torch.bfloat16, True, None))

    def test_closure_rebound_wrapper_recompiles(self):
        class RegisteredAutocast(torch.amp.autocast_mode.autocast):
            _dynamo_autocast_passthrough = True

            def __init__(self, dtype=None, enabled=True, cache_enabled=None):
                super().__init__(
                    BACKEND,
                    dtype=dtype,
                    enabled=enabled,
                    cache_enabled=cache_enabled,
                )

        class UnregisteredAutocast(torch.amp.autocast_mode.autocast):
            def __init__(self, dtype=None, enabled=True, cache_enabled=None):
                super().__init__(
                    BACKEND,
                    dtype=torch.bfloat16,
                    enabled=enabled,
                    cache_enabled=cache_enabled,
                )

        autocast_cls = RegisteredAutocast

        def inner(x):
            with autocast_cls():
                return x + 1, torch.get_autocast_dtype(BACKEND)

        backend = EagerAndRecordGraphs()

        @torch.compile(backend=backend)
        def outer(x):
            return inner(x)

        x = torch.randn(4)
        with mock.patch.object(
            self.device_module.amp, "autocast", RegisteredAutocast, create=True
        ):
            self.assertEqual(outer(x), inner(x))
            autocast_cls = UnregisteredAutocast
            self.assertEqual(outer(x), (x + 1, torch.bfloat16))

        self.assertEqual(len(backend.graphs), 2)
        self.assert_enter_autocast_args(backend, (BACKEND, None, True, None))
        self.assert_no_enter_autocast(backend.graphs[1])

    def test_constant_result_wrapper_class_routes(self):
        class BackendAutocast(torch.amp.autocast_mode.autocast):
            _dynamo_autocast_passthrough = True

            def __init__(self, dtype=None, enabled=True, cache_enabled=None):
                super().__init__(
                    BACKEND,
                    dtype=dtype,
                    enabled=enabled,
                    cache_enabled=cache_enabled,
                )

        device_module = self.device_module

        # The class arrives with a ConstantSource, which cannot be guarded.
        @torch._dynamo.assume_constant_result
        def get_autocast_cls():
            return device_module.amp.autocast

        with mock.patch.object(
            device_module.amp, "autocast", BackendAutocast, create=True
        ):
            backend = EagerAndRecordGraphs()

            @torch.compile(backend=backend, fullgraph=True)
            def fn(x):
                with get_autocast_cls()(dtype=torch.bfloat16):
                    return x + 1, torch.get_autocast_dtype(BACKEND)

            x = torch.randn(4)
            self.assertEqual(fn(x), (x + 1, torch.bfloat16))

        self.assert_enter_autocast_args(backend, (BACKEND, torch.bfloat16, True, None))

    def test_registered_entrypoint_rebind_recompiles(self):
        class RegisteredAutocast(torch.amp.autocast_mode.autocast):
            _dynamo_autocast_passthrough = True

            def __init__(self, dtype=None, enabled=True, cache_enabled=None):
                super().__init__(
                    BACKEND,
                    dtype=dtype,
                    enabled=enabled,
                    cache_enabled=cache_enabled,
                )

        class ReplacementAutocast(torch.amp.autocast_mode.autocast):
            def __init__(self, dtype=None, enabled=True, cache_enabled=None):
                super().__init__(
                    BACKEND,
                    dtype=dtype,
                    enabled=enabled,
                    cache_enabled=cache_enabled,
                )

        autocast = RegisteredAutocast

        def fn(x):
            with autocast():
                return x + 1

        backend = EagerAndRecordGraphs()
        optimized_fn = torch.compile(fn, backend=backend)
        x = torch.randn(4)
        device_module = self.device_module
        with mock.patch.object(
            device_module.amp, "autocast", RegisteredAutocast, create=True
        ):
            self.assertEqual(optimized_fn(x), x + 1)
        with mock.patch.object(
            device_module.amp, "autocast", ReplacementAutocast, create=True
        ):
            self.assertEqual(optimized_fn(x), x + 1)
        self.assertEqual(len(backend.graphs), 2)
        self.assert_enter_autocast_args(backend, (BACKEND, None, True, None))
        self.assert_no_enter_autocast(backend.graphs[1])

    def test_typing_metadata_registered_entrypoint_rebind_recompiles(self):
        class RegisteredAutocast(torch.amp.autocast_mode.autocast):
            _dynamo_autocast_passthrough = True

            def __init__(self, dtype=None, enabled=True, cache_enabled=None):
                super().__init__(
                    BACKEND,
                    dtype=dtype,
                    enabled=enabled,
                    cache_enabled=cache_enabled,
                )

        class ReplacementAutocast(RegisteredAutocast):
            pass

        annotated = typing.Annotated[int, RegisteredAutocast]

        def fn(x):
            # Metadata produces a class value without a direct class source.
            autocast_cls = typing.Annotated[annotated, "metadata"].__metadata__[0]
            with autocast_cls():
                return x + 1

        backend = EagerAndRecordGraphs()
        optimized_fn = torch.compile(fn, backend=backend)
        x = torch.randn(4)
        device_module = self.device_module
        with mock.patch.object(
            device_module.amp, "autocast", RegisteredAutocast, create=True
        ):
            self.assertEqual(optimized_fn(x), x + 1)

        self.assert_enter_autocast_args(backend, (BACKEND, None, True, None))

        with mock.patch.object(
            device_module.amp, "autocast", ReplacementAutocast, create=True
        ):
            self.assertEqual(optimized_fn(x), x + 1)

        self.assertEqual(len(backend.graphs), 2)
        # The generic route may emit an autocast node with resolved defaults.
        self.assertNotIn(
            (BACKEND, None, True, None),
            [
                node.args
                for node in backend.graphs[1].graph.nodes
                if node.target is torch.amp._enter_autocast
            ],
        )

    def test_unsupported_wrappers_keep_generic_route(self):
        class OptedInBaseAutocast(torch.amp.autocast_mode.autocast):
            _dynamo_autocast_passthrough = True

            def __init__(self, dtype=None, enabled=True, cache_enabled=None):
                super().__init__(
                    BACKEND,
                    dtype=dtype,
                    enabled=enabled,
                    cache_enabled=cache_enabled,
                )

        class InheritedOptInAutocast(OptedInBaseAutocast):
            def __init__(self, dtype=None, enabled=True, cache_enabled=None):
                super().__init__(
                    dtype=torch.bfloat16,
                    enabled=enabled,
                    cache_enabled=cache_enabled,
                )

        class TransformedDefaultsAutocast(torch.amp.autocast_mode.autocast):
            def __init__(self, dtype=None, enabled=True, cache_enabled=None):
                super().__init__(
                    BACKEND,
                    dtype=dtype or torch.bfloat16,
                    enabled=enabled,
                    cache_enabled=cache_enabled,
                )

        class VariadicArgumentsAutocast(torch.amp.autocast_mode.autocast):
            def __init__(self, *args, dtype=None, enabled=True, cache_enabled=None):
                dtype = args[0] if args else dtype or torch.bfloat16
                enabled = args[1] if len(args) > 1 else enabled
                cache_enabled = args[2] if len(args) > 2 else cache_enabled
                super().__init__(
                    BACKEND,
                    dtype=dtype,
                    enabled=enabled,
                    cache_enabled=cache_enabled,
                )

        class OptedInVariadicArgumentsAutocast(VariadicArgumentsAutocast):
            _dynamo_autocast_passthrough = True

        class OptedInVariadicPassthroughAutocast(torch.amp.autocast_mode.autocast):
            _dynamo_autocast_passthrough = True

            def __init__(self, *args, **kwargs):
                super().__init__(BACKEND, *args, **kwargs)

        class VariadicKeywordAutocast(torch.amp.autocast_mode.autocast):
            def __init__(self, **wrapper_kwargs):
                wrapper_kwargs["enabled"] = not wrapper_kwargs.get("enabled", True)
                super().__init__(BACKEND, **wrapper_kwargs)

        class OptedInKeywordPassthroughAutocast(torch.amp.autocast_mode.autocast):
            _dynamo_autocast_passthrough = True

            def __init__(self, **kwargs):
                super().__init__(BACKEND, **kwargs)

        class DeviceTypeAutocast(torch.amp.autocast_mode.autocast):
            _dynamo_autocast_passthrough = True

        class TransformedDeviceTypeAutocast(torch.amp.autocast_mode.autocast):
            _dynamo_autocast_passthrough = True

            def __init__(
                self, device_type=BACKEND, dtype=None, enabled=True, cache_enabled=None
            ):
                super().__init__(
                    "cpu", dtype=dtype, enabled=enabled, cache_enabled=cache_enabled
                )

        class ExtraParameterAutocast(torch.amp.autocast_mode.autocast):
            _dynamo_autocast_passthrough = True

            def __init__(
                self, dtype=None, enabled=True, cache_enabled=None, force_disabled=False
            ):
                super().__init__(
                    BACKEND,
                    dtype=dtype,
                    enabled=enabled and not force_disabled,
                    cache_enabled=cache_enabled,
                )

        class InvalidSignatureAutocast(PassthroughAutocast):
            _dynamo_autocast_passthrough = True
            __signature__ = object()

        class NarrowedAutocast(torch.amp.autocast_mode.autocast):
            _dynamo_autocast_passthrough = True

            def __init__(self, dtype=None):
                super().__init__(BACKEND, dtype=dtype, enabled=False)

        cases = [
            (InheritedOptInAutocast, (torch.float16,), {}),
            (TransformedDefaultsAutocast, (), {}),
            (
                VariadicArgumentsAutocast,
                (torch.bfloat16, False, None),
                {},
            ),
            (
                VariadicKeywordAutocast,
                (),
                {
                    "dtype": torch.bfloat16,
                    "enabled": True,
                    "cache_enabled": False,
                },
            ),
            (
                OptedInVariadicArgumentsAutocast,
                (torch.bfloat16, False, None),
                {},
            ),
            (
                OptedInVariadicPassthroughAutocast,
                (torch.bfloat16, False, None),
                {},
            ),
            (OptedInKeywordPassthroughAutocast, (), {}),
            (DeviceTypeAutocast, ("cpu",), {}),
            (TransformedDeviceTypeAutocast, (), {}),
            (ExtraParameterAutocast, (), {"force_disabled": True}),
            (NarrowedAutocast, (), {}),
            (InvalidSignatureAutocast, (), {}),
        ]
        device_module = self.device_module
        x = torch.randn(4)
        for wrapper, args, kwargs in cases:
            with self.subTest(wrapper=wrapper.__name__, kwargs=kwargs):
                torch._dynamo.reset()
                with mock.patch.object(
                    device_module.amp, "autocast", wrapper, create=True
                ):

                    def fn(x):
                        with device_module.amp.autocast(*args, **kwargs):
                            return (
                                x + 1,
                                torch.is_autocast_enabled(BACKEND),
                                torch.get_autocast_dtype(BACKEND),
                                torch.is_autocast_enabled("cpu"),
                                torch.get_autocast_dtype("cpu"),
                            )

                    expected = fn(x)
                    backend = EagerAndRecordGraphs()
                    actual = torch.compile(backend=backend, fullgraph=True)(fn)(x)
                    self.assertEqual(actual, expected)
                    self.assert_no_enter_autocast(backend.graphs[0])


instantiate_parametrized_tests(TestPrivateUse1Autocast)


if __name__ == "__main__":
    run_tests()
