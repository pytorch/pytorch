# Owner(s): ["module: dynamo"]
import torch
import torch._inductor.test_case
from torch._dynamo.testing import CompileCounter
from torch._dynamo.variables import builder
from torch._inductor.utils import fresh_cache
from torch.testing._internal.common_utils import HardwareClassification


class DynamicSourcesTests(torch._inductor.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    @torch._dynamo.config.patch(force_parameter_static_shapes=True)
    @torch._dynamo.config.patch(force_nn_module_property_static_shapes=True)
    @torch.compiler.config.patch(
        dynamic_sources="L['x'],L['y'],L['self']._modules['y'].x,L['self']._modules['y']._modules['c']._parameters['weight'],L['self']._modules['y']._modules['c']._parameters['bias']"
    )
    def test_dynamic_sources_force_parameter_static_shapes_and_property_static_shapes_override(
        self,
    ):
        builder._DYNAMIC_SOURCES = None

        counter = CompileCounter()

        class Y(torch.nn.Module):
            def __init__(self, n_input, n_output):
                super().__init__()
                self.c = torch.nn.Linear(n_input, n_output)
                self.x = n_input

            def forward(self, x):
                return self.c(x) * self.x

        class M(torch.nn.Module):
            def __init__(self, n_input, n_output):
                self.n_input = n_input
                self.n_output = n_output
                super().__init__()
                self.y = Y(n_input, n_output)

            @torch.compile(backend=counter)
            def forward(self, x, y):
                return self.y(x) * y

        model = M(3210, 30)
        model(torch.randn(1, 3210), 2)
        model = M(3211, 30)
        model(torch.randn(1, 3211), 3)
        model = M(3212, 30)
        model(torch.randn(1, 3212), 4)

        self.assertEqual(counter.frame_count, 1)

    @torch.compiler.config.patch(dynamic_sources="L['self']._modules['inner'].x")
    def test_dynamic_sources_precedence_over_int_specialization(self):
        builder._DYNAMIC_SOURCES = None

        counter = CompileCounter()

        class Model(torch.nn.Module):
            def __init__(self, x) -> None:
                super().__init__()
                self.inner = torch.nn.Linear(10, 10)
                # attach attribute to builtin nn module.
                self.inner.x = x

            @torch.compile(fullgraph=True, backend=counter)
            def forward(self, a):
                return a * self.inner.x

        m1 = Model(50)
        m2 = Model(60)
        with fresh_cache():
            m1(torch.rand(1, 2, 3))
            m2(torch.rand(1, 2, 3))

        self.assertEqual(counter.frame_count, 1)

    @torch.compiler.config.patch(dynamic_sources="L['x']")
    def test_dynamic_sources_int(self):
        counter = CompileCounter()

        @torch.compile(backend=counter)
        def fn(x):
            return torch.randn(5) * x

        fn(1)
        fn(2)
        fn(3)

        self.assertEqual(counter.frame_count, 1)

    @torch.compiler.config.patch(dynamic_sources="L['x']")
    def test_dynamic_sources_tensor(self):
        counter = CompileCounter()

        @torch.compile(backend=counter)
        def fn(x):
            return x * x

        fn(torch.randn(2))
        fn(torch.randn(3))
        fn(torch.randn(4))

        self.assertEqual(counter.frame_count, 1)

    @torch.compiler.config.patch(dynamic_values="1111")
    def test_dynamic_values_int(self):
        builder._DYNAMIC_VALUES = None
        counter = CompileCounter()

        @torch.compile(backend=counter)
        def fn(x):
            return torch.randn(5) * x

        # Warm up with the sentinel value 1111 → the int gets marked dynamic.
        fn(1111)
        fn(2)
        fn(3)

        self.assertEqual(counter.frame_count, 1)

    @torch.compiler.config.patch(dynamic_values="1111")
    def test_dynamic_values_tensor(self):
        builder._DYNAMIC_VALUES = None
        counter = CompileCounter()

        @torch.compile(backend=counter)
        def fn(x):
            return x * x

        # Warm up with a tensor whose dim equals 1111 → that dim becomes dynamic.
        fn(torch.randn(1111))
        fn(torch.randn(3))
        fn(torch.randn(4))

        self.assertEqual(counter.frame_count, 1)

    @torch._dynamo.config.patch(assume_static_by_default=True)
    @torch.compiler.config.patch(dynamic_values="1111")
    def test_dynamic_values_no_match_specializes(self):
        builder._DYNAMIC_VALUES = None
        counter = CompileCounter()

        @torch.compile(backend=counter)
        def fn(x):
            return torch.randn(5) * x

        fn(2)
        fn(3)
        fn(4)

        self.assertEqual(counter.frame_count, 2)

    @torch.compiler.config.patch(dynamic_values="1111")
    def test_dynamic_values_graph_break(self):
        """Motivating use case: graph breaks drop dynamic-ness in eager code,
        but the sentinel value lets the second compiled region re-mark dynamic."""
        builder._DYNAMIC_VALUES = None
        counter = CompileCounter()

        def foo(x):
            return x * x

        @torch.compile(backend=counter)
        def fn(x):
            x = x * x
            torch._dynamo.graph_break()
            return foo(x)

        fn(torch.randn(1111))
        fn(torch.randn(3))
        fn(torch.randn(4))

        # 2 frames (one per side of the graph break), no recompiles on either.
        self.assertEqual(counter.frame_count, 2)

    @torch.compiler.config.patch(dynamic_values="1111, 2222")
    def test_dynamic_values_multiple(self):
        builder._DYNAMIC_VALUES = None
        counter = CompileCounter()

        @torch.compile(backend=counter)
        def fn(x):
            return x * x

        # Both sentinel values trigger dynamic marking.
        fn(torch.randn(2222))
        fn(torch.randn(7))
        fn(torch.randn(9))

        self.assertEqual(counter.frame_count, 1)

    @torch.compiler.config.patch(unbacked_sources="L['x']")
    def test_unbacked_sources_tensor(self):
        counter = CompileCounter()

        @torch.compile(backend=counter)
        def fn(x):
            return x * x

        fn(torch.randn(0))
        fn(torch.randn(1))
        fn(torch.randn(2))

        self.assertEqual(counter.frame_count, 1)

    @torch.compiler.config.patch(unbacked_sources="L['x']")
    def test_unbacked_sources_scalar(self):
        counter = CompileCounter()

        @torch.compile(backend=counter)
        def fn(x):
            return torch.ones(2) * x

        fn(0)
        fn(1)
        fn(2)

        self.assertEqual(counter.frame_count, 1)

    @torch.compiler.config.patch(dynamic_sources="L['x']")
    def test_dynamic_sources_graph_break(self):
        counter = CompileCounter()

        def foo(x):
            return x * x

        @torch.compile(backend=counter)
        def fn(x):
            x = x * x
            torch._dynamo.graph_break()
            return foo(x)

        fn(torch.randn(2))
        fn(torch.randn(3))
        fn(torch.randn(4))

        # 2 since graph break produces 2 graphs. NB: there are no recompiles
        self.assertEqual(counter.frame_count, 2)

    @torch.compiler.config.patch(dynamic_sources="L['x'], L['y']")
    def test_dynamic_sources_dynamic_override(self):
        counter = CompileCounter()

        @torch.compile(dynamic=False, backend=counter)
        def fn(x, y):
            return x * y

        fn(2, torch.randn(2))
        fn(3, torch.randn(3))
        fn(4, torch.randn(4))

        self.assertEqual(counter.frame_count, 1)

    @torch.compiler.config.patch(dynamic_sources="L\\['x.*'\\], L\\['y.*'\\]")
    def test_dynamic_sources_dynamic_override_regex(self):
        counter = CompileCounter()

        @torch.compile(dynamic=False, backend=counter)
        def fn(x1, y1):
            return x1 * y1

        fn(2, torch.randn(2))
        fn(3, torch.randn(3))
        fn(4, torch.randn(4))

        self.assertEqual(counter.frame_count, 1)

    @torch.compiler.config.patch(dynamic_sources="L['x']:0")
    def test_dynamic_sources_per_dim_single(self):
        builder._DYNAMIC_SOURCES = None

        counter = CompileCounter()

        @torch.compile(dynamic=False, backend=counter)
        def fn(x):
            return x * x

        # Vary dim 0 only -> should not recompile (dim 0 is in the dynamic-sources list)
        fn(torch.randn(2, 4))
        fn(torch.randn(3, 4))
        fn(torch.randn(4, 4))

        self.assertEqual(counter.frame_count, 1)

        # Now vary dim 1 -> dim 1 is NOT in the dynamic-sources list, so we should recompile
        fn(torch.randn(4, 5))
        self.assertEqual(counter.frame_count, 2)

    @torch.compiler.config.patch(dynamic_sources="L['x']:0, L['x']:2")
    def test_dynamic_sources_per_dim_multiple(self):
        builder._DYNAMIC_SOURCES = None

        counter = CompileCounter()

        @torch.compile(dynamic=False, backend=counter)
        def fn(x):
            return x * x

        # Varying dims 0 and 2 should not recompile
        fn(torch.randn(2, 4, 6))
        fn(torch.randn(3, 4, 7))
        fn(torch.randn(4, 4, 8))

        self.assertEqual(counter.frame_count, 1)

        # Varying dim 1 should recompile (not in the dynamic-sources list)
        fn(torch.randn(4, 5, 8))
        self.assertEqual(counter.frame_count, 2)

    @torch.compiler.config.patch(dynamic_sources="L['x']")
    def test_dynamic_sources_no_dim_suffix_marks_all_dims(self):
        # Backward-compat: an entry without ":N" still marks ALL dims dynamic.
        builder._DYNAMIC_SOURCES = None

        counter = CompileCounter()

        @torch.compile(dynamic=False, backend=counter)
        def fn(x):
            return x * x

        fn(torch.randn(2, 4))
        fn(torch.randn(3, 5))
        fn(torch.randn(4, 6))

        self.assertEqual(counter.frame_count, 1)

    @torch.compiler.config.patch(static_sources="L['x']")
    def test_static_sources_tensor(self):
        builder._STATIC_SOURCES = None

        counter = CompileCounter()

        @torch.compile(backend=counter)
        def fn(x):
            return x * x

        # Without static-sources automatic dynamic would kick in on the second
        # call and give us 2 frames; here every size specializes.
        fn(torch.randn(2))
        fn(torch.randn(3))
        fn(torch.randn(4))

        self.assertEqual(counter.frame_count, 3)

    @torch.compiler.config.patch(static_sources="L['x']")
    def test_static_sources_int(self):
        builder._STATIC_SOURCES = None

        counter = CompileCounter()

        @torch.compile(backend=counter)
        def fn(x):
            return torch.randn(5) * x

        fn(1)
        fn(2)
        fn(3)

        self.assertEqual(counter.frame_count, 3)

    @torch.compiler.config.patch(static_sources="L['x']")
    def test_static_sources_dynamic_override(self):
        builder._STATIC_SOURCES = None

        counter = CompileCounter()

        @torch.compile(dynamic=True, backend=counter)
        def fn(x):
            return x * x

        fn(torch.randn(2))
        fn(torch.randn(3))
        fn(torch.randn(4))

        self.assertEqual(counter.frame_count, 3)

    @torch.compiler.config.patch(static_sources="L\\['x.*'\\]")
    def test_static_sources_regex(self):
        builder._STATIC_SOURCES = None

        counter = CompileCounter()

        @torch.compile(dynamic=True, backend=counter)
        def fn(x1):
            return x1 * x1

        fn(torch.randn(2))
        fn(torch.randn(3))

        self.assertEqual(counter.frame_count, 2)

    @torch.compiler.config.patch(static_sources="L['x']:1")
    def test_static_sources_per_dim(self):
        builder._STATIC_SOURCES = None

        counter = CompileCounter()

        @torch.compile(dynamic=True, backend=counter)
        def fn(x):
            return x * x

        # Dim 0 stays dynamic, so varying it does not recompile.
        fn(torch.randn(2, 4))
        fn(torch.randn(3, 4))
        self.assertEqual(counter.frame_count, 1)

        # Dim 1 is static, so varying it does.
        fn(torch.randn(3, 5))
        self.assertEqual(counter.frame_count, 2)

    @torch.compiler.config.patch(
        dynamic_values="1111",
        static_sources="L['x']",
    )
    def test_static_sources_beat_dynamic_values_tensor(self):
        builder._DYNAMIC_VALUES = None
        builder._STATIC_SOURCES = None

        counter = CompileCounter()

        @torch.compile(backend=counter)
        def fn(x):
            return x * x

        # Same shapes as test_dynamic_values_tensor, which gets 1 frame: the
        # sentinel dim 1111 marks the dim dynamic. static-sources undoes that,
        # so every size specializes instead.
        fn(torch.randn(1111))
        fn(torch.randn(3))
        fn(torch.randn(4))

        self.assertEqual(counter.frame_count, 3)

    @torch.compiler.config.patch(
        dynamic_values="1111",
        static_sources="L['x']",
    )
    def test_static_sources_beat_dynamic_values_int(self):
        builder._DYNAMIC_VALUES = None
        builder._STATIC_SOURCES = None

        counter = CompileCounter()

        @torch.compile(backend=counter)
        def fn(x):
            return torch.randn(5) * x

        # Same values as test_dynamic_values_int, which gets 1 frame. Unlike the
        # tensor path, precedence here comes from is_static_source being checked
        # before is_dynamic_value in wrap_literal -- this pins that ordering.
        fn(1111)
        fn(2)
        fn(3)

        self.assertEqual(counter.frame_count, 3)

    @torch.compiler.config.patch(unbacked_sources="L['x']:0")
    def test_unbacked_sources_per_dim(self):
        builder._UNBACKED_SOURCES = None

        counter = CompileCounter()

        @torch.compile(dynamic=False, backend=counter)
        def fn(x):
            return x * x

        # Varying dim 0 should not recompile
        fn(torch.randn(2, 4))
        fn(torch.randn(3, 4))
        fn(torch.randn(4, 4))

        self.assertEqual(counter.frame_count, 1)

        # Varying dim 1 should recompile
        fn(torch.randn(4, 5))
        self.assertEqual(counter.frame_count, 2)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
