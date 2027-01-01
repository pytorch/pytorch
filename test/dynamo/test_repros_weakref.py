# Owner(s): ["module: dynamo"]
import contextlib
import gc
import weakref
from unittest import mock

import torch
import torch._dynamo.test_case
import torch._dynamo.testing
from torch import nn
from torch.testing._internal.common_utils import HardwareClassification, skipIfWindows
from torch.testing._internal.two_tensor import TwoTensor


class ReproWeakrefTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def setUp(self) -> None:
        super().setUp()
        try:
            from .utils import install_guard_manager_testing_hook
        except ImportError:
            from utils import install_guard_manager_testing_hook

        self.exit_stack = contextlib.ExitStack()
        self.exit_stack.enter_context(
            install_guard_manager_testing_hook(self.guard_manager_clone_hook_fn)
        )

    def tearDown(self) -> None:
        self.exit_stack.close()
        super().tearDown()

    def guard_manager_clone_hook_fn(self, guard_manager_wrapper, f_locals, builder):
        root = guard_manager_wrapper.root
        cloned_root = root.clone_manager(lambda x: True)
        cloned_wrapper = torch._dynamo.guards.GuardManagerWrapper(cloned_root)
        self.assertEqual(str(guard_manager_wrapper), str(cloned_wrapper))
        self.assertTrue(cloned_root.check(f_locals))
        if guard_manager_wrapper.diff_guard_root:
            self.assertTrue(guard_manager_wrapper.diff_guard_root.check(f_locals))

    def test_swap_tensors_subclass_not_blocked_by_metaconverter_refcycle(self):
        """Checks that MetaConverter doesn't create refcycles of itself that blocks swap_tensor on subclass tensors"""
        was_gc_enabled = gc.isenabled()
        gc.disable()
        try:
            from torch._subclasses.meta_utils import MetaConverter
            from torch.utils.weak import WeakIdRef

            w_a = torch.randn(4, 4)
            w_b = w_a.clone()
            # For custom tensor parameters, `nn.Parameter` returns the same custom tensor type
            # and sets `_is_param`, which is what Module._apply uses to decide swap_tensors.
            w = nn.Parameter(TwoTensor(w_a, w_b).requires_grad_())

            def weak_id_ref_count(t: torch.Tensor) -> int:
                return sum(isinstance(r, WeakIdRef) for r in weakref.getweakrefs(t))

            baseline_weak_id_refs = weak_id_ref_count(w)
            converter = MetaConverter()
            _ = converter(w)
            after_convert_weak_id_refs = weak_id_ref_count(w)
            self.assertGreater(after_convert_weak_id_refs, baseline_weak_id_refs)

            # If MetaConverter is collectable by refcount, the weakrefs go away immediately.
            # If it's kept alive only by a refcycle, this weakref will persist while gc is
            # disabled.
            del _
            del converter
            self.assertEqual(weak_id_ref_count(w), baseline_weak_id_refs)
        finally:
            if was_gc_enabled:
                gc.enable()
            gc.collect()

    @skipIfWindows(
        msg="TODO: (xuhancn) fix, AssertionError: tensor([[0.1000, 0.1000, 0.1000,  ..., 0.1000, 0.1000, 0.1000],"
    )
    def test_optim_state_references_cleared(self):
        model = torch.nn.Linear(2048, 2048, bias=False)
        x = torch.ones(2048)
        state_ref = 0

        optimizer = torch.optim.Adadelta(model.parameters(), lr=0.01)

        def opt_step():
            optimizer.step()

        compiled_opt_step = torch.compile(opt_step, backend="eager")

        def compiled_model_step(x):
            optimizer.zero_grad()
            y = model(x)
            torch.sum(y).backward()
            compiled_opt_step()

        compiled_model_step(x)

        # Picked "square_avg" arbitrarily to check that
        # optimizer state tensors are deallocated
        state_ref = weakref.ref(
            optimizer.state[optimizer.param_groups[0]["params"][0]]["square_avg"]
        )
        optimizer = None

        self.assertIsNone(state_ref())

    def test_grad_references_cleared(self):
        model = torch.nn.Linear(2048, 2048, bias=False)
        x = torch.ones(2048)
        optimizer = torch.optim.Adadelta(model.parameters(), lr=0.01)

        def opt_step():
            optimizer.step()

        compiled_opt_step = torch.compile(opt_step, backend="eager")

        def compiled_model_step(x):
            optimizer.zero_grad(True)
            y = model(x)
            torch.sum(y).backward()
            compiled_opt_step()

        compiled_model_step(x)
        param_grad_ref = weakref.ref(next(iter(model.parameters())).grad)
        optimizer.zero_grad(True)
        self.assertIsNone(param_grad_ref())

    def test_weakref_construction(self):
        def fn(x, y):
            x_weak = weakref.ref(x)
            return x_weak() * y

        x = torch.randn(4)
        y = torch.randn(4)

        ref = fn(x, y)

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        res = opt_fn(x, y)
        self.assertEqual(ref, res)

    def test_weakref(self):
        def fn(x_weak, weight, y):
            if x_weak is not None and x_weak() is not weight:
                return torch.sin(y)
            return torch.cos(y)

        weight = torch.randn(4)
        y = torch.randn(4)
        x_weak = weakref.ref(weight)

        ref = fn(x_weak, weight, y)

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        res = opt_fn(x_weak, weight, y)
        self.assertEqual(ref, res)

    # https://github.com/pytorch/pytorch/issues/159258
    def test_weakref_proxy(self):
        class DummyTrainer:
            def __init__(self, x):
                self.foo = x

        class DummyModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.trainer = None

            def foo(self):
                return self.trainer.foo

        x = torch.randn(4)
        model = DummyModel()
        trainer = DummyTrainer(x)
        model.trainer = weakref.proxy(trainer)
        compiled_foo = torch.compile(model.foo, backend="eager", fullgraph=True)
        self.assertEqual(compiled_foo(), x)

    def test_weakref_reconstruct(self):
        def fn(x_weak, weight, y):
            y = torch.sin(y)
            referent = x_weak()
            torch._dynamo.graph_break()
            if referent is not weight:
                return torch.sin(y)
            return torch.cos(y)

        weight = torch.randn(4)
        y = torch.randn(4)
        x_weak = weakref.ref(weight)

        ref = fn(x_weak, weight, y)

        cnt = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnt)
        res = opt_fn(x_weak, weight, y)
        self.assertEqual(ref, res)
        self.assertEqual(cnt.frame_count, 2)

    def test_return_weakref(self):
        def f(t):
            t = t * 2
            wr = weakref.ref(t)
            return wr, t

        ref_t = torch.randn(2, 2, requires_grad=True)
        ref_y = f(ref_t)

        t = ref_t.detach().clone().requires_grad_()
        y = torch.compile(f, backend="eager", fullgraph=True)(t)
        self.assertEqual(ref_y[0](), y[0]())

    def test_weakref_del(self):
        def fn(x_weak, y):
            x = x_weak()
            if x is not None:
                return torch.sin(y)
            return torch.cos(y)

        weight = torch.randn(4)
        x_weak = weakref.ref(weight)
        y = torch.randn(4)

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)

        ref = fn(x_weak, y)
        res = opt_fn(x_weak, y)
        self.assertEqual(ref, res)

        del weight
        gc.collect()
        ref = fn(x_weak, y)
        res = opt_fn(x_weak, y)
        self.assertEqual(ref, res)

    # The programming model around (weak)references is that we DO NOT guarantee
    # any behavior that depends on deallocation order. We do guarantee "eventual consistency",
    # that is, after the torch.compile'd function is finished running (including any graph breaks),
    # refcount semantics will match eager's.
    @skipIfWindows(msg="TODO: (xuhancn) fix, AssertionError: False is not true")
    def test_weakref_callback(self):
        called1 = False

        def callback1(ref):
            nonlocal called1
            called1 = True
            if not torch.compiler.is_compiling():
                raise RuntimeError("callback1 expected to be compiled")

        # weakref callbacks that should be called in the compiled region will be compiled.
        # But the exact place in the compiled code that the callback is made is undefined.
        @torch.compile(backend="eager")
        def fn(x):
            y = x + 1
            ref = weakref.ref(y, callback1)
            torch._dynamo.graph_break()
            return ref

        fn(torch.ones(3))
        self.assertTrue(called1)

        called2 = False

        def callback2(ref):
            nonlocal called2
            called2 = True
            if torch.compiler.is_compiling():
                raise RuntimeError("callback2 expected to not be compiled")

        # weakref callbacks that fire outside the compiled region work
        @torch.compile(backend="eager")
        def gn(x):
            y = x + 1
            ref = weakref.ref(y, callback2)
            torch._dynamo.graph_break()
            return y, ref

        y, _ = gn(torch.ones(3))
        del y
        self.assertTrue(called2)

        def callback3(ref):
            raise RuntimeError("callback3 should not be called")

        # The callback will NOT be called if both the weakref and the referrent are
        # deleted in the same compiled region (graph breaks act like a "memory sync"
        # and thus make things tricky - the callback is actually expected to be called).
        # This test does NOT mean that this behavior is part of the (weak)ref programming
        # model, but rather reminds us that this is an intentionally allowed weakref-Dynamo behavior.
        @torch.compile(backend="eager")
        def hn(x):
            y = x + 1
            _ = weakref.ref(y, callback3)

        hn(torch.ones(3))

    def test_move_tensor_subclass_parameter_after_compile(self):
        aten = torch.ops.aten

        class Subclass(torch.Tensor):
            def __new__(cls, data):
                return torch.Tensor._make_wrapper_subclass(
                    cls, data.shape, dtype=data.dtype, device=data.device
                )

            def __init__(self, data):
                self._data = data

            def __repr__(self):
                return f"{self.__class__.__name__}(data={self._data})"

            def __tensor_flatten__(self):
                return ["_data"], []

            @classmethod
            def __tensor_unflatten__(cls, inner_tensors, ctx, outer_size, outer_stride):
                return cls(inner_tensors["_data"])

            def __torch_function__(self, func, types, args, kwargs=None):
                if func == torch.nn.functional.linear:
                    return func(args[0], args[1]._data, *args[2:])

                with torch._C.DisableTorchFunctionSubclass():
                    return func(*args, **(kwargs or dict()))

            def __torch_dispatch__(self, func, types, args, kwargs):
                if func in (aten._to_copy.default, aten.detach.default):
                    args = [x._data if isinstance(x, Subclass) else x for x in args]
                    out = func(*args, **kwargs)
                    return Subclass(out)

                raise NotImplementedError(f"{func=}")

        # Compile on CPU
        linear = torch.nn.Linear(2, 2)
        linear.weight = torch.nn.Parameter(Subclass(linear.weight.detach()))
        linear.compile()
        linear(torch.randn(1, 2))

        # Check that weakrefs are cleared after compile
        t1 = linear.weight
        self.assertEqual(len(weakref.getweakrefs(t1)), 0)

        # Already on CPU, so should just clear weakrefs
        linear.cpu()

        # Check that there is no recompile
        with torch._dynamo.config.patch(error_on_recompile=True):
            linear(torch.randn(1, 2, device="cpu"))

    def test_swap_tensors_after_discarded_attempt(self):
        # Issue #186796: a discarded restart/skip attempt fakifies the real
        # params and builds guards on them, leaving weakrefs on the real params
        # (guard TensorWeakRef, tensor_to_context WeakIdRef, fake-mode describer
        # WeakIdRef) that block torch.utils.swap_tensors after compile.
        # _cleanup_output_graph must drop those weakrefs.
        def assert_swappable(param):
            # Raises "Cannot swap ... has weakref" if any observational weakref
            # is left on the real param.
            torch.utils.swap_tensors(param, nn.Parameter(torch.zeros_like(param.data)))

        # Axis 1: SpeculationRestartAnalysis - a graph break after the param is
        # fakified discards the first attempt.
        torch._dynamo.reset()

        class RestartMod(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.randn(4, 4))

            def forward(self, x):
                y = x @ self.weight
                torch._dynamo.graph_break()
                return y + 1

        m1 = RestartMod()
        torch.compile(m1, backend="eager")(torch.randn(2, 4))
        assert_swappable(m1.weight)

        # Axis 2: SkipFrame - reading the param but tracing no ops skips the
        # frame after the param is fakified.
        torch._dynamo.reset()

        class SkipMod(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.randn(4, 4))

            def forward(self, x):
                return self.weight.shape[0]

        m2 = SkipMod()
        torch.compile(m2, backend="eager")(torch.randn(2, 4))
        assert_swappable(m2.weight)

        # Axis 3: TensorifyScalarRestartAnalysis (backend-raised restart). By
        # the time cleanup runs, tracing_context.fake_mode has been swapped to a
        # fresh backend fake_mode and the tracing describer holding the real
        # params lives on _old_fake_mode, so cleanup must clear BOTH. We assert
        # both describers are emptied on the discarded attempt: without clearing
        # _old_fake_mode its describer still pins the real-param WeakIdRefs
        # (whether they still block swap depends on non-deterministic GC).
        import math

        from torch._dynamo.output_graph import DynamoTracerOutput

        records = []
        orig_cleanup = DynamoTracerOutput._cleanup_output_graph

        def recording_cleanup(tracer_self):
            orig_cleanup(tracer_self)
            og = tracer_self.output_graph_for_cleanup
            if og is None:
                return

            def describer_len(fake_mode):
                if fake_mode is None:
                    return None
                d = fake_mode.fake_tensor_converter.meta_converter.describer
                return len(d.lookup_tensor) + len(d.lookup_storage)

            old_fake_mode = getattr(og, "_old_fake_mode", None)
            records.append(
                (
                    describer_len(og.tracing_context.fake_mode),
                    describer_len(old_fake_mode),
                )
            )

        class TensorifyMod(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.randn(8, 8))

            def forward(self, x, y):
                return math.floor(y**2) * (x @ self.weight)

        torch._dynamo.reset()
        m3 = TensorifyMod()
        x = torch.randn(4, 8)
        # specialize_float=False is required for the scalar-tensorify restart to
        # fire: the dynamic-shapes test variant sets specialize_float=True, which
        # constant-folds the float so no symfloat (and no tensorify restart) is
        # produced. Pin it here so axis 3 deterministically triggers the restart
        # under both the default config and the dynamic-shapes variant.
        with (
            torch._dynamo.config.patch(specialize_float=False),
            mock.patch.object(
                DynamoTracerOutput, "_cleanup_output_graph", recording_cleanup
            ),
        ):
            cm3 = torch.compile(m3, backend="aot_eager")
            cm3(x, 2.0)
            cm3(x, 3.0)  # automatic dynamic -> symfloat -> tensorify restart
            cm3(x, 4.0)

        # At least one discarded attempt must have had _old_fake_mode set (the
        # tensorify restart raised after the backend fake_mode swap).
        self.assertTrue(
            any(old is not None for _, old in records),
            "expected a discarded attempt with _old_fake_mode set",
        )
        # Cleanup must empty BOTH describers on every discarded attempt.
        for cur, old in records:
            if cur is not None:
                self.assertEqual(cur, 0)
            if old is not None:
                self.assertEqual(old, 0)
        assert_swappable(m3.weight)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
