# Owner(s): ["module: dynamo"]
import torch
import torch._dynamo.test_case
import torch._dynamo.testing
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
)


class SourcelessCtxManagerTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def _make_sourceless_cls_getter(self, cls):
        # The tests below cover a method whose closure Dynamo reaches with no
        # source. A plain A().method(x) no longer does that: an instance built
        # inside the compiled function is sourced through its class, which has
        # a source (_compile_local_instance_call covers that path). The getter
        # returned here reaches cls.method with no source instead. If Dynamo
        # learns to source a class dict behind a metaclass like _Meta (see
        # gh-202448), these tests stop reaching the sourceless path: the
        # *_graph_breaks tests then fail on their gb_type assertions, while
        # test_sourceless_bound_method_in_closure, which makes none, would keep
        # passing.
        #
        # _Meta shadows __dict__ with a property, so Dynamo cannot source the
        # class dict of _Holder.
        class _Meta(type):
            __dict__ = property(lambda c: type.__dict__["__dict__"].__get__(c))

        # _Holder keeps cls.method in that unsourceable class dict.
        class _Holder(metaclass=_Meta):
            target = cls.method

        # type's own __dict__ descriptor reads _Holder's dict past the property
        # and returns the raw function, with no source.
        _get_dunder_dict = type.__dict__["__dict__"].__get__

        # _Proxy keeps the get_A()().method(x) call shape and passes a fresh
        # cls() as self, as A().method(x) does.
        class _Proxy:
            def method(self, x):
                return _get_dunder_dict(_Holder)["target"](cls(), x)

        return lambda: _Proxy

    def _compile_local_instance_call(self, cls, x, fullgraph=True):
        # The call _make_sourceless_cls_getter stands in for: cls().method(x) on
        # an instance built inside the compiled function. cls has a source, so
        # the method is sourced through its MRO and its closure cells are
        # tracked, which avoids the graph break the sourceless path takes.
        def fn(x):
            return cls().method(x)

        torch._dynamo.reset()
        return torch.compile(fn, backend="eager", fullgraph=fullgraph)(x)

    @parametrize("local_instance", [False, True])
    @parametrize(
        "grad_mode_decorator",
        ["no_grad", "enable_grad", "dual_level"],
    )
    def test_sourceless_bound_method_in_closure(
        self, grad_mode_decorator, local_instance
    ):
        # local_instance=True calls A().method(x) on an instance built inside the
        # compiled function, which is sourced through A; False reaches A.method
        # with no source (see _make_sourceless_cls_getter).
        def getter(cls):
            if local_instance:
                return lambda: cls
            return self._make_sourceless_cls_getter(cls)

        # Each case makes the decorator's state change observable.
        if grad_mode_decorator == "no_grad":

            class A:
                @torch.no_grad()
                def method(self, x):
                    return x + 1

            get_A = getter(A)

            def fn(x):
                return get_A()().method(x)

        elif grad_mode_decorator == "enable_grad":

            class A:
                @torch.enable_grad()
                def method(self, x):
                    return x + 1

            get_A = getter(A)

            def fn(x):
                with torch.no_grad():
                    return get_A()().method(x)

        else:

            class A:
                @torch.autograd.forward_ad.dual_level()
                def method(self, x):
                    return x + torch.autograd.forward_ad._current_level

            get_A = getter(A)

            def fn(x):
                return get_A()().method(x)

        x = torch.tensor(1.0, requires_grad=True)
        ref = fn(x)
        torch._dynamo.reset()
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        res = opt_fn(x)
        self.assertEqual(ref, res)
        if grad_mode_decorator in ("no_grad", "enable_grad"):
            self.assertEqual(ref.requires_grad, res.requires_grad)

    def test_sourceless_bound_method_in_closure_set_grad_enabled_graph_breaks(self):
        # set_grad_enabled.clone() is excluded because its constructor needs an arg.
        class A:
            @torch.set_grad_enabled(False)
            def method(self, x):
                return x + 1

        get_A = self._make_sourceless_cls_getter(A)

        def fn(x):
            return get_A()().method(x)

        x = torch.tensor(1.0, requires_grad=True)
        ref = fn(x)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=False)
        res = opt_fn(x)
        self.assertEqual(ref, res)
        self.assertEqual(ref.requires_grad, res.requires_grad)

        torch._dynamo.reset()
        with self.assertRaises(torch._dynamo.exc.Unsupported) as ctx:
            torch.compile(fn, backend="eager", fullgraph=True)(x)
        self.assertEqual(
            ctx.exception.gb_type,
            "Sourceless _DecoratorContextManager method reconstruction unsupported",
        )

        res = self._compile_local_instance_call(A, x, fullgraph=False)
        self.assertEqual(ref, res)
        self.assertEqual(ref.requires_grad, res.requires_grad)
        # Sourced, the decorator's ctx_factory still calls set_grad_enabled.clone,
        # which lives in a module Dynamo skips.
        with self.assertRaises(torch._dynamo.exc.Unsupported) as ctx:
            self._compile_local_instance_call(A, x)
        self.assertEqual(
            ctx.exception.gb_type, "Attempted to call function marked as skipped"
        )

    @parametrize("mode", [True, False])
    def test_sourceless_bound_method_in_closure_inference_mode_graph_breaks(self, mode):
        # inference_mode.clone() needs a source to guard self.mode.
        class A:
            @torch.inference_mode(mode)
            def method(self, x):
                return x + 1

        get_A = self._make_sourceless_cls_getter(A)

        def fn(x):
            return get_A()().method(x)

        x = torch.tensor(1.0, requires_grad=True)
        ref = fn(x)
        torch._dynamo.reset()
        opt_fn = torch.compile(fn, backend="eager", fullgraph=False)
        res = opt_fn(x)
        self.assertEqual(ref, res)
        self.assertEqual(torch.is_inference(ref), torch.is_inference(res))

        torch._dynamo.reset()
        with self.assertRaises(torch._dynamo.exc.Unsupported) as ctx:
            torch.compile(fn, backend="eager", fullgraph=True)(x)
        self.assertEqual(
            ctx.exception.gb_type,
            "Sourceless _DecoratorContextManager method reconstruction unsupported",
        )

        res = self._compile_local_instance_call(A, x)
        self.assertEqual(ref, res)
        self.assertEqual(torch.is_inference(ref), torch.is_inference(res))

    def test_sourced_inference_mode_clone_guards_on_mode(self):
        im = torch.inference_mode(True)

        @im
        def fn(x):
            return x + 1

        x = torch.tensor(1.0)

        torch._dynamo.reset()
        res1 = torch.compile(fn, backend="eager", fullgraph=True)(x)
        self.assertEqual(torch.is_inference(res1), True)

        im.mode = False
        # No reset: the guard on im.mode must trigger recompilation.
        res2 = torch.compile(fn, backend="eager", fullgraph=True)(x)
        self.assertEqual(torch.is_inference(res2), False)

    def test_sourceless_generic_ctx_manager_with_usage_graph_breaks(self):
        class MyCM:
            def __init__(self):
                self.entered = 0
                self.exited = 0

            def __enter__(self):
                self.entered += 1
                return self

            def __exit__(self, *a):
                self.exited += 1
                return False

        def make_method(cm):
            local_cm = cm

            def method(self, x):
                with local_cm:
                    return x + 1

            return method

        class A:
            method = make_method(MyCM())

        get_A = self._make_sourceless_cls_getter(A)

        def fn(x):
            return get_A()().method(x)

        x = torch.tensor(1.0)
        ref = fn(x)
        cm = A.method.__closure__[0].cell_contents
        self.assertEqual((cm.entered, cm.exited), (1, 1))

        torch._dynamo.reset()
        res = torch.compile(fn, backend="eager", fullgraph=False)(x)
        self.assertEqual(ref, res)
        self.assertEqual((cm.entered, cm.exited), (2, 2))

        torch._dynamo.reset()
        with self.assertRaises(torch._dynamo.exc.Unsupported) as ctx:
            torch.compile(fn, backend="eager", fullgraph=True)(x)
        self.assertEqual(
            ctx.exception.gb_type,
            "Sourceless context manager without mutation support",
        )

        res = self._compile_local_instance_call(A, x)
        self.assertEqual(ref, res)
        self.assertEqual((cm.entered, cm.exited), (3, 3))

    def test_sourceless_generic_ctx_manager_method_call_graph_breaks(self):
        class Counter:
            def __init__(self):
                self.log = []

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def rec(self, v):
                self.log.append(v)
                return len(self.log)

        def make_method(counter):
            local_counter = counter

            def method(self, x):
                return x + local_counter.rec(1)

            return method

        class A:
            method = make_method(Counter())

        get_A = self._make_sourceless_cls_getter(A)

        def fn(x):
            return get_A()().method(x)

        x = torch.tensor(1.0)
        ref = fn(x)
        counter = A.method.__closure__[0].cell_contents
        self.assertEqual((ref.item(), counter.log), (2.0, [1]))

        torch._dynamo.reset()
        res = torch.compile(fn, backend="eager", fullgraph=False)(x)
        self.assertEqual((res.item(), counter.log), (3.0, [1, 1]))

        torch._dynamo.reset()
        with self.assertRaises(torch._dynamo.exc.Unsupported) as ctx:
            torch.compile(fn, backend="eager", fullgraph=True)(x)
        self.assertEqual(
            ctx.exception.gb_type,
            "Sourceless context manager without mutation support",
        )

        res = self._compile_local_instance_call(A, x)
        self.assertEqual((res.item(), counter.log), (4.0, [1, 1, 1]))

    def test_sourceless_decorator_ctx_manager_other_method_graph_breaks(self):
        class MyCM(torch.utils._contextlib._DecoratorContextManager):
            def __init__(self):
                self.log = []

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def rec(self, v):
                self.log.append(v)
                return len(self.log)

        def make_method(bound):
            local_bound = bound

            def method(self, x):
                return x + local_bound(1)

            return method

        class A:
            method = make_method(MyCM().rec)

        get_A = self._make_sourceless_cls_getter(A)

        def fn(x):
            return get_A()().method(x)

        cm = A.method.__closure__[0].cell_contents.__self__
        x = torch.tensor(1.0)
        ref = fn(x)
        self.assertEqual((ref.item(), cm.log), (2.0, [1]))

        torch._dynamo.reset()
        res = torch.compile(fn, backend="eager", fullgraph=False)(x)
        self.assertEqual((res.item(), cm.log), (3.0, [1, 1]))

        torch._dynamo.reset()
        with self.assertRaises(torch._dynamo.exc.Unsupported) as ctx:
            torch.compile(fn, backend="eager", fullgraph=True)(x)
        self.assertEqual(
            ctx.exception.gb_type,
            "Sourceless _DecoratorContextManager method reconstruction unsupported",
        )

        res = self._compile_local_instance_call(A, x)
        self.assertEqual((res.item(), cm.log), (4.0, [1, 1, 1]))

    def test_sourceless_decorator_ctx_manager_inherited_clone_graph_breaks(self):
        class MyCM(torch.utils._contextlib._DecoratorContextManager):
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        def make_method(bound):
            local_bound = bound

            def method(self, x):
                local_bound()
                return x + 1

            return method

        class A:
            method = make_method(MyCM().clone)

        get_A = self._make_sourceless_cls_getter(A)

        def fn(x):
            return get_A()().method(x)

        x = torch.tensor(1.0)
        ref = fn(x)
        torch._dynamo.reset()
        res = torch.compile(fn, backend="eager", fullgraph=False)(x)
        self.assertEqual(ref, res)

        torch._dynamo.reset()
        with self.assertRaises(torch._dynamo.exc.Unsupported) as ctx:
            torch.compile(fn, backend="eager", fullgraph=True)(x)
        self.assertEqual(
            ctx.exception.gb_type,
            "Sourceless _DecoratorContextManager method reconstruction unsupported",
        )

        self.assertEqual(self._compile_local_instance_call(A, x), ref)

    def test_sourceless_decorator_ctx_manager_mutating_method_graph_breaks(self):
        class MyCM(torch.utils._contextlib._DecoratorContextManager):
            def __init__(self):
                self.n = 0

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def bump(self):
                self.n = self.n + 1
                return self.n

        def make_method(bound):
            local_bound = bound

            def method(self, x):
                return x + local_bound()

            return method

        class A:
            method = make_method(MyCM().bump)

        get_A = self._make_sourceless_cls_getter(A)

        def fn(x):
            return get_A()().method(x)

        cm = A.method.__closure__[0].cell_contents.__self__
        x = torch.tensor(1.0)
        ref = fn(x)
        self.assertEqual((ref.item(), cm.n), (2.0, 1))

        torch._dynamo.reset()
        res = torch.compile(fn, backend="eager", fullgraph=False)(x)
        self.assertEqual((res.item(), cm.n), (3.0, 2))

        torch._dynamo.reset()
        with self.assertRaises(torch._dynamo.exc.Unsupported) as ctx:
            torch.compile(fn, backend="eager", fullgraph=True)(x)
        self.assertEqual(
            ctx.exception.gb_type,
            "Sourceless _DecoratorContextManager method reconstruction unsupported",
        )

        res = self._compile_local_instance_call(A, x)
        self.assertEqual((res.item(), cm.n), (4.0, 3))

    @parametrize("delete", [False, True])
    def test_sourceless_bound_clone_self_mutation_graph_breaks(self, delete):
        def make_method(bound):
            def method(self, x):
                if delete:
                    del bound.__self__.foo
                else:
                    bound.__self__.foo = 1
                return x + 1

            return method

        ctx_manager = torch.no_grad()
        if delete:
            ctx_manager.foo = 0

        class A:
            method = make_method(ctx_manager.clone)

        get_A = self._make_sourceless_cls_getter(A)

        def fn(x):
            return get_A()().method(x)

        x = torch.tensor(1.0)
        ref = fn(x)
        if delete:
            ctx_manager.foo = 0
        else:
            del ctx_manager.foo

        torch._dynamo.reset()
        res = torch.compile(fn, backend="eager", fullgraph=False)(x)
        self.assertEqual(ref, res)
        if delete:
            self.assertFalse(hasattr(ctx_manager, "foo"))
            ctx_manager.foo = 0
        else:
            self.assertEqual(ctx_manager.foo, 1)

        torch._dynamo.reset()
        with self.assertRaises(torch._dynamo.exc.Unsupported) as ctx:
            torch.compile(fn, backend="eager", fullgraph=True)(x)
        self.assertEqual(
            ctx.exception.gb_type,
            "Attribute mutation on an untracked user-defined object",
        )

        if not delete:
            del ctx_manager.foo
        self.assertEqual(self._compile_local_instance_call(A, x), ref)
        if delete:
            self.assertFalse(hasattr(ctx_manager, "foo"))
        else:
            self.assertEqual(ctx_manager.foo, 1)


instantiate_parametrized_tests(SourcelessCtxManagerTests)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
