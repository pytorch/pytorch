# Owner(s): ["module: dynamo"]
import unittest

import torch
import torch._inductor.test_case
from torch._dynamo.decorators import _DimRange
from torch._dynamo.testing import CompileCounter
from torch.fx.experimental.symbolic_shapes import ConstraintViolationError
from torch.testing._internal.common_utils import HardwareClassification
from torch.utils._sympy.numbers import int_oo


class MarkDynamicTests(torch._inductor.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_raise_guard_full_constraint(self):
        y = torch.randn([3, 3, 3])

        def my_dyn_fn(x):
            if x.shape[0] == 3:
                return x.sin()
            return x.cos()

        torch._dynamo.mark_dynamic(y, 0)
        with self.assertRaises(ConstraintViolationError):
            torch.compile(my_dyn_fn, backend="eager")(y)

    def test_raise_guard_indirect_full_constraint(self):
        y = torch.randn([3, 3, 3])

        def dyn_fn(x):
            if x.shape[0] > 3:
                return x.cos()
            if x.shape[0] < 3:
                return x * 2
            return x.sin()

        torch._dynamo.mark_dynamic(y, 0)
        with self.assertRaises(ConstraintViolationError):
            torch.compile(dyn_fn, backend="eager")(y)

    def test_unbacked_2d_expand(self):
        @torch.compile(fullgraph=True, dynamic=True, backend="eager")
        def func(a, b):
            a.expand(b.shape)
            return a * 10

        a = torch.rand(1, 1)
        b = torch.rand(1, 1)

        torch._dynamo.decorators.mark_unbacked(a, 0)
        torch._dynamo.decorators.mark_unbacked(a, 1)
        torch._dynamo.decorators.mark_unbacked(b, 0)
        torch._dynamo.decorators.mark_unbacked(b, 1)
        func(a, b)
        func(torch.rand(4, 5), torch.rand(4, 5))
        # This does not raise an error right now because of a recompilation.
        # https://github.com/pytorch/pytorch/issues/163785
        # with self.assertRaises(AssertionError):
        #     func(torch.rand(1, 1), torch.rand(2, 1))
        func(torch.rand(1, 1), torch.rand(2, 1))

    def _range_recording_backend(self, compiled_ranges):
        """Records the range of the single dynamic dim of each compiled graph."""

        def backend(gm, example_inputs):
            symints = [arg for arg in example_inputs if isinstance(arg, torch.SymInt)]
            if not symints:
                compiled_ranges.append("static")
                return gm.forward
            (symint,) = symints
            vr = symint.node.shape_env.var_to_range[symint.node.expr]
            compiled_ranges.append((vr.lower, vr.upper))
            return gm.forward

        return backend

    # Translation validation changes the exception type, don't run with it
    @torch.fx.experimental._config.patch(translation_validation=False)
    def test_mark_dynamic_with_ranges(self):
        y = torch.randn([8, 3, 3])

        def my_dyn_fn(x):
            if x.shape[0] == 3:
                return x.sin()
            return x.cos()

        torch._dynamo.mark_dynamic(y, 0, min=2, max=5)
        with self.assertRaises(ConstraintViolationError):
            torch.compile(my_dyn_fn, backend="eager")(y)

    def test_maybe_mark_dynamic_with_ranges(self):
        compiled_ranges = []

        def fn(x):
            if x.shape[0] == 3:
                return x.sin()
            return x.cos() * x.shape[0]

        opt_fn = torch.compile(
            fn, backend=self._range_recording_backend(compiled_ranges)
        )

        # min/max do not prevent specialization, the shape[0] == 3 branch
        # specializes the dim instead of raising a constraint violation.
        x = torch.randn(3)
        torch._dynamo.maybe_mark_dynamic(x, 0, min=2, max=5)
        self.assertEqual(opt_fn(x), fn(x))
        self.assertEqual(compiled_ranges, ["static"])

        # The user provided range is used for the dynamic dim.
        x = torch.randn(4)
        torch._dynamo.maybe_mark_dynamic(x, 0, min=2, max=5)
        self.assertEqual(opt_fn(x), fn(x))
        self.assertEqual(compiled_ranges, ["static", (2, 5)])

        # 5 is within [2, 5], the graph above is reused.
        x = torch.randn(5)
        self.assertEqual(opt_fn(x), fn(x))
        self.assertEqual(compiled_ranges, ["static", (2, 5)])

        # 6 is outside [2, 5] and unmarked, recompile with automatic dynamic.
        x = torch.randn(6)
        self.assertEqual(opt_fn(x), fn(x))
        self.assertEqual(compiled_ranges, ["static", (2, 5), (2, int_oo)])

        # A different range is a different request, it recompiles even though the
        # size fits the graphs compiled above.
        x = torch.randn(4)
        torch._dynamo.maybe_mark_dynamic(x, 0, min=3, max=5)
        self.assertEqual(opt_fn(x), fn(x))
        self.assertEqual(compiled_ranges, ["static", (2, 5), (2, int_oo), (3, 5)])

        # Declaring the same range again reuses the graph compiled for it.
        x = torch.randn(4)
        torch._dynamo.maybe_mark_dynamic(x, 0, min=3, max=5)
        self.assertEqual(opt_fn(x), fn(x))
        self.assertEqual(compiled_ranges, ["static", (2, 5), (2, int_oo), (3, 5)])

        # Re-marking the same tensor object also recompiles. The guard holds a snapshot
        # of the declared ranges, so mutating the tensor it was compiled with cannot make
        # the stale graph look like a match.
        torch._dynamo.maybe_mark_dynamic(x, 0, min=3, max=4)
        self.assertEqual(opt_fn(x), fn(x))
        self.assertEqual(
            compiled_ranges, ["static", (2, 5), (2, int_oo), (3, 5), (3, 4)]
        )

    # Translation validation changes the exception type, don't run with it: the
    # constraint violation is raised by create_symbol, nested inside the recorded
    # top level _create_symbolic_sizes_strides_storage_offset event. recording.py pops
    # that failed event from the log while the mutations it already made to the
    # ShapeEnv stay, so the replayed ShapeEnv differs and NotEqualError surfaces.
    @torch.fx.experimental._config.patch(translation_validation=False)
    def test_maybe_mark_dynamic_range_narrow_and_extend(self):
        compiled_ranges = []

        def fn(x):
            if x.shape[0] < 5:
                return x.sin()
            return x.cos() * x.shape[0]

        opt_fn = torch.compile(
            fn, backend=self._range_recording_backend(compiled_ranges)
        )

        # Guards may narrow the requested range, [2, 5] becomes [2, 4].
        x = torch.randn(4)
        torch._dynamo.maybe_mark_dynamic(x, 0, min=2, max=5)
        self.assertEqual(opt_fn(x), fn(x))
        self.assertEqual(compiled_ranges, [(2, 4)])

        # The range is never extended to fit the input, a hint outside of it is an
        # error even though a graph compiled for a wider range is cached.
        x = torch.randn(6)
        torch._dynamo.maybe_mark_dynamic(x, 0, min=2, max=5)
        with self.assertRaisesRegex(
            ConstraintViolationError, r"6 not in range \[2, 5\]"
        ):
            opt_fn(x)

    def test_maybe_mark_dynamic_half_open_range_small_hint(self):
        compiled_ranges = []

        def fn(x):
            return x.cos() * x.shape[0]

        opt_fn = torch.compile(
            fn, backend=self._range_recording_backend(compiled_ranges)
        )

        # A half open range must not imply a lower bound the user never declared: a size
        # 1 input satisfies max=8 and specializes, which this API allows, rather than
        # raising "1 not in range [2, 8]".
        x = torch.randn(1)
        torch._dynamo.maybe_mark_dynamic(x, 0, max=8)
        self.assertEqual(opt_fn(x), fn(x))
        self.assertEqual(compiled_ranges, ["static"])

        # For a hint that does not specialize, the shape env still narrows the lower
        # bound to 2 on its own, since 0 and 1 are specialized for backed sizes.
        x = torch.randn(4)
        torch._dynamo.maybe_mark_dynamic(x, 0, max=8)
        self.assertEqual(opt_fn(x), fn(x))
        self.assertEqual(compiled_ranges, ["static", (2, 8)])

    # Translation validation changes the exception type, don't run with it
    @torch.fx.experimental._config.patch(translation_validation=False)
    def test_mark_dynamic_half_open_range_small_hint(self):
        compiled_ranges = []

        def fn(x):
            return x.cos() * x.shape[0]

        opt_fn = torch.compile(
            fn, backend=self._range_recording_backend(compiled_ranges)
        )

        # Same rule as maybe_mark_dynamic: max=8 declares no lower bound, the shape env
        # narrows it to 2 on its own for a backed size.
        x = torch.randn(4)
        torch._dynamo.mark_dynamic(x, 0, max=8)
        self.assertEqual(opt_fn(x), fn(x))
        self.assertEqual(compiled_ranges, [(2, 8)])

        # min alone leaves the upper bound open.
        x = torch.randn(4)
        torch._dynamo.mark_dynamic(x, 0, min=3)
        self.assertEqual(opt_fn(x), fn(x))
        self.assertEqual(compiled_ranges, [(2, 8), (3, int_oo)])

        # Where maybe_mark_dynamic accepts a size 1 hint by specializing, mark_dynamic
        # errors, since it does not allow the dim to specialize.
        x = torch.randn(1)
        torch._dynamo.mark_dynamic(x, 0, max=8)
        with self.assertRaises(ConstraintViolationError):
            opt_fn(x)

    @torch.fx.experimental._config.patch(backed_size_oblivious=True)
    def test_maybe_mark_dynamic_half_open_range_shape_env_lower_bound(self):
        compiled_ranges = []

        def fn(x):
            return x.cos() * x.shape[0]

        # The bound the user left out comes from the shape env, not from the declared
        # range, so with 0 and 1 no longer specialized the dim starts at 0 instead of 2.
        x = torch.randn(1)
        torch._dynamo.maybe_mark_dynamic(x, 0, max=8)
        opt_fn = torch.compile(
            fn, backend=self._range_recording_backend(compiled_ranges)
        )
        self.assertEqual(opt_fn(x), fn(x))
        self.assertEqual(compiled_ranges, [(0, 8)])

    def test_maybe_mark_dynamic_with_partial_range(self):
        for kwargs, expected in (
            ({"min": 3}, (3, int_oo)),
            ({"max": 8}, (2, 8)),
            ({}, (2, int_oo)),
        ):
            with self.subTest(kwargs=kwargs):
                torch._dynamo.reset()
                compiled_ranges = []

                def fn(x):
                    return x.cos() * x.shape[0]

                x = torch.randn(4)
                torch._dynamo.maybe_mark_dynamic(x, 0, **kwargs)
                opt_fn = torch.compile(
                    fn, backend=self._range_recording_backend(compiled_ranges)
                )
                self.assertEqual(opt_fn(x), fn(x))
                self.assertEqual(compiled_ranges, [expected])

    def test_maybe_mark_dynamic_range_override(self):
        compiled_ranges = []

        def fn(x):
            return x.cos() * x.shape[0]

        # A second call for the same dim overrides the range of the first one.
        x = torch.randn(4)
        torch._dynamo.maybe_mark_dynamic(x, 0, min=2, max=5)
        torch._dynamo.maybe_mark_dynamic(x, 0, min=3, max=4)
        opt_fn = torch.compile(
            fn, backend=self._range_recording_backend(compiled_ranges)
        )
        self.assertEqual(opt_fn(x), fn(x))
        self.assertEqual(compiled_ranges, [(3, 4)])

    def test_mark_dynamic_range_cleared_by_bare_remark(self):
        # Last call wins: a call without min/max declares no range for the dim, which
        # drops a range an earlier call declared. The attribute goes away with the last
        # entry, so "no range declared" has a single representation.
        for mark in (torch._dynamo.mark_dynamic, torch._dynamo.maybe_mark_dynamic):
            with self.subTest(mark=mark.__name__):
                x = torch.randn(4)
                mark(x, 0, min=2, max=5)
                mark(x, 0)
                self.assertFalse(hasattr(x, "_dynamo_dynamic_range"))

    def test_maybe_mark_dynamic_range_with_index_list(self):
        # The list form applies the same range to every listed dim.
        x = torch.randn(4, 6)
        torch._dynamo.maybe_mark_dynamic(x, [0, 1], min=2, max=8)
        self.assertEqual(x._dynamo_weak_dynamic_indices, {0, 1})
        self.assertEqual(
            x._dynamo_dynamic_range, {_DimRange(0, 2, 8), _DimRange(1, 2, 8)}
        )

    def test_maybe_mark_dynamic_range_mirrored_to_subclass_inner_tensors(self):
        from torch.testing._internal.two_tensor import TwoTensor

        # Marking a traceable wrapper subclass mirrors onto the inner tensors of the
        # same dim, bounds included.
        x = TwoTensor(torch.randn(4, 6), torch.randn(4, 6))
        torch._dynamo.maybe_mark_dynamic(x, 0, min=2, max=5)
        for inner in (x.a, x.b):
            self.assertEqual(inner._dynamo_weak_dynamic_indices, {0})
            self.assertEqual(inner._dynamo_dynamic_range, {_DimRange(0, 2, 5)})

    def test_mark_dynamic_range_copied_with_tensor_attributes(self):
        from torch._dynamo.utils import copy_dynamo_tensor_attributes

        # A clone keeps the marking and its declared range, otherwise it would
        # compile under different constraints than the tensor it came from.
        src = torch.randn(4)
        torch._dynamo.maybe_mark_dynamic(src, 0, min=2, max=5)
        dst = torch.randn(4)
        copy_dynamo_tensor_attributes(src, dst)
        self.assertEqual(dst._dynamo_weak_dynamic_indices, {0})
        self.assertEqual(dst._dynamo_dynamic_range, {_DimRange(0, 2, 5)})
        # The copy must not alias the source, mutating one must not touch the other.
        torch._dynamo.maybe_mark_dynamic(dst, 0, min=3, max=4)
        self.assertEqual(src._dynamo_dynamic_range, {_DimRange(0, 2, 5)})

    # Translation validation changes the exception type, don't run with it
    @torch.fx.experimental._config.patch(translation_validation=False)
    def test_mark_dynamic_takes_precedence_over_maybe_mark_dynamic(self):
        compiled_ranges = []

        def fn(x):
            return x.cos() * x.shape[0]

        # A dim may carry both markings, marked_dynamic is tested first in
        # _automatic_dynamic so mark_dynamic wins, and the range is the one the last
        # call to declare bounds left behind.
        x = torch.randn(4)
        torch._dynamo.maybe_mark_dynamic(x, 0, min=2, max=5)
        torch._dynamo.mark_dynamic(x, 0, min=3, max=6)
        opt_fn = torch.compile(
            fn, backend=self._range_recording_backend(compiled_ranges)
        )
        self.assertEqual(opt_fn(x), fn(x))
        self.assertEqual(compiled_ranges, [(3, 6)])

        # Enforcement follows mark_dynamic too: specializing the dim is an error rather
        # than the warning maybe_mark_dynamic alone would give.
        def specializing_fn(x):
            if x.shape[0] == 4:
                return x.sin()
            return x.cos()

        y = torch.randn(4)
        torch._dynamo.maybe_mark_dynamic(y, 0)
        torch._dynamo.mark_dynamic(y, 0)
        with self.assertRaises(ConstraintViolationError):
            torch.compile(specializing_fn, backend="eager")(y)

        # mark_dynamic drops the dim from the weak set, so every consumer agrees on the
        # semantics rather than depending on which index set it tests first. Non strict
        # export tests the weak set first, and must enforce the dim like dynamo does.
        class Specializing(torch.nn.Module):
            def forward(self, x):
                return specializing_fn(x)

        for strict in (True, False):
            with self.subTest(strict=strict):
                e = torch.randn(4)
                torch._dynamo.maybe_mark_dynamic(e, 0, min=2, max=5)
                torch._dynamo.mark_dynamic(e, 0)
                self.assertEqual(e._dynamo_dynamic_indices, {0})
                self.assertEqual(e._dynamo_weak_dynamic_indices, set())
                with self.assertRaises(
                    (
                        torch._dynamo.exc.UserError,
                        ConstraintViolationError,
                    )
                ):
                    torch.export.export(Specializing(), (e,), strict=strict)

        # Different dims of the same tensor may use different APIs.
        z = torch.randn(4, 4)
        torch._dynamo.mark_dynamic(z, 0)
        torch._dynamo.maybe_mark_dynamic(z, 1, min=2, max=5)
        self.assertEqual(z._dynamo_dynamic_range, {_DimRange(1, 2, 5)})

        # A weak marking of a dim mark_dynamic already covers is ignored, its bounds
        # included: they would otherwise be enforced by the mark_dynamic path.
        w = torch.randn(4)
        torch._dynamo.mark_dynamic(w, 0)
        torch._dynamo.maybe_mark_dynamic(w, 0, min=2, max=5)
        self.assertFalse(hasattr(w, "_dynamo_weak_dynamic_indices"))
        self.assertFalse(hasattr(w, "_dynamo_dynamic_range"))

        # so narrowing the dim stays allowed, RelaxedUnspecConstraint only forbids
        # collapsing it to a single value.
        def narrowing_fn(x):
            if x.shape[0] < 5:
                return x.sin()
            return x.cos()

        self.assertEqual(
            torch.compile(narrowing_fn, backend="eager")(w), narrowing_fn(w)
        )

    def test_mark_dynamic_range_change_recompiles(self):
        compiled_ranges = []

        def fn(x):
            return x.cos() * x.shape[0]

        opt_fn = torch.compile(
            fn, backend=self._range_recording_backend(compiled_ranges)
        )

        # mark_dynamic shares the range attribute with maybe_mark_dynamic, so a
        # changed range recompiles here as well. A range the user left half open is
        # completed with the bounds a backed size already has.
        x = torch.randn(4)
        torch._dynamo.mark_dynamic(x, 0, min=2, max=5)
        self.assertEqual(opt_fn(x), fn(x))
        self.assertEqual(compiled_ranges, [(2, 5)])

        x = torch.randn(4)
        torch._dynamo.mark_dynamic(x, 0, min=3)
        self.assertEqual(opt_fn(x), fn(x))
        self.assertEqual(compiled_ranges, [(2, 5), (3, int_oo)])

    def test_maybe_mark_dynamic_range_with_propagated_dynamic_dim(self):
        def fn(x):
            return x.cos() * x.shape[0] * x.shape[1]

        x = torch.randn(4, 4)
        torch._dynamo.maybe_mark_dynamic(x, 0, min=2, max=5)
        # dim 1 is weakly dynamic without a declared range, this used to raise
        # IndexError while looking up its range.
        x._dynamo_propagated_dynamic_indices = {1}
        self.assertEqual(torch.compile(fn, backend="eager")(x), fn(x))

    def test_dim_marking_skipped_under_fx_tracing(self):
        # FX tracers ignore @forbid_in_graph and pass a Proxy. Reading a marking
        # attribute off one used to raise TraceError: Proxy.__getattr__ answers every
        # name, so `in` fell through to iterating the Proxy.
        class M(torch.nn.Module):
            def forward(self, x):
                torch._dynamo.maybe_mark_dynamic(x, 0)
                torch._dynamo.maybe_mark_dynamic(x, 0, min=2, max=5)
                torch._dynamo.mark_dynamic(x, 1)
                torch._dynamo.mark_dynamic(x, 1, min=2, max=5)
                return x.cos()

        gm = torch.fx.symbolic_trace(M())
        # The marking is dropped, not recorded as graph nodes.
        self.assertEqual(
            [n.op for n in gm.graph.nodes], ["placeholder", "call_method", "output"]
        )
        x = torch.randn(4, 4)
        self.assertEqual(gm(x), x.cos())

    def test_mark_static(self):
        counter = CompileCounter()

        def my_dyn_fn(x):
            return x.cos()

        y = torch.randn([3])
        torch._dynamo.mark_static(y, 0)
        torch.compile(my_dyn_fn, backend=counter)(y)

        z = torch.randn([4])
        torch.compile(my_dyn_fn, backend=counter)(z)

        self.assertEqual(counter.frame_count, 2)

    def test_no_raise_guard_partial_constraint(self):
        y = torch.randn([3, 3, 3])

        def my_dyn_fn(x):
            if x.shape[0] > 3:
                return x.sin()
            return x.cos()

        torch.compile(my_dyn_fn, backend="eager")(y)
        torch._dynamo.mark_dynamic(y, 0)
        torch._dynamo.reset()
        torch.compile(my_dyn_fn, backend="eager")(y)

    def test_no_raise_guard_partial_constraint_across_break(self):
        y = torch.randn([3, 3, 3])

        def my_dyn_fn(x, y):
            z = x * y

            torch._dynamo.graph_break()
            if z.shape[0] > 2:
                return z.cos()

            return x.cos()

        torch.compile(my_dyn_fn, backend="eager")(y, y)
        torch._dynamo.mark_dynamic(y, 0)
        torch._dynamo.reset()
        torch.compile(my_dyn_fn, backend="eager")(y, y)

    # Sadly, this does not throw - we do not prop correctly across the graph break
    @unittest.expectedFailure
    def test_raise_guard_partial_constraint_across_break(self):
        y = torch.randn([3, 3, 3])

        def my_dyn_fn(x, y):
            z = x * y

            torch._dynamo.graph_break()
            if z.shape[0] == 3:
                return z.cos()

            return x.cos()

        torch.compile(my_dyn_fn, backend="eager")(y, y)
        torch._dynamo.mark_dynamic(y, 0)
        torch._dynamo.reset()
        with self.assertRaisesRegex(
            Exception,
        ):
            torch.compile(my_dyn_fn, backend="eager")(y, y)

    def test_raise_guard_partial_constraint_no_graph_break(self):
        y = torch.randn([3, 3, 3])

        def my_dyn_fn(x, y):
            z = x * y

            if z.shape[0] == 3:
                return z.cos()

            return x.cos()

        torch._dynamo.mark_dynamic(y, 0)
        with self.assertRaises(ConstraintViolationError):
            torch.compile(my_dyn_fn, backend="eager")(y, y)

    def test_cannot_trace_mark_dynamic(self):
        y = torch.randn([3, 3, 3])

        def my_dyn_fn(x):
            torch._dynamo.mark_dynamic(x, 0)
            return x * x

        with self.assertRaisesRegex(
            AssertionError, "Attempt to trace forbidden callable"
        ):
            torch.compile(my_dyn_fn, backend="eager")(y)

    def test_cannot_trace_mark_dynamic_safe_unreached(self):
        y = torch.randn([3, 3, 3])

        def my_dyn_fn(x):
            if x.shape[0] == 3:
                return x
            print("Running", torch._dynamo.mark_dynamic(x, 0))
            return x * x

        torch.compile(my_dyn_fn, backend="eager")(y)

    def test_py_guards_mark_dynamic(self):
        def my_dyn_fn(a):
            if a.shape[0] > 2:
                return a.cos()
            return a.sin()

        counter = CompileCounter()

        # Run with dynamic
        x0 = torch.randn([3, 3, 3])
        torch._dynamo.mark_dynamic(x0, 0)
        torch.compile(my_dyn_fn, backend=counter)(x0)
        self.assertEqual(counter.frame_count, 1)

        # Run without dynamic, no recompile
        x = torch.randn([3, 3, 3])
        torch.compile(my_dyn_fn, backend=counter)(x)
        self.assertEqual(counter.frame_count, 1)

        # Mark a new dim, 1, as dynamic
        x1 = torch.randn([3, 3, 3])
        torch._dynamo.mark_dynamic(x1, 1)
        torch.compile(my_dyn_fn, backend=counter)(x1)
        # Recompile triggered because we marked a new dym as dynamic
        self.assertEqual(counter.frame_count, 2)

        # Reset
        torch._dynamo.reset()
        # Reset counter
        counter = CompileCounter()

        # Run with dynamic 1
        torch.compile(my_dyn_fn, backend=counter)(x1)
        self.assertEqual(counter.frame_count, 1)

        # Run with dynamic 0, not subset
        torch.compile(my_dyn_fn, backend=counter)(x0)
        self.assertEqual(counter.frame_count, 2)

        # Run with dynamic 0, 1, 2, not subset
        x012 = torch.randn([3, 3, 3])
        torch._dynamo.mark_dynamic(x012, 0)
        torch._dynamo.mark_dynamic(x012, 1)
        torch._dynamo.mark_dynamic(x012, 2)
        torch.compile(my_dyn_fn, backend=counter)(x012)
        self.assertEqual(counter.frame_count, 3)

    @torch._dynamo.config.patch(assume_static_by_default=True)
    def test_mark_unbacked_strict(self):
        @torch.compile(backend="eager")
        def fn(x, y):
            return torch.mul(x, y)

        x = torch.ones(5, 5)
        torch._dynamo.decorators.mark_unbacked(x, 0, strict=True)
        torch._dynamo.decorators.mark_unbacked(x, 1, strict=True)
        y = torch.randn(5, 5)

        with self.assertRaisesRegex(RuntimeError, "specialized"):
            fn(x, y)

    @torch.fx.experimental._config.patch(no_data_dependent_graph_break=True)
    def test_unbacked_strict_mode(self):
        @torch.compile(backend="eager")
        def fn(x, y):
            if x.shape[0] == 5:
                return torch.randn(5)
            return torch.mul(x, y)

        x = torch.ones(5, 5)
        torch._dynamo.decorators.mark_unbacked(x, 0)
        torch._dynamo.decorators.mark_unbacked(x, 1)
        y = torch.randn(5, 5)
        with self.assertRaisesRegex(
            RuntimeError, "Could not guard on data-dependent expression"
        ):
            fn(x, y)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
