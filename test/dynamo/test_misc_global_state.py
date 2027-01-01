# Owner(s): ["module: dynamo"]
import itertools

import torch
import torch._dynamo.testing
import torch._inductor.config
import torch._inductor.test_case
from torch._dynamo.testing import CompileCounter
from torch.testing._internal.common_utils import (
    HardwareClassification,
    recover_orig_fp32_precision,
    set_default_dtype,
    wrapDeterministicFlagAPITest,
)


class GlobalStateTests(torch._inductor.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    @recover_orig_fp32_precision
    def test_recompile_on_global_state_change(self):
        last_state = []
        cnt = 0

        def my_compiler(gm, _):
            nonlocal cnt
            cnt += 1
            state = read_state()

            def inner(*args):
                last_state[:] = state
                return gm(*args)

            return inner

        def read_state():
            return [
                torch.is_grad_enabled(),
                torch.are_deterministic_algorithms_enabled(),
                torch._C._get_cublas_allow_tf32(),
            ]

        def write_state(state):
            torch.set_grad_enabled(state[0])
            torch.use_deterministic_algorithms(state[1])
            torch._C._set_cublas_allow_tf32(state[2])

        @torch.compile(backend=my_compiler)
        def fn(x):
            return x + 1

        initial_state = read_state()
        y = torch.randn(10)
        try:
            for round in range(3):
                for i in range(len(initial_state)):
                    new_state = [False] * len(initial_state)
                    new_state[i] = True
                    write_state(new_state)
                    if read_state() != new_state:
                        raise AssertionError(f"Expected read_state() == {new_state}")
                    last_state.clear()
                    fn(y)
                    if last_state != new_state:
                        raise AssertionError(f"Expected last_state == {new_state}")
                    if round == 0:
                        if cnt != i + 1:
                            raise AssertionError(f"Expected cnt == {i + 1}, got {cnt}")
                    else:
                        if cnt != len(initial_state):
                            raise AssertionError(
                                f"Expected cnt == {len(initial_state)}, got {cnt}"
                            )
        finally:
            write_state(initial_state)

    def test_grad_state_mutated(self):
        prior = torch.is_grad_enabled()
        value = None
        cnt = CompileCounter()

        @torch._dynamo.allow_in_graph
        def check_state():
            nonlocal value
            value = torch.is_grad_enabled()

        @torch.compile(backend=cnt, fullgraph=True)
        def fn(x):
            check_state()
            torch.set_grad_enabled(False)
            return x + 1

        try:
            torch.set_grad_enabled(True)
            fn(torch.randn(10))
            if value is not True:
                raise AssertionError(f"Expected value is True, got {value}")
            if torch.is_grad_enabled() is not False:
                raise AssertionError("Expected grad disabled after fn()")

            value = None
            torch.set_grad_enabled(True)
            fn(torch.randn(10))
            if value is not True:
                raise AssertionError(f"Expected value is True, got {value}")
            if torch.is_grad_enabled() is not False:
                raise AssertionError("Expected grad disabled after fn()")

            if cnt.frame_count != 1:
                raise AssertionError(f"Expected frame_count 1, got {cnt.frame_count}")
        finally:
            torch.set_grad_enabled(prior)

    def test_deterministic_algorithms_mutated(self):
        prior = torch.are_deterministic_algorithms_enabled()
        prior_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        value = None
        warn_only = None
        cnt = CompileCounter()

        @torch._dynamo.allow_in_graph
        def check_state():
            nonlocal value
            nonlocal warn_only
            value = torch.are_deterministic_algorithms_enabled()
            warn_only = torch.is_deterministic_algorithms_warn_only_enabled()

        @torch.compile(backend=cnt, fullgraph=True)
        def fn(x):
            check_state()
            assert torch.are_deterministic_algorithms_enabled() is True  # noqa: S101
            torch.use_deterministic_algorithms(False, warn_only=False)
            return x + 1

        def run_fn():
            torch.use_deterministic_algorithms(True, warn_only=True)
            fn(torch.randn(10))
            if value is not True:
                raise AssertionError(f"Expected value is True, got {value}")
            if warn_only is not True:
                raise AssertionError(f"Expected warn_only is True, got {warn_only}")
            if torch.are_deterministic_algorithms_enabled() is not False:
                raise AssertionError(
                    "Expected deterministic algorithms disabled after fn()"
                )
            if torch.is_deterministic_algorithms_warn_only_enabled() is not False:
                raise AssertionError("Expected warn_only disabled after fn()")

        try:
            run_fn()
            value, warn_only = None, None
            run_fn()
            if cnt.frame_count != 1:
                raise AssertionError(f"Expected frame_count 1, got {cnt.frame_count}")
        finally:
            torch.use_deterministic_algorithms(prior, warn_only=prior_warn_only)

    def test_inductor_deterministic_preserved(self):
        prior = torch.are_deterministic_algorithms_enabled()
        prior_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        prior_inductor_deterministic = torch._inductor.config.deterministic
        try:
            torch.use_deterministic_algorithms(False)
            with torch._inductor.config.patch(deterministic=True):
                fn = torch.compile(lambda x: x + 1, backend="eager")
                self.assertEqual(fn(torch.ones(2)), torch.full((2,), 2.0))
                self.assertTrue(torch._inductor.config.deterministic)
                self.assertFalse(torch.are_deterministic_algorithms_enabled())
        finally:
            torch.use_deterministic_algorithms(prior, warn_only=prior_warn_only)
            torch._inductor.config.deterministic = prior_inductor_deterministic

    def test_deterministic_algorithms_warn_only_mutated(self):
        prior = torch.are_deterministic_algorithms_enabled()
        prior_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        value = None
        warn_only = None
        cnt = CompileCounter()

        @torch._dynamo.allow_in_graph
        def check_state():
            nonlocal value
            nonlocal warn_only
            value = torch.are_deterministic_algorithms_enabled()
            warn_only = torch.is_deterministic_algorithms_warn_only_enabled()

        @torch.compile(backend=cnt, fullgraph=True)
        def fn(x):
            torch.use_deterministic_algorithms(True, warn_only=True)
            check_state()
            res = x.scatter_add(
                0,
                torch.tensor([0, 1, 0]),
                torch.tensor([1.0, 2.0, 3.0]),
            )
            torch.use_deterministic_algorithms(False, warn_only=True)
            return res

        def run_fn():
            torch.use_deterministic_algorithms(False, warn_only=False)
            result = fn(torch.zeros(2))
            self.assertEqual(result, torch.tensor([4.0, 2.0]))
            if value is not True:
                raise AssertionError(f"Expected value is True, got {value}")
            if warn_only is not True:
                raise AssertionError(f"Expected warn_only is True, got {warn_only}")
            if torch.are_deterministic_algorithms_enabled() is not False:
                raise AssertionError(
                    "Expected deterministic algorithms disabled after fn()"
                )
            if torch.is_deterministic_algorithms_warn_only_enabled() is not True:
                raise AssertionError("Expected warn_only enabled after fn()")

        try:
            run_fn()
            value, warn_only = None, None
            run_fn()
            if cnt.frame_count != 1:
                raise AssertionError(f"Expected frame_count 1, got {cnt.frame_count}")
        finally:
            torch.use_deterministic_algorithms(prior, warn_only=prior_warn_only)

    def _restore_deterministic_state(self):
        prior, prior_warn_only = torch._C._get_deterministic_algorithms_default()
        prior_inductor = torch._inductor.config.deterministic

        def restore():
            torch._C._set_deterministic_algorithms(prior, warn_only=prior_warn_only)
            torch._inductor.config.deterministic = prior_inductor

        self.addCleanup(restore)

    def test_inductor_deterministic_survives_compile(self):
        # Deterministic mode set through Inductor alone stays on after frames
        # compile, and does not turn on deterministic algorithms.
        self._restore_deterministic_state()
        torch.use_deterministic_algorithms(False)
        with torch._inductor.config.patch(deterministic=True):
            for fn in (lambda x: x + 1, lambda x: x * 2):
                torch.compile(fn, backend="eager")(torch.randn(4))
            self.assertTrue(torch._inductor.config.deterministic)
            self.assertFalse(torch.are_deterministic_algorithms_enabled())

    def test_inductor_deterministic_in_backward_compile(self):
        # The backward is compiled lazily, after the frame's compile finished;
        # it must still be compiled in deterministic mode.
        self._restore_deterministic_state()
        torch.use_deterministic_algorithms(False)
        seen = []

        def record(graph):
            seen.append(torch._inductor.config.deterministic)

        with torch._inductor.config.patch(
            deterministic=True, post_grad_custom_post_pass=record
        ):
            x = torch.randn(4, requires_grad=True)
            torch.compile(lambda x: (x.sin() * 2).sum(), backend="inductor")(
                x
            ).backward()
        self.assertGreaterEqual(len(seen), 2)  # forward and backward
        self.assertTrue(all(seen), seen)

    def test_set_deterministic_debug_mode_controls_inductor_mode(self):
        self._restore_deterministic_state()
        with torch._inductor.config.patch(deterministic=False):
            torch.set_deterministic_debug_mode("warn")
            self.assertTrue(torch._inductor.config.deterministic_mode_enabled())
            torch.set_deterministic_debug_mode("default")
            self.assertFalse(torch._inductor.config.deterministic_mode_enabled())

    def test_deterministic_algorithms_warn_only_compile_time_value(self):
        prior = torch.are_deterministic_algorithms_enabled()
        prior_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        backend = torch._dynamo.testing.EagerAndRecordGraphs()

        @torch.compile(backend=backend, fullgraph=True)
        def fn(x, warn_only):
            torch.use_deterministic_algorithms(True, warn_only=warn_only)
            return x + 1

        try:
            for expected_warn_only in (True, False):
                torch.use_deterministic_algorithms(False, warn_only=False)
                result = fn(torch.ones(2), expected_warn_only)
                self.assertEqual(result, torch.full((2,), 2.0))
                self.assertTrue(torch.are_deterministic_algorithms_enabled())
                self.assertEqual(
                    torch.is_deterministic_algorithms_warn_only_enabled(),
                    expected_warn_only,
                )

            self.assertEqual(len(backend.graphs), 2)
            warn_only_values = []
            for gm in backend.graphs:
                set_deterministic_nodes = [
                    node
                    for node in gm.graph.nodes
                    if node.op == "call_function"
                    and node.target is torch._C._set_deterministic_algorithms
                ]
                self.assertEqual(len(set_deterministic_nodes), 1)
                self.assertEqual(set_deterministic_nodes[0].args, (True,))
                warn_only_values.append(set_deterministic_nodes[0].kwargs["warn_only"])
            self.assertEqual(warn_only_values, [True, False])
        finally:
            torch.use_deterministic_algorithms(prior, warn_only=prior_warn_only)

    def test_default_dtype_change(self):
        @torch.compile(backend="eager")
        def foo():
            def inner(a, b, res_dtype):
                print(a, b, res_dtype)
                self.assertEqual(torch.result_type(a, b), res_dtype)

            inner(torch.tensor(1, device="cpu"), 1.0, torch.get_default_dtype())

        with set_default_dtype(torch.float):
            foo()
        with set_default_dtype(torch.double):
            foo()

    @wrapDeterministicFlagAPITest
    def test_backward_deterministic_mode_mismatch_warning(self):
        @torch.compile(backend="aot_eager")
        def func(a, b):
            return a + b

        for forward_deterministic, backward_deterministic in itertools.product(
            [True, False], [True, False]
        ):
            torch.use_deterministic_algorithms(forward_deterministic)
            a = torch.randn(10, requires_grad=True)
            res = func(a, 1)
            grad = torch.ones_like(res)
            torch.use_deterministic_algorithms(backward_deterministic)

            if not forward_deterministic and backward_deterministic:
                with self.assertRaisesRegex(
                    RuntimeError,
                    r"^This compiled backward function is being run with torch\.use_deterministic_algorithms",
                ):
                    res.backward(grad)

            else:
                res.backward(grad)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
