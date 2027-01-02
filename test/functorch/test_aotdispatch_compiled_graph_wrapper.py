# Owner(s): ["oncall: pt2"]

import math
import pickle
from functools import wraps
from typing import Any, TYPE_CHECKING
from unittest.mock import Mock, patch

import torch
import torch.utils._pytree as pytree
from functorch import make_fx
from functorch.compile import (
    aot_function,
    aot_module_simplified,
    make_boxed_compiler,
    nop,
)
from torch._dynamo.utils import counters
from torch._functorch import config as functorch_config
from torch._functorch._aot_autograd.utils import (
    disable_compiled_graph_wrapper,
    maybe_wrap_compiled_graph,
)
from torch._inductor.output_code import CompiledFxGraph
from torch._inductor.utils import fresh_cache
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    TestCase,
)


if TYPE_CHECKING:
    from collections.abc import Callable


class TestCompiledGraphWrapper(TestCase):
    hw_classification = HardwareClassification.GENERIC

    @parametrize("internal_hook", [False, True])
    def test_disabled_hook_restores_after_an_exception(self, internal_hook) -> None:
        def compiled(x):
            return x

        hook = Mock(return_value=compiled)
        with (
            functorch_config.patch(
                compiled_graph_wrapper=None if internal_hook else hook
            ),
            patch(
                "torch._utils_internal.get_compiled_graph_wrapper", return_value=hook
            ) as getter,
        ):
            with self.assertRaisesRegex(RuntimeError, "scope failed"):
                with disable_compiled_graph_wrapper():
                    self.assertIs(
                        maybe_wrap_compiled_graph(compiled, "forward", graph_name="fw"),
                        compiled,
                    )
                    raise RuntimeError("scope failed")
            hook.assert_not_called()
            getter.assert_not_called()
            self.assertIs(
                maybe_wrap_compiled_graph(compiled, "forward", graph_name="fw"),
                compiled,
            )
            hook.assert_called_once()
            self.assertEqual(getter.call_count, int(internal_hook))

    def test_inductor_pattern_tracing_does_not_invoke_hook(self) -> None:
        roles = []

        def hook(compiled, graph_name, *, graph_role):
            @wraps(compiled)
            def replacement(*args):
                roles.append(graph_role)
                tensors = pytree.tree_leaves(args)
                self.assertFalse(
                    any(isinstance(x, torch._subclasses.FakeTensor) for x in tensors)
                )
                return compiled(*args)

            replacement._boxed_call = getattr(compiled, "_boxed_call", False)
            return replacement

        def attention(q, k, v):
            return (q @ k.transpose(-2, -1) / math.sqrt(8)).softmax(-1) @ v

        inputs = [torch.randn(2, 2, 4, 8, requires_grad=True) for _ in range(3)]
        expected = attention(*inputs)
        expected_grads = torch.autograd.grad(expected.sum(), inputs)
        self.addCleanup(torch._dynamo.reset)
        counters.clear()
        with fresh_cache(), functorch_config.patch(compiled_graph_wrapper=hook):
            for _ in range(2):
                torch._dynamo.reset()
                for inp in inputs:
                    inp.grad = None
                actual = torch.compile(attention, fullgraph=True)(*inputs)
                actual.sum().backward()
                self.assertEqual(actual, expected)
                self.assertEqual([inp.grad for inp in inputs], list(expected_grads))
        self.assertEqual(roles, ["forward", "backward"] * 2)
        self.assertGreater(counters["inductor"]["fuse_attention"], 0)

    def test_unset_hook_returns_the_original_callable(self) -> None:
        compiled = Mock()
        with functorch_config.patch(compiled_graph_wrapper=None):
            self.assertIs(
                maybe_wrap_compiled_graph(
                    compiled, "forward", graph_name="model__0_forward_0"
                ),
                compiled,
            )

    def test_hook_receives_graph_metadata_and_replaces_the_callable(self) -> None:
        def compiled(x):
            return x

        compiled._fx_graph_cache_key = "cache-key"
        compiled._fx_graph_cache_debug_lines = ["debug-line"]
        compiled.guards_expr = "x.size(0) == 3"

        @wraps(compiled)
        def replacement(x):
            return compiled(x)

        wrapper = Mock(return_value=replacement)

        with functorch_config.patch(compiled_graph_wrapper=wrapper):
            actual = maybe_wrap_compiled_graph(
                compiled, "backward", graph_name="model__0_backward_0"
            )

        self.assertIs(actual, replacement)
        wrapper.assert_called_once_with(
            compiled, "model__0_backward_0", graph_role="backward"
        )

    @parametrize(
        "case,expected_reason",
        [
            ("not_callable", "replacement is not callable"),
            ("missing_chain", "does not reach the original"),
            ("cyclic_chain", "cyclic __wrapped__ chain"),
        ],
    )
    def test_invalid_replacement_returns_original(
        self, case: str, expected_reason: str
    ) -> None:
        def compiled(x):
            return x

        if case == "not_callable":
            replacement = None
        elif case == "missing_chain":

            def replacement(x):
                return x

        else:

            def replacement(x):
                return x

            replacement.__wrapped__ = replacement

        wrapper = Mock(return_value=replacement)
        with (
            functorch_config.patch(compiled_graph_wrapper=wrapper),
            self.assertLogs(
                "torch._functorch._aot_autograd.utils", level="WARNING"
            ) as logs,
        ):
            actual = maybe_wrap_compiled_graph(
                compiled, "backward", graph_name="model__0_backward_0"
            )

        self.assertIs(actual, compiled)
        self.assertIn("model__0_backward_0", logs.output[0])
        self.assertIn("backward", logs.output[0])
        self.assertIn(expected_reason, logs.output[0])

    def test_unreadable_replacement_metadata_propagates(self) -> None:
        def compiled(x):
            return x

        class BrokenWrapper:
            def __call__(self, x):
                return x

            @property
            def __wrapped__(self):
                raise RuntimeError("broken metadata")

        with (
            functorch_config.patch(
                compiled_graph_wrapper=Mock(return_value=BrokenWrapper())
            ),
            self.assertRaisesRegex(RuntimeError, "broken metadata"),
        ):
            maybe_wrap_compiled_graph(
                compiled, "forward", graph_name="model__0_forward_0"
            )

    @parametrize("compiled_boxed,replacement_boxed", [(True, False), (False, True)])
    def test_changed_boxed_call_returns_original(
        self, compiled_boxed: bool, replacement_boxed: bool
    ) -> None:
        def compiled(args):
            return args

        def replacement(args):
            return args

        compiled._boxed_call = compiled_boxed
        replacement._boxed_call = replacement_boxed
        replacement.__wrapped__ = compiled

        with (
            functorch_config.patch(
                compiled_graph_wrapper=Mock(return_value=replacement)
            ),
            self.assertLogs(
                "torch._functorch._aot_autograd.utils", level="WARNING"
            ) as logs,
        ):
            actual = maybe_wrap_compiled_graph(
                compiled, "forward", graph_name="model__0_forward_0"
            )

        self.assertIs(actual, compiled)
        self.assertIn("replacement changed _boxed_call", logs.output[0])

    def test_missing_cache_metadata_returns_original(self) -> None:
        metadata_name = "_fx_graph_cache_key"

        def compiled(x):
            return x

        def replacement(x):
            return x

        setattr(compiled, metadata_name, "original")
        replacement.__wrapped__ = compiled

        with (
            functorch_config.patch(
                compiled_graph_wrapper=Mock(return_value=replacement)
            ),
            self.assertLogs(
                "torch._functorch._aot_autograd.utils", level="WARNING"
            ) as logs,
        ):
            actual = maybe_wrap_compiled_graph(
                compiled, "inference", graph_name="model__0_inference_0"
            )

        self.assertIs(actual, compiled)
        self.assertIn(
            f"did not preserve instance attribute {metadata_name}", logs.output[0]
        )

    def test_arbitrary_instance_attributes_are_shallowly_preserved(self) -> None:
        def compiled(x):
            return x

        tensor_metadata = torch.randn(2)
        mutable_metadata = {"tensor": tensor_metadata}
        compiled.tensor_metadata = tensor_metadata
        compiled.mutable_metadata = mutable_metadata

        @wraps(compiled)
        def replacement(x):
            return compiled(x)

        replacement.instrumentation = object()
        with functorch_config.patch(
            compiled_graph_wrapper=Mock(return_value=replacement)
        ):
            actual = maybe_wrap_compiled_graph(
                compiled, "forward", graph_name="model__0_forward_0"
            )

        self.assertIs(actual, replacement)
        self.assertIs(actual.tensor_metadata, tensor_metadata)
        self.assertIs(actual.mutable_metadata, mutable_metadata)
        self.assertIs(actual.instrumentation, replacement.instrumentation)

    def test_callback_exception_propagates(self) -> None:
        def compiled(x):
            return x

        def wrapper(compiled, graph_name, *, graph_role):
            raise RuntimeError("consumer failed")

        with (
            functorch_config.patch(compiled_graph_wrapper=wrapper),
            self.assertRaisesRegex(RuntimeError, "consumer failed"),
        ):
            maybe_wrap_compiled_graph(
                compiled, "forward", graph_name="model__0_forward_0"
            )

    @parametrize("eager_backward", [False, True])
    def test_replacement_executes_without_repeated_wrapping(
        self, eager_backward: bool
    ) -> None:
        wrap_counts: dict[str, int] = {}
        invocation_counts: dict[str, int] = {}

        def wrapper(compiled, graph_name, *, graph_role):
            wrap_counts[graph_role] = wrap_counts.get(graph_role, 0) + 1

            @wraps(compiled)
            def replacement(*args):
                invocation_counts[graph_role] = invocation_counts.get(graph_role, 0) + 1
                return compiled(*args)

            return replacement

        def fn(x):
            return ((x.sin() * x).sum(),)

        x = torch.randn(4, requires_grad=True)
        expected_out = fn(x.detach())[0]
        expected_grad = x.detach().sin() + x.detach() * x.detach().cos()
        with functorch_config.patch(
            compiled_graph_wrapper=wrapper,
            force_non_lazy_backward_lowering=eager_backward,
        ):
            graph = make_fx(fn)(x)
            compiled = aot_module_simplified(
                graph, (x,), fw_compiler=nop, bw_compiler=nop
            )
            out = compiled(x)[0]
            self.assertEqual(wrap_counts.get("backward", 0), int(eager_backward))
            out.backward()
            self.assertEqual(out, expected_out)
            self.assertEqual(x.grad, expected_grad)

            x.grad = None
            out = compiled(x)[0]
            out.backward()
            self.assertEqual(out, expected_out)
            self.assertEqual(x.grad, expected_grad)

        self.assertEqual(wrap_counts, {"forward": 1, "backward": 1})
        self.assertEqual(invocation_counts, {"forward": 2, "backward": 2})

    def test_inductor_artifact_metadata_and_execution(self) -> None:
        wrapped: dict[str, Callable[..., Any]] = {}
        cache_keys: dict[str, Any] = {}
        invocation_counts: dict[str, int] = {}

        def wrapper(compiled, graph_name, *, graph_role):
            artifact = compiled
            visited: set[int] = set()
            while not isinstance(artifact, CompiledFxGraph):
                self.assertNotIn(id(artifact), visited)
                visited.add(id(artifact))
                self.assertTrue(hasattr(artifact, "__wrapped__"))
                artifact = artifact.__wrapped__
            if graph_role == "forward":
                self.assertIs(compiled, artifact)

            cache_key = compiled._fx_graph_cache_key
            self.assertIsNotNone(cache_key)

            @wraps(compiled)
            def replacement(*args, **kwargs):
                invocation_counts[graph_role] = invocation_counts.get(graph_role, 0) + 1
                return compiled(*args, **kwargs)

            wrapped[graph_role] = replacement
            cache_keys[graph_role] = cache_key
            return replacement

        def fn(x):
            return (x * x).sum()

        torch._dynamo.reset()
        self.addCleanup(torch._dynamo.reset)
        x = torch.randn(4, requires_grad=True)
        expected_out = fn(x.detach())
        expected_grad = 2 * x.detach()
        with (
            fresh_cache(),
            functorch_config.patch(compiled_graph_wrapper=wrapper),
            self.assertNoLogs("torch._functorch._aot_autograd.utils", level="WARNING"),
        ):
            out = torch.compile(fn, backend="inductor", fullgraph=True)(x)
            out.backward()

        self.assertEqual(out, expected_out)
        self.assertEqual(x.grad, expected_grad)
        self.assertEqual(invocation_counts, {"forward": 1, "backward": 1})
        self.assertEqual(set(wrapped), {"forward", "backward"})
        for graph_role, replacement in wrapped.items():
            self.assertIs(replacement._fx_graph_cache_key, cache_keys[graph_role])

    def test_dynamic_eager_backward_hook_exception_propagates_from_forward(
        self,
    ) -> None:
        saw_saved_symint = False

        def backward_compiler(graph, example_inputs):
            nonlocal saw_saved_symint
            saw_saved_symint = any(
                isinstance(value, torch.SymInt) for value in example_inputs
            )
            return graph.forward

        def wrapper(compiled, graph_name, *, graph_role):
            if graph_role == "backward":
                raise RuntimeError("backward wrapper failed")
            return compiled

        compiled = aot_function(
            lambda x: x.sum(dim=1),
            fw_compiler=nop,
            bw_compiler=make_boxed_compiler(backward_compiler),
            dynamic=True,
        )
        x = torch.randn(3, 4, requires_grad=True)
        with (
            functorch_config.patch(
                compiled_graph_wrapper=wrapper,
                force_non_lazy_backward_lowering=False,
            ),
            self.assertRaisesRegex(RuntimeError, "backward wrapper failed"),
        ):
            compiled(x)

        self.assertTrue(saw_saved_symint)
        self.assertIsNone(x.grad)

    def test_dynamic_eager_backward_failure_falls_back_to_lazy_once(self) -> None:
        lowering_attempts = 0
        backward_wraps = 0

        def backward_compiler(graph, example_inputs):
            nonlocal lowering_attempts
            lowering_attempts += 1
            if lowering_attempts == 1:
                raise RuntimeError("eager lowering failed")
            return graph.forward

        def wrapper(compiled, graph_name, *, graph_role):
            nonlocal backward_wraps
            if graph_role == "backward":
                backward_wraps += 1
            return compiled

        compiled = aot_function(
            lambda x: x.sum(dim=1),
            fw_compiler=nop,
            bw_compiler=make_boxed_compiler(backward_compiler),
            dynamic=True,
        )
        with functorch_config.patch(
            compiled_graph_wrapper=wrapper,
            force_non_lazy_backward_lowering=False,
        ):
            first = torch.randn(3, 4, requires_grad=True)
            with self.assertLogs(
                "torch._functorch._aot_autograd.graph_compile", level="WARNING"
            ):
                first_out = compiled(first)
            self.assertEqual(lowering_attempts, 1)
            self.assertEqual(backward_wraps, 0)

            first_out.sum().backward()
            self.assertEqual(first_out, first.sum(dim=1))
            self.assertEqual(first.grad, torch.ones_like(first))
            self.assertEqual(lowering_attempts, 2)
            self.assertEqual(backward_wraps, 1)

            second = torch.randn(3, 4, requires_grad=True)
            second_out = compiled(second)
            second_out.sum().backward()
            self.assertEqual(second_out, second.sum(dim=1))
            self.assertEqual(second.grad, torch.ones_like(second))

        self.assertEqual(lowering_attempts, 2)
        self.assertEqual(backward_wraps, 1)

    @parametrize("mode", ["inference", "eager_backward", "lazy_backward"])
    def test_nested_compilation_preserves_graph_names(self, mode) -> None:
        from torch._functorch._aot_autograd.logging_utils import get_aot_graph_name

        expected_names = []
        observed_names = []

        def compiler(graph, args):
            expected_names.append(get_aot_graph_name())
            inner = aot_function(lambda x: x.cos(), fw_compiler=nop)
            inner(torch.ones(2))
            return graph.forward

        def wrapper(compiled, graph_name, *, graph_role):
            observed_names.append(graph_name)
            return compiled

        x = torch.randn(4, requires_grad=mode != "inference")
        with functorch_config.patch(
            compiled_graph_wrapper=wrapper,
            force_non_lazy_backward_lowering=mode == "eager_backward",
        ):
            graph = make_fx(lambda x: (x.sin().sum(),))(x)
            compiled = aot_module_simplified(
                graph,
                (x,),
                fw_compiler=make_boxed_compiler(compiler),
                bw_compiler=make_boxed_compiler(compiler),
            )
            out = compiled(x)[0]
            self.assertEqual(len(expected_names), 2 if mode == "eager_backward" else 1)
            self.assertEqual(out, x.sin().sum())
            if mode != "inference":
                out.backward()
                self.assertEqual(x.grad, x.detach().cos())

        self.assertEqual(len(expected_names), 1 if mode == "inference" else 2)
        for name in expected_names:
            self.assertIn(name, observed_names)

    def test_hook_is_excluded_from_aot_config_serialization(self) -> None:
        def wrapper(compiled, graph_name, *, graph_role):
            return compiled

        with functorch_config.patch(compiled_graph_wrapper=wrapper):
            serialized = pickle.loads(functorch_config.save_config())

        self.assertNotIn("compiled_graph_wrapper", serialized)


instantiate_parametrized_tests(TestCompiledGraphWrapper)


if __name__ == "__main__":
    run_tests()
