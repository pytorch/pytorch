# Owner(s): ["module: cuda"]

import sys
import unittest
import weakref
from types import SimpleNamespace

import torch
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    TestCase,
)


@instantiate_parametrized_tests
class TestCUDAGraphProgram(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_constant_program(self):
        program = torch._C._HostTraceProgram(
            [("constant", 7), ("constant", 3), ("multiply", 0, 1)], 0
        )
        self.assertEqual(program.evaluate_inputs(()), (0, (7, 3, 21)))

    def test_pointer_rebinding_does_not_retain_inputs(self):
        program = torch._C._HostTraceProgram([("pointer", 0)], 1)
        first = torch.arange(16)
        second = torch.arange(32)
        self.assertEqual(program.evaluate_inputs((first,)), (0, (first.data_ptr(),)))
        self.assertEqual(program.evaluate_inputs((second,)), (0, (second.data_ptr(),)))
        reference = weakref.ref(first)
        del first
        self.assertIsNone(reference())

    @parametrize("value", [None, False, 0, "not a tensor"])
    def test_pointer_binding_rejects_non_tensor(self, value):
        program = torch._C._HostTraceProgram([("pointer", 0)], 1)
        self.assertIsNone(program.evaluate_inputs((value,)))

    def test_parameter_subclass_leaves(self):
        class ScaleParameter(torch.nn.Parameter):
            pass

        program = torch._C._HostTraceProgram(
            [("pointer", 0), ("size", 0, 0), ("stride", 0, 1), ("storage_offset", 0)], 1
        )
        value = ScaleParameter(
            torch.arange(24, dtype=torch.float32).reshape(4, 6).t()[1:],
            requires_grad=False,
        )
        self.assertEqual(
            program.evaluate_inputs((value,)),
            (
                0,
                (
                    value.data_ptr(),
                    value.size(0),
                    value.stride(1),
                    value.storage_offset(),
                ),
            ),
        )
        value.transpose_(0, 1)
        self.assertEqual(
            program.evaluate_inputs((value,)),
            (
                0,
                (
                    value.data_ptr(),
                    value.size(0),
                    value.stride(1),
                    value.storage_offset(),
                ),
            ),
        )

    @parametrize("instance", [False, True])
    def test_pointer_binding_rejects_parameter_override(self, instance):
        class ScaleParameter(torch.nn.Parameter):
            pass

        value = ScaleParameter(torch.ones(4), requires_grad=False)
        target = value if instance else ScaleParameter
        target.size = lambda *args: (1,)
        program = torch._C._HostTraceProgram([("pointer", 0)], 1)
        self.assertIsNone(program.evaluate_inputs((value,)))


@unittest.skipIf(
    not torch.cuda.is_available()
    or sys.platform != "linux"
    or torch.version.hip is not None,
    "Linux CUDA required",
)
class TestCUDAGraphReplay(TestCase):
    hw_classification = HardwareClassification.CUDA

    def test_single_graph_with_eager_callbacks(self, device):
        value = torch.zeros(1, device=device)
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(graph):
            value.add_(1)
        graph.instantiate()

        def before(leaves, rows):
            value.fill_(leaves[0])
            return ()

        def after(leaves, rows):
            value.mul_(2)
            return ()

        native = torch._C._HostTraceVariant(
            SimpleNamespace(
                program=torch._C._HostTraceProgram(
                    (("boxed", 0), ("constant", 1), ("lt", 1, 0)), 1
                ),
                valid=2,
                base_count=0,
                graph=graph,
                launches=(),
                allocations=(),
                views=(),
                steps=((before, ((1, 0),)), 0, (after, ())),
                memory=(((), (), (), (), ()),) * 4,
                outputs=(),
                result_kind=0,
                device=torch.device(device).index,
                disagreement=RuntimeError,
                replay_hooks=(
                    torch.cuda.graphs._global_replay_start_hooks,
                    torch.cuda.graphs._global_replay_end_hooks,
                ),
                argument_pairs=(),
            )
        )
        args = [4]
        self.assertEqual(native.call_boxed(args), (3, None))
        self.assertEqual(args, [])
        self.assertEqual(value, torch.full_like(value, 10))
        args = [1]
        self.assertEqual(native.call_boxed(args), (0, None))
        self.assertEqual(args, [1])
        self.assertEqual(value, torch.full_like(value, 10))


instantiate_device_type_tests(TestCUDAGraphReplay, globals(), only_for="cuda")


if __name__ == "__main__":
    run_tests()
