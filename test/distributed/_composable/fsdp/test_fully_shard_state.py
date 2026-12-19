# Owner(s): ["oncall: distributed"]

import copy
from unittest import mock

import torch
import torch._dynamo.testing
import torch.nn as nn
from torch.distributed.fsdp import FSDPModule, fully_shard
from torch.distributed.fsdp._fully_shard._fsdp_common import _dynamo_disable
from torch.testing._internal.common_fsdp import FSDPTestMultiThread, MLP
from torch.testing._internal.common_utils import (
    HardwareClassification,
    run_tests,
    TestCase,
)


class TestFullyShardState(FSDPTestMultiThread):
    hw_classification = HardwareClassification.GENERIC

    @property
    def world_size(self) -> int:
        return 1

    def test_fully_shard_state(self):
        """
        Tests the ability to get the state object from a fully sharded module.
        """
        num_mlps = 3
        model = nn.Sequential(*[MLP(8) for _ in range(num_mlps)])
        for mlp in model:
            fully_shard(mlp)
        fully_shard(model)
        root_state = fully_shard.state(model)
        self.assertTrue(root_state is not None)
        all_states = [root_state] + [fully_shard.state(mlp) for mlp in model]
        # Check that each `fully_shard` call constructs a distinct state object
        self.assertEqual(len(set(all_states)), num_mlps + 1)

    def test_fully_shard_reapply(self):
        model = MLP(8)
        fully_shard(model)
        with self.assertRaisesRegex(
            AssertionError,
            "Each distinct composable distributed API can only be applied to a module once.",
        ):
            fully_shard(model)

    def test_fully_shard_cls(self):
        # Check that we only swap class for the module passed to `fully_shard`
        model = MLP(8)
        fully_shard(model)
        self.assertTrue(isinstance(model, MLP))
        self.assertTrue(isinstance(model, FSDPModule))
        self.assertEqual(model.__class__.__name__, "FSDPMLP")
        for module in model.modules():
            if module is model:
                continue
            self.assertFalse(isinstance(module, FSDPModule))

        # Check that slicing into a `Sequential` does not preserve FSDP
        model = nn.Sequential(*[MLP(8) for _ in range(3)])
        fully_shard(model)
        self.assertTrue(isinstance(model, nn.Sequential))
        self.assertTrue(isinstance(model, FSDPModule))
        self.assertEqual(model.__class__.__name__, "FSDPSequential")
        sliced_model = model[:2]
        self.assertTrue(isinstance(sliced_model, nn.Sequential))
        self.assertFalse(isinstance(sliced_model, FSDPModule))

    def test_fully_shard_unsupported_module_cls(self):
        regex = (
            r"fully\_shard does not support containers that do not implement forward"
        )
        model = nn.ModuleList([MLP(8) for _ in range(3)])
        with self.assertRaisesRegex(ValueError, regex):
            fully_shard(model)
        model = nn.ModuleDict({"1": MLP(8), "2": MLP(8)})
        with self.assertRaisesRegex(ValueError, regex):
            fully_shard(model)

    def test_fully_shard_deepcopy(self):
        model = MLP(8)
        fully_shard(model)
        with self.assertRaisesRegex(AssertionError, "FSDP does not support deepcopy"):
            copy.deepcopy(model)


class TestFSDPDynamoDisable(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_disabled_hook_built_once(self):
        hook = _dynamo_disable(lambda x: x + 1)
        with mock.patch.object(
            torch._dynamo, "disable", wraps=torch._dynamo.disable
        ) as disable:
            for _ in range(3):
                self.assertEqual(hook(torch.ones(2)), torch.full((2,), 2.0))
        self.assertEqual(disable.call_count, 1)

    def test_disabled_hook_graph_breaks(self):
        hook = _dynamo_disable(lambda x: x + 1)
        counter = torch._dynamo.testing.CompileCounter()
        fn = torch.compile(lambda x: hook(x * 2) * 3, backend=counter)
        self.assertEqual(fn(torch.ones(2)), torch.full((2,), 9.0))
        self.assertEqual(counter.frame_count, 2)


if __name__ == "__main__":
    run_tests()
