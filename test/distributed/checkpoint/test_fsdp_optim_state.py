# Owner(s): ["oncall: distributed"]

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.nn as nn
from torch.distributed._shard.sharded_tensor.api import ShardedTensor
from torch.distributed.checkpoint.optimizer import load_sharded_optimizer_state_dict
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp.fully_sharded_data_parallel import StateDictType
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_distributed import skip_if_lt_x_gpu
from torch.testing._internal.common_utils import HardwareClassification, run_tests
from torch.testing._internal.distributed._tensor.common_dtensor import (
    _get_device_type,
    DTensorContinuousTestBase,
    NUM_DEVICES,
    with_comms,
)
from torch.testing._internal.distributed.checkpoint_utils import with_temp_dir


class FsdpOptimStateCheckpoint(DTensorContinuousTestBase):
    hw_classification = HardwareClassification.ACCELERATOR

    world_size = NUM_DEVICES

    def _create_model(self):
        # make weight tensor dim_0 as large as the world size for scaling test
        layer1_weight_dim = self.world_size
        layer2_weight_dim = self.world_size * 2
        layer3_weight_dim = self.world_size * 3

        class TestDummyModel(torch.nn.Module):
            def __init__(self, device_type) -> None:
                super().__init__()
                self.device_type = device_type
                self.net1 = nn.Sequential(nn.Linear(8, layer1_weight_dim), nn.ReLU())
                self.net2 = nn.Sequential(
                    nn.Linear(layer1_weight_dim, layer2_weight_dim), nn.ReLU()
                )
                self.net3 = nn.Sequential(
                    nn.Linear(layer2_weight_dim, layer3_weight_dim), nn.ReLU()
                )

            def forward(self, x):
                return self.net3(self.net2(self.net1(x)))

            def get_input(self):
                return torch.rand(8, 8, device=self.device_type)

        model = TestDummyModel(self.device_type).to(self.device_type)
        return model

    @classmethod
    def backend_str(cls, device):
        device_type = _get_device_type(cls.world_size)
        if device_type == "cpu":
            return "gloo"
        curr_backend = dist.get_default_backend_for_device(device_type)
        return f"cpu:gloo,{device_type}:{curr_backend}"

    @skip_if_lt_x_gpu(2)
    @with_comms
    def test_get_set_state_dict_forwards_fsdp_process_group(self, device):
        custom_pg = dist.new_group(ranks=list(range(self.world_size)))

        model = self._create_model()
        model = FSDP(model, process_group=custom_pg)
        optim = torch.optim.Adam(model.parameters(), lr=0.1)

        model(model.get_input()).sum().backward()
        optim.step()
        optim.zero_grad(set_to_none=True)

        seen = {}
        orig_save = FSDP.optim_state_dict
        orig_load = FSDP.optim_state_dict_to_load

        def wrapped_save(*args, **kwargs):
            seen["save_group"] = kwargs.get("group")
            return orig_save(*args, **kwargs)

        def wrapped_load(*args, **kwargs):
            seen["load_group"] = kwargs.get("group")
            return orig_load(*args, **kwargs)

        FSDP.optim_state_dict = staticmethod(wrapped_save)
        FSDP.optim_state_dict_to_load = staticmethod(wrapped_load)

        try:
            model_state_dict, optim_state_dict = get_state_dict(model, optim)

            model_2 = self._create_model()
            model_2 = FSDP(model_2, process_group=custom_pg)
            optim_2 = torch.optim.Adam(model_2.parameters(), lr=0.1)

            set_state_dict(
                model_2,
                optim_2,
                model_state_dict=model_state_dict,
                optim_state_dict=optim_state_dict,
            )

            self.assertIn("save_group", seen)
            self.assertIn("load_group", seen)
            self.assertIs(seen["save_group"], custom_pg)
            self.assertIs(seen["load_group"], custom_pg)
        finally:
            FSDP.optim_state_dict = staticmethod(orig_save)
            FSDP.optim_state_dict_to_load = staticmethod(orig_load)
            dist.destroy_process_group(custom_pg)

    @skip_if_lt_x_gpu(2)
    @with_comms
    @with_temp_dir
    def test_load_sharded_optimizer_state_dict(self, device) -> None:
        self.run_subtests(
            {"pass_planner": [True, False]},
            self._test_load_sharded_optimizer_state_dict,
        )

    def _test_load_sharded_optimizer_state_dict(self, pass_planner: bool) -> None:
        CHECKPOINT_DIR = self.temp_dir
        planner = dcp.DefaultLoadPlanner() if pass_planner else None

        model = self._create_model()
        model = FSDP(model)
        optim = torch.optim.Adam(model.parameters(), lr=0.1)

        # step ahead to initialize the optimizer
        model(model.get_input()).sum().backward()
        optim.step()

        FSDP.set_state_dict_type(
            model,
            StateDictType.SHARDED_STATE_DICT,
        )
        optim_osd = FSDP.optim_state_dict(model, optim)

        state_dict = {
            "model": model.state_dict(),
            "optim": optim_osd,
        }
        dcp.save(
            state_dict=state_dict,
            storage_writer=dcp.FileSystemWriter(CHECKPOINT_DIR),
        )

        # now load the model and ensure the values are the same
        model_2 = self._create_model()
        model_2 = FSDP(model_2)
        optim_2 = torch.optim.Adam(model_2.parameters(), lr=0.1)

        FSDP.set_state_dict_type(
            model_2,
            StateDictType.SHARDED_STATE_DICT,
        )
        # Adam lazily creates its state
        self.assertEqual(0, len(optim_2.state))

        state_dict = {
            "model": model_2.state_dict(),
            # cannot load the optimizer together with the model
        }
        dcp.load(
            state_dict=state_dict,
            storage_reader=dcp.FileSystemReader(CHECKPOINT_DIR),
        )
        model_2.load_state_dict(state_dict["model"])

        optim_state = load_sharded_optimizer_state_dict(
            model_state_dict=state_dict["model"],
            optimizer_key="optim",
            storage_reader=dcp.FileSystemReader(CHECKPOINT_DIR),
            planner=planner,
        )
        flattened_osd = FSDP.optim_state_dict_to_load(
            model_2, optim_2, optim_state["optim"]
        )
        optim_2.load_state_dict(flattened_osd)
        osd_after_load = FSDP.optim_state_dict(model_2, optim_2)

        # Compare optim_state_dict prior to save and after load
        before_optim_state = optim_osd["state"]
        after_optim_state = osd_after_load["state"]
        self.assertEqual(len(before_optim_state), len(after_optim_state))
        for fqn, states in before_optim_state.items():
            for state_name, state in states.items():
                state2 = after_optim_state.get(fqn).get(state_name)
                if isinstance(state, ShardedTensor):
                    self.assertTrue(isinstance(state2, ShardedTensor))
                    self.assertTrue(torch.allclose(state, state2))
                else:
                    self.assertEqual(state, state2)


instantiate_device_type_tests(
    FsdpOptimStateCheckpoint,
    globals(),
    except_for=["cpu"],
    allow_xpu=True,
)


if __name__ == "__main__":
    run_tests()
