# Copyright (c) Meta Platforms, Inc. and affiliates
# Owner(s): ["oncall: distributed"]

from unittest.mock import patch

import torch
from torch.distributed.tensor import distribute_tensor, DTensor
from torch.distributed.tensor.placement_types import Replicate
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import (
    HardwareClassification,
    parametrize,
    run_tests,
)
from torch.testing._internal.distributed._tensor.common_dtensor import (
    create_local_tensor_test_class,
    DTensorTestBase,
    with_comms,
)
from torch.utils._triton import has_triton_for_device


class TestDynamic(DTensorTestBase):
    hw_classification = HardwareClassification.ACCELERATOR

    @with_comms
    @parametrize("fake_tensor_cache_enabled", [False, True])
    def test_embedding(self, device, fake_tensor_cache_enabled):
        device_type = torch.device(device).type
        if not has_triton_for_device(device_type):
            self.skipTest(f"requires Triton on {device_type}")
        with patch.object(
            torch._dynamo.config, "fake_tensor_cache_enabled", fake_tensor_cache_enabled
        ):
            device_mesh = self.build_device_mesh()

            placements = (Replicate(),)

            num_embeddings = 202048
            embedding_dim = 256
            weight = distribute_tensor(
                torch.rand(
                    [num_embeddings, embedding_dim],
                    dtype=torch.float32,
                    device=device_type,
                    requires_grad=True,
                ),
                device_mesh,
                placements,  # [Replicate()],
            )

            def forward(input_batch_inputs_):
                to = weight.to(torch.float32)
                emb = torch.nn.functional.embedding(input_batch_inputs_, to)
                return emb

            arg0 = torch.randint(
                low=0,
                high=100,
                size=(2, 512),
                dtype=torch.int64,
                device=device_type,
            )
            arg0 = DTensor.from_local(arg0, device_mesh, placements)

            compiled_forward = torch.compile(forward, fullgraph=True, dynamic=True)
            _out = compiled_forward(arg0)


TestDynamicWithLocalTensor = create_local_tensor_test_class(
    TestDynamic,
    # LocalTensorMode is a non-infra dispatch mode that causes Dynamo to skip
    # frames, which is incompatible with fullgraph=True.
    skipped_tests=["test_embedding"],
)
instantiate_device_type_tests(
    TestDynamic, globals(), except_for=["cpu"], allow_xpu=True
)
instantiate_device_type_tests(
    TestDynamicWithLocalTensor,
    globals(),
    except_for=["cpu"],
    allow_xpu=True,
)


if __name__ == "__main__":
    run_tests()
