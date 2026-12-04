# Owner(s): ["oncall: distributed"]

import importlib.util
import os
import unittest
from datetime import timedelta
from unittest import mock

import torch
import torch.distributed as dist
from torch._dynamo.utils import counters
from torch._inductor.cudagraph_runtime import _Installation, reset_cudagraph_runtime
from torch.testing._internal.common_distributed import (
    MultiProcessTestCase,
    requires_nccl,
)
from torch.testing._internal.common_utils import (
    HardwareClassification,
    run_tests,
    TEST_CUDA,
)


@unittest.skipUnless(
    TEST_CUDA and torch.cuda.device_count() >= 2, "requires two CUDA GPUs"
)
@unittest.skipUnless(
    importlib.util.find_spec("cupti") is not None, "requires optional cupti-python"
)
class TestIndirectNCCL(MultiProcessTestCase):
    hw_classification = HardwareClassification.CUDA

    @property
    def world_size(self):
        return 2

    def setUp(self):
        super().setUp()
        environment = mock.patch.dict(
            os.environ,
            {
                "NCCL_WORK_ARGS_BYTES": "64",
                "NCCL_GRAPH_REGISTER": "0",
                # Exercise the work-FIFO path, including on NCCL 2.31.
                "NCCL_ALGO": "Ring",
                "NCCL_WIN_ENABLE": "0",
                "NCCL_MIN_CTAS": "1",
                "NCCL_MAX_CTAS": "1",
                "PYTORCH_ALLOC_CONF": "expandable_segments:True,graph_capture_record_stream_reuse:True",
            },
        )
        environment.start()
        self.addCleanup(environment.stop)
        os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
        os.environ.pop("PYTORCH_HIP_ALLOC_CONF", None)
        self._spawn_processes()

    @requires_nccl()
    def test_work_fifo_indirect_replay(self):
        torch.cuda.set_device(self.rank)
        dist.init_process_group(
            backend="nccl",
            init_method=f"file://{self.file_name}",
            rank=self.rank,
            world_size=self.world_size,
            timeout=timedelta(seconds=180),
        )

        def boxed(args):
            (x,) = args
            args.clear()
            result = x.clone()
            dist.all_reduce(result)
            return (result,)

        runner = _Installation(boxed, self.rank, strict=True, indirect_pointers=True)
        counters["inductor"].clear()
        try:
            inputs, outputs = [], []
            for value in range(5):
                x = torch.full(
                    (8192,),
                    self.rank + value * 10,
                    device=self.rank,
                    dtype=torch.float32,
                )
                inputs.append(x)
                outputs.append(runner([x])[0])
                if value == 0:
                    torch.cuda.synchronize()
            torch.cuda.synchronize()
            for value, output in enumerate(outputs):
                self.assertEqual(output, torch.full_like(output, value * 20 + 1))
            self.assertEqual(counters["inductor"]["cudagraph_runtime_captures"], 2)
            self.assertEqual(counters["inductor"]["cudagraph_runtime_replays"], 4)
            self.assertGreater(
                counters["inductor"]["cudagraph_runtime_indirect_pointer_fields"], 0
            )
            self.assertGreater(
                counters["inductor"]["cudagraph_runtime_indirect_device_updates"], 0
            )
        finally:
            torch.cuda.synchronize()
            reset_cudagraph_runtime()
            runner = None
            dist.destroy_process_group()


if __name__ == "__main__":
    run_tests()
