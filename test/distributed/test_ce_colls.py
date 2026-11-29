# Owner(s): ["oncall: distributed"]
import sys

import torch.distributed as dist


if not dist.is_available():
    print("Distributed not available, skipping tests", file=sys.stderr)
    sys.exit(0)

import torch
import torch.distributed._symmetric_memory as symm_mem
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_distributed import (
    MultiProcContinuousTest,
    requires_nccl_version,
    skip_if_lt_x_gpu,
    skip_if_rocm_ver_atleast_multiprocess,
)
from torch.testing._internal.common_utils import (
    HardwareClassification,
    requires_cuda_p2p_access,
    run_tests,
    serialTestFile,
)


if not dist.is_available() or not dist.is_nccl_available():
    print("c10d NCCL not available, skipping tests", file=sys.stderr)
    sys.exit(0)


# No other test runs beside those of this file: test/run_test.py runs every file with
# "distributed" in its name so.
pytestmark = serialTestFile()


# NCCL Copy Engine Collectives
# Requires NCCL 2.28+ for CE collectives
# Requires Symmetric Memory allocation and registration
@requires_nccl_version((2, 28), "Need NCCL 2.28+ for CE collectives")
@requires_cuda_p2p_access()
class NCCLCopyEngineCollectives(MultiProcContinuousTest):
    hw_classification = HardwareClassification.CUDA

    @classmethod
    def backend_str(cls, device) -> str | None:
        return "nccl"

    @classmethod
    def opts(cls) -> dist.ProcessGroupNCCL.Options | None:
        # Enable Zero-CTA policy for CE collectives
        opts = dist.ProcessGroupNCCL.Options()
        opts.config.cta_policy = dist.ProcessGroupNCCL.NCCL_CTA_POLICY_ZERO
        return opts

    @property
    def device(self) -> torch.device:
        return torch.device("cuda", self.rank)

    def _init(self):
        symm_mem.set_backend("NCCL")
        torch.cuda.set_device(self.rank)
        # Need this all_reduce to initialize NCCL communicator. Otherwise, the
        # test will hang.  TODO: investigate how NCCLSymmetricMemory can
        # initialize NCCL communicator.
        dist.all_reduce(torch.ones(1, device=self.device))
        group_name = dist.group.WORLD.group_name

        # Prepare a profiler
        prof = torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ],
            record_shapes=True,
            with_stack=True,
        )
        return group_name, prof

    @skip_if_lt_x_gpu(2)
    @skip_if_rocm_ver_atleast_multiprocess([7, 14])
    def test_ce_allgather(self, device):
        group_name, prof = self._init()
        dtype = torch.float
        numel = 1024 * 1024 * 32

        # Regular implementation
        inp_golden = torch.randn(numel, dtype=dtype, device=self.device)
        out_golden = torch.empty(
            numel * self.world_size, dtype=dtype, device=self.device
        )

        # Copy engine implementation
        inp = symm_mem.empty(numel, dtype=dtype, device=self.device).copy_(inp_golden)
        out = symm_mem.empty(numel * self.world_size, dtype=dtype, device=self.device)
        out2 = symm_mem.empty(numel * self.world_size, dtype=dtype, device=self.device)
        symm_mem.rendezvous(inp, group=group_name)
        symm_mem.rendezvous(out, group=group_name)
        symm_mem.rendezvous(out2, group=group_name)

        current_stream = torch.cuda.current_stream()
        # Create a side stream
        stream = torch.cuda.Stream()

        with prof:
            # SM
            dist.all_gather_single(out_golden, inp_golden)
            # CE + async
            work = dist.all_gather_single(out, inp, async_op=True)
            work.wait()
            # CE + side stream
            stream.wait_stream(current_stream)
            with torch.cuda.stream(stream):
                dist.all_gather_single(out2, inp)

            prof.step()

        self.assertEqual(out, out_golden)
        self.assertEqual(out2, out_golden)

        # if self.rank == 0:
        #     prof.export_chrome_trace("test_ce_allgather.json")

    @skip_if_lt_x_gpu(2)
    @skip_if_rocm_ver_atleast_multiprocess([7, 14])
    def test_ce_alltoall(self, device):
        group_name, prof = self._init()
        dtype = torch.float
        numel = 1024 * 1024 * self.world_size

        # Regular implementation
        inp_golden = torch.randn(numel, dtype=dtype, device=self.device)
        out_golden = torch.empty(numel, dtype=dtype, device=self.device)

        # Copy engine implementation
        inp = symm_mem.empty(numel, dtype=dtype, device=self.device).copy_(inp_golden)
        out = symm_mem.empty(numel, dtype=dtype, device=self.device)
        out2 = symm_mem.empty(numel, dtype=dtype, device=self.device)
        symm_mem.rendezvous(inp, group=group_name)
        symm_mem.rendezvous(out, group=group_name)
        symm_mem.rendezvous(out2, group=group_name)

        current_stream = torch.cuda.current_stream()
        # Create a side stream
        stream = torch.cuda.Stream()

        with prof:
            # SM
            dist.all_to_all_single(out_golden, inp_golden)
            # CE + async
            work = dist.all_to_all_single(out, inp, async_op=True)
            work.wait()
            # CE + side stream
            stream.wait_stream(current_stream)
            with torch.cuda.stream(stream):
                dist.all_to_all_single(out2, inp)
            prof.step()

        self.assertEqual(out, out_golden)
        self.assertEqual(out2, out_golden)


instantiate_device_type_tests(NCCLCopyEngineCollectives, globals(), only_for="cuda")

if __name__ == "__main__":
    run_tests()
