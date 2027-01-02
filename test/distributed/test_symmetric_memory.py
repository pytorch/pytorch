# Owner(s): ["module: c10d"]

import itertools
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import textwrap
import time
from collections.abc import Callable
from contextlib import contextmanager, nullcontext
from datetime import timedelta
from unittest import mock, skipIf, skipUnless

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
from torch._C import FileCheck
from torch._C._autograd import DeviceType
from torch._C._distributed_c10d import _SymmetricMemory
from torch._inductor.utils import (
    fresh_cache,
    fresh_inductor_cache,
    run_and_get_triton_code,
)
from torch._prims_common import make_contiguous_strides_for
from torch.cuda._utils import (
    _check_cuda_bindings,
    _cuda_bindings_driver as drv,
    _HAS_CUDA_BINDINGS,
)
from torch.distributed._functional_collectives import (
    all_gather_single,
    all_gather_tensor,
    reduce_scatter_single,
    reduce_scatter_tensor,
)
from torch.distributed._symmetric_memory import (
    _fused_all_gather_matmul_fallback,
    _fused_all_gather_scaled_matmul_fallback,
    _fused_flydsl,
    _fused_matmul_reduce_scatter_fallback,
    _test_mode,
    restride_A_for_fused_matmul_reduce_scatter,
    restride_A_shard_for_fused_all_gather_matmul,
)
from torch.distributed._symmetric_memory._nccl import (
    NcclCommRegistration,
    register_external_nccl_comm,
)
from torch.nn.functional import ScalingType, SwizzleType
from torch.testing._internal.common_cuda import (
    PLATFORM_SUPPORTS_ASYNC_INPUT_MM,
    PLATFORM_SUPPORTS_FP8,
    SM100OrLater,
)
from torch.testing._internal.common_device_type import (
    dtypes,
    e4m3_type,
    instantiate_device_type_tests,
)
from torch.testing._internal.common_distributed import (
    core_dumps_disabled,
    MultiProcContinuousTest,
    MultiProcessTestCase,
    PLATFORM_SUPPORTS_SYMM_MEM,
    requires_multicast_support,
    skip_if_lt_x_gpu,
    skip_if_rocm_arch_multiprocess,
    skip_if_rocm_multiprocess,
    skip_if_rocm_ver_lessthan_multiprocess,
)
from torch.testing._internal.common_quantized import (
    from_blocked_format,
    to_blocked,
    to_mxfp,
)
from torch.testing._internal.common_symmem import (
    captured_graph_kernels_and_edges,
    captured_signal_pad_order,
    gated_signal_pad_order,
    graph_path_exists,
)
from torch.testing._internal.common_utils import (
    get_cycles_per_ms,
    getRocmVersion,
    instantiate_parametrized_tests,
    isRocmArchAnyOf,
    lazy_skip_if,
    MI300_ARCH,
    MI350_ARCH,
    parametrize,
    requires_accelerator,
    requires_accelerator_p2p_access,
    requires_cuda,
    requires_cuda_python_bindings,
    run_tests,
    skipIfXpu,
    TEST_WITH_ROCM,
    TEST_XPU,
    TestCase,
    xfailIf,
)
from torch.testing._internal.distributed.fake_pg import FakeStore


test_contexts = [nullcontext, _test_mode]


def _mxfp8_quantize(t: torch.Tensor):
    """Returns (dequantized bf16, fp8 data, e8m0 scales in the swizzled 32x4x4 layout)."""
    scale, q = to_mxfp(t, format="mxfp8")
    return from_blocked_format(q, scale, blocksize=32), q, to_blocked(scale)


# Each op touches the signal pad through one guarded call site. The mixed pairs
# check that call sites in different files share one group's ordering state.
_PAD_OPS = (
    "barrier",
    "put_wait_signal",
    "one_shot_all_reduce",
    "two_shot_all_reduce",
    "reduce_scatter",
    "multimem_all_reduce",
    "multimem_one_shot_all_reduce",
    "multimem_all_gather",
)
_PAD_OP_PAIRS = [(op, op) for op in _PAD_OPS] + [
    ("barrier", "one_shot_all_reduce"),
    ("one_shot_all_reduce", "put_wait_signal"),
]


def _pad_op_launches(group: dist.ProcessGroup) -> dict[str, list[Callable[[], object]]]:
    """Launches for each signal-pad op in _PAD_OPS on ``group``, one
    zero-argument callable per guarded call."""
    rank, world_size, name = group.rank(), group.size(), group.group_name
    buf = symm_mem.empty(64 * world_size, device="cuda").zero_()
    hdl = symm_mem.rendezvous(buf, group=group)
    small = torch.zeros(64, device="cuda")
    ops = torch.ops.symm_mem
    return {
        "barrier": [lambda: hdl.barrier(channel=0)],
        "put_wait_signal": [
            lambda: hdl.put_signal((rank + 1) % world_size, channel=0),
            lambda: hdl.wait_signal((rank - 1) % world_size, channel=0),
        ],
        "one_shot_all_reduce": [lambda: ops.one_shot_all_reduce(buf, "sum", name)],
        "two_shot_all_reduce": [lambda: ops.two_shot_all_reduce_(buf, "sum", name)],
        "reduce_scatter": [lambda: ops.reduce_scatter_out(buf, name, False, small)],
        "multimem_all_reduce": [lambda: ops.multimem_all_reduce_(buf, "sum", name)],
        "multimem_one_shot_all_reduce": [
            lambda: ops.multimem_one_shot_all_reduce(buf, "sum", name)
        ],
        "multimem_all_gather": [lambda: ops.multimem_all_gather_out(small, name, buf)],
    }


@contextmanager
def _enable_multicast_for_test(test_case: TestCase, device_index: int):
    old_disable_multicast = os.environ.pop("TORCH_SYMM_MEM_DISABLE_MULTICAST", None)
    try:
        if _DEVICE_TYPE_ENUM is None or not _SymmetricMemory.has_multicast_support(
            _DEVICE_TYPE_ENUM, device_index
        ):
            test_case.skipTest("multicast support is not available")
        yield
    finally:
        if old_disable_multicast is not None:
            os.environ["TORCH_SYMM_MEM_DISABLE_MULTICAST"] = old_disable_multicast


def _lc_ag_output_shape(shape: tuple[int, ...], world_size: int) -> tuple[int, ...]:
    if len(shape) == 0:
        return (world_size,)
    return (shape[0] * world_size, *shape[1:])


# So that tests are written in device-agnostic way
device_type = (
    acc.type if (acc := torch.accelerator.current_accelerator(True)) else "cpu"
)
device_module = torch.get_device_module(device_type)
graph_cls = (
    torch.xpu.XPUGraph
    if device_type == "xpu"
    else torch.cuda.CUDAGraph
    if device_type == "cuda"
    else None
)
_DEVICE_TYPE_ENUM = getattr(DeviceType, device_type.upper(), None)


@instantiate_parametrized_tests
@requires_accelerator_p2p_access()
class SymmetricMemoryTest(MultiProcContinuousTest):
    @property
    def device(self) -> torch.device:
        return torch.device(device_type, self.local_rank)

    def _init_process(self):
        device_module.set_device(self.device)
        torch.manual_seed(42 + self.rank)

    def test_has_multicast_support(self) -> None:
        # validate that has_multicast_support() returns "false" instead of throwing
        self.assertFalse(_SymmetricMemory.has_multicast_support(DeviceType.CPU, 0))
        # NOTE: DeviceType.CUDA is implicitly tested through @requires_multicast_support

    @requires_accelerator
    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    @skip_if_lt_x_gpu(2)
    def test_is_symm_mem_tensor(self) -> None:
        # CPU tensor -> False (no allocator registered for CPU)
        t_cpu = torch.empty(1024)
        self.assertFalse(symm_mem.is_symm_mem_tensor(t_cpu))

        # Regular CUDA tensor -> False
        t_cuda = torch.empty(1024, device=device_type)
        self.assertFalse(symm_mem.is_symm_mem_tensor(t_cuda))

        # symm-mem tensor
        t_symm = symm_mem.empty(1024, device=device_type)
        self.assertTrue(symm_mem.is_symm_mem_tensor(t_symm))

    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    @skip_if_lt_x_gpu(2)
    def test_get_backend(self) -> None:
        backend = symm_mem.get_backend(torch.device(device_type))
        self.assertIsNotNone(backend)
        backend = symm_mem.get_backend(device_type)
        self.assertIsNotNone(backend)

    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    @skip_if_lt_x_gpu(2)
    @skip_if_rocm_ver_lessthan_multiprocess((10, 1))
    @parametrize("persistent", [False, True])
    @parametrize(
        "size,stride,expected_bytes",
        [
            ((2, 2), (1024, 1), 4104),
            ((2, 2), (1, 2), 16),
            ((2, 2), (0, 1), 8),
            ((), (), 4),
        ],
    )
    def test_empty_strided_p2p_storage_size(
        self, persistent, size, stride, expected_bytes
    ) -> None:
        self._init_process()
        group_name = dist.group.WORLD.group_name
        alloc_id = random.SystemRandom().getrandbits(64) if persistent else None
        tensor = _SymmetricMemory.empty_strided_p2p(
            size,
            stride,
            torch.float32,
            self.device,
            group_name=group_name,
            alloc_id=alloc_id,
        )
        self.assertEqual(tensor.size(), size)
        self.assertEqual(tensor.stride(), stride)
        self.assertEqual(tensor.untyped_storage().nbytes(), expected_bytes)
        handle = _SymmetricMemory.rendezvous(tensor)
        self.assertEqual(handle.buffer_size, expected_bytes)

    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    @skip_if_lt_x_gpu(2)
    @parametrize("persistent", [False, True])
    @parametrize("size", [-1, -(2**63)])
    def test_empty_strided_p2p_negative_size(self, persistent, size) -> None:
        self._init_process()
        alloc_id = random.SystemRandom().getrandbits(64) if persistent else None
        with self.assertRaisesRegex(RuntimeError, "negative dimension"):
            _SymmetricMemory.empty_strided_p2p(
                (size,),
                (0,),
                torch.float32,
                self.device,
                group_name=dist.group.WORLD.group_name,
                alloc_id=alloc_id,
            )

    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    @skip_if_lt_x_gpu(2)
    @parametrize("stride", [(2048, 1), (2, 1)])
    def test_empty_strided_p2p_persistent_storage_size(self, stride) -> None:
        self._init_process()
        group_name = dist.group.WORLD.group_name
        alloc_id = random.SystemRandom().getrandbits(64)
        tensor = _SymmetricMemory.empty_strided_p2p(
            (2, 2),
            (1024, 1),
            torch.float32,
            self.device,
            group_name=group_name,
            alloc_id=alloc_id,
        )
        data_ptr = tensor.data_ptr()
        del tensor

        tensor = _SymmetricMemory.empty_strided_p2p(
            (2, 2),
            (1, 1024),
            torch.float32,
            self.device,
            group_name=group_name,
            alloc_id=alloc_id,
        )
        self.assertEqual(tensor.data_ptr(), data_ptr)
        self.assertEqual(tensor.stride(), (1, 1024))
        del tensor

        with self.assertRaisesRegex(RuntimeError, "requested allocation size"):
            _SymmetricMemory.empty_strided_p2p(
                (2, 2),
                stride,
                torch.float32,
                self.device,
                group_name=group_name,
                alloc_id=alloc_id,
            )

    @skip_if_rocm_multiprocess
    @skipIf(device_type != "cuda", "NVLink DMA connectivity detection is CUDA-specific")
    @skip_if_lt_x_gpu(2)
    def test_cuda_nvlink_connectivity_detection(self) -> None:
        from torch._C._distributed_c10d import _detect_dma_connectivity

        connectivity = _detect_dma_connectivity(DeviceType.CUDA, "nvlink")
        self.assertEqual(connectivity.device_type, DeviceType.CUDA)
        self.assertEqual(connectivity.connection_type, "nvlink")
        self.assertEqual(len(connectivity.matrix), device_module.device_count())
        for row in connectivity.matrix:
            self.assertEqual(len(row), device_module.device_count())

    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    @skip_if_lt_x_gpu(2)
    def test_get_signal_pad_size(self) -> None:
        # Test that get_signal_pad_size returns a positive integer
        signal_pad_size = symm_mem.get_signal_pad_size()
        self.assertIsInstance(signal_pad_size, int)
        self.assertGreater(signal_pad_size, 0)

        # Test that the C++ API returns the same value
        cpp_signal_pad_size = _SymmetricMemory.signal_pad_size
        self.assertEqual(signal_pad_size, cpp_signal_pad_size)

    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    @skip_if_lt_x_gpu(2)
    def test_set_signal_pad_size(self) -> None:
        # Save the original signal pad size
        original_size = symm_mem.get_signal_pad_size()

        # Test setting a new signal pad size
        new_size = 1024 * 1024  # 1MB
        symm_mem.set_signal_pad_size(new_size)
        self.assertEqual(symm_mem.get_signal_pad_size(), new_size)

        # Test that the C++ API reflects the change
        self.assertEqual(_SymmetricMemory.signal_pad_size, new_size)

        # Restore original size for other tests
        symm_mem.set_signal_pad_size(original_size)
        self.assertEqual(symm_mem.get_signal_pad_size(), original_size)

    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    @skip_if_lt_x_gpu(2)
    def test_set_signal_pad_size_with_allocation(self) -> None:
        """Test that custom signal pad size is actually used in allocations."""
        self._init_process()

        # Save the original signal pad size
        original_size = symm_mem.get_signal_pad_size()

        # Test with a custom signal pad size (2x the default)
        custom_size = original_size * 2
        symm_mem.set_signal_pad_size(custom_size)

        # Allocate symmetric memory and verify the signal pad size
        t = symm_mem.empty(64, device=device_type)
        symm_mem_hdl = symm_mem.rendezvous(t, group=dist.group.WORLD)

        # Verify the allocated symmetric memory uses the custom signal pad size
        self.assertEqual(symm_mem_hdl.signal_pad_size, custom_size)

        # Test that signal pad operations work with the custom size
        signal_pad = symm_mem_hdl.get_signal_pad(self.rank)
        expected_numel = custom_size // 4  # uint32_t
        self.assertEqual(signal_pad.numel(), expected_numel)

        # Verify we can use the full custom signal pad
        signal_pad.fill_(0)
        signal_pad[0] = 42
        self.assertEqual(signal_pad[0].item(), 42)

        # Restore original settings
        symm_mem.set_signal_pad_size(original_size)

    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    @skip_if_lt_x_gpu(2)
    def test_handle_group_name(self) -> None:
        """A handle reports the group it was rendezvoused on."""
        self._init_process()
        group = dist.new_group(list(range(self.world_size)))
        t = symm_mem.empty(64, device=self.device)
        world = symm_mem.rendezvous(t, group=dist.group.WORLD)
        other = symm_mem.rendezvous(t, group=group)
        self.assertEqual(world.group_name, dist.group.WORLD.group_name)
        self.assertEqual(other.group_name, group.group_name)

    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    def test_large_alloc(self) -> None:
        t = symm_mem.empty(2 * 1024**3, dtype=torch.uint8, device=device_type)
        self.assertEqual(t.numel() * t.element_size(), 2 * 1024**3)

    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    @skip_if_lt_x_gpu(2)
    def test_alloc_rendezvous_on_current_stream(self) -> None:
        # Regression test for https://github.com/pytorch/pytorch/issues/181086:
        # the memset issued by empty() and the memcpys issued by the first
        # rendezvous() must follow the caller's current stream instead of
        # implicitly using the default stream.
        self._init_process()

        # Only the CUDA backend is fixed; NCCL/NVSHMEM still issue these ops
        # synchronously on the default stream.
        if symm_mem.get_backend(self.device) != "CUDA":
            self.skipTest("test applies to the CUDA symm mem backend")

        stream = device_module.Stream()
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CUDA]
        ) as prof:
            with device_module.stream(stream):
                t = symm_mem.empty(1024, device=device_type)
                symm_mem_hdl = symm_mem.rendezvous(t, group=dist.group.WORLD)
                symm_mem_hdl.barrier()
            device_module.synchronize()

        with tempfile.TemporaryDirectory() as tmpdir:
            trace_path = os.path.join(tmpdir, "trace.json")
            prof.export_chrome_trace(trace_path)
            with open(trace_path) as f:
                events = json.load(f)["traceEvents"]

        # Only GPU-track events carry args.stream. The barrier kernel launched
        # on the current stream even before the fix, so its trace stream id
        # identifies the user stream.
        barrier_events = [
            ev
            for ev in events
            if "barrier" in ev.get("name", "") and "stream" in ev.get("args", {})
        ]
        self.assertGreater(len(barrier_events), 0)
        user_stream = barrier_events[0]["args"]["stream"]
        # Restrict to the alloc/rendezvous window (everything before the
        # barrier) so unrelated copies elsewhere in the profile cannot affect
        # the result.
        barrier_ts = min(ev["ts"] for ev in barrier_events)
        mem_events = [
            ev
            for ev in events
            if ev.get("name", "").startswith(("Memset", "Memcpy"))
            and "stream" in ev.get("args", {})
            and ev["ts"] < barrier_ts
        ]
        # On ROCm the fills and pointer-array uploads reach the device as blit
        # kernels; kineto reports those as gpu_memset/gpu_memcpy events with
        # the stream of the API call, so the check applies on both platforms.
        self.assertGreater(len(mem_events), 0)
        for ev in mem_events:
            self.assertEqual(ev["args"]["stream"], user_stream, ev["name"])

    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    @skip_if_lt_x_gpu(2)
    @skip_if_rocm_ver_lessthan_multiprocess((10, 1))
    def test_get_signal_pad(self) -> None:
        self._init_process()

        t = symm_mem.empty(1, device=device_type)
        symm_mem_hdl = symm_mem.rendezvous(t, group=dist.group.WORLD)
        peer_rank = (self.rank + 1) % self.world_size

        signal_pad = symm_mem_hdl.get_signal_pad(self.rank)
        self.assertEqual(
            signal_pad.data_ptr(), symm_mem_hdl.signal_pad_ptrs[symm_mem_hdl.rank]
        )

        signal_pad = symm_mem_hdl.get_signal_pad(peer_rank)
        self.assertEqual(signal_pad.dtype, torch.uint32)
        self.assertEqual(signal_pad.numel(), symm_mem_hdl.signal_pad_size // 4)

        # Only specify sizes
        signal_pad = symm_mem_hdl.get_signal_pad(peer_rank, (8, 8))
        self.assertEqual(signal_pad.dtype, torch.uint32)
        self.assertEqual(signal_pad.numel(), 64)

        # Only specify dtype
        signal_pad = symm_mem_hdl.get_signal_pad(peer_rank, dtype=torch.uint64)
        self.assertEqual(signal_pad.dtype, torch.uint64)
        self.assertEqual(signal_pad.numel(), symm_mem_hdl.signal_pad_size // 8)

        # Specify both sizes and dtype
        signal_pad = symm_mem_hdl.get_signal_pad(peer_rank, (8, 8), dtype=torch.uint64)
        self.assertEqual(signal_pad.dtype, torch.uint64)
        self.assertEqual(signal_pad.numel(), 64)

        # Sanity check that writes to buffer doesn't corrupt signal_pad
        t = symm_mem.empty(1, device=device_type)
        symm_mem_hdl = symm_mem.rendezvous(t, group=dist.group.WORLD)
        signal_pad = symm_mem_hdl.get_signal_pad(self.rank)
        signal_pad.fill_(42)
        t.fill_(0)
        self.assertTrue(signal_pad.eq(42).all())

    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    @requires_accelerator
    @skip_if_lt_x_gpu(2)
    @skip_if_rocm_ver_lessthan_multiprocess((10, 1))
    def test_signal_pad_slot_layout(self) -> None:
        """put_signal() sets the word world_size * channel + src of the
        destination's pad. Kernels outside PyTorch, such as kraken's
        symm_mem_barrier, index the pad this way, so the layout must not move.
        """
        self._init_process()
        if symm_mem.get_backend(self.device) != "CUDA":
            self.skipTest("test applies to the CUDA symm mem backend")
        t = symm_mem.empty(64, device=self.device)
        hdl = symm_mem.rendezvous(t, group=dist.group.WORLD)
        channel = 3
        src = (self.rank - 1) % self.world_size
        hdl.put_signal(dst_rank=(self.rank + 1) % self.world_size, channel=channel)
        torch.cuda.synchronize()
        dist.barrier()
        pad = hdl.get_signal_pad(self.rank).view(torch.int32)
        set_words = pad.nonzero().flatten().tolist()
        hdl.wait_signal(src_rank=src, channel=channel)
        torch.cuda.synchronize()

        gathered = [None] * self.world_size
        dist.all_gather_object(gathered, set_words)
        expected = [
            [self.world_size * channel + (r - 1) % self.world_size]
            for r in range(self.world_size)
        ]
        self.assertEqual(gathered, expected)

    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    @requires_accelerator
    def test_allow_overlapping_devices(self) -> None:
        os.environ["TORCH_SYMM_MEM_ALLOW_OVERLAPPING_DEVICES"] = "1"
        t = symm_mem.empty(64, device=f"{device_type}:0")
        symm_mem_hdl = symm_mem.rendezvous(t, group=dist.group.WORLD)

        self.assertEqual(symm_mem_hdl.rank, self.rank)
        self.assertEqual(symm_mem_hdl.world_size, self.world_size)

        for rank in range(self.world_size):
            buf = symm_mem_hdl.get_buffer(rank, (64,), torch.float32)
            if rank == self.rank:
                self.assertEqual(buf.data_ptr(), t.data_ptr())
            else:
                self.assertEqual(buf.device, t.device)

        os.environ["TORCH_SYMM_MEM_ALLOW_OVERLAPPING_DEVICES"] = "0"

    @skipIfXpu(
        msg="XCCL flight recorder does not record collectives: https://github.com/intel/torch-xpu-ops/issues/5381"
    )
    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    @skip_if_lt_x_gpu(2)
    @skip_if_rocm_ver_lessthan_multiprocess((10, 1))
    def test_rendezvous_via_pg_allgather(self) -> None:
        import pickle

        self._init_process()

        pg = dist.group.WORLD
        pg.use_pg_for_symm_mem_rendezvous = True
        # A natively recording backend ("nccl") writes into the CUDAEvent
        # recorder that _dump_nccl_trace reads; a hooked one ("nccl2") gets its
        # own c10::Event instance keyed by backend name. Both name their entries
        # after the backend, so read whichever instance this group records into.
        backend_name = pg._get_backend(torch.device(self.device)).name()
        records_natively = backend_name == "nccl"
        try:
            if records_natively:
                torch._C._distributed_c10d._reset_fr_recording_nccl()
            else:
                torch._C._distributed_c10d._reset_fr_trace(backend=backend_name)

            t = symm_mem.empty(64, dtype=torch.float32, device=self.device).fill_(
                self.rank
            )
            symm_mem_hdl = symm_mem.rendezvous(t, group=pg)

            self.assertEqual(symm_mem_hdl.rank, self.rank)
            self.assertEqual(symm_mem_hdl.world_size, self.world_size)

            trace = (
                torch._C._distributed_c10d._dump_nccl_trace()
                if records_natively
                else torch._C._distributed_c10d._dump_fr_trace(backend=backend_name)
            )
            entries = pickle.loads(trace)["entries"]
            ag_name = f"{backend_name}:_all_gather_base"
            ag_entries = [e for e in entries if e["profiling_name"] == ag_name]
            bc_name = f"{backend_name}:broadcast"
            bc_entries = [e for e in entries if e["profiling_name"] == bc_name]
            has_mc = symm_mem_hdl.multicast_ptr != 0
            # Exchanges routed through the PG: the RendezvousRequest allgather
            # (always), the handle exchange allgather (NVLink-fabric hardware
            # only; elsewhere handles go through ipc_channel), and, when
            # multicast is set up, pre-bind and final success-flag allgathers
            # plus a multicast handle broadcast (fabric only).
            lo, hi = (3, 4) if has_mc else (1, 2)
            self.assertTrue(
                lo <= len(ag_entries) <= hi,
                f"expected {lo} to {hi} {ag_name} from rendezvous "
                f"(multicast={has_mc}), got {len(ag_entries)}: "
                f"{[e['profiling_name'] for e in entries]}",
            )
            self.assertLessEqual(len(bc_entries), 1)
            if bc_entries:
                self.assertTrue(has_mc)

            symm_mem_hdl.barrier()
            for peer in range(self.world_size):
                buf = symm_mem_hdl.get_buffer(peer, (64,), torch.float32)
                self.assertTrue(buf.eq(peer).all())
            symm_mem_hdl.barrier()
        finally:
            pg.use_pg_for_symm_mem_rendezvous = False

    @skipIf(device_type != "cuda", "ncclx stub backend is CUDA-specific")
    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    @skip_if_lt_x_gpu(2)
    @skip_if_rocm_ver_lessthan_multiprocess((10, 1))
    def test_rendezvous_custom_backend(self) -> None:
        # Simulate the ncclx multi-backend setup.  NCCLXStub wraps NCCL
        # (CUDA-only, like ncclx) and registers via extended_api=True.
        # When new_group() is called with "cpu:gloo,cuda:ncclx_stub",
        # _new_process_group_helper can leave the wrapper ProcessGroup's
        # backendType_ as UNDEFINED.  This used to crash
        # getUsePgForSymmMemRendezvous() because getDefaultBackend() fails
        # for UNDEFINED.  The fix looks up the CUDA backend directly, so
        # PG-based rendezvous works even with UNDEFINED default backend.
        self._init_process()

        import pickle

        from torch._C._distributed_c10d import _DistributedBackendOptions, NCCLXStub

        def create_ncclx_stub(dist_opts: _DistributedBackendOptions, pg_options=None):
            if pg_options is None:
                pg_options = dist.ProcessGroupNCCL.Options()
            backend = NCCLXStub(
                dist_opts.store,
                dist_opts.group_rank,
                dist_opts.group_size,
                pg_options,
            )
            backend.setUsePgForSymmMemRendezvous(True)
            return backend

        dist.Backend.register_backend(
            "ncclx_stub", create_ncclx_stub, extended_api=True, devices=["cuda"]
        )

        pg = dist.new_group(
            list(range(self.world_size)), backend="cpu:gloo,cuda:ncclx_stub"
        )

        # NCCLXStub is not a natively recording backend, so the FlightRecorder
        # hook records its ops in a recorder keyed by its backend name.
        torch._C._distributed_c10d._reset_fr_trace(backend="ncclx_stub")

        t = symm_mem.empty(64, dtype=torch.float32, device=self.device).fill_(self.rank)
        symm_mem_hdl = symm_mem.rendezvous(t, group=pg)

        self.assertEqual(symm_mem_hdl.rank, self.rank)
        self.assertEqual(symm_mem_hdl.world_size, self.world_size)

        trace = torch._C._distributed_c10d._dump_fr_trace(backend="ncclx_stub")
        entries = pickle.loads(trace)["entries"]
        ag_name = "ncclx_stub:_all_gather_base"
        ag_entries = [e for e in entries if e["profiling_name"] == ag_name]
        self.assertGreaterEqual(
            len(ag_entries),
            1,
            lambda msg: (
                f"{msg}\nexpected {ag_name} from PG rendezvous, "
                f"got: {[e['profiling_name'] for e in entries]}"
            ),
        )

        symm_mem_hdl.barrier()
        for peer in range(self.world_size):
            buf = symm_mem_hdl.get_buffer(peer, (64,), torch.float32)
            self.assertTrue(buf.eq(peer).all())
        symm_mem_hdl.barrier()

    @skipIfXpu(
        msg="ProcessGroupXCCL.Options has no use_pg_for_symm_mem_rendezvous: https://github.com/intel/torch-xpu-ops/issues/5404"
    )
    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    @skip_if_lt_x_gpu(2)
    @skip_if_rocm_ver_lessthan_multiprocess((10, 1))
    def test_pg_rendezvous_abort_after(self) -> None:
        self._init_process()

        opts = dist.ProcessGroupNCCL.Options()
        opts.use_pg_for_symm_mem_rendezvous = True
        pg = dist.new_group(list(range(self.world_size)), pg_options=opts)

        t = symm_mem.empty(64, dtype=torch.float32, device=self.device).fill_(self.rank)
        symm_mem_hdl = symm_mem.rendezvous(t, group=pg)

        symm_mem_hdl.barrier()
        for peer in range(self.world_size):
            buf = symm_mem_hdl.get_buffer(peer, (64,), torch.float32)
            self.assertTrue(buf.eq(peer).all())
        symm_mem_hdl.barrier()

        pg.abort()

        for peer in range(self.world_size):
            buf = symm_mem_hdl.get_buffer(peer, (64,), torch.float32)
            self.assertTrue(buf.eq(peer).all())

    @skipIfXpu(
        msg="symm_mem::_low_contention_all_gather is not implemented for XPU: https://github.com/intel/torch-xpu-ops/issues/5404"
    )
    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    @skip_if_lt_x_gpu(2)
    @skip_if_rocm_ver_lessthan_multiprocess((10, 1))
    @parametrize("symm_mem_input", [True, False])
    def test_low_contention_all_gather(self, symm_mem_input: bool) -> None:
        self._init_process()

        if symm_mem_input:
            t = _SymmetricMemory.empty_strided_p2p(
                size=(64, 64),
                stride=(64, 1),
                dtype=torch.float32,
                device=self.device,
                group_name="0",
            ).fill_(self.rank)
        else:
            t = torch.full((64, 64), self.rank, dtype=torch.float32, device=self.device)

        res = torch.ops.symm_mem._low_contention_all_gather(t, "0")
        res = torch.ops._c10d_functional.wait_tensor(res)
        self.assertEqual(res.shape, (64 * self.world_size, 64))

        chunks = res.chunk(self.world_size)
        for r in range(self.world_size):
            self.assertTrue(chunks[r].eq(r).all())

    def _run_lc_ag_ce_multicast_correctness(
        self, symm_mem_input: bool, shape: tuple[int, ...]
    ) -> None:
        self._init_process()

        with _enable_multicast_for_test(self, self.device.index):
            if symm_mem_input:
                t = _SymmetricMemory.empty_strided_p2p(
                    size=shape,
                    stride=make_contiguous_strides_for(shape),
                    dtype=torch.float32,
                    device=self.device,
                    group_name="0",
                ).fill_(self.rank)
            else:
                t = torch.full(
                    shape, self.rank, dtype=torch.float32, device=self.device
                )

            res = torch.ops.symm_mem._low_contention_all_gather_ce_multicast(t, "0")
            self.assertEqual(res.shape, _lc_ag_output_shape(shape, self.world_size))

            chunks = res.chunk(self.world_size)
            for r in range(self.world_size):
                self.assertTrue(
                    chunks[r].eq(r).all(),
                    f"rank {self.rank} chunk {r} value {chunks[r].flatten()[0].item()}",
                )

    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    @skip_if_lt_x_gpu(2)
    @requires_multicast_support()
    @parametrize("shape", [(), (64, 64)])
    @parametrize("symm_mem_input", [True, False])
    def test_low_contention_all_gather_ce_multicast(
        self, symm_mem_input: bool, shape: tuple[int, ...]
    ) -> None:
        self._run_lc_ag_ce_multicast_correctness(symm_mem_input, shape)

    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    @skip_if_lt_x_gpu(2)
    @requires_multicast_support()
    @parametrize("shape", [(), (64, 64)])
    def test_low_contention_all_gather_ce_multicast_out(
        self, shape: tuple[int, ...]
    ) -> None:
        self._init_process()

        with _enable_multicast_for_test(self, self.device.index):
            t = torch.full(shape, self.rank, dtype=torch.float32, device=self.device)
            out_shape = _lc_ag_output_shape(shape, self.world_size)
            out = _SymmetricMemory.empty_strided_p2p(
                size=out_shape,
                stride=make_contiguous_strides_for(out_shape),
                dtype=torch.float32,
                device=self.device,
                group_name="0",
            )

            res = torch.ops.symm_mem._low_contention_all_gather_ce_multicast_out(
                t, "0", out
            )
            self.assertEqual(res.data_ptr(), out.data_ptr())
            self.assertEqual(res.shape, out_shape)

            chunks = res.chunk(self.world_size)
            for r in range(self.world_size):
                self.assertTrue(
                    chunks[r].eq(r).all(),
                    f"rank {self.rank} chunk {r} value {chunks[r].flatten()[0].item()}",
                )

            meta_t = torch.empty(shape, dtype=torch.float32, device="meta")
            meta_out = torch.empty(out_shape, dtype=torch.float32, device="meta")
            meta_res = torch.ops.symm_mem._low_contention_all_gather_ce_multicast_out(
                meta_t, "0", meta_out
            )
            self.assertEqual(meta_res.shape, out_shape)
            self.assertEqual(meta_res.dtype, meta_out.dtype)
            self.assertEqual(meta_res.device, meta_out.device)

            bad_out_shape = (out_shape[0] + 1, *out_shape[1:])
            bad_meta_out = torch.empty(
                bad_out_shape, dtype=torch.float32, device="meta"
            )
            with self.assertRaisesRegex(RuntimeError, "expected out shape"):
                torch.ops.symm_mem._low_contention_all_gather_ce_multicast_out(
                    meta_t, "0", bad_meta_out
                )

    @skipIfXpu(
        msg="symm_mem::_low_contention_reduce_scatter is not implemented for XPU: https://github.com/intel/torch-xpu-ops/issues/5404"
    )
    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    @skip_if_lt_x_gpu(2)
    @skip_if_rocm_ver_lessthan_multiprocess((10, 1))
    @parametrize("reduce_op", ["sum", "avg"])
    @parametrize("symm_mem_input", [True, False])
    def test_low_contention_reduce_scatter(
        self, reduce_op: str, symm_mem_input: bool
    ) -> None:
        self._init_process()

        if symm_mem_input:
            t = _SymmetricMemory.empty_strided_p2p(
                size=(64, 64),
                stride=(64, 1),
                dtype=torch.float32,
                device=self.device,
                group_name="0",
            )
        else:
            t = torch.empty((64, 64), dtype=torch.float32, device=self.device)

        chunks = t.chunk(self.world_size)
        for r in range(self.world_size):
            chunks[r].fill_(r)

        res = torch.ops.symm_mem._low_contention_reduce_scatter(t, reduce_op, "0")
        res = torch.ops._c10d_functional.wait_tensor(res)
        self.assertEqual(res.shape, (64 // self.world_size, 64))

        if reduce_op == "sum":
            expect = self.rank * self.world_size
        elif reduce_op == "avg":
            expect = self.rank
        else:
            raise AssertionError(f"Unexpected reduce_op: {reduce_op}")
        self.assertTrue(res.eq(expect).all())

    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    # Hangs at 4 ranks on gfx950 CI distributed runners (file timeout / SIGINT,
    # no JUnit row). Same P2P/symm_mem family as the AsyncTPTest MI350 skip;
    # not a min-gpus filter bug. Skipped until the runner P2P path is fixed.
    @skip_if_rocm_arch_multiprocess(MI350_ARCH)
    @skip_if_lt_x_gpu(4)
    def test_subgroup(self) -> None:
        self._init_process()

        ranks = list(range(self.world_size))
        subgroup_0 = dist.new_group(ranks[: len(ranks) // 2])
        subgroup_1 = dist.new_group(ranks[len(ranks) // 2 :])

        world = dist.group.WORLD
        subgroup = subgroup_0 if world.rank() < world.size() // 2 else subgroup_1

        t = symm_mem.empty(64, device=device_type)
        symm_mem_world = symm_mem.rendezvous(t, group=world)
        symm_mem_subgroup = symm_mem.rendezvous(t, group=subgroup)

        self.assertEqual(symm_mem_world.world_size, world.size())
        self.assertEqual(symm_mem_world.rank, world.rank())
        self.assertEqual(symm_mem_subgroup.world_size, world.size() // 2)
        self.assertEqual(symm_mem_subgroup.rank, world.rank() % subgroup.size())

        t.fill_(world.rank())
        symm_mem_world.barrier()

        # Observe a peer buffer via the world group
        peer_rank = (world.rank() + 1) % world.size()
        buf = symm_mem_world.get_buffer(peer_rank, (64,), torch.float32)
        self.assertTrue(buf.eq(peer_rank).all())

        # Observe a peer buffer via the subgroup
        peer_rank = (subgroup.rank() + 1) % subgroup.size()
        buf = symm_mem_subgroup.get_buffer(peer_rank, (64,), torch.float32)
        if world.rank() < world.size() // 2:
            self.assertTrue(buf.eq(peer_rank).all())
        else:
            self.assertTrue(buf.eq(peer_rank + world.size() // 2).all())

    @skipIfXpu(
        msg="XPU symm mem rendezvous uses a process-global store sequence id, so ranks desync: https://github.com/intel/torch-xpu-ops/issues/5404"
    )
    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    @skip_if_lt_x_gpu(3)
    def test_rendezvous_after_strict_subgroup(self) -> None:
        """Rendezvous on a subgroup that leaves a rank out, then on the world.

        test_subgroup above partitions the world, so every rank rendezvouses
        exactly one subgroup and any per-process sequencing stays in step. Here
        the last rank sits out, which is what exposes a store key that depends
        on how many rendezvous a process happens to have performed rather than
        on the group being rendezvoused. That needs a subgroup of at least two
        ranks: on a 2-GPU world, "every rank but the last" is a single rank,
        which rendezvous() never actually calls into a store for.
        """
        self._init_process()

        world = dist.group.WORLD
        world.use_pg_for_symm_mem_rendezvous = False
        subgroup = dist.new_group(list(range(world.size() - 1)))

        t0 = symm_mem.empty(64, device=device_type)
        if world.rank() < world.size() - 1:
            subgroup.use_pg_for_symm_mem_rendezvous = False
            symm_mem.rendezvous(t0, group=subgroup)

        t1 = symm_mem.empty(64, device=device_type)
        hdl = symm_mem.rendezvous(t1, group=world)
        self.assertEqual(hdl.world_size, world.size())
        self.assertEqual(hdl.rank, world.rank())

        t1.fill_(world.rank())
        hdl.barrier()
        peer_rank = (world.rank() + 1) % world.size()
        buf = hdl.get_buffer(peer_rank, (64,), torch.float32)
        self.assertTrue(buf.eq(peer_rank).all())

    @skipIfXpu(
        msg="XPU symm mem rendezvous uses a process-global store sequence id, so ranks desync: https://github.com/intel/torch-xpu-ops/issues/5404"
    )
    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    @skip_if_lt_x_gpu(3)
    def test_rendezvous_on_overlapping_subgroups(self) -> None:
        """Two subgroups sharing a rank, neither containing every rank.

        The rank in both rendezvouses twice while its peer in the second
        subgroup has rendezvoused once, so any sequencing shared between the
        two groups leaves them reading different keys.
        """
        self._init_process()

        ranks = list(range(self.world_size))
        group_a = dist.new_group(ranks[0:2])
        group_b = dist.new_group(ranks[1:3])
        rank = dist.group.WORLD.rank()

        t_a = symm_mem.empty(64, device=device_type)
        if rank in ranks[0:2]:
            group_a.use_pg_for_symm_mem_rendezvous = False
            symm_mem.rendezvous(t_a, group=group_a)

        t_b = symm_mem.empty(64, device=device_type)
        if rank in ranks[1:3]:
            group_b.use_pg_for_symm_mem_rendezvous = False
            t_b.fill_(rank)
            hdl = symm_mem.rendezvous(t_b, group=group_b)
            hdl.barrier()
            peer = (hdl.rank + 1) % hdl.world_size
            buf = hdl.get_buffer(peer, (64,), torch.float32)
            self.assertTrue(buf.eq(ranks[1:3][peer]).all())

    @skipIfXpu(
        msg="symm_mem.get hangs on XPU: https://github.com/intel/torch-xpu-ops/issues/5404"
    )
    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    @skip_if_lt_x_gpu(2)
    def test_get(self) -> None:
        self._init_process()
        group_name = dist.group.WORLD.group_name

        dtype = torch.float
        numel = 1024

        # Full-buffer get from a peer's allocation.
        src = symm_mem.empty(numel, dtype=dtype, device=self.device).fill_(self.rank)
        hdl = symm_mem.rendezvous(src, group=group_name)
        dist.barrier()

        if self.rank == 0:
            dst = torch.empty_like(src)
            symm_mem.get(dst, hdl, peer=1)
            torch.testing.assert_close(dst, torch.ones_like(dst))

        dist.barrier()

        # Offset get: copy a sub-region of the peer's allocation.
        src_base = symm_mem.empty(2 * numel, dtype=dtype, device=self.device)
        src_base.copy_(
            torch.arange(2 * numel, dtype=dtype, device=self.device)
            + self.rank * 2 * numel
        )
        hdl = symm_mem.rendezvous(src_base, group=group_name)
        dist.barrier()

        if self.rank == 0:
            offset = numel // 2
            dst = torch.empty(numel, dtype=dtype, device=self.device)
            symm_mem.get(dst, hdl, peer=1, offset=offset)
            expected = (
                torch.arange(offset, offset + numel, dtype=dtype, device=self.device)
                + 2 * numel
            )
            torch.testing.assert_close(dst, expected)

            # Filling a sub-region: pass a view; the rest of dst is untouched.
            larger_dst = torch.full((numel + 1,), -1, dtype=dtype, device=self.device)
            symm_mem.get(larger_dst[:numel], hdl, peer=1, offset=offset)
            self.assertEqual(larger_dst[:numel], expected)
            self.assertEqual(larger_dst[numel], -1)

            noncontig_dst = torch.empty(2 * numel, dtype=dtype, device=self.device)[::2]
            with self.assertRaisesRegex(ValueError, "contiguous"):
                symm_mem.get(noncontig_dst, hdl, peer=1)

            with self.assertRaisesRegex(ValueError, "non-negative"):
                symm_mem.get(
                    torch.empty(numel, dtype=dtype, device=self.device),
                    hdl,
                    peer=1,
                    offset=-1,
                )

            with self.assertRaisesRegex(ValueError, "exceeds"):
                symm_mem.get(
                    torch.empty(1, dtype=dtype, device=self.device),
                    hdl,
                    peer=1,
                    offset=hdl.buffer_size // dst.element_size(),
                )

            with self.assertRaisesRegex(ValueError, "invalid peer"):
                symm_mem.get(
                    torch.empty(numel, dtype=dtype, device=self.device),
                    hdl,
                    peer=hdl.world_size,
                )

        dist.barrier()

    @skipIfXpu(
        msg="XPU symm mem aborts (SIGABRT) instead of raising: https://github.com/intel/torch-xpu-ops/issues/5404"
    )
    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    @skip_if_lt_x_gpu(2)
    @skip_if_rocm_ver_lessthan_multiprocess((10, 1))
    def test_dispatcher_torchbind_symmetric_memory(self) -> None:
        self._init_process()
        group_name = dist.group.WORLD.group_name

        dtype = torch.float
        numel = 1024
        t = symm_mem.empty(numel, dtype=dtype, device=self.device)

        # Exercise dispatcher schema that returns a TorchBind
        # SymmetricMemory object (__torch__.torch.classes.c10d.SymmetricMemory).
        sm = torch.ops.symm_mem._rendezvous(t, group_name)
        # Exercise dispatcher schema that accepts a TorchBind
        # SymmetricMemory object (__torch__.torch.classes.c10d.SymmetricMemory).
        torch.ops.symm_mem._barrier(sm)

    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    @skip_if_lt_x_gpu(2)
    @skip_if_rocm_ver_lessthan_multiprocess((10, 1))
    def test_cuda_multimem_barrier_kernel(self) -> None:
        self._init_process()

        if symm_mem.get_backend(self.device) != "CUDA":
            self.skipTest("test applies to the CUDA symm mem backend")

        group_name = dist.group.WORLD.group_name
        with _enable_multicast_for_test(self, self.device.index):
            t = symm_mem.empty(64, device=self.device)
            symm_mem_hdl = symm_mem.rendezvous(t, group=group_name)
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CUDA],
            ) as prof:
                symm_mem_hdl.barrier()
                device_module.synchronize()
            self.assertTrue(
                any("multimem_barrier_kernel" in event.key for event in prof.events()),
                "expected multimem_barrier_kernel in profiler events",
            )

    # --- GroupStreamGuard / stream-serialization tests ---

    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    @skip_if_lt_x_gpu(2)
    @skip_if_rocm_ver_lessthan_multiprocess((10, 1))
    def test_stream_serialization_barrier_two_streams(self) -> None:
        """Alternate barriers across two streams with a rank-0 GPU-side delay.
        Without the guard the two barrier kernels can be resident at once and
        the stream-B barrier consumes stream-A's round of signals, so it
        completes before every rank arrived and the fill on stream B lands
        before the fill on stream A. The peer then reads the wrong value."""
        self._init_process()
        if symm_mem.get_backend(self.device) not in ("CUDA", "XPU"):
            self.skipTest("test applies to the CUDA and XPU symm mem backends")

        t = symm_mem.empty(64, dtype=torch.float32, device=device_type)
        hdl = symm_mem.rendezvous(t, group=dist.group.WORLD)
        peer = (self.rank + 1) % self.world_size

        stream_a = device_module.Stream()
        stream_b = device_module.Stream()

        with device_module.stream(stream_a):
            if self.rank == 0:
                device_module._sleep(int(100 * get_cycles_per_ms(device_type)))
            t.fill_(self.rank + 1.0)
            hdl.barrier(channel=0)

        # Data write after the guarded barrier so it is ordered by the
        # guard's event-wait, not racing with stream_a's barrier.
        with device_module.stream(stream_b):
            hdl.barrier(channel=0)
            t.fill_(self.rank + 10.0)

        device_module.synchronize()
        # The fill follows the last barrier, so nothing orders a peer's fill
        # against this rank's read below. Local synchronize only covers this
        # device.
        dist.barrier()
        buf = hdl.get_buffer(peer, (64,), torch.float32)
        expected = torch.full((64,), peer + 10.0, device=device_type)
        self.assertEqual(buf, expected)

    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    @skip_if_lt_x_gpu(2)
    @skip_if_rocm_ver_lessthan_multiprocess((10, 1))
    def test_stream_serialization_put_wait_two_streams(self) -> None:
        """put_signal/wait_signal across two streams in a ring pattern.
        Without the guard the stream-B wait can consume the stream-A round's
        signal, so round two completes out of order and the final fill is not
        the one the peer observes."""
        self._init_process()
        if symm_mem.get_backend(self.device) != "CUDA":
            self.skipTest("test applies to the CUDA symm mem backend")

        t = symm_mem.empty(64, dtype=torch.float32, device=device_type)
        hdl = symm_mem.rendezvous(t, group=dist.group.WORLD)
        next_peer = (self.rank + 1) % self.world_size
        prev_peer = (self.rank - 1 + self.world_size) % self.world_size

        stream_a = device_module.Stream()
        stream_b = device_module.Stream()

        # Round 1: ring put then wait on stream_a
        with device_module.stream(stream_a):
            if self.rank == 0:
                device_module._sleep(int(100 * get_cycles_per_ms(device_type)))
            t.fill_(self.rank + 1.0)
            hdl.put_signal(next_peer, channel=0)
            hdl.wait_signal(prev_peer, channel=0)

        # Round 2: same channel, stream_b. Guard serializes after stream_a.
        # Data write after guarded ops so it is properly ordered.
        with device_module.stream(stream_b):
            hdl.put_signal(next_peer, channel=0)
            hdl.wait_signal(prev_peer, channel=0)
            t.fill_(self.rank + 100.0)

        device_module.synchronize()
        # wait_signal only shows that prev_peer sent its signal, which precedes
        # its fill, so nothing orders that fill against this rank's read below.
        # Local synchronize only covers this device.
        dist.barrier()
        buf = hdl.get_buffer(prev_peer, (64,), torch.float32)
        expected = torch.full((64,), prev_peer + 100.0, device=device_type)
        self.assertEqual(buf, expected)

    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    @skip_if_lt_x_gpu(2)
    @skip_if_rocm_ver_lessthan_multiprocess((10, 1))
    def test_stream_serialization_waits_on_pad_kernel_only(self) -> None:
        """Stream A runs a barrier and then a long sleep. Stream B runs a
        barrier. The guard must order B's barrier after A's barrier kernel
        only, not after everything queued on stream A. If the event were
        recorded at the start of B's guard instead of right after A's launch,
        B would also wait for the sleep and this would fail."""
        self._init_process()
        if symm_mem.get_backend(self.device) != "CUDA":
            self.skipTest("test applies to the CUDA symm mem backend")

        t = symm_mem.empty(64, dtype=torch.float32, device=device_type)
        hdl = symm_mem.rendezvous(t, group=dist.group.WORLD)

        stream_a = device_module.Stream()
        stream_b = device_module.Stream()
        sleep_done = device_module.Event()
        b_done = device_module.Event()

        # Long enough that B finishing before it is unambiguous.
        sleep_cycles = int(2000 * get_cycles_per_ms(device_type))

        with device_module.stream(stream_a):
            hdl.barrier(channel=0)
            device_module._sleep(sleep_cycles)
            sleep_done.record()

        with device_module.stream(stream_b):
            hdl.barrier(channel=0)
            b_done.record()

        b_done.synchronize()
        self.assertFalse(
            sleep_done.query(),
            "stream B's barrier waited for stream A's sleep; the guard is "
            "ordering on the whole stream rather than the previous pad kernel",
        )

        device_module.synchronize()

    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    @skip_if_lt_x_gpu(2)
    @skip_if_rocm_ver_lessthan_multiprocess((10, 1))
    def test_stream_serialization_concurrent_threads(self) -> None:
        """Two host threads issue barriers at the same time on separate
        streams. The per-(group, device) mutex serializes the launches, and
        the event ordering keeps the two barrier kernels from overlapping.
        Each thread writes after its barrier; the peer must see the second
        thread's value once everything drains."""
        import threading

        self._init_process()
        if symm_mem.get_backend(self.device) != "CUDA":
            self.skipTest("test applies to the CUDA symm mem backend")

        t = symm_mem.empty(64, dtype=torch.float32, device=device_type)
        hdl = symm_mem.rendezvous(t, group=dist.group.WORLD)
        peer = (self.rank + 1) % self.world_size

        errors: list[Exception] = []
        start = threading.Barrier(2, timeout=30)
        s0 = device_module.Stream()
        s1 = device_module.Stream()
        first_done = device_module.Event()
        # Waiting on a CUDA event that has not been recorded yet is a no-op,
        # so the second thread must not wait_event until the record happened.
        first_recorded = threading.Event()

        def worker_first() -> None:
            try:
                with device_module.stream(s0):
                    start.wait()
                    if self.rank == 0:
                        device_module._sleep(int(100 * get_cycles_per_ms(device_type)))
                    hdl.barrier(channel=0)
                    t.fill_(self.rank + 1.0)
                    first_done.record()
                    first_recorded.set()
            except Exception as e:
                first_recorded.set()
                errors.append(e)

        def worker_second() -> None:
            try:
                with device_module.stream(s1):
                    start.wait()
                    hdl.barrier(channel=0)
                    # Order the write after the first thread's write so the
                    # final value is deterministic; the barriers themselves
                    # are what the guard has to order.
                    self.assertTrue(first_recorded.wait(timeout=30))
                    s1.wait_event(first_done)
                    t.fill_(self.rank + 10.0)
            except Exception as e:
                errors.append(e)

        th0 = threading.Thread(target=worker_first)
        th1 = threading.Thread(target=worker_second)
        th0.start()
        th1.start()
        th0.join(timeout=60)
        th1.join(timeout=60)
        self.assertFalse(th0.is_alive(), "first thread still alive (deadlock?)")
        self.assertFalse(th1.is_alive(), "second thread still alive (deadlock?)")
        if errors:
            raise errors[0]

        device_module.synchronize()
        dist.barrier()
        buf = hdl.get_buffer(peer, (64,), torch.float32)
        self.assertEqual(buf, torch.full((64,), peer + 10.0, device=device_type))

    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    @skip_if_lt_x_gpu(2)
    @skip_if_rocm_ver_lessthan_multiprocess((10, 1))
    @requires_cuda_python_bindings
    @parametrize("same_group", [True, False])
    def test_stream_serialization_graph_dependency(self, same_group: bool) -> None:
        """Capture two barriers on streams forked from a common point and
        inspect the graph: two allocations on one process group must end up
        ordered against each other, two different groups must not. The groups
        here differ by name, so this covers group isolation generally, not the
        identity keying, which only differs under thread isolation mode."""
        self._init_process()
        if symm_mem.get_backend(self.device) != "CUDA":
            self.skipTest("test applies to the CUDA symm mem backend")

        t_a = symm_mem.empty(64, dtype=torch.float32, device=device_type)
        t_b = symm_mem.empty(64, dtype=torch.float32, device=device_type)
        group_b = (
            dist.group.WORLD
            if same_group
            else dist.new_group(list(range(self.world_size)))
        )
        hdl_a = symm_mem.rendezvous(t_a, group=dist.group.WORLD)
        hdl_b = symm_mem.rendezvous(t_b, group=group_b)

        main = device_module.Stream()
        side = device_module.Stream()

        # Warm up both groups outside any capture so each barrier below starts
        # from known state rather than whatever the previous test left behind.
        main.wait_stream(device_module.current_stream())
        with device_module.stream(main):
            hdl_a.barrier(channel=0)
            hdl_b.barrier(channel=0)
        device_module.current_stream().wait_stream(main)
        device_module.synchronize()

        graph = graph_cls(keep_graph=True)
        with device_module.graph(graph, stream=main):
            # Fork first: any ordering between the two barriers has to come
            # from the guard, not from the stream structure around them.
            side.wait_stream(main)
            hdl_a.barrier(channel=0)
            with device_module.stream(side):
                hdl_b.barrier(channel=0)
            main.wait_stream(side)

        kernels, edges = captured_graph_kernels_and_edges(graph)
        self.assertEqual(
            len(kernels), 2, f"expected two barrier kernels, got {len(kernels)}"
        )
        first, second = kernels
        # Node order from cudaGraphGetNodes is unspecified, so look both ways.
        ordered = graph_path_exists(edges, first, second) or graph_path_exists(
            edges, second, first
        )
        if same_group:
            self.assertTrue(
                ordered,
                "the two barriers are on one process group but the captured "
                "graph leaves them concurrent; allocations are not sharing "
                "serialization state",
            )
        else:
            self.assertFalse(
                ordered,
                "the two barriers are on different process groups but the "
                "captured graph orders them; the groups are sharing "
                "serialization state",
            )

    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    @skip_if_lt_x_gpu(2)
    @skip_if_rocm_ver_lessthan_multiprocess((10, 1))
    def test_stream_serialization_one_shot_all_reduce(self) -> None:
        """one_shot_all_reduce across two streams with a GPU-side delay.
        Exercises the GroupStreamGuard placement in
        CUDASymmetricMemoryOps.cu."""
        self._init_process()
        if symm_mem.get_backend(self.device) != "CUDA":
            self.skipTest("test applies to the CUDA symm mem backend")

        group_name = dist.group.WORLD.group_name

        stream_a = device_module.Stream()
        stream_b = device_module.Stream()

        inp = symm_mem.empty(64, dtype=torch.float32, device=self.device)
        symm_mem.rendezvous(inp, group=group_name)

        # Fill on stream_a, then all_reduce. one_shot_all_reduce is
        # out-of-place, so inp retains its value after the call.
        with device_module.stream(stream_a):
            if self.rank == 0:
                device_module._sleep(int(100 * get_cycles_per_ms(device_type)))
            inp.fill_(1.0)
            torch.ops.symm_mem.one_shot_all_reduce(inp, "sum", group_name)

        # No data write before the guarded op on stream_b. The guard
        # serializes this all_reduce after stream_a's; inp still
        # contains 1.0 from stream_a's fill.
        with device_module.stream(stream_b):
            res_b = torch.ops.symm_mem.one_shot_all_reduce(inp, "sum", group_name)

        device_module.synchronize()
        expected = torch.full(
            (64,), self.world_size, dtype=torch.float32, device=self.device
        )
        self.assertEqual(res_b, expected)

    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    @skip_if_lt_x_gpu(2)
    @skip_if_rocm_ver_lessthan_multiprocess((10, 1))
    def test_stream_serialization_cuda_graph_capture(self) -> None:
        """A barrier captured in a CUDA graph replays correctly. Inside a
        capture the guard's event record and wait become graph nodes."""
        self._init_process()
        if symm_mem.get_backend(self.device) not in ("CUDA", "XPU"):
            self.skipTest("test applies to the CUDA and XPU symm mem backends")

        t = symm_mem.empty(64, dtype=torch.float32, device=device_type)
        hdl = symm_mem.rendezvous(t, group=dist.group.WORLD)
        peer = (self.rank + 1) % self.world_size

        # Warm-up run (required before CUDA graph capture)
        s = device_module.Stream()
        s.wait_stream(device_module.current_stream())
        with device_module.stream(s):
            t.fill_(self.rank + 1.0)
            hdl.barrier(channel=0)
        device_module.current_stream().wait_stream(s)
        device_module.synchronize()

        graph = graph_cls()
        with device_module.graph(graph, stream=s):
            t.fill_(self.rank + 200.0)
            hdl.barrier(channel=0)

        graph.replay()
        device_module.synchronize()

        buf = hdl.get_buffer(peer, (64,), torch.float32)
        expected = torch.full((64,), peer + 200.0, device=device_type)
        self.assertEqual(buf, expected)

    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    @skip_if_lt_x_gpu(2)
    @skip_if_rocm_ver_lessthan_multiprocess((10, 1))
    def test_stream_serialization_capture_without_replay(self) -> None:
        """A barrier captured into a graph that is never replayed must not
        affect later eager barriers. Its completion event is a node of that
        graph, recorded only when the graph runs, so waiting on it from
        outside the capture is invalid."""
        self._init_process()
        if symm_mem.get_backend(self.device) != "CUDA":
            self.skipTest("test applies to the CUDA symm mem backend")

        t = symm_mem.empty(64, dtype=torch.float32, device=device_type)
        hdl = symm_mem.rendezvous(t, group=dist.group.WORLD)
        peer = (self.rank + 1) % self.world_size

        capture_stream = device_module.Stream()
        capture_stream.wait_stream(device_module.current_stream())
        # Warm up first so the guard's event exists before the capture, rather
        # than being created inside it or inherited from an earlier test.
        with device_module.stream(capture_stream):
            hdl.barrier(channel=0)
        device_module.current_stream().wait_stream(capture_stream)
        device_module.synchronize()
        graph = graph_cls()
        with device_module.graph(graph, stream=capture_stream):
            hdl.barrier(channel=0)
        # Deliberately never replayed.

        other = device_module.Stream()
        other.wait_stream(device_module.current_stream())
        with device_module.stream(other):
            t.fill_(self.rank + 7.0)
            hdl.barrier(channel=0)
        device_module.current_stream().wait_stream(other)
        device_module.synchronize()

        buf = hdl.get_buffer(peer, (64,), torch.float32)
        self.assertEqual(buf, torch.full((64,), peer + 7.0, device=device_type))

    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    @skip_if_lt_x_gpu(2)
    @skip_if_rocm_ver_lessthan_multiprocess((10, 1))
    def test_stream_serialization_cuda_graph_forked_streams(self) -> None:
        """Two streams forked inside one capture both issue barriers on the
        same channel. The guard's record/wait become graph edges, so the two
        pad kernels never overlap in a replay and the last fill wins on every
        rank. Replayed several times: a balanced pad protocol must leave the
        pad zero between replays."""
        self._init_process()
        if symm_mem.get_backend(self.device) != "CUDA":
            self.skipTest("test applies to the CUDA symm mem backend")

        t = symm_mem.empty(64, dtype=torch.float32, device=device_type)
        hdl = symm_mem.rendezvous(t, group=dist.group.WORLD)
        peer = (self.rank + 1) % self.world_size
        n_replays = 4

        main = device_module.Stream()
        side = device_module.Stream()

        # Warm-up on the capture stream.
        main.wait_stream(device_module.current_stream())
        with device_module.stream(main):
            hdl.barrier(channel=0)
        device_module.current_stream().wait_stream(main)
        device_module.synchronize()

        counter = torch.zeros(1, dtype=torch.float32, device=device_type)
        # Calibrated out here: get_cycles_per_ms(device_type) issues its own device work,
        # which must not end up inside the capture.
        delay_cycles = int(100 * get_cycles_per_ms(device_type))
        graph = graph_cls()
        with device_module.graph(graph, stream=main):
            counter.add_(1.0)
            # Fork above the delay and the write: side must inherit no
            # ordering from main beyond the barrier-to-barrier edge the guard
            # inserts. Forking below them would order side's write after
            # main's on its own, and the value assertion would then hold with
            # the guard doing nothing.
            side.wait_stream(main)
            if self.rank == 0:
                device_module._sleep(delay_cycles)
            t.fill_(1.0)
            hdl.barrier(channel=0)
            with device_module.stream(side):
                hdl.barrier(channel=0)
                t.copy_(counter.expand(64) * 100.0 + self.rank)
            # Join.
            main.wait_stream(side)

        for _ in range(n_replays):
            graph.replay()
        device_module.synchronize()
        # The last write of each replay follows the final barrier, so nothing
        # orders a peer's copy against this rank's read below. Local
        # synchronize only covers this device.
        dist.barrier()

        buf = hdl.get_buffer(peer, (64,), torch.float32)
        expected = torch.full((64,), n_replays * 100.0 + peer, device=device_type)
        self.assertEqual(buf, expected)
        pad = hdl.get_signal_pad(self.rank)
        self.assertEqual(pad, torch.zeros_like(pad))

    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    @skip_if_lt_x_gpu(2)
    @skip_if_rocm_ver_lessthan_multiprocess((10, 1))
    @requires_cuda_python_bindings
    @parametrize(
        "op_a,op_b",
        _PAD_OP_PAIRS,
        name_fn=lambda a, b: a if a == b else f"{a}_then_{b}",
    )
    @parametrize("same_group", [True, False])
    def test_stream_serialization_graph_order(
        self, op_a: str, op_b: str, same_group: bool
    ) -> None:
        """For signal-pad ops a then b on one device, GroupStreamGuard promises:
        (1) on one process group and in one capture context (both eager, or
        both in one capture), b's pad kernel runs after a's on any streams;
        (2) b does not wait for work queued behind a; (3) ops of different
        groups are not ordered. The signal-pad protocol needs (1): two ops on
        one slot must not run concurrently, or one consumes the other's
        signal.

        Checked on a captured graph that is never replayed, with op_b on a
        stream forked before op_a. One op per guarded call site."""
        self._init_process()
        if symm_mem.get_backend(self.device) != "CUDA":
            self.skipTest("test applies to the CUDA symm mem backend")
        if "multimem" in op_a + op_b and not _SymmetricMemory.has_multicast_support(
            DeviceType.CUDA, self.device.index
        ):
            self.skipTest("multicast support is not available")
        if "reduce_scatter" in (op_a, op_b) and self.world_size not in (2, 4, 8):
            self.skipTest("reduce_scatter_out supports world sizes 2, 4 and 8")

        group_b = (
            dist.group.WORLD
            if same_group
            else dist.new_group(list(range(self.world_size)))
        )
        launches_a = _pad_op_launches(dist.group.WORLD)[op_a]
        launches_b = _pad_op_launches(group_b)[op_b]

        # Run each op once before capture so lazy setup stays out of the graph.
        main = torch.cuda.Stream()
        main.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(main):
            for launch in launches_a + launches_b:
                launch()
        torch.cuda.synchronize()

        after_a, after_marker = captured_signal_pad_order(main, launches_a, launches_b)
        where = "one group" if same_group else "different groups"
        verb = "is" if after_a else "is not"
        msg = f"{op_b} {verb} ordered after {op_a} on {where}"
        self.assertEqual(after_a, same_group, msg)
        self.assertFalse(
            after_marker, f"{op_b} waits for work queued on the stream after {op_a}"
        )

    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    @skip_if_lt_x_gpu(2)
    @skip_if_rocm_ver_lessthan_multiprocess((10, 1))
    @requires_cuda_python_bindings
    @parametrize("same_group", [True, False])
    def test_stream_serialization_eager_order(self, same_group: bool) -> None:
        """The eager counterpart of test_stream_serialization_graph_order,
        for barrier: barrier a is held on its stream between two gates while
        barrier b runs on another stream, on another handle of the same group
        or of another group. b must stay blocked on the same group, and once
        the first gate opens it must finish with the second still closed."""
        self._init_process()
        if symm_mem.get_backend(self.device) != "CUDA":
            self.skipTest("test applies to the CUDA symm mem backend")

        group_b = (
            dist.group.WORLD
            if same_group
            else dist.new_group(list(range(self.world_size)))
        )
        hdl_a = symm_mem.rendezvous(symm_mem.empty(64, device="cuda"), dist.group.WORLD)
        hdl_b = symm_mem.rendezvous(symm_mem.empty(64, device="cuda"), group_b)
        for hdl in (hdl_a, hdl_b):
            hdl.barrier(channel=0)
        torch.cuda.synchronize()

        while_gated, after_open = gated_signal_pad_order(
            [lambda: hdl_a.barrier(channel=0)],
            [lambda: hdl_b.barrier(channel=0)],
            expect_ordered=same_group,
        )
        where = "one group" if same_group else "different groups"
        verb = "finished" if while_gated else "stayed blocked"
        msg = f"b {verb} while a was gated, on {where}"
        self.assertEqual(while_gated, not same_group, msg)
        self.assertTrue(after_open, "b waits for work queued on the stream after a")

    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    @skip_if_lt_x_gpu(2)
    @skip_if_rocm_ver_lessthan_multiprocess((10, 1))
    @requires_cuda_python_bindings
    def test_stream_serialization_eager_order_across_capture(self) -> None:
        """Eager barrier b must still wait for eager barrier a when a barrier
        of the same group is captured between them. A raw capture_begin, which
        unlike torch.cuda.graph does not synchronize the device first, so a is
        still held when the capture runs."""
        self._init_process()
        if symm_mem.get_backend(self.device) != "CUDA":
            self.skipTest("test applies to the CUDA symm mem backend")

        t = symm_mem.empty(64, device="cuda")
        hdl = symm_mem.rendezvous(t, dist.group.WORLD)
        hdl.barrier(channel=0)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        capture_stream = torch.cuda.Stream()

        def capture_barrier():
            with torch.cuda.stream(capture_stream):
                graph.capture_begin(capture_error_mode="thread_local")
                hdl.barrier(channel=0)
                graph.capture_end()

        while_gated, after_open = gated_signal_pad_order(
            [lambda: hdl.barrier(channel=0)],
            [lambda: hdl.barrier(channel=0)],
            expect_ordered=True,
            between=capture_barrier,
        )
        self.assertFalse(while_gated, "b finished while a was gated")
        self.assertTrue(after_open, "b waits for work queued on the stream after a")

    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    @skip_if_lt_x_gpu(2)
    @skip_if_rocm_ver_lessthan_multiprocess((10, 1))
    @requires_cuda_python_bindings
    def test_stream_serialization_graph_order_second_capture(self) -> None:
        """A capture that follows an earlier capture starts its own ordering:
        its first barrier must not wait on the earlier graph's event, recorded
        on another stream in a capture it cannot see, and two barriers forked
        inside it are ordered. The eager ordering is kept across both."""
        self._init_process()
        if symm_mem.get_backend(self.device) != "CUDA":
            self.skipTest("test applies to the CUDA symm mem backend")

        hdl = symm_mem.rendezvous(symm_mem.empty(64, device="cuda"), dist.group.WORLD)
        barrier = [lambda: hdl.barrier(channel=0)]
        main, other = torch.cuda.Stream(), torch.cuda.Stream()
        for s in (main, other):
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                barrier[0]()
        torch.cuda.synchronize()

        first = torch.cuda.CUDAGraph()
        with torch.cuda.graph(first, stream=other):
            barrier[0]()
        with torch.cuda.stream(main):
            barrier[0]()
        torch.cuda.synchronize()

        after_a, after_marker = captured_signal_pad_order(main, barrier, barrier)
        self.assertTrue(after_a, "second capture: b is not ordered after a")
        self.assertFalse(after_marker, "b waits for work queued after a")

        while_gated, after_open = gated_signal_pad_order(
            barrier, barrier, expect_ordered=True
        )
        self.assertFalse(while_gated, "eager b finished while a was gated")
        self.assertTrue(after_open, "eager b waits for work queued after a")


skip_if_no_rocm_async_mm = lazy_skip_if(
    lambda: TEST_WITH_ROCM and not isRocmArchAnyOf(MI300_ARCH + MI350_ARCH),
    "ROCm native async-TP kernel (AsyncMM.hip) is only built for gfx942/gfx950",
)


def _flydsl_ok() -> bool:
    from torch._native import flydsl_utils as fu
    from torch.utils._triton import has_triton

    return fu.runtime_available() and fu._version_is_ok() and has_triton()


skip_if_no_flydsl = lazy_skip_if(
    lambda: not (TEST_WITH_ROCM and isRocmArchAnyOf(MI350_ARCH) and _flydsl_ok()),
    "FlyDSL AsyncTP kernels need ROCm gfx950 and flydsl",
)
_FLY_ENV = "TORCH_SYMM_MEM_ENABLE_FLYDSL_ASYNC_TP"
# (M, K, N, B layout) that _fused_flydsl admits at TP 2 / 4 / 8
_FLY_AG_SHAPES = {
    "k384_n768_col": (8192, 384, 768, "col"),
    "k1152_n1280_row": (16384, 1152, 1280, "row"),
    # Zero-padded to K 512, N 768
    "k448_n712_col": (8192, 448, 712, "col"),
    "k448_n712_row": (8192, 448, 712, "row"),
}
# layout -> TP -> (M, K, N, B layout) that _fused_flydsl admits for the reduce-scatter
_FLY_RS_SHAPES = {
    "row": {
        8: (2048, 128, 1024, "row"),
        4: (4096, 128, 256, "row"),
        2: (8192, 128, 256, "row"),
    },
    "col": {
        8: (4096, 640, 3072, "col"),
        4: (8192, 640, 768, "col"),
        2: (8192, 640, 768, "col"),
    },
    # Zero-padded to K 640, N 1024 (TP 8) or 768
    "col_padded": {
        8: (4096, 600, 1000, "col"),
        4: (8192, 600, 700, "col"),
        2: (8192, 600, 700, "col"),
    },
}


def _fly_weight(k, n, lay, device=device_type):
    """B [K, N]: W.t() (strides (1, K)) or row-major."""
    if lay == "col":
        return torch.rand(n, k, dtype=torch.bfloat16, device=device).t()
    return torch.rand(k, n, dtype=torch.bfloat16, device=device)


# We move AsyncTP tests to a separate test suite because 1) Async TP ops are not
# the core symmetric memory APIs, they are more like applications, 2)
# MultiProcContinuousTest will skip all the following tests if a test fails (
# we should fix this too). We still want to get the test signals for the core
# symmetric memory APIs when Async TP ops fail.
@skipIf(not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch")
@lazy_skip_if(
    lambda: TEST_WITH_ROCM
    and isRocmArchAnyOf(MI350_ARCH)
    and getRocmVersion() < (10, 1),
    "symmetric memory hangs on MI350 CI runners before ROCm 10.1",
)
@instantiate_parametrized_tests
@requires_accelerator_p2p_access()
class AsyncTPTest(MultiProcContinuousTest):
    @property
    def device(self) -> torch.device:
        return torch.device(device_type, self.local_rank)

    def _init_process(self):
        device_module.set_device(self.device)
        torch.manual_seed(42 + self.rank)
        torch.use_deterministic_algorithms(True)
        torch.set_deterministic_debug_mode("warn")
        torch.utils.deterministic.fill_uninitialized_memory = True

    def _assert_matmul_accuracy(self, out, baseline, A, B):
        # Two GEMMs that sum K in different orders legitimately differ near zero,
        # so bound each output's float64 error by the baseline's plus the fp32
        # accumulation error bound sqrt(K) * eps * (|A| @ |B|).
        A, B = A.double(), B.double()
        reference = A @ B
        slack = A.shape[1] ** 0.5 * torch.finfo(torch.float32).eps * (A.abs() @ B.abs())
        out_err = (out.double() - reference).abs()
        baseline_err = (baseline.double() - reference).abs()
        excess = out_err - baseline_err - slack
        worst = divmod(excess.argmax().item(), excess.shape[1])
        self.assertLessEqual(excess.max().item(), 0.0, f"at index {worst}")

    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    @skip_if_lt_x_gpu(2)
    @parametrize("gather_dim", [0, 1, 2])
    def test_fused_all_gather_matmul(self, gather_dim: int) -> None:
        self._init_process()

        BATCH = 8
        M = 64
        N = 16
        K = 32
        group = dist.group.WORLD
        rank = self.rank

        torch.manual_seed(42 + rank)
        A_shard_shape = [BATCH, M, K]
        A_shard_shape[gather_dim] //= self.world_size

        A_shard = torch.rand(A_shard_shape, device=device_type)
        Bs = [torch.rand(K, N, device=device_type) for _ in range(3)]

        ag_output_0, mm_outputs_0 = _fused_all_gather_matmul_fallback(
            A_shard, Bs, gather_dim=gather_dim, group_name=group.group_name
        )
        ag_output_1, mm_outputs_1 = torch.ops.symm_mem.fused_all_gather_matmul(
            A_shard, Bs, gather_dim=gather_dim, group_name=group.group_name
        )

        if not torch.allclose(ag_output_0, ag_output_1):
            raise AssertionError("Expected ag_output_0 to be close to ag_output_1")
        if not (ag_output_0.stride() == ag_output_1.stride()):
            raise AssertionError(
                f"Expected strides to match: {ag_output_0.stride()} vs {ag_output_1.stride()}"
            )
        for mm_output_0, mm_output_1 in zip(mm_outputs_0, mm_outputs_1):
            if not torch.allclose(mm_output_0, mm_output_1):
                raise AssertionError("Expected mm_output_0 to be close to mm_output_1")
            if not mm_output_0.stride():
                raise AssertionError(
                    f"Expected mm_output_0.stride() to be truthy, got {mm_output_0.stride()}"
                )

    @skipIf(
        not PLATFORM_SUPPORTS_ASYNC_INPUT_MM,
        "_fused_all_gather_matmul_native currently only supports sm>=90",
    )
    @skip_if_lt_x_gpu(2)
    @parametrize("symm_mem_input", [True, False])
    @parametrize("is_b_row_major", [True, False])
    @skipIf(
        SM100OrLater and not TEST_WITH_ROCM,
        "https://github.com/pytorch/pytorch/issues/162917",
    )
    @skip_if_no_rocm_async_mm
    @mock.patch.dict(os.environ, {"TORCH_SYMM_MEM_ENABLE_NATIVE_ASYNC_TP": "1"})
    def test_fused_all_gather_matmul_native(
        self, symm_mem_input: bool, is_b_row_major: bool
    ) -> None:
        self._init_process()

        # See _should_use_fused_all_gather_matmul_native() for the algo
        # selection criteria of _fused_all_gather_matmul_native().
        M = 4096
        N = 1024
        K = 1024
        group_name = dist.group.WORLD.group_name

        torch.manual_seed(42 + self.rank)
        if symm_mem_input:
            A_shard = symm_mem.empty(
                M // self.world_size,
                K,
                dtype=torch.bfloat16,
                device=self.device,
            ).normal_()
        else:
            A_shard = torch.rand(
                M // self.world_size, K, dtype=torch.bfloat16, device=device_type
            )

        if is_b_row_major:
            B = torch.rand(K, N, dtype=torch.bfloat16, device=device_type)
        else:
            B = torch.rand(N, K, dtype=torch.bfloat16, device=device_type).t()

        ag_baseline, mm_baseline = _fused_all_gather_matmul_fallback(
            A_shard, [B], gather_dim=0, group_name=group_name
        )
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ],
        ) as prof:
            ag_target, mm_target = torch.ops.symm_mem.fused_all_gather_matmul(
                A_shard, [B], gather_dim=0, group_name=group_name
            )

        # The ROCm profiler can drop the GEMM's kernel record, so check for the
        # op's CPU event instead.
        event_name = (
            "symm_mem::_async_input_mm"
            if TEST_WITH_ROCM
            else "PersistentAsyncInputScheduler"
        )
        self.assertTrue(any(event_name in event.key for event in prof.events()))

        torch.testing.assert_close(ag_target, ag_baseline)
        self._assert_matmul_accuracy(mm_target[0], mm_baseline[0], ag_baseline, B)

    @skipIf(not TEST_WITH_ROCM, "Native graph capture is only validated on ROCm")
    @skip_if_lt_x_gpu(2)
    @skip_if_no_rocm_async_mm
    @mock.patch.dict(os.environ, {"TORCH_SYMM_MEM_ENABLE_NATIVE_ASYNC_TP": "1"})
    def test_fused_all_gather_matmul_native_graph_capture(self) -> None:
        self._init_process()

        M = 4096
        N = 1024
        K = 1024
        group_name = dist.group.WORLD.group_name
        torch.manual_seed(42 + self.rank)
        A_shard = torch.rand(
            M // self.world_size, K, dtype=torch.bfloat16, device=self.device
        )
        B = torch.rand(K, N, dtype=torch.bfloat16, device=self.device)
        self.assertTrue(
            symm_mem._should_use_fused_all_gather_matmul_native(
                A_shard, [B], 0, group_name
            )
        )

        ag_baseline, mm_baseline = _fused_all_gather_matmul_fallback(
            A_shard, [B], gather_dim=0, group_name=group_name
        )
        # Allocates the symmetric memory workspace, which capture cannot do.
        torch.ops.symm_mem.fused_all_gather_matmul(
            A_shard, [B], gather_dim=0, group_name=group_name
        )
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            ag_target, mm_target = torch.ops.symm_mem.fused_all_gather_matmul(
                A_shard, [B], gather_dim=0, group_name=group_name
            )
        for _ in range(3):
            ag_target.zero_()
            mm_target[0].zero_()
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(ag_target, ag_baseline)
            self._assert_matmul_accuracy(mm_target[0], mm_baseline[0], ag_baseline, B)

    @skip_if_lt_x_gpu(2)
    @requires_multicast_support()
    def test_multimem_all_gather_matmul(self) -> None:
        self._init_process()

        # See _should_use_multimem_all_gather_matmul() for the algo
        # selection criteria of _multimem_gather_matmul().
        M = 1024
        N = 1024
        K = 1024
        group_name = dist.group.WORLD.group_name

        torch.manual_seed(42 + self.rank)
        A_shard = torch.rand(
            M // self.world_size, K, dtype=torch.bfloat16, device=device_type
        )

        B = torch.rand(K, N, dtype=torch.bfloat16, device=device_type)

        ag_baseline, mm_baseline = _fused_all_gather_matmul_fallback(
            A_shard, [B], gather_dim=0, group_name=group_name, return_A=False
        )
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CUDA,
            ],
        ) as prof:
            ag_target, mm_target = torch.ops.symm_mem.fused_all_gather_matmul(
                A_shard, [B], gather_dim=0, group_name=group_name, return_A=False
            )

        self.assertTrue(
            any("multimem_all_gather_kernel" in event.key for event in prof.events())
        )

        torch.testing.assert_close(ag_target, ag_baseline)
        torch.testing.assert_close(mm_target[0], mm_baseline[0])

    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    @skip_if_lt_x_gpu(2)
    @skipUnless(
        PLATFORM_SUPPORTS_FP8 and not TEST_XPU, "Requires compute capability >= 8.9"
    )
    @parametrize("gather_dim", [0, 1])
    @parametrize(
        "scale_mode", ["tensor-wise", "row-wise-replicated", "row-wise-sharded"]
    )
    def test_fused_all_gather_scaled_matmul(
        self, gather_dim: int, scale_mode: str
    ) -> None:
        self._init_process()

        BATCH = 8
        M = 64
        N = 16
        K = 32
        group = dist.group.WORLD
        rank = self.rank

        if gather_dim == 0:
            leading_dims = (BATCH // self.world_size, M)
        elif gather_dim == 1:
            leading_dims = (BATCH, M // self.world_size)
        else:
            raise AssertionError(f"Invalid scale_mode: {scale_mode}")

        torch.manual_seed(42 + rank)

        A_shard = torch.rand(*leading_dims, K, device=device_type).to(e4m3_type)
        Bs = [torch.rand(N, K, device=device_type).to(e4m3_type).T for _ in range(3)]

        if scale_mode == "tensor-wise":
            A_scale = torch.tensor(0.1, device=device_type)
            B_scales = [torch.tensor(0.1, device=device_type) for _ in range(3)]
            out_dtypes = [None, torch.bfloat16, torch.float32]
        elif scale_mode == "row-wise-sharded":
            A_scale = torch.full((*leading_dims, 1), 0.1, device=device_type)
            B_scales = [torch.full((1, N), 0.1, device=device_type) for _ in range(3)]
            out_dtypes = [torch.bfloat16] * 3
        elif scale_mode == "row-wise-replicated":
            A_scale = torch.full((BATCH, M, 1), 0.1, device=device_type)
            B_scales = [torch.full((1, N), 0.1, device=device_type) for _ in range(3)]
            out_dtypes = [torch.bfloat16] * 3
        else:
            raise AssertionError(f"Invalid scale_mode: {scale_mode}")
        scaling_type = (
            ScalingType.TensorWise
            if scale_mode == "tensor-wise"
            else ScalingType.RowWise
        ).value
        no_swizzle = SwizzleType.NO_SWIZZLE.value

        ag_output_0, mm_outputs_0 = _fused_all_gather_scaled_matmul_fallback(
            A_shard,
            Bs,
            A_scale,
            scaling_type,
            no_swizzle,
            B_scales,
            scaling_type,
            no_swizzle,
            gather_dim=gather_dim,
            group_name=group.group_name,
            biases=[None] * len(Bs),
            out_dtypes=out_dtypes,
            use_fast_accum=[None] * len(Bs),
        )
        ag_output_1, mm_outputs_1 = torch.ops.symm_mem.fused_all_gather_scaled_matmul(
            A_shard,
            Bs,
            A_scale,
            scaling_type,
            no_swizzle,
            B_scales,
            scaling_type,
            no_swizzle,
            gather_dim=gather_dim,
            group_name=group.group_name,
            biases=[None] * len(Bs),
            out_dtypes=out_dtypes,
            use_fast_accum=[None] * len(Bs),
        )

        self.assertTrue(
            torch.allclose(
                ag_output_0.to(torch.float32),
                ag_output_1.to(torch.float32),
            )
        )
        self.assertEqual(ag_output_0.stride(), ag_output_1.stride())
        for mm_output_0, mm_output_1 in zip(mm_outputs_0, mm_outputs_1):
            self.assertTrue(
                torch.allclose(
                    mm_output_0.to(torch.float32), mm_output_1.to(torch.float32)
                )
            )
            self.assertEqual(mm_output_0.stride(), mm_output_1.stride())
            self.assertEqual(mm_output_0.dtype, mm_output_1.dtype)

    @skipIfXpu(
        msg="fused matmul-reduce-scatter returns NaN on XPU: https://github.com/intel/torch-xpu-ops/issues/5404"
    )
    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    @skip_if_lt_x_gpu(2)
    @parametrize("scatter_dim", [0, 1, 2])
    def test_fused_matmul_reduce_scatter(self, scatter_dim: int) -> None:
        self._init_process()

        BATCH = 8
        M = 64
        N = 16
        K = 1024
        group = dist.group.WORLD
        rank = self.rank

        torch.manual_seed(42 + rank)
        A = torch.rand(BATCH, M, K, device=device_type)
        B = torch.rand(K, N, device=device_type)

        output_0 = _fused_matmul_reduce_scatter_fallback(
            A, B, "avg", scatter_dim=scatter_dim, group_name=group.group_name
        )
        output_1 = torch.ops.symm_mem.fused_matmul_reduce_scatter(
            A, B, "avg", scatter_dim=scatter_dim, group_name=group.group_name
        )

        if not torch.allclose(output_0, output_1):
            raise AssertionError("Expected output_0 to be close to output_1")
        if not (output_0.stride() == output_1.stride()):
            raise AssertionError(
                f"Expected strides to match: {output_0.stride()} vs {output_1.stride()}"
            )

    @skipIfXpu(
        msg="fused matmul-reduce-scatter returns NaN on XPU: https://github.com/intel/torch-xpu-ops/issues/5404"
    )
    @skip_if_lt_x_gpu(2)
    def test_fused_matmul_reduce_scatter_bfloat16_custom_reduce(self) -> None:
        self._init_process()

        M = 64
        N = 32
        K = 1024
        group = dist.group.WORLD
        rank = self.rank

        torch.manual_seed(42 + rank)
        A = torch.rand(M, K, device=device_type, dtype=torch.bfloat16)
        B = torch.rand(K, N, device=device_type, dtype=torch.bfloat16)

        output_0 = _fused_matmul_reduce_scatter_fallback(
            A, B, "avg", scatter_dim=0, group_name=group.group_name
        )
        output_1 = torch.ops.symm_mem.fused_matmul_reduce_scatter(
            A, B, "avg", scatter_dim=0, group_name=group.group_name
        )

        torch.testing.assert_close(output_0, output_1, rtol=1e-2, atol=1e-2)
        self.assertEqual(output_0.stride(), output_1.stride())

        # The fused reducer is only selected under graph capture, so the eager
        # call above does not cover it. output_1 already sized the symmetric
        # memory workspace, which cannot grow during capture.
        graph = graph_cls()
        with device_module.graph(graph):
            output_2 = torch.ops.symm_mem.fused_matmul_reduce_scatter(
                A, B, "avg", scatter_dim=0, group_name=group.group_name
            )
        graph.replay()
        device_module.synchronize()
        torch.testing.assert_close(output_0, output_2, rtol=1e-2, atol=1e-2)
        self.assertEqual(output_0.stride(), output_2.stride())

    @skip_if_lt_x_gpu(2)
    @skipUnless(
        PLATFORM_SUPPORTS_FP8 and not TEST_XPU, "Requires compute capability >= 8.9"
    )
    @parametrize("scatter_dim", [0, 1])
    @parametrize("rowwise", [True, False])
    @skipIf(
        SM100OrLater and not TEST_WITH_ROCM,
        "https://github.com/pytorch/pytorch/issues/162940",
    )
    def test_fused_scaled_matmul_reduce_scatter(
        self, scatter_dim: int, rowwise: bool
    ) -> None:
        self._init_process()

        BATCH = 8
        M = 64
        N = 16
        K = 32
        group = dist.group.WORLD
        rank = self.rank

        torch.manual_seed(42 + rank)
        A = torch.rand(BATCH, M, K, device=device_type).to(e4m3_type)
        B = torch.rand(N, K, device=device_type).to(e4m3_type).T

        if rowwise:
            A_scale = torch.full((BATCH, M, 1), 0.1, device=device_type)
            B_scale = torch.full((1, N), 0.1, device=device_type)
        else:
            A_scale = torch.tensor(0.1, device=device_type)
            B_scale = torch.tensor(0.1, device=device_type)

        output_shape = [*A.shape[:-1], B.shape[1]]
        scaling_type = (
            ScalingType.RowWise if rowwise else ScalingType.TensorWise
        ).value
        no_swizzle = SwizzleType.NO_SWIZZLE.value

        outputs = []
        for context in test_contexts:
            with context():
                outputs.append(
                    torch.ops.symm_mem.fused_scaled_matmul_reduce_scatter(
                        A,
                        B,
                        A_scale,
                        scaling_type,
                        no_swizzle,
                        B_scale,
                        scaling_type,
                        no_swizzle,
                        "avg",
                        scatter_dim,
                        scatter_dim,
                        group.group_name,
                        output_shape,
                        out_dtype=torch.bfloat16,
                    )
                )

        if not (outputs[0].stride() == outputs[1].stride()):
            raise AssertionError(
                f"Expected strides to match: {outputs[0].stride()} vs {outputs[1].stride()}"
            )
        self.assertEqual(outputs[0], outputs[1])

    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    @skip_if_lt_x_gpu(2)
    @skipIf(not SM100OrLater or TEST_WITH_ROCM, "MXFP8 async-TP requires NVIDIA SM100+")
    @parametrize("shard_shape", [(256,), (2, 128)])
    def test_fused_all_gather_scaled_matmul_mxfp8(self, shard_shape) -> None:
        self._init_process()
        group = dist.group.WORLD
        # K=256 spans two K tiles of the swizzled scale.
        K, N = 256, 64
        mx, sw = ScalingType.BlockWise1x32.value, SwizzleType.SWIZZLE_32_4_4.value

        A_hp, A_q, A_scale = _mxfp8_quantize(
            torch.randn(math.prod(shard_shape), K, device=device_type)
        )
        A_q = A_q.view(*shard_shape, K)
        Bs_hp, Bs_q, B_scales = [], [], []
        for _ in range(3):
            b_hp, b_q, b_scale = _mxfp8_quantize(torch.randn(N, K, device=device_type))
            Bs_hp.append(b_hp)
            Bs_q.append(b_q.t())
            B_scales.append(b_scale)
        # With MXFP8, None means bf16.
        out_dtypes = [None, torch.bfloat16, torch.float32]

        outputs = []
        for context in test_contexts:
            with context():
                outputs.append(
                    torch.ops.symm_mem.fused_all_gather_scaled_matmul(
                        A_q,
                        Bs_q,
                        A_scale,
                        mx,
                        sw,
                        B_scales,
                        mx,
                        sw,
                        gather_dim=0,
                        group_name=group.group_name,
                        biases=[None] * 3,
                        out_dtypes=out_dtypes,
                        use_fast_accum=[False] * 3,
                    )
                )
        (ag_0, mms_0), (ag_1, mms_1) = outputs
        self.assertEqual(ag_0, ag_1)

        A_hp_gathered = torch.empty(
            A_hp.shape[0] * self.world_size, K, device=device_type
        )
        dist.all_gather_into_tensor(A_hp_gathered, A_hp.float().contiguous())
        out_shape = (shard_shape[0] * self.world_size, *shard_shape[1:], N)
        for mm_0, mm_1, b_hp, out_dtype in zip(mms_0, mms_1, Bs_hp, out_dtypes):
            self.assertEqual(mm_0.dtype, out_dtype or torch.bfloat16)
            self.assertEqual(mm_0.shape, out_shape)
            self.assertEqual(mm_0, mm_1)
            ref = A_hp_gathered @ b_hp.float().t()
            torch.testing.assert_close(
                mm_0.flatten(0, -2).float(), ref, rtol=1e-2, atol=1e-2
            )

    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    @skip_if_lt_x_gpu(2)
    @skipIf(not SM100OrLater or TEST_WITH_ROCM, "MXFP8 async-TP requires NVIDIA SM100+")
    def test_fused_scaled_matmul_reduce_scatter_mxfp8(self) -> None:
        self._init_process()
        group = dist.group.WORLD
        # K=256 spans two K tiles of the swizzled scale.
        M, K, N = 256 * self.world_size, 256, 64
        mx, sw = ScalingType.BlockWise1x32.value, SwizzleType.SWIZZLE_32_4_4.value

        A_hp, A_q, A_scale = _mxfp8_quantize(torch.randn(M, K, device=device_type))
        B_hp, B_q, B_scale = _mxfp8_quantize(torch.randn(N, K, device=device_type))

        outputs = []
        for context in test_contexts:
            with context():
                outputs.append(
                    torch.ops.symm_mem.fused_scaled_matmul_reduce_scatter(
                        A_q,
                        B_q.t(),
                        A_scale,
                        mx,
                        sw,
                        B_scale,
                        mx,
                        sw,
                        "sum",
                        0,
                        0,
                        group.group_name,
                        [M, N],
                    )
                )

        # Compare each against the dequantized reference, not each other: they
        # reduce the rank partials in different orders (the op in fp32, the
        # fallback in bf16 through NCCL). Both round each partial (|x| up to ~70
        # here, a 0.5 bf16 ulp) to bf16 first, which near zero costs up to about
        # an ulp per partial.
        ref = torch.empty(M // self.world_size, N, device=device_type)
        dist.reduce_scatter_tensor(ref, A_hp.float() @ B_hp.float().t())
        for out in outputs:
            self.assertEqual(out.dtype, torch.bfloat16)
            torch.testing.assert_close(out.float(), ref, rtol=1e-2, atol=1.0)

    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    @skip_if_lt_x_gpu(2)
    @skipIf(not SM100OrLater or TEST_WITH_ROCM, "MXFP8 async-TP requires NVIDIA SM100+")
    def test_fused_scaled_matmul_mxfp8_rejections(self) -> None:
        self._init_process()
        group_name = dist.group.WORLD.group_name
        K, N = 128, 64
        mx, sw = ScalingType.BlockWise1x32.value, SwizzleType.SWIZZLE_32_4_4.value
        _, B_q, B_scale = _mxfp8_quantize(torch.randn(N, K, device=device_type))

        def all_gather(A_q, A_scale, gather_dim=0, swizzle=sw):
            return torch.ops.symm_mem.fused_all_gather_scaled_matmul(
                A_q,
                [B_q.t()],
                A_scale,
                mx,
                swizzle,
                [B_scale],
                mx,
                swizzle,
                gather_dim,
                group_name,
                [None],
                [torch.bfloat16],
                [False],
            )

        def reduce_scatter(A_q, A_scale, scatter_dim=0):
            shape = [*A_q.shape[:-1], N]
            return torch.ops.symm_mem.fused_scaled_matmul_reduce_scatter(
                A_q,
                B_q.t(),
                A_scale,
                mx,
                sw,
                B_scale,
                mx,
                sw,
                "sum",
                scatter_dim,
                scatter_dim,
                group_name,
                shape,
            )

        for context in test_contexts:
            with context():
                # Per-rank rows not a multiple of 128.
                _, A_q, A_scale = _mxfp8_quantize(
                    torch.randn(64, K, device=device_type)
                )
                with self.assertRaisesRegex(ValueError, "multiple of 128"):
                    all_gather(A_q, A_scale)
                rows = 64 * self.world_size
                _, A_q, A_scale = _mxfp8_quantize(
                    torch.randn(rows, K, device=device_type)
                )
                with self.assertRaisesRegex(ValueError, "multiple of 128"):
                    reduce_scatter(A_q, A_scale)

                # Scale of the wrong size.
                _, A_q, A_scale = _mxfp8_quantize(
                    torch.randn(256, K, device=device_type)
                )
                with self.assertRaisesRegex(ValueError, "expected"):
                    all_gather(A_q, A_scale[: A_scale.numel() // 2])

                # Scale that is not e8m0.
                with self.assertRaisesRegex(ValueError, "float8_e8m0fnu"):
                    all_gather(A_q, A_scale.view(torch.uint8))

                # Only the 32x4x4 layout can be gathered and sliced per rank.
                mn_k4 = SwizzleType.SWIZZLE_MN_K4.value
                with self.assertRaisesRegex(ValueError, "SWIZZLE_32_4_4"):
                    all_gather(A_q, A_scale, swizzle=mn_k4)

                # A 2-D shard gathered along its last dim takes the
                # last-gather-dim path, which must validate too.
                with self.assertRaisesRegex(ValueError, "along dim 0"):
                    all_gather(A_q, A_scale, gather_dim=1)

                # Non-leading gather/scatter dim reorders rows under the scale.
                rows = 128 * self.world_size
                _, A_q, A_scale = _mxfp8_quantize(
                    torch.randn(2 * rows, K, device=device_type)
                )
                with self.assertRaisesRegex(ValueError, "along dim 0"):
                    all_gather(A_q.view(2, rows, K), A_scale, gather_dim=1)
                with self.assertRaisesRegex(ValueError, "along dim 0"):
                    reduce_scatter(A_q.view(2, rows, K), A_scale, scatter_dim=1)

    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    @parametrize("dim", [0, 1, 2])
    def test_optimal_layout(self, dim: int) -> None:
        t = torch.rand(8, 64, 32, 16)

        x = restride_A_shard_for_fused_all_gather_matmul(t, dim)
        self.assertTrue(x.movedim(dim, 0).is_contiguous())
        self.assertTrue(torch.allclose(x, t))

        x = restride_A_for_fused_matmul_reduce_scatter(t, dim)
        self.assertTrue(x.movedim(dim, 0).is_contiguous())
        self.assertTrue(torch.allclose(x, t))


# A class of its own: a failure skips the rest of a MultiProcContinuousTest class, and AsyncTPTest must not suffer.
# Each FlyDSL call is checked for the branch it took and against the fallback.
@skipIf(not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch")
@lazy_skip_if(
    lambda: TEST_WITH_ROCM
    and isRocmArchAnyOf(MI350_ARCH)
    and getRocmVersion() < (10, 1),
    "symmetric memory hangs on MI350 CI runners before ROCm 10.1",
)
@instantiate_parametrized_tests
@requires_accelerator_p2p_access()
class FlyDSLAsyncTPTest(MultiProcContinuousTest):
    device = AsyncTPTest.device
    _init_process = AsyncTPTest._init_process
    _assert_matmul_accuracy = AsyncTPTest._assert_matmul_accuracy

    def _init_flydsl(self, tp: int | None = None) -> None:
        self._init_process()
        if self.world_size not in _fused_flydsl.WORLDS:
            self.skipTest(f"the FlyDSL kernels take TP {_fused_flydsl.WORLDS}")
        if tp is not None and self.world_size != tp:
            self.skipTest(f"needs {tp} ranks, one per GPU")

    def _fly_ag(self, A_shard, Bs, gather_dim, return_A, flydsl=True):
        with mock.patch.object(
            _fused_flydsl, "all_gather_matmul", wraps=_fused_flydsl.all_gather_matmul
        ) as fly:
            out = torch.ops.symm_mem.fused_all_gather_matmul(
                A_shard,
                Bs,
                gather_dim=gather_dim,
                group_name=dist.group.WORLD.group_name,
                return_A=return_A,
            )
        self.assertEqual(fly.call_count, int(flydsl), "FlyDSL branch")
        return out

    def _fly_check_ag(self, A_shard, Bs, gather_dim, ag, mm, return_A):
        ag0, mm0 = _fused_all_gather_matmul_fallback(
            A_shard, Bs, gather_dim, dist.group.WORLD.group_name
        )
        if return_A:
            torch.testing.assert_close(ag, ag0, rtol=0, atol=0)
            self.assertEqual(ag.stride(), ag0.stride())
        else:
            self.assertIsNone(ag)

        def rows(t):  # 2D [gathered rows, last dim]
            last = gather_dim == t.dim() - 1
            return (t if last else t.movedim(gather_dim, 0)).flatten(0, -2)

        for out, out0, B in zip(mm, mm0, Bs, strict=True):
            self.assertEqual(out.stride(), out0.stride())
            self._assert_matmul_accuracy(rows(out), rows(out0), rows(ag0), B)

    def _fly_ag_inputs(self, shape, gather_dim=0):
        m, k, n, lay = _FLY_AG_SHAPES[shape]
        lm = m // self.world_size
        if gather_dim == 0:
            A_shard = torch.rand(lm, k, dtype=torch.bfloat16, device=device_type)
        else:  # [2, lm / 2, K] restrided for the gather as the micro-pipeline pass does
            A_shard = restride_A_shard_for_fused_all_gather_matmul(
                torch.rand(2, lm // 2, k, dtype=torch.bfloat16, device=device_type), 1
            )
        return A_shard, _fly_weight(k, n, lay)

    @skip_if_lt_x_gpu(2)
    @parametrize("shape", list(_FLY_AG_SHAPES))
    @parametrize("return_A", [True, False])
    @parametrize("gather_dim", [0, 1])
    @skip_if_no_flydsl
    @mock.patch.dict(os.environ, {_FLY_ENV: "1"})
    def test_fused_all_gather_matmul_flydsl(
        self, shape: str, return_A: bool, gather_dim: int
    ) -> None:
        self._init_flydsl()
        A_shard, B = self._fly_ag_inputs(shape, gather_dim)
        ag, mm = self._fly_ag(A_shard, [B], gather_dim, return_A)
        self._fly_check_ag(A_shard, [B], gather_dim, ag, mm, return_A)

    def _fly_rs(self, A, B, scatter_dim, flydsl=True):
        with mock.patch.object(
            _fused_flydsl,
            "matmul_reduce_scatter",
            wraps=_fused_flydsl.matmul_reduce_scatter,
        ) as fly:
            out = torch.ops.symm_mem.fused_matmul_reduce_scatter(
                A, B, "sum", scatter_dim, dist.group.WORLD.group_name
            )
        self.assertEqual(fly.call_count, int(flydsl), "FlyDSL branch")
        return out

    def _fly_check_rs(self, A, B, scatter_dim, out):
        out0 = _fused_matmul_reduce_scatter_fallback(
            A, B, "sum", scatter_dim, dist.group.WORLD.group_name
        )
        # The stock path and the fallback sum fp32 partials in different orders.
        tol = {"rtol": 1e-5, "atol": 1e-3} if out0.dtype == torch.float32 else {}
        torch.testing.assert_close(out, out0, **tol)
        self.assertEqual(out.stride(), out0.stride())

    def _fly_rs_inputs(self, layout, scatter_dim=0):
        m, k, n, lay = _FLY_RS_SHAPES[layout][self.world_size]
        if scatter_dim == 0:
            A = torch.rand(m, k, dtype=torch.bfloat16, device=device_type)
        else:  # [2, M / 2, K] restrided for the scatter as the micro-pipeline pass does
            A = restride_A_for_fused_matmul_reduce_scatter(
                torch.rand(2, m // 2, k, dtype=torch.bfloat16, device=device_type), 1
            )
        return A, _fly_weight(k, n, lay)

    @skip_if_lt_x_gpu(2)
    @parametrize("layout", list(_FLY_RS_SHAPES))
    @parametrize("scatter_dim", [0, 1])
    @skip_if_no_flydsl
    @mock.patch.dict(os.environ, {_FLY_ENV: "1"})
    def test_fused_matmul_reduce_scatter_flydsl(
        self, layout: str, scatter_dim: int
    ) -> None:
        self._init_flydsl()
        A, B = self._fly_rs_inputs(layout, scatter_dim)
        self._fly_check_rs(A, B, scatter_dim, self._fly_rs(A, B, scatter_dim))

    # TP 4: these need 4 GPUs and FlyDSL (skipped without them). The distributed_4gpu job's --multigpu-min-gpus 3 filter
    # keeps the tests that declare skip_if_lt_x_gpu(>= 3), and the class runs one rank per visible GPU, so four there.
    @skip_if_lt_x_gpu(4)
    @skip_if_no_flydsl
    @mock.patch.dict(os.environ, {_FLY_ENV: "1"})
    def test_fused_all_gather_matmul_flydsl_tp4(self) -> None:
        self._init_flydsl(tp=4)
        A_shard, B = self._fly_ag_inputs("k384_n768_col")
        ag, mm = self._fly_ag(A_shard, [B], 0, True)
        self._fly_check_ag(A_shard, [B], 0, ag, mm, True)

    @skip_if_lt_x_gpu(4)
    @skip_if_no_flydsl
    @mock.patch.dict(os.environ, {_FLY_ENV: "1"})
    def test_fused_matmul_reduce_scatter_flydsl_tp4(self) -> None:
        self._init_flydsl(tp=4)
        A, B = self._fly_rs_inputs("col")
        self._fly_check_rs(A, B, 0, self._fly_rs(A, B, 0))

    @skip_if_lt_x_gpu(4)
    @skip_if_no_flydsl
    @mock.patch.dict(os.environ, {_FLY_ENV: "1"})
    def test_fused_flydsl_rowwise(self) -> None:
        self._check_flydsl_rowwise(use_compile=False)

    @skip_if_lt_x_gpu(4)
    @skip_if_no_flydsl
    def test_fused_flydsl_rowwise_agreement(self) -> None:
        self._init_flydsl()
        group = dist.new_group()
        device = torch.device("cuda", self.rank)
        try:
            with (
                mock.patch.object(
                    _fused_flydsl, "_available", return_value=self.rank != 0
                ),
                self.assertRaisesRegex(RuntimeError, "different states"),
            ):
                _fused_flydsl._group_capable(group, device)
            with mock.patch.object(_fused_flydsl, "_available", return_value=False):
                self.assertFalse(_fused_flydsl._group_capable(group, device))
        finally:
            dist.destroy_process_group(group)

    @skip_if_lt_x_gpu(4)
    @skip_if_no_flydsl
    def test_fused_flydsl_bf16_agreement(self) -> None:
        self._init_flydsl()
        A_shard, B = self._fly_ag_inputs("k384_n768_col")
        A, Br = self._fly_rs_inputs("col")
        for supported, args in (
            (_fused_flydsl.ag_supported, (A_shard, [B], 0)),
            (_fused_flydsl.rs_supported, (A, Br, "sum", 0)),
        ):
            group = dist.new_group()
            try:
                with (
                    mock.patch.object(
                        _fused_flydsl, "_available", return_value=self.rank != 0
                    ),
                    self.assertRaisesRegex(RuntimeError, "different states"),
                ):
                    supported(*args, group.group_name)
                # Without FlyDSL the stock path runs, also when a graph captures the group's first call.
                with (
                    mock.patch.object(_fused_flydsl, "_available", return_value=False),
                    mock.patch.object(
                        torch.cuda, "is_current_stream_capturing", return_value=True
                    ),
                ):
                    self.assertFalse(supported(*args, group.group_name))
            finally:
                dist.destroy_process_group(group)

    @skip_if_lt_x_gpu(4)
    @skip_if_no_flydsl
    @mock.patch.dict(os.environ, {_FLY_ENV: "1"})
    def test_fused_flydsl_width_agreement(self) -> None:
        """Ranks whose widths differ but pad alike raise, on a new state and on an existing one; the state stays usable,
        a graph may be a width's first call, and each width has its own barrier channel."""
        self._init_flydsl()
        m, tp, first = 8192, self.world_size, self.rank == 0

        def rand(rows, cols):
            return torch.rand(rows, cols, dtype=torch.bfloat16, device=device_type)

        def ag(k):
            A_shard, Bs = rand(m // tp, k), [_fly_weight(k, 1536, "col")]
            return A_shard, Bs, self._fly_ag(A_shard, Bs, 0, True)

        def rs(n, k=1408):
            A, B = rand(m, k), _fly_weight(k, n, "col")
            return A, B, self._fly_rs(A, B, 0)

        def check_ag(A_shard, Bs, out):
            self._fly_check_ag(A_shard, Bs, 0, *out, True)

        def check_rs(A, B, out):
            self._fly_check_rs(A, B, 0, out)

        for call, check, op, same, other in (
            (ag, check_ag, "ag", 1300, 1400),
            (rs, check_rs, "rs", 900, 1000),
        ):
            for _ in range(2):  # the first builds the state
                with self.assertRaisesRegex(RuntimeError, "different states"):
                    call(same if first else other)
            check(*call(same))
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = call(other)
            graph.replay()
            check(*captured)
            (st,) = (
                s
                for key, s in _fused_flydsl._states.items()
                if key[0] == op and s.k == 1408 and other in s.widths
            )
            self.assertEqual(st.widths, {same: 0, other: 1})
            real = type(st).__call__
            with mock.patch.object(
                type(st), "__call__", autospec=True, side_effect=real
            ) as spy:
                check(*call(same))
                check(*call(other))
            self.assertEqual([c.args[-1] for c in spy.call_args_list], [0, 1])
        # A reduce-scatter's K stays on its rank: the sum is right whatever the others pass.
        check_rs(*rs(1000, 1300 if first else 1400))

    @skip_if_lt_x_gpu(4)
    @skip_if_no_flydsl
    @mock.patch.dict(os.environ, {_FLY_ENV: "1"})
    @torch._inductor.config.patch(_micro_pipeline_tp=True)
    @fresh_cache()
    def test_fused_flydsl_rowwise_compile(self) -> None:
        self._check_flydsl_rowwise(use_compile=True)

    @skip_if_lt_x_gpu(4)
    @skip_if_no_flydsl
    @mock.patch.dict(os.environ, {_FLY_ENV: "1"})
    @parametrize("k,n_ag,n_rs", [(2048, 1280, 1024), (1200, 1328, 1872)])
    def test_fused_flydsl_fp8_random(self, k: int, n_ag: int, n_rs: int) -> None:
        """Random row-wise FP8 data, which differs along K: widths of whole tiles, and widths that are zero-padded.
        Eager, then replays of one CUDA graph with new inputs."""
        self._init_flydsl()
        tp, m = self.world_size, 8192
        lm, group, fp8 = m // tp, dist.group.WORLD.group_name, torch.float8_e4m3fn
        kind, plain = ScalingType.RowWise.value, SwizzleType.NO_SWIZZLE.value

        # Positive, so the relative errors of the bf16 outputs stay bounded.
        def quantized(rows):
            t = torch.rand(rows, k, device=device_type)
            scale = t.amax(-1, keepdim=True) / torch.finfo(fp8).max
            return (t / scale).to(fp8), scale

        a, sa = quantized(m)
        w, sw = quantized(max(n_ag, n_rs))
        inputs = (a, sa, w, sw)

        def run():
            full, (up,) = torch.ops.symm_mem.fused_all_gather_scaled_matmul(
                a[:lm],
                [w[:n_ag].t()],
                sa[:lm],
                kind,
                plain,
                [sw[:n_ag].t().contiguous()],
                kind,
                plain,
                0,
                group,
                [None],
                [torch.bfloat16],
                [False],
            )
            down = torch.ops.symm_mem.fused_scaled_matmul_reduce_scatter(
                a,
                w[:n_rs].t(),
                sa,
                kind,
                plain,
                sw[:n_rs].t().contiguous(),
                kind,
                plain,
                "sum",
                0,
                0,
                group,
                [m, n_rs],
                out_dtype=torch.bfloat16,
            )
            return full, up, down

        def check(full, up, down):
            data = torch.empty_like(a, dtype=torch.uint8)
            scales = torch.empty_like(sa)
            dist.all_gather_into_tensor(data, a[:lm].view(torch.uint8))
            dist.all_gather_into_tensor(scales, sa[:lm])
            self.assertEqual(full.view(torch.uint8), data, exact_stride=True)

            def mm(x, sx, n):
                return torch._scaled_mm(
                    x, w[:n].t(), sx, sw[:n].t(), out_dtype=torch.bfloat16
                )

            expected = mm(data.view(fp8), scales, n_ag)
            self.assertEqual(up.stride(), expected.stride())
            torch.testing.assert_close(up, expected, rtol=0.02, atol=0)
            reduced = torch.empty_like(down)
            dist.reduce_scatter_tensor(reduced, mm(a, sa, n_rs))
            self.assertEqual(down.stride(), reduced.stride())
            torch.testing.assert_close(down, reduced, rtol=0.02, atol=0)

        with (
            mock.patch.object(
                _fused_flydsl, "_ag_2d", wraps=_fused_flydsl._ag_2d
            ) as ag,
            mock.patch.object(
                _fused_flydsl, "_rs_2d", wraps=_fused_flydsl._rs_2d
            ) as rs,
        ):
            check(*run())
            self.assertEqual((ag.call_count, rs.call_count), (1, 1))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = run()
        for _ in range(3):
            fresh = (*quantized(m), *quantized(w.size(0)))
            for old, new in zip(inputs, fresh, strict=True):
                old.copy_(new)
            graph.replay()
            check(*captured)

    @skip_if_lt_x_gpu(4)
    @skip_if_no_flydsl
    @parametrize("flydsl", [False, True])
    @parametrize("kind", ["RowWise", "TensorWise"])
    def test_fused_flydsl_fp8_width_errors(self, flydsl: bool, kind: str) -> None:
        """FP8 widths the stock path rejects raise its error with and without the env var."""
        self._init_flydsl()
        m, group, fp8 = 8192, dist.group.WORLD.group_name, torch.float8_e4m3fn
        scaling, plain = getattr(ScalingType, kind).value, SwizzleType.NO_SWIZZLE.value

        def ones(*shape, dtype=torch.float32):
            return torch.ones(*shape, device=device_type).to(dtype)

        def scales(rows, n):
            return (
                (ones(rows, 1), ones(1, n)) if kind == "RowWise" else (ones(1), ones(1))
            )

        with mock.patch.dict(os.environ):
            os.environ.pop(_FLY_ENV, None)
            if flydsl:
                os.environ[_FLY_ENV] = "1"
            for k, n in ((1208, 1280), (1280, 1272)):
                lm, b = m // self.world_size, ones(n, k, dtype=fp8).t()
                sa, sb = scales(lm, n)
                with self.assertRaisesRegex(ValueError, "divisible by 16"):
                    torch.ops.symm_mem.fused_all_gather_scaled_matmul(
                        ones(lm, k, dtype=fp8),
                        [b],
                        sa,
                        scaling,
                        plain,
                        [sb],
                        scaling,
                        plain,
                        0,
                        group,
                        [None],
                        [torch.bfloat16],
                        [False],
                    )
                sa, sb = scales(m, n)
                with self.assertRaisesRegex(ValueError, "divisible by 16"):
                    torch.ops.symm_mem.fused_scaled_matmul_reduce_scatter(
                        ones(m, k, dtype=fp8),
                        b,
                        sa,
                        scaling,
                        plain,
                        sb,
                        scaling,
                        plain,
                        "sum",
                        0,
                        0,
                        group,
                        [m, n],
                        out_dtype=torch.bfloat16,
                    )

    def _check_flydsl_rowwise(self, *, use_compile: bool) -> None:
        self._init_flydsl()
        tp = self.world_size
        group = dist.group.WORLD.group_name
        m, k, n = 8192, 256, 1280
        lm = m // tp
        rows = torch.arange(m, device=device_type)
        cols = torch.arange(n, device=device_type)
        dtype = torch.float8_e4m3fn
        a = ((rows + self.rank) % 3 - 1)[:, None].expand(m, k).contiguous().to(dtype)
        b = (cols % 3 - 1)[:, None].expand(n, k).contiguous().to(dtype).t()
        sa = ((rows // 128 % 4 + self.rank + 1).float() / 16)[:, None]
        sb = ((cols // 128 % 3 + self.rank + 1).float() / 16)[None, :]

        def run(sa, sb):
            kind = (
                ScalingType.TensorWise if sa.numel() == 1 else ScalingType.RowWise
            ).value
            plain = SwizzleType.NO_SWIZZLE.value
            full, (up,) = torch.ops.symm_mem.fused_all_gather_scaled_matmul(
                a[:lm],
                [b],
                sa[:lm] if sa.numel() != 1 else sa,
                kind,
                plain,
                [sb],
                kind,
                plain,
                0,
                group,
                [None],
                [torch.bfloat16],
                [False],
            )
            down = torch.ops.symm_mem.fused_scaled_matmul_reduce_scatter(
                a,
                b[:, :1024],
                sa,
                kind,
                plain,
                sb[:, :1024] if sb.numel() != 1 else sb,
                kind,
                plain,
                "sum",
                0,
                0,
                group,
                [m, 1024],
                out_dtype=torch.bfloat16,
            )
            return full, up, down

        def check(result, sa, sb):
            full, up, down = result
            tensorwise = sa.numel() == 1
            sa = sa.expand(m, 1).contiguous()
            sb = sb.expand(1, n).contiguous()
            data = torch.empty_like(a, dtype=torch.uint8)
            scales = sa if tensorwise else torch.empty_like(sa)
            dist.all_gather_into_tensor(data, a[:lm].view(torch.uint8))
            if not tensorwise:
                dist.all_gather_into_tensor(scales, sa[:lm])
            self.assertEqual(full.view(torch.uint8), data)
            expected = torch._scaled_mm(
                data.view(dtype), b, scales, sb, out_dtype=torch.bfloat16
            )
            self.assertEqual(up, expected, exact_stride=True)
            partial = torch._scaled_mm(
                a, b[:, :1024], sa, sb[:, :1024], out_dtype=torch.bfloat16
            )
            reduced = torch.empty_like(down)
            dist.reduce_scatter_tensor(reduced, partial)
            torch.testing.assert_close(down, reduced, rtol=0.02, atol=0)

        if use_compile:

            def functional(sa, sb):
                full = all_gather_single(a[:lm], 0, group)
                scales = all_gather_single(sa[:lm], 0, group)
                up = torch._scaled_mm(full, b, scales, sb, out_dtype=torch.bfloat16)
                partial = torch._scaled_mm(
                    a, b[:, :1024], sa, sb[:, :1024], out_dtype=torch.bfloat16
                )
                return full, up, reduce_scatter_single(partial, "sum", 0, group)

            for fn, fly_ag in ((run, True), (functional, False)):
                compiled = torch.compile(fn, fullgraph=True)
                with (
                    mock.patch.object(
                        _fused_flydsl, "_ag_2d", wraps=_fused_flydsl._ag_2d
                    ) as ag,
                    mock.patch.object(
                        _fused_flydsl, "_rs_2d", wraps=_fused_flydsl._rs_2d
                    ) as rs,
                    mock.patch.object(
                        symm_mem,
                        "_fused_all_gather_matmul_impl",
                        wraps=symm_mem._fused_all_gather_matmul_impl,
                    ) as stock_ag,
                ):
                    code = run_and_get_triton_code(compiled, sa, sb)
                self.assertIn("fused_all_gather_scaled_matmul", code)
                self.assertIn("fused_scaled_matmul_reduce_scatter", code)
                # A separate scale gather gives the fused op replicated scales.
                self.assertEqual(ag.call_count, int(fly_ag))
                self.assertEqual(stock_ag.call_count, int(not fly_ag))
                self.assertEqual(rs.call_count, 1)
                check(compiled(sa * 2, sb * 2), sa * 2, sb * 2)
            return

        with (
            mock.patch.object(
                _fused_flydsl, "_ag_2d", wraps=_fused_flydsl._ag_2d
            ) as ag,
            mock.patch.object(
                _fused_flydsl, "_rs_2d", wraps=_fused_flydsl._rs_2d
            ) as rs,
        ):
            first = run(sa, sb)
            self.assertEqual((ag.call_count, rs.call_count), (1, 1))
        check(first, sa, sb)
        check(run(sa * 2, sb * 2), sa * 2, sb * 2)
        # A tensor-wise scale is not gathered: each rank applies its own to every row, as the stock path does.
        scalar_a = torch.tensor((self.rank + 1) / 16, device=device_type)
        scalar_b = sb[:, :1].clone()
        with (
            mock.patch.object(
                symm_mem, "_fused_all_gather_matmul_impl", side_effect=AssertionError
            ),
            mock.patch.object(
                symm_mem,
                "_fused_scaled_matmul_reduce_scatter_impl",
                side_effect=AssertionError,
            ),
        ):
            check(run(scalar_a, scalar_b), scalar_a, scalar_b)
        scalar_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(scalar_graph):
            scalar_result = run(scalar_a, scalar_b)
        scalar_a.mul_(2)
        scalar_b.mul_(0.25)
        scalar_graph.replay()
        check(scalar_result, scalar_a, scalar_b)
        # Only one rank needs alignment copies. This must not change dispatch.
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            offset = int(self.rank == 0)
            sa2 = torch.empty(m + offset, device=device_type)[offset:, None]
            sb2 = torch.empty(n + offset, device=device_type)[None, offset:]
            result = run(sa2.copy_(sa), sb2.copy_(sb))
        torch.cuda.current_stream().wait_stream(stream)
        check(result, sa, sb)
        check(first, sa, sb)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = run(sa, sb)
        for i in range(3):
            sa.add_(0.125)
            sb.mul_(0.5)
            if i == 2:
                a.copy_(a.float().neg_())
            graph.replay()
            check(captured, sa, sb)

    @skip_if_lt_x_gpu(2)
    @skip_if_no_flydsl
    @mock.patch.dict(os.environ, {_FLY_ENV: "1"})
    def test_fused_flydsl_multi_b(self) -> None:
        """q / k / v-shaped Bs in one call, as the micro-pipeline pass sends them, q's anywhere in the list."""
        self._init_flydsl()
        for gather_dim, return_A, ns in (
            (0, True, (512, 128, 128)),
            (1, True, (128, 512, 128)),
            (1, False, (128, 128, 512)),
        ):
            Bs = [_fly_weight(384, n, "col") for n in ns]
            A_shard, _ = self._fly_ag_inputs("k384_n768_col", gather_dim)
            ag, mm = self._fly_ag(A_shard, Bs, gather_dim, return_A)
            self._fly_check_ag(A_shard, Bs, gather_dim, ag, mm, return_A)

    @skip_if_lt_x_gpu(2)
    @skip_if_no_flydsl
    @mock.patch.dict(os.environ, {_FLY_ENV: "1"})
    def test_fused_flydsl_repeated_calls(self) -> None:
        """Calls on one state reuse its staging (AG: call 3 writes call 1's half) and accumulate its epoch, flags and
        counters; a misaligned A (alignment can differ between ranks) is admitted and copied before the kernel."""
        self._init_flydsl()
        A_shard, B = self._fly_ag_inputs("k1152_n1280_row")
        A, Br = self._fly_rs_inputs("row")
        for i in range(4):
            A_shard.copy_(torch.rand_like(A_shard))
            ag, mm = self._fly_ag(A_shard, [B], 0, i % 2 == 0)
            self._fly_check_ag(A_shard, [B], 0, ag, mm, i % 2 == 0)
            A.copy_(torch.rand_like(A))
            self._fly_check_rs(A, Br, 0, self._fly_rs(A, Br, 0))

        def misaligned(t):
            buf = torch.empty(t.numel() + 4, dtype=t.dtype, device=device_type)
            off = 1 + self.rank % 4
            moved = buf[off : off + t.numel()].view_as(t).copy_(t)
            self.assertNotEqual(moved.data_ptr() % 16, 0)
            return moved

        A_shard, A = misaligned(A_shard), misaligned(A)
        ag, mm = self._fly_ag(A_shard, [B], 0, True)
        self._fly_check_ag(A_shard, [B], 0, ag, mm, True)
        self._fly_check_rs(A, Br, 0, self._fly_rs(A, Br, 0))

    @skip_if_lt_x_gpu(2)
    @skip_if_no_flydsl
    @mock.patch.dict(os.environ, {_FLY_ENV: "1"})
    @parametrize(
        "ag_shape,rs_shape", [("k384_n768_col", "col"), ("k448_n712_col", "col_padded")]
    )
    def test_fused_flydsl_graph_capture(self, ag_shape: str, rs_shape: str) -> None:
        """One eager call per op builds the states; then both ops in one CUDA graph, replayed with new inputs."""
        self._init_flydsl()
        A_shard, B = self._fly_ag_inputs(ag_shape, 1)
        A, Br = self._fly_rs_inputs(rs_shape, 1)
        self._fly_ag(A_shard, [B], 1, True)
        self._fly_rs(A, Br, 1)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            ag, mm = self._fly_ag(A_shard, [B], 1, True)
            out = self._fly_rs(A, Br, 1)
        for _ in range(3):
            for t in (A_shard, B, A, Br):
                t.copy_(torch.rand_like(t))
            graph.replay()
            torch.cuda.synchronize()
            self._fly_check_ag(A_shard, [B], 1, ag, mm, True)
            self._fly_check_rs(A, Br, 1, out)

    @skip_if_lt_x_gpu(2)
    @skip_if_no_flydsl
    @mock.patch.dict(os.environ, {_FLY_ENV: "1"})
    def test_fused_flydsl_two_streams(self) -> None:
        """Two calls on one state, the second on another stream: _order_streams orders the second after the first."""
        self._init_flydsl()
        A_shard, B = self._fly_ag_inputs("k384_n768_col")
        A_shard2 = torch.rand_like(A_shard)
        ag, mm = self._fly_ag(A_shard, [B], 0, True)
        with torch.cuda.stream(torch.cuda.Stream()):
            ag2, mm2 = self._fly_ag(A_shard2, [B], 0, True)
        torch.cuda.synchronize()
        self._fly_check_ag(A_shard, [B], 0, ag, mm, True)
        self._fly_check_ag(A_shard2, [B], 0, ag2, mm2, True)
        A, Br = self._fly_rs_inputs("col")
        A2 = torch.rand_like(A)
        out = self._fly_rs(A, Br, 0)
        with torch.cuda.stream(torch.cuda.Stream()):
            out2 = self._fly_rs(A2, Br, 0)
        torch.cuda.synchronize()
        self._fly_check_rs(A, Br, 0, out)
        self._fly_check_rs(A2, Br, 0, out2)

    @skip_if_lt_x_gpu(2)
    @skip_if_no_flydsl
    @mock.patch.dict(os.environ, {_FLY_ENV: "1"})
    def test_fused_flydsl_fall_through(self) -> None:
        """Calls the predicates reject take the next branch: fp32, K 64, N above AG_MAX_N, an ND operand not
        restrided for its gather / scatter dim, a last-dim gather (fp32: the stock path sums K per rank) or scatter;
        and test mode. The tensors the stock path moves between ranks stay under 1 MiB (a peer copy_ of that size
        segfaults on ROCm 10.1): the AG K 64 one has valid rows (64 columns), the others fail whatever their rows."""
        self._init_flydsl()
        m, k, n, lay = _FLY_AG_SHAPES["k384_n768_col"]
        lm, f32, max_n = m // self.world_size, torch.float32, _fused_flydsl.AG_MAX_N

        def r(*shape, dtype=torch.bfloat16):
            return torch.rand(*shape, dtype=dtype, device=device_type)

        for A_shard, B, dim in (
            (r(256, k, dtype=f32), r(k, n, dtype=f32), 0),
            (r(lm, 64), _fly_weight(64, n, lay), 0),
            (r(256, k), _fly_weight(k, max_n + 256, lay), 0),
            (r(2, 128, k), _fly_weight(k, n, lay), 1),
            (r(256, k // self.world_size, dtype=f32), r(k, n, dtype=f32), 1),
        ):
            ag, mm = self._fly_ag(A_shard, [B], dim, True, flydsl=False)
            self._fly_check_ag(A_shard, [B], dim, ag, mm, True)
        m, k, n, lay = _FLY_RS_SHAPES["col"][self.world_size]
        for A, B, dim in (
            (r(256, k, dtype=f32), r(k, n, dtype=f32), 0),
            (r(2, 128, k), _fly_weight(k, n, lay), 1),
            (r(256, k), _fly_weight(k, n, lay), 1),
        ):
            self._fly_check_rs(A, B, dim, self._fly_rs(A, B, dim, flydsl=False))
        A_shard, B = self._fly_ag_inputs("k384_n768_col")
        A, Br = self._fly_rs_inputs("col")
        with _test_mode():
            ag, mm = self._fly_ag(A_shard, [B], 0, True, flydsl=False)
            out = self._fly_rs(A, Br, 0, flydsl=False)
        self._fly_check_ag(A_shard, [B], 0, ag, mm, True)
        self._fly_check_rs(A, Br, 0, out)

    @skip_if_lt_x_gpu(2)
    @skip_if_no_flydsl
    @mock.patch.dict(os.environ, {_FLY_ENV: "1"})
    def test_fused_flydsl_forced_tile(self) -> None:
        """The TP 2 CI shapes never pick the 128x256 all-gather tile on their own. Each forced tile builds the state of
        this call, compiled with that tile height, and matches; the two tiles' results are bit-identical."""
        self._init_flydsl()
        real_tile, picked = _fused_flydsl._ag_tile, []

        def spy(*args):
            picked.append(real_tile(*args))
            return picked[-1]

        for shape in ("k384_n768_col", "k1152_n1280_row"):
            _, k, n, lay = _FLY_AG_SHAPES[shape]
            A_shard, B = self._fly_ag_inputs(shape)
            outs = []
            for tile in _fused_flydsl.TILES:
                picked.clear()
                with (
                    mock.patch.dict(os.environ, {_fused_flydsl.TILE_ENV: tile}),
                    mock.patch.object(_fused_flydsl, "_ag_tile", spy),
                ):
                    ag, mm = self._fly_ag(A_shard, [B], 0, True)
                self._fly_check_ag(A_shard, [B], 0, ag, mm, True)
                self.assertEqual(picked, [tile])
                # ("ag", K, N, output columns, TP, B column-major, rows per rank, group, device, tile, dtype)
                key = (
                    "ag",
                    k,
                    n,
                    n,
                    self.world_size,
                    lay == "col",
                    A_shard.shape[0],
                    dist.group.WORLD.group_name,
                    A_shard.device.index,
                    tile,
                    A_shard.dtype,
                )
                st = _fused_flydsl._states[key]
                self.assertEqual(st.prm.block_m, int(tile.split("x")[0]), tile)
                outs.append((ag, mm[0]))
            for what, x, y in zip(("gathered A", "matmul"), *outs, strict=True):
                self.assertTrue(torch.equal(x, y), f"{shape}: {what} differs")

    @skip_if_lt_x_gpu(2)
    @skip_if_no_flydsl
    @mock.patch.dict(os.environ, {_FLY_ENV: "1"})
    @torch._inductor.config.patch(_micro_pipeline_tp=True)
    @fresh_cache()
    def test_fused_flydsl_micro_pipeline_tp(self) -> None:
        """A sequence-parallel block with separate q / k / v under the micro-pipeline pass: the fused ops it emits
        (3D, gather / scatter dim 1, several Bs) take the FlyDSL branches."""
        self._init_flydsl()
        group_name = dist.group.WORLD.group_name

        # Positive, so bf16 relative errors stay bounded through the block.
        def rand(*shape):
            return torch.rand(*shape, dtype=torch.bfloat16, device=device_type) / 32

        x = rand(2, 8192 // self.world_size, 1024) * 32
        wq, wk, wv, wo = (
            rand(512, 1024),
            rand(128, 1024),
            rand(128, 1024),
            rand(1024, 512),
        )

        def block(x, wq, wk, wv, wo):
            x = all_gather_tensor(x, 1, group_name)
            h = (x @ wq.t()) * (x @ wk.t() + x @ wv.t()).repeat(1, 1, 4)
            return reduce_scatter_tensor(h @ wo.t(), "sum", 1, group_name)

        args = (x, wq, wk, wv, wo)
        compiled = torch.compile(block, fullgraph=True)
        with (
            mock.patch.object(
                _fused_flydsl,
                "all_gather_matmul",
                wraps=_fused_flydsl.all_gather_matmul,
            ) as ag_fly,
            mock.patch.object(
                _fused_flydsl,
                "matmul_reduce_scatter",
                wraps=_fused_flydsl.matmul_reduce_scatter,
            ) as rs_fly,
        ):
            code = run_and_get_triton_code(compiled, *args)
        self.assertIn("fused_all_gather_matmul", code)
        self.assertIn("fused_matmul_reduce_scatter", code)
        self.assertGreater(ag_fly.call_count, 0, "FlyDSL AG")
        self.assertGreater(rs_fly.call_count, 0, "FlyDSL RS")
        torch.testing.assert_close(compiled(*args), block(*args), rtol=4e-2, atol=1e-2)


class FlyDSLAsyncTPPredicateTest(TestCase):
    """_fused_flydsl's predicates at every TP on meta tensors (no GPU, no FlyDSL), and its host-side helpers."""

    def test_rowwise_predicate(self) -> None:
        def meta(*shape, dtype=torch.float32):
            return torch.empty(*shape, dtype=dtype, device="meta")

        ok = _fused_flydsl._scaled_meta
        fp8 = torch.float8_e4m3fn
        for tp in (4, 8):
            for ag, widths in ((True, (12288, 32768, 90112)), (False, (8192,))):
                for width in widths:
                    m = 262144 // tp if ag else 262144
                    n = width // tp if ag else width
                    k = 8192 if ag else 40960 // tp
                    a, b = meta(m, k, dtype=fp8), meta(n, k, dtype=fp8).t()
                    sa, sb = meta(m, 1), meta(1, n)
                    self.assertTrue(ok(a, b, sa, sb, tp, rowwise=True, ag=ag))
                    self.assertEqual(
                        ok(a, b, meta(1), meta(1), tp, rowwise=False, ag=ag),
                        not (ag and tp == 4 and width == 90112),
                    )
                    # Mixed or mislabelled scales are not a valid recipe.
                    for x, y, rowwise in (
                        (sa, meta(1), True),
                        (meta(1), sb, False),
                        (sa, sb, False),
                        (meta(1, 1), meta(1, 1), True),
                    ):
                        self.assertFalse(ok(a, b, x, y, tp, rowwise=rowwise, ag=ag))
                    for args in (
                        (a, b, sa, sb, 2),
                        (a, b.contiguous(), sa, sb, tp),
                        (a, b, meta(m * tp, 1), sb, tp),
                        (a, b, sa, sb[:, :-1], tp),
                        (a, b, sa.half(), sb, tp),
                        (a, b, meta(2), meta(1), tp),
                        (a.bfloat16(), b, sa, sb, tp),
                    ):
                        self.assertFalse(ok(*args, rowwise=True, ag=ag))

    def test_fp8_ag_local_width(self) -> None:
        fp8 = torch.float8_e4m3fn
        with torch.device("meta"):
            scalar = torch.empty(())
            for tp in (4, 8):
                rows = 32768 // tp
                sa = torch.empty(rows, 1)
                # Local N, independent of TP. Check both sides of each cap.
                for k, n, row, tensor in (
                    (8192, 7168, True, True),
                    (8192, 7296, True, False),  # padded to 7424 columns
                    (8192, 16384, True, True),
                    (8192, 16640, True, False),
                    (8192, 24576, True, False),
                    (8192, 24832, False, False),
                    (2048, 12288, True, True),
                    (2048, 12544, True, False),
                    (2048, 16384, True, False),
                    (2048, 16640, False, False),
                ):
                    a = torch.empty(rows, k, dtype=fp8)
                    b = torch.empty(n, k, dtype=fp8).t()
                    sb = torch.empty(1, n)
                    for x, y, rowwise, expected in (
                        (sa, sb, True, row),
                        (scalar, scalar, False, tensor),
                    ):
                        self.assertEqual(
                            _fused_flydsl._scaled_meta(
                                a, b, x, y, tp, rowwise=rowwise, ag=True
                            ),
                            expected,
                        )

    def test_padding(self) -> None:
        padded, fp8 = _fused_flydsl._padded, torch.float8_e4m3fn
        for k, n, w, ag, want, want_bf16 in (
            (6272, 17248, 4, True, (6400, 17408), (6272, 17408)),
            (3920, 6272, 8, False, (4096, 7168), (3968, 7168)),  # N % 1024
            (7840, 6272, 4, False, (7936, 6400), (7936, 6400)),
            (8192, 8192, 8, False, (8192, 8192), (8192, 8192)),
            (512, 128, 8, True, (512, 128), (512, 128)),  # twice the work
        ):
            self.assertEqual(padded(k, n, w, ag=ag, fp8=True), want)
            self.assertEqual(padded(k, n, w, ag=ag, fp8=False), want_bf16)
        with torch.device("meta"):
            for tp in (4, 8):
                for ag, k, n, row, tensor in (
                    (True, 1200, 1328, True, False),
                    (True, 1280, 1536, True, True),
                    # K % 16 and N % 16: the stock path raises.
                    (True, 1208, 1328, False, False),
                    (True, 1200, 1336, False, False),
                    (True, 1280, 1528, False, False),
                    (False, 1208, 1872, False, False),
                    (False, 1200, 1880, False, False),
                    (True, 1200, 128, False, False),
                    (False, 1200, 1872, True, True),
                    (False, 1200, 128, False, False),
                ):
                    rows = 8192 // tp if ag else 8192
                    a = torch.empty(rows, k, dtype=fp8)
                    b = torch.empty(n, k, dtype=fp8).t()
                    scalar = torch.empty(())
                    for sa, sb, rowwise, want in (
                        (torch.empty(rows, 1), torch.empty(1, n), True, row),
                        (scalar, scalar, False, tensor),
                    ):
                        got = _fused_flydsl._scaled_meta(
                            a, b, sa, sb, tp, rowwise=rowwise, ag=ag
                        )
                        self.assertEqual(got, want, f"TP {tp}: AG {ag} K {k} N {n}")
        # NaN for what _pad leaves uninitialized.
        nans = mock.patch.object(
            torch.Tensor, "new_empty", lambda _, *shape: torch.full(shape, math.nan)
        )
        for t, shape in itertools.product(
            (torch.rand(3, 5), torch.rand(5, 3).t()), ((4, 8), (3, 8), (4, 5))
        ):
            with nans:
                p = _fused_flydsl._pad(t, *shape)
            self.assertEqual(p.shape, shape)
            self.assertEqual(p.stride(1) == 1, t.stride(1) == 1)
            self.assertEqual(p[:3, :5], t)
            self.assertEqual(p.sum(), t.sum())
            self.assertIs(_fused_flydsl._pad(t, 3, 5), t)

    def test_fp8_size_limits(self) -> None:
        fp8 = torch.float8_e4m3fn
        with torch.device("meta"):
            for tp in (4, 8):
                for ag, k, n, admitted in (
                    (True, 16384, 4608, True),
                    (True, 16640, 4608, False),
                    (False, 16384, 16384, True),
                    (False, 16640, 16384, False),
                    (False, 4096, 17408, False),
                ):
                    a = torch.empty(65536 // tp if ag else 65536, k, dtype=fp8)
                    b = torch.empty(n, k, dtype=fp8).t()
                    got = _fused_flydsl._scaled_meta(
                        a,
                        b,
                        torch.empty(a.size(0), 1),
                        torch.empty(1, n),
                        tp,
                        rowwise=True,
                        ag=ag,
                    )
                    self.assertEqual(got, admitted, f"TP {tp}: AG {ag} K {k} N {n}")

    def test_rowwise_fallback(self) -> None:
        t = torch.empty(2, 2)
        rowwise, plain = ScalingType.RowWise.value, SwizzleType.NO_SWIZZLE.value
        recipe = dict(
            scaling_type_a=rowwise,
            swizzle_type_a=plain,
            scaling_type_b=rowwise,
            swizzle_type_b=plain,
        )
        tensorwise_b = dict(scaling_type_b=ScalingType.TensorWise.value)
        mxfp8 = dict(
            scaling_type_a=ScalingType.BlockWise1x32.value,
            swizzle_type_a=SwizzleType.SWIZZLE_32_4_4.value,
            scaling_type_b=ScalingType.BlockWise1x32.value,
            swizzle_type_b=SwizzleType.SWIZZLE_32_4_4.value,
        )
        ag = recipe | dict(
            gather_dim=0,
            group_name="g",
            biases=[None],
            out_dtypes=[torch.bfloat16],
            use_fast_accum=[False],
        )
        rs = recipe | dict(
            reduce_op="sum",
            orig_scatter_dim=0,
            scatter_dim_after_maybe_reshape=0,
            group_name="g",
            output_shape=[2, 2],
            out_dtype=torch.bfloat16,
        )
        with (
            mock.patch.object(symm_mem, "_flydsl_async_tp_enabled", return_value=True),
            mock.patch.object(_fused_flydsl, "scaled_supported") as gate,
            mock.patch.object(
                symm_mem, "_fused_all_gather_matmul_impl", return_value=(t, [t])
            ) as stock_ag,
            mock.patch.object(
                symm_mem, "_fused_scaled_matmul_reduce_scatter_impl", return_value=t
            ) as stock_rs,
        ):
            for change in (
                dict(gather_dim=1),
                dict(biases=[t]),
                tensorwise_b,
                mxfp8,
                dict(out_dtypes=[None]),
                dict(use_fast_accum=[True]),
            ):
                symm_mem._fused_all_gather_scaled_matmul(
                    t, [t], t, B_scales=[t], **(ag | change)
                )
            with self.assertRaisesRegex(ValueError, "biases"):
                symm_mem._fused_all_gather_scaled_matmul(
                    t, [t, t], t, B_scales=[t, t], **ag
                )
            for change in (
                dict(reduce_op="avg"),
                dict(orig_scatter_dim=1),
                dict(bias=t),
                tensorwise_b,
                mxfp8,
                dict(out_dtype=None),
                dict(output_shape=[1, 2, 2]),
                dict(scatter_dim_after_maybe_reshape=1),
                dict(use_fast_accum=True),
            ):
                symm_mem._fused_scaled_matmul_reduce_scatter(
                    t, t, t, B_scale=t, **(rs | change)
                )
            gate.assert_not_called()
            self.assertEqual(stock_ag.call_count, 6)
            self.assertEqual(stock_rs.call_count, 9)

    def test_fused_flydsl_off_without_env(self) -> None:
        """Off without TORCH_SYMM_MEM_ENABLE_FLYDSL_ASYNC_TP or with TORCH_DISABLE_NATIVE_JIT=1, the predicates aside."""
        ag_gate = symm_mem._should_use_flydsl_all_gather_matmul
        rs_gate = symm_mem._should_use_flydsl_matmul_reduce_scatter
        t = torch.empty(0)
        with (
            mock.patch.object(torch.version, "hip", "7.0"),
            mock.patch.object(_fused_flydsl, "ag_supported", return_value=True),
            mock.patch.object(_fused_flydsl, "rs_supported", return_value=True),
        ):
            for env, on in (
                ({}, False),
                ({_FLY_ENV: "1"}, True),
                ({_FLY_ENV: "1", "TORCH_DISABLE_NATIVE_JIT": "1"}, False),
            ):
                with mock.patch.dict(os.environ, env, clear=True):
                    self.assertEqual(ag_gate(t, [], 0, "g"), on, env)
                    self.assertEqual(rs_gate(t, t, "sum", 0, "g"), on, env)

    def test_ag_predicate(self) -> None:
        def meta(*shape, dtype=torch.bfloat16):
            return torch.empty(*shape, dtype=dtype, device="meta")

        def wt(k, n, lay="col"):
            return _fly_weight(k, n, lay, "meta")

        ok, max_n, k, n = _fused_flydsl._ag_meta, _fused_flydsl.AG_MAX_N, 384, 768
        for w in (2, 4, 8):
            lm = 8192 // w
            A, B = meta(lm, k), wt(k, n)
            # [2, lm / 2, K], restrided for gather dim 1
            A3 = meta(lm // 2, 2, k).movedim(0, 1)
            self.assertEqual(ok(A, [B], 0, w), (k, n, True, 0), f"TP {w}")
            self.assertEqual(ok(A3, [wt(k, n, "row")], 1, w), (k, n, False, 0))
            # Zero-padded to 512 x 768; the call keeps its own K and N.
            got = ok(meta(lm, 448), [wt(448, 712)], 0, w)
            self.assertEqual(got, (448, 712, True, 0), f"TP {w}")
            for what, args in (
                ("fp32", (meta(lm, k, dtype=torch.float32), [B], 0)),
                ("no B", (A, [], 0)),
                ("K padded to twice", (meta(lm, 64), [wt(64, n)], 0)),
                ("N % 8", (A, [wt(k, n - 4)], 0)),
                ("M 0", (meta(0, k), [B], 0)),
                ("N 0", (A, [wt(k, 0)], 0)),
                ("K 0", (meta(lm, 0), [wt(0, n, "row")], 0)),
                (
                    "B on another device",
                    (A, [torch.empty(k, n, dtype=torch.bfloat16)], 0),
                ),
                ("A not contiguous", (meta(k, lm).t(), [B], 0)),
                ("ND not restrided", (meta(2, lm // 2, k), [B], 1)),
                ("last-dim gather", (A, [B], 1)),
            ):
                self.assertIsNone(ok(*args, w), f"TP {w}: {what}")
            self.assertIsNone(ok(A, [B], 0, 3), "TP 3")
            for cols, admitted in ((max_n, True), (max_n + 256, False)):
                got = ok(A, [wt(k, cols)], 0, w) is not None
                self.assertEqual(got, admitted, f"TP {w}: N {cols}")
            # Several Bs -> (N, index) of the kernel's B, the widest admitted; AG_MAX_N bounds their total N.
            for ns, want in (
                ((1024, 128, 128), (1024, 0)),  # TP 8 qkv
                ((128, 512, 128), (512, 1)),  # q in the middle
                ((3584, 3584), (3584, 0)),  # TP 8 gate-up
                ((14336, 14336), None),  # TP 2 gate-up: 28672 in total
                ((128, 128, 128), None),  # none admissible alone
            ):
                got = ok(A, [wt(k, c) for c in ns], 0, w)
                self.assertEqual(got and (got[1], got[3]), want, f"TP {w}: {ns}")
            got = ok(A, [wt(k, 128, "row"), wt(k, 512)], 0, w)
            self.assertEqual(got, (k, 512, True, 1), f"TP {w}: mixed layouts")
            # 32-bit bounds: the gathered A and the output are addressed per tile, so 4 GiB of output is fine; B
            # (one descriptor over K x N) and the shard (_stage3's int32 offsets) are rejected at 4 GiB.
            rows = 2**32 // (2 * 16384)
            self.assertIsNotNone(ok(meta(rows // w, 128), [wt(128, 16384)], 0, w))
            for kk, admitted in ((2**17 - 128, True), (2**17, False)):
                got = ok(meta(8192 // w, kk), [wt(kk, 16384)], 0, w) is not None
                self.assertEqual(got, admitted, f"TP {w}: B {kk} x 16384")
            for rows, admitted in ((2**23, True), (2**24, False)):
                got = ok(meta(rows, 128), [wt(128, n)], 0, w) is not None
                self.assertEqual(got, admitted, f"TP {w}: shard {rows} x 128")

    def test_rs_predicate(self) -> None:
        def meta(*shape, dtype=torch.bfloat16):
            return torch.empty(*shape, dtype=dtype, device="meta")

        def wt(k, n, lay="col"):
            return _fly_weight(k, n, lay, "meta")

        ok = _fused_flydsl._rs_meta
        for w in (2, 4, 8):
            m, k, n, lay = _FLY_RS_SHAPES["row"][w]
            self.assertEqual(ok(meta(m, k), wt(k, n, lay), "sum", 0, w), (k, n, False))
            m, k, n, lay = _FLY_RS_SHAPES["col"][w]
            A, B = meta(m, k), wt(k, n, lay)
            # [2, M / 2, K], restrided for scatter dim 1
            A3 = meta(m // 2, 2, k).movedim(0, 1)
            self.assertEqual(ok(A, B, "sum", 0, w), (k, n, True), f"TP {w}")
            self.assertEqual(ok(A3, B, "sum", 1, w), (k, n, True), f"TP {w}")
            # Zero-padded to K 640 and N % 256 (1024 at TP 8); the call keeps its own K and N.
            got = ok(meta(m, 600), wt(600, n - 60, lay), "sum", 0, w)
            self.assertEqual(got, (600, n - 60, True), f"TP {w}")
            for what, args in (
                ("fp32", (meta(m, k, dtype=torch.float32), B, "sum", 0)),
                ("last-dim scatter", (A, B, "sum", 1)),
                ("avg", (A, B, "avg", 0)),
                ("K padded to twice", (meta(m, 64), wt(64, n, lay), "sum", 0)),
                ("M 0", (meta(0, k), B, "sum", 0)),
                ("N 0", (A, wt(k, 0), "sum", 0)),
                ("K 0", (meta(m, 0), wt(0, n, "row"), "sum", 0)),
                (
                    "B on another device",
                    (A, torch.empty(k, n, dtype=torch.bfloat16), "sum", 0),
                ),
                ("A not contiguous", (meta(k, m).t(), B, "sum", 0)),
                ("ND not restrided", (meta(2, m // 2, k), B, "sum", 1)),
                ("scatter dim of size 1", (meta(1, m, k).movedim(0, 1), B, "sum", 1)),
            ):
                self.assertIsNone(ok(*args, w), f"TP {w}: {what}")
            self.assertIsNone(ok(A, B, "sum", 0, 3), "TP 3")
            # 32-bit bounds: A and the staging are addressed per tile; B and the output chunk (M / TP x N) are
            # rejected at 4 GiB.
            rows, B = 2**32 // (2 * 65536), wt(128, 65536)
            self.assertIsNotNone(ok(meta(rows, 128), B, "sum", 0, w), f"TP {w}: 4 GiB")
            self.assertIsNone(ok(meta(rows * w, 128), B, "sum", 0, w), f"TP {w}: chunk")
            for cols, admitted in ((65536 - 1024, True), (65536, False)):
                got = ok(meta(8192, 32768), wt(32768, cols), "sum", 0, w) is not None
                self.assertEqual(got, admitted, f"TP {w}: B 32768 x {cols}")
        # M alone moves the boundary: M % (8 * RS_UNIT_ROWS) == 0, and at TP 8 N % 1024 too.
        for w, n, m_ok, m_bad in (
            (2, 4096, 8192, 10240),
            (4, 4096, 4096, 6144),
            (8, 1024, 2048, 2304),
        ):
            self.assertIsNotNone(
                ok(meta(m_ok, 128), wt(128, n), "sum", 0, w), f"TP {w}: M {m_ok}"
            )
            self.assertIsNone(
                ok(meta(m_bad, 128), wt(128, n), "sum", 0, w), f"TP {w}: M {m_bad}"
            )
        for n, admitted in ((1024, True), (768, False)):
            got = ok(meta(2048, 128), wt(128, n), "sum", 0, 8) is not None
            self.assertEqual(got, admitted, f"TP 8: N {n}")

    def test_tables(self) -> None:
        """Entries the kernels' maps rely on: KC a multiple of TP - 1 (and at least that), R at least 1."""
        for table in (_fused_flydsl.KC, _fused_flydsl.KC_DEFAULT):
            for key, kc in table.items():
                world = key if isinstance(key, int) else key[2]
                self.assertTrue(kc % (world - 1) == 0 and kc >= world - 1, (key, kc))
        for table in (_fused_flydsl.R, _fused_flydsl.R_DEFAULT):
            for key, r in table.items():
                self.assertGreaterEqual(r, 1, key)

    def test_ag_tile(self) -> None:
        env = _fused_flydsl.TILE_ENV

        def tile(want, lm, n, w):
            # _ag_tile is only called for calls the default tile admits
            self.assertTrue(_fused_flydsl._ag_fits(lm, 384, n, w), f"{lm} {n} {w}")
            with mock.patch.dict(os.environ):
                os.environ.pop(env, None)
                if want is not None:
                    os.environ[env] = want
                return _fused_flydsl._ag_tile(lm, n, w)

        # auto: 128x256 up to 2048 rows per rank and N per rank x TP of 14336, else 256x256
        for lm, n, w, auto in (
            (1024, 1024, 8, "128x256"),
            (2048, 1792, 8, "128x256"),  # both bounds
            (2048, 2048, 8, "256x256"),  # N 16384
            (3072, 1792, 8, "256x256"),  # 3072 rows per rank
            (4096, 768, 2, "256x256"),  # the TP 2 CI shape
        ):
            for want in (None, "auto"):
                self.assertEqual(tile(want, lm, n, w), auto, f"{want}: {lm} {n} {w}")
        self.assertEqual(tile("256x256", 1024, 1024, 8), "256x256")  # auto: 128x256
        self.assertEqual(tile("128x256", 2048, 2048, 8), "128x256")  # auto: 256x256
        self.assertRaisesRegex(ValueError, env, tile, "128x128", 1024, 1024, 8)

    def test_helpers(self) -> None:
        """Operand alignment, the timeouts, and the ranks' agreement check before a state's rendezvous."""
        a = torch.rand(32 * 32 + 1, dtype=torch.bfloat16)[1:].view(32, 32)
        c = _fused_flydsl._aligned(a)
        self.assertEqual((a.data_ptr() % 16 > 0, c.data_ptr() % 16), (True, 0))
        self.assertEqual((c.stride(), c), (a.stride(), a))
        self.assertIs(_fused_flydsl._aligned(c), c)
        env = _fused_flydsl.TIMEOUT_ENV
        for raw, ms in (
            (None, 60000),
            ("0", 0),
            ("1500", 1500),
            ("abc", None),
            ("-1", None),
            (str(2**31), None),
        ):
            with mock.patch.dict(os.environ):
                os.environ.pop(env, None)
                if raw is not None:
                    os.environ[env] = raw
                if ms is None:
                    self.assertRaisesRegex(ValueError, env, _fused_flydsl.wait_ms)
                else:
                    self.assertEqual(_fused_flydsl.wait_ms(), ms)
        # A peer that never builds the state, or builds a different one, raises instead of hanging the rendezvous.
        store = dist.HashStore()
        store.set_timeout(timedelta(milliseconds=200))
        group = mock.Mock(
            group_name="flydsl_test", **{"rank.return_value": 0, "size.return_value": 2}
        )
        agree = _fused_flydsl.check_group_agrees
        with (
            mock.patch.dict(_fused_flydsl._states_built, {"flydsl_test": 0}),
            mock.patch.object(
                dist.distributed_c10d, "_get_process_group_store", return_value=store
            ),
        ):
            self.assertRaisesRegex(
                RuntimeError, _FLY_ENV, agree, "op", group, "state a"
            )
            store.set("symm_mem_flydsl/1/1", "state b")
            self.assertRaisesRegex(
                RuntimeError, "different states", agree, "op", group, "state a"
            )
            store.set("symm_mem_flydsl/2/1", "state a")
            agree("op", group, "state a")
            # The barrier's timeout is the store's, in ms, clamped to [0, 2^31 - 1].
            self.assertEqual(_fused_flydsl.barrier_ms(group), 200)
            store.set_timeout(timedelta(days=100))
            self.assertEqual(_fused_flydsl.barrier_ms(group), 2**31 - 1)
            store.set_timeout(timedelta(seconds=-1))
            self.assertEqual(_fused_flydsl.barrier_ms(group), 0)

    def test_width_channels(self) -> None:
        """Each width agrees once and keeps its channel; the widths past the last free channel share the last one and
        agree on every call, so no two agreed widths wait on one channel unchecked."""
        with mock.patch.object(_fused_flydsl, "check_group_agrees") as agrees:
            for channels, want, rounds in (
                (3, [0, 1, 2, 2, 0, 1, 2], 5),
                (1, [0, 0, 0, 0, 0, 0, 0], 7),
                (8, [0, 1, 2, 3, 0, 1, 2], 4),
            ):
                agrees.reset_mock()
                st = mock.Mock(widths={}, channels=channels)
                got = [
                    _fused_flydsl._width_channel(st, "op", width)
                    for width in (100, 200, 300, 400, 100, 200, 300)
                ]
                self.assertEqual(got, want)
                self.assertEqual(agrees.call_count, rounds)

    def test_states_warning(self) -> None:
        """One warning per (group, device), when it goes past STATES_WARN states or STATES_WARN_BYTES; replacing a state
        adds none."""
        limit, max_bytes = _fused_flydsl.STATES_WARN, _fused_flydsl.STATES_WARN_BYTES

        def store(rows, group="g", device=0, nbytes=1):
            # The helper takes the group and device, not their places in a key: the two ops' keys differ.
            st = mock.Mock(buf=mock.Mock(nbytes=nbytes))
            _fused_flydsl._store_state((rows, group, device), st, group, device)

        with (
            mock.patch.dict(_fused_flydsl._states, clear=True),
            mock.patch.dict(_fused_flydsl._states_held, clear=True),
            mock.patch.object(_fused_flydsl.warnings, "warn") as warn,
        ):
            for rows in range(limit):
                store(rows)
                store(rows, "other")
                store(rows, device=1)
            store(0)
            warn.assert_not_called()
            for rows in (limit, limit, limit + 1):
                store(rows)
            warn.assert_called_once()
            self.assertIn(f"{limit + 1} states", warn.call_args.args[0])
            self.assertIn("group g on cuda:0", warn.call_args.args[0])
            warn.reset_mock()
            for rows in (0, 0, 1):
                store(rows, "large", nbytes=max_bytes // 2)
            warn.assert_not_called()
            for rows in (2, 3):
                store(rows, "large", nbytes=max_bytes // 2)
            warn.assert_called_once()
            self.assertIn("3 states with 24.0 GiB", warn.call_args.args[0])


# [READ ME FIRST]
# The `SymmMemEmptySetDeviceTest` suite parameterizes whether user sets the
# device before calling symm_mem.empty.  Either way should work.
# However, since `set_device` is persistent, we cannot use the
# `MultiProcContinuousTest` template because the next function will be
# "contaminated", leading to flaky tests (e.g. hang). Therefore, we use
# `MultiProcessTestCase` which spawns new processes for each test function.
# Please limit the number of tests you want to add under this test
# suite as respawning processes and `init_process_group` is expensive.
@instantiate_parametrized_tests
@requires_accelerator_p2p_access()
class SymmMemEmptySetDeviceTest(MultiProcessTestCase):
    def setUp(self) -> None:
        super().setUp()
        self._spawn_processes()

    @property
    def world_size(self) -> int:
        return device_module.device_count()

    @property
    def device(self) -> torch.device:
        return torch.device(device_type, self.local_rank)

    def _init_process(self, set_device: bool):
        if set_device:
            device_module.set_device(self.device)
        store = dist.FileStore(self.file_name, self.world_size)
        dist.init_process_group(
            backend=dist.get_default_backend_for_device(device_type),
            world_size=self.world_size,
            rank=self.rank,
            store=store,
        )
        torch.manual_seed(42 + self.rank)

    def _get_test_alloc_args(self):
        shape = (64, 64)
        stride = (64, 1)
        dtype = torch.float32
        device = self.device
        return (shape, stride, dtype, device)

    def _verify_symmetric_memory(self, symm_mem_hdl):
        self.assertEqual(symm_mem_hdl.world_size, self.world_size)

        buf = symm_mem_hdl.get_buffer(
            0, (symm_mem_hdl.buffer_size // 4,), torch.float32
        )
        self.assertEqual(buf.storage_offset(), 0)
        self.assertEqual(buf.untyped_storage().size(), symm_mem_hdl.buffer_size)

        if symm_mem_hdl.rank == 0:
            symm_mem_hdl.wait_signal(src_rank=1)
            self.assertTrue(buf.eq(42).all())
        else:
            buf.fill_(42)
            symm_mem_hdl.put_signal(dst_rank=0)

        symm_mem_hdl.barrier()

        if symm_mem_hdl.rank == 0:
            symm_mem_hdl.barrier()
            self.assertTrue(buf.eq(43).all())
        else:
            buf.fill_(43)
            symm_mem_hdl.barrier()

        symm_mem_hdl.barrier()

    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    @skip_if_lt_x_gpu(2)
    @skip_if_rocm_ver_lessthan_multiprocess((10, 1))
    @parametrize("set_device", [True, False])
    def test_empty_strided_p2p(self, set_device: bool) -> None:
        self._init_process(set_device)
        group_name = dist.group.WORLD.group_name

        alloc_args = self._get_test_alloc_args()

        t = torch.empty((64, 64), device=self.device)
        self.assertIsNone(_SymmetricMemory.rendezvous(t))

        t = _SymmetricMemory.empty_strided_p2p(*alloc_args, group_name=group_name)
        symm_mem_hdl = _SymmetricMemory.rendezvous(t)

        del t
        self._verify_symmetric_memory(symm_mem_hdl)

    @skipIf(not _HAS_CUDA_BINDINGS, "requires cuda.bindings")
    @skip_if_lt_x_gpu(2)
    def test_rendezvous_teardown_releases_virtual_address_ranges(self) -> None:
        # Freed ranges (multicast where supported) can be re-reserved at their base.
        self._init_process(set_device=True)
        if symm_mem.get_backend(self.device) != "CUDA":
            self.skipTest("test applies to the CUDA symm mem backend")
        t = symm_mem.empty(1024, device=self.device)
        hdl = symm_mem.rendezvous(t, group=dist.group.WORLD)
        ptrs = [p for p in (*hdl.buffer_ptrs, hdl.multicast_ptr) if p]
        ranges = [_check_cuda_bindings(drv.cuMemGetAddressRange(p)) for p in ptrs]
        del hdl, t
        device_module.synchronize()
        for base, size in ranges:
            ptr = _check_cuda_bindings(drv.cuMemAddressReserve(size, 0, base, 0))
            _check_cuda_bindings(drv.cuMemAddressFree(ptr, size))
            self.assertEqual(int(ptr), int(base))

    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    @skip_if_rocm_ver_lessthan_multiprocess((10, 1))
    @skip_if_lt_x_gpu(2)
    @parametrize("set_device", [True, False])
    def test_empty_strided_p2p_persistent(self, set_device: bool) -> None:
        self._init_process(set_device)
        group_name = dist.group.WORLD.group_name

        alloc_args = self._get_test_alloc_args()

        alloc_id = 42 + random.randint(0, 2147483647)
        t = _SymmetricMemory.empty_strided_p2p(
            *alloc_args, group_name=group_name, alloc_id=alloc_id
        )
        data_ptr = t.data_ptr()

        # Verify that persistent allocation would fail if there's an active
        # allocation with the same alloc_id.
        with self.assertRaises(RuntimeError):
            _SymmetricMemory.empty_strided_p2p(
                *alloc_args, group_name=group_name, alloc_id=alloc_id
            )

        # Verify that persistent allocation would succeed in lieu of activate
        # allocations with the same alloc_id, and the returned tensor would
        # have the same data pointer.
        del t
        t = _SymmetricMemory.empty_strided_p2p(
            *alloc_args, group_name=group_name, alloc_id=alloc_id
        )
        self.assertEqual(t.data_ptr(), data_ptr)

        symm_mem_hdl = _SymmetricMemory.rendezvous(t)
        self._verify_symmetric_memory(symm_mem_hdl)

    @skipIfXpu(
        msg="XPU symm mem rendezvous uses a process-global store sequence id, so ranks desync: https://github.com/intel/torch-xpu-ops/issues/5404"
    )
    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    @skip_if_lt_x_gpu(3)
    def test_rendezvous_after_group_name_recycled(self) -> None:
        """A subgroup name freed by destroy_process_group() can be reused.

        Numeric group names come from _world.group_count, which
        destroy_process_group() resets to 0 for the whole world, so the first
        new_group() call after a fresh init is named "1" again -- same as the
        first subgroup created before teardown, but with different
        membership. With the counter keyed on that name, rank 1 (a member of
        both incarnations of "1") would still hold the value from before
        teardown, 1, while rank 2 (new to "1") started at 0: the two members
        of the new "1" disagreed on the store key and the rendezvous hung.
        The counter is keyed on the group's store instead, and new_group()
        builds a fresh one per group, so the reused name starts from zero on
        every member.
        """
        self._init_process(set_device=True)

        sub = dist.new_group([0, 1])
        if self.rank in (0, 1):
            sub.use_pg_for_symm_mem_rendezvous = False
            t = symm_mem.empty(64, device=device_type)
            symm_mem.rendezvous(t, group=sub)

        dist.barrier()
        dist.destroy_process_group()

        # A fresh store: reusing the old one would let the second incarnation
        # of "1" read keys the first incarnation already wrote, which is the
        # store being stale rather than the counter being stale.
        store = dist.FileStore(self.file_name + ".reinit", self.world_size)
        dist.init_process_group(
            backend=dist.get_default_backend_for_device(device_type),
            world_size=self.world_size,
            rank=self.rank,
            store=store,
        )

        sub2 = dist.new_group([1, 2])
        if self.rank in (1, 2):
            sub2.use_pg_for_symm_mem_rendezvous = False
            t2 = symm_mem.empty(64, device=device_type)
            symm_mem.rendezvous(t2, group=sub2)

        dist.barrier()
        dist.destroy_process_group()


class SymmMemExportCleanupTest(MultiProcessTestCase):
    @property
    def world_size(self) -> int:
        return 2

    def setUp(self) -> None:
        super().setUp()
        self._spawn_processes()

    @requires_cuda
    @skipIf(not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported")
    def test_rejected_rendezvous_closes_exported_descriptor(self) -> None:
        import gc
        from datetime import timedelta

        if not dist.is_gloo_available() or not os.path.isdir("/proc/self/fd"):
            self.skipTest("Gloo and Linux descriptor inventory required")
        with mock.patch.dict(
            os.environ,
            {
                "TORCH_SYMMMEM": "CUDA",
                "TORCH_SYMM_MEM_ALLOW_OVERLAPPING_DEVICES": "0",
                "TORCH_SYMM_MEM_DISABLE_MULTICAST": "1",
            },
        ):
            torch.cuda.set_device(0)
            dist.init_process_group(
                "gloo",
                store=dist.FileStore(self.file_name, self.world_size),
                rank=self.rank,
                world_size=self.world_size,
                timeout=timedelta(seconds=30),
            )
            try:
                group = dist.group.WORLD.group_name

                def rejected_cycle():
                    tensor = _SymmetricMemory.empty_strided_p2p(
                        (1024,), (1,), torch.float32, torch.device("cuda", 0)
                    )
                    with self.assertRaisesRegex(
                        RuntimeError, "detected allocations from overlapping devices"
                    ):
                        _SymmetricMemory.rendezvous(tensor, group)
                    del tensor
                    gc.collect()
                    torch.cuda.synchronize(0)
                    dist.barrier()

                rejected_cycle()
                baseline = len(os.listdir("/proc/self/fd"))
                dist.barrier()
                for _ in range(3):
                    rejected_cycle()
                    self.assertEqual(len(os.listdir("/proc/self/fd")), baseline)
                    dist.barrier()
            finally:
                dist.destroy_process_group()


class SymmMemIpcSocketTest(MultiProcessTestCase):
    @property
    def world_size(self) -> int:
        return 2

    def setUp(self) -> None:
        super().setUp()
        self._spawn_processes()

    @requires_cuda
    @skipIf(not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported")
    def test_overlong_socket_path_raises(self) -> None:
        from datetime import timedelta

        if not dist.is_gloo_available() or not os.path.isdir("/proc/self/fd"):
            self.skipTest("Gloo and Linux descriptor inventory required")
        # $TMPDIR/symm_mem-<pid> must fit in the 108-byte sockaddr_un.sun_path.
        tmpdir = os.path.join(tempfile.gettempdir(), "a" * 120)
        with mock.patch.dict(
            os.environ,
            {
                "TMPDIR": tmpdir,
                "TORCH_SYMMMEM": "CUDA",
                "TORCH_SYMM_MEM_ALLOW_OVERLAPPING_DEVICES": "1",
                "TORCH_SYMM_MEM_DISABLE_MULTICAST": "1",
            },
        ):
            torch.cuda.set_device(0)
            dist.init_process_group(
                "gloo",
                store=dist.FileStore(self.file_name, self.world_size),
                rank=self.rank,
                world_size=self.world_size,
                timeout=timedelta(seconds=30),
            )
            try:
                group = dist.group.WORLD.group_name

                def rendezvous_error() -> str | None:
                    tensor = _SymmetricMemory.empty_strided_p2p(
                        (1024,), (1,), torch.float32, torch.device("cuda", 0)
                    )
                    try:
                        _SymmetricMemory.rendezvous(tensor, group)
                    except RuntimeError as e:
                        return str(e)
                    return None

                if rendezvous_error() is None:
                    self.skipTest("Fabric handles do not use the IPC socket")
                dist.barrier()
                baseline = len(os.listdir("/proc/self/fd"))
                for _ in range(3):
                    self.assertIn("socket path is too long", rendezvous_error())
                    self.assertEqual(len(os.listdir("/proc/self/fd")), baseline)
                    dist.barrier()
            finally:
                dist.destroy_process_group()


# This Test class is used to test the error handling of SymmetricMemory APIs.
# Since a process restart is often needed after each test, we use the
# MultiProcessTestCase instead of MultiProcContinuousTest.
@instantiate_parametrized_tests
@requires_accelerator_p2p_access()
class SymmMemNegativeTest(MultiProcessTestCase):
    def setUp(self) -> None:
        super().setUp()
        self._spawn_processes()

    @property
    def world_size(self) -> int:
        return device_module.device_count()

    @property
    def device(self) -> torch.device:
        return torch.device(device_type, self.local_rank)

    def _init_process(self):
        device_module.set_device(self.device)
        store = dist.FileStore(self.file_name, self.world_size)
        dist.init_process_group(
            backend=dist.get_default_backend_for_device(device_type),
            world_size=self.world_size,
            rank=self.rank,
            store=store,
        )
        torch.manual_seed(42 + self.rank)

    # The device-side timeout calls trap(), which surfaces as a catchable
    # RuntimeError at the next synchronize() on both CUDA (__trap) and ROCm
    # (abort() -> hipErrorLaunchFailure). On ROCm the HIP runtime only keeps
    # the fault catchable when core dumps are disabled; otherwise it aborts
    # the process (the -SIGABRT seen locally). CI already runs with
    # --ulimit core=0, and core_dumps_disabled() makes this hold on a dev box
    # too, so the block timing out must stay open through synchronize().
    @skip_if_lt_x_gpu(2)
    def test_barrier_timeout(self) -> None:
        self._init_process()

        t = symm_mem.empty(1, device=device_type)
        symm_mem_hdl = symm_mem.rendezvous(t, group=dist.group.WORLD)

        if self.rank == 0:
            with core_dumps_disabled(), self.assertRaises(RuntimeError):
                symm_mem_hdl.barrier(timeout_ms=1000)
                device_module.synchronize()
        else:
            device_module.synchronize()

        # The device-side timeout triggers a __trap() that causes all
        # subsequent host/device interactions to result in an "unspecified
        # launch failure." Using os._exit(0) to abort the test, as it's
        # impossible to terminate the process in this state.
        os._exit(0)

    # The device-side timeout calls trap(), which surfaces as a catchable
    # RuntimeError at the next synchronize() on both CUDA (__trap) and ROCm
    # (abort() -> hipErrorLaunchFailure). On ROCm the HIP runtime only keeps
    # the fault catchable when core dumps are disabled; otherwise it aborts
    # the process (the -SIGABRT seen locally). CI already runs with
    # --ulimit core=0, and core_dumps_disabled() makes this hold on a dev box
    # too, so the block timing out must stay open through synchronize().
    @skip_if_lt_x_gpu(2)
    def test_put_signal_timeout(self) -> None:
        self._init_process()

        t = symm_mem.empty(1, device=device_type)
        symm_mem_hdl = symm_mem.rendezvous(t, group=dist.group.WORLD)

        if self.rank == 0:
            with core_dumps_disabled(), self.assertRaises(RuntimeError):
                # First, put a signal into rank 1's signal pad. Since rank 1
                # doesn't wait on this signal, the subsequent put will timeout.
                symm_mem_hdl.put_signal(dst_rank=1)
                symm_mem_hdl.put_signal(dst_rank=1, timeout_ms=1000)
                device_module.synchronize()
        else:
            device_module.synchronize()

        # The device-side timeout triggers a __trap() that causes all
        # subsequent host/device interactions to result in an "unspecified
        # launch failure." Using os._exit(0) to abort the test, as it's
        # impossible to terminate the process in this state.
        os._exit(0)

    # The device-side timeout calls trap(), which surfaces as a catchable
    # RuntimeError at the next synchronize() on both CUDA (__trap) and ROCm
    # (abort() -> hipErrorLaunchFailure). On ROCm the HIP runtime only keeps
    # the fault catchable when core dumps are disabled; otherwise it aborts
    # the process (the -SIGABRT seen locally). CI already runs with
    # --ulimit core=0, and core_dumps_disabled() makes this hold on a dev box
    # too, so the block timing out must stay open through synchronize().
    @skip_if_lt_x_gpu(2)
    def test_wait_signal_timeout(self) -> None:
        self._init_process()

        t = symm_mem.empty(1, device=device_type)
        symm_mem_hdl = symm_mem.rendezvous(t, group=dist.group.WORLD)

        if self.rank == 0:
            with core_dumps_disabled(), self.assertRaises(RuntimeError):
                symm_mem_hdl.wait_signal(src_rank=1, timeout_ms=1000)
                device_module.synchronize()
        else:
            device_module.synchronize()

        # The device-side timeout triggers a __trap() that causes all
        # subsequent host/device interactions to result in an "unspecified
        # launch failure." Using os._exit(0) to abort the test, as it's
        # impossible to terminate the process in this state.
        os._exit(0)

    @skip_if_rocm_multiprocess
    @skip_if_lt_x_gpu(2)
    @parametrize("last_channel", [False, True])
    def test_multimem_barrier_after_signal(self, last_channel: bool) -> None:
        """Rank 0 signals rank 1 and then reaches barrier(); rank 1 consumes the
        signal after the others have arrived and then reaches barrier(). Every
        signal is consumed before its receiver enters the barrier, so this must
        complete. While the multimem barrier kept its counter in source rank
        0's slot (index world_size * channel), the others' arrivals landed on
        the pending signal and rank 1's wait_signal never completed. The last
        channel's counter is the highest index in the barrier state. On failure
        the timeouts trap, which is why this lives in this class."""
        self._init_process()
        if symm_mem.get_backend(self.device) != "CUDA":
            self.skipTest("test applies to the CUDA symm mem backend")
        t = symm_mem.empty(64, device="cuda")
        hdl = symm_mem.rendezvous(t, group=dist.group.WORLD)
        if hdl.multicast_ptr == 0:
            self.skipTest("barrier() takes the multimem path only with multicast")
        num_channels = hdl.signal_pad_size // (4 * self.world_size)
        channel = num_channels - 1 if last_channel else 0
        timeout_ms = 15000

        # Keep first-launch overhead out of the window below. The signal and
        # the barrier use channels of their own, so this does not hit the bug.
        signal_warm, barrier_warm = [c for c in range(num_channels) if c != channel][:2]
        if self.rank == 0:
            hdl.put_signal(dst_rank=1, channel=signal_warm, timeout_ms=timeout_ms)
        elif self.rank == 1:
            hdl.wait_signal(src_rank=0, channel=signal_warm, timeout_ms=timeout_ms)
        hdl.barrier(channel=barrier_warm, timeout_ms=timeout_ms)
        torch.cuda.synchronize()

        if self.rank == 0:
            hdl.put_signal(dst_rank=1, channel=channel, timeout_ms=timeout_ms)
            torch.cuda.synchronize()
        # The signal is in place before any rank reaches the barrier.
        dist.barrier()
        if self.rank == 1:
            # Lets the other ranks' barrier arrivals land before this consumes
            # the signal. A correct barrier passes either way; only detection
            # depends on the delay.
            time.sleep(1.0)
            hdl.wait_signal(src_rank=0, channel=channel, timeout_ms=timeout_ms)
        hdl.barrier(channel=channel, timeout_ms=timeout_ms)
        torch.cuda.synchronize()

    @skip_if_rocm_multiprocess
    @skip_if_lt_x_gpu(2)
    def test_barrier_channel_out_of_bounds(self) -> None:
        self._init_process()

        t = symm_mem.empty(64, device=device_type)
        symm_mem_hdl = symm_mem.rendezvous(t, group=dist.group.WORLD)

        num_slots = symm_mem_hdl.signal_pad_size // 4
        max_channel = num_slots // self.world_size

        # channel == max_channel must be rejected
        with self.assertRaisesRegex(RuntimeError, "maximum supported channel"):
            symm_mem_hdl.barrier(channel=max_channel)
        device_module.synchronize()

        # channel == max_channel - 1 must be accepted
        if max_channel > 1:
            symm_mem_hdl.barrier(channel=max_channel - 1)
        device_module.synchronize()

    @skip_if_rocm_multiprocess
    @skip_if_lt_x_gpu(2)
    def test_put_wait_signal_channel_out_of_bounds(self) -> None:
        self._init_process()

        t = symm_mem.empty(64, device=device_type)
        symm_mem_hdl = symm_mem.rendezvous(t, group=dist.group.WORLD)

        num_slots = symm_mem_hdl.signal_pad_size // 4
        max_channel = num_slots // self.world_size
        peer = (self.rank + 1) % self.world_size

        # An over-capacity channel would write past the signal pad, into the
        # peer's tensor data (see #191618). Both ops must reject it host-side.
        with self.assertRaisesRegex(RuntimeError, "maximum supported channel"):
            symm_mem_hdl.put_signal(dst_rank=peer, channel=max_channel)
        with self.assertRaisesRegex(RuntimeError, "maximum supported channel"):
            symm_mem_hdl.wait_signal(src_rank=peer, channel=max_channel)

        # The boundary channel is accepted: ring-exchange a signal on it.
        src = (self.rank - 1) % self.world_size
        symm_mem_hdl.put_signal(dst_rank=peer, channel=max_channel - 1)
        symm_mem_hdl.wait_signal(src_rank=src, channel=max_channel - 1)
        device_module.synchronize()

    @skip_if_rocm_multiprocess
    @skip_if_lt_x_gpu(2)
    def test_put_wait_signal_rank_out_of_bounds(self) -> None:
        self._init_process()

        t = symm_mem.empty(64, device=device_type)
        symm_mem_hdl = symm_mem.rendezvous(t, group=dist.group.WORLD)

        # An out-of-range rank indexes a wild signal pad pointer (put_signal)
        # or a slot past the signal pad, in the tensor data (wait_signal).
        # get_signal_pad wraps the wild pointer in a tensor handed to the user.
        for bad_rank in (-1, self.world_size):
            with self.assertRaisesRegex(RuntimeError, r"must be in \[0"):
                symm_mem_hdl.put_signal(dst_rank=bad_rank)
            with self.assertRaisesRegex(RuntimeError, r"must be in \[0"):
                symm_mem_hdl.wait_signal(src_rank=bad_rank)
            with self.assertRaisesRegex(RuntimeError, r"must be in \[0"):
                symm_mem_hdl.get_signal_pad(bad_rank)


@instantiate_parametrized_tests
@requires_accelerator_p2p_access()
class SymmMemCollectiveTest(MultiProcContinuousTest):
    @property
    def device(self) -> torch.device:
        return torch.device(device_type, self.local_rank)

    def _init_process(self):
        device_module.set_device(self.device)
        torch.manual_seed(42 + self.rank)

    @skip_if_lt_x_gpu(4)
    @requires_multicast_support()
    @parametrize("dtype", [torch.float, torch.bfloat16])
    @parametrize("align_bytes", [4, 8, 16])
    @parametrize("size_bytes", [4, 8192, 8196])
    def test_multimem_all_reduce(
        self, dtype: torch.dtype, size_bytes: int, align_bytes: int
    ) -> None:
        self._init_process()
        group_name = dist.group.WORLD.group_name

        t = symm_mem.empty((16384), dtype=dtype, device=self.device)
        symm_mem.rendezvous(t, group=dist.group.WORLD)

        self.assertTrue(t.data_ptr() % 16 == 0)
        self.assertTrue(align_bytes % t.element_size() == 0)
        self.assertTrue(size_bytes % t.element_size() == 0)

        shift = align_bytes // t.element_size()
        numel = size_bytes // t.element_size()
        res = t[shift : shift + numel]
        res.normal_()
        inp = res.clone()

        torch.ops.symm_mem.multimem_all_reduce_(res, "sum", group_name)

        # Head and tail should not be written
        self.assertTrue(t[:shift].eq(0).all().item())
        self.assertTrue(t[shift + numel :].eq(0).all().item())
        self._verify_all_reduce_result(inp, res)

    @skip_if_lt_x_gpu(4)
    @requires_multicast_support()
    @parametrize("dtype", [torch.float, torch.bfloat16])
    @parametrize("align_bytes", [4, 8, 16])
    @parametrize("size_bytes", [4, 8192, 8196])
    def test_multimem_one_shot_all_reduce(
        self, dtype: torch.dtype, size_bytes: int, align_bytes: int
    ) -> None:
        self._init_process()
        group_name = dist.group.WORLD.group_name

        inp = symm_mem.empty(
            size_bytes // dtype.itemsize, dtype=dtype, device=self.device
        ).normal_()
        symm_mem.rendezvous(inp, group=group_name)

        res = torch.ops.symm_mem.multimem_one_shot_all_reduce(inp, "sum", group_name)

        gathered_inps = all_gather_single(inp, 0, "0").view(self.world_size, -1)
        # Only verify that the results are close to the sum of inputs across
        # ranks (see Note [multimem_one_shot_all_reduce]).
        self.assertEqual(gathered_inps.sum(dim=0), res)

    @skip_if_lt_x_gpu(4)
    @requires_multicast_support()
    @parametrize("dtype", [torch.float, torch.bfloat16])
    @parametrize("size_bytes", [4, 8192, 8196])
    def test_multimem_one_shot_reduce_out(
        self, dtype: torch.dtype, size_bytes: int
    ) -> None:
        self._init_process()
        group_name = dist.group.WORLD.group_name

        inp = symm_mem.empty(
            size_bytes // dtype.itemsize, dtype=dtype, device=self.device
        ).normal_()
        out = torch.empty_like(inp)
        symm_mem.rendezvous(inp, group=group_name)

        root = 0
        torch.ops.symm_mem.multimem_one_shot_reduce_out(
            inp, "sum", root, group_name, out
        )

        gathered_inps = all_gather_single(inp, 0, "0").view(self.world_size, -1)
        # Only verify that the results are close to the sum of inputs across
        # ranks (see Note [multimem_one_shot_all_reduce]).
        if self.rank == root:
            self.assertEqual(gathered_inps.sum(dim=0), out)

    @skipIfXpu(
        msg="symm_mem::one_shot_all_reduce_copy is not implemented for XPU: https://github.com/intel/torch-xpu-ops/issues/5404"
    )
    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    @skip_if_lt_x_gpu(4)
    def test_one_shot_all_reduce(self) -> None:
        self._init_process()
        group_name = dist.group.WORLD.group_name

        for dtype, size_bytes, align_bytes, copy, offset in itertools.product(
            [torch.float, torch.bfloat16],
            [4, 8192, 8196],
            [
                8
            ],  # TODO: add back [4, 8, 16], currently OOM when looping over all combinations
            [True, False],
            [0, 16],
        ):
            inp = symm_mem.empty(
                size_bytes // dtype.itemsize + offset, dtype=dtype, device=self.device
            )
            symm_mem.rendezvous(inp, group=group_name)
            if not copy:
                inp.normal_()
                res = torch.ops.symm_mem.one_shot_all_reduce(
                    inp[offset:], "sum", group_name
                )
            if copy:
                local_inp = torch.randn_like(inp[offset:])
                res = torch.ops.symm_mem.one_shot_all_reduce_copy(
                    inp[offset:], local_inp, "sum", group_name
                )
            self._verify_all_reduce_result(local_inp if copy else inp[offset:], res)

    @skipIfXpu(
        msg="symm_mem::two_shot_all_reduce_ is not implemented for XPU: https://github.com/intel/torch-xpu-ops/issues/5404"
    )
    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    @skip_if_lt_x_gpu(4)
    @skip_if_rocm_ver_lessthan_multiprocess((10, 1))
    def test_two_shot_all_reduce(self) -> None:
        self._init_process()
        group_name = dist.group.WORLD.group_name

        for dtype, size_bytes, align_bytes, inplace in itertools.product(
            [torch.float, torch.bfloat16],
            [4, 8192, 8196],
            [
                8
            ],  # TODO: add back [4, 8, 16], currently OOM when looping over all combinations
            [True, False],
        ):
            t = symm_mem.empty(16384, dtype=dtype, device=self.device).fill_(0)
            symm_mem.rendezvous(t, group=group_name)

            self.assertTrue(t.data_ptr() % 16 == 0)
            self.assertTrue(align_bytes % t.element_size() == 0)
            self.assertTrue(size_bytes % t.element_size() == 0)

            shift = align_bytes // t.element_size()
            numel = size_bytes // t.element_size()
            res = t[shift : shift + numel]
            res.normal_()
            inp = res.clone()
            if not inplace:
                out = torch.empty_like(inp)
                torch.ops.symm_mem.two_shot_all_reduce_out(res, "sum", group_name, out)
            else:
                torch.ops.symm_mem.two_shot_all_reduce_(res, "sum", group_name)

            # Head and tail should not be written
            self.assertTrue(t[:shift].eq(0).all().item())
            self.assertTrue(t[shift + numel :].eq(0).all().item())
            self._verify_all_reduce_result(inp, res if inplace else out)

    def _verify_all_reduce_result(self, inp, res):
        gathered_res = all_gather_single(res, 0, "0").view(self.world_size, -1)
        # Verify that the results across ranks are identical
        self.assertEqual(
            (gathered_res == gathered_res[0, :]).all(dim=0).sum(), inp.numel()
        )

        # Verify that the result are close to the sum of inputs across ranks
        gathered_inps = all_gather_single(inp, 0, "0").view(self.world_size, -1)
        torch.testing.assert_close(
            gathered_inps.sum(dim=0), res, rtol=1e-01, atol=1e-01
        )

    @skipIfXpu(
        msg="symm_mem::reduce_scatter_out is not implemented for XPU: https://github.com/intel/torch-xpu-ops/issues/5404"
    )
    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    # Hangs at 4 ranks on gfx950 CI distributed runners (recorded fail ~1201s).
    # Same P2P/symm_mem family as the AsyncTPTest MI350 skip; not a min-gpus
    # filter bug. Skipped until the runner P2P path is fixed.
    @skip_if_rocm_arch_multiprocess(MI350_ARCH)
    @skip_if_lt_x_gpu(4)
    def test_reduce_scatter(self) -> None:
        self._init_process()
        group_name = dist.group.WORLD.group_name

        for dtype, size_bytes, align_bytes, split_last_dim in itertools.product(
            [torch.float, torch.bfloat16],
            [128, 8192, 36 * 1024 * 16],
            [
                8
            ],  # TODO: add back [4, 8, 16], currently OOM when looping over all combinations
            [True, False],
        ):
            t = symm_mem.empty(36 * 1024 * 16, dtype=dtype, device=self.device).fill_(0)
            symm_mem.rendezvous(t, group=group_name)

            self.assertTrue(t.data_ptr() % 16 == 0)
            self.assertTrue(align_bytes % t.element_size() == 0)
            self.assertTrue(size_bytes % t.element_size() == 0)

            shift = align_bytes // t.element_size()
            numel = size_bytes // t.element_size()
            res = t[shift : shift + numel].normal_()
            if split_last_dim:
                res = res.view(-1, 128 // t.element_size())
            inp = res.clone()
            out_size = list(inp.shape)
            out_size[-1] = inp.shape[-1] // self.world_size
            out = torch.empty(out_size, dtype=dtype, device=self.device)
            torch.ops.symm_mem.reduce_scatter_out(res, group_name, split_last_dim, out)

            # Head and tail should not be written
            self.assertTrue(t[:shift].eq(0).all().item())
            self.assertTrue(t[shift + numel :].eq(0).all().item())
            self._verify_reduce_scatter_result(inp, out)

    @skipIfXpu(
        msg="symm_mem::reduce_scatter_out is not implemented for XPU: https://github.com/intel/torch-xpu-ops/issues/5404"
    )
    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    @skip_if_lt_x_gpu(4)
    def test_reduce_scatter_corner_cases(self) -> None:
        self._init_process()
        dtype = torch.bfloat16
        group_name = dist.group.WORLD.group_name
        t = symm_mem.empty(16384, dtype=dtype, device=self.device).fill_(0)
        symm_mem.rendezvous(t, group=group_name)
        res = t[:0]
        out_size = res.shape[0] // self.world_size
        out = torch.empty(out_size, dtype=dtype, device=self.device)
        torch.ops.symm_mem.reduce_scatter_out(res, group_name, False, out)
        res = t[:48]
        out_size = res.shape[0] // self.world_size
        out = torch.empty(out_size, dtype=dtype, device=self.device)
        with self.assertRaisesRegex(RuntimeError, "divisible"):
            torch.ops.symm_mem.reduce_scatter_out(res, group_name, False, out)
        res = t[: 2 * 48].view(2, 48)
        out = torch.empty(2, 48 // self.world_size, dtype=dtype, device=self.device)
        with self.assertRaisesRegex(RuntimeError, "divisible"):
            torch.ops.symm_mem.reduce_scatter_out(res, group_name, True, out)

    def _verify_reduce_scatter_result(self, inp, res):
        gathered_res = all_gather_single(res, 0, "0").view(self.world_size, *res.shape)
        gathered_inps = all_gather_single(inp, 0, "0").view(self.world_size, *inp.shape)
        sum_inps = gathered_inps.sum(0)
        slice_width = sum_inps.shape[-1] // self.world_size
        for i in range(self.world_size):
            torch.testing.assert_close(
                gathered_res[i],
                sum_inps[..., i * slice_width : (i + 1) * slice_width],
                rtol=1e-01,
                atol=1.1e-01,
            )

    @skip_if_lt_x_gpu(4)
    @requires_multicast_support()
    @parametrize("align_bytes", [4, 8, 16])
    def test_multimem_all_gather(self, align_bytes: int) -> None:
        self._init_process()
        group_name = dist.group.WORLD.group_name

        input_numel = 32
        shift = align_bytes // 4
        input = torch.zeros(shift + input_numel, device=self.device)[shift:].fill_(
            self.rank
        )

        out = symm_mem.empty(
            shift + input_numel * self.world_size, device=self.device
        ).zero_()[shift:]
        symm_mem.rendezvous(out, group=group_name)

        torch.ops.symm_mem.multimem_all_gather_out(input, group_name, out)
        ref = torch.ops._c10d_functional.all_gather_into_tensor(
            input, self.world_size, group_name
        )
        ref = torch.ops._c10d_functional.wait_tensor(ref)

        self.assertTrue(out.eq(ref).all())


@requires_accelerator_p2p_access()
class SymmMemAllReduceOrderingTest(MultiProcContinuousTest):
    @property
    def device(self) -> torch.device:
        return torch.device(device_type, self.local_rank)

    def _init_process(self):
        device_module.set_device(self.device)

    @skip_if_lt_x_gpu(2)
    @skip_if_rocm_ver_lessthan_multiprocess((10, 1))
    @dtypes(torch.float32, torch.bfloat16)
    @parametrize("numel", [2048, 65536])
    @parametrize("op", ["two_shot", "one_shot_copy"])
    def test_all_reduce_ordering(self, device, dtype, numel, op):
        # device parameter unused. `instantiate_device_type_tests` requires it.
        self._init_process()
        device = self.device
        if TEST_WITH_ROCM:
            if not symm_mem.is_nvshmem_available():
                self.skipTest("rocSHMEM is not available")
            if symm_mem.get_backend(device) != "NVSHMEM":
                self.skipTest("select rocSHMEM with TORCH_SYMMMEM=NVSHMEM")
        group = dist.group.WORLD.group_name
        buf = symm_mem.empty(numel, dtype=dtype, device=device)
        symm_mem.rendezvous(buf, group=group)
        index = torch.arange(numel, device=device)
        inputs = [
            ((index + step * 3 + self.rank * 2) % 9 - 4).to(dtype) for step in range(16)
        ]
        expected = [
            sum(
                ((index + step * 3 + rank * 2) % 9 - 4).to(dtype)
                for rank in range(self.world_size)
            )
            for step in range(16)
        ]
        outputs = [torch.empty_like(buf) for _ in inputs]

        def run():
            for inp, out in zip(inputs, outputs):
                if op == "one_shot_copy":
                    torch.ops.symm_mem.one_shot_all_reduce_copy_out(
                        buf, inp, "sum", group, out
                    )
                else:
                    buf.copy_(inp)
                    torch.ops.symm_mem.two_shot_all_reduce_(buf, "sum", group)
                    out.copy_(buf)

        def check():
            correct = (
                torch.stack([(out == ref).all() for out, ref in zip(outputs, expected)])
                .all()
                .to(torch.int32)
            )
            dist.all_reduce(correct, op=dist.ReduceOp.MIN)
            self.assertEqual(correct, torch.ones_like(correct))

        run()
        check()
        graph = graph_cls()
        with device_module.graph(graph):
            run()
        for _ in range(5):
            for inp, ref in zip(inputs, expected):
                inp.neg_()
                ref.neg_()
            graph.replay()
            check()


instantiate_device_type_tests(SymmMemAllReduceOrderingTest, globals(), only_for="cuda")


@instantiate_parametrized_tests
@requires_accelerator_p2p_access()
class SymmetricMemoryTestCudaGraph(MultiProcContinuousTest):
    @property
    def device(self) -> torch.device:
        return torch.device(device_type, self.local_rank)

    def _init_process(self):
        device_module.set_device(self.device)
        torch.manual_seed(42 + self.rank)

    def _run_low_contention_all_gather_ce_multicast_cuda_graph(self) -> None:
        group_name = dist.group.WORLD.group_name
        inp = torch.full((64, 64), self.rank, dtype=torch.float32, device=self.device)
        out = symm_mem.empty(
            inp.shape[0] * self.world_size,
            *inp.shape[1:],
            dtype=inp.dtype,
            device=self.device,
        )
        symm_mem.rendezvous(out, group=group_name)

        def run_op() -> torch.Tensor:
            return torch.ops.symm_mem._low_contention_all_gather_ce_multicast_out(
                inp, group_name, out
            )

        s = device_module.Stream()
        s.wait_stream(device_module.current_stream())
        with device_module.stream(s):
            warmup = run_op()
        device_module.current_stream().wait_stream(s)
        device_module.synchronize()

        graph = graph_cls()
        observed = torch.empty_like(warmup)
        with device_module.graph(graph):
            inp.add_(1.0)
            if self.rank == 0:
                # Skew one rank so replay catches missing CE multicast ordering.
                device_module._sleep(20_000_000)
            res = run_op()
            observed.copy_(res)

        for _ in range(4):
            graph.replay()
        device_module.synchronize()

        expected_delta = float(inp[0, 0].item()) - self.rank
        chunks = observed.chunk(self.world_size)
        for r in range(self.world_size):
            self.assertEqual(
                chunks[r],
                torch.full_like(chunks[r], r + expected_delta),
                msg=f"CUDA graph replay mismatch for rank {r}",
            )

    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    @skip_if_lt_x_gpu(2)
    @requires_multicast_support()
    def test_low_contention_all_gather_ce_multicast_cuda_graph(self) -> None:
        self._init_process()

        with _enable_multicast_for_test(self, self.device.index):
            self._run_low_contention_all_gather_ce_multicast_cuda_graph()

    # ---- CUDA graph capture -------------------------------------------------
    #
    # Allocation and the first rendezvous of a buffer synchronize the stream,
    # which is not permitted during capture, so the CUDA backend refuses both
    # with an actionable error instead of failing inside the driver. Once a
    # buffer has been rendezvoused and the collective has run once eagerly,
    # capturing it and replaying must match eager results on every replay.

    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    @skip_if_lt_x_gpu(2)
    @skip_if_rocm_ver_lessthan_multiprocess((10, 1))
    def test_alloc_and_first_rendezvous_during_capture_raise(self) -> None:
        self._init_process()
        if symm_mem.get_backend(self.device) != "CUDA":
            self.skipTest("the capture guard is implemented in the CUDA backend")
        group_name = dist.group.WORLD.group_name
        msg = "capturing a graph"

        with self.assertRaisesRegex(RuntimeError, msg):
            with torch.cuda.graph(torch.cuda.CUDAGraph()):
                symm_mem.empty(64, dtype=torch.float32, device=self.device)

        t = symm_mem.empty(64, dtype=torch.float32, device=self.device)
        with self.assertRaisesRegex(RuntimeError, msg):
            with torch.cuda.graph(torch.cuda.CUDAGraph()):
                # Not rendezvoused yet: the op rendezvouses lazily, and that
                # first rendezvous must be refused.
                torch.ops.symm_mem.one_shot_all_reduce(t, "sum", group_name)

        # Both refusals must leave the process and the buffer usable.
        t.fill_(float(self.rank))
        symm_mem.rendezvous(t, group=group_name)
        res = torch.ops.symm_mem.one_shot_all_reduce(t, "sum", group_name)
        self.assertEqual(res, torch.full_like(res, float(sum(range(self.world_size)))))

    @skipIfXpu(
        msg="symm_mem::one_shot_all_reduce is not implemented for XPU: https://github.com/intel/torch-xpu-ops/issues/5404"
    )
    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    @skip_if_lt_x_gpu(2)
    @skip_if_rocm_ver_lessthan_multiprocess((10, 1))
    def test_collective_cuda_graph_replay(self) -> None:
        """Warm up a collective eagerly on a rendezvoused buffer, capture it,
        replay several times and check the last replay. Inside the graph the
        buffer is refilled with rank + step and step is incremented, so every
        replay reduces different values and a skipped or stale replay is
        detected. Rank 0 is delayed so replay also exercises the in-kernel
        peer synchronization."""
        self._init_process()
        group_name = dist.group.WORLD.group_name
        numel = 1920
        replays = 4

        t = symm_mem.empty(numel, dtype=torch.float32, device=self.device)
        symm_mem_hdl = symm_mem.rendezvous(t, group=group_name)
        step = torch.zeros((), dtype=torch.float32, device=self.device)

        def fill_and_run() -> torch.Tensor:
            t.fill_(float(self.rank)).add_(step)
            step.add_(1.0)
            if self.rank == 0:
                device_module._sleep(20_000_000)
            return torch.ops.symm_mem.one_shot_all_reduce(t, "sum", group_name)

        warmup = fill_and_run()
        device_module.synchronize()

        graph = graph_cls()
        observed = torch.empty_like(warmup)
        with device_module.graph(graph):
            observed.copy_(fill_and_run())

        for _ in range(replays):
            graph.replay()
        device_module.synchronize()

        # Capture does not execute, so step counts the warm-up plus replays,
        # and the last replay reduced rank + replays on every rank.
        self.assertEqual(step.item(), 1.0 + replays)
        expected = float(sum(range(self.world_size)) + replays * self.world_size)
        self.assertEqual(observed, torch.full_like(observed, expected))
        # Every replay must leave the signal pad back at zero.
        self.assertTrue(symm_mem_hdl.get_signal_pad(self.rank).eq(0).all().item())


@instantiate_parametrized_tests
@requires_accelerator_p2p_access()
class LoweringTest(MultiProcContinuousTest):
    def _init_process(self) -> None:
        device_module.set_device(self.device)
        torch.manual_seed(42 + self.rank)
        torch._inductor.config._collective.auto_select = True

    @property
    def device(self) -> torch.device:
        return torch.device(device_type, self.local_rank)

    @skipIfXpu(
        msg="symm_mem::one_shot_all_reduce_out is not implemented for XPU: https://github.com/intel/torch-xpu-ops/issues/5404"
    )
    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    @skip_if_rocm_ver_lessthan_multiprocess((10, 1))
    @skip_if_lt_x_gpu(2)
    @fresh_cache()
    def test_lowering_one_shot_all_reduce(self):
        self._init_process()
        arg = torch.rand(4, 4, device=self.device)

        def func_0(x):
            x = x + 1
            x = torch.ops._c10d_functional.all_reduce(x, "sum", "0")
            return torch.ops._c10d_functional.wait_tensor(x)

        compiled_0 = torch.compile(func_0, fullgraph=True)
        code_0 = run_and_get_triton_code(compiled_0, arg)

        FileCheck().check("one_shot_all_reduce").run(code_0)
        FileCheck().check_not("return (buf0").run(code_0)

        eager_result_0 = func_0(arg.clone())
        compiled_result_0 = compiled_0(arg.clone())
        torch.testing.assert_close(eager_result_0, compiled_result_0)

        # All-reduce on a slice view
        def func_1(x):
            x = x + 1
            x = x[2:]
            x = torch.ops._c10d_functional.all_reduce(x, "sum", "0")
            return torch.ops._c10d_functional.wait_tensor(x)

        compiled_1 = torch.compile(func_1, fullgraph=True)
        code_1 = run_and_get_triton_code(compiled_1, arg)

        FileCheck().check("one_shot_all_reduce").run(code_1)
        FileCheck().check_not("return (buf0").run(code_1)

        eager_result_1 = func_1(arg.clone())
        compiled_result_1 = compiled_1(arg.clone())
        torch.testing.assert_close(eager_result_1, compiled_result_1)

        # All-reduce on input
        def func_2(x):
            x = torch.ops._c10d_functional.all_reduce(x, "sum", "0")
            return torch.ops._c10d_functional.wait_tensor(x)

        compiled_2 = torch.compile(func_2, fullgraph=True)
        code_2 = run_and_get_triton_code(compiled_2, arg)

        FileCheck().check_not("one_shot_all_reduce").run(code_2)

        eager_result_2 = func_2(arg.clone())
        compiled_result_2 = compiled_2(arg.clone())
        torch.testing.assert_close(eager_result_2, compiled_result_2)

        # All-reduce on matmul output
        def func_3(x):
            x = x @ x
            x = torch.ops._c10d_functional.all_reduce(x, "sum", "0")
            return torch.ops._c10d_functional.wait_tensor(x)

        compiled_3 = torch.compile(func_3, fullgraph=True)
        code_3 = run_and_get_triton_code(compiled_3, arg)

        FileCheck().check("one_shot_all_reduce").run(code_3)
        FileCheck().check_not("return (buf0").run(code_3)

        eager_result_3 = func_3(arg.clone())
        compiled_result_3 = compiled_3(arg.clone())
        torch.testing.assert_close(eager_result_3, compiled_result_3)

    @skipIfXpu(
        msg="symm_mem::one_shot_all_reduce_out is not implemented for XPU: https://github.com/intel/torch-xpu-ops/issues/5404"
    )
    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    @skip_if_rocm_ver_lessthan_multiprocess((10, 1))
    @skip_if_lt_x_gpu(2)
    @fresh_inductor_cache()
    def test_comm_buffer_reuse(self):
        self._init_process()

        N = 8
        x = torch.rand(N, N, device=self.device)
        w1 = torch.rand(N, N, device=self.device)
        w2 = torch.rand(N, N, device=self.device)
        w3 = torch.rand(N, N, device=self.device)

        def func_no_reuse(x, w1, w2):
            a = torch.mm(x, w1)
            b = torch.mm(a, w2)
            # Both `a` and `b` need comm buffers that are live simultaneously
            a = torch.ops.symm_mem.one_shot_all_reduce(a, "sum", "0")
            b = torch.ops.symm_mem.one_shot_all_reduce(b, "sum", "0")
            return a + b

        def func_no_reuse_eager(x, w1, w2):
            # we need to allocate the output tensors here
            # because eager path would not allocate the output tensors as symm_mem tensors automatically
            mm1_out = symm_mem.empty(N, N, device=self.device)
            mm2_out = symm_mem.empty(N, N, device=self.device)

            mm1_out = torch.mm(x, w1, out=mm1_out)
            mm2_out = torch.mm(mm1_out, w2, out=mm2_out)
            # Both `a` and `b` need comm buffers that are live simultaneously
            mm1_out = torch.ops.symm_mem.one_shot_all_reduce(mm1_out, "sum", "0")
            mm2_out = torch.ops.symm_mem.one_shot_all_reduce(mm2_out, "sum", "0")
            return mm1_out + mm2_out

        compiled_no_reuse = torch.compile(func_no_reuse, fullgraph=True)
        code_no_reuse = run_and_get_triton_code(compiled_no_reuse, x, w1, w2)

        p2p_matches = re.findall(r"buf\d+ = empty_strided_p2p", code_no_reuse)
        self.assertEqual(
            len(p2p_matches),
            2,
            lambda msg: f"{msg}\nExpected 2 p2p allocations, got {len(p2p_matches)}",
        )

        # Check numerical result for no_reuse path
        eager_no_reuse = func_no_reuse_eager(x, w1, w2)
        compiled_output_no_reuse = compiled_no_reuse(x, w1, w2)
        torch.testing.assert_close(
            eager_no_reuse,
            compiled_output_no_reuse,
            rtol=1e-5,
            atol=1e-5,
            msg="Compiled and eager (no reuse) outputs do not match",
        )

        def func_reuse(x, w1, w2, w3):
            a = torch.mm(x, w1)
            # First all_reduce uses a comm buffer
            a = torch.ops.symm_mem.one_shot_all_reduce(a, "sum", "0")
            b = torch.mm(a, w2)  # `b` is a regular cuda allocation
            # `a` can be freed here, `c` can reuse the freed `a`
            c = torch.mm(b, w3)
            c = torch.ops.symm_mem.one_shot_all_reduce(c, "sum", "0")
            return c

        def func_reuse_eager(x, w1, w2, w3):
            # we need to allocate the output tensors here
            # because eager path would not allocate the output tensors as symm_mem tensors automatically
            mm1_out = symm_mem.empty(N, N, device=self.device)

            torch.mm(x, w1, out=mm1_out)
            a = torch.ops.symm_mem.one_shot_all_reduce(mm1_out, "sum", "0")
            b = torch.mm(a, w2)
            torch.mm(b, w3, out=mm1_out)
            mm1_out = torch.ops.symm_mem.one_shot_all_reduce(mm1_out, "sum", "0")
            return mm1_out

        compiled_reuse = torch.compile(func_reuse, fullgraph=True)
        code_reuse = run_and_get_triton_code(compiled_reuse, x, w1, w2, w3)

        p2p_matches_reuse = re.findall(r"buf\d+ = empty_strided_p2p", code_reuse)
        self.assertEqual(
            len(p2p_matches_reuse),
            1,
            lambda msg: f"{msg}\nExpected 1 p2p allocation (reuse), got {len(p2p_matches_reuse)}",
        )

        cuda_matches = re.findall(r"buf\d+ = empty_strided_cuda", code_reuse)
        self.assertGreaterEqual(
            len(cuda_matches), 1, "Expected at least 1 regular cuda allocation"
        )

        # Check numerical result for reuse path
        eager_reuse = func_reuse_eager(x, w1, w2, w3)
        compiled_output_reuse = compiled_reuse(x, w1, w2, w3)
        torch.testing.assert_close(
            eager_reuse,
            compiled_output_reuse,
            rtol=1e-5,
            atol=1e-5,
            msg="Compiled and eager (reuse) outputs do not match",
        )

    @skipIfXpu(
        msg="symm_mem::one_shot_all_reduce_out is not implemented for XPU: https://github.com/intel/torch-xpu-ops/issues/5404"
    )
    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    @skip_if_rocm_ver_lessthan_multiprocess((10, 1))
    @skip_if_lt_x_gpu(2)
    @fresh_inductor_cache()
    def test_output_buffer_reuse(self):
        """
        Verify that symm_mem ops are lowered via ExternKernelOut
        (should_allocate()=True) so output buffers are visible to Inductor.
        This is the foundation for subsequent PRs' P2P memory planning.
        """
        self._init_process()

        N = 8
        x = torch.rand(N, N, device=self.device)
        w1 = torch.rand(N, N, device=self.device)
        w2 = torch.rand(N, N, device=self.device)
        w3 = torch.rand(N, N, device=self.device)

        # Multi-layer TP pattern: mm -> allreduce, repeated 3 times.
        def func(x, w1, w2, w3):
            x = torch.mm(x, w1)
            x = torch.ops.symm_mem.one_shot_all_reduce(x, "sum", "0")
            x = torch.mm(x, w2)
            x = torch.ops.symm_mem.one_shot_all_reduce(x, "sum", "0")
            x = torch.mm(x, w3)
            x = torch.ops.symm_mem.one_shot_all_reduce(x, "sum", "0")
            return x

        compiled = torch.compile(func, fullgraph=True)
        code = run_and_get_triton_code(compiled, x, w1, w2, w3)

        # Verify one_shot_all_reduce is converted to one_shot_all_reduce_out
        # with out= parameter (ExternKernelOut, not FallbackKernel).
        # Each mm + allreduce pair should produce an out= call for the allreduce.
        FileCheck().check_count("one_shot_all_reduce_out", 3, exactly=True).run(code)

        # Verify the out= parameter is present on allreduce calls.
        out_calls = code.count(", out=")
        self.assertGreaterEqual(
            out_calls,
            6,
            lambda msg: f"{msg}\nExpected at least 6 out= calls (3 mm + 3 allreduce), got {out_calls}.",
        )

        # Output buffers should be reused across layers (ping-pong).
        reuse_count = code.count("# reuse")
        self.assertGreaterEqual(
            reuse_count,
            2,
            lambda msg: f"{msg}\nExpected at least 2 buffer reuses, got {reuse_count}.",
        )

    @skipIfXpu(
        msg="symm_mem::one_shot_all_reduce_out is not implemented for XPU: https://github.com/intel/torch-xpu-ops/issues/5404"
    )
    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    @skip_if_rocm_ver_lessthan_multiprocess((10, 1))
    @skip_if_lt_x_gpu(2)
    @fresh_inductor_cache()
    def test_output_buffer_reuse_copy_variant(self):
        """
        Verify that one_shot_all_reduce_copy is also lowered via
        ExternKernelOut through the manual out variant registry.
        """
        self._init_process()

        N = 8
        group_name = dist.group.WORLD.group_name
        symm_buffer = symm_mem.empty(
            N * N, device=self.device, dtype=torch.float32
        ).view(N, N)
        symm_mem.rendezvous(symm_buffer, group=group_name)

        local_input = torch.rand(N, N, device=self.device)
        w = torch.rand(N, N, device=self.device)

        def func(symm_buffer, local_input, w):
            x = torch.mm(local_input, w)
            return torch.ops.symm_mem.one_shot_all_reduce_copy(
                symm_buffer, x, "sum", "0"
            )

        compiled = torch.compile(func, fullgraph=True)
        code = run_and_get_triton_code(compiled, symm_buffer, local_input, w)

        # Verify one_shot_all_reduce_copy is converted to
        # one_shot_all_reduce_copy_out with out= parameter.
        FileCheck().check("one_shot_all_reduce_copy_out").run(code)

        # Verify the out= parameter is present.
        self.assertIn(
            ", out=",
            code,
            "one_shot_all_reduce_copy_out should have out= parameter.",
        )

    @skip_if_lt_x_gpu(2)
    @requires_multicast_support()
    @fresh_inductor_cache()
    def test_low_contention_all_gather_planned_output_codegen(self):
        self._init_process()

        with _enable_multicast_for_test(self, self.device.index):

            def func(x):
                return torch.ops.symm_mem._low_contention_all_gather_ce_multicast(
                    x, "0"
                )

            x = torch.full((8, 8), self.rank, dtype=torch.float32, device=self.device)
            compiled = torch.compile(func, fullgraph=True)
            code = run_and_get_triton_code(compiled, x)

            FileCheck().check("empty_strided_p2p").check("alloc_id=").check(
                "_low_contention_all_gather_ce_multicast_out"
            ).check(", out=").run(code)

            res = compiled(x)
            self.assertEqual(res.shape, (8 * self.world_size, 8))
            chunks = res.chunk(self.world_size)
            for r in range(self.world_size):
                self.assertTrue(chunks[r].eq(r).all())

    def _make_lc_ag_out_graph(self, num_collectives: int) -> torch.fx.Graph:
        graph = torch.fx.Graph()
        waits = []
        for i in range(num_collectives):
            x = graph.placeholder(f"x{i}")
            x.meta["val"] = torch.empty(8, 8, device=self.device)
            out = graph.placeholder(f"out{i}")
            out.meta["val"] = torch.empty(8 * self.world_size, 8, device=self.device)
            ag = graph.call_function(
                torch.ops._c10d_functional.all_gather_into_tensor_out.default,
                args=(x, self.world_size, "0"),
                kwargs={"out": out},
            )
            ag.meta["val"] = out.meta["val"]
            mm = graph.call_function(torch.ops.aten.mm.default, args=(x, x))
            mm.meta["val"] = torch.empty(8, 8, device=self.device)
            wait = graph.call_function(
                torch.ops._c10d_functional.wait_tensor.default,
                args=(out,),
            )
            wait.meta["val"] = out.meta["val"]
            waits.append(wait)
        graph.output(tuple(waits))
        return graph

    def _run_lc_ag_pass_test(self, graph: torch.fx.Graph) -> None:
        from torch._inductor.fx_passes import low_contention_collectives as lc

        old_has_multicast_support = lc._has_multicast_support
        try:
            lc._has_multicast_support = lambda device_index: True
            config_patches = {
                "aten_distributed_optimizations.low_contention_min_bytes_per_rank": 0,
                "aten_distributed_optimizations."
                "low_contention_all_gather_ce_multicast": True,
            }
            with _test_mode(), torch._inductor.config.patch(config_patches):
                lc.replace_collectives_with_low_contention(graph)
        finally:
            lc._has_multicast_support = old_has_multicast_support

    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    @skip_if_rocm_ver_lessthan_multiprocess((10, 1))
    @skip_if_lt_x_gpu(2)
    def test_low_contention_all_gather_out_rewrite_preserves_out(self) -> None:
        self._init_process()

        graph = self._make_lc_ag_out_graph(num_collectives=1)
        original_out = next(n for n in graph.nodes if n.name == "out0")
        self._run_lc_ag_pass_test(graph)

        target = torch.ops.symm_mem._low_contention_all_gather_ce_multicast_out.default
        replacement = next(n for n in graph.nodes if n.target is target)
        self.assertIs(replacement.args[2], original_out)
        self.assertFalse(
            any(
                n.target
                is torch.ops._c10d_functional.all_gather_into_tensor_out.default
                for n in graph.nodes
            )
        )

    @skipIfXpu(
        msg="symm_mem::one_shot_all_reduce_out is not implemented for XPU: https://github.com/intel/torch-xpu-ops/issues/5404"
    )
    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    @skip_if_rocm_ver_lessthan_multiprocess((10, 1))
    @skip_if_lt_x_gpu(2)
    @fresh_inductor_cache()
    def test_external_allocation_fallback(self):
        """
        When the input is not pre-allocated in symmetric memory, Inductor
        auto-inserts an identity copy to P2P.  Verify codegen + correctness.
        """
        self._init_process()

        N = 8

        def func_input_direct(x):
            return torch.ops.symm_mem.one_shot_all_reduce(x, "sum", "0")

        x_input = torch.rand(N, N, device=self.device)
        compiled_input_direct = torch.compile(func_input_direct, fullgraph=True)
        code = run_and_get_triton_code(compiled_input_direct, x_input)

        self.assertIn(
            "empty_strided_p2p",
            code,
            "Expected P2P allocation for auto-inserted copy",
        )

        compiled_result = compiled_input_direct(x_input)
        eager_result = x_input.clone()
        dist.all_reduce(eager_result, op=dist.ReduceOp.SUM)
        torch.testing.assert_close(
            compiled_result,
            eager_result,
            rtol=1e-5,
            atol=1e-5,
            msg="Auto-copy to P2P does not match eager",
        )

    @skipIfXpu(
        msg="symm_mem::one_shot_all_reduce_out is not implemented for XPU: https://github.com/intel/torch-xpu-ops/issues/5404"
    )
    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    @skip_if_rocm_ver_lessthan_multiprocess((10, 1))
    @skip_if_lt_x_gpu(2)
    @fresh_inductor_cache()
    def test_comm_buffer_inplace_prevention(self):
        """Verify scheduler correctly handles inplace for CommBufferLayout buffers."""
        self._init_process()

        N = 8
        x = torch.rand(N, N, device=self.device)
        w = torch.rand(N, N, device=self.device)

        # mm (ExternKernelOut, regular CUDA) -> pointwise (CommBufferLayout) -> allreduce
        # Should not in-places pointwise mul(P2P) into mm's buffer(regular).
        def func(x, w):
            y = torch.mm(x, w)
            z = y * 2
            return torch.ops.symm_mem.one_shot_all_reduce(z, "sum", "0")

        compiled = torch.compile(func, fullgraph=True)
        code = run_and_get_triton_code(compiled, x, w)

        self.assertIn(
            "empty_strided_p2p",
            code,
            "Expected P2P allocation in generated code",
        )
        self.assertIn(
            "one_shot_all_reduce_out",
            code,
            "Expected out-variant allreduce in generated code",
        )

        result = compiled(x, w)
        eager_y = torch.mm(x, w)
        eager_z = eager_y * 2
        eager_result = eager_z.clone()
        dist.all_reduce(eager_result, op=dist.ReduceOp.SUM)
        torch.testing.assert_close(
            result,
            eager_result,
            rtol=1e-5,
            atol=1e-5,
            msg="Compiled and eager do not match",
        )

    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    @skip_if_rocm_ver_lessthan_multiprocess((10, 1))
    @skip_if_lt_x_gpu(2)
    @fresh_inductor_cache()
    def test_custom_op_symm_mem_realization(self):
        """Test that torch.compile allocates symm_mem for custom ops with registered symm_mem_args."""
        self._init_process()

        from torch.library import Library  # noqa: SCOPED_LIBRARY

        group_name = dist.group.WORLD.group_name

        lib = Library("test_symm_realize", "DEF")  # noqa: SCOPED_LIBRARY
        lib.define(
            "my_collective(Tensor input, str reduce_op, str group_name) -> Tensor"
        )
        lib.register_symm_mem_args("my_collective", ["input"])

        @torch.library.impl(lib, "my_collective", "Meta")
        def meta_impl(input, reduce_op, group_name):
            return torch.empty_like(input)

        @torch.library.impl(lib, "my_collective", device_type.upper())
        def device_impl(input, reduce_op, group_name):
            if not symm_mem.is_symm_mem_tensor(input):
                raise ValueError(
                    f"Expected input to be a symmetric memory tensor, but got {type(input)}"
                )
            return input.clone()

        def func(x):
            x = x + 1
            return torch.ops.test_symm_realize.my_collective(x, "sum", group_name)

        compiled = torch.compile(func, fullgraph=True)
        x = torch.rand(4, 4, device=self.device)
        code = run_and_get_triton_code(compiled, x)

        # Verify that exactly one symm_mem allocation call is generated
        FileCheck().check_count("empty_strided_p2p(", 1, exactly=True).run(code)

    @skipIfXpu(
        msg="symm_mem::one_shot_all_reduce_out is not implemented for XPU: https://github.com/intel/torch-xpu-ops/issues/5404"
    )
    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    @skip_if_rocm_ver_lessthan_multiprocess((10, 1))
    @skip_if_lt_x_gpu(2)
    @fresh_inductor_cache()
    def test_symm_mem_alloc_id_no_collision_after_reseed(self):
        """Regression test for issue #192087.

        The persistent symm_mem alloc_id must stay unique across graphs even
        when the global random module is reseeded between compilations, as
        TestCase.setUp does via random.seed(). Otherwise different-sized
        allocations collide in the process-global persistent allocation map and
        fail with an allocation-size-mismatch error.
        """
        self._init_process()

        def alloc_id(n):
            def func(x):
                return torch.ops.symm_mem.one_shot_all_reduce(x + 1, "sum", "0")

            x = torch.rand(n, n, device=self.device)
            code = run_and_get_triton_code(torch.compile(func, fullgraph=True), x)
            match = re.search(r"alloc_id=(\d+)", code)
            self.assertIsNotNone(match, "expected a symm_mem allocation in the code")
            return match.group(1)

        random.seed(1234)
        id_small = alloc_id(4)
        random.seed(1234)
        id_large = alloc_id(8)
        self.assertNotEqual(id_small, id_large)


@skipIf(not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch")
class SymmMemCleanupTest(TestCase):
    @parametrize("retain_handle", [False, True])
    def test_cuda_peer_pointer_tables_cleanup(self, device, retain_handle):
        if torch.cuda.memory.get_allocator_backend() != "native":
            self.skipTest("allocation counts require the native caching allocator")
        self._run_cleanup(
            device,
            "CUDA",
            f"""
            test.assertEqual(torch.cuda.memory.get_allocator_backend(), "native")
            dist.init_process_group(
                "gloo", store=dist.HashStore(), rank=0, world_size=1
            )
            group_name = dist.group.WORLD.group_name
            warm_handle = _SymmetricMemory.rendezvous(tensor, group_name)
            del warm_handle, tensor
            torch.cuda.synchronize(device)
            baseline = torch.cuda.memory_stats(device)["allocation.all.current"]
            for _ in range(3):
                tensor = _SymmetricMemory.empty_strided_p2p(
                    (1024,), (1,), torch.float32, device
                )
                handles = [
                    _SymmetricMemory.rendezvous(tensor, group_name),
                    _SymmetricMemory.rendezvous(tensor, group_name),
                ]
                torch.cuda.synchronize(device)
                test.assertEqual(
                    torch.cuda.memory_stats(device)["allocation.all.current"],
                    baseline + 2,
                )
                if {retain_handle!r}:
                    del tensor
                    del handles[0]
                else:
                    del handles
                torch.cuda.synchronize(device)
                test.assertEqual(
                    torch.cuda.memory_stats(device)["allocation.all.current"],
                    baseline + 2,
                )
                if {retain_handle!r}:
                    del handles
                else:
                    del tensor
                torch.cuda.synchronize(device)
                test.assertEqual(
                    torch.cuda.memory_stats(device)["allocation.all.current"],
                    baseline,
                )
            dist.destroy_process_group()
            """,
            env_overrides={"TORCH_SYMM_MEM_DISABLE_MULTICAST": "1"},
        )

    # torch.cuda._utils disables cuda.bindings on ROCm, so hipMemAddressFree is
    # not covered.
    @skipIf(not _HAS_CUDA_BINDINGS, "requires cuda.bindings")
    def test_free_releases_virtual_address_range(self, device):
        # The address passed to cuMemAddressReserve is only a hint, so reserving
        # at a freed block's base lands there only if free() released the range.
        self._run_cleanup(
            device,
            "CUDA",
            """
            from torch.cuda._utils import _check_cuda_bindings, _cuda_bindings_driver as drv

            base, size = _check_cuda_bindings(drv.cuMemGetAddressRange(tensor.data_ptr()))
            del tensor
            torch.cuda.synchronize(device)
            ptr = _check_cuda_bindings(drv.cuMemAddressReserve(size, 0, base, 0))
            _check_cuda_bindings(drv.cuMemAddressFree(ptr, size))
            test.assertEqual(int(ptr), int(base))
            """,
        )

    def _run_cleanup(
        self,
        device,
        backend,
        body,
        env_overrides=None,
        *,
        expected_returncodes=(0,),
    ):
        if backend == "NCCL" and (
            not dist.is_nccl_available() or torch.cuda.nccl.version() < (2, 27, 0)
        ):
            self.skipTest("NCCL symmetric memory requires NCCL >= 2.27")
        if backend == "NVSHMEM" and not symm_mem.is_nvshmem_available():
            self.skipTest("NVSHMEM is not available")
        script = f"""
import torch
import torch.distributed as dist
from torch._C._distributed_c10d import _SymmetricMemory
from torch.testing._internal.common_utils import get_cycles_per_ms, TestCase

test = TestCase()
device = torch.device({device!r})
torch.cuda.set_device(device)
if {backend!r} == "NVSHMEM":
    dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
tensor = _SymmetricMemory.empty_strided_p2p((1024,), (1,), torch.float32, device)
"""
        env = {
            **os.environ,
            "TORCH_SYMMMEM": backend,
            "CUDA_LAUNCH_BLOCKING": "0",
            **(env_overrides or {}),
        }
        if backend == "NVSHMEM":
            # These tests are single-node. When the container has no accessible
            # IMEX channel, NVSHMEM's default fabric-handle VMM allocation fails
            # with CUDA_ERROR_NOT_PERMITTED and aborts init, so use POSIX file
            # descriptor handles unless the caller chose a handle type. Machines
            # with an accessible IMEX channel (fabric handles work) keep the default.
            if not os.access("/dev/nvidia-caps-imex-channels/channel0", os.R_OK):
                env.setdefault("NVSHMEM_CUMEM_HANDLE_TYPE", "FILE_DESCRIPTOR")
        result = subprocess.run(
            [sys.executable, "-c", script + textwrap.dedent(body)],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertIn(
            result.returncode,
            expected_returncodes,
            result.stdout + result.stderr,
        )
        return result

    @parametrize("backend", ["CUDA", "NCCL", "NVSHMEM"])
    def test_free_waits_for_pending_work(self, device, backend):
        self._run_cleanup(
            device,
            backend,
            """
            tensor.fill_(1)
            output = torch.empty_like(tensor)
            torch.add(tensor, 1, out=output)
            torch.cuda.synchronize(device)
            stream = torch.cuda.Stream(device=device)
            with torch.cuda.stream(stream):
                torch.cuda._sleep(int(500 * get_cycles_per_ms()))
                torch.add(tensor, 1, out=output)
            other_device = (device.index + 1) % torch.cuda.device_count()
            torch.cuda.set_device(other_device)
            del tensor
            test.assertEqual(torch.cuda.current_device(), other_device)
            stream.synchronize()
            test.assertEqual(output, torch.full_like(output, 2))
            """,
        )

    @skipIf(TEST_WITH_ROCM, "device-side assertions are not enabled in all ROCm builds")
    @parametrize("backend", ["CUDA", "NCCL", "NVSHMEM"])
    @parametrize("observed", [False, True])
    def test_free_after_device_assert(self, device, backend, observed):
        expected_returncodes = (0, 255) if backend == "NVSHMEM" else (0,)
        result = self._run_cleanup(
            device,
            backend,
            f"""
            handle = None
            # NVSHMEM rendezvous requires more than one rank.
            if {backend!r} != "NVSHMEM":
                dist.init_process_group(
                    "nccl" if {backend!r} == "NCCL" else "gloo",
                    store=dist.HashStore(), rank=0, world_size=1,
                    device_id=device if {backend!r} == "NCCL" else None,
                )
                handle = _SymmetricMemory.rendezvous(tensor, "0")
            condition = torch.ones((), device=device, dtype=torch.bool)
            torch._assert_async(condition)
            condition.zero_()
            torch.cuda.synchronize(device)
            torch.cuda._sleep(500_000_000)
            torch._assert_async(condition)
            if {observed!r}:
                with test.assertRaisesRegex(torch.AcceleratorError, "device-side assert"):
                    torch.cuda.synchronize(device)
            del tensor, handle
            print("cleanup completed", flush=True)
            """,
            expected_returncodes=expected_returncodes,
        )
        self.assertIn("skipping cleanup after CUDA error", result.stderr)
        self.assertIn("cleanup completed", result.stdout)


instantiate_device_type_tests(SymmMemCleanupTest, globals(), only_for="cuda")


class SymmMemSingleProcTest(TestCase):
    @requires_accelerator
    # symm_mem::stream_write_value32_ is not implemented for XPU: https://github.com/intel/torch-xpu-ops/issues/5404
    @xfailIf(TEST_XPU)
    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    def test_stream_write_value32(self):
        tensor = torch.zeros(4, dtype=torch.uint32, device=device_type)
        expect = torch.tril(torch.ones(4, 4, device=device_type)).to(torch.uint32)

        for i in range(4):
            _SymmetricMemory.stream_write_value32(tensor, i, 1)
            torch.testing.assert_close(tensor, expect[i])

        with self.assertRaises(RuntimeError):
            _SymmetricMemory.stream_write_value32(tensor, offset=-1, val=1)

        with self.assertRaises(RuntimeError):
            _SymmetricMemory.stream_write_value32(tensor, offset=0, val=4294967296)

    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    # symm_mem::memset32_ is not implemented for XPU: https://github.com/intel/torch-xpu-ops/issues/5404
    @xfailIf(TEST_XPU)
    @requires_accelerator
    def test_memset32(self):
        t = _SymmetricMemory.empty_strided_p2p(
            (64,),
            (1,),
            dtype=torch.uint32,
            device=torch.device(f"{device_type}:0"),
            group_name="0",
        ).fill_(0)

        _SymmetricMemory.memset32(t, offset=32, val=1, count=16)
        self.assertTrue(t[:32].eq(0).all())
        self.assertTrue(t[32:48].eq(1).all())
        self.assertTrue(t[48:].eq(0).all())

        with self.assertRaisesRegex(
            RuntimeError, "input must be a flat, contiguous uint32 tensor"
        ):
            _SymmetricMemory.memset32(t.view(8, 8), offset=0, val=1, count=1)

        with self.assertRaisesRegex(
            RuntimeError, "input must be a flat, contiguous uint32 tensor"
        ):
            _SymmetricMemory.memset32(t.view(torch.float32), offset=0, val=1, count=1)

        with self.assertRaisesRegex(
            RuntimeError, "offset must be greater than or equal to 0"
        ):
            _SymmetricMemory.memset32(t, offset=-1, val=1, count=1)

        with self.assertRaisesRegex(
            RuntimeError, r"val must be in the range of.*\(uint32_t\)"
        ):
            _SymmetricMemory.memset32(t, offset=0, val=4294967296, count=1)

        with self.assertRaisesRegex(RuntimeError, "count must be a positive integer"):
            _SymmetricMemory.memset32(t, offset=0, val=1, count=-1)

        with self.assertRaisesRegex(RuntimeError, "count must be a positive integer"):
            _SymmetricMemory.memset32(t, offset=0, val=1, count=0)

        with self.assertRaisesRegex(
            RuntimeError, r"offset \+ count.*exceeded the numel of the input"
        ):
            _SymmetricMemory.memset32(t, offset=64, val=1, count=1)

        with self.assertRaisesRegex(
            RuntimeError, r"offset \+ count.*exceeded the numel of the input"
        ):
            _SymmetricMemory.memset32(t, offset=0, val=1, count=65)

        _SymmetricMemory.memset32(t, offset=0, val=1, count=64)
        _SymmetricMemory.memset32(t, offset=63, val=1, count=1)

    @requires_accelerator
    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    def test_is_symm_mem_enabled_for_group(self):
        # Rendezvous no longer requires enable_symm_mem_for_group, so
        # is_symm_mem_enabled_for_group must not require it either
        # (https://github.com/pytorch/pytorch/issues/193027).
        self.assertFalse(symm_mem.is_symm_mem_enabled_for_group("unregistered_group"))
        store = FakeStore()
        dist.init_process_group(backend="fake", rank=0, world_size=2, store=store)
        try:
            group_name = dist.group.WORLD.group_name
            self.assertTrue(symm_mem.is_symm_mem_enabled_for_group(group_name))
            self.assertFalse(
                symm_mem.is_symm_mem_enabled_for_group("unregistered_group")
            )
            with _test_mode(group_names={"mocked_group"}):
                self.assertTrue(symm_mem.is_symm_mem_enabled_for_group("mocked_group"))
                self.assertFalse(symm_mem.is_symm_mem_enabled_for_group(group_name))
        finally:
            dist.destroy_process_group()


@instantiate_parametrized_tests
@requires_accelerator_p2p_access()
class SymmMemPoolTest(MultiProcContinuousTest):
    @property
    def device(self) -> torch.device:
        return torch.device(device_type, self.local_rank)

    def _init_process(self):
        device_module.set_device(self.device)
        torch.manual_seed(42 + self.rank)

    @skipIfXpu(
        msg="symm_mem::one_shot_all_reduce is not implemented for XPU: https://github.com/intel/torch-xpu-ops/issues/6000"
    )
    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    # Same gfx950 CI runner failure family as test_mempool_large_alloc_barrier:
    # the first device-side atomic on the peer's signal pad in
    # one_shot_all_reduce never completes and the test hangs until the per-test
    # timeout (SR-IOV virtual functions); passes on gfx950 outside those runners
    # and on the mi300 runners with the same image.
    @skip_if_rocm_arch_multiprocess(MI350_ARCH)
    @skip_if_lt_x_gpu(2)
    def test_mempool_tensor_factory(self):
        self._init_process()
        group_name = dist.group.WORLD.group_name

        dtype = torch.float
        numel = 1024

        mempool = symm_mem.get_mem_pool(self.device)

        with device_module.use_mem_pool(mempool):
            tensor = torch.arange(numel, dtype=dtype, device=self.device)

        # Rendezvous should not error out
        symm_mem.rendezvous(tensor, group=group_name)
        tensor = torch.ops.symm_mem.one_shot_all_reduce(tensor, "sum", group_name)
        expected = (
            torch.arange(numel, dtype=dtype, device=self.device) * self.world_size
        )
        self.assertEqual(tensor, expected)

    @skipIfXpu(
        msg="symm_mem::one_shot_all_reduce is not implemented for XPU: https://github.com/intel/torch-xpu-ops/issues/6000"
    )
    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    @skip_if_lt_x_gpu(2)
    def test_mempool_other_device_current(self):
        # A pool routes allocations only on its own device.
        self._init_process()
        ndev = device_module.device_count()
        other = torch.device(device_type, (self.local_rank + 1) % ndev)
        get_pool = symm_mem.get_mem_pool
        with device_module.device(other):
            t = symm_mem.empty(64, device=self.device)
            pool_of_current = get_pool(device_type)
        self.assertTrue(symm_mem.is_symm_mem_tensor(t))
        self.assertIs(pool_of_current, get_pool(other))
        self.assertIs(get_pool(device_type), get_pool(self.device))

    @skipIfXpu(
        msg="SymmetricMemory MemPool has no XPU backend: https://github.com/intel/torch-xpu-ops/issues/5404"
    )
    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    @skip_if_lt_x_gpu(2)
    @skip_if_rocm_ver_lessthan_multiprocess((10, 1))
    def test_mempool_compute_ops(self):
        self._init_process()
        group_name = dist.group.WORLD.group_name

        dtype = torch.float
        dim = 1024
        w = torch.ones(dim, dim, dtype=dtype, device=self.device)
        x = torch.ones(1, dim, dtype=dtype, device=self.device)

        mempool = symm_mem.get_mem_pool(self.device)

        with device_module.use_mem_pool(mempool):
            y = torch.mm(x, w)

        # One-shot all-reduce should not error out
        y = torch.ops.symm_mem.one_shot_all_reduce(y, "sum", group_name)
        expected = torch.mm(x, w) * self.world_size
        self.assertEqual(y, expected)

    def _mempool_barrier_roundtrip(self, mempool, numel, dtype, group_name):
        # Allocate a symmetric tensor from the pool, then run a bounded
        # barrier / buffer round-trip. A polluted signal pad would deadlock the
        # CAS barrier, so timeout_ms makes a regression fail cleanly.
        with device_module.use_mem_pool(mempool):
            t = torch.empty(numel, dtype=dtype, device=self.device)
        hdl = symm_mem.rendezvous(t, group=group_name)
        t.fill_(self.rank)
        hdl.barrier(timeout_ms=60000)
        for peer in range(self.world_size):
            buf = hdl.get_buffer(peer, (numel,), dtype)
            self.assertTrue(buf.eq(peer).all())
        hdl.barrier(timeout_ms=60000)
        return t, hdl

    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    # Same gfx950 CI runner failure family as test_mempool_large_alloc_barrier:
    # the worker dies with hipErrorLaunchFailure on the first peer signal-pad
    # access (SR-IOV virtual functions); passes on gfx950 outside those runners
    # and on the mi300 runners with the same image.
    @skip_if_rocm_arch_multiprocess(MI350_ARCH)
    @skip_if_lt_x_gpu(2)
    def test_mempool_recycled_alloc_signal_pad(self):
        # Regression test for the signal-pad pollution bug: the symmetric
        # allocator (ncclMemAlloc / cuMemCreate) does not zero memory, so a
        # fresh allocation whose region is recycled from a previously-used block
        # could start the CAS-based barrier() protocol from a non-zero signal
        # pad and deadlock. alloc() zeros the pad up front. Allocate from the
        # SymmMem MemPool and run a barrier round-trip, free, then allocate the
        # same size again (recycling the freed block) and confirm the round-trip
        # still works on the recycled region.
        self._init_process()
        group_name = dist.group.WORLD.group_name
        mempool = symm_mem.get_mem_pool(self.device)
        numel, dtype = 1024, torch.float

        t1, hdl1 = self._mempool_barrier_roundtrip(mempool, numel, dtype, group_name)
        del hdl1, t1
        t2, hdl2 = self._mempool_barrier_roundtrip(mempool, numel, dtype, group_name)
        del hdl2, t2

    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    # On the gfx950 CI distributed runners (SR-IOV virtual functions) the
    # rendezvous succeeds but barrier_kernel's first atomic on the peer's signal
    # pad memory-faults; passes on gfx950 outside those runners and on the mi300
    # runners with the same image. Skipped on that arch until the runner P2P
    # path is understood.
    @skip_if_rocm_arch_multiprocess(MI350_ARCH)
    @skip_if_lt_x_gpu(2)
    def test_mempool_large_alloc_barrier(self):
        # alloc() only zeros the signal pad, not the whole (much larger) data
        # buffer. Confirm the signaling protocol still initializes correctly on
        # a large allocation: run a barrier / buffer round-trip and check data.
        self._init_process()
        group_name = dist.group.WORLD.group_name
        mempool = symm_mem.get_mem_pool(self.device)
        numel, dtype = 4 * 1024 * 1024, torch.float
        self._mempool_barrier_roundtrip(mempool, numel, dtype, group_name)

    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    @skip_if_lt_x_gpu(2)
    def test_mempool_storage_reuse(self):
        """MemPool with no_split=True returns the same VA for same-size allocs."""
        self._init_process()

        mempool = symm_mem.get_mem_pool(self.device)
        numel = 1024
        dtype = torch.float

        with device_module.use_mem_pool(mempool):
            t1 = torch.empty(numel, dtype=dtype, device=self.device)
        ptr1 = t1.data_ptr()
        del t1

        with device_module.use_mem_pool(mempool):
            t2 = torch.empty(numel, dtype=dtype, device=self.device)
        ptr2 = t2.data_ptr()

        self.assertEqual(
            ptr1,
            ptr2,
            "MemPool should return the same storage block for same-size re-allocation",
        )

    @skipIf(
        not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch"
    )
    @skip_if_lt_x_gpu(2)
    def test_symm_mem_empty_storage_reuse(self):
        """symm_mem.empty() reuses storage across alloc/free cycles via the MemPool."""
        self._init_process()

        size = (1024,)
        stride = (1,)
        alloc_id = 13 + random.randint(0, 2147483647)
        dtype = torch.float

        # We must use the alloc_id argument to guarantee the reuse of previously
        # allocated memory
        t1 = _SymmetricMemory.empty_strided_p2p(
            size, stride, dtype=dtype, device=self.device, alloc_id=alloc_id
        )
        ptr1 = t1.data_ptr()
        del t1

        t2 = _SymmetricMemory.empty_strided_p2p(
            size, stride, dtype=dtype, device=self.device, alloc_id=alloc_id
        )
        ptr2 = t2.data_ptr()

        self.assertEqual(
            ptr1,
            ptr2,
            "symm_mem.empty() should reuse the same storage block via the implicit MemPool",
        )


@requires_cuda
@skipIf(TEST_WITH_ROCM, "NCCL symmetric memory is not supported on ROCm")
@skipIf(not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this ROCm arch")
class ExternalNcclCommRegistrationTest(TestCase):
    """Tests for the external NCCL comm registration API
    (``register_external_nccl_comm`` and the ``NcclCommRegistration`` handle
    from ``torch.distributed._symmetric_memory._nccl``), exercised against a
    *real* ``ncclComm_t``.

    The comm is created in-process via NCCL's ``ncclCommInitAll`` (single
    rank, single GPU) through ctypes, so no live multi-rank job is needed.
    These run the real C++ registry path: register the real pointer into the
    per-device ``NCCLDevCommManager`` and unregister via the handle.
    """

    def _make_real_comm(self, device_index: int = 0) -> int:
        """Create a real 1-rank ncclComm on ``device_index`` and return its
        pointer as an int. The comm is destroyed at test teardown."""
        import ctypes

        # The registration entry point only exists in NCCL builds with
        # symm-mem device support; skip otherwise.
        try:
            from torch._C._distributed_c10d import (  # noqa: F401
                _register_external_nccl_comm,
            )
        except ImportError:
            self.skipTest("PyTorch built without NCCL symmetric-memory device support")

        try:
            nccl = ctypes.CDLL("libnccl.so.2")
        except OSError as e:
            self.skipTest(f"libnccl.so.2 not loadable: {e}")

        nccl.ncclCommInitAll.restype = ctypes.c_int
        nccl.ncclCommInitAll.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
        ]
        nccl.ncclCommDestroy.restype = ctypes.c_int
        nccl.ncclCommDestroy.argtypes = [ctypes.c_void_p]

        device_module.set_device(device_index)
        comm = ctypes.c_void_p()
        devs = (ctypes.c_int * 1)(device_index)
        ret = nccl.ncclCommInitAll(ctypes.byref(comm), 1, devs)
        if ret != 0 or not comm.value:
            self.skipTest(f"ncclCommInitAll failed (ret={ret})")
        # Destroy the comm after the test (LIFO; runs after the test body has
        # already unregistered it).
        self.addCleanup(nccl.ncclCommDestroy, ctypes.c_void_p(comm.value))
        return comm.value

    def test_register_unregister_real_comm(self) -> None:
        comm_ptr = self._make_real_comm()
        reg = register_external_nccl_comm("ext_nccl_reg_basic", comm_ptr, "cuda:0")
        self.assertIsInstance(reg, NcclCommRegistration)
        self.assertTrue(reg._active)
        self.assertEqual(reg._group_name, "ext_nccl_reg_basic")
        self.assertEqual(reg._device, torch.device("cuda:0"))

        reg.unregister()
        self.assertFalse(reg._active)
        reg.unregister()  # idempotent: second call is a no-op, must not raise

    def test_register_holds_and_drops_comm_ref(self) -> None:
        # When a source comm object is passed, the handle keeps a strong ref
        # to it (so a stray `del comm` can't dangle the registered pointer)
        # and releases it on unregister.
        comm_ptr = self._make_real_comm()
        sentinel = object()
        reg = register_external_nccl_comm(
            "ext_nccl_reg_ref", comm_ptr, "cuda:0", comm=sentinel
        )
        self.assertIs(reg._comm, sentinel)
        reg.unregister()
        self.assertIsNone(reg._comm)

    def test_context_manager_real_comm(self) -> None:
        comm_ptr = self._make_real_comm()
        reg = register_external_nccl_comm("ext_nccl_reg_cm", comm_ptr, "cuda:0")
        with reg as entered:
            self.assertIs(entered, reg)
            self.assertTrue(reg._active)
        # __exit__ unregisters.
        self.assertFalse(reg._active)

    def test_register_null_pointer_raises(self) -> None:
        # The registration helper rejects a null comm pointer before touching
        # the registry (C++ TORCH_CHECK).
        try:
            from torch._C._distributed_c10d import (  # noqa: F401
                _register_external_nccl_comm,
            )
        except ImportError:
            self.skipTest("PyTorch built without NCCL symmetric-memory device support")
        with self.assertRaises(RuntimeError):
            register_external_nccl_comm("ext_nccl_reg_null", 0, "cuda:0")


if __name__ == "__main__":
    run_tests()
