# Owner(s): ["module: inductor"]

import contextlib
import sys
import unittest
import warnings
from types import SimpleNamespace
from unittest import mock

import torch
import torch.distributed as dist


if not dist.is_available():
    print("Distributed not available, skipping tests", file=sys.stderr)
    sys.exit(0)

try:
    from torch.testing._internal.common_distributed import (
        requires_accelerator_dist_backend,
    )
except ImportError:
    print("common_distributed not importable, skipping tests", file=sys.stderr)
    sys.exit(0)

from torch.fx.experimental.proxy_tensor import make_fx
from torch.testing._internal.common_utils import run_tests, skipIfXpu, TestCase


device_type = (
    acc.type if (acc := torch.accelerator.current_accelerator(True)) else "cpu"
)
device_module = torch.get_device_module(device_type)


def _get_all_gather_node(group_size, group_name):
    """Trace a simple all_gather function and return the collective FX node."""

    def func(inp, group_size, group_name):
        out = torch.ops._c10d_functional.all_gather_into_tensor(
            inp, group_size, group_name
        )
        wait = torch.ops._c10d_functional.wait_tensor(out)
        return wait

    gm = make_fx(func)(torch.ones(4, 4), group_size, group_name)
    for n in gm.graph.nodes:
        if n.op == "call_function" and "all_gather_into_tensor" in str(n.target):
            return n
    raise RuntimeError("No all_gather_into_tensor node found in traced graph")


class TestRocmCommAnalysis(TestCase):
    def setUp(self):
        super().setUp()
        from torch._inductor.comm_analysis import _get_cuda_gpu_type

        self.addCleanup(_get_cuda_gpu_type.cache_clear)
        for patcher in (
            mock.patch(
                "torch._inductor.comm_analysis._get_device_type_str", return_value="cuda"
            ),
            mock.patch.object(torch.version, "hip", "7.0"),
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "device_count", return_value=2),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    @contextlib.contextmanager
    def _on_arch(self, arch, major):
        from torch._inductor.comm_analysis import _get_cuda_gpu_type

        props = SimpleNamespace(gcnArchName=arch, major=major)
        _get_cuda_gpu_type.cache_clear()
        with mock.patch.object(torch.cuda, "get_device_properties", return_value=props):
            yield
        _get_cuda_gpu_type.cache_clear()

    def test_cdna_keeps_gpu_model(self):
        from torch._inductor.comm_analysis import get_gpu_type, NVIDIA_GPU_TYPE

        for arch in ("gfx90a:sramecc+:xnack-", "gfx942:sramecc+:xnack-", "gfx950"):
            with self.subTest(arch=arch), self._on_arch(arch, 9):
                self.assertEqual(get_gpu_type(), NVIDIA_GPU_TYPE.HOPPER)

    def test_rdna_has_no_model(self):
        from torch._inductor.comm_analysis import (
            compute_min_saturation_bytes,
            detect_interconnect,
            get_gpu_type,
            get_intra_node_bw,
            InterconnectType,
            NCCL_COLL,
        )

        for arch, major in (("gfx1030", 10), ("gfx1100", 11), ("gfx1201", 12)):
            with self.subTest(arch=arch), self._on_arch(arch, major):
                self.assertEqual(
                    (get_gpu_type(), detect_interconnect(2), get_intra_node_bw()),
                    (None, InterconnectType.UNKNOWN, 0.0),
                )
                self.assertEqual(
                    compute_min_saturation_bytes(2, NCCL_COLL.ALL_GATHER), 0
                )

    def test_rdna_uses_configured_bandwidth(self):
        from torch._inductor.comm_analysis import (
            compute_min_saturation_bytes,
            estimate_nccl_collective_runtime_impl,
            NCCL_COLL,
        )

        def estimates():
            return (
                estimate_nccl_collective_runtime_impl(
                    64 * 1024 * 1024, 2, NCCL_COLL.ALL_GATHER
                ),
                compute_min_saturation_bytes(2, NCCL_COLL.ALL_GATHER),
            )

        with self._on_arch("gfx1100", 11):
            self.assertEqual(estimates(), (0, 0))
            with torch._inductor.config.patch(intra_node_bw=50):
                slow_time, low_sat = estimates()
            with torch._inductor.config.patch(intra_node_bw=100):
                fast_time, high_sat = estimates()
        self.assertGreater(slow_time, fast_time)
        self.assertGreater(fast_time, 0)
        self.assertGreater(high_sat, low_sat)
        self.assertGreater(low_sat, 0)


class TestNcclEstimateDeviceResolution(TestCase):
    """
    Tests for the device resolution fix in _nccl_estimate() inside
    estimate_nccl_collective_runtime_from_fx_node.
    """

    def _init_pg(self, backend, world_size=2):
        from torch.testing._internal.distributed.fake_pg import FakeStore

        store = FakeStore()
        dist.init_process_group(
            backend=backend, rank=0, world_size=world_size, store=store
        )
        pg = dist.group.WORLD
        group_name = "test_comm_analysis"
        torch._C._distributed_c10d._register_process_group(group_name, pg)
        return pg, group_name, pg.size()

    def _init_pg_real_store(self, backend, world_size=1):
        store = dist.HashStore()
        dist.init_process_group(
            backend=backend, rank=0, world_size=world_size, store=store
        )
        pg = dist.group.WORLD
        group_name = "test_comm_analysis"
        torch._C._distributed_c10d._register_process_group(group_name, pg)
        return pg, group_name, pg.size()

    def _destroy_pg(self):
        dist.destroy_process_group()

    def test_fake_backend_uses_tensor_device_and_group(self):
        from torch._inductor import comm_analysis as comm

        registry = mock.patch.object(comm, "_collective_cost_estimators", {})
        registry.start()
        self.addCleanup(registry.stop)
        pg, group_name, group_size = self._init_pg("fake")
        try:
            node = _get_all_gather_node(group_size, group_name)
            from torch._inductor.comm_analysis import (
                estimate_nccl_collective_runtime_from_fx_node,
                NCCL_COLL,
                register_collective_cost_estimator,
            )

            estimator = mock.Mock(return_value=2.5)
            register_collective_cost_estimator("cpu", estimator)
            self.addCleanup(register_collective_cost_estimator, "cpu", None)
            with mock.patch(
                "torch._inductor.comm_analysis._get_device_type_str", return_value="xpu"
            ):
                self.assertEqual(
                    estimate_nccl_collective_runtime_from_fx_node(node), 2.5
                )
            estimator.assert_called_once_with(
                192, group_size, NCCL_COLL.ALL_GATHER, group_name
            )
        finally:
            self._destroy_pg()

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @unittest.skipUnless(torch.accelerator.is_available(), "requires an accelerator")
    @skipIfXpu(
        msg="XCCL does not implement supportsTimeEstimation(): "
        "https://github.com/intel/torch-xpu-ops/issues/5405"
    )
    def test_multi_backend_pg_resolves_to_nccl(self):
        """
        Multi-backend PG ("cpu:gloo,cuda:nccl"): We should resolve to the accelerator's backend.
        """
        device_module.set_device(0)
        accel_backend = dist.get_default_backend_for_device(device_type)
        pg, group_name, group_size = self._init_pg_real_store(
            f"cpu:gloo,{device_type}:{accel_backend}"
        )
        try:
            from torch.distributed.distributed_c10d import _get_pg_default_device

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FutureWarning)
                default_device = _get_pg_default_device(pg)
            self.assertEqual(default_device, torch.device("cpu"))

            nccl_backend = pg._get_backend(torch.device(device_type))
            self.assertTrue(nccl_backend._supports_time_estimate)

            gloo_backend = pg._get_backend(torch.device("cpu"))
            self.assertFalse(gloo_backend._supports_time_estimate)
        finally:
            self._destroy_pg()

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @unittest.skipUnless(torch.accelerator.is_available(), "requires an accelerator")
    @skipIfXpu(
        msg="XCCL does not implement supportsTimeEstimation(): "
        "https://github.com/intel/torch-xpu-ops/issues/5405"
    )
    def test_single_nccl_backend_resolves_correctly(self):
        """Single NCCL backend PG: accelerator device resolves to a backend with time estimation."""
        device_module.set_device(0)
        pg, group_name, group_size = self._init_pg_real_store(
            dist.get_default_backend_for_device(device_type)
        )
        try:
            backend = pg._get_backend(torch.device(device_type))
            self.assertTrue(backend._supports_time_estimate)
        finally:
            self._destroy_pg()


class TestCollectiveCostEstimatorRegistry(TestCase):
    """Tests for backend-specific collective cost estimator registration."""

    def setUp(self):
        super().setUp()
        from torch._inductor import comm_analysis as comm

        registry = mock.patch.object(comm, "_collective_cost_estimators", {})
        registry.start()
        self.addCleanup(registry.stop)

    def test_accelerator_probe_retries_before_caching(self):
        from torch._inductor import comm_analysis as comm

        with (
            mock.patch.object(comm, "_accelerator_device_type", None),
            mock.patch.object(
                torch.accelerator,
                "current_accelerator",
                side_effect=[RuntimeError("transient"), None, torch.device("xpu")],
            ) as probe,
            mock.patch.object(
                comm, "_get_cuda_gpu_type", return_value=comm.NVIDIA_GPU_TYPE.AMPERE
            ),
            mock.patch.object(comm, "_cuda_has_nvlink", return_value=True),
        ):
            self.assertEqual(comm.get_gpu_type(), comm.NVIDIA_GPU_TYPE.AMPERE)
            self.assertTrue(comm._has_nvlink())
            self.assertEqual(comm.detect_interconnect(8), comm.InterconnectType.UNKNOWN)
            self.assertIsNone(comm.get_gpu_type())
            self.assertFalse(comm._has_nvlink())
            self.assertEqual(probe.call_count, 3)
            probe.assert_has_calls([mock.call(check_available=True)] * 3)

    def test_non_cuda_saturation_uses_only_configured_bandwidth(self):
        from torch._inductor import comm_analysis as comm

        with (
            mock.patch.object(comm, "_accelerator_device_type", "xpu"),
            mock.patch.object(torch, "get_device_module") as device_module,
            torch._inductor.config.patch(intra_node_bw=None, inter_node_bw=None),
        ):
            device_module.return_value.device_count.return_value = 8
            self.assertEqual(
                comm.compute_min_saturation_bytes(8, comm.NCCL_COLL.ALL_GATHER), 0
            )
            with torch._inductor.config.patch(intra_node_bw=50):
                self.assertGreater(
                    comm.compute_min_saturation_bytes(8, comm.NCCL_COLL.ALL_GATHER), 0
                )

    def test_registered_estimator_takes_precedence(self):
        from torch._inductor.comm_analysis import (
            estimate_nccl_collective_runtime_impl,
            NCCL_COLL,
            register_collective_cost_estimator,
        )

        register_collective_cost_estimator("cuda", lambda *args: 42)
        try:
            estimate = estimate_nccl_collective_runtime_impl(
                1024, 8, NCCL_COLL.ALL_REDUCE, device_type="cuda"
            )
            self.assertIs(type(estimate), float)
            self.assertEqual(estimate, 42.0)
        finally:
            register_collective_cost_estimator("cuda", None)
        # After unregistering, the built-in analytical model is used again.
        with mock.patch(
            "torch._inductor.comm_analysis._nccl_best_algo_time",
            return_value=(750.0, None, None),
        ) as model:
            self.assertEqual(
                estimate_nccl_collective_runtime_impl(
                    1024, 8, NCCL_COLL.ALL_REDUCE, device_type="cuda"
                ),
                0.75,
            )
            model.assert_called_once_with(1024, 8, NCCL_COLL.ALL_REDUCE)

    def test_trivial_inputs_short_circuit_before_registry(self):
        # group_size <= 1 and UNSUPPORTED collectives return 0 without
        # consulting the registry.
        from torch._inductor.comm_analysis import (
            estimate_nccl_collective_runtime_impl,
            NCCL_COLL,
            register_collective_cost_estimator,
        )

        calls = []

        def estimator(*args):  # type: ignore[no-untyped-def]
            calls.append(args)
            return 42.0

        register_collective_cost_estimator("cuda", estimator)
        try:
            self.assertEqual(
                estimate_nccl_collective_runtime_impl(
                    1024, 1, NCCL_COLL.ALL_REDUCE, device_type="cuda"
                ),
                0,
            )
            self.assertEqual(
                estimate_nccl_collective_runtime_impl(
                    1024, 8, NCCL_COLL.UNSUPPORTED, device_type="cuda"
                ),
                0,
            )
        finally:
            register_collective_cost_estimator("cuda", None)
        self.assertEqual(calls, [])

    def test_unregistered_non_cuda_is_unsupported(self):
        # Device types without a registered estimator have no calibrated cost
        # model: estimation returns None so callers can disable cost-based
        # optimizations until a backend-specific estimator is registered.
        from torch._inductor.comm_analysis import (
            estimate_nccl_collective_runtime_impl,
            has_collective_cost_model,
            NCCL_COLL,
        )

        self.assertIsNone(
            estimate_nccl_collective_runtime_impl(
                1024, 8, NCCL_COLL.ALL_REDUCE, device_type="npu"
            )
        )
        self.assertFalse(has_collective_cost_model("npu"))
        # CUDA keeps the built-in NCCL-calibrated analytical model.
        self.assertTrue(has_collective_cost_model("cuda"))
        self.assertIsNotNone(
            estimate_nccl_collective_runtime_impl(
                1024, 8, NCCL_COLL.ALL_REDUCE, device_type="cuda"
            )
        )

    def test_has_collective_cost_model_with_registered_estimator(self):
        from torch._inductor.comm_analysis import (
            has_collective_cost_model,
            register_collective_cost_estimator,
        )

        self.assertFalse(has_collective_cost_model("npu"))
        register_collective_cost_estimator("npu", lambda *args: 1.0)
        try:
            self.assertTrue(has_collective_cost_model("npu"))
        finally:
            register_collective_cost_estimator("npu", None)
        self.assertFalse(has_collective_cost_model("npu"))


if __name__ == "__main__":
    run_tests()
