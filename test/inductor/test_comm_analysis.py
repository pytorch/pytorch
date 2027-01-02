# Owner(s): ["module: inductor"]

import contextlib
import unittest
import warnings
from types import SimpleNamespace
from unittest import mock

import torch
import torch.distributed as dist
from torch.fx.experimental.proxy_tensor import make_fx
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import (
    HardwareClassification,
    run_tests,
    skipIfXpu,
    TestCase,
)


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
    hw_classification = HardwareClassification.CUDA

    def setUp(self):
        super().setUp()
        from torch._inductor.comm_analysis import get_gpu_type

        self.addCleanup(get_gpu_type.cache_clear)
        for patcher in (
            mock.patch.object(torch.version, "hip", "7.0"),
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "device_count", return_value=2),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    @contextlib.contextmanager
    def _on_arch(self, arch, major):
        from torch._inductor.comm_analysis import get_gpu_type

        props = SimpleNamespace(gcnArchName=arch, major=major)
        get_gpu_type.cache_clear()
        with mock.patch.object(torch.cuda, "get_device_properties", return_value=props):
            yield
        get_gpu_type.cache_clear()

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


@unittest.skipIf(not dist.is_available(), "Distributed not available, skipping tests")
class TestNcclEstimateDeviceResolution(TestCase):
    hw_classification = HardwareClassification.CUDA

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

    def _destroy_pg(self):
        dist.destroy_process_group()

    def test_fake_backend_falls_back_to_analytical(self):
        """FAKE backend: _nccl_estimate returns None, falls back to analytical formula."""
        pg, group_name, group_size = self._init_pg("fake")
        try:
            node = _get_all_gather_node(group_size, group_name)
            from torch._inductor.comm_analysis import (
                estimate_nccl_collective_runtime_from_fx_node,
                get_gpu_type,
            )

            est_ms = estimate_nccl_collective_runtime_from_fx_node(
                node, use_nccl_estimator=True
            )
            if get_gpu_type() is None:
                self.assertEqual(est_ms, 0)
            else:
                self.assertGreater(est_ms, 0)

            est_ms_analytical = estimate_nccl_collective_runtime_from_fx_node(
                node, use_nccl_estimator=False
            )
            self.assertEqual(est_ms, est_ms_analytical)
        finally:
            self._destroy_pg()


class TestEstimateDeviceResolution(TestCase):
    """
    Tests for the device resolution fix in _nccl_estimate() inside
    estimate_nccl_collective_runtime_from_fx_node.
    """

    hw_classification = HardwareClassification.ACCELERATOR

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        backend_str = dist.get_default_backend_for_device(cls.device_type)
        if not dist.is_available() or not dist.is_backend_available(backend_str):
            raise unittest.SkipTest("Distributed not available, skipping tests")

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

    @skipIfXpu(
        msg="XCCL does not implement supportsTimeEstimation(): "
        "https://github.com/intel/torch-xpu-ops/issues/5405"
    )
    def test_multi_backend_pg_resolves_to_nccl(self, device):
        """
        Multi-backend PG ("cpu:gloo,cuda:nccl"): We should resolve to the accelerator's backend.
        """
        torch.get_device_module(device).set_device(0)
        accel_backend = dist.get_default_backend_for_device(device)
        pg, group_name, group_size = self._init_pg_real_store(
            f"cpu:gloo,{torch.device(device).type}:{accel_backend}"
        )
        try:
            from torch.distributed.distributed_c10d import _get_pg_default_device

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FutureWarning)
                default_device = _get_pg_default_device(pg)
            self.assertEqual(default_device, torch.device("cpu"))

            nccl_backend = pg._get_backend(torch.device(device))
            self.assertTrue(nccl_backend._supports_time_estimate)

            gloo_backend = pg._get_backend(torch.device("cpu"))
            self.assertFalse(gloo_backend._supports_time_estimate)
        finally:
            self._destroy_pg()

    @skipIfXpu(
        msg="XCCL does not implement supportsTimeEstimation(): "
        "https://github.com/intel/torch-xpu-ops/issues/5405"
    )
    def test_single_nccl_backend_resolves_correctly(self, device):
        """Single NCCL backend PG: accelerator device resolves to a backend with time estimation."""
        torch.get_device_module(device).set_device(0)
        pg, group_name, group_size = self._init_pg_real_store(
            dist.get_default_backend_for_device(device)
        )
        try:
            backend = pg._get_backend(torch.device(device))
            self.assertTrue(backend._supports_time_estimate)
        finally:
            self._destroy_pg()

    def test_nccl_estimate_uses_collective_tensor_device(self):
        """The NCCL time estimator queries the collective's own device, not cuda."""
        from torch._inductor.comm_analysis import (
            estimate_nccl_collective_runtime_from_fx_node,
        )
        from torch.distributed.distributed_c10d import Backend

        graph = torch.fx.Graph()
        inp = graph.placeholder("inp")
        inp.meta["val"] = torch.empty(4, dtype=torch.float32, device="cpu")
        node = graph.call_function(
            torch.ops._c10d_functional.all_gather_into_tensor.default,
            args=(inp, 2, "pg"),
        )
        node.meta["val"] = torch.empty(8, dtype=torch.float32, device="cpu")

        backend = SimpleNamespace(_supports_time_estimate=True)
        pg = mock.Mock()
        pg._get_backend.return_value = backend
        pg.size.return_value = 2

        class StopBeforeCollective(Exception):
            pass

        class FakeEstimatorContext:
            def __enter__(self):
                # Stop before issuing the real collective inside the context.
                raise StopBeforeCollective

            def __exit__(self, *exc_info):
                return False

        def fake_time_estimator(group, device):
            self.assertEqual(group, pg)
            self.assertEqual(device, torch.device("cpu"))
            return FakeEstimatorContext()

        with (
            mock.patch(
                "torch._inductor.fx_passes.bucketing._resolve_group_name",
                return_value="pg",
            ),
            mock.patch(
                "torch.distributed.distributed_c10d._get_group_size_by_name",
                return_value=2,
            ),
            mock.patch(
                "torch.distributed.distributed_c10d._resolve_process_group",
                return_value=pg,
            ),
            mock.patch(
                "torch.distributed.distributed_c10d.get_backend",
                return_value=Backend.NCCL,
            ),
            mock.patch(
                "torch.distributed._time_estimator", side_effect=fake_time_estimator
            ),
            mock.patch(
                "torch._inductor.comm_analysis.estimate_fx_collective_size",
                return_value=16,
            ),
            mock.patch(
                "torch._inductor.comm_analysis.get_collective_type_from_kernel_name",
                return_value=None,
            ),
        ):
            with self.assertRaises(StopBeforeCollective):
                estimate_nccl_collective_runtime_from_fx_node(
                    node, use_nccl_estimator=True
                )

        pg._get_backend.assert_called_once_with(torch.device("cpu"))

    def test_missing_tensor_metadata_falls_back_to_analytical(self):
        """Without tensor metadata the estimator falls back to the analytical model."""
        from torch._inductor.comm_analysis import (
            estimate_nccl_collective_runtime_from_fx_node,
            NCCL_COLL,
        )
        from torch.distributed.distributed_c10d import Backend

        graph = torch.fx.Graph()
        inp = graph.placeholder("inp")
        node = graph.call_function(
            torch.ops._c10d_functional.all_gather_into_tensor.default,
            args=(inp, 2, "pg"),
        )
        pg = mock.Mock()

        with (
            mock.patch(
                "torch._inductor.fx_passes.bucketing._resolve_group_name",
                return_value="pg",
            ),
            mock.patch(
                "torch.distributed.distributed_c10d._get_group_size_by_name",
                return_value=2,
            ),
            mock.patch(
                "torch._inductor.comm_analysis.estimate_fx_collective_size",
                return_value=16,
            ),
            mock.patch(
                "torch._inductor.comm_analysis.get_collective_type_from_kernel_name",
                return_value=NCCL_COLL.ALL_GATHER,
            ),
            mock.patch(
                "torch.distributed.distributed_c10d._resolve_process_group",
                return_value=pg,
            ),
            mock.patch(
                "torch.distributed.distributed_c10d.get_backend",
                return_value=Backend.NCCL,
            ),
            mock.patch("torch.distributed._time_estimator") as time_estimator,
        ):
            est_ms = estimate_nccl_collective_runtime_from_fx_node(
                node, use_nccl_estimator=True
            )
            est_ms_analytical = estimate_nccl_collective_runtime_from_fx_node(
                node, use_nccl_estimator=False
            )

        pg._get_backend.assert_not_called()
        time_estimator.assert_not_called()
        self.assertEqual(est_ms, est_ms_analytical)
        self.assertGreater(est_ms, 0)


instantiate_device_type_tests(TestEstimateDeviceResolution, globals(), except_for="cpu")

if __name__ == "__main__":
    run_tests()
