# Owner(s): ["oncall: distributed"]

import errno
import os
import subprocess
import sys
import tempfile
import unittest

import torch


if not torch.distributed.is_available():
    print("torch.distributed is not available, skipping tests", file=sys.stderr)
    sys.exit(0)

from torch.distributed import _rdma as rdma
from torch.testing._internal.common_utils import (
    HardwareClassification,
    run_tests,
    TestCase,
)


try:
    from cuda.bindings import driver  # noqa: F401

    HAS_CUDA_BINDINGS = True
except ImportError:
    HAS_CUDA_BINDINGS = False

PORT = 1
SYSFS = "/sys/class/infiniband"
# Settings of the fabric under test. The defaults work in loopback.
GID_INDEX = os.environ.get("TORCH_RDMA_TEST_GID_INDEX")


def _active_devices() -> list[str]:
    if not rdma.is_available():
        return []
    names = os.environ.get("TORCH_RDMA_TEST_DEVICES")
    if names:
        return names.split(",")
    active = []
    for device in rdma.get_device_list():
        with open(os.path.join(SYSFS, device.name, "ports", str(PORT), "state")) as f:
            if "ACTIVE" in f.read():
                active.append(device.name)
    return sorted(active)


DEVICES = _active_devices()


def _gid_index(ctx: "rdma.Context") -> int:
    if GID_INDEX is not None:
        return int(GID_INDEX)
    types = os.path.join(SYSFS, ctx.name, "ports", str(PORT), "gid_attrs", "types")
    best, best_score = None, -1
    for index in range(ctx.query_port(PORT).gid_tbl_len):
        gid = ctx.query_gid(PORT, index)
        if gid == bytes(16):
            continue
        try:
            with open(os.path.join(types, str(index))) as f:
                kind = f.read().strip()
        except OSError:
            kind = ""
        score = (4 if "v2" in kind.lower() else 0) + (
            0 if gid[:2] == b"\xfe\x80" else 2
        )
        if score > best_score:
            best, best_score = index, score
    if best is None:
        raise unittest.SkipTest(f"{ctx.name} has no usable GID")
    return best


class Endpoint:
    def __init__(self, name: str) -> None:
        self.ctx = rdma.open_device(name)
        self.pd = self.ctx.alloc_pd()
        self.mrs: list[rdma.MemoryRegion] = []

    def register(self, tensor: torch.Tensor) -> "rdma.MemoryRegion":
        if tensor.is_cuda:
            mr = rdma.register_cuda_memory(self.pd, tensor)
        else:
            mr = self.pd.reg_mr(tensor.data_ptr(), tensor.nbytes)
        self.mrs.append(mr)
        return mr

    def close(self) -> None:
        for obj in (*self.mrs, self.pd, self.ctx):
            obj.close()


@unittest.skipIf(not hasattr(torch._C, "_rdma_init"), "needs the RDMA bindings")
class TestRdmaLoader(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_is_available(self):
        self.assertTrue(issubclass(rdma.RdmaError, OSError))
        self.assertTrue(issubclass(rdma.RdmaError, torch.distributed.DistNetworkError))
        self.assertEqual(rdma.is_available(), rdma.unavailable_reason() == "")
        if not rdma.is_available():
            self.assertFalse(rdma.has_dmabuf())

    def test_library_without_verbs_symbols(self):
        try:
            with open("/proc/self/maps") as f:
                paths = {line.split()[-1] for line in f}
        except OSError:
            paths = set()
        libc = [p for p in paths if p.endswith("/libc.so.6")]
        if not libc:
            self.skipTest("needs /proc/self/maps and glibc")
        code = (
            "from torch.distributed import _rdma as rdma\n"
            "print(rdma.is_available(), rdma.has_dmabuf())\n"
            "print(rdma.unavailable_reason())\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            # libc has no verbs symbols, so it stands in for a wrong libibverbs.
            os.symlink(libc[0], os.path.join(tmp, "libibverbs.so.1"))
            old = os.environ.get("LD_LIBRARY_PATH")
            env = {**os.environ, "LD_LIBRARY_PATH": f"{tmp}:{old}" if old else tmp}
            cmd = [sys.executable, "-c", code]
            out = subprocess.check_output(cmd, env=env, text=True)
        flags, reason = out.splitlines()[-2:]
        self.assertEqual(flags, "False False")
        self.assertIn("does not have these IBVERBS_1.1 symbols", reason)

    def test_build_without_bindings(self):
        code = (
            "import torch\n"
            "del torch._C._rdma_init\n"
            "from torch.distributed._rdma import *\n"
            "from torch.distributed import _rdma as rdma\n"
            "print(rdma.is_available(), rdma.has_dmabuf())\n"
            "print(issubclass(rdma.RdmaError, torch.distributed.DistNetworkError))\n"
            "print(rdma.unavailable_reason())\n"
        )
        out = subprocess.check_output([sys.executable, "-c", code], text=True)
        flags, subclass, reason = out.splitlines()[-3:]
        self.assertEqual((flags, subclass), ("False False", "True"))
        self.assertIn("no RDMA bindings", reason)


@unittest.skipIf(not DEVICES, "needs an active RDMA device")
class TestRdmaVerbs(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_device_list_and_queries(self):
        names = [d.name for d in rdma.get_device_list()]
        self.assertIn(DEVICES[0], names)
        ctx = rdma.open_device(DEVICES[0])
        self.addCleanup(ctx.close)
        self.assertEqual(ctx.name, DEVICES[0])
        port = ctx.query_port(PORT)
        self.assertEqual(port.state, rdma.PortState.ACTIVE)
        self.assertIn(port.active_mtu, list(rdma.MTU))
        self.assertGreater(port.gid_tbl_len, 0)
        self.assertEqual(len(ctx.query_gid(PORT, _gid_index(ctx))), 16)
        attr = ctx.query_device()
        self.assertGreater(attr.max_qp, 0)
        self.assertGreater(attr.max_qp_rd_atom, 0)

    def test_default_access(self):
        self.assertTrue(rdma.DEFAULT_MR_ACCESS & rdma.AccessFlags.RELAXED_ORDERING)
        self.assertEqual(
            rdma.DEFAULT_QP_ACCESS,
            rdma.DEFAULT_MR_ACCESS & ~rdma.AccessFlags.RELAXED_ORDERING,
        )

    def test_close_order(self):
        ctx = rdma.open_device(DEVICES[0])
        pd = ctx.alloc_pd()
        cq = ctx.create_cq(16)
        self.assertGreaterEqual(cq.cqe, 16)
        self.assertEqual(cq.poll(), [])
        buf = torch.zeros(1024, dtype=torch.uint8)
        mr = pd.reg_mr(buf.data_ptr(), buf.nbytes)
        self.assertEqual((mr.iova, mr.length), (buf.data_ptr(), buf.nbytes))
        with self.assertRaisesRegex(RuntimeError, "Close them first"):
            ctx.close()
        with self.assertRaisesRegex(RuntimeError, "Close them first"):
            pd.close()
        for obj in (mr, cq, pd, ctx):
            obj.close()
            self.assertTrue(obj.closed)
            obj.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            mr.lkey
        with self.assertRaisesRegex(RuntimeError, "closed"):
            ctx.alloc_pd()

    def test_with_statement(self):
        buf = torch.zeros(64, dtype=torch.uint8)
        with rdma.open_device(DEVICES[0]) as ctx:
            with ctx.alloc_pd() as pd, ctx.create_cq(16) as cq:
                with pd.reg_mr(buf.data_ptr(), buf.nbytes) as mr:
                    self.assertEqual(cq.poll(), [])
        for obj in (mr, cq, pd, ctx):
            self.assertTrue(obj.closed)

    def test_bad_arguments(self):
        with self.assertRaisesRegex(ValueError, "no RDMA device has the name"):
            rdma.open_device("no_such_device")
        ctx = rdma.open_device(DEVICES[0])
        self.addCleanup(ctx.close)
        with self.assertRaisesRegex(ValueError, "cqe must be positive"):
            ctx.create_cq(0)
        pd = ctx.alloc_pd()
        self.addCleanup(pd.close)
        with self.assertRaisesRegex(ValueError, "length must be positive"):
            pd.reg_mr(0x1000, 0)
        with self.assertRaisesRegex(ValueError, "must not be negative"):
            pd.reg_dmabuf_mr(0, 4096, 0, -1)
        with self.assertRaises(rdma.RdmaError) as e:
            pd.reg_mr(4096, 4096)
        self.assertIsInstance(e.exception, OSError)
        self.assertIn(e.exception.errno, (errno.EFAULT, errno.EINVAL, errno.ENOMEM))
        self.assertIn(f"{ctx.name}: ibv_reg_mr failed", str(e.exception))
        if rdma.has_dmabuf():
            fd = os.open("/dev/null", os.O_RDONLY)
            self.addCleanup(os.close, fd)
            with self.assertRaisesRegex(rdma.RdmaError, "ibv_reg_dmabuf_mr failed"):
                pd.reg_dmabuf_mr(0, 4096, 0, fd)
        with self.assertRaisesRegex(rdma.RdmaError, "ibv_query_gid"):
            ctx.query_gid(PORT, 1 << 20)


@unittest.skipIf(not DEVICES, "needs an active RDMA device")
@unittest.skipIf(not torch.cuda.is_available(), "needs a GPU")
@unittest.skipIf(not HAS_CUDA_BINDINGS, "needs cuda.bindings")
class TestRdmaCudaMemory(TestCase):
    hw_classification = HardwareClassification.CUDA

    def test_dmabuf_cuda_memory(self):
        if not rdma.has_dmabuf():
            self.skipTest("libibverbs has no ibv_reg_dmabuf_mr")
        ep = Endpoint(DEVICES[0])
        self.addCleanup(ep.close)
        # DMA-BUF export needs memory from cuMemCreate with RDMA support.
        if (
            "expandable_segments:True"
            not in torch._C._accelerator_getAllocatorSettings()
        ):
            torch._C._accelerator_setAllocatorSettings("expandable_segments:True")
            self.addCleanup(
                torch._C._accelerator_setAllocatorSettings, "expandable_segments:False"
            )
        gpu = torch.zeros(1 << 16, dtype=torch.float32, device="cuda")
        torch.cuda.synchronize()
        gpu_mr = ep.register(gpu)
        self.assertEqual(gpu_mr.iova, gpu.data_ptr())
        self.assertEqual(gpu_mr.length, gpu.nbytes)


if __name__ == "__main__":
    run_tests()
