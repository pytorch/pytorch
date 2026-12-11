# Owner(s): ["oncall: distributed"]

import os
import subprocess
import sys
import tempfile
import unittest

import torch


if not torch.distributed.is_available():
    print("torch.distributed is not available, skipping tests", file=sys.stderr)
    sys.exit(0)

from torch.distributed import _ibverbs as ibverbs
from torch.testing._internal.common_utils import (
    HardwareClassification,
    run_tests,
    TestCase,
)


PORT = 1
SYSFS = "/sys/class/infiniband"
# Settings of the fabric under test. The defaults work in loopback.
GID_INDEX = os.environ.get("TORCH_IBVERBS_TEST_GID_INDEX")


def _active_devices() -> list[str]:
    if not ibverbs.is_available():
        return []
    names = os.environ.get("TORCH_IBVERBS_TEST_DEVICES") or os.environ.get(
        "TORCH_TEST_RDMA_DEVICES"
    )
    if names:
        return [n.strip() for n in names.split(",") if n.strip()]
    try:
        devices = ibverbs.get_device_list()
    except ibverbs.IbVerbsError:
        return []
    active = []
    for device in devices:
        try:
            with open(
                os.path.join(SYSFS, device.name, "ports", str(PORT), "state")
            ) as f:
                if "ACTIVE" in f.read():
                    active.append(device.name)
        except OSError:
            continue
    return sorted(active)


DEVICES = _active_devices()


def _gid_index(ctx: "ibverbs.Context") -> int:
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


class TestIbVerbsLoader(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_is_available(self):
        self.assertTrue(issubclass(ibverbs.IbVerbsError, OSError))
        self.assertTrue(
            issubclass(ibverbs.IbVerbsError, torch.distributed.DistNetworkError)
        )
        for name in ibverbs.__all__:
            self.assertTrue(hasattr(ibverbs, name), f"missing export {name}")
        reason = ibverbs.unavailable_reason()
        if ibverbs.is_available():
            self.assertEqual(reason, "")
        else:
            self.assertNotEqual(reason, "")
            self.assertFalse(ibverbs.has_dmabuf())
            if hasattr(torch._C, "_ibverbs_init") and sys.platform == "linux":
                self.assertIn("libibverbs", reason)

    @unittest.skipIf(
        not hasattr(torch._C, "_ibverbs_init"), "needs the ibverbs bindings"
    )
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
            "from torch.distributed import _ibverbs as ibverbs\n"
            "print(ibverbs.is_available(), ibverbs.has_dmabuf())\n"
            "print(ibverbs.unavailable_reason())\n"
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

    @unittest.skipIf(
        not hasattr(torch._C, "_ibverbs_init"), "needs the ibverbs bindings"
    )
    def test_build_without_bindings(self):
        code = (
            "import torch\n"
            "del torch._C._ibverbs_init\n"
            "from torch.distributed._ibverbs import *\n"
            "from torch.distributed import _ibverbs as ibverbs\n"
            "print(ibverbs.is_available(), ibverbs.has_dmabuf())\n"
            "print(issubclass(ibverbs.IbVerbsError, torch.distributed.DistNetworkError))\n"
            "print(ibverbs.unavailable_reason())\n"
        )
        out = subprocess.check_output([sys.executable, "-c", code], text=True)
        flags, subclass, reason = out.splitlines()[-3:]
        self.assertEqual((flags, subclass), ("False False", "True"))
        self.assertIn("without ibverbs bindings", reason)


@unittest.skipIf(not DEVICES, "needs an active RDMA device")
class TestIbVerbs(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_device_list_and_queries(self):
        names = [d.name for d in ibverbs.get_device_list()]
        self.assertIn(DEVICES[0], names)
        ctx = ibverbs.open_device(DEVICES[0])
        self.addCleanup(ctx.close)
        self.assertEqual(ctx.name, DEVICES[0])
        port = ctx.query_port(PORT)
        self.assertEqual(port.state, ibverbs.PortState.ACTIVE)
        self.assertIn(port.active_mtu, list(ibverbs.MTU))
        self.assertGreater(port.gid_tbl_len, 0)
        self.assertEqual(len(ctx.query_gid(PORT, _gid_index(ctx))), 16)
        attr = ctx.query_device()
        self.assertGreater(attr.max_qp, 0)
        self.assertGreater(attr.max_qp_rd_atom, 0)

    def test_close_order(self):
        with ibverbs.open_device(DEVICES[0]) as ctx:
            self.assertFalse(ctx.closed)
        self.assertTrue(ctx.closed)
        ctx.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            ctx.query_port(PORT)

    def test_bad_arguments(self):
        with self.assertRaisesRegex(ValueError, "no ibverbs device has the name"):
            ibverbs.open_device("no_such_device")
        ctx = ibverbs.open_device(DEVICES[0])
        self.addCleanup(ctx.close)
        with self.assertRaisesRegex(ValueError, "port must be 1 or more"):
            ctx.query_port(0)
        with self.assertRaisesRegex(ValueError, "must not be negative"):
            ctx.query_gid(PORT, -1)
        with self.assertRaisesRegex(ibverbs.IbVerbsError, "ibv_query_gid"):
            ctx.query_gid(PORT, 1 << 20)


if __name__ == "__main__":
    run_tests()
