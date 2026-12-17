# Owner(s): ["oncall: distributed"]

import errno
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest

import torch


if not torch.distributed.is_available():
    print("torch.distributed is not available, skipping tests", file=sys.stderr)
    sys.exit(0)

from torch.cuda._utils import _HAS_CUDA_BINDINGS as HAS_CUDA_BINDINGS
from torch.distributed import _ibverbs as ibverbs
from torch.distributed._ibverbs import mlx5
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    TEST_WITH_ROCM,
    TestCase,
)


PORT = 1
SYSFS = "/sys/class/infiniband"
# Settings of the fabric under test. The defaults work in loopback.
TRAFFIC_CLASS = int(os.environ.get("TORCH_IBVERBS_TEST_TC", "0"))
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


# One thread posts RDMA writes with immediate on the send queue, rings the
# doorbell, and polls the send and receive CQs. Write i copies src[i] to dst[i]
# with immediate data i. The kernel stops at the first bad completion.
POST_AND_POLL = r"""
typedef unsigned int u32;
typedef unsigned long long u64;

struct Queues {
  u64 sq, sq_cnt, qpn, sq_dbrec, bf, scq, scq_cnt, scq_dbrec;
  u64 rq_dbrec, rq_cnt, rcq, rcq_cnt, rcq_dbrec, cqe_size;
  u64 src, lkey, dst, rkey;
};

__device__ u32 be32(u32 x) { return __byte_perm(x, 0, 0x0123); }
__device__ u64 be64(u64 x) { return ((u64)be32(x) << 32) | be32(x >> 32); }
__device__ u64 now() {
  u64 t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
__device__ void st_sys(u64 p, u32 v) {
  asm volatile("st.relaxed.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

// Returns the last 8 bytes of entry ci, or 0 at the deadline. Checks only
// the owner bit.
__device__ u64 poll(u64 cq, u64 cnt, u64 size, u32 ci, u64 deadline) {
  u64 at = cq + (ci & (cnt - 1)) * size + size - 8;
  u32 owner = (ci / cnt) & 1;
  while (now() < deadline) {
    u64 tail;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(tail) : "l"(at) : "memory");
    if (((tail >> 56) & 1) == owner) return tail;
  }
  return 0;
}

extern "C" __global__ void post_and_poll(const Queues* q, int writes, u64* out) {
  u64 deadline = now() + 10000000000ull;
  for (u32 i = 0; i < writes; ++i) {
    volatile u64* wqe = (volatile u64*)(q->sq + (i & (q->sq_cnt - 1)) * 64);
    // Control (RDMA write with immediate, 3 segments, CQ update), remote
    // address, data segments.
    wqe[0] = ((u64)be32((q->qpn << 8) | 3) << 32) | be32(((i & 0xFFFF) << 8) | 0x09);
    wqe[1] = ((u64)be32(i) << 32) | (0x08ull << 24);
    wqe[2] = be64(q->dst + 8 * i);
    wqe[3] = be32(q->rkey);
    wqe[4] = ((u64)be32(q->lkey) << 32) | be32(8);
    wqe[5] = be64(q->src + 8 * i);
    __threadfence_system();
    st_sys(q->sq_dbrec, be32((i + 1) & 0xFFFF));
    __threadfence_system();
    u64 bell = ((u64)be32(q->qpn << 8) << 32) | be32(((i + 1) & 0xFFFF) << 8);
    asm volatile("st.mmio.relaxed.sys.global.u64 [%0], %1;" ::"l"(q->bf), "l"(bell) : "memory");
    u64 sent = poll(q->scq, q->scq_cnt, q->cqe_size, i, deadline);
    u64 got = sent ? poll(q->rcq, q->rcq_cnt, q->cqe_size, i, deadline) : 0;
    out[1] = sent;
    out[2] = got;
    if (!sent || !got) return;
    const volatile u32* cqe = (const volatile u32*)(
        q->rcq + (i & (q->rcq_cnt - 1)) * q->cqe_size + q->cqe_size - 64);
    u32 imm = be32(cqe[9]), bytes = be32(cqe[11]);
    out[3] = ((u64)imm << 32) | bytes;
    u32 counter = (((sent >> 32) & 0xFF) << 8) | ((sent >> 40) & 0xFF);
    if ((sent >> 60) != 0 || (got >> 60) != 1 || counter != (i & 0xFFFF) ||
        imm != i || bytes != 8)
      return;
    st_sys(q->scq_dbrec, be32((i + 1) & 0xFFFFFF));
    st_sys(q->rcq_dbrec, be32((i + 1) & 0xFFFFFF));
    st_sys(q->rq_dbrec, be32((q->rq_cnt + i + 1) & 0xFFFF));
    out[0] = i + 1;
  }
}
"""


def _gid_index(ctx: "ibverbs.Context") -> int:
    return int(GID_INDEX) if GID_INDEX is not None else ibverbs.default_gid_index(ctx)


def _poll(test: TestCase, cq: "ibverbs.CompletionQueue", count: int = 1):
    completions = []
    deadline = time.monotonic() + 10
    while len(completions) < count:
        completions += cq.poll(count - len(completions))
        if time.monotonic() > deadline:
            test.fail(f"waited 10 s for {count} completions, got {len(completions)}")
    for wc in completions:
        test.assertEqual(wc.status, ibverbs.WCStatus.SUCCESS, wc.status_str)
    return completions


class Endpoint:
    def __init__(self, name: str) -> None:
        self.ctx = ibverbs.open_device(name)
        self.gid_index = _gid_index(self.ctx)
        self.pd = self.ctx.alloc_pd()
        self.send_cq = self.ctx.create_cq(64)
        self.recv_cq = self.ctx.create_cq(64)
        self.qp = self.pd.create_qp(
            self.send_cq, self.recv_cq, max_send_wr=32, max_recv_wr=32
        )
        self.mrs: list[ibverbs.MemoryRegion] = []

    def register(self, tensor: torch.Tensor) -> "ibverbs.MemoryRegion":
        if tensor.is_cuda:
            mr = ibverbs._register_cuda_memory(self.pd, tensor)
        else:
            mr = self.pd.reg_mr(tensor.data_ptr(), tensor.nbytes)
        self.mrs.append(mr)
        return mr

    def close(self) -> None:
        for obj in (*self.mrs, self.qp, self.send_cq, self.recv_cq, self.pd, self.ctx):
            obj.close()


def _connect(a: Endpoint, b: Endpoint) -> None:
    for local, remote in ((a, b), (b, a)):
        local.qp.to_init(PORT)
        local.qp.to_rtr(
            remote.qp.local_info(PORT, remote.gid_index),
            local.gid_index,
            traffic_class=TRAFFIC_CLASS,
        )
        local.qp.to_rts()


def _endpoints(test: TestCase, pair: str) -> tuple[Endpoint, Endpoint]:
    if pair == "two_nics" and len(DEVICES) < 2:
        test.skipTest("needs two active RDMA devices")
    names = (DEVICES[0], DEVICES[1] if pair == "two_nics" else DEVICES[0])
    a, b = Endpoint(names[0]), Endpoint(names[1])
    test.addCleanup(b.close)
    test.addCleanup(a.close)
    _connect(a, b)
    return a, b


class TestIbVerbsLoader(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_is_available(self):
        self.assertTrue(issubclass(ibverbs.IbVerbsError, OSError))
        self.assertTrue(
            issubclass(ibverbs.IbVerbsError, torch.distributed.DistNetworkError)
        )
        self.assertEqual(ibverbs.IbVerbsError.__module__, "torch.distributed._ibverbs")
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
        not hasattr(torch._C, "_ibverbs_init") or sys.platform != "linux",
        "needs the Linux ibverbs bindings",
    )
    def test_library_without_verbs_symbols(self):
        dummy_lib = getattr(torch._C, "__file__", None)
        if not dummy_lib or not os.path.exists(dummy_lib):
            self.skipTest("needs a shared library path for torch._C")
        code = (
            "import torch\n"
            "try:\n"
            "    with open('/proc/self/maps') as f:\n"
            "        if any('libibverbs.so.1' in line for line in f):\n"
            "            print('PRELOADED')\n"
            "            raise SystemExit(0)\n"
            "except OSError:\n"
            "    pass\n"
            "from torch.distributed import _ibverbs as ibverbs\n"
            "from torch.distributed._ibverbs import mlx5\n"
            "print(ibverbs.is_available(), ibverbs.has_dmabuf(), mlx5.is_available())\n"
            "print(ibverbs.unavailable_reason())\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            # torch._C has no verbs symbols, so it stands in for a wrong libibverbs.
            os.symlink(dummy_lib, os.path.join(tmp, "libibverbs.so.1"))
            old = os.environ.get("LD_LIBRARY_PATH")
            env = {**os.environ, "LD_LIBRARY_PATH": f"{tmp}:{old}" if old else tmp}
            cmd = [sys.executable, "-c", code]
            out = subprocess.check_output(cmd, env=env, text=True)
        lines = out.splitlines()
        if lines and lines[-1] == "PRELOADED":
            self.skipTest("libibverbs.so.1 is already loaded at import torch")
        flags, reason = lines[-2:]
        self.assertEqual(flags, "False False False")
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
            "from torch.distributed._ibverbs import mlx5\n"
            "print(ibverbs.is_available(), ibverbs.has_dmabuf(), mlx5.is_available())\n"
            "print(issubclass(ibverbs.IbVerbsError, torch.distributed.DistNetworkError))\n"
            "print(ibverbs.unavailable_reason())\n"
        )
        out = subprocess.check_output([sys.executable, "-c", code], text=True)
        flags, subclass, reason = out.splitlines()[-3:]
        self.assertEqual((flags, subclass), ("False False False", "True"))
        self.assertIn("without ibverbs bindings", reason)

    def test_default_access(self):
        self.assertTrue(
            ibverbs.DEFAULT_MR_ACCESS & ibverbs.AccessFlags.RELAXED_ORDERING
        )
        self.assertEqual(
            ibverbs.DEFAULT_QP_ACCESS,
            ibverbs.DEFAULT_MR_ACCESS & ~ibverbs.AccessFlags.RELAXED_ORDERING,
        )

    @unittest.skipIf(
        not hasattr(torch._C, "_ibverbs_init"), "needs the ibverbs bindings"
    )
    def test_qp_info_bytes(self):
        info = ibverbs.QPInfo(
            qp_num=0x123456, psn=7, lid=3, gid=bytes(range(16)), port=1, mtu=5
        )
        data = info.to_bytes()
        self.assertEqual(len(data), 28)
        decoded = ibverbs.QPInfo.from_bytes(data)
        self.assertEqual(decoded, info)
        self.assertEqual(hash(decoded), hash(info))
        self.assertNotEqual(decoded, None)
        self.assertEqual(decoded.gid, bytes(range(16)))
        with self.assertRaisesRegex(ValueError, "28 bytes"):
            ibverbs.QPInfo.from_bytes(data[:-1])
        bad_qpn = bytes([0x01]) + data[1:]
        with self.assertRaisesRegex(ValueError, "24-bit"):
            ibverbs.QPInfo.from_bytes(bad_qpn)
        bad_port = data[:26] + bytes([0]) + data[27:]
        with self.assertRaisesRegex(ValueError, "port"):
            ibverbs.QPInfo.from_bytes(bad_port)
        bad_mtu = data[:27] + bytes([6])
        with self.assertRaisesRegex(ValueError, "mtu"):
            ibverbs.QPInfo.from_bytes(bad_mtu)
        with self.assertRaisesRegex(ValueError, "mtu"):
            ibverbs.QPInfo(qp_num=1, psn=0, lid=0, gid=bytes(16), port=1, mtu=6)
        with self.assertRaisesRegex(ValueError, "16 bytes"):
            ibverbs.QPInfo(qp_num=1, psn=0, lid=0, gid=bytes(4), port=1, mtu=5)
        with self.assertRaises(TypeError):
            ibverbs.QPInfo(
                qp_num=1,
                psn=0,
                lid=0,
                gid="0123456789abcdef",  # type: ignore[arg-type]
                port=1,
                mtu=5,
            )

    def test_helpers(self):
        from torch.distributed._ibverbs.mlx5 import _PAGE, _pages

        # Distinct adjacent pages must not merge across VMA boundaries.
        self.assertEqual(
            _pages([(0x1000 * _PAGE, _PAGE), (0x1001 * _PAGE, _PAGE)]),
            [
                (0x1000 * _PAGE, 0x1001 * _PAGE),
                (0x1001 * _PAGE, 0x1002 * _PAGE),
            ],
        )
        # Ranges sharing a page must merge.
        self.assertEqual(
            _pages([(0x2000 * _PAGE + 16, 4), (0x2000 * _PAGE + 64, 4)]),
            [(0x2000 * _PAGE, 0x2001 * _PAGE)],
        )
        self.assertGreater(
            ibverbs._parse_rate_gbps("400 Gb/sec (4X NDR)"),
            ibverbs._parse_rate_gbps("1000 Mb/sec"),
        )
        self.assertGreater(
            ibverbs._parse_rate_gbps("1 Tb/sec"),
            ibverbs._parse_rate_gbps("400 Gb/sec"),
        )
        self.assertEqual(ibverbs._parse_rate_gbps("unknown"), 0.0)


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

    def test_qp_states(self):
        a = Endpoint(DEVICES[0])
        b = Endpoint(DEVICES[0])
        self.addCleanup(b.close)
        self.addCleanup(a.close)
        self.assertEqual(a.qp.state, ibverbs.QPState.RESET)
        a.qp.to_init(PORT)
        self.assertEqual(a.qp.state, ibverbs.QPState.INIT)
        a.qp.to_rtr(
            b.qp.local_info(PORT, b.gid_index), a.gid_index, traffic_class=TRAFFIC_CLASS
        )
        self.assertEqual(a.qp.state, ibverbs.QPState.RTR)
        a.qp.to_rts()
        self.assertEqual(a.qp.state, ibverbs.QPState.RTS)

    @parametrize("pair", ["one_nic", "two_nics"])
    def test_write_and_read(self, pair):
        a, b = _endpoints(self, pair)
        src = torch.arange(4096, dtype=torch.int32)
        dst = torch.zeros(4096, dtype=torch.int32)
        back = torch.zeros(4096, dtype=torch.int32)
        src_mr, dst_mr, back_mr = a.register(src), b.register(dst), a.register(back)
        a.qp.post_write(
            1, src.data_ptr(), src.nbytes, src_mr.lkey, dst.data_ptr(), dst_mr.rkey
        )
        self.assertEqual(_poll(self, a.send_cq)[0].wr_id, 1)
        self.assertEqual(dst, src)
        a.qp.post_read(
            2, back.data_ptr(), back.nbytes, back_mr.lkey, dst.data_ptr(), dst_mr.rkey
        )
        self.assertEqual(_poll(self, a.send_cq)[0].opcode, ibverbs.WCOpcode.RDMA_READ)
        self.assertEqual(back, src)

    @parametrize("pair", ["one_nic", "two_nics"])
    def test_write_with_imm(self, pair):
        a, b = _endpoints(self, pair)
        src = torch.full((1024,), 7, dtype=torch.int64)
        dst = torch.zeros(1024, dtype=torch.int64)
        src_mr, dst_mr = a.register(src), b.register(dst)
        b.qp.post_recv(5)
        a.qp.post_write(
            6,
            src.data_ptr(),
            src.nbytes,
            src_mr.lkey,
            dst.data_ptr(),
            dst_mr.rkey,
            imm=0xABCD1234,
        )
        _poll(self, a.send_cq)
        (wc,) = _poll(self, b.recv_cq)
        self.assertEqual(wc.wr_id, 5)
        self.assertEqual(wc.opcode, ibverbs.WCOpcode.RECV_RDMA_WITH_IMM)
        self.assertEqual(wc.imm_data, 0xABCD1234)
        self.assertEqual(wc.byte_len, src.nbytes)
        self.assertEqual(dst, src)
        # A zero-length write with immediate carries only the signal.
        b.qp.post_recv(7)
        a.qp.post_write(8, 0, 0, 0, dst.data_ptr(), dst_mr.rkey, imm=1)
        _poll(self, a.send_cq)
        self.assertEqual(_poll(self, b.recv_cq)[0].imm_data, 1)

    @parametrize("pair", ["one_nic", "two_nics"])
    def test_fetch_add(self, pair):
        a, b = _endpoints(self, pair)
        counter = torch.tensor([5], dtype=torch.int64)
        old = torch.zeros(1, dtype=torch.int64)
        counter_mr, old_mr = b.register(counter), a.register(old)
        for i, expected in enumerate((5, 12, 19)):
            a.qp.post_fetch_add(
                i, old.data_ptr(), old_mr.lkey, counter.data_ptr(), counter_mr.rkey, 7
            )
            self.assertEqual(
                _poll(self, a.send_cq)[0].opcode, ibverbs.WCOpcode.FETCH_ADD
            )
            self.assertEqual(old.item(), expected)
        self.assertEqual(counter.item(), 26)

    def test_mlx5_is_supported(self):
        ctx = ibverbs.open_device(DEVICES[0])
        self.addCleanup(ctx.close)
        try:
            driver = os.readlink(os.path.join(SYSFS, ctx.name, "device", "driver"))
        except OSError:
            self.skipTest("sysfs driver symlink not available")
        mlx5_driver = os.path.basename(driver) == "mlx5_core"
        self.assertEqual(mlx5.is_supported(ctx), mlx5.is_available() and mlx5_driver)

    def _mlx5_endpoints(self) -> tuple[Endpoint, Endpoint]:
        a, b = _endpoints(self, "one_nic")
        if not mlx5.is_supported(a.ctx):
            self.skipTest("needs an mlx5 device and libmlx5")
        return a, b

    def test_mlx5_export_queue(self):
        a, _ = self._mlx5_endpoints()
        q = mlx5.export_queue(a.qp)
        self.addCleanup(q.close)
        self.assertEqual(q.qpn, a.qp.qp_num)
        self.assertIn(f"ExportedQueue(qpn={q.qpn},", repr(q))
        for addr in (q.sq_buf, q.rq_buf, q.sq_dbrec, q.rq_dbrec, q.bf_reg):
            self.assertNotEqual(addr, 0)
        self.assertEqual(q.sq_dbrec - q.rq_dbrec, 4)
        # 0 is a plain doorbell, for example with MLX5_SHUT_UP_BF=1.
        self.assertEqual(q.bf_size & (q.bf_size - 1), 0)
        self.assertEqual(q.sq_stride, 64)
        self.assertGreaterEqual(q.sq_wqe_cnt, 32)
        self.assertEqual(q.sq_wqe_cnt & (q.sq_wqe_cnt - 1), 0)
        self.assertGreaterEqual(q.rq_wqe_cnt, 32)
        self.assertGreaterEqual(q.rq_stride, 16)
        for cq in (q.send_cq, q.recv_cq):
            self.assertNotEqual(cq.buf, 0)
            self.assertNotEqual(cq.dbrec, 0)
            self.assertIn(cq.cqe_size, (64, 128))
            self.assertGreaterEqual(cq.cqe_cnt, 64)
            self.assertEqual(cq.cqe_cnt & (cq.cqe_cnt - 1), 0)
        self.assertNotEqual(q.send_cq.cqn, q.recv_cq.cqn)
        cq_a, cq_b = q.send_cq, q.send_cq
        self.assertEqual(cq_a, cq_b)
        self.assertNotEqual(cq_a, q.recv_cq)
        self.assertNotEqual(cq_a, None)
        self.assertEqual(hash(cq_a), hash(cq_b))
        with self.assertRaisesRegex(RuntimeError, "owned externally"):
            a.send_cq.poll()
        with self.assertRaisesRegex(RuntimeError, "owned externally"):
            a.qp.post_recv(0)
        with self.assertRaisesRegex(RuntimeError, "owned externally"):
            a.pd.create_qp(a.send_cq, a.recv_cq)
        with self.assertRaisesRegex(RuntimeError, "taken before"):
            mlx5.export_queue(a.qp)
        with self.assertRaisesRegex(RuntimeError, "Release it first"):
            a.qp.close()
        q.close()
        self.assertEqual(repr(q), "ExportedQueue(closed)")
        with self.assertRaisesRegex(RuntimeError, "closed"):
            q.sq_buf
        a.qp.close()

    def test_mlx5_export_needs_unused_queues(self):
        a, b = self._mlx5_endpoints()
        b.qp.post_recv(0)
        with self.assertRaisesRegex(RuntimeError, "host posted"):
            mlx5.export_queue(b.qp)
        cq = a.ctx.create_cq(16)
        self.addCleanup(cq.close)
        with a.pd.create_qp(a.send_cq, cq):
            with self.assertRaisesRegex(RuntimeError, "another queue pair uses"):
                mlx5.export_queue(a.qp)
        mlx5.export_queue(a.qp).close()
        with a.pd.create_qp(cq, cq) as qp, mlx5.export_queue(qp) as q:
            self.assertEqual(q.send_cq.cqn, q.recv_cq.cqn)

    def test_close_order(self):
        ctx = ibverbs.open_device(DEVICES[0])
        pd = ctx.alloc_pd()
        cq = ctx.create_cq(16)
        self.assertGreaterEqual(cq.cqe, 16)
        self.assertEqual(cq.poll(), [])
        qp = pd.create_qp(cq, cq)
        buf = torch.zeros(1024, dtype=torch.uint8)
        mr = pd.reg_mr(buf.data_ptr(), buf.nbytes)
        self.assertEqual((mr.iova, mr.length), (buf.data_ptr(), buf.nbytes))
        with self.assertRaisesRegex(RuntimeError, "Close them first"):
            ctx.close()
        with self.assertRaisesRegex(RuntimeError, "Close them first"):
            pd.close()
        with self.assertRaisesRegex(RuntimeError, "Close them first"):
            cq.close()
        for obj in (mr, qp, cq, pd, ctx):
            obj.close()
            self.assertTrue(obj.closed)
            obj.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            mr.lkey
        with self.assertRaisesRegex(RuntimeError, "closed"):
            ctx.alloc_pd()
        with ibverbs.open_device(DEVICES[0]) as ctx2, ctx2.alloc_pd() as pd2:
            with pd2.reg_mr(buf.data_ptr(), buf.nbytes) as mr2:
                self.assertFalse(mr2.closed)
            self.assertTrue(mr2.closed)
        self.assertTrue(pd2.closed)
        self.assertTrue(ctx2.closed)

    def test_objects_free_in_any_order(self):
        ctx = ibverbs.open_device(DEVICES[0])
        pd = ctx.alloc_pd()
        cq = ctx.create_cq(16)
        qp = pd.create_qp(cq, cq)
        del ctx, pd, cq
        qp.to_init(PORT)
        self.assertEqual(qp.state, ibverbs.QPState.INIT)
        del qp

    def test_bad_arguments(self):
        with self.assertRaisesRegex(ValueError, "no ibverbs device has the name"):
            ibverbs.open_device("no_such_device")
        ctx = ibverbs.open_device(DEVICES[0])
        self.addCleanup(ctx.close)
        with self.assertRaisesRegex(ValueError, "port must be 1 or more"):
            ctx.query_port(0)
        with self.assertRaisesRegex(ValueError, "must not be negative"):
            ctx.query_gid(PORT, -1)
        with self.assertRaisesRegex(ValueError, "cqe must be positive"):
            ctx.create_cq(0)
        pd = ctx.alloc_pd()
        self.addCleanup(pd.close)
        with self.assertRaisesRegex(ValueError, "length must be positive"):
            pd.reg_mr(0x1000, 0)
        with self.assertRaisesRegex(ValueError, "must not be negative"):
            pd.reg_dmabuf_mr(0, 4096, 0, -1)
        with self.assertRaises(ibverbs.IbVerbsError) as e:
            pd.reg_mr(4096, 4096)
        self.assertIsInstance(e.exception, OSError)
        self.assertIn(e.exception.errno, (errno.EFAULT, errno.EINVAL, errno.ENOMEM))
        self.assertIn(f"{ctx.name}: ibv_reg_mr failed", str(e.exception))
        if ibverbs.has_dmabuf():
            fd = os.open("/dev/null", os.O_RDONLY)
            self.addCleanup(os.close, fd)
            with self.assertRaisesRegex(
                ibverbs.IbVerbsError, "ibv_reg_dmabuf_mr failed"
            ):
                pd.reg_dmabuf_mr(0, 4096, 0, fd)
        with self.assertRaisesRegex(ibverbs.IbVerbsError, "ibv_query_gid"):
            ctx.query_gid(PORT, 1 << 20)
        cq = ctx.create_cq(16)
        self.addCleanup(cq.close)
        other = ibverbs.open_device(DEVICES[-1])
        self.addCleanup(other.close)
        other_cq = other.create_cq(16)
        self.addCleanup(other_cq.close)
        if other.name != ctx.name:
            with self.assertRaisesRegex(ValueError, "must belong to the context"):
                pd.create_qp(other_cq, other_cq)
        qp = pd.create_qp(cq, cq)
        self.addCleanup(qp.close)
        with self.assertRaisesRegex(ValueError, "8-byte aligned"):
            qp.post_fetch_add(0, 0, 0, 4, 0, 1)
        qp.to_init(PORT)
        remote = qp.local_info(PORT, _gid_index(ctx))
        with self.assertRaisesRegex(ValueError, "min_rnr_timer"):
            qp.to_rtr(remote, sgid_index=_gid_index(ctx), min_rnr_timer=32)
        with self.assertRaisesRegex(ValueError, "sl must be"):
            qp.to_rtr(remote, sgid_index=_gid_index(ctx), sl=16)
        with self.assertRaisesRegex(ValueError, "timeout must be"):
            qp.to_rts(timeout=32)
        with self.assertRaisesRegex(ValueError, "retry_cnt must be"):
            qp.to_rts(retry_cnt=8)
        with self.assertRaisesRegex(ValueError, "rnr_retry must be"):
            qp.to_rts(rnr_retry=8)
        with self.assertRaises(ibverbs.IbVerbsError) as e:
            qp.to_rtr(remote, sgid_index=250)
        self.assertIn(e.exception.errno, (errno.EINVAL, errno.ENODATA))
        self.assertIn("ibv_modify_qp (RTR) failed", str(e.exception))
        self.assertIn("GID index", str(e.exception))


@unittest.skipIf(not DEVICES, "needs an active RDMA device")
@unittest.skipIf(not torch.cuda.is_available(), "needs a GPU")
@unittest.skipIf(TEST_WITH_ROCM, "CUDA DMA-BUF RDMA test")
@unittest.skipIf(not HAS_CUDA_BINDINGS, "needs cuda.bindings")
class TestIbVerbsCudaMemory(TestCase):
    hw_classification = HardwareClassification.CUDA

    @parametrize("pair", ["one_nic", "two_nics"])
    def test_dmabuf_cuda_memory(self, pair):
        if not ibverbs.has_dmabuf():
            self.skipTest("libibverbs has no ibv_reg_dmabuf_mr")
        # DMA-BUF export needs memory from cuMemCreate with RDMA support.
        # Register allocator cleanups before _endpoints so MRs close before
        # empty_cache() frees the backing expandable segment.
        orig_alloc_conf = torch._C._accelerator_getAllocatorSettings()
        if "expandable_segments:True" not in orig_alloc_conf:
            new_conf = (
                f"{orig_alloc_conf},expandable_segments:True"
                if orig_alloc_conf
                else "expandable_segments:True"
            )
            torch._C._accelerator_setAllocatorSettings(new_conf)
            torch.cuda.empty_cache()
            self.addCleanup(torch.cuda.empty_cache)
            self.addCleanup(
                torch._C._accelerator_setAllocatorSettings,
                orig_alloc_conf or "expandable_segments:False",
            )
        a, b = _endpoints(self, pair)
        src = torch.arange(1 << 16, dtype=torch.float32)
        gpu = torch.zeros(1 << 16, dtype=torch.float32, device="cuda")
        back = torch.zeros(1 << 16, dtype=torch.float32)
        torch.cuda.synchronize()
        src_mr, gpu_mr, back_mr = a.register(src), b.register(gpu), a.register(back)
        self.assertEqual(gpu_mr.iova, gpu.data_ptr())
        self.assertEqual(gpu_mr.length, gpu.nbytes)
        a.qp.post_write(
            1, src.data_ptr(), src.nbytes, src_mr.lkey, gpu.data_ptr(), gpu_mr.rkey
        )
        _poll(self, a.send_cq)
        self.assertEqual(gpu.cpu(), src)
        gpu.mul_(2)
        torch.cuda.synchronize()
        a.qp.post_read(
            2, back.data_ptr(), back.nbytes, back_mr.lkey, gpu.data_ptr(), gpu_mr.rkey
        )
        _poll(self, a.send_cq)
        self.assertEqual(back, src * 2)

    def test_nearest_devices(self):
        names = ibverbs.nearest_devices(0)
        self.assertGreater(len(names), 0)
        self.assertEqual(names, sorted(names))
        self.assertLessEqual(set(names), {d.name for d in ibverbs.get_device_list()})
        rates = set()
        for name in names:
            with open(os.path.join(SYSFS, name, "ports", str(PORT), "rate")) as f:
                rates.add(f.read().split()[0])
        self.assertEqual(len(rates), 1)

        from types import SimpleNamespace
        from unittest.mock import patch

        # Unknown GPU NUMA node (-1 or "") must not falsely match unknown-NUMA
        # NICs and drop real NICs.
        devs = [SimpleNamespace(name="nic_real"), SimpleNamespace(name="nic_unknown")]
        for gpu_numa in ("-1", ""):
            fake_sysfs = {
                os.path.join(SYSFS, "nic_real", "ports", "1", "state"): "4: ACTIVE",
                os.path.join(SYSFS, "nic_real", "ports", "1", "rate"): "400 Gb/sec",
                os.path.join(SYSFS, "nic_real", "device", "numa_node"): "0",
                os.path.join(SYSFS, "nic_unknown", "ports", "1", "state"): "4: ACTIVE",
                os.path.join(SYSFS, "nic_unknown", "ports", "1", "rate"): "100 Gb/sec",
                os.path.join(SYSFS, "nic_unknown", "device", "numa_node"): gpu_numa,
            }

            def fake_read(path, _gpu=gpu_numa, _fs=fake_sysfs):
                if path.startswith("/sys/bus/pci/devices/"):
                    return _gpu
                return _fs.get(path, "")

            with (
                patch.object(ibverbs, "get_device_list", return_value=devs),
                patch.object(ibverbs, "_read", side_effect=fake_read),
            ):
                self.assertEqual(ibverbs.nearest_devices(0), ["nic_real"])

    @parametrize("pair", ["one_nic", "two_nics"])
    def test_gpu_queues(self, pair):
        a, b = _endpoints(self, pair)
        if not mlx5.is_supported(a.ctx) or not mlx5.is_supported(b.ctx):
            self.skipTest("needs mlx5 devices and libmlx5")
        with self.assertRaisesRegex(ValueError, "duplicate queue pair"):
            mlx5.map_queues([a.qp, a.qp])
        with self.assertRaisesRegex(ValueError, "Expected a cuda device"):
            mlx5.map_queues([a.qp], device=torch.device("cpu"))
        with self.assertRaisesRegex(ValueError, "invalid CUDA device index"):
            mlx5.map_queues([a.qp], device=torch.cuda.device_count())
        with self.assertRaisesRegex(ValueError, "invalid CUDA device index"):
            mlx5.map_queues([a.qp], device=-1)
        with self.assertRaisesRegex(TypeError, "cannot be constructed directly"):
            mlx5.GpuQueues(0)
        gpu = mlx5.map_queues([a.qp, b.qp])
        self.addCleanup(gpu.close)
        send, recv = gpu.queues
        self.assertEqual((send.qpn, recv.qpn), (a.qp.qp_num, b.qp.qp_num))
        self.assertEqual(send.send_cq.cqe_size, recv.recv_cq.cqe_size)
        with self.assertRaisesRegex(RuntimeError, "Release it first"):
            a.qp.close()
        with self.assertRaisesRegex(RuntimeError, "Close them first"):
            a.send_cq.close()
        with self.assertRaisesRegex(RuntimeError, "Close them first"):
            a.pd.close()
        with self.assertRaisesRegex(RuntimeError, "Close them first"):
            a.ctx.close()
        # The doorbell records of a context share pages.
        cq = a.ctx.create_cq(16)
        self.addCleanup(cq.close)
        qp = a.pd.create_qp(cq, cq)
        self.addCleanup(qp.close)
        with self.assertRaisesRegex(RuntimeError, "already mapped"):
            mlx5.map_queues([qp])
        # Wrap every ring at least twice, so the owner bit changes both ways.
        cqs = (send.send_cq.cqe_cnt, recv.recv_cq.cqe_cnt)
        writes = 2 * max(send.sq_wqe_cnt, recv.rq_wqe_cnt, *cqs) + 1
        src = torch.arange(1000, 1000 + writes, dtype=torch.int64)
        dst = torch.zeros(writes, dtype=torch.int64)
        src_mr, dst_mr = a.register(src), b.register(dst)
        # The order of struct Queues in POST_AND_POLL.
        fields = [
            send.sq_buf,
            send.sq_wqe_cnt,
            send.qpn,
            send.sq_dbrec,
            send.bf_reg,
            send.send_cq.buf,
            send.send_cq.cqe_cnt,
            send.send_cq.dbrec,
            recv.rq_dbrec,
            recv.rq_wqe_cnt,
            recv.recv_cq.buf,
            recv.recv_cq.cqe_cnt,
            recv.recv_cq.dbrec,
            send.send_cq.cqe_size,
            src.data_ptr(),
            src_mr.lkey,
            dst.data_ptr(),
            dst_mr.rkey,
        ]
        queues = torch.tensor(fields, dtype=torch.int64, device="cuda")
        out = torch.zeros(4, dtype=torch.int64, device="cuda")
        kernel = torch.cuda._compile_kernel(POST_AND_POLL, "post_and_poll")
        kernel(args=[queues, writes, out])
        done, sent, got, imm_bytes = (v % (1 << 64) for v in out.tolist())
        msg = f"send CQE 0x{sent:x}, receive CQE 0x{got:x}, imm/bytes 0x{imm_bytes:x}"
        self.assertEqual(done, writes, msg)
        self.assertEqual(dst, src)

    def test_gpu_queues_release_on_failure(self):
        a, b = _endpoints(self, "one_nic")
        if not mlx5.is_supported(a.ctx):
            self.skipTest("needs an mlx5 device and libmlx5")
        a.qp.post_recv(0)
        with self.assertRaisesRegex(RuntimeError, "host posted"):
            mlx5.map_queues([b.qp, a.qp])
        # The failed call closed the export of b.qp.
        b.qp.close()

    def test_gpu_queues_without_receives(self):
        ctx = ibverbs.open_device(DEVICES[0])
        self.addCleanup(ctx.close)
        if not mlx5.is_supported(ctx):
            self.skipTest("needs an mlx5 device and libmlx5")
        pd = ctx.alloc_pd()
        self.addCleanup(pd.close)
        cq = ctx.create_cq(16)
        self.addCleanup(cq.close)
        qp = pd.create_qp(cq, cq, max_recv_wr=0)
        self.addCleanup(qp.close)
        with mlx5.map_queues([qp], device=0) as gpu:
            (queue,) = gpu.queues
            self.assertEqual((queue.rq_wqe_cnt, queue.rq_buf), (0, 0))
            self.assertEqual(queue.send_cq, queue.recv_cq)
            if torch.cuda.device_count() > 1:
                torch.cuda.set_device(1)
                self.addCleanup(torch.cuda.set_device, 0)
        self.assertTrue(gpu.closed)
        empty = mlx5.map_queues([])
        self.assertFalse(empty.closed)
        empty.close()
        self.assertTrue(empty.closed)

    def test_gpu_queues_without_sends(self):
        ctx = ibverbs.open_device(DEVICES[0])
        self.addCleanup(ctx.close)
        if not mlx5.is_supported(ctx):
            self.skipTest("needs an mlx5 device and libmlx5")
        pd = ctx.alloc_pd()
        self.addCleanup(pd.close)
        cq = ctx.create_cq(16)
        self.addCleanup(cq.close)
        # 4096 * 16 B == 64 KiB lands rq_buf end on a page boundary on both 4K and 64K hosts.
        qp = pd.create_qp(cq, cq, max_send_wr=0, max_recv_wr=4096)
        self.addCleanup(qp.close)
        with mlx5.map_queues([qp], device=0) as gpu:
            (queue,) = gpu.queues
            self.assertEqual((queue.sq_wqe_cnt, queue.sq_buf), (0, 0))
            self.assertGreater(queue.rq_wqe_cnt, 0)
            self.assertGreater(queue.rq_buf, 0)

    def test_gpu_queues_from_worker_thread(self):
        ctx = ibverbs.open_device(DEVICES[0])
        self.addCleanup(ctx.close)
        if not mlx5.is_supported(ctx):
            self.skipTest("needs an mlx5 device and libmlx5")
        pd = ctx.alloc_pd()
        self.addCleanup(pd.close)
        cq = ctx.create_cq(16)
        self.addCleanup(cq.close)
        qp = pd.create_qp(cq, cq)
        self.addCleanup(qp.close)
        # Prime the CUDA runtime and stream pool on the main thread so a fresh
        # worker thread starts with no current driver context.
        _ = torch.empty(1, device="cuda:0")
        _ = torch.cuda.Stream(device=0)
        driver = ibverbs._cuda_driver("test")
        err: list[BaseException] = []

        def worker() -> None:
            try:
                rc, ctx_before = driver.cuCtxGetCurrent()
                self.assertEqual(int(rc), 0)
                self.assertEqual(int(ctx_before), 0)
                with mlx5.map_queues([qp], device=0) as gpu:
                    self.assertEqual(len(gpu.queues), 1)
                self.assertTrue(gpu.closed)
                rc, ctx_after = driver.cuCtxGetCurrent()
                self.assertEqual(int(rc), 0)
                self.assertEqual(int(ctx_after), 0)
            except BaseException as exc:
                err.append(exc)

        t = threading.Thread(target=worker)
        t.start()
        t.join()
        if err:
            raise err[0]

    def test_gpu_queues_fresh_process_no_prior_cuda(self):
        # Verify map_queues keeps its primary context and registrations alive
        # when the CUDA runtime has never initialized device 0 in this process.
        dev = DEVICES[0]
        with ibverbs.open_device(dev) as ctx:
            if not mlx5.is_supported(ctx):
                self.skipTest("needs an mlx5 device and libmlx5")
        code = (
            "from torch.cuda._utils import _check_cuda_bindings, _cuda_bindings_driver as drv\n"
            "from torch.distributed import _ibverbs as ibverbs\n"
            "from torch.distributed._ibverbs import mlx5\n"
            f"with ibverbs.open_device({dev!r}) as ctx:\n"
            "    with ctx.alloc_pd() as pd, ctx.create_cq(16) as cq, pd.create_qp(cq, cq) as qp:\n"
            "        with mlx5.map_queues([qp], device=0) as gpu:\n"
            "            q = gpu.queues[0]\n"
            "            _check_cuda_bindings(drv.cuCtxPushCurrent(gpu._cu_ctx))\n"
            "            try:\n"
            "                _check_cuda_bindings(drv.cuPointerGetAttribute(\n"
            "                    drv.CUpointer_attribute.CU_POINTER_ATTRIBUTE_MEMORY_TYPE, q.sq_buf))\n"
            "            finally:\n"
            "                drv.cuCtxPopCurrent()\n"
            "        assert gpu.closed\n"
            "print('OK')\n"
        )
        out = subprocess.check_output(
            [sys.executable, "-c", code], text=True, timeout=60
        )
        self.assertEqual(out.strip(), "OK")


instantiate_parametrized_tests(TestIbVerbs)
instantiate_parametrized_tests(TestIbVerbsCudaMemory)


if __name__ == "__main__":
    run_tests()
