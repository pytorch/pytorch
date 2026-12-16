# Owner(s): ["oncall: distributed"]

from __future__ import annotations

import itertools
import struct
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any
from unittest import mock

import torch
from torch.distributed._transport.ibverbs import _device, _memory, IBVerbsRemoteBuffer
from torch.testing._internal.common_utils import (
    HardwareClassification,
    run_tests,
    TestCase,
)


class _QPInfo:
    _STRUCT = struct.Struct("!IIH16sBB")

    def __init__(
        self,
        qp_num: int,
        psn: int = 0,
        lid: int = 1,
        gid: bytes = b"\x01" * 16,
        port: int = 1,
        mtu: int = 4,
    ) -> None:
        self.qp_num, self.psn, self.lid = qp_num, psn, lid
        self.gid, self.port, self.mtu = gid, port, mtu

    def to_bytes(self) -> bytes:
        return self._STRUCT.pack(
            self.qp_num, self.psn, self.lid, self.gid, self.port, self.mtu
        )

    @classmethod
    def from_bytes(cls, data: bytes) -> _QPInfo:
        return cls(*cls._STRUCT.unpack(data))


class _CQ:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


class _QP:
    _next_qp = itertools.count(1)

    def __init__(self, cq: _CQ, ib: _FakeIBVerbs) -> None:
        self.qp_num = next(_QP._next_qp)
        self.cq = cq
        self._ib = ib
        self.remote_qp_num: int | None = None
        self.rtr_kwargs: dict[str, Any] = {}
        self.rts_kwargs: dict[str, Any] = {}
        self.state: int | None = None
        self.closed = False

    def modify(self, attr_mask: int, **fields: Any) -> None:
        if "qp_state" in fields:
            self.state = fields["qp_state"]

    def to_init(self, port: int, access: int) -> None:
        pass

    def to_rtr(self, remote: _QPInfo, **kwargs: Any) -> None:
        self.remote_qp_num = remote.qp_num
        self.rtr_kwargs = dict(kwargs)

    def to_rts(self, psn: int, **kwargs: Any) -> None:
        self.rts_kwargs = dict(kwargs)

    def close(self) -> None:
        self.closed = True


class _PD:
    def __init__(self, ib: _FakeIBVerbs) -> None:
        self._ib = ib
        self.created_qps: list[_QP] = []
        self.closed = False

    def create_qp(self, init: SimpleNamespace) -> _QP:
        qp = _QP(init.send_cq, self._ib)
        self.created_qps.append(qp)
        return qp

    def close(self) -> None:
        self.closed = True


class _Context:
    def __init__(
        self,
        ib: _FakeIBVerbs,
        *,
        max_qp_rd_atom: int = 16,
        max_cqe: int = 4096,
    ) -> None:
        self._ib = ib
        self._max_qp_rd_atom = max_qp_rd_atom
        self._max_cqe = max_cqe
        self.closed = False

    def alloc_pd(self) -> _PD:
        return _PD(self._ib)

    def query_device(self) -> SimpleNamespace:
        return SimpleNamespace(
            max_qp_rd_atom=self._max_qp_rd_atom,
            max_qp_wr=1024,
            max_cqe=self._max_cqe,
        )

    def query_port(self, port: int) -> SimpleNamespace:
        return SimpleNamespace(
            lid=1, active_mtu=4, gid_tbl_len=2, max_msg_sz=1 << 30, state=4
        )

    def query_gid(self, port: int, index: int) -> SimpleNamespace:
        return SimpleNamespace(raw=bytes(16) if index == 0 else b"\x01" * 16)

    def create_cq(self, depth: int) -> _CQ:
        return _CQ()

    def close(self) -> None:
        self.closed = True


class _Device:
    def __init__(
        self,
        name: str,
        ib: _FakeIBVerbs,
        *,
        max_qp_rd_atom: int = 16,
        max_cqe: int = 4096,
    ) -> None:
        self.name = name
        self._ib = ib
        self._max_qp_rd_atom = max_qp_rd_atom
        self._max_cqe = max_cqe

    def open(self) -> _Context:
        return _Context(
            self._ib,
            max_qp_rd_atom=self._max_qp_rd_atom,
            max_cqe=self._max_cqe,
        )


class _FakeIBVerbs:
    AccessFlags = SimpleNamespace(LOCAL_WRITE=1, REMOTE_WRITE=2, REMOTE_READ=4)
    QPType = SimpleNamespace(RC=2)
    QPAttrMask = SimpleNamespace(STATE=1)
    QPState = SimpleNamespace(ERR=6)
    QPInfo = _QPInfo

    def __init__(self, *, max_qp_rd_atom: int = 16, max_cqe: int = 4096) -> None:
        self.device = _Device(
            "fake_hca0", self, max_qp_rd_atom=max_qp_rd_atom, max_cqe=max_cqe
        )

    def QPInitAttr(self, **kwargs: Any) -> SimpleNamespace:
        return SimpleNamespace(**kwargs)

    def local_qp_info(self, qp: _QP, port_attr: Any, gid: Any, *, port: int) -> _QPInfo:
        return _QPInfo(qp.qp_num, port=port, gid=bytes(gid.raw))


class TestIBVerbsConnection(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_device_and_gid_selection(self) -> None:
        devices = [SimpleNamespace(name="first"), SimpleNamespace(name="second")]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertIs(
                _device._select_rdma_device(devices, None, sysfs_root=root), devices[0]
            )
            gpu = root / "devices/pci0/switch0/gpu"
            near = root / "devices/pci0/switch0/nic"
            far = root / "devices/pci1/nic"
            for path in (gpu, near, far):
                path.mkdir(parents=True, exist_ok=True)
            pci = root / "bus/pci/devices"
            pci.mkdir(parents=True)
            (pci / "0000:01:00.0").symlink_to(gpu)
            ib_dir = root / "class/infiniband"
            for name, target in (("far", far), ("near", near)):
                (ib_dir / name / "ports/1").mkdir(parents=True)
                (ib_dir / name / "device").symlink_to(target)
                (ib_dir / name / "ports/1/state").write_text("4: ACTIVE\n")
            fake_gpu: Any = SimpleNamespace(type="cuda", index=0)
            with mock.patch.object(
                _device, "_pci_address", return_value="0000:01:00.0"
            ):
                selected = _device._select_rdma_device(
                    [SimpleNamespace(name="far"), SimpleNamespace(name="near")],
                    fake_gpu,
                    sysfs_root=root,
                )
                self.assertEqual(selected.name, "near")
                # A closer port that is DOWN must be skipped in favor of an ACTIVE port.
                (ib_dir / "near/ports/1/state").write_text("1: DOWN\n")
                selected = _device._select_rdma_device(
                    [SimpleNamespace(name="far"), SimpleNamespace(name="near")],
                    fake_gpu,
                    sysfs_root=root,
                )
                self.assertEqual(selected.name, "far")
            (ib_dir / "far/ports/1/state").write_text("1: DOWN\n")
            with self.assertRaisesRegex(RuntimeError, "active port"):
                _device._select_rdma_device(
                    [SimpleNamespace(name="far"), SimpleNamespace(name="near")],
                    None,
                    sysfs_root=root,
                )

            types_dir = root / "class/infiniband/mlx5_0/ports/1/gid_attrs/types"
            types_dir.mkdir(parents=True)
            (types_dir / "1").write_text("IB/RoCE v1\n")
            (types_dir / "2").write_text("RoCE v2\n")
            (types_dir / "3").write_text("RoCE v2\n")
            gids = {
                0: bytes(16),
                1: b"\x00" * 10 + b"\xff\xff\x0a\x00\x00\x01",
                2: b"\xfe\x80" + b"\x00" * 13 + b"\x01",
                3: b"\x00" * 10 + b"\xff\xff\x0a\x00\x00\x02",
            }
            ctx = SimpleNamespace(
                query_gid=lambda port, idx: SimpleNamespace(raw=gids[idx])
            )
            port_attr = SimpleNamespace(gid_tbl_len=4)
            self.assertEqual(
                _device._select_gid_index(
                    ctx, "mlx5_0", 1, port_attr, gid_index=None, sysfs_root=root
                ),
                3,
            )
            with self.assertRaisesRegex(ValueError, "out of range"):
                _device._select_gid_index(
                    ctx, "mlx5_0", 1, port_attr, gid_index=4, sysfs_root=root
                )
            with self.assertRaisesRegex(ValueError, "all-zero"):
                _device._select_gid_index(
                    ctx, "mlx5_0", 1, port_attr, gid_index=0, sysfs_root=root
                )
            zero_ctx = SimpleNamespace(
                query_gid=lambda port, idx: SimpleNamespace(raw=bytes(16))
            )
            with self.assertRaisesRegex(RuntimeError, "no usable GID"):
                _device._select_gid_index(
                    zero_ctx, "mlx5_0", 1, port_attr, gid_index=None, sysfs_root=root
                )

            small_ib = _FakeIBVerbs(max_qp_rd_atom=4, max_cqe=32)
            small_ctx = small_ib.device.open()
            caps = _device._query_capabilities(
                small_ctx, "mlx5_0", 1, None, 128, sysfs_root=root
            )
            self.assertEqual(caps.max_rd_atomic, 4)
            self.assertEqual(caps.queue_depth, 32)
            self.assertEqual(caps.cq_depth, 32)
            with self.assertRaisesRegex(ValueError, "queue_depth"):
                _device._query_capabilities(
                    small_ctx, "mlx5_0", 1, None, 0, sysfs_root=root
                )
            down_ctx = SimpleNamespace(
                query_port=lambda port: SimpleNamespace(
                    lid=1, active_mtu=4, gid_tbl_len=2, max_msg_sz=1 << 30, state=1
                )
            )
            with self.assertRaisesRegex(RuntimeError, "not ACTIVE"):
                _device._query_capabilities(
                    down_ctx, "mlx5_0", 1, None, 128, sysfs_root=root
                )

    def test_remote_buffer_and_registration_validation(self) -> None:
        buf = IBVerbsRemoteBuffer(
            engine_id="peer-1", address=4096, length=64, rkey=1234
        )
        restored = IBVerbsRemoteBuffer.deserialize(buf.serialize())
        self.assertEqual(restored, buf)
        self.assertEqual(restored.peer_id, "peer-1")
        sliced = restored[16:48]
        self.assertEqual(sliced.address, 4096 + 16)
        self.assertEqual(sliced.length, 32)

        with self.assertRaisesRegex(ValueError, "64-bit"):
            IBVerbsRemoteBuffer(
                engine_id="peer", address=(1 << 64) - 8, length=16, rkey=1
            ).serialize()
        with self.assertRaisesRegex(ValueError, "64-bit"):
            IBVerbsRemoteBuffer(
                engine_id="peer", address=1 << 64, length=0, rkey=1
            ).serialize()

        tensor = torch.arange(16, dtype=torch.uint8)
        reg = _memory._Registration(
            tensor=tensor,
            storage=tensor.untyped_storage(),
            mr=SimpleNamespace(),
            address=int(tensor.data_ptr()),
            length=16,
            device_index=None,
        )
        reg.ensure_valid()
        tensor.resize_(32)
        with self.assertRaisesRegex(RuntimeError, "resized"):
            reg.ensure_valid()
        reg.active = False
        with self.assertRaisesRegex(RuntimeError, "unregistered"):
            reg.ensure_active()


if __name__ == "__main__":
    run_tests()
