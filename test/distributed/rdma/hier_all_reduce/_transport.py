from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
import torch.distributed._rdma as rdma
from torch.distributed._rdma import mlx5

from . import _mlx5 as M, _status as S


PORT: int = 1
QUEUE_DEPTH: int = 256
MAX_QPS_PER_NIC: int = 8
MAX_ROWS: int = 32
SYNDROMES: dict[int, str] = {
    0x01: "local length error",
    0x02: "local QP operation error",
    0x04: "local protection error",
    0x05: "work request flushed",
    0x10: "bad response",
    0x11: "local access error",
    0x12: "remote invalid request",
    0x13: "remote access error",
    0x14: "remote operation error",
    0x15: "transport retry count exceeded",
    0x16: "RNR retry count exceeded",
    0x22: "aborted",
}


@dataclass(frozen=True)
class NetConfig:
    traffic_class: int = 0
    gid_index: int | None = None
    # The RDMA devices to use. If empty, rdma.nearest_devices() picks them.
    devices: tuple[str, ...] = ()


def qps_per_nic(nodes: int, nics: int) -> int:
    return max(1, min(MAX_QPS_PER_NIC, MAX_ROWS // max(1, (nodes - 1) * nics)))


class _Nic:
    def __init__(self, name: str, config: NetConfig) -> None:
        self.name = name
        self.ctx = rdma.open_device(name)
        self.pd = self.ctx.alloc_pd()
        self.gid_index = (
            rdma.default_gid_index(self.ctx, PORT)
            if config.gid_index is None
            else config.gid_index
        )


class RailTransport:
    def __init__(
        self,
        group: dist.ProcessGroup,
        me: int,
        nodes: int,
        device: int,
        region: torch.Tensor,
        status: S.Status,
        config: NetConfig,
        peer_names: list[int],
        qps: int | None = None,
    ) -> None:
        self.me = me
        self.nodes = nodes
        self.device = device
        self.peer_names = peer_names
        self.region_ptr = int(region.data_ptr())
        self.region_bytes = region.numel()
        self.control_ptr = status.ptr
        names = config.devices or rdma.nearest_devices(device, PORT)
        if not names:
            raise RuntimeError(
                "hier_all_reduce: no RDMA device has an active port. Examine the "
                "device list and the port state"
            )
        self.nics = [_Nic(name, config) for name in names]
        self.qps_per_peer = (qps or qps_per_nic(nodes, len(self.nics))) * len(self.nics)
        self.rows = (nodes - 1) * self.qps_per_peer
        self._cqs: list[Any] = []
        self._qps: list[Any] = []
        for row in range(self.rows):
            nic = self.nics[self.nic_of(row)]
            send_cq = nic.ctx.create_cq(QUEUE_DEPTH)
            recv_cq = nic.ctx.create_cq(QUEUE_DEPTH)
            self._cqs += [send_cq, recv_cq]
            self._qps.append(
                nic.pd.create_qp(
                    send_cq, recv_cq, max_send_wr=QUEUE_DEPTH, max_recv_wr=QUEUE_DEPTH
                )
            )
        self._mrs = [rdma.register_cuda_memory(nic.pd, region) for nic in self.nics]
        peers = self._exchange(group)
        for row, qp in enumerate(self._qps):
            nic = self.nics[self.nic_of(row)]
            remote = peers[self.node_of(row)]["qp"][self.me][row % self.qps_per_peer]
            qp.to_init(PORT)
            qp.to_rtr(
                rdma.QPInfo.from_bytes(remote),
                sgid_index=nic.gid_index,
                traffic_class=config.traffic_class,
            )
            qp.to_rts()
        self._gpu = mlx5.map_queues(self._qps, device)
        table = torch.zeros(self.rows, M.FIELDS, dtype=torch.int64)
        state = torch.zeros(self.rows, M.STATE, dtype=torch.int64)
        for row, q in enumerate(self._gpu.queues):
            if (q.sq_stride, q.send_cq.cqe_size, q.recv_cq.cqe_size) != (64, 64, 64):
                raise RuntimeError(
                    "hier_all_reduce: the kernels need 64-byte WQEs and CQEs, got "
                    f"{q.sq_stride}, {q.send_cq.cqe_size} and {q.recv_cq.cqe_size}"
                )
            i = self.nic_of(row)
            remote_iova, remote_rkey = peers[self.node_of(row)]["mr"][i]
            fields = {
                M.SQ: q.sq_buf,
                M.SQ_MASK: q.sq_wqe_cnt - 1,
                M.SQ_NUM: q.sq_wqe_cnt,
                M.QPN: q.qpn,
                M.SQ_DBREC: q.sq_dbrec,
                M.DB: q.bf_reg,
                M.CQ: q.send_cq.buf,
                M.CQ_MASK: q.send_cq.cqe_cnt - 1,
                M.CQ_LOG: q.send_cq.cqe_cnt.bit_length() - 1,
                M.CQ_NUM: q.send_cq.cqe_cnt,
                M.CQ_DBREC: q.send_cq.dbrec,
                M.RQ_DBREC: q.rq_dbrec,
                M.RCQ: q.recv_cq.buf,
                M.RCQ_MASK: q.recv_cq.cqe_cnt - 1,
                M.RCQ_LOG: q.recv_cq.cqe_cnt.bit_length() - 1,
                M.RCQ_DBREC: q.recv_cq.dbrec,
                M.REMOTE: remote_iova,
                M.RKEY: remote_rkey,
                M.LOCAL: self._mrs[i].iova,
                M.LKEY: self._mrs[i].lkey,
            }
            for name, value in fields.items():
                table[row, name] = value
            state[row, M.RQ_PI] = q.rq_wqe_cnt
        dev = torch.device("cuda", device)
        self._rows_cpu = table
        self.table = table.to(dev)
        self.state = state.to(dev)
        self.counter = torch.zeros(8, dtype=torch.int64, device=dev)
        torch.cuda.synchronize(device)
        self.table_ptr = int(self.table.data_ptr())
        self.state_ptr = int(self.state.data_ptr())
        self.counter_ptr = int(self.counter.data_ptr())
        dist.barrier(group=group)

    def nic_of(self, row: int) -> int:
        return (row % self.qps_per_peer) % len(self.nics)

    def node_of(self, row: int) -> int:
        peer = row // self.qps_per_peer
        return peer if peer < self.me else peer + 1

    def _exchange(self, group: dist.ProcessGroup) -> dict[int, dict[str, Any]]:
        qp_infos: dict[int, list[bytes]] = {}
        for row, qp in enumerate(self._qps):
            nic = self.nics[self.nic_of(row)]
            info = qp.local_info(PORT, nic.gid_index)
            qp_infos.setdefault(self.node_of(row), []).append(info.to_bytes())
        mine = {
            "node": self.me,
            "mr": [(mr.iova, mr.rkey) for mr in self._mrs],
            "qp": qp_infos,
        }
        everyone: list[Any] = [None] * self.nodes
        dist.all_gather_object(everyone, mine, group=group)
        return {obj["node"]: obj for obj in everyone}

    def describe(self, record: S.Record, timeout: str) -> S.Finding | None:
        if record.code == S.LL_TIMEOUT:
            if not 0 <= record.where - self.region_ptr < self.region_bytes:
                return None
            peer = self.peer_names[record.a]
            return S.Finding(
                f"waited {timeout} for small-message data from rank {peer} over the "
                f"network",
                peer,
            )
        if record.code not in (S.CQ_TIMEOUT, S.CQE_ERROR):
            return None
        for row in range(self.rows):
            fields = self._rows_cpu[row]
            if record.where == int(fields[M.CQ]):
                queue = "send"
            elif record.where == int(fields[M.RCQ]):
                queue = "receive"
            else:
                continue
            peer = self.peer_names[self.node_of(row)]
            where = f"network {queue} queue row {row}"
            if record.code == S.CQE_ERROR:
                syndrome = (record.b >> 56) & 0xFF
                vendor = (record.b >> 48) & 0xFF
                name = SYNDROMES.get(syndrome, "unknown error")
                return S.Finding(
                    f"the {where} to rank {peer} reported {name} (opcode {record.a}, "
                    f"syndrome 0x{syndrome:02x}, vendor syndrome 0x{vendor:02x})",
                    peer,
                )
            if queue == "send":
                text = f"waited {timeout} for the network to complete a send to rank {peer}"
            else:
                text = f"waited {timeout} for network data from rank {peer}"
            return S.Finding(f"{text} ({where}). Rank {peer} did not respond", peer)
        return None

    def close(self) -> None:
        torch.cuda.synchronize(self.device)
        self._gpu.close()
        for obj in (*self._qps, *self._cqs, *self._mrs):
            obj.close()
        for nic in self.nics:
            nic.pd.close()
            nic.ctx.close()
        self._qps, self._cqs, self._mrs = [], [], []
