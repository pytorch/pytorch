from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, TYPE_CHECKING

import torch


if TYPE_CHECKING:
    from collections.abc import Sequence


_MAX_SGE_LENGTH = (1 << 31) - 1
_DEFAULT_MAX_RD_ATOMIC = 16
_IBV_PORT_ACTIVE = 4


@dataclass(frozen=True)
class DeviceCapabilities:
    port: int
    gid_index: int
    active_mtu: int
    max_msg_sz: int
    max_rd_atomic: int
    queue_depth: int
    cq_depth: int
    port_attr: Any
    gid_obj: Any


def _pci_address(device: torch.device) -> str | None:
    if device.type != "cuda":
        return None
    try:
        props = torch.cuda.get_device_properties(device)
    except Exception:
        return None
    domain = getattr(props, "pci_domain_id", None)
    bus = getattr(props, "pci_bus_id", None)
    dev = getattr(props, "pci_device_id", None)
    if domain is None or bus is None or dev is None:
        return None
    return f"{int(domain):04x}:{int(bus):02x}:{int(dev):02x}.0"


def _common_prefix_len(a: tuple[str, ...], b: tuple[str, ...]) -> int:
    count = 0
    for left, right in zip(a, b):
        if left != right:
            break
        count += 1
    return count


def _is_port_active(hca: str, port: int, sysfs_root: Path) -> bool | None:
    state_file = (
        sysfs_root / "class" / "infiniband" / hca / "ports" / str(port) / "state"
    )
    try:
        text = state_file.read_text()
    except OSError:
        return None
    state = text.split(":", 1)[-1].strip().upper()
    return None if not state else state == "ACTIVE"


def _select_rdma_device(
    devices: Sequence[Any],
    device: torch.device | None,
    *,
    port: int = 1,
    sysfs_root: Path = Path("/sys"),
) -> Any:
    if not devices:
        raise RuntimeError("ibverbs found no RDMA devices")
    candidates = [
        d for d in devices if _is_port_active(d.name, port, sysfs_root) is not False
    ]
    if not candidates:
        raise RuntimeError(f"no RDMA device has an active port {port}")
    if device is None or device.type != "cuda":
        return candidates[0]
    pci_addr = _pci_address(device)
    if pci_addr is None:
        return candidates[0]
    gpu_link = sysfs_root / "bus" / "pci" / "devices" / pci_addr
    if not gpu_link.exists():
        return candidates[0]
    gpu_parts = gpu_link.resolve().parts
    best = candidates[0]
    best_score = -1
    for candidate in candidates:
        nic_link = sysfs_root / "class" / "infiniband" / candidate.name / "device"
        if not nic_link.exists():
            continue
        score = _common_prefix_len(gpu_parts, nic_link.resolve().parts)
        if score > best_score:
            best_score = score
            best = candidate
    return best


def _select_gid_index(
    context: Any,
    hca: str,
    port: int,
    port_attr: Any,
    *,
    gid_index: int | None = None,
    sysfs_root: Path = Path("/sys"),
) -> int:
    gid_tbl_len = int(getattr(port_attr, "gid_tbl_len", 0))
    if gid_index is not None:
        if isinstance(gid_index, bool) or not isinstance(gid_index, int):
            raise ValueError(f"gid_index must be an integer, got {gid_index!r}")
        if gid_index < 0 or gid_index >= gid_tbl_len:
            raise ValueError(
                f"gid_index {gid_index} is out of range for port {port} (table len {gid_tbl_len})"
            )
        if bytes(context.query_gid(port, gid_index).raw) == bytes(16):
            raise ValueError(
                f"gid_index {gid_index} on {hca} port {port} is an empty (all-zero) GID"
            )
        return gid_index
    selected: tuple[int, int] | None = None
    for idx in range(gid_tbl_len):
        raw = bytes(context.query_gid(port, idx).raw)
        if raw == bytes(16):
            continue
        # Prefer non-link-local addresses and RoCEv2 GIDs.
        score = 0 if raw.startswith(b"\xfe\x80") else 1
        gid_type = (
            sysfs_root
            / "class"
            / "infiniband"
            / hca
            / "ports"
            / str(port)
            / "gid_attrs"
            / "types"
            / str(idx)
        )
        try:
            if "v2" in gid_type.read_text().lower():
                score += 2
        except OSError:
            pass
        if selected is None or score > selected[0]:
            selected = (score, idx)
    if selected is None:
        raise RuntimeError(f"RDMA port {port} on {hca} has no usable GID")
    return selected[1]


def _query_capabilities(
    context: Any,
    hca: str,
    port: int,
    gid_index: int | None,
    queue_depth: int,
    *,
    sysfs_root: Path = Path("/sys"),
) -> DeviceCapabilities:
    if (
        isinstance(queue_depth, bool)
        or not isinstance(queue_depth, int)
        or queue_depth <= 0
    ):
        raise ValueError("queue_depth must be a positive integer")
    port_attr = context.query_port(port)
    state = getattr(port_attr, "state", None)
    if state is not None and int(state) != _IBV_PORT_ACTIVE:
        raise RuntimeError(f"RDMA port {port} on {hca} is not ACTIVE (state={state})")
    selected_gid = _select_gid_index(
        context, hca, port, port_attr, gid_index=gid_index, sysfs_root=sysfs_root
    )
    gid_obj = context.query_gid(port, selected_gid)
    dev_attr = context.query_device() if hasattr(context, "query_device") else None

    max_qp_rd_atom = int(getattr(dev_attr, "max_qp_rd_atom", _DEFAULT_MAX_RD_ATOMIC))
    max_qp_init_rd_atom = int(getattr(dev_attr, "max_qp_init_rd_atom", max_qp_rd_atom))
    max_rd_atomic = max(
        1, min(_DEFAULT_MAX_RD_ATOMIC, max_qp_rd_atom, max_qp_init_rd_atom)
    )

    max_qp_wr = int(getattr(dev_attr, "max_qp_wr", 0))
    clamped_depth = min(queue_depth, max_qp_wr) if max_qp_wr > 0 else queue_depth
    max_cqe = int(getattr(dev_attr, "max_cqe", 0))
    if max_cqe > 0:
        clamped_depth = min(clamped_depth, max_cqe)
        cq_depth = min(max(clamped_depth, 64), max_cqe)
    else:
        cq_depth = max(clamped_depth, 64)

    port_max_msg = int(getattr(port_attr, "max_msg_sz", 0))
    max_msg_sz = (
        min(port_max_msg, _MAX_SGE_LENGTH) if port_max_msg > 0 else _MAX_SGE_LENGTH
    )

    return DeviceCapabilities(
        port=port,
        gid_index=selected_gid,
        active_mtu=int(port_attr.active_mtu),
        max_msg_sz=max_msg_sz,
        max_rd_atomic=max_rd_atomic,
        queue_depth=clamped_depth,
        cq_depth=cq_depth,
        port_attr=port_attr,
        gid_obj=gid_obj,
    )
