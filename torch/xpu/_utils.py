import enum
import functools
from typing import Any

import torch

# The _get_device_index has been moved to torch.utils._get_device_index
from torch._utils import _get_device_index as _torch_get_device_index
from torch.types import Device


class XPUCodename(enum.Enum):
    PVC = "PVC"  # Intel® Data Center GPU Max Series
    BMG = "BMG"  # Intel® Arc™ Pro Battlemage Graphics
    LNL = "LNL"  # Lunar Lake
    PTL = "PTL"  # Panther Lake
    WCL = "WCL"  # Wildcat Lake
    CRI = "CRI"  # Crescent Island
    NVL_P = "NVL-P"  # Nova Lake-P
    NVL_S = "NVL-S"  # Nova Lake-S
    NVL_U = "NVL-U"  # Nova Lake-U


class XPUArch(enum.IntEnum):
    Unknown = 0
    Xe = 1  # Xe HPC
    Xe2 = 2
    Xe3 = 3
    Xe3P = 4


# device_id -> GPU codename
# PVC/BMG: https://github.com/intel/intel-graphics-compiler/blob/master/inc/common/igfxfmid.h
# LNL/PTL/WCL/CRI/NVL-P/NVL-S/NVL-U: intel/compute-runtime
# device_ids_configs_*.h, the product lists the driver itself recognises
_DEVICE_ID_TO_CODENAME = {
    0x0BD0: XPUCodename.PVC,
    0x0BD4: XPUCodename.PVC,
    0x0BD5: XPUCodename.PVC,
    0x0BD6: XPUCodename.PVC,
    0x0BD7: XPUCodename.PVC,
    0x0BD8: XPUCodename.PVC,
    0x0BD9: XPUCodename.PVC,
    0x0BDA: XPUCodename.PVC,
    0x0BDB: XPUCodename.PVC,
    0x0B69: XPUCodename.PVC,
    0x0B6E: XPUCodename.PVC,
    0xE202: XPUCodename.BMG,
    0xE20B: XPUCodename.BMG,
    0xE20C: XPUCodename.BMG,
    0xE20D: XPUCodename.BMG,
    0xE210: XPUCodename.BMG,
    0xE211: XPUCodename.BMG,
    0xE212: XPUCodename.BMG,
    0xE215: XPUCodename.BMG,
    0xE216: XPUCodename.BMG,
    0xE220: XPUCodename.BMG,
    0xE221: XPUCodename.BMG,
    0xE222: XPUCodename.BMG,
    0xE223: XPUCodename.BMG,
    0x6420: XPUCodename.LNL,
    0x64A0: XPUCodename.LNL,
    0x64B0: XPUCodename.LNL,
    0xB080: XPUCodename.PTL,
    0xB081: XPUCodename.PTL,
    0xB082: XPUCodename.PTL,
    0xB083: XPUCodename.PTL,
    0xB084: XPUCodename.PTL,
    0xB085: XPUCodename.PTL,
    0xB086: XPUCodename.PTL,
    0xB087: XPUCodename.PTL,
    0xB08F: XPUCodename.PTL,
    0xB090: XPUCodename.PTL,
    0xB0A0: XPUCodename.PTL,
    0xB0A1: XPUCodename.PTL,
    0xB0B0: XPUCodename.PTL,
    0xFD80: XPUCodename.WCL,
    0xFD81: XPUCodename.WCL,
    0x674C: XPUCodename.CRI,
    0x674D: XPUCodename.CRI,
    0x674E: XPUCodename.CRI,
    0x674F: XPUCodename.CRI,
    0x6750: XPUCodename.CRI,
    0x6751: XPUCodename.CRI,
    0x6754: XPUCodename.CRI,
    0x6755: XPUCodename.CRI,
    0x6756: XPUCodename.CRI,
    0xD74A: XPUCodename.NVL_P,
    0xD74B: XPUCodename.NVL_P,
    0xD750: XPUCodename.NVL_P,
    0xD751: XPUCodename.NVL_P,
    0xD752: XPUCodename.NVL_P,
    0xD753: XPUCodename.NVL_P,
    0xD754: XPUCodename.NVL_P,
    0xD755: XPUCodename.NVL_P,
    0xD756: XPUCodename.NVL_P,
    0xD757: XPUCodename.NVL_P,
    0xD75F: XPUCodename.NVL_P,
    # NVL-S and NVL-U: one header, device_ids_configs_nvls.h, declares both
    # lists. Their ids interleave, so they are not grouped by product here.
    0xD740: XPUCodename.NVL_S,
    0xD741: XPUCodename.NVL_U,
    0xD742: XPUCodename.NVL_U,
    0xD743: XPUCodename.NVL_S,
    0xD744: XPUCodename.NVL_S,
    0xD745: XPUCodename.NVL_U,
}

_CODENAME_TO_ARCH = {
    XPUCodename.PVC: XPUArch.Xe,
    XPUCodename.BMG: XPUArch.Xe2,
    XPUCodename.LNL: XPUArch.Xe2,
    XPUCodename.PTL: XPUArch.Xe3,
    XPUCodename.WCL: XPUArch.Xe3,
    XPUCodename.CRI: XPUArch.Xe3P,
    XPUCodename.NVL_P: XPUArch.Xe3P,
    # NVL-S and NVL-U are tagged IGFX_NVL_XE3G and sit in XE3_FAMILY, unlike
    # NVL-P which is IGFX_NVL in XE3P_FAMILY.
    XPUCodename.NVL_S: XPUArch.Xe3,
    XPUCodename.NVL_U: XPUArch.Xe3,
}


@functools.lru_cache(1)
def get_xpu_codename(device: Device = None) -> XPUCodename | None:
    device_id = torch.xpu.get_device_capability(device)["device_id"]
    return _DEVICE_ID_TO_CODENAME.get(device_id)


@functools.lru_cache(1)
def get_xpu_arch(device: Device = None) -> XPUArch:
    codename = get_xpu_codename(device)
    if codename is None:
        return XPUArch.Unknown
    return _CODENAME_TO_ARCH.get(codename, XPUArch.Unknown)


def _get_device_index(
    device: Any, optional: bool = False, allow_cpu: bool = False
) -> int:
    r"""Get the device index from :attr:`device`, which can be a torch.device
    object, a Python integer, or ``None``.

    If :attr:`device` is a torch.device object, returns the device index if it
    is a XPU device. Note that for a XPU device without a specified index,
    i.e., ``torch.device('xpu')``, this will return the current default XPU
    device if :attr:`optional` is ``True``. If :attr:`allow_cpu` is ``True``,
    CPU devices will be accepted and ``-1`` will be returned in this case.

    If :attr:`device` is a Python integer, it is returned as is.

    If :attr:`device` is ``None``, this will return the current default XPU
    device if :attr:`optional` is ``True``.
    """
    if isinstance(device, int):
        return device
    if isinstance(device, str):
        device = torch.device(device)
    if isinstance(device, torch.device):
        if allow_cpu:
            if device.type not in ["xpu", "cpu"]:
                raise ValueError(f"Expected a xpu or cpu device, but got: {device}")
        elif device.type != "xpu":
            raise ValueError(f"Expected a xpu device, but got: {device}")
    if not torch.jit.is_scripting():
        if isinstance(device, torch.xpu.device):
            return device.idx
    return _torch_get_device_index(device, optional, allow_cpu)
