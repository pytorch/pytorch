from torch.accelerator._utils import _get_device_index
from torch.numa.binding import _get_numa_node_index_for_device_index
from torch.types import Device


__all__ = ["get_numa_node"]


def get_numa_node(device: Device = None) -> int:
    r"""Return the NUMA node that an accelerator device is attached to.

    The node is read from the device's PCI entry in sysfs, so this works on
    Linux only. Hosts that report no node get node 0.

    Args:
        device (torch.device, str or int, optional): the accelerator device.
            Defaults to the current device of the current accelerator.

    Example::

        >>> # xdoctest: +SKIP("requires an accelerator")
        >>> torch.numa.get_numa_node("cuda:1")
        0
    """
    return _get_numa_node_index_for_device_index(
        device_index=_get_device_index(device, optional=True)
    )
