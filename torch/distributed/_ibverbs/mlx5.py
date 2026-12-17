"""
mlx5 direct verbs, for code that drives the queues of a queue pair itself, for
example a GPU kernel that writes work queue entries (WQEs), rings the doorbell
and polls completion queue entries (CQEs).

:func:`export_queue` gives the queues of a queue pair to such code and returns
an :class:`ExportedQueue` with their host addresses (libmlx5 allocates them in
host memory). From then on the host permanently cannot post to the queue pair
or poll its completion queues and no other queue pair can use those completion
queues (even after the export closes). The queue pair cannot close until the
:class:`ExportedQueue` is closed or garbage-collected; keep the returned handle
alive until every external user (e.g. GPU kernel) has finished referencing its
exported addresses. A queue pair can be exported once. It cannot be exported
after the host posted work requests that complete on its completion queues, or
while another queue pair uses one of them. The state changes of the queue pair
(``to_init``, ``to_rtr``, ``to_rts``) do not touch the queues, so they can come
before or after :func:`export_queue`.

The fields of :class:`ExportedQueue`:

- ``sq_buf``, ``rq_buf``: the send and receive rings of ``sq_wqe_cnt`` and
  ``rq_wqe_cnt`` entries of ``sq_stride`` and ``rq_stride`` bytes.
- ``sq_dbrec``, ``rq_dbrec``, ``send_cq.dbrec``, ``recv_cq.dbrec``: doorbell
  records, each a 32-bit big-endian counter.
- ``bf_reg``: the doorbell register. It is in a UAR page that other queue pairs
  of the context can share, so register that page once. A ``bf_size`` of 0
  means a plain doorbell. Otherwise the register is a BlueFlame buffer of
  ``bf_size`` bytes, and libmlx5 alternates between two such buffers. An
  8-byte doorbell write works for both; if host queue pairs on the same context
  may share this register, set ``MLX5_SHUT_UP_BF=1`` so host 64-byte BlueFlame
  writes do not collide with external 8-byte doorbell writes.
- ``send_cq``, ``recv_cq``: the CQ rings (``buf``) of ``cqe_cnt`` entries of
  ``cqe_size`` bytes. They are the same CQ if the queue pair has one CQ.
"""

import torch
from torch.distributed import _ibverbs


__all__ = ["is_available", "is_supported", "unavailable_reason"]

if _ibverbs._HAS_BINDINGS:
    from torch._C._distributed_ibverbs_mlx5 import (
        CqInfo,
        export_queue,
        ExportedQueue,
        is_supported,
        unavailable_reason,
    )

    __all__ += ["CqInfo", "ExportedQueue", "export_queue"]
else:

    def is_supported(ctx: object) -> bool:
        """Return ``True`` if ``ctx`` uses the ``mlx5`` provider."""
        return False

    def unavailable_reason() -> str:
        """Return the reason mlx5 direct verbs is unavailable, or ``""``."""
        return _ibverbs.unavailable_reason()


def is_available() -> bool:
    """Return ``True`` if ``libibverbs`` and ``libmlx5.so.1`` loaded with required symbols."""
    return _ibverbs._HAS_BINDINGS and torch._C._distributed_ibverbs_mlx5.is_available()
