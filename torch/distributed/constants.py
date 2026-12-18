from datetime import timedelta

from torch._C._distributed_c10d import _DEFAULT_PG_TIMEOUT


__all__ = ["default_pg_timeout", "default_pg_nccl_timeout"]

# Default timeout for non-NCCL process groups.
default_pg_timeout: timedelta = _DEFAULT_PG_TIMEOUT

# Keep the separate NCCL constant for backward compatibility.
try:
    from torch._C._distributed_c10d import _DEFAULT_PG_NCCL_TIMEOUT

    default_pg_nccl_timeout: timedelta | None = _DEFAULT_PG_NCCL_TIMEOUT
except ImportError:
    # PyTorch was built without NCCL support.
    default_pg_nccl_timeout = None
