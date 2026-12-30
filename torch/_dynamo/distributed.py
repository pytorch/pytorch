"""
Manages process groups for distributed compilation in TorchDynamo.

This module handles the initialization and management of process groups used for
distributed compilation. Key features:

- Lazy initialization of compilation process groups
- Only creates groups when distributed mode is enabled and available
- Integrates with compiler_collectives configuration setting
- Provides a single global process group for compilation coordination

The process group is created only when needed and if the distributed environment
is properly initialized, making it safe to import and use this module even in
non-distributed scenarios.
"""

import logging

import torch
import torch.distributed as dist

from . import config


log = logging.getLogger(__name__)

_COMPILE_PG: dist.ProcessGroup | None = None
_GUARD_PG: dist.ProcessGroup | None = None
_COMPILE_SYNC_PG: dist.ProcessGroup | None = None


def get_compile_pg() -> dist.ProcessGroup | None:
    if (
        config.enable_compiler_collectives
        and dist.is_available()
        and dist.is_initialized()
    ):
        global _COMPILE_PG
        if _COMPILE_PG is None:
            compile_pg = dist.distributed_c10d._new_group_with_tag(
                pg_tag="pt2_compile_pg"
            )
            if compile_pg == dist.GroupMember.NON_GROUP_MEMBER:
                raise AssertionError("Compiler process group must include all ranks")
            _COMPILE_PG = compile_pg
        return _COMPILE_PG

    return None


# NB: Unlike get_compile_pg, this is only called when guard collectives were
# explicitly requested
def get_guard_pg() -> dist.ProcessGroup | None:
    if dist.is_available() and dist.is_initialized():
        global _GUARD_PG
        if _GUARD_PG is None:
            guard_pg = dist.distributed_c10d._new_group_with_tag(pg_tag="pt2_guard_pg")
            if guard_pg == dist.GroupMember.NON_GROUP_MEMBER:
                raise AssertionError("Guard process group must include all ranks")
            _GUARD_PG = guard_pg
        return _GUARD_PG

    return None


def _default_device_backends() -> dict[str, str]:
    """The default group's backend for each device type."""
    return dist.BackendConfig(dist.get_backend_config()).get_device_backend_map()


def _compile_sync_backend(device_backends: dict[str, str]) -> str | None:
    """The backend get_compile_sync_pg builds its group on, given the default group's
    ``device_backends``, or None when it cannot build one: in a real world without
    gloo, or an MPI one, whose default group has no store for gloo to rendezvous
    through."""
    # Every backend fake: no rank has a real peer to rendezvous with.
    if all(backend == dist.Backend.FAKE for backend in device_backends.values()):
        return dist.Backend.FAKE
    # Only a plain "mpi" default group is built without a store; "cpu:mpi,..." has one.
    if dist.is_gloo_available() and dist.get_backend() != dist.Backend.MPI:
        return dist.Backend.GLOO
    return None


def _compile_sync_pg_available() -> bool:
    """With an initialized default group, whether get_compile_sync_pg returns a
    group rather than raising."""
    if _COMPILE_SYNC_PG is not None:
        return True
    return _compile_sync_backend(_default_device_backends()) is not None


# NB: Like get_guard_pg, this is only called when the caller explicitly asked for
# compile time synchronization.
def get_compile_sync_pg() -> dist.ProcessGroup | None:
    """
    Process group for collectives issued from inside the compiler itself, e.g. the
    partitioner's cross rank decision sync.

    These must not share a process group with the model's runtime collectives: ranks
    reach a given compile at different times, so a rank that has already resumed
    execution can otherwise match one of its runtime ops against another rank's
    compile time op. We thus require gloo as the backend. Gloo keeps the traffic off
    the accelerator as well, so a compile time collective can't interleave with
    an in flight NCCL op.

    The exception is a fake default group, where one real rank stands in for the
    whole world and has no peers to rendezvous with over gloo. Its sync group is
    fake as well, so every compile time collective returns the local value: fake
    allgather copies the input into every output slot and MIN/MAX all_reduce leave
    it unchanged, which makes each decision the local one.
    """
    if dist.is_available() and dist.is_initialized():
        global _COMPILE_SYNC_PG
        if _COMPILE_SYNC_PG is None:
            backends = _default_device_backends()
            backend = _compile_sync_backend(backends)
            if backend is None:
                # No fallback: per above, the accelerator backend would let a
                # compile time collective match a runtime one.
                raise RuntimeError(
                    "Compile time cross rank synchronization runs over a gloo "
                    "process group, which needs a build of PyTorch with gloo and a "
                    "default process group that is not MPI's (gloo cannot "
                    "rendezvous through an MPI group). Otherwise, turn off "
                    "torch._functorch.config._sync_decision_cross_ranks and "
                    "torch._functorch.config._sync_cache_decision_cross_ranks."
                )
            # Left to itself, _new_group_with_tag picks the global
            # default_pg_timeout constant rather than the timeout
            # init_process_group was configured with.
            default_pg = dist.distributed_c10d._get_default_group()
            coll_device = dist.distributed_c10d._get_object_coll_device(default_pg)
            # A fake backend does not keep the configured timeout, so read it from
            # a real one, the object-collective device's first (cuda's in
            # cpu:fake,cuda:nccl).
            timeout = None
            for device in sorted(backends, key=lambda d: d != coll_device):
                if backends[device] == dist.Backend.FAKE:
                    continue
                device_backend = default_pg._get_backend(torch.device(device))
                try:
                    options = device_backend.options
                except RuntimeError:
                    # A backend that does not implement getBackendOptions (ucc).
                    continue
                if options is not None:
                    timeout = options._timeout
                    break
            if timeout is None and backend != dist.Backend.FAKE:
                log.warning(
                    "No backend of the default process group reports its timeout, "
                    "so the compile time sync group uses the default one, %s",
                    dist.constants.default_pg_timeout,
                )
            compile_sync_pg = dist.distributed_c10d._new_group_with_tag(
                backend=backend, timeout=timeout, pg_tag="pt2_compile_sync_pg"
            )
            if compile_sync_pg == dist.GroupMember.NON_GROUP_MEMBER:
                raise AssertionError(
                    "Compile sync process group must include all ranks"
                )
            _COMPILE_SYNC_PG = compile_sync_pg
        return _COMPILE_SYNC_PG

    return None


def all_ranks_hit_cache(
    local_hit: bool, logger: logging.Logger, cache: str, phase: str
) -> bool:
    """Block until every rank votes on this cache decision.

    Log misses under the caller's component. The phase identifies which
    decision failed (lookup or executable load).
    All ranks must call in the same order. The first vote can create the
    compile sync group and raises if the required Gloo group is unavailable.
    """
    if not (dist.is_available() and dist.is_initialized()) or dist.get_world_size() < 2:
        return local_hit

    pg = get_compile_sync_pg()
    if pg is None:
        return local_hit

    from torch._dynamo.utils import dynamo_timed
    from torch._subclasses.fake_tensor import unset_fake_temporarily
    from torch.utils._mode_utils import no_dispatch

    with (
        dynamo_timed("cache_decision_collective", log_pt2_compile_event=True),
        no_dispatch(),
        unset_fake_temporarily(),
    ):
        decision = torch.tensor(
            [local_hit],
            dtype=torch.int32,
            device=dist.distributed_c10d._get_object_coll_device(pg),
        )
        dist.all_reduce(decision, op=dist.ReduceOp.MIN, group=pg)
        hit = bool(decision.item())
    if not hit:
        # Search for local_hit=False to identify which ranks missed.
        logger.info(
            "%s cache cross rank miss: rank=%d local_hit=%s phase=%s",
            cache,
            dist.get_rank(),
            local_hit,
            phase,
        )
    return hit
