# mypy: allow-untyped-defs

import sys
from functools import partial, wraps

import torch
import torch.distributed as dist
from torch.distributed import rpc
from torch.testing._internal.common_distributed import (
    MultiProcessTestCase,
    TEST_SKIPS,
    tp_transports,
)


TEST_GPU_NUM = 4


class ShardedTensorTestBase(MultiProcessTestCase):
    @property
    def world_size(self):
        return TEST_GPU_NUM

    def backend(self, device) -> str:
        return dist.get_default_backend_for_device(device)

    def init_pg(self, backend=None):
        # Resolve the backend from the instantiated device type unless the caller
        # passed one explicitly. Non-instantiated legacy subclasses (e.g.
        # TestDistributedCheckpointing, TestShardedTensorBinaryOps) have no
        # device_type attribute and keep the historical nccl default.
        if backend is None:
            device_type = getattr(self, "device_type", None)
            if device_type is None:
                backend = "nccl"
            else:
                try:
                    backend = self.backend(device_type)
                except ValueError:
                    raise RuntimeError(
                        f"No default backend for device {device_type}!"
                    ) from None

        # Ask the distributed framework rather than matching a fixed list, so a
        # backend registered by an out-of-tree device is accepted the same way
        # the built-in ones are.
        if not dist.is_backend_available(backend):
            raise RuntimeError(f"Backend {backend} not supported!")

        dist.init_process_group(
            backend=backend,
            world_size=self.world_size,
            rank=self.rank,
            init_method=f"file://{self.file_name}",
        )

        # Bind the per-rank device for accelerator backends. gloo is excluded: it
        # is the default backend for cpu and mps, which have no per-rank
        # accelerator device index.
        if backend != dist.Backend.GLOO:
            device_type = getattr(self, "device_type", None)
            # Bind on the device type the test was instantiated for:
            # torch.accelerator is the process-wide default accelerator, which is
            # a different type on a host that registers more than one.
            if device_type is None:
                if torch.accelerator.is_available():
                    torch.accelerator.set_device_index(self.rank)
            else:
                device_mod = torch.get_device_module(device_type)
                if device_mod.is_available():
                    device_mod.set_device(self.rank)

    def init_rpc(self):
        rpc_backend_options = rpc.TensorPipeRpcBackendOptions(
            _transports=tp_transports()
        )
        rpc_backend_options.init_method = f"file://{self.file_name}"
        for rank in range(self.world_size):
            rpc_backend_options.set_device_map(
                f"worker{rank}", {rank: self.rank, self.rank: rank}
            )

        rpc.init_rpc(
            name=f"worker{self.rank:d}",
            rank=self.rank,
            world_size=self.world_size,
            rpc_backend_options=rpc_backend_options,
        )

    def init_comms(self, init_rpc=True, backend=None):
        if init_rpc:
            self.init_rpc()
        self.init_pg(backend=backend)

    def destroy_comms(self, destroy_rpc=True):
        # Shut down RPC before the barrier: graceful shutdown waits for in-flight
        # RPCs on all workers, while a pending NCCL barrier kernel can block
        # TensorPipe's CUDA channel (cudaDeviceSynchronize) from serving them.
        if destroy_rpc:
            rpc.shutdown()

        # Wait for all ranks to reach here before destroying the process group.
        dist.barrier()
        dist.destroy_process_group()

    def setUp(self) -> None:
        super().setUp()
        self._spawn_processes()

    def assert_sharded_tensor_equal(self, st1, st2):
        st1_local_shards = st1.local_shards()
        st2_local_shards = st2.local_shards()
        self.assertEqual(len(st1_local_shards), len(st2_local_shards))
        for i, st1_local_shard in enumerate(st1_local_shards):
            self.assertEqual(st1_local_shard.tensor, st2_local_shards[i].tensor)
            self.assertEqual(st1_local_shard.metadata, st2_local_shards[i].metadata)

        self.assertEqual(st1.metadata(), st2.metadata())
        self.assertEqual(st1.sharding_spec(), st2.sharding_spec())
        self.assertEqual(len(st1.remote_shards()), len(st2.remote_shards()))


# wrapper to initialize comms (processgroup + rpc)
def with_comms(func=None, init_rpc=True, backend=None, *, backend_override=False):
    """Initialize comms (process group + optional RPC) around a test method.

    For a per-device variant (a class instantiated with
    ``instantiate_device_type_tests``, which carries ``device_type``), the
    backend is resolved from ``self.backend(device_type)``; a ``backend=``
    argument is only honoured when ``backend_override=True`` is also passed.
    This keeps import-time ``backend=...`` call sites from pinning every
    per-device variant to one backend. Legacy callers without ``device_type``
    keep using ``backend`` (defaulting to ``"nccl"``). ``init_rpc=False``
    skips the RPC agent.
    """
    if backend_override and backend is None:
        raise ValueError(
            "with_comms(backend_override=True) requires an explicit backend"
        )
    if func is None:
        return partial(
            with_comms,
            init_rpc=init_rpc,
            backend=backend,
            backend_override=backend_override,
        )

    @wraps(func)
    def wrapper(self, *args, **kwargs):
        device_type = getattr(self, "device_type", None)
        backend_name = backend
        if device_type is not None:
            if backend_override:
                backend_name = backend
            else:
                try:
                    backend_name = self.backend(device_type)
                except ValueError:
                    sys.exit(TEST_SKIPS["backend_unavailable"].exit_code)
            # The mapped backend may also be missing from this build. Check it here
            # rather than in init_pg so the variant is skipped.
            if not dist.is_backend_available(backend_name):
                sys.exit(TEST_SKIPS["backend_unavailable"].exit_code)
        elif backend_name is None:
            # Legacy callers without device_type keep the historical nccl default.
            backend_name = "nccl"
        if backend_name != dist.Backend.GLOO:
            # Count the devices of the test's own type: torch.accelerator reports
            # PrivateUse1 whenever it is registered, which is the wrong count for
            # a CUDA or XPU variant on a host that registers both.
            device_mod = (
                torch.get_device_module(device_type)
                if device_type is not None
                else torch.accelerator
            )
            if (
                not device_mod.is_available()
                or device_mod.device_count() < self.world_size
            ):
                sys.exit(TEST_SKIPS[f"multi-device-{self.world_size}"].exit_code)
        self.init_comms(init_rpc=init_rpc, backend=backend_name)
        func(self, *args, **kwargs)
        self.destroy_comms(destroy_rpc=init_rpc)

    return wrapper
