# Owner(s): ["oncall: distributed"]

import contextlib
import copy
import itertools
import sys
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
from torch import distributed as dist
from torch.distributed.fsdp import CPUOffload, FullyShardedDataParallel as FSDP
from torch.distributed.fsdp._common_utils import clean_tensor_name
from torch.distributed.fsdp.fully_sharded_data_parallel import (
    BackwardPrefetch,
    ShardingStrategy,
)
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.testing._internal.common_device_type import (
    instantiate_device_type_tests,
    onlyAccelerator,
)
from torch.testing._internal.common_distributed import skip_if_lt_x_gpu
from torch.testing._internal.common_fsdp import (
    DEVICEInitMode,
    FSDPInitMode,
    FSDPTestContinuous,
    TransformerWithSharedParams,
)
from torch.testing._internal.common_utils import (
    HardwareClassification,
    parametrize,
    run_tests,
    TEST_WITH_DEV_DBG_ASAN,
)


if not dist.is_available():
    print("Distributed not available, skipping tests", file=sys.stderr)
    sys.exit(0)

if TEST_WITH_DEV_DBG_ASAN:
    print(
        "Skip dev-asan as torch + multiprocessing spawn have known issues",
        file=sys.stderr,
    )
    sys.exit(0)


@dataclass
class _GradAccConfig:
    """
    This configures how gradients are accumulated in :meth:`_test_grad_acc`.
    Each instance of this class represents ``num_iters``-many consecutive
    iterations, where the ``no_sync()`` context manager is used or not as given
    by ``use_no_sync``.

    Attributes:
        use_no_sync (bool): Indicates whether to use the ``no_sync()`` context
            manager as the way to accumulate gradients.
        num_iters (int): Number of iterations to accumulate gradients.
    """

    use_no_sync: bool
    num_iters: int

    def __repr__(self) -> str:
        # Override to remove any spaces in the string to appease the internal
        # build's test name parser
        return f"(use_no_sync={self.use_no_sync},num_iters={self.num_iters})"


@dataclass
class _GradAccConfigs:
    """
    This wraps a :class:`list` of :class:`_GradAccConfig` instances with the
    sole purpose of overriding :meth:`__repr__` to remove spaces.
    """

    configs: list[_GradAccConfig]

    def __repr__(self) -> str:
        # Override to remove any spaces in the string to appease the internal
        # build's test name parser
        return "[" + ",".join(config.__repr__() for config in self.configs) + "]"


class TestGradAcc(FSDPTestContinuous):
    """Tests ``FullyShardedDataParallel``'s gradient accumulation via both its
    ``no_sync()`` context manager and without the context manager."""

    hw_classification = HardwareClassification.ACCELERATOR

    @property
    def world_size(self) -> int:
        return 2

    def _test_grad_acc(
        self,
        device_id,
        batch_dim: int,
        configs: list[_GradAccConfig],
        cpu_offload: CPUOffload,
        backward_prefetch: BackwardPrefetch | None,
        sharding_strategy: ShardingStrategy,
        use_orig_params: bool,
    ):
        """
        Tests gradient accumulation by comparing a run that trains sequentially
        through some batches while accumulating gradients with a run that
        trains on the concatenation of those batches in a single iteration.

        The last iteration always synchronizes gradients regardless of what is
        specified by the last element of ``configs``.

        Arguments:
            batch_dim (int): Batch dimension in the input tensor to be passed
                into the model for the forward pass.
            configs (List[_GradAccConfig]): :class:`list` of configurations
                specifying how gradients are accumulated; for example, a list
                corresponding to [(False, 2), (True, 2), (False, 2)] indicates
                to accumulate over 2 + 2 + 2 = 6 total iterations, where the
                first two do not use ``no_sync()``, the middle two do use
                ``no_sync()``, and the final two again do not use
                ``no_sync()``.
            cpu_offload (CPUOffload): Configures CPU offloading.
            backward_prefetch (Optional[BackwardPrefetch]): Specifies at which
                point to prefetch the next layer's full parameters during the
                backward pass, if at all.
        """
        # Initialize the FSDP model and optimizer
        fsdp_kwargs = {
            "cpu_offload": cpu_offload,
            "backward_prefetch": backward_prefetch,
            "sharding_strategy": sharding_strategy,
            "use_orig_params": use_orig_params,
        }
        fsdp_model: FSDP = TransformerWithSharedParams.init(
            self.process_group,
            FSDPInitMode.RECURSIVE,
            DEVICEInitMode.DEVICE_BEFORE,
            fsdp_kwargs,
            deterministic=True,
            add_bn=False,  # disable BN since the test uses varying batch sizes
        )
        device = torch.device(device_id).type
        optim = torch.optim.SGD(
            fsdp_model.parameters(),
            lr=0.01,
            momentum=0.9,
        )

        # Generate the sequence of batches, each containing the same data
        # but permuted
        def permute_tensor(x: torch.Tensor):
            return x.view(-1)[torch.randperm(x.numel())].view_as(x)

        batch: tuple[torch.Tensor, ...] = fsdp_model.module.get_input(device)
        batches: list[tuple[torch.Tensor, ...]] = [batch]
        num_iters_to_acc = sum(config.num_iters for config in configs)
        for _ in range(num_iters_to_acc - 1):
            batches.append(tuple(permute_tensor(t) for t in batch))
        for batch1, batch2 in itertools.combinations(batches, r=2):
            for t1, t2 in zip(batch1, batch2):
                if torch.all(t1 == t2):
                    raise AssertionError(
                        "Check the test to make sure that batches are distinct"
                    )

        # Concatenate the batches along the given batch dimension
        concat_batch: tuple[torch.Tensor, ...] = tuple(
            torch.cat(ts, dim=batch_dim) for ts in zip(*batches)
        )

        # Establish reference gradients using the concatenated batch
        fsdp_model.zero_grad()
        output = fsdp_model(*concat_batch)
        ref_loss = fsdp_model.module.get_loss(concat_batch, output)
        ref_loss.backward()
        ref_grads = [
            p.grad.detach().clone()
            for p in fsdp_model.parameters()
            if p.grad is not None
        ]

        # Compute and accumulate the gradients
        fsdp_model.zero_grad()
        losses = []
        batch_idx = 0
        for config in configs:
            sync_context = (
                fsdp_model.no_sync() if config.use_no_sync else contextlib.nullcontext()
            )
            with sync_context:
                for _ in range(config.num_iters):
                    if batch_idx == num_iters_to_acc - 1:
                        break  # always sync on the last iteration
                    batch = batches[batch_idx]
                    batch_idx += 1
                    output = fsdp_model(*batch)
                    loss = fsdp_model.module.get_loss(batch, output)
                    loss.backward()
                    losses.append(loss)
        output = fsdp_model(*batches[-1])
        loss = fsdp_model.module.get_loss(batches[-1], output)
        loss.backward()
        losses.append(loss)
        acc_loss = sum(losses)
        acc_grads = [
            p.grad.detach().clone()
            for p in fsdp_model.parameters()
            if p.grad is not None
        ]

        # Compare the losses and gradients
        torch.testing.assert_close(ref_loss, acc_loss)
        self.assertEqual(len(ref_grads), len(acc_grads))
        for ref_grad, acc_grad in zip(ref_grads, acc_grads):
            self.assertEqual(ref_grad.device, acc_grad.device)
            self.assertEqual(ref_grad.size(), acc_grad.size())
            self.assertEqual(ref_grad.dtype, acc_grad.dtype)
            torch.testing.assert_close(ref_grad, acc_grad)

        # Check that the optimizer step does not error
        optim.step()

    def _get_subtest_config(self) -> dict[str, list[Any]]:
        """Returns a subtest configuration that subtests prefetching."""
        return {
            "backward_prefetch": [
                None,
                BackwardPrefetch.BACKWARD_PRE,
                BackwardPrefetch.BACKWARD_POST,
            ],
            "sharding_strategy": [
                ShardingStrategy.FULL_SHARD,
                ShardingStrategy.SHARD_GRAD_OP,
                ShardingStrategy.NO_SHARD,
            ],
        }

    @onlyAccelerator
    @skip_if_lt_x_gpu(2)
    @parametrize(
        "configs",
        [
            _GradAccConfigs(
                [
                    _GradAccConfig(use_no_sync=True, num_iters=3),
                    _GradAccConfig(use_no_sync=False, num_iters=3),
                    _GradAccConfig(use_no_sync=True, num_iters=3),
                ]
            ),
            _GradAccConfigs(
                [
                    _GradAccConfig(use_no_sync=False, num_iters=3),
                    _GradAccConfig(use_no_sync=True, num_iters=3),
                    _GradAccConfig(use_no_sync=False, num_iters=3),
                ]
            ),
        ],
    )
    @parametrize("use_orig_params", [False, True])
    def test_grad_acc(
        self,
        device,
        configs: _GradAccConfigs,
        use_orig_params: bool,
    ):
        """
        Tests gradient accumulation without parameter CPU offloading.

        This exercises gradient accumulation inside and outside the
        ``no_sync()`` context manager, in particular by interleaving the two.
        It tests both interleaving starting with (and ending with, resp.)
        inside versus outside ``no_sync()`` to ensure that initial conditions
        (and final conditions, resp.) do not affect the correctness.
        """
        subtest_config = self._get_subtest_config()
        subtest_config["cpu_offload"] = [CPUOffload(offload_params=False)]
        self.run_subtests(
            subtest_config,
            self._test_grad_acc,
            device_id=device,
            batch_dim=1,
            configs=configs.configs,
            use_orig_params=use_orig_params,
        )

    @onlyAccelerator
    @skip_if_lt_x_gpu(2)
    @parametrize("use_orig_params", [False, True])
    def test_zero_grad(self, use_orig_params: bool):
        """
        Tests that ``zero_grad()`` after a ``no_sync()`` backward discards
        the previously synced gradient, and that ``zero_grad()`` inside
        ``summon_full_params`` does not break resharding (gh #207009).
        """

        class _SingleParam(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.p = torch.nn.Parameter(torch.zeros(8, dtype=torch.float64))

            def forward(self, c):
                return (self.p * c).sum()

        device = torch.device(device_type)

        def run_sequence(steps):
            model = FSDP(
                _SingleParam(), device_id=device, use_orig_params=use_orig_params
            )
            for s in steps:
                if s == "zero":
                    model.zero_grad()
                elif isinstance(s, tuple):
                    with model.no_sync():
                        model(float(s[1])).backward()
                else:
                    model(float(s)).backward()
            return set(next(model.parameters()).grad.tolist())

        for steps, expected in [
            ([1, "zero", 100], {100.0}),
            ([1, ("no_sync", 10), 100], {111.0}),
            (["zero", ("no_sync", 10), 100], {110.0}),
            ([1, ("no_sync", 10), "zero", 100], {100.0}),
        ]:
            self.assertEqual(run_sequence(steps), expected)

        # `zero_grad()` inside `summon_full_params` must not break the
        # gradient resharding on context exit: the saved shard is restored
        # there, so the next backward accumulates into it as before.
        # `summon_full_params` with grads requires `use_orig_params`.
        if use_orig_params:
            model = FSDP(
                _SingleParam(), device_id=device, use_orig_params=use_orig_params
            )
            model(1.0).backward()
            with FSDP.summon_full_params(model, with_grads=True):
                model.zero_grad()
            model(100.0).backward()
            self.assertEqual(set(next(model.parameters()).grad.tolist()), {101.0})

    @skip_if_lt_x_gpu(2)
    @parametrize("use_orig_params", [False, True])
    def test_grad_acc_cpu_offload(
        self,
        device,
        use_orig_params: bool,
    ):
        """
        Tests gradient accumulation with parameter CPU offloading.

        NOTE: Gradient accumulation without using the ``no_sync()`` context
        manager is not currently compatible with CPU offloading.
        """
        # Only test `no_sync` since outside `no_sync()` is not supported with
        # parameter CPU offloading
        configs = _GradAccConfigs([_GradAccConfig(use_no_sync=True, num_iters=3)])
        subtest_config = self._get_subtest_config()
        subtest_config["cpu_offload"] = [CPUOffload(offload_params=True)]
        self.run_subtests(
            subtest_config,
            self._test_grad_acc,
            device_id=device,
            batch_dim=1,
            configs=configs.configs,
            use_orig_params=use_orig_params,
        )

    @onlyAccelerator
    @skip_if_lt_x_gpu(2)
    def test_grad_acc_frozen_params(self, device):
        """
        Tests gradient accumulation in ``no_sync()`` with frozen and tied frozen
        parameters under ``use_orig_params=True``, verifying frozen grads stay
        ``None`` without corrupting accumulated gradients of trainable params.
        """
        self.run_subtests(
            {
                "sharding_strategy": [
                    ShardingStrategy.FULL_SHARD,
                    ShardingStrategy.SHARD_GRAD_OP,
                    ShardingStrategy.NO_SHARD,
                ],
                "freeze_idx": [0, 1],
            },
            self._test_grad_acc_frozen_params,
            device_id=device,
        )

    def _test_grad_acc_frozen_params(
        self,
        device_id,
        sharding_strategy: ShardingStrategy,
        freeze_idx: int,
    ):
        class TiedFrozenNet(nn.Module):
            def __init__(self, freeze_layer: int) -> None:
                super().__init__()
                self.l0 = nn.Linear(4, 4)
                self.l1 = nn.Linear(4, 4)
                self.l2 = nn.Linear(4, 4)
                frozen = self.l0 if freeze_layer == 0 else self.l1
                self.l2.weight = frozen.weight
                for p in frozen.parameters():
                    p.requires_grad = False

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.l2(self.l1(self.l0(x)))

        dev_type = torch.device(device_id).type
        rank_device = torch.device(dev_type, self.rank)
        torch.manual_seed(0)
        base = TiedFrozenNet(freeze_idx).to(dev_type)
        ddp_model = DDP(copy.deepcopy(base), device_ids=[rank_device])
        fsdp_model = FSDP(
            copy.deepcopy(base),
            use_orig_params=True,
            sharding_strategy=sharding_strategy,
            device_id=rank_device,
        )

        inputs = []
        for step in range(3):
            torch.manual_seed(100 * self.rank + step)
            inputs.append(torch.randn(2, 4, device=dev_type))

        with ddp_model.no_sync():
            ddp_model(inputs[0]).sum().backward()
            ddp_model(inputs[1]).sum().backward()
        ddp_model(inputs[2]).sum().backward()

        with fsdp_model.no_sync():
            for mb in range(2):
                fsdp_model(inputs[mb]).sum().backward()
                for param in fsdp_model.parameters():
                    if not param.requires_grad:
                        self.assertIsNone(param.grad)
                    else:
                        self.assertIsNotNone(param.grad)
                self.assertIsNone(fsdp_model._fsdp_wrapped_module.l2.weight.grad)
                self.assertFalse(fsdp_model._handle._writeback_orig_params())
        fsdp_model(inputs[2]).sum().backward()

        with FSDP.summon_full_params(fsdp_model, with_grads=True):
            for (n1, p1), (n2, p2) in zip(
                ddp_model.module.named_parameters(),
                fsdp_model.named_parameters(),
                strict=True,
            ):
                self.assertEqual(n1, clean_tensor_name(n2))
                if not p2.requires_grad:
                    self.assertIsNone(p2.grad)
                else:
                    self.assertIsNotNone(p2.grad)
                    self.assertEqual(p1.grad, p2.grad)
            self.assertIsNone(fsdp_model._fsdp_wrapped_module.l2.weight.grad)

    @onlyAccelerator
    @skip_if_lt_x_gpu(2)
    def test_grad_acc_unfreeze_and_writeback_no_sync(self, device):
        """
        Tests unfreezing a parameter mid-``no_sync()`` across sharding
        strategies (verifying stale frozen-step slices are zeroed and
        ``_is_grad_none_mask`` resets cleanly) and verifies
        ``_writeback_orig_params`` return values for frozen vs trainable grads.
        """
        self.run_subtests(
            {
                "sharding_strategy": [
                    ShardingStrategy.FULL_SHARD,
                    ShardingStrategy.SHARD_GRAD_OP,
                    ShardingStrategy.NO_SHARD,
                ],
                "freeze_idx": [0, 1],
            },
            self._test_grad_acc_unfreeze_and_writeback_no_sync,
            device_id=device,
        )

    def _test_grad_acc_unfreeze_and_writeback_no_sync(
        self,
        device_id,
        sharding_strategy: ShardingStrategy,
        freeze_idx: int,
    ):
        dev_type = torch.device(device_id).type
        rank_device = torch.device(dev_type, self.rank)
        torch.manual_seed(0)
        base = nn.Sequential(nn.Linear(3, 5), nn.Linear(5, 3)).to(dev_type)
        for p in base[freeze_idx].parameters():
            p.requires_grad = False

        all_inputs = []
        for r in range(self.world_size):
            rank_inputs = []
            for step in range(3):
                torch.manual_seed(200 * r + step)
                rank_inputs.append(torch.randn(2, 3, device=dev_type))
            all_inputs.append(rank_inputs)

        ref_model = copy.deepcopy(base)
        for r in range(self.world_size):
            ref_model(all_inputs[r][0]).sum().backward()
        for p in ref_model[freeze_idx].parameters():
            p.requires_grad = True
        for r in range(self.world_size):
            ref_model(all_inputs[r][1]).sum().backward()
            ref_model(all_inputs[r][2]).sum().backward()
        for p in ref_model.parameters():
            p.grad /= self.world_size

        fsdp_model = FSDP(
            copy.deepcopy(base),
            use_orig_params=True,
            sharding_strategy=sharding_strategy,
            device_id=rank_device,
        )
        inputs = all_inputs[self.rank]

        with fsdp_model.no_sync():
            fsdp_model(inputs[0]).sum().backward()
            for p in fsdp_model._fsdp_wrapped_module[freeze_idx].parameters():
                self.assertIsNone(p.grad)
            self.assertFalse(fsdp_model._handle._writeback_orig_params())

        for p in fsdp_model._fsdp_wrapped_module[freeze_idx].parameters():
            p.requires_grad = True

        with fsdp_model.no_sync():
            fsdp_model(inputs[1]).sum().backward()
        fsdp_model(inputs[2]).sum().backward()

        with FSDP.summon_full_params(fsdp_model, with_grads=True):
            for (n1, p1), (n2, p2) in zip(
                ref_model.named_parameters(),
                fsdp_model.named_parameters(),
                strict=True,
            ):
                self.assertEqual(n1, clean_tensor_name(n2))
                self.assertIsNotNone(p2.grad)
                self.assertEqual(p1.grad, p2.grad)

        handle = fsdp_model._handle
        trainable_param = fsdp_model._fsdp_wrapped_module[1].weight
        if sharding_strategy == ShardingStrategy.NO_SHARD:
            self.assertFalse(handle._writeback_orig_params())
            trainable_param.grad = trainable_param.grad.detach().clone()
            self.assertTrue(handle._writeback_orig_params())
            trainable_param.grad = None
            self.assertTrue(handle._writeback_orig_params())
        else:
            fsdp_model.zero_grad(set_to_none=True)
            with fsdp_model.no_sync():
                fsdp_model(inputs[0]).sum().backward()
                self.assertFalse(handle._writeback_orig_params())
                trainable_param.grad = None
                self.assertTrue(handle._writeback_orig_params())


instantiate_device_type_tests(TestGradAcc, globals(), allow_xpu=True)

if __name__ == "__main__":
    run_tests()
