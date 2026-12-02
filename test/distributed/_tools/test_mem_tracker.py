# Owner(s): ["oncall: distributed"]
import gc
import unittest

import torch
import torch.nn as nn
from torch.distributed._tools.mem_tracker import (
    _PYTORCH_MIN_ALLOCATE,
    _MemRefType,
    _WeakRefInfo,
    MemTracker,
)
from torch.testing._internal.common_utils import (
    run_tests,
    TEST_CUDA,
    TEST_XPU,
    TestCase,
)
from torch.utils.checkpoint import checkpoint


class TestMemTracker(TestCase):
    def _init_cublas_workspace(self, dev: torch.device):
        lin = torch.nn.Linear(768, 768, device=dev)
        inp = torch.randn(1, 768, device=dev)
        lin(inp).sum().backward()
        del lin
        del inp

    def _reset_mem_stats(self, dev: torch.device):
        mod = torch.get_device_module(dev)
        mod.empty_cache()
        mod.reset_accumulated_memory_stats(dev)
        mod.reset_peak_memory_stats(dev)

    @unittest.skipIf(
        not TEST_CUDA and not TEST_XPU, "Neither CUDA or XPU is not available"
    )
    def test_accelerator_tracker_equivalence(
        self,
    ):
        """
        Tests that the tracker correctly calculates the peak memory.
        """
        dev = torch.device(torch.accelerator.current_device_index())
        self._init_cublas_workspace(dev)
        gc.collect(1)
        self._reset_mem_stats(dev)
        mod = torch.get_device_module(dev)
        mem_stats = mod.memory_stats(dev)
        pre_acc_active = mem_stats["active_bytes.all.current"]
        # Keep tensor memory large enough that allocator-visible library workspaces
        # do not dominate this tensor-tracking accuracy test.
        # TODO(eqy): Account for operation-scoped BLAS workspaces directly once
        # workspace caching is disabled by default on all backends.
        bsz, n_layers, dim, dtype = 16, 4, 3072, torch.bfloat16

        class DummyModel(nn.Module):
            def __init__(self, n_layers: int, dim: int, dtype: torch.dtype):
                super().__init__()
                self.linears = nn.ModuleList()
                for _ in range(n_layers):
                    self.linears.append(nn.Linear(dim, dim, dtype=dtype))
                    self.linears.append(nn.ReLU())

            def forward(self, x):
                for layer in self.linears:
                    x = layer(x)
                return x

        with torch.device(dev):
            model = DummyModel(n_layers, dim, dtype=dtype)
        optim = torch.optim.Adam(model.parameters(), foreach=True)
        input_batch = torch.randn(bsz, dim, device=dev, dtype=dtype)
        mem_tracker = MemTracker()
        mem_tracker.track_external(model, optim, input_batch)
        with mem_tracker as mt:
            for iter_idx in range(2):
                model(input_batch).sum().backward()
                optim.step()
                optim.zero_grad()
                if iter_idx == 0:
                    mt.reset_mod_stats()
        # Check for accuracy of peak memory

        tracker_max = mt.get_tracker_snapshot("peak")[dev]["Total"]
        mem_stats = mod.memory_stats(dev)
        acc_max = mem_stats["active_bytes.all.peak"] - pre_acc_active
        accuracy = tracker_max / acc_max
        self.assertAlmostEqual(accuracy, 1.0, delta=0.1)

    @unittest.skipIf(
        not TEST_CUDA and not TEST_XPU, "Neither CUDA or XPU is not available"
    )
    def test_tracker_with_activation_checkpointing(
        self,
    ):
        """
        Tests that the tracker correctly computes the peak memory during activation checkpointing.
        """
        dev = torch.device(torch.accelerator.current_device_index())
        self._init_cublas_workspace(dev)
        gc.collect(1)
        self._reset_mem_stats(dev)
        mod = torch.get_device_module(dev)
        mem_stats = mod.memory_stats(dev)
        pre_acc_active = mem_stats["active_bytes.all.current"]

        bsz, n_layers, dim, dtype = 128, 4, 1024, torch.float16

        class MLPBlock(nn.Module):
            def __init__(self, dim: int, dtype: torch.dtype):
                super().__init__()
                self.mlp_block = nn.Sequential(
                    nn.Linear(dim, 2 * dim, dtype=dtype),
                    nn.ReLU(),
                    nn.Linear(2 * dim, dim, dtype=dtype),
                )

            def forward(self, x):
                return self.mlp_block(x)

        class MyModule(nn.Module):
            def __init__(
                self, n_layers: int, dim: int, dtype: torch.dtype, use_ac: bool = False
            ):
                super().__init__()
                self.mlp_blocks = nn.ModuleList()
                self.use_ac = use_ac
                for _ in range(n_layers):
                    self.mlp_blocks.append(MLPBlock(dim, dtype=dtype))

            def forward(self, x):
                for i, block in enumerate(self.mlp_blocks):
                    if i >= 1 and self.use_ac:
                        x = checkpoint(
                            block, x, preserve_rng_state=True, use_reentrant=False
                        )
                    else:
                        x = block(x)
                return x

        with torch.device(dev):
            model = MyModule(n_layers, dim, dtype, True)
        optim = torch.optim.Adam(model.parameters(), foreach=True)
        mem_tracker = MemTracker()
        mem_tracker.track_external(model, optim)
        with mem_tracker as mt:
            input_batch = torch.randn(bsz, dim, dim, device=dev, dtype=dtype)
            for iter_idx in range(2):
                model(input_batch).sum().backward()
                optim.step()
                optim.zero_grad()
                if iter_idx == 0:
                    mt.reset_mod_stats()

        # Check for accuracy of peak memory
        tracker_max = mt.get_tracker_snapshot("peak")[dev]["Total"]
        mem_stats = mod.memory_stats(dev)
        acc_max = mem_stats["active_bytes.all.peak"] - pre_acc_active
        accuracy = tracker_max / acc_max
        self.assertAlmostEqual(accuracy, 1.0, delta=0.1)

    @unittest.skipIf(
        _PYTORCH_MIN_ALLOCATE == 1,
        "Caching allocator disabled; allocation rounding is a no-op",
    )
    def test_mem_consumed_rounding(self):
        """
        Tests that ``_WeakRefInfo._calculate_mem_consumed`` applies the 512-byte
        allocation rounding to storages on caching-allocator-backed devices
        (cuda and the current accelerator), and reports the exact byte count
        for all other devices.
        """
        # CPU storages must never be rounded, regardless of accelerator
        # availability or allocator settings.
        numels, element_size = 3, 4
        winfo = _WeakRefInfo(numels, element_size, torch.device("cpu"), _MemRefType.ACT)
        self.assertEqual(winfo.mem_consumed, numels * element_size)

        # "cuda" storages are always rounded: the check must depend on the
        # storage's own device, not on the process-wide accelerator, so real
        # CUDA storages keep their rounding even when a PrivateUse1 backend
        # is the current accelerator, and CUDA fake tensors on non-CUDA
        # builds are accounted with the CUDA allocator's granularity.
        winfo = _WeakRefInfo(
            numels, element_size, torch.device("cuda"), _MemRefType.ACT
        )
        self.assertEqual(winfo.mem_consumed, _PYTORCH_MIN_ALLOCATE)

        accelerator = torch.accelerator.current_accelerator()
        if accelerator is None or accelerator.type == "cuda":
            # The current accelerator is already covered by the "cuda" case
            # above (or there is none); nothing more to check.
            return

        # Storages on the current non-CUDA accelerator are rounded too.
        winfo = _WeakRefInfo(numels, element_size, accelerator, _MemRefType.PARAM)
        self.assertEqual(winfo.mem_consumed, _PYTORCH_MIN_ALLOCATE)

        # Accelerator storages already aligned to the minimum allocation size
        # stay unchanged.
        aligned_numels = _PYTORCH_MIN_ALLOCATE // element_size
        winfo = _WeakRefInfo(
            aligned_numels, element_size, accelerator, _MemRefType.PARAM
        )
        self.assertEqual(winfo.mem_consumed, aligned_numels * element_size)

        # An accelerator storage one element above the aligned size is rounded
        # up to the next multiple of _PYTORCH_MIN_ALLOCATE.
        winfo = _WeakRefInfo(
            aligned_numels + 1, element_size, accelerator, _MemRefType.PARAM
        )
        self.assertEqual(winfo.mem_consumed, 2 * _PYTORCH_MIN_ALLOCATE)

    @unittest.skipIf(
        _PYTORCH_MIN_ALLOCATE == 1,
        "Caching allocator disabled; allocation rounding is a no-op",
    )
    def test_mem_consumed_rounding_mocked_accelerator(self):
        """
        Tests the per-storage rounding without accelerator hardware: with a
        non-CUDA accelerator registered as the current one, cuda storages
        keep their rounding and storages on the accelerator's device are
        rounded too, so the check cannot depend on the process-wide
        accelerator alone (it must consult each storage's own device).
        """
        from unittest import mock

        import torch.distributed._tools.mem_tracker as mem_tracker_module

        numels, element_size = 3, 4

        def _restore_cache():
            mem_tracker_module._get_caching_allocator_device_types.cache_clear()

        self.addCleanup(_restore_cache)
        _restore_cache()  # don't inherit a cached set from earlier tests

        with mock.patch.object(
            torch.accelerator,
            "current_accelerator",
            return_value=torch.device("xpu"),
        ):
            _restore_cache()
            # cpu storages are never rounded
            winfo = _WeakRefInfo(
                numels, element_size, torch.device("cpu"), _MemRefType.ACT
            )
            self.assertEqual(winfo.mem_consumed, numels * element_size)
            # cuda storages are rounded even though the current accelerator
            # is not cuda (this fails on the pre-PR process-wide check)
            winfo = _WeakRefInfo(
                numels, element_size, torch.device("cuda"), _MemRefType.ACT
            )
            self.assertEqual(winfo.mem_consumed, _PYTORCH_MIN_ALLOCATE)
            # storages on the current accelerator's device are rounded too
            winfo = _WeakRefInfo(
                numels, element_size, torch.device("xpu"), _MemRefType.PARAM
            )
            self.assertEqual(winfo.mem_consumed, _PYTORCH_MIN_ALLOCATE)
            # aligned sizes stay unchanged; one element above rounds to the
            # next 512-byte multiple
            aligned_numels = _PYTORCH_MIN_ALLOCATE // element_size
            for device in (torch.device("cuda"), torch.device("xpu")):
                winfo = _WeakRefInfo(
                    aligned_numels, element_size, device, _MemRefType.PARAM
                )
                self.assertEqual(winfo.mem_consumed, aligned_numels * element_size)
                winfo = _WeakRefInfo(
                    aligned_numels + 1, element_size, device, _MemRefType.PARAM
                )
                self.assertEqual(winfo.mem_consumed, 2 * _PYTORCH_MIN_ALLOCATE)

    def test_tracker_attribution(self):
        """
        Tests that the tracker correctly categorizes params, gradients, and optimizer states.
        """
        dev = torch.device(torch.get_default_device())
        gc.collect(1)
        bsz, n_layers, dim, dtype = 16, 3, 128, torch.float32

        def get_param_grad_optstate_actual_bytes(
            model: nn.Module, opt: torch.optim.Optimizer
        ) -> tuple[int, int, int]:
            param_bytes = 0
            grad_bytes = 0
            opt_state_bytes = 0
            for param in model.parameters():
                if param.device == dev:
                    param_bytes += param.numel() * param.element_size()
                if param.grad is not None and param.grad.device == dev:
                    grad_bytes += param.grad.numel() * param.grad.element_size()

            for state in opt.state.values():
                for v in state.values():
                    if isinstance(v, torch.Tensor) and v.device == dev:
                        opt_state_bytes += v.numel() * v.element_size()
            return param_bytes, grad_bytes, opt_state_bytes

        def get_param_grad_optstate_bytes_from_tracker(
            tracker: MemTracker,
        ) -> tuple[int, int, int]:
            snapshot = tracker.get_tracker_snapshot()
            param_bytes = snapshot[dev]["Parameter"]
            grad_bytes = snapshot[dev]["Gradient"]
            opt_state_bytes = snapshot[dev]["Optstate"]
            return param_bytes, grad_bytes, opt_state_bytes

        def test_attribution_equivalence(
            mt: MemTracker,
            model: nn.Module,
            opt: torch.optim.Optimizer,
        ) -> None:
            actual = get_param_grad_optstate_actual_bytes(model, opt)
            tracker = get_param_grad_optstate_bytes_from_tracker(mt)
            for a, b in zip(actual, tracker):
                if a == 0:
                    self.assertEqual(b, 0)
                else:
                    self.assertAlmostEqual(b / a, 1.0, delta=0.1)

        class DummyModel(nn.Module):
            def __init__(self, n_layers: int, dim: int, dtype: torch.dtype):
                super().__init__()
                self.MLP_layers = nn.ModuleList()
                for _ in range(n_layers):
                    self.MLP_layers.extend(
                        [nn.Linear(dim, 2 * dim, dtype=dtype), nn.GELU()]
                    )
                    self.MLP_layers.extend(
                        [nn.Linear(2 * dim, dim, dtype=dtype), nn.GELU()]
                    )

            def forward(self, x):
                for layer in self.MLP_layers:
                    x = layer(x)
                return x

        with torch.device(dev):
            model = DummyModel(n_layers, dim, dtype=dtype)
        optim = torch.optim.Adam(model.parameters(), foreach=True)
        mem_tracker = MemTracker()
        mem_tracker.track_external(model, optim)
        with mem_tracker as mt:
            input_batch = torch.randn(bsz, dim, device=dev, dtype=dtype)
            # Before forward: Only parameters and input are allocated
            test_attribution_equivalence(mt, model, optim)
            output = model(input_batch)
            output.sum().backward()
            # After backward: Gradients are allocated
            test_attribution_equivalence(mt, model, optim)
            output = None
            optim.step()
            # After step: Optimizer state is allocated
            test_attribution_equivalence(mt, model, optim)
            optim.zero_grad()
            # After zero_grad: Gradients are deallocated
            test_attribution_equivalence(mt, model, optim)


if __name__ == "__main__":
    run_tests()
