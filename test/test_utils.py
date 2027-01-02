# mypy: allow-untyped-defs
# Owner(s): ["module: unknown"]

import importlib.util
import json
import multiprocessing
import os
import random
import shutil
import subprocess
import sys
import tempfile
import textwrap
import traceback
import types
import unittest
import warnings
import weakref
from pathlib import Path
from typing import Any, cast
from unittest import mock

import torch
import torch.nn as nn
import torch.utils.cpp_extension
import torch.utils.data
from torch._utils import (
    _format_lazy_call_stack,
    _get_lazy_call_stack,
    _LazySeedTracker,
    try_import,
)
from torch._utils_internal import deprecated
from torch.testing._internal.common_device_type import (
    deviceCountAtLeast,
    instantiate_device_type_tests,
    onlyAccelerator,
    onlyCPU,
    ops,
)
from torch.testing._internal.common_methods_invocations import op_db
from torch.testing._internal.common_utils import (  # type: ignore[attr-defined]
    instantiate_parametrized_tests,
    IS_FBCODE,
    IS_SANDCASTLE,
    IS_WINDOWS,
    load_tests,
    parametrize,
    skipIfTorchDynamo,
    TEST_WITH_ASAN,
)
from torch.utils._device import set_device
from torch.utils._pytree import tree_all_only, tree_any
from torch.utils._traceback import (
    CapturedTraceback,
    format_traceback_short,
    report_compile_source_on_error,
    shorten_filename,
)
from torch.utils.checkpoint import (
    _infer_device_type,
    checkpoint,
    checkpoint_sequential,
    get_device_states,
)
from torch.utils.data import DataLoader


# load_tests from torch.testing._internal.common_utils is used to automatically filter tests for
# sharding on sandcastle. This line silences flake warnings
load_tests = load_tests  # noqa: PLW0127

from torch.testing._internal.common_utils import run_tests, TestCase


# mypy: disable-error-code="name-defined"


class RandomDatasetMock(torch.utils.data.Dataset):
    def __getitem__(self, index):
        return torch.tensor([torch.rand(1).item(), random.uniform(0, 1)])

    def __len__(self):
        return 1000


class TestCheckpoint(TestCase):
    # This runs checkpoint_sequential on each of the nets in
    # module_lists_to_compare, and compares them against the uncheckpointed model.
    # To compare, it checks outputs as well as input gradients and parameter gradients
    def _check_checkpoint_sequential(
        self,
        model,
        module_lists_to_compare,
        num_chunks,
        input,
        use_reentrant,
    ):
        # not checkpointed
        out = model(input)
        out_not_checkpointed = out.detach().clone()
        model.zero_grad()
        out.sum().backward()
        grad_not_checkpointed = {
            name: param.grad.detach().clone()
            for name, param in model.named_parameters()
        }
        input_grad_not_checkpointed = input.grad.detach().clone()
        for model_to_compare in module_lists_to_compare:
            # checkpointed model by passing list of modules
            detached = input.detach()
            detached.requires_grad = True

            # pass list of modules to checkpoint
            out = checkpoint_sequential(
                model_to_compare, num_chunks, detached, use_reentrant=use_reentrant
            )
            out_checkpointed = out.detach().clone()
            model.zero_grad()
            out.sum().backward()
            grad_checkpointed = {
                name: param.grad.detach().clone()
                for name, param in model.named_parameters()
            }
            input_grad_checkpointed = detached.grad.detach().clone()
            # compare outputs as well as the gradients of input and parameters
            self.assertEqual(out_checkpointed, out_not_checkpointed)
            self.assertEqual(input_grad_not_checkpointed, input_grad_checkpointed)
            for name in grad_checkpointed:
                self.assertEqual(grad_checkpointed[name], grad_not_checkpointed[name])

    # Test whether checkpoint is being triggered or not. For this, we check
    # the number of times forward pass happens
    @skipIfTorchDynamo(msg="https://github.com/pytorch/pytorch/issues/97402")
    def test_checkpoint_trigger(self):
        class Net(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.counter = 0

            def forward(self, input_var):
                self.counter += 1
                # For reentrant, need to have autograd actually
                # pack a tensor to trigger recomp
                ret = input_var * torch.tensor(2.0)
                return ret

        # checkpointed
        for use_reentrant in [True, False]:
            with self.subTest(use_reentrant=use_reentrant):
                modules = [Net() for _ in range(10)]
                for m in modules:
                    self.assertEqual(m.counter, 0)
                input_var = torch.randn(3, 4, requires_grad=True)
                out = checkpoint_sequential(
                    modules, 2, input_var, use_reentrant=use_reentrant
                )
                for m in modules:
                    self.assertEqual(m.counter, 1)
                out.sum().backward()
                for m in modules[: (len(modules) // 2)]:
                    self.assertEqual(m.counter, 2)
                for m in modules[(len(modules) // 2) :]:
                    self.assertEqual(m.counter, 1)

    def test_checkpoint_valid(self):
        model = nn.Sequential(
            nn.Linear(100, 50),
            nn.ReLU(),
            nn.Linear(50, 20),
            nn.ReLU(),
            nn.Linear(20, 5),
            nn.ReLU(),
        )

        input_var = torch.randn(1, 100, requires_grad=True)

        # checkpointed
        chunks = 2
        modules = list(model.children())
        out = checkpoint_sequential(modules, chunks, input_var, use_reentrant=True)
        with self.assertRaisesRegex(
            RuntimeError, "torch.utils.checkpoint is incompatible"
        ):
            torch.autograd.grad(
                outputs=[out],
                grad_outputs=[torch.ones(1, 5)],
                inputs=[input_var],
                create_graph=True,
            )
        # works with use_reentrant=False, and grads are the same
        out = model(input_var)
        grads_no_checkpoint = torch.autograd.grad(
            outputs=[out],
            grad_outputs=[torch.ones(1, 5)],
            inputs=[input_var],
            create_graph=True,
        )
        out_checkpoint = checkpoint_sequential(
            modules, chunks, input_var, use_reentrant=False
        )
        # check outputs are the same
        self.assertEqual(out_checkpoint, out)
        grads_checkpoint = torch.autograd.grad(
            outputs=[out_checkpoint],
            grad_outputs=[torch.ones(1, 5)],
            inputs=[input_var],
            create_graph=True,
        )
        self.assertEqual(grads_no_checkpoint, grads_checkpoint)

    def test_checkpoint(self):
        for use_reentrant in [True, False]:
            with self.subTest(use_reentrant=use_reentrant):
                model = nn.Sequential(
                    nn.Linear(100, 50),
                    nn.ReLU(),
                    nn.Linear(50, 20),
                    nn.ReLU(),
                    nn.Linear(20, 5),
                    nn.ReLU(),
                )

                # Compare uncheckpointed model with its checkpointed counterparts
                # In addition to running checkpoint_sequential on the nn.Sequential
                # instance, we also run the function on the list of functions within
                # the module.
                self._check_checkpoint_sequential(
                    model,
                    [list(model.children()), model],
                    2,
                    torch.randn(1, 100, requires_grad=True),
                    use_reentrant=use_reentrant,
                )

    def test_checkpoint_module_list(self):
        class ModuleListNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                module_list = [
                    nn.Linear(100, 50),
                    nn.ReLU(),
                    nn.Linear(50, 20),
                    nn.ReLU(),
                    nn.Linear(20, 5),
                    nn.ReLU(),
                ]
                self.module_list = nn.ModuleList(module_list)

            def forward(self, input):
                for layer in self.module_list:
                    input = layer(input)
                return input

        for use_reentrant in [True, False]:
            with self.subTest(use_reentrant=use_reentrant):
                model = ModuleListNet()

                # Compare uncheckpointed model with its checkpointed counterparts.
                self._check_checkpoint_sequential(
                    model,
                    [list(model.module_list.children()), model.module_list],
                    2,
                    torch.randn(1, 100, requires_grad=True),
                    use_reentrant=use_reentrant,
                )

    def test_checkpoint_sequential_deprecated_multiple_args(self):
        class Two(nn.Module):
            def forward(self, a, b):
                return a, b

        model = nn.Sequential(Two())
        a = torch.randn(1, 100, requires_grad=True)
        b = torch.randn(1, 100, requires_grad=True)

        for use_reentrant in [True, False]:
            with self.subTest(use_reentrant=use_reentrant):
                with self.assertRaises(TypeError):
                    checkpoint_sequential(model, 1, a, b)  # type: ignore[call-arg]

    def test_checkpoint_sequential_deprecated_no_args(self):
        class Noop(nn.Module):
            def forward(self):
                pass

        model = nn.Sequential(Noop())
        for use_reentrant in [True, False]:
            with self.subTest(use_reentrant=use_reentrant):
                with self.assertRaises(TypeError):
                    checkpoint_sequential(model, 1)  # type: ignore[call-arg]

    def test_checkpoint_rng_cpu(self):
        for _ in range(5):
            inp = torch.randn(20000, device="cpu").requires_grad_()
            phase1 = torch.nn.Dropout()
            phase2 = torch.nn.Dropout()

            def run_fn(input):
                return phase2(input)

            state = torch.get_rng_state()

            out = phase1(inp)
            out = checkpoint(run_fn, out, use_reentrant=True)
            out.sum().backward()
            grad_with_checkpointing = inp.grad

            torch.set_rng_state(state)

            inp.grad = None

            out = phase1(inp)
            out = run_fn(out)
            out.sum().backward()
            grad_no_checkpointing = inp.grad

            self.assertEqual(grad_with_checkpointing, grad_no_checkpointing)

    def test_checkpoint_non_tensor(self):
        def run_fn(tensor1, tensor2):
            if tensor2 is None:
                return tensor1
            return tensor1 + tensor2

        input_var = torch.randn(1, 100, requires_grad=True)
        out = checkpoint(run_fn, input_var, None, use_reentrant=True)
        out.sum().backward()

    def test_checkpoint_non_tensor_inputs_outputs(self):
        def foo(t1, t2, scale, t3):
            t4 = t1 + t2 * t3
            t5 = t1 * t2 + t3
            t4 *= scale
            t5 *= scale
            return scale, t4, None, True, t5, "bar", t1

        t1 = torch.rand(10, requires_grad=True)
        t2 = torch.rand(10, requires_grad=True)
        t3 = torch.rand(10)
        scale = random.randint(0, 10)
        res = checkpoint(foo, t1, t2, scale, t3, use_reentrant=True)
        self.assertEqual(scale, res[0])
        self.assertEqual((t1 + t2 * t3) * scale, res[1])
        self.assertEqual(None, res[2])
        self.assertEqual(True, res[3])
        self.assertEqual((t1 * t2 + t3) * scale, res[4])
        self.assertEqual("bar", res[5])
        self.assertEqual(t1, res[6])

        # Validate running backward.
        res[1].sum().backward(retain_graph=True)
        res[4].sum().backward(retain_graph=True)
        res[6].sum().backward()
        with self.assertRaisesRegex(
            RuntimeError, "Trying to backward through the graph a second time"
        ):
            res[6].sum().backward()
        t1_grad = t1.grad
        t2_grad = t2.grad

        # Reset grads, run without checkpoint and validate we receive same grads.
        t1.grad = None
        t2.grad = None
        res = foo(t1, t2, scale, t3)
        torch.autograd.backward([res[1].sum(), res[4].sum(), res[6].sum()])
        self.assertEqual(t1.grad, t1_grad)
        self.assertEqual(t2.grad, t2_grad)

    def test_checkpoint_no_tensors(self):
        def foo(t1, t2, scale, t3):
            t4 = t1 + t2 * t3
            t5 = t1 * t2 + t3
            t4 *= scale
            t5 *= scale
            return scale, t4, None, True, t5, "bar", t1

        t1 = random.random()
        t2 = random.random()
        t3 = random.random()
        scale = random.randint(0, 10)
        res = checkpoint(foo, t1, t2, scale, t3, use_reentrant=True)
        self.assertEqual(scale, res[0])
        self.assertEqual((t1 + t2 * t3) * scale, res[1])
        self.assertEqual(None, res[2])
        self.assertEqual(True, res[3])
        self.assertEqual((t1 * t2 + t3) * scale, res[4])
        self.assertEqual("bar", res[5])
        self.assertEqual(t1, res[6])

    def test_checkpoint_partial_grad(self):
        def run_fn(tensor1, tensor2):
            # tensor 2 is used for other application logic
            return tensor1, tensor2

        input_var = torch.randn(1, 4, requires_grad=True)
        input_var2 = torch.randn(1, 4, requires_grad=False)
        out = checkpoint(run_fn, input_var, input_var2, use_reentrant=True)
        out[0].sum().backward()

        def run_fn2(tensor1, tensor2):
            return tensor1

        input_var = torch.randn(1, 4, requires_grad=False)
        input_var2 = torch.randn(1, 4, requires_grad=True)
        with self.assertRaisesRegex(
            RuntimeError,
            r"none of output has requires_grad=True, this checkpoint\(\) is not necessary",
        ):
            out = checkpoint(run_fn2, input_var, input_var2, use_reentrant=True)
            out.sum().backward()

    @unittest.skipIf(not torch.accelerator.is_available(), "No accelerator")
    def test_checkpointing_without_reentrant_early_free(self):
        _acc = torch.accelerator.current_accelerator()
        if _acc is None:
            self.skipTest("current_accelerator() not supported")

        _device_type = _acc.type

        # Functional check: verify memory tracking actually works on this backend
        test_tensor = torch.zeros(1024, device=_device_type)
        torch.accelerator.synchronize()
        if torch.accelerator.memory_allocated() == 0:
            del test_tensor
            self.skipTest(f"{_device_type} does not support memory_allocated tracking")
        del test_tensor

        def _do_test(fn, should_free):
            stats: list[int] = []

            def track(x, idx):
                def hook(_unused):
                    self.assertEqual(len(stats), idx)
                    torch.accelerator.synchronize()
                    stats.append(torch.accelerator.memory_allocated())
                    if idx > 0:
                        if should_free:
                            self.assertLess(stats[idx], stats[idx - 1])
                        else:
                            self.assertEqual(stats[idx], stats[idx - 1])

                x.register_hook(hook)

            def test_fn(x):
                x = x**2
                track(x, 2)
                x = x**2
                track(x, 1)
                x = x**2
                track(x, 0)
                x = x**2
                return x.sum()

            fn(test_fn)

            return stats

        x = torch.zeros(10, device=_device_type, requires_grad=True)
        x.grad = torch.zeros_like(x)

        non_retain_stats = _do_test(lambda fn: fn(x).backward(), True)

        _unused_retain_stats = _do_test(
            lambda fn: fn(x).backward(retain_graph=True), False
        )

        checkpoint_non_retain_stats = _do_test(
            lambda fn: checkpoint(fn, x, use_reentrant=False).backward(), True
        )

        checkpoint_retain_stats = _do_test(
            lambda fn: checkpoint(fn, x, use_reentrant=False).backward(
                retain_graph=True
            ),
            True,
        )

        self.assertEqual(non_retain_stats, checkpoint_non_retain_stats)
        self.assertEqual(non_retain_stats, checkpoint_retain_stats)

    def test_infer_device_state_recursive_meta(self):
        inp = {"foo": torch.rand(10, device="meta")}
        device_type = _infer_device_type(inp)
        self.assertEqual("meta", device_type)


class TestCheckpointDeviceType(TestCase):
    @onlyAccelerator
    def test_checkpoint_rng_accelerator(self, device):
        for _ in range(5):
            inp = torch.randn(20000, device=device).requires_grad_()
            phase1 = torch.nn.Dropout()
            phase2 = torch.nn.Dropout()

            def run_fn(input):
                return phase2(input)

            state = torch.get_device_module(device).get_rng_state()

            out = phase1(inp)
            out = checkpoint(run_fn, out, use_reentrant=True)
            out.sum().backward()
            grad_with_checkpointing = inp.grad

            torch.get_device_module(device).set_rng_state(state)

            inp.grad = None

            out = phase1(inp)
            out = run_fn(out)
            out.sum().backward()
            grad_no_checkpointing = inp.grad

            self.assertEqual(grad_with_checkpointing, grad_no_checkpointing)

    @onlyAccelerator
    def test_checkpoint_not_preserve_rng_state_and_without_reentrant(self, device):
        inp = torch.randn(2, device=device).requires_grad_()
        layer = torch.nn.Dropout()

        def run_fn(input):
            return layer(input)

        out = checkpoint(run_fn, inp, use_reentrant=False, preserve_rng_state=False)
        out.sum().backward()

    @onlyAccelerator
    @deviceCountAtLeast(2)
    def test_get_device_states_recursive(self, devices):
        dev_type = torch.device(devices[0]).type
        inp = {
            "foo": torch.rand(10, device=f"{dev_type}:0"),
            "bar": [torch.rand(10, device=f"{dev_type}:1")],
        }
        device_ids, device_states = get_device_states(inp)
        self.assertEqual(2, len(device_ids))
        self.assertEqual(2, len(device_states))
        self.assertEqual(0, device_ids[0])
        self.assertEqual(1, device_ids[1])
        self.assertTrue(isinstance(device_states[0], torch.Tensor))
        self.assertTrue(isinstance(device_states[1], torch.Tensor))

    @onlyAccelerator
    @deviceCountAtLeast(2)
    def test_infer_device_state_recursive_multi_device(self, devices):
        dev_type = torch.device(devices[0]).type
        inp = {
            "foo": torch.rand(10, device=f"{dev_type}:0"),
            "bar": [torch.rand(10, device=f"{dev_type}:1")],
        }
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _device_type = _infer_device_type(inp)
            self.assertEqual(dev_type, _device_type)
        inp = {
            "foo": torch.rand(10, device=f"{dev_type}:0"),
            "bar": [torch.rand(10, device=f"{dev_type}:0")],
        }
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _device_type = _infer_device_type(inp)
            self.assertEqual(dev_type, _device_type)
        inp = {
            "foo": torch.rand(10, device=f"{dev_type}:0"),
            "bar": [torch.rand(10, device="meta")],
        }
        with warnings.catch_warnings(record=True) as w:
            _device_type = _infer_device_type(inp)
            self.assertEqual(dev_type, _device_type)
        self.assertEqual(len(w), 1)
        warning_msg = str(w[-1].message)
        self.assertTrue(
            "Tensor arguments, excluding CPU tensors, are detected on at least two types of devices"
            in warning_msg
        )
        self.assertTrue(f"Device types: ['{dev_type}', 'meta']" in warning_msg)
        self.assertTrue(f"first device type: {dev_type}" in warning_msg)

    @onlyAccelerator
    def test_checkpoint_preserves_device_context(self, device):
        """Test that checkpoint preserves torch.device() context during recomputation."""
        recomputed_devices = []
        dev_type = torch.device(device).type

        def fn_creates_tensor(x):
            intermediate = torch.empty(4)
            recomputed_devices.append(intermediate.device)
            return x * intermediate.sum()

        x = torch.randn(4, device=device, requires_grad=True)

        with torch.device(dev_type):
            y = checkpoint(fn_creates_tensor, x, use_reentrant=False)
            self.assertEqual(recomputed_devices[-1].type, dev_type)

            y.sum().backward()
            self.assertEqual(len(recomputed_devices), 2)
            self.assertEqual(recomputed_devices[-1].type, dev_type)


instantiate_device_type_tests(
    TestCheckpointDeviceType, globals(), except_for=["cpu"], allow_xpu=True
)


class TestDataLoaderUtils(TestCase):
    MAX_TIMEOUT_IN_SECOND = 300

    @unittest.skipIf(TEST_WITH_ASAN, "https://github.com/pytorch/pytorch/issues/84937")
    def test_random_seed(self):
        def run():
            dataloader = torch.utils.data.DataLoader(
                RandomDatasetMock(),
                batch_size=2,
                num_workers=4,
                shuffle=True,
                timeout=self.MAX_TIMEOUT_IN_SECOND,
            )
            return next(iter(dataloader))

        torch.manual_seed(2018)
        x1 = run()
        torch.manual_seed(2018)
        x2 = run()
        self.assertEqual(x1, x2)

    def test_single_keep(self):
        # torch.rand(5, 3, 3, 2) is a Tensor here; technically not a valid input because
        # not a Dataset subclass, but needs to stay working so add ignore's
        # for type checking with mypy
        dataloader: DataLoader = DataLoader(
            torch.rand(5, 3, 3, 2),  # type: ignore[arg-type]
            batch_size=3,
            num_workers=0,
            drop_last=False,
        )
        dataiter = iter(dataloader)
        self.assertEqual(len(list(dataiter)), 2)

    def test_single_drop(self):
        dataloader: DataLoader = DataLoader(
            torch.rand(5, 3, 3, 2),  # type: ignore[arg-type]
            batch_size=3,
            num_workers=0,
            drop_last=True,
        )
        dataiter = iter(dataloader)
        self.assertEqual(len(list(dataiter)), 1)

    @unittest.skip(
        "FIXME: Intermittent GPU out-of-memory error on Windows and time-out under ASAN"
    )
    def test_multi_keep(self):
        dataloader: DataLoader = DataLoader(
            torch.rand(5, 3, 3, 2),  # type: ignore[arg-type]
            batch_size=3,
            num_workers=2,
            drop_last=False,
            timeout=self.MAX_TIMEOUT_IN_SECOND,
        )
        dataiter = iter(dataloader)
        self.assertEqual(len(list(dataiter)), 2)

    def test_multi_drop(self):
        dataloader: DataLoader = DataLoader(
            torch.rand(5, 3, 3, 2),  # type: ignore[arg-type]
            batch_size=3,
            num_workers=2,
            drop_last=True,
            timeout=self.MAX_TIMEOUT_IN_SECOND,
        )
        dataiter = iter(dataloader)
        self.assertEqual(len(list(dataiter)), 1)


test_dir = os.path.abspath(os.path.dirname(str(__file__)))


from torch.utils.collect_env import (
    _decode_output,
    get_intel_gpu_driver_version,
    get_intel_gpu_onboard,
    get_pretty_env_info,
    get_windows_version,
    run,
)


class TestCollectEnv(TestCase):
    @unittest.skipIf(IS_FBCODE, "runs pip which is not available internally")
    def test_smoke(self):
        info_output = get_pretty_env_info()
        self.assertTrue(info_output.count("\n") >= 17)
        self.assertIn("ROCm SDK used to build PyTorch:", info_output)
        self.assertIn("HIP used to build PyTorch:", info_output)
        self.assertNotIn("ROCM used to build PyTorch:", info_output)

    def test_decode_output_prefers_platform_encoding(self):
        # These GBK bytes are also valid UTF-8, so trying UTF-8 first would
        # silently mis-decode output that the platform encoding decodes correctly.
        raw = "专业".encode("gbk")
        self.assertNotEqual(raw.decode("utf-8"), "专业")
        self.assertEqual(_decode_output(raw, "cp936"), "专业")

    def test_decode_output_replaces_undecodable_bytes(self):
        self.assertEqual(_decode_output(b"\x81\xff name", "cp936"), "�� name")

    def test_get_windows_version_when_powershell_fails(self):
        run_lambda = mock.Mock(return_value=(1, "", "PowerShell failed"))
        self.assertIsNone(get_windows_version(run_lambda))

    def test_get_windows_version_when_powershell_output_is_empty(self):
        run_lambda = mock.Mock(return_value=(0, "", ""))
        self.assertIsNone(get_windows_version(run_lambda))

    def test_get_intel_gpu_driver_version_when_powershell_fails(self):
        run_lambda = mock.Mock(return_value=(1, "", "PowerShell failed"))
        with mock.patch("torch.utils.collect_env.get_platform", return_value="win32"):
            self.assertEqual(get_intel_gpu_driver_version(run_lambda), "")

    # Issue 203948: powershell.exe can write UTF-8 while the OEM code page is a
    # multi-byte one, which used to raise UnicodeDecodeError.
    def test_run_falls_back_to_utf8(self):
        caption = "Microsoft Windows 11 专业版"
        with self.assertRaises(UnicodeDecodeError):
            caption.encode().decode("cp936")
        proc = mock.Mock(returncode=0)
        proc.communicate.return_value = (caption.encode(), b"")
        with (
            mock.patch("torch.utils.collect_env.subprocess.Popen", return_value=proc),
            mock.patch("torch.utils.collect_env.get_platform", return_value="linux"),
            mock.patch("locale.getpreferredencoding", return_value="cp936"),
        ):
            self.assertEqual(run("cmd"), (0, caption, ""))

    def _run_intel_gpu_onboard(self, discovery):
        run_lambda = unittest.mock.Mock(return_value=(0, json.dumps(discovery), ""))
        with unittest.mock.patch(
            "torch.utils.collect_env.get_platform", return_value="linux"
        ):
            return get_intel_gpu_onboard(run_lambda)

    def test_intel_gpu_onboard_without_device_name(self):
        # xpu-smi 2.x lists GPUs hidden by ZE_AFFINITY_MASK without a
        # device_name, describing them by device_state only (e.g.
        # "survivability mode"); get_intel_gpu_onboard must report such
        # entries by their state instead of raising KeyError. run_lambda is
        # mocked, so no real XPU device is needed.
        discovery = {
            "device_list": [
                {"device_id": 0, "device_name": "Intel(R) Arc(TM) Pro B60 Graphics"},
                {"device_id": 1, "device_state": "survivability mode"},
                {"device_id": 2},
            ]
        }
        onboard = self._run_intel_gpu_onboard(discovery)
        self.assertEqual(
            onboard,
            "* [0] Intel(R) Arc(TM) Pro B60 Graphics\n"
            "* [1] survivability mode\n"
            "* [2] N/A",
        )

    def test_intel_gpu_onboard_empty_device_list(self):
        # An empty or missing device_list must fall back to "N/A" instead of
        # producing an empty section or raising.
        self.assertEqual(self._run_intel_gpu_onboard({"device_list": []}), "N/A")
        self.assertEqual(self._run_intel_gpu_onboard({}), "N/A")


class TestHipify(TestCase):
    def test_import_hipify(self):
        from torch.utils.hipify import hipify_python  # noqa: F401

    @unittest.skipIf(IS_WINDOWS, "Creating symlinks may require privileges on Windows")
    def test_canonicalize_hip_source(self):
        # `_canonicalize_hip_source` must leave a source that already lives under
        # the build dir untouched (return its abspath), so a source symlinked
        # *into* the build dir keeps its generated .hip under the build dir. A
        # source outside the build dir must be realpath-resolved so the Windows
        # `subst` drive / symlinked-path spelling matches the form hipify records.
        from torch.utils.cpp_extension import _canonicalize_hip_source

        with tempfile.TemporaryDirectory() as tmp:
            tmp_real = os.path.realpath(tmp)
            build_dir = os.path.join(tmp_real, "build")
            real_dir = os.path.join(tmp_real, "real")
            os.makedirs(build_dir)
            os.makedirs(real_dir)

            # Source that resolves under the build dir (via a symlink into it) is
            # returned as its in-build-dir abspath, not the symlink target.
            real_source = os.path.join(real_dir, "kernel.cu")
            with open(real_source, "w"):
                pass
            linked_source = os.path.join(build_dir, "kernel.cu")
            os.symlink(real_source, linked_source)
            self.assertEqual(
                _canonicalize_hip_source(linked_source, build_dir),
                os.path.abspath(linked_source),
            )

            # Source outside the build dir reached via a symlinked directory is
            # realpath-resolved to its true location on Windows only; POSIX keeps
            # the abspath so includes still resolve next to the symlink.
            link_dir = os.path.join(tmp_real, "link")
            os.symlink(real_dir, link_dir)
            outside_source = os.path.join(link_dir, "kernel.cu")
            with unittest.mock.patch("torch.utils.cpp_extension.IS_WINDOWS", True):
                self.assertEqual(
                    _canonicalize_hip_source(outside_source, build_dir),
                    real_source,
                )
            with unittest.mock.patch("torch.utils.cpp_extension.IS_WINDOWS", False):
                self.assertEqual(
                    _canonicalize_hip_source(outside_source, build_dir),
                    os.path.abspath(outside_source),
                )

    def test_hipify_processes_relative_extra_files(self):
        # A relative `extra_files` entry must still be hipified. Previously the
        # normalization loop rebound a local variable but the preprocessing loop
        # iterated the raw (relative) `extra_files`, so the relative spelling
        # never matched the normalized `all_files` set and the source was
        # silently skipped (never hipified).
        from torch.utils.hipify import hipify_python

        with tempfile.TemporaryDirectory() as tmp:
            build_dir = os.path.realpath(tmp)
            source_name = "kernel.cu"
            with open(os.path.join(build_dir, source_name), "w") as f:
                f.write(
                    "#include <cuda_runtime.h>\n"
                    "__global__ void my_kernel() {}\n"
                    "void launch() { cudaDeviceSynchronize(); }\n"
                )

            result = hipify_python.hipify(
                project_directory=build_dir,
                output_directory=build_dir,
                includes=[os.path.join(build_dir, "*")],
                extra_files=[source_name],  # relative entry
                hipify_extra_files_only=True,
                is_pytorch_extension=True,
            )

            key = os.path.abspath(os.path.join(build_dir, source_name))
            self.assertIn(key, result)
            self.assertIsNotNone(
                result[key].hipified_path,
                "relative extra_files source was silently skipped by hipify",
            )
            self.assertTrue(result[key].hipified_path.endswith(".hip"))

    def test_hipify_keeps_std_math_functions(self):
        # hipify used to rewrite std::exp( and friends to the global namespace, a
        # workaround for the hcc compiler. hip-clang resolves std:: math in device
        # code, and the rewrite also hit host code and string literals.
        from torch.utils.hipify import hipify_python

        with tempfile.TemporaryDirectory() as tmp:
            build_dir = os.path.realpath(tmp)
            source_name = "kernel.cu"
            with open(os.path.join(build_dir, source_name), "w") as f:
                f.write(
                    "#include <cuda_runtime.h>\n"
                    "__global__ void k(float* x) { x[0] = std::exp(x[0]) + std::pow(x[1], 2); }\n"
                    "void launch() { cudaDeviceSynchronize(); }\n"
                )

            result = hipify_python.hipify(
                project_directory=build_dir,
                output_directory=build_dir,
                includes=[os.path.join(build_dir, "*")],
                extra_files=[source_name],
                hipify_extra_files_only=True,
                is_pytorch_extension=True,
            )

            key = os.path.abspath(os.path.join(build_dir, source_name))
            with open(result[key].hipified_path) as f:
                hipified = f.read()
            self.assertIn("std::exp(x[0]) + std::pow(x[1], 2)", hipified)
            self.assertIn("hipDeviceSynchronize", hipified)

    def test_hipify_extension_sources(self):
        from torch.utils.hipify import hipify_python

        with (
            tempfile.TemporaryDirectory() as src_dir,
            tempfile.TemporaryDirectory() as build_dir,
        ):
            include_dir = os.path.join(src_dir, "includes")
            os.makedirs(include_dir)
            with open(os.path.join(include_dir, "helper.cuh"), "w") as f:
                f.write("#include <cuda_runtime.h>\n")
            source = os.path.join(src_dir, "kernel.cu")
            with open(source, "w") as f:
                f.write('#include <ATen/cuda/CUDAContext.h>\n#include "helper.cuh"\n')

            # Mirrors the hipify call in torch.utils.cpp_extension._jit_compile.
            result = hipify_python.hipify(
                project_directory=build_dir,
                output_directory=build_dir,
                header_include_dirs=[include_dir],
                extra_files=[os.path.abspath(source)],
                show_detailed=False,
                show_progress=False,
                is_pytorch_extension=True,
            )

            hipified = result[os.path.abspath(source)].hipified_path
            self.assertEqual(hipified, os.path.join(src_dir, "kernel.hip"))
            with open(hipified) as f:
                out = f.read()
            self.assertIn("ATen/hip/HIPContext.h", out)
            self.assertIn('#include "helper_hip.cuh"', out)
            self.assertTrue(os.path.exists(os.path.join(include_dir, "helper_hip.cuh")))

    def test_hipify_rel_path_without_common_root(self):
        from torch.utils.hipify import hipify_python

        # Windows raises ValueError from relpath for paths on different drives.
        path = os.path.abspath(os.path.join("cuda", "kernel.cu"))
        with mock.patch.object(
            hipify_python.os.path, "relpath", side_effect=ValueError
        ):
            base, rel = hipify_python._rel_path_for_hipify(path, "unused")
        self.assertFalse(os.path.isabs(rel))
        self.assertNotIn("\\", rel)
        self.assertEqual(os.path.normpath(os.path.join(base, rel)), path)


class TestHipifyTrie(TestCase):
    def setUp(self):
        super().setUp()
        from torch.utils.hipify import hipify_python

        self.trie = hipify_python.Trie()

    def test_add_and_search_trie(self):
        self.trie.add("banana")
        self.assertTrue(self.trie.search("banana"))
        self.assertFalse(self.trie.search("ban"))
        self.assertFalse(self.trie.search("dog"))

    def test_add_multiple_and_search_trie(self):
        words_to_add = ["banana", "apple", "orange"]
        for word in words_to_add:
            self.trie.add(word)

        for word in words_to_add:
            self.assertTrue(self.trie.search(word))

        for word in ["ban", "dog", "okay", "app"]:
            self.assertFalse(self.trie.search(word))

    def test_quote_escape(self):
        orig_chars = ["*", "[", ".", "+", "a", "z", "-"]
        quoted_strs = ["\\*", "\\[", "\\.", "\\+", "a", "z", "\\-"]
        for i in range(len(orig_chars)):
            self.assertEqual(self.trie.quote(orig_chars[i]), quoted_strs[i])

    def test_export_trie_to_regex(self):
        words_to_add = [
            "__CUDACC__",
            "CUDA_ERROR_CONTEXT_ALREADY_CURRENT",
            "CUDA_ERROR_ARRAY_IS_MAPPED",
            "CUDA_ERROR_NOT_MAPPED",
            "CUDA_ERROR_INVALID_SOURCE",
        ]
        for word in words_to_add:
            self.trie.add(word)
        regex = self.trie.export_to_regex()
        expected_regex = r"(?:CUDA_ERROR_(?:ARRAY_IS_MAPPED|CONTEXT_ALREADY_CURRENT|INVALID_SOURCE|NOT_MAPPED)|__CUDACC__)"
        self.assertEqual(regex, expected_regex)

    def test_prefix_words_export_trie_to_regex(self):
        # test case where some nodes have both children and are also leaf nodes.
        words_to_add = ["apple", "app", "ban", "banana"]
        for word in words_to_add:
            self.trie.add(word)
        regex = self.trie.export_to_regex()
        expected_regex = r"(?:app(?:le)?|ban(?:ana)?)"
        self.assertEqual(regex, expected_regex)

    def test_single_export_trie_to_regex(self):
        words_to_add = ["cudaErrorInvalidMemcpyDirection"]
        for word in words_to_add:
            self.trie.add(word)
        regex = self.trie.export_to_regex()
        expected_regex = "cudaErrorInvalidMemcpyDirection"
        self.assertEqual(regex, expected_regex)

    def test_char_export_trie_to_regex(self):
        self.trie.add("a")
        self.assertEqual(self.trie.export_to_regex(), "a")
        self.trie.add("b")
        self.assertEqual(self.trie.export_to_regex(), "[ab]")

    def test_special_char_export_trie_to_regex(self):
        self.trie.add(r"c*")
        self.assertEqual(self.trie.export_to_regex(), r"c\*")


class TestAssert(TestCase):
    def test_assert_true(self):
        # verify assertions work as expected
        # bool argument
        torch._assert(True, "foo")
        with self.assertRaisesRegex(AssertionError, "bar"):
            torch._assert(False, "bar")
        # tensor argument
        torch._assert(torch.tensor([True], dtype=torch.bool), "foo")
        with self.assertRaisesRegex(AssertionError, "bar"):
            torch._assert(torch.tensor([False], dtype=torch.bool), "bar")


@unittest.skipIf(IS_SANDCASTLE, "cpp_extension is OSS only")
class TestStandaloneCPPJIT(TestCase):
    def test_load_standalone(self):
        build_dir = tempfile.mkdtemp()
        try:
            src_path = os.path.join(build_dir, "main.cpp")
            src = textwrap.dedent(
                """\
                #include <iostream>
                #include <torch/torch.h>
                int main() {
                    auto x = torch::eye(3);
                    std::cout << x << std::endl;
                }
            """
            )
            with open(src_path, "w") as f:
                f.write(src)

            exec_path = torch.utils.cpp_extension.load(
                "standalone_load_test",
                src_path,
                build_directory=build_dir,
                is_python_module=False,
                is_standalone=True,
            )

            ext = ".exe" if IS_WINDOWS else ""
            self.assertEqual(
                exec_path, os.path.join(build_dir, f"standalone_load_test{ext}")
            )

            for shell in [True, False]:
                # GPU init setenv()s ROCPROFILER_REGISTER_LIBRARY. os.environ
                # never sees it, but this binary inherits it and aborts before
                # main(). Rebuilding from os.environ drops it.
                env = os.environ.copy()
                env.pop("ROCPROFILER_REGISTER_LIBRARY", None)
                r = subprocess.run(
                    [exec_path],
                    shell=shell,
                    stdout=subprocess.PIPE,
                    env=env,
                )
                self.assertEqual(r.returncode, 0)
                self.assertEqual(
                    # Windows prints "\r\n" for newlines.
                    textwrap.dedent(r.stdout.decode("utf-8")).replace("\r\n", "\n"),
                    textwrap.dedent(
                        """\
                     1  0  0
                     0  1  0
                     0  0  1
                    [ CPUFloatType{3,3} ]
                    """
                    ),
                )

        finally:
            shutil.rmtree(build_dir)


class TestRenderUtils(TestCase):
    def test_basic(self):
        self.assertExpectedInline(
            torch._utils.render_call(torch.sum, [torch.randn(100)], {"dim": 0}),
            """torch.sum(tensor([...], size=(100,)), dim=0)""",
        )
        self.assertExpectedInline(
            torch._utils.render_call(torch.sum, [torch.randn(100, 100)], {"dim": 0}),
            """torch.sum(tensor([...], size=(100, 100)), dim=0)""",
        )


class TestDeviceUtils(TestCase):
    def test_basic(self):
        with torch.device("meta") as dev:
            x = torch.empty(3, 3)
        self.assertEqual(x.device.type, "meta")
        self.assertEqual(dev, torch.device("meta"))

    def test_decorator(self):
        @set_device("meta")
        def f():
            return torch.empty(3, 3)

        self.assertEqual(f().device.type, "meta")

    def test_decorator_generator(self):
        @set_device("meta")
        def f():
            yield torch.empty(3, 3)
            yield torch.empty(3, 3)

        r1, r2 = list(f())
        self.assertEqual(r1.device.type, "meta")
        self.assertEqual(r2.device.type, "meta")

    def test_nn_module(self):
        with torch.device("meta"):
            m = nn.Linear(40, 50)
        self.assertEqual(m.weight.device.type, "meta")

    def test_set_default_device(self):
        try:
            torch.set_default_device("meta")
            r = torch.empty(2, 2)
        finally:
            torch.set_default_device(None)

        self.assertEqual(r.device.type, "meta")

    def test_get_default_device(self):
        torch.set_default_device("meta")
        self.assertEqual(torch.get_default_device().type, "meta")
        torch.set_default_device(None)

    @onlyAccelerator
    @deviceCountAtLeast(2)
    def test_get_default_device_more(self, devices):
        dev_type = torch.device(devices[0]).type
        try:
            torch.set_default_device(dev_type)
            self.assertEqual(torch.get_default_device(), torch.tensor([]).device)
            torch.set_default_device(None)

            torch.set_default_device(dev_type)
            torch.get_device_module(dev_type).set_device(f"{dev_type}:1")
            self.assertEqual(torch.get_default_device(), torch.tensor([]).device)
            torch.accelerator.set_device_index(1)
            self.assertEqual(torch.get_default_device(), torch.tensor([]).device)
            torch.set_default_device(None)

            torch.set_default_device(f"{dev_type}:1")
            self.assertEqual(torch.get_default_device(), torch.tensor([]).device)
            torch.set_default_device(None)

            torch.set_default_device(f"{dev_type}:1")
            with torch.device(f"{dev_type}:0"):
                self.assertEqual(
                    torch.get_default_device(), torch.device(f"{dev_type}", 0)
                )

            torch.set_default_device("cpu")
            self.assertEqual(torch.get_default_device(), torch.device("cpu"))
            with torch.device(f"{dev_type}:0"):
                self.assertEqual(
                    torch.get_default_device(), torch.device(f"{dev_type}", 0)
                )

            self.assertEqual(torch.get_default_device(), torch.device("cpu"))
        finally:
            torch.set_default_device(None)

    @onlyCPU
    @ops(op_db)
    def test_device_mode_ops(self, device, dtype, op):
        func = op.get_op()
        samples = op.sample_inputs(device, dtype, requires_grad=False)
        for sample in samples:
            # Only test samples which don't have Tensor inputs.  However,
            # we don't test the factory property on OpInfo as it is very,
            # very incomplete
            if tree_any(
                lambda x: isinstance(x, torch.Tensor),
                (sample.input, sample.args, sample.kwargs),
            ):
                continue
            # Many OpInfos will explicitly pass in a device.  DeviceContext
            # will respect device if it is explicitly specified.  To test
            # DeviceContext, we have to remove the device kwarg in this case.
            # NB: Can't pass None to sample_inputs, the function can't
            # handle it.
            kwargs = sample.kwargs.copy()
            kwargs.pop("device", None)
            with torch.device("meta"):
                r = func(sample.input, *sample.args, **kwargs)

            def is_meta_device(x: torch.Tensor) -> bool:
                return x.device.type == "meta"

            self.assertTrue(tree_all_only(torch.Tensor, is_meta_device, r))


instantiate_device_type_tests(TestDeviceUtils, globals(), allow_xpu=True)


class TestTorchPathResolution(TestCase):
    @unittest.skipIf(IS_FBCODE, "fbcode lays torch out differently")
    def test_torch_parent_follows_the_extension_module(self):
        spec = importlib.util.find_spec("torch._C")
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.origin)
        expected = os.path.dirname(os.path.dirname(spec.origin))
        self.assertEqual(torch._utils_internal.torch_parent, expected)

    @unittest.skipIf(IS_FBCODE, "fbcode lays torch out differently")
    def test_installed_torch_dir_prefers_the_editable_loader_paths(self):
        installed_torch_dir = torch._utils_internal._installed_torch_dir
        spec = importlib.util.find_spec("torch._C")
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.origin)
        spec_dir = os.path.dirname(spec.origin)
        with tempfile.TemporaryDirectory() as root:
            checkout = os.path.join(root, "src", "torch")
            installed = os.path.join(root, "site-packages", "torch")
            # A checkout has a tracked torch/lib too, so lib/ alone cannot
            # tell the trees apart; the checkout is excluded by identity.
            os.makedirs(os.path.join(checkout, "lib"))
            os.makedirs(os.path.join(installed, "lib"))
            loader = types.SimpleNamespace(paths=[checkout, installed])
            with mock.patch.object(torch, "__loader__", loader):
                self.assertEqual(installed_torch_dir(checkout), installed)
            if not IS_WINDOWS:
                os.symlink(os.path.join(root, "src"), os.path.join(root, "alias"))
                aliased = os.path.join(root, "alias", "torch")
                loader = types.SimpleNamespace(paths=[aliased, installed])
                with mock.patch.object(torch, "__loader__", loader):
                    self.assertEqual(installed_torch_dir(checkout), installed)
            # Only an entry holding lib/ is an install tree; otherwise the
            # extension module's spec decides, as it does without any paths.
            loader = types.SimpleNamespace(paths=[checkout, os.path.join(root, "x")])
            with mock.patch.object(torch, "__loader__", loader):
                self.assertEqual(installed_torch_dir(checkout), spec_dir)
            with mock.patch.object(torch, "__loader__", types.SimpleNamespace()):
                self.assertEqual(installed_torch_dir(checkout), spec_dir)
            # A raising finder must not take `import torch` down with it.
            err = mock.patch("importlib.util.find_spec", side_effect=ImportError)
            with mock.patch.object(torch, "__loader__", types.SimpleNamespace()), err:
                self.assertIsNone(installed_torch_dir(checkout))

    def test_stale_checkout_artifacts(self):
        with tempfile.TemporaryDirectory() as root:
            checkout = os.path.join(root, "torch")
            for d in ("csrc", "lib/libshm", "bin", "include"):
                os.makedirs(os.path.join(checkout, d))
            os.makedirs(os.path.join(root, "torch.egg-info"))
            ext = "_C.cpython-310-x86_64-linux-gnu.so"
            deps = os.path.join("lib", "libtorch_global_deps.so")
            c10 = os.path.join("lib", "libc10.so.1")
            for f in (ext, deps, c10):
                open(os.path.join(checkout, f), "w").close()
            found = torch._utils_internal._stale_checkout_artifacts(checkout)
            names = [ext, "bin", "include", c10, deps]
            expected = [os.path.join(checkout, f) for f in names]
            self.assertEqual(found, expected + [os.path.join(root, "torch.egg-info")])
            clean = os.path.join(root, "clean", "torch")
            os.makedirs(os.path.join(clean, "lib", "libshm"))
            self.assertEqual(torch._utils_internal._stale_checkout_artifacts(clean), [])

    @unittest.skipIf(IS_WINDOWS, "_load_global_deps is a no-op on Windows")
    def test_load_global_deps_reports_missing_library(self):
        real_exists = os.path.exists

        def exists(path):
            return "libtorch_global_deps" not in path and real_exists(path)

        with unittest.mock.patch("os.path.exists", side_effect=exists):
            with self.assertRaisesRegex(OSError, "libtorch_global_deps"):
                torch._load_global_deps()


class TestCppExtensionUtils(TestCase):
    @unittest.skipIf(IS_FBCODE, "CMake package files are not shipped in fbcode")
    def test_cmake_prefix_path(self):
        # TorchConfig.cmake ships only with libtorch; a BUILD_LIBTORCHLESS build
        # (no CI job runs one) has no share/cmake and would fail here.
        prefix = torch.utils.cmake_prefix_path
        config = os.path.join(prefix, "Torch", "TorchConfig.cmake")
        self.assertTrue(os.path.isfile(config), f"{config} does not exist")

    def test_cmake_prefix_path_falls_back_when_get_file_path_raises(self):
        # Build systems that do not ship the CMake package files have a
        # get_file_path that raises for them, with an exception type of their
        # choosing; torch.utils must still import.
        expected = os.path.join(os.path.dirname(torch.__file__), "share", "cmake")
        for exc in (OSError("not shipped"), ValueError("not packaged")):
            with self.subTest(exc=type(exc).__name__):
                with mock.patch.object(torch.utils, "_get_file_path", side_effect=exc):
                    self.assertEqual(torch.utils._resolve_cmake_prefix_path(), expected)

    def test_cpp_compiler_is_ok(self):
        self.assertTrue(torch.utils.cpp_extension.check_compiler_ok_for_platform("c++"))

    def test_cc_compiler_is_ok(self):
        self.assertTrue(torch.utils.cpp_extension.check_compiler_ok_for_platform("cc"))

    @staticmethod
    def _fake_version_module(**attrs):
        module = types.ModuleType("fake_torch_version")
        for name, value in attrs.items():
            setattr(module, name, value)
        return module

    def test_derive_rocm_version_prefers_rocm(self):
        version = self._fake_version_module(hip="7.0.51831", rocm="6.4.2")
        derived = torch.utils.cpp_extension._derive_rocm_version(version)
        self.assertEqual(derived, (6, 4))

    def test_derive_rocm_version_falls_back_when_attribute_absent(self):
        version = self._fake_version_module(hip="7.0.51831")
        with self.assertLogs("torch.utils.cpp_extension", level="WARNING") as logs:
            derived = torch.utils.cpp_extension._derive_rocm_version(version)
        self.assertEqual(derived, (7, 0))
        self.assertIn("torch.version.rocm", logs.output[0])

    def test_derive_rocm_version_falls_back_when_rocm_is_none(self):
        version = self._fake_version_module(hip="7.0.51831", rocm=None)
        with self.assertLogs("torch.utils.cpp_extension", level="WARNING"):
            derived = torch.utils.cpp_extension._derive_rocm_version(version)
        self.assertEqual(derived, (7, 0))

    def test_derive_rocm_version_is_none_off_rocm(self):
        version = self._fake_version_module(hip=None, rocm=None)
        self.assertIsNone(torch.utils.cpp_extension._derive_rocm_version(version))


def _load_verify_dynamo():
    path = Path(__file__).resolve().parents[1] / "tools" / "dynamo" / "verify_dynamo.py"
    spec = importlib.util.spec_from_file_location("verify_dynamo_under_test", path)
    loader = spec.loader if spec is not None else None
    if spec is None or loader is None:
        raise AssertionError(f"Could not load verify_dynamo from {path}")
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


class TestVerifyDynamoRocm(TestCase):
    def setUp(self):
        super().setUp()
        self.verify_dynamo = _load_verify_dynamo()

    def _write_rocm_version_h(self, tmpdir, major, minor, patch):
        header = Path(tmpdir) / "include" / "rocm-core" / "rocm_version.h"
        header.parent.mkdir(parents=True)
        header.write_text(
            f"#define ROCM_VERSION_MAJOR {major}\n"
            f"#define ROCM_VERSION_MINOR {minor}\n"
            f"#define ROCM_VERSION_PATCH {patch}\n"
        )

    def test_parse_version_truncates_to_major_minor(self):
        parsed = self.verify_dynamo._parse_version("7.14.1-githash", components=2)
        self.assertEqual(str(parsed), "7.14")

    def test_reads_full_rocm_sdk_version(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            self._write_rocm_version_h(tmpdir, 10, 1, 2)
            with mock.patch.object(
                self.verify_dynamo, "_find_rocm_home", return_value=tmpdir
            ):
                self.assertEqual(
                    str(self.verify_dynamo.get_rocm_sdk_version()), "10.1.2"
                )

    def test_missing_rocm_sdk_header_falls_back(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with mock.patch.object(
                self.verify_dynamo, "_find_rocm_home", return_value=tmpdir
            ):
                self.assertIsNone(self.verify_dynamo.get_rocm_sdk_version())

    def test_malformed_rocm_sdk_header_falls_back(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            header = Path(tmpdir) / "include" / "rocm-core" / "rocm_version.h"
            header.parent.mkdir(parents=True)
            header.write_text("#define ROCM_VERSION_MAJOR 7\n")
            with mock.patch.object(
                self.verify_dynamo, "_find_rocm_home", return_value=tmpdir
            ):
                self.assertIsNone(self.verify_dynamo.get_rocm_sdk_version())

    def test_check_rocm_sdk_ignores_patch_mismatch(self):
        from torch.torch_version import TorchVersion

        with (
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.version, "hip", "7.14.26306"),
            mock.patch.object(torch.version, "rocm", "7.14.0"),
            mock.patch.object(
                self.verify_dynamo,
                "get_rocm_sdk_version",
                return_value=TorchVersion("7.14.1"),
            ),
            warnings.catch_warnings(record=True) as caught,
        ):
            warnings.simplefilter("always")
            result = self.verify_dynamo.check_rocm()
        self.assertEqual(str(result), "7.14")
        self.assertFalse(any("mismatch" in str(w.message) for w in caught))

    def test_check_rocm_sdk_warns_on_minor_mismatch(self):
        from torch.torch_version import TorchVersion

        with (
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.version, "hip", "7.15.26306"),
            mock.patch.object(torch.version, "rocm", "7.14.0"),
            mock.patch.object(
                self.verify_dynamo,
                "get_rocm_sdk_version",
                return_value=TorchVersion("7.15.0"),
            ),
            warnings.catch_warnings(record=True) as caught,
        ):
            warnings.simplefilter("always")
            self.verify_dynamo.check_rocm()
        self.assertTrue(any("mismatch" in str(w.message) for w in caught))

    def test_check_rocm_falls_back_to_hip_for_old_wheel(self):
        from torch.torch_version import TorchVersion

        with (
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.version, "hip", "7.15.26306"),
            mock.patch.object(torch.version, "rocm", None),
            mock.patch.object(
                self.verify_dynamo, "get_rocm_sdk_version", return_value=None
            ),
            mock.patch.object(
                self.verify_dynamo,
                "get_hip_version",
                return_value=TorchVersion("7.15"),
            ),
            warnings.catch_warnings(record=True) as caught,
        ):
            warnings.simplefilter("always")
            result = self.verify_dynamo.check_rocm()
        self.assertEqual(str(result), "7.15")
        self.assertFalse(any("mismatch" in str(w.message) for w in caught))


class TestTraceback(TestCase):
    def test_symbolize_mode(self):
        script = "import torch; print(torch._C._get_symbolize_mode())"
        for disable_addr2line, expected in [
            (None, "fast"),
            ("0", "addr2line"),
            ("1", "dladdr"),
        ]:
            with self.subTest(disable_addr2line=disable_addr2line):
                env = os.environ.copy()
                env.pop("TORCH_SYMBOLIZE_MODE", None)
                if disable_addr2line is None:
                    env.pop("TORCH_DISABLE_ADDR2LINE", None)
                else:
                    env["TORCH_DISABLE_ADDR2LINE"] = disable_addr2line
                result = subprocess.run(
                    [sys.executable, "-c", script],
                    capture_output=True,
                    text=True,
                    env=env,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.strip(), expected)

    @staticmethod
    @torch._dynamo.disable
    def _context_decorator_traceback_frame_names():
        @torch.no_grad()
        def decorated():
            raise RuntimeError("test")

        try:
            decorated()
        except RuntimeError as e:
            return [frame.name for frame in traceback.extract_tb(e.__traceback__)]
        else:
            raise AssertionError("Expected RuntimeError")

    def test_context_decorator_traceback_frame_name(self):
        frame_names = self._context_decorator_traceback_frame_names()
        self.assertIn("no_grad", frame_names)
        self.assertNotIn("decorate_context", frame_names)

    @staticmethod
    @torch._dynamo.disable
    def _context_decorator_generator_traceback_frame_names():
        @torch.no_grad()
        def decorated_generator():
            yield None
            raise RuntimeError("test")

        gen = decorated_generator()
        next(gen)
        try:
            next(gen)
        except RuntimeError as e:
            return [frame.name for frame in traceback.extract_tb(e.__traceback__)]
        else:
            raise AssertionError("Expected RuntimeError")

    def test_context_decorator_generator_traceback_frame_name(self):
        frame_names = self._context_decorator_generator_traceback_frame_names()
        self.assertIn("no_grad", frame_names)
        self.assertNotIn("generator_context", frame_names)

    def test_basic(self):
        source = """\
def f(x):
    def g(x):
        raise RuntimeError  # HEYA

    x = x * 3
    return g(x) + 1
"""

        out: dict[str, Any] = {}
        scope = {"__compile_source__": source}
        exec(source, scope, out)

        try:
            with report_compile_source_on_error():
                out["f"](1)
        except RuntimeError as e:
            self.assertIn("HEYA", "".join(traceback.format_tb(e.__traceback__)))

    def test_shorten_filename(self):
        root = os.path.dirname(torch.__file__)
        for _ in range(2):  # the second time is served from the cache
            for name in ("nn/functional.py", "_dynamo/guards.py"):
                self.assertEqual(shorten_filename(os.path.join(root, name)), name)
            self.assertEqual(shorten_filename("/a/b/c.py", base="/a/b"), "c.py")
            self.assertEqual(shorten_filename("/a/b/c.py", base="/a"), "b/c.py")
            # Relative and absolute paths have no common path.
            self.assertEqual(shorten_filename("<string>"), "<string>")

    def test_format_traceback_short(self):
        try:
            raise RuntimeError
        except RuntimeError as e:
            self.assertRegex(
                format_traceback_short(e.__traceback__),
                r".*test_utils.py:\d+ in test_format_traceback_short",
            )

    def test_captured_traceback(self):
        self.assertIn(
            "test_captured_traceback", "".join(CapturedTraceback.extract().format())
        )

    def test_captured_traceback_innermost_frame(self):
        tb = CapturedTraceback.extract()
        self.assertEqual(tb.innermost_frame(), tb.summary()[-1])
        tb.cleanup()
        self.assertIsNone(tb.innermost_frame())

    def test_captured_traceback_format_all(self):
        rs = CapturedTraceback.format_all(
            [CapturedTraceback.extract(), CapturedTraceback.extract()]
        )
        self.assertEqual(len(rs), 2)
        self.assertIn("test_captured_traceback_format_all", "".join(rs[0]))

    def test_captured_traceback_format_all_cached(self):
        tb = CapturedTraceback.extract()
        tb.format()  # cached
        rs = CapturedTraceback.format_all([tb, CapturedTraceback.extract()])
        self.assertEqual(len(rs), 2)
        self.assertIn("test_captured_traceback_format_all", "".join(rs[0]))


class TestTryImport(TestCase):
    def test_import_imported(self):
        self.assertIn("os", sys.modules)
        os_module = try_import("os")
        self.assertIs(os_module, os)

    def test_import_existing(self):
        self.assertNotIn("imaplib", sys.modules)
        imaplib_module = try_import("imaplib")
        self.assertIsNotNone(imaplib_module)
        self.assertFalse(hasattr(imaplib_module, "not_attribute"))
        self.assertTrue(hasattr(imaplib_module, "IMAP4"))

    def test_import_missing(self):
        missing_module = try_import("missing_module")
        self.assertIsNone(missing_module)


@instantiate_parametrized_tests
class TestLazyCallStack(TestCase):
    @parametrize("backend_name", ("cuda", "mtia", "xpu"))
    def test_stack_formatting_is_deferred(self, backend_name):
        backend = getattr(torch, backend_name)
        seed_module = sys.modules[backend.manual_seed_all.__module__]
        callback_error = RuntimeError("callback failed")
        filename = f"/nonexistent/{backend_name}_lazy_call_test.py"
        source = "def queue_seed(): manual_seed_all(42)\n"
        loader = mock.Mock()
        loader.get_source.return_value = source
        spec_loader = mock.PropertyMock(return_value=loader)
        device_count = mock.Mock(side_effect=callback_error, return_value=0)
        formatter = mock.Mock(wraps=_format_lazy_call_stack)

        class ModuleSpec:
            name = "lazy_call_test"
            loader = spec_loader

        namespace: dict[str, Any] = {
            "__name__": ModuleSpec.name,
            "__spec__": ModuleSpec(),
            "manual_seed_all": backend.manual_seed_all,
        }
        exec(compile(source, filename, "exec"), namespace)

        with (
            mock.patch.object(backend, "_initialized", False),
            mock.patch.object(backend, "_queued_calls", []),
            mock.patch.object(backend, "_lazy_seed_tracker", _LazySeedTracker()),
            mock.patch.object(backend, "_is_in_bad_fork", return_value=False),
            mock.patch.object(backend, "_is_compiled", return_value=True, create=True),
            mock.patch.object(backend, "is_fbcode", return_value=False, create=True),
            mock.patch.object(torch.cuda, "_cudart", object()),
            mock.patch.object(
                torch._C, "_cuda_getDeviceCount", return_value=0, create=True
            ),
            mock.patch.object(torch._C, f"_{backend_name}_init", create=True),
            mock.patch.object(seed_module, "device_count", device_count),
            mock.patch.object(backend, "_format_lazy_call_stack", formatter),
        ):
            namespace["queue_seed"]()
            spec_loader.assert_not_called()
            loader.get_source.assert_not_called()
            formatter.assert_not_called()

            with self.assertRaisesRegex(Exception, "callback failed") as context:
                backend.init()

            self.assertIs(context.exception.__cause__, callback_error)
            self.assertIn(
                f'  File "{filename}", line 1, in queue_seed\n',
                str(context.exception),
            )
            self.assertFalse(backend.is_initialized())
            device_count.side_effect = None
            backend.init()
            self.assertTrue(backend.is_initialized())

        loader.get_source.assert_not_called()
        formatter.assert_called_once()

    def test_loader_backed_stack_does_not_retain_loader(self):
        filename = "/nonexistent/zip_module.py"
        loader = mock.Mock()
        loader_ref = weakref.ref(loader)
        namespace: dict[str, Any] = {
            "__name__": "zip_module",
            "__loader__": loader,
            "capture": _get_lazy_call_stack,
        }
        exec(compile("stack = capture()", filename, "exec"), namespace)
        stack = namespace["stack"]
        del namespace, loader

        self.assertIsNone(loader_ref())
        self.assertEqual(stack[-1], (filename, 1, "<module>"))

    def test_stack_preserves_frame_order(self):
        def outer():
            return inner()

        def inner():
            return _get_lazy_call_stack()

        with mock.patch.object(sys, "tracebacklimit", 2, create=True):
            stack = outer()

        self.assertEqual([name for _, _, name in stack], ["outer", "inner"])

    def test_traceback_limit_stops_frame_summarization(self):
        code = types.SimpleNamespace(co_filename="inner.py", co_name="inner")
        frame = types.SimpleNamespace(f_code=code, f_lineno=7, f_back=object())
        fake_sys = types.SimpleNamespace(tracebacklimit=1, _getframe=lambda _: frame)

        with mock.patch.object(torch._utils, "sys", fake_sys):
            self.assertEqual(_get_lazy_call_stack(), [("inner.py", 7, "inner")])

    @parametrize("limit,use_subclass", ((-1, False), (0, False), (1, False), (1, True)))
    def test_traceback_limit_is_applied(self, limit, use_subclass):
        class TracebackLimit(int):
            def __gt__(self, other):
                raise AssertionError("traceback limit comparison ran a user hook")

            def __int__(self):
                raise AssertionError("traceback limit conversion ran a user hook")

        traceback_limit = TracebackLimit(limit) if use_subclass else limit
        with mock.patch.object(sys, "tracebacklimit", traceback_limit, create=True):
            lineno = sys._getframe().f_lineno + 1
            stack = _get_lazy_call_stack()
        if limit > 0:
            self.assertEqual(
                stack, [(__file__, lineno, "test_traceback_limit_is_applied")]
            )
        else:
            self.assertEqual(stack, [])

    def test_stack_normalizes_code_strings(self):
        class FrameString(str):
            __slots__ = ()

            def __str__(self):
                raise AssertionError("frame string conversion ran a user hook")

            def __format__(self, format_spec):
                raise AssertionError("frame string formatting ran a user hook")

        def capture():
            return _get_lazy_call_stack()

        code = capture.__code__.replace(
            co_filename=FrameString("frame.py"), co_name=FrameString("capture")
        )
        with mock.patch.object(sys, "tracebacklimit", 1, create=True):
            stack = types.FunctionType(code, globals())()

        filename, lineno, name = stack[0]
        self.assertEqual(
            _format_lazy_call_stack(stack),
            f'  File "frame.py", line {lineno}, in capture\n',
        )
        self.assertIs(type(filename), str)
        self.assertIs(type(name), str)


class TestUtilsInternal(TestCase):
    def test_max_clock_rate_uses_requested_device(self):
        properties = types.SimpleNamespace(clock_rate=1_980_000)
        torch._utils_internal.max_clock_rate.cache_clear()
        try:
            with (
                unittest.mock.patch.object(torch.version, "hip", None),
                unittest.mock.patch.object(
                    torch.cuda, "get_device_properties", return_value=properties
                ) as get_device_properties,
            ):
                self.assertEqual(torch._utils_internal.max_clock_rate(1), 1980)

            get_device_properties.assert_called_once_with(1)
        finally:
            torch._utils_internal.max_clock_rate.cache_clear()

    def test_max_clock_rate_uses_current_rocm_device(self):
        properties = types.SimpleNamespace(clock_rate=1_700_000)
        torch._utils_internal.max_clock_rate.cache_clear()
        try:
            with (
                unittest.mock.patch.object(torch.version, "hip", "6.0"),
                unittest.mock.patch.object(
                    torch.cuda, "current_device", return_value=1
                ) as current_device,
                unittest.mock.patch.object(
                    torch.cuda, "get_device_properties", return_value=properties
                ) as get_device_properties,
            ):
                self.assertEqual(torch._utils_internal.max_clock_rate(), 1700)

            current_device.assert_called_once_with()
            get_device_properties.assert_called_once_with(1)
        finally:
            torch._utils_internal.max_clock_rate.cache_clear()

    def test_max_clock_rate_falls_back_to_pynvml_when_nvidia_smi_missing(self):
        def nvsmi(_query):
            raise FileNotFoundError("nvidia-smi")

        triton = types.ModuleType("triton")
        triton_testing = types.ModuleType("triton.testing")
        cast(Any, triton_testing).nvsmi = nvsmi
        cast(Any, triton).testing = triton_testing

        pynvml = types.ModuleType("pynvml")
        cast(Any, pynvml).NVML_CLOCK_SM = 1
        calls = []

        def nvmlDeviceGetMaxClockInfo(handle, clock_type):
            calls.append(("max_clock", handle, clock_type))
            return 1980

        def nvmlShutdown():
            calls.append("shutdown")

        cast(Any, pynvml).nvmlDeviceGetMaxClockInfo = nvmlDeviceGetMaxClockInfo
        cast(Any, pynvml).nvmlShutdown = nvmlShutdown

        torch._utils_internal.max_clock_rate.cache_clear()
        try:
            with (
                unittest.mock.patch.dict(
                    sys.modules,
                    {
                        "triton": triton,
                        "triton.testing": triton_testing,
                        "pynvml": pynvml,
                    },
                ),
                unittest.mock.patch.object(torch.version, "hip", None),
                unittest.mock.patch.object(
                    torch.cuda, "_get_pynvml_handler", return_value="handle"
                ) as get_pynvml_handler,
            ):
                self.assertEqual(torch._utils_internal.max_clock_rate(), 1980)
                get_pynvml_handler.assert_called_once_with()
        finally:
            torch._utils_internal.max_clock_rate.cache_clear()

        self.assertEqual(
            calls,
            [("max_clock", "handle", 1), "shutdown"],
        )


@deprecated()
def _deprecated_api(x, y=15):
    return x + y


class TestDeprecate(TestCase):
    def test_deprecated(self):
        with self.assertWarnsRegex(Warning, "is DEPRECATED"):
            # pyrefly: ignore [unknown-name]
            deprecated_api(1, 2)  # noqa: F821
        with self.assertWarnsRegex(Warning, "is DEPRECATED"):
            # pyrefly: ignore [unknown-name]
            deprecated_api(1, y=2)  # noqa: F821
        _deprecated_api(1, 2)
        _deprecated_api(1, y=2)


class TestDeviceLazyInit(TestCase):
    @unittest.skipIf(IS_WINDOWS, "pthread_atfork not available on Windows")
    def test_fork_poison_on_lazy_init(self, device):
        torch.empty(1, device=device)

        def child(q):
            try:
                torch.empty(1, device=device)
            except Exception as e:
                q.put(e)

        ctx = multiprocessing.get_context("fork")
        q = ctx.Queue()
        p = ctx.Process(target=child, args=(q,))
        p.start()
        p.join()
        self.assertTrue(not q.empty())
        exc = q.get()
        pattern = (
            r"Cannot re-initialize .* in forked subprocess\. "
            r"To use .* with multiprocessing, you must use the 'spawn' start method"
        )
        self.assertIsInstance(exc, RuntimeError)
        self.assertRegex(str(exc), pattern)


instantiate_device_type_tests(
    TestDeviceLazyInit, globals(), except_for=["cpu"], allow_xpu=True
)


class TestEnv(TestCase):
    def test_getenv_matches_os(self):
        for name in ("PATH", "PATH_DOES_NOT_EXIST_TORCH_TEST"):
            self.assertEqual(torch._utils.getenv(name), os.environ.get(name))

    def test_setenv_roundtrip(self):
        name = "TORCH_TEST_SETENV_VAR"
        torch._utils.setenv(name, "hello")
        self.assertEqual(torch._utils.getenv(name), "hello")

    def test_setenv_overwrite(self):
        name = "TORCH_TEST_SETENV_OVERWRITE"
        torch._utils.setenv(name, "first")
        torch._utils.setenv(name, "second", overwrite=False)
        self.assertEqual(torch._utils.getenv(name), "first")
        torch._utils.setenv(name, "second")
        self.assertEqual(torch._utils.getenv(name), "second")

    def test_unsetenv(self):
        name = "TORCH_TEST_UNSETENV"
        torch._utils.setenv(name, "gone")
        self.assertEqual(torch._utils.getenv(name), "gone")
        torch._utils.unsetenv(name)
        self.assertIsNone(torch._utils.getenv(name))

    def test_os_environ_hook(self):
        name = "TORCH_TEST_ENVIRON_HOOK"
        torch._utils.install_os_environ_hook()
        try:
            os.environ[name] = "hooked"
            # Both the cached os.environ dict and c10 observe the write.
            self.assertEqual(os.environ.get(name), "hooked")
            self.assertEqual(torch._utils.getenv(name), "hooked")
            del os.environ[name]
            self.assertIsNone(os.environ.get(name))
            self.assertIsNone(torch._utils.getenv(name))
            # Idempotent while installed.
            torch._utils.install_os_environ_hook()
        finally:
            torch._utils.remove_os_environ_hook()
        # After removal os.putenv is restored, so it is no longer our hook.
        self.assertIsNot(os.putenv, torch._utils._torch_putenv)


if __name__ == "__main__":
    run_tests()
