# Owner(s): ["module: tests"]

import ast
import gc
import operator
import os
import subprocess
import sys
import threading
import time
import types
import unittest
from contextlib import nullcontext
from unittest.mock import patch

import torch
from torch.testing._internal.common_device_type import (
    instantiate_device_type_tests,
    onlyOn,
)
from torch.testing._internal.common_utils import (
    get_cycles_per_ms,
    NoTest,
    parametrize,
    run_tests,
    TEST_ACCELERATOR,
    TEST_MPS,
    TEST_MULTIACCELERATOR,
    TEST_XPU,
    TestCase,
)


# Pinned memory doesn't make sense on UMA systems (MPS) (see https://github.com/pytorch/pytorch/issues/193845 )
# see test_pin_memory_on_non_blocking_copy

xfailIfMPS = unittest.expectedFailure if TEST_MPS else (lambda f: f)


if not TEST_ACCELERATOR:
    print("No available accelerator detected, skipping tests", file=sys.stderr)
    TestCase = NoTest
    # Skip because failing when run on cuda build with no GPU, see #150059 for example
    sys.exit()


class TestAccelerator(TestCase):
    def test_allocator_settings_dict(self):
        saved = torch.accelerator.get_allocator_settings()
        saved_legacy = torch._C._accelerator_getAllocatorSettings()
        try:
            torch._C._accelerator_setAllocatorSettings(
                "max_split_size_mb:64,expandable_segments:True"
            )
            legacy = "garbage_collection_threshold:0.5"
            torch._C._accelerator_setAllocatorSettings(legacy)
            settings = torch.accelerator.get_allocator_settings()
            # A config string resets max_split_size_mb but keeps expandable_segments.
            self.assertIsNone(settings["max_split_size_mb"])
            self.assertTrue(settings["expandable_segments"])
            self.assertEqual(settings["garbage_collection_threshold"], 0.5)

            changes = {"max_split_size_mb": 128, "pinned_max_cached_size_mb": 64}
            divisions = {128: 8, 256: 4, ">": 1}
            torch.accelerator.set_allocator_settings(
                changes | {"roundup_power2_divisions": divisions}
            )
            updated = torch.accelerator.get_allocator_settings()
            rounds = updated.pop("roundup_power2_divisions")
            self.assertEqual([rounds[mb] for mb in (64, 128, 256, 512)], [8, 8, 4, 1])
            del settings["roundup_power2_divisions"]
            self.assertEqual(updated, settings | changes)
            self.assertEqual(torch._C._accelerator_getAllocatorSettings(), legacy)
        finally:
            torch._C._accelerator_setAllocatorSettings(saved_legacy)
            torch.accelerator.set_allocator_settings(saved)
        self.assertEqual(torch.accelerator.get_allocator_settings(), saved)

    def test_allocator_settings_defaults(self):
        # Read the defaults in a process without allocator config variables.
        env = {k: v for k, v in os.environ.items() if not k.endswith("_ALLOC_CONF")}
        script = "import torch; print(repr(torch.accelerator.get_allocator_settings()))"
        out = subprocess.check_output(
            [sys.executable, "-c", script], env=env, text=True
        )
        defaults = ast.literal_eval(out)
        expected = {
            "large_segment_size_mb": 20,
            "max_split_size_mb": None,
            "max_non_split_rounding_mb": 20,
            "garbage_collection_threshold": 0.0,
            "pinned_max_round_threshold_mb": None,
            "pinned_max_cached_size_mb": None,
        }
        if torch.cuda.is_available():
            expected.update(
                pinned_reserve_segment_size_mb=0,
                expandable_segments_reserve=None,
                expandable_segments_reserve_by_class={},
            )
        self.assertEqual({k: defaults[k] for k in expected}, expected)
        self.assertEqual(set(defaults["roundup_power2_divisions"].values()), {0})

        saved = torch.accelerator.get_allocator_settings()
        try:
            torch.accelerator.set_allocator_settings(
                {"max_split_size_mb": 256, "garbage_collection_threshold": 0.5}
            )
            torch.accelerator.set_allocator_settings(defaults)
            self.assertEqual(torch.accelerator.get_allocator_settings(), defaults)
        finally:
            torch.accelerator.set_allocator_settings(saved)

    def _check_allocator_settings_error(self, settings, error, message):
        saved = torch.accelerator.get_allocator_settings()
        legacy = torch._C._accelerator_getAllocatorSettings()
        try:
            with self.assertRaisesRegex(error, message):
                torch.accelerator.set_allocator_settings(settings)
            self.assertEqual(torch.accelerator.get_allocator_settings(), saved)
            self.assertEqual(torch._C._accelerator_getAllocatorSettings(), legacy)
        finally:
            torch.accelerator.set_allocator_settings(saved)

    @parametrize(
        "settings,error,message",
        [
            ("max_split_size_mb:128", TypeError, "dict"),
            ({"unknown": 1}, ValueError, "Unrecognized allocator option 'unknown'"),
            ({1: 1}, TypeError, "names must be str"),
            ({"expandable_segments": "True"}, TypeError, "expandable_segments"),
            ({"expandable_segments": 1}, TypeError, "expandable_segments"),
            ({"expandable_segments": object()}, TypeError, "expandable_segments"),
            ({"max_split_size_mb": 128.5}, TypeError, "max_split_size_mb"),
            ({"max_split_size_mb": 128.0}, TypeError, "max_split_size_mb"),
            ({"max_split_size_mb": True}, TypeError, "max_split_size_mb"),
            ({"max_split_size_mb": -1}, ValueError, "must be a non-negative integer"),
            ({"max_split_size_mb": 2**64}, ValueError, "out of range"),
            ({"max_split_size_mb": -(2**63) - 1}, ValueError, "out of range"),
            ({"expandable_segments": -1}, TypeError, "must be a bool"),
            ({"garbage_collection_threshold": -1}, ValueError, r"must be in \[0, 1\)"),
            ({"garbage_collection_threshold": 10**400}, ValueError, "out of range"),
            ({"roundup_power2_divisions": {3: 4}}, ValueError, "power of 2"),
            ({"roundup_power2_divisions": {128: 3}}, ValueError, "power of 2"),
            ({"roundup_power2_divisions": {128: -1}}, ValueError, "non-negative"),
            ({"roundup_power2_divisions": -1}, ValueError, "non-negative"),
            ({"roundup_power2_divisions": {True: 4}}, TypeError, "dict keys"),
            ({"roundup_power2_divisions": {128.0: 4}}, TypeError, "dict keys"),
            ({"roundup_power2_divisions": [4]}, TypeError, "roundup_power2_divisions"),
            (
                {"max_split_size_mb": 128, "garbage_collection_threshold": 2},
                ValueError,
                "garbage_collection_threshold",
            ),
            (
                {"garbage_collection_threshold": float("nan")},
                ValueError,
                "garbage_collection_threshold",
            ),
            (
                {"large_segment_size_mb": 40, "max_non_split_rounding_mb": 20},
                ValueError,
                "max_non_split_rounding_mb",
            ),
        ],
    )
    def test_allocator_settings_dict_errors(self, settings, error, message):
        self._check_allocator_settings_error(settings, error, message)

    @unittest.skipIf(not torch.cuda.is_available(), "CUDA allocator options")
    def test_allocator_settings_cuda_dict(self):
        saved = torch.accelerator.get_allocator_settings()
        changes = {
            "release_lock_on_cudamalloc": True,
            "pinned_reserve_segment_size_mb": 8,
            "expandable_segments_reserve": 0.5,
            # Class names may contain the separators of config strings.
            "expandable_segments_reserve_by_class": {"a:b,c": "4G", "d": 0.25},
        }
        try:
            torch.accelerator.set_allocator_settings(changes)
            updated = torch.accelerator.get_allocator_settings()
            self.assertEqual(updated, saved | changes)
            torch.accelerator.set_allocator_settings(updated)
            self.assertEqual(torch.accelerator.get_allocator_settings(), updated)
        finally:
            torch.accelerator.set_allocator_settings(saved)
        self.assertEqual(torch.accelerator.get_allocator_settings(), saved)

    @unittest.skipIf(not torch.cuda.is_available(), "CUDA allocator options")
    @parametrize(
        "settings,error,message",
        [
            ({"pinned_num_register_threads": 3}, ValueError, "register_threads"),
            ({"expandable_segments_reserve": 0}, ValueError, "segments_reserve"),
            ({"expandable_segments_reserve": "1_0G"}, ValueError, "segments_reserve"),
            ({"expandable_segments_reserve": " 10G"}, ValueError, "segments_reserve"),
            (
                {"expandable_segments_reserve_by_class": {"a": None}},
                TypeError,
                "by_class",
            ),
            (
                {"expandable_segments_reserve_by_class": {128: 0.5}},
                TypeError,
                "by_class",
            ),
            ({"backend": "native"}, ValueError, "'backend' cannot be set from a dict"),
        ],
    )
    def test_allocator_settings_cuda_dict_errors(self, settings, error, message):
        self._check_allocator_settings_error(settings, error, message)

    @unittest.skipIf(not torch.cuda.is_available(), "CUDA allocator options")
    def test_allocator_settings_no_cuda_init(self):
        script = (
            "import torch; "
            "torch.accelerator.set_allocator_settings("
            "torch.accelerator.get_allocator_settings()); "
            "print(torch.cuda.is_initialized(), torch._C._cuda_hasPrimaryContext(0))"
        )
        out = subprocess.check_output([sys.executable, "-c", script], text=True)
        self.assertEqual(out.strip(), "False False")

    def test_current_accelerator(self):
        self.assertTrue(torch.accelerator.is_available())
        self.assertEqual(torch.accelerator.current_accelerator().type, self.device_type)
        self.assertIsNone(torch.accelerator.current_accelerator().index)
        with self.assertRaisesRegex(
            ValueError, "doesn't match the current accelerator"
        ):
            torch.accelerator.set_device_index("cpu")

    @unittest.skipIf(not TEST_MULTIACCELERATOR, "only one accelerator detected")
    def test_generic_multi_device_behavior(self):
        orig_device = torch.accelerator.current_device_index()
        target_device = (orig_device + 1) % torch.accelerator.device_count()

        torch.accelerator.set_device_index(target_device)
        self.assertEqual(target_device, torch.accelerator.current_device_index())
        torch.accelerator.set_device_index(orig_device)
        self.assertEqual(orig_device, torch.accelerator.current_device_index())

        s1 = torch.Stream(target_device)
        torch.accelerator.set_stream(s1)
        self.assertEqual(target_device, torch.accelerator.current_device_index())
        torch.accelerator.synchronize(orig_device)
        self.assertEqual(target_device, torch.accelerator.current_device_index())
        mod = torch.get_device_module(self.device_type)
        has_sleep = hasattr(mod, "_sleep")
        sleep_cycles = (
            int(100 * get_cycles_per_ms(self.device_type)) if has_sleep else 0
        )
        for device in (None, torch.accelerator.current_accelerator()):
            event = torch.Event()
            if has_sleep:
                mod._sleep(sleep_cycles)
            else:
                _ = torch.randn(1000, device=s1.device) + 1
            event.record(s1)
            if has_sleep:
                self.assertFalse(event.query())
            if device is None:
                torch.accelerator.synchronize()
            else:
                torch.accelerator.synchronize(device)
            self.assertTrue(event.query())
            self.assertEqual(target_device, torch.accelerator.current_device_index())

    @onlyOn(("cuda", "xpu"))
    def test_synchronize_no_init(self):
        script = (
            "import torch\n"
            "acc = torch.accelerator.current_accelerator()\n"
            "mod = torch.get_device_module(acc)\n"
            "torch.accelerator.synchronize()\n"
            "torch.accelerator.synchronize(acc)\n"
            "torch.accelerator.synchronize(acc.type)\n"
            "torch.accelerator.synchronize(0)\n"
            "try:\n"
            "    torch.accelerator.synchronize(999)\n"
            "    raise AssertionError('expected TypeError')\n"
            "except TypeError as e:\n"
            '    if "incompatible function arguments" not in str(e):\n'
            "        raise\n"
            "try:\n"
            "    torch.accelerator.synchronize('cpu')\n"
            "    raise AssertionError('expected ValueError')\n"
            "except ValueError as e:\n"
            '    if "doesn\'t match the current accelerator" not in str(e):\n'
            "        raise\n"
            "has_ctx = torch._C._cuda_hasPrimaryContext(0) if acc.type == 'cuda' else False\n"
            "print(mod.is_initialized(), has_ctx)\n"
        )
        out = subprocess.check_output([sys.executable, "-c", script], text=True)
        self.assertEqual(out.strip(), "False False")

    @onlyOn(("cuda", "xpu"))
    @parametrize(
        "init_mode,sync_mode",
        [
            ("module_init", "default"),
            ("module_init", "device"),
            ("module_init", "index"),
            ("aten_empty", "default"),
            ("fake_mode", "index"),
        ],
    )
    def test_synchronize_after_runtime_init(self, init_mode, sync_mode):
        device_expr = {"default": "", "device": "acc", "index": "0"}[sync_mode]
        init_stmt = {
            "module_init": "mod.init()\n",
            "aten_empty": "torch.ops.aten.empty((1,), device=acc)\n",
            "fake_mode": "mod.init()\n",
        }[init_mode]
        warmup_stmt = (
            "from torch._subclasses.fake_tensor import FakeTensorMode\n"
            "with FakeTensorMode():\n"
            "    pass\n"
            if init_mode == "fake_mode"
            else ""
        )
        sync_stmt = (
            "with FakeTensorMode():\n"
            f"    torch.accelerator.synchronize({device_expr})\n"
            if init_mode == "fake_mode"
            else f"torch.accelerator.synchronize({device_expr})\n"
        )
        post_sync_check = (
            "if mod.is_initialized():\n"
            "    raise AssertionError('expected Python backend to stay uninitialized')\n"
            if init_mode == "aten_empty"
            else ""
        )
        sleep_cycles = int(200 * get_cycles_per_ms(self.device_type))
        script = (
            "import torch\n"
            "acc = torch.accelerator.current_accelerator()\n"
            "mod = torch.get_device_module(acc)\n"
            f"{init_stmt}"
            f"{warmup_stmt}"
            "event = torch.Event()\n"
            f"mod._sleep({sleep_cycles})\n"
            "event.record()\n"
            "if event.query():\n"
            "    raise AssertionError('expected sleep kernel to still be running')\n"
            f"{sync_stmt}"
            "if not event.query():\n"
            "    raise AssertionError('expected synchronize() to wait for kernel')\n"
            f"{post_sync_check}"
        )
        proc = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    @onlyOn(("cuda", "xpu"))
    def test_synchronize_reentrant_lazy_call(self):
        sleep_cycles = int(200 * get_cycles_per_ms(self.device_type))
        script = (
            "import torch\n"
            "acc = torch.accelerator.current_accelerator()\n"
            "mod = torch.get_device_module(acc)\n"
            "order = []\n"
            "def cb1():\n"
            "    if mod.is_initialized():\n"
            "        raise AssertionError('expected mod.is_initialized() to be False')\n"
            "    for arg in (None, 0):\n"
            "        event = torch.Event()\n"
            f"        mod._sleep({sleep_cycles})\n"
            "        event.record()\n"
            "        if event.query():\n"
            "            raise AssertionError('expected sleep kernel to still be running')\n"
            "        torch.accelerator.synchronize(arg)\n"
            "        if not event.query():\n"
            "            raise AssertionError('expected reentrant synchronize to wait')\n"
            "    order.append('cb1')\n"
            "def cb2():\n"
            "    order.append('cb2')\n"
            "mod._lazy_call(cb1)\n"
            "mod._lazy_call(cb2)\n"
            "mod.init()\n"
            "if order != ['cb1', 'cb2'] or not mod.is_initialized():\n"
            "    raise AssertionError(f'unexpected state: {order}, {mod.is_initialized()}')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    @onlyOn(("cuda", "xpu"))
    @unittest.skipIf(sys.platform == "win32", "fork not supported on Windows")
    def test_synchronize_after_fork(self):
        script = (
            "import os\n"
            "import sys\n"
            "import traceback\n"
            "import torch\n"
            "acc = torch.accelerator.current_accelerator()\n"
            "mod = torch.get_device_module(acc)\n"
            "mod.init()\n"
            "pid = os.fork()\n"
            "if pid == 0:\n"
            "    try:\n"
            "        torch.accelerator.synchronize()\n"
            "        torch.accelerator.synchronize(acc)\n"
            "        torch.accelerator.synchronize(0)\n"
            "        os._exit(0)\n"
            "    except BaseException:\n"
            "        traceback.print_exc()\n"
            "        sys.stderr.flush()\n"
            "        os._exit(1)\n"
            "_, status = os.waitpid(pid, 0)\n"
            "if not os.WIFEXITED(status) or os.WEXITSTATUS(status) != 0:\n"
            "    raise AssertionError(f'forked child failed with status {status}')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_synchronize_and_graph_dispatch_contracts(self):
        fake_acc = torch.device(self.device_type)
        fake_dev = torch.device(self.device_type, 0)

        # Unindexed synchronize() forwards None without calling current_device_index().
        synced = []
        with (
            patch.object(
                torch.accelerator,
                "current_device_index",
                side_effect=AssertionError("must not call current_device_index"),
            ),
            patch.object(
                torch._C, "_accelerator_synchronizeDevice", side_effect=synced.append
            ),
        ):
            torch.accelerator.synchronize()
            torch.accelerator.synchronize(None)
            torch.accelerator.synchronize(fake_acc)
            torch.accelerator.synchronize(fake_dev)
            torch.accelerator.synchronize(1)
        self.assertEqual(synced, [None, None, None, 0, 1])

        # Renamed PrivateUse1 backend without a registered torch.<name> module must
        # not invoke _accelerator_init() from Graph helpers.
        missing_acc = types.SimpleNamespace(type="_test_unregistered_accelerator")
        with (
            patch.object(
                torch.accelerator, "current_accelerator", return_value=missing_acc
            ),
            patch.object(torch._C, "_accelerator_init") as mock_init,
        ):
            torch.accelerator.graphs._init_accelerator_if_registered()
            mock_init.assert_not_called()

        with (
            patch.object(
                torch.accelerator, "current_accelerator", return_value=missing_acc
            ),
            patch.dict(sys.modules, {f"torch.{missing_acc.type}": None}),
            patch.object(torch._C, "_accelerator_init") as mock_init,
        ):
            torch.accelerator.graphs._init_accelerator_if_registered()
            mock_init.assert_not_called()

        with (
            patch.object(
                torch.accelerator, "current_accelerator", return_value=fake_acc
            ),
            patch.object(torch._C, "_accelerator_init") as mock_init,
        ):
            torch.accelerator.graphs._init_accelerator_if_registered()
            mock_init.assert_called_once_with()

        # Out-of-range integer indices still hit pybind11 TypeError even when
        # current_accelerator() is None.
        with patch.object(torch.accelerator, "current_accelerator", return_value=None):
            for bad_idx in (999, 128, -129):
                with self.assertRaisesRegex(
                    TypeError, "incompatible function arguments"
                ):
                    torch.accelerator.synchronize(bad_idx)

    def test_generic_stream_behavior(self):
        s1 = torch.Stream()
        s2 = torch.Stream()
        torch.accelerator.set_stream(s1)
        self.assertEqual(torch.accelerator.current_stream(), s1)
        event = torch.Event()
        a = torch.randn(1000)
        b = torch.randn(1000)
        c = a + b
        torch.accelerator.set_stream(s2)
        self.assertEqual(torch.accelerator.current_stream(), s2)
        a_acc = a.to(torch.accelerator.current_accelerator(), non_blocking=True)
        b_acc = b.to(torch.accelerator.current_accelerator(), non_blocking=True)
        torch.accelerator.set_stream(s1)
        self.assertEqual(torch.accelerator.current_stream(), s1)
        event.record(s2)
        event.synchronize()
        c_acc = a_acc + b_acc
        event.record(s2)
        torch.accelerator.synchronize()
        self.assertTrue(event.query())
        self.assertEqual(c_acc.cpu(), c)

    def test_current_stream_query(self):
        s = torch.accelerator.current_stream()
        self.assertEqual(torch.accelerator.current_stream(s.device), s)
        self.assertEqual(torch.accelerator.current_stream(s.device.index), s)
        self.assertEqual(torch.accelerator.current_stream(str(s.device)), s)
        other_device = torch.device("cpu")
        with self.assertRaisesRegex(
            ValueError, "doesn't match the current accelerator"
        ):
            torch.accelerator.current_stream(other_device)

    def test_stream_compare_with_non_stream(self):
        # Comparing with a non-Stream must not blindly cast it to THPStream*
        # and read garbage fields (#188033)
        s1 = torch.Stream()
        for other in (42, "hello", 3.14, None, object()):
            self.assertFalse(s1 == other)
            self.assertTrue(s1 != other)
        self.assertTrue(s1 in [1, "a", s1])
        s2 = torch.Stream()
        for op in (operator.lt, operator.le, operator.gt, operator.ge):
            with self.assertRaises(TypeError):
                op(s1, s2)
        sid, di, dt = s1.stream_id, s1.device_index, s1.device_type
        same = torch.Stream(stream_id=sid, device_index=di, device_type=dt)
        self.assertTrue(s1 == same)
        self.assertFalse(s1 != same)

    def test_device_context_manager(self):
        prev_device = torch.accelerator.current_device_index()
        with torch.accelerator.device_index(None):
            self.assertEqual(torch.accelerator.current_device_index(), prev_device)
        self.assertEqual(torch.accelerator.current_device_index(), prev_device)
        with torch.accelerator.device_index(0):
            self.assertEqual(torch.accelerator.current_device_index(), 0)
        self.assertEqual(torch.accelerator.current_device_index(), prev_device)

    def test_device_index_fullgraph(self):
        def fn(x):
            with torch.accelerator.device_index(x.device.index):
                x = torch.sin(x + 1)
            return x

        x = torch.randn((2, 2), device=0)
        ref = fn(x)
        opt_fn = torch.compile(backend="eager", fullgraph=True)(fn)
        res = opt_fn(x)
        self.assertEqual(ref, res)

    @unittest.skipIf(not TEST_MULTIACCELERATOR, "only one accelerator detected")
    def test_multi_device_context_manager(self):
        src_device = 0
        dst_device = 1
        torch.accelerator.set_device_index(src_device)
        with torch.accelerator.device_index(dst_device):
            self.assertEqual(torch.accelerator.current_device_index(), dst_device)
        self.assertEqual(torch.accelerator.current_device_index(), src_device)

    def test_stream_context_manager(self):
        prev_stream = torch.accelerator.current_stream()
        with torch.Stream() as s:
            self.assertEqual(torch.accelerator.current_stream(), s)
        self.assertEqual(torch.accelerator.current_stream(), prev_stream)

    def test_stream_context_manager_reentrance(self):
        prev_stream = torch.accelerator.current_stream()
        s0 = torch.Stream()
        with s0, s0:
            self.assertEqual(torch.accelerator.current_stream(), s0)
        self.assertEqual(torch.accelerator.current_stream(), prev_stream)
        s1 = torch.Stream()
        with s0:
            self.assertEqual(torch.accelerator.current_stream(), s0)
            with s1:
                self.assertEqual(torch.accelerator.current_stream(), s1)
                with s0:
                    self.assertEqual(torch.accelerator.current_stream(), s0)
        self.assertEqual(torch.accelerator.current_stream(), prev_stream)

    @unittest.skipIf(not TEST_MULTIACCELERATOR, "only one accelerator detected")
    def test_multi_device_stream_context_manager(self):
        src_device = 0
        dst_device = 1
        torch.accelerator.set_device_index(src_device)
        src_prev_stream = torch.accelerator.current_stream()
        dst_prev_stream = torch.accelerator.current_stream(dst_device)
        with torch.Stream(dst_device) as dst_stream:
            self.assertEqual(torch.accelerator.current_device_index(), dst_device)
            self.assertEqual(torch.accelerator.current_stream(), dst_stream)
            self.assertEqual(
                torch.accelerator.current_stream(src_device), src_prev_stream
            )
        self.assertEqual(torch.accelerator.current_device_index(), src_device)
        self.assertEqual(torch.accelerator.current_stream(), src_prev_stream)
        self.assertEqual(torch.accelerator.current_stream(dst_device), dst_prev_stream)

        with dst_prev_stream:
            self.assertEqual(torch.accelerator.current_device_index(), dst_device)
            self.assertEqual(torch.accelerator.current_stream(), dst_prev_stream)
        self.assertEqual(torch.accelerator.current_stream(dst_device), dst_prev_stream)
        self.assertEqual(torch.accelerator.current_device_index(), src_device)
        self.assertEqual(torch.accelerator.current_stream(), src_prev_stream)

    # Non-blocking MPS=>CPU copies currently return unpinned storage
    @xfailIfMPS
    def test_pin_memory_on_non_blocking_copy(self):
        t_acc = torch.randn(100).to(torch.accelerator.current_accelerator())
        t_host = t_acc.to("cpu", non_blocking=True)
        torch.accelerator.synchronize()
        self.assertTrue(t_host.is_pinned())
        self.assertEqual(t_acc.cpu(), t_host)

    def test_generic_event_behavior(self):
        event1 = torch.Event(enable_timing=False)
        event2 = torch.Event(enable_timing=False)
        with self.assertRaisesRegex(
            ValueError,
            "Both events must be created with argument 'enable_timing=True'",
        ):
            event1.elapsed_time(event2)

        event1 = torch.Event(enable_timing=True)
        event2 = torch.Event(enable_timing=True)
        with self.assertRaisesRegex(
            ValueError,
            "Both events must be recorded before calculating elapsed time",
        ):
            event1.elapsed_time(event2)

        # check default value of enable_timing: False
        event1 = torch.Event()
        event2 = torch.Event()
        with self.assertRaisesRegex(
            ValueError,
            "Both events must be created with argument 'enable_timing=True'",
        ):
            event1.elapsed_time(event2)

    def test_empty_host_cache(self):
        # Must not dereference the empty registry slot on a backend that
        # registers no host allocator (MPS), called before any allocation as
        # in https://github.com/pytorch/pytorch/issues/197561
        torch.accelerator.empty_host_cache()

    def test_memory_stats(self):
        # Ensure that device allocator is initialized
        acc = torch.accelerator.current_accelerator()
        tmp = torch.randn(100, device=acc)
        del tmp
        gc.collect()
        self.assertTrue(torch._C._accelerator_isAllocatorInitialized())
        torch.accelerator.empty_cache()

        pool_type = ["all", "small_pool", "large_pool"]
        metric_type = ["peak", "current", "allocated", "freed"]
        stats_type = [
            "allocated_bytes",
            "reserved_bytes",
            "active_bytes",
            "requested_bytes",
        ]
        mem_stats = torch.accelerator.memory_stats()
        expected_stats = [
            f"{st}.{pt}.{mt}"
            for st in stats_type
            for pt in pool_type
            for mt in metric_type
        ]
        missing_stats = [stat for stat in expected_stats if stat not in mem_stats]
        self.assertEqual(
            len(missing_stats),
            0,
            lambda msg: f"{msg}\nMissing expected memory statistics: {missing_stats}",
        )

        prev_allocated = torch.accelerator.memory_allocated()
        prev_reserved = torch.accelerator.memory_reserved()
        prev_max_allocated = torch.accelerator.max_memory_allocated()
        prev_max_reserved = torch.accelerator.max_memory_reserved()
        self.assertGreaterEqual(prev_allocated, 0)
        self.assertGreaterEqual(prev_reserved, 0)
        self.assertGreater(prev_max_allocated, 0)
        self.assertGreater(prev_max_reserved, 0)
        tmp = torch.ones(256, device=acc)
        self.assertGreater(torch.accelerator.memory_allocated(), prev_allocated)
        self.assertGreaterEqual(torch.accelerator.memory_reserved(), prev_reserved)
        del tmp
        gc.collect()
        torch.accelerator.empty_cache()
        torch.accelerator.reset_peak_memory_stats()
        self.assertEqual(torch.accelerator.memory_allocated(), prev_allocated)
        self.assertEqual(torch.accelerator.memory_reserved(), prev_reserved)
        torch.accelerator.reset_accumulated_memory_stats()
        prev_max_allocated = torch.accelerator.max_memory_allocated()
        prev_max_reserved = torch.accelerator.max_memory_reserved()
        # Activate 1kB memory
        prev_active_current = torch.accelerator.memory_stats()[
            "active_bytes.all.current"
        ]
        tmp = torch.randn(256, device=acc)
        # Detect if the current active memory is 1kB
        self.assertEqual(
            torch.accelerator.memory_stats()["active_bytes.all.current"],
            1024 + prev_active_current,
        )
        self.assertEqual(torch.accelerator.memory_stats()["active_bytes.all.freed"], 0)
        del tmp
        gc.collect()
        torch.accelerator.empty_cache()
        self.assertEqual(
            torch.accelerator.memory_stats()["active_bytes.all.current"],
            prev_active_current,
        )
        self.assertEqual(
            torch.accelerator.memory_stats()["active_bytes.all.freed"], 1024
        )
        torch.accelerator.reset_peak_memory_stats()
        self.assertEqual(torch.accelerator.max_memory_allocated(), prev_max_allocated)
        self.assertEqual(torch.accelerator.max_memory_reserved(), prev_max_reserved)

    def _heartbeats_during(self, call):
        x = torch.randn(4096, 4096, device=self.device_type)
        for _ in range(2):
            torch.accelerator.synchronize()
            start = time.perf_counter()
            x @ x
            torch.accelerator.synchronize()
            per_matmul = time.perf_counter() - start
        torch.empty(64 << 20, dtype=torch.uint8, device=x.device)
        beats, stop = [], threading.Event()

        def heartbeat():
            while not stop.is_set():
                beats.append(time.perf_counter())
                time.sleep(0.001)

        thread = threading.Thread(target=heartbeat)
        thread.start()
        try:
            for _ in range(max(1, int(0.5 / per_matmul))):
                x @ x
            start = time.perf_counter()
            call()
            end = time.perf_counter()
        finally:
            stop.set()
            thread.join()
        return sum(start < t < end for t in beats)

    @onlyOn(("cuda", "xpu"))
    def test_empty_cache_releases_gil(self):
        module = torch.get_device_module(self.device_type)
        for empty_cache in (torch.accelerator.empty_cache, module.empty_cache):
            self.assertGreaterEqual(self._heartbeats_during(empty_cache), 5)

    @onlyOn(("cuda", "xpu"))
    def test_mem_pool_teardown_releases_gil(self):
        module = torch.get_device_module(self.device_type)
        pools = [module.MemPool()]
        with module.use_mem_pool(pools[0]):
            torch.empty(64 << 20, dtype=torch.uint8, device=self.device_type)
        self.assertGreaterEqual(self._heartbeats_during(pools.clear), 5)

    def test_get_memory_info(self):
        free_bytes, total_bytes = torch.accelerator.get_memory_info()
        self.assertGreaterEqual(free_bytes, 0)
        self.assertGreaterEqual(total_bytes, 0)

    @unittest.skipIf(
        TEST_XPU,
        "bare-bones/opaque bit-field dtypes cause undefined behavior on XPU, see https://github.com/pytorch/pytorch/issues/179888",
    )
    def test_device_capability_supported_dtypes(self):
        try:
            caps = torch.accelerator.get_device_capability()
        except RuntimeError:
            self.skipTest("Backend doesn't support get_device_capability")

        supported_dtypes = caps["supported_dtypes"]
        self.assertIsInstance(supported_dtypes, set)
        self.assertGreater(len(supported_dtypes), 0)

        acc = torch.accelerator.current_accelerator()
        reference_dtype = next(iter(supported_dtypes))

        all_dtypes = [
            getattr(torch, name)
            for name in dir(torch)
            if isinstance(getattr(torch, name), torch.dtype)
        ]
        for dtype in all_dtypes:
            with self.subTest(dtype=dtype):
                ctx = (
                    nullcontext()
                    if dtype in supported_dtypes
                    else self.assertRaises((RuntimeError, TypeError))
                )
                with ctx:
                    t = torch.empty(16, dtype=dtype, device=acc)
                    t = t.to(reference_dtype)
                    t = t.to(dtype)


instantiate_device_type_tests(
    TestAccelerator,
    globals(),
    except_for=("cpu",),
    allow_mps=True,
    allow_xpu=True,
)


if __name__ == "__main__":
    run_tests()
