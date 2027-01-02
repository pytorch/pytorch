# Owner(s): ["module: inductor"]
import gc
import os
import pickle
import random
import shutil
import sys
import tempfile
import threading
import unittest
import weakref
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
from torch._dynamo.device_interface import get_interface_for_device
from torch._inductor.codecache import PyCodeCache
from torch._inductor.runtime import triton_helpers
from torch._inductor.runtime.runtime_utils import triton_hash_to_path_key
from torch._inductor.runtime.static_triton_launcher import (
    _hsaco_static_lds,
    _max_tmem_columns,
    _pending_module_unloads,
    _STATIC_LAUNCHER_REGISTRY,
    _unload_pending_modules,
    hip_kernel_uses_static_lds,
    is_registered_static_launch_device,
    register_statically_launched_kernel,
    statically_launched_kernel_by_device,
    StaticallyLaunchedCudaKernel,
    StaticallyLaunchedTritonKernel,
    StaticallyLaunchedXpuKernel,
)
from torch._inductor.runtime.triton_compat import (
    CompiledKernel,
    HAS_TRITON,
    JITFunction,
    OutOfResources,
    tl,
    triton,
)
from torch._inductor.runtime.triton_helpers import libdevice
from torch._inductor.runtime.triton_heuristics import (
    CachingAutotuner,
    StaticTritonCompileResult,
)
from torch._inductor.test_case import TestCase
from torch._inductor.utils import run_and_get_code
from torch.testing import FileCheck
from torch.testing._internal.common_cuda import (
    PLATFORM_SUPPORTS_BF16,
    SM80OrLater,
    SM90OrLater,
)
from torch.testing._internal.common_device_type import (
    instantiate_device_type_tests,
    skipCUDAIf,
    skipCUDAIfRocm,
    skipXPUIf,
)
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    IS_WINDOWS,
    parametrize,
    skipIfRocm,
)
from torch.testing._internal.inductor_utils import GPU_TYPE, HAS_XPU_AND_TRITON
from torch.testing._internal.triton_utils import requires_gpu_and_triton
from torch.utils._triton import has_triton_cuda_tma_device, has_triton_for_device


if HAS_XPU_AND_TRITON:
    _orig_getitem = JITFunction.__getitem__


def _patched_getitem(self, grid):
    orig_launcher = _orig_getitem(self, grid)

    def launcher_with_native_code(*args, **kwargs):
        kwargs.setdefault("generate_native_code", True)
        return orig_launcher(*args, **kwargs)

    return launcher_with_native_code


def _oversized_shared_mem_limits() -> tuple[int, int]:
    """(opt-in, oversized) shared memory per block; skips if there is no
    oversized shared memory beyond the opt-in limit (only sm_107 today)."""
    device = torch.cuda.current_device()
    opt_in = torch.cuda.get_device_properties(device).shared_memory_per_block_optin
    oversized = triton.runtime.driver.active.utils.get_device_properties(device)[
        "max_shared_mem"
    ]
    if oversized <= opt_in + 16384:
        raise unittest.SkipTest("No oversized shared memory on this device")
    return opt_in, oversized


@instantiate_parametrized_tests
class TestStaticTritonLauncherUnit(TestCase):
    @staticmethod
    def _global_scratch_kernel(
        kernel_cls=StaticallyLaunchedCudaKernel, *, asm=None, **metadata_overrides
    ):
        fn = SimpleNamespace(__name__="scratch_kernel", arg_names=["out"], params=[])
        src = SimpleNamespace(fn=fn, signature={0: "*fp32"}, constants={})
        metadata = SimpleNamespace(
            num_warps=4,
            shared=0,
            num_ctas=1,
            global_scratch_size=32,
            global_scratch_align=16,
        )
        metadata.__dict__.update(metadata_overrides)

        class FakeCompiledKernel(SimpleNamespace):
            launch_enter_hook = None
            launch_exit_hook = None

        compiled_kernel = FakeCompiledKernel(
            src=src,
            metadata=metadata,
            _cubin_path="/tmp/scratch_kernel.cubin",
            hash="hash",
            asm={"cubin": b"cubin"} if asm is None else asm,
        )
        kernel = kernel_cls(compiled_kernel)
        kernel.function = 1
        return kernel

    @parametrize(
        "arch,version,limit",
        [
            (100, (3, 8), 512),
            (107, (3, 5), 512),
            (107, (3, 8), 576),
            (107, (3, 9), 576),
            (110, (3, 8), 512),
            (None, (3, 8), 512),
        ],
    )
    def test_tensor_memory_limit(self, arch, version, limit):
        make_kernel = partial(self._global_scratch_kernel, global_scratch_size=0)
        with mock.patch(
            "torch._inductor.runtime.static_triton_launcher.get_triton_version",
            return_value=version,
        ):
            self.assertEqual(_max_tmem_columns(arch), limit)
            for size in [limit, limit + 1]:
                kernel = make_kernel(tmem_size=size, target=SimpleNamespace(arch=arch))
                kernel.function = None
                kernel.C_impl = mock.Mock()
                kernel.C_impl._load_kernel.return_value = (1, 2, 3, 4)
                if size == limit:
                    kernel.load_kernel(0)
                    kernel.C_impl._load_kernel.assert_called_once()
                else:
                    with self.assertRaises(OutOfResources) as error:
                        kernel.load_kernel(0)
                    self.assertEqual(
                        error.exception.args, (size, limit, "tensor memory")
                    )
                    kernel.C_impl._load_kernel.assert_not_called()

    def test_tensor_memory_missing_metadata(self):
        make_kernel = partial(self._global_scratch_kernel, global_scratch_size=0)
        for metadata in [{}, {"target": None}, {"target": SimpleNamespace()}]:
            with self.subTest(metadata=metadata):
                make_kernel(tmem_size=512, **metadata).load_kernel(0)
                kernel = make_kernel(tmem_size=513, **metadata)
                with self.assertRaises(OutOfResources) as error:
                    kernel.load_kernel(0)
                self.assertEqual(error.exception.args, (513, 512, "tensor memory"))
        for size in [None, 0]:
            make_kernel(tmem_size=size).load_kernel(0)
        make_kernel().load_kernel(0)

    def test_tensor_memory_is_cuda_only(self):
        for kernel_cls in [StaticallyLaunchedTritonKernel, StaticallyLaunchedXpuKernel]:
            self._global_scratch_kernel(
                kernel_cls, global_scratch_size=0, tmem_size=1024
            ).load_kernel(0)
        self._global_scratch_kernel(
            asm={"hsaco": b"hsaco"}, global_scratch_size=0, tmem_size=1024
        ).load_kernel(0)

    @parametrize(
        "binary,static_lds,version,is_fbtriton,uses_static_lds",
        [
            ("hsaco", 135040, (3, 8), True, False),
            ("hsaco", 135040, (3, 9), False, False),
            ("hsaco", 135040, (3, 9), True, True),
            # A gated build whose kernels still use dynamic LDS.
            ("hsaco", 0, (3, 9), True, False),
            # No listing and no readable code object: the version gate decides.
            ("hsaco", None, (3, 10), False, True),
            ("hsaco", 135040, (3, 10), False, True),
            ("cubin", None, (3, 9), True, False),
            ("cubin", None, (3, 10), False, False),
        ],
    )
    def test_static_lds_launches_without_dynamic_shared_memory(
        self, binary, static_lds, version, is_fbtriton, uses_static_lds
    ):
        shared = 135040
        asm = {binary: binary.encode()}
        if static_lds is not None:
            asm["amdgcn"] = f".amdhsa_group_segment_fixed_size {static_lds}\n"
        with (
            mock.patch(
                "torch._inductor.runtime.static_triton_launcher.get_triton_version",
                return_value=version,
            ),
            mock.patch(
                "torch._inductor.runtime.static_triton_launcher.has_fbtriton",
                return_value=is_fbtriton,
            ),
        ):
            kernel = self._global_scratch_kernel(
                asm=asm, global_scratch_size=0, shared=shared
            )
        self.assertEqual(kernel.uses_static_lds, uses_static_lds)
        kernel.function = None
        kernel.C_impl = mock.Mock()
        kernel.C_impl._load_kernel.return_value = (1, 2, 3, 4)
        kernel.load_kernel(0)
        kernel.run(1, 1, 1, 0, 5)
        self.assertEqual(kernel.C_impl._load_kernel.call_args.args[2], shared)
        self.assertEqual(
            kernel.C_impl._launch_kernel.call_args.args[5],
            0 if uses_static_lds else shared,
        )

    @parametrize("symtab_type", [2, 11])  # SHT_SYMTAB, SHT_DYNSYM
    @parametrize("static_lds,uses_static_lds", [(135040, True), (0, False)])
    def test_static_lds_read_from_code_object(
        self, static_lds, uses_static_lds, symtab_type
    ):
        # Without the AMDGCN listing (TRITON_STORE_BINARY_ONLY=1) the kernel
        # descriptor in the code object decides. As in a real ET_DYN code object,
        # .rodata has a non-zero address and the descriptor sits inside it.
        import struct

        rodata_addr = 0x1000
        kd_offset = 64
        strtab = b"\0matmul_kernel\0matmul_kernel.kd\0"
        rodata = bytes(kd_offset) + struct.pack("<I", static_lds) + bytes(60)
        # The kernel's own symbol comes first and must be skipped for the `.kd` one.
        symtab = (
            bytes(24)
            + struct.pack("<IBBHQQ", 1, 0x12, 0, 1, rodata_addr, 0)
            + struct.pack("<IBBHQQ", 15, 0x11, 0, 1, rodata_addr + kd_offset, 64)
        )
        offsets = [64, 64 + len(rodata), 64 + len(rodata) + len(symtab)]

        def section(sh_type, offset, size, addr=0, link=0, entsize=0):
            return struct.pack(
                "<IIQQQQIIQQ", 0, sh_type, 0, addr, offset, size, link, 0, 1, entsize
            )

        sections = (
            section(0, 0, 0)
            + section(1, offsets[0], len(rodata), addr=rodata_addr)
            + section(symtab_type, offsets[1], len(symtab), link=3, entsize=24)
            + section(3, offsets[2], len(strtab))
        )
        shoff = offsets[2] + len(strtab)
        header = b"\x7fELF\x02\x01\x01" + bytes(9)
        header += struct.pack(
            "<HHIQQQIHHHHHH", 3, 224, 1, 0, 0, shoff, 0, 64, 0, 0, 64, 4, 0
        )
        hsaco = header + rodata + symtab + strtab + sections
        self.assertEqual(_hsaco_static_lds(hsaco), static_lds)
        with mock.patch(
            "torch._inductor.runtime.static_triton_launcher._uses_static_amd_lds",
            return_value=True,
        ):
            self.assertEqual(
                hip_kernel_uses_static_lds({"hsaco": hsaco}, 135040), uses_static_lds
            )
            # A listing the regex cannot read defers to the code object too.
            self.assertEqual(
                hip_kernel_uses_static_lds({"hsaco": hsaco, "amdgcn": ""}, 135040),
                uses_static_lds,
            )

    def _compile_result_for_repeated_launcher(self, device=0):
        kernel = self._global_scratch_kernel(global_scratch_size=0)
        kernel.function = None
        kernel.hash = "0" * 64
        kernel.C_impl = mock.Mock()
        kernel.C_impl._load_kernel.return_value = (101, 102, 7, 0)
        self.addCleanup(kernel.close)
        result = StaticTritonCompileResult(
            kernel,
            SimpleNamespace(kwargs={}, num_warps=4, num_stages=1),
            {
                "device": device,
                "device_type": "cuda",
                "constants": {},
                "signature": {"out": "*fp32"},
            },
            {},
        )
        result._gen_launcher_code = mock.Mock(
            side_effect=lambda *args, **kwargs: SimpleNamespace()
        )
        return result

    def test_make_launcher_reuses_loaded_kernel_after_cache_context(self):
        result = self._compile_result_for_repeated_launcher(device=3)
        kernel = result.kernel
        with (
            tempfile.TemporaryDirectory() as compile_cache,
            tempfile.TemporaryDirectory() as runtime_cache,
        ):
            kernel.cubin_path = None
            with mock.patch.dict(os.environ, TRITON_CACHE_DIR=compile_cache):
                first = result.make_launcher()
            compile_path = kernel.C_impl._load_kernel.call_args.args[0]
            self.assertEqual(Path(compile_path).read_bytes(), b"cubin")
            self.assertIsNone(kernel.cubin_path)
            self.assertIsNone(kernel.cubin_raw)
            self.assertEqual(kernel.function, 102)
            with mock.patch.dict(os.environ, TRITON_CACHE_DIR=runtime_cache):
                second = result.make_launcher()
            self.assertTrue(os.path.exists(compile_path))
            self.assertEqual(os.listdir(runtime_cache), [])
            self.assertEqual(first.n_regs, second.n_regs)
            kernel.C_impl._load_kernel.assert_called_once_with(
                compile_path, kernel.name, kernel.shared, 3
            )

    def test_make_launcher_missing_unloaded_binary_still_errors(self):
        result = self._compile_result_for_repeated_launcher()
        result.kernel.cubin_path = None
        result.kernel.cubin_raw = None
        with (
            tempfile.TemporaryDirectory() as cache,
            mock.patch.dict(os.environ, TRITON_CACHE_DIR=cache),
        ):
            with self.assertRaisesRegex(
                RuntimeError, "Cubin file saved by TritonBundler not found"
            ):
                result.make_launcher()
        result.kernel.C_impl._load_kernel.assert_not_called()

    def test_xpu_load_kernel_uses_existing_three_tuple_abi(self):
        load_calls = []
        kernel_capsule = object()

        class FakeImpl:
            @staticmethod
            def _load_kernel(path, name, shared, device):
                load_calls.append((path, name, shared, device))
                return kernel_capsule, 7, 11

        launcher = object.__new__(StaticallyLaunchedXpuKernel)
        launcher.function = None
        launcher.module = None
        launcher.device_agnostic = False
        launcher.functions = {}
        launcher.modules = {}
        launcher.cubin_path = "/tmp/kernel.zebin"
        launcher.cubin_raw = b"zebin"
        launcher.name = "kernel"
        launcher.shared = 13
        launcher.C_impl = FakeImpl

        launcher.load_kernel(3)

        self.assertEqual(load_calls, [("/tmp/kernel.zebin", "kernel", 13, 3)])
        self.assertIs(launcher.function, kernel_capsule)
        self.assertEqual(launcher.n_regs, 7)
        self.assertEqual(launcher.n_spills, 11)
        self.assertIsNone(launcher.module)
        self.assertIsNone(launcher.cubin_path)
        self.assertIsNone(launcher.cubin_raw)

        launcher.close()
        self.assertIsNone(launcher.function)
        self.assertIsNone(launcher.module)

    @staticmethod
    def _make_autotuner_and_static_launcher(device_type, kernel_cls):
        """A launcher and kernel that _build_fast_launcher accepts, on device_type."""
        import types

        kernel = object.__new__(kernel_cls)
        kernel.function = 0xF00D
        kernel.num_warps = 4
        kernel.shared = 0
        kernel.arg_tys = "O"
        kernel.has_global_scratch = False
        kernel.has_profile_scratch = False
        kernel.launch_pdl = False

        def _launcher_body(grid_0, grid_1, grid_2, stream, *args):
            runner(grid_0, grid_1, grid_2, stream, *args)  # noqa: F821

        launcher = types.FunctionType(
            _launcher_body.__code__, {"runner": kernel.run}, "launcher"
        )
        launcher._is_static = True

        autotuner = object.__new__(CachingAutotuner)
        autotuner.inductor_meta = {"use_fast_triton_launcher": True}
        autotuner.device_props = SimpleNamespace(type=device_type)
        return autotuner, launcher, kernel

    @parametrize(
        "device_type,kernel_cls,launcher_attr",
        (
            ("cuda", StaticallyLaunchedCudaKernel, "_FastCudaLauncher"),
            # XPU kernels are PyCapsules rather than raw function pointers, so
            # they have their own fast launcher type.
            ("xpu", StaticallyLaunchedXpuKernel, "_FastXpuLauncher"),
        ),
    )
    def test_build_fast_launcher(self, device_type, kernel_cls, launcher_attr):
        """
        _build_fast_launcher picks the device's launcher type, bakes
        kernel.function into it and replaces the "runner" global, dropping the
        launcher's only reference to the owning kernel. It must retain the owner
        so the kernel (and its loaded module) cannot be collected/unloaded while
        the fast launcher is still callable.
        """

        class FakeFastLauncher:
            def __init__(self, func, num_warps, shared, arg_tys, n_scratch, pdl=False):
                self.func = func

        class OtherDeviceLauncher(FakeFastLauncher):
            pass

        autotuner, launcher, kernel = self._make_autotuner_and_static_launcher(
            device_type, kernel_cls
        )

        # Both types are patched, so picking the wrong one fails loudly.
        patches = dict.fromkeys(
            ("_FastCudaLauncher", "_FastXpuLauncher"), OtherDeviceLauncher
        )
        patches[launcher_attr] = FakeFastLauncher
        with mock.patch.multiple("torch._C", create=True, **patches):
            fast_launcher = autotuner._build_fast_launcher(launcher)

        self.assertIsNotNone(fast_launcher)
        fast_runner = fast_launcher.__globals__["runner"]
        self.assertIs(type(fast_runner), FakeFastLauncher)
        self.assertEqual(fast_runner.func, kernel.function)
        self.assertIs(fast_launcher._static_kernel_owner, kernel)
        self.assertNotIn(kernel.run, fast_launcher.__globals__.values())

        owner_ref = weakref.ref(kernel)
        del kernel, launcher, fast_runner
        gc.collect()
        # Only fast_launcher._static_kernel_owner keeps the kernel alive now.
        self.assertIsNotNone(owner_ref())

        del fast_launcher
        gc.collect()
        self.assertIsNone(owner_ref())

    @parametrize("uses_static_lds", [False, True])
    def test_build_fast_launcher_static_lds(self, uses_static_lds):
        autotuner, launcher, kernel = self._make_autotuner_and_static_launcher(
            "hip", StaticallyLaunchedCudaKernel
        )
        kernel.shared = 135040
        kernel.uses_static_lds = uses_static_lds
        with mock.patch("torch._C._FastCudaLauncher", create=True) as fast_launcher:
            self.assertIsNotNone(autotuner._build_fast_launcher(launcher))
        self.assertEqual(
            fast_launcher.call_args.args[2], 0 if uses_static_lds else 135040
        )

    def test_build_fast_launcher_device_agnostic(self):
        # A compile-on-one-rank kernel has one loaded function per device. The
        # fast launcher binds the current device's and gets kernel.run for
        # launches under any other context.
        autotuner, launcher, kernel = self._make_autotuner_and_static_launcher(
            "cuda", StaticallyLaunchedCudaKernel
        )
        kernel.function = None
        kernel.device_agnostic = True
        kernel.functions = {1: 0xBEEF}
        with (
            mock.patch.object(kernel, "_current_device", return_value=1),
            mock.patch.object(torch.version, "hip", None),
            mock.patch("torch._C._FastCudaLauncher", create=True) as fast_launcher,
        ):
            self.assertIsNotNone(autotuner._build_fast_launcher(launcher))
        self.assertEqual(fast_launcher.call_args.args[0], 0xBEEF)
        self.assertEqual(fast_launcher.call_args.kwargs, {"fallback": kernel.run})

    def test_build_fast_launcher_device_agnostic_not_loaded(self):
        autotuner, launcher, kernel = self._make_autotuner_and_static_launcher(
            "cuda", StaticallyLaunchedCudaKernel
        )
        kernel.function = None
        kernel.device_agnostic = True
        kernel.functions = {0: 0xBEEF}
        with (
            mock.patch.object(kernel, "_current_device", return_value=1),
            mock.patch.object(torch.version, "hip", None),
            mock.patch("torch._C._FastCudaLauncher", create=True) as fast_launcher,
        ):
            self.assertIsNone(autotuner._build_fast_launcher(launcher))
        fast_launcher.assert_not_called()

    @parametrize("uses_static_lds", [False, True, None])
    def test_make_fast_launcher_static_lds(self, uses_static_lds):
        kernel = SimpleNamespace(
            function="function",
            num_warps=4,
            shared=135040,
            arg_tys="O",
            has_global_scratch=False,
            has_profile_scratch=False,
            uses_static_lds=uses_static_lds,
        )
        if uses_static_lds is None:
            del kernel.uses_static_lds
        launcher_cls = mock.Mock()
        with mock.patch.object(
            _FastLauncherMixin, "_fast_launcher_cls", return_value=launcher_cls
        ):
            _FastLauncherMixin()._make_fast_launcher(kernel)
        self.assertEqual(
            launcher_cls.call_args.args[2], 0 if uses_static_lds else 135040
        )

    def test_build_fast_launcher_unsupported_device(self):
        # Backends that register a static launcher of their own through
        # register_statically_launched_kernel reach _build_fast_launcher too,
        # and have no fast launcher to build.
        autotuner, launcher, _ = self._make_autotuner_and_static_launcher(
            "privateuseone", StaticallyLaunchedTritonKernel
        )
        patches = {
            "_FastCudaLauncher": mock.MagicMock(),
            "_FastXpuLauncher": mock.MagicMock(),
        }
        with mock.patch.multiple("torch._C", create=True, **patches):
            self.assertIsNone(autotuner._build_fast_launcher(launcher))
        for fast_launcher_cls in patches.values():
            fast_launcher_cls.assert_not_called()

    def test_launcher_keeps_module_owner_alive_until_release(self):
        """
        Generated launchers capture ``runner=self.kernel.run``.  That closure
        must keep the static kernel owner alive, otherwise its module could be
        unloaded while the launcher can still be called.
        """
        unloaded_modules = []

        class FakeImpl:
            @staticmethod
            def _unload_kernel(mod):
                unloaded_modules.append(mod)

        class FakeKernelOwner:
            __del__ = StaticallyLaunchedCudaKernel.__del__

            def __init__(self):
                self.name = "fake_kernel"
                self.module = 0xC0FFEE
                self.function = 0xF00D
                self.functions = {}
                self.modules = {}
                self.C_impl = FakeImpl

            def close(self):
                return StaticallyLaunchedCudaKernel.close(self)

            def run(self, *_args, **_kwargs):
                return None

        owner = FakeKernelOwner()
        owner_ref = weakref.ref(owner)

        class FakeLauncher:
            def __init__(self, runner):
                self.runner = runner

            def __call__(self, stream):
                return self.runner(1, 1, 1, stream)

        launcher = FakeLauncher(owner.run)

        del owner
        gc.collect()
        self.assertIsNotNone(owner_ref())
        self.assertEqual(unloaded_modules, [])

        del launcher
        gc.collect()
        self.assertIsNone(owner_ref())
        self.assertEqual(unloaded_modules, [0xC0FFEE])

    @staticmethod
    def _fake_static_kernel(
        module: int | None, unloaded: list[int], device_agnostic: bool = False
    ) -> SimpleNamespace:
        # Enough of a static kernel for load_kernel() and close().
        return SimpleNamespace(
            name="fake_kernel",
            shared=0,
            cubin_path="fake_kernel.cubin",
            device_agnostic=device_agnostic,
            _agnostic_cubin_path=lambda: "fake_kernel.cubin",
            module=module,
            function=None,
            modules={},
            functions={},
            C_impl=SimpleNamespace(
                _load_kernel=mock.Mock(return_value=(0xBEEF, 0xF00D, 0, 0)),
                _unload_kernel=unloaded.append,
            ),
        )

    @staticmethod
    @contextmanager
    def _mock_capture(capturing: bool) -> Iterator[None]:
        with (
            mock.patch("torch.cuda.is_available", return_value=True),
            mock.patch(
                "torch.cuda.is_current_stream_capturing", return_value=capturing
            ),
            mock.patch(
                "torch._inductor.runtime.static_triton_launcher._register_unload_after_capture_hook"
            ),
        ):
            yield

    def test_close_without_modules_keeps_deferred_unloads(self) -> None:
        # A close() with nothing to release, such as the finalizer of a closed or
        # never-loaded kernel, can run on a thread that is not capturing; it must
        # leave the modules a capture deferred to the capture-end hook.
        unloaded = []
        loaded = self._fake_static_kernel(0xC0FFEE, unloaded)
        never_loaded = self._fake_static_kernel(None, unloaded)
        self.addCleanup(_pending_module_unloads.clear)
        with self._mock_capture(capturing=True):
            StaticallyLaunchedCudaKernel.close(loaded)
        with self._mock_capture(capturing=False):
            StaticallyLaunchedCudaKernel.close(loaded)
            StaticallyLaunchedCudaKernel.close(never_loaded)
            self.assertEqual(unloaded, [])
            _unload_pending_modules()
        self.assertEqual(unloaded, [0xC0FFEE])

    @parametrize("device_agnostic", [False, True])
    def test_load_kernel_unloads_modules_deferred_by_unhooked_capture(
        self, device_agnostic: bool
    ) -> None:
        # capture_end_pre()/capture_end_post(), a failed capture_end() and
        # torch.accelerator.Graph end a capture without the capture-end hook, so
        # the next kernel load outside a capture unloads what the capture deferred.
        unloaded = []
        self.addCleanup(_pending_module_unloads.clear)
        with self._mock_capture(capturing=True):
            StaticallyLaunchedCudaKernel.close(
                self._fake_static_kernel(0xC0FFEE, unloaded)
            )
            StaticallyLaunchedTritonKernel.load_kernel(
                self._fake_static_kernel(None, unloaded, device_agnostic), 0
            )
        self.assertEqual(unloaded, [])
        kernel = self._fake_static_kernel(None, unloaded, device_agnostic)
        with self._mock_capture(capturing=False):
            StaticallyLaunchedTritonKernel.load_kernel(kernel, 0)
        self.assertEqual(unloaded, [0xC0FFEE])
        kernel.C_impl._load_kernel.assert_called_once()

    def test_resolve_load_device_cpu_stays_none(self):
        # CPU has no device index; its DeviceGuard is a no-op. Resolving its None to a
        # concrete index makes the guard call exchange_device, which CPU does not
        # implement, breaking the triton CPU backend's _make_launchers.
        from torch._dynamo.device_interface import DeviceGuard, get_interface_for_device
        from torch._inductor.runtime.triton_heuristics import _resolve_load_device

        self.assertIsNone(_resolve_load_device(None, "cpu"))
        self.assertEqual(_resolve_load_device(3, "cpu"), 3)
        # The resolved CPU value must be usable in a DeviceGuard without raising.
        iface = get_interface_for_device("cpu")
        with DeviceGuard(iface, _resolve_load_device(None, "cpu")):
            pass

    def test_xpu_rejects_global_scratch(self):
        with self.assertRaisesRegex(
            NotImplementedError, "Global scratch not yet supported"
        ):
            self._global_scratch_kernel(StaticallyLaunchedXpuKernel)

    def test_register_statically_launched_kernel(self):
        # A registered device type dispatches to its kernel class.
        class FakeNpuKernel(StaticallyLaunchedTritonKernel):
            def C_impl(self):
                raise AssertionError("unused in this unit test")

            def __init__(self, kernel):
                # Avoid the heavy base-class init; the dispatch only needs
                # to instantiate the registered class.
                self._kernel = kernel

        register_statically_launched_kernel("npu", FakeNpuKernel)
        try:
            kernel = SimpleNamespace(
                src=SimpleNamespace(fn=SimpleNamespace(__name__="k", arg_names=[])),
                metadata=SimpleNamespace(num_warps=4, shared=0, num_ctas=1),
                _cubin_path=None,
                hash="h",
            )
            launcher = statically_launched_kernel_by_device(kernel, "npu")
            self.assertIsInstance(launcher, FakeNpuKernel)
        finally:
            # Un-register so the fixture does not leak into other tests.
            _STATIC_LAUNCHER_REGISTRY.pop("npu", None)

    def test_register_statically_launched_kernel_validation(self):
        with self.assertRaisesRegex(
            NotImplementedError, "is not registered for static launcher"
        ):
            statically_launched_kernel_by_device(object(), "nope")
        with self.assertRaisesRegex(ValueError, "already registered"):
            # cuda is registered by default.
            register_statically_launched_kernel("cuda", StaticallyLaunchedCudaKernel)
        # Non-class inputs (the per-device launcher argument) must raise a clear
        # TypeError before issubclass can produce its native "must be a class".
        for bad in (None, object(), object):
            with self.assertRaises(TypeError):
                register_statically_launched_kernel("npu", bad)
        registry = dict(_STATIC_LAUNCHER_REGISTRY)
        try:
            register_statically_launched_kernel(
                "cuda", StaticallyLaunchedXpuKernel, override=True
            )
            self.assertIs(
                _STATIC_LAUNCHER_REGISTRY["cuda"], StaticallyLaunchedXpuKernel
            )
        finally:
            _STATIC_LAUNCHER_REGISTRY.clear()
            _STATIC_LAUNCHER_REGISTRY.update(registry)

    @staticmethod
    def _autotuner_with_static_cubin(cubin_raw):
        autotuner = object.__new__(CachingAutotuner)
        result = object.__new__(StaticTritonCompileResult)
        result.kernel = SimpleNamespace(cubin_raw=cubin_raw)
        autotuner.compile_results = [result]
        return autotuner, result

    def test_prepare_for_caching_drops_cubin_raw_by_default(self):
        autotuner, result = self._autotuner_with_static_cubin(b"cubin")
        autotuner.prepare_for_caching()
        self.assertIsNone(result.kernel.cubin_raw)

    @torch._inductor.config.patch("keep_static_cubin_raw", True)
    def test_prepare_for_caching_keeps_cubin_raw_when_configured(self):
        autotuner, result = self._autotuner_with_static_cubin(b"cubin")
        autotuner.prepare_for_caching()
        self.assertEqual(result.kernel.cubin_raw, b"cubin")

    def _can_statically_launch(self, kernel_name, filenames, **metadata_overrides):
        from torch._inductor.runtime.hints import HeuristicType

        directory = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, directory)
        metadata_group = {}
        for filename in filenames:
            path = os.path.join(directory, filename)
            with open(path, "wb") as f:
                f.write(b"binary")
            metadata_group[filename] = path
        fn = SimpleNamespace(__name__=kernel_name, arg_names=["out"], params=[])

        class FakeCompiledKernel(SimpleNamespace):
            launch_enter_hook = None
            launch_exit_hook = None

        compiled_kernel = FakeCompiledKernel(
            src=SimpleNamespace(fn=fn, signature={0: "*fp32"}, constants={}),
            metadata=SimpleNamespace(num_warps=4, shared=0, num_ctas=1),
            metadata_group=metadata_group,
            hash="ab" * 32,
            asm={"cubin": b"binary"},
        )
        compiled_kernel.metadata.__dict__.update(metadata_overrides)
        with torch._inductor.config.patch(use_static_triton_launcher=True):
            static_kernel = StaticTritonCompileResult.can_statically_launch(
                compiled_kernel,
                {},
                {"device_type": "cuda", "device": 0},
                HeuristicType.POINTWISE,
            )
        return static_kernel, metadata_group


class TestStaticTritonLauncherUnitMetadataGroup(TestCase):
    """How the static launcher resolves the kernel cubin from a compiled
    kernel's metadata_group: a group with exactly one binary wins, an
    ambiguous group (zero or two binaries) rejects the static launch, and
    reload_cubin_path rebuilds the path under TRITON_CACHE_DIR. Both tests
    fake the compile result and touch no accelerator.
    """

    hw_classification = HardwareClassification.GENERIC

    _can_statically_launch = TestStaticTritonLauncherUnit._can_statically_launch

    @skipIfRocm
    def test_static_launch_takes_cubin_from_metadata_group(self):
        # Triton truncates long cache filenames, so the kernel symbol does not
        # name the binary.
        static_kernel, metadata_group = self._can_statically_launch(
            "kernel_with_a_long_name", ["kernel_with.cubin", "kernel_with.json"]
        )
        self.assertEqual(static_kernel.cubin_path, metadata_group["kernel_with.cubin"])
        self.assertEqual(static_kernel.cubin_filename, "kernel_with.cubin")

        restored = pickle.loads(pickle.dumps(static_kernel))
        self.assertIsNone(restored.cubin_path)
        self.assertEqual(restored.cubin_filename, "kernel_with.cubin")

        restored.cubin_raw = b"binary"
        result = object.__new__(StaticTritonCompileResult)
        result.kernel = restored
        result.compile_meta = {"device": 0, "device_type": "cuda"}
        with (
            tempfile.TemporaryDirectory() as cache_dir,
            mock.patch.dict(os.environ, {"TRITON_CACHE_DIR": cache_dir}),
        ):
            result.reload_cubin_path()
            self.assertEqual(
                restored.cubin_path,
                os.path.join(
                    cache_dir, triton_hash_to_path_key("ab" * 32), "kernel_with.cubin"
                ),
            )
            with open(restored.cubin_path, "rb") as f:
                self.assertEqual(f.read(), b"binary")

    @skipIfRocm
    def test_static_launch_rejects_ambiguous_metadata_group(self):
        for filenames in (["kernel.json"], ["kernel.cubin", "kernel_1.cubin"]):
            with self.subTest(filenames=filenames):
                static_kernel, _ = self._can_statically_launch("kernel", filenames)
                self.assertIsNone(static_kernel)


class StaticLauncherTestMixin:
    """Helpers for statically launching a freshly compiled kernel."""

    def setUp(self):
        super().setUp()
        self.tmp_files = []
        self.addCleanup(self._remove_tmp_files)
        if HAS_XPU_AND_TRITON:
            # The XPU static launcher needs the kernel's zebin, which triton
            # only writes out when asked for native code.
            self.addCleanup(setattr, JITFunction, "__getitem__", _orig_getitem)
            JITFunction.__getitem__ = _patched_getitem

    def _remove_tmp_files(self):
        for tmp_file in self.tmp_files:
            try:
                os.remove(tmp_file.name)
            except OSError:
                pass

    def write_cubin_to_tmp(
        self, kernel: CompiledKernel, device: str | None = None
    ) -> str:
        """
        Only used for tests where we don't have a cubin path.
        """
        if hasattr(kernel, "_cubin_path"):
            return
        # Just used by tests for now.
        # TODO: derive cubin_path from wherever triton stores the cubin file on disk.
        binary_key = ""
        dev = torch.device(device if device is not None else GPU_TYPE).type
        with tempfile.NamedTemporaryFile(mode="wb", delete=False) as tmp_file:
            if dev == "xpu":
                binary_key = "zebin"
            elif dev == "npu":
                binary_key = "npubin"
            else:
                binary_key = "hsaco" if torch.version.hip else "cubin"

            tmp_file.write(kernel.asm[binary_key])
            self.tmp_files.append(tmp_file)
            return tmp_file.name

    def _make_launcher(
        self,
        compiled_kernel: CompiledKernel,
        device: str | None = None,
    ) -> StaticallyLaunchedCudaKernel | StaticallyLaunchedXpuKernel:
        """
        Compiles a Triton kernel with the provided *args,
        writes its cubin to the temporary file, and returns the file path.
        """
        dev = torch.device(device if device is not None else GPU_TYPE).type
        cubin_file = self.write_cubin_to_tmp(compiled_kernel, device)
        compiled_kernel._cubin_path = cubin_file
        result = statically_launched_kernel_by_device(compiled_kernel, dev)
        # Test reload cubin from raw here
        old_cubin_path = result.cubin_path
        if old_cubin_path is None:
            raise AssertionError
        result.cubin_path = None
        result.reload_cubin_from_raw(old_cubin_path)
        device_interface = get_interface_for_device(dev)
        result.load_kernel(device_interface.current_device())
        return result


@instantiate_parametrized_tests
class TestStaticTritonLauncherUnitCuda(TestCase):
    """Unit tests of the CUDA/ROCm paths of CachingAutotuner and
    StaticallyLaunchedCudaKernel, split out of TestStaticTritonLauncherUnit
    and classified CUDA (CachingAutotuner itself is device-generic). Shared
    helpers stay on the unit class and are delegated by reference, so nothing
    is copied that could drift.
    """

    hw_classification = HardwareClassification.CUDA

    _global_scratch_kernel = staticmethod(
        TestStaticTritonLauncherUnit._global_scratch_kernel
    )
    _can_statically_launch = TestStaticTritonLauncherUnit._can_statically_launch

    @parametrize("retry_succeeds", [False, True])
    @unittest.skipUnless(HAS_TRITON, "requires Triton")
    @skipIfRocm
    def test_tensor_memory_autotuner_retries_without_pipelining(self, retry_succeeds):
        config = triton.Config({"NUM_STAGES": 3}, num_stages=3)
        compile_meta = {
            "device": 0,
            "device_type": "cuda",
            "signature": {0: "*fp32"},
            "constants": {},
        }
        inductor_meta = {"grid_type": "FixedGrid", "fixed_grid": [1, 1, 1]}
        impl = mock.Mock()
        impl._load_kernel.return_value = (1, 2, 3, 4)

        def compile_config(cfg):
            tmem_size = 512 if retry_succeeds and cfg.num_stages == 1 else 513
            kernel, _ = self._can_statically_launch(
                "tmem_kernel", ["tmem_kernel.cubin"], tmem_size=tmem_size
            )
            self.assertIsInstance(kernel, StaticallyLaunchedCudaKernel)
            kernel.C_impl = impl
            return StaticTritonCompileResult(kernel, cfg, compile_meta, inductor_meta)

        autotuner = object.__new__(CachingAutotuner)
        autotuner.configs = [config]
        autotuner.compile_results = []
        autotuner.launchers = []
        autotuner.inductor_meta = inductor_meta
        autotuner.device_props = SimpleNamespace(type="cuda", index=0)
        autotuner._precompile_config = mock.Mock(side_effect=compile_config)
        autotuner._ensure_kernel_loaded = mock.Mock()
        autotuner.get_device_interface = mock.Mock()
        autotuner._precompile_worker()
        self.assertIsInstance(autotuner.compile_results[0], StaticTritonCompileResult)
        impl._load_kernel.assert_not_called()
        with mock.patch(
            "torch._dynamo.device_interface.DeviceGuard", return_value=nullcontext()
        ):
            if retry_succeeds:
                autotuner._make_launchers()
                self.assertEqual(len(autotuner.launchers), 1)
                impl._load_kernel.assert_called_once()
            else:
                with self.assertRaises(OutOfResources) as error:
                    autotuner._make_launchers()
                self.assertEqual(error.exception.args, (513, 512, "tensor memory"))
                self.assertEqual(autotuner.launchers, [])
                impl._load_kernel.assert_not_called()
        self.assertEqual(autotuner._precompile_config.call_count, 2)
        retried_config = autotuner._precompile_config.call_args.args[0]
        self.assertEqual(retried_config.num_stages, 1)
        self.assertEqual(retried_config.kwargs["NUM_STAGES"], 1)

    @skipIfRocm
    def test_global_scratch_allocation(self):
        kernel = self._global_scratch_kernel()
        scratch = SimpleNamespace(data_ptr=lambda: 2)
        alloc_fn = mock.Mock(return_value=scratch)
        launch_kernel = mock.Mock()
        kernel.C_impl = SimpleNamespace(_launch_kernel=launch_kernel)

        allocator_var = SimpleNamespace(get=lambda: alloc_fn)
        with mock.patch(
            "torch._inductor.runtime.static_triton_launcher._triton_allocator_var",
            return_value=allocator_var,
        ):
            kernel.run(2, 3, 1, 4, 5)

        alloc_fn.assert_called_once_with(192, 16, 4)
        launch_kernel.assert_called_once_with(1, 2, 3, 1, 4, 0, "OO", (5, scratch), 4)

    @skipIfRocm
    def test_fast_launcher_rejects_global_scratch(self):
        import types

        kernel = self._global_scratch_kernel()

        def launcher_body(grid_0, grid_1, grid_2, stream, *args):
            runner(grid_0, grid_1, grid_2, stream, *args)  # noqa: F821

        launcher = types.FunctionType(
            launcher_body.__code__, {"runner": kernel.run}, "launcher"
        )
        launcher._is_static = True
        autotuner = object.__new__(CachingAutotuner)
        autotuner.inductor_meta = {"use_fast_triton_launcher": True}
        autotuner.device_props = SimpleNamespace(type="cuda")
        with mock.patch("torch._C._FastCudaLauncher", create=True) as fast_launcher:
            self.assertIsNone(autotuner._build_fast_launcher(launcher))
        fast_launcher.assert_not_called()

    @unittest.skipUnless(torch.version.hip, "ROCm only")
    def test_rocm_rejects_global_scratch(self):
        with self.assertRaisesRegex(
            NotImplementedError, "Global scratch not yet supported"
        ):
            self._global_scratch_kernel()


class TestStaticTritonLauncher(StaticLauncherTestMixin, TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    def setUp(self):
        # has_triton() is process-wide: another backend's Triton support must
        # not let a device without Triton run these compile-on-device cases.
        # Skip ahead of super() so the mixin's XPU JITFunction patch is not
        # applied to a test that will not launch anything.
        if not has_triton_for_device(self.device_type):
            self.skipTest(f"requires Triton on {self.device_type}")
        if not is_registered_static_launch_device(self.device_type):
            self.skipTest(f"no static launcher registered for {self.device_type}")
        super().setUp()

    def test_basic(self, device):
        """Verify the device-generic static launcher handles tensor + scalar args.

        Compiles a simple kernel, wraps it in the device's static launcher via
        _make_launcher, then invokes it through that launcher's C entry point
        (_StaticCudaLauncher/_StaticXpuLauncher) and checks the output tensor
        has the expected value.
        """

        @triton.jit
        def simple_kernel(arg0, arg1):
            x = tl.load(arg0)
            y = arg1
            tl.store(arg0, x + y)

        arg0 = torch.zeros(1, dtype=torch.int32, device=device)
        arg1 = 5
        args = (arg0, arg1)
        compiled_kernel = simple_kernel[(1,)](*args)
        launcher = self._make_launcher(compiled_kernel, device)
        self.assertEqual(arg0, torch.tensor([5], dtype=torch.int32, device=device))
        self.assertEqual(launcher.arg_tys, "Oi")
        new_arg0 = torch.zeros(1, dtype=torch.int32, device=device)
        device_interface = get_interface_for_device(torch.device(device).type)
        stream = device_interface.get_raw_stream(device_interface.current_device())

        launcher.run(1, 1, 1, stream, new_arg0, arg1)
        self.assertEqual(new_arg0, arg0)

    # I wish I could macro all int types this into a single unit test on a loop, but
    # 1. variables aren't allowed as type annotations in python
    # 2. triton relies on inspect.get_source to get the type annotations
    # so I can't even use exec() to generate the test cases.
    # So we'll just make a few kernels by hand
    def test_unsigned_integers(self, device):
        @triton.jit
        def unsigned_integers(
            arg0, arg1: tl.uint8, arg2: tl.uint16, arg3: tl.uint32, arg4: tl.uint64
        ):
            x = tl.load(arg0)
            y = arg1 + arg2 + arg3 + arg4
            tl.store(arg0, x + y)

        arg0 = torch.zeros(1, dtype=torch.uint64, device=device)
        # Using small numbers creates a Literal type which triton treats as a constant
        args = (arg0, 50, 50, 50, 50)

        compiled_kernel = unsigned_integers[1,](*args)
        launcher = self._make_launcher(compiled_kernel, device)
        self.assertEqual(arg0, torch.tensor([200], dtype=torch.uint64, device=device))
        self.assertEqual(launcher.arg_tys, "OBHIK")
        new_arg0 = torch.zeros(1, dtype=torch.uint64, device=device)
        device_interface = get_interface_for_device(torch.device(device).type)
        stream = device_interface.get_raw_stream(device_interface.current_device())
        launcher.run(1, 1, 1, stream, new_arg0, 50, 50, 50, 50)
        self.assertEqual(new_arg0, arg0)

    def test_signed_integers(self, device):
        @triton.jit
        def signed_integers(
            arg0, arg1: tl.int8, arg2: tl.int16, arg3: tl.int32, arg4: tl.int64
        ):
            x = tl.load(arg0)
            y = arg1 + arg2 + arg3 + arg4
            tl.store(arg0, x + y)

        arg0 = torch.zeros(1, dtype=torch.int64, device=device)
        # Using small numbers creates a Literal type which triton treats as a constant
        args = (arg0, 50, 50, 50, 50)

        compiled_kernel = signed_integers[1,](*args)
        launcher = self._make_launcher(compiled_kernel, device)
        self.assertEqual(arg0, torch.tensor([200], dtype=torch.int64, device=device))
        self.assertEqual(launcher.arg_tys, "Obhil")
        new_arg0 = torch.zeros(1, dtype=torch.int64, device=device)
        device_interface = get_interface_for_device(torch.device(device).type)
        stream = device_interface.get_raw_stream(device_interface.current_device())
        launcher.run(1, 1, 1, stream, new_arg0, 50, 50, 50, 50)
        self.assertEqual(new_arg0, arg0)

    def test_float_scalars(self, device):
        @triton.jit
        def floats(arg0, arg1: tl.float16, arg2: tl.float32, arg3: tl.float64):
            x = tl.load(arg0)
            y = arg1 + arg2 + arg3
            tl.store(arg0, x + y)

        # Just above the fp16 midpoint between 1.0 and 1.0 + 2**-10. Triton
        # rounds this directly from fp64 to fp16; narrowing through fp32 first
        # incorrectly rounds it down to 1.0.
        scalar = float.fromhex("0x1.0020000000001p+0")
        arg0 = torch.zeros(1, dtype=torch.float64, device=device)
        compiled_kernel = floats[(1,)](arg0, scalar, 1.0, 1.0)
        launcher = self._make_launcher(compiled_kernel, device)
        self.assertEqual(
            arg0,
            torch.tensor([3.0 + 2**-10], dtype=torch.float64, device=device),
        )
        self.assertEqual(launcher.arg_tys, "Oefd")

        new_arg0 = torch.zeros(1, dtype=torch.float64, device=device)
        device_interface = get_interface_for_device(torch.device(device).type)
        stream = device_interface.get_raw_stream(device_interface.current_device())
        launcher.run(1, 1, 1, stream, new_arg0, scalar, 1.0, 1.0)
        self.assertEqual(new_arg0, arg0)

        with self.assertRaisesRegex(OverflowError, "too large to pack"):
            launcher.run(1, 1, 1, stream, new_arg0, 65520.0, 0.0, 0.0)

    @skipCUDAIfRocm
    @skipCUDAIf(not SM80OrLater, "uses bfloat16 which requires SM >= 80")
    def test_bfloat16_scalar(self, device):
        @triton.jit
        def bfloat16(arg0, arg1: tl.bfloat16, arg2: tl.float32, arg3: tl.float64):
            x = tl.load(arg0)
            y = arg1 + arg2 + arg3
            tl.store(arg0, x + y)

        # Triton's launcher truncates the fp32 representation to bf16. A
        # round-to-nearest conversion would instead produce 1.0078125.
        scalar = float.fromhex("0x1.018p+0")
        arg0 = torch.zeros(1, dtype=torch.float64, device=device)
        compiled_kernel = bfloat16[(1,)](arg0, scalar, 1.0, 1.0)
        launcher = self._make_launcher(compiled_kernel, device)
        self.assertEqual(arg0, torch.tensor([3.0], dtype=torch.float64, device=device))
        self.assertEqual(launcher.arg_tys, "Oyfd")

        new_arg0 = torch.zeros(1, dtype=torch.float64, device=device)
        device_interface = get_interface_for_device(torch.device(device).type)
        stream = device_interface.get_raw_stream(device_interface.current_device())
        launcher.run(1, 1, 1, stream, new_arg0, scalar, 1.0, 1.0)
        self.assertEqual(new_arg0, arg0)

        new_arg0.zero_()
        launcher.run(1, 1, 1, stream, new_arg0, 1e300, 0.0, 0.0)
        self.assertEqual(
            new_arg0,
            torch.tensor([float("inf")], dtype=torch.float64, device=device),
        )

    def test_basic_1arg(self, device):
        @triton.jit
        def simple_kernel_1_arg(arg0):
            x = tl.load(arg0)
            tl.store(arg0, x + 1)

        arg0 = torch.zeros(1, dtype=torch.int32, device=device)
        compiled_kernel = simple_kernel_1_arg[1,](arg0)
        launcher = self._make_launcher(compiled_kernel, device)
        self.assertEqual(arg0, torch.tensor([1], dtype=torch.int32, device=device))
        self.assertEqual(launcher.arg_tys, "O")
        new_arg0 = torch.zeros(1, dtype=torch.int32, device=device)
        device_interface = get_interface_for_device(torch.device(device).type)
        stream = device_interface.get_raw_stream(device_interface.current_device())

        launcher.run(
            1,
            1,
            1,
            stream,
            new_arg0,
        )
        self.assertEqual(new_arg0, arg0)

    def test_tensor_arg_consumes_skip_next_torch_function(self, device):
        @triton.jit
        def add_one(arg0):
            tl.store(arg0, tl.load(arg0) + 1)

        arg0 = torch.zeros(1, dtype=torch.int32, device=device)
        launcher = self._make_launcher(add_one[1,](arg0), device)
        device_interface = get_interface_for_device(torch.device(device).type)
        stream = device_interface.get_raw_stream(device_interface.current_device())
        # Raises if the launch does not consume the skip-next flag, as
        # Tensor.data_ptr() does.
        torch._C._skip_one_hop_torch_function(
            launcher.run, None, (1, 1, 1, stream, arg0), None
        )
        self.assertEqual(arg0, torch.tensor([2], dtype=torch.int32, device=device))

    def test_raising_data_ptr_propagates(self, device):
        @triton.jit
        def add_one(arg0):
            tl.store(arg0, tl.load(arg0) + 1)

        class RaisingDataPtr(torch.Tensor):
            def data_ptr(self):
                raise ValueError("no data_ptr")

        arg0 = torch.zeros(1, dtype=torch.int32, device=device)
        launcher = self._make_launcher(add_one[1,](arg0), device)
        device_interface = get_interface_for_device(torch.device(device).type)
        stream = device_interface.get_raw_stream(device_interface.current_device())
        with self.assertRaisesRegex(ValueError, "no data_ptr"):
            launcher.run(1, 1, 1, stream, arg0.as_subclass(RaisingDataPtr))

    def test_constexpr(self, device):
        # Constexprs are compiled directly into the cubin file,
        # so we never need to pass it to StaticCudaLauncher.

        @triton.jit
        def kernel_constexpr(arg0, CONSTANT: tl.constexpr):
            x = tl.load(arg0)
            tl.store(arg0, x + CONSTANT)

        # Can't use make_launcher because constexpr needs to be constant
        arg0 = torch.zeros(1, dtype=torch.int32, device=device)
        compiled_kernel = kernel_constexpr[(1,)](arg0, CONSTANT=5)
        launcher = self._make_launcher(compiled_kernel, device)

        self.assertEqual(arg0, torch.tensor([5], dtype=torch.int32, device=device))
        self.assertEqual(launcher.arg_tys, "O")
        new_arg0 = torch.zeros(1, dtype=torch.int32, device=device)
        device_interface = get_interface_for_device(torch.device(device).type)
        stream = device_interface.get_raw_stream(device_interface.current_device())
        launcher.run(
            1,
            1,
            1,
            stream,
            new_arg0,
        )
        self.assertEqual(new_arg0, arg0)

    def test_implied_constant(self, device):
        """xnumel is unused in this kernel, but isn't explicitly marked as a constexpr"""

        # This kernel was generated by inductor so it has a bunch of unused arguments. We don't change it
        @triton.jit
        def triton_red_fused_any_isinf_0(
            in_ptr0,
            out_ptr0,
            xnumel,
            r0_numel,
            XBLOCK: tl.constexpr,
            R0_BLOCK: tl.constexpr,
        ):
            xnumel = 1  # noqa: F841
            rnumel = r0_numel  # noqa: F841
            RBLOCK: tl.constexpr = R0_BLOCK  # noqa: F841
            xoffset = tl.program_id(0) * XBLOCK
            xindex = xoffset + tl.arange(0, XBLOCK)[:, None]  # noqa: F841
            xmask = tl.full([XBLOCK, R0_BLOCK], True, tl.int1)  # noqa: F841
            r0_base = tl.arange(0, R0_BLOCK)[None, :]
            rbase = r0_base  # noqa: F841
            _tmp3 = tl.full([XBLOCK, R0_BLOCK], False, tl.int1)
            for r0_offset in range(0, r0_numel, R0_BLOCK):
                r0_index = r0_offset + r0_base
                r0_mask = r0_index < r0_numel
                roffset = r0_offset  # noqa: F841
                rindex = r0_index  # noqa: F841
                r0_0 = r0_index
                tmp0 = tl.load(
                    in_ptr0 + (r0_0), r0_mask, eviction_policy="evict_first", other=0.0
                )
                tmp1 = libdevice.isinf(tmp0).to(tl.int1)
                tmp2 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
                tmp4 = _tmp3 | tmp2
                _tmp3 = tl.where(r0_mask, tmp4, _tmp3)
            tmp3 = triton_helpers.any(_tmp3.to(tl.int8), 1)[:, None].to(tl.int1)
            tl.store(out_ptr0 + (tl.full([XBLOCK, 1], 0, tl.int32)), tmp3, None)

        arg0 = torch.tensor([0.0, 0.5, float("inf"), 5], device=device)
        arg1 = torch.tensor([False], device=device)
        arg2 = torch.tensor([False], device=device)
        compiled_kernel = triton_red_fused_any_isinf_0[1,](
            arg0, arg1, 1, 128, XBLOCK=1, R0_BLOCK=1
        )
        launcher = self._make_launcher(compiled_kernel, device)

        device_interface = get_interface_for_device(torch.device(device).type)
        stream = device_interface.get_raw_stream(device_interface.current_device())
        # Don't pass in xnumel, as it is a constant
        launcher.run(1, 1, 1, stream, arg0, arg2, 128)
        self.assertEqual(arg1, arg2)

    def test_kernel_no_args(self, device):
        # Just an easy way to test incompatible number of arguments
        @triton.jit
        def kernel_no_op():
            pass

        compiled_kernel = kernel_no_op[(1,)]()
        launcher = self._make_launcher(compiled_kernel, device)
        device_interface = get_interface_for_device(torch.device(device).type)
        stream = device_interface.get_raw_stream(device_interface.current_device())
        launcher.run(1, 1, 1, stream)

    def test_high_shared_mem(self, device):
        @triton.jit
        def simple_kernel(arg0, arg1):
            x = tl.load(arg0)
            y = arg1
            tl.store(arg0, x + y)

        arg0 = torch.zeros(1, dtype=torch.int32, device=device)
        arg1 = 5
        args = (arg0, arg1)
        compiled_kernel = simple_kernel[(1,)](*args)
        # Allocate 50 KB without adding a local-accessor kernel parameter. On
        # XPU this exercises the static shared-memory argument-count path.
        compiled_kernel.shared = 50000
        launcher = self._make_launcher(compiled_kernel, device)
        self.assertEqual(arg0, torch.tensor([5], dtype=torch.int32, device=device))
        self.assertEqual(launcher.arg_tys, "Oi")
        new_arg0 = torch.zeros(1, dtype=torch.int32, device=device)
        device_interface = get_interface_for_device(torch.device(device).type)
        stream = device_interface.get_raw_stream(device_interface.current_device())
        launcher.slow_launch_kernel = True
        launcher.run(1, 1, 1, stream, new_arg0, arg1)
        self.assertEqual(new_arg0, arg0)

    def test_too_high_shared_mem(self, device):
        @triton.jit
        def simple_kernel(arg0, arg1):
            x = tl.load(arg0)
            y = arg1
            tl.store(arg0, x + y)

        arg0 = torch.zeros(1, dtype=torch.int32, device=device)
        arg1 = 5
        args = (arg0, arg1)
        compiled_kernel = simple_kernel[(1,)](*args)
        # Allocate too much shared memory
        compiled_kernel.shared = 99999999
        self.assertRaisesRegex(
            torch.OutOfMemoryError,
            r"out of resource: simple_kernel Required: 99999999 Hardware limit:\s*\d+",
            lambda: self._make_launcher(compiled_kernel, device),
        )

    def test_kernel_empty_tensor(self, device):
        # Triton kernel generated by torch.compile of the following:
        # @torch.compile()
        # def foo(x, y):
        #   return torch.cat(((x * 4), y + 10))

        # Running with example input:
        # torch._dynamo.decorators.mark_unbacked(t, 0)
        # x = torch.rand(0, device=device)
        # y = torch.rand(20, device=device)

        @triton.jit
        def triton_poi_fused_cat_0(
            in_ptr0, in_ptr1, out_ptr0, ks0, xnumel, XBLOCK: tl.constexpr
        ):
            xoffset = tl.program_id(0).to(tl.int64) * XBLOCK
            xindex = xoffset + tl.arange(0, XBLOCK)[:].to(tl.int64)
            xmask = xindex < xnumel
            x0 = xindex
            tmp0 = x0
            tmp3 = ks0
            tmp4 = tmp0 < tmp3
            tmp5 = tl.load(
                in_ptr0 + (x0), xmask & tmp4, eviction_policy="evict_last", other=0.0
            )
            tmp6 = 4.0
            tmp7 = tmp5 * tmp6
            tmp8 = tl.full(tmp7.shape, 0.0, tmp7.dtype)
            tmp9 = tl.where(tmp4, tmp7, tmp8)
            tmp10 = tmp0 >= tmp3
            tmp13 = tl.load(
                in_ptr1 + (x0 + ((-1) * ks0)),
                xmask & tmp10,
                eviction_policy="evict_last",
                other=0.0,
            )
            tmp14 = 10.0
            tmp15 = tmp13 + tmp14
            tmp16 = tl.full(tmp15.shape, 0.0, tmp15.dtype)
            tmp17 = tl.where(tmp10, tmp15, tmp16)
            tmp18 = tl.where(tmp4, tmp9, tmp17)
            tl.store(out_ptr0 + (x0), tmp18, xmask)

        arg0 = 0
        arg1 = torch.randn(0, device=device)
        arg2 = torch.randn(20, device=device)
        buf0 = torch.empty(20, device=device)
        buf1 = torch.empty(20, device=device)
        xnumel = 20 + arg0
        compiled_kernel = triton_poi_fused_cat_0[(1,)](
            arg1, arg2, buf0, arg0, xnumel, XBLOCK=32
        )
        launcher = self._make_launcher(compiled_kernel, device)

        device_interface = get_interface_for_device(torch.device(device).type)
        stream = device_interface.get_raw_stream(device_interface.current_device())

        launcher.run(1, 1, 1, stream, arg1, arg2, buf1, arg0, xnumel)
        self.assertEqual(buf0, buf1)

    def test_kernel_many_args(self, device):
        N = 200
        # Make 200 arguments
        args = [f"arg_{i}" for i in range(N)]
        decl = ", ".join(args)
        sums = [f"    total += arg_{i}" for i in range(N)]
        sums_str = "\n".join(sums)

        template = f"""
from torch._inductor.runtime.triton_compat import tl, triton
@triton.jit
def kernel_many_args(out_tensor, {decl}):
    out = tl.load(out_tensor)
    total = out
{sums_str}
    tl.store(out_tensor, total)
        """

        result = PyCodeCache.load(template.lstrip())

        kernel_args = tuple(random.random() for _ in range(N))
        buf0 = torch.zeros(1, device=device)
        compiled_kernel = result.kernel_many_args[1,](buf0, *kernel_args)
        launcher = self._make_launcher(compiled_kernel, device)
        device_interface = get_interface_for_device(torch.device(device).type)
        stream = device_interface.get_raw_stream(device_interface.current_device())
        buf1 = torch.zeros(1, device=device)
        launcher.run(1, 1, 1, stream, buf1, *kernel_args)
        self.assertEqual(buf0, buf1)

    @skipXPUIf(True, "Tests CUDA graph capture")
    def test_finalize_during_cuda_graph_capture_defers_unload(self, device):
        """
        Finalizing static kernels while a CUDA graph is being captured must not
        unload their modules then: cuModuleUnload fails during capture and
        invalidates it. The modules are unloaded once the capture ends.
        """

        @triton.jit
        def add_value(ptr, VALUE: tl.constexpr):
            tl.store(ptr, tl.load(ptr) + VALUE)

        buf = torch.zeros(1, device=device)
        launchers = [
            self._make_launcher(add_value[(1,)](buf, VALUE=value), device)
            for value in (1, 2)
        ]
        modules = [launcher.module for launcher in launchers]
        real_unload = launchers[0].C_impl._unload_kernel
        unloaded = []

        def unload(mod):
            unloaded.append(mod)
            real_unload(mod)

        for launcher in launchers:
            launcher.C_impl = SimpleNamespace(_unload_kernel=unload)
        del launcher

        x = torch.zeros(8, device=device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, capture_error_mode="thread_local"):
            launchers.clear()
            unloaded_during_capture = list(unloaded)
            y = x + 1
        graph.replay()

        self.assertEqual(y, x + 1)
        self.assertEqual(unloaded_during_capture, [])
        self.assertEqual(sorted(unloaded), sorted(modules))


class TestStaticTritonLauncherCudaOversized(StaticLauncherTestMixin, TestCase):
    """Oversized shared-memory handling is a CUDA-family feature:
    `_oversized_shared_mem_limits()` reads `torch.cuda.get_device_properties`,
    so these compile-on-device cases are CUDA-only and live outside the
    ACCELERATOR class instead of being skip-guarded into it."""

    hw_classification = HardwareClassification.CUDA

    def setUp(self):
        # PYTORCH_TESTING_DEVICE_FOR_CUSTOM re-adds matching device bases
        # after only_for is applied, so this class can still get a
        # PrivateUse1 variant; its tests exercise CUDA launcher limits.
        if self.device_type != "cuda":
            self.skipTest("CUDA-only oversized shared memory limits")
        if not has_triton_for_device(self.device_type):
            self.skipTest(f"requires Triton on {self.device_type}")
        super().setUp()

    @skipIfRocm
    def test_oversized_shared_mem(self, device):
        # Triton compiles against the oversized limit, so the static launcher
        # must load kernels between the opt-in and oversized limits too.
        opt_in, _ = _oversized_shared_mem_limits()

        @triton.jit
        def simple_kernel(arg0, arg1):
            x = tl.load(arg0)
            y = arg1
            tl.store(arg0, x + y)

        arg0 = torch.zeros(1, dtype=torch.int32, device=device)
        arg1 = 5
        compiled_kernel = simple_kernel[(1,)](arg0, arg1)
        compiled_kernel.shared = opt_in + 16384
        launcher = self._make_launcher(compiled_kernel, device)
        new_arg0 = torch.zeros(1, dtype=torch.int32, device=device)
        device_interface = get_interface_for_device(torch.device(device).type)
        stream = device_interface.get_raw_stream(device_interface.current_device())
        launcher.slow_launch_kernel = True
        launcher.run(1, 1, 1, stream, new_arg0, arg1)
        self.assertEqual(new_arg0, arg0)

    @skipIfRocm
    def test_too_high_oversized_shared_mem(self, device):
        # Above the oversized limit the static launcher must still refuse the
        # kernel. This is a separate test because Triton returns the cached
        # CompiledKernel on a second launch, and _make_launcher cannot reuse it.
        _, oversized = _oversized_shared_mem_limits()

        @triton.jit
        def simple_kernel(arg0, arg1):
            x = tl.load(arg0)
            y = arg1
            tl.store(arg0, x + y)

        arg0 = torch.zeros(1, dtype=torch.int32, device=device)
        compiled_kernel = simple_kernel[(1,)](arg0, 5)
        compiled_kernel.shared = oversized + 4
        self.assertRaisesRegex(
            RuntimeError,
            f"out of resource: simple_kernel Required: {oversized + 4} "
            rf"Hardware limit:\s*{oversized}",
            lambda: self._make_launcher(compiled_kernel, device),
        )


@requires_gpu_and_triton
class TestStaticTritonLauncherXpuOnly(StaticLauncherTestMixin, TestCase):
    hw_classification = HardwareClassification.XPU

    @unittest.skipUnless(HAS_XPU_AND_TRITON, "XPU only")
    def test_xpu_n_spills_reported_per_lane(self):
        # Inductor's spill thresholds are calibrated on the CUDA/HIP unit,
        # dword-equivalents per lane, while Level Zero reports spill memory in
        # bytes per hardware thread. The static launcher normalizes the same way
        # the triton driver does (intel/intel-xpu-backend-for-triton#7950), so
        # the two must report the same number for the same binary.
        @triton.jit
        def spilling_kernel(z, BLOCK: tl.constexpr):
            off = tl.arange(0, BLOCK)
            a = tl.load(z + off)
            result = tl.sum(a, axis=0, keep_dims=True)
            tl.store(z + off, a + result)

        BLOCK = 1024 * 8
        z = torch.empty(BLOCK, dtype=torch.int32, device=GPU_TYPE)
        compiled_kernel = spilling_kernel[(1,)](z, BLOCK=BLOCK, num_warps=2)
        launcher = self._make_launcher(compiled_kernel)

        if compiled_kernel.n_spills == 0:
            raise unittest.SkipTest("fixture no longer spills on this IGC version")
        self.assertEqual(launcher.n_spills, compiled_kernel.n_spills)

    @unittest.skipUnless(HAS_XPU_AND_TRITON, "XPU only")
    def test_xpu_kernel_arg_count_mismatch(self):
        @triton.jit
        def simple_kernel(arg0):
            tl.store(arg0, 1)

        arg0 = torch.zeros(1, dtype=torch.int32, device=GPU_TYPE)
        compiled_kernel = simple_kernel[(1,)](arg0)
        launcher = self._make_launcher(compiled_kernel)
        device_interface = get_interface_for_device(GPU_TYPE)
        stream = device_interface.get_raw_stream(device_interface.current_device())

        with self.assertRaisesRegex(RuntimeError, "Kernel argument count mismatch"):
            launcher.C_impl._launch_kernel(
                launcher.function,
                1,
                1,
                1,
                launcher.num_warps,
                launcher.shared,
                f"{launcher.arg_tys}i",
                (arg0, 0),
                stream,
            )

    @unittest.skipUnless(HAS_XPU_AND_TRITON, "XPU only")
    def test_xpu_close_releases_kernel_capsule(self):
        # _load_kernel must hand over its only capsule reference. An extra one
        # keeps the capsule alive for the process lifetime, so its destructor
        # never runs and neither close() nor the autotuner's launcher release
        # frees the kernel and its Level Zero module.
        @triton.jit
        def simple_kernel(arg0):
            tl.store(arg0, 1)

        arg0 = torch.zeros(1, dtype=torch.int32, device=GPU_TYPE)
        compiled_kernel = simple_kernel[(1,)](arg0)
        launcher = self._make_launcher(compiled_kernel)
        function = launcher.function

        # An object held by exactly one name, so the comparison does not depend
        # on whether getrefcount counts its own argument reference.
        throwaway = object()
        baseline = sys.getrefcount(throwaway)
        self.assertEqual(
            sys.getrefcount(function),
            baseline + 1,
            "the launcher attribute must be the only reference besides ours",
        )
        launcher.close()
        self.assertEqual(
            sys.getrefcount(function), baseline, "close() did not drop the capsule"
        )

    @unittest.skipUnless(HAS_XPU_AND_TRITON, "XPU only")
    def test_xpu_load_kernel_unknown_name_raises(self):
        # zeKernelCreate failing is the one load error path reachable from
        # python. Whether the module was freed on the way out is not observable
        # from python, so this only pins down that the failure surfaces as an
        # exception; it passes without the fix too.
        @triton.jit
        def simple_kernel(arg0):
            tl.store(arg0, 1)

        arg0 = torch.zeros(1, dtype=torch.int32, device=GPU_TYPE)
        compiled_kernel = simple_kernel[(1,)](arg0)
        cubin_file = self.write_cubin_to_tmp(compiled_kernel)
        device_interface = get_interface_for_device(GPU_TYPE)
        from torch._C import _StaticXpuLauncher

        with self.assertRaisesRegex(RuntimeError, "L0 runtime error"):
            _StaticXpuLauncher._load_kernel(
                cubin_file, "no_such_kernel", 0, device_interface.current_device()
            )

    @unittest.skipUnless(HAS_XPU_AND_TRITON, "XPU only")
    def test_xpu_load_kernel_invalid_device_raises(self):
        @triton.jit
        def simple_kernel(arg0):
            tl.store(arg0, 1)

        arg0 = torch.zeros(1, dtype=torch.int32, device=GPU_TYPE)
        compiled_kernel = simple_kernel[(1,)](arg0)
        cubin_file = self.write_cubin_to_tmp(compiled_kernel)
        from torch._C import _StaticXpuLauncher

        # 256 wraps to device 0 if narrowed before the range check.
        for invalid_device in (-1, 256):
            with self.subTest(device=invalid_device):
                with self.assertRaisesRegex(
                    RuntimeError, "device index is out of range"
                ):
                    _StaticXpuLauncher._load_kernel(
                        cubin_file, "simple_kernel", 99999999, invalid_device
                    )

    @unittest.skipUnless(HAS_XPU_AND_TRITON, "XPU only")
    def test_xpu_shared_mem_limit(self):
        @triton.jit
        def simple_kernel(arg0):
            tl.store(arg0, 1)

        arg0 = torch.zeros(1, dtype=torch.int32, device=GPU_TYPE)
        compiled_kernel = simple_kernel[(1,)](arg0)
        cubin_file = self.write_cubin_to_tmp(compiled_kernel)
        device = get_interface_for_device(GPU_TYPE).current_device()
        limit = torch.xpu.get_device_properties(device).local_mem_size
        from torch._C import _StaticXpuLauncher

        _StaticXpuLauncher._load_kernel(cubin_file, "simple_kernel", limit, device)
        with self.assertRaisesRegex(
            torch.OutOfMemoryError,
            rf"out of resource: simple_kernel Required: {limit + 1} Hardware limit:\s*{limit}",
        ):
            _StaticXpuLauncher._load_kernel(
                cubin_file, "simple_kernel", limit + 1, device
            )

    @unittest.skipUnless(HAS_XPU_AND_TRITON, "XPU only")
    def test_xpu_non_default_warp_size(self):
        # The work-group size is num_warps times the kernel's compiled SIMD
        # width; the kernel also declares its required work-group size, so
        # launching a SIMD16 kernel at the default width of 32 fails.
        @triton.jit
        def arange_kernel(out, BLOCK: tl.constexpr):
            off = tl.arange(0, BLOCK)
            tl.store(out + off, off)

        num_warps, warp_size = 4, 16
        BLOCK = num_warps * warp_size
        out = torch.zeros(BLOCK, dtype=torch.int32, device=GPU_TYPE)
        compiled_kernel = arange_kernel[(1,)](
            out, BLOCK=BLOCK, num_warps=num_warps, warp_size=warp_size
        )
        self.assertEqual(compiled_kernel.metadata.threads_per_warp, warp_size)
        launcher = self._make_launcher(compiled_kernel)
        new_out = torch.zeros_like(out)
        device_interface = get_interface_for_device(GPU_TYPE)
        stream = device_interface.get_raw_stream(device_interface.current_device())
        launcher.run(1, 1, 1, stream, new_out)
        self.assertEqual(new_out, out)

    @unittest.skipUnless(HAS_XPU_AND_TRITON, "XPU only")
    def test_xpu_launch_rejects_non_kernel_capsule(self):
        @triton.jit
        def simple_kernel(arg0):
            tl.store(arg0, 1)

        arg0 = torch.zeros(1, dtype=torch.int32, device=GPU_TYPE)
        compiled_kernel = simple_kernel[(1,)](arg0)
        launcher = self._make_launcher(compiled_kernel)
        device_interface = get_interface_for_device(GPU_TYPE)
        stream = device_interface.get_raw_stream(device_interface.current_device())

        with self.assertRaisesRegex(ValueError, "PyCapsule"):
            launcher.C_impl._launch_kernel(
                None,
                1,
                1,
                1,
                launcher.num_warps,
                launcher.shared,
                launcher.arg_tys,
                (arg0,),
                stream,
            )


class _StaticTritonCompileResultMixin:
    """Shared setUp for the static Triton compile-result classes.

    The device gates skip before super().setUp(): tearDown never runs when
    setUp raises SkipTest, so skipping after the base setUp would leak the
    Dynamo trace_log handler and the sparse-invariant flag it enables. The
    config patch goes through enterContext, whose cleanup runs regardless.
    """

    def setUp(self):
        if not has_triton_for_device(self.device_type):
            self.skipTest(f"requires Triton on {self.device_type}")
        # instantiate_device_type_tests renames each test with a device
        # suffix (e.g. ..._cuda), so the exemption has to match on prefix.
        if not self._testMethodName.startswith("test_disable_static_triton_launcher"):
            # Without this gate strict_static_triton_launcher below would make
            # unregistered devices raise instead of skip.
            if not is_registered_static_launch_device(self.device_type):
                self.skipTest(f"no static launcher registered for {self.device_type}")
        super().setUp()
        config_patch = torch._inductor.config.patch(
            {"use_static_triton_launcher": True, "strict_static_triton_launcher": True}
        )
        self.enterContext(config_patch)


class TestStaticTritonCompileResult(_StaticTritonCompileResultMixin, TestCase):
    """
    Tests the static Triton launcher with torch.compile()
    """

    hw_classification = HardwareClassification.ACCELERATOR

    def test_basic_compile(self, device):
        @torch.compile
        def foo(x, y):
            return x + y

        x = torch.randn(10, device=device)
        y = torch.randn(10, device=device)
        self.assertEqual(foo(x, y), x + y)

    # The error gets raised on a worker, so we want to not use a separate process
    @torch._inductor.config.patch("compile_threads", 1)
    def test_incompatible_code(self, device):
        # User defined triton kernel
        @triton.jit
        def custom_kernel(arg_0, arg_1):
            x = tl.load(arg_0)
            y = arg_1
            tl.store(arg_0, x + y)

        @torch.compile
        def foo(x):
            custom_kernel[1,](x, 5)
            return x

        x = torch.randn(1, device=device)
        self.assertRaisesRegex(
            torch._inductor.exc.InductorError,
            "CannotStaticallyLaunchKernel: User defined triton kernel",
            lambda: foo(x),
        )

    # The error gets raised on a worker, so we want to not use a separate process
    @torch._inductor.config.patch(
        {"compile_threads": 1, "static_launch_user_defined_triton_kernels": True}
    )
    def test_static_launch_user_defined_triton_kernels(self, device):
        # User defined triton kernel
        @triton.jit
        def custom_kernel(arg_0, arg_1):
            x = tl.load(arg_0)
            y = arg_1
            tl.store(arg_0, x + y)

        @torch.compile
        def foo(x):
            custom_kernel[1,](x, 5)
            return x

        x = torch.randn(1, device=device)
        x2 = x.clone().detach_()
        self.assertEqual(foo(x), x2 + 5)

    # XPU never ran this test pre-refactor (skipIfXpu since the test was
    # added); keeping it excluded there until the error path is verified.
    @skipXPUIf(True, "fail-fast dtype check is not yet verified on XPU")
    @torch._inductor.config.patch({"compile_threads": 1, "fx_graph_cache": False})
    def test_custom_op_bad_fake_dtype_fails_fast(self, device):
        namespace = f"test_static_launcher_dtype_validation_{random.randint(0, 2**32)}"

        @torch.library.custom_op(f"{namespace}::bad_meta_mul", mutates_args=())
        def bad_meta_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return a * b

        @bad_meta_mul.register_fake
        def _(a, b):
            return torch.empty_like(a, dtype=torch.bfloat16)

        op = getattr(torch.ops, namespace).bad_meta_mul

        @torch.compile(fullgraph=True)
        def f(a, b):
            x = op(a, b)
            return x + 1

        a = torch.randn(1 << 20, device=device, dtype=torch.float32)
        b = torch.randn(1 << 20, device=device, dtype=torch.float32)

        self.assertRaisesRegex(
            RuntimeError,
            r"(?s)expected dtype torch\.bfloat16 but got torch\.float32.*incorrect fake",
            lambda: f(a, b),
        )

    def test_empty_tensor(self, device):
        @torch.compile()
        def foo(x, y):
            return torch.cat(((x * 4), y + 10))

        x = torch.rand(0, device=device)
        torch._dynamo.decorators.mark_unbacked(x, 0)
        y = torch.rand(20, device=device)
        result = foo(x, y)
        self.assertEqual(result, torch.cat(((x * 4), y + 10)))

    def test_any(self, device):
        def fn(x):
            return (
                x.any(-1),
                x.isinf().any(),
                torch.all(x.isinf(), dim=0),
                torch.all(torch.logical_not(x.isinf())),
            )

        compiled_fn = torch.compile(fn)
        arg = -torch.rand(64, device=device, dtype=torch.float64)
        eager_result = fn(arg)
        compiled_result = compiled_fn(arg)
        self.assertEqual(eager_result, compiled_result)
        arg[1] = float("inf")
        eager_result = fn(arg)
        compiled_result = compiled_fn(arg)
        self.assertEqual(eager_result, compiled_result)

    def test_disable_static_triton_launcher(self, device):
        @torch.compile
        def fn(x, y):
            return torch.cat(((x * 4), y + 10))

        # Test that the static Triton launcher is in fact disabled
        with torch._inductor.config.patch("use_static_triton_launcher", False):
            x = torch.rand(20, device=device)
            y = torch.rand(20, device=device)
            with mock.patch(
                "torch._inductor.runtime.triton_heuristics.StaticTritonCompileResult.make_launcher"
            ) as mocked:
                result = fn(x, y)
                mocked.assert_not_called()

            self.assertEqual(result, torch.cat(((x * 4), y + 10)))


class _FastLauncherMixin(StaticLauncherTestMixin):
    """Helpers for building and invoking the fast launcher C extensions."""

    def _fast_launcher_cls(self, device: str | None = None):
        dev = torch.device(device if device is not None else GPU_TYPE).type
        if dev == "xpu":
            from torch._C import _FastXpuLauncher

            return _FastXpuLauncher
        from torch._C import _FastCudaLauncher

        return _FastCudaLauncher

    def _make_fast_launcher(
        self, kernel, arg_tys=None, device: str | None = None, **kwargs
    ):
        n_scratch = 0
        if getattr(kernel, "has_global_scratch", False):
            n_scratch += 1
        if getattr(kernel, "has_profile_scratch", False):
            n_scratch += 1
        return self._fast_launcher_cls(device)(
            kernel.function,
            kernel.num_warps,
            0 if getattr(kernel, "uses_static_lds", False) else kernel.shared,
            kernel.arg_tys if arg_tys is None else arg_tys,
            n_scratch,
            **kwargs,
        )

    def _stream(self, device: str | None = None) -> int:
        dev = torch.device(device if device is not None else GPU_TYPE).type
        device_interface = get_interface_for_device(dev)
        return device_interface.get_raw_stream(device_interface.current_device())

    def _store_sum_launcher(self, device: str | None = None):
        @triton.jit
        def simple_kernel(arg0, arg1):
            x = tl.load(arg0)
            tl.store(arg0, x + arg1)

        dev = device if device is not None else GPU_TYPE
        arg0 = torch.zeros(1, dtype=torch.int32, device=dev)
        return self._make_launcher(simple_kernel[(1,)](arg0, 5), dev)


class TestCudaStaticTritonCompileResult(_StaticTritonCompileResultMixin, TestCase):
    """CUDA-only static launcher compile-result tests: oversized shared
    memory and PDL are CUDA launcher features and must not sit in an
    ACCELERATOR class."""

    hw_classification = HardwareClassification.CUDA

    def setUp(self):
        # PYTORCH_TESTING_DEVICE_FOR_CUSTOM re-adds matching device bases
        # after only_for is applied, so this class can still get a
        # PrivateUse1 variant; its tests exercise CUDA launcher features.
        if self.device_type != "cuda":
            self.skipTest("CUDA-only static launcher features")
        super().setUp()

    @skipIfRocm
    @torch._inductor.config.patch(
        {
            "compile_threads": 1,
            "max_autotune_gemm": True,
            "max_autotune_gemm_backends": "TRITON",
        }
    )
    def test_oversized_shared_mem_mm_template(self, device):
        # A kernel the static launcher cannot load is silently recompiled with
        # num_stages=1 (compile_by_disabling_pipelining) and runs much slower.
        from torch._inductor.heuristics.template.triton import (
            CUDAMMTemplateConfigHeuristic,
            GemmConfig,
        )

        opt_in, oversized = _oversized_shared_mem_limits()
        # bf16 128x128x128 with 4 stages needs 262,144 B of operand buffers.
        if not opt_in < 262144 + 1024 <= oversized:
            raise unittest.SkipTest("Config does not fall between the two limits")

        heuristic = CUDAMMTemplateConfigHeuristic()
        a = torch.randn(1024, 1024, device=device, dtype=torch.bfloat16)
        b = torch.randn(1024, 1024, device=device, dtype=torch.bfloat16)
        with (
            mock.patch.object(
                heuristic, "mm_configs", [GemmConfig(128, 128, 128, 4, 8, group_m=8)]
            ),
            mock.patch.object(
                CachingAutotuner,
                "compile_by_disabling_pipelining",
                side_effect=AssertionError("pipelining was disabled"),
            ),
        ):
            torch._dynamo.reset()
            out, code = run_and_get_code(torch.compile(lambda x, y: x @ y), a, b)
        FileCheck().check("triton_tem_fused_mm").run(code[0])
        self.assertEqual(out, a @ b)

    @skipIfRocm
    @unittest.skipIf(not SM90OrLater, "PDL requires sm90+")
    @torch._inductor.config.patch("triton.enable_pdl", True)
    def test_basic_compile_pdl(self, device):
        @torch.compile
        def foo(x, y):
            return x + y

        x = torch.randn(10, device=device)
        y = torch.randn(10, device=device)
        self.assertEqual(foo(x, y), x + y)


@requires_gpu_and_triton
class TestFastLauncher(_FastLauncherMixin, TestCase):
    """Tests for the _FastCudaLauncher / _FastXpuLauncher C extensions."""

    hw_classification = HardwareClassification.ACCELERATOR

    def test_basic(self, device):
        @triton.jit
        def simple_kernel(arg0, arg1):
            x = tl.load(arg0)
            y = arg1
            tl.store(arg0, x + y)

        arg0 = torch.zeros(1, dtype=torch.int32, device=device)
        compiled_kernel = simple_kernel[(1,)](arg0, 5)
        launcher = self._make_launcher(compiled_kernel, device)
        fast = self._make_fast_launcher(launcher, device=device)

        new_arg0 = torch.zeros(1, dtype=torch.int32, device=device)
        device_interface = get_interface_for_device(torch.device(device).type)
        stream = device_interface.get_raw_stream(device_interface.current_device())
        fast(1, 1, 1, stream, new_arg0, 5)
        self.assertEqual(new_arg0, torch.tensor([5], dtype=torch.int32, device=device))

    def test_float_scalars(self, device):
        @triton.jit
        def floats(arg0, arg1: tl.float16, arg2: tl.float32, arg3: tl.float64):
            x = tl.load(arg0)
            y = arg1 + arg2 + arg3
            tl.store(arg0, x + y)

        scalar = float.fromhex("0x1.0020000000001p+0")
        arg0 = torch.zeros(1, dtype=torch.float64, device=device)
        compiled_kernel = floats[(1,)](arg0, scalar, 1.0, 1.0)
        launcher = self._make_launcher(compiled_kernel, device)
        expected = torch.tensor([3.0 + 2**-10], dtype=torch.float64, device=device)
        self.assertEqual(arg0, expected)
        self.assertEqual(launcher.arg_tys, "Oefd")
        fast = self._make_fast_launcher(launcher, device=device)

        new_arg0 = torch.zeros(1, dtype=torch.float64, device=device)
        device_interface = get_interface_for_device(torch.device(device).type)
        stream = device_interface.get_raw_stream(device_interface.current_device())
        fast(1, 1, 1, stream, new_arg0, scalar, 1.0, 1.0)
        self.assertEqual(new_arg0, expected)

    @unittest.skipIf(
        not HAS_XPU_AND_TRITON and not PLATFORM_SUPPORTS_BF16,
        "uses bfloat16 which requires SM >= 80 or XPU",
    )
    def test_bfloat16_scalar(self, device):
        @triton.jit
        def bfloat16(arg0, arg1: tl.bfloat16, arg2: tl.float32, arg3: tl.float64):
            x = tl.load(arg0)
            y = arg1 + arg2 + arg3
            tl.store(arg0, x + y)

        scalar = float.fromhex("0x1.018p+0")
        arg0 = torch.zeros(1, dtype=torch.float64, device=device)
        compiled_kernel = bfloat16[(1,)](arg0, scalar, 1.0, 1.0)
        launcher = self._make_launcher(compiled_kernel, device)
        expected = torch.tensor([3.0], dtype=torch.float64, device=device)
        self.assertEqual(arg0, expected)
        self.assertEqual(launcher.arg_tys, "Oyfd")
        fast = self._make_fast_launcher(launcher, device=device)

        new_arg0 = torch.zeros(1, dtype=torch.float64, device=device)
        device_interface = get_interface_for_device(torch.device(device).type)
        stream = device_interface.get_raw_stream(device_interface.current_device())
        fast(1, 1, 1, stream, new_arg0, scalar, 1.0, 1.0)
        self.assertEqual(new_arg0, expected)

    def test_multiple_tensor_args(self, device):
        """Verify _FastCudaLauncher handles multiple tensor pointer args correctly."""

        @triton.jit
        def add_kernel(a, b, out):
            x = tl.load(a)
            y = tl.load(b)
            tl.store(out, x + y)

        a = torch.tensor([3], dtype=torch.int32, device=device)
        b = torch.tensor([7], dtype=torch.int32, device=device)
        out = torch.zeros(1, dtype=torch.int32, device=device)
        compiled_kernel = add_kernel[(1,)](a, b, out)
        launcher = self._make_launcher(compiled_kernel, device)
        fast = self._make_fast_launcher(launcher, device=device)

        out2 = torch.zeros(1, dtype=torch.int32, device=device)
        device_interface = get_interface_for_device(torch.device(device).type)
        stream = device_interface.get_raw_stream(device_interface.current_device())
        fast(1, 1, 1, stream, a, b, out2)
        self.assertEqual(out2, torch.tensor([10], dtype=torch.int32, device=device))

    def test_zero_grid(self, device):
        """Verify zero-grid launch is a no-op (kernel does not execute)."""

        @triton.jit
        def simple_kernel(arg0, arg1):
            x = tl.load(arg0)
            tl.store(arg0, x + arg1)

        arg0 = torch.zeros(1, dtype=torch.int32, device=device)
        compiled_kernel = simple_kernel[(1,)](arg0, 5)
        launcher = self._make_launcher(compiled_kernel, device)
        fast = self._make_fast_launcher(launcher, device=device)

        target = torch.zeros(1, dtype=torch.int32, device=device)
        device_interface = get_interface_for_device(torch.device(device).type)
        stream = device_interface.get_raw_stream(device_interface.current_device())
        fast(0, 1, 1, stream, target, 99)
        self.assertEqual(target, torch.tensor([0], dtype=torch.int32, device=device))

    def test_wrong_arg_count(self, device):
        """Verify the fast launcher raises RuntimeError on argument count mismatch."""
        launcher = self._store_sum_launcher(device)
        fast = self._make_fast_launcher(launcher, device=device)

        arg0 = torch.zeros(1, dtype=torch.int32, device=device)
        with self.assertRaises(RuntimeError):
            fast(1, 1, 1, self._stream(device), arg0)  # missing arg1

    def test_too_many_args_raises_value_error(self, device):
        """Verify the fast launcher raises ValueError when nArgs > MAX_ARGS (121)."""
        launcher = self._store_sum_launcher(device)
        # 'O' is the pointer type code; 130 of them exceeds MAX_ARGS=121.
        with self.assertRaisesRegex(ValueError, "too many arguments"):
            self._make_fast_launcher(launcher, arg_tys="O" * 130, device=device)

    def test_keyword_arguments_rejected(self, device):
        launcher = self._store_sum_launcher(device)
        fast = self._make_fast_launcher(launcher, device=device)

        arg0 = torch.zeros(1, dtype=torch.int32, device=device)
        with self.assertRaisesRegex(RuntimeError, "keyword arguments"):
            fast(1, 1, 1, self._stream(device), arg0, 5, unexpected=1)

    def test_call_without_vectorcall(self, device):
        # tp_call, for callers that go through PyObject_Call.
        launcher = self._store_sum_launcher(device)
        fast = self._make_fast_launcher(launcher, device=device)

        arg0 = torch.zeros(1, dtype=torch.int32, device=device)
        type(fast).__call__(fast, 1, 1, 1, self._stream(device), arg0, 5)
        self.assertEqual(arg0, torch.tensor([5], dtype=torch.int32, device=device))

    @skipIfRocm(msg="hipCtxGetCurrent gives a new thread device 0's context")
    def test_fallback_under_another_context(self, device):
        # A launcher built with a fallback launches the kernel under the
        # context it was built in and forwards the call under any other one.
        # A new thread has no current context until it makes a CUDA call.
        if torch.device(device).type != "cuda":
            self.skipTest("_FastCudaLauncher only")
        launcher = self._store_sum_launcher(device)
        fallback = mock.Mock(return_value=None)
        fast = self._make_fast_launcher(launcher, device=device, fallback=fallback)
        stream = self._stream(device)
        expected = torch.tensor([5], dtype=torch.int32, device=device)

        arg0 = torch.zeros(1, dtype=torch.int32, device=device)
        fast(1, 1, 1, stream, arg0, 5)
        self.assertEqual(arg0, expected)
        fallback.assert_not_called()

        thread = threading.Thread(target=fast, args=(1, 1, 1, stream, arg0, 7))
        thread.start()
        thread.join()
        fallback.assert_called_once_with(1, 1, 1, stream, arg0, 7)
        self.assertEqual(arg0, expected)

    def test_fallback_must_be_callable(self, device):
        if torch.device(device).type != "cuda":
            self.skipTest("_FastCudaLauncher only")
        launcher = self._store_sum_launcher(device)
        with self.assertRaisesRegex(ValueError, "fallback"):
            self._make_fast_launcher(launcher, device=device, fallback=5)

    def test_pointer_arg_kinds(self, device):
        # Pointer arguments other than a plain tensor: a raw address; a
        # Parameter, which the exact type check accepts like a plain tensor;
        # and an object with a data_ptr() method, which only the fallback that
        # calls that method can handle.
        launcher = self._store_sum_launcher(device)
        fast = self._make_fast_launcher(launcher, device=device)
        expected = torch.tensor([5], dtype=torch.int32, device=device)
        stream = self._stream(device)

        arg0 = torch.zeros(1, dtype=torch.int32, device=device)
        fast(1, 1, 1, stream, arg0.data_ptr(), 5)
        self.assertEqual(arg0, expected)

        param = torch.nn.Parameter(
            torch.zeros(1, dtype=torch.int32, device=device), requires_grad=False
        )
        fast(1, 1, 1, stream, param, 5)
        self.assertEqual(param.data, expected)

        target = torch.zeros(1, dtype=torch.int32, device=device)
        fast(1, 1, 1, stream, SimpleNamespace(data_ptr=target.data_ptr), 5)
        self.assertEqual(target, expected)

    def test_launches_are_independent(self, device):
        # Each launch must bind its own arguments, including when the same
        # launcher is reused with different ones.
        launcher = self._store_sum_launcher(device)
        fast = self._make_fast_launcher(launcher, device=device)
        stream = self._stream(device)

        first = torch.zeros(1, dtype=torch.int32, device=device)
        second = torch.zeros(1, dtype=torch.int32, device=device)
        fast(1, 1, 1, stream, first, 5)
        fast(1, 1, 1, stream, second, 7)
        self.assertEqual(first, torch.tensor([5], dtype=torch.int32, device=device))
        self.assertEqual(second, torch.tensor([7], dtype=torch.int32, device=device))

    def test_grid_2d(self, device):
        # A grid other than (1, 1, 1): catches a swapped grid dimension or a
        # work-group size the kernel was not compiled for.
        @triton.jit
        def pid_kernel(out, stride):
            x = tl.program_id(0)
            y = tl.program_id(1)
            tl.store(out + x * stride + y, x * 10 + y)

        grid_x, grid_y = 4, 3
        out = torch.zeros(grid_x * grid_y, dtype=torch.int32, device=device)
        launcher = self._make_launcher(pid_kernel[(1, 1, 1)](out, grid_y), device)
        fast = self._make_fast_launcher(launcher, device=device)

        out.zero_()
        fast(grid_x, grid_y, 1, self._stream(device), out, grid_y)
        expected = torch.tensor(
            [x * 10 + y for x in range(grid_x) for y in range(grid_y)],
            dtype=torch.int32,
            device=device,
        )
        self.assertEqual(out, expected)

    def test_build_fast_launcher_launches(self, device):
        # The real _build_fast_launcher dispatch, the real C extension, and a
        # launch through the launcher it installs.
        import types

        kernel = self._store_sum_launcher(device)

        def launcher_body(grid_0, grid_1, grid_2, stream, *args):
            runner(grid_0, grid_1, grid_2, stream, *args)  # noqa: F821

        launcher = types.FunctionType(
            launcher_body.__code__, {"runner": kernel.run}, "launcher"
        )
        launcher._is_static = True
        autotuner = object.__new__(CachingAutotuner)
        autotuner.inductor_meta = {"use_fast_triton_launcher": True}
        autotuner.device_props = SimpleNamespace(type=torch.device(device).type)

        fast_launcher = autotuner._build_fast_launcher(launcher)
        self.assertIsNotNone(fast_launcher)
        self.assertIsInstance(
            fast_launcher.__globals__["runner"], self._fast_launcher_cls(device)
        )

        out = torch.zeros(1, dtype=torch.int32, device=device)
        fast_launcher(1, 1, 1, self._stream(device), out, 5)
        self.assertEqual(out, torch.tensor([5], dtype=torch.int32, device=device))


@requires_gpu_and_triton
class TestFastLauncherXpuOnly(_FastLauncherMixin, TestCase):
    """XPU-specific tests for the _FastXpuLauncher C extension."""

    hw_classification = HardwareClassification.XPU

    @unittest.skipUnless(HAS_XPU_AND_TRITON, "XPU only")
    def test_xpu_static_shared_mem(self):
        # A kernel that uses shared memory, but declares it in the binary rather
        # than taking a trailing local accessor argument, so the launcher must
        # not bind one. Triton does not currently emit XPU kernels that take
        # that argument, so neither launcher's bind-local branch has a kernel to
        # exercise it (see test_high_shared_mem).
        @triton.jit
        def reduce_kernel(z, BLOCK: tl.constexpr):
            off = tl.arange(0, BLOCK)
            a = tl.load(z + off)
            tl.store(z + off, a + tl.sum(a, axis=0, keep_dims=True))

        BLOCK = 256
        z = torch.ones(BLOCK, dtype=torch.float32, device=GPU_TYPE)
        compiled_kernel = reduce_kernel[(1,)](z, BLOCK=BLOCK, num_warps=4)
        self.assertGreater(compiled_kernel.metadata.shared, 0)
        fast = self._make_fast_launcher(self._make_launcher(compiled_kernel))

        out = torch.ones(BLOCK, dtype=torch.float32, device=GPU_TYPE)
        fast(1, 1, 1, self._stream(), out)
        expected = torch.full(
            (BLOCK,), 1.0 + BLOCK, dtype=torch.float32, device=GPU_TYPE
        )
        self.assertEqual(out, expected)

    @unittest.skipUnless(HAS_XPU_AND_TRITON, "XPU only")
    def test_xpu_fast_kernel_arg_count_mismatch(self):
        # The kernel's own argument count is checked once, when the fast
        # launcher is built, instead of on every launch.
        kernel = self._store_sum_launcher()
        with self.assertRaisesRegex(ValueError, "Kernel argument count mismatch"):
            self._make_fast_launcher(kernel, arg_tys=kernel.arg_tys + "i")

    @unittest.skipUnless(HAS_XPU_AND_TRITON, "XPU only")
    def test_xpu_rejects_invalid_launch_metadata(self):
        # Each row is valid for the kernel but for one value, so the message
        # shows this check rejected it, not the argument count check after it.
        # MAX_ARGS is covered by test_too_many_args_raises_value_error.
        from torch._C import _FastXpuLauncher

        kernel = self._store_sum_launcher()
        arg_tys = kernel.arg_tys
        scratch = kernel.has_global_scratch + kernel.has_profile_scratch
        for num_warps, shared, n_scratch in (
            (0, 0, scratch),
            (-1, 0, scratch),
            (1, -1, scratch),
            (1, 0, -1),
        ):
            with self.assertRaisesRegex(ValueError, "num_warps must be positive"):
                _FastXpuLauncher(kernel.function, num_warps, shared, arg_tys, n_scratch)

    @unittest.skipUnless(HAS_XPU_AND_TRITON, "XPU only")
    def test_xpu_rejects_unloaded_kernel(self):
        from torch._C import _FastXpuLauncher

        with self.assertRaisesRegex(ValueError, "loaded XPU kernel"):
            _FastXpuLauncher(object(), 1, 0, "O", 0)

    @unittest.skipUnless(HAS_XPU_AND_TRITON, "XPU only")
    def test_xpu_keeps_kernel_capsule_alive(self):
        # The capsule owns the sycl::kernel, and swapping a fast launcher into a
        # cached launcher drops every other reference to it, so the launcher
        # must hold one itself.
        kernel = self._store_sum_launcher()
        capsule = kernel.function
        refcount = sys.getrefcount(capsule)
        fast = self._make_fast_launcher(kernel)
        self.assertEqual(sys.getrefcount(capsule), refcount + 1)

        # Launching after close() works precisely because of that reference.
        kernel.close()
        gc.collect()
        out = torch.zeros(1, dtype=torch.int32, device=GPU_TYPE)
        fast(1, 1, 1, self._stream(), out, 5)
        self.assertEqual(out, torch.tensor([5], dtype=torch.int32, device=GPU_TYPE))

        del fast
        gc.collect()
        # close() dropped the kernel's reference, so the launcher held the last
        # one and must have released it when it was collected.
        self.assertEqual(sys.getrefcount(capsule), refcount - 1)


class _FastLauncherCompileMixin:
    def setUp(self):
        super().setUp()
        self._config_ctx = torch._inductor.config.patch(
            {
                "use_static_triton_launcher": True,
                "strict_static_triton_launcher": True,
                "use_fast_triton_launcher": True,
            }
        )
        self._config_ctx.__enter__()

    def tearDown(self):
        self._config_ctx.__exit__(None, None, None)
        super().tearDown()

    def _patch_build_fast_launcher(self):
        """Context manager that tracks _build_fast_launcher calls.

        Returns a list that accumulates True/False for each call,
        indicating whether a fast launcher was successfully built.
        """
        from torch._inductor.runtime.triton_heuristics import CachingAutotuner

        results = []
        original = CachingAutotuner._build_fast_launcher

        def tracking_build(autotuner_self, launcher):
            result = original(autotuner_self, launcher)
            results.append(result is not None)
            return result

        return mock.patch.object(
            CachingAutotuner, "_build_fast_launcher", tracking_build
        ), results


@requires_gpu_and_triton
class TestFastLauncherFallbackCompileResult(_FastLauncherCompileMixin, TestCase):
    """E2E fast-launcher behavior shared by the CUDA and XPU fast launchers:
    with the config on a fast launcher is built and results stay correct; with
    it off the regular launcher is used.
    """

    hw_classification = HardwareClassification.ACCELERATOR

    def test_basic_compile(self, device):
        """Verify torch.compile uses the fast launcher and produces correct output."""
        patcher, results = self._patch_build_fast_launcher()
        with patcher:

            @torch.compile
            def foo(x, y):
                return x + y

            x = torch.randn(10, device=device)
            y = torch.randn(10, device=device)
            self.assertEqual(foo(x, y), x + y)
            self.assertTrue(
                any(results),
                "no fast launcher was built by any CachingAutotuner",
            )
            # The fast launcher replaces the cached launcher only after the
            # first launch, so the call above ran through the slow one. Launch
            # again to check the numerics the fast launcher produces.
            x, y = torch.randn(10, device=device), torch.randn(10, device=device)
            self.assertEqual(foo(x, y), x + y)

    def test_disable_fast_launcher(self, device):
        """Verify disabling the config falls back to the regular launcher."""
        patcher, results = self._patch_build_fast_launcher()
        with patcher, torch._inductor.config.patch("use_fast_triton_launcher", False):

            @torch.compile
            def foo(x, y):
                return x + y

            x = torch.randn(10, device=device)
            y = torch.randn(10, device=device)
            result = foo(x, y)
            self.assertEqual(result, x + y)
            self.assertFalse(
                any(results),
                "no fast launcher should be built when config is disabled",
            )


@requires_gpu_and_triton
class TestFastCudaLauncherCompileResult(_FastLauncherCompileMixin, TestCase):
    """CUDA-specific fast-launcher handling: kernels that need the regular
    static launcher must fall back from the fast launcher, not fail.
    """

    hw_classification = HardwareClassification.CUDA

    @unittest.skipIf(
        not has_triton_cuda_tma_device(),
        "requires Triton device-side TMA support on CUDA",
    )
    @torch._inductor.config.patch(
        {"compile_threads": 1, "static_launch_user_defined_triton_kernels": True}
    )
    def test_device_tma_gemm_falls_back_from_fast_launcher(self, device):
        """A global-scratch kernel repeatedly uses the regular static launcher."""

        @triton.jit
        def device_tma_gemm(
            a_ptr,
            b_ptr,
            c_ptr,
            M: tl.constexpr,
            N: tl.constexpr,
            K: tl.constexpr,
            BLOCK_M: tl.constexpr,
            BLOCK_N: tl.constexpr,
            BLOCK_K: tl.constexpr,
        ):
            a_desc = tl.make_tensor_descriptor(
                a_ptr,
                [M, K],
                [K, 1],
                [BLOCK_M, BLOCK_K],
            )
            b_desc = tl.make_tensor_descriptor(
                b_ptr,
                [N, K],
                [K, 1],
                [BLOCK_N, BLOCK_K],
            )
            c_desc = tl.make_tensor_descriptor(
                c_ptr,
                [M, N],
                [N, 1],
                [BLOCK_M, BLOCK_N],
            )

            pid_m = tl.program_id(0)
            pid_n = tl.program_id(1)
            offset_m = pid_m * BLOCK_M
            offset_n = pid_n * BLOCK_N
            accumulator = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
            for offset_k in range(0, K, BLOCK_K):
                a = a_desc.load([offset_m, offset_k])
                b = b_desc.load([offset_n, offset_k])
                accumulator = tl.dot(a, b.T, accumulator)
            c_desc.store([offset_m, offset_n], accumulator.to(tl.bfloat16))

        M = 64
        N = 64
        K = 32
        BLOCK_M = 32
        BLOCK_N = 32
        BLOCK_K = 32

        @torch.compile(fullgraph=True)
        def gemm(a, b):
            out = torch.empty((M, N), device=a.device, dtype=a.dtype)
            device_tma_gemm[(M // BLOCK_M, N // BLOCK_N)](
                a,
                b,
                out,
                M=M,
                N=N,
                K=K,
                BLOCK_M=BLOCK_M,
                BLOCK_N=BLOCK_N,
                BLOCK_K=BLOCK_K,
            )
            return out

        patcher, results = self._patch_build_fast_launcher()
        alloc_fn = mock.Mock(
            side_effect=lambda size, _alignment, _stream: torch.empty(
                size, dtype=torch.uint8, device=device
            )
        )
        allocator_var = SimpleNamespace(get=lambda: alloc_fn)

        with (
            patcher,
            mock.patch(
                "torch._inductor.runtime.static_triton_launcher._triton_allocator_var",
                return_value=allocator_var,
            ),
        ):
            for _ in range(3):
                a = torch.randn((M, K), device=device, dtype=torch.bfloat16)
                b = torch.randn((N, K), device=device, dtype=torch.bfloat16)
                self.assertEqual(gemm(a, b), a @ b.T, atol=1e-2, rtol=1e-2)

        self.assertTrue(results, "_build_fast_launcher was not reached")
        self.assertFalse(
            any(results),
            "global-scratch kernels must use the regular static launcher",
        )
        self.assertGreater(alloc_fn.call_count, 0)
        for call in alloc_fn.call_args_list:
            self.assertGreater(call.args[0], 0)

    @skipIfRocm
    @torch.compiler.config.patch(compile_on_one_rank=True)
    def test_compile_on_one_rank(self, device):
        """Kernels compiled without a device index still get the fast launcher."""
        built = []
        original = CachingAutotuner._build_fast_launcher

        def tracking_build(autotuner, launcher):
            built.append(original(autotuner, launcher))
            return built[-1]

        @torch.compile
        def foo(x, y):
            return x + y

        devices = [device]
        if torch.cuda.device_count() > 1:
            devices.append("cuda:0" if torch.device(device).index == 1 else "cuda:1")

        with mock.patch.object(
            CachingAutotuner, "_build_fast_launcher", tracking_build
        ):
            # The second device reuses the kernel, whose fast launcher is bound
            # to the first device's context and has to fall back.
            for dev in devices:
                with torch.cuda.device(dev):
                    for _ in range(3):
                        x, y = torch.randn(10, device=dev), torch.randn(10, device=dev)
                        self.assertEqual(foo(x, y), x + y)

        (fast_launcher,) = built
        self.assertTrue(fast_launcher._static_kernel_owner.device_agnostic)
        self.assertEqual(
            len(fast_launcher._static_kernel_owner.functions), len(devices)
        )


instantiate_device_type_tests(
    TestFastLauncherFallbackCompileResult,
    globals(),
    only_for=("cuda", "xpu"),
    allow_xpu=True,
)
instantiate_device_type_tests(
    TestFastCudaLauncherCompileResult, globals(), only_for=("cuda",)
)
instantiate_device_type_tests(
    TestFastLauncher, globals(), only_for=("cuda", "xpu"), allow_xpu=True
)
instantiate_device_type_tests(
    TestFastLauncherXpuOnly, globals(), only_for="xpu", allow_xpu=True
)
instantiate_device_type_tests(
    TestStaticTritonCompileResult, globals(), except_for="cpu", allow_xpu=True
)
instantiate_device_type_tests(
    TestCudaStaticTritonCompileResult, globals(), only_for=("cuda",)
)
instantiate_device_type_tests(
    TestStaticTritonLauncher, globals(), except_for="cpu", allow_xpu=True
)
instantiate_device_type_tests(
    TestStaticTritonLauncherCudaOversized, globals(), only_for=("cuda",)
)
instantiate_device_type_tests(
    TestStaticTritonLauncherXpuOnly, globals(), only_for="xpu", allow_xpu=True
)


if __name__ == "__main__":
    from torch._inductor.test_case import run_tests

    # TODO: Enable test on XPU windows once supported.
    if not (HAS_XPU_AND_TRITON and IS_WINDOWS):
        run_tests()
