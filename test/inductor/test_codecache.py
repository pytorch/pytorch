# Owner(s): ["module: inductor"]
import base64
import copy
import enum
import functools
import hashlib
import io
import json
import logging
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import textwrap
import threading
import types
import unittest
import warnings
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, ExitStack, nullcontext
from typing import Any, cast
from typing_extensions import override
from unittest import mock

import torch
from torch._dynamo import reset
from torch._dynamo.device_interface import DeviceInterface
from torch._dynamo.package import DynamoCache
from torch._dynamo.precompile_context import PrecompileContext
from torch._dynamo.utils import counters
from torch._functorch import config as functorch_config
from torch._functorch._aot_autograd.autograd_cache import AOTAutogradCache
from torch._higher_order_ops.effects import _EffectType
from torch._inductor import config, config_comms, metrics
from torch._inductor.async_compile import CompiledTritonKernels
from torch._inductor.cache_key import (
    AUTOTUNE_CACHE_KEY_STRATEGY,
    CacheKeyStrategy,
    CODE_CACHE_KEY_STRATEGY,
    COMPACT_CACHE_KEY_STRATEGY,
    FX_GRAPH_CACHE_KEY_STRATEGY,
    SYSTEM_CACHE_KEY_STRATEGY,
)
from torch._inductor.codecache import (
    _get_stable_obj_key,
    _relocatable_command_line,
    BypassFxGraphCache,
    CacheabilityValidator,
    CacheBase,
    compiled_fx_graph_hash,
    CppCodeCache,
    CppWrapperCodeCache,
    CUDACodeCache,
    FxGraphCache,
    FxGraphCachePickler,
    FxGraphHashDetails,
    PyCodeCache,
    StaticAutotunerFuture,
    TensorMetadata,
    TensorMetadataAndValues,
)
from torch._inductor.codegen.cpp import CppScheduling
from torch._inductor.codegen.cuda import compile_utils as cuda_compile_utils
from torch._inductor.codegen.cuda.compile_utils import cuda_compile_command
from torch._inductor.cpp_builder import normalize_path_separator
from torch._inductor.custom_graph_pass import (
    CustomGraphModulePass,
    CustomGraphPass,
    CustomPartitionerFn,
    get_hash_for_files,
)
from torch._inductor.graph import GraphLowering
from torch._inductor.mock_cache import global_stats, PatchCaches, Stats
from torch._inductor.runtime.runtime_utils import cache_dir
from torch._inductor.test_case import run_tests, TestCase
from torch._inductor.triton_bundler import (
    StaticallyLaunchedAutotuner,
    TritonBundle,
    TritonBundler,
)
from torch._inductor.utils import clear_caches, fresh_cache
from torch._library import capture_triton
from torch._library._out_variant import register_out_variant
from torch._subclasses import FakeTensorMode
from torch._subclasses.fake_tensor import maybe_get_fake_mode
from torch._utils_internal import get_file_path
from torch.compiler._cache import (
    CacheArtifact,
    CacheArtifactFactory,
    CacheArtifactManager,
    CacheArtifactRecorder,
    CacheInfo,
)
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch.testing._internal.common_cuda import (
    PLATFORM_SUPPORTS_INDUCTOR_GPU_CODEGEN,
    SM80OrLater,
    TEST_MULTIGPU,
    with_tf32_off,
)
from torch.testing._internal.common_device_type import largeTensorTest
from torch.testing._internal.common_utils import (
    decorateIf,
    instantiate_parametrized_tests,
    IS_FBCODE,
    IS_SANDCASTLE,
    IS_WINDOWS,
    parametrize,
    skipIfCppFakeTensor,
    skipIfWindowsXPU,
)
from torch.testing._internal.inductor_utils import (
    GPU_TYPE,
    HAS_GPU,
    HAS_MULTIGPU,
    HAS_TRITON,
    HAS_XPU_AND_TRITON,
    patch_inductor_backend,
    requires_gpu,
    requires_triton,
)
from torch.testing._internal.triton_utils import (
    requires_cuda_and_triton,
    requires_gpu_and_triton,
)
from torch.testing._internal.two_tensor import TwoTensor


try:
    from . import custom_inductor_config
except ImportError:
    import custom_inductor_config


if HAS_TRITON:
    import triton  # @manual

    from torch.testing._internal.triton_utils import add_kernel, sub_kernel

torch._dynamo.config.fake_tensor_cache_enabled = True
torch._dynamo.config.fake_tensor_cache_crosscheck_enabled = True


STATIC_LAUNCHER_DEVICES = ("cuda", "xpu")


_skip_if_gpu_unavailable = decorateIf(
    unittest.skip(f"requires {GPU_TYPE}"),
    lambda params: params["device"] == GPU_TYPE and (not HAS_GPU),
)
_skip_if_cuda_bfloat16_unsupported = decorateIf(
    unittest.skip("requires SM80 or later"),
    lambda params: params["device"] == "cuda"
    and torch.version.hip is None
    and (params["dtype"] == torch.bfloat16)
    and (not SM80OrLater),
)


@instantiate_parametrized_tests
class TestCacheKeyStrategy(TestCase):
    @parametrize("backend_precision", ("bfx9", "tf32"))
    def test_precompile_cache_key_handles_bfx9(self, backend_precision):
        from torch._inductor.select_algorithm import create_precompile_key

        choice = types.SimpleNamespace(kernel_hash_key=lambda: "choice")
        with (
            mock.patch.object(
                torch._C,
                "_get_fp32_precision_getter",
                return_value=backend_precision,
            ),
            mock.patch.object(
                torch,
                "get_float32_matmul_precision",
                return_value="high",
            ) as legacy_getter,
        ):
            expected = f"cuda:{backend_precision},mkldnn:{backend_precision}"
            self.assertEqual(
                create_precompile_key("op", "inputs", [choice]),
                f"op:inputs:{expected}:choice",
            )
            self.assertEqual(legacy_getter.call_count, 0)

    def _compact_sha256(self, data: bytes) -> str:
        return (
            base64.b32encode(hashlib.sha256(data).digest())[:51].decode("utf-8").lower()
        )

    def test_strategy_formats_existing_key_shapes(self):
        self.assertEqual(
            COMPACT_CACHE_KEY_STRATEGY.key(b"kernel"),
            self._compact_sha256(b"kernel"),
        )
        self.assertEqual(
            CODE_CACHE_KEY_STRATEGY.key("kernel", "extra"),
            "c" + self._compact_sha256(b"kernel||extra"),
        )
        self.assertEqual(
            FX_GRAPH_CACHE_KEY_STRATEGY.key(b"graph"),
            "f" + self._compact_sha256(b"graph"),
        )
        self.assertEqual(
            AUTOTUNE_CACHE_KEY_STRATEGY.key("kernel", b"torch"),
            hashlib.sha256(b"kerneltorch").hexdigest(),
        )

    def test_custom_strategy_composes_components(self):
        strategy = CacheKeyStrategy(
            name="test",
            digest_format="hex",
            prefix="x",
            separator=b":",
        )

        self.assertEqual(
            strategy.key("left", b"right"),
            "x" + hashlib.sha256(b"left:right").hexdigest(),
        )

    def test_code_hash_uses_code_strategy(self):
        from torch._inductor.codecache import code_hash, sha256_hash

        self.assertEqual(
            sha256_hash(b"kernel"), COMPACT_CACHE_KEY_STRATEGY.key(b"kernel")
        )
        self.assertEqual(
            code_hash("kernel", extra="extra"),
            CODE_CACHE_KEY_STRATEGY.key("kernel", "extra"),
        )

    def test_system_strategy_hashes_sorted_json(self):
        system = {"version": {"triton": "abc"}, "device": {"name": "gpu"}}

        self.assertEqual(
            SYSTEM_CACHE_KEY_STRATEGY.key_from_json(system),
            hashlib.sha256(
                json.dumps(system, sort_keys=True).encode("utf-8")
            ).hexdigest(),
        )

    def test_cache_base_get_system_uses_system_strategy(self):
        class FakeStrategy:
            value = None
            sort_keys = None

            def key_from_json(self, value, *, sort_keys=True):
                self.value = copy.deepcopy(value)
                self.sort_keys = sort_keys
                return "sentinel"

        fake_strategy = FakeStrategy()
        device_properties = types.SimpleNamespace(
            name="test-gpu",
            gcnArchName="test-gcn",
            major=10,
            minor=3,
            multi_processor_count=152,
        )

        CacheBase.get_system.cache_clear()
        try:
            with (
                mock.patch(
                    "torch._inductor.codecache.SYSTEM_CACHE_KEY_STRATEGY",
                    fake_strategy,
                ),
                mock.patch("torch._inductor.runtime.triton_compat.HAS_TRITON", False),
                mock.patch.object(torch.cuda, "current_device", return_value=0),
                mock.patch.object(
                    torch.cuda,
                    "get_device_properties",
                    return_value=device_properties,
                ),
                mock.patch.object(torch.version, "cuda", "test-cuda"),
            ):
                self.assertEqual(CacheBase.get_system()["hash"], "sentinel")
        finally:
            CacheBase.get_system.cache_clear()

        self.assertEqual(
            fake_strategy.value,
            {
                "device": {"name": "sm_103-152"},
                "version": {"triton": None, "cuda": "test-cuda"},
            },
        )
        self.assertTrue(fake_strategy.sort_keys)

    def test_cache_base_get_system_ignores_cuda_product_name(self):
        def system_hash(name, multi_processor_count):
            properties = types.SimpleNamespace(
                name=name,
                major=10,
                minor=3,
                multi_processor_count=multi_processor_count,
            )
            CacheBase.get_system.cache_clear()
            with (
                mock.patch("torch._inductor.runtime.triton_compat.HAS_TRITON", False),
                mock.patch.object(torch.cuda, "current_device", return_value=0),
                mock.patch.object(
                    torch.cuda, "get_device_properties", return_value=properties
                ),
                mock.patch.object(torch.version, "cuda", "test-cuda"),
            ):
                return CacheBase.get_system()["hash"]

        try:
            base = system_hash("NVIDIA GB300", 152)
            self.assertEqual(system_hash("NVIDIA GB300 Max-Q", 152), base)
            self.assertNotEqual(system_hash("NVIDIA GB300", 148), base)
        finally:
            CacheBase.get_system.cache_clear()

    def test_device_interface_cache_system_info(self):
        self.assertIsNone(DeviceInterface.get_cache_system_info())

        class FakeDeviceInterface(DeviceInterface):
            info = None
            calls = 0

            @staticmethod
            def is_available() -> bool:
                return True

            @classmethod
            def get_cache_system_info(cls):
                cls.calls += 1
                return cls.info

        fake_properties = types.SimpleNamespace(
            name="test-gpu",
            gcnArchName="test-gcn",
            major=10,
            minor=3,
            multi_processor_count=152,
        )
        CacheBase.get_system.cache_clear()
        try:
            with (
                mock.patch(
                    "torch._inductor.codecache.SYSTEM_CACHE_KEY_STRATEGY",
                    wraps=SYSTEM_CACHE_KEY_STRATEGY,
                ) as fake_strategy,
                mock.patch("torch._inductor.runtime.triton_compat.HAS_TRITON", False),
                mock.patch.object(torch.cuda, "current_device", return_value=0),
                mock.patch.object(
                    torch.cuda,
                    "get_device_properties",
                    return_value=fake_properties,
                ),
                mock.patch.object(torch.version, "cuda", "test-cuda"),
                mock.patch(
                    "torch._inductor.codecache.get_registered_device_interfaces",
                    return_value=[
                        ("fake", FakeDeviceInterface),
                        ("fake:0", FakeDeviceInterface),
                    ],
                ),
            ):
                base = CacheBase.get_system()
                self.assertNotIn(
                    "device_interfaces",
                    fake_strategy.key_from_json.call_args.args[0],
                )
                self.assertEqual(FakeDeviceInterface.calls, 1)

                FakeDeviceInterface.info = {"runtime": "1"}
                CacheBase.get_system.cache_clear()
                first = CacheBase.get_system()
                self.assertEqual(first["device_interfaces"], {"fake": {"runtime": "1"}})
                self.assertEqual(FakeDeviceInterface.calls, 2)
                first_payload = copy.deepcopy(
                    fake_strategy.key_from_json.call_args.args[0]
                )
                self.assertEqual(
                    first_payload,
                    {
                        "device": {"name": "sm_103-152"},
                        "version": {"triton": None, "cuda": "test-cuda"},
                        "device_interfaces": {"fake": {"runtime": "1"}},
                    },
                )
                FakeDeviceInterface.info = {"runtime": "2"}
                CacheBase.get_system.cache_clear()
                second = CacheBase.get_system()
                self.assertNotEqual(first["hash"], second["hash"])
                self.assertEqual(
                    base["hash"],
                    SYSTEM_CACHE_KEY_STRATEGY.key_from_json(
                        {
                            "device": {"name": "sm_103-152"},
                            "version": {"triton": None, "cuda": "test-cuda"},
                        }
                    ),
                )
        finally:
            CacheBase.get_system.cache_clear()

    @parametrize(
        "registered,available,info,expected,warns",
        (
            (False, True, None, None, False),
            (True, True, {"runtime": "1"}, {"fake": {"runtime": "1"}}, False),
            (True, True, {}, {"fake": {}}, False),
            (True, False, {"runtime": "1"}, None, False),
            (True, True, RuntimeError("test failure"), None, True),
            (True, True, {"v": {1, 2}}, None, True),
            (True, True, ["runtime", "1"], None, True),
        ),
    )
    def test_device_interface_cache_system_info_without_cuda(
        self, registered, available, info, expected, warns
    ):
        class FakeDeviceInterface(DeviceInterface):
            calls = 0

            @staticmethod
            def is_available() -> bool:
                return available

            @classmethod
            def get_cache_system_info(cls):
                cls.calls += 1
                if isinstance(info, Exception):
                    raise info
                return info

        CacheBase.get_system.cache_clear()
        try:
            with (
                mock.patch(
                    "torch._inductor.codecache.SYSTEM_CACHE_KEY_STRATEGY",
                    wraps=SYSTEM_CACHE_KEY_STRATEGY,
                ) as fake_strategy,
                mock.patch("torch._inductor.runtime.triton_compat.HAS_TRITON", False),
                mock.patch.object(
                    torch.cuda, "current_device", side_effect=RuntimeError
                ),
                mock.patch(
                    "torch._inductor.codecache.get_registered_device_interfaces",
                    return_value=(
                        [("fake", FakeDeviceInterface)] if registered else []
                    ),
                ),
                mock.patch("torch._inductor.codecache.log") as fake_log,
            ):
                system = CacheBase.get_system()
                expected_payload = {"version": {"triton": None}}
                if expected is not None:
                    expected_payload["device_interfaces"] = expected
                self.assertEqual(
                    system,
                    {
                        **expected_payload,
                        "hash": SYSTEM_CACHE_KEY_STRATEGY.key_from_json(
                            expected_payload
                        ),
                    },
                )
                self.assertEqual(
                    fake_strategy.key_from_json.call_args.args[0], expected_payload
                )
                if warns:
                    fake_log.warning.assert_called_once()
                    self.assertIn("fake", fake_log.warning.call_args.args[1])
                else:
                    fake_log.warning.assert_not_called()
                if registered and not available:
                    self.assertEqual(FakeDeviceInterface.calls, 0)
        finally:
            CacheBase.get_system.cache_clear()

    def test_device_interface_cache_system_info_non_dict_metadata(self):
        class FakeDeviceInterface(DeviceInterface):
            @staticmethod
            def is_available() -> bool:
                return True

            @classmethod
            def get_cache_system_info(cls):
                return ["runtime", "1"]

        CacheBase.get_system.cache_clear()
        try:
            with (
                mock.patch(
                    "torch._inductor.codecache.SYSTEM_CACHE_KEY_STRATEGY",
                    wraps=SYSTEM_CACHE_KEY_STRATEGY,
                ) as fake_strategy,
                mock.patch("torch._inductor.runtime.triton_compat.HAS_TRITON", False),
                mock.patch.object(
                    torch.cuda, "current_device", side_effect=RuntimeError
                ),
                mock.patch(
                    "torch._inductor.codecache.get_registered_device_interfaces",
                    return_value=[("fake", FakeDeviceInterface)],
                ),
                mock.patch("torch._inductor.codecache.log") as fake_log,
            ):
                system = CacheBase.get_system()
                expected_payload = {"version": {"triton": None}}
                self.assertNotIn("device_interfaces", system)
                self.assertEqual(
                    fake_strategy.key_from_json.call_args.args[0], expected_payload
                )
                self.assertEqual(fake_log.warning.call_count, 1)
        finally:
            CacheBase.get_system.cache_clear()

    def test_autotune_prepare_key_uses_strategy(self):
        from torch._inductor.runtime.autotune_cache import AutotuneCache

        class FakeStrategy:
            components = None

            def key(self, *components):
                self.components = components
                return "sentinel"

        fake_strategy = FakeStrategy()
        with (
            mock.patch(
                "torch._inductor.runtime.autotune_cache.AUTOTUNE_CACHE_KEY_STRATEGY",
                fake_strategy,
            ),
            torch.compiler.config.patch({"cache_key_tag": "tag"}),
        ):
            self.assertEqual(AutotuneCache._prepare_key("/tmp/cabcdef.py"), "sentinel")

        self.assertEqual(fake_strategy.components, ("cabcdef.py:tag",))


class TestTorchKeyCache(TestCase):
    def test_prefetch(self):
        import threading

        from torch._inductor.codecache import torch_key_cache

        done = threading.Event()

        @torch_key_cache
        def expensive():
            done.set()
            return b"result"

        expensive.prefetch()
        done.wait(timeout=5)
        self.assertTrue(done.is_set())
        result = expensive()
        self.assertEqual(result, b"result")

    def test_concurrent_callers(self):
        from concurrent.futures import ThreadPoolExecutor

        from torch._inductor.codecache import torch_key_cache

        call_count = 0

        @torch_key_cache
        def expensive():
            nonlocal call_count
            call_count += 1
            return b"result"

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(lambda _: expensive(), range(8)))
        self.assertTrue(all(r == b"result" for r in results))
        self.assertEqual(call_count, 1)


class LogCaptureHandler(logging.Handler):
    def __init__(self, level):
        super().__init__(level)
        self.records = []

    def emit(self, record):
        self.records.append(record)


@contextmanager
def capture_logs(log_name, log_level):
    try:
        logger = logging.getLogger(log_name)
        old_level = logger.level
        handler = logging.Handler()
        logger.setLevel(log_level)
        log_records = []

        def emit(record):
            log_records.append(record)

        handler.emit = emit
        logger.addHandler(handler)

        yield log_records
    finally:
        logger.removeHandler(handler)
        logger.setLevel(old_level)


class MyModelConv2d(torch.nn.Module):
    def __init__(self, dim=512):
        super().__init__()
        self.conv1 = torch.nn.Conv2d(3, dim, kernel_size=3, stride=2, bias=False)
        self.conv2 = torch.nn.Conv2d(dim, dim, kernel_size=3, stride=2, bias=False)

    def forward(self, x):
        x = self.conv1(x)
        torch._dynamo.graph_break()
        x = self.conv2(x)
        return x


class _CyclicOpaque(torch._custom_class_base.CustomClassBase):
    """Test helper: opaque type whose instances can form reference cycles."""

    def __init__(self):
        self.child = None


if not torch._library.opaque_object.is_custom_class(_CyclicOpaque):
    torch._library.opaque_object.register_custom_class(_CyclicOpaque, typ="symbolic")


class _OpaqueWithMembers(torch._custom_class_base.CustomClassBase):
    """Test helper: opaque type modelling an object like ProcessGroup.

    ``tag`` and ``ident`` are non-callable USE_REAL members and ``level`` is a
    USE_REAL method that Dynamo evaluates with the real object at trace time.
    ``name`` is a bound method that is not registered, matching
    ProcessGroup.name, whose repr used to leak the address into the key.
    """

    def __init__(self, tag: str, ident: int, level: int = 0):
        self.tag = tag
        self.ident = ident
        self._level = level

    def name(self) -> str:
        return f"{self.tag}-{id(self)}"

    def level(self) -> int:
        return self._level

    def __reduce_ex__(self, protocol):
        raise TypeError("cannot pickle")


if not torch._library.opaque_object.is_custom_class(_OpaqueWithMembers):
    torch._library.opaque_object.register_custom_class(
        _OpaqueWithMembers,
        typ="symbolic",
        members={
            "tag": torch._library.opaque_object.MemberType.USE_REAL,
            "ident": torch._library.opaque_object.MemberType.USE_REAL,
            "level": torch._library.opaque_object.MemberType.USE_REAL,
        },
    )


class _OpaqueWithArgs(torch._custom_class_base.CustomClassBase):
    """Test helper: USE_REAL method that takes a parameter (with a default)."""

    def name(self) -> str:
        return "must not fall back to name"

    def merge(self, other=None):
        return other

    def __reduce_ex__(self, protocol):
        raise TypeError("cannot pickle")


if not torch._library.opaque_object.is_custom_class(_OpaqueWithArgs):
    torch._library.opaque_object.register_custom_class(
        _OpaqueWithArgs,
        typ="symbolic",
        members={"merge": torch._library.opaque_object.MemberType.USE_REAL},
    )


class _OpaqueWithNonPrimitive(torch._custom_class_base.CustomClassBase):
    """Test helper: USE_REAL member that returns a non-primitive value."""

    def name(self) -> str:
        return "must not fall back to name"

    def pair(self):
        return (1, 2)

    def __reduce_ex__(self, protocol):
        raise TypeError("cannot pickle")


if not torch._library.opaque_object.is_custom_class(_OpaqueWithNonPrimitive):
    torch._library.opaque_object.register_custom_class(
        _OpaqueWithNonPrimitive,
        typ="symbolic",
        members={"pair": torch._library.opaque_object.MemberType.USE_REAL},
    )


def _custom_empty(*args: object, **kwargs: object) -> None:
    return None


# Verify factory detection does not match arbitrary functions named like torch.empty.
_custom_empty.__name__ = "empty"


class TestPyCodeCache(TestCase):
    def test_linemaps_empty(self):
        src = """import torch"""
        (key, path) = PyCodeCache.write(src, "")
        # Load with an empty linemap
        PyCodeCache.load_by_key_path(key, path, linemap=[])
        stack_frames = PyCodeCache.stack_frames_for_code(path, 0)
        self.assertEqual(stack_frames, None)

    def test_load_by_key_path_can_defer_sys_modules_registration(self):
        """
        Benchmark-only modules should not need a global ``sys.modules`` entry,
        but a later normal runtime load must still be able to publish the same
        cached module there.
        """
        module_name = None
        try:
            PyCodeCache.cache_clear()
            key, path = PyCodeCache.write("value = 1\n")

            module = PyCodeCache.load_by_key_path(
                key,
                path,
                set_sys_modules=False,
            )
            module_name = module.__name__
            self.assertNotIn(module_name, sys.modules)

            registered_module = PyCodeCache.load_by_key_path(key, path)
            self.assertIs(registered_module, module)
            self.assertIn(module_name, sys.modules)
            self.assertIs(sys.modules[module_name], module)
        finally:
            if module_name is not None:
                sys.modules.pop(module_name, None)
            PyCodeCache.cache_clear()

    @unittest.skipIf(IS_FBCODE or IS_SANDCASTLE, "Skip in fbcode/sandcastle")
    def test_editable_cached_wrapper(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            env = os.environ.copy()
            env["TORCHINDUCTOR_CACHE_DIR"] = tmpdir

            step1 = textwrap.dedent(
                """
                import glob
                import os
                import torch
                import warnings
                from torch._inductor import config

                warnings.filterwarnings("ignore")
                config.fx_graph_cache = True
                config.fx_graph_remote_cache = False
                torch._dynamo.reset()

                @torch.compile(backend="inductor")
                def f(x):
                    return x * 2

                f(torch.ones(2))
                cache_dir = os.environ["TORCHINDUCTOR_CACHE_DIR"]
                pyfiles = glob.glob(os.path.join(cache_dir, "**", "*.py"), recursive=True)
                print(pyfiles[0])
                """
            )
            wrapper_path = (
                subprocess.check_output([sys.executable, "-c", step1], env=env)
                .decode()
                .strip()
            )

            step2 = textwrap.dedent(
                """
                import torch
                import warnings
                from torch._dynamo.utils import counters
                from torch._inductor import config

                warnings.filterwarnings("ignore")
                config.fx_graph_cache = True
                config.fx_graph_remote_cache = False
                torch._dynamo.reset()

                @torch.compile(backend="inductor")
                def f(x):
                    return x * 2

                f(torch.ones(2))
                print(counters["inductor"]["fxgraph_cache_hit"])
                """
            )
            hit = (
                subprocess.check_output([sys.executable, "-c", step2], env=env)
                .decode()
                .strip()
            )
            self.assertEqual(hit, "1")

            with open(wrapper_path) as f:
                src = f.read()
            with open(wrapper_path, "w") as f:
                f.write(
                    src.replace(
                        "def call(self, args):",
                        "def call(self, args):\n        print('debug')",
                    )
                )

            step3 = textwrap.dedent(
                """
                import torch
                import warnings
                from torch._inductor import config

                warnings.filterwarnings("ignore")
                config.fx_graph_cache = True
                config.fx_graph_remote_cache = False
                torch._dynamo.reset()

                @torch.compile(backend="inductor")
                def f(x):
                    return x * 2

                f(torch.ones(2))
                """
            )
            out = subprocess.check_output(
                [sys.executable, "-c", step3], env=env
            ).decode()
            self.assertIn("debug", out)

    def test_cpp_wrapper_none_output_keeps_none_refcount(self):
        source = textwrap.dedent(
            """
            #include <torch/csrc/inductor/aoti_torch/c/shim.h>

            void inductor_entry_impl(
                AtenTensorHandle* input_handles,
                AtenTensorHandle* output_handles
            ) {
                output_handles[0] = nullptr;
            }
            """
        )

        with mock.patch.object(
            CppWrapperCodeCache, "load_async", return_value=lambda: None
        ) as load_async:
            CppWrapperCodeCache.load_pybinding_async(
                ["std::vector<AtenTensorHandle>"],
                source,
                device_type="cpu",
                num_outputs=1,
            )

        generated_source = load_async.call_args.args[0]
        self.assertIn("Py_NewRef(Py_None)", generated_source)


@instantiate_parametrized_tests
class TestFxGraphCache(TestCase):
    device_type = GPU_TYPE

    def setUp(self):
        super().setUp()
        counters.clear()
        DynamoCache.clear()
        PrecompileContext.clear()
        AOTAutogradCache.clear()
        PatchCaches.setUp()
        CacheArtifactManager.clear()
        torch._dynamo.reset()

    def tearDown(self):
        super().tearDown()
        PatchCaches.tearDown()

    def reset(self):
        AOTAutogradCache.clear()
        DynamoCache.clear()
        PrecompileContext.clear()
        PyCodeCache.cache_clear(purge=True)
        torch._dynamo.reset()
        clear_caches()

    @config.patch({"fx_graph_cache": True})
    @config.patch({"fx_graph_remote_cache": False})
    def test_bundled_autotune_remote_cache_flag_is_not_in_the_cache_key(self):
        # Precompile capture and CompilePackage.install() turn the flag off; a
        # hashed flag would make them miss entries a flag-on compile wrote.
        def fn(x, y):
            return x * 2 + (y @ y).view(25)

        a = torch.rand(25)
        b = torch.rand(5, 5)
        with config.patch(bundled_autotune_remote_cache=True):
            torch.compile(fn)(a, b)
        self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 1)
        self.reset()
        with config.patch(bundled_autotune_remote_cache=False):
            self.assertEqual(torch.compile(fn)(a, b), fn(a, b))
        self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 1)
        self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 1)

    @config.patch({"fx_graph_cache": True, "fx_graph_remote_cache": False})
    @parametrize("aot_cache", [False, True])
    def test_cache_guard_different_dynamic_ranges(self, aot_cache):
        def f(x):
            return x * 10

        with fresh_cache(), functorch_config.patch(enable_autograd_cache=aot_cache):
            # Both ranges are strict, so strict_constraint_symbols is identical.
            # Widening the range must miss even at the same example size.
            for size, upper, hit in ((5, 10, 0), (5, 20, 0), (7, 20, 1)):
                torch._dynamo.reset()
                counters.clear()
                x = torch.rand(size, 10)
                torch._dynamo.mark_dynamic(x, 0, min=3, max=upper)
                compiled = torch.compile(f, fullgraph=True)
                self.assertEqual(compiled(x), f(x))

                fx = counters["inductor"]
                self.assertEqual(fx["fxgraph_cache_bypass"], 0)
                self.assertEqual(fx["fxgraph_cache_miss"], 1 - hit)
                self.assertEqual(fx["fxgraph_cache_hit"], hit)
                if aot_cache:
                    aot = counters["aot_autograd"]
                    self.assertEqual(aot["autograd_cache_bypass"], 0)
                    self.assertEqual(aot["autograd_cache_miss"], 1 - hit)
                    self.assertEqual(aot["autograd_cache_saved"], 1 - hit)
                    self.assertEqual(aot["autograd_cache_hit"], hit)

                with torch.compiler.set_stance("fail_on_recompile"):
                    endpoint = torch.rand(upper, 10)
                    self.assertEqual(compiled(endpoint), f(endpoint))

    def test_lookup_graph_preserves_positional_evaluate_guards(self) -> None:
        shape_env = mock.Mock()
        evaluate_guards = mock.Mock()
        with (
            mock.patch.object(FxGraphCache, "_get_shape_env", return_value=shape_env),
            mock.patch.object(
                FxGraphCache,
                "find_guarded_entry",
                return_value=(None, None, {}),
            ) as find_entry,
        ):
            graph, cache_info = FxGraphCache._lookup_graph(
                "key", [], True, None, mock.sentinel.constants, evaluate_guards
            )

        self.assertIsNone(graph)
        self.assertEqual(cache_info, {})
        self.assertIs(find_entry.call_args.args[3], evaluate_guards)

    @unittest.skipIf(IS_FBCODE or IS_SANDCASTLE, "Skip in fbcode/sandcastle")
    @unittest.skipIf(
        not torch.distributed.is_available()
        or not torch.distributed.is_gloo_available(),
        "requires torch.distributed with gloo",
    )
    def test_process_group_cache_key_is_stable_across_processes(self):
        # https://github.com/pytorch/pytorch/issues/189541
        script = textwrap.dedent(
            """
            import torch
            import torch.distributed as dist
            from torch._dynamo.utils import counters
            from torch._inductor import config
            from torch._inductor.codecache import _get_stable_obj_key

            config.fx_graph_cache = True
            config.fx_graph_remote_cache = False
            torch._dynamo.reset()

            dist.init_process_group(
                backend="gloo", store=dist.HashStore(), rank=0, world_size=1
            )

            @torch.library.custom_op("mylib::op_with_pg", mutates_args={})
            def op_with_pg(x: torch.Tensor, pg: dist.ProcessGroup) -> torch.Tensor:
                return x.sin()

            @op_with_pg.register_fake
            def op_with_pg_fake(x, pg):
                return torch.empty_like(x)

            @torch.compile(backend="inductor")
            def f(x):
                return op_with_pg(x, dist.group.WORLD)

            f(torch.randn(4))
            subgroup = dist.new_group(ranks=[0])
            print(f"WORLD_KEY {_get_stable_obj_key(dist.group.WORLD)}")
            print(f"SUBGROUP_KEY {_get_stable_obj_key(subgroup)}")
            print(
                "HITS "
                f"{counters['inductor']['fxgraph_cache_hit']} "
                f"{counters['aot_autograd']['autograd_cache_hit']}"
            )
            dist.destroy_process_group()
            """
        )

        def run(env):
            out = subprocess.check_output([sys.executable, "-c", script], env=env)
            parsed = {}
            for line in out.decode().splitlines():
                tag, _, rest = line.partition(" ")
                if tag in ("WORLD_KEY", "SUBGROUP_KEY", "HITS"):
                    parsed[tag] = rest
            self.assertEqual(
                set(parsed),
                {"WORLD_KEY", "SUBGROUP_KEY", "HITS"},
                out.decode(),
            )
            return parsed

        with tempfile.TemporaryDirectory() as tmpdir:
            env = os.environ.copy()
            env["TORCHINDUCTOR_CACHE_DIR"] = tmpdir
            first = run(env)
            second = run(env)

        # USE_REAL member values are baked into the graph, so the key must
        # capture all of them (methods included), not just the attributes...
        for member in (
            "size",
            "rank",
            "_get_backend_name",
            "group_name",
            "group_desc",
        ):
            self.assertIn(member, first["WORLD_KEY"])
        # ...and it must not contain the ProcessGroup's address.
        self.assertNotIn("0x", first["WORLD_KEY"])
        self.assertNotIn("0x", first["SUBGROUP_KEY"])
        # ...and must be identical in a fresh process with a fresh object.
        self.assertEqual(first["WORLD_KEY"], second["WORLD_KEY"])
        self.assertEqual(first["SUBGROUP_KEY"], second["SUBGROUP_KEY"])
        # Distinct groups must not collide.
        self.assertNotEqual(first["WORLD_KEY"], first["SUBGROUP_KEY"])
        # With a stable key, the second process hits both compile caches.
        self.assertEqual(first["HITS"], "0 0")
        self.assertEqual(second["HITS"], "1 1")

    def _check_cpu_thread_count_cache_key_no_input(self, return_expr):
        script = textwrap.dedent(
            f"""
            import os
            import torch
            import warnings
            from torch._dynamo.utils import counters
            from torch._inductor import config

            warnings.filterwarnings("ignore")
            config.fx_graph_cache = True
            config.fx_graph_remote_cache = False
            torch.set_num_threads(int(os.environ["TEST_THREADS"]))
            torch._dynamo.reset()

            @torch.compile(backend="inductor")
            def f():
                return {return_expr}

            f()
            print(f"threads {{torch.get_num_threads()}}")
            print(f"fxgraph_cache_hit {{counters['inductor']['fxgraph_cache_hit']}}")
            print(f"fxgraph_cache_miss {{counters['inductor']['fxgraph_cache_miss']}}")
            """
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            env = os.environ.copy()
            env["TORCHINDUCTOR_CACHE_DIR"] = tmpdir
            env["PYTHONPATH"] = os.pathsep.join(
                x for x in (os.getcwd(), env.get("PYTHONPATH", "")) if x
            )

            env1 = env.copy()
            env1["TEST_THREADS"] = "1"
            out1 = subprocess.check_output(
                [sys.executable, "-c", script], env=env1
            ).decode()
            self.assertIn("threads 1", out1)
            self.assertIn("fxgraph_cache_hit 0", out1)
            self.assertIn("fxgraph_cache_miss 1", out1)

            env2 = env.copy()
            env2["TEST_THREADS"] = "2"
            out2 = subprocess.check_output(
                [sys.executable, "-c", script], env=env2
            ).decode()
            self.assertIn("threads 2", out2)
            self.assertIn("fxgraph_cache_hit 0", out2)
            self.assertIn("fxgraph_cache_miss 1", out2)

    @unittest.skipIf(IS_FBCODE or IS_SANDCASTLE, "Skip in fbcode/sandcastle")
    def test_cpu_thread_count_cache_key_no_input_factory(self):
        self._check_cpu_thread_count_cache_key_no_input(
            "torch.log(torch.arange(1 << 12, dtype=torch.float32) + 1)"
        )

    @unittest.skipIf(IS_FBCODE or IS_SANDCASTLE, "Skip in fbcode/sandcastle")
    def test_cpu_thread_count_cache_key_no_input_randperm(self):
        self._check_cpu_thread_count_cache_key_no_input(
            "torch.randperm(1 << 12, dtype=torch.float32).log()"
        )

    @config.patch({"fx_graph_cache": True})
    @config.patch({"fx_graph_remote_cache": False})
    def test_fx_graph_cache_artifact_contains_hash_components(self):
        def fn(x):
            return x.sin() + 1

        with (
            fresh_cache(),
            mock.patch("torch._inductor.compile_fx.trace_structured") as mock_trace,
        ):
            torch.compile(fn, backend="inductor")(torch.ones(2))

        cache_payloads = []
        for call in mock_trace.call_args_list:
            if not call.args or call.args[0] != "artifact":
                continue

            metadata_fn = call.kwargs.get("metadata_fn")
            if metadata_fn is None and len(call.args) > 1:
                metadata_fn = call.args[1]
            if metadata_fn is None:
                continue

            metadata = metadata_fn()
            if metadata.get("name") != "fx_graph_cache_miss":
                continue

            payload_fn = call.kwargs.get("payload_fn")
            self.assertIsNotNone(payload_fn)
            cache_payloads.append(json.loads(payload_fn()))

        self.assertEqual(len(cache_payloads), 1)
        self.assertEqual(cache_payloads[0]["cache_state"], "miss")
        self.assertTrue(
            any("example_inputs[0]" in line for line in cache_payloads[0]["components"])
        )

    @_skip_if_gpu_unavailable
    @_skip_if_cuda_bfloat16_unsupported
    @decorateIf(
        unittest.skip("Static triton launcher requires cuda/xpu and triton bundling"),
        lambda params: params["use_static_triton_launcher"]
        and (
            not (
                params["device"] in STATIC_LAUNCHER_DEVICES and params["bundle_triton"]
            )
        ),
    )
    @requires_triton()
    @config.patch({"fx_graph_cache": True})
    @config.patch({"fx_graph_remote_cache": False})
    @config.patch({"compile_threads": 1})
    @parametrize("device", (GPU_TYPE, "cpu"))
    @parametrize("dtype", (torch.float32, torch.bfloat16))
    @parametrize("dynamic", (False, True))
    @parametrize("bundle_triton", (False, True))
    @parametrize("use_static_triton_launcher", (False, True))
    @parametrize("grad", (False, True))
    def test_cache_load_function(
        self, device, dtype, dynamic, bundle_triton, use_static_triton_launcher, grad
    ):
        """
        Verify that we can populate and load functions from the cache.
        """
        if device == GPU_TYPE and not HAS_GPU:
            raise unittest.SkipTest(f"requires {GPU_TYPE}")
        if (
            device == "cuda"
            and torch.version.hip is None
            and dtype == torch.bfloat16
            and not SM80OrLater
        ):
            raise unittest.SkipTest("requires SM80 or later")
        if use_static_triton_launcher and not (
            device in STATIC_LAUNCHER_DEVICES and bundle_triton
        ):
            raise unittest.SkipTest(
                "Static triton launcher requires cuda/xpu and triton bundling"
            )

        grad_multiplier = 2 if grad else 1

        def fn(x, y):
            yy = y @ y
            return x * 2 + yy.view(25)

        a_orig = torch.rand(25, dtype=dtype, device=device)
        b_orig = torch.rand(5, 5, dtype=dtype, device=device)

        with config.patch(
            bundle_triton_into_fx_graph_cache=bundle_triton,
            use_static_triton_launcher=use_static_triton_launcher,
            # Avoid non-deterministic pad_mm benchmarking changing numerics or
            # the number of bundled Triton static autotuners across runs.
            shape_padding=False,
        ):
            compiled_fn = torch.compile(fn, dynamic=dynamic)

            a1 = a_orig.clone().requires_grad_(grad)
            b1 = b_orig.clone().requires_grad_(grad)
            a2 = a_orig.clone().requires_grad_(grad)
            b2 = b_orig.clone().requires_grad_(grad)

            # A first call should miss in the cache.
            eager_result = fn(a1, b1)
            compiled_result = compiled_fn(a2, b2)
            self.assertEqual(eager_result, compiled_result)
            if grad:
                eager_result.sum().backward()
                compiled_result.sum().backward()
                self.assertEqual(a1.grad, a2.grad)
                self.assertEqual(b1.grad, b2.grad)
            self.assertEqual(
                counters["inductor"]["fxgraph_cache_miss"], grad_multiplier * 1
            )
            self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 0)
            self.assertEqual(counters["inductor"]["fxgraph_lookup_write_file"], 0)

            # we expect:
            #  .ttir
            #  .ttgir
            #  .llir
            #  .ptx (cuda) or .spv (xpu)
            #  .json
            #  __grp__.*.json
            # optionally, we can also get
            #  .cubin (CUDA only)
            #  .source (new versions of triton only, triton-lang/triton#6992)

            # to avoid depending on the device and triton version, just assert that
            # we have at least 6 kernels.
            save_and_read_min_artifact_count = 6
            if bundle_triton and device != "cpu":
                self.assertGreaterEqual(
                    counters["inductor"]["triton_bundler_save_kernel"],
                    grad_multiplier * save_and_read_min_artifact_count,
                )
                self.assertEqual(
                    counters["inductor"]["triton_bundler_read_and_emit_kernel"], 0
                )
                if use_static_triton_launcher:
                    self.assertEqual(
                        counters["inductor"]["triton_bundler_save_static_autotuner"],
                        grad_multiplier if device in STATIC_LAUNCHER_DEVICES else 0,
                    )
                    self.assertEqual(
                        counters["inductor"]["triton_bundler_load_static_autotuner"], 0
                    )

            # A second call should hit. (First reset so in-memory guards
            # don't prevent compilation).
            self.reset()

            # Clean triton kernels
            shutil.rmtree(os.path.join(cache_dir(), "triton"), ignore_errors=True)

            a1 = a_orig.clone().requires_grad_(grad)
            b1 = b_orig.clone().requires_grad_(grad)
            a2 = a_orig.clone().requires_grad_(grad)
            b2 = b_orig.clone().requires_grad_(grad)

            eager_result = fn(a1, b1)
            compiled_result = compiled_fn(a2, b2)
            self.assertEqual(eager_result, compiled_result)
            if grad:
                eager_result.sum().backward()
                compiled_result.sum().backward()
                self.assertEqual(a1.grad, a2.grad)
                self.assertEqual(b1.grad, b2.grad)
            self.assertEqual(
                counters["inductor"]["fxgraph_cache_miss"], grad_multiplier * 1
            )
            self.assertEqual(
                counters["inductor"]["fxgraph_cache_hit"], grad_multiplier * 1
            )
            self.assertEqual(
                counters["inductor"]["fxgraph_lookup_write_file"], grad_multiplier * 1
            )

            if bundle_triton and device != "cpu":
                self.assertGreaterEqual(
                    counters["inductor"]["triton_bundler_save_kernel"],
                    grad_multiplier * save_and_read_min_artifact_count,
                )
                self.assertGreaterEqual(
                    counters["inductor"]["triton_bundler_read_and_emit_kernel"],
                    grad_multiplier * save_and_read_min_artifact_count,
                )
                if use_static_triton_launcher:
                    self.assertEqual(
                        counters["inductor"]["triton_bundler_save_static_autotuner"],
                        grad_multiplier if device in STATIC_LAUNCHER_DEVICES else 0,
                    )
                    self.assertEqual(
                        counters["inductor"]["triton_bundler_load_static_autotuner"],
                        grad_multiplier if device in STATIC_LAUNCHER_DEVICES else 0,
                    )

            self.reset()

            a1 = a_orig.clone().requires_grad_(grad)
            b1 = b_orig.clone().requires_grad_(grad)
            a2 = a_orig.clone().requires_grad_(grad)
            b2 = b_orig.clone().requires_grad_(grad)

            eager_result = fn(a1, b1)
            if grad:
                eager_result.sum().backward()
            with torch.compiler.config.patch({"cache_key_tag": "test"}):
                compiled_result = compiled_fn(a2, b2)
                if grad:
                    compiled_result.sum().backward()
            self.assertEqual(eager_result, compiled_result)
            if grad:
                self.assertEqual(a1.grad, a2.grad)
                self.assertEqual(b1.grad, b2.grad)

            self.assertEqual(
                counters["inductor"]["fxgraph_cache_miss"], grad_multiplier * 2
            )
            self.assertEqual(
                counters["inductor"]["fxgraph_cache_hit"], grad_multiplier * 1
            )
            self.assertEqual(
                counters["inductor"]["fxgraph_lookup_write_file"], grad_multiplier * 1
            )

            if bundle_triton and device != "cpu":
                self.assertGreaterEqual(
                    counters["inductor"]["triton_bundler_save_kernel"],
                    grad_multiplier * save_and_read_min_artifact_count * 2,
                )
                self.assertGreaterEqual(
                    counters["inductor"]["triton_bundler_read_and_emit_kernel"],
                    grad_multiplier * save_and_read_min_artifact_count,
                )
                if use_static_triton_launcher:
                    self.assertEqual(
                        counters["inductor"]["triton_bundler_save_static_autotuner"],
                        grad_multiplier * 2 if device in STATIC_LAUNCHER_DEVICES else 0,
                    )
                    self.assertEqual(
                        counters["inductor"]["triton_bundler_load_static_autotuner"],
                        grad_multiplier if device in STATIC_LAUNCHER_DEVICES else 0,
                    )

    @config.patch({"fx_graph_cache": True})
    @config.patch({"fx_graph_remote_cache": False})
    @config.patch({"compile_threads": 1})
    @functorch_config.patch({"enable_autograd_cache": False})
    def test_local_cache_stats(self):
        from torch._inductor.remote_cache import cache_stats

        cache_stats._stats.clear()

        def fn(x, y):
            return x * 2 + y

        compiled_fn = torch.compile(fn)
        a = torch.rand(25)
        b = torch.rand(25)
        compiled_fn(a, b)

        stats = cache_stats._stats.get("LocalFxGraphCache")
        self.assertIsNotNone(stats)
        self.assertEqual(stats.miss, 1)
        self.assertEqual(stats.put, 1)
        self.assertEqual(stats.hit, 0)

        self.reset()
        compiled_fn(a, b)

        self.assertEqual(stats.hit, 1)
        cache_stats._stats.clear()

    @config.patch({"fx_graph_cache": True, "fx_graph_remote_cache": False})
    @functorch_config.patch({"enable_autograd_cache": False})
    def test_default_dtype_affects_factory_cache_key(self):
        old_dtype = torch.get_default_dtype()
        FxGraphCache.clear()

        def fn():
            return (
                torch.ones(2),
                torch.zeros(2),
                torch.tensor([1.0, 2.0]),
                torch.arange(2.0),
                torch.empty(2),
            )

        compiled_fn = torch.compile(fn, backend="inductor")

        try:
            torch.set_default_dtype(torch.float32)
            first = compiled_fn()
            self.assertEqual([x.dtype for x in first], [torch.float32] * 5)
            self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 1)
            self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 0)

            torch.set_default_dtype(torch.float64)
            expected = fn()
            actual = compiled_fn()
            self.assertEqual([x.dtype for x in actual], [x.dtype for x in expected])
            self.assertEqual([x.dtype for x in actual], [torch.float64] * 5)
            self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 2)
            self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 0)
        finally:
            torch.set_default_dtype(old_dtype)
            FxGraphCache.clear()

    @_skip_if_gpu_unavailable
    @_skip_if_cuda_bfloat16_unsupported
    @decorateIf(
        unittest.skip("Static cuda launcher requires cuda and triton bundling"),
        lambda params: params["use_static_triton_launcher"]
        and (
            not (
                params["device"] in STATIC_LAUNCHER_DEVICES and params["bundle_triton"]
            )
        ),
    )
    @requires_triton()
    @config.patch({"fx_graph_remote_cache": True})
    @parametrize("device", (GPU_TYPE, "cpu"))
    @parametrize("dtype", (torch.float32, torch.bfloat16))
    @parametrize("dynamic", (False, True))
    @parametrize("bundle_triton", (False, True))
    @parametrize("use_static_triton_launcher", (False, True))
    @config.patch(
        {"compile_threads": 1}
    )  # Can't check globalStats if there are workers
    def test_remote_cache_load_function(
        self, device, dtype, dynamic, bundle_triton, use_static_triton_launcher
    ):
        from unittest.mock import patch

        if device == GPU_TYPE and not HAS_GPU:
            raise unittest.SkipTest(f"requires {GPU_TYPE}")
        if (
            device == "cuda"
            and torch.version.hip is None
            and dtype == torch.bfloat16
            and not SM80OrLater
        ):
            raise unittest.SkipTest("requires SM80 or later")
        if use_static_triton_launcher and not (
            device in STATIC_LAUNCHER_DEVICES and bundle_triton
        ):
            raise unittest.SkipTest(
                "Static cuda launcher requires cuda and triton bundling"
            )

        def fn(x, y):
            return (x * 2, y @ y)

        a = torch.rand(25, dtype=dtype, device=device)
        b = torch.rand(5, 5, dtype=dtype, device=device)

        with (
            config.patch(
                {
                    "fx_graph_remote_cache": True,
                    "bundle_triton_into_fx_graph_cache": bundle_triton,
                    "use_static_triton_launcher": use_static_triton_launcher,
                    # Disable shape padding to avoid non-deterministic pad_mm
                    # benchmarking which can produce different FX graphs across
                    # fresh_cache() iterations, causing flaky cache stats.
                    "shape_padding": False,
                }
            ),
            patch.dict(os.environ),
            PatchCaches(),
        ):
            os.environ.pop("TRITON_CACHE_MANAGER", None)
            for _ in range(4):
                with fresh_cache():
                    compiled_fn = torch.compile(fn, dynamic=dynamic)
                    self.assertEqual(fn(a, b), compiled_fn(a, b))
                reset()

            self.assertEqual(global_stats.fx_graph, Stats(1, 3, 1))

            with torch.compiler.config.patch({"cache_key_tag": "test"}), fresh_cache():
                compiled_fn = torch.compile(fn, dynamic=dynamic)
                self.assertEqual(fn(a, b), compiled_fn(a, b))

            self.assertEqual(global_stats.fx_graph, Stats(2, 3, 2))

        # Check that the cache entries seem reasonable
        for k in global_stats.fx_graph.cache:
            self.assertRegex(k, r"pt2:fx-graph-v1::[0-9a-z]{52}:c[0-9]+")

    @_skip_if_gpu_unavailable
    @_skip_if_cuda_bfloat16_unsupported
    @requires_triton()
    @config.patch(
        {
            "fx_graph_cache": True,
            "fx_graph_remote_cache": False,
            "autotune_local_cache": True,
        }
    )
    @parametrize("device", (GPU_TYPE, "cpu"))
    @parametrize("dtype", (torch.float32, torch.bfloat16))
    @parametrize("dynamic", (False, True))
    @torch._functorch.config.patch({"enable_autograd_cache": False})
    def test_cache_hot_load(self, device, dtype, dynamic):
        """
        Verify that we can populate and hot load functions from the cache.
        """
        if device == GPU_TYPE and not HAS_GPU:
            raise unittest.SkipTest(f"requires {GPU_TYPE}")
        if (
            device == "cuda"
            and torch.version.hip is None
            and dtype == torch.bfloat16
            and not SM80OrLater
        ):
            raise unittest.SkipTest("requires SM80 or later")

        def fn(x, y):
            return x.sin() @ y

        a = torch.rand(100, 100, dtype=dtype, device=device)
        b = torch.rand(100, 100, dtype=dtype, device=device)

        # Record artifacts
        with fresh_cache():
            compiled_fn = torch.compile(fn, dynamic=dynamic)

            # A first call should miss in the cache.
            eager_result = fn(a, b)
            compiled_result = compiled_fn(a, b)
            self.assertEqual(eager_result, compiled_result)
            self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 1)
            self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 0)
            self.assertEqual(counters["inductor"]["fxgraph_lookup_write_file"], 0)

        artifacts = torch.compiler.save_cache_artifacts()

        self.assertIsNotNone(artifacts)

        artifact_bytes, cache_info = artifacts

        autotune_expect = 1 if device == GPU_TYPE else 0

        self.assertEqual(len(cache_info.inductor_artifacts), 1)
        self.assertEqual(len(cache_info.autotune_artifacts), autotune_expect)
        self.assertEqual(len(cache_info.aot_autograd_artifacts), 0)
        self.assertEqual(len(cache_info.pgo_artifacts), 0)

        self.reset()

        # Clean triton kernels
        shutil.rmtree(os.path.join(cache_dir(), "triton"), ignore_errors=True)

        # We did not load anything so dont hit yet
        with fresh_cache():
            eager_result = fn(a, b)
            compiled_result = compiled_fn(a, b)
            self.assertEqual(eager_result, compiled_result)
            self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 2)
            self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 0)
            self.assertEqual(counters["inductor"]["fxgraph_lookup_write_file"], 0)

        self.reset()

        # Clean triton kernels
        shutil.rmtree(os.path.join(cache_dir(), "triton"), ignore_errors=True)

        # Hot load and hit
        with fresh_cache():
            cache_info = torch.compiler.load_cache_artifacts(artifact_bytes)

            self.assertEqual(len(cache_info.inductor_artifacts), 1)
            self.assertEqual(len(cache_info.autotune_artifacts), autotune_expect)
            self.assertEqual(len(cache_info.aot_autograd_artifacts), 0)
            self.assertEqual(len(cache_info.pgo_artifacts), 0)

            eager_result = fn(a, b)
            compiled_result = compiled_fn(a, b)
            self.assertEqual(eager_result, compiled_result)
            self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 2)
            self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 1)
            self.assertEqual(counters["inductor"]["fxgraph_lookup_write_file"], 1)

    @_skip_if_gpu_unavailable
    @_skip_if_cuda_bfloat16_unsupported
    @requires_triton()
    @config.patch(
        {
            "fx_graph_cache": True,
            "fx_graph_remote_cache": False,
            "autotune_local_cache": True,
        }
    )
    @torch._dynamo.config.patch(
        {
            "caching_precompile": True,
        }
    )
    @parametrize("dynamic", (False, True))
    @parametrize("device", (GPU_TYPE, "cpu"))
    @parametrize("dtype", (torch.float32, torch.bfloat16))
    def test_cache_hot_load_caching_precompile(self, device, dtype, dynamic):
        """
        Verify that we can populate and hot load functions from the cache.
        """

        if device == GPU_TYPE and not HAS_GPU:
            raise unittest.SkipTest(f"requires {GPU_TYPE}")
        if (
            device == "cuda"
            and torch.version.hip is None
            and dtype == torch.bfloat16
            and not SM80OrLater
        ):
            raise unittest.SkipTest("requires SM80 or later")

        def fn(x, y):
            return x.sin() @ y

        a = torch.rand(100, 100, dtype=dtype, device=device, requires_grad=True)
        b = torch.rand(100, 100, dtype=dtype, device=device, requires_grad=True)

        # Record artifacts
        with fresh_cache():
            compiled_fn = torch.compile(fn, dynamic=dynamic)

            # A first call should miss in the cache.
            eager_result = fn(a, b)
            compiled_result = compiled_fn(a, b)
            compiled_result.sum().backward()
            self.assertEqual(eager_result, compiled_result)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)
            self.assertEqual(counters["dynamo_cache"]["dynamo_cache_miss"], 1)
            self.assertEqual(counters["dynamo_cache"]["dynamo_cache_hit"], 0)

        artifacts = torch.compiler.save_cache_artifacts()

        self.assertIsNotNone(artifacts)

        artifact_bytes, cache_info = artifacts

        autotune_expect = 2 if device == GPU_TYPE else 0
        self.assertEqual(len(cache_info.inductor_artifacts), 2)
        self.assertEqual(len(cache_info.autotune_artifacts), autotune_expect)
        self.assertEqual(len(cache_info.aot_autograd_artifacts), 1)
        self.assertEqual(len(cache_info.pgo_artifacts), 0)
        self.assertEqual(len(cache_info.precompile_artifacts), 1)

        self.reset()

        # Clean triton kernels
        shutil.rmtree(os.path.join(cache_dir(), "triton"), ignore_errors=True)

        # We did not load anything so dont hit yet
        with fresh_cache():
            eager_result = fn(a, b)
            # With caching precompile, we have to re torch.compile the function
            # to trigger cache lookup
            compiled_fn = torch.compile(fn, dynamic=dynamic)
            compiled_result = compiled_fn(a, b)
            compiled_result.sum().backward()
            self.assertEqual(eager_result, compiled_result)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 2)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)
            self.assertEqual(counters["dynamo_cache"]["dynamo_cache_miss"], 2)
            self.assertEqual(counters["dynamo_cache"]["dynamo_cache_hit"], 0)
        self.reset()
        # Clean triton kernels
        shutil.rmtree(os.path.join(cache_dir(), "triton"), ignore_errors=True)

        # Hot load and hit
        with fresh_cache(), torch.compiler.set_stance("fail_on_recompile"):
            cache_info = torch.compiler.load_cache_artifacts(artifact_bytes)
            self.assertEqual(len(cache_info.inductor_artifacts), 2)
            self.assertEqual(len(cache_info.autotune_artifacts), autotune_expect)
            self.assertEqual(len(cache_info.aot_autograd_artifacts), 1)
            self.assertEqual(len(cache_info.pgo_artifacts), 0)
            self.assertEqual(len(cache_info.precompile_artifacts), 1)

            # With caching precompile, we have to re torch.compile the function
            # to trigger cache lookup
            compiled_fn = torch.compile(fn, dynamic=dynamic)

            eager_result = fn(a, b)
            compiled_result = compiled_fn(a, b)
            compiled_result.sum().backward()
            self.assertEqual(eager_result, compiled_result)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 2)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)
            self.assertEqual(counters["dynamo_cache"]["dynamo_cache_miss"], 2)
            self.assertEqual(counters["dynamo_cache"]["dynamo_cache_hit"], 1)

    @requires_gpu_and_triton
    @config.patch(
        {
            "fx_graph_cache": True,
            "fx_graph_remote_cache": False,
        }
    )
    @torch._dynamo.config.patch(
        {
            "caching_precompile": True,
        }
    )
    def test_cache_hot_load_caching_precompile_autocast(self):
        def fn(x):
            return x + 1 * x

        x = torch.randn(3, 2, device=self.device_type)

        with fresh_cache():
            compiled_fn = torch.compile(fn)
            with torch.amp.autocast(device_type=self.device_type):
                eager_result = fn(x)
                compiled_result = compiled_fn(x)
            self.assertEqual(eager_result, compiled_result)

        artifacts = torch.compiler.save_cache_artifacts()
        self.assertIsNotNone(artifacts)
        artifact_bytes, cache_info = artifacts
        self.assertEqual(len(cache_info.precompile_artifacts), 1)

        self.reset()
        shutil.rmtree(os.path.join(cache_dir(), "triton"), ignore_errors=True)

        with fresh_cache(), torch.compiler.set_stance("fail_on_recompile"):
            cache_info = torch.compiler.load_cache_artifacts(artifact_bytes)
            self.assertEqual(len(cache_info.precompile_artifacts), 1)

            compiled_fn = torch.compile(fn)
            with torch.amp.autocast(device_type=self.device_type):
                eager_result = fn(x)
                compiled_result = compiled_fn(x)
            self.assertEqual(eager_result, compiled_result)
            self.assertEqual(counters["dynamo_cache"]["dynamo_cache_hit"], 1)

    @config.patch(
        {
            "fx_graph_cache": True,
            "fx_graph_remote_cache": False,
        }
    )
    def test_cache_hot_load_repeat(self):
        def fn(x, y):
            return x @ y.sin()

        compiled_fn = torch.compile(fn, dynamic=False)

        a = torch.randn(4, 4)
        b = torch.randn(4, 4)

        a2 = torch.randn(4, 8)
        b2 = torch.randn(8, 4)

        with fresh_cache():
            eager_result = fn(a, b)
            compiled_result = compiled_fn(a, b)
            self.assertEqual(eager_result, compiled_result)
            self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 1)
            self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 0)

        artifacts = torch.compiler.save_cache_artifacts()

        self.assertFalse(torch.compiler._cache.CacheArtifactManager.need_serialize())
        self.assertIsNotNone(artifacts)

        artifact_bytes, cache_info = artifacts

        self.reset()

        with fresh_cache():
            torch.compiler.load_cache_artifacts(artifact_bytes)
            eager_result = fn(a, b)
            compiled_result = compiled_fn(a, b)
            self.assertEqual(eager_result, compiled_result)
            self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 1)
            self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 1)

        self.assertFalse(torch.compiler._cache.CacheArtifactManager.need_serialize())

        self.reset()

        with fresh_cache():
            eager_result = fn(a2, b2)
            compiled_result = compiled_fn(a2, b2)
            self.assertEqual(eager_result, compiled_result)
            self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 2)
            self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 1)

        self.assertTrue(torch.compiler._cache.CacheArtifactManager.need_serialize())

    @torch._dynamo.config.patch(automatic_dynamic_local_pgo=True)
    @torch._functorch.config.patch({"enable_autograd_cache": False})
    @config.patch({"fx_graph_cache": True, "fx_graph_remote_cache": False})
    def test_cache_hot_load_pgo(self):
        """
        Verify that we can populate and hot load functions from the cache with pgo.
        """

        backend = torch._dynamo.testing.CompileCounterWithBackend("inductor")

        @torch.compile(backend=backend, fullgraph=True)
        def f(x):
            return x * 2

        # Record artifacts
        with torch.compiler.config.patch(job_id=self.id()), fresh_cache():
            f(torch.randn(2, 3))
            f(torch.randn(2, 4))
            self.assertEqual(backend.frame_count, 2)

            self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 2)
            self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 0)
            self.assertEqual(counters["inductor"]["fxgraph_lookup_write_file"], 0)

        artifacts = torch.compiler.save_cache_artifacts()

        self.assertIsNotNone(artifacts)

        artifact_bytes, cache_info = artifacts

        self.assertEqual(len(cache_info.inductor_artifacts), 2)
        self.assertEqual(len(cache_info.autotune_artifacts), 0)
        self.assertEqual(len(cache_info.aot_autograd_artifacts), 0)
        self.assertEqual(len(cache_info.pgo_artifacts), 2)

        self.reset()
        backend.clear()

        # Clean triton kernels
        shutil.rmtree(os.path.join(cache_dir(), "triton"), ignore_errors=True)

        # Hot load and hit
        with torch.compiler.config.patch({"job_id": self.id()}), fresh_cache():
            cache_info = torch.compiler.load_cache_artifacts(artifact_bytes)

            self.assertEqual(len(cache_info.inductor_artifacts), 2)
            self.assertEqual(len(cache_info.autotune_artifacts), 0)
            self.assertEqual(len(cache_info.aot_autograd_artifacts), 0)
            self.assertEqual(len(cache_info.pgo_artifacts), 2)

            f(torch.randn(2, 5))
            f(torch.randn(2, 6))
            self.assertEqual(backend.frame_count, 1)

            self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 2)
            self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 1)
            self.assertEqual(counters["inductor"]["fxgraph_lookup_write_file"], 1)

    @torch._dynamo.config.patch(automatic_dynamic_local_pgo=True)
    @torch._functorch.config.patch({"enable_autograd_cache": False})
    @config.patch({"fx_graph_cache": True, "fx_graph_remote_cache": False})
    def test_cache_hot_load_pgo_swap_file_names(self):
        """
        Verify that we can populate and hot load functions from the cache with pgo
        with file name swapping
        """

        backend = torch._dynamo.testing.CompileCounterWithBackend("inductor")

        @torch.compile(backend=backend, fullgraph=True)
        def f(x):
            return x * 2

        # Record artifacts
        with mock.patch(
            "torch._utils_internal.get_mast_job_name_version", return_value=("foo", 5)
        ):
            with fresh_cache():
                f(torch.randn(2, 3))
                f(torch.randn(2, 4))
                self.assertEqual(backend.frame_count, 2)

            artifacts = torch.compiler.save_cache_artifacts()

            self.assertIsNotNone(artifacts)

        artifact_bytes, cache_info = artifacts

        self.assertEqual(len(cache_info.pgo_artifacts), 2)

        self.reset()
        backend.clear()

        # Clean triton kernels
        shutil.rmtree(os.path.join(cache_dir(), "triton"), ignore_errors=True)

        # Hot load and hit
        with (
            mock.patch(
                "torch._utils_internal.get_mast_job_name_version",
                return_value=("bar", 10),
            ),
            fresh_cache(),
        ):
            cache_info = torch.compiler.load_cache_artifacts(artifact_bytes)

            self.assertEqual(len(cache_info.pgo_artifacts), 2)

            f(torch.randn(2, 5))
            f(torch.randn(2, 6))
            self.assertEqual(backend.frame_count, 1)

    def test_cache_hot_load_empty(self):
        self.assertIsNone(torch.compiler.save_cache_artifacts())

    @config.patch(
        bundle_triton_into_fx_graph_cache=True,
        use_static_triton_launcher=True,
    )
    @parametrize("operation", ("clear", "remove", "replace"))
    def test_cache_hot_load_during_kernel_finalization(self, operation):
        kernel_src = "megacache_concurrent_kernel"
        bundle = TritonBundle(
            [],
            [
                StaticallyLaunchedAutotuner(
                    CompiledTritonKernels.key(kernel_src),
                    "concurrent_kernel",
                    types.SimpleNamespace(compile_results=[]),
                )
            ],
        )
        content = pickle.dumps(types.SimpleNamespace(_triton_bundle=bundle))
        graph_key = "f" + "0" * 51
        CacheArtifactManager.record_artifact("inductor", graph_key, content)
        artifacts = torch.compiler.save_cache_artifacts()
        self.assertIsNotNone(artifacts)
        artifact_bytes, _ = artifacts
        CacheArtifactManager.clear()

        finalizing = threading.Event()
        loaded = threading.Event()
        finalized = []

        class FinalizedKernel:
            def __del__(self):
                # Kernel finalizers can release the GIL while the cache drops
                # its last reference. Force megacache loading into that window.
                finalizing.set()
                finalized.append(loaded.wait(timeout=30))

        def load_artifacts():
            try:
                self.assertTrue(finalizing.wait(timeout=30))
                return torch.compiler.load_cache_artifacts(artifact_bytes)
            finally:
                loaded.set()

        self.addCleanup(CompiledTritonKernels.cache_clear)
        CompiledTritonKernels.save(kernel_src, FinalizedKernel())
        self.assertIsInstance(CompiledTritonKernels.get(kernel_src), FinalizedKernel)
        replacement = mock.sentinel.compiled_kernel
        with ThreadPoolExecutor(max_workers=1) as executor:
            loading = executor.submit(load_artifacts)
            if operation == "clear":
                CompiledTritonKernels.cache_clear()
            elif operation == "remove":
                CompiledTritonKernels.remove_future(kernel_src)
            else:
                CompiledTritonKernels.save(kernel_src, replacement)
            cache_info = loading.result(timeout=30)

        self.assertEqual(finalized, [True])
        self.assertIsNotNone(cache_info)
        self.assertEqual(cache_info.inductor_artifacts, [graph_key])
        expected = replacement if operation == "replace" else None
        self.assertIs(CompiledTritonKernels.get(kernel_src), expected)
        self.assertEqual(
            counters["inductor"]["triton_bundler_load_static_autotuner"], 0
        )

        directory = FxGraphCache._get_tmp_dir_for_key(graph_key)
        filenames = os.listdir(directory)
        self.assertEqual(len(filenames), 1)
        with open(os.path.join(directory, filenames[0]), "rb") as f:
            restored = pickle.load(f)

        # The bundle must still be loadable on the compile thread.
        metadata = TritonBundler.read_and_emit(restored._triton_bundle)
        self.assertEqual(
            metadata.statically_launched_kernel_names, ["concurrent_kernel"]
        )
        self.assertIsInstance(
            CompiledTritonKernels.get(kernel_src), StaticAutotunerFuture
        )

    def test_cache_hot_load_generic(self):
        class CacheStub:
            def __init__(self):
                self.cache = {}

            def lookup(self, key):
                content = self.cache.get(key)
                if content is None:
                    return None

                CacheArtifactManager.record_artifact(
                    ArbitraryCacheArtifact.type(), key, content
                )
                return content

            def save(self, key, content):
                self.cache[key] = content
                CacheArtifactManager.record_artifact(
                    ArbitraryCacheArtifact.type(), key, content
                )

            def clear(self):
                self.cache.clear()

        cache_stub = CacheStub()

        @CacheArtifactFactory.register
        class ArbitraryCacheArtifact(CacheArtifact):
            @override
            def populate_cache(self) -> None:
                cache_stub.cache[self.key] = self.content.decode()

            @override
            @staticmethod
            def type() -> str:
                return "test"

            @override
            @staticmethod
            def encode(content: str) -> bytes:
                return content.encode()

        test_cache = {"1": "foo", "2": "bar", "foo": "bar"}

        for k, v in test_cache.items():
            cache_stub.save(k, v)

        artifacts = torch.compiler.save_cache_artifacts()
        self.assertIsNotNone(artifacts)
        artifact_bytes, cache_info = artifacts

        self.assertEqual(len(cache_info.test_artifacts), 3)

        cache_stub.clear()
        CacheArtifactManager.clear()

        cache_info = torch.compiler.load_cache_artifacts(artifact_bytes)
        self.assertEqual(len(cache_info.test_artifacts), 3)
        self.assertEqual(cache_stub.cache, test_cache)

        CacheArtifactManager.clear()
        cache_stub.lookup("foo")
        artifacts = torch.compiler.save_cache_artifacts()
        self.assertIsNotNone(artifacts)
        _, cache_info = artifacts
        self.assertEqual(len(cache_info.test_artifacts), 1)

    @_skip_if_gpu_unavailable
    @requires_triton()
    @config.patch({"fx_graph_cache": True})
    @config.patch({"fx_graph_remote_cache": False})
    @parametrize("device", (GPU_TYPE, "cpu"))
    @parametrize("dtype", (torch.float32, torch.float64))
    @parametrize("dynamic", (False, True))
    def test_cache_load_model(self, device, dtype, dynamic):
        """
        Verify that we can populate and load models from the cache.
        """
        if device == GPU_TYPE and not HAS_GPU:
            raise unittest.SkipTest(f"requires {GPU_TYPE}")

        def fn(mod, x):
            mod.zero_grad()
            mod(x).sum().backward()
            return [p.grad for p in mod.parameters()]

        compiled_fn = torch.compile(fn, dynamic=dynamic)

        mod = MyModelConv2d().to(device=device, dtype=dtype)
        inp = torch.randn(2, 3, 16, 32, device=device, dtype=dtype)

        # The first call should see all cache misses.
        counters.clear()
        grads1 = compiled_fn(mod, inp)
        self.assertGreater(counters["inductor"]["fxgraph_cache_miss"], 0)
        self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 0)

        # The second should see all hits. (First reset so in-memory guards
        # don't prevent compilation).
        counters.clear()
        self.reset()
        grads2 = compiled_fn(mod, inp)
        self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 0)
        self.assertGreater(counters["inductor"]["fxgraph_cache_hit"], 0)

        # And the results should be the same.
        self.assertEqual(grads1, grads2)

    @_skip_if_gpu_unavailable
    @decorateIf(
        unittest.skip("requires CUDA SM80 or later"),
        lambda params: params["device"] == "cuda"
        and torch.version.hip is None
        and (params["dtype"] == torch.bfloat16)
        and (not SM80OrLater),
    )
    @largeTensorTest("64GB", device=GPU_TYPE, inductor=True)
    @config.patch({"fx_graph_cache": True})
    @config.patch({"fx_graph_remote_cache": False})
    @parametrize("device", (GPU_TYPE,))
    @parametrize("dtype", (torch.float16, torch.bfloat16))
    def test_cache_load_with_guards_int32_bounds(self, device, dtype):
        """
        Test caching the same graph, but under conditions that introduce guards
        for tensor sizes < int32.
        """
        if device == GPU_TYPE and not HAS_GPU:
            raise unittest.SkipTest(f"requires {GPU_TYPE}")
        if (
            device == "cuda"
            and torch.version.hip is None
            and dtype == torch.bfloat16
            and not SM80OrLater
        ):
            raise unittest.SkipTest("requires CUDA SM80 or later")

        def fn(x, y):
            return (x + x, y + y)

        compiled_fn = torch.compile(fn, dynamic=True)

        # Iterate over different shapes, varying whether the total
        # size is below or above int32. For each combination, we expect
        # different guards around whether the symbolic sizes do or do
        # not exceed int32.
        shapes = (
            ((5, 6), (7, 8)),
            ((5, 6), (47000, 47001)),
            ((47000, 47001), (5, 6)),
        )
        for a_shape, b_shape in shapes:
            a = torch.rand(a_shape, device=device, dtype=dtype)
            b = torch.rand(b_shape, device=device, dtype=dtype)

            # AVOID a dynamo reset here. We expect guards to have been
            # added that will be violated with the new shape. We should
            # see a recompilation (along with a cache miss).
            counters.clear()
            res1 = compiled_fn(a, b)
            self.assertGreater(counters["inductor"]["fxgraph_cache_miss"], 0)
            self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 0)

            # A second call should hit. (Reset here to force compilation).
            counters.clear()
            self.reset()
            res2 = compiled_fn(a, b)
            self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 0)
            self.assertGreater(counters["inductor"]["fxgraph_cache_hit"], 0)

            self.assertEqual(res1, res2)

    @_skip_if_gpu_unavailable
    @_skip_if_cuda_bfloat16_unsupported
    @config.patch({"fx_graph_cache": True})
    @config.patch({"fx_graph_remote_cache": False})
    @parametrize("device", (GPU_TYPE, "cpu"))
    @parametrize("dtype", (torch.float32, torch.bfloat16))
    def test_cache_load_with_guards_static_bounds(self, device, dtype):
        """
        Test caching the same graph, but under conditions that introduce guards
        for static bounds.
        """
        if device == GPU_TYPE and not HAS_GPU:
            raise unittest.SkipTest(f"requires {GPU_TYPE}")
        if (
            device == "cuda"
            and torch.version.hip is None
            and dtype == torch.bfloat16
            and not SM80OrLater
        ):
            raise unittest.SkipTest("requires SM80 or later")

        # See lowering; for all of the pooling operators, we always guard and
        # make the height/width static.
        def fn(x):
            return torch.nn.functional.adaptive_avg_pool2d(x, [5, 7])

        compiled_fn = torch.compile(fn, dynamic=True)

        # Iterate over different input shapes. Each new shape should cause
        # a cache miss.
        shapes = ((1, 64, 8, 9), (1, 64, 9, 10), (1, 64, 10, 11))
        for shape in shapes:
            x = torch.rand(shape, device=device, dtype=dtype)

            # AVOID a dynamo reset here. For each cache hit, we expect guards
            # to have been added that will be violated with each new shape.
            # We should see a recompilation (along with a cache miss).
            counters.clear()
            res1 = compiled_fn(x)
            self.assertGreater(counters["inductor"]["fxgraph_cache_miss"], 0)
            self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 0)

            # A second call should hit.
            counters.clear()
            self.reset()
            res2 = compiled_fn(x)
            self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 0)
            self.assertGreater(counters["inductor"]["fxgraph_cache_hit"], 0)

            self.assertEqual(res1, res2)

    @config.patch("fx_graph_cache", True)
    @torch._functorch.config.patch({"enable_autograd_cache": False})
    @config.patch("fx_graph_remote_cache", False)
    @unittest.skipIf(not TEST_MULTIGPU, "only one GPU detected")
    @requires_gpu_and_triton
    def test_no_arguments_tensor_device_guards(self):
        """
        Usually, when there are example inputs, the device index of the inputs
        is sufficient to make sure we don't cache hit with the results from different
        cuda devices.
        When the input has no arguments, we still need to have the cuda
        device index in the cache key.
        """

        @torch.compile
        def f():
            y = torch.randn(3, device=self.device_type)
            return (y,)

        device_guard0 = (
            torch.xpu._DeviceGuard(0)
            if self.device_type == "xpu"
            else torch.cuda._DeviceGuard(0)
        )
        with device_guard0:
            torch.accelerator.set_device_idx(0)
            result = f()
            self.assertEqual(result[0].device, torch.device(f"{self.device_type}:0"))
        self.reset()

        # Should not cache hit with device guard
        device_guard1 = (
            torch.xpu._DeviceGuard(1)
            if self.device_type == "xpu"
            else torch.cuda._DeviceGuard(1)
        )
        with device_guard1:
            torch.accelerator.set_device_idx(1)
            result = f()
            self.assertEqual(result[0].device, torch.device(f"{self.device_type}:1"))

    @config.patch("fx_graph_cache", True)
    @torch._functorch.config.patch({"enable_autograd_cache": False})
    @config.patch("fx_graph_remote_cache", False)
    @unittest.skipIf(not TEST_MULTIGPU, "only one GPU detected")
    @requires_gpu_and_triton
    def test_tensor_device_guards_cpu_tensor(self):
        """
        CPU tensor arguments should still cache hit
        """

        @torch.compile
        def f(x):
            return x.sin()

        device_guard0 = (
            torch.xpu._DeviceGuard(0)
            if self.device_type == "xpu"
            else torch.cuda._DeviceGuard(0)
        )
        with device_guard0:
            torch.accelerator.set_device_idx(0)
            result = f(torch.randn(3, device="cpu"))
            self.assertEqual(result.device, torch.device("cpu"))

        self.reset()
        # Should not cache hit with device guard
        device_guard1 = (
            torch.xpu._DeviceGuard(1)
            if self.device_type == "xpu"
            else torch.cuda._DeviceGuard(1)
        )
        with device_guard1:
            torch.accelerator.set_device_idx(1)
            result = f(torch.randn(3, device="cpu"))
            self.assertEqual(result.device, torch.device("cpu"))

        self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 1)

    def _assert_multigpu_cache_miss_then_hit(
        self, fn, x, *, enable_autograd_cache, check_outputs
    ):
        hit_bucket = (
            ("aot_autograd", "autograd_cache_hit")
            if enable_autograd_cache
            else ("inductor", "fxgraph_cache_hit")
        )

        def reset_in_memory():
            PyCodeCache.cache_clear(purge=True)
            torch._dynamo.reset()
            clear_caches()
            counters.clear()

        with (
            fresh_cache(),
            functorch_config.patch(
                {
                    "enable_autograd_cache": enable_autograd_cache,
                    "enable_remote_autograd_cache": False,
                }
            ),
        ):
            with torch.accelerator.device_index(0):
                check_outputs(torch.compile(fn)(x), 0)

            reset_in_memory()
            with torch.accelerator.device_index(1):
                check_outputs(torch.compile(fn)(x), 1)
            self.assertEqual(counters[hit_bucket[0]][hit_bucket[1]], 0)

            reset_in_memory()
            with torch.accelerator.device_index(1):
                check_outputs(torch.compile(fn)(x), 1)
            self.assertEqual(counters[hit_bucket[0]][hit_bucket[1]], 1)

    @config.patch("fx_graph_cache", True)
    @config.patch("fx_graph_remote_cache", False)
    @parametrize("enable_autograd_cache", [False, True])
    @unittest.skipIf(not TEST_MULTIGPU, "only one GPU detected")
    @requires_gpu_and_triton
    def test_cpu_input_accelerator_factory_device_guards(self, enable_autograd_cache):
        """
        Graphs with CPU tensor inputs that create unqualified accelerator tensors
        must include the current accelerator device index in both FXGraphCache
        and AOTAutogradCache keys.
        """
        device_type = self.device_type

        def f(x):
            return x + 1, torch.arange(4, device=device_type)

        def check_outputs(out, idx):
            self.assertEqual(out[0].device, torch.device("cpu"))
            self.assertEqual(out[1].device, torch.device(f"{device_type}:{idx}"))
            self.assertEqual(out[1], torch.arange(4, device=f"{device_type}:{idx}"))

        self._assert_multigpu_cache_miss_then_hit(
            f,
            torch.ones(4),
            enable_autograd_cache=enable_autograd_cache,
            check_outputs=check_outputs,
        )

    @config.patch("fx_graph_cache", True)
    @config.patch("fx_graph_remote_cache", False)
    @unittest.skipIf(not TEST_MULTIGPU, "only one GPU detected")
    @requires_gpu_and_triton
    def test_cpu_input_to_accelerator_device_guards(self):
        """
        Graphs with CPU tensor inputs that move tensors to an unqualified
        accelerator device must not hit another device's AOTAutogradCache entry.
        """
        device_type = self.device_type

        def f(x):
            return x.to(device_type) + 1

        def check_outputs(out, idx):
            self.assertEqual(out.device, torch.device(f"{device_type}:{idx}"))
            self.assertEqual(out, torch.full((4,), 2.0, device=f"{device_type}:{idx}"))

        self._assert_multigpu_cache_miss_then_hit(
            f,
            torch.ones(4),
            enable_autograd_cache=True,
            check_outputs=check_outputs,
        )

    @config.patch("fx_graph_cache", True)
    @config.patch("fx_graph_remote_cache", False)
    @parametrize("enable_autograd_cache", [False, True])
    @unittest.skipIf(not TEST_MULTIGPU, "only one GPU detected")
    @requires_gpu_and_triton
    def test_gpu_input_unqualified_factory_device_guards(self, enable_autograd_cache):
        """
        Even when inputs already live on GPU 0, a graph that allocates on an
        unqualified accelerator device must not reuse GPU 0's cache entry when
        GPU 1 is current.
        """
        device_type = self.device_type

        def f(x):
            return x + 1, torch.arange(4, device=device_type)

        def check_outputs(out, idx):
            self.assertEqual(out[0].device, torch.device(f"{device_type}:0"))
            self.assertEqual(out[1].device, torch.device(f"{device_type}:{idx}"))
            self.assertEqual(out[1], torch.arange(4, device=f"{device_type}:{idx}"))

        self._assert_multigpu_cache_miss_then_hit(
            f,
            torch.ones(4, device=f"{device_type}:0"),
            enable_autograd_cache=enable_autograd_cache,
            check_outputs=check_outputs,
        )

    @_skip_if_gpu_unavailable
    @config.patch({"fx_graph_cache": True})
    @config.patch({"fx_graph_remote_cache": False})
    @parametrize("device", (GPU_TYPE, "cpu"))
    def test_constant_handling(self, device):
        """
        Test that different constants are recognized correctly.
        """
        if device == GPU_TYPE and not HAS_GPU:
            raise unittest.SkipTest(f"requires {GPU_TYPE}")

        def fn1(x):
            return x + torch.tensor(list(range(12)), device=device)

        def fn2(x):
            return x + torch.tensor(list(range(1, 13)), device=device)

        a = torch.rand(12, device=device)

        compiled_fn1 = torch.compile(fn1)
        compiled_fn2 = torch.compile(fn2)

        # A call to fn1 should miss in the cache.
        self.assertEqual(fn1(a), compiled_fn1(a))
        self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 1)
        self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 0)

        # A call to fn2 should also miss (the constant is different)
        self.assertEqual(fn2(a), compiled_fn2(a))
        self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 2)
        self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 0)

    @requires_gpu()
    @config.patch({"fx_graph_cache": True})
    @config.patch({"fx_graph_remote_cache": False})
    def test_cache_hit_aligned_and_unaligned_inputs(self):
        """
        A function compiled with an aligned GPU input should share a cache
        entry with the same function called with an unaligned GPU input.

        `inputs_to_check` (derived from the example input's actual alignment)
        used to feed into the cache key, so an aligned vs. unaligned first
        call produced different keys and a second cache miss. It is no longer
        part of the key: codegen still picks the aligned vs. unaligned kernel
        based on the example, but the compiled artifact carries its own runtime
        realignment (copy_if_misaligned for the inputs the kernel assumes
        aligned). The cached graph therefore services both alignments --
        whichever variant compiled first realigns the other at runtime.
        """
        device = GPU_TYPE

        def fn(x):
            return torch.nn.functional.relu(x) * 2

        # Aligned: storage_offset == 0.
        aligned = torch.randn(1024, device=device)
        # Unaligned: storage_offset == 1, so data_ptr is offset by
        # sizeof(float) and is no longer 16-byte aligned.
        unaligned = torch.randn(1024 + 16, device=device)[1:-15]
        self.assertEqual(aligned.data_ptr() % 16, 0)
        self.assertNotEqual(unaligned.data_ptr() % 16, 0)
        self.assertEqual(aligned.shape, unaligned.shape)

        compiled_fn = torch.compile(fn)

        # First call with the aligned tensor: cache miss.
        self.assertEqual(fn(aligned), compiled_fn(aligned))
        self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 1)
        self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 0)

        # Drop in-memory state so the cache lookup is exercised.
        self.reset()

        # Call with the unaligned tensor: should hit.
        self.assertEqual(fn(unaligned), compiled_fn(unaligned))
        self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 1)
        self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 1)

        # And back to aligned: still a hit, same cached graph.
        self.reset()
        self.assertEqual(fn(aligned), compiled_fn(aligned))
        self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 1)
        self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 2)

    @requires_gpu()
    @config.patch({"fx_graph_cache": True})
    @config.patch({"fx_graph_remote_cache": False})
    def test_aligned_unaligned_inputs_no_recompile(self):
        """
        Alignment is deliberately not guarded (storage_offset guards cause
        recompiles), so calling a compiled function in-process with an aligned
        then an unaligned variant of the same input must reuse the same graph
        without recompiling. The unaligned input is realigned at runtime via
        copy_if_misaligned.
        """
        device = GPU_TYPE

        def fn(x):
            return torch.nn.functional.relu(x) * 2

        aligned = torch.randn(1024, device=device)
        unaligned = torch.randn(1024 + 16, device=device)[1:-15]
        self.assertEqual(aligned.data_ptr() % 16, 0)
        self.assertNotEqual(unaligned.data_ptr() % 16, 0)
        self.assertEqual(aligned.shape, unaligned.shape)

        backend = torch._dynamo.testing.CompileCounterWithBackend("inductor")
        compiled_fn = torch.compile(fn, backend=backend)

        self.assertEqual(fn(aligned), compiled_fn(aligned))
        self.assertEqual(backend.frame_count, 1)

        # A differently-aligned input must NOT trigger a recompile.
        self.assertEqual(fn(unaligned), compiled_fn(unaligned))
        self.assertEqual(backend.frame_count, 1)

    @config.patch({"fx_graph_cache": True})
    @config.patch({"fx_graph_remote_cache": False})
    @parametrize("variant", ("v1", "v2"))
    def test_auto_functionalized_caching(self, variant):
        if variant == "v1":
            patch = torch._inductor.config.patch(enable_auto_functionalized_v2=False)
        else:
            if variant != "v2":
                raise AssertionError(f"Expected 'v2', got {variant!r}")
            patch = torch._inductor.config.patch(enable_auto_functionalized_v2=True)

        @torch.library.custom_op("mylib::sin_inplace", mutates_args=["x"])
        def sin_inplace(x: torch.Tensor) -> None:
            x.sin_()

        @torch.library.custom_op("mylib::cos_inplace", mutates_args=["x"])
        def cos_inplace(x: torch.Tensor) -> None:
            x.cos_()

        @torch.compile(fullgraph=True)
        def fn(x, op):
            y = torch.empty_like(x)
            op(y)
            return y

        x = torch.randn(3)

        with patch:
            # A first call should miss in the cache.
            fn(x, sin_inplace)
            self.reset()
            self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 1)
            self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 0)
            self.assertEqual(counters["inductor"]["fxgraph_lookup_write_file"], 0)

            # A second call should hit. (First reset so in-memory guards
            # don't prevent compilation).
            self.reset()
            fn(x, sin_inplace)
            self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 1)
            self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 1)
            self.assertEqual(counters["inductor"]["fxgraph_lookup_write_file"], 1)

            # A third call with different operator should have a cache miss
            self.reset()
            fn(x, cos_inplace)
            self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 2)
            self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 1)
            self.assertEqual(counters["inductor"]["fxgraph_lookup_write_file"], 1)

    @config.patch({"fx_graph_cache": True})
    @config.patch({"fx_graph_remote_cache": False})
    @parametrize("dynamic", (False, True))
    @parametrize("kind", ("functional", "mutating", "effectful", "nested"))
    def test_custom_op_fake_change_misses(self, dynamic, kind):
        """
        A custom op's fake decides the strides the rest of the graph is compiled
        against, so a new fake must miss instead of reusing stale code. Mutating
        and effectful ops reach the graph wrapped in auto_functionalized_v2 and
        with_effects; "nested" calls the op inside a nested_compile_region subgraph.
        """
        keep_strides = False
        name = f"mylib::fake_change_{kind}_{int(dynamic)}"

        @torch.library.custom_op(
            name, mutates_args=["out"] if kind == "mutating" else ()
        )
        def op(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
            if kind == "mutating":  # only this kind writes out
                out.copy_(x)
            if keep_strides:
                return x.clone()
            return x.clone(memory_format=torch.contiguous_format)

        if kind == "effectful":
            lib_ctx = torch.library._scoped_library("mylib", "FRAGMENT")
            lib = lib_ctx.__enter__()
            self.addCleanup(lib_ctx.__exit__, None, None, None)
            torch.library._register_effectful_op(name, _EffectType.ORDERED, lib=lib)

        def call_op(x):
            return op(x * 2, torch.empty_like(x)) + 1

        region = torch.compiler.nested_compile_region(call_op)

        def fn(x):
            if kind == "nested":
                # Two calls: Dynamo inlines a region that is called only once.
                return region(x) + region(x)
            return call_op(x)

        x = torch.randn(64, 32).t()
        op.register_fake(lambda x, out: x.new_empty(x.shape))
        self.assertEqual(torch.compile(fn, dynamic=dynamic)(x), fn(x))
        self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 1)

        # The same fake hits.
        self.reset()
        self.assertEqual(torch.compile(fn, dynamic=dynamic)(x), fn(x))
        self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 1)

        # A fake that keeps the input's strides misses.
        self.reset()
        keep_strides = True
        op.register_fake(lambda x, out: torch.empty_like(x))
        self.assertEqual(torch.compile(fn, dynamic=dynamic)(x), fn(x))
        self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 2)
        self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 1)

    @config.patch({"fx_graph_cache": True})
    @config.patch({"fx_graph_remote_cache": False})
    def test_custom_op_tags_change_misses(self):
        """Adding a layout-constraint tag to a custom op must miss FxGraphCache."""

        @torch.library.custom_op("mylib::tags_change_fx", mutates_args=())
        def op(x: torch.Tensor) -> torch.Tensor:
            return x.clone()

        @op.register_fake
        def _(x: torch.Tensor) -> torch.Tensor:
            return torch.empty_like(x)

        def fn(x):
            return op(x * 2) + 1

        x = torch.randn(64, 32).t()
        self.assertEqual(torch.compile(fn)(x), fn(x))
        self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 1)

        # Same tags must hit before we verify a tag change misses.
        self.reset()
        self.assertEqual(torch.compile(fn)(x), fn(x))
        self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 1)

        # Adding a layout constraint tag can change generated strides, so it must miss.
        self.reset()
        op._opoverload.tags.append(torch.Tag.needs_contiguous_strides)
        self.addCleanup(op._opoverload.tags.remove, torch.Tag.needs_contiguous_strides)
        self.assertEqual(torch.compile(fn)(x), fn(x))
        self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 2)
        self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 1)

    @config.patch({"fx_graph_cache": True})
    @config.patch({"fx_graph_remote_cache": False})
    def test_custom_op_out_variant_change_misses(self):
        with torch.library._scoped_library("mylib_out_change_fx", "FRAGMENT") as lib:
            lib.define("f(Tensor x) -> Tensor")
            lib.define("f_out(Tensor x, Tensor(a!) out) -> ()")
            lib.impl("f", lambda x: x.clone(), "CompositeExplicitAutograd")
            lib.impl(
                "f_out",
                lambda x, out: [out.copy_(x), None][1],
                "CompositeExplicitAutograd",
            )
            lib._register_fake("f", lambda x: torch.empty_like(x))
            op = torch.ops.mylib_out_change_fx.f.default
            out_op = torch.ops.mylib_out_change_fx.f_out.default

            def fn(x):
                return op(x * 2) + 1

            x = torch.randn(8)
            self.assertEqual(torch.compile(fn)(x), fn(x))
            self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 1)

            self.reset()
            self.assertEqual(torch.compile(fn)(x), fn(x))
            self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 1)

            self.reset()
            register_out_variant(op, out_op)
            self.addCleanup(
                torch._library._out_variant._manual_out_variant_registry.pop, op, None
            )
            self.assertEqual(torch.compile(fn)(x), fn(x))
            self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 2)
            self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 1)

    @config.patch({"fx_graph_cache": True})
    @config.patch({"fx_graph_remote_cache": False})
    def test_custom_op_alignment_change_misses(self):
        """Switching a custom op's output from aligned to unaligned must miss."""
        unaligned = False

        @torch.library.custom_op("mylib::align_change_fx", mutates_args=())
        def op(x: torch.Tensor) -> torch.Tensor:
            buf = torch.empty(x.numel() + 1, dtype=x.dtype, device=x.device)
            out = buf[1:] if unaligned else buf[:-1]
            out.copy_(x)
            return out

        def fake_aligned(x: torch.Tensor) -> torch.Tensor:
            return torch.empty(x.numel() + 1, dtype=x.dtype, device=x.device)[:-1]

        def fake_unaligned(x: torch.Tensor) -> torch.Tensor:
            return torch.empty(x.numel() + 1, dtype=x.dtype, device=x.device)[1:]

        def fn(x):
            return op(x) + 1

        x = torch.randn(32)
        op.register_fake(fake_aligned)
        self.assertEqual(torch.compile(fn)(x), fn(x))
        self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 1)

        self.reset()
        self.assertEqual(torch.compile(fn)(x), fn(x))
        self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 1)

        self.reset()
        unaligned = True
        op.register_fake(fake_unaligned)
        self.assertEqual(torch.compile(fn)(x), fn(x))
        self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 2)
        self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 1)

    @requires_gpu_and_triton
    @config.patch({"fx_graph_cache": True})
    @config.patch({"fx_graph_remote_cache": False})
    @with_tf32_off
    def test_flex_attention_caching(self):
        from torch.nn.attention.flex_attention import create_block_mask, flex_attention

        block_mask = create_block_mask(
            lambda b, h, q, kv: q >= kv, None, None, 512, 512
        )

        def score_mod(score, b, h, q, kv):
            return score + (q - kv)

        def fn(q, k, v):
            return flex_attention(q, k, v, score_mod=score_mod, block_mask=block_mask)

        def score_mod2(score, b, h, q, kv):
            return score

        def fn2(q, k, v):
            return flex_attention(q, k, v, score_mod=score_mod2, block_mask=block_mask)

        a, b, c = (torch.randn(1, 4, 512, 64).to(GPU_TYPE) for _ in range(3))
        compiled_fn = torch.compile(fn)
        compiled_fn2 = torch.compile(fn2)

        atol, rtol = 1e-4, 1e-4

        # A first call should miss in the cache.
        self.assertEqual(fn(a, b, c), compiled_fn(a, b, c), atol=atol, rtol=rtol)
        self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 1)
        self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 0)
        self.assertEqual(counters["inductor"]["fxgraph_lookup_write_file"], 0)

        # A second call should hit. (First reset so in-memory guards
        # don't prevent compilation).
        self.reset()
        self.assertEqual(fn(a, b, c), compiled_fn(a, b, c), atol=atol, rtol=rtol)
        self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 1)
        self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 1)
        self.assertEqual(counters["inductor"]["fxgraph_lookup_write_file"], 1)

        # A third call with different score_mod should have a cache miss
        self.reset()
        self.assertEqual(fn2(a, b, c), compiled_fn2(a, b, c), atol=atol, rtol=rtol)
        self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 2)
        self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 1)
        self.assertEqual(counters["inductor"]["fxgraph_lookup_write_file"], 1)

    @requires_gpu()
    @requires_triton()
    @config.patch({"fx_graph_cache": True})
    @config.patch({"fx_graph_remote_cache": False})
    @parametrize("bundle_triton", (False, True))
    def test_higher_order_op_bypass(self, bundle_triton):
        """
        Verify that we bypass the cache when we have a higher order ops
        and that bundler start/end works with a cache bypass.
        """

        def fn(x):
            def true_fn(x: torch.Tensor):
                return x.cos()

            def false_fn(x: torch.Tensor):
                return x.sin()

            return torch.cond(x.shape[0], true_fn, false_fn, (x,))

        with config.patch(
            bundle_triton_into_fx_graph_cache=bundle_triton,
        ):
            compiled_fn = torch.compile(fn, dynamic=True, fullgraph=True)

            x = torch.randn(4, 4, device=GPU_TYPE)
            compiled_fn(x)

            self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 0)
            self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 0)
            self.assertGreater(counters["inductor"]["fxgraph_cache_bypass"], 0)

    @config.patch({"fx_graph_cache": True})
    @config.patch({"fx_graph_remote_cache": False})
    @functorch_config.patch({"enable_autograd_cache": False})
    @parametrize("requires_grad", (False, True))
    def test_with_effects_custom_op_cache_hit(self, requires_grad):
        """
        with_effects wrapping a custom OpOverload is as cacheable as the op
        itself, and the effectful op still runs in program order on a hit.
        """
        logged = []
        with torch.library._scoped_library("mylib", "FRAGMENT") as lib:
            torch.library.define("mylib::log", "(Tensor x, str tag) -> ()", lib=lib)
            lib.impl(
                "log",
                lambda x, tag: logged.append((tag, x.sum().item())),
                "CompositeExplicitAutograd",
            )
            lib.impl("log", lambda x, tag: None, "Meta")
            torch.library._register_effectful_op(
                "mylib::log", _EffectType.ORDERED, lib=lib
            )

            class LogGrad(torch.autograd.Function):
                @staticmethod
                def forward(ctx, x):
                    return x.clone()

                @staticmethod
                def backward(ctx, grad):
                    torch.ops.mylib.log(grad, "grad")
                    return grad

            def fn(x):
                if requires_grad:
                    x = LogGrad.apply(x)
                y = x.sin()
                torch.ops.mylib.log(y, "a")
                z = y.cos()
                torch.ops.mylib.log(z, "b")
                return z.sum()

            def run():
                logged.clear()
                x = torch.arange(8.0, requires_grad=requires_grad)
                out = torch.compile(fn)(x)
                if requires_grad:
                    out.backward()
                return out.detach(), list(logged)

            num_graphs = 2 if requires_grad else 1
            out1, log1 = run()
            self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], num_graphs)
            self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 0)
            self.assertEqual(counters["inductor"]["fxgraph_cache_bypass"], 0)

            counters.clear()
            self.reset()
            out2, log2 = run()
            self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 0)
            self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], num_graphs)
            self.assertEqual(counters["inductor"]["fxgraph_cache_bypass"], 0)

            self.assertEqual(out1, out2)
            self.assertEqual(log1, log2)
            expected = ["a", "b", "grad"] if requires_grad else ["a", "b"]
            self.assertEqual([tag for tag, _ in log2], expected)

    @config.patch({"fx_graph_cache": True})
    @config.patch({"fx_graph_remote_cache": False})
    def test_with_effects_noncacheable_hop_bypass(self):
        """
        with_effects wrapping a non-cacheable HOP still bypasses the cache.
        """

        def fn(x):
            torch._higher_order_ops.print("x: {}", x)
            return x.sin()

        torch.compile(fn)(torch.randn(4))

        self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 0)
        self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 0)
        self.assertGreater(counters["inductor"]["fxgraph_cache_bypass"], 0)

    @requires_gpu()
    @requires_triton()
    @config.patch({"fx_graph_cache": True})
    @config.patch({"fx_graph_remote_cache": False})
    def test_graphsafe_rng_cache_hit(self):
        """graphsafe_run_with_rng_state must not bypass FxGraphCache.

        Activation checkpointing with preserve_rng_state=True inserts
        graphsafe_run_with_rng_state into post-partition graphs when the
        wrapped region contains nondeterministic ops (e.g. SDPA dropout).
        The sibling RNG HOPs (run_and_save_rng_state, run_with_rng_state,
        run_dtensor_rng_op) are all cacheable; this one must be too.
        """
        import torch.nn.functional as F
        from torch.utils.checkpoint import checkpoint

        class SDPADrop(torch.nn.Module):
            def forward(self, q, k, v):
                return F.scaled_dot_product_attention(q, k, v, dropout_p=0.1)

        inner = SDPADrop()
        q = torch.randn(2, 4, 16, 16, device=GPU_TYPE, requires_grad=True)
        k = torch.randn(2, 4, 16, 16, device=GPU_TYPE)
        v = torch.randn(2, 4, 16, 16, device=GPU_TYPE)

        def model(q, k, v):
            return checkpoint(
                inner, q, k, v, use_reentrant=False, preserve_rng_state=True
            )

        def run(q):
            torch.manual_seed(99)
            out = torch.compile(model, fullgraph=True)(q, k, v).sum()
            out.backward()
            return out.detach(), q.grad.clone()

        # Cold compile — fwd and bwd graphs each miss once
        out1, grad1 = run(q)
        q.grad = None

        self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 2)
        self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 0)
        self.assertEqual(counters["inductor"]["fxgraph_cache_bypass"], 0)

        # Warm compile — fwd and bwd graphs each hit
        counters.clear()
        self.reset()

        out2, grad2 = run(q)

        self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 0)
        self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 2)
        self.assertEqual(counters["inductor"]["fxgraph_cache_bypass"], 0)

        self.assertEqual(out1, out2)
        self.assertEqual(grad1, grad2)

        # Different seed through cached code must produce different output —
        # proves the cached artifact is parameterized by runtime RNG state
        q.grad = None
        torch.manual_seed(0)
        out3 = torch.compile(model, fullgraph=True)(q, k, v).sum()
        self.assertFalse(torch.allclose(out1, out3))

    @requires_gpu()
    @requires_triton()
    @config.patch({"fx_graph_cache": True})
    @config.patch({"fx_graph_remote_cache": False})
    @parametrize("bundle_triton", (False, True))
    def test_triton_higher_order_op(self, bundle_triton):
        """
        Verify that we can cache user defined triton kernel higher order op
        """

        def fn(x, y):
            n_elements = x.numel()
            grid = lambda meta: (  # noqa: E731
                triton.cdiv(n_elements, meta["BLOCK_SIZE"]),
            )
            add_kernel[grid](x, y, x, n_elements, BLOCK_SIZE=4)
            return x

        def fn2(x, y):
            n_elements = x.numel()
            grid = lambda meta: (  # noqa: E731
                triton.cdiv(n_elements, meta["BLOCK_SIZE"]),
            )
            sub_kernel[grid](x, y, x, n_elements, BLOCK_SIZE=4)
            return x

        with config.patch(bundle_triton_into_fx_graph_cache=bundle_triton):
            compiled_fn = torch.compile(fn, fullgraph=True)
            compiled_fn2 = torch.compile(fn2, fullgraph=True)

            x = torch.randn(4, device=GPU_TYPE)
            y = torch.randn(4, device=GPU_TYPE)

            compiled_fn(x, y)

            self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 1)
            self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 0)
            self.assertEqual(counters["inductor"]["fxgraph_cache_bypass"], 0)

            # A second call should hit. (First reset so in-memory guards
            # don't prevent compilation).
            self.reset()

            # Clean PyCodeCache and triton kernels
            PyCodeCache.cache_clear()
            shutil.rmtree(os.path.join(cache_dir(), "triton"), ignore_errors=True)

            compiled_fn(x, y)

            self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 1)
            self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 1)
            self.assertEqual(counters["inductor"]["fxgraph_cache_bypass"], 0)

            # A second call should hit. (First reset so in-memory guards
            # don't prevent compilation).
            self.reset()

            # Clean PyCodeCache and triton kernels
            PyCodeCache.cache_clear()
            shutil.rmtree(os.path.join(cache_dir(), "triton"), ignore_errors=True)

            compiled_fn2(x, y)

            self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 2)
            self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 1)
            self.assertEqual(counters["inductor"]["fxgraph_cache_bypass"], 0)

    @requires_gpu()
    @requires_triton()
    @config.patch({"fx_graph_cache": True})
    @config.patch({"fx_graph_remote_cache": False})
    @parametrize("bundle_triton", (False, True))
    def test_triton_higher_order_op_different_configs(self, bundle_triton):
        """
        Verify that user defined triton kernel with
        different configs are cached separately.
        """

        add_kernel1 = triton.autotune(
            configs=[
                triton.Config({"BLOCK_SIZE": 128}, num_stages=3, num_warps=8),
                triton.Config({"BLOCK_SIZE": 128}, num_stages=4, num_warps=4),
            ],
            key=[],
        )(add_kernel)

        add_kernel2 = triton.autotune(
            configs=[
                triton.Config({"BLOCK_SIZE": 64}, num_stages=3, num_warps=8),
                triton.Config({"BLOCK_SIZE": 64}, num_stages=4, num_warps=4),
            ],
            key=[],
        )(add_kernel)

        def fn(x, y):
            n_elements = x.numel()
            grid = lambda meta: (  # noqa: E731
                triton.cdiv(n_elements, meta["BLOCK_SIZE"]),
            )
            add_kernel1[grid](x, y, x, n_elements)
            return x

        def fn2(x, y):
            n_elements = x.numel()
            grid = lambda meta: (  # noqa: E731
                triton.cdiv(n_elements, meta["BLOCK_SIZE"]),
            )
            add_kernel2[grid](x, y, x, n_elements)
            return x

        with config.patch(bundle_triton_into_fx_graph_cache=bundle_triton):
            compiled_fn = torch.compile(fn, fullgraph=True)
            compiled_fn2 = torch.compile(fn2, fullgraph=True)

            x = torch.randn(4, device=GPU_TYPE)
            y = torch.randn(4, device=GPU_TYPE)

            compiled_fn(x, y)

            self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 1)
            self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 0)
            self.assertEqual(counters["inductor"]["fxgraph_cache_bypass"], 0)

            # A second call should hit. (First reset so in-memory guards
            # don't prevent compilation).
            self.reset()

            # Clean PyCodeCache and triton kernels
            PyCodeCache.cache_clear()
            shutil.rmtree(os.path.join(cache_dir(), "triton"), ignore_errors=True)

            compiled_fn(x, y)

            self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 1)
            self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 1)
            self.assertEqual(counters["inductor"]["fxgraph_cache_bypass"], 0)

            # A second call should hit. (First reset so in-memory guards
            # don't prevent compilation).
            self.reset()

            # Clean PyCodeCache and triton kernels
            PyCodeCache.cache_clear()
            shutil.rmtree(os.path.join(cache_dir(), "triton"), ignore_errors=True)

            compiled_fn2(x, y)

            self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 2)
            self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 1)
            self.assertEqual(counters["inductor"]["fxgraph_cache_bypass"], 0)

    @requires_gpu()
    @requires_triton()
    @config.patch({"fx_graph_cache": True})
    @config.patch({"fx_graph_remote_cache": False})
    @config.patch({"compile_threads": 1})
    @parametrize("bundle_triton", (False, True))
    @parametrize("use_static_triton_launcher", (False, True))
    def test_triton_op(self, bundle_triton, use_static_triton_launcher):
        libname = "my_cool_namespace"
        opname = "my_triton_operator"

        @torch._library.triton_op(f"{libname}::{opname}", mutates_args={})
        def add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            output = torch.empty_like(x)
            n_elements = output.numel()

            def grid(meta):
                return (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)

            capture_triton(add_kernel)[grid](x, y, output, n_elements, 16)
            return output

        def f(x, y):
            return add(x, y)

        compile_threads = 1 if use_static_triton_launcher else config.compile_threads
        with config.patch(
            bundle_triton_into_fx_graph_cache=bundle_triton,
            use_static_triton_launcher=use_static_triton_launcher,
            compile_threads=compile_threads,
        ):
            compiled_fn = torch.compile(f, fullgraph=True)

            x = torch.randn(4, device=GPU_TYPE)
            y = torch.randn(4, device=GPU_TYPE)

            compiled_fn(x, y)

            self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 1)
            self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 0)
            self.assertEqual(counters["inductor"]["fxgraph_cache_bypass"], 0)

            # A second call should hit. (First reset so in-memory guards
            # don't prevent compilation).
            self.reset()

            # Clean PyCodeCache and triton kernels
            PyCodeCache.cache_clear()
            shutil.rmtree(os.path.join(cache_dir(), "triton"), ignore_errors=True)

            compiled_fn(x, y)

            self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 1)
            self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 1)
            self.assertEqual(counters["inductor"]["fxgraph_cache_bypass"], 0)

    @config.patch({"fx_graph_cache": True})
    @config.patch({"fx_graph_remote_cache": False})
    def test_generated_kernel_count(self):
        """
        Test that we bump the generated_kernel_count metric on a cache hit.
        """
        torch._logging.set_logs(inductor_metrics=True)

        def fn(x, y):
            return (x * y + y,)

        a = torch.rand(5, 5)
        b = torch.rand(5, 5)

        compiled_fn = torch.compile(fn)

        metrics.reset()
        self.assertEqual(metrics.generated_kernel_count, 0)

        # Verify the "miss" case.
        self.assertEqual(fn(a, b), compiled_fn(a, b))
        self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 0)
        self.assertEqual(metrics.generated_kernel_count, 1)

        # Verify the "hit" case
        self.reset()
        self.assertEqual(fn(a, b), compiled_fn(a, b))
        self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 1)
        self.assertEqual(metrics.generated_kernel_count, 2)
        torch._logging.set_logs()

    @config.patch({"fx_graph_cache": True})
    @config.patch({"fx_graph_remote_cache": False})
    def test_inductor_counters(self):
        """
        Test that we bump the inductor counters on a cache hit.
        """

        def fn(a, b):
            return torch.mm(a, b)

        a = torch.rand(8, 32, device="cpu")
        b = torch.rand(32, 8, device="cpu")

        compiled_fn = torch.compile(fn)

        # Verify the "miss" case.
        self.assertEqual(fn(a, b), compiled_fn(a, b))
        self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 0)

        # Verify the "hit" case.
        self.reset()
        self.assertEqual(fn(a, b), compiled_fn(a, b))
        self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 1)

    @config.patch({"fx_graph_cache": True})
    @config.patch({"fx_graph_remote_cache": False})
    def test_cache_clear(self):
        """
        Test clearing the cache.
        """

        def fn(x, y):
            return (x * y,)

        a = torch.rand(5, 5)
        b = torch.rand(5, 5)

        compiled_fn = torch.compile(fn)

        # A first call should miss in the cache.
        self.assertEqual(fn(a, b), compiled_fn(a, b))
        self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 1)
        self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 0)

        # A second call should hit.
        counters.clear()
        self.reset()
        self.assertEqual(fn(a, b), compiled_fn(a, b))
        self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 0)
        self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 1)

        # Clear the cache; now we should miss.
        counters.clear()
        self.reset()
        torch._inductor.codecache.FxGraphCache.clear()
        self.assertEqual(fn(a, b), compiled_fn(a, b))
        self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 1)
        self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 0)

    @config.patch({"fx_graph_cache": True})
    @config.patch({"fx_graph_remote_cache": False})
    @skipIfCppFakeTensor("no nestedtensor support")
    def test_cache_with_nt(self):
        def gen_nt(r):
            values = torch.randn(r, 16)
            offsets = torch.tensor([0, 2, 3, 6, 13, r])
            return torch.nested.nested_tensor_from_jagged(values, offsets)

        def fn(nt):
            if nt.values().size(0) % 16 == 0:
                return nt.sin()
            return nt.cos()

        inp1 = gen_nt(19)
        inp2 = gen_nt(20)

        counters.clear()
        torch.compile(fn)(inp1)
        torch.compile(fn)(inp2)
        self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 1)
        self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 0)

        self.reset()
        counters.clear()
        torch.compile(fn)(inp1)
        torch.compile(fn)(inp2)
        self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 0)
        self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 1)

    @config.patch({"fx_graph_cache": True})
    @config.patch({"fx_graph_remote_cache": False})
    def test_cache_with_symint_non_arg_guard(self):
        def fn(x, ref_id):
            self_id = 22
            if self_id == ref_id:
                x = torch.mul(x, 1.0)
            else:
                x = torch.mul(x, 0)
            return x

        x = torch.ones(2)

        counters.clear()
        torch.compile(fn, fullgraph=True, dynamic=True)(x, 2)
        self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 1)
        self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 0)

        self.reset()
        counters.clear()
        torch.compile(fn, fullgraph=True, dynamic=True)(x, 2)
        self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 0)
        self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 1)

    @config.patch({"fx_graph_cache": True})
    @config.patch({"fx_graph_remote_cache": False})
    def test_cache_guard(self):
        def f(x, val):
            if val > 5:
                return x.sin()
            else:
                return x.cos()

        x = torch.ones(2)
        a = torch.compile(f, dynamic=True)(x, 6)
        self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 1)
        self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 0)

        self.reset()
        counters.clear()
        b = torch.compile(f, dynamic=True)(x, 4)
        self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 1)
        self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 0)

        self.assertNotEqual(a, b)

    @config.patch({"fx_graph_cache": False, "fx_graph_remote_cache": False})
    @requires_gpu_and_triton
    @unittest.expectedFailure  # TODO: pass in optimize_mem at runtime
    def test_async_compile_cache(self):
        class SimpleFunction(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                return x * 2

            @staticmethod
            def backward(ctx, grad_output):
                return grad_output * 2

        x = torch.rand([10], requires_grad=True, device=self.device_type)
        counters.clear()

        sf = SimpleFunction
        out = torch.compile(sf.apply)(x)
        out.sum().backward()

        self.assertEqual(counters["inductor"]["async_compile_cache_miss"], 1)
        self.assertEqual(counters["inductor"]["async_compile_cache_hit"], 1)

    @config.patch({"fx_graph_cache": True})
    def test_cache_guard_overspec(self):
        b = torch.tensor([0, 2, 4, 6, 8])

        @torch.compile
        class MyModel(torch.nn.Module):
            def forward(self, x):
                return torch.isin(x, b)

        model = MyModel()

        counters.clear()

        for i in range(1, 5):
            model(torch.arange(i))

        self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 2)
        self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 0)

        self.reset()
        counters.clear()

        for i in range(1, 5):
            model(torch.arange(i))

        self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 0)
        self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 2)

    @config.patch({"fx_graph_cache": True})
    @config.patch({"fx_graph_remote_cache": False})
    def test_cache_guard_sqrt_no_recompilation(self):
        """
        Verify that guards containing OpaqueUnaryFn_sqrt (math.sqrt)
        do not cause spurious recompilations when loaded from cache.

        Previously, the guard printer emitted math.sqrt(...) for
        OpaqueUnaryFn_sqrt, which when re-evaluated with SymInt inputs during
        cache hit would force concretization/specialization of the symbol,
        creating guards like `sym_float(size) == <concrete_value>` that didn't
        exist in the original program. This caused a cache miss + recompilation
        for every unique input size.

        The fix emits torch._sym_sqrt(...) which propagates symbolically
        without forcing specialization.

        See https://github.com/pytorch/pytorch/issues/152435
        """
        import math

        def func(x):
            y = math.ceil((x.numel() // 5) / (math.ceil(math.sqrt(x.numel())))) > 64
            if y:
                return x * 5, y
            else:
                return x * 10, y

        compiled_fn = torch.compile(func, dynamic=True)

        # Warm up the cache with one size
        compiled_fn(torch.rand(1000000))
        self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 1)

        # Simulate a new process loading from cache
        self.reset()
        counters.clear()

        compiled_fn2 = torch.compile(func, dynamic=True)
        # First call should hit the cache
        compiled_fn2(torch.rand(2000000))
        self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 1)
        self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 0)

        # Subsequent calls with different sizes should NOT recompile.
        # Before the fix, each new size would create a spurious guard
        # `sym_float(size) == <value>` causing a recompilation.
        for size in [3000000, 5000000, 6000000, 7000000]:
            compiled_fn2(torch.rand(size))

        # All subsequent calls should reuse the already-loaded compiled graph
        # without any additional cache misses or dynamo recompilations.
        self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 0)

    @_skip_if_gpu_unavailable
    @decorateIf(
        unittest.skip("mkldnn tensors unsupported"),
        lambda params: params["device"] == "cpu"
        and torch.backends.mkldnn.is_available()
        and torch.ops.mkldnn._is_mkldnn_fp16_supported(),
    )
    @config.patch({"fx_graph_cache": True})
    @config.patch({"fx_graph_remote_cache": False})
    @config.patch({"freezing": True})
    @parametrize("device", (GPU_TYPE, "cpu"))
    @parametrize("inlinable", (True, False))
    def test_freezing(self, device, inlinable):
        if device == GPU_TYPE and not HAS_GPU:
            raise unittest.SkipTest(f"requires {GPU_TYPE}")

        # For machines with mkldnn_fp16 support, weight_pack in mkldnn_fusion.py causes
        # the creation of a mkldnn format tensor which the current implementation does
        # not support.
        if (
            device == "cpu"
            and torch.backends.mkldnn.is_available()
            and torch.ops.mkldnn._is_mkldnn_fp16_supported()
        ):
            raise unittest.SkipTest("mkldnn tensors unsupported")

        # The shape of the frozen constant determines if it will be inlined.
        shape = (4,) if inlinable else (8, 8)

        class MM(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.param = torch.nn.Parameter(torch.rand(shape))

            def forward(self, x):
                return x @ self.param

        dtype = torch.float16

        # Populate a cache entry.
        mod1 = MM().to(device=device, dtype=dtype)
        with torch.no_grad():
            x = torch.rand(shape).to(device=device, dtype=dtype)
            out0 = mod1(x)
            out1 = torch.compile(mod1)(x)
            self.assertEqual(out0, out1)

        self.assertEqual(counters["inductor"]["fxgraph_cache_bypass"], 0)
        self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 1)
        self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 0)

        counters.clear()
        self.reset()

        # Same nn.Module, but with different parameters. In the case that the param can
        # be inlined, we should consider the actual tensor value and we expect a cache
        # miss (because the values are different here). If the param cannot be inlined,
        # then we consider only the tensor metadata and we expect a cache hit.
        mod2 = MM().to(device=device, dtype=dtype)
        self.assertNotEqual(mod1.param, mod2.param)

        with torch.no_grad():
            x = torch.rand(shape).to(device=device, dtype=dtype)
            out0 = mod2(x)
            out1 = torch.compile(mod2)(x)
            self.assertEqual(out0, out1)

        self.assertEqual(counters["inductor"]["fxgraph_cache_bypass"], 0)
        self.assertEqual(
            counters["inductor"]["fxgraph_cache_miss"], 1 if inlinable else 0
        )
        self.assertEqual(
            counters["inductor"]["fxgraph_cache_hit"], 0 if inlinable else 1
        )


@instantiate_parametrized_tests
class TestStandaloneCompile(TestCase):
    def setUp(self):
        super().setUp()
        counters.clear()
        PatchCaches.setUp()
        CacheArtifactManager.clear()

    def tearDown(self):
        super().tearDown()
        PatchCaches.tearDown()

    def reset(self):
        AOTAutogradCache.clear()
        PyCodeCache.cache_clear(purge=True)
        torch._dynamo.reset()
        clear_caches()

    def capture(self, fn, dynamic=None):
        def inner(*args):
            gm = None
            actual_args = None
            kwargs = None

            def backend(gm_, args_, **kwargs_):
                nonlocal gm
                nonlocal actual_args
                nonlocal kwargs
                gm = gm_
                actual_args = args_
                kwargs = kwargs_
                return gm

            _ = torch.compile(fn, fullgraph=True, backend=backend, dynamic=dynamic)(
                *args
            )
            return gm, actual_args, kwargs

        return inner

    @_skip_if_gpu_unavailable
    @decorateIf(
        unittest.skip("AOT mode does not support unpacked format"),
        lambda params: params["is_aot"] and params["format"] == "unpacked",
    )
    @config.patch({"fx_graph_cache": True})
    @config.patch({"fx_graph_remote_cache": False})
    @functorch_config.patch({"enable_autograd_cache": True})
    @parametrize("device", (GPU_TYPE, "cpu"))
    @parametrize("format", ("binary", "unpacked"))
    @parametrize("dynamic", (False, True))
    @parametrize("graph_partition", (False, True))
    @parametrize("is_aot", (False, True))
    def test_basic(
        self,
        device: str,
        format: str,
        dynamic: bool,
        graph_partition: bool,
        is_aot: bool,
    ) -> None:
        if device == GPU_TYPE and not HAS_GPU:
            raise unittest.SkipTest(f"requires {GPU_TYPE}")

        # AOT mode does not support unpacked format
        if is_aot and format == "unpacked":
            raise unittest.SkipTest("AOT mode does not support unpacked format")

        mod = torch.nn.Linear(1, 3, device=device)
        x = torch.randn(4, 1, device=device)
        if dynamic:
            torch._dynamo.mark_dynamic(x, 0)

        def f(x):
            with torch.no_grad():
                return mod(x), x.sin()

        eager_out = f(x)

        with (
            # On Windows a loaded DLL can't be deleted; the CPU kernel or Triton .pyd
            # in this cache dir stays loaded (CPython never unloads extension modules).
            tempfile.TemporaryDirectory(ignore_cleanup_errors=IS_WINDOWS) as temp_dir,
            config.patch(graph_partition=graph_partition),
        ):
            path = (
                temp_dir
                if format == "unpacked"
                else os.path.join(temp_dir, "compiled_artifact.bin")
            )
            with fresh_cache():
                gm, args, kwargs = self.capture(f)(x)
                if kwargs:
                    raise AssertionError

                compiled_artifact = torch._inductor.standalone_compile(
                    gm, args, aot=is_aot
                )
                compiled_artifact.save(path=path, format=format)

            self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 0)

            with fresh_cache():
                loaded = torch._inductor.CompiledArtifact.load(path=path, format=format)
                if dynamic:
                    concrete_args = [
                        4 if isinstance(a, torch.SymInt) else a for a in args
                    ]
                else:
                    concrete_args = args
                compiled_out = loaded(*concrete_args)
                self.assertEqual(eager_out, compiled_out)

            if not is_aot:
                self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 1)

    @config.patch({"fx_graph_cache": True})
    @config.patch({"fx_graph_remote_cache": False})
    @functorch_config.patch({"enable_autograd_cache": True})
    def test_is_saveable(self) -> None:
        mod = torch.nn.Linear(1, 3)
        x = torch.randn(4, 1)

        @torch._dynamo.allow_in_graph
        def uncacheable(x):
            return x.sin()

        def f(x):
            with torch.no_grad():
                result = mod(x)
                return uncacheable(result)

        with fresh_cache():
            gm, args, kwargs = self.capture(f)(x)
            if kwargs:
                raise AssertionError

            compiled_artifact = torch._inductor.standalone_compile(gm, args)

            self.assertFalse(compiled_artifact.is_saveable())

            with tempfile.TemporaryDirectory() as temp_dir:
                path = os.path.join(temp_dir, "new_dir")
                with self.assertRaisesRegex(RuntimeError, "not serializable"):
                    compiled_artifact.save(path=path, format="unpacked")

    @config.patch({"fx_graph_cache": True})
    @config.patch({"fx_graph_remote_cache": False})
    @functorch_config.patch({"enable_autograd_cache": True})
    @parametrize("dynamic", (False, True))
    @parametrize("is_aot", (False, True))
    def test_call_in_backend(self, dynamic: bool, is_aot: bool) -> None:
        mod = torch.nn.Linear(1, 3)
        x = torch.randn(4, 1)
        if dynamic:
            torch._dynamo.mark_dynamic(x, 0)

        def f(x):
            with torch.no_grad():
                return mod(x)

        eager_out = f(x)

        def backend(gm, args, **kwargs):
            return torch._inductor.standalone_compile(gm, args, aot=is_aot)

        with fresh_cache():
            compiled_out = torch.compile(f, fullgraph=True, backend=backend)(x)
            self.assertEqual(eager_out, compiled_out)

    @config.patch({"fx_graph_cache": True})
    @config.patch({"fx_graph_remote_cache": False})
    @functorch_config.patch({"enable_autograd_cache": True})
    @parametrize("donate", (False, True))
    def test_donate_graph_module(self, donate: bool) -> None:
        mod = torch.nn.Linear(1, 3)
        x = torch.randn(4, 1)

        def f(x):
            with torch.no_grad():
                return mod(x)

        eager_out = f(x)

        with fresh_cache():
            gm, args, kwargs = self.capture(f)(x)
            if kwargs:
                raise AssertionError

            # compile_fx mutates the graph module (e.g. adds
            # mutation_region_id to node metadata). Use this as a
            # fingerprint to detect mutation.
            def has_mutation_region_ids(gm):
                return any("mutation_region_id" in n.meta for n in gm.graph.nodes)

            before = has_mutation_region_ids(gm)

            compiled_artifact = torch._inductor.standalone_compile(
                gm, args, donate_graph_module=donate
            )
            compiled_out = compiled_artifact(*args)
            self.assertEqual(eager_out, compiled_out[0])

            after = has_mutation_region_ids(gm)
            if donate:
                self.assertNotEqual(before, after)
            else:
                self.assertEqual(before, after)

    @config.patch({"fx_graph_cache": True})
    @config.patch({"fx_graph_remote_cache": False})
    @functorch_config.patch({"enable_autograd_cache": True})
    def test_save_in_new_path(self) -> None:
        mod = torch.nn.Linear(1, 3)
        x = torch.randn(4, 1)

        def f(x):
            with torch.no_grad():
                return mod(x)

        eager_out = f(x)

        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "new_dir")
            with fresh_cache():
                gm, args, kwargs = self.capture(f)(x)
                if kwargs:
                    raise AssertionError

                compiled_artifact = torch._inductor.standalone_compile(gm, args)
                compiled_artifact.save(path=path, format="unpacked")

            self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 0)

            with fresh_cache():
                loaded = torch._inductor.CompiledArtifact.load(
                    path=path, format="unpacked"
                )
                compiled_out = loaded(*args)[0]
                self.assertEqual(eager_out, compiled_out)

    @config.patch({"fx_graph_cache": True})
    @config.patch({"fx_graph_remote_cache": False})
    @functorch_config.patch({"enable_autograd_cache": True})
    def test_save_training_artifact_compiles_backward(self) -> None:
        mod = torch.nn.Linear(4, 3)
        x = torch.randn(2, 4)
        eager_out = mod(x).detach()

        # On Windows a loaded DLL can't be deleted; the CPU kernel .pyd loaded from
        # this cache dir stays loaded (CPython never unloads extension modules).
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=IS_WINDOWS) as temp_dir:
            with fresh_cache():
                gm, args, kwargs = self.capture(mod)(x)
                if kwargs:
                    raise AssertionError

                compiled_artifact = torch._inductor.standalone_compile(gm, args)
                self.assertTrue(compiled_artifact.is_saveable())
                compiled_artifact.save(path=temp_dir, format="unpacked")

            with fresh_cache():
                mod.zero_grad(set_to_none=True)
                loaded = torch._inductor.CompiledArtifact.load(
                    path=temp_dir, format="unpacked"
                )
                compiled_out = loaded(*args)[0]
                self.assertEqual(eager_out, compiled_out)

                compiled_out.sum().backward()
                self.assertEqual(
                    mod.weight.grad, torch.ones_like(eager_out).t().matmul(x)
                )
                self.assertEqual(mod.bias.grad, torch.full_like(mod.bias, x.shape[0]))

    @_skip_if_gpu_unavailable
    @config.patch({"fx_graph_cache": True})
    @config.patch({"fx_graph_remote_cache": False})
    @functorch_config.patch({"enable_autograd_cache": True})
    @parametrize("device", (GPU_TYPE, "cpu"))
    def test_modify_unpacked_file(self, device: str) -> None:
        if device == GPU_TYPE and not HAS_GPU:
            raise unittest.SkipTest(f"requires {GPU_TYPE}")

        x = torch.ones(4, device=device)

        def f(x):
            with torch.no_grad():
                return 2 * x, x.sin()

        eager_out = f(x)

        # On Windows a loaded DLL can't be deleted; the CPU kernel or Triton .pyd
        # in this cache dir stays loaded (CPython never unloads extension modules).
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=IS_WINDOWS) as temp_dir:
            with fresh_cache():
                gm, args, kwargs = self.capture(f)(x)
                if kwargs:
                    raise AssertionError

                compiled_artifact = torch._inductor.standalone_compile(gm, args)
                compiled_out = compiled_artifact(*args)
                self.assertEqual(eager_out, compiled_out)

                compiled_artifact.save(path=temp_dir, format="unpacked")

            self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 0)

            with fresh_cache():
                # Now modify the output file and expect to see the changes
                for subdir in os.listdir(temp_dir):
                    if subdir in ["aotautograd", "fxgraph"]:
                        continue
                    subdir_path = os.path.join(temp_dir, subdir)
                    for file in os.listdir(subdir_path):
                        file_path = os.path.join(subdir_path, file)
                        if not os.path.isfile(file_path):
                            raise AssertionError
                        with open(file_path) as f:
                            file_contents = f.read()
                        if device == GPU_TYPE:
                            file_contents = file_contents.replace(
                                "2.0, tl.float32", "8.0, tl.float32"
                            )
                        else:
                            if device != "cpu":
                                raise AssertionError(f"Expected 'cpu', got {device!r}")
                            file_contents = file_contents.replace(
                                "auto tmp1 = static_cast<float>(2.0);",
                                "auto tmp1 = static_cast<float>(8.0);",
                            )
                        with open(file_path, "w") as f:
                            f.write(file_contents)

                loaded = torch._inductor.CompiledArtifact.load(
                    path=temp_dir, format="unpacked"
                )
                compiled_out = loaded(*args)
                self.assertEqual(4 * eager_out[0], compiled_out[0])

            self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 1)

    @unittest.skipIf(IS_FBCODE, "torch import error")
    @config.patch({"fx_graph_cache": True})
    @config.patch({"fx_graph_remote_cache": False})
    @functorch_config.patch({"enable_autograd_cache": True})
    def test_different_process(self):
        x = torch.ones(4, 1)

        def f(x):
            return x.sin() * 2

        gm, args, kwargs = self.capture(f)(x)
        if kwargs:
            raise AssertionError

        with tempfile.TemporaryDirectory() as temp_dir:
            path = normalize_path_separator(
                os.path.join(temp_dir, "compiled_artifact.bin")
            )

            with fresh_cache():
                compiled_artifact = torch._inductor.standalone_compile(gm, args)
                compiled_artifact.save(path=path)

            script = f"""
import torch
from torch._inductor.utils import fresh_cache

arg = torch.ones(4, 1)
with fresh_cache():
    loaded = torch._inductor.CompiledArtifact.load(path="{path}")
    compiled_result = loaded(arg)[0]

eager_result = arg.sin() * 2

if not torch.allclose(eager_result, compiled_result, atol=0.1, rtol=0.01):
    raise RuntimeError("tensors do not match")
"""
            try:
                subprocess.check_output(
                    [sys.executable, "-c", script],
                    stderr=subprocess.STDOUT,
                    cwd=os.path.dirname(os.path.realpath(__file__)),
                )
            except subprocess.CalledProcessError as e:
                self.fail(
                    msg=(
                        "Subprocess exception while attempting to run test: "
                        + e.output.decode("utf-8")
                    )
                )

    @config.patch({"fx_graph_cache": True})
    @config.patch({"fx_graph_remote_cache": False})
    @functorch_config.patch({"enable_autograd_cache": True})
    @parametrize("is_aot", (False, True))
    def test_dynamic_shapes_from_graph(self, is_aot: bool):
        def f(x):
            return x.shape[0] * x

        x = torch.ones(3)
        torch._dynamo.mark_dynamic(x, 0)
        with fresh_cache():
            # captured graph is lambda x, s0: x * s0
            gm, args, kwargs = self.capture(f)(x)
            if kwargs:
                raise AssertionError

        compiled_artifact = torch._inductor.standalone_compile(
            gm, args, dynamic_shapes="from_graph", aot=is_aot
        )
        x = torch.ones(4)
        (result,) = compiled_artifact(x, 4)
        self.assertEqual(result, x * 4)

    @config.patch({"fx_graph_cache": True})
    @config.patch({"fx_graph_remote_cache": False})
    @functorch_config.patch({"enable_autograd_cache": True})
    @functorch_config.patch({"autograd_cache_normalize_inputs": True})
    @parametrize("is_aot", (False, True))
    def test_split_module(self, is_aot):
        class Mod(torch.nn.Module):
            def forward(self, x, a0, a1, b0, b1, c0, c1):
                x = x + (a0**2) + (a1 / 2)
                x = x + (b0**2) + (b1 / 2)
                x = x + (c0**2) + (c1 / 2)
                return x

        def t():
            return torch.randn([])

        x = t()
        a0 = t()
        a1 = t()
        b0 = t()
        b1 = t()
        c0 = t()
        c1 = t()

        example_inputs = (x, a0, a1, b0, b1, c0, c1)
        gm, inps, _ = self.capture(Mod())(*example_inputs)

        # Partition by data dependency: nodes depending on a0/a1 -> 0,
        # b0/b1 -> 1, c0/c1 -> 2. This produces 3 structurally identical
        # subgraphs regardless of canonicalized node order.
        placeholder_group = {}
        for node in gm.graph.nodes:
            if node.op == "placeholder":
                name = node.name
                if "a0" in name or "a1" in name:
                    placeholder_group[node] = 0
                elif "b0" in name or "b1" in name:
                    placeholder_group[node] = 1
                elif "c0" in name or "c1" in name:
                    placeholder_group[node] = 2
                else:
                    placeholder_group[node] = -1

        node_group: dict = {}

        def get_group(node):
            if node in node_group:
                return node_group[node]
            if node.op == "placeholder":
                return placeholder_group[node]
            if node.op == "output":
                return -1
            groups = {get_group(a) for a in node.all_input_nodes}
            groups.discard(-1)
            g = max(groups) if groups else -1
            node_group[node] = g
            return g

        def split_fn(node):
            return max(get_group(node), 0)

        split = torch.fx.passes.split_module.split_module(
            gm,
            gm,
            split_fn,
            keep_original_node_name=False,
            keep_original_input_name=False,
        )

        # Derive each submodule's inputs from the split graph's
        # call_module args rather than hardcoding the order, which
        # depends on canonicalization.
        node_to_val = {}
        ph_idx = 0
        for n in split.graph.nodes:
            if n.op == "placeholder":
                node_to_val[n] = inps[ph_idx]
                ph_idx += 1

        for call_node in split.graph.nodes:
            if call_node.op != "call_module":
                continue
            submod = getattr(split, call_node.target)
            submod_inputs = tuple(node_to_val[a] for a in call_node.args)
            compiled = torch._inductor.standalone_compile(
                submod,
                submod_inputs,
                aot=is_aot,
            )
            node_to_val[call_node] = compiled(*submod_inputs)

        output_node = next(n for n in split.graph.nodes if n.op == "output")
        y = node_to_val[output_node.args[0][0]]
        if not is_aot:
            # fx graph cache doesn't run in AOT mode
            self.assertEqual(counters["inductor"]["fxgraph_cache_bypass"], 0)
            self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 1)
            self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 2)
        # TODO: split_module causes ca1 and ca2 to have different type annotations
        # for the parameter x, so we can only AOTAutogradCache cache hit once instead of twice
        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 2)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 2)

        expected = Mod()(*example_inputs)
        self.assertEqual(y, expected)

    @config.patch({"fx_graph_cache": True})
    @config.patch({"fx_graph_remote_cache": False})
    @functorch_config.patch({"enable_autograd_cache": True})
    @parametrize("is_aot", (False, True))
    @parametrize("config_patches", [True, False])
    def test_dynamic_shapes_from_example_inputs(self, config_patches, is_aot):
        def f(x):
            return x.shape[0] * x

        x = torch.ones(3)
        torch._dynamo.mark_dynamic(x, 0)
        with fresh_cache():
            # captured graph is lambda s0, x: x * s0
            gm, args, kwargs = self.capture(f)(x)
            if kwargs:
                raise AssertionError

        if config_patches:
            config_patches = {"fx_graph_cache": True}
        else:
            config_patches = None

        # specialized on example inputs
        compiled_artifact = torch._inductor.standalone_compile(
            gm,
            (5, torch.ones(4)),
            dynamic_shapes="from_example_inputs",
            options={"config_patches": config_patches},
            aot=is_aot,
        )
        x = torch.ones(4)
        (result,) = compiled_artifact(3, x)
        # int 5 was baked in!
        self.assertEqual(result, x * 5)

        # size 4 was baked in
        with self.assertRaisesRegex(AssertionError, "expected size 5==4"):
            x = torch.randn(5)
            (result,) = compiled_artifact(4, x)

    def test_dynamic_shapes_from_example_inputs_fake_mode(self):
        def f(x):
            return x + 1

        gm = torch.fx.symbolic_trace(f)
        fake_mode = FakeTensorMode(shape_env=ShapeEnv())
        fake_x = fake_mode.from_tensor(torch.ones(4), static_shapes=True)

        seen_fake_modes = []
        seen_ignore_shape_env = []

        def fake_compile_fx(gm, example_inputs, **kwargs):
            seen_fake_modes.append(torch._guards.TracingContext.get().fake_mode)
            seen_ignore_shape_env.append(kwargs["ignore_shape_env"])
            self.assertIs(example_inputs[0], fake_x)
            return lambda *args: args

        with mock.patch(
            "torch._inductor.compile_fx.compile_fx", side_effect=fake_compile_fx
        ):
            torch._inductor.standalone_compile(
                gm,
                (fake_x,),
                dynamic_shapes="from_example_inputs",
                fake_mode=fake_mode,
            )

        self.assertEqual(seen_ignore_shape_env, [True])
        self.assertIs(seen_fake_modes[0], fake_mode)

        seen_fake_modes.clear()
        seen_ignore_shape_env.clear()
        with mock.patch(
            "torch._inductor.compile_fx.compile_fx", side_effect=fake_compile_fx
        ):
            torch._inductor.standalone_compile(
                gm,
                (fake_x,),
                dynamic_shapes="from_example_inputs",
            )

        self.assertEqual(seen_ignore_shape_env, [True])
        self.assertIsNot(seen_fake_modes[0], fake_mode)
        self.assertIs(
            maybe_get_fake_mode(seen_fake_modes[0].from_tensor(torch.ones(1))),
            seen_fake_modes[0],
        )
        self.assertIsNotNone(seen_fake_modes[0].shape_env)

    def test_dynamic_shapes_from_graph_tensor_subclass_fake_mode(self):
        @torch._dynamo.allow_in_graph
        def to_subclass(x):
            return TwoTensor(x.clone(), x.clone())

        def f(x):
            return to_subclass(x).view(-1)

        x = torch.ones(2)
        torch._dynamo.mark_dynamic(x, 0)
        with fresh_cache():
            gm, args, kwargs = self.capture(f, dynamic=True)(x)
            if kwargs:
                raise AssertionError

        output_node = next(iter(reversed(gm.graph.nodes)))
        value_node = output_node.args[0][0]
        self.assertIsInstance(value_node, torch.fx.Node)
        output_example_value = value_node.meta["example_value"]
        self.assertIsInstance(output_example_value, TwoTensor)
        fake_mode = maybe_get_fake_mode(output_example_value.a)
        self.assertIsNotNone(fake_mode)

        seen_fake_modes = []

        def fake_compile_fx(gm, example_inputs, **kwargs):
            seen_fake_modes.append(torch._guards.TracingContext.get().fake_mode)
            return lambda *args: args

        with mock.patch(
            "torch._inductor.compile_fx.compile_fx", side_effect=fake_compile_fx
        ):
            torch._inductor.standalone_compile(gm, args, dynamic_shapes="from_graph")

        self.assertIs(seen_fake_modes[0], fake_mode)

    def test_standalone_compile_fake_mode_requires_shape_env(self):
        def f(x):
            return x + 1

        gm = torch.fx.symbolic_trace(f)

        with self.assertRaisesRegex(
            ValueError,
            "fake_mode.*ShapeEnv",
        ):
            torch._inductor.standalone_compile(
                gm,
                (torch.ones(4),),
                dynamic_shapes="from_example_inputs",
                fake_mode=FakeTensorMode(),
            )

    def test_standalone_compile_fake_mode_requires_from_example_inputs(self):
        def f(x):
            return x + 1

        gm = torch.fx.symbolic_trace(f)
        fake_mode = FakeTensorMode(shape_env=ShapeEnv())

        with self.assertRaisesRegex(
            ValueError,
            'fake_mode.*dynamic_shapes="from_example_inputs"',
        ):
            torch._inductor.standalone_compile(
                gm,
                (torch.ones(4),),
                dynamic_shapes="from_graph",
                fake_mode=fake_mode,
            )

    @config.patch({"fx_graph_cache": True})
    @config.patch({"fx_graph_remote_cache": False})
    @functorch_config.patch({"enable_autograd_cache": True})
    @parametrize("is_aot", (True, False))
    @parametrize("dynamic_shapes", ["from_graph", "from_example_inputs"])
    def test_static_shapes(self, dynamic_shapes, is_aot):
        def f(x):
            return x.shape[0] * x

        static_x = torch.randn(3)
        with fresh_cache():
            # static_gm is lambda x: x * 3
            static_gm, args, kwargs = self.capture(f, dynamic=False)(static_x)
            if kwargs:
                raise AssertionError
        compiled_artifact = torch._inductor.standalone_compile(
            static_gm, [static_x], dynamic_shapes=dynamic_shapes, aot=is_aot
        )
        x = torch.randn(3)
        (result,) = compiled_artifact(x)
        self.assertEqual(result, x * 3)
        with self.assertRaisesRegex(AssertionError, "expected size 4==3"):
            x = torch.randn(4)
            (result,) = compiled_artifact(x)

    @config.patch({"fx_graph_cache": True})
    @config.patch({"fx_graph_remote_cache": False})
    @functorch_config.patch({"enable_autograd_cache": True})
    @parametrize("is_aot", (True, False))
    @parametrize("dynamic_shapes", ["from_tracing_context", "from_graph"])
    def test_backend(self, dynamic_shapes, is_aot):
        def f(x):
            return x.shape[0] * x

        x = torch.randn(3)
        torch._dynamo.mark_dynamic(x, 0)

        def backend(gm, args, **kwargs):
            compiled_artifact = torch._inductor.standalone_compile(
                gm, args, dynamic_shapes=dynamic_shapes, aot=is_aot
            )
            y = torch.randn(4)
            (result,) = compiled_artifact(y, 4)
            self.assertEqual(result, y * 4)
            return compiled_artifact

        torch._dynamo.reset()
        _ = torch.compile(f, backend=backend)(x)

    @config.patch({"fx_graph_cache": True})
    @config.patch({"fx_graph_remote_cache": False})
    @functorch_config.patch({"enable_autograd_cache": True})
    @parametrize("is_aot", (True, False))
    def test_backend_dynamic_shapes_from_example_inputs(self, is_aot):
        def f(x):
            return x.shape[0] * x

        x = torch.ones(4)
        torch._dynamo.mark_dynamic(x, 0)

        def backend(gm, args, **kwargs):
            example_inputs = [
                5 if isinstance(a, (int, torch.SymInt)) else torch.ones(4) for a in args
            ]
            compiled_artifact = torch._inductor.standalone_compile(
                gm, example_inputs, dynamic_shapes="from_example_inputs", aot=is_aot
            )
            y = torch.ones(4)
            call_args = [4 if isinstance(a, (int, torch.SymInt)) else y for a in args]
            (result,) = compiled_artifact(*call_args)
            # 5 was baked in
            self.assertEqual(result, y * 5)

            # shape of y was baked in
            with self.assertRaisesRegex(AssertionError, "expected size 5==4"):
                y = torch.ones(5)
                call_args = [
                    4 if isinstance(a, (int, torch.SymInt)) else y for a in args
                ]
                (result,) = compiled_artifact(*call_args)

            return compiled_artifact

        torch._dynamo.reset()
        _ = torch.compile(f, backend=backend)(x)

    @config.patch({"fx_graph_cache": True})
    @config.patch({"fx_graph_remote_cache": False})
    @functorch_config.patch({"enable_autograd_cache": True})
    @parametrize(
        "dynamic_shapes", ["from_tracing_context", "from_graph", "from_example_inputs"]
    )
    def test_backend_static_shapes(self, dynamic_shapes):
        # on static_x, all of these options should produce a static graph,
        # but it's a bit hard to tell, so these are just smoke tests.
        static_x = torch.randn(3)

        def f(x):
            return x.shape[0] * x

        def backend(gm, args, **kwargs):
            return torch._inductor.standalone_compile(
                gm, args, dynamic_shapes=dynamic_shapes
            )

        result = torch.compile(f, backend=backend)(static_x)
        self.assertEqual(result, static_x * 3)

    @config.patch({"fx_graph_cache": True})
    @config.patch({"fx_graph_remote_cache": False})
    def test_custom_pass_handling(self):
        """
        Test that properly-registered custom hooks allow caching.
        """

        class TestCustomGraphPass(CustomGraphPass):
            def __call__(self, graph: torch.fx.graph.Graph) -> None:
                return None

            def uuid(self) -> bytes | str | None:
                return "uuid"

        def fn(a, b):
            return torch.mm(a, b)

        a = torch.rand(8, 32, device="cpu")
        b = torch.rand(32, 8, device="cpu")
        compiled_fn = torch.compile(fn)

        # The cache should be bypassed if a custom hook doesn't use CustomGraphPass.
        with config.patch({"post_grad_custom_pre_pass": lambda x: x}):
            self.assertEqual(fn(a, b), compiled_fn(a, b))
            self.assertEqual(counters["inductor"]["fxgraph_cache_bypass"], 1)
            self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 0)
            self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 0)

        # With proper usage, we expect normal caching.
        custom_pass = TestCustomGraphPass()
        with config.patch(
            {
                "post_grad_custom_pre_pass": custom_pass,
                "post_grad_custom_post_pass": custom_pass,
                "joint_custom_pre_pass": custom_pass,
                "joint_custom_post_pass": custom_pass,
            }
        ):
            self.reset()
            counters.clear()

            # Cache miss
            self.assertEqual(fn(a, b), compiled_fn(a, b))
            self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 1)
            self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 0)

            self.reset()
            counters.clear()

            # Cache hit
            self.assertEqual(fn(a, b), compiled_fn(a, b))
            self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 0)
            self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 1)

        # Lists of properly-registered custom hooks should also allow caching.
        custom_passes = [TestCustomGraphPass(), TestCustomGraphPass()]
        with config.patch(
            {
                "post_grad_custom_pre_pass": custom_passes,
                "post_grad_custom_post_pass": custom_passes,
                "joint_custom_pre_pass": custom_passes,
                "joint_custom_post_pass": custom_passes,
            }
        ):
            self.reset()
            counters.clear()

            # Cache miss
            self.assertEqual(fn(a, b), compiled_fn(a, b))
            self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 1)
            self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 0)

            self.reset()
            counters.clear()

            # Cache hit
            self.assertEqual(fn(a, b), compiled_fn(a, b))
            self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 0)
            self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 1)


class _TestCustomPartitionerFn(CustomPartitionerFn):
    def __init__(self):
        self._uuid = None

    def __call__(
        self, gm, joint_inputs, **kwargs
    ) -> tuple[torch.fx.GraphModule, torch.fx.GraphModule]:
        return gm, gm  # Dummy implementation

    def uuid(self) -> bytes | str | None:
        return self._uuid


class TestFxGraphCacheHashing(TestCase):
    def test_hash_aten_c_shim_ops(self):
        from torch._inductor.codegen.common import get_device_op_overrides

        with mock.patch.object(
            get_device_op_overrides("cpu"), "get_aten_c_shim_ops"
        ) as hook:
            hook.return_value = {"aten.mul.Tensor": {}, "aten.add.Tensor": {}}
            details1 = FxGraphHashDetails(None, [], {}, [])
            hook.return_value = {"aten.add.Tensor": {}, "aten.mul.Tensor": {}}
            details2 = FxGraphHashDetails(None, [], {}, [])
            hook.return_value = {}
            details3 = FxGraphHashDetails(None, [], {}, [])
            hook.return_value = {"aten.mul.Tensor": {"v2": {"new_args": []}}}
            details4 = FxGraphHashDetails(None, [], {}, [])
            hook.return_value = {"aten.mul.Tensor": {"v3": {"new_args": []}}}
            details5 = FxGraphHashDetails(None, [], {}, [])

        gm = torch.fx.GraphModule({}, torch.fx.Graph())
        pickler = FxGraphCachePickler(gm)
        self.assertEqual(pickler.dumps(details1), pickler.dumps(details2))
        self.assertNotEqual(pickler.dumps(details1), pickler.dumps(details3))
        self.assertNotEqual(pickler.dumps(details4), pickler.dumps(details5))

    def _fx_graph_cache_key(self, gm, example_inputs):
        details = FxGraphHashDetails(gm, example_inputs, cast(Any, {}), [])
        return FxGraphCachePickler(gm).get_key(details)

    def _op_cache_key(self, *ops):
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        graph.output(tuple(graph.call_function(op, (x,)) for op in ops))
        return self._fx_graph_cache_key(torch.fx.GraphModule({}, graph), [])

    def test_custom_op_declarative_registrations_affect_cache_key(self):
        with torch.library._scoped_library("test_decl_regs", "FRAGMENT") as lib:
            for name in ("symm", "auto_out", "manual_out"):
                lib.define(f"{name}(Tensor x) -> Tensor")
            lib.define("manual_out_impl(Tensor x, Tensor(a!) out) -> ()")
            ops = {
                name: getattr(torch.ops.test_decl_regs, name).default
                for name in ("symm", "auto_out", "manual_out")
            }
            before = {name: self._op_cache_key(op) for name, op in ops.items()}

            lib.register_symm_mem_args("symm", ["x"])
            lib.define(
                "auto_out.out(Tensor x, *, Tensor(a!) out) -> Tensor(a!)",
                tags=(torch.Tag.out,),
            )
            register_out_variant(
                ops["manual_out"], torch.ops.test_decl_regs.manual_out_impl.default
            )
            self.addCleanup(
                torch._library._out_variant._manual_out_variant_registry.pop,
                ops["manual_out"],
                None,
            )

            for name, op in ops.items():
                with self.subTest(name):
                    self.assertNotEqual(before[name], self._op_cache_key(op))

    def test_custom_op_registrations_bound_to_overload(self):
        with torch.library._scoped_library("test_decl_owner", "FRAGMENT") as lib:
            lib.define("f(Tensor x) -> Tensor")
            lib.define("g(Tensor x) -> Tensor")
            lib.define("f_out(Tensor x, Tensor(a!) out) -> ()")
            lib.define("g_out(Tensor x, Tensor(a!) out) -> ()")
            first = torch.ops.test_decl_owner.f.default
            second = torch.ops.test_decl_owner.g.default
            first_out = torch.ops.test_decl_owner.f_out.default
            second_out = torch.ops.test_decl_owner.g_out.default
            self.addCleanup(
                torch._library._out_variant._manual_out_variant_registry.pop,
                first,
                None,
            )
            self.addCleanup(
                torch._library._out_variant._manual_out_variant_registry.pop,
                second,
                None,
            )

            register_out_variant(first, first_out)
            register_out_variant(second, second_out)
            before = self._op_cache_key(first, second)
            register_out_variant(first, second_out)
            register_out_variant(second, first_out)
            after = self._op_cache_key(first, second)

        self.assertNotEqual(before, after)

    def _no_input_factory_graph(self, device=None):
        graph = torch.fx.Graph()
        kwargs: dict[str, Any] = {"dtype": torch.float32}
        if device is not None:
            kwargs["device"] = torch.device(device)
        result = graph.call_function(torch.empty, ((4,),), kwargs)
        graph.output(result)
        return torch.fx.GraphModule({}, graph)

    def test_cpu_thread_count_affects_cache_key(self):
        def fn(x):
            return x + 1

        gm = torch.fx.symbolic_trace(fn)
        x = torch.ones(4)
        orig_num_threads = torch.get_num_threads()

        try:
            with config.patch({"cpp.threads": -1, "cpp.dynamic_threads": False}):
                torch.set_num_threads(1)
                key_1 = self._fx_graph_cache_key(gm, [x])
                torch.set_num_threads(2)
                key_2 = self._fx_graph_cache_key(gm, [x])
                self.assertNotEqual(key_1, key_2)

            with config.patch({"cpp.threads": -1, "cpp.dynamic_threads": True}):
                torch.set_num_threads(1)
                key_1 = self._fx_graph_cache_key(gm, [x])
                torch.set_num_threads(2)
                key_2 = self._fx_graph_cache_key(gm, [x])
                self.assertEqual(key_1, key_2)

            with config.patch({"cpp.threads": 4, "cpp.dynamic_threads": False}):
                torch.set_num_threads(1)
                key_1 = self._fx_graph_cache_key(gm, [x])
                torch.set_num_threads(2)
                key_2 = self._fx_graph_cache_key(gm, [x])
                self.assertEqual(key_1, key_2)
        finally:
            torch.set_num_threads(orig_num_threads)

    def test_cpu_thread_count_affects_cache_key_for_no_input_cpu_factory(self):
        gm = self._no_input_factory_graph()
        orig_num_threads = torch.get_num_threads()

        try:
            with config.patch({"cpp.threads": -1, "cpp.dynamic_threads": False}):
                torch.set_num_threads(1)
                key_1 = self._fx_graph_cache_key(gm, [])
                torch.set_num_threads(2)
                key_2 = self._fx_graph_cache_key(gm, [])
                self.assertNotEqual(key_1, key_2)
        finally:
            torch.set_num_threads(orig_num_threads)

    def test_cpu_thread_count_affects_cache_key_for_example_value_metadata(self):
        graph = torch.fx.Graph()
        result = graph.call_function(_custom_empty, (), {})
        with torch._subclasses.FakeTensorMode():
            result.meta["example_value"] = torch.empty(4)
        self.assertNotIn("val", result.meta)
        graph.output(result)
        gm = torch.fx.GraphModule({}, graph)

        orig_num_threads = torch.get_num_threads()
        try:
            with config.patch({"cpp.threads": -1, "cpp.dynamic_threads": False}):
                torch.set_num_threads(1)
                key_1 = self._fx_graph_cache_key(gm, [])
                torch.set_num_threads(2)
                key_2 = self._fx_graph_cache_key(gm, [])
                self.assertNotEqual(key_1, key_2)
        finally:
            torch.set_num_threads(orig_num_threads)

    def test_cpu_thread_count_affects_cache_key_for_randperm_factory(self):
        graph = torch.fx.Graph()
        result = graph.call_function(
            torch.ops.aten.randperm.default,
            (4,),
            {"dtype": torch.float32},
        )
        graph.output(result)
        gm = torch.fx.GraphModule({}, graph)

        orig_num_threads = torch.get_num_threads()
        try:
            with config.patch({"cpp.threads": -1, "cpp.dynamic_threads": False}):
                torch.set_num_threads(1)
                key_1 = self._fx_graph_cache_key(gm, [])
                torch.set_num_threads(2)
                key_2 = self._fx_graph_cache_key(gm, [])
                self.assertNotEqual(key_1, key_2)
        finally:
            torch.set_num_threads(orig_num_threads)

    def test_cpu_thread_count_ignored_for_explicit_non_cpu_factory(self):
        gm = self._no_input_factory_graph(device="cuda")
        orig_num_threads = torch.get_num_threads()

        try:
            with config.patch({"cpp.threads": -1, "cpp.dynamic_threads": False}):
                torch.set_num_threads(1)
                key_1 = self._fx_graph_cache_key(gm, [])
                torch.set_num_threads(2)
                key_2 = self._fx_graph_cache_key(gm, [])
                self.assertEqual(key_1, key_2)
        finally:
            torch.set_num_threads(orig_num_threads)

    def test_cpu_thread_count_ignores_non_device_string_on_factory(self):
        graph = torch.fx.Graph()
        result = graph.call_function(
            torch.empty,
            ((4,),),
            {
                "dtype": torch.float32,
                "device": torch.device("cuda"),
                "debug_device": "cpu",
            },
        )
        graph.output(result)
        gm = torch.fx.GraphModule({}, graph)

        orig_num_threads = torch.get_num_threads()
        try:
            with config.patch({"cpp.threads": -1, "cpp.dynamic_threads": False}):
                torch.set_num_threads(1)
                key_1 = self._fx_graph_cache_key(gm, [])
                torch.set_num_threads(2)
                key_2 = self._fx_graph_cache_key(gm, [])
                self.assertEqual(key_1, key_2)
        finally:
            torch.set_num_threads(orig_num_threads)

    def test_cpu_thread_count_ignored_for_cuda_like_factory(self):
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        result = graph.call_function(torch.empty_like, (x,), {})
        graph.output(result)
        gm = torch.fx.GraphModule({}, graph)

        with torch._subclasses.FakeTensorMode():
            example_input = torch.empty(4, device="cuda")

        orig_num_threads = torch.get_num_threads()
        try:
            with config.patch({"cpp.threads": -1, "cpp.dynamic_threads": False}):
                torch.set_num_threads(1)
                key_1 = self._fx_graph_cache_key(gm, [example_input])
                torch.set_num_threads(2)
                key_2 = self._fx_graph_cache_key(gm, [example_input])
                self.assertEqual(key_1, key_2)
        finally:
            torch.set_num_threads(orig_num_threads)

    def test_cpu_thread_count_ignored_for_cuda_metadata_device_constructor(self):
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        result = graph.call_function(torch.as_tensor, (x,), {})
        graph.output(result)
        gm = torch.fx.GraphModule({}, graph)

        with torch._subclasses.FakeTensorMode():
            example_input = torch.empty(4, device="cuda")
        x.meta["val"] = example_input
        result.meta["example_value"] = example_input

        orig_num_threads = torch.get_num_threads()
        try:
            with config.patch({"cpp.threads": -1, "cpp.dynamic_threads": False}):
                torch.set_num_threads(1)
                key_1 = self._fx_graph_cache_key(gm, [example_input])
                torch.set_num_threads(2)
                key_2 = self._fx_graph_cache_key(gm, [example_input])
                self.assertEqual(key_1, key_2)
        finally:
            torch.set_num_threads(orig_num_threads)

    def test_cpu_thread_count_ignored_for_custom_empty_target(self):
        graph = torch.fx.Graph()
        result = graph.call_function(_custom_empty, ("cpu",), {"device": "cpu"})
        graph.output(result)
        gm = torch.fx.GraphModule({}, graph)

        orig_num_threads = torch.get_num_threads()
        try:
            with config.patch({"cpp.threads": -1, "cpp.dynamic_threads": False}):
                torch.set_num_threads(1)
                key_1 = self._fx_graph_cache_key(gm, [])
                torch.set_num_threads(2)
                key_2 = self._fx_graph_cache_key(gm, [])
                self.assertEqual(key_1, key_2)
        finally:
            torch.set_num_threads(orig_num_threads)

    def test_current_accelerator_device_index_in_cache_key(self):
        with torch._subclasses.FakeTensorMode():
            fake_cpu = torch.empty(4, device="cpu")
            fake_cuda = torch.empty(4, device="cuda:0")

        def make_input_and_arange_gm(input_val):
            graph = torch.fx.Graph()
            x = graph.placeholder("x")
            x.meta["val"] = input_val
            add = graph.call_function(torch.add, (x, 1))
            add.meta["val"] = input_val
            arange = graph.call_function(
                torch.arange, (4,), {"device": torch.device("cuda")}
            )
            arange.meta["val"] = fake_cuda
            graph.output((add, arange))
            return torch.fx.GraphModule({}, graph)

        def keys_for_devices(
            gm, example_inputs, *, compile_on_one_rank=False, initialized=True
        ):
            pickler_gm = (
                gm if gm is not None else torch.fx.GraphModule({}, torch.fx.Graph())
            )
            with (
                torch.compiler.config.patch(compile_on_one_rank=compile_on_one_rank),
                mock.patch.object(
                    torch.accelerator,
                    "current_accelerator",
                    return_value=torch.device("cuda"),
                ),
                mock.patch.object(torch.accelerator, "is_available", return_value=True),
                mock.patch(
                    "torch._inductor.codecache.is_accelerator_initialized",
                    return_value=initialized,
                ),
                mock.patch.object(
                    torch.accelerator, "current_device_index", return_value=0
                ) as get_device_index,
            ):
                details0 = FxGraphHashDetails(gm, example_inputs, cast(Any, {}), [])
                key0 = FxGraphCachePickler(pickler_gm).get_key(details0)
                get_device_index.return_value = 1
                details1 = FxGraphHashDetails(gm, example_inputs, cast(Any, {}), [])
                key1 = FxGraphCachePickler(pickler_gm).get_key(details1)
                return key0, key1, get_device_index.call_count

        with self.subTest("cpu_input_cuda_factory"):
            key0, key1, _ = keys_for_devices(
                make_input_and_arange_gm(fake_cpu), [fake_cpu]
            )
            self.assertNotEqual(key0, key1)

        with self.subTest("cpu_input_to_cuda"):
            gm = torch.fx.symbolic_trace(lambda x: x.to("cuda") + 1)
            for node in gm.graph.nodes:
                if node.op == "placeholder":
                    node.meta["example_value"] = fake_cpu
                elif node.op in ("call_method", "call_function"):
                    node.meta["example_value"] = fake_cuda
            key0, key1, _ = keys_for_devices(gm, [fake_cpu])
            self.assertNotEqual(key0, key1)

        with self.subTest("gpu_input_unqualified_factory"):
            key0, key1, _ = keys_for_devices(
                make_input_and_arange_gm(fake_cuda), [fake_cuda]
            )
            self.assertNotEqual(key0, key1)

        with self.subTest("no_graph_no_tensor_inputs"):
            key0, key1, _ = keys_for_devices(None, [])
            self.assertNotEqual(key0, key1)

        with self.subTest("pure_cpu_graph_shares_cache_and_skips_device_query"):
            gm = torch.fx.symbolic_trace(lambda x: x.sin())
            for node in gm.graph.nodes:
                if node.op in ("placeholder", "call_method"):
                    node.meta["val"] = fake_cpu
            key0, key1, calls = keys_for_devices(gm, [fake_cpu])
            self.assertEqual(key0, key1)
            self.assertEqual(calls, 0)

        with self.subTest("compile_on_one_rank_omits_current_device_index"):
            key0, key1, calls = keys_for_devices(
                make_input_and_arange_gm(fake_cpu),
                [fake_cpu],
                compile_on_one_rank=True,
            )
            self.assertEqual(key0, key1)
            self.assertEqual(calls, 0)

        with self.subTest("uninitialized_accelerator_skips_device_query"):
            key0, key1, calls = keys_for_devices(
                make_input_and_arange_gm(fake_cpu), [fake_cpu], initialized=False
            )
            self.assertEqual(key0, key1)
            self.assertEqual(calls, 0)

    @unittest.skipIf(IS_FBCODE or IS_SANDCASTLE, "Skip in fbcode/sandcastle")
    @unittest.skipIf(IS_WINDOWS or not torch.cuda.is_available(), "needs fork and CUDA")
    def test_accelerator_graph_cache_key_in_forked_child(self):
        # A forked child of a process that initialized CUDA cannot initialize it
        # again, but it can still compile, so it has to get a cache key.
        script = textwrap.dedent(
            """
            import os
            import traceback

            import torch
            from torch._inductor.codecache import FxGraphHashDetails

            torch.cuda.init()
            with torch._subclasses.FakeTensorMode():
                fake_cuda = torch.empty(4, device="cuda:0")
            graph = torch.fx.Graph()
            x = graph.placeholder("x")
            x.meta["val"] = fake_cuda
            graph.output((x,))
            gm = torch.fx.GraphModule({}, graph)

            pid = os.fork()
            if pid == 0:
                try:
                    details = FxGraphHashDetails(gm, [fake_cuda], {}, [])
                    print("INDEX", details.default_cuda_device_index, flush=True)
                except Exception:
                    traceback.print_exc()
                finally:
                    os._exit(0)
            os.waitpid(pid, 0)
            """
        )
        out = subprocess.check_output([sys.executable, "-c", script]).decode()
        self.assertIn("INDEX 0", out)

    def test_compiled_fx_graph_hash_details_are_not_debug_logged(self):
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        y = graph.call_function(torch.ops.aten.sin.default, (x,))
        graph.output((y,))
        gm = torch.fx.GraphModule({}, graph)

        stream = io.StringIO()
        handler = logging.StreamHandler(stream)
        handler.setLevel(logging.DEBUG)
        logger = logging.getLogger("torch._inductor.codecache")
        old_level = logger.level
        old_propagate = logger.propagate
        logger.setLevel(logging.DEBUG)
        logger.propagate = False
        logger.addHandler(handler)
        try:
            _, debug_lines = compiled_fx_graph_hash(gm, [torch.randn(2)], {}, [])
        finally:
            logger.removeHandler(handler)
            logger.setLevel(old_level)
            logger.propagate = old_propagate

        self.assertTrue(any("example_inputs[0]" in line for line in debug_lines))
        self.assertNotIn("FX graph cache hash details", stream.getvalue())
        self.assertNotIn("example_inputs[0]", stream.getvalue())

    @unittest.skipIf(not torch.backends.mkldnn.is_available(), "requires MKLDNN")
    def test_cacheability_validator_checks_mkldnn_constant(self):
        graph = torch.fx.Graph()
        output = graph.get_attr("mkldnn_weight")
        graph.output(output)
        gm = torch.fx.GraphModule(
            {"mkldnn_weight": torch.randn(2, 2).to_mkldnn()}, graph
        )

        with self.assertRaisesRegex(BypassFxGraphCache, "mkldnn tensors unpickleable"):
            CacheabilityValidator(gm, require_shape_env=False).validate()

    def _nested_region_gm(self, patches):
        from torch._higher_order_ops.invoke_subgraph import (
            get_invoke_subgraph_compile_options,
        )

        gm = torch.fx.GraphModule({}, torch.fx.Graph())
        gm.meta["nested_region_config"] = get_invoke_subgraph_compile_options(
            fw_inductor_config_patches=patches
        )
        return gm

    def test_nested_region_config_patches_affect_cache_key(self):
        # A region's inductor_config_patches must be part of the cache key,
        # otherwise two regions differing only in their patches would collide
        # and reuse a stale compiled artifact.
        same1 = self._nested_region_gm({"fallback_by_default": True})
        same2 = self._nested_region_gm({"fallback_by_default": True})
        different = self._nested_region_gm({"fallback_by_default": False})

        self.assertEqual(
            FxGraphHashDetails(
                same1, [], cast(Any, {}), []
            ).nested_inductor_config_patches,
            (("", (("fallback_by_default", True),)),),
        )
        self.assertEqual(
            self._fx_graph_cache_key(same1, []),
            self._fx_graph_cache_key(same2, []),
        )
        self.assertNotEqual(
            self._fx_graph_cache_key(same1, []),
            self._fx_graph_cache_key(different, []),
        )

    def test_nested_region_uncacheable_config_bypasses_cache(self):
        # Config annotations are not enforced when a patch is applied, so an
        # allowed key can still carry a callable value that cannot be cached.
        def invalid_value():
            pass

        with self.assertRaisesRegex(BypassFxGraphCache, "callable value"):
            CacheabilityValidator(
                self._nested_region_gm({"fallback_by_default": invalid_value}),
                require_shape_env=False,
            ).validate()

    def _nested_region_bw_gm(self, bw_patches):
        from torch._higher_order_ops.invoke_subgraph import (
            get_backward_nested_region_config,
            get_invoke_subgraph_compile_options,
        )

        fw_config = get_invoke_subgraph_compile_options(
            bw_inductor_config_patches=bw_patches
        )
        bw_config = get_backward_nested_region_config(fw_config)
        gm = torch.fx.GraphModule({}, torch.fx.Graph())
        # Mirror run_joint_graph_passes_on_hops: the backward config is stamped on
        # the partitioned backward invoke_subgraph node's meta["custom"] (the
        # source of truth), not the subgraph module.
        node = gm.graph.call_function(torch.ops.higher_order.invoke_subgraph)
        node.meta["custom"] = {"nested_region_config": bw_config}
        gm.graph.output(())
        gm.recompile()
        return gm

    def test_nested_region_bw_config_patches_affect_cache_key(self):
        # bw_inductor_config_patches (stamped on the backward invoke_subgraph
        # node) must be part of the cache key, or two graphs differing only in
        # backward config would collide.
        from torch._higher_order_ops.invoke_subgraph import (
            get_backward_nested_region_config,
            get_invoke_subgraph_compile_options,
        )

        # Backward config replaces (does not merge with) the forward config.
        bw_config = get_backward_nested_region_config(
            get_invoke_subgraph_compile_options(
                bw_inductor_config_patches={"fallback_by_default": True}
            )
        )
        self.assertEqual(
            bw_config.inductor_config_patches,
            {"fallback_by_default": True},
        )

        same1 = self._nested_region_bw_gm({"fallback_by_default": True})
        same2 = self._nested_region_bw_gm({"fallback_by_default": True})
        different = self._nested_region_bw_gm({"fallback_by_default": False})
        self.assertEqual(
            self._fx_graph_cache_key(same1, []),
            self._fx_graph_cache_key(same2, []),
        )
        self.assertNotEqual(
            self._fx_graph_cache_key(same1, []),
            self._fx_graph_cache_key(different, []),
        )

    @unittest.skipIf(not torch.backends.mkldnn.is_available(), "requires MKLDNN")
    def test_check_for_hop_skips_constants(self):
        graph = torch.fx.Graph()
        output = graph.get_attr("mkldnn_weight")
        graph.output(output)
        gm = torch.fx.GraphModule(
            {"mkldnn_weight": torch.randn(2, 2).to_mkldnn()}, graph
        )

        FxGraphCache._check_for_hop(gm)

    def test_check_can_cache_checks_backward_state_example_inputs(self):
        gm = torch.fx.GraphModule({}, torch.fx.Graph())

        with self.assertRaisesRegex(BypassFxGraphCache, "Reduce unsupported"):
            FxGraphCache._check_can_cache(
                gm,
                [torch.fx.experimental._backward_state.BackwardState()],
                require_shape_env=False,
            )

    @unittest.skipIf(not torch.backends.mkldnn.is_available(), "requires MKLDNN")
    def test_check_can_cache_checks_nested_fx_kwargs_tensor(self):
        gm = torch.fx.GraphModule({}, torch.fx.Graph())
        fx_kwargs = cast(
            Any, {"nested": {"mkldnn_weight": torch.randn(2, 2).to_mkldnn()}}
        )

        with self.assertRaisesRegex(BypassFxGraphCache, "mkldnn tensors unpickleable"):
            FxGraphCache._check_can_cache(
                gm,
                fx_kwargs=fx_kwargs,
                require_shape_env=False,
            )

    def test_bypass_for_pickle_error_logs_traceback(self):
        with self.assertLogs("torch._inductor.codecache", level="WARNING") as logs:
            with self.assertRaisesRegex(
                BypassFxGraphCache, "Failed to pickle cache key"
            ):
                try:
                    raise RuntimeError("pickle failed")
                except RuntimeError as e:
                    CacheabilityValidator.bypass_for_pickle_error(e)

        self.assertEqual(len(logs.records), 1)
        self.assertIn("Failed to pickle cache key", logs.records[0].getMessage())
        self.assertIsNotNone(logs.records[0].exc_info)

    def test_parameter_constants(self):
        """
        Test the hashing of parameter constants.
        """
        small = torch.nn.Parameter(torch.rand(8))
        large = torch.nn.Parameter(torch.rand(32))

        self.assertTrue(GraphLowering.can_inline_constant(small))
        self.assertFalse(GraphLowering.can_inline_constant(large))

        # By default, we hash the metadata and values independent of the size.
        gm = torch.fx.GraphModule({}, torch.fx.Graph())
        pickler = FxGraphCachePickler(gm)

        data = pickler.dumps(small)
        self.assertIsInstance(pickle.loads(data), TensorMetadataAndValues)
        data = pickler.dumps(large)
        self.assertIsInstance(pickle.loads(data), TensorMetadataAndValues)

        # For frozen parameters, we only hash the values of small tensors.
        gm._has_frozen_params = True
        gm._frozen_param0 = small
        gm._frozen_param1 = large
        small._is_frozen_param = True
        large._is_frozen_param = True
        pickler = FxGraphCachePickler(gm)

        data = pickler.dumps(small)
        self.assertIsInstance(pickle.loads(data), TensorMetadataAndValues)
        data = pickler.dumps(large)
        self.assertIsInstance(pickle.loads(data), TensorMetadata)

    def test_backend_inline_constant_limit(self):
        """
        A backend's 1-D inline limit decides both the cache key and the lowering.
        """
        param = torch.nn.Parameter(torch.rand(4))
        param._is_frozen_param = True
        gm = torch.fx.GraphModule({}, torch.fx.Graph())
        gm._has_frozen_params = True
        gm._frozen_param0 = param

        def fn(x):
            return x * torch.tensor([0.5, 1.0, 1.5, 2.0])

        x = torch.rand(3, 4)
        add_tensor_constant = GraphLowering.add_tensor_constant
        for limit, inlined in ((None, True), (0, False)):
            override = (
                mock.patch.object(
                    CppScheduling, "max_inline_constant_numel", return_value=limit
                )
                if limit is not None
                else nullcontext()
            )
            with (
                self.subTest(limit=limit),
                override,
                mock.patch.object(
                    GraphLowering,
                    "add_tensor_constant",
                    autospec=True,
                    side_effect=add_tensor_constant,
                ) as add,
                fresh_cache(),
            ):
                self.assertEqual(GraphLowering.can_inline_constant(param), inlined)
                key = pickle.loads(FxGraphCachePickler(gm).dumps(param))
                self.assertIsInstance(
                    key, TensorMetadataAndValues if inlined else TensorMetadata
                )
                torch._dynamo.reset()
                self.assertEqual(torch.compile(fn)(x), fn(x))
                self.assertEqual(add.called, not inlined)

    def test_hash_fake_tensors(self):
        """
        Test hashing (pickling) FakeTensors with various characteristics.
        """
        gm = torch.fx.GraphModule({}, torch.fx.Graph())
        pickler = FxGraphCachePickler(gm)
        with torch._subclasses.FakeTensorMode():
            # Verify that FakeTensors get pickled into a TensorMetadata:
            with mock.patch.object(
                pickler,
                "_reduce_constant_tensor",
                side_effect=AssertionError("fake tensor serialized as a constant"),
            ):
                data = pickler.dumps(torch.randn(1))
            self.assertIsInstance(pickle.loads(data), TensorMetadata)

            # Different shapes:
            self.assertEqual(
                pickler.dumps(torch.randn(3)),
                pickler.dumps(torch.randn(3)),
            )
            self.assertNotEqual(
                pickler.dumps(torch.randn(3)),
                pickler.dumps(torch.randn(4)),
            )
            self.assertNotEqual(
                pickler.dumps(torch.randn(3)),
                pickler.dumps(torch.randn(3, 3)),
            )

            self.assertEqual(
                pickler.dumps(torch.randn(3, 3)),
                pickler.dumps(torch.randn(3, 3)),
            )
            self.assertNotEqual(
                pickler.dumps(torch.randn(3, 3)),
                pickler.dumps(torch.randn(3, 4)),
            )
            self.assertNotEqual(
                pickler.dumps(torch.randn(3, 3)),
                pickler.dumps(torch.randn(4, 3)),
            )

            # Different strides:
            self.assertEqual(
                pickler.dumps(torch.randn(3, 3)),
                pickler.dumps(torch.randn(3, 3).transpose(0, 1).transpose(0, 1)),
            )
            self.assertNotEqual(
                pickler.dumps(torch.randn(3, 3)),
                pickler.dumps(torch.randn(3, 3).transpose(0, 1)),
            )

            # Different storage offsets:
            self.assertEqual(
                pickler.dumps(torch.randn(3)[1:]),
                pickler.dumps(torch.randn(3)[1:]),
            )
            self.assertEqual(
                pickler.dumps(torch.randn(3)[1:]),
                pickler.dumps(torch.randn(2)),
            )

            # Different dtypes:
            self.assertEqual(
                pickler.dumps(torch.randn(3, dtype=torch.float32)),
                pickler.dumps(torch.randn(3, dtype=torch.float32)),
            )
            self.assertNotEqual(
                pickler.dumps(torch.randn(3, dtype=torch.float32)),
                pickler.dumps(torch.randn(3, dtype=torch.float64)),
            )

            # Different 'requires_grad':
            self.assertEqual(
                pickler.dumps(torch.randn(3, requires_grad=True)),
                pickler.dumps(torch.randn(3, requires_grad=True)),
            )
            self.assertNotEqual(
                pickler.dumps(torch.randn(3, requires_grad=True)),
                pickler.dumps(torch.randn(3, requires_grad=False)),
            )

            # Different memory formats:
            self.assertNotEqual(
                pickler.dumps(torch.randn(1, 2, 3, 4)),
                pickler.dumps(
                    torch.randn(1, 2, 3, 4).to(memory_format=torch.channels_last)
                ),
            )

            # Different devices:
            self.assertEqual(
                pickler.dumps(torch.randn(3, device="meta")),
                pickler.dumps(torch.randn(3, device="meta")),
            )
            self.assertNotEqual(
                pickler.dumps(torch.randn(3, device="meta")),
                pickler.dumps(torch.randn(3, device="cpu")),
            )

            if HAS_MULTIGPU:
                self.assertEqual(
                    pickler.dumps(torch.randn(3, device=f"{GPU_TYPE}:1")),
                    pickler.dumps(torch.randn(3, device=f"{GPU_TYPE}:1")),
                )
                self.assertNotEqual(
                    pickler.dumps(torch.randn(3, device=f"{GPU_TYPE}:0")),
                    pickler.dumps(torch.randn(3, device=f"{GPU_TYPE}:1")),
                )

    def test_hash_kwargs(self):
        """
        Test the special handling of the kwargs when hashing, i.e.,
        ordering of the kwargs dict and any set arguments.
        """
        gm = torch.fx.GraphModule({}, torch.fx.Graph())
        pickler = FxGraphCachePickler(gm)

        # Dict order of the kwargs should not affect hashes.
        details1 = FxGraphHashDetails(None, [], {"a": 0, "z": 1}, [])
        details2 = FxGraphHashDetails(None, [], {"z": 1, "a": 0}, [])
        self.assertEqual(
            pickler.dumps(details1),
            pickler.dumps(details2),
        )

        # Different kwarg values should affect hashes.
        details1 = FxGraphHashDetails(None, [], {"a": 0}, [])
        details2 = FxGraphHashDetails(None, [], {"a": 1}, [])
        self.assertNotEqual(
            pickler.dumps(details1),
            pickler.dumps(details2),
        )

        # Set order should not affect hashes. Sets are unordered, but
        # sorting and creating a new set seems to change the order.
        set1 = {"a", "b", "c", "d", "e", "f", "g"}
        set2 = set(sorted(set1))  # noqa: C414
        details1 = FxGraphHashDetails(None, [], {"a": set1}, [])
        details2 = FxGraphHashDetails(None, [], {"a": set2}, [])
        self.assertEqual(
            pickler.dumps(details1),
            pickler.dumps(details2),
        )

        # But different set contents should affect hashes.
        details1 = FxGraphHashDetails(None, [], {"a": {1, 2, 3}}, [])
        details2 = FxGraphHashDetails(None, [], {"a": {1, 2}}, [])
        self.assertNotEqual(
            pickler.dumps(details1),
            pickler.dumps(details2),
        )

    def test_hash_installs_tlx_before_reading_choices_class(self):
        from torch._inductor.choices import InductorChoices
        from torch._inductor.heuristics.template import tlx
        from torch._inductor.virtualized import _choices, threadlocal, V

        class ModelChoices(InductorChoices):
            def uuid(self):
                return "model"

        class TLXChoices(InductorChoices):
            def uuid(self):
                return "tlx"

        class OtherChoices(InductorChoices):
            def uuid(self):
                return "other"

        def fake_install():
            config.inductor_choices_class = TLXChoices

        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        graph.output((graph.call_function(torch.ops.aten.sin.default, (x,)),))
        gm = torch.fx.GraphModule({}, graph)
        inputs = [torch.randn(2)]

        def key(choices_class, tlx_mode):
            with config.patch(
                {"inductor_choices_class": choices_class, "triton.tlx_mode": tlx_mode}
            ):
                return compiled_fx_graph_hash(gm, inputs, {}, [])[0]

        prior = getattr(threadlocal, _choices._key, None)
        if prior is not None:
            delattr(threadlocal, _choices._key)
        try:
            with mock.patch.object(tlx, "_install"):
                no_install_key = key(ModelChoices, "allow")
            with mock.patch.object(tlx, "_install", side_effect=fake_install):
                # No choices handler yet, as when all earlier graphs hit the cache:
                # the key must already name the class TLX installs.
                tlx_key = key(ModelChoices, "allow")
                self.assertEqual(tlx_key, key(TLXChoices, "allow"))
                self.assertNotEqual(tlx_key, no_install_key)
                # Hashing must not create the handler, or it would stay on the
                # thread and ignore a later compile's inductor_choices_class.
                self.assertFalse(hasattr(threadlocal, _choices._key))
                with config.patch(
                    {"inductor_choices_class": OtherChoices, "triton.tlx_mode": None}
                ):
                    self.assertIsInstance(V.choices, OtherChoices)
            delattr(threadlocal, _choices._key)
            # A handler created while TLX was off is left alone: the key must not
            # install TLX, since the lowering keeps using that handler.
            with config.patch(
                {"inductor_choices_class": ModelChoices, "triton.tlx_mode": None}
            ):
                self.assertIsInstance(V.choices, ModelChoices)
            with mock.patch.object(
                tlx, "_install", side_effect=fake_install
            ) as install:
                self.assertEqual(key(ModelChoices, "allow"), no_install_key)
                install.assert_not_called()
        finally:
            if hasattr(threadlocal, _choices._key):
                delattr(threadlocal, _choices._key)
            if prior is not None:
                setattr(threadlocal, _choices._key, prior)

    def test_hash_config_changes(self):
        """
        Test that different config settings affect hashes.
        """
        with config.patch({"max_autotune": False}):
            details1 = FxGraphHashDetails(None, [], {}, [])
            details2 = FxGraphHashDetails(None, [], {}, [])

        with config.patch({"max_autotune": True}):
            details3 = FxGraphHashDetails(None, [], {}, [])

        gm = torch.fx.GraphModule({}, torch.fx.Graph())
        pickler = FxGraphCachePickler(gm)

        self.assertEqual(
            pickler.dumps(details1),
            pickler.dumps(details2),
        )
        self.assertNotEqual(
            pickler.dumps(details1),
            pickler.dumps(details3),
        )

    def test_hash_config_comms_changes(self):
        """
        Test that changes to config_comms settings affect hashes.
        """
        with config_comms.patch(
            {"runtime_estimations_use_nccl_lib_estimations": False}
        ):
            details1 = FxGraphHashDetails(None, [], {}, [])
            details2 = FxGraphHashDetails(None, [], {}, [])

        with config_comms.patch({"runtime_estimations_use_nccl_lib_estimations": True}):
            details3 = FxGraphHashDetails(None, [], {}, [])

        gm = torch.fx.GraphModule({}, torch.fx.Graph())
        pickler = FxGraphCachePickler(gm)

        self.assertEqual(
            pickler.dumps(details1),
            pickler.dumps(details2),
        )
        self.assertNotEqual(
            pickler.dumps(details1),
            pickler.dumps(details3),
        )

    def test_hash_private_config_changes(self):
        """
        Test that private config settings affect hashes.
        """
        with config.patch({"_micro_pipeline_tp": False}):
            details1 = FxGraphHashDetails(None, [], {}, [])
            details2 = FxGraphHashDetails(None, [], {}, [])

        with config.patch({"_micro_pipeline_tp": True}):
            details3 = FxGraphHashDetails(None, [], {}, [])

        gm = torch.fx.GraphModule({}, torch.fx.Graph())
        pickler = FxGraphCachePickler(gm)

        self.assertEqual(
            pickler.dumps(details1),
            pickler.dumps(details2),
        )
        self.assertNotEqual(
            pickler.dumps(details1),
            pickler.dumps(details3),
        )

    def test_hash_provenance_tracking_level(self):
        """
        Test that provenance_tracking_level affects hashes.
        """
        with config.patch({"trace.provenance_tracking_level": 0}):
            details1 = FxGraphHashDetails(None, [], {}, [])
            details2 = FxGraphHashDetails(None, [], {}, [])

        with config.patch({"trace.provenance_tracking_level": 1}):
            details3 = FxGraphHashDetails(None, [], {}, [])

        gm = torch.fx.GraphModule({}, torch.fx.Graph())
        pickler = FxGraphCachePickler(gm)

        self.assertEqual(
            pickler.dumps(details1),
            pickler.dumps(details2),
        )
        self.assertNotEqual(
            pickler.dumps(details1),
            pickler.dumps(details3),
        )

    def test_hash_provenance_tracking_to_timeline(self):
        """
        Test that provenance_tracking_to_timeline affects hashes.
        """
        with config.patch(
            {
                "trace.provenance_tracking_level": 1,
                "trace.provenance_tracking_to_timeline": False,
            }
        ):
            details1 = FxGraphHashDetails(None, [], {}, [])
            details2 = FxGraphHashDetails(None, [], {}, [])

        with config.patch(
            {
                "trace.provenance_tracking_level": 1,
                "trace.provenance_tracking_to_timeline": True,
            }
        ):
            details3 = FxGraphHashDetails(None, [], {}, [])

        with config.patch(
            {
                "trace.provenance_tracking_level": 0,
                "trace.provenance_tracking_to_timeline": True,
            }
        ):
            details4 = FxGraphHashDetails(None, [], {}, [])

        gm = torch.fx.GraphModule({}, torch.fx.Graph())
        pickler = FxGraphCachePickler(gm)

        self.assertEqual(
            pickler.dumps(details1),
            pickler.dumps(details2),
        )
        self.assertNotEqual(
            pickler.dumps(details1),
            pickler.dumps(details3),
        )
        self.assertNotEqual(
            pickler.dumps(details1),
            pickler.dumps(details4),
        )

    def test_hash_provenance_profiler_markers(self):
        """
        Test that provenance_profiler_markers affects hashes.
        """
        with config.patch(
            {
                "trace.provenance_tracking_level": 1,
                "trace.provenance_profiler_markers": False,
            }
        ):
            details1 = FxGraphHashDetails(None, [], {}, [])
            details2 = FxGraphHashDetails(None, [], {}, [])

        with config.patch(
            {
                "trace.provenance_tracking_level": 1,
                "trace.provenance_profiler_markers": True,
            }
        ):
            details3 = FxGraphHashDetails(None, [], {}, [])

        gm = torch.fx.GraphModule({}, torch.fx.Graph())
        pickler = FxGraphCachePickler(gm)

        self.assertEqual(pickler.dumps(details1), pickler.dumps(details2))
        self.assertNotEqual(pickler.dumps(details1), pickler.dumps(details3))

    def test_provenance_tracking_level_causes_cache_miss(self):
        """
        Test that changing provenance_tracking_level causes a cache miss.
        """

        class Mod(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.param = torch.nn.Parameter(torch.rand(4, 4))

            def forward(self, x):
                return x @ self.param

        mod = Mod()
        mod_compiled = torch.compile(mod)
        with torch.no_grad():
            x = torch.rand(4, 4)
            with config.patch({"trace.provenance_tracking_level": 0}):
                # miss
                mod_compiled(x)
                self.assertEqual(counters["inductor"]["fxgraph_cache_bypass"], 0)
                self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 1)
                self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 0)
                # hit
                torch._dynamo.reset()
                mod_compiled(x)
                self.assertEqual(counters["inductor"]["fxgraph_cache_bypass"], 0)
                self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 1)
                self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 1)
                torch._dynamo.reset()
                counters.clear()

            with config.patch({"trace.provenance_tracking_level": 1}):
                # miss (provenance_tracking_level changed)
                mod_compiled(x)
                self.assertEqual(counters["inductor"]["fxgraph_cache_bypass"], 0)
                self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 1)
                self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 0)
                torch._dynamo.reset()
                counters.clear()

    def test_non_serializable_custom_passes_causes_cache_miss(self):
        class Mod(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.param = torch.nn.Parameter(torch.rand(4, 4))

            def forward(self, x):
                return x @ self.param

        mod1 = Mod()
        mod_compiled = torch.compile(mod1)
        with torch.no_grad():
            x = torch.rand(4, 4)
            # miss
            mod_compiled(x)
            self.assertEqual(counters["inductor"]["fxgraph_cache_bypass"], 0)
            self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 1)
            self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 0)
            # hit
            torch._dynamo.reset()
            mod_compiled(x)
            self.assertEqual(counters["inductor"]["fxgraph_cache_bypass"], 0)
            self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 1)
            self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 1)
            torch._dynamo.reset()
            counters.clear()

            # hit
            mod_compiled(x)
            self.assertEqual(counters["inductor"]["fxgraph_cache_bypass"], 0)
            self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 0)
            self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 1)
            with config.patch({"_fuse_ddp_communication_passes": ["new_pass_foo_bar"]}):
                # miss (private config changed)
                torch._dynamo.reset()
                mod_compiled(x)
                self.assertEqual(counters["inductor"]["fxgraph_cache_bypass"], 0)
                self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 1)
                self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 1)
                torch._dynamo.reset()
                counters.clear()

            with (
                capture_logs("torch._inductor.codecache", logging.INFO) as logs,
                config.patch({"_fuse_ddp_communication_passes": [lambda *args: None]}),
            ):
                # bypass (custom pass is not serializable)
                mod_compiled(x)
                self.assertEqual(counters["inductor"]["fxgraph_cache_bypass"], 1)
                self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 0)
                self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 0)
                counters.clear()
            # assert that our bypass is explicit
            self.assertTrue(
                any(
                    x.getMessage()
                    == "Bypassing FX Graph Cache because 'Unsupported _fuse_ddp_communication_pass'"
                    for x in logs
                )
            )

    def test_hash_custom_passes(self):
        """
        Test CustomGraphPass usage.
        """

        class TestCustomGraphPass(CustomGraphPass):
            def __init__(self):
                self._uuid = None

            def __call__(self, graph: torch.fx.graph.Graph) -> None:
                return None

            def uuid(self) -> bytes | str | None:
                return self._uuid

        custom_pass = TestCustomGraphPass()
        with config.patch({"post_grad_custom_pre_pass": custom_pass}):
            custom_pass._uuid = "1"
            details1 = FxGraphHashDetails(None, [], {}, [])
            details2 = FxGraphHashDetails(None, [], {}, [])

            custom_pass._uuid = "2"
            details3 = FxGraphHashDetails(None, [], {}, [])

            gm = torch.fx.GraphModule({}, torch.fx.Graph())
            pickler = FxGraphCachePickler(gm)

            self.assertEqual(
                pickler.dumps(details1),
                pickler.dumps(details2),
            )
            self.assertNotEqual(
                pickler.dumps(details1),
                pickler.dumps(details3),
            )

        custom_pass_1 = TestCustomGraphPass()
        custom_pass_2 = TestCustomGraphPass()
        with config.patch(
            {"post_grad_custom_pre_pass": [custom_pass_1, custom_pass_2]}
        ):
            custom_pass_1._uuid = "1"
            custom_pass_2._uuid = "2"
            details1 = FxGraphHashDetails(None, [], {}, [])
            details2 = FxGraphHashDetails(None, [], {}, [])

            custom_pass_2._uuid = "3"
            details3 = FxGraphHashDetails(None, [], {}, [])

        with config.patch(
            {"post_grad_custom_pre_pass": [custom_pass_2, custom_pass_1]}
        ):
            details4 = FxGraphHashDetails(None, [], {}, [])

        gm = torch.fx.GraphModule({}, torch.fx.Graph())
        pickler = FxGraphCachePickler(gm)
        self.assertEqual(
            pickler.dumps(details1),
            pickler.dumps(details2),
        )
        self.assertNotEqual(
            pickler.dumps(details1),
            pickler.dumps(details3),
        )
        self.assertNotEqual(
            pickler.dumps(details3),
            pickler.dumps(details4),
        )

    def test_hash_custom_backend_pass(self):
        """
        Test CustomGraphModulePass usage.
        """

        class TestCustomGraphModulePass(CustomGraphModulePass):
            def __init__(self):
                self._uuid = None

            def __call__(self, gm: torch.fx.GraphModule) -> None:
                return None

            def uuid(self) -> bytes | str | None:
                return self._uuid

        custom_pass = TestCustomGraphModulePass()
        with patch_inductor_backend("cpu", custom_pass=custom_pass):
            custom_pass._uuid = "1"
            details1 = FxGraphHashDetails(None, [], {}, [])
            details2 = FxGraphHashDetails(None, [], {}, [])

            custom_pass._uuid = "2"
            details3 = FxGraphHashDetails(None, [], {}, [])

            gm = torch.fx.GraphModule({}, torch.fx.Graph())
            pickler = FxGraphCachePickler(gm)

            self.assertEqual(
                pickler.dumps(details1),
                pickler.dumps(details2),
            )
            self.assertNotEqual(
                pickler.dumps(details1),
                pickler.dumps(details3),
            )

    def test_hash_custom_backend_config(self):
        """
        Test cache correctness when a custom inductor codegen config
        is installed
        """
        with patch_inductor_backend(
            "cpu", custom_backend_config=custom_inductor_config
        ):
            gm = torch.fx.GraphModule({}, torch.fx.Graph())
            pickler = FxGraphCachePickler(gm)
            details1 = FxGraphHashDetails(None, [], {}, [])
            details2 = FxGraphHashDetails(None, [], {}, [])
            self.assertEqual(pickler.dumps(details1), pickler.dumps(details2))

            custom_inductor_config.enable_optimisation = True
            details3 = FxGraphHashDetails(None, [], {}, [])
            self.assertNotEqual(pickler.dumps(details2), pickler.dumps(details3))

            torch._dynamo.reset()
            counters.clear()

            custom_inductor_config.enable_optimisation = False
            x = torch.zeros(32)
            y = torch.zeros(32)
            compiled_fn = torch.compile(torch.add)

            compiled_fn(x, y)
            self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 1)
            self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 0)
            torch._dynamo.reset()
            counters.clear()

            compiled_fn(x, y)
            self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 0)
            self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 1)
            torch._dynamo.reset()
            counters.clear()

            # Changing the custom config should trigger a recompilation
            custom_inductor_config.enable_optimisation = True
            compiled_fn(x, y)
            self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 1)
            self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 0)

    def test_hash_custom_partitioner_fn(self):
        """
        Test that the custom partitioner function's UUID is properly used in the FX graph cache hashing.
        """
        custom_partitioner_fn = _TestCustomPartitionerFn()
        with config.patch({"custom_partitioner_fn": custom_partitioner_fn}):
            custom_partitioner_fn._uuid = "1"
            details1 = FxGraphHashDetails(None, [], {}, [])
            details2 = FxGraphHashDetails(None, [], {}, [])

            custom_partitioner_fn._uuid = "2"
            details3 = FxGraphHashDetails(None, [], {}, [])

            self.assertEqual(details1._custom_partitioner_fn, "1")
            self.assertEqual(details2._custom_partitioner_fn, "1")
            self.assertEqual(details3._custom_partitioner_fn, "2")

            gm = torch.fx.GraphModule({}, torch.fx.Graph())
            pickler = FxGraphCachePickler(gm)

            self.assertEqual(
                pickler.dumps(details1),
                pickler.dumps(details2),
            )
            self.assertNotEqual(
                pickler.dumps(details1),
                pickler.dumps(details3),
            )

    def test_hash_var_to_hint_override(self):
        """Test that different var_to_hint_override values produce different hashes."""
        details1 = FxGraphHashDetails(None, [], {}, [])
        details2 = FxGraphHashDetails(None, [], {}, [])

        details1.var_to_hint_override = {"s0": 64}
        details2.var_to_hint_override = {"s0": 64}
        details3 = FxGraphHashDetails(None, [], {}, [])
        details3.var_to_hint_override = {"s0": 99}

        gm = torch.fx.GraphModule({}, torch.fx.Graph())
        pickler = FxGraphCachePickler(gm)

        self.assertEqual(
            pickler.dumps(details1),
            pickler.dumps(details2),
        )
        self.assertNotEqual(
            pickler.dumps(details1),
            pickler.dumps(details3),
        )

        # Empty vs non-empty
        details4 = FxGraphHashDetails(None, [], {}, [])
        details4.var_to_hint_override = {}
        self.assertNotEqual(
            pickler.dumps(details1),
            pickler.dumps(details4),
        )

    def test_bypass_unsupported(self):
        """
        Test _reduce_unsupported
        """
        gm = torch.fx.GraphModule({}, torch.fx.Graph())
        with self.assertRaises(BypassFxGraphCache):
            FxGraphCachePickler(gm).dumps(
                torch.fx.experimental._backward_state.BackwardState()
            )

    def test_bypass_on_runtime_error(self):
        """
        Test that RuntimeError raised by pybind11 during pickling (e.g., from
        OpOverload._op which is a C++ function pointer) is caught and converted
        to BypassFxGraphCache.
        """

        class Pybind11LikeUnpickleableObject:
            """An object that raises RuntimeError like pybind11 does when pickled."""

            def __reduce__(self):
                raise RuntimeError(
                    "<pybind11_builtins.pybind11_object> is not pickleable."
                )

        gm = torch.fx.GraphModule({}, torch.fx.Graph())
        pickler = FxGraphCachePickler(gm)

        with self.assertRaises(BypassFxGraphCache):
            pickler.dumps(Pybind11LikeUnpickleableObject())

    def test_non_pybind11_runtime_error_propagates(self):
        """
        Test that RuntimeErrors not matching pybind11 pickle pattern propagate up.
        """

        class OtherRuntimeErrorObject:
            """An object that raises a non-pybind11 RuntimeError when pickled."""

            def __reduce__(self):
                raise RuntimeError("Some other runtime error")

        gm = torch.fx.GraphModule({}, torch.fx.Graph())
        pickler = FxGraphCachePickler(gm)

        with self.assertRaises(RuntimeError):
            pickler.dumps(OtherRuntimeErrorObject())

    def test_stable_strings(self):
        """
        Test that objects containing identical strings pickle the same
        even if they are not the same id.
        """
        s1 = "string"
        s2 = "strin"  # codespell:ignore
        s2 += "g"

        self.assertNotEqual(id(s1), id(s2))

        gm = torch.fx.GraphModule({}, torch.fx.Graph())
        pickler = FxGraphCachePickler(gm)
        self.assertEqual(
            pickler.dumps([s1, s1]),
            pickler.dumps([s1, s2]),
        )

    def test_pickle_opaque_type_with_cyclic_references(self):
        """
        Test that FxGraphCachePickler can pickle a FakeScriptObject wrapping an
        opaque type whose real_obj has cyclic references.  Before the fix,
        fast-mode pickling (no memo table) would hit a ValueError on cycles.
        """
        from torch._library.fake_class_registry import FakeScriptObject

        obj = _CyclicOpaque()
        obj.child = obj  # create a cycle

        fake = FakeScriptObject(
            wrapped_obj=None,
            script_class_name="test::_CyclicOpaque",
            x=obj,
        )

        gm = torch.fx.GraphModule({}, torch.fx.Graph())
        pickler = FxGraphCachePickler(gm)
        # Should succeed — the pickler disables fast mode for opaque types
        # so the memo table can track the cycle.
        data = pickler.dumps(fake)
        self.assertIsNotNone(data)

    def test_get_hash_for_files(self):
        """
        Test the get_hash_for_files helper.
        """
        # delete=True does not work on Windows.
        # See https://docs.python.org/3.12/library/tempfile.html#tempfile.NamedTemporaryFile
        with tempfile.NamedTemporaryFile(delete=False) as temp:
            try:
                temp.write(b"contents")
                temp.flush()

                hash1 = get_hash_for_files((temp.name,))
                get_hash_for_files.cache_clear()
                hash2 = get_hash_for_files((temp.name,))

                temp.write(b" ")
                temp.flush()
                get_hash_for_files.cache_clear()
                hash3 = get_hash_for_files((temp.name,))

                self.assertEqual(hash1, hash2)
                self.assertNotEqual(hash1, hash3)
            finally:
                temp.close()
                os.unlink(temp.name)

    def test_reducer_override_unpicklable_type(self):
        """
        Test that FxGraphCachePickler handles objects whose __reduce_ex__
        raises TypeError (e.g. pybind11 enums) via reducer_override instead
        of crashing or bypassing the cache.
        """

        class UnpicklableEnum:
            """Simulates a pybind11 enum that cannot be pickled."""

            def __init__(self, name):
                self.name = name

            def __reduce_ex__(self, protocol):
                raise TypeError("cannot pickle 'UnpicklableEnum' object")

        gm = torch.fx.GraphModule({}, torch.fx.Graph())
        pickler = FxGraphCachePickler(gm)

        obj_a = UnpicklableEnum("SUM")
        obj_b = UnpicklableEnum("SUM")
        obj_c = UnpicklableEnum("PRODUCT")

        # Same name -> same hash (stability)
        self.assertEqual(pickler.dumps(obj_a), pickler.dumps(obj_b))
        # Different name -> different hash
        self.assertNotEqual(pickler.dumps(obj_a), pickler.dumps(obj_c))

    def test_reducer_override_unpicklable_with_pybind11_pattern(self):
        """
        Test reducer_override with objects that have the pybind11 enum
        accessor pattern (obj.type.name).
        """

        class _EnumType:
            def __init__(self, name):
                self.name = name

        class Pybind11Enum:
            """Simulates pybind11 enum with .type.name access pattern."""

            def __init__(self, type_name, value):
                self.type = _EnumType(type_name)
                self.value = value

            def __reduce_ex__(self, protocol):
                raise TypeError("cannot pickle 'Pybind11Enum' object")

        gm = torch.fx.GraphModule({}, torch.fx.Graph())
        pickler = FxGraphCachePickler(gm)

        obj1 = Pybind11Enum("ReduceOp", 0)
        obj2 = Pybind11Enum("ReduceOp", 0)
        obj3 = Pybind11Enum("AllReduceOp", 0)

        # Same type.name -> same hash
        self.assertEqual(pickler.dumps(obj1), pickler.dumps(obj2))
        # Different type.name -> different hash
        self.assertNotEqual(pickler.dumps(obj1), pickler.dumps(obj3))

    def test_reducer_override_unpicklable_with_value_pattern(self):
        """
        Test reducer_override with objects that only expose a .value
        accessor (no .type.name or .name).
        """

        class ValueOnlyObj:
            def __init__(self, value):
                self.value = value

            def __reduce_ex__(self, protocol):
                raise TypeError("cannot pickle 'ValueOnlyObj' object")

        gm = torch.fx.GraphModule({}, torch.fx.Graph())
        pickler = FxGraphCachePickler(gm)

        obj1 = ValueOnlyObj(42)
        obj2 = ValueOnlyObj(42)
        obj3 = ValueOnlyObj(99)

        # Same value -> same hash
        self.assertEqual(pickler.dumps(obj1), pickler.dumps(obj2))
        # Different value -> different hash
        self.assertNotEqual(pickler.dumps(obj1), pickler.dumps(obj3))

    def test_reducer_override_does_not_affect_normal_types(self):
        """
        Test that reducer_override returns NotImplemented for types that
        pickle normally, so standard pickling is used for them.
        """
        gm = torch.fx.GraphModule({}, torch.fx.Graph())
        pickler = FxGraphCachePickler(gm)

        # Normal picklable objects should work as before
        data = pickler.dumps(42)
        self.assertEqual(pickle.loads(data), 42)

        data = pickler.dumps("hello")
        self.assertEqual(pickle.loads(data), "hello")

        data = pickler.dumps([1, 2, 3])
        self.assertEqual(pickle.loads(data), [1, 2, 3])

    def test_reducer_override_caches_probed_types(self):
        """
        Test that once a type is probed, it is cached in _pickleable_type_cache
        for subsequent fast-path lookups (both picklable and unpicklable).
        """

        class AnotherUnpicklable:
            def __init__(self, name):
                self.name = name

            def __reduce_ex__(self, protocol):
                raise TypeError("cannot pickle")

        gm = torch.fx.GraphModule({}, torch.fx.Graph())
        pickler = FxGraphCachePickler(gm)
        self.addCleanup(
            FxGraphCachePickler._pickleable_type_cache.pop, AnotherUnpicklable, None
        )

        # Unpicklable type gets cached as False (class-level cache)
        self.assertNotIn(AnotherUnpicklable, FxGraphCachePickler._pickleable_type_cache)
        pickler.dumps(AnotherUnpicklable("x"))
        self.assertFalse(FxGraphCachePickler._pickleable_type_cache[AnotherUnpicklable])

        # Second call should use fast path (same result)
        obj1 = AnotherUnpicklable("y")
        obj2 = AnotherUnpicklable("y")
        self.assertEqual(pickler.dumps(obj1), pickler.dumps(obj2))

    def test_reducer_override_bypasses_cache_for_totally_opaque_types(self):
        """
        Test that unpicklable objects with no stable repr and no known
        accessors cause BypassFxGraphCache instead of silently producing
        a potentially incorrect cache key.
        """

        class TotallyOpaque:
            def __reduce_ex__(self, protocol):
                raise TypeError("cannot pickle")

        gm = torch.fx.GraphModule({}, torch.fx.Graph())
        pickler = FxGraphCachePickler(gm)
        self.addCleanup(
            FxGraphCachePickler._pickleable_type_cache.pop, TotallyOpaque, None
        )

        with self.assertRaises(BypassFxGraphCache):
            pickler.dumps(TotallyOpaque())

    def test_custom_op_opaque_output_metadata_is_hashable(self):
        """Opaque non-tensor values in a custom op's output meta must not fail pickling."""

        class _Unpicklable:
            def __reduce__(self):
                raise TypeError("unpicklable")

        class _OtherUnpicklable:
            def __reduce__(self):
                raise TypeError("unpicklable")

        @torch.library.custom_op("mylib::opaque_meta_test", mutates_args=())
        def op(x: torch.Tensor) -> torch.Tensor:
            return x.clone()

        gm = torch.fx.symbolic_trace(lambda x: torch.ops.mylib.opaque_meta_test(x))
        call_node = next(n for n in gm.graph.nodes if n.op == "call_function")

        def get_hash(val):
            call_node.meta["val"] = val
            return FxGraphCachePickler(gm).get_hash(FxGraphHashDetails(gm, [], {}, []))

        # Two instances of the same opaque type hash equal; a different type differs.
        self.assertEqual(get_hash((_Unpicklable(),)), get_hash((_Unpicklable(),)))
        self.assertNotEqual(
            get_hash((_Unpicklable(),)), get_hash((_OtherUnpicklable(),))
        )

    def test_custom_op_output_metadata_hashes_tensor_metadata_only(self):
        """Non-fake tensors and subclasses key on metadata and honor pickler hooks."""
        from torch._functorch._aot_autograd.autograd_cache import (
            AOTAutogradCachePickler,
        )
        from torch._subclasses.fake_tensor import FakeTensorMode

        class _UnpicklableAttr:
            def __reduce__(self):
                raise TypeError("unpicklable")

        class _FakeWrappingSub(torch.Tensor):
            @staticmethod
            def __new__(cls, inner, tag):
                out = torch.Tensor._make_wrapper_subclass(
                    cls,
                    inner.shape,
                    strides=inner.stride(),
                    dtype=inner.dtype,
                    device=inner.device,
                )
                out.inner = inner
                out.tag = tag
                return out

            def __tensor_flatten__(self):
                return ["inner"], self.tag

            @classmethod
            def __tensor_unflatten__(
                cls, inner_tensors, meta, outer_size, outer_stride
            ):
                return cls(inner_tensors["inner"], meta)

            @classmethod
            def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
                raise NotImplementedError

        class _StableHashSub(torch.Tensor):
            @staticmethod
            def __new__(cls, inner, cache_key):
                out = torch.Tensor._make_wrapper_subclass(
                    cls,
                    inner.shape,
                    strides=inner.stride(),
                    dtype=inner.dtype,
                    device=inner.device,
                )
                out.inner = inner
                out.cache_key = cache_key
                return out

            def _stable_hash_for_caching(self) -> str:
                return f"stable:{self.cache_key}"

            def __tensor_flatten__(self):
                return ["inner"], self.cache_key

            @classmethod
            def __tensor_unflatten__(
                cls, inner_tensors, meta, outer_size, outer_stride
            ):
                return cls(inner_tensors["inner"], meta)

            @classmethod
            def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
                raise NotImplementedError

        class _DeviceSub(torch.Tensor):
            @staticmethod
            def __new__(cls, device):
                return torch.Tensor._make_wrapper_subclass(
                    cls, (4, 8), strides=(8, 1), dtype=torch.float32, device=device
                )

            @classmethod
            def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
                raise NotImplementedError

        @torch.library.custom_op("mylib::non_fake_meta_test", mutates_args=())
        def op(x: torch.Tensor) -> torch.Tensor:
            return x.clone()

        gm = torch.fx.symbolic_trace(lambda x: torch.ops.mylib.non_fake_meta_test(x))
        call_node = next(n for n in gm.graph.nodes if n.op == "call_function")

        def get_hash(val, *, device_id_agnostic=False, pickler_cls=FxGraphCachePickler):
            call_node.meta["val"] = val
            details = FxGraphHashDetails(gm, [], {}, [])
            if pickler_cls is FxGraphCachePickler:
                pickler = pickler_cls(gm, device_id_agnostic=device_id_agnostic)
            else:
                pickler = pickler_cls(gm)
            return pickler.get_hash(details)

        # Meta tensors have no data; real tensors and subclasses differ only in data.
        for make in (
            lambda fill: torch.full((4, 8), fill, device="meta"),
            lambda fill: torch.full((4, 8), fill),
            lambda fill: TwoTensor(torch.full((4, 8), fill), torch.full((4, 8), fill)),
        ):
            self.assertEqual(get_hash(make(0.0)), get_hash(make(1.0)))
        self.assertNotEqual(
            get_hash(torch.zeros(4, 8)), get_hash(torch.zeros(8, 4).t())
        )

        # FakeTensor-wrapped subclasses with unpicklable attrs must hash via metadata.
        with FakeTensorMode():
            fake1 = torch.empty((4, 8))
            fake2 = torch.empty((4, 8))
            sub1 = _FakeWrappingSub(fake1, _UnpicklableAttr())
            sub2 = _FakeWrappingSub(fake2, _UnpicklableAttr())
        self.assertEqual(get_hash(sub1), get_hash(sub2))
        from torch._inductor.codecache import _TensorMetadataRef

        self.assertNotIn("object at 0x", repr(_TensorMetadataRef(torch.zeros(4, 8))))

        # CooR: bare torch.device leaves must strip the compiling rank's device index.
        with unittest.mock.patch(
            "torch.fx.experimental.proxy_tensor._coor_device_index_is_current",
            side_effect=lambda d: d.type == "cuda" and d.index is not None,
        ):
            self.assertEqual(
                get_hash(torch.device("cuda", 0)),
                get_hash(torch.device("cuda", 3)),
            )

        # Non-fake tensors must honor device_id_agnostic normalization.
        self.assertEqual(
            get_hash(_DeviceSub("cuda:0"), device_id_agnostic=True),
            get_hash(_DeviceSub("cuda:1"), device_id_agnostic=True),
        )

        # AOTAutogradCachePickler must preserve subclass _stable_hash_for_caching.
        self.assertNotEqual(
            get_hash(
                _StableHashSub(torch.empty((4, 8)), "a"),
                pickler_cls=AOTAutogradCachePickler,
            ),
            get_hash(
                _StableHashSub(torch.empty((4, 8)), "b"),
                pickler_cls=AOTAutogradCachePickler,
            ),
        )

        # A graph without custom ops adds nothing to the key.
        aten_gm = torch.fx.symbolic_trace(lambda x: torch.ops.aten.add(x, 1))
        details = FxGraphHashDetails(aten_gm, [], {}, [])
        self.assertFalse(hasattr(details, "custom_op_output_metadata"))

    def test_custom_op_output_metadata_edge_cases(self):
        """Cover SymFloat, exact leaf types, alignment, CppFakeTensor parity,
        schema mutations, outer subclass metadata, and tensor flatten metadata."""
        from torch._functorch._aot_autograd.autograd_cache import (
            AOTAutogradCachePickler,
        )
        from torch._subclasses.fake_tensor import FakeTensorMode
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        @torch.library.custom_op("mylib::meta_edge_cases", mutates_args=())
        def op(x: torch.Tensor) -> torch.Tensor:
            return x.clone()

        gm = torch.fx.symbolic_trace(lambda x: torch.ops.mylib.meta_edge_cases(x))
        call_node = next(n for n in gm.graph.nodes if n.op == "call_function")

        def get_hash(val, *, pickler_cls=FxGraphCachePickler):
            call_node.meta["val"] = val
            return pickler_cls(gm).get_hash(FxGraphHashDetails(gm, [], {}, []))

        with self.subTest(case="symfloat"):
            from torch._dynamo.source import ConstantSource

            se = ShapeEnv()
            s0 = se.create_symintnode(se.create_symbol(4, ConstantSource("s0")), hint=4)
            self.assertEqual(get_hash(s0 / 2.0), get_hash(s0 / 2.0))
            self.assertNotEqual(get_hash(s0 / 2.0), get_hash(s0 / 4.0))

        with self.subTest(case="exact_leaf_types"):

            class _UnpicklableStr(str):
                __slots__ = ()

                def __reduce_ex__(self, protocol):
                    raise TypeError("unpicklable")

            self.assertEqual(
                get_hash(_UnpicklableStr("a")), get_hash(_UnpicklableStr("b"))
            )

        with self.subTest(case="alignment"):
            with FakeTensorMode():
                buf = torch.empty(16)
                self.assertNotEqual(get_hash(buf[:-1]), get_hash(buf[1:]))

        with self.subTest(case="cpp_fake_tensor_parity"):
            from torch._subclasses.fake_tensor import CppFakeTensorMode

            with FakeTensorMode():
                py_fake = torch.empty(4, 8)
                py_two = TwoTensor(torch.empty(4, 8), torch.empty(4, 8))
            with CppFakeTensorMode():
                cpp_fake = torch.empty(4, 8)
                cpp_two = TwoTensor(torch.empty(4, 8), torch.empty(4, 8))

            for pickler_cls in (FxGraphCachePickler, AOTAutogradCachePickler):
                self.assertEqual(
                    get_hash(py_fake, pickler_cls=pickler_cls),
                    get_hash(cpp_fake, pickler_cls=pickler_cls),
                )
            self.assertEqual(
                get_hash(py_two, pickler_cls=AOTAutogradCachePickler),
                get_hash(cpp_two, pickler_cls=AOTAutogradCachePickler),
            )

        with self.subTest(case="subclass_outer_and_meta_tensor"):

            class _OuterSubA(torch.Tensor):
                @staticmethod
                def __new__(cls, inner, *, strides=None, dtype=None, meta=None):
                    out = torch.Tensor._make_wrapper_subclass(
                        cls,
                        inner.shape,
                        strides=strides if strides is not None else inner.stride(),
                        dtype=dtype if dtype is not None else inner.dtype,
                        device=inner.device,
                    )
                    out.inner = inner
                    out.meta = meta
                    return out

                def __tensor_flatten__(self):
                    return ["inner"], self.meta

                @classmethod
                def __tensor_unflatten__(
                    cls, inner_tensors, meta, outer_size, outer_stride
                ):
                    return cls(inner_tensors["inner"], strides=outer_stride, meta=meta)

                @classmethod
                def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
                    raise NotImplementedError

            class _OuterSubB(_OuterSubA):
                pass

            real_a = torch.tensor([0.5, 2.0])
            real_b = torch.tensor([0.7, 3.0])
            meta_t = torch.empty(3, device="meta")
            with FakeTensorMode():
                inner = torch.empty((4, 4), dtype=torch.float32)
                base_sub = _OuterSubA(inner, strides=(4, 1), dtype=torch.float32)
                diff_stride = _OuterSubA(inner, strides=(1, 4), dtype=torch.float32)
                diff_dtype = _OuterSubA(inner, strides=(4, 1), dtype=torch.float16)
                diff_type = _OuterSubB(inner, strides=(4, 1), dtype=torch.float32)
                meta_a = _OuterSubA(inner, meta=real_a)
                meta_b = _OuterSubA(inner, meta=real_b)
                meta_device = _OuterSubA(inner, meta=meta_t)

            h_base = get_hash(base_sub, pickler_cls=AOTAutogradCachePickler)
            self.assertNotEqual(
                h_base, get_hash(diff_stride, pickler_cls=AOTAutogradCachePickler)
            )
            self.assertNotEqual(
                h_base, get_hash(diff_dtype, pickler_cls=AOTAutogradCachePickler)
            )
            self.assertNotEqual(
                h_base, get_hash(diff_type, pickler_cls=AOTAutogradCachePickler)
            )
            self.assertNotEqual(
                get_hash(meta_a, pickler_cls=AOTAutogradCachePickler),
                get_hash(meta_b, pickler_cls=AOTAutogradCachePickler),
            )
            self.assertEqual(
                get_hash(meta_device, pickler_cls=AOTAutogradCachePickler),
                get_hash(meta_device, pickler_cls=AOTAutogradCachePickler),
            )

        with self.subTest(case="schema_mutation"):
            with torch.library._scoped_library("mylib", "DEF") as lib_a:
                lib_a.define("schema_none_op(Tensor x, Tensor out) -> ()")
                gm_a = torch.fx.symbolic_trace(
                    lambda x, out: torch.ops.mylib.schema_none_op(x, out)
                )
                node_a = next(n for n in gm_a.graph.nodes if n.op == "call_function")
                node_a.meta["val"] = None
                h_pure = FxGraphCachePickler(gm_a).get_hash(
                    FxGraphHashDetails(gm_a, [], {}, [])
                )

            with torch.library._scoped_library("mylib", "DEF") as lib_b:
                lib_b.define("schema_none_op(Tensor x, Tensor(a!) out) -> ()")
                gm_b = torch.fx.symbolic_trace(
                    lambda x, out: torch.ops.mylib.schema_none_op(x, out)
                )
                node_b = next(n for n in gm_b.graph.nodes if n.op == "call_function")
                node_b.meta["val"] = None
                h_mut = FxGraphCachePickler(gm_b).get_hash(
                    FxGraphHashDetails(gm_b, [], {}, [])
                )

            self.assertNotEqual(h_pure, h_mut)

    def test_opaque_object_cache_key_uses_use_real_members(self):
        key = _get_stable_obj_key(_OpaqueWithMembers("a", 1, level=5))
        type_id = f"{_OpaqueWithMembers.__module__}.{_OpaqueWithMembers.__qualname__}"
        self.assertEqual(
            key, f"{type_id}:{repr([('ident', 1), ('level', 5), ('tag', 'a')])}"
        )
        # ``name`` is not a registered member, so it must not leak into the key.
        self.assertNotIn("name", key)
        self.assertNotIn("0x", key)

    def test_opaque_object_cache_key_distinguishes_member_values(self):
        base_obj = _OpaqueWithMembers("a", 1, level=0)
        base = _get_stable_obj_key(base_obj)
        self.assertEqual(base, _get_stable_obj_key(_OpaqueWithMembers("a", 1, level=0)))
        # The result of a USE_REAL method is baked into the graph, so it must
        # change the key even when the other members are equal.
        self.assertNotEqual(
            base, _get_stable_obj_key(_OpaqueWithMembers("a", 1, level=1))
        )
        self.assertNotEqual(
            base, _get_stable_obj_key(_OpaqueWithMembers("b", 1, level=0))
        )
        self.assertNotEqual(
            base, _get_stable_obj_key(_OpaqueWithMembers("a", 2, level=0))
        )

    def test_opaque_object_key_is_used_by_fx_graph_cache_pickler(self):
        self.addCleanup(
            FxGraphCachePickler._pickleable_type_cache.pop, _OpaqueWithMembers, None
        )
        gm = torch.fx.GraphModule({}, torch.fx.Graph())
        pickler = FxGraphCachePickler(gm)
        # Keep both objects alive: with an address-based key, reusing a freed
        # address would make the keys accidentally match.
        a = _OpaqueWithMembers("a", 1, level=0)
        b = _OpaqueWithMembers("a", 1, level=0)
        c = _OpaqueWithMembers("a", 1, level=1)
        self.assertEqual(pickler.dumps(a), pickler.dumps(b))
        self.assertNotEqual(pickler.dumps(a), pickler.dumps(c))

    def test_opaque_object_cache_key_bypasses_for_unevaluable_members(self):
        # A USE_REAL method that takes a parameter, and a member that returns a
        # non-primitive, cannot be captured in the key: the cache is bypassed
        # instead of falling back to the address-bearing accessor probes.
        gm = torch.fx.GraphModule({}, torch.fx.Graph())
        for cls in (_OpaqueWithArgs, _OpaqueWithNonPrimitive):
            self.addCleanup(FxGraphCachePickler._pickleable_type_cache.pop, cls, None)
            with self.subTest(cls=cls.__name__):
                self.assertIsNone(_get_stable_obj_key(cls()))
                with self.assertRaisesRegex(
                    BypassFxGraphCache, "Cannot produce stable cache key"
                ):
                    FxGraphCachePickler(gm).dumps(cls())

    def test_unpicklable_enum_cache_key(self):
        class Choice(enum.Enum):
            FIRST = 1
            SECOND = 2

            def __reduce_ex__(self, protocol):
                raise TypeError("cannot pickle")

        self.addCleanup(FxGraphCachePickler._pickleable_type_cache.pop, Choice, None)
        pickler = FxGraphCachePickler(torch.fx.GraphModule({}, torch.fx.Graph()))
        self.assertNotEqual(pickler.dumps(Choice.FIRST), pickler.dumps(Choice.SECOND))

    def test_opaque_object_cache_key_includes_guard_values(self):
        obj = _OpaqueWithMembers("a", 1)
        info = torch._library.opaque_object.get_opaque_obj_info(type(obj))
        if info is None:
            self.fail("Expected a registered opaque type")
        # Only the guard sees the tag. No USE_REAL member can distinguish it.
        with (
            mock.patch.object(info, "members", {}),
            mock.patch.object(info, "guard_fn", lambda x: [x.tag]),
        ):
            key = _get_stable_obj_key(obj)
            self.assertIsNotNone(key)
            self.assertEqual(key, _get_stable_obj_key(_OpaqueWithMembers("a", 1)))
            self.assertNotEqual(key, _get_stable_obj_key(_OpaqueWithMembers("b", 1)))

    def test_opaque_object_cache_key_bypasses_uncaptured_state(self):
        opaque = torch._library.opaque_object
        obj = _OpaqueWithMembers("a", 1)
        info = opaque.get_opaque_obj_info(type(obj))
        if info is None:
            self.fail("Expected a registered opaque type")
        with mock.patch.object(info, "members", {}):
            self.assertIsNotNone(_get_stable_obj_key(obj))
            for method in ("__eq__", "__ne__"):
                with self.subTest(method=method), mock.patch.object(type(obj), method):
                    self.assertIsNone(_get_stable_obj_key(obj))
            with mock.patch.object(info, "opaque_typ", "constant"):
                self.assertIsNone(_get_stable_obj_key(obj))
            for guards in ([object()], [float("nan")], None):
                with mock.patch.object(info, "guard_fn", return_value=guards):
                    self.assertIsNone(_get_stable_obj_key(obj))
            with mock.patch.object(info, "guard_fn", side_effect=RuntimeError):
                self.assertIsNone(_get_stable_obj_key(obj))
        with mock.patch.dict(info.members, {"tag": opaque.MemberType.INLINED}):
            self.assertIsNone(_get_stable_obj_key(obj))

    def test_opaque_object_cache_key_bypasses_primitive_subclasses(self):
        class CustomInt(int):
            def __repr__(self):
                return "same"

        self.assertIsNone(_get_stable_obj_key(_OpaqueWithMembers("a", CustomInt(1))))

    @unittest.skipUnless(torch.distributed.is_available(), "requires distributed")
    def test_opaque_object_cache_key_bypasses_optional_pybind_argument(self):
        from torch.distributed.tensor.placement_types import Shard

        # is_shard(dim=None) succeeds without arguments, but passing a dim
        # can change its result.
        with mock.patch.object(_OpaqueWithArgs, "merge", Shard(0).is_shard):
            self.assertIsNone(_get_stable_obj_key(_OpaqueWithArgs()))


class TestCudaCompileCommand(TestCase):
    def setUp(self):
        super().setUp()
        cuda_compile_utils._cuda_driver_lib_dirs.cache_clear()
        self.addCleanup(cuda_compile_utils._cuda_driver_lib_dirs.cache_clear)

    def test_cuda_driver_lib_dirs_from_ldconfig(self):
        ldconfig_output = (
            b"\tlibcuda.so.1 (libc6,x86-64) => /usr/lib/x86_64-linux-gnu/libcuda.so.1\n"
        )
        with (
            mock.patch("subprocess.check_output", return_value=ldconfig_output),
            mock.patch.dict(os.environ, {"LD_LIBRARY_PATH": ""}),
        ):
            self.assertEqual(
                cuda_compile_utils._cuda_driver_lib_dirs(),
                ["/usr/lib/x86_64-linux-gnu"],
            )

    @unittest.skipIf(IS_WINDOWS, "LD_LIBRARY_PATH and libcuda.so.1 are Linux-only")
    def test_cuda_driver_lib_dirs_from_ld_library_path(self):
        with tempfile.TemporaryDirectory() as cuda_dir:
            open(os.path.join(cuda_dir, "libcuda.so.1"), "w").close()
            with (
                mock.patch("subprocess.check_output", return_value=b""),
                mock.patch.dict(os.environ, {"LD_LIBRARY_PATH": cuda_dir}),
            ):
                self.assertEqual(
                    cuda_compile_utils._cuda_driver_lib_dirs(),
                    [cuda_dir],
                )

    def test_cuda_lib_options_uses_versioned_driver_soname(self):
        with (
            mock.patch(
                "torch.utils.cpp_extension.library_paths",
                return_value=["/fake/cuda/lib64"],
            ),
            mock.patch.object(
                cuda_compile_utils, "_transform_cuda_paths", lambda lpaths: None
            ),
            mock.patch.object(cuda_compile_utils, "is_linux", lambda: True),
            mock.patch.object(
                cuda_compile_utils,
                "_cuda_driver_lib_dirs",
                return_value=["/usr/lib/x86_64-linux-gnu"],
            ),
        ):
            flags = cuda_compile_utils._cuda_lib_options()

        self.assertIn("-L/usr/lib/x86_64-linux-gnu", flags)
        self.assertIn("-l:libcuda.so.1", flags)
        self.assertNotIn("-lcuda", flags)
        self.assertIn("-lcudart", flags)

    def test_cuda_lib_options_keeps_stub_fallback_without_driver_soname(self):
        with (
            mock.patch(
                "torch.utils.cpp_extension.library_paths",
                return_value=["/fake/cuda/lib64", "/fake/cuda/lib64/stubs"],
            ),
            mock.patch.object(
                cuda_compile_utils, "_transform_cuda_paths", lambda lpaths: None
            ),
            mock.patch.object(cuda_compile_utils, "is_linux", lambda: True),
            mock.patch.object(
                cuda_compile_utils, "_cuda_driver_lib_dirs", return_value=[]
            ),
        ):
            flags = cuda_compile_utils._cuda_lib_options()

        self.assertIn("-lcuda", flags)
        self.assertNotIn("-l:libcuda.so.1", flags)
        self.assertIn("-lcudart", flags)

    @requires_cuda_and_triton
    @unittest.skipIf(
        IS_WINDOWS,
        "CUTLASS nvcc compile command (_cuda_lib_options) only supports Linux",
    )
    def test_cuda_compile_command(self):
        cmd_no_extra_args: str = cuda_compile_command(
            ["abc.cu", "def.cu"], "output", "so"
        )
        if "nvcc " not in cmd_no_extra_args:
            raise AssertionError(cmd_no_extra_args)
        if "abc.cu" not in cmd_no_extra_args:
            raise AssertionError(cmd_no_extra_args)
        if "def.cu" not in cmd_no_extra_args:
            raise AssertionError(cmd_no_extra_args)
        if "output" not in cmd_no_extra_args:
            raise AssertionError(cmd_no_extra_args)
        cmd_extra_args: str = cuda_compile_command(
            ["abc.cu", "def.cu"], "output", "so", ["-Wwhatever", "-nothing"]
        )
        if "nvcc " not in cmd_extra_args:
            raise AssertionError(cmd_extra_args)
        if " -Wwhatever" not in cmd_extra_args:
            raise AssertionError(cmd_extra_args)
        if " -nothing" not in cmd_extra_args:
            raise AssertionError(cmd_extra_args)
        if "abc.cu" not in cmd_extra_args:
            raise AssertionError(cmd_extra_args)
        if "def.cu" not in cmd_extra_args:
            raise AssertionError(cmd_extra_args)
        if "output " not in cmd_extra_args:
            raise AssertionError(cmd_extra_args)
        with mock.patch("subprocess.check_output") as check_output_mock:
            CUDACodeCache.compile("test123.cu", "so", ["-Wsomething"])
            check_output_mock.assert_called()
            cmd_parts: list[str] = check_output_mock.call_args[0][0]
            if not cmd_parts[0].endswith("nvcc"):
                raise AssertionError(cmd_parts)
            if "-Wsomething" not in cmd_parts:
                raise AssertionError(cmd_parts)
            if "-DNDEBUG" not in cmd_parts:
                raise AssertionError(cmd_parts)


@instantiate_parametrized_tests
class TestAutotuneCache(TestCase):
    device_type = GPU_TYPE

    def setUp(self):
        super().setUp()
        counters.clear()
        PatchCaches.setUp()
        CacheArtifactManager.clear()

    def tearDown(self):
        super().tearDown()
        PatchCaches.tearDown()

    def reset(self):
        PyCodeCache.cache_clear(purge=True)
        torch._dynamo.reset()
        clear_caches()

    def test_remote_only_autotune_records_cache_artifacts(self):
        from torch._inductor.runtime.autotune_cache import AutotuneCache

        class RemoteCacheStub:
            def __init__(self) -> None:
                self.cache = {}

            def get(self, key):
                return self.cache.get(key)

            def put(self, key, value) -> None:
                self.cache[key] = value

        class ConfigStub:
            kwargs = {"BLOCK_M": 16, "BLOCK_N": 16}
            num_warps = 4
            num_stages = 3

        remote_cache = RemoteCacheStub()
        inductor_meta = {
            "autotune_local_cache": False,
            "autotune_remote_cache": True,
            "backend_hash": "backend_hash",
            "is_fbcode": False,
        }

        with mock.patch(
            "torch._inductor.runtime.autotune_cache.create_cache",
            return_value=remote_cache,
        ):
            autotune_cache = AutotuneCache.create(
                inductor_meta,
                os.path.join(cache_dir(), "aa", "kernel.py"),
                "configs_hash",
            )

        self.assertIsNotNone(autotune_cache)
        autotune_cache = cast(AutotuneCache, autotune_cache)
        self.assertIsNone(autotune_cache.local_cache)
        self.assertIsNotNone(autotune_cache.remote_cache)
        self.assertIsNotNone(autotune_cache.artifact_recorder)
        artifact_recorder = cast(
            CacheArtifactRecorder, autotune_cache.artifact_recorder
        )
        expected_artifact_key = artifact_recorder.key

        CacheArtifactManager.clear()
        autotune_cache.save(ConfigStub(), time_taken_ns=1_000_000)

        artifacts = torch.compiler.save_cache_artifacts()
        self.assertIsNotNone(artifacts)
        artifacts = cast(tuple[bytes, CacheInfo], artifacts)
        _, cache_info = artifacts
        self.assertEqual(cache_info.autotune_artifacts, [expected_artifact_key])

        CacheArtifactManager.clear()
        self.assertIsNotNone(autotune_cache._read())
        artifacts = torch.compiler.save_cache_artifacts()
        self.assertIsNotNone(artifacts)
        artifacts = cast(tuple[bytes, CacheInfo], artifacts)
        _, cache_info = artifacts
        self.assertEqual(cache_info.autotune_artifacts, [expected_artifact_key])

    def test_unpickled_autotune_cache_saves_to_local_cache_dir(self):
        from torch._inductor.runtime.autotune_cache import AutotuneCache

        class ConfigStub:
            kwargs = {"XBLOCK": 128}
            num_warps = 4
            num_stages = 1

        inductor_meta = {
            "autotune_local_cache": True,
            "autotune_remote_cache": False,
            "is_fbcode": False,
        }
        # Pickled on a host whose cache dir does not exist on this one.
        with tempfile.TemporaryDirectory() as other_cache_dir:
            autotune_cache = AutotuneCache.create(
                inductor_meta,
                os.path.join(other_cache_dir, "aa", "kernel.py"),
                "configs_hash",
            )
            payload = pickle.dumps(autotune_cache)

        autotune_cache = pickle.loads(payload)
        autotune_cache.save(ConfigStub(), time_taken_ns=1_000_000)

        _, local_key = autotune_cache.local_cache
        self.assertEqual(os.path.dirname(local_key), os.path.join(cache_dir(), "aa"))
        self.assertTrue(os.path.isfile(local_key))
        self.assertFalse(os.path.exists(other_cache_dir))

    def _failing_remote_cache(self):
        from torch._inductor.remote_cache import (
            RemoteCache,
            RemoteCacheBackend,
            RemoteCacheJsonSerde,
        )

        class FailingBackend(RemoteCacheBackend[bytes]):
            def _get(self, key):
                raise RuntimeError("remote cache unavailable")

            def _put(self, key, data):
                raise RuntimeError("remote cache unavailable")

        return RemoteCache(FailingBackend(), RemoteCacheJsonSerde())

    def test_remote_read_failure_degrades_to_miss(self):
        from torch._inductor.runtime.autotune_cache import AutotuneCache

        cache = AutotuneCache(
            "test_hash", remote_cache=(self._failing_remote_cache(), "test_key")
        )
        with self.assertLogs(
            "torch._inductor.runtime.autotune_cache", level="WARNING"
        ) as logs:
            self.assertIsNone(cache._read())
        [record] = logs.records
        self.assertIsNone(record.exc_info)
        self.assertIn("RuntimeError: remote cache unavailable", record.getMessage())

    def test_remote_write_failure_is_harmless(self):
        from torch._inductor.runtime.autotune_cache import AutotuneCache

        class ConfigStub:
            kwargs = {"BLOCK_M": 16, "BLOCK_N": 16}
            num_warps = 4
            num_stages = 3

        cache = AutotuneCache(
            "test_hash", remote_cache=(self._failing_remote_cache(), "test_key")
        )
        with self.assertLogs(
            "torch._inductor.runtime.autotune_cache", level="WARNING"
        ) as logs:
            cache.save(ConfigStub(), time_taken_ns=1_000_000)
        [record] = logs.records
        self.assertIsNone(record.exc_info)
        self.assertIn("RuntimeError: remote cache unavailable", record.getMessage())

    def test_bundled_read_failure_degrades_to_miss(self):
        from torch._inductor.runtime.autotune_cache import _AutotuneCacheBundlerImpl

        bundler = _AutotuneCacheBundlerImpl("test_key", self._failing_remote_cache())
        with self.assertLogs(
            "torch._inductor.runtime.autotune_cache", level="WARNING"
        ) as logs:
            self.assertFalse(bundler._load_cache())
        [record] = logs.records
        self.assertIsNotNone(record.exc_info)

    def test_bundled_write_failure_is_harmless(self):
        from torch._inductor.runtime.autotune_cache import _AutotuneCacheBundlerImpl

        bundler = _AutotuneCacheBundlerImpl("test_key", self._failing_remote_cache())
        bundler.put("entry.best_config", {"BLOCK_M": 64})
        with self.assertLogs(
            "torch._inductor.runtime.autotune_cache", level="WARNING"
        ) as logs:
            bundler.end_compile()
        [record] = logs.records
        self.assertIsNotNone(record.exc_info)

    @config.patch({"bundled_autotune_remote_cache": True})
    def test_autotune_cache_bundler_is_compile_context_scoped(self):
        from torch._guards import compile_context, CompileContext
        from torch._inductor.runtime.autotune_cache import AutotuneCacheBundler

        class FakeBundledCache:
            def __init__(self):
                self.puts = []

            def get(self, key):
                return None

            def put(self, key, data):
                self.puts.append((key, data))

        cache1 = FakeBundledCache()
        cache2 = FakeBundledCache()
        inductor_meta = {
            "autotune_local_cache": True,
            "backend_hash": "backend",
            "bundled_autotune_remote_cache": True,
            "is_fbcode": False,
        }

        ctx1 = CompileContext(None)
        ctx2 = CompileContext(None)
        with mock.patch(
            "torch._inductor.runtime.autotune_cache.create_cache",
            side_effect=[cache1, cache2],
        ):
            with compile_context(ctx1):
                AutotuneCacheBundler.begin_compile(inductor_meta, code_hash="code1")
                AutotuneCacheBundler.put("/tmp/cache/aa/entry1.best_config", {"ctx": 1})

                with compile_context(ctx2):
                    AutotuneCacheBundler.begin_compile(inductor_meta, code_hash="code2")
                    AutotuneCacheBundler.put(
                        "/tmp/cache/bb/entry2.best_config", {"ctx": 2}
                    )
                    AutotuneCacheBundler.end_compile()

                AutotuneCacheBundler.put("/tmp/cache/aa/entry3.best_config", {"ctx": 1})
                AutotuneCacheBundler.end_compile()

        self.assertEqual(len(cache1.puts), 1)
        self.assertEqual(
            cache1.puts[0][1],
            {
                "entry1.best_config": {"ctx": 1},
                "entry3.best_config": {"ctx": 1},
            },
        )
        self.assertEqual(len(cache2.puts), 1)
        self.assertEqual(cache2.puts[0][1], {"entry2.best_config": {"ctx": 2}})

    @requires_triton()
    def test_read_best_keeps_bundled_entry_intact(self):
        from triton import Config

        from torch._guards import compile_context, CompileContext
        from torch._inductor.remote_cache import (
            RemoteCache,
            RemoteCacheBackend,
            RemoteCacheJsonSerde,
        )
        from torch._inductor.runtime.autotune_cache import (
            AutotuneCache,
            AutotuneCacheBundler,
        )

        entry = {
            "XBLOCK": 64,
            "num_warps": 4,
            "num_stages": 1,
            "configs_hash": "test_hash",
        }

        class LocalBackend(RemoteCacheBackend[bytes]):
            def _get(self, key):
                return json.dumps(entry).encode()

            def _put(self, key, data):
                pass

        class FakeBundledCache:
            def __init__(self):
                self.puts = []

            def get(self, key):
                return None

            def put(self, key, data):
                self.puts.append((key, data))

        bundled_cache = FakeBundledCache()
        inductor_meta = {
            "autotune_local_cache": True,
            "backend_hash": "backend",
            "bundled_autotune_remote_cache": True,
            "is_fbcode": False,
        }
        cache = AutotuneCache(
            "test_hash",
            local_cache=(
                RemoteCache(LocalBackend(), RemoteCacheJsonSerde()),
                "/tmp/cache/aa/entry.best_config",
            ),
        )
        with (
            mock.patch(
                "torch._inductor.runtime.autotune_cache.create_cache",
                return_value=bundled_cache,
            ),
            compile_context(CompileContext(None)),
        ):
            AutotuneCacheBundler.begin_compile(inductor_meta, code_hash="code")
            best = cache.read_best(
                inductor_meta, [Config({"XBLOCK": 64}, num_warps=4, num_stages=1)]
            )
            AutotuneCacheBundler.end_compile()

        self.assertIsNotNone(best)
        self.assertEqual(best.kwargs, {"XBLOCK": 64})
        self.assertEqual(len(bundled_cache.puts), 1)
        self.assertEqual(list(bundled_cache.puts[0][1].values()), [entry])

    @config.patch({"bundled_autotune_remote_cache": True})
    def test_autotune_cache_bundler_runs_in_saved_compile_context(self):
        from torch._guards import compile_context, CompileContext
        from torch._inductor.output_code import CompiledFxGraph
        from torch._inductor.runtime.autotune_cache import AutotuneCacheBundler

        class FakeBundledCache:
            def __init__(self):
                self.puts = []

            def get(self, key):
                return None

            def put(self, key, data):
                self.puts.append((key, data))

        cache = FakeBundledCache()
        inductor_meta = {
            "autotune_local_cache": True,
            "backend_hash": "backend",
            "bundled_autotune_remote_cache": True,
            "is_fbcode": False,
        }

        graph = CompiledFxGraph.__new__(CompiledFxGraph)
        graph.fx_kwargs = {}
        graph._compile_context = None

        def current_callable(inputs):
            AutotuneCacheBundler.put(
                "/tmp/cache/aa/entry.best_config", {"ctx": "saved"}
            )
            return inputs

        graph.current_callable = current_callable

        with mock.patch(
            "torch._inductor.runtime.autotune_cache.create_cache",
            return_value=cache,
        ):
            with compile_context(CompileContext(None)):
                AutotuneCacheBundler.begin_compile(inductor_meta, code_hash="code")
                graph._set_compile_context_for_autotune_cache()

            self.assertEqual(graph(["result"]), ["result"])

        self.assertEqual(len(cache.puts), 1)
        self.assertEqual(cache.puts[0][1], {"entry.best_config": {"ctx": "saved"}})
        self.assertIsNone(graph._compile_context)

    class _BundledCache:
        def __init__(self):
            self.gets = []
            self.puts = []

        def get(self, key):
            self.gets.append(key)
            return None

        def put(self, key, data):
            self.puts.append((key, dict(data)))

        def runs(self):
            return [sorted(e["run"] for e in data.values()) for _, data in self.puts]

    def _put_autotune_entry(self, name):
        from torch._inductor.runtime.autotune_cache import AutotuneCacheBundler

        AutotuneCacheBundler.put(f"/tmp/cache/aa/{name}.best_config", {"run": name})

    def _running(self, name):
        return lambda inputs: self._put_autotune_entry(name) or inputs

    def _bundled_graph(self, body, code_hash):
        from torch._inductor.output_code import CompiledFxGraph
        from torch._inductor.runtime.autotune_cache import AutotuneCacheBundler

        cache = self._BundledCache()
        inductor_meta = {
            "autotune_local_cache": True,
            "backend_hash": "backend",
            "bundled_autotune_remote_cache": True,
            "is_fbcode": False,
        }
        graph = CompiledFxGraph.__new__(CompiledFxGraph)
        graph.fx_kwargs = {}
        graph.compiled_fn_runner = None
        graph.current_callable = body
        with mock.patch(
            "torch._inductor.runtime.autotune_cache.create_cache", return_value=cache
        ):
            AutotuneCacheBundler.begin_compile(inductor_meta, code_hash=code_hash)
        self._put_autotune_entry(f"{code_hash}_load")
        graph._set_compile_context_for_autotune_cache()
        return graph, cache

    @config.patch({"bundled_autotune_remote_cache": True})
    def test_autotune_cache_bundler_is_graph_scoped(self):
        from torch._guards import compile_context, CompileContext
        from torch._inductor.runtime.autotune_cache import AutotuneCacheBundler

        ctx = CompileContext(None)
        with compile_context(ctx):
            graph0, cache0 = self._bundled_graph(self._running("run0"), "code0")
            graph1, cache1 = self._bundled_graph(self._running("run1"), "code1")

        self.assertEqual(graph1(["result1"]), ["result1"])
        self.assertEqual(graph0(["result0"]), ["result0"])

        self.assertNotEqual(cache0.puts[0][0], cache1.puts[0][0])
        self.assertEqual(cache0.runs(), [["code0_load", "run0"]])
        self.assertEqual(cache1.runs(), [["code1_load", "run1"]])
        self.assertIsNone(AutotuneCacheBundler.pending(ctx))

    @config.patch({"bundled_autotune_remote_cache": True})
    def test_autotune_cache_bundler_is_not_captured_by_next_graph(self):
        from torch._guards import compile_context, CompileContext
        from torch._inductor.output_code import CompiledFxGraph

        with compile_context(CompileContext(None)):
            graph0, cache0 = self._bundled_graph(self._running("run0"), "code0")
            graph1 = CompiledFxGraph.__new__(CompiledFxGraph)
            graph1.fx_kwargs = {}
            graph1.compiled_fn_runner = None
            graph1.current_callable = self._running("run1")
            graph1._set_compile_context_for_autotune_cache()

        self.assertEqual(graph1(["result1"]), ["result1"])
        self.assertEqual(graph0(["result0"]), ["result0"])
        self.assertEqual(cache0.runs(), [["code0_load", "run0"]])

    @config.patch({"bundled_autotune_remote_cache": True})
    def test_autotune_cache_bundler_overlapping_first_calls(self):
        from torch._guards import compile_context, CompileContext

        graph0_started = threading.Event()
        graph1_started = threading.Event()
        graph1_done = threading.Event()
        graph1_saw_graph0_start = []

        def body0(inputs):
            self._put_autotune_entry("run0_before")
            graph0_started.set()
            self.assertTrue(graph1_done.wait(10))
            self._put_autotune_entry("run0_after")
            return inputs

        def body1(inputs):
            self._put_autotune_entry("run1")
            graph1_started.set()
            graph1_saw_graph0_start.append(graph0_started.wait(10))
            return inputs

        with compile_context(CompileContext(None)):
            graph0, cache0 = self._bundled_graph(body0, "code0")
            graph1, cache1 = self._bundled_graph(body1, "code1")

        def run_graph1():
            graph1(["result1"])
            graph1_done.set()

        thread = threading.Thread(target=run_graph1)
        thread.start()
        self.assertTrue(graph1_started.wait(10))
        self.assertEqual(graph0(["result0"]), ["result0"])
        thread.join(10)
        self.assertFalse(thread.is_alive())

        self.assertEqual(graph1_saw_graph0_start, [True])
        self.assertEqual(cache0.runs(), [["code0_load", "run0_after", "run0_before"]])
        self.assertEqual(cache1.runs(), [["code1_load", "run1"]])

    @config.patch({"bundled_autotune_remote_cache": True})
    def test_autotune_cache_bundler_nested_compile_keeps_own_bundle(self):
        from torch._guards import compile_context, CompileContext

        nested = []

        def body0(inputs):
            with compile_context(CompileContext(None)):
                nested.append(self._bundled_graph(self._running("nested"), "nested"))
            self._put_autotune_entry("run0")
            return inputs

        with compile_context(CompileContext(None)):
            graph0, cache0 = self._bundled_graph(body0, "code0")

        self.assertEqual(graph0(["result0"]), ["result0"])
        ((nested_graph, nested_cache),) = nested
        self.assertEqual(nested_graph(["nested"]), ["nested"])

        self.assertEqual(cache0.runs(), [["code0_load", "run0"]])
        self.assertEqual(nested_cache.runs(), [["nested", "nested_load"]])

    @config.patch({"bundled_autotune_remote_cache": True})
    def test_autotune_cache_bundler_same_context_nested_compile(self):
        from torch._guards import compile_context, CompileContext

        nested = []

        def body0(inputs):
            self._put_autotune_entry("run0_before")
            nested.append(self._bundled_graph(self._running("nested"), "nested"))
            self._put_autotune_entry("run0_after")
            return inputs

        with compile_context(CompileContext(None)):
            graph0, cache0 = self._bundled_graph(body0, "code0")

        self.assertEqual(graph0(["result0"]), ["result0"])
        ((nested_graph, nested_cache),) = nested
        self.assertEqual(nested_graph(["nested"]), ["nested"])

        self.assertEqual(cache0.runs(), [["code0_load", "run0_after", "run0_before"]])
        self.assertEqual(nested_cache.runs(), [["nested", "nested_load"]])

    @config.patch(
        {
            "fx_graph_cache": True,
            "fx_graph_remote_cache": False,
            "autotune_local_cache": True,
            "autotune_remote_cache": False,
            "bundled_autotune_remote_cache": True,
        }
    )
    @functorch_config.patch({"enable_autograd_cache": True})
    def test_bundled_autotune_cache_fx_graph_cache_hit_with_backward(self):
        from torch._inductor.runtime.autotune_cache import _AutotuneCacheBundlerImpl

        def fn(x):
            return (x.sin() * 2).sum()

        x = torch.randn(8, requires_grad=True)
        cache = self._BundledCache()
        with (
            fresh_cache(),
            mock.patch(
                "torch._inductor.runtime.autotune_cache.create_cache",
                return_value=cache,
            ),
            mock.patch.object(
                _AutotuneCacheBundlerImpl, "_get_backend_hash", return_value="backend"
            ),
        ):
            for _ in range(2):
                self.reset()
                x.grad = None
                torch.compile(fn)(x).backward()

        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 1)
        self.assertEqual(len(set(cache.gets)), 2)
        self.assertEqual(x.grad, 2 * x.detach().cos())

    @requires_gpu_and_triton
    @unittest.skipIf(
        not HAS_XPU_AND_TRITON and not PLATFORM_SUPPORTS_INDUCTOR_GPU_CODEGEN,
        "Requires SM80+",
    )
    @skipIfWindowsXPU(msg="https://github.com/intel/torch-xpu-ops/issues/6167")
    @config.patch({"use_static_triton_launcher": True})
    @config.patch({"fx_graph_cache": True})
    @config.patch({"fx_graph_remote_cache": False})
    @config.patch({"autotune_local_cache": False})
    @config.patch({"autotune_remote_cache": True})
    @config.patch({"bundled_autotune_remote_cache": False})
    @config.patch({"max_autotune": True})
    @config.patch(
        {"compile_threads": 1}
    )  # Worker processes do not register PatchCaches() properly
    def test_autotune_cache_warm_start(self):
        class Model(torch.nn.Module):
            def forward(self, x, y, a, b):
                return x + y, a + b

        def f(x, y, a, b):
            return Model()(x, y, a, b)

        device = torch.device(GPU_TYPE)
        x = torch.randn(100, 100, device=device)
        y = torch.randn(100, 100, device=device)
        a = torch.randn(1000, 100, device=device)
        b = torch.randn(1000, 100, device=device)
        f_compiled = torch.compile(f, fullgraph=True)

        with PatchCaches():
            a1 = f_compiled(x, y, a, b)

            self.assertEqual(global_stats.autotune_remote, Stats(2, 0, 2))
            self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 1)
            self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 0)

            # Don't reset FxGraphCache, see that it loads again
            torch._dynamo.reset()
            a2 = f_compiled(x, y, a, b)
            self.assertEqual(a1, a2)
            self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 1)
            self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 1)

        self.assertEqual(global_stats.autotune_remote, Stats(2, 2, 2))

        # Check that the cache entries seem reasonable
        for k in global_stats.autotune_remote.cache:
            self.assertRegex(k, r"[0-9a-z]{52}")
        for k in global_stats.triton.cache:
            self.assertRegex(k, r"triton:[0-9a-f]{64}::[0-9a-f]{64}:c[0-9]+")

    @requires_gpu_and_triton
    @unittest.skipIf(
        not HAS_XPU_AND_TRITON and not PLATFORM_SUPPORTS_INDUCTOR_GPU_CODEGEN,
        "Requires SM80+",
    )
    @config.patch({"fx_graph_cache": False})
    @config.patch({"fx_graph_remote_cache": False})
    @config.patch({"autotune_local_cache": False})
    @config.patch({"autotune_remote_cache": True})
    @config.patch({"bundled_autotune_remote_cache": False})
    @config.patch({"max_autotune": True})
    @config.patch(
        {"compile_threads": 1}
    )  # Worker processes do not register PatchCaches() properly
    def test_autotune_cache(self):
        class Model(torch.nn.Module):
            def forward(self, x, y, a, b):
                return x + y, a + b

        def f(x, y, a, b):
            return Model()(x, y, a, b)

        x = torch.randn(100, 100).to(GPU_TYPE)
        y = torch.randn(100, 100).to(GPU_TYPE)
        a = torch.randn(1000, 100).to(GPU_TYPE)
        b = torch.randn(1000, 100).to(GPU_TYPE)
        f_compiled = torch.compile(f, fullgraph=True)

        with PatchCaches():
            f_compiled(x, y, a, b)

            self.assertEqual(global_stats.autotune_remote, Stats(2, 0, 2))

            self.reset()
            f_compiled(x, y, a, b)

        self.assertEqual(global_stats.autotune_remote, Stats(2, 2, 2))

        # Check that the cache entries seem reasonable
        for k in global_stats.autotune_remote.cache:
            self.assertRegex(k, r"[0-9a-z]{52}")
        for k in global_stats.triton.cache:
            self.assertRegex(k, r"triton:[0-9a-f]{64}::[0-9a-f]{64}:c[0-9]+")

    @requires_gpu_and_triton
    @unittest.skipIf(
        not HAS_XPU_AND_TRITON and not PLATFORM_SUPPORTS_INDUCTOR_GPU_CODEGEN,
        "Requires SM80+",
    )
    @config.patch({"fx_graph_cache": False})
    @config.patch({"fx_graph_remote_cache": False})
    @config.patch({"autotune_local_cache": True})
    @config.patch({"autotune_remote_cache": False})
    @config.patch({"bundled_autotune_remote_cache": True})
    @config.patch({"compile_threads": 1})
    @config.patch({"max_autotune": True})
    def test_bundled_autotune_remote_cache(self):
        class Model(torch.nn.Module):
            def forward(self, a, b, c, d, e, f):
                return a + b, c + d, e + f

        def f(a, b, c, d, e, f):
            return Model()(a, b, c, d, e, f)

        f_compiled = torch.compile(f, fullgraph=True)

        a = torch.randn(101, 100).to(GPU_TYPE)
        b = torch.randn(101, 100).to(GPU_TYPE)
        c = torch.randn(102, 100).to(GPU_TYPE)
        d = torch.randn(102, 100).to(GPU_TYPE)
        e = torch.randn(103, 100).to(GPU_TYPE)
        f = torch.randn(103, 100).to(GPU_TYPE)

        with PatchCaches():
            f_compiled(a, b, c, d, e, f)

            self.assertEqual(global_stats.autotune_local, Stats(3, 0, 3))
            self.assertEqual(global_stats.bundled_autotune, Stats(1, 0, 1))

            self.reset()
            f_compiled(a, b, c, d, e, f)

            self.assertEqual(global_stats.autotune_local, Stats(6, 3, 3))
            self.assertEqual(global_stats.bundled_autotune, Stats(1, 1, 1))

            with torch.compiler.config.patch({"cache_key_tag": "test"}):
                global_stats.reset()
                self.reset()
                f_compiled(a, b, c, d, e, f)

                self.assertEqual(global_stats.autotune_local, Stats(3, 0, 3))
                self.assertEqual(global_stats.bundled_autotune, Stats(1, 0, 1))

                self.reset()
                f_compiled(a, b, c, d, e, f)

                self.assertEqual(global_stats.autotune_local, Stats(6, 3, 3))
                self.assertEqual(global_stats.bundled_autotune, Stats(1, 1, 1))

        # Check that the cache entries seem reasonable
        for k in global_stats.autotune_local.cache:
            self.assertRegex(
                normalize_path_separator(k), r"tmp[^/]*/([^/]{2})/[^/]{64}\.best_config"
            )
        for k in global_stats.bundled_autotune.cache:
            self.assertRegex(k, r"pt2:bundled-autotune-v1::[0-9a-z]{64}:c[0-9]+")
        for k in global_stats.triton.cache:
            self.assertRegex(k, r"triton:[0-9a-f]{64}::[0-9a-f]{64}:c[0-9]+")

    @requires_triton()
    @requires_gpu_and_triton
    @unittest.skipIf(
        not HAS_XPU_AND_TRITON and not PLATFORM_SUPPORTS_INDUCTOR_GPU_CODEGEN,
        "Requires SM80+",
    )
    @config.patch({"fx_graph_cache": False})
    @config.patch({"fx_graph_remote_cache": False})
    @config.patch({"bundled_autotune_remote_cache": False})
    @config.patch({"max_autotune": True})
    @config.patch(
        {"compile_threads": 1}
    )  # Worker processes do not register PatchCaches() properly
    @parametrize("remote_cache", (True, False))
    def test_modified_autotune_cache(self, remote_cache):
        """
        If a developer changes the way the autotune cache is handled,
        there's a chance it'll break the cache. This happened with
        #150122. This test ensures that if torch code changes, then
        old cache entries will be invalidated.
        """

        def mock_torch_key(value: str) -> bytes:
            return value.encode("utf-8")

        def get_autotune_stats():
            if remote_cache:
                return global_stats.autotune_remote
            return global_stats.autotune_local

        def fn(x, y):
            return (x + y).relu()

        x = torch.randn(100, 100).to(GPU_TYPE)
        y = torch.randn(100, 100).to(GPU_TYPE)

        with config.patch(
            {
                "autotune_local_cache": not remote_cache,
                "autotune_remote_cache": remote_cache,
            }
        ):
            with PatchCaches():
                with mock.patch(
                    "torch._inductor.codecache.torch_key",
                    functools.partial(mock_torch_key, "torchkey1"),
                ):
                    f_compiled = torch.compile(fn, fullgraph=True)
                    res1 = f_compiled(x, y)

                self.assertEqual(get_autotune_stats(), Stats(1, 0, 1))

                torch._dynamo.reset()
                PyCodeCache.cache_clear()

                with mock.patch(
                    "torch._inductor.codecache.torch_key",
                    functools.partial(mock_torch_key, "torchkey2"),
                ):
                    f_compiled = torch.compile(fn, fullgraph=True)
                    res2 = f_compiled(x, y)

                self.assertEqual(get_autotune_stats(), Stats(2, 0, 2))

                self.assertEqual(res1, res2)


class TestRemoteAOTAutogradCache(TestCase):
    @requires_gpu()
    @unittest.skipIf(
        not HAS_XPU_AND_TRITON and not PLATFORM_SUPPORTS_INDUCTOR_GPU_CODEGEN,
        "Requires SM80+",
    )
    @config.patch({"fx_graph_cache": False})
    @config.patch({"fx_graph_remote_cache": True})
    @torch._functorch.config.patch({"enable_autograd_cache": False})
    @torch._functorch.config.patch({"enable_remote_autograd_cache": True})
    def test_autograd_remote_cache(self):
        def f(a, b):
            return a + b

        f_compiled = torch.compile(f)
        a = torch.randn(101, 100, device=GPU_TYPE, requires_grad=False)
        b = torch.randn(101, 100, device=GPU_TYPE, requires_grad=False)
        with PatchCaches():
            f_compiled(a, b)

            self.assertEqual(global_stats.aot_autograd, Stats(1, 0, 1))
            self.assertEqual(global_stats.fx_graph, Stats(1, 0, 1))

            torch._dynamo.reset()

            f_compiled(a, b)
            self.assertEqual(global_stats.aot_autograd, Stats(1, 1, 1))
            self.assertEqual(global_stats.fx_graph, Stats(1, 1, 1))

            torch._dynamo.reset()

            with torch.compiler.config.patch({"cache_key_tag": "test"}):
                f_compiled(a, b)
            self.assertEqual(global_stats.aot_autograd, Stats(2, 1, 2))
            self.assertEqual(global_stats.fx_graph, Stats(2, 1, 2))

        # Check that the cache entries seem reasonable
        for k in global_stats.aot_autograd.cache:
            self.assertRegex(k, r"pt2:autograd-experimental::[0-9a-z]{52}:c[0-9]+")

        for k in global_stats.fx_graph.cache:
            self.assertRegex(k, r"pt2:fx-graph-v1::[0-9a-z]{52}:c[0-9]+")

    @requires_gpu_and_triton
    @unittest.skipIf(
        not HAS_XPU_AND_TRITON and not PLATFORM_SUPPORTS_INDUCTOR_GPU_CODEGEN,
        "Requires SM80+",
    )
    @config.patch({"fx_graph_cache": False})
    @config.patch({"fx_graph_remote_cache": True})
    @torch._functorch.config.patch({"enable_autograd_cache": False})
    @torch._functorch.config.patch({"enable_remote_autograd_cache": True})
    def test_autograd_remote_lazy_backward(self):
        """
        Lazily compile the backward, and lazily save to cache
        """

        def fn(a, b):
            return a.cos() + b

        with PatchCaches():
            a = torch.randn(25, requires_grad=True)
            b = torch.randn(25, requires_grad=True)
            a2 = a.detach().clone().requires_grad_(True)
            b2 = b.detach().clone().requires_grad_(True)
            compiled_fn = torch.compile(fn, backend="inductor")
            self.assertEqual(fn(a, b), compiled_fn(a2, b2))
            self.assertEqual(global_stats.aot_autograd, Stats(0, 0, 1))

            # Clear dynamo and run again. Should be a cache miss still, because backward hasn't run
            torch._dynamo.reset()
            self.assertEqual(fn(a, b), compiled_fn(a2, b2))
            self.assertEqual(global_stats.aot_autograd, Stats(0, 0, 2))

            # Now let's run the backward
            fn(a, b).sum().backward()
            compiled_fn(a2, b2).sum().backward()
            self.assertEqual(a.grad, a2.grad)
            self.assertEqual(b.grad, b2.grad)
            self.assertEqual(global_stats.aot_autograd, Stats(1, 0, 2))

            # Clear dynamo and rerun everything, now there should be a cache hit
            torch._dynamo.reset()
            a = torch.randn(25, requires_grad=True)
            b = torch.randn(25, requires_grad=True)
            a2 = a.detach().clone().requires_grad_(True)
            b2 = b.detach().clone().requires_grad_(True)
            self.assertEqual(fn(a, b), compiled_fn(a2, b2))
            self.assertEqual(global_stats.aot_autograd, Stats(1, 1, 2))

            fn(a, b).sum().backward()
            compiled_fn(a2, b2).sum().backward()
            self.assertEqual(a.grad, a2.grad)
            self.assertEqual(b.grad, b2.grad)


class TestUtils(TestCase):
    @config.patch({"fx_graph_remote_cache": False})
    def test_fresh_cache(self):
        def fn(x, y):
            return x + y

        a = torch.rand(10)
        b = torch.rand(10)

        with fresh_cache():
            self.assertEqual(len(PyCodeCache.modules), 0)
            res1 = torch.compile(fn)(a, b)
            cache_dir1 = cache_dir()

        torch._dynamo.reset()
        with fresh_cache():
            self.assertEqual(len(PyCodeCache.modules), 0)
            res2 = torch.compile(fn)(a, b)
            cache_dir2 = cache_dir()

        self.assertEqual(res1, res2)
        self.assertNotEqual(cache_dir1, cache_dir2)

    def test_skip_in_setup_exits_fresh_cache(self):
        # A fresh_cache() leaked by a skip in setUp exits whenever the garbage
        # collector finalizes it, which can deadlock on locks clear_caches() takes.
        class SkipsInSetUp(TestCase):
            def setUp(self):
                super().setUp()
                self.skipTest("skip after entering fresh_cache()")

            def test_nothing(self):
                pass

        prior = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
        result = unittest.TestResult()
        SkipsInSetUp("test_nothing").run(result)
        self.assertEqual(len(result.skipped), 1)
        self.assertEqual(os.environ.get("TORCHINDUCTOR_CACHE_DIR"), prior)

    # This combination of settings exposed a bug where we cleared the
    # PyCodeCache disk artifacts while they were still needed:
    @requires_gpu_and_triton
    @config.patch(
        {
            "coordinate_descent_tuning": True,
            "force_disable_caches": True,
        }
    )
    def test_force_disable_coordinate_descent(self):
        def fn():
            inp = torch.randn(32, 50, 768, device=GPU_TYPE)
            weight = torch.randn(768, 768, device=GPU_TYPE)
            layer = torch.nn.LayerNorm(768, device=GPU_TYPE)
            return layer(inp @ weight)

        torch.compile(fn)()


class TestCppCodeCacheKey(TestCase):
    CODE = 'extern "C" int f() { return 0; }'

    def setUp(self):
        super().setUp()
        from torch.compiler import _runtime_cache

        # Frozen C++ kernels another test installed would make every kernel compute
        # its relocatable key.
        patcher = mock.patch.dict(_runtime_cache._frozen_cpp_kernels, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _key(self) -> str:
        CppCodeCache.load_async(self.CODE)
        (key,) = CppCodeCache.cache
        return key

    def _frozen_key(self) -> str:
        """The key a capture records the kernel under; call inside capture_scope()."""
        from torch.compiler import _runtime_cache

        CppCodeCache.load_async(self.CODE)
        (key,) = _runtime_cache._capture.cpp_kernels
        return key

    @contextmanager
    def _torch_root(self, root: str):
        # Moves every root the build command's -I and -L flags are derived from.
        from torch._inductor import cpp_builder
        from torch.utils import cpp_extension

        torch_path = os.path.join(root, "torch")
        with (
            mock.patch.object(cpp_extension, "_TORCH_PATH", torch_path),
            mock.patch.object(
                cpp_extension, "TORCH_LIB_PATH", os.path.join(torch_path, "lib")
            ),
            mock.patch.object(cpp_builder, "_TORCH_PATH", torch_path),
        ):
            yield

    def test_frozen_key_ignores_install_path(self):
        from torch.compiler._runtime_cache import capture_scope

        keys, paths = [], []
        for root in ("/install/a", "/install/b"):
            with fresh_cache(), self._torch_root(root), capture_scope():
                keys.append(self._frozen_key())
                (key,) = CppCodeCache.cache
                binary = CppCodeCache._binary_paths[key]
                paths.append(os.path.relpath(binary, cache_dir()))
        self.assertEqual(keys[0], keys[1])
        # Each install still builds and stores its own binary, so another build
        # sharing the cache dir never loads it.
        self.assertNotEqual(paths[0], paths[1])

    def test_key_keeps_install_path(self):
        from torch.compiler._runtime_cache import capture_scope

        for scope in (nullcontext, capture_scope):
            keys = []
            for root in ("/install/a", "/install/b"):
                with fresh_cache(), self._torch_root(root), scope():
                    keys.append(self._key())
            self.assertNotEqual(keys[0], keys[1])

    def test_key_tracks_link_flags_of_a_split_build(self):
        # With optimized code, cpp.extra_ldflags reach only the separate link.
        from torch.compiler import _runtime_cache

        for scope in (nullcontext, _runtime_cache.capture_scope):
            keys = set()
            for flags in ([], ["-Wl,--defsym,a=1"], ["-Wl,--defsym,a=2"]):
                with (
                    fresh_cache(),
                    scope(),
                    config.patch({"cpp.extra_ldflags": flags}),
                ):
                    CppCodeCache.load_async(
                        self.CODE,
                        optimized_code="// optimized\n",
                        needs_vec_isa=False,
                        kernel_needs_vec_isa=False,
                    )
                    if scope is nullcontext:
                        (key,) = CppCodeCache.cache
                    else:
                        (key,) = _runtime_cache._capture.cpp_kernels
                    keys.add(key)
            self.assertEqual(len(keys), 3)

    def test_frozen_key_tracks_torch_build(self):
        from torch.compiler._runtime_cache import capture_scope

        with fresh_cache(), capture_scope():
            key = self._frozen_key()
        with (
            fresh_cache(),
            capture_scope(),
            mock.patch(
                "torch._inductor.codecache.torch_key", return_value=b"other build"
            ),
        ):
            self.assertNotEqual(self._frozen_key(), key)

    def test_relocation_replaces_whole_path_components(self):
        from torch._inductor.cpp_builder import normalize_path_separator
        from torch.utils import cpp_extension

        torch_dir = normalize_path_separator(cpp_extension._TORCH_PATH)
        parent = os.path.dirname(torch_dir)
        cache = normalize_path_separator(cache_dir())
        cmd = _relocatable_command_line(
            f"cc -I{torch_dir}/include -I{torch_dir}-ext/inc -I/x{torch_dir}/include "
            f"-L'{torch_dir}/lib' -I{parent}/other_pkg/include "
            f'/I "{torch_dir}/msvc" /LIBPATH:"{torch_dir}/lib" '
            f"-I{cache}/include {cache}/halide/libStandaloneHalideRuntime.so"
        )
        self.assertIn("-I<torch>/include", cmd)
        self.assertIn("-L<torch>/lib", cmd)
        self.assertIn("/I <torch>/msvc", cmd)
        self.assertIn("/LIBPATH:<torch>/lib", cmd)
        self.assertIn(f"-I{torch_dir}-ext/inc", cmd)
        self.assertIn(f"-I/x{torch_dir}/include", cmd)
        # A package installed next to torch (an SDK wheel, say) keeps its path.
        self.assertIn(f"-I{parent}/other_pkg/include", cmd)
        # A library in the cache dir that the kernel links against is named by
        # absolute path in the binary.
        self.assertIn(f"-I{cache}/include", cmd)
        self.assertIn(f" {cache}/halide/libStandaloneHalideRuntime.so", cmd)

    def test_relocation_ignores_whether_the_torch_path_needs_quoting(self):
        import shlex

        from torch._inductor import cpp_builder
        from torch.utils import cpp_extension

        cmds = []
        # The builder quotes the first root's paths and not the second's.
        for root in ("/srv/job~1/torch", "/srv/job_2/torch"):
            with (
                mock.patch.object(cpp_builder, "_TORCH_PATH", root),
                mock.patch.object(cpp_extension, "_TORCH_PATH", root),
            ):
                include = shlex.quote(f"{root}/include")
                lib = shlex.quote(f"{root}/lib")
                cmds.append(_relocatable_command_line(f"cc -I{include} -L{lib}"))
        self.assertEqual(cmds[0], cmds[1])

    def test_relocation_replaces_both_torch_trees(self):
        from torch._inductor import cpp_builder
        from torch.utils import cpp_extension

        # cpp_extension's tree follows torch_parent, so it can sit inside
        # cpp_builder's or next to it.
        for layout in ("{root}/torch/shared", "{root}/site/torch"):
            cmds = []
            for root in ("/install/a", "/install/b"):
                builder, extension = f"{root}/torch", layout.format(root=root)
                with (
                    mock.patch.object(cpp_builder, "_TORCH_PATH", builder),
                    mock.patch.object(cpp_extension, "_TORCH_PATH", extension),
                ):
                    cmds.append(
                        _relocatable_command_line(
                            f"cc -I{builder}/include -I{extension}/include "
                            f"-L{extension}/lib"
                        )
                    )
                self.assertNotIn(root, cmds[-1])
            self.assertEqual(cmds[0], cmds[1])

    def test_a_load_a_capture_opens_during_is_recorded(self):
        from torch.compiler import _runtime_cache

        def capture_opens():
            # Asked as the uncached load starts, before the kernel is built.
            scope.enter_context(_runtime_cache.capture_scope())
            return False

        with (
            fresh_cache(),
            mock.patch.object(_runtime_cache, "has_frozen_cpp_kernels", capture_opens),
            ExitStack() as scope,
        ):
            CppCodeCache.load_async(self.CODE)
            self.assertTrue(_runtime_cache.capturing())
            recorded = len(_runtime_cache._capture.cpp_kernels)
        self.assertEqual(recorded, 1)

    def test_relocatable_key_only_for_a_capture_or_replay(self):
        from torch._inductor import codecache
        from torch.compiler import _runtime_cache

        def relocations():
            return mock.patch.object(
                codecache,
                "_relocatable_command_line",
                wraps=codecache._relocatable_command_line,
            )

        with fresh_cache(), relocations() as relocate:
            CppCodeCache.load_async(self.CODE)
            relocate.assert_not_called()
            # A capture records memoized loads too, computing the key once.
            with _runtime_cache.capture_scope():
                CppCodeCache.load_async(self.CODE)
                CppCodeCache.load_async(self.CODE)
                self.assertEqual(len(_runtime_cache._capture.cpp_kernels), 1)
            relocate.assert_called_once()
        # A replay looks up a kernel this process has not loaded yet.
        with (
            fresh_cache(),
            relocations() as relocate,
            mock.patch.dict(_runtime_cache._frozen_cpp_kernels, {"other": b""}),
        ):
            CppCodeCache.load_async(self.CODE)
            CppCodeCache.load_async(self.CODE)
            relocate.assert_called_once()

    @unittest.skipIf(
        sys.platform == "win32", "creating symlinks needs extra privileges on Windows"
    )
    def test_frozen_kernel_replays_after_relocation(self):
        from torch._inductor.cpp_builder import CppBuilder
        from torch.compiler import _runtime_cache
        from torch.compiler._runtime_cache import _freeze_cpp_kernels, capture_scope
        from torch.utils import cpp_extension

        class TorchCppCodeCache(CppCodeCache):
            cache = {}
            cpp_compile_command_flags = {"include_pytorch": True}

        # A kernel that includes no torch header, and one that links libtorch_cpu.
        torch_code = """
            #include <ATen/Parallel.h>
            extern "C" int f() { return at::get_num_threads() < 1; }
        """
        for cache, code in ((CppCodeCache, self.CODE), (TorchCppCodeCache, torch_code)):
            with self.subTest(cache=cache.__name__):
                # The capture and the replay hosts install the same torch at
                # different roots, and the capture host's is gone by the replay.
                capture_root, replay_root = tempfile.mkdtemp(), tempfile.mkdtemp()
                self.addCleanup(shutil.rmtree, capture_root, ignore_errors=True)
                self.addCleanup(shutil.rmtree, replay_root)
                for root in (capture_root, replay_root):
                    os.symlink(cpp_extension._TORCH_PATH, os.path.join(root, "torch"))
                cache.cache.clear()
                with fresh_cache(), self._torch_root(capture_root), capture_scope():
                    cache.load_async(code)()
                    payload = _freeze_cpp_kernels(
                        {
                            key: path
                            for key, (path, _) in (
                                _runtime_cache._capture.cpp_kernels.items()
                            )
                        }
                    )
                shutil.rmtree(capture_root)
                cache.cache.clear()
                # The replay host's Inductor cache is elsewhere too.
                with (
                    fresh_cache(),
                    self._torch_root(replay_root),
                    mock.patch.dict(
                        _runtime_cache._frozen_cpp_kernels, pickle.loads(payload)
                    ),
                    mock.patch.object(
                        CppBuilder, "build", side_effect=AssertionError("rebuilt")
                    ),
                ):
                    self.assertEqual(cache.load_async(code)().f(), 0)


class TestVecISACheckBuild(TestCase):
    # Regression tests for the VecISA.check_build dlopen probe behavior:
    # the parent must (1) bound the child with a timeout and return
    # False if it expires, and (2) make libtorch findable in the
    # child's loader path so the child can dlopen the probe .so
    # without importing torch.
    #
    # These target the small helpers (_probe_load, _build_probe_env)
    # directly so they don't depend on CppBuilder / CppTorchOptions
    # succeeding on the host, which would otherwise make the tests
    # platform-specific (the production path is fine; only the
    # CppTorchOptions construction is brittle to host compiler probes
    # when handed an off-arch VecISA like VecAVX2 on aarch64/macOS-arm64).

    def test_probe_load_returns_false_on_timeout(self):
        from torch._inductor import cpu_vec_isa

        calls: list[Any] = []

        def fake_run(*args, **kwargs):
            calls.append(kwargs.get("timeout"))
            raise subprocess.TimeoutExpired(cmd=args[0], timeout=kwargs.get("timeout"))

        fake_subprocess = types.SimpleNamespace(
            run=fake_run,
            TimeoutExpired=subprocess.TimeoutExpired,
            CalledProcessError=subprocess.CalledProcessError,
            DEVNULL=subprocess.DEVNULL,
        )

        instance = cpu_vec_isa.VecAVX2()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with mock.patch.object(cpu_vec_isa, "subprocess", fake_subprocess):
                result = instance._probe_load("/nonexistent/probe.so")

        self.assertFalse(result)
        self.assertEqual(calls, [60])
        self.assertTrue(
            any("hung after 60s" in str(w.message) for w in caught),
            msg=lambda msg: f"{msg}\nexpected timeout warning, got: {[str(w.message) for w in caught]}",
        )

    def test_probe_load_returns_false_on_called_process_error(self):
        from torch._inductor import cpu_vec_isa

        def fake_run(*args, **kwargs):
            raise subprocess.CalledProcessError(returncode=1, cmd=args[0])

        fake_subprocess = types.SimpleNamespace(
            run=fake_run,
            TimeoutExpired=subprocess.TimeoutExpired,
            CalledProcessError=subprocess.CalledProcessError,
            DEVNULL=subprocess.DEVNULL,
        )

        instance = cpu_vec_isa.VecAVX2()
        with mock.patch.object(cpu_vec_isa, "subprocess", fake_subprocess):
            result = instance._probe_load("/nonexistent/probe.so")

        self.assertFalse(result)

    def test_build_probe_env_prepends_torch_lib_dir_to_loader_path(self):
        from torch._inductor import cpu_vec_isa

        env = cpu_vec_isa.VecISA._build_probe_env()

        torch_lib = os.path.join(get_file_path("torch"), "lib")
        value = env.get("LD_LIBRARY_PATH", "")
        self.assertEqual(
            value.split(os.pathsep)[0],
            torch_lib,
            msg=lambda msg: f"{msg}\nLD_LIBRARY_PATH should be prepended with {torch_lib!r}, got {value!r}",
        )

    @unittest.skipUnless(sys.platform == "linux", "Linux loader semantics")
    def test_avx_py_load_falls_back_to_import_torch(self):
        # Wheels whose native deps only resolve once `import torch` has run
        # (e.g. ROCm wheels with DT_NEEDED refs on sonames that exist only as
        # already-loaded renamed bundles, see #189194) fail the cold dlopen,
        # so the probe child must retry after importing torch. Simulate that:
        # a probe .so that DT_NEEDEDs libc10.so with no rpath and no
        # LD_LIBRARY_PATH fails to load cold, and resolves only once
        # `import torch` maps libc10 into the child process.
        from torch._inductor import cpu_vec_isa

        compiler = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
        if compiler is None:
            raise unittest.SkipTest("no C compiler available")
        torch_lib = os.path.join(get_file_path("torch"), "lib")
        if not os.path.isfile(os.path.join(torch_lib, "libc10.so")):
            raise unittest.SkipTest("libc10.so not found in torch lib dir")

        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "probe.c")
            with open(src, "w") as f:
                f.write("void __vec_isa_probe_dummy(void) {}\n")
            lib_path = os.path.join(tmp, "libvec_isa_probe_needs_c10.so")
            # --no-as-needed: the probe references no c10 symbol, so without it
            # the linker would drop the DT_NEEDED entry this test relies on
            cmd = [
                compiler,
                "-shared",
                "-fPIC",
                src,
                "-o",
                lib_path,
                "-Wl,--no-as-needed",
                f"-L{torch_lib}",
                "-lc10",
            ]
            subprocess.run(cmd, check=True)

            # Keep external runtime libraries (for example, SYCL/MKL/XCCL
            # libraries required by XPU wheels) visible to the child. Only
            # remove torch's own library directory so the cold load still
            # fails for the intended reason: libc10.so is not findable until
            # ``import torch`` has run.
            env = os.environ.copy()
            torch_lib = os.path.realpath(torch_lib)
            loader_paths = env.get("LD_LIBRARY_PATH", "").split(os.pathsep)
            loader_paths = [
                path
                for path in loader_paths
                if path and os.path.realpath(path) != torch_lib
            ]
            if loader_paths:
                env["LD_LIBRARY_PATH"] = os.pathsep.join(loader_paths)
            else:
                env.pop("LD_LIBRARY_PATH", None)
            cold_load = f'from ctypes import cdll; cdll.LoadLibrary("{lib_path}")'
            cold = subprocess.run(
                [sys.executable, "-c", cold_load], env=env, stderr=subprocess.DEVNULL
            )
            if cold.returncode == 0:
                raise unittest.SkipTest("loader resolves libc10.so without torch")

            script = cpu_vec_isa.VecISA._avx_py_load.replace("__lib_path__", lib_path)
            probe = subprocess.run(
                [sys.executable, "-c", script], env=env, stderr=subprocess.PIPE
            )
            self.assertEqual(probe.returncode, 0, msg=probe.stderr.decode())


class TestCompilationEventLogging(TestCase):
    def reset(self):
        DynamoCache.clear()
        PrecompileContext.clear()
        PyCodeCache.cache_clear(purge=True)
        torch._dynamo.reset()
        clear_caches()

    @torch._dynamo.config.patch({"log_compilation_metrics": True})
    def get_events(self):
        """
        Helper to compile the same function twice and return the two compilation events
        passed to log_compilation_event() (the first event should correspond to a cache
        miss and the second to a cachd hit).
        """

        def fn(x, y):
            return (x * y,)

        a = torch.rand(5, 5)
        b = torch.rand(5, 5)

        compiled_fn = torch.compile(fn)
        with PatchCaches():
            with mock.patch("torch._dynamo.utils.log_compilation_event") as log_event:
                self.assertEqual(fn(a, b), compiled_fn(a, b))
                self.assertTrue(len(log_event.call_args_list) == 1)
                event1 = log_event.call_args_list[0][0][0]

            self.reset()

            with mock.patch("torch._dynamo.utils.log_compilation_event") as log_event:
                self.assertEqual(fn(a, b), compiled_fn(a, b))
                self.assertTrue(len(log_event.call_args_list) == 1)
                event2 = log_event.call_args_list[0][0][0]

        return event1, event2

    def check(
        self,
        event,
        inductor_fx_remote_cache_hit_count=0,
        inductor_fx_remote_cache_miss_count=0,
        inductor_fx_local_cache_hit_count=0,
        inductor_fx_local_cache_miss_count=0,
        aotautograd_remote_cache_hit_count=0,
        aotautograd_remote_cache_miss_count=0,
        aotautograd_local_cache_hit_count=0,
        aotautograd_local_cache_miss_count=0,
    ):
        """
        Helper to check all cache hit/miss counts of a compilation event.
        """
        self.assertEqual(
            event.inductor_fx_remote_cache_hit_count, inductor_fx_remote_cache_hit_count
        )
        self.assertEqual(
            event.inductor_fx_remote_cache_miss_count,
            inductor_fx_remote_cache_miss_count,
        )
        self.assertEqual(
            event.inductor_fx_local_cache_hit_count, inductor_fx_local_cache_hit_count
        )
        self.assertEqual(
            event.inductor_fx_local_cache_miss_count, inductor_fx_local_cache_miss_count
        )
        self.assertEqual(
            event.aotautograd_remote_cache_hit_count, aotautograd_remote_cache_hit_count
        )
        self.assertEqual(
            event.aotautograd_remote_cache_miss_count,
            aotautograd_remote_cache_miss_count,
        )
        self.assertEqual(
            event.aotautograd_local_cache_hit_count, aotautograd_local_cache_hit_count
        )
        self.assertEqual(
            event.aotautograd_local_cache_miss_count, aotautograd_local_cache_miss_count
        )

    @torch._inductor.config.patch({"fx_graph_cache": True})
    @torch._inductor.config.patch({"fx_graph_remote_cache": False})
    @torch._functorch.config.patch({"enable_autograd_cache": False})
    @torch._functorch.config.patch({"enable_remote_autograd_cache": False})
    def test_log_event_inductor_local(self):
        """
        Only the local FXGraph cache is enabled.
        """
        event1, event2 = self.get_events()
        self.check(event1, inductor_fx_local_cache_miss_count=1)
        self.check(event2, inductor_fx_local_cache_hit_count=1)

    @torch._inductor.config.patch({"fx_graph_cache": False})
    @torch._inductor.config.patch({"fx_graph_remote_cache": True})
    @torch._functorch.config.patch({"enable_autograd_cache": False})
    @torch._functorch.config.patch({"enable_remote_autograd_cache": False})
    def test_log_event_inductor_remote(self):
        """
        Only the remote FXGraph cache is enabled.
        """
        event1, event2 = self.get_events()
        self.check(event1, inductor_fx_remote_cache_miss_count=1)
        self.check(event2, inductor_fx_remote_cache_hit_count=1)

    @torch._inductor.config.patch({"fx_graph_cache": True})
    @torch._inductor.config.patch({"fx_graph_remote_cache": True})
    @torch._functorch.config.patch({"enable_autograd_cache": False})
    @torch._functorch.config.patch({"enable_remote_autograd_cache": False})
    def test_log_event_inductor_both(self):
        """
        Both the local and remote FXGraph caches are enabled.
        """
        event1, event2 = self.get_events()
        self.check(
            event1,
            inductor_fx_local_cache_miss_count=1,
            inductor_fx_remote_cache_miss_count=1,
        )
        self.check(event2, inductor_fx_local_cache_hit_count=1)

    @torch._inductor.config.patch({"fx_graph_cache": True})
    @torch._inductor.config.patch({"fx_graph_remote_cache": False})
    @torch._functorch.config.patch({"enable_autograd_cache": True})
    @torch._functorch.config.patch({"enable_remote_autograd_cache": False})
    def test_log_event_autograd_local(self):
        """
        Enable the local autograd cache (which requires the FXGraph cache).
        """
        event1, event2 = self.get_events()
        self.check(
            event1,
            aotautograd_local_cache_miss_count=1,
            # AOTAutograd cache leverages the FXGraph cache.
            inductor_fx_local_cache_miss_count=1,
        )
        self.check(
            event2,
            aotautograd_local_cache_hit_count=1,
            # AOTAutograd cache leverages the FXGraph cache.
            inductor_fx_local_cache_hit_count=1,
        )

    @torch._inductor.config.patch({"fx_graph_cache": False})
    @torch._inductor.config.patch({"fx_graph_remote_cache": True})
    @torch._functorch.config.patch({"enable_autograd_cache": False})
    @torch._functorch.config.patch({"enable_remote_autograd_cache": True})
    def test_log_event_autograd_remote(self):
        """
        Enable the remote autograd cache (which requires the remote FXGraph cache).
        """
        event1, event2 = self.get_events()
        self.check(
            event1,
            aotautograd_remote_cache_miss_count=1,
            # AOTAutograd cache leverages the FXGraph cache.
            inductor_fx_remote_cache_miss_count=1,
        )
        self.check(
            event2,
            aotautograd_remote_cache_hit_count=1,
            # AOTAutograd cache leverages the FXGraph cache.
            inductor_fx_remote_cache_hit_count=1,
            # AOTAutograd cache always leverages the local FXGraph cache. That's
            # arguably a bug because the local wouldn't be populated if disabled.
            inductor_fx_local_cache_miss_count=1,
        )

    @torch._inductor.config.patch({"fx_graph_cache": True})
    @torch._inductor.config.patch({"fx_graph_remote_cache": True})
    @torch._functorch.config.patch({"enable_autograd_cache": True})
    @torch._functorch.config.patch({"enable_remote_autograd_cache": True})
    def test_log_event_all_caches(self):
        """
        Enable all caches.
        """
        event1, event2 = self.get_events()
        self.check(
            event1,
            aotautograd_local_cache_miss_count=1,
            aotautograd_remote_cache_miss_count=1,
            inductor_fx_local_cache_miss_count=1,
            inductor_fx_remote_cache_miss_count=1,
        )
        self.check(
            event2,
            aotautograd_local_cache_hit_count=1,
            inductor_fx_local_cache_hit_count=1,
        )


@instantiate_parametrized_tests
class TestAutotuneCacheExtraOptions(TestCase):
    """
    Unit tests for extra_options preservation in _load_cached_autotuning().

    The extra_options field allows third-party backends to store custom tuned
    options alongside the standard Triton config. These tests verify that
    extra_options is correctly preserved when saving and loading from cache.
    """

    @requires_triton()
    @parametrize("other_options", [None, {"tile": (8, 16)}])
    def test_cache_hit_returns_original_extra_options_winner(self, other_options):
        from triton import Config

        from torch._inductor.runtime.autotune_cache import AutotuneCache
        from torch._inductor.runtime.triton_heuristics import hash_configs

        configs = []
        for options in (other_options, {"tile": (2, 4)}):
            cfg = Config({"XBLOCK": 128}, num_warps=4, num_stages=1, num_ctas=2)
            cfg.extra_options = options
            configs.append(cfg)
        inductor_meta = {
            "autotune_local_cache": True,
            "autotune_remote_cache": False,
            "is_fbcode": False,
        }
        with tempfile.TemporaryDirectory() as directory:
            cache = AutotuneCache.create(
                inductor_meta,
                os.path.join(directory, "kernel.py"),
                hash_configs(configs),
            )
            self.assertIsNotNone(cache)
            cache.save(configs[1], time_taken_ns=1000)
            result = cache.read_best(inductor_meta, configs)

        self.assertIs(result, configs[1])
        self.assertEqual(result.num_ctas, 2)
        self.assertEqual(result.extra_options, {"tile": [2, 4]})

    @requires_triton()
    def test_cache_hit_restores_tuned_extra_options(self):
        from triton import Config

        from torch._inductor.runtime.autotune_cache import AutotuneCache
        from torch._inductor.runtime.triton_heuristics import hash_configs

        initial = Config({"XBLOCK": 128}, num_warps=4, num_stages=1, num_ctas=2)
        initial.extra_options = {"option": 2}
        configs_hash = hash_configs([initial])
        inductor_meta = {
            "autotune_local_cache": True,
            "autotune_remote_cache": False,
            "is_fbcode": False,
        }
        with tempfile.TemporaryDirectory() as directory:
            filename = os.path.join(directory, "kernel.py")
            cache = AutotuneCache.create(inductor_meta, filename, configs_hash)
            self.assertIsNotNone(cache)
            initial.extra_options = {"option": 4}
            cache.save(initial, time_taken_ns=1000)

            candidate = Config({"XBLOCK": 128}, num_warps=4, num_stages=1, num_ctas=2)
            candidate.extra_options = {"option": 2}
            cache = AutotuneCache.create(
                inductor_meta, filename, hash_configs([candidate])
            )
            self.assertIsNotNone(cache)
            result = cache.read_best(inductor_meta, [candidate])

        self.assertIs(result, candidate)
        self.assertEqual(result.extra_options, {"option": 4})
        self.assertEqual(result.num_ctas, 2)

    @requires_triton()
    @parametrize(
        "options, winner_options",
        [
            ([{"option": 2}, {"option": 3}], {"option": 4}),
            ([None, None], {"option": 4}),
            ([None, None], None),
            ([{"option": 4}, {"option": 4}], {"option": 4}),
        ],
    )
    def test_conflicting_or_ambiguous_extra_options_reconstruct(
        self, options, winner_options
    ):
        from triton import Config

        from torch._inductor.runtime.autotune_cache import AutotuneCache
        from torch._inductor.runtime.triton_heuristics import hash_configs

        configs = []
        for extra_options in options:
            cfg = Config({"XBLOCK": 128}, num_warps=4, num_stages=1)
            cfg.extra_options = extra_options
            configs.append(cfg)
        winner = Config({"XBLOCK": 128}, num_warps=4, num_stages=1)
        winner.extra_options = winner_options
        inductor_meta = {
            "autotune_local_cache": True,
            "autotune_remote_cache": False,
            "is_fbcode": False,
        }
        with tempfile.TemporaryDirectory() as directory:
            cache = AutotuneCache.create(
                inductor_meta,
                os.path.join(directory, "kernel.py"),
                hash_configs(configs),
            )
            self.assertIsNotNone(cache)
            cache.save(winner, time_taken_ns=1000)
            result = cache.read_best(inductor_meta, configs)

        self.assertIsNotNone(result)
        self.assertEqual(result.kwargs, winner.kwargs)
        self.assertEqual(result.num_warps, winner.num_warps)
        self.assertEqual(result.num_stages, winner.num_stages)
        self.assertEqual(result.extra_options, winner_options)
        for cfg in configs:
            self.assertIsNot(result, cfg)
        self.assertEqual([cfg.extra_options for cfg in configs], options)

    @requires_triton()
    def test_load_cached_autotuning_preserves_extra_options_with_coordesc(self):
        """
        Test that extra_options is preserved when loading a config that was
        found via coordinate descent tuning.
        """
        from torch._inductor.runtime.autotune_cache import _load_cached_autotuning

        # Simulate a cached config with extra_options and found_by_coordesc=True
        best_config = {
            "BLOCK_M": 64,
            "BLOCK_N": 64,
            "num_warps": 4,
            "num_stages": 2,
            "configs_hash": "test_hash",
            "found_by_coordesc": True,
            "extra_options": {"custom_option": "value", "another_option": 42},
        }

        # Empty configs list since coordesc path creates a new config
        configs = []
        inductor_meta = {"coordinate_descent_tuning": True}

        result = _load_cached_autotuning(
            best_config.copy(), "test_hash", configs, inductor_meta
        )

        self.assertIsNotNone(result)
        self.assertEqual(
            result.extra_options, {"custom_option": "value", "another_option": 42}
        )
        self.assertTrue(result.found_by_coordesc)

    @requires_triton()
    def test_load_cached_autotuning_preserves_extra_options_with_matched_config(self):
        """
        Test that extra_options is preserved when loading by matching an
        existing config from the configs list.
        """
        from triton import Config

        from torch._inductor.runtime.autotune_cache import _load_cached_autotuning

        # Create a config that matches what's in the cache
        original_config = Config(
            {"BLOCK_M": 64, "BLOCK_N": 64},
            num_warps=4,
            num_stages=2,
        )
        configs = [original_config]

        # Simulate a cached config with extra_options
        best_config = {
            "BLOCK_M": 64,
            "BLOCK_N": 64,
            "num_warps": 4,
            "num_stages": 2,
            "configs_hash": "test_hash",
            "extra_options": {"backend_specific": "option"},
        }

        inductor_meta = {"coordinate_descent_tuning": False}

        result = _load_cached_autotuning(
            best_config.copy(), "test_hash", configs, inductor_meta
        )

        self.assertIsNotNone(result)
        self.assertEqual(result.extra_options, {"backend_specific": "option"})
        # The returned config should be the matched one
        self.assertIs(result, original_config)

    @requires_triton()
    def test_load_cached_autotuning_handles_none_extra_options(self):
        """
        Test that _load_cached_autotuning handles missing extra_options gracefully
        (returns None for the attribute).
        """
        from triton import Config

        from torch._inductor.runtime.autotune_cache import _load_cached_autotuning

        # Create a config that matches what's in the cache
        original_config = Config(
            {"BLOCK_M": 64, "BLOCK_N": 64},
            num_warps=4,
            num_stages=2,
        )
        configs = [original_config]

        # Simulate a cached config WITHOUT extra_options
        best_config = {
            "BLOCK_M": 64,
            "BLOCK_N": 64,
            "num_warps": 4,
            "num_stages": 2,
            "configs_hash": "test_hash",
        }

        inductor_meta = {"coordinate_descent_tuning": False}

        result = _load_cached_autotuning(
            best_config.copy(), "test_hash", configs, inductor_meta
        )

        self.assertIsNotNone(result)
        # extra_options should be None when not in cache
        self.assertIsNone(result.extra_options)

    @requires_triton()
    def test_autotune_cache_save_includes_extra_options(self):
        """
        Test that AutotuneCache.save() includes extra_options in the saved data.
        """
        from unittest.mock import MagicMock

        from triton import Config

        from torch._inductor.runtime.autotune_cache import AutotuneCache

        # Create a config with extra_options
        config_with_extra = Config(
            {"BLOCK_M": 64, "BLOCK_N": 64},
            num_warps=4,
            num_stages=2,
        )
        config_with_extra.extra_options = {"custom_key": "custom_value"}

        # Create an AutotuneCache instance with mocked caches
        cache = AutotuneCache.__new__(AutotuneCache)
        cache.configs_hash = "test_hash"

        # Mock the local cache to capture what's being saved
        mock_local_backend = MagicMock()
        cache.local_cache = (mock_local_backend, "test_key")
        cache.remote_cache = None

        with mock.patch("torch._inductor.runtime.autotune_cache.AutotuneCacheBundler"):
            cache.save(config_with_extra, time_taken_ns=1000000)

        # Verify extra_options was included in the saved data
        mock_local_backend.put.assert_called_once()
        saved_data = mock_local_backend.put.call_args[0][1]
        self.assertIn("extra_options", saved_data)
        self.assertEqual(saved_data["extra_options"], {"custom_key": "custom_value"})

    @requires_triton()
    def test_autotune_cache_save_omits_extra_options_when_none(self):
        """
        Test that AutotuneCache.save() does not include extra_options when it's None.
        """
        from unittest.mock import MagicMock

        from triton import Config

        from torch._inductor.runtime.autotune_cache import AutotuneCache

        # Create a config without extra_options
        config_without_extra = Config(
            {"BLOCK_M": 64, "BLOCK_N": 64},
            num_warps=4,
            num_stages=2,
        )

        # Create an AutotuneCache instance with mocked caches
        cache = AutotuneCache.__new__(AutotuneCache)
        cache.configs_hash = "test_hash"

        # Mock the local cache to capture what's being saved
        mock_local_backend = MagicMock()
        cache.local_cache = (mock_local_backend, "test_key")
        cache.remote_cache = None

        with mock.patch("torch._inductor.runtime.autotune_cache.AutotuneCacheBundler"):
            cache.save(config_without_extra, time_taken_ns=1000000)

        # Verify extra_options was NOT included in the saved data
        mock_local_backend.put.assert_called_once()
        saved_data = mock_local_backend.put.call_args[0][1]
        self.assertNotIn("extra_options", saved_data)


@instantiate_parametrized_tests
class TestAutotuneCacheClusterShape(TestCase):
    @staticmethod
    def _configs():
        from triton import Config

        # Set as an attribute, so the code that only reads ctas_per_cga runs with
        # any Triton; rebuilding a Config with it needs a Triton that has it. A
        # list, as users write it, which triton.Config keeps as given.
        plain = Config({"XBLOCK": 128}, num_warps=4, num_stages=1)
        clustered = Config({"XBLOCK": 128}, num_warps=4, num_stages=1)
        clustered.ctas_per_cga = [2, 1, 1]
        return [plain, clustered]

    @staticmethod
    def _cache(configs, directory, coordinate_descent_tuning=False):
        from torch._inductor.runtime.autotune_cache import AutotuneCache
        from torch._inductor.runtime.triton_heuristics import hash_configs

        inductor_meta = {
            "autotune_local_cache": True,
            "autotune_remote_cache": False,
            "is_fbcode": False,
            "coordinate_descent_tuning": coordinate_descent_tuning,
        }
        filename = os.path.join(directory, "kernel.py")
        cache = AutotuneCache.create(inductor_meta, filename, hash_configs(configs))
        return cache, inductor_meta

    @requires_triton()
    @parametrize("winner", [0, 1])
    def test_cache_hit_matches_ctas_per_cga(self, winner):
        configs = self._configs()
        with tempfile.TemporaryDirectory() as directory:
            cache, inductor_meta = self._cache(configs, directory)
            self.assertIsNotNone(cache)
            cache.save(configs[winner], time_taken_ns=1000)
            result = cache.read_best(inductor_meta, configs)
        self.assertIs(result, configs[winner])

    @requires_triton()
    def test_cache_saves_ctas_per_cga_only_when_set(self):
        from torch._inductor.runtime.autotune_cache import AutotuneCache

        saved = []
        for cfg in self._configs():
            cache = AutotuneCache.__new__(AutotuneCache)
            cache.configs_hash = "test_hash"
            backend = mock.MagicMock()
            cache.local_cache = (backend, "test_key")
            cache.remote_cache = None
            with mock.patch(
                "torch._inductor.runtime.autotune_cache.AutotuneCacheBundler"
            ):
                cache.save(cfg, time_taken_ns=1000)
            saved.append(backend.put.call_args[0][1])
        self.assertNotIn("ctas_per_cga", saved[0])
        self.assertEqual(saved[1]["ctas_per_cga"], [2, 1, 1])

    @requires_triton()
    def test_coordesc_cache_hit_keeps_ctas_per_cga(self):
        from torch._inductor.runtime.triton_compat import _triton_config_has

        if not _triton_config_has("ctas_per_cga"):
            raise unittest.SkipTest("triton.Config has no ctas_per_cga")
        configs = self._configs()
        with tempfile.TemporaryDirectory() as directory:
            cache, inductor_meta = self._cache(configs, directory, True)
            self.assertIsNotNone(cache)
            cache.save(configs[1], time_taken_ns=1000, found_by_coordesc=True)
            result = cache.read_best(inductor_meta, configs)
        self.assertIsInstance(result.ctas_per_cga, tuple)
        self.assertEqual(result.ctas_per_cga, (2, 1, 1))

    @requires_triton()
    def test_configs_differing_in_ctas_per_cga_or_maxnreg_stay_distinct(self):
        from triton import Config

        from torch._inductor.runtime.triton_heuristics import (
            hash_configs,
            unique_configs,
        )

        plain, clustered = self._configs()
        capped = Config({"XBLOCK": 128}, num_warps=4, num_stages=1)
        capped.maxnreg = 64
        configs = [plain, clustered, capped]
        self.assertEqual(unique_configs(configs), configs)
        self.assertEqual(len({hash_configs([cfg]) for cfg in configs}), 3)


if __name__ == "__main__":
    run_tests()
