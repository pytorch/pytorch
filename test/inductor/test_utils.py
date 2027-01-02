# Owner(s): ["module: inductor"]

import builtins
import itertools
import math
import operator
import os
import sys
import tempfile
import types
import unittest
from collections import defaultdict
from collections.abc import Callable, Iterator
from pathlib import Path
from unittest import mock

from sympy import Float, I, Integer, Max, Min, nan, Rational, Symbol, sympify

import torch
from torch._dynamo import device_interface as di
from torch._dynamo.device_interface import DeviceInterface
from torch._dynamo.exc import TritonUnavailableError
from torch._dynamo.source import ConstantSource
from torch._dynamo.testing import AotEagerAndRecordGraphs
from torch._dynamo.utils import detect_fake_mode
from torch._inductor import (
    comms,
    config as inductor_config,
    fx_utils,
    graph as inductor_graph,
    ir,
    utils as inductor_utils,
)
from torch._inductor.analysis.device_info import (
    _device_mapping,
    DeviceInfo,
    register_device_info,
)
from torch._inductor.compile_fx import _get_subgraph_names
from torch._inductor.dependencies import StarDep
from torch._inductor.fx_utils import (
    _is_fake_tensor_same,
    count_flops_fx,
    countable_fx,
    FakeTensorUpdater,
    get_fake,
    get_mutated_storages,
    get_node_storage,
    get_storage,
)
from torch._inductor.scheduler import BaseSchedulerNode, GroupedSchedulerNode
from torch._inductor.utils import (
    _get_device_dram_gbps,
    _get_device_info_key,
    _get_device_tflops,
    _gpu_types,
    _infer_scale_swizzle_impl,
    device_need_guard,
    ensure_nv_universal_gemm_available,
    get_device_dram_gbps,
    get_device_tflops,
    get_gpu_dram_gbps,
    get_gpu_type,
    is_gpu,
    load_template,
    python_subprocess_env,
    sympy_str,
    sympy_subs,
)
from torch._inductor.virtualized import V
from torch.fx.experimental import _config as fx_config
from torch.fx.experimental.proxy_tensor import make_fx
from torch.fx.experimental.symbolic_shapes import DimDynamic, ShapeEnv
from torch.fx.passes.fake_tensor_prop import FakeTensorProp
from torch.nn.functional import ScalingType, SwizzleType
from torch.ops import aten
from torch.testing._internal.common_device_type import (
    dtypes,
    instantiate_device_type_tests,
)
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
    recover_orig_fp32_precision,
    run_tests,
    subtest,
    TestCase,
    xfailIfNoAcceleratorTriton,
)
from torch.testing._internal.inductor_utils import GPU_TYPE
from torch.utils import _triton as triton_utils
from torch.utils._ordered_set import OrderedSet
from torch.utils._pytree import tree_leaves
from torch.utils._sympy.functions import Identity


class _TestDeviceInterface(DeviceInterface):
    class Worker(DeviceInterface.Worker):
        properties: dict[torch.device, object] = {}
        error: Exception | None = None

        @classmethod
        def get_device_properties(cls, device=None):
            if cls.error is not None:
                raise cls.error
            return cls.properties[device]


class _TestDeviceInfoTestCase(TestCase):
    def setUp(self):
        super().setUp()
        self.device = torch.device("privateuseone:0")
        _TestDeviceInterface.Worker.properties = {}
        _TestDeviceInterface.Worker.error = None

        device_interfaces_patcher = mock.patch.dict(di.device_interfaces)
        device_interfaces_patcher.start()
        self.addCleanup(device_interfaces_patcher.stop)
        di.register_interface_for_device("privateuseone", _TestDeviceInterface)

        device_mapping_patcher = mock.patch.dict(_device_mapping)
        device_mapping_patcher.start()
        self.addCleanup(device_mapping_patcher.stop)


class TestDeviceDramBandwidth(_TestDeviceInfoTestCase):
    def setUp(self):
        super().setUp()

        _get_device_dram_gbps.cache_clear()
        get_gpu_dram_gbps.cache_clear()
        self.addCleanup(_get_device_dram_gbps.cache_clear)
        self.addCleanup(get_gpu_dram_gbps.cache_clear)

    def test_get_device_info_key_uses_mapping_arch_then_name(self):
        for properties, expected in (
            ({"name": "test_device", "arch": "test_arch"}, "test_arch"),
            ({"name": None, "arch": "test_arch"}, "test_arch"),
            ({"name": "test_device", "arch": None}, "test_device"),
        ):
            with self.subTest(properties=properties):
                _TestDeviceInterface.Worker.properties = {self.device: properties}
                self.assertEqual(_get_device_info_key(self.device), expected)

    def test_get_device_dram_gbps_uses_registered_device_info(self):
        _TestDeviceInterface.Worker.properties = {self.device: {"arch": "test_arch"}}
        register_device_info(
            "test_arch", DeviceInfo(tops={}, dram_bw_gbs=123.0, dram_gb=1.0)
        )
        self.assertEqual(get_device_dram_gbps(self.device), 123.0)

    def test_get_device_dram_gbps_none_tracks_current_accelerator(self):
        other_device = torch.device("privateuseone:1")
        _TestDeviceInterface.Worker.properties = {
            self.device: {"arch": "test_arch_0"},
            other_device: {"arch": "test_arch_1"},
        }
        register_device_info(
            "test_arch_0", DeviceInfo(tops={}, dram_bw_gbs=100.0, dram_gb=1.0)
        )
        register_device_info(
            "test_arch_1", DeviceInfo(tops={}, dram_bw_gbs=101.0, dram_gb=1.0)
        )
        with mock.patch(
            "torch._inductor.utils._current_accelerator_device",
            side_effect=[self.device, other_device],
        ):
            self.assertEqual(get_device_dram_gbps(), 100.0)
            self.assertEqual(get_device_dram_gbps(), 101.0)

    def test_get_device_dram_gbps_missing_name_skips_datasheet(self):
        _TestDeviceInterface.Worker.properties = {self.device: {}}
        with (
            mock.patch(
                "torch._inductor.utils.datasheet_dram_bw_gbs"
            ) as datasheet_dram_bw_gbs,
            self.assertLogs("torch._inductor.utils", level="WARNING"),
        ):
            bandwidth = get_device_dram_gbps(self.device)

        self.assertIsNone(bandwidth)
        datasheet_dram_bw_gbs.assert_not_called()

    def test_get_device_dram_gbps_property_query_not_implemented_returns_none(self):
        _TestDeviceInterface.Worker.error = NotImplementedError("unavailable")
        with (
            mock.patch(
                "torch._inductor.utils.datasheet_dram_bw_gbs"
            ) as datasheet_dram_bw_gbs,
            self.assertLogs("torch._inductor.utils", level="WARNING"),
        ):
            bandwidth = get_device_dram_gbps(self.device)

        self.assertIsNone(bandwidth)
        datasheet_dram_bw_gbs.assert_not_called()

    def test_get_device_dram_gbps_warns_for_unknown_device(self):
        _TestDeviceInterface.Worker.properties = {
            self.device: {"arch": "unknown_test_arch"}
        }
        with self.assertLogs("torch._inductor.utils", level="WARNING") as logs:
            bandwidth = get_device_dram_gbps(self.device)

        self.assertIsNone(bandwidth)
        self.assertIn("reported key: unknown_test_arch", logs.output[0])
        self.assertIn("returning None", logs.output[0])

    @unittest.skipIf(
        not triton_utils.has_triton_package(),
        "requires Triton",
    )
    def test_get_device_dram_gbps_triton_fallback_uses_device_index(self):
        with mock.patch(
            "torch._inductor.utils._get_device_info_key",
            return_value=None,
        ):
            for device_name, expected_index in (
                ("cuda", None),
                ("cuda:0", 0),
                ("cuda:1", 1),
                ("xpu", None),
                ("xpu:0", 0),
                ("xpu:1", 1),
            ):
                with (
                    self.subTest(device=device_name),
                    mock.patch(
                        "triton.testing.get_dram_gbps", return_value=321.0
                    ) as fallback,
                ):
                    self.assertEqual(
                        get_device_dram_gbps(torch.device(device_name)),
                        321.0,
                    )
                    fallback.assert_called_once_with(expected_index)

    def test_get_gpu_dram_gbps_is_cached(self):
        with mock.patch(
            "torch._inductor.utils.datasheet_dram_bw_gbs",
            return_value=123.0,
        ) as datasheet_dram_bw_gbs:
            self.assertEqual(get_gpu_dram_gbps(), 123.0)
            self.assertEqual(get_gpu_dram_gbps(), 123.0)

        datasheet_dram_bw_gbs.assert_called_once_with()

    @unittest.skipIf(
        not triton_utils.has_triton_package(),
        "requires Triton",
    )
    def test_get_gpu_dram_gbps_preserves_triton_fallback(self):
        """Use Triton's active-device bandwidth query when no datasheet value exists."""
        with (
            mock.patch(
                "torch._inductor.utils.datasheet_dram_bw_gbs",
                return_value=None,
            ),
            mock.patch("triton.testing.get_dram_gbps", return_value=321.0) as fallback,
        ):
            self.assertEqual(get_gpu_dram_gbps(), 321.0)

        fallback.assert_called_once_with()


@instantiate_parametrized_tests
class TestFlopsFx(TestCase):
    @parametrize("hint", [1, 2])
    @fx_config.patch(backed_size_oblivious=True)
    def test_flops_fx_does_not_specialize_dynamic_shapes(self, hint):
        shape_env = ShapeEnv(specialize_zero_one=False)
        fake_mode = torch._subclasses.FakeTensorMode(shape_env=shape_env)
        symbol = shape_env.create_symbol(
            hint,
            source=ConstantSource("batch"),
            dynamic_dim=DimDynamic.DYNAMIC,
            do_not_specialize_zero_one=True,
        )
        batch = shape_env.create_symintnode(symbol, hint=hint)
        graph = torch.fx.Graph()
        bias, mat1, mat2 = (
            graph.placeholder(name) for name in ("bias", "mat1", "mat2")
        )
        with fake_mode, shape_env.suppress_guards():
            bias.meta["val"] = torch.empty(3)
            mat1.meta["val"] = torch.empty(batch, 4)
            mat2.meta["val"] = torch.empty(4, 3)
        node = graph.call_function(aten.addmm.default, args=(bias, mat1, mat2))
        guards = list(shape_env.guards)
        ranges = dict(shape_env.var_to_range)
        replacements = dict(shape_env.replacements)

        flops = count_flops_fx(node)

        self.assertIsInstance(flops, torch.SymInt)
        self.assertEqual(flops.node.expr, 24 * symbol)
        self.assertEqual(shape_env.guards, guards)
        self.assertEqual(shape_env.var_to_range, ranges)
        self.assertEqual(shape_env.replacements, replacements)


@instantiate_parametrized_tests
class TestCUDAGraphUtils(TestCase):
    def test_initial_mempool_allocation_uses_backend_device(self):
        from torch._inductor import cudagraph_trees, graph_tree_backend as backend

        prime_gb = 1 / 1024
        graph_interface = mock.Mock()
        graph_interface.capture.return_value = mock.MagicMock()
        with (
            inductor_config.patch(
                "triton.cudagraph_initial_mempool_allocation_gb", prime_gb
            ),
            mock.patch.object(
                backend, "get_graph_interface", return_value=graph_interface
            ),
            mock.patch.object(backend, "get_device_type", return_value="xpu"),
            mock.patch.object(
                torch.accelerator, "device_index", return_value=mock.MagicMock()
            ),
            mock.patch.object(torch.accelerator, "synchronize"),
            mock.patch.object(torch.accelerator, "current_stream"),
            mock.patch.object(torch._C, "_set_cached_tensors_enabled"),
            mock.patch.object(torch, "empty") as empty,
        ):
            cudagraph_trees.CUDAGraphTreeManager(2)

        empty.assert_called_once_with(
            1 << 20, dtype=torch.uint8, device=torch.device("xpu", 2)
        )

    @parametrize("strict", (False, True))
    def test_graph_partition_runtime_cudagraph_fallback(self, strict):
        from torch._dynamo.utils import counters
        from torch._inductor.output_code import (
            cudagraph_partition_post_compile as partition_post_compile,
        )
        from torch._inductor.utils import BoxedBool

        compiled_graph = mock.Mock()
        compiled_graph.cudagraph_info.cudagraph_fail_reasons = []
        compiled_graph.fx_kwargs = {"is_backward": False}
        original_callable = compiled_graph.current_callable
        cudagraphs = BoxedBool(True)
        counters.clear()

        with (
            inductor_config.patch(
                {
                    "graph_partition": True,
                    "triton.cudagraph_or_error": strict,
                }
            ),
            mock.patch(
                "torch._inductor.output_code._get_runtime_cudagraph_fail_reason",
                return_value="no Graph Trees backend registered",
            ),
        ):
            if strict:
                with self.assertRaisesRegex(
                    RuntimeError, "no Graph Trees backend registered"
                ):
                    partition_post_compile([], compiled_graph, cudagraphs, {}, None)
            else:
                partition_post_compile([], compiled_graph, cudagraphs, {}, None)

        self.assertFalse(cudagraphs.value)
        self.assertIs(compiled_graph.current_callable, original_callable)
        self.assertEqual(counters["inductor"]["cudagraph_skips"], 1)

    def test_accelerator_mismatch_fallback(self):
        from torch._inductor.cudagraph_utils import (
            check_current_accelerator_for_cudagraphs,
        )

        with mock.patch.object(
            torch.accelerator,
            "current_accelerator",
            return_value=torch.device("xpu"),
        ):
            reason = check_current_accelerator_for_cudagraphs("cuda")

        self.assertIsNotNone(reason)
        self.assertIn("does not match graph device", reason)

    def test_missing_rng_fallback(self):
        from torch._inductor.cudagraph_utils import check_rng_state_for_cudagraphs

        device_module = mock.Mock(spec=["get_rng_state"])
        with mock.patch.object(torch, "get_device_module", return_value=device_module):
            reason = check_rng_state_for_cudagraphs("privateuseone")

        self.assertIsNotNone(reason)
        self.assertIn("missing set_rng_state", reason)

    def test_multiple_accelerators_runtime_fallback(self):
        from torch._inductor.output_code import _get_runtime_cudagraph_fail_reason

        compiled_graph = mock.Mock(device_types={"cuda", "xpu"})
        reason = _get_runtime_cudagraph_fail_reason(compiled_graph)

        self.assertIsNotNone(reason)
        self.assertIn("expected one accelerator device", reason)

    def test_non_tree_mps_runtime_cudagraph_fallback(self):
        from torch._inductor.output_code import (
            _get_runtime_cudagraph_fail_reason,
            cudagraph_post_compile,
        )
        from torch._inductor.utils import BoxedBool

        compiled_graph = mock.Mock(device_types={"mps"})
        compiled_graph.cudagraph_info.cudagraph_fail_reasons = []
        compiled_graph.fx_kwargs = {"is_inference": True, "is_backward": False}
        compiled_graph.disabled_cudagraphs_reason = None
        original_callable = compiled_graph.current_callable
        cudagraphs = BoxedBool(True)

        with inductor_config.patch(
            {"triton.cudagraph_trees": False, "cudagraph_policy": None}
        ):
            reason = _get_runtime_cudagraph_fail_reason(compiled_graph)
            cudagraph_post_compile([], compiled_graph, cudagraphs, {}, None)

        self.assertIsNotNone(reason)
        self.assertIn("non-Tree cudagraph capture requires CUDA", reason)
        self.assertFalse(cudagraphs.value)
        self.assertIs(compiled_graph.current_callable, original_callable)


@instantiate_parametrized_tests
class TestCutlassTemplateEligibility(TestCase):
    @parametrize(
        "arch,supported",
        (
            ("75", False),
            ("80", True),
            ("89", True),
            ("90a", True),
            ("sm_100", True),
            ("103", True),
            ("120", False),
            ("invalid", False),
            (None, False),
        ),
    )
    def test_cuda_arch(self, arch, supported):
        self._check_eligibility("cuda", arch, supported)

    @parametrize(
        "arch,supported",
        (
            ("Xe12", True),
            ("Xe20", True),
            (None, False),
        ),
    )
    def test_xpu_arch(self, arch, supported):
        self._check_eligibility("xpu", arch, supported)

    def test_other_device(self):
        self._check_eligibility("cpu", None, False)

    def _check_eligibility(self, device_type, arch, supported):
        from torch._inductor.ir import FixedLayout

        layout = FixedLayout(torch.device(device_type), torch.float16, [4, 4])
        graph = mock.MagicMock()
        graph.sizevars.optimization_hint.return_value = 64
        settings = {"max_autotune": True, "max_autotune_gemm_backends": "CUTLASS"}
        with (
            inductor_config.patch(settings),
            V.set_graph_handler(graph),
            mock.patch.object(torch.version, "hip", None),
            mock.patch(
                "torch._inductor.codegen.cutlass.utils.get_cuda_arch", return_value=arch
            ) as get_cuda_arch,
            mock.patch(
                "torch._inductor.codegen.cutlass.utils.get_xpu_arch_for_sycl_tla",
                return_value=arch,
            ) as get_xpu_arch,
            mock.patch(
                "torch._inductor.codegen.cutlass.utils.try_import_cutlass",
                return_value=True,
            ) as import_cutlass,
            mock.patch.object(
                inductor_utils, "_use_template_for_gpu", return_value=True
            ) as use_template,
        ):
            result = inductor_utils.use_cutlass_template(layout, 4, 4, 4)
            self.assertEqual(result, supported)
        self.assertEqual(import_cutlass.call_count, int(supported))
        self.assertEqual(use_template.call_count, int(supported))
        self.assertEqual(get_cuda_arch.call_count, int(device_type == "cuda"))
        self.assertEqual(get_xpu_arch.call_count, int(device_type == "xpu"))


class TestUtils(TestCase):
    @unittest.skipIf(torch.version.hip is not None, "SM threshold is not used on ROCm")
    def test_is_big_gpu_min_sms_config(self):
        # https://github.com/pytorch/pytorch/issues/201471
        jetson_like = types.SimpleNamespace(multi_processor_count=20, major=8, minor=7)
        # The result is cached per (device, threshold); make sure the mocked
        # GPU neither reads a cached real result nor leaks into later tests.
        inductor_utils._is_big_gpu.cache_clear()
        self.addCleanup(inductor_utils._is_big_gpu.cache_clear)
        with mock.patch.object(
            inductor_utils.DeviceProperties, "create", return_value=jetson_like
        ):
            device = torch.device("cuda", 0)
            # Default threshold (68) excludes a 20-SM GPU.
            with inductor_config.patch(max_autotune_gemm_min_sms=None):
                self.assertFalse(inductor_utils.is_big_gpu(device))
            with inductor_config.patch(max_autotune_gemm_min_sms=16):
                self.assertTrue(inductor_utils.is_big_gpu(device))
            with inductor_config.patch(max_autotune_gemm_min_sms=21):
                self.assertFalse(inductor_utils.is_big_gpu(device))

    def test_python_subprocess_env_prioritizes_loaded_torch(self):
        torch_package_root = os.path.dirname(
            os.path.dirname(os.path.abspath(torch.__file__))
        )
        with tempfile.TemporaryDirectory() as shadow_path:
            with mock.patch.object(sys, "path", [shadow_path, *sys.path]):
                env = python_subprocess_env()
        self.assertEqual(env["PYTHONPATH"].split(os.pathsep)[0], torch_package_root)

    def test_python_subprocess_env_respects_override(self):
        with mock.patch.dict(
            os.environ, {"TORCH_CUSTOM_PYTHONPATH": "custom_python_path"}
        ):
            env = python_subprocess_env()
        self.assertEqual(env["PYTHONPATH"], "custom_python_path")

    def test_zip_schema(self):
        def foo(x: torch.Tensor) -> None:
            pass

        result = torch.library.custom_op("mylib::foo", foo, mutates_args={"x"})
        schema = result._opoverload._schema
        g = torch.tensor([11, 2])
        found = False
        for arg, val in torch._library.utils.zip_schema(schema, [], {"x": g}):
            if arg.name == "x":
                found = True

        self.assertTrue(found)

        found = False
        for arg, val in torch._library.utils.zip_schema(schema, [g], {}):
            if arg.name == "x":
                found = True
        self.assertTrue(found)

    def testSympySubs(self):
        # integer and nonnegetaive attributes are preserved.
        expr = Symbol("x")
        result = sympy_subs(expr, {expr: "y"})
        self.assertEqual(result.name, "y")
        self.assertEqual(result.is_integer, None)
        self.assertEqual(result.is_nonnegative, None)

        expr = Symbol("x", integer=True, nonnegative=False)
        result = sympy_subs(expr, {expr: "y"})
        self.assertEqual(result.name, "y")
        self.assertEqual(result.is_integer, True)
        self.assertEqual(result.is_nonnegative, False)

        # invalid replacement.
        expr = Symbol("x", integer=True)
        result = sympy_subs(expr, {Symbol("x"): Symbol("y")})
        self.assertEqual(result.name, "x")

        # valid replacement since properties match.
        expr = Symbol("x", integer=True)
        result = sympy_subs(expr, {Symbol("x", integer=True): Symbol("y")})
        self.assertEqual(result.name, "y")

        # invalid replacement.
        expr = Symbol("x", integer=None)
        result = sympy_subs(expr, {Symbol("x", integer=False): Symbol("y")})
        self.assertEqual(result.name, "x")

        # replaced can't be string
        self.assertRaises(AssertionError, sympy_subs, expr, {"x": "y"})

        # replaced can be an expression
        expr = Symbol("x")
        expr = abs(expr)
        self.assertEqual(expr.is_integer, None)
        self.assertEqual(expr.is_nonnegative, None)
        # replace abs(x) with y
        # propagate abs(x) sympy properties.
        result = sympy_subs(expr, {expr: Symbol("y")})
        self.assertEqual(result.name, "y")
        self.assertEqual(result.is_integer, None)
        self.assertEqual(result.is_nonnegative, None)

    def testSympySubsIdentityNonComparable(self):
        q0 = Symbol("q0", integer=True, nonnegative=True)
        expr = Min(2, Max(0, Identity(q0)))
        result = sympy_subs(expr, {q0: I})
        self.assertTrue(result.has(I))

    def testSympySubsIdentityNumberInMinMax(self):
        q0 = Symbol("q0", integer=True, nonnegative=True)
        self.assertEqual(sympy_subs(Max(-4, -Identity(q0)), {q0: 0}), 0)
        self.assertTrue(sympy_subs(Max(-4, -Identity(q0)), {q0: Float(0.0)}).is_zero)
        self.assertTrue(sympy_subs(Max(-4, -Identity(q0)), {q0: nan}).has(Identity))

    def testIdentityOfComparableNumberCollapses(self):
        self.assertIsInstance(Identity(sympify("-6")), Integer)
        self.assertEqual(Identity(sympify("1/7")), Rational(1, 7))
        self.assertIsInstance(Identity(Float(0.0)), Float)
        self.assertIsInstance(Identity(nan), Identity)
        self.assertIsInstance(Identity(I), Identity)

    def testIdentityComparisonNoRecursion(self):
        self.assertTrue(Identity(sympify("0"), evaluate=False) >= 0)
        self.assertFalse(Identity(sympify("-6"), evaluate=False) >= 0)
        self.assertTrue(0 >= Identity(sympify("-6"), evaluate=False))

    def testIdentityComparableNumbersInMinMax(self):
        expr = Identity(sympify("-6"), evaluate=False)
        self.assertTrue(expr.is_number)
        self.assertTrue(expr.is_comparable)
        self.assertEqual(Max(0, expr), 0)

    def testIdentityRationalComparisonNoRecursion(self):
        expr = Identity(sympify("1/7"), evaluate=False)
        self.assertTrue(expr >= 0)
        self.assertTrue(Max(0, expr).has(expr))

    def test_sympy_str(self):
        self.assertEqual(sympy_str(sympify("a+b+c")), "a + b + c")
        self.assertEqual(sympy_str(sympify("a*b+c")), "c + a * b")
        self.assertEqual(sympy_str(sympify("a+b*(c+d)")), "a + b * (c + d)")
        self.assertEqual(sympy_str(sympify("(a+b)*(c+d)")), "(a + b) * (c + d)")
        self.assertEqual(sympy_str(sympify("-a")), "-a")
        self.assertEqual(sympy_str(sympify("a-b")), "a - b")
        self.assertEqual(sympy_str(sympify("a+-b")), "a - b")

    def test_flops_fx(self):
        def create_fx_node(
            aten, op_overload: torch._ops.OpOverload, args, kwargs
        ) -> tuple[torch.fx.Node, torch.fx.Node]:
            node1 = torch.fx.Node(
                graph=torch.fx.Graph(),
                name="",
                op="call_function",
                target=aten,
                args=args,
                kwargs=kwargs,
            )
            # name: str = aten.overloads()[0]
            # if aten == torch.ops.aten.addmm:
            #     name = "default"
            # print(aten)
            # print(aten.overloads())
            # print(name)
            # op_overload: torch._ops.OpOverload = getattr(aten, name)
            node2 = torch.fx.Node(
                graph=torch.fx.Graph(),
                name="",
                op="call_function",
                target=op_overload,
                args=args,
                kwargs=kwargs,
            )
            return node1, node2

        with V.set_fake_mode(
            torch._subclasses.FakeTensorMode(allow_non_fake_inputs=True)
        ):
            trues = [
                (
                    torch.ops.aten.addmm,
                    torch.ops.aten.addmm.default,
                    (torch.Tensor(4, 4), torch.Tensor(4, 5), torch.Tensor(5, 4)),
                    {},
                ),
                (
                    torch.ops.aten.bmm,
                    torch.ops.aten.bmm.default,
                    (torch.Tensor(10, 4, 5), torch.Tensor(10, 5, 4)),
                    {},
                ),
                (
                    torch.ops.aten.mm,
                    torch.ops.aten.mm.default,
                    (torch.Tensor(2, 3), torch.Tensor(3, 2)),
                    {},
                ),
                (
                    torch.ops.aten.convolution,
                    torch.ops.aten.convolution.default,
                    (
                        torch.Tensor(2, 2, 3),
                        torch.Tensor(2, 2, 2),
                        torch.Tensor(2),
                        (1,),
                        (0,),
                        (1,),
                        True,
                        (0,),
                        1,
                    ),
                    {},
                ),
                (
                    torch.ops.aten._convolution,
                    torch.ops.aten._convolution.deprecated,
                    (
                        torch.Tensor(2, 2, 2),
                        torch.Tensor(2, 2, 2),
                        torch.Tensor(2),
                        (1,),
                        (0,),
                        (1,),
                        True,
                        (0,),
                        1,
                        False,
                        True,
                        False,
                    ),
                    {},
                ),
            ]
            # we don't support pointwise ops
            falses = [
                (
                    torch.ops.aten.add,
                    torch.ops.aten.add.Tensor,
                    (torch.Tensor(1, 2, 3), torch.Tensor(1, 2, 3)),
                    {},
                ),
                (
                    torch.ops.aten.mul,
                    torch.ops.aten.mul.Tensor,
                    (torch.Tensor(1, 2, 3), torch.Tensor(1, 2, 3)),
                    {},
                ),
            ]
            for t, t2, args, kwargs in trues:
                fx_node_1, fx_node_2 = create_fx_node(t, t2, args, kwargs)
                self.assertTrue(
                    countable_fx(fx_node_1),
                    lambda msg: f"{msg}\nExpected true {t}: {fx_node_1}",
                )
                self.assertTrue(
                    countable_fx(fx_node_2),
                    lambda msg: f"{msg}\nExpected true {t}: {fx_node_2}",
                )
                self.assertNotEqual(count_flops_fx(fx_node_1), None)
                self.assertNotEqual(count_flops_fx(fx_node_2), None)
            for f, f2, args, kwargs in falses:
                fx_node_1, fx_node_2 = create_fx_node(f, f2, args, kwargs)
                self.assertFalse(
                    countable_fx(fx_node_1),
                    lambda msg: f"{msg}\nExpected false {f}: {fx_node_1}",
                )
                self.assertFalse(
                    countable_fx(fx_node_2),
                    lambda msg: f"{msg}\nExpected false {f}: {fx_node_2}",
                )

    def test_flops_fx_higher_order_op(self):
        """count_flops_fx must use the registered formula for HOP targets
        rather than invoking the HOP. flex_attention.__call__ requires a
        Dynamo/proxy tracing context (TransformGetItemToIndex) and raises
        TypeError when invoked on bare (fake) tensors.
        """
        from torch.utils.flop_counter import flop_registry

        flex_attention = torch.ops.higher_order.flex_attention
        self.assertIn(flex_attention, flop_registry)

        q_shape = (2, 16, 1024, 64)
        k_shape = (2, 4, 1024, 64)
        v_shape = (2, 4, 1024, 64)

        with V.set_fake_mode(
            torch._subclasses.FakeTensorMode(allow_non_fake_inputs=True)
        ):
            graph = torch.fx.Graph()
            q = graph.placeholder("q")
            k = graph.placeholder("k")
            v = graph.placeholder("v")
            q.meta["val"] = torch.randn(*q_shape, device="meta", dtype=torch.bfloat16)
            k.meta["val"] = torch.randn(*k_shape, device="meta", dtype=torch.bfloat16)
            v.meta["val"] = torch.randn(*v_shape, device="meta", dtype=torch.bfloat16)
            node = graph.call_function(flex_attention, args=(q, k, v))
            node.meta["val"] = (
                torch.randn(*q_shape, device="meta", dtype=torch.bfloat16),
                torch.randn(
                    q_shape[0],
                    q_shape[1],
                    q_shape[2],
                    device="meta",
                    dtype=torch.float32,
                ),
                torch.randn(
                    q_shape[0],
                    q_shape[1],
                    q_shape[2],
                    device="meta",
                    dtype=torch.float32,
                ),
            )

            self.assertTrue(countable_fx(node))
            flops = count_flops_fx(node)
            expected = flop_registry[flex_attention](
                q.meta["val"], k.meta["val"], v.meta["val"], out_val=node.meta["val"]
            )
            self.assertEqual(flops, expected)

    @xfailIfNoAcceleratorTriton
    @unittest.skipIf(
        not torch.cuda.is_available() and not torch.xpu.is_available(),
        "skip if no device",
    )
    @dtypes(torch.float16, torch.bfloat16, torch.float32)
    def test_get_device_tflops(self, dtype):
        ret = get_device_tflops(dtype)
        self.assertTrue(type(ret) is float)


class TestGetitemOrigins(TestCase):
    def _lower(self, n):
        def f(*xs):
            return tuple(x.sin() for x in torch._foreach_add(xs, 1.0))

        gm = make_fx(f, tracing_mode="fake")(*[torch.randn(4) for _ in range(n)])
        inputs = [
            node.meta["val"] for node in gm.graph.nodes if node.op == "placeholder"
        ]
        gather_origins = mock.patch.object(
            inductor_graph, "gather_origins", wraps=inductor_utils.gather_origins
        )
        with V.set_fake_mode(detect_fake_mode(inputs)), gather_origins as gathered:
            graph = inductor_graph.GraphLowering(gm)
            with V.set_graph_handler(graph):
                graph.run(*inputs)
        return graph, sum(len(tree_leaves(c.args)) for c in gathered.call_args_list)

    def test_origins_of_items(self):
        graph, _ = self._lower(3)
        origins = [
            {node.name for node in output.origins} for output in graph.graph_outputs
        ]
        expected = [{f"sin{suffix}", "_foreach_add"} for suffix in ("", "_1", "_2")]
        self.assertEqual(origins, expected)

    def test_gathering_is_linear(self):
        self.assertLess(self._lower(32)[1], 5 * self._lower(8)[1])


class TestDeviceTflopsTritonFallback(TestCase):
    def setUp(self):
        super().setUp()
        _get_device_tflops.cache_clear()
        self.addCleanup(_get_device_tflops.cache_clear)

    @unittest.skipIf(
        not triton_utils.has_triton_package(),
        "requires Triton",
    )
    @unittest.skipIf(not torch.cuda.is_available(), "skip if no device")
    def test_get_device_tflops_triton_fallback_magnitude(self):
        # The Triton fallback feeds max_clock_rate() (MHz) into triton's tflops
        # helpers, which are dimensioned in kHz. Getting that wrong under-reports
        # peak throughput by 1000x, which a type-only assertion cannot catch, so
        # pin the magnitude too. Measured fp16 values: the worst pre-fix case is
        # ~1.06 (MI300X) and the smallest post-fix case is ~312 (A100), so 10.0
        # clears the former by ~10x and sits far below the latter.
        with mock.patch.object(inductor_utils, "datasheet_tops", return_value=None):
            ret = get_device_tflops(torch.float16)
        self.assertGreater(ret, 10.0)

    @unittest.skipIf(not torch.cuda.is_available(), "skip if no device")
    @recover_orig_fp32_precision
    def test_get_device_tflops_tracks_tf32_toggle(self):
        def fake_datasheet_tops(dtype, is_tf32, device_name):
            return 100.0 if is_tf32 else 10.0

        with (
            mock.patch.object(
                inductor_utils, "_get_device_info_key", return_value="fake_gpu"
            ),
            mock.patch.object(
                inductor_utils, "datasheet_tops", side_effect=fake_datasheet_tops
            ),
        ):
            torch.backends.cuda.matmul.fp32_precision = "ieee"
            self.assertEqual(get_device_tflops(torch.float32), 10.0)
            torch.backends.cuda.matmul.fp32_precision = "tf32"
            self.assertEqual(get_device_tflops(torch.float32), 100.0)


instantiate_device_type_tests(TestUtils, globals(), allow_xpu=True)


class TestLoadTemplate(TestCase):
    def test_load_template_uses_utf8(self):
        # load_template must decode templates as UTF-8 regardless of the ambient
        # locale. On a host whose default encoding is ascii, reading a template
        # that contains a non-ascii byte otherwise raises UnicodeDecodeError,
        # producing a host-dependent (flaky) compile failure.
        real_open = builtins.open

        def ascii_default_open(*args, **kwargs):
            # Emulate an ascii-locale host: open() with no explicit encoding
            # decodes as ascii (open's 4th positional arg is encoding).
            if kwargs.get("encoding") is None and (len(args) < 4 or args[3] is None):
                kwargs["encoding"] = "ascii"
            return real_open(*args, **kwargs)

        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "t.py.jinja").write_text("# unicode \u2014\n", encoding="utf-8")
            with mock.patch("builtins.open", ascii_default_open):
                content = load_template("t", Path(d))
        self.assertIn("\u2014", content)

    def test_load_template_invalid_utf8_names_the_file(self):
        # A template that is genuinely not valid UTF-8 (e.g. saved in a non-UTF-8
        # codepage) must raise an error that names the offending file, not an
        # opaque UnicodeDecodeError that hides which template is bad.
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "bad.py.jinja").write_bytes(b"# not utf-8: \x97\n")
            with self.assertRaises(ValueError) as cm:
                load_template("bad", Path(d))
        self.assertIn("bad.py.jinja", str(cm.exception))


class TestRuntimeEstimation(_TestDeviceInfoTestCase):
    def setUp(self):
        super().setUp()
        _get_device_tflops.cache_clear()
        self.addCleanup(_get_device_tflops.cache_clear)

    def test_roofline_estimate_uses_exported_tuple_metadata(self):
        from torch._functorch._aot_autograd.streams import get_roofline_estimate

        class MaxDimModule(torch.nn.Module):
            def forward(self, x):
                return torch.max(x, dim=0)

        exported = torch.export.export(MaxDimModule(), (torch.randn(2, 2),))
        node = next(
            node
            for node in exported.graph_module.graph.nodes
            if node.target == torch.ops.aten.max.dim
        )
        self.assertIsInstance(node.meta["val"], tuple)

        with (
            mock.patch(
                "torch._functorch._aot_autograd.streams.get_transfer_time",
                return_value=1.0,
            ) as get_transfer_time,
            mock.patch(
                "torch._functorch._aot_autograd.streams.get_compute_time",
                return_value=2.0,
            ) as get_compute_time,
        ):
            self.assertEqual(get_roofline_estimate(node), 2.0 / 1e6)

        self.assertEqual(
            get_transfer_time.call_args.kwargs["device"], torch.device("cpu")
        )
        self.assertEqual(
            get_compute_time.call_args.kwargs["device"], torch.device("cpu")
        )

    def test_get_device_tflops_uses_registered_device_info(self):
        _TestDeviceInterface.Worker.properties = {self.device: {"arch": "test_arch"}}
        register_device_info(
            "test_arch",
            DeviceInfo(
                tops={torch.bfloat16: 321.0},
                dram_bw_gbs=1.0,
                dram_gb=1.0,
            ),
        )
        self.assertEqual(
            get_device_tflops(torch.bfloat16, device=self.device),
            321.0,
        )

    @unittest.skipIf(
        not triton_utils.has_triton_package(),
        "requires Triton",
    )
    @unittest.skipIf(not torch.cuda.is_available(), "requires CUDA")
    def test_get_device_tflops_cuda_fallback_uses_device_index(self):
        device = torch.device("cuda:1")
        with (
            mock.patch(
                "torch._inductor.utils._get_device_info_key",
                return_value=None,
            ),
            mock.patch("torch.cuda.get_device_capability", return_value=(8, 0)),
            mock.patch(
                "torch._inductor.utils.inspect.signature",
                return_value=types.SimpleNamespace(parameters={"clock_rate": object()}),
            ),
            mock.patch(
                "torch._utils_internal.max_clock_rate", return_value=123.0
            ) as max_clock_rate,
            mock.patch(
                "triton.testing.get_max_tensorcore_tflops", return_value=456.0
            ) as get_max_tensorcore_tflops,
        ):
            self.assertEqual(
                get_device_tflops(torch.float16, device=device),
                456.0,
            )

        max_clock_rate.assert_called_once_with(1)
        get_max_tensorcore_tflops.assert_called_once_with(torch.float16, 123000.0, 1)

    @unittest.skipIf(
        not triton_utils.has_triton_package(),
        "requires Triton",
    )
    @unittest.skipIf(not torch.cuda.is_available(), "requires CUDA")
    def test_get_device_tflops_cuda_fallback_uses_current_device(self):
        device = torch.device("cuda")
        with (
            mock.patch(
                "torch._inductor.utils._get_device_info_key",
                return_value=None,
            ),
            mock.patch("torch.cuda.get_device_capability", return_value=(8, 0)),
            mock.patch("torch.cuda.current_device", return_value=1) as current_device,
            mock.patch(
                "torch._inductor.utils.inspect.signature",
                return_value=types.SimpleNamespace(parameters={"clock_rate": object()}),
            ),
            mock.patch(
                "torch._utils_internal.max_clock_rate", return_value=123.0
            ) as max_clock_rate,
            mock.patch(
                "triton.testing.get_max_tensorcore_tflops", return_value=456.0
            ) as get_max_tensorcore_tflops,
        ):
            self.assertEqual(
                get_device_tflops(torch.float16, device=device),
                456.0,
            )

        current_device.assert_called_once_with()
        max_clock_rate.assert_called_once_with(1)
        get_max_tensorcore_tflops.assert_called_once_with(torch.float16, 123000.0, 1)

    def test_get_device_tflops_unindexed_device_tracks_current_device(self):
        device_interface = mock.Mock()
        device_interface.Worker.current_device.side_effect = [0, 1]
        with (
            mock.patch(
                "torch._inductor.utils.get_interface_for_device",
                return_value=device_interface,
            ),
            mock.patch(
                "torch._inductor.utils._get_device_info_key",
                side_effect=["gpu 0", "gpu 1"],
            ) as get_device_info_key,
            mock.patch(
                "torch._inductor.utils.datasheet_tops",
                side_effect=[100.0, 101.0],
            ),
        ):
            device = torch.device("cuda")
            self.assertEqual(get_device_tflops(torch.float16, device), 100.0)
            self.assertEqual(get_device_tflops(torch.float16, device), 101.0)

        self.assertEqual(
            [call.args[0] for call in get_device_info_key.call_args_list],
            [
                torch.device("cuda:0"),
                torch.device("cuda:1"),
            ],
        )

    def test_get_device_tflops_none_tracks_current_accelerator(self):
        with (
            mock.patch(
                "torch._inductor.utils._current_accelerator_device",
                side_effect=[torch.device("mtia:0"), torch.device("mtia:1")],
            ),
            mock.patch(
                "torch._inductor.utils._get_device_info_key",
                side_effect=["mtia:0", "mtia:1"],
            ),
        ):
            register_device_info(
                "mtia:0",
                DeviceInfo(
                    tops={torch.bfloat16: 100.0},
                    dram_bw_gbs=1.0,
                    dram_gb=1.0,
                ),
            )
            register_device_info(
                "mtia:1",
                DeviceInfo(
                    tops={torch.bfloat16: 101.0},
                    dram_bw_gbs=1.0,
                    dram_gb=1.0,
                ),
            )
            self.assertEqual(get_device_tflops(torch.bfloat16), 100.0)
            self.assertEqual(get_device_tflops(torch.bfloat16), 101.0)

    def test_get_device_tflops_unknown_device_returns_zero(self):
        with mock.patch("torch._inductor.utils.datasheet_tops") as datasheet_tops:
            self.assertEqual(
                get_device_tflops(torch.float32, device=torch.device("meta")),
                0.0,
            )

        datasheet_tops.assert_not_called()

    def test_get_device_tflops_unavailable_cuda_returns_zero(self):
        with (
            mock.patch("torch._inductor.utils._get_device_info_key", return_value=None),
            mock.patch("torch.cuda.is_available", return_value=False),
            mock.patch("torch.cuda.get_device_capability") as get_capability,
        ):
            self.assertEqual(
                get_device_tflops(torch.float32, device=torch.device("cuda")),
                0.0,
            )

        get_capability.assert_not_called()

    def test_flops_to_ns_gpu_type_takes_precedence_over_device(self):
        from torch.utils._runtime_estimation import flops_to_ns

        with (
            mock.patch(
                "torch.utils._runtime_estimation.datasheet_tops",
                return_value=100.0,
            ) as datasheet_tops,
            mock.patch(
                "torch.utils._runtime_estimation.get_device_tflops"
            ) as get_tflops,
        ):
            result_ns = flops_to_ns(
                150_000.0,
                torch.float32,
                gpu_type="NVIDIA H100",
                device=torch.device("mtia"),
            )

        datasheet_tops.assert_called_once_with(
            torch.float32,
            is_tf32=torch.backends.cuda.matmul.fp32_precision == "tf32",
            device_name="NVIDIA H100",
        )
        get_tflops.assert_not_called()
        self.assertEqual(result_ns, 2.0)

    def test_get_transfer_time_uses_requested_device(self):
        from torch.utils._runtime_estimation import get_transfer_time

        device = torch.device("mtia")
        tensor = torch.ones(2)
        with mock.patch(
            "torch.utils._runtime_estimation.get_device_dram_gbps",
            return_value=4.0,
        ) as get_bandwidth:
            result_ns = get_transfer_time([tensor], [], device=device)

        get_bandwidth.assert_called_once_with(device)
        self.assertEqual(result_ns, 2.0)

    def test_get_transfer_time_missing_bandwidth_returns_zero(self):
        from torch.utils._runtime_estimation import get_transfer_time

        with mock.patch(
            "torch.utils._runtime_estimation.get_device_dram_gbps",
            return_value=None,
        ):
            self.assertEqual(get_transfer_time([torch.ones(2)], []), 0.0)

    def test_get_compute_time_units(self):
        """TFLOPS-to-FLOPS/s conversion must use 1e12, not 1e15."""
        from unittest.mock import patch

        from torch.utils._runtime_estimation import get_compute_time

        M, K, N = 64, 64, 64
        known_tflops = 1000.0
        a = torch.randn(M, K)
        b = torch.randn(K, N)
        out = torch.mm(a, b)

        with patch(
            "torch.utils._runtime_estimation.get_device_tflops",
            return_value=known_tflops,
        ):
            result_ns = get_compute_time(
                torch.ops.aten.mm, (a, b), {}, out, {torch.float32}
            )

        expected_flops = 2 * M * K * N
        expected_ns = expected_flops / (0.75 * known_tflops * 1e3)
        self.assertAlmostEqual(result_ns, expected_ns)

    def test_get_compute_time_uses_requested_device(self):
        from torch.utils._runtime_estimation import get_compute_time

        device = torch.device("mtia:1")
        a = torch.randn(2, 2)
        b = torch.randn(2, 2)
        out = torch.mm(a, b)

        with mock.patch(
            "torch.utils._runtime_estimation.get_device_tflops",
            return_value=1000.0,
        ) as get_tflops:
            get_compute_time(
                torch.ops.aten.mm,
                (a, b),
                {},
                out,
                {torch.float32},
                device=device,
            )

        get_tflops.assert_called_once_with(torch.float32, device=device)


class TestFP4Support(TestCase):
    """Tests for FP4 (float4_e2m1fn_x2) infrastructure support."""

    def test_ensure_nv_universal_gemm_import_error(self):
        from torch._inductor import utils

        utils.ensure_nv_universal_gemm_available.cache_clear()
        self.addCleanup(utils.ensure_nv_universal_gemm_available.cache_clear)
        with (
            mock.patch.object(utils.importlib.util, "find_spec", return_value=object()),
            mock.patch.object(
                utils, "_ensure_fp4_dtype_registered", side_effect=ImportError
            ),
        ):
            self.assertFalse(utils.ensure_nv_universal_gemm_available())

    @unittest.skipIf(
        not (torch.cuda.is_available() and ensure_nv_universal_gemm_available()),
        "requires CUDA and cutlass.operators",
    )
    def test_ensure_fp4_dtype_registered(self):
        """_ensure_fp4_dtype_registered should map torch FP4 to cutlass.Float4E2M1FN."""
        from torch._inductor.utils import _ensure_fp4_dtype_registered

        _ensure_fp4_dtype_registered()
        import cutlass
        import cutlass.operators.utils.dtype

        result = cutlass.operators.utils.dtype.cutlass_type_from_torch_type(
            torch.float4_e2m1fn_x2
        )
        self.assertEqual(result, cutlass.Float4E2M1FN)

        result_fp32 = cutlass.operators.utils.dtype.cutlass_type_from_torch_type(
            torch.float32
        )
        self.assertEqual(result_fp32, cutlass.Float32)

    def test_rand_strided_fp4(self):
        """rand_strided should produce valid FP4 tensors."""
        from torch._dynamo.testing import rand_strided

        t = rand_strided((4, 8), (8, 1), dtype=torch.float4_e2m1fn_x2, device="cpu")
        self.assertEqual(t.dtype, torch.float4_e2m1fn_x2)
        self.assertEqual(t.shape, (4, 8))
        self.assertEqual(t.stride(), (8, 1))

    @unittest.skipIf(
        not torch.cuda.is_available() and not torch.xpu.is_available(), "requires GPU"
    )
    def test_rand_strided_fp4_gpu(self):
        from torch._dynamo.testing import rand_strided

        t = rand_strided(
            (16, 32), (32, 1), dtype=torch.float4_e2m1fn_x2, device=GPU_TYPE
        )
        self.assertEqual(t.dtype, torch.float4_e2m1fn_x2)
        self.assertEqual(t.shape, (16, 32))
        self.assertEqual(t.device.type, GPU_TYPE)


class TestTritonTypeMapping(TestCase):
    """Tests for acc_type() dtype conversions."""

    def test_acc_type(self):
        from torch._inductor.kernel.mm_common import acc_type

        cases = {
            "half promotes to float32": (torch.float16, "tl.float32"),
            "bfloat16 promotes to float32": (torch.bfloat16, "tl.float32"),
            "float32 passthrough": (torch.float32, "tl.float32"),
            "fp8 e4m3fn promotes to float32": (torch.float8_e4m3fn, "tl.float32"),
            "fp8 e5m2 promotes to float32": (torch.float8_e5m2, "tl.float32"),
            "fp8 e4m3fnuz promotes to float32": (torch.float8_e4m3fnuz, "tl.float32"),
            "fp8 e5m2fnuz promotes to float32": (torch.float8_e5m2fnuz, "tl.float32"),
        }
        for desc, (dtype, expected) in cases.items():
            with self.subTest(desc=desc, dtype=dtype):
                self.assertEqual(acc_type(dtype), expected)


@instantiate_parametrized_tests
class TestFakeTensorUpdater(TestCase):
    @staticmethod
    def _get_faketensormode(
        graph: torch.fx.GraphModule,
    ) -> torch._subclasses.FakeTensorMode:
        return (
            detect_fake_mode(get_fake(next(iter(graph.graph.nodes)), graph))
            or torch._subclasses.FakeTensorMode()
        )

    @staticmethod
    def _get_graph(
        fn: Callable[..., torch.Tensor], *args: torch.Tensor
    ) -> torch.fx.GraphModule:
        backend = AotEagerAndRecordGraphs()
        torch.compile(backend=backend, fullgraph=True)(fn)(*args)
        return backend.fw_graphs[0]

    def _check_graph(self, gm, inputs, expected):
        gm.graph.lint()
        gm.recompile()
        self.assertEqual(gm(*inputs), expected)

    @staticmethod
    def _get_call_function_nodes(
        graph: torch.fx.GraphModule,
    ) -> Iterator[tuple[torch.fx.GraphModule, torch.fx.Node]]:
        """Recursively yields all call_function nodes in a GraphModule.  These nodes are
        ideal to apply transformations to, since callables are the focus of
        FakeTensorUpdater."""
        for sn in _get_subgraph_names(graph):
            yield from TestFakeTensorUpdater._get_call_function_nodes(
                getattr(graph, sn)
            )

        yield from ((graph, n) for n in graph.graph.nodes if n.op == "call_function")

    @staticmethod
    def _make_inductor_lowering_function(
        *,
        output_metadata_ignores_input_storage: bool = False,
        output_metadata_is_input: int | str | None = None,
        output_metadata_fn: Callable[..., object] | None = None,
    ) -> Callable[[torch.Tensor], torch.Tensor]:
        def lowering_fn(x: torch.Tensor) -> torch.Tensor:
            raise AssertionError("lowering_fn should not run under FakeTensorUpdater")

        lowering_fn._inductor_lowering_function = True  # type: ignore[attr-defined]
        lowering_fn._inductor_lowering_output_metadata_ignores_input_storage = (  # type: ignore[attr-defined]
            output_metadata_ignores_input_storage
        )
        lowering_fn._inductor_lowering_output_metadata_is_input = (  # type: ignore[attr-defined]
            output_metadata_is_input
        )
        lowering_fn._inductor_lowering_output_metadata_fn = output_metadata_fn  # type: ignore[attr-defined]
        return lowering_fn

    @classmethod
    def _build_graph_with_inductor_lowering_node(
        cls,
    ) -> tuple[
        torch.fx.GraphModule,
        torch.fx.Node,
        torch.fx.Node,
        torch.fx.Node,
        torch.fx.Node,
    ]:
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        y = graph.placeholder("y")
        neg = graph.call_function(aten.neg.default, (x,))
        lowered = graph.call_function(cls._make_inductor_lowering_function(), (neg,))
        graph.output(lowered)
        return torch.fx.GraphModule({}, graph), x, y, neg, lowered

    def test_targeted_metadata_refresh_preserves_unrelated_nodes(self):
        def f(x, y, indices, updates):
            base = x.cos()
            result = base.index_put((indices,), updates)
            return result.view(-1), y.sin()

        inputs = (
            torch.randn(2, 4),
            torch.randn(8),
            torch.tensor([0]),
            torch.full((1, 4), 10.0),
        )
        gm = make_fx(f, tracing_mode="fake")(*inputs)
        updater = FakeTensorUpdater(gm)
        root = next(n for n in gm.graph.nodes if n.target is aten.index_put.default)
        view = next(n for n in gm.graph.nodes if n.target is aten.view.default)
        unrelated = next(n for n in gm.graph.nodes if n.target is aten.sin.default)
        original_unrelated = unrelated.meta["val"]
        root.target = aten.index_put_.default
        fake_mode = detect_fake_mode([root.meta["val"]])
        with V.set_fake_mode(fake_mode):
            updated = updater.incremental_update_from_nodes([root])
            unchanged = updater.incremental_update_from_nodes([root])
            self.assertEqual(get_node_storage(view), get_node_storage(root.args[0]))
            self.assertIs(unrelated.meta["val"], original_unrelated)
            self.assertEqual(updater.incremental_update(), 0)
        self.assertEqual(set(updated), {root, view})
        self.assertEqual(set(unchanged), {root, view})
        self._check_graph(gm, inputs, f(*inputs))

    def test_targeted_metadata_refresh_stops_at_equivalent_fresh_output(self):
        def f(x):
            return aten.alias.default(x).sin().view(-1)

        inputs = (torch.randn(2, 4),)
        gm = make_fx(f, tracing_mode="fake")(*inputs)
        updater = FakeTensorUpdater(gm)
        root = next(n for n in gm.graph.nodes if n.target is aten.alias.default)
        fresh = next(n for n in gm.graph.nodes if n.target is aten.sin.default)
        view = next(n for n in gm.graph.nodes if n.target is aten.view.default)
        original_fresh = fresh.meta["val"]
        original_view = view.meta["val"]
        root.target = aten.clone.default

        with V.set_fake_mode(detect_fake_mode([root.meta["val"]])):
            updated = updater.incremental_update_from_nodes([root])

        self.assertEqual(set(updated), {root, fresh})
        self.assertIs(fresh.meta["val"], original_fresh)
        self.assertIs(view.meta["val"], original_view)
        self.assertNotEqual(get_node_storage(root), get_node_storage(root.args[0]))
        self._check_graph(gm, inputs, inputs[0].clone().sin().view(-1))

    def test_targeted_metadata_refresh_propagates_shape_change(self):
        def f(x):
            return aten.alias.default(x).clone().sin()

        inputs = (torch.randn(8),)
        gm = make_fx(f, tracing_mode="fake")(*inputs)
        updater = FakeTensorUpdater(gm)
        root = next(n for n in gm.graph.nodes if n.target is aten.alias.default)
        clone = next(n for n in gm.graph.nodes if n.target is aten.clone.default)
        sin = next(n for n in gm.graph.nodes if n.target is aten.sin.default)
        root.target = aten.slice.Tensor
        root.args = (root.args[0], 0, 0, 4)

        with V.set_fake_mode(detect_fake_mode([root.meta["val"]])):
            updated = updater.incremental_update_from_nodes([root])

        self.assertEqual(set(updated), {root, clone, sin})
        self.assertEqual(root.meta["val"].shape, (4,))
        self.assertEqual(clone.meta["val"].shape, (4,))
        self.assertEqual(sin.meta["val"].shape, (4,))
        self._check_graph(gm, inputs, inputs[0][:4].clone().sin())

    def test_targeted_metadata_refresh_propagates_storage_offset_change(self):
        def f(x):
            return x[0:2].view(-1)

        inputs = (torch.randn(4, 3),)
        gm = make_fx(f, tracing_mode="fake")(*inputs)
        updater = FakeTensorUpdater(gm)
        sliced = next(n for n in gm.graph.nodes if n.target is aten.slice.Tensor)
        view = next(n for n in gm.graph.nodes if n.target is aten.view.default)
        sliced.update_arg(2, 1)
        sliced.update_arg(3, 3)

        with V.set_fake_mode(detect_fake_mode([sliced.meta["val"]])):
            updated = updater.incremental_update_from_nodes([sliced])

        self.assertEqual(set(updated), {sliced, view})
        self.assertEqual(sliced.meta["val"].storage_offset(), 3)
        self.assertEqual(view.meta["val"].storage_offset(), 3)
        self._check_graph(gm, inputs, inputs[0][1:3].view(-1))

    def test_targeted_metadata_refresh_propagates_negative_view_bit(self):
        def f(x):
            return aten.alias.default(x).view(-1)

        inputs = (torch.randn(2, 4),)
        gm = make_fx(f, tracing_mode="fake")(*inputs)
        updater = FakeTensorUpdater(gm)
        root = next(n for n in gm.graph.nodes if n.target is aten.alias.default)
        view = next(n for n in gm.graph.nodes if n.target is aten.view.default)
        root.target = aten._neg_view.default

        with V.set_fake_mode(detect_fake_mode([root.meta["val"]])):
            updated = updater.incremental_update_from_nodes([root])

        self.assertEqual(set(updated), {root, view})
        self.assertTrue(root.meta["val"].is_neg())
        self.assertTrue(view.meta["val"].is_neg())
        self._check_graph(gm, inputs, -inputs[0].view(-1))

    def test_targeted_metadata_refresh_stops_before_unchanged_lowering(self):
        def f(x):
            return x.clone().neg()

        gm = make_fx(f, tracing_mode="fake")(torch.randn(4))
        root = next(n for n in gm.graph.nodes if n.target is aten.clone.default)
        lowering = next(n for n in gm.graph.nodes if n.target is aten.neg.default)
        lowering.target = self._make_inductor_lowering_function(
            output_metadata_ignores_input_storage=True,
            output_metadata_fn=lambda x: x,
        )
        updater = FakeTensorUpdater(gm)
        original_lowering_metadata = lowering.meta["val"]
        root.target = aten.alias.default

        with V.set_fake_mode(detect_fake_mode([root.meta["val"]])):
            updated = updater.incremental_update_from_nodes([root])

        self.assertEqual(set(updated), {root})
        self.assertIs(lowering.meta["val"], original_lowering_metadata)
        self.assertEqual(get_node_storage(root), get_node_storage(root.args[0]))

    @parametrize("make_aliases", [False, True])
    def test_targeted_metadata_refresh_tracks_sibling_output_aliases(
        self, make_aliases
    ):
        source = aten.split_copy.Tensor if make_aliases else aten.split.Tensor
        replacement = aten.split.Tensor if make_aliases else aten.split_copy.Tensor

        def f(x):
            outputs = source(x, 2, 0)
            return outputs[0], outputs[1]

        inputs = (torch.randn(4, 3),)
        gm = make_fx(f, tracing_mode="fake")(*inputs)
        updater = FakeTensorUpdater(gm)
        root = next(n for n in gm.graph.nodes if n.target is source)
        outputs = list(root.users)
        self.assertEqual(len(outputs), 2)
        root.target = replacement

        with V.set_fake_mode(detect_fake_mode([root.meta["val"][0]])):
            updated = updater.incremental_update_from_nodes([root])

        input_storage = get_node_storage(root.args[0])
        output_storages = [get_node_storage(output) for output in outputs]
        self.assertEqual(set(updated), {root, *outputs})
        if make_aliases:
            self.assertEqual(output_storages, [input_storage, input_storage])
        else:
            self.assertNotIn(input_storage, output_storages)
            self.assertNotEqual(output_storages[0], output_storages[1])
        self._check_graph(gm, inputs, replacement(inputs[0], 2, 0))

    def test_targeted_metadata_refresh_rejects_placeholder_root(self):
        def f(x):
            return x[:, :1]

        gm = make_fx(f, tracing_mode="fake")(torch.randn(2, 2))
        updater = FakeTensorUpdater(gm)
        placeholder = next(iter(gm.graph.find_nodes(op="placeholder")))
        fake_mode = self._get_faketensormode(gm)
        with V.set_fake_mode(fake_mode):
            placeholder.meta["val"] = fake_mode.from_tensor(torch.randn(3, 2))
            with self.assertRaisesRegex(RuntimeError, "live executable nodes"):
                updater.incremental_update_from_nodes([placeholder])

    def test_targeted_metadata_refresh_rejects_invalid_roots(self):
        def f(x):
            return x.sin()

        gm = make_fx(f, tracing_mode="fake")(torch.randn(4))
        other_gm = make_fx(f, tracing_mode="fake")(torch.randn(4))
        updater = FakeTensorUpdater(gm)
        foreign = next(n for n in other_gm.graph.nodes if n.target is aten.sin.default)
        removed = next(n for n in gm.graph.nodes if n.target is aten.sin.default)
        gm.graph.output_node().replace_input_with(removed, removed.args[0])
        gm.graph.erase_node(removed)

        self.assertFalse(updater.incremental_update_from_nodes([]))
        with self.assertRaisesRegex(RuntimeError, "live executable nodes"):
            updater.incremental_update_from_nodes([foreign])
        with self.assertRaisesRegex(RuntimeError, "live executable nodes"):
            updater.incremental_update_from_nodes([removed])

    def test_targeted_metadata_refresh_orders_multiple_roots(self):
        def f(x):
            return x[:4] + x[:4]

        gm = make_fx(f, tracing_mode="fake")(torch.randn(8))
        updater = FakeTensorUpdater(gm)
        roots = [n for n in gm.graph.nodes if n.target is aten.slice.Tensor]
        for root in roots:
            root.update_arg(3, 2)
        join = next(n for n in gm.graph.nodes if n.target is aten.add.Tensor)
        with V.set_fake_mode(detect_fake_mode([roots[0].meta["val"]])):
            updated = updater.incremental_update_from_nodes([roots[1], roots[0]])
            self.assertEqual(join.meta["val"].shape, (2,))
            self.assertEqual(list(updated), [*roots, join])
            self.assertEqual(updater.incremental_update(), 0)

    def test_targeted_metadata_refresh_replacements_and_full_update(self):
        def f(x, y):
            root = x.sin()
            base = y.cos()
            return root, base.clone().view(-1)

        gm = make_fx(f, tracing_mode="fake")(torch.randn(4), torch.randn(2, 2))
        updater = FakeTensorUpdater(gm)
        root = next(n for n in gm.graph.nodes if n.target is aten.sin.default)
        base = next(n for n in gm.graph.nodes if n.target is aten.cos.default)
        removed = next(n for n in gm.graph.nodes if n.target is aten.clone.default)
        consumers = list(removed.users)
        removed.replace_all_uses_with(base)
        gm.graph.erase_node(removed)
        root.target = aten.cos.default
        with V.set_fake_mode(detect_fake_mode([root.meta["val"]])):
            updater.incremental_update_from_nodes([root, *consumers])
            self.assertEqual(get_node_storage(consumers[0]), get_node_storage(base))
            self.assertEqual(updater.incremental_update(), 0)
            root.target = aten.sin.default
            self.assertGreater(updater.incremental_update(), 0)

    def test_targeted_metadata_refresh_detects_alias_to_fresh_rewire(self):
        with torch._subclasses.FakeTensorMode() as mode:
            old_argument = mode.from_tensor(torch.randn(4))
            new_argument = mode.from_tensor(torch.randn(4))
            old_output = aten.alias.default(old_argument)
            new_output = aten.clone.default(new_argument)

        self.assertEqual(
            FakeTensorUpdater.storage_alias_groups((old_argument, old_output)),
            (0, 0),
        )
        self.assertEqual(
            FakeTensorUpdater.storage_alias_groups((new_argument, new_output)),
            (0, 1),
        )
        self.assertFalse(
            FakeTensorUpdater.same_storage_aliasing(
                new_output,
                old_output,
                (new_argument,),
                (old_argument,),
            )
        )

    def test_targeted_metadata_refresh_foreach_is_linear(self):
        def storage_lookups(n):
            def f(xs, ys):
                return [x.view(-1) for x in torch._foreach_add(xs, ys)]

            xs = [torch.randn(2, 2) for _ in range(n)]
            gm = make_fx(f, tracing_mode="fake")(xs, xs)
            updater = FakeTensorUpdater(gm)
            root = next(
                node for node in gm.graph.nodes if node.target is aten._foreach_add.List
            )
            items = list(root.users)
            views = [next(iter(item.users)) for item in items]
            self.assertEqual(len(items), n)
            root.target = aten._foreach_mul.List
            fake_mode = detect_fake_mode([root.meta["val"][0]])
            count_lookups = mock.patch.object(
                fx_utils, "get_storage", wraps=fx_utils.get_storage
            )
            with V.set_fake_mode(fake_mode), count_lookups as get_storage:
                updated = updater.incremental_update_from_nodes([root])
            self.assertEqual(set(updated), {root, *items, *views})
            for value, item, view in zip(root.meta["val"], items, views, strict=True):
                self.assertIs(item.meta["val"], value)
                self.assertEqual(get_node_storage(view), get_node_storage(item))
            return get_storage.call_count

        self.assertLess(storage_lookups(32), 5 * storage_lookups(8))

    def test_targeted_metadata_refresh_tracks_revert_after_full_update(self):
        def f(x):
            return aten.alias.default(x).view(-1)

        inputs = (torch.randn(2, 4),)
        gm = make_fx(f, tracing_mode="fake")(*inputs)
        updater = FakeTensorUpdater(gm)
        root = next(n for n in gm.graph.nodes if n.target is aten.alias.default)
        view = next(n for n in gm.graph.nodes if n.target is aten.view.default)
        fake_mode = detect_fake_mode([root.meta["val"]])

        with V.set_fake_mode(fake_mode):
            root.target = aten.clone.default
            updater.incremental_update_from_nodes([root])
            self.assertNotEqual(get_node_storage(root), get_node_storage(root.args[0]))

            root.target = aten.alias.default
            self.assertGreater(updater.incremental_update(), 0)

        self.assertEqual(get_node_storage(root), get_node_storage(root.args[0]))
        self.assertEqual(get_node_storage(view), get_node_storage(root))

    @parametrize(
        "metadata_kwargs",
        [
            subtest(
                {"output_metadata_fn": lambda x: x},
                name="metadata_function",
            ),
            subtest(
                {"output_metadata_is_input": 0},
                name="metadata_from_input",
            ),
        ],
    )
    def test_targeted_metadata_refresh_lowering(self, metadata_kwargs):
        def f(x):
            return x.sin().view(-1)

        lowering = self._make_inductor_lowering_function(**metadata_kwargs)
        gm = make_fx(f, tracing_mode="fake")(torch.randn(2, 2))
        updater = FakeTensorUpdater(gm)
        root = next(n for n in gm.graph.nodes if n.target is aten.sin.default)
        view = next(n for n in gm.graph.nodes if n.target is aten.view.default)
        self.assertNotEqual(get_node_storage(root), get_node_storage(root.args[0]))
        root.target = lowering
        with V.set_fake_mode(detect_fake_mode([root.meta["val"]])):
            updated = updater.incremental_update_from_nodes([root])

        self.assertEqual(set(updated), {root, view})
        self.assertEqual(get_node_storage(root), get_node_storage(root.args[0]))
        self.assertEqual(get_node_storage(view), get_node_storage(root.args[0]))

    @parametrize("new_node", [False, True])
    def test_targeted_metadata_refresh_unsupported_lowering(self, new_node):
        def f(x):
            return x.sin().view(-1)

        gm = make_fx(f, tracing_mode="fake")(torch.randn(2, 2))
        updater = FakeTensorUpdater(gm)
        root = next(n for n in gm.graph.nodes if n.target is aten.sin.default)
        self.assertNotEqual(get_node_storage(root), get_node_storage(root.args[0]))
        lowering = self._make_inductor_lowering_function()
        if new_node:
            view = next(n for n in gm.graph.nodes if n.target is aten.view.default)
            with gm.graph.inserting_before(view):
                inserted = gm.graph.call_function(lowering, (root,))
            inserted.meta["val"] = root.meta["val"]
            root = inserted
        else:
            root.target = lowering

        with (
            V.set_fake_mode(detect_fake_mode([root.meta["val"]])),
            self.assertRaisesRegex(RuntimeError, "cannot recompute metadata"),
        ):
            updater.incremental_update_from_nodes([root])

    def test_targeted_metadata_refresh_ignores_unrelated_subgraph(self):
        def f(x, pred):
            value = x.sin().view(-1)
            branch = torch.ops.higher_order.cond(
                pred, lambda x: (x.cos(),), lambda x: (x.neg(),), (x,)
            )
            return value, branch

        inputs = (torch.randn(2, 2), torch.tensor(True))
        gm = make_fx(f, tracing_mode="fake")(*inputs)
        updater = FakeTensorUpdater(gm)
        root = next(n for n in gm.graph.nodes if n.target is aten.sin.default)
        view = next(n for n in root.users if n.target is aten.view.default)
        self.assertTrue(updater.subgraph_updaters)
        root.target = aten.cos.default

        with V.set_fake_mode(detect_fake_mode([root.meta["val"]])):
            updated = updater.incremental_update_from_nodes([root])

        self.assertEqual(set(updated), {root, view})
        self._check_graph(
            gm,
            inputs,
            (inputs[0].cos().view(-1), (inputs[0].cos(),)),
        )

    def test_metadata_refresh_subgraph_stride(self):
        def f(x, pred):
            value = x.sin()
            branch = torch.ops.higher_order.cond(
                pred, lambda x: (x.cos(),), lambda x: (x.neg(),), (value,)
            )
            return branch, x.neg()

        inputs = (torch.randn(2, 2), torch.tensor(True))
        gm = make_fx(f, tracing_mode="fake")(*inputs)
        updater = FakeTensorUpdater(gm)
        root = next(n for n in gm.graph.nodes if n.target is aten.sin.default)
        invocation = next(
            n for n in gm.graph.nodes if n.target is torch.ops.higher_order.cond
        )
        projection = next(n for n in invocation.users if n.target is operator.getitem)
        unrelated = next(n for n in gm.graph.nodes if n.target is aten.neg.default)
        unrelated_metadata = unrelated.meta["val"]
        root.target = aten.t.default
        with V.set_fake_mode(detect_fake_mode([root.meta["val"]])):
            updated = updater.incremental_update_from_nodes([root])
            self.assertEqual(set(updated), {root, invocation, projection})
        self.assertIs(unrelated.meta["val"], unrelated_metadata)
        self.assertEqual(root.meta["val"].stride(), (1, 2))
        self.assertEqual(invocation.meta["val"][0].stride(), (1, 2))
        self.assertEqual(projection.meta["val"].stride(), (1, 2))
        for subgraph in updater.subgraph_updaters:
            placeholder = next(iter(subgraph.graph.find_nodes(op="placeholder")))
            self.assertEqual(placeholder.meta["val"].stride(), (1, 2))
            for value in subgraph.graph.output_node().args[0]:
                self.assertEqual(value.meta["val"].stride(), (1, 2))
        self._check_graph(gm, inputs, ((inputs[0].t().cos(),), inputs[0].neg()))

    def test_targeted_metadata_refresh_forces_reached_root(self):
        def f(x, pred):
            value = aten.alias.default(x)
            return torch.ops.higher_order.cond(
                pred, lambda x: (x.cos(),), lambda x: (x.neg(),), (value,)
            )

        inputs = (torch.randn(4), torch.tensor(True))
        gm = make_fx(f, tracing_mode="fake")(*inputs)
        updater = FakeTensorUpdater(gm)
        root = next(n for n in gm.graph.nodes if n.target is aten.alias.default)
        fake_mode = self._get_faketensormode(gm)
        with V.set_fake_mode(fake_mode):
            root.meta["val"] = aten.clone.default(root.args[0].meta["val"])
            self.assertNotEqual(get_node_storage(root), get_node_storage(root.args[0]))
            updater.incremental_update_from_nodes([root])

        self.assertEqual(get_node_storage(root), get_node_storage(root.args[0]))

    def test_acknowledge_metadata_preserves_valid_rewires(self):
        def f(x, y):
            return x.sin().view(-1)

        gm = make_fx(f, tracing_mode="fake")(torch.randn(2, 2), torch.randn(2, 2))
        updater = FakeTensorUpdater(gm)
        x, y = gm.graph.find_nodes(op="placeholder")
        root = next(n for n in gm.graph.nodes if n.target is aten.sin.default)
        root.target = self._make_inductor_lowering_function(
            output_metadata_ignores_input_storage=True
        )
        original_metadata = root.meta["val"]
        fake_mode = self._get_faketensormode(gm)
        with V.set_fake_mode(fake_mode):
            root.update_arg(0, y)
            updater.acknowledge_metadata([root])
            self.assertEqual(updater.incremental_update(), 0)
            root.update_arg(0, x)
            updater.acknowledge_metadata([root])
            self.assertEqual(updater.incremental_update(), 0)
        self.assertIs(root.meta["val"], original_metadata)

    @parametrize("foreign", [False, True])
    def test_acknowledge_metadata_rejects_invalid_nodes(self, foreign):
        gm = make_fx(lambda x: x.sin(), tracing_mode="fake")(torch.randn(2, 2))
        updater = FakeTensorUpdater(gm)
        if foreign:
            other = make_fx(lambda x: x.cos(), tracing_mode="fake")(torch.randn(2, 2))
            invalid = next(n for n in other.graph.nodes if n.target is aten.cos.default)
        else:
            with gm.graph.inserting_before(gm.graph.output_node()):
                invalid = gm.graph.call_function(
                    aten.neg.default, (gm.graph.output_node().args[0],)
                )
            gm.graph.erase_node(invalid)
        with self.assertRaisesRegex(RuntimeError, "live nodes in the owning graph"):
            updater.acknowledge_metadata([invalid])

    @parametrize("targeted", [False, True])
    def test_metadata_refresh_accepts_self_keyword(self, targeted):
        inputs = (torch.randn(2, 2),)
        gm = make_fx(lambda x: x.sin(), tracing_mode="fake")(*inputs)
        root = next(n for n in gm.graph.nodes if n.target is aten.sin.default)
        root.kwargs = {"self": root.args[0]}
        root.args = ()
        updater = FakeTensorUpdater(gm)
        with V.set_fake_mode(self._get_faketensormode(gm)):
            if targeted:
                self.assertEqual(
                    set(updater.incremental_update_from_nodes([root])), {root}
                )
            else:
                self.assertEqual(updater.incremental_update(), 0)
            self.assertEqual(updater.incremental_update(), 0)
        self._check_graph(gm, inputs, inputs[0].sin())

    def _build_graph_with_shared_subgraph(
        self, start_aliased=False, num_invocations=2, dtype=torch.float32
    ):
        def inner(a, b):
            return a.view_as(a), b.view_as(b)

        values = tuple(torch.randn(2, 2, dtype=dtype) for _ in range(num_invocations))
        subgraph = make_fx(inner, tracing_mode="fake")(values[0], values[0].clone())
        graph = torch.fx.Graph()
        inputs = tuple(graph.placeholder(f"input_{i}") for i in range(num_invocations))
        target = aten.alias.default if start_aliased else aten.sin.default
        roots = [graph.call_function(target, (value,)) for value in inputs]
        shared = graph.get_attr("shared")
        invocations = [
            graph.call_function(
                torch.ops.higher_order.invoke_subgraph,
                (shared, "shared", root, value),
            )
            for root, value in zip(roots, inputs, strict=True)
        ]
        graph.output(tuple(invocations))
        gm = torch.fx.GraphModule({"shared": subgraph}, graph)
        FakeTensorProp(gm).propagate(*values)
        updater = FakeTensorUpdater(gm)
        self.assertEqual(len(updater.subgraph_updaters), 1)
        return updater, roots, invocations, subgraph, values

    def _build_graph_with_call_module_subgraphs(self):
        updater, roots, invocations, subgraph, values = (
            self._build_graph_with_shared_subgraph()
        )
        gm = updater.gm
        gm.add_module("shared_alias", subgraph)
        a, b = subgraph.graph.find_nodes(op="placeholder")
        for i, invocation in enumerate(invocations):
            operands = invocation.args[2:]
            invocation.op = "call_module"
            invocation.target = "shared" if i == 0 else "shared_alias"
            invocation.args = operands if i == 0 else ()
            if i == 1:
                invocation.kwargs = {a.target: operands[0], b.target: operands[1]}
        output = gm.graph.output_node()
        with gm.graph.inserting_before(output):
            unrelated = gm.graph.call_function(
                aten.neg.default, (next(iter(gm.graph.find_nodes(op="placeholder"))),)
            )
        output.args = ((*output.args[0], unrelated),)
        gm.graph.eliminate_dead_code()
        gm.recompile()
        FakeTensorProp(gm).propagate(*values)
        updater = FakeTensorUpdater(gm)
        self.assertEqual(len(updater.subgraph_updaters), 1)
        return updater, roots, invocations, subgraph, values, unrelated

    @parametrize("targeted", [False, True])
    @parametrize("change", ["stride", "alias", "output"])
    def test_call_module_subgraph_refresh(self, targeted, change):
        updater, roots, invocations, subgraph, values, unrelated = (
            self._build_graph_with_call_module_subgraphs()
        )
        original_unrelated = unrelated.meta["val"]
        if change == "output":
            a, b = subgraph.graph.find_nodes(op="placeholder")
            subgraph.graph.output_node().args = ((b, a),)
            subgraph.recompile()
            changed = invocations[:1]
            expected = tuple((value, value.sin()) for value in values)
        else:
            for root in roots:
                root.target = (
                    aten.t.default if change == "stride" else aten.alias.default
                )
            changed = roots
            expected = tuple(
                (value.t() if change == "stride" else value, value) for value in values
            )
        with V.set_fake_mode(self._get_faketensormode(updater.gm)):
            if targeted:
                updated = updater.incremental_update_from_nodes(changed)
                self.assertTrue(all(node in updated for node in invocations))
                self.assertNotIn(unrelated, updated)
            else:
                self.assertGreater(updater.incremental_update(), 0)
        self.assertIs(unrelated.meta["val"], original_unrelated)
        updater.gm.recompile()
        actual = updater.gm(*values)
        self.assertEqual(actual, (*expected, -values[0]))
        inputs = tuple(
            get_fake(n, updater.gm)
            for n in updater.gm.graph.find_nodes(op="placeholder")
        )
        metadata = tuple(invocation.meta["val"] for invocation in invocations)
        self.assertEqual(
            updater.storage_alias_groups((metadata, inputs)),
            updater.storage_alias_groups((actual[:2], values)),
        )

    @parametrize("targeted", [False, True])
    def test_call_module_subgraph_pytree_inputs(self, targeted):
        values = (torch.randn(2, 2), torch.randn(2, 2))
        child = make_fx(lambda xs: xs[0] + xs[1], tracing_mode="fake")(list(values))
        graph = torch.fx.Graph()
        inputs = (graph.placeholder("x"), graph.placeholder("y"))
        roots = [graph.call_function(aten.sin.default, (value,)) for value in inputs]
        invocation = graph.call_module("child", (roots,))
        graph.output(invocation)
        gm = torch.fx.GraphModule({"child": child}, graph)
        FakeTensorProp(gm).propagate(*values)
        updater = FakeTensorUpdater(gm)
        for root in roots:
            root.target = aten.t.default
        with V.set_fake_mode(self._get_faketensormode(gm)):
            if targeted:
                updater.incremental_update_from_nodes(roots)
            else:
                updater.incremental_update()
        expected = values[0].t() + values[1].t()
        self.assertEqual(invocation.meta["val"].stride(), expected.stride())
        gm.recompile()
        self.assertEqual(gm(*values), expected)

    @parametrize("start_aliased", [False, True])
    def test_targeted_metadata_refresh_shared_subgraph_aliases(self, start_aliased):
        updater, roots, invocations, subgraph, (x, y) = (
            self._build_graph_with_shared_subgraph(start_aliased)
        )
        gm = updater.gm
        inputs = tuple(gm.graph.find_nodes(op="placeholder"))
        a, b = subgraph.graph.find_nodes(op="placeholder")
        self.assertEqual(get_node_storage(a) == get_node_storage(b), start_aliased)
        for root in roots:
            root.target = aten.clone.default if start_aliased else aten.alias.default
        with V.set_fake_mode(self._get_faketensormode(gm)):
            updated = updater.incremental_update_from_nodes(roots)
        self.assertTrue(all(n in updated for n in invocations))
        a, b = subgraph.graph.find_nodes(op="placeholder")
        self.assertEqual(get_node_storage(a) == get_node_storage(b), not start_aliased)
        self.assertEqual(get_node_storage(a), get_node_storage(roots[0]))
        self.assertEqual(get_node_storage(b), get_node_storage(inputs[0]))
        for value, argument in zip(
            subgraph.graph.output_node().args[0], (a, b), strict=True
        ):
            self.assertEqual(get_node_storage(value), get_node_storage(argument))
        expected = tuple(
            (value.clone() if start_aliased else value, value) for value in (x, y)
        )
        self._check_graph(gm, (x, y), expected)
        actual = gm(x, y)
        metadata = tuple(invocation.meta["val"] for invocation in invocations)
        self.assertEqual(
            updater.storage_alias_groups(
                (metadata, tuple(get_fake(n, gm) for n in inputs))
            ),
            updater.storage_alias_groups((actual, (x, y))),
        )
        with V.set_fake_mode(self._get_faketensormode(gm)):
            self.assertEqual(updater.incremental_update(), 0)

    @parametrize("targeted", [False, True])
    def test_metadata_refresh_shared_subgraph_output_rewire(self, targeted):
        updater, roots, invocations, subgraph, inputs = (
            self._build_graph_with_shared_subgraph()
        )
        with V.set_fake_mode(self._get_faketensormode(updater.gm)):
            updater.incremental_update()
        for invocation in invocations:
            first, second = invocation.meta["val"]
            self.assertNotEqual(get_storage(first), get_storage(second))

        output = subgraph.graph.output_node()
        first = output.args[0][0]
        output.update_arg(0, (first, first))
        subgraph.recompile()

        with V.set_fake_mode(self._get_faketensormode(updater.gm)):
            if targeted:
                # Reach the last invocation through its operand, not as a root.
                updated = updater.incremental_update_from_nodes([roots[-1]])
                self.assertTrue(all(node in updated for node in invocations))
            else:
                updater.incremental_update()
            for invocation, root in zip(invocations, roots, strict=True):
                for value in invocation.meta["val"]:
                    self.assertEqual(get_storage(value), get_node_storage(root))
            self.assertEqual(updater.incremental_update(), 0)

        self._check_graph(
            updater.gm, inputs, tuple((value.sin(), value.sin()) for value in inputs)
        )

    @parametrize("targeted", [False, True])
    def test_metadata_refresh_accepts_shared_subgraph_alias_variation(self, targeted):
        updater, roots, invocations, _, (x, y) = (
            self._build_graph_with_shared_subgraph()
        )
        roots[0].target = aten.alias.default
        with V.set_fake_mode(self._get_faketensormode(updater.gm)):
            if targeted:
                updater.incremental_update_from_nodes([roots[0]])
            else:
                updater.incremental_update()
        metadata = tuple(n.meta["val"] for n in invocations)
        self.assertEqual(updater.storage_alias_groups(metadata), (0, 0, 1, 2))
        self._check_graph(updater.gm, (x, y), ((x, x), (y.sin(), y)))
        with V.set_fake_mode(self._get_faketensormode(updater.gm)):
            self.assertEqual(updater.incremental_update(), 0)

    @parametrize("first_invocation", [False, True])
    @parametrize("view_bit", ["conjugate", "negative"])
    def test_subgraph_argument_validation_accepts_view_bits(
        self, first_invocation, view_bit
    ):
        dtype = torch.complex64 if view_bit == "conjugate" else torch.float32
        updater, _, invocations, subgraph, _ = self._build_graph_with_shared_subgraph(
            dtype=dtype
        )
        gm = updater.gm
        target = (
            aten._conj.default if view_bit == "conjugate" else aten._neg_view.default
        )
        placeholders = tuple(subgraph.graph.find_nodes(op="placeholder"))
        original = tuple(node.meta["val"] for node in placeholders)
        with V.set_fake_mode(self._get_faketensormode(gm)):
            argument = target(original[1])
            changed = updater._update_subgraph_arguments(
                invocations[0], subgraph, (original[0], argument), first_invocation
            )
            self.assertEqual(changed, int(first_invocation))
            if first_invocation:
                updater.subgraph_updaters[subgraph].incremental_update()
        flag = "is_conj" if view_bit == "conjugate" else "is_neg"
        self.assertTrue(getattr(argument, flag)())
        self.assertEqual(getattr(placeholders[1].meta["val"], flag)(), first_invocation)
        self.assertEqual(
            getattr(subgraph.graph.output_node().args[0][1].meta["val"], flag)(),
            first_invocation,
        )

    def test_fake_tensor_same_accepts_identical_storage(self):
        with torch._subclasses.FakeTensorMode() as mode:
            value = mode.from_tensor(torch.randn(4))
            alias = aten.alias.default(value)
            first = aten.slice.Tensor(value, 0, 0, 2)
            shifted = aten.slice.Tensor(value, 0, 1, 3)
        storages = defaultdict(int, {get_storage(value): 2})
        self.assertTrue(_is_fake_tensor_same(value, alias, storages))
        self.assertFalse(_is_fake_tensor_same(first, shifted, storages))
        with mode:
            fresh = value.clone()
        self.assertFalse(
            _is_fake_tensor_same(
                value, fresh, defaultdict(int, {get_storage(value): 1})
            )
        )

    @parametrize("aliases_output", [False, True])
    def test_fake_tensor_same_checks_user_aliasing_without_execution(
        self, aliases_output
    ):
        graph = torch.fx.Graph()
        value = graph.placeholder("value")
        other = graph.placeholder("other")
        target = aten.alias.default if aliases_output else aten.add.Tensor
        args = (value,) if aliases_output else (value, other)
        graph.output(graph.call_function(target, args))
        with torch._subclasses.FakeTensorMode() as mode:
            value.meta["val"] = torch.empty(4, device="cpu")
            other.meta["val"] = torch.empty(4, device="cuda")
            fresh = value.meta["val"].clone()
        with V.set_fake_mode(mode):
            self.assertEqual(
                _is_fake_tensor_same(
                    fresh,
                    value.meta["val"],
                    defaultdict(int, {get_node_storage(value): 1}),
                    node=value,
                ),
                not aliases_output,
            )

    @parametrize("targeted", [False, True])
    def test_metadata_refresh_preserves_control_deps_mutation_storage(self, targeted):
        from torch._inductor.fx_passes.control_dependencies import (
            preserve_node_ordering,
        )

        def f(x):
            return aten.add_.Tensor(x.sin(), 1)

        inputs = (torch.randn(2, 2),)
        gm = make_fx(f, tracing_mode="fake")(*inputs)
        root = next(n for n in gm.graph.nodes if n.target is aten.sin.default)
        mutation = next(n for n in gm.graph.nodes if n.target is aten.add_.Tensor)
        preserve_node_ordering(gm.graph, {mutation: OrderedSet([root])})
        updater = FakeTensorUpdater(gm)
        self.assertIn(get_node_storage(root), get_mutated_storages(gm))
        root.target = aten.cos.default
        with V.set_fake_mode(self._get_faketensormode(gm)):
            if targeted:
                updater.incremental_update_from_nodes([root])
            else:
                updater.incremental_update()
        self.assertIn(get_node_storage(root), get_mutated_storages(gm))
        self._check_graph(gm, inputs, inputs[0].cos() + 1)

    def test_targeted_metadata_refresh_keeps_equivalent_shared_arguments(self):
        updater, roots, invocations, subgraph, _ = (
            self._build_graph_with_shared_subgraph(num_invocations=4)
        )
        with V.set_fake_mode(self._get_faketensormode(updater.gm)):
            updater.incremental_update()
            original = tuple(
                n.meta["val"] for n in subgraph.graph.find_nodes(op="placeholder")
            )
            roots[-1].target = aten.cos.default
            updated = updater.incremental_update_from_nodes([roots[-1]])
            self.assertEqual(set(updated), {roots[-1], invocations[-1]})
            for node, old in zip(
                subgraph.graph.find_nodes(op="placeholder"), original, strict=True
            ):
                self.assertIs(node.meta["val"], old)
            self.assertEqual(updater.incremental_update(), 0)

    def test_acknowledge_metadata_tracks_new_subgraph_name(self):
        updater, _, invocations, subgraph, values = (
            self._build_graph_with_shared_subgraph()
        )
        gm = updater.gm
        with V.set_fake_mode(self._get_faketensormode(gm)):
            updater.incremental_update()
            gm.shared_alias = subgraph
            with gm.graph.inserting_before(invocations[1]):
                alias = gm.graph.get_attr("shared_alias")
            invocations[1].update_arg(0, alias)
            updater.acknowledge_metadata([invocations[1]])
            root = next(
                n for n in subgraph.graph.nodes if n.target is aten.view.default
            )
            root.target = aten.neg.default
            root.args = (root.args[0],)
            subgraph.recompile()
            updated = updater.incremental_update_from_nodes([invocations[0]])
            self.assertTrue(all(invocation in updated for invocation in invocations))
            for invocation in invocations:
                self.assertNotEqual(
                    invocation.meta["val"][0].untyped_storage()._cdata,
                    get_node_storage(invocation.args[2]),
                )
            self.assertEqual(updater.incremental_update(), 0)
        self._check_graph(gm, values, tuple((-value.sin(), value) for value in values))

    @parametrize("targeted", [False, True])
    @parametrize("change", ["shape", "shared_stride"])
    def test_metadata_refresh_rejects_incompatible_subgraph_arguments(
        self, targeted, change
    ):
        updater, roots, _, _, _ = self._build_graph_with_shared_subgraph()
        targets = {
            "shape": aten.sum.default,
            "shared_stride": aten.t.default,
        }
        messages = {
            "shape": "other than striding",
            "shared_stride": "consistent values",
        }
        roots[0].target = targets[change]
        with (
            V.set_fake_mode(self._get_faketensormode(updater.gm)),
            self.assertRaisesRegex(AssertionError, messages[change]),
        ):
            if targeted:
                updater.incremental_update_from_nodes([roots[0]])
            else:
                updater.incremental_update()

    @parametrize("targeted", [False, True])
    def test_lowering_input_metadata_only_requires_selected_input(self, targeted):
        gm = make_fx(lambda x, y: x.sin().view(-1), tracing_mode="fake")(
            torch.randn(2, 2), torch.randn(2, 2)
        )
        updater = FakeTensorUpdater(gm)
        x, y = gm.graph.find_nodes(op="placeholder")
        root = next(n for n in gm.graph.nodes if n.target is aten.sin.default)
        view = next(n for n in gm.graph.nodes if n.target is aten.view.default)
        mode = self._get_faketensormode(gm)
        root.target = self._make_inductor_lowering_function(
            output_metadata_is_input="selected"
        )
        root.args = (y,)
        root.kwargs = {"selected": x}
        y.meta.clear()
        with V.set_fake_mode(mode):
            if targeted:
                updater.incremental_update_from_nodes([root])
            else:
                updater.incremental_update()
        self.assertEqual(get_node_storage(root), get_node_storage(x))
        self.assertEqual(get_node_storage(view), get_node_storage(x))

    @parametrize("targeted", [False, True])
    def test_lowering_input_metadata_rejects_missing_selected_input(self, targeted):
        gm = make_fx(lambda x: x.sin(), tracing_mode="fake")(torch.randn(2, 2))
        updater = FakeTensorUpdater(gm)
        x = next(iter(gm.graph.find_nodes(op="placeholder")))
        root = next(n for n in gm.graph.nodes if n.target is aten.sin.default)
        mode = self._get_faketensormode(gm)
        root.target = self._make_inductor_lowering_function(output_metadata_is_input=0)
        x.meta.clear()
        with (
            V.set_fake_mode(mode),
            self.assertRaisesRegex(RuntimeError, "pass-through.*unavailable"),
        ):
            if targeted:
                updater.incremental_update_from_nodes([root])
            else:
                updater.incremental_update()

    def test_targeted_metadata_refresh_subgraph_offset(self):
        x = torch.randn(4, 2)
        subgraph = make_fx(lambda a: (a.view(-1),), tracing_mode="fake")(x[:2])

        def f(x):
            value = x[:2]
            return torch.ops.higher_order.invoke_subgraph(subgraph, "offset", value)

        gm = make_fx(f, tracing_mode="fake")(x)
        updater = FakeTensorUpdater(gm)
        root = next(n for n in gm.graph.nodes if n.target is aten.slice.Tensor)
        root.update_arg(2, 1)
        root.update_arg(3, 3)
        with V.set_fake_mode(self._get_faketensormode(gm)):
            updater.incremental_update_from_nodes([root])
        nested = next(iter(updater.subgraph_updaters))
        for node in nested.graph.nodes:
            if isinstance(node.meta.get("val"), torch.Tensor):
                self.assertEqual(node.meta["val"].storage_offset(), 2)
        invocation = next(
            n
            for n in gm.graph.nodes
            if n.target is torch.ops.higher_order.invoke_subgraph
        )
        self.assertEqual(invocation.meta["val"][0].storage_offset(), 2)
        self._check_graph(gm, (x,), (x[1:3].view(-1),))

    def test_targeted_with_effects_unbacked_symbols(self):
        from torch._higher_order_ops.effects import with_effects

        def f(x, y):
            token = aten._make_dep_token.default()
            return with_effects(token, aten.nonzero.default, x)[1]

        gm = make_fx(f, tracing_mode="symbolic")(torch.ones(3), torch.ones(4))
        updater = FakeTensorUpdater(gm)
        wrapped = next(n for n in gm.graph.nodes if n.target is with_effects)
        original_bindings = wrapped.meta.get("unbacked_bindings")
        original_output = wrapped.meta["val"][1]
        wrapped.update_arg(2, list(gm.graph.find_nodes(op="placeholder"))[1])
        fake_mode = self._get_faketensormode(gm)
        with V.set_fake_mode(fake_mode):
            updated = updater.incremental_update_from_nodes([wrapped])
            refreshed_output = wrapped.meta["val"][1]
            self.assertIn(wrapped, updated)
            self.assertIsNot(refreshed_output, original_output)
            self.assertNotEqual(
                refreshed_output.shape[0].node.expr,
                original_output.shape[0].node.expr,
            )
            self.assertEqual(refreshed_output.shape[1], 1)
            self.assertEqual(updater.incremental_update(), 0)
        self.assertEqual(wrapped.meta.get("unbacked_bindings"), original_bindings)
        self.assertEqual(fake_mode.shape_env.pending_fresh_unbacked_symbols, [])
        gm.graph.lint()

    @parametrize("targeted", [False, True])
    def test_metadata_refresh_sparse_output(self, targeted):
        def f(values, sparse_indices, indices, updates):
            base = values + 1
            result = base.index_put((indices,), updates)
            return aten._sparse_coo_tensor_with_dims_and_tensors.default(
                1, 1, [4, 2], sparse_indices, result, layout=torch.sparse_coo
            )

        inputs = (
            torch.arange(6, dtype=torch.float32).reshape(3, 2),
            torch.tensor([[0, 1, 3]]),
            torch.tensor([1]),
            torch.full((1, 2), 10.0),
        )
        gm = make_fx(f, tracing_mode="fake")(*inputs)
        updater = FakeTensorUpdater(gm)
        root = next(n for n in gm.graph.nodes if n.target is aten.index_put.default)
        sparse = next(
            n
            for n in gm.graph.nodes
            if n.target is aten._sparse_coo_tensor_with_dims_and_tensors.default
        )
        original_sparse = sparse.meta["val"]
        self.assertFalse(torch._C._has_storage(sparse.meta["val"]))
        root.target = aten.index_put_.default
        with V.set_fake_mode(self._get_faketensormode(gm)):
            if targeted:
                updater.incremental_update_from_nodes([root])
            else:
                updater.incremental_update()
        self.assertEqual(get_node_storage(root), get_node_storage(root.args[0]))
        self.assertIsNot(sparse.meta["val"], original_sparse)
        self.assertEqual(sparse.meta["val"].layout, torch.sparse_coo)
        self._check_graph(gm, inputs, f(*inputs))

    def _add_delete_nodes_test(
        self, graph: torch.fx.GraphModule, *, shuffle_subgraphs: bool = True
    ) -> None:
        updater = FakeTensorUpdater(graph)
        fake_mode = self._get_faketensormode(graph)

        for gm, fn in self._get_call_function_nodes(graph):
            fake_outputs = get_fake(fn, gm)
            self.assertIsNot(fake_outputs, fn, msg="No fake outputs for node!")

            # Since we're testing changes in subgraphs, we've explicitly disallowed
            # changes other than striding to anything input to a subgraph.  With
            # cascading changes, cloning is the most straightforward approach to ensure
            # that constraint is met.
            clone_function = (
                torch._foreach_clone if isinstance(fake_outputs, tuple) else torch.clone
            )
            with gm.graph.inserting_after(fn):
                # When tests use input tensors with dim == 4, shuffle striding order to
                # test that updating subgraphs handles striding changes.
                should_shuffle_strides = "val" in fn.meta and (
                    (
                        isinstance(fn.meta["val"], tuple)
                        and all(len(v.size()) == 4 for v in fn.meta["val"])
                    )
                    or len(fn.meta["val"].size()) == 4
                )
                if should_shuffle_strides and (gm is graph or shuffle_subgraphs):
                    cloned_node = gm.graph.call_function(
                        clone_function, (fn,), {"memory_format": torch.channels_last}
                    )
                else:
                    cloned_node = gm.graph.call_function(clone_function, (fn,))
            fn.replace_all_uses_with(cloned_node, lambda n: n != cloned_node)
            gm.recompile()

            with V.set_fake_mode(fake_mode):
                clone_num_updated = updater.incremental_update()
                self.assertEqual(updater.incremental_update(), 0)

            # Rewired users may retain valid metadata; only the new clone is
            # guaranteed to need an update.
            self.assertGreaterEqual(clone_num_updated, 1)

            cloned_node.replace_all_uses_with(fn)
            gm.graph.erase_node(cloned_node)
            gm.recompile()
            with V.set_fake_mode(fake_mode):
                updater.incremental_update()
                self.assertEqual(updater.incremental_update(), 0)

    def test_hop_implicit_subgraph_inputs(self):
        def fn(x: torch.Tensor) -> torch.Tensor:
            return torch.cond(torch.sum(x) < 0, torch.sin, torch.cos, (x,))

        # Use 4-D tensor so that we can test re-striding with channels_last.
        a = torch.randn((8, 4, 2, 1))
        graph = self._get_graph(fn, a)
        # Cond requires compatible output layouts in both branches. Reshuffle
        # their common outer input rather than just one branch's output.
        self._add_delete_nodes_test(graph, shuffle_subgraphs=False)

    def test_hop_subgraph_inputs(self):
        @torch.compiler.nested_compile_region
        def nested_section_inner(a: torch.Tensor) -> torch.Tensor:
            return torch.sin(a)

        @torch.compiler.nested_compile_region
        def nested_section_outer(
            a: torch.Tensor, b: torch.Tensor
        ) -> tuple[torch.Tensor, ...]:
            return nested_section_inner(nested_section_inner(a)), nested_section_inner(
                b
            )

        def fn(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            x, y = nested_section_outer(a, b)
            return x + y

        # Use 4-D tensor so that we can test re-striding with channels_last.
        a = torch.randint(0, (1 << 16), (8, 4, 2, 1), dtype=torch.int32)
        b = torch.randint(0, (1 << 16), (8, 4, 2, 1), dtype=torch.int32)
        graph = self._get_graph(fn, a, b)
        self._add_delete_nodes_test(graph)

    def test_flex_attention_backward_updates_subgraph_inputs(self):
        with torch._subclasses.FakeTensorMode() as mode:
            query = mode.from_tensor(torch.randn(2, 2, 4, 8))
            logsumexp = mode.from_tensor(torch.randn(2, 2, 4))
            score = query.new_zeros(())
            index = query.new_zeros((), dtype=torch.int)
            grad = query.new_zeros(())
            score_buffer = mode.from_tensor(torch.randn(2, 3, 4, 5).contiguous())
            restrided_score_buffer = mode.from_tensor(
                torch.randn(2, 3, 5, 4).permute(0, 1, 3, 2)
            )
            mask_buffer = mode.from_tensor(torch.randn(2, 3, 4, 5))
            restrided_mask_buffer = mode.from_tensor(
                torch.randn(2, 3, 5, 4).permute(0, 1, 3, 2)
            )

            def fw(score, b, h, q_idx, kv_idx, score_buffer):
                return score + score_buffer[0, 0, 0, 0]

            def joint(score, b, h, q_idx, kv_idx, grad, score_buffer):
                return grad, None, None, None, None, score_buffer

            def mask(b, h, q_idx, kv_idx, mask_buffer):
                return mask_buffer[0, 0, 0, 0] > 0

            fw_subgraph = make_fx(fw, tracing_mode="fake")(
                score, index, index, index, index, score_buffer
            )
            joint_subgraph = make_fx(joint, tracing_mode="fake")(
                score, index, index, index, index, grad, score_buffer
            )
            mask_subgraph = make_fx(mask, tracing_mode="fake")(
                index, index, index, index, mask_buffer
            )

            def flex_backward(
                query,
                logsumexp,
                score_buffer,
                restrided_score_buffer,
                mask_buffer,
                restrided_mask_buffer,
            ):
                return torch.ops.higher_order.flex_attention_backward(
                    query,
                    query,
                    query,
                    query,
                    logsumexp,
                    query,
                    None,
                    fw_subgraph,
                    joint_subgraph,
                    (mask_subgraph,),
                    1.0,
                    {},
                    (score_buffer,),
                    (mask_buffer,),
                )

            gm = make_fx(flex_backward, tracing_mode="fake")(
                query,
                logsumexp,
                score_buffer,
                restrided_score_buffer,
                mask_buffer,
                restrided_mask_buffer,
            )
            flex_backward_node = next(
                node
                for node in gm.graph.nodes
                if node.target is torch.ops.higher_order.flex_attention_backward
            )
            placeholders = {
                node.target: node for node in gm.graph.find_nodes(op="placeholder")
            }
            score_buffer_node = placeholders["score_buffer_1"]
            restrided_score_buffer_node = placeholders["restrided_score_buffer_1"]
            mask_buffer_node = placeholders["mask_buffer_1"]
            restrided_mask_buffer_node = placeholders["restrided_mask_buffer_1"]
            fw_subgraph = get_fake(flex_backward_node.args[7], gm)
            joint_subgraph = get_fake(flex_backward_node.args[8], gm)
            mask_subgraph = get_fake(flex_backward_node.args[9][-1], gm)
            fw_placeholders = list(fw_subgraph.graph.find_nodes(op="placeholder"))
            joint_placeholders = list(joint_subgraph.graph.find_nodes(op="placeholder"))
            mask_placeholders = list(mask_subgraph.graph.find_nodes(op="placeholder"))

            updater = FakeTensorUpdater(gm)
            flex_backward_args = list(flex_backward_node.args)
            self.assertEqual(flex_backward_args[12], (score_buffer_node,))
            self.assertEqual(flex_backward_args[13], (mask_buffer_node,))
            flex_backward_args[12] = (restrided_score_buffer_node,)
            flex_backward_args[13] = (restrided_mask_buffer_node,)
            flex_backward_node.args = tuple(flex_backward_args)

            with V.set_fake_mode(mode):
                updater.incremental_update()

        self.assertIs(
            fw_placeholders[-1].meta["val"], restrided_score_buffer_node.meta["val"]
        )
        self.assertIs(
            joint_placeholders[-1].meta["val"], restrided_score_buffer_node.meta["val"]
        )
        self.assertIs(
            mask_placeholders[-1].meta["val"], restrided_mask_buffer_node.meta["val"]
        )

    def test_reorder_nodes(self):
        def fn(*args: torch.Tensor) -> torch.Tensor:
            ret = torch.ones_like(args[0])
            for a in args:
                ret = a * ret
            return ret

        a = torch.rand((8,))
        b = torch.rand((8, 8))
        c = torch.rand((8, 8, 8))
        d = torch.rand((8, 8, 8, 8))
        graph = self._get_graph(fn, a, b, c, d)
        updater = FakeTensorUpdater(graph)

        reversed_placeholders: list[torch.fx.Node] = list(
            reversed(graph.graph.find_nodes(op="placeholder"))
        )
        mul_nodes: list[torch.fx.Node] = graph.graph.find_nodes(
            op="call_function", target=aten.mul.Tensor
        )
        for p, m in zip(reversed_placeholders, mul_nodes, strict=True):
            # The argument tensor is always at index zero.
            m.replace_input_with(m.all_input_nodes[0], p)

        with V.set_fake_mode(self._get_faketensormode(graph)):
            num_updated = updater.incremental_update()

        self.assertEqual(num_updated, 4)
        # With reversed multiplication order, all the mul_nodes should output 4-D
        # tensors.
        for m in mul_nodes:
            self.assertEqual(len(m.meta["val"].size()), 4)

    def test_fake_tensor_same_recursion(self):
        l = [1, 2, 3]
        l.append(l)
        m = [4, 5, 6, l]
        # If recursion is broken, we'll get a recursion error here.
        self.assertTrue(_is_fake_tensor_same(l, l, {}))
        self.assertFalse(_is_fake_tensor_same(l, m, {}))

    def test_unchanged_inductor_lowering_node_is_ignored(self):
        gm, x, y, neg, lowered = self._build_graph_with_inductor_lowering_node()

        with torch._subclasses.FakeTensorMode() as mode, torch.no_grad():
            x.meta["val"] = mode.from_tensor(torch.randn(2, 3))
            y.meta["val"] = mode.from_tensor(torch.randn(4, 5))
            neg.meta["val"] = aten.neg.default(x.meta["val"])
            lowered.meta["val"] = neg.meta["val"]

            updater = FakeTensorUpdater(gm)
            with V.set_fake_mode(mode):
                num_updated = updater.incremental_update()

        self.assertEqual(num_updated, 0)
        self.assertEqual(tuple(lowered.meta["val"].shape), (2, 3))

    def test_changed_node_back_to_previous_hash_updates_metadata(self):
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        y = graph.placeholder("y")
        neg = graph.call_function(aten.neg.default, (x,))
        graph.output(neg)
        gm = torch.fx.GraphModule({}, graph)

        with torch._subclasses.FakeTensorMode() as mode, torch.no_grad():
            x.meta["val"] = mode.from_tensor(torch.randn(2, 3))
            y.meta["val"] = mode.from_tensor(torch.randn(4, 5))
            neg.meta["val"] = aten.neg.default(x.meta["val"])

            updater = FakeTensorUpdater(gm)
            neg.args = (y,)
            with V.set_fake_mode(mode):
                num_updated = updater.incremental_update()
            self.assertEqual(num_updated, 1)
            self.assertEqual(tuple(neg.meta["val"].shape), (4, 5))

            neg.args = (x,)
            with V.set_fake_mode(mode):
                num_updated = updater.incremental_update()

        self.assertEqual(num_updated, 1)
        self.assertEqual(tuple(neg.meta["val"].shape), (2, 3))

    def test_new_inductor_lowering_node_with_metadata_is_ignored(self):
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        neg = graph.call_function(aten.neg.default, (x,))
        output = graph.output(neg)
        gm = torch.fx.GraphModule({}, graph)

        with torch._subclasses.FakeTensorMode() as mode, torch.no_grad():
            x.meta["val"] = mode.from_tensor(torch.randn(2, 3))
            neg.meta["val"] = aten.neg.default(x.meta["val"])

            updater = FakeTensorUpdater(gm)
            with graph.inserting_before(output):
                lowered = graph.call_function(
                    self._make_inductor_lowering_function(), (neg,)
                )
            lowered.meta["val"] = neg.meta["val"]
            output.args = (lowered,)

            with V.set_fake_mode(mode):
                num_updated = updater.incremental_update()

        self.assertEqual(num_updated, 0)
        self.assertEqual(tuple(lowered.meta["val"].shape), (2, 3))

    def test_marked_inductor_lowering_node_ignores_storage_only_dependency_change(
        self,
    ):
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        y = graph.placeholder("y")
        neg = graph.call_function(aten.neg.default, (x,))
        lowered = graph.call_function(
            self._make_inductor_lowering_function(
                output_metadata_ignores_input_storage=True
            ),
            (neg,),
        )
        graph.output(lowered)
        gm = torch.fx.GraphModule({}, graph)

        with torch._subclasses.FakeTensorMode() as mode, torch.no_grad():
            x.meta["val"] = mode.from_tensor(torch.randn(2, 3))
            y.meta["val"] = mode.from_tensor(torch.randn(2, 3))
            neg.meta["val"] = aten.neg.default(x.meta["val"])
            lowered.meta["val"] = neg.meta["val"]

            updater = FakeTensorUpdater(gm)
            neg.args = (y,)

            with V.set_fake_mode(mode):
                num_updated = updater.incremental_update()

        self.assertEqual(num_updated, 1)
        self.assertEqual(tuple(neg.meta["val"].shape), (2, 3))
        self.assertEqual(tuple(lowered.meta["val"].shape), (2, 3))

    def test_marked_inductor_lowering_node_ignores_storage_only_kwarg_change(self):
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        y = graph.placeholder("y")
        neg = graph.call_function(aten.neg.default, (x,))
        lowered = graph.call_function(
            self._make_inductor_lowering_function(
                output_metadata_ignores_input_storage=True
            ),
            (),
            {"other": neg},
        )
        graph.output(lowered)
        gm = torch.fx.GraphModule({}, graph)

        with torch._subclasses.FakeTensorMode() as mode, torch.no_grad():
            x.meta["val"] = mode.from_tensor(torch.randn(2, 3))
            y.meta["val"] = mode.from_tensor(torch.randn(2, 3))
            neg.meta["val"] = aten.neg.default(x.meta["val"])
            lowered.meta["val"] = neg.meta["val"]

            updater = FakeTensorUpdater(gm)
            neg.args = (y,)

            with V.set_fake_mode(mode):
                num_updated = updater.incremental_update()

        self.assertEqual(num_updated, 1)
        self.assertEqual(tuple(neg.meta["val"].shape), (2, 3))
        self.assertEqual(tuple(lowered.meta["val"].shape), (2, 3))

    def test_pass_through_inductor_lowering_node_updates_from_input_metadata(self):
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        y = graph.placeholder("y")
        neg = graph.call_function(aten.neg.default, (x,))
        lowered = graph.call_function(
            self._make_inductor_lowering_function(
                output_metadata_ignores_input_storage=True,
                output_metadata_is_input="input_",
            ),
            (),
            {"input_": neg},
        )
        graph.output(lowered)
        gm = torch.fx.GraphModule({}, graph)

        with torch._subclasses.FakeTensorMode() as mode, torch.no_grad():
            x.meta["val"] = mode.from_tensor(torch.randn(2, 3))
            y.meta["val"] = mode.from_tensor(torch.randn(4, 5))
            neg.meta["val"] = aten.neg.default(x.meta["val"])
            lowered.meta["val"] = neg.meta["val"]

            updater = FakeTensorUpdater(gm)
            neg.args = (y,)

            with V.set_fake_mode(mode):
                num_updated = updater.incremental_update()

        self.assertEqual(num_updated, 2)
        self.assertEqual(tuple(neg.meta["val"].shape), (4, 5))
        self.assertEqual(tuple(lowered.meta["val"].shape), (4, 5))

    def test_inductor_lowering_node_metadata_fn_updates_direct_arg_change(self):
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        y = graph.placeholder("y")
        lowered = graph.call_function(
            self._make_inductor_lowering_function(
                output_metadata_fn=lambda input_, shape: aten.reshape.default(
                    input_, shape
                )
            ),
            (x, (6,)),
        )
        graph.output(lowered)
        gm = torch.fx.GraphModule({}, graph)

        with torch._subclasses.FakeTensorMode() as mode, torch.no_grad():
            x.meta["val"] = mode.from_tensor(torch.randn(2, 3))
            y.meta["val"] = mode.from_tensor(torch.randn(4, 5))
            lowered.meta["val"] = aten.reshape.default(x.meta["val"], (6,))

            updater = FakeTensorUpdater(gm)
            lowered.args = (y, (20,))

            with V.set_fake_mode(mode):
                num_updated = updater.incremental_update()

        self.assertEqual(num_updated, 1)
        self.assertEqual(tuple(lowered.meta["val"].shape), (20,))

    def test_inductor_lowering_node_metadata_fn_preserves_view_aliasing(self):
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        y = graph.placeholder("y")
        lowered = graph.call_function(
            self._make_inductor_lowering_function(
                output_metadata_ignores_input_storage=False,
                output_metadata_fn=lambda input_, shape: aten.reshape.default(
                    input_, shape
                ),
            ),
            (x, (6,)),
        )
        graph.output(lowered)
        gm = torch.fx.GraphModule({}, graph)

        with torch._subclasses.FakeTensorMode() as mode, torch.no_grad():
            x.meta["val"] = mode.from_tensor(torch.randn(2, 3))
            y.meta["val"] = mode.from_tensor(torch.randn(2, 3))
            lowered.meta["val"] = aten.reshape.default(x.meta["val"], (6,))

            updater = FakeTensorUpdater(gm)
            lowered.args = (y, (6,))

            with V.set_fake_mode(mode):
                num_updated = updater.incremental_update()

        self.assertEqual(num_updated, 1)
        self.assertEqual(tuple(lowered.meta["val"].shape), (6,))
        self.assertEqual(
            lowered.meta["val"].untyped_storage()._cdata,
            y.meta["val"].untyped_storage()._cdata,
        )

    def test_pass_through_inductor_lowering_node_rejects_missing_input_metadata(
        self,
    ):
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        neg = graph.call_function(aten.neg.default, (x,))
        lowered = graph.call_function(
            self._make_inductor_lowering_function(
                output_metadata_ignores_input_storage=True,
                output_metadata_is_input="input_",
            ),
            (),
            {"input_": neg},
        )
        graph.output(lowered)
        gm = torch.fx.GraphModule({}, graph)

        with torch._subclasses.FakeTensorMode() as mode, torch.no_grad():
            x.meta["val"] = mode.from_tensor(torch.randn(2, 3))
            neg.meta["val"] = aten.neg.default(x.meta["val"])
            lowered.meta["val"] = neg.meta["val"]

            updater = FakeTensorUpdater(gm)
            del x.meta["val"]
            lowered.kwargs = {"input_": x}

            with self.assertRaisesRegex(RuntimeError, "metadata is unavailable"):
                with V.set_fake_mode(mode):
                    updater.incremental_update()

        self.assertEqual(tuple(lowered.meta["val"].shape), (2, 3))

    def test_unmarked_inductor_lowering_node_rejects_storage_only_dependency_change(
        self,
    ):
        gm, x, y, neg, lowered = self._build_graph_with_inductor_lowering_node()

        with torch._subclasses.FakeTensorMode() as mode, torch.no_grad():
            x.meta["val"] = mode.from_tensor(torch.randn(2, 3))
            y.meta["val"] = mode.from_tensor(torch.randn(2, 3))
            neg.meta["val"] = aten.neg.default(x.meta["val"])
            lowered.meta["val"] = neg.meta["val"]

            updater = FakeTensorUpdater(gm)
            neg.args = (y,)

            with self.assertRaisesRegex(RuntimeError, "changed dependency"):
                with V.set_fake_mode(mode):
                    updater.incremental_update()

    def test_marked_inductor_lowering_node_rejects_dtype_dependency_change(self):
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        y = graph.placeholder("y")
        neg = graph.call_function(aten.neg.default, (x,))
        lowered = graph.call_function(
            self._make_inductor_lowering_function(
                output_metadata_ignores_input_storage=True
            ),
            (neg,),
        )
        graph.output(lowered)
        gm = torch.fx.GraphModule({}, graph)

        with torch._subclasses.FakeTensorMode() as mode, torch.no_grad():
            x.meta["val"] = mode.from_tensor(torch.randn(2, 3, dtype=torch.float32))
            y.meta["val"] = mode.from_tensor(torch.randn(2, 3, dtype=torch.float64))
            neg.meta["val"] = aten.neg.default(x.meta["val"])
            lowered.meta["val"] = neg.meta["val"]

            updater = FakeTensorUpdater(gm)
            neg.args = (y,)

            with self.assertRaisesRegex(RuntimeError, "changed dependency"):
                with V.set_fake_mode(mode):
                    updater.incremental_update()

    def test_new_inductor_lowering_node_with_changed_dependency_raises(self):
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        y = graph.placeholder("y")
        neg = graph.call_function(aten.neg.default, (x,))
        output = graph.output(neg)
        gm = torch.fx.GraphModule({}, graph)

        with torch._subclasses.FakeTensorMode() as mode, torch.no_grad():
            x.meta["val"] = mode.from_tensor(torch.randn(2, 3))
            y.meta["val"] = mode.from_tensor(torch.randn(4, 5))
            neg.meta["val"] = aten.neg.default(x.meta["val"])

            updater = FakeTensorUpdater(gm)
            with graph.inserting_before(output):
                lowered = graph.call_function(
                    self._make_inductor_lowering_function(), (neg,)
                )
            lowered.meta["val"] = neg.meta["val"]
            output.args = (lowered,)
            neg.args = (y,)

            with self.assertRaisesRegex(RuntimeError, "changed dependency"):
                with V.set_fake_mode(mode):
                    updater.incremental_update()

        self.assertEqual(tuple(neg.meta["val"].shape), (4, 5))
        self.assertEqual(tuple(lowered.meta["val"].shape), (2, 3))

    def test_new_inductor_lowering_node_without_metadata_raises(self):
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        neg = graph.call_function(aten.neg.default, (x,))
        output = graph.output(neg)
        gm = torch.fx.GraphModule({}, graph)

        with torch._subclasses.FakeTensorMode() as mode, torch.no_grad():
            x.meta["val"] = mode.from_tensor(torch.randn(2, 3))
            neg.meta["val"] = aten.neg.default(x.meta["val"])

            updater = FakeTensorUpdater(gm)
            with graph.inserting_before(output):
                lowered = graph.call_function(
                    self._make_inductor_lowering_function(), (neg,)
                )
            output.args = (lowered,)

            with self.assertRaisesRegex(RuntimeError, "already carry fake metadata"):
                with V.set_fake_mode(mode):
                    updater.incremental_update()

    def test_changed_inductor_lowering_node_raises_before_stale_metadata(self):
        gm, x, y, neg, lowered = self._build_graph_with_inductor_lowering_node()

        with torch._subclasses.FakeTensorMode() as mode, torch.no_grad():
            x.meta["val"] = mode.from_tensor(torch.randn(2, 3))
            y.meta["val"] = mode.from_tensor(torch.randn(4, 5))
            neg.meta["val"] = aten.neg.default(x.meta["val"])
            lowered.meta["val"] = neg.meta["val"]

            updater = FakeTensorUpdater(gm)
            with gm.graph.inserting_before(lowered):
                neg_replacement = gm.graph.call_function(aten.neg.default, (y,))
            lowered.args = (neg_replacement,)

            with self.assertRaisesRegex(
                RuntimeError,
                "_inductor_lowering_function nodes",
            ):
                with V.set_fake_mode(mode):
                    updater.incremental_update()

        self.assertEqual(tuple(neg_replacement.meta["val"].shape), (4, 5))
        self.assertEqual(tuple(lowered.meta["val"].shape), (2, 3))


# Stand-in for any exception that is not TritonUnavailableError and must not
# escape has_triton() for a sub-capable device. (The real GPUTooOldForTriton
# is a RuntimeError subclass; this one deliberately is not, so an escape
# cannot be mistaken for anything has_triton() legitimately catches.)
class _GPUTooOldForTriton(Exception):
    pass


def _make_triton_interface(*, available=True, capable=True, raise_exc=None):
    class _FakeInterface(DeviceInterface):
        @staticmethod
        def is_available() -> bool:
            return available

        @staticmethod
        def is_triton_capable(device=None) -> bool:
            return capable

        @classmethod
        def raise_if_triton_unavailable(cls, device=None) -> None:
            if raise_exc is not None:
                raise raise_exc

    raised = type(raise_exc).__name__ if raise_exc is not None else "none"
    _FakeInterface.__name__ = (
        f"_FakeInterface(available={available}, capable={capable}, raised={raised})"
    )
    return _FakeInterface


class TestHasTriton(TestCase):
    def tearDown(self):
        triton_utils.has_triton.cache_clear()
        super().tearDown()

    def _run(
        self,
        registered,
        *,
        has_package=True,
        detection_disabled=False,
        include_cpu=False,
    ):
        with (
            mock.patch.object(
                triton_utils, "has_triton_package", return_value=has_package
            ),
            inductor_config.patch(triton_disable_device_detection=detection_disabled),
            mock.patch(
                "torch._dynamo.device_interface.get_registered_device_interfaces",
                return_value=registered,
            ),
        ):
            triton_utils.has_triton.cache_clear()
            # Exercise the public default when CPU is not requested.
            if include_cpu:
                return triton_utils.has_triton(include_cpu=True)
            return triton_utils.has_triton()

    def test_no_triton_package(self):
        result = self._run([("fake", _make_triton_interface())], has_package=False)
        self.assertFalse(result)

    def test_detection_disabled(self):
        result = self._run(
            [("fake", _make_triton_interface())], detection_disabled=True
        )
        self.assertFalse(result)

    def test_capable_available_backend_built(self):
        self.assertTrue(self._run([("fake", _make_triton_interface())]))

    def test_device_not_available(self):
        self.assertFalse(self._run([("fake", _make_triton_interface(available=False))]))

    def test_device_not_triton_capable(self):
        self.assertFalse(self._run([("fake", _make_triton_interface(capable=False))]))

    def test_backend_missing_is_swallowed(self):
        iface = _make_triton_interface(
            raise_exc=TritonUnavailableError("backend not built")
        )
        self.assertFalse(self._run([("fake", iface)]))

    def test_unexpected_runtime_error_propagates(self):
        # A generic RuntimeError is NOT the "no triton backend" signal, so it
        # must surface instead of being silently treated as "no triton".
        iface = _make_triton_interface(raise_exc=RuntimeError("something else broke"))
        with self.assertRaisesRegex(RuntimeError, "something else broke"):
            self._run([("fake", iface)])

    def test_indexed_device_name_skipped(self):
        # "fake:0" is available+capable but must be skipped as an indexed alias.
        self.assertFalse(self._run([("fake:0", _make_triton_interface())]))

    def test_cpu_ignored_by_default_and_included_when_requested(self):
        registered = [("cpu", _make_triton_interface())]
        self.assertFalse(self._run(registered))
        self.assertTrue(self._run(registered, include_cpu=True))

    def test_first_working_device_wins(self):
        registered = [
            ("bad", _make_triton_interface(capable=False)),
            ("good", _make_triton_interface()),
        ]
        self.assertTrue(self._run(registered))

    def test_capability_gate_precedes_backend_probe(self):
        # A sub-capable device whose backend probe would throw a NON-RuntimeError.
        # The capability gate must short-circuit before the probe is ever called;
        # if the ordering regresses, _GPUTooOldForTriton escapes instead of False.
        iface = _make_triton_interface(capable=False, raise_exc=_GPUTooOldForTriton())
        self.assertFalse(self._run([("fake", iface)]))

    def test_has_triton_accepts_zero_arg_override(self):
        # The process-wide gate calls the probes with no arguments, so an
        # override that takes none keeps working through it.
        class _ZeroArg(DeviceInterface):
            @staticmethod
            def is_available() -> bool:
                return True

            @staticmethod
            def is_triton_capable() -> bool:
                return True

            @staticmethod
            def raise_if_triton_unavailable() -> None:
                return None

        self.assertTrue(self._run([("fake", _ZeroArg)]))

    def _run_for_device(
        self,
        device,
        interface,
        *,
        has_package=True,
        detection_disabled=False,
    ):
        # has_triton_for_device resolves the interface by device type and reads
        # the package/config gates live; a mock lookup keeps the global device
        # interface registry untouched.
        with (
            mock.patch.object(
                triton_utils, "has_triton_package", return_value=has_package
            ),
            inductor_config.patch(triton_disable_device_detection=detection_disabled),
            mock.patch.object(di, "get_interface_for_device", return_value=interface),
        ):
            return triton_utils.has_triton_for_device(device)

    def test_has_triton_for_device_registry_contract(self):
        # The scoped conjunction: device available + per-device capable +
        # backend built; package/config gates re-read per call; cpu, names
        # torch.device cannot parse, and unregistered types are False.
        ready = _make_triton_interface()
        _TOO_OLD = _GPUTooOldForTriton()
        self.assertFalse(self._run_for_device("hpu", ready, has_package=False))
        self.assertTrue(self._run_for_device("hpu", ready))
        for iface, expected in (
            (_make_triton_interface(available=False), False),
            (_make_triton_interface(capable=False), False),
            (
                _make_triton_interface(
                    raise_exc=TritonUnavailableError("backend not built")
                ),
                False,
            ),
            # The capability gate answers before the backend probe runs, so a
            # non-TritonUnavailableError from the probe never escapes.
            (_make_triton_interface(capable=False, raise_exc=_TOO_OLD), False),
            (ready, True),
        ):
            with self.subTest(interface=iface.__name__):
                self.assertEqual(self._run_for_device("hpu", iface), expected)
        self.assertFalse(self._run_for_device("hpu", ready, detection_disabled=True))
        self.assertTrue(self._run_for_device("hpu", ready))
        self.assertFalse(self._run_for_device("cpu", ready))
        self.assertFalse(self._run_for_device("nosuchdevice", ready))
        # A parseable type no backend registers resolves to no interface.
        with mock.patch.object(triton_utils, "has_triton_package", return_value=True):
            self.assertFalse(triton_utils.has_triton_for_device("vulkan:0"))

    def test_has_triton_for_device_is_index_aware(self):
        # The probes receive the operand's full device, index included: :0 and
        # :1 get different answers and nothing is asked about the current device.
        received = []

        class _PerIndex(DeviceInterface):
            @staticmethod
            def is_available() -> bool:
                return True

            @staticmethod
            def is_triton_capable(device=None) -> bool:
                received.append(device)
                index = device.index if isinstance(device, torch.device) else None
                return index == 1

            @staticmethod
            def raise_if_triton_unavailable(device=None) -> None:
                return None

        self.assertFalse(self._run_for_device("hpu:0", _PerIndex))
        self.assertTrue(self._run_for_device("hpu:1", _PerIndex))
        self.assertEqual(received, [torch.device("hpu:0"), torch.device("hpu:1")])

    def test_has_triton_for_device_rejects_out_of_range_index(self):
        # An operand naming a device this host doesn't have (a fake or
        # exported graph on cuda:3 with two GPUs) is resolved against
        # device_count before any probe runs: the answer is False, not the
        # IndexError from indexing that host's per-index properties list.
        probed = []

        class _TwoGpu(DeviceInterface):
            @staticmethod
            def is_available() -> bool:
                return True

            @staticmethod
            def device_count() -> int:
                return 2

            @staticmethod
            def is_triton_capable(device=None) -> bool:
                probed.append(device)
                return [True, True][device.index]

            @staticmethod
            def raise_if_triton_unavailable(device=None) -> None:
                return None

        # In range: the full device reaches the probe, index preserved.
        self.assertTrue(self._run_for_device("hpu:1", _TwoGpu))
        self.assertEqual(probed, [torch.device("hpu:1")])
        # Out of range: device_count answers it before the probe runs.
        probed.clear()
        self.assertFalse(self._run_for_device("hpu:3", _TwoGpu))
        self.assertEqual(probed, [])

    def test_has_triton_for_device_propagates_probe_errors_after_validation(
        self,
    ):
        # Once device_count has validated the index, an error a probe still
        # raises (e.g. the device vanished mid-decision) is a real fault and
        # propagates: only the out-of-range answer may come without a probe.
        class _CapableFaulty(DeviceInterface):
            @staticmethod
            def is_available() -> bool:
                return True

            @staticmethod
            def device_count() -> int:
                return 100

            @staticmethod
            def is_triton_capable(device=None) -> bool:
                raise IndexError("no such device")

            @staticmethod
            def raise_if_triton_unavailable(device=None) -> None:
                return None

        class _BackendFaulty(DeviceInterface):
            @staticmethod
            def is_available() -> bool:
                return True

            @staticmethod
            def device_count() -> int:
                return 100

            @staticmethod
            def is_triton_capable(device=None) -> bool:
                return True

            @staticmethod
            def raise_if_triton_unavailable(device=None) -> None:
                raise RuntimeError("driver is on fire")

        for iface, exc in (
            (_CapableFaulty, IndexError),
            (_BackendFaulty, RuntimeError),
        ):
            with self.subTest(interface=iface.__name__, exc=exc.__name__):
                with self.assertRaises(exc):
                    self._run_for_device("hpu:5", iface)

    def test_has_triton_for_device_falls_through_without_device_count(self):
        # An interface declaring no count (base DeviceInterface.device_count
        # raises NotImplementedError) gets no pre-check: the full device,
        # index included, reaches the probes and they answer.
        received = []

        class _NoCount(DeviceInterface):
            @staticmethod
            def is_available() -> bool:
                return True

            @staticmethod
            def is_triton_capable(device=None) -> bool:
                received.append(device)
                return True

            @staticmethod
            def raise_if_triton_unavailable(device=None) -> None:
                return None

        self.assertTrue(self._run_for_device("hpu:7", _NoCount))
        self.assertEqual(received, [torch.device("hpu:7")])

    def test_has_triton_for_device_propagates_body_typeerror(self):
        # A TypeError raised inside a device-taking probe's body is a real bug
        # in the backend and must surface to the caller.
        class _DeviceTakingBodyBug(DeviceInterface):
            @staticmethod
            def is_available() -> bool:
                return True

            @staticmethod
            def is_triton_capable(device=None) -> bool:
                if device is not None:
                    raise TypeError("bad index arithmetic inside the probe body")
                return True

            @staticmethod
            def raise_if_triton_unavailable(device=None) -> None:
                return None

        with self.assertRaises(TypeError):
            self._run_for_device("hpu:1", _DeviceTakingBodyBug)

    def test_has_triton_for_device_kwargs_interface_fails_loudly(self):
        # The probes are called positionally, per the DeviceInterface contract;
        # an override that only takes **kwargs ignores it and must raise rather
        # than silently answer about the current device.
        class _VarKeyword(DeviceInterface):
            @staticmethod
            def is_available() -> bool:
                return True

            @staticmethod
            def is_triton_capable(**kwargs) -> bool:
                return True

            @staticmethod
            def raise_if_triton_unavailable(**kwargs) -> None:
                return None

        with self.assertRaises(TypeError):
            self._run_for_device("hpu:1", _VarKeyword)

    def test_has_triton_for_device_zero_arg_override_fails_loudly(self):
        # The asymmetry is the contract: has_triton() calls the probes with no
        # arguments, a concrete device is passed positionally. An override
        # taking no arguments therefore fails loudly for one device instead of
        # silently answering about the process's current device.
        class _ZeroArg(DeviceInterface):
            @staticmethod
            def is_available() -> bool:
                return True

            @staticmethod
            def is_triton_capable() -> bool:
                return True

            @staticmethod
            def raise_if_triton_unavailable() -> None:
                return None

        with self.assertRaises(TypeError):
            self._run_for_device("hpu:1", _ZeroArg)

    def test_has_triton_cache_clear_reprobes_every_interface(self):
        # has_triton() holds the only cache on its path: clearing it alone
        # re-evaluates every interface through the uncached per-interface rule.
        class _Toggling(DeviceInterface):
            answers = {"capable": True}

            @staticmethod
            def is_available() -> bool:
                return True

            @staticmethod
            def is_triton_capable(device=None) -> bool:
                return _Toggling.answers["capable"]

            @staticmethod
            def raise_if_triton_unavailable(device=None) -> None:
                return None

        with (
            mock.patch.object(triton_utils, "has_triton_package", return_value=True),
            mock.patch(
                "torch._dynamo.device_interface.get_registered_device_interfaces",
                return_value=[("fake", _Toggling)],
            ),
        ):
            triton_utils.has_triton.cache_clear()
            self.assertTrue(triton_utils.has_triton())
            _Toggling.answers["capable"] = False
            # The outer cache keeps answering...
            self.assertTrue(triton_utils.has_triton())
            # ...and clearing only that cache re-reads the interface.
            triton_utils.has_triton.cache_clear()
            self.assertFalse(triton_utils.has_triton())

    def test_has_triton_for_device_memoizes_per_interface_and_device(self):
        # The (interface, device) memo: a new index probes fresh, the same
        # pairing keeps the old answer until the memo itself is cleared.
        class _Memoized(DeviceInterface):
            answers = {"capable": True}

            @staticmethod
            def is_available() -> bool:
                return True

            @staticmethod
            def is_triton_capable(device=None) -> bool:
                return _Memoized.answers["capable"]

            @staticmethod
            def raise_if_triton_unavailable(device=None) -> None:
                return None

        memo = triton_utils._has_triton_for_interface_on_device
        memo.cache_clear()
        self.addCleanup(memo.cache_clear)
        self.assertTrue(self._run_for_device("hpu:0", _Memoized))
        _Memoized.answers["capable"] = False
        self.assertFalse(self._run_for_device("hpu:1", _Memoized))
        self.assertTrue(self._run_for_device("hpu:0", _Memoized))
        memo.cache_clear()
        self.assertFalse(self._run_for_device("hpu:0", _Memoized))


class _GpuWithStream(DeviceInterface):
    class Stream:  # overrides the base sentinel Stream -> exposes_streams() True
        pass

    @staticmethod
    def is_gpu() -> bool:
        return True

    @staticmethod
    def is_available() -> bool:
        return True


class _GpuNoStream(DeviceInterface):
    # deliberately does NOT define Stream: inherits the base sentinel (mps-like)
    @staticmethod
    def is_gpu() -> bool:
        return True

    @staticmethod
    def is_available() -> bool:
        return True


class _GpuUnavailable(DeviceInterface):
    @staticmethod
    def is_gpu() -> bool:
        return True

    @staticmethod
    def is_available() -> bool:
        return False


class _NonGpu(DeviceInterface):
    # is_gpu() NOT overridden: inherits the base default of False
    @staticmethod
    def is_available() -> bool:
        return True


class _GpuOnlyClassified(DeviceInterface):
    # Overrides nothing but is_gpu(): a partially-implemented out-of-tree
    # interface whose other base-class methods (is_available, device_count,
    # ...) raise NotImplementedError. Registry-driven consumers must treat
    # it as unavailable rather than propagate the error.
    @staticmethod
    def is_gpu() -> bool:
        return True


class TestDeviceClassification(TestCase):
    def setUp(self):
        super().setUp()
        self._registered = []
        get_gpu_type.cache_clear()

    def tearDown(self):
        # GPU_TYPES is an import-time snapshot and never refreshes, so tests
        # patch it rather than mutate it; only get_gpu_type() caches at all.
        for name in self._registered:
            di.device_interfaces.pop(name, None)
        get_gpu_type.cache_clear()
        super().tearDown()

    def _register(self, name, iface):
        di.register_interface_for_device(name, iface)
        self._registered.append(name)

    # ---- is_gpu() default on the base class ----
    def test_base_is_gpu_defaults_false(self):
        self.assertFalse(DeviceInterface.is_gpu())
        self.assertFalse(_NonGpu.is_gpu())
        self.assertTrue(_GpuWithStream.is_gpu())

    # ---- exposes_streams(): sentinel comparison, NOT None ----
    def test_exposes_streams_true_when_stream_overridden(self):
        self.assertTrue(_GpuWithStream.exposes_streams())

    def test_exposes_streams_false_via_base_sentinel_not_none(self):
        # _GpuNoStream.Stream IS the base sentinel (same object, not None).
        # exposes_streams() must compare against the sentinel, not None;
        # otherwise this card would be wrongly reported as stream-capable.
        self.assertIs(_GpuNoStream.Stream, DeviceInterface.Stream)
        self.assertIsNotNone(_GpuNoStream.Stream)
        self.assertFalse(_GpuNoStream.exposes_streams())

    # ---- is_gpu(device) ----
    def test_is_gpu_none_returns_false(self):
        self.assertFalse(is_gpu(None))

    def test_is_gpu_unregistered_returns_false(self):
        self.assertFalse(is_gpu("definitely_not_a_device"))

    def test_is_gpu_registered(self):
        self._register("fakegpu", _GpuWithStream)
        self._register("fakecpu", _NonGpu)
        # GPU_TYPES snapshots at inductor import; patch it with a fresh scan
        # so is_gpu() sees the fixtures.
        with mock.patch.object(inductor_utils, "GPU_TYPES", _gpu_types()):
            self.assertTrue(is_gpu("fakegpu"))
            self.assertFalse(is_gpu("fakecpu"))

    # ---- device_need_guard(device) ----
    def test_device_need_guard(self):
        self._register("fakegpu", _GpuWithStream)
        self._register("fakemps", _GpuNoStream)
        self._register("fakecpu", _NonGpu)
        with mock.patch.object(inductor_utils, "GPU_TYPES", _gpu_types()):
            self.assertTrue(device_need_guard("fakegpu"))
            self.assertFalse(device_need_guard("fakemps"))  # gpu but no stream
            self.assertFalse(device_need_guard("fakecpu"))
            self.assertFalse(device_need_guard("definitely_not_a_device"))

    # ---- _gpu_types() ----
    def test_gpu_types_filters_indexed_and_non_gpu(self):
        self._register("fakegpu", _GpuWithStream)
        self._register("fakegpu:0", _GpuWithStream)
        self._register("fakecpu", _NonGpu)
        result = _gpu_types()
        self.assertIn("fakegpu", result)
        self.assertNotIn("fakegpu:0", result)
        self.assertNotIn("fakecpu", result)

    def test_gpu_types_is_an_import_time_snapshot(self):
        # GPU_TYPES is scanned exactly once, when inductor is imported;
        # registering afterwards is documented as unsupported and must not be
        # reflected (see register_interface_for_device).
        first = get_gpu_type()
        self._register("acc", _GpuWithStream)
        self.assertIn("acc", _gpu_types())  # a fresh scan does see it
        self.assertNotIn("acc", inductor_utils.GPU_TYPES)  # the snapshot does not
        self.assertFalse(is_gpu("acc"))
        # Clear the cache so this re-evaluates over the frozen snapshot rather
        # than trivially hitting functools.cache.
        get_gpu_type.cache_clear()
        self.assertEqual(get_gpu_type(), first)

    def test_gpu_types_consumer_resolves_out_of_tree_via_registry(self):
        # A third-party PrivateUse1 backend (here "acc") registers a GPU-class
        # DeviceInterface but exposes no torch.acc submodule, so GPU_TYPES
        # consumers must resolve through the registry, not getattr(torch, name).
        # Drive the real consumers so reverting their fixes fails this test.
        import torch._inductor.fx_passes.freezing_patterns as freezing_patterns
        from torch._inductor.fx_passes.freezing_patterns import _addmm_pattern_device
        from torch.testing._internal.inductor_utils import _is_multigpu

        self._register("acc", _GpuWithStream)
        self.assertFalse(hasattr(torch, "acc"))
        self.assertIn("acc", _gpu_types())  # the registry scan resolves it
        # Each consumer module holds its own binding of the GPU_TYPES snapshot,
        # so patch the consumer's binding directly.
        with mock.patch.object(freezing_patterns, "GPU_TYPES", ["acc"]):
            self.assertEqual(_addmm_pattern_device(), "acc")
        # The fake interface has no device_count: must be False, not raise.
        self.assertFalse(_is_multigpu("acc"))

    def test_is_multigpu_tolerates_unimplemented_is_available(self):
        from torch.testing._internal.inductor_utils import _is_multigpu

        # is_available() itself is unimplemented (base raises): _is_multigpu
        # feeds HAS_MULTIGPU at module import, so it must return False, not
        # raise (or importing the test-support module dies).
        self._register("fakeraw", _GpuOnlyClassified)
        self.assertFalse(_is_multigpu("fakeraw"))

    # ---- get_gpu_type() ----
    def test_get_gpu_type_single_available(self):
        self._register("fakegpu", _GpuWithStream)
        with mock.patch.object(inductor_utils, "GPU_TYPES", ["fakegpu"]):
            self.assertEqual(get_gpu_type(), "fakegpu")

    def test_get_gpu_type_none_available_falls_back_to_cuda(self):
        # No available GPU type: falls back to "cuda" before ever consulting
        # the current accelerator.
        self._register("fakegpu", _GpuUnavailable)
        with mock.patch.object(inductor_utils, "GPU_TYPES", ["fakegpu"]):
            self.assertEqual(get_gpu_type(), "cuda")

    def test_get_gpu_type_multiple_disambiguates_without_assert(self):
        # Old code asserted len(avail) <= 1; this test would crash there.
        # New code uses current_accelerator() to disambiguate instead.
        self._register("fakegpu", _GpuWithStream)
        self._register("fakegpu2", _GpuWithStream)
        acc = types.SimpleNamespace(type="fakegpu2")
        with (
            mock.patch.object(inductor_utils, "GPU_TYPES", ["fakegpu", "fakegpu2"]),
            mock.patch("torch.accelerator.current_accelerator", return_value=acc),
        ):
            self.assertEqual(get_gpu_type(), "fakegpu2")

    def test_get_gpu_type_skips_unimplemented_is_available(self):
        # A partially-implemented interface must be skipped, not crash the
        # availability scan.
        self._register("fakeraw", _GpuOnlyClassified)
        with mock.patch.object(inductor_utils, "GPU_TYPES", ["fakeraw"]):
            self.assertEqual(get_gpu_type(), "cuda")

    def test_get_gpu_type_stable_fallback_when_accelerator_disagrees(self):
        # >1 available and current_accelerator() names none of them: the pick
        # must be stable (sorted), not positional registry order.
        self._register("fakegpu", _GpuWithStream)
        self._register("fakegpu2", _GpuWithStream)
        acc = types.SimpleNamespace(type="unrelated")
        with (
            mock.patch.object(inductor_utils, "GPU_TYPES", ["fakegpu2", "fakegpu"]),
            mock.patch("torch.accelerator.current_accelerator", return_value=acc),
        ):
            with self.assertLogs("torch._inductor.utils", level="WARNING"):
                self.assertEqual(get_gpu_type(), "fakegpu")

    def test_in_tree_gpu_types_unchanged(self):
        # The registry scan replaces a hardcoded GPU_TYPES literal, so pin the
        # in-tree result: dropping an is_gpu() override would otherwise shift
        # the classification silently, with no test in the repo failing.
        known = {"cuda", "xpu", "mtia", "mps", "cpu", "tpu"}
        self.assertEqual(set(_gpu_types()) & known, {"cuda", "xpu", "mtia", "mps"})
        # MPS is GPU-class but exposes no Stream, so it takes no stream guard.
        self.assertFalse(device_need_guard("mps"))
        self.assertFalse(is_gpu("cpu"))
        self.assertFalse(is_gpu("cuda:0"))
        self.assertFalse(is_gpu("xpu:0"))


@instantiate_parametrized_tests
class TestScaleSwizzleInference(TestCase):
    """`_infer_scale_swizzle_impl` names a scale layout from a scale's shape and count.

    The two ROCm MX layouts hold the same number of scales wherever their
    paddings coincide, so a tie has to resolve to NO_SWIZZLE: that is what v1
    `_scaled_mm` and every pre-gfx950 arch take, and 32x8 callers pass the
    swizzle explicitly. Runs on any host; the gfx950 probe is mocked.

    Unswizzled scales keep the (rows, k_blocks) shape they are computed in;
    `to_blocked` hands back the 32x8 buffer flattened.
    """

    def _infer(
        self,
        mat_size,
        scale_size,
        mat_dtype,
        prefers_32_8,
        gfx1250=(False, False),
        scale_dtype=None,
    ):
        if scale_dtype is None:
            scale_dtype = torch.float8_e8m0fnu
        with (
            mock.patch.object(torch.version, "hip", "7.14.0"),
            mock.patch("torch.xpu._is_compiled", return_value=False),
            mock.patch(
                "torch._inductor.utils._prefers_swizzle_32_8",
                return_value=prefers_32_8,
            ),
            mock.patch(
                "torch._inductor.utils._gfx1250_scale_swizzle",
                return_value=gfx1250,
            ),
        ):
            return _infer_scale_swizzle_impl(
                mat_size=mat_size,
                scale_size=scale_size,
                scale_numel=math.prod(scale_size),
                mat_dtype=mat_dtype,
                scale_dtype=scale_dtype,
                eq_fn=lambda a, b: a == b,
            )

    # fp4 packs two values per element, so its mat sizes are half of fp8's for
    # the same K in elements.
    @parametrize("mat_dtype", [torch.float8_e4m3fn, torch.float4_e2m1fn_x2])
    def test_mx_layout_tie_is_no_swizzle(self, mat_dtype):
        packed = mat_dtype == torch.float4_e2m1fn_x2
        # K in elements = 256, where both layouts hold 1024 scales, so neither
        # shape a caller can arrive with is enough to pick 32x8.
        mat_size = (128, 128 if packed else 256)
        for scale_size in [(128, 8), (1024,)]:
            with self.subTest(scale_size=scale_size):
                self.assertEqual(
                    self._infer(mat_size, scale_size, mat_dtype, prefers_32_8=True),
                    (ScalingType.BlockWise1x32, SwizzleType.NO_SWIZZLE),
                )

    @parametrize("mat_dtype", [torch.float8_e4m3fn, torch.float4_e2m1fn_x2])
    def test_mx_32_8_inferred_when_counts_differ(self, mat_dtype):
        packed = mat_dtype == torch.float4_e2m1fn_x2
        # K in elements = 128: 512 scales unswizzled, 1024 in the 32x8 layout.
        mat_size = (128, 64 if packed else 128)
        self.assertEqual(
            self._infer(mat_size, (128, 4), mat_dtype, prefers_32_8=True),
            (ScalingType.BlockWise1x32, SwizzleType.NO_SWIZZLE),
        )
        self.assertEqual(
            self._infer(mat_size, (1024,), mat_dtype, prefers_32_8=True),
            (ScalingType.BlockWise1x32, SwizzleType.SWIZZLE_32_8),
        )

    @parametrize("mat_dtype", [torch.float8_e4m3fn, torch.float4_e2m1fn_x2])
    def test_gfx1250_mx_wins_the_unswizzled_tie(self, mat_dtype):
        packed = mat_dtype == torch.float4_e2m1fn_x2
        # M=128, K=128: gfx1250 holds 512 scales, the same as NO_SWIZZLE.
        mat_size = (128, 64 if packed else 128)
        self.assertEqual(
            self._infer(
                mat_size, (512,), mat_dtype, prefers_32_8=False, gfx1250=(True, False)
            ),
            (ScalingType.BlockWise1x32, SwizzleType.SWIZZLE_128),
        )

    def test_gfx1250_nvfp4_is_swizzle_128(self):
        # M=128, unpacked K=128: rows * round_up(K/16, 8) = 1024 scales.
        self.assertEqual(
            self._infer(
                (128, 64),
                (1024,),
                torch.float4_e2m1fn_x2,
                prefers_32_8=False,
                gfx1250=(True, True),
                scale_dtype=torch.float8_e4m3fn,
            ),
            (ScalingType.BlockWise1x16, SwizzleType.SWIZZLE_128),
        )

    @parametrize("mat_dtype", [torch.float8_e4m3fn, torch.float4_e2m1fn_x2])
    def test_mx_32_8_count_is_no_layout_off_gfx950(self, mat_dtype):
        packed = mat_dtype == torch.float4_e2m1fn_x2
        mat_size = (128, 64 if packed else 128)
        self.assertEqual(
            self._infer(mat_size, (1024,), mat_dtype, prefers_32_8=False), (None, None)
        )


@unittest.skipIf(
    not torch.distributed.is_available(), "requires distributed collectives"
)
@instantiate_parametrized_tests
class TestCollectiveQueueTimeline(TestCase):
    @staticmethod
    def _scheduler_node(name, kernel, dependencies=()):
        if type(kernel) is ir._WaitKernel:
            kernel.op_overload = torch.ops._c10d_functional.wait_tensor.default
            kernel.python_kernel_name = None
        snode = mock.Mock(spec=BaseSchedulerNode)
        snode.node = kernel
        snode.override_estimated_runtime = None
        snode.get_name.return_value = name
        output = mock.Mock()
        output.get_name.return_value = name
        snode.get_outputs.return_value = [output]
        snode.unmet_dependencies = {StarDep(dep, mode=None) for dep in dependencies}
        return snode

    @staticmethod
    def _collective(
        name,
        args,
        kwargs=None,
        schema="test::collective(Tensor input, str strategy, str group_name) -> Tensor",
        kernel_type=ir._CollectiveKernel,
    ):
        kwargs = {} if kwargs is None else kwargs
        kernel = object.__new__(kernel_type)
        kernel.inputs = [mock.sentinel.input]
        kernel.constant_args = [*args[1:], *kwargs.values()]
        kernel.python_kernel_name = None
        kernel.op_overload = types.SimpleNamespace(
            _schema=torch._C.parse_schema(schema)
        )
        kernel.unflatten_args = mock.Mock(return_value=(args, kwargs))
        return TestCollectiveQueueTimeline._scheduler_node(name, kernel)

    @staticmethod
    def _group(nodes, temporary=False):
        group = object.__new__(GroupedSchedulerNode)
        group.node = None
        group.snodes = nodes
        group.unmet_dependencies = {
            dep for node in nodes for dep in node.unmet_dependencies
        }
        group.temp_grouping = temporary
        return group

    @staticmethod
    def _timeline(nodes, runtimes):
        _, next_dict, head = comms._initialize_double_linked_list(nodes)
        process_groups = comms._collective_process_groups(nodes)
        return comms._collective_queue_timeline(
            head, next_dict, runtimes, process_groups
        )

    @parametrize("fallback", [False, True])
    @parametrize("keyword", [False, True])
    def test_group_name_uses_schema(self, fallback, keyword):
        args = [mock.sentinel.input, "not_a_group", "pg0", "also_not_a_group"]
        kwargs = {}
        if keyword:
            args = [mock.sentinel.input, "not_a_group"]
            kwargs = {"group_name": "pg0", "config": "also_not_a_group"}
        snode = self._collective(
            "op0",
            args,
            kwargs,
            schema="test::collective(Tensor input, str strategy, str group_name, str config) -> Tensor",
            kernel_type=ir.FallbackKernel if fallback else ir._CollectiveKernel,
        )
        self.assertEqual(comms._collective_process_group_name(snode), "pg0")

    def test_torchrec_fallbacks_share_a_queue(self):
        a = self._collective(
            "a", [mock.sentinel.input, "strategy", "pg0"], kernel_type=ir.FallbackKernel
        )
        b = self._collective(
            "b", [mock.sentinel.input, "strategy", "pg0"], kernel_type=ir.FallbackKernel
        )
        b.node.op_overload = a.node.op_overload
        op = types.SimpleNamespace(default=a.node.op_overload)
        with mock.patch.object(
            torch.ops.torchrec, "all_gather_into_tensor", op, create=True
        ):
            timeline = self._timeline([a, b], {a: 4.0, b: 4.0})
        self.assertEqual(timeline.delays, {a: 0.0, b: 4.0})

    def test_group_name_from_handle_metadata(self):
        group = types.SimpleNamespace(group_name="pg0")
        snode = self._collective(
            "op0",
            [mock.sentinel.input, "strategy", group],
            schema="test::collective(Tensor input, str strategy, Any group_name) -> Tensor",
        )
        self.assertEqual(comms._collective_process_group_name(snode), "pg0")

    @parametrize("group_name", [None, "", 17])
    def test_unresolved_groups_are_independent(self, group_name):
        nodes = [
            self._collective(name, [mock.sentinel.input, "strategy", group_name])
            for name in ("a", "b")
        ]
        timeline = self._timeline(nodes, dict.fromkeys(nodes, 4.0))
        self.assertIsNone(comms._collective_process_group_name(nodes[0]))
        self.assertEqual(timeline.delays, dict.fromkeys(nodes, 0.0))

    def test_missing_group_argument(self):
        snode = self._collective("op0", [mock.sentinel.input])
        self.assertIsNone(comms._collective_process_group_name(snode))

    def test_legacy_group_argument(self):
        snode = self._collective(
            "op0",
            [mock.sentinel.input, "pg0"],
            schema="test::collective(Tensor input, str legacy_group) -> Tensor",
        )
        self.assertEqual(comms._collective_process_group_name(snode), "pg0")

    @parametrize("same_group", [False, True])
    def test_queue_delay(self, same_group):
        first = self._collective("a", [mock.sentinel.input, "strategy", "pg0"])
        second = self._collective(
            "b", [mock.sentinel.input, "strategy", "pg0" if same_group else "pg1"]
        )
        timeline = self._timeline([first, second], {first: 4.0, second: 4.0})
        self.assertEqual(
            timeline.delays, {first: 0.0, second: 4.0 if same_group else 0.0}
        )
        self.assertEqual(timeline.idle, {first: 0.0, second: 0.0})

    @parametrize("temporary", [False, True])
    @parametrize("same_group", [False, True])
    def test_groups_include_compute_and_waits(self, temporary, same_group):
        first = self._collective("a", [mock.sentinel.input, "strategy", "pg0"])
        second = self._collective(
            "b", [mock.sentinel.input, "strategy", "pg0" if same_group else "pg1"]
        )
        wait = self._scheduler_node("wa", object.__new__(ir._WaitKernel), ["a"])
        compute = self._scheduler_node("compute", object())
        group = self._group([first, self._group([wait, compute]), second], temporary)
        runtimes = {first: 10.0, wait: 0.0, compute: 5.0, second: 4.0, group: 19.0}
        timeline = self._timeline([group], runtimes)
        self.assertEqual(timeline.delays, {group: 0.0})
        self.assertEqual(timeline.collective_times[group], (10.0, 0.0))
        self.assertEqual(timeline.wait_times[group], (10.0, 0.0))

    @parametrize("gap", [0.0, 2.0, 15.0])
    def test_sync_collective_occupies_stream(self, gap):
        first = self._collective("a", [mock.sentinel.input, "strategy", "pg0"])
        sync = self._collective("sync", [mock.sentinel.input, "strategy", "pg0"])
        sync.node.python_kernel_name = "torch.ops._dtensor.shard_dim_alltoall.default"
        compute = self._scheduler_node("compute", object())
        second = self._collective("b", [mock.sentinel.input, "strategy", "pg0"])
        timeline = self._timeline(
            [first, sync, compute, second],
            {first: 20.0, sync: 5.0, compute: gap, second: 4.0},
        )
        self.assertEqual(timeline.delays, {first: 0.0, second: 0.0})
        self.assertEqual(timeline.collective_times[second], (4.0, 0.0))

    @parametrize("multi_output", [False, True])
    @parametrize("same_group", [False, True])
    @parametrize("order", ["aAbB", "abAB", "abBA", "bBaA", "baBA", "baAB"])
    @parametrize("gaps", list(itertools.product([0, 2, 8], repeat=3)))
    def test_wait_interleavings(self, multi_output, same_group, order, gaps):
        a = self._collective("a", [mock.sentinel.input, "strategy", "pg0"])
        b = self._collective(
            "b", [mock.sentinel.input, "strategy", "pg0" if same_group else "pg1"]
        )
        events = {
            "a": a,
            "b": b,
            "A": self._scheduler_node("wa", object.__new__(ir._WaitKernel), ["a"]),
            "B": self._scheduler_node("wb", object.__new__(ir._WaitKernel), ["b"]),
        }
        nodes, runtimes = [], {a: 4.0, b: 7.0, events["A"]: 0.0, events["B"]: 0.0}
        for index, event in enumerate(order):
            nodes.append(events[event])
            if multi_output and event.islower():
                for output_index in range(2):
                    name = f"{event}_{output_index}"
                    output = self._scheduler_node(
                        name, object.__new__(ir.MultiOutput), [event]
                    )
                    nodes.append(output)
                    runtimes[output] = 0.0
                events[event.upper()].unmet_dependencies = {
                    StarDep(f"{event}_1", mode=None)
                }
            if index < 3:
                compute = self._scheduler_node(f"gap{index}", object())
                nodes.append(compute)
                runtimes[compute] = float(gaps[index])
        timeline = self._timeline(nodes, runtimes)
        delays, times = self._reference_interleavings(order, gaps, same_group)
        self.assertEqual(
            timeline.delays, {events[name]: value for name, value in delays.items()}
        )
        for name, expected in times.items():
            self.assertEqual(timeline.wait_times[events[name]], expected)
            self.assertEqual(timeline.collective_times[events[name.lower()]], expected)

    @staticmethod
    def _reference_interleavings(order, gaps, same_group):
        # Tick both communication queues concurrently, then block at each wait.
        queues = {"a": [], "b": []}
        remaining, issued, completed, delays, times = {}, {}, {}, {}, {}
        now = 0

        def tick(duration):
            nonlocal now
            for _ in range(duration):
                now += 1
                for queue in queues.values():
                    if queue:
                        name = queue[0]
                        remaining[name] -= 1
                        if remaining[name] == 0:
                            completed[name] = now
                            queue.pop(0)

        for index, event in enumerate(order):
            name = event.lower()
            queue = queues["a" if same_group else name]
            if event.islower():
                delays[name] = float(sum(remaining[item] for item in queue))
                remaining[name] = 4 if name == "a" else 7
                issued[name] = now
                queue.append(name)
            else:
                arrival = now
                while name not in completed:
                    tick(1)
                times[event] = (
                    float(completed[name] - issued[name]),
                    float(arrival - issued[name]),
                )
            if index < 3:
                tick(gaps[index])
        return delays, times

    def _run_pass(
        self, nodes, runtimes, *, sink, use_runtime=True, limit=None, real_runtime=False
    ):
        memory = (
            0,
            dict.fromkeys(nodes, (0, 0)),
            {node: types.SimpleNamespace(size_alloc=0, size_free=0) for node in nodes},
            {},
            {},
            {},
        )
        settings = {
            "sink_iterative_use_runtime_estimations": use_runtime,
            "reorder_iterative_use_runtime_estimations": use_runtime,
            "sink_iterative_extra_comm_comp_overlap": 0.0,
            "reorder_iterative_extra_comm_comp_overlap": 0.0,
            "sink_waits_iterative_swap_with_collectives": True,
            "sink_waits_iterative_unsafe_collectives_reorder": False,
            "reorder_iterative_unsafe_collectives_reorder": True,
            "reorder_iterative_debug_limit_to_reorder": limit,
            "sink_waits_iterative_debug_limit_to_sink": None,
            "reorder_iterative_debug_memory_recompute": False,
            "reorder_sink_verbose_logging": False,
        }
        patches = {
            "V": types.SimpleNamespace(
                graph=types.SimpleNamespace(graph_inputs={}, get_output_names=list)
            ),
            "_initialize_memory_tracking": mock.Mock(return_value=memory),
            "estimate_op_runtime": mock.Mock(side_effect=runtimes.__getitem__),
            "_op_runtime_estimate_mult": mock.Mock(return_value=1.0),
        }
        if real_runtime:
            del patches["estimate_op_runtime"]
        suffix = "_sink_waits" if sink else ""
        patches[f"_find_buffers_with_changed_last_use{suffix}"] = mock.Mock(
            return_value={}
        )
        peak_helper = (
            "_calculate_potential_peak_memory_sink_waits"
            if sink
            else "_calculate_potential_peak_memory_reorder"
        )
        patches[peak_helper] = mock.Mock(return_value=(0, {}, {}) if sink else (0, {}))
        patches[
            f"_update_memory_tracking_after_swap_{'sink_waits' if sink else 'reorder'}"
        ] = mock.Mock()
        run_pass = (
            comms._sink_waits_iterative_internal
            if sink
            else comms._reorder_communication_preserving_peak_memory_internal
        )
        with comms.config_comms.patch(settings), mock.patch.multiple(comms, **patches):
            return run_pass(nodes)

    @parametrize("use_runtime", [False, True])
    def test_sink_wait_multi_hop_refreshes_queue_delays(self, use_runtime):
        a = self._collective("a", [mock.sentinel.input, "strategy", "pg0"])
        b = self._collective("b", [mock.sentinel.input, "strategy", "pg0"])
        wa = self._scheduler_node("wa", object.__new__(ir._WaitKernel), ["a"])
        wb = self._scheduler_node("wb", object.__new__(ir._WaitKernel), ["b"])
        prelude = self._scheduler_node("prelude", object())
        consumer = self._scheduler_node("consumer", object(), ["wa"])
        extra = self._scheduler_node("extra", object())
        nodes = [a, prelude, wa, consumer, b, extra, wb]
        runtimes = dict(zip(nodes, [19.0, 10.0, 0.0, 5.0, 1.0, 5.0, 0.0]))
        with mock.patch.object(
            comms, "_collective_queue_timeline", wraps=comms._collective_queue_timeline
        ) as timeline:
            result, stats = self._run_pass(
                nodes, runtimes, sink=True, use_runtime=use_runtime
            )
        tail = [wa, consumer, wb] if use_runtime else [wb, wa, consumer]
        self.assertEqual(result, [a, prelude, b, extra, *tail])
        self.assertEqual(stats[wa].moves, 2 if use_runtime else 3)
        if not use_runtime:
            timeline.assert_not_called()

    def test_sink_does_not_charge_compute_outside_overlap(self):
        j = self._collective("j", [mock.sentinel.input, "strategy", "pg0"])
        i = self._collective("i", [mock.sentinel.input, "strategy", "pg0"])
        x = self._scheduler_node("x", object())
        wi = self._scheduler_node("wi", object.__new__(ir._WaitKernel), ["i"])
        compute = self._scheduler_node("compute", object(), ["wi"])
        wj = self._scheduler_node("wj", object.__new__(ir._WaitKernel), ["j"])
        nodes = [j, x, i, wi, compute, wj]
        result, _ = self._run_pass(
            nodes, dict(zip(nodes, [10.0, 15.0, 1.0, 0.0, 5.0, 0.0])), sink=True
        )
        self.assertEqual(result, [j, x, i, wj, wi, compute])

    @parametrize("queued_successor", [False, True])
    def test_reorder_hidden_collective_only_helps_queued_successor(
        self, queued_successor
    ):
        prelude = self._scheduler_node("prelude", object())
        a = self._collective("a", [mock.sentinel.input, "strategy", "pg0"])
        b = self._collective("b", [mock.sentinel.input, "strategy", "pg0"])
        compute = self._scheduler_node("compute", object())
        wa = self._scheduler_node("wa", object.__new__(ir._WaitKernel), ["a"])
        wb = self._scheduler_node("wb", object.__new__(ir._WaitKernel), ["b"])
        nodes = (
            [prelude, a, b, compute, wa, wb]
            if queued_successor
            else [prelude, a, compute, wa]
        )
        runtimes = {prelude: 10.0, a: 10.0, b: 15.0, compute: 11.0, wa: 0.0, wb: 0.0}
        timeline = self._timeline(nodes, runtimes)
        self.assertEqual(timeline.idle[a], 10.0 if queued_successor else 0.0)
        result, stats = self._run_pass(nodes, runtimes, sink=False, limit=1)
        self.assertEqual(
            result, [a, prelude, b, compute, wa, wb] if queued_successor else nodes
        )
        self.assertEqual(stats[a].moves, 1 if queued_successor else 0)

    @parametrize("same_group", [False, True])
    def test_grouped_collective_queueing(self, same_group):
        a = self._collective("a", [mock.sentinel.input, "strategy", "pg0"])
        b = self._collective(
            "b", [mock.sentinel.input, "strategy", "pg0" if same_group else "pg1"]
        )
        compute = self._scheduler_node("compute", object())
        group = self._group([a, self._group([compute, b])])
        wa = self._scheduler_node("wa", object.__new__(ir._WaitKernel), ["a"])
        wb = self._scheduler_node("wb", object.__new__(ir._WaitKernel), ["b"])
        runtimes = {a: 10.0, b: 4.0, compute: 2.0, group: 16.0, wa: 0.0, wb: 0.0}
        timeline = self._timeline([group, wa, wb], runtimes)
        self.assertEqual(timeline.delays[group], 8.0 if same_group else 0.0)
        self.assertEqual(timeline.wait_times[wa], (10.0, 2.0))
        self.assertEqual(
            timeline.wait_times[wb], (12.0, 8.0) if same_group else (4.0, 8.0)
        )
        self.assertEqual(timeline.idle[group], 0.0)

    def test_group_internal_queue_does_not_trigger_hoisting(self):
        first = self._scheduler_node("first", object())
        second = self._scheduler_node("second", object())
        a = self._collective("a", [mock.sentinel.input, "strategy", "pg0"])
        b = self._collective("b", [mock.sentinel.input, "strategy", "pg0"])
        group = self._group([a, b])
        compute = self._scheduler_node("compute", object())
        wa = self._scheduler_node("wa", object.__new__(ir._WaitKernel), ["a"])
        wb = self._scheduler_node("wb", object.__new__(ir._WaitKernel), ["b"])
        nodes = [first, second, group, compute, wa, wb]
        runtimes = {
            first: 10.0,
            second: 10.0,
            a: 1.0,
            b: 1.0,
            group: 2.0,
            compute: 50.0,
            wa: 0.0,
            wb: 0.0,
        }
        timeline = self._timeline(nodes, runtimes)
        self.assertEqual(timeline.idle[group], 0.0)
        result, stats = self._run_pass(nodes, runtimes, sink=False)
        self.assertEqual(result, nodes)
        self.assertEqual(stats[group].moves, 0)

    def test_reorder_crosses_neutral_cross_group_collective(self):
        prelude = self._scheduler_node("prelude", object())
        a = self._collective("a", [mock.sentinel.input, "strategy", "pg0"])
        b = self._collective("b", [mock.sentinel.input, "strategy", "pg1"])
        wa = self._scheduler_node("wa", object.__new__(ir._WaitKernel), ["a"])
        wb = self._scheduler_node("wb", object.__new__(ir._WaitKernel), ["b"])
        tail = self._scheduler_node("tail", object())
        nodes = [prelude, a, b, wb, tail, wa]
        runtimes = dict(zip(nodes, [50.0, 10.0, 30.0, 0.0, 20.0, 0.0]))
        result, stats = self._run_pass(nodes, runtimes, sink=False)
        self.assertEqual(result, [b, prelude, a, wb, tail, wa])
        self.assertEqual(stats[b].moves, 2)
        self.assertEqual(stats[b].final_exposed, -20.0)

    @parametrize("boundary_kind", ["wait", "multi_output", "zero_compute"])
    def test_reorder_crosses_neutral_boundary_to_reach_compute(self, boundary_kind):
        a = self._collective("a", [mock.sentinel.input, "strategy", "pg0"])
        prelude = self._scheduler_node("prelude", object())
        b = self._collective("b", [mock.sentinel.input, "strategy", "pg1"])
        wa = self._scheduler_node("wa", object.__new__(ir._WaitKernel), ["a"])
        wb = self._scheduler_node("wb", object.__new__(ir._WaitKernel), ["b"])
        if boundary_kind == "wait":
            boundary = wa
            nodes = [a, prelude, boundary, b, wb]
        else:
            kernel = (
                object.__new__(ir.MultiOutput)
                if boundary_kind == "multi_output"
                else object()
            )
            boundary = self._scheduler_node(
                "boundary", kernel, ["a"] if boundary_kind == "multi_output" else []
            )
            if boundary_kind == "multi_output":
                wa.unmet_dependencies = {StarDep("boundary", mode=None)}
            nodes = [a, prelude, boundary, b, wb, wa]
        runtimes = {a: 10.0, prelude: 50.0, boundary: 0.0, b: 30.0, wa: 0.0, wb: 0.0}
        result, stats = self._run_pass(nodes, runtimes, sink=False)
        self.assertEqual(
            result,
            [a, b, prelude, boundary, wb]
            if boundary_kind == "wait"
            else [a, b, prelude, boundary, wb, wa],
        )
        self.assertEqual(stats[b].moves, 2)
        self.assertEqual(stats[b].final_exposed, -20.0)

    def test_reorder_does_not_hoist_a_queued_collective_without_gain(self):
        a = self._collective("a", [mock.sentinel.input, "strategy", "pg0"])
        compute = self._scheduler_node("compute", object())
        b = self._collective("b", [mock.sentinel.input, "strategy", "pg0"])
        wa = self._scheduler_node("wa", object.__new__(ir._WaitKernel), ["a"])
        wb = self._scheduler_node("wb", object.__new__(ir._WaitKernel), ["b"])
        nodes = [a, compute, b, wa, wb]
        result, stats = self._run_pass(
            nodes, dict(zip(nodes, [20.0, 5.0, 2.0, 0.0, 0.0])), sink=False
        )
        self.assertEqual(result, nodes)
        self.assertEqual(stats[b].moves, 0)
        self.assertTrue(
            stats[b].limiting_factor.startswith("no queue-aware overlap improvement")
        )

    @parametrize("candidate_runtime", [1.0, 20.0])
    def test_reorder_cross_group_candidate_exposure(self, candidate_runtime):
        candidate = self._collective("a", [mock.sentinel.input, "strategy", "pg0"])
        producer = self._scheduler_node("producer", object())
        current = self._collective("b", [mock.sentinel.input, "strategy", "pg1"])
        current.unmet_dependencies = {StarDep("producer", mode=None)}
        wa = self._scheduler_node("wa", object.__new__(ir._WaitKernel), ["a"])
        wb = self._scheduler_node("wb", object.__new__(ir._WaitKernel), ["b"])
        compute = self._scheduler_node("compute", object())
        nodes = [candidate, producer, current, compute, wa, wb]
        runtimes = dict(zip(nodes, [candidate_runtime, 5.0, 20.0, 10.0, 0.0, 0.0]))
        result, stats = self._run_pass(nodes, runtimes, sink=False)
        if candidate_runtime == 1.0:
            self.assertEqual(result, [producer, current, candidate, compute, wa, wb])
            self.assertEqual(stats[current].moves, 1)
        else:
            self.assertEqual(result, nodes)
            self.assertEqual(stats[current].moves, 0)
            self.assertEqual(
                stats[current].limiting_factor,
                "candidate collective exposure increases with a: 5.0 -> 10.0",
            )

    def test_aligned_group_leaves_make_identical_reorder_decisions(self):
        a = self._collective("a", [mock.sentinel.input, "strategy", "pg0"])
        filler = self._scheduler_node("filler", object())
        group = self._group([a, self._group([filler], temporary=True)])
        producer = self._scheduler_node("producer", object())
        b = self._collective("b", [mock.sentinel.input, "strategy", "pg1"])
        b.unmet_dependencies = {StarDep("producer", mode=None)}
        wa = self._scheduler_node("wa", object.__new__(ir._WaitKernel), ["a"])
        wb = self._scheduler_node("wb", object.__new__(ir._WaitKernel), ["b"])
        nodes = [group, producer, b, wa, wb]
        leaves = [a, filler, producer, b, wa, wb]
        estimates = [[1.0, 20.0, 5.0, 20.0, 0.0, 0.0], [20.0, 2.0, 7.0, 30.0, 0.0, 0.0]]
        expected = [1.0, 2.0, 5.0, 20.0, 0.0, 0.0]
        orders = []
        for rank, local in enumerate(estimates):
            for leaf in leaves:
                leaf.override_estimated_runtime = None
            estimator = mock.Mock(side_effect=dict(zip(leaves, local)).__getitem__)

            def gather(output, payload, pg):
                signature, values = payload
                self.assertEqual(values, local)
                output[:] = [(signature, peer_values) for peer_values in estimates]
                output[rank] = payload

            with (
                mock.patch("torch.distributed.get_world_size", return_value=2),
                mock.patch("torch.distributed.distributed_c10d._get_default_group"),
                mock.patch("torch.distributed.all_gather_object", side_effect=gather),
                comms.config.patch(estimate_op_runtime=estimator),
            ):
                self.assertTrue(
                    comms.align_runtime_estimations_across_all_distributed_ranks(nodes)
                )
                self.assertEqual(estimator.call_count, len(leaves))
                self.assertEqual(
                    [leaf.override_estimated_runtime for leaf in leaves], expected
                )
                estimator.side_effect = AssertionError(
                    "aligned runtimes must not be re-estimated"
                )
                self.assertEqual(comms.estimate_op_runtime(group), 3.0)
                with comms.config_comms.patch(
                    {
                        "reorder_sink_runtime_estimations_comm_mult": 2.0,
                        "reorder_sink_runtime_estimations_non_comm_mult": 3.0,
                    }
                ):
                    runtimes = comms._collective_runtime_estimations(nodes)
                self.assertEqual(runtimes[a], 2.0)
                self.assertEqual(runtimes[filler], 6.0)
                self.assertEqual(runtimes[group], 8.0)
                result, _ = self._run_pass(
                    nodes, runtimes, sink=False, real_runtime=True
                )
                orders.append(result)
        self.assertEqual(orders[0], orders[1])
        self.assertEqual(orders[0], [producer, b, group, wa, wb])

    @parametrize("mismatch", ["order", "grouping", "leaf_count"])
    def test_runtime_alignment_rejects_different_leaf_schedules(self, mismatch):
        a = self._scheduler_node("a", object())
        b = self._scheduler_node("b", object())
        a.get_estimated_runtime.return_value = 1.0
        b.get_estimated_runtime.return_value = 2.0

        def gather(output, payload, pg):
            signature, values = payload
            other = list(signature)
            if mismatch == "order":
                other.reverse()
            elif mismatch == "grouping":
                other[1] = (0, "b")
            else:
                other.pop()
                values = values[:-1]
            output[:] = [payload, (other, values)]

        with (
            mock.patch("torch.distributed.get_world_size", return_value=2),
            mock.patch("torch.distributed.distributed_c10d._get_default_group"),
            mock.patch("torch.distributed.all_gather_object", side_effect=gather),
            comms.config.patch(estimate_op_runtime="default"),
        ):
            self.assertFalse(
                comms.align_runtime_estimations_across_all_distributed_ranks([a, b])
            )

    def test_reorder_handles_grouped_sync_collective_candidate(self):
        sync = self._collective("sync", [mock.sentinel.input, "strategy", "pg0"])
        sync.node.python_kernel_name = "torch.ops._dtensor.shard_dim_alltoall.default"
        group = self._group([sync])
        a = self._collective("a", [mock.sentinel.input, "strategy", "pg1"])
        compute = self._scheduler_node("compute", object())
        wa = self._scheduler_node("wa", object.__new__(ir._WaitKernel), ["a"])
        nodes = [group, a, compute, wa]
        runtimes = {group: 5.0, sync: 5.0, a: 20.0, compute: 1.0, wa: 0.0}
        result, _ = self._run_pass(nodes, runtimes, sink=False)
        self.assertEqual(result, [a, group, compute, wa])

    def test_reorder_preserves_same_group_fifo(self):
        a = self._collective("a", [mock.sentinel.input, "strategy", "pg0"])
        producer = self._scheduler_node("producer", object())
        b = self._collective("b", [mock.sentinel.input, "strategy", "pg0"])
        b.unmet_dependencies = {StarDep("producer", mode=None)}
        compute = self._scheduler_node("compute", object())
        wa = self._scheduler_node("wa", object.__new__(ir._WaitKernel), ["a"])
        wb = self._scheduler_node("wb", object.__new__(ir._WaitKernel), ["b"])
        nodes = [a, producer, b, compute, wa, wb]
        result, stats = self._run_pass(
            nodes, dict(zip(nodes, [1.0, 5.0, 20.0, 10.0, 0.0, 0.0])), sink=False
        )
        self.assertEqual(result, nodes)
        self.assertEqual(
            stats[b].limiting_factor, "same process-group FIFO ordering with a"
        )


class TestScheduleForComm(TestCase):
    @staticmethod
    def _make_node(name, kernel=None, deps=(), ancestors=()):
        snode = mock.Mock(spec=BaseSchedulerNode)
        snode.node = object() if kernel is None else kernel
        snode.override_estimated_runtime = None
        snode.get_name.return_value = name
        snode.get_buffer_names.return_value = OrderedSet([name])
        snode.get_operation_names.return_value = OrderedSet([name])
        snode.ancestors = OrderedSet(ancestors)
        snode.unmet_dependencies = OrderedSet(StarDep(dep, mode=None) for dep in deps)
        return snode

    @staticmethod
    def _make_collective(name, deps=(), ancestors=()):
        kernel = object.__new__(ir._CollectiveKernel)
        kernel.python_kernel_name = None
        return TestScheduleForComm._make_node(
            name, kernel=kernel, deps=deps, ancestors=ancestors
        )

    @staticmethod
    def _make_wait(name, deps=(), ancestors=()):
        kernel = object.__new__(ir._WaitKernel)
        kernel.python_kernel_name = None
        return TestScheduleForComm._make_node(
            name, kernel=kernel, deps=deps, ancestors=ancestors
        )

    @staticmethod
    def _make_group(name, snodes, deps=(), ancestors=()):
        group = object.__new__(GroupedSchedulerNode)
        group.node = None
        group.snodes = list(snodes)
        group.get_name = lambda: name
        group.get_buffer_names = lambda: OrderedSet([name])
        group.get_operation_names = lambda: OrderedSet([name])
        group.ancestors = OrderedSet(ancestors)
        group.unmet_dependencies = OrderedSet(StarDep(dep, mode=None) for dep in deps)
        return group

    def test_reorder_compute_for_overlap_priority_and_budget(self):
        # c0 has cost 10; while overlapping c0 we should pick:
        # 1. comp_for_c1 (blocks c1 -> lowest score_0), which unblocks comp_chain
        #    (also blocks c1) -> picked next within c0's remaining budget.
        # 2. ind0 (does not block c1, earlier idx than ind1) -> exhausts budget.
        # 3. w0 is ready during overlap, but waits must not be selected as
        #    overlapping compute candidates.
        c0 = self._make_collective("c0")
        w0 = self._make_wait("w0", deps=["c0"], ancestors=["c0"])
        ind0 = self._make_node("ind0")
        ind1 = self._make_node("ind1")
        comp_for_c1 = self._make_node("comp_for_c1")
        comp_chain = self._make_node(
            "comp_chain", deps=["comp_for_c1"], ancestors=["comp_for_c1"]
        )
        dep_on_w0 = self._make_node(
            "dep_on_w0",
            deps=["w0", "comp_chain"],
            ancestors=["c0", "w0", "comp_for_c1", "comp_chain"],
        )
        c1 = self._make_collective(
            "c1",
            deps=["dep_on_w0"],
            ancestors=["c0", "w0", "comp_for_c1", "comp_chain", "dep_on_w0"],
        )
        w1 = self._make_wait(
            "w1",
            deps=["c1"],
            ancestors=["c0", "w0", "comp_for_c1", "comp_chain", "dep_on_w0", "c1"],
        )
        tail = self._make_node(
            "tail",
            deps=["w1", "ind0", "ind1"],
            ancestors=[
                "c0",
                "w0",
                "comp_for_c1",
                "comp_chain",
                "dep_on_w0",
                "c1",
                "w1",
                "ind0",
                "ind1",
            ],
        )
        nodes = [c0, ind0, ind1, comp_for_c1, comp_chain, w0, dep_on_w0, c1, w1, tail]
        costs = {
            c0: 10.0,
            ind0: 4.0,
            ind1: 4.0,
            comp_for_c1: 3.0,
            comp_chain: 3.0,
            w0: 0.0,
            dep_on_w0: 2.0,
            c1: 5.0,
            w1: 0.0,
            tail: 1.0,
        }
        with mock.patch.object(
            comms, "estimate_op_runtime", side_effect=costs.__getitem__
        ):
            reordered = comms.reorder_compute_for_overlap(nodes)
            raised = comms.raise_comms(nodes)
            sunk = comms.sink_waits(nodes)

        self.assertEqual(
            [n.get_name() for n in reordered],
            [
                "c0",
                "comp_for_c1",
                "comp_chain",
                "ind0",
                "w0",
                "dep_on_w0",
                "c1",
                "ind1",
                "w1",
                "tail",
            ],
        )
        self.assertEqual(
            [n.get_name() for n in raised],
            [
                "c0",
                "comp_for_c1",
                "comp_chain",
                "w0",
                "dep_on_w0",
                "c1",
                "ind0",
                "ind1",
                "w1",
                "tail",
            ],
        )
        self.assertEqual(
            [n.get_name() for n in sunk],
            [
                "c0",
                "ind0",
                "ind1",
                "comp_for_c1",
                "comp_chain",
                "w0",
                "dep_on_w0",
                "c1",
                "w1",
                "tail",
            ],
        )

    def test_reorder_compute_for_overlap_grouped_nodes_and_zero_cost(self):
        c0 = self._make_collective("c0")
        w_inner = self._make_wait("w_inner")
        wait_group = self._make_group(
            "wait_group", [w_inner], deps=["c0"], ancestors=["c0"]
        )
        zero_comp = self._make_node("zero_comp")
        comp = self._make_node("comp")
        c_zero = self._make_collective("c_zero")
        after_wait = self._make_node(
            "after_wait", deps=["wait_group"], ancestors=["c0", "wait_group"]
        )
        nodes = [c0, wait_group, zero_comp, c_zero, comp, after_wait]
        costs = {
            c0: 5.0,
            wait_group: 0.0,
            zero_comp: 0.0,
            c_zero: 0.0,
            comp: 5.0,
            after_wait: 1.0,
        }
        with mock.patch.object(
            comms, "estimate_op_runtime", side_effect=costs.__getitem__
        ):
            reordered = comms.reorder_compute_for_overlap(nodes)
        # c0 overlaps zero_comp (cost 0) and comp (cost 5), skipping wait_group/c_zero.
        self.assertEqual(
            [n.get_name() for n in reordered],
            ["c0", "zero_comp", "comp", "c_zero", "wait_group", "after_wait"],
        )


if __name__ == "__main__":
    run_tests()
