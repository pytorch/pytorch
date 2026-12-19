# Owner(s): ["module: inductor"]
import contextlib
import os
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from importlib.machinery import PathFinder
from importlib.util import find_spec
from types import SimpleNamespace
from unittest import mock

import sympy

import torch
import torch.nn.functional as F
from torch._inductor import config as inductor_config
from torch._inductor.codegen.flydsl import flydsl_utils
from torch._inductor.codegen.flydsl.flydsl_kernel import FlyDSLTemplateKernel
from torch._inductor.codegen.flydsl.flydsl_scheduling import (
    _get_flydsl_device_arch,
    FlyDSLScheduling,
)
from torch._inductor.codegen.flydsl.flydsl_template import FlyDSLTemplate
from torch._inductor.heuristics.registry import (
    _TEMPLATE_HEURISTIC_REGISTRY,
    clear_registry,
    get_registered_heuristic_class,
    get_template_heuristic,
    override_template_heuristics,
)
from torch._inductor.heuristics.template.base import TemplateConfigHeuristics
from torch._inductor.heuristics.template.flydsl import (
    FlyDSLMMTemplateConfigHeuristics,
    HIPFlyDSLMMTemplateConfigHeuristics,
)
from torch._inductor.ir import Buffer, FixedLayout
from torch._inductor.kernel import mm
from torch._inductor.runtime.flydsl_cache import (
    LazyFlyDSLLauncher,
    precompile_flydsl_template,
    run_cached_flydsl,
    run_flydsl_template,
)
from torch._inductor.runtime.hints import DeviceProperties
from torch._inductor.select_algorithm import PartialRender
from torch._inductor.test_case import TestCase
from torch._inductor.utils import OrderedSet, run_and_get_code
from torch._inductor.virtualized import V
from torch.nn.functional import ScalingType, SwizzleType  # type: ignore[attr-defined]
from torch.testing._internal.common_device_type import (
    instantiate_device_type_tests,
    largeTensorTest,
)
from torch.testing._internal.common_quantized import _floatx_unpacked_to_f32, to_mxfp
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
)


def _flydsl_mxfp8_wgrad_e2e(fn):
    fn = unittest.skipIf(
        not flydsl_utils.runtime_available(), "FlyDSL runtime unavailable"
    )(fn)
    fn = inductor_config.patch(
        max_autotune_gemm=True,
        max_autotune_gemm_backends="FLYDSL",
        flydsl_enable_autotuning=False,
    )(fn)
    fn = unittest.skipIf(torch.version.hip is None, "requires ROCm")(fn)
    return unittest.skipUnless(torch.cuda.is_available(), "CUDA/ROCm not available")(fn)


class _CacheParam:
    def __init__(self, key="param"):
        self.key = key

    def __cache_signature__(self):
        return (self.key,)


def _vendored_rocm_flydsl_available() -> bool:
    if torch.version.hip is None or not flydsl_utils.runtime_available():
        return False
    # Walk flydsl._mlir.dialects.rocdl through PathFinder so this probe does not
    # import flydsl (and run its native init) as a side effect, matching
    # flydsl_utils._flydsl_runtime_unavailable_reason. OSError is caught too so a
    # failed native load skips these tests instead of erroring them; the CI
    # precheck (.ci/pytorch/test.sh) asserts rocdl is present on the runner.
    try:
        spec = find_spec("flydsl")
        for part in ("_mlir", "dialects", "rocdl"):
            if spec is None or spec.submodule_search_locations is None:
                return False
            spec = PathFinder.find_spec(part, list(spec.submodule_search_locations))
        return spec is not None
    except (ImportError, ValueError, OSError):
        return False


@instantiate_parametrized_tests
class TestFlyDSLTemplate(TestCase):
    def _grouped_gemm_grid_param_stub(self, **overrides):
        defaults = {
            "stages": 2,
            "block_m": 64,
            "block_n": 128,
            "block_k": 64,
            "in_data_bits": 16,
            "out_data_bits": 16,
            "block_threads": 256,
        }
        defaults.update(overrides)
        return SimpleNamespace(**defaults)

    def _gfx950_device_stub(self, **overrides):
        defaults = {
            "multi_processor_count": 256,
            "shared_memory_per_multiprocessor": 163840,
            "max_threads_per_multi_processor": 2048,
        }
        defaults.update(overrides)
        return SimpleNamespace(**defaults)

    def setUp(self):
        super().setUp()
        flydsl_utils._check_runtime_available.cache_clear()
        _get_flydsl_device_arch.cache_clear()

    def test_runtime_unavailable_when_package_missing(self):
        with mock.patch.object(flydsl_utils, "find_spec", return_value=None):
            reason = flydsl_utils._flydsl_runtime_unavailable_reason()
        self.assertIn("missing optional dependency", reason)

    def test_runtime_unavailable_when_mlir_missing(self):
        package_spec = SimpleNamespace(submodule_search_locations=["package"])
        with (
            mock.patch.object(flydsl_utils, "find_spec", return_value=package_spec),
            mock.patch.object(flydsl_utils, "_pathfinder_find_spec", return_value=None),
        ):
            reason = flydsl_utils._flydsl_runtime_unavailable_reason()
        self.assertIn("flydsl._mlir", reason)

    @contextlib.contextmanager
    def _mock_usable_flydsl_package(self):
        package_spec = SimpleNamespace(submodule_search_locations=["package"])
        with (
            mock.patch.object(flydsl_utils, "find_spec", return_value=package_spec),
            mock.patch.object(
                flydsl_utils, "_pathfinder_find_spec", return_value=SimpleNamespace()
            ),
            mock.patch.object(
                flydsl_utils,
                "_available_version",
                return_value=SimpleNamespace(release=(0, 3, 0)),
            ),
        ):
            yield

    def test_runtime_available_for_supported_version(self):
        with self._mock_usable_flydsl_package():
            reason = flydsl_utils._flydsl_runtime_unavailable_reason()
        self.assertIsNone(reason)

    def test_runtime_available_without_hip(self):
        self.addCleanup(flydsl_utils._check_runtime_available.cache_clear)
        with (
            self._mock_usable_flydsl_package(),
            mock.patch.object(torch.backends.cuda, "is_built", return_value=False),
            mock.patch.object(torch.version, "hip", None),
        ):
            self.assertTrue(flydsl_utils.runtime_available())

    def test_is_gfx950_device_resolves_cuda_devices_only(self):
        with mock.patch(
            "torch._inductor.codegen.flydsl.flydsl_scheduling._get_flydsl_device_arch",
            side_effect=AssertionError("arch queried for non-cuda device"),
        ):
            self.assertFalse(flydsl_utils.is_gfx950_device(None))
            self.assertFalse(flydsl_utils.is_gfx950_device(torch.device("cpu")))
            self.assertFalse(flydsl_utils.is_gfx950_device(torch.device("xpu", 0)))

        with mock.patch(
            "torch._inductor.codegen.flydsl.flydsl_scheduling._get_flydsl_device_arch",
            side_effect=lambda index: "gfx950" if index == 1 else "gfx942",
        ) as arch_probe:
            self.assertFalse(flydsl_utils.is_gfx950_device(torch.device("cuda")))
            self.assertTrue(flydsl_utils.is_gfx950_device(torch.device("cuda", 1)))
        calls = [call.args for call in arch_probe.call_args_list]
        self.assertEqual(calls, [(0,), (1,)])

    def test_unavailable_runtime_declines_choice(self):
        template_name = f"flydsl_unavailable_test_{id(self)}"
        self.addCleanup(FlyDSLTemplate.all_templates.pop, template_name, None)
        with (
            mock.patch.object(
                FlyDSLTemplate, "_template_from_string", return_value=mock.Mock()
            ),
            mock.patch.object(flydsl_utils, "runtime_available", return_value=False),
        ):
            template = FlyDSLTemplate(name=template_name, source="template")
            choices = []
            result = template.maybe_append_choice(choices)

        self.assertIsInstance(result, NotImplementedError)
        self.assertEqual(choices, [])

    def test_gen_defines(self):
        kernel = FlyDSLTemplateKernel(
            kernel_name="test_kernel",
            input_nodes=[],
            output_node=None,
        )
        defines = kernel.gen_defines(
            TILE_M=128,
            ENABLE_FEATURE=True,
            SCALE=1.5,
        )
        self.assertEqual(
            defines,
            (
                "TILE_M: fx.Constexpr = 128\n"
                "ENABLE_FEATURE: fx.Constexpr = True\n"
                "SCALE: fx.Constexpr = 1.5\n"
            ),
        )

    def test_render_includes_imports(self):
        template = mock.Mock()
        template.render.return_value = (
            "@flyc.kernel\ndef test_kernel_kernel():\n    pass\n"
        )
        kernel = FlyDSLTemplateKernel(
            kernel_name="test_kernel",
            input_nodes=[],
            output_node=None,
        )

        result = kernel.render(template, TILE_M=128)
        code = result.finalize_all()

        self.assertIsInstance(result, PartialRender)
        self.assertTrue(code.lstrip().startswith("import torch"))
        self.assertIn("import flydsl.compiler as flyc", code)
        self.assertIn("@flyc.kernel", code)

    def test_duplicate_template_name_is_rejected(self):
        template_name = f"flydsl_unique_test_{id(self)}"
        FlyDSLTemplate.all_templates.pop(template_name, None)

        try:
            with mock.patch.object(
                FlyDSLTemplate,
                "_template_from_string",
                return_value=mock.Mock(),
            ):
                FlyDSLTemplate(name=template_name, source="template1")
                FlyDSLTemplate(name=template_name, source="template1")
                with self.assertRaisesRegex(
                    AssertionError, f"duplicate template name, {template_name}"
                ):
                    FlyDSLTemplate(name=template_name, source="template2")
        finally:
            FlyDSLTemplate.all_templates.pop(template_name, None)

    def test_scheduling_disables_fusion(self):
        scheduling = FlyDSLScheduling(scheduler=None)
        node1 = mock.Mock()
        node2 = mock.Mock()

        self.assertFalse(scheduling.can_fuse_vertical(node1, node2))
        self.assertFalse(scheduling.can_fuse_horizontal(node1, node2))
        self.assertEqual(scheduling.get_backend_features(device=None), set())

    def test_scheduling_codegen_template_calls_kernel_wrapper(self):
        layout = FixedLayout(torch.device("cpu"), torch.float32, [1], [1])
        input_node = Buffer(name="input", layout=layout)
        output_node = Buffer(name="output", layout=layout)
        kernel = FlyDSLTemplateKernel(
            kernel_name="test_kernel",
            input_nodes=[input_node],
            output_node=output_node,
        )

        ftb = mock.Mock()
        ftb.make_kernel_render.return_value = (kernel, lambda: "source")
        template_node = mock.Mock(node=ftb)
        wrapper = mock.Mock()
        graph = SimpleNamespace(
            get_dtype=lambda _name: torch.float32,
            removed_buffers=OrderedSet(),
            scheduler=None,
            wrapper_code=wrapper,
        )
        scheduling = FlyDSLScheduling(scheduler=mock.Mock())

        with (
            V.set_graph_handler(graph),
            mock.patch.object(scheduling, "is_flydsl_template", return_value=True),
            mock.patch.object(
                scheduling, "_build_precompile_metadata", return_value=None
            ),
            mock.patch.object(
                scheduling, "define_kernel", return_value="generated_kernel"
            ),
            mock.patch.object(scheduling, "codegen_comment"),
            mock.patch.object(scheduling, "free_buffers_in_scheduler"),
        ):
            kernel.def_kernel("input")
            scheduling.codegen_template(template_node, [], [])

        wrapper.generate_kernel_call.assert_called_once()
        self.assertTrue(wrapper.generate_kernel_call.call_args.kwargs["triton"])
        template_node.mark_run.assert_called_once()

    def test_scheduling_caches_device_arch(self):
        props = mock.Mock(gcnArchName="gfx950:sramecc+:xnack-")
        with (
            mock.patch.dict(
                os.environ,
                {"FLYDSL_GPU_ARCH": "", "HSA_OVERRIDE_GFX_VERSION": ""},
            ),
            mock.patch("torch.cuda.is_available", return_value=True),
            mock.patch("torch.cuda.get_device_properties", return_value=props) as get,
        ):
            self.assertEqual(FlyDSLScheduling._build_flydsl_gpu_arch(0), "gfx950")
            self.assertEqual(FlyDSLScheduling._build_flydsl_gpu_arch(0), "gfx950")
            get.assert_called_once_with(0)

    @parametrize(
        "env,cuda_available,gcn_arch,expected",
        (
            (
                {
                    "FLYDSL_GPU_ARCH": "gfx950:sramecc+:xnack-",
                    "HSA_OVERRIDE_GFX_VERSION": "",
                },
                False,
                None,
                "gfx950",
            ),
            (
                {"FLYDSL_GPU_ARCH": "", "HSA_OVERRIDE_GFX_VERSION": "9.0.10"},
                False,
                None,
                "gfx90a",
            ),
            (
                {"FLYDSL_GPU_ARCH": "", "HSA_OVERRIDE_GFX_VERSION": ""},
                False,
                None,
                None,
            ),
            (
                {"FLYDSL_GPU_ARCH": "", "HSA_OVERRIDE_GFX_VERSION": "9.0.x"},
                True,
                "gfx942:xnack-",
                "gfx942",
            ),
        ),
    )
    def test_scheduling_resolves_gpu_arch(
        self, env, cuda_available, gcn_arch, expected
    ):
        props = mock.Mock(gcnArchName=gcn_arch)
        with (
            mock.patch.dict(os.environ, env),
            mock.patch("torch.cuda.is_available", return_value=cuda_available),
            mock.patch(
                "torch.cuda.get_device_properties", return_value=props
            ) as get_properties,
        ):
            self.assertEqual(
                FlyDSLScheduling._build_flydsl_gpu_arch(device_index=0),
                expected,
            )
        if cuda_available:
            get_properties.assert_called_once_with(0)
        else:
            get_properties.assert_not_called()

    def test_precompile_metadata_requires_defined_signature(self):
        scheduling = FlyDSLScheduling(scheduler=None)
        kernel = SimpleNamespace(
            _template_signature_defined=False,
            _template_input_args=[],
        )
        layout = SimpleNamespace(
            size=[1],
            stride=[1],
            dtype=torch.float32,
            device=torch.device("cpu"),
        )

        self.assertIsNone(
            scheduling._build_precompile_metadata(
                kernel, SimpleNamespace(layout=layout)
            )
        )

    @parametrize(
        "input_names",
        (
            (),
            ("mat1", "mat2", "scale_a", "scale_b"),
            ("mat1", "mat2", "scale_a", "scale_b", "bias"),
        ),
    )
    def test_precompile_metadata_supports_inputs(self, input_names):
        scheduling = FlyDSLScheduling(scheduler=None)
        layout = FixedLayout(torch.device("cpu"), torch.float32, [1], [1])
        kernel = FlyDSLTemplateKernel(
            kernel_name="metadata",
            input_nodes=[Buffer(name=name, layout=layout) for name in input_names],
            output_node=Buffer(name="output", layout=layout),
        )
        graph = SimpleNamespace(
            removed_buffers=OrderedSet(),
            scheduler=None,
        )

        with (
            V.set_graph_handler(graph),
            mock.patch("torch.cuda.is_available", return_value=False),
        ):
            kernel.def_kernel(*input_names)
            metadata = scheduling._build_precompile_metadata(
                kernel, SimpleNamespace(layout=layout)
            )

        self.assertIsNotNone(metadata)
        names = (*input_names, "output")
        self.assertEqual(metadata["precompile_shapes"], {name: [1] for name in names})
        self.assertEqual(metadata["precompile_strides"], {name: [1] for name in names})
        self.assertEqual(metadata["precompile_dtypes"], dict.fromkeys(names, "float32"))

    @parametrize(
        "size,dtype,stride,offset,n",
        (
            ([1, 64, 128], torch.float16, [8192, 128, 1], 0, 64),
            ([64, 128], torch.float32, [128, 1], 0, 64),
            ([64, 128], torch.float16, [129, 1], 0, 64),
            ([64, 128], torch.float16, [128, 1], 1, 64),
            ([64, 72], torch.float16, [72, 1], 0, 64),
        ),
    )
    def test_mm_gate_rejects_invalid_inputs(self, size, dtype, stride, offset, n):
        def node(size, stride, offset=0):
            return SimpleNamespace(
                get_size=lambda: size,
                get_stride=lambda: stride,
                get_dtype=lambda: dtype,
                get_layout=lambda: SimpleNamespace(offset=offset),
            )

        mat1 = node(size, stride, offset)
        mat2 = node([128, n], [1, 128])
        layout = SimpleNamespace(stride=[n, 1], dtype=dtype, device=torch.device("cpu"))
        sizevars = SimpleNamespace(
            statically_known_equals=lambda x, y: x == y,
            statically_known_multiple_of=lambda x, y: x % y == 0,
        )
        with (
            V.set_graph_handler(SimpleNamespace(sizevars=sizevars)),
            mock.patch.object(mm, "use_flydsl_gemm_template", return_value=True),
            mock.patch.object(mm, "is_gfx950_device", return_value=True),
            mock.patch.object(mm, "is_unaligned", return_value=False),
        ):
            result = mm.get_flydsl_mm_template_kwargs(layout, mat1, mat2, True, True)
            self.assertEqual(result, [])

    def test_grouped_mm_kwargs_pass_xcc_count(self):
        from torch._inductor.heuristics.template import flydsl as flydsl_heuristics
        from torch._inductor.kernel import mm_grouped
        from torch._inductor.kernel.vendored_templates.flydsl import (
            kernels as flydsl_kernels,
        )

        device = torch.device("cuda", 1)

        def node(size):
            return SimpleNamespace(
                get_size=lambda: size,
                get_dtype=lambda: torch.bfloat16,
                get_device_or_error=lambda: device,
            )

        gemm_config = {"TILE_M": 128}
        with (
            mock.patch.object(
                mm_grouped, "flydsl_xcc_count", return_value=4
            ) as xcc_count,
            mock.patch.dict(
                flydsl_kernels.__dict__, {"GEMM_DTYPE_BF16": 2, "GEMM_DTYPE_FP16": 3}
            ),
            mock.patch.object(
                flydsl_heuristics,
                "get_grouped_gemm_configs",
                return_value=[gemm_config],
            ),
            mock.patch.object(
                flydsl_heuristics,
                "is_grouped_gemm_config_valid_for_shape",
                return_value=True,
            ),
        ):
            mat_a, mat_b = node([512, 128]), node([4, 128, 256])
            result = mm_grouped.get_flydsl_grouped_mm_template_kwargs(mat_a, mat_b)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["NUM_XCCS"], 4)
        xcc_count.assert_called_once_with(device)

    @parametrize("xcc_count,expected", ((None, 4), (0, 4), (1, 1), (2, 2)))
    @parametrize("index,resolved_index", ((None, 0), (1, 1)))
    def test_flydsl_xcc_count(self, xcc_count, expected, index, resolved_index):
        from torch._inductor.utils import flydsl_xcc_count

        # Without a reported XCC count, 128 CUs at 32 CUs per XCC gives 4.
        props = SimpleNamespace(multi_processor_count=128, xcc_count=xcc_count)
        with mock.patch.object(
            DeviceProperties, "create", return_value=props
        ) as create:
            self.assertEqual(flydsl_xcc_count(torch.device("cuda", index)), expected)
        create.assert_called_once_with(torch.device("cuda", resolved_index))

    @parametrize(
        "a_is_transposed,b_is_transposed",
        ((False, False), (False, True), (True, False), (True, True)),
    )
    def test_mm_gate_accepts_all_layouts(self, a_is_transposed, b_is_transposed):
        from torch._inductor.heuristics.template import flydsl as flydsl_heuristics
        from torch._inductor.kernel.vendored_templates.flydsl import (
            kernels as flydsl_kernels,
        )

        def node(size, stride):
            return SimpleNamespace(
                get_size=lambda: size,
                get_stride=lambda: stride,
                get_dtype=lambda: torch.bfloat16,
                get_layout=lambda: SimpleNamespace(offset=0),
            )

        m = 64
        n = 40
        k = 128
        layout = SimpleNamespace(
            stride=[n, 1],
            dtype=torch.bfloat16,
            device=torch.device("cpu"),
        )
        sizevars = SimpleNamespace(
            statically_known_equals=lambda x, y: x == y,
            statically_known_multiple_of=lambda x, y: x % y == 0,
        )
        gemm_config = {"TILE_M": 128}

        with (
            V.set_graph_handler(SimpleNamespace(sizevars=sizevars)),
            mock.patch.object(mm, "use_flydsl_gemm_template", return_value=True),
            mock.patch.object(mm, "is_gfx950_device", return_value=True),
            mock.patch.object(mm, "is_unaligned", return_value=False),
            mock.patch.object(mm, "flydsl_xcc_count", return_value=4) as xcc_count,
            mock.patch.object(
                flydsl_heuristics, "get_gemm_configs", return_value=[gemm_config]
            ) as get_configs,
            mock.patch.object(
                flydsl_heuristics,
                "is_gemm_config_valid_for_shape",
                return_value=True,
            ) as validate,
            mock.patch.dict(
                flydsl_kernels.__dict__,
                {
                    "GEMM_DTYPE_BF16": 2,
                    "GEMM_DTYPE_FP16": 3,
                    "GEMM_DTYPE_MXFP4": 4,
                    "GEMM_DTYPE_MXFP8": 5,
                },
            ),
        ):
            mat1_stride = [1, m] if a_is_transposed else [k, 1]
            mat2_stride = [1, k] if b_is_transposed else [n, 1]
            result = mm.get_flydsl_mm_template_kwargs(
                layout,
                node([m, k], mat1_stride),
                node([k, n], mat2_stride),
                True,
                True,
            )

            self.assertEqual(len(result), 1)
            self.assertEqual(result[0]["A_IS_TRANSPOSED"], a_is_transposed)
            self.assertEqual(result[0]["B_IS_TRANSPOSED"], b_is_transposed)
            self.assertEqual(result[0]["NUM_XCCS"], 4)
            xcc_count.assert_called_once_with(layout.device)
            get_configs.assert_called_once_with(m, n, k, None)
            validate.assert_called_once_with(
                m,
                n,
                k,
                2,
                gemm_config,
                a_is_transposed=a_is_transposed,
                b_is_transposed=b_is_transposed,
            )

    @unittest.skipIf(not flydsl_utils.runtime_available(), "FlyDSL runtime unavailable")
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA/ROCm not available")
    @unittest.skipIf(torch.version.hip is None, "requires ROCm")
    @parametrize(
        "m,n,a_is_transposed,b_is_transposed,expected",
        (
            (64, 40, False, False, True),
            (64, 36, False, True, False),
            (70, 40, True, True, False),
        ),
    )
    def test_gemm_config_shape_alignment(
        self, m, n, a_is_transposed, b_is_transposed, expected
    ):
        from torch._inductor.heuristics.template import flydsl as flydsl_heuristics

        if not flydsl_utils.runtime_available():
            self.skipTest("FlyDSL runtime unavailable")
        if _get_flydsl_device_arch(torch.cuda.current_device()) != "gfx950":
            self.skipTest("requires gfx950")

        from torch._inductor.kernel.vendored_templates.flydsl.kernels import (
            GEMM_DTYPE_BF16,
        )

        gemm_config = asdict(flydsl_heuristics.FlyDSLGemmConfig())
        self.assertEqual(
            flydsl_heuristics.is_gemm_config_valid_for_shape(
                m,
                n,
                128,
                GEMM_DTYPE_BF16,
                gemm_config,
                a_is_transposed=a_is_transposed,
                b_is_transposed=b_is_transposed,
            ),
            expected,
        )

    @unittest.skipIf(
        not _vendored_rocm_flydsl_available(), "requires ROCm FlyDSL runtime"
    )
    @parametrize("exhaustive", (False, True))
    def test_gemm_config_validation(self, exhaustive):
        if not _vendored_rocm_flydsl_available():
            self.skipTest("requires ROCm FlyDSL runtime")
        from torch._inductor.heuristics.template import flydsl as h
        from torch._inductor.kernel.vendored_templates.flydsl.kernels import (
            gemm_gfx950 as gemm,
        )

        search_space = "EXHAUSTIVE" if exhaustive else "DEFAULT"

        def check(tile, dtype, error=None):
            cfg = asdict(h.FlyDSLGemmConfig(*tile))
            kw = dict(dtype_id=dtype, **{k.lower(): v for k, v in cfg.items()})
            with self.subTest(tile=tile, dtype=dtype):
                if error:
                    with self.assertRaisesRegex(ValueError, error):
                        gemm.make_gemm_gfx950_param(**kw)
                self.assertEqual(
                    gemm.make_gemm_param_and_validate(1024, 256, 4096, kw) is None,
                    error is not None,
                )

        cases = (
            ((128, 128, 64, 3, 2, 2, 0, True), "stages=2"),
            ((128, 128, 64, 2, 1, 2, 0, True), "m_waves=2"),
            ((128, 128, 64, 2, 2, 1, 0, True), "n_waves>=2"),
            ((129, 128, 64, 2, 2, 2, 0, True), "even"),
            ((128, 129, 64, 2, 2, 2, 0, True), "even"),
            ((96, 128, 64, 2, 2, 2, 0, True), "half tiles"),
            ((128, 96, 64, 2, 2, 2, 0, True), "half tiles"),
            ((128, 68, 64, 2, 2, 2, 0), "C-shuffle"),
            ((64, 64, 64, 6, 1, 1, 0), "vmcnt"),
        )
        with mock.patch.object(gemm, "get_rocm_arch", return_value="gfx950"):
            for fmt in (None, "mxfp4", "mxfp8"):
                baseline = asdict(
                    h._BASELINE_CONFIG[fmt] if fmt else h.FlyDSLGemmConfig()
                )
                for enabled in (False, True):
                    with inductor_config.patch(
                        flydsl_enable_autotuning=enabled,
                        max_autotune_gemm_search_space=search_space,
                    ):
                        for k in (2048, 4096, 8192):
                            configs = h.get_gemm_configs(8192, 8192, k, fmt)
                            self.assertTrue(configs)
                            pruned = enabled and k >= 4096
                            self.assertEqual(baseline in configs, not pruned)
                            if not enabled:
                                self.assertEqual(configs, [baseline])
            for tile, error in cases:
                check(tile, gemm.GEMM_DTYPE_BF16, error)
            for dtype in gemm.GEMM_DTYPE_MMA:
                for n in (64, 256):
                    check((128, n, 128, 2, 2, 2, 0, True), dtype, "half_block_n")
            for dtype in (gemm.GEMM_DTYPE_MXFP8, gemm.GEMM_DTYPE_MXFP4):
                check((128, 128, 65, 2, 2, 2, 0), dtype, "scale block")
                for tile in (
                    (256, 128, 128, 2, 1, 2, 0),
                    (128, 256, 128, 2, 2, 1, 0),
                    (384, 128, 128, 2, 2, 2, 0, True),
                ):
                    check(tile, dtype, "register budget")
                for hti in (False, True):
                    check((256, 128, 128, 2, 2, 2, 0, hti), dtype)
        with mock.patch.object(gemm, "get_rocm_arch", return_value="gfx1100"):
            check(
                (128, 128, 64, 2, 2, 2, 0, True),
                gemm.GEMM_DTYPE_BF16,
                "unsupported ROCm architecture: gfx1100",
            )

    def test_compiled_cache_keys_on_device_and_param(self):
        jit_func = SimpleNamespace()
        compiled = mock.Mock()
        compiler = mock.Mock(return_value=compiled)

        def invoke(device_index):
            dispatch = SimpleNamespace(device=SimpleNamespace(index=device_index))
            return run_cached_flydsl(
                jit_func,
                object(),
                constexpr_param=_CacheParam(),
                compiler=compiler,
                dispatch_args=(dispatch,),
            )

        first = invoke(0)
        with mock.patch(
            "torch._inductor.runtime.flydsl_cache._compiled_cache_lock"
        ) as cache_lock:
            second = invoke(0)
        third = invoke(1)

        self.assertIs(first, compiled)
        self.assertIs(second, compiled)
        self.assertIs(third, compiled)
        cache_lock.__enter__.assert_not_called()
        self.assertEqual(compiler.call_count, 2)
        compiled.assert_called_once()

    def test_lazy_template_launcher(self):
        launchers = [object(), object(), object()]
        factory = mock.Mock(side_effect=launchers)
        lazy_launcher = LazyFlyDSLLauncher(factory)
        device_0 = SimpleNamespace(type="cuda", index=0)
        device_1 = SimpleNamespace(type="cuda", index=1)
        with mock.patch("os.getpid", return_value=100):
            self.assertIs(lazy_launcher.get(device_0), launchers[0])
            self.assertIs(lazy_launcher.get(device_0), launchers[0])
            self.assertIs(lazy_launcher.get(device_1), launchers[1])
        with mock.patch("os.getpid", return_value=101):
            self.assertIs(lazy_launcher.get(device_0), launchers[2])
        self.assertEqual(factory.call_count, 3)

    @parametrize("compile_only", (False, True))
    def test_run_flydsl_template(self, compile_only):
        jit_func = SimpleNamespace()
        dispatch = mock.Mock()

        def compiler(_jit_func, *args):
            if not compile_only:
                dispatch(*args)
            return dispatch

        compiler_mock = mock.Mock(side_effect=compiler)
        converted = []

        def convert(tensor):
            converted.append(tensor)
            return _CacheParam(str(id(tensor)))

        tensor = SimpleNamespace(device=SimpleNamespace(index=0))
        args = (tensor, object(), 0)
        env = {
            "COMPILE_ONLY": "1" if compile_only else "0",
            "FLYDSL_COMPILE_ONLY": "1" if compile_only else "0",
        }
        with mock.patch.dict(os.environ, env):
            run_flydsl_template(
                jit_func,
                args,
                compiler=compiler_mock,
                tensor_converter=convert,
            )
            run_flydsl_template(
                jit_func,
                args,
                compiler=compiler_mock,
                tensor_converter=convert,
            )
        self.assertEqual(compiler_mock.call_count, 2 if compile_only else 1)
        self.assertEqual(dispatch.call_count, 0 if compile_only else 2)
        self.assertEqual(len(converted), 4 if compile_only else 3)

    def test_precompile_flydsl_template(self):
        from torch._subclasses.fake_tensor import is_fake_tensor

        def kernel(mat1, bias, output, stream):
            self.assertTrue(is_fake_tensor(mat1))
            self.assertEqual(mat1.shape, (2, 3))
            self.assertEqual(bias.dtype, torch.float32)
            self.assertEqual(output.stride(), (3, 1))
            self.assertEqual(stream, 0)
            self.assertEqual(os.environ["COMPILE_ONLY"], "1")
            self.assertEqual(os.environ["FLYDSL_COMPILE_ONLY"], "1")

        metadata = {
            "mat1": ((2, 3), (4, 1), "bfloat16"),
            "bias": ((3,), (1,), "float32"),
            "output": ((2, 3), (3, 1), "bfloat16"),
        }
        precompile_flydsl_template(
            kernel,
            ("mat1", "bias"),
            {name: values[0] for name, values in metadata.items()},
            {name: values[1] for name, values in metadata.items()},
            {name: values[2] for name, values in metadata.items()},
            "gfx950",
        )

    def test_compiled_cache_compiles_for_device_arch(self):
        """A cold compile targets the dispatch device's arch, not a guess."""
        seen_arch = []

        def compiler(jit_func, *args):
            seen_arch.append(os.environ.get("FLYDSL_GPU_ARCH"))
            return mock.Mock()

        def invoke(key):
            dispatch = SimpleNamespace(device=SimpleNamespace(type="cuda", index=0))
            run_cached_flydsl(
                SimpleNamespace(),
                object(),
                constexpr_param=_CacheParam(key),
                compiler=compiler,
                dispatch_args=(dispatch,),
            )

        props = SimpleNamespace(gcnArchName="gfx950:sramecc+:xnack-")
        with mock.patch("torch.cuda.get_device_properties", return_value=props):
            with mock.patch.dict(os.environ, {"FLYDSL_GPU_ARCH": ""}):
                invoke("detected")
                # Scoped to the compile: the process environment is untouched.
                self.assertEqual(os.environ["FLYDSL_GPU_ARCH"], "")
            with mock.patch.dict(os.environ, {"FLYDSL_GPU_ARCH": "gfx942"}):
                invoke("explicit")
        self.assertEqual(seen_arch, ["gfx950", "gfx942"])

    def test_compiled_cache_serializes_same_param(self):
        jit_func = SimpleNamespace()
        compile_started = threading.Event()
        allow_compile = threading.Event()
        compiled = mock.Mock()
        compile_calls = 0

        def compiler(*args):
            nonlocal compile_calls
            compile_calls += 1
            compile_started.set()
            self.assertTrue(allow_compile.wait(5))
            return compiled

        def invoke(value):
            return run_cached_flydsl(
                jit_func,
                object(),
                constexpr_param=_CacheParam(),
                compiler=compiler,
                dispatch_args=(value,),
            )

        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(invoke, "first")
            self.assertTrue(compile_started.wait(5))
            second = pool.submit(invoke, "second")
            allow_compile.set()
            self.assertIs(first.result(), compiled)
            self.assertIs(second.result(), compiled)

        self.assertEqual(compile_calls, 1)
        compiled.assert_called_once_with("second")

    @unittest.skipUnless(flydsl_utils.runtime_available(), "FlyDSL unavailable")
    def test_launcher_cache_keys_cover_kernel_sources(self):
        # FlyDSL 0.3.4.1 keys its disk cache on a launcher's source and the
        # globals it reads, and its scan misses __barrier behind the grouped
        # launcher's lambdas, so the launchers read a hash of the kernel files.
        from torch._inductor.kernel.vendored_templates.flydsl.kernels import (
            gemm_gfx950 as gemm,
            grouped_gemm_gfx950 as grouped,
        )

        for launcher in (
            gemm.gemm_gfx950,
            gemm.gemm_mxfp_gfx950,
            grouped.launch_gemm_gfx950_grouped,
        ):
            with self.subTest(launcher=launcher.func.__name__):
                self.assertIn("_KERNEL_SOURCE_KEY", launcher.func.__code__.co_names)

    @parametrize("raises", (False, True))
    def test_precompile_flydsl_restores_environment(self, raises):
        from torch._inductor.runtime.flydsl_cache import precompile_flydsl
        from torch._subclasses.fake_tensor import is_fake_tensor

        seen = []

        def kernel(*, mat1, output, stream, compile_only):
            self.assertTrue(is_fake_tensor(mat1))
            self.assertEqual(mat1.shape, (2, 3))
            self.assertEqual(mat1.stride(), (4, 1))
            self.assertEqual(output.dtype, torch.bfloat16)
            self.assertTrue(compile_only)
            self.assertEqual(stream, 0)
            self.assertEqual(os.environ["COMPILE_ONLY"], "1")
            self.assertEqual(os.environ["FLYDSL_GPU_ARCH"], "gfx950")
            seen.append(True)
            if raises:
                raise RuntimeError("compile failed")

        with mock.patch.dict(
            os.environ, {"COMPILE_ONLY": "0", "FLYDSL_GPU_ARCH": "gfx942"}
        ):

            def precompile():
                precompile_flydsl(
                    kernel,
                    {"mat1": (2, 3), "output": (2, 5)},
                    {"mat1": (4, 1), "output": (5, 1)},
                    {"mat1": "float32", "output": "bfloat16"},
                    "gfx950",
                )

            if raises:
                with self.assertRaisesRegex(RuntimeError, "compile failed"):
                    precompile()
            else:
                precompile()
            self.assertEqual(os.environ["COMPILE_ONLY"], "0")
            self.assertEqual(os.environ["FLYDSL_GPU_ARCH"], "gfx942")
        self.assertEqual(seen, [True])

    @unittest.skipIf(
        not _vendored_rocm_flydsl_available(), "requires ROCm FlyDSL runtime"
    )
    def test_flydsl_mxfp8_precompile_fake_tensors(self):
        if not _vendored_rocm_flydsl_available():
            self.skipTest("requires ROCm FlyDSL runtime")
        import flydsl.compiler as flyc
        import flydsl.expr as fx
        import jinja2

        from torch._inductor.kernel.mm_common import load_kernel_template

        namespace = dict(
            torch=torch,
            flyc=flyc,
            fx=fx,
            GEMM_M=256,
            GEMM_N=256,
            GEMM_K=512,
            GEMM_G=2,
            GEMM_DTYPE_ID=2,
            TILE_M=128,
            TILE_N=128,
            TILE_K=64,
            STAGES=2,
            M_WAVES=1,
            N_WAVES=4,
            GROUP_M=0,
            USE_HALF_TILE_INTERLEAVED=False,
            A_IS_TRANSPOSED=False,
            B_IS_TRANSPOSED=True,
            BLOCK_R=64,
            BLOCK_C=128,
        )
        source = jinja2.Template(
            load_kernel_template("flydsl_mxfp8_grouped_mm")
        ).render(
            gen_defines=lambda: "",
            def_kernel=lambda *names: f"def kernel_main({','.join(names)}, output, stream):",
            get_output=lambda: "output",
            kernel_name="kernel",
        )
        exec(compile(source, "<flydsl precompile test>", "exec"), namespace)
        shapes = {
            "mat1": (256, 512),
            "mat2": (2, 512, 256),
            "offs": (2,),
            "scale_a": (256, 16),
            "scale_b": (2, 4096),
            "output": (256, 256),
        }
        strides = {
            "mat1": (512, 1),
            "mat2": (131072, 1, 512),
            "offs": (1,),
            "scale_a": (16, 1),
            "scale_b": (4096, 1),
            "output": (256, 1),
        }
        dtypes = {
            "mat1": "float8_e4m3fn",
            "mat2": "float8_e4m3fn",
            "offs": "int32",
            "scale_a": "float8_e8m0fnu",
            "scale_b": "float8_e8m0fnu",
            "output": "bfloat16",
        }
        # Exercise the real compiler with metadata only, including on hosts
        # without a GPU. A normal flyc.compile call attempts to execute.
        with mock.patch.object(
            torch.cuda,
            "get_device_properties",
            side_effect=AssertionError("device queried"),
        ):
            namespace["kernel_precompile"](
                shapes, strides, dtypes, flydsl_gpu_arch="gfx950"
            )

    @unittest.skipIf(
        not _vendored_rocm_flydsl_available(), "requires ROCm FlyDSL runtime"
    )
    def test_flydsl_mxfp8_wgrad_precompile_fake_tensors(self):
        if not _vendored_rocm_flydsl_available():
            self.skipTest("requires ROCm FlyDSL runtime")
        import flydsl.compiler as flyc
        import flydsl.expr as fx

        namespace = self._exec_mxfp8_wgrad_template(torch=torch, flyc=flyc, fx=fx)
        shapes = {
            "mat1": (256, 512),
            "mat2": (512, 384),
            "scale_a": (256, 16),
            "scale_b": (384, 16),
            "offs": (2,),
            "output": (2, 256, 384),
        }
        strides = {
            "mat1": (512, 1),
            "mat2": (1, 512),
            "scale_a": (16, 1),
            "scale_b": (16, 1),
            "offs": (1,),
            "output": (256 * 384, 384, 1),
        }
        dtypes = {
            "mat1": "float8_e4m3fn",
            "mat2": "float8_e4m3fn",
            "scale_a": "float8_e8m0fnu",
            "scale_b": "float8_e8m0fnu",
            "offs": "int32",
            "output": "bfloat16",
        }
        # Metadata only: the compile must not query the device.
        with mock.patch.object(
            torch.cuda,
            "get_device_properties",
            side_effect=AssertionError("device queried"),
        ):
            namespace["kernel_precompile"](
                shapes, strides, dtypes, flydsl_gpu_arch="gfx950"
            )

    @unittest.skipIf(
        not _vendored_rocm_flydsl_available(), "requires ROCm FlyDSL runtime"
    )
    def test_flydsl_mxfp8_template_rejects_mismatched_scale_rows(self):
        """The lowering may serve a dynamic token dim without proving A and its
        scales agree, so the template checks it before launching."""
        if not _vendored_rocm_flydsl_available():
            self.skipTest("requires ROCm FlyDSL runtime")
        import jinja2

        from torch._inductor.kernel.mm_common import load_kernel_template

        source = jinja2.Template(
            load_kernel_template("flydsl_mxfp8_grouped_mm")
        ).render(
            gen_defines=lambda: "",
            def_kernel=lambda *names: (
                f"def kernel_main({','.join(names)}, output, stream):"
            ),
            get_output=lambda: "output",
            kernel_name="kernel",
        )
        namespace = dict(GEMM_K=512, GEMM_N=256, GEMM_G=2, BLOCK_R=64, BLOCK_C=128)
        exec(compile(source, "<flydsl scale rows test>", "exec"), namespace)
        namespace["launch_mxfp8_grouped_gemm_gfx950"] = launch = mock.Mock()
        output = torch.empty(256, 256)
        mat1 = torch.empty(256, 512)
        mat2 = torch.empty(2, 512, 256)
        offs = torch.empty(2)
        scale_b = torch.empty(2, 4096)
        with self.assertRaisesRegex(ValueError, "scale_a has 224 rows"):
            namespace["kernel_main"](
                mat1, mat2, torch.empty(224, 16), scale_b, offs, output, stream=0
            )
        launch.assert_not_called()
        namespace["kernel_main"](
            mat1, mat2, torch.empty(256, 16), scale_b, offs, output, stream=0
        )
        launch.assert_called_once()

    @parametrize("block_m", (2, 4, 8))
    def test_grouped_row_tile_upper_bound(self, block_m):
        from itertools import product

        from torch._inductor.kernel.vendored_templates.flydsl.kernels.grouped_config import (
            grouped_row_tiles_upper_bound,
        )

        for total in range(9):
            for groups in range(1, 5):
                actual_max = max(
                    sum((rows + block_m - 1) // block_m for rows in partition)
                    for partition in product(range(total + 1), repeat=groups)
                    if sum(partition) == total
                )
                self.assertEqual(
                    grouped_row_tiles_upper_bound(total, groups, block_m),
                    actual_max,
                )

    def test_precompile_flydsl_concurrent_dispatch(self):
        from torch._inductor.runtime.flydsl_cache import precompile_flydsl

        precompile_started = threading.Event()
        release_precompile = threading.Event()
        cold_started = threading.Event()
        cold_compiler_started = threading.Event()
        warm_dispatch = mock.Mock()
        cold_jit = SimpleNamespace()

        def precompile_kernel(**kwargs):
            precompile_started.set()
            self.assertTrue(release_precompile.wait(5))

        def cold_compiler(*args):
            cold_compiler_started.set()
            self.assertNotEqual(os.environ.get("COMPILE_ONLY"), "1")
            return mock.Mock()

        def cold_launch():
            cold_started.set()
            return run_cached_flydsl(
                cold_jit,
                constexpr_param=_CacheParam(),
                compiler=cold_compiler,
                dispatch_args=(dispatch,),
            )

        # Supply a dispatch argument because the cache keys include its device.
        dispatch = SimpleNamespace(device=SimpleNamespace(index=0))
        warm_jit = SimpleNamespace()
        run_cached_flydsl(
            warm_jit,
            constexpr_param=_CacheParam(),
            compiler=lambda *args: warm_dispatch,
            dispatch_args=(dispatch,),
        )
        with ThreadPoolExecutor(max_workers=2) as pool:
            precompile = pool.submit(precompile_flydsl, precompile_kernel, {}, {}, {})
            try:
                self.assertTrue(precompile_started.wait(5))
                run_cached_flydsl(
                    warm_jit,
                    constexpr_param=_CacheParam(),
                    compiler=mock.Mock(
                        side_effect=AssertionError("unexpected compile")
                    ),
                    dispatch_args=(dispatch,),
                )
                warm_dispatch.assert_called_once_with(dispatch)
                cold = pool.submit(cold_launch)
                self.assertTrue(cold_started.wait(5))
                self.assertFalse(cold_compiler_started.wait(0.05))
            finally:
                release_precompile.set()
            precompile.result()
            cold.result()

    def _assert_compiled_mm(
        self,
        a,
        b,
        *,
        expect_flydsl: bool | None = True,
        transpose_rhs: bool = True,
    ):
        from torch._inductor.utils import run_and_get_code

        def fn(lhs, rhs):
            return torch.mm(lhs, rhs.t() if transpose_rhs else rhs)

        torch._dynamo.reset()
        result, (code,) = run_and_get_code(torch.compile(fn, backend="inductor"), a, b)
        assertion = self.assertIn if expect_flydsl else self.assertNotIn
        assertion("async_compile.flydsl", code)
        self.assertEqual(result, fn(a, b), atol=3e-2, rtol=3e-2)
        return code

    def _assert_compiled_grouped_mm(self, a, b, offs, *, expect_flydsl: bool = True):
        from torch._inductor.utils import run_and_get_code

        def fn(a, b, offs):
            return F.grouped_mm(a, b, offs=offs)

        torch._dynamo.reset()
        result, (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor"), a, b, offs
        )
        assertion = self.assertIn if expect_flydsl else self.assertNotIn
        assertion("async_compile.flydsl", code)
        self.assertEqual(result, fn(a, b, offs), atol=3e-2, rtol=3e-2)
        return code

    @unittest.skipIf(not flydsl_utils.runtime_available(), "FlyDSL runtime unavailable")
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA/ROCm not available")
    @unittest.skipIf(torch.version.hip is None, "requires ROCm")
    @torch._inductor.config.patch(
        max_autotune_gemm=True,
        max_autotune_gemm_backends="FLYDSL",
    )
    def test_flydsl_gemm_transposed_rhs_e2e(self):
        if not flydsl_utils.runtime_available():
            self.skipTest("FlyDSL runtime unavailable")

        cases = (
            (torch.bfloat16, 32, 128, 128),
            (torch.float16, 32, 128, 128),
            (torch.bfloat16, 32, 256, 128),
            (torch.bfloat16, 48, 96, 96),
        )
        for dtype, m, n, k in cases:
            with self.subTest(dtype=dtype, m=m, n=n, k=k):
                a = torch.randn(m, k, device="cuda", dtype=dtype)
                b = torch.randn(n, k, device="cuda", dtype=dtype)
                code = self._assert_compiled_mm(a, b)
                self.assertIn(".mark_layout_dynamic()", code)
                self.assertNotIn("mat2.transpose(0, 1)", code)
                self.assertRegex(
                    code, r"tensor_args\s*=\s*\(\s*output\s*,\s*mat1\s*,\s*mat2\s*\)"
                )
                self.assertIn("_inductor_tensor_arg(arg) for arg in tensor_args", code)
                self.assertIn(".run(", code)
                self.assertIn("TILE_M: fx.Constexpr", code)

    @unittest.skipIf(not flydsl_utils.runtime_available(), "FlyDSL runtime unavailable")
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA/ROCm not available")
    @unittest.skipIf(torch.version.hip is None, "requires ROCm")
    @parametrize(
        "layout,dtype,k,tile_size,tile_k,use_half_tile_interleaved",
        (
            ("nn", torch.bfloat16, 96, 128, 64, False),
            ("nt", torch.bfloat16, 96, 128, 64, False),
            ("tn", torch.bfloat16, 96, 128, 64, False),
            ("tt", torch.bfloat16, 96, 128, 64, False),
            ("nn", torch.bfloat16, 96, 128, 64, True),
            ("nt", torch.bfloat16, 96, 128, 64, True),
            ("tn", torch.bfloat16, 96, 128, 64, True),
            ("tt", torch.bfloat16, 96, 128, 64, True),
            ("nn", torch.float16, 128, 128, 64, False),
            ("tn", torch.float16, 128, 128, 64, False),
            ("tt", torch.float16, 128, 128, 64, False),
            ("nn", torch.float16, 128, 128, 64, True),
            ("tn", torch.float16, 128, 128, 64, True),
            ("tt", torch.float16, 128, 128, 64, True),
            ("tt", torch.bfloat16, 96, 256, 64, False),
            ("nt", torch.bfloat16, 128, 128, 128, False),
            ("nt", torch.bfloat16, 256, 64, 256, False),
        ),
    )
    @torch._inductor.config.patch(
        max_autotune_gemm=True,
        max_autotune_gemm_backends="FLYDSL",
        flydsl_enable_autotuning=True,
    )
    def test_flydsl_gemm_all_layouts_accuracy(
        self, layout, dtype, k, tile_size, tile_k, use_half_tile_interleaved
    ):
        from torch._inductor.heuristics.template import flydsl as flydsl_heuristics

        if not flydsl_utils.runtime_available():
            self.skipTest("FlyDSL runtime unavailable")
        if _get_flydsl_device_arch(torch.cuda.current_device()) != "gfx950":
            self.skipTest("requires gfx950")

        m = 64
        n = 40
        # HTI halves the 128 tile, covering 64-, 128-, and 256-row LDS layouts.
        waves = 2 if use_half_tile_interleaved or tile_size == 64 else 4
        gemm_config = asdict(
            flydsl_heuristics.FlyDSLGemmConfig(
                TILE_M=tile_size,
                TILE_N=tile_size,
                TILE_K=tile_k,
                M_WAVES=waves,
                N_WAVES=waves,
                USE_HALF_TILE_INTERLEAVED=use_half_tile_interleaved,
            )
        )
        a_is_transposed = layout[0] == "t"
        b_is_transposed = layout[1] == "t"
        a = (
            torch.randn(k, m, device="cuda", dtype=dtype).t()
            if a_is_transposed
            else torch.randn(m, k, device="cuda", dtype=dtype)
        )
        b = (
            torch.randn(n, k, device="cuda", dtype=dtype).t()
            if b_is_transposed
            else torch.randn(k, n, device="cuda", dtype=dtype)
        )
        with mock.patch.object(
            flydsl_heuristics, "get_gemm_configs", return_value=[gemm_config]
        ) as get_configs:
            code = self._assert_compiled_mm(
                a,
                b,
                transpose_rhs=False,
            )
        get_configs.assert_called_once_with(m, n, k, None)
        self.assertIn(f"TILE_M: fx.Constexpr = {tile_size}", code)
        self.assertIn(f"TILE_N: fx.Constexpr = {tile_size}", code)
        self.assertIn(f"TILE_K: fx.Constexpr = {tile_k}", code)
        self.assertIn(f"GEMM_N: fx.Constexpr = {n}", code)
        self.assertIn(
            f"USE_HALF_TILE_INTERLEAVED: fx.Constexpr = {use_half_tile_interleaved}",
            code,
        )
        self.assertIn(f"A_IS_TRANSPOSED: fx.Constexpr = {a_is_transposed}", code)
        self.assertIn(f"B_IS_TRANSPOSED: fx.Constexpr = {b_is_transposed}", code)

    @unittest.skipIf(not flydsl_utils.runtime_available(), "FlyDSL runtime unavailable")
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA/ROCm not available")
    @unittest.skipIf(torch.version.hip is None, "requires ROCm")
    @torch._inductor.config.patch(
        max_autotune_gemm=True,
        max_autotune_gemm_backends="FLYDSL",
        flydsl_enable_autotuning=False,
    )
    def test_flydsl_gemm_strides_offsets_and_alignment(self):
        if not flydsl_utils.runtime_available():
            self.skipTest("FlyDSL runtime unavailable")

        m = n = 64
        k = 128
        dtype = torch.bfloat16
        a = torch.randn(m, k, device="cuda", dtype=dtype)
        b = torch.randn(n, k, device="cuda", dtype=dtype)
        a_storage = torch.randn(m + 1, 160, device="cuda", dtype=dtype)
        b_storage = torch.randn(n + 1, 192, device="cuda", dtype=dtype)
        supported = (
            a_storage[1:, 8 : 8 + k],
            b_storage[1:, 8 : 8 + k],
        )
        bad_stride = torch.empty_strided(
            (m, k), (k + 1, 1), device="cuda", dtype=dtype
        ).normal_()
        bad_offset = torch.as_strided(
            torch.randn(n * k + 1, device="cuda", dtype=dtype),
            (n, k),
            (k, 1),
            storage_offset=1,
        )

        with torch._inductor.config.patch(
            max_autotune_gemm_backends="ATEN,FLYDSL",
            autotune_in_subproc=False,
        ):
            self._assert_compiled_mm(bad_stride, b, expect_flydsl=False)
            self._assert_compiled_mm(a, bad_offset, expect_flydsl=False)
        self._assert_compiled_mm(*supported)

    @unittest.skipIf(not flydsl_utils.runtime_available(), "FlyDSL runtime unavailable")
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA/ROCm not available")
    @unittest.skipIf(torch.version.hip is None, "requires ROCm")
    @torch._inductor.config.patch(
        max_autotune_gemm=True,
        max_autotune_gemm_backends="FLYDSL",
        max_autotune_gemm_search_space="EXHAUSTIVE",
        flydsl_enable_autotuning=True,
        autotune_in_subproc=True,
    )
    def test_flydsl_autotune_transposed_rhs_uses_view_tensor(self):
        from torch._inductor.heuristics.template import flydsl as flydsl_heuristics

        if not flydsl_utils.runtime_available():
            self.skipTest("FlyDSL runtime unavailable")

        configs = [
            asdict(config) for config in flydsl_heuristics.get_default_gemm_configs()
        ]
        configs_by_hti = {}
        for config in configs:
            configs_by_hti.setdefault(config["USE_HALF_TILE_INTERLEAVED"], config)
        for use_hti in (False, True):
            self.assertIn(
                use_hti,
                configs_by_hti,
                f"missing config with USE_HALF_TILE_INTERLEAVED={use_hti}; "
                f"available configs: {configs}",
            )
        configs = [configs_by_hti[False], configs_by_hti[True]]

        with mock.patch.object(
            flydsl_heuristics, "get_gemm_configs", return_value=configs
        ):
            for k in (32, 64, 128):
                with self.subTest(k=k):
                    a = torch.randn(64, k, device="cuda", dtype=torch.bfloat16)
                    b = torch.randn(64, k, device="cuda", dtype=torch.bfloat16)
                    self._assert_compiled_mm(a, b)

    def test_flydsl_grouped_gemm_config_schema(self):
        from torch._inductor.heuristics.template import flydsl as flydsl_heuristics

        flydsl_heuristics.get_default_grouped_gemm_configs.cache_clear()
        self.addCleanup(flydsl_heuristics.get_default_grouped_gemm_configs.cache_clear)
        default_config = flydsl_heuristics.DEFAULT_GROUPED_GEMM_CONFIG
        self.assertEqual(
            tuple(asdict(default_config).items()),
            (
                ("TILE_M", 128),
                ("TILE_N", 128),
                ("TILE_K", 64),
                ("STAGES", 2),
                ("M_WAVES", 1),
                ("N_WAVES", 4),
                ("GROUP_M", 0),
                ("USE_HALF_TILE_INTERLEAVED", False),
            ),
        )
        if _vendored_rocm_flydsl_available():
            with mock.patch.dict(os.environ, {"FLYDSL_GPU_ARCH": "gfx950"}):
                self.assertIsNotNone(
                    flydsl_heuristics._make_gemm_param(asdict(default_config))
                )
        with (
            mock.patch.object(flydsl_heuristics, "_make_gemm_param"),
            torch._inductor.config.patch(flydsl_enable_autotuning=False),
        ):
            configs = flydsl_heuristics.get_default_grouped_gemm_configs()
            selected = flydsl_heuristics.get_grouped_gemm_configs()
        self.assertIn(default_config, configs)
        self.assertEqual(selected, [asdict(default_config)])

    def test_flydsl_grouped_gemm_exhaustive_layout_filter(self):
        from torch._inductor.heuristics.template import flydsl as flydsl_heuristics

        getter = flydsl_heuristics.get_exhaustive_grouped_gemm_configs
        getter.cache_clear()
        self.addCleanup(getter.cache_clear)
        valid = flydsl_heuristics.DEFAULT_GROUPED_GEMM_CONFIG
        small_n = flydsl_heuristics.FlyDSLGemmConfig(32, 32, 64, 2, 1, 2, 0)
        invalid_cshuffle = flydsl_heuristics.FlyDSLGemmConfig(16, 96, 64, 2, 1, 2, 0)
        with mock.patch.object(
            flydsl_heuristics,
            "get_exhaustive_gemm_configs",
            return_value=[small_n, invalid_cshuffle, valid],
        ):
            configs = getter()
        self.assertEqual(configs, [valid])

    @parametrize(
        "config_args,n,expected",
        [
            ((32, 32, 64, 2, 1, 2, 0), 32, False),
            ((16, 96, 64, 2, 1, 2, 0), 96, False),
            ((128, 128, 64, 2, 1, 4, 0), 128, True),
        ],
    )
    def test_flydsl_grouped_gemm_layout_validation(self, config_args, n, expected):
        from torch._inductor.heuristics.template import flydsl as flydsl_heuristics

        gemm_config = asdict(flydsl_heuristics.FlyDSLGemmConfig(*config_args))
        with mock.patch.object(
            flydsl_heuristics,
            "is_gemm_config_valid_for_shape",
            return_value=True,
        ):
            valid = flydsl_heuristics.is_grouped_gemm_config_valid_for_shape(
                128, n, 128, 0, gemm_config
            )
        self.assertEqual(valid, expected)

    @parametrize(
        "total_m,n,group_count,param_overrides,device_overrides,expected",
        [
            (0, 128, 6, {}, {}, 1),
            (201, 128, 6, {}, {}, 9),
            (
                201,
                128,
                6,
                {"block_m": 128, "block_n": 128, "block_threads": 256},
                {},
                7,
            ),
        ],
    )
    def test_flydsl_grouped_gemm_persistent_grid_size(
        self,
        total_m,
        n,
        group_count,
        param_overrides,
        device_overrides,
        expected,
    ):
        from torch._inductor.kernel.vendored_templates.flydsl.kernels import (
            get_grouped_gemm_persistent_grid_size,
        )

        param = self._grouped_gemm_grid_param_stub(**param_overrides)
        device = self._gfx950_device_stub(**device_overrides)
        grid_size = get_grouped_gemm_persistent_grid_size(
            param, total_m, n, group_count, device
        )
        self.assertEqual(grid_size, expected)

    @unittest.skipIf(not flydsl_utils.runtime_available(), "FlyDSL runtime unavailable")
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA/ROCm not available")
    @unittest.skipIf(torch.version.hip is None, "requires ROCm")
    @parametrize("dtype", (torch.bfloat16, torch.float16))
    @torch._inductor.config.patch(
        max_autotune_gemm=True,
        max_autotune_gemm_backends="FLYDSL",
        flydsl_enable_autotuning=False,
    )
    def test_flydsl_grouped_mm_grid_stride_e2e(self, dtype):
        if not flydsl_utils.runtime_available():
            self.skipTest("FlyDSL runtime unavailable")

        group_sizes = torch.tensor(
            [0, 1, 640, 0, 130, 3], device="cuda", dtype=torch.int32
        )
        offs = group_sizes.cumsum(0).to(torch.int32)
        a = torch.randn(int(group_sizes.sum()), 128, device="cuda", dtype=dtype)
        b = torch.randn(group_sizes.numel(), 128, 128, device="cuda", dtype=dtype)
        with mock.patch(
            "torch._inductor.kernel.vendored_templates.flydsl.kernels.get_grouped_gemm_persistent_grid_size",
            return_value=4,
        ) as grid_size:
            code = self._assert_compiled_grouped_mm(a, b, offs)
        grid_size.assert_called_once()
        self.assertIn("FLYDSL_COMPILE_ONLY", code)
        self.assertIn("_precompile", code)

    @unittest.skipIf(not flydsl_utils.runtime_available(), "FlyDSL runtime unavailable")
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA/ROCm not available")
    @unittest.skipIf(torch.version.hip is None, "requires ROCm")
    @torch._inductor.config.patch(
        max_autotune_gemm=True,
        max_autotune_gemm_backends="FLYDSL",
        max_autotune_gemm_search_space="EXHAUSTIVE",
        flydsl_enable_autotuning=True,
        autotune_in_subproc=True,
    )
    def test_flydsl_grouped_mm_autotune_e2e(self):
        from torch._inductor.heuristics.template import flydsl as flydsl_heuristics

        if not flydsl_utils.runtime_available():
            self.skipTest("FlyDSL runtime unavailable")

        configs = [
            asdict(config)
            for config in flydsl_heuristics.get_default_grouped_gemm_configs()
        ]
        configs_by_hti = {}
        for config in configs:
            configs_by_hti.setdefault(config["USE_HALF_TILE_INTERLEAVED"], config)
        for use_hti in (False, True):
            self.assertIn(
                use_hti,
                configs_by_hti,
                f"missing config with USE_HALF_TILE_INTERLEAVED={use_hti}; "
                f"available configs: {configs}",
            )
        configs = [configs_by_hti[False], configs_by_hti[True]]
        group_sizes = torch.tensor(
            [0, 1, 67, 0, 130, 3], device="cuda", dtype=torch.int32
        )
        offs = group_sizes.cumsum(0).to(torch.int32)
        k = 96
        a = torch.randn(int(group_sizes.sum()), k, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(
            group_sizes.numel(), k, 128, device="cuda", dtype=torch.bfloat16
        )
        with mock.patch.object(
            flydsl_heuristics,
            "get_grouped_gemm_configs",
            return_value=configs,
        ):
            self._assert_compiled_grouped_mm(a, b, offs)

    @unittest.skipIf(not flydsl_utils.runtime_available(), "FlyDSL runtime unavailable")
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA/ROCm not available")
    @unittest.skipIf(torch.version.hip is None, "requires ROCm")
    @torch._inductor.config.patch(
        max_autotune_gemm=True,
        max_autotune_gemm_backends="FLYDSL",
        flydsl_enable_autotuning=True,
        autotune_in_subproc=False,
    )
    def test_flydsl_grouped_mm_kernel_paths_e2e(self):
        from torch._inductor.heuristics.template import flydsl as flydsl_heuristics

        if not flydsl_utils.runtime_available():
            self.skipTest("FlyDSL runtime unavailable")

        config_fields = (
            "TILE_M",
            "TILE_N",
            "TILE_K",
            "STAGES",
            "M_WAVES",
            "N_WAVES",
            "GROUP_M",
            "USE_HALF_TILE_INTERLEAVED",
        )
        cases = (
            (
                "block_swizzle_across_groups",
                2,
                4096,
                1024,
                128,
                (128, 128, 64, 2, 1, 4, 4, False),
            ),
            (
                "hti_odd_k_tiles",
                1,
                128,
                128,
                320,
                (128, 128, 64, 2, 2, 2, 0, True),
            ),
        )
        configs = [
            asdict(config)
            for config in flydsl_heuristics.get_default_grouped_gemm_configs()
        ]
        configs_by_values = {
            tuple(config[field] for field in config_fields): config
            for config in configs
        }

        for name, groups, m, n, k, expected_values in cases:
            with self.subTest(name=name):
                self.assertIn(
                    expected_values,
                    configs_by_values,
                    f"missing grouped GEMM config {expected_values}; "
                    f"available configs: {tuple(configs_by_values)}",
                )
                config = configs_by_values[expected_values]
                group_sizes = torch.full((groups,), m, device="cuda", dtype=torch.int32)
                offs = group_sizes.cumsum(0).to(torch.int32)
                a = torch.randn(groups * m, k, device="cuda", dtype=torch.bfloat16)
                b = torch.randn(groups, k, n, device="cuda", dtype=torch.bfloat16)
                with mock.patch.object(
                    flydsl_heuristics,
                    "get_grouped_gemm_configs",
                    return_value=[config],
                ):
                    code = self._assert_compiled_grouped_mm(a, b, offs)
                self.assertIn("launch_gemm_gfx950_grouped", code)
                for field, value in zip(config_fields, expected_values):
                    self.assertIn(f"{field}: fx.Constexpr = {value}", code)

    @_flydsl_mxfp8_wgrad_e2e
    @parametrize("kernel", ("mm", "grouped_mm", "mxfp8_wgrad"))
    @parametrize("num_xccs", (1, 4, 8))
    def test_flydsl_forced_xcc_count_e2e(self, kernel, num_xccs):
        from torch._inductor.heuristics.template import flydsl as flydsl_heuristics
        from torch._inductor.kernel import mm_grouped
        from torch._inductor.kernel.vendored_templates.flydsl import (
            kernels as flydsl_kernels,
        )
        from torch._inductor.runtime import flydsl_cache

        self._require_flydsl_gfx950()

        # 128x128 tiles: 2048 x 2048 outputs are 256 workgroups, the fewest that
        # BlockSwizzle spreads across XCCs, and only when GROUP_M > 0.
        size, k = 2048, 128
        mm_config = flydsl_heuristics.FlyDSLGemmConfig(GROUP_M=4)
        grouped_config = flydsl_heuristics.FlyDSLGemmConfig(128, 128, 64, 2, 1, 4, 4)
        run_cached_flydsl = flydsl_cache.run_cached_flydsl
        launch_wgrad = flydsl_kernels.launch_mxfp8_wgrad_gfx950
        params = []

        def record_gemm(*args, **kwargs):
            params.append(kwargs["constexpr_param"])
            return run_cached_flydsl(*args, **kwargs)

        def record_wgrad(*args, **kwargs):
            params.append(args[6])
            return launch_wgrad(*args, **kwargs)

        with (
            mock.patch.object(mm, "flydsl_xcc_count", return_value=num_xccs),
            mock.patch.object(mm_grouped, "flydsl_xcc_count", return_value=num_xccs),
            mock.patch.object(
                flydsl_heuristics, "get_gemm_configs", return_value=[asdict(mm_config)]
            ),
            mock.patch.object(
                flydsl_heuristics,
                "get_grouped_gemm_configs",
                return_value=[asdict(grouped_config)],
            ),
            mock.patch.object(flydsl_cache, "run_cached_flydsl", record_gemm),
            mock.patch.object(
                flydsl_kernels, "launch_mxfp8_wgrad_gfx950", record_wgrad
            ),
        ):
            if kernel == "mm":
                a = torch.randn(size, k, device="cuda", dtype=torch.bfloat16)
                b = torch.randn(k, size, device="cuda", dtype=torch.bfloat16)
                code = self._assert_compiled_mm(a, b, transpose_rhs=False)
            elif kernel == "grouped_mm":
                a = torch.randn(2 * size, k, device="cuda", dtype=torch.bfloat16)
                b = torch.randn(2, k, size, device="cuda", dtype=torch.bfloat16)
                offs = torch.tensor([size, 2 * size], device="cuda", dtype=torch.int32)
                code = self._assert_compiled_grouped_mm(a, b, offs)
            else:
                inputs = self._make_mxfp8_wgrad_inputs([32, 96, 224, 160], 1408, 2048)
                *args, reference = inputs
                torch._dynamo.reset()
                result, (code,) = run_and_get_code(
                    torch.compile(self._scaled_grouped_mm_mxfp8), *args
                )
                self.assertEqual(result.float(), reference, atol=6e-2, rtol=6e-2)

        self.assertIn(f"NUM_XCCS: fx.Constexpr = {num_xccs}", code)
        self.assertEqual({param.num_xccs for param in params}, {num_xccs})

    @unittest.skipIf(not flydsl_utils.runtime_available(), "FlyDSL runtime unavailable")
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA/ROCm not available")
    @unittest.skipIf(torch.version.hip is None, "requires ROCm")
    @parametrize("dtype", (torch.bfloat16, torch.float16))
    @torch._inductor.config.patch(
        max_autotune_gemm=True,
        max_autotune_gemm_backends="ATEN,FLYDSL",
    )
    def test_flydsl_grouped_mm_fallback_e2e(self, dtype):
        if not flydsl_utils.runtime_available():
            self.skipTest("FlyDSL runtime unavailable")

        group_sizes = torch.tensor([32, 64], device="cuda", dtype=torch.int32)
        offs = group_sizes.cumsum(0).to(torch.int32)
        k = 128
        total_m = int(group_sizes.sum())
        a = torch.randn(total_m, k, device="cuda", dtype=dtype)
        b = torch.randn(2, k, 128, device="cuda", dtype=dtype)
        a_padded = torch.randn(total_m, k + 8, device="cuda", dtype=dtype)[:, :k]
        b_padded = torch.randn(2, k, 136, device="cuda", dtype=dtype)[..., :128]
        a_unaligned_base = torch.as_strided(
            torch.randn(total_m * k + 8, device="cuda", dtype=dtype),
            (total_m * k + 7,),
            (1,),
            storage_offset=1,
        )
        a_aligned = torch.as_strided(
            torch.randn(total_m * k + 8, device="cuda", dtype=dtype),
            (total_m, k),
            (k, 1),
            storage_offset=8,
        )
        b_aligned = torch.as_strided(
            torch.randn(2 * k * 128 + 8, device="cuda", dtype=dtype),
            (2, k, 128),
            (k * 128, 128, 1),
            storage_offset=8,
        )
        with torch._inductor.config.patch(max_autotune_gemm_backends="FLYDSL"):
            self._assert_compiled_grouped_mm(a_aligned, b_aligned, offs)

        cases = (
            (
                "b_transposed",
                a,
                torch.randn(2, 256, k, device="cuda", dtype=dtype).transpose(-1, -2),
            ),
            (
                "n_not_tile_divisible",
                a,
                torch.randn(2, k, 96, device="cuda", dtype=dtype),
            ),
            ("a_padded_stride", a_padded, b),
            ("b_padded_stride", a, b_padded),
        )

        for name, case_a, case_b in cases:
            with self.subTest(name=name):
                self._assert_compiled_grouped_mm(
                    case_a, case_b, offs, expect_flydsl=False
                )

        from torch._inductor.utils import run_and_get_code

        def fn(a_base, b, offs):
            a = torch.as_strided(
                a_base,
                (total_m, k),
                (k, 1),
                storage_offset=8,
            )
            return F.grouped_mm(a, b, offs=offs)

        aligned_view = torch.as_strided(
            a_unaligned_base,
            (total_m, k),
            (k, 1),
            storage_offset=8,
        )
        self.assertNotEqual(a_unaligned_base.data_ptr() % 16, 0)
        self.assertEqual(aligned_view.data_ptr() % 16, 0)
        torch._dynamo.reset()
        result, (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor"), a_unaligned_base, b, offs
        )
        self.assertNotIn("async_compile.flydsl", code)
        self.assertIn("extern_kernels._grouped_mm", code)
        self.assertEqual(result, fn(a_unaligned_base, b, offs), atol=3e-2, rtol=3e-2)

    # ------------------------------------------------------------------
    # MXFP8 ragged grouped GEMM (aten._scaled_grouped_mm_v2)
    # ------------------------------------------------------------------

    @staticmethod
    def _mxfp8_quantize(x, block=32):
        """Cast the last dim of `x` to MXFP8: e4m3 data + e8m0 block scales.

        Returns (fp8 data, e8m0 scales, f32 scales) -- the f32 scales are the
        exact values the e8m0 ones encode, so a reference can dequantize
        without re-deriving the exponent.
        """
        k = x.shape[-1]
        blocks = x.reshape(*x.shape[:-1], k // block, block)
        amax = blocks.abs().amax(-1)
        # e4m3 max is 448 = 2**8.8; take the exponent that maps amax below it.
        exponent = torch.floor(torch.log2(amax.clamp(min=1e-30))).to(torch.int32) - 7
        exponent = exponent.clamp(-127, 127)
        scale_f32 = torch.exp2(exponent.float())
        data = (
            (blocks / scale_f32.unsqueeze(-1))
            .clamp(-448, 448)
            .to(torch.float8_e4m3fn)
            .reshape(*x.shape[:-1], k)
        )
        scale_e8m0 = (exponent + 127).to(torch.uint8).view(torch.float8_e8m0fnu)
        return data, scale_e8m0, scale_f32

    @classmethod
    def _mxfp8_grouped_reference(cls, a, a_scale, b, b_scale, offs, block=32):
        """Dequantize and matmul per group, in f32."""
        m, k = a.shape
        g, n = b.shape[0], b.shape[1]
        a_deq = a.float().reshape(m, k // block, block) * a_scale.unsqueeze(-1)
        b_deq = b.float().reshape(g, n, k // block, block) * b_scale.unsqueeze(-1)
        a_deq = a_deq.reshape(m, k)
        b_deq = b_deq.reshape(g, n, k)
        out = torch.zeros(m, n, device=a.device, dtype=torch.float32)
        start = 0
        for group in range(g):
            end = int(offs[group])
            if end > start:
                out[start:end] = a_deq[start:end] @ b_deq[group].t()
            start = end
        return out.to(torch.bfloat16)

    @classmethod
    def _make_mxfp8_grouped_inputs(cls, group_sizes, k, n, device="cuda"):
        offs = torch.tensor(group_sizes, device=device, dtype=torch.int32).cumsum(0)
        offs = offs.to(torch.int32)
        m = int(sum(group_sizes))
        g = len(group_sizes)
        a_hp = torch.randn(m, k, device=device) * 0.5
        # The weight is generated as [G, N, K] row-major and handed to the op
        # as the [G, K, N] view of it, which is the layout every scaled GEMM
        # already requires of mat_b.
        b_hp = torch.randn(g, n, k, device=device) * 0.5
        a, a_scale, a_scale_f32 = cls._mxfp8_quantize(a_hp)
        b, b_scale, b_scale_f32 = cls._mxfp8_quantize(b_hp)
        reference = cls._mxfp8_grouped_reference(a, a_scale_f32, b, b_scale_f32, offs)
        return (
            a,
            b.transpose(-2, -1),
            a_scale,
            b_scale.reshape(g, -1),
            offs,
            reference,
        )

    @staticmethod
    def _scaled_grouped_mm_mxfp8(a, b, a_scale, b_scale, offs, **kwargs):
        return F.scaled_grouped_mm(
            a,
            b,
            a_scale,
            ScalingType.BlockWise1x32,
            b_scale,
            ScalingType.BlockWise1x32,
            swizzle_a=SwizzleType.NO_SWIZZLE,
            swizzle_b=SwizzleType.NO_SWIZZLE,
            offs=offs,
            output_dtype=torch.bfloat16,
            **kwargs,
        )

    def test_flydsl_mxfp8_grouped_gemm_config_schema(self):
        from torch._inductor.heuristics.template import flydsl as flydsl_heuristics

        # Non-autotuned selection is the tile the kernel's own heuristic picks,
        # not a fixed one -- so it has to be shape-dependent.
        with (
            mock.patch.object(
                flydsl_heuristics,
                "get_default_mxfp8_grouped_gemm_config",
                return_value=flydsl_heuristics.FlyDSLMXFP8GroupedGemmConfig(64, 128),
            ),
            mock.patch.object(flydsl_heuristics, "_make_mxfp8_grouped_gemm_param"),
            torch._inductor.config.patch(flydsl_enable_autotuning=False),
        ):
            selected = flydsl_heuristics.get_mxfp8_grouped_gemm_configs(
                512, 2048, 2048, 8
            )
        self.assertEqual(selected, [{"BLOCK_R": 64, "BLOCK_C": 128}])

        with (
            mock.patch.object(flydsl_heuristics, "_make_mxfp8_grouped_gemm_param"),
            torch._inductor.config.patch(flydsl_enable_autotuning=True),
        ):
            exhaustive = flydsl_heuristics.get_mxfp8_grouped_gemm_configs(
                512, 2048, 2048, 8
            )
        self.assertEqual(len(exhaustive), 6)
        self.assertIn({"BLOCK_R": 256, "BLOCK_C": 256}, exhaustive)
        self.assertIn({"BLOCK_R": 64, "BLOCK_C": 128}, exhaustive)

    @unittest.skipIf(
        not _vendored_rocm_flydsl_available(), "requires ROCm FlyDSL runtime"
    )
    @parametrize(
        "k,n,g,block_r,block_c,expected",
        (
            (2048, 2048, 8, 256, 256, True),
            (2048, 2048, 8, 64, 128, True),
            # K must be a whole number of 128-element pipeline steps...
            (2080, 2048, 8, 256, 256, False),
            # ...and there must be at least four of them (2 prologue, 2 tails).
            (384, 2048, 8, 256, 256, False),
            # A 128-wide tile only pays when it divides N.
            (2048, 1408, 8, 256, 128, True),
            (2048, 1344, 8, 256, 128, False),
            # Tiles the kernel does not implement.
            (2048, 2048, 8, 32, 256, False),
            (2048, 2048, 8, 256, 64, False),
        ),
    )
    def test_flydsl_mxfp8_grouped_gemm_shape_validation(
        self, k, n, g, block_r, block_c, expected
    ):
        from torch._inductor.heuristics.template import flydsl as flydsl_heuristics

        if not _vendored_rocm_flydsl_available():
            self.skipTest("requires ROCm FlyDSL runtime")

        valid = flydsl_heuristics.is_mxfp8_grouped_gemm_config_valid_for_shape(
            n, k, g, {"BLOCK_R": block_r, "BLOCK_C": block_c}
        )
        self.assertEqual(valid, expected)

    @parametrize(
        "case",
        (
            # Accepted: the baseline itself, and the same shape with a dynamic
            # token dim, which only steers the tile heuristic.
            "baseline",
            "dynamic_m",
            "dynamic_m_separate_scale_symbol",
            "a_dtype",
            "out_dtype",
            "scale_dtype",
            "b_not_k_major",
            "a_padded_stride",
            "scale_a_padded_stride",
            "scale_b_wrong_shape",
            "scale_a_wrong_rows",
            "dynamic_m_scale_rows_mismatch",
            "offs_dtype",
            "k_not_scale_aligned",
        ),
    )
    def test_flydsl_mxfp8_grouped_gate_rejects_invalid_inputs(self, case):
        """The gate rejects everything the kernel's layout contract excludes.

        Driven through fake IR nodes rather than a compile so it runs without a
        GPU, and -- more to the point -- without ATen, which has no MXFP8
        grouped kernel on ROCm to fall back to.
        """
        from torch._inductor.heuristics.template import flydsl as flydsl_heuristics
        from torch._inductor.kernel import mm_grouped

        m, k, n, g = 512, 2048, 256, 4
        if case.startswith("dynamic_m"):
            m = sympy.Symbol("s0", positive=True, integer=True)
        scale_k = k // 32

        def node(size, stride, dtype, offset=0):
            return SimpleNamespace(
                get_size=lambda: size,
                get_stride=lambda: stride,
                get_dtype=lambda: dtype,
                get_layout=lambda: SimpleNamespace(offset=offset),
            )

        fp8 = torch.float8_e4m3fn
        e8m0 = torch.float8_e8m0fnu
        mat_a = node([m, k], [k, 1], fp8)
        mat_b = node([g, k, n], [k * n, 1, k], fp8)
        scale_a = node([m, scale_k], [scale_k, 1], e8m0)
        scale_b = node([g, n * scale_k], [n * scale_k, 1], e8m0)
        offs = node([g], [1], torch.int32)
        out_dtype = torch.bfloat16

        if case == "a_dtype":
            mat_a = node([m, k], [k, 1], torch.float8_e5m2)
        elif case == "out_dtype":
            out_dtype = torch.float16
        elif case == "scale_dtype":
            scale_a = node([m, scale_k], [scale_k, 1], torch.float32)
        elif case == "b_not_k_major":
            mat_b = node([g, k, n], [k * n, n, 1], fp8)
        elif case == "a_padded_stride":
            mat_a = node([m, k], [k + 32, 1], fp8)
        elif case == "scale_a_padded_stride":
            scale_a = node([m, scale_k], [scale_k + 4, 1], e8m0)
        elif case == "dynamic_m_separate_scale_symbol":
            # Dynamo gives A and its scales separate symbols for the token dim.
            scale_rows = sympy.Symbol("s1", positive=True, integer=True)
            scale_a = node([scale_rows, scale_k], [scale_k, 1], e8m0)
        elif case == "scale_a_wrong_rows":
            scale_a = node([m + 32, scale_k], [scale_k, 1], e8m0)
        elif case == "dynamic_m_scale_rows_mismatch":
            m = sympy.Symbol("s0", positive=True, integer=True)
            mat_a = node([m, k], [k, 1], fp8)
            scale_a = node([m + 32, scale_k], [scale_k, 1], e8m0)
        elif case == "scale_b_wrong_shape":
            scale_b = node([g, n, scale_k], [n * scale_k, scale_k, 1], e8m0)
        elif case == "offs_dtype":
            offs = node([g], [1], torch.int64)
        elif case == "k_not_scale_aligned":
            mat_a = node([m, k + 16], [k + 16, 1], fp8)

        # Not the current device, so the CU count has to come from the layout.
        device = torch.device("cuda", 1)
        layout = SimpleNamespace(
            stride=[n, 1],
            dtype=out_dtype,
            size=[m, n],
            device=device,
        )

        def optimization_hint(expr):
            # Every token-dim symbol hints as 512, as one real input would.
            expr = sympy.sympify(expr)
            return int(expr.subs(dict.fromkeys(expr.free_symbols, 512)))

        sizevars = SimpleNamespace(
            statically_known_equals=lambda x, y: x == y,
            statically_known_multiple_of=lambda x, y: x % y == 0,
            optimization_hint=optimization_hint,
        )
        is_gfx950 = mock.Mock(return_value=True)
        configs = mock.Mock(return_value=[{"BLOCK_R": 256, "BLOCK_C": 256}])
        props = mock.Mock(return_value=SimpleNamespace(multi_processor_count=128))
        with (
            V.set_graph_handler(SimpleNamespace(sizevars=sizevars)),
            mock.patch.object(
                mm_grouped, "use_flydsl_gemm_template", return_value=True
            ),
            mock.patch.object(mm_grouped, "is_gfx950_device", is_gfx950),
            mock.patch.object(mm_grouped, "is_unaligned", return_value=False),
            mock.patch.object(
                flydsl_heuristics, "get_mxfp8_grouped_gemm_configs", configs
            ),
            mock.patch.object(
                flydsl_heuristics,
                "is_mxfp8_grouped_gemm_config_valid_for_shape",
                return_value=True,
            ),
            mock.patch.object(DeviceProperties, "create", props),
        ):
            result = mm_grouped.get_flydsl_mxfp8_grouped_mm_template_kwargs(
                mat_a, mat_b, scale_a, scale_b, offs, layout, True
            )
        is_gfx950.assert_called_once_with(device)
        if case not in ("baseline", "dynamic_m", "dynamic_m_separate_scale_symbol"):
            self.assertEqual(result, [])
            return
        self.assertEqual(
            result,
            [{"BLOCK_R": 256, "BLOCK_C": 256, "GEMM_G": g, "GEMM_N": n, "GEMM_K": k}],
        )
        configs.assert_called_once_with(512, n, k, g, 128)
        props.assert_called_once_with(device)

    def _assert_compiled_mxfp8_grouped_mm(
        self, group_sizes, k, n, *, expect_flydsl: bool = True
    ):
        from torch._inductor.utils import run_and_get_code

        a, b, a_scale, b_scale, offs, reference = self._make_mxfp8_grouped_inputs(
            group_sizes, k, n
        )

        def fn(a, b, a_scale, b_scale, offs):
            return self._scaled_grouped_mm_mxfp8(a, b, a_scale, b_scale, offs)

        torch._dynamo.reset()
        result, (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor"), a, b, a_scale, b_scale, offs
        )
        assertion = self.assertIn if expect_flydsl else self.assertNotIn
        assertion("async_compile.flydsl", code)
        # Rows past the last group are written by no block and are not part of
        # the result, so only the grouped region is compared.
        rows = int(offs[-1])
        self.assertEqual(
            result[:rows].float(), reference[:rows].float(), atol=6e-2, rtol=6e-2
        )
        return code

    @unittest.skipIf(not flydsl_utils.runtime_available(), "FlyDSL runtime unavailable")
    @parametrize(
        "group_sizes,k,n",
        (
            ([512, 300, 700, 1000], 2048, 2048),
            ([512] * 8, 4096, 4096),
            # Empty groups, and a group boundary inside a row tile.
            ([0, 1024, 0, 512, 2048, 128, 0, 896], 2048, 2048),
            # The minimum K the pipeline supports: 4 steps of 128.
            ([256] * 4, 512, 2048),
            # N that only the 128-wide tile divides.
            ([1, 3, 7, 15, 31, 63, 127, 255], 2048, 1408),
        ),
    )
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA/ROCm not available")
    @unittest.skipIf(torch.version.hip is None, "requires ROCm")
    @torch._inductor.config.patch(
        max_autotune_gemm=True,
        max_autotune_gemm_backends="FLYDSL",
        flydsl_enable_autotuning=False,
    )
    def test_flydsl_mxfp8_grouped_mm_e2e(self, group_sizes, k, n):
        if not flydsl_utils.runtime_available():
            self.skipTest("FlyDSL runtime unavailable")
        if _get_flydsl_device_arch(torch.cuda.current_device()) != "gfx950":
            self.skipTest("requires gfx950")

        code = self._assert_compiled_mxfp8_grouped_mm(group_sizes, k, n)
        self.assertIn("flydsl_tensor_arg", code)
        self.assertIn("_precompile", code)
        self.assertIn("precompile_flydsl", code)
        self.assertNotIn("FLYDSL_COMPILE_ONLY", code)

    @unittest.skipIf(not flydsl_utils.runtime_available(), "FlyDSL runtime unavailable")
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA/ROCm not available")
    @unittest.skipIf(torch.version.hip is None, "requires ROCm")
    @torch._inductor.config.patch(
        max_autotune_gemm=True,
        max_autotune_gemm_backends="FLYDSL",
        flydsl_enable_autotuning=True,
        autotune_in_subproc=False,
    )
    def test_flydsl_mxfp8_grouped_mm_autotune_e2e(self):
        """Autotuning walks every tile the kernel implements, and each is correct."""
        if not flydsl_utils.runtime_available():
            self.skipTest("FlyDSL runtime unavailable")
        if _get_flydsl_device_arch(torch.cuda.current_device()) != "gfx950":
            self.skipTest("requires gfx950")

        self._assert_compiled_mxfp8_grouped_mm([512, 300, 700, 1000], 2048, 2048)

    @unittest.skipIf(not flydsl_utils.runtime_available(), "FlyDSL runtime unavailable")
    @parametrize("autotune", (False, True))
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA/ROCm not available")
    @unittest.skipIf(torch.version.hip is None, "requires ROCm")
    def test_flydsl_mxfp8_grouped_mm_dynamic_m_e2e(self, autotune):
        """A dynamic token dim is served by one graph, without a recompile.

        With autotuning on, every tile is also benchmarked on hint-sized inputs.
        """
        from torch._inductor.graph import GraphLowering

        if not flydsl_utils.runtime_available():
            self.skipTest("FlyDSL runtime unavailable")
        if _get_flydsl_device_arch(torch.cuda.current_device()) != "gfx950":
            self.skipTest("requires gfx950")

        def fn(a, b, a_scale, b_scale, offs):
            return self._scaled_grouped_mm_mxfp8(a, b, a_scale, b_scale, offs)

        # The MoE pattern: the token count changes, automatic dynamic shapes
        # recompile once with a symbolic token dim, and later counts reuse it.
        # run_and_get_code would reset dynamo between calls, so capture the
        # generated code directly instead.
        codes: list[str] = []
        torch._dynamo.reset()
        compiled = torch.compile(fn, backend="inductor")
        k, n = 2048, 2048
        token_counts = ([512, 300, 700, 1000], [64, 900, 0, 333], [100, 200, 300, 400])
        with (
            mock.patch.object(GraphLowering, "save_output_code", codes.append),
            torch._inductor.config.patch(
                max_autotune_gemm=True,
                max_autotune_gemm_backends="FLYDSL",
                flydsl_enable_autotuning=autotune,
                autotune_in_subproc=False,
            ),
        ):
            for step, group_sizes in enumerate(token_counts):
                a, b, a_scale, b_scale, offs, reference = (
                    self._make_mxfp8_grouped_inputs(group_sizes, k, n)
                )
                with torch._dynamo.config.patch(error_on_recompile=step == 2):
                    result = compiled(a, b, a_scale, b_scale, offs)
                rows = int(offs[-1])
                self.assertEqual(
                    result[:rows].float(),
                    reference[:rows].float(),
                    atol=6e-2,
                    rtol=6e-2,
                )
        # One static graph, then one with a symbolic token dim, both FlyDSL.
        self.assertEqual(len(codes), 2)
        self.assertIn("async_compile.flydsl", codes[1])

    @unittest.skipIf(not flydsl_utils.runtime_available(), "FlyDSL runtime unavailable")
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA/ROCm not available")
    @unittest.skipIf(torch.version.hip is None, "requires ROCm")
    def test_flydsl_mxfp8_grouped_mm_tile_parity_e2e(self):
        """Every tile must agree bitwise, on the shapes that once did not.

        The N_ACCUMS=4 tiles (BLOCK_R=64, and 128x128) computed a small
        fraction of elements wrong until `wait_barrier` was made to wait on
        lgkmcnt as well as vmcnt: an s2r fragment issued in one cluster and
        consumed in the next could cross the barrier still outstanding. Only
        the MFMAs in between covered that gap, so exactly the tiles with four
        accumulators broke. `pick_block_r` can return those tiles, so this
        pins the property rather than trusting it.
        """
        import importlib

        if not flydsl_utils.runtime_available():
            self.skipTest("FlyDSL runtime unavailable")
        if _get_flydsl_device_arch(torch.cuda.current_device()) != "gfx950":
            self.skipTest("requires gfx950")
        module = importlib.import_module(
            "torch._inductor.kernel.vendored_templates.flydsl.kernels."
            "mxfp8_grouped_gemm_gfx950"
        )
        import flydsl.compiler as flyc

        group_sizes = [1, 3, 7, 15, 31, 63, 127, 255]
        k, n, g = 2048, 1408, len(group_sizes)
        a, b, a_scale, b_scale, offs, reference = self._make_mxfp8_grouped_inputs(
            group_sizes, k, n
        )
        # The kernel wants B as a stack of [N, K] planes, the layout the
        # lowering hands it after the template's permute.
        weight = b.permute(0, 2, 1)
        rows = int(offs[-1])
        outputs = {}
        for block_r in (64, 128, 256):
            for block_c in (128, 256):
                param = module.make_mxfp8_grouped_gemm_param_and_validate(
                    k, n, g, block_r, block_c
                )
                if param is None:
                    continue
                out = torch.zeros(a.shape[0], n, dtype=torch.bfloat16, device=a.device)
                module.launch_mxfp8_grouped_gemm_gfx950(
                    out,
                    a,
                    weight,
                    a_scale,
                    b_scale.reshape(g, n, -1),
                    offs,
                    param,
                    torch.cuda.current_stream(),
                    tensor_arg=lambda t: flyc.from_torch_tensor(
                        t
                    ).mark_layout_dynamic(),
                )
                outputs[(block_r, block_c)] = out
        self.assertGreaterEqual(len(outputs), 4)

        tiles = list(outputs)
        base = outputs[tiles[0]]
        for tile in tiles[1:]:
            differing = int((outputs[tile][:rows] != base[:rows]).sum())
            self.assertEqual(
                differing,
                0,
                f"tile {tile} disagrees with {tiles[0]} on {differing} elements",
            )
        self.assertEqual(
            base[:rows].float(), reference[:rows].float(), atol=6e-2, rtol=6e-2
        )

    @unittest.skipIf(
        not _vendored_rocm_flydsl_available(), "requires ROCm FlyDSL runtime"
    )
    def test_flydsl_mxfp8_grouped_mm_row_windows(self):
        """A token dim past the int32 operand limit is split, not truncated."""
        import importlib

        if not _vendored_rocm_flydsl_available():
            self.skipTest("requires ROCm FlyDSL runtime")

        module = importlib.import_module(
            "torch._inductor.kernel.vendored_templates.flydsl.kernels."
            "mxfp8_grouped_gemm_gfx950"
        )
        param = module.make_mxfp8_grouped_gemm_param(2048, 2048, 2, 256, 256)
        total_m = 1 << 22
        offs = torch.tensor([total_m // 2, total_m], dtype=torch.int32)
        windows = list(
            module._row_windows(total_m, param.k, param.n, offs, param.block_r)
        )
        # M * K here is 2**33, so this must split.
        self.assertGreater(len(windows), 1)
        covered = 0
        for row_start, rows, window_offs in windows:
            # Disjoint, contiguous, and never splitting a row tile.
            self.assertEqual(row_start, covered)
            self.assertEqual(rows % param.block_r, 0)
            # Offsets are rebased into the window and clamped to it, so a group
            # straddling the boundary ends at `rows` here and starts at 0 next.
            self.assertEqual(int(window_offs.max()), rows)
            self.assertGreaterEqual(int(window_offs.min()), 0)
            covered += rows
        self.assertEqual(covered, total_m)

    @unittest.skipIf(
        not _vendored_rocm_flydsl_available(), "requires ROCm FlyDSL runtime"
    )
    def test_flydsl_mxfp8_grouped_mm_rejects_oversized_weight(self):
        """B is passed whole, so an (E, N, K) past int32 must fail validation."""
        import importlib

        if not _vendored_rocm_flydsl_available():
            self.skipTest("requires ROCm FlyDSL runtime")

        module = importlib.import_module(
            "torch._inductor.kernel.vendored_templates.flydsl.kernels."
            "mxfp8_grouped_gemm_gfx950"
        )
        # 256 experts x N=2048 x K=7168 is ~3.76e9 elements.
        with self.assertRaisesRegex(ValueError, "int32"):
            module.make_mxfp8_grouped_gemm_param(7168, 2048, 256, 256, 256)
        self.assertIsNone(
            module.make_mxfp8_grouped_gemm_param_and_validate(7168, 2048, 256, 256, 256)
        )
        # The same layer with fewer experts per rank still fits.
        self.assertIsNotNone(
            module.make_mxfp8_grouped_gemm_param_and_validate(7168, 2048, 32, 256, 256)
        )

    @unittest.skipIf(
        not _vendored_rocm_flydsl_available(), "requires ROCm FlyDSL runtime"
    )
    def test_flydsl_mxfp8_grouped_mm_tile_starvation_follows_cu_count(self):
        """The starvation threshold is the device's CU count, not a constant."""
        import importlib

        if not _vendored_rocm_flydsl_available():
            self.skipTest("requires ROCm FlyDSL runtime")

        module = importlib.import_module(
            "torch._inductor.kernel.vendored_templates.flydsl.kernels."
            "mxfp8_grouped_gemm_gfx950"
        )
        # 8 groups of 512 rows at N=2048: 16 row tiles x 8 col tiles = 128
        # blocks at the default (256, 256) tile -- one full wave on a 128-CU
        # partition, half a wave on a full 256-CU MI350X.
        m, e, n = 8 * 512, 8, 2048
        self.assertEqual(module.pick_tile(m, e, n, num_cus=128), (256, 256))
        self.assertEqual(module.pick_tile(m, e, n, num_cus=256), (256, 128))
        with mock.patch.object(module, "_current_device_cu_count", return_value=128):
            self.assertEqual(module.pick_tile(m, e, n), (256, 256))

    @unittest.skipIf(
        not _vendored_rocm_flydsl_available(), "requires ROCm FlyDSL runtime"
    )
    def test_flydsl_mxfp8_grouped_mm_refuses_non_gfx950_target(self):
        """gfx942 has no MX support; compiling for it must fail loudly."""
        import importlib

        if not _vendored_rocm_flydsl_available():
            self.skipTest("requires ROCm FlyDSL runtime")

        module = importlib.import_module(
            "torch._inductor.kernel.vendored_templates.flydsl.kernels."
            "mxfp8_grouped_gemm_gfx950"
        )
        with (
            mock.patch.object(module.flyc, "compile") as compile_,
            mock.patch.dict(os.environ, {"FLYDSL_GPU_ARCH": "gfx942"}),
        ):
            with self.assertRaisesRegex(RuntimeError, "requires gfx950.*gfx942"):
                module._compile_gfx950(object())
            compile_.assert_not_called()
        with (
            mock.patch.object(module.flyc, "compile") as compile_,
            mock.patch.dict(os.environ, {"FLYDSL_GPU_ARCH": "gfx950"}),
        ):
            module._compile_gfx950("jit", 1)
            compile_.assert_called_once_with("jit", 1)

    @parametrize(
        "case",
        (
            "static",
            "static_sympy_sizes",
            "dynamic_m",
            "dynamic_m_separate_symbols",
            "dynamic_m_independent_scale_symbols",
            "dynamic_m_mismatched_b_rows",
            "dynamic_m_mismatched_scale",
            "b_not_m_major",
            "m_not_multiple_of_128",
            "offs_strided",
        ),
    )
    def test_flydsl_mxfp8_wgrad_gate(self, case):
        """M (the token count) may be dynamic, matched across operands by hint."""
        from torch._inductor.ir import FlexibleLayout
        from torch._inductor.kernel import mm_grouped

        n, k, g = 256, 384, 4
        m = 512
        s0, s1, s2 = (
            sympy.Symbol(f"s{i}", positive=True, integer=True) for i in range(3)
        )
        hints = {s0: m, s1: m, s2: m // 32}
        m_a = m_b = m
        m_sa = m_sb = m // 32
        if case.startswith("dynamic_m"):
            m_a = m_b = s0
            m_sa = m_sb = s0 // 32
        if case == "dynamic_m_separate_symbols":
            m_b, m_sa, m_sb = s1, s1 // 32, s1 // 32
        elif case == "dynamic_m_independent_scale_symbols":
            m_sa = m_sb = s2
        elif case == "dynamic_m_mismatched_b_rows":
            m_b = s0 + 128
        elif case == "dynamic_m_mismatched_scale":
            m_sb = s0 // 32 + 4
        elif case == "m_not_multiple_of_128":
            m_a = m_b = m + 32
            m_sa = m_sb = (m + 32) // 32
        if case == "static_sympy_sizes":
            n, k, g = sympy.Integer(n), sympy.Integer(k), sympy.Integer(g)

        def node(size, stride, dtype, offset=0):
            flexible = FlexibleLayout(torch.device("cuda", 1), dtype, size)
            return SimpleNamespace(
                get_size=lambda: size,
                get_stride=lambda: stride,
                get_dtype=lambda: dtype,
                get_layout=lambda: flexible,
                freeze_layout_with_exact_strides=mock.Mock(),
            )

        fp8 = torch.float8_e4m3fn
        e8m0 = torch.float8_e8m0fnu
        mat_a = node([n, m_a], [m_a, 1], fp8)
        mat_b = node([m_b, k], [1, m_b], fp8)
        if case == "b_not_m_major":
            mat_b = node([m_b, k], [k, 1], fp8)
        scale_a = node([n, m_sa], [m_sa, 1], e8m0)
        scale_b = node([k, m_sb], [m_sb, 1], e8m0)
        offs = node([g], [2 if case == "offs_strided" else 1], torch.int32)
        device = torch.device("cuda", 1)
        out_stride = [n * k, k, 1]
        layout = SimpleNamespace(
            stride=tuple(out_stride) if case == "static_sympy_sizes" else out_stride,
            dtype=torch.bfloat16,
            size=[g, n, k],
            device=device,
        )

        def equals(x, y):
            return sympy.simplify(sympy.sympify(x) - sympy.sympify(y)) == 0

        sizevars = SimpleNamespace(
            statically_known_equals=equals,
            statically_known_list_equals=lambda xs, ys: (
                len(xs) == len(ys) and all(equals(x, y) for x, y in zip(xs, ys))
            ),
            statically_known_multiple_of=lambda x, y: x % y == 0,
            optimization_hint=lambda e: int(sympy.sympify(e).subs(hints)),
        )
        graph = SimpleNamespace(
            sizevars=sizevars,
            _shape_env=SimpleNamespace(
                _maybe_evaluate_static=lambda e: e if e.is_number else None
            ),
        )
        is_gfx950 = mock.Mock(return_value=True)
        # The reported XCC count wins over the CU-based fallback (128 // 32 = 4).
        device_props = SimpleNamespace(multi_processor_count=128, xcc_count=2)
        props = mock.Mock(return_value=device_props)
        with (
            V.set_graph_handler(graph),
            mock.patch.object(
                mm_grouped, "use_flydsl_gemm_template", return_value=True
            ),
            mock.patch.object(mm_grouped, "is_gfx950_device", is_gfx950),
            mock.patch.object(mm_grouped, "is_unaligned", return_value=False),
            mock.patch.object(DeviceProperties, "create", props),
        ):
            kwargs = mm_grouped.get_flydsl_mxfp8_wgrad_template_kwargs(
                mat_a, mat_b, scale_a, scale_b, offs, layout, True
            )
        is_gfx950.assert_called_once_with(device)
        operands = (mat_a, mat_b, scale_a, scale_b)
        accepted = (
            "static",
            "static_sympy_sizes",
            "dynamic_m",
            "dynamic_m_separate_symbols",
            "dynamic_m_independent_scale_symbols",
        )
        if case in accepted:
            self.assertEqual(
                kwargs, [{"GEMM_N": n, "GEMM_K": k, "GEMM_G": g, "NUM_XCCS": 2}]
            )
            props.assert_called_once_with(device)
            for operand in operands:
                operand.freeze_layout_with_exact_strides.assert_called_once_with(
                    operand.get_stride()
                )
        else:
            self.assertEqual(kwargs, [])
            for operand in operands:
                operand.freeze_layout_with_exact_strides.assert_not_called()

    @unittest.skipIf(
        not _vendored_rocm_flydsl_available(), "requires ROCm FlyDSL runtime"
    )
    def test_flydsl_mxfp8_wgrad_launch_checks(self):
        if not _vendored_rocm_flydsl_available():
            self.skipTest("requires ROCm FlyDSL runtime")
        from torch._inductor.kernel.vendored_templates.flydsl.kernels import (
            mxfp8_wgrad_gfx950 as module,
        )

        n, k, g = 7168, 2048, 8
        param = module.make_mxfp8_wgrad_param(n, k, g, sc_pair=True)

        def operands(m):
            fp8, e8m0 = torch.float8_e4m3fn, torch.float8_e8m0fnu
            return (
                torch.empty(g, n, k, dtype=torch.bfloat16, device="meta"),
                torch.empty(n, m, dtype=fp8, device="meta"),
                torch.empty(k, m, dtype=fp8, device="meta"),
                torch.empty(n, m // 32, dtype=e8m0, device="meta"),
                torch.empty(k, m // 32, dtype=e8m0, device="meta"),
                torch.empty(g, dtype=torch.int32, device="meta"),
            )

        with mock.patch.object(module, "run_cached_flydsl") as run:
            with self.assertRaisesRegex(NotImplementedError, "int32"):
                module.launch_mxfp8_wgrad_gfx950(*operands(1_108_736), param, stream=0)
            run.assert_not_called()
        with (
            mock.patch.object(module.flyc, "compile") as compile_,
            mock.patch.dict(os.environ, {"FLYDSL_GPU_ARCH": "gfx942"}),
        ):
            with self.assertRaisesRegex(RuntimeError, "requires gfx950"):
                module.launch_mxfp8_wgrad_gfx950(
                    *operands(1024), param, stream=0, compile_only=True
                )
            compile_.assert_not_called()

    @unittest.skipIf(
        not _vendored_rocm_flydsl_available(), "requires ROCm FlyDSL runtime"
    )
    def test_flydsl_mxfp8_wgrad_template_rejects_mismatched_operands(self):
        if not _vendored_rocm_flydsl_available():
            self.skipTest("requires ROCm FlyDSL runtime")
        namespace = self._exec_mxfp8_wgrad_template()
        namespace["launch_mxfp8_wgrad_gfx950"] = launch = mock.Mock()
        n, k, m = 256, 384, 512
        output = torch.empty(2, n, k)
        mat1, offs = torch.empty(n, m), torch.empty(2)
        mat2 = torch.empty(m, k)
        scale_a, scale_b = torch.empty(n, m // 32), torch.empty(k, m // 32)
        for bad in (
            dict(mat2=torch.empty(m - 128, k)),
            dict(scale_a=torch.empty(n, m // 32 - 4)),
            dict(scale_b=torch.empty(k, m // 32 + 4)),
        ):
            args = dict(
                mat1=mat1, mat2=mat2, scale_a=scale_a, scale_b=scale_b, offs=offs
            )
            args.update(bad)
            with self.assertRaisesRegex(ValueError, "disagree on the contraction"):
                namespace["kernel_main"](**args, output=output, stream=0)
        launch.assert_not_called()
        output.fill_(1.0)
        empty = (
            torch.empty(n, 0),
            torch.empty(0, k),
            torch.empty(n, 0),
            torch.empty(k, 0),
        )
        namespace["kernel_main"](*empty, offs, output, stream=0)
        self.assertEqual(output, torch.zeros_like(output))
        launch.assert_not_called()
        namespace["kernel_main"](mat1, mat2, scale_a, scale_b, offs, output, stream=0)
        launch.assert_called_once()

    @unittest.skipIf(
        not _vendored_rocm_flydsl_available(), "requires ROCm FlyDSL runtime"
    )
    def test_flydsl_mxfp8_wgrad_order(self):
        if not _vendored_rocm_flydsl_available():
            self.skipTest("requires ROCm FlyDSL runtime")

        from torch._inductor.kernel.vendored_templates.flydsl.kernels import (
            make_mxfp8_wgrad_param,
        )

        small = make_mxfp8_wgrad_param(1408, 2048, 8, sc_pair=True)
        self.assertEqual(small.order, "lpt")
        self.assertEqual((small.num_xccs, small.group_r, small.group_c), (8, 2, 2))

        large = make_mxfp8_wgrad_param(4096, 7168, 32, sc_pair=True)
        self.assertEqual(large.order, "idsel")
        self.assertEqual((large.num_xccs, large.group_r, large.group_c), (8, 2, 2))

        partitioned = make_mxfp8_wgrad_param(1408, 2048, 8, sc_pair=True, num_xccs=4)
        self.assertEqual(partitioned.num_xccs, 4)

    @_flydsl_mxfp8_wgrad_e2e
    @parametrize(
        "group_sizes,n,k",
        (([128, 256, 0, 384], 256, 384), ([32, 96, 224, 160], 1408, 2048)),
    )
    def test_flydsl_mxfp8_wgrad_e2e(self, group_sizes, n, k):
        self._require_flydsl_gfx950()

        a, b, a_scale, b_scale, offs, reference = self._make_mxfp8_wgrad_inputs(
            group_sizes, n, k
        )

        def fn(a, b, a_scale, b_scale, offs):
            return self._scaled_grouped_mm_mxfp8(a, b, a_scale, b_scale, offs)

        result, (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor"), a, b, a_scale, b_scale, offs
        )
        self.assertIn("mxfp8_wgrad_gfx950", code)
        self.assertEqual(result.float(), reference, atol=6e-2, rtol=6e-2)

    @_flydsl_mxfp8_wgrad_e2e
    def test_flydsl_mxfp8_wgrad_offs_view_e2e(self):
        self._require_flydsl_gfx950()

        a, b, a_scale, b_scale, offs, reference = self._make_mxfp8_wgrad_inputs(
            [128, 256, 0, 384], 256, 384
        )

        def fn(a, b, a_scale, b_scale, offs):
            bounds = torch.cat([offs.new_zeros(1), offs])
            return self._scaled_grouped_mm_mxfp8(a, b, a_scale, b_scale, bounds[1:])

        result, (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor"), a, b, a_scale, b_scale, offs
        )
        self.assertIn("mxfp8_wgrad_gfx950", code)
        self.assertEqual(result.float(), reference, atol=6e-2, rtol=6e-2)

    @_flydsl_mxfp8_wgrad_e2e
    def test_flydsl_mxfp8_wgrad_dynamic_m_e2e(self):
        from torch._inductor.graph import GraphLowering

        self._require_flydsl_gfx950()

        def fn(a, b, a_scale, b_scale, offs):
            return self._scaled_grouped_mm_mxfp8(a, b, a_scale, b_scale, offs)

        codes: list[str] = []
        torch._dynamo.reset()
        compiled = torch.compile(fn, backend="inductor")
        n, k = 256, 384
        token_counts = ([128, 256, 0, 384], [256, 128, 512, 128], [384, 0, 256, 256])
        with mock.patch.object(GraphLowering, "save_output_code", codes.append):
            for step, group_sizes in enumerate(token_counts):
                a, b, a_scale, b_scale, offs, reference = self._make_mxfp8_wgrad_inputs(
                    group_sizes, n, k
                )
                with torch._dynamo.config.patch(error_on_recompile=step == 2):
                    result = compiled(a, b, a_scale, b_scale, offs)
                self.assertEqual(result.float(), reference, atol=6e-2, rtol=6e-2)
        self.assertEqual(len(codes), 2)
        self.assertIn("mxfp8_wgrad_gfx950", codes[1])

    @_flydsl_mxfp8_wgrad_e2e
    @parametrize("n,k", ((256, 384), (1408, 2048)))
    def test_flydsl_mxfp8_wgrad_nan_stays_in_its_group(self, n, k):
        """NaN in neighbouring groups' tokens or in padding stays out."""
        self._require_flydsl_gfx950()

        # Groups end at 512 and M is padded to 640, so offs[-1] < M.
        group_sizes = [32, 96, 224, 160, 0]
        a, b, a_scale, b_scale, offs, reference = self._make_mxfp8_wgrad_inputs(
            group_sizes + [128], n, k
        )
        offs, reference = offs[:-1], reference[:-1]
        bounds = [0, *offs.tolist()]
        nan = 0x7F  # float8_e4m3fn NaN
        a_u8, b_u8 = a.view(torch.uint8), b.t().view(torch.uint8)
        a_u8[:, bounds[0] : bounds[1]] = nan  # group 0's tokens, in A
        b_u8[:, bounds[3] : bounds[4]] = nan  # group 3's tokens, in B
        a_u8[:, bounds[-1] :] = nan  # the padding past offs[-1], in both
        b_u8[:, bounds[-1] :] = nan

        def fn(a, b, a_scale, b_scale, offs):
            return self._scaled_grouped_mm_mxfp8(a, b, a_scale, b_scale, offs)

        torch._dynamo.reset()
        result = torch.compile(fn, backend="inductor")(a, b, a_scale, b_scale, offs)
        self.assertEqual(result.shape[0], len(group_sizes))
        for group in (1, 2, 4):
            self.assertTrue(torch.isfinite(result[group]).all(), f"group {group}")
            self.assertEqual(
                result[group].float(), reference[group], atol=6e-2, rtol=6e-2
            )

    @unittest.skipIf(not flydsl_utils.runtime_available(), "FlyDSL runtime unavailable")
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA/ROCm not available")
    @unittest.skipIf(torch.version.hip is None, "requires ROCm")
    def test_flydsl_mxfp8_wgrad_traps_on_invalid_offsets(self):
        """Bad device offsets trap; the trap kills the process, so subprocess."""
        import subprocess
        import sys

        self._require_flydsl_gfx950()

        script = """
import sys, torch
import flydsl.compiler as flyc
from torch._inductor.kernel.vendored_templates.flydsl.kernels import (
    mxfp8_wgrad_gfx950 as W,
)
n, k, m = 256, 384, 512
fp8, e8m0 = torch.float8_e4m3fn, torch.float8_e8m0fnu
a = torch.zeros(n, m, device="cuda").to(fp8)
b_t = torch.zeros(k, m, device="cuda").to(fp8)
sa = torch.full((n, m // 32), 127, dtype=torch.uint8, device="cuda").view(e8m0)
sb = torch.full((k, m // 32), 127, dtype=torch.uint8, device="cuda").view(e8m0)
offs = torch.tensor(eval(sys.argv[1]), dtype=torch.int32, device="cuda")
out = torch.empty(4, n, k, dtype=torch.bfloat16, device="cuda")
param = W.make_mxfp8_wgrad_param(n, k, 4, sc_pair=True)
W.launch_mxfp8_wgrad_gfx950(
    out, a, b_t, sa, sb, offs, param, torch.cuda.current_stream(),
    tensor_arg=lambda t: flyc.from_torch_tensor(t).mark_layout_dynamic(),
)
torch.cuda.synchronize()
print("completed")
"""

        def run(offsets):
            return subprocess.run(
                [sys.executable, "-c", script, str(offsets)],
                capture_output=True,
                text=True,
                timeout=600,
            )

        ok = run([128, 256, 384, 512])
        self.assertEqual(ok.returncode, 0, ok.stderr[-2000:])
        self.assertIn("completed", ok.stdout)
        for bad in ([48, 256, 384, 512], [128, 256, 384, 640], [256, 128, 384, 512]):
            proc = run(bad)
            self.assertNotEqual(proc.returncode, 0, f"offsets {bad} did not trap")
            self.assertNotIn("completed", proc.stdout)

    def _require_flydsl_gfx950(self):
        if not flydsl_utils.runtime_available():
            self.skipTest("FlyDSL runtime unavailable")
        if _get_flydsl_device_arch(torch.cuda.current_device()) != "gfx950":
            self.skipTest("requires gfx950")

    @staticmethod
    def _exec_mxfp8_wgrad_template(**namespace):
        import jinja2

        from torch._inductor.kernel.mm_common import load_kernel_template

        source = jinja2.Template(load_kernel_template("flydsl_mxfp8_wgrad")).render(
            gen_defines=lambda: "",
            def_kernel=lambda *names: (
                f"def kernel_main({','.join(names)}, output, stream):"
            ),
            get_output=lambda: "output",
            kernel_name="kernel",
        )
        namespace.update(GEMM_N=256, GEMM_K=384, GEMM_G=2, NUM_XCCS=8)
        exec(compile(source, "<flydsl wgrad template>", "exec"), namespace)
        return namespace

    @classmethod
    def _make_mxfp8_wgrad_inputs(cls, group_sizes, n, k, device="cuda"):
        offs = torch.tensor(group_sizes, device=device, dtype=torch.int32).cumsum(0)
        offs = offs.to(torch.int32)
        m = sum(group_sizes)
        a, a_scale, a_scale_f32 = cls._mxfp8_quantize(
            torch.randn(n, m, device=device) * 0.5
        )
        b_t, b_scale, b_scale_f32 = cls._mxfp8_quantize(
            torch.randn(k, m, device=device) * 0.5
        )

        def deq(q, s):
            return (q.float().reshape(-1, m // 32, 32) * s.unsqueeze(-1)).reshape(-1, m)

        a_deq, b_deq = deq(a, a_scale_f32), deq(b_t, b_scale_f32)
        reference = torch.empty(len(group_sizes), n, k, device=device)
        start = 0
        for group, end in enumerate(offs.tolist()):
            reference[group] = a_deq[:, start:end] @ b_deq[:, start:end].t()
            start = end
        return a, b_t.t(), a_scale, b_scale, offs, reference


class TestFlyDSLMMTemplateHeuristic(TestCase):
    """Pin the register_template_heuristic wiring dense mm_flydsl relies on.

    These run without a GPU and without the FlyDSL package: the point is the
    registration/cascade mechanics an out-of-tree backend plugs into.
    """

    def setUp(self):
        super().setUp()
        import torch._inductor.heuristics.template  # noqa: F401

        self._registry_snapshot = _TEMPLATE_HEURISTIC_REGISTRY.copy()
        self.addCleanup(self._restore_registry)

    def _restore_registry(self):
        clear_registry()
        _TEMPLATE_HEURISTIC_REGISTRY.update(self._registry_snapshot)

    def test_default_heuristic_yields_nothing_on_unregistered_device(self):
        # No device-specific registration for "xpu", so the lookup cascades to
        # the None-device default, which contributes nothing and logs nothing.
        with self.assertNoLogs("torch._inductor.heuristics.registry", level="ERROR"):
            heuristic = get_template_heuristic("mm_flydsl", "xpu", "mm")
        self.assertIsInstance(heuristic, FlyDSLMMTemplateConfigHeuristics)
        self.assertEqual(list(heuristic.get_template_configs(mock.Mock(), "mm")), [])

    def test_hip_heuristic_registration_matches_build(self):
        cls = get_registered_heuristic_class("mm_flydsl", "cuda", "mm")
        if torch.version.hip is not None:
            self.assertIs(cls, HIPFlyDSLMMTemplateConfigHeuristics)
        else:
            self.assertIs(cls, FlyDSLMMTemplateConfigHeuristics)

    def test_vendor_heuristic_wins_on_own_device(self):
        class VendorMMHeuristic(TemplateConfigHeuristics):
            def _get_template_configs_impl(self, kernel_inputs, op_name):
                yield {"TILE_M": 128}

        with override_template_heuristics(
            "vendor", [("mm_flydsl", "mm")], VendorMMHeuristic
        ):
            vendor = get_template_heuristic("mm_flydsl", "vendor", "mm")
            other = get_template_heuristic("mm_flydsl", "xpu", "mm")
            self.assertIsInstance(vendor, VendorMMHeuristic)
            self.assertIsInstance(other, FlyDSLMMTemplateConfigHeuristics)
            self.assertEqual(
                len(list(vendor.get_template_configs(mock.Mock(), "mm"))), 1
            )
            self.assertEqual(list(other.get_template_configs(mock.Mock(), "mm")), [])

    def test_hip_heuristic_should_run_follows_gfx950(self):
        heuristic = HIPFlyDSLMMTemplateConfigHeuristics()
        device = torch.device("cuda", 1)
        inputs = mock.Mock()
        inputs.device.return_value = device
        # should_run chains the GEMM max-autotune gate before the arch probe.
        with (
            inductor_config.patch(max_autotune_gemm=True),
            mock.patch(
                "torch._inductor.codegen.flydsl.flydsl_utils.is_gfx950_device"
            ) as arch,
        ):
            arch.return_value = False
            self.assertFalse(heuristic.should_run(inputs))
            arch.assert_called_once_with(device)
            arch.reset_mock()
            arch.return_value = True
            self.assertTrue(heuristic.should_run(inputs))
            arch.assert_called_once_with(device)

    def test_hip_heuristic_impl_delegates_to_mm_kwargs(self):
        from torch._inductor.kernel_inputs import MMKernelInputs

        layout = mock.Mock()
        mat1, mat2 = mock.Mock(), mock.Mock()
        kernel_inputs = mock.Mock(spec=MMKernelInputs)
        kernel_inputs.output_layout.return_value = layout
        kernel_inputs.mat1mat2.return_value = (mat1, mat2)
        kernel_inputs.device.return_value = torch.device("cuda", 0)
        configs = [{"TILE_M": 128, "GEMM_M": 64}]
        with (
            # should_run gates on max-autotune before reaching the impl.
            inductor_config.patch(max_autotune_gemm=True),
            mock.patch(
                "torch._inductor.codegen.flydsl.flydsl_utils.is_gfx950_device",
                return_value=True,
            ),
            mock.patch(
                "torch._inductor.kernel.mm_common._is_static_problem",
                return_value=(True, True),
            ),
            mock.patch(
                "torch._inductor.kernel.mm.get_flydsl_mm_template_kwargs",
                return_value=configs,
            ) as kwargs_fn,
        ):
            result = list(
                HIPFlyDSLMMTemplateConfigHeuristics().get_template_configs(
                    kernel_inputs, "mm"
                )
            )
        kwargs_fn.assert_called_once_with(layout, mat1, mat2, True, True)
        self.assertEqual([params.to_kwargs() for params in result], configs)

    def test_vendor_choices_class_adds_template_on_own_device(self):
        # The case-B extension: an InductorChoices subclass appends the FlyDSL
        # template's choices for its device only. Registered through
        # register_inductor_choices; the finalize hook is driven directly so
        # the test stops at KernelTemplateChoice objects instead of resolving
        # them into callers, which needs a full graph context.
        from torch._inductor.choices import (
            InductorChoices,
            register_inductor_choices,
            registered_inductor_choices,
            unregister_inductor_choices,
        )
        from torch._inductor.virtualized import _choices, threadlocal

        class VendorMMHeuristic(TemplateConfigHeuristics):
            def _get_template_configs_impl(self, kernel_inputs, op_name):
                yield {"TILE_M": 128}

        class VendorChoices(InductorChoices):
            def uuid(self):
                return "flydsl_vendor_test"

            def _finalize_template_configs(
                self,
                template_choices,
                kernel_inputs,
                templates,
                op_name,
                kwarg_overrides=None,
            ):
                choices = super()._finalize_template_configs(
                    template_choices,
                    kernel_inputs,
                    templates,
                    op_name,
                    kwarg_overrides,
                )
                if kernel_inputs.device_type == "vendor":
                    choices.extend(
                        self.get_ktc(kernel_inputs, mm.flydsl_mm_template, op_name)
                    )
                return choices

        kernel_inputs = mock.Mock()
        kernel_inputs.device_type = "vendor"
        kernel_inputs.nodes.return_value = [mock.Mock(), mock.Mock()]

        # Isolate the global choices handler. unregister_inductor_choices rebuilds
        # a fresh handler rather than restoring the previous thread-local one, so
        # without save/clear/restore (as in test_choices_composition.py) this test
        # would leak a replacement handler and any pre-existing
        # inductor_choices_class would make V.choices a _ComposedInductorChoices.
        unset = object()
        prior_factory = inductor_config.inductor_choices_class
        prior_handler = getattr(threadlocal, _choices._key, unset)
        prior_registrations = registered_inductor_choices()
        inductor_config.inductor_choices_class = None
        for key, _ in prior_registrations:
            unregister_inductor_choices(key)
        if hasattr(threadlocal, _choices._key):
            delattr(threadlocal, _choices._key)

        def _restore_choices():
            inductor_config.inductor_choices_class = None
            for key, _ in registered_inductor_choices():
                unregister_inductor_choices(key)
            for key, factory in prior_registrations:
                register_inductor_choices(key, factory)
            inductor_config.inductor_choices_class = prior_factory
            if hasattr(threadlocal, _choices._key):
                delattr(threadlocal, _choices._key)
            if prior_handler is not unset:
                setattr(threadlocal, _choices._key, prior_handler)

        self.addCleanup(_restore_choices)

        with override_template_heuristics(
            "vendor", [("mm_flydsl", "mm")], VendorMMHeuristic
        ):
            register_inductor_choices("flydsl_vendor_test", VendorChoices)
            handler = V.choices
            vendor_choices = handler._finalize_template_configs(
                {}, kernel_inputs, [], "mm"
            )
            kernel_inputs.device_type = "xpu"
            other_choices = handler._finalize_template_configs(
                {}, kernel_inputs, [], "mm"
            )

        self.assertEqual(len(vendor_choices), 1)
        self.assertIs(vendor_choices[0].template, mm.flydsl_mm_template)
        self.assertEqual(other_choices, [])

    def test_combined_scheduling_routes_flydsl_nodes(self):
        # The in-tree composition an out-of-tree backend mirrors: the shipped
        # CUDACombinedScheduling sends FlyDSL template nodes to FlyDSLScheduling
        # and refuses to fuse epilogues into them. A vendor copying this must
        # cover choose_node_backend and can_fuse_vertical/horizontal, not just
        # codegen_template, or Triton would fuse epilogues into FlyDSL nodes.
        from torch._inductor.codegen.cuda_combined_scheduling import (
            CUDACombinedScheduling,
        )
        from torch._inductor.ir import FlyDSLTemplateBuffer
        from torch._inductor.scheduler import SchedulerNode

        scheduling = CUDACombinedScheduling(None)
        flydsl_node = mock.Mock(spec=SchedulerNode)
        flydsl_node.node = mock.Mock(spec=FlyDSLTemplateBuffer)
        flydsl_node.get_nodes.return_value = [flydsl_node]
        other_node = mock.Mock(spec=SchedulerNode)
        other_node.node = mock.Mock()
        other_node.get_nodes.return_value = [other_node]

        self.assertIs(
            scheduling.choose_node_backend(flydsl_node), scheduling._flydsl_scheduling
        )
        self.assertIs(
            scheduling.choose_node_backend(other_node), scheduling._triton_scheduling
        )
        self.assertFalse(scheduling.can_fuse_vertical(flydsl_node, other_node))
        self.assertFalse(scheduling.can_fuse_horizontal(flydsl_node, other_node))


def _mxfp_case(mxfp_format, shape, device, a_is_transposed=False, b_is_transposed=True):
    operands, scales, references = [], [], []
    for rows, transposed in zip(shape[:2], (a_is_transposed, not b_is_transposed)):
        k = shape[2]
        scale, operand = to_mxfp(
            torch.randn(rows, k, device=device), format=mxfp_format
        )
        if mxfp_format == "mxfp4":
            packed = operand.view(torch.uint8)
            codes = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2)
            reference = _floatx_unpacked_to_f32(codes, 2, 1)
        else:
            reference = operand.float()
        # Independent K-group scales catch premature recycling of live LDS stages.
        scale = (
            scale.view(torch.uint8).int()
            + torch.randint(-2, 3, scale.shape, device=device)
        ).to(torch.uint8)
        reference *= torch.exp2(scale.float() - 127).repeat_interleave(32, dim=1)
        operand = operand.view(torch.uint8)
        operands.append(operand.t().contiguous().t() if transposed else operand)
        scales.append(scale.view(torch.float8_e8m0fnu))
        references.append(reference)
    dtype = torch.float4_e2m1fn_x2 if mxfp_format == "mxfp4" else torch.float8_e4m3fn
    a, b = operands
    a_ref, b_ref = references
    return (a.view(dtype), b.t().view(dtype), *scales), a_ref @ b_ref.t()


def _scaled_mm_mxfp(
    a,
    b,
    sa,
    sb,
    out_dtype=torch.bfloat16,
    scaling_type=ScalingType.BlockWise1x32,
    bias=None,
):
    return F.scaled_mm(
        a,
        b,
        sa,
        scaling_type,
        sb,
        scaling_type,
        SwizzleType.NO_SWIZZLE,
        SwizzleType.NO_SWIZZLE,
        bias=bias,
        output_dtype=out_dtype,
    )


@unittest.skipIf(
    not torch.version.hip or not flydsl_utils.runtime_available(),
    "requires ROCm and FlyDSL",
)
class TestFlyDSLHTIDevice(TestCase):
    def setUp(self):
        super().setUp()
        if torch.cuda.get_device_properties().gcnArchName.split(":")[0] != "gfx950":
            self.skipTest("requires gfx950")
        torch.manual_seed(2026)

    @largeTensorTest("2GB", device="cuda")
    @parametrize("dtype", (torch.bfloat16, torch.float16))
    def test_hti_two_k_tiles_with_concurrent_copy(self, device, dtype):
        import flydsl.compiler as flyc
        import flydsl.expr as fx

        from torch._inductor.kernel.vendored_templates.flydsl.kernels.gemm_gfx950 import (
            GEMM_DTYPE_BF16,
            GEMM_DTYPE_FP16,
            gemm_gfx950,
            make_gemm_gfx950_param,
        )

        # Two K tiles skip the main loop; concurrent memory traffic exposes
        # the leading wave group's outstanding stage-1 A-half-0 copies.
        m = n = 8192
        k = 128
        param = make_gemm_gfx950_param(
            dtype_id=GEMM_DTYPE_BF16 if dtype == torch.bfloat16 else GEMM_DTYPE_FP16,
            tile_m=256,
            tile_n=256,
            tile_k=64,
            m_waves=2,
            n_waves=4,
            use_half_tile_interleaved=True,
            a_is_transposed=False,
            b_is_transposed=True,
        )
        a = torch.randn(m, k, device=device, dtype=dtype)
        b = torch.randn(n, k, device=device, dtype=dtype).t()
        out = torch.empty(m, n, device=device, dtype=dtype)
        args = [flyc.from_torch_tensor(t).mark_layout_dynamic() for t in (out, a, b)]
        args.extend((param, fx.Stream(torch.cuda.current_stream(device).cuda_stream)))
        launch = flyc.compile(gemm_gfx950, *args)
        launch(*args)
        golden = out.clone()
        self.assertEqual(golden, torch.mm(a, b), atol=3e-2, rtol=2e-1)
        torch.cuda.synchronize(device)

        src = torch.empty(256 << 20, dtype=torch.uint8, device=device)
        dst = torch.empty_like(src)
        side_stream = torch.cuda.Stream(device=device)
        bad_launches = torch.zeros((), dtype=torch.int64, device=device)
        launches = 1000
        side_stream.wait_stream(torch.cuda.current_stream(device))
        try:
            for _ in range(launches):
                with torch.cuda.stream(side_stream):
                    dst.copy_(src)
                out.fill_(float("nan"))
                launch(*args)
                bad_launches += (out != golden).any()
        finally:
            torch.cuda.synchronize(device)
        bad_launches = bad_launches.item()
        self.assertEqual(
            bad_launches,
            0,
            msg=f"{bad_launches} of {launches} launches differ from the idle-GPU output",
        )

    @largeTensorTest("2GB", device="cuda")
    @parametrize("dtype", (torch.bfloat16, torch.float16))
    def test_hti_main_loop_with_several_workgroups_per_cu(self, device, dtype):
        import flydsl.compiler as flyc
        import flydsl.expr as fx

        from torch._inductor.kernel.vendored_templates.flydsl.kernels.gemm_gfx950 import (
            GEMM_DTYPE_BF16,
            GEMM_DTYPE_FP16,
            gemm_gfx950,
            make_gemm_gfx950_param,
        )

        # The second wave group runs one barrier behind the first, so the first
        # group refills B half 0 in the main loop while the second group may
        # still have reads of it queued. With several of these small
        # workgroups on each CU, a late read of K tile kt returns K tile kt + 2,
        # the tile copied into that buffer.
        # Inputs in {-1, 0, 1} keep every output exact.
        m = n = 8192
        k = 1024
        param = make_gemm_gfx950_param(
            dtype_id=GEMM_DTYPE_BF16 if dtype == torch.bfloat16 else GEMM_DTYPE_FP16,
            tile_m=64,
            tile_n=128,
            tile_k=64,
            m_waves=2,
            n_waves=2,
            use_half_tile_interleaved=True,
            a_is_transposed=False,
            b_is_transposed=True,
        )
        a = torch.randint(-1, 2, (m, k), device=device).to(dtype)
        b = torch.randint(-1, 2, (n, k), device=device).to(dtype).t()
        expected = (a.double() @ b.double()).to(dtype)
        out = torch.empty(m, n, device=device, dtype=dtype)
        args = [flyc.from_torch_tensor(t).mark_layout_dynamic() for t in (out, a, b)]
        args.extend((param, fx.Stream(torch.cuda.current_stream(device).cuda_stream)))
        launch = flyc.compile(gemm_gfx950, *args)
        bad_launches = torch.zeros((), dtype=torch.int64, device=device)
        launches = 500
        for _ in range(launches):
            out.fill_(float("nan"))
            launch(*args)
            bad_launches += (out != expected).any()
        bad_launches = bad_launches.item()
        self.assertEqual(
            bad_launches,
            0,
            msg=f"{bad_launches} of {launches} launches are not exact",
        )


instantiate_device_type_tests(TestFlyDSLHTIDevice, globals(), only_for="cuda")


@unittest.skipIf(
    not torch.version.hip or not flydsl_utils.runtime_available(),
    "requires ROCm and FlyDSL",
)
class TestFlyDSLMXFPDevice(TestCase):
    def setUp(self):
        super().setUp()
        if torch.cuda.get_device_properties().gcnArchName.split(":")[0] != "gfx950":
            self.skipTest("requires gfx950")
        torch.manual_seed(2026)

    @parametrize(
        "mxfp_format,tile_k",
        (("mxfp8", 128), ("mxfp8", 256), ("mxfp4", 256), ("mxfp4", 512)),
    )
    @parametrize("out_dtype", (torch.bfloat16, torch.float16))
    @parametrize("tile_m", (64, 128))
    def test_hti_scale_chunks(self, device, mxfp_format, tile_k, out_dtype, tile_m):
        from torch._inductor.heuristics.template import flydsl as h
        from torch._inductor.kernel.vendored_templates.flydsl.kernels import (
            GEMM_DTYPE_MXFP4,
            GEMM_DTYPE_MXFP8,
        )

        cfg = asdict(h.FlyDSLGemmConfig(tile_m, 128, tile_k, 2, 2, 2, 0, True))
        param = h._make_gemm_param(
            cfg,
            dtype_id=GEMM_DTYPE_MXFP8 if mxfp_format == "mxfp8" else GEMM_DTYPE_MXFP4,
        )
        self.assertEqual(param.scale_chunk_tiles, max(2, 65536 // (tile_m * tile_k)))
        self.assertEqual(param.scale_row_bytes, tile_k * param.scale_chunk_tiles // 32)
        # Include even tails away from scale-chunk boundaries, including
        # after both scale slots have been recycled.
        for k in (
            2 * tile_k,
            3 * tile_k,
            4 * tile_k,
            5 * tile_k * param.scale_chunk_tiles,
            5 * tile_k * param.scale_chunk_tiles + 128,
        ):
            with (
                self.subTest(k=k),
                inductor_config.patch(
                    max_autotune_gemm=True,
                    max_autotune_gemm_backends="FLYDSL",
                    flydsl_enable_autotuning=True,
                ),
                mock.patch.object(h, "get_gemm_configs", return_value=[cfg]),
            ):
                inputs, reference = _mxfp_case(mxfp_format, (65, 104, k), device)
                torch._dynamo.reset()
                compiled = torch.compile(_scaled_mm_mxfp, fullgraph=True)
                actual, code = run_and_get_code(compiled, *inputs, out_dtype)
                self.assertIn("async_compile.flydsl", "\n".join(code))
                self.assertEqual(actual.dtype, out_dtype)
                self.assertEqual(actual, reference.to(out_dtype), atol=3e-2, rtol=2e-2)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    actual = compiled(*inputs, out_dtype)
                for factor in (1, 2):
                    if factor == 2:
                        inputs[2].view(torch.uint8).add_(1)
                    actual.fill_(float("nan"))
                    graph.replay()
                    self.assertEqual(
                        actual, (reference * factor).to(out_dtype), atol=3e-2, rtol=2e-2
                    )

    @parametrize("mxfp_format", ("mxfp4", "mxfp8", None))
    @parametrize("out_dtype", (torch.bfloat16, torch.float16))
    def test_compiled_routes(self, device, mxfp_format, out_dtype):
        if mxfp_format is None:
            a = torch.randn(64, 128, device=device).to(torch.float8_e4m3fn)
            b = torch.randn(64, 128, device=device).to(torch.float8_e4m3fn).t()
            scale = torch.ones((), device=device)
            inputs = (a, b, scale, scale, out_dtype, ScalingType.TensorWise)
            reference = _scaled_mm_mxfp(*inputs)
        else:
            inputs, reference = _mxfp_case(mxfp_format, (64, 96, 256), device)
            eager = _scaled_mm_mxfp(*inputs, out_dtype=out_dtype)
            self.assertEqual(eager, reference.to(out_dtype), atol=3e-2, rtol=2e-2)
            inputs, reference = _mxfp_case(mxfp_format, (64, 4096, 4096), device)
            bias = torch.randn(4096, device=device, dtype=out_dtype)
            inputs = (*inputs, out_dtype, ScalingType.BlockWise1x32, bias)
            reference = reference + bias
        with inductor_config.patch(
            max_autotune=True,
            flydsl_enable_autotuning=False,
            max_autotune_gemm_backends="FLYDSL" if mxfp_format else "ATEN,FLYDSL",
        ):
            torch._dynamo.reset()
            actual, code = run_and_get_code(
                torch.compile(_scaled_mm_mxfp, fullgraph=True), *inputs
            )
        self.assertEqual(actual.dtype, out_dtype)
        if mxfp_format is None:
            self.assertEqual(actual, reference)
        self.assertEqual(actual, reference.to(out_dtype), atol=3e-2, rtol=2e-2)
        self.assertEqual(
            "async_compile.flydsl" in "\n".join(code), mxfp_format is not None
        )
        if mxfp_format is not None:
            self.assertIn("_precompile", "\n".join(code))


instantiate_device_type_tests(TestFlyDSLMXFPDevice, globals(), only_for="cuda")


@unittest.skipIf(
    not torch.version.hip or not flydsl_utils.runtime_available(),
    "requires ROCm and FlyDSL",
)
class TestFlyDSLFullTileDevice(TestCase):
    def setUp(self):
        super().setUp()
        if torch.cuda.get_device_properties().gcnArchName.split(":")[0] != "gfx950":
            self.skipTest("requires gfx950")
        torch.manual_seed(2026)

    @largeTensorTest("1GB", device="cuda")
    @parametrize("dtype", (torch.bfloat16, torch.float16))
    def test_full_tile_refill_waits_for_lds_reads(self, device, dtype):
        import flydsl.compiler as flyc
        import flydsl.expr as fx

        from torch._inductor.kernel.vendored_templates.flydsl.kernels.gemm_gfx950 import (
            GEMM_DTYPE_BF16,
            GEMM_DTYPE_FP16,
            gemm_gfx950,
            make_gemm_gfx950_param,
        )

        # The main loop refills the LDS stage that the previous iteration read.
        # This small tile puts many workgroups on each CU, so an LDS read still
        # queued at the barrier can return the refilled data (K tile kt + 2
        # instead of kt) unless the barrier waits for LDS reads.
        # Inputs in {-1, 0, 1} keep every output exact.
        m = n = 4096
        k = 1024
        param = make_gemm_gfx950_param(
            dtype_id=GEMM_DTYPE_BF16 if dtype == torch.bfloat16 else GEMM_DTYPE_FP16,
            tile_m=64,
            tile_n=64,
            tile_k=64,
            stages=2,
            m_waves=2,
            n_waves=2,
            group_m=0,
            use_half_tile_interleaved=False,
            a_is_transposed=False,
            b_is_transposed=True,
        )
        a = torch.randint(-1, 2, (m, k), device=device).to(dtype)
        b = torch.randint(-1, 2, (n, k), device=device).to(dtype).t()
        expected = (a.double() @ b.double()).to(dtype)
        out = torch.empty(m, n, device=device, dtype=dtype)
        args = [flyc.from_torch_tensor(t).mark_layout_dynamic() for t in (out, a, b)]
        args.extend((param, fx.Stream(torch.cuda.current_stream(device).cuda_stream)))
        launch = flyc.compile(gemm_gfx950, *args)
        bad_launches = torch.zeros((), dtype=torch.int64, device=device)
        launches = 500
        for _ in range(launches):
            out.fill_(float("nan"))
            launch(*args)
            bad_launches += (out != expected).any()
        bad_launches = bad_launches.item()
        self.assertEqual(
            bad_launches,
            0,
            msg=f"{bad_launches} of {launches} launches are not exact",
        )


instantiate_device_type_tests(TestFlyDSLFullTileDevice, globals(), only_for="cuda")

if __name__ == "__main__":
    from torch._inductor.test_case import run_tests

    run_tests()
