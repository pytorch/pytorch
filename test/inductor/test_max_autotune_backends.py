# Owner(s): ["module: inductor"]

import contextlib
from types import SimpleNamespace
from unittest import mock

import torch
from torch._inductor import config, utils
from torch._inductor.virtualized import V
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    TestCase,
)


class TestMaxAutotuneBackends(TestCase):
    hw_classification = HardwareClassification.GENERIC

    @parametrize("arch", [(8, 0), (9, 0), (10, 0), (10, 3), (11, 0), (12, 0)])
    def test_auto_uses_target_device(self, arch):
        device = torch.device("cuda:1")
        with (
            config.patch(max_autotune_gemm_backends="AUTO"),
            mock.patch.object(torch.version, "hip", None),
            mock.patch.object(
                torch.cuda, "get_device_capability", return_value=arch
            ) as capability,
        ):
            self.assertEqual(
                utils._use_autotune_backend("NVGEMM", device), arch[0] == 10
            )
            capability.assert_called_once_with(device)
            self.assertFalse(utils._is_only_autotune_backend("NVGEMM"))

    @parametrize("backend", ["ATEN", "TRITON", "CPP", "NVGEMM", "CUTLASS", "CK"])
    @parametrize("target", [None, torch.device("cpu"), torch.device("cuda")])
    def test_auto_without_cuda_initialization(self, backend, target):
        with (
            config.patch(max_autotune_gemm_backends="AUTO"),
            mock.patch.object(torch.version, "hip", "7.0"),
            mock.patch.object(torch.cuda, "get_device_capability") as capability,
        ):
            self.assertEqual(
                utils._use_autotune_backend(backend, target),
                backend in ("ATEN", "TRITON", "CPP"),
            )
            capability.assert_not_called()

    @parametrize("backends", ["ATEN,TRITON,CPP", "NVGEMM", " aten, nvgemm "])
    def test_explicit_backends(self, backends):
        with (
            config.patch(max_autotune_gemm_backends=backends),
            mock.patch.object(torch.cuda, "get_device_capability") as capability,
        ):
            self.assertEqual(
                utils._use_autotune_backend("NVGEMM", torch.device("cuda")),
                "NVGEMM" in backends.upper(),
            )
            self.assertEqual(
                utils._is_only_autotune_backend("NVGEMM"), backends == "NVGEMM"
            )
            capability.assert_not_called()

    @parametrize(
        "dependency", ["ensure_cute_available", "ensure_nv_universal_gemm_available"]
    )
    def test_missing_dependency_keeps_other_backends(self, dependency):
        with (
            config.patch(max_autotune_gemm_backends="AUTO", max_autotune=True),
            mock.patch.object(utils, dependency, return_value=False),
        ):
            self.assertFalse(
                utils.use_nv_universal_gemm_template(None, 64, 64, 64, None, None)
            )
            self.assertTrue(utils._use_autotune_backend("ATEN"))
            self.assertTrue(utils._use_autotune_backend("TRITON"))
            self.assertTrue(utils._use_autotune_backend("CPP"))

    def test_aoti_declines_nvgemm(self):
        with (
            config.patch(max_autotune_gemm_backends="AUTO", max_autotune=True),
            mock.patch.object(utils, "ensure_cute_available", return_value=True),
            mock.patch.object(
                utils, "ensure_nv_universal_gemm_available", return_value=True
            ),
            mock.patch.object(
                torch.cuda,
                "get_device_capability",
                side_effect=RuntimeError("CUDA unavailable"),
            ) as capability,
            V.set_aot_compilation(True),
        ):
            layout = SimpleNamespace(device=torch.device("cuda"))
            self.assertFalse(
                utils.use_nv_universal_gemm_template(layout, 64, 64, 64, None, None)
            )
            capability.assert_not_called()

    def test_aoti_auto_backend_does_not_query_cuda(self):
        with (
            config.patch(max_autotune_gemm_backends="AUTO"),
            mock.patch.object(
                torch.cuda,
                "get_device_capability",
                side_effect=RuntimeError("CUDA unavailable"),
            ) as capability,
            V.set_aot_compilation(True),
        ):
            self.assertFalse(
                utils._use_autotune_backend("NVGEMM", torch.device("cuda"))
            )
            capability.assert_not_called()

    @parametrize("arch", [(9, 0), (10, 0)])
    def test_template_uses_auto_backends(self, arch):
        target = torch.device("cuda:1")
        operand = SimpleNamespace(get_name=lambda: "input")
        with (
            config.patch(max_autotune_gemm_backends="AUTO", max_autotune=True),
            mock.patch.object(utils, "ensure_cute_available", return_value=True),
            mock.patch.object(
                utils, "ensure_nv_universal_gemm_available", return_value=True
            ),
            mock.patch.object(torch.version, "hip", None),
            mock.patch.object(
                torch.cuda, "get_device_capability", return_value=arch
            ) as capability,
            V.set_graph_handler(
                SimpleNamespace(
                    unaligned_buffers=set(), cpp_wrapper=False, fx_wrapper=False
                )
            ),
            V.set_aot_compilation(False),
        ):
            layout = SimpleNamespace(device=target)
            self.assertEqual(
                utils.use_nv_universal_gemm_template(
                    layout, 64, 64, 64, operand, operand
                ),
                arch[0] == 10,
            )
            capability.assert_called_once_with(target)

    @parametrize("explicit", [False, True])
    @parametrize("wrapper", ["cpp_wrapper", "fx_wrapper"])
    def test_non_python_wrapper_declines_nvgemm(self, explicit, wrapper):
        backends = "NVGEMM" if explicit else "AUTO"
        with (
            config.patch(
                {
                    "max_autotune_gemm_backends": backends,
                    "max_autotune": True,
                    wrapper: True,
                }
            ),
            mock.patch.object(utils, "ensure_cute_available", return_value=True),
            mock.patch.object(
                utils, "ensure_nv_universal_gemm_available", return_value=True
            ),
            mock.patch.object(
                torch.cuda,
                "get_device_capability",
                side_effect=RuntimeError("CUDA unavailable"),
            ) as capability,
            V.set_graph_handler(
                SimpleNamespace(
                    cpp_wrapper=wrapper == "cpp_wrapper",
                    fx_wrapper=wrapper == "fx_wrapper",
                )
            ),
            V.set_aot_compilation(False),
        ):
            layout = SimpleNamespace(device=torch.device("cuda"))
            self.assertFalse(
                utils.use_nv_universal_gemm_template(layout, 64, 64, 64, None, None)
            )
            if not explicit:
                self.assertFalse(utils._use_autotune_backend("NVGEMM", layout.device))
                self.assertTrue(utils._use_autotune_backend("ATEN"))
                self.assertTrue(utils._use_autotune_backend("TRITON"))
            capability.assert_not_called()


instantiate_parametrized_tests(TestMaxAutotuneBackends)


class TestMaxAutotuneBackendsDevice(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @parametrize("missing_dependency", [False, True])
    def test_dynamic_addmm(self, device, missing_dependency):
        def fn(a, b, bias):
            return torch.addmm(bias, a, b)

        with (
            config.patch(max_autotune_gemm_backends="AUTO", force_disable_caches=True),
            mock.patch.object(
                utils, "ensure_nv_universal_gemm_available", return_value=False
            )
            if missing_dependency
            else contextlib.nullcontext(),
        ):
            compiled = torch.compile(
                fn, dynamic=True, fullgraph=True, mode="max-autotune-no-cudagraphs"
            )
            for m, n, k in [(64, 128, 256), (96, 160, 320), (64, 128, 256)]:
                a = torch.randn(m, k, device=device, dtype=torch.bfloat16)
                b = torch.randn(k, n, device=device, dtype=torch.bfloat16)
                bias = torch.randn(n, device=device, dtype=torch.bfloat16)
                self.assertEqual(
                    compiled(a, b, bias), fn(a, b, bias), rtol=0.02, atol=0.05
                )


instantiate_device_type_tests(
    TestMaxAutotuneBackendsDevice, globals(), except_for="cpu"
)


if __name__ == "__main__":
    run_tests()
