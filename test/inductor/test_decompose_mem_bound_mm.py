# Owner(s): ["module: inductor"]

import logging
import unittest
from unittest import mock

import torch
import torch._inductor
from torch._dynamo import device_interface as device_interface_mod
from torch._dynamo.device_interface import DeviceInterface
from torch._dynamo.utils import counters
from torch._inductor.fx_passes.decompose_mem_bound_mm import (
    check_device,
    should_decompose_bmm,
    should_decompose_mm,
)
from torch._inductor.test_case import run_tests, TestCase
from torch._inductor.utils import run_and_get_code
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import GuardOnDataDependentSymNode, ShapeEnv
from torch.testing import FileCheck
from torch.testing._internal.common_device_type import (
    instantiate_device_type_tests,
    skipIf,
)
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    is_navi3_arch,
    isRocmArchAnyOf,
    NAVI3_5_ARCH,
    parametrize,
    patch_test_members,
    preserves_unittest_skip_marks,
    subtest,
)
from torch.utils._triton import has_triton


# RDNA3 (Navi3) and RDNA3.5 (Navi3.5, e.g. gfx1151) share the hardware GEMM
# accuracy limitation that the looser tolerance below accounts for.
def _is_rdna3_x():
    return is_navi3_arch() or isRocmArchAnyOf(NAVI3_5_ARCH)


class MyModule(torch.nn.Module):
    def __init__(self, n_input: int, n_output: int, has_bias: bool) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(n_input, n_output, bias=has_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class MyModule2(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, input1, input2):
        output = torch.bmm(input1, input2)
        return output


class MyModule3(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, input1, input2):
        output = torch.mm(input1, input2)
        return output


class _TestDecomposeAddMM(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(
        self, z: torch.Tensor, x: torch.Tensor, y: torch.Tensor
    ) -> torch.Tensor:
        return torch.ops.aten.addmm.default(z, x, y)


class _DecomposeMemMMMixin:
    """Shared tolerance and comparison helpers for Generic and Accelerator classes."""

    def __init__(self, method_name="runTest", methodName="runTest"):
        super().__init__(method_name, methodName)
        self.atol = 1e-3
        self.rtol = 1e-3

    def setup_tolerance(self, rtol=None, atol=None):
        if rtol is None:
            rtol = self.rtol
        if atol is None:
            atol = self.atol
        self.rtol = rtol
        self.atol = atol

    def compare_dict_tensors(self, ref_dict, res_dict, rtol=None, atol=None):
        self.setup_tolerance(rtol, atol)
        if len(set(ref_dict.keys())) != len(set(res_dict.keys())):
            return False
        for key1 in ref_dict:
            key2 = "_orig_mod." + key1
            if key2 not in res_dict:
                raise AssertionError(f"{key1} does not exist in traced module")
            if not torch.allclose(
                ref_dict[key1], res_dict[key2], rtol=self.rtol, atol=self.atol
            ):
                return False
        return True

    def compare_pred(self, module, traced, input, rtol=None, atol=None):
        self.setup_tolerance(rtol, atol)
        ref = module(*input)
        res = traced(*input)
        self.assertEqual(ref, res, rtol=self.rtol, atol=self.atol)

    def compare_parameters(self, module, traced, rtol=None, atol=None):
        self.setup_tolerance(rtol, atol)
        ref_params = dict(module.named_parameters())
        res_params = dict(traced.named_parameters())
        self.assertTrue(
            self.compare_dict_tensors(
                ref_params, res_params, rtol=self.rtol, atol=self.atol
            )
        )

    def compare_gradients(self, module, traced, rtol=None, atol=None):
        self.setup_tolerance(rtol, atol)
        ref_grad = {key: param.grad for key, param in module.named_parameters()}
        res_grad = {key: param.grad for key, param in traced.named_parameters()}
        self.assertTrue(
            self.compare_dict_tensors(
                ref_grad, res_grad, rtol=self.rtol, atol=self.atol
            )
        )


@torch._inductor.config.patch(
    post_grad_fusion_options={
        "decompose_mm_pass": {},
    }
)
@instantiate_parametrized_tests
@preserves_unittest_skip_marks()
class TestDecomposeMemMM(_DecomposeMemMMMixin, TestCase):
    hw_classification = HardwareClassification.GENERIC

    @parametrize(
        "b,m,k,n,should_decompose",
        [(1, 2, 2, 2, True), (2, 2, 2, 2, False)],
    )
    def test_decompose_bmm_cpu(self, b, m, n, k, should_decompose):
        torch._logging.set_logs(inductor=logging.DEBUG)
        mat1 = torch.randn(b, m, k)
        mat2 = torch.randn(b, k, n)

        counters.clear()

        module = MyModule2()
        traced = torch.compile(module)
        input = [mat1, mat2]
        self.compare_pred(module, traced, input)

        expected_val = 1 if should_decompose else 0
        self.assertEqual(
            counters["inductor"]["decompose_bmm"],
            expected_val,
        )
        counters.clear()

    @parametrize(
        "m,k,n, should_decompose",
        [(1, 64, 16, True), (2, 64, 16, False), (1, 64, 32, True)],
    )
    def test_decompose_mm_cpu(self, m, n, k, should_decompose):
        torch._logging.set_logs(inductor=logging.DEBUG)
        mat1 = torch.randn(m, k)
        mat2 = torch.randn(k, n)
        counters.clear()

        module = MyModule3()
        traced = torch.compile(module)
        input = [mat1, mat2]
        self.compare_pred(module, traced, input)

        expected_val = 1 if should_decompose else 0
        self.assertEqual(
            counters["inductor"]["decompose_mm"],
            expected_val,
        )
        counters.clear()


@preserves_unittest_skip_marks()
class TestDecomposeMemMMAccelerator(_DecomposeMemMMMixin, TestCase):
    """Decomposition behavior on accelerator devices."""

    hw_classification = HardwareClassification.ACCELERATOR

    def setUp(self):
        super().setUp()
        # config.patch cannot be a class decorator here: it returns a subclass
        # whose __dict__ holds no test methods, so instantiate_device_type_tests
        # would silently collect zero tests.
        ctx = torch._inductor.config.patch(
            post_grad_fusion_options={"decompose_mm_pass": {}}
        )
        ctx.__enter__()
        self.addCleanup(ctx.__exit__, None, None, None)

    @parametrize(
        "b,m,k,n,should_decompose",
        [(10240, 2, 2, 2, True), (10240, 2, 32, 32, False), (2000, 2, 2, 2, False)],
    )
    @skipIf(not has_triton(), "requires triton")
    def test_decompose_bmm(self, device, b, m, n, k, should_decompose):
        torch._logging.set_logs(inductor=logging.DEBUG)
        mat1 = torch.randn(b, m, k, device=device).requires_grad_(True)
        mat2 = torch.randn(b, k, n, device=device).requires_grad_(True)

        counters.clear()

        module = MyModule2().to(device)
        traced = torch.compile(module)
        input = [mat1, mat2]
        ref = module(*input)
        res = traced(*input)

        self.compare_pred(module, traced, input)

        expected_val = 1 if should_decompose and has_triton() else 0
        self.assertEqual(
            counters["inductor"]["decompose_bmm"],
            expected_val,
        )

        ref.sum().backward()
        res.sum().backward()
        self.compare_parameters(module, traced)
        self.compare_gradients(module, traced)

        expected_val = 3 if should_decompose and has_triton() else 0
        self.assertEqual(
            counters["inductor"]["decompose_bmm"],
            expected_val,
        )
        counters.clear()

    @parametrize(
        "m,k,n, should_decompose",
        [(20480, 5, 2, True), (20480, 32, 2, False), (2048, 2, 2, False)],
    )
    @parametrize("has_bias", [True, False])
    @skipIf(not has_triton(), "requires triton")
    def test_decompose_linear(self, device, m, n, k, has_bias, should_decompose):
        torch._logging.set_logs(inductor=logging.DEBUG)
        input = torch.randn(m, k, device=device).requires_grad_(True)

        counters.clear()

        module = MyModule(k, n, has_bias).to(device)
        traced = torch.compile(module)
        input = [input]
        ref = module(*input)
        res = traced(*input)

        self.compare_pred(module, traced, input)

        expected_val = 1 if should_decompose and has_triton() else 0
        if has_bias:
            self.assertEqual(
                counters["inductor"]["decompose_addmm"],
                expected_val,
            )
        else:
            self.assertEqual(
                counters["inductor"]["decompose_mm"],
                expected_val,
            )
        decompose_mm_fwd = counters["inductor"]["decompose_mm"]

        ref.sum().backward()
        res.sum().backward()

        self.compare_parameters(module, traced)
        self.compare_gradients(module, traced)

        self.assertEqual(
            counters["inductor"]["decompose_mm"] - decompose_mm_fwd,
            expected_val,
        )
        counters.clear()

    # We have to increase tolerance for navi3 because all fp16, bf16
    # GEMMs operations have an accuracy issue caused by hardware limitation
    @patch_test_members(
        {
            "atol": 2e-3 if _is_rdna3_x() else 1e-3,
            "rtol": 2e-3 if _is_rdna3_x() else 1e-3,
        }
    )
    @parametrize(
        "m,k,n, should_decompose",
        [(20480, 5, 2, True), (20480, 32, 2, False), (2048, 2, 2, False)],
    )
    @parametrize("has_bias", [True, False])
    @skipIf(not has_triton(), "requires triton")
    def test_decompose_linear_mixed_precision(
        self, device, m, n, k, has_bias, should_decompose
    ):
        with torch.amp.autocast(
            device_type=torch.device(device).type, dtype=torch.bfloat16
        ):
            torch._logging.set_logs(inductor=logging.DEBUG)
            input = torch.randn(m, k, device=device).requires_grad_(True)

            counters.clear()

            module = MyModule(k, n, has_bias).to(device)
            traced = torch.compile(module)
            input = [input]
            ref = module(*input)
            res = traced(*input)

            self.compare_pred(module, traced, input)

            expected_val = 1 if should_decompose and has_triton() else 0
            if has_bias:
                self.assertEqual(
                    counters["inductor"]["decompose_addmm"],
                    expected_val,
                )
            else:
                self.assertEqual(
                    counters["inductor"]["decompose_mm"],
                    expected_val,
                )
            decompose_mm_fwd = counters["inductor"]["decompose_mm"]

            ref.sum().backward()
            res.sum().backward()

            self.compare_parameters(module, traced)
            self.compare_gradients(module, traced)

            self.assertEqual(
                counters["inductor"]["decompose_mm"] - decompose_mm_fwd,
                expected_val,
            )
            counters.clear()

    @parametrize(
        "m,k,n, should_decompose",
        [(20480, 5, 2, True), (20480, 32, 2, False), (2048, 2, 2, False)],
    )
    @parametrize("has_bias", [True, False])
    @skipIf(not has_triton(), "requires triton")
    def test_decompose_mm(self, device, m, n, k, has_bias, should_decompose):
        torch._logging.set_logs(inductor=logging.DEBUG)
        mat1 = torch.randn(m, k, device=device).requires_grad_(True)
        mat2 = torch.randn(k, n, device=device).requires_grad_(True)

        counters.clear()

        module = MyModule3().to(device)
        traced = torch.compile(module)
        input = [mat1, mat2]
        ref = module(*input)
        res = traced(*input)

        self.compare_pred(module, traced, input)

        expected_val = 1 if should_decompose and has_triton() else 0
        self.assertEqual(
            counters["inductor"]["decompose_mm"],
            expected_val,
        )
        decompose_mm_fwd = counters["inductor"]["decompose_mm"]

        ref.sum().backward()
        res.sum().backward()
        self.compare_parameters(module, traced)
        self.compare_gradients(module, traced)

        expected_val = 1 if should_decompose and has_triton() else 0
        self.assertEqual(
            counters["inductor"]["decompose_mm"] - decompose_mm_fwd,
            expected_val,
        )
        counters.clear()

    # We have to increase tolerance for navi3 because all fp16, bf16
    # GEMMs operations have an accuracy issue caused by hardware limitation
    @patch_test_members(
        {
            "atol": 8e-3 if _is_rdna3_x() else 1e-3,
            "rtol": 8e-3 if _is_rdna3_x() else 1e-3,
        }
    )
    @parametrize(
        "m,k,n, should_decompose",
        [(20480, 5, 2, True), (20480, 32, 2, False), (2048, 2, 2, False)],
    )
    @parametrize("has_bias", [True, False])
    @skipIf(not has_triton(), "requires triton")
    def test_decompose_mm_mixed_precision(
        self, device, m, n, k, has_bias, should_decompose
    ):
        with torch.amp.autocast(
            device_type=torch.device(device).type, dtype=torch.bfloat16
        ):
            torch._logging.set_logs(inductor=logging.DEBUG)
            mat1 = torch.randn(m, k, device=device).requires_grad_(True)
            mat2 = torch.randn(k, n, device=device).requires_grad_(True)

            counters.clear()

            module = MyModule3().to(device)
            traced = torch.compile(module)
            input = [mat1, mat2]
            ref = module(*input)
            res = traced(*input)

            self.compare_pred(module, traced, input)

            expected_val = 1 if should_decompose and has_triton() else 0
            self.assertEqual(
                counters["inductor"]["decompose_mm"],
                expected_val,
            )
            decompose_mm_fwd = counters["inductor"]["decompose_mm"]

            ref.sum().backward()
            res.sum().backward()
            self.compare_parameters(module, traced)
            self.compare_gradients(module, traced)

            expected_val = 1 if should_decompose and has_triton() else 0
            self.assertEqual(
                counters["inductor"]["decompose_mm"] - decompose_mm_fwd,
                expected_val,
            )
            counters.clear()

    @unittest.skip
    @parametrize("m,k,n, should_decompose", [(20480, 5, 2, True)])
    @parametrize("has_bias", [True, False])
    def test_dynamic_shape(self, device, m, n, k, has_bias, should_decompose):
        torch._logging.set_logs(inductor=logging.DEBUG)
        input = torch.randn(m, k, device=device).requires_grad_(True)

        counters.clear()

        module = MyModule(k, n, has_bias).to(device)
        traced = torch.compile(module, dynamic=True)
        input = [input]
        ref = module(*input)
        res = traced(*input)

        self.compare_pred(module, traced, input)

        expected_val = 1 if should_decompose and has_triton() else 0
        if has_bias:
            self.assertEqual(
                counters["inductor"]["decompose_addmm"],
                expected_val,
            )

        ref.sum().backward()
        res.sum().backward()

        self.compare_parameters(module, traced)
        self.compare_gradients(module, traced)

        expected_val = (1 if has_bias else 2) if has_triton() else 0

        self.assertEqual(
            counters["inductor"]["decompose_mm"],
            expected_val,
        )
        counters.clear()

    @skipIf(not has_triton(), "requires triton")
    def test_realize_input(self, device):
        m = 20480
        k = 5
        n = 2
        torch._logging.set_logs(inductor=logging.DEBUG)
        input1 = torch.randn(m, k, device=device).T.contiguous()
        input2 = torch.randn(k, n, device=device)

        @torch.compile()
        def foo(x, y):
            return x.T.contiguous() @ y

        _, code = run_and_get_code(foo, input1, input2)

        # two kernels generated
        FileCheck().check_count(".run(", 2, exactly=True).run(code[0])

    def test_check_device(self, device):
        m = 5
        k = 5
        n = 2
        torch._logging.set_logs(inductor=logging.DEBUG)

        input1 = torch.randn(m, k, device=device)
        input2 = torch.randn(k, n, device=device)
        self.assertTrue(check_device(input1, input2, device=torch.device(device).type))
        self.assertFalse(check_device(input1, input2, device="cpu"))

        input1 = torch.randn(m, k)
        input2 = torch.randn(k, n)
        self.assertTrue(check_device(input1, input2, device="cpu"))
        self.assertFalse(check_device(input1, input2))

        input1 = torch.randn(m, k, device=device)
        input2 = torch.randn(k, n)
        self.assertFalse(check_device(input1, input2, device="gpu"))
        self.assertFalse(check_device(input1, input2, device="cpu"))

        self.assertFalse(check_device(input1, input2, device="mtia"))

    @torch._inductor.config.patch(
        post_grad_fusion_options={
            "decompose_mm_pass": {"skip_dynamic_shape_dim_check": True},
        }
    )
    @skipIf(not has_triton(), "requires triton")
    def test_dynamic_shape_decompose_addmm(self, device):
        m, k, n = 19494144, 8, 8
        input = torch.randn(m, k, device=device).requires_grad_(False)
        weight = torch.randn(k, n, device=device).requires_grad_(False)
        bias = torch.randn(n, device=device).requires_grad_(False)

        counters.clear()

        module = _TestDecomposeAddMM().to(device)
        traced = torch.compile(module, dynamic=True)
        input = [bias, input, weight]

        self.compare_pred(module, traced, input)

        self.assertEqual(
            counters["inductor"]["decompose_addmm"],
            1,
        )
        counters.clear()


class TestDecomposeBmmCpuDynamicShape(TestCase):
    """CPU bmm decomposition when the batch dim is symbolic.

    Kept out of TestDecomposeMemMMAccelerator because these cases need no GPU.
    """

    hw_classification = HardwareClassification.CPU

    _ENABLED = {"decompose_mm_pass": {"bmm_skip_dynamic_shape_dim_check": True}}
    _DISABLED = {"decompose_mm_pass": {}}

    def _bmm_nodes(self, batch1, batch2, shape_env=None):
        """Two fx nodes whose meta["val"] are the operands of a CPU bmm."""
        with FakeTensorMode(shape_env=shape_env or ShapeEnv()):
            mat1 = torch.empty(batch1, 20, 65, device="cpu")
            mat2 = torch.empty(batch2, 65, 5, device="cpu")
        graph = torch.fx.Graph()
        node1 = graph.placeholder("mat1")
        node1.meta["val"] = mat1
        node2 = graph.placeholder("mat2")
        node2.meta["val"] = mat2
        return node1, node2

    def _unbacked_bmm_nodes(self):
        """bmm operands whose batch dim the shape env cannot bound.

        The symbol has to come from the same shape env the fake tensors are
        built in, or the two disagree about what is known.
        """
        shape_env = ShapeEnv()
        size = shape_env.create_unbacked_symint()
        torch._check(size >= 0)
        return self._bmm_nodes(size, size, shape_env)

    def _decomposes(self, node1, node2, options):
        with torch._inductor.config.patch(post_grad_fusion_options=options):
            return should_decompose_bmm(node1, node2)

    def test_unprovable_batch_guards_by_default(self):
        # Without the flag the threshold comparison is evaluated directly, which
        # a batch dim the shape env cannot bound does not survive.
        nodes = self._unbacked_bmm_nodes()
        with self.assertRaises(GuardOnDataDependentSymNode):
            self._decomposes(*nodes, self._DISABLED)

    def test_batch_over_threshold_not_decomposed_by_default(self):
        nodes = self._bmm_nodes(64, 64)
        self.assertFalse(self._decomposes(*nodes, self._DISABLED))

    def test_unprovable_batch_decomposed_when_enabled(self):
        nodes = self._unbacked_bmm_nodes()
        self.assertTrue(self._decomposes(*nodes, self._ENABLED))

    def test_batch_size_irrelevant_when_enabled(self):
        # Enabling the flag switches the criterion from batch size to operand
        # size, so a large batch with small operands now decomposes.
        nodes = self._bmm_nodes(64, 64)
        self.assertTrue(self._decomposes(*nodes, self._ENABLED))

    def test_large_operands_not_decomposed_when_enabled(self):
        # The flag relaxes only the batch dim. M/K/N that are not known to be
        # small must keep the extern bmm rather than become a plain reduction.
        shape_env = ShapeEnv()
        size = shape_env.create_unbacked_symint()
        torch._check(size >= 0)
        with FakeTensorMode(shape_env=shape_env):
            mat1 = torch.empty(size, 4096, 65, device="cpu")
            mat2 = torch.empty(size, 65, 5, device="cpu")
        graph = torch.fx.Graph()
        node1 = graph.placeholder("mat1")
        node1.meta["val"] = mat1
        node2 = graph.placeholder("mat2")
        node2.meta["val"] = mat2
        self.assertFalse(self._decomposes(node1, node2, self._ENABLED))

    def test_batch_within_threshold_decomposed_either_way(self):
        nodes = self._bmm_nodes(1, 1)
        self.assertTrue(self._decomposes(*nodes, self._DISABLED))
        self.assertTrue(self._decomposes(*nodes, self._ENABLED))

    @torch._inductor.config.patch(
        post_grad_fusion_options={
            "decompose_mm_pass": {"bmm_skip_dynamic_shape_dim_check": True},
        }
    )
    def test_decomposed_end_to_end_when_enabled(self):
        counters.clear()
        mat1 = torch.randn(64, 20, 65)
        mat2 = torch.randn(64, 65, 5)
        module = MyModule2()
        traced = torch.compile(module)
        torch.testing.assert_close(
            module(mat1, mat2), traced(mat1, mat2), atol=1e-3, rtol=1e-3
        )
        self.assertEqual(counters["inductor"]["decompose_bmm"], 1)
        counters.clear()


class TestDecomposeAddmmScalars(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    # Dispatch drops kwargs equal to the int default, so explicit defaults are floats
    # to keep them in the graph the pattern sees.
    @parametrize(
        "kwargs,should_decompose",
        [
            subtest(({}, True), name="no_kwargs"),
            subtest(({"beta": 1.0, "alpha": 1.0}, True), name="explicit_defaults"),
            subtest(({"alpha": 1.0}, True), name="alpha_default"),
            subtest(({"beta": 0}, False), name="beta_0"),
            subtest(({"alpha": 2.0}, False), name="alpha_2"),
            subtest(({"beta": 0.5, "alpha": 3.0}, False), name="beta_0_5_alpha_3"),
        ],
    )
    @torch._inductor.config.patch(
        post_grad_fusion_options={"decompose_mm_pass": {}},
    )
    def test_decompose_addmm_scalars(self, device, kwargs, should_decompose):
        # The pass takes a single-row mat1 on CPU and a tall one on GPU. k, n > 16 keep
        # Inductor's CPU addmm decomposition, which bumps the same counter, out of the way.
        m, k, n = (1 if torch.device(device).type == "cpu" else 10240), 24, 24
        beta = kwargs.get("beta", 1)
        bias = torch.full((n,), float("nan") if beta == 0 else 10.0, device=device)
        mat1 = torch.randn(m, k, device=device)
        mat2 = torch.randn(k, n, device=device)

        def fn(x, a, b):
            return torch.addmm(x, a, b, **kwargs)

        args = (bias, mat1, mat2)
        counters.clear()
        self.assertEqual(torch.compile(fn)(*args), fn(*args), rtol=1e-3, atol=1e-3)
        self.assertEqual(
            counters["inductor"]["decompose_addmm"],
            int(should_decompose),
        )


class _FakeTensorMeta:
    """Duck-typed stand-in for node.meta["val"].

    should_decompose_mm/bmm only read shape, device and dtype off the value,
    so no real tensor (or matching hardware) is needed.
    """

    def __init__(self, device_type, shape, dtype=torch.float32) -> None:
        self.device = torch.device(device_type)
        self.shape = torch.Size(shape)
        self.dtype = dtype


class TestDecomposeMmDeviceGate(TestCase):
    """The GPU gate of should_decompose_mm/bmm is opt-in per device type.

    A device type takes the mm/bmm decomposition path only when its
    DeviceInterface overrides supports_decompose_mm(device) to True: cuda and
    xpu do, mps/mtia and unregistered device types do not. Every case here
    uses shapes past all thresholds, so the device gate is the only decision.
    """

    hw_classification = HardwareClassification.GENERIC

    def _nodes(self, device_type, shapes):
        graph = torch.fx.Graph()
        nodes = []
        for i, shape in enumerate(shapes):
            node = graph.placeholder(f"mat{i + 1}")
            node.meta["val"] = _FakeTensorMeta(device_type, shape)
            nodes.append(node)
        return nodes

    def _should_decompose_mm(self, device_type, m=20480, k=5, n=2):
        node1, node2 = self._nodes(device_type, [(m, k), (k, n)])
        with torch._inductor.config.patch(
            post_grad_fusion_options={"decompose_mm_pass": {}}
        ):
            return should_decompose_mm(node1, node2)

    def _should_decompose_bmm(self, device_type, b=10240, m=2, k=2, n=2):
        node1, node2 = self._nodes(device_type, [(b, m, k), (b, k, n)])
        with torch._inductor.config.patch(
            post_grad_fusion_options={"decompose_mm_pass": {}}
        ):
            return should_decompose_bmm(node1, node2)

    def test_opted_in_devices_decompose(self):
        for device_type in ("cuda", "xpu"):
            self.assertTrue(self._should_decompose_mm(device_type))
            self.assertTrue(self._should_decompose_bmm(device_type))

    def test_not_opted_in_devices_rejected(self):
        # mps/mtia are GPU-class (is_gpu() is True) but have not opted in, so
        # they must not take the CUDA-tuned thresholds.
        for device_type in ("mps", "mtia"):
            self.assertFalse(self._should_decompose_mm(device_type))
            self.assertFalse(self._should_decompose_bmm(device_type))

    def test_unregistered_device_rejected(self):
        # "meta" has no registered DeviceInterface, matching the unregistered
        # device usage in test_allow_tf32.py.
        self.assertFalse(self._should_decompose_mm("meta"))
        self.assertFalse(self._should_decompose_bmm("meta"))

    def test_out_of_tree_backend_can_opt_in(self):
        # An out-of-tree backend opts in by overriding the hook on its own
        # DeviceInterface, registered under its PrivateUse1 device type. Key
        # off the runtime backend name, which backends like torch_npu can
        # rename from the "privateuseone" default.
        class FakeVendorInterface(DeviceInterface):
            @staticmethod
            def supports_decompose_mm(device: torch.types.Device = None) -> bool:
                return True

        key = torch._C._get_privateuse1_backend_name()
        self.assertFalse(self._should_decompose_mm(key))
        with mock.patch.dict(
            device_interface_mod.device_interfaces,
            {key: FakeVendorInterface},
        ):
            self.assertTrue(self._should_decompose_mm(key))
        self.assertFalse(self._should_decompose_mm(key))

    def test_mismatched_devices_rejected(self):
        graph = torch.fx.Graph()
        node1 = graph.placeholder("mat1")
        node1.meta["val"] = _FakeTensorMeta("cuda", (20480, 5))
        node2 = graph.placeholder("mat2")
        node2.meta["val"] = _FakeTensorMeta("cpu", (5, 2))
        with torch._inductor.config.patch(
            post_grad_fusion_options={"decompose_mm_pass": {}}
        ):
            self.assertFalse(should_decompose_mm(node1, node2))

    def _unbacked_mm_nodes(self):
        shape_env = ShapeEnv()
        size = shape_env.create_unbacked_symint()
        torch._check(size >= 0)
        graph = torch.fx.Graph()
        node1 = graph.placeholder("mat1")
        node1.meta["val"] = _FakeTensorMeta("cuda", (size, 5))
        node2 = graph.placeholder("mat2")
        node2.meta["val"] = _FakeTensorMeta("cuda", (5, 2))
        return node1, node2

    def test_dynamic_shape_unprovable_dim_rejected_without_skip(self):
        # case 1 of should_decompose_mm consults statically_known_true only,
        # which returns False for an unbacked dim without raising, so the mm
        # is simply not decomposed.
        node1, node2 = self._unbacked_mm_nodes()
        with torch._inductor.config.patch(
            post_grad_fusion_options={"decompose_mm_pass": {}}
        ):
            self.assertFalse(should_decompose_mm(node1, node2))

    def test_dynamic_shape_unprovable_dim_admitted_with_skip(self):
        # case 2 admits dims the shape env cannot disprove.
        node1, node2 = self._unbacked_mm_nodes()
        with torch._inductor.config.patch(
            post_grad_fusion_options={
                "decompose_mm_pass": {"skip_dynamic_shape_dim_check": True}
            }
        ):
            self.assertTrue(should_decompose_mm(node1, node2))


instantiate_device_type_tests(
    TestDecomposeAddmmScalars,
    globals(),
    allow_xpu=True,
)

instantiate_device_type_tests(
    TestDecomposeMemMMAccelerator,
    globals(),
    except_for="cpu",
    allow_xpu=True,
)


if __name__ == "__main__":
    run_tests()
