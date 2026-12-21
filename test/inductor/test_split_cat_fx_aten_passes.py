# Owner(s): ["module: inductor"]

import operator

import torch
import torch._inductor
from torch._dynamo.utils import counters
from torch._inductor import config
from torch._inductor.fx_passes.split_cat import simplify_uniform_split_cat_pass
from torch._inductor.test_case import run_tests, TestCase
from torch.testing._internal.common_device_type import (
    instantiate_device_type_tests,
    skipIf,
)
from torch.testing._internal.common_utils import HardwareClassification, parametrize
from torch.testing._internal.triton_utils import requires_gpu_and_triton
from torch.utils._triton import has_triton


try:
    # importing this will register fbgemm lowerings for inductor
    import deeplearning.fbgemm.fbgemm_gpu.fb.inductor_lowerings  # noqa: F401

    has_fbgemm = True
except Exception:
    has_fbgemm = False


class _TestSplitCat(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor):
        cat = torch.ops.aten.cat.default([x, y], 1)
        split = torch.ops.aten.split.Tensor(cat, 32, 1)
        getitem = split[0]
        getitem_1 = split[1]
        getitem_2 = split[2]
        getitem_3 = split[3]
        getitem_4 = split[4]
        getitem_5 = split[5]
        getitem_6 = split[6]
        getitem_7 = split[7]
        cat_1 = torch.ops.aten.cat.default(
            [
                getitem,
                getitem_1,
                getitem_2,
                getitem_3,
                getitem_4,
                getitem_5,
                getitem_6,
                getitem_7,
            ],
            1,
        )
        cat_2 = torch.ops.aten.cat.default([getitem, z], 1)
        return torch.ops.aten.cat.default([cat_1, cat_2], 1)


class _TestSplitCatSingular(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor):
        cat = torch.ops.aten.cat.default([x, y], 1)
        split = torch.ops.aten.split.Tensor(cat, 32, 1)
        getitem = split[0]
        cat_1 = torch.ops.aten.cat.default(
            [getitem],
            1,
        )
        cat_2 = torch.ops.aten.cat.default([getitem, z], 1)
        return torch.ops.aten.cat.default([cat_1, cat_2], 1)


class _TestSplitCatPartial(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(
        self, x1: torch.Tensor, x2: torch.Tensor, y: torch.Tensor, z: torch.Tensor
    ):
        split_with_sizes_1 = torch.ops.aten.split_with_sizes.default(
            x1,
            [
                96,
                96,
                96,
                96,
                96,
                96,
                96,
                96,
                96,
                96,
                96,
                96,
                96,
                96,
                96,
                96,
                96,
                96,
                96,
                96,
                96,
            ],
            1,
        )
        split_with_sizes_2 = torch.ops.aten.split_with_sizes.default(
            x2, [96, 96, 96, 96], 1
        )
        getitem_71 = split_with_sizes_1[0]
        getitem_72 = split_with_sizes_1[1]
        getitem_73 = split_with_sizes_1[2]
        getitem_74 = split_with_sizes_1[3]
        getitem_75 = split_with_sizes_1[4]
        getitem_76 = split_with_sizes_1[5]
        getitem_77 = split_with_sizes_1[10]
        getitem_78 = split_with_sizes_1[11]
        getitem_79 = split_with_sizes_1[12]
        getitem_80 = split_with_sizes_1[13]
        getitem_81 = split_with_sizes_1[14]
        getitem_82 = split_with_sizes_1[15]
        getitem_83 = split_with_sizes_1[16]
        getitem_84 = split_with_sizes_1[17]
        getitem_85 = split_with_sizes_2[0]
        getitem_86 = split_with_sizes_2[1]
        getitem_87 = split_with_sizes_2[2]
        getitem_88 = split_with_sizes_2[3]

        cat = torch.ops.aten.cat.default(
            [
                z,
                getitem_71,
                getitem_72,
                getitem_73,
                getitem_74,
                getitem_75,
                getitem_76,
                getitem_82,
                getitem_83,
                getitem_84,
                y,
                getitem_77,
                getitem_78,
                getitem_79,
                getitem_80,
                getitem_81,
                y,
                getitem_85,
                getitem_86,
                getitem_87,
                getitem_88,
                z,
            ],
            1,
        )
        return cat


class _TestMoveViewAferCat(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor):
        split_with_sizes_1 = torch.ops.aten.split_with_sizes.default(
            x, [1, 1, 1, 1, 1, 1, 1]
        )
        getitem_71 = split_with_sizes_1[0]
        getitem_72 = split_with_sizes_1[1]
        getitem_73 = split_with_sizes_1[2]
        getitem_74 = split_with_sizes_1[3]
        getitem_75 = split_with_sizes_1[4]
        getitem_76 = split_with_sizes_1[5]
        getitem_77 = split_with_sizes_1[6]
        view_1 = torch.ops.aten.view.default(getitem_71, [8, 96])
        view_2 = torch.ops.aten.view.default(getitem_72, [8, 96])
        view_3 = torch.ops.aten.view.default(getitem_73, [8, 96])
        view_4 = torch.ops.aten.view.default(getitem_74, [8, 96])
        view_5 = torch.ops.aten.view.default(getitem_75, [8, 96])
        view_6 = torch.ops.aten.view.default(getitem_76, [8, 96])
        view_7 = torch.ops.aten.view.default(getitem_77, [8, 96])
        clone = torch.ops.aten.clone.default(view_1)

        cat = torch.ops.aten.cat.default(
            [
                view_1,
                view_2,
                view_3,
                view_4,
                view_5,
                view_6,
                view_7,
            ],
            1,
        )
        cat_1 = torch.ops.aten.cat.default([clone, cat], 1)
        return torch.cat([clone, cat_1], 1)


class _TestSelectCat(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor):
        select = torch.ops.aten.select.int(x, 1, 0)
        select_1 = torch.ops.aten.select.int(x, 1, 1)
        select_2 = torch.ops.aten.select.int(x, 1, 2)
        select_3 = torch.ops.aten.select.int(x, 1, 3)
        select_4 = torch.ops.aten.select.int(x, 1, 4)
        select_5 = torch.ops.aten.select.int(x, 1, 5)
        cat = torch.ops.aten.cat.default(
            [select, select_1, select_2, select_3, select_4, select_5], 1
        )
        cat1 = torch.ops.aten.cat.default(
            [select, select_1, select_2, select_3, select_4], 1
        )
        cat2 = torch.ops.aten.cat.default([select, select_2, select_4], 1)
        select_6 = torch.ops.aten.select.int(y, 1, 0)
        select_7 = torch.ops.aten.select.int(y, 1, 1)
        select_8 = torch.ops.aten.select.int(y, 1, 2)
        select_9 = torch.ops.aten.select.int(y, 1, 3)
        select_10 = torch.ops.aten.select.int(y, 1, 4)
        cat3 = torch.ops.aten.cat.default(
            [select_6, select_7, select_8, select_9, select_10], 1
        )
        return cat, cat1, cat2, cat3


class TestSplitCatAten(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    def compare_dict_tensors(self, ref_dict, res_dict, rtol=1e-3, atol=1e-3):
        if len(set(ref_dict.keys())) != len(set(res_dict.keys())):
            return False
        for key1 in ref_dict:
            key2 = "_orig_mod." + key1
            if key2 not in res_dict:
                raise AssertionError(f"{key1} does not exist in traced module")
            if not torch.allclose(ref_dict[key1], res_dict[key2], rtol=rtol, atol=atol):
                return False
        return True

    def compare_pred(self, module, traced, input, rtol=1e-3, atol=1e-3):
        ref = module(*input)
        res = traced(*input)
        self.assertEqual(ref, res, rtol=rtol, atol=atol)

    def compare_parameters(self, module, traced, rtol=1e-3, atol=1e-3):
        ref_params = dict(module.named_parameters())
        res_params = dict(traced.named_parameters())
        self.assertTrue(self.compare_dict_tensors(ref_params, res_params, rtol, atol))

    def compare_gradients(self, module, traced, rtol=1e-3, atol=1e-3):
        ref_grad = {key: param.grad for key, param in module.named_parameters()}
        res_grad = {key: param.grad for key, param in traced.named_parameters()}
        self.assertTrue(self.compare_dict_tensors(ref_grad, res_grad, rtol, atol))

    @skipIf(not has_triton(), "requires triton")
    @torch._inductor.config.patch(
        pre_grad_fusion_options={},
        post_grad_fusion_options={
            "normalization_aten_pass": {},
            "split_cat_aten_pass": {"threshold_to_cat": 5},
        },
    )
    def test_split_cat_post_grad(self, device):
        counters.clear()
        inputs = [
            torch.randn(1024, 128, device=device),
            torch.randn(1024, 128, device=device),
            torch.randn(1024, 32, device=device),
        ]
        module = _TestSplitCat()
        traced = torch.compile(module)
        ref = module(*inputs)
        res = traced(*inputs)
        self.compare_pred(module, traced, inputs)
        self.assertEqual(counters["inductor"]["normalization_aten_pass"], 5)
        self.assertEqual(counters["inductor"]["split_cat_aten_pass"], 1)
        self.assertEqual(ref, res, rtol=1e-8, atol=1e-8)
        self.compare_parameters(module, traced, rtol=1e-8, atol=1e-8)
        counters.clear()

        inputs = [
            torch.randn(1024, 96 * 21, device=device),
            torch.randn(1024, 96 * 4, device=device),
            torch.randn(1024, 96, device=device),
            torch.randn(1024, 96, device=device),
        ]
        module = _TestSplitCatPartial()
        traced = torch.compile(module)
        ref = module(*inputs)
        res = traced(*inputs)
        self.compare_pred(module, traced, inputs)
        self.assertEqual(counters["inductor"]["normalization_aten_pass"], 3)
        self.assertEqual(counters["inductor"]["split_cat_aten_pass"], 1)
        self.assertEqual(ref, res, rtol=1e-8, atol=1e-8)
        self.compare_parameters(module, traced, rtol=1e-8, atol=1e-8)
        counters.clear()

    @skipIf(not has_triton(), "requires triton")
    @torch._inductor.config.patch(
        pre_grad_fusion_options={},
        post_grad_fusion_options={
            "normalization_aten_pass": {},
            "split_cat_aten_pass": {"threshold_to_cat": 5},
        },
    )
    def test_split_cat_post_grad_singular(self, device):
        counters.clear()
        inputs = [
            torch.randn(1024, 128, device=device),
            torch.randn(1024, 128, device=device),
            torch.randn(1024, 32, device=device),
        ]
        module = _TestSplitCatSingular()
        traced = torch.compile(module)
        ref = module(*inputs)
        res = traced(*inputs)
        self.compare_pred(module, traced, inputs)
        self.assertEqual(counters["inductor"]["normalization_aten_pass"], 4)
        self.assertEqual(counters["inductor"]["split_cat_aten_pass"], 0)
        self.assertEqual(ref, res, rtol=1e-8, atol=1e-8)
        self.compare_parameters(module, traced, rtol=1e-8, atol=1e-8)
        counters.clear()

    @skipIf(not has_triton(), "requires triton")
    @torch._inductor.config.patch(
        pre_grad_fusion_options={},
        post_grad_fusion_options={
            "normalization_aten_pass": {},
            "select_cat_aten_pass": {},
        },
    )
    def test_select_cat_post_grad(self, device):
        counters.clear()
        inputs = [
            torch.randn(1024, 6, 128, device=device),
            torch.randn(1024, 6, 128, device=device),
        ]
        module = _TestSelectCat()
        traced = torch.compile(module)
        ref = module(*inputs)
        res = traced(*inputs)
        self.compare_pred(module, traced, inputs)
        self.assertEqual(counters["inductor"]["normalization_aten_pass"], 4)
        self.assertEqual(counters["inductor"]["select_cat_aten_pass"], 1)
        self.assertEqual(ref, res, rtol=1e-8, atol=1e-8)
        self.compare_parameters(module, traced, rtol=1e-8, atol=1e-8)
        counters.clear()

    @skipIf(not has_triton(), "requires triton")
    @torch._inductor.config.patch(
        pre_grad_fusion_options={},
        post_grad_fusion_options={
            "normalization_aten_pass": {},
            "move_view_after_cat_aten_pass": {},
        },
    )
    def test_move_view_after_cat_aten(self, device):
        counters.clear()
        inputs = [
            torch.randn(7, 8, 96, device=device),
        ]
        module = _TestMoveViewAferCat()
        traced = torch.compile(module)
        ref = module(*inputs)
        res = traced(*inputs)
        self.compare_pred(module, traced, inputs)
        self.assertEqual(counters["inductor"]["normalization_aten_pass"], 4)
        self.assertEqual(counters["inductor"]["move_view_after_cat_aten_pass"], 1)
        self.assertEqual(ref, res, rtol=1e-8, atol=1e-8)
        self.compare_parameters(module, traced, rtol=1e-8, atol=1e-8)
        counters.clear()


class TestSplitCatAtenNormalizationPasses(TestCase):
    hw_classification = HardwareClassification.GENERIC

    @torch._inductor.config.patch(
        pre_grad_fusion_options={},
        post_grad_fusion_options={
            "normalization_aten_pass": {},
        },
    )
    def test_split_aten_normalization(self):
        def arg_only_size_same(x):
            return torch.ops.aten.split.Tensor(x, 300, 1)

        def arg_only_size_different(x):
            return torch.ops.aten.split.Tensor(x, 320, 1)

        args = [
            torch.randn(4096, 300),
        ]
        for fn, expected_split_norm_count in [
            (arg_only_size_same, 1),
            (arg_only_size_different, 1),
        ]:
            expected = fn(*args)
            actual = torch.compile(fn)(*args)

            torch.testing.assert_close(actual, expected)
            self.assertEqual(
                counters["inductor"]["normalization_aten_pass"],
                expected_split_norm_count,
                msg=lambda msg: f"{msg}\nfor {fn}",
            )
            counters.clear()

    @torch._inductor.config.patch(
        pre_grad_fusion_options={},
        post_grad_fusion_options={
            "normalization_aten_pass": {},
            "select_cat_aten_pass": {},
        },
    )
    def test_select_cat_post_grad_not_merged(self):
        def mixed_inputs(x, y):
            return torch.cat([x.select(1, 0), x.select(1, 1) * 2.0], dim=1)

        def other_input(x, y):
            cat = torch.cat([x.select(1, 0), y.select(1, 1)], dim=1)
            return cat, x.select(1, 1)

        def negative_index(x, y):
            return torch.cat([x.select(1, -1), x.select(1, 0)], dim=1)

        def non_contiguous(x, y):
            x = x.transpose(0, 2)
            return torch.cat([x.select(1, 0), x.select(1, 1)], dim=1)

        inputs = [torch.randn(4, 2, 4), torch.randn(4, 2, 4)]
        for fn in (mixed_inputs, other_input, negative_index, non_contiguous):
            with self.subTest(fn=fn.__name__):
                counters.clear()
                torch._dynamo.reset()
                self.assertEqual(torch.compile(fn)(*inputs), fn(*inputs))
                self.assertEqual(counters["inductor"]["select_cat_aten_pass"], 0)

    @torch._inductor.config.patch(
        pre_grad_fusion_options={},
        post_grad_fusion_options={
            "normalization_aten_pass": {},
            "select_cat_aten_pass": {},
        },
    )
    def test_select_cat_post_grad_merged_negative_dim_and_index(self):
        def fn(x):
            return torch.cat([x.select(-2, i) for i in range(-4, 0)], dim=-1)

        counters.clear()
        x = torch.randn(3, 4, 5)
        self.assertEqual(torch.compile(fn)(x), fn(x))
        self.assertEqual(counters["inductor"]["select_cat_aten_pass"], 1)

    @torch._inductor.config.patch(
        pre_grad_fusion_options={},
        post_grad_fusion_options={
            "normalization_aten_pass": {},
            "select_cat_aten_pass": {},
        },
    )
    def test_select_cat_post_grad_does_not_alias(self):
        # the merged cat is a new tensor, not a view of its input
        def input_mutated(x):
            cat = torch.cat([x.select(1, i) for i in range(4)], dim=1)
            x.add_(100)
            return cat

        def output_returned(x):
            return torch.cat([x.select(1, i) for i in range(4)], dim=1)

        for fn in (input_mutated, output_returned):
            with self.subTest(fn=fn.__name__):
                counters.clear()
                torch._dynamo.reset()
                x = torch.randn(3, 4, 5)
                x_ref, x_res = x.clone(), x.clone()
                ref, res = fn(x_ref), torch.compile(fn)(x_res)
                self.assertEqual(res, ref)
                self.assertEqual(x_res, x_ref)
                self.assertEqual(counters["inductor"]["select_cat_aten_pass"], 1)
                res.add_(1)
                self.assertEqual(x_res, x_ref)


instantiate_device_type_tests(
    TestSplitCatAten, globals(), except_for="cpu", allow_xpu=True
)


class _SimplifyUniformSplitCatTestCase(TestCase):
    def _assert_rewrites(
        self,
        fn,
        *args,
        expected_count: int,
        check_strides: bool = False,
        exact: bool = False,
        **compile_kwargs,
    ):
        torch._dynamo.reset()
        counters.clear()
        ref = fn(*args)
        out = torch.compile(fn, fullgraph=True, **compile_kwargs)(*args)
        if exact:
            self.assertEqual(out, ref, atol=0, rtol=0)
        else:
            self.assertEqual(out, ref)
        if check_strides:
            self.assertEqual(out.stride(), ref.stride())
        self.assertEqual(
            counters["inductor"]["simplify_uniform_split_cat"], expected_count
        )
        return out


class TestSimplifyUniformSplitCatCpu(_SimplifyUniformSplitCatTestCase):
    hw_classification = HardwareClassification.CPU

    def test_simplify_uniform_split_cat_cpu_same_dim_only(self):
        x = torch.randn(2, 96, 32, dtype=torch.bfloat16)

        def same_dim(tensor):
            return torch.cat(tensor.split(8, dim=1)[1:5], dim=1)

        def cross_dim(tensor):
            return torch.cat(tensor.split(8, dim=1), dim=0)

        # On CPU only the same-dim slice + clone rewrite runs.
        self._assert_rewrites(same_dim, x, expected_count=1, exact=True)
        self._assert_rewrites(cross_dim, x, expected_count=0, exact=True)


class TestSimplifyUniformSplitCat(_SimplifyUniformSplitCatTestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @requires_gpu_and_triton
    def test_simplify_uniform_split_cat_kill_switch_and_threshold(self, device):
        x = torch.randn(2, 96, 32, dtype=torch.bfloat16, device=device)

        def cross_dim_8(tensor):
            return torch.cat(tensor.split(12, dim=1), dim=0)

        def cross_dim_9(tensor):
            return torch.cat(tensor.split(8, dim=1)[:9], dim=0)

        def same_dim_2(tensor):
            return torch.cat(tensor.split(8, dim=1)[:2], dim=1)

        # Cross-dim skips k <= max_pointwise_cat_inputs (8) and fires for k > 8.
        self._assert_rewrites(cross_dim_8, x, expected_count=0, exact=True)
        self._assert_rewrites(cross_dim_9, x, expected_count=1, exact=True)

        # Same-dim fires for all k >= 2.
        self._assert_rewrites(same_dim_2, x, expected_count=1, exact=True)

        # Kill switch disables both same-dim and cross-dim rewrites.
        with config.patch(simplify_uniform_split_cat=False):
            self._assert_rewrites(cross_dim_9, x, expected_count=0, exact=True)
            self._assert_rewrites(same_dim_2, x, expected_count=0, exact=True)

    @requires_gpu_and_triton
    @parametrize(
        "case",
        [
            "cross_dim",
            "cross_dim_pointwise",
            "partial_range",
            "same_dim",
            "split_with_sizes_equal",
            "explicit_slices",
        ],
    )
    def test_simplify_uniform_split_cat_gpu_basic(self, device, case):
        x = torch.randn(2, 96, 32, dtype=torch.bfloat16, device=device)
        fns = {
            "cross_dim": lambda tensor: torch.cat(tensor.split(8, dim=1), dim=0),
            "cross_dim_pointwise": lambda tensor: torch.cat(
                (tensor * 2.0 + 1.0).split(8, dim=1), dim=0
            ),
            "partial_range": lambda tensor: torch.cat(
                tensor.split(8, dim=1)[1:11], dim=0
            ),
            "same_dim": lambda tensor: torch.cat(tensor.split(8, dim=1)[1:5], dim=1),
            "split_with_sizes_equal": lambda tensor: torch.cat(
                torch.ops.aten.split_with_sizes.default(tensor, [8] * 12, 1), dim=-1
            ),
            "explicit_slices": lambda tensor: torch.cat(
                [tensor[:, i : i + 8, :] for i in range(0, 96, 8)], dim=0
            ),
        }
        self._assert_rewrites(
            fns[case], x, expected_count=1, check_strides=True, exact=True
        )

    @requires_gpu_and_triton
    def test_simplify_uniform_split_cat_gpu_chains_backward_and_aliasing(self, device):
        x = torch.randn(2, 96, 32, dtype=torch.bfloat16, device=device)

        def cross_dim(tensor):
            return torch.cat(tensor.split(8, dim=1), dim=0)

        # Chained split-cats must match twice.
        def chained(tensor):
            y = torch.cat(tensor.split(8, dim=1), dim=0)
            return torch.cat(y.split(2, dim=0), dim=1)

        self._assert_rewrites(chained, x, expected_count=2)

        # Backward (exercises decomposed aten.slice.Tensor chains too).
        xb = x.float().clone().requires_grad_(True)
        xr = x.float().clone().requires_grad_(True)
        torch._dynamo.mark_dynamic(xb, 0)
        torch._dynamo.reset()
        counters.clear()
        torch.compile(cross_dim, fullgraph=True)(xb).sum().backward()
        cross_dim(xr).sum().backward()
        self.assertEqual(xb.grad, xr.grad)
        self.assertGreaterEqual(counters["inductor"]["simplify_uniform_split_cat"], 1)

        # Negative split dim and 4D non-adjacent (split_dim=-1, cat_dim=0).
        x4d = torch.randn(2, 3, 4, 48, dtype=torch.bfloat16, device=device)

        def non_adj_neg(tensor):
            return torch.cat(tensor.split(4, dim=-1), dim=0)

        self._assert_rewrites(non_adj_neg, x4d, expected_count=1, exact=True)

        # Aliasing safety when cat_dim size is 1.
        x1 = torch.randn(1, 96, 16, device=device)
        x1_orig = x1.clone()
        out1 = self._assert_rewrites(cross_dim, x1, expected_count=1)
        out1.zero_()
        self.assertEqual(x1, x1_orig)

    @requires_gpu_and_triton
    def test_simplify_uniform_split_cat_gpu_strides(self, device):
        """Transposed, 4D channels_last (incl. size-1 C and H=W=1), and 5D
        channels_last_3d (D=H=W=1) must preserve exact aten.cat strides."""

        def fn_same_view(tensor):
            return torch.cat(tensor.split(8, dim=1), dim=1).view(torch.float32)

        def fn_cross1_view(tensor):
            return torch.cat(tensor.split(8, dim=1), dim=0).view(torch.float32)

        def fn_cl_view(tensor):
            return (
                torch.cat(tensor.split(4, dim=1), dim=0)
                .permute(0, 2, 3, 1)
                .view(torch.float32)
            )

        def fn_cl_c1_view(tensor):
            return (
                torch.cat(tensor.split(1, dim=1), dim=0)
                .permute(0, 2, 3, 1)
                .view(torch.int16)
            )

        def fn_cl3d_view(tensor):
            return (
                torch.cat(tensor.split(4, dim=1), dim=0)
                .permute(0, 2, 3, 4, 1)
                .view(torch.float32)
            )

        stride_cases = [
            (
                fn_same_view,
                torch.randn(32, 64, 2, dtype=torch.bfloat16, device=device).permute(
                    2, 1, 0
                ),
            ),
            (
                fn_cross1_view,
                torch.randn(32, 96, 1, dtype=torch.bfloat16, device=device).permute(
                    2, 1, 0
                ),
            ),
            (
                fn_cl_view,
                torch.randn(2, 40, 4, 4, dtype=torch.bfloat16, device=device).to(
                    memory_format=torch.channels_last
                ),
            ),
            (
                fn_cl_view,
                torch.randn(2, 40, 1, 1, dtype=torch.bfloat16, device=device).to(
                    memory_format=torch.channels_last
                ),
            ),
            (
                fn_cl_c1_view,
                torch.randn(2, 10, 6, 4, device=device).to(
                    memory_format=torch.channels_last
                ),
            ),
            (
                fn_cl3d_view,
                torch.randn(2, 40, 1, 1, 1, dtype=torch.bfloat16, device=device).to(
                    memory_format=torch.channels_last_3d
                ),
            ),
        ]
        for stride_fn, stride_in in stride_cases:
            self._assert_rewrites(stride_fn, stride_in, expected_count=1)

    @requires_gpu_and_triton
    def test_simplify_uniform_split_cat_gpu_dynamic_and_unbacked(self, device):
        def cross_dim(tensor):
            return torch.cat(tensor.split(8, dim=1), dim=0)

        def cross_dim_cl(tensor):
            return torch.cat(tensor.split(4, dim=1), dim=0)

        # One and two dynamic dims.
        xd = torch.randn(4, 96, 32, dtype=torch.bfloat16, device=device)
        torch._dynamo.mark_dynamic(xd, 0)
        self._assert_rewrites(cross_dim, xd, expected_count=1)

        xd2 = torch.randn(4, 96, 32, dtype=torch.bfloat16, device=device)
        torch._dynamo.mark_dynamic(xd2, 0)
        torch._dynamo.mark_dynamic(xd2, 2)
        self._assert_rewrites(cross_dim, xd2, expected_count=1)

        # dynamic=True on 3D contiguous and 4D channels_last.
        for fn, shapes, memory_format in (
            (cross_dim, ((4, 96, 32), (6, 96, 20)), torch.contiguous_format),
            (cross_dim_cl, ((2, 40, 4, 4), (3, 40, 5, 6)), torch.channels_last),
        ):
            torch._dynamo.reset()
            counters.clear()
            compiled = torch.compile(fn, dynamic=True, fullgraph=True)
            for shape in shapes:
                xs = torch.randn(*shape, dtype=torch.bfloat16, device=device)
                xs = xs.to(memory_format=memory_format)
                out, ref = compiled(xs), fn(xs)
                self.assertEqual(out, ref, atol=0, rtol=0)
                self.assertEqual(out.stride(), ref.stride())
            self.assertGreaterEqual(
                counters["inductor"]["simplify_uniform_split_cat"], 1
            )

        # Unbacked outer dim from a data-dependent row selection.
        def select_rows_then_cross_dim(tensor, mask):
            rows = tensor.index_select(0, mask.nonzero().squeeze(1))
            return torch.cat(rows.split(8, dim=1), dim=0)

        xu = torch.randn(6, 96, 32, device=device)
        mask = torch.tensor([1, 0, 1, 1, 0, 1], dtype=torch.bool, device=device)
        with torch._dynamo.config.patch(capture_dynamic_output_shape_ops=True):
            self._assert_rewrites(
                select_rows_then_cross_dim, xu, mask, expected_count=1, exact=True
            )

        # Concrete zero-size dim.
        x0 = torch.randn(0, 96, 32, dtype=torch.bfloat16, device=device)
        self._assert_rewrites(cross_dim, x0, expected_count=1)

    @requires_gpu_and_triton
    @parametrize("case", ["shuffled", "with_gap", "unequal_sizes", "strided_slice"])
    def test_simplify_uniform_split_cat_gpu_negative_controls(self, device, case):
        x = torch.randn(2, 96, 32, dtype=torch.bfloat16, device=device)

        def shuffled(tensor):
            chunks = tensor.split(8, dim=1)
            return torch.cat([chunks[1], chunks[0], *chunks[2:]], dim=0)

        def with_gap(tensor):
            chunks = tensor.split(8, dim=1)
            return torch.cat([chunks[0], *chunks[2:]], dim=0)

        def unequal_sizes(tensor):
            chunks = torch.ops.aten.split_with_sizes.default(tensor, [8, 16, 72], 1)
            return torch.cat([chunks[0], chunks[1]], dim=1)

        def strided_slice(tensor):
            return torch.cat(
                [tensor[:, i : i + 8 : 2, :] for i in range(0, 96, 8)], dim=0
            )

        fns = {
            "shuffled": shuffled,
            "with_gap": with_gap,
            "unequal_sizes": unequal_sizes,
            "strided_slice": strided_slice,
        }
        self._assert_rewrites(fns[case], x, expected_count=0)

    @requires_gpu_and_triton
    def test_simplify_uniform_split_cat_direct_fx(self, device):
        # Reject kwarg step=2 and step=True (True == 1 in Python).
        for bad_step in (2, True):
            graph = torch.fx.Graph()
            px = graph.placeholder("x")
            px.meta["val"] = torch.empty(2, 32, 16, device=device)
            s0 = graph.call_function(
                torch.ops.aten.slice.Tensor, (px, 1, 0, 16), {"step": bad_step}
            )
            s0.meta["val"] = torch.empty(2, 8, 16, device=device)
            s1 = graph.call_function(
                torch.ops.aten.slice.Tensor, (px, 1, 16, 32), {"step": bad_step}
            )
            s1.meta["val"] = torch.empty(2, 8, 16, device=device)
            cat_node = graph.call_function(torch.ops.aten.cat.default, ([s0, s1], 1))
            cat_node.meta["val"] = torch.empty(2, 16, 16, device=device)
            graph.output(cat_node)
            counters.clear()
            simplify_uniform_split_cat_pass(graph)
            self.assertEqual(counters["inductor"]["simplify_uniform_split_cat"], 0)

        # Kwarg-form aten.split.Tensor (must not raise IndexError).
        graph_kw = torch.fx.Graph()
        px_kw = graph_kw.placeholder("x")
        px_kw.meta["val"] = torch.empty(2, 80, 8, device=device)
        split_kw = graph_kw.call_function(
            torch.ops.aten.split.Tensor, (px_kw,), {"split_size": 8, "dim": 1}
        )
        items = []
        for idx in range(10):
            item = graph_kw.call_function(operator.getitem, (split_kw, idx))
            item.meta["val"] = torch.empty(2, 8, 8, device=device)
            items.append(item)
        cat_kw = graph_kw.call_function(torch.ops.aten.cat.default, (items, 0))
        cat_kw.meta["val"] = torch.empty(20, 8, 8, device=device)
        graph_kw.output(cat_kw)
        counters.clear()
        simplify_uniform_split_cat_pass(graph_kw)
        self.assertEqual(counters["inductor"]["simplify_uniform_split_cat"], 1)

        # aten.slice.Tensor with dim omitted (defaults to 0).
        graph_nodim = torch.fx.Graph()
        px_nodim = graph_nodim.placeholder("x")
        px_nodim.meta["val"] = torch.empty(80, 8, device=device)
        slices = []
        for start in range(0, 80, 8):
            sl = graph_nodim.call_function(
                torch.ops.aten.slice.Tensor,
                (px_nodim,),
                {"start": start, "end": start + 8},
            )
            sl.meta["val"] = torch.empty(8, 8, device=device)
            slices.append(sl)
        cat_nodim = graph_nodim.call_function(torch.ops.aten.cat.default, (slices, 1))
        cat_nodim.meta["val"] = torch.empty(8, 80, device=device)
        graph_nodim.output(cat_nodim)
        counters.clear()
        simplify_uniform_split_cat_pass(graph_nodim)
        self.assertEqual(counters["inductor"]["simplify_uniform_split_cat"], 1)

    @requires_gpu_and_triton
    def test_simplify_uniform_split_cat_gpu_and_constructor_mover(self, device):
        # Regression guards for move_constructors_to_gpu + FakeTensorUpdater ordering.
        x = torch.randn(20, 8, 4, device=device)
        v = torch.randn(2, 80, 4, device=device)

        def index_put_with_cpu_arange(dst, src):
            out = dst + 1
            out[torch.arange(20)] = torch.cat(src.split(8, dim=1), dim=0)
            return out

        torch._dynamo.reset()
        counters.clear()
        ref = index_put_with_cpu_arange(x.clone(), v)
        out = torch.compile(index_put_with_cpu_arange, fullgraph=True)(x.clone(), v)
        self.assertEqual(out, ref)
        self.assertEqual(counters["inductor"]["simplify_uniform_split_cat"], 1)

        # CPU same-dim split-cat + CPU ones copied into GPU buffer.
        v_cpu = torch.randn(2, 64, 4)
        gpu_dst = torch.empty(2, 16, 4, device=device)

        def cpu_split_cat_plus_ones(src_cpu, dst_gpu):
            sliced = torch.cat(src_cpu.split(8, dim=1)[2:4], dim=1)
            added = sliced + torch.ones(2, 16, 4)
            return dst_gpu.copy_(added)

        torch._dynamo.reset()
        counters.clear()
        ref2 = cpu_split_cat_plus_ones(v_cpu, gpu_dst.clone())
        out2 = torch.compile(cpu_split_cat_plus_ones, fullgraph=True)(
            v_cpu, gpu_dst.clone()
        )
        self.assertEqual(out2, ref2)
        self.assertEqual(counters["inductor"]["simplify_uniform_split_cat"], 1)

    def test_simplify_uniform_split_cat_negative_getitem_indices(self, device):
        # Negative getitem indices on split / split_with_sizes must normalize
        # against the chunk count, not produce negative starts or read offsets[-1].
        import operator

        from torch.fx.experimental.proxy_tensor import make_fx

        cases = [
            ("split_tail", torch.ops.aten.split.Tensor, (2, 24, 4), 8, (-2, -1), 1),
            (
                "split_uneven_tail",
                torch.ops.aten.split.Tensor,
                (2, 20, 4),
                8,
                (-3, -2),
                1,
            ),
            (
                "split_with_sizes_tail",
                torch.ops.aten.split_with_sizes.default,
                (2, 20, 4),
                [4, 8, 8],
                (-2, -1),
                1,
            ),
            (
                "split_with_sizes_noncontig_neg",
                torch.ops.aten.split_with_sizes.default,
                (2, 24, 4),
                [8, 8, 8],
                (-1, -2),
                0,
            ),
        ]
        for name, split_op, shape, split_arg, indices, expected_matches in cases:
            with self.subTest(case=name):
                x = torch.randn(shape, device=device)
                gm = make_fx(lambda t: t)(x)
                g = gm.graph
                ph = next(n for n in g.nodes if n.op == "placeholder")
                out_node = next(n for n in g.nodes if n.op == "output")
                with g.inserting_before(out_node):
                    sp = g.call_function(split_op, (ph, split_arg, 1))
                    sp_val = split_op(ph.meta["val"], split_arg, 1)
                    sp.meta["val"] = sp_val
                    items = []
                    for idx in indices:
                        gi = g.call_function(operator.getitem, (sp, idx))
                        gi.meta["val"] = sp_val[idx]
                        items.append(gi)
                    cat = g.call_function(torch.ops.aten.cat.default, (items, 1))
                    cat.meta["val"] = torch.ops.aten.cat.default(
                        [sp_val[i] for i in indices], 1
                    )
                out_node.args = (cat,)
                gm.recompile()
                ref = gm(x)
                counters.clear()
                simplify_uniform_split_cat_pass(gm.graph)
                gm.recompile()
                got = gm(x)
                self.assertEqual(got, ref)
                self.assertEqual(
                    counters["inductor"]["simplify_uniform_split_cat"],
                    expected_matches,
                )


instantiate_device_type_tests(
    TestSimplifyUniformSplitCat, globals(), except_for="cpu", allow_xpu=True
)


if __name__ == "__main__":
    run_tests()
