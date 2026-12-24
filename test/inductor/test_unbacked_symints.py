# Owner(s): ["module: inductor"]
import functools
import unittest
from unittest import mock

import sympy

import torch
from torch._dynamo import config as dynamo_config
from torch._dynamo.exc import InternalTorchDynamoError, Unsupported
from torch._inductor import config as inductor_config, ir
from torch._inductor.codegen.wrapper import PythonWrapperCodegen
from torch._inductor.sizevars import SizeVarAllocator
from torch._inductor.test_case import TestCase as InductorTestCase
from torch._inductor.utils import IndentedBuffer
from torch._inductor.virtualized import V
from torch.testing import make_tensor
from torch.testing._internal.common_cuda import PLATFORM_SUPPORTS_FLASH_ATTENTION
from torch.testing._internal.common_device_type import (
    instantiate_device_type_tests,
    preserves_device_selection,
    skipCPUIf,
    skipCUDAIf,
    skipGPUIf,
)
from torch.testing._internal.common_utils import decorateIf, parametrize, skipIfXpu
from torch.testing._internal.inductor_utils import HAS_GPU
from torch.utils._ordered_set import OrderedSet
from torch.utils._sympy.functions import FloorDiv, ModularIndexing
from torch.utils._sympy.printers import PythonPrinter


class TestUnbackedSymints(InductorTestCase):
    setUp = preserves_device_selection(InductorTestCase.setUp)
    setUpClass = classmethod(
        preserves_device_selection(InductorTestCase.setUpClass.__func__)
    )

    @skipGPUIf(not HAS_GPU, "requires gpu and triton")
    @dynamo_config.patch({"capture_dynamic_output_shape_ops": True})
    def test_expand(self, device):
        def fn(x, y):
            nz = torch.nonzero(x)
            # unbacked symint in nz.size
            x_exp = nz.expand([-1, 128])
            # unbacked symint in target sizes
            y_exp = y.expand([-1, nz.size(0)])
            return x_exp, y_exp

        example_inputs = (
            torch.randn((32), device=device),
            torch.randn((32, 1), device=device),
        )

        actual = torch.compile(fn, fullgraph=True)(*example_inputs)
        expected = fn(*example_inputs)

        torch.testing.assert_close(actual, expected)

    @skipGPUIf(not HAS_GPU, "requires gpu and triton")
    @dynamo_config.patch({"capture_dynamic_output_shape_ops": True})
    def test_var_mean_empty_reduction(self, device):
        # The mean of zero elements is nan, whichever Welford codegen path runs.
        def fn(mask, y):
            x = torch.nonzero(mask).float().flatten() * y[:, None]
            return (
                *torch.var_mean(x, 1),
                *torch.std_mean(x, 1, correction=0, keepdim=True),
                *torch.var_mean(x),
            )

        y = torch.randn(4, device=device)
        compiled = torch.compile(fn, fullgraph=True)
        for numel in (0, 3):
            mask = torch.zeros(16, device=device, dtype=torch.bool)
            mask[:numel] = True
            torch.testing.assert_close(compiled(mask, y), fn(mask, y), equal_nan=True)

    @skipGPUIf(not HAS_GPU, "requires gpu and triton")
    @dynamo_config.patch({"capture_dynamic_output_shape_ops": True})
    def test_expand_ok_with_runtime_assert(self, device):
        def fn(x):
            nz = x.nonzero()
            torch._check(nz.size(0) == 128)
            return nz.expand([128, -1, 2])

        x = make_tensor(32, 4, device=device, dtype=torch.float32, exclude_zero=True)
        torch.compile(fn, fullgraph=True)(x)

    @skipGPUIf(not HAS_GPU, "requires gpu and triton")
    @dynamo_config.patch({"capture_dynamic_output_shape_ops": True})
    def test_broadcast_tensors(self, device):
        def fn(x):
            nz = x.nonzero()
            a = torch.zeros([nz.size(0), 512])
            b = torch.ones([nz.size(0), 1])
            return a * b

        x = torch.randn(32, 4, device=device)
        actual = torch.compile(fn, fullgraph=True)(x)
        expected = fn(x)
        torch.testing.assert_close(actual, expected)

    def test_linalg_cross_unbacked_last_dim(self, device):
        # Regression: linalg_cross's meta check was written as
        # `self.size(dim) == 3 and other.size(dim) == 3`. `and` has to decide
        # the truthiness of its left operand, so it called bool() on the first
        # SymBool - a guard - and an unbacked last dim raised Eq(u0, 3).
        def fn(x):
            nz = x.nonzero()
            a = torch.ones(4, nz.size(0), device=x.device)
            return torch.linalg.cross(a, a)

        x = torch.tensor([1, 0, 1, 1], device=device)
        actual = torch.compile(fn, fullgraph=True)(x)
        expected = fn(x)
        torch.testing.assert_close(actual, expected)

    def test_remove_no_ops_unbacked_shape_dde(self, device):
        # Regression: fake_tensors_eq in remove_no_ops used `shape1 != shape2`,
        # which raises GuardOnDataDependentSymNode when the tuples contain
        # two different unbacked SymInts (u0 vs u1).
        from torch._inductor.fx_passes.joint_graph import remove_no_ops
        from torch._subclasses.fake_tensor import FakeTensorMode
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        shape_env = ShapeEnv()
        with FakeTensorMode(shape_env=shape_env):
            u0 = shape_env.create_unbacked_symint()
            u1 = shape_env.create_unbacked_symint()
            ones_val = torch.empty((u0, 128), device=device)
            x_val = torch.empty((u1, 128), device=device)

        graph = torch.fx.Graph()
        ones_node = graph.placeholder("ones")
        x_node = graph.placeholder("x")
        ones_node.meta["val"] = ones_val
        x_node.meta["val"] = x_val
        mul = graph.call_function(torch.ops.aten.mul.Tensor, (ones_node, x_node))
        mul.meta["val"] = ones_val
        graph.output(mul)
        gm = torch.fx.GraphModule(torch.nn.Module(), graph)

        # Must not raise. Shapes are not provably equal, so mul must stay.
        remove_no_ops(gm, OrderedSet(), OrderedSet([ones_node]))
        self.assertEqual(
            sum(1 for n in gm.graph.nodes if n.target is torch.ops.aten.mul.Tensor),
            1,
        )

    @skipGPUIf(not HAS_GPU, "requires gpu and triton")
    @dynamo_config.patch({"capture_dynamic_output_shape_ops": True})
    def test_autotuning(self, device):
        def fn(x, y):
            nz = torch.nonzero(x)
            # unbacked symint in the GEMM input shape
            a = x.new_ones([nz.size(0), y.size(0)])
            return a @ y

        example_inputs = (
            torch.randn((64), device=device),
            torch.randn((32, 16), device=device),
        )

        with inductor_config.patch(
            {
                "max_autotune_gemm": True,
            }
        ):
            actual = torch.compile(fn, fullgraph=True)(*example_inputs)
            expected = fn(*example_inputs)

        torch.testing.assert_close(actual, expected)

    @skipGPUIf(not HAS_GPU, "requires gpu and triton")
    @dynamo_config.patch({"capture_scalar_outputs": True})
    def test_split_with_sizes(self, device):
        def fn(x, y):
            l = y.tolist()
            s = torch.split(x, l)
            d = l[0] + l[1] + l[2]
            return s[0].sum(), d

        example_inputs = (torch.randn((32), device=device), torch.tensor((7, 16, 9)))

        actual = torch.compile(fn, fullgraph=True)(*example_inputs)
        expected = fn(*example_inputs)

        torch.testing.assert_close(actual, expected)

    @skipGPUIf(not HAS_GPU, "requires gpu and triton")
    @dynamo_config.patch({"capture_dynamic_output_shape_ops": True})
    def test_view_of_slice(self, device):
        # Tests View.create(slice, size_with_unbacked_symint)
        def fn(x):
            nz = torch.nonzero(x)  # introduce unbacked symint
            squared = nz * nz  # avoid ReinterpretView when lowering Slice
            sliced = torch.ops.aten.slice.Tensor(squared, dim=1, start=-2, end=None)
            view = sliced.unsqueeze(dim=0)
            return view.squeeze(
                dim=0
            )  # make sure no unbacked symint in output's stride

        example_inputs = (torch.randn(1, 1, 1, 1, device=device),)
        actual = torch.compile(fn, fullgraph=True)(*example_inputs)
        expected = fn(*example_inputs)
        torch.testing.assert_close(actual, expected)

    @decorateIf(
        unittest.skip("Triton kernel requires GPU"),
        lambda params: params["device"] == "cpu",
    )
    @skipGPUIf(not HAS_GPU, "requires gpu and triton")
    @dynamo_config.patch({"capture_scalar_outputs": True})
    def test_triton_kernel_grid(self, device):
        if device == "cpu":
            raise unittest.SkipTest("Triton kernel requires GPU")

        from torch.testing._internal.triton_utils import add_kernel

        def fn(x):
            maxlen = max(x.item(), 512)
            a = torch.ones(maxlen, device=device)
            b = torch.ones(maxlen, device=device)
            out = torch.zeros_like(a)
            # unbacked symint in grid
            add_kernel[(1, 1, maxlen)](a, b, out, maxlen, 32)
            return out

        example_inputs = (torch.randint(high=1024, size=(1,), device=device),)
        actual = torch.compile(fn, fullgraph=True)(*example_inputs)
        expected = fn(*example_inputs)
        torch.testing.assert_close(actual, expected)

    @skipGPUIf(not HAS_GPU, "requires gpu and triton")
    @dynamo_config.patch({"capture_dynamic_output_shape_ops": True})
    def test_nonzero_in_inference_mode(self, device):
        def fn(x):
            return torch.nonzero(x)

        example_inputs = (torch.randint(0, 2, (128,), device=device),)

        with torch.inference_mode():
            actual = torch.compile(fn, fullgraph=True)(*example_inputs)
            expected = fn(*example_inputs)

        torch.testing.assert_close(actual, expected)

    @skipGPUIf(not HAS_GPU, "requires gpu and triton")
    @inductor_config.patch({"max_autotune": True})
    @dynamo_config.patch({"capture_scalar_outputs": True})
    def test_equivalent_backed_unbacked(self, device):
        # Tests scenario when there are two equivalent backed & unbacked symints,
        # but when we look-up a size hint on the unbacked symint, we ignorantly
        # use the default fallback hint.

        def fn(x, w, a, b):
            # Make tensors where 1st dim is unbacked/backed.
            u0, s0 = a.item(), b.size(0)
            unbacked = x.expand(u0, *x.shape)
            backed = x.expand(s0, *x.shape)

            # The cat unifies u0 and s0 -- i.e. u0 == s0.
            cat = torch.cat([backed, unbacked, unbacked], dim=1)  # [s0, 30, 16]
            mat1 = torch.permute(cat, [0, 2, 1])  # [s0, 16, 30]
            mat2 = w.expand(u0, *w.shape)  # [u0, 30, 32]
            bmm = torch.ops.aten.bmm(mat1, mat2)
            return bmm

        example_inputs = (
            torch.randn((10, 16), dtype=torch.float32, device=device),
            torch.randn((30, 32), dtype=torch.float32, device=device),
            torch.tensor(7, device=device),
            backed := torch.randn((7,), device=device),
        )
        torch._dynamo.mark_dynamic(backed, 0)  # create backed symint

        actual = torch.compile(fn, fullgraph=True)(*example_inputs)
        expected = fn(*example_inputs)
        torch.testing.assert_close(actual, expected)

    @skipCPUIf(True, "precision not good enough on CPU")
    @skipGPUIf(not HAS_GPU, "requires gpu and triton")
    @dynamo_config.patch({"capture_scalar_outputs": True})
    def test_vertical_pointwise_reduction_fusion(self, device):
        # reset in case we run both cpu and cuda tests
        torch._inductor.metrics.reset()

        # Tests fusing a pointwise & reduction op with unbacked numel/rnumel.
        def fn(x, y, repeats):
            u0 = repeats.item()
            unbacked = y.expand(u0, *y.shape)  # [u0, 1, 16]

            # Note: We add x to both pointwise and reduction. Otherwise, the
            # scheduler will refuse to fuse ops whose only common buffer has
            # unbacked symints.
            pointwise = unbacked + x
            reduction = torch.sum(pointwise + x)
            return pointwise, reduction

        example_inputs = (
            torch.randn(32, 16, device=device),
            torch.randn(1, 16, device=device),
            torch.tensor(32, device=device),
        )

        actual = torch.compile(fn, fullgraph=True)(*example_inputs)
        expected = fn(*example_inputs)
        torch.testing.assert_close(actual, expected)
        self.assertEqual(torch._inductor.metrics.generated_kernel_count, 1)

    @skipGPUIf(not HAS_GPU, "requires gpu and triton")
    @dynamo_config.patch({"capture_scalar_outputs": True})
    @parametrize(
        "torch_fn", [torch.mm, torch.bmm, torch.addmm], name_fn=lambda fn: fn.__name__
    )
    @parametrize("coordinate_descent_tuning", [True, False], name_fn=str)
    def test_mm_and_friends(self, device, torch_fn, coordinate_descent_tuning):
        if torch_fn == torch.addmm:
            torch_fn = functools.partial(torch_fn, torch.ones(1, device=device))

        def fn(x, w, repeats, is_bmm):
            u0 = repeats.item()

            x_unbacked = x.expand(u0, 32)
            w_unbacked = w.expand(32, u0)
            if is_bmm:
                # Make sure inputs are batched.
                x_unbacked = x_unbacked.expand(10, *x_unbacked.shape)
                w_unbacked = w_unbacked.expand(10, *w_unbacked.shape)

            return torch_fn(x_unbacked, w_unbacked)

        example_inputs = (
            torch.randn(1, 32, device=device),
            torch.randn(32, 1, device=device),
            torch.tensor(100, device=device),
            torch_fn == torch.bmm,
        )
        with inductor_config.patch(
            {
                # coordinate_descent_tuning has its own path during decomp
                "coordinate_descent_tuning": coordinate_descent_tuning,
            }
        ):
            actual = torch.compile(fn, fullgraph=True)(*example_inputs)
        expected = fn(*example_inputs)
        torch.testing.assert_close(actual, expected)

    @skipGPUIf(not HAS_GPU, "requires gpu and triton")
    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    def test_unbacked_range_tree_divisor(self, device):
        def fn(x, num):
            u0 = num.item()
            zeros = torch.zeros(u0, device=device, dtype=torch.int)
            return (torch.ops.aten.index(x, [None, zeros]),)

        example_inputs = (
            torch.randn(16, 16, device=device),
            torch.tensor(3, device=device),
        )

        actual = torch.compile(fn, fullgraph=True)(*example_inputs)
        expected = fn(*example_inputs)
        torch.testing.assert_close(actual, expected)

    @skipGPUIf(not HAS_GPU, "requires gpu and triton")
    @dynamo_config.patch({"capture_scalar_outputs": True})
    def test_unbacked_masked_scatter(self, device):
        def fn(value, mask):
            u0 = mask.count_nonzero()
            source = torch.ones(u0, dtype=torch.float32, device=device)
            return torch.masked_scatter(value, mask, source)

        value = make_tensor(10, 10, dtype=torch.float32, device=device)
        mask = make_tensor(10, 10, dtype=torch.bool, device=device)
        example_inputs = (value, mask)

        actual = torch.compile(fn, fullgraph=True)(*example_inputs)
        expected = fn(*example_inputs)
        torch.testing.assert_close(actual, expected)

    @skipGPUIf(not HAS_GPU, "requires gpu and triton")
    @dynamo_config.patch({"capture_scalar_outputs": True})
    @parametrize("op", ("index_copy", "sort", "cummax"))
    def test_unbacked_symint_in_kernel_args(self, device, op):
        # u0 from .item() is only used inside the kernel, so nothing else keeps
        # it alive; it must still be defined when the kernel runs.
        def fn(x, t):
            u0 = t.item()
            if op == "index_copy":
                slots = (torch.arange(2, device=device) + 3) % u0
                return x.clone().index_copy_(1, slots, torch.ones(4, 2, device=device))
            if op == "sort":
                return torch.sort(x + u0).indices
            return torch.cummax(x + u0, dim=-1).indices

        example_inputs = (
            torch.randn(4, 16, device=device),
            torch.tensor(5, device=device),
        )

        actual = torch.compile(fn, fullgraph=True)(*example_inputs)
        expected = fn(*example_inputs)
        torch.testing.assert_close(actual, expected)

    @skipGPUIf(not HAS_GPU, "requires gpu and triton")
    @dynamo_config.patch({"capture_scalar_outputs": True})
    def test_unbacked_repeat(self, device):
        def fn(x, a, b):
            u0, u1 = a.item(), b.item()

            return x.repeat(u0, 2).repeat(2, u1)

        example_inputs = (
            make_tensor(1, 16, dtype=torch.float32, device=device),
            torch.scalar_tensor(2, dtype=torch.int32, device=device),
            torch.scalar_tensor(4, dtype=torch.int32, device=device),
        )

        actual = torch.compile(fn, fullgraph=True)(*example_inputs)
        expected = fn(*example_inputs)
        torch.testing.assert_close(actual, expected)

    @skipGPUIf(not HAS_GPU, "requires gpu and triton")
    @dynamo_config.patch(
        {"capture_scalar_outputs": True, "capture_dynamic_output_shape_ops": True}
    )
    def test_repeat_interleave_with_unbacked_scalar(self, device):
        def fn(x, repeats):
            return x.repeat_interleave(repeats.item())

        example_inputs = (
            torch.arange(4, device=device),
            torch.scalar_tensor(3, dtype=torch.int64, device=device),
        )

        actual = torch.compile(fn, fullgraph=True, dynamic=True)(*example_inputs)
        expected = fn(*example_inputs)
        torch.testing.assert_close(actual, expected)

    @skipGPUIf(not HAS_GPU, "requires gpu and triton")
    @dynamo_config.patch({"capture_scalar_outputs": True})
    @parametrize("dynamic", [False, True, None])
    def test_unbacked_slice_on_subclass(self, device, dynamic):
        from torch.testing._internal.common_subclass import WrapperTensor
        from torch.utils._pytree import tree_map

        # NB: the error we're testing for only triggers when unbacked SymInts
        # are created within a subclass's torch_dispatch, because they're not seen
        # by Dynamo and thus are considered freshly-created when the subclass instance
        # return value of the torch_dispatch is handled.
        # Subclass forwards everything along to the single underlying dense tensor
        # component, except for slice(), which it handles via data-dependent bounds access
        class CustomSliceSubclass(WrapperTensor):
            @classmethod
            def get_wrapper_properties(cls, t, slice_bounds=None):
                return t, {}

            def __init__(self, t, slice_bounds=None):
                self.t = t
                self.slice_bounds = slice_bounds

            def __repr__(self):
                t_repr = repr(self.t)
                slice_bounds_repr = repr(self.slice_bounds)
                return f"CustomSliceSubclass({t_repr}, {slice_bounds_repr})"

            def __tensor_flatten__(self):
                return ["t", "slice_bounds"], None

            @classmethod
            def __tensor_unflatten__(
                cls, inner_tensors, meta, outer_size, outer_stride
            ):
                t = inner_tensors["t"]
                slice_bounds = inner_tensors["slice_bounds"]
                return cls(t, slice_bounds)

            @classmethod
            def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
                if func is torch.ops.aten.slice.Tensor:
                    inp = args[0]

                    start = inp.slice_bounds[0].item()
                    torch._check(start >= 0)
                    torch._check(start <= inp.size(0))

                    length = (args[0].slice_bounds[1] - args[0].slice_bounds[0]).item()
                    torch._check(length >= 0)
                    torch._check(start + length <= inp.size(0))

                    return CustomSliceSubclass(
                        func(args[0].t, dim=0, start=start, end=(start + length)),
                        slice_bounds=args[0].slice_bounds,
                    )

                if not all(issubclass(cls, t) for t in types):
                    return NotImplemented

                if kwargs is None:
                    kwargs = {}

                def unwrap(e):
                    return e.t if isinstance(e, CustomSliceSubclass) else e

                def wrap(e):
                    return CustomSliceSubclass(e) if isinstance(e, torch.Tensor) else e

                rs = tree_map(
                    wrap,
                    func(*tree_map(unwrap, args), **tree_map(unwrap, kwargs or {})),
                )
                return rs

        def fn(t, start, length):
            return torch.ops.aten.slice.Tensor(
                t, dim=0, start=start, end=start + length
            )

        t = make_tensor(22, 5, dtype=torch.float32, device=device)
        sub = CustomSliceSubclass(t, slice_bounds=torch.tensor([2, 5], device=t.device))
        start = 2
        length = 3
        example_inputs = (sub, start, length)

        actual = torch.compile(fn, dynamic=dynamic, fullgraph=True)(*example_inputs)
        expected = fn(*example_inputs)
        torch.testing.assert_close(actual.t, expected.t)

    @skipGPUIf(not HAS_GPU, "requires gpu and triton")
    @dynamo_config.patch(capture_dynamic_output_shape_ops=True)
    def test_issue_143498(self, device):
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1):
                index = torch.ops.aten.index.Tensor(arg1_1, [arg2_1])
                index_1 = torch.ops.aten.index.Tensor(arg0_1, [arg2_1])
                unsqueeze = torch.ops.aten.unsqueeze.default(index, 1)
                unsqueeze_1 = torch.ops.aten.unsqueeze.default(index_1, 1)
                cat = torch.ops.aten.cat.default([unsqueeze, unsqueeze_1], -1)
                select = torch.ops.aten.select.int(cat, 1, 0)
                index_put = torch.ops.aten.index_put.default(
                    arg5_1, [select, arg6_1], arg4_1
                )
                return index_put

        example_inputs = (
            torch.tensor(
                [-1, -1, 14, -1, -1, -1, -1, -1, -1, -1, 49, -1],
                device=device,
                dtype=torch.int64,
            ),
            torch.tensor(
                [0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2],
                device=device,
                dtype=torch.int64,
            ),
            torch.tensor(
                [
                    False,
                    False,
                    True,
                    False,
                    False,
                    False,
                    False,
                    False,
                    False,
                    False,
                    True,
                    False,
                ],
                device=device,
                dtype=torch.bool,
            ),
            torch.tensor([2, 10], device=device, dtype=torch.int64),
            torch.tensor([34, 33], device=device, dtype=torch.int64),
            torch.zeros(3, 50, device=device, dtype=torch.int64),
            torch.tensor([14, 49], device=device, dtype=torch.int64),
        )
        model = Model()
        self.assertEqual(torch.compile(model)(*example_inputs), model(*example_inputs))

    @skipGPUIf(not HAS_GPU, "torch.compile for gpu requires triton")
    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    def test_einsum(self, device):
        def fn(q, k, vector, scalar):
            unbacked = scalar.item()
            q = q.repeat(1, unbacked, 1, 1)
            k = k.repeat(1, unbacked, 1, 1)

            qk = torch.einsum("bcxd,bcyd->bcxy", (q, k))
            qk2 = torch.einsum("b...,b...->b...", (q, k))
            qvec = torch.einsum("b...,b->b...", (q, vector))
            return qk, qk2, qvec

        example_inputs = (
            torch.empty_strided(
                (12, 1, 512, 64), (64, 196608, 768, 1), device=device
            ).uniform_(0, 1),
            torch.empty_strided(
                (12, 1, 512, 64), (64, 196608, 768, 1), device=device
            ).uniform_(0, 1),
            torch.randn((12,), device=device),
            torch.scalar_tensor(10, device=device, dtype=torch.int8),
        )
        actual = torch.compile(fn, fullgraph=True)(*example_inputs)
        expected = fn(*example_inputs)
        torch.testing.assert_close(actual, expected)

    @skipGPUIf(not HAS_GPU, "requires gpu and triton")
    @dynamo_config.patch({"capture_dynamic_output_shape_ops": True})
    def test_softmax(self, device):
        def fn(x):
            nz = x.nonzero().float()
            soft = torch.softmax(nz, dim=0)
            logsoft = torch.nn.functional.log_softmax(nz, dim=0)
            return soft * logsoft

        example_inputs = (
            torch.randint(low=0, high=2, size=(32,), device=device, dtype=torch.int8),
        )
        actual = torch.compile(fn, fullgraph=True)(*example_inputs)
        expected = fn(*example_inputs)
        torch.testing.assert_close(actual, expected)

    @decorateIf(
        unittest.skip("scaled_dot_product_flash_attention has no CPU backend"),
        lambda params: params["device"] == "cpu",
    )
    @skipGPUIf(not HAS_GPU, "requires gpu and triton")
    @skipCUDAIf(not PLATFORM_SUPPORTS_FLASH_ATTENTION, "Requires sm80 or later.")
    @dynamo_config.patch({"capture_dynamic_output_shape_ops": True})
    def test_sdpfa(self, device):
        if device == "cpu":
            raise unittest.SkipTest(
                "scaled_dot_product_flash_attention has no CPU backend"
            )

        def fn(x):
            B, H, d_h = 2, 4, 8
            nz = torch.nonzero(x)
            seq_len = nz.size(0)

            q = torch.randn(B, H, seq_len, d_h, device=device, dtype=torch.float16)
            k = torch.randn(B, H, seq_len, d_h, device=device, dtype=torch.float16)
            v = torch.randn(B, H, seq_len, d_h, device=device, dtype=torch.float16)

            result = torch.ops.aten._scaled_dot_product_flash_attention.default(
                q, k, v, dropout_p=0.0, is_causal=False, scale=None
            )
            return result

        x = torch.tensor([1.0, 0.0, 1.0, 0.0], device=device)
        torch.compile(fn, fullgraph=True)(x)

    @decorateIf(
        unittest.skip("scaled_dot_product_attention has no CPU backend"),
        lambda params: params["device"] == "cpu",
    )
    @skipGPUIf(not HAS_GPU, "requires gpu and triton")
    @skipCUDAIf(not PLATFORM_SUPPORTS_FLASH_ATTENTION, "Requires sm80 or later.")
    @dynamo_config.patch({"capture_dynamic_output_shape_ops": True})
    def test_sdfpa_unbacked_strides(self, device):
        if device == "cpu":
            raise unittest.SkipTest("scaled_dot_product_attention has no CPU backend")

        def fn(x, y):
            B, H, d_h = 2, 4, 16
            nz = torch.nonzero(x)
            seq_len = nz.size(0)
            y = torch.nonzero(y).size(0)
            strides = (H * seq_len * d_h, seq_len * d_h, d_h, y)

            q = torch.randn(B, H, seq_len, d_h, device=device, dtype=torch.float16)
            k = torch.randn(B, H, seq_len, d_h, device=device, dtype=torch.float16)
            v = torch.randn(B, H, seq_len, d_h, device=device, dtype=torch.float16)
            q = torch.as_strided(q, size=(B, H, seq_len, d_h), stride=strides)
            k = torch.as_strided(k, size=(B, H, seq_len, d_h), stride=strides)
            v = torch.as_strided(v, size=(B, H, seq_len, d_h), stride=strides)
            result = torch.ops.aten._scaled_dot_product_flash_attention.default(
                q, k, v, dropout_p=0.0, is_causal=False, scale=None
            )
            return result

        x = torch.tensor([1.0, 0.0] * 8, device=device)
        y = torch.tensor([1.0, 0.0], device=device)
        torch.compile(fn, fullgraph=True)(x, y)

    @skipGPUIf(not HAS_GPU, "torch.compile for gpu requires triton")
    @dynamo_config.patch({"capture_dynamic_output_shape_ops": True})
    def test_unbacked_linear_layer_norm_input(self, device):
        class MyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(387, 128, bias=True, device=device)
                self.layer_norm1 = torch.nn.LayerNorm(387, device=device)
                self.layer_norm2 = torch.nn.LayerNorm(128, device=device)

            def forward(self, x, mask):
                masked_select = x.masked_select(mask)
                view = masked_select.view(-1, 387)

                linear = self.linear(view)
                layer_norm1 = self.layer_norm1(view)
                layer_norm2 = self.layer_norm2(linear)
                return linear, layer_norm1, layer_norm2

        model = MyModel()
        inputs = (
            torch.randn((256, 387), dtype=torch.float, device=device),
            torch.randint(
                low=0, high=2, size=(256, 1), dtype=torch.bool, device=device
            ),
        )

        actual = torch.compile(model, fullgraph=True)(*inputs)
        expected = model(*inputs)
        torch.testing.assert_close(actual, expected)

    @skipGPUIf(not HAS_GPU, "torch.compile for gpu requires triton")
    @dynamo_config.patch({"capture_scalar_outputs": True})
    def test_mm_backward_unbacked_stride(self, device):
        def fn(x, y, n):
            u0 = n.item()
            return torch.mm(x.expand(4, u0).contiguous(), y.expand(u0, u0).contiguous())

        x = torch.randn(4, 1, device=device, requires_grad=True)
        y = torch.randn(1, 1, device=device, requires_grad=True)
        n = torch.tensor(16, device=device)

        expected = torch.autograd.grad(fn(x, y, n).sum(), (x, y))
        compiled_fn = torch.compile(fn, fullgraph=True)
        actual = torch.autograd.grad(compiled_fn(x, y, n).sum(), (x, y))
        self.assertEqual(actual, expected)

    @skipGPUIf(not HAS_GPU, "torch.compile for gpu requires triton")
    @dynamo_config.patch({"capture_scalar_outputs": True})
    def test_grouped_mm_backward_unbacked_stride(self, device):
        def fn(a, b, n):
            u0 = n.item()
            torch._check(u0 >= 16)
            mat1 = a.expand(2, 16, u0).contiguous()[..., :16].transpose(-2, -1)
            mat2 = b.expand(2, 16, u0).contiguous()[..., :16].transpose(-2, -1)
            return torch._grouped_mm(mat1, mat2)

        a = torch.randn(2, 16, 1, device=device, requires_grad=True)
        b = torch.randn(2, 16, 1, device=device, requires_grad=True)
        n = torch.tensor(32, device=device)
        grad = torch.randn(2, 16, 16, device=device)

        expected = torch.autograd.grad(fn(a, b, n), (a, b), grad)
        compiled_fn = torch.compile(fn, fullgraph=True)
        actual = torch.autograd.grad(compiled_fn(a, b, n), (a, b), grad)
        self.assertEqual(actual, expected)

    @skipGPUIf(not HAS_GPU, "torch.compile for gpu requires triton")
    @dynamo_config.patch({"capture_scalar_outputs": True})
    def test_to_int_with_unbacked_size(self, device):
        def fn(x):
            unbacked = x.item()

            # Transpose to avoid contig short-circuit.
            unbacked_size = torch.ones(
                size=(unbacked // 4, 10), device=device
            ).transpose(0, 1)
            return unbacked_size.int()

        example_inputs = (torch.tensor(16, device=device),)
        actual = torch.compile(fn, fullgraph=True)(*example_inputs)
        expected = fn(*example_inputs)
        torch.testing.assert_close(actual, expected)

    @decorateIf(
        unittest.skip("Combo kernels must be for GPU."),
        lambda params: params["device"] == "cpu",
    )
    @skipGPUIf(not HAS_GPU, "requires gpu and triton")
    @dynamo_config.patch({"capture_dynamic_output_shape_ops": True})
    @inductor_config.patch({"combo_kernels": True, "benchmark_combo_kernel": True})
    def test_combo_kernel_size_hint_failure(self, device):
        # A size hint failure is "TypeError: Cannot convert symbols to int"
        if device == "cpu":
            raise unittest.SkipTest("Combo kernels must be for GPU.")

        def fn(x):
            nz = torch.nonzero(x)
            u0 = nz.size(0)
            t1 = torch.ones(u0, device=device)
            t2 = torch.zeros(u0 + 1, device=device)
            t3 = torch.zeros(u0 * 2, device=device)
            t4 = torch.zeros(u0 - x.size(0), device=device)
            out1 = t1 - 1
            out2 = t2 + 2
            out3 = t3 * 3
            out4 = t4 / 4
            return out1, out2, out3, out4

        example_inputs = (torch.randn(32, device=device, dtype=torch.float16),)
        torch._dynamo.mark_dynamic(example_inputs[0], 0)
        actual = torch.compile(fn, fullgraph=True)(*example_inputs)
        expected = fn(*example_inputs)
        torch.testing.assert_close(actual, expected)

    @skipGPUIf(not HAS_GPU, "requires gpu and triton")
    @dynamo_config.patch({"capture_dynamic_output_shape_ops": True})
    @inductor_config.patch({"benchmark_kernel": True})
    def test_triton_kernel_with_unbacked_symint_fallback(self, device):
        # The benchmark_kernel=True config exercises the codegen_kernel_benchmark code path
        # Test isinstance(arg_sig, SizeArg) == True in the fallback path
        def fn(x):
            # Create unbacked SymInt
            nz = torch.nonzero(x)
            u0 = nz.size(0)
            # Create indices for index_select operation
            indices = torch.tensor([1, u0 - 5], device=device)
            # Create SizeArg object
            x = torch.index_select(x, 0, indices)
            return x

        example_inputs = (torch.randn(32, device=device, dtype=torch.float16),)
        torch._dynamo.mark_dynamic(example_inputs[0], 0)
        actual = torch.compile(fn, fullgraph=True)(*example_inputs)
        expected = fn(*example_inputs)
        torch.testing.assert_close(actual, expected)

    @skipIfXpu(
        msg="Invalid SPIR-V module,https://github.com/intel/torch-xpu-ops/issues/2329"
    )
    @skipGPUIf(not HAS_GPU, "requires gpu and triton")
    @inductor_config.patch({"max_autotune": True})
    @dynamo_config.patch({"capture_scalar_outputs": True})
    def test_autotune_with_unbacked_stride(self, device):
        def fn(x, y, a):
            u0 = a.item()
            torch._check(u0 != 1)
            unbacked = x.expand(8, u0, *x.shape).clone()
            unbacked = torch.permute(unbacked, [0, 2, 1])
            y = y.expand(8, *y.shape)
            bmm = torch.ops.aten.bmm(unbacked, y)
            return bmm

        example_inputs = (
            torch.randn((32,), dtype=torch.bfloat16, device=device),
            torch.randn((128, 64), dtype=torch.bfloat16, device=device),
            torch.tensor(128, device=device),
        )
        actual = torch.compile(fn, fullgraph=True)(*example_inputs)
        expected = fn(*example_inputs)
        torch.testing.assert_close(actual, expected)

    @skipGPUIf(not HAS_GPU, "requires gpu and triton")
    @dynamo_config.patch({"capture_dynamic_output_shape_ops": True})
    def test_fmod_with_out_arg(self, device):
        def fn(x):
            nz = torch.nonzero(x).float()
            return torch.fmod(nz, 2.0, out=nz)

        example_inputs = (torch.randn(32, device=device),)
        actual = torch.compile(fn, fullgraph=True)(*example_inputs)
        expected = fn(*example_inputs)
        torch.testing.assert_close(actual, expected)

    @skipCPUIf(True, "Triton codegen bug only affects GPU")
    @skipGPUIf(not HAS_GPU, "requires gpu and triton")
    @dynamo_config.patch({"capture_scalar_outputs": True})
    def test_triton_pow_type_mismatch(self, device):
        """
        Test that libdevice.pow handles mixed float32/float64 types correctly.

        Reproducer: sqrt returns float32, but exponent is float64 from sympy.
        This caused: KeyError: (triton.language.float32, triton.language.float64)

        The bug only triggers with a NON-INTEGER float exponent (like 2.5).
        Integer exponents (like 10.0) are printed differently and don't trigger
        the type mismatch.
        """
        import math

        def fn(x):
            # sqrt(x.size(0)) creates OpaqueUnaryFn_sqrt -> printed as float32
            # **2.5 creates FloatPow with sympy.Float(2.5) -> printed as float64
            # This causes: KeyError: (triton.language.float32, triton.language.float64)
            r = math.sqrt(x.size(0))
            r = r**2.5  # Non-integer exponent is required to trigger the bug
            return torch.tensor(math.trunc(r), dtype=torch.float64, device=device)

        example_inputs = (torch.randn(4, device=device),)
        torch._dynamo.mark_dynamic(example_inputs[0], 0)
        actual = torch.compile(fn, fullgraph=True, dynamic=True)(*example_inputs)
        expected = fn(*example_inputs)
        torch.testing.assert_close(actual, expected)

    @skipCPUIf(True, "Triton codegen bug only affects GPU")
    @skipGPUIf(not HAS_GPU, "requires gpu and triton")
    @dynamo_config.patch({"capture_scalar_outputs": True})
    def test_triton_trunc_large_float_scalar_tensor(self, device):
        import math

        def fn(x):
            r = math.sqrt(x.size(0))
            r = r**70
            return torch.tensor(math.trunc(r), dtype=torch.float64, device=device)

        example_inputs = (torch.randn(4, device=device),)
        torch._dynamo.mark_dynamic(example_inputs[0], 0)
        actual = torch.compile(fn, fullgraph=True, dynamic=True)(*example_inputs)
        expected = fn(*example_inputs)
        torch.testing.assert_close(actual, expected)

    @skipCPUIf(True, "Triton codegen bug only affects GPU")
    @skipGPUIf(not HAS_GPU, "requires gpu and triton")
    @dynamo_config.patch({"capture_scalar_outputs": True})
    def test_triton_trunc_float_scalar_tensor_preserves_positive_zero(self, device):
        import math

        def fn(x):
            r = math.sqrt(x.size(0)) - 2.5
            return torch.signbit(
                torch.tensor(math.trunc(r), dtype=torch.float64, device=device)
            )

        example_inputs = (torch.randn(4, device=device),)
        torch._dynamo.mark_dynamic(example_inputs[0], 0)
        actual = torch.compile(fn, fullgraph=True, dynamic=True)(*example_inputs)
        expected = fn(*example_inputs)
        self.assertEqual(actual, expected)

    @skipCPUIf(True, "Triton codegen bug only affects GPU")
    @skipGPUIf(not HAS_GPU, "requires gpu and triton")
    @dynamo_config.patch({"capture_scalar_outputs": True})
    def test_triton_pow_symbolic_int_exponent(self, device):
        """
        Test that symbolic integer scalar exponents are cast before libdevice.pow.

        Reproducer from https://github.com/pytorch/pytorch/issues/177131:
        capture_scalar_outputs=True can pass a scalar like num_bits as an int64 ks*
        kernel argument, which previously led Triton to reject libdevice.pow(2.0, ks0).
        """

        def calculate_range(num_bits, device):
            bit_range = 2**num_bits
            q_max = torch.tensor(bit_range / 2 - 1, device=device)
            q_min = torch.tensor(-bit_range / 2, device=device)
            return q_min, q_max

        def fn(x, num_bits):
            q_min, q_max = calculate_range(num_bits, x.device)
            bit_range = q_max - q_min
            max_val = torch.max(torch.abs(x))
            scale = max_val / (float(bit_range) / 2)
            scale = torch.where(
                scale == 0,
                torch.tensor(1e-10, device=x.device, dtype=x.dtype),
                scale,
            )
            x_q = torch.clamp(torch.round(x / scale), q_min, q_max)
            x_dq = x_q * scale
            return (x_dq - x).abs().pow(2.4).sum(), scale, scale

        example_inputs = (torch.randn(1, 1, 128, device=device, dtype=torch.float16), 8)
        actual = torch.compile(fn, fullgraph=True, dynamic=True)(*example_inputs)
        expected = fn(*example_inputs)
        torch.testing.assert_close(actual, expected)

    @skipCPUIf(True, "Triton codegen bug only affects GPU")
    @skipGPUIf(not HAS_GPU, "requires gpu and triton")
    @dynamo_config.patch({"capture_scalar_outputs": True})
    def test_triton_pow_symbolic_negative_int_exponent(self, device):
        def fn(x, exponent_src):
            exponent = exponent_src.max().to(torch.int64) - 1
            return x * (2**exponent)

        example_inputs = (
            torch.randn(128, device=device, dtype=torch.float16),
            torch.tensor([0], device=device, dtype=torch.int64),
        )
        actual = torch.compile(fn, fullgraph=True, dynamic=True)(*example_inputs)
        expected = fn(*example_inputs)
        torch.testing.assert_close(actual, expected)

    @skipGPUIf(not HAS_GPU, "requires gpu and triton")
    @dynamo_config.patch({"capture_scalar_outputs": True})
    def test_slice_unbacked_bindings_with_later_constraint(self, device):
        # Regression test for https://github.com/pytorch/pytorch/issues/166460
        # When slicing with an unbacked symint end index (e.g. x[:total] where
        # total = sum of data-dependent values), dynamo may allocate a fresh
        # unbacked symbol for the output size because it can't prove bounds at
        # trace time. Later operations (e.g. new_zeros with padding) may
        # establish constraints that make the bounds provable at inductor time.
        # Inductor must still define the unbacked symbol even when taking the
        # efficient SliceView path.
        def fn(x, sizes):
            sizes_list = sizes.tolist()
            total = sum(sizes_list)
            num_padding = x.shape[0] - total
            sliced = x[:total]
            splits = torch.split(sliced, sizes_list, dim=0)
            out = torch.cat([s * 2 for s in splits], dim=0)
            out = torch.vstack((out, out.new_zeros((num_padding, out.shape[-1]))))
            return out

        example_inputs = (
            torch.randn(64, 16, device=device, dtype=torch.bfloat16),
            torch.tensor([8, 8], device=device, dtype=torch.int64),
        )

        actual = torch.compile(fn, fullgraph=True)(*example_inputs)
        expected = fn(*example_inputs)
        torch.testing.assert_close(actual, expected)

    @skipIfXpu(msg="standalone_compile coverage is CUDA-only")
    @skipCPUIf(True, "requires gpu and triton")
    @skipGPUIf(not HAS_GPU, "requires gpu and triton")
    def test_standalone_compile_reuses_fallback_unbacked_binding(self, device):
        from torch._inductor import standalone_compile
        from torch._subclasses.fake_tensor import is_fake_tensor, maybe_get_fake_mode
        from torch.fx.experimental.proxy_tensor import make_fx

        def fn(counts, x):
            idx = torch.repeat_interleave(counts)
            return x[idx].sin()

        counts = torch.tensor([1, 2, 1, 0], device=device, dtype=torch.int64)
        x = torch.randn(4, 8, device=device)
        torch._dynamo.mark_dynamic(counts, 0, min=1, max=8)
        gm = make_fx(fn, tracing_mode="symbolic")(counts, x)
        fake_mode = next(
            maybe_get_fake_mode(node.meta["val"])
            for node in gm.graph.nodes
            if is_fake_tensor(node.meta.get("val"))
        )

        with (
            torch._guards.tracing(torch._guards.TracingContext(fake_mode)),
            fake_mode.shape_env.ignore_fresh_unbacked_symbols(),
        ):
            compiled = standalone_compile(
                gm,
                [counts, x],
                dynamic_shapes="from_tracing_context",
                options={},
            )

        torch.testing.assert_close(compiled(counts, x), fn(counts, x))

    @dynamo_config.patch({"capture_scalar_outputs": True})
    def test_inplace_multidim_dynamic_slice_tensor_bound(self, device):
        # Regression test for https://github.com/pytorch/pytorch/issues/183259
        def fn(tensor_span):
            batch_size = tensor_span.shape[0]
            mask = torch.zeros(
                (batch_size, 20, 20),
                dtype=torch.float32,
                device=tensor_span.device,
            )
            for i in range(batch_size):
                span = tensor_span[i, 0]
                mask[i, :span, :span] = 1.0
            return mask

        compiled_fn = torch.compile(fn, fullgraph=True, dynamic=True)
        for span in (8, 25, -1, -25, 0):
            tensor_span = torch.tensor([[span]], dtype=torch.int64, device=device)
            actual = compiled_fn(tensor_span)
            expected = fn(tensor_span)
            torch.testing.assert_close(actual, expected)

    @dynamo_config.patch({"capture_scalar_outputs": True})
    def test_slice_of_slice_with_unbacked_start(self, device):
        # `rest[b - a:]` has start `b - a`, known to be >= 0 from the checks but
        # not known to be <= rest's size, so slice resolves it to
        # Min(b - a, rest's size). SliceView used to ask whether that Min is
        # negative with a hard guard, which raised a data-dependent error.
        def fn(x, n):
            a, b, c = n.tolist()
            torch._check(a >= 0)
            torch._check(b >= a)
            torch._check(c >= 0)
            rest = x[a : a + c]
            return rest[b - a :] * 2

        x = torch.randn(64, 8, device=device)
        compiled_fn = torch.compile(fn, fullgraph=True)
        for counts in ([10, 20, 30], [0, 0, 64], [5, 60, 10], [3, 3, 0]):
            n = torch.tensor(counts, device=device)
            torch.testing.assert_close(compiled_fn(x, n), fn(x, n))

    @dynamo_config.patch({"capture_scalar_outputs": True})
    def test_slice_scatter_dynamic_end_invalid_src_size(self, device):
        def fn(x, src, end):
            return torch.ops.aten.slice_scatter.default(x, src, 0, 0, end.item(), 1)

        compiled_fn = torch.compile(fn, fullgraph=True, dynamic=True)
        for src_len in (1, 2, 4):
            x = torch.arange(5, dtype=torch.float32, device=device)
            src = torch.ones(src_len, dtype=torch.float32, device=device)
            end = torch.tensor(3, dtype=torch.int64, device=device)
            with self.assertRaisesRegex(
                RuntimeError,
                "expected src to have a size equal to the slice of self|Eq\\(",
            ):
                compiled_fn(x, src, end)

    @dynamo_config.patch({"capture_scalar_outputs": True})
    def test_override_optimization_hint_eager(self, device):
        """Test that override_optimization_hint updates var_to_hint_override eagerly."""
        t = torch.tensor([5], device=device)
        torch._dynamo.decorators.mark_unbacked(t, 0)

        def fn(x):
            u = x.item()
            torch._dynamo.override_optimization_hint(u, 42)
            return u + 1

        result = fn(t)
        self.assertEqual(result, 6)

    @dynamo_config.patch({"capture_scalar_outputs": True})
    def test_override_optimization_hint_compiled(self, device):
        """Test override_optimization_hint inside a compiled function with fullgraph=True."""

        def fn(x):
            u = x.item()
            torch._dynamo.override_optimization_hint(u, 42)
            return u + 1

        t = torch.tensor([5], device=device)
        compiled_fn = torch.compile(fn, fullgraph=True)
        result = compiled_fn(t)
        self.assertEqual(result, 6)

    @dynamo_config.patch({"capture_scalar_outputs": True})
    def test_override_optimization_hint_compiled_tolist(self, device):
        """Test that override_optimization_hint is a no-op on concrete ints from tolist()."""

        def fn(x):
            vals = x.tolist()
            for v in vals:
                torch._dynamo.override_optimization_hint(v, 99)
            return x.sum()

        t = torch.tensor([3, 4, 5], device=device)
        compiled_fn = torch.compile(fn, fullgraph=True)
        result = compiled_fn(t)
        self.assertEqual(result, t.sum())

    @dynamo_config.patch({"capture_scalar_outputs": True})
    def test_override_optimization_hint_multiple_items(self, device):
        """Test override_optimization_hint on multiple unbacked symbols from separate .item() calls."""

        def fn(x, y):
            u = x.item()
            v = y.item()
            torch._dynamo.override_optimization_hint(u, 128)
            torch._dynamo.override_optimization_hint(v, 256)
            return u + v

        tx = torch.tensor([10], device=device)
        ty = torch.tensor([20], device=device)
        compiled_fn = torch.compile(fn, fullgraph=True)
        result = compiled_fn(tx, ty)
        self.assertEqual(result, 30)

    def test_override_optimization_hint_concrete_int_noop(self, device):
        """Test that override_optimization_hint on a plain int is a no-op."""
        torch._dynamo.override_optimization_hint(42, 100)

    def test_override_optimization_hint_rejects_wrong_type(self, device):
        """Test that override_optimization_hint raises TypeError on non-int/non-SymInt."""
        with self.assertRaisesRegex(TypeError, "expects a torch.SymInt or int"):
            torch._dynamo.override_optimization_hint(3.14, 100)
        with self.assertRaisesRegex(TypeError, "expects a torch.SymInt or int"):
            torch._dynamo.override_optimization_hint("hello", 100)

    def test_override_optimization_hint_rejects_non_int_val(self, device):
        """Test that override_optimization_hint rejects non-int val."""
        with self.assertRaisesRegex(TypeError, "val to be an int"):
            torch._dynamo.override_optimization_hint(42, 3.14)
        with self.assertRaisesRegex(TypeError, "val to be an int"):
            torch._dynamo.override_optimization_hint(42, "hello")

    def test_override_optimization_hint_rejects_derived_expression(self, device):
        """Test that override_optimization_hint rejects derived expressions like u0 + 1."""
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        shape_env = ShapeEnv()
        u = shape_env.create_unbacked_symint()
        v = u + 1  # derived expression: u0 + 1
        with self.assertRaisesRegex(ValueError, "single unbacked symbol"):
            torch._dynamo.override_optimization_hint(v, 42)

    def test_override_optimization_hint_rejects_backed_symbol(self, device):
        """Test that override_optimization_hint rejects backed (non-unbacked) symbols."""

        def fn(t):
            s = t.size(0)  # backed symbol inside compile
            torch._dynamo.override_optimization_hint(s, 42)
            return t.sum()

        t = torch.randn(5, device=device)
        torch._dynamo.mark_dynamic(t, 0)
        with self.assertRaisesRegex(
            InternalTorchDynamoError,
            "expects an unbacked symbol",
        ):
            torch.compile(fn, fullgraph=True)(t)

    @dynamo_config.patch({"capture_scalar_outputs": True})
    def test_override_optimization_hint_in_fx_pass(self, device):
        """Test using override_optimization_hint in a custom FX pass (backend).

        This shows the intended use case: a custom backend or FX pass walks
        the graph, finds unbacked symbols from .item() calls, and sets
        optimization hints on them before handing the graph to inductor.
        """

        def fx_pass_backend(gm, example_inputs):
            # Walk the graph and set hints on unbacked SymInts
            for node in gm.graph.nodes:
                if (
                    node.op == "call_function"
                    and node.target is torch.ops.aten.item.default
                ):
                    # The node's example value is a SymInt from .item()
                    sym_val = node.meta.get("example_value", None)
                    if sym_val is not None and isinstance(sym_val, torch.SymInt):
                        torch._dynamo.override_optimization_hint(sym_val, 512)

            # Verify the hint was set on shape_env
            shape_env = None
            for node in gm.graph.nodes:
                if (
                    node.op == "call_function"
                    and node.target is torch.ops.aten.item.default
                ):
                    sym_val = node.meta.get("example_value", None)
                    if sym_val is not None and isinstance(sym_val, torch.SymInt):
                        shape_env = sym_val.node.shape_env
                        expr = sym_val.node.expr
                        if expr not in shape_env.var_to_hint_override:
                            raise AssertionError("hint not set on shape_env")
                        if shape_env.var_to_hint_override[expr] != 512:
                            raise AssertionError("hint value mismatch")

            return gm

        def fn(x):
            u = x.item()
            return u + 1

        t = torch.tensor([7], device=device)
        compiled_fn = torch.compile(fn, backend=fx_pass_backend, fullgraph=True)
        result = compiled_fn(t)
        self.assertEqual(result, 8)

    def test_stride_order_uses_unbacked_optimization_hint(self, device):
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        shape_env = ShapeEnv()
        seq = shape_env.create_unbacked_symint()
        torch._dynamo.override_optimization_hint(seq, 16)

        stride_order = ir.get_stride_order(
            [256 * sympy.Max(1, seq.node.expr // 2), 256, 1],
            shape_env,
        )
        self.assertEqual(stride_order, [2, 1, 0])

    def test_stride_ordered_uses_symbolic_divisibility(self, device):
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        shape_env = ShapeEnv()
        seq = shape_env.create_unbacked_symint().node.expr
        sizevars = SizeVarAllocator(shape_env)
        graph = mock.Mock(sizevars=sizevars)

        layout = ir.FixedLayout(
            torch.device(device),
            torch.float32,
            size=[seq, 8, 16],
            stride=[256 * seq, 256, 1],
        )
        with V.set_graph_handler(graph):
            with mock.patch.object(
                sizevars,
                "optimization_hint",
                side_effect=AssertionError("unexpected optimization hint"),
            ):
                self.assertTrue(layout.is_stride_ordered([2, 1, 0]))
        self.assertEqual(shape_env.guards, [])
        self.assertEqual(shape_env.deferred_runtime_asserts, {})

    @parametrize("dimension_multiplier", (False, True))
    def test_stride_ordered_zero_capable_multiplier_needs_layout_context(
        self, device, dimension_multiplier
    ):
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        shape_env = ShapeEnv()
        seq = shape_env.create_unbacked_symint().node.expr
        sizevars = SizeVarAllocator(shape_env)
        layout = ir.FixedLayout(
            torch.device(device),
            torch.float32,
            size=[seq if dimension_multiplier else 2, 8, 16],
            stride=[256 * seq, 256, 1],
        )
        with (
            V.set_graph_handler(mock.Mock(sizevars=sizevars)),
            mock.patch.object(
                sizevars,
                "optimization_hint",
                side_effect=AssertionError("unexpected optimization hint"),
            ),
        ):
            self.assertEqual(layout.is_stride_ordered([2, 1, 0]), dimension_multiplier)
            self.assertFalse(ir.Layout._stride_expr_ge_or_false(256 * seq, 256))
        self.assertEqual(shape_env.guards, [])
        self.assertEqual(shape_env.deferred_runtime_asserts, {})

    @parametrize("dimension_multiplier", (False, True))
    def test_stride_ordered_derived_multiple_uses_layout_context(
        self, device, dimension_multiplier
    ):
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        shape_env = ShapeEnv()
        start = shape_env.create_unbacked_symint().node.expr
        count = shape_env.create_unbacked_symint().node.expr
        shape_env.constrain_symbol_range(start, 2, 2046)
        shape_env.constrain_symbol_range(count, 0, 2046)
        inner = 2048 - start
        outer = sympy.expand(count * inner)
        sizevars = SizeVarAllocator(shape_env)
        layout = ir.FixedLayout(
            torch.device(device),
            torch.float32,
            size=[count if dimension_multiplier else 2, 2],
            stride=[outer, inner],
        )
        with (
            V.set_graph_handler(mock.Mock(sizevars=sizevars)),
            mock.patch.object(
                sizevars,
                "optimization_hint",
                side_effect=AssertionError("unexpected optimization hint"),
            ),
        ):
            self.assertEqual(layout.is_stride_ordered([1, 0]), dimension_multiplier)
            self.assertFalse(ir.Layout._stride_expr_ge_or_false(outer, inner))
        self.assertEqual(shape_env.guards, [])
        self.assertEqual(shape_env.deferred_runtime_asserts, {})

    def test_stride_ordered_rejects_unproved_unbacked_layout(self, device):
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        shape_env = ShapeEnv()
        seq = shape_env.create_unbacked_symint().node.expr
        sizevars = SizeVarAllocator(shape_env)
        graph = mock.Mock(sizevars=sizevars)

        layout = ir.FixedLayout(
            torch.device(device),
            torch.float32,
            size=[seq, 2],
            stride=[seq, 2],
        )
        with V.set_graph_handler(graph):
            with mock.patch.object(
                sizevars,
                "optimization_hint",
                side_effect=AssertionError("unexpected optimization hint"),
            ):
                self.assertFalse(layout.is_stride_ordered([1, 0]))

    @decorateIf(
        unittest.skip("wrapper codegen unit test only needs one device"),
        lambda p: p["device"] != "cpu",
    )
    def test_python_wrapper_binds_symbol_from_compound_input_expr(self, device):
        if device != "cpu":
            self.skipTest("wrapper codegen unit test only needs one device")

        from torch._inductor.codegen.cpp_wrapper_cpu import CppWrapperCpu
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        s0 = sympy.Symbol("s0", integer=True)
        s1 = sympy.Symbol("s1", integer=True)
        s2 = sympy.Symbol("s2", integer=True)
        shape_env = ShapeEnv()
        u0 = shape_env.create_unbacked_symint().node.expr
        shape_env.replacements[s0] = s2
        sizevars = SizeVarAllocator(shape_env)
        graph_inputs = {}
        graph = mock.Mock(
            sizevars=sizevars,
            graph_inputs=graph_inputs,
            graph_input_names=list(graph_inputs),
            symbolic_input_sources={},
        )

        value = ir.TensorBox.create(
            ir.InputBuffer(
                name="arg0_1",
                layout=ir.FixedLayout(
                    torch.device(device),
                    torch.float32,
                    size=[s0 + 1, 2 * s1, u0 + 1],
                    stride=[2 * s1, 1, 1],
                ),
            )
        )
        graph_inputs["arg0_1"] = value
        graph.graph_input_names = list(graph_inputs)

        wrapper = PythonWrapperCodegen.__new__(PythonWrapperCodegen)
        wrapper.prefix = IndentedBuffer()

        with V.set_graph_handler(graph):
            wrapper.codegen_inputs()

        code = wrapper.prefix.getvalue()
        self.assertIn("arg0_1_size = arg0_1.size()", code)
        self.assertIn("arg0_1_size_0 = arg0_1_size[0]", code)
        self.assertIn("arg0_1_size_1 = arg0_1_size[1]", code)
        self.assertRegex(code, r"s0 = .*arg0_1_size_0")
        self.assertIn("s2 = s0", code)
        self.assertIn("s1 = arg0_1_size_1 // 2", code)
        self.assertRegex(code, r"u0 = .*arg0_1_size_2")

        cpp_wrapper = CppWrapperCpu.__new__(CppWrapperCpu)
        cpp_wrapper.prefix = IndentedBuffer()
        cpp_wrapper.unbacked_symbol_decls = OrderedSet()
        with V.set_graph_handler(graph):
            cpp_wrapper.codegen_inputs()

        cpp_code = cpp_wrapper.prefix.getvalue()
        self.assertIn("auto arg0_1_size = arg0_1.sizes();", cpp_code)
        self.assertIn("int64_t arg0_1_size_0 = arg0_1_size[0];", cpp_code)
        self.assertRegex(cpp_code, r"int64_t s0 = .*arg0_1_size_0")
        self.assertIn("int64_t s2 = s0;", cpp_code)
        self.assertIn("int64_t s1 = c10::div_floor_integer", cpp_code)
        self.assertIn("arg0_1_size_1", cpp_code)
        self.assertRegex(cpp_code, r"int64_t u0 = .*arg0_1_size_2")
        self.assertIn(str(u0), cpp_wrapper.unbacked_symbol_decls)
        cpp_wrapper.declare = "auto "
        self.assertEqual(str(u0), cpp_wrapper.codegen_unbacked_symbol_decl(u0))

        from torch.utils._sympy.functions import FloorDiv

        s3 = sympy.Symbol("s3", integer=True)
        graph_inputs = {
            "arg0_1": ir.TensorBox.create(
                ir.InputBuffer(
                    name="arg0_1",
                    layout=ir.FixedLayout(
                        torch.device(device),
                        torch.float32,
                        size=[FloorDiv(s3, 2)],
                        stride=[1],
                    ),
                )
            ),
            "arg1_1": ir.TensorBox.create(
                ir.InputBuffer(
                    name="arg1_1",
                    layout=ir.FixedLayout(
                        torch.device(device),
                        torch.float32,
                        size=[s3],
                        stride=[1],
                    ),
                )
            ),
        }
        graph = mock.Mock(
            sizevars=SizeVarAllocator(ShapeEnv()),
            graph_inputs=graph_inputs,
            graph_input_names=list(graph_inputs),
            symbolic_input_sources={},
        )

        wrapper = PythonWrapperCodegen.__new__(PythonWrapperCodegen)
        wrapper.prefix = IndentedBuffer()
        with V.set_graph_handler(graph):
            wrapper.codegen_inputs()
        code = wrapper.prefix.getvalue()
        self.assertNotIn("arg0_1_size_0 = arg0_1_size[0]", code)
        self.assertIn("s3 = arg1_1_size[0]", code)

        cpp_wrapper = CppWrapperCpu.__new__(CppWrapperCpu)
        cpp_wrapper.prefix = IndentedBuffer()
        cpp_wrapper.unbacked_symbol_decls = OrderedSet()
        with V.set_graph_handler(graph):
            cpp_wrapper.codegen_inputs()
        cpp_code = cpp_wrapper.prefix.getvalue()
        self.assertNotIn("int64_t arg0_1_size_0 = arg0_1_size[0];", cpp_code)
        self.assertIn("int64_t s3 = arg1_1_size[0];", cpp_code)

        s4 = sympy.Symbol("s4", integer=True)
        s5 = sympy.Symbol("s5", integer=True)
        graph_inputs = {
            "arg0_1": ir.TensorBox.create(
                ir.InputBuffer(
                    name="arg0_1",
                    layout=ir.FixedLayout(
                        torch.device(device),
                        torch.float32,
                        size=[s4 + s5, s4],
                        stride=[1, 1],
                    ),
                )
            ),
        }
        graph = mock.Mock(
            sizevars=SizeVarAllocator(ShapeEnv()),
            graph_inputs=graph_inputs,
            graph_input_names=list(graph_inputs),
            symbolic_input_sources={},
        )

        wrapper = PythonWrapperCodegen.__new__(PythonWrapperCodegen)
        wrapper.prefix = IndentedBuffer()
        with V.set_graph_handler(graph):
            wrapper.codegen_inputs()
        code = wrapper.prefix.getvalue()
        self.assertIn("s4 = arg0_1_size[1]", code)
        self.assertRegex(code, r"s5 = .*arg0_1_size_0")

        cpp_wrapper = CppWrapperCpu.__new__(CppWrapperCpu)
        cpp_wrapper.prefix = IndentedBuffer()
        cpp_wrapper.unbacked_symbol_decls = OrderedSet()
        with V.set_graph_handler(graph):
            cpp_wrapper.codegen_inputs()
        cpp_code = cpp_wrapper.prefix.getvalue()
        self.assertIn("int64_t s4 = arg0_1_size[1];", cpp_code)
        self.assertRegex(cpp_code, r"int64_t s5 = .*arg0_1_size_0")

    def test_stride_ordered_handles_reciprocal_in_divisibility_check(self, device):
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        shape_env = ShapeEnv()
        seq = shape_env.create_unbacked_symint().node.expr
        shape_env.constrain_symbol_range(seq, 4, 1024)
        half = FloorDiv(seq, 2)
        reduced = FloorDiv(half**2, half)
        left = 16 * reduced - 30
        right = 16 * (64 * half * reduced - 120 * half - 120 * reduced + 225)
        sizevars = SizeVarAllocator(shape_env)
        graph = mock.Mock(sizevars=sizevars)

        layout = ir.FixedLayout(
            torch.device(device),
            torch.float32,
            size=[seq, 2],
            stride=[left, right],
        )
        with V.set_graph_handler(graph):
            with mock.patch.object(
                sizevars,
                "optimization_hint",
                side_effect=AssertionError("unexpected optimization hint"),
            ):
                self.assertTrue(layout.is_stride_ordered([0, 1]))

        fallback_sizevars = mock.Mock()
        fallback_sizevars.guard_or_false.return_value = False
        fallback_sizevars.statically_known_multiple_of.return_value = False
        fallback_sizevars.statically_known_gt.return_value = True
        graph = mock.Mock(sizevars=fallback_sizevars)
        with V.set_graph_handler(graph):
            self.assertFalse(ir.Layout._stride_expr_ge_or_false(left, right))

        fallback_sizevars.statically_known_multiple_of.assert_called_once_with(
            left, right
        )
        guard = fallback_sizevars.guard_or_false.call_args.args[0]
        negative_powers = [
            power
            for power in guard.atoms(sympy.Pow)
            if power.args[1].is_negative is True
        ]
        self.assertEqual(negative_powers, [])
        self.assertIn("%", PythonPrinter().doprint(guard))

    @skipGPUIf(not HAS_GPU, "requires gpu and triton")
    @dynamo_config.patch({"capture_dynamic_output_shape_ops": True})
    @inductor_config.patch(
        {"max_complex_pointwise_cat_inputs": 1, "max_pointwise_cat_inputs": 1}
    )
    def test_cat_sympy_channels_last_contiguous(self, device):
        """torch.cat with symbolic shapes in shapes / strides should not raise
        GuardOnDataDependentSymNode when checking channels_last contiguity."""

        def fn(x, y):
            # nonzero produces an unbacked symint in dim 0
            nz = torch.nonzero(x)  # (u0, 1)
            u0 = nz.size(0)
            # All inputs are unrealized Pointwise (new_zeros), so
            # any_input_is_storage_and_layout is False, reaching the
            # meta["val"] channels_last check. Lower both pointwise cat
            # thresholds to force ConcatKernel path instead of pointwise_cat.
            inputs = [
                y.new_zeros(y.size(0), u0, y.size(2), y.size(3)),
                y.new_zeros(y.size(0), u0 + 1, y.size(2), y.size(3)),
            ]
            return torch.cat(inputs, dim=1)

        example_inputs = (
            torch.tensor([1.0, 0.0, 1.0, 1.0], device=device),
            torch.randn(2, 3, 4, 10, device=device),
        )
        actual = torch.compile(fn, fullgraph=True)(*example_inputs)
        expected = fn(*example_inputs)
        torch.testing.assert_close(actual, expected)

    @parametrize("dynamic", ["unbacked", "backed"])
    def test_reshape_indexer_dynamic_size(self, device, dynamic):
        # Reshape [u0, 4096] -> [32*u0, 128]
        def fn(qkv):
            y = qkv[:, :4096].reshape(-1, 128).sin()
            return y.reshape(qkv.shape[0], 4096)

        mark = (
            torch._dynamo.decorators.mark_unbacked
            if dynamic == "unbacked"
            else torch._dynamo.mark_dynamic
        )
        compiled = torch.compile(fn, fullgraph=True)
        for n in (16, 3):
            x = torch.randn(n, 4608, device=device)
            mark(x, 0)
            self.assertEqual(compiled(x), fn(x))

    def test_reshape_indexer_unbacked_sizes_match(self, device):
        # Reshape [u0, 32, 4096] -> [32*u0, 4096]
        def fn(x):
            return x[:, :32, :].reshape(x.shape[0] * 32, 4096).sin()

        compiled = torch.compile(fn, fullgraph=True)
        for n in (4, 7):
            x = torch.randn(n, 33, 4096, device=device)
            torch._dynamo.decorators.mark_unbacked(x, 0)
            self.assertEqual(compiled(x), fn(x))

    @dynamo_config.patch(error_on_recompile=True)
    def test_reshape_indexer_unbacked_total_size_fixes_value(self, device):
        # Reshape [4*u0, 32, 4096] -> [128, 4096]
        def fn(x):
            q = torch.cat([x, x, x, x], 0)[:, :, :4096]
            return q.reshape(128, 4096).sin()

        compiled = torch.compile(fn, fullgraph=True)
        x = torch.randn(1, 32, 4608, device=device)
        torch._dynamo.decorators.mark_unbacked(x, 0)
        self.assertEqual(compiled(x), fn(x))

        bad = torch.randn(2, 32, 4608, device=device)
        torch._dynamo.decorators.mark_unbacked(bad, 0)
        with self.assertRaisesRegex(RuntimeError, r"u0 <= 1"):
            compiled(bad)

    def test_unbacked_op_deferred_checks(self, device):
        import torch._decomp.decompositions_for_jvp as djvp

        # decompositions_for_jvp must still import, and the losses below must still
        # script and trace (TorchScript tracing can give sizes as tensors).
        _ = djvp.decomposition_table
        for mod, inp in [
            (
                torch.nn.L1Loss(),
                (torch.randn(4, 8, device=device), torch.randn(4, 8, device=device)),
            ),
            (
                torch.nn.MSELoss(),
                (torch.randn(4, 8, device=device), torch.randn(4, 8, device=device)),
            ),
            (
                torch.nn.SmoothL1Loss(),
                (torch.randn(4, 8, device=device), torch.randn(4, 8, device=device)),
            ),
            (
                torch.nn.HuberLoss(),
                (torch.randn(4, 8, device=device), torch.randn(4, 8, device=device)),
            ),
        ]:
            scripted = torch.jit._script.script(mod)
            self.assertEqual(scripted(*inp), mod(*inp))
            traced = torch.jit._trace.trace(mod, inp, check_trace=False)
            self.assertEqual(traced(*inp), mod(*inp))
        x, y = (torch.randn(2, 3, device=device) for _ in range(2))
        traced_vmap = torch.jit._trace.trace(
            lambda a, b: torch.vmap(torch.add)(a, b), (x, y), check_trace=False
        )
        self.assertEqual(traced_vmap(x, y), x + y)

        for fn, args in [
            (
                lambda a, b: torch.nn.functional.l1_loss(a, b),
                (torch.randn(4, 8, device=device), torch.randn(4, 8, device=device)),
            ),
            (
                lambda a, b: torch.nn.functional.mse_loss(a, b),
                (torch.randn(4, 8, device=device), torch.randn(4, 8, device=device)),
            ),
            (
                lambda a, b: torch.nn.functional.smooth_l1_loss(a, b),
                (torch.randn(4, 8, device=device), torch.randn(4, 8, device=device)),
            ),
            (
                lambda a, b: torch.nn.functional.huber_loss(a, b),
                (torch.randn(4, 8, device=device), torch.randn(4, 8, device=device)),
            ),
            (
                lambda a, b: torch.ops.prims.div(a, b),
                (torch.randn(4, 8, device=device), torch.randn(4, 8, device=device)),
            ),
            (
                lambda a, b, c: torch.baddbmm(a, b, c),
                (
                    torch.randn(4, 8, 8, device=device),
                    torch.randn(4, 8, 6, device=device),
                    torch.randn(4, 6, 8, device=device),
                ),
            ),
            (
                lambda a, b: torch.vmap(torch.dot)(a, b),
                (torch.randn(4, 8, device=device), torch.randn(4, 8, device=device)),
            ),
            (
                lambda a, b: torch.searchsorted(a, b),
                (
                    torch.arange(16, dtype=torch.float32, device=device).view(4, 4),
                    torch.randn(4, 3, device=device),
                ),
            ),
        ]:
            torch._dynamo.reset()
            for t in args:
                torch._dynamo.decorators.mark_unbacked(t, 0, min=1)
            compiled = torch.compile(fn, fullgraph=True)
            self.assertEqual(compiled(*args), fn(*args))

        # nll_loss_backward 1D input (grad_output.numel() == 1)
        torch._dynamo.reset()
        a = torch.randn(1, device=device)
        b = torch.randn(10, device=device)
        c = torch.tensor(3, device=device)
        torch._dynamo.decorators.mark_unbacked(a, 0, min=1)
        torch._dynamo.decorators.mark_unbacked(b, 0, min=1)
        out_nll = torch.compile(
            lambda x, y, z: torch.ops.aten.nll_loss_backward(
                x, y, z, None, 0, 10, torch.tensor(1.0, device=device)
            ),
            fullgraph=True,
        )(a, b, c)
        self.assertEqual(out_nll.shape, (10,))

        # max_unpool2d and max_unpool3d cross-input shape checks
        for pool, unpool, shape in [
            (
                torch.nn.MaxPool2d(2, stride=2, return_indices=True),
                torch.nn.functional.max_unpool2d,
                (2, 3, 4, 4),
            ),
            (
                torch.nn.MaxPool3d(2, stride=2, return_indices=True),
                torch.nn.functional.max_unpool3d,
                (2, 3, 4, 4, 4),
            ),
        ]:
            torch._dynamo.reset()
            y_p, idx_p = pool(torch.randn(shape, device=device))
            torch._dynamo.decorators.mark_unbacked(y_p, 0, min=1)
            torch._dynamo.decorators.mark_unbacked(idx_p, 0, min=1)
            out_u = torch.compile(
                lambda x, i, u=unpool: u(x, i, 2, stride=2),
                fullgraph=True,
            )(y_p, idx_p)
            self.assertEqual(out_u.shape, shape)

        # batch_norm with unbacked 1D running_mean/running_var/weight/bias, through
        # F.batch_norm and the aten op directly.
        def f_bn(x, m, v, wt, bs):
            return torch.nn.functional.batch_norm(x, m, v, wt, bs, training=True)

        def aten_bn(x, m, v, wt, bs):
            return torch.batch_norm(x, wt, bs, m, v, True, 0.1, 1e-5, False)

        for bn in (f_bn, aten_bn):
            torch._dynamo.reset()
            xb = torch.randn(2, 16, 4, 4, device=device) + 1.0
            rm = torch.randn(16, device=device)
            rv = torch.rand(16, device=device) + 0.5
            w = torch.randn(16, device=device)
            bi = torch.randn(16, device=device)
            ref_rm, ref_rv = rm.clone(), rv.clone()
            expected = bn(xb, ref_rm, ref_rv, w, bi)
            for t in (rm, rv, w, bi):
                torch._dynamo.decorators.mark_unbacked(t, 0, min=1)
            compiled_bn = torch.compile(bn, fullgraph=True)
            self.assertEqual(compiled_bn(xb, rm, rv, w, bi), expected)
            self.assertEqual(rm, ref_rm)
            self.assertEqual(rv, ref_rv)

            # Params whose size does not match the channel count fail at run time.
            bad = [torch.ones(8, device=device) for _ in range(4)]
            for t in bad:
                torch._dynamo.decorators.mark_unbacked(t, 0, min=1)
            with self.assertRaisesRegex(RuntimeError, r"u\d+ [<>]= 16|Eq\(u\d+, 16\)"):
                compiled_bn(xb, *bad)

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    def test_unbacked_shape_checks_keep_per_dim_facts(self, device):
        # The shape checks assert an And of per-dim Eqs; ShapeEnv must keep each
        # equality so code after the op can branch on it. The facts are used while
        # tracing, so aot_eager covers them without depending on Inductor codegen.
        def baddbmm_fn(n):
            k1, k2, k3, k4 = n.tolist()
            for k in (k1, k2, k3, k4):
                torch._check(k >= 1)
            b1 = torch.ones(k1, 4, k3, device=device)
            b2 = torch.ones(k2, k4, 5, device=device)
            out = torch.baddbmm(torch.zeros(k1, 4, 5, device=device), b1, b2)
            same = b2.size(0) == b1.size(0) and b2.size(1) == b1.size(2)
            return out * 2 if same else out

        def searchsorted_fn(n):
            k1, k2, k3, k4 = n.tolist()
            for k in (k1, k2, k3, k4):
                torch._check(k >= 1)
            seq = torch.arange(k1 * k3, device=device).reshape(k1, k3).float()
            sorter = torch.arange(k4, device=device).expand(k2, k4)
            vals = torch.ones(k1, 2, device=device)
            out = torch.searchsorted(seq, vals, sorter=sorter)
            same = sorter.size(0) == seq.size(0) and sorter.size(1) == seq.size(1)
            return out * 2 if same else out

        n = torch.tensor([3, 3, 6, 6])
        for fn in (baddbmm_fn, searchsorted_fn):
            torch._dynamo.reset()
            cnt = torch._dynamo.testing.CompileCounterWithBackend("aot_eager")
            compiled = torch.compile(fn, backend=cnt, fullgraph=True)
            self.assertEqual(compiled(n), fn(n))
            # A batch or inner-dim mismatch still fails, as the deferred check.
            for bad in ([3, 2, 6, 6], [3, 3, 6, 5]):
                with self.assertRaisesRegex(
                    RuntimeError, r"Eq\(u\d+, u\d+\) & Eq\(u\d+, u\d+\)"
                ):
                    compiled(torch.tensor(bad))
            self.assertEqual(cnt.frame_count, 1)

    def test_unbacked_shape_checks_reject_mismatch(self, device):
        # max_unpool2d/3d and check_same_shape (prims.div) defer their size checks for
        # unbacked sizes; a mismatch then fails the deferred check at run time.
        def unpool(n, f, spatial):
            k1, k2 = n.tolist()
            torch._check(k1 >= 1)
            torch._check(k2 >= 1)
            y = torch.ones(k1, 3, *spatial, device=device)
            idx = torch.zeros(k2, 3, *spatial, dtype=torch.int64, device=device)
            return f(y, idx, 2, stride=2)

        def same_shape(n):
            k1, k2 = n.tolist()
            torch._check(k1 >= 1)
            torch._check(k2 >= 1)
            a = torch.ones(k1, 4, device=device)
            return torch.ops.prims.div(a, torch.ones(k2, 4, device=device))

        for fn in (
            functools.partial(
                unpool, f=torch.nn.functional.max_unpool2d, spatial=(2, 2)
            ),
            functools.partial(
                unpool, f=torch.nn.functional.max_unpool3d, spatial=(2, 2, 2)
            ),
            same_shape,
        ):
            torch._dynamo.reset()
            cnt = torch._dynamo.testing.CompileCounterWithBackend("aot_eager")
            compiled = torch.compile(fn, backend=cnt, fullgraph=True)
            n = torch.tensor([3, 3])
            self.assertEqual(compiled(n), fn(n))
            with self.assertRaisesRegex(
                RuntimeError,
                r"Runtime assertion failed for expression Eq\(u\d+, u\d+\)",
            ):
                compiled(torch.tensor([3, 2]))
            self.assertEqual(cnt.frame_count, 1)

    def test_unbacked_flex_attention_distinct_v_batch(self, device):
        from torch.nn.attention.flex_attention import (
            BlockMask,
            create_block_mask,
            flex_attention,
        )
        from torch.utils._triton import has_triton

        def fn(q, k, v):
            return flex_attention(q, k, v)

        def fn_shared_qk(qk, v):
            return flex_attention(qk, qk, v)

        def make_backend():
            if device != "cpu" and has_triton():
                return torch._dynamo.testing.CompileCounterWithBackend("inductor")
            return torch._dynamo.testing.CompileCounter()

        # q and k share batch symbol u0 while v has a distinct unbacked batch u1.
        backend = make_backend()
        q1 = torch.randn(4, 2, 16, 16, device=device)
        v1 = torch.randn(4, 2, 16, 16, device=device)
        torch._dynamo.decorators.mark_unbacked(q1, 0, min=1)
        torch._dynamo.decorators.mark_unbacked(v1, 0, min=1)
        compiled = torch.compile(
            lambda x, y: fn(x, x, y), backend=backend, fullgraph=True
        )
        out1 = compiled(q1, v1)
        self.assertEqual(out1, fn(q1, q1, v1))

        q2 = q1[:2].clone()
        v2 = v1[:2].clone()
        torch._dynamo.decorators.mark_unbacked(q2, 0, min=1)
        torch._dynamo.decorators.mark_unbacked(v2, 0, min=1)
        out2 = compiled(q2, v2)
        self.assertEqual(out2, fn(q2, q2, v2))
        self.assertEqual(backend.frame_count, 1)

        # Three distinct unbacked batch sizes compile without a data-dependent guard.
        q3, k3, v3 = (torch.randn(4, 2, 16, 16, device=device) for _ in range(3))
        for t in (q3, k3, v3):
            torch._dynamo.decorators.mark_unbacked(t, 0, min=1)
        cnt = make_backend()
        out3 = torch.compile(fn, backend=cnt, fullgraph=True)(q3, k3, v3)
        self.assertEqual(out3, fn(q3, k3, v3))
        self.assertEqual(cnt.frame_count, 1)

        # The lowerings index value with key's batch, so with a block_mask (which
        # lets key's batch differ from query's) value must still match key.
        def causal(b, h, q_idx, kv_idx):
            return q_idx >= kv_idx

        bm = create_block_mask(causal, 4, None, 128, 128, device=device)
        q4 = torch.randn(4, 2, 128, 16, device=device)
        v4 = torch.randn(1, 2, 128, 16, device=device)
        torch._dynamo.decorators.mark_unbacked(q4, 0, min=1)
        torch._dynamo.decorators.mark_unbacked(v4, 0, min=1)
        compiled_bm = torch.compile(
            lambda x, y: flex_attention(x, x, y, block_mask=bm),
            backend=make_backend(),
            fullgraph=True,
        )
        # The block mask pins query's batch to 4, so value's batch must be 4 too.
        with self.assertRaisesRegex(RuntimeError, r"\bu\d+ >= 4\b"):
            compiled_bm(q4, v4)

        # With unbacked query and key batches, key's batch must match query's unless it
        # is statically 1: the usual unbacked broadcasting policy.
        q9, kv9 = (torch.randn(4, 2, 128, 16, device=device) for _ in range(2))
        kv1 = torch.randn(1, 2, 128, 16, device=device)
        for t in (q9, kv9, kv1):
            torch._dynamo.decorators.mark_unbacked(t, 0, min=1)
        compiled_kv = torch.compile(
            lambda x, y: flex_attention(x, y, y, block_mask=bm),
            backend=make_backend(),
            fullgraph=True,
        )
        expected9 = flex_attention(q9, kv9, kv9, block_mask=bm)
        self.assertEqual(compiled_kv(q9, kv9), expected9)
        with self.assertRaisesRegex(RuntimeError, r"\bu\d+ >= 4\b"):
            compiled_kv(q9, kv1)

        # An unbacked key batch that cannot be 1 still has to match a batch-1 value.
        q5, k5 = (torch.randn(4, 2, 16, 16, device=device) for _ in range(2))
        torch._dynamo.decorators.mark_unbacked(q5, 0, min=1)
        torch._dynamo.decorators.mark_unbacked(k5, 0, min=2)
        v5 = torch.randn(1, 2, 16, 16, device=device)
        msg = "Expect key and value to have the same batch size"
        with self.assertRaisesRegex(RuntimeError, msg):
            torch.compile(fn, backend=make_backend(), fullgraph=True)(q5, k5, v5)

        # Key and value share a batch for every kind of size: backed, concrete, and
        # an unbacked KV sequence length.
        q6 = torch.randn(4, 2, 16, 16, device=device)
        v6 = torch.randn(2, 2, 16, 16, device=device)
        torch._dynamo.mark_dynamic(q6, 0)
        torch._dynamo.mark_dynamic(v6, 0)
        with self.assertRaisesRegex(RuntimeError, msg):
            torch.compile(fn_shared_qk, backend="eager", fullgraph=True)(q6, v6)

        q = torch.randn(4, 2, 16, 16, device=device)
        v = torch.randn(1, 2, 16, 16, device=device)
        with self.assertRaisesRegex(ValueError, msg):
            fn(q, q, v)
        with self.assertRaisesRegex(ValueError, msg):
            torch.compile(fn_shared_qk, backend="eager", dynamic=False)(q, v)
        k7, v7 = q.clone(), v.clone()
        torch._dynamo.decorators.mark_unbacked(k7, 2)
        torch._dynamo.decorators.mark_unbacked(v7, 2)
        with self.assertRaisesRegex(RuntimeError, msg):
            torch.compile(fn, backend="eager", fullgraph=True)(q, k7, v7)

        # An unbacked query batch pinned to key's static batch still needs value to match key.
        q8 = q.clone()
        torch._dynamo.decorators.mark_unbacked(q8, 0)
        with self.assertRaisesRegex(RuntimeError, msg):
            torch.compile(fn, backend="eager", fullgraph=True)(q8, q, v)
        # Same for an unbacked key batch pinned to query's static batch.
        with self.assertRaisesRegex(RuntimeError, msg):
            torch.compile(fn, backend="eager", fullgraph=True)(q, q8, v)

        # An unbacked value batch that provably differs from key's static batch.
        v9 = torch.randn(5, 2, 16, 16, device=device)
        torch._dynamo.decorators.mark_unbacked(v9, 0, min=5)
        with self.assertRaisesRegex(RuntimeError, msg):
            torch.compile(fn, backend="eager", fullgraph=True)(q, q, v9)

        # Also without 0/1 specialization: a batch-1 key and value with a block mask of
        # query's batch broadcast, and value must still match key.
        v1 = torch.randn(1, 2, 16, 16, device=device)
        bm4 = create_block_mask(causal, 4, None, 128, 128, device=device)
        q128, k128 = torch.randn(4, 2, 128, 16, device=device), v4[:1].clone()
        with torch.fx.experimental._config.patch(backed_size_oblivious=True):
            torch._dynamo.reset()
            compiled = torch.compile(
                lambda a, b, c: flex_attention(a, b, c, block_mask=bm4),
                backend="eager",
                dynamic=True,
                fullgraph=True,
            )
            self.assertEqual(
                compiled(q128, k128, k128),
                flex_attention(q128, k128, k128, block_mask=bm4),
            )
            for f, args in ((fn, (q, q, v1)), (compiled, (q128, k128, q128))):
                torch._dynamo.reset()
                with self.assertRaisesRegex(RuntimeError, msg):
                    torch.compile(f, backend="eager", dynamic=True, fullgraph=True)(
                        *args
                    )

        # The block mask's batch must be query's or 1, and a batch-1 key and value
        # only broadcast to a non-empty query batch.
        def from_kv_blocks(batch):
            return BlockMask.from_kv_blocks(
                torch.ones(batch, 1, 1, dtype=torch.int32, device=device),
                torch.zeros(batch, 1, 1, 1, dtype=torch.int32, device=device),
                BLOCK_SIZE=128,
            )

        kv = torch.randn(1, 2, 128, 16, device=device)
        with self.assertRaisesRegex(ValueError, "block_mask to have the same batch"):
            flex_attention(kv, kv, kv, block_mask=from_kv_blocks(4))
        q0 = torch.randn(0, 2, 128, 16, device=device)
        with self.assertRaisesRegex(ValueError, "empty query batch"):
            flex_attention(q0, kv, kv, block_mask=from_kv_blocks(0))

        # A block mask without a batch dim counts as batch 1, also when its leading
        # (head) dim happens to equal query's batch.
        rank2_bm = BlockMask.from_kv_blocks(
            torch.ones(4, 1, dtype=torch.int32, device=device),
            torch.zeros(4, 1, 1, dtype=torch.int32, device=device),
            BLOCK_SIZE=128,
        )
        q4h = torch.randn(4, 4, 128, 16, device=device)
        self.assertEqual(
            flex_attention(q4h, q4h, q4h, block_mask=rank2_bm).shape, q4h.shape
        )
        kv4h = torch.randn(1, 4, 128, 16, device=device)
        with self.assertRaisesRegex(
            ValueError, "block_mask and query to have the same"
        ):
            flex_attention(q4h, kv4h, kv4h, block_mask=rank2_bm)

        # An unbacked query batch broadcasts a batch-1 key and value with a block mask
        # of the same batch, on one graph.
        def fn_bm_of_query(q, k, v):
            return flex_attention(q, k, v, block_mask=from_kv_blocks(q.size(0)))

        cnt_bq = torch._dynamo.testing.CompileCounter()
        compiled_bq = torch.compile(fn_bm_of_query, backend=cnt_bq, fullgraph=True)
        for batch in (4, 3):
            qb = torch.randn(batch, 2, 128, 16, device=device)
            torch._dynamo.decorators.mark_unbacked(qb, 0, min=1)
            self.assertEqual(compiled_bq(qb, kv, kv), fn_bm_of_query(qb, kv, kv))
        self.assertEqual(cnt_bq.frame_count, 1)

        # With query, key and value on one unbacked batch, a block mask with its own
        # unbacked batch is checked at run time: query's batch or 1.
        def fn_shared_qkv(qkv, block_mask):
            return flex_attention(qkv, qkv, qkv, block_mask=block_mask)

        def unbacked_bm(batch):
            block_mask = from_kv_blocks(batch)
            bm_tensors = (
                block_mask.kv_num_blocks,
                block_mask.kv_indices,
                block_mask.q_num_blocks,
                block_mask.q_indices,
            )
            for t in bm_tensors:
                torch._dynamo.decorators.mark_unbacked(t, 0)
            return block_mask

        q4b = torch.randn(4, 2, 128, 16, device=device)
        torch._dynamo.decorators.mark_unbacked(q4b, 0)
        cnt_bm = torch._dynamo.testing.CompileCounter()
        compiled_bm2 = torch.compile(fn_shared_qkv, backend=cnt_bm, fullgraph=True)
        for batch in (4, 1):
            bmb = unbacked_bm(batch)
            self.assertEqual(compiled_bm2(q4b, bmb), fn_shared_qkv(q4b, bmb))
        with self.assertRaisesRegex(RuntimeError, "block_mask to have the same batch"):
            compiled_bm2(q4b, unbacked_bm(3))
        self.assertEqual(cnt_bm.frame_count, 1)

    @skipCPUIf(True, "flex_attention backward needs an accelerator")
    @skipGPUIf(not HAS_GPU, "requires gpu and triton")
    @parametrize("backend", ["aot_eager", "inductor"])
    def test_unbacked_flex_attention_kv_broadcast_backward(self, device, backend):
        from torch.nn.attention.flex_attention import BlockMask, flex_attention

        # A batch-1 key and value broadcast to an unbacked query batch, with a block
        # mask of query's batch, trains on one graph for every batch size.
        def fn(q, k, v):
            block_mask = BlockMask.from_kv_blocks(
                torch.ones(q.size(0), 1, 1, dtype=torch.int32, device=device),
                torch.zeros(q.size(0), 1, 1, 1, dtype=torch.int32, device=device),
                BLOCK_SIZE=128,
            )
            return flex_attention(q, k, v, block_mask=block_mask)

        cnt = torch._dynamo.testing.CompileCounterWithBackend(backend)
        compiled = torch.compile(fn, backend=cnt, fullgraph=True)
        for batch in (4, 1, 3):
            q = torch.randn(batch, 2, 128, 16, device=device, requires_grad=True)
            k, v = (
                torch.randn(1, 2, 128, 16, device=device, requires_grad=True)
                for _ in range(2)
            )
            torch._dynamo.decorators.mark_unbacked(q, 0, min=1)
            ref = [t.detach().clone().requires_grad_() for t in (q, k, v)]
            compiled(q, k, v).sum().backward()
            fn(*ref).sum().backward()
            for t, r in zip((q, k, v), ref):
                self.assertEqual(t.grad, r.grad, atol=2e-3, rtol=2e-3)
        self.assertEqual(cnt.frame_count, 1)

    @skipCPUIf(True, "flex_attention backward needs an accelerator")
    @skipGPUIf(not HAS_GPU, "requires gpu and triton")
    @parametrize("backend", ["aot_eager", "inductor"])
    def test_backed_flex_attention_kv_broadcast_backward(self, device, backend):
        from functorch.compile import make_boxed_func
        from torch._dynamo.backends.common import aot_autograd
        from torch.nn.attention.flex_attention import BlockMask, flex_attention

        # A backed query batch broadcasting a batch-1 key and value keeps the
        # backward's existing branch, which sums the key/value grads to batch 1,
        # and traces no runtime asserts. Main behaves the same, so this guards
        # against regressions.
        def fn(q, k, v):
            block_mask = BlockMask.from_kv_blocks(
                torch.ones(q.size(0), 1, 1, dtype=torch.int32, device=device),
                torch.zeros(q.size(0), 1, 1, 1, dtype=torch.int32, device=device),
                BLOCK_SIZE=128,
            )
            return flex_attention(q, k, v, block_mask=block_mask)

        bw_graphs = []

        def boxed(gm, _):
            return make_boxed_func(gm.forward)

        def capture_bw(gm, example_inputs):
            bw_graphs.append(gm)
            return boxed(gm, example_inputs)

        backend_name = backend
        if backend == "aot_eager":
            backend = aot_autograd(fw_compiler=boxed, bw_compiler=capture_bw)
        cnt = torch._dynamo.testing.CompileCounterWithBackend(backend)
        compiled = torch.compile(fn, backend=cnt, fullgraph=True)
        for batch in (4, 3):
            q = torch.randn(batch, 2, 128, 16, device=device, requires_grad=True)
            k, v = (
                torch.randn(1, 2, 128, 16, device=device, requires_grad=True)
                for _ in range(2)
            )
            torch._dynamo.mark_dynamic(q, 0)
            ref = [t.detach().clone().requires_grad_() for t in (q, k, v)]
            compiled(q, k, v).sum().backward()
            fn(*ref).sum().backward()
            for t, r in zip((q, k, v), ref):
                self.assertEqual(t.grad, r.grad, atol=2e-3, rtol=2e-3)
        self.assertEqual(cnt.frame_count, 1)
        self.assertEqual(len(bw_graphs), int(backend_name == "aot_eager"))
        hop = torch.ops.higher_order.flex_attention_backward
        for gm in bw_graphs:
            self.assertNotIn("_assert_scalar", gm.code)
            grad_k = [n.meta["val"][1] for n in gm.graph.nodes if n.target is hop]
            self.assertEqual([g.shape[0] for g in grad_k], [1])

    def test_reshape_indexer_fallback(self, device):
        # Reshape [6, 4] -> [8, 3]
        def fn(x):
            return x[:, :-1].reshape(8, 3).sin()

        x = torch.randn(6, 5, device=device)
        self.assertEqual(torch.compile(fn, fullgraph=True)(x), fn(x))

    def test_dynamic_reshape_indexer_unbacked(self, device):
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        def reindex(old_size_fn, new_size_fn):
            shape_env = ShapeEnv()
            u0 = shape_env.create_unbacked_symint().node.expr
            new_size = new_size_fn(u0)
            graph = mock.Mock(sizevars=SizeVarAllocator(shape_env))
            with V.set_graph_handler(graph):
                fn = ir.View.dynamic_reshape_indexer(old_size_fn(u0), new_size)
            index = sympy.symbols(f"i0:{len(new_size)}", integer=True)
            asserts = [
                ra.expr
                for ras in shape_env.deferred_runtime_asserts.values()
                for ra in ras
            ]
            return u0, index, fn(list(index)), asserts

        u0, (i0, i1), index, asserts = reindex(
            lambda u: [u, 4096], lambda u: [32 * u, 128]
        )
        flat = 128 * i0 + i1
        self.assertEqual(
            index, (ModularIndexing(flat, 4096, u0), ModularIndexing(flat, 1, 4096))
        )
        self.assertEqual(asserts, [])

        u0, (i0, i1), index, asserts = reindex(
            lambda u: [u, 32, 4096], lambda u: [32 * u, 4096]
        )
        self.assertEqual(
            index, (ModularIndexing(i0, 32, u0), ModularIndexing(i0, 1, 32), i1)
        )
        self.assertEqual(asserts, [])

        u0, (i0, i1), index, asserts = reindex(
            lambda u: [4 * u, 32, 4096], lambda u: [128, 4096]
        )
        self.assertEqual(
            index, (ModularIndexing(i0, 32, 4 * u0), ModularIndexing(i0, 1, 32), i1)
        )
        self.assertEqual(asserts, [sympy.Eq(1, u0)])

    @skipGPUIf(not HAS_GPU, "requires gpu and triton")
    @parametrize("concat_targets", [False, True])
    @parametrize("reduction", ["none", "sum", "mean"])
    def test_ctc_loss_tensor_lengths(self, device, concat_targets, reduction):
        def fn(log_probs, targets, input_lengths, target_lengths):
            return torch.ctc_loss(
                log_probs,
                targets,
                input_lengths,
                target_lengths,
                reduction={"none": 0, "mean": 1, "sum": 2}[reduction],
                zero_infinity=True,
            )

        T, N, C, S = 50, 4, 20, 10
        log_probs = torch.randn(T, N, C, device=device).log_softmax(-1)
        input_lengths = torch.randint(T // 2, T + 1, (N,), device=device)
        input_lengths[-1] = 0

        cfn = torch.compile(fn, fullgraph=True)

        for max_len in (1, S // 2, S):
            target_lengths = torch.randint(1, max_len + 1, (N,), device=device)
            target_lengths[0] = max_len

            target_shape = (int(target_lengths.sum()),) if concat_targets else (N, S)
            targets = torch.randint(1, C, target_shape, device=device)
            # TODO: drop once _use_cudnn_ctc_loss.Tensor and
            # _use_miopen_ctc_loss.Tensor have fake impls; without them, any
            # dynamic input size makes ctc_loss unsupported under fake tensors
            if self.device_type == "cuda":
                torch._dynamo.mark_static(targets)

            args = (targets, input_lengths, target_lengths)

            lp = log_probs.clone().requires_grad_()
            lp_ref = log_probs.clone().requires_grad_()

            actual = cfn(lp, *args)
            expected = fn(lp_ref, *args)

            self.assertEqual(actual, expected)

            actual.sum().backward()
            expected.sum().backward()

            self.assertEqual(lp.grad, lp_ref.grad)

    @skipGPUIf(not HAS_GPU, "requires gpu and triton")
    @dynamo_config.patch({"capture_dynamic_output_shape_ops": True})
    @parametrize("reduction", ["sum", "mean"])
    def test_ctc_loss_cpu_lengths(self, device, reduction):
        if self.device_type == "cpu":
            raise unittest.SkipTest("needs lengths on a different device")

        def fn(log_probs, targets, input_lengths, target_lengths):
            loss = torch.nn.functional.ctc_loss(
                log_probs, targets, input_lengths, target_lengths, reduction=reduction
            )
            return loss + 1

        T, N, C, S = 50, 4, 20, 10
        args = (
            torch.randn(T, N, C, device=device).log_softmax(-1),
            torch.randint(1, C, (N, S), device=device),
            torch.full((N,), T),
            torch.randint(1, S + 1, (N,)),
        )
        actual = torch.compile(fn)(*args)
        self.assertEqual(actual, fn(*args))

        torch._dynamo.reset()
        with self.assertRaisesRegex(Unsupported, "must be on log_probs.device"):
            torch.compile(fn, fullgraph=True)(*args)


instantiate_device_type_tests(TestUnbackedSymints, globals(), allow_xpu=True)

if __name__ == "__main__":
    from torch._inductor.test_case import run_tests

    run_tests()
