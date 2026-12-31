# Owner(s): ["module: functorch"]
import unittest

import torch
import torch.utils._pytree as pytree
from functorch.experimental import control_flow
from functorch.experimental.control_flow import cond
from torch._dynamo.testing import EagerAndRecordGraphs, normalize_gm
from torch._higher_order_ops.associative_scan import (
    _fake_associative_scan,
    associative_scan,
    associative_scan_op,
)
from torch.testing._internal.common_cuda import PLATFORM_SUPPORTS_TRITON
from torch.testing._internal.common_device_type import (
    instantiate_device_type_tests,
    onlyAccelerator,
    preserves_device_selection,
    skipCUDAIf,
)
from torch.testing._internal.common_quantization import skipIfNoDynamoSupport
from torch.testing._internal.common_utils import (
    decorateIf,
    HardwareClassification,
    instantiate_parametrized_tests,
    IS_WINDOWS,
    parametrize,
    run_tests,
    skipIfCrossRef,
    skipIfTorchDynamo,
    TEST_WITH_TORCHDYNAMO,
    TestCase,
)
from torch.utils._triton import has_triton


_WINDOWS_WITHOUT_TRITON = IS_WINDOWS and not has_triton()


def compile_mode_helper(fct, compile_mode):
    if compile_mode == "compile":
        return torch.compile(fct, fullgraph=True, dynamic=False)
    elif compile_mode == "compile_dynamic_shape":
        return torch.compile(fct, fullgraph=True, dynamic=True)
    elif compile_mode == "eager":
        return torch.compile(fct, fullgraph=True, backend="eager")
    else:
        return fct


def get_scan_combine_fn(name, associative=True):
    def add(x: torch.Tensor, y: torch.Tensor):
        return x + y

    def mul(x: torch.Tensor, y: torch.Tensor):
        return x * y

    def s5_operator(x: torch.Tensor, y: torch.Tensor):
        A_i, Bu_i = x
        A_j, Bu_j = y
        return A_j * A_i, A_j * Bu_i + Bu_j

    def different_input_size_operator(x: torch.Tensor, y: torch.Tensor):
        x_o, dA_o, dB_o, C_o, y_o = x
        x_n, dA_n, dB_n, C_n, y_n = y

        x_new = x_n + x_o
        y_new = torch.einsum("bdn,bn->bd", x_new, C_n)

        return x_new, dA_n + 0.0, dB_n + 0.0, C_n + 0.0, y_new

    def tuple_fct(x, y):
        return (x[0] + y[0], x[1] * y[1])

    def complex_pointwise(x, y):
        return {
            "i": x["i"] * y["i"],
            "j": (
                [x["j"][0][0] * y["j"][0][0]],
                [{"o": x["j"][1][0]["o"] + y["j"][1][0]["o"]}],
            ),
        }

    def non_pointwise(x: torch.Tensor, y: torch.Tensor):
        W = torch.arange(4, dtype=torch.float, device=x.device).view(2, 2)
        return x @ W + y @ W

    if name == "add":
        fct = add
    elif name == "mul":
        fct = mul
    elif name == "s5_operator":
        fct = s5_operator
    elif name == "different_input_size_operator":
        fct = different_input_size_operator
    elif name == "tuple_fct":
        fct = tuple_fct
    elif name == "complex_pointwise":
        fct = complex_pointwise
    elif name == "non_pointwise":
        fct = non_pointwise
    else:
        raise ValueError("Combine_fn name unknown!")

    if not associative:
        return lambda x, y: (fct(x, y), fct(x, y))
    else:
        return fct


class AssociativeScanModels:
    @staticmethod
    def get_scan_fct(compile_mode, combine_mode):
        # Compile the associative_scan according to the provided compile_mode
        if compile_mode != "fake":
            assoc_scan_comp = compile_mode_helper(associative_scan, compile_mode)

            def scan_fct(combine_fn, xs, dim, reverse):
                return assoc_scan_comp(combine_fn, xs, dim, reverse, combine_mode)

        else:
            scan_fct = _fake_associative_scan
        return scan_fct

    class CombineFn(torch.nn.Module):
        def __init__(self, combine_fn, dim, reverse, combine_mode, compile_mode):
            super().__init__()

            self.scan_fct = AssociativeScanModels.get_scan_fct(
                compile_mode, combine_mode
            )
            self.combine_fn = combine_fn
            self.dim = dim
            self.reverse = reverse

        def forward(self, inputs):
            results = self.scan_fct(self.combine_fn, inputs, self.dim, self.reverse)
            return results

    class Simple(torch.nn.Module):
        def __init__(self, dim, reverse, combine_mode, compile_mode):
            super().__init__()

            kwargs = {
                "dim": dim,
                "reverse": reverse,
                "combine_mode": combine_mode,
                "compile_mode": compile_mode,
            }
            self.combine_fns = [
                AssociativeScanModels.CombineFn(
                    get_scan_combine_fn("add", True), **kwargs
                ),
                AssociativeScanModels.CombineFn(
                    get_scan_combine_fn("mul", True), **kwargs
                ),
            ]

        def forward(self, inputs):
            results = []
            for combine_fn in self.combine_fns:
                results.append(combine_fn(inputs))
            return results

    class ChainFn(torch.nn.Module):
        def __init__(self, combine_fn, dim, reverse, combine_mode, compile_mode):
            super().__init__()

            chain_len = len(combine_fn)
            kwargs = {
                "combine_fn": combine_fn,
                "dim": dim,
                "reverse": reverse,
                "combine_mode": combine_mode,
            }

            # Prepare the kwargs as a list.
            self.nested_tuple = []
            for ind in range(chain_len):
                kwargs_el = {}
                for key, val in kwargs.items():
                    # Check if val is a list and if it has the same length as combine_fn
                    # If so, then use the individual elements.
                    # If not, duplicate the first element.
                    if type(val) is list and len(val) == chain_len:
                        kwargs_el[key] = val[ind]
                    else:
                        kwargs_el[key] = val

                scan_fct = AssociativeScanModels.get_scan_fct(
                    compile_mode, kwargs_el["combine_mode"]
                )
                combine_fn = kwargs_el["combine_fn"]
                del kwargs_el["combine_fn"]
                del kwargs_el["combine_mode"]
                self.nested_tuple.append((combine_fn, scan_fct, kwargs_el))

        def forward(self, inputs):
            results = inputs
            for combine_fn, scan_fct, kwargs in self.nested_tuple:
                results = combine_fn(scan_fct, results, **kwargs)
            return results

    class NestedFn(torch.nn.Module):
        def forward(self, scan_fct, inputs, **kwargs):
            combine_fn = kwargs["combine_fn"]

            # Remove combine_fn from kwargs
            del kwargs["combine_fn"]

            results = scan_fct(combine_fn, inputs, **kwargs)

            return results


@skipIfNoDynamoSupport
class AssociativeScanTests(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def setUp(self):
        torch._dynamo.reset()
        super().setUp()

    def test_associative_scan_pointwise_cpu_lowering_error(self):
        def combine_fn(x, y):
            return x + y

        class M(torch.nn.Module):
            def forward(self, xs):
                return associative_scan(combine_fn, xs, dim=0, combine_mode="pointwise")

        from torch._inductor.exc import InductorError

        xs = torch.randn(8, 4)
        with self.assertRaisesRegex(InductorError, "is not supported on cpu"):
            torch.compile(M(), fullgraph=True)(xs)

    @skipIfTorchDynamo("don't test compile on compile")
    @skipIfNoDynamoSupport
    @skipIfCrossRef  # Arg order changes with crossref
    def test_associative_scan_pytree_output(self):
        x = (
            (
                torch.randn(3, 10, 2, device=torch.device("cpu")),
                (torch.randn(3, 10, 2, device=torch.device("cpu")),),
            ),
            torch.randn(3, 10, 2, device=torch.device("cpu")),
        )

        def f(fct, xs):
            return associative_scan(
                fct, xs, dim=0, reverse=True, combine_mode="generic"
            )

        def combine_fn(x: torch.Tensor, y: torch.Tensor):
            a, b = (x[0][0] + y[1], x[0][1][0] - y[1])
            return (a, (b,)), a - b

        # Check graph
        backend = EagerAndRecordGraphs()
        torch.compile(f, backend=backend)(combine_fn, x)
        gm = backend.graphs[0]

        self.assertExpectedInline(
            normalize_gm(gm.print_readable(print_output=False)),
            """\
class GraphModule(torch.nn.Module):
    def forward(self, L_xs_0_0_: "f32[3, 10, 2]", L_xs_0_1_0_: "f32[3, 10, 2]", L_xs_1_: "f32[3, 10, 2]"):
        l_xs_0_0_ = L_xs_0_0_
        l_xs_0_1_0_ = L_xs_0_1_0_
        l_xs_1_ = L_xs_1_

        elem: "f32[3, 10, 2]" = torch.movedim(l_xs_0_0_, 0, 0);  l_xs_0_0_ = None
        elem_1: "f32[3, 10, 2]" = torch.movedim(l_xs_0_1_0_, 0, 0);  l_xs_0_1_0_ = None
        elem_2: "f32[3, 10, 2]" = torch.movedim(l_xs_1_, 0, 0);  l_xs_1_ = None
        elem_3: "f32[3, 10, 2]" = torch.flip(elem, [0]);  elem = None
        elem_4: "f32[3, 10, 2]" = torch.flip(elem_1, [0]);  elem_1 = None
        elem_5: "f32[3, 10, 2]" = torch.flip(elem_2, [0]);  elem_2 = None
        child: "f32[1, 10, 2]" = torch.ops.aten.slice(elem_3, 0, 0, -1, 2)
        child_1: "f32[1, 10, 2]" = torch.ops.aten.slice(elem_4, 0, 0, -1, 2)
        child_2: "f32[1, 10, 2]" = torch.ops.aten.slice(elem_5, 0, 0, -1, 2)
        child_3: "f32[1, 10, 2]" = torch.ops.aten.slice(elem_3, 0, 1, None, 2)
        child_4: "f32[1, 10, 2]" = torch.ops.aten.slice(elem_4, 0, 1, None, 2)
        child_5: "f32[1, 10, 2]" = torch.ops.aten.slice(elem_5, 0, 1, None, 2)

        lazy_load_decompositions = torch._functorch.predispatch.lazy_load_decompositions();  lazy_load_decompositions = None

        _vmap_increment_nesting = torch._functorch.predispatch._vmap_increment_nesting(1, 'error');  _vmap_increment_nesting = None

        _add_batch_dim: "f32[10, 2]" = torch._functorch.predispatch._add_batch_dim(child, 0, 1);  child = None
        _add_batch_dim_1: "f32[10, 2]" = torch._functorch.predispatch._add_batch_dim(child_1, 0, 1);  child_1 = None
        _add_batch_dim_2: "f32[10, 2]" = torch._functorch.predispatch._add_batch_dim(child_2, 0, 1);  child_2 = _add_batch_dim_2 = None
        _add_batch_dim_3: "f32[10, 2]" = torch._functorch.predispatch._add_batch_dim(child_3, 0, 1);  child_3 = _add_batch_dim_3 = None
        _add_batch_dim_4: "f32[10, 2]" = torch._functorch.predispatch._add_batch_dim(child_4, 0, 1);  child_4 = _add_batch_dim_4 = None
        _add_batch_dim_5: "f32[10, 2]" = torch._functorch.predispatch._add_batch_dim(child_5, 0, 1);  child_5 = None

        a: "f32[10, 2]" = _add_batch_dim + _add_batch_dim_5;  _add_batch_dim = None
        b: "f32[10, 2]" = _add_batch_dim_1 - _add_batch_dim_5;  _add_batch_dim_1 = _add_batch_dim_5 = None

        child_6: "f32[10, 2]" = a - b

        child_7: "f32[1, 10, 2]" = torch._functorch.predispatch._remove_batch_dim(a, 1, 1, 0);  a = None
        child_8: "f32[1, 10, 2]" = torch._functorch.predispatch._remove_batch_dim(b, 1, 1, 0);  b = None
        child_9: "f32[1, 10, 2]" = torch._functorch.predispatch._remove_batch_dim(child_6, 1, 1, 0);  child_6 = None

        _vmap_decrement_nesting = torch._functorch.predispatch._vmap_decrement_nesting();  _vmap_decrement_nesting = None

        child_10: "f32[1, 10, 2]" = torch.ops.aten.slice(elem_3, 0, 2, None, 2)
        child_11: "f32[1, 10, 2]" = torch.ops.aten.slice(elem_4, 0, 2, None, 2)
        child_12: "f32[1, 10, 2]" = torch.ops.aten.slice(elem_5, 0, 2, None, 2)

        lazy_load_decompositions_1 = torch._functorch.predispatch.lazy_load_decompositions();  lazy_load_decompositions_1 = None

        _vmap_increment_nesting_1 = torch._functorch.predispatch._vmap_increment_nesting(1, 'error');  _vmap_increment_nesting_1 = None

        _add_batch_dim_6: "f32[10, 2]" = torch._functorch.predispatch._add_batch_dim(child_7, 0, 1)
        _add_batch_dim_7: "f32[10, 2]" = torch._functorch.predispatch._add_batch_dim(child_8, 0, 1)
        _add_batch_dim_8: "f32[10, 2]" = torch._functorch.predispatch._add_batch_dim(child_9, 0, 1);  _add_batch_dim_8 = None
        _add_batch_dim_9: "f32[10, 2]" = torch._functorch.predispatch._add_batch_dim(child_10, 0, 1);  child_10 = _add_batch_dim_9 = None
        _add_batch_dim_10: "f32[10, 2]" = torch._functorch.predispatch._add_batch_dim(child_11, 0, 1);  child_11 = _add_batch_dim_10 = None
        _add_batch_dim_11: "f32[10, 2]" = torch._functorch.predispatch._add_batch_dim(child_12, 0, 1);  child_12 = None

        a_1: "f32[10, 2]" = _add_batch_dim_6 + _add_batch_dim_11;  _add_batch_dim_6 = None
        b_1: "f32[10, 2]" = _add_batch_dim_7 - _add_batch_dim_11;  _add_batch_dim_7 = _add_batch_dim_11 = None

        child_13: "f32[10, 2]" = a_1 - b_1

        child_14: "f32[1, 10, 2]" = torch._functorch.predispatch._remove_batch_dim(a_1, 1, 1, 0);  a_1 = None
        child_15: "f32[1, 10, 2]" = torch._functorch.predispatch._remove_batch_dim(b_1, 1, 1, 0);  b_1 = None
        child_16: "f32[1, 10, 2]" = torch._functorch.predispatch._remove_batch_dim(child_13, 1, 1, 0);  child_13 = None

        _vmap_decrement_nesting_1 = torch._functorch.predispatch._vmap_decrement_nesting();  _vmap_decrement_nesting_1 = None

        slice_10: "f32[1, 10, 2]" = torch.ops.aten.slice(elem_3, 0, 0, 1);  elem_3 = None
        cat: "f32[2, 10, 2]" = torch.cat([slice_10, child_14], dim = 0);  slice_10 = child_14 = None
        slice_11: "f32[1, 10, 2]" = torch.ops.aten.slice(elem_4, 0, 0, 1);  elem_4 = None
        cat_1: "f32[2, 10, 2]" = torch.cat([slice_11, child_15], dim = 0);  slice_11 = child_15 = None
        slice_12: "f32[1, 10, 2]" = torch.ops.aten.slice(elem_5, 0, 0, 1);  elem_5 = None
        cat_2: "f32[2, 10, 2]" = torch.cat([slice_12, child_16], dim = 0);  slice_12 = child_16 = None

        b_2: "f32[2, 10, 2]" = torch._C._nn.pad(child_7, [0, 0, 0, 0, 0, 1], 'constant', None);  child_7 = None

        stacked: "f32[2, 2, 10, 2]" = torch.stack([cat, b_2], dim = 1);  cat = b_2 = None
        interleaved: "f32[4, 10, 2]" = torch.flatten(stacked, start_dim = 0, end_dim = 1);  stacked = None
        interleaved_1: "f32[3, 10, 2]" = torch.ops.aten.slice(interleaved, 0, 0, 3);  interleaved = None

        b_3: "f32[2, 10, 2]" = torch._C._nn.pad(child_8, [0, 0, 0, 0, 0, 1], 'constant', None);  child_8 = None

        stacked_1: "f32[2, 2, 10, 2]" = torch.stack([cat_1, b_3], dim = 1);  cat_1 = b_3 = None
        interleaved_2: "f32[4, 10, 2]" = torch.flatten(stacked_1, start_dim = 0, end_dim = 1);  stacked_1 = None
        interleaved_3: "f32[3, 10, 2]" = torch.ops.aten.slice(interleaved_2, 0, 0, 3);  interleaved_2 = None

        b_4: "f32[2, 10, 2]" = torch._C._nn.pad(child_9, [0, 0, 0, 0, 0, 1], 'constant', None);  child_9 = None

        stacked_2: "f32[2, 2, 10, 2]" = torch.stack([cat_2, b_4], dim = 1);  cat_2 = b_4 = None
        interleaved_4: "f32[4, 10, 2]" = torch.flatten(stacked_2, start_dim = 0, end_dim = 1);  stacked_2 = None
        interleaved_5: "f32[3, 10, 2]" = torch.ops.aten.slice(interleaved_4, 0, 0, 3);  interleaved_4 = None
        flip_3: "f32[3, 10, 2]" = interleaved_1.flip([0]);  interleaved_1 = None
        flip_4: "f32[3, 10, 2]" = interleaved_3.flip([0]);  interleaved_3 = None
        flip_5: "f32[3, 10, 2]" = interleaved_5.flip([0]);  interleaved_5 = None
        movedim_3: "f32[3, 10, 2]" = torch.movedim(flip_3, 0, 0);  flip_3 = None
        movedim_4: "f32[3, 10, 2]" = torch.movedim(flip_4, 0, 0);  flip_4 = None
        movedim_5: "f32[3, 10, 2]" = torch.movedim(flip_5, 0, 0);  flip_5 = None
        return (movedim_3, movedim_4, movedim_5)
""",
        )

    def test_associative_scan_sparse_tensor(self):
        x = torch.tensor(
            [[[0.0, 0], [1.0, 2.0]], [[0.0, 0], [3.0, 4.0]], [[0.0, 0], [5.0, 6.0]]]
        ).to_sparse()

        with self.assertRaisesRegex(
            ValueError,
            "xs leaves must dense Tensors.*",
        ):
            associative_scan(
                get_scan_combine_fn("add", True), x, 0, combine_mode="generic"
            )

    def test_associative_scan_wrong_pytree(self):
        def fct_wrong_pytree(x, y):
            return {
                "i": x["i"] * y["j"][0][0],
                "k": torch.tensor(0.0),
                "j": ([x["j"][1][0]["o"]], [{"o": torch.sin(x["i"])}]),
            }

        x = torch.randn(3, 2, 2)
        y = torch.randn(3, 2, 2)
        z = torch.randn(3, 2, 2)
        inp = {"i": x, "j": ([y], [{"o": z}])}

        with self.assertRaisesRegex(
            AssertionError,
            "Combine_fn received wrong number of arguments.*",
        ):
            associative_scan(fct_wrong_pytree, inp, 0, combine_mode="generic")

    @parametrize("combine_mode", ["pointwise", "generic"])
    def test_associative_scan_mismatched_scan_dim(self, combine_mode):
        def combine_fn(a, b):
            return (a[0] + b[0], a[1] + b[1])

        x = torch.randn(4, 2)
        y = torch.randn(3, 2)
        for xs in ((x, y), (y, x)):
            with self.assertRaisesRegex(
                ValueError, "All xs leaves must have the same scan dimension size"
            ):
                associative_scan(combine_fn, xs, dim=0, combine_mode=combine_mode)

    @parametrize("combine_mode", ["pointwise", "generic"])
    def test_associative_scan_negative_dim_mixed_rank(self, combine_mode):
        def combine_fn(a, b):
            return (a[0] + b[0], a[1] + b[1])

        x = torch.randn(4)
        y = torch.randn(4, 2)
        with self.assertRaisesRegex(
            ValueError, "All xs leaves must have the same number of dimensions"
        ):
            associative_scan(combine_fn, (x, y), dim=-1, combine_mode=combine_mode)

        # Both leaves have size 4 along their own last axis, so the rank rule is
        # what rejects this, not the scan dimension size.
        y = torch.randn(3, 4)
        with self.assertRaisesRegex(
            ValueError, "All xs leaves must have the same number of dimensions"
        ):
            associative_scan(combine_fn, (x, y), dim=-1, combine_mode=combine_mode)

        z = torch.arange(8.0).reshape(2, 4)
        w = torch.arange(12.0).reshape(3, 4)
        out = associative_scan(combine_fn, (z, w), dim=-1, combine_mode=combine_mode)
        self.assertEqual(out, (torch.cumsum(z, -1), torch.cumsum(w, -1)))

    @parametrize("combine_mode", ["pointwise", "generic"])
    def test_associative_scan_mixed_rank_non_negative_dim(self, combine_mode):
        def combine_fn(a, b):
            return (a[0] + b[0], a[1] + b[1])

        x = torch.arange(4.0)
        y = torch.arange(8.0).reshape(4, 2)
        out = associative_scan(combine_fn, (x, y), dim=0, combine_mode=combine_mode)
        self.assertEqual(out[0], torch.cumsum(x, 0))
        self.assertEqual(out[1], torch.cumsum(y, 0))

    @parametrize("combine_mode", ["pointwise", "generic"])
    def test_associative_scan_differing_non_scan_dims(self, combine_mode):
        def combine_fn(a, b):
            return (a[0] + b[0], a[1] + b[1])

        x = torch.arange(8.0).reshape(4, 2)
        y = torch.arange(12.0).reshape(4, 3)
        out = associative_scan(combine_fn, (x, y), dim=0, combine_mode=combine_mode)
        self.assertEqual(out[0], torch.cumsum(x, 0))
        self.assertEqual(out[1], torch.cumsum(y, 0))

    @parametrize("xs", [(), [], {}])
    def test_associative_scan_empty_xs(self, xs):
        with self.assertRaisesRegex(ValueError, "Expected at least 1 xs leaf"):
            associative_scan(lambda a, b: a + b, xs, dim=0)

    @skipIfTorchDynamo("not a dynamo test")
    def test_associative_scan_in_vmap_unbatched_xs_error(self):
        # Batched additional_inputs (hi) with unbatched xs: the combine_fn outputs
        # become batched while xs is not, so the outputs' batch dims diverge from
        # xs on later scan levels. This is not supported yet; the batch rule detects
        # it up front and raises a clear error rather than a cryptic broadcast one.
        # JAX broadcasts here instead of erroring; see
        # https://github.com/pytorch/pytorch/pull/192654 for the same treatment.
        xs = torch.randn(4, 2)
        h = torch.randn(3, 2)

        def vmap_fn(xs, h):
            def inner_fn(hi):
                def combine_fn(a, b):
                    return a + b + hi

                return associative_scan(combine_fn, xs, dim=0, combine_mode="pointwise")

            return torch.vmap(inner_fn, in_dims=0)(h)

        with self.assertRaisesRegex(
            RuntimeError,
            "combine_fn outputs to keep the same batched arguments as its xs inputs",
        ):
            vmap_fn(xs, h)

    @skipIfTorchDynamo("not a dynamo test")
    def test_associative_scan_in_vmap_mixed_batched_pytree_error(self):
        a = torch.randn(3, 5, 2)
        b = torch.randn(5, 2)

        def combine_fn(l, r):
            return {"a": l["a"] + r["a"], "b": l["b"] * r["a"]}

        def fn(a, b):
            def inner_fn(ai):
                return associative_scan(
                    combine_fn, {"a": ai, "b": b}, dim=0, combine_mode="pointwise"
                )

            return torch.vmap(inner_fn, in_dims=0)(a)

        with self.assertRaisesRegex(
            RuntimeError,
            "combine_fn outputs to keep the same batched arguments as its xs inputs",
        ):
            fn(a, b)

    @skipIfTorchDynamo("not a dynamo test")
    def test_associative_scan_op_in_vmap_eager(self):
        x = torch.randn(3, 4, 2)

        # The raw HOP receives the flattened operator: 2 * num_leaves args
        # (lhs leaves, then rhs leaves), returning a list of num_leaves outputs.
        def flat_combine_fn(lhs, rhs):
            return [lhs + rhs]

        def inner_fn(xi):
            return associative_scan_op(flat_combine_fn, [xi], ())[0]

        out = torch.vmap(inner_fn, in_dims=0)(x)
        exp = torch.stack(
            [
                _fake_associative_scan(lambda a, b: a + b, x[i], dim=0)
                for i in range(x.shape[0])
            ]
        )
        self.assertEqual(out, exp)


@unittest.skipIf(_WINDOWS_WITHOUT_TRITON, "requires Triton on Windows")
@skipIfNoDynamoSupport
class AssociativeScanTestsDevice(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @preserves_device_selection
    def setUp(self):
        torch._dynamo.reset()
        super().setUp()

    def _check_autograd(self, result, result_exp, autograd_param):
        grad_param = [p for p in autograd_param if p.requires_grad]

        result_flatten, _ = pytree.tree_flatten(result)
        result_exp_flatten, _ = pytree.tree_flatten(result_exp)
        result_flatten = [r for r in result_flatten if r.requires_grad]
        result_exp_flatten = [r for r in result_exp_flatten if r.requires_grad]

        # Check the result and parameter lists
        if len(result_flatten) != len(result_exp_flatten):
            raise AssertionError(
                "The number of elements requiring gradients is different for the results and the expected results"
            )

        # All-ones upstream gradients can hide a backward that mixes up the leaves
        gen = torch.Generator(device="cpu").manual_seed(1234)
        grad_init = [
            torch.rand(el.shape, generator=gen, dtype=el.dtype).to(el.device) + 0.5
            for el in result_exp_flatten
        ]
        expected_grads = torch.autograd.grad(
            result_exp_flatten, grad_param, [g.clone() for g in grad_init]
        )
        grads = torch.autograd.grad(
            result_flatten, grad_param, [g.clone() for g in grad_init]
        )

        self.assertEqual(grads, expected_grads, atol=6e-05, rtol=6e-06)
        return expected_grads

    def _run_test(self, model, model_fake, inputs, autograd_param=None):
        result = model(inputs)
        result_exp = model_fake(inputs)
        self.assertEqual(result, result_exp)

        if autograd_param is not None and any(
            par.requires_grad for par in autograd_param
        ):
            result_flat = pytree.tree_leaves(result)
            result_exp_flat = pytree.tree_leaves(result_exp)
            exp_grad_mask = [bool(r.requires_grad) for r in result_exp_flat]

            self._check_autograd(
                [r for r, m in zip(result_flat, exp_grad_mask) if m],
                [r for r, m in zip(result_exp_flat, exp_grad_mask) if m],
                autograd_param,
            )

        # Return the result of the functions under test for further investigations
        return result

    def _prepare_fake_kwargs(self, original_kwargs):
        kwargs_fake = original_kwargs.copy()
        kwargs_fake["compile_mode"] = "fake"
        return kwargs_fake

    @skipCUDAIf(not PLATFORM_SUPPORTS_TRITON, "triton")
    @parametrize("reverse", [False, True])
    @parametrize("compile_mode", ["none", "eager", "compile", "compile_dynamic_shape"])
    @parametrize("combine_mode", ["pointwise", "generic"])
    @parametrize("autograd", [False, True])
    @parametrize("dim", [0, 1])
    # pointwise only supports CUDA and does not support compile_dynamic_shape
    # (lifted arguments), so skip those combinations as in test_associative_scan_compile.
    @decorateIf(
        unittest.skip,
        lambda params: (
            params["combine_mode"] == "pointwise"
            and (
                params["device"] == "cpu"
                or params["compile_mode"] == "compile_dynamic_shape"
            )
        ),
    )
    def test_associative_scan_zero_length(
        self, device, combine_mode, reverse, compile_mode, autograd, dim
    ):
        shape = [2, 4, 3]
        shape[dim] = 0
        x = torch.randn(*shape, device=device, requires_grad=autograd)
        kwargs = {
            "dim": dim,
            "reverse": reverse,
            "compile_mode": compile_mode,
            "combine_mode": combine_mode,
        }
        kwargs_fake = self._prepare_fake_kwargs(kwargs)
        self._run_test(
            model=AssociativeScanModels.Simple(**kwargs),
            model_fake=AssociativeScanModels.Simple(**kwargs_fake),
            inputs=x,
            autograd_param=None if not autograd else (x,),
        )

    @skipCUDAIf(not PLATFORM_SUPPORTS_TRITON, "triton")
    @parametrize("reverse", [False, True])
    @parametrize("compile_mode", ["none", "eager", "compile", "compile_dynamic_shape"])
    @parametrize("combine_mode", ["pointwise", "generic"])
    @parametrize("autograd", [False, True])
    # Skipping the combination of combine_mode=pointwise and device=cpu
    # as the current implementation of pointwise does only support CUDA device
    # Skipping the combination of combine_mode=pointwise and compile_mode=compile_dynamic_shape
    # as the current implementation does not support lifted arguments
    @decorateIf(
        unittest.skip,
        lambda params: (
            params["combine_mode"] == "pointwise"
            and (
                params["device"] == "cpu"
                or params["compile_mode"] == "compile_dynamic_shape"
            )
        ),
    )
    def test_associative_scan_compile(
        self, device, combine_mode, reverse, compile_mode, autograd
    ):
        x = torch.randn(3, 10, 2, device=device, requires_grad=autograd)
        kwargs = {
            "dim": 0,
            "reverse": reverse,
            "compile_mode": compile_mode,
            "combine_mode": combine_mode,
        }
        kwargs_fake = self._prepare_fake_kwargs(kwargs)
        results = self._run_test(
            model=AssociativeScanModels.Simple(**kwargs),
            model_fake=AssociativeScanModels.Simple(**kwargs_fake),
            inputs=x,
            autograd_param=None if not autograd else (x,),
        )

        if not reverse:
            results_torch = []
            for op_pt in [torch.cumsum, torch.cumprod]:
                results_torch.append(op_pt(x, 0))
            self.assertEqual(results, results_torch)

        # Jax Examples
        x = torch.arange(
            0, 4, device=device, dtype=torch.float32, requires_grad=autograd
        )
        kwargs = {
            "dim": 0,
            "reverse": reverse,
            "compile_mode": compile_mode,
            "combine_fn": get_scan_combine_fn("add", True),
            "combine_mode": combine_mode,
        }
        kwargs_fake = self._prepare_fake_kwargs(kwargs)
        result = self._run_test(
            model=AssociativeScanModels.CombineFn(**kwargs),
            model_fake=AssociativeScanModels.CombineFn(**kwargs_fake),
            inputs=x,
            autograd_param=None if not autograd else (x,),
        )

        if not reverse:
            results_torch = torch.tensor([0.0, 1.0, 3.0, 6.0], dtype=torch.float32)
        else:
            results_torch = torch.tensor([6.0, 6.0, 5.0, 3.0], dtype=torch.float32)

        self.assertEqual(result, results_torch)

    @skipCUDAIf(not PLATFORM_SUPPORTS_TRITON, "triton")
    @parametrize("reverse", [False, True])
    @parametrize("compile_mode", ["none", "eager", "compile", "compile_dynamic_shape"])
    @parametrize("combine_mode", ["pointwise", "generic"])
    @parametrize("autograd", [False, True])
    # Skipping the combination of combine_mode=pointwise and device=cpu
    # as the current implementation of pointwise does only support CUDA device
    # Skipping the combination of combine_mode=pointwise and compile_mode=compile_dynamic_shape
    # as the current implementation does not support lifted arguments
    @decorateIf(
        unittest.skip,
        lambda params: (
            params["combine_mode"] == "pointwise"
            and (
                params["device"] == "cpu"
                or params["compile_mode"] == "compile_dynamic_shape"
            )
        ),
    )
    def test_associative_scan_dim(
        self, device, combine_mode, compile_mode, reverse, autograd
    ):
        import random

        random.seed(1234)

        num_dims = [random.randint(2, 5) for _ in range(4)]
        for num_dim in num_dims:
            # To avoid triggering automatic dynamic shape
            torch._dynamo.reset()
            shapes = [random.randint(1, 9) for _ in range(num_dim)]
            rnd_scan_dim = random.randint(0, num_dim - 1)
            x = torch.randn(*shapes, device=device, requires_grad=autograd)

            kwargs = {
                "dim": rnd_scan_dim,
                "reverse": reverse,
                "compile_mode": compile_mode,
                "combine_mode": combine_mode,
            }
            kwargs_fake = self._prepare_fake_kwargs(kwargs)
            results = self._run_test(
                model=AssociativeScanModels.Simple(**kwargs),
                model_fake=AssociativeScanModels.Simple(**kwargs_fake),
                inputs=x,
                autograd_param=None if not autograd else (x,),
            )

            if not reverse:
                results_torch = []
                for op_pt in [torch.cumsum, torch.cumprod]:
                    results_torch.append(op_pt(x, 0))
                self.assertEqual(results, results_torch)

    @onlyAccelerator
    @skipCUDAIf(not PLATFORM_SUPPORTS_TRITON, "triton")
    @unittest.expectedFailure
    def test_associative_scan_dim_shape_failure(
        self, device, compile_mode, combine_mode
    ):
        num_dims = [2]
        for num_dim in num_dims:
            shapes = [9 for _ in range(num_dim)]
            rnd_scan_dim = 0
            x = torch.randn(*shapes, device=device)

            kwargs = {
                "dim": rnd_scan_dim,
                "reverse": True,
                "compile_mode": "compile",
                "combine_mode": "generic",
            }
            kwargs_fake = self._prepare_fake_kwargs(kwargs)
            self._run_test(
                model=AssociativeScanModels.Simple(**kwargs),
                model_fake=AssociativeScanModels.Simple(**kwargs_fake),
                inputs=x,
            )

    @onlyAccelerator
    @skipCUDAIf(not PLATFORM_SUPPORTS_TRITON, "triton")
    def test_associative_scan_pointwise_mixed_device_lowering_error(self, device):
        def combine_fn(x, y):
            return (x[0] + y[0], x[1] + y[1])

        class M(torch.nn.Module):
            def forward(self, a, b):
                return associative_scan(
                    combine_fn, (a, b), dim=0, combine_mode="pointwise"
                )

        from torch._inductor.exc import InductorError

        a = torch.randn(8, 4, device=device)
        b = torch.randn(8, 4, device="cpu")
        with self.assertRaisesRegex(InductorError, "is not supported on cpu"):
            torch.compile(M(), fullgraph=True)(a, b)

    @skipCUDAIf(not PLATFORM_SUPPORTS_TRITON, "triton")
    @parametrize("compile_mode", ["none", "eager", "compile", "compile_dynamic_shape"])
    @parametrize("combine_mode", ["pointwise", "generic"])
    @parametrize("reverse", [False, True])
    @parametrize("autograd", [False, True])
    # Skipping the combination of combine_mode=pointwise and device=cpu
    # as the current implementation of pointwise does only support CUDA device
    # Skipping the combination of combine_mode=pointwise and compile_mode=compile_dynamic_shape
    # as the current implementation does not support lifted arguments
    @decorateIf(
        unittest.skip,
        lambda params: (
            params["combine_mode"] == "pointwise"
            and (
                params["device"] == "cpu"
                or params["compile_mode"] == "compile_dynamic_shape"
            )
        ),
    )
    def test_associative_scan_tuple(
        self, device, compile_mode, combine_mode, reverse, autograd
    ):
        x = torch.randn(3, 2, 2, device=device, requires_grad=autograd)
        y = torch.randn(3, 2, 2, device=device, requires_grad=autograd)
        inp = (x, y)

        kwargs = {
            "dim": 0,
            "reverse": reverse,
            "compile_mode": compile_mode,
            "combine_fn": get_scan_combine_fn("tuple_fct", True),
            "combine_mode": combine_mode,
        }
        kwargs_fake = self._prepare_fake_kwargs(kwargs)
        self._run_test(
            model=AssociativeScanModels.CombineFn(**kwargs),
            model_fake=AssociativeScanModels.CombineFn(**kwargs_fake),
            inputs=inp,
            autograd_param=None if not autograd else inp,
        )

    @skipCUDAIf(not PLATFORM_SUPPORTS_TRITON, "triton")
    @parametrize("compile_mode", ["none", "eager", "compile", "compile_dynamic_shape"])
    @parametrize("reverse", [False, True])
    @parametrize("autograd", [False, True])
    def test_associative_scan_expand_in_combine_fn(
        self, device, compile_mode, reverse, autograd
    ):
        x = torch.randn(3, 2, 2, device=device, requires_grad=autograd)

        def combine_fn(x, y):
            return x * torch.sum(y, -1).expand(x.shape)

        kwargs = {
            "dim": 0,
            "reverse": reverse,
            "compile_mode": compile_mode,
            "combine_fn": combine_fn,
            "combine_mode": "generic",
        }
        kwargs_fake = self._prepare_fake_kwargs(kwargs)
        self._run_test(
            model=AssociativeScanModels.CombineFn(**kwargs),
            model_fake=AssociativeScanModels.CombineFn(**kwargs_fake),
            inputs=x,
            autograd_param=None if not autograd else (x,),
        )

    @skipCUDAIf(not PLATFORM_SUPPORTS_TRITON, "triton")
    @parametrize("compile_mode", ["none", "eager", "compile", "compile_dynamic_shape"])
    @parametrize("reverse", [False, True])
    @parametrize("autograd", [False, True])
    def test_associative_scan_non_contiguous_tensor(
        self, device, compile_mode, reverse, autograd
    ):
        x = (
            torch.arange(30, device=device, dtype=torch.float32, requires_grad=autograd)
            .view(10, 3)
            .t()
        )
        if x.is_contiguous():
            raise AssertionError("Expected x to not be contiguous")

        kwargs = {
            "dim": 0,
            "reverse": reverse,
            "compile_mode": compile_mode,
            "combine_fn": get_scan_combine_fn("add", True),
            "combine_mode": "generic",
        }
        kwargs_fake = self._prepare_fake_kwargs(kwargs)
        self._run_test(
            model=AssociativeScanModels.CombineFn(**kwargs),
            model_fake=AssociativeScanModels.CombineFn(**kwargs_fake),
            inputs=x,
            autograd_param=None if not autograd else (x,),
        )

    @skipCUDAIf(not PLATFORM_SUPPORTS_TRITON, "triton")
    @parametrize("compile_mode", ["none", "eager", "compile", "compile_dynamic_shape"])
    @parametrize("combine_mode", ["pointwise", "generic"])
    @parametrize("reverse", [False, True])
    @parametrize("autograd", [False, True])
    # Skipping the combination of combine_mode=pointwise and device=cpu
    # as the current implementation of pointwise does only support CUDA device
    # Skipping the combination of combine_mode=pointwise and compile_mode=compile_dynamic_shape
    # as the current implementation does not support lifted arguments
    @decorateIf(
        unittest.skip,
        lambda params: (
            params["combine_mode"] == "pointwise"
            and (
                params["device"] == "cpu"
                or params["compile_mode"] == "compile_dynamic_shape"
            )
        ),
    )
    def test_associative_scan_complex_pytree(
        self, device, compile_mode, combine_mode, reverse, autograd
    ):
        x = torch.randn(3, 2, 2, device=device, requires_grad=autograd)
        y = torch.randn(3, 2, 2, device=device, requires_grad=autograd)
        z = torch.randn(3, 2, 2, device=device, requires_grad=autograd)
        inp = {"i": x, "j": ([y], [{"o": z}])}

        kwargs = {
            "dim": 0,
            "reverse": reverse,
            "compile_mode": compile_mode,
            "combine_fn": get_scan_combine_fn("complex_pointwise", True),
            "combine_mode": combine_mode,
        }
        kwargs_fake = self._prepare_fake_kwargs(kwargs)
        self._run_test(
            model=AssociativeScanModels.CombineFn(**kwargs),
            model_fake=AssociativeScanModels.CombineFn(**kwargs_fake),
            inputs=inp,
            autograd_param=None if not autograd else (x, y, z),
        )

    @skipCUDAIf(not PLATFORM_SUPPORTS_TRITON, "triton")
    @parametrize("combine_mode", ["pointwise", "generic"])
    @parametrize("compile_mode", ["none", "eager", "compile", "compile_dynamic_shape"])
    @parametrize("reverse", [False, True])
    @parametrize("autograd", [False, True])
    # Skipping the combination of combine_mode=pointwise and device=cpu
    # as the current implementation of pointwise does only support CUDA device
    # Skipping the combination of combine_mode=pointwise and compile_mode=compile_dynamic_shape
    # as the current implementation does not support lifted arguments
    @decorateIf(
        unittest.skip,
        lambda params: (
            params["combine_mode"] == "pointwise"
            and (
                params["device"] == "cpu"
                or params["compile_mode"] == "compile_dynamic_shape"
            )
        ),
    )
    def test_associative_scan_downstream_scan_matmul(
        self, device, combine_mode, compile_mode, reverse, autograd
    ):
        def first_chain_fct(scan_fct, inp, **kwargs):
            o = scan_fct(get_scan_combine_fn("add", True), inp, **kwargs)
            return o

        def second_chain_fct(scan_fct, inp, **kwargs):
            W = torch.ones(2, 5, device=device)
            return inp @ W

        inp = torch.randn(3, 10, 2, device=device, requires_grad=autograd)
        kwargs = {
            "dim": 1,
            "reverse": reverse,
            "compile_mode": compile_mode,
            "combine_fn": [first_chain_fct, second_chain_fct],
            "combine_mode": combine_mode,
        }
        kwargs_fake = self._prepare_fake_kwargs(kwargs)
        self._run_test(
            model=AssociativeScanModels.ChainFn(**kwargs),
            model_fake=AssociativeScanModels.ChainFn(**kwargs_fake),
            inputs=inp,
            autograd_param=None if not autograd else (inp,),
        )

    @skipCUDAIf(not PLATFORM_SUPPORTS_TRITON, "triton")
    @parametrize("combine_mode", ["pointwise", "generic"])
    @parametrize("compile_mode", ["none", "eager", "compile", "compile_dynamic_shape"])
    @parametrize("reverse", [False, True])
    @parametrize("autograd", [False, True])
    # Skipping the combination of combine_mode=pointwise and device=cpu
    # as the current implementation of pointwise does only support CUDA device
    # Skipping the combination of combine_mode=pointwise and compile_mode=compile_dynamic_shape
    # as the current implementation does not support lifted arguments
    @decorateIf(
        unittest.skip,
        lambda params: (
            params["combine_mode"] == "pointwise"
            and (
                params["device"] == "cpu"
                or params["compile_mode"] == "compile_dynamic_shape"
            )
        ),
    )
    def test_associative_scan_downstream_scan_scan(
        self, device, combine_mode, compile_mode, reverse, autograd
    ):
        def first_chain_fct(scan_fct, inp, **kwargs):
            o1 = scan_fct(get_scan_combine_fn("add", True), inp, **kwargs)
            return o1

        def second_chain_fct(scan_fct, inp, **kwargs):
            o2 = scan_fct(get_scan_combine_fn("add", True), inp, **kwargs)
            return o2

        inp = torch.randn(3, 10, 2, device=device, requires_grad=autograd)

        kwargs = {
            "dim": 1,
            "reverse": reverse,
            "compile_mode": compile_mode,
            "combine_fn": [first_chain_fct, second_chain_fct],
            "combine_mode": combine_mode,
        }
        kwargs_fake = self._prepare_fake_kwargs(kwargs)
        self._run_test(
            model=AssociativeScanModels.ChainFn(**kwargs),
            model_fake=AssociativeScanModels.ChainFn(**kwargs_fake),
            inputs=inp,
            autograd_param=None if not autograd else (inp,),
        )

    @skipCUDAIf(not PLATFORM_SUPPORTS_TRITON, "triton")
    @parametrize("combine_mode", ["pointwise", "generic"])
    @parametrize("compile_mode", ["none", "eager", "compile", "compile_dynamic_shape"])
    @parametrize("reverse_first", [False, True])
    @parametrize("same_direction", [False, True])
    @parametrize("autograd", [False, True])
    # Skipping the combination of combine_mode=pointwise and device=cpu
    # as the current implementation of pointwise does only support CUDA device
    # Skipping the combination of combine_mode=pointwise and compile_mode=compile_dynamic_shape
    # as the current implementation does not support lifted arguments
    @decorateIf(
        unittest.skip,
        lambda params: (
            params["combine_mode"] == "pointwise"
            and (
                params["device"] == "cpu"
                or params["compile_mode"] == "compile_dynamic_shape"
            )
        ),
    )
    def test_associative_scan_downstream_scan_scan_different_dim(
        self,
        device,
        combine_mode,
        compile_mode,
        reverse_first,
        same_direction,
        autograd,
    ):
        reverse_second = reverse_first if same_direction else not reverse_first

        def first_chain_fct(scan_fct, inp, **kwargs):
            o1 = scan_fct(get_scan_combine_fn("add", True), inp, **kwargs)
            return o1

        def second_chain_fct(scan_fct, inp, **kwargs):
            o2 = scan_fct(get_scan_combine_fn("add", True), inp, **kwargs)
            return o2

        inp = torch.randn(3, 10, 2, device=device, requires_grad=autograd)

        kwargs = {
            "dim": [1, 0],
            "reverse": [reverse_first, reverse_second],
            "compile_mode": compile_mode,
            "combine_fn": [first_chain_fct, second_chain_fct],
            "combine_mode": [combine_mode, combine_mode],
        }
        kwargs_fake = self._prepare_fake_kwargs(kwargs)
        self._run_test(
            model=AssociativeScanModels.ChainFn(**kwargs),
            model_fake=AssociativeScanModels.ChainFn(**kwargs_fake),
            inputs=inp,
            autograd_param=None if not autograd else (inp,),
        )

    # TODO: NestedFn does not accept the kwargs passed here (dim, reverse, ...),
    # so this fails at model construction. Fix NestedFn's signature to re-enable.
    @onlyAccelerator
    @skipCUDAIf(not PLATFORM_SUPPORTS_TRITON, "triton")
    @unittest.expectedFailure
    def test_associative_scan_nested(self, device):
        combine_mode = "pointwise"
        compile_mode = "eager"
        reverse_first = False
        same_direction = False

        reverse_second = reverse_first if same_direction else not reverse_first

        def first_nested_fct(x, y):
            y_new = associative_scan(
                second_nested_fct,
                y,
                0,
                reverse=reverse_second,
                combine_mode=combine_mode,
            )
            return x + y_new

        def first_nested_fct_fake(x, y):
            y_new = _fake_associative_scan(
                second_nested_fct, y, 0, reverse=reverse_second
            )
            return x + y_new

        def second_nested_fct(x, y):
            return x * y

        inp = torch.randn(3, 10, 2, device=device)

        kwargs = {
            "dim": 0,
            "reverse": reverse_first,
            "compile_mode": compile_mode,
            "combine_fn": first_nested_fct,
            "combine_mode": combine_mode,
        }
        kwargs_fake = self._prepare_fake_kwargs(kwargs)
        kwargs_fake["combine_fn"] = first_nested_fct_fake
        self._run_test(
            model=AssociativeScanModels.NestedFn(**kwargs),
            model_fake=AssociativeScanModels.NestedFn(**kwargs_fake),
            inputs=inp,
        )

    @skipCUDAIf(not PLATFORM_SUPPORTS_TRITON, "triton")
    @parametrize("compile_mode", ["none", "eager", "compile", "compile_dynamic_shape"])
    @parametrize("loop_type", ["for"])
    @parametrize("reverse", [False, True])
    @parametrize("autograd", [False, True])
    def test_associative_scan_loop_in_combine_fn(
        self, device, compile_mode, loop_type, reverse, autograd
    ):
        def combine_fn(x, y):
            cnt = torch.zeros_like(y[0, :])
            if loop_type == "while":

                def cond_fn(ind, loop_val):
                    return (loop_val < 5)[0]

                def body_fn(ind, loop_val):
                    return ind + 1, loop_val + torch.abs(ind)

                new_ind, cnt = torch.while_loop(
                    cond_fn=cond_fn,
                    body_fn=body_fn,
                    carried_inputs=(
                        torch.zeros(1, dtype=torch.int32, device=cnt.device),
                        cnt,
                    ),
                )
            else:
                for ind in range(10):
                    cnt += torch.abs(y[ind])
            return x * cnt

        inp = torch.randn(3, 10, 1, device=device, requires_grad=autograd) * 2

        kwargs = {
            "dim": 0,
            "reverse": reverse,
            "compile_mode": compile_mode,
            "combine_fn": combine_fn,
            "combine_mode": "generic",
        }
        kwargs_fake = self._prepare_fake_kwargs(kwargs)
        self._run_test(
            model=AssociativeScanModels.CombineFn(**kwargs),
            model_fake=AssociativeScanModels.CombineFn(**kwargs_fake),
            inputs=inp,
            autograd_param=None if not autograd else (inp,),
        )

    # TODO: Does not work because of the usage of vmap within associative_scan
    # TODO: Re-enable additional parameters again once this issues has been resolved
    @onlyAccelerator
    @skipCUDAIf(not PLATFORM_SUPPORTS_TRITON, "triton")
    @unittest.expectedFailure
    def test_associative_scan_loop_in_combine_fn_failure(self, device):
        compile_mode = "none"
        loop_type = "while"
        reverse = False

        def combine_fn(x, y):
            _cnt = torch.zeros_like(y[0, :])
            if loop_type == "while":

                def cond_fn(ind, loop_val):
                    return (loop_val < 5)[0]

                def body_fn(ind, loop_val):
                    return ind + 1, loop_val + torch.abs(ind)

        inp = torch.randn(3, 10, 1, device=device) * 2

        kwargs = {
            "dim": 0,
            "reverse": reverse,
            "compile_mode": compile_mode,
            "combine_fn": combine_fn,
            "combine_mode": "generic",
        }
        kwargs_fake = self._prepare_fake_kwargs(kwargs)
        self._run_test(
            model=AssociativeScanModels.CombineFn(**kwargs),
            model_fake=AssociativeScanModels.CombineFn(**kwargs_fake),
            inputs=inp,
        )

    @skipCUDAIf(not PLATFORM_SUPPORTS_TRITON, "triton")
    @parametrize("compile_mode", ["none", "eager", "compile", "compile_dynamic_shape"])
    @parametrize("reverse", [False, True])
    @parametrize("autograd", [False, True])
    # Skipping the combination of compile_mode=compile_dynamic_shape
    # as the current implementation does not support lifted arguments
    @decorateIf(
        unittest.skip,
        lambda params: (
            params["device"] == "cpu"
            or params["compile_mode"] == "compile_dynamic_shape"
        ),
    )
    def test_associative_scan_cond_in_combine_fn(
        self, device, compile_mode, reverse, autograd
    ):
        def combine_fn(x, y):
            val = cond(torch.sum(y) > 0.0, lambda y: y.clone(), lambda y: 1.0 - y, (y,))
            return x * val

        inp = torch.randn(3, 10, 1, device=device, requires_grad=autograd)

        kwargs = {
            "dim": 0,
            "reverse": reverse,
            "compile_mode": compile_mode,
            "combine_fn": combine_fn,
            "combine_mode": "generic",
        }
        kwargs_fake = self._prepare_fake_kwargs(kwargs)
        self._run_test(
            model=AssociativeScanModels.CombineFn(**kwargs),
            model_fake=AssociativeScanModels.CombineFn(**kwargs_fake),
            inputs=inp,
            autograd_param=None if not autograd else (inp,),
        )

    # TODO: Does not work because of the usage of vmap within associative_scan
    # TODO: Re-enable additional parameters again once this issues has been resolved
    @onlyAccelerator
    @skipCUDAIf(not PLATFORM_SUPPORTS_TRITON, "triton")
    @unittest.expectedFailure
    def test_associative_scan_map_in_combine_fn(self, device):
        compile_mode = "none"
        reverse = False

        def combine_fn(x, y):
            def body(x, y):
                return x + y

            y_init = y[0]
            y_new = control_flow.map(body, y, y_init)
            return x * y_new

        inp = torch.randn(3, 10, 1, device=device)

        kwargs = {
            "dim": 0,
            "reverse": reverse,
            "compile_mode": compile_mode,
            "combine_fn": combine_fn,
            "combine_mode": "generic",
        }
        kwargs_fake = self._prepare_fake_kwargs(kwargs)
        self._run_test(
            model=AssociativeScanModels.CombineFn(**kwargs),
            model_fake=AssociativeScanModels.CombineFn(**kwargs_fake),
            inputs=inp,
        )

    @skipCUDAIf(not PLATFORM_SUPPORTS_TRITON, "triton")
    @parametrize("compile_mode", ["none", "eager", "compile", "compile_dynamic_shape"])
    @parametrize("reverse", [False, True])
    @parametrize("autograd", [False, True])
    def test_associative_scan_vmap_in_combine_fn(
        self, device, compile_mode, reverse, autograd
    ):
        def combine_fn(x, y):
            def body(x):
                return x**2

            mapped_body = torch.vmap(body, 0, 0)
            y_new = mapped_body(y)
            return x + y_new

        inp = torch.randn(3, 10, 2, device=device, requires_grad=autograd)

        kwargs = {
            "dim": 0,
            "reverse": reverse,
            "compile_mode": compile_mode,
            "combine_fn": combine_fn,
            "combine_mode": "generic",
        }
        kwargs_fake = self._prepare_fake_kwargs(kwargs)
        self._run_test(
            model=AssociativeScanModels.CombineFn(**kwargs),
            model_fake=AssociativeScanModels.CombineFn(**kwargs_fake),
            inputs=inp,
            autograd_param=None if not autograd else (inp,),
        )

    @skipCUDAIf(not PLATFORM_SUPPORTS_TRITON, "triton")
    @parametrize("reverse", [False, True])
    @parametrize("compile_mode", ["none", "eager", "compile", "compile_dynamic_shape"])
    @parametrize("autograd", [False, True])
    # Skipping the combination of associative_scan and device=cpu
    # as the current implementation of pointwise does only support CUDA device
    @decorateIf(
        unittest.skip,
        lambda params: (params["device"] == "cpu"),
    )
    def test_associative_scan_non_pointwise_generic(
        self, device, reverse, compile_mode, autograd
    ):
        x = torch.randn(3, 10, 2, device=device, requires_grad=autograd)

        kwargs = {
            "dim": 0,
            "reverse": reverse,
            "compile_mode": compile_mode,
            "combine_fn": get_scan_combine_fn("non_pointwise", True),
            "combine_mode": "generic",
        }
        kwargs_fake = self._prepare_fake_kwargs(kwargs)
        self._run_test(
            model=AssociativeScanModels.CombineFn(**kwargs),
            model_fake=AssociativeScanModels.CombineFn(**kwargs_fake),
            inputs=x,
            autograd_param=None if not autograd else (x,),
        )

    @skipCUDAIf(not PLATFORM_SUPPORTS_TRITON, "triton")
    @parametrize("compile_mode", ["none", "eager", "compile", "compile_dynamic_shape"])
    @parametrize("combine_mode", ["pointwise", "generic"])
    @parametrize("reverse", [False, True])
    @parametrize("autograd", [False, True])
    # Skipping the combination of combine_mode=pointwise and device=cpu
    # as the current implementation of pointwise does only support CUDA device
    # Skipping the combination of combine_mode=pointwise and compile_mode=compile_dynamic_shape
    # as the current implementation does not support lifted arguments
    @decorateIf(
        unittest.skip,
        lambda params: (
            params["combine_mode"] == "pointwise"
            and (
                params["device"] == "cpu"
                or params["compile_mode"] == "compile_dynamic_shape"
            )
        ),
    )
    def test_associative_scan_binary_operator(
        self, device, compile_mode, combine_mode, reverse, autograd
    ):
        state_dim = 20
        timesteps = 10
        projected_inputs = torch.randn(
            timesteps, state_dim, device=device, requires_grad=autograd
        )
        A = torch.randn(state_dim, device=device, requires_grad=autograd)
        elements = (A.repeat((timesteps, 1)), projected_inputs)

        kwargs = {
            "dim": 0,
            "reverse": reverse,
            "compile_mode": compile_mode,
            "combine_fn": get_scan_combine_fn("s5_operator", True),
            "combine_mode": combine_mode,
        }
        kwargs_fake = self._prepare_fake_kwargs(kwargs)
        self._run_test(
            model=AssociativeScanModels.CombineFn(**kwargs),
            model_fake=AssociativeScanModels.CombineFn(**kwargs_fake),
            inputs=elements,
            autograd_param=None if not autograd else elements,
        )

    @skipCUDAIf(not PLATFORM_SUPPORTS_TRITON, "triton")
    @parametrize("compile_mode", ["none", "eager", "compile", "compile_dynamic_shape"])
    @parametrize("reverse", [False, True])
    @parametrize("partial_grad", [False, True])
    @parametrize("coupling", ["linear_recurrence", "quaternion"])
    def test_associative_scan_coupled_grads(
        self, device, compile_mode, reverse, partial_grad, coupling
    ):
        # The linear recurrence of https://github.com/pytorch/pytorch/issues/172568
        def affine_compose(left, right):
            a_l, b_l = left
            a_r, b_r = right
            return a_l * a_r, b_r + a_r * b_l

        def quaternion_mul(left, right):
            w1, x1, y1, z1 = left
            w2, x2, y2, z2 = right
            return (
                w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            )

        combine_fn, num_leaves, used_outputs = {
            "linear_recurrence": (affine_compose, 2, [1]),
            "quaternion": (quaternion_mul, 4, [0, 1, 2, 3]),
        }[coupling]

        xs = tuple(
            (torch.rand(7, 3, device=device, dtype=torch.double) + 0.5).requires_grad_(
                ind < num_leaves - 1 or not partial_grad
            )
            for ind in range(num_leaves)
        )

        scan_fct = AssociativeScanModels.get_scan_fct(compile_mode, "pointwise")
        ys = scan_fct(combine_fn, xs, 0, reverse)
        ys_exp = _fake_associative_scan(combine_fn, xs, 0, reverse)
        self.assertEqual(ys, ys_exp)

        expected_grads = self._check_autograd(
            [ys[ind] for ind in used_outputs],
            [ys_exp[ind] for ind in used_outputs],
            xs,
        )
        self.assertTrue(all(g.abs().max() > 1e-3 for g in expected_grads))

        # gradcheck is slow, so it only runs for one variant
        if compile_mode == "none" and not reverse and not TEST_WITH_TORCHDYNAMO:
            self.assertTrue(
                torch.autograd.gradcheck(
                    lambda *leaves: scan_fct(combine_fn, leaves, 0, reverse),
                    xs,
                    fast_mode=True,
                )
            )

    @skipCUDAIf(not PLATFORM_SUPPORTS_TRITON, "triton")
    @parametrize("compile_mode", ["none", "eager", "compile", "compile_dynamic_shape"])
    @parametrize("reverse", [False, True])
    @parametrize(
        "leaves",
        [
            "unequal",
            "decay_input",
            "decay_state",
            "decay_no_grad",
            "state_no_grad",
            "dim",
            "shared",
            "nested",
            "select",
            "unflatten",
            "slice",
            "xs_slice",
            "state_slice",
            "dtype",
            "real_complex",
            "complex_states",
        ],
    )
    def test_associative_scan_leaf_dependencies_grads(
        self, device, compile_mode, reverse, leaves
    ):
        def uncoupled(left, right):
            return left[0] * right[0], left[1] + right[1]

        def affine_decay_input(left, right):
            return left[0] * right[0], right[1] + right[0] * left[1]

        def affine_decay_state(left, right):
            return left[0] * right[0], left[0] * right[1] + left[1]

        def shared_decay(left, right):
            a, b, c = left
            a2, b2, c2 = right
            return a * a2, b2 + a2 * b, c2 + a2 * c

        # Products of the matrices [[p, q, s], [0, r, w], [0, 0, z]]
        def upper_triangular(left, right):
            p, q, s, r, w, z = left
            p2, q2, s2, r2, w2, z2 = right
            return (
                p * p2,
                p * q2 + q * r2,
                p * s2 + q * w2 + s * z2,
                r * r2,
                r * w2 + w * z2,
                z * z2,
            )

        def select_decay_state(left, right):
            return left[0] * right[0], left[0][..., 0, :] * right[1] + left[1]

        def unflatten_decay_state(left, right):
            a, b = left
            a2, b2 = right
            return a * a2, a.unflatten(-1, (4, 3)) * b2 + b

        def slice_decay_state(left, right):
            return left[0] * right[0], left[0][..., :1, :] * right[1] + left[1]

        def xs_slice(left, right):
            return (left[0] * right[0][..., :1, :],)

        def state_slice(left, right):
            return (left[0][..., :1, :] * right[0],)

        def real(x):
            return (x + x.conj_physical()) * 0.5

        def complex_states(left, right):
            a, u, w = left
            a2, u2, w2 = right
            return a * a2, real(u) * u2, real(w) * u2 + a * w2

        one, row, mat = (1, 1), (1, 3), (4, 3)
        combine_fn, shapes, no_grad = {
            "unequal": (uncoupled, [(4,), (3,)], []),
            "decay_input": (affine_decay_input, [row, mat], []),
            "decay_state": (affine_decay_state, [row, mat], []),
            "decay_no_grad": (affine_decay_state, [row, mat], [0]),
            "state_no_grad": (affine_decay_state, [row, mat], [1]),
            "dim": (affine_decay_state, [row, mat], []),
            "shared": (shared_decay, [row, mat, (5, 3)], []),
            "nested": (upper_triangular, [one, row, mat, one, row, one], []),
            "select": (select_decay_state, [mat, (3,)], []),
            "unflatten": (unflatten_decay_state, [(12,), mat], []),
            "slice": (slice_decay_state, [mat, mat], []),
            "xs_slice": (xs_slice, [mat], []),
            "state_slice": (state_slice, [mat], []),
            "dtype": (affine_decay_input, [mat, mat], []),
            "real_complex": (uncoupled, [mat, mat], [1]),
            "complex_states": (complex_states, [row, mat, mat], [1, 2]),
        }[leaves]
        dtypes = {
            "dtype": [torch.float, torch.double],
            "real_complex": [torch.double, torch.cdouble],
            "complex_states": [torch.double, torch.cdouble, torch.cdouble],
        }.get(leaves, [torch.double] * len(shapes))
        dim = 1 if leaves == "dim" else 0

        xs = tuple(
            torch.rand(*shape[:dim], 6, *shape[dim:], device=device, dtype=dtype) + 0.5
            for shape, dtype in zip(shapes, dtypes)
        )
        for ind, x in enumerate(xs):
            x.requires_grad_(ind not in no_grad)

        scan_fct = AssociativeScanModels.get_scan_fct(compile_mode, "pointwise")
        ys = scan_fct(combine_fn, xs, dim, reverse)
        ys_exp = _fake_associative_scan(combine_fn, xs, dim, reverse)
        self.assertEqual(ys, ys_exp)

        used = [ind for ind, y in enumerate(ys_exp) if y.requires_grad]
        expected_grads = self._check_autograd(
            [ys[ind] for ind in used], [ys_exp[ind] for ind in used], xs
        )
        self.assertTrue(all(g.abs().max() > 1e-3 for g in expected_grads))

        if (
            compile_mode == "none"
            and not reverse
            and not TEST_WITH_TORCHDYNAMO
            and all(dtype == torch.double for dtype in dtypes)
        ):
            self.assertTrue(
                torch.autograd.gradcheck(
                    lambda *ls: scan_fct(combine_fn, ls, dim, reverse),
                    xs,
                    fast_mode=True,
                )
            )

    @skipCUDAIf(not PLATFORM_SUPPORTS_TRITON, "triton")
    def test_associative_scan_pointwise_dependent_leaves_vmap_grads(self, device):
        def affine(left, right):
            (a_l, b_l), (a_r, b_r) = left, right
            return a_l * a_r, b_r + a_r * b_l

        def keep_y(a, b):
            return associative_scan(affine, (a, b), 0, combine_mode="pointwise")[1]

        a = torch.rand(2, 7, 3, device=device, dtype=torch.double) + 0.5
        b = torch.rand(2, 7, 3, device=device, dtype=torch.double) + 0.5
        xs = (a.requires_grad_(), b.requires_grad_())

        y = torch.vmap(keep_y)(*xs)
        y_exp = torch.stack(
            [_fake_associative_scan(affine, (a[i], b[i]), 0)[1] for i in range(2)]
        )
        self.assertEqual(y, y_exp)
        expected_grads = self._check_autograd(y, y_exp, xs)
        self.assertTrue(all(g.abs().max() > 1e-3 for g in expected_grads))

    # torch.func.grad does not support HOPs yet
    @unittest.expectedFailure
    @skipCUDAIf(not PLATFORM_SUPPORTS_TRITON, "triton")
    def test_associative_scan_pointwise_func_grad(self, device):
        def affine(left, right):
            (a_l, b_l), (a_r, b_r) = left, right
            return a_l * a_r, b_r + a_r * b_l

        w = torch.rand(7, 3, device=device, dtype=torch.double) + 0.5

        def loss(a, b):
            y = associative_scan(affine, (a, b), 0, combine_mode="pointwise")[1]
            return (y * w).sum()

        def loss_exp(a, b):
            return (_fake_associative_scan(affine, (a, b), 0)[1] * w).sum()

        args = tuple(
            torch.rand(7, 3, device=device, dtype=torch.double) + 0.5 for _ in range(2)
        )
        grads = torch.func.grad(loss, argnums=(0, 1))(*args)
        self.assertEqual(grads, torch.func.grad(loss_exp, argnums=(0, 1))(*args))

    @onlyAccelerator
    def test_associative_scan_leaves_on_different_devices_grads(self, device):
        def uncoupled(left, right):
            return left[0] * right[0], left[1] + right[1]

        xs = (
            (torch.rand(6, 4, dtype=torch.double) + 0.5).requires_grad_(),
            torch.rand(6, 4, device=device, dtype=torch.double).requires_grad_(),
        )
        ys = associative_scan(uncoupled, xs, 0, combine_mode="pointwise")
        ys_exp = _fake_associative_scan(uncoupled, xs, 0)
        self.assertEqual(ys, ys_exp)
        self._check_autograd(list(ys), list(ys_exp), xs)

    @skipCUDAIf(not PLATFORM_SUPPORTS_TRITON, "triton")
    @parametrize("compile_mode", ["none", "eager", "compile", "compile_dynamic_shape"])
    @parametrize("reverse", [False, True])
    def test_associative_scan_different_input_size(self, device, compile_mode, reverse):
        batch = 5
        hidden_dim = 3
        length = 10
        dstate = 7

        deltaA = torch.randn(
            (batch, hidden_dim, length, dstate), requires_grad=True, device=device
        )
        deltaB_u = torch.randn(
            (batch, hidden_dim, length, dstate), requires_grad=True, device=device
        )
        C = torch.randn((batch, dstate, length), requires_grad=True, device=device)
        x = torch.randn(
            (batch, hidden_dim, length, dstate), requires_grad=True, device=device
        )
        y = torch.randn((batch, hidden_dim, length), requires_grad=True, device=device)
        elements = (x, deltaA, deltaB_u, C, y)

        kwargs = {
            "dim": 2,
            "reverse": reverse,
            "compile_mode": compile_mode,
            "combine_fn": get_scan_combine_fn("different_input_size_operator", True),
            "combine_mode": "generic",
        }
        kwargs_fake = self._prepare_fake_kwargs(kwargs)
        self._run_test(
            model=AssociativeScanModels.CombineFn(**kwargs),
            model_fake=AssociativeScanModels.CombineFn(**kwargs_fake),
            inputs=elements,
        )

    @onlyAccelerator
    @skipCUDAIf(not PLATFORM_SUPPORTS_TRITON, "triton")
    def test_associative_scan_different_input_size_wrong_dim(self, device):
        batch = 5
        hidden_dim = 3
        length = 10
        dstate = 7

        deltaA = torch.randn((batch, hidden_dim, length, dstate), device=device)
        deltaB_u = torch.randn((batch, hidden_dim, length, dstate), device=device)
        C = torch.randn((batch, dstate, length), device=device)
        x = torch.randn((batch, hidden_dim, length, dstate), device=device)
        y = torch.randn((batch, hidden_dim, length, dstate), device=device)
        elements = (x, deltaA, deltaB_u, C, y)

        with self.assertRaisesRegex(
            ValueError,
            "All xs leaves must have at least 'dim \\+ 1' dimensions",
        ):
            associative_scan(
                get_scan_combine_fn("different_input_size_operator", True),
                elements,
                3,
                combine_mode="pointwise",
            )

    @skipCUDAIf(not PLATFORM_SUPPORTS_TRITON, "triton")
    @parametrize("compile_mode", ["none", "eager", "compile", "compile_dynamic_shape"])
    @parametrize("combine_mode", ["pointwise", "generic"])
    @parametrize("reverse", [False, True])
    @parametrize("autograd", [False, True])
    # Skipping the combine_mode=pointwise
    # as the current implementation of associative_scan lowering
    # does not support lifted arguments
    @decorateIf(
        unittest.skip,
        lambda params: (params["combine_mode"] == "pointwise"),
    )
    def test_associative_scan_freevars_simple(
        self, device, compile_mode, combine_mode, reverse, autograd
    ):
        H = torch.rand(2, device=device, requires_grad=autograd)

        def fct_freevars1(x: torch.Tensor, y: torch.Tensor):
            return x * H + y * 2

        def fct_freevars2(x: torch.Tensor, y: torch.Tensor):
            return x * H + y * H

        H1 = torch.rand(1, device=device, requires_grad=autograd)
        H2 = torch.rand(1, device=device, requires_grad=autograd)

        def fct_freevars3(x: torch.Tensor, y: torch.Tensor):
            return x * H1 + y * H2

        inp = torch.randn(3, 2, 2, device=device, requires_grad=autograd)

        for fct, param in [
            (fct_freevars1, (H,)),
            (fct_freevars2, (H,)),
            (fct_freevars3, (H1, H2)),
        ]:
            kwargs = {
                "dim": 0,
                "reverse": reverse,
                "compile_mode": compile_mode,
                "combine_fn": fct,
                "combine_mode": combine_mode,
            }
            kwargs_fake = self._prepare_fake_kwargs(kwargs)
            self._run_test(
                model=AssociativeScanModels.CombineFn(**kwargs),
                model_fake=AssociativeScanModels.CombineFn(**kwargs_fake),
                inputs=inp,
                autograd_param=None if not autograd else (inp, *param),
            )

    @skipCUDAIf(not PLATFORM_SUPPORTS_TRITON, "triton")
    @parametrize("compile_mode", ["none", "eager", "compile", "compile_dynamic_shape"])
    @parametrize("combine_mode", ["pointwise", "generic"])
    @parametrize("reverse", [False, True])
    @parametrize("autograd", [False, True])
    # Skipping the combine_mode=pointwise
    # as the current implementation of associative_scan lowering
    # does not support lifted arguments
    @decorateIf(
        unittest.skip,
        lambda params: (params["combine_mode"] == "pointwise"),
    )
    def test_associative_scan_freevars_nested(
        self, device, compile_mode, combine_mode, reverse, autograd
    ):
        H1 = torch.rand(4, 5, device=device, requires_grad=autograd)
        H2 = torch.rand(4, 1, device=device, requires_grad=autograd)

        def fct_nested_outside(x: torch.Tensor, y: torch.Tensor):
            def inner(xi):
                return xi * H2

            ret = inner(y)
            return x + ret * H1

        def fct_nested_outside_fake(x: torch.Tensor, y: torch.Tensor):
            def inner(xi):
                return xi * H2

            ret = inner(y)
            return x + ret * H1

        # TODO: Using random tensors in the `combine_fn` triggers the vmap randomness error:
        # RuntimeError: vmap: called random operation while in randomness error mode.
        # Please either use the 'same' or 'different' randomness flags on vmap or perform the randomness operation out of vmap
        def fct_nested_inside(x: torch.Tensor, y: torch.Tensor):
            H2_i = torch.ones(4, 1, device=device) * 42

            def inner(xi):
                return xi * H2_i

            ret = inner(y)
            return x + ret * H1

        def fct_nested_inside_fake(x: torch.Tensor, y: torch.Tensor):
            H2_i = torch.ones(4, 1, device=device) * 42

            def inner(xi):
                return xi * H2_i

            ret = inner(y)
            return x + ret * H1

        inp = torch.randn(3, 4, 5, device=device, requires_grad=autograd)

        for fct, fct_fake, param in [
            (fct_nested_outside, fct_nested_outside_fake, (H1, H2)),
            (fct_nested_inside, fct_nested_inside_fake, ()),
        ]:
            kwargs = {
                "dim": 0,
                "reverse": reverse,
                "compile_mode": compile_mode,
                "combine_fn": fct,
                "combine_mode": combine_mode,
            }
            kwargs_fake = self._prepare_fake_kwargs(kwargs)
            kwargs_fake["combine_fn"] = fct_fake
            self._run_test(
                model=AssociativeScanModels.CombineFn(**kwargs),
                model_fake=AssociativeScanModels.CombineFn(**kwargs_fake),
                inputs=inp,
                autograd_param=None if not autograd else (inp, *param),
            )

    @skipCUDAIf(not PLATFORM_SUPPORTS_TRITON, "triton")
    @parametrize("compile_mode", ["none", "eager", "compile", "compile_dynamic_shape"])
    @parametrize("combine_mode", ["pointwise", "generic"])
    @parametrize("reverse", [False, True])
    @parametrize("autograd", [False, True])
    # Skipping the combine_mode=pointwise
    # as the current implementation of associative_scan lowering
    # does not support lifted arguments
    @decorateIf(
        unittest.skip,
        lambda params: (params["combine_mode"] == "pointwise"),
    )
    def test_associative_scan_freevars_fct(
        self, device, compile_mode, combine_mode, reverse, autograd
    ):
        def additional_fct_no_add_inp(x, y):
            return x * y

        def fct_nested_outside(x: torch.Tensor, y: torch.Tensor):
            ret = additional_fct_no_add_inp(y, y)
            return x + ret

        inp = torch.randn(3, 4, 5, device=device, requires_grad=autograd)

        kwargs = {
            "dim": 0,
            "reverse": reverse,
            "compile_mode": compile_mode,
            "combine_fn": fct_nested_outside,
            "combine_mode": combine_mode,
        }
        kwargs_fake = self._prepare_fake_kwargs(kwargs)
        self._run_test(
            model=AssociativeScanModels.CombineFn(**kwargs),
            model_fake=AssociativeScanModels.CombineFn(**kwargs_fake),
            inputs=inp,
            autograd_param=None if not autograd else (inp,),
        )

    @skipCUDAIf(not PLATFORM_SUPPORTS_TRITON, "triton")
    @parametrize("compile_mode", ["none", "eager", "compile", "compile_dynamic_shape"])
    @parametrize("reverse", [False, True])
    @parametrize("autograd", [False, True])
    def test_associative_scan_freevars_fct_generic(
        self, device, compile_mode, reverse, autograd
    ):
        def additional_fct_no_add_inp(x, y):
            return x * y

        def fct_nested_outside(x: torch.Tensor, y: torch.Tensor):
            ret = associative_scan(
                additional_fct_no_add_inp, y, 1, combine_mode="generic"
            )
            return x + ret

        def fct_nested_outside_fake(x: torch.Tensor, y: torch.Tensor):
            ret = _fake_associative_scan(additional_fct_no_add_inp, y, 1)
            return x + ret

        inp = torch.randn(3, 4, 5, device=device, requires_grad=autograd)

        kwargs = {
            "dim": 0,
            "reverse": reverse,
            "compile_mode": compile_mode,
            "combine_fn": fct_nested_outside,
            "combine_mode": "generic",
        }
        kwargs_fake = self._prepare_fake_kwargs(kwargs)
        kwargs_fake["combine_fn"] = fct_nested_outside_fake
        self._run_test(
            model=AssociativeScanModels.CombineFn(**kwargs),
            model_fake=AssociativeScanModels.CombineFn(**kwargs_fake),
            inputs=inp,
            autograd_param=None if not autograd else (inp,),
        )

    @skipCUDAIf(not PLATFORM_SUPPORTS_TRITON, "triton")
    @parametrize("compile_mode", ["none", "eager", "compile", "compile_dynamic_shape"])
    @parametrize("combine_mode", ["pointwise", "generic"])
    @parametrize("reverse", [False, True])
    @parametrize("autograd", [False, True])
    # Skipping the combine_mode=pointwise
    # as the current implementation of associative_scan lowering
    # does not support lifted arguments
    @decorateIf(
        unittest.skip,
        lambda params: (params["combine_mode"] == "pointwise"),
    )
    def test_associative_scan_freevars_shape_check(
        self, device, compile_mode, combine_mode, reverse, autograd
    ):
        H = torch.eye(2, device=device, requires_grad=True)

        def fct_freevars(x: torch.Tensor, y: torch.Tensor):
            return x @ H + y

        inp = torch.randn(2, 2, 3, device=device, requires_grad=True)

        kwargs = {
            "dim": 2,
            "reverse": reverse,
            "compile_mode": compile_mode,
            "combine_fn": fct_freevars,
            "combine_mode": combine_mode,
        }
        kwargs_fake = self._prepare_fake_kwargs(kwargs)
        self._run_test(
            model=AssociativeScanModels.CombineFn(**kwargs),
            model_fake=AssociativeScanModels.CombineFn(**kwargs_fake),
            inputs=inp,
            autograd_param=None if not autograd else (inp,),
        )

    @skipCUDAIf(not PLATFORM_SUPPORTS_TRITON, "triton")
    @parametrize("compile_mode", ["none", "eager", "compile", "compile_dynamic_shape"])
    @parametrize("reverse", [False, True])
    @parametrize("combine_mode", ["pointwise", "generic"])
    @parametrize("autograd", [False, True])
    # Skipping the combine_mode=pointwise
    # as the current implementation of associative_scan lowering
    # does not support lifted arguments
    @decorateIf(
        unittest.skip,
        lambda params: (params["combine_mode"] == "pointwise"),
    )
    def test_associative_scan_freevars_pytree(
        self, device, compile_mode, combine_mode, reverse, autograd
    ):
        xf = torch.randn(2, 2, device=device, requires_grad=autograd)
        yf = torch.randn(2, 2, device=device, requires_grad=autograd)
        zf = torch.randn(2, 2, device=device, requires_grad=autograd)
        inpf = {"i": xf, "j": ([yf], [{"o": zf}])}

        def fct_pointwise(x, y):
            return {
                "i": (x["i"] * y["i"]) + inpf["i"],
                "j": (
                    [(x["j"][0][0] * y["j"][0][0]) + inpf["j"][0][0]],
                    [
                        {
                            "o": (x["j"][1][0]["o"] + y["j"][1][0]["o"])
                            + inpf["j"][1][0]["o"]
                        }
                    ],
                ),
            }

        x = torch.randn(3, 2, 2, device=device, requires_grad=autograd)
        y = torch.randn(3, 2, 2, device=device, requires_grad=autograd)
        z = torch.randn(3, 2, 2, device=device, requires_grad=autograd)
        inp = {"i": x, "j": ([y], [{"o": z}])}

        kwargs = {
            "dim": 0,
            "reverse": reverse,
            "compile_mode": compile_mode,
            "combine_fn": fct_pointwise,
            "combine_mode": combine_mode,
        }
        kwargs_fake = self._prepare_fake_kwargs(kwargs)
        self._run_test(
            model=AssociativeScanModels.CombineFn(**kwargs),
            model_fake=AssociativeScanModels.CombineFn(**kwargs_fake),
            inputs=inp,
            autograd_param=None if not autograd else (*pytree.tree_leaves(inp),),
        )

    @skipCUDAIf(not PLATFORM_SUPPORTS_TRITON, "triton")
    @parametrize("combine_mode", ["pointwise", "generic"])
    @parametrize("compile_mode", ["none", "eager", "compile", "compile_dynamic_shape"])
    @parametrize("reverse", [False, True])
    # Skipping the combination of combine_mode=pointwise and device=cpu
    # as the current implementation of pointwise does only support CUDA device
    # Skipping the combination of combine_mode=pointwise and compile_mode=compile_dynamic_shape
    # as the current implementation does not support lifted arguments
    @decorateIf(
        unittest.skip,
        lambda params: (
            params["combine_mode"] == "pointwise"
            and (
                params["device"] == "cpu"
                or params["compile_mode"] == "compile_dynamic_shape"
            )
        ),
    )
    def test_associative_scan_partial_grad(
        self, device, combine_mode, compile_mode, reverse
    ):
        import random

        n_params = 6
        autograds = []
        autograds.append([True, True, True, True, True, True])
        autograds.append([False, False, False, False, False, False])
        autograds.append([False, True, False, False, False, False])
        for _ in range(5):
            autograds.append([bool(random.randint(0, 1)) for _ in range(n_params)])

        def mul2(x, y):
            return (*[xv * yv for xv, yv in zip(x, y)],)

        for a_grads in autograds:
            inp = tuple(
                [
                    torch.randn(10, 3, 2, device=device, requires_grad=a_grads[n])
                    for n in range(n_params)
                ]
            )

            kwargs = {
                "dim": 0,
                "reverse": reverse,
                "compile_mode": compile_mode,
                "combine_fn": mul2,
                "combine_mode": combine_mode,
            }
            kwargs_fake = self._prepare_fake_kwargs(kwargs)
            self._run_test(
                model=AssociativeScanModels.CombineFn(**kwargs),
                model_fake=AssociativeScanModels.CombineFn(**kwargs_fake),
                inputs=inp,
                autograd_param=inp,
            )

    @skipCUDAIf(not PLATFORM_SUPPORTS_TRITON, "triton")
    @parametrize("combine_mode", ["pointwise", "generic"])
    @parametrize("compile_mode", ["none", "eager", "compile", "compile_dynamic_shape"])
    @parametrize("reverse", [False, True])
    # Skipping the combination of combine_mode=pointwise and device=cpu
    # as the current implementation of pointwise does only support CUDA device
    # Skipping the combination of combine_mode=pointwise and compile_mode=compile_dynamic_shape
    # as the current implementation does not support lifted arguments
    @decorateIf(
        unittest.skip,
        lambda params: (
            params["combine_mode"] == "pointwise"
            and (
                params["device"] == "cpu"
                or params["compile_mode"] == "compile_dynamic_shape"
            )
        ),
    )
    def test_associative_scan_partial_grad_no_grad(
        self, device, combine_mode, compile_mode, reverse
    ):
        def mul_single_nograd(x, y):
            xy1 = x[0] * y[0]
            with torch.no_grad():
                xy2 = x[1] * y[1]
            return xy1, xy2

        inp = tuple(
            [torch.randn(10, 3, 2, device=device, requires_grad=True) for n in range(2)]
        )

        kwargs = {
            "dim": 0,
            "reverse": reverse,
            "compile_mode": compile_mode,
            "combine_fn": mul_single_nograd,
            "combine_mode": combine_mode,
        }
        kwargs_fake = self._prepare_fake_kwargs(kwargs)
        self._run_test(
            model=AssociativeScanModels.CombineFn(**kwargs),
            model_fake=AssociativeScanModels.CombineFn(**kwargs_fake),
            inputs=inp,
            autograd_param=inp[0:1],
        )

    @onlyAccelerator
    @skipCUDAIf(not PLATFORM_SUPPORTS_TRITON, "triton")
    def test_associative_scan_combine_fn_wrong_meta_in_combine_fn(self, device):
        B, N, C, H, W = 3, 3, 2, 3, 3
        x = torch.randn(B, N, C, H, W, device=device)

        def fct_wrong_dtype(x, y):
            return (x + y).to(torch.int64)

        def fct_wrong_device(x, y):
            return (x + y).to("cpu")

        def fct_wrong_stride(x, y):
            return (x + y).to(memory_format=torch.channels_last)

        for fct in [fct_wrong_dtype, fct_wrong_device, fct_wrong_stride]:
            with self.assertRaisesRegex(
                torch._dynamo.exc.UncapturedHigherOrderOpError,
                "Expected initial_xs and combine_fn_output to have same metadata.*",
            ):
                associative_scan(fct, x, 0)

    @onlyAccelerator
    @skipCUDAIf(not PLATFORM_SUPPORTS_TRITON, "triton")
    def test_associative_scan_non_pointwise(self, device):
        x = torch.randn(3, 10, 2, device=device)
        with self.assertRaisesRegex(
            # Should be:
            RuntimeError,
            r"For combine_mode='pointwise', the combine_fn needs to be pointwise",
        ):
            associative_scan(
                get_scan_combine_fn("non_pointwise", True),
                x,
                0,
                combine_mode="pointwise",
            )

    @onlyAccelerator
    @skipCUDAIf(not PLATFORM_SUPPORTS_TRITON, "triton")
    def test_associative_scan_pointwise_multiple_additional_inputs_autograd(
        self, device
    ):
        H1 = torch.rand(2, device=device, requires_grad=False)
        H2 = torch.rand(2, device=device, requires_grad=False)

        # Multiplicative body so bwys is non-unit: this is what exercises the
        # bwys-alignment (torch.cat([bwys[1:], ones])) in the reversed backward scan.
        # A purely additive body degenerates bwys to all-ones and hides alignment bugs.
        # Multiplication by the constant freevars keeps combine_fn associative.
        def combine_fn(x, y):
            return x * y * H1 * H2

        xs = torch.randn(4, 2, device=device, requires_grad=True)
        result = associative_scan(combine_fn, xs, dim=0, combine_mode="pointwise")
        result_ref = _fake_associative_scan(combine_fn, xs, dim=0)
        self.assertEqual(result, result_ref)

        grads = torch.autograd.grad(result.sum(), xs)
        grads_ref = torch.autograd.grad(result_ref.sum(), xs)
        self.assertEqual(grads, grads_ref)

    @skipCUDAIf(not PLATFORM_SUPPORTS_TRITON, "triton")
    @parametrize("compile_mode", ["none", "eager", "compile", "compile_dynamic_shape"])
    @parametrize("xs_requires_grad", [False, True])
    def test_associative_scan_pointwise_additional_input_requires_grad(
        self, device, compile_mode, xs_requires_grad
    ):
        H = torch.rand(2, device=device, requires_grad=True)

        def combine_fn(x, y):
            return x + y + H

        xs = torch.randn(4, 2, device=device, requires_grad=xs_requires_grad)
        scan_fct = AssociativeScanModels.get_scan_fct(compile_mode, "pointwise")
        result = scan_fct(combine_fn, xs, 0, False)
        result_exp = _fake_associative_scan(combine_fn, xs, 0)
        self.assertEqual(result, result_exp)
        self._check_autograd(result, result_exp, (xs, H))

    @onlyAccelerator
    def test_associative_scan_input_mutation(self, device):
        def fct_input_mutation(x, y):
            x.add_(1)
            return x + y

        x = torch.randn(3, 2, 2, device=device)

        with self.assertRaisesRegex(
            # Should be
            # torch._dynamo.exc.Unsupported,
            # "Encountered aliasing during higher order op tracing for HOP.*"
            torch._dynamo.exc.UncapturedHigherOrderOpError,
            r"Higher Order Operator: torch\.ops\.higher_order\.associative_scan",
        ):
            associative_scan(fct_input_mutation, x, 0)

    @onlyAccelerator
    def test_associative_scan_input_output_alias(self, device):
        def fct_input_output_alias(x, y):
            return x[0], x[1] + y[1]

        x = torch.randn(3, 2, 2, device=device)
        y = torch.randn(3, 2, 2, device=device)
        inp = (x, y)

        with self.assertRaisesRegex(
            # Should be
            # torch._dynamo.exc.Unsupported,
            # "Encountered aliasing during higher order op tracing for HOP.*"
            torch._dynamo.exc.UncapturedHigherOrderOpError,
            r"Higher Order Operator: torch\.ops\.higher_order\.associative_scan",
        ):
            associative_scan(fct_input_output_alias, inp, 0)

    @onlyAccelerator
    @skipCUDAIf(not PLATFORM_SUPPORTS_TRITON, "triton")
    def test_associative_scan_output_output_alias(self, device):
        def fct_output_output_alias(x, y):
            c = x[0] + y[1]
            return c, c

        x = torch.randn(3, 2, 2, device=device)
        y = torch.randn(3, 2, 2, device=device)
        inp = (x, y)

        with self.assertRaisesRegex(
            # Should be
            # torch._dynamo.exc.Unsupported,
            # "Encountered aliasing during higher order op tracing for HOP.*"
            torch._dynamo.exc.UncapturedHigherOrderOpError,
            r"Higher Order Operator: torch\.ops\.higher_order\.associative_scan",
        ):
            associative_scan(fct_output_output_alias, inp, 0)

    @onlyAccelerator
    @parametrize("combine_mode", ["generic", "pointwise"])
    def test_associative_scan_in_vmap_simple(self, device, combine_mode):
        x = torch.randn(3, 4, 2, device=device)

        def combine_fn(a, b):
            return a + b

        def fn(x):
            def inner_fn(xi):
                return associative_scan(
                    combine_fn, xi, dim=0, combine_mode=combine_mode
                )

            return torch.vmap(inner_fn, in_dims=0)(x)

        out = fn(x)
        exp = torch.stack(
            [_fake_associative_scan(combine_fn, x[i], dim=0) for i in range(x.shape[0])]
        )
        self.assertEqual(out, exp)
        # See Note [associative_scan vmap coverage].
        if combine_mode == "generic":
            self.assertEqual(torch.compile(fn)(x), exp)

    @onlyAccelerator
    @parametrize("combine_mode", ["generic", "pointwise"])
    def test_associative_scan_in_vmap_autograd(self, device, combine_mode):
        # The stack's motivation is an efficient backward, so exercise autograd
        # through vmap(associative_scan(...)): compare grads against the fake
        # reference and run a full gradcheck in double precision.
        def combine_fn(a, b):
            return a + b

        def fn(x):
            def inner_fn(xi):
                return associative_scan(
                    combine_fn, xi, dim=0, combine_mode=combine_mode
                )

            return torch.vmap(inner_fn, in_dims=0)(x)

        x = torch.randn(3, 4, 2, device=device, requires_grad=True)
        (grad,) = torch.autograd.grad(fn(x).sum(), x)
        x_ref = x.detach().clone().requires_grad_(True)
        exp = torch.stack(
            [
                _fake_associative_scan(combine_fn, x_ref[i], dim=0)
                for i in range(x_ref.shape[0])
            ]
        )
        (grad_exp,) = torch.autograd.grad(exp.sum(), x_ref)
        self.assertEqual(grad, grad_exp)

        xd = torch.randn(2, 3, 2, dtype=torch.double, device=device, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(fn, (xd,)))

    @onlyAccelerator
    @parametrize("combine_mode", ["generic", "pointwise"])
    def test_associative_scan_in_vmap_pytree(self, device, combine_mode):
        xs = {
            "a": torch.randn(3, 5, 2, device=device),
            "b": torch.randn(3, 5, 2, device=device),
        }

        def combine_fn(l, r):
            return {"a": l["a"] + r["a"], "b": l["b"] * r["b"]}

        def fn(a, b):
            def inner_fn(a, b):
                return associative_scan(
                    combine_fn, {"a": a, "b": b}, dim=0, combine_mode=combine_mode
                )

            return torch.vmap(inner_fn, in_dims=(0, 0))(a, b)

        out = fn(xs["a"], xs["b"])
        exp = {
            k: torch.stack(
                [
                    _fake_associative_scan(
                        combine_fn,
                        {"a": xs["a"][i], "b": xs["b"][i]},
                        dim=0,
                    )[k]
                    for i in range(xs["a"].shape[0])
                ]
            )
            for k in ("a", "b")
        }
        self.assertEqual(out, exp)
        if combine_mode == "generic":
            self.assertEqual(torch.compile(fn)(xs["a"], xs["b"]), exp)

    @onlyAccelerator
    @parametrize("combine_mode", ["generic", "pointwise"])
    def test_associative_scan_in_vmap_reverse(self, device, combine_mode):
        x = torch.randn(3, 4, 2, device=device)

        def combine_fn(a, b):
            return a * b

        def fn(x):
            def inner_fn(xi):
                return associative_scan(
                    combine_fn, xi, dim=0, reverse=True, combine_mode=combine_mode
                )

            return torch.vmap(inner_fn, in_dims=0)(x)

        out = fn(x)
        exp = torch.stack(
            [
                _fake_associative_scan(combine_fn, x[i], dim=0, reverse=True)
                for i in range(x.shape[0])
            ]
        )
        self.assertEqual(out, exp)
        if combine_mode == "generic":
            self.assertEqual(torch.compile(fn)(x), exp)

    @onlyAccelerator
    @parametrize("combine_mode", ["generic", "pointwise"])
    def test_associative_scan_in_vmap_nested(self, device, combine_mode):
        x = torch.randn(2, 3, 4, 2, device=device)

        def combine_fn(a, b):
            return a + b

        def fn(x):
            def inner_fn(xi):
                return associative_scan(
                    combine_fn, xi, dim=0, combine_mode=combine_mode
                )

            return torch.vmap(torch.vmap(inner_fn, in_dims=0), in_dims=0)(x)

        out = fn(x)
        exp = torch.stack(
            [
                torch.stack(
                    [
                        _fake_associative_scan(combine_fn, x[i, j], dim=0)
                        for j in range(x.shape[1])
                    ]
                )
                for i in range(x.shape[0])
            ]
        )
        self.assertEqual(out, exp)
        if combine_mode == "generic":
            self.assertEqual(torch.compile(fn)(x), exp)

    @onlyAccelerator
    @parametrize("combine_mode", ["generic", "pointwise"])
    def test_associative_scan_in_vmap_additional_inputs(self, device, combine_mode):
        x = torch.randn(3, 4, 2, device=device)
        h = torch.randn(3, 2, device=device)

        def fn(x, h):
            def inner_fn(xi, hi):
                def combine_fn(a, b):
                    return a + b + hi

                return associative_scan(
                    combine_fn, xi, dim=0, combine_mode=combine_mode
                )

            return torch.vmap(inner_fn, in_dims=(0, 0))(x, h)

        out = fn(x, h)
        exp = torch.stack(
            [
                _fake_associative_scan(lambda a, b: a + b + h[i], x[i], dim=0)
                for i in range(x.shape[0])
            ]
        )
        self.assertEqual(out, exp)
        if combine_mode == "generic":
            self.assertEqual(torch.compile(fn)(x, h), exp)

    @onlyAccelerator
    @parametrize("combine_mode", ["generic", "pointwise"])
    def test_associative_scan_in_vmap_scan_length_one(self, device, combine_mode):
        x = torch.randn(3, 1, 2, device=device)

        def combine_fn(a, b):
            return a + b

        def fn(x):
            def inner_fn(xi):
                return associative_scan(
                    combine_fn, xi, dim=0, combine_mode=combine_mode
                )

            return torch.vmap(inner_fn, in_dims=0)(x)

        out = fn(x)
        self.assertEqual(out, x)
        if combine_mode == "generic":
            self.assertEqual(torch.compile(fn)(x), x)

    @onlyAccelerator
    @skipIfTorchDynamo("don't test compile on compile")
    def test_associative_scan_in_vmap_pointwise_compile_error(self, device):
        from torch._inductor.exc import InductorError

        x = torch.randn(3, 4, 2, device=device)

        def combine_fn(a, b):
            return a + b

        def fn(x):
            def inner_fn(xi):
                return associative_scan(combine_fn, xi, dim=0, combine_mode="pointwise")

            return torch.vmap(inner_fn, in_dims=0)(x)

        with self.assertRaisesRegex(InductorError, "LoweringException"):
            torch.compile(fn)(x)

    @onlyAccelerator
    @parametrize("combine_mode", ["generic", "pointwise"])
    def test_associative_scan_in_vmap_nonzero_in_dims(self, device, combine_mode):
        x = torch.randn(4, 3, 2, device=device)

        def combine_fn(a, b):
            return a + b

        def fn(x):
            def inner_fn(xi):
                return associative_scan(
                    combine_fn, xi, dim=0, combine_mode=combine_mode
                )

            return torch.vmap(inner_fn, in_dims=1)(x)

        out = fn(x)
        exp = torch.stack(
            [
                _fake_associative_scan(combine_fn, x[:, i], dim=0)
                for i in range(x.shape[1])
            ]
        )
        self.assertEqual(out, exp)
        if combine_mode == "generic":
            self.assertEqual(torch.compile(fn)(x), exp)

    @onlyAccelerator
    @parametrize("combine_mode", ["generic", "pointwise"])
    def test_associative_scan_in_vmap_nonzero_out_dims(self, device, combine_mode):
        x = torch.randn(3, 4, 2, device=device)

        def combine_fn(a, b):
            return a + b

        def fn(x):
            def inner_fn(xi):
                return associative_scan(
                    combine_fn, xi, dim=0, combine_mode=combine_mode
                )

            return torch.vmap(inner_fn, in_dims=0, out_dims=1)(x)

        out = fn(x)
        exp = torch.stack(
            [
                _fake_associative_scan(combine_fn, x[i], dim=0)
                for i in range(x.shape[0])
            ],
            dim=1,
        )
        self.assertEqual(out, exp)
        if combine_mode == "generic":
            self.assertEqual(torch.compile(fn)(x), exp)

    @onlyAccelerator
    @parametrize("combine_mode", ["generic", "pointwise"])
    def test_associative_scan_in_vmap_unbatched_additional_inputs(
        self, device, combine_mode
    ):
        x = torch.randn(3, 4, 2, device=device)
        h = torch.randn(2, device=device)

        def fn(x, h):
            def inner_fn(xi, hi):
                def combine_fn(a, b):
                    return a + b + hi

                return associative_scan(
                    combine_fn, xi, dim=0, combine_mode=combine_mode
                )

            return torch.vmap(inner_fn, in_dims=(0, None))(x, h)

        out = fn(x, h)
        exp = torch.stack(
            [
                _fake_associative_scan(lambda a, b: a + b + h, x[i], dim=0)
                for i in range(x.shape[0])
            ]
        )
        self.assertEqual(out, exp)
        if combine_mode == "generic":
            self.assertEqual(torch.compile(fn)(x, h), exp)

    @onlyAccelerator
    @parametrize("combine_mode", ["generic", "pointwise"])
    def test_associative_scan_in_vmap_nonzero_scan_dim(self, device, combine_mode):
        # The frontend moves the scan dim to 0 (associative_scan.py movedim),
        # while the batch rule parks the batch dim on the last axis; exercise the
        # interaction with a scan dim that is neither 0 nor the batched axis.
        x = torch.randn(3, 4, 5, device=device)

        def combine_fn(a, b):
            return a + b

        def fn(x):
            def inner_fn(xi):
                return associative_scan(
                    combine_fn, xi, dim=1, combine_mode=combine_mode
                )

            return torch.vmap(inner_fn, in_dims=0)(x)

        out = fn(x)
        exp = torch.stack(
            [_fake_associative_scan(combine_fn, x[i], dim=1) for i in range(x.shape[0])]
        )
        self.assertEqual(out, exp)
        # See Note [associative_scan vmap coverage].
        if combine_mode == "generic":
            self.assertEqual(torch.compile(fn)(x), exp)

    @onlyAccelerator
    @parametrize("combine_mode", ["generic", "pointwise"])
    def test_associative_scan_in_vmap_zero_length_scan_dim(self, device, combine_mode):
        # Size-0 scan dim under vmap: the frontend short-circuits (see the size-0
        # note in associative_scan) and each batch element returns its input.
        x = torch.randn(3, 0, 2, device=device)

        def combine_fn(a, b):
            return a + b

        def fn(x):
            def inner_fn(xi):
                return associative_scan(
                    combine_fn, xi, dim=0, combine_mode=combine_mode
                )

            return torch.vmap(inner_fn, in_dims=0)(x)

        out = fn(x)
        self.assertEqual(out, x)
        # See Note [associative_scan vmap coverage].
        if combine_mode == "generic":
            self.assertEqual(torch.compile(fn)(x), x)


instantiate_parametrized_tests(AssociativeScanTests)
instantiate_device_type_tests(AssociativeScanTestsDevice, globals(), allow_xpu=True)


if __name__ == "__main__":
    run_tests()
