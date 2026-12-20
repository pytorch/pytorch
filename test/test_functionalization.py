# Owner(s): ["module: codegen"]
# ruff: noqa: F841

import pickle
import unittest
from contextlib import nullcontext

import torch
from torch._dispatch.python import (
    enable_crossref_functionalize,
    enable_python_dispatcher,
)
from torch._dynamo.testing import CompileCounterWithBackend
from torch._subclasses.functional_tensor import (
    disable_functional_mode,
    dispatch_functionalize,
    FunctionalTensor,
    FunctionalTensorMode,
)
from torch.export.decomp_utils import CustomDecompTable
from torch.fx.experimental.proxy_tensor import decompose, get_proxy_mode, make_fx
from torch.fx.passes.reinplace import reinplace
from torch.multiprocessing.reductions import StorageWeakRef
from torch.testing._internal.common_utils import (
    HardwareClassification,
    IS_WINDOWS,
    run_tests,
    skipIfTorchDynamo,
    TEST_WITH_TORCHDYNAMO,
    TestCase,
    xfail_inherited_tests,
)
from torch.testing._internal.logging_tensor import capture_logs, LoggingTensor
from torch.utils import _pytree as pytree
from torch.utils._pytree import tree_map_only


def are_aliased(x, y):
    x_storage = StorageWeakRef(x.storage())
    y_storage = StorageWeakRef(y.storage())
    return x_storage == y_storage


# We can unify testing and use functionalize() here instead
# if/when functorch moves into core.
# This is basically a crappy version of `functionalize()`.
def _functionalize(
    f, *, reapply_views: bool, crossref: bool, skip_input_mutations: bool = False
):
    def to_fun(t: torch.Tensor):
        func_t = torch._to_functional_tensor(t)
        func_t.requires_grad = t.requires_grad
        return func_t

    def wrapped(*inputs):
        ctx = nullcontext()
        if crossref:
            ctx = enable_crossref_functionalize()
        with ctx:
            inputs_functional = tree_map_only(torch.Tensor, to_fun, inputs)
            torch._enable_functionalization(reapply_views=reapply_views)
            try:
                out = f(*inputs_functional)
            finally:
                torch._disable_functionalization()
            flat_inputs = pytree.tree_leaves(inputs)
            flat_inputs_functional = pytree.tree_leaves(inputs_functional)

            for inpt, input_functional in zip(flat_inputs, flat_inputs_functional):
                torch._sync(input_functional)
                inpt_new = torch._from_functional_tensor(input_functional)
                if inpt_new is not inpt and not skip_input_mutations:
                    # Existing deficiency in functionalize():
                    # we don't correctly mutate input metadata (yet?)
                    if inpt_new.shape == inpt.shape:
                        inpt.copy_(inpt_new)
            tree_map_only(torch.Tensor, torch._sync, out)
            out_unwrapped = tree_map_only(
                torch.Tensor, torch._from_functional_tensor, out
            )
            return out_unwrapped

    return wrapped


@unittest.skipIf(
    TEST_WITH_TORCHDYNAMO, "https://github.com/pytorch/pytorch/issues/81457"
)
class TestFunctionalization(TestCase):
    hw_classification = HardwareClassification.GENERIC
    crossref = False

    def get_logs(self, func, *inpts, reapply_views=False, run_reinplace=False):
        inpts_clone = tree_map_only(torch.Tensor, torch.clone, inpts)
        traced_f = make_fx(
            _functionalize(func, reapply_views=reapply_views, crossref=self.crossref)
        )(*inpts)
        if run_reinplace:
            traced_f = reinplace(traced_f, *inpts_clone)
        return traced_f.code

    def assert_functionalization(
        self, func, *inpts, reapply_views=False, mutated_input_metadata=False
    ):
        clones1 = tree_map_only(torch.Tensor, torch.clone, inpts)
        clones2 = tree_map_only(torch.Tensor, torch.clone, inpts)
        clones3 = tree_map_only(torch.Tensor, torch.clone, inpts)

        # Compare outputs (and mutated inputs), with and without functionalization.
        out_ref = func(*inpts)
        out_functional = _functionalize(
            func, reapply_views=reapply_views, crossref=self.crossref
        )(*clones1)

        # The reinplacing pass is only valid to run with reapply_views=True.
        functional_func = make_fx(
            _functionalize(func, reapply_views=True, crossref=self.crossref)
        )(*clones2)
        reinplace_func = reinplace(functional_func, *clones2)

        # NOTE: for now, need to pass in fresh inputs here, because make_fx
        # will directly mutate the inputs that you trace with.
        # Once this is fixed we can clean this up.
        out_reinplace = reinplace_func(*clones3)

        # functionalize() deficiency: input metadata mutations aren't propagated properly,
        # so we just need to skip checks here for the tests that exercise that.
        if not mutated_input_metadata:
            flat_inpts = pytree.tree_leaves(inpts)
            flat_clones1 = pytree.tree_leaves(clones1)
            flat_clones3 = pytree.tree_leaves(clones3)
            for inpt, input_clone, input_clone3 in zip(
                flat_inpts, flat_clones1, flat_clones3
            ):
                self.assertEqual(
                    inpt, input_clone
                )  # input mutations should still occur
                self.assertEqual(inpt, input_clone3)

        # Handle tests with multi-tensor outputs
        if isinstance(out_ref, tuple):
            out_refs, out_functionals, out_reinplaces = (
                list(out_ref),
                list(out_functional),
                list(out_reinplace),
            )
        else:
            out_refs, out_functionals, out_reinplaces = (
                [out_ref],
                [out_functional],
                [out_reinplace],
            )

        for out_ref_, out_functional_, out_reinplace_ in zip(
            out_refs, out_functionals, out_reinplaces
        ):
            self.assertEqual(out_ref_, out_functional_)
            self.assertEqual(out_ref_, out_reinplace_)

    def test_save_for_backwards_segfault(self):
        inp = torch._to_functional_tensor(
            LoggingTensor(torch.randn(2, 2))
        ).requires_grad_(True)
        inp.exp()

    def test_multiple_views_of_same_base(self):
        def f(x):
            y = x.view(-1)
            z = x.view(-1)
            x.add_(1)
            # y should have been updated.
            y2 = y + 1
            # z should have been updated too.
            z2 = z + 1
            return z2

        self.assert_functionalization(f, torch.ones(4))

    def test_freeze(self):
        def f(x):
            y = x.clone()
            z = y[0]
            torch._freeze_functional_tensor(y)
            x.add_(1)
            self.assertRaises(RuntimeError, lambda: y.add_(1))
            self.assertRaises(RuntimeError, lambda: z.add_(1))
            return z

        _functionalize(f, reapply_views=True, crossref=self.crossref)(torch.ones(3, 3))

    def test_copy_stride_mismatch(self):
        def f(x):
            y = torch.empty_strided((2, 2), (5, 1))
            y.copy_(x)
            return y

        r = _functionalize(f, reapply_views=True, crossref=self.crossref)(
            torch.ones(2, 2)
        )
        self.assertEqual(r.stride(), (5, 1))

    def test_set_(self):
        def f(x):
            y = torch.ones(2)
            y.set_(x.storage())
            return y

        # We should probably get the crossref test to work,
        # but fixing it for Storage() objects is annoying.
        r = _functionalize(f, reapply_views=True, crossref=False)(torch.ones(2))
        self.assertEqual(str(r.device), "cpu")

    def test_advanced_indexing(self):
        def f():
            x = torch.zeros(3, 3)
            idx = torch.tensor([0])
            val = torch.ones(3, 1)
            x[:, idx] = val
            return x

        self.assert_functionalization(f)

    def test_view_clone_view_inplace(self):
        def f(input):
            shape = [1, 1024, 128, 128]
            input_reshaped = input.view(shape)
            out = input_reshaped.clone()
            r = out.view(input.shape)
            r.relu_()
            return r

        def g(x):
            loss = f(x).sum()
            import torch.fx.traceback as fx_traceback
            from torch._functorch.aot_autograd import (
                setup_stacktrace_preservation_hooks,
            )

            setup_stacktrace_preservation_hooks([loss.grad_fn])
            with fx_traceback.preserve_node_meta():
                loss.backward()
            return x.grad

        with torch.autograd.detect_anomaly(check_nan=False):
            logs = self.get_logs(g, torch.ones(16, 64, 128, 128, requires_grad=True))
        self.assertExpectedInline(
            logs,
            """\



def forward(self, arg0_1):
    view_copy = torch.ops.aten.view_copy.default(arg0_1, [1, 1024, 128, 128]);  arg0_1 = None
    clone = torch.ops.aten.clone.default(view_copy);  view_copy = None
    view_copy_1 = torch.ops.aten.view_copy.default(clone, [16, 64, 128, 128])
    relu = torch.ops.aten.relu.default(view_copy_1);  view_copy_1 = None
    view_copy_2 = torch.ops.aten.view_copy.default(relu, [1, 1024, 128, 128]);  relu = None
    view_copy_3 = torch.ops.aten.view_copy.default(view_copy_2, [16, 64, 128, 128]);  view_copy_2 = None
    view_copy_4 = torch.ops.aten.view_copy.default(clone, [16, 64, 128, 128]);  clone = view_copy_4 = None
    sum_1 = torch.ops.aten.sum.default(view_copy_3)
    ones_like = torch.ops.aten.ones_like.default(sum_1, pin_memory = False, memory_format = torch.preserve_format);  sum_1 = None
    expand_copy = torch.ops.aten.expand_copy.default(ones_like, [16, 64, 128, 128]);  ones_like = None
    view_copy_5 = torch.ops.aten.view_copy.default(expand_copy, [1, 1024, 128, 128]);  expand_copy = None
    new_empty_strided = torch.ops.aten.new_empty_strided.default(view_copy_5, [1, 1024, 128, 128], [16777216, 16384, 128, 1])
    copy = torch.ops.aten.copy.default(new_empty_strided, view_copy_5);  new_empty_strided = view_copy_5 = None
    view_copy_6 = torch.ops.aten.view_copy.default(copy, [16, 64, 128, 128]);  view_copy_6 = None
    view_copy_7 = torch.ops.aten.view_copy.default(copy, [16, 64, 128, 128])
    clone_1 = torch.ops.aten.clone.default(view_copy_7, memory_format = torch.contiguous_format)
    threshold_backward = torch.ops.aten.threshold_backward.default(clone_1, view_copy_3, 0);  clone_1 = view_copy_3 = None
    copy_1 = torch.ops.aten.copy.default(view_copy_7, threshold_backward);  view_copy_7 = threshold_backward = None
    view_copy_8 = torch.ops.aten.view_copy.default(copy_1, [1, 1024, 128, 128]);  copy_1 = None
    view_copy_9 = torch.ops.aten.view_copy.default(view_copy_8, [16, 64, 128, 128]);  view_copy_9 = None
    view_copy_10 = torch.ops.aten.view_copy.default(copy, [16, 64, 128, 128]);  copy = None
    detach_copy = torch.ops.aten.detach_copy.default(view_copy_10);  view_copy_10 = detach_copy = None
    view_copy_11 = torch.ops.aten.view_copy.default(view_copy_8, [16, 64, 128, 128]);  view_copy_8 = None
    detach_copy_1 = torch.ops.aten.detach_copy.default(view_copy_11);  view_copy_11 = None
    return detach_copy_1
    """,
        )

    def test_simple(self):
        def f(x):
            # simple test: 1 view op, 1 inplace op
            tmp = torch.ones(4, 2)
            y = x.view(4, 2)
            y.add_(tmp)
            z = x * x
            return y

        self.assert_functionalization(f, torch.ones(4, 2))
        logs = self.get_logs(f, torch.ones(4, 2))
        self.assertExpectedInline(
            logs,
            """\



def forward(self, arg0_1):
    ones = torch.ops.aten.ones.default([4, 2], device = device(type='cpu'), pin_memory = False)
    view_copy = torch.ops.aten.view_copy.default(arg0_1, [4, 2])
    add = torch.ops.aten.add.Tensor(view_copy, ones);  view_copy = ones = None
    view_copy_1 = torch.ops.aten.view_copy.default(add, [4, 2]);  add = None
    view_copy_2 = torch.ops.aten.view_copy.default(view_copy_1, [4, 2])
    mul = torch.ops.aten.mul.Tensor(view_copy_1, view_copy_1);  mul = None
    copy_ = torch.ops.aten.copy_.default(arg0_1, view_copy_1);  arg0_1 = view_copy_1 = copy_ = None
    return view_copy_2
    """,
        )

        reinplaced_logs = self.get_logs(
            f, torch.ones(4, 2), reapply_views=True, run_reinplace=True
        )
        self.assertExpectedInline(
            reinplaced_logs,
            """\



def forward(self, arg0_1):
    ones = torch.ops.aten.ones.default([4, 2], device = device(type='cpu'), pin_memory = False)
    view = torch.ops.aten.view.default(arg0_1, [4, 2])
    add = torch.ops.aten.add.Tensor(view, ones);  view = ones = None
    view_1 = torch.ops.aten.view.default(add, [4, 2]);  add = None
    view_2 = torch.ops.aten.view.default(view_1, [4, 2])
    mul = torch.ops.aten.mul.Tensor(view_1, view_1);  mul = None
    copy_ = torch.ops.aten.copy_.default(arg0_1, view_1);  arg0_1 = view_1 = copy_ = None
    return view_2
    """,
        )

    def test_simple_out(self):
        def f(x):
            tmp = torch.ones(4, 2)
            y = x.view(4, 2)
            # the out= tensor will get resized, since it has size=0 to start.
            z = torch.empty(())
            torch.add(y, tmp, out=z)
            w = z * z
            return w

        self.assert_functionalization(f, torch.ones(4, 2))
        logs = self.get_logs(f, torch.ones(4, 2))
        self.assertExpectedInline(
            logs,
            """\



def forward(self, arg0_1):
    ones = torch.ops.aten.ones.default([4, 2], device = device(type='cpu'), pin_memory = False)
    view_copy = torch.ops.aten.view_copy.default(arg0_1, [4, 2]);  arg0_1 = None
    empty = torch.ops.aten.empty.memory_format([], device = device(type='cpu'), pin_memory = False);  empty = None
    add = torch.ops.aten.add.Tensor(view_copy, ones);  view_copy = ones = None
    mul = torch.ops.aten.mul.Tensor(add, add);  add = None
    return mul
    """,
        )

        reinplaced_logs = self.get_logs(
            f, torch.ones(4, 2), reapply_views=True, run_reinplace=True
        )
        self.assertExpectedInline(
            reinplaced_logs,
            """\



def forward(self, arg0_1):
    ones = torch.ops.aten.ones.default([4, 2], device = device(type='cpu'), pin_memory = False)
    view = torch.ops.aten.view.default(arg0_1, [4, 2]);  arg0_1 = None
    empty = torch.ops.aten.empty.memory_format([], device = device(type='cpu'), pin_memory = False);  empty = None
    add = torch.ops.aten.add.Tensor(view, ones);  view = ones = None
    mul = torch.ops.aten.mul.Tensor(add, add);  add = None
    return mul
    """,
        )

    def test_multi_out(self):
        def f(x):
            # aminmax.out returns a tuple of tensors.
            # functionalization should properly handle the tuple.
            out_min = torch.empty(4)
            out_max = torch.empty(4)
            torch.aminmax(x, dim=0, out=(out_max, out_min))
            return out_max

        self.assert_functionalization(f, torch.arange(8, dtype=torch.float32))
        logs = self.get_logs(f, torch.arange(8, dtype=torch.float32))
        self.assertExpectedInline(
            logs,
            """\



def forward(self, arg0_1):
    empty = torch.ops.aten.empty.memory_format([4], device = device(type='cpu'), pin_memory = False);  empty = None
    empty_1 = torch.ops.aten.empty.memory_format([4], device = device(type='cpu'), pin_memory = False);  empty_1 = None
    aminmax = torch.ops.aten.aminmax.default(arg0_1, dim = 0);  arg0_1 = None
    getitem = aminmax[0]
    getitem_1 = aminmax[1];  aminmax = getitem_1 = None
    return getitem
    """,
        )

        reinplaced_logs = self.get_logs(
            f,
            torch.arange(8, dtype=torch.float32),
            reapply_views=True,
            run_reinplace=True,
        )
        self.assertExpectedInline(
            reinplaced_logs,
            """\



def forward(self, arg0_1):
    empty = torch.ops.aten.empty.memory_format([4], device = device(type='cpu'), pin_memory = False);  empty = None
    empty_1 = torch.ops.aten.empty.memory_format([4], device = device(type='cpu'), pin_memory = False);  empty_1 = None
    aminmax = torch.ops.aten.aminmax.default(arg0_1, dim = 0);  arg0_1 = None
    getitem = aminmax[0]
    getitem_1 = aminmax[1];  aminmax = getitem_1 = None
    return getitem
    """,
        )

    def test_tensor_ctr(self):
        def f(x):
            y = torch.tensor((1, 2, 3))
            z = y.view(-1)
            z.add_(1)
            return y

        inpt = torch.arange(3, dtype=torch.float32)
        self.assert_functionalization(f, inpt)

        logs = self.get_logs(f, inpt)
        self.assertExpectedInline(
            logs,
            """\



def forward(self, arg0_1):
    _tensor_constant0 = self._tensor_constant0
    lift_fresh_copy = torch.ops.aten.lift_fresh_copy.default(_tensor_constant0);  _tensor_constant0 = None
    view_copy = torch.ops.aten.view_copy.default(lift_fresh_copy, [-1]);  lift_fresh_copy = None
    add = torch.ops.aten.add.Tensor(view_copy, 1);  view_copy = None
    view_copy_1 = torch.ops.aten.view_copy.default(add, [3]);  add = None
    view_copy_2 = torch.ops.aten.view_copy.default(view_copy_1, [-1]);  view_copy_2 = None
    return view_copy_1
    """,
        )

        reinplaced_logs = self.get_logs(f, inpt, reapply_views=True, run_reinplace=True)
        self.assertExpectedInline(
            reinplaced_logs,
            """\



def forward(self, arg0_1):
    _tensor_constant0 = self._tensor_constant0
    lift_fresh_copy = torch.ops.aten.lift_fresh_copy.default(_tensor_constant0);  _tensor_constant0 = None
    view = torch.ops.aten.view.default(lift_fresh_copy, [-1]);  lift_fresh_copy = None
    add = torch.ops.aten.add_.Tensor(view, 1);  add = None
    view_1 = torch.ops.aten.view.default(view, [3]);  view = None
    view_2 = torch.ops.aten.view.default(view_1, [-1]);  view_2 = None
    return view_1
    """,
        )

    def test_advanced_indexing_correct_strides(self):
        def f(a):
            # This test requires that *_scatter ops are able to return
            # non-contiguous tensors.
            b = a.clone()[:, 1]
            c = torch.ones_like(b, dtype=torch.bool)
            d = b.masked_fill_(c, 0)
            return d

        self.assert_functionalization(f, torch.ones(2, 2), reapply_views=True)

    def test_tensor_list_mixed_functional_nonfunctional(self):
        nonfunctional_tensor = torch.ones(2, dtype=torch.long)

        def f(x):
            # simple test: 1 view op, 1 inplace op
            functional_tensor = torch.ones(2, dtype=torch.long)
            out = x[functional_tensor, nonfunctional_tensor]
            return out

        out = f(torch.ones(2, 2))
        out_functional = _functionalize(f, reapply_views=True, crossref=self.crossref)(
            torch.ones(2, 2)
        )
        self.assertEqual(out, out_functional)

    def test_inplace_on_non_view(self):
        def f(x):
            # test for the case where we functionalize an inplace op on the other tensor - not a view.
            # This is worth checking because the tensor will have an empty ViewMeta stack, which needs to be special cased.
            tmp = torch.ones(4, 2)
            y = x.view(4, 2)
            x.add_(tmp)
            return y

        self.assert_functionalization(f, torch.ones(4, 2))
        logs = self.get_logs(f, torch.ones(4, 2))
        self.assertExpectedInline(
            logs,
            """\



def forward(self, arg0_1):
    ones = torch.ops.aten.ones.default([4, 2], device = device(type='cpu'), pin_memory = False)
    view_copy = torch.ops.aten.view_copy.default(arg0_1, [4, 2]);  view_copy = None
    add = torch.ops.aten.add.Tensor(arg0_1, ones);  ones = None
    copy_ = torch.ops.aten.copy_.default(arg0_1, add);  arg0_1 = copy_ = None
    view_copy_1 = torch.ops.aten.view_copy.default(add, [4, 2]);  add = None
    return view_copy_1
    """,
        )

        reinplaced_logs = self.get_logs(
            f, torch.ones(4, 2), reapply_views=True, run_reinplace=True
        )
        self.assertExpectedInline(
            reinplaced_logs,
            """\



def forward(self, arg0_1):
    ones = torch.ops.aten.ones.default([4, 2], device = device(type='cpu'), pin_memory = False)
    view = torch.ops.aten.view.default(arg0_1, [4, 2]);  view = None
    add = torch.ops.aten.add.Tensor(arg0_1, ones);  ones = None
    copy_ = torch.ops.aten.copy_.default(arg0_1, add);  arg0_1 = copy_ = None
    view_1 = torch.ops.aten.view.default(add, [4, 2]);  add = None
    return view_1
    """,
        )

    # Some ops that are mutable are neither inplace nor out= ops.
    # They also need special handling.
    def test_mutable_op_not_inplace_or_other(self):
        def f(x):
            return torch._fused_moving_avg_obs_fq_helper(
                x, x, x, x, x, x, x, 1.0, 0, 1, 0
            )

        logs = self.get_logs(f, torch.ones(1))
        self.assertExpectedInline(
            logs,
            """\



def forward(self, arg0_1):
    _fused_moving_avg_obs_fq_helper_functional = torch.ops.aten._fused_moving_avg_obs_fq_helper_functional.default(arg0_1, arg0_1, arg0_1, arg0_1, arg0_1, arg0_1, arg0_1, 1.0, 0, 1, 0)
    getitem = _fused_moving_avg_obs_fq_helper_functional[0]
    getitem_1 = _fused_moving_avg_obs_fq_helper_functional[1]
    getitem_2 = _fused_moving_avg_obs_fq_helper_functional[2];  getitem_2 = None
    getitem_3 = _fused_moving_avg_obs_fq_helper_functional[3];  getitem_3 = None
    getitem_4 = _fused_moving_avg_obs_fq_helper_functional[4];  getitem_4 = None
    getitem_5 = _fused_moving_avg_obs_fq_helper_functional[5];  _fused_moving_avg_obs_fq_helper_functional = None
    copy_ = torch.ops.aten.copy_.default(arg0_1, getitem_5);  arg0_1 = getitem_5 = copy_ = None
    return (getitem, getitem_1)
    """,
        )

    def test_as_strided(self):
        def f(x):
            y = x.as_strided((2,), (2,), 1)
            y.add_(1)
            return x

        self.assert_functionalization(f, torch.ones(9))
        logs = self.get_logs(f, torch.ones(9))
        self.assertExpectedInline(
            logs,
            """\



def forward(self, arg0_1):
    as_strided_copy = torch.ops.aten.as_strided_copy.default(arg0_1, [2], [2], 1)
    add = torch.ops.aten.add.Tensor(as_strided_copy, 1);  as_strided_copy = None
    as_strided_scatter = torch.ops.aten.as_strided_scatter.default(arg0_1, add, [2], [2], 1);  add = None
    as_strided_copy_1 = torch.ops.aten.as_strided_copy.default(as_strided_scatter, [2], [2], 1);  as_strided_copy_1 = None
    copy_ = torch.ops.aten.copy_.default(arg0_1, as_strided_scatter);  arg0_1 = copy_ = None
    return as_strided_scatter
    """,
        )

        # NB: even with reapply_views=True, we expect to see scatter op
        reinplaced_logs = self.get_logs(
            f, torch.ones(2, 2), reapply_views=True, run_reinplace=False
        )
        self.assertExpectedInline(
            reinplaced_logs,
            """\



def forward(self, arg0_1):
    as_strided = torch.ops.aten.as_strided.default(arg0_1, [2], [2], 1)
    add = torch.ops.aten.add.Tensor(as_strided, 1);  as_strided = None
    as_strided_scatter = torch.ops.aten.as_strided_scatter.default(arg0_1, add, [2], [2], 1);  add = None
    as_strided_1 = torch.ops.aten.as_strided.default(as_strided_scatter, [2], [2], 1);  as_strided_1 = None
    copy_ = torch.ops.aten.copy_.default(arg0_1, as_strided_scatter);  arg0_1 = copy_ = None
    return as_strided_scatter
    """,
        )

    def test_tensor_list_composite(self):
        def f(x):
            # Test an op with TensorList input
            y = torch.block_diag(x, x)
            return y

        self.assert_functionalization(f, torch.ones(2, 2))
        logs = self.get_logs(f, torch.ones(2, 2))
        self.assertExpectedInline(
            logs,
            """\



def forward(self, arg0_1):
    block_diag = torch.ops.aten.block_diag.default([arg0_1, arg0_1]);  arg0_1 = None
    return block_diag
    """,
        )

    def test_cat(self):
        def f(x):
            out = torch.empty(0)
            torch.cat((x,), out=out)
            return out

        self.assert_functionalization(f, torch.ones(2, 2))
        logs = self.get_logs(f, torch.ones(2, 2))
        self.assertExpectedInline(
            logs,
            """\



def forward(self, arg0_1):
    empty = torch.ops.aten.empty.memory_format([0], device = device(type='cpu'), pin_memory = False);  empty = None
    cat = torch.ops.aten.cat.default([arg0_1]);  arg0_1 = None
    return cat
    """,
        )

        reinplaced_logs = self.get_logs(
            f, torch.ones(2, 2), reapply_views=True, run_reinplace=True
        )
        self.assertExpectedInline(
            reinplaced_logs,
            """\



def forward(self, arg0_1):
    empty = torch.ops.aten.empty.memory_format([0], device = device(type='cpu'), pin_memory = False);  empty = None
    cat = torch.ops.aten.cat.default([arg0_1]);  arg0_1 = None
    return cat
    """,
        )

    def test_diagonal(self):
        def f(x):
            # test: view ops that take a subset of the original tensor (select/diagonal)
            tmp = torch.ones(2)
            y = x.clone().diagonal()
            y.add_(tmp)
            z = x * x
            return z

        self.assert_functionalization(f, torch.ones(2, 2))
        logs = self.get_logs(f, torch.ones(2, 2))
        self.assertExpectedInline(
            logs,
            """\



def forward(self, arg0_1):
    ones = torch.ops.aten.ones.default([2], device = device(type='cpu'), pin_memory = False)
    clone = torch.ops.aten.clone.default(arg0_1)
    diagonal_copy = torch.ops.aten.diagonal_copy.default(clone)
    add = torch.ops.aten.add.Tensor(diagonal_copy, ones);  diagonal_copy = ones = None
    diagonal_scatter = torch.ops.aten.diagonal_scatter.default(clone, add);  clone = add = None
    diagonal_copy_1 = torch.ops.aten.diagonal_copy.default(diagonal_scatter);  diagonal_scatter = diagonal_copy_1 = None
    mul = torch.ops.aten.mul.Tensor(arg0_1, arg0_1);  arg0_1 = None
    return mul
    """,
        )

        reinplaced_logs = self.get_logs(
            f, torch.ones(2, 2), reapply_views=True, run_reinplace=True
        )
        self.assertExpectedInline(
            reinplaced_logs,
            """\



def forward(self, arg0_1):
    ones = torch.ops.aten.ones.default([2], device = device(type='cpu'), pin_memory = False)
    clone = torch.ops.aten.clone.default(arg0_1)
    diagonal = torch.ops.aten.diagonal.default(clone)
    add = torch.ops.aten.add_.Tensor(diagonal, ones);  diagonal = ones = add = None
    diagonal_1 = torch.ops.aten.diagonal.default(clone);  clone = diagonal_1 = None
    mul = torch.ops.aten.mul.Tensor(arg0_1, arg0_1);  arg0_1 = None
    return mul
    """,
        )

    def test_diagonal_mutated_input(self):
        def f(x):
            # simple test: there are pending updates afterwards, which the test syncs manually
            tmp = torch.ones(2)
            y = x.diagonal()
            y.add_(tmp)
            return x

        x = torch.ones(2, 2)
        self.assert_functionalization(f, x)
        logs = self.get_logs(f, torch.ones(2, 2))
        self.assertExpectedInline(
            logs,
            """\



def forward(self, arg0_1):
    ones = torch.ops.aten.ones.default([2], device = device(type='cpu'), pin_memory = False)
    diagonal_copy = torch.ops.aten.diagonal_copy.default(arg0_1)
    add = torch.ops.aten.add.Tensor(diagonal_copy, ones);  diagonal_copy = ones = None
    diagonal_scatter = torch.ops.aten.diagonal_scatter.default(arg0_1, add);  add = None
    diagonal_copy_1 = torch.ops.aten.diagonal_copy.default(diagonal_scatter);  diagonal_copy_1 = None
    copy_ = torch.ops.aten.copy_.default(arg0_1, diagonal_scatter);  arg0_1 = copy_ = None
    return diagonal_scatter
    """,
        )

        # NB: even with reapply_views=True, we expect to see scatter op
        reinplaced_logs = self.get_logs(
            f, torch.ones(2, 2), reapply_views=True, run_reinplace=False
        )
        self.assertExpectedInline(
            reinplaced_logs,
            """\



def forward(self, arg0_1):
    ones = torch.ops.aten.ones.default([2], device = device(type='cpu'), pin_memory = False)
    diagonal = torch.ops.aten.diagonal.default(arg0_1)
    add = torch.ops.aten.add.Tensor(diagonal, ones);  diagonal = ones = None
    diagonal_scatter = torch.ops.aten.diagonal_scatter.default(arg0_1, add);  add = None
    diagonal_1 = torch.ops.aten.diagonal.default(diagonal_scatter);  diagonal_1 = None
    copy_ = torch.ops.aten.copy_.default(arg0_1, diagonal_scatter);  arg0_1 = copy_ = None
    return diagonal_scatter
    """,
        )

    def test_channels_last_contiguous(self):
        def f(x):
            return x.contiguous(memory_format=torch.channels_last)
            tmp = torch.ones(2)
            y = x.diagonal()
            y.add_(tmp)
            return x

        x = torch.randn(4, 8, 8, 3).permute(0, 3, 1, 2)
        self.assert_functionalization(f, x)
        logs = self.get_logs(f, x).strip()
        # There should be no clone in the graph
        self.assertExpectedInline(
            logs,
            """\
def forward(self, arg0_1):
    return arg0_1""",
        )

    def test_split(self):
        def f(x):
            # test: view ops that return multiple tensors (split)
            tmp = torch.ones(2)
            y1, y2 = x.split(2)
            y3 = y2.diagonal()
            y3.add_(tmp)
            z = x * x
            return y3

        self.assert_functionalization(f, torch.ones(4, 2))
        logs = self.get_logs(f, torch.ones(4, 2))
        self.assertExpectedInline(
            logs,
            """\



def forward(self, arg0_1):
    ones = torch.ops.aten.ones.default([2], device = device(type='cpu'), pin_memory = False)
    split_copy = torch.ops.aten.split_copy.Tensor(arg0_1, 2)
    getitem = split_copy[0];  getitem = None
    getitem_1 = split_copy[1];  split_copy = None
    diagonal_copy = torch.ops.aten.diagonal_copy.default(getitem_1);  getitem_1 = None
    add = torch.ops.aten.add.Tensor(diagonal_copy, ones);  diagonal_copy = ones = None
    slice_copy = torch.ops.aten.slice_copy.Tensor(arg0_1, 0, 2, 4)
    diagonal_scatter = torch.ops.aten.diagonal_scatter.default(slice_copy, add);  slice_copy = add = None
    slice_scatter = torch.ops.aten.slice_scatter.default(arg0_1, diagonal_scatter, 0, 2, 4);  diagonal_scatter = None
    slice_copy_1 = torch.ops.aten.slice_copy.Tensor(slice_scatter, 0, 2, 4)
    diagonal_copy_1 = torch.ops.aten.diagonal_copy.default(slice_copy_1);  slice_copy_1 = None
    mul = torch.ops.aten.mul.Tensor(slice_scatter, slice_scatter);  mul = None
    copy_ = torch.ops.aten.copy_.default(arg0_1, slice_scatter);  arg0_1 = slice_scatter = copy_ = None
    return diagonal_copy_1
    """,
        )

        # NB: even with reapply_views=True, we expect to see scatter op
        reinplaced_logs = self.get_logs(
            f, torch.ones(4, 2), reapply_views=True, run_reinplace=False
        )
        self.assertExpectedInline(
            reinplaced_logs,
            """\



def forward(self, arg0_1):
    ones = torch.ops.aten.ones.default([2], device = device(type='cpu'), pin_memory = False)
    split = torch.ops.aten.split.Tensor(arg0_1, 2)
    getitem = split[0];  getitem = None
    getitem_1 = split[1];  split = None
    diagonal = torch.ops.aten.diagonal.default(getitem_1);  getitem_1 = None
    add = torch.ops.aten.add.Tensor(diagonal, ones);  diagonal = ones = None
    slice_1 = torch.ops.aten.slice.Tensor(arg0_1, 0, 2, 4)
    diagonal_scatter = torch.ops.aten.diagonal_scatter.default(slice_1, add);  slice_1 = add = None
    slice_scatter = torch.ops.aten.slice_scatter.default(arg0_1, diagonal_scatter, 0, 2, 4);  diagonal_scatter = None
    slice_2 = torch.ops.aten.slice.Tensor(slice_scatter, 0, 2, 4)
    diagonal_1 = torch.ops.aten.diagonal.default(slice_2);  slice_2 = None
    mul = torch.ops.aten.mul.Tensor(slice_scatter, slice_scatter);  mul = None
    copy_ = torch.ops.aten.copy_.default(arg0_1, slice_scatter);  arg0_1 = slice_scatter = copy_ = None
    return diagonal_1
    """,
        )

    def test_split_with_sizes(self):
        def f(x):
            # test: view ops that return multiple tensors (split_with_sizes)
            tmp = torch.ones(2)
            y1, y2 = x.split_with_sizes([2, 2])
            y3 = y1.diagonal()
            y3.add_(tmp)
            z = x * x
            return y3

        self.assert_functionalization(f, torch.ones(4, 2))
        logs = self.get_logs(f, torch.ones(4, 2))
        self.assertExpectedInline(
            logs,
            """\



def forward(self, arg0_1):
    ones = torch.ops.aten.ones.default([2], device = device(type='cpu'), pin_memory = False)
    split_with_sizes_copy = torch.ops.aten.split_with_sizes_copy.default(arg0_1, [2, 2])
    getitem = split_with_sizes_copy[0]
    getitem_1 = split_with_sizes_copy[1];  split_with_sizes_copy = getitem_1 = None
    diagonal_copy = torch.ops.aten.diagonal_copy.default(getitem);  getitem = None
    add = torch.ops.aten.add.Tensor(diagonal_copy, ones);  diagonal_copy = ones = None
    slice_copy = torch.ops.aten.slice_copy.Tensor(arg0_1, 0, 0, 2)
    diagonal_scatter = torch.ops.aten.diagonal_scatter.default(slice_copy, add);  slice_copy = add = None
    slice_scatter = torch.ops.aten.slice_scatter.default(arg0_1, diagonal_scatter, 0, 0, 2);  diagonal_scatter = None
    slice_copy_1 = torch.ops.aten.slice_copy.Tensor(slice_scatter, 0, 0, 2)
    diagonal_copy_1 = torch.ops.aten.diagonal_copy.default(slice_copy_1);  slice_copy_1 = None
    mul = torch.ops.aten.mul.Tensor(slice_scatter, slice_scatter);  mul = None
    copy_ = torch.ops.aten.copy_.default(arg0_1, slice_scatter);  arg0_1 = slice_scatter = copy_ = None
    return diagonal_copy_1
    """,
        )

        # NB: even with reapply_views=True, we expect to see scatter op
        reinplaced_logs = self.get_logs(
            f, torch.ones(4, 2), reapply_views=True, run_reinplace=False
        )
        self.assertExpectedInline(
            reinplaced_logs,
            """\



def forward(self, arg0_1):
    ones = torch.ops.aten.ones.default([2], device = device(type='cpu'), pin_memory = False)
    split_with_sizes = torch.ops.aten.split_with_sizes.default(arg0_1, [2, 2])
    getitem = split_with_sizes[0]
    getitem_1 = split_with_sizes[1];  split_with_sizes = getitem_1 = None
    diagonal = torch.ops.aten.diagonal.default(getitem);  getitem = None
    add = torch.ops.aten.add.Tensor(diagonal, ones);  diagonal = ones = None
    slice_1 = torch.ops.aten.slice.Tensor(arg0_1, 0, 0, 2)
    diagonal_scatter = torch.ops.aten.diagonal_scatter.default(slice_1, add);  slice_1 = add = None
    slice_scatter = torch.ops.aten.slice_scatter.default(arg0_1, diagonal_scatter, 0, 0, 2);  diagonal_scatter = None
    slice_2 = torch.ops.aten.slice.Tensor(slice_scatter, 0, 0, 2)
    diagonal_1 = torch.ops.aten.diagonal.default(slice_2);  slice_2 = None
    mul = torch.ops.aten.mul.Tensor(slice_scatter, slice_scatter);  mul = None
    copy_ = torch.ops.aten.copy_.default(arg0_1, slice_scatter);  arg0_1 = slice_scatter = copy_ = None
    return diagonal_1
    """,
        )

    def test_slice(self):
        def f(x):
            tmp = torch.ones(4)
            x.transpose_(1, 0)
            y = x[0:2]
            y.add_(tmp)
            return x

        self.assert_functionalization(f, torch.ones(4, 2), mutated_input_metadata=True)
        logs = self.get_logs(f, torch.ones(4, 2))
        self.assertExpectedInline(
            logs,
            """\



def forward(self, arg0_1):
    ones = torch.ops.aten.ones.default([4], device = device(type='cpu'), pin_memory = False)
    transpose_copy = torch.ops.aten.transpose_copy.int(arg0_1, 1, 0)
    slice_copy = torch.ops.aten.slice_copy.Tensor(transpose_copy, 0, 0, 2);  transpose_copy = None
    add = torch.ops.aten.add.Tensor(slice_copy, ones);  slice_copy = ones = None
    transpose_copy_1 = torch.ops.aten.transpose_copy.int(arg0_1, 1, 0);  arg0_1 = None
    slice_scatter = torch.ops.aten.slice_scatter.default(transpose_copy_1, add, 0, 0, 2);  transpose_copy_1 = add = None
    transpose_copy_2 = torch.ops.aten.transpose_copy.int(slice_scatter, 1, 0);  slice_scatter = None
    transpose_copy_3 = torch.ops.aten.transpose_copy.int(transpose_copy_2, 1, 0)
    slice_copy_1 = torch.ops.aten.slice_copy.Tensor(transpose_copy_3, 0, 0, 2);  transpose_copy_3 = slice_copy_1 = None
    transpose_copy_4 = torch.ops.aten.transpose_copy.int(transpose_copy_2, 1, 0);  transpose_copy_2 = None
    return transpose_copy_4
    """,
        )

        # NB: even with reapply_views=True, we expect to see scatter op
        reinplaced_logs = self.get_logs(
            f, torch.ones(4, 2), reapply_views=True, run_reinplace=False
        )
        self.assertExpectedInline(
            reinplaced_logs,
            """\



def forward(self, arg0_1):
    ones = torch.ops.aten.ones.default([4], device = device(type='cpu'), pin_memory = False)
    transpose = torch.ops.aten.transpose.int(arg0_1, 1, 0)
    slice_1 = torch.ops.aten.slice.Tensor(transpose, 0, 0, 2);  transpose = None
    add = torch.ops.aten.add.Tensor(slice_1, ones);  slice_1 = ones = None
    transpose_1 = torch.ops.aten.transpose.int(arg0_1, 1, 0);  arg0_1 = None
    slice_scatter = torch.ops.aten.slice_scatter.default(transpose_1, add, 0, 0, 2);  transpose_1 = add = None
    transpose_2 = torch.ops.aten.transpose.int(slice_scatter, 1, 0);  slice_scatter = None
    transpose_3 = torch.ops.aten.transpose.int(transpose_2, 1, 0)
    slice_2 = torch.ops.aten.slice.Tensor(transpose_3, 0, 0, 2);  transpose_3 = slice_2 = None
    transpose_4 = torch.ops.aten.transpose.int(transpose_2, 1, 0);  transpose_2 = None
    return transpose_4
    """,
        )

    def test_view_inplace(self):
        def f(x):
            # test: view + inplace op (transpose_)
            tmp = torch.ones(4)
            x.transpose_(1, 0)
            y = x[0]
            y.add_(tmp)
            return x

        self.assert_functionalization(f, torch.ones(4, 2), mutated_input_metadata=True)
        logs = self.get_logs(f, torch.ones(4, 2))
        self.assertExpectedInline(
            logs,
            """\



def forward(self, arg0_1):
    ones = torch.ops.aten.ones.default([4], device = device(type='cpu'), pin_memory = False)
    transpose_copy = torch.ops.aten.transpose_copy.int(arg0_1, 1, 0)
    select_copy = torch.ops.aten.select_copy.int(transpose_copy, 0, 0);  transpose_copy = None
    add = torch.ops.aten.add.Tensor(select_copy, ones);  select_copy = ones = None
    transpose_copy_1 = torch.ops.aten.transpose_copy.int(arg0_1, 1, 0);  arg0_1 = None
    select_scatter = torch.ops.aten.select_scatter.default(transpose_copy_1, add, 0, 0);  transpose_copy_1 = add = None
    transpose_copy_2 = torch.ops.aten.transpose_copy.int(select_scatter, 1, 0);  select_scatter = None
    transpose_copy_3 = torch.ops.aten.transpose_copy.int(transpose_copy_2, 1, 0)
    select_copy_1 = torch.ops.aten.select_copy.int(transpose_copy_3, 0, 0);  transpose_copy_3 = select_copy_1 = None
    transpose_copy_4 = torch.ops.aten.transpose_copy.int(transpose_copy_2, 1, 0);  transpose_copy_2 = None
    return transpose_copy_4
    """,
        )

        # NB: even with reapply_views=True, we expect to see scatter op
        reinplaced_logs = self.get_logs(
            f, torch.ones(4, 2), reapply_views=True, run_reinplace=False
        )
        self.assertExpectedInline(
            reinplaced_logs,
            """\



def forward(self, arg0_1):
    ones = torch.ops.aten.ones.default([4], device = device(type='cpu'), pin_memory = False)
    transpose = torch.ops.aten.transpose.int(arg0_1, 1, 0)
    select = torch.ops.aten.select.int(transpose, 0, 0);  transpose = None
    add = torch.ops.aten.add.Tensor(select, ones);  select = ones = None
    transpose_1 = torch.ops.aten.transpose.int(arg0_1, 1, 0);  arg0_1 = None
    select_scatter = torch.ops.aten.select_scatter.default(transpose_1, add, 0, 0);  transpose_1 = add = None
    transpose_2 = torch.ops.aten.transpose.int(select_scatter, 1, 0);  select_scatter = None
    transpose_3 = torch.ops.aten.transpose.int(transpose_2, 1, 0)
    select_1 = torch.ops.aten.select.int(transpose_3, 0, 0);  transpose_3 = select_1 = None
    transpose_4 = torch.ops.aten.transpose.int(transpose_2, 1, 0);  transpose_2 = None
    return transpose_4
    """,
        )

    def test_unbind(self):
        def f(x):
            # test: view + inplace op (transpose_)
            tmp = torch.ones(4)
            x.transpose_(1, 0)
            y, _ = x.unbind(0)
            y.add_(tmp)
            return x

        self.assert_functionalization(f, torch.ones(4, 2), mutated_input_metadata=True)
        logs = self.get_logs(f, torch.ones(4, 2))
        self.assertExpectedInline(
            logs,
            """\



def forward(self, arg0_1):
    ones = torch.ops.aten.ones.default([4], device = device(type='cpu'), pin_memory = False)
    transpose_copy = torch.ops.aten.transpose_copy.int(arg0_1, 1, 0)
    unbind_copy = torch.ops.aten.unbind_copy.int(transpose_copy);  transpose_copy = None
    getitem = unbind_copy[0]
    getitem_1 = unbind_copy[1];  unbind_copy = getitem_1 = None
    add = torch.ops.aten.add.Tensor(getitem, ones);  getitem = ones = None
    transpose_copy_1 = torch.ops.aten.transpose_copy.int(arg0_1, 1, 0);  arg0_1 = None
    select_scatter = torch.ops.aten.select_scatter.default(transpose_copy_1, add, 0, 0);  transpose_copy_1 = add = None
    transpose_copy_2 = torch.ops.aten.transpose_copy.int(select_scatter, 1, 0);  select_scatter = None
    transpose_copy_3 = torch.ops.aten.transpose_copy.int(transpose_copy_2, 1, 0)
    select_copy = torch.ops.aten.select_copy.int(transpose_copy_3, 0, 0);  transpose_copy_3 = select_copy = None
    transpose_copy_4 = torch.ops.aten.transpose_copy.int(transpose_copy_2, 1, 0);  transpose_copy_2 = None
    return transpose_copy_4
    """,
        )

        # NB: even with reapply_views=True, we expect to see scatter op
        reinplaced_logs = self.get_logs(
            f, torch.ones(4, 2), reapply_views=True, run_reinplace=False
        )
        self.assertExpectedInline(
            reinplaced_logs,
            """\



def forward(self, arg0_1):
    ones = torch.ops.aten.ones.default([4], device = device(type='cpu'), pin_memory = False)
    transpose = torch.ops.aten.transpose.int(arg0_1, 1, 0)
    unbind = torch.ops.aten.unbind.int(transpose);  transpose = None
    getitem = unbind[0]
    getitem_1 = unbind[1];  unbind = getitem_1 = None
    add = torch.ops.aten.add.Tensor(getitem, ones);  getitem = ones = None
    transpose_1 = torch.ops.aten.transpose.int(arg0_1, 1, 0);  arg0_1 = None
    select_scatter = torch.ops.aten.select_scatter.default(transpose_1, add, 0, 0);  transpose_1 = add = None
    transpose_2 = torch.ops.aten.transpose.int(select_scatter, 1, 0);  select_scatter = None
    transpose_3 = torch.ops.aten.transpose.int(transpose_2, 1, 0)
    select = torch.ops.aten.select.int(transpose_3, 0, 0);  transpose_3 = select = None
    transpose_4 = torch.ops.aten.transpose.int(transpose_2, 1, 0);  transpose_2 = None
    return transpose_4
    """,
        )

    def test_optional_tensor_list(self):
        def f(x):
            # test: an operator that takes in a List[Optional[Tensor]] argument
            # (index_put)
            y = x.view(8)
            indices = torch.arange(4)
            values = torch.arange(4, dtype=y.dtype)
            y.index_put_((indices,), values, accumulate=False)
            return y

        self.assert_functionalization(f, torch.ones(4, 2))
        logs = self.get_logs(f, torch.ones(4, 2))
        self.assertExpectedInline(
            logs,
            """\



def forward(self, arg0_1):
    view_copy = torch.ops.aten.view_copy.default(arg0_1, [8])
    arange = torch.ops.aten.arange.default(4, device = device(type='cpu'), pin_memory = False)
    arange_1 = torch.ops.aten.arange.default(4, dtype = torch.float32, device = device(type='cpu'), pin_memory = False)
    index_put = torch.ops.aten.index_put.default(view_copy, [arange], arange_1);  view_copy = arange = arange_1 = None
    view_copy_1 = torch.ops.aten.view_copy.default(index_put, [4, 2]);  index_put = None
    view_copy_2 = torch.ops.aten.view_copy.default(view_copy_1, [8])
    copy_ = torch.ops.aten.copy_.default(arg0_1, view_copy_1);  arg0_1 = view_copy_1 = copy_ = None
    return view_copy_2
    """,
        )

    def test_scalars(self):
        def f(x):
            # test: the pass can handle scalar inputs properly
            tmp = torch.ones(4, 2)
            y = x.view(4, 2)
            y.add_(1)
            z = 2 * y
            z.div_(1)
            return z

        self.assert_functionalization(f, torch.ones(4, 2))
        logs = self.get_logs(f, torch.ones(4, 2))
        self.assertExpectedInline(
            logs,
            """\



def forward(self, arg0_1):
    ones = torch.ops.aten.ones.default([4, 2], device = device(type='cpu'), pin_memory = False);  ones = None
    view_copy = torch.ops.aten.view_copy.default(arg0_1, [4, 2])
    add = torch.ops.aten.add.Tensor(view_copy, 1);  view_copy = None
    view_copy_1 = torch.ops.aten.view_copy.default(add, [4, 2]);  add = None
    view_copy_2 = torch.ops.aten.view_copy.default(view_copy_1, [4, 2])
    mul = torch.ops.aten.mul.Tensor(view_copy_2, 2);  view_copy_2 = None
    div = torch.ops.aten.div.Tensor(mul, 1);  mul = None
    copy_ = torch.ops.aten.copy_.default(arg0_1, view_copy_1);  arg0_1 = view_copy_1 = copy_ = None
    return div
    """,
        )

    @skipIfTorchDynamo("Test does not work with TorchDynamo")
    def test_metadata_change(self):
        def f(x):
            # ops like ge_() are allowed to change the dtype of the input.
            # functionalization should pick up on that.
            y = x.clone()
            out = y.ge_(0)
            return out

        self.assert_functionalization(f, torch.ones(4, 2))
        logs = self.get_logs(f, torch.ones(4, 2))
        self.assertExpectedInline(
            logs,
            """\



def forward(self, arg0_1):
    clone = torch.ops.aten.clone.default(arg0_1);  arg0_1 = None
    ge = torch.ops.aten.ge.Scalar(clone, 0);  clone = None
    _to_copy = torch.ops.aten._to_copy.default(ge, dtype = torch.float32, layout = torch.strided);  ge = None
    return _to_copy
    """,
        )

        reinplaced_logs = self.get_logs(
            f, torch.ones(2, 2), reapply_views=True, run_reinplace=True
        )
        self.assertExpectedInline(
            reinplaced_logs,
            """\



def forward(self, arg0_1):
    clone = torch.ops.aten.clone.default(arg0_1);  arg0_1 = None
    ge = torch.ops.aten.ge.Scalar(clone, 0);  clone = None
    _to_copy = torch.ops.aten._to_copy.default(ge, dtype = torch.float32, layout = torch.strided);  ge = None
    return _to_copy
    """,
        )

    @skipIfTorchDynamo("Test does not work with TorchDynamo")
    def test_metadata_change_out_op(self):
        def f(t, y):
            out_1 = torch.ones(1)
            return torch.add(t, y, out=out_1)

        inpt1, inpt2 = torch.tensor([1]), torch.tensor([1])
        inpt1_func, inpt2_func = (
            torch._to_functional_tensor(inpt1),
            torch._to_functional_tensor(inpt2),
        )

        out_ref = f(inpt1, inpt2)
        torch._enable_functionalization(reapply_views=True)
        try:
            out_functional = f(inpt1_func, inpt2_func)
        finally:
            torch._disable_functionalization()
        self.assertEqual(out_ref, torch._from_functional_tensor(out_functional))

    def test_only_one_view(self):
        def f(x):
            # This tests that we don't have any unnecessary views in the trace.
            # If the input wasn't mutated, we don't need to regenerate it,
            # so there should be a total of 1 op in the output trace.
            return x.view(4, 2)

        logs = self.get_logs(f, torch.ones(4, 2))
        self.assertExpectedInline(
            logs,
            """\



def forward(self, arg0_1):
    view_copy = torch.ops.aten.view_copy.default(arg0_1, [4, 2]);  arg0_1 = None
    return view_copy
    """,
        )

    def test_everything(self):
        def f(x):
            # test: everything
            tmp = torch.ones(2, 2)
            x2 = x + x
            y = x2.view(8)
            z0 = y.reshape(2, 4)
            z1 = z0.transpose(1, 0)
            z1.unsqueeze_(0)
            z1.squeeze_()
            z2, z3 = z1.split(2)
            z2.add_(tmp)
            z4 = z0[0] + z2.reshape(4)
            return z2

        self.assert_functionalization(f, torch.ones(4, 2))
        logs = self.get_logs(f, torch.ones(4, 2))
        self.assertExpectedInline(
            logs,
            """\



def forward(self, arg0_1):
    ones = torch.ops.aten.ones.default([2, 2], device = device(type='cpu'), pin_memory = False)
    add = torch.ops.aten.add.Tensor(arg0_1, arg0_1);  arg0_1 = None
    view_copy = torch.ops.aten.view_copy.default(add, [8])
    view_copy_1 = torch.ops.aten.view_copy.default(view_copy, [2, 4]);  view_copy = None
    transpose_copy = torch.ops.aten.transpose_copy.int(view_copy_1, 1, 0)
    unsqueeze_copy = torch.ops.aten.unsqueeze_copy.default(transpose_copy, 0);  transpose_copy = None
    squeeze_copy = torch.ops.aten.squeeze_copy.default(unsqueeze_copy);  unsqueeze_copy = None
    split_copy = torch.ops.aten.split_copy.Tensor(squeeze_copy, 2);  squeeze_copy = None
    getitem = split_copy[0]
    getitem_1 = split_copy[1];  split_copy = getitem_1 = None
    add_1 = torch.ops.aten.add.Tensor(getitem, ones);  getitem = ones = None
    view_copy_2 = torch.ops.aten.view_copy.default(add, [8]);  add = None
    view_copy_3 = torch.ops.aten.view_copy.default(view_copy_2, [2, 4]);  view_copy_2 = None
    transpose_copy_1 = torch.ops.aten.transpose_copy.int(view_copy_3, 1, 0);  view_copy_3 = None
    unsqueeze_copy_1 = torch.ops.aten.unsqueeze_copy.default(transpose_copy_1, 0);  transpose_copy_1 = None
    squeeze_copy_1 = torch.ops.aten.squeeze_copy.default(unsqueeze_copy_1);  unsqueeze_copy_1 = None
    slice_scatter = torch.ops.aten.slice_scatter.default(squeeze_copy_1, add_1, 0, 0, 2);  squeeze_copy_1 = add_1 = None
    unsqueeze_copy_2 = torch.ops.aten.unsqueeze_copy.default(slice_scatter, 0);  slice_scatter = None
    squeeze_copy_2 = torch.ops.aten.squeeze_copy.dim(unsqueeze_copy_2, 0);  unsqueeze_copy_2 = None
    transpose_copy_2 = torch.ops.aten.transpose_copy.int(squeeze_copy_2, 1, 0);  squeeze_copy_2 = None
    view_copy_4 = torch.ops.aten.view_copy.default(transpose_copy_2, [8]);  transpose_copy_2 = None
    view_copy_5 = torch.ops.aten.view_copy.default(view_copy_4, [4, 2]);  view_copy_4 = None
    view_copy_6 = torch.ops.aten.view_copy.default(view_copy_5, [8])
    view_copy_7 = torch.ops.aten.view_copy.default(view_copy_6, [2, 4]);  view_copy_6 = None
    transpose_copy_3 = torch.ops.aten.transpose_copy.int(view_copy_7, 1, 0);  view_copy_7 = None
    unsqueeze_copy_3 = torch.ops.aten.unsqueeze_copy.default(transpose_copy_3, 0);  transpose_copy_3 = None
    squeeze_copy_3 = torch.ops.aten.squeeze_copy.default(unsqueeze_copy_3);  unsqueeze_copy_3 = None
    slice_copy = torch.ops.aten.slice_copy.Tensor(squeeze_copy_3, 0, 0, 2);  squeeze_copy_3 = None
    select_copy = torch.ops.aten.select_copy.int(view_copy_1, 0, 0);  view_copy_1 = select_copy = None
    view_copy_8 = torch.ops.aten.view_copy.default(slice_copy, [4]);  view_copy_8 = None
    view_copy_9 = torch.ops.aten.view_copy.default(view_copy_5, [8])
    view_copy_10 = torch.ops.aten.view_copy.default(view_copy_9, [2, 4]);  view_copy_9 = None
    select_copy_1 = torch.ops.aten.select_copy.int(view_copy_10, 0, 0);  view_copy_10 = None
    view_copy_11 = torch.ops.aten.view_copy.default(view_copy_5, [8]);  view_copy_5 = None
    view_copy_12 = torch.ops.aten.view_copy.default(view_copy_11, [2, 4]);  view_copy_11 = None
    transpose_copy_4 = torch.ops.aten.transpose_copy.int(view_copy_12, 1, 0);  view_copy_12 = None
    unsqueeze_copy_4 = torch.ops.aten.unsqueeze_copy.default(transpose_copy_4, 0);  transpose_copy_4 = None
    squeeze_copy_4 = torch.ops.aten.squeeze_copy.default(unsqueeze_copy_4);  unsqueeze_copy_4 = None
    slice_copy_1 = torch.ops.aten.slice_copy.Tensor(squeeze_copy_4, 0, 0, 2);  squeeze_copy_4 = None
    view_copy_13 = torch.ops.aten.view_copy.default(slice_copy_1, [4]);  slice_copy_1 = None
    add_2 = torch.ops.aten.add.Tensor(select_copy_1, view_copy_13);  select_copy_1 = view_copy_13 = add_2 = None
    return slice_copy
    """,
        )

        reinplaced_logs = self.get_logs(
            f, torch.ones(4, 2), reapply_views=True, run_reinplace=True
        )
        self.assertExpectedInline(
            reinplaced_logs,
            """\



def forward(self, arg0_1):
    ones = torch.ops.aten.ones.default([2, 2], device = device(type='cpu'), pin_memory = False)
    add = torch.ops.aten.add.Tensor(arg0_1, arg0_1);  arg0_1 = None
    view = torch.ops.aten.view.default(add, [8])
    view_1 = torch.ops.aten.view.default(view, [2, 4]);  view = None
    transpose = torch.ops.aten.transpose.int(view_1, 1, 0)
    unsqueeze = torch.ops.aten.unsqueeze.default(transpose, 0);  transpose = None
    squeeze = torch.ops.aten.squeeze.default(unsqueeze);  unsqueeze = None
    split = torch.ops.aten.split.Tensor(squeeze, 2);  squeeze = None
    getitem = split[0]
    getitem_1 = split[1];  split = getitem_1 = None
    add_1 = torch.ops.aten.add_.Tensor(getitem, ones);  getitem = ones = add_1 = None
    view_2 = torch.ops.aten.view.default(add, [8]);  add = None
    view_3 = torch.ops.aten.view.default(view_2, [2, 4]);  view_2 = None
    transpose_1 = torch.ops.aten.transpose.int(view_3, 1, 0);  view_3 = None
    unsqueeze_1 = torch.ops.aten.unsqueeze.default(transpose_1, 0);  transpose_1 = None
    squeeze_1 = torch.ops.aten.squeeze.default(unsqueeze_1);  unsqueeze_1 = None
    unsqueeze_2 = torch.ops.aten.unsqueeze.default(squeeze_1, 0);  squeeze_1 = None
    squeeze_2 = torch.ops.aten.squeeze.dim(unsqueeze_2, 0);  unsqueeze_2 = None
    transpose_2 = torch.ops.aten.transpose.int(squeeze_2, 1, 0);  squeeze_2 = None
    view_4 = torch.ops.aten.view.default(transpose_2, [8]);  transpose_2 = None
    view_5 = torch.ops.aten.view.default(view_4, [4, 2]);  view_4 = None
    view_6 = torch.ops.aten.view.default(view_5, [8])
    view_7 = torch.ops.aten.view.default(view_6, [2, 4]);  view_6 = None
    transpose_3 = torch.ops.aten.transpose.int(view_7, 1, 0);  view_7 = None
    unsqueeze_3 = torch.ops.aten.unsqueeze.default(transpose_3, 0);  transpose_3 = None
    squeeze_3 = torch.ops.aten.squeeze.default(unsqueeze_3);  unsqueeze_3 = None
    slice_1 = torch.ops.aten.slice.Tensor(squeeze_3, 0, 0, 2);  squeeze_3 = None
    select = torch.ops.aten.select.int(view_1, 0, 0);  view_1 = select = None
    clone = torch.ops.aten.clone.default(slice_1, memory_format = torch.contiguous_format)
    _unsafe_view = torch.ops.aten._unsafe_view.default(clone, [4]);  clone = None
    view_8 = torch.ops.aten.view.default(view_5, [8]);  view_5 = None
    view_9 = torch.ops.aten.view.default(view_8, [2, 4]);  view_8 = None
    select_1 = torch.ops.aten.select.int(view_9, 0, 0);  view_9 = None
    add_2 = torch.ops.aten.add.Tensor(select_1, _unsafe_view);  select_1 = _unsafe_view = add_2 = None
    return slice_1
    """,
        )

    def test_reapply_views_simple(self):
        def f(x):
            tmp = torch.ones(4, 2)
            y = x.view(4, 2)
            y.add_(tmp)
            z = x * x
            return y

        self.assert_functionalization(f, torch.ones(4, 2), reapply_views=True)
        logs = self.get_logs(f, torch.ones(4, 2), reapply_views=True)
        self.assertExpectedInline(
            logs,
            """\



def forward(self, arg0_1):
    ones = torch.ops.aten.ones.default([4, 2], device = device(type='cpu'), pin_memory = False)
    view = torch.ops.aten.view.default(arg0_1, [4, 2])
    add = torch.ops.aten.add.Tensor(view, ones);  view = ones = None
    view_1 = torch.ops.aten.view.default(add, [4, 2]);  add = None
    view_2 = torch.ops.aten.view.default(view_1, [4, 2])
    mul = torch.ops.aten.mul.Tensor(view_1, view_1);  mul = None
    copy_ = torch.ops.aten.copy_.default(arg0_1, view_1);  arg0_1 = view_1 = copy_ = None
    return view_2
    """,
        )

    def test_aliases_maintained_after_pass_when_reapplying_views(self):
        def f(x):
            tmp = torch.ones(4, 2)
            y = x.view(4, 2)
            z = x.view(4, 2)
            y.add_(tmp)
            return y, z

        input_functional = torch._to_functional_tensor(torch.ones(4, 2))
        torch._enable_functionalization(reapply_views=True)
        try:
            y, z = f(input_functional)
            torch._sync(y)
            torch._sync(z)
        finally:
            torch._disable_functionalization()

        # y and z are aliases inside of the function, and that aliasing relationship should be maintained.
        _y = torch._from_functional_tensor(y)
        _z = torch._from_functional_tensor(z)
        self.assertTrue(are_aliased(_y, _z))

    # copy_() gets its own test, because it used to be special cased in functionalization.
    # However, now it works pretty similar to other functional ops
    def test_copy_(self):
        def f(x):
            tmp = torch.zeros(2, 2)
            tmp_slice = tmp.diagonal()
            y = tmp_slice.copy_(x)
            z = y.add_(x)
            return z

        # Test 1: copy_() with same dtype and shape
        # to() is a composite op that noops when the dtype/shape match, so nothing gets logged.
        # self.assert_functionalization(f, torch.ones(2))
        logs = self.get_logs(f, torch.ones(2))
        self.assertExpectedInline(
            logs,
            """\



def forward(self, arg0_1):
    zeros = torch.ops.aten.zeros.default([2, 2], device = device(type='cpu'), pin_memory = False)
    diagonal_copy = torch.ops.aten.diagonal_copy.default(zeros)
    copy = torch.ops.aten.copy.default(diagonal_copy, arg0_1);  diagonal_copy = None
    diagonal_scatter = torch.ops.aten.diagonal_scatter.default(zeros, copy);  zeros = copy = None
    diagonal_copy_1 = torch.ops.aten.diagonal_copy.default(diagonal_scatter)
    add = torch.ops.aten.add.Tensor(diagonal_copy_1, arg0_1);  diagonal_copy_1 = arg0_1 = None
    diagonal_scatter_1 = torch.ops.aten.diagonal_scatter.default(diagonal_scatter, add);  diagonal_scatter = add = None
    diagonal_copy_2 = torch.ops.aten.diagonal_copy.default(diagonal_scatter_1);  diagonal_scatter_1 = None
    return diagonal_copy_2
    """,
        )

        reinplaced_logs = self.get_logs(
            f, torch.ones(2), reapply_views=True, run_reinplace=True
        )
        self.assertExpectedInline(
            reinplaced_logs,
            """\



def forward(self, arg0_1):
    zeros = torch.ops.aten.zeros.default([2, 2], device = device(type='cpu'), pin_memory = False)
    diagonal = torch.ops.aten.diagonal.default(zeros)
    copy = torch.ops.aten.copy_.default(diagonal, arg0_1);  diagonal = copy = None
    diagonal_1 = torch.ops.aten.diagonal.default(zeros)
    add = torch.ops.aten.add_.Tensor(diagonal_1, arg0_1);  diagonal_1 = arg0_1 = add = None
    diagonal_2 = torch.ops.aten.diagonal.default(zeros);  zeros = None
    return diagonal_2
    """,
        )

        # Test 2: copy_() with same dtype, different shape
        self.assert_functionalization(f, torch.ones(1))
        logs = self.get_logs(f, torch.ones(1))
        self.assertExpectedInline(
            logs,
            """\



def forward(self, arg0_1):
    zeros = torch.ops.aten.zeros.default([2, 2], device = device(type='cpu'), pin_memory = False)
    diagonal_copy = torch.ops.aten.diagonal_copy.default(zeros)
    copy = torch.ops.aten.copy.default(diagonal_copy, arg0_1);  diagonal_copy = None
    diagonal_scatter = torch.ops.aten.diagonal_scatter.default(zeros, copy);  zeros = copy = None
    diagonal_copy_1 = torch.ops.aten.diagonal_copy.default(diagonal_scatter)
    add = torch.ops.aten.add.Tensor(diagonal_copy_1, arg0_1);  diagonal_copy_1 = arg0_1 = None
    diagonal_scatter_1 = torch.ops.aten.diagonal_scatter.default(diagonal_scatter, add);  diagonal_scatter = add = None
    diagonal_copy_2 = torch.ops.aten.diagonal_copy.default(diagonal_scatter_1);  diagonal_scatter_1 = None
    return diagonal_copy_2
    """,
        )

        reinplaced_logs = self.get_logs(
            f, torch.ones(1), reapply_views=True, run_reinplace=True
        )
        self.assertExpectedInline(
            reinplaced_logs,
            """\



def forward(self, arg0_1):
    zeros = torch.ops.aten.zeros.default([2, 2], device = device(type='cpu'), pin_memory = False)
    diagonal = torch.ops.aten.diagonal.default(zeros)
    copy = torch.ops.aten.copy_.default(diagonal, arg0_1);  diagonal = copy = None
    diagonal_1 = torch.ops.aten.diagonal.default(zeros)
    add = torch.ops.aten.add_.Tensor(diagonal_1, arg0_1);  diagonal_1 = arg0_1 = add = None
    diagonal_2 = torch.ops.aten.diagonal.default(zeros);  zeros = None
    return diagonal_2
    """,
        )

        # Test 3: copy_() with different dtype, same shape
        self.assert_functionalization(f, torch.ones(2, dtype=torch.long))
        logs = self.get_logs(f, torch.ones(2, dtype=torch.long))
        self.assertExpectedInline(
            logs,
            """\



def forward(self, arg0_1):
    zeros = torch.ops.aten.zeros.default([2, 2], device = device(type='cpu'), pin_memory = False)
    diagonal_copy = torch.ops.aten.diagonal_copy.default(zeros)
    copy = torch.ops.aten.copy.default(diagonal_copy, arg0_1);  diagonal_copy = None
    diagonal_scatter = torch.ops.aten.diagonal_scatter.default(zeros, copy);  zeros = copy = None
    diagonal_copy_1 = torch.ops.aten.diagonal_copy.default(diagonal_scatter)
    add = torch.ops.aten.add.Tensor(diagonal_copy_1, arg0_1);  diagonal_copy_1 = arg0_1 = None
    diagonal_scatter_1 = torch.ops.aten.diagonal_scatter.default(diagonal_scatter, add);  diagonal_scatter = add = None
    diagonal_copy_2 = torch.ops.aten.diagonal_copy.default(diagonal_scatter_1);  diagonal_scatter_1 = None
    return diagonal_copy_2
    """,
        )

        reinplaced_logs = self.get_logs(
            f, torch.ones(2, dtype=torch.long), reapply_views=True, run_reinplace=True
        )
        self.assertExpectedInline(
            reinplaced_logs,
            """\



def forward(self, arg0_1):
    zeros = torch.ops.aten.zeros.default([2, 2], device = device(type='cpu'), pin_memory = False)
    diagonal = torch.ops.aten.diagonal.default(zeros)
    copy = torch.ops.aten.copy_.default(diagonal, arg0_1);  diagonal = copy = None
    diagonal_1 = torch.ops.aten.diagonal.default(zeros)
    add = torch.ops.aten.add_.Tensor(diagonal_1, arg0_1);  diagonal_1 = arg0_1 = add = None
    diagonal_2 = torch.ops.aten.diagonal.default(zeros);  zeros = None
    return diagonal_2
    """,
        )

        # Test 4: copy_() with different dtype, different shape
        self.assert_functionalization(f, torch.ones(1, dtype=torch.long))
        logs = self.get_logs(f, torch.ones(1, dtype=torch.long))
        self.assertExpectedInline(
            logs,
            """\



def forward(self, arg0_1):
    zeros = torch.ops.aten.zeros.default([2, 2], device = device(type='cpu'), pin_memory = False)
    diagonal_copy = torch.ops.aten.diagonal_copy.default(zeros)
    copy = torch.ops.aten.copy.default(diagonal_copy, arg0_1);  diagonal_copy = None
    diagonal_scatter = torch.ops.aten.diagonal_scatter.default(zeros, copy);  zeros = copy = None
    diagonal_copy_1 = torch.ops.aten.diagonal_copy.default(diagonal_scatter)
    add = torch.ops.aten.add.Tensor(diagonal_copy_1, arg0_1);  diagonal_copy_1 = arg0_1 = None
    diagonal_scatter_1 = torch.ops.aten.diagonal_scatter.default(diagonal_scatter, add);  diagonal_scatter = add = None
    diagonal_copy_2 = torch.ops.aten.diagonal_copy.default(diagonal_scatter_1);  diagonal_scatter_1 = None
    return diagonal_copy_2
    """,
        )

        reinplaced_logs = self.get_logs(
            f, torch.ones(1, dtype=torch.long), reapply_views=True, run_reinplace=True
        )
        self.assertExpectedInline(
            reinplaced_logs,
            """\



def forward(self, arg0_1):
    zeros = torch.ops.aten.zeros.default([2, 2], device = device(type='cpu'), pin_memory = False)
    diagonal = torch.ops.aten.diagonal.default(zeros)
    copy = torch.ops.aten.copy_.default(diagonal, arg0_1);  diagonal = copy = None
    diagonal_1 = torch.ops.aten.diagonal.default(zeros)
    add = torch.ops.aten.add_.Tensor(diagonal_1, arg0_1);  diagonal_1 = arg0_1 = add = None
    diagonal_2 = torch.ops.aten.diagonal.default(zeros);  zeros = None
    return diagonal_2
    """,
        )

    def test_expand_symint(self):
        # Once some existing SymInt bugs are ironed out, we should update
        # this test to plumb FakeSymbolicTensors through it
        def f(x):
            return x.expand(x.size(0), x.size(1))

        self.assert_functionalization(f, torch.ones(2, 2))
        logs = self.get_logs(f, torch.ones(2, 2))
        self.assertExpectedInline(
            logs,
            """\



def forward(self, arg0_1):
    expand_copy = torch.ops.aten.expand_copy.default(arg0_1, [2, 2]);  arg0_1 = None
    return expand_copy
    """,
        )

    def test_fill_(self):
        def f(x):
            y = x + x
            z = y.diagonal()
            z.fill_(0)
            return y

        self.assert_functionalization(f, torch.ones(2, 2))
        logs = self.get_logs(f, torch.ones(2, 2))
        self.assertExpectedInline(
            logs,
            """\



def forward(self, arg0_1):
    add = torch.ops.aten.add.Tensor(arg0_1, arg0_1);  arg0_1 = None
    diagonal_copy = torch.ops.aten.diagonal_copy.default(add)
    fill = torch.ops.aten.fill.Scalar(diagonal_copy, 0);  diagonal_copy = None
    diagonal_scatter = torch.ops.aten.diagonal_scatter.default(add, fill);  add = fill = None
    diagonal_copy_1 = torch.ops.aten.diagonal_copy.default(diagonal_scatter);  diagonal_copy_1 = None
    return diagonal_scatter
    """,
        )

        reinplaced_logs = self.get_logs(
            f, torch.ones(2, 2), reapply_views=True, run_reinplace=True
        )
        self.assertExpectedInline(
            reinplaced_logs,
            """\



def forward(self, arg0_1):
    add = torch.ops.aten.add.Tensor(arg0_1, arg0_1);  arg0_1 = None
    diagonal = torch.ops.aten.diagonal.default(add)
    fill = torch.ops.aten.fill_.Scalar(diagonal, 0);  diagonal = fill = None
    diagonal_1 = torch.ops.aten.diagonal.default(add);  diagonal_1 = None
    return add
    """,
        )

    def test_resize_smaller(self):
        def f(w):
            # Resizing to a smaller size doesn't affect storage
            x = w + 1
            y = x.view(4, 4)
            y.resize_(3, 3)
            y2 = y.view(-1)
            y2.add_(1)
            z = y + 1
            return z

        self.assert_functionalization(f, torch.ones(8, 2))
        logs = self.get_logs(f, torch.ones(8, 2))
        self.assertExpectedInline(
            logs,
            """\



def forward(self, arg0_1):
    add = torch.ops.aten.add.Tensor(arg0_1, 1);  arg0_1 = None
    view_copy = torch.ops.aten.view_copy.default(add, [4, 4])
    resize = torch.ops.aten.resize.default(view_copy, [3, 3]);  resize = None
    as_strided_copy = torch.ops.aten.as_strided_copy.default(view_copy, [3, 3], [3, 1]);  view_copy = None
    view_copy_1 = torch.ops.aten.view_copy.default(as_strided_copy, [-1]);  as_strided_copy = None
    add_1 = torch.ops.aten.add.Tensor(view_copy_1, 1);  view_copy_1 = None
    view_copy_2 = torch.ops.aten.view_copy.default(add, [4, 4]);  add = None
    as_strided_copy_1 = torch.ops.aten.as_strided_copy.default(view_copy_2, [3, 3], [3, 1]);  as_strided_copy_1 = None
    view_copy_3 = torch.ops.aten.view_copy.default(add_1, [3, 3]);  add_1 = None
    as_strided_scatter = torch.ops.aten.as_strided_scatter.default(view_copy_2, view_copy_3, [3, 3], [3, 1]);  view_copy_2 = view_copy_3 = None
    view_copy_4 = torch.ops.aten.view_copy.default(as_strided_scatter, [8, 2]);  as_strided_scatter = None
    view_copy_5 = torch.ops.aten.view_copy.default(view_copy_4, [4, 4])
    as_strided_copy_2 = torch.ops.aten.as_strided_copy.default(view_copy_5, [3, 3], [3, 1]);  view_copy_5 = None
    view_copy_6 = torch.ops.aten.view_copy.default(as_strided_copy_2, [-1]);  as_strided_copy_2 = view_copy_6 = None
    view_copy_7 = torch.ops.aten.view_copy.default(view_copy_4, [4, 4]);  view_copy_4 = None
    as_strided_copy_3 = torch.ops.aten.as_strided_copy.default(view_copy_7, [3, 3], [3, 1]);  view_copy_7 = None
    add_2 = torch.ops.aten.add.Tensor(as_strided_copy_3, 1);  as_strided_copy_3 = None
    return add_2
    """,
        )

        reinplaced_logs = self.get_logs(
            f, torch.ones(8, 2), reapply_views=True, run_reinplace=True
        )
        self.assertExpectedInline(
            reinplaced_logs,
            """\



def forward(self, arg0_1):
    add = torch.ops.aten.add.Tensor(arg0_1, 1);  arg0_1 = None
    view = torch.ops.aten.view.default(add, [4, 4])
    resize = torch.ops.aten.resize.default(view, [3, 3]);  resize = None
    as_strided = torch.ops.aten.as_strided.default(view, [3, 3], [3, 1]);  view = None
    view_1 = torch.ops.aten.view.default(as_strided, [-1]);  as_strided = None
    add_1 = torch.ops.aten.add_.Tensor(view_1, 1);  add_1 = None
    view_2 = torch.ops.aten.view.default(add, [4, 4]);  add = None
    as_strided_1 = torch.ops.aten.as_strided.default(view_2, [3, 3], [3, 1]);  as_strided_1 = None
    view_3 = torch.ops.aten.view.default(view_1, [3, 3]);  view_1 = view_3 = None
    view_4 = torch.ops.aten.view.default(view_2, [8, 2]);  view_2 = None
    view_5 = torch.ops.aten.view.default(view_4, [4, 4])
    as_strided_2 = torch.ops.aten.as_strided.default(view_5, [3, 3], [3, 1]);  view_5 = None
    view_6 = torch.ops.aten.view.default(as_strided_2, [-1]);  as_strided_2 = view_6 = None
    view_7 = torch.ops.aten.view.default(view_4, [4, 4]);  view_4 = None
    as_strided_3 = torch.ops.aten.as_strided.default(view_7, [3, 3], [3, 1]);  view_7 = None
    add_2 = torch.ops.aten.add_.Tensor(as_strided_3, 1);  add_2 = None
    return as_strided_3
    """,
        )

    def test_resize_same_size_diff_rank(self):
        def f(x):
            y = x.clone()
            y.resize_(25, 5)
            return y

        self.assert_functionalization(f, torch.ones(5, 5, 5))

    def test_resize_larger_valid(self):
        def f(x):
            y = x + 1
            # resizing a tensor to a larger size is only currently allowed
            # if the tensor-to-resize is not a view / has no outstanding views.
            # See Note [resize_() in functionalization pass]
            y.resize_(5, 5)
            y2 = y.view(25)
            # Do a mutation to ensure that aliases of the output of resize_()
            # propagate mutations correctly.
            # I'm using fill_ specifically because I want to guarantee that
            # none of the output has uninitialized memory at the end
            # (since these tests compare the data output against a reference impl)
            y2.fill_(1)
            out = y + 1
            return y, out

        self.assert_functionalization(f, torch.ones(8, 2))
        logs = self.get_logs(f, torch.ones(8, 2))
        self.assertExpectedInline(
            logs,
            """\



def forward(self, arg0_1):
    add = torch.ops.aten.add.Tensor(arg0_1, 1);  arg0_1 = None
    resize = torch.ops.aten.resize.default(add, [5, 5]);  add = None
    view_copy = torch.ops.aten.view_copy.default(resize, [25]);  resize = None
    fill = torch.ops.aten.fill.Scalar(view_copy, 1);  view_copy = None
    view_copy_1 = torch.ops.aten.view_copy.default(fill, [5, 5]);  fill = None
    view_copy_2 = torch.ops.aten.view_copy.default(view_copy_1, [25]);  view_copy_2 = None
    add_1 = torch.ops.aten.add.Tensor(view_copy_1, 1)
    return (view_copy_1, add_1)
    """,
        )

        reinplaced_logs = self.get_logs(
            f, torch.ones(8, 2), reapply_views=True, run_reinplace=True
        )
        self.assertExpectedInline(
            reinplaced_logs,
            """\



def forward(self, arg0_1):
    add = torch.ops.aten.add.Tensor(arg0_1, 1);  arg0_1 = None
    resize = torch.ops.aten.resize_.default(add, [5, 5]);  resize = None
    view = torch.ops.aten.view.default(add, [25]);  add = None
    fill = torch.ops.aten.fill_.Scalar(view, 1);  fill = None
    view_1 = torch.ops.aten.view.default(view, [5, 5]);  view = None
    view_2 = torch.ops.aten.view.default(view_1, [25]);  view_2 = None
    add_1 = torch.ops.aten.add.Tensor(view_1, 1)
    return (view_1, add_1)
    """,
        )

    def test_resize_larger_invalid(self):
        def f(x):
            y = x + 1
            z = y.view(4, 4)
            # resizing a tensor to a larger size is only currently allowed
            # if the tensor-to-resize is not a view / has no outstanding views.
            # See Note [resize_() in functionalization pass]
            # This should fail
            z.resize_(5, 5)
            z2 = z.view(25)
            z2.fill_(1)
            out = z + 1
            return y, out

        with self.assertRaisesRegex(
            RuntimeError,
            r"Attempted to resize a view tensor to a larger size. This is not allowed in the functionalization pass",
        ):
            self.assert_functionalization(f, torch.ones(8, 2))

    def test_nested_functions_propagate_updates(self):
        def g(x):
            # Create a view of x
            y = x[0]
            y.add_(1)
            # The view, y, gets deallocated at the end of this function

        def f(x):
            # Calling g(x) should mutate x
            g(x)
            # We expect x to be synced here, even though the alias created in g() has been deallocated!
            y = x + x
            return y

        self.assert_functionalization(f, torch.ones(2, 2))

    def test_mixed_wrappers_valid(self):
        def f(x, y):
            z = x + y
            z.add_(1)
            return z

        x1_not_functional = LoggingTensor(torch.ones(4))
        x2_functional = torch._to_functional_tensor(LoggingTensor(torch.ones(4)))

        with capture_logs() as logs:
            y = f(x1_not_functional, x2_functional)

        # Make sure that functionalization ran the "+" kernel
        # with a functional + non-functional tensor, and wrapped the output appropriately.
        self.assertExpectedInline(
            "\n".join(logs),
            """\
$2: f32[4] = torch._ops.aten.add.Tensor($0, $1)
$3: f32[4] = torch._ops.aten.add.Tensor($2, 1)""",
        )

    def test_mixed_wrappers_invalid(self):
        x1_not_functional = torch.ones(4)
        x2_functional = torch._to_functional_tensor(torch.ones(4))

        # When dealing with mixed functional + non functional tensors,
        # normal_tensor.add_(functional_tensor) is not valid
        # because normal_tensor would need to be "promoted" to a functional tensor.
        with self.assertRaises(RuntimeError):
            x1_not_functional.add_(x2_functional)

    def test_index_mutation_on_non_input(self):
        def f(x):
            tmp = torch.zeros(10)
            tmp[5].fill_(1)
            return tmp

        self.assert_functionalization(f, torch.ones(2))
        logs = self.get_logs(f, torch.ones(2))
        self.assertExpectedInline(
            logs,
            """\



def forward(self, arg0_1):
    zeros = torch.ops.aten.zeros.default([10], device = device(type='cpu'), pin_memory = False)
    select_copy = torch.ops.aten.select_copy.int(zeros, 0, 5)
    fill = torch.ops.aten.fill.Scalar(select_copy, 1);  select_copy = None
    select_scatter = torch.ops.aten.select_scatter.default(zeros, fill, 0, 5);  zeros = fill = None
    select_copy_1 = torch.ops.aten.select_copy.int(select_scatter, 0, 5);  select_copy_1 = None
    return select_scatter
    """,
        )

        reinplaced_logs = self.get_logs(
            f, torch.ones(2), reapply_views=True, run_reinplace=True
        )
        self.assertExpectedInline(
            reinplaced_logs,
            """\



def forward(self, arg0_1):
    zeros = torch.ops.aten.zeros.default([10], device = device(type='cpu'), pin_memory = False)
    select = torch.ops.aten.select.int(zeros, 0, 5)
    fill = torch.ops.aten.fill_.Scalar(select, 1);  select = fill = None
    select_1 = torch.ops.aten.select.int(zeros, 0, 5);  select_1 = None
    return zeros
    """,
        )

    def test_instance_norm(self):
        size = 100

        def f(x, running_mean, running_var):
            with enable_python_dispatcher():
                return torch.instance_norm(
                    x,
                    None,
                    None,
                    running_mean,
                    running_var,
                    use_input_stats=True,
                    momentum=0.1,
                    eps=1e-5,
                    cudnn_enabled=False,
                )

        self.assert_functionalization(
            f, torch.randn(20, size, 35, 45), torch.zeros(size), torch.ones(size)
        )
        # On Windows, for instance_norm, the alias_copy's are reordered to come right before they need to be used
        # whereas on other platforms, the alias_copy's are before the view_copy's.
        # e.g., the alias_copy after the getitem_4 assignment would be moved to be right before the copy assignment.
        if not IS_WINDOWS:
            logs = self.get_logs(
                f, torch.randn(20, size, 35, 45), torch.zeros(size), torch.ones(size)
            )
            self.assertExpectedInline(
                logs,
                """\



def forward(self, arg0_1, arg1_1, arg2_1):
    repeat = torch.ops.aten.repeat.default(arg1_1, [20])
    repeat_1 = torch.ops.aten.repeat.default(arg2_1, [20])
    view_copy = torch.ops.aten.view_copy.default(arg0_1, [1, 2000, 35, 45]);  arg0_1 = None
    empty = torch.ops.aten.empty.memory_format([0], dtype = torch.uint8, layout = torch.strided, device = device(type='cpu'));  empty = None
    _native_batch_norm_legit_functional = torch.ops.aten._native_batch_norm_legit_functional.default(view_copy, None, None, repeat, repeat_1, True, 0.1, 1e-05);  view_copy = repeat = repeat_1 = None
    getitem = _native_batch_norm_legit_functional[0]
    getitem_1 = _native_batch_norm_legit_functional[1];  getitem_1 = None
    getitem_2 = _native_batch_norm_legit_functional[2];  getitem_2 = None
    getitem_3 = _native_batch_norm_legit_functional[3]
    getitem_4 = _native_batch_norm_legit_functional[4];  _native_batch_norm_legit_functional = None
    alias_copy = torch.ops.aten.alias_copy.default(arg1_1)
    view_copy_1 = torch.ops.aten.view_copy.default(getitem_3, [20, 100]);  view_copy_1 = None
    view_copy_2 = torch.ops.aten.view_copy.default(getitem_3, [20, 100]);  getitem_3 = None
    mean = torch.ops.aten.mean.dim(view_copy_2, [0]);  view_copy_2 = None
    copy = torch.ops.aten.copy.default(alias_copy, mean);  alias_copy = mean = None
    alias_copy_1 = torch.ops.aten.alias_copy.default(copy);  copy = None
    alias_copy_2 = torch.ops.aten.alias_copy.default(alias_copy_1);  alias_copy_2 = None
    alias_copy_3 = torch.ops.aten.alias_copy.default(arg2_1)
    view_copy_3 = torch.ops.aten.view_copy.default(getitem_4, [20, 100]);  view_copy_3 = None
    view_copy_4 = torch.ops.aten.view_copy.default(getitem_4, [20, 100]);  getitem_4 = None
    mean_1 = torch.ops.aten.mean.dim(view_copy_4, [0]);  view_copy_4 = None
    copy_1 = torch.ops.aten.copy.default(alias_copy_3, mean_1);  alias_copy_3 = mean_1 = None
    alias_copy_4 = torch.ops.aten.alias_copy.default(copy_1);  copy_1 = None
    alias_copy_5 = torch.ops.aten.alias_copy.default(alias_copy_4);  alias_copy_5 = None
    view_copy_5 = torch.ops.aten.view_copy.default(getitem, [20, 100, 35, 45]);  getitem = None
    copy_ = torch.ops.aten.copy_.default(arg1_1, alias_copy_1);  arg1_1 = alias_copy_1 = copy_ = None
    copy__1 = torch.ops.aten.copy_.default(arg2_1, alias_copy_4);  arg2_1 = alias_copy_4 = copy__1 = None
    return view_copy_5
    """,
            )

            reinplaced_logs = self.get_logs(
                f,
                torch.randn(20, size, 35, 45),
                torch.zeros(size),
                torch.ones(size),
                reapply_views=True,
                run_reinplace=True,
            )
            self.assertExpectedInline(
                reinplaced_logs,
                """\



def forward(self, arg0_1, arg1_1, arg2_1):
    repeat = torch.ops.aten.repeat.default(arg1_1, [20])
    repeat_1 = torch.ops.aten.repeat.default(arg2_1, [20])
    view = torch.ops.aten.view.default(arg0_1, [1, 2000, 35, 45]);  arg0_1 = None
    empty = torch.ops.aten.empty.memory_format([0], dtype = torch.uint8, layout = torch.strided, device = device(type='cpu'));  empty = None
    _native_batch_norm_legit_functional = torch.ops.aten._native_batch_norm_legit_functional.default(view, None, None, repeat, repeat_1, True, 0.1, 1e-05);  view = repeat = repeat_1 = None
    getitem = _native_batch_norm_legit_functional[0]
    getitem_1 = _native_batch_norm_legit_functional[1];  getitem_1 = None
    getitem_2 = _native_batch_norm_legit_functional[2];  getitem_2 = None
    getitem_3 = _native_batch_norm_legit_functional[3]
    getitem_4 = _native_batch_norm_legit_functional[4];  _native_batch_norm_legit_functional = None
    alias = torch.ops.aten.alias.default(arg1_1)
    view_1 = torch.ops.aten.view.default(getitem_3, [20, 100]);  view_1 = None
    view_2 = torch.ops.aten.view.default(getitem_3, [20, 100]);  getitem_3 = None
    mean = torch.ops.aten.mean.dim(view_2, [0]);  view_2 = None
    copy = torch.ops.aten.copy.default(alias, mean);  alias = mean = None
    alias_1 = torch.ops.aten.alias.default(copy);  copy = None
    alias_2 = torch.ops.aten.alias.default(alias_1);  alias_2 = None
    alias_3 = torch.ops.aten.alias.default(arg2_1)
    view_3 = torch.ops.aten.view.default(getitem_4, [20, 100]);  view_3 = None
    view_4 = torch.ops.aten.view.default(getitem_4, [20, 100]);  getitem_4 = None
    mean_1 = torch.ops.aten.mean.dim(view_4, [0]);  view_4 = None
    copy_1 = torch.ops.aten.copy.default(alias_3, mean_1);  alias_3 = mean_1 = None
    alias_4 = torch.ops.aten.alias.default(copy_1);  copy_1 = None
    alias_5 = torch.ops.aten.alias.default(alias_4);  alias_5 = None
    view_5 = torch.ops.aten.view.default(getitem, [20, 100, 35, 45]);  getitem = None
    copy_ = torch.ops.aten.copy_.default(arg1_1, alias_1);  arg1_1 = alias_1 = copy_ = None
    copy__1 = torch.ops.aten.copy_.default(arg2_1, alias_4);  arg2_1 = alias_4 = copy__1 = None
    return view_5
    """,
            )

    def test_mutation_overlapping_mem(self):
        def fn(x):
            # x: (1, 5)
            t1 = torch.add(x, x)
            t2 = t1.unfold(1, 3, 2)
            t3 = t2.abs_()
            return t3

        with self.assertRaisesRegex(
            RuntimeError,
            r"encountered a tensor being mutated that has internal overlap",
        ):
            x = torch.ones(1, 5)
            out = _functionalize(fn, reapply_views=True, crossref=False)(x)

    def _assert_unfold_mutation(self, f, *inpts):
        # unfold_copy has different strides from the eager view in crossref mode.
        if not self.crossref:
            self.assert_functionalization(f, *inpts, reapply_views=False)
        self.assert_functionalization(f, *inpts, reapply_views=True)

    def test_unfold_with_gaps_inplace_keeps_uncovered_elements(self):
        def f(x):
            v = x.unfold(1, 1, 5)
            v.add_(v)
            return x

        self._assert_unfold_mutation(f, torch.arange(1, 25).reshape(4, 6))

    def test_unfold_with_gaps_inplace_dims_and_steps(self):
        def make_f(dim, size, step):
            def f(x):
                v = x.unfold(dim, size, step)
                v.mul_(2)
                return x

            return f

        x = torch.arange(1, 43).reshape(7, 6)
        cases = [
            # size == step, 7 is not a multiple of 2: the last row is uncovered
            (0, 2, 2),
            (-1, 2, 3),  # size < step
            (0, 3, 4),
            (1, 1, 6),  # a single window
            (1, 2, 2),  # control: the windows tile the dim exactly, no gap
            (-2, 1, 1),  # control: every element is its own window
        ]
        for dim, size, step in cases:
            with self.subTest(dim=dim, size=size, step=step):
                self._assert_unfold_mutation(make_f(dim, size, step), x)

    def test_unfold_empty_windows(self):
        def scalar(x):
            x.unfold(0, 0, 1).add_(1)
            return x

        for reapply_views in (False, True):
            self.assert_functionalization(
                scalar, torch.tensor(5.0), reapply_views=reapply_views
            )

        def empty(x):
            x.unfold(1, 1, 5).add_(1)
            return x

        # An empty base needs no mask, even if the unfolded dimension is large.
        logs = self.get_logs(empty, torch.empty(0, 101), reapply_views=True)
        self.assertNotIn("aten.arange", logs)
        # The disjoint unfold_backward decomposition also allocates an arange.
        self.assertNotIn("aten.unfold_backward", logs)

    def test_unfold_with_gaps_inplace_1d_base(self):
        def f(x):
            v = x.unfold(0, 2, 3)
            v.mul_(2)
            return x

        self._assert_unfold_mutation(f, torch.arange(1, 12))

    def test_unfold_with_gaps_inplace_noncontiguous_base(self):
        def f(x):
            v = x.t().unfold(0, 2, 3)
            v.mul_(2)
            return x

        self._assert_unfold_mutation(f, torch.arange(1, 31).reshape(5, 6))

    def test_unfold_with_gaps_inplace_storage_offset(self):
        def f(x):
            v = x[1:].unfold(0, 2, 3)
            v.mul_(2)
            return x

        self._assert_unfold_mutation(f, torch.arange(1, 12))

    def test_unfold_inplace_graph_gap_vs_exact_tiling(self):
        def make_f(size, step):
            def f(x):
                x.unfold(1, size, step).mul_(2)
                return x

            return f

        x = torch.arange(1, 25).reshape(4, 6)
        self.assertExpectedInline(
            self.get_logs(make_f(2, 2), x, reapply_views=True),
            """\



def forward(self, arg0_1):
    unfold = torch.ops.aten.unfold.default(arg0_1, 1, 2, 2)
    mul = torch.ops.aten.mul.Tensor(unfold, 2);  unfold = None
    unfold_backward = torch.ops.aten.unfold_backward.default(mul, [4, 6], 1, 2, 2);  mul = None
    unfold_1 = torch.ops.aten.unfold.default(unfold_backward, 1, 2, 2);  unfold_1 = None
    copy_ = torch.ops.aten.copy_.default(arg0_1, unfold_backward);  arg0_1 = copy_ = None
    return unfold_backward
    """,
        )
        self.assertExpectedInline(
            self.get_logs(make_f(1, 5), x, reapply_views=True),
            """\



def forward(self, arg0_1):
    unfold = torch.ops.aten.unfold.default(arg0_1, 1, 1, 5)
    mul = torch.ops.aten.mul.Tensor(unfold, 2);  unfold = None
    arange = torch.ops.aten.arange.default(6, dtype = torch.int64, layout = torch.strided, device = device(type='cpu'))
    lt = torch.ops.aten.lt.Scalar(arange, 6)
    remainder = torch.ops.aten.remainder.Scalar(arange, 5);  arange = None
    lt_1 = torch.ops.aten.lt.Scalar(remainder, 1);  remainder = None
    logical_and = torch.ops.aten.logical_and.default(lt_1, lt);  lt_1 = lt = None
    unfold_backward = torch.ops.aten.unfold_backward.default(mul, [4, 6], 1, 1, 5);  mul = None
    view = torch.ops.aten.view.default(logical_and, [1, 6]);  logical_and = None
    where = torch.ops.aten.where.self(view, unfold_backward, arg0_1);  view = unfold_backward = None
    unfold_1 = torch.ops.aten.unfold.default(where, 1, 1, 5);  unfold_1 = None
    copy_ = torch.ops.aten.copy_.default(arg0_1, where);  arg0_1 = copy_ = None
    return where
    """,
        )

        self.assertExpectedInline(
            self.get_logs(make_f(2, 2), x, reapply_views=False),
            """\



def forward(self, arg0_1):
    unfold_copy = torch.ops.aten.unfold_copy.default(arg0_1, 1, 2, 2)
    mul = torch.ops.aten.mul.Tensor(unfold_copy, 2);  unfold_copy = None
    unfold_backward = torch.ops.aten.unfold_backward.default(mul, [4, 6], 1, 2, 2);  mul = None
    unfold_copy_1 = torch.ops.aten.unfold_copy.default(unfold_backward, 1, 2, 2);  unfold_copy_1 = None
    copy_ = torch.ops.aten.copy_.default(arg0_1, unfold_backward);  arg0_1 = copy_ = None
    return unfold_backward
    """,
        )

        if self.crossref:
            # unfold_copy has different strides from the eager unfold view.
            return

        self.assertExpectedInline(
            self.get_logs(make_f(1, 5), x, reapply_views=False),
            """\



def forward(self, arg0_1):
    unfold_copy = torch.ops.aten.unfold_copy.default(arg0_1, 1, 1, 5)
    mul = torch.ops.aten.mul.Tensor(unfold_copy, 2);  unfold_copy = None
    arange = torch.ops.aten.arange.default(6, dtype = torch.int64, layout = torch.strided, device = device(type='cpu'))
    lt = torch.ops.aten.lt.Scalar(arange, 6)
    remainder = torch.ops.aten.remainder.Scalar(arange, 5);  arange = None
    lt_1 = torch.ops.aten.lt.Scalar(remainder, 1);  remainder = None
    logical_and = torch.ops.aten.logical_and.default(lt_1, lt);  lt_1 = lt = None
    unfold_backward = torch.ops.aten.unfold_backward.default(mul, [4, 6], 1, 1, 5);  mul = None
    view_copy = torch.ops.aten.view_copy.default(logical_and, [1, 6]);  logical_and = None
    where = torch.ops.aten.where.self(view_copy, unfold_backward, arg0_1);  view_copy = unfold_backward = None
    unfold_copy_1 = torch.ops.aten.unfold_copy.default(where, 1, 1, 5);  unfold_copy_1 = None
    copy_ = torch.ops.aten.copy_.default(arg0_1, where);  arg0_1 = copy_ = None
    return where
    """,
        )

    def test_unfold_with_gaps_inplace_dtypes(self):
        def f(x):
            v = x.unfold(0, 2, 3)
            v.copy_(v.flip(1))
            v.zero_() if x.dtype == torch.bool else v.add_(1)
            return x

        for dtype in (torch.bool, torch.float16, torch.int64):
            with self.subTest(dtype=dtype):
                self._assert_unfold_mutation(f, torch.arange(1, 11).to(dtype))

    def test_unfold_single_window_index_fill_keeps_rest(self):
        def f(x, idx):
            v = x.view(24).unfold(0, 8, 24)
            v.index_fill_(1, idx, -1)
            return x

        for reapply_views in (False, True):
            self.assert_functionalization(
                f,
                torch.arange(1, 25).reshape(4, 6),
                torch.tensor([0, 3]),
                reapply_views=reapply_views,
            )

    def test_unfold_with_gaps_inplace_vmap(self):
        def f(x):
            v = x.unfold(1, 1, 5)
            v.mul_(2)
            return x

        x = torch.arange(1, 49).reshape(2, 4, 6)
        expected = torch.func.vmap(f)(x.clone())
        with enable_crossref_functionalize() if self.crossref else nullcontext():
            out = torch.func.vmap(torch.func.functionalize(f))(x.clone())
        self.assertEqual(out, expected)

    def test_batch_norm(self):
        def f(x, running_mean, running_var):
            with enable_python_dispatcher():
                return torch.batch_norm(
                    x, None, None, running_mean, running_var, True, 0.1, 1e-5, False
                )

        self.assert_functionalization(
            f, torch.randn(20, 100, 35, 45), torch.zeros(100), torch.ones(100)
        )
        logs = self.get_logs(
            f, torch.randn(20, 100, 35, 45), torch.zeros(100), torch.ones(100)
        )
        self.assertExpectedInline(
            logs,
            """\



def forward(self, arg0_1, arg1_1, arg2_1):
    empty = torch.ops.aten.empty.memory_format([0], dtype = torch.uint8, layout = torch.strided, device = device(type='cpu'));  empty = None
    _native_batch_norm_legit_functional = torch.ops.aten._native_batch_norm_legit_functional.default(arg0_1, None, None, arg1_1, arg2_1, True, 0.1, 1e-05);  arg0_1 = None
    getitem = _native_batch_norm_legit_functional[0]
    getitem_1 = _native_batch_norm_legit_functional[1];  getitem_1 = None
    getitem_2 = _native_batch_norm_legit_functional[2];  getitem_2 = None
    getitem_3 = _native_batch_norm_legit_functional[3]
    getitem_4 = _native_batch_norm_legit_functional[4];  _native_batch_norm_legit_functional = None
    copy_ = torch.ops.aten.copy_.default(arg1_1, getitem_3);  arg1_1 = getitem_3 = copy_ = None
    copy__1 = torch.ops.aten.copy_.default(arg2_1, getitem_4);  arg2_1 = getitem_4 = copy__1 = None
    return getitem
    """,
        )

        reinplaced_logs = self.get_logs(
            f,
            torch.randn(20, 100, 35, 45),
            torch.zeros(100),
            torch.ones(100),
            reapply_views=True,
            run_reinplace=True,
        )
        self.assertExpectedInline(
            reinplaced_logs,
            """\



def forward(self, arg0_1, arg1_1, arg2_1):
    empty = torch.ops.aten.empty.memory_format([0], dtype = torch.uint8, layout = torch.strided, device = device(type='cpu'));  empty = None
    _native_batch_norm_legit_functional = torch.ops.aten._native_batch_norm_legit_functional.default(arg0_1, None, None, arg1_1, arg2_1, True, 0.1, 1e-05);  arg0_1 = None
    getitem = _native_batch_norm_legit_functional[0]
    getitem_1 = _native_batch_norm_legit_functional[1];  getitem_1 = None
    getitem_2 = _native_batch_norm_legit_functional[2];  getitem_2 = None
    getitem_3 = _native_batch_norm_legit_functional[3]
    getitem_4 = _native_batch_norm_legit_functional[4];  _native_batch_norm_legit_functional = None
    copy_ = torch.ops.aten.copy_.default(arg1_1, getitem_3);  arg1_1 = getitem_3 = copy_ = None
    copy__1 = torch.ops.aten.copy_.default(arg2_1, getitem_4);  arg2_1 = getitem_4 = copy__1 = None
    return getitem
    """,
        )

    # This tests our python shims around C++ Functionalization: FunctionalTensor and FunctionalTensorMode
    def test_python_functionalization(self):
        def f(x):
            x_view = x.view(-1)
            x.mul_(2)
            return x_view + 1

        def f_functionalized(x):
            # Note [Disabling Functionalize TLS Above Python Functionalization]
            # This UX is pretty annoying (although python functionalization's main customer is AOTAutograd,
            # and is not really advertised as a user API).
            # We need to explicitly disable functionalization when using python FunctionalTensor and FunctionalTensorMode.
            # Why? FunctionalTensor is a wrapper tensor that holds an inner FunctionalTensorWrapper.
            # Since the inner tensor has `DispatchKey.Functionalize` in its keyset, then by default,
            # our FunctionalTensor will inherit the same keyset.
            # We don't have an easy way of directly mutating a tensor's keyset from python,
            # so globally disabling functionalization here is easier.
            maybe_disable = torch._C._ExcludeDispatchKeyGuard(
                torch._C.DispatchKeySet(torch._C.DispatchKey.Functionalize)
            )
            with maybe_disable, FunctionalTensorMode():
                x_wrapped = FunctionalTensor.to_functional(x)
                out_wrapped = f(x_wrapped)
            out_unwrapped = out_wrapped.elem
            torch._sync(out_unwrapped)
            return torch._from_functional_tensor(out_unwrapped)

        # Make a non-leaf
        x = torch.randn(2, requires_grad=True) + 1
        fx_g = make_fx(f_functionalized)(x)
        # NB: view_1 below is expected (though unused) due to view replay. AOTAutograd runs a
        # DCE pass that will remove nodes like this later on.
        self.assertExpectedInline(
            fx_g.code.strip(),
            """\
def forward(self, x_1):
    view = torch.ops.aten.view.default(x_1, [-1]);  view = None
    mul = torch.ops.aten.mul.Tensor(x_1, 2);  x_1 = None
    view_1 = torch.ops.aten.view.default(mul, [-1]);  view_1 = None
    view_2 = torch.ops.aten.view.default(mul, [-1]);  mul = None
    add = torch.ops.aten.add.Tensor(view_2, 1);  view_2 = None
    return add""",
        )

    def test_python_functionalization_zero_tensor(self):
        def f(x):
            y = torch.ops.aten._efficientzerotensor([4])
            out = x + y
            out.mul_(2)
            return out

        x = torch.randn(4)
        out_ref = f(x)
        out_test = dispatch_functionalize(f)(x)
        out_test_cpp = _functionalize(
            f, reapply_views=True, crossref=False, skip_input_mutations=True
        )(x)
        self.assertEqual(out_ref, out_test)
        self.assertEqual(out_ref, out_test_cpp)
        fx_g = make_fx(dispatch_functionalize(f))(x)
        fx_g_cpp = make_fx(
            _functionalize(
                f, reapply_views=True, crossref=False, skip_input_mutations=True
            )
        )(x)
        self.assertEqual(fx_g_cpp.code.strip(), fx_g.code.strip())

    def _assert_functional_decomp_graph(
        self, fx_g, *, expected_ops=(), forbidden_ops=()
    ):
        ops = {node.target for node in fx_g.graph.nodes if node.op == "call_function"}
        for op in expected_ops:
            self.assertIn(op, ops)
        for op in forbidden_ops:
            self.assertNotIn(op, ops)
        self.assertFalse(
            any(
                isinstance(op, torch._ops.OpOverload) and op._schema.is_mutable
                for op in ops
            )
        )

    def test_python_functionalization_proxy_decomposition_table(self):
        def f(x):
            return torch.neg(x)

        decomp_layers_seen = []

        def neg_decomp(x):
            proxy_mode = get_proxy_mode()
            if proxy_mode is None:
                raise AssertionError("Expected proxy mode")
            decomp_layers_seen.append(proxy_mode.decomp_layers)
            out = torch.zeros_like(x)
            out.view(-1).sub_(x.view(-1))
            return out

        x = torch.randn(2, 3)
        fx_g = make_fx(
            dispatch_functionalize(f),
            decomposition_table={torch.ops.aten.neg.default: neg_decomp},
        )(x)

        self.assertEqual(fx_g(x), f(x))
        self.assertEqual(decomp_layers_seen, [1])
        self._assert_functional_decomp_graph(
            fx_g,
            expected_ops=(torch.ops.aten.sub.Tensor,),
            forbidden_ops=(torch.ops.aten.neg.default, torch.ops.aten.sub_.Tensor),
        )

    def test_python_functionalization_pre_dispatch_decomposition(self):
        def f(x):
            return torch.neg(x)

        def neg_decomp(x):
            out = torch.zeros_like(x)
            out.view(-1).sub_(x.view(-1))
            return out

        x = torch.randn(2, 3)
        mode = FunctionalTensorMode(pre_dispatch=True)
        with enable_python_dispatcher():
            fx_g = make_fx(
                dispatch_functionalize(f, mode),
                pre_dispatch=True,
                decomposition_table={torch.ops.aten.neg.default: neg_decomp},
            )(x)

        self.assertEqual(fx_g(x), f(x))
        self._assert_functional_decomp_graph(
            fx_g,
            expected_ops=(torch.ops.aten.sub.Tensor,),
            forbidden_ops=(torch.ops.aten.neg.default, torch.ops.aten.sub_.Tensor),
        )

        # In-place add_ under pre_dispatch=True with a mutating custom decomp
        # for aten.add.Tensor must also functionalize cleanly without corrupting
        # pre-dispatch mode slots.
        def add_decomp(a, b, *, alpha=1):
            out = torch.empty_like(a)
            out.copy_(a)
            out.sub_(b * (-alpha))
            return out

        def f_add_(a, b):
            z = a.clone()
            z.add_(b)
            return z

        y = torch.randn(2, 3)
        mode_inplace = FunctionalTensorMode(pre_dispatch=True)
        with enable_python_dispatcher():
            fx_add = make_fx(
                dispatch_functionalize(f_add_, mode_inplace),
                pre_dispatch=True,
                decomposition_table={torch.ops.aten.add.Tensor: add_decomp},
            )(x, y)

        self.assertEqual(fx_add(x, y), f_add_(x, y))
        self._assert_functional_decomp_graph(
            fx_add,
            expected_ops=(torch.ops.aten.copy.default, torch.ops.aten.sub.Tensor),
            forbidden_ops=(torch.ops.aten.add.Tensor, torch.ops.aten.add_.Tensor),
        )

    def test_python_functionalization_reenter_make_fx_subgraph_decomp_table(self):
        from torch._higher_order_ops.utils import reenter_make_fx

        def outer_neg_decomp(x):
            out = torch.zeros_like(x)
            out.sub_(x)
            return out

        def inner_neg_decomp(x):
            out = torch.zeros_like(x)
            out.add_(x)
            out.mul_(-1)
            return out

        mode = FunctionalTensorMode()
        subgraphs = []

        def f(x):
            def sub_fn(y):
                return torch.neg(y)

            x_unwrapped = x.from_functional()
            with disable_functional_mode():
                subgraphs.append(
                    reenter_make_fx(
                        dispatch_functionalize(sub_fn, mode),
                        subgraph_decomp_table={},
                    )(x_unwrapped)
                )
                subgraphs.append(
                    reenter_make_fx(
                        dispatch_functionalize(sub_fn, mode),
                        subgraph_decomp_table={
                            torch.ops.aten.neg.default: inner_neg_decomp
                        },
                    )(x_unwrapped)
                )
            return torch.neg(x)

        x = torch.randn(4)
        fx_g = make_fx(
            dispatch_functionalize(f, mode),
            decomposition_table={torch.ops.aten.neg.default: outer_neg_decomp},
        )(x)

        self.assertEqual(fx_g(x), -x)
        self._assert_functional_decomp_graph(
            fx_g,
            expected_ops=(torch.ops.aten.sub.Tensor,),
            forbidden_ops=(torch.ops.aten.neg.default, torch.ops.aten.sub_.Tensor),
        )

        # Subgraph with empty decomp table must not inherit outer decomps.
        self.assertEqual(subgraphs[0](x), -x)
        self._assert_functional_decomp_graph(
            subgraphs[0],
            expected_ops=(torch.ops.aten.neg.default,),
        )

        # Subgraph with custom mutable decomp must functionalize its mutations.
        self.assertEqual(subgraphs[1](x), -x)
        self._assert_functional_decomp_graph(
            subgraphs[1],
            expected_ops=(torch.ops.aten.add.Tensor,),
            forbidden_ops=(
                torch.ops.aten.neg.default,
                torch.ops.aten.add_.Tensor,
                torch.ops.aten.mul_.Tensor,
            ),
        )

    def test_python_functionalization_conditional_decomp_not_implemented(self):
        def f(x):
            return torch.neg(x)

        calls = 0

        def conditional_neg_decomp(x):
            nonlocal calls
            calls += 1
            if isinstance(x, FunctionalTensor):
                return NotImplemented
            out = torch.zeros_like(x)
            out.sub_(x)
            return out

        x = torch.randn(4)
        fx_g = make_fx(
            dispatch_functionalize(f),
            decomposition_table={torch.ops.aten.neg.default: conditional_neg_decomp},
        )(x)

        self.assertEqual(calls, 1)
        self.assertEqual(fx_g(x), f(x))
        self._assert_functional_decomp_graph(
            fx_g,
            expected_ops=(torch.ops.aten.neg.default,),
            forbidden_ops=(torch.ops.aten.sub_.Tensor,),
        )

        # Distinct T1 on FunctionalTensorMode returning NotImplemented must not
        # suppress a different T2 entry on ProxyTorchDispatchMode, and T2's
        # mutations must still be functionalized.
        t1_calls = 0
        t2_calls = 0

        def t1_neg(x):
            nonlocal t1_calls
            t1_calls += 1
            return NotImplemented

        def t2_neg(x):
            nonlocal t2_calls
            t2_calls += 1
            out = torch.zeros_like(x)
            out.sub_(x)
            return out

        mode = FunctionalTensorMode(
            decomposition_table={torch.ops.aten.neg.default: t1_neg}
        )
        fx_g2 = make_fx(
            dispatch_functionalize(f, mode),
            decomposition_table={torch.ops.aten.neg.default: t2_neg},
        )(x)
        self.assertEqual(t1_calls, 1)
        self.assertEqual(t2_calls, 1)
        self.assertEqual(fx_g2(x), f(x))
        self._assert_functional_decomp_graph(
            fx_g2,
            expected_ops=(torch.ops.aten.sub.Tensor,),
            forbidden_ops=(torch.ops.aten.neg.default, torch.ops.aten.sub_.Tensor),
        )

        # For in-place calls (add_ -> add), an explicit FunctionalTensorMode
        # table T1 must still take precedence over ProxyTorchDispatchMode table
        # T2, matching out-of-place dispatch priority.
        t1_add_calls = 0
        t2_add_calls = 0

        def t1_add(a, b, *, alpha=1):
            nonlocal t1_add_calls
            t1_add_calls += 1
            out = torch.empty_like(a)
            out.copy_(a)
            out.sub_(b * (-alpha))
            return out

        def t2_add(a, b, *, alpha=1):
            nonlocal t2_add_calls
            t2_add_calls += 1
            return a + b * alpha

        def f_add_(a, b):
            z = a.clone()
            z.add_(b)
            return z

        y = torch.randn(4)
        mode_t1 = FunctionalTensorMode(
            decomposition_table={torch.ops.aten.add.Tensor: t1_add}
        )
        fx_g3 = make_fx(
            dispatch_functionalize(f_add_, mode_t1),
            decomposition_table={torch.ops.aten.add.Tensor: t2_add},
        )(x, y)
        self.assertEqual(t1_add_calls, 1)
        self.assertEqual(t2_add_calls, 0)
        self.assertEqual(fx_g3(x, y), f_add_(x, y))
        self._assert_functional_decomp_graph(
            fx_g3,
            expected_ops=(torch.ops.aten.copy.default, torch.ops.aten.sub.Tensor),
            forbidden_ops=(torch.ops.aten.add.Tensor, torch.ops.aten.add_.Tensor),
        )

    def test_python_functionalization_inplace_and_emitted_op_decomposition(self):
        # 1. In-place add_ lowers to aten.add.Tensor inside C++ functionalization;
        # a mutating custom decomp for aten.add.Tensor must still be functionalized.
        def add_decomp(a, b, *, alpha=1):
            out = torch.empty_like(a)
            out.copy_(a)
            out.sub_(b * (-alpha))
            return out

        def f_add_(x, y):
            z = x.clone()
            z.add_(y)
            return z

        x = torch.randn(4, 3)
        y = torch.randn(4, 3)
        fx_add = make_fx(
            dispatch_functionalize(f_add_),
            decomposition_table={torch.ops.aten.add.Tensor: add_decomp},
        )(x, y)
        self.assertEqual(fx_add(x, y), f_add_(x, y))
        self._assert_functional_decomp_graph(
            fx_add,
            expected_ops=(torch.ops.aten.copy.default, torch.ops.aten.sub.Tensor),
            forbidden_ops=(torch.ops.aten.add.Tensor, torch.ops.aten.add_.Tensor),
        )

        # 2. x[idx] = val dispatches aten.index_put_.default -> aten.index_put.default.
        def index_put_decomp(self, indices, values, accumulate=False):
            out = self.clone()
            out.index_copy_(0, indices[0], values)
            return out

        def f_index_put_(x, idx, val):
            z = x.clone()
            z[idx] = val
            return z

        idx = torch.tensor([0, 2])
        val = torch.randn(2, 3)
        fx_ip = make_fx(
            dispatch_functionalize(f_index_put_),
            decomposition_table={torch.ops.aten.index_put.default: index_put_decomp},
        )(x, idx, val)
        self.assertEqual(fx_ip(x, idx, val), f_index_put_(x, idx, val))
        self._assert_functional_decomp_graph(
            fx_ip,
            expected_ops=(torch.ops.aten.index_copy.default,),
            forbidden_ops=(
                torch.ops.aten.index_put.default,
                torch.ops.aten.index_put_.default,
            ),
        )

        # 3. View mutation emits aten.slice_scatter.default from functionalization itself.
        def slice_scatter_decomp(self, src, dim=0, start=None, end=None, step=1):
            out = self.clone()
            idx_t = torch.arange(start or 0, end, step, device=self.device)
            out.index_copy_(dim, idx_t, src)
            return out

        def f_slice_mut(x, src):
            z = x.clone()
            z[:2].copy_(src)
            return z

        fx_ss = make_fx(
            dispatch_functionalize(f_slice_mut),
            decomposition_table={
                torch.ops.aten.slice_scatter.default: slice_scatter_decomp
            },
        )(x, val)
        self.assertEqual(fx_ss(x, val), f_slice_mut(x, val))
        self._assert_functional_decomp_graph(
            fx_ss,
            expected_ops=(torch.ops.aten.index_copy.default,),
            forbidden_ops=(torch.ops.aten.slice_scatter.default,),
        )

    def test_python_functionalization_decomposition_preserves_original_aten(self):
        def f(x):
            return torch.neg(x)

        def neg_decomp(x):
            out = torch.zeros_like(x)
            out.sub_(x)
            return out

        x = torch.randn(4)
        with torch.fx.traceback.preserve_node_meta():
            fx_g = make_fx(
                dispatch_functionalize(f),
                decomposition_table={torch.ops.aten.neg.default: neg_decomp},
            )(x)

        self.assertEqual(fx_g(x), f(x))
        sub_nodes = [
            node
            for node in fx_g.graph.nodes
            if node.op == "call_function" and node.target is torch.ops.aten.sub.Tensor
        ]
        self.assertTrue(sub_nodes)
        for node in sub_nodes:
            self.assertIs(node.meta.get("original_aten"), torch.ops.aten.neg.default)

    def test_python_functionalization_decompose_context_manager(self):
        def neg_decomp(x):
            out = torch.zeros_like(x)
            out.sub_(x)
            return out

        def f(x):
            with decompose({torch.ops.aten.neg.default: neg_decomp}):
                return torch.neg(x)

        x = torch.randn(4)
        mode = FunctionalTensorMode(decomposition_table={})
        fx_g = make_fx(dispatch_functionalize(f, mode), decomposition_table={})(x)

        self.assertEqual(fx_g(x), -x)
        self.assertEqual(mode.decomposition_table, {})
        self._assert_functional_decomp_graph(
            fx_g,
            expected_ops=(torch.ops.aten.sub.Tensor,),
            forbidden_ops=(torch.ops.aten.neg.default, torch.ops.aten.sub_.Tensor),
        )

    def test_python_functionalization_custom_decomposition_table_no_proxy(self):
        from torch._subclasses.functional_tensor import _is_proxy_only_decomp

        # Constructing FunctionalTensorMode with an unmaterialized
        # CustomDecompTable must not prematurely materialize it, and must
        # conservatively allow custom non-ATen Python CIA ops added on
        # materialize().
        fresh_table = CustomDecompTable()
        self.assertFalse(fresh_table.has_materialized)
        fresh_mode = FunctionalTensorMode(decomposition_table=fresh_table)
        self.assertFalse(fresh_table.has_materialized)
        self.assertTrue(fresh_mode._has_custom_decomps)
        self.assertFalse(fresh_table.has_materialized)
        # Materializing genuinely populates any non-ATen CIA ops while keeping
        # all ATen entries proxy-only.
        fresh_table.materialize()
        self.assertTrue(fresh_table.has_materialized)
        self.assertTrue(
            all(
                _is_proxy_only_decomp(op, fn)
                for op, fn in fresh_table.decomp_table.items()
                if isinstance(op, torch._ops.OpOverload) and op.namespace == "aten"
            )
        )
        expected_has_custom = any(
            not _is_proxy_only_decomp(op, fn)
            for op, fn in fresh_table.decomp_table.items()
        )
        self.assertEqual(
            FunctionalTensorMode(decomposition_table=fresh_table)._has_custom_decomps,
            expected_has_custom,
        )

        def f(x):
            return torch.neg(x)

        def neg_decomp(x):
            out = torch.zeros_like(x)
            out.sub_(x)
            return out

        def add_decomp(a, b, *, alpha=1):
            out = torch.empty_like(a)
            out.copy_(a)
            out.sub_(b * (-alpha))
            return out

        def f_add_(a, b):
            z = a.clone()
            z.add_(b)
            return z

        decompositions = CustomDecompTable()
        decompositions[torch.ops.aten.neg.default] = neg_decomp
        decompositions[torch.ops.aten.add.Tensor] = add_decomp
        mode = FunctionalTensorMode(decomposition_table=decompositions)
        x = torch.randn(4)
        y = torch.randn(4)

        with capture_logs() as logs:
            out = dispatch_functionalize(f, mode)(LoggingTensor(x))

        self.assertEqual(out.elem, f(x))
        log_text = "\n".join(logs)
        self.assertIn("aten.sub.Tensor", log_text)
        self.assertNotIn("aten.sub_.Tensor", log_text)
        self.assertNotIn("aten.neg.default", log_text)

        # In-place add_ with no proxy mode must also run add_decomp under
        # functionalization via _FunctionalRedispatchDecompMode.
        with capture_logs() as logs_inplace:
            out_inplace = dispatch_functionalize(f_add_, mode)(
                LoggingTensor(x), LoggingTensor(y)
            )

        self.assertEqual(out_inplace.elem, f_add_(x, y))
        inplace_log_text = "\n".join(logs_inplace)
        self.assertIn("aten.copy.default", inplace_log_text)
        self.assertIn("aten.sub.Tensor", inplace_log_text)
        self.assertNotIn("aten.add.Tensor", inplace_log_text)
        self.assertNotIn("aten.add_.Tensor", inplace_log_text)
        self.assertNotIn("aten.copy_.default", inplace_log_text)
        self.assertNotIn("aten.sub_.Tensor", inplace_log_text)

    def test_python_functionalization_builtin_decompositions_use_proxy_path(self):
        import functools

        from torch._decomp import (
            decomposition_table,
            get_decompositions,
            register_decomposition,
            remove_decompositions,
        )
        from torch._export.utils import _get_decomp_for_cia
        from torch._higher_order_ops.flex_gemm import (
            flex_gemm_body_decomposition_table,
            FLEX_GEMM_FAST_MATH_DECOMPOSITIONS,
        )
        from torch._inductor.decomposition import (
            decompositions as inductor_decomps,
            fast_random_decomps,
        )
        from torch._subclasses.functional_tensor import _is_proxy_only_decomp

        # Verify built-in registrations (Inductor, extra_random_decomps,
        # flex_gemm fast-math, flex_gemm gelu with built-in fallback, and CIA
        # partials) are classified as proxy-only without mutating function
        # attributes.
        quack_opts = {"backend": "QUACK", "fast_math": True}
        flex_builtin_table = flex_gemm_body_decomposition_table(
            quack_opts, inductor_decomps
        )
        for op, fn in (
            (
                torch.ops.aten.native_layer_norm.default,
                inductor_decomps[torch.ops.aten.native_layer_norm.default],
            ),
            (
                torch.ops.aten.randn_like.default,
                fast_random_decomps()[torch.ops.aten.randn_like.default],
            ),
            (
                torch.ops.aten.sigmoid.default,
                FLEX_GEMM_FAST_MATH_DECOMPOSITIONS[torch.ops.aten.sigmoid.default],
            ),
            (
                torch.ops.aten.gelu.default,
                flex_builtin_table[torch.ops.aten.gelu.default],
            ),
            (
                torch.ops.aten.linear.default,
                _get_decomp_for_cia(torch.ops.aten.linear.default),
            ),
            (
                torch.ops.aten.detach.default,
                torch._decomp.decompositions.nop_decomposition,
            ),
        ):
            self.assertTrue(_is_proxy_only_decomp(op, fn))

        # flex_gemm gelu wrapping a custom user fallback must NOT be proxy-only
        # so mutations in the user fallback get functionalized.
        def custom_gelu(x, approximate="none"):
            out = torch.zeros_like(x)
            out.add_(x)
            return out

        flex_custom_table = flex_gemm_body_decomposition_table(
            quack_opts, {torch.ops.aten.gelu.default: custom_gelu}
        )
        self.assertFalse(
            _is_proxy_only_decomp(
                torch.ops.aten.gelu.default,
                flex_custom_table[torch.ops.aten.gelu.default],
            )
        )

        # User @register_decomposition (both custom registry and global
        # registry + get_decompositions) must NOT be classified as proxy-only.
        custom_registry = {}

        @register_decomposition(torch.ops.aten.neg.default, registry=custom_registry)
        def user_neg(x):
            return -x

        self.assertFalse(
            _is_proxy_only_decomp(
                torch.ops.aten.neg.default, custom_registry[torch.ops.aten.neg.default]
            )
        )

        @torch.library.custom_op("test_func_decomp::global_reg_op", mutates_args=())
        def global_reg_op(x: torch.Tensor) -> torch.Tensor:
            return -x

        @global_reg_op.register_fake
        def _(x: torch.Tensor) -> torch.Tensor:
            return torch.empty_like(x)

        global_op = torch.ops.test_func_decomp.global_reg_op.default
        try:

            @register_decomposition(global_op)
            def global_reg_decomp(x):
                out = torch.zeros_like(x)
                out.sub_(x)
                return out

            user_global_table = get_decompositions([global_op])
            self.assertFalse(
                _is_proxy_only_decomp(global_op, user_global_table[global_op])
            )
            x_g = torch.randn(4)
            fx_global = make_fx(
                dispatch_functionalize(lambda t: global_op(t)),
                decomposition_table=user_global_table,
            )(x_g)
            self.assertEqual(fx_global(x_g), -x_g)
            self._assert_functional_decomp_graph(
                fx_global,
                expected_ops=(torch.ops.aten.sub.Tensor,),
                forbidden_ops=(global_op, torch.ops.aten.sub_.Tensor),
            )
        finally:
            remove_decompositions(decomposition_table, [global_op])

        # User functools.wraps wrapper around a built-in decomposition must NOT
        # inherit proxy-only status, so mutations it adds get functionalized.
        orig_silu = decomposition_table[torch.ops.aten.silu.default]

        @functools.wraps(orig_silu)
        def mutating_silu_wrapper(x):
            out = orig_silu(x)
            out.add_(1.0)
            return out

        self.assertFalse(
            _is_proxy_only_decomp(torch.ops.aten.silu.default, mutating_silu_wrapper)
        )
        x_w = torch.randn(4)
        fx_wrapped = make_fx(
            dispatch_functionalize(torch.nn.functional.silu),
            decomposition_table={torch.ops.aten.silu.default: mutating_silu_wrapper},
        )(x_w)
        self.assertEqual(fx_wrapped(x_w), torch.nn.functional.silu(x_w) + 1.0)
        self._assert_functional_decomp_graph(
            fx_wrapped,
            expected_ops=(torch.ops.aten.add.Tensor,),
            forbidden_ops=(torch.ops.aten.silu.default, torch.ops.aten.add_.Tensor),
        )

        # Confirm built-in Inductor decompositions stay on the proxy path even
        # when mixed with a custom entry in the same table (so _has_custom_decomps
        # is True and the per-function _is_proxy_only_decomp check is reached).
        decomposed_under_func = []

        class SpyFunctionalTensorMode(FunctionalTensorMode):
            def _maybe_decompose(self, func, args, kwargs, proxy_mode):
                out, skipped = super()._maybe_decompose(func, args, kwargs, proxy_mode)
                if out is not NotImplemented:
                    decomposed_under_func.append(func)
                return out, skipped

        mixed_inductor_table = {
            torch.ops.aten.native_layer_norm.default: inductor_decomps[
                torch.ops.aten.native_layer_norm.default
            ],
            torch.ops.aten.randn_like.default: fast_random_decomps()[
                torch.ops.aten.randn_like.default
            ],
            torch.ops.aten.sin.default: lambda t: t,
        }

        def f_ln(x, weight, bias):
            return torch.ops.aten.native_layer_norm.default(x, [4], weight, bias, 1e-5)[
                0
            ]

        x = torch.randn(2, 4)
        weight = torch.randn(4)
        bias = torch.randn(4)
        fx_ln = make_fx(
            dispatch_functionalize(f_ln, SpyFunctionalTensorMode()),
            decomposition_table=mixed_inductor_table,
        )(x, weight, bias)
        self.assertEqual(fx_ln(x, weight, bias), f_ln(x, weight, bias))
        self.assertNotIn(
            torch.ops.aten.native_layer_norm.default, decomposed_under_func
        )
        self._assert_functional_decomp_graph(
            fx_ln,
            expected_ops=(torch.ops.aten.var_mean.correction,),
            forbidden_ops=(torch.ops.aten.native_layer_norm.default,),
        )

        fx_rng = make_fx(
            dispatch_functionalize(torch.randn_like, SpyFunctionalTensorMode()),
            decomposition_table=mixed_inductor_table,
        )(x)
        self.assertNotIn(torch.ops.aten.randn_like.default, decomposed_under_func)
        self._assert_functional_decomp_graph(
            fx_rng,
            expected_ops=(torch.ops.aten.randn.default,),
            forbidden_ops=(torch.ops.aten.randn_like.default,),
        )

    def test_python_functionalization_custom_decomp_aliasing_prims(self):
        import torch._prims as prims

        # 1. Custom decomposition calling torch._refs.broadcast_to (emits
        # prims.broadcast_in_dim, which has alias annotations and no Functionalize
        # or CIA kernel).
        x = torch.randn(3)
        bcast_calls = 0

        def expand_copy_via_refs(t, s, *, implicit=False):
            nonlocal bcast_calls
            bcast_calls += 1
            return torch._refs.broadcast_to(t, s).clone()

        fx_bcast = make_fx(
            dispatch_functionalize(lambda t: torch.expand_copy(t, (2, 3))),
            decomposition_table={
                torch.ops.aten.expand_copy.default: expand_copy_via_refs
            },
        )(x)
        self.assertEqual(bcast_calls, 1)
        self.assertEqual(fx_bcast(x), torch.expand_copy(x, (2, 3)))
        self._assert_functional_decomp_graph(
            fx_bcast,
            expected_ops=(torch.ops.aten.expand.default,),
            forbidden_ops=(torch.ops.aten.expand_copy.default,),
        )

        # 2. Overriding aten.expand itself with _refs.broadcast_to must not
        # recurse when lowering prims.broadcast_in_dim via impl_aten.
        expand_calls = 0

        def expand_via_refs(t, s, *, implicit=False):
            nonlocal expand_calls
            expand_calls += 1
            return torch._refs.broadcast_to(t, s)

        fx_expand = make_fx(
            dispatch_functionalize(lambda t: t.expand(2, 3)),
            decomposition_table={torch.ops.aten.expand.default: expand_via_refs},
        )(x)
        self.assertEqual(expand_calls, 1)
        self.assertEqual(fx_expand(x), x.expand(2, 3))
        self._assert_functional_decomp_graph(
            fx_expand,
            expected_ops=(torch.ops.aten.expand.default,),
            forbidden_ops=(),
        )

        # 3. View prim + in-place mutation and in-place prim (prims.copy_to) in
        # a custom decomposition are functionalized cleanly.
        def neg_via_prims(t):
            v = prims.transpose(t, [1, 0])
            out = torch.empty_like(v)
            prims.copy_to(out, v)
            out.mul_(-1.0)
            return prims.transpose(out, [1, 0])

        x2 = torch.randn(2, 3)
        fx_prims = make_fx(
            dispatch_functionalize(torch.neg),
            decomposition_table={torch.ops.aten.neg.default: neg_via_prims},
        )(x2)
        self.assertEqual(fx_prims(x2), -x2)
        self._assert_functional_decomp_graph(
            fx_prims,
            expected_ops=(
                torch.ops.aten.permute.default,
                torch.ops.aten.copy.default,
                torch.ops.aten.mul.Tensor,
            ),
            forbidden_ops=(
                torch.ops.aten.neg.default,
                torch.ops.aten.copy_.default,
                torch.ops.aten.mul_.Tensor,
                torch.ops.prims.copy_to.default,
            ),
        )

    def test_python_functionalization_lazy_has_custom_decomps(self):
        from torch._inductor.decomposition import decompositions as inductor_decomps
        from torch.fx.experimental.proxy_tensor import (
            ProxyTorchDispatchMode,
            PythonKeyTracer,
        )

        # Assigning a large built-in table (e.g. per-node decompose() in
        # selective_decompose without FunctionalTensorMode) must not eagerly scan
        # the table, and enable_decompositions() must restore cached state on exit.
        proxy_mode = ProxyTorchDispatchMode(
            PythonKeyTracer(), "real", decomposition_table={}
        )
        self.assertIs(proxy_mode._has_custom_decomps_cache, False)
        with proxy_mode.enable_decompositions(inductor_decomps):
            self.assertIsNone(proxy_mode._has_custom_decomps_cache)
        self.assertIs(proxy_mode._has_custom_decomps_cache, False)

        # Reassigning the same dict after in-place mutation must invalidate cache.
        table = {}
        func_mode = FunctionalTensorMode(decomposition_table=table)
        self.assertFalse(func_mode._has_custom_decomps)
        table[torch.ops.aten.neg.default] = lambda x: -x
        func_mode.decomposition_table = table
        self.assertTrue(func_mode._has_custom_decomps)

    def test_export_decomposition_cast_does_not_emit_metadata_assert(self):
        def f(x):
            return torch.neg(x)

        def neg_decomp(x):
            x = x.to(x.dtype)
            out = torch.zeros_like(x)
            out.sub_(x)
            return out

        mode = FunctionalTensorMode(
            export=True,
            decomposition_table={torch.ops.aten.neg.default: neg_decomp},
        )
        x = torch.randn(4)
        fx_g = make_fx(dispatch_functionalize(f, mode))(x)

        self.assertEqual(fx_g(x), f(x))
        self._assert_functional_decomp_graph(
            fx_g,
            expected_ops=(torch.ops.aten.sub.Tensor,),
            forbidden_ops=(
                torch.ops.aten._assert_tensor_metadata.default,
                torch.ops.aten.sub_.Tensor,
            ),
        )

    def test_python_functionalization_to_dense(self):
        maybe_disable = torch._C._ExcludeDispatchKeyGuard(
            torch._C.DispatchKeySet(torch._C.DispatchKey.Functionalize)
        )
        inputs = [torch.randn(2, 3).to_sparse()]
        if torch.backends.mkldnn.is_available():
            inputs.append(torch.randn(2, 3).to_mkldnn())

        for x in inputs:
            for use_op in (False, True):
                with maybe_disable, FunctionalTensorMode():
                    x_wrapped = FunctionalTensor.to_functional(x)
                    if use_op:
                        out_wrapped = torch.ops.aten.to_dense.default(x_wrapped)
                    else:
                        out_wrapped = x_wrapped.to_dense()

                out_unwrapped = out_wrapped.elem
                torch._sync(out_unwrapped)
                out = torch._from_functional_tensor(out_unwrapped)
                self.assertEqual(out.layout, torch.strided)
                self.assertEqual(out, x.to_dense())

    def test_python_functionalization_is_conj(self):
        def f(x):
            out = x.conj()
            return out, out.is_conj()

        x = torch.randn(4, dtype=torch.complex64)
        out_ref = f(x)
        out_test = dispatch_functionalize(f)(x)
        out_test_cpp = _functionalize(f, reapply_views=True, crossref=False)(x)
        self.assertEqual(out_ref[0], out_test[0])
        self.assertEqual(out_ref[1], out_test[1])
        self.assertEqual(out_ref[0], out_test_cpp[0])
        self.assertEqual(out_ref[1], out_test_cpp[1])

    def test_python_functionalization_is_neg(self):
        def f(x):
            out = x.neg()
            return out, out.is_neg()

        x = torch.randn(4, dtype=torch.complex64)
        out_ref = f(x)
        out_test = dispatch_functionalize(f)(x)
        out_test_cpp = _functionalize(f, reapply_views=True, crossref=False)(x)
        self.assertEqual(out_ref[0], out_test[0])
        self.assertEqual(out_ref[1], out_test[1])
        self.assertEqual(out_ref[0], out_test_cpp[0])
        self.assertEqual(out_ref[1], out_test_cpp[1])

    def test_python_functionalization_conj(self):
        def f(x):
            y = x.clone().conj()
            y.mul_(2)
            return torch.view_as_real(y.resolve_conj())

        x = torch.randn(4, dtype=torch.complex64)
        out_ref = f(x)
        out_test = dispatch_functionalize(f)(x)
        out_test_cpp = _functionalize(
            f, reapply_views=True, crossref=False, skip_input_mutations=True
        )(x)
        self.assertEqual(out_ref, out_test)
        self.assertEqual(out_test, out_test_cpp)
        fx_g = make_fx(dispatch_functionalize(f))(x)
        fx_g_cpp = make_fx(
            _functionalize(
                f, reapply_views=True, crossref=False, skip_input_mutations=True
            )
        )(x)
        self.assertExpectedInline(
            fx_g.code.strip(),
            """\
def forward(self, arg0_1):
    clone = torch.ops.aten.clone.default(arg0_1);  arg0_1 = None
    _conj = torch.ops.aten._conj.default(clone);  clone = None
    clone_1 = torch.ops.aten.clone.default(_conj)
    mul = torch.ops.aten.mul.Tensor(clone_1, 2);  clone_1 = None
    clone_2 = torch.ops.aten.clone.default(_conj);  _conj = None
    copy = torch.ops.aten.copy.default(clone_2, mul);  clone_2 = mul = None
    _conj_1 = torch.ops.aten._conj.default(copy);  copy = None
    _conj_2 = torch.ops.aten._conj.default(_conj_1);  _conj_1 = None
    clone_3 = torch.ops.aten.clone.default(_conj_2);  _conj_2 = None
    view_as_real = torch.ops.aten.view_as_real.default(clone_3);  clone_3 = None
    return view_as_real""",
        )
        self.assertEqual(fx_g_cpp.code.strip(), fx_g.code.strip())

    def test_python_functionalization_neg(self):
        def f(x):
            y = x._neg_view()
            z = y.resolve_neg()
            return z + 1

        x = torch.randn(4)
        out_ref = f(x)
        out_test = dispatch_functionalize(f)(x)
        out_test_cpp = _functionalize(
            f, reapply_views=True, crossref=False, skip_input_mutations=True
        )(x)
        self.assertEqual(out_ref, out_test)
        self.assertEqual(out_ref, out_test_cpp)
        fx_g = make_fx(dispatch_functionalize(f))(x)
        fx_g_cpp = make_fx(
            _functionalize(
                f, reapply_views=True, crossref=False, skip_input_mutations=True
            )
        )(x)
        self.assertExpectedInline(
            fx_g.code.strip(),
            """\
def forward(self, arg0_1):
    _neg_view = torch.ops.aten._neg_view.default(arg0_1);  arg0_1 = None
    clone = torch.ops.aten.clone.default(_neg_view);  _neg_view = None
    add = torch.ops.aten.add.Tensor(clone, 1);  clone = None
    return add""",
        )
        self.assertEqual(fx_g_cpp.code.strip(), fx_g.code.strip())

    def test_python_functionalization_lift_fresh_storage(self):
        unlifted = torch.tensor([0.0])

        maybe_disable = torch._C._ExcludeDispatchKeyGuard(
            torch._C.DispatchKeySet(torch._C.DispatchKey.Functionalize)
        )
        with maybe_disable, FunctionalTensorMode():
            lifted = torch.ops.aten.lift_fresh.default(unlifted)

        self.assertNotEqual(unlifted.untyped_storage(), lifted.untyped_storage())

    def test_python_functionalization_lift_functional_tensor(self):
        def f(x):
            tmp = x + 1
            return torch.ops.aten.lift.default(tmp)

        x = torch.randn(4)
        out_ref = f(x)
        out_test = dispatch_functionalize(f)(x)
        out_test_cpp = _functionalize(
            f, reapply_views=True, crossref=False, skip_input_mutations=True
        )(x)
        self.assertEqual(out_ref, out_test)
        self.assertEqual(out_ref, out_test_cpp)

    def test_python_functionalization_lift_fresh(self):
        def f(x):
            tmp = torch.tensor([0.0])
            return tmp + x

        x = torch.randn(4)
        out_ref = f(x)
        out_test = dispatch_functionalize(f)(x)
        out_test_cpp = _functionalize(
            f, reapply_views=True, crossref=False, skip_input_mutations=True
        )(x)
        self.assertEqual(out_ref, out_test)
        self.assertEqual(out_ref, out_test_cpp)
        fx_g = make_fx(dispatch_functionalize(f))(x)
        fx_g_cpp = make_fx(
            _functionalize(
                f, reapply_views=True, crossref=False, skip_input_mutations=True
            )
        )(x)
        self.assertExpectedInline(
            fx_g.code.strip(),
            """\
def forward(self, arg0_1):
    _tensor_constant0 = self._tensor_constant0
    lift_fresh_copy = torch.ops.aten.lift_fresh_copy.default(_tensor_constant0);  _tensor_constant0 = None
    add = torch.ops.aten.add.Tensor(lift_fresh_copy, arg0_1);  lift_fresh_copy = arg0_1 = None
    return add""",
        )
        self.assertEqual(fx_g_cpp.code.strip(), fx_g.code.strip())


@xfail_inherited_tests(
    [
        "test_as_strided",
        "test_copy_",
        "test_diagonal",
        "test_diagonal_mutated_input",
        "test_everything",
        "test_fill_",
        "test_slice",
        "test_split",
        "test_split_with_sizes",
        "test_unbind",
        # unfold_backward always returns contiguous strides, not transposed strides.
        "test_unfold_with_gaps_inplace_noncontiguous_base",
        "test_view_clone_view_inplace",
        "test_view_inplace",
    ]
)
@unittest.skipIf(
    TEST_WITH_TORCHDYNAMO, "dynamo-ing code with proxy + fake doesn't work well"
)
class TestCrossRefFunctionalization(TestFunctionalization):
    hw_classification = HardwareClassification.GENERIC
    crossref = True


@unittest.skipIf(
    TEST_WITH_TORCHDYNAMO, "https://github.com/pytorch/pytorch/issues/81457"
)
class TestFunctionalizationUnfoldTransforms(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_unfold_overlapping_windows_keep_tail(self):
        def f(x):
            x.unfold(0, 3, 2).zero_()
            return x

        # The windows cover indices 0 to 6, so index 7 keeps its value.
        expected = f(torch.arange(1, 9))
        x = torch.arange(1, 9)
        functional = torch.func.functionalize(f, remove="mutations_and_views")
        self.assertEqual(functional(x), expected)
        self.assertEqual(x, expected)

        with self.assertRaisesRegex(RuntimeError, "internal overlap"):
            torch.func.functionalize(f)(torch.arange(1, 9))

    def test_unfold_with_gaps_unbacked_numel(self):
        def f(row_mask):
            x = torch.ones(row_mask.nonzero().size(0), 8)
            x.unfold(1, 1, 5).zero_()
            return x

        traced = make_fx(torch.func.functionalize(f), tracing_mode="symbolic")(
            torch.tensor([True, True])
        )
        # Even when the runtime row count is zero, the width is eight. Before
        # decomposition, the inverse should scatter a mask without adding an arange.
        (where,) = traced.graph.find_nodes(
            op="call_function", target=torch.ops.aten.where.self
        )
        mask = where.args[0]
        self.assertEqual(mask.target, torch.ops.aten.unfold_backward.default)
        self.assertEqual(mask.args[0].target, torch.ops.aten.ones_like.default)
        self.assertNotIn(
            torch.ops.aten.arange.default, [node.target for node in traced.graph.nodes]
        )
        for row_mask in (torch.tensor([False, False]), torch.tensor([True, True])):
            self.assertEqual(traced(row_mask), f(row_mask))

    def test_unfold_overlapping_windows_unbacked_numel(self):
        def f(row_mask):
            x = torch.ones(row_mask.nonzero().size(0), 8)
            x.unfold(1, 3, 2).zero_()
            return x

        functional = torch.func.functionalize(f, remove="mutations_and_views")
        traced = make_fx(functional, tracing_mode="symbolic")(
            torch.tensor([True, True])
        )
        # Overlapping windows scatter a float mask, which is cast to bool for where.
        (where,) = traced.graph.find_nodes(
            op="call_function", target=torch.ops.aten.where.self
        )
        to_bool = where.args[0]
        self.assertEqual(to_bool.target, torch.ops.aten._to_copy.default)
        mask = to_bool.args[0]
        self.assertEqual(mask.target, torch.ops.aten.unfold_backward.default)
        self.assertEqual(mask.args[0].target, torch.ops.aten.ones_like.default)
        self.assertEqual(mask.args[0].meta["val"].dtype, torch.float32)
        self.assertNotIn(
            torch.ops.aten.arange.default, [node.target for node in traced.graph.nodes]
        )
        # The windows cover columns 0 to 6, so column 7 keeps its ones.
        for row_mask in (torch.tensor([False, False]), torch.tensor([True, True])):
            self.assertEqual(traced(row_mask), f(row_mask))

    def test_empty_unfold_update_grad(self):
        def f(x, update):
            result = x.clone()
            result.unfold(0, 0, 1).add_(update)
            return result

        x = torch.tensor(5.0, requires_grad=True)
        update = torch.empty(0, requires_grad=True)
        expected = torch.autograd.grad(f(x, update), (x, update))
        out = torch.func.functionalize(f)(x, update)
        self.assertEqual(torch.autograd.grad(out, (x, update)), expected)

    def test_unfold_inplace_grad(self):
        # a gapped unfold on an offset base, a gapped unfold on a transposed
        # non-leaf base, and an exactly tiling unfold on an offset base
        def f_offset(x):
            y = (x * 2)[1:]
            y.unfold(0, 2, 3).mul_(3)
            return y

        def f_transposed(x):
            y = (x * 1).t()
            y.unfold(0, 2, 3).mul_(3)
            return y

        def f_tiling_offset(x):
            y = (x * 2)[1:]
            y.unfold(0, 2, 2).mul_(3)
            return y

        for f, shape in [
            (f_offset, (11,)),
            (f_transposed, (6, 4)),
            (f_tiling_offset, (11,)),
        ]:
            with self.subTest(f=f.__name__):
                x = torch.randn(shape)
                w = torch.randn_like(f(x))
                expected = torch.func.grad(lambda t: (f(t) * w).sum())(x)
                out = torch.func.grad(
                    lambda t: (torch.func.functionalize(f)(t) * w).sum()
                )(x)
                self.assertEqual(out, expected)

    def test_unfold_with_gaps_inplace_compile(self):
        def f(x):
            v = x.unfold(-1, 1, 5)
            v.add_(v)
            return x

        make_inputs = [
            lambda: torch.arange(1, 25).reshape(4, 6),
            lambda: torch.arange(1, 25).reshape(6, 4).t(),
            lambda: torch.arange(1, 31)[6:].reshape(4, 6),
        ]
        for dynamic in (False, True):
            compiled = torch.compile(f, backend="aot_eager", dynamic=dynamic)
            for make_input in make_inputs:
                x = make_input()
                with self.subTest(
                    dynamic=dynamic, stride=x.stride(), offset=x.storage_offset()
                ):
                    self.assertEqual(compiled(make_input()), f(make_input()))

    def test_unfold_dynamic_exact_tiling_and_tail_no_recompile(self):
        def f(x):
            x.unfold(-1, 2, 2).mul_(2)
            return x

        backend = CompileCounterWithBackend("aot_eager")
        compiled = torch.compile(f, backend=backend, fullgraph=True, dynamic=True)
        for width in (6, 7):
            x = torch.arange(1, width + 1)
            expected = f(x.clone())
            self.assertEqual(compiled(x), expected)
            self.assertEqual(x, expected)
        self.assertEqual(backend.frame_count, 1)

    def test_unfold_with_gaps_inplace_dynamic_shapes_no_recompile(self):
        def f(x):
            v = x.unfold(-1, 1, 5)
            v.add_(v)
            return x

        backend = CompileCounterWithBackend("aot_eager")
        compiled = torch.compile(f, backend=backend, dynamic=True)
        for shape in [(4, 6), (5, 8), (3, 11)]:
            numel = shape[0] * shape[1]
            expected = f(torch.arange(1, 1 + numel).reshape(shape))
            out = compiled(torch.arange(1, 1 + numel).reshape(shape))
            self.assertEqual(out, expected)
        self.assertEqual(backend.frame_count, 1)


class TestViewMetaSerialization(TestCase):
    hw_classification = HardwareClassification.GENERIC
    # Exercise to_serializable_tuple() via as_tuple() and pickle, covering each
    # element kind that used to be a dangling reference: std::vector (resize_/
    # _unsafe_view_), const at::Tensor& (_make_dual), and const
    # std::optional<at::Tensor>& (_nested_view_from_jagged). Deterministic UAF
    # under ASAN before the fix; the tensor cases segfault even without ASAN.

    def _make_dual_view_meta(self, tangent, level=0):
        # _make_dual_ViewMeta's SerializableTuple is (has_symbolic_inputs,
        # reapply_views, inverse_return_mode, tangent, level); the tangent
        # element is the `const at::Tensor&` reference that used to dangle.
        return torch._C._functionalization._make_dual_ViewMeta(
            (
                False,
                True,
                torch._C._functionalization.InverseReturnMode.AlwaysView,
                tangent,
                level,
            )
        )

    def _nested_jagged_view_meta(self, offsets, lengths):
        # _nested_view_from_jagged_ViewMeta's SerializableTuple is
        # (has_symbolic_inputs, reapply_views, inverse_return_mode, offsets,
        # dummy, lengths, ragged_idx, min_seqlen, max_seqlen). lengths/min_seqlen/
        # max_seqlen are `const std::optional<at::Tensor>&` elements; this covers
        # the optional<Tensor> decay path (min_seqlen/max_seqlen left as None).
        return torch._C._functionalization._nested_view_from_jagged_ViewMeta(
            (
                False,
                True,
                torch._C._functionalization.InverseReturnMode.AlwaysView,
                offsets,
                torch.zeros(offsets.shape[0] - 1),
                lengths,
                1,
                None,
                None,
            )
        )

    def test_resize_view_meta_as_tuple(self):
        view_meta = torch._C._functionalization.resize__ViewMeta((True, [3, 4, 5]))
        reapply_views, size = view_meta.as_tuple()
        self.assertEqual(reapply_views, True)
        self.assertEqual(size, [3, 4, 5])

    def test_unsafe_view_meta_as_tuple(self):
        view_meta = torch._C._functionalization._unsafe_view_ViewMeta((False, [2, 6]))
        has_symbolic_inputs, size = view_meta.as_tuple()
        self.assertEqual(has_symbolic_inputs, False)
        self.assertEqual(size, [2, 6])

    def test_make_dual_view_meta_tensor_element_as_tuple(self):
        tangent = torch.arange(6.0).reshape(2, 3)
        view_meta = self._make_dual_view_meta(tangent, level=0)
        has_symbolic_inputs, reapply_views, _, restored_tangent, level = (
            view_meta.as_tuple()
        )
        self.assertEqual(has_symbolic_inputs, False)
        self.assertEqual(reapply_views, True)
        self.assertEqual(level, 0)
        self.assertEqual(restored_tangent, tangent)

    def test_nested_jagged_view_meta_optional_tensor_elements_as_tuple(self):
        offsets = torch.tensor([0, 2, 4])
        lengths = torch.tensor([2, 2])
        view_meta = self._nested_jagged_view_meta(offsets, lengths)
        restored = view_meta.as_tuple()
        self.assertEqual(restored[3], offsets)
        # present optional<Tensor> round-trips, absent ones stay None
        self.assertEqual(restored[5], lengths)
        self.assertEqual(restored[7], None)
        self.assertEqual(restored[8], None)

    def test_view_meta_pickle_roundtrip(self):
        for view_meta in (
            torch._C._functionalization.resize__ViewMeta((True, [3, 4, 5])),
            torch._C._functionalization._unsafe_view_ViewMeta((False, [2, 6])),
            self._make_dual_view_meta(torch.arange(6.0).reshape(2, 3)),
            self._nested_jagged_view_meta(
                torch.tensor([0, 2, 4]), torch.tensor([2, 2])
            ),
        ):
            restored = pickle.loads(pickle.dumps(view_meta))
            self.assertEqual(restored.as_tuple(), view_meta.as_tuple())


if __name__ == "__main__":
    run_tests()
