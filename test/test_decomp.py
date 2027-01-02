# Owner(s): ["module: decompositions"]

import functools
import itertools
import re
import unittest
from collections import defaultdict
from functools import partial

import torch._inductor.decomposition
import torch.autograd
from torch import Tensor
from torch._decomp import (
    core_aten_decompositions,
    decomposition_table,
    get_decompositions,
)
from torch._dispatch.python import enable_python_dispatcher
from torch._export.utils import _is_cia_op
from torch._ops import DispatchKey
from torch._subclasses import FakeTensorMode
from torch.testing import make_tensor
from torch.testing._internal.common_cuda import (
    PLATFORM_SUPPORTS_TRITON,
    TEST_CUDA,
    tf32_off,
)
from torch.testing._internal.common_device_type import (
    dtypes,
    instantiate_device_type_tests,
    onlyAccelerator,
    onlyCPU,
    onlyNativeDeviceTypes,
    ops,
    skip,
    skipOps,
    xfail,
)
from torch.testing._internal.common_methods_invocations import op_db
from torch.testing._internal.common_modules import module_db, modules
from torch.testing._internal.common_utils import (
    decorateIf,
    HardwareClassification,
    is_iterable_of_tensors,
    IS_WINDOWS,
    parametrize,
    run_tests,
    skipIfCrossRef,
    skipIfTorchDynamo,
    subtest,
    suppress_warnings,
    TEST_WITH_ASAN,
    TEST_WITH_SLOW,
    TestCase,
    unMarkDynamoStrictTest,
)
from torch.utils import _pytree as pytree
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten, tree_map, tree_unflatten


aten = torch.ops.aten


# TODO: this isn't going to work with non-aten namespaces
def overload_to_aten_name(op):
    return op._schema.name.split("::")[1]


# All operators that can have decomp tests
decomposition_names = {
    overload_to_aten_name(k)
    for k in decomposition_table
    if isinstance(k, torch._ops.OpOverload)
}
core_decomposition_names = {
    overload_to_aten_name(k)
    for k in core_aten_decompositions()
    if isinstance(k, torch._ops.OpOverload) and not _is_cia_op(k)
}
_decomp_test_ops = [
    op
    for op in op_db
    if op.aten_name in decomposition_names
    or op.aten_backward_name in decomposition_names
]
_decomp_test_ops_core_autograd = [
    op
    for op in op_db
    if op.aten_name in core_decomposition_names and op.supports_autograd
]
_sdpa_op_info = [op for op in op_db if "scaled_dot_product_attention" in op.aten_name]


def diff_arg(arg, requires_grad=True):
    def is_differentiable_arg(arg):
        if requires_grad:
            return arg.requires_grad
        else:
            return arg.is_floating_point() or arg.is_complex()

    if is_iterable_of_tensors(arg):
        if all(is_differentiable_arg(a) for a in arg):
            return True
        if all(not is_differentiable_arg(a) for a in arg):
            return False
        raise RuntimeError("NYI: The test runner can't handle this")
    return isinstance(arg, Tensor) and is_differentiable_arg(arg)


# Version of autograd.grad with some differences:
#   - pytree inputs is allowed (but leaves of the pytree have to all
#     be tensors)
#   - if an input is not used as part of derivatives, we will return a
#     zero-filled tensor for the result
def _autograd_grad(
    outputs, inputs, grad_outputs=None, retain_graph=False, create_graph=True
):
    inputs, inputs_spec = tree_flatten(inputs)
    diff_inputs = tuple(inp for inp in inputs if inp.requires_grad)
    if grad_outputs is None:
        diff_outputs = tuple(out for out in outputs if out.requires_grad)
    else:
        diff_grad_outputs = [
            (out, go) for out, go in zip(outputs, grad_outputs) if out.requires_grad
        ]
        if len(diff_grad_outputs) == 0:
            diff_outputs, grad_outputs = (), ()
        else:
            diff_outputs, grad_outputs = zip(*diff_grad_outputs)
    grad_inputs = torch.autograd.grad(
        diff_outputs,
        diff_inputs,
        grad_outputs,
        retain_graph=retain_graph,
        create_graph=create_graph,
        allow_unused=True,
    )
    result = []
    grad_inputs_iter = iter(grad_inputs)
    for inp in inputs:
        if inp.requires_grad:
            grad_input = next(grad_inputs_iter)
            if grad_input is None:
                result.append(torch.zeros_like(inp))
            else:
                result.append(grad_input)
        else:
            result.append(torch.zeros_like(inp))
    return tree_unflatten(result, inputs_spec)


def _as_tuple(val):
    if isinstance(val, tuple):
        return val
    return (val,)


def ref_vjp_no_create(f, *primals):
    result = f(*primals)

    def wrapped(cotangents):
        return _autograd_grad(
            _as_tuple(result),
            primals,
            _as_tuple(cotangents),
            create_graph=False,
            retain_graph=True,
        )

    return result, wrapped


dtype_precisions = {
    torch.float16: (0.001, 1e-5),
    torch.bfloat16: (0.016, 1e-4),
    torch.float32: (1.3e-6, 1e-5),
    torch.float64: (1e-7, 1e-7),
    torch.complex32: (0.001, 1e-5),
    torch.complex64: (1.3e-6, 1e-5),
    torch.complex128: (1e-7, 1e-7),
}
# Returns the "default" rtol and atol for comparing scalars or
# tensors of the given dtypes.


def _getDefaultRtolAndAtol(dtype0, dtype1):
    rtol = max(
        dtype_precisions.get(dtype0, (0, 0))[0], dtype_precisions.get(dtype1, (0, 0))[0]
    )
    atol = max(
        dtype_precisions.get(dtype0, (0, 0))[1], dtype_precisions.get(dtype1, (0, 0))[1]
    )
    return rtol, atol


op_assert_ref_tol_table = {
    (torch.bfloat16, torch.ops.aten.native_layer_norm.default): 1e-5,
    (torch.float16, torch.ops.aten.native_layer_norm.default): 1e-5,
    (torch.float16, torch.ops.aten.native_layer_norm_backward.default): 1e-3,
    (torch.bfloat16, torch.ops.aten.native_layer_norm_backward.default): 2e-2,
    (torch.bfloat16, torch.ops.aten.native_batch_norm.default): 1e-5,
    (torch.float16, torch.ops.aten.native_batch_norm.default): 1e-5,
    (torch.bfloat16, torch.ops.aten._native_batch_norm_legit.default): 1e-5,
    (torch.bfloat16, torch.ops.aten._native_batch_norm_legit.no_stats): 1e-5,
    (torch.float16, torch.ops.aten._native_batch_norm_legit.default): 1e-5,
    (torch.float16, torch.ops.aten._native_batch_norm_legit.no_stats): 1e-5,
    (torch.bfloat16, torch.ops.aten.linalg_vector_norm.default): 1e-4,
    (torch.float16, torch.ops.aten.linalg_vector_norm.default): 1e-4,
    (torch.bfloat16, torch.ops.aten.var_mean.correction): 5e-7,
    (torch.float16, torch.ops.aten.var_mean.correction): 5e-7,
    (torch.bfloat16, torch.ops.aten.var_mean.dim): 5e-7,
    (torch.float16, torch.ops.aten.var_mean.dim): 5e-7,
    (torch.float16, torch.ops.aten.nll_loss_forward.default): 1e-2,
    (torch.bfloat16, torch.ops.aten.nll_loss_forward.default): 1e-1,
    (torch.float16, torch.ops.aten.nll_loss2d_forward.default): 1e-2,
    (torch.bfloat16, torch.ops.aten.nll_loss2d_forward.default): 2e-1,
    (torch.float16, torch.ops.aten.hardswish.default): 2e-7,
    (torch.bfloat16, torch.ops.aten.hardswish.default): 2e-7,
    (torch.float16, torch.ops.aten.multi_margin_loss.default): 3e-2,
    (torch.bfloat16, torch.ops.aten.multi_margin_loss.default): 5e-2,
    (torch.float16, torch.ops.aten.multilabel_margin_loss_forward.default): 3e-2,
    (torch.bfloat16, torch.ops.aten.multilabel_margin_loss_forward.default): 3e-2,
    (torch.float16, torch.ops.aten.reflection_pad1d_backward.default): 5e-3,
    (torch.bfloat16, torch.ops.aten.reflection_pad1d_backward.default): 5e-3,
    (torch.float16, torch.ops.aten.reflection_pad2d_backward.default): 5e-3,
    (torch.bfloat16, torch.ops.aten.reflection_pad2d_backward.default): 5e-2,
    (torch.float16, torch.ops.aten.reflection_pad3d_backward.default): 5e-3,
    (torch.bfloat16, torch.ops.aten.reflection_pad3d_backward.default): 5e-2,
    (torch.float16, torch.ops.aten._batch_norm_with_update.default): 2e-7,
    (torch.bfloat16, torch.ops.aten._batch_norm_with_update.default): 5e-7,
    # see https://github.com/pytorch/pytorch/pull/96264
    (torch.float16, torch.ops.aten.mv.default): 2e-5,
    (torch.bfloat16, torch.ops.aten.mv.default): 1e-5,
    (torch.float16, torch.ops.aten.dot.default): 2e-6,
    (torch.float16, torch.ops.aten._softmax_backward_data.default): 3e-7,
    (torch.bfloat16, torch.ops.aten._softmax_backward_data.default): 2e-7,
    # decomp for addcmul is x + y * z, but it typically compiles into an FMA for the
    # eager operator, causing a significant difference on float16
    (torch.bfloat16, torch.ops.aten.addcmul.default): 1e-5,
    (torch.float16, torch.ops.aten.addcmul.default): 1e-5,
    (torch.float16, torch.ops.aten._trilinear.default): 2e-3,
    (torch.bfloat16, torch.ops.aten._trilinear.default): 1e-2,
}


def op_assert_ref(test_case, op, test_dtype, i, orig, decomp, ref, args, kwargs):
    if orig.dtype != decomp.dtype:
        raise AssertionError(
            f"{i} Operation: {op} dtype mismatch: {orig.dtype} != {decomp.dtype}"
        )
    if orig.numel() == 0 or decomp.numel() == 0:
        if orig.numel() != decomp.numel():
            raise AssertionError(f"numel mismatch: {orig.numel()} != {decomp.numel()}")
        return
    if orig.shape != decomp.shape:
        raise AssertionError(
            f"{i} Operation: {op} shape mismatch: {orig.shape} != {decomp.shape}"
        )
    if ref.is_floating_point():
        orig_diff = (orig - ref).abs().max()
        decomp_diff = (decomp - ref).abs().max()
        atol = op_assert_ref_tol_table.get((test_dtype, op), 1e-7)
        if decomp_diff > orig_diff + atol:
            raise RuntimeError(
                f"Difference from float64 is larger with decomposition {op.__name__}"
                f" than original on output {i}. Original max diff: {orig_diff}, Decomp max diff: {decomp_diff}\n"
                f"atol = {atol}\n"
                f"args = {args}\n"
                f"kwargs = {kwargs}"
            )
    else:
        test_case.assertEqual(
            orig,
            decomp,
            msg=lambda msg: f"{msg}\n{op.__name__}\nargs = {args}\nkwargs = {kwargs}",
        )


# Before adding an entry to this table, make sure your decomposition is right :)
op_assert_equal_tol_table = {
    # Due to strange epsilon behaviors, see https://github.com/pytorch/pytorch/issues/73161
    (torch.float32, torch.ops.aten.native_layer_norm.default): (1e-3, 1e-3),
    (torch.float32, torch.ops.aten.native_layer_norm_backward.default): (1e-3, 1e-3),
    (torch.float64, torch.ops.aten.native_layer_norm.default): (1e-6, 1e-6),
    # Due to strange epsilon behaviors, see https://github.com/pytorch/pytorch/issues/73161
    (torch.float32, torch.ops.aten.native_group_norm.default): (1e-4, 5e-6),
    # This exceeds default tolerances only on CPU, on CUDA it's fine
    (torch.float32, torch.ops.aten.grid_sampler_2d.default): (7e-6, 3e-5),
    # Exceeds tolerances on CUDA, likely due to fma
    (torch.float32, torch.ops.aten.mv.default): (1e-5, 3e-5),
    (torch.complex64, torch.ops.aten.mv.default): (5e-5, 5e-5),
    (torch.float64, torch.ops.aten.upsample_bicubic2d.vec): (1e-5, 5e-4),
    (torch.float64, torch.ops.aten.upsample_bicubic2d.default): (1e-5, 5e-4),
    # The decomposition is TOO correct. It computes everything in int64, so sometimes
    # there's an off-by-one error. See
    # https://github.com/pytorch/pytorch/issues/81996
    # https://github.com/pytorch/pytorch/issues/82230
    (torch.int8, torch.ops.aten.linspace.default): (0, 1),
    (torch.uint8, torch.ops.aten.linspace.default): (0, 1),
    (torch.int16, torch.ops.aten.linspace.default): (0, 1),
    (torch.int32, torch.ops.aten.linspace.default): (0, 1),
    (torch.int64, torch.ops.aten.linspace.default): (0, 1),
    (torch.int8, torch.ops.aten.linspace.Tensor_Tensor): (0, 1),
    (torch.uint8, torch.ops.aten.linspace.Tensor_Tensor): (0, 1),
    (torch.int16, torch.ops.aten.linspace.Tensor_Tensor): (0, 1),
    (torch.int32, torch.ops.aten.linspace.Tensor_Tensor): (0, 1),
    (torch.int64, torch.ops.aten.linspace.Tensor_Tensor): (0, 1),
    (torch.int8, torch.ops.aten.linspace.Tensor_Scalar): (0, 1),
    (torch.uint8, torch.ops.aten.linspace.Tensor_Scalar): (0, 1),
    (torch.int16, torch.ops.aten.linspace.Tensor_Scalar): (0, 1),
    (torch.int32, torch.ops.aten.linspace.Tensor_Scalar): (0, 1),
    (torch.int64, torch.ops.aten.linspace.Tensor_Scalar): (0, 1),
    (torch.int8, torch.ops.aten.linspace.Scalar_Tensor): (0, 1),
    (torch.uint8, torch.ops.aten.linspace.Scalar_Tensor): (0, 1),
    (torch.int16, torch.ops.aten.linspace.Scalar_Tensor): (0, 1),
    (torch.int32, torch.ops.aten.linspace.Scalar_Tensor): (0, 1),
    (torch.int64, torch.ops.aten.linspace.Scalar_Tensor): (0, 1),
}


def op_assert_equal(test_case, op, test_dtype, orig, decomp, args, kwargs):
    test_case.assertEqual(
        orig.dtype,
        decomp.dtype,
        lambda msg: f"{msg}\nOperation: {op}, orig.dtype: {orig.dtype}, "
        f"decomp.dtype: {decomp.dtype}, {args}, {kwargs}",
    )
    if (decomp.dtype, op) in op_assert_equal_tol_table:
        rtol, atol = op_assert_equal_tol_table[(decomp.dtype, op)]
    else:
        rtol, atol = _getDefaultRtolAndAtol(orig.dtype, decomp.dtype)

    test_case.assertEqual(
        orig,
        decomp,
        rtol=rtol,
        atol=atol,
        msg=lambda msg: f"{msg}\n{op.__name__}\nargs = {args}\nkwargs = {kwargs}",
    )


# Given f, returns an f' such that:
# - f' takes only positional arguments
# - All arguments to f' are floating-point Tensors
# - All outputs of f' are floating-point Tensors
def normalize_op_input_output2(
    f, args, kwargs, output_process_fn_grad=None, requires_grad=True
):
    flat_args, args_spec = tree_flatten(args)
    diff_argnums = tuple(
        i
        for i, arg in enumerate(flat_args)
        if diff_arg(arg, requires_grad=requires_grad)
    )
    if len(diff_argnums) <= 0:
        raise AssertionError("expected diff_argnums to be non-empty")
    primals = tuple(flat_args[i] for i in diff_argnums)

    @functools.wraps(f)
    def wrapped(*primals):
        _args = list(flat_args)
        for num, arg in zip(diff_argnums, primals):
            _args[num] = arg
        _args = tree_unflatten(_args, args_spec)
        result = f(*_args, **kwargs)
        if output_process_fn_grad is not None:
            result = output_process_fn_grad(result)
        if isinstance(result, tuple):
            # TODO We should check that the integer outputs also agree
            result = tuple(
                r
                for r in result
                if isinstance(r, Tensor) and (r.is_floating_point() or r.is_complex())
            )
            if len(result) <= 0:
                raise AssertionError("expected result to be non-empty")
        return result

    return wrapped, primals


# NB: This also upcasts dtype arguments
# TODO: handle complex correctly
def upcast_tensor(x, dtype=torch.float32):
    if isinstance(x, Tensor) and x.dtype.is_floating_point:
        return x.to(dtype=dtype)
    elif isinstance(x, torch.dtype) and x in [
        torch.float16,
        torch.bfloat16,
        torch.float,
    ]:
        return dtype
    else:
        return x


def normalize_op_input_output(f, sample, requires_grad=True):
    args = tuple([sample.input] + list(sample.args))
    return normalize_op_input_output2(
        f,
        args,
        sample.kwargs,
        sample.output_process_fn_grad,
        requires_grad=requires_grad,
    )


CROSS_REF_EXCLUDE_SET = {
    # CUBLAS_STATUS_NOT_SUPPORTED when calling
    # `cublasGemmStridedBatchedExFix(handle, opa, opb, (int)m, (int)n, (int)k,
    # (void*)&falpha, a, CUDA_R_16BF, (int)lda, stridea, b, CUDA_R_16BF,
    # (int)ldb, strideb, (void*)&fbeta, c, CUDA_R_16BF, (int)ldc, stridec,
    # (int)num_batches, CUDA_R_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP)`
    ("cuda", torch.bfloat16, "nn.functional.bilinear"),
    # randomness
    (None, None, "special.ndtr"),  # aten.special_ndtr was not decomposed
    (None, None, "new_empty"),
    (None, None, "empty_like"),
    (None, None, "empty"),
    # AssertionError: False is not true : aten.item was not decomposed, saw calls for: aten._local_scalar_dense.default.
    (None, None, "item"),
    # It's the only in-place op without an out-of-place equivalent in the Python API
    # Its OpInfo wrongly registers it as `torch.zero_(x.clone())`.
    (None, None, "zero_"),
    # No idea what's going on here
    # In the recursive test logsumexp.default fails with args = (torch.tensor(-math.inf), [])
    # in the test, but it seems to pass when tested locally and in the logsumexp test
    (None, torch.float32, "masked.logsumexp"),
    (None, torch.float64, "masked.logsumexp"),
    # exp_vml_cpu not implemented for Half
    (torch.cpu, torch.float16, "signal.windows.exponential"),
    (torch.cpu, torch.float16, "signal.windows.gaussian"),
    # sin_vml_cpu not implemented for Half
    (torch.cpu, torch.float16, "signal.windows.cosine"),
    # CompositeAutogradImplicit
    # See https://github.com/pytorch/pytorch/issues/81669
    (None, None, "nn.functional.relu6"),
    # This decomp runs before autograd.
    (None, None, "nn.functional.rrelu"),
    (None, None, "meshgrid"),
    # Decomposition registered as Autograd
    (None, None, "nn.functional.hardshrink"),
    # diag was not decomposed (it just registers a decomp for diag_out, torch.diag is CompImplicit)
    (None, None, "diag"),
    # _softmax_backward_data's CPU kernel for bfloat16 always return the grad_input as float32
    ("cpu", torch.bfloat16, "_softmax_backward_data"),
    (None, None, "norm"),
    # native_batch_norm is only implicit when python dispatcher is on (and noncomposite otherwise)
    (None, None, "native_batch_norm"),
    (None, None, "_upsample_bilinear2d_aa"),
    (None, None, "empty_strided"),  # aten.empty_strided was not decomposed
    (
        None,
        None,
        "bernoulli",
    ),  # bernoulli is a function of randomness, so couldn't do cross-reference.
    # Decomposition is intentionally partial: returns NotImplemented for
    # non-evenly-divisible output sizes.
    (None, None, "nn.functional.adaptive_max_pool1d"),
    (None, None, "nn.functional.adaptive_max_pool2d"),
    (None, None, "nn.functional.adaptive_max_pool3d"),
    ("xpu", None, "max_pool2d_with_indices_backward"),
    ("xpu", torch.int8, "__rmatmul__"),
    ("xpu", torch.uint8, "__rmatmul__"),
    ("xpu", torch.int8, "tensordot"),
    ("xpu", torch.uint8, "tensordot"),
    ("xpu", torch.int8, "baddbmm"),
    ("xpu", torch.uint8, "baddbmm"),
    ("xpu", torch.int8, "addmm"),
    ("xpu", torch.uint8, "addmm"),
    ("xpu", torch.int8, "addmv"),
    ("xpu", torch.uint8, "addmv"),
    ("xpu", torch.int8, "mv"),
    ("xpu", torch.uint8, "mv"),
}

CROSS_REF_BACKWARD_EXCLUDE_SET = {
    # Decomposed backward formula is not as precise
    ("cpu", torch.bfloat16, "nn.functional.hardswish"),
    ("cuda", torch.float16, "nn.functional.cross_entropy"),
    ("xpu", None, "nn.functional.max_pool1d"),
    ("xpu", None, "nn.functional.max_pool2d"),
    (
        None,
        None,
        "bernoulli",
    ),  # bernoulli is a function of randomness, so couldn't do cross-reference.
}

all_decomposed = set()
all_called = defaultdict(int)

# Helpful snippet for testing coverage
"""
import atexit
def check_coverage():
    print("missing coverage:")
    print("\n".join(map(str, decomposition_table.keys() - all_decomposed)))
atexit.register(check_coverage)
"""

# Helpful snippet for Horace to create his google sheet :)
"""
import atexit
def dump_ops():
    with open('run_ops.txt', 'w') as f, open('count_ops.txt', 'w') as g:
        for op, count in sorted(all_called.items(), key=lambda x: x[0].__name__):
            f.write(f'{op.__name__}\n')
            g.write(f'{count}\n')
    with open('run_decompositions.txt', 'w') as f:
        for op in sorted([i.__name__ for i in all_decomposed]):
            f.write(f'{op}\n')

atexit.register(dump_ops)
"""


def any_unsupported(args, kwargs):
    def test_unsupported(t):
        if type(t) is torch.Tensor or type(t) is torch.nn.Parameter:
            # These are all things that we haven't coded decompositions
            # to handle correctly.  Maybe they should.
            return any(
                [
                    t.is_sparse_csr,
                    t.is_sparse,
                    t.is_mkldnn,
                    t.is_quantized,
                    t.is_nested,
                    torch._is_functional_tensor(t),
                ]
            )
        elif torch.overrides.is_tensor_like(t):
            # Decompositions will generally change the behavior of Tensor-like
            # subclasses, so bypass tests in this case too
            return True
        else:
            return False

    flat_args = pytree.arg_tree_leaves(*args, **kwargs)
    return any(test_unsupported(x) for x in flat_args)


core_backward_failures = {
    skip("_softmax_backward_data"),  # slow: fails with --timeout=360 secs
    skip("deg2rad"),  # slow: fails with --timeout=360 secs
    skip("diag_embed"),  # slow: fails with --timeout=360 secs
    skip("frac"),  # slow: fails with --timeout=360 secs
    skip("grid_sampler_2d"),  # slow: fails with --timeout=360 secs
    skip("logaddexp"),  # slow: fails with --timeout=360 secs
    skip("native_dropout_backward"),  # slow: fails with --timeout=360 secs
    skip("nn.functional.glu"),  # slow: fails with --timeout=360 secs
    xfail("nn.functional.hardshrink"),
    skip("nn.functional.unfold"),  # slow: fails with --timeout=360 secs
    xfail("norm"),
    xfail("norm", "fro"),
    xfail("norm", "inf"),
    xfail("norm", "nuc"),
    skip("rad2deg"),  # slow: fails with --timeout=360 secs
    skip("renorm"),  # slow: fails with --timeout=360 secs
    skip("rot90"),  # slow: fails with --timeout=360 secs
    skip("rsub"),  # slow: fails with --timeout=360 secs
    skip("sgn"),  # slow: fails with --timeout=360 secs
    skip("special.xlog1py"),  # slow: fails with --timeout=360 secs
    xfail("stack"),
    skip("tril"),  # slow: fails with --timeout=360 secs
    skip("triu"),  # slow: fails with --timeout=360 secs
    skip("unfold_copy"),  # slow: fails with --timeout=360 secs
    skip("xlogy"),  # slow: fails with --timeout=360 secs
    xfail("zero_"),
}
if not TEST_WITH_SLOW:
    core_backward_failures.update(
        {
            skip("addr"),  # slow: takes 46 sec on A100
            skip("baddbmm"),  # slow: takes 800+ sec on A100
            skip("clamp_min"),  # slow: takes 800 sec on A100
            skip("clamp_max"),  # slow: takes 800 sec on A100
            skip("logit"),  # slow: takes 44 sec on A100
            skip("nn.functional.hardswish"),  # slow: takes 60 sec on A100
            skip("std_mean"),  # slow: takes 170 sec on A100
            skip("split", variant_name="list_args"),  # slow: takes 118 sec on A100
            skip("transpose"),  # slow: takes 50 sec on A100
            skip("unbind"),  # slow: takes 70 sec on A100
            skip("unsafe_split"),  # slow: takes 49 sec on A100
        }
    )

comprehensive_failures = {
    xfail(
        "nn.functional.interpolate", "bilinear", dtypes=(torch.uint8,)
    ),  # off by one error
    xfail(
        "nn.functional.interpolate", "bicubic", dtypes=(torch.uint8,)
    ),  # off by one error
    xfail(
        "nn.functional.upsample_bilinear", "", dtypes=(torch.uint8,)
    ),  # off by one error
}


skip_cross_ref = decorateIf(
    unittest.skip("Op and dtype excluded from decomposition cross-reference tests"),
    lambda p: any(
        key in CROSS_REF_EXCLUDE_SET
        for key in (
            (torch.device(p["device"]).type, p["dtype"], p["op"].name),
            (None, p["dtype"], p["op"].name),
            (None, None, p["op"].name),
        )
    ),
)


@unMarkDynamoStrictTest
class TestDecomp(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR
    longMessage = True

    # NB: This actually overlaps with test_comprehensive, but it only
    # runs on things that are definitely decomposed so it's a lot faster
    # to run
    @onlyNativeDeviceTypes
    @skipIfCrossRef
    @suppress_warnings
    @ops(_decomp_test_ops)
    @skip_cross_ref
    def test_quick(self, device, dtype, op):
        self.do_cross_ref(device, dtype, op, run_all=False)

    @skipOps(core_backward_failures)
    @onlyNativeDeviceTypes
    @skipIfCrossRef
    @suppress_warnings
    @ops(_decomp_test_ops_core_autograd, allowed_dtypes=(torch.float64,))
    @decorateIf(
        unittest.skip(
            "Op and dtype excluded from backward decomposition cross-reference tests"
        ),
        lambda p: any(
            key in CROSS_REF_BACKWARD_EXCLUDE_SET
            for key in (
                (torch.device(p["device"]).type, p["dtype"], p["op"].name),
                (None, p["dtype"], p["op"].name),
                (None, None, p["op"].name),
            )
        ),
    )
    def test_quick_core_backward(self, device, dtype, op):
        test_keys = [
            (torch.device(device).type, dtype, op.name),
            (None, dtype, op.name),
            (None, None, op.name),
        ]
        if any(key in CROSS_REF_BACKWARD_EXCLUDE_SET for key in test_keys):
            self.skipTest(f"{op.name} in {dtype} not supported")
        for sample_input in op.sample_inputs(device, dtype, requires_grad=True):
            aten_name = op.decomp_aten_name or op.aten_name
            args = [sample_input.input] + list(sample_input.args)
            kwargs = sample_input.kwargs
            func = partial(op.get_op(), **kwargs)
            with (
                self.DecompCrossRefMode(
                    self, self.precision, self.rel_tol, dtype, run_all=False
                ) as mode,
                enable_python_dispatcher(),
            ):
                torch.autograd.gradcheck(func, args)
            self.check_decomposed(aten_name, mode)

    @unittest.skipIf(TEST_WITH_ASAN, "Skipped under ASAN")
    @onlyNativeDeviceTypes
    @skipIfCrossRef
    @skipOps(comprehensive_failures)
    @suppress_warnings
    @ops(op_db)
    @skip_cross_ref
    def test_comprehensive(self, device, dtype, op):
        self.do_cross_ref(device, dtype, op, run_all=True)

    def test_hann_window_decomp(self, device):
        # Verify the hann_window decomp matches the native kernel for all four
        # overloads: .default, .periodic, .out, .periodic_out.
        from torch._decomp.decompositions import hann_window, hann_window_periodic

        for n in (0, 1, 8, 9):
            # .default (periodic=True)
            ref = torch.hann_window(n, device=device)
            res = hann_window(n, device=device)
            self.assertEqual(ref, res)

            # .periodic overload, explicit periodic flag
            for periodic in (True, False):
                ref = torch.hann_window(n, periodic, device=device)
                res = hann_window_periodic(n, periodic, device=device)
                self.assertEqual(ref, res)

        # dtype forwarding
        ref = torch.hann_window(8, dtype=torch.float64, device=device)
        res = hann_window_periodic(8, dtype=torch.float64, device=device)
        self.assertEqual(ref, res)
        self.assertEqual(res.dtype, torch.float64)

    @onlyCPU
    @parametrize(
        "kernel_size,stride,ceil_mode,expect_scatter",
        [
            subtest(([2, 2], [2, 2], False, False), name="two_by_two"),
            subtest(([2, 2], [2, 2], True, False), name="ceil_mode"),
            subtest(([2, 2], [3, 3], False, False), name="stride_gap"),
            subtest(([5, 5], [5, 5], False, False), name="five_by_five"),
            subtest(([2, 13], [2, 13], False, False), name="larger_than_25_area"),
            subtest(([2, 2], [1, 1], False, True), name="overlap"),
        ],
    )
    def test_max_pool2d_backward_nonoverlap_decomp(
        self, device, kernel_size, stride, ceil_mode, expect_scatter
    ):
        from torch.fx.experimental.proxy_tensor import make_fx

        decomp = get_decompositions([aten.max_pool2d_with_indices_backward])[
            aten.max_pool2d_with_indices_backward.default
        ]
        x = torch.randn(2, 4, 15, 16, device=device).contiguous(
            memory_format=torch.channels_last
        )
        result, indices = aten.max_pool2d_with_indices(
            x,
            kernel_size,
            stride,
            [0, 0],
            [1, 1],
            ceil_mode,
        )
        grad_output = torch.randn_like(result)
        graph = make_fx(
            lambda grad, inp, ind: decomp(
                grad,
                inp,
                kernel_size,
                stride,
                [0, 0],
                [1, 1],
                ceil_mode,
                ind,
            )
        )(grad_output, x, indices)
        targets = {node.target for node in graph.graph.nodes}

        self.assertEqual(
            aten.scatter_add.default in targets,
            expect_scatter,
        )
        self.assertEqual(
            graph(grad_output, x, indices),
            aten.max_pool2d_with_indices_backward(
                grad_output,
                x,
                kernel_size,
                stride,
                [0, 0],
                [1, 1],
                ceil_mode,
                indices,
            ),
            exact_stride=True,
        )

    @onlyCPU
    def test_max_pool2d_backward_nonoverlap_decomp_symbolic(self, device):
        from torch.fx.experimental.proxy_tensor import make_fx

        kernel_size = [2, 2]
        decomp = get_decompositions([aten.max_pool2d_with_indices_backward])[
            aten.max_pool2d_with_indices_backward.default
        ]

        def fn(grad_output, x, indices):
            return decomp(
                grad_output,
                x,
                kernel_size,
                kernel_size,
                [0, 0],
                [1, 1],
                True,
                indices,
            )

        def inputs(shape):
            x = torch.randn(shape, device=device)
            result, indices = aten.max_pool2d_with_indices(
                x,
                kernel_size,
                kernel_size,
                [0, 0],
                [1, 1],
                True,
            )
            return torch.randn_like(result), x, indices

        graph = make_fx(fn, tracing_mode="symbolic")(*inputs((2, 4, 15, 18)))
        args = inputs((3, 4, 17, 19))
        self.assertEqual(graph(*args), fn(*args), exact_stride=True)

    @parametrize(
        "op",
        [
            subtest(torch.nn.functional.channel_shuffle, name="channel_shuffle"),
            subtest(torch.native_channel_shuffle, name="native_channel_shuffle"),
        ],
    )
    @parametrize(
        "shape,memory_format",
        [
            subtest(((2, 6, 8, 8), torch.channels_last), name="channels_last"),
            subtest(((2, 6, 4, 8, 8), torch.channels_last_3d), name="channels_last_3d"),
            subtest(((2, 6, 8, 8), torch.contiguous_format), name="contiguous"),
        ],
    )
    @parametrize("groups", [1, 2, 6])
    def test_channel_shuffle_preserves_memory_format(
        self, device, op, shape, memory_format, groups
    ):
        import torch._decomp.decompositions
        from torch.fx.experimental.proxy_tensor import make_fx

        inductor_decomps = torch._inductor.decomposition.select_decomp_table()
        self.assertIs(
            inductor_decomps[aten.native_channel_shuffle.default],
            torch._decomp.decompositions.native_channel_shuffle,
        )

        x = torch.randn(shape, device=device).contiguous(memory_format=memory_format)
        expected = op(x, groups)

        def shares_input(out):
            return out.untyped_storage().data_ptr() == x.untyped_storage().data_ptr()

        # Eager returns a view only on non-CPU devices (e.g. CUDA/XPU) for a
        # contiguous input with groups == 1 or groups == C; a decomposition
        # must alias exactly then.
        def check(out):
            self.assertEqual(out, expected, exact_stride=True)
            self.assertEqual(shares_input(out), shares_input(expected))

        check(torch._refs.nn.functional.channel_shuffle(x, groups))

        with FakeTensorMode() as mode:
            self.assertEqual(
                op(mode.from_tensor(x), groups).stride(), expected.stride()
            )

        def fn(t):
            return op(t, groups)

        def fn_with_stride(t):
            out = op(t, groups)
            return out, out.stride()

        torch._dynamo.reset()
        compiled_out, compiled_stride = torch.compile(
            fn_with_stride, backend="aot_eager_decomp_partition", fullgraph=True
        )(x)
        check(compiled_out)
        self.assertEqual(compiled_stride, expected.stride())
        check(make_fx(fn, decomposition_table=inductor_decomps)(x)(x))

        class M(torch.nn.Module):
            def forward(self, t):
                return op(t, groups)

        check(torch.export.export(M(), (x,)).run_decompositions().module()(x))

    def test_uniform(self, device):
        size = (2, 3, 4, 5)
        dtype = torch.float32
        x = make_tensor(size, dtype=dtype, device=device)
        low = 0.3
        high = 0.9

        torch.manual_seed(123)
        ref = torch.ops.aten.uniform(x, low, high)
        torch.manual_seed(123)
        res = torch._decomp.decompositions.uniform(x, low=low, high=high)
        self.assertEqual(ref, res)

    def test_bernoulli_default(self, device):
        p = 0.3
        p_t = p * torch.ones(5, 5)
        torch.manual_seed(123)
        ref = torch.ops.aten.bernoulli.default(p_t)
        torch.manual_seed(123)
        res = torch._decomp.decompositions.bernoulli(p_t)
        ref_p = ref.sum() / torch.prod(torch.tensor(ref.size()))
        res_p = res.sum() / torch.prod(torch.tensor(res.size()))
        self.assertEqual(ref_p, res_p, atol=0.06 * p, rtol=0.06)

    def test_broadcasting_index_copy(self, device):
        x = torch.zeros([1, 10], device=device)
        xs = torch.ones([2, 10], device=device)

        def index_copy(xs, x):
            torch._decomp.decompositions.index_copy_(
                xs, 0, torch.tensor(0).to(device), x
            )

        index_copy(xs, x)

        xs_two = torch.ones([2, 10], device=device)
        xs_two[0] = x

        self.assertEqual(xs, xs_two)

    def test_cat_single_input(self, device):
        decomp_table = torch._inductor.decomposition.select_decomp_table()
        cat_inductor = decomp_table[torch.ops.aten.cat.default]

        inp = torch.rand([2048, 2048], device=device)
        inps = [inp for _ in range(10)]

        for dim in (-1, 0, 1):
            self.assertEqual(torch.cat(inps, dim), cat_inductor(inps, dim))

    @suppress_warnings
    @tf32_off()
    # only tests RNNs since we have py dispsatcher decomps for them
    @modules(
        filter(
            lambda m: m.module_cls in (torch.nn.RNN, torch.nn.LSTM, torch.nn.GRU),
            module_db,
        )
    )
    def test_rnn_decomp_module(self, device, dtype, module_info, training):
        module_cls = module_info.module_cls
        module_inputs = module_info.module_inputs_func(
            module_info,
            device=device,
            dtype=dtype,
            requires_grad=True,
            training=training,
        )
        for module_input in module_inputs:
            if module_input.forward_input is None:
                continue
            args, kwargs = (
                module_input.constructor_input.args,
                module_input.constructor_input.kwargs,
            )
            m = module_cls(*args, **kwargs)
            m.to(device).to(dtype)

            args, kwargs = (
                module_input.forward_input.args,
                module_input.forward_input.kwargs,
            )
            with (
                self.DecompCrossRefMode(
                    self, self.precision, self.rel_tol, dtype, run_all=True
                ),
                enable_python_dispatcher(),
            ):
                decomp_out = m(*args, **kwargs)

            non_decomp_out = m(*args, **kwargs)
            # without this check, incorrect decomps at the python dispatcher level can still pass because
            # they're checking aten decomps at the torch_dispatch level
            self.assertEqual(decomp_out, non_decomp_out)

    def test_batch_norm_unflatten_weight_bias(self, device):
        # https://github.com/pytorch/pytorch/issues/100970
        shape = (1, 3, 2, 2)
        input = torch.randn(shape, device=device)
        weight = torch.randn((3, 1, 1, 1), device=device)
        bias = torch.randn(3, device=device)
        mean = torch.randn(3, device=device)
        var = torch.randn(3, device=device)
        res = torch._decomp.decompositions.native_batch_norm(
            input, weight, bias, mean, var, False, 1, 1e-05
        )
        self.assertEqual(shape, res[0].shape)

    @onlyCPU
    def test_log_sigmoid_forward_buffer_shape(self, device):
        # The buffer output of aten.log_sigmoid_forward is only consumed by the
        # CPU backward kernel (log_sigmoid_backward_cpu); the accelerator
        # forward kernels (log_sigmoid_forward_{cuda,mps}, and the registered
        # PrivateUse1 backend) allocate an empty (0,) buffer and ignore it. The
        # decomposition used for FakeTensor shape inference must match the real
        # kernels, otherwise torch.compile/export raise a MetadataMismatchError
        # (see log_sigmoid_forward in torch/_decomp/decompositions.py). The
        # assertions pivot on fake/meta devices and are independent of the
        # injected `device`.
        with FakeTensorMode():
            # Resolved at runtime so renamed PrivateUse1 trees (e.g. npu) are
            # covered too; the explicit :0 index skips _pin_device_index,
            # which would getattr(torch, "privateuseone") and fail on trees
            # where the backend module is absent.
            privateuse1 = torch._C._get_privateuse1_backend_name()
            for fake_device, expected_shape in (
                ("cpu", (3,)),
                ("cuda", (0,)),
                ("mps", (0,)),
                (f"{privateuse1}:0", (0,)),
            ):
                _, buffer = torch.ops.aten.log_sigmoid_forward(
                    torch.randn(3, device=fake_device)
                )
                self.assertEqual(buffer.shape, torch.Size(expected_shape))
        # Meta tensors follow the CPU branch: this op has no Meta kernel, so
        # the decomposition defines its meta behavior.
        _, buffer = torch.ops.aten.log_sigmoid_forward(torch.randn(3, device="meta"))
        self.assertEqual(buffer.shape, torch.Size([3]))

    def test_batch_norm_eval_emits_rsqrt(self, device):
        # The eval/inference branch of native_batch_norm_helper computes the
        # inverse std as rsqrt(running_var + eps), matching the training branch,
        # rather than the un-fused 1 / sqrt(running_var + eps). Assert the
        # decomposed graph contains a single rsqrt and no reciprocal + sqrt pair.
        from torch.fx.experimental.proxy_tensor import make_fx

        def func(input, weight, bias, mean, var):
            return torch.ops.aten._native_batch_norm_legit_no_training.default(
                input, weight, bias, mean, var, 0.1, 1e-05
            )

        shape = (2, 3, 4, 4)
        input = torch.randn(shape, device=device)
        weight = torch.randn(3, device=device)
        bias = torch.randn(3, device=device)
        mean = torch.randn(3, device=device)
        var = torch.rand(3, device=device) + 1.0

        fx_g = make_fx(func, decomposition_table=decomposition_table)(
            input, weight, bias, mean, var
        )
        graph_str = fx_g.code
        self.assertIn("rsqrt", graph_str)
        self.assertNotIn("reciprocal", graph_str)

    def test_arange_graph(self, device):
        from torch.fx.experimental.proxy_tensor import make_fx

        def func(x, start):
            le = x.shape[-1]
            if start is None:
                a = torch.arange(le, dtype=torch.float32, device=x.device)
            else:
                a = torch.arange(start, le, dtype=torch.float32, device=x.device)
            return a

        pattern = r", device = device\(.+\), requires_grad = False"

        cfunc = make_fx(func, decomposition_table=decomposition_table)
        fx_g = cfunc(torch.rand(10, device=device), None)
        fx_g_code = fx_g.code.strip()
        # Remove device and requires_grad
        fx_g_code = re.sub(pattern, "", fx_g_code)
        self.assertExpectedInline(
            fx_g_code,
            """\
def forward(self, x_1, start_1):
    iota = torch.ops.prims.iota.default(10, start = 0, step = 1, dtype = torch.int64)
    mul = torch.ops.prims.mul.default(iota, 1);  iota = None
    add = torch.ops.prims.add.default(mul, 0);  mul = None
    convert_element_type = torch.ops.prims.convert_element_type.default(add, torch.float32);  add = None
    return convert_element_type""",
        )

        fx_g = cfunc(torch.rand(10, device=device), 1)
        fx_g_code = fx_g.code.strip()
        # Remove device and requires_grad
        fx_g_code = re.sub(pattern, "", fx_g_code)
        self.assertExpectedInline(
            fx_g_code,
            """\
def forward(self, x_1, start_1):
    iota = torch.ops.prims.iota.default(9, start = 0, step = 1, dtype = torch.int64)
    mul = torch.ops.prims.mul.default(iota, 1);  iota = None
    add = torch.ops.prims.add.default(mul, 1);  mul = None
    convert_element_type = torch.ops.prims.convert_element_type.default(add, torch.float32);  add = None
    return convert_element_type""",
        )

    @decorateIf(
        unittest.skip("only runs on XPU and CUDA and PrivateUse1."),
        lambda p: torch.device(p["device"]).type
        not in ("xpu", "cuda", torch._C._get_privateuse1_backend_name()),
    )
    def test_masked_fill(self, device):
        from torch.fx.experimental.proxy_tensor import make_fx

        if torch.device(device).type not in [
            "xpu",
            "cuda",
            torch._C._get_privateuse1_backend_name(),
        ]:
            self.skipTest("only runs on XPU and CUDA and PrivateUse1.")

        def func(scores, mask, value):
            return scores.masked_fill(mask, value)

        scores_t = torch.tensor([1, 2, 3, 4], device=device)
        mask_t = torch.tensor([True, True, True, True], device=device)
        value_t = torch.tensor(0, dtype=scores_t.dtype)
        cfunc = make_fx(func, decomposition_table=decomposition_table)
        fx_g = cfunc(scores_t, mask_t, value_t)
        self.assertExpectedInline(
            fx_g.code.strip(),
            """\
def forward(self, scores_1, mask_1, value_1):
    where = torch.ops.prims.where.default(mask_1, value_1, scores_1);  mask_1 = value_1 = scores_1 = None
    return where""",
        )

    class DecompCrossRefMode(TorchDispatchMode):
        def __init__(self, test_case, saved_precision, saved_rel_tol, dtype, run_all):
            self.test_case = test_case
            self.saved_precision = saved_precision
            self.saved_rel_tol = saved_rel_tol
            self.test_dtype = dtype
            self.run_all = run_all

            # We check the correctness of each decomposition right after running it.
            # So, when we encounter a decomposition, we run the function normally, and
            # then run the decomposition, and ensure they're identical.
            self.called = set()
            self.decomposed = set()

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            self.test_case.precision = self.saved_precision
            self.test_case.rel_tol = self.saved_rel_tol

            self.called.add(func)
            all_called[func] += 1

            # Stuff we shouldn't bother testing
            # (TODO: remove detach from the decomp table?)
            # N.b. Testing in-place ops would need dedicated logic
            in_place = func._schema.name.endswith("_")
            ignored_ops = [
                torch.ops.aten.detach.default,
                # non-deterministic ops
                torch.ops.aten.empty.memory_format,
                torch.ops.aten.empty_like.default,
                torch.ops.aten.new_empty.default,
                torch.ops.aten.empty_strided.default,
                torch.ops.aten.new_empty_strided.default,
                torch.ops.aten.randn.default,
                torch.ops.aten.native_dropout.default,
            ]
            if (
                func not in decomposition_table
                or func in ignored_ops
                or torch.Tag.nondeterministic_seeded in func.tags
                or any_unsupported(args, kwargs)
                or in_place
            ):
                return func(*args, **kwargs)

            self.decomposed.add(func)
            all_decomposed.add(func)

            # We take 2 main strategies for verifying correctness/numerical stability of decompositions
            # The first one is simply tolerance checking between decomp_out and pytorch_out
            # However, for fp16/bf16 and reductions, this becomes very
            # finicky, as there are not many guarantees we can make.
            # So, for fp16/bf16, we instead compare the difference of
            # {decomp_out, pytorch_out_64} and {pytorch_out,
            # pytorch_out_64}. In other words, we compare how far the
            # decomposition and pytorch are from the "ground truth" (i.e.
            # fp64). If the decomposition results in more error, we error

            # We also decompose the decomposition recursively for
            # further coverage, as some paths not be exercised directly by
            # OpInfos (sadly) but just by other ops

            decomposition = decomposition_table[func]

            do_relative_check = self.test_dtype in [torch.float16, torch.bfloat16]
            if self.run_all:
                # Execute recursively via DFS, to find the root of a possible error first
                with self:
                    decomp_out = pytree.tree_leaves(decomposition(*args, **kwargs))
            else:
                decomp_out = pytree.tree_leaves(decomposition(*args, **kwargs))

            # At this stage we should not be decomposing an in-place op
            # We'd like to have decompositions that decompose out-of-place ops into out-of-place ops
            #  because decompositions are run after functionalisation and we would not like them to
            #  de-functionalise the graph, as that would break AoTAutograd
            # We run the real function *after* the decomposition to make sure that the
            # decomposition does not modify any of the inputs in-place. If it does
            # real_out should be different than decom_out so we should catch this
            real_out_unflat = func(*args, **kwargs)
            real_out = pytree.tree_leaves(real_out_unflat)

            if len(real_out) != len(decomp_out):
                raise AssertionError(
                    f"output length mismatch: {len(real_out)} != {len(decomp_out)}"
                )

            if do_relative_check:
                device_arg = kwargs.get("device", None)

                def upcast(x):
                    if (isinstance(x, Tensor) and x.device.type == "mps") or (
                        device_arg and torch.device(device_arg).type == "mps"
                    ):
                        return upcast_tensor(x, dtype=torch.float32)
                    else:
                        return upcast_tensor(x, dtype=torch.float64)

                real_out_double, _ = tree_flatten(
                    func(*tree_map(upcast, args), **tree_map(upcast, kwargs))
                )
                for i, (orig, decomp, ref) in enumerate(
                    zip(real_out, decomp_out, real_out_double)
                ):
                    if not isinstance(orig, torch.Tensor):
                        if type(orig) is not type(decomp):
                            raise AssertionError(
                                f"type mismatch: {type(orig)} != {type(decomp)}"
                            )
                        if orig != decomp:
                            raise AssertionError(f"value mismatch: {orig} != {decomp}")
                        continue
                    op_assert_ref(
                        self.test_case,
                        func,
                        self.test_dtype,
                        i,
                        orig,
                        decomp,
                        ref,
                        args,
                        kwargs,
                    )
            else:
                for orig, decomp in zip(real_out, decomp_out):
                    if not isinstance(orig, torch.Tensor):
                        if type(orig) is not type(decomp):
                            raise AssertionError(
                                f"type mismatch: {type(orig)} != {type(decomp)}"
                            )
                        if orig != decomp:
                            raise AssertionError(f"value mismatch: {orig} != {decomp}")
                        continue
                    op_assert_equal(
                        self.test_case,
                        func,
                        self.test_dtype,
                        orig,
                        decomp,
                        args,
                        kwargs,
                    )

            return real_out_unflat

    def check_decomposed(self, aten_name, mode):
        self.assertTrue(
            any(overload_to_aten_name(c) == aten_name for c in mode.decomposed),
            msg=(
                f"aten.{aten_name} was not decomposed, saw calls for: "
                f"{', '.join(map(str, list(mode.called)))}. If your op is  "
                f"CompositeImplicitAutograd you should skip this test "
                f"by updating CROSS_REF_EXCLUDE_SET."
            ),
        )

    @onlyCPU
    @skipIfCrossRef
    def test_decomp_crossref_mode_skips_overloaded_inplace(self, device):
        x = torch.tensor(2.0, device=device)
        mode = self.DecompCrossRefMode(
            self, self.precision, self.rel_tol, x.dtype, run_all=False
        )
        with mode, enable_python_dispatcher():
            aten.pow_.Scalar(x, 3.0)

        self.assertIn(aten.pow_.Scalar, mode.called)
        self.assertNotIn(aten.pow_.Scalar, mode.decomposed)

    @onlyCPU
    @skipIfCrossRef
    def test_decomp_crossref_mode_decomposes_mutable_functional_ops(self, device):
        x = torch.randn(2, 3, 4, 4, device=device)
        weight = torch.randn(3, device=device)
        bias = torch.randn(3, device=device)
        running_mean = torch.randn(3, device=device)
        running_var = torch.rand(3, device=device) + 1
        mode = self.DecompCrossRefMode(
            self, self.precision, self.rel_tol, x.dtype, run_all=False
        )

        with mode, enable_python_dispatcher():
            aten._batch_norm_with_update.default(
                x, weight, bias, running_mean, running_var, 0.1, 1e-5
            )

        self.assertIn(aten._batch_norm_with_update.default, mode.called)
        self.assertIn(aten._batch_norm_with_update.default, mode.decomposed)

    @skipIfTorchDynamo("Test does not work with TorchDynamo")
    def do_cross_ref(self, device, dtype, op, *, run_all):
        test_keys = [
            (torch.device(device).type, dtype, op.name),
            (torch.device(device).type, None, op.name),
            (None, dtype, op.name),
            (None, None, op.name),
        ]
        if any(key in CROSS_REF_EXCLUDE_SET for key in test_keys):
            self.skipTest(f"{op.name} in {dtype} not supported")

        skip_decomp_vjp = any(
            key in CROSS_REF_BACKWARD_EXCLUDE_SET for key in test_keys
        )

        requires_grad = (
            op.supports_autograd
            and dtype in op.supported_backward_dtypes(torch.device(device).type)
            # TODO: OpInfo really ought to error out for this case, but it's
            # not exercised in test_ops_gradients atm.  The problem is not
            # complex32 per-se (which is supported by data movement only ops)
            # but that when we do backwards we expect other ops like add to work
            and dtype != torch.complex32
        )
        samples = op.sample_inputs(device, dtype, requires_grad=requires_grad)

        aten_name = op.decomp_aten_name or op.aten_name

        func = op.get_op()

        def run_without_python_dispatcher(mode):
            return any(
                isinstance(op, torch._ops.OpOverload)
                and op.has_kernel_for_dispatch_key(
                    DispatchKey.CompositeImplicitAutograd
                )
                for op in mode.decomposed.union([func])
            )

        for sample_input in samples:
            if requires_grad:
                fn, primals = normalize_op_input_output(func, sample_input)

                # Once https://github.com/pytorch/pytorch/pull/75965/ I can
                # store the called list on the mode object instance and no
                # explicit clearing is necessary as I will create a fresh mode
                # for each region
                with (
                    self.DecompCrossRefMode(
                        self, self.precision, self.rel_tol, dtype, run_all
                    ) as mode,
                    enable_python_dispatcher(),
                ):
                    decomp_out, decomp_vjp_fn = ref_vjp_no_create(fn, *primals)
                if run_without_python_dispatcher(mode):
                    # without this check, incorrect decomps at the python dispatcher level can still pass because
                    # they're checking aten decomps at the torch_dispatch level.
                    with self.DecompCrossRefMode(
                        self, self.precision, self.rel_tol, dtype, run_all
                    ) as mode:
                        decomp_out, decomp_vjp_fn = ref_vjp_no_create(fn, *primals)
                if aten_name in decomposition_names:
                    self.check_decomposed(aten_name, mode)

                if not skip_decomp_vjp and (
                    op.aten_backward_name in decomposition_names or run_all
                ):
                    cotangents = tree_map(lambda x: torch.randn_like(x), decomp_out)

                    with (
                        self.DecompCrossRefMode(
                            self, self.precision, self.rel_tol, dtype, run_all
                        ) as mode,
                        enable_python_dispatcher(),
                    ):
                        decomp_vjp_fn(cotangents)
                    if run_without_python_dispatcher(mode):
                        # without this check, incorrect decomps at the python dispatcher level can still pass because
                        # they're checking aten decomps at the torch_dispatch level.
                        with self.DecompCrossRefMode(
                            self, self.precision, self.rel_tol, dtype, run_all
                        ) as mode:
                            decomp_vjp_fn(cotangents)
                    if not run_all:
                        self.check_decomposed(op.aten_backward_name, mode)

            elif aten_name in decomposition_names or run_all:
                args = [sample_input.input] + list(sample_input.args)
                kwargs = sample_input.kwargs
                # A failure here might be because the decomposition for the op is wrong or because a
                # decomposition used by the particular op is wrong.
                with (
                    self.DecompCrossRefMode(
                        self, self.precision, self.rel_tol, dtype, run_all
                    ) as mode,
                    enable_python_dispatcher(),
                ):
                    func(*args, **kwargs)

                if run_without_python_dispatcher(mode):
                    # without this check, incorrect decomps at the python dispatcher level can still pass because
                    # they're checking aten decomps at the torch_dispatch level.
                    with self.DecompCrossRefMode(
                        self, self.precision, self.rel_tol, dtype, run_all
                    ) as mode:
                        func(*args, **kwargs)

                if not run_all:
                    self.check_decomposed(aten_name, mode)
            else:
                if not op.supports_autograd:
                    raise AssertionError("expected op.supports_autograd")
                self.skipTest(
                    "only backwards is decomposed, but dtype doesn't support AD"
                )

    def test_binary_cross_entropy_with_logits_decomp(self, device):
        op_config = {
            "self": torch.randn([4, 5, 6], dtype=torch.bfloat16, device=device),
            "target": torch.randn([4, 5, 6], dtype=torch.bfloat16, device=device),
            "weight": torch.randn([6], dtype=torch.float32, device=device),
            "reduction": 2,
        }

        ref = torch.ops.aten.binary_cross_entropy_with_logits.default(**op_config)

        decomp_table = torch._inductor.decomposition.select_decomp_table()
        bce_decomp = decomp_table[
            torch.ops.aten.binary_cross_entropy_with_logits.default
        ]
        res = bce_decomp(**op_config)

        torch.testing.assert_close(ref, res, check_dtype=True)


instantiate_device_type_tests(TestDecomp, globals(), allow_xpu=True)


class DecompOneOffTests(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @onlyNativeDeviceTypes
    @parametrize("memory_format", [torch.contiguous_format, torch.channels_last_3d])
    @parametrize("resize_out", [False, True])
    @parametrize("align_corners", [False, True])
    def test_upsample_trilinear3d_out_layout(
        self, device, memory_format, resize_out, align_corners
    ):
        op = aten.upsample_trilinear3d.out
        ref = decomposition_table[op]
        x = torch.randn(2, 3, 2, 3, 4, device=device).contiguous(
            memory_format=memory_format
        )
        output_size = [4, 6, 8]
        shape = (0,) if resize_out else (2, 3, *output_size)
        expected = x.new_empty(shape)
        actual = x.new_empty(shape)
        self.assertIs(op(x, output_size, align_corners, out=expected), expected)
        self.assertIs(ref(x, output_size, align_corners, out=actual), actual)
        self.assertEqual(actual, expected, exact_stride=True)

    @onlyNativeDeviceTypes
    @parametrize("align_corners", [False, True])
    @parametrize(
        "op",
        [
            aten.upsample_linear1d.default,
            aten.upsample_bilinear2d.default,
            aten.upsample_trilinear3d.default,
        ],
        name_fn=lambda op: op._schema.name.split("::")[1],
    )
    def test_upsample_linear_large_values(self, device, op, align_corners):
        # The difference between the two values is not representable in float32
        ndim = len(op._schema.arguments) - 3
        x = torch.tensor([-3e38, 3e38], device=device).repeat(
            1, 1, *[2] * (ndim - 1), 1
        )
        output_size = [4] * ndim
        expected = op(x, output_size, align_corners)
        self.assertTrue(expected.isfinite().all())
        actual = decomposition_table[op](x, output_size, align_corners)
        self.assertEqual(actual, expected)

    @onlyNativeDeviceTypes
    @skipIfCrossRef
    def test_polar_decomposition_is_functional(self, device):
        # A decomposition is inlined into a graph that must stay functional, so
        # it may not build its result and then write the parts into it.
        from torch.fx.experimental.proxy_tensor import make_fx

        table = torch._decomp.get_decompositions([torch.ops.aten.polar])
        dist = torch.rand(8, device=device)
        angle = torch.randn(8, device=device)

        gm = make_fx(torch.polar, decomposition_table=table)(dist, angle)
        targets = [
            node.target
            for node in gm.graph.nodes
            if isinstance(node.target, torch._ops.OpOverload)
        ]
        self.assertNotIn(torch.ops.aten.polar.default, targets)
        self.assertEqual([t for t in targets if t._schema.is_mutable], [])
        self.assertEqual(gm(dist, angle), torch.polar(dist, angle))

    @onlyNativeDeviceTypes
    @skipIfCrossRef
    def test_softshrink_backward_lambd_range(self, device):
        # Like the kernel, reject finite lambd outside the computation dtype's
        # range, but accept inf and nan. (Long enough for the CPU kernel to take
        # its vectorized path, which the decomposition matches.)
        from torch._decomp.decompositions import softshrink_backward

        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            x = torch.tensor([0.0, 1.0, float("nan")], device=device, dtype=dtype)
            x = x.repeat(64)
            grad = torch.ones_like(x)
            limit = torch.finfo(dtype).max
            for lambd in (limit, -limit, float("inf"), float("nan")):
                self.assertEqual(
                    softshrink_backward(grad, x, lambd),
                    torch.ops.aten.softshrink_backward(grad, x, lambd),
                )
            for lambd in (1e40, -1e40, limit * (1 + 2**-20)):
                with self.assertRaisesRegex(RuntimeError, "overflow"):
                    torch.ops.aten.softshrink_backward(grad, x, lambd)
                with self.assertRaisesRegex(RuntimeError, "overflow"):
                    softshrink_backward(grad, x, lambd)

    @onlyNativeDeviceTypes
    @skipIfCrossRef
    @parametrize(
        "shapes, dims",
        [
            # normal trilinear operations
            subtest(
                ([(4, 3), (5, 3, 6), (4, 6)], ([1, 3], [0], [1, 2], [2, 3], 1)),
                name="bilinear",
            ),
            # negative dimension indices
            subtest(
                ([(4, 3), (5, 3, 6), (4, 6)], ([-3, -1], [0], [1, -2], [2, 3], 2)),
                name="neg_dims",
            ),
            # no dimensions to sum
            subtest(
                ([(2, 3), (3, 4), (2, 4)], ([2], [0], [1], [], 0)), name="no_sumdim"
            ),
            # zero size input dimensions
            subtest(
                ([(0, 3), (5, 3, 6), (0, 6)], ([1, 3], [0], [1, 2], [2, 3], 1)),
                name="zero_size",
            ),
        ],
    )
    def test_trilinear(self, device, shapes, dims):
        from torch._decomp.decompositions import _trilinear

        inputs = [torch.randn(s, device=device) for s in shapes]
        args = (*inputs, *dims)

        actual = _trilinear(*args)
        expected = torch._trilinear(*args)

        self.assertEqual(actual, expected)

    @onlyNativeDeviceTypes
    @skipIfCrossRef
    @parametrize(
        "dims",
        [
            subtest(([0], [0], [0], [2], 1), name="out_dim"),
            subtest(([0], [0], [0], [0], 0), name="unroll_dim"),
        ],
    )
    def test_trilinear_dim_expanded_by_all_inputs(self, device, dims):
        from torch._decomp.decompositions import _trilinear

        x = torch.randn(2, 3, device=device)

        actual = _trilinear(x, x, x, *dims)
        expected = torch._trilinear(x, x, x, *dims)

        self.assertEqual(actual, expected)

    @onlyNativeDeviceTypes
    @skipIfCrossRef
    @parametrize(
        "dtypes",
        [
            subtest((torch.float32, torch.float64, torch.float32), name="f32_f64"),
            subtest((torch.float64, torch.float32, torch.float32), name="f64_f32"),
            subtest((torch.bool, torch.bool, torch.bool), name="bool"),
            subtest((torch.float32, torch.int64, torch.int64), name="f32_i64"),
        ],
    )
    @parametrize("sumdim", [[], [1]])
    def test_trilinear_dtypes(self, device, dtypes, sumdim):
        from torch._decomp.decompositions import _trilinear

        a, b, c = (torch.randn(2, 3, device=device).to(dt) for dt in dtypes)
        args = (a, b, c, [], [], [], sumdim, 1)

        actual = _trilinear(*args)
        expected = torch._trilinear(*args)

        self.assertEqual(actual, expected, exact_dtype=True)

    @onlyNativeDeviceTypes
    @skipIfCrossRef
    @parametrize(
        "dtypes",
        [
            subtest((torch.int64, torch.float32), name="i64_f32"),
            subtest((torch.bool, torch.float32), name="bool_f32"),
            subtest((torch.float32, torch.complex64), name="f32_c64"),
        ],
    )
    def test_trilinear_unsafe_cast(self, device, dtypes):
        from torch._decomp.decompositions import _trilinear

        a, b = (torch.randn(2, 3, device=device).to(dt) for dt in dtypes)
        args = (a, b, b, [], [], [], [1], 1)

        with self.assertRaisesRegex(RuntimeError, "can't be cast"):
            torch._trilinear(*args)
        with self.assertRaisesRegex(RuntimeError, "can't be cast"):
            _trilinear(*args)

    @onlyNativeDeviceTypes
    @skipIfCrossRef
    def test_softshrink_backward_symbolic_lambd(self, device):
        # A symbolic lambd is not specialized, and is still range-checked
        from torch._dynamo.testing import CompileCounterWithBackend

        def fn(grad, x, lambd):
            return torch.ops.aten.softshrink_backward(grad, x, lambd)

        grad = torch.ones(4, device=device, dtype=torch.float16)
        x = torch.tensor([0.0, 3.0, -3.0, 2000.0], device=device, dtype=torch.float16)
        for lambds in ((1, 2, 1024), (0.5, 1.5, 1024.5)):
            torch._dynamo.reset()
            counter = CompileCounterWithBackend("aot_eager_decomp_partition")
            with torch._dynamo.config.patch(specialize_float=False):
                compiled = torch.compile(
                    fn, backend=counter, fullgraph=True, dynamic=True
                )
                for lambd in lambds:
                    self.assertEqual(compiled(grad, x, lambd), fn(grad, x, lambd))
                self.assertEqual(counter.frame_count, 1)
                with self.assertRaisesRegex(RuntimeError, "overflow"):
                    compiled(grad, x, type(lambds[0])(70000))

    @onlyNativeDeviceTypes
    @skipIfCrossRef
    @dtypes(torch.float32, torch.bfloat16)
    def test_softshrink_matches_kernel_bitwise(self, device, dtype):
        # NaN and signed zeros differ between backends. The input is long and
        # contiguous so that the CPU kernel takes its vectorized path.
        from torch._decomp.decompositions import softshrink_backward
        from torch._refs.nn.functional import softshrink

        lambd = 0.3
        bits = torch.int16 if dtype.itemsize == 2 else torch.int32
        snan = 0x7F81 if dtype.itemsize == 2 else 0x7F800001
        x = torch.cat(
            (
                torch.tensor(
                    [-1.0, -lambd, -0.25, -0.0, 0.0, 0.25, lambd, 1.0, float("nan")],
                    device=device,
                    dtype=dtype,
                ),
                torch.tensor([snan], device=device, dtype=bits).view(dtype),
            )
        ).repeat(64)
        grad = torch.tensor([1.5, -0.0], device=device, dtype=dtype).repeat(320)
        self.assertEqual(
            softshrink(x, lambd).view(bits),
            torch.ops.aten.softshrink(x, lambd).view(bits),
        )
        self.assertEqual(
            softshrink_backward(grad, x, lambd).view(bits),
            torch.ops.aten.softshrink_backward(grad, x, lambd).view(bits),
        )
        # With mixed dtypes, lambd is compared in the common dtype
        self.assertEqual(
            softshrink_backward(grad.float(), x, lambd),
            torch.ops.aten.softshrink_backward(grad.float(), x, lambd),
        )

    @onlyNativeDeviceTypes
    @skipIfCrossRef
    def test_contiguous_softmax(self, device):
        size = (2, 4, 3, 3)
        stride = (9, 18, 3, 1)
        dtype = torch.float32

        x = torch.randn(size, dtype=dtype, device=device)
        x = torch.as_strided(x, size, stride)

        ref = torch.ops.aten._softmax(x, -1, False)
        res = torch._decomp.decompositions._softmax(x, -1, False)
        self.assertEqual(ref.stride(), res.stride())

    @onlyNativeDeviceTypes
    @skipIfCrossRef
    def test_contiguous_log_softmax(self, device):
        size = (2, 4, 3, 3)
        stride = (9, 18, 3, 1)

        dtype = torch.float32
        x = torch.randn(size, dtype=dtype, device=device)
        x = torch.as_strided(x, size, stride)

        ref = torch.ops.aten._log_softmax(x, -1, False)
        res = torch._decomp.decompositions._log_softmax(x, -1, False)
        self.assertEqual(ref.stride(), res.stride())

    @onlyAccelerator
    def test_exponential_non_inf(self, device):
        inp = torch.empty((4, 400, 256), device=device)
        exp = torch._refs.exponential(inp)

        # The CUDA kernel builds each sample from the raw 32-bit draw, which rand_like has already rounded away, so
        # the ref matches it in distribution rather than elementwise.
        self.assertFalse(exp.isinf().any())
        self.assertTrue((exp > 0).all())
        self.assertEqual(exp.mean().item(), 1.0, atol=0.01, rtol=0)

    @unittest.skipIf(TEST_WITH_ASAN, "Skipped under ASAN")
    @skipIfCrossRef
    @onlyAccelerator
    def test_amp_batch_norm_backward(self, device):
        grad_out = torch.randn((1, 2, 16, 16), dtype=torch.float16, device=device)
        x = torch.randn((1, 2, 16, 16), dtype=torch.float16, device=device)
        weight = torch.randn((2,), dtype=torch.float32, device=device)
        rmean = torch.randn((2,), dtype=torch.float32, device=device)
        rvar = torch.randn((2,), dtype=torch.float32, device=device)
        mean = torch.randn((0,), dtype=torch.float32, device=device)

        ref = torch.ops.aten.native_batch_norm_backward(
            grad_out,
            x,
            weight,
            rmean,
            rvar,
            mean,
            mean,
            False,
            1e-05,
            [True, True, True],
        )
        res = torch._decomp.decompositions.native_batch_norm_backward(
            grad_out,
            x,
            weight,
            rmean,
            rvar,
            mean,
            mean,
            False,
            1e-05,
            [True, True, True],
        )
        for a, b in zip(ref, res):
            self.assertEqual(a.stride(), b.stride())
            self.assertEqual(a.dtype, b.dtype)

    @parametrize("train", [True, False])
    def test_batch_norm_backward_output_mask(self, device, train):
        # Masked-out outputs are undefined (None) in the native eager kernels;
        # the decomposition, which is also the meta kernel, must match so that
        # tracing (e.g. a frozen input with trainable affine params) sees the
        # same outputs.
        grad_out = torch.randn(2, 3, 4, 4, device=device)
        x = torch.randn(2, 3, 4, 4, device=device)
        weight = torch.randn(3, device=device)
        rmean = torch.randn(3, device=device)
        rvar = torch.rand(3, device=device) + 0.5
        if train:
            smean = torch.randn(3, device=device)
            sinvstd = torch.rand(3, device=device) + 0.5
        else:
            # Eval mode uses the running stats; pass empty saved stats, since
            # some backends use non-empty saved stats even in eval mode.
            smean = sinvstd = torch.empty(0, device=device)
        args = (grad_out, x, weight, rmean, rvar, smean, sinvstd, train, 1e-5)
        meta_args = tuple(
            a.to("meta") if isinstance(a, torch.Tensor) else a for a in args
        )
        for output_mask in itertools.product([False, True], repeat=3):
            mask = list(output_mask)
            ref = torch.ops.aten.native_batch_norm_backward(*args, mask)
            res = torch._decomp.decompositions.native_batch_norm_backward(*args, mask)
            meta = torch.ops.aten.native_batch_norm_backward(*meta_args, mask)
            for enabled, r, d, m in zip(output_mask, ref, res, meta):
                if enabled:
                    self.assertEqual(d, r, atol=1e-5, rtol=1e-5)
                    self.assertEqual(m.shape, r.shape)
                    self.assertEqual(m.dtype, r.dtype)
                    self.assertEqual(m.stride(), r.stride())
                else:
                    if torch.device(device).type in ("cpu", "cuda"):
                        # The native CPU/CUDA kernels honor the mask.
                        self.assertIsNone(r)
                    self.assertIsNone(d)
                    self.assertIsNone(m)

    @onlyNativeDeviceTypes
    @skipIfCrossRef
    def test_elu_backward(self, device):
        size = (2, 4, 3, 3)
        dtype = torch.float32
        grad_out = torch.randn(size, dtype=dtype, device=device)
        out = torch.randn(size, dtype=dtype, device=device)

        ref = torch.ops.aten.elu_backward(grad_out, 1.0, 1, 1, True, out)
        res = torch._decomp.decompositions.elu_backward(grad_out, 1.0, 1, 1, True, out)
        self.assertEqual(ref, res)

    @onlyNativeDeviceTypes
    @skipIfCrossRef
    def test_threshold_backward_dtype(self, device):
        grad = torch.randint(10, (4,), device=device)
        input_tensor = torch.randint(10, (4,), device=device)

        ref = torch.ops.aten.threshold_backward(grad, input_tensor, 1)
        res = torch._decomp.decompositions.threshold_backward(grad, input_tensor, 1)
        self.assertEqual(ref.dtype, res.dtype)

    @onlyNativeDeviceTypes
    @skipIfCrossRef
    def test_weight_norm_interface(self, device):
        g = torch.randn((3, 10, 10), device=device)
        v = torch.randn((1, 1, 10), device=device)

        ref = torch.ops.aten._weight_norm_interface(g, v, 2)
        res = torch._decomp.decompositions._weight_norm_interface(g, v, 2)
        self.assertTrue(torch.allclose(ref[0], res[0]))
        self.assertTrue(torch.allclose(ref[1], res[1]))

        inp = torch.rand([30, 10], device=device)
        inp2 = torch.rand([30, 1], device=device)

        self.assertEqual(
            torch.ops.aten._weight_norm_interface(inp, inp2),
            torch._decomp.decompositions._weight_norm_interface(inp, inp2),
        )

        # 1-D v: norm is the per-element abs, kept in float for reduced dtypes.
        # |v| is bounded away from zero so g / norm cannot overflow in half.
        for dtype in (torch.float, torch.half, torch.bfloat16):
            v1d = torch.linspace(-3, 3, 30, device=device, dtype=dtype)
            g1d = torch.randn(30, device=device, dtype=dtype)
            self.assertEqual(
                torch.ops.aten._weight_norm_interface(v1d, g1d),
                torch._decomp.decompositions._weight_norm_interface(v1d, g1d),
            )

        # rank-2 reduced dtypes: the norm is kept in float. The decomposition
        # rounds g / norm and the product separately, so allow a few ulps.
        for dtype in (torch.half, torch.bfloat16):
            v2d = torch.randn(30, 10, device=device, dtype=dtype)
            g2d = torch.randn(30, 1, device=device, dtype=dtype)
            self.assertEqual(
                torch.ops.aten._weight_norm_interface(v2d, g2d),
                torch._decomp.decompositions._weight_norm_interface(v2d, g2d),
                atol=1e-2,
                rtol=1e-2,
            )

    @onlyAccelerator
    @skipIfCrossRef
    @dtypes(torch.bfloat16, torch.float16)
    def test_native_dropout_backward_opmath(self, device, dtype):
        grad = torch.tensor([7 / 2048, -7 / 2048, 7 / 2048], device=device, dtype=dtype)
        mask = torch.tensor([True, True, False], device=device)
        scale = 1.0 / 0.9
        expected = aten.native_dropout_backward.default(grad, mask, scale)
        actual = decomposition_table[aten.native_dropout_backward.default](
            grad, mask, scale
        )
        self.assertEqual(actual, expected, atol=0, rtol=0)

    @onlyAccelerator
    @skipIfCrossRef
    def test_fused_dropout_decomposition_extreme_p(self, device):
        input_tensor = torch.randn(10, 10, dtype=torch.float32, device=device)

        ref_out, ref_mask = torch.ops.aten._fused_dropout(input_tensor, 0.0, None)
        decomp_out, decomp_mask = (
            torch._decomp.decompositions._fused_dropout_decomposition(
                input_tensor, 0.0, None
            )
        )
        self.assertTrue(torch.isnan(ref_out).all().item())
        self.assertFalse(ref_mask.bool().any().item())
        self.assertEqual(decomp_out.dtype, ref_out.dtype)
        self.assertEqual(decomp_mask.dtype, torch.uint8)
        self.assertEqual(decomp_out, ref_out, equal_nan=True)
        self.assertEqual(decomp_mask, ref_mask)

        ref_out, ref_mask = torch.ops.aten._fused_dropout(input_tensor, 1.0, None)
        decomp_out, decomp_mask = (
            torch._decomp.decompositions._fused_dropout_decomposition(
                input_tensor, 1.0, None
            )
        )
        self.assertEqual(ref_out, input_tensor)
        self.assertTrue(ref_mask.bool().all().item())
        self.assertEqual(decomp_out.dtype, ref_out.dtype)
        self.assertEqual(decomp_mask.dtype, torch.uint8)
        self.assertEqual(decomp_out, ref_out)
        self.assertEqual(decomp_mask, ref_mask)

    @onlyAccelerator
    @skipIfCrossRef
    def test_fused_dropout_compile_extreme_p(self, device):
        def fn(input_tensor, p, generator):
            return torch.ops.aten._fused_dropout(input_tensor, p, generator)

        def mask_dtype(input_tensor, p):
            return torch.ops.aten._fused_dropout(input_tensor, p, None)[1].dtype

        input_tensor = torch.randn(10, 10, dtype=torch.float32, device=device)
        compiled_fn = torch.compile(fn, backend="eager")
        compiled_mask_dtype = torch.compile(mask_dtype, backend="eager")

        for p in (0.0, 1.0):
            ref_out, ref_mask = fn(input_tensor, p, None)
            res_out, res_mask = compiled_fn(input_tensor, p, None)
            self.assertEqual(res_out.dtype, ref_out.dtype)
            self.assertEqual(res_mask.dtype, ref_mask.dtype)
            self.assertEqual(compiled_mask_dtype(input_tensor, p), ref_mask.dtype)
            self.assertEqual(res_out, ref_out, equal_nan=True)
            self.assertEqual(res_mask, ref_mask)

    @onlyCPU
    @skipIfCrossRef
    @skipOps(
        [
            xfail(
                "nn.functional.scaled_dot_product_attention",
                dtypes=[torch.half],
            ),
        ]
    )
    @ops(_sdpa_op_info)
    def test_sdpa(self, device, dtype, op):
        # SDPA doesn't support float16, this is aligned with aten/src/ATen/native/transformers/attention.cpp. If we
        # add support for float16 over there we should update this test as well.
        query_layer = torch.randn(1, 128, 100, 64, device=device, dtype=dtype)
        key_layer = torch.randn(1, 128, 100, 64, device=device, dtype=dtype)
        value_layer = torch.randn(1, 128, 100, 64, device=device, dtype=dtype)
        masks = [None, torch.ones((1, 1, 100, 100), device=device, dtype=torch.bool)]

        atol, rtol = dtype_precisions[dtype]

        for mask in masks:
            is_causal = mask is None
            decomposed_res = (
                torch._decomp.decompositions.scaled_dot_product_flash_attention_for_cpu(
                    query_layer, key_layer, value_layer, 0.0, is_causal, attn_mask=mask
                )
            )
            actual_res = decomposed_res[0]
            # Native CPU flash attention allocates empty_like(query).
            self.assertEqual(
                actual_res.stride(), torch.empty_like(query_layer).stride()
            )

            eager_res = op(
                query_layer,
                key_layer,
                value_layer,
                attn_mask=mask,
                dropout_p=0.0,
                is_causal=is_causal,
            )

            self.assertTrue(torch.allclose(actual_res, eager_res, atol=atol, rtol=rtol))

    @onlyCPU
    @parametrize(
        "make_query",
        [
            subtest(lambda randn: randn(2, 3, 4, 8), name="contiguous"),
            subtest(lambda randn: randn(4, 2, 3, 8).permute(1, 2, 0, 3), name="mha"),
            subtest(lambda randn: randn(2, 4, 3, 8).transpose(1, 2), name="bert"),
        ],
    )
    def test_cpu_flash_attention_output_layout(self, device, make_query):
        from torch._subclasses.fake_tensor import FakeTensorMode

        def randn(*shape):
            return torch.randn(*shape, device=device, dtype=torch.double)

        query = make_query(randn).requires_grad_()
        key = torch.randn_like(query, requires_grad=True)
        value = torch.randn_like(query, requires_grad=True)
        inputs = (query, key, value)
        decompose = (
            torch._decomp.decompositions.scaled_dot_product_flash_attention_for_cpu
        )
        expected = aten._scaled_dot_product_flash_attention_for_cpu(*inputs)[0]
        actual = decompose(*inputs)[0]
        self.assertEqual(actual, expected)
        self.assertEqual(actual.stride(), expected.stride())

        with FakeTensorMode() as mode:
            fake_inputs = tuple(mode.from_tensor(x) for x in inputs)
            fake_actual = decompose(*fake_inputs)[0]
        self.assertEqual(fake_actual.stride(), expected.stride())

        grad = torch.randn_like(expected)
        self.assertEqual(
            torch.autograd.grad(actual, inputs, grad),
            torch.autograd.grad(expected, inputs, grad),
        )

    @onlyCPU
    def test_native_layer_norm_cpu_decomp(self, device):
        def f(x, w, b):
            return torch.ops.aten.native_layer_norm.default(x, [1, 2, 3], w, b, eps=0.5)

        x = torch.randn(1, 2, 3, dtype=torch.bfloat16, device="cpu")
        w = torch.randn(1, 2, 3, dtype=torch.bfloat16, requires_grad=True, device="cpu")
        b = torch.randn(1, 2, 3, dtype=torch.bfloat16, requires_grad=True, device="cpu")
        out_ref = f(x, w, b)

        from torch._subclasses.fake_tensor import FakeTensorMode

        with enable_python_dispatcher(), FakeTensorMode():
            x = torch.randn(1, 2, 3, dtype=torch.bfloat16, device="cpu")
            w = torch.randn(
                1, 2, 3, dtype=torch.bfloat16, requires_grad=True, device="cpu"
            )
            b = torch.randn(
                1, 2, 3, dtype=torch.bfloat16, requires_grad=True, device="cpu"
            )
            out = f(x, w, b)

        for o_ref, o in zip(out_ref, out):
            self.assertEqual(o_ref.dtype, o.dtype)

    @onlyAccelerator
    @unittest.skipIf(
        TEST_CUDA and not PLATFORM_SUPPORTS_TRITON, "triton requires CUDA with SM>=7.0"
    )
    def test_rms_norm_decomp_cuda(self, device):
        @torch.compile
        def rms_norm_sinh(a, b, c):
            output = torch.nn.functional.rms_norm(a, b, c)
            return torch.sinh(output)

        normalized_shape_arg = (3, 3, 3)
        input_tensor = torch.randn(3, 3, 3, device=device, requires_grad=True)
        weight_tensor = torch.randn(3, 3, 3, device=device, requires_grad=True)

        def forward_pass_fn():
            return rms_norm_sinh(input_tensor, normalized_shape_arg, weight_tensor)

        model_output, generated_codes = torch._inductor.utils.run_fw_bw_and_get_code(
            forward_pass_fn
        )

        # check RMSNorm was fused with sinh
        self.assertTrue("triton_per_fused__fused_rms_norm_sinh" in generated_codes[0])
        bw_name = "triton_per_fused__fused_rms_norm__fused_rms_norm_backward_cosh_mul"
        if IS_WINDOWS:
            # Inductor caps long fused kernel names on Windows (MAX_PATH).
            bw_name = bw_name[: len("triton_per_") + 41]
        self.assertTrue(bw_name in generated_codes[1])

    @onlyAccelerator
    @skipIfCrossRef
    def test_addmm_out_dtype_decomp(self, device):
        cases = [
            {"beta": 1, "alpha": 1},
            {"beta": 0, "alpha": 1},
            {"beta": 2, "alpha": 3},
        ]
        for kwargs in cases:
            a = torch.randn(4, 8, dtype=torch.bfloat16, device=device)
            b = torch.randn(8, 4, dtype=torch.bfloat16, device=device)
            c = torch.randn(4, 4, dtype=torch.float32, device=device)

            ref = torch.ops.aten.addmm.dtype(c, a, b, torch.float32, **kwargs)
            res = torch._decomp.decompositions.addmm_dtype(
                c, a, b, out_dtype=torch.float32, **kwargs
            )

            self.assertEqual(res.dtype, torch.float32)
            self.assertEqual(res, ref)

    @onlyCPU
    @skipIfCrossRef
    def test_addmv_decomp_rejects_mixed_dtype(self, device):
        addmv_decomp = get_decompositions([aten.addmv.default])[aten.addmv.default]
        input = torch.tensor([2.7], dtype=torch.float32, device=device)
        mat = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32, device=device)
        vec = torch.tensor([1, 2], dtype=torch.int32, device=device)

        with self.assertRaisesRegex(RuntimeError, "same dtype"):
            addmv_decomp(input, mat, vec)

    @onlyCPU
    @skipIfCrossRef
    def test_addmm_addmv_decomp_reject_input_wider_than_output(self, device):
        # addmm_out_cpu and addmv_impl_cpu expand `self` to the mm/mv result
        # shape, so `input` broadcasts *to* it rather than widening it. The
        # decompositions have to reject the same shapes, otherwise a compiled
        # addmm/addmv returns a result eager refuses to produce.
        addmm_decomp = get_decompositions([aten.addmm.default])[aten.addmm.default]
        addmv_decomp = get_decompositions([aten.addmv.default])[aten.addmv.default]

        input = torch.randn(500, 1, device=device)
        mat1 = torch.randn(1, 1, device=device)
        mat2 = torch.randn(1, 1, device=device)
        with self.assertRaisesRegex(RuntimeError, "expand"):
            torch.addmm(input, mat1, mat2)
        with self.assertRaisesRegex(RuntimeError, "expand"):
            addmm_decomp(input, mat1, mat2)

        vec_input = torch.randn(500, device=device)
        mat = torch.randn(1, 5, device=device)
        vec = torch.randn(5, device=device)
        with self.assertRaisesRegex(RuntimeError, "size mismatch"):
            torch.addmv(vec_input, mat, vec)
        with self.assertRaisesRegex(RuntimeError, "expand"):
            addmv_decomp(vec_input, mat, vec)

    @onlyCPU
    @skipIfCrossRef
    def test_linalg_vector_norm_decomp_correctness(self, device):
        decomp = decomposition_table[aten.linalg_vector_norm.default]

        def make_input(shape, dtype):
            if dtype.is_complex:
                real = torch.randn(shape, device=device)
                imag = torch.randn(shape, device=device)
                return (real + 1j * imag).to(dtype)
            return torch.randn(shape, device=device, dtype=dtype)

        cases = [
            ((2, 3), torch.float32, 2, None, False, None),
            ((2, 3), torch.float32, 0, 1, True, torch.float64),
            ((2, 1, 3), torch.float64, float("inf"), (-2, -1), False, None),
            ((2, 3), torch.float32, 3.5, (), True, None),
            ((1,), torch.float64, 6, (), False, None),
            ((2, 3), torch.complex64, 1, 1, True, torch.complex128),
            ((2, 3), torch.complex64, float("-inf"), None, False, None),
        ]
        for shape, input_dtype, ord, dim, keepdim, dtype in cases:
            x = make_input(shape, input_dtype)
            actual = decomp(x, ord=ord, dim=dim, keepdim=keepdim, dtype=dtype)
            expected = torch.linalg.vector_norm(
                x, ord=ord, dim=dim, keepdim=keepdim, dtype=dtype
            )
            self.assertEqual(actual, expected)

        gradcheck_cases = [
            (
                torch.tensor(-4.826984902407649, device=device, dtype=torch.float64),
                6,
                None,
                False,
            ),
            (
                torch.randn(2, 3, device=device, dtype=torch.float64) + 0.5,
                3.5,
                (),
                True,
            ),
            (torch.randn(2, 3, device=device, dtype=torch.float64) + 0.5, 2, 1, True),
        ]
        for x, ord, dim, keepdim in gradcheck_cases:
            x.requires_grad_()
            self.assertTrue(
                torch.autograd.gradcheck(
                    lambda x: decomp(x, ord=ord, dim=dim, keepdim=keepdim), (x,)
                )
            )


instantiate_device_type_tests(DecompOneOffTests, globals(), allow_xpu=True)


class HasDecompTest(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def setUp(self):
        super().setUp()
        self.maxDiff = None

    @staticmethod
    def _can_appear_in_trace(op: torch._ops.OpOverload) -> bool:
        has_tensor_arg = any(
            "Tensor" in str(a.type)
            for a in itertools.chain(op._schema.arguments, op._schema.returns)
        )
        if not has_tensor_arg:
            return False

        try:
            # CompositeImplicitAutograd ops are transparent to the tracer, so don't need decompositions
            return not _is_cia_op(op)
        except RuntimeError as e:
            # has_key fails for some jit-registered ops, which shouldn't be
            # relevant here anyway
            if "does not exist" in str(e):
                return False
            raise

    def test_has_decomposition(self):
        def all_aten_overloads():
            for name in torch._C._dispatch_get_all_op_names():
                if not name.startswith("aten::"):
                    continue

                name = name[6:]
                if "." in name:
                    packet_name, overload_name = name.split(".")
                else:
                    packet_name, overload_name = name, "default"

                packet = getattr(aten, packet_name)
                if not isinstance(packet, torch._ops.OpOverloadPacket):
                    raise AssertionError(
                        f"expected OpOverloadPacket, got {type(packet)}"
                    )
                op = getattr(packet, overload_name)
                yield op

        # This is for operators that are only registered in some CI
        # configurations, so would cause the test to fail
        allow_list = {aten.get_gradients.default}

        overloads_wanting_decomp = {
            op for op in all_aten_overloads() if self._can_appear_in_trace(op)
        }
        ops_missing_decomp = overloads_wanting_decomp - decomposition_table.keys()
        ops_missing_decomp -= allow_list
        self.assertExpected(
            "".join(sorted(op.name() + "\n" for op in ops_missing_decomp))
        )

    def test_aten_core_operators(self):
        # If a decomposition isn't included in the core decompositions,
        # then it must decompose a core ATen operator.
        #
        # See NOTE [Core ATen Ops]
        #
        # If this test fails then either:
        # - Add the decomposition to torch._decomp.core_aten_decompositions,
        #   if decomposition should be used by inductor (not a core operator).
        # - Run this test again with EXPECTTEST_ACCEPT=1 to update the list of
        #   core ATen operators (and inductor will not use the decomposition).

        # Some decompositions are registered for CompositeImplicitAutograd
        # operators, which never appear in AOTAutograd's graph so are never used.
        useful_decomps = {
            op
            for op in decomposition_table
            if isinstance(op, torch._ops.OpOverload) and self._can_appear_in_trace(op)
        }
        core_decomps = torch._decomp.core_aten_decompositions().keys()
        core_aten_ops = useful_decomps - core_decomps
        self.assertExpected("".join(sorted(op.name() + "\n" for op in core_aten_ops)))

    def test_conv1d_decomposition(self):
        from torch._inductor.decomposition import conv1d_to_conv2d

        def check_case(
            N=2,
            C_in=3,
            C_out=5,
            L=37,
            K=5,
            stride=2,
            padding=3,
            dilation=1,
            groups=1,
            dtype=torch.float32,
            device="cpu",
        ):
            torch.manual_seed(0)
            x = torch.randn(N, C_in, L, dtype=dtype, device=device)
            w = torch.randn(C_out, C_in // groups, K, dtype=dtype, device=device)
            b = torch.randn(C_out, dtype=dtype, device=device)

            ref = torch.ops.aten.conv1d.default(
                x,
                w,
                b,
                stride=[stride],
                padding=[padding],
                dilation=[dilation],
                groups=groups,
            )
            got = conv1d_to_conv2d(
                x,
                w,
                b,
                stride=[stride],
                padding=[padding],
                dilation=[dilation],
                groups=groups,
            )
            self.assertTrue(torch.allclose(ref, got, atol=1e-5, rtol=1e-5))

        # A few cases
        check_case()  # default
        check_case(stride=1, padding=0, K=3)
        check_case(stride=3, padding=4, K=7)
        check_case(dilation=2, padding=6, K=5)  # dilation
        check_case(groups=1, C_in=8, C_out=12)  # groups=1 bigger
        check_case(groups=2, C_in=8, C_out=12)  # grouped conv

    @torch._dynamo.config.patch("capture_scalar_outputs", True)
    @torch._dynamo.config.patch("capture_dynamic_output_shape_ops", True)
    def test_mm_decompose_mm_dde(self):
        def fuzzed_program(
            arg_0,
            arg_1,
            arg_2,
            arg_3,
            arg_4,
            arg_5,
            arg_6,
            arg_7,
            arg_8,
            arg_9,
            arg_10,
            arg_11,
            arg_12,
            arg_13,
            arg_14,
            arg_15,
            arg_16,
            arg_17,
            arg_18,
            sentinel,
        ):
            var_node_6 = (
                arg_0  # size=(9, 9, 9), stride=(81, 9, 1), dtype=float64, device=cuda
            )
            var_node_7 = (
                arg_1  # size=(9, 9, 11), stride=(99, 11, 1), dtype=float64, device=cuda
            )
            var_node_5 = torch.matmul(
                var_node_6.to(torch.float64), var_node_7.to(torch.float64)
            )  # size=(9, 9, 11), stride=(99, 11, 1), dtype=float64, device=cuda
            var_node_9 = torch.full(
                (9, 11, 12), 1.5758497316910556, dtype=torch.float64
            )  # size=(9, 11, 12), stride=(132, 12, 1), dtype=float64, device=cuda
            var_node_10 = (
                arg_2  # size=(9, 12, 8), stride=(96, 8, 1), dtype=float64, device=cuda
            )
            var_node_8 = torch.matmul(
                var_node_9.to(torch.float64), var_node_10.to(torch.float64)
            )  # size=(9, 11, 8), stride=(88, 8, 1), dtype=float64, device=cuda
            var_node_4 = torch.matmul(
                var_node_5.to(torch.float64), var_node_8.to(torch.float64)
            )  # size=(9, 9, 8), stride=(72, 8, 1), dtype=float64, device=cuda
            var_node_13 = arg_3  # size=(9, 8, 13), stride=(104, 13, 1), dtype=float64, device=cuda
            var_node_14 = (
                arg_4  # size=(9, 13, 7), stride=(91, 7, 1), dtype=float64, device=cuda
            )
            var_node_12 = torch.matmul(
                var_node_13.to(torch.float64), var_node_14.to(torch.float64)
            )  # size=(9, 8, 7), stride=(56, 7, 1), dtype=float64, device=cuda
            var_node_15 = arg_5  # size=(9, 7, 16), stride=(112, 16, 1), dtype=float64, device=cuda
            var_node_11 = torch.matmul(
                var_node_12.to(torch.float64), var_node_15.to(torch.float64)
            )  # size=(9, 8, 16), stride=(128, 16, 1), dtype=float64, device=cuda
            var_node_3 = torch.matmul(
                var_node_4.to(torch.float64), var_node_11.to(torch.float64)
            )  # size=(9, 9, 16), stride=(144, 16, 1), dtype=float64, device=cuda
            var_node_17 = arg_6  # size=(9, 16, 12), stride=(192, 12, 1), dtype=float64, device=cuda
            var_node_18 = arg_7  # size=(9, 12, 11), stride=(132, 11, 1), dtype=float64, device=cuda
            var_node_16 = torch.matmul(
                var_node_17.to(torch.float64), var_node_18.to(torch.float64)
            )  # size=(9, 16, 11), stride=(176, 11, 1), dtype=float64, device=cuda
            var_node_2 = torch.matmul(
                var_node_3.to(torch.float64), var_node_16.to(torch.float64)
            )  # size=(9, 9, 11), stride=(99, 11, 1), dtype=float64, device=cuda
            var_node_23 = torch.full(
                (156, 8), -0.5249394453404403, dtype=torch.float64
            )  # size=(156, 8), stride=(8, 1), dtype=float64, device=cuda
            var_node_24 = torch.full(
                (8, 9), 0.9331226188585692, dtype=torch.float64
            )  # size=(8, 9), stride=(9, 1), dtype=float64, device=cuda
            var_node_22 = torch.matmul(
                var_node_23.to(torch.float64), var_node_24.to(torch.float64)
            )  # size=(156, 9), stride=(9, 1), dtype=float64, device=cuda
            var_node_26 = torch.full(
                (9, 13), -0.9276381954691514, dtype=torch.float64
            )  # size=(9, 13), stride=(13, 1), dtype=float64, device=cuda
            var_node_27 = torch.full(
                (13, 16), 0.024752238943232543, dtype=torch.float64
            )  # size=(13, 16), stride=(16, 1), dtype=float64, device=cuda
            var_node_25 = torch.matmul(
                var_node_26.to(torch.float64), var_node_27.to(torch.float64)
            )  # size=(9, 16), stride=(16, 1), dtype=float64, device=cuda
            var_node_21 = torch.matmul(
                var_node_22.to(torch.float64), var_node_25.to(torch.float64)
            )  # size=(156, 16), stride=(16, 1), dtype=float64, device=cuda
            var_node_29 = arg_8
            _x_nz = torch.zeros(
                (9, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1),
                dtype=torch.bool,
                device=var_node_29.device,
            )
            _x_nz_flat = _x_nz.reshape(-1)
            _x_nz_flat[:9] = True
            var_node_28 = torch.nonzero(
                _x_nz
            )  # size=(9, 11), stride=(11, 1), dtype=int64, device=cuda
            var_node_20 = torch.nn.functional.embedding(
                torch.clamp(var_node_28.to(torch.int64), 0, var_node_21.size(0) - 1),
                var_node_21,
            )  # size=(9, 11, 16), stride=(176, 16, 1), dtype=float64, device=cuda
            var_node_33 = torch.full(
                (9, 16, 5), 1.0707914920634904, dtype=torch.float64
            )  # size=(9, 16, 5), stride=(80, 5, 1), dtype=float64, device=cuda
            var_node_34 = torch.full(
                (9, 5, 10), -0.44934093079047227, dtype=torch.float64
            )  # size=(9, 5, 10), stride=(50, 10, 1), dtype=float64, device=cuda
            var_node_32 = torch.matmul(
                var_node_33.to(torch.float64), var_node_34.to(torch.float64)
            )  # size=(9, 16, 10), stride=(160, 10, 1), dtype=float64, device=cuda
            var_node_36 = (
                arg_9  # size=(9, 10, 1), stride=(10, 1, 1), dtype=float64, device=cuda
            )
            var_node_37 = torch.full(
                (9, 1, 11), -1.874293687140311, dtype=torch.float64
            )  # size=(9, 1, 11), stride=(11, 11, 1), dtype=float64, device=cuda
            var_node_35 = torch.matmul(
                var_node_36.to(torch.float64), var_node_37.to(torch.float64)
            )  # size=(9, 10, 11), stride=(110, 11, 1), dtype=float64, device=cuda
            var_node_31 = torch.matmul(
                var_node_32.to(torch.float64), var_node_35.to(torch.float64)
            )  # size=(9, 16, 11), stride=(176, 11, 1), dtype=float64, device=cuda
            var_node_40 = torch.full(
                (990, 2), 0.4084376380351558, dtype=torch.float64
            )  # size=(990, 2), stride=(2, 1), dtype=float64, device=cuda
            var_node_41 = torch.full(
                (2,), 0.982671965550022, dtype=torch.float64
            )  # size=(2,), stride=(1,), dtype=float64, device=cuda
            var_node_39 = torch.matmul(
                var_node_40.to(torch.float64), var_node_41.to(torch.float64)
            )  # size=(990,), stride=(1,), dtype=float64, device=cuda
            var_node_38 = torch.reshape(
                var_node_39, [9, 11, 10]
            )  # size=(9, 11, 10), stride=(110, 10, 1), dtype=float64, device=cuda
            var_node_30 = torch.matmul(
                var_node_31.to(torch.float64), var_node_38.to(torch.float64)
            )  # size=(9, 16, 10), stride=(160, 10, 1), dtype=float64, device=cuda
            var_node_19 = torch.matmul(
                var_node_20.to(torch.float64), var_node_30.to(torch.float64)
            )  # size=(9, 11, 10), stride=(110, 10, 1), dtype=float64, device=cuda
            var_node_1 = torch.matmul(
                var_node_2.to(torch.float64), var_node_19.to(torch.float64)
            )  # size=(9, 9, 10), stride=(90, 10, 1), dtype=float64, device=cuda
            var_node_47 = arg_10  # size=(9, 10, 15), stride=(150, 15, 1), dtype=float64, device=cuda
            var_node_48 = torch.full(
                (9, 15, 2), -0.3349339402390618, dtype=torch.float64
            )  # size=(9, 15, 2), stride=(30, 2, 1), dtype=float64, device=cuda
            var_node_46 = torch.matmul(
                var_node_47.to(torch.float64), var_node_48.to(torch.float64)
            )  # size=(9, 10, 2), stride=(20, 2, 1), dtype=float64, device=cuda
            var_node_50 = (
                arg_11  # size=(9, 2, 7), stride=(14, 7, 1), dtype=float64, device=cuda
            )
            var_node_51 = (
                arg_12  # size=(9, 7, 2), stride=(14, 2, 1), dtype=float64, device=cuda
            )
            var_node_49 = torch.matmul(
                var_node_50.to(torch.float64), var_node_51.to(torch.float64)
            )  # size=(9, 2, 2), stride=(4, 2, 1), dtype=float64, device=cuda
            var_node_45 = torch.matmul(
                var_node_46.to(torch.float64), var_node_49.to(torch.float64)
            )  # size=(9, 10, 2), stride=(20, 2, 1), dtype=float64, device=cuda
            var_node_52 = torch.full(
                (9, 2, 1), -0.4046675639434615, dtype=torch.float64
            )  # size=(9, 2, 1), stride=(2, 1, 1), dtype=float64, device=cuda
            var_node_44 = torch.matmul(
                var_node_45.to(torch.float64), var_node_52.to(torch.float64)
            )  # size=(9, 10, 1), stride=(10, 1, 1), dtype=float64, device=cuda
            var_node_56 = (
                arg_13  # size=(9, 1, 1), stride=(1, 1, 1), dtype=float64, device=cuda
            )
            var_node_55 = torch.nn.functional.rms_norm(
                var_node_56.to(torch.float64), (1,)
            )  # size=(9, 1, 1), stride=(1, 1, 1), dtype=float64, device=cuda
            var_node_57 = torch.full(
                (9, 1, 8), 0.17877664640931384, dtype=torch.float64
            )  # size=(9, 1, 8), stride=(8, 8, 1), dtype=float64, device=cuda
            var_node_54 = torch.matmul(
                var_node_55.to(torch.float64), var_node_57.to(torch.float64)
            )  # size=(9, 1, 8), stride=(8, 8, 1), dtype=float64, device=cuda
            var_node_60 = arg_14  # size=(9, 8, 10), stride=(80, 10, 1), dtype=float64, device=cuda
            var_node_61 = torch.full(
                (9, 10, 6), 0.43614806380221494, dtype=torch.float64
            )  # size=(9, 10, 6), stride=(60, 6, 1), dtype=float64, device=cuda
            var_node_59 = torch.matmul(
                var_node_60.to(torch.float64), var_node_61.to(torch.float64)
            )  # size=(9, 8, 6), stride=(48, 6, 1), dtype=float64, device=cuda
            var_node_63 = (
                arg_15  # size=(9, 6, 3), stride=(18, 3, 1), dtype=float64, device=cuda
            )
            var_node_64 = torch.full(
                (9, 3, 8), -0.042774422041922854, dtype=torch.float64
            )  # size=(9, 3, 8), stride=(24, 8, 1), dtype=float64, device=cuda
            var_node_62 = torch.matmul(
                var_node_63.to(torch.float64), var_node_64.to(torch.float64)
            )  # size=(9, 6, 8), stride=(48, 8, 1), dtype=float64, device=cuda
            var_node_58 = torch.matmul(
                var_node_59.to(torch.float64), var_node_62.to(torch.float64)
            )  # size=(9, 8, 8), stride=(64, 8, 1), dtype=float64, device=cuda
            var_node_53 = torch.matmul(
                var_node_54.to(torch.float64), var_node_58.to(torch.float64)
            )  # size=(9, 1, 8), stride=(8, 8, 1), dtype=float64, device=cuda
            var_node_43 = torch.matmul(
                var_node_44.to(torch.float64), var_node_53.to(torch.float64)
            )  # size=(9, 10, 8), stride=(80, 8, 1), dtype=float64, device=cuda
            var_node_68 = arg_16  # size=(9, 8, 16), stride=(128, 16, 1), dtype=float64, device=cuda
            var_node_70 = torch.full(
                (9, 16, 15), 0.24947808634496438, dtype=torch.float64
            )  # size=(9, 16, 15), stride=(240, 15, 1), dtype=float64, device=cuda
            var_node_71 = torch.full(
                (9, 15, 7), -0.09035245509773453, dtype=torch.float64
            )  # size=(9, 15, 7), stride=(105, 7, 1), dtype=float64, device=cuda
            var_node_69 = torch.matmul(
                var_node_70.to(torch.float64), var_node_71.to(torch.float64)
            )  # size=(9, 16, 7), stride=(112, 7, 1), dtype=float64, device=cuda
            var_node_67 = torch.matmul(
                var_node_68.to(torch.float64), var_node_69.to(torch.float64)
            )  # size=(9, 8, 7), stride=(56, 7, 1), dtype=float64, device=cuda
            var_node_74 = torch.full(
                (9, 7, 1), 0.05671950481832341, dtype=torch.float64
            )  # size=(9, 7, 1), stride=(7, 1, 1), dtype=float64, device=cuda
            var_node_73 = torch.nn.functional.gelu(
                var_node_74
            )  # size=(9, 7, 1), stride=(7, 1, 1), dtype=float64, device=cuda
            var_node_76 = torch.full(
                (9, 1, 2), -0.019912810353597852, dtype=torch.float64
            )  # size=(9, 1, 2), stride=(2, 2, 1), dtype=float64, device=cuda
            var_node_77 = (
                arg_17  # size=(9, 2, 7), stride=(14, 7, 1), dtype=float64, device=cuda
            )
            var_node_75 = torch.matmul(
                var_node_76.to(torch.float64), var_node_77.to(torch.float64)
            )  # size=(9, 1, 7), stride=(7, 7, 1), dtype=float64, device=cuda
            var_node_72 = torch.matmul(
                var_node_73.to(torch.float64), var_node_75.to(torch.float64)
            )  # size=(9, 7, 7), stride=(49, 7, 1), dtype=float64, device=cuda
            var_node_66 = torch.matmul(
                var_node_67.to(torch.float64), var_node_72.to(torch.float64)
            )  # size=(9, 8, 7), stride=(56, 7, 1), dtype=float64, device=cuda
            var_node_78 = arg_18  # size=(9, 7, 13), stride=(91, 13, 1), dtype=float64, device=cuda
            var_node_65 = torch.matmul(
                var_node_66.to(torch.float64), var_node_78.to(torch.float64)
            )  # size=(9, 8, 13), stride=(104, 13, 1), dtype=float64, device=cuda
            var_node_42 = torch.matmul(
                var_node_43.to(torch.float64), var_node_65.to(torch.float64)
            )  # size=(9, 10, 13), stride=(130, 13, 1), dtype=float64, device=cuda
            var_node_0 = torch.matmul(
                var_node_1.to(torch.float64), var_node_42.to(torch.float64)
            )  # size=(9, 9, 13), stride=(117, 13, 1), dtype=float64, device=cuda
            # Ensure gradient computation by multiplying with sentinel and taking real part
            result = var_node_0 * sentinel
            if result.is_complex():
                result = result.real
            return result

        # Sentinel tensor to ensure gradient computation
        sentinel = torch.tensor(1.0, requires_grad=True)

        arg_0 = torch.as_strided(
            torch.randn(729).to(torch.float64), (9, 9, 9), (81, 9, 1)
        )
        arg_1 = torch.as_strided(
            torch.randn(891).to(torch.float64), (9, 9, 11), (99, 11, 1)
        )
        arg_2 = torch.as_strided(
            torch.randn(864).to(torch.float64), (9, 12, 8), (96, 8, 1)
        )
        arg_3 = torch.as_strided(
            torch.randn(936).to(torch.float64), (9, 8, 13), (104, 13, 1)
        )
        arg_4 = torch.as_strided(
            torch.randn(819).to(torch.float64), (9, 13, 7), (91, 7, 1)
        )
        arg_5 = torch.as_strided(
            torch.randn(1008).to(torch.float64), (9, 7, 16), (112, 16, 1)
        )
        arg_6 = torch.as_strided(
            torch.randn(1728).to(torch.float64), (9, 16, 12), (192, 12, 1)
        )
        arg_7 = torch.as_strided(
            torch.randn(1188).to(torch.float64), (9, 12, 11), (132, 11, 1)
        )
        arg_8 = torch.as_strided(
            torch.randint(0, 2, (1,), dtype=torch.int8).bool(),
            (1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1),
            (1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1),
        )
        arg_9 = torch.as_strided(
            torch.randn(90).to(torch.float64), (9, 10, 1), (10, 1, 1)
        )
        arg_10 = torch.as_strided(
            torch.randn(1350).to(torch.float64), (9, 10, 15), (150, 15, 1)
        )
        arg_11 = torch.as_strided(
            torch.randn(126).to(torch.float64), (9, 2, 7), (14, 7, 1)
        )
        arg_12 = torch.as_strided(
            torch.randn(126).to(torch.float64), (9, 7, 2), (14, 2, 1)
        )
        arg_13 = torch.as_strided(
            torch.randn(9).to(torch.float64), (9, 1, 1), (1, 1, 1)
        )
        arg_14 = torch.as_strided(
            torch.randn(720).to(torch.float64), (9, 8, 10), (80, 10, 1)
        )
        arg_15 = torch.as_strided(
            torch.randn(162).to(torch.float64), (9, 6, 3), (18, 3, 1)
        )
        arg_16 = torch.as_strided(
            torch.randn(1152).to(torch.float64), (9, 8, 16), (128, 16, 1)
        )
        arg_17 = torch.as_strided(
            torch.randn(126).to(torch.float64), (9, 2, 7), (14, 7, 1)
        )
        arg_18 = torch.as_strided(
            torch.randn(819).to(torch.float64), (9, 7, 13), (91, 13, 1)
        )

        args = (
            arg_0,
            arg_1,
            arg_2,
            arg_3,
            arg_4,
            arg_5,
            arg_6,
            arg_7,
            arg_8,
            arg_9,
            arg_10,
            arg_11,
            arg_12,
            arg_13,
            arg_14,
            arg_15,
            arg_16,
            arg_17,
            arg_18,
        ) + (sentinel,)
        result_original = fuzzed_program(*args)
        compiled_program = torch.compile(fuzzed_program, fullgraph=True, dynamic=True)
        result_compiled = compiled_program(*args)

        # Both should succeed without NameError
        self.assertTrue(
            torch.allclose(result_original, result_compiled, rtol=1e-5, atol=1e-5)
        )


class TestProxyOnlyDecompositionRegistry(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_builtin_tables_invariant(self):
        import torch._meta_registrations
        import torch.onnx.ops
        from torch._decomp import (
            _is_proxy_only_decomp,
            meta_table,
            pre_autograd_decomposition_table,
        )
        from torch._decomp.decompositions_for_jvp import decomposition_table_for_jvp
        from torch._decomp.decompositions_for_rng import (
            extra_random_decomps,
            rng_decompositions,
        )
        from torch._higher_order_ops.flex_gemm import FLEX_GEMM_FAST_MATH_DECOMPOSITIONS
        from torch._inductor.decomposition import (
            decompositions as inductor_decomps,
            fast_random_decomps,
            select_decomp_table,
        )

        tables = (
            ("decomposition_table", decomposition_table),
            ("pre_autograd_decomposition_table", pre_autograd_decomposition_table),
            ("meta_table", meta_table),
            ("core_aten_decompositions", core_aten_decompositions()),
            ("inductor.decompositions", inductor_decomps),
            ("inductor.fast_random_decomps", fast_random_decomps()),
            ("inductor.select_decomp_table", select_decomp_table()),
            ("rng_decompositions", rng_decompositions),
            ("extra_random_decomps", extra_random_decomps),
            ("decomposition_table_for_jvp", decomposition_table_for_jvp),
            ("FLEX_GEMM_FAST_MATH_DECOMPOSITIONS", FLEX_GEMM_FAST_MATH_DECOMPOSITIONS),
            ("ONNX_ATEN_DECOMP_TABLE", torch.onnx.ops.aten_decompositions()),
        )
        for table_name, table in tables:
            with self.subTest(table=table_name):
                unmarked = [
                    (str(op), fn)
                    for op, fn in table.items()
                    if not _is_proxy_only_decomp(fn)
                ]
                self.assertEqual(
                    unmarked,
                    [],
                    f"Built-in table {table_name} has entries not marked proxy-only",
                )

        # Every built-in ATen Python CompositeImplicitAutograd py_impl must be
        # classified as proxy-only.
        cia_key = DispatchKey.CompositeImplicitAutograd
        builtin_cia_kernels = []
        for name in dir(aten):
            pkt = getattr(aten, name, None)
            if isinstance(pkt, torch._ops.OpOverloadPacket):
                for ol_name in pkt.overloads():
                    ol = getattr(pkt, ol_name)
                    kernel = ol.py_kernels.get(cia_key)
                    if kernel is not None and not isinstance(kernel, DispatchKey):
                        builtin_cia_kernels.append((ol, kernel))
        self.assertGreater(len(builtin_cia_kernels), 0)
        for op, kernel in builtin_cia_kernels:
            with self.subTest(cia_op=str(op)):
                self.assertTrue(_is_proxy_only_decomp(kernel))

        # Original module-level callables distinct from their `_convert_out_params`
        # wrappers, direct module-level helpers, and built-in CIA kernels
        # registered before `torch._decomp` loads must also be classified as
        # proxy-only.
        from torch._subclasses.fake_impls import to_dense_composite_impl

        self.assertIsNot(
            torch._decomp.decompositions.tanh_backward,
            decomposition_table[aten.tanh_backward.default],
        )
        self.assertTrue(
            _is_proxy_only_decomp(torch._decomp.decompositions.tanh_backward)
        )
        self.assertTrue(
            _is_proxy_only_decomp(torch._decomp.decompositions.nop_decomposition)
        )
        self.assertTrue(_is_proxy_only_decomp(to_dense_composite_impl))

    def test_export_cia_and_user_cia_overrides(self):
        from torch._decomp import _is_proxy_only_decomp, _PROXY_ONLY_DECOMPS
        from torch._export.utils import _get_decomp_for_cia

        before_size = len(_PROXY_ONLY_DECOMPS)
        linear_cia = _get_decomp_for_cia(aten.linear.default)
        matmul_cia = _get_decomp_for_cia(aten.matmul.default)
        self.assertTrue(_is_proxy_only_decomp(linear_cia))
        self.assertTrue(_is_proxy_only_decomp(matmul_cia))
        # Structural matching for C++ CIA shims must not grow the registry.
        self.assertEqual(len(_PROXY_ONLY_DECOMPS), before_size)

        # Installing a user override into op.py_kernels[CompositeImplicitAutograd]
        # (as torch.export._override_composite_implicit_decomp / aot_export do)
        # must NOT classify the user callable as proxy-only.
        cia_key = DispatchKey.CompositeImplicitAutograd
        target_op = aten.linear.default
        had_orig = cia_key in target_op.py_kernels
        orig_kernel = target_op.py_kernels.get(cia_key)

        def restore_cia():
            if had_orig:
                target_op.py_kernels[cia_key] = orig_kernel
            else:
                target_op.py_kernels.pop(cia_key, None)
            target_op._dispatch_cache.clear()

        self.addCleanup(restore_cia)

        def user_linear_cia(x, weight, bias=None):
            return x

        target_op.py_kernels[cia_key] = user_linear_cia
        target_op._dispatch_cache.clear()
        self.assertFalse(_is_proxy_only_decomp(user_linear_cia))
        self.assertFalse(_is_proxy_only_decomp(_get_decomp_for_cia(target_op)))

        # Custom non-ATen op: a dispatcher-level CompositeImplicitAutograd impl
        # (`Library.impl(..., "CompositeImplicitAutograd")`) resolves to the
        # `_special_op_to_decompose_cia` delegation shim (proxy-only), whereas
        # a user Python `py_impl(CompositeImplicitAutograd)` override remains
        # unmarked.
        with torch.library._scoped_library("test_proxy_only_cia", "DEF") as lib:
            lib.define("custom_cia(Tensor x) -> Tensor")
            lib.impl("custom_cia", lambda x: x + 1, "CompositeImplicitAutograd")
            custom_op = torch.ops.test_proxy_only_cia.custom_cia.default
            cpp_shim = _get_decomp_for_cia(custom_op)
            self.assertTrue(_is_proxy_only_decomp(cpp_shim))

            def user_custom_cia(x):
                return x + 1

            custom_op.py_impl(cia_key)(user_custom_cia)
            self.assertFalse(_is_proxy_only_decomp(user_custom_cia))
            self.assertFalse(_is_proxy_only_decomp(_get_decomp_for_cia(custom_op)))

    def test_flex_gemm_structural_propagation(self):
        from torch._decomp import _is_proxy_only_decomp, _PROXY_ONLY_DECOMPS
        from torch._export.utils import _get_decomp_for_cia
        from torch._higher_order_ops.flex_gemm import (
            flex_gemm_body_decomposition_table,
            flex_gemm_fast_math_gelu,
        )
        from torch._inductor.decomposition import decompositions as inductor_decomps

        quack_opts = {"backend": "QUACK", "fast_math": True}
        before_size = len(_PROXY_ONLY_DECOMPS)

        flex_builtin_table = flex_gemm_body_decomposition_table(
            quack_opts, inductor_decomps
        )
        self.assertTrue(_is_proxy_only_decomp(flex_builtin_table[aten.gelu.default]))
        # Structural propagation must not register ephemeral partials.
        self.assertEqual(len(_PROXY_ONLY_DECOMPS), before_size)

        def custom_gelu(x, approximate="none"):
            return x

        flex_custom_table = flex_gemm_body_decomposition_table(
            quack_opts, {aten.gelu.default: custom_gelu}
        )
        self.assertFalse(_is_proxy_only_decomp(flex_custom_table[aten.gelu.default]))

        # Nested structural propagation through a C++ CIA shim fallback.
        nested = partial(
            flex_gemm_fast_math_gelu,
            fallback=_get_decomp_for_cia(aten.linear.default),
        )
        self.assertTrue(_is_proxy_only_decomp(nested))
        self.assertEqual(len(_PROXY_ONLY_DECOMPS), before_size)

    def test_native_dispatch_key_router_structural(self):
        from torch._decomp import _is_proxy_only_decomp, _PROXY_ONLY_DECOMPS
        from torch._native.registry import _DispatchKeyRouter

        before_size = len(_PROXY_ONLY_DECOMPS)
        router = _DispatchKeyRouter({"CPU": lambda x: x})
        self.assertTrue(_is_proxy_only_decomp(router))
        self.assertEqual(len(_PROXY_ONLY_DECOMPS), before_size)

    def test_user_registrations_wrappers_and_failed_registration(self):
        from torch._decomp import (
            _add_op_to_registry,
            _is_proxy_only_decomp,
            _register_proxy_only_decomposition,
            register_decomposition,
            remove_decompositions,
        )

        # User @register_decomposition into a custom table must NOT be proxy-only.
        custom_registry = {}

        @register_decomposition(aten.neg.default, registry=custom_registry)
        def user_neg(x):
            return -x

        self.assertFalse(_is_proxy_only_decomp(custom_registry[aten.neg.default]))

        # User @register_decomposition into global decomposition_table must NOT
        # be proxy-only (using a scoped library so no custom op leaks).
        with torch.library._scoped_library("test_proxy_only_reg", "DEF") as lib:
            lib.define("global_op(Tensor x) -> Tensor")
            global_op = torch.ops.test_proxy_only_reg.global_op.default
            try:

                @register_decomposition(global_op)
                def global_op_decomp(x):
                    return -x

                self.assertFalse(
                    _is_proxy_only_decomp(get_decompositions([global_op])[global_op])
                )
            finally:
                remove_decompositions(decomposition_table, [global_op])

        # Replacing a built-in global decomposition with a public
        # @register_decomposition entry must keep the user function unmarked.
        orig_gelu = decomposition_table[aten.gelu.default]

        def restore_gelu():
            remove_decompositions(decomposition_table, [aten.gelu.default])
            _add_op_to_registry(decomposition_table, aten.gelu.default, orig_gelu)

        self.addCleanup(restore_gelu)
        remove_decompositions(decomposition_table, [aten.gelu.default])

        @register_decomposition(aten.gelu.default)
        def user_gelu(x, approximate="none"):
            return x

        self.assertFalse(
            _is_proxy_only_decomp(
                get_decompositions([aten.gelu.default])[aten.gelu.default]
            )
        )

        # User functools.wraps and functools.partial wrappers around a built-in
        # decomposition must NOT inherit proxy-only status.
        orig_silu = decomposition_table[aten.silu.default]

        @functools.wraps(orig_silu)
        def wrapped_silu(x):
            return orig_silu(x)

        partial_silu = partial(orig_silu)
        self.assertFalse(_is_proxy_only_decomp(wrapped_silu))
        self.assertFalse(_is_proxy_only_decomp(partial_silu))

        # Raw operators referenced via `@wraps` by built-in refs/meta wrappers
        # must NOT be marked as proxy-only.
        self.assertFalse(_is_proxy_only_decomp(aten.view))
        self.assertFalse(_is_proxy_only_decomp(aten.lerp))

        # A failed duplicate registration must NOT leave the rejected callable
        # marked as proxy-only.
        def duplicate_silu(x):
            return x

        dup_registry = {aten.silu.default: orig_silu}
        with self.assertRaisesRegex(RuntimeError, "duplicate registrations"):
            _register_proxy_only_decomposition(
                aten.silu.default, registry=dup_registry
            )(duplicate_silu)
        self.assertFalse(_is_proxy_only_decomp(duplicate_silu))


if __name__ == "__main__":
    run_tests()
