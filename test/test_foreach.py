# Owner(s): ["module: mta"]
# ruff: noqa: F841
import itertools
import os
import random
import re
import unittest
import unittest.mock
import weakref
from contextlib import nullcontext
from numbers import Number

import torch
from torch.testing import make_tensor
from torch.testing._comparison import default_tolerances
from torch.testing._internal.common_cuda import (
    _get_torch_cuda_version,
    PLATFORM_SUPPORTS_GROUPED_GEMM,
)
from torch.testing._internal.common_device_type import (
    deviceCountAtLeast,
    dtypes,
    dtypesIfCPU,
    instantiate_device_type_tests,
    largeTensorTest,
    onlyAccelerator,
    OpDTypes,
    ops,
    skipXPU,
)
from torch.testing._internal.common_dtype import (
    all_types_and_complex_and,
    floating_types,
    floating_types_and,
    integral_types_and,
)
from torch.testing._internal.common_methods_invocations import (
    foreach_binary_op_db,
    foreach_op_db,
    foreach_other_op_db,
    foreach_pointwise_op_db,
    foreach_reduce_op_db,
    foreach_unary_op_db,
)
from torch.testing._internal.common_utils import (
    decorateIf,
    gradcheck,
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    serialTest,
    skipIfNoNvmath,
    skipIfTorchDynamo,
    TEST_WITH_ROCM,
    TestCase,
)
from torch.testing._internal.triton_utils import requires_gpu_and_triton


_BOOL_SUB_ERR_MSG = "Subtraction, the `-` operator"


class RegularFuncWrapper:
    def __init__(self, func):
        self.func = func

    def __call__(self, inputs, value=None, **kwargs):
        has_per_input_values = isinstance(value, (list, tuple)) or (
            torch.is_tensor(value) and value.ndim > 0
        )
        if has_per_input_values:
            if len(inputs) != 3:
                raise AssertionError(f"expected len(inputs) == 3, got {len(inputs)}")
            # The regular operation accepts one keyword-only value per call.
            return [
                self.func(*i, value=value[idx], **kwargs)
                for idx, i in enumerate(zip(*inputs))
            ]
        if value is not None:
            kwargs["value"] = value
        if len(inputs) == 2 and isinstance(inputs[1], (Number, torch.Tensor)):
            # binary op with tensorlist and scalar.
            inputs[1] = [inputs[1] for _ in range(len(inputs[0]))]
        return [self.func(*i, **kwargs) for i in zip(*inputs)]


class ForeachFuncWrapper:
    def __init__(self, func):
        self.func = func
        # Some foreach functions don't have in-place implementations.
        self.is_inplace = False if func is None else func.__name__.endswith("_")

    def __call__(self, inputs, device, expect_fastpath, **kwargs):
        actual = None
        zero_size = kwargs.pop("zero_size", False)

        # Skip profiler check for CUDA 12.6, 12.8 as the upgrade makes profiler results flaky
        # https://github.com/pytorch/pytorch/issues/148681. TODO: ADD IT BACK!!!
        skip_profiler_check = _get_torch_cuda_version() in [(12, 6), (12, 8)]
        # Only CUDA/ROCm expose a reliable fastpath profiler key
        # (multi_tensor_apply_kernel, or the _foreach_mta_launch marker on
        # ROCm), so the check below is CUDA-only; other accelerators skip it.
        if (
            "cuda" in device
            and not skip_profiler_check
            and torch.autograd.kineto_available()
            and torch.profiler.ProfilerActivity.CUDA
            in torch.profiler.supported_activities()
        ):
            with torch.profiler.profile() as p:
                actual = self.func(*inputs, **kwargs)
                # synchronize within the profiler context to make sure events happen before exiting
                torch.cuda.synchronize()
            keys = tuple([e.key for e in p.key_averages()])
            mta_kernel_called = any("multi_tensor_apply_kernel" in k for k in keys)
            # Explicitly track MTA launch on ROCm via RECORD_FUNCTION in
            # MultiTensorApply.cuh to avoid dependence on ROCm kernel
            # symbolization.
            mta_launch_marker_called = TEST_WITH_ROCM and any(
                "_foreach_mta_launch" in k for k in keys
            )
            mta_called = mta_kernel_called or mta_launch_marker_called

            if mta_called != (expect_fastpath and (not zero_size)):
                raise AssertionError(
                    f"{mta_called=}, {mta_kernel_called=}, {mta_launch_marker_called=}, {expect_fastpath=}, {zero_size=}, {self.func.__name__=}, {keys=}"
                )
        else:
            actual = self.func(*inputs, **kwargs)
        if self.is_inplace:
            if id(inputs[0]) != id(actual):
                raise AssertionError("expected inputs[0] is actual")
        return actual


class InplaceForeachVersionBumpCheck:
    def __init__(
        self,
        testcase: TestCase,
        tensorlist: "List[torch.Tensor]",  # noqa: F821
    ) -> None:
        self._testcase = testcase
        self._tensorlist = tensorlist
        self._orig_version_counts = [t._version for t in tensorlist]

    def __enter__(self):
        pass

    def __exit__(self, exc_type, exc_value, traceback):
        # note(crcrpar): some methods e.g. `_binary_test` could call the given inplace function multiple times
        self._testcase.assertGreaterEqual(
            [t._version for t in self._tensorlist], self._orig_version_counts
        )


def get_transform_func(num_tensors, dtype, device, is_fastpath):
    def transform(t):
        if not torch.is_tensor(t):
            return t
        if torch.is_tensor(t) and t.ndim == 0:
            return t
        return make_tensor(
            (num_tensors, num_tensors),
            dtype=dtype,
            device=device,
            requires_grad=True,
            noncontiguous=not is_fastpath,
        )

    return transform


# note(crcrpar): `zero_size` is `False` unless (dtype, device) == (torch.float32, "cuda")
# as the pair would go through `multi_tensor_apply_kernel` if inputs are not zero size.
@unittest.mock.patch.dict(os.environ, {"KINETO_LOG_LEVEL": "5"})
class TestForeachDevice(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    def _get_funcs(self, op):
        return (
            ForeachFuncWrapper(op.method_variant),
            RegularFuncWrapper(op.ref),
            ForeachFuncWrapper(op.inplace_variant),
            RegularFuncWrapper(op.ref_inplace),
        )

    # note(crcrpar): Make sure 0-size tensors are appropriately ignored by `multi_tensor_apply`
    # which is originally reported in https://github.com/pytorch/pytorch/issues/94865.
    # rel:
    #   - https://github.com/pytorch/pytorch/pull/94655
    #   - https://github.com/pytorch/pytorch/issues/100701
    #   - https://github.com/pytorch/pytorch/pull/100811
    @onlyAccelerator
    @ops(
        foreach_op_db,
        dtypes=(torch.float32,),
    )
    def test_all_zero_size_tensors_do_not_launch_kernel(self, device, dtype, op):
        wrapped_op, _, inplace_op, _ = self._get_funcs(op)

        for sample in op.sample_zero_size_inputs(device, dtype):
            if op.method_variant is not None:
                wrapped_op(
                    (sample.input, *sample.args),
                    **sample.kwargs,
                    device=device,
                    expect_fastpath=True,
                    zero_size=True,
                )

            if op.inplace_variant is not None:
                with InplaceForeachVersionBumpCheck(self, sample.input):
                    inplace_op(
                        (sample.input, *sample.args),
                        **sample.kwargs,
                        device=device,
                        expect_fastpath=True,
                        zero_size=True,
                    )

    @ops(foreach_op_db)
    @parametrize(
        "noncontiguous,inplace",
        [(False, False), (False, True), (True, False), (True, True)],
        name_fn=lambda x, y: "{}_{}".format(
            "fastpath" if not x else "slowpath", "inplace" if y else "outplace"
        ),
    )
    def test_parity(self, device, dtype, op, noncontiguous, inplace):
        if inplace:
            _, _, func, ref = self._get_funcs(op)
        else:
            func, ref, _, _ = self._get_funcs(op)
        for sample in op.sample_inputs(
            device, dtype, noncontiguous=noncontiguous, allow_higher_dtype_scalars=True
        ):
            ref_kwargs = sample.kwargs
            # div promotes ints to floats, so we cannot go on the fastpath there
            div_slowpath = (
                dtype in integral_types_and(torch.bool) and op.name == "_foreach_div"
            )
            expect_fastpath = not (
                noncontiguous or sample.disable_fastpath or div_slowpath
            )
            # test both tuple and list (contiguous and inplace) inputs
            foreach_input = (
                tuple(sample.input) if inplace and noncontiguous else sample.input
            )
            ref_input, ctxmgr = sample.input, nullcontext()
            if inplace:
                with torch.no_grad():
                    ref_input = [t.detach().clone() for t in sample.input]
                ctxmgr = InplaceForeachVersionBumpCheck(self, sample.input)
            try:
                with ctxmgr:
                    actual = func(
                        [foreach_input, *sample.args],
                        **sample.kwargs,
                        device=device,
                        expect_fastpath=expect_fastpath,
                    )
            except Exception as e:
                with self.assertRaises(type(e)):
                    ref([ref_input, *sample.ref_args], **ref_kwargs)
            else:
                if inplace:
                    self.assertIs(actual, foreach_input)
                expected = ref([ref_input, *sample.ref_args], **ref_kwargs)
                self.assertEqual(expected, actual)

    def _binary_test(
        self,
        dtype,
        op,
        ref,
        inputs,
        is_fastpath,
        is_inplace,
        device,
        *,
        alpha,
        scalar_self_arg: bool,
    ):
        ref_inputs = (
            [[t.detach().clone() for t in inputs[0]], inputs[1]]
            if is_inplace
            else inputs
        )
        try:
            with (
                InplaceForeachVersionBumpCheck(self, inputs[0])
                if op.is_inplace
                else nullcontext()
            ):
                actual = op(inputs, device, is_fastpath)
        except RuntimeError as e:
            with self.assertRaisesRegex(type(e), re.escape(str(e).splitlines()[0])):
                if not scalar_self_arg:
                    ref(ref_inputs)
                else:
                    [ref.func(ref_inputs[0], t) for t in ref_inputs[1]]
        else:
            expected = (
                ref(ref_inputs)
                if not scalar_self_arg
                else [ref.func(ref_inputs[0], t) for t in ref_inputs[1]]
            )
            self.assertEqual(actual, expected)
        if alpha is not None and not scalar_self_arg:
            kwargs = {"alpha": alpha}
            ref_inputs = inputs
            try:
                op_kwargs = {}
                op_kwargs.update(kwargs)
                with (
                    InplaceForeachVersionBumpCheck(self, inputs[0])
                    if op.is_inplace
                    else nullcontext()
                ):
                    actual = op(inputs, device, is_fastpath, **op_kwargs)
            except RuntimeError as e:
                with self.assertRaisesRegex(type(e), re.escape(str(e).splitlines()[0])):
                    ref(ref_inputs, **kwargs)
            else:
                expected = ref(ref_inputs, **kwargs)
                if dtype in (torch.float16, torch.bfloat16) and TEST_WITH_ROCM:
                    self.assertEqual(
                        expected, actual, atol=1.0e-3, rtol=default_tolerances(dtype)[0]
                    )
                else:
                    self.assertEqual(expected, actual)

    @ops(filter(lambda op: op.supports_scalar_self_arg, foreach_binary_op_db))
    @parametrize("is_fastpath", (True, False))
    def test_binary_op_with_scalar_self_support(self, device, dtype, op, is_fastpath):
        def clone(arg):
            if isinstance(arg, (list, tuple)):
                return [clone(a) for a in arg]
            if torch.is_tensor(arg):
                return arg.detach().clone().requires_grad_()
            else:
                return arg

        scalar_self_arg_test_complete = False
        for sample in op.sample_inputs(
            device,
            dtype,
            noncontiguous=not is_fastpath,
            allow_higher_dtype_scalars=True,
        ):
            (rhs_arg,) = sample.args
            kwargs = {} or sample.kwargs
            alpha = kwargs.pop("alpha", None)
            wrapped_op, ref, inplace_op, inplace_ref = self._get_funcs(op)
            if isinstance(rhs_arg, Number) and not scalar_self_arg_test_complete:
                scalar_self_arg_test_complete = True
                self._binary_test(
                    dtype,
                    wrapped_op,
                    ref,
                    [rhs_arg, sample.input],
                    is_fastpath,
                    False,
                    device,
                    alpha=alpha,
                    scalar_self_arg=True,
                )
                if op.supports_autograd and dtype == torch.float32:
                    transformed_sample = sample.transform(
                        get_transform_func(
                            len(sample.input), dtype, device, is_fastpath
                        )
                    )
                    tensors = transformed_sample.input
                    (rhs_arg,) = transformed_sample.args
                    ref_tensors, ref_rhs_arg = clone(tensors), clone(rhs_arg)
                    sum(
                        wrapped_op(
                            [rhs_arg, tensors], device="cpu", expect_fastpath=False
                        )
                    ).mean().backward()
                    sum(ref.func(ref_rhs_arg, t) for t in ref_tensors).mean().backward()
                    self.assertEqual(
                        [t.grad for t in tensors], [t.grad for t in ref_tensors]
                    )

    @ops(foreach_pointwise_op_db)
    @parametrize("is_fastpath", (True, False))
    def test_pointwise_op_with_tensor_of_scalarlist_overload(
        self, device, dtype, op, is_fastpath
    ):
        for sample in op.sample_inputs(
            device,
            dtype,
            noncontiguous=not is_fastpath,
            allow_higher_dtype_scalars=True,
        ):
            if not isinstance(sample.args, tuple):
                raise AssertionError(
                    f"expected sample.args to be tuple, got {type(sample.args)}"
                )
            if len(sample.args) != 2:
                raise AssertionError(
                    f"expected len(sample.args) == 2, got {len(sample.args)}"
                )
            inputs = [sample.input, *sample.args]
            kwargs = sample.kwargs.copy()
            disable_fastpath = sample.disable_fastpath and is_fastpath
            wrapped_op, ref, inplace_op, inplace_ref = self._get_funcs(op)
            value = kwargs.get("value")
            scalars = value if isinstance(value, (list, tuple)) else None
            if scalars is not None:
                kwargs.pop("value")

            if is_fastpath and scalars:
                sample = sample.transform(
                    lambda t: t.detach().clone() if torch.is_tensor(t) else t
                )
                inputs = [sample.input, *sample.args]
                tensor_values = torch.tensor(scalars)
                # 1D Tensor of scalars
                for is_inplace, op_, ref_ in (
                    (False, wrapped_op, ref),
                    (True, inplace_op, inplace_ref),
                ):
                    self._pointwise_test(
                        op_,
                        ref_,
                        inputs,
                        is_fastpath and not disable_fastpath,
                        is_inplace,
                        device=device,
                        scalars=tensor_values,
                        **kwargs,
                    )
                    self._pointwise_test(
                        op_,
                        ref_,
                        inputs,
                        is_fastpath and not disable_fastpath,
                        is_inplace,
                        device=device,
                        scalars=tensor_values[0],
                        custom_values_err="Expected packed scalar Tensor to be of dimension 1. Got 0 instead.",
                        **kwargs,
                    )
                    if device.split(":")[0] not in ("cpu", "meta"):
                        self._pointwise_test(
                            op_,
                            ref_,
                            inputs,
                            is_fastpath and not disable_fastpath,
                            is_inplace,
                            device=device,
                            scalars=tensor_values.to(device),
                            custom_values_err=f"Expected scalars to be on CPU, got {device} instead.",
                            **kwargs,
                        )
                    self._pointwise_test(
                        op_,
                        ref_,
                        inputs,
                        is_fastpath and not disable_fastpath,
                        is_inplace,
                        device=device,
                        scalars=tensor_values[:2],
                        custom_values_err=f"Expected length of scalars to match input of length {len(scalars)} but got 2 instead.",
                        **kwargs,
                    )
                    self._pointwise_test(
                        op_,
                        ref_,
                        inputs,
                        is_fastpath and not disable_fastpath,
                        is_inplace,
                        device=device,
                        scalars=torch.tensor([[0, 1], [2, 3]])[:, 1],
                        custom_values_err="Expected scalars to be contiguous.",
                        **kwargs,
                    )

            # Tests of implicit broadcasting
            N = len(sample.input)
            inputs = [
                [
                    make_tensor(
                        (N, N),
                        device=device,
                        dtype=dtype,
                        noncontiguous=not is_fastpath,
                    )
                    for _ in range(N)
                ],
                [
                    make_tensor(
                        (N - i, 1),
                        device=device,
                        dtype=dtype,
                        noncontiguous=not is_fastpath,
                    )
                    for i in range(N)
                ],
                [
                    make_tensor(
                        (1, N - i),
                        device=device,
                        dtype=dtype,
                        noncontiguous=not is_fastpath,
                    )
                    for i in range(N)
                ],
            ]
            self._pointwise_test(
                wrapped_op,
                ref,
                inputs,
                is_fastpath and disable_fastpath,
                is_inplace=False,
                device=device,
                scalars=scalars,
                **kwargs,
            )
            self._pointwise_test(
                inplace_op,
                inplace_ref,
                inputs,
                is_fastpath and disable_fastpath,
                is_inplace=True,
                device=device,
                scalars=scalars,
                **kwargs,
            )

    def _pointwise_test(
        self,
        op,
        ref,
        inputs,
        is_fastpath,
        is_inplace,
        device,
        *,
        scalars=None,
        custom_values_err=None,
        **kwargs,
    ):
        ref_inputs = (
            [[t.detach().clone() for t in inputs[0]], inputs[1], inputs[2]]
            if is_inplace
            else inputs
        )
        try:
            with (
                InplaceForeachVersionBumpCheck(self, inputs[0])
                if is_inplace
                else nullcontext()
            ):
                actual = op(inputs, device, is_fastpath, **kwargs)
        except RuntimeError as e:
            with self.assertRaisesRegex(type(e), re.escape(str(e).splitlines()[0])):
                ref(ref_inputs, **kwargs)
        else:
            expected = ref(ref_inputs, **kwargs)
            self.assertEqual(expected, actual)
        if scalars is not None:
            kwargs = kwargs.copy()
            kwargs["value"] = scalars
            try:
                actual = op(inputs, device, is_fastpath, **kwargs)
            except RuntimeError as e:
                # Match with error messages from regular non-foreach reference if no
                # custom error message was provided.
                if custom_values_err is None:
                    with self.assertRaisesRegex(
                        type(e), re.escape(str(e).splitlines()[0])
                    ):
                        ref(ref_inputs, **kwargs)
                else:
                    self.assertRegex(str(e), re.escape(custom_values_err))

            else:
                expected = ref(ref_inputs, **kwargs)
                self.assertEqual(expected, actual)

    @dtypes(*all_types_and_complex_and(torch.half, torch.bfloat16))
    def test_add_scalar_with_empty_list_and_empty_tensor(self, device, dtype):
        # TODO: enable empty list case
        for tensors in [
            [torch.randn([0], device=device, dtype=dtype)],
            [torch.empty_strided((0, 1), (0, 0), dtype=dtype, device=device)],
        ]:
            res = torch.foreach.add(tensors, 1)
            self.assertEqual(res, tensors)

            torch.foreach.add_(tensors, 1)
            self.assertEqual(res, tensors)

            # Regression test for https://github.com/pytorch/pytorch/issues/113156
            torch.foreach.mul_(tensors, 1)

    @onlyAccelerator
    @dtypes(torch.float32)
    def test_foreach_check_stride_ignore_dims_of_one(self, device, dtype):
        # default tensor stride is (9, 9, 3, 1).
        tensor = torch.ones((2, 1, 3, 3), device=device, dtype=dtype)
        strided_tensor = torch.ones(
            (2, 1, 3, 3), device=device, dtype=dtype
        ).as_strided((2, 1, 3, 3), (9, 1, 3, 1))
        left_inputs = [tensor, strided_tensor]
        right_inputs = [strided_tensor, tensor]
        compare_result = tensor + strided_tensor
        foreach_add_check_ = ForeachFuncWrapper(torch.foreach.add)
        out = foreach_add_check_(
            (left_inputs, right_inputs),
            device=device,
            expect_fastpath=True,
        )
        for res in out:
            self.assertEqual(res, compare_result)

    @ops(
        filter(lambda op: op.supports_out, foreach_binary_op_db),
        dtypes=OpDTypes.supported,
    )
    def test_binary_op_scalar_with_overlapping_tensors(self, device, dtype, op):
        foreach_op, ref = op.method_variant, op.ref
        tensors = [torch.ones(1, 1, device=device, dtype=dtype).expand(2, 1, 3)]

        if ref == torch.sub and dtype == torch.bool:
            with self.assertRaisesRegex(RuntimeError, re.escape(_BOOL_SUB_ERR_MSG)):
                [ref(t, 1) for t in tensors]
            with self.assertRaisesRegex(RuntimeError, re.escape(_BOOL_SUB_ERR_MSG)):
                foreach_op(tensors, 1)
            return

        expected = [ref(t, 1) for t in tensors]
        res = foreach_op(tensors, 1)
        self.assertEqual(res, expected)

    @ops(
        filter(lambda op: op.supports_out, foreach_binary_op_db),
        allowed_dtypes=[torch.float],
    )
    def test_binary_op_scalar_with_different_tensor_dtypes(self, device, dtype, op):
        foreach_op = op.method_variant
        tensors = [
            torch.tensor([1.1], dtype=torch.float, device=device),
            torch.tensor([1], dtype=torch.long, device=device),
        ]
        runtime_error = None
        try:
            foreach_op(tensors, 1)
        except RuntimeError as e:
            runtime_error = e
        self.assertIsNone(runtime_error)

    @skipIfTorchDynamo("Different error msgs, TODO")
    @ops(
        filter(lambda op: op.supports_out, foreach_binary_op_db),
        dtypes=OpDTypes.supported,
    )
    def test_binary_op_list_error_cases(self, device, dtype, op):
        foreach_op, foreach_op_, ref, ref_ = (
            op.method_variant,
            op.inplace_variant,
            op.ref,
            op.ref_inplace,
        )
        tensors1 = []
        tensors2 = []
        ops_to_test = [foreach_op, foreach_op_]

        # Empty lists
        for fop in ops_to_test:
            with self.assertRaisesRegex(
                RuntimeError, "Tensor list must have at least one tensor."
            ):
                fop(tensors1, tensors2)

        # One empty list
        tensors1.append(torch.tensor([1], device=device, dtype=dtype))
        for fop in ops_to_test:
            with self.assertRaisesRegex(
                RuntimeError,
                "Tensor list must have same number of elements as scalar list.",
            ):
                fop(tensors1, tensors2)

        # Lists have different amount of tensors
        tensors2.append(torch.tensor([1], device=device))
        tensors2.append(torch.tensor([1], device=device))
        for fop in ops_to_test:
            with self.assertRaisesRegex(
                RuntimeError,
                "Tensor lists must have the same number of tensors, got 1 and 2",
            ):
                fop(tensors1, tensors2)
            with self.assertRaisesRegex(
                RuntimeError,
                "Tensor lists must have the same number of tensors, got 2 and 1",
            ):
                fop(tensors2, tensors1)

        # Corresponding tensors with different sizes that aren't compatible with broadcast
        # If sizes are different then foreach chooses slow path, thus error messages are expected
        # to be the same as torch regular function.
        tensors1 = [torch.zeros(10, 10, device=device, dtype=dtype) for _ in range(10)]
        tensors2 = [torch.ones(11, 11, device=device, dtype=dtype) for _ in range(10)]

        if dtype == torch.bool and foreach_op == torch.foreach.sub:
            for fop in ops_to_test:
                with self.assertRaisesRegex(RuntimeError, re.escape(_BOOL_SUB_ERR_MSG)):
                    fop(tensors1, tensors2)
            return
        with self.assertRaisesRegex(
            RuntimeError,
            r"The size of tensor a \(10\) must match the size of tensor b \(11\) at non-singleton dimension 1",
        ):
            foreach_op(tensors1, tensors2)
        with self.assertRaisesRegex(
            RuntimeError,
            r"The size of tensor a \(10\) must match the size of tensor b \(11\) at non-singleton dimension 1",
        ):
            foreach_op_(tensors1, tensors2)

        # different devices
        if device.split(":")[0] != "cpu" and torch.accelerator.device_count() > 1:
            device_type = device.split(":")[0]
            tensor1 = torch.zeros(10, 10, device=f"{device_type}:0", dtype=dtype)
            tensor2 = torch.ones(10, 10, device=f"{device_type}:1", dtype=dtype)
            with self.assertRaisesRegex(
                RuntimeError, "Expected all tensors to be on the same device"
            ):
                foreach_op([tensor1], [tensor2])
            if (
                dtype in integral_types_and(torch.bool)
                and foreach_op == torch.foreach.div
            ):
                with self.assertRaisesRegex(RuntimeError, "result type"):
                    foreach_op_([tensor1], [tensor2])
            else:
                with self.assertRaisesRegex(
                    RuntimeError, "Expected all tensors to be on the same device"
                ):
                    foreach_op_([tensor1], [tensor2])

    @onlyAccelerator
    @ops(
        filter(lambda op: op.supports_out, foreach_binary_op_db),
        dtypes=OpDTypes.supported,
    )
    def test_binary_op_list_slow_path(self, device, dtype, op):
        foreach_op, native_op, foreach_op_, native_op_ = self._get_funcs(op)
        # 0-strides
        tensor1 = make_tensor((10, 10), dtype=dtype, device=device)
        tensor2 = make_tensor((1,), device=device, dtype=dtype).expand_as(tensor1)
        inputs = ([tensor1], [tensor2])
        self._binary_test(
            dtype,
            foreach_op,
            native_op,
            inputs,
            is_fastpath=False,
            is_inplace=False,
            device=device,
            alpha=None,
            scalar_self_arg=False,
        )
        self._binary_test(
            dtype,
            foreach_op_,
            native_op_,
            inputs,
            is_fastpath=False,
            is_inplace=True,
            device=device,
            alpha=None,
            scalar_self_arg=False,
        )

        # different strides
        tensor1 = torch.zeros(10, 10, device=device, dtype=dtype)
        tensor2 = torch.ones(10, 10, device=device, dtype=dtype)
        inputs = ([tensor1], [tensor2.t()])
        self._binary_test(
            dtype,
            foreach_op,
            native_op,
            inputs,
            is_fastpath=False,
            is_inplace=False,
            device=device,
            alpha=None,
            scalar_self_arg=False,
        )
        self._binary_test(
            dtype,
            foreach_op_,
            native_op_,
            inputs,
            is_fastpath=False,
            is_inplace=True,
            device=device,
            alpha=None,
            scalar_self_arg=False,
        )

        # non contiguous
        tensor1 = make_tensor(
            (5, 2, 1, 3), device=device, dtype=dtype, noncontiguous=True
        )
        tensor2 = make_tensor(
            (5, 2, 1, 3), device=device, dtype=dtype, noncontiguous=True
        )
        self.assertFalse(tensor1.is_contiguous())
        self.assertFalse(tensor2.is_contiguous())
        inputs = ([tensor1], [tensor2])
        self._binary_test(
            dtype,
            foreach_op,
            native_op,
            inputs,
            is_fastpath=False,
            is_inplace=False,
            device=device,
            alpha=None,
            scalar_self_arg=False,
        )
        self._binary_test(
            dtype,
            foreach_op_,
            native_op_,
            inputs,
            is_fastpath=False,
            is_inplace=True,
            device=device,
            alpha=None,
            scalar_self_arg=False,
        )

        # sliced tensor
        tensor1 = make_tensor((5, 2, 1, 3), device=device, dtype=dtype)
        tensor2 = make_tensor((5, 2, 1, 3 * 7), device=device, dtype=dtype)[
            :, :, :, ::7
        ]
        inputs = ([tensor1], [tensor2])
        self._binary_test(
            dtype,
            foreach_op,
            native_op,
            inputs,
            is_fastpath=False,
            is_inplace=False,
            device=device,
            alpha=None,
            scalar_self_arg=False,
        )
        self._binary_test(
            dtype,
            foreach_op_,
            native_op_,
            inputs,
            is_fastpath=False,
            is_inplace=True,
            device=device,
            alpha=None,
            scalar_self_arg=False,
        )

    @ops(
        filter(lambda op: op.supports_out, foreach_binary_op_db),
        dtypes=floating_types_and(torch.half, torch.bfloat16),
    )
    def test_binary_op_float_inf_nan(self, device, dtype, op):
        inputs = (
            [
                torch.tensor([float("inf")], device=device, dtype=dtype),
                torch.tensor([-float("inf")], device=device, dtype=dtype),
                torch.tensor([float("nan")], device=device, dtype=dtype),
                torch.tensor([float("nan")], device=device, dtype=dtype),
            ],
            [
                torch.tensor([-float("inf")], device=device, dtype=dtype),
                torch.tensor([float("inf")], device=device, dtype=dtype),
                torch.tensor([float("inf")], device=device, dtype=dtype),
                torch.tensor([float("nan")], device=device, dtype=dtype),
            ],
        )
        op, ref, inplace_op, inplace_ref = self._get_funcs(op)
        self._binary_test(
            dtype,
            op,
            ref,
            inputs,
            True,
            False,
            device,
            alpha=None,
            scalar_self_arg=False,
        )
        self._binary_test(
            dtype,
            inplace_op,
            inplace_ref,
            inputs,
            True,
            True,
            device,
            alpha=None,
            scalar_self_arg=False,
        )

    @dtypes(*floating_types_and(torch.half, torch.bfloat16))
    def test_foreach_clamp_signed_zero(self, device, dtype):
        base = torch.tensor([-0.0, 0.0, -1.0, 1.0], device=device, dtype=dtype)
        for bounds in ((0.0, 0.5), (0.0, None), (None, 0.0)):
            expected = base.clamp(*bounds)
            (actual,) = torch.foreach.clamp([base], min=bounds[0], max=bounds[1])
            self.assertEqual(actual.signbit(), expected.signbit())
            mut = [base.clone()]
            torch.foreach.clamp_(mut, min=bounds[0], max=bounds[1])
            self.assertEqual(mut[0].signbit(), expected.signbit())

    # note: Below three tests (postfixed with `_tensors_on_different_devices`)
    # checks whether foreach works with lists of tensors on different devices
    # but tensors of the same index are on the same device, e.g., ['cuda', 'cpu'].
    @onlyAccelerator
    @ops(foreach_unary_op_db)
    def test_unary_op_tensors_on_different_devices(self, device, dtype, op):
        method, ref, inplace_method, ref_inplace = self._get_funcs(op)
        # tensors: ['accelerator', 'cpu']
        tensors = next(
            iter(
                op.sample_inputs(
                    device,
                    dtype,
                    num_input_tensors=[2],
                    allow_higher_dtype_scalars=True,
                )
            )
        ).input
        tensors[1] = tensors[1].to("cpu")

        try:
            actual = method((tensors,), "cpu", False, zero_size=False)
        except RuntimeError as e:
            with self.assertRaisesRegex(type(e), str(e).splitlines()[0]):
                ref((tensors,))
        else:
            expected = ref((tensors,))
            self.assertEqual(expected, actual)

        # Some foreach functions (e.g. _foreach_clone) don't have an inplace variant, so
        # we explicitly test for that here.
        if not inplace_method.is_inplace:
            self.assertIsNone(ref_inplace.func)
        else:
            try:
                inplace_method((tensors,), "cpu", False, zero_size=False)
            except RuntimeError as e:
                with self.assertRaisesRegex(type(e), str(e).splitlines()[0]):
                    ref_inplace((tensors,))
            else:
                self.assertEqual(expected, tensors)

    @onlyAccelerator
    @ops(filter(lambda op: op.supports_out, foreach_binary_op_db))
    def test_binary_op_tensors_on_different_devices(self, device, dtype, op):
        _acc_tensors = next(
            iter(
                op.sample_inputs(
                    device,
                    dtype,
                    num_input_tensors=[2],
                    same_size=True,
                    allow_higher_dtype_scalars=True,
                )
            )
        ).input
        _cpu_tensors = next(
            iter(
                op.sample_inputs(
                    "cpu",
                    dtype,
                    num_input_tensors=[2],
                    same_size=True,
                    allow_higher_dtype_scalars=True,
                )
            )
        ).input
        tensors1, tensors2 = list(zip(_acc_tensors, _cpu_tensors))

        foreach_op, foreach_op_ = op.method_variant, op.inplace_variant
        native_op, native_op_ = op.ref, op.ref_inplace
        try:
            actual = foreach_op(tensors1, tensors2)
        except RuntimeError as e:
            with self.assertRaisesRegex(type(e), re.escape(str(e).splitlines()[0])):
                [native_op(t1, t2) for t1, t2 in zip(tensors1, tensors2)]
        else:
            expected = [native_op(t1, t2) for t1, t2 in zip(tensors1, tensors2)]
            self.assertEqual(expected, actual)
        try:
            foreach_op_(tensors1, tensors2)
        except RuntimeError as e:
            with self.assertRaisesRegex(type(e), re.escape(str(e).splitlines()[0])):
                [native_op_(t1, t2) for t1, t2 in zip(tensors1, tensors2)]
        else:
            self.assertEqual(actual, tensors1)

    @onlyAccelerator
    @ops(foreach_pointwise_op_db, allowed_dtypes=floating_types())
    def test_pointwise_op_tensors_on_different_devices(self, device, dtype, op):
        # tensors1: ['accelerator', 'cpu]
        # tensors2: ['accelerator', 'cpu]
        # tensors3: ['accelerator', 'cpu]
        # first tensorlist is zero-size when float32
        _acc_tensors = list(
            op.sample_inputs(
                device,
                dtype,
                num_input_tensors=[3],
                same_size=True,
                allow_higher_dtype_scalars=True,
            )
        )[int(dtype == torch.float32)].input
        _cpu_tensors = next(
            iter(
                op.sample_inputs(
                    "cpu",
                    dtype,
                    num_input_tensors=[3],
                    same_size=True,
                    allow_higher_dtype_scalars=True,
                )
            )
        ).input
        tensors1, tensors2, tensors3 = list(zip(_acc_tensors, _cpu_tensors))

        foreach_op, foreach_op_, native_op = (
            op.method_variant,
            op.inplace_variant,
            op.ref,
        )
        actual = foreach_op(tensors1, tensors2, tensors3)
        expected = [native_op(*_acc_tensors), native_op(*_cpu_tensors)]
        self.assertEqual(expected, actual)

        # note(mkozuki): Limiting dtypes to FP32&FP64, we can safely run inplace ops.
        foreach_op_(tensors1, tensors2, tensors3)
        self.assertEqual(expected, tensors1)

    # note: BFloat16 has the same number of exponent bits as FP32
    # so if squared L2 norm overflows in BF16, then it also overflows in FP32.
    @onlyAccelerator
    @ops(
        [o for o in foreach_reduce_op_db if "norm" in o.name],
        allowed_dtypes=(torch.half, torch.bfloat16),
    )
    def test_foreach_l2_large_value_input(self, device, dtype, op):
        ord, N = 2, 10
        max_value = torch.finfo(dtype).max
        scaler = torch.tensor([max_value]).sqrt().to(device=device, dtype=dtype)
        inputs = (
            [
                t * scaler
                for t in next(
                    iter(
                        op.sample_inputs(
                            device,
                            dtype,
                            requries_grad=True,
                            num_input_tensors=[N],
                            low=1,
                        )
                    )
                ).input
            ][:-1],
        )
        # make sure that the min. of squared L2 norm value per tensor is greater than the max value of `dtype`.
        self.assertTrue(scaler * scaler * N > max_value)
        fn, ref_fn, *_ = self._get_funcs(op)
        actual = fn(
            inputs,
            device=device,
            expect_fastpath=True,
            ord=ord,
            zero_size=False,
        )
        expect = ref_fn(inputs, ord=ord)

        if dtype == torch.float16:
            # making sure the reference L2 norm values are in the range of FP16.
            self.assertFalse(any(torch.isinf(e) for e in expect))
        else:
            self.assertTrue(
                all(
                    inputs[0][i].numel() == 0 or torch.isinf(e)
                    for i, e in enumerate(expect)
                )
            )
        self.assertEqual(expect, actual, equal_nan=False)

    @dtypes(*floating_types_and(torch.half, torch.bfloat16))
    def test_foreach_max_with_different_tensor_sizes_and_negative_values(
        self, device, dtype
    ):
        # Small tensor with all negative values
        x = torch.rand(4, device=device, dtype=dtype) * (-5)
        # Large tensor with positive values
        y = torch.rand(1024, 1024, device=device, dtype=dtype)

        result = torch.foreach.max([x, y])

        # Verify x's max is the actual max of x (a negative number)
        expected_x_max = x.max()
        expected_y_max = y.max()

        self.assertEqual(result[0], expected_x_max)
        self.assertEqual(result[1], expected_y_max)

    @onlyAccelerator
    @ops(foreach_reduce_op_db, allowed_dtypes=floating_types())
    @parametrize("use_accelerator_graph", (False, True))
    @parametrize("w_empty", (False, True))
    def test_big_num_tensors(self, device, dtype, op, use_accelerator_graph, w_empty):
        # foreach_max cannot handle empty tensors as max requires an identity
        device_type = torch.device(device).type
        intersperse_empty_tensors = w_empty and op.name != "_foreach_max"

        N = 4000
        indices_with_empty_tensors = (
            set()
            if not intersperse_empty_tensors
            else {200, 1500, 1501, 2800, 2801, 2802, 3500, 3998}
        )
        tensorlist = [
            make_tensor((2, 3), dtype=dtype, device=device, noncontiguous=False)
            if i not in indices_with_empty_tensors
            else torch.empty(0, dtype=dtype, device=device)
            for i in range(N)
        ]
        fn, ref_fn, *_ = self._get_funcs(op)

        import math

        if op.name == "_foreach_norm":
            ords = [0, 1, 2]
            if not intersperse_empty_tensors:
                # inf norm over an empty tensor is not defined by vector norm as it expects an identity
                ords.append(math.inf)
        else:
            ords = [None]

        for ord in ords:
            kwargs = {"ord": ord} if ord else {}
            if use_accelerator_graph:
                # Verifies multi_tensor_apply's behavior when tensor metadata
                # doesn't fit in the static kernel argument space.
                if device_type == "xpu":
                    g = torch.xpu.XPUGraph()
                    ctx_mgr = torch.xpu.graph(g)
                else:
                    g = torch.cuda.CUDAGraph()
                    ctx_mgr = torch.cuda.graph(g)

                with ctx_mgr:
                    actual = fn.func(tensorlist, **kwargs)
                g.replay()
            else:
                actual = fn(
                    inputs=[tensorlist],
                    device=device,
                    expect_fastpath=True,
                    zero_size=False,
                    **kwargs,
                )
            expect = ref_fn(inputs=[tensorlist], **kwargs)

            self.assertEqual(expect, actual, equal_nan=True)

    @onlyAccelerator
    @dtypes(torch.complex128)
    def test_foreach_scalarlist_complex_double_many_tensors(self, device, dtype):
        # Prevent regressions for complex double MTA chunking, see #189827
        N = 600
        scalars = [i + 2.0 for i in range(N)]

        def make_tensors():
            return [
                torch.full((1, 1, 1), i + 1, dtype=dtype, device=device)
                for i in range(N)
            ]

        # out-of-place: depth 2
        tensors = make_tensors()
        expect = [t / s for t, s in zip(tensors, scalars)]
        self.assertEqual(torch.foreach.div(tensors, scalars), expect)

        # in-place: depth 1
        tensors = make_tensors()
        torch.foreach.div_(tensors, scalars)
        self.assertEqual(tensors, expect)

    @onlyAccelerator
    @ops(foreach_reduce_op_db)
    @parametrize("w_empty", (False, True))
    def test_foreach_reduce_large_input(self, device, dtype, op, w_empty):
        # test inputs larger than kChunkSize (65536) * max_num_blocks (2240 for the 32kb config)
        N = 65536 * 320 * 2
        disable_fastpath = False
        kwargs = {}
        if op.name == "_foreach_norm":
            kwargs["ord"] = 2
            disable_fastpath = dtype not in floating_types_and(
                torch.half, torch.bfloat16
            )

        tensorlist = [
            make_tensor((N,), dtype=dtype, device=device, noncontiguous=False)
        ]
        # foreach_max cannot handle empty tensors as max over empty is undefined
        if w_empty and op.name != "_foreach_max":
            tensorlist += [
                torch.empty(0, dtype=dtype, device=device),
                make_tensor((N,), dtype=dtype, device=device, noncontiguous=False),
            ]
        inputs = (tensorlist,)
        wrapped_op, ref, _, _ = self._get_funcs(op)
        self.assertEqual(
            ref(inputs, **kwargs),
            wrapped_op(
                inputs,
                device,
                not disable_fastpath,
                zero_size=False,
                **kwargs,
            ),
        )

    @onlyAccelerator
    @dtypes(torch.float32, torch.float64)
    def test_foreach_norm_ragged_chunks(self, device, dtype):
        # Heavily ragged list stresses the compact per-tensor partial offsets:
        # tensors span very different chunk counts (kChunkSize == 65536) and
        # empty tensors are interspersed among the non-empty ones.
        import math

        chunk = 65536
        sizes = [chunk * 3 + 7, 1, chunk + 1, 5, chunk * 2, 3, chunk - 1]
        for out_dtype in (None, torch.float64):
            for ord in (0, 1, 2, math.inf):
                tensors = []
                for i, n in enumerate(sizes):
                    tensors.append(
                        make_tensor((n,), dtype=dtype, device=device, low=-1, high=1)
                    )
                    if i in (1, 4):
                        tensors.append(torch.empty(0, dtype=dtype, device=device))
                if ord == math.inf:
                    # inf norm has no identity for empty tensors
                    tensors = [t for t in tensors if t.numel() != 0]
                kwargs = {"ord": ord}
                if out_dtype is not None:
                    kwargs["dtype"] = out_dtype
                actual = torch._foreach_norm(tensors, **kwargs)
                expect = [
                    torch.linalg.vector_norm(
                        t if out_dtype is None else t.to(out_dtype), ord
                    )
                    if t.numel() != 0
                    else torch.zeros((), dtype=out_dtype or dtype, device=device)
                    for t in tensors
                ]
                self.assertEqual(expect, actual)

    @onlyAccelerator
    @dtypes(torch.float32, torch.float64, torch.half, torch.bfloat16)
    def test_foreach_max_ragged_chunks(self, device, dtype):
        # Heavily ragged list stresses the compact per-tensor partial offsets
        # for _foreach_max (all tensors must be non-empty for max).
        chunk = 65536
        sizes = [chunk * 3 + 7, 1, chunk + 1, 5, chunk * 2, 3, chunk - 1]
        tensors = [
            make_tensor((n,), dtype=dtype, device=device, low=-1, high=1) for n in sizes
        ]
        actual = torch._foreach_max(tensors)
        expect = [t.max() for t in tensors]
        self.assertEqual(expect, actual)

    @ops(
        [o for o in foreach_reduce_op_db if o.name == "_foreach_norm"],
    )
    def test_foreach_norm_empty_tensor_inf_error(self, device, dtype, op):
        """Test that _foreach_norm errors on empty tensors with ord=infinity"""
        import math

        # Test with single empty tensor
        empty_tensor = torch.empty(0, dtype=dtype, device=device)
        with self.assertRaisesRegex(
            RuntimeError,
            "_foreach_norm cannot compute the infinity norm on an empty tensor because the operation does not have an identity",
        ):
            torch.foreach.norm([empty_tensor], ord=math.inf)

        # Test with mixed empty and non-empty tensors
        non_empty_tensor = make_tensor((4,), dtype=dtype, device=device)
        with self.assertRaisesRegex(
            RuntimeError,
            "_foreach_norm cannot compute the infinity norm on an empty tensor because the operation does not have an identity",
        ):
            torch.foreach.norm([empty_tensor, non_empty_tensor], ord=math.inf)

        # Test that L1 and L2 norms work with empty tensors (should return 0)
        # Note: This only works for floating types, int/complex may error or go to slow path
        if dtype.is_floating_point:
            result_l1 = torch.foreach.norm([empty_tensor], ord=1)
            result_l2 = torch.foreach.norm([empty_tensor], ord=2)
            self.assertEqual(result_l1[0].item(), 0.0)
            self.assertEqual(result_l2[0].item(), 0.0)

    @ops(
        [o for o in foreach_reduce_op_db if o.name == "_foreach_max"],
    )
    def test_foreach_max_empty_tensor_error(self, device, dtype, op):
        """Test that _foreach_max errors on empty tensors"""
        # Test with single empty tensor
        empty_tensor = torch.empty(0, dtype=dtype, device=device)
        err_re = (
            "_foreach_max cannot compute the maximum of an empty tensor; "
            "max over zero elements is undefined\\."
        )
        with self.assertRaisesRegex(RuntimeError, err_re):
            torch.foreach.max([empty_tensor])

        # Test with mixed empty and non-empty tensors
        non_empty_tensor = make_tensor((4,), dtype=dtype, device=device)
        with self.assertRaisesRegex(RuntimeError, err_re):
            torch.foreach.max([empty_tensor, non_empty_tensor])

    @onlyAccelerator
    @ops(
        foreach_unary_op_db
        + foreach_binary_op_db
        + foreach_pointwise_op_db
        + foreach_other_op_db,
        dtypes=(torch.float,),
    )
    @decorateIf(
        unittest.skip("no in-place op available"),
        lambda p: torch.device(p["device"]).type in ("cpu", "cuda")
        and p["op"].inplace_variant is None,
    )
    def test_inplace_foreach_leaf_check_and_grad_fn(self, device, dtype, op):
        inplace_op = op.inplace_variant
        if inplace_op is None:
            self.skipTest("no in-place op available")

        sample = next(
            iter(
                op.sample_inputs(
                    dtype=dtype, device=device, num_input_tensors=[2], same_size=True
                )
            )
        )
        sample.input[0].requires_grad_(True)
        with self.assertRaisesRegex(RuntimeError, "a leaf Variable that requires grad"):
            inplace_op(sample.input, *sample.args, **sample.kwargs)
        sample.input[1].requires_grad_(True)
        with self.assertRaisesRegex(RuntimeError, "a leaf Variable that requires grad"):
            inplace_op(sample.input, *sample.args, **sample.kwargs)

        _tensors = [
            t.detach().clone().requires_grad_(i == 0)
            for i, t in enumerate(sample.input)
        ]
        tensors = [t.clone() for t in _tensors]
        inplace_op(tensors, *sample.args, **sample.kwargs)
        self.assertIsNotNone(tensors[0].grad_fn)
        self.assertIsNone(tensors[1].grad_fn)

    @onlyAccelerator
    @ops(
        filter(
            lambda op: op.supports_out,
            foreach_unary_op_db
            + foreach_binary_op_db
            + foreach_pointwise_op_db
            + foreach_other_op_db,
        ),
        dtypes=(torch.float,),
    )
    def test_outplace_with_invalid_grads(self, device, dtype, op):
        func, *_ = self._get_funcs(op)
        sample = next(
            iter(
                op.sample_inputs(
                    dtype=dtype,
                    device=device,
                    requires_grad=True,
                    num_input_tensors=[2],
                    same_size=True,
                )
            )
        )
        self.assertTrue(all(t.requires_grad for t in sample.input))
        (out1, out2) = func(
            [sample.input, *sample.args],
            device="cpu",
            expect_fastpath=False,
            **sample.kwargs,
        )
        out1.backward(torch.ones_like(out1))
        self.assertIsNotNone(sample.input[0].grad)
        self.assertIsNone(sample.input[1].grad)

    @ops(
        filter(
            lambda op: op.backward_requires_result,
            foreach_unary_op_db
            + foreach_binary_op_db
            + foreach_pointwise_op_db
            + foreach_other_op_db,
        ),
        dtypes=(torch.float32,),
    )
    def test_lifetime_of_grad_fn_when_result_is_saved(self, device, dtype, op):
        def get_ref(func, sample):
            class Foo:
                pass

            out = func(
                (sample.input, *sample.args),
                device="cpu",
                expect_fastpath=False,
                **sample.kwargs,
            )
            foo = Foo()
            meta_dict = out[0].grad_fn.metadata
            meta_dict[0] = foo
            ref = weakref.ref(foo)
            return out, ref

        def _test(func, sample):
            out, ref = get_ref(func, sample)
            self.assertIsNotNone(ref())
            del out
            self.assertIsNone(ref())

        func = self._get_funcs(op)[0]
        for sample in op.sample_inputs(
            device, dtype, requires_grad=True, num_input_tensors=[1]
        ):
            for key in ("is_fastpath", "disable_fastpath"):
                if key in sample.kwargs:
                    del sample.kwargs[key]
            # note: `_foreach_pow.Scalar` and `_foreach_pow.ScalarList` don't depend on `result`
            # see: https://github.com/pytorch/pytorch/blob/5403c777/tools/autograd/derivatives.yaml#L3048-L3049
            if op.name == "_foreach_pow":
                if (
                    isinstance(sample.args[0], list)
                    and isinstance(sample.args[0][0], Number)
                ) or (
                    isinstance(sample.args[0], Number)
                    and not isinstance(sample.args[0], float)
                ):
                    continue
                if isinstance(sample.args[0], float):
                    new_args = (sample.input,)
                    sample.input = sample.args[0]
                    sample.args = new_args
            _test(func, sample)

    @onlyAccelerator
    @deviceCountAtLeast(2)
    def test_tensors_grouping(self, devices):
        num_tensors_per_list = 10
        dtypes = (torch.float16, torch.float32, torch.float64)
        list1 = [
            torch.tensor(
                i,
                device=devices[random.randint(0, len(devices) - 1)],
                dtype=dtypes[random.randint(0, 2)],
            )
            for i in range(num_tensors_per_list)
        ]
        list2 = [None for _ in list1]
        list3 = [torch.rand_like(t) for t in list1]
        nested_tensorlists = [list1, list2, list3]
        grouped_tensors = torch.utils._foreach_utils._group_tensors_by_device_and_dtype(
            nested_tensorlists, with_indices=True
        )
        num_tensors_seen = 0
        for (device, dtype), ([l1, l2, l3], indices) in grouped_tensors.items():
            for t in itertools.chain(l1, l3):
                self.assertEqual(t.device, device)
                self.assertEqual(t.dtype, dtype)
                num_tensors_seen += 1
            self.assertEqual(len(l1), len(l2))
            self.assertTrue(all(p is None for p in l2))
            for i, index in enumerate(indices):
                self.assertEqual(l1[i], list1[index])
                self.assertEqual(l2[i], list2[index])
                self.assertEqual(l3[i], list3[index])
        self.assertEqual(num_tensors_seen, 2 * num_tensors_per_list)

    @onlyAccelerator
    def test_0dim_tensor_overload_cpu_ok(self, device):
        tensors = [torch.ones((), device=device, dtype=torch.float32) for _ in range(2)]
        scalar_cpu_tensor = torch.tensor(4.0, device="cpu")

        # For mul and div, the scalar is allowed to be on CPU too
        actual = torch.foreach.mul(tensors, scalar_cpu_tensor)
        self.assertEqual(actual, [t.mul(scalar_cpu_tensor) for t in tensors])
        actual = torch.foreach.div(tensors, scalar_cpu_tensor)
        self.assertEqual(actual, [t.div(scalar_cpu_tensor) for t in tensors])

    @onlyAccelerator
    @dtypes(*floating_types_and(torch.half, torch.bfloat16))
    def test_pointwise_op_with_0d_tensor1(self, device, dtype):
        # Test that foreach_addcmul/addcdiv uses fast path when tensor1 is a list of 0D tensors
        # This is a regression test for the optimization that allows 0D tensors in tensor1
        # to use the fast CUDA kernel path instead of falling back to the slow path.
        N = 5
        # Create regular tensors for input and tensor2
        inputs = [make_tensor((10, 10), dtype=dtype, device=device) for _ in range(N)]
        tensor2s = [
            make_tensor((10, 10), dtype=dtype, device=device, low=0.1) for _ in range(N)
        ]
        # Create 0D tensors for tensor1 (scalar tensors)
        tensor1s_0d = [
            torch.tensor(float(i + 1), dtype=dtype, device=device) for i in range(N)
        ]

        alpha = 0.5

        # Test with 0D tensors in either tensor1 or tensor2 position
        # For addcmul (commutative), both orderings should use the fast path
        # For addcdiv (non-commutative), only 0D tensor1 uses the fast path
        for swap_args in [False, True]:
            if swap_args:
                # 0D tensors in tensor2 position
                t1_args, t2_args = tensor2s, tensor1s_0d
            else:
                # 0D tensors in tensor1 position
                t1_args, t2_args = tensor1s_0d, tensor2s

            # Test foreach_addcmul (commutative - both orderings use fast path)
            foreach_addcmul = ForeachFuncWrapper(torch.foreach.addcmul)
            actual_addcmul = foreach_addcmul(
                [inputs, t1_args, t2_args],
                device=device,
                expect_fastpath=True,
                value=alpha,
            )
            expected_addcmul = [
                torch.addcmul(inp, t1, t2, value=alpha)
                for inp, t1, t2 in zip(inputs, t1_args, t2_args)
            ]
            self.assertEqual(actual_addcmul, expected_addcmul)

            # Test foreach_addcdiv (non-commutative - only 0D tensor1 uses fast path)
            if not swap_args:
                foreach_addcdiv = ForeachFuncWrapper(torch.foreach.addcdiv)
                actual_addcdiv = foreach_addcdiv(
                    [inputs, t1_args, t2_args],
                    device=device,
                    expect_fastpath=True,
                    value=alpha,
                )
                expected_addcdiv = [
                    torch.addcdiv(inp, t1, t2, value=alpha)
                    for inp, t1, t2 in zip(inputs, t1_args, t2_args)
                ]
                self.assertEqual(actual_addcdiv, expected_addcdiv)

            # Test inplace variants
            inputs_copy = [t.clone() for t in inputs]
            foreach_addcmul_inplace = ForeachFuncWrapper(torch.foreach.addcmul_)
            foreach_addcmul_inplace(
                [inputs_copy, t1_args, t2_args],
                device=device,
                expect_fastpath=True,
                value=alpha,
            )
            self.assertEqual(inputs_copy, expected_addcmul)

            if not swap_args:
                inputs_copy = [t.clone() for t in inputs]
                foreach_addcdiv_inplace = ForeachFuncWrapper(torch.foreach.addcdiv_)
                foreach_addcdiv_inplace(
                    [inputs_copy, t1_args, t2_args],
                    device=device,
                    expect_fastpath=True,
                    value=alpha,
                )
                self.assertEqual(inputs_copy, expected_addcdiv)

    @onlyAccelerator
    def test_div_reciprocal(self, device):
        expect_m, expect_e = torch.frexp(
            torch.div(torch.tensor(0.1, device=device), 10.0)
        )
        actual_m, actual_e = torch.frexp(
            torch.foreach.div([torch.tensor(0.1, device=device)], [10.0])[0]
        )
        self.assertEqual(expect_m, actual_m)
        self.assertEqual(expect_e, actual_e)

    @onlyAccelerator
    @dtypes(*floating_types_and(torch.half, torch.bfloat16))
    def test_addcmul_alpha_one_fma_parity(self, device, dtype):
        # Test that addcmul with alpha=1 produces bitwise identical results
        # to add with alpha=scalar_val (when tensor1 is a 0D tensor with that value).
        # This verifies that the alpha=1 special case uses FMA correctly.
        #
        # The computation is: input + 1 * tensor1 * tensor2
        # When alpha=1, this should match: input + tensor1 * tensor2
        # And when tensor1 is a 0D tensor with value scalar_val, this should match:
        # input.add(tensor2, alpha=scalar_val)
        N = 5

        # Test with various scalar values for tensor1
        for scalar_val in [1.0, 2.0, 0.5, -1.0, 3.14159]:
            # Create tensors - use same seed for reproducibility
            inputs = [
                make_tensor((10, 10), dtype=dtype, device=device) for _ in range(N)
            ]
            tensor2s = [
                make_tensor((10, 10), dtype=dtype, device=device) for _ in range(N)
            ]

            # Create 0D tensors (scalars on GPU) for tensor1
            tensor1s_0d = [
                torch.tensor(scalar_val, dtype=dtype, device=device) for _ in range(N)
            ]

            # 1. Regular addcmul with alpha=1
            regular_addcmul_results = [
                torch.addcmul(inp, t1, t2, value=1.0)
                for inp, t1, t2 in zip(inputs, tensor1s_0d, tensor2s)
            ]

            # 2. foreach_addcmul with alpha=1
            foreach_addcmul_results = torch.foreach.addcmul(
                inputs, tensor1s_0d, tensor2s, value=1.0
            )

            # 3. add with alpha=tensor1.item() - this is what FMA should match
            # input + scalar_val * tensor2
            # We use t1.item() to get the actual float32 value stored in the tensor,
            # not the Python float64 scalar_val which may differ due to precision
            add_alpha_results = [
                inp.add(t2, alpha=t1.item())
                for inp, t1, t2 in zip(inputs, tensor1s_0d, tensor2s)
            ]

            inp, t1, t2 = inputs[0], tensor1s_0d[0], tensor2s[0]

            # Verify bitwise equality between regular addcmul and foreach_addcmul
            self.assertEqual(
                regular_addcmul_results,
                foreach_addcmul_results,
                atol=0,
                rtol=0,
            )

            # Verify bitwise equality between addcmul (alpha=1) and add (alpha=scalar_val)
            # This tests that the FMA optimization produces correct results
            self.assertEqual(
                regular_addcmul_results,
                add_alpha_results,
                atol=0,
                rtol=0,
            )

        # Also test with non-0D tensor1 to ensure the regular path still works
        inputs = [make_tensor((10, 10), dtype=dtype, device=device) for _ in range(N)]
        tensor1s = [make_tensor((10, 10), dtype=dtype, device=device) for _ in range(N)]
        tensor2s = [make_tensor((10, 10), dtype=dtype, device=device) for _ in range(N)]

        regular_results = [
            torch.addcmul(inp, t1, t2, value=1.0)
            for inp, t1, t2 in zip(inputs, tensor1s, tensor2s)
        ]
        foreach_results = torch.foreach.addcmul(inputs, tensor1s, tensor2s, value=1.0)

        self.assertEqual(
            regular_results,
            foreach_results,
            atol=0,
            rtol=0,
        )

    @skipXPU
    @dtypes(*floating_types())
    def test_addcmul_neg_one_fma_parity(self, device, dtype):
        # value=-1 should use fma(-tensor1, tensor2, input), just as
        # value=1 uses fma(tensor1, tensor2, input), rather than rounding
        # tensor1 * tensor2 first.
        inputs = [make_tensor((8192,), dtype=dtype, device=device)]
        tensor1s = [make_tensor((8192,), dtype=dtype, device=device)]
        tensor2s = [make_tensor((8192,), dtype=dtype, device=device)]
        expected = [
            torch.addcmul(inp, -t1, t2, value=1.0)
            for inp, t1, t2 in zip(inputs, tensor1s, tensor2s)
        ]

        self.assertEqual(
            [
                torch.addcmul(inp, t1, t2, value=-1.0)
                for inp, t1, t2 in zip(inputs, tensor1s, tensor2s)
            ],
            expected,
            atol=0,
            rtol=0,
        )
        self.assertEqual(
            torch.foreach.addcmul(inputs, tensor1s, tensor2s, value=-1.0),
            expected,
            atol=0,
            rtol=0,
        )

    @onlyAccelerator
    @skipXPU
    @dtypes(*floating_types_and(torch.half, torch.bfloat16))
    def test_addcmul_cpu_cuda_parity(self, device, dtype):
        # CPU and CUDA should round addcmul the same way for every value,
        # not just for the single-FMA cases.
        inputs = make_tensor((8192,), dtype=dtype, device="cpu")
        tensor1 = make_tensor((8192,), dtype=dtype, device="cpu")
        tensor2 = make_tensor((8192,), dtype=dtype, device="cpu")
        # Transpose only one operand so TensorIterator cannot coalesce all
        # three into a contiguous loop and must exercise the CPU scalar lambda.
        cases = [
            (inputs, tensor1, tensor2),
            (
                inputs.reshape(128, 64),
                tensor1.reshape(64, 128).t(),
                tensor2.reshape(128, 64),
            ),
        ]
        for inputs, tensor1, tensor2 in cases:
            for value in (1.0, -1.0, 2.5, 0.37):
                self.assertEqual(
                    torch.addcmul(inputs, tensor1, tensor2, value=value),
                    torch.addcmul(
                        inputs.to(device),
                        tensor1.to(device),
                        tensor2.to(device),
                        value=value,
                    ).cpu(),
                    atol=0,
                    rtol=0,
                )

    @onlyAccelerator
    def test_0dim_tensor_overload_exception(self, device):
        # check exceptions of fast path
        tensors = [
            make_tensor((2, 2), dtype=torch.float, device=device) for _ in range(2)
        ]
        with self.assertRaisesRegex(RuntimeError, "scalar tensor expected to be on"):
            torch.foreach.add(tensors, torch.tensor(1.0, device="cpu"), alpha=1.0)

        tensors = [
            make_tensor((2, 2), dtype=torch.float, device=d) for d in ("cpu", device)
        ]
        with self.assertRaisesRegex(
            RuntimeError, "scalar tensor expected to be 0 dim but"
        ):
            torch.foreach.mul(tensors, torch.tensor([1.0, 1.0], device=device))
        with self.assertRaisesRegex(
            RuntimeError, "scalar tensor expected to be 0 dim but"
        ):
            torch.foreach.add(tensors, torch.tensor([1.0, 1.0], device=device))

    @onlyAccelerator
    @deviceCountAtLeast(2)
    @ops(filter(lambda op: op.name == "_foreach_copy", foreach_binary_op_db))
    def test_foreach_copy_with_multi_device_inputs(self, devices, dtype, op):
        foreach_copy_ = op.inplace_variant
        copy_ = op.ref_inplace
        for non_blocking in (False, True):
            for sample in op.sample_inputs(
                devices[0], dtype, noncontiguous=False, allow_higher_dtype_scalars=True
            ):
                with torch.no_grad():
                    ref_input = [t.detach().clone() for t in sample.input]
                foreach_copy_(sample.input, sample.args[0], non_blocking=non_blocking)
                for t, s in zip(ref_input, sample.args[0]):
                    copy_(t, s, non_blocking)
                self.assertEqual(sample.input, ref_input)
                rhs_tensors = [t.to(devices[1]) for t in sample.args[0]]
                foreach_copy_(sample.input, rhs_tensors, non_blocking=non_blocking)
                for t, s in zip(ref_input, rhs_tensors):
                    copy_(t, s, non_blocking)
                self.assertEqual(ref_input, sample.input)

    @onlyAccelerator
    @ops(filter(lambda op: op.name == "_foreach_copy", foreach_binary_op_db))
    def test_foreach_copy_with_multi_dtypes(self, device, dtype, op):
        # check (a) multi_tensor_apply is called and (b) numerical parity with for-loop and Tensor.copy_
        foreach_copy_ = ForeachFuncWrapper(op.inplace_variant)

        for sample in op.sample_inputs(
            device, dtype, noncontiguous=False, allow_higher_dtype_scalars=True
        ):
            for src_dtype in floating_types_and(torch.half, torch.bfloat16):
                if src_dtype == dtype:
                    continue
                self_tensors = [t.clone() for t in sample.input]
                src_tensors = [t.to(src_dtype) for t in self_tensors]
                out = foreach_copy_(
                    (self_tensors, src_tensors),
                    device=device,
                    expect_fastpath=True,
                )
                ref_out = [
                    torch.empty_like(t).copy_(s)
                    for t, s in zip(self_tensors, src_tensors)
                ]
                for t, ref_t in zip(out, ref_out):
                    self.assertTrue(torch.equal(t, ref_t))

    def test_foreach_copy_mismatched_list_lengths(self, device):
        one = [torch.ones(2, device=device)]
        three = [torch.zeros(2, device=device) for _ in range(3)]
        with self.assertRaisesRegex(
            RuntimeError,
            "Tensor lists must have the same number of tensors, got 1 and 3",
        ):
            torch.ops.aten._foreach_copy(one, three, False)
        with self.assertRaisesRegex(
            RuntimeError,
            "Tensor lists must have the same number of tensors, got 3 and 1",
        ):
            torch.ops.aten._foreach_copy(three, one, False)
        with self.assertRaisesRegex(
            RuntimeError, "Tensor list must have at least one tensor."
        ):
            torch.ops.aten._foreach_copy([], [], False)

    @onlyAccelerator
    @ops(filter(lambda op: op.name == "_foreach_copy", foreach_binary_op_db))
    def test_foreach_copy_with_mixed_dtypes_within_tensor(self, device, dtype, op):
        foreach_copy_ = ForeachFuncWrapper(op.inplace_variant)

        for sample in op.sample_inputs(
            device, dtype, noncontiguous=False, allow_higher_dtype_scalars=True
        ):
            if len(sample.input) < 2:
                continue

            dtypes = [torch.float32, torch.bfloat16, torch.float16]
            uniform_tensors = [t.clone() for t in sample.input]
            mixed_tensors = [
                t.clone().to(dtype)
                for t, dtype in zip(sample.input, itertools.cycle(dtypes))
            ]

            uniform_dst = [torch.empty_like(t) for t in uniform_tensors]
            out = foreach_copy_(
                (uniform_dst, mixed_tensors),
                device=device,
                expect_fastpath=False,
            )
            out_ref = [
                torch.empty_like(t1).copy_(t2)
                for t1, t2 in zip(uniform_tensors, mixed_tensors)
            ]
            for t, ref_t in zip(out, out_ref):
                self.assertTrue(torch.equal(t, ref_t))

            mixed_dst = [torch.empty_like(t) for t in mixed_tensors]
            out = foreach_copy_(
                (mixed_dst, uniform_tensors),
                device=device,
                expect_fastpath=False,
            )
            out_ref = [
                torch.empty_like(t1).copy_(t2)
                for t1, t2 in zip(mixed_tensors, uniform_tensors)
            ]
            for t, ref_t in zip(out, out_ref):
                self.assertTrue(torch.equal(t, ref_t))

    @onlyAccelerator
    @serialTest()
    # OOM issue on xpu, see https://github.com/intel/torch-xpu-ops/issues/2444
    @largeTensorTest("40GB")
    @skipXPU
    def test_foreach_copy_with_multi_dtypes_large_input(self, device):
        # see https://github.com/pytorch/pytorch/issues/156261
        self_tensor = torch.empty(2**31 + 1, device=device, dtype=torch.float32)
        src_tensor = torch.ones(2**31 + 1, device=device, dtype=torch.bfloat16)

        torch.foreach.copy_([self_tensor], [src_tensor])
        ref_out = torch.empty_like(self_tensor).copy_(src_tensor)
        self.assertEqual(self_tensor, ref_out)

    @onlyAccelerator
    @dtypes(torch.uint16, torch.uint32, torch.uint64)
    def test_foreach_copy_barebones_unsigned(self, device, dtype):
        # The fused kernel doesn't instantiate these, so they take the slow path.
        dtype_pairs = ((dtype, dtype), (dtype, torch.int64), (torch.float32, dtype))
        for dst_dtype, src_dtype in dtype_pairs:
            src = [torch.arange(n, device=device).to(src_dtype) for n in (3, 5)]
            dst = [torch.zeros(n, device=device, dtype=dst_dtype) for n in (3, 5)]
            ref = [torch.empty_like(d).copy_(s) for d, s in zip(dst, src)]
            torch._foreach_copy_(dst, src)
            self.assertEqual(dst, ref)

    @onlyAccelerator
    @ops(
        filter(
            lambda op: op.name in ("_foreach_add", "_foreach_sub"), foreach_binary_op_db
        ),
        dtypes=(torch.float32, torch.float16, torch.bfloat16),
    )
    @parametrize("inplace", [False, True])
    def test_binary_op_list_with_multi_dtypes(self, device, dtype, op, inplace):
        foreach_op = op.inplace_variant if inplace else op.method_variant
        ref_op = op.ref_inplace if inplace else op.ref
        # 17 and 645 elements are not multiples of kILP (scalar path), 192 is
        # vectorized, and 70000 spans two chunks.
        sizes = ((17,), (64, 3), (5, 129), (70000,))
        # Stress CUDA FMA while retaining the existing alpha on other accelerators.
        alpha = 1 + 2**-23 if torch.device(device).type == "cuda" else 0.5
        for other_dtype in floating_types_and(torch.half, torch.bfloat16):
            if other_dtype == dtype:
                continue
            dsts = [make_tensor(s, dtype=dtype, device=device) for s in sizes]
            others = [make_tensor(s, dtype=other_dtype, device=device) for s in sizes]
            # These FMA residuals remain distinct even after narrowing to fp16.
            for dst, other in zip(dsts, others):
                dst.view(-1)[0] = -9 if op.name == "_foreach_add" else 9
                other.view(-1)[0] = 9
            ref_inputs = [s.clone() for s in dsts]
            ref = [ref_op(s, o, alpha=alpha) for s, o in zip(ref_inputs, others)]
            actual = ForeachFuncWrapper(foreach_op)(
                (dsts, others),
                device=device,
                expect_fastpath=(
                    other_dtype != torch.float64
                    and torch.float32 in (dtype, other_dtype)
                ),
                alpha=alpha,
            )
            self.assertEqual(actual, ref, atol=0, rtol=0)
            if not inplace:
                self.assertEqual(dsts, ref_inputs, atol=0, rtol=0)
            with self.assertRaisesRegex(RuntimeError, "Boolean alpha"):
                foreach_op(dsts, others, alpha=True)

    @requires_gpu_and_triton
    @ops(filter(lambda op: op.name == "_foreach_copy", foreach_binary_op_db))
    @decorateIf(
        unittest.skip("Complex dtype not supported"),
        lambda p: torch.device(p["device"]).type in ("cpu", "cuda")
        and p["dtype"] in (torch.complex128, torch.complex64),
    )
    def test_foreach_copy_with_different_device_inputs(self, device, dtype, op):
        if dtype in (torch.complex128, torch.complex64):
            self.skipTest("Complex dtype not supported")

        device_type = torch.device(device).type
        if device_type == "xpu" and dtype in (
            torch.float8_e4m3fnuz,
            torch.float8_e5m2fnuz,
        ):
            self.skipTest("fp8e4b8/fp8e5fnuz not supported in XPU Triton backend")

        # check foreach_copy when self and src tensorList have different device
        foreach_copy = op.method_variant
        copy_ = op.ref_inplace

        def fn(self_tensor, src_tensor, non_blocking):
            return foreach_copy(self_tensor, src_tensor, non_blocking=non_blocking)

        fn = torch.compile(fn)
        for non_blocking in (False,):
            for sample in op.sample_inputs(
                device, dtype, noncontiguous=False, allow_higher_dtype_scalars=True
            ):
                with torch.no_grad():
                    ref_input = [t.detach().clone() for t in sample.input]
                    ref_input_cpu = [t.detach().clone().to("cpu") for t in sample.input]
                    rhs_tensors = [t.detach().clone().to("cpu") for t in sample.args[0]]
                    self_tensors = [t.detach().clone().to("cpu") for t in sample.input]

                output1 = fn(sample.input, rhs_tensors, non_blocking)
                for t, s in zip(ref_input, rhs_tensors):
                    copy_(t, s, non_blocking)
                self.assertEqual(output1, ref_input)

                output2 = fn(self_tensors, sample.args[0], non_blocking)
                for t, s in zip(ref_input_cpu, sample.args[0]):
                    copy_(t, s, non_blocking)
                self.assertEqual(output2, ref_input_cpu)

    @parametrize(
        "op",
        [torch._foreach_minimum, torch._foreach_maximum],
        name_fn=lambda f: f.__name__,
    )
    @parametrize("scalar_list", [False, True])
    def test_minimum_maximum_scalar_jvp(self, device, op, scalar_list):
        x = torch.tensor([1.0, 2.0, 3.0], device=device, dtype=torch.double)
        tangent = torch.tensor([3.0, 4.0, 5.0], device=device, dtype=torch.double)
        bounds = [2.0, -2.0] if scalar_list else 2.0
        ref = torch.minimum if op is torch._foreach_minimum else torch.maximum

        def foreach(a, b):
            return op([a, b], bounds)

        def reference(a, b):
            return (
                ref(a, a.new_tensor(2.0)),
                ref(b, b.new_tensor(-2.0 if scalar_list else 2.0)),
            )

        primals = (x, -x)
        tangents = (tangent, -tangent)
        self.assertEqual(
            torch.func.jvp(foreach, primals, tangents),
            torch.func.jvp(reference, primals, tangents),
        )

    # Test reverse-mode & forward-mode AD if supported.
    @onlyAccelerator
    @ops(
        foreach_op_db,
        dtypes=OpDTypes.supported,
        allowed_dtypes=(torch.float64, torch.complex128),
    )
    @parametrize(
        "inplace", (False, True), name_fn=lambda x: "inplace" if x else "outplace"
    )
    @decorateIf(
        unittest.skip("out-of-place not implemented"),
        lambda p: torch.device(p["device"]).type in ("cpu", "cuda")
        and not p["inplace"]
        and not p["op"].supports_out,
    )
    @decorateIf(
        unittest.skip("in-place not implemented"),
        lambda p: torch.device(p["device"]).type in ("cpu", "cuda")
        and p["inplace"]
        and p["op"].has_no_in_place,
    )
    @decorateIf(
        unittest.skip("neither reverse mode nor forward mode supported"),
        lambda p: torch.device(p["device"]).type in ("cpu", "cuda")
        and not (
            p["op"].supports_autograd
            or p["op"].supports_inplace_autograd
            or p["op"].supports_forward_ad
        ),
    )
    def test_autodiff(self, device, dtype, op, inplace):
        if (not inplace) and not op.supports_out:
            self.skipTest("out-of-place not implemented")
        if inplace and op.has_no_in_place:
            self.skipTest("in-place not implemented")
        if not (
            op.supports_autograd
            or op.supports_inplace_autograd
            or op.supports_forward_ad
        ):
            self.skipTest("neither reverse mode nor forward mode supported")

        # note(crcrpar): without this, some unary functions fail, unlike inplace and/or complex.
        if (
            (not inplace)
            and dtype == torch.float64
            and op.name
            in (
                "_foreach_acos",
                "_foreach_asin",
                "_foreach_log10",
                "_foreach_log1p",
                "_foreach_log2",
                "_foreach_log",
                "_foreach_pow",
                "_foreach_sqrt",
                "_foreach_rsqrt",
            )
        ):
            value_range = {"low": 0.5, "high": 1.0}
        else:
            value_range = {}
        for sample in op.sample_inputs(
            device,
            dtype,
            requires_grad=True,
            num_input_tensors=[5],
            allow_higher_dtype_scalars=True,
            **value_range,
        ):
            # Skip `_foreach_pow.ScalarAndTensor(Scalar, Tensor[])`
            if op.name == "_foreach_pow" and isinstance(sample.input, Number):
                continue

            func = None
            if inplace:
                # Call `clone` to avoid inplace modifications likewise
                # `torch.testing._internal.common_utils.TestGradients._get_safe_inplace`
                def inplace_func(*tensorlist):
                    kwargs = {
                        k: v
                        for k, v in sample.kwargs.items()
                        if k in ("alpha", "min", "max")
                    }
                    op.inplace_variant(
                        tuple(t.clone() for t in tensorlist), *sample.args, **kwargs
                    )
                    return tensorlist

                func = inplace_func
            else:

                def outplace_func(*tensorlist):
                    kwargs = {
                        k: v
                        for k, v in sample.kwargs.items()
                        if k in ("alpha", "min", "max")
                    }
                    return op.method_variant(tensorlist, *sample.args, **kwargs)

                func = outplace_func

            working_sample, err_msg_pattern = check_autodiff_sample(
                op, sample, dtype, inplace
            )

            def call_gradcheck():
                gradcheck(
                    func,
                    sample.input,
                    raise_exception=True,
                    check_forward_ad=op.supports_forward_ad,
                    check_batched_forward_grad=False,
                    check_backward_ad=op.supports_autograd,
                    check_batched_grad=False,
                )

            if not working_sample:
                if not err_msg_pattern:
                    # lhs of float64 and rhs of complex.
                    continue
                with self.assertRaisesRegex(RuntimeError, re.escape(err_msg_pattern)):
                    call_gradcheck()
                continue
            call_gradcheck()

            # Test per-tensor `grad_fn` behavior.
            if inplace and op.supports_inplace_autograd:
                # per-tensor `grad_fn` check.
                hook_buffer = []

                def get_grad_fn_hook(i):
                    def hook(grad_inputs, grad_outputs) -> None:
                        hook_buffer.append(i)

                    return hook

                _inputs = [t.detach().clone().requires_grad_() for t in sample.input]
                inputs = [t.clone() for t in _inputs]
                kwargs = {
                    k: v
                    for k, v in sample.kwargs.items()
                    if k in ("alpha", "min", "max")
                }
                op.inplace_variant(inputs, *sample.args, **kwargs)

                self.assertEqual(len({t.grad_fn for t in inputs}), len(inputs))

                for i, t in enumerate(inputs):
                    t.grad_fn.register_hook(get_grad_fn_hook(i))

                torch.autograd.grad(
                    inputs[0],
                    inputs=(_inputs[0],),
                    grad_outputs=(torch.rand_like(inputs[0]),),
                    retain_graph=True,
                )
                self.assertEqual(hook_buffer, [0])
                hook_buffer.clear()

                # tensors have different shapes.
                sum_of_cloned_tensors = torch.cat([t.view(-1) for t in inputs]).sum()
                grad_output = torch.rand_like(sum_of_cloned_tensors)
                torch.autograd.grad(
                    sum_of_cloned_tensors,
                    inputs=tuple(_inputs),
                    grad_outputs=(grad_output,),
                    retain_graph=False,
                )
                self.assertEqual(hook_buffer, list(reversed(range(len(inputs)))))


# TODO(crcrpar): Hide this inside torch/testing/_internal.
# would end up adding another layer to `foreach_inputs_sample_func.__call__`
# so that we can use this function as something like the first argument of `filter` function.
# Even after moving this function to testing, I personally think it'd be better to check the error message.
def check_autodiff_sample(op, sample, dtype, is_inplace):
    if op.name == "_foreach_abs" and is_inplace and dtype == torch.complex128:
        return False, "In-place abs is not supported for complex tensors."
    if op.name == "_foreach_sub" and (
        (
            isinstance(sample.args[-1], list)
            and any(isinstance(a, bool) for a in sample.args[-1])
        )
        or isinstance(sample.args[-1], bool)
    ):
        return False, _BOOL_SUB_ERR_MSG
    if op.name == "_foreach_norm" and (not is_inplace):
        return (
            False,
            "Trying to set a forward gradient that has a different size than that of the original Tensor, "
            "this is not supported. Tensor is of size [] while the given forward gradient is of size [1",
        )
    rhs_arg_has_complex_number = sample.args and (
        (
            isinstance(sample.args[-1], list)
            and any(isinstance(a, complex) for a in sample.args[-1])
        )
        or (isinstance(sample.args[-1], complex))
    )
    if rhs_arg_has_complex_number and dtype == torch.float64:
        if op.name == "_foreach_lerp":
            return False, "value cannot be converted to type double without overflow"
        if op.name in (
            "_foreach_clamp_max",
            "_foreach_clamp_min",
            "_foreach_maximum",
            "_foreach_minimum",
        ):
            return False, "clamp is not supported for complex types"
        if op.name == "_foreach_lerp" and is_inplace:
            return False, "value cannot be converted to type double without overflow"
        if not is_inplace:
            return False, ""
        elif op.name in (
            "_foreach_add",
            "_foreach_sub",
            "_foreach_mul",
            "_foreach_div",
            "_foreach_pow",
        ):
            return (
                False,
                "result type ComplexDouble can't be cast to the desired output type Double",
            )
    if is_inplace and op.name in ("_foreach_minimum", "_foreach_maximum"):
        # Only the TensorList overload supports forward AD in place.
        rhs = sample.args[0]
        if isinstance(rhs, Number) or isinstance(rhs[0], Number):
            return False, f"Trying to use forward AD with {op.name}_"
    return True, ""


instantiate_device_type_tests(TestForeachDevice, globals(), allow_xpu=True)


class TestForeachMixedDtypeCUDA(TestCase):
    hw_classification = HardwareClassification.CUDA

    @ops(
        filter(lambda op: op.name == "_foreach_sub", foreach_binary_op_db),
        dtypes=(torch.float32, torch.float16, torch.bfloat16),
    )
    @parametrize("inplace", [False, True])
    @parametrize("alpha", [0, -(2**63), 2**64 - 1])
    def test_binary_op_list_mixed_dtype_integer_alpha(
        self, device, dtype, op, inplace, alpha
    ):
        foreach_op = op.inplace_variant if inplace else op.method_variant
        ref_op = op.ref_inplace if inplace else op.ref
        for other_dtype in (torch.float32, torch.float16, torch.bfloat16):
            if other_dtype == dtype:
                continue
            xs = [torch.full((17,), -0.0, device=device, dtype=dtype) for _ in range(2)]
            ys = [torch.ones_like(x, dtype=other_dtype) for x in xs]
            ref = [ref_op(x.clone(), y, alpha=float(alpha)) for x, y in zip(xs, ys)]
            tensor = [ref_op(x.clone(), y, alpha=alpha) for x, y in zip(xs, ys)]
            actual = ForeachFuncWrapper(foreach_op)(
                (xs, ys),
                device=device,
                expect_fastpath=torch.float32 in (dtype, other_dtype),
                alpha=alpha,
            )
            int_dtype = torch.int32 if ref[0].dtype == torch.float32 else torch.int16
            self.assertEqual(
                [x.view(int_dtype) for x in actual],
                [x.view(int_dtype) for x in ref],
            )
            self.assertEqual(
                [x.view(int_dtype) for x in tensor],
                [x.view(int_dtype) for x in ref],
            )


instantiate_device_type_tests(TestForeachMixedDtypeCUDA, globals(), only_for="cuda")


# Whether multi_tensor_apply splits a list depends on the GPU's SM count and
# occupancy, which these tests read to build lists on either side of the split.
class TestForeachSplitCUDA(TestCase):
    hw_classification = HardwareClassification.CUDA

    def test_short_list_split_matches_unsplit(self, device):
        # multi_tensor_apply splits the tensors of a list with few chunks into
        # several launch entries. Padding the list with many tiny tensors keeps
        # it unsplit, which gives the reference. The first tensor is unaligned
        # and not a multiple of kILP.
        def make(dtype, seed, pad):
            torch.manual_seed(seed)
            tensors = [make_tensor((70002,), dtype=dtype, device=device)[1:]]
            tensors += [
                make_tensor((n,), dtype=dtype, device=device) for n in (1, 12288)
            ]
            return tensors + [
                torch.zeros(1, dtype=dtype, device=device) for _ in range(pad)
            ]

        def check(fn, *dtypes):
            split = [make(dt, i, pad=0) for i, dt in enumerate(dtypes)]
            unsplit = [make(dt, i, pad=1200) for i, dt in enumerate(dtypes)]
            fn(*split)
            fn(*unsplit)
            for s, u in zip(split, unsplit):
                self.assertEqual(s, u[: len(s)], atol=0, rtol=0)

        def adamw(params, grads, exp_avgs, exp_avg_sqs):
            torch._foreach_zero_(exp_avg_sqs)
            steps = [torch.ones((), device=device) for _ in params]
            torch._fused_adamw_(
                params,
                grads,
                exp_avgs,
                exp_avg_sqs,
                [],
                steps,
                lr=1e-2,
                beta1=0.9,
                beta2=0.999,
                weight_decay=1e-2,
                eps=1e-8,
                amsgrad=False,
                maximize=False,
            )

        def addcmul_0d(xs, ys):
            # 0-D tensors1 (or tensors2) are read whole, not per piece.
            halves = [torch.full((), 0.5, device=device) for _ in xs]
            torch._foreach_addcmul_(xs, halves, ys, value=2.0)
            torch._foreach_addcmul_(xs, ys, halves, value=0.5)

        f32 = torch.float32
        check(torch._foreach_add_, f32, torch.bfloat16)
        check(lambda xs: torch._foreach_mul_(xs, [2.0] * len(xs)), f32)
        check(addcmul_0d, f32, f32)
        check(adamw, f32, f32, f32, f32)

    @dtypes(torch.float32, torch.float16, torch.bfloat16, torch.complex128)
    def test_foreach_elementwise_ragged_chunks(self, device, dtype):
        chunk = 65536
        sm_count = torch.cuda.get_device_properties(device).multi_processor_count
        sizes = [4, 8, 0, 12, chunk * 3 + 4, chunk + 8, chunk * 2, chunk - 4]
        sizes += [chunk // 8 + 4]
        sizes += [chunk] * (sm_count // 2)
        blocks_per_wave = sm_count * (
            torch.cuda.get_device_properties(device).max_threads_per_multi_processor
            // 512
        )
        sizes_filling_gpu = [*sizes, chunk * 3 + 7, chunk * blocks_per_wave]
        inputs, tensors1, tensors2 = (
            [make_tensor((n,), dtype=dtype, device=device) for n in sizes_filling_gpu]
            for _ in range(3)
        )
        zero_dim_tensors = [
            make_tensor((), dtype=dtype, device=device) for _ in sizes_filling_gpu
        ]
        doubles = [] if dtype.is_complex else [t.double() for t in tensors1]
        scalars = [(i + 1) / 8 for i in range(len(sizes_filling_gpu))]
        scalar_tensor = torch.tensor(0.75, dtype=dtype, device=device)
        name_to_op = {
            "exp": lambda n, x: torch._foreach_exp(x),
            "exp_": lambda n, x: torch._foreach_exp_(x),
            "zero_": lambda n, x: torch._foreach_zero_(x),
            "add_list": lambda n, x: torch._foreach_add(x, tensors1[:n], alpha=0.5),
            "add_list_": lambda n, x: torch._foreach_add_(x, tensors1[:n], alpha=0.5),
            "copy_": lambda n, x: torch._foreach_copy_(x, tensors1[:n]),
            "copy_cast_": lambda n, x: torch._foreach_copy_(x, doubles[:n]),
            "mul_scalar": lambda n, x: torch._foreach_mul(x, 0.75),
            "mul_scalar_": lambda n, x: torch._foreach_mul_(x, 0.75),
            "mul_scalarlist": lambda n, x: torch._foreach_mul(x, scalars[:n]),
            "mul_scalarlist_": lambda n, x: torch._foreach_mul_(x, scalars[:n]),
            "mul_tensor": lambda n, x: torch._foreach_mul(x, scalar_tensor),
            "mul_tensor_": lambda n, x: torch._foreach_mul_(x, scalar_tensor),
            "addcmul": lambda n, x: torch._foreach_addcmul(
                x, tensors1[:n], tensors2[:n], value=0.5
            ),
            "addcmul_": lambda n, x: torch._foreach_addcmul_(
                x, tensors1[:n], tensors2[:n], value=0.5
            ),
            "addcmul_scalarlist": lambda n, x: torch._foreach_addcmul(
                x, tensors1[:n], tensors2[:n], scalars[:n]
            ),
            "addcmul_scalarlist_": lambda n, x: torch._foreach_addcmul_(
                x, tensors1[:n], tensors2[:n], scalars[:n]
            ),
            "addcmul_0d_": lambda n, x: torch._foreach_addcmul_(
                x, zero_dim_tensors[:n], tensors2[:n]
            ),
            "lerp_list": lambda n, x: torch._foreach_lerp(
                x, tensors1[:n], tensors2[:n]
            ),
            "lerp_list_": lambda n, x: torch._foreach_lerp_(
                x, tensors1[:n], tensors2[:n]
            ),
            "lerp_scalar": lambda n, x: torch._foreach_lerp(x, tensors1[:n], 0.25),
            "lerp_scalar_": lambda n, x: torch._foreach_lerp_(x, tensors1[:n], 0.25),
            "lerp_scalarlist": lambda n, x: torch._foreach_lerp(
                x, tensors1[:n], scalars[:n]
            ),
            "lerp_scalarlist_": lambda n, x: torch._foreach_lerp_(
                x, tensors1[:n], scalars[:n]
            ),
            "amp_unscale_": lambda n,
            x: torch._amp_foreach_non_finite_check_and_unscale_(
                x,
                torch.zeros(1, device=device),
                torch.full((1,), 0.5, device=device),
            ),
        }
        if dtype not in (torch.float32, torch.float16):
            del name_to_op["amp_unscale_"]
        if dtype.is_complex:
            name_to_op = {
                name: op
                for name, op in name_to_op.items()
                if not name.startswith(("lerp", "mul_tensor", "copy_cast"))
            }

        for name, op in name_to_op.items():
            outputs = []
            for count in [4, 8, len(sizes), len(sizes) + 1, len(sizes_filling_gpu)]:
                values = [t.clone() for t in inputs[:count]]
                result = op(count, values)
                outputs.append(values if result is None else result)
            for output in outputs[:-1]:
                self.assertEqual(
                    output, outputs[-1][: len(output)], atol=0, rtol=0, msg=name
                )

    def test_foreach_elementwise_split_near_misses(self, device):
        chunk = 65536
        sm_count = torch.cuda.get_device_properties(device).multi_processor_count
        blocks_per_wave = sm_count * (
            torch.cuda.get_device_properties(device).max_threads_per_multi_processor
            // 512
        )

        def make_list(sizes, dtype=torch.float32):
            return [make_tensor((n,), dtype=dtype, device=device) for n in sizes]

        def make_offset_list(sizes):
            return [
                make_tensor((n + 1,), dtype=torch.float32, device=device)[1:]
                for n in sizes
            ]

        def clone_keeping_offset(tensor):
            offset = tensor.storage_offset()
            storage = torch.empty(
                offset + tensor.numel(), dtype=tensor.dtype, device=device
            )
            return storage[offset:].copy_(tensor)

        name_to_op_and_lists = {
            "offset views": (
                lambda x, y: torch._foreach_add_(x, y, alpha=0.5),
                [make_offset_list([chunk * 2, chunk + 4]) for _ in range(2)],
            ),
            "self aliased": (
                lambda x: torch._foreach_add_(x, x),
                [make_list([chunk * 2, chunk + 4])],
            ),
            "CPU scalar tensor": (
                lambda x: torch._foreach_mul_(x, torch.tensor(1.5)),
                [make_list([chunk * 2, chunk + 4])],
            ),
            "one tensor fewer than SMs": (
                lambda x, y: torch._foreach_add_(x, y),
                [make_list([8192] * (sm_count - 1)) for _ in range(2)],
            ),
            "depth 4 at 36 tensors": (
                torch._foreach_addcmul,
                [make_list([8192] * 36) for _ in range(3)],
            ),
            "depth 4 at 37 tensors": (
                torch._foreach_addcmul,
                [make_list([8192] * 37) for _ in range(3)],
            ),
            "largest split tensor, complex128": (
                lambda x: torch._foreach_mul_(x, 1.5 + 0.5j),
                [make_list([chunk * (sm_count - 1)], torch.complex128)],
            ),
        }
        for name, (op, lists) in name_to_op_and_lists.items():
            split_lists = [
                [clone_keeping_offset(t) for t in tensors] for tensors in lists
            ]
            whole_lists = [
                [clone_keeping_offset(t) for t in tensors]
                + [
                    make_tensor(
                        (chunk * blocks_per_wave,),
                        dtype=tensors[0].dtype,
                        device=device,
                    )
                ]
                for tensors in lists
            ]
            split_result = op(*split_lists)
            whole_result = op(*whole_lists)
            split_output = split_lists[0] if split_result is None else split_result
            whole_output = whole_lists[0] if whole_result is None else whole_result
            self.assertEqual(
                split_output,
                whole_output[: len(split_output)],
                atol=0,
                rtol=0,
                msg=name,
            )

    def test_foreach_mul_scalarlist_overflowing_scalar_of_empty_tensor(self, device):
        tensors = [torch.empty(0, device=device), torch.ones(8192, device=device)]
        torch._foreach_mul_(tensors, [1e300, 2.0])
        self.assertEqual(tensors[1], torch.full((8192,), 2.0, device=device))


instantiate_device_type_tests(TestForeachSplitCUDA, globals(), only_for="cuda")


class TestForeachPublicAPI(TestCase):
    hw_classification = HardwareClassification.GENERIC

    @parametrize("op", foreach_op_db, name_fn=lambda op: op.name)
    @skipIfTorchDynamo("torch.compile does not work with foreach torch function")
    def test_private_compatibility(self, op):
        seen = []

        class CaptureMode(torch.overrides.TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                seen.append(func)
                return "handled"

        def clone(t):
            return t.detach().clone() if torch.is_tensor(t) else t

        def kwargs_for_private(public_name, kwargs):
            private_kwargs = kwargs.copy()
            if public_name in ("addcdiv", "addcmul") and "value" in private_kwargs:
                value = private_kwargs["value"]
                if isinstance(value, (list, tuple)) or torch.is_tensor(value):
                    private_kwargs["scalars"] = private_kwargs.pop("value")
            return private_kwargs

        public_name = op.name.removeprefix("_foreach_")
        variants = (
            (
                public_name,
                getattr(torch.foreach, public_name, None),
                getattr(torch, op.name, None),
            ),
            (
                public_name + "_",
                getattr(torch.foreach, public_name + "_", None),
                getattr(torch, op.name + "_", None),
            ),
        )
        samples = tuple(
            op.sample_inputs(
                "cpu",
                torch.float32,
                num_input_tensors=[2],
                allow_higher_dtype_scalars=True,
            )
        )
        for name, public, private in variants:
            if public is None or private is None:
                self.assertIs(public, private)
                continue

            self.assertEqual(public.__name__, name)
            self.assertIn(name, torch.foreach.__all__)
            self.assertEqual(public.__module__, "torch.foreach")
            self.assertFalse(hasattr(torch, f"foreach_{name}"))

            # test __torch_function__ mode
            override_sample = samples[0].transform(clone)
            with CaptureMode():
                override_result = public(
                    override_sample.input,
                    *override_sample.args,
                    **override_sample.kwargs,
                )
            self.assertEqual(override_result, "handled")
            self.assertIs(seen[-1], public)

            for sample in samples:
                public_sample = sample.transform(clone)
                private_sample = sample.transform(clone)
                private_kwargs = kwargs_for_private(public_name, private_sample.kwargs)

                try:
                    public_result = public(
                        public_sample.input,
                        *public_sample.args,
                        **public_sample.kwargs,
                    )
                except Exception as public_error:
                    with self.assertRaises(type(public_error)) as private_error:
                        private(
                            private_sample.input,
                            *private_sample.args,
                            **private_kwargs,
                        )
                    self.assertEqual(str(public_error), str(private_error.exception))
                    continue

                private_result = private(
                    private_sample.input,
                    *private_sample.args,
                    **private_kwargs,
                )
                self.assertEqual(public_result, private_result)
                if public.__name__.endswith("_"):
                    self.assertIs(public_result, public_sample.input)
                    self.assertIs(private_result, private_sample.input)

    @parametrize("tensor_base", (False, True))
    def test_pow_scalar_self_private_compatibility(self, tensor_base):
        base = torch.tensor(2.0) if tensor_base else 2.0
        exponents = [torch.tensor(2.0), torch.tensor(3.0)]
        self.assertEqual(
            torch.foreach.pow(base, exponents), torch._foreach_pow(base, exponents)
        )

    @parametrize("name", ("addcmul", "addcdiv"))
    @parametrize("in_place", (False, True))
    def test_pointwise_packed_tensor_private_compatibility(self, name, in_place):
        suffix = "_" if in_place else ""
        public = getattr(torch.foreach, name + suffix)
        private = getattr(torch, f"_foreach_{name}{suffix}")
        public_inputs = [torch.tensor([1.0]), torch.tensor([2.0])]
        private_inputs = [tensor.clone() for tensor in public_inputs]
        tensor1 = [torch.tensor([3.0]), torch.tensor([4.0])]
        tensor2 = [torch.tensor([5.0]), torch.tensor([6.0])]
        values = torch.tensor([0.5, 1.5])

        public_result = public(public_inputs, tensor1, tensor2, value=values)
        private_result = private(private_inputs, tensor1, tensor2, values)

        self.assertEqual(public_result, private_result)
        if in_place:
            self.assertIs(public_result, public_inputs)
            # Private compatibility APIs do not return the original list or
            # tuple under torch.compile + we do not bother fixing them.
            if not torch.compiler.is_compiling():
                self.assertIs(private_result, private_inputs)

    def test_invalid_call_precedes_torch_function_override(self):
        seen = []

        class CaptureMode(torch.overrides.TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                seen.append(func)
                return "handled"

        inputs = [torch.ones(1)]
        with CaptureMode():
            with self.assertRaisesRegex(
                TypeError, r"add\(\) got an unexpected keyword argument 'unexpected'"
            ):
                torch.foreach.add(inputs, unexpected=1)
            with self.assertRaisesRegex(
                TypeError,
                r"pow\(\) got some positional-only arguments passed as keyword arguments: 'input, exponent'",
            ):
                torch.foreach.pow(input=inputs, exponent=2)
            with self.assertRaisesRegex(TypeError, "positional argument"):
                torch.foreach.clamp(inputs, -0.5, 1.0)
            with self.assertRaisesRegex(TypeError, "positional argument"):
                torch.foreach.clamp_(inputs, -0.5, 1.0)

        self.assertEqual(seen, [])

    @parametrize("in_place", (False, True))
    def test_add_shared_tensor_dispatch_requires_explicit_alpha(self, in_place):
        from torch.utils._python_dispatch import TorchDispatchMode

        seen = []

        class CaptureMode(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                seen.append(func)
                return func(*args, **(kwargs or {}))

        suffix = "_" if in_place else ""
        public = getattr(torch.foreach, "add" + suffix)
        op_packet = getattr(torch.ops.aten, "_foreach_add" + suffix)
        other = torch.tensor(1.0)

        # no user alpha = Scalar overload
        inputs = [torch.zeros(1)]
        with CaptureMode():
            result = public(inputs, other)

        if in_place:
            self.assertIs(result, inputs)
        self.assertEqual(result[0], torch.ones(1))
        self.assertIs(seen[-1], op_packet.Scalar)

        # yes user alpha = Tensor overload
        inputs = [torch.zeros(1)]
        seen.clear()
        with CaptureMode():
            result = public(inputs, other, alpha=1.0)

        if in_place:
            self.assertIs(result, inputs)
        self.assertEqual(result[0], torch.full((1,), 1.0))
        self.assertEqual(seen, [op_packet.Tensor])


instantiate_parametrized_tests(TestForeachPublicAPI)


_FOREACH_MM_SHAPES = [
    # (label, [(M, N, K)] * G)
    ("single_group", [(64, 64, 64)]),
    ("uniform_1024_G16", [(1024, 1024, 1024)] * 16),
    ("uniform_2048_G8", [(2048, 2048, 2048)] * 8),
    ("uniform_4096_G4", [(4096, 4096, 4096)] * 4),
    ("mixed_small", [(128, 64, 256), (256, 128, 512), (64, 32, 128)]),
    ("mixed_muon", [(1024, 1024, 1024), (1024, 1024, 2752), (1024, 2752, 1024)]),
    ("nonsquare", [(32, 64, 128), (64, 128, 32)]),
    # uniform K,N + variable M: exercises the _grouped_mm offs path (MoE pattern)
    ("uniform_kn_var_m", [(128, 64, 64), (256, 64, 64), (64, 64, 64)]),
]


class TestForeachMM(TestCase):
    """Generic `foreach.mm` tests."""

    hw_classification = HardwareClassification.GENERIC

    def test_foreach_mm_gradcheck(self):
        G = 4
        shapes = [(32, 32, 32)] * G
        A = [
            torch.randn(M, K, dtype=torch.float64, requires_grad=True)
            for M, _, K in shapes
        ]
        B = [
            torch.randn(K, N, dtype=torch.float64, requires_grad=True)
            for _, N, K in shapes
        ]

        def fn(*tensors):
            return torch.foreach.mm(list(tensors[:G]), list(tensors[G:]))

        gradcheck(fn, (*A, *B))


class _TestForeachMMHelper(TestCase):
    """Helper class for `foreach.mm` tests."""

    def _check(self, shapes, dtype, device):
        A = [torch.randn(M, K, dtype=dtype, device=device) for M, _, K in shapes]
        B = [torch.randn(K, N, dtype=dtype, device=device) for _, N, K in shapes]
        ref = [torch.mm(a, b) for a, b in zip(A, B)]
        out = torch.foreach.mm(A, B)
        self.assertEqual(len(out), len(ref))
        # Grouped GEMM backends may use different accumulation order than
        # torch.mm, so fp32 needs relaxed tolerances.
        kwargs = {"atol": 2e-4, "rtol": 2e-4} if dtype == torch.float32 else {}
        for i, (r, o) in enumerate(zip(ref, out)):
            self.assertEqual(
                o, r, msg=lambda msg: f"{msg}\nmismatch at group {i}", **kwargs
            )


class TestForeachMMDevice(_TestForeachMMHelper, TestCase):
    """`foreach.mm` tests for different devices."""

    hw_classification = HardwareClassification.ACCELERATOR

    @parametrize(
        "label,shapes",
        _FOREACH_MM_SHAPES,
        name_fn=lambda label, shapes: label,
    )
    @dtypes(torch.bfloat16, torch.float32)
    @dtypesIfCPU(torch.float32)
    def test_foreach_mm(self, device, dtype, label, shapes):
        self._check(shapes, dtype, device)


instantiate_device_type_tests(TestForeachMMDevice, globals(), allow_xpu=True)


class TestForeachMMCUDA(_TestForeachMMHelper, TestCase):
    """CUDA-specific tests for `foreach.mm`."""

    hw_classification = HardwareClassification.CUDA

    @parametrize(
        "label,a_dtype,b_dtype,K,expected",
        [
            ("mixed_bf16_fp32", torch.bfloat16, torch.float32, 16, False),
            ("mixed_fp32_bf16", torch.float32, torch.bfloat16, 16, False),
            ("fp32", torch.float32, torch.float32, 16, False),
            # bf16 eligible iff N,K are 16-byte aligned (K a multiple of 8)
            ("bf16_aligned", torch.bfloat16, torch.bfloat16, 16, True),
            ("bf16_unaligned", torch.bfloat16, torch.bfloat16, 4, False),
        ],
        name_fn=lambda label, *_: label,
    )
    def test_foreach_mm_can_use_nvmath_cublaslt_grouped_mm(
        self, label, a_dtype, b_dtype, K, expected
    ):
        from torch._native.ops.foreach_mm.impl import (
            _can_use_nvmath_cublaslt_grouped_mm,
        )

        A = [torch.randn(16, K, dtype=a_dtype) for _ in range(2)]
        B = [torch.randn(K, K, dtype=b_dtype) for _ in range(2)]
        self.assertEqual(_can_use_nvmath_cublaslt_grouped_mm(A, B), expected)

    # One case per _foreach_mm_route branch; reads only metadata, does not require GPU.
    @parametrize(
        "label,dtype,shapes,available,expected",
        [
            # bf16 aligned + nvmath available -> nvmath_cublaslt_grouped_mm
            (
                "nvmath_cublaslt",
                torch.bfloat16,
                [(16, 16, 16)] * 2,
                True,
                "nvmath_cublaslt_grouped_mm",
            ),
            # fp32 uniform aligned -> cutlass_grouped_mm (fp32 is never nvmath-eligible)
            (
                "cutlass_fp32",
                torch.float32,
                [(16, 16, 16)] * 2,
                False,
                "cutlass_grouped_mm",
            ),
            # bf16 uniform aligned, nvmath unavailable -> cutlass_grouped_mm
            (
                "cutlass_bf16",
                torch.bfloat16,
                [(16, 16, 16)] * 2,
                False,
                "cutlass_grouped_mm",
            ),
            # non-uniform K -> mm_loop
            (
                "mm_loop_nonuniform",
                torch.float32,
                [(16, 16, 16), (16, 16, 8)],
                False,
                "mm_loop",
            ),
            # uniform but >= 1024 groups -> mm_loop (group-count guard)
            (
                "mm_loop_group_limit",
                torch.float32,
                [(8, 8, 8)] * 1024,
                False,
                "mm_loop",
            ),
        ],
        name_fn=lambda label, *_: label,
    )
    def test_foreach_mm_route(self, label, dtype, shapes, available, expected):
        from torch._native.ops.foreach_mm import impl

        A = [torch.randn(M, K, dtype=dtype) for (M, N, K) in shapes]
        B = [torch.randn(K, N, dtype=dtype) for (M, N, K) in shapes]
        # the only mock is the nvmath availability probe
        with unittest.mock.patch.object(
            impl, "_check_nvmath_cublaslt", return_value=available
        ):
            self.assertEqual(impl._foreach_mm_route(A, B), expected)

    @unittest.skipIf(not PLATFORM_SUPPORTS_GROUPED_GEMM, "requires CUDA SM90+")
    @parametrize(
        "label,a_shape,b_shape,a_dtype,b_dtype",
        [
            # mixed A/B dtype, unsupported dtype, and zero-sized K/N each fall back
            # to fallback_loop_mm rather than a grouped kernel.
            ("mixed_bf16_fp32", (16, 16), (16, 16), torch.bfloat16, torch.float32),
            ("mixed_fp32_bf16", (16, 16), (16, 16), torch.float32, torch.bfloat16),
            ("unsupported_fp16", (16, 16), (16, 16), torch.float16, torch.float16),
            ("zero_K", (16, 0), (0, 16), torch.bfloat16, torch.bfloat16),
            ("zero_N", (16, 16), (16, 0), torch.bfloat16, torch.bfloat16),
        ],
        name_fn=lambda label, *_: label,
    )
    def test_foreach_mm_cond_rejects(self, label, a_shape, b_shape, a_dtype, b_dtype):
        from torch._native.ops.foreach_mm.impl import _foreach_mm_cond

        A = [torch.randn(*a_shape, dtype=a_dtype, device="cuda") for _ in range(2)]
        B = [torch.randn(*b_shape, dtype=b_dtype, device="cuda") for _ in range(2)]
        self.assertFalse(_foreach_mm_cond(A, B))

    @unittest.skipIf(not PLATFORM_SUPPORTS_GROUPED_GEMM, "requires CUDA SM90+")
    @parametrize(
        "label,shapes",
        [
            # Cases no grouped kernel takes: zero-sized K/N (cond -> fallback_loop_mm)
            # and >= 1024 groups (cutlass cap -> mm_loop).
            ("zero_K", [(16, 16, 0)] * 2),
            ("zero_N", [(16, 0, 16)] * 2),
            ("group_limit", [(8, 8, 8)] * 1024),
        ],
        name_fn=lambda label, shapes: label,
    )
    def test_foreach_mm_fallback_correctness(self, label, shapes):
        from torch._native.ops.foreach_mm import impl

        A = [
            torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
            for (M, N, K) in shapes
        ]
        B = [
            torch.randn(K, N, dtype=torch.bfloat16, device="cuda")
            for (M, N, K) in shapes
        ]
        ref = [torch.mm(a, b) for a, b in zip(A, B)]
        with unittest.mock.patch.object(
            impl, "_check_nvmath_cublaslt", return_value=False
        ):
            out = torch.foreach.mm(A, B)
        for o, r in zip(out, ref):
            self.assertEqual(o, r)

    @skipIfNoNvmath
    @unittest.skipIf(not PLATFORM_SUPPORTS_GROUPED_GEMM, "requires CUDA SM90+")
    @parametrize(
        "label,shapes",
        [
            # Large uniform
            ("large_uniform", [(4096, 4096, 4096)] * 8),
            # Non-square uniform (M is unaligned — ok for cublasLt)
            ("nonsquare_uniform", [(1000, 2048, 512)] * 8),
            # Mixed shapes — stresses per-group narrowing + max-padded buffer
            (
                "mixed_muon",
                [
                    (1024, 1024, 1024),
                    (1024, 1024, 2752),
                    (1024, 2752, 1024),
                    (512, 512, 512),
                ],
            ),
            # Many small groups
            ("many_groups", [(128, 128, 128)] * 64),
        ],
        name_fn=lambda label, shapes: label,
    )
    def test_foreach_mm_nvmath(self, label, shapes):
        from torch._native.ops.foreach_mm.impl import _check_nvmath_cublaslt

        if not _check_nvmath_cublaslt():
            self.skipTest(
                "cuBLASLt grouped GEMM unavailable (nvmath present but "
                "cublasLtGroupedMatrixLayoutCreate missing)"
            )
        self._check(shapes, torch.bfloat16, "cuda")


instantiate_parametrized_tests(TestForeachMMCUDA)


if __name__ == "__main__":
    run_tests()
