# Owner(s): ["module: inductor"]
import importlib
import os
import re
import sys

import torch
from torch._dynamo.utils import disable_cache_limit
from torch._inductor import config, metrics
from torch._inductor.codegen.triton import OpDtypeSupport
from torch._inductor.codegen.triton_utils import use_block_ptr_enabled
from torch._inductor.test_case import TestCase as InductorTestCase
from torch._inductor.utils import (
    is_triton_fp8_dtype_supported,
    run_and_get_code,
    run_and_get_triton_code,
    triton_type,
)
from torch.fx.operator_schemas import get_signature_for_torch_op
from torch.testing import FileCheck
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_methods_invocations import op_db
from torch.testing._internal.common_utils import parametrize
from torch.testing._internal.inductor_utils import GPU_TYPE, requires_gpu


# Make the helper files in test/ importable
pytorch_test_dir = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
sys.path.append(pytorch_test_dir)


importlib.import_module("functorch")
importlib.import_module("filelock")


from torch._inductor.lowering import lowerings
from torch.testing._internal.common_device_type import ops
from torch.testing._internal.inductor_utils import HAS_GPU


unique_pointwise_op_names = set()

for op in lowerings:
    if not isinstance(op, torch._ops.OpOverload):
        continue

    if torch.Tag.pointwise not in op.tags:
        continue

    if op._schema.is_mutable:
        continue

    op_name = (op.name().split("::")[-1]).split(".")[0]
    unique_pointwise_op_names.add(op_name)

pointwise_ops = [
    op
    for op in op_db
    if op.name in unique_pointwise_op_names and "reduction" not in op.variant_test_name
]


class TestCase(InductorTestCase):
    @parametrize("dtype", [torch.float16, torch.bfloat16])
    @config.patch("test_configs.runtime_triton_dtype_assert", True)
    def test_floor_divide_cast_arange(self, device, dtype):
        def fn():
            values = torch.arange(32, device=device).to(dtype)
            return torch.div(values, 2, rounding_mode="floor")

        result, code = run_and_get_code(torch.compile(fn, fullgraph=True))
        self.assertEqual(result, fn())
        self.assertNotIn(f".to({triton_type(dtype)})", "\n".join(code))

    @parametrize("dtype", [torch.float16, torch.bfloat16])
    @parametrize("emulate_precision_casts", [False, True])
    @config.patch("test_configs.runtime_triton_dtype_assert", True)
    def test_arange_precision_casts(self, device, dtype, emulate_precision_casts):
        start = int(2 / torch.finfo(dtype).eps)

        def fn(x):
            return torch.arange(start, start + 32, device=device).to(dtype) + x

        x = torch.full((32,), 2, dtype=dtype, device=device)
        eager = fn(x)
        values = torch.arange(start, start + 32, device=device, dtype=torch.float32)
        promoted = (values + x.float()).to(dtype)
        self.assertNotEqual(eager[3].item(), promoted[3].item())

        with config.patch(emulate_precision_casts=emulate_precision_casts):
            result = torch.compile(fn, fullgraph=True)(x)
        expected = eager if emulate_precision_casts else promoted
        self.assertEqual(result, expected, atol=0, rtol=0)

    @ops(
        pointwise_ops,
        allowed_dtypes=(
            torch.float32,
            torch.float64,
            torch.int32,
            torch.int64,
            torch.bool,
        ),
    )
    # @config.patch("triton.codegen_upcast_to_fp32", False) # TODO enable
    @config.patch("test_configs.runtime_triton_dtype_assert", True)
    @config.patch("test_configs.runtime_triton_shape_assert", True)
    @config.patch("test_configs.static_cpp_dtype_assert", True)
    @disable_cache_limit()
    def test_op_dtype_propagation(self, op, dtype):
        def run(op, args, kwargs):
            return op(*args, **kwargs)

        sample_inputs_itr = op.sample_inputs(GPU_TYPE, dtype, requires_grad=False)
        for sample_input in sample_inputs_itr:
            args = (sample_input.input,) + sample_input.args
            kwargs = sample_input.kwargs
            out = run(op.get_op(), args, kwargs)

            out_c = torch.compile(run, dynamic=True)(op.get_op(), args, kwargs)
            self.assertEqual(out, out_c)

    @requires_gpu()
    @parametrize("upcast_to_fp32", [False, True])
    @config.patch("triton.use_block_ptr", True)
    def test_codegen_upcast_to_fp32(self, upcast_to_fp32):
        @torch.compile
        def func(a, b, c, d):
            return a * b * c * d

        inps = (torch.rand((32, 32), device=GPU_TYPE, dtype=torch.float16),) * 4
        with config.patch("triton.codegen_upcast_to_fp32", upcast_to_fp32):
            func_opt = torch.compile(func, backend="inductor")
            code = run_and_get_triton_code(func_opt, *inps)
            fp32_cast_in_code = "to(tl.float32)" in code
            self.assertEqual(fp32_cast_in_code, upcast_to_fp32)

    @requires_gpu()
    @parametrize("input_shape", [(32, 32), (32, 128), (256, 32)])
    @parametrize("scan_func", [torch.cumsum, torch.cumprod])
    @parametrize("input_dtype", [torch.float16, torch.bfloat16])
    @config.patch("triton.use_block_ptr", True)
    def test_low_precision_scan(self, input_shape, scan_func, input_dtype):
        """A scan accumulates across its axis, so it widens like a reduction.

        The counterpart of `test_low_precision_reduction`: with
        `codegen_upcast_to_fp32` off, the combine must still run in fp32 or
        every partial result rounds at the input width.
        """

        @torch.compile
        def func(a, b, c, d):
            return scan_func(a * b * c * d, -1)

        inps = (torch.rand(input_shape, device=GPU_TYPE, dtype=input_dtype),) * 4
        with config.patch("triton.codegen_upcast_to_fp32", False):
            func_opt = torch._dynamo.optimize("inductor")(func)
            code = run_and_get_triton_code(func_opt, *inps)
            self.assertTrue(".to(tl.float32)" in code)
            self.assertEqual(func(*inps), func_opt(*inps))

    @requires_gpu()
    @parametrize("fp8_dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
    @config.patch("triton.use_block_ptr", True)
    def test_fp8_scan_upcasts_regardless_of_config(self, device, fp8_dtype):
        """fp8 scans widen even with `codegen_upcast_to_fp32` left enabled.

        `upcast_compute_type` only covers fp16/bf16, so fp8 reaches the
        combine at its input width unless the scan widens it explicitly, the
        way `reduction` already does.
        """

        if not is_triton_fp8_dtype_supported(fp8_dtype, device):
            self.skipTest(f"Triton does not support {fp8_dtype} on this device")

        @torch.compile
        def func(a):
            return torch.cumsum(a.to(torch.float32).to(fp8_dtype), -1)

        inp = torch.rand((32, 32), device=device, dtype=torch.float32)
        func_opt = torch._dynamo.optimize("inductor")(func)
        code = run_and_get_triton_code(func_opt, inp)
        self.assertTrue(".to(tl.float32)" in code)

    @requires_gpu()
    @parametrize("input_shape", [(32, 32), (32, 128), (256, 32)])
    @parametrize(
        "reduction_func",
        [
            torch.prod,
            torch.sum,
            torch.argmax,
            torch.argmin,
            torch.min,
            torch.max,
        ],
    )
    @parametrize("input_dtype", [torch.float16, torch.bfloat16])
    @config.patch("triton.use_block_ptr", True)
    def test_low_precision_reduction(self, input_shape, reduction_func, input_dtype):
        @torch.compile
        def func(a, b, c, d):
            return reduction_func(a * b * c * d)

        inps = (torch.rand(input_shape, device=GPU_TYPE, dtype=input_dtype),) * 4
        with config.patch("triton.codegen_upcast_to_fp32", False):
            func_opt = torch._dynamo.optimize("inductor")(func)
            code = run_and_get_triton_code(func_opt, *inps)
            self.assertTrue(".to(tl.float32)" in code)
            self.assertEqual(func(*inps), func_opt(*inps))

    @requires_gpu()
    @parametrize("upcast_to_fp32", [False, True])
    @parametrize("persistent", [False, True])
    @parametrize("input_dtype", [torch.float16, torch.bfloat16])
    def test_low_precision_reduction_result_reuse(
        self, input_dtype, persistent, upcast_to_fp32
    ):
        # The amax result feeds ops in the same kernel, so its tracked dtype
        # must match the dtype emitted after the post-reduction cast.
        def func(a, b):
            x = a * b
            peak = x.amax(dim=1, keepdim=True).abs()
            return (x - peak).sum(dim=1)

        rnumel = 512 if persistent else 4096
        a = torch.rand((32, rnumel), device=GPU_TYPE, dtype=input_dtype)
        b = torch.rand((32, rnumel), device=GPU_TYPE, dtype=input_dtype)
        with config.patch(
            {
                "split_reductions": False,
                "test_configs.runtime_triton_dtype_assert": True,
                "triton.codegen_upcast_to_fp32": upcast_to_fp32,
                "triton.persistent_reductions": persistent,
            }
        ):
            actual, code = run_and_get_code(torch.compile(func, fullgraph=True), a, b)

        self.assertEqual(func(a, b), actual)
        source = "\n".join(code)
        self.assertEqual("for r0_offset in" in source, not persistent)

    @requires_gpu()
    @parametrize("persistent", [False, True])
    @parametrize("reduction_name", ["min", "max", "argmin", "argmax"])
    @parametrize("input_dtype", [torch.float16, torch.bfloat16, torch.int32])
    def test_min_max_arg_reduction_dtypes(
        self, reduction_name, input_dtype, persistent
    ):
        def func(a, b):
            value = a / b if input_dtype.is_floating_point else a + b
            return getattr(torch, reduction_name)(value, dim=1)

        rnumel = 512 if persistent else 4096
        a = torch.zeros((4, rnumel), device=GPU_TYPE, dtype=input_dtype)
        a[:, -2] = -10
        a[:, -1] = 10
        b = torch.ones_like(a)
        with config.patch(
            {
                "test_configs.runtime_triton_dtype_assert": True,
                "triton.persistent_reductions": persistent,
            }
        ):
            actual, code = run_and_get_code(torch.compile(func, fullgraph=True), a, b)

        self.assertEqual(func(a, b), actual)
        source = "\n".join(code)
        if reduction_name.startswith("arg"):
            # Index results keep their index dtype; no post-reduction cast.
            self.assertNotRegex(source, r"(\w+) = \1\.to\(tl\.int\d+\)")
        if not input_dtype.is_floating_point:
            self.assertNotIn(".to(tl.float32)", source)

    def test_op_dtype_support(self):
        """
        Triton codegen upcasts values to float32 for certain ops.
        Check that those ops have accurate dtype information.
        """

        for op_name in [
            "rsqrt",
            "sqrt",
            "isnan",
            "floor",
            "ceil",
            "tan",
            "atan",
            "atanh",
            "sigmoid",
            "log2",
            "log10",
            "cosh",
            "sinh",
            "acosh",
            "asinh",
            "asin",
            "acos",
            "asinh",
            "erf",
            "lgamma",
            "sin",
            "cos",
            "exp",
            "expm1",
            "exp2",
            "abs",
            "hypot",
        ]:
            # These ops do not support float16 and bfloat16.
            supported_dtypes = OpDtypeSupport.supported_dtypes[op_name]
            self.assertNotIn(torch.float16, supported_dtypes)
            self.assertNotIn(torch.bfloat16, supported_dtypes)

            # These ops should support float32 and float64.
            self.assertIn(torch.float32, supported_dtypes)
            self.assertIn(torch.float64, supported_dtypes)

    @requires_gpu()
    @parametrize("op_name", OpDtypeSupport.supported_dtypes)
    @parametrize("load_upcast_to_fp32", [False, True])
    @parametrize("input_dtype", [torch.float16, torch.bfloat16])
    @config.patch("triton.use_block_ptr", True)
    def test_dtype_aware_codegen(self, op_name: str, load_upcast_to_fp32, input_dtype):
        """
        Test dtype aware codegen for some tl.math/libdevice calls.
        Operands should be upcast to float32, and the output should be downcast to float16.
        """

        # Check if the op's output should be upcasted/downcasted.
        supported_dtypes = OpDtypeSupport.supported_dtypes[op_name]
        convert_output = OpDtypeSupport.convert_outputs[op_name]
        self.assertNotIn(input_dtype, supported_dtypes)

        # Retrieve the corresponding torch op.
        torch_op_name = op_name.removeprefix("libdevice_")
        op = getattr(torch, torch_op_name)

        # Edge case: torch.round maps to libdevice.nearbyint.
        triton_op_name_overrides = {
            "default": {
                "round": "nearbyint",
                # torch.sqrt lowers to tl.sqrt_rn after switching away from libdevice.sqrt
                "sqrt": "sqrt_rn",
            },
        }
        if GPU_TYPE in triton_op_name_overrides:
            override = triton_op_name_overrides[GPU_TYPE].get(op_name)
        else:
            override = triton_op_name_overrides["default"].get(op_name)
        triton_op_name = override if override is not None else torch_op_name

        # Get the number of args for the op.
        # Take the minimum over all signatures to isolate required args.
        signatures = get_signature_for_torch_op(op)
        num_args = min(len(signature.parameters) for signature in signatures)

        # Test codegen and check for casts.
        inps = (torch.rand((32, 32), device=GPU_TYPE, dtype=input_dtype),) * num_args
        tl_dtype_str = str(input_dtype).replace("torch", "tl")
        with config.patch("triton.codegen_upcast_to_fp32", load_upcast_to_fp32):
            compiled = torch.compile(op, backend="inductor")
            code = run_and_get_triton_code(compiled, *inps)

            if op_name == "atan" and GPU_TYPE == "cuda" and not torch.version.hip:
                self.assertIn("rcp.approx.ftz.f32", code)
                separate_upcast = (
                    re.search(r"tmp\d+ = tmp\d+\.to\(tl\.float32\)", code) is not None
                )
                self.assertNotEqual(separate_upcast, load_upcast_to_fp32)
                # The atan output downcast shows up as an explicit
                # `.to(<low prec>)` on the block-pointer path (always) and on the
                # default masked path whenever the op-local upcast is used
                # (codegen_upcast_to_fp32=False). With a global load upcast on the
                # default path the store narrows implicitly, so no explicit cast
                # is emitted -- mirroring the assertNotEqual(..., load_upcast...)
                # check on the general path below.
                if convert_output and (
                    use_block_ptr_enabled() or not load_upcast_to_fp32
                ):
                    self.assertIn(f".to({tl_dtype_str})", code)
                return

            # Search the code with a regex.
            # Example code: libdevice.floor(tmp3.to(tl.float32)).to(tl.float16)
            output_cast = rf"\.to\({tl_dtype_str}\)" if convert_output else ""
            pattern = rf"{triton_op_name}\(.*\.to\(tl\.float32\)\){output_cast}"
            cast_in_code = re.search(pattern, code, re.MULTILINE) is not None
            self.assertNotEqual(cast_in_code, load_upcast_to_fp32)

    @config.patch("triton.codegen_upcast_to_fp32", False)
    def test_binary_math_mixed_precision(self):
        """
        Test a binary math operator where only one input needs to be upcast.
        """
        # Create inputs of different dtypes.
        inputs = [
            torch.randn(8, device=GPU_TYPE, dtype=dtype)
            for dtype in (torch.float16, torch.float32)
        ]

        func = torch.hypot
        compiled = torch.compile(backend="inductor")(func)
        result, (code,) = run_and_get_code(compiled, *inputs)

        # Check accuracy.
        ref = func(*inputs)
        self.assertTrue(torch.allclose(ref, result))

        # Check for exactly one upcast.
        num_upcasts = code.count(".to(tl.float32)")
        self.assertEqual(num_upcasts, 1)

        # There should be no downcast, since the input is promoted to float32.
        self.assertNotIn(".to(tl.float16)", code)

    @config.patch("test_configs.static_cpp_dtype_assert", True)
    @config.patch("test_configs.runtime_triton_dtype_assert", True)
    @config.patch("test_configs.runtime_triton_shape_assert", True)
    @config.patch("triton.codegen_upcast_to_fp32", False)
    def test_downcast_div_mod(self):
        def fn(x, y):
            return x % y, x / y

        x, y = (torch.rand([8], dtype=torch.float16, device=GPU_TYPE) for _ in range(2))

        out, code = run_and_get_code(torch.compile(fn), x, y)

        FileCheck().check("static_assert").check_same(".dtype").run(code[0])
        self.assertEqual(fn(x, y), out)

    @config.patch("test_configs.static_cpp_dtype_assert", True)
    @config.patch("test_configs.runtime_triton_dtype_assert", True)
    @config.patch("test_configs.runtime_triton_shape_assert", True)
    def test_constant(self):
        def fn():
            return (torch.full((2, 3), 3.1416, device=GPU_TYPE, dtype=torch.float16),)

        out, code = run_and_get_code(torch.compile(fn))
        FileCheck().check("static_assert").check_same(".dtype").run(code[0])
        self.assertEqual(fn(), out)

    @config.patch("test_configs.runtime_triton_dtype_assert", True)
    @config.patch("test_configs.runtime_triton_shape_assert", True)
    @config.patch("test_configs.static_cpp_dtype_assert", True)
    @config.patch("triton.persistent_reductions", False)
    def test_any(self):
        def fn(x):
            return torch.any(x)

        x = torch.rand([40], device=GPU_TYPE).to(torch.bool)
        out, code = run_and_get_code(torch.compile(fn), x)
        self.assertEqual(fn(x), out)

    @config.patch("test_configs.runtime_triton_dtype_assert", True)
    @config.patch("test_configs.runtime_triton_shape_assert", True)
    @config.patch("test_configs.static_cpp_dtype_assert", True)
    def test_assoc_scan(self):
        from torch._higher_order_ops.associative_scan import associative_scan

        x = torch.randn(10, device=GPU_TYPE)
        # dtype check correctly
        associative_scan(
            lambda acc, curr: acc + torch.abs(curr), x, dim=-1, combine_mode="pointwise"
        )

    @parametrize("upcast_to_fp32", (False, True))
    @parametrize("dtype", (torch.float16, torch.bfloat16))
    def test_upcast_rank_0_cpu(self, dtype: torch.dtype, upcast_to_fp32: bool):
        """
        Test whether we implicitly upcast CPU tensors of rank 0 to float32.
        """

        # Test broadcasting a rank-0 CPU tensor to rank 1.
        x = torch.randn(1, dtype=dtype, device="cpu")[0]
        y = torch.randn(8, dtype=dtype, device=GPU_TYPE)
        self.assertEqual(len(x.shape), 0)
        self.assertEqual(len(y.shape), 1)
        inps = (x, y)
        func = torch.add

        with config.patch("triton.codegen_upcast_to_fp32", upcast_to_fp32):
            compiled = torch.compile(func)
            result, (code,) = run_and_get_code(compiled, *inps)

        # Check numerics.
        ref = func(*inps)
        self.assertTrue(torch.allclose(result, ref))

        # Inductor upcasts CPU arguments of rank 0 to float32. Check for a downcast to
        # the original dtype.
        num_downcasts = code.count(f".to({triton_type(dtype)})")
        self.assertEqual(num_downcasts, 0 if upcast_to_fp32 else 1)

    @requires_gpu()
    @torch._dynamo.config.patch("capture_scalar_outputs", True)
    @torch._inductor.config.patch("_use_fp64_for_unbacked_floats", True)
    def test_unbacked_float_uses_fp64_signature(self):
        """
        Test that unbacked float scalars from .item() use fp64 in kernel signature
        and are cast down to fp32 when used with fp32 tensors.

        This verifies the fix for precision loss when Python floats or unbacked
        float symbols were hardcoded to fp32 in Triton kernel signatures.
        """

        def fn(inputs, scalar_tensor):
            # .item() creates an unbacked float symbol that becomes a kernel arg
            val = scalar_tensor.item()
            return torch._foreach_mul(inputs, val)

        inputs = [torch.randn(8, device=GPU_TYPE, dtype=torch.float32)]
        scalar = torch.tensor(
            0.333333333333333333, device=GPU_TYPE, dtype=torch.float64
        )

        compiled = torch.compile(fn, fullgraph=True)
        code = run_and_get_triton_code(compiled, inputs, scalar)

        # The unbacked float should be passed as fp64 ('ks0': 'fp64' in signature)
        # and cast down to fp32 for use with the fp32 tensor
        self.assertIn("'ks0': 'fp64'", code)
        self.assertIn(".to(tl.float32)", code)

    @requires_gpu()
    @config.patch("test_configs.runtime_triton_dtype_assert", True)
    @config.patch("test_configs.runtime_triton_shape_assert", True)
    def test_index_expr_ks_arg_dtype_int(self):
        """
        Unbounded ks* kernel args stay int64 in the Triton signature (per
        _decide_tl_dtype), even when the kernel's index_dtype is int32.
        Verify that index_expr emits an explicit final cast to index_dtype.
        """

        def fn(a, b, alpha):
            return torch.add(a, b, alpha=alpha)

        a = torch.randint(0, 10, (5, 5), device=GPU_TYPE, dtype=torch.int32)
        b = torch.randint(0, 10, (5, 5), device=GPU_TYPE, dtype=torch.int32)

        compiled = torch.compile(fn, dynamic=True)
        result, codes = run_and_get_code(compiled, a, b, 2)
        code = "\n".join(codes)
        self.assertEqual(result, torch.add(a, b, alpha=2))
        self.assertIn("'ks0': 'i64'", code)
        self.assertIn(".to(tl.int32)", code)

    def _compile_and_check_ks_code(self, fn, *args, expected_snippets):
        torch._dynamo.reset()
        out, codes = run_and_get_code(torch.compile(fn, fullgraph=True), *args)
        self.assertEqual(out, fn(*args))
        code = "\n".join(codes)
        for snippet in expected_snippets:
            self.assertIn(snippet, code)
        return code

    @requires_gpu()
    @config.patch("test_configs.runtime_triton_dtype_assert", True)
    @config.patch("test_configs.runtime_triton_shape_assert", True)
    def test_bounded_ks_arg_uses_int32(self):
        """Bounded ks* args stay int32 when all kernel sub-expressions fit in int32."""

        def fn_bounded(x):
            torch._check(x.size(1) <= 8)
            return (x * 2).sum(dim=1)

        x = torch.randn(1024, 4, 64, device=GPU_TYPE)
        torch._dynamo.mark_dynamic(x, 1)
        self._compile_and_check_ks_code(
            fn_bounded, x, expected_snippets=("'ks0': 'i32'",)
        )

        # repeat and step slices index with precomputed sizes (ps*), which the
        # host computes from x.size(1).
        def fn_repeat(x):
            torch._check(x.size(1) <= 8)
            return x.repeat(1, 3)

        def fn_step_slice(x):
            torch._check(x.size(1) <= 8)
            return x[:, ::2] * 2

        for fn in (fn_repeat, fn_step_slice):
            x = torch.randn(1024, 6, device=GPU_TYPE)
            torch._dynamo.mark_dynamic(x, 1)
            self._compile_and_check_ks_code(
                fn,
                x,
                expected_snippets=("ps0 = ", "'ks0': 'i32'", "'ks1': 'i32'"),
            )

    @requires_gpu()
    @config.patch("test_configs.runtime_triton_dtype_assert", True)
    @config.patch("test_configs.runtime_triton_shape_assert", True)
    def test_bounded_ks_arg_two_dims_mean(self):
        """Two bounded dynamic dims multiplied in mean stay int32 only when product fits."""

        def fn_small(x):
            torch._check(x.size(1) <= 8)
            torch._check(x.size(2) <= 8)
            return x.mean(dim=(1, 2))

        x = torch.randn(16, 4, 6, device=GPU_TYPE)
        torch._dynamo.mark_dynamic(x, 1)
        torch._dynamo.mark_dynamic(x, 2)
        self._compile_and_check_ks_code(
            fn_small, x, expected_snippets=("'ks0': 'i32'", "'ks1': 'i32'")
        )

    @requires_gpu()
    @config.patch("test_configs.runtime_triton_dtype_assert", True)
    @config.patch("test_configs.runtime_triton_shape_assert", True)
    def test_unbounded_and_large_ks_arg_stay_int64(self):
        """Unbounded or potentially-overflowing ks* dims stay int64."""
        x = torch.randn(1024, 4, 64, device=GPU_TYPE)
        torch._dynamo.mark_dynamic(x, 1)
        self._compile_and_check_ks_code(
            lambda tensor: (tensor * 2).sum(dim=1),
            x,
            expected_snippets=("'ks0': 'i64'",),
        )

        def fn_too_large(tensor):
            torch._check(tensor.size(1) <= 100000)
            return (tensor * 2).sum(dim=1)

        self._compile_and_check_ks_code(
            fn_too_large, x, expected_snippets=("'ks0': 'i64'",)
        )

    @requires_gpu()
    @config.patch("test_configs.runtime_triton_dtype_assert", True)
    @config.patch("test_configs.runtime_triton_shape_assert", True)
    def test_bounded_ks_arg_mixed_floordiv_overflow_stays_int64(self):
        """Mixed FloorDiv numerator overflow keeps ks0 in int64; a tighter bound uses int32."""

        def fn_overflow(tensor):
            length = tensor.size(0)
            torch._check(length <= 30000)
            return (
                torch.arange(length, device=tensor.device, dtype=torch.int64)
                + length * 100000
            ) // 7

        def fn_safe(tensor):
            length = tensor.size(0)
            torch._check(length <= 20000)
            return (
                torch.arange(length, device=tensor.device, dtype=torch.int64)
                + length * 100000
            ) // 7

        for fn, size, expected_sig in (
            (fn_overflow, 25000, "'ks0': 'i64'"),
            (fn_safe, 10000, "'ks0': 'i32'"),
        ):
            tensor = torch.empty(size, device=GPU_TYPE, dtype=torch.int64)
            torch._dynamo.mark_dynamic(tensor, 0)
            self._compile_and_check_ks_code(
                fn, tensor, expected_snippets=(expected_sig,)
            )

    @requires_gpu()
    @config.patch("test_configs.runtime_triton_dtype_assert", True)
    @config.patch("test_configs.runtime_triton_shape_assert", True)
    def test_bounded_ks_arg_mod_overflow_stays_int64(self):
        """Modulo dividend overflow keeps ks0 in int64 even when the remainder fits int32."""

        def fn_overflow(tensor):
            dim = tensor.size(1)
            torch._check(dim <= 8)
            return tensor.sum(dim=1, dtype=torch.int64) + (dim * 1_000_000_000) % 7

        def fn_safe(tensor):
            dim = tensor.size(1)
            torch._check(dim <= 8)
            return tensor.sum(dim=1, dtype=torch.int64) + (dim * 100) % 7

        for fn, expected_sig in (
            (fn_overflow, "'ks0': 'i64'"),
            (fn_safe, "'ks0': 'i32'"),
        ):
            int_input = torch.ones(16, 4, 8, device=GPU_TYPE, dtype=torch.int64)
            torch._dynamo.mark_dynamic(int_input, 1)
            self._compile_and_check_ks_code(
                fn, int_input, expected_snippets=(expected_sig,)
            )

    @requires_gpu()
    @torch._dynamo.config.patch("capture_scalar_outputs", True)
    @config.patch("test_configs.runtime_triton_dtype_assert", True)
    @config.patch("test_configs.runtime_triton_shape_assert", True)
    def test_bounded_ks_arg_unbacked_literal_overflow_stays_int64(self):
        """Unbacked FloorDiv with a >int32 literal stays int64; a small literal uses int32."""

        def fn_overflow(x, scalar_tensor):
            unbacked = scalar_tensor.item()
            torch._check(unbacked >= 0)
            torch._check(unbacked <= 8)
            return x + (unbacked * 3_000_000_001) // 4_000_000_000

        def fn_safe(x, scalar_tensor):
            unbacked = scalar_tensor.item()
            torch._check(unbacked >= 0)
            torch._check(unbacked <= 8)
            return x + (unbacked * 1000) // 7

        for fn, expected_sig in (
            (fn_overflow, "'ks0': 'i64'"),
            (fn_safe, "'ks0': 'i32'"),
        ):
            x = torch.ones(64, device=GPU_TYPE, dtype=torch.int64)
            scalar_tensor = torch.tensor(4, device=GPU_TYPE, dtype=torch.int64)
            self._compile_and_check_ks_code(
                fn, x, scalar_tensor, expected_snippets=(expected_sig,)
            )

    @requires_gpu()
    @config.patch("triton.force_cooperative_reductions", True)
    @config.patch("test_configs.runtime_triton_dtype_assert", True)
    @config.patch("test_configs.runtime_triton_shape_assert", True)
    def test_bounded_ks_arg_cooperative_workspace_overflow_stays_int64(self):
        """Cooperative reduction workspace byte offset overflow keeps ks0 in int64,
        while a small-bound twin gets int32."""

        def fn_overflow(x):
            torch._check(x.size(0) <= 16_000_000)
            return x.sum(1), x.amax(1)

        def fn_small(x):
            torch._check(x.size(0) <= 1000)
            return x.sum(1), x.amax(1)

        for fn, expected_sig in (
            (fn_overflow, "'ks0': 'i64'"),
            (fn_small, "'ks0': 'i32'"),
        ):
            x = torch.randn(32, 128, device=GPU_TYPE)
            torch._dynamo.mark_dynamic(x, 0)
            self._compile_and_check_ks_code(fn, x, expected_snippets=(expected_sig,))

    @requires_gpu()
    @config.patch("test_configs.runtime_triton_dtype_assert", True)
    @config.patch("test_configs.runtime_triton_shape_assert", True)
    def test_bounded_ks_arg_bucketize_size_plus_two(self):
        """bucketize_binary_search adds 2 to the boundaries size in the ks0 dtype,
        so ks0 is int32 only if size + 2 fits."""

        # At size <= 2**31 - 2, size fits in int32, but size + 2 overflows.
        def fn_int32_overflow_plus_two(boundaries, values):
            torch._check(boundaries.size(0) <= 2**31 - 2)
            return torch.searchsorted(boundaries, values)

        def fn_bounded(boundaries, values):
            torch._check(boundaries.size(0) <= 2**31 - 3)
            return torch.searchsorted(boundaries, values)

        for fn, expected_sig in (
            (fn_int32_overflow_plus_two, "'ks0': 'i64'"),
            (fn_bounded, "'ks0': 'i32'"),
        ):
            boundaries = torch.arange(1000, device=GPU_TYPE)
            values = torch.tensor([-1, 0, 500, 999, 1000], device=GPU_TYPE)
            torch._dynamo.mark_dynamic(boundaries, 0)
            self._compile_and_check_ks_code(
                fn, boundaries, values, expected_snippets=(expected_sig,)
            )

    @requires_gpu()
    @config.patch({"combo_kernels": True, "benchmark_combo_kernel": False})
    @config.patch("test_configs.runtime_triton_dtype_assert", True)
    @config.patch("test_configs.runtime_triton_shape_assert", True)
    def test_bounded_ks_arg_combo_kernel(self):
        """Combo kernels keep ks* args int32 only if every sub-kernel proves it safe."""

        def fn_both_fit(x, y):
            torch._check(x.size(1) <= 8)
            torch._check(y.size(1) <= 8)
            return (x * 2).sum(1), (y * 3).sum(1)

        # 1_000_000_000 * y.size(1) overflows int32 in the second sub-kernel only.
        def fn_one_overflows(x, y):
            torch._check(x.size(1) <= 8)
            torch._check(y.size(1) <= 8)
            return (x * 2).sum(1), y.sum(1) + (y.size(1) * 1_000_000_000) % 7

        for fn, expected_sig in (
            (fn_both_fit, "'ks0': 'i32'"),
            (fn_one_overflows, "'ks0': 'i64'"),
        ):
            metrics.reset()
            x = torch.randn(256, 4, 64, device=GPU_TYPE)
            y = torch.randn(512, 4, 32, device=GPU_TYPE)
            torch._dynamo.mark_dynamic(x, 1)
            torch._dynamo.mark_dynamic(y, 1)
            self._compile_and_check_ks_code(fn, x, y, expected_snippets=(expected_sig,))
            self.assertEqual(metrics.generated_kernel_count, 1)

    def test_bounded_ks_arg_sympy_edge_cases_and_rename_indexing(self):
        """Unit test _can_use_32bit_ks_args and rename_indexing on SymPy edge cases."""
        import types

        import sympy

        from torch._inductor.codegen.common import Kernel, SizeArg
        from torch._inductor.codegen.triton import TritonKernel
        from torch._inductor.sizevars import SizeVarAllocator
        from torch._inductor.virtualized import V
        from torch.fx.experimental.symbolic_shapes import ShapeEnv
        from torch.utils._ordered_set import OrderedSet
        from torch.utils._sympy.symbol import make_symbol, SymT
        from torch.utils._sympy.value_ranges import ValueRanges

        s0 = make_symbol(SymT.SIZE, 0)
        s1 = make_symbol(SymT.SIZE, 1)
        x1 = make_symbol(SymT.INDEX, 1)
        indeterminate_sym = sympy.Symbol("s_unknown")  # is_integer is None

        shape_env = ShapeEnv()
        shape_env.var_to_range[s0] = ValueRanges(1, 8)
        shape_env.var_to_range[indeterminate_sym] = ValueRanges(1, 2**40)
        sizevars = SizeVarAllocator(shape_env)
        sizevars.replacements[s1] = s0 + 1

        fake_graph = types.SimpleNamespace(sizevars=sizevars)

        class _FakeArgs:
            def __init__(self):
                self._map: dict[sympy.Symbol, sympy.Symbol] = {}

            def size(self, sym: sympy.Symbol) -> sympy.Symbol:
                if sym not in self._map:
                    self._map[sym] = sympy.Symbol(f"ks{len(self._map)}")
                return self._map[sym]

        class _StubTritonKernel(TritonKernel):
            uses_tma = False

            def _access_underlying_dtype_unsafe(self):
                return torch.int32

        def _make_kernel():
            kernel = object.__new__(_StubTritonKernel)
            kernel._symbolic_size_exprs = OrderedSet()
            kernel._ks_fit_int32_proven = False
            kernel.range_trees = []
            kernel.range_tree_nodes = {}
            kernel.args = _FakeArgs()
            kernel.features = types.SimpleNamespace(
                _index_dtype_numel=lambda: sympy.Integer(1),
                _index_dtype_buffers=list,
            )
            return kernel

        with V.set_graph_handler(fake_graph):
            # 1. Indeterminate is_integer (None) ks* arg is checked, not skipped.
            kernel = _make_kernel()
            self.assertFalse(
                kernel._can_use_32bit_ks_args(
                    [SizeArg("ks0", s0), SizeArg("ks1", indeterminate_sym)]
                )
            )

            # 2. Non-integer SizeArgs (sympy.Float(0.0), float, bool) are excluded,
            # while Python int SizeArg is accepted without AttributeError.
            self.assertFalse(
                kernel._can_use_32bit_ks_args([SizeArg("ks0", sympy.Float(0.0))])
            )
            self.assertFalse(kernel._can_use_32bit_ks_args([SizeArg("ks0", 1.5)]))
            self.assertFalse(kernel._can_use_32bit_ks_args([SizeArg("ks0", True)]))
            self.assertTrue(kernel._can_use_32bit_ks_args([SizeArg("ks0", 4)]))

            # 3. nan, zoo, oo, and complex I return False instead of crashing.
            for bad_expr in (
                sympy.nan + s0,
                sympy.zoo + s0,
                sympy.I * s0,
                sympy.sqrt(-s0),
                1 / (s0 - 4),
            ):
                kernel = _make_kernel()
                kernel._symbolic_size_exprs.add(bad_expr)
                self.assertFalse(kernel._can_use_32bit_ks_args([SizeArg("ks0", s0)]))

            # 4. rename_indexing simplifies once (matching Kernel.rename_indexing)
            # when replacements map a symbol to a sum, and records that exact expr.
            kernel = _make_kernel()
            base_kernel = _make_kernel()
            got = kernel.rename_indexing(s1 * x1)
            expected = Kernel.rename_indexing(base_kernel, s1 * x1)
            self.assertEqual(got, expected)
            self.assertEqual(got, x1 * (sympy.Symbol("ks0") + 1))
            self.assertIn(x1 * (s0 + 1), kernel._symbolic_size_exprs)

            # 5. Freezing _ks_fit_int32_proven rejects late unseen size expressions.
            kernel._ks_fit_int32_proven = True
            kernel._record_symbolic_size_expr(x1 * (s0 + 1))  # already recorded: ok
            with self.assertRaisesRegex(RuntimeError, "after the int32 proof"):
                kernel._record_symbolic_size_expr(s0 + 123)

    @requires_gpu()
    @config.patch("test_configs.runtime_triton_dtype_assert", True)
    @config.patch("test_configs.runtime_triton_shape_assert", True)
    def test_index_expr_ks_arg_dtype_float(self):
        """
        When a symbolic scalar is used in a float context (e.g. math.sqrt of
        a tensor size), index_expr emits an explicit final cast to the
        requested float dtype.
        """
        import math

        @torch.compile(dynamic=True)
        def fn(a, b):
            r = 1 / math.sqrt(a.size(1))
            return torch.bmm(a, b) / r

        a = torch.randn(2, 4, 4, device=GPU_TYPE)
        b = torch.randn(2, 4, 4, device=GPU_TYPE)
        result, codes = run_and_get_code(fn, a, b)
        code = "\n".join(codes)
        expected = torch.bmm(a, b) / (1 / math.sqrt(a.size(1)))
        self.assertTrue(torch.allclose(result, expected))
        self.assertIn(".to(tl.float32)", code)

    @requires_gpu()
    @torch._dynamo.config.patch("capture_scalar_outputs", True)
    @config.patch("test_configs.runtime_triton_dtype_assert", True)
    @config.patch("test_configs.runtime_triton_shape_assert", True)
    def test_randint_symbolic_bounds_use_value_expr(self):
        @torch.compile(fullgraph=True)
        def fn(high):
            return torch.randint(2**32, high.item(), (5, 5), device=GPU_TYPE)

        high = torch.tensor(2**40, device=GPU_TYPE, dtype=torch.int64)
        result, codes = run_and_get_code(fn, high)
        code = "\n".join(codes)
        self.assertEqual(result.dtype, torch.int64)
        self.assertGreaterEqual(result.min().item(), 2**32)
        self.assertLess(result.max().item(), 2**40)
        self.assertIn("triton_helpers.randint64", code)
        self.assertIn(".to(tl.int64)", code)

    @requires_gpu()
    @parametrize("dynamic", [True, False])
    @torch._dynamo.config.patch("capture_scalar_outputs", True)
    def test_int64_symint_not_downcast_to_int32_index_expr(self, dynamic):
        def fn(x, hi):
            h = hi.item()
            torch._check(h >= 0)
            torch._check(h > 2**31)
            return torch.randint(
                0, h, (x.shape[0],), device=x.device, dtype=torch.int64
            )

        x = torch.zeros(4, device=GPU_TYPE)
        hi = torch.tensor(2**31 + 1234, device=GPU_TYPE, dtype=torch.int64)
        cfn = torch.compile(fn, dynamic=dynamic, fullgraph=True)
        got, codes = run_and_get_code(cfn, x, hi)
        code = "\n".join(codes)
        self.assertTrue(bool((got >= 0).all()))
        self.assertTrue(bool((got < hi.item()).all()))
        self.assertIn("'ks1': 'i64'", code)
        self.assertIn("triton_helpers.randint64", code)
        self.assertIn(".to(tl.int64)", code)


instantiate_device_type_tests(
    TestCase, globals(), only_for=("cuda", "xpu"), allow_xpu=True
)

if __name__ == "__main__":
    from torch._inductor.test_case import run_tests

    if HAS_GPU:
        run_tests(needs="filelock")
