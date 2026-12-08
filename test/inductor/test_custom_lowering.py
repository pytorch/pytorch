# Owner(s): ["module: inductor"]

from functools import partial
from unittest import mock, skipIf

import torch
from torch._inductor import config
from torch._inductor.codegen.common import (
    BackendFeature,
    custom_backend_codegen_configs,
    custom_backend_passes,
    device_codegens,
    has_backend_feature,
    init_backend_registration,
    register_backend_for_device,
)
from torch._inductor.codegen.cpp import CppScheduling
from torch._inductor.ir import Pointwise
from torch._inductor.lowering import make_fallback, make_pointwise, register_lowering
from torch._inductor.test_case import TestCase as InductorTestCase
from torch._inductor.utils import get_code, run_and_get_code
from torch._inductor.virtualized import ops
from torch.testing._internal.common_device_type import (
    dtypes,
    instantiate_device_type_tests,
)
from torch.testing._internal.common_utils import parametrize, skipIfRocm
from torch.testing._internal.inductor_utils import (
    GPU_TYPE,
    HAS_CPU,
    HAS_GPU,
    requires_gpu,
)
from torch.utils._ordered_set import OrderedSet


# Intel GPU Triton takes vISA inline asm. vISA has no tanh, so use
# tanh(x) = 1 - 2 / (2^(2 * log2(e) * x) + 1). The subgroup size (32) must match
# the Triton threads_per_warp.
if GPU_TYPE == "xpu":
    TANH_APPROX_ASM = (
        "mul (M1_NM, 32) $0(0,0)<1> $1(0,0)<1;1,0> 0x4038AA3B:f\n"
        "exp (M1_NM, 32) $0(0,0)<1> $0(0,0)<1;1,0>\n"
        "add (M1_NM, 32) $0(0,0)<1> $0(0,0)<1;1,0> 0x3F800000:f\n"
        "inv (M1_NM, 32) $0(0,0)<1> $0(0,0)<1;1,0>\n"
        "mad (M1_NM, 32) $0(0,0)<1> $0(0,0)<1;1,0> 0xC0000000:f 0x3F800000:f"
    )
else:
    TANH_APPROX_ASM = "tanh.approx.f32 $0, $1;"


def _has_aten_fallback_call(code: list[str], op_name: str) -> bool:
    return any(
        op_name in line and not line.lstrip().startswith("#")
        for generated_code in code
        for line in generated_code.splitlines()
    )


def _padding_name(*values: object) -> str:
    # Name a test case by its padding, the last parametrized value (device-type
    # tests already append the dtype), e.g. -128.9 -> "neg128_9".
    return str(values[-1]).replace("-", "neg").replace(".", "_")


# These tests check issues for lowerings that aren't in the main pytorch repo
class TestCustomLowering(InductorTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.test_inductor_ops = torch.library.Library(  # noqa: SCOPED_LIBRARY
            "test_inductor_ops", "DEF"
        )
        cls.device_list = ["Meta", "CUDA", "XPU"]
        for device in cls.device_list:
            setattr(
                cls,
                "impl_" + device.lower(),
                torch.library.Library(  # noqa: SCOPED_LIBRARY
                    "test_inductor_ops", "IMPL", device
                ),
            )
        cls._register_jagged_to_padded_dense()
        cls._register_asm_op()

    @classmethod
    def tearDown(cls):
        super().tearDownClass()

    @classmethod
    def _register_jagged_to_padded_dense(cls):
        # Approximation of fbgemm.jagged_to_padded_dense_forward
        cls.test_inductor_ops.define(
            "jagged_to_padded_dense(Tensor input, Tensor offsets, SymInt max_seq_len, Scalar pad_value) -> Tensor"
        )

        def j2pd_meta(inp, offsets, max_seq_len, pad_value):
            return torch.empty(
                (offsets.shape[0] - 1, max_seq_len, inp.shape[1]),
                device=inp.device,
                dtype=inp.dtype,
            )

        def j2pd_gpu(inp, offsets, max_seq_len, pad_value):
            res = torch.full(
                (offsets.shape[0] - 1, max_seq_len, inp.shape[1]),
                pad_value,
                device=inp.device,
                dtype=inp.dtype,
            )
            for b in range(offsets.shape[0] - 1):
                for r in range(offsets[b + 1] - offsets[b]):
                    res[b][r] = inp[offsets[b] + r]
            return res

        def j2pd_lowering(inp, offsets, max_seq_len, pad_value):
            offsets_loader = offsets.make_loader()
            inp_loader = inp.make_loader()
            jagged_len = inp.get_size()[0]
            offsets_dtype = offsets.get_dtype()

            def inner_fn(index):
                batch_idx, seq_idx, emb_idx = index

                begin_idx = ops.indirect_indexing(
                    offsets_loader([batch_idx]),
                    jagged_len + 1,
                )
                end_idx = offsets_loader([batch_idx + 1])
                jagged_idx = begin_idx + seq_idx

                return ops.masked(
                    ops.lt(
                        ops.index_expr(jagged_idx, offsets_dtype),
                        end_idx,
                    ),
                    lambda: inp_loader([jagged_idx, emb_idx]),
                    pad_value,
                )

            return Pointwise.create(
                device=inp.get_device(),
                dtype=inp.get_dtype(),
                inner_fn=inner_fn,
                ranges=[offsets.get_size()[0] - 1, max_seq_len, inp.get_size()[1]],
            )

        register_lowering(
            torch.ops.test_inductor_ops.jagged_to_padded_dense, type_promotion_kind=None
        )(j2pd_lowering)

        cls.impl_meta.impl("jagged_to_padded_dense", j2pd_meta)
        cls.impl_cuda.impl("jagged_to_padded_dense", j2pd_gpu)
        cls.impl_xpu.impl("jagged_to_padded_dense", j2pd_gpu)

    @classmethod
    def _register_asm_op(cls):
        # Approximation of fbgemm.jagged_to_padded_dense_forward
        cls.test_inductor_ops.define("tanh_approx(Tensor input) -> Tensor")

        def tanh_approx_meta(inp):
            return torch.tanh(inp)

        cls.impl_meta.impl("tanh_approx", tanh_approx_meta)

        def tanh_approx_lowering(inp):
            fn = partial(
                ops.inline_asm_elementwise,
                asm=TANH_APPROX_ASM,
                constraints="=rw,rw" if GPU_TYPE == "xpu" else None,
            )
            return make_pointwise(fn)(inp)

        register_lowering(
            torch.ops.test_inductor_ops.tanh_approx, type_promotion_kind=None
        )(tanh_approx_lowering)

        cls.test_inductor_ops.define("add_custom(Tensor a, Tensor b) -> Tensor")

        def add_custom(a, b):
            return a + b

        cls.impl_meta.impl("add_custom", add_custom)

        def add_custom_lowering(a, b):
            if torch.version.hip:
                # ROCm GCN assembly
                fn = partial(
                    ops.inline_asm_elementwise,
                    asm="v_add_f32 $0, $1, $2",
                    constraints="=v, v, v",
                )
            elif GPU_TYPE == "xpu":
                fn = partial(
                    ops.inline_asm_elementwise,
                    asm="add (M1_NM, 32) $0(0,0)<1> $1(0,0)<1;1,0> $2(0,0)<1;1,0>",
                    constraints="=rw,rw,rw",
                )
            else:
                fn = partial(ops.inline_asm_elementwise, asm="add.f32 $0, $1, $2;")
            return make_pointwise(fn)(a, b)

        register_lowering(
            torch.ops.test_inductor_ops.add_custom, type_promotion_kind=None
        )(add_custom_lowering)

    def test_register_lowering_custom_dict(self):
        custom_lowering_dict = {}

        from torch._inductor.lowering import register_lowering

        @torch.library.custom_op("helion_test::foo", mutates_args={})
        def foo(x: torch.Tensor) -> torch.Tensor:
            return x

        @register_lowering(
            torch.ops.helion_test.foo, lowering_dict=custom_lowering_dict
        )
        def foo_lowering(x):
            return x

        if torch.ops.helion_test.foo not in custom_lowering_dict:
            raise AssertionError
        if torch.ops.helion_test.foo in torch._inductor.lowering.lowerings:
            raise AssertionError

    @requires_gpu()
    @skipIf(GPU_TYPE == "mps", "Not applicable to MPS")
    def test_jagged_to_padded_dense_sanity_cuda(self):
        def fn(inp, offsets, max_seq_len):
            return torch.ops.test_inductor_ops.jagged_to_padded_dense(
                inp, offsets, max_seq_len, 60.0
            )

        inp = torch.rand((9, 96), device=GPU_TYPE)
        offsets = torch.tensor([0, 2, 5, 9], dtype=torch.int32, device=GPU_TYPE)
        max_seq_len = 4

        res = fn(inp, offsets, max_seq_len)
        self.assertEqual(inp[0], res[0][0])
        self.assertEqual(inp[1], res[0][1])
        self.assertEqual(inp[2], res[1][0])
        self.assertEqual(inp[3], res[1][1])
        self.assertEqual(inp[5], res[2][0])
        self.assertEqual(inp[8], res[2][3])

        fn_opt = torch.compile(fn)

        self.assertEqual(
            fn(inp, offsets, max_seq_len), fn_opt(inp, offsets, max_seq_len)
        )

    @requires_gpu()
    @skipIf(GPU_TYPE == "mps", "Not applicable to MPS")
    def test_jagged_to_padded_dense_zero_size(self):
        # Previously, the masking was being completely stripped for the
        # masked load of the input value. That would lead to an IMA
        # because cuda was trying to read index 0 of a zero-size tensor.
        def fn(inp, offsets, max_seq_len):
            inp = torch.bmm(inp, torch.ones((1, 96, 1), device=GPU_TYPE)).view((0, 1))
            return torch.ops.test_inductor_ops.jagged_to_padded_dense(
                inp, offsets, max_seq_len, 60.0
            )

        inp = torch.rand((1, 0, 96), device=GPU_TYPE)
        offsets = torch.zeros(1025, device=GPU_TYPE, dtype=torch.int32)
        max_seq_len = 20

        fn_opt = torch.compile(fn)

        self.assertEqual(
            fn(inp, offsets, max_seq_len), fn_opt(inp, offsets, max_seq_len)
        )

    @requires_gpu()
    @skipIfRocm
    @skipIf(GPU_TYPE == "mps", "Not applicable to MPS")
    def test_tanh_approx(self):
        def fn(inp):
            return torch.ops.test_inductor_ops.tanh_approx(inp)

        inp = torch.randn(32, device=GPU_TYPE)
        fn_opt = torch.compile(fn)

        a = torch.tanh(inp)
        b = fn_opt(inp)
        self.assertEqual(a, b)

    @requires_gpu()
    @skipIfRocm
    @skipIf(GPU_TYPE == "mps", "Not applicable to MPS")
    def test_reused_inline_asm_realized(self):
        def fn(inp):
            y = torch.ops.test_inductor_ops.tanh_approx(inp)
            return y.sum(dim=0), y.sum(dim=1)

        inp = torch.randn(32, 64, device=GPU_TYPE)
        expected = (torch.tanh(inp).sum(dim=0), torch.tanh(inp).sum(dim=1))
        actual, code = run_and_get_code(torch.compile(fn, fullgraph=True), inp)

        self.assertEqual(actual, expected, atol=1e-4, rtol=1e-4)
        self.assertEqual("\n".join(code).count(TANH_APPROX_ASM.split("\n")[0]), 1)

    @requires_gpu()
    @skipIf(GPU_TYPE == "mps", "Not applicable to MPS")
    def test_multi_inp_asm(self):
        def fn(a, b):
            return torch.ops.test_inductor_ops.add_custom(a, b)

        a = torch.randn(32, device=GPU_TYPE)
        b = torch.randn(32, device=GPU_TYPE)
        fn_opt = torch.compile(fn)

        out1 = a + b
        out2 = fn_opt(a, b)
        self.assertEqual(out1, out2)

    @config.patch(joint_graph_constant_folding=False)
    def test_constant_creation(self):
        class M(torch.nn.Module):
            def forward(self, x):
                return x + torch.tensor(1)

        make_fallback(torch.ops.aten.lift_fresh_copy.default)
        self.assertTrue(
            torch.allclose(torch.compile(M())(torch.ones(3)), torch.ones(3) + 1)
        )


class TestJaggedAtenLowerings(InductorTestCase):
    """Fused vs. fallback behavior of the jagged <-> padded dense lowerings."""

    def test_jagged_to_padded_dense_fused_or_fallback(self, device):
        values = torch.randn(10, 5, device=device)
        offsets = torch.tensor([0, 1, 3, 8, 10], device=device, dtype=torch.int64)
        max_length = offsets.diff().max().item()
        padding_value = 1.3

        def fn(values, offsets, max_length):
            return torch.ops.aten._jagged_to_padded_dense_forward(
                values, [offsets], [max_length], padding_value
            )

        # The fused kernel uses indirect_indexing + masked, so only backends
        # declaring BackendFeature.INDIRECT_INDEXING fuse; the rest fall back.
        expected = fn(values, offsets, max_length)
        actual, code = run_and_get_code(
            torch.compile(fn, fullgraph=True), values, offsets, max_length
        )
        self.assertEqual(actual, expected)
        # get_kernel_metadata emits the op in comment blocks even when the
        # lowering fuses it, so only inspect executable code lines.
        if has_backend_feature(torch.device(device), BackendFeature.INDIRECT_INDEXING):
            self.assertFalse(
                _has_aten_fallback_call(
                    code, "torch.ops.aten._jagged_to_padded_dense_forward.default("
                )
            )
        else:
            self.assertTrue(
                _has_aten_fallback_call(
                    code, "torch.ops.aten._jagged_to_padded_dense_forward.default("
                )
            )

    def test_padded_dense_to_jagged_fused_or_fallback(self, device):
        values = torch.randn(10, 5, device=device)
        offsets = torch.tensor([0, 1, 3, 8, 10], device=device, dtype=torch.int64)
        max_length = offsets.diff().max().item()
        total_L = values.shape[0]
        padded = torch.ops.aten._jagged_to_padded_dense_forward(
            values, [offsets], [max_length], 1.3
        )

        def fn(padded, offsets, total_L):
            return torch.ops.aten._padded_dense_to_jagged_forward(
                padded, [offsets], total_L
            )

        # get_inverse_offsets emits ops.bucketize and the fused gather uses
        # indirect_indexing, so only backends declaring both BUCKETIZE and
        # INDIRECT_INDEXING take the fused path; the rest fall back.
        expected = fn(padded, offsets, total_L)
        actual, code = run_and_get_code(
            torch.compile(fn, fullgraph=True), padded, offsets, total_L
        )
        self.assertEqual(actual, expected)
        has_bucketize = has_backend_feature(
            torch.device(device), BackendFeature.BUCKETIZE
        )
        has_indirect_indexing = has_backend_feature(
            torch.device(device), BackendFeature.INDIRECT_INDEXING
        )
        fused = has_bucketize and has_indirect_indexing
        # get_kernel_metadata emits the op in comment blocks even when the
        # lowering fuses it, so only inspect executable code lines.
        if fused:
            self.assertFalse(
                _has_aten_fallback_call(
                    code, "torch.ops.aten._padded_dense_to_jagged_forward.default("
                )
            )
        else:
            self.assertTrue(
                _has_aten_fallback_call(
                    code, "torch.ops.aten._padded_dense_to_jagged_forward.default("
                )
            )

    def _check_jagged_to_padded(self, fn, *args, fusable):
        # Compiled must match eager exactly. The lowering fuses when the case
        # allows it and the backend has INDIRECT_INDEXING, and otherwise calls
        # the native op.
        expected = fn(*args)
        actual, code = run_and_get_code(torch.compile(fn, fullgraph=True), *args)
        self.assertEqual(actual, expected, atol=0, rtol=0)
        fused = fusable and has_backend_feature(
            args[0].device, BackendFeature.INDIRECT_INDEXING
        )
        self.assertEqual(
            _has_aten_fallback_call(
                code, "torch.ops.aten._jagged_to_padded_dense_forward.default("
            ),
            not fused,
        )

    @dtypes(torch.float16, torch.int32, torch.int64)
    @parametrize("values_ndim", (1, 2))
    def test_jagged_to_padded_dtype(self, device, dtype, values_ndim):
        # A float padding_value must not promote the values: the output keeps
        # their dtype, and int64 values above 2**24 would not survive float32.
        values = torch.arange(33, device=device).reshape(11, 3)
        if dtype == torch.int64:
            values = values + 2**40 + 1
        values = values.to(dtype)
        if values_ndim == 1:
            # 1-D values take the native op.
            values = values[:, 0]
        offsets = torch.tensor([0, 2, 2, 8, 11], device=device)

        def fn(values, offsets):
            return torch.ops.aten._jagged_to_padded_dense_forward(
                values + 1, [offsets], [4], -1.0
            )

        self._check_jagged_to_padded(fn, values, offsets, fusable=values_ndim == 2)

    @parametrize(
        "dtype,padding",
        [
            (torch.bool, float("inf")),
            (torch.bool, -float("inf")),
            (torch.bool, float("nan")),
            (torch.int8, 127.9),
            (torch.int8, -128.9),
            (torch.uint8, 255.5),
            (torch.uint8, -0.9),
            (torch.int32, float("inf")),
            (torch.int64, float("inf")),
            (torch.int64, -float("inf")),
        ],
        name_fn=_padding_name,
    )
    def test_jagged_to_padded_integer_padding(self, device, dtype, padding):
        # Eager clamps infinite padding to the dtype's max/lowest and otherwise
        # converts with static_cast, which truncates toward zero.
        values = torch.arange(33, device=device).reshape(11, 3).to(dtype)
        offsets = torch.tensor([0, 2, 2, 8, 11], device=device)

        def fn(values, offsets):
            values = values.logical_not() if dtype == torch.bool else values + 1
            return torch.ops.aten._jagged_to_padded_dense_forward(
                values, [offsets], [4], padding
            )

        self._check_jagged_to_padded(fn, values, offsets, fusable=True)

    @parametrize(
        "dtype,padding",
        [(torch.int32, float("nan")), (torch.int8, 128.5), (torch.uint8, -1.5)],
        name_fn=_padding_name,
    )
    def test_jagged_to_padded_undefined_integer_padding(self, device, dtype, padding):
        # Converting NaN or an out-of-range value to an integer type is
        # undefined in C++, so the lowering keeps the native op. Only inspect
        # the generated code, since running it would do that conversion.
        values = torch.arange(33, device=device).reshape(11, 3).to(dtype)
        offsets = torch.tensor([0, 2, 2, 8, 11], device=device)

        def fn(values, offsets):
            return torch.ops.aten._jagged_to_padded_dense_forward(
                values + 1, [offsets], [4], padding
            )

        code = get_code(torch.compile(fn, fullgraph=True), values, offsets)
        self.assertTrue(
            _has_aten_fallback_call(
                code, "torch.ops.aten._jagged_to_padded_dense_forward.default("
            )
        )

    def test_padded_dense_to_jagged_bool(self, device):
        # A positional total_L must not promote Boolean dense input to int64.
        dense = (torch.arange(24, device=device).reshape(4, 3, 2) % 3).bool()
        offsets = torch.tensor([0, 2, 2, 5, 8], device=device)

        def fn(dense, offsets):
            return torch.ops.aten._padded_dense_to_jagged_forward(dense, [offsets], 8)

        actual, code = run_and_get_code(
            torch.compile(fn, fullgraph=True), dense, offsets
        )
        # The native CUDA kernel has no Boolean support, so take the reference
        # from the CPU kernel.
        self.assertEqual(actual, fn(dense.cpu(), offsets.cpu()), atol=0, rtol=0)
        fused = has_backend_feature(
            dense.device, BackendFeature.BUCKETIZE
        ) and has_backend_feature(dense.device, BackendFeature.INDIRECT_INDEXING)
        self.assertEqual(
            _has_aten_fallback_call(
                code, "torch.ops.aten._padded_dense_to_jagged_forward.default("
            ),
            not fused,
        )

    @dtypes(torch.float16, torch.bfloat16)
    @parametrize("padding", (0.1, -1e9), name_fn=_padding_name)
    def test_jagged_to_padded_padding_consumers(self, device, dtype, padding):
        # Fused consumers compute in float32 but must see the padding as eager
        # stores it, rounded to the values dtype (-1e9 overflows float16 to -inf).
        values = torch.arange(33, device=device, dtype=dtype).reshape(11, 3)
        offsets = torch.tensor([0, 2, 2, 8, 11], device=device)

        def fn(values, offsets):
            padded = torch.ops.aten._jagged_to_padded_dense_forward(
                values + 1, [offsets], [4], padding
            )
            return padded.float(), padded > 0.1, padded == 0.1

        self._check_jagged_to_padded(fn, values, offsets, fusable=True)


class TestJaggedOutOfTreeBackend(InductorTestCase):
    """An out-of-tree backend opts into (or out of) the fused jagged lowerings
    by declaring the feature on its registered scheduling."""

    def test_lowering_falls_back_when_scheduling_drops_feature(self):
        # Same op fuses on the default CPU scheduling (which declares
        # INDIRECT_INDEXING); registering a scheduling without it must make
        # the lowering pick the ATen fallback. This is the mechanism an
        # out-of-tree backend controls via register_backend_for_device.
        init_backend_registration()
        orig = device_codegens["cpu"]

        class NoIndirectIndexing(CppScheduling):
            backend_features = OrderedSet(
                [
                    BackendFeature.INPLACE_BUFFERS,
                    BackendFeature.REDUCE_TO_SINGLE_ELEMENT,
                ]
            )

        values = torch.randn(10, 5)
        offsets = torch.tensor([0, 1, 3, 8, 10], dtype=torch.int64)
        max_length = offsets.diff().max().item()

        def fn(values, offsets, max_length):
            return torch.ops.aten._jagged_to_padded_dense_forward(
                values, [offsets], [max_length], 1.3
            )

        with (
            mock.patch.dict(device_codegens),
            mock.patch.dict(custom_backend_codegen_configs),
            mock.patch.dict(custom_backend_passes),
        ):
            register_backend_for_device(
                "cpu",
                NoIndirectIndexing,
                orig.wrapper_codegen,
                orig.cpp_wrapper_codegen,
                orig.fx_wrapper_codegen,
            )
            actual, code = run_and_get_code(
                torch.compile(fn, fullgraph=True), values, offsets, max_length
            )
        self.assertEqual(actual, fn(values, offsets, max_length))
        self.assertTrue(
            _has_aten_fallback_call(
                code, "torch.ops.aten._jagged_to_padded_dense_forward.default("
            )
        )


instantiate_device_type_tests(
    TestJaggedAtenLowerings,
    globals(),
    only_for=("cpu", "cuda", "xpu"),
    allow_xpu=True,
)


if __name__ == "__main__":
    from torch._inductor.test_case import run_tests

    if HAS_CPU or HAS_GPU:
        run_tests(needs="filelock")
