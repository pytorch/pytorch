# Owner(s): ["module: inductor"]

from functools import partial
from unittest import mock

import sympy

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
from torch._inductor.lowering import (
    fallbacks,
    force_fallback,
    lowerings,
    make_fallback,
    make_pointwise,
    register_lowering,
    symint_lowerings,
    user_lowerings,
)
from torch._inductor.test_case import TestCase as InductorTestCase
from torch._inductor.utils import run_and_get_code
from torch._inductor.virtualized import ops
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import HardwareClassification, skipIfRocm
from torch.testing._internal.inductor_utils import (
    HAS_CPU,
    HAS_TRITON,
    patch_lowering,
    requires_triton,
)
from torch.utils._ordered_set import OrderedSet


# Intel GPU Triton takes vISA inline asm. vISA has no tanh, so use
# tanh(x) = 1 - 2 / (2^(2 * log2(e) * x) + 1). The subgroup size (32) must match
# the Triton threads_per_warp.
def _get_tanh_approx_asm(device_type: str) -> str:
    if device_type == "xpu":
        tanh_approx_asm = (
            "mul (M1_NM, 32) $0(0,0)<1> $1(0,0)<1;1,0> 0x4038AA3B:f\n"
            "exp (M1_NM, 32) $0(0,0)<1> $0(0,0)<1;1,0>\n"
            "add (M1_NM, 32) $0(0,0)<1> $0(0,0)<1;1,0> 0x3F800000:f\n"
            "inv (M1_NM, 32) $0(0,0)<1> $0(0,0)<1;1,0>\n"
            "mad (M1_NM, 32) $0(0,0)<1> $0(0,0)<1;1,0> 0xC0000000:f 0x3F800000:f"
        )
    else:
        tanh_approx_asm = "tanh.approx.f32 $0, $1;"
    return tanh_approx_asm


def _has_aten_fallback_call(code: list[str], op_name: str) -> bool:
    return any(
        op_name in line and not line.lstrip().startswith("#")
        for generated_code in code
        for line in generated_code.splitlines()
    )


class TestCustomLowering(InductorTestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_lowering_cache_key(self):
        from torch._inductor.codecache import BypassFxGraphCache, compiled_fx_graph_hash

        op = torch.ops.aten.sin.default
        gm = torch.fx.symbolic_trace(lambda x: op(x))

        def key():
            return compiled_fx_graph_hash(gm, [], {}, [])[0]

        register = partial(register_lowering, op, lowering_dict=user_lowerings)
        with mock.patch.dict(user_lowerings, clear=True):
            native = key()
            register(cache_key="v1")(lowerings[op])
            first = key()
            self.assertNotEqual(native, first)
            version = "v1"
            register(cache_key=lambda: version)(lowerings[op])
            self.assertEqual(key(), first)
            version = "v2"
            self.assertNotEqual(key(), first)
            version = None
            with self.assertRaisesRegex(BypassFxGraphCache, "No stable cache key"):
                key()
            del user_lowerings[op]
            self.assertEqual(key(), native)
            with self.assertRaisesRegex(ValueError, "nonempty"):
                register(cache_key="")(lowerings[op])
            with self.assertRaisesRegex(ValueError, "user_lowerings"):
                register_lowering(op, lowering_dict={}, cache_key="v1")(lowerings[op])

    @config.patch(fx_graph_cache=True, force_disable_caches=False)
    def test_lowering_cache_reuse(self):
        op = torch.ops.aten.sin.default
        calls = []

        def fn(x):
            return x.sin()

        def run():
            torch._dynamo.reset()
            torch.compile(fn, fullgraph=True)(torch.randn(4))

        with mock.patch.dict(user_lowerings, clear=True):
            run()  # Warm the native cache before installing the override.
            version = "v1"

            @register_lowering(
                op, lowering_dict=user_lowerings, cache_key=lambda: version
            )
            def lower(x):
                calls.append(version)
                return lowerings[op](x)

            run()
            self.assertEqual(calls, ["v1"])
            run()
            self.assertEqual(calls, ["v1"])
            version = "v2"
            run()
            self.assertEqual(calls, ["v1", "v2"])
            del user_lowerings[op]
            run()
            self.assertEqual(calls, ["v1", "v2"])

    def test_flex_lowering_cache_key(self):
        from torch._inductor.codecache import BypassFxGraphCache, compiled_fx_graph_hash
        from torch.nn.attention import flex_attention as flex

        fwd = torch.ops.higher_order.flex_attention
        bwd = torch.ops.higher_order.flex_attention_backward
        graph = torch.fx.Graph()
        graph.output(graph.call_function(fwd, (graph.placeholder("q"),)))
        inner = torch.fx.GraphModule({}, graph)
        graph = torch.fx.Graph()
        graph.output(graph.call_module("body", (graph.placeholder("q"),)))
        outer = torch.fx.GraphModule({"body": inner}, graph)
        unrelated = torch.fx.symbolic_trace(lambda x: x.sin())

        def key(gm=outer):
            return compiled_fx_graph_hash(gm, [], {}, [])[0]

        def install(op, name, version):
            register_lowering(
                op, lowering_dict=user_lowerings, name=name, cache_key=version
            )(lambda *args: NotImplemented)

        with (
            mock.patch.dict(user_lowerings, clear=True),
            mock.patch.object(flex, "_VALID_BACKENDS", flex._BUILTIN_BACKENDS),
        ):
            native = key()
            other = key(unrelated)
            install(fwd, "FIRST", "1")
            first = key()
            self.assertNotEqual(first, native)
            install(bwd, "FIRST", "1")
            both = key()
            self.assertNotEqual(both, first)
            install(fwd, "SECOND", "1")
            ordered = key()
            del user_lowerings[fwd]
            install(fwd, "SECOND", "1")
            self.assertNotEqual(key(), both)
            install(fwd, "FIRST", "1")
            self.assertNotEqual(key(), ordered)
            install(fwd, "UNVERSIONED", None)
            with self.assertRaisesRegex(BypassFxGraphCache, "UNVERSIONED"):
                key()
            self.assertEqual(key(unrelated), other)
            user_lowerings[fwd] = lambda *args: None
            install(fwd, "FIRST", "1")
            with self.assertRaisesRegex(BypassFxGraphCache, "No stable cache key"):
                key()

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

    def test_symint_args_lowering_promotes_with_symint(self):
        @torch.library.custom_op("symint_lowering_test::promote", mutates_args={})
        def promote(x: torch.Tensor, s: int) -> torch.Tensor:
            return x.to(torch.result_type(x, s))

        @promote.register_fake
        def _(x, s):
            return x.to(torch.result_type(x, s))

        op = torch.ops.symint_lowering_test.promote.default
        received = []

        def promote_lowering(x, s):
            received.append(s)
            return x

        def fn(x):
            return torch.ops.symint_lowering_test.promote(x, x.shape[0] // 2)

        x = torch.arange(6) % 2 == 0
        try:
            register_lowering(op, symint_args=True)(promote_lowering)
            out = torch.compile(fn, dynamic=True, fullgraph=True)(x)
        finally:
            lowerings.pop(op, None)
            symint_lowerings.discard(op)
        self.assertEqual(out.dtype, torch.int64)
        self.assertEqual(out, fn(x))
        self.assertEqual(len(received), 1)
        self.assertIsInstance(received[0], torch.SymInt)

    def test_symint_args_registry_tracks_global_lowerings(self):
        @torch.library.custom_op("symint_lowering_test::registry", mutates_args={})
        def registry(x: torch.Tensor, s: int) -> torch.Tensor:
            return x + s

        op = torch.ops.symint_lowering_test.registry.default
        try:
            register_lowering(op, symint_args=True)(lambda x, s: x)
            self.assertIn(op, symint_lowerings)
            register_lowering(op)(lambda x, s: x)
            self.assertNotIn(op, symint_lowerings)
            register_lowering(op, symint_args=True, lowering_dict={})(lambda x, s: x)
            self.assertNotIn(op, symint_lowerings)
        finally:
            lowerings.pop(op, None)
            symint_lowerings.discard(op)

    def test_force_fallback_restores_symint_lowering(self):
        op = torch.ops.aten.add.Tensor
        self.assertIn(op, symint_lowerings)
        with force_fallback(op):
            self.assertNotIn(op, symint_lowerings)
        self.assertIn(op, symint_lowerings)
        self.assertNotIn(op, fallbacks)

    def test_patch_lowering_restores_symint_lowering(self):
        op = torch.ops.aten.add.Tensor
        original = lowerings[op]
        self.assertIn(op, symint_lowerings)
        with patch_lowering({op: (lambda x, y: x, True, None, False)}):
            self.assertIsNot(lowerings[op], original)
            self.assertNotIn(op, symint_lowerings)
        self.assertIs(lowerings[op], original)
        self.assertIn(op, symint_lowerings)

    @config.patch(fx_graph_cache=False)
    def test_user_lowering_of_symint_args_op_receives_sympy(self):
        @torch.library.custom_op("symint_lowering_test::user", mutates_args={})
        def user(x: torch.Tensor, s: int) -> torch.Tensor:
            return x + s

        @user.register_fake
        def _(x, s):
            return x + s

        op = torch.ops.symint_lowering_test.user.default
        add = lowerings[torch.ops.aten.add.Tensor]
        received = []

        def user_lowering(x, s):
            received.append(s)
            return add(x, s)

        def fn(x):
            return torch.ops.symint_lowering_test.user(x, x.shape[0] // 2)

        try:
            register_lowering(op, symint_args=True)(lambda x, s: add(x, s))
            x = torch.randn(6)
            self.assertEqual(torch.compile(fn, dynamic=True)(x), fn(x))
            with mock.patch.dict(user_lowerings, {op: user_lowering}):
                torch._dynamo.reset()
                self.assertEqual(torch.compile(fn, dynamic=True)(x), fn(x))
        finally:
            lowerings.pop(op, None)
            symint_lowerings.discard(op)
        self.assertEqual(len(received), 1)
        self.assertIsInstance(received[0], sympy.Expr)

    @config.patch(joint_graph_constant_folding=False)
    def test_constant_creation(self):
        class M(torch.nn.Module):
            def forward(self, x):
                return x + torch.tensor(1)

        make_fallback(torch.ops.aten.lift_fresh_copy.default)
        self.assertTrue(
            torch.allclose(torch.compile(M())(torch.ones(3)), torch.ones(3) + 1)
        )


test_inductor_ops = torch.library.Library(  # noqa: SCOPED_LIBRARY
    "test_inductor_ops", "DEF"
)
impl_meta = torch.library.Library(  # noqa: SCOPED_LIBRARY
    "test_inductor_ops", "IMPL", "Meta"
)


def register_jagged_to_padded_dense():
    # Approximation of fbgemm.jagged_to_padded_dense_forward
    test_inductor_ops.define(
        "jagged_to_padded_dense(Tensor input, Tensor offsets, SymInt max_seq_len, Scalar pad_value) -> Tensor"
    )

    def j2pd_meta(inp, offsets, max_seq_len, pad_value):
        return torch.empty(
            (offsets.shape[0] - 1, max_seq_len, inp.shape[1]),
            device=inp.device,
            dtype=inp.dtype,
        )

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

    impl_meta.impl("jagged_to_padded_dense", j2pd_meta)


def register_asm_op():
    # Approximation of fbgemm.jagged_to_padded_dense_forward
    test_inductor_ops.define("tanh_approx(Tensor input) -> Tensor")

    def tanh_approx_meta(inp):
        return torch.tanh(inp)

    impl_meta.impl("tanh_approx", tanh_approx_meta)

    def tanh_approx_lowering(inp):
        device_type = inp.get_device().type
        fn = partial(
            ops.inline_asm_elementwise,
            asm=_get_tanh_approx_asm(device_type),
            constraints="=rw,rw" if device_type == "xpu" else None,
        )
        return make_pointwise(fn)(inp)

    register_lowering(
        torch.ops.test_inductor_ops.tanh_approx, type_promotion_kind=None
    )(tanh_approx_lowering)

    test_inductor_ops.define("add_custom(Tensor a, Tensor b) -> Tensor")

    def add_custom(a, b):
        return a + b

    impl_meta.impl("add_custom", add_custom)

    def add_custom_lowering(a, b):
        device_type = a.get_device().type
        if torch.version.hip:
            # ROCm GCN assembly
            fn = partial(
                ops.inline_asm_elementwise,
                asm="v_add_f32 $0, $1, $2",
                constraints="=v, v, v",
            )
        elif device_type == "xpu":
            fn = partial(
                ops.inline_asm_elementwise,
                asm="add (M1_NM, 32) $0(0,0)<1> $1(0,0)<1;1,0> $2(0,0)<1;1,0>",
                constraints="=rw,rw,rw",
            )
        else:
            fn = partial(ops.inline_asm_elementwise, asm="add.f32 $0, $1, $2;")
        return make_pointwise(fn)(a, b)

    register_lowering(torch.ops.test_inductor_ops.add_custom, type_promotion_kind=None)(
        add_custom_lowering
    )


register_jagged_to_padded_dense()
register_asm_op()


# These tests check issues for lowerings that aren't in the main pytorch repo
class TestCustomLoweringDevice(InductorTestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        setattr(
            cls,
            "impl_" + cls.device_type,
            torch.library.Library(  # noqa: SCOPED_LIBRARY
                "test_inductor_ops", "IMPL", cls.device_type.upper()
            ),
        )
        cls._register_jagged_to_padded_dense(cls.device_type)

    @classmethod
    def tearDownClass(cls):
        super().tearDownClass()

    @classmethod
    def _register_jagged_to_padded_dense(cls, device_type):
        # Approximation of fbgemm.jagged_to_padded_dense_forward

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

        impl_device = getattr(cls, f"impl_{device_type}", None)
        if impl_device:
            impl_device.impl("jagged_to_padded_dense", j2pd_gpu)

    @requires_triton()
    def test_jagged_to_padded_dense_sanity_cuda(self, device):
        def fn(inp, offsets, max_seq_len):
            return torch.ops.test_inductor_ops.jagged_to_padded_dense(
                inp, offsets, max_seq_len, 60.0
            )

        inp = torch.rand((9, 96), device=device)
        offsets = torch.tensor([0, 2, 5, 9], dtype=torch.int32, device=device)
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

    @requires_triton()
    def test_jagged_to_padded_dense_zero_size(self, device):
        # Previously, the masking was being completely stripped for the
        # masked load of the input value. That would lead to an IMA
        # because cuda was trying to read index 0 of a zero-size tensor.
        def fn(inp, offsets, max_seq_len):
            inp = torch.bmm(inp, torch.ones((1, 96, 1), device=device)).view((0, 1))
            return torch.ops.test_inductor_ops.jagged_to_padded_dense(
                inp, offsets, max_seq_len, 60.0
            )

        inp = torch.rand((1, 0, 96), device=device)
        offsets = torch.zeros(1025, device=device, dtype=torch.int32)
        max_seq_len = 20

        fn_opt = torch.compile(fn)

        self.assertEqual(
            fn(inp, offsets, max_seq_len), fn_opt(inp, offsets, max_seq_len)
        )


class CustomLoweringAsm(InductorTestCase):
    def tanh_approx(self, device):
        def fn(inp):
            return torch.ops.test_inductor_ops.tanh_approx(inp)

        inp = torch.randn(32, device=device)
        fn_opt = torch.compile(fn)

        a = torch.tanh(inp)
        b = fn_opt(inp)
        self.assertEqual(a, b)

    def reused_inline_asm_realized(self, device, tanh_approx_asm):
        def fn(inp):
            y = torch.ops.test_inductor_ops.tanh_approx(inp)
            return y.sum(dim=0), y.sum(dim=1)

        inp = torch.randn(32, 64, device=device)
        expected = (torch.tanh(inp).sum(dim=0), torch.tanh(inp).sum(dim=1))
        actual, code = run_and_get_code(torch.compile(fn, fullgraph=True), inp)

        self.assertEqual(actual, expected, atol=1e-4, rtol=1e-4)
        self.assertEqual("\n".join(code).count(tanh_approx_asm.split("\n")[0]), 1)

    def multi_inp_asm(self, device):
        def fn(a, b):
            return torch.ops.test_inductor_ops.add_custom(a, b)

        a = torch.randn(32, device=device)
        b = torch.randn(32, device=device)
        fn_opt = torch.compile(fn)

        out1 = a + b
        out2 = fn_opt(a, b)
        self.assertEqual(out1, out2)


class TestCustomLoweringAsmCuda(CustomLoweringAsm):
    hw_classification = HardwareClassification.CUDA

    @requires_triton()
    @skipIfRocm
    def test_tanh_approx(self, device):
        self.tanh_approx(device)

    @requires_triton()
    @skipIfRocm
    def test_reused_inline_asm_realized(self, device):
        tanh_approx_asm = _get_tanh_approx_asm(torch.device(device).type)
        self.reused_inline_asm_realized(device, tanh_approx_asm)

    @requires_triton()
    def test_multi_inp_asm(self, device):
        self.multi_inp_asm(device)


class TestCustomLoweringAsmXpu(CustomLoweringAsm):
    hw_classification = HardwareClassification.XPU

    @requires_triton()
    def test_tanh_approx(self, device):
        self.tanh_approx(device)

    @requires_triton()
    def test_reused_inline_asm_realized(self, device):
        tanh_approx_asm = _get_tanh_approx_asm(torch.device(device).type)
        self.reused_inline_asm_realized(device, tanh_approx_asm)

    @requires_triton()
    def test_multi_inp_asm(self, device):
        self.multi_inp_asm(device)


class TestJaggedAtenLowerings(InductorTestCase):
    """Fused vs. fallback behavior of the jagged <-> padded dense lowerings."""

    hw_classification = HardwareClassification.ACCELERATOR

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


class TestJaggedOutOfTreeBackend(InductorTestCase):
    """An out-of-tree backend opts into (or out of) the fused jagged lowerings
    by declaring the feature on its registered scheduling."""

    hw_classification = HardwareClassification.GENERIC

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
    TestCustomLoweringDevice, globals(), allow_xpu=True, except_for="cpu"
)
instantiate_device_type_tests(TestJaggedAtenLowerings, globals(), allow_xpu=True)
instantiate_device_type_tests(TestCustomLoweringAsmCuda, globals(), only_for="cuda")
instantiate_device_type_tests(
    TestCustomLoweringAsmXpu, globals(), allow_xpu=True, only_for="xpu"
)

if __name__ == "__main__":
    from torch._inductor.test_case import run_tests

    if HAS_CPU or HAS_TRITON:
        run_tests(needs="filelock")
