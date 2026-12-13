"""Higher-order operator OpInfo tests shared by the compiler test suites."""

import io
import unittest
from copy import deepcopy

import torch
import torch._dynamo
import torch.utils._pytree as pytree
from torch._dynamo import compiled_autograd
from torch._dynamo.test_case import TestCase as DynamoTestCase
from torch._inductor.test_case import TestCase as InductorTestCase
from torch.export import export, load, save
from torch.export._trace import _export
from torch.testing._internal.common_device_type import (
    instantiate_device_type_tests,
    ops,
    skipOps,
    xfail,
)
from torch.testing._internal.common_utils import (
    decorateIf,
    HardwareClassification,
    parametrize,
)
from torch.testing._internal.hop_db import (
    FIXME_hop_that_doesnt_have_opinfo_test_allowlist,
    hop_db,
)
from torch.testing._internal.triton_utils import requires_gpu_and_triton


def _register_device_tests(test_class, scope, **kwargs):
    # Keep the original suite in the generated test IDs.
    test_class.__module__ = scope["__name__"]
    scope[test_class.__name__] = test_class
    instantiate_device_type_tests(test_class, scope, **kwargs)


hop_tests = []

for op_info in hop_db:
    op_info_hop_name = op_info.name
    if op_info_hop_name in FIXME_hop_that_doesnt_have_opinfo_test_allowlist:
        continue
    hop_tests.append(op_info)


hop_export_failures = {
    xfail("invoke_quant", "simple"),
    xfail("flex_attention", "simple"),
    xfail("flex_attention_backward", "simple"),
    xfail("flex_attention_backward", "explicit_buffers"),
    xfail("local_map_hop", "simple"),
    xfail("register_hook", "simple"),
}


def register_export_tests(scope):
    @unittest.skipIf(not torch._dynamo.is_dynamo_supported(), "dynamo isn't support")
    class TestHOPDevice(DynamoTestCase):
        hw_classification = HardwareClassification.ACCELERATOR

        def _compare(self, eager_model, export, args, kwargs):
            eager_args = deepcopy(args)
            eager_kwargs = deepcopy(kwargs)
            export_args = deepcopy(args)
            export_kwargs = deepcopy(kwargs)

            flat_orig_outputs = pytree.tree_leaves(eager_model(*eager_args, **eager_kwargs))
            flat_loaded_outputs = pytree.tree_leaves(
                export.module()(*export_args, **export_kwargs)
            )

            for orig, loaded in zip(flat_orig_outputs, flat_loaded_outputs):
                self.assertEqual(type(orig), type(loaded))
                self.assertEqual(orig, loaded)

        @ops(hop_tests, allowed_dtypes=(torch.float,))
        @skipOps(hop_export_failures)
        def test_aot_export(self, device, dtype, op):
            class Foo(torch.nn.Module):
                def forward(self, *args):
                    return op.op(*args)

            sample_inputs_itr = op.sample_inputs(device, dtype, requires_grad=True)
            for inp in sample_inputs_itr:
                model = Foo()
                input = inp.input if isinstance(inp.input, tuple) else (inp.input,)
                args = (*input, *inp.args)
                kwargs = inp.kwargs
                ep = export(model, args, kwargs, strict=True)
                self._compare(model, ep, args, kwargs)
            # With PYTORCH_TEST_CUDA_MEM_LEAK_CHECK=1, a memory leak occurs during
            # strict-mode export. We need to manually reset the cache of backends.
            # Specifically, `cached_backends.clear()` is required.
            # Upon examining the items in `cached_backends`,
            # we notice that under strict-mode export, there exists
            # the `dynamo_normalization_capturing_compiler`, which must be
            # cleared to avoid memory leaks. An educated guess is that
            # the `dynamo_normalization_capturing_compiler` references input tensors
            # on CUDA devices and fails to free them.
            torch._dynamo._reset_guarded_backend_cache()

        @ops(hop_tests, allowed_dtypes=(torch.float,))
        @skipOps(hop_export_failures)
        def test_pre_dispatch_export(self, device, dtype, op):
            class Foo(torch.nn.Module):
                def forward(self, *args):
                    return op.op(*args)

            sample_inputs_itr = op.sample_inputs(device, dtype, requires_grad=True)
            for inp in sample_inputs_itr:
                model = Foo()
                input = inp.input if isinstance(inp.input, tuple) else (inp.input,)
                args = (*input, *inp.args)
                kwargs = inp.kwargs
                ep = _export(model, args, kwargs, pre_dispatch=True)
                self._compare(model, ep, args, kwargs)
            torch._dynamo._reset_guarded_backend_cache()

        @ops(hop_tests, allowed_dtypes=(torch.float,))
        @skipOps(hop_export_failures)
        def test_retrace_export(self, device, dtype, op):
            class Foo(torch.nn.Module):
                def forward(self, *args):
                    return op.op(*args)

            sample_inputs_itr = op.sample_inputs(device, dtype, requires_grad=True)
            for inp in sample_inputs_itr:
                model = Foo()
                input = inp.input if isinstance(inp.input, tuple) else (inp.input,)
                args = (*input, *inp.args)
                kwargs = inp.kwargs
                ep = _export(model, args, kwargs, pre_dispatch=True)
                ep = ep.run_decompositions()
                self._compare(model, ep, args, kwargs)
            torch._dynamo._reset_guarded_backend_cache()

        @ops(hop_tests, allowed_dtypes=(torch.float,))
        @skipOps(hop_export_failures | {xfail("switch", "simple")})
        def test_serialize_export(self, device, dtype, op):
            class Foo(torch.nn.Module):
                def forward(self, *args):
                    return op.op(*args)

            sample_inputs_itr = op.sample_inputs(device, dtype, requires_grad=True)
            for inp in sample_inputs_itr:
                model = Foo()
                input = inp.input if isinstance(inp.input, tuple) else (inp.input,)
                args = (*input, *inp.args)
                kwargs = inp.kwargs
                ep = _export(model, args, kwargs, pre_dispatch=True)
                ep = ep.run_decompositions()
                buffer = io.BytesIO()
                save(ep, buffer)
                buffer.seek(0)
                ep = load(buffer)
                self._compare(model, ep, args, kwargs)
            torch._dynamo._reset_guarded_backend_cache()

    _register_device_tests(TestHOPDevice, scope, allow_xpu=True)


xfail_hops_compile = {
    # aot_eager
    "map",  # assert type(args[1].realize()) is TensorVariable
    "scan",  # scan is not an OpOverload
    "local_map_hop",  # can't retrace
    "register_hook",  # only generated internally by Dynamo, not callable directly
    # inductor
    "while_loop",  # LoweringException: AssertionError
    "flex_attention",  # LoweringException: AssertionError
    "switch",  # no inductor lowering registered
}


def register_compile_tests(scope):
    class TestHigherOrderOpsOpInfo(DynamoTestCase):
        @decorateIf(
            unittest.skip(
                "TODO: partitioner fails. migrate canonicalization to aot eager backend"
            ),
            lambda params: params["backend"] == "aot_eager"
            and params["op"].name == "invoke_quant",
        )
        @requires_gpu_and_triton
        @parametrize("backend", ("aot_eager", "inductor"))
        @ops(
            list(filter(lambda op: op.name not in xfail_hops_compile, hop_db)),
            allowed_dtypes=(torch.float,),
        )
        def test_hops_compile(self, device, dtype, op, backend):
            # Ensure HOPs can be compiled

            if backend == "aot_eager" and op.name == "invoke_quant":
                raise unittest.SkipTest(
                    "TODO: partitioner fails. migrate canonicalization to aot eager backend"
                )

            sample_inputs_itr = op.sample_inputs(
                device, dtype, requires_grad=op.supports_autograd
            )
            for inp in sample_inputs_itr:
                input = inp.input if isinstance(inp.input, tuple) else (inp.input,)
                eager_args = (*input, *inp.args)
                eager_kwargs = inp.kwargs
                compiled_args = deepcopy(eager_args)
                compiled_kwargs = deepcopy(eager_kwargs)

                def fn(args, kwargs):
                    return op.op(*args, **(kwargs))

                compiled_fn = torch.compile(fn, backend=backend, fullgraph=True)

                eager_out = fn(eager_args, eager_kwargs)
                compiled_out = compiled_fn(compiled_args, compiled_kwargs)
                self.assertEqual(eager_out, compiled_out)

    _register_device_tests(
        TestHigherOrderOpsOpInfo, scope, only_for=("cuda", "xpu"), allow_xpu=True
    )


xfail_hops = {"local_map_hop"}
hop_test_hops_in_bwd_failures = {
    xfail("register_hook", "simple"),
}


def register_compiled_autograd_tests(scope, reset, make_compiler_fn):
    class TestCompiledAutogradOpInfo(InductorTestCase):
        def setUp(self) -> None:
            super().setUp()
            reset()

        def tearDown(self) -> None:
            super().tearDown()
            reset()

        @ops(
            list(filter(lambda op: op.name not in xfail_hops, hop_db)),
            allowed_dtypes=(torch.float,),
        )
        @skipOps(hop_test_hops_in_bwd_failures)
        def test_hops_in_bwd(self, device, dtype, op):
            def create_bwd_fn_closure(op_args, op_kwargs):
                op_out_ref = []

                class Foo(torch.autograd.Function):
                    @staticmethod
                    def forward(ctx, x):
                        return x

                    @staticmethod
                    def backward(ctx, grad):
                        out = op.op(*op_args, **op_kwargs)
                        op_out_ref.append(out)
                        return grad

                def fn(x):
                    return Foo.apply(x).sum()

                return fn, op_out_ref

            # Note: requires_grad=False because aot dispatch is already covered elsewhere
            for inp in op.sample_inputs(device, dtype, requires_grad=False):
                input = inp.input if isinstance(inp.input, tuple) else (inp.input,)
                eager_args = (*input, *inp.args)
                eager_kwargs = inp.kwargs
                compiled_args = deepcopy(eager_args)
                compiled_kwargs = deepcopy(eager_kwargs)

                # 1. Run eager
                torch.manual_seed(123)
                dummy = torch.randn(2, 2, dtype=dtype, device=device, requires_grad=True)
                fn, op_out_ref = create_bwd_fn_closure(eager_args, eager_kwargs)
                fn(dummy).backward()
                self.assertEqual(len(op_out_ref), 1)
                expected = op_out_ref[0]

                # 2. Run under CA
                torch.manual_seed(123)
                dummy = torch.randn(2, 2, dtype=dtype, device=device, requires_grad=True)
                fn, op_out_ref = create_bwd_fn_closure(compiled_args, compiled_kwargs)
                with compiled_autograd._enable(make_compiler_fn(backend="aot_eager")):
                    fn(dummy).backward()
                self.assertEqual(len(op_out_ref), 1)
                actual = op_out_ref[0]

                self.assertEqual(expected, actual)

    _register_device_tests(TestCompiledAutogradOpInfo, scope, allow_xpu=True)
