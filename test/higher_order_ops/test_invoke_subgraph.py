# Owner(s): ["module: higher order operators"]
# flake8: noqa: E731

import contextlib
import copy
import enum
import functools
import re
import unittest
import unittest.mock as mock
import warnings
from collections import defaultdict, deque, namedtuple, OrderedDict
from dataclasses import dataclass
from itertools import product
from types import FunctionType, SimpleNamespace

import invoke_subgraph_test_module as _lexical
import sympy
from parameterized import parameterized_class

import torch
import torch._dynamo
import torch._functorch
import torch._inductor
import torch._inductor.decomposition
import torch.utils._pytree as pytree
from functorch.compile import aot_function, nop
from torch._dynamo import mark_dynamic, maybe_mark_dynamic, source
from torch._dynamo.backends.common import aot_autograd
from torch._dynamo.exc import UncapturedHigherOrderOpError
from torch._dynamo.functional_export import dynamo_graph_capture_for_export
from torch._dynamo.guards import GuardBuilder
from torch._dynamo.precompile_package import precompile_capture
from torch._dynamo.testing import (
    AotEagerAndRecordGraphs,
    EagerAndRecordGraphs,
    empty_line_normalizer,
    InductorAndRecordGraphs,
    normalize_gm,
)
from torch._dynamo.variables import invoke_subgraph as reuse
from torch._higher_order_ops.auto_functionalize import FunctionalCallableWithEpilogue
from torch._higher_order_ops.schema import find_hop_schema
from torch._higher_order_ops.utils import FunctionalizeCtxWrapper
from torch._inductor import config as inductor_config
from torch._inductor.pattern_matcher import (
    CallFunctionVarArgs,
    PatternMatcherPass,
    register_graph_pattern,
)
from torch._subclasses.functional_tensor import (
    FunctionalTensorMode,
    PythonFunctionalizeAPI,
)
from torch.fx.experimental.dynamic_spec import ShapeVar, TensorSpec
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch.fx.graph import _BoxedCodeGen
from torch.testing._internal.common_cuda import PLATFORM_SUPPORTS_FLASH_ATTENTION
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    skipIfCppFakeTensor,
    skipIfTorchDynamo,
    TEST_WITH_CROSSREF,
    TestCase,
)
from torch.testing._internal.inductor_utils import HAS_GPU
from torch.testing._internal.triton_utils import (
    requires_cuda_and_triton,
    requires_gpu_and_triton,
)
from torch.utils._ordered_set import OrderedSet
from torch.utils._sympy.functions import FloorDiv


Holder = SimpleNamespace
nested_compile_region = torch.compiler.nested_compile_region
_shape_bucket = {4: 0, 8: 1}.get


@dataclass(eq=False)
class IdentityItem:
    value: int = 2


def _dynamic_capture(size):
    tensor = torch.arange(size, dtype=torch.float)
    torch._dynamo.mark_dynamic(tensor, 0)
    return tensor


def _map_nested_region(body):
    region = nested_compile_region(body)
    return lambda x, items, *args: tuple(region(x, obj, *args) for obj in items)


_add_captured_sizes = _map_nested_region(lambda x, holder: x + holder.tensor.shape[0])


if HAS_GPU:
    import triton


def _aot_eager_with_runtime_epilogue():
    """Create a recording AOT eager backend with a runtime mutation epilogue."""
    fw_graphs = []

    def fw_compiler(gm, _):
        fw_graphs.append(gm)
        return gm.forward

    return aot_autograd(
        fw_compiler=fw_compiler, keep_inference_input_mutations=False
    ), fw_graphs


@skipIfTorchDynamo("Not a torch._dynamo test")
class TestInvokeSubgraph(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_make_fx_traced_subgraph_joint(self):
        # A subgraph captured by make_fx records its output meta["val"] below
        # autograd, so requires_grad is False there even though the region does
        # need a gradient. get_output_metadata must not take that at face value:
        # if it does, the backward is built with zero tangents and tracing the
        # joint dies with "outs_to_grad length (1) != tangents length (0)".
        from torch._functorch.aot_autograd import aot_export_joint_simple
        from torch.fx.experimental.proxy_tensor import make_fx

        def gn(x, y):
            return (torch.sigmoid(torch.matmul(x, y)),)

        subgraph = make_fx(gn)(
            torch.randn(4, 4, requires_grad=True),
            torch.randn(4, 4, requires_grad=True),
        )

        hop = torch._higher_order_ops.invoke_subgraph

        def fn(x, y):
            return hop(subgraph, "subgraph_0", x, y)

        x = torch.randn(4, 4, requires_grad=True)
        y = torch.randn(4, 4, requires_grad=True)
        joint = aot_export_joint_simple(fn, (x, y), trace_joint=True)

        # The region stays a HOP in both halves of the joint (fw call + bw
        # recompute), rather than being dropped for lack of tangents.
        num_hops = len([n for n in joint.graph.nodes if n.target is hop])
        self.assertEqual(num_hops, 2)

    def test_exported_passthrough_subgraph_joint(self):
        # An output that is a placeholder carries the example input's
        # requires_grad=True in meta["val"] while computed outputs carry False,
        # so a mix of True and False must not be trusted either.
        from torch._functorch.aot_autograd import aot_export_joint_simple

        class M(torch.nn.Module):
            def forward(self, x):
                return (x, x.sin())

        subgraph = torch.export.export(
            M(), (torch.randn(4, 4, requires_grad=True),)
        ).module()

        hop = torch._higher_order_ops.invoke_subgraph

        def fn(x):
            return hop(subgraph, "subgraph_0", x)

        x = torch.randn(4, 4, requires_grad=True)
        joint = aot_export_joint_simple(fn, (x,), trace_joint=True)
        num_hops = len([n for n in joint.graph.nodes if n.target is hop])
        self.assertEqual(num_hops, 2)

    def test_graph_module_pickle_roundtrip(self):
        # Unpickling re-traces the GraphModule with Proxy operands (the path the
        # FX/AOTAutograd caches load through). The region must come back as an
        # invoke_subgraph call, not inlined.
        import pickle

        from torch.fx.experimental.proxy_tensor import make_fx

        def gn(x, y):
            return (torch.sigmoid(torch.matmul(x, y)),)

        subgraph = make_fx(gn)(torch.randn(4, 4), torch.randn(4, 4))
        hop = torch._higher_order_ops.invoke_subgraph

        def fn(x, y):
            (out,) = hop(subgraph, "subgraph_0", x, y)
            return out

        gm = make_fx(fn)(torch.randn(4, 4), torch.randn(4, 4))
        reloaded = pickle.loads(pickle.dumps(gm))

        def count_hops(g):
            return len([n for n in g.graph.nodes if n.target is hop])

        self.assertEqual(count_hops(gm), 1)
        self.assertEqual(count_hops(reloaded), 1)

        x = torch.randn(4, 4)
        y = torch.randn(4, 4)
        self.assertEqual(gm(x, y), reloaded(x, y))

    def test_simple(self):
        def gn(x, y):
            return torch.mul(x, y)

        def fn(x, y):
            return nested_compile_region(gn)(x, y)

        x = torch.randn(8, requires_grad=True)
        y = torch.randn(8, requires_grad=True)
        ref = gn(x, y)

        x_clone = x.detach().clone().requires_grad_(True)
        y_clone = y.detach().clone().requires_grad_(True)
        res = fn(x_clone, y_clone)

        # Run backward
        ref.sum().backward()
        res.sum().backward()

        self.assertEqual(ref, res)
        self.assertEqual(x.grad, x_clone.grad)
        self.assertEqual(y.grad, y_clone.grad)

    def test_aot_function(self):
        def gn(x, y):
            return torch.mul(x, y)

        def fn(x, y):
            return nested_compile_region(gn)(x, y)

        x = torch.randn(8, requires_grad=True)
        y = torch.randn(8, requires_grad=True)
        ref = gn(x, y)

        x_clone = x.detach().clone().requires_grad_(True)
        y_clone = y.detach().clone().requires_grad_(True)
        aot_fn = aot_function(fn, nop)
        res = aot_fn(x_clone, y_clone)

        # Run backward
        ref.sum().backward()
        res.sum().backward()

        self.assertEqual(ref, res)
        self.assertEqual(x.grad, x_clone.grad)
        self.assertEqual(y.grad, y_clone.grad)

    def test_multiple(self):
        @nested_compile_region
        def cos(x):
            return torch.cos(x)

        @nested_compile_region
        def sin(x):
            return torch.sin(x)

        def fn(x):
            a = cos(x)
            b = sin(a)
            return cos(b)

        x = torch.randn(8, requires_grad=True)
        ref = fn(x)
        aot_fn = aot_function(fn, nop)
        res = aot_fn(x)

        self.assertEqual(ref, res)

    @torch._dynamo.config.patch(inline_single_use_invoke_subgraph=False)
    def test_duplicate_backward_variants_warn_and_trace(self):
        @nested_compile_region
        def block(x):
            return torch.sin(x) * 2.0

        class Model(torch.nn.Module):
            def forward(self, x, tail):
                y0 = block(x)
                y1 = block(y0)
                z = torch.cat([y1, tail], dim=1)
                return z.square().sum()

        torch._dynamo.reset()
        backend = AotEagerAndRecordGraphs()
        with mock.patch("torch._logging.trace_structured") as trace_structured_mock:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                compiled = torch.compile(
                    Model(),
                    backend=backend,
                    fullgraph=True,
                )
                x = torch.randn(4, 3, 5, requires_grad=True)
                tail = torch.randn(4, 7, 5, requires_grad=True)
                compiled(x, tail).backward()

        self.assertEqual(len(backend.fw_graphs), 1)
        self.assertEqual(len(backend.bw_graphs), 1)
        self.assertTrue(
            any(
                "invoke_subgraph traced multiple backward graphs"
                in str(warning.message)
                for warning in caught
            )
        )

        duplicate_payloads = []
        for call in trace_structured_mock.call_args_list:
            args, kwargs = call
            if not args or args[0] != "artifact":
                continue
            metadata_fn = kwargs.get("metadata_fn")
            if metadata_fn is None and len(args) > 1:
                metadata_fn = args[1]
            if metadata_fn is None:
                continue
            metadata = metadata_fn()
            if metadata.get("name") != "invoke_subgraph_backward_duplicate":
                continue
            payload_fn = kwargs["payload_fn"]
            duplicate_payloads.append(payload_fn())

        self.assertEqual(len(duplicate_payloads), 1)
        payload = duplicate_payloads[0]
        self.assertEqual(payload["new_variant_suffix"], 1)
        self.assertEqual(payload["num_variants_for_identifier"], 2)
        self.assertEqual(
            payload["new_variant"]["backward_identifier"],
            payload["backward_identifier"],
        )
        tangent = payload["new_variant"]["tangents"][0]
        self.assertIsInstance(tangent["backward_input_name"], str)
        self.assertEqual(tangent["shape"], [4, 3, 5])
        self.assertEqual(tangent["stride"], [15, 5, 1])

    def test_make_fx_without_shape_env(self):
        """Test that make_fx with invoke_subgraph works without a ShapeEnv.

        When using FakeTensorMode without a ShapeEnv (shape_env=None),
        the invoke_subgraph HOP should not require a shape_env for inserting
        deferred runtime asserts.
        """
        from torch._higher_order_ops.invoke_subgraph import invoke_subgraph
        from torch._subclasses.fake_tensor import FakeTensorMode
        from torch.fx.experimental.proxy_tensor import make_fx

        def subgraph_fn(x, y):
            return (x * 2 + y,)

        def outer_fn(x, y):
            return invoke_subgraph(subgraph_fn, "test_subgraph", x, y)

        x = torch.randn(3, 3)
        y = torch.randn(3, 3)

        # Trace with make_fx using FakeTensorMode without a ShapeEnv
        fake_mode = FakeTensorMode()
        self.assertIsNone(fake_mode.shape_env)
        with fake_mode:
            fake_x = fake_mode.from_tensor(x)
            fake_y = fake_mode.from_tensor(y)
            traced = make_fx(outer_fn)(fake_x, fake_y)

        self.assertIn("invoke_subgraph", traced.code)


@skipIfTorchDynamo("Not a torch._dynamo test")
@torch._dynamo.config.patch(canonicalize_output_graph_node_order=True)
class TestInvokeSubgraphCompile(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def count_unique_get_attr_nodes(self, gm, args, expected):
        subgraph_attr_names = set()
        for node in gm.graph.nodes:
            if node.op == "get_attr":
                subgraph_attr_names.add(node.target)
        self.assertEqual(len(subgraph_attr_names), expected)

    def test_simple(self):
        @nested_compile_region
        def gn(x, y):
            return torch.mul(x, y)

        def fn(x, y):
            return gn(x, y)

        x = torch.randn(8, requires_grad=True)
        y = torch.randn(8, requires_grad=True)
        ref = fn(x, y)

        x_clone = x.detach().clone().requires_grad_(True)
        y_clone = y.detach().clone().requires_grad_(True)
        res = torch.compile(fn, backend="inductor", fullgraph=True)(x_clone, y_clone)

        # Run backward
        ref.sum().backward()
        res.sum().backward()

        self.assertEqual(ref, res)
        self.assertEqual(x.grad, x_clone.grad)
        self.assertEqual(y.grad, y_clone.grad)

    def test_no_tensor_operands(self):
        # Called twice, so Dynamo doesn't inline the region, and Inductor lowers
        # a subgraph call with no operands to take the device from.
        @nested_compile_region
        def table():
            return torch.arange(8, dtype=torch.float32).exp()

        def fn(x):
            return x * table() + table()

        x = torch.randn(8)
        res = torch.compile(fn, backend="inductor", fullgraph=True)(x)
        self.assertEqual(fn(x), res)

    def test_module_forward(self):
        class Mod(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.c = 5

            @nested_compile_region
            def forward(self, x, y):
                return torch.mul(x, y).sin() + self.c

        mod = Mod()

        def fn(x, y):
            return mod(x, y) + mod(x, y)

        x = torch.randn(8, requires_grad=True)
        y = torch.randn(8, requires_grad=True)
        ref = fn(x, y)

        x_clone = x.detach().clone().requires_grad_(True)
        y_clone = y.detach().clone().requires_grad_(True)
        res = torch.compile(fn, backend="inductor", fullgraph=True)(x_clone, y_clone)

        # Run backward
        ref.sum().backward()
        res.sum().backward()

        self.assertEqual(ref, res)
        self.assertEqual(x.grad, x_clone.grad)
        self.assertEqual(y.grad, y_clone.grad)

    def test_stack_trace(self):
        # Last frame in the stack trace on invoke_subgraph should point to
        # model code, not files in torch._higher_order_ops directory.
        class Mod(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.c = 5

            @nested_compile_region
            def forward(self, x, y):
                return torch.mul(x, y).sin() + self.c

        mod = Mod()

        def fn(x, y):
            return mod(x, y) + mod(x, y)

        x = torch.randn(8)
        y = torch.randn(8)
        backend = AotEagerAndRecordGraphs()
        torch.compile(fn, backend=backend, fullgraph=True)(x, y)

        graph = backend.graphs[0]
        invoke_subgraph_nodes = graph.graph.find_nodes(
            op="call_function", target=torch._higher_order_ops.invoke_subgraph
        )
        for node in invoke_subgraph_nodes:
            stack_trace = node.meta["stack_trace"]
            if not TEST_WITH_CROSSREF:
                # Strip caret lines (e.g. "  ~~~^^^^") that 3.13+ appends
                clean = re.sub(r"\n[ ~^]*[~^][ ~^]*(?=\n|\Z)", "", stack_trace)
                self.assertTrue(clean.endswith("return mod(x, y) + mod(x, y)\n"))

    def test_gen_schema(self):
        class Mod(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.c = 5

            @nested_compile_region
            def forward(self, x, y):
                return torch.mul(x, y).sin() + self.c

        mod = Mod()

        def fn(x, y):
            return mod(x, y) + mod(x, y)

        x = torch.randn(8, requires_grad=True)
        y = torch.randn(8, requires_grad=True)

        x_clone = x.detach().clone().requires_grad_(True)
        y_clone = y.detach().clone().requires_grad_(True)
        backend = AotEagerAndRecordGraphs()
        res = torch.compile(fn, backend=backend, fullgraph=True)(x_clone, y_clone)
        res.sum().backward()

        self.assertEqual(len(backend.fw_graphs), 1)
        self.assertEqual(len(backend.bw_graphs), 1)
        fw_schema = find_hop_schema(
            backend.fw_graphs[0], torch.ops.higher_order.invoke_subgraph
        )
        bw_schema = find_hop_schema(
            backend.bw_graphs[0], torch.ops.higher_order.invoke_subgraph
        )
        self.assertExpectedInline(
            str(fw_schema[0]),
            """invoke_subgraph(Any subgraph, str identifier, Tensor arg0, Tensor arg1) -> (Tensor, Tensor, Tensor)""",
        )
        self.assertExpectedInline(
            str(fw_schema[1]),
            """invoke_subgraph(Any subgraph, str identifier, Tensor arg0, Tensor arg1) -> (Tensor, Tensor, Tensor)""",
        )
        self.assertExpectedInline(
            str(bw_schema[0]),
            """invoke_subgraph(Any subgraph, str identifier, Tensor arg0, Tensor arg1, Tensor arg2) -> (Tensor, Tensor)""",
        )
        self.assertExpectedInline(
            str(bw_schema[1]),
            """invoke_subgraph(Any subgraph, str identifier, Tensor arg0, Tensor arg1, Tensor arg2) -> (Tensor, Tensor)""",
        )

    def test_gen_schema_with_buffer_mutation(self):
        class Mod(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.c = 5
                self.register_buffer("buf", torch.ones(8, requires_grad=False))

            @nested_compile_region
            def forward(self, x, y):
                self.buf.add_(1)
                return torch.mul(x, y).sin() + self.c + self.buf

        mod_ref = Mod()
        mod = Mod()

        def fn(mod, x, y):
            return mod(x, y) + mod(x, y)

        x = torch.randn(8, requires_grad=True)
        y = torch.randn(8, requires_grad=True)
        ref = fn(mod_ref, x, y)

        x_clone = x.detach().clone().requires_grad_(True)
        y_clone = y.detach().clone().requires_grad_(True)
        backend = EagerAndRecordGraphs()
        with (
            torch.no_grad(),
        ):
            res = torch.compile(fn, backend=backend, fullgraph=True)(
                mod, x_clone, y_clone
            )

        self.assertEqual(len(backend.graphs), 1)
        fw_schema = find_hop_schema(
            backend.graphs[0], torch.ops.higher_order.invoke_subgraph
        )
        if not TEST_WITH_CROSSREF:
            self.assertExpectedInline(
                normalize_gm(backend.graphs[0].print_readable(print_output=False)),
                """\
class GraphModule(torch.nn.Module):
    def forward(self, L_mod_buffers_buf_: "f32[8]", L_x_: "f32[8]", L_y_: "f32[8]"):
        l_mod_buffers_buf_ = L_mod_buffers_buf_
        l_x_ = L_x_
        l_y_ = L_y_

        subgraph_0 = self.subgraph_0
        invoke_subgraph = torch.ops.higher_order.invoke_subgraph(subgraph_0, 'subgraph_0', l_mod_buffers_buf_, l_x_, l_y_);  subgraph_0 = None
        getitem: "f32[8]" = invoke_subgraph[0];  invoke_subgraph = None
        subgraph_1 = self.subgraph_0
        invoke_subgraph_1 = torch.ops.higher_order.invoke_subgraph(subgraph_1, 'subgraph_0', l_mod_buffers_buf_, l_x_, l_y_);  subgraph_1 = l_mod_buffers_buf_ = l_x_ = l_y_ = None
        getitem_1: "f32[8]" = invoke_subgraph_1[0];  invoke_subgraph_1 = None
        add: "f32[8]" = getitem + getitem_1;  getitem = getitem_1 = None
        return (add,)

    class subgraph_0(torch.nn.Module):
        def forward(self, l_mod_buffers_buf_: "f32[8]", l_x_: "f32[8]", l_y_: "f32[8]"):
            add_: "f32[8]" = l_mod_buffers_buf_.add_(1);  add_ = None

            mul: "f32[8]" = torch.mul(l_x_, l_y_);  l_x_ = l_y_ = None
            sin: "f32[8]" = mul.sin();  mul = None
            add: "f32[8]" = sin + 5;  sin = None
            add_1: "f32[8]" = add + l_mod_buffers_buf_;  add = l_mod_buffers_buf_ = None
            return (add_1,)
""",
            )
        self.assertExpectedInline(
            str(fw_schema[0]),
            """invoke_subgraph(Any subgraph, str identifier, Tensor(a2!) arg0, Tensor arg1, Tensor arg2) -> ((Tensor))""",
        )
        self.assertExpectedInline(
            str(fw_schema[1]),
            """invoke_subgraph(Any subgraph, str identifier, Tensor(a2!) arg0, Tensor arg1, Tensor arg2) -> ((Tensor))""",
        )
        self.assertEqual(res, ref)
        self.assertEqual(mod.buf, mod_ref.buf)

    def test_auto_functionalize(self):
        class Mod(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.c = 5
                self.register_buffer("buf", torch.ones(8, requires_grad=False))

            @nested_compile_region
            def forward(self, x, y):
                return torch.mul(x, y).sin() * self.c * self.buf

        mod_ref = Mod()
        mod = Mod()

        def fn(mod, x, y):
            return mod(x, y) + mod(x, y)

        x = torch.randn(8, requires_grad=True)
        y = torch.randn(8, requires_grad=True)
        ref = fn(mod_ref, x, y)

        x_clone = x.detach().clone().requires_grad_(True)
        y_clone = y.detach().clone().requires_grad_(True)
        backend = AotEagerAndRecordGraphs()
        res = torch.compile(fn, backend=backend, fullgraph=True)(mod, x_clone, y_clone)
        res.sum().backward()
        self.assertEqual(len(backend.fw_graphs), 1)
        self.assertEqual(len(backend.bw_graphs), 1)
        self.assertEqual(ref, res)
        self.assertExpectedInline(
            normalize_gm(backend.fw_graphs[0].print_readable(print_output=False)),
            """\
class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[8]", primals_2: "f32[8]", primals_3: "f32[8]"):
        partitioned_fw_subgraph_0_0 = self.partitioned_fw_subgraph_0_0
        invoke_subgraph_4 = torch.ops.higher_order.invoke_subgraph(partitioned_fw_subgraph_0_0, 'partitioned_fw_subgraph_0_0', primals_2, primals_3, primals_1);  partitioned_fw_subgraph_0_0 = None
        getitem_12: "f32[8]" = invoke_subgraph_4[3]
        getitem_11: "f32[8]" = invoke_subgraph_4[2]
        getitem_10: "f32[8]" = invoke_subgraph_4[1]
        getitem: "f32[8]" = invoke_subgraph_4[0];  invoke_subgraph_4 = None
        partitioned_fw_subgraph_0_1 = self.partitioned_fw_subgraph_0_0
        invoke_subgraph_6 = torch.ops.higher_order.invoke_subgraph(partitioned_fw_subgraph_0_1, 'partitioned_fw_subgraph_0_0', primals_2, primals_3, primals_1);  partitioned_fw_subgraph_0_1 = primals_2 = primals_3 = primals_1 = None
        getitem_15: "f32[8]" = invoke_subgraph_6[3]
        getitem_14: "f32[8]" = invoke_subgraph_6[2]
        getitem_13: "f32[8]" = invoke_subgraph_6[1]
        getitem_1: "f32[8]" = invoke_subgraph_6[0];  invoke_subgraph_6 = None
        add: "f32[8]" = torch.ops.aten.add.Tensor(getitem, getitem_1);  getitem = getitem_1 = None
        return (add, getitem_12, getitem_11, getitem_10, getitem_15, getitem_14, getitem_13)
    class partitioned_fw_subgraph_0_0(torch.nn.Module):
        def forward(self, primals_0: "f32[8]", primals_1: "f32[8]", primals_2: "f32[8]"):
            mul: "f32[8]" = torch.ops.aten.mul.Tensor(primals_0, primals_1)
            sin: "f32[8]" = torch.ops.aten.sin.default(mul);  mul = None
            mul_1: "f32[8]" = torch.ops.aten.mul.Tensor(sin, 5);  sin = None
            mul_2: "f32[8]" = torch.ops.aten.mul.Tensor(mul_1, primals_2);  mul_1 = None
            return (mul_2, primals_0, primals_1, primals_2)""",
            ignore_empty_lines=True,
        )
        self.assertExpectedInline(
            normalize_gm(backend.bw_graphs[0].print_readable(print_output=False)),
            """\
class GraphModule(torch.nn.Module):
    def forward(self, getitem_12: "f32[8]", getitem_11: "f32[8]", getitem_10: "f32[8]", getitem_15: "f32[8]", getitem_14: "f32[8]", getitem_13: "f32[8]", tangents_1: "f32[8]"):
        partitioned_bw_subgraph_0_1 = self.partitioned_bw_subgraph_0_0
        invoke_subgraph_7 = torch.ops.higher_order.invoke_subgraph(partitioned_bw_subgraph_0_1, 'partitioned_bw_subgraph_0_0', getitem_13, getitem_14, getitem_15, tangents_1);  partitioned_bw_subgraph_0_1 = getitem_13 = getitem_14 = getitem_15 = None
        getitem_2: "f32[8]" = invoke_subgraph_7[0]
        getitem_3: "f32[8]" = invoke_subgraph_7[1];  invoke_subgraph_7 = None
        partitioned_bw_subgraph_0_0 = self.partitioned_bw_subgraph_0_0
        invoke_subgraph_5 = torch.ops.higher_order.invoke_subgraph(partitioned_bw_subgraph_0_0, 'partitioned_bw_subgraph_0_0', getitem_10, getitem_11, getitem_12, tangents_1);  partitioned_bw_subgraph_0_0 = getitem_10 = getitem_11 = getitem_12 = tangents_1 = None
        getitem_6: "f32[8]" = invoke_subgraph_5[0]
        getitem_7: "f32[8]" = invoke_subgraph_5[1];  invoke_subgraph_5 = None
        add_1: "f32[8]" = torch.ops.aten.add.Tensor(getitem_2, getitem_6);  getitem_2 = getitem_6 = None
        add_2: "f32[8]" = torch.ops.aten.add.Tensor(getitem_3, getitem_7);  getitem_3 = getitem_7 = None
        return (None, add_1, add_2)
    class partitioned_bw_subgraph_0_0(torch.nn.Module):
        def forward(self, primals_0: "f32[8]", primals_1: "f32[8]", primals_2: "f32[8]", tangents_0: "f32[8]"):
            mul_3: "f32[8]" = torch.ops.aten.mul.Tensor(tangents_0, primals_2);  tangents_0 = primals_2 = None
            mul_4: "f32[8]" = torch.ops.aten.mul.Tensor(mul_3, 5);  mul_3 = None
            mul: "f32[8]" = torch.ops.aten.mul.Tensor(primals_0, primals_1)
            cos: "f32[8]" = torch.ops.aten.cos.default(mul);  mul = None
            mul_5: "f32[8]" = torch.ops.aten.mul.Tensor(mul_4, cos);  mul_4 = cos = None
            mul_6: "f32[8]" = torch.ops.aten.mul.Tensor(mul_5, primals_0);  primals_0 = None
            mul_7: "f32[8]" = torch.ops.aten.mul.Tensor(mul_5, primals_1);  mul_5 = primals_1 = None
            return (mul_7, mul_6, None)""",
            ignore_empty_lines=True,
        )

    def test_buffer_mutation_works_under_no_grad(self):
        class Mod(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("buf", torch.ones(8, requires_grad=False))

            @nested_compile_region
            def forward(self, x, y):
                self.buf.add_(1)
                return torch.mul(x, y).sin() * self.buf

        mod_ref = Mod()
        mod = Mod()

        def fn(mod, x, y):
            return mod(x, y) + mod(x, y)

        x = torch.randn(8, requires_grad=True)
        y = torch.randn(8, requires_grad=True)
        ref = fn(mod_ref, x, y)

        x_clone = x.detach().clone().requires_grad_(True)
        y_clone = y.detach().clone().requires_grad_(True)
        with torch.no_grad():
            res = torch.compile(fn, fullgraph=True)(mod, x_clone, y_clone)
        self.assertEqual(ref, res)
        self.assertEqual(mod_ref.buf, mod.buf)

        mod = Mod()
        x_clone = x.detach().clone().requires_grad_(True)
        y_clone = y.detach().clone().requires_grad_(True)
        with torch.inference_mode():
            res = torch.compile(fn, fullgraph=True)(mod, x_clone, y_clone)
        self.assertEqual(ref, res)
        self.assertEqual(mod_ref.buf, mod.buf)

        mod = Mod()
        x_clone = x.detach().clone().requires_grad_(False)
        y_clone = y.detach().clone().requires_grad_(False)
        res = torch.compile(fn, fullgraph=True)(mod, x_clone, y_clone)
        self.assertEqual(ref, res)
        self.assertEqual(mod_ref.buf, mod.buf)

    def test_buffer_mutation_errors_under_training(self):
        class Mod(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("buf", torch.ones(8, requires_grad=False))

            @nested_compile_region
            def forward(self, x, y):
                self.buf.add_(1)
                return torch.mul(x, y).sin() * self.buf

        mod = Mod()

        def fn(mod, x, y):
            return mod(x, y) + mod(x, y)

        x = torch.randn(8, requires_grad=True)
        y = torch.randn(8, requires_grad=True)
        with self.assertRaisesRegex(
            RuntimeError,
            "does not currently support training with in-place input or buffer mutations",
        ):
            torch.compile(fn, backend="inductor", fullgraph=True)(mod, x, y)

    def test_list(self):
        @nested_compile_region
        def gn(x, y):
            return [torch.mul(x, y), torch.add(x, y)]

        def fn(x, y):
            lst = gn(x, y)
            lst.append(torch.sin(x))
            return lst[0] + lst[1] + lst[2]

        x = torch.randn(8, requires_grad=True)
        y = torch.randn(8, requires_grad=True)
        ref = fn(x, y)

        x_clone = x.detach().clone().requires_grad_(True)
        y_clone = y.detach().clone().requires_grad_(True)
        res = torch.compile(fn, backend="inductor", fullgraph=True)(x_clone, y_clone)

        # Run backward
        ref.sum().backward()
        res.sum().backward()

        self.assertEqual(ref, res)
        self.assertEqual(x.grad, x_clone.grad)
        self.assertEqual(y.grad, y_clone.grad)

    def test_tuple_of_tuple(self):
        @nested_compile_region
        def gn(x, y):
            return ((torch.mul(x, y),), torch.add(x, y))

        def fn(x, y):
            tup = gn(x, y)
            return tup[0][0] + tup[1]

        x = torch.randn(8, requires_grad=True)
        y = torch.randn(8, requires_grad=True)
        ref = fn(x, y)

        x_clone = x.detach().clone().requires_grad_(True)
        y_clone = y.detach().clone().requires_grad_(True)
        res = torch.compile(fn, backend="inductor", fullgraph=True)(x_clone, y_clone)

        # Run backward
        ref.sum().backward()
        res.sum().backward()

        self.assertEqual(ref, res)
        self.assertEqual(x.grad, x_clone.grad)
        self.assertEqual(y.grad, y_clone.grad)

    @unittest.skip("FunctionCtx ops is not cacheable right now")
    def test_differing_strides_for_grad_outs(self):
        class CustomOp(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                return torch.sin(x)

            @staticmethod
            def backward(ctx, grad_out):
                a = grad_out.view(12, 5)
                return torch.cos(torch.reshape(a, (3, 4, 5)))

        @nested_compile_region
        def gn(x):
            return CustomOp.apply(x)

        def fn(x):
            a = gn(x)
            # Force stride changes so that backward view causes a failure if
            # contiguous not called.
            b = torch.permute(a, (0, 2, 1))
            return b

        x = torch.randn(3, 4, 5, requires_grad=True)
        ref = torch.permute(gn(x), (0, 2, 1))

        x_clone = x.clone().detach().requires_grad_(True)
        opt_fn = torch.compile(fn, backend="aot_eager")
        res = opt_fn(x_clone)

        # Run backward
        ref.sum().backward()
        res.sum().backward()

        self.assertEqual(ref, res)
        self.assertEqual(x.grad, x_clone.grad)

    def test_symint_from_fwd_to_bwd(self):
        @nested_compile_region
        def gn(x, y):
            a = torch.sum(x, (1,), keepdim=True).view(y.shape[1], y.shape[0])
            return torch.matmul(a, y)

        def fn(x, y):
            return gn(x, y)

        opt_fn = torch.compile(fn, backend="inductor", fullgraph=True)

        x = torch.randn(64, 1, requires_grad=True)
        y = torch.randn(8, 8, requires_grad=True)
        ref = fn(x, y)
        res = opt_fn(x, y)
        self.assertEqual(ref, res)

        x = torch.randn(256, 1, requires_grad=True)
        y = torch.randn(16, 16, requires_grad=True)
        ref = fn(x, y)
        res = opt_fn(x, y)
        self.assertEqual(ref, res)
        res.sum().backward()

        x = torch.randn(16, 1, requires_grad=True)
        y = torch.randn(4, 4, requires_grad=True)
        ref = fn(x, y)
        res = opt_fn(x, y)
        self.assertEqual(ref, res)
        res.sum().backward()

    @inductor_config.patch("fx_graph_cache", False)
    @torch._dynamo.config.patch(inline_single_use_invoke_subgraph=False)
    def test_dropout_checks_joint_graph(self):
        # `dropout` tests that joint graph passes (not just partitioner) is ran
        # on the hop graphs. Inductor rng functionalization happens in the joint
        # graph passes. Without running joint graph passes, we would get an
        # error like AssertionError: should have been handled in
        # replace_random.py
        @nested_compile_region
        def gn(x):
            return torch.nn.functional.dropout(torch.sin(x), p=0.5)

        @nested_compile_region
        def hn(x):
            return torch.sin(x)

        def fn(x):
            return gn(x) + hn(x)

        x = torch.randn(8, requires_grad=True)
        # Difficult to check the results here because we random does not match
        # between eager and Triton.
        backend = InductorAndRecordGraphs()
        res = torch.compile(fn, backend=backend, fullgraph=True)(x)
        res.sum().backward()

        if not TEST_WITH_CROSSREF:
            self.assertExpectedInline(
                normalize_gm(
                    backend.inductor_graphs[0].print_readable(print_output=False)
                ),
                """\
class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[8]"):
        partitioned_fw_subgraph_0_0 = self.partitioned_fw_subgraph_0_0
        invoke_subgraph_4 = torch.ops.higher_order.invoke_subgraph(partitioned_fw_subgraph_0_0, 'partitioned_fw_subgraph_0_0', primals_1);  partitioned_fw_subgraph_0_0 = None
        getitem_7: "b8[8]" = invoke_subgraph_4[2]
        getitem_6: "f32[8]" = invoke_subgraph_4[1]
        getitem: "f32[8]" = invoke_subgraph_4[0];  invoke_subgraph_4 = None
        partitioned_fw_subgraph_1_0 = self.partitioned_fw_subgraph_1_0
        invoke_subgraph_6 = torch.ops.higher_order.invoke_subgraph(partitioned_fw_subgraph_1_0, 'partitioned_fw_subgraph_1_0', primals_1);  partitioned_fw_subgraph_1_0 = primals_1 = None
        getitem_8: "f32[8]" = invoke_subgraph_6[1]
        getitem_1: "f32[8]" = invoke_subgraph_6[0];  invoke_subgraph_6 = None

        add: "f32[8]" = torch.ops.aten.add.Tensor(getitem, getitem_1);  getitem = getitem_1 = None
        return (add, getitem_7, getitem_6, getitem_8)

    class partitioned_fw_subgraph_0_0(torch.nn.Module):
        def forward(self, primals_0: "f32[8]"):
            sin: "f32[8]" = torch.ops.aten.sin.default(primals_0)

            inductor_seeds_default: "i64[1]" = torch.ops.prims.inductor_seeds.default(1, device(type='cpu'))

            inductor_lookup_seed_default: "i64[]" = torch.ops.prims.inductor_lookup_seed.default(inductor_seeds_default, 0);  inductor_seeds_default = None
            inductor_random_default: "f32[8]" = torch.ops.prims.inductor_random.default([8], inductor_lookup_seed_default, 'rand');  inductor_lookup_seed_default = None
            gt: "b8[8]" = torch.ops.aten.gt.Scalar(inductor_random_default, 0.5);  inductor_random_default = None
            mul: "f32[8]" = torch.ops.aten.mul.Tensor(gt, sin);  sin = None
            mul_1: "f32[8]" = torch.ops.aten.mul.Tensor(mul, 2.0);  mul = None
            return (mul_1, primals_0, gt)

    class partitioned_fw_subgraph_1_0(torch.nn.Module):
        def forward(self, primals_0: "f32[8]"):
            sin: "f32[8]" = torch.ops.aten.sin.default(primals_0)
            return (sin, primals_0)
""",
                ignore_empty_lines=True,
            )

    @torch._dynamo.config.patch(inline_single_use_invoke_subgraph=False)
    @inductor_config.patch("fx_graph_cache", False)
    def test_dropout_checks_joint_graph_inference(self):
        # Checks that joint graph results in inductor seeds for just the inference graph
        @nested_compile_region
        def gn(x):
            return torch.nn.functional.dropout(torch.sin(x), p=0.5)

        def fn(x):
            return gn(x)

        backend = InductorAndRecordGraphs()
        x = torch.randn(8, requires_grad=False)
        torch.compile(fn, backend=backend, fullgraph=True)(x)

        if not TEST_WITH_CROSSREF:
            self.assertExpectedInline(
                normalize_gm(
                    backend.inductor_graphs[0].print_readable(print_output=False)
                ),
                """\
class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[8]"):
        repeated_subgraph0 = self.repeated_subgraph0
        invoke_subgraph = torch.ops.higher_order.invoke_subgraph(repeated_subgraph0, 'subgraph_0', arg0_1);  repeated_subgraph0 = arg0_1 = None
        getitem: "f32[8]" = invoke_subgraph[0];  invoke_subgraph = None
        return (getitem,)

    class repeated_subgraph0(torch.nn.Module):
        def forward(self, arg0_1: "f32[8]"):
            inductor_seeds_default: "i64[1]" = torch.ops.prims.inductor_seeds.default(1, device(type='cpu'))

            inductor_lookup_seed_default: "i64[]" = torch.ops.prims.inductor_lookup_seed.default(inductor_seeds_default, 0);  inductor_seeds_default = None
            inductor_random_default: "f32[8]" = torch.ops.prims.inductor_random.default([8], inductor_lookup_seed_default, 'rand');  inductor_lookup_seed_default = None
            gt: "b8[8]" = torch.ops.aten.gt.Scalar(inductor_random_default, 0.5);  inductor_random_default = None
            sin: "f32[8]" = torch.ops.aten.sin.default(arg0_1);  arg0_1 = None
            mul: "f32[8]" = torch.ops.aten.mul.Tensor(gt, sin);  gt = sin = None
            mul_1: "f32[8]" = torch.ops.aten.mul.Tensor(mul, 2.0);  mul = None
            return (mul_1,)
""",
                ignore_empty_lines=True,
            )

    def test_dedupe(self):
        @nested_compile_region
        def gn(x, y):
            return torch.mul(x, y)

        def fn(x, y):
            a = gn(x, y)
            return gn(a, y)

        x = torch.randn(8, requires_grad=True)
        y = torch.randn(8, requires_grad=True)
        ref = fn(x, y)

        x_clone = x.detach().clone().requires_grad_(True)
        y_clone = y.detach().clone().requires_grad_(True)
        backend = AotEagerAndRecordGraphs()
        res = torch.compile(fn, backend=backend, fullgraph=True)(x_clone, y_clone)

        # Run backward
        ref.sum().backward()
        res.sum().backward()

        self.assertEqual(ref, res)
        self.assertEqual(x.grad, x_clone.grad)
        self.assertEqual(y.grad, y_clone.grad)

        # Check that the Dynamo and AOT graphs have just one subgraph module
        self.assertEqual(len(backend.graphs), 1)
        self.assertEqual(len(backend.fw_graphs), 1)
        self.assertEqual(len(backend.bw_graphs), 1)
        self.count_unique_get_attr_nodes(backend.graphs[0], [], 1)
        self.count_unique_get_attr_nodes(backend.fw_graphs[0], [], 1)
        self.count_unique_get_attr_nodes(backend.bw_graphs[0], [], 1)

        if not TEST_WITH_CROSSREF:
            self.assertExpectedInline(
                normalize_gm(backend.graphs[0].print_readable(print_output=False)),
                """\
class GraphModule(torch.nn.Module):
    def forward(self, L_x_: "f32[8]", L_y_: "f32[8]"):
        l_x_ = L_x_
        l_y_ = L_y_

        subgraph_0 = self.subgraph_0
        invoke_subgraph = torch.ops.higher_order.invoke_subgraph(subgraph_0, 'subgraph_0', l_x_, l_y_);  subgraph_0 = l_x_ = None
        getitem: "f32[8]" = invoke_subgraph[0];  invoke_subgraph = None

        subgraph_1 = self.subgraph_0
        invoke_subgraph_1 = torch.ops.higher_order.invoke_subgraph(subgraph_1, 'subgraph_0', getitem, l_y_);  subgraph_1 = getitem = l_y_ = None
        getitem_1: "f32[8]" = invoke_subgraph_1[0];  invoke_subgraph_1 = None
        return (getitem_1,)

    class subgraph_0(torch.nn.Module):
        def forward(self, l_x_: "f32[8]", l_y_: "f32[8]"):
            mul: "f32[8]" = torch.mul(l_x_, l_y_);  l_x_ = l_y_ = None
            return (mul,)
""",
            )

        self.assertExpectedInline(
            normalize_gm(backend.fw_graphs[0].print_readable(print_output=False)),
            """\
class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[8]", primals_2: "f32[8]"):
        partitioned_fw_subgraph_0_0 = self.partitioned_fw_subgraph_0_0
        invoke_subgraph_4 = torch.ops.higher_order.invoke_subgraph(partitioned_fw_subgraph_0_0, 'partitioned_fw_subgraph_0_0', primals_1, primals_2);  partitioned_fw_subgraph_0_0 = primals_1 = None
        getitem_9: "f32[8]" = invoke_subgraph_4[2]
        getitem_8: "f32[8]" = invoke_subgraph_4[1]
        getitem: "f32[8]" = invoke_subgraph_4[0];  invoke_subgraph_4 = None

        partitioned_fw_subgraph_0_1 = self.partitioned_fw_subgraph_0_0
        invoke_subgraph_6 = torch.ops.higher_order.invoke_subgraph(partitioned_fw_subgraph_0_1, 'partitioned_fw_subgraph_0_0', getitem, primals_2);  partitioned_fw_subgraph_0_1 = getitem = primals_2 = None
        getitem_11: "f32[8]" = invoke_subgraph_6[2]
        getitem_10: "f32[8]" = invoke_subgraph_6[1]
        getitem_1: "f32[8]" = invoke_subgraph_6[0];  invoke_subgraph_6 = None
        return (getitem_1, getitem_9, getitem_8, getitem_11, getitem_10)

    class partitioned_fw_subgraph_0_0(torch.nn.Module):
        def forward(self, primals_0: "f32[8]", primals_1: "f32[8]"):
            mul: "f32[8]" = torch.ops.aten.mul.Tensor(primals_0, primals_1)
            return (mul, primals_0, primals_1)
""",
            ignore_empty_lines=True,
        )

    def test_no_raise_on_reparameterize_module(self):
        mod = torch.nn.Linear(10, 10)
        params = dict(mod.named_parameters())
        buffers = dict(mod.named_buffers())
        params_and_buffers = {
            **dict(params),
            **dict(buffers),
        }

        @nested_compile_region
        def gn(x):
            return torch.func.functional_call(
                mod, parameter_and_buffer_dicts=params_and_buffers, args=(x,)
            )

        def fn(x):
            return gn(x) + gn(x)

        x = torch.randn(10, 10)
        ref = fn(x)
        backend = AotEagerAndRecordGraphs()
        opt_fn = torch.compile(fn, backend=backend, fullgraph=True)
        with mock.patch(
            "torch._dynamo.variables.higher_order_ops.InvokeSubgraphHigherOrderVariable.allow_side_effects",
            False,
        ):
            res = opt_fn(x)

        self.assertEqual(ref, res)

        if not TEST_WITH_CROSSREF:
            self.assertExpectedInline(
                normalize_gm(backend.graphs[0].print_readable(print_output=False)),
                """\
class GraphModule(torch.nn.Module):
    def forward(self, L_gn_closure_0_cell_contents_closure_0_cell_contents_parameters_bias_: "f32[10]", L_gn_closure_0_cell_contents_closure_0_cell_contents_parameters_weight_: "f32[10, 10]", L_x_: "f32[10, 10]"):
        l_gn_closure_0_cell_contents_closure_0_cell_contents_parameters_bias_ = L_gn_closure_0_cell_contents_closure_0_cell_contents_parameters_bias_
        l_gn_closure_0_cell_contents_closure_0_cell_contents_parameters_weight_ = L_gn_closure_0_cell_contents_closure_0_cell_contents_parameters_weight_
        l_x_ = L_x_

        subgraph_0 = self.subgraph_0
        invoke_subgraph = torch.ops.higher_order.invoke_subgraph(subgraph_0, 'subgraph_0', l_x_, l_gn_closure_0_cell_contents_closure_0_cell_contents_parameters_weight_, l_gn_closure_0_cell_contents_closure_0_cell_contents_parameters_bias_);  subgraph_0 = None
        getitem: "f32[10, 10]" = invoke_subgraph[0];  invoke_subgraph = None
        subgraph_1 = self.subgraph_0
        invoke_subgraph_1 = torch.ops.higher_order.invoke_subgraph(subgraph_1, 'subgraph_0', l_x_, l_gn_closure_0_cell_contents_closure_0_cell_contents_parameters_weight_, l_gn_closure_0_cell_contents_closure_0_cell_contents_parameters_bias_);  subgraph_1 = l_x_ = l_gn_closure_0_cell_contents_closure_0_cell_contents_parameters_weight_ = l_gn_closure_0_cell_contents_closure_0_cell_contents_parameters_bias_ = None
        getitem_1: "f32[10, 10]" = invoke_subgraph_1[0];  invoke_subgraph_1 = None
        add: "f32[10, 10]" = getitem + getitem_1;  getitem = getitem_1 = None
        return (add,)

    class subgraph_0(torch.nn.Module):
        def forward(self, l_x_: "f32[10, 10]", l_gn_closure_0_cell_contents_closure_0_cell_contents_parameters_weight_: "f32[10, 10]", l_gn_closure_0_cell_contents_closure_0_cell_contents_parameters_bias_: "f32[10]"):
            linear: "f32[10, 10]" = torch._C._nn.linear(l_x_, l_gn_closure_0_cell_contents_closure_0_cell_contents_parameters_weight_, l_gn_closure_0_cell_contents_closure_0_cell_contents_parameters_bias_);  l_x_ = l_gn_closure_0_cell_contents_closure_0_cell_contents_parameters_weight_ = l_gn_closure_0_cell_contents_closure_0_cell_contents_parameters_bias_ = None
            return (linear,)
""",
            )

        self.assertExpectedInline(
            normalize_gm(backend.fw_graphs[0].print_readable(print_output=False)),
            """\
class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[10]", primals_2: "f32[10, 10]", primals_3: "f32[10, 10]"):
        partitioned_fw_subgraph_0_0 = self.partitioned_fw_subgraph_0_0
        invoke_subgraph_4 = torch.ops.higher_order.invoke_subgraph(partitioned_fw_subgraph_0_0, 'partitioned_fw_subgraph_0_0', primals_3, primals_2, primals_1);  partitioned_fw_subgraph_0_0 = None
        getitem_10: "f32[10, 10]" = invoke_subgraph_4[1]
        getitem: "f32[10, 10]" = invoke_subgraph_4[0];  invoke_subgraph_4 = None
        partitioned_fw_subgraph_0_1 = self.partitioned_fw_subgraph_0_0
        invoke_subgraph_6 = torch.ops.higher_order.invoke_subgraph(partitioned_fw_subgraph_0_1, 'partitioned_fw_subgraph_0_0', primals_3, primals_2, primals_1);  partitioned_fw_subgraph_0_1 = primals_3 = primals_2 = primals_1 = None
        getitem_11: "f32[10, 10]" = invoke_subgraph_6[1]
        getitem_1: "f32[10, 10]" = invoke_subgraph_6[0];  invoke_subgraph_6 = None
        add: "f32[10, 10]" = torch.ops.aten.add.Tensor(getitem, getitem_1);  getitem = getitem_1 = None
        return (add, getitem_10, getitem_11)
    class partitioned_fw_subgraph_0_0(torch.nn.Module):
        def forward(self, primals_0: "f32[10, 10]", primals_1: "f32[10, 10]", primals_2: "f32[10]"):
            t: "f32[10, 10]" = torch.ops.aten.t.default(primals_1);  primals_1 = None
            addmm: "f32[10, 10]" = torch.ops.aten.addmm.default(primals_2, primals_0, t);  primals_2 = t = None
            return (addmm, primals_0)""",
            ignore_empty_lines=True,
        )

    def test_raise_with_reparameterize_but_module_mutation(self):
        foo = 0

        class Mod(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(10, 10)

            def forward(self, x):
                nonlocal foo
                foo = 1
                return self.linear(x)

        mod = Mod()
        params = dict(mod.named_parameters())
        buffers = dict(mod.named_buffers())
        params_and_buffers = {
            **dict(params),
            **dict(buffers),
        }

        @nested_compile_region
        def gn(x):
            return torch.func.functional_call(
                mod, parameter_and_buffer_dicts=params_and_buffers, args=(x,)
            )

        def fn(x):
            return gn(x) + gn(x)

        x = torch.randn(10, 10)
        backend = AotEagerAndRecordGraphs()
        opt_fn = torch.compile(fn, backend=backend, fullgraph=True)
        with mock.patch(
            "torch._dynamo.variables.higher_order_ops.InvokeSubgraphHigherOrderVariable.allow_side_effects",
            False,
        ):
            with self.assertRaisesRegex(
                RuntimeError,
                r"Higher Order Operator: torch\.ops\.higher_order\.invoke_subgraph",
            ):
                opt_fn(x)

    @torch._dynamo.config.patch(inline_single_use_invoke_subgraph=False)
    def test_dce(self):
        @nested_compile_region
        def gn(x):
            x = torch.sin(x)
            # should be dce'd
            y = torch.cos(x)  # noqa: F841
            return x

        def fn(x):
            return gn(x)

        backend = AotEagerAndRecordGraphs()
        torch.compile(fn, backend=backend, fullgraph=True)(
            torch.randn(4, requires_grad=False)
        )

        if not TEST_WITH_CROSSREF:
            self.assertExpectedInline(
                normalize_gm(backend.fw_graphs[0].print_readable(print_output=False)),
                """\
class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[4]"):
        repeated_subgraph0 = self.repeated_subgraph0
        invoke_subgraph = torch.ops.higher_order.invoke_subgraph(repeated_subgraph0, 'subgraph_0', arg0_1);  repeated_subgraph0 = arg0_1 = None
        getitem: "f32[4]" = invoke_subgraph[0];  invoke_subgraph = None
        return (getitem,)

    class repeated_subgraph0(torch.nn.Module):
        def forward(self, arg0_1: "f32[4]"):
            sin: "f32[4]" = torch.ops.aten.sin.default(arg0_1);  arg0_1 = None
            return (sin,)
""",
            )

    @torch._dynamo.config.patch(inline_single_use_invoke_subgraph=False)
    def test_dce_recursive(self):
        def fn1(x):
            a = torch.sin(x)
            _ = torch.cos(x)  # unused intermediate
            return a

        @nested_compile_region
        def fn1_checkpoint(x):
            return torch.utils.checkpoint.checkpoint(fn1, x, use_reentrant=False)

        def fn(x):
            return fn1_checkpoint(x).detach()

        x = torch.randn(8, requires_grad=True)

        with torch._dynamo.config.patch(
            skip_fwd_side_effects_in_bwd_under_checkpoint=True
        ):
            backend = EagerAndRecordGraphs()
            torch.compile(fn, backend=backend, fullgraph=True)(x)

            if not TEST_WITH_CROSSREF:
                # Verify that DCE applied recursively:
                # - invoke_subgraph subgraph should be DCE'd
                # - nested tag_activation_checkpoint subgraph should also be DCE'd (requires recursion)
                self.assertExpectedInline(
                    normalize_gm(backend.graphs[0].print_readable(print_output=False)),
                    """\
class GraphModule(torch.nn.Module):
    def forward(self, L_x_: "f32[8]"):
        l_x_ = L_x_

        subgraph_0 = self.subgraph_0
        invoke_subgraph = torch.ops.higher_order.invoke_subgraph(subgraph_0, 'subgraph_0', l_x_);  subgraph_0 = l_x_ = None
        getitem: "f32[8]" = invoke_subgraph[0];  invoke_subgraph = None
        detach: "f32[8]" = getitem.detach();  getitem = None
        return (detach,)

    class subgraph_0(torch.nn.Module):
        def forward(self, l_x_: "f32[8]"):
            wrap_body_0 = self.wrap_body_0
            tag_activation_checkpoint = torch.ops.higher_order.tag_activation_checkpoint(wrap_body_0, l_x_, use_reentrant = False);  wrap_body_0 = l_x_ = None
            getitem: "f32[8]" = tag_activation_checkpoint[0];  tag_activation_checkpoint = None
            return (getitem,)

        class wrap_body_0(torch.nn.Module):
            def forward(self, l_x_: "f32[8]"):
                a: "f32[8]" = torch.sin(l_x_)

                _: "f32[8]" = torch.cos(l_x_);  l_x_ = _ = None
                return (a,)
""",
                )

    @torch._dynamo.config.patch(inline_single_use_invoke_subgraph=False)
    def test_nonlocal_update(self):
        counter = 2

        @nested_compile_region
        def gn(x, y):
            nonlocal counter
            return (torch.mul(x, y) * counter,)

        def fn(x, y):
            nonlocal counter
            counter = 2
            a = gn(x, y)[0]
            counter = 3
            return gn(a, y)[0]

        x = torch.randn(8, requires_grad=True)
        y = torch.randn(8, requires_grad=True)
        ref = fn(x, y)

        x_clone = x.detach().clone().requires_grad_(True)
        y_clone = y.detach().clone().requires_grad_(True)
        res = torch.compile(fn, backend="inductor", fullgraph=True)(x_clone, y_clone)

        # Run backward
        ref.sum().backward()
        res.sum().backward()

        self.assertEqual(ref, res)
        self.assertEqual(x.grad, x_clone.grad)
        self.assertEqual(y.grad, y_clone.grad)

        torch._dynamo.reset()
        backend = AotEagerAndRecordGraphs()
        torch.compile(fn, backend=backend, fullgraph=True)(x_clone, y_clone)

        if not TEST_WITH_CROSSREF:
            self.assertExpectedInline(
                normalize_gm(backend.graphs[0].print_readable(print_output=False)),
                """\
class GraphModule(torch.nn.Module):
    def forward(self, L_x_: "f32[8]", L_y_: "f32[8]"):
        l_x_ = L_x_
        l_y_ = L_y_

        subgraph_0 = self.subgraph_0
        invoke_subgraph = torch.ops.higher_order.invoke_subgraph(subgraph_0, 'subgraph_0', l_x_, l_y_);  subgraph_0 = l_x_ = None
        getitem: "f32[8]" = invoke_subgraph[0];  invoke_subgraph = None

        subgraph_1 = self.subgraph_1
        invoke_subgraph_1 = torch.ops.higher_order.invoke_subgraph(subgraph_1, 'subgraph_1', getitem, l_y_);  subgraph_1 = getitem = l_y_ = None
        getitem_1: "f32[8]" = invoke_subgraph_1[0];  invoke_subgraph_1 = None
        return (getitem_1,)

    class subgraph_0(torch.nn.Module):
        def forward(self, l_x_: "f32[8]", l_y_: "f32[8]"):
            mul: "f32[8]" = torch.mul(l_x_, l_y_);  l_x_ = l_y_ = None
            mul_1: "f32[8]" = mul * 2;  mul = None
            return (mul_1,)

    class subgraph_1(torch.nn.Module):
        def forward(self, a: "f32[8]", l_y_: "f32[8]"):
            mul: "f32[8]" = torch.mul(a, l_y_);  a = l_y_ = None
            mul_1: "f32[8]" = mul * 3;  mul = None
            return (mul_1,)
""",
            )

    def test_nonlocal_list_mutation_hidden(self):
        """Test that nonlocal list mutation inside nested_compile_region is handled correctly."""

        @nested_compile_region
        def gn(x, z):
            o = torch.matmul(x, x) @ x
            out = x.sin()
            z.append(out)
            return torch.cos(torch.sin(o)), torch.sin(x)

        def fn(x):
            z = []

            outs = gn(x, z)
            out1 = outs[0]
            # Check that the extra output pytree handling is done properly
            out2 = outs[-1]

            return out1 + out2, z[0]

        x = torch.randn(4, 4, requires_grad=True)
        ref = fn(x)

        opt_fn = torch.compile(fn, backend="aot_eager", fullgraph=True)
        res = opt_fn(x)
        self.assertEqual(ref[0], res[0])
        self.assertEqual(ref[1], res[1])

    @torch._dynamo.config.patch(inline_single_use_invoke_subgraph=False)
    @inductor_config.patch("fx_graph_cache", False)
    def test_view_to_reshape(self):
        @nested_compile_region
        def gn(x):
            x = torch.sin(x)
            x = x.view(1, 8)
            return torch.sin(x)

        def fn(x):
            return gn(x)

        x = torch.randn(8, requires_grad=False)

        torch._dynamo.reset()
        backend = InductorAndRecordGraphs()
        torch.compile(fn, backend=backend, fullgraph=True)(x)

        if not TEST_WITH_CROSSREF:
            self.assertExpectedInline(
                normalize_gm(
                    backend.inductor_graphs[0].print_readable(print_output=False)
                ),
                """\
class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[8]"):
        repeated_subgraph0 = self.repeated_subgraph0
        invoke_subgraph = torch.ops.higher_order.invoke_subgraph(repeated_subgraph0, 'subgraph_0', arg0_1);  repeated_subgraph0 = arg0_1 = None
        getitem: "f32[1, 8]" = invoke_subgraph[0];  invoke_subgraph = None
        return (getitem,)

    class repeated_subgraph0(torch.nn.Module):
        def forward(self, arg0_1: "f32[8]"):
            sin: "f32[8]" = torch.ops.aten.sin.default(arg0_1);  arg0_1 = None

            view: "f32[1, 8]" = torch.ops.aten.reshape.default(sin, [1, 8]);  sin = None

            sin_1: "f32[1, 8]" = torch.ops.aten.sin.default(view);  view = None
            return (sin_1,)
""",
            )

    def test_normalize_gm(self):
        @nested_compile_region
        def gn(x, y):
            # Different graph give different names to intermediate nodes
            for _ in range(5):
                x = x * y
            return x

        def fn(x, y):
            for _ in range(5):
                x = gn(x, y)
            return x

        backend = AotEagerAndRecordGraphs()
        opt_fn = torch.compile(fn, backend=backend, fullgraph=True)

        x = torch.randn(8, requires_grad=True)
        y = torch.randn(8, requires_grad=True)

        opt_fn(x, y)

        if not TEST_WITH_CROSSREF:
            self.assertExpectedInline(
                normalize_gm(backend.graphs[0].print_readable(print_output=False)),
                """\
class GraphModule(torch.nn.Module):
    def forward(self, L_x_: "f32[8]", L_y_: "f32[8]"):
        l_x_ = L_x_
        l_y_ = L_y_

        subgraph_0 = self.subgraph_0
        invoke_subgraph = torch.ops.higher_order.invoke_subgraph(subgraph_0, 'subgraph_0', l_x_, l_y_);  subgraph_0 = l_x_ = None
        getitem: "f32[8]" = invoke_subgraph[0];  invoke_subgraph = None
        subgraph_1 = self.subgraph_0
        invoke_subgraph_1 = torch.ops.higher_order.invoke_subgraph(subgraph_1, 'subgraph_0', getitem, l_y_);  getitem = None
        getitem_1: "f32[8]" = invoke_subgraph_1[0];  invoke_subgraph_1 = None
        invoke_subgraph_2 = torch.ops.higher_order.invoke_subgraph(subgraph_1, 'subgraph_0', getitem_1, l_y_);  getitem_1 = None
        getitem_2: "f32[8]" = invoke_subgraph_2[0];  invoke_subgraph_2 = None
        invoke_subgraph_3 = torch.ops.higher_order.invoke_subgraph(subgraph_1, 'subgraph_0', getitem_2, l_y_);  getitem_2 = None
        getitem_3: "f32[8]" = invoke_subgraph_3[0];  invoke_subgraph_3 = None
        invoke_subgraph_4 = torch.ops.higher_order.invoke_subgraph(subgraph_1, 'subgraph_0', getitem_3, l_y_);  subgraph_1 = getitem_3 = l_y_ = None
        getitem_4: "f32[8]" = invoke_subgraph_4[0];  invoke_subgraph_4 = None
        return (getitem_4,)

    class subgraph_0(torch.nn.Module):
        def forward(self, l_x_: "f32[8]", l_y_: "f32[8]"):
            x: "f32[8]" = l_x_ * l_y_;  l_x_ = None
            x_1: "f32[8]" = x * l_y_;  x = None
            x_2: "f32[8]" = x_1 * l_y_;  x_1 = None
            x_3: "f32[8]" = x_2 * l_y_;  x_2 = None
            x_4: "f32[8]" = x_3 * l_y_;  x_3 = l_y_ = None
            return (x_4,)
""",
            )

    def test_input_mutation(self):
        @nested_compile_region
        def gn(x, y):
            x.add_(1)
            return torch.mul(x, y)

        def fn(x, y):
            return gn(x, y)

        x = torch.randn(8, requires_grad=False)
        y = torch.randn(8, requires_grad=False)

        opt_fn = torch.compile(fn, backend="inductor", fullgraph=True)

        x_clone = x.clone()
        self.assertEqual(opt_fn(x, y), fn(x_clone, y))

    def test_input_mutation_mutiple_times(self):
        @nested_compile_region
        def gn(x, y):
            x.add_(1)
            return torch.mul(x, y)

        def fn(x, y):
            z = gn(x, y)
            for _ in range(16):
                z += gn(x, y)
            return z

        x = torch.randn(8, requires_grad=False)
        x_clone = x.clone()
        y = torch.randn(8, requires_grad=False)

        opt_fn = torch.compile(fn, backend="inductor", fullgraph=True)

        with (
            torch.no_grad(),
        ):
            out = opt_fn(x, y)
        exp_out = fn(x_clone, y)
        self.assertEqual(exp_out, out)
        self.assertEqual(x_clone, x)

    @skipIfCppFakeTensor("exercises the Python FakeTensor dispatch cache")
    def test_input_mutation_mutiple_times_fake_tensor_cache_hit(self):
        @nested_compile_region
        def gn(x, y):
            x.add_(1)
            return torch.mul(x, y)

        def fn(x, y):
            z = gn(x, y)
            for _ in range(16):
                z += gn(x, y)
            return z

        x = torch.randn(8, requires_grad=False)
        x_clone = x.clone()
        y = torch.randn(8, requires_grad=False)

        backend = AotEagerAndRecordGraphs()
        opt_fn = torch.compile(fn, backend=backend, fullgraph=True)

        fake_prop_count = 0

        def _mock_invoke_subgraph(mode, subgraph, identifier, *operands):
            nonlocal fake_prop_count
            fake_prop_count += 1
            return (operands[0].clone(),)

        with (
            mock.patch.dict(
                "torch._higher_order_ops.utils.registered_hop_fake_fns",
                {torch.ops.higher_order.invoke_subgraph: _mock_invoke_subgraph},
            ),
            torch.no_grad(),
        ):
            out = opt_fn(x, y)

        # Fake propagation occurs only twice, with subsequent calls using cached results.
        #
        # First fake propagation (in collect_metadata_analysis of AOT):
        #   - Uses the original Dynamo graph
        #   - Flow: functionalization -> fake tensor
        #
        # Second fake propagation (in _create_graph of AOT):
        #   - Uses a materialized graph that includes epilogue operations
        #   - Flow: functionalization -> proxy -> fake tensor
        #
        # The key difference: the second time we materialize the graph with epilogue
        # operations included in the proxy key. Since the dynamo graph module is not
        # in the functional + epilogue format, the cache key should be different,
        # preventing cache reuse between these two phases.
        self.assertEqual(fake_prop_count, 2)
        exp_out = fn(x_clone, y)
        self.assertEqual(exp_out, out)
        self.assertEqual(x_clone, x)

    @torch._dynamo.config.patch(inline_single_use_invoke_subgraph=False)
    def test_input_mutation_inference_mode(self):
        @nested_compile_region
        def gn(x, y):
            x.add_(1)
            return torch.mul(x, y)

        def fn(x, y):
            z = torch.cos(x)
            with torch.inference_mode():
                return gn(torch.cos(z), y)

        opt_fn = torch.compile(fn, backend="inductor", fullgraph=True)
        x = torch.randn(8, requires_grad=False)
        y = torch.randn(8, requires_grad=False)

        with self.assertRaisesRegex(
            RuntimeError,
            "Inplace update to inference tensor outside InferenceMode is not allowed",
        ):
            opt_fn(x, y)

    @torch._dynamo.config.patch(inline_single_use_invoke_subgraph=False)
    def test_input_mutation_alias_annotated_custom_op(self):
        with torch.library._scoped_library("mylib", "FRAGMENT") as lib:
            lib.define("scale_into(Tensor x, Tensor! out, float scale) -> ()")

            def scale_into(x, out, scale):
                out.copy_(x * scale)

            lib.impl("scale_into", scale_into, "CompositeExplicitAutograd")

            @nested_compile_region
            def gn(x, y):
                out = torch.empty_like(y)
                torch.ops.mylib.scale_into(y, out, 2.0)
                x.add_(out)
                return torch.mul(x, y)

            def fn(x, y):
                return gn(x, y)

            # x is mutated in place, so it cannot require grad (autograd leaf error).
            x = torch.randn(8, requires_grad=False)
            x_clone = x.clone()
            y = torch.randn(8, requires_grad=False)

            backend = AotEagerAndRecordGraphs()
            opt_fn = torch.compile(fn, backend=backend, fullgraph=True)

            self.assertEqual(opt_fn(x, y), fn(x_clone, y))
            self.assertEqual(x_clone, x)

            self.assertExpectedInline(
                normalize_gm(backend.fw_graphs[0].print_readable(print_output=False)),
                """\
class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[8]", arg1_1: "f32[8]"):
        auto_functionalized_subgraph_0 = self.auto_functionalized_subgraph_0
        _tree_spec_constant0 = self._tree_spec_constant0
        auto_functionalized_v2 = torch.ops.higher_order.auto_functionalized_v2(torch.ops.higher_order.invoke_subgraph, subgraph = auto_functionalized_subgraph_0, identifier = 'auto_functionalized_subgraph_0', arg0 = arg1_1, _arg1_base_index = 0, _all_bases = [arg0_1], _op_schema = _tree_spec_constant0);  auto_functionalized_subgraph_0 = arg1_1 = _tree_spec_constant0 = None
        getitem: "f32[8]" = auto_functionalized_v2[0]
        getitem_1: "f32[8]" = auto_functionalized_v2[1];  auto_functionalized_v2 = None
        copy_: "f32[8]" = torch.ops.aten.copy_.default(arg0_1, getitem_1);  arg0_1 = getitem_1 = copy_ = None
        return (getitem,)
    class auto_functionalized_subgraph_0(torch.nn.Module):
        def forward(self, arg0_1: "f32[8]", arg1_1: "f32[8]"):
            empty_like: "f32[8]" = torch.ops.aten.empty_like.default(arg0_1, pin_memory = False)
            auto_functionalized_v2 = torch.ops.higher_order.auto_functionalized_v2(torch.ops.mylib.scale_into.default, x = arg0_1, scale = 2.0, _out_base_index = 0, _all_bases = [empty_like]);  empty_like = None
            getitem_1: "f32[8]" = auto_functionalized_v2[1];  auto_functionalized_v2 = None
            add: "f32[8]" = torch.ops.aten.add.Tensor(arg1_1, getitem_1);  getitem_1 = None
            mul: "f32[8]" = torch.ops.aten.mul.Tensor(add, arg0_1);  arg0_1 = None
            copy_: "f32[8]" = torch.ops.aten.copy_.default(arg1_1, add);  arg1_1 = add = copy_ = None
            return (mul,)""",
                ignore_empty_lines=True,
            )

    @torch._dynamo.config.patch(inline_single_use_invoke_subgraph=False)
    def test_input_mutation_alias_annotated_custom_op_runtime_epilogue(self):
        with torch.library._scoped_library("mylib", "FRAGMENT") as lib:
            lib.define("scale_into(Tensor x, Tensor! out, float scale) -> ()")

            def scale_into(x, out, scale):
                out.copy_(x * scale)

            lib.impl("scale_into", scale_into, "CompositeExplicitAutograd")

            @nested_compile_region
            def gn(x, y, z):
                out = torch.empty_like(y)
                torch.ops.mylib.scale_into(y, out, 2.0)
                x.add_(out)
                z.sub_(y)
                return torch.mul(x, z)

            def fn(x, y, z):
                return gn(x, y, z)

            backend, fw_graphs = _aot_eager_with_runtime_epilogue()
            opt_fn = torch.compile(fn, backend=backend, fullgraph=True)
            x = torch.randn(8, requires_grad=False)
            x_clone = x.clone()
            y = torch.randn(8, requires_grad=False)
            y_clone = y.clone()
            z = torch.randn(8, requires_grad=False)
            z_clone = z.clone()

            self.assertEqual(opt_fn(x, y, z), fn(x_clone, y_clone, z_clone))
            self.assertEqual(x_clone, x)
            self.assertEqual(y_clone, y)
            self.assertEqual(z_clone, z)
            self.assertExpectedInline(
                normalize_gm(fw_graphs[0].print_readable(print_output=False)),
                """\
class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[8]", arg1_1: "f32[8]", arg2_1: "f32[8]"):
        repeated_subgraph0 = self.repeated_subgraph0
        invoke_subgraph = torch.ops.higher_order.invoke_subgraph(repeated_subgraph0, 'functionalized_subgraph_0', arg1_1, arg0_1, arg2_1);  repeated_subgraph0 = arg1_1 = arg0_1 = arg2_1 = None
        getitem: "f32[8]" = invoke_subgraph[0]
        getitem_1: "f32[8]" = invoke_subgraph[1]
        getitem_2: "f32[8]" = invoke_subgraph[2];  invoke_subgraph = None
        return (getitem_1, getitem_2, getitem)
    class repeated_subgraph0(torch.nn.Module):
        def forward(self, arg0_1: "f32[8]", arg1_1: "f32[8]", arg2_1: "f32[8]"):
            empty_like: "f32[8]" = torch.ops.aten.empty_like.default(arg0_1, pin_memory = False)
            auto_functionalized_v2 = torch.ops.higher_order.auto_functionalized_v2(torch.ops.mylib.scale_into.default, x = arg0_1, scale = 2.0, _out_base_index = 0, _all_bases = [empty_like]);  empty_like = None
            getitem_1: "f32[8]" = auto_functionalized_v2[1];  auto_functionalized_v2 = None
            add: "f32[8]" = torch.ops.aten.add.Tensor(arg1_1, getitem_1);  arg1_1 = getitem_1 = None
            sub: "f32[8]" = torch.ops.aten.sub.Tensor(arg2_1, arg0_1);  arg2_1 = arg0_1 = None
            mul: "f32[8]" = torch.ops.aten.mul.Tensor(add, sub)
            return (mul, add, sub)""",
                ignore_empty_lines=True,
            )

    @torch._dynamo.config.patch(inline_single_use_invoke_subgraph=False)
    @torch._functorch.config.patch(unlift_effect_tokens=True)
    def test_input_mutation_with_effect_runtime_epilogue(self):
        @nested_compile_region
        def gn(x, y):
            torch.ops.aten._print.default("effect")
            x.add_(y)
            return x * y

        def fn(x, y):
            return gn(x, y)

        backend, fw_graphs = _aot_eager_with_runtime_epilogue()
        x = torch.randn(8)
        x_clone = x.clone()
        y = torch.randn(8)
        actual = torch.compile(fn, backend=backend, fullgraph=True)(x, y)
        expected = fn(x_clone, y)

        self.assertEqual(actual, expected)
        self.assertEqual(x, x_clone)
        graph = normalize_gm(fw_graphs[0].print_readable(print_output=False))
        self.assertIn("'functionalized_subgraph_0'", graph)
        self.assertIn("torch.ops.higher_order.with_effects", graph)
        self.assertNotIn("torch.ops.aten.copy_.default", graph)
        self.assertNotIn(
            "auto_functionalized_v2(torch.ops.higher_order.invoke_subgraph", graph
        )

    @torch._dynamo.config.patch(inline_single_use_invoke_subgraph=False)
    def test_repeated_input_mutation_view_runtime_epilogue(self):
        @nested_compile_region
        def gn(x):
            x.add_(2)
            return x.sin()

        def fn(base):
            return gn(base[1:5]) + gn(base[1:5])

        backend, fw_graphs = _aot_eager_with_runtime_epilogue()
        base = torch.randn(8)
        base_clone = base.clone()
        actual = torch.compile(fn, backend=backend, fullgraph=True)(base)
        expected = fn(base_clone)

        self.assertEqual(actual, expected)
        self.assertEqual(base, base_clone)
        graph = normalize_gm(fw_graphs[0].print_readable(print_output=False))
        invoke_subgraph_nodes = fw_graphs[0].graph.find_nodes(
            op="call_function", target=torch._higher_order_ops.invoke_subgraph
        )
        self.assertEqual(len(invoke_subgraph_nodes), 2)
        self.assertEqual(
            invoke_subgraph_nodes[0].args[0].target,
            invoke_subgraph_nodes[1].args[0].target,
        )
        self.assertEqual(graph.count("'functionalized_subgraph_0'"), 2)
        self.assertIn("torch.ops.aten.slice_scatter.default", graph)
        self.assertNotIn("torch.ops.aten.copy_.default", graph)
        self.assertNotIn(
            "auto_functionalized_v2(torch.ops.higher_order.invoke_subgraph", graph
        )

    def test_input_mutation_boxed_subgraph(self):
        class Mod(torch.nn.Module):
            def forward(self, x, y):
                x.add_(y)
                return (torch.mul(x, y),)

        gm = torch.fx.symbolic_trace(Mod())
        gm.graph.set_codegen(_BoxedCodeGen())
        gm.recompile()
        self.assertTrue(gm._boxed_call)

        x = torch.randn(8, requires_grad=False)
        y = torch.randn(8, requires_grad=False)

        x_clone = x.clone()
        ref = Mod()(x_clone, y)

        self.assertEqual(FunctionalCallableWithEpilogue(gm)([x, y]), ref)
        self.assertEqual(x_clone, x)

        x = torch.randn(8, requires_grad=False)
        x_clone = x.clone()
        ctx = PythonFunctionalizeAPI(FunctionalTensorMode(_keep_input_mutations=False))
        functionalized = FunctionalizeCtxWrapper(ctx, gm, mutated_input_indices=(0,))
        out, updated_x = functionalized([x, y])
        self.assertEqual(x, x_clone)
        self.assertEqual(updated_x, x_clone + y)
        self.assertEqual(out, updated_x * y)

    def test_foreach_inplace_on_intermediates(self):
        @nested_compile_region
        def gn(x, y):
            a = (x @ y).clone()
            b = (x + 0.1).clone()
            torch._foreach_mul_([a, b], 1.5)
            torch._foreach_add_([a, b], 0.25)
            return a + b

        def fn(x, y):
            return gn(gn(x, y), y)

        x = torch.randn(16, 32)
        y = torch.randn(32, 32)
        with torch.no_grad():
            res = torch.compile(fn, backend="inductor", fullgraph=True)(x, y)
        self.assertEqual(res, fn(x, y))

    @torch._dynamo.config.patch(inline_single_use_invoke_subgraph=False)
    def test_foreach_input_mutation(self):
        @nested_compile_region
        def gn(x, y, z):
            torch._foreach_mul_([x, y], 2.0)
            torch._foreach_add_([x, y], [z, z], alpha=0.5)
            return x * y

        def fn(x, y, z):
            return gn(x, y, z)

        x, y, z = torch.randn(8), torch.randn(8), torch.randn(8)
        x_clone, y_clone = x.clone(), y.clone()
        backend = InductorAndRecordGraphs()
        res = torch.compile(fn, backend=backend, fullgraph=True)(x, y, z)
        self.assertEqual(res, fn(x_clone, y_clone, z))
        self.assertEqual(x, x_clone)
        self.assertEqual(y, y_clone)

        schema = find_hop_schema(
            backend.graphs[0], torch.ops.higher_order.invoke_subgraph
        )
        self.assertExpectedInline(
            str(schema[0]),
            """invoke_subgraph(Any subgraph, str identifier, Tensor(a2!) arg0, Tensor(a3!) arg1, Tensor arg2) -> ((Tensor))""",
        )

    def test_simple_module(self):
        mod = torch.nn.Linear(8, 8)

        @nested_compile_region
        def gn(x):
            return torch.cos(x), mod(x)

        def fn(x):
            out = gn(x)
            return out[0] + out[1]

        opt_fn = torch.compile(fn, backend="inductor", fullgraph=True)
        # requires_grad is False deliberately to force None the joint_graph
        # outputs
        x = torch.randn(8, 8, requires_grad=False)
        x_clone = x.detach().clone().requires_grad_(False)

        ref = fn(x)
        res = opt_fn(x_clone)

        ref.sum().backward()
        res.sum().backward()

        self.assertEqual(ref, res)
        self.assertEqual(x.grad, x_clone.grad)

    def test_fail_with_direct_invoke_subgraph(self):
        from torch._higher_order_ops import invoke_subgraph

        def gn(x):
            return torch.sin(x)

        def fn(x):
            return invoke_subgraph(gn, None, (x,))

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.randn(8, 8, requires_grad=True)

        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported, "Directly using invoke_subgraph is not"
        ):
            opt_fn(x)

    def test_input_output_aliasing(self):
        @nested_compile_region
        def gn(x, y):
            return (x, torch.mul(x, y))

        def fn(x, y):
            outs = gn(x, y)
            return outs[0] * outs[1]

        x = torch.randn(8, requires_grad=False)
        y = torch.randn(8, requires_grad=False)

        opt_fn = torch.compile(fn, backend="inductor", fullgraph=True)

        with self.assertRaisesRegex(
            torch._dynamo.exc.UncapturedHigherOrderOpError,
            "Encountered aliasing during higher order op tracing",
        ):
            opt_fn(x, y)

    def test_input_input_aliasing(self):
        @nested_compile_region
        def gn(x, y):
            return torch.mul(x, y)

        def fn(x):
            return gn(x, x.view(1, 8))

        x = torch.randn(8, requires_grad=False)

        opt_fn = torch.compile(fn, backend="inductor", fullgraph=True)

        with self.assertRaisesRegex(
            torch._dynamo.exc.UncapturedHigherOrderOpError,
            "Encountered aliasing during higher order op tracing",
        ):
            opt_fn(x)

    def test_output_output_aliasing(self):
        @nested_compile_region
        def gn(x):
            z = torch.cos(x)
            return z, z.view(1, 8)

        def fn(x):
            return gn(x)

        x = torch.randn(8, requires_grad=False)

        opt_fn = torch.compile(fn, backend="inductor", fullgraph=True)

        with self.assertRaisesRegex(
            torch._dynamo.exc.UncapturedHigherOrderOpError,
            "Encountered aliasing during higher order op tracing",
        ):
            opt_fn(x)

    def test_side_effect_with_aliased_intermediate(self):
        captured_views = []

        @nested_compile_region
        def gn(x):
            original = torch.sin(x)
            view = original.view(1, 8)  # Aliases with original
            captured_views.append(view)
            return torch.sin(view)

        def fn(x):
            result = gn(x)
            if captured_views:
                return result + captured_views[0]
            return result

        x = torch.randn(8, requires_grad=False)
        opt_fn = torch.compile(fn, backend="inductor", fullgraph=True)
        # When a filtered aliased intermediate is captured by side effects,
        # the tainted proxy raises a clear error telling the user to clone.
        with self.assertRaisesRegex(
            torch._dynamo.exc.InternalTorchDynamoError,
            "aliases an input or output.*clone",
        ):
            opt_fn(x)

    def test_mod_attr_aliasing(self):
        class MutateParam(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.a = torch.ones(8)

            def forward(self, x):
                self.a.add_(1)
                return torch.mul(x, self.a)

        @nested_compile_region
        def gn(x):
            return mod(x)

        def fn(x, y):
            return gn(x) * y

        mod = MutateParam()
        x = torch.randn(8, requires_grad=False)
        y = torch.randn(8, requires_grad=False)

        opt_fn = torch.compile(fn, backend="inductor", fullgraph=True)

        compiled_out = opt_fn(x, y)
        # reset constant attr
        mod.a = torch.ones(8)
        self.assertEqual(compiled_out, fn(x, y))

    def test_redundant_compile_region(self):
        @nested_compile_region
        @nested_compile_region
        def gn(x):
            return torch.sin(x)

        def fn(x):
            return gn(x) + gn(x)

        backend = AotEagerAndRecordGraphs()
        opt_fn = torch.compile(fn, backend=backend, fullgraph=True)

        x = torch.randn(8, 8, requires_grad=True)

        ref = fn(x)
        res = opt_fn(x)
        self.assertEqual(ref, res)

        if not TEST_WITH_CROSSREF:
            self.assertExpectedInline(
                normalize_gm(backend.graphs[0].print_readable(print_output=False)),
                """\
class GraphModule(torch.nn.Module):
    def forward(self, L_x_: "f32[8, 8]"):
        l_x_ = L_x_

        subgraph_0 = self.subgraph_0
        invoke_subgraph = torch.ops.higher_order.invoke_subgraph(subgraph_0, 'subgraph_0', l_x_);  subgraph_0 = None
        getitem: "f32[8, 8]" = invoke_subgraph[0];  invoke_subgraph = None
        subgraph_1 = self.subgraph_0
        invoke_subgraph_1 = torch.ops.higher_order.invoke_subgraph(subgraph_1, 'subgraph_0', l_x_);  subgraph_1 = l_x_ = None
        getitem_1: "f32[8, 8]" = invoke_subgraph_1[0];  invoke_subgraph_1 = None
        add: "f32[8, 8]" = getitem + getitem_1;  getitem = getitem_1 = None
        return (add,)

    class subgraph_0(torch.nn.Module):
        def forward(self, l_x_: "f32[8, 8]"):
            sin: "f32[8, 8]" = torch.sin(l_x_);  l_x_ = None
            return (sin,)
""",
            )

    def test_kwargs_only(self):
        @nested_compile_region
        def gn(x, *, y):
            return x * y

        x = torch.randn(8, requires_grad=False)
        y = torch.randn(8, requires_grad=False)

        def fn(x, y):
            return gn(x, y=y)

        ref = fn(x, y)
        opt_fn = torch.compile(fn, backend="inductor", fullgraph=True)
        res = opt_fn(x, y)
        self.assertEqual(ref, res)

    def test_module_method(self):
        class Mod(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(8, 8)

            @nested_compile_region
            def helper(self, x):
                return self.linear(x)

            def forward(self, x):
                return x + self.helper(x) * self.helper(x) + x

        mod = Mod()
        backend = AotEagerAndRecordGraphs()
        opt_mod = torch.compile(mod, backend=backend, fullgraph=True)

        x = torch.randn(8, 8, requires_grad=True)

        ref = mod(x)
        res = opt_mod(x)
        self.assertEqual(ref, res)

        if not TEST_WITH_CROSSREF:
            self.assertExpectedInline(
                normalize_gm(backend.graphs[0].print_readable(print_output=False)),
                """\
class GraphModule(torch.nn.Module):
    def forward(self, L_self_modules_linear_parameters_bias_: "f32[8]", L_self_modules_linear_parameters_weight_: "f32[8, 8]", L_x_: "f32[8, 8]"):
        l_self_modules_linear_parameters_bias_ = L_self_modules_linear_parameters_bias_
        l_self_modules_linear_parameters_weight_ = L_self_modules_linear_parameters_weight_
        l_x_ = L_x_

        subgraph_0 = self.subgraph_0
        invoke_subgraph = torch.ops.higher_order.invoke_subgraph(subgraph_0, 'subgraph_0', l_x_, l_self_modules_linear_parameters_weight_, l_self_modules_linear_parameters_bias_);  subgraph_0 = None
        getitem: "f32[8, 8]" = invoke_subgraph[0];  invoke_subgraph = None
        subgraph_1 = self.subgraph_0
        invoke_subgraph_1 = torch.ops.higher_order.invoke_subgraph(subgraph_1, 'subgraph_0', l_x_, l_self_modules_linear_parameters_weight_, l_self_modules_linear_parameters_bias_);  subgraph_1 = l_self_modules_linear_parameters_weight_ = l_self_modules_linear_parameters_bias_ = None
        getitem_1: "f32[8, 8]" = invoke_subgraph_1[0];  invoke_subgraph_1 = None
        mul: "f32[8, 8]" = getitem * getitem_1;  getitem = getitem_1 = None
        add: "f32[8, 8]" = l_x_ + mul;  mul = None
        add_1: "f32[8, 8]" = add + l_x_;  add = l_x_ = None
        return (add_1,)

    class subgraph_0(torch.nn.Module):
        def forward(self, l_x_: "f32[8, 8]", l_self_modules_linear_parameters_weight_: "f32[8, 8]", l_self_modules_linear_parameters_bias_: "f32[8]"):
            linear: "f32[8, 8]" = torch._C._nn.linear(l_x_, l_self_modules_linear_parameters_weight_, l_self_modules_linear_parameters_bias_);  l_x_ = l_self_modules_linear_parameters_weight_ = l_self_modules_linear_parameters_bias_ = None
            return (linear,)
""",
            )

    def test_module(self):
        class SubMod(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                return torch.sin(x)

        class Mod(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.submod = nested_compile_region(SubMod())

            def forward(self, x):
                return x + self.submod(x) * self.submod(x) + x

        mod = Mod()
        backend = AotEagerAndRecordGraphs()
        opt_mod = torch.compile(mod, backend=backend, fullgraph=True)

        x = torch.randn(8, 8, requires_grad=True)

        ref = mod(x)
        res = opt_mod(x)
        self.assertEqual(ref, res)

        if not TEST_WITH_CROSSREF:
            self.assertExpectedInline(
                normalize_gm(backend.graphs[0].print_readable(print_output=False)),
                """\
class GraphModule(torch.nn.Module):
    def forward(self, L_x_: "f32[8, 8]"):
        l_x_ = L_x_

        subgraph_0 = self.subgraph_0
        invoke_subgraph = torch.ops.higher_order.invoke_subgraph(subgraph_0, 'subgraph_0', l_x_);  subgraph_0 = None
        getitem: "f32[8, 8]" = invoke_subgraph[0];  invoke_subgraph = None
        subgraph_1 = self.subgraph_0
        invoke_subgraph_1 = torch.ops.higher_order.invoke_subgraph(subgraph_1, 'subgraph_0', l_x_);  subgraph_1 = None
        getitem_1: "f32[8, 8]" = invoke_subgraph_1[0];  invoke_subgraph_1 = None
        mul: "f32[8, 8]" = getitem * getitem_1;  getitem = getitem_1 = None
        add: "f32[8, 8]" = l_x_ + mul;  mul = None
        add_1: "f32[8, 8]" = add + l_x_;  add = l_x_ = None
        return (add_1,)

    class subgraph_0(torch.nn.Module):
        def forward(self, l_x_: "f32[8, 8]"):
            sin: "f32[8, 8]" = torch.sin(l_x_);  l_x_ = None
            return (sin,)
""",
            )

    @torch._dynamo.config.patch(inline_single_use_invoke_subgraph=False)
    def test_return_none_from_fwd(self):
        @nested_compile_region
        def gn(x):
            return x * 2, None, x * 3

        def fn(x):
            ys = gn(x)
            return ys[0] + ys[2]

        opt_fn = torch.compile(fn, backend="inductor", fullgraph=True)
        x = torch.randn(8, 8, requires_grad=True)
        x_clone = x.detach().clone().requires_grad_(True)

        ref = fn(x)
        res = opt_fn(x_clone)

        ref.sum().backward()
        res.sum().backward()

        self.assertEqual(ref, res)
        self.assertEqual(x.grad, x_clone.grad)

        backend = AotEagerAndRecordGraphs()

        opt_fn = torch.compile(fn, backend=backend, fullgraph=True)

        x = torch.randn(8, 8, requires_grad=True)
        res = opt_fn(x_clone)
        res.sum().backward()

        self.assertEqual(len(backend.graphs), 1)
        self.assertEqual(len(backend.fw_graphs), 1)
        self.assertEqual(len(backend.bw_graphs), 1)
        self.count_unique_get_attr_nodes(backend.graphs[0], [], 1)
        self.count_unique_get_attr_nodes(backend.fw_graphs[0], [], 1)
        self.count_unique_get_attr_nodes(backend.bw_graphs[0], [], 1)

        if not TEST_WITH_CROSSREF:
            self.assertExpectedInline(
                normalize_gm(backend.graphs[0].print_readable(print_output=False)),
                """\
class GraphModule(torch.nn.Module):
    def forward(self, L_x_: "f32[8, 8]"):
        l_x_ = L_x_

        subgraph_0 = self.subgraph_0
        invoke_subgraph = torch.ops.higher_order.invoke_subgraph(subgraph_0, 'subgraph_0', l_x_);  subgraph_0 = l_x_ = None
        getitem: "f32[8, 8]" = invoke_subgraph[0]
        getitem_1: "f32[8, 8]" = invoke_subgraph[1];  invoke_subgraph = None

        add: "f32[8, 8]" = getitem + getitem_1;  getitem = getitem_1 = None
        return (add,)

    class subgraph_0(torch.nn.Module):
        def forward(self, l_x_: "f32[8, 8]"):
            mul: "f32[8, 8]" = l_x_ * 2
            mul_1: "f32[8, 8]" = l_x_ * 3;  l_x_ = None
            return (mul, mul_1)
""",
            )

            self.assertExpectedInline(
                normalize_gm(backend.fw_graphs[0].print_readable(print_output=False)),
                """\
class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[8, 8]"):
        partitioned_fw_subgraph_0_0 = self.partitioned_fw_subgraph_0_0

        invoke_subgraph_2 = torch.ops.higher_order.invoke_subgraph(partitioned_fw_subgraph_0_0, 'partitioned_fw_subgraph_0_0', primals_1);  partitioned_fw_subgraph_0_0 = primals_1 = None

        getitem: "f32[8, 8]" = invoke_subgraph_2[0]
        getitem_1: "f32[8, 8]" = invoke_subgraph_2[1];  invoke_subgraph_2 = None

        add: "f32[8, 8]" = torch.ops.aten.add.Tensor(getitem, getitem_1);  getitem = getitem_1 = None
        return (add,)

    class partitioned_fw_subgraph_0_0(torch.nn.Module):
        def forward(self, primals_0: "f32[8, 8]"):
            mul: "f32[8, 8]" = torch.ops.aten.mul.Tensor(primals_0, 2)
            mul_1: "f32[8, 8]" = torch.ops.aten.mul.Tensor(primals_0, 3);  primals_0 = None
            return (mul, mul_1)
""",
            )

            self.assertExpectedInline(
                normalize_gm(backend.bw_graphs[0].print_readable(print_output=False)),
                """\
class GraphModule(torch.nn.Module):
    def forward(self, tangents_1: "f32[8, 8]"):
        partitioned_bw_subgraph_0_0 = self.partitioned_bw_subgraph_0_0

        invoke_subgraph_3 = torch.ops.higher_order.invoke_subgraph(partitioned_bw_subgraph_0_0, 'partitioned_bw_subgraph_0_0', tangents_1, tangents_1);  partitioned_bw_subgraph_0_0 = tangents_1 = None

        getitem_2: "f32[8, 8]" = invoke_subgraph_3[0];  invoke_subgraph_3 = None
        return (getitem_2,)

    class partitioned_bw_subgraph_0_0(torch.nn.Module):
        def forward(self, tangents_0: "f32[8, 8]", tangents_1: "f32[8, 8]"):
            mul_2: "f32[8, 8]" = torch.ops.aten.mul.Tensor(tangents_1, 3)
            mul_3: "f32[8, 8]" = torch.ops.aten.mul.Tensor(tangents_1, 2);  tangents_1 = None
            add: "f32[8, 8]" = torch.ops.aten.add.Tensor(mul_2, mul_3);  mul_2 = mul_3 = None
            return (add,)
""",
            )

    def test_dynamic(self):
        @nested_compile_region
        def gn(x):
            return torch.sin(x)

        def fn(x):
            return gn(x) + gn(x)

        x = torch.randn(8, 8, requires_grad=True)
        torch._dynamo.mark_dynamic(x, 0)
        ref = fn(x)
        opt_fn = torch.compile(fn, backend="inductor", fullgraph=True)
        res = opt_fn(x)
        self.assertEqual(ref, res)

    @torch._dynamo.config.patch(inline_single_use_invoke_subgraph=False)
    def test_grad_accumulation(self):
        mod1 = torch.nn.Linear(8, 8)
        mod2 = torch.nn.Linear(8, 8)
        mod3 = torch.nn.Linear(8, 8)

        @nested_compile_region
        def gn(x):
            return mod1(x) - mod2(x)

        def fn(c):
            d = gn(c) - mod3(c)
            return d * 2

        c = torch.randn((8, 8), requires_grad=True)

        backend = AotEagerAndRecordGraphs()
        opt_fn = torch.compile(fn, backend=backend, fullgraph=True)
        res = opt_fn(c)
        res.sum().backward()

        # The gradient addition node for mod3 is not in the subgraph.
        bw_add_nodes = backend.bw_graphs[0].graph.find_nodes(
            op="call_function", target=torch.ops.aten.add.Tensor
        )
        self.assertEqual(len(bw_add_nodes), 1)
        subgraph_node = backend.bw_graphs[0].graph.find_nodes(op="get_attr")[0]
        subgraph_name = subgraph_node.target
        # The gradient addition node between mod1 and mode2 will be in the subgraph
        bw_add_nodes = getattr(backend.bw_graphs[0], subgraph_name).graph.find_nodes(
            op="call_function", target=torch.ops.aten.add.Tensor
        )
        self.assertEqual(len(bw_add_nodes), 1)

    def test_complex(self):
        # Observed in Wan2.1
        @nested_compile_region
        def gn(x):
            return torch.sin(x)

        def fn(x):
            return gn(x) + gn(x)

        x = torch.randn(2, 2, dtype=torch.complex64)
        ref = fn(x)
        opt_fn = torch.compile(fn, backend="inductor", fullgraph=True)
        res = opt_fn(x)
        self.assertEqual(ref, res)

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    def test_pending_unbacked(self):
        @nested_compile_region
        def gn(x):
            u = x[0].item()
            return x * u

        def fn(x):
            return gn(x)

        x = torch.randn(8)
        torch._dynamo.mark_dynamic(x, 0)
        ref = fn(x)
        opt_fn = torch.compile(
            fn, backend="eager", fullgraph=True
        )  # Inductor fails with cpp compilation error
        res = opt_fn(x)
        self.assertEqual(ref, res)

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    def test_unbacked1(self):
        @nested_compile_region
        def gn(x, y):
            b = x.item()
            return y[:b].clone()

        def fn(x, y):
            return gn(x, y)

        x = torch.tensor(4)
        y = torch.randn(8)
        ref = fn(x, y)
        opt_fn = torch.compile(
            fn, backend="eager", fullgraph=True
        )  # Inductor fails with assertion error when lowering aten.sym_constrain_range_for_size.default
        res = opt_fn(x, y)
        self.assertEqual(ref, res)

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    def test_unbacked2(self):
        @nested_compile_region
        def gn(x, y):
            b = x.item()
            torch._check(b >= 0)
            torch._check(b < y.shape[0])
            return y[:b].clone()

        def fn(x, y):
            return gn(x, y)

        x = torch.tensor(4)
        y = torch.randn(8)
        ref = fn(x, y)
        opt_fn = torch.compile(
            fn, backend="eager", fullgraph=True
        )  # Inductor fails with assertion error when lowering aten.sym_constrain_range_for_size.default
        res = opt_fn(x, y)
        self.assertEqual(ref, res)

    @torch._dynamo.config.patch(inline_single_use_invoke_subgraph=False)
    def test_bwd_partitioning(self):
        @nested_compile_region
        def gn(x, y):
            z = torch.matmul(x, y)
            return torch.sin(z)

        def fn(x, y):
            return torch.sin(gn(x, y))

        backend = AotEagerAndRecordGraphs()

        opt_fn = torch.compile(fn, backend=backend, fullgraph=True)

        x = torch.randn(8, 8, requires_grad=True)
        y = torch.randn(8, 8, requires_grad=True)
        x_clone = x.detach().clone().requires_grad_(True)
        y_clone = y.detach().clone().requires_grad_(True)

        ref = fn(x, y)
        res = opt_fn(x_clone, y_clone)

        ref.sum().backward()
        res.sum().backward()

        self.assertEqual(ref, res)
        self.assertEqual(x.grad, x_clone.grad)
        self.assertEqual(y.grad, y_clone.grad)

        if not TEST_WITH_CROSSREF:
            self.assertExpectedInline(
                normalize_gm(backend.fw_graphs[0].print_readable(print_output=False)),
                """\
class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[8, 8]", primals_2: "f32[8, 8]"):
        partitioned_fw_subgraph_0_0 = self.partitioned_fw_subgraph_0_0

        invoke_subgraph_2 = torch.ops.higher_order.invoke_subgraph(partitioned_fw_subgraph_0_0, 'partitioned_fw_subgraph_0_0', primals_1, primals_2);  partitioned_fw_subgraph_0_0 = primals_1 = primals_2 = None
        getitem_6: "f32[8, 8]" = invoke_subgraph_2[3]
        getitem_5: "f32[8, 8]" = invoke_subgraph_2[2]
        getitem_4: "f32[8, 8]" = invoke_subgraph_2[1]

        getitem: "f32[8, 8]" = invoke_subgraph_2[0];  invoke_subgraph_2 = None
        sin: "f32[8, 8]" = torch.ops.aten.sin.default(getitem)

        cos: "f32[8, 8]" = torch.ops.aten.cos.default(getitem);  getitem = None
        return (sin, getitem_6, getitem_5, getitem_4, cos)

    class partitioned_fw_subgraph_0_0(torch.nn.Module):
        def forward(self, primals_0: "f32[8, 8]", primals_1: "f32[8, 8]"):
            mm: "f32[8, 8]" = torch.ops.aten.mm.default(primals_0, primals_1)

            sin: "f32[8, 8]" = torch.ops.aten.sin.default(mm)

            t: "f32[8, 8]" = torch.ops.aten.t.default(primals_0);  primals_0 = None
            t_1: "f32[8, 8]" = torch.ops.aten.t.default(primals_1);  primals_1 = None
            return (sin, mm, t, t_1)
""",
            )

            self.assertExpectedInline(
                normalize_gm(backend.bw_graphs[0].print_readable(print_output=False)),
                """\
class GraphModule(torch.nn.Module):
    def forward(self, getitem_6: "f32[8, 8]", getitem_5: "f32[8, 8]", getitem_4: "f32[8, 8]", cos: "f32[8, 8]", tangents_1: "f32[8, 8]"):
        mul: "f32[8, 8]" = torch.ops.aten.mul.Tensor(tangents_1, cos);  tangents_1 = cos = None
        partitioned_bw_subgraph_0_0 = self.partitioned_bw_subgraph_0_0

        invoke_subgraph_3 = torch.ops.higher_order.invoke_subgraph(partitioned_bw_subgraph_0_0, 'partitioned_bw_subgraph_0_0', getitem_4, getitem_5, getitem_6, mul);  partitioned_bw_subgraph_0_0 = getitem_4 = getitem_5 = getitem_6 = mul = None

        getitem_1: "f32[8, 8]" = invoke_subgraph_3[0]
        getitem_2: "f32[8, 8]" = invoke_subgraph_3[1];  invoke_subgraph_3 = None
        return (getitem_1, getitem_2)

    class partitioned_bw_subgraph_0_0(torch.nn.Module):
        def forward(self, mm: "f32[8, 8]", t: "f32[8, 8]", t_1: "f32[8, 8]", tangents_0: "f32[8, 8]"):
            cos: "f32[8, 8]" = torch.ops.aten.cos.default(mm);  mm = None
            mul: "f32[8, 8]" = torch.ops.aten.mul.Tensor(tangents_0, cos);  tangents_0 = cos = None

            mm_1: "f32[8, 8]" = torch.ops.aten.mm.default(t, mul);  t = None
            mm_2: "f32[8, 8]" = torch.ops.aten.mm.default(mul, t_1);  mul = t_1 = None
            return (mm_2, mm_1)
""",
            )

    def test_const_tensor(self):
        @nested_compile_region
        def gn(x):
            return torch.tensor(64, dtype=torch.float32) * x

        def fn(x):
            return gn(x) + gn(x)

        x = torch.randn(64, requires_grad=True)

        opt_fn = torch.compile(fn, backend="aot_eager", fullgraph=True)

        ref = fn(x)
        res = opt_fn(x)
        self.assertEqual(ref, res)

    @torch._dynamo.config.patch(inline_single_use_invoke_subgraph=False)
    def test_ac(self):
        def fn1(x):
            return torch.cos(x)

        @nested_compile_region
        def fn1_checkpoint(x):
            return torch.utils.checkpoint.checkpoint(fn1, x, use_reentrant=False)

        def fn2(x):
            return torch.sin(x)

        @nested_compile_region
        def fn2_checkpoint(x):
            return torch.utils.checkpoint.checkpoint(fn2, x, use_reentrant=False)

        def fn(x):
            return (
                fn1_checkpoint(x)
                # repeat the same fn1_checkpoint to see that we dedupe
                + fn1_checkpoint(x)
                # Check that a new fn2_checkpoint goes through a different HOP
                + fn2_checkpoint(x)
            )

        x = torch.randn(8, requires_grad=True)
        ref = fn(x)

        x_clone = x.clone().detach().requires_grad_(True)
        backend = AotEagerAndRecordGraphs()
        res = torch.compile(fn, backend=backend, fullgraph=True)(x_clone)

        # Run backward
        ref.sum().backward()
        res.sum().backward()

        self.assertEqual(ref, res)
        self.assertEqual(x.grad, x_clone.grad)

        # Check that the Dynamo and AOT graphs have just one subgraph module
        self.assertEqual(len(backend.graphs), 1)
        self.assertEqual(len(backend.fw_graphs), 1)
        self.assertEqual(len(backend.bw_graphs), 1)
        self.count_unique_get_attr_nodes(backend.graphs[0], [], 2)
        self.count_unique_get_attr_nodes(backend.fw_graphs[0], [], 2)
        self.count_unique_get_attr_nodes(backend.bw_graphs[0], [], 2)

        res = torch.compile(fn, backend="inductor", fullgraph=True)(x_clone)
        self.assertEqual(ref, res)

    @torch._inductor.config.patch(fallback_random=True)
    def test_ac_rng(self):
        def fn1(x):
            return torch.cos(torch.nn.functional.dropout(x, p=0.5))

        @nested_compile_region
        def fn1_checkpoint(x):
            return torch.utils.checkpoint.checkpoint(fn1, x, use_reentrant=False)

        def fn(x):
            return fn1_checkpoint(x) + fn1_checkpoint(x)

        x = torch.randn(8, requires_grad=True)
        torch.manual_seed(0)
        ref = fn(x)
        ref.sum().backward()

        x_clone = x.clone().detach().requires_grad_(True)
        backend = AotEagerAndRecordGraphs()

        torch.manual_seed(0)
        res = torch.compile(fn, backend=backend, fullgraph=True)(x_clone)
        res.sum().backward()

        self.assertEqual(ref, res)
        self.assertEqual(x.grad, x_clone.grad)

        # Check that the Dynamo and AOT graphs have just one subgraph module
        self.assertEqual(len(backend.graphs), 1)
        self.assertEqual(len(backend.fw_graphs), 1)
        self.assertEqual(len(backend.bw_graphs), 1)

        torch.manual_seed(0)
        res = torch.compile(fn, backend="inductor", fullgraph=True)(x_clone)
        self.assertEqual(ref, res)
        res.sum().backward()

    @torch._dynamo.config.patch(inline_single_use_invoke_subgraph=False)
    def test_fake_tensor_checking(self):
        @nested_compile_region
        def gn(x):
            return torch.sin(x)

        def fn(x, y):
            # x and y are different shapes, so we should use different graph
            return gn(x), gn(y)

        backend = AotEagerAndRecordGraphs()

        opt_fn = torch.compile(fn, backend=backend, fullgraph=True)

        x = torch.randn(8, 8, requires_grad=True)
        y = torch.randn(16, 16, requires_grad=True)

        ref = fn(x, y)
        res = opt_fn(x, y)

        self.assertEqual(ref, res)

        if not TEST_WITH_CROSSREF:
            self.assertExpectedInline(
                normalize_gm(backend.graphs[0].print_readable(print_output=False)),
                """\
class GraphModule(torch.nn.Module):
    def forward(self, L_x_: "f32[8, 8]", L_y_: "f32[16, 16]"):
        l_x_ = L_x_
        l_y_ = L_y_

        subgraph_0 = self.subgraph_0
        invoke_subgraph = torch.ops.higher_order.invoke_subgraph(subgraph_0, 'subgraph_0', l_x_);  subgraph_0 = l_x_ = None
        getitem: "f32[8, 8]" = invoke_subgraph[0];  invoke_subgraph = None
        subgraph_1 = self.subgraph_1
        invoke_subgraph_1 = torch.ops.higher_order.invoke_subgraph(subgraph_1, 'subgraph_1', l_y_);  subgraph_1 = l_y_ = None
        getitem_1: "f32[16, 16]" = invoke_subgraph_1[0];  invoke_subgraph_1 = None
        return (getitem, getitem_1)

    class subgraph_0(torch.nn.Module):
        def forward(self, l_x_: "f32[8, 8]"):
            sin: "f32[8, 8]" = torch.sin(l_x_);  l_x_ = None
            return (sin,)

    class subgraph_1(torch.nn.Module):
        def forward(self, l_y_: "f32[16, 16]"):
            sin: "f32[16, 16]" = torch.sin(l_y_);  l_y_ = None
            return (sin,)
""",
            )

    def test_return_size(self):
        def run(dynamic):
            torch.compiler.reset()

            @nested_compile_region
            def gn(x):
                y = x + 1
                z = x.shape
                return y, z

            def fn(x):
                z0 = gn(x)
                z1 = gn(x)
                return z0[0] + z1[0], z0[1]

            x = torch.randn(8, 8, requires_grad=True)
            x_clone = x.detach().clone().requires_grad_(True)
            ref = fn(x)
            opt_fn = torch.compile(
                fn, backend="inductor", fullgraph=True, dynamic=dynamic
            )
            res = opt_fn(x_clone)
            self.assertEqual(ref, res)

            ref[0].sum().backward()
            res[0].sum().backward()
            self.assertEqual(x.grad, x_clone.grad)

        run(dynamic=True)
        run(dynamic=False)

    @torch._dynamo.config.patch(inline_single_use_invoke_subgraph=False)
    def test_different_symint(self):
        """
        Tests check that the same subgraph called with different symints use different graphs
        """

        @nested_compile_region
        def gn(x):
            return torch.sin(x)

        def fn(x):
            a = gn(x)
            # Get first half of the tensor
            b = torch.narrow(a, 0, 0, a.size()[0] // 2)
            return gn(b)

        opt_fn = torch.compile(fn, fullgraph=True)

        x = torch.randn(8, 8, requires_grad=True)
        torch._dynamo.mark_dynamic(x, 0)

        ref = fn(x)
        res = opt_fn(x)
        torch._dynamo.reset()

        backend = AotEagerAndRecordGraphs()

        opt_fn = torch.compile(fn, backend=backend, fullgraph=True)

        x = torch.randn(8, 8, requires_grad=True)
        torch._dynamo.mark_dynamic(x, 0)

        ref = fn(x)
        res = opt_fn(x)

        self.assertEqual(ref, res)

        if not TEST_WITH_CROSSREF:
            self.assertExpectedInline(
                normalize_gm(backend.graphs[0].print_readable(print_output=False)),
                """\
class GraphModule(torch.nn.Module):
    def forward(self, L_x_: "f32[s77, 8]", s77: "Sym(s77)"):
        l_x_ = L_x_

        floordiv: "Sym((s77//2))" = s77 // 2

        subgraph_0 = self.subgraph_0
        invoke_subgraph = torch.ops.higher_order.invoke_subgraph(subgraph_0, 'subgraph_0', s77, l_x_);  subgraph_0 = l_x_ = None
        getitem: "f32[s77, 8]" = invoke_subgraph[0];  invoke_subgraph = None

        narrow: "f32[(s77//2), 8]" = torch.narrow(getitem, 0, 0, floordiv);  getitem = floordiv = None

        subgraph_1 = self.subgraph_1
        invoke_subgraph_1 = torch.ops.higher_order.invoke_subgraph(subgraph_1, 'subgraph_1', s77, narrow);  subgraph_1 = s77 = narrow = None
        getitem_1: "f32[(s77//2), 8]" = invoke_subgraph_1[0];  invoke_subgraph_1 = None
        return (getitem_1,)

    class subgraph_0(torch.nn.Module):
        def forward(self, s77: "Sym(s77)", l_x_: "f32[s77, 8]"):
            sin: "f32[s77, 8]" = torch.sin(l_x_);  l_x_ = None
            return (sin,)

    class subgraph_1(torch.nn.Module):
        def forward(self, s77: "Sym(s77)", b: "f32[(s77//2), 8]"):
            sin: "f32[(s77//2), 8]" = torch.sin(b);  b = None
            return (sin,)
""",
            )

    def test_autograd_function(self):
        class CustomOp(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                ctx.save_for_backward(x)
                return torch.sin(x)

            @staticmethod
            def backward(ctx, grad_out):
                (x,) = ctx.saved_tensors
                return x * torch.cos(grad_out)

        @nested_compile_region
        def gn(x):
            return CustomOp.apply(x)

        def fn(x):
            return gn(x) + gn(x)

        backend = AotEagerAndRecordGraphs()

        opt_fn = torch.compile(fn, backend=backend, fullgraph=True)

        x = torch.randn(8, 8, requires_grad=True)
        x_clone = x.detach().clone().requires_grad_(True)

        ref = fn(x)
        res = opt_fn(x_clone)

        ref.sum().backward()
        res.sum().backward()

        self.assertEqual(ref, res)
        self.assertEqual(x.grad, x_clone.grad)

        if not TEST_WITH_CROSSREF:
            self.assertExpectedInline(
                normalize_gm(backend.graphs[0].print_readable(print_output=False)),
                """\
class GraphModule(torch.nn.Module):
    def forward(self, L_x_: "f32[8, 8]"):
        l_x_ = L_x_

        subgraph_0 = self.subgraph_0
        invoke_subgraph = torch.ops.higher_order.invoke_subgraph(subgraph_0, 'subgraph_0', l_x_);  subgraph_0 = None
        getitem: "f32[8, 8]" = invoke_subgraph[0];  invoke_subgraph = None
        subgraph_1 = self.subgraph_0
        invoke_subgraph_1 = torch.ops.higher_order.invoke_subgraph(subgraph_1, 'subgraph_0', l_x_);  subgraph_1 = l_x_ = None
        getitem_1: "f32[8, 8]" = invoke_subgraph_1[0];  invoke_subgraph_1 = None
        add: "f32[8, 8]" = getitem + getitem_1;  getitem = getitem_1 = None
        return (add,)

    class subgraph_0(torch.nn.Module):
        def forward(self, l_x_: "f32[8, 8]"):
            fwd_body_0 = self.fwd_body_0
            bwd_body_0 = self.bwd_body_0
            autograd_function_apply = torch.ops.higher_order.autograd_function_apply(fwd_body_0, bwd_body_0, l_x_, non_differentiable_idx = [], saved_for_backward_idx = [0]);  fwd_body_0 = bwd_body_0 = l_x_ = None
            getitem: "f32[8, 8]" = autograd_function_apply[0];  autograd_function_apply = None
            return (getitem,)

        class fwd_body_0(torch.nn.Module):
            def forward(self, l_x_: "f32[8, 8]"):
                _set_grad_enabled = torch._C._set_grad_enabled(False);  _set_grad_enabled = None

                outs: "f32[8, 8]" = torch.sin(l_x_)

                _set_grad_enabled_1 = torch._C._set_grad_enabled(True);  _set_grad_enabled_1 = None
                return ((outs,), (l_x_,))

        class bwd_body_0(torch.nn.Module):
            def forward(self, grad_outs: "f32[8, 8]", intermediate_l_x_: "f32[8, 8]"):
                _set_grad_enabled = torch._C._set_grad_enabled(False);  _set_grad_enabled = None

                cos: "f32[8, 8]" = torch.cos(grad_outs);  grad_outs = None
                mul: "f32[8, 8]" = intermediate_l_x_ * cos;  intermediate_l_x_ = cos = None

                _set_grad_enabled_1 = torch._C._set_grad_enabled(True);  _set_grad_enabled_1 = None
                return (mul,)
""",
            )

    @torch._dynamo.config.patch(capture_dynamic_output_shape_ops=True)
    def test_unbacked_symbol(self):
        @nested_compile_region
        def gn(x):
            return torch.sin(torch.nonzero(x))

        def fn(x):
            return gn(x) + gn(x)

        x = torch.randn(64, 1, requires_grad=True)

        # Inductor fails with a lowering error
        opt_fn = torch.compile(fn, backend="aot_eager", fullgraph=True)

        ref = fn(x)
        res = opt_fn(x)
        self.assertEqual(ref, res)

    def test_different_strides_in_backward(self):
        @nested_compile_region
        def gn(x):
            return torch.cos(x)

        def fn(x):
            a = gn(x)
            a2 = gn(a)
            b = torch.sin(a2)
            c = gn(b)
            c2 = gn(c)
            return c.sum() + c2.sum()

        opt_fn = torch.compile(fn, fullgraph=True)

        x = torch.randn(8, 16, requires_grad=True)
        torch._dynamo.mark_dynamic(x, 0)
        x_clone = x.detach().clone().requires_grad_(True)
        torch._dynamo.mark_dynamic(x_clone, 0)

        ref = fn(x)
        res = opt_fn(x_clone)

        ref.sum().backward()
        res.sum().backward()

        self.assertEqual(ref, res)

        torch.compiler.reset()
        backend = AotEagerAndRecordGraphs()
        opt_fn = torch.compile(fn, backend=backend, fullgraph=True)

        x = torch.randn(8, 16, requires_grad=True)
        torch._dynamo.mark_dynamic(x, 0)
        x_clone = x.detach().clone().requires_grad_(True)
        torch._dynamo.mark_dynamic(x_clone, 0)
        ref = fn(x)
        res = opt_fn(x_clone)

        ref.sum().backward()
        res.sum().backward()

        self.assertEqual(ref, res)
        self.assertEqual(x.grad, x_clone.grad)

        if not TEST_WITH_CROSSREF:
            fw_expected = """\
class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[s77, 16]", primals_2: "Sym(s77)"):
        partitioned_fw_subgraph_0_1 = self.partitioned_fw_subgraph_0_1
        invoke_subgraph_8 = torch.ops.higher_order.invoke_subgraph(partitioned_fw_subgraph_0_1, 'partitioned_fw_subgraph_0_1', primals_2, primals_1);  partitioned_fw_subgraph_0_1 = primals_1 = None
        getitem_17: "Sym(s77)" = invoke_subgraph_8[2]
        getitem_16: "f32[s77, 16]" = invoke_subgraph_8[1]
        getitem: "f32[s77, 16]" = invoke_subgraph_8[0];  invoke_subgraph_8 = None
        partitioned_fw_subgraph_0_2 = self.partitioned_fw_subgraph_0_1
        invoke_subgraph_10 = torch.ops.higher_order.invoke_subgraph(partitioned_fw_subgraph_0_2, 'partitioned_fw_subgraph_0_1', primals_2, getitem);  partitioned_fw_subgraph_0_2 = getitem = None
        getitem_19: "Sym(s77)" = invoke_subgraph_10[2]
        getitem_18: "f32[s77, 16]" = invoke_subgraph_10[1]
        getitem_1: "f32[s77, 16]" = invoke_subgraph_10[0];  invoke_subgraph_10 = None
        sin: "f32[s77, 16]" = torch.ops.aten.sin.default(getitem_1)
        partitioned_fw_subgraph_0_3 = self.partitioned_fw_subgraph_0_1
        invoke_subgraph_12 = torch.ops.higher_order.invoke_subgraph(partitioned_fw_subgraph_0_3, 'partitioned_fw_subgraph_0_1', primals_2, sin);  partitioned_fw_subgraph_0_3 = sin = None
        getitem_21: "Sym(s77)" = invoke_subgraph_12[2]
        getitem_20: "f32[s77, 16]" = invoke_subgraph_12[1]
        getitem_2: "f32[s77, 16]" = invoke_subgraph_12[0];  invoke_subgraph_12 = None
        partitioned_fw_subgraph_0_0 = self.partitioned_fw_subgraph_0_0
        invoke_subgraph_14 = torch.ops.higher_order.invoke_subgraph(partitioned_fw_subgraph_0_0, 'partitioned_fw_subgraph_0_0', primals_2, getitem_2);  partitioned_fw_subgraph_0_0 = None
        getitem_23: "Sym(s77)" = invoke_subgraph_14[2]
        getitem_22: "f32[s77, 16]" = invoke_subgraph_14[1]
        getitem_3: "f32[s77, 16]" = invoke_subgraph_14[0];  invoke_subgraph_14 = None
        sum_1: "f32[]" = torch.ops.aten.sum.default(getitem_2);  getitem_2 = None
        sum_2: "f32[]" = torch.ops.aten.sum.default(getitem_3);  getitem_3 = None
        add: "f32[]" = torch.ops.aten.add.Tensor(sum_1, sum_2);  sum_1 = sum_2 = None
        cos: "f32[s77, 16]" = torch.ops.aten.cos.default(getitem_1);  getitem_1 = None
        return (add, getitem_16, getitem_18, getitem_20, getitem_22, cos, primals_2, getitem_17, getitem_19, getitem_21, getitem_23)
    class partitioned_fw_subgraph_0_1(torch.nn.Module):
        def forward(self, primals_0: "Sym(s77)", primals_1: "f32[s77, 16]"):
            cos: "f32[s77, 16]" = torch.ops.aten.cos.default(primals_1)
            return (cos, primals_1, primals_0)
    class partitioned_fw_subgraph_0_0(torch.nn.Module):
        def forward(self, primals_0: "Sym(s77)", primals_1: "f32[s77, 16]"):
            cos: "f32[s77, 16]" = torch.ops.aten.cos.default(primals_1)
            return (cos, primals_1, primals_0)"""
            self.assertExpectedInline(
                normalize_gm(backend.fw_graphs[0].print_readable(print_output=False)),
                fw_expected,
                ignore_empty_lines=True,
            )
            bw_expected = """\
class GraphModule(torch.nn.Module):
    def forward(self, primals_2: "Sym(s77)", getitem_17: "Sym(s77)", getitem_19: "Sym(s77)", getitem_21: "Sym(s77)", getitem_23: "Sym(s77)", getitem_16: "f32[s77, 16]", getitem_18: "f32[s77, 16]", getitem_20: "f32[s77, 16]", getitem_22: "f32[s77, 16]", cos: "f32[s77, 16]", tangents_1: "f32[]"):
        expand: "f32[s77, 16]" = torch.ops.aten.expand.default(tangents_1, [primals_2, 16]);  tangents_1 = primals_2 = None
        partitioned_bw_subgraph_0_0 = self.partitioned_bw_subgraph_0_0
        invoke_subgraph_15 = torch.ops.higher_order.invoke_subgraph(partitioned_bw_subgraph_0_0, 'partitioned_bw_subgraph_0_0', getitem_23, getitem_22, expand);  partitioned_bw_subgraph_0_0 = getitem_23 = getitem_22 = None
        getitem_5: "f32[s77, 16]" = invoke_subgraph_15[1];  invoke_subgraph_15 = None
        add_1: "f32[s77, 16]" = torch.ops.aten.add.Tensor(expand, getitem_5);  expand = getitem_5 = None
        partitioned_bw_subgraph_0_3 = self.partitioned_bw_subgraph_0_1
        invoke_subgraph_13 = torch.ops.higher_order.invoke_subgraph(partitioned_bw_subgraph_0_3, 'partitioned_bw_subgraph_0_1', getitem_21, getitem_20, add_1);  partitioned_bw_subgraph_0_3 = getitem_21 = getitem_20 = add_1 = None
        getitem_8: "f32[s77, 16]" = invoke_subgraph_13[1];  invoke_subgraph_13 = None
        mul: "f32[s77, 16]" = torch.ops.aten.mul.Tensor(getitem_8, cos);  getitem_8 = cos = None
        partitioned_bw_subgraph_0_2 = self.partitioned_bw_subgraph_0_1
        invoke_subgraph_11 = torch.ops.higher_order.invoke_subgraph(partitioned_bw_subgraph_0_2, 'partitioned_bw_subgraph_0_1', getitem_19, getitem_18, mul);  partitioned_bw_subgraph_0_2 = getitem_19 = getitem_18 = mul = None
        getitem_11: "f32[s77, 16]" = invoke_subgraph_11[1];  invoke_subgraph_11 = None
        partitioned_bw_subgraph_0_1 = self.partitioned_bw_subgraph_0_1
        invoke_subgraph_9 = torch.ops.higher_order.invoke_subgraph(partitioned_bw_subgraph_0_1, 'partitioned_bw_subgraph_0_1', getitem_17, getitem_16, getitem_11);  partitioned_bw_subgraph_0_1 = getitem_17 = getitem_16 = getitem_11 = None
        getitem_14: "f32[s77, 16]" = invoke_subgraph_9[1];  invoke_subgraph_9 = None
        return (getitem_14, None)
    class partitioned_bw_subgraph_0_0(torch.nn.Module):
        def forward(self, primals_0: "Sym(s77)", primals_1: "f32[s77, 16]", tangents_0: "f32[s77, 16]"):
            sin: "f32[s77, 16]" = torch.ops.aten.sin.default(primals_1);  primals_1 = None
            neg: "f32[s77, 16]" = torch.ops.aten.neg.default(sin);  sin = None
            mul: "f32[s77, 16]" = torch.ops.aten.mul.Tensor(tangents_0, neg);  tangents_0 = neg = None
            return (None, mul)
    class partitioned_bw_subgraph_0_1(torch.nn.Module):
        def forward(self, primals_0: "Sym(s77)", primals_1: "f32[s77, 16]", tangents_0: "f32[s77, 16]"):
            sin: "f32[s77, 16]" = torch.ops.aten.sin.default(primals_1);  primals_1 = None
            neg: "f32[s77, 16]" = torch.ops.aten.neg.default(sin);  sin = None
            mul: "f32[s77, 16]" = torch.ops.aten.mul.Tensor(tangents_0, neg);  tangents_0 = neg = None
            return (None, mul)"""
            self.assertExpectedInline(
                normalize_gm(backend.bw_graphs[0].print_readable(print_output=False)),
                bw_expected,
                ignore_empty_lines=True,
            )

    def test_div(self):
        @nested_compile_region
        def gn(x):
            div = torch.div(1024, 256, rounding_mode="trunc")
            return div * torch.ones(64, div) * x

        def fn(x):
            return gn(x)

        x = torch.randn(64, 1, requires_grad=True)

        opt_fn = torch.compile(fn, fullgraph=True)

        ref = fn(x)
        res = opt_fn(x)
        self.assertEqual(ref, res)

    def test_udf_output(self):
        class Foo:
            def __init__(self, a, b):
                self.a = a
                self.b = b

        @nested_compile_region
        def gn(x, y):
            a = torch.sin(x)
            b = torch.cos(y)
            return Foo(a, b)

        def fn(x, y):
            foo1 = gn(x, y)
            foo2 = gn(foo1.a, y)
            return foo1.b + foo2.a  # + foo2.b

        backend = AotEagerAndRecordGraphs()

        opt_fn = torch.compile(fn, backend=backend, fullgraph=True)

        x = torch.randn(8, 8, requires_grad=True)
        y = torch.randn(8, 8, requires_grad=True)
        x_clone = x.detach().clone().requires_grad_(True)
        y_clone = y.detach().clone().requires_grad_(True)

        ref = fn(x, y)
        res = opt_fn(x_clone, y_clone)

        ref.sum().backward()
        res.sum().backward()

        self.assertEqual(ref, res)
        self.assertEqual(x.grad, x_clone.grad)

        if not TEST_WITH_CROSSREF:
            self.assertExpectedInline(
                normalize_gm(backend.graphs[0].print_readable(print_output=False)),
                """\
class GraphModule(torch.nn.Module):
    def forward(self, L_x_: "f32[8, 8]", L_y_: "f32[8, 8]"):
        l_x_ = L_x_
        l_y_ = L_y_

        subgraph_0 = self.subgraph_0
        invoke_subgraph = torch.ops.higher_order.invoke_subgraph(subgraph_0, 'subgraph_0', l_x_, l_y_);  subgraph_0 = l_x_ = None
        getitem: "f32[8, 8]" = invoke_subgraph[0]
        getitem_1: "f32[8, 8]" = invoke_subgraph[1];  invoke_subgraph = None

        subgraph_1 = self.subgraph_0
        invoke_subgraph_1 = torch.ops.higher_order.invoke_subgraph(subgraph_1, 'subgraph_0', getitem, l_y_);  subgraph_1 = getitem = l_y_ = None
        getitem_2: "f32[8, 8]" = invoke_subgraph_1[0];  invoke_subgraph_1 = None

        add: "f32[8, 8]" = getitem_1 + getitem_2;  getitem_1 = getitem_2 = None
        return (add,)

    class subgraph_0(torch.nn.Module):
        def forward(self, l_x_: "f32[8, 8]", l_y_: "f32[8, 8]"):
            a: "f32[8, 8]" = torch.sin(l_x_);  l_x_ = None

            b: "f32[8, 8]" = torch.cos(l_y_);  l_y_ = None
            return (a, b)
""",
            )

    def test_grad_accuracy_check(self):
        class Foo:
            def __init__(self, a, b):
                self.a = a
                self.b = b

        @nested_compile_region
        def gn(x):
            a = torch.sin(x)
            b = torch.cos(x)
            return (a, b)

        def fn(x):
            foo1 = gn(x)
            foo2 = gn(foo1[0])
            return foo1[1] + foo2[0] + foo2[1]

        backend = AotEagerAndRecordGraphs()

        opt_fn = torch.compile(fn, backend=backend, fullgraph=True)

        x = torch.randn(8, 8, requires_grad=True)
        x_clone = x.detach().clone().requires_grad_(True)
        x.grad = None
        x_clone.grad = None

        ref = fn(x)
        res = opt_fn(x_clone)

        ref.sum().backward()
        res.sum().backward()

        self.assertEqual(ref, res)
        self.assertEqual(x.grad, x_clone.grad)

        # We should see a single forward subgraph
        self.assertExpectedInline(
            empty_line_normalizer(
                normalize_gm(backend.fw_graphs[0].print_readable(print_output=False))
            ),
            """\
class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[8, 8]"):
        partitioned_fw_subgraph_0_1 = self.partitioned_fw_subgraph_0_1
        invoke_subgraph_4 = torch.ops.higher_order.invoke_subgraph(partitioned_fw_subgraph_0_1, 'partitioned_fw_subgraph_0_1', primals_1);  partitioned_fw_subgraph_0_1 = primals_1 = None
        getitem_10: "f32[8, 8]" = invoke_subgraph_4[2]
        getitem: "f32[8, 8]" = invoke_subgraph_4[0]
        getitem_1: "f32[8, 8]" = invoke_subgraph_4[1];  invoke_subgraph_4 = None
        partitioned_fw_subgraph_0_0 = self.partitioned_fw_subgraph_0_0
        invoke_subgraph_6 = torch.ops.higher_order.invoke_subgraph(partitioned_fw_subgraph_0_0, 'partitioned_fw_subgraph_0_0', getitem);  partitioned_fw_subgraph_0_0 = getitem = None
        getitem_11: "f32[8, 8]" = invoke_subgraph_6[2]
        getitem_2: "f32[8, 8]" = invoke_subgraph_6[0]
        getitem_3: "f32[8, 8]" = invoke_subgraph_6[1];  invoke_subgraph_6 = None
        add: "f32[8, 8]" = torch.ops.aten.add.Tensor(getitem_1, getitem_2);  getitem_1 = getitem_2 = None
        add_1: "f32[8, 8]" = torch.ops.aten.add.Tensor(add, getitem_3);  add = getitem_3 = None
        return (add_1, getitem_10, getitem_11)
    class partitioned_fw_subgraph_0_1(torch.nn.Module):
        def forward(self, primals_0: "f32[8, 8]"):
            sin: "f32[8, 8]" = torch.ops.aten.sin.default(primals_0)
            cos: "f32[8, 8]" = torch.ops.aten.cos.default(primals_0)
            return (sin, cos, primals_0)
    class partitioned_fw_subgraph_0_0(torch.nn.Module):
        def forward(self, primals_0: "f32[8, 8]"):
            sin: "f32[8, 8]" = torch.ops.aten.sin.default(primals_0)
            cos: "f32[8, 8]" = torch.ops.aten.cos.default(primals_0)
            return (sin, cos, primals_0)
""",
        )

        # The backward graph should be traced twice because tangents aliasing changed
        # Note that in the first partitioned_bw_subgraph_0_0, mul_1 is using tangents_1, which is
        # only correct when tangents_1 and tangents_0 are aliases.
        self.assertExpectedInline(
            empty_line_normalizer(
                normalize_gm(backend.bw_graphs[0].print_readable(print_output=False))
            ),
            """\
class GraphModule(torch.nn.Module):
    def forward(self, getitem_10: "f32[8, 8]", getitem_11: "f32[8, 8]", tangents_1: "f32[8, 8]"):
        partitioned_bw_subgraph_0_0 = self.partitioned_bw_subgraph_0_0
        invoke_subgraph_7 = torch.ops.higher_order.invoke_subgraph(partitioned_bw_subgraph_0_0, 'partitioned_bw_subgraph_0_0', getitem_11, tangents_1, tangents_1);  partitioned_bw_subgraph_0_0 = getitem_11 = None
        getitem_4: "f32[8, 8]" = invoke_subgraph_7[0];  invoke_subgraph_7 = None
        partitioned_bw_subgraph_0_1 = self.partitioned_bw_subgraph_0_1
        invoke_subgraph_5 = torch.ops.higher_order.invoke_subgraph(partitioned_bw_subgraph_0_1, 'partitioned_bw_subgraph_0_1', getitem_10, getitem_4, tangents_1);  partitioned_bw_subgraph_0_1 = getitem_10 = getitem_4 = tangents_1 = None
        getitem_7: "f32[8, 8]" = invoke_subgraph_5[0];  invoke_subgraph_5 = None
        return (getitem_7,)
    class partitioned_bw_subgraph_0_0(torch.nn.Module):
        def forward(self, primals_0: "f32[8, 8]", tangents_0: "f32[8, 8]", tangents_1: "f32[8, 8]"):
            sin_1: "f32[8, 8]" = torch.ops.aten.sin.default(primals_0)
            neg: "f32[8, 8]" = torch.ops.aten.neg.default(sin_1);  sin_1 = None
            mul: "f32[8, 8]" = torch.ops.aten.mul.Tensor(tangents_1, neg);  neg = None
            cos_1: "f32[8, 8]" = torch.ops.aten.cos.default(primals_0);  primals_0 = None
            mul_1: "f32[8, 8]" = torch.ops.aten.mul.Tensor(tangents_1, cos_1);  tangents_1 = cos_1 = None
            add: "f32[8, 8]" = torch.ops.aten.add.Tensor(mul, mul_1);  mul = mul_1 = None
            return (add,)
    class partitioned_bw_subgraph_0_1(torch.nn.Module):
        def forward(self, primals_0: "f32[8, 8]", tangents_0: "f32[8, 8]", tangents_1: "f32[8, 8]"):
            sin_1: "f32[8, 8]" = torch.ops.aten.sin.default(primals_0)
            neg: "f32[8, 8]" = torch.ops.aten.neg.default(sin_1);  sin_1 = None
            mul: "f32[8, 8]" = torch.ops.aten.mul.Tensor(tangents_1, neg);  tangents_1 = neg = None
            cos_1: "f32[8, 8]" = torch.ops.aten.cos.default(primals_0);  primals_0 = None
            mul_1: "f32[8, 8]" = torch.ops.aten.mul.Tensor(tangents_0, cos_1);  tangents_0 = cos_1 = None
            add: "f32[8, 8]" = torch.ops.aten.add.Tensor(mul, mul_1);  mul = mul_1 = None
            return (add,)
""",
        )

    def test_do_not_remove_used_output(self):
        # Test that the ggn's outputs are not pruned.

        @nested_compile_region
        def ggn(x):
            return torch.max(x, 0)

        @nested_compile_region
        def gn(x):
            a, b = ggn(x)
            return a, b

        def fn(x):
            _, b = ggn(x)
            c, d = gn(x)
            return b, c, d

        x = torch.randn(64, 1)

        ref = fn(x)
        gm = dynamo_graph_capture_for_export(fn)(x)

        res = gm(x)
        self.assertEqual(ref, res)

    @torch._dynamo.config.patch(inline_single_use_invoke_subgraph=False)
    def test_remove_unused_output(self):
        # Test that the ggn's graph's output is pruned.

        @nested_compile_region
        def ggn(x):
            return torch.max(x, 0)

        @nested_compile_region
        def gn(x):
            a, b = ggn(x)
            return a, b

        def fn(x):
            _, b = ggn(x)
            _, d = gn(x)
            return b, d

        x = torch.randn(64, 1)

        ref = fn(x)
        gm = dynamo_graph_capture_for_export(fn)(x)

        res = gm(x)
        self.assertEqual(ref, res)

        if not TEST_WITH_CROSSREF:
            self.assertExpectedInline(
                normalize_gm(gm.print_readable(print_output=False)),
                """\
class GraphModule(torch.nn.Module):
    def forward(self, x):
        _fn_args = (x, )
        L_x_, = self._dynamo_bytecode_flatten(*_fn_args)
        l_x_ = L_x_

        subgraph_0 = self.subgraph_0
        invoke_subgraph = torch.ops.higher_order.invoke_subgraph(subgraph_0, 'subgraph_0', l_x_);  subgraph_0 = None
        b: "i64[1]" = invoke_subgraph[1];  invoke_subgraph = None

        subgraph_1 = self.subgraph_1
        invoke_subgraph_1 = torch.ops.higher_order.invoke_subgraph(subgraph_1, 'subgraph_1', l_x_);  subgraph_1 = l_x_ = None
        getitem_4: "i64[1]" = invoke_subgraph_1[0];  invoke_subgraph_1 = None
        return self._dynamo_bytecode_unflatten((b, getitem_4,), _fn_args)

    class subgraph_0(torch.nn.Module):
        def forward(self, l_x_: "f32[64, 1]"):
            max_1 = torch.max(l_x_, 0);  l_x_ = None
            getitem: "f32[1]" = max_1[0]
            getitem_1: "i64[1]" = max_1[1];  max_1 = None
            return (getitem, getitem_1)

    class subgraph_1(torch.nn.Module):
        def forward(self, l_x_: "f32[64, 1]"):
            subgraph_0 = self.subgraph_0
            invoke_subgraph = torch.ops.higher_order.invoke_subgraph(subgraph_0, 'subgraph_0', l_x_);  subgraph_0 = l_x_ = None
            a: "f32[1]" = invoke_subgraph[0];  a = None
            b: "i64[1]" = invoke_subgraph[1];  invoke_subgraph = None
            return (b,)

        class subgraph_0(torch.nn.Module):
            def forward(self, l_x_: "f32[64, 1]"):
                max_1 = torch.max(l_x_, 0);  l_x_ = None
                getitem: "f32[1]" = max_1[0]
                getitem_1: "i64[1]" = max_1[1];  max_1 = None
                return (getitem, getitem_1)
""",
            )

    @torch._dynamo.config.patch(trace_autograd_ops=True)
    def test_trace_autograd_ops_partitions_bw_invoke_subgraph(self):
        """
        Checks that the backward invoke_subgraphs have been partitioned.
        """

        @nested_compile_region
        def gn(x, w):
            return torch.matmul(x, w)

        def fn(x, w):
            # Call gn twice so it doesn't get inlined as single-use
            out1 = gn(x, w)
            out2 = gn(x, w)
            loss = (out1 + out2).sum()
            (grad_w,) = torch.autograd.grad(loss, w)
            return loss.detach(), grad_w

        x = torch.randn(4, 4)
        w = torch.randn(4, 4, requires_grad=True)

        ref = fn(x, w)

        backend = AotEagerAndRecordGraphs()
        opt_fn = torch.compile(fn, backend=backend, fullgraph=True)
        res = opt_fn(x, w)
        self.assertEqual(ref, res)

        self.assertExpectedInline(
            normalize_gm(backend.fw_graphs[0].print_readable(print_output=False)),
            """\
class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[4, 4]", arg1_1: "f32[4, 4]"):
        partitioned_fw_subgraph_0_0 = self.partitioned_fw_subgraph_0_0
        invoke_subgraph_4 = torch.ops.higher_order.invoke_subgraph(partitioned_fw_subgraph_0_0, 'partitioned_fw_subgraph_0_0', arg1_1, arg0_1);  partitioned_fw_subgraph_0_0 = None
        getitem_8: "f32[4, 4]" = invoke_subgraph_4[1]
        getitem: "f32[4, 4]" = invoke_subgraph_4[0];  invoke_subgraph_4 = None
        partitioned_fw_subgraph_0_1 = self.partitioned_fw_subgraph_0_0
        invoke_subgraph_6 = torch.ops.higher_order.invoke_subgraph(partitioned_fw_subgraph_0_1, 'partitioned_fw_subgraph_0_0', arg1_1, arg0_1);  partitioned_fw_subgraph_0_1 = arg1_1 = arg0_1 = None
        getitem_9: "f32[4, 4]" = invoke_subgraph_6[1]
        getitem_1: "f32[4, 4]" = invoke_subgraph_6[0];  invoke_subgraph_6 = None
        add: "f32[4, 4]" = torch.ops.aten.add.Tensor(getitem, getitem_1);  getitem = getitem_1 = None
        sum_1: "f32[]" = torch.ops.aten.sum.default(add);  add = None
        detach: "f32[]" = torch.ops.aten.detach.default(sum_1)
        ones_like: "f32[]" = torch.ops.aten.ones_like.default(sum_1, pin_memory = False, memory_format = torch.preserve_format);  sum_1 = None
        expand: "f32[4, 4]" = torch.ops.aten.expand.default(ones_like, [4, 4]);  ones_like = None
        partitioned_bw_subgraph_0_1 = self.partitioned_bw_subgraph_0_0
        invoke_subgraph_7 = torch.ops.higher_order.invoke_subgraph(partitioned_bw_subgraph_0_1, 'partitioned_bw_subgraph_0_0', getitem_9, expand);  partitioned_bw_subgraph_0_1 = getitem_9 = None
        getitem_3: "f32[4, 4]" = invoke_subgraph_7[1];  invoke_subgraph_7 = None
        partitioned_bw_subgraph_0_0 = self.partitioned_bw_subgraph_0_0
        invoke_subgraph_5 = torch.ops.higher_order.invoke_subgraph(partitioned_bw_subgraph_0_0, 'partitioned_bw_subgraph_0_0', getitem_8, expand);  partitioned_bw_subgraph_0_0 = getitem_8 = expand = None
        getitem_6: "f32[4, 4]" = invoke_subgraph_5[1];  invoke_subgraph_5 = None
        add_1: "f32[4, 4]" = torch.ops.aten.add.Tensor(getitem_3, getitem_6);  getitem_3 = getitem_6 = None
        return (detach, add_1)
    class repeated_subgraph0(torch.nn.Module):
        def forward(self, arg0_1: "f32[4, 4]", arg1_1: "f32[4, 4]"):
            mm: "f32[4, 4]" = torch.ops.aten.mm.default(arg0_1, arg1_1);  arg0_1 = arg1_1 = None
            return (mm,)
    class repeated_subgraph1(torch.nn.Module):
        def forward(self, arg0_1: "f32[4, 4]", arg1_1: "f32[4, 4]", arg2_1: "f32[4, 4]"):
            mm: "f32[4, 4]" = torch.ops.aten.mm.default(arg0_1, arg1_1);  arg1_1 = None
            t: "f32[4, 4]" = torch.ops.aten.t.default(arg0_1);  arg0_1 = None
            mm_1: "f32[4, 4]" = torch.ops.aten.mm.default(t, arg2_1);  t = arg2_1 = None
            return (None, mm_1, mm)
    class partitioned_fw_subgraph_0_0(torch.nn.Module):
        def forward(self, primals_0: "f32[4, 4]", primals_1: "f32[4, 4]"):
            mm: "f32[4, 4]" = torch.ops.aten.mm.default(primals_0, primals_1);  primals_1 = None
            t: "f32[4, 4]" = torch.ops.aten.t.default(primals_0);  primals_0 = None
            return (mm, t)
    class partitioned_bw_subgraph_0_0(torch.nn.Module):
        def forward(self, t: "f32[4, 4]", tangents_0: "f32[4, 4]"):
            mm_1: "f32[4, 4]" = torch.ops.aten.mm.default(t, tangents_0);  t = tangents_0 = None
            return (None, mm_1)""",
            ignore_comments=True,
            ignore_empty_lines=True,
        )

    @torch._dynamo.config.patch(
        trace_autograd_ops=True, inline_single_use_invoke_subgraph=False
    )
    def test_trace_autograd_ops_with_activation_checkpointing(self):
        from torch.utils.checkpoint import checkpoint

        @nested_compile_region
        def gn(x):
            return torch.matmul(x, x)

        def fn(x):
            def body(x):
                y = torch.sin(x)
                z = gn(y)
                return torch.relu(z)

            out1 = checkpoint(body, x, use_reentrant=False)
            out2 = checkpoint(body, x, use_reentrant=False)
            loss = (out1 + out2).sum()
            (grad,) = torch.autograd.grad(loss, x)
            return loss.detach(), grad

        x = torch.randn(4, 4, requires_grad=True)

        ref = fn(x)
        opt_fn = torch.compile(fn, backend="aot_eager", fullgraph=True)
        res = opt_fn(x)
        self.assertEqual(ref, res)

    @torch._dynamo.config.patch(inline_single_use_invoke_subgraph=False)
    def test_autocast_state_in_identifier(self):
        # The traced ops and output dtypes of a region depend on the autocast
        # state, so only calls under the same state can share a subgraph.
        def make_fn(region):
            def fn(x):
                a = region(x)
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    b = region(x)
                return a, b, region(x)

            return fn

        # nested_compile_region stores its options on the function, so each
        # region needs a function of its own.
        def gn(x):
            return x.mm(x)

        def gn_with_hash(x):
            return x.mm(x)

        x = torch.randn(4, 4)
        for name, region in (
            ("reuse condition", nested_compile_region(gn)),
            (
                "reuse hash",
                nested_compile_region(reuse_hash_fn=lambda x: 0)(gn_with_hash),
            ),
        ):
            with self.subTest(name):
                torch._dynamo.reset()
                fn = make_fn(region)
                backend = AotEagerAndRecordGraphs()
                res = torch.compile(fn, backend=backend, fullgraph=True)(x)
                self.assertEqual(res, fn(x))
                identifiers = [
                    node.args[1]
                    for node in backend.graphs[0].graph.find_nodes(
                        op="call_function",
                        target=torch.ops.higher_order.invoke_subgraph,
                    )
                ]
                self.assertEqual(
                    identifiers, ["subgraph_0", "subgraph_1", "subgraph_0"]
                )

    @torch._dynamo.config.patch(inline_single_use_invoke_subgraph=False)
    def test_autocast_set_by_region(self):
        # The subgraph traced for the call inside the block already has the
        # region's own autocast applied, so the outer one must not apply again.
        @nested_compile_region
        def gn(x):
            with torch.autocast("cpu", enabled=False):
                return x.mm(x)

        def outside_first(x, w):
            a = gn(x)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                b = gn(x).mm(w)
            return a, b

        def inside_first(x, w):
            with torch.autocast("cpu", dtype=torch.bfloat16):
                b = gn(x).mm(w)
            return gn(x), b

        for requires_grad in (False, True):
            x = torch.randn(4, 4, requires_grad=requires_grad)
            w = torch.randn(4, 4, requires_grad=requires_grad)
            for fn in (outside_first, inside_first):
                with self.subTest(fn.__name__, requires_grad=requires_grad):
                    torch._dynamo.reset()
                    opt_fn = torch.compile(fn, backend="aot_eager", fullgraph=True)
                    res, ref = opt_fn(x, w), fn(x, w)
                    self.assertEqual(res, ref)
                    if requires_grad:
                        self.assertEqual(
                            torch.autograd.grad(res[0].sum() + res[1].sum(), (x, w)),
                            torch.autograd.grad(ref[0].sum() + ref[1].sum(), (x, w)),
                        )
                        with torch.autocast("cpu", dtype=torch.bfloat16):
                            self.assertEqual(opt_fn(x, w), fn(x, w))

    def test_reuse_entries_per_autocast_state(self):
        # Each autocast state has its own max_reuse_entries budget.
        def gn(x):
            return x.sin() * 2

        def gn_with_hash(x):
            return x.sin() * 2

        x = torch.randn(4)
        for name, region in (
            ("reuse condition", nested_compile_region(max_reuse_entries=1)(gn)),
            (
                "reuse hash",
                nested_compile_region(reuse_hash_fn=lambda x: 0, max_reuse_entries=1)(
                    gn_with_hash
                ),
            ),
        ):

            def fn(x):
                a = region(x)
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    b = region(x)
                return a, b

            with self.subTest(name):
                torch._dynamo.reset()
                res = torch.compile(fn, backend="aot_eager", fullgraph=True)(x)
                self.assertEqual(res, fn(x))


_reuse_test_global = None


@skipIfTorchDynamo("Not a torch._dynamo test")
class TestInvokeSubgraphCompileDevice(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @parametrize("tracing_mode", ["fake", "symbolic"])
    @parametrize("noncontiguous_grad", [False, True])
    def test_make_fx_backward(self, device, tracing_mode, noncontiguous_grad):
        from torch._higher_order_ops.invoke_subgraph import invoke_subgraph
        from torch.fx.experimental.proxy_tensor import make_fx

        subgraph = torch.fx.symbolic_trace(lambda x: (x.sin(),))

        def f(x, grad):
            (y,) = invoke_subgraph(subgraph, "sin", x)
            return torch.autograd.grad(y, x, grad)[0]

        x = torch.randn(3, 4, device=device, requires_grad=True)
        grad = (
            torch.randn(4, 3, device=device).t()
            if noncontiguous_grad
            else torch.randn_like(x)
        )
        gm = make_fx(f, tracing_mode=tracing_mode)(x, grad)
        self.assertEqual(gm(x, grad), x.cos() * grad)

    @torch._dynamo.config.patch(canonicalize_output_graph_node_order=True)
    def test_return_none(self, device):
        from torch.nn import functional as F

        weight = torch.ones(
            1000, device=device, dtype=torch.float32, requires_grad=True
        )
        ones = torch.ones(1000, device=device, dtype=torch.float32)

        @nested_compile_region
        def fn(x, train):
            return F.dropout(x * weight, 0.33, train)

        @torch._dynamo.optimize_assert("inductor")
        def run(x, train=True):
            return fn(x, train)

        r1 = run(ones, train=False)
        r1.sum().backward()
        weight.grad.clone()

    @requires_gpu_and_triton
    @torch._dynamo.config.patch(canonicalize_output_graph_node_order=True)
    def test_ac_rng_cudagraphs(self, device):
        def fn1(q, k, v):
            return torch.nn.functional.scaled_dot_product_attention(
                q, k, v, attn_mask=None, dropout_p=0.5, is_causal=True
            )

        @nested_compile_region
        def fn1_checkpoint(q, k, v):
            return torch.utils.checkpoint.checkpoint(fn1, q, k, v, use_reentrant=False)

        def fn(q, k, v):
            return fn1_checkpoint(q, k, v) + fn1_checkpoint(q.cos(), k, v)

        q = torch.randn(
            1, 1, 32, 32, device=device, dtype=torch.bfloat16, requires_grad=True
        )
        k = torch.randn(
            1, 1, 32, 32, device=device, dtype=torch.bfloat16, requires_grad=True
        )
        v = torch.randn(
            1, 1, 32, 32, device=device, dtype=torch.bfloat16, requires_grad=True
        )

        res = torch.compile(
            fn, backend="inductor", fullgraph=True, mode="reduce-overhead"
        )(q, k, v)
        res.sum().backward()

    @requires_gpu_and_triton
    @torch._dynamo.config.patch(canonicalize_output_graph_node_order=True)
    def test_triton_kernel_native(self, device):
        from torch.testing._internal.triton_utils import add_kernel

        def call_triton_add(
            x: torch.Tensor,
            y: torch.Tensor,
            output: torch.Tensor,
            grid_type: int,
            num=1,
            positional=False,
        ):
            n_elements = output.numel()

            def grid_fn(meta):
                return (triton.cdiv(num, meta["BLOCK_SIZE"]),)

            if grid_type == 0:
                grid = (x.numel(),)
            elif grid_type == 1:
                grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
            else:
                grid = grid_fn

            if positional:
                add_kernel[grid](x, y, output, n_elements, 16)
            else:
                add_kernel[grid](x, y, output, n_elements, BLOCK_SIZE=16)

            return output

        @nested_compile_region
        def gn(x, y):
            o = torch.zeros_like(x)
            call_triton_add(x, y, o, 0)
            return o.sin()

        def fn(x, y):
            x = x.sin()
            y = y.sin()
            z = gn(x, y)
            return gn(z, y)

        t1 = torch.rand(5, device=device)
        t2 = torch.rand(5, device=device)

        ref = fn(t1, t2)
        backend = AotEagerAndRecordGraphs()

        opt_fn = torch.compile(fn, backend=backend, fullgraph=True)

        self.assertEqual(opt_fn(t1, t2), ref)

        # NOTE THAT THIS TEST DOES NOT REALLY WORK
        # We wanted one invoke_subgraph called twice, but because of
        # constant_args_idx changing in the graph, the graph equivalence fails

        if not TEST_WITH_CROSSREF:
            self.assertExpectedInline(
                normalize_gm(backend.graphs[0].print_readable(print_output=False)),
                """\
class GraphModule(torch.nn.Module):
    def forward(self, L_x_: "f32[5]", L_y_: "f32[5]"):
        l_x_ = L_x_
        l_y_ = L_y_

        sin: "f32[5]" = l_x_.sin();  l_x_ = None

        sin_1: "f32[5]" = l_y_.sin();  l_y_ = None

        subgraph_0 = self.subgraph_0
        invoke_subgraph = torch.ops.higher_order.invoke_subgraph(subgraph_0, 'subgraph_0', sin, sin_1);  subgraph_0 = sin = None
        getitem: "f32[5]" = invoke_subgraph[0];  invoke_subgraph = None

        subgraph_1 = self.subgraph_0
        invoke_subgraph_1 = torch.ops.higher_order.invoke_subgraph(subgraph_1, 'subgraph_0', getitem, sin_1);  subgraph_1 = getitem = sin_1 = None
        getitem_1: "f32[5]" = invoke_subgraph_1[0];  invoke_subgraph_1 = None
        return (getitem_1,)

    class subgraph_0(torch.nn.Module):
        def forward(self, x: "f32[5]", y: "f32[5]"):
            o: "f32[5]" = torch.zeros_like(x)

            triton_kernel_wrapper_mutation = torch.ops.higher_order.triton_kernel_wrapper_mutation(kernel_idx = 0, constant_args_idx = 0, grid = [(5, 1, 1)], tma_descriptor_metadata = {}, kwargs = {'in_ptr0': x, 'in_ptr1': y, 'out_ptr': o}, launch_kwargs = ('BLOCK_SIZE',));  x = y = triton_kernel_wrapper_mutation = None

            sin: "f32[5]" = o.sin();  o = None
            return (sin,)
""",
            )

    @requires_gpu_and_triton
    @torch._dynamo.config.patch(canonicalize_output_graph_node_order=True)
    def test_preserves_strides(self, device):
        class _CustomPass(PatternMatcherPass):
            def __init__(self) -> None:
                super().__init__()

            def __call__(self, g: torch.fx.Graph):
                self.apply(g)

        g = _CustomPass()
        called = False

        x = torch.randn(4, 4, 2, 2, device=device)
        other = torch.randn(4, 4, 2, 2, device=device)

        @register_graph_pattern(
            CallFunctionVarArgs(torch.ops.aten.permute),
            pass_dict=g,
        )
        def _(match, *args, **kwargs):
            flat_args, spec = pytree.tree_flatten((args, kwargs))

            def decomp(*flat_args):
                args, kwargs = pytree.tree_unflatten(flat_args, spec)
                return torch.ops.mylib.force_channels_last(
                    torch.ops.aten.permute(*args, **kwargs)
                )

            nonlocal called
            called = True
            match.replace_by_example(decomp, flat_args)

        from torch._inductor import config

        with torch.library._scoped_library("mylib", "FRAGMENT") as lib:
            lib.define(
                "force_channels_last(Tensor x) -> Tensor",
                tags=[torch._C.Tag.flexible_layout],
            )

            def impl2(x):
                return x.clone(memory_format=torch.channels_last)

            lib.impl("force_channels_last", impl2, "CompositeExplicitAutograd")

            lib.define(
                "add_op(Tensor x, Tensor y) -> Tensor",
            )

            def impl(x, y):
                out = y.clone()  # contiguous with strides (16, 4, 2, 1)
                out.add_(x.transpose(-1, -2))
                return out

            def meta(x, y):
                return torch.empty_like(y, memory_format=torch.contiguous_format)

            lib.impl("add_op", impl, "CompositeExplicitAutograd")
            lib.impl("add_op", meta, "Meta")

            @nested_compile_region
            def gn(y, z):
                return torch.ops.mylib.add_op.default(y, z)

            def f(x, other):
                y = x.transpose(2, 3).contiguous().transpose(2, 3)
                z = y.sin().transpose(2, 3)
                return gn(y, z)

            with config.patch(
                post_grad_custom_post_pass=g,
            ):
                f_compile = torch.compile(f, fullgraph=True)
                self.assertEqual(f(x, other), f_compile(x, other))
                self.assertTrue(called)

    @requires_gpu_and_triton
    @torch._dynamo.config.patch(canonicalize_output_graph_node_order=True)
    def test_preserves_output_strides(self, device):
        # Have a graph pass that changes strides for the output op of the
        # invoke_subgraph, and check if the output strides are preserved
        x = torch.randn(4, 4, 2, 2, device=device)
        other = torch.randn(4, 4, 2, 2, device=device)

        class _CustomPass(PatternMatcherPass):
            def __init__(self) -> None:
                super().__init__()

            def __call__(self, g: torch.fx.Graph):
                self.apply(g)

        g = _CustomPass()
        called = False

        @register_graph_pattern(
            CallFunctionVarArgs(torch.ops.aten.permute),
            pass_dict=g,
        )
        def _(match, *args, **kwargs):
            flat_args, spec = pytree.tree_flatten((args, kwargs))

            def decomp(*flat_args):
                args, kwargs = pytree.tree_unflatten(flat_args, spec)
                return torch.ops.mylib.force_channels_last(
                    torch.ops.aten.permute(*args, **kwargs)
                )

            nonlocal called
            called = True
            match.replace_by_example(decomp, flat_args)

        from torch._inductor import config

        with torch.library._scoped_library("mylib", "FRAGMENT") as lib:
            lib.define(
                "force_channels_last(Tensor x) -> Tensor",
                tags=[torch._C.Tag.flexible_layout],
            )

            def impl2(x):
                return x.clone(memory_format=torch.channels_last)

            lib.impl("force_channels_last", impl2, "CompositeExplicitAutograd")

            lib.define(
                "add_op(Tensor x, Tensor y) -> Tensor",
            )

            def impl(x, y):
                # Check that the input strides are preserved. This helps in
                # testing that the HOP preserves the output strides.
                if x.stride() != (16, 4, 1, 2):
                    raise AssertionError(
                        f"Expected x.stride() == (16, 4, 1, 2), got {x.stride()}"
                    )
                if y.stride() != (16, 4, 2, 1):
                    raise AssertionError(
                        f"Expected y.stride() == (16, 4, 2, 1), got {y.stride()}"
                    )
                out = y.clone()  # contiguous with strides (16, 4, 2, 1)
                out.add_(x.transpose(-1, -2))
                return out

            def meta(x, y):
                return torch.empty_like(y, memory_format=torch.contiguous_format)

            lib.impl("add_op", impl, "CompositeExplicitAutograd")
            lib.impl("add_op", meta, "Meta")

            @nested_compile_region
            def gn(x, other):
                y = x.transpose(2, 3).contiguous().transpose(2, 3)
                z = y.sin().transpose(2, 3)
                return y, z

            def f(x, other):
                y, z = gn(x, other)
                return torch.ops.mylib.add_op.default(y, z)

            with config.patch(
                post_grad_custom_post_pass=g,
            ):
                f_compile = torch.compile(f, fullgraph=True)
                self.assertEqual(f(x, other), f_compile(x, other))
                self.assertTrue(called)

    @torch._functorch.config.patch("donated_buffer", True)
    @requires_gpu_and_triton
    def test_reused_subgraph_square_backward(self, device):
        @nested_compile_region
        def region(x, weight):
            return x / torch.sqrt(x.square().mean(dim=-1, keepdim=True) + 1e-5) * weight

        def fn(x, weight1, weight2):
            return region(x, weight1).sum() + region(x, weight2).sum()

        inputs = (
            torch.randn(4, 8, device=device, requires_grad=True),
            torch.randn(1, 8, device=device, requires_grad=True),
            torch.randn(1, 8, device=device, requires_grad=True),
        )
        compiled_inputs = tuple(
            value.detach().clone().requires_grad_(True) for value in inputs
        )

        fn(*inputs).backward()
        torch.compile(fn, fullgraph=True)(*compiled_inputs).backward()

        self.assertEqual(inputs[0].grad, compiled_inputs[0].grad)


@skipIfTorchDynamo("Not a torch._dynamo test")
@torch._dynamo.config.patch(canonicalize_output_graph_node_order=True)
class TestInvokeSubgraphCompileCUDA(TestCase):
    hw_classification = HardwareClassification.CUDA

    @requires_cuda_and_triton
    @unittest.skipIf(not PLATFORM_SUPPORTS_FLASH_ATTENTION, "Requires sm80 or later.")
    def test_sdpa(self):
        @nested_compile_region
        def gn(q, k, v):
            return torch.nn.functional.scaled_dot_product_attention(
                q, k, v, attn_mask=None, dropout_p=0.0, is_causal=True
            )

        def fn(q, k, v):
            with torch.nn.attention.sdpa_kernel(
                [torch.nn.attention.SDPBackend.FLASH_ATTENTION]
            ):
                return gn(q, k, v)

        q = torch.randn(
            1, 1, 32, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        k = torch.randn(
            1, 1, 32, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        v = torch.randn(
            1, 1, 32, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )

        ref = fn(q, k, v)
        opt_fn = torch.compile(fn, backend="inductor", fullgraph=True)
        res = opt_fn(q, k, v)
        res.sum().backward()
        self.assertEqual(ref, res)

        res = opt_fn(q, k, v)
        res.sum().backward()


@skipIfTorchDynamo("Not a torch._dynamo test")
@instantiate_parametrized_tests
class TestInvokeSubgraphReuse(TestCase):
    hw_classification = HardwareClassification.GENERIC

    @contextlib.contextmanager
    def _count_speculate_calls(self):
        count = 0
        orig = torch._dynamo.variables.higher_order_ops.speculate_subgraph_with_auto_output_flattening

        def _counting(*args, **kwargs):
            nonlocal count
            count += 1
            return orig(*args, **kwargs)

        with mock.patch.object(
            torch._dynamo.variables.higher_order_ops,
            "speculate_subgraph_with_auto_output_flattening",
            _counting,
        ):
            yield lambda: count

    def _reuse_runner(self, fn, *prefix, backend=None, **kwargs):
        backend = EagerAndRecordGraphs() if backend is None else backend
        compiled = torch._dynamo.optimize(backend, nopython=True, **kwargs)(fn)
        count = self.enterContext(self._count_speculate_calls())

        def check(*args, traces=None, frames=None, expected=None):
            xs = (*prefix, *args)
            self.assertEqual(compiled(*xs), fn(*xs) if expected is None else expected)
            if traces is not None:
                self.assertEqual(count(), traces)
            if frames is not None:
                self.assertEqual(len(backend.graphs), frames)

        return check

    def test_reused_region_dependency_walks_are_shared(self):
        class WithDefaults(Holder):
            scale = 2

        mapped = _map_nested_region(lambda x, h: x * h.scale + h.tensor.shape[0])
        fn = lambda x, hs: (hs[1].scale, mapped(x, hs), hs[-1].tensor.sin())
        holders = [WithDefaults(tensor=torch.ones(2)) for _ in range(9)]
        holders[-1].tensor = holders[-2].tensor
        path = "torch._guards.Guard.source_dependencies"
        original = torch._guards.Guard.source_dependencies
        walks = self.enterContext(mock.patch(path, autospec=True, side_effect=original))
        exported = []
        run = self._reuse_runner(fn, torch.ones(1), guard_export_fn=exported.extend)
        run(holders, traces=1, frames=1)
        for i in range(len(holders)):
            names = [g.create_fn_name() for g in exported if g.name == f"L['hs'][{i}]"]
            self.assertEqual(names.count("TYPE_MATCH"), 1)
            self.assertEqual(names.count("NOT_PRESENT_IN_GENERIC_DICT"), 1)
        visited = [id(call.args[0]) for call in walks.call_args_list]
        self.assertTrue(visited)
        self.assertCountEqual(visited, set(visited))
        holders[-1].tensor = holders[-1].tensor.clone()
        run(holders, frames=2)

    @parametrize("child", [0, 1])
    @parametrize(
        "field", ["scale", "op", "data", "mapping", "hooks", "cond", "cond_reused"]
    )
    def test_reused_region_runtime_guard(self, child, field):
        pred = torch.tensor(True)

        @nested_compile_region
        def inner(x, h):
            if field.startswith("cond"):
                return torch.cond(pred, lambda: x * h.scale, lambda: x - h.scale)
            return h.module(h.op(x) * h.scale + h.data.shape[0] + next(iter(h.mapping)))

        pair = _map_nested_region(lambda x, hs: tuple(inner(x, h) for h in hs))

        base = Holder(op=torch.sin, scale=2, data=torch.ones(2), mapping={1: 0, 2: 0})
        base.module = torch.nn.Identity()
        base.module.register_forward_hook(lambda m, a, v: v + 1)
        base.module.register_forward_hook(lambda m, a, v: v * 2)
        pairs = [[copy.deepcopy(base) for _ in range(2)] for _ in range(2)]
        if field == "cond":
            pairs[0][1].scale = 4  # trace scales 2 and 4, then reuse 2
        run = self._reuse_runner(pair, torch.ones(1), dynamic=False)
        run(pairs, traces=4 if field == "cond" else 2, frames=1)
        h = pairs[1][child]
        updates = {"scale": 3, "op": torch.cos, "data": torch.ones(3)}
        target = "scale" if field.startswith("cond") else field
        if target in updates:
            setattr(h, target, updates[target])
        else:
            mapping = h.mapping if field == "mapping" else h.module._forward_hooks
            first = next(iter(mapping))
            mapping[first] = mapping.pop(first)
        run(pairs, frames=2)

    @torch._dynamo.config.patch(force_parameter_static_shapes=False)
    @parametrize("wrap", [torch.as_tensor, torch.nn.Parameter])
    @parametrize("mark", [None, mark_dynamic, maybe_mark_dynamic])
    def test_reused_region_static_to_dynamic_capture(self, wrap, mark):
        fixed = Holder(tensor=wrap(torch.ones(2)))
        torch._dynamo.mark_static(fixed.tensor, 0)
        dynamic = True if mark is None else None
        run = self._reuse_runner(_add_captured_sizes, torch.ones(1), dynamic=dynamic)
        for size in (2, 5, 7):
            other = Holder(tensor=wrap(torch.ones(size)))
            if mark is not None:
                mark(other.tensor, 0)
            run([fixed, other], traces=2, frames=1)

    @parametrize("kind", ["bounded", "unbacked", "false", "division"])
    def test_reused_region_shape_predicate(self, kind):
        shape_env, old = ShapeEnv(), sympy.Symbol("cached", integer=True)
        dim = shape_env.create_unbacked_symint().node.expr
        shape_env.constrain_symbol_range(dim, compiler_min=0, compiler_max=9)
        predicate = sympy.Ge(old, 0) if kind == "bounded" else sympy.Eq(old, 1)
        if kind == "division":
            predicate = sympy.Eq(FloorDiv(8, old), 2)
        match = Holder(
            entry=Holder(shape_guards=[predicate]),
            symbol_replacements={old: dim if kind in ("bounded", "unbacked") else 0},
            pending_shape_guards=[],
        )
        log = self.enterContext(mock.patch.object(reuse.hc_log, "debug"))
        self.assertEqual(reuse._shape_guards_match(shape_env, match), kind == "bounded")
        self.assertEqual(log.called, kind != "bounded")
        self.assertFalse(match.pending_shape_guards)

    @parametrize(
        "kind",
        ["prebuilt", "size", "stride", "offset", "remapped_stride", "remapped_offset"],
    )
    def test_reused_region_shared_capture_symbol(self, kind):
        @_map_nested_region
        def region(x, holder, fixed):
            if kind == "prebuilt":
                return x.sum() + holder.tensor
            data = holder.tensor + 2
            other = holder.layout if kind.startswith("remapped") else fixed.tensor
            if kind.endswith("stride"):
                other = x.expand(other.stride(0))
            elif kind.endswith("offset"):
                other = x.expand(other.storage_offset())
            return torch.cat([data, other])

        def fn(x, holders, fixed):
            if kind == "prebuilt":
                x = holders[0].tensor.clone()
            outputs = region(x, holders, fixed)
            size = x.shape[0] if kind == "prebuilt" else 2 * holders[1].tensor.shape[0]
            return x + 100 if outputs[1].shape[0] == size else x - 100

        layout = lambda: torch.ones(6, 5)[1:, 0]  # length, stride and offset are all 5
        fixed = Holder(tensor=layout())
        holders = [Holder(layout=layout()) for _ in range(2)]
        holders[0].tensor = _dynamic_capture(5) if kind == "prebuilt" else torch.ones(5)
        run = self._reuse_runner(fn, torch.ones(1), dynamic=True)
        for size, traces, frames in ((5, 2, 1), (7, 4, 2), (9, 4, 2)):
            holders[1].tensor = _dynamic_capture(size)
            run(holders, fixed, traces=traces, frames=frames)

    @parametrize("case", ["same", "different", "collision"])
    def test_reused_region_overlapping_operands(self, case):
        region = nested_compile_region(lambda p, child: p.child.tensor + child.tensor)

        def fn(a, b, orphan):
            if case == "collision":
                return region(a, b.child), region(b, orphan)
            p = a if case == "same" else b
            return region(a, a.child), region(p, p.child), region(p, orphan)

        a, b, orphan = [Holder(tensor=torch.tensor(n)) for n in (1, 2, 3)]
        run = self._reuse_runner(fn, Holder(child=a), Holder(child=b))
        run(orphan, traces=1 if case == "collision" else 2)

    @parametrize("mode", ["hint", "max", "min", "reject"])
    def test_reused_region_dynamic_capture_branch(self, mode):
        @_map_nested_region
        def fn(x, holder):
            return x + holder.tensor.sum() + (17 if holder.tensor.shape[0] >= 6 else 0)

        sizes = (6, 7, 5, 2) if mode == "min" else (5, 2, 6, 7)
        holders = [Holder(tensor=_dynamic_capture(sizes[0])) for _ in range(2)]
        if mode in ("min", "max"):
            mark_dynamic(holders[0].tensor, 0, **{mode: sizes[0]})

        def reject(match, *args):
            tx = match.tx
            (predicate,) = match.pending_shape_guards
            self.assertEqual(predicate, next(iter(predicate.free_symbols)) < 6)
            self.assertNotIn(predicate, [g.expr for g in tx.output.shape_env.guards])
            captures = {match.remap_source(s) for s in match.condition.tensor_sources}
            for node in tx.output.graph.find_nodes(op="call_method"):
                if node.target in ("size", "stride", "storage_offset"):
                    self.assertNotIn(node.args[0].meta["grapharg"].source, captures)
            return False

        if mode == "reject":
            cls = reuse.SubgraphReuseMatch
            self.enterContext(mock.patch.object(cls, "capture_policy_matches", reject))
        run = self._reuse_runner(fn, torch.ones(1))
        run(holders, traces=2 if mode == "reject" else 1)
        holders[-1].tensor.add_(3)
        run(holders)
        for size, frames in zip(sizes, (1, 1, 2, 2)):
            holders[-1] = Holder(tensor=_dynamic_capture(size))
            run(holders, frames=frames)

    @parametrize("second_capture", ["static", "dynamic", "shared", "independent"])
    def test_reused_region_symbolic_first_capture(self, second_capture):
        @_map_nested_region
        def regions(x, holder):
            size = holder.tensor.shape[0]
            return holder.tensor + x, x + size, x.expand(size).clone()

        def fn(x, holders):
            outputs = regions(x, holders)
            return outputs[0][0].shape[0] == outputs[1][0].shape[0], outputs

        count = 9 if second_capture == "independent" else 2
        dynamic = second_capture in ("dynamic", "independent")
        make_tensor = _dynamic_capture if dynamic else torch.ones
        holders = [Holder(tensor=make_tensor(5)) for _ in range(count)]
        run = self._reuse_runner(fn, torch.ones(1))
        for size in (5, 7, 9, 5):
            changing = holders if second_capture == "independent" else holders[:1]
            for index, holder in enumerate(changing):
                n = 13 + index if index and size != 5 else size
                holder.tensor = _dynamic_capture(n)
            if second_capture == "shared":
                holders[1].tensor = holders[0].tensor
            run(holders, traces=2 if second_capture == "static" else 1, frames=1)

    @parametrize("op", ["scalar", "offset", "static", "data", "integer", "unused"])
    def test_reused_region_captured_symbol_source(self, op):
        @_map_nested_region
        def region(x, h):
            if op == "integer":
                return x.expand(h.scale).clone()
            if op in ("scalar", "unused"):
                return x + h.scale
            return x + (h.tensor if op == "data" else h.tensor.storage_offset())

        preload = op == "unused"
        fn = lambda x, hs: region(hs[0].tensor.clone() if preload else x, hs)
        sizes = {"data": range(10), "static": (0, 1, 1), "unused": (2, 2)}
        holder = lambda n: Holder(scale=n, tensor=torch.arange(12.0)[n : n + 2])
        holders = list(map(holder, sizes.get(op, (5, 3, 7))))
        if preload:
            holders[0].tensor = _dynamic_capture(5)
            del holders[1].tensor
        recompile = preload or op == "integer"
        dynamic = None if recompile else op in ("scalar", "offset")
        run = self._reuse_runner(fn, torch.ones(1), dynamic=dynamic)
        traces = {"integer": len(holders), "static": 2}.get(op, 1)
        run(holders, traces=traces, frames=1)
        if recompile:
            holders[0].scale = 8
        elif op != "static":
            holders[-1] = holder(6)
        run(holders, traces=traces + int(recompile), frames=1 + int(recompile))

    @torch._dynamo.config.patch(install_free_tensors=True)
    @parametrize("attr", ["buffer", "size", "stride"])
    def test_reused_region_graph_attribute(self, attr):
        @_map_nested_region
        def fn(x, m):
            value = m.running_mean if attr == "buffer" else getattr(m.weight, attr)(0)
            return x + value

        layers = [torch.nn.BatchNorm1d(3) for _ in range(9)]
        run = self._reuse_runner(fn, torch.ones(1))
        run(layers, traces=1, frames=1)
        if attr == "buffer":
            layers[1].running_mean.add_(2)
            run(layers, frames=1)
        else:
            layers[-1].weight = torch.nn.Parameter(torch.ones(4, 5)[:, 0])
            run(layers, traces=3, frames=2)

    def test_reuse_distinct_guard_exemptions(self):
        left, right = source.LocalSource("a"), source.LocalSource("b")
        check = GuardBuilder.NOT_DUPLICATE_INPUT
        for skip in (source.SkipGuardSource, source.OptimizerSource):
            for a, b in ((skip(left), right), (left, skip(right))):
                check(object(), a.make_guard(check), b)

    @parametrize("first,second", list(product((False, True), repeat=2)))
    def test_reused_region_sourceless_grad(self, first, second):
        region = nested_compile_region(lambda t: t + t.grad)

        def fn(x, y):
            return region(x.float() if first else x), region(y.float() if second else y)

        x, y = torch.tensor(1.0), torch.tensor(10.0)
        x.grad, y.grad = torch.tensor(3.0), torch.tensor(7.0)
        self._reuse_runner(fn)(x, y, traces=2 if first or second else 1, frames=1)

    @parametrize("first_parameter", [False, True])
    @parametrize("second_parameter", [False, True])
    def test_reused_region_tensor_operand_type(self, first_parameter, second_parameter):
        @nested_compile_region
        def region(t):
            return t + (10 if isinstance(t, torch.nn.Parameter) else 1)

        def fn(first, second):
            return (
                region(first if first_parameter else first.clone()),
                region(second if second_parameter else second.clone()),
            )

        first = torch.nn.Parameter(torch.tensor(1.0), requires_grad=False)
        second = torch.nn.Parameter(torch.tensor(2.0), requires_grad=False)
        traces = 1 if first_parameter == second_parameter else 2
        self._reuse_runner(fn)(first, second, traces=traces, frames=1)

    def test_reused_region_sourceless_storage_offset(self):
        region = nested_compile_region(lambda x: x + x.storage_offset())
        run = self._reuse_runner(lambda x, w: (region(x), region(w[1:])))
        with self.assertLogs(reuse.hc_log, "DEBUG") as logs:
            with self.assertRaisesRegex(UncapturedHigherOrderOpError, "storage_offset"):
                run(torch.ones(4), torch.arange(5.0))
        self.assertIn("sourceless operand dependency: L['x']", "\n".join(logs.output))

    def test_reused_region_explicit_spec_parameter_captures(self):
        fn = _map_nested_region(lambda x, m: sum(x @ w for w in m))
        layer = lambda: torch.nn.ParameterList(torch.randn(3, 3) for _ in range(12))
        layers = [layer() for _ in range(9)]
        shapes = {"x": TensorSpec([ShapeVar("batch"), 3])}
        backend = EagerAndRecordGraphs()
        run = self._reuse_runner(fn, backend=backend, dynamic_shapes=shapes)
        for batch in (2, 4):
            run(torch.randn(batch, 3), layers, traces=1, frames=1)
        inputs = backend.graphs[0].graph.find_nodes(op="placeholder")
        names = [n.name for n in inputs if "_parameters_" in n.name]
        expected = [f"l_items_{j}_parameters_{i}_" for j in range(9) for i in range(12)]
        self.assertEqual(names, expected)

    @parametrize(
        "read", [lambda t: t.shape[0], lambda t: t.size(0), lambda t: len(tuple(t))]
    )
    def test_reused_region_preloaded_tensor_metadata(self, read):
        @_map_nested_region
        def region(x, h):
            return x + read(h.tensor) + isinstance(h.tensor, torch.nn.Parameter)

        fn = lambda x, hs: ([h.tensor.shape for h in hs], region(x, hs))
        tensors = [torch.ones(0), torch.ones(3)]
        tensors.extend(torch.nn.Parameter(torch.ones(3)) for _ in range(2))
        run = self._reuse_runner(fn, torch.ones(1), dynamic=False)
        run([Holder(tensor=t) for t in tensors], traces=3, frames=1)

    @parametrize("shape", [(1, 5), (2,)])
    def test_reused_region_resize_captured_data(self, shape):
        region = nested_compile_region(lambda x, h: x + h.tensor.sin().shape[0])

        def fn(x, first, second):
            a = region(x, first)
            second.tensor.data = torch.ones(shape)
            return a, region(x, second)

        x = torch.ones(1)
        run = self._reuse_runner(fn, x)
        holders = [Holder(tensor=torch.ones(5)) for _ in range(2)]
        run(*holders, traces=2, frames=1, expected=(x + 5, x + shape[0]))

    def test_reused_region_automatic_capture_policy(self):
        fn = lambda x, hs, op: _add_captured_sizes(op(x), hs)
        run = self._reuse_runner(fn, torch.ones(1))
        sin = [(2, 2, 1), (5, 5, 2), (7, 5, 2)]
        cos = [(2, 8, 3), (5, 8, 3)]
        for op, cases in ((torch.sin, sin), (torch.cos, cos)):
            for size, traces, frames in cases:
                holders = [Holder(tensor=torch.ones(n)) for n in (5, 2, size)]
                run(holders, op, traces=traces, frames=frames)

    def test_reuse_order_annotations_include_guard_dependencies(self):
        root = source.LocalSource("holder")
        maps = [source.AttrSource(root, name) for name in ("first", "second")]
        keys = [source.ConstDictKeySource(m, 0) for m in maps]
        left, right = (source.DictGetItemSource(k.base, k) for k in keys)
        check = functools.partial(GuardBuilder.DUPLICATE_INPUT, source_b=right)
        tx = mock.Mock()
        tx.output.guards.get_guards_for_source.return_value = [left.make_guard(check)]
        tx.output.guard_on_key_order = set(maps)
        tx.output.side_effects.mutated_sources = set()
        args = (tx, reuse.InputFingerprint([], []), OrderedSet([left]))
        condition = reuse.build_reuse_condition(*args)
        self.assertEqual(condition.guard_on_key_order, tx.output.guard_on_key_order)
        self.assertIn(right, condition.traced_sources)

        tx.output.resolve_source_value.side_effect = {left: None}.__getitem__
        with self.assertRaisesRegex(RuntimeError, "dependencies.*DUPLICATE_INPUT"):
            reuse.build_reuse_condition(*args)
        tx.output.side_effects.mutated_sources.add(right)
        self.assertIsNone(reuse.build_reuse_condition(*args))

    @parametrize("first,second", list(product((False, True), repeat=2)))
    @parametrize("operands", ["explicit", "captured", "mixed", "views"])
    def test_reused_region_captured_tensor_aliases(self, first, second, operands):
        @nested_compile_region
        def region(a, b):
            left = a.tensor if operands == "captured" else a
            right = b.tensor if operands in ("captured", "mixed") else b
            if operands in ("mixed", "views"):
                return left + (left is right)
            return left + 3 * right + (left is right)

        def fn(x, hs):
            if operands in ("mixed", "views"):
                x = x.contiguous()
            if operands == "views":
                return tuple(region(x, h.tensor.contiguous()) for h in hs[1:])
            left = hs[0] if operands == "captured" else x
            right = [h.tensor for h in hs[1:]] if operands == "explicit" else hs[1:]
            return tuple(region(left, other) for other in right)

        x = torch.ones(1)
        holders = [Holder(tensor=x if dup else x * 3) for dup in (True, first, second)]
        run = self._reuse_runner(fn, x)
        run(holders, traces=1 if first == second else 2)
        holders[-1].tensor = x * 3
        run(holders, frames=2 if second else 1)

    @parametrize(
        "make",
        [IdentityItem, object, list, dict, set, tuple, range, slice]
        + [OrderedDict, defaultdict, deque, frozenset, torch.Size, FunctionType],
        name_fn=lambda make: make.__name__,
    )
    @parametrize("outer_read", [False, True])
    def test_reused_region_python_identity(self, make, outer_read):
        body = lambda x, a, b: x + (a is b) + (b is a)
        if make is IdentityItem:
            body = lambda x, a, b: x + a.value + b.value + (a is b) + (a == b)

        # Read explicit operands in the caller, or preload the captured field for IdentityItem.
        if explicit := outer_read and make is not IdentityItem:
            region = nested_compile_region(body)
            fn = lambda x, hs: tuple(region(x, h.a, h.b) for h in hs)
        else:
            region = _map_nested_region(lambda x, h: body(x, h.a, h.b))
            fn = lambda x, hs: (outer_read and _lexical.tensor.a.value, region(x, hs))

        args = {tuple: ([1],), torch.Size: ([1],), range: (2,), slice: (2,)}
        args[FunctionType] = ((lambda: None).__code__, globals())
        a, b, c, d = (make(*args.get(make, ())) for _ in range(4))
        hs = [Holder(a=a, b=b), Holder(a=c, b=c), Holder(a=d, b=d)]
        self.enterContext(mock.patch.object(_lexical, "tensor", hs[0]))
        guards = []
        run = self._reuse_runner(fn, torch.ones(1), guard_export_fn=guards.extend)
        run(hs, traces=3 if explicit else 2, frames=1)
        names = [g.create_fn_name() for g in guards if g.code_list]
        self.assertEqual(names.count("NOT_DUPLICATE_INPUT"), 1)
        hs[-1].b = b
        run(hs, frames=2)
        if make is IdentityItem:
            d.value += 4
            run(hs, frames=3)

    def test_single_hashed_region_immutable_identity(self):
        same = lambda x, h: x + (h.a is h.b)
        fn = nested_compile_region(same, reuse_hash_fn=lambda *_: 0)
        a, b = tuple(range(2)), tuple(range(2))
        run = self._reuse_runner(fn, torch.ones(1))
        run(Holder(a=a, b=b), traces=1)
        run(Holder(a=a, b=a), traces=2)

    def test_reused_region_intermediate_container_identity(self):
        region = nested_compile_region(lambda x, a, b: x + (a is b))

        def fn(x, it):
            pairs = [([1], [1]), ([1],) * 2, (next(it), next(it))]
            return tuple(region(x, a, b) for a, b in pairs)

        a, b, x = [], [], torch.ones(1)
        run = self._reuse_runner(fn, x)
        for i, other in enumerate((b, a), 1):
            run(iter((a, other)), expected=(x, x + 1, x + (a is other)), traces=3 * i)

    def test_precompile_region_mixed_scope_alias(self):
        x = torch.ones(1)
        self.enterContext(mock.patch.object(_lexical, "tensor", x * 2))

        inputs = (_lexical.tensor, x * 5)
        expected = [_lexical.call(x, t) for t in inputs]
        session = precompile_capture(_lexical.call, backend="eager")
        with session as run:
            self.assertEqual([run(x, t) for t in inputs], expected)
        loaded = torch._precompile._runnable_from_pair(*session.snapshot_artifact())
        self.assertEqual([loaded(x, t) for t in inputs], expected)

    @parametrize("scope", ["closure", "global", "preloaded"])
    def test_reused_region_lexical_tensor_alias(self, scope):
        x, y = torch.ones(1), torch.full((1,), 3.0)
        captured = x

        @nested_compile_region
        def region(a):
            other = captured if scope == "closure" else _lexical.tensor
            return a + (10 if a is other else 20)

        def fn(x, y):
            shapes = (x.shape, _lexical.tensor.shape) if scope == "preloaded" else None
            return region(captured if scope == "closure" else x), region(y), shapes

        self.enterContext(mock.patch.object(_lexical, "tensor", x))
        run = self._reuse_runner(fn)
        run(x, y, traces=2)
        captured = _lexical.tensor = y
        run(x, y, frames=2)

    def test_reused_region_distinct_closures(self):
        make = lambda t: nested_compile_region(lambda x: x + t)
        a, b = (make(torch.tensor([value])) for value in (2.0, 5.0))
        self._reuse_runner(lambda x: (a(x), b(x), a(x), b(x)))(torch.ones(1), traces=2)

    def test_reused_region_rejected_getter(self):
        seen = []

        class Property:
            @property
            def tensor(self):
                seen.append(1)
                return torch.ones(5)

        holders = [Holder(tensor=torch.ones(5)), Property()]
        run = self._reuse_runner(_add_captured_sizes)
        run(torch.ones(1), holders, expected=(torch.full((1,), 6.0),) * 2, traces=2)
        self.assertEqual(seen, [1])

    def test_subgraph_reuse_skips_tracing(self):
        @nested_compile_region
        def gn(x, y):
            return torch.mul(x, y)

        def fn(x, y):
            a = gn(x, y)
            b = gn(x, y)
            c = gn(x, y)
            return a + b + c

        x = torch.randn(8)
        y = torch.randn(8)

        with self._count_speculate_calls() as count:
            torch.compile(fn, backend="aot_eager", fullgraph=True)(x, y)

        self.assertEqual(count(), 1)

    def test_subgraph_reuse_nan_constant(self):
        # nan != nan under IEEE eq; the reuse check must compare constants
        # bitwise so a nan constant input still allows subgraph reuse.
        @nested_compile_region
        def gn(x, c: float):
            return x * c

        def fn(x):
            a = gn(x, float("nan"))
            b = gn(x, float("nan"))
            return torch.stack([a, b])

        x = torch.randn(8)

        with self._count_speculate_calls() as count:
            res = torch.compile(fn, backend="aot_eager", fullgraph=True)(x)

        self.assertEqual(count(), 1)
        self.assertTrue(torch.isnan(res).all())

    def test_subgraph_no_reuse_neg_zero_constant(self):
        # -0.0 == 0.0 under IEEE eq, but a subgraph traced with 0.0 baked in
        # must not be reused for -0.0 (reciprocal flips sign of inf).
        @nested_compile_region
        def gn(x, c: float):
            return (x * c).reciprocal()

        def fn(x):
            a = gn(x, 0.0)
            b = gn(x, -0.0)
            return torch.stack([a, b])

        x = torch.ones(8)

        res = torch.compile(fn, backend="aot_eager", fullgraph=True)(x)
        self.assertEqual(res, fn(x))

    def test_subgraph_reuse_nan_arg(self):
        # Constants passed as arguments have sources, so reuse goes through
        # the snapshotted EQUALS_MATCH/CONSTANT_MATCH eval_fn path.
        @nested_compile_region
        def gn(x, c: float):
            return x * c

        def fn(x, c1, c2):
            return torch.stack([gn(x, c1), gn(x, c2)])

        x = torch.randn(8)
        n = float("nan")

        with self._count_speculate_calls() as count:
            res = torch.compile(fn, backend="aot_eager", fullgraph=True)(x, n, n)

        self.assertEqual(count(), 1)
        self.assertTrue(torch.isnan(res).all())

    def test_subgraph_no_reuse_neg_zero_arg(self):
        @nested_compile_region
        def gn(x, c: float):
            return (x * c).reciprocal()

        def fn(x, c1, c2):
            return torch.stack([gn(x, c1), gn(x, c2)])

        x = torch.ones(8)

        res = torch.compile(fn, backend="aot_eager", fullgraph=True)(x, 0.0, -0.0)
        self.assertEqual(res, fn(x, 0.0, -0.0))

    def test_subgraph_no_reuse_neg_zero_complex_arg(self):
        @nested_compile_region
        def gn(x, c: complex):
            return (x * c).real.reciprocal()

        def fn(x, c1, c2):
            return torch.stack([gn(x, c1), gn(x, c2)])

        x = torch.ones(8)
        c1, c2 = complex(0.0, 1.0), complex(-0.0, 1.0)

        res = torch.compile(fn, backend="aot_eager", fullgraph=True)(x, c1, c2)
        self.assertEqual(res, fn(x, c1, c2))

    def test_subgraph_no_reuse_neg_zero_dict_key(self):
        @nested_compile_region
        def gn(x, d):
            (k,) = d.keys()
            return (x * k).reciprocal()

        def fn(x, d1, d2):
            return torch.stack([gn(x, d1), gn(x, d2)])

        x = torch.ones(8)
        d1, d2 = {0.0: None}, {-0.0: None}

        with self._count_speculate_calls() as count:
            res = torch.compile(fn, backend="aot_eager", fullgraph=True)(x, d1, d2)

        self.assertEqual(count(), 2)
        self.assertEqual(res, fn(x, d1, d2))

    @parametrize("shared_key", [False, True])
    def test_subgraph_reuse_nan_dict_key(self, shared_key):
        @nested_compile_region
        def gn(x, d):
            (k,) = d.keys()
            return x * k

        def fn(x, d1, d2):
            return torch.stack([gn(x, d1), gn(x, d2)])

        x, key = torch.ones(8), float("nan")
        d1, d2 = {key: None}, {key if shared_key else float("nan"): None}
        with self._count_speculate_calls() as count:
            res = torch.compile(fn, backend="aot_eager", fullgraph=True)(x, d1, d2)

        self.assertEqual(count(), 1 if shared_key else 2)
        self.assertTrue(torch.isnan(res).all())

    def test_subgraph_reuse_nan_dict_key_identity(self):
        first = float("nan")

        @nested_compile_region
        def gn(x, d):
            (k,) = d.keys()
            return x + (k is first), x + (first in d), x + (hash(k) == hash(first))

        def fn(x, d1, d2):
            return gn(x, d1), gn(x, d2)

        x = torch.ones(8)
        d1, d2 = {first: None}, {float("nan"): None}
        res = torch.compile(fn, backend="aot_eager", fullgraph=True)(x, d1, d2)
        self.assertEqual(res, fn(x, d1, d2))

    def test_subgraph_reuse_different_shapes(self):
        @nested_compile_region
        def gn(x):
            return x.sin()

        def fn(x, y):
            a = gn(x)
            b = gn(y)
            return a.sum() + b.sum()

        x = torch.randn(4)
        y = torch.randn(8)

        with self._count_speculate_calls() as count:
            res = torch.compile(fn, backend="aot_eager", fullgraph=True)(x, y)

        # Different shapes → two separate traces
        self.assertEqual(count(), 2)
        self.assertEqual(res, fn(x, y))

    def test_subgraph_reuse_module(self):
        class Mod(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.c = 5

            @nested_compile_region
            def forward(self, x, y):
                return torch.mul(x, y).sin() + self.c

        mod = Mod()

        def fn(x, y):
            return mod(x, y) + mod(x, y)

        x = torch.randn(8, requires_grad=True)
        y = torch.randn(8, requires_grad=True)
        ref = fn(x, y)

        x_clone = x.detach().clone().requires_grad_(True)
        y_clone = y.detach().clone().requires_grad_(True)

        with self._count_speculate_calls() as count:
            res = torch.compile(fn, backend="aot_eager", fullgraph=True)(
                x_clone, y_clone
            )

        # Second call reuses the first trace
        self.assertEqual(count(), 1)
        ref.sum().backward()
        res.sum().backward()

        self.assertEqual(ref, res)
        self.assertEqual(x.grad, x_clone.grad)
        self.assertEqual(y.grad, y_clone.grad)

    def test_subgraph_reuse_module_different_instances(self):
        class Mod(torch.nn.Module):
            def __init__(self, c):
                super().__init__()
                self.c = c

            @nested_compile_region
            def forward(self, x, y):
                return torch.mul(x, y).sin() + self.c

        mod1 = Mod(5)
        mod2 = Mod(5)

        def fn(x, y):
            return mod1(x, y) + mod2(x, y)

        x = torch.randn(8, requires_grad=True)
        y = torch.randn(8, requires_grad=True)
        ref = fn(x, y)

        x_clone = x.detach().clone().requires_grad_(True)
        y_clone = y.detach().clone().requires_grad_(True)

        with self._count_speculate_calls() as count:
            res = torch.compile(fn, backend="aot_eager", fullgraph=True)(
                x_clone, y_clone
            )

        # mod1 and mod2 have the same structure and c value; source replacement
        # means only one trace is needed.
        self.assertEqual(count(), 1)
        ref.sum().backward()
        res.sum().backward()

        self.assertEqual(ref, res)
        self.assertEqual(x.grad, x_clone.grad)
        self.assertEqual(y.grad, y_clone.grad)

    def test_subgraph_reuse_tuple_output(self):
        @nested_compile_region
        def gn(x, y):
            return torch.sin(x), torch.cos(y)

        def fn(x, y):
            a1, a2 = gn(x, y)
            b1, b2 = gn(x, y)
            return a1 + b1, a2 + b2

        x = torch.randn(8, requires_grad=True)
        y = torch.randn(8, requires_grad=True)
        ref = fn(x, y)

        x_clone = x.detach().clone().requires_grad_(True)
        y_clone = y.detach().clone().requires_grad_(True)

        with self._count_speculate_calls() as count:
            res = torch.compile(fn, backend="aot_eager", fullgraph=True)(
                x_clone, y_clone
            )

        # Second call reuses the first trace
        self.assertEqual(count(), 1)
        sum(r.sum() for r in ref).backward()
        sum(r.sum() for r in res).backward()

        self.assertEqual(ref[0], res[0])
        self.assertEqual(ref[1], res[1])
        self.assertEqual(x.grad, x_clone.grad)
        self.assertEqual(y.grad, y_clone.grad)

    def test_subgraph_reuse_mutated_attribute(self):
        """Reuse must be skipped when a captured attribute is mutated between calls."""

        class Mod(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.c = 5

            @nested_compile_region
            def forward(self, x):
                return x * self.c

        mod = Mod()

        def fn(x):
            a = mod(x)
            mod.c = 10
            b = mod(x)
            return a + b

        x = torch.randn(8)
        # Eager: first call uses c=5, then c is set to 10, second call uses c=10.
        # Result = x*5 + x*10 = x*15.
        mod.c = 5
        ref = fn(x)
        self.assertEqual(ref, x * 15)

        # Compiled should produce the same result. If reuse incorrectly
        # fires, both calls would use c=5, giving x*10 instead of x*15.
        mod.c = 5
        with self._count_speculate_calls() as count:
            res = torch.compile(fn, backend="aot_eager", fullgraph=True)(x)
        self.assertEqual(ref, res)
        # c=5 and c=10 are distinct constants → two separate traces
        self.assertEqual(count(), 2)

    def test_subgraph_reuse_unrelated_attr_mutation(self):
        """Reuse should still fire when a different attribute is mutated."""

        class Mod(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.c = 5
                self.d = 100

            @nested_compile_region
            def forward(self, x):
                # Only reads self.c, never self.d
                return x * self.c

        mod = Mod()

        def fn(x):
            a = mod(x)
            mod.d = 999  # unrelated attribute
            b = mod(x)
            return a + b

        x = torch.randn(8)
        ref = fn(x)
        # Both calls use c=5, so result = x*5 + x*5 = x*10.
        self.assertEqual(ref, x * 10)

        with self._count_speculate_calls() as count:
            res = torch.compile(fn, backend="aot_eager", fullgraph=True)(x)

        self.assertEqual(ref, res)
        # Mutating mod.d should not prevent reuse of the subgraph that only reads mod.c.
        self.assertEqual(count(), 1)

    def test_subgraph_reuse_same_class_attr_mutated(self):
        """Reuse must be skipped when a captured attr changes between calls.

        submod1 and submod2 are instances of the same class with the same
        initial value for .c.  The first call traces submod1; the second call
        to submod2 could reuse the cache entry via source replacement.  But
        submod2.c is mutated between the two calls, so reuse must be skipped.
        """

        class Block(torch.nn.Module):
            def __init__(self, c):
                super().__init__()
                self.c = c

            @nested_compile_region
            def forward(self, x):
                return x * self.c

        submod1 = Block(5)
        submod2 = Block(5)  # same initial .c as submod1

        def fn(x):
            a = submod1(x)  # traces with c=5
            submod2.c = 10  # mutate submod2.c
            b = submod2(x)  # must NOT reuse the c=5 subgraph
            return a + b

        x = torch.randn(8)
        ref = fn(x)
        # a = x*5, b = x*10 → x*15
        self.assertEqual(ref, x * 15)

        submod2.c = 5  # reset for compiled run
        with self._count_speculate_calls() as count:
            res = torch.compile(fn, backend="aot_eager", fullgraph=True)(x)
        self.assertEqual(ref, res)
        # submod1 traces with c=5; submod2 has c mutated to 10 → two separate traces
        self.assertEqual(count(), 2)

    def test_subgraph_reuse_pre_existing_attr_guard(self):
        """Guards installed before the subgraph trace must still block incorrect reuse.

        If ``block.c`` is read in a conditional before the nested compile region,
        its guard is installed before ``guards_before`` is snapshotted and won't
        appear in the delta.  Reuse must still be rejected when a different module
        with a different ``c`` is passed.
        """

        class Block(torch.nn.Module):
            def __init__(self, c):
                super().__init__()
                self.c = c

        @nested_compile_region
        def apply_block(mod, x):
            return x * mod.c

        block1 = Block(5)
        block2 = Block(10)

        def fn(x):
            # The conditional installs EQUALS_MATCH on block1.c *before*
            # the subgraph trace snapshots guards_before.
            if block1.c == 5:
                a = apply_block(block1, x)
            else:
                a = x
            if block2.c == 10:
                b = apply_block(block2, x)
            else:
                b = x
            return a + b

        x = torch.randn(8)
        ref = fn(x)
        self.assertEqual(ref, x * 5 + x * 10)

        with self._count_speculate_calls() as count:
            res = torch.compile(fn, backend="aot_eager", fullgraph=True)(x)
        self.assertEqual(ref, res)
        # block1.c=5 and block2.c=10 differ → two separate traces
        self.assertEqual(count(), 2)

    def test_subgraph_reuse_mutated_captured_variable(self):
        """Reuse must be skipped when a captured (non-input) variable is mutated."""

        class Config:
            def __init__(self, c):
                self.c = c

        cfg = Config(5)

        @nested_compile_region
        def apply(x):
            # cfg is captured from closure, not an explicit input
            return x * cfg.c

        def fn(x):
            a = apply(x)
            cfg.c = 10
            b = apply(x)
            return a + b

        x = torch.randn(8)
        cfg.c = 5
        ref = fn(x)
        self.assertEqual(ref, x * 15)

        cfg.c = 5
        with self._count_speculate_calls() as count:
            res = torch.compile(fn, backend="aot_eager", fullgraph=True)(x)
        self.assertEqual(ref, res)
        # cfg.c=5 and cfg.c=10 are distinct → two separate traces
        self.assertEqual(count(), 2)

    def test_subgraph_reuse_synthetic_source(self):
        """Reuse must handle CustomClassObjectVariable with SyntheticLocalSource.

        Hoisted opaque value types get a SyntheticLocalSource that can't be
        resolved via VariableBuilder. On cache hit, stamp_out_subgraph must
        call synthetic_graph_input to create a fresh graph input.
        """
        from test_opaque_obj_v2 import HoistedString, op_with_string

        @nested_compile_region
        def gn(x):
            return op_with_string(x, HoistedString("double"))

        def fn(x):
            a = gn(x)
            b = gn(x)
            return a + b

        x = torch.randn(8)
        ref = fn(x)

        with self._count_speculate_calls() as count:
            res = torch.compile(fn, backend="aot_eager", fullgraph=True)(x)

        self.assertEqual(ref, res)
        self.assertEqual(count(), 1)

    def test_subgraph_reuse_synthetic_source_different_args(self):
        """Reuse when hoisted opaque ctor args differ across submodules."""
        from test_opaque_obj_v2 import HoistedString, op_with_string

        class Layer(torch.nn.Module):
            def __init__(self, name):
                super().__init__()
                self.name = name

            @nested_compile_region
            def forward(self, x):
                return op_with_string(x, HoistedString(self.name))

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layer0 = Layer("double")
                self.layer1 = Layer("square")
                self.layer2 = Layer("double")

            def forward(self, x):
                x = self.layer0(x)
                x = self.layer1(x)
                x = self.layer2(x)
                return x

        model = Model()
        x = torch.randn(8)
        ref = model(x)

        backend = EagerAndRecordGraphs()
        with self._count_speculate_calls() as count:
            res = torch.compile(model, backend=backend, fullgraph=True)(x)

        self.assertEqual(ref, res)
        self.assertEqual(count(), 1)

        self.assertEqual(len(backend.graphs), 1)
        if not TEST_WITH_CROSSREF:
            self.assertExpectedInline(
                normalize_gm(backend.graphs[0].print_readable(print_output=False)),
                """\
class GraphModule(torch.nn.Module):
    def forward(self, L_x_: "f32[8]", SYNTHETIC_LOCAL_tmp_0_ : test_opaque_obj_v2_HoistedString, SYNTHETIC_LOCAL_tmp_2_ : test_opaque_obj_v2_HoistedString, SYNTHETIC_LOCAL_tmp_4_ : test_opaque_obj_v2_HoistedString):
        l_x_ = L_x_
        synthetic_local_tmp_0_ = SYNTHETIC_LOCAL_tmp_0_
        synthetic_local_tmp_2_ = SYNTHETIC_LOCAL_tmp_2_
        synthetic_local_tmp_4_ = SYNTHETIC_LOCAL_tmp_4_

        subgraph_0 = self.subgraph_0
        invoke_subgraph = torch.ops.higher_order.invoke_subgraph(subgraph_0, 'subgraph_0', l_x_, synthetic_local_tmp_0_);  subgraph_0 = l_x_ = synthetic_local_tmp_0_ = None
        x: "f32[8]" = invoke_subgraph[0];  invoke_subgraph = None

        subgraph_1 = self.subgraph_0
        invoke_subgraph_1 = torch.ops.higher_order.invoke_subgraph(subgraph_1, 'subgraph_0', x, synthetic_local_tmp_2_);  x = synthetic_local_tmp_2_ = None
        x_1: "f32[8]" = invoke_subgraph_1[0];  invoke_subgraph_1 = None

        invoke_subgraph_2 = torch.ops.higher_order.invoke_subgraph(subgraph_1, 'subgraph_0', x_1, synthetic_local_tmp_4_);  subgraph_1 = x_1 = synthetic_local_tmp_4_ = None
        x_2: "f32[8]" = invoke_subgraph_2[0];  invoke_subgraph_2 = None
        return (x_2,)

    class subgraph_0(torch.nn.Module):
        def forward(self, l_x_: "f32[8]", synthetic_local_tmp_0_ : test_opaque_obj_v2_HoistedString):
            op_with_string_default: "f32[8]" = torch.ops.mylib.op_with_string.default(l_x_, synthetic_local_tmp_0_);  l_x_ = synthetic_local_tmp_0_ = None
            return (op_with_string_default,)
""",
            )

    def test_subgraph_reuse_symint_arg(self):
        """A symint arg must match on its expression, not on object identity.

        Each tensor holds its own SymInt objects, so the same symbol threaded
        through successive regions arrives as a different object every call.
        """

        @nested_compile_region
        def gn(x, n):
            return x * n

        def fn(x):
            a = gn(x, x.shape[0])
            b = gn(a, a.shape[0])
            return b

        x = torch.randn(8, 4)
        ref = fn(x)

        compiled = torch.compile(fn, backend="aot_eager", fullgraph=True, dynamic=True)
        with self._count_speculate_calls() as count:
            res = compiled(x)

        self.assertEqual(ref, res)
        self.assertEqual(count(), 1)

        x2 = torch.randn(5, 4)
        self.assertEqual(fn(x2), compiled(x2))

    def test_subgraph_reuse_transposed_buffer_dynamic(self):
        """Reuse must work when a region reads a transposed view of a buffer.

        `w.T` is desugared into an aten op traced into the subgraph, so the
        region only lifts `w` itself. With dynamic shapes the region also lifts
        the symint for the (specialized) feature dim.
        """

        class Layer(torch.nn.Module):
            def __init__(self, d):
                super().__init__()
                self.register_buffer("w", torch.randn(d, d))

            @nested_compile_region
            def forward(self, x):
                return torch.matmul(x, self.w.T)

        class Model(torch.nn.Module):
            def __init__(self, d, n):
                super().__init__()
                self.layers = torch.nn.ModuleList([Layer(d) for _ in range(n)])

            def forward(self, x):
                for layer in self.layers:
                    x = layer(x)
                return x

        model = Model(8, 3)
        x = torch.randn(4, 8)
        ref = model(x)

        backend = EagerAndRecordGraphs()
        compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=True)
        with self._count_speculate_calls() as count:
            res = compiled(x)

        self.assertEqual(ref, res)
        self.assertEqual(count(), 1)

        # A different batch size must not recompile.
        x2 = torch.randn(9, 8)
        self.assertEqual(model(x2), compiled(x2))

        self.assertEqual(len(backend.graphs), 1)
        if not TEST_WITH_CROSSREF:
            self.assertExpectedInline(
                normalize_gm(backend.graphs[0].print_readable(print_output=False)),
                """\
class GraphModule(torch.nn.Module):
    def forward(self, s77: "Sym(s77)", s27: "Sym(8)", L_x_: "f32[s77, 8]", L_self_modules_layers_modules_0_buffers_w_: "f32[8, 8]", L_self_modules_layers_modules_1_buffers_w_: "f32[8, 8]", L_self_modules_layers_modules_2_buffers_w_: "f32[8, 8]"):
        l_x_ = L_x_
        l_self_modules_layers_modules_0_buffers_w_ = L_self_modules_layers_modules_0_buffers_w_
        l_self_modules_layers_modules_1_buffers_w_ = L_self_modules_layers_modules_1_buffers_w_
        l_self_modules_layers_modules_2_buffers_w_ = L_self_modules_layers_modules_2_buffers_w_

        subgraph_0 = self.subgraph_0
        invoke_subgraph = torch.ops.higher_order.invoke_subgraph(subgraph_0, 'subgraph_0', l_self_modules_layers_modules_0_buffers_w_, s77, s27, l_x_);  subgraph_0 = l_self_modules_layers_modules_0_buffers_w_ = l_x_ = None
        x: "f32[s77, 8]" = invoke_subgraph[0];  invoke_subgraph = None
        subgraph_1 = self.subgraph_0
        invoke_subgraph_1 = torch.ops.higher_order.invoke_subgraph(subgraph_1, 'subgraph_0', l_self_modules_layers_modules_1_buffers_w_, s77, s27, x);  l_self_modules_layers_modules_1_buffers_w_ = x = None
        x_1: "f32[s77, 8]" = invoke_subgraph_1[0];  invoke_subgraph_1 = None
        invoke_subgraph_2 = torch.ops.higher_order.invoke_subgraph(subgraph_1, 'subgraph_0', l_self_modules_layers_modules_2_buffers_w_, s77, s27, x_1);  subgraph_1 = l_self_modules_layers_modules_2_buffers_w_ = s77 = s27 = x_1 = None
        x_2: "f32[s77, 8]" = invoke_subgraph_2[0];  invoke_subgraph_2 = None
        return (x_2,)

    class subgraph_0(torch.nn.Module):
        def forward(self, l_self_modules_layers_modules_0_buffers_w_: "f32[8, 8]", s77: "Sym(s77)", s27: "Sym(8)", l_x_: "f32[s77, 8]"):
            numpy_t: "f32[8, 8]" = torch.ops.aten.numpy_T(l_self_modules_layers_modules_0_buffers_w_);  l_self_modules_layers_modules_0_buffers_w_ = None
            matmul: "f32[s77, 8]" = torch.matmul(l_x_, numpy_t);  l_x_ = numpy_t = None
            return (matmul,)
""",
            )

    def test_subgraph_reuse_different_list_lengths(self):
        """Reuse must be skipped when list args have different lengths.

        The first call passes lists of length 2; the second passes lists of
        length 3.  The pytree treespec will differ, so the cache lookup must
        fall through and trigger a second trace.
        """

        @nested_compile_region
        def gn(xs, ys):
            return [a + b for a, b in zip(xs, ys)]

        def fn(xs1, ys1, xs2, ys2):
            a = gn(xs1, ys1)
            b = gn(xs2, ys2)
            return a, b

        xs1 = [torch.randn(4), torch.randn(4)]
        ys1 = [torch.randn(4), torch.randn(4)]
        xs2 = [torch.randn(4), torch.randn(4), torch.randn(4)]
        ys2 = [torch.randn(4), torch.randn(4), torch.randn(4)]

        ref = fn(xs1, ys1, xs2, ys2)

        with self._count_speculate_calls() as count:
            res = torch.compile(fn, backend="aot_eager", fullgraph=True)(
                xs1, ys1, xs2, ys2
            )

        # Different list lengths → treespec mismatch → two separate traces
        self.assertEqual(count(), 2)
        for r, e in zip(res, ref):
            for ri, ei in zip(r, e):
                self.assertEqual(ri, ei)

    def _cleanup_pytree_registration(self, cls):
        if cls in pytree.SUPPORTED_NODES:
            pytree._deregister_pytree_node(cls)

    def test_subgraph_reuse_pytree_classes_with_same_name(self):
        def register_box():
            @dataclass
            class Box:
                value: torch.Tensor

            pytree.register_dataclass(Box)
            self.addCleanup(self._cleanup_pytree_registration, Box)
            return Box

        left, right = register_box(), register_box()

        @nested_compile_region
        def region(x, box):
            return x + (5 if type(box) is left else 8)

        def fn(x, a, b):
            return region(x, box=a), region(x, box=b), region(x, box=a)

        x = torch.ones(1)
        self._reuse_runner(fn)(x, left(x), right(x), traces=2)

    @parametrize(
        "context_kind", ["scalar", "nested", "namedtuple", "ordered_dict", "deque"]
    )
    def test_subgraph_reuse_pytree_context_type(self, context_kind):
        Mode = namedtuple("Mode", ["value"])

        @dataclass
        class Box:
            value: torch.Tensor
            mode: bool | int

        def flatten(box):
            if context_kind == "scalar":
                return [box.value], box.mode
            if context_kind == "nested":
                return [box.value], {"mode": [(box.mode,)]}
            if context_kind == "namedtuple":
                return [box.value], Mode(box.mode)
            if context_kind == "ordered_dict":
                return [box.value], OrderedDict(mode=box.mode)
            return [box.value], deque([box.mode])

        def unflatten(children, context):
            if context_kind == "nested":
                context = context["mode"][0][0]
            elif context_kind == "ordered_dict":
                context = context["mode"]
            elif context_kind != "scalar":
                context = context[0]
            return Box(children[0], context)

        pytree.register_pytree_node(Box, flatten, unflatten)
        self.addCleanup(self._cleanup_pytree_registration, Box)

        @nested_compile_region
        def region(x, box):
            return x + (5 if type(box.mode) is bool else 8) + box.value

        def fn(x, a, b):
            return region(x, box=a), region(x, box=b), region(x, box=a)

        x = torch.ones(1)
        self._reuse_runner(fn)(x, Box(x, True), Box(x, 1), traces=2)

    @parametrize(
        "context_kind",
        [
            "float",
            "int",
            "slice",
            "size",
            "namedtuple",
            "namedtuple_subclass",
            "ordered_dict_attrs",
            "local_ordered_dict_attrs",
        ],
    )
    def test_subgraph_reuse_pytree_context_instance_state(self, context_kind):
        if context_kind == "float":
            first, second = float("2.5"), float("2.5")
        elif context_kind == "int":
            first, second = int("12345678"), int("12345678")
        elif context_kind == "slice":
            first, second = slice(2, 3), slice(2, 3)
        elif context_kind == "size":
            first, second = torch.Size([2, 3]), torch.Size([2, 3])
        elif context_kind == "namedtuple":
            Mode = namedtuple("Mode", ["value"])
            first, second = Mode(0), Mode(0)
        elif context_kind == "namedtuple_subclass":

            class Mode(namedtuple("ModeBase", ["value"])):
                __slots__ = ()

                def __eq__(self, other):
                    return self is other

            first, second = Mode(0), Mode(0)
        else:
            first, second = OrderedDict(), OrderedDict()
            first.mode, second.mode = 2, 5

        @dataclass
        class Box:
            value: torch.Tensor
            mode: int

        def flatten(box):
            if context_kind == "local_ordered_dict_attrs":
                mode = OrderedDict()
                mode.mode = box.mode
            else:
                mode = first if box.mode == 2 else second
            return [box.value], {"mode": mode}

        def unflatten(children, context):
            mode = context["mode"]
            if context_kind.endswith("_attrs"):
                return Box(children[0], mode.mode)
            return Box(children[0], 2 if mode is first else 5)

        pytree.register_pytree_node(Box, flatten, unflatten)
        self.addCleanup(self._cleanup_pytree_registration, Box)

        @nested_compile_region
        def region(x, box):
            return x + box.mode + box.value

        def fn(x, a, b):
            return region(x, box=a), region(x, box=b), region(x, box=a)

        x = torch.ones(1)
        self._reuse_runner(fn)(x, Box(x, 2), Box(x, 5), traces=2)

    def test_subgraph_reuse_kwargs_skips_unrelated_mutations(self):
        @nested_compile_region
        def region(x):
            return x.sin()

        def fn(x, unrelated):
            unrelated.append(1)
            return region(x=region(x=x))

        fingerprint = reuse.build_fingerprint_with_pytree
        visit = reuse.VariableTracker.visit
        walks = []

        def observe(*args, **kwargs):
            with mock.patch.object(reuse.VariableTracker, "visit", wraps=visit) as spy:
                result = fingerprint(*args, **kwargs)
            walks.extend(spy.call_args_list)
            return result

        with mock.patch.object(reuse, "build_fingerprint_with_pytree", observe):
            self._reuse_runner(fn)(torch.ones(1), [], traces=1, frames=1)
        for call in walks:
            roots = call.args[1]
            if isinstance(roots, list):
                self.assertNotIn(
                    source.LocalSource("unrelated", is_input=True),
                    [getattr(root, "source", None) for root in roots],
                )

    @parametrize("rebind", [False, True])
    def test_subgraph_reuse_published_pytree_context(self, rebind):
        @dataclass
        class Box:
            value: torch.Tensor
            mode: int

        modes = {}

        def flatten(box):
            return [box.value], {"mode": modes[box.mode]}

        def unflatten(children, context):
            return Box(children[0], 2 if context["mode"] is modes[2] else 5)

        pytree.register_pytree_node(Box, flatten, unflatten)
        self.addCleanup(self._cleanup_pytree_registration, Box)

        @nested_compile_region
        def region(x, box):
            return x + box.value + box.mode

        def fn(x):
            nonlocal modes
            if rebind:
                modes = {}
            modes[2], modes[5] = [0], [0]
            return (
                region(x, box=Box(x, 2)),
                region(x, box=Box(x, 5)),
                region(x, box=Box(x, 2)),
            )

        self._reuse_runner(fn)(torch.ones(1), traces=2)

    @parametrize("cyclic", [False, True])
    def test_subgraph_reuse_pytree_context_aliases(self, cyclic):
        @dataclass
        class Box:
            value: torch.Tensor
            mode: int

        def flatten(box):
            left = [0]
            right = left if box.mode == 2 else [0]
            context = {"pair": (left, right)}
            if cyclic:
                context["self"] = context
            return [box.value], context

        def unflatten(children, context):
            left, right = context["pair"]
            return Box(children[0], 2 if left is right else 5)

        pytree.register_pytree_node(Box, flatten, unflatten)
        self.addCleanup(self._cleanup_pytree_registration, Box)

        @nested_compile_region
        def region(x, box):
            return x + box.mode + box.value

        def fn(x, a, b):
            return region(x, box=a), region(x, box=b), region(x, box=a)

        x = torch.ones(1)
        self._reuse_runner(fn)(x, Box(x, 2), Box(x, 5), traces=3 if cyclic else 2)

    @parametrize("context_kind", ["set", "frozenset", "sparse", "nested"])
    def test_subgraph_reuse_pytree_set_context_order(self, context_kind):
        if context_kind in ("sparse", "nested"):
            a = set(range(100))
            for key in tuple(a):
                if key not in (1, 8):
                    a.remove(key)
            b = {1, 8}
        else:
            # -1 and -2 have the same hash, so insertion order breaks the tie.
            set_type = set if context_kind == "set" else frozenset
            a, b = set_type((-1, -2)), set_type((-2, -1))
        first, second = next(iter(a)), next(iter(b))
        self.assertNotEqual(first, second)

        @dataclass
        class Box:
            value: torch.Tensor
            mode: int

        def flatten(box):
            context = a if box.mode == first else b
            return [box.value], (context,) if context_kind == "nested" else context

        def unflatten(children, context):
            if context_kind == "nested":
                context = context[0]
            return Box(children[0], next(iter(context)))

        pytree.register_pytree_node(Box, flatten, unflatten)
        self.addCleanup(self._cleanup_pytree_registration, Box)

        @nested_compile_region
        def region(x, box):
            return x + box.mode + box.value

        def fn(x, a, b):
            return region(x, box=a), region(x, box=b), region(x, box=a)

        x = torch.ones(1)
        self._reuse_runner(fn)(x, Box(x, first), Box(x, second), traces=2)

    def test_subgraph_reuse_dataclass_pytree_arg(self):
        """Reuse must work for args that are registered pytree dataclasses.

        Fingerprinting such args goes through the pytree-flatten path of
        build_input_fingerprint (rather than the flat-leaf fast path), which
        must classify the tensor field inside the dataclass as a reusable
        leaf so that repeated calls with structurally-identical dataclass
        instances hit the cache instead of retracing every time.

        Note: this also passes on the pre-fix implementation (reuse already
        worked, just slowly by re-tracing pytree.tree_flatten's dispatch on
        every call) -- this guards the fingerprinting correctness, not the
        compile-time regression fixed alongside it (see
        test_subgraph_reuse_pytree_avoids_retracing_tree_flatten).
        """
        import dataclasses

        @dataclasses.dataclass
        class RegionInput:
            hidden: torch.Tensor

        pytree.register_pytree_node(
            RegionInput,
            lambda value: ([value.hidden], None),
            lambda children, _: RegionInput(*children),
        )
        self.addCleanup(self._cleanup_pytree_registration, RegionInput)

        @nested_compile_region
        def gn(inp):
            return inp.hidden.sin()

        def fn(x):
            out = x
            for _ in range(4):
                out = gn(RegionInput(out))
            return out

        x = torch.randn(8)
        ref = fn(x)

        with self._count_speculate_calls() as count:
            res = torch.compile(fn, backend="aot_eager", fullgraph=True)(x)

        # Same treespec/leaf types on every call -> single trace, rest reused.
        self.assertEqual(count(), 1)
        self.assertEqual(ref, res)

    def test_subgraph_reuse_pytree_avoids_retracing_tree_flatten(self):
        """Regression test for the #191809 compile-time blowup.

        build_input_fingerprint used to call
        _make_inlined(tx, pytree.tree_flatten) on every single reuse-lookup
        (i.e. once per region invocation, not once per compile), making
        Dynamo bytecode-trace tree_flatten's own recursive dispatch from
        scratch every time. Only the leaf-level flatten_fn of each container
        node should be inlined/traced now, so _make_inlined must never be
        called with pytree.tree_flatten itself for a plain dataclass arg.
        """
        import dataclasses

        from torch._dynamo.variables import invoke_subgraph as invoke_subgraph_mod

        def flatten_fn(value):
            return ([value.hidden], None)

        @dataclasses.dataclass
        class RegionInput:
            hidden: torch.Tensor

        pytree.register_pytree_node(
            RegionInput, flatten_fn, lambda children, _: RegionInput(*children)
        )
        self.addCleanup(self._cleanup_pytree_registration, RegionInput)

        @nested_compile_region
        def gn(inp):
            return inp.hidden.sin()

        def fn(x):
            out = x
            for _ in range(8):
                out = gn(RegionInput(out))
            return out

        x = torch.randn(8)

        orig_make_inlined = invoke_subgraph_mod._make_inlined
        inlined_fns = []

        def _tracking_make_inlined(tx, f):
            inlined_fns.append(f)
            return orig_make_inlined(tx, f)

        with (
            mock.patch.object(
                invoke_subgraph_mod, "_make_inlined", _tracking_make_inlined
            ),
            self._count_speculate_calls() as count,
        ):
            torch.compile(fn, backend="aot_eager", fullgraph=True)(x)

        # Reuse must still work (same treespec/tags on every call).
        self.assertEqual(count(), 1)
        # The dataclass's own flatten_fn must have been inlined at least
        # once, to confirm this test actually reaches
        # build_fingerprint_with_pytree rather than passing vacuously (e.g.
        # if a future change routed this case through the flat-leaf fast
        # path instead).
        self.assertIn(flatten_fn, inlined_fns)
        # But the *generic recursive dispatch* must not be re-traced on
        # every call -- that's the bug being fixed.
        self.assertNotIn(pytree.tree_flatten, inlined_fns)

    def test_subgraph_reuse_pytree_partial_flatten_fn(self):
        """flatten_fn need not be a plain function -- e.g. functools.partial.

        _make_inlined only supports plain Python functions (it always wraps
        its argument in a UserFunctionVariable, which graph-breaks on
        anything else). build_input_fingerprint must fall back rather than
        call _make_inlined directly on a non-function flatten_fn.
        """
        import dataclasses

        @dataclasses.dataclass
        class RegionInput:
            hidden: torch.Tensor

        def _flatten_impl(config_flag, value):
            return ([value.hidden], config_flag)

        pytree.register_pytree_node(
            RegionInput,
            functools.partial(_flatten_impl, "cfg"),
            lambda children, _: RegionInput(*children),
        )
        self.addCleanup(self._cleanup_pytree_registration, RegionInput)

        @nested_compile_region
        def gn(inp):
            return inp.hidden.cos()

        def fn(x):
            out = x
            for _ in range(4):
                out = gn(RegionInput(out))
            return out

        x = torch.randn(8)
        ref = fn(x)
        # fullgraph=True raises on any graph break instead of silently
        # falling back, so this proves the partial flatten_fn doesn't
        # graph-break.
        res = torch.compile(fn, backend="aot_eager", fullgraph=True)(x)
        self.assertEqual(ref, res)

    def test_subgraph_reuse_namedtuple_arg(self):
        """Reuse must work for args that are plain namedtuples.

        All namedtuple types are implicitly registered as pytree nodes under
        a single shared registry key (collections.namedtuple), unlike
        explicitly-registered dataclasses. The fingerprinting path must
        normalize the concrete namedtuple subtype to that shared key the same
        way pytree._get_node_type does, or it will be misclassified as an
        unsupported leaf and never get reused.
        """
        import collections

        RegionInput = collections.namedtuple("RegionInput", ["hidden"])

        @nested_compile_region
        def gn(inp):
            return inp.hidden.sin()

        def fn(x):
            out = x
            for _ in range(4):
                out = gn(RegionInput(out))
            return out

        x = torch.randn(8)
        ref = fn(x)

        with self._count_speculate_calls() as count:
            res = torch.compile(fn, backend="aot_eager", fullgraph=True)(x)

        self.assertEqual(count(), 1)
        self.assertEqual(ref, res)

    def test_subgraph_reuse_two_distinct_namedtuple_types(self):
        """Two different namedtuple types must not be conflated by reuse.

        Both types normalize to the same registry key (collections.
        namedtuple), so correctness depends on the concrete class surviving
        in the TreeSpec context (set by pytree._namedtuple_flatten, which
        returns type(d)) rather than being lost during normalization.
        """
        import collections

        Left = collections.namedtuple("Left", ["hidden"])
        Right = collections.namedtuple("Right", ["hidden"])

        @nested_compile_region
        def gn(inp):
            return inp.hidden.sin()

        def fn(x, y):
            a = gn(Left(x))
            b = gn(Right(y))
            # A second Left(...) call should hit the cache from the first,
            # proving reuse isn't simply broken outright (which would also
            # produce two traces, same as the false Left/Right conflation
            # this test is meant to catch).
            c = gn(Left(y))
            return a, b, c

        x = torch.randn(8)
        y = torch.randn(8)
        ref = fn(x, y)

        with self._count_speculate_calls() as count:
            res = torch.compile(fn, backend="aot_eager", fullgraph=True)(x, y)

        # Left and Right each need their own trace (2), but the second Left
        # call reuses the first rather than adding a third trace.
        self.assertEqual(count(), 2)
        self.assertEqual(ref, res)

    def test_subgraph_reuse_dataclass_pytree_kwarg(self):
        """Reuse must work for pytree dataclasses passed as kwargs.

        build_input_fingerprint's fast path only applies when there are no
        kwargs (build_input_fingerprint:217), so the pytree-flatten path
        (exercised here with a kwarg) is the one primarily exercised by
        real callers of nested_compile_region.
        """
        import dataclasses

        @dataclasses.dataclass
        class RegionInput:
            hidden: torch.Tensor

        pytree.register_pytree_node(
            RegionInput,
            lambda value: ([value.hidden], None),
            lambda children, _: RegionInput(*children),
        )
        self.addCleanup(self._cleanup_pytree_registration, RegionInput)

        @nested_compile_region
        def gn(*, inp):
            return inp.hidden.sin()

        def fn(x):
            out = x
            for _ in range(4):
                out = gn(inp=RegionInput(out))
            return out

        x = torch.randn(8)
        ref = fn(x)

        with self._count_speculate_calls() as count:
            res = torch.compile(fn, backend="aot_eager", fullgraph=True)(x)

        self.assertEqual(count(), 1)
        self.assertEqual(ref, res)

    def test_subgraph_reuse_nested_pytree_arg(self):
        """Reuse must work for multi-level nested pytree structures.

        Exercises the recursive `flatten(child)` call for a dict containing
        a tuple of a tensor and a registered dataclass, rather than only a
        depth-1 structure.
        """
        import dataclasses

        @dataclasses.dataclass
        class Wrapper:
            hidden: torch.Tensor

        pytree.register_pytree_node(
            Wrapper,
            lambda value: ([value.hidden], None),
            lambda children, _: Wrapper(*children),
        )
        self.addCleanup(self._cleanup_pytree_registration, Wrapper)

        @nested_compile_region
        def gn(d):
            b_tensor, wrapper = d["b"]
            return d["a"].sin() + b_tensor.cos() + wrapper.hidden.relu()

        def fn(x, y, z):
            out = x
            for _ in range(4):
                out = gn({"a": out, "b": (y, Wrapper(z))})
            return out

        x, y, z = torch.randn(8), torch.randn(8), torch.randn(8)
        ref = fn(x, y, z)

        with self._count_speculate_calls() as count:
            res = torch.compile(fn, backend="aot_eager", fullgraph=True)(x, y, z)

        self.assertEqual(count(), 1)
        self.assertEqual(ref, res)

    def test_subgraph_reuse_pytree_unsupported_leaf(self):
        """An arg containing an opaque/unregistered object must not crash.

        build_input_fingerprint's has_unknown flag is set instead, which
        gates reuse off for that call (the region is simply retraced) rather
        than raising or misclassifying the object. The object is built during
        tracing so it has no source and no guards; a sourceful one is reusable,
        see test_subgraph_reuse_pytree_sourceful_object_leaf.
        """

        class Opaque:
            def __init__(self, v):
                self.v = v

        @nested_compile_region
        def gn(pair):
            t, _opaque = pair
            return t.sin()

        def fn(x):
            out = x
            for _ in range(4):
                out = gn((out, Opaque(1)))
            return out

        x = torch.randn(8)
        ref = fn(x)

        with self._count_speculate_calls() as count:
            res = torch.compile(fn, backend="aot_eager", fullgraph=True)(x)

        # has_unknown must actually be reached: every call retraces rather
        # than misclassifying Opaque as something reusable.
        self.assertEqual(count(), 4)
        self.assertEqual(ref, res)

    def test_subgraph_reuse_pytree_sourceful_object_leaf(self):
        """An opaque object with a source is a reusable leaf inside a pytree.

        classify_vt tags it InputTag.OBJECT and reuse safety comes from
        re-evaluating the guards on its source, so unlike the sourceless case
        above the region is traced once.
        """

        class Opaque:
            def __init__(self, v):
                self.v = v

        @nested_compile_region
        def gn(pair):
            t, _opaque = pair
            return t.sin()

        def fn(pair):
            out = pair[0]
            for _ in range(4):
                out = gn((out, pair[1]))
            return out

        opaque = Opaque(1)
        x = torch.randn(8)
        ref = fn((x, opaque))

        with self._count_speculate_calls() as count:
            res = torch.compile(fn, backend="aot_eager", fullgraph=True)((x, opaque))

        self.assertEqual(count(), 1)
        self.assertEqual(ref, res)

    def test_subgraph_reuse_pytree_registry_change_stays_correct(self):
        """Correctness must hold even if the pytree registry changes
        between calls to an already-compiled function.

        build_fingerprint_with_pytree's fast path no longer installs a
        guard on the pytree registry itself for plain-function flatten_fns
        (see its docstring), on the theory that the registry can't change
        mid-trace, and a stale/changed registry can only affect whether a
        subgraph gets reused at compile time -- never the values the
        compiled graph actually computes. This pins that: after
        deregistering the pytree node the compiled artifact was built
        against, calling that artifact again (whether or not it triggers a
        recompile) must still produce correct results.
        """
        import dataclasses

        @dataclasses.dataclass
        class RegionInput:
            hidden: torch.Tensor

        pytree.register_pytree_node(
            RegionInput,
            lambda value: ([value.hidden], None),
            lambda children, _: RegionInput(*children),
        )
        self.addCleanup(self._cleanup_pytree_registration, RegionInput)

        @nested_compile_region
        def gn(inp):
            return inp.hidden.sin()

        def fn(x):
            out = x
            for _ in range(4):
                out = gn(RegionInput(out))
            return out

        x1 = torch.randn(8)
        ref1 = fn(x1)
        compiled = torch.compile(fn, backend="aot_eager", fullgraph=True)
        self.assertEqual(ref1, compiled(x1))

        # Deregister the pytree node the compiled artifact was built
        # against, then call it again -- via the same compiled wrapper, not
        # a fresh torch.compile call, so this exercises whatever guard
        # check (or lack thereof) protects the existing compiled artifact.
        self._cleanup_pytree_registration(RegionInput)

        x2 = torch.randn(8)
        ref2 = fn(x2)
        self.assertEqual(ref2, compiled(x2))

    def test_subgraph_reuse_different_constants_retrace(self):
        """Constant args with different values each require a fresh trace.

        Three calls with three distinct scalar constants → call_count == 3.
        """

        @nested_compile_region
        def gn(x, scale):
            return x * scale

        def fn(x):
            a = gn(x, 1)
            b = gn(x, 2)
            c = gn(x, 3)
            return a, b, c

        x = torch.randn(4)
        ref = fn(x)

        with self._count_speculate_calls() as count:
            res = torch.compile(fn, backend="aot_eager", fullgraph=True)(x)

        for r, e in zip(res, ref):
            self.assertEqual(r, e)
        # Three distinct constants → three separate traces
        self.assertEqual(count(), 3)

    def test_subgraph_reuse_tuple_destructure_with_intermediates(self):
        class Layer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(8, 8, bias=False)

            @nested_compile_region
            def forward(self, x, residual):
                h = self.linear(x)
                h = h + residual
                new_residual = h * 0.5
                return h, new_residual

        class Model(torch.nn.Module):
            def __init__(self, num_layers):
                super().__init__()
                self.embed = torch.nn.Linear(8, 8, bias=False)
                self.layers = torch.nn.ModuleList([Layer() for _ in range(num_layers)])

            def forward(self, x, residual):
                # embed gives x/residual requires_grad=True (same as layer outputs),
                # so all layers see identical tensor metadata → single trace suffices.
                x = self.embed(x)
                residual = self.embed(residual)
                for layer in self.layers:
                    # Must support extra outputs
                    hidden_states, residual = layer(x, residual)
                    x = hidden_states
                return x, residual

        model = Model(3)
        x = torch.randn(4, 8)
        residual = torch.randn(4, 8)
        ref = model(x, residual)

        torch._dynamo.reset()

        with self._count_speculate_calls() as count:
            res = torch.compile(model, backend="aot_eager", fullgraph=True)(
                x.clone(), residual.clone()
            )
        self.assertEqual(ref[0], res[0])
        self.assertEqual(ref[1], res[1])
        # All layers see identical tensor metadata (requires_grad=True throughout)
        # so layers[1] and layers[2] reuse layers[0]'s trace.
        self.assertEqual(count(), 1)

    def test_subgraph_reuse_different_dynamic_symnodes(self):
        @nested_compile_region
        def gn(x, n):
            return x * n

        def fn(x):
            a = gn(x, x.shape[0])
            b = gn(x, x.shape[1])
            return a, b

        x = torch.ones(4, 6)
        ref = fn(x)

        with self._count_speculate_calls() as count:
            res = torch.compile(fn, backend="aot_eager", dynamic=True)(x)

        self.assertEqual(ref[0], res[0])
        self.assertEqual(ref[1], res[1])
        # s0 (dim 0) and s1 (dim 1) are distinct symbols → two separate traces
        self.assertEqual(count(), 2)

    def test_subgraph_reuse_cache_multiple_entries(self):
        @nested_compile_region
        def gn(x):
            return x.sin()

        def fn(x4, x8, x4_again):
            a = gn(x4)
            b = gn(x8)
            c = gn(x4_again)
            return a, b, c

        x4 = torch.randn(4)
        x8 = torch.randn(8)
        x4_again = torch.randn(4)
        ref = fn(x4, x8, x4_again)

        with self._count_speculate_calls() as count:
            res = torch.compile(fn, backend="aot_eager", fullgraph=True)(
                x4, x8, x4_again
            )

        for r, e in zip(res, ref):
            self.assertEqual(r, e)
        self.assertEqual(count(), 2)

    def test_subgraph_reuse_kwargs(self):
        @nested_compile_region
        def gn(x, *, scale=1.0):
            return x * scale

        def fn(x):
            a = gn(x, scale=2.0)
            b = gn(x, scale=2.0)
            return a + b

        x = torch.randn(8)
        ref = fn(x)

        with self._count_speculate_calls() as count:
            res = torch.compile(fn, backend="aot_eager", fullgraph=True)(x)

        self.assertEqual(ref, res)
        self.assertEqual(count(), 1)

    @parametrize("mode", ["code", "function", "hash"])
    def test_subgraph_reuse_max_entries_raises(self, mode):
        """Exceeding max_reuse_entries raises RuntimeError."""

        def gn(x, c):
            return x * c

        gn.__defaults__ = (1,) if mode == "function" else None
        key = (lambda x, c: c) if mode == "hash" else None
        mark = nested_compile_region(max_reuse_entries=2, reuse_hash_fn=key)
        other = mark(FunctionType(gn.__code__, globals(), argdefs=gn.__defaults__))
        gn = mark(gn)

        def fn(x):
            other(x, 3)  # only function mode has a separate cache and reaches gn(x, 3)
            return gn(x, 1) + gn(x, 2) + gn(x, 3)

        x = torch.randn(4)
        suffix = r".*\(hash-key path\)" if key else ""
        error = rf"reuse entries .*test_invoke_subgraph\.py.*, line \d+{suffix}"
        count = self.enterContext(self._count_speculate_calls())
        with self.assertRaisesRegex(RuntimeError, error):
            torch.compile(fn, backend="aot_eager", fullgraph=True)(x)
        self.assertEqual(count(), 4 if mode == "function" else 3)

    def test_subgraph_reuse_enum_arg(self):
        """Enum members are UserDefinedObjectVariable but reuse like constants."""

        class Mode(enum.IntEnum):
            ADD = 1
            SUB = 2

        @nested_compile_region
        def gn(x, mode):
            if mode == Mode.ADD:
                return x.sin()
            return x.cos()

        def fn(x, mode):
            return gn(x, mode) + gn(x, mode)

        x = torch.randn(8)
        for mode in (Mode.ADD, Mode.SUB):
            torch._dynamo.reset()
            with self._count_speculate_calls() as count:
                res = torch.compile(fn, backend="aot_eager", fullgraph=True)(x, mode)
            self.assertEqual(res, fn(x, mode))
            self.assertEqual(count(), 1)

        # Distinct enum members must not share a traced subgraph.
        def fn2(x):
            return gn(x, Mode.ADD) + gn(x, Mode.SUB)

        torch._dynamo.reset()
        with self._count_speculate_calls() as count:
            res = torch.compile(fn2, backend="aot_eager", fullgraph=True)(x)
        self.assertEqual(res, fn2(x))
        self.assertEqual(count(), 2)

    def test_subgraph_reuse_enum_identity_without_equality(self):
        class Mode(enum.Enum):
            FIRST = 1
            SECOND = 2

            def __eq__(self, other):
                raise AssertionError("unexpected enum comparison")

            __hash__ = enum.Enum.__hash__

        @nested_compile_region
        def region(x, mode):
            return x + (5 if mode is Mode.FIRST else 8)

        def fn(x, a, b):
            return region(x, a), region(x, b), region(x, a)

        self._reuse_runner(fn)(torch.ones(1), Mode.FIRST, Mode.SECOND, traces=2)

    def test_subgraph_reuse_constant_equal_but_different_type(self):
        """Constants that compare equal but differ in type must not be reused.

        Mode.ADD == 1 and True == 1, yet an isinstance() check inside the
        region traces differently for each.
        """

        class Mode(enum.IntEnum):
            ADD = 1

        @nested_compile_region
        def gn(x, c):
            return x.sin() if isinstance(c, Mode) else x.cos()

        @nested_compile_region
        def hn(x, c):
            return x.sin() if isinstance(c, bool) else x.cos()

        x = torch.randn(8)
        fns = (
            lambda x: gn(x, Mode.ADD) + gn(x, 1),
            lambda x: hn(x, True) + hn(x, 1),
        )
        for fn in fns:
            torch._dynamo.reset()
            with self._count_speculate_calls() as count:
                res = torch.compile(fn, backend="aot_eager", fullgraph=True)(x)
            self.assertEqual(res, fn(x))
            self.assertEqual(count(), 2)

    def test_subgraph_reuse_user_defined_object_arg(self):
        """A sourceful user-defined object arg reuses via guards on its source."""

        class Batch:
            def __init__(self, delta):
                self.delta = delta

        @nested_compile_region
        def gn(x, batch):
            if hasattr(batch, "left"):
                bind = list.count.__get__
                return x + (bind(batch.left) == bind(batch.right))
            return x.sin() + batch.delta

        def fn(x, batch):
            return gn(x, batch) + gn(x, batch)

        x = torch.randn(8)
        batch = Batch(torch.randn(8))
        with self._count_speculate_calls() as count:
            res = torch.compile(fn, backend="aot_eager", fullgraph=True)(x, batch)
        self.assertEqual(res, fn(x, batch))
        self.assertEqual(count(), 1)

        # Two distinct objects with matching attribute metadata: the guards on
        # b1's source are re-evaluated against b2's, so this is reusable.
        def fn3(x, b1, b2):
            return gn(x, b1) + gn(x, b2)

        torch._dynamo.reset()
        batch2 = Batch(torch.randn(8))
        with self._count_speculate_calls() as count:
            res = torch.compile(fn3, backend="aot_eager", fullgraph=True)(
                x, batch, batch2
            )
        self.assertEqual(res, fn3(x, batch, batch2))
        self.assertEqual(count(), 1)

        # An attribute whose tensor metadata differs must not be reused.
        def fn2(x, b1, b2):
            return gn(x, b1) + gn(x, b2)

        torch._dynamo.reset()
        b2 = Batch(torch.randn(1))
        with self._count_speculate_calls() as count:
            res = torch.compile(fn2, backend="aot_eager", fullgraph=True)(x, batch, b2)
        self.assertEqual(res, fn2(x, batch, b2))
        self.assertEqual(count(), 2)

        batch.left, batch.right = [], []
        batch2.left = batch2.right = []
        with self._count_speculate_calls() as count:
            res = torch.compile(fn3, backend="eager", fullgraph=True)(x, batch, batch2)
        self.assertEqual(res, 2 * x + 1)
        self.assertEqual(count(), 2)

    def test_subgraph_reuse_sourceless_object_not_eligible(self):
        """An object created during tracing has no guards, so it is not reused."""

        class Batch:
            def __init__(self, delta):
                self.delta = delta

        @nested_compile_region
        def gn(x, batch):
            return x.sin() + batch.delta

        def fn(x):
            return gn(x, Batch(x.cos())) + gn(x, Batch(x.cos()))

        x = torch.randn(8)
        with self._count_speculate_calls() as count:
            res = torch.compile(fn, backend="aot_eager", fullgraph=True)(x)
        self.assertEqual(res, fn(x))
        self.assertEqual(count(), 2)

    def test_subgraph_reuse_rebound_global_read_via_side_effects(self):
        """A region reading a global that is rebound between calls must retrace."""
        global _reuse_test_global

        @dataclass
        class RegionInput:
            hidden: torch.Tensor

        @nested_compile_region
        def gn():
            return _reuse_test_global.hidden + 1

        def fn(hidden):
            global _reuse_test_global
            for _ in range(2):
                _reuse_test_global = RegionInput(hidden)
                hidden = gn()
            return hidden

        try:
            x = torch.tensor(0)
            ref = fn(x)
            backend = EagerAndRecordGraphs()
            with self._count_speculate_calls() as count:
                res = torch.compile(fn, backend=backend, fullgraph=True)(x)
            self.assertEqual(res, ref)
            # Both calls retrace: the global is rebound every iteration, so
            # GlobalSource lands in both traced_sources and mutated_sources and
            # no reuse entry is ever saved.
            self.assertEqual(count(), 2)
            # The captured tensor is lifted as a subgraph input, and the second
            # trace dedups onto the first graph via are_same_graph_modules, so
            # the retrace costs Dynamo time but yields one shared subgraph.
            # Getting to a single trace needs the capture re-read at the new
            # call site: it is not a user arg, so reuse would re-resolve its
            # recorded source, and on the second call the right value is an
            # intermediate that no source names.
            if not TEST_WITH_CROSSREF:
                self.assertExpectedInline(
                    normalize_gm(backend.graphs[0].print_readable(False)),
                    """\
class GraphModule(torch.nn.Module):
    def forward(self, L_hidden_: "i64[]"):
        l_hidden_ = L_hidden_

        subgraph_0 = self.subgraph_0
        invoke_subgraph = torch.ops.higher_order.invoke_subgraph(subgraph_0, 'subgraph_0', l_hidden_);  subgraph_0 = l_hidden_ = None
        hidden: "i64[]" = invoke_subgraph[0];  invoke_subgraph = None
        subgraph_1 = self.subgraph_0
        invoke_subgraph_1 = torch.ops.higher_order.invoke_subgraph(subgraph_1, 'subgraph_0', hidden);  subgraph_1 = None
        hidden_1: "i64[]" = invoke_subgraph_1[0];  invoke_subgraph_1 = None
        return (hidden_1, hidden)

    class subgraph_0(torch.nn.Module):
        def forward(self, l_hidden_: "i64[]"):
            add: "i64[]" = l_hidden_ + 1;  l_hidden_ = None
            return (add,)
""",
                )
        finally:
            _reuse_test_global = None

    def test_subgraph_reuse_rebound_global_read_via_builder(self):
        """A rebound global whose first read predates the rebinding.

        Unlike test_subgraph_reuse_rebound_global_read_via_side_effects, the
        region's first read goes through VariableBuilder rather than being
        served out of side effects.
        """
        global _reuse_test_global

        @nested_compile_region
        def gn(x):
            return x + _reuse_test_global

        def fn(x):
            global _reuse_test_global
            a = gn(x)
            _reuse_test_global = torch.tensor(100)
            return a + gn(x)

        try:
            x = torch.tensor(0)
            _reuse_test_global = torch.tensor(10)
            ref = fn(x)
            _reuse_test_global = torch.tensor(10)
            with self._count_speculate_calls() as count:
                res = torch.compile(fn, backend="eager", fullgraph=True)(x)
            self.assertEqual(res, ref)
            # The first call saves a reuse entry, but the second call's lookup
            # rejects it: GlobalSource is in traced_sources and the rebinding
            # put it in mutated_sources. The global does get lifted as a
            # subgraph input, so both call sites share one graph module and the
            # second correctly receives the new tensor -- only the Dynamo trace
            # is duplicated. Reaching 1 needs the read re-resolved against
            # side-effect state at the second call site; replaying the saved
            # source yields the pre-rebinding value, which miscompiles.
            self.assertEqual(count(), 2)
        finally:
            _reuse_test_global = None

    def test_subgraph_reuse_global_written_once_before_loop(self):
        """Conservative: a global written once, before any region runs, blocks reuse.

        has_mutated_vars asks whether a source was ever mutated, not whether it
        changed since the entry was saved, so every call retraces even though
        the global is stable by the time the first region runs. Results stay
        correct; only reuse is lost. Versioning mutations per source would let
        this collapse back to a single trace -- update the count here if that
        lands.
        """
        global _reuse_test_global

        class Ctx:
            def __init__(self, scale):
                self.scale = scale

        @nested_compile_region
        def gn(w, x):
            return x * w + _reuse_test_global.scale

        def fn(x, ws):
            global _reuse_test_global
            _reuse_test_global = Ctx(2.0)
            for w in ws:
                x = gn(w, x)
            return x

        try:
            ws = [torch.full((4,), float(i + 1)) for i in range(4)]
            x = torch.ones(4)
            ref = fn(x, ws)
            with self._count_speculate_calls() as count:
                res = torch.compile(fn, backend="aot_eager", fullgraph=True)(x, ws)
            self.assertEqual(res, ref)
            self.assertEqual(count(), 4)
        finally:
            _reuse_test_global = None

    def test_subgraph_reuse_sourceless_module_not_eligible(self):
        """Sourceless modules carry no guards, so differing attrs must retrace."""

        class Scale(torch.nn.Module):
            def __init__(self, c):
                super().__init__()
                self.c = c

            def forward(self, x):
                return x * self.c

        @nested_compile_region
        def gn(mod, x):
            return mod(x)

        def fn(x):
            return gn(Scale(3.0), x) + gn(Scale(5.0), x)

        x = torch.randn(8)
        with self._count_speculate_calls() as count:
            res = torch.compile(fn, backend="aot_eager", fullgraph=True)(x)
        self.assertEqual(res, fn(x))
        self.assertEqual(count(), 2)

    def test_subgraph_reuse_module_different_instances_retrace(self):
        """Different module instances with different weights require separate traces."""

        class Mod(torch.nn.Module):
            def __init__(self, c):
                super().__init__()
                self.c = c

            @nested_compile_region
            def forward(self, x):
                return x * self.c

        mod1 = Mod(5)
        mod2 = Mod(10)

        def fn(x):
            return mod1(x) + mod2(x)

        x = torch.randn(8)
        ref = fn(x)

        with self._count_speculate_calls() as count:
            res = torch.compile(fn, backend="aot_eager", fullgraph=True)(x)

        self.assertEqual(ref, res)
        # mod1.c=5 and mod2.c=10 differ → two separate traces
        self.assertEqual(count(), 2)

    def test_subgraph_reuse_monkeypatch_forward(self):
        """Monkeypatching forward with nested_compile_region should reuse cache.

        When a user wraps a module's forward with nested_compile_region via
        monkeypatching, each module instance gets a distinct bound method and
        thus a distinct function object passed to nested_compile_region. The
        cache key should be based on fn.__code__ rather than id(fn) so that
        reuse still works across instances whose forward shares the same code.
        """

        class Mod(torch.nn.Module):
            def __init__(self, c):
                super().__init__()
                self.c = c

            def forward(self, x):
                return x * self.c

        def apply_nested_compile_region(mod):
            # Grab the unbound function and create a fresh copy so that each
            # module instance gets a function with a *different* id() but the
            # *same* __code__ object, mimicking a monkeypatch/code-gen scenario.
            import types

            orig = type(mod).forward
            fresh_fn = types.FunctionType(
                orig.__code__,
                orig.__globals__,
                orig.__name__,
                orig.__defaults__,
                orig.__closure__,
            )
            mod.forward = nested_compile_region(fresh_fn).__get__(mod, type(mod))
            return mod

        mod1 = apply_nested_compile_region(Mod(5))
        mod2 = apply_nested_compile_region(Mod(5))

        # The inner functions passed to invoke_subgraph_placeholder are
        # different objects but share the same __code__.
        fn1 = mod1.forward.__func__.__marked_compile_region_fn__
        fn2 = mod2.forward.__func__.__marked_compile_region_fn__
        self.assertIsNot(fn1, fn2)
        self.assertIs(fn1.__code__, fn2.__code__)

        def fn(x):
            return mod1(x) + mod2(x)

        x = torch.randn(8)
        ref = fn(x)

        with self._count_speculate_calls() as count:
            res = torch.compile(fn, backend="aot_eager", fullgraph=True)(x)

        self.assertEqual(ref, res)
        # Both modules have the same code and same c=5, so the second call
        # should reuse the first trace despite having different function ids.
        self.assertEqual(count(), 1)
        mod2.c = 7
        res = torch.compile(fn, backend="aot_eager", fullgraph=True)(x)
        self.assertEqual(res, fn(x))

    def test_subgraph_reuse_module_apply(self):
        """Using module.apply to wrap transformer layers with nested_compile_region."""

        class Layer(torch.nn.Module):
            def __init__(self, c):
                super().__init__()
                self.c = c

            def forward(self, x):
                return x * self.c

        model = torch.nn.Sequential(Layer(5), Layer(5), Layer(5))
        ref_model = torch.nn.Sequential(Layer(5), Layer(5), Layer(5))

        def wrap_layer(mod):
            if isinstance(mod, Layer):
                fwd = type(mod).forward
                if not hasattr(fwd, "__marked_compile_region_fn__"):
                    type(mod).forward = nested_compile_region(fwd)

        model.apply(wrap_layer)

        x = torch.randn(8)
        ref = ref_model(x)

        with self._count_speculate_calls() as count:
            res = torch.compile(model, backend="aot_eager", fullgraph=True)(x)

        self.assertEqual(ref, res)
        # All three layers share the same class and c=5, only one trace needed.
        self.assertEqual(count(), 1)

    def test_subgraph_reuse_class_level_wrap(self):
        """Wrapping cls.forward with nested_compile_region for named_modules pattern."""

        class Layer(torch.nn.Module):
            def __init__(self, c):
                super().__init__()
                self.c = c

            def forward(self, x):
                return x * self.c

        # Wrap at the class level — the pattern a user would use after
        # iterating named_modules to wrap all layers of a given type.
        Layer.forward = nested_compile_region(Layer.forward)

        mod1 = Layer(5)
        mod2 = Layer(5)

        def fn(x):
            return mod1(x) + mod2(x)

        x = torch.randn(8)
        ref = fn(x)

        with self._count_speculate_calls() as count:
            res = torch.compile(fn, backend="aot_eager", fullgraph=True)(x)

        self.assertEqual(ref, res)
        self.assertEqual(count(), 1)

    def test_subgraph_reuse_module_instance_as_callable(self):
        """Passing nn.Module instances directly to nested_compile_region."""

        class Layer(torch.nn.Module):
            def __init__(self, c):
                super().__init__()
                self.c = c

            def forward(self, x):
                return x * self.c

        mod1 = Layer(5)
        mod2 = Layer(5)

        wrapped1 = nested_compile_region(mod1)
        wrapped2 = nested_compile_region(mod2)

        def fn(x):
            return wrapped1(x) + wrapped2(x)

        x = torch.randn(8)
        ref = fn(x)

        with self._count_speculate_calls() as count:
            res = torch.compile(fn, backend="aot_eager", fullgraph=True)(x)

        self.assertEqual(ref, res)
        # Both modules have the same forward code and same c=5, so the
        # second call should reuse the first trace.
        self.assertEqual(count(), 1)
        mod2.c = 7
        res = torch.compile(fn, backend="aot_eager", fullgraph=True)(x)
        self.assertEqual(res, fn(x))


@skipIfTorchDynamo("Not a torch._dynamo test")
@parameterized_class(
    [
        {"strict": False},
        {"strict": True},
    ],
    class_name_func=lambda cls,
    _,
    params: f"{cls.__name__}{'Strict' if params['strict'] else 'Nonstrict'}",
)
class TestInvokeSubgraphExport(TestCase):
    hw_classification = HardwareClassification.GENERIC

    @torch._dynamo.config.patch(inline_single_use_invoke_subgraph=False)
    def test_simple_func(self):
        @nested_compile_region
        def gn(x, y):
            return torch.mul(x, y)

        class M(torch.nn.Module):
            def forward(self, x, y):
                x = gn(x, y)
                x = gn(x, y)
                return x

        x = torch.randn(8, requires_grad=True)
        y = torch.randn(8, requires_grad=True)

        ep = torch.export.export(M(), (x, y), strict=self.strict)
        self.assertTrue(torch.allclose(ep.module()(x, y), M()(x, y)))
        self.assertEqual(len(list(ep.graph_module.named_modules())), 2)

        self.assertExpectedInline(
            empty_line_normalizer(
                normalize_gm(ep.graph_module.print_readable(print_output=False))
            ),
            """\
class GraphModule(torch.nn.Module):
    def forward(self, x: "f32[8]", y: "f32[8]"):
        repeated_subgraph0 = self.repeated_subgraph0
        invoke_subgraph = torch.ops.higher_order.invoke_subgraph(repeated_subgraph0, 'subgraph_0', x, y);  repeated_subgraph0 = x = None
        getitem: "f32[8]" = invoke_subgraph[0];  invoke_subgraph = None
        repeated_subgraph0_1 = self.repeated_subgraph0
        invoke_subgraph_1 = torch.ops.higher_order.invoke_subgraph(repeated_subgraph0_1, 'subgraph_0', getitem, y);  repeated_subgraph0_1 = getitem = y = None
        getitem_1: "f32[8]" = invoke_subgraph_1[0];  invoke_subgraph_1 = None
        return (getitem_1,)
    class repeated_subgraph0(torch.nn.Module):
        def forward(self, arg0_1: "f32[8]", arg1_1: "f32[8]"):
            mul: "f32[8]" = torch.ops.aten.mul.Tensor(arg0_1, arg1_1);  arg0_1 = arg1_1 = None
            return (mul,)
""",
        )

    @torch._dynamo.config.patch(inline_single_use_invoke_subgraph=False)
    def test_unbacked(self):
        @nested_compile_region
        def gn(x, y):
            b = x.item()
            torch._check(b < y.shape[0])
            return y[:b].clone()

        class M(torch.nn.Module):
            def forward(self, x, y):
                res = []
                for _ in range(10):
                    res.append(gn(x, y))
                return torch.cat(res)

        x = torch.tensor(4)
        y = torch.randn(8)

        ep = torch.export.export(M(), (x, y), strict=self.strict)
        ep = ep.run_decompositions()

        self.assertTrue(torch.allclose(ep.module()(x, y), M()(x, y)))
        self.assertEqual(len(list(ep.graph_module.named_modules())), 2)

    @torch._dynamo.config.patch(inline_single_use_invoke_subgraph=False)
    def test_pending_unbacked(self):
        class M(torch.nn.Module):
            @nested_compile_region
            def gn(self, x):
                u = x[0].item()
                return x * u

            def forward(self, x):
                for _ in range(4):
                    x = self.gn(x)
                return x

        ep = torch.export.export(
            M(),
            (torch.randn(8),),
            strict=self.strict,
            dynamic_shapes={"x": {0: torch.export.Dim.DYNAMIC}},
        )
        ep = ep.run_decompositions()

        self.assertEqual(len(list(ep.graph_module.named_modules())), 2)

        ep = torch.export.export(
            M(),
            (torch.randn(8, requires_grad=True),),
            strict=self.strict,
            dynamic_shapes={"x": {0: torch.export.Dim.DYNAMIC}},
        )
        ep = ep.run_decompositions()

        self.assertEqual(len(list(ep.graph_module.named_modules())), 2)

    @torch._dynamo.config.patch(inline_single_use_invoke_subgraph=False)
    def test_simple_method(self):
        class M(torch.nn.Module):
            @nested_compile_region
            def gn(self, x, y):
                return torch.mul(x, y)

            def forward(self, x, y):
                x = self.gn(x, y)
                x = self.gn(x, y)
                return x

        x = torch.randn(8, requires_grad=True)
        y = torch.randn(8, requires_grad=True)

        ep = torch.export.export(M(), (x, y), strict=self.strict)
        self.assertTrue(torch.allclose(ep.module()(x, y), M()(x, y)))
        self.assertEqual(len(list(ep.graph_module.named_modules())), 2)

    @torch._dynamo.config.patch(inline_single_use_invoke_subgraph=False)
    def test_multiple_module(self):
        b = torch.randn(8)

        class N(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("buf", b)

            @nested_compile_region
            def forward(self, x, y):
                return x * y + self.buf

        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.mod_list = torch.nn.ModuleList(N() for _ in range(10))

            def forward(self, x, y):
                for m in self.mod_list:
                    x = m(x, y)
                return x

        x = torch.randn(8, requires_grad=True)
        y = torch.randn(8, requires_grad=True)

        ep = torch.export.export(M(), (x, y), strict=self.strict)
        self.assertTrue(torch.allclose(ep.module()(x, y), M()(x, y)))
        self.assertEqual(len(list(ep.graph_module.named_modules())), 2)

    @torch._dynamo.config.patch(inline_single_use_invoke_subgraph=False)
    def test_nested_lifted_tensor_constants(self):
        # When the region captured by nested_compile_region closes over an
        # inline tensor constant and is replayed multiple times, export
        # promotes the subgraph to ``repeated_subgraph0``. After decomposing
        # the ExportedProgram, the inner tensor constant surfaces in the
        # top-level graph signature as a persistent buffer named like
        # ``repeated_subgraph0._tensor_constant0``, even though the tensor
        # actually lives inside the subgraph submodule rather than in the
        # top-level ``state_dict`` or ``constants``. Verify that export,
        # decomposition, verification, ``named_buffers``, and direct
        # invocation (``ep(x)`` via ``_graph_module_flat_inputs``) all handle
        # that shape.
        @nested_compile_region
        def block(x):
            w = torch.tensor([1.0, 2.0, 3.0, 4.0])
            return x * w + 1.0

        class M(torch.nn.Module):
            def forward(self, x):
                x = block(x)
                x = block(x)
                return x

        x = torch.randn(4)

        ep = torch.export.export(M(), (x,), strict=self.strict)

        # _graph_module_flat_inputs resolves all buffer inputs including
        # subgraph-owned lifted constants; call it directly to verify no
        # KeyError is raised and the flat inputs are well-formed.
        flat_inputs = ep._graph_module_flat_inputs((x,), {})
        self.assertIsInstance(flat_inputs, tuple)
        # x must be the last element; preceding entries are the constants/buffers
        self.assertIs(flat_inputs[-1], x)

        ep = ep.run_decompositions({})

        # After decomposition the lifted constant moves from the CONSTANT_TENSOR
        # path to a persistent buffer in the graph signature backed by the
        # subgraph submodule's state. Call _graph_module_flat_inputs again
        # to exercise the new gm_state_dict fallback branch in that method.
        flat_inputs_post = ep._graph_module_flat_inputs((x,), {})
        self.assertIsInstance(flat_inputs_post, tuple)
        self.assertIs(flat_inputs_post[-1], x)

        # The inner tensor constant should be exposed as a subgraph-scoped
        # buffer in the top-level graph signature.
        buffer_names = list(ep.graph_signature.buffers)
        self.assertTrue(
            any(
                name.startswith("repeated_subgraph") and "._tensor_constant" in name
                for name in buffer_names
            ),
            lambda msg: f"{msg}\nExpected repeated_subgraph*._tensor_constant* buffer; got {buffer_names}",
        )
        # Use the first buffer that actually matches the expected naming pattern
        # so the subsequent assertions are meaningful rather than checking an
        # arbitrary first element.
        nested_buf = next(
            name
            for name in buffer_names
            if name.startswith("repeated_subgraph") and "._tensor_constant" in name
        )
        self.assertNotIn(nested_buf, ep.state_dict)
        self.assertNotIn(nested_buf, ep.constants)

        # named_buffers must resolve the constant through the subgraph's
        # submodule state rather than raising KeyError. After decomposition
        # the buffer is a FakeTensor, so just check the metadata.
        resolved = dict(ep.named_buffers())
        self.assertIn(nested_buf, resolved)
        self.assertEqual(resolved[nested_buf].shape, torch.Size([4]))
        self.assertEqual(resolved[nested_buf].dtype, torch.float32)

        # Verification must pass despite the buffer not being in state_dict.
        from torch._export.verifier import _verify_exported_program_signature

        _verify_exported_program_signature(ep)

    def test_autocast_inside_region(self):
        # Export traces the region body with Dynamo, so its autocast block is
        # replayed, whether the body is inlined or stays an invoke_subgraph.
        @nested_compile_region
        def gn(x):
            with torch.autocast("cpu", enabled=False):
                return x.mm(x)

        class M(torch.nn.Module):
            def forward(self, x, w):
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    y = gn(x)
                    return y, y.mm(w)

        x, w = torch.randn(4, 4), torch.randn(4, 4)
        expected = M()(x, w)
        for inline in (True, False):
            with (
                self.subTest(inline=inline),
                torch._dynamo.config.patch(inline_single_use_invoke_subgraph=inline),
            ):
                ep = torch.export.export(M(), (x, w), strict=self.strict)
                has_region = any(
                    gm.graph.find_nodes(
                        op="call_function",
                        target=torch.ops.higher_order.invoke_subgraph,
                    )
                    for gm in ep.graph_module.modules()
                )
                self.assertEqual(has_region, not inline)
                self.assertEqual(
                    [o.meta["val"].dtype for o in ep.graph.output_node().args[0]],
                    [o.dtype for o in expected],
                )
                self.assertEqual(ep.module()(x, w), expected)

    def test_autocast_around_one_call(self):
        # The call outside the block must not reuse the bfloat16 subgraph of
        # the call inside it, or scaled_dot_product_attention gets mixed dtypes.
        @nested_compile_region
        def gn(x):
            return x.mm(x)

        class M(torch.nn.Module):
            def forward(self, x):
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    a = gn(x)
                return a, torch.nn.functional.scaled_dot_product_attention(gn(x), x, x)

        x = torch.randn(4, 4)
        expected = M()(x)
        ep = torch.export.export(M(), (x,), strict=self.strict)
        self.assertEqual(
            [o.meta["val"].dtype for o in ep.graph.output_node().args[0]],
            [o.dtype for o in expected],
        )
        self.assertEqual(ep.module()(x), expected)

    def test_invoke_subgraph_placeholder_forwards_kwargs(self):
        # Under non-strict export (``torch.compiler.is_compiling()`` True but
        # not Dynamo) the placeholder goes through a small wrapper that must
        # forward both *args and **kwargs. Regression test for a path that
        # silently dropped kwargs.
        @nested_compile_region
        def gn(x, y, *, scale=1.0):
            return x * y * scale

        class M(torch.nn.Module):
            def forward(self, x, y):
                return gn(x, y, scale=2.0)

        x = torch.randn(4)
        y = torch.randn(4)

        ep = torch.export.export(M(), (x, y), strict=self.strict)
        self.assertEqual(ep.module()(x, y), M()(x, y))

    @torch._dynamo.config.patch(inline_single_use_invoke_subgraph=False)
    def test_autocast_state_in_identifier(self):
        # Calls under different autocast states must not share a traced
        # subgraph in run_decompositions(), nor an identifier in strict export.
        @nested_compile_region
        def gn(x):
            return x.mm(x)

        class M(torch.nn.Module):
            def forward(self, x):
                a = gn(x)
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    b = gn(x)
                return a, b, gn(x)

        x = torch.randn(4, 4)
        expected = M()(x)
        ep = torch.export.export(M(), (x,), strict=self.strict)
        if self.strict:
            # Non-strict export traces each call on its own, so the calls can
            # share an identifier there. Export can move the autocast block
            # into a submodule.
            identifiers = {
                node.args[1]
                for gm in ep.graph_module.modules()
                for node in gm.graph.find_nodes(
                    op="call_function", target=torch.ops.higher_order.invoke_subgraph
                )
            }
            self.assertEqual(len(identifiers), 2)
        decomposed = ep.run_decompositions()
        self.assertEqual(
            [o.meta["val"].dtype for o in decomposed.graph.output_node().args[0]],
            [o.dtype for o in expected],
        )
        self.assertEqual(decomposed.module()(x), expected)

    def test_autocast_in_one_cond_branch(self):
        # Each branch must trace the region under its own autocast state.
        @nested_compile_region
        def gn(x):
            return x.mm(x)

        def inside(x):
            with torch.autocast("cpu", dtype=torch.bfloat16):
                return gn(x)

        def outside(x):
            return gn(x).to(torch.bfloat16)

        class M(torch.nn.Module):
            def __init__(self, true_fn, false_fn):
                super().__init__()
                self.true_fn = true_fn
                self.false_fn = false_fn

            def forward(self, x):
                return torch.cond(x.sum() > 0, self.true_fn, self.false_fn, (x,))

        # With inline=False, the branches keep the region, so the autocast in
        # a branch must also apply while tracing it.
        for inline in (True, False):
            for m in (M(inside, outside), M(outside, inside)):
                with (
                    self.subTest(m.true_fn.__name__, inline=inline),
                    torch._dynamo.config.patch(
                        inline_single_use_invoke_subgraph=inline
                    ),
                ):
                    ep = torch.export.export(
                        m, (torch.randn(4, 4),), strict=self.strict
                    )
                    # 1 + 2**-9 rounds to 1 in bfloat16, so a bfloat16 matmul
                    # gives 4 and a float32 one cast to bfloat16 gives 4.03125.
                    x = torch.full((4, 4), 1 + 2**-9)
                    for inp, fn in ((x, m.true_fn), (-x, m.false_fn)):
                        self.assertEqual(ep.module()(inp), fn(inp), atol=0, rtol=0)


class NegativeTesting(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_graph_break(self):
        @nested_compile_region
        def gn(x):
            torch._dynamo.graph_break()
            return torch.cos(x)

        def fn(x):
            return gn(x)

        x = torch.randn(8, 8, requires_grad=True)

        with self.assertRaisesRegex(
            RuntimeError,
            r"Higher Order Operator: torch\.ops\.higher_order\.invoke_subgraph",
        ):
            torch.compile(fn, backend="eager")(x)


@skipIfTorchDynamo("Not a torch._dynamo test")
class TestInlineInvokeSubgraph(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def _assert_no_invoke_subgraph(self, fn, args):
        """Compile fn and verify the backend receives no invoke_subgraph HOPs."""
        backend = EagerAndRecordGraphs()
        res = torch.compile(fn, backend=backend, fullgraph=True)(*args)
        self.assertTrue(len(backend.graphs) > 0)
        for gm in backend.graphs:
            for node in gm.graph.nodes:
                self.assertFalse(
                    node.op == "call_function"
                    and node.target is torch.ops.higher_order.invoke_subgraph,
                )
        return res

    @torch._dynamo.config.patch(inline_invoke_subgraph=True)
    def test_simple(self):
        @nested_compile_region
        def gn(x, y):
            return torch.mul(x, y)

        def fn(x, y):
            return gn(x, y) + gn(x, y)

        x = torch.randn(8)
        y = torch.randn(8)
        ref = fn(x, y)
        res = self._assert_no_invoke_subgraph(fn, (x, y))
        self.assertEqual(ref, res)

    @torch._dynamo.config.patch(inline_invoke_subgraph=True)
    def test_module(self):
        class Mod(torch.nn.Module):
            @nested_compile_region
            def forward(self, x):
                return x.sin() + x.cos()

        mod = Mod()

        def fn(x):
            return mod(x) + mod(x)

        x = torch.randn(8)
        ref = fn(x)
        res = self._assert_no_invoke_subgraph(fn, (x,))
        self.assertEqual(ref, res)

    @torch._dynamo.config.patch(inline_invoke_subgraph=True)
    def test_backward(self):
        @nested_compile_region
        def gn(x, y):
            return torch.mul(x, y).sin()

        def fn(x, y):
            return gn(x, y)

        x = torch.randn(8, requires_grad=True)
        y = torch.randn(8, requires_grad=True)
        ref = fn(x, y)

        x2 = x.detach().clone().requires_grad_(True)
        y2 = y.detach().clone().requires_grad_(True)
        res = torch.compile(fn, backend="inductor", fullgraph=True)(x2, y2)

        ref.sum().backward()
        res.sum().backward()

        self.assertEqual(ref, res)
        self.assertEqual(x.grad, x2.grad)
        self.assertEqual(y.grad, y2.grad)


@skipIfTorchDynamo("Not a torch._dynamo test")
class TestInlineSingleUseInvokeSubgraph(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def _assert_no_invoke_subgraph(self, fn, args):
        backend = EagerAndRecordGraphs()
        res = torch.compile(fn, backend=backend, fullgraph=True)(*args)
        self.assertTrue(len(backend.graphs) > 0)
        for gm in backend.graphs:
            for node in gm.graph.nodes:
                self.assertFalse(
                    node.op == "call_function"
                    and node.target is torch.ops.higher_order.invoke_subgraph,
                )
        return res

    def _count_invoke_subgraph(self, fn, args):
        backend = EagerAndRecordGraphs()
        res = torch.compile(fn, backend=backend, fullgraph=True)(*args)
        count = 0
        for gm in backend.graphs:
            for node in gm.graph.nodes:
                if (
                    node.op == "call_function"
                    and node.target is torch.ops.higher_order.invoke_subgraph
                ):
                    count += 1
        return res, count

    def test_single_use_inlined(self):
        @nested_compile_region
        def gn(x, y):
            return torch.mul(x, y)

        def fn(x, y):
            return gn(x, y)

        x = torch.randn(8)
        y = torch.randn(8)
        ref = fn(x, y)
        res = self._assert_no_invoke_subgraph(fn, (x, y))
        self.assertEqual(ref, res)

    def test_multi_use_preserved(self):
        @nested_compile_region
        def gn(x, y):
            return torch.mul(x, y)

        def fn(x, y):
            return gn(x, y) + gn(x, y)

        x = torch.randn(8)
        y = torch.randn(8)
        ref = fn(x, y)
        res, count = self._count_invoke_subgraph(fn, (x, y))
        self.assertEqual(ref, res)
        self.assertEqual(count, 2)

    def test_mixed_single_and_multi_use(self):
        @nested_compile_region
        def shared(x):
            return x.sin()

        @nested_compile_region
        def unique(x):
            return x.cos()

        def fn(x):
            a = shared(x) + shared(x)
            b = unique(a)
            return b

        x = torch.randn(8)
        ref = fn(x)
        backend = EagerAndRecordGraphs()
        res = torch.compile(fn, backend=backend, fullgraph=True)(x)
        self.assertEqual(ref, res)
        # shared is called twice -> kept as invoke_subgraph
        # unique is called once -> inlined
        invoke_count = 0
        for gm in backend.graphs:
            for node in gm.graph.nodes:
                if (
                    node.op == "call_function"
                    and node.target is torch.ops.higher_order.invoke_subgraph
                ):
                    invoke_count += 1
        self.assertEqual(invoke_count, 2)

    def test_ac_shared_subgraph_not_inlined(self):
        @nested_compile_region
        def gn(x):
            return torch.sin(x)

        def fn(x):
            a = torch.utils.checkpoint.checkpoint(gn, x, use_reentrant=False)
            b = torch.utils.checkpoint.checkpoint(gn, x, use_reentrant=False)
            return a + b

        x1 = torch.randn(8, requires_grad=True)
        x2 = x1.clone().detach().requires_grad_(True)
        ref = fn(x1)
        ref.sum().backward()

        # Two checkpoint bodies share the same gn subgraph module.
        # Global counting should see 2 uses and preserve invoke_subgraph.
        backend = EagerAndRecordGraphs()
        res = torch.compile(fn, backend=backend, fullgraph=True)(x2)
        self.assertEqual(ref, res)

        invoke_count = sum(
            1
            for mod in backend.graphs[0].modules()
            if isinstance(mod, torch.fx.GraphModule)
            for node in mod.graph.nodes
            if node.op == "call_function"
            and node.target is torch.ops.higher_order.invoke_subgraph
        )
        self.assertEqual(invoke_count, 2)

    def test_inline_single_use_with_autograd_function(self):
        class MyOp(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                ctx.save_for_backward(x)
                return x.sin()

            @staticmethod
            def backward(ctx, grad_out):
                (x,) = ctx.saved_tensors
                return grad_out * x.cos()

        @nested_compile_region
        def gn(x):
            return MyOp.apply(x)

        def fn(x):
            return gn(x)

        x = torch.randn(4, 4, requires_grad=True)
        ref = fn(x)

        x_clone = x.clone().detach().requires_grad_(True)
        opt_fn = torch.compile(fn, backend="aot_eager", fullgraph=True)
        res = opt_fn(x_clone)

        self.assertEqual(ref, res)

        ref.sum().backward()
        res.sum().backward()
        self.assertEqual(x.grad, x_clone.grad)


@skipIfTorchDynamo("Not a torch._dynamo test")
class TestInvokeSubgraphReuseHashFn(TestCase):
    hw_classification = HardwareClassification.GENERIC

    @contextlib.contextmanager
    def _count_speculate_calls(self):
        count = 0
        orig = torch._dynamo.variables.higher_order_ops.speculate_subgraph_with_auto_output_flattening

        def _counting(*args, **kwargs):
            nonlocal count
            count += 1
            return orig(*args, **kwargs)

        with mock.patch.object(
            torch._dynamo.variables.higher_order_ops,
            "speculate_subgraph_with_auto_output_flattening",
            _counting,
        ):
            yield lambda: count

    def test_reuse_hash_fn_module_distinct_hashes(self):
        """nn.Module arg with hash fn returning different values per layer."""

        def hash_fn(mod, x):
            return mod.layer_id

        @nested_compile_region(reuse_hash_fn=hash_fn)
        def layer_fn(mod, x):
            return x.sin() + mod.weight

        class Layer(torch.nn.Module):
            def __init__(self, layer_id):
                super().__init__()
                self.layer_id = layer_id
                self.weight = torch.nn.Parameter(torch.randn(8))

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = torch.nn.ModuleList([Layer(i) for i in range(4)])

            def forward(self, x):
                for layer in self.layers:
                    x = layer_fn(layer, x)
                return x

        mod = Model()
        x = torch.randn(8)
        ref = mod(x)

        with self._count_speculate_calls() as count:
            res = torch.compile(mod, backend="aot_eager", fullgraph=True)(x)

        # Each layer has a distinct layer_id → 4 separate traces
        self.assertEqual(count(), 4)
        self.assertEqual(ref, res)

    def test_reuse_hash_fn_module_same_hash(self):
        """nn.Module arg with hash fn returning same value → single trace."""

        def hash_fn(mod, x):
            return 0

        @nested_compile_region(reuse_hash_fn=hash_fn)
        def layer_fn(mod, x):
            return x.sin() + mod.weight

        class Layer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.randn(8))

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = torch.nn.ModuleList([Layer() for _ in range(4)])

            def forward(self, x):
                for layer in self.layers:
                    x = layer_fn(layer, x)
                return x

        mod = Model()
        x = torch.randn(8)
        ref = mod(x)

        with self._count_speculate_calls() as count:
            res = torch.compile(mod, backend="aot_eager", fullgraph=True)(x)

        # All layers hash to 0 → single trace + 3 stamp-outs
        self.assertEqual(count(), 1)
        self.assertEqual(ref, res)

    def test_reuse_hash_fn_tensor_shape(self):
        """Hash fn that uses tensor shape to differentiate inputs."""

        lookup = False

        def hash_fn(x):
            return _shape_bucket(x.shape[0]) if lookup else x.shape[0]

        @nested_compile_region(reuse_hash_fn=hash_fn)
        def gn(x):
            return x.sin()

        def fn(x4, x8a, x8b):
            # x8a and x8b have the same shape → same hash → reuse
            a = gn(x4)
            b = gn(x8a)
            c = gn(x8b)
            return a.sum() + b.sum() + c.sum()

        x4 = torch.randn(4)
        x8a = torch.randn(8)
        x8b = torch.randn(8)
        ref = fn(x4, x8a, x8b)

        with self._count_speculate_calls() as count:
            res = torch.compile(fn, backend="aot_eager", fullgraph=True)(x4, x8a, x8b)

        lookup = True
        session = precompile_capture(fn, backend="eager")
        with session as call, self._count_speculate_calls() as captured:
            self.assertEqual(call(x4, x8a, x8b), ref)
        self.assertEqual((captured(), session.summary().complete), (2, True))

        # shape[0]=4 and shape[0]=8 → 2 traces, third call reuses shape=8
        self.assertEqual(count(), 2)
        self.assertEqual(ref, res)

    def test_reuse_hash_fn_graph_break_raises(self):
        """reuse_hash_fn with a graph break raises a clear error."""

        def bad_hash_fn(mod, x):
            torch._dynamo.graph_break()
            return 0

        @nested_compile_region(reuse_hash_fn=bad_hash_fn)
        def layer_fn(mod, x):
            return x.sin() + mod.weight

        class Layer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.randn(8))

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = torch.nn.ModuleList([Layer(), Layer()])

            def forward(self, x):
                for layer in self.layers:
                    x = layer_fn(layer, x)
                return x

        mod = Model()
        x = torch.randn(8)
        with self.assertRaisesRegex(
            RuntimeError, "reuse_hash_fn must be fully traceable"
        ):
            torch.compile(mod, backend="aot_eager", fullgraph=True)(x)

    def test_reuse_hash_fn_if_cond_no_guard(self):
        """if-condition in hash fn should not install guards on the module."""

        def hash_fn(mod, x):
            if mod.use_gelu:
                return 1
            return 0

        @nested_compile_region(reuse_hash_fn=hash_fn)
        def layer_fn(mod, x):
            return x.sin() + mod.weight

        class Layer(torch.nn.Module):
            def __init__(self, use_gelu):
                super().__init__()
                self.use_gelu = use_gelu
                self.weight = torch.nn.Parameter(torch.randn(8))

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = torch.nn.ModuleList([Layer(True), Layer(False)])

            def forward(self, x):
                for layer in self.layers:
                    x = layer_fn(layer, x)
                return x

        mod = Model()
        x = torch.randn(8)
        ref = mod(x)

        cnt = torch._dynamo.testing.CompileCounter()
        compiled = torch.compile(mod, backend=cnt)
        res = compiled(x)
        self.assertEqual(ref, res)

        # Flip use_gelu on both layers — if hash fn guards leaked, this
        # would cause a recompilation. With proper guard stripping it
        # should not recompile (the outer frame guard count stays the same).
        frame_count_before = cnt.frame_count
        mod.layers[0].use_gelu = False
        mod.layers[1].use_gelu = True
        ref2 = mod(x)
        res2 = compiled(x)
        self.assertEqual(ref2, res2)
        self.assertEqual(cnt.frame_count, frame_count_before)

    def test_reuse_hash_fn_side_effect_allowed(self):
        """Side effects (attribute mutation) should not block reuse with reuse_hash_fn."""

        def hash_fn(mod, x):
            return 0

        @nested_compile_region(reuse_hash_fn=hash_fn)
        def layer_fn(mod, x):
            mod.call_count += 1
            return x.sin() + mod.weight

        class Layer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.call_count = 0
                self.weight = torch.nn.Parameter(torch.randn(8))

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = torch.nn.ModuleList([Layer() for _ in range(3)])

            def forward(self, x):
                for layer in self.layers:
                    x = layer_fn(layer, x)
                return x

        mod = Model()
        x = torch.randn(8)

        # Without reuse_hash_fn, the side effect (mod.call_count += 1)
        # would prevent reuse. With reuse_hash_fn, it should still reuse.
        with self._count_speculate_calls() as count:
            torch.compile(mod, backend="aot_eager", fullgraph=True)(x)

        self.assertEqual(count(), 1)

    def test_reuse_hash_fn_unsupported_output_raises(self):
        """Nested output (tuple of tuple of tensors) should raise with reuse_hash_fn."""

        def hash_fn(x):
            return 0

        @nested_compile_region(reuse_hash_fn=hash_fn)
        def gn(x):
            return ((x.sin(), x.cos()),)

        def fn(x):
            return gn(x)

        x = torch.randn(8)
        with self.assertRaisesRegex(
            RuntimeError, "reuse_hash_fn was provided but the subgraph is not eligible"
        ):
            torch.compile(fn, backend="aot_eager", fullgraph=True)(x)


@skipIfTorchDynamo("Not a torch._dynamo test")
@unittest.skipIf(TEST_WITH_CROSSREF, "crossref does not support trace_autograd_ops")
class TestInvokeSubgraphTrainStepCapture(TestCase):
    hw_classification = HardwareClassification.GENERIC

    @torch._dynamo.config.patch(
        trace_autograd_ops=True,
        inline_single_use_invoke_subgraph=False,
    )
    def test_mark_non_differentiable_propagation(self):
        """invoke_subgraph wrapping an autograd.Function that calls
        mark_non_differentiable should propagate the non-differentiable
        status to the outer InvokeSubgraphAutogradOp.  Without this,
        the outer autograd engine sets requires_grad=True on all outputs,
        causing AOT autograd to take the joint tracing path and hit
        'backward through graph a second time'.
        """

        class MyOp(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                out = x.sin()
                aux = x.max()
                ctx.mark_non_differentiable(aux)
                ctx.save_for_backward(x)
                return out, aux

            @staticmethod
            def backward(ctx, grad_out, grad_aux):
                (x,) = ctx.saved_tensors
                return grad_out * x.cos()

        @nested_compile_region()
        def nested_fn(x):
            return MyOp.apply(x)

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(4, 4, bias=False)
                self.head = torch.nn.Linear(4, 1, bias=False)

            def forward(self, x):
                y = self.linear(x)
                z, aux = nested_fn(y)
                z_det = z.detach().requires_grad_()
                loss = self.head(z_det).sum()
                loss.backward()
                z.backward(z_det.grad)
                return loss.detach(), aux

        model = Model()
        x = torch.randn(4, 4)
        compiled = torch.compile(model, backend="aot_eager", fullgraph=True)
        loss, aux = compiled(x)
        self.assertFalse(aux.requires_grad)

    @torch._dynamo.config.patch(
        trace_autograd_ops=True,
        enable_invoke_subgraph_regional_compile=True,
        inline_single_use_invoke_subgraph=False,
    )
    def test_nested_region_config_propagated_to_backward(self):
        """When joint tracing creates backward invoke_subgraph nodes,
        the nested_region_config should be propagated so the regional
        compiler can compile them.
        """
        from torch._dynamo.backends.common import aot_autograd
        from torch._higher_order_ops.invoke_subgraph import (
            get_invoke_subgraph_compile_options,
            invoke_subgraph,
        )

        config = get_invoke_subgraph_compile_options(
            decompositions=torch._decomp.core_aten_decompositions()
        )

        @nested_compile_region(options=config)
        def nested_fn(x):
            return x.sin()

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(4, 4, bias=False)
                self.head = torch.nn.Linear(4, 1, bias=False)

            def forward(self, x):
                y = self.linear(x)
                z = nested_fn(y)
                z_det = z.detach().requires_grad_()
                loss = self.head(z_det).sum()
                loss.backward()
                z.backward(z_det.grad)
                return loss.detach()

        fw_graphs = []

        def recording_compiler(gm, example_inputs, **kwargs):
            fw_graphs.append(gm)
            return gm

        backend = aot_autograd(fw_compiler=recording_compiler)
        model = Model()
        x = torch.randn(4, 4)
        opt_model = torch.compile(model, backend=backend, fullgraph=True)
        opt_model(x)

        # The inference graph should have both fw and bw invoke_subgraph nodes,
        # each with nested_region_config so regional inductor can compile them.
        self.assertEqual(len(fw_graphs), 1)
        gm = fw_graphs[0]
        invoke_nodes = [
            n
            for n in gm.graph.nodes
            if n.op == "call_function" and n.target is invoke_subgraph
        ]
        # 2 invoke_subgraph nodes: fw and bw
        self.assertEqual(len(invoke_nodes), 2)
        for node in invoke_nodes:
            self.assertIn("custom", node.meta)
            self.assertIn("nested_region_config", node.meta["custom"])

    @torch._dynamo.config.patch(
        trace_autograd_ops=True,
        enable_invoke_subgraph_regional_compile=True,
        inline_single_use_invoke_subgraph=False,
    )
    def test_ac_invoke_subgraph_has_recomputed_blocks(self):
        """When activation checkpointing wraps invoke_subgraph in a
        train-step capture, the partitioned fw invoke_subgraph should be
        recomputed by the remat pass, producing _recomputed nodes.
        """
        from torch._higher_order_ops.invoke_subgraph import (
            get_invoke_subgraph_compile_options,
        )

        config = get_invoke_subgraph_compile_options(
            decompositions=torch._decomp.core_aten_decompositions()
        )

        @nested_compile_region(options=config)
        def nested_fn(x):
            return x.sin()

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(4, 4, bias=False)
                self.head = torch.nn.Linear(4, 1, bias=False)

            def forward(self, x):
                y = self.linear(x)
                z = torch.utils.checkpoint.checkpoint(nested_fn, y, use_reentrant=False)
                z_det = z.detach().requires_grad_()
                loss = self.head(z_det).sum()
                loss.backward()
                z.backward(z_det.grad)
                return loss.detach()

        backend = AotEagerAndRecordGraphs()
        model = Model()
        x = torch.randn(4, 4)
        torch.compile(model, backend=backend, fullgraph=True)(x)

        self.assertExpectedInline(
            normalize_gm(backend.fw_graphs[0].print_readable(print_output=False)),
            """\
class GraphModule(torch.nn.Module):
    def forward(self, arg0_1: "f32[4, 4]", arg1_1: "f32[4, 4]", arg2_1: "f32[1, 4]"):
        t: "f32[4, 4]" = torch.ops.aten.t.default(arg0_1)
        mm: "f32[4, 4]" = torch.ops.aten.mm.default(arg1_1, t);  t = None
        partitioned_fw_subgraph_0_0 = self.partitioned_fw_subgraph_0_0
        invoke_subgraph_2 = torch.ops.higher_order.invoke_subgraph(partitioned_fw_subgraph_0_0, 'partitioned_fw_subgraph_0_0', mm);  partitioned_fw_subgraph_0_0 = None
        getitem: "f32[4, 4]" = invoke_subgraph_2[0];  invoke_subgraph_2 = None
        detach_1: "f32[4, 4]" = torch.ops.aten.detach.default(getitem);  getitem = None
        t_1: "f32[4, 1]" = torch.ops.aten.t.default(arg2_1)
        mm_1: "f32[4, 1]" = torch.ops.aten.mm.default(detach_1, t_1)
        sum_1: "f32[]" = torch.ops.aten.sum.default(mm_1);  mm_1 = None
        ones_like: "f32[]" = torch.ops.aten.ones_like.default(sum_1, pin_memory = False, memory_format = torch.preserve_format)
        expand: "f32[4, 1]" = torch.ops.aten.expand.default(ones_like, [4, 1]);  ones_like = None
        t_2: "f32[1, 4]" = torch.ops.aten.t.default(expand)
        mm_2: "f32[1, 4]" = torch.ops.aten.mm.default(t_2, detach_1);  t_2 = None
        t_3: "f32[4, 1]" = torch.ops.aten.t.default(mm_2);  mm_2 = None
        t_4: "f32[1, 4]" = torch.ops.aten.t.default(t_1);  t_1 = None
        mm_3: "f32[4, 4]" = torch.ops.aten.mm.default(expand, t_4);  expand = t_4 = None
        t_5: "f32[1, 4]" = torch.ops.aten.t.default(t_3);  t_3 = None
        empty_like: "f32[4, 4]" = torch.ops.aten.empty_like.default(detach_1, pin_memory = False);  detach_1 = None
        copy: "f32[4, 4]" = torch.ops.aten.copy.default(empty_like, mm_3);  empty_like = mm_3 = None
        empty_like_1: "f32[1, 4]" = torch.ops.aten.empty_like.default(arg2_1, pin_memory = False);  arg2_1 = None
        copy_1: "f32[1, 4]" = torch.ops.aten.copy.default(empty_like_1, t_5);  empty_like_1 = t_5 = None
        partitioned_bw_subgraph_0_0 = self.partitioned_bw_subgraph_0_0
        partitioned_fw_subgraph_0_0_recomputed = self.partitioned_fw_subgraph_0_0
        invoke_subgraph_2_recomputed = torch.ops.higher_order.invoke_subgraph(partitioned_fw_subgraph_0_0_recomputed, 'partitioned_fw_subgraph_0_0', mm);  partitioned_fw_subgraph_0_0_recomputed = mm = None
        getitem_3_recomputed: "f32[4, 4]" = invoke_subgraph_2_recomputed[1];  invoke_subgraph_2_recomputed = None
        invoke_subgraph_4 = torch.ops.higher_order.invoke_subgraph(partitioned_bw_subgraph_0_0, 'partitioned_bw_subgraph_0_0', getitem_3_recomputed, copy);  partitioned_bw_subgraph_0_0 = getitem_3_recomputed = copy = None
        getitem_1: "f32[4, 4]" = invoke_subgraph_4[0];  invoke_subgraph_4 = None
        t_6: "f32[4, 4]" = torch.ops.aten.t.default(getitem_1);  getitem_1 = None
        mm_4: "f32[4, 4]" = torch.ops.aten.mm.default(t_6, arg1_1);  t_6 = arg1_1 = None
        t_7: "f32[4, 4]" = torch.ops.aten.t.default(mm_4);  mm_4 = None
        t_8: "f32[4, 4]" = torch.ops.aten.t.default(t_7);  t_7 = None
        empty_like_2: "f32[4, 4]" = torch.ops.aten.empty_like.default(arg0_1, pin_memory = False);  arg0_1 = None
        copy_2: "f32[4, 4]" = torch.ops.aten.copy.default(empty_like_2, t_8);  empty_like_2 = t_8 = None
        detach_2: "f32[]" = torch.ops.aten.detach.default(sum_1);  sum_1 = None
        return (detach_2, copy_2, copy_1)
    class partitioned_fw_subgraph_0_0(torch.nn.Module):
        def forward(self, primals_0: "f32[4, 4]"):
            sin: "f32[4, 4]" = torch.ops.aten.sin.default(primals_0)
            return (sin, primals_0)
    class partitioned_bw_subgraph_0_0(torch.nn.Module):
        def forward(self, primals_0: "f32[4, 4]", tangents_0: "f32[4, 4]"):
            cos: "f32[4, 4]" = torch.ops.aten.cos.default(primals_0);  primals_0 = None
            mul: "f32[4, 4]" = torch.ops.aten.mul.Tensor(tangents_0, cos);  tangents_0 = cos = None
            return (mul,)
""",
            ignore_comments=True,
            ignore_empty_lines=True,
        )


instantiate_device_type_tests(
    TestInvokeSubgraphCompileDevice,
    globals(),
    only_for=("cuda", "xpu"),
    allow_xpu=True,
)


if __name__ == "__main__":
    run_tests()
