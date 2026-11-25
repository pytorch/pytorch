"""
PYTEST_DONT_REWRITE (prevents pytest from rewriting assertions, which interferes
with test_sym_bool)
"""

# Owner(s): ["oncall: export"]
import copy
import enum
import functools
import importlib
import io
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
import zipfile
from collections import namedtuple
from dataclasses import dataclass, replace
from pathlib import Path
from typing import NamedTuple
from unittest.mock import patch

import sympy

import torch
import torch._dynamo as torchdynamo
import torch._export.serde.schema as schema
import torch.export._trace
import torch.utils._pytree as pytree
from torch._export.db.case import ExportCase, SupportLevel
from torch._export.db.examples import all_examples
from torch._export.serde.schema import ArgumentKind
from torch._export.serde.serialize import (
    _dict_to_dataclass,
    _FLAT_APPLY_INPUT_KINDS,
    _reconstruct_fake_tensor,
    _to_json_bytes,
    canonicalize,
    deserialize,
    deserialize_torch_artifact,
    ExportedProgramDeserializer,
    ExportedProgramSerializer,
    GraphModuleDeserializer,
    GraphModuleSerializer,
    serialize,
    SerializeError,
)
from torch._export.utils import wrap_method
from torch._higher_order_ops.torchbind import enable_torchbind_tracing
from torch._library.opaque_object import get_opaque_type_name, register_custom_class
from torch._subclasses.fake_tensor import FakeTensorMode, is_fake_tensor
from torch.export import Dim, export, load, save, unflatten
from torch.export.pt2_archive.constants import ARCHIVE_VERSION_PATH
from torch.fx.experimental.symbolic_shapes import is_concrete_int, ShapeEnv, ValueRanges
from torch.testing._internal.common_device_type import (
    instantiate_device_type_tests,
    skipMPSIf,
)
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    IS_FBCODE,
    IS_MACOS,
    IS_WINDOWS,
    parametrize,
    run_tests,
    subtest,
    TemporaryFileName,
    TestCase,
)
from torch.testing._internal.inductor_utils import HAS_TRITON
from torch.testing._internal.torchbind_impls import init_torchbind_implementations


try:
    import triton
    import triton.language as tl

    from torch.library import wrap_triton
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    wrap_triton = None  # type: ignore[assignment]


@dataclass(frozen=True)
class _OpaqueConfig(torch._custom_class_base.CustomClassBase):
    scale: int

    def __fx_repr__(self):
        return (
            f"_OpaqueConfig(scale={self.scale!r})",
            {"_OpaqueConfig": _OpaqueConfig},
        )


register_custom_class(_OpaqueConfig, typ="constant")


class _OpaqueEngine(torch._custom_class_base.CustomClassBase):
    def __init__(self, multiplier: int):
        super().__init__()
        self.multiplier = multiplier


register_custom_class(_OpaqueEngine, typ="symbolic")


def get_filtered_export_db_tests():
    return [
        (name, case)
        for name, case in all_examples().items()
        if case.support_level == SupportLevel.SUPPORTED
    ]


@unittest.skipIf(not torchdynamo.is_dynamo_supported(), "dynamo doesn't support")
class TestSerialize(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_export_with_extension_op_serialization(self):
        class TestModule(torch.nn.Module):
            def forward(self, x):
                return x + x

        class FooExtensionOp:
            def __hash__(self):
                return 0

            def __eq__(self, other):
                return type(other) is type(self)

            def __call__(self, *args, **kwargs):
                return torch.ops.aten.add.Tensor(*args, **kwargs)

            @property
            def __name__(self):
                return "foo.my_op"

        class ExtensionVerifier(torch._export.verifier.Verifier):
            dialect = "FOO"

            def allowed_op_types(self):
                return super().allowed_op_types() + (FooExtensionOp,)

        class FooExtensionHandler(torch._export.serde.serialize.ExtensionHandler):
            @classmethod
            def namespace(cls):
                return "foo"

            @classmethod
            def to_op_name(cls, op):
                return "my_op"

            @classmethod
            def from_op_name(cls, name: str):
                self.assertEqual(name, "my_op")
                return FooExtensionOp()

            @classmethod
            def op_schema(cls, op):
                return torch.ops.aten.add.Tensor._schema

        inp = (torch.ones(10),)
        ep = export(TestModule(), inp, strict=True)

        # Register the custom op handler.
        foo_custom_op = FooExtensionOp()
        torch._export.serde.serialize.register_extension(
            FooExtensionOp, FooExtensionHandler
        )

        new_gm = copy.deepcopy(ep.graph_module)
        # Inject the custom operator.
        for node in new_gm.graph.nodes:
            if node.name == "add":
                node.target = foo_custom_op

        new_ep = ep._update(new_gm, ep.graph_signature, verifiers=[ExtensionVerifier])
        serialized = serialize(new_ep)
        deserialized = deserialize(serialized)
        self.assertEqual(
            len(
                deserialized.graph.find_nodes(op="call_function", target=foo_custom_op)
            ),
            1,
        )

    def test_predispatch_export_with_autograd_op(self):
        class Foo(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x):
                with torch.enable_grad():
                    return x + x

        inp = (torch.ones(10),)
        with torch.no_grad():
            from torch.export._trace import _export

            ep = _export(Foo(), inp, pre_dispatch=True)

        buffer = io.BytesIO()
        torch.export.save(ep, buffer)
        buffer.seek(0)
        loaded_ep = torch.export.load(buffer)

        exp_out = ep.module()(*inp)
        actual_out = loaded_ep.module()(*inp)
        self.assertEqual(exp_out, actual_out)
        self.assertEqual(exp_out.requires_grad, actual_out.requires_grad)

    def test_export_example_inputs_preserved(self):
        class MyModule(torch.nn.Module):
            """A test module with that has multiple args and uses kwargs"""

            def __init__(self) -> None:
                super().__init__()
                self.p = torch.nn.Parameter(torch.ones(2, 3))

            def forward(self, x, y, use_p=False):
                out = x + y
                if use_p:
                    out += self.p
                return out

        model = MyModule().eval()
        random_inputs = (torch.rand([2, 3]), torch.rand([2, 3]))
        exp_program = export(model, random_inputs, {"use_p": True}, strict=True)

        output_buffer = io.BytesIO()
        # Tests that example inputs are preserved when saving and loading module.
        torch.export.save(exp_program, output_buffer)
        loaded_model = torch.export.load(output_buffer)
        # Extract the example inputs from before and after saving.
        orig_args, orig_kwargs = exp_program.example_inputs
        loaded_args, loaded_kwargs = loaded_model.example_inputs
        # Run both modules and confirm that outputs match.
        orig_out = exp_program.module()(*orig_args, **orig_kwargs)
        loaded_out = loaded_model.module()(*loaded_args, **loaded_kwargs)
        self.assertEqual(orig_out, loaded_out)

    def test_metadata_run_decomp_serder(self):
        class M(torch.nn.Module):
            def forward(self, x):
                return x.sin()

        exp_program = export(M(), (torch.randn(4, 4),), strict=True)

        output_buffer = io.BytesIO()
        # Tests that example forward arg names are preserved when saving and loading module.
        torch.export.save(exp_program, output_buffer)
        loaded_model = torch.export.load(output_buffer)

        ep = loaded_model.run_decompositions({})
        # We should preserve the original module name
        self.assertExpectedInline(
            str(ep.graph_module.code).strip(),
            """\
def forward(self, x):
    sin = torch.ops.aten.sin.default(x);  x = None
    return (sin,)""",
        )

    def test_metadata_parsing_with_layer_split(self):
        # Tests that modules with more complicated layer patterns can be serialized
        # and deserialized correctly.
        class MyModule(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.layers = torch.nn.Sequential(
                    torch.nn.SiLU(),
                    torch.nn.SiLU(),
                    torch.nn.SiLU(),
                )

            def forward(self, x):
                # Splitting layers of a sequential stack introduces commas and parens
                # into metadata trace.
                out_start, out_rest = self.layers[0], self.layers[1:]
                h = out_start(x)
                h = out_rest(h)
                return h

        inp = (torch.ones(10),)
        # Module will only be able to roundtrip if metadata
        # can be correctly parsed.
        ep = export(MyModule(), inp, strict=True)
        buffer = io.BytesIO()
        save(ep, buffer)
        loaded_ep = load(buffer)

        # Check that both modules run to confirm load was successful.
        exp_out = ep.module()(*inp)
        actual_out = loaded_ep.module()(*inp)
        self.assertEqual(exp_out, actual_out)

    def test_nested_layer_split(self):
        class Bar(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.layers = torch.nn.Sequential(
                    torch.nn.SiLU(),
                    torch.nn.SiLU(),
                    torch.nn.SiLU(),
                )

            def forward(self, x):
                out_start, out_rest = self.layers[0], self.layers[1:]
                h = out_start(x)
                h = out_rest(h) + 2
                return h

        class Foo(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.register_module("a[(1)]", Bar())
                self.register_module("b[(2)]", Bar())
                self.register_buffer("c:[22]", torch.randn(1))

            def forward(self, x):
                out_a, out_b = getattr(self, "a[(1)]"), getattr(self, "b[(2)]")
                out_c = getattr(self, "c:[22]")
                h = out_a(x)
                h = out_b(h)
                return h + out_c

        inp = (torch.ones(10),)
        ep = export(Foo(), inp, strict=True)
        buffer = io.BytesIO()
        save(ep, buffer)
        loaded_ep = load(buffer)

        # Check that both modules run to confirm load was successful.
        exp_out = ep.module()(*inp)
        actual_out = loaded_ep.module()(*inp)
        self.assertEqual(exp_out, actual_out)

    def test_serialize_param_mutation(self):
        class Foo(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.parameter = torch.nn.Parameter(torch.ones(4, 4))

            def forward(self, x):
                with torch.no_grad():
                    self.parameter.div_(2)
                return x + self.parameter

        foo = Foo()
        ep = torch.export.export(foo, (torch.rand(4, 4),)).run_decompositions()
        buffer = io.BytesIO()
        save(ep, buffer)
        loaded_ep = load(buffer)
        val = loaded_ep.graph_signature.parameters_to_mutate
        self.assertEqual({"div": "parameter"}, val)

    def test_serialize_constant_outputs(self):
        class MyModule(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x):
                # Along with tensor output, return Nonetype
                # and constant. Although these outputs aren't
                # very useful, they do show up in graphs.
                return x + 1, None, 1024

        # Check that module can be roundtripped, thereby confirming proper deserialization.
        inp = (torch.ones(10),)
        ep = export(MyModule(), inp, strict=True)
        buffer = io.BytesIO()
        save(ep, buffer)
        loaded_ep = load(buffer)

        exp_out = ep.module()(*inp)
        actual_out = loaded_ep.module()(*inp)
        self.assertEqual(exp_out, actual_out)

    def test_serialize_multiple_returns_from_node(self) -> None:
        class MyModule(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x, w, b):
                return torch.nn.functional.layer_norm(
                    x,
                    x.size()[1:],
                    weight=w,
                    bias=b,
                    eps=1e-5,
                )

        exported_module = export(
            MyModule(),
            (
                torch.ones([512, 512], requires_grad=True),
                torch.ones([512]),
                torch.ones([512]),
            ),
            strict=True,
        ).run_decompositions()

        serialized = ExportedProgramSerializer().serialize(exported_module)
        node = serialized.exported_program.graph_module.graph.nodes[-1]
        self.assertEqual(node.target, "torch.ops.aten.native_layer_norm.default")
        # aten::native_layer_norm returns 3 tensors
        self.assertEqual(len(node.outputs), 3)

        # check the names are unique
        seen = set()
        for output in node.outputs:
            name = output.as_tensor.name
            self.assertNotIn(name, seen)
            seen.add(name)

    def test_serialize_sym_int(self) -> None:
        class DynamicShapeSimpleModel(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, a, b, c) -> torch.Tensor:
                d = (torch.matmul(a, b) + c) / 2
                d_s0 = d.shape[0]
                d_s1 = d.shape[1]
                d_s3 = d_s0 * d_s1
                e = d.view(d_s3)
                return torch.cat([e, e])

        inputs = (torch.randn(2, 4), torch.randn(4, 7), torch.randn(2, 7))
        dim0_ac = torch.export.Dim("dim0_ac")
        dim1_bc = torch.export.Dim("dim1_b")
        dynamic_shapes = {
            "a": {0: dim0_ac},
            "b": {1: dim1_bc},
            "c": {0: dim0_ac, 1: dim1_bc},
        }
        exported_module = export(
            DynamicShapeSimpleModel(),
            inputs,
            dynamic_shapes=dynamic_shapes,
            strict=True,
        ).run_decompositions()
        serialized = ExportedProgramSerializer().serialize(exported_module)
        sym_size_nodes = [
            node
            for node in serialized.exported_program.graph_module.graph.nodes
            if node.target == "torch.ops.aten.sym_size.int"
        ]
        for node in sym_size_nodes:
            self.assertEqual(node.inputs[0].name, "self")
            self.assertEqual(node.inputs[1].name, "dim")

    def test_serialize_sym_float(self) -> None:
        # TODO(rec): This doesn't seem to test anything!

        class DynamicFloatSimpleModel(torch.nn.Module):
            def __init__(self, multiplier: torch.SymFloat):
                super().__init__()
                self.multiplier = multiplier

            def forward(self, a, b, c) -> torch.Tensor:
                d = (torch.matmul(a, b) + c) / 2
                e = d * self.multiplier
                e_s0 = e.shape[0]
                e_s1 = e.shape[1]
                e_s3 = e_s0 * e_s1
                f = e.view(e_s3)
                return torch.cat([f, f])

        multiplier_sym = torch.SymFloat("multiplier_sym")
        _model = DynamicFloatSimpleModel(multiplier_sym)
        _inputs = (
            torch.randn(2, 4),
            torch.randn(4, 7),
            torch.randn(2, 7),
        )
        _dim0_ac = Dim("dim0_ac")
        _dim1_bc = Dim("dim1_b")

    def test_serialize_infinite_sym_int(self) -> None:
        class DynamicShapeSimpleModel(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, a, b, c) -> torch.Tensor:
                d = (torch.matmul(a, b) + c) / 2
                d_s0 = d.shape[0]
                d_s1 = d.shape[1]
                d_s3 = d_s0 * d_s1
                e = d.view(d_s3)
                return torch.cat([e, e])

        inputs = (torch.randn(2, 4), torch.randn(4, 7), torch.randn(2, 7))
        dim0_ac = torch.export.Dim("dim0_ac")
        dim1_bc = torch.export.Dim("dim1_b")
        dynamic_shapes = {
            "a": {0: dim0_ac},
            "b": {1: dim1_bc},
            "c": {0: dim0_ac, 1: dim1_bc},
        }
        exported_module = export(
            DynamicShapeSimpleModel(),
            inputs,
            dynamic_shapes=dynamic_shapes,
            strict=True,
        ).run_decompositions()
        serialized = ExportedProgramSerializer().serialize(exported_module)
        for v in serialized.exported_program.range_constraints.values():
            self.assertEqual(v.max_val, None)

    def test_symint_list(self):
        # This reflects the behavior from inductor's ExternFallbackNode
        shape_env = torch.fx.experimental.symbolic_shapes.ShapeEnv()
        symint = shape_env.create_unbacked_symint()
        serializer = GraphModuleSerializer(None, None)  # type: ignore[arg-type]
        res = serializer.serialize_inputs(
            torch.ops.aten.ones.default, ([1, symint, 3],), {}
        )
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0].arg._type, "as_sym_ints")

    def test_serialize_list_returns(self) -> None:
        class MyModule(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x):
                return torch.split(x, 2)

        input = torch.arange(10.0).reshape(5, 2)
        exported_module = export(MyModule(), (input,), strict=True).run_decompositions()

        serialized = ExportedProgramSerializer().serialize(exported_module)
        node = serialized.exported_program.graph_module.graph.nodes[-1]
        # split.Tensor gets decomposed to split_with_sizes by the core ATen decomposition table
        self.assertEqual(node.target, "torch.ops.aten.split_with_sizes.default")
        self.assertEqual(len(node.outputs), 1)
        # Input looks like:
        # tensor([[0, 1],
        #         [2, 3],
        #         [4, 5],
        #         [6, 7],
        #         [8, 9]])
        # Output looks like:
        # (tensor([[0, 1],
        #          [2, 3]]),
        #  tensor([[4, 5],
        #          [6, 7]]),
        #  tensor([[8, 9]]))
        self.assertEqual(len(node.outputs[0].as_tensors), 3)

        # check the names are unique
        seen = set()
        for output in node.outputs[0].as_tensors:
            name = output.name
            self.assertNotIn(name, seen)
            seen.add(name)

    def test_nonfinite_inputs(self) -> None:
        class Module(torch.nn.Module):
            def forward(self, x):
                x = torch.ops.aten.add.Scalar(x, math.inf)
                x = torch.ops.aten.add.Scalar(x, -math.inf)
                return torch.ops.aten.add.Scalar(x, math.nan)

        fn = Module()
        ep = torch.export.export(
            fn,
            (torch.randn(3, 2),),
        )
        json_bytes = _to_json_bytes(
            ExportedProgramSerializer().serialize(ep).exported_program
        )

        def parse_constant(x):
            raise RuntimeError(f"Invalid JSON float: {x}")

        json.loads(json_bytes, parse_constant=parse_constant)

    def test_multi_return_some_unused(self) -> None:
        """
        Make sure the serialized output matches the op schema, even if some of
        the arguments are never used in the graph.
        """

        class MyModule(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x):
                return torch.ops.aten.var_mean.correction(x, [1])[0]

        exported_module = export(
            MyModule(), (torch.ones([512, 512], requires_grad=True),), strict=True
        ).run_decompositions()

        serialized = ExportedProgramSerializer().serialize(exported_module)
        node = serialized.exported_program.graph_module.graph.nodes[-1]
        self.assertEqual(node.target, "torch.ops.aten.var_mean.correction")
        self.assertEqual(len(node.outputs), 2)

        # check the names are unique
        seen = set()
        for output in node.outputs:
            name = output.as_tensor.name
            self.assertNotIn(name, seen)
            seen.add(name)

    def test_multi_return_list_tensor_unused(self) -> None:
        """
        Make sure serialization handles unused List[Tensor] outputs in
        multi-return ops. The getitem node for the unused list output is
        removed by DCE, so the serializer must synthesize names.
        """
        with torch.library._scoped_library("mylib", "DEF") as lib:
            lib.define(
                "tensor_and_list(Tensor x) -> (Tensor, Tensor[])",
            )

            @torch.library.impl(lib, "tensor_and_list", "CPU")
            def tensor_and_list_impl(x):
                return x * 2, [x, x + 1]

            @torch.library.impl(lib, "tensor_and_list", "Meta")
            def tensor_and_list_meta(x):
                return x * 2, [x, x + 1]

            class MyModule(torch.nn.Module):
                def forward(self, x):
                    # Only use the first (Tensor) output; the List[Tensor] is unused
                    return torch.ops.mylib.tensor_and_list(x)[0]

            exported_module = export(MyModule(), (torch.ones(3),), strict=True)
            # Simulate the scenario where DCE removes the getitem for the
            # unused List[Tensor] output (as happens in real serialization
            # pipelines like package_sigmoid_model).
            exported_module.graph.eliminate_dead_code()
            exported_module.graph_module.recompile()

            serialized = ExportedProgramSerializer().serialize(exported_module)
            node = serialized.exported_program.graph_module.graph.nodes[-1]
            self.assertEqual(node.target, "torch.ops.mylib.tensor_and_list.default")
            self.assertEqual(len(node.outputs), 2)

            # First output is a single tensor
            self.assertTrue(node.outputs[0].as_tensor.name != "")
            # Second output is the unused list -- should still have tensor entries
            self.assertTrue(len(node.outputs[1].as_tensors) > 0)
            for t in node.outputs[1].as_tensors:
                self.assertIn("_unused_", t.name)

            # Roundtrip: deserialize and verify functional correctness
            deserialized_ep = deserialize(serialize(exported_module))
            inp = torch.randn(3)
            self.assertTrue(
                torch.allclose(
                    exported_module.module()(inp),
                    deserialized_ep.module()(inp),
                )
            )

    def test_rational_ranges(self) -> None:
        class M(torch.nn.Module):
            def forward(self, x):
                return x + x

        ep = export(
            M(), (torch.randn(4),), dynamic_shapes=({0: Dim("temp")},), strict=True
        )

        range_constraints = list(ep.range_constraints.keys())
        if len(range_constraints) != 1:
            raise AssertionError(
                f"Expected 1 range constraint, got {len(range_constraints)}"
            )
        symint = range_constraints[0]

        import sympy

        upper_range = sympy.Rational(10, 3)
        lower_range = sympy.Rational(10, 6)
        ep.range_constraints[symint] = ValueRanges(lower=lower_range, upper=upper_range)

        serialized = ExportedProgramSerializer().serialize(ep)
        self.assertEqual(
            serialized.exported_program.range_constraints[symint.name].min_val, 2
        )
        self.assertEqual(
            serialized.exported_program.range_constraints[symint.name].max_val, 3
        )

    def test_kwargs_default(self) -> None:
        """
        Tests that the kwargs default values are serialized even if they are not
        specified
        """

        class Foo(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                values = torch.randn(3, 2)
                return torch.searchsorted(x, values, side="right", right=True)

        f = Foo()

        x, _ = torch.sort(torch.randn(3, 4))
        exported_module = export(f, (x,), strict=True).run_decompositions()
        serialized = ExportedProgramSerializer().serialize(exported_module)

        node = serialized.exported_program.graph_module.graph.nodes[-1]
        self.assertEqual(node.target, "torch.ops.aten.searchsorted.Tensor")
        self.assertEqual(len(node.inputs), 4)
        self.assertEqual(node.inputs[2].name, "right")
        self.assertEqual(node.inputs[2].arg.as_bool, True)
        self.assertEqual(node.inputs[3].name, "side")
        self.assertEqual(node.inputs[3].arg.as_string, "right")

    def test_canonicalize(self) -> None:
        class Module(torch.nn.Module):
            def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
                a = y + x
                b = x + y
                return b + a

        ep = export(Module(), (torch.randn(3, 2), torch.randn(3, 2)), strict=True)
        s = ExportedProgramSerializer().serialize(ep)
        c = canonicalize(s.exported_program)
        g = c.graph_module.graph
        self.assertLess(
            g.nodes[0].inputs[0].arg.as_tensor.name,
            g.nodes[1].inputs[0].arg.as_tensor.name,
        )

    def test_canonicalize_empty_output(self) -> None:
        class Module(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x

            def some_method(self) -> list[torch.Tensor]:
                return []

        ep = export(wrap_method(Module().some_method), (), strict=True)
        self.assertEqual(ep.graph_signature.output_specs, [])
        s = ExportedProgramSerializer().serialize(ep)
        c = canonicalize(s.exported_program)
        self.assertEqual(c.graph_module.graph.outputs, [])

    def test_int_list(self) -> None:
        class M(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten.sum.dim_IntList(x, [])

        ep = torch.export.export(M(), (torch.randn(3, 2),), strict=True)
        serialized = ExportedProgramSerializer().serialize(ep)
        for node in serialized.exported_program.graph_module.graph.nodes:
            if "aten.sum.dim_IntList" in node.target:
                self.assertEqual(node.inputs[1].arg.type, "as_ints")

    def test_empty_constant(self) -> None:
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(4, 4)

            def forward(self, x):
                return self.linear(x)

        m = M()
        sample_inputs = (torch.randn(1, 4),)
        eager_out = m(*sample_inputs)
        ep = torch.export.export(m, sample_inputs)
        buffer = io.BytesIO()
        torch.export.save(ep, buffer)
        buffer.seek(0)
        loaded_ep = torch.export.load(buffer)
        ep_out = loaded_ep.module()(*sample_inputs)
        self.assertTrue(torch.allclose(eager_out, ep_out))
        self.assertEqual(len(loaded_ep.constants), 0)

    def test_empty_state_dict(self) -> None:
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.const = torch.randn(4, 4)

            def forward(self, x):
                return x + self.const

        m = M()
        sample_inputs = (torch.randn(4, 4),)
        eager_out = m(*sample_inputs)
        ep = torch.export.export(m, sample_inputs)
        buffer = io.BytesIO()
        torch.export.save(ep, buffer)
        buffer.seek(0)
        loaded_ep = torch.export.load(buffer)
        ep_out = loaded_ep.module()(*sample_inputs)
        self.assertTrue(torch.allclose(eager_out, ep_out))
        self.assertEqual(len(loaded_ep.state_dict), 0)

    def test_preserve_aliasing(self) -> None:
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear1 = torch.nn.Linear(8, 8)
                self.linear2 = self.linear1  # alias of linear1
                self.register_buffer("buffer1", torch.randn(8, 8))
                self.register_buffer("buffer2", torch.randn(8, 8), persistent=False)
                self.const1 = torch.ones(8, 8)
                self.const2 = self.const1.diagonal()  # a partial view of const1

            def forward(self, x):
                return (
                    self.linear1(x)
                    + self.linear2(x)
                    + self.buffer1
                    + self.buffer2
                    + self.const1
                    + self.const2
                )

        m = M()
        sample_inputs = (torch.randn(1, 8),)
        ep = torch.export.export(m, sample_inputs)
        buffer = io.BytesIO()
        torch.export.save(ep, buffer)
        buffer.seek(0)
        loaded_ep = torch.export.load(buffer)
        eager_out = m(*sample_inputs)
        epm = loaded_ep.module()
        ep_out = epm(*sample_inputs)
        self.assertTrue(torch.allclose(eager_out, ep_out))

        # loaded_ep should preserve the aliasing info
        self.assertEqual(
            loaded_ep.state_dict["linear1.weight"].untyped_storage(),
            loaded_ep.state_dict["linear2.weight"].untyped_storage(),
        )
        self.assertEqual(
            loaded_ep.state_dict["linear1.bias"].untyped_storage(),
            loaded_ep.state_dict["linear2.bias"].untyped_storage(),
        )
        self.assertEqual(
            loaded_ep.constants["const1"].untyped_storage(),
            loaded_ep.constants["const2"].untyped_storage(),
        )
        # verify const1 and const2 share the same storage
        loaded_ep.constants["const1"][0][0] = 123
        self.assertEqual(loaded_ep.constants["const2"][0], 123)
        loaded_ep.constants["const2"][-1] = 321
        self.assertEqual(loaded_ep.constants["const1"][-1][-1], 321)

        # unlifted module should also preserve the aliasing info
        epm = loaded_ep.module()
        epm_state_dict = epm.state_dict()
        self.assertEqual(
            epm_state_dict["linear1.weight"].untyped_storage(),
            epm_state_dict["linear2.weight"].untyped_storage(),
        )
        self.assertEqual(
            epm_state_dict["linear1.bias"].untyped_storage(),
            epm_state_dict["linear2.bias"].untyped_storage(),
        )
        self.assertEqual(
            epm.const1.untyped_storage(),
            epm.const2.untyped_storage(),
        )
        # verify const1 and const2 share the same storage
        epm.const1[0][0] = 123
        self.assertEqual(epm.const2[0], 123)
        epm.const2[-1] = 321
        self.assertEqual(epm.const1[-1][-1], 321)

    def test_storage_offset(self) -> None:
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.const = torch.arange(8)[:4]
                self.linear = torch.nn.Linear(4, 4)

            def forward(self, x):
                return self.linear(x) + self.const

        m = M()
        sample_inputs = (torch.randn(1, 4),)
        ep = torch.export.export(m, sample_inputs)
        buffer = io.BytesIO()
        save(ep, buffer)
        buffer.seek(0)
        loaded_ep = load(buffer)
        self.assertEqual(m(*sample_inputs), loaded_ep.module()(*sample_inputs))

    def test_1D_tensor_slicing(self) -> None:
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.const = torch.arange(8)[::2]

            def forward(self, x):
                return x + self.const

        m = M()
        sample_inputs = (torch.randn(4),)
        ep = torch.export.export(m, sample_inputs)
        buffer = io.BytesIO()
        save(ep, buffer)
        buffer.seek(0)
        loaded_ep = load(buffer)
        self.assertEqual(m(*sample_inputs), loaded_ep.module()(*sample_inputs))

    def test_2D_tensor_slicing(self) -> None:
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.const = torch.randn(4, 4)[:2, :2]

            def forward(self, x):
                return x + self.const

        m = M()
        sample_inputs = (torch.randn(2, 2),)
        ep = torch.export.export(m, sample_inputs)
        buffer = io.BytesIO()
        save(ep, buffer)
        buffer.seek(0)
        loaded_ep = load(buffer)
        self.assertEqual(m(*sample_inputs), loaded_ep.module()(*sample_inputs))

    def test_non_float_weight(self) -> None:
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.p = torch.nn.Parameter(
                    torch.ones(2, 2, dtype=torch.int8), requires_grad=False
                )

            def forward(self, x):
                return x + self.p

        m = M()
        sample_inputs = (torch.randn(2, 2),)
        ep = torch.export.export(m, sample_inputs)
        buffer = io.BytesIO()
        save(ep, buffer)
        buffer.seek(0)
        loaded_ep = load(buffer)
        self.assertEqual(m(*sample_inputs), loaded_ep.module()(*sample_inputs))

    def test_complex_constant(self) -> None:
        class M(torch.nn.Module):
            def forward(self, x):
                s = torch.sin(x)
                y = (1 + 1j) * s
                z = 1j * s
                return y, z

        m = M()
        sample_inputs = (torch.randn(2, 2),)
        ep = torch.export.export(m, sample_inputs)
        buffer = io.BytesIO()
        save(ep, buffer)
        buffer.seek(0)
        loaded_ep = load(buffer)
        self.assertEqual(m(*sample_inputs), loaded_ep.module()(*sample_inputs))


class _DeserializeGraphMixin:
    def _check_graph_nodes(self, gm1, gm2, _check_meta=True):
        # TODO: The _check_meta flag bypasses checking for
        # source_fn/nn_module_stack as there is an issue with
        # roundtripping the source_fn value on torch.ops.map nodes
        # original source_fn: <functorch.experimental._map.MapWrapper object at 0x7f80a0549930>
        # deserialized source_fn: 'functorch.experimental._map.map'

        self.assertEqual(len(gm1.graph.nodes), len(gm2.graph.nodes))

        for node1, node2 in zip(gm1.graph.nodes, gm2.graph.nodes):
            self.assertEqual(node1.op, node2.op)
            if node1.op == "call_function":
                # Check "val" metadata
                val1 = node1.meta.get("val", None)
                val2 = node2.meta.get("val", None)
                self.assertEqual(len(node1.args), len(node2.args))
                self.assertEqual(set(node1.kwargs.keys()), set(node2.kwargs.keys()))
                if val1 is None or val2 is None:
                    # Either both are None
                    self.assertEqual(val1, val2)
                elif is_fake_tensor(val1) and is_fake_tensor(val2):
                    # Or both are fake tensors with the same shape/dtype
                    self.assertEqual(len(val1.shape), len(val2.shape))
                    for s1, s2 in zip(val1.shape, val2.shape):
                        if is_concrete_int(s1) and is_concrete_int(s2):
                            self.assertEqual(s1, s2)
                        else:
                            self.assertEqual(str(s1), str(s2))
                    self.assertEqual(val1.dtype, val2.dtype)
                elif isinstance(val1, (list, tuple)) and isinstance(
                    val2, (list, tuple)
                ):
                    # Or both are fake tensors lists with one element and with the
                    # same shape/dtype
                    for v1, v2 in zip(
                        pytree.tree_leaves(val1), pytree.tree_leaves(val2)
                    ):
                        if is_fake_tensor(v1):
                            self.assertEqual(v1.shape, v2.shape)
                            self.assertEqual(v1.dtype, v2.dtype)
                else:
                    # For expressions like 's0 < 10' can only compare through string
                    self.assertEqual(str(val1), str(val2))

                # Check "stack_trace" metadata
                self.assertEqual(
                    node1.meta.get("stack_trace", None),
                    node2.meta.get("stack_trace", None),
                )

                if node1.target == torch.ops.higher_order.cond:
                    true_graph1 = getattr(gm1, node1.args[1].target)
                    true_graph2 = getattr(gm2, node2.args[1].target)
                    self._check_graph_nodes(true_graph1, true_graph2)

                    false_graph1 = getattr(gm1, node1.args[2].target)
                    false_graph2 = getattr(gm2, node2.args[2].target)
                    self._check_graph_nodes(false_graph1, false_graph2)
                elif node1.target == torch.ops.higher_order.map_impl:
                    map_graph1 = getattr(gm1, node1.args[0].target)
                    map_graph2 = getattr(gm2, node2.args[0].target)
                    self._check_graph_nodes(map_graph1, map_graph2, False)

            if _check_meta and node1.op not in ("get_attr", "placeholder", "output"):
                # Check "nn_module_stack" metadata
                self.assertEqual(
                    node1.meta.get("nn_module_stack", None),
                    node2.meta.get("nn_module_stack", None),
                )
                # Check "source_fn_stack" metadata
                self.assertEqual(
                    node1.meta.get("source_fn_stack", None),
                    node2.meta.get("source_fn_stack", None),
                )

    def check_graph(
        self,
        fn,
        inputs,
        dynamic_shapes=None,
        _check_meta=True,
        use_pre_dispatch=True,
        strict=True,
    ) -> None:
        """Export a graph, serialize it, deserialize it, and compare the results."""

        def _deepcopy_inputs(inputs):
            # copy.deepcopy(deepcopy) can fail if tensor inputs have attribute (i.e. __dict__).
            # we remove __dict__ when deepcopying.
            dict_mapping = dict()
            inputs_clone = ()
            for idx, i in enumerate(inputs):
                if isinstance(i, torch.Tensor) and hasattr(inputs[0], "__dict__"):
                    dict_mapping[idx] = i.__dict__
                    i.__dict__ = {}
                inputs_clone += (copy.deepcopy(i),)

            # Add __dict__ back.
            for k, v in dict_mapping.items():
                inputs[k].__dict__ = v
                inputs_clone[k].__dict__ = v
            return inputs_clone

        def _check_graph(pre_dispatch):
            if pre_dispatch:
                ep = torch.export.export(
                    fn,
                    _deepcopy_inputs(inputs),
                    {},
                    dynamic_shapes=dynamic_shapes,
                    strict=strict,
                )
            else:
                # We should have this branch because
                # PT2 Inference goes through this private
                # export API.
                ep = torch.export._trace._export(
                    fn,
                    _deepcopy_inputs(inputs),
                    {},
                    dynamic_shapes=dynamic_shapes,
                    strict=strict,
                    pre_dispatch=False,
                )
            ep.graph.eliminate_dead_code()

            serialized_artifact = serialize(ep, opset_version={"aten": 0})
            deserialized_ep = deserialize(
                serialized_artifact, expected_opset_version={"aten": 0}
            )
            deserialized_ep.graph.eliminate_dead_code()

            orig_outputs = ep.module()(*_deepcopy_inputs(inputs))
            loaded_outputs = deserialized_ep.module()(*_deepcopy_inputs(inputs))

            flat_orig_outputs = pytree.tree_leaves(orig_outputs)
            flat_loaded_outputs = pytree.tree_leaves(loaded_outputs)

            for orig, loaded in zip(flat_orig_outputs, flat_loaded_outputs):
                self.assertEqual(type(orig), type(loaded))
                # torch.allclose doesn't work for float8
                if isinstance(orig, torch.Tensor) and orig.dtype not in [
                    torch.float8_e4m3fn,
                    torch.float8_e5m2,
                    torch.float8_e8m0fnu,
                ]:
                    if orig.is_meta:
                        self.assertEqual(orig, loaded)
                    else:
                        self.assertTrue(torch.allclose(orig, loaded))
                else:
                    self.assertEqual(orig, loaded)
            self._check_graph_nodes(
                ep.graph_module, deserialized_ep.graph_module, _check_meta
            )

        if use_pre_dispatch:
            _check_graph(pre_dispatch=True)
            _check_graph(pre_dispatch=False)
        else:
            _check_graph(pre_dispatch=False)


@unittest.skipIf(IS_WINDOWS, "Windows not supported for this test")
@unittest.skipIf(not torchdynamo.is_dynamo_supported(), "dynamo doesn't support")
@unittest.skipIf(IS_MACOS, "non-portable load_library call used in test")
class TestDeserialize(_DeserializeGraphMixin, TestCase):
    hw_classification = HardwareClassification.GENERIC

    def setUp(self):
        super().setUp()
        init_torchbind_implementations()

    def test_deserialize_fake_tensor_constant_with_symbolic_size(self) -> None:
        class Foo(torch.nn.Module):
            def forward(self, x):
                return x.data * 2

        # PyTorch 2.8 allowed non-strict export to lift the FakeTensor produced
        # by x.data into constants, including its symbolic batch dimension.
        # Deserialization must remain compatible with those archives.
        with self.assertWarnsRegex(
            UserWarning,
            "We found a fake tensor in the exported program constant's list",
        ):
            with torch._export.config.patch(error_on_lifted_constant_tensors=False):
                ep = torch.export.export(
                    Foo(),
                    (torch.randn(2, 3),),
                    dynamic_shapes={"x": {0: Dim("batch")}},
                    strict=False,
                )

        self.assertEqual(len(ep.constants), 1)
        constant_name, fake_constant = next(iter(ep.constants.items()))
        self.assertTrue(is_fake_tensor(fake_constant))
        self.assertFalse(is_concrete_int(fake_constant.shape[0]))

        with torch.serialization.safe_globals([_reconstruct_fake_tensor]):
            loaded_ep = deserialize(serialize(ep))

        loaded_constant = loaded_ep.constants[constant_name]
        self.assertTrue(is_fake_tensor(loaded_constant))
        self.assertFalse(is_concrete_int(loaded_constant.shape[0]))
        self.assertEqual(loaded_constant.shape[1], 3)

    def test_custom_op_tensor_and_bool_outputs(self):
        with torch.library._scoped_library("mylib", "FRAGMENT") as lib:
            torch.library.define(
                "mylib::with_flag",
                "(Tensor x) -> (Tensor, bool)",
                tags=torch.Tag.pt2_compliant_tag,
                lib=lib,
            )

            @torch.library.impl("mylib::with_flag", "cpu", lib=lib)
            @torch.library.register_fake("mylib::with_flag", lib=lib)
            def with_flag_impl(x):
                return x * 2, True

            class M(torch.nn.Module):
                def forward(self, x):
                    return torch.ops.mylib.with_flag(x)[0] + 1

            self.check_graph(M(), (torch.randn(3),))
            # check_graph checks only the tensor items of a tuple val, so check
            # the bool here.
            loaded = deserialize(serialize(export(M(), (torch.randn(3),))))
            (node,) = loaded.graph.find_nodes(
                op="call_function", target=torch.ops.mylib.with_flag.default
            )
            self.assertIs(node.meta["val"][1], True)

    @parametrize("out_type", ["SymInt", "SymBool", "Scalar"])
    def test_custom_op_tensor_and_symbolic_outputs(self, out_type):
        result_cls = {
            "SymInt": torch.SymInt,
            "SymBool": torch.SymBool,
            "Scalar": torch.SymFloat,
        }[out_type]

        def with_size_impl(x):
            # A new expression, so the op result is not replaced by x.size(0).
            n = x.shape[0] + 1
            return x * 2, {"SymInt": n, "SymBool": n > 3, "Scalar": n / 2}[out_type]

        name = f"with_{out_type.lower()}"
        with torch.library._scoped_library("mylib", "FRAGMENT") as lib:
            torch.library.define(
                f"mylib::{name}",
                f"(Tensor x) -> (Tensor, {out_type})",
                tags=torch.Tag.pt2_compliant_tag,
                lib=lib,
            )
            torch.library.impl(f"mylib::{name}", "cpu", with_size_impl, lib=lib)
            torch.library.register_fake(f"mylib::{name}", with_size_impl, lib=lib)
            op = getattr(torch.ops.mylib, name)

            class M(torch.nn.Module):
                def forward(self, x):
                    y, s = op(x)
                    return y + 1, s

            dynamic_shapes = ({0: Dim("n")},)
            self.check_graph(M(), (torch.randn(4),), dynamic_shapes=dynamic_shapes)
            # check_graph runs only the example size, so also check that the
            # loaded op keeps a symbolic result and compare at other sizes.
            ep = export(M(), (torch.randn(4),), dynamic_shapes=dynamic_shapes)
            buffer = io.BytesIO()
            save(ep, buffer)
            buffer.seek(0)
            loaded_ep = load(buffer)
            (node,) = loaded_ep.graph.find_nodes(op="call_function", target=op.default)
            self.assertIsInstance(node.meta["val"][1], result_cls)
            loaded = loaded_ep.module()
            for n in (2, 3):
                x = torch.randn(n)
                self.assertEqual(loaded(x), M()(x))

    def test_optional_tuple(self):
        with torch.library._scoped_library("mylib", "FRAGMENT") as lib:
            torch.library.define(
                "mylib::foo",
                "(Tensor a, Tensor b, Tensor? c) -> (Tensor, Tensor?)",
                tags=torch.Tag.pt2_compliant_tag,
                lib=lib,
            )

            @torch.library.impl("mylib::foo", "cpu", lib=lib)
            @torch.library.register_fake("mylib::foo")
            def foo_impl(a, b, c):
                res2 = None
                if c is not None:
                    res2 = c + a + b
                return a + b, res2

            class M(torch.nn.Module):
                def forward(self, a, b, c):
                    return torch.ops.mylib.foo(a, b, c)

            self.check_graph(M(), (torch.randn(3), torch.randn(3), torch.randn(3)))

    def test_list_of_int_and_float_lists_custom_op(self):
        # Example program: a custom op that takes List[List[int]] and
        # List[List[float]] arguments. Round-tripping it (export -> serialize ->
        # deserialize) exercises the serde nested-list path end to end: these
        # args must serialize as as_int_lists / as_float_lists, for both
        # non-empty and empty lists.
        with torch.library._scoped_library("mylib", "FRAGMENT") as lib:
            torch.library.define(
                "mylib::apply_groups",
                "(Tensor x, int[][] int_groups, float[][] float_groups) -> Tensor",
                tags=torch.Tag.pt2_compliant_tag,
                lib=lib,
            )

            @torch.library.impl("mylib::apply_groups", "cpu", lib=lib)
            @torch.library.register_fake("mylib::apply_groups")
            def apply_groups_impl(x, int_groups, float_groups):
                bias = sum(v for group in int_groups for v in group) + sum(
                    v for group in float_groups for v in group
                )
                return x + bias

            class NonEmpty(torch.nn.Module):
                def forward(self, x):
                    return torch.ops.mylib.apply_groups(
                        x, [[1, 2], [3, 4, 5]], [[1.5], [2.5, 3.5]]
                    )

            class Empty(torch.nn.Module):
                def forward(self, x):
                    return torch.ops.mylib.apply_groups(x, [], [])

            # The round-trips must succeed; before nested-list support was added,
            # serialization raised SerializeError on List[List[int/float]] args.
            self.check_graph(NonEmpty(), (torch.randn(3),))
            self.check_graph(Empty(), (torch.randn(3),))

            # Pin down the exact serialized argument kinds and values.
            def _serialized_op_args(mod):
                ep = torch.export.export(mod, (torch.randn(3),), strict=True)
                serialized = ExportedProgramSerializer().serialize(ep)
                nodes = [
                    n
                    for n in serialized.exported_program.graph_module.graph.nodes
                    if n.target and "apply_groups" in n.target
                ]
                self.assertEqual(len(nodes), 1)
                return {i.name: i.arg for i in nodes[0].inputs}

            args = _serialized_op_args(NonEmpty())
            self.assertEqual(args["int_groups"].type, "as_int_lists")
            self.assertEqual(args["int_groups"].as_int_lists, [[1, 2], [3, 4, 5]])
            self.assertEqual(args["float_groups"].type, "as_float_lists")
            self.assertEqual(args["float_groups"].as_float_lists, [[1.5], [2.5, 3.5]])

            empty_args = _serialized_op_args(Empty())
            self.assertEqual(empty_args["int_groups"].type, "as_int_lists")
            self.assertEqual(empty_args["int_groups"].as_int_lists, [])
            self.assertEqual(empty_args["float_groups"].type, "as_float_lists")
            self.assertEqual(empty_args["float_groups"].as_float_lists, [])

    def test_unbacked_bindings_serialize(self):
        from torch._export.utils import _get_shape_env_from_gm
        from torch.utils._sympy.symbol import prefix_str, symbol_is_type, SymT

        class M(torch.nn.Module):
            def forward(self, x, y):
                x += 2
                n = x.item()
                n = n * 2 + y.item()
                return n + 2

        inps = (
            torch.tensor(4),
            torch.tensor(5),
        )
        for _strict in [True, False]:
            ep = torch.export.export(M(), inps, strict=_strict).run_decompositions()

            # check bindings after deserialization
            buffer = io.BytesIO()
            save(ep, buffer)
            buffer.seek(0)
            loaded_ep = load(buffer)
            bound = set()
            for old_node, new_node in zip(ep.graph.nodes, loaded_ep.graph.nodes):
                self.assertEqual(
                    "unbacked_bindings" in old_node.meta,
                    "unbacked_bindings" in new_node.meta,
                )
                bound.update(new_node.meta.get("unbacked_bindings", {}))

            # check ShapeEnv counters
            shape_env = _get_shape_env_from_gm(loaded_ep.graph_module)
            next_index = shape_env.unbacked_symint_counter
            shape_env.unbacked_symint_counter += 1
            for symbol in bound:
                self.assertTrue(symbol_is_type(symbol, SymT.UNBACKED_INT))
                self.assertTrue(
                    int(str(symbol)[len(prefix_str[SymT.UNBACKED_INT]) :]) < next_index
                )

    def test_sym_bool_dynamic_shapes(self) -> None:
        class MyModule(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x, y):
                z = x[:, -((y.shape[0] >> 1) << 1) :, :]
                return z

        inputs = (torch.ones(4, 5, 10), torch.ones(3))
        dynamic_shapes = {"x": {}, "y": {0: Dim("seqlen", max=4)}}
        # Compile with dynamic_shapes set to get operator.neg/shifts involved
        self.check_graph(MyModule(), inputs, dynamic_shapes=dynamic_shapes)

    def test_auto_functionalize(self):
        with torch.library._scoped_library("mylib", "FRAGMENT") as lib:
            torch.library.define(
                "mylib::foo1",
                "(Tensor(a!) x, Tensor[] y, Tensor(b!) z, SymInt w, Tensor n) -> Tensor",
                tags=torch.Tag.pt2_compliant_tag,
                lib=lib,
            )
            torch.library.define(
                "mylib::foo2",
                "(Tensor(a!) x, Tensor[] y, Tensor(b!) z, SymInt w, Tensor n) -> (Tensor, Tensor)",
                tags=torch.Tag.pt2_compliant_tag,
                lib=lib,
            )
            torch.library.define(
                "mylib::foo3",
                "(Tensor(a!) x, Tensor[] y, Tensor(b!) z, SymInt w, Tensor n) -> ()",
                tags=torch.Tag.pt2_compliant_tag,
                lib=lib,
            )

            @torch.library.impl("mylib::foo1", "cpu", lib=lib)
            @torch.library.register_fake("mylib::foo1")
            def foo1_impl(x, y, z, w, n):
                x.add_(y[0] + w)
                z.add_(y[1] + n)
                return n + n

            @torch.library.impl("mylib::foo2", "cpu", lib=lib)
            @torch.library.register_fake("mylib::foo2")
            def foo2_impl(x, y, z, w, n):
                x.add_(y[0] + w)
                z.add_(y[1] + n)
                return (n + n, n * n)

            @torch.library.impl("mylib::foo3", "cpu", lib=lib)
            @torch.library.register_fake("mylib::foo3")
            def foo3_impl(x, y, z, w, n):
                x.add_(y[0] + w)
                z.add_(y[1] + n)
                return

            class M(torch.nn.Module):
                def forward(self, x, y, z, n):
                    n = torch.ops.mylib.foo1(x, y, z, 2, n)
                    torch.ops.mylib.foo3(x, y, z, 2, n)
                    return torch.ops.mylib.foo2(x, y, z, 2, n)

            x = torch.randn(3)
            y = (torch.randn(3), torch.randn(3))
            z = torch.randn(3)
            n = torch.randn(3)
            orig_args = (x, y, z, n)

            # TODO Auto_functionalize is not supported on pre_dispatch IR
            self.check_graph(M(), orig_args, use_pre_dispatch=False)

    def test_hoo_symint_input(self):
        class Mod(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, a, b, c):
                num = c.item()
                return torch.cond(
                    pred=torch.tensor([True]),
                    true_fn=lambda a, b: a + b + num,
                    false_fn=lambda a, b: a - b - num,
                    operands=(a, b),
                )

        inp = (torch.ones(3, 3), torch.ones(3, 3), torch.tensor(2))
        self.check_graph(Mod(), inp, use_pre_dispatch=False)

    def test_none_input(self):
        """
        Testing a backwards-compatibility breakage where old models do not have
        an input spec with the node name.
        """

        class M(torch.nn.Module):
            def forward(self, x, y, z):
                return x + z

        ep = torch.export.export(M(), (torch.ones(3, 3), None, torch.ones(3, 3)))

        serialized_program = ExportedProgramSerializer(None, 2).serialize(ep)
        serialized_program.exported_program.graph_module.signature.input_specs[1] = (
            schema.InputSpec.create(
                user_input=schema.UserInputSpec(
                    arg=schema.Argument.create(as_none=True)
                )
            )
        )
        ep = ExportedProgramDeserializer(None).deserialize(
            serialized_program.exported_program, {}, {}, {}
        )
        ep.graph_module.recompile()
        unflattened = torch.export.unflatten(ep)
        inp = (torch.rand(3, 3), None, torch.rand(3, 3))
        self.assertEqual(unflattened(*inp), M()(*inp))

    def test_multi_return(self) -> None:
        """
        Test multiple return from a single node (ex. layer_norm has 2 outputs)
        """

        class MyModule(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x, w, b):
                return torch.nn.functional.layer_norm(
                    x,
                    x.size()[1:],
                    weight=w,
                    bias=b,
                    eps=1e-5,
                )

        inputs = (
            torch.ones([512, 512], requires_grad=True),
            torch.ones([512]),
            torch.ones([512]),
        )
        self.check_graph(MyModule(), inputs)

    def test_basic(self) -> None:
        class MyModule(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x):
                x = x + x
                x = x * x
                x = x / x
                return x, x.clone()

        inputs = (torch.ones([512], requires_grad=True),)
        self.check_graph(MyModule(), inputs)

    def test_dynamic(self) -> None:
        class DynamicShapeSimpleModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, a, b, c) -> torch.Tensor:
                d = (torch.matmul(a, b) + c) / 2
                d_s0 = d.shape[0]
                d_s1 = d.shape[1]
                d_s3 = d_s0 * d_s1
                e = d.view(d_s3)
                return torch.cat([e, e])

        inputs = (torch.randn(2, 4), torch.randn(4, 7), torch.randn(2, 7))
        dim0_ac = torch.export.Dim("dim0_ac")
        dynamic_shapes = {"a": {0: dim0_ac}, "b": None, "c": {0: dim0_ac}}
        self.check_graph(DynamicShapeSimpleModel(), inputs, dynamic_shapes)

    def test_sym_bool(self):
        class Module(torch.nn.Module):
            def forward(self, x, y):
                assert x.size(0) in y  # noqa: S101
                return x + y

        f = Module()
        self.check_graph(f, (torch.ones(1), torch.ones(3)))

    def test_sym_bool_output_spec(self):
        # A SymBool returned as a graph output is recorded as a SymBoolArgument in
        # the output spec, which exercises (de)serialize_argument_spec. Before the
        # SymBoolArgument branch was added there, this raised AssertionError("TODO").
        class Module(torch.nn.Module):
            def forward(self, x):
                return x + 1, x.shape[0] > 4

        dim0 = torch.export.Dim("dim0")
        self.check_graph(
            Module(),
            (torch.ones(6),),
            dynamic_shapes={"x": {0: dim0}},
        )

    def test_sym_bool_torch_check_equal(self):
        class Module(torch.nn.Module):
            def forward(self, x):
                y = x.nonzero()
                z = y.size(0)
                torch._check(z == 2)
                return y

        self.check_graph(Module(), (torch.Tensor([1, 0, 1, 0]),))

    def test_sym_int_torch_check_equal(self):
        class Module(torch.nn.Module):
            def forward(self, x):
                y = x.nonzero()
                z = y.size(0)
                torch._check(z % 3 == 0)
                torch._check(z == 3)
                return y

        self.check_graph(Module(), (torch.Tensor([1, 0, 1, 0, 1, 0]),))

    def test_shape(self):
        class Foo(torch.nn.Module):
            def forward(self, x):
                z, y = x.size()
                return z + y + x[0], z

        inputs = (torch.ones(2, 3),)
        dim0_x, dim1_x = torch.export.dims("dim0_x", "dim1_x")
        dynamic_shapes = {"x": (dim0_x, dim1_x)}
        self.check_graph(Foo(), inputs, dynamic_shapes)

    def test_module(self):
        class M(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.linear1 = torch.nn.Linear(3, 3)
                self.relu = torch.nn.ReLU()
                self.linear2 = torch.nn.Linear(3, 5)

            def forward(self, x):
                x = self.linear1(x)
                x = self.linear1(x)
                x = torch.nn.functional.relu(x)
                x = self.linear2(x)
                return x

        inputs = (torch.randn(3, 3),)
        self.check_graph(M(), inputs)

    def test_module_meta(self):
        class M(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.p = torch.nn.Parameter(torch.ones(3, 3))

            def forward(self, x):
                return self.p + x

        with torch.device("meta"):
            mod = M()

        inputs = (torch.randn(3, 3, device="meta"),)
        self.check_graph(mod, inputs)

    def test_pytree_namedtuple(self):
        N1 = namedtuple("N1", ["a", "b"])

        class N2(NamedTuple):
            a: torch.Tensor
            b: torch.Tensor

        class M(torch.nn.Module):
            def forward(self, x, y):
                return N2(x.a + y.a, x.b * y.b)

        pytree._register_namedtuple(
            N1,
            serialized_type_name="test.export.test_serialize.test_pytree_namedtuple.N1",
        )
        pytree._register_namedtuple(
            N2,
            serialized_type_name="test.export.test_serialize.test_pytree_namedtuple.N2",
        )

        inp = (N1(torch.randn(3), torch.randn(3)), N1(torch.randn(3), torch.randn(3)))
        ep = torch.export.export(M(), inp)
        ep.example_inputs = None  # Can't pickle the input since the namedtuple class is not at a global namespace
        serialized = ExportedProgramSerializer().serialize(ep)
        self.assertEqual(
            len(serialized.exported_program.graph_module.treespec_namedtuple_fields), 2
        )
        deserialized = ExportedProgramDeserializer().deserialize(
            serialized.exported_program,
            serialized.state_dict,
            serialized.constants,
        )
        self.assertTrue("treespec_namedtuple_fields" in deserialized.graph_module.meta)
        self.assertEqual(
            deserialized.graph_module.meta["treespec_namedtuple_fields"],
            {
                "test.export.test_serialize.test_pytree_namedtuple.N1": ["a", "b"],
                "test.export.test_serialize.test_pytree_namedtuple.N2": ["a", "b"],
            },
        )

        unlifted = deserialized.module()
        self.assertTrue("treespec_namedtuple_fields" in unlifted.meta)
        self.assertEqual(len(unlifted.meta["treespec_namedtuple_fields"]), 2)

        unflattened = unflatten(deserialized)
        self.assertTrue("treespec_namedtuple_fields" in unflattened.meta)
        self.assertEqual(len(unflattened.meta["treespec_namedtuple_fields"]), 2)

    def test_cond(self):
        from functorch.experimental.control_flow import cond

        inputs = torch.ones(4, 3), torch.zeros(4, 3)

        class M(torch.nn.Module):
            def forward(self, x, y):
                def t(x, y):
                    return x + y

                def f(x, y):
                    return x - y

                return cond(x[0][0] > 4, t, f, [x, y])

        self.check_graph(M(), inputs)

    def test_sym_float(self):
        class M(torch.nn.Module):
            def forward(self, x):
                b = x.item()
                return b * 0.1

        self.check_graph(M(), (torch.tensor(1.0),))

    def test_arg_from(self):
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("compress_weight", torch.ones((10, 10)))
                self.register_buffer("compress_bias", torch.ones(10))

            def forward(self) -> None:
                if self.compress_weight is None or self.compress_bias is None:
                    return
                torch.nn.init.kaiming_uniform_(self.compress_weight, a=math.sqrt(5))
                fan_in, _ = torch.nn.init._calculate_fan_in_and_fan_out(
                    self.compress_weight
                )
                bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
                torch.nn.init.uniform_(self.compress_bias, -bound, bound)

        with torch.no_grad():
            self.check_graph(M(), ())

    def test_map(self):
        from functorch.experimental import control_flow

        def f(x, y):
            return x + y

        class Module(torch.nn.Module):
            def forward(self, xs, y):
                return control_flow.map(f, xs, y)

        g = Module()
        inputs = (torch.ones(3, 2, 2), torch.ones(2))
        self.check_graph(g, inputs, _check_meta=False)

    def test_positional_argument_with_default_value(self):
        class MyLinear(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.weight = torch.randn(10, 10)
                self.bias = torch.randn(10)

            def forward(self, x):
                # bias has an default value here but it should be preserved
                # as a positional argument.
                return torch.ops.aten.linear.default(x, self.weight, self.bias)

        self.check_graph(MyLinear(), (torch.randn(10, 10),))

    def test_tensor_tensor_list(self):
        with torch.library._scoped_library("_export", "FRAGMENT") as lib:
            lib.define(
                "_test_tensor_tensor_list_output(Tensor x, Tensor y) -> (Tensor, Tensor[])",
                tags=torch.Tag.pt2_compliant_tag,
            )

            def _test_tensor_tensor_list_output(x, y):
                return y, [x]

            lib.impl(
                "_test_tensor_tensor_list_output",
                _test_tensor_tensor_list_output,
                "CPU",
            )
            lib.impl(
                "_test_tensor_tensor_list_output",
                _test_tensor_tensor_list_output,
                "Meta",
            )

            class M(torch.nn.Module):
                def forward(self, x, y):
                    a, b = torch.ops._export._test_tensor_tensor_list_output.default(
                        x, y
                    )
                    return a + b[0]

            self.check_graph(M(), (torch.rand(3, 2), torch.rand(3, 2)))

    def test_list_of_optional_tensors(self) -> None:
        class MyModule(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x, y, z):
                indices = [None, None, torch.tensor([1, 3, 5, 7])]
                indexed = torch.ops.aten.index.Tensor(x + y, indices)
                return indexed + z

        inputs = (torch.rand(8, 8, 8), torch.rand(8, 8, 8), torch.rand(8, 8, 4))
        self.check_graph(MyModule(), inputs)

    def test_sym_ite(self):
        class Foo(torch.nn.Module):
            def forward(self, x):
                b = x.shape[0] == 5
                ret = torch.sym_ite(b, x.shape[0], x.shape[1])
                return ret

        dynamic_shapes = {"x": {0: Dim("dim0"), 1: Dim("dim1")}}
        self.check_graph(Foo(), (torch.ones(4, 5),), dynamic_shapes=dynamic_shapes)

    def test_multiple_getitem(self):
        class M(torch.nn.Module):
            def forward(self, x):
                a, b = torch.topk(x, 2)
                a = a * 2
                return a, b

        ep = torch.export.export(M(), (torch.ones(3),), strict=True)

        # insert another getitem node
        for node in ep.graph.nodes:
            if node.op == "call_function" and node.target == torch.ops.aten.mul.Tensor:
                getitem_0 = node.args[0]
                with ep.graph.inserting_before(getitem_0):
                    getitem_copy = ep.graph.node_copy(getitem_0)
                    mul_node = ep.graph.call_function(
                        torch.ops.aten.mul.Tensor, (getitem_copy, 2)
                    )
                    mul_node.meta = copy.copy(getitem_copy.meta)
                    node.args = (getitem_0, mul_node)

        deserialized_ep = deserialize(serialize(ep))

        inp = (torch.randn(3),)
        orig_res = ep.module()(*inp)
        res = deserialized_ep.module()(*inp)
        self.assertTrue(torch.allclose(orig_res[0], res[0]))
        self.assertTrue(torch.allclose(orig_res[1], res[1]))

        # The deserialized graph should have deduped getitem calls
        self.assertExpectedInline(
            deserialized_ep.graph_module.code.strip("\n"),
            """\
def forward(self, x):
    topk = torch.ops.aten.topk.default(x, 2);  x = None
    getitem = topk[0]
    getitem_1 = topk[1];  topk = None
    mul_tensor = torch.ops.aten.mul.Tensor(getitem, 2)
    mul = torch.ops.aten.mul.Tensor(getitem, mul_tensor);  getitem = mul_tensor = None
    return (mul, getitem_1)
    """,
        )

    @parametrize(
        "name,case",
        get_filtered_export_db_tests(),
        name_fn=lambda name, case: f"case_{name}",
    )
    def test_exportdb_supported(self, name: str, case: ExportCase) -> None:
        model = case.model
        _check_meta = "map" not in name
        with torch._export.config.patch(use_new_tracer_experimental=True):
            self.check_graph(model, case.example_args, _check_meta=_check_meta)

    def test_constraints(self):
        class Module(torch.nn.Module):
            def forward(self, x, y):
                n = x.item()
                torch._check(n >= 0)
                return y.sum() + torch.ones(n, 5).sum()

        f = Module()
        self.check_graph(f, (torch.tensor(3), torch.randn(4, 5)))

    def test_get_attr(self) -> None:
        class Module(torch.nn.Module):
            def forward(self, x):
                return x + torch.tensor(3)

        f = Module()
        self.check_graph(f, (torch.tensor(3),))

    def test_get_attr_list(self) -> None:
        class Module(torch.nn.Module):
            def forward(self, x):
                return torch.cat([x, torch.tensor([1, 1])])

        f = Module()
        self.check_graph(f, (torch.tensor([1, 1]),))

    def test_custom_obj_tuple_out(self):
        class MyModule(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.attr = torch.classes._TorchScriptTesting._Foo(10, 20)

            def forward(self, x):
                a = torch.ops._TorchScriptTesting.takes_foo_tuple_return(self.attr, x)
                y = a[0] + a[1]
                b = torch.ops._TorchScriptTesting.takes_foo(self.attr, y)
                return x + b

        m = MyModule()
        inputs = (torch.ones(2, 3),)
        self.check_graph(m, inputs, strict=False)

    def test_custom_obj(self):
        class MyModule(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.attr = torch.classes._TorchScriptTesting._Foo(10, 20)

            def forward(self, x):
                a = torch.ops._TorchScriptTesting.takes_foo(self.attr, x)
                b = torch.ops._TorchScriptTesting.takes_foo(self.attr, a)
                return x + b

        m = MyModule()
        inputs = (torch.ones(2, 3),)
        self.check_graph(m, inputs, strict=False)

    def test_custom_obj_list_out(self):
        class MyModule(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.attr = torch.classes._TorchScriptTesting._Foo(10, 20)

            def forward(self, x):
                a = torch.ops._TorchScriptTesting.takes_foo_list_return(self.attr, x)
                y = a[0] + a[1] + a[2]
                b = torch.ops._TorchScriptTesting.takes_foo(self.attr, y)
                return x + b

        m = MyModule()
        inputs = (torch.ones(2, 3),)
        self.check_graph(m, inputs, strict=False)

    def test_export_no_inputs(self):
        class M(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.p = torch.ones(3, 3)

            def forward(self):
                return self.p * self.p

        ep = torch.export.export(M(), (), strict=True)
        ep._example_inputs = None
        roundtrip_ep = deserialize(serialize(ep))
        self.assertTrue(torch.allclose(ep.module()(), roundtrip_ep.module()()))

    def test_serialize_dtypes(self):
        for dtype in [
            torch.float8_e5m2,
            torch.float8_e4m3fn,
            torch.float8_e8m0fnu,
            torch.uint32,
            torch.uint64,
        ]:

            class MyModule(torch.nn.Module):
                def forward(self, x):
                    return x.to(dtype)

            m = MyModule()
            inputs = (torch.ones(2, 3),)
            self.check_graph(m, inputs, strict=False)

    def test_forward_compatibility(self):
        self.assertEqual(
            schema.TensorArgument(
                name="x",
            ),
            _dict_to_dataclass(
                schema.TensorArgument,
                {
                    "shiny_new_field": "hello world",
                    "name": "x",
                },
            ),
        )

    def test_opaque_value_type_constant(self):
        opaque_type_name = get_opaque_type_name(_OpaqueConfig)
        with torch.library._scoped_library("test_opaque_val", "FRAGMENT") as lib:
            lib.define(
                f"scale(Tensor x, {opaque_type_name} config) -> Tensor",
                tags=torch.Tag.pt2_compliant_tag,
            )

            @torch.library.impl(lib, "scale", "CompositeExplicitAutograd")
            def scale_impl(x, config):
                return x * config.scale

            @torch.library.register_fake("test_opaque_val::scale")
            def scale_fake(x, config):
                return torch.empty_like(x)

            class M(torch.nn.Module):
                def __init__(self, config):
                    super().__init__()
                    self.config = config

                def forward(self, x):
                    return torch.ops.test_opaque_val.scale(x, self.config)

            self.check_graph(M(_OpaqueConfig(scale=3)), (torch.randn(4),), strict=False)

    def test_opaque_reference_type_constant(self):
        opaque_type_name = get_opaque_type_name(_OpaqueEngine)
        with torch.library._scoped_library("test_opaque_ref", "FRAGMENT") as lib:
            lib.define(
                f"transform(Tensor x, {opaque_type_name} engine) -> Tensor",
                tags=torch.Tag.pt2_compliant_tag,
            )

            @torch.library.impl(lib, "transform", "CompositeExplicitAutograd")
            def transform_impl(x, engine):
                return x * engine.multiplier

            @torch.library.register_fake("test_opaque_ref::transform")
            def transform_fake(x, engine):
                return torch.empty_like(x)

            class M(torch.nn.Module):
                def __init__(self, engine):
                    super().__init__()
                    self.engine = engine

                def forward(self, x):
                    return torch.ops.test_opaque_ref.transform(x, self.engine)

            self.check_graph(
                M(_OpaqueEngine(multiplier=5)), (torch.randn(4),), strict=False
            )


instantiate_parametrized_tests(TestDeserialize)


@unittest.skipIf(not torchdynamo.is_dynamo_supported(), "dynamo doesn't support")
class TestDeserializeSymExpr(TestCase):
    def _deserializer(
        self, symbol_name_to_range: dict[str, ValueRanges] | None = None
    ) -> GraphModuleDeserializer:
        # The state deserialize() sets up before it parses any expression.
        deserializer = GraphModuleDeserializer()
        deserializer.shape_env = ShapeEnv()
        deserializer.sympy_functions = {}
        deserializer.symbol_name_to_symbol = {}
        deserializer.symbol_name_to_range = symbol_name_to_range or {}
        deserializer.unbacked_symbols = set()
        return deserializer

    def test_parses_the_string_once(self) -> None:
        deserializer = self._deserializer()
        expr_str = " + ".join(f"s{i}" for i in range(64))

        with patch.object(sympy, "sympify", wraps=sympy.sympify) as sympify:
            expr = deserializer._parse_sym_expr(expr_str)

        # Sub-expressions are already sympy objects; parsing them again would
        # copy the whole symbol table once per node.
        self.assertEqual(sympify.call_count, 1)
        self.assertEqual(len(expr.free_symbols), 64)
        self.assertEqual(len(deserializer.symbol_name_to_symbol), 65)

    def test_processes_nested_subexpressions(self) -> None:
        deserializer = self._deserializer(
            {"s0": ValueRanges(2, 8), "u0": ValueRanges(0, 16)}
        )

        deserializer._parse_sym_expr("Max(s0, 2*u0 + 1)")

        symbols = deserializer.symbol_name_to_symbol
        s0, u0 = symbols["s0"], symbols["u0"]
        self.assertIn("2*u0", symbols)
        self.assertIn("2*u0 + 1", symbols)
        self.assertEqual(deserializer.unbacked_symbols, {u0})
        self.assertEqual(deserializer.shape_env.var_to_range[s0], ValueRanges(2, 8))
        self.assertEqual(deserializer.shape_env.var_to_range[u0], ValueRanges(0, 16))

    def test_hint_applies_to_the_parsed_symbol(self) -> None:
        deserializer = self._deserializer()

        s3 = deserializer._parse_sym_expr("s3", hint=7)

        self.assertEqual(deserializer.shape_env.backed_var_to_val[s3], 7)


class TestSchemaVersioning(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_error(self):
        class Module(torch.nn.Module):
            def forward(self, x):
                return x + x

        f = Module()
        ep = export(f, (torch.randn(1, 3),), strict=True)

        serialized_program = ExportedProgramSerializer().serialize(ep)
        serialized_program.exported_program.schema_version.major = -1
        with self.assertRaisesRegex(
            SerializeError, r"Serialized schema version .* does not match our current"
        ):
            ExportedProgramDeserializer().deserialize(
                serialized_program.exported_program,
                serialized_program.state_dict,
                serialized_program.constants,
                serialized_program.example_inputs,
            )


# We didn't set up kwargs input yet
unittest.expectedFailure(TestDeserialize.test_exportdb_supported_case_fn_with_kwargs)


class _EmptyAutocastInNoGrad(torch.nn.Module):
    def forward(self, x):
        with torch.no_grad():
            y = x * 2
            with torch.autocast("cpu", dtype=torch.bfloat16):
                pass
        return y


class _StepCounter(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("steps", torch.zeros(()))

    def forward(self, x):
        with torch.no_grad():
            self.steps.add_(1)
        return x * 2


class _EmptyCond(torch.nn.Module):
    def forward(self, x):
        torch.cond(x.sum() > 0, lambda x: (), lambda x: (), (x,))
        return x * 2


@unittest.skipIf(not torchdynamo.is_dynamo_supported(), "dynamo doesn't support")
class TestSaveLoad(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_save_buffer(self):
        inp = (torch.tensor([0.1, 0.1]),)

        class Module(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.linear = torch.nn.Linear(2, 2)

            def forward(self, x):
                x = x + 1
                y = x.t()
                y = y.relu()
                y = self.linear(y)
                return y

        ep = export(Module(), inp, strict=True)

        buffer = io.BytesIO()
        save(ep, buffer)
        buffer.seek(0)
        loaded_ep = load(buffer)

        self.assertTrue(torch.allclose(ep.module()(*inp), loaded_ep.module()(*inp)))

    def test_load_namedtuple_output_whose_class_changed(self):
        class Out(NamedTuple):
            loss: torch.Tensor
            logits: torch.Tensor

        @dataclass
        class DataOut:
            loss: torch.Tensor
            logits: torch.Tensor

        class M(torch.nn.Module):
            def forward(self, x):
                return Out(x.sum(), x * 2)

        name = "test.export.test_serialize.test_load_namedtuple_output.Out"
        pytree._register_namedtuple(Out, serialized_type_name=name)
        artifact = serialize(export(M(), (torch.ones(2),)))
        pytree._deregister_pytree_node(Out)

        torch.export.register_dataclass(DataOut, serialized_type_name=name)
        self.addCleanup(pytree._deregister_pytree_node, DataOut)
        with self.assertRaisesRegex(TypeError, "not a namedtuple class"):
            deserialize(artifact)

        # The recovery the message names.
        pytree._register_namedtuple(Out, serialized_type_name=name)
        self.addCleanup(pytree._deregister_pytree_node, Out)
        self.assertIsInstance(deserialize(artifact).module()(torch.ones(2)), Out)

    @parametrize(
        "module_cls",
        [_EmptyAutocastInNoGrad, _StepCounter, _EmptyCond],
        name_fn=lambda cls: cls.__name__.lstrip("_"),
    )
    def test_save_load_region_without_outputs(self, module_cls):
        def has_region_without_outputs(ep):
            return any(
                isinstance(node.target, torch._ops.HigherOrderOperator)
                and node.meta.get("val") == ()
                for gm in ep.graph_module.modules()
                if isinstance(gm, torch.fx.GraphModule)
                for node in gm.graph.nodes
            )

        m = module_cls()
        x = torch.randn(4, 4)
        ep = export(m, (x,))
        self.assertTrue(has_region_without_outputs(ep))
        buffer = io.BytesIO()
        save(ep, buffer)
        buffer.seek(0)
        loaded_ep = load(buffer)
        self.assertTrue(has_region_without_outputs(loaded_ep))
        loaded = loaded_ep.module()
        self.assertEqual(loaded(x), m(x))
        self.assertEqual(loaded.state_dict(), m.state_dict())
        save(loaded_ep, io.BytesIO())

    def test_save_load_symbolic_bool_results_of_regions(self):
        class M(torch.nn.Module):
            def forward(self, x):
                with torch.no_grad():
                    alone = x.shape[0] > 2
                with torch.no_grad():
                    y, with_tensor = x + 1, x.shape[0] > 3
                return y, alone, with_tensor

        def regions(ep):
            return [
                [isinstance(v, torch.SymBool) for v in node.meta["val"]]
                for node in ep.graph.nodes
                if isinstance(node.target, torch._ops.HigherOrderOperator)
            ]

        ep = export(M(), (torch.randn(4),), dynamic_shapes=({0: Dim("n")},))
        # Load reads a bool alone and a bool next to a tensor differently, so
        # export must keep the 2 regions apart.
        self.assertEqual(regions(ep), [[True], [False, True]])
        buffer = io.BytesIO()
        save(ep, buffer)
        buffer.seek(0)
        loaded_ep = load(buffer)
        self.assertEqual(regions(loaded_ep), [[True], [False, True]])
        loaded = loaded_ep.module()
        # At size 3 the 2 bools differ, so a swap is caught.
        for n in (2, 3, 4):
            x = torch.randn(n)
            self.assertEqual(loaded(x), M()(x))
        save(loaded_ep, io.BytesIO())

    def test_deserialize_torch_artifact_dict(self):
        data = {"key": torch.tensor([1, 2, 3])}
        buf = io.BytesIO()
        torch.save(data, buf)
        serialized = buf.getvalue()
        result = deserialize_torch_artifact(serialized)

        self.assertIsInstance(result, dict)
        self.assertTrue(torch.equal(result["key"], torch.tensor([1, 2, 3])))

    @unittest.skipIf(IS_WINDOWS, "Cannot modify file in windows")
    def test_save_file(self):
        class Foo(torch.nn.Module):
            def forward(self, x):
                return x * x

        f = Foo()

        inp = (torch.randn(2, 2),)
        ep = export(f, inp, strict=True)

        with tempfile.NamedTemporaryFile(suffix=".pt2") as f:
            save(ep, f.name)
            f.seek(0)
            loaded_ep = load(f.name)

        self.assertTrue(torch.allclose(ep.module()(*inp), loaded_ep.module()(*inp)))

    def test_save_path(self):
        class Foo(torch.nn.Module):
            def forward(self, x, y):
                return x + y

        f = Foo()

        inp = (torch.tensor([6]), torch.tensor([7]))
        ep = export(f, inp, strict=True)

        with TemporaryFileName(suffix=".pt2") as fname:
            path = Path(fname)
            save(ep, path)
            loaded_ep = load(path)

        self.assertTrue(torch.allclose(ep.module()(*inp), loaded_ep.module()(*inp)))

    def test_save_extra(self):
        inp = (torch.tensor([0.1, 0.1]),)

        class Foo(torch.nn.Module):
            def forward(self, x):
                return x * x + x

        f = Foo()

        ep = export(f, inp, strict=True)

        buffer = io.BytesIO()
        save(ep, buffer, extra_files={"extra.txt": "moo"})
        buffer.seek(0)
        extra_files = {"extra.txt": ""}
        loaded_ep = load(buffer, extra_files=extra_files)

        self.assertTrue(torch.allclose(ep.module()(*inp), loaded_ep.module()(*inp)))
        self.assertEqual(extra_files["extra.txt"], "moo")

    @unittest.skipIf(
        IS_FBCODE or IS_MACOS or IS_WINDOWS, "The file path is different in fbcode CI"
    )
    def test_version_error(self):
        class Foo(torch.nn.Module):
            def forward(self, x):
                return x + x

        f = Foo()

        ep = export(f, (torch.randn(1, 3),), strict=True)

        with self.assertRaisesRegex(
            ValueError, r"Saved archive version -1 does not match our current"
        ):
            with tempfile.NamedTemporaryFile(suffix=".pt2") as f:
                save(ep, f.name)
                f.seek(0)
                file_prefix = f.name.split("/")[2].split(".")[0]

                # Create a new file and copy things over, but modify the
                # archive version
                with tempfile.NamedTemporaryFile(suffix=".pt2") as fnew:
                    with zipfile.ZipFile(f, "r") as zin:
                        with zipfile.ZipFile(fnew, "w") as zout:
                            for item in zin.infolist():
                                if (
                                    item.filename
                                    != f"{file_prefix}/{ARCHIVE_VERSION_PATH}"
                                ):
                                    zout.writestr(item, zin.read(item.filename))
                            zout.writestr(f"{file_prefix}/{ARCHIVE_VERSION_PATH}", "-1")

                    f.seek(0)
                    load(fnew.name)

    def test_save_constants(self):
        class Foo(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.a = torch.tensor(3)

            def forward(self, x):
                list_tensor = [torch.tensor(3), torch.tensor(4)]
                return x + self.a + list_tensor[0] + list_tensor[1]

        ep = export(Foo(), (torch.tensor(1),), strict=True)
        buffer = io.BytesIO()
        save(ep, buffer)
        buffer.seek(0)
        loaded_ep = load(buffer)
        inp = (torch.tensor(1),)
        self.assertTrue(torch.allclose(ep.module()(*inp), loaded_ep.module()(*inp)))

    def test_save_load_with_multiple_empty_tensors(self) -> None:
        # Test scenario where models have multiple empty tensors
        # but with different data types.
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer(
                    "int_buffer",
                    torch.zeros([0], dtype=torch.uint8),
                )
                self.register_buffer(
                    "int_buffer2",
                    torch.zeros([0], dtype=torch.uint8),
                )
                self.register_buffer(
                    "float_buffer",
                    torch.zeros([0], dtype=torch.float32),
                )

            def forward(self, t: torch.Tensor) -> torch.Tensor:
                return t + self.int_buffer + self.float_buffer + self.int_buffer2

        m = M()
        inp = torch.rand([0])

        ep = torch.export.export(m, (inp,))

        buffer = io.BytesIO()
        torch.export.save(ep, buffer)
        model_bytes = buffer.getvalue()

        # First two buffers are duplicates, but not the third one.
        # So in the serialized model, there will be two physical tensors.
        self.assertTrue(b"weight_0" in model_bytes)
        self.assertTrue(b"weight_1" in model_bytes)
        self.assertFalse(b"weight_2" in model_bytes)

        buffer = io.BytesIO(model_bytes)
        buffer.seek(0)
        dep = torch.export.load(buffer)
        unf = torch.export.unflatten(dep)
        self.assertEqual(unf.int_buffer.dtype, torch.uint8)
        self.assertEqual(unf.int_buffer2.dtype, torch.uint8)
        self.assertEqual(unf.float_buffer.dtype, torch.float32)

    def test_save_load_multiple_dtypes(self) -> None:
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.p_f32 = torch.nn.Parameter(torch.randn(4, 4, dtype=torch.float32))
                self.p_f16 = torch.nn.Parameter(
                    torch.randn(4, 4, dtype=torch.float16), requires_grad=False
                )
                self.register_buffer("b_i8", torch.ones(4, 4, dtype=torch.int8))
                self.register_buffer("b_f64", torch.randn(4, 4, dtype=torch.float64))

            def forward(self, x):
                return (
                    x
                    + self.p_f32
                    + self.p_f16.float()
                    + self.b_i8.float()
                    + self.b_f64.float()
                )

        m = M()
        inp = (torch.randn(4, 4),)
        ep = torch.export.export(m, inp)
        buffer = io.BytesIO()
        save(ep, buffer)
        buffer.seek(0)
        loaded_ep = load(buffer)
        self.assertEqual(m(*inp), loaded_ep.module()(*inp))

        unf = unflatten(loaded_ep)
        self.assertEqual(unf.p_f32.dtype, torch.float32)
        self.assertEqual(unf.p_f16.dtype, torch.float16)
        self.assertEqual(unf.b_i8.dtype, torch.int8)
        self.assertEqual(unf.b_f64.dtype, torch.float64)

    def test_save_load_requires_grad_preserved(self) -> None:
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w = torch.nn.Parameter(torch.randn(8, 8))
                self.frozen = torch.nn.Parameter(torch.randn(8, 8), requires_grad=False)
                self.register_buffer("buf", torch.randn(8, 8))

            def forward(self, x):
                return x @ self.w + self.frozen + self.buf

        m = M()
        inp = (torch.randn(1, 8),)
        ep = torch.export.export(m, inp)
        buffer = io.BytesIO()
        save(ep, buffer)
        buffer.seek(0)
        loaded_ep = load(buffer)
        self.assertEqual(m(*inp), loaded_ep.module()(*inp))

        loaded_sd = loaded_ep.state_dict
        self.assertTrue(loaded_sd["w"].requires_grad)
        self.assertFalse(loaded_sd["frozen"].requires_grad)
        self.assertFalse(loaded_sd["buf"].requires_grad)

    def test_save_load_large_tensor(self) -> None:
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(1024, 1024)

            def forward(self, x):
                return self.linear(x)

        m = M()
        inp = (torch.randn(1, 1024),)
        ep = torch.export.export(m, inp)
        buffer = io.BytesIO()
        save(ep, buffer)
        buffer.seek(0)
        loaded_ep = load(buffer)
        self.assertEqual(m(*inp), loaded_ep.module()(*inp))

    def test_from_node_metadata_serialization(self):
        """Test that from_node metadata is properly serialized and deserialized."""

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv_layer = torch.nn.Conv2d(
                    in_channels=1, out_channels=64, kernel_size=3, padding=1
                )

            def forward(self, x):
                return self.conv_layer(x)

        m = Model()
        inputs = (torch.randn(1, 1, 32, 32),)

        ep = export(m, inputs, strict=True)
        reexported_ep = export(
            ep.module(), inputs, strict=True
        )  # for generating more complex from_node metadata
        serialized = serialize(reexported_ep)
        reexported_ep_loaded = deserialize(serialized)

        # Verify that node names and from_node metadata are preserved after serialization/deserialization
        self.assertEqual(
            len(list(reexported_ep.graph_module.graph.nodes)),
            len(list(reexported_ep_loaded.graph_module.graph.nodes)),
        )
        for node, node_loaded in zip(
            reexported_ep.graph_module.graph.nodes,
            reexported_ep_loaded.graph_module.graph.nodes,
        ):
            # Verify node name consistency
            self.assertEqual(node.name, node_loaded.name)
            self.assertEqual(node.op, node_loaded.op)
            self.assertEqual(node.target, node_loaded.target)

            if node.op not in {"placeholder", "output"}:
                from_node_orig = node.meta.get("from_node")
                from_node_loaded = node_loaded.meta.get("from_node")

                if from_node_orig is None:
                    self.assertIsNone(from_node_loaded)
                else:
                    self.assertIsNotNone(from_node_loaded)
                    self.assertEqual(len(from_node_orig), len(from_node_loaded))
                    for node_source_orig, node_source_loaded in zip(
                        from_node_orig, from_node_loaded
                    ):
                        self.assertEqual(
                            node_source_orig.to_dict(), node_source_loaded.to_dict()
                        )


instantiate_parametrized_tests(TestSaveLoad)


@unittest.skipIf(not torchdynamo.is_dynamo_supported(), "dynamo doesn't support")
@unittest.skipIf(IS_MACOS, "non-portable load_library call used in test")
class TestSerializeCustomClass(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def setUp(self):
        super().setUp()
        init_torchbind_implementations()

    def test_custom_class(self):
        custom_obj = torch.classes._TorchScriptTesting._PickleTester([3, 4])

        class Foo(torch.nn.Module):
            def forward(self, x):
                return x + x

        f = Foo()

        inputs = (torch.zeros(4, 4),)
        ep = export(f, inputs, strict=True)

        # Replace one of the values with an instance of our custom class
        for node in ep.graph.nodes:
            if node.op == "call_function" and node.target == torch.ops.aten.add.Tensor:
                with ep.graph.inserting_before(node):
                    custom_node = ep.graph.call_function(
                        torch.ops._TorchScriptTesting.take_an_instance.default,
                        (custom_obj,),
                    )
                    custom_node.meta["val"] = torch.ones(4, 4)
                    custom_node.meta["torch_fn"] = (
                        "take_an_instance",
                        "take_an_instance",
                    )
                    arg0, _ = node.args
                    node.args = (arg0, custom_node)

        serialized_vals = serialize(ep)

        ep_str = serialized_vals.exported_program.decode("utf-8")
        if "class_fqn" not in ep_str:
            raise AssertionError("'class_fqn' not found in serialized output")
        if custom_obj._type().qualified_name() not in ep_str:
            raise AssertionError(
                f"'{custom_obj._type().qualified_name()}' not found in serialized output"
            )

        deserialized_ep = deserialize(serialized_vals)

        for node in deserialized_ep.graph.nodes:
            if (
                node.op == "call_function"
                and node.target
                == torch.ops._TorchScriptTesting.take_an_instance.default
            ):
                arg = node.args[0]
                self.assertTrue(isinstance(arg, torch._C.ScriptObject))
                self.assertEqual(arg._type(), custom_obj._type())
                self.assertEqual(arg.__getstate__(), custom_obj.__getstate__())
                self.assertEqual(arg.top(), 7)

    def test_custom_class_containing_fake_tensor(self):
        class Foo(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.custom_obj = torch.classes._TorchScriptTesting._ContainsTensor(
                    torch.rand(2, 3)
                )

            def forward(self, x):
                return x + self.custom_obj.get()

        with FakeTensorMode():
            f = Foo()

        inputs = (torch.zeros(2, 3),)
        with enable_torchbind_tracing():
            ep = export(f, inputs, strict=False)

        serialized_vals = serialize(ep)
        ep = deserialize(serialized_vals)
        self.assertTrue(is_fake_tensor(ep.constants["custom_obj"].get()))

    def test_custom_class_input_to_function(self):
        class Foo(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.attr = torch.classes._TorchScriptTesting._Foo(10, 20)

            def forward(self, x):
                return x + torch.ops._TorchScriptTesting.takes_foo(self.attr, x)

        with FakeTensorMode():
            f = Foo()

        inputs = (torch.zeros(2, 3),)
        with enable_torchbind_tracing():
            ep = export(f, inputs, strict=False)

        serialized_vals = serialize(ep)
        ep = deserialize(serialized_vals)
        self.assertExpectedInline(
            str(ep.graph_module.code).strip(),
            """\
def forward(self, obj_attr, x):
    takes_foo = torch.ops._TorchScriptTesting.takes_foo.default(obj_attr, x);  obj_attr = None
    add = torch.ops.aten.add.Tensor(x, takes_foo);  x = takes_foo = None
    return (add,)""",
        )
        self.assertTrue(isinstance(ep.constants["attr"], torch.ScriptObject))
        gm = ep.module()
        self.assertExpectedInline(
            str(gm.code).strip(),
            """\
def forward(self, x):
    x, = fx_pytree.tree_flatten_spec(([x], {}), self._in_spec)
    attr = self.attr
    _guards_fn = self._guards_fn(x);  _guards_fn = None
    takes_foo = torch.ops._TorchScriptTesting.takes_foo.default(attr, x);  attr = None
    add = torch.ops.aten.add.Tensor(x, takes_foo);  x = takes_foo = None
    return pytree.tree_unflatten((add,), self._out_spec)""",
        )
        self.assertTrue(isinstance(gm.attr, torch.ScriptObject))

    def test_custom_tag_metadata_serialization(self):
        class Foo(torch.nn.Module):
            def forward(self, x):
                return x + x

        f = Foo()

        inputs = (torch.zeros(4, 4),)
        ep = export(f, inputs, strict=True)

        new_gm = copy.deepcopy(ep.graph_module)
        new_gm.meta["custom"] = {}
        new_gm.meta["custom"]["f"] = "bar"

        for node in new_gm.graph.nodes:
            if node.op == "call_function" and node.target == torch.ops.aten.add.Tensor:
                node.meta["custom"] = {}
                node.meta["custom"]["quantization_tag"] = "foo"

        new_ep = ep._update(new_gm, ep.graph_signature)
        serialized_vals = serialize(new_ep)
        new_ep = deserialize(serialized_vals)

        self.assertEqual(new_ep.graph_module.meta["custom"]["f"], "bar")
        counter = 0
        for node in new_ep.graph.nodes:
            if node.op == "call_function" and node.target == torch.ops.aten.add.Tensor:
                counter += 1
                self.assertTrue(node.meta["custom"]["quantization_tag"] == "foo")
        self.assertEqual(counter, 1)

    def test_custom_tag_metadata_decomp(self):
        class Foo(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(2, 2)

            def forward(self, x):
                return self.linear(x)

        f = Foo()

        inputs = (torch.ones(2, 2),)
        ep = export(f, inputs, strict=True)

        new_gm = copy.deepcopy(ep.graph_module)
        new_gm.meta["custom"] = {}
        new_gm.meta["custom"]["f"] = "bar"

        counter = 0
        for node in new_gm.graph.nodes:
            if (
                node.op == "call_function"
                and node.target == torch.ops.aten.linear.default
            ):
                counter += 1
                node.meta["custom"] = {}
                node.meta["custom"]["quantization_tag"] = "foo"
        self.assertEqual(counter, 1)

        new_ep = ep._update(new_gm, ep.graph_signature)
        new_ep = new_ep.run_decompositions()

        self.assertEqual(new_ep.graph_module.meta["custom"]["f"], "bar")
        counter = 0
        for node in new_ep.graph.nodes:
            if node.op == "call_function":
                counter += 1
                self.assertTrue(node.meta["custom"]["quantization_tag"] == "foo")
        self.assertTrue(counter > 1)

    def test_custom_tag_metadata_copy(self):
        class Foo(torch.nn.Module):
            def forward(self, x):
                return x + x

        f = Foo()

        inputs = (torch.zeros(4, 4),)
        ep = export(f, inputs, strict=True)

        new_gm = copy.deepcopy(ep.graph_module)
        new_gm.meta["custom"] = {}
        new_gm.meta["custom"]["f"] = "bar"

        for node in new_gm.graph.nodes:
            if node.op == "call_function" and node.target == torch.ops.aten.add.Tensor:
                node.meta["custom"] = {}
                node.meta["custom"]["quantization_tag"] = "foo"

        new_gm = copy.deepcopy(new_gm)

        self.assertEqual(new_gm.meta["custom"]["f"], "bar")
        counter = 0
        for node in new_gm.graph.nodes:
            if node.op == "call_function" and node.target == torch.ops.aten.add.Tensor:
                counter += 1
                self.assertTrue(node.meta["custom"]["quantization_tag"] == "foo")
        self.assertEqual(counter, 1)

    def test_unbacked_range_serdes(self):
        class Foo(torch.nn.Module):
            def forward(self, x, y):
                n = x.item()
                torch._check(n >= 0)
                torch._check(n < y.size(0))
                return torch.empty(n), y[n]

        ep = torch.export.export(
            Foo(),
            (torch.tensor([5]), torch.randn(10)),
            dynamic_shapes={
                "x": None,
                "y": (Dim.DYNAMIC,),
            },
        )
        buffer = io.BytesIO()
        save(ep, buffer)
        buffer.seek(0)
        loaded_ep = load(buffer)

        # pre-serialize ep
        pre_shape_env = torch._guards.detect_fake_mode(
            [node.meta.get("val") for node in ep.graph.nodes]
        ).shape_env
        post_shape_env = torch._guards.detect_fake_mode(
            [node.meta.get("val") for node in loaded_ep.graph.nodes]
        ).shape_env
        self.assertEqual(pre_shape_env.var_to_range, post_shape_env.var_to_range)

    def test_backed_size_oblivious_serdes(self):
        class Foo(torch.nn.Module):
            def forward(self, x, y, z):
                return x + y + z.item()

        with torch.fx.experimental._config.patch(backed_size_oblivious=True):
            ep = torch.export.export(
                Foo(),
                (torch.randn(1), torch.randn(1), torch.tensor([5])),
                dynamic_shapes={
                    "x": (Dim.DYNAMIC,),
                    "y": (Dim.DYNAMIC,),
                    "z": None,
                },
            )
        buffer = io.BytesIO()
        save(ep, buffer)
        buffer.seek(0)
        loaded_ep = load(buffer)
        shape_env = torch._guards.detect_fake_mode(
            [node.meta.get("val") for node in loaded_ep.graph.nodes]
        ).shape_env
        s0 = next(iter(ep.graph.nodes)).meta["val"].size(0)
        self.assertEqual(shape_env.var_to_range[s0.node.expr].lower, 0)


_FLAT_APPLY_HELPER = (
    "torch.export.custom_ops._call_custom_autograd_function_in_pre_dispatch"
)
_MOD_INDEX = "torch._dynamo._trace_wrapped_higher_order_op.ModIndex"
_OS_SYSTEM_OP = {"as_operator": "torch.os.system"}
_DICT_WITH_OP = {"as_string_to_argument": {"f": _OS_SYSTEM_OP}}
_CUSTOM_OBJ = {"as_custom_obj": {"name": "obj0", "class_fqn": "a.b"}}


def _set_in_spec(args_and_kwargs):
    def change(node):
        node["inputs"][0]["arg"]["as_flat_apply_spec"]["in_spec"] = (
            pytree.treespec_dumps(pytree.tree_flatten(args_and_kwargs)[1])
        )

    return change


def _set_last_input(**fields):
    def change(node):
        node["inputs"][-1].update(fields)

    return change


_NEW_PROCESS_MODULE = """
import dataclasses
import torch
from torch._export.wrappers import allow_in_pre_dispatch_graph

@dataclasses.dataclass
class Cfg:
    x: torch.Tensor

torch.export.register_dataclass(Cfg, serialized_type_name="flat_apply_new_process.Cfg")

class AddOne(torch.autograd.Function):
    @staticmethod
    def forward(cfg):
        return cfg.x + 1

    @staticmethod
    def setup_context(ctx, inputs, output):
        pass

    @classmethod
    @allow_in_pre_dispatch_graph
    def apply(cls, *args, **kwargs):
        return super().apply(*args, **kwargs)
"""


def _drop_last_flat_input(node):
    # The input spec then has one leaf more than the call has flat inputs.
    node.args = node.args[:-1]


@unittest.skipIf(not torchdynamo.is_dynamo_supported(), "dynamo doesn't support")
class TestPredispatchSerialization(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_predispatch_jvp_serialize_roundtrip(self):
        """Test that JVP predispatch wrapper functions survive serialization round-trip."""
        from torch._functorch.predispatch import (
            _jvp_decrement_nesting,
            _jvp_increment_nesting,
        )

        class JVP(torch.nn.Module):
            def foo(self, x, r, t) -> torch.Tensor:
                return x - 0.1 * r + 0.1 * t

            def forward(self, x, y, r, t, z, o) -> tuple[torch.Tensor, torch.Tensor]:
                return torch.func.jvp(
                    self.foo,
                    (x, r, t),
                    (y, z, o),
                )

        inp = (
            torch.rand(2, 4),
            torch.rand(2, 4),
            torch.rand(2, 1),
            torch.rand(2, 1),
            torch.zeros(2, 1),
            torch.ones(2, 1),
        )

        ep = export(JVP(), inp, strict=False)

        graph_str = str(ep.graph)
        self.assertIn("_jvp_increment_nesting", graph_str)
        self.assertIn("_jvp_decrement_nesting", graph_str)

        buffer = io.BytesIO()
        torch.export.save(ep, buffer)
        buffer.seek(0)
        loaded_ep = torch.export.load(buffer)

        loaded_graph_str = str(loaded_ep.graph)
        self.assertIn("_jvp_increment_nesting", loaded_graph_str)
        self.assertIn("_jvp_decrement_nesting", loaded_graph_str)

        # Verify the deserialized targets are the actual functions
        for node in loaded_ep.graph.nodes:
            if node.op == "call_function":
                if "increment" in node.name:
                    self.assertIs(node.target, _jvp_increment_nesting)
                elif "decrement" in node.name:
                    self.assertIs(node.target, _jvp_decrement_nesting)

        exp_out = ep.module()(*inp)
        actual_out = loaded_ep.module()(*inp)
        self.assertTrue(torch.allclose(exp_out[0], actual_out[0]))
        self.assertTrue(torch.allclose(exp_out[1], actual_out[1]))

    def test_predispatch_vmap_serialize_roundtrip(self):
        """Test that vmap predispatch wrapper functions survive serialization round-trip."""
        from torch.export._trace import _export

        class Vmap(torch.nn.Module):
            def forward(self, x, y):
                f = lambda x, y: (x * y + 1).sum(dim=0)  # noqa: E731
                return torch.vmap(f)(x, y).sum(dim=0)

        inp = (torch.tensor([1.0, 2.0, 3.0]), torch.tensor([0.1, 0.2, 0.3]))

        ep = _export(Vmap(), inp, pre_dispatch=True)

        # Verify predispatch vmap nodes are in the graph
        graph_str = str(ep.graph)
        self.assertIn("_vmap_increment_nesting", graph_str)
        self.assertIn("_vmap_decrement_nesting", graph_str)

        buffer = io.BytesIO()
        torch.export.save(ep, buffer)
        buffer.seek(0)
        loaded_ep = torch.export.load(buffer)

        # Verify predispatch nodes survive round-trip
        loaded_graph_str = str(loaded_ep.graph)
        self.assertIn("_vmap_increment_nesting", loaded_graph_str)
        self.assertIn("_vmap_decrement_nesting", loaded_graph_str)

        exp_out = ep.module()(*inp)
        actual_out = loaded_ep.module()(*inp)
        self.assertTrue(torch.allclose(exp_out, actual_out))

    def test_predispatch_flat_apply_serialize_roundtrip(self):
        from torch._dynamo._trace_wrapped_higher_order_op import TransformGetItemToIndex
        from torch.testing._internal.two_tensor import TwoTensor

        # Export records the class that the marked TwoTensor.__init__ builds,
        # here a subclass whose own __init__ is not marked.
        class Sub(TwoTensor):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)

        module = self._import_test_module(Sub=Sub)
        Sub.__module__, Sub.__qualname__ = module.__name__, "Sub"

        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.buffer = torch.nn.Buffer(TwoTensor(torch.ones(4), torch.ones(4)))

            def forward(self, types, x):
                q = torch.arange(types.shape[1])
                rows = torch.vmap(
                    torch.vmap(
                        lambda i, j: types[0, i] & types[0, j], in_dims=(None, 0)
                    ),
                    in_dims=(0, None),
                )
                with TransformGetItemToIndex():
                    pairs = rows(q, q)
                y = Sub(x, x * 2)
                return pairs, (x + y + self.buffer).b

        m = M()
        inp = (torch.tensor([[True, False, True, True]]), torch.arange(4.0))
        expected = m(*inp)
        ep = export(m, inp, strict=False)
        # Two indexing calls and one constructor.
        flat_apply_nodes = ep.graph.find_nodes(
            op="call_function", target=torch.ops.higher_order.flat_apply
        )
        self.assertEqual(len(flat_apply_nodes), 3)

        buffer = io.BytesIO()
        torch.export.save(ep, buffer)
        buffer.seek(0)
        loaded_ep = torch.export.load(buffer)
        loaded_nodes = loaded_ep.graph.find_nodes(
            op="call_function", target=torch.ops.higher_order.flat_apply
        )
        self.assertEqual(len(loaded_nodes), 3)
        for node in loaded_nodes:
            spec_input = node.args[1]
            self.assertEqual(spec_input.op, "get_attr")
            spec = getattr(loaded_ep.graph_module, spec_input.target)
            self.assertTrue(pytree._is_pytreespec_instance(spec))
        func_specs = [
            getattr(loaded_ep.graph_module, n.args[0].target) for n in loaded_nodes
        ]
        self.assertIn(Sub, [pytree._retrieve_constant(s).func for s in func_specs])
        self.assertEqual(expected, loaded_ep.module()(*inp))
        buffer = io.BytesIO()
        torch.export.save(loaded_ep, buffer)
        buffer.seek(0)
        self.assertEqual(expected, torch.export.load(buffer).module()(*inp))

        # A spec that lives on a submodule, as in a hand-built graph, is read
        # with its dotted get_attr target.
        spec_node = flat_apply_nodes[0].args[1]
        owner = spec_node.graph.owning_module
        owner.sub = torch.nn.Module()
        owner.sub.spec = getattr(owner, spec_node.target)
        spec_node.target = "sub.spec"
        buffer = io.BytesIO()
        torch.export.save(ep, buffer)
        buffer.seek(0)
        self.assertEqual(expected, torch.export.load(buffer).module()(*inp))

    def test_predispatch_flat_apply_in_subgraph(self):
        # no_grad puts the call and its spec attributes in a subgraph.
        from torch._dynamo._trace_wrapped_higher_order_op import TransformGetItemToIndex

        class M(torch.nn.Module):
            def forward(self, x, indices):
                with torch.no_grad(), TransformGetItemToIndex():
                    return torch.vmap(lambda i: x[i])(indices)

        inp = (torch.arange(4), torch.tensor([3, 1]))
        ep, buffer = export(M(), inp, strict=False), io.BytesIO()
        torch.export.save(ep, buffer)
        buffer.seek(0)
        loaded = torch.export.load(buffer)
        for program in (ep, loaded):
            (node,) = [
                n
                for m in program.graph_module.children()
                for n in m.graph.find_nodes(
                    op="call_function", target=torch.ops.higher_order.flat_apply
                )
            ]
            self.assertEqual([a.op for a in node.args[:2]], ["get_attr", "get_attr"])
        self.assertEqual(loaded.module()(*inp), M()(*inp))

    @unittest.skipIf(IS_FBCODE, "fbcode system python does not provide torch")
    def test_predispatch_flat_apply_load_in_new_process(self):
        # Load imports the modules of TwoTensor and of an autograd function. It
        # imports the second one before it reads the input spec, because that
        # module registers the dataclass that the spec holds.
        from torch._dynamo._trace_wrapped_higher_order_op import TransformGetItemToIndex
        from torch.testing._internal.two_tensor import TwoTensor

        # The child runs in a directory of its own, which is on its import path,
        # so files left in a shared temporary directory are not.
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        with open(os.path.join(tmp, "flat_apply_new_process.py"), "w") as f:
            f.write(_NEW_PROCESS_MODULE)
        sys.path.insert(0, tmp)
        self.addCleanup(sys.path.remove, tmp)
        module = importlib.import_module("flat_apply_new_process")
        self.addCleanup(sys.modules.pop, module.__name__)
        self.addCleanup(pytree._deregister_pytree_node, module.Cfg)

        class M(torch.nn.Module):
            def forward(self, types, x):
                q = torch.arange(types.shape[1])
                with TransformGetItemToIndex():
                    mask = torch.vmap(lambda i: types[0, i])(q)
                return mask, TwoTensor(x, x * 2).b, module.AddOne.apply(module.Cfg(x))

        inp = (torch.tensor([[True, False, True, True]]), torch.arange(4.0))
        expected = M()(*inp)
        path = os.path.join(tmp, "m.pt2")
        torch.export.save(export(M(), inp, strict=False), path)
        script = (
            "import sys, torch;"
            "assert not {'flat_apply_new_process', 'torch.testing._internal.two_tensor'}"
            " & set(sys.modules);"
            f"ep = torch.export.load({path!r});"
            "out = ep.module()(torch.tensor([[True, False, True, True]]), torch.arange(4.0));"
            "print([t.tolist() for t in out])"
        )
        p = subprocess.run(
            [sys.executable, "-c", script],
            cwd=tmp,
            capture_output=True,
            text=True,
            timeout=300,
        )
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(
            p.stdout.strip().splitlines()[-1], str([t.tolist() for t in expected])
        )

    @staticmethod
    def _scale_function():
        from torch._export.wrappers import allow_in_pre_dispatch_graph

        class Scale(torch.autograd.Function):
            @staticmethod
            def forward(x):
                return x * 2

            @staticmethod
            def setup_context(ctx, inputs, output):
                pass

            @staticmethod
            def backward(ctx, grad):
                return grad * 2

            @classmethod
            @allow_in_pre_dispatch_graph
            def apply(cls, *args, **kwargs):
                return super().apply(*args, **kwargs)

        return Scale

    def _import_test_module(self, **members):
        module = types.ModuleType("flat_apply_test_module")
        for name, member in members.items():
            setattr(module, name, member)
        # Unlike patch.dict, this removes only this module afterwards, not the
        # torch modules that export imports the first time it runs.
        sys.modules[module.__name__] = module
        self.addCleanup(sys.modules.pop, module.__name__, None)
        return module

    def test_predispatch_flat_apply_save_refuses_what_load_cannot_find(self):
        from torch.testing._internal.two_tensor import TwoTensor

        def builds(subclass):
            class Foo(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.buffer = torch.nn.Buffer(
                        TwoTensor(torch.randn(4, 4), torch.randn(4, 4))
                    )

                def forward(self, x):
                    return (x + subclass(x, x) + self.buffer).a

            return export(Foo(), (torch.randn(4, 4),), strict=False)

        with self.subTest("class defined inside a function or a class"):
            # Even in an imported module, it cannot be found by name.
            class Local(TwoTensor):
                pass

            module = self._import_test_module(Outer=type("Outer", (), {"Local": Local}))
            nested = (module.__name__, "Outer.Local")
            for names in ((TwoTensor.__module__, Local.__qualname__), nested):
                Local.__module__, Local.__qualname__ = names
                with self.assertRaisesRegex(SerializeError, "top-level class or"):
                    torch.export.save(builds(Local), io.BytesIO())

        with self.subTest("name that finds a different class"):

            class Renamed(TwoTensor):
                pass

            class Other(TwoTensor):
                pass

            module = self._import_test_module(Sub=Other)
            for cls in (Renamed, Other):
                cls.__module__, cls.__qualname__ = module.__name__, "Sub"
            with self.assertRaisesRegex(SerializeError, "names a different object"):
                torch.export.save(builds(Renamed), io.BytesIO())

        with self.subTest("autograd function defined in the main script"):
            # It runs in memory, but another process could not find it.
            Scale = self._scale_function()
            Scale.__module__, Scale.__qualname__ = "__main__", "Scale"

            class Bar(torch.nn.Module):
                def forward(self, x):
                    return Scale.apply(x) + 1

            with patch.object(sys.modules["__main__"], "Scale", Scale, create=True):
                x = torch.randn(4)
                ep = export(Bar(), (x,), strict=False)
                self.assertEqual(ep.module()(x), x * 2 + 1)
                with self.assertRaisesRegex(SerializeError, "__main__ module"):
                    torch.export.save(ep, io.BytesIO())

        def wrapped(wrap, unwrap):
            Scale = self._scale_function()

            class Unwrap(Scale):
                @staticmethod
                def forward(arg):
                    return unwrap(arg) * 2

            # Importable, so save refuses the program only for its input spec.
            module = self._import_test_module(Unwrap=Unwrap)
            Unwrap.__module__, Unwrap.__qualname__ = module.__name__, "Unwrap"

            class Wraps(torch.nn.Module):
                def forward(self, x):
                    return Unwrap.apply(wrap(x))

            return export(Wraps(), (torch.randn(4),), strict=False)

        def keyed(key):
            return wrapped(lambda x: {key: x}, lambda d: d[key])

        with self.subTest("namedtuple class without a serialized name"):
            # Save shows the error of pytree, which names the class and the fix.
            with self.assertRaisesRegex(SerializeError, "saved.*_register_namedtuple"):
                Pt = namedtuple("Pt", ["a"])
                torch.export.save(wrapped(Pt, lambda p: p.a), io.BytesIO())

        with self.subTest("dict key that JSON cannot store"):
            # Load would not find an enum class made at run time, and would give back
            # a tuple key as a list, an int or str subclass key as an int or str, and
            # a NaN as another.
            for key in (
                enum.Enum("Key", {"A": 0}).A,
                (0, 1),
                type("IntKey", (int,), {})(1),
                type("StrKey", (str,), {})("k"),
                math.nan,
            ):
                with (
                    self.subTest(key=type(key).__name__),
                    self.assertRaisesRegex(SerializeError, "input spec can hold only"),
                ):
                    torch.export.save(keyed(key), io.BytesIO())

        def register(name, context, **codec):
            class Box:
                def __init__(self, x):
                    self.x = x

            pytree.register_pytree_node(
                Box,
                lambda box: ([box.x], context),
                lambda xs, context: Box(xs[0]),
                serialized_type_name=name,
                **codec,
            )
            self.addCleanup(pytree._deregister_pytree_node, Box)
            return Box

        with self.subTest("inputs that load back the same"):
            box = register("flat_apply_test.Plain", ["a", [1, True, None]])
            x = torch.randn(4)
            # Load before the next wrapped() call puts a new Unwrap in the module.
            for make in (lambda: keyed("k"), lambda: wrapped(box, lambda b: b.x)):
                buffer = io.BytesIO()
                torch.export.save(make(), buffer)
                buffer.seek(0)
                self.assertEqual(torch.export.load(buffer).module()(x), x * 2)

        with self.subTest("context that might load back different"):
            # JSON loads a str enum back as a str, a dict key 1 as "1", and a
            # tuple as a list. A codec of the type's own can change even a plain
            # context, so save refuses every codec but the namedtuple one, also
            # one that happens to load this context back the same.
            upper = dict(to_dumpable_context=str.upper, from_dumpable_context=str)
            same = dict(to_dumpable_context=str, from_dumpable_context=str)
            for i, (context, codec) in enumerate(
                (
                    ([enum.Enum("Mode", {"FAST": "fast"}, type=str).FAST], {}),
                    ({1: "a"}, {}),
                    ((1, 2), {}),
                    (0.5, {}),
                    ("a", upper),
                    ("a", same),
                )
            ):
                box = register(f"flat_apply_test.Context{i}", context, **codec)
                ep = wrapped(box, lambda b: b.x)
                with (
                    self.subTest(context=context),
                    self.assertRaisesRegex(SerializeError, "input spec can hold only"),
                ):
                    torch.export.save(ep, io.BytesIO())

        with self.subTest("type whose serialized name a later type took"):
            # Load would build the later plain type, and refuses the namedtuple
            # name, which now points to a plain class.
            first = register("flat_apply_test.Shared", None)
            register("flat_apply_test.Shared", None)
            Pt = namedtuple("Pt", ["a"])
            name = "flat_apply_test.SharedPt"
            pytree._register_namedtuple(Pt, serialized_type_name=name)
            self.addCleanup(pytree._deregister_pytree_node, Pt)
            register(name, None)
            for ep in (wrapped(first, lambda b: b.x), wrapped(Pt, lambda p: p.a)):
                with self.assertRaisesRegex(SerializeError, "input spec can hold only"):
                    torch.export.save(ep, io.BytesIO())

        with self.subTest("type registered again under the same name"):
            # Load builds the type that has the name now.
            x = torch.randn(4)
            for k in (3, 2):
                box = register("flat_apply_test.Again", None)
                box.k = k
                buffer = io.BytesIO()
                torch.export.save(wrapped(box, lambda b: b.x * b.k), buffer)
                buffer.seek(0)
                self.assertEqual(torch.export.load(buffer).module()(x), x * 2 * k)

        with self.subTest("namedtuple look-alike that keeps tuple.__new__"):
            Duck = type(
                "Duck", (tuple,), {"_fields": ("a",), "_make": id, "_asdict": id}
            )
            pytree._register_namedtuple(
                Duck, serialized_type_name="flat_apply_test.Duck"
            )
            self.addCleanup(pytree._deregister_pytree_node, Duck)
            ep = self._index_in_vmap_program()
            (node,) = ep.graph.find_nodes(
                op="call_function", target=torch.ops.higher_order.flat_apply
            )
            spec = getattr(ep.graph_module, node.args[1].target)
            args, kwargs = pytree.tree_unflatten(list(range(spec.num_leaves)), spec)
            spec = pytree.tree_structure(((*args[:-1], Duck((args[-1],))), kwargs))
            setattr(ep.graph_module, node.args[1].target, spec)
            with self.assertRaisesRegex(SerializeError, "input spec can hold only"):
                torch.export.save(ep, io.BytesIO())

    def test_predispatch_flat_apply_save_load_by_name(self):
        Scale = self._scale_function()

        @dataclass
        class Pair:
            a: torch.Tensor
            b: torch.Tensor

            def __post_init__(self):
                if self.a.shape != self.b.shape:
                    raise ValueError("a and b must have the same shape")

        pytree.register_dataclass(Pair, serialized_type_name="flat_apply_test.Pair")
        self.addCleanup(pytree._deregister_pytree_node, Pair)

        # A namedtuple spec stores its type name as a context that is not JSON.
        Pt = namedtuple("Pt", ["a", "b"])
        pytree._register_namedtuple(Pt, serialized_type_name="flat_apply_test.Pt")
        self.addCleanup(pytree._deregister_pytree_node, Pt)

        class AddPair(Scale):
            @staticmethod
            def forward(pair, pt):
                return pair.a - 2 * pair.b + 3 * pt.a - pt.b

            @staticmethod
            def backward(ctx, grad):
                return None, None

        class Bar(torch.nn.Module):
            def forward(self, x):
                return Scale.apply(x) + 1

        class Qux(torch.nn.Module):
            def forward(self, x):
                return AddPair.apply(Pair(x, x * 3), Pt(x, x * 2))

        class ScaleViaSuper(Scale):
            # Export calls the decorated apply of the base class, which gets
            # this class, so load must call this forward.
            @staticmethod
            def forward(x):
                return x * 3

            @classmethod
            def apply(cls, *args, **kwargs):
                return super().apply(*args, **kwargs)

        class Baz(torch.nn.Module):
            def forward(self, x):
                return ScaleViaSuper.apply(x) + 1

        class WithFlag(Scale):
            @staticmethod
            def forward(x):
                return x * 2, True

        class Nothing(Scale):
            @staticmethod
            def forward(x, *args):
                return ()

        class Results(torch.nn.Module):
            def forward(self, x):
                Nothing.apply(x, True)
                return WithFlag.apply(x)[0]

        class Kinds(torch.nn.Module):
            def forward(self, x):
                n = x.shape[0]
                Nothing.apply(
                    *(x, True, 2, 0.5, 1j, None, n, n * 0.5, n > 2),
                    *(torch.float32, torch.contiguous_format, torch.strided, x.device),
                )
                return x * 2

        # An autograd function from an imported module saves, loads and runs,
        # also with a dataclass input whose __post_init__ reads its tensors, and
        # with a bool result next to a tensor, or a bool input and no result.
        functions = {
            "Scale": Scale,
            "AddPair": AddPair,
            "ScaleViaSuper": ScaleViaSuper,
            "WithFlag": WithFlag,
            "Nothing": Nothing,
        }
        module = self._import_test_module(**functions)
        for qualname, function in functions.items():
            function.__module__, function.__qualname__ = module.__name__, qualname
        x = torch.randn(4)
        for m, expected, calls in (
            (Bar(), x * 2 + 1, 1),
            (Qux(), x * -4, 1),
            (Baz(), x * 3 + 1, 1),
            (Results(), x * 2, 2),
        ):
            with self.subTest(module=type(m).__name__):
                ep, buffer = export(m, (x,), strict=False), io.BytesIO()
                torch.export.save(ep, buffer)
                buffer.seek(0)
                loaded = torch.export.load(buffer)
                reads = []
                for program in (ep, loaded):
                    nodes = program.graph.find_nodes(
                        op="call_function", target=torch.ops.higher_order.flat_apply
                    )
                    self.assertEqual(len(nodes), calls)
                    # The flag that WithFlag returns has no users, so only its
                    # getitem shows how load reads it.
                    reads.append(
                        [(u.target, u.args[1:]) for n in nodes for u in n.users]
                    )
                self.assertEqual(reads[0], reads[1])
                self.assertEqual(loaded.module()(x), expected)

        # A flat input of each kind that save and load accept loads back the same.
        ep = export(Kinds(), (x,), dynamic_shapes=({0: Dim("n", min=2)},), strict=False)
        node = self._flat_apply_node(json.loads(serialize(ep).exported_program))
        kinds = {next(iter(i["arg"])) for i in node["inputs"][1:]}
        self.assertEqual(kinds, _FLAT_APPLY_INPUT_KINDS)
        buffer = io.BytesIO()
        torch.export.save(ep, buffer)
        buffer.seek(0)
        loaded = torch.export.load(buffer)
        again = self._flat_apply_node(json.loads(serialize(loaded).exported_program))
        self.assertEqual(again["inputs"], node["inputs"])
        self.assertEqual(loaded.module()(x), x * 2)

        # A function that moved still loads while its old module imports it.
        buffer = io.BytesIO()
        torch.export.save(export(Bar(), (x,), strict=False), buffer)
        buffer.seek(0)
        with patch.object(Scale, "__module__", "flat_apply_test_moved"):
            self.assertEqual(torch.export.load(buffer).module()(x), x * 2 + 1)

    @staticmethod
    def _index_in_vmap_program():
        from torch._dynamo._trace_wrapped_higher_order_op import TransformGetItemToIndex

        class IndexInVmap(torch.nn.Module):
            def forward(self, x, indices):
                with TransformGetItemToIndex():
                    return torch.vmap(lambda i: x[i])(indices)

        return export(
            IndexInVmap(), (torch.arange(4), torch.tensor([3, 1])), strict=False
        )

    @classmethod
    @functools.cache
    def _index_in_vmap_artifact(cls):
        # The load cases copy the saved program before they change it, so they
        # share one export.
        return serialize(cls._index_in_vmap_program())

    @staticmethod
    def _flat_apply_node(program):
        (node,) = [
            n
            for n in program["graph_module"]["graph"]["nodes"]
            if n["target"] == "torch.ops.higher_order.flat_apply"
        ]
        return node

    def _load_changed(self, change, artifact=None):
        # Each case edits its own copy of the serialized flat_apply node.
        artifact = artifact or self._index_in_vmap_artifact()
        program = json.loads(artifact.exported_program)
        change(self._flat_apply_node(program))
        return deserialize(
            replace(artifact, exported_program=json.dumps(program).encode())
        )

    def _load_with_name(self, replaced, name):
        # Loads the artifact with the function name, or the autograd class name
        # that the helper gets, replaced by another name.
        artifact = self._index_in_vmap_artifact()
        old = json.dumps(
            {"function": _FLAT_APPLY_HELPER, "class": _MOD_INDEX}[replaced]
        ).encode()
        self.assertEqual(artifact.exported_program.count(old), 1)
        payload = artifact.exported_program.replace(old, json.dumps(name).encode())
        return deserialize(replace(artifact, exported_program=payload))

    @parametrize(
        "replaced,name,reason",
        [
            subtest(("function", "builtins.exec", "cannot be used"), name="exec"),
            # The error of the import says what is missing.
            subtest(
                ("function", "flat_apply_missing.F", "No module named 'flat_apply_"),
                name="missing_module",
            ),
            subtest(
                ("function", "torch.nn.parameter.Parameter", "cannot be used"),
                name="parameter",
            ),
            # Export only builds subclasses with a marked __init__, and torch
            # imports this traceable one, which has none.
            subtest(
                (
                    "function",
                    "torch.sparse.semi_structured.SparseSemiStructuredTensor",
                    "mark_subclass_constructor_exportable_experimental",
                ),
                name="subclass_not_for_export",
            ),
            subtest(
                ("function", "flat_apply_missing.__main__.f", "__main__ module"),
                name="main",
            ),
            subtest(("function", "__mp_main__.f", "__main__ module"), name="mp_main"),
            subtest(
                ("class", "builtins.exec", "not a torch.autograd.Function(?! that)"),
                name="class_exec",
            ),
            # The lookahead keeps the error of the apply check below from matching.
            subtest(
                ("class", "torch.nn.Linear", "not a torch.autograd.Function(?! that)"),
                name="class_not_function",
            ),
            # Export only calls autograd functions whose apply allows it.
            subtest(
                (
                    "class",
                    "torch.utils.checkpoint.CheckpointFunction",
                    "allow_in_pre_dispatch_graph",
                ),
                name="class_not_for_export",
            ),
        ],
    )
    def test_predispatch_flat_apply_load_rejects_other_functions(
        self, replaced, name, reason
    ):
        with self.assertRaisesRegex(SerializeError, reason):
            self._load_with_name(replaced, name)

    _BAD_SPECS = {
        # The input spec decides which input the helper gets as the class name.
        # For a dict, *args would pass its keys, not args[0].
        "dict_args": (
            _set_in_spec(({0: 0, 1: 0, 2: [0]}, {})),
            "args is a tuple",
        ),
        "not_a_pair": (_set_in_spec(((0, 0), {}, 0)), "args is a tuple"),
        "outer_list": (_set_in_spec([(0, 0, 0), {}]), "args is a tuple"),
        # **kwargs needs a dict with str keys.
        "kwargs_list": (_set_in_spec(((0, 0), [0])), "args is a tuple"),
        "kwargs_key_not_str": (_set_in_spec(((0, 0), {1: 0})), "args is a tuple"),
        "kwargs_class_name": (
            _set_in_spec(((0, 0), {"function_cls_name": 0})),
            "name only as the first input",
        ),
        "type_not_registered": (
            lambda node: node["inputs"][0]["arg"]["as_flat_apply_spec"].update(
                in_spec='[1, {"type": "flat_apply_missing.Box", "context": "null", "children_spec": []}]'
            ),
            "Cannot load the input spec",
        ),
        "args_empty": (
            _set_in_spec(((), {"a": 0, "b": 0, "c": 0})),
            "name only as the first input",
        ),
        "first_not_leaf": (
            _set_in_spec((((0, 0), 0), {})),
            "name only as the first input",
        ),
        "no_function": (
            lambda node: node["inputs"].pop(0),
            "does not start with its function",
        ),
        "function_not_a_string": (
            lambda node: node["inputs"][0]["arg"]["as_flat_apply_spec"].update(func=5),
            "does not start with its function",
        ),
        "leaf_count": (
            lambda node: node["inputs"].pop(),
            "flat inputs, but its input spec",
        ),
    }

    _OTHER_INPUTS = {
        # An input that names an operator would reach the function as a
        # callable.
        "operator": (_set_last_input(arg=_OS_SYSTEM_OP), "of kind as_operator"),
        # A dict of arguments could hold one too, and export passes neither
        # dicts nor keyword arguments through flat_apply.
        "dict": (_set_last_input(arg=_DICT_WITH_OP), "of kind as_string_to_argument"),
        # Export passes an enum value as a custom object.
        "custom_obj": (_set_last_input(arg=_CUSTOM_OBJ), "of kind as_custom_obj"),
        # The helper gets its autograd class by name, as its first flat input.
        "class_name_not_str": (
            lambda node: node["inputs"][1].update(arg={"as_int": 5}),
            "5 is not a torch.autograd.Function",
        ),
        "keyword": (
            _set_last_input(arg={"as_int": 0}, kind=ArgumentKind.KEYWORD),
            "keyword input",
        ),
        "named": (_set_last_input(name="checked_output"), "keyword input"),
    }

    @parametrize("case", [*_BAD_SPECS, *_OTHER_INPUTS])
    def test_predispatch_flat_apply_load_rejects_bad_nodes(self, case):
        change, reason = {**self._BAD_SPECS, **self._OTHER_INPUTS}[case]
        with self.assertRaisesRegex(SerializeError, reason):
            self._load_changed(change)

    def test_predispatch_flat_apply_load_rejects_bad_subclass_spec(self):
        from torch.testing._internal.two_tensor import TwoTensor

        class Builds(torch.nn.Module):
            def forward(self, x):
                return TwoTensor(x, x).a

        artifact = serialize(export(Builds(), (torch.randn(4),), strict=False))
        with self.assertRaisesRegex(SerializeError, "args is a tuple"):
            self._load_changed(_set_in_spec((0, 0)), artifact)

    def test_predispatch_flat_apply_load_keeps_node_name_out_of_code(self):
        # The spec names do not come from the file, so a saved node name that is
        # not an identifier does not reach the code that FX generates.
        name = 'x")\nimport os  # '
        loaded = self._load_changed(lambda node: node.update(name=name))
        self.assertNotIn("import os", loaded.graph_module.code)
        x, indices = torch.arange(4), torch.tensor([3, 1])
        self.assertEqual(loaded.module()(x, indices), x[indices])

    def test_predispatch_flat_apply_spec_names_avoid_state(self):
        # module() adds parameters, buffers and constants as attributes after
        # load, so the specs must not take the names they will have.
        Scale = self._scale_function()
        module = self._import_test_module(Scale=Scale)
        Scale.__module__, Scale.__qualname__ = module.__name__, "Scale"

        class Inner(torch.nn.Module):
            def __init__(self, make):
                super().__init__()
                self.flat_apply_func_spec = make(torch.ones(4))

            def forward(self, x):
                return Scale.apply(x) + self.flat_apply_func_spec

        class Clash(torch.nn.Module):
            def __init__(self, make):
                super().__init__()
                # unflatten puts the specs on the submodule that makes the call.
                self.inner = Inner(make)
                # A submodule takes the first part of the names of its state.
                self.flat_apply_in_spec = torch.nn.Module()
                self.flat_apply_in_spec.state = make(torch.ones(4))

            def forward(self, x):
                return self.inner(x) + self.flat_apply_in_spec.state

        x = torch.randn(4)
        for make in (torch.nn.Buffer, torch.nn.Parameter, torch.clone):
            with self.subTest(state=make.__name__):
                ep, buffer = export(Clash(make), (x,), strict=False), io.BytesIO()
                torch.export.save(ep, buffer)
                buffer.seek(0)
                loaded = torch.export.load(buffer)
                self.assertEqual(loaded.module()(x), x * 2 + 2)
                self.assertEqual(torch.export.unflatten(loaded)(x), x * 2 + 2)

        class Stateless(torch.nn.Module):
            def forward(self, x):
                return x + 1

        class Named(torch.nn.Module):
            def __init__(self):
                super().__init__()
                # unflatten adds submodules without state too.
                self.flat_apply_func_spec = Stateless()

            def forward(self, x):
                return self.flat_apply_func_spec(Scale.apply(x))

        with self.subTest(state="none"):
            ep, buffer = export(Named(), (x,), strict=False), io.BytesIO()
            torch.export.save(ep, buffer)
            buffer.seek(0)
            loaded = torch.export.load(buffer)
            self.assertEqual(torch.export.unflatten(loaded)(x), x * 2 + 1)

    def test_predispatch_flat_apply_spec_names_avoid_later_nodes(self):
        # A value or a subgraph defined after the flat_apply call keeps its
        # saved name on load, so the specs must not take it.
        Scale = self._scale_function()
        module = self._import_test_module(Scale=Scale)
        Scale.__module__, Scale.__qualname__ = module.__name__, "Scale"
        x = torch.randn(4)
        with torch.library._scoped_library("flat_apply_test", "FRAGMENT") as lib:
            for name in ("flat_apply_func_spec", "flat_apply_in_spec"):
                op = f"flat_apply_test::{name}"
                torch.library.define(op, "(Tensor x) -> Tensor", lib=lib)

                @torch.library.impl(op, "cpu", lib=lib)
                @torch.library.register_fake(op, lib=lib)
                def add_one(x):
                    return x + 1

                class Then(torch.nn.Module):
                    def forward(self, x):
                        return getattr(torch.ops.flat_apply_test, name)(Scale.apply(x))

                with self.subTest(op=name):
                    ep, buffer = export(Then(), (x,), strict=False), io.BytesIO()
                    self.assertLessEqual(
                        {"flat_apply", name}, {n.name for n in ep.graph.nodes}
                    )
                    torch.export.save(ep, buffer)
                    buffer.seek(0)
                    self.assertEqual(torch.export.load(buffer).module()(x), x * 2 + 1)

        class Cond(torch.nn.Module):
            def forward(self, x):
                # Load reads the subgraphs of the first cond before the call.
                y = Scale.apply(torch.cond(x.sum() > 0, torch.cos, torch.sin, (x,)))
                return torch.cond(y.sum() > 0, torch.neg, torch.sin, (y,))

        with self.subTest(subgraph="flat_apply_func_spec"):
            ep, buffer = export(Cond(), (x,), strict=False), io.BytesIO()
            *_, cond = ep.graph.find_nodes(
                op="call_function", target=torch.ops.higher_order.cond
            )
            branch = cond.args[1]
            ep.graph_module.flat_apply_func_spec = getattr(
                ep.graph_module, branch.target
            )
            branch.target = "flat_apply_func_spec"
            torch.export.save(ep, buffer)
            buffer.seek(0)
            self.assertEqual(torch.export.load(buffer).module()(x), Cond()(x))

    _OTHER_INPUTS_IN_GRAPH = {
        "keyword": (
            lambda node: node.update_kwarg("checked_output", False),
            "keyword input",
        ),
        "operator": (
            lambda node: node.update_arg(-1, torch.ops.higher_order.cond),
            "of kind as_operator",
        ),
        "leaf_count": (_drop_last_flat_input, "flat inputs, but its input spec"),
        "spec_shape": (
            lambda node: setattr(
                node.graph.owning_module,
                node.args[1].target,
                pytree.tree_structure(((0, 0), [0])),
            ),
            "args is a tuple",
        ),
        "list_result": (
            lambda node: node.meta.update(val=([node.meta["val"]],)),
            "single result that is a list",
        ),
        "dict_result": (
            lambda node: node.meta.update(val={"a": node.meta["val"]}),
            "dict result",
        ),
        "spec_not_attribute": (
            lambda node: node.update_arg(1, 0),
            "input spec to be TreeSpec graph attributes",
        ),
    }

    @parametrize("case", list(_OTHER_INPUTS_IN_GRAPH))
    def test_predispatch_flat_apply_save_rejects_other_inputs(self, case):
        # Save refuses these, so it does not write a file that load refuses.
        change, reason = self._OTHER_INPUTS_IN_GRAPH[case]
        ep = self._index_in_vmap_program()
        (node,) = ep.graph.find_nodes(
            op="call_function", target=torch.ops.higher_order.flat_apply
        )
        change(node)
        with self.assertRaisesRegex(SerializeError, reason):
            serialize(ep)

    def test_predispatch_flat_apply_direct_helper_call(self):
        # Export calls the helper only inside flat_apply, but save and load keep
        # a direct call with any inputs and class, as they did before flat_apply.
        from torch._dynamo._trace_wrapped_higher_order_op import ModIndex

        x, indices = torch.arange(4), torch.tensor([3, 1])
        main = sys.modules["__main__"]
        for name in (_MOD_INDEX, "__main__.FlatApplyTestModIndex"):
            ep = self._index_in_vmap_program()
            (node,) = ep.graph.find_nodes(
                op="call_function", target=torch.ops.higher_order.flat_apply
            )
            func, in_spec, _, value, index = node.args
            node.target = (
                torch.export.custom_ops._call_custom_autograd_function_in_pre_dispatch
            )
            # A keyword input that holds a list, which flat_apply refuses.
            node.args, node.kwargs = (name, value), {"indices": [index]}
            ep.graph.erase_node(func)
            ep.graph.erase_node(in_spec)
            buffer = io.BytesIO()
            with (
                self.subTest(name=name),
                patch.object(main, "FlatApplyTestModIndex", ModIndex, create=True),
            ):
                torch.export.save(ep, buffer)
                buffer.seek(0)
                loaded = torch.export.load(buffer)
                self.assertEqual(loaded.module()(x, indices), x[indices])


instantiate_parametrized_tests(TestPredispatchSerialization)


@unittest.skipIf(not torchdynamo.is_dynamo_supported(), "dynamo doesn't support")
class TestSerializeAccelerator(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    def test_weight_sharing(self, device) -> None:
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.c2 = torch.ones(2, 4, device=device)
                self.c1 = self.c2[0, :]
                self.linear = torch.nn.Linear(4, 4)

            def forward(self, x):
                return self.linear(x) + self.c1 + self.c2

        m = M().to(device)
        sample_inputs = (torch.randn(2, 4, device=device),)
        ep = torch.export.export(m, sample_inputs)
        self.assertEqual(
            ep.constants["c1"].untyped_storage(), ep.constants["c2"].untyped_storage()
        )
        buffer = io.BytesIO()
        save(ep, buffer)
        buffer.seek(0)
        loaded_ep = load(buffer)
        self.assertEqual(
            loaded_ep.constants["c1"].untyped_storage(),
            loaded_ep.constants["c2"].untyped_storage(),
        )
        self.assertEqual(m(*sample_inputs), loaded_ep.module()(*sample_inputs))

    @unittest.skipUnless(HAS_TRITON, "requires triton")
    @skipMPSIf(True, "Triton is not available for MPS")
    def test_triton_hop(self, device) -> None:
        @triton.jit
        def add_kernel(
            in_ptr0,
            in_ptr1,
            out_ptr,
            n_elements,
            fval,
            ival,
            BLOCK_SIZE: "tl.constexpr",
        ):
            pid = tl.program_id(axis=0)
            block_start = pid * BLOCK_SIZE
            offsets = block_start + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            x = tl.load(in_ptr0 + offsets, mask=mask)
            y = tl.load(in_ptr1 + offsets, mask=mask)
            output = x + y + fval + ival
            tl.store(out_ptr + offsets, output, mask=mask)

        def custom_add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            output = torch.empty_like(x)
            n_elements = output.numel()

            def grid(meta):
                return (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)

            wrap_triton(add_kernel)[grid](
                x, y, output, n_elements, 3.14, 42, BLOCK_SIZE=16
            )

            return output

        class MyModel(torch.nn.Module):
            def forward(self, x, y):
                return custom_add(x, y)

        def custom_add_autotune(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            output = torch.empty_like(x)
            n_elements = output.numel()

            def grid(meta):
                return (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)

            wrap_triton(add_kernel)[grid](
                x, y, output, n_elements, 3.14, 42, BLOCK_SIZE=16, num_warps=8
            )

            return output

        class MyModelAutotune(torch.nn.Module):
            def forward(self, x, y):
                return custom_add_autotune(x, y)

        for m in [MyModel().to(device), MyModelAutotune().to(device)]:
            args = (torch.randn(3, device=device), torch.randn(3, device=device))
            ep = torch.export.export(m, args=args)
            ep = ep.run_decompositions(decompose_custom_triton_ops=False)
            if not torch.allclose(m(*args), ep.module()(*args)):
                raise AssertionError(
                    "Exported model output does not match eager output"
                )

            serialized = ExportedProgramSerializer().serialize(ep)

            triton_node = None
            for node in serialized.exported_program.graph_module.graph.nodes:
                if (
                    node.target
                    == "torch.ops.higher_order.triton_kernel_wrapper_functional"
                ):
                    triton_node = node

            self.assertIsNotNone(triton_node)

            args = []
            arg_names = []
            kwargs = {}

            for arg in triton_node.inputs:
                if arg.kind == ArgumentKind.POSITIONAL:
                    args.append(arg.arg)
                    arg_names.append(arg.name)
                elif arg.kind == ArgumentKind.KEYWORD:
                    kwargs[arg.name] = arg.arg

            self.assertEqual(len(args), 6)
            expected_param_names = [
                "in_ptr0",
                "in_ptr1",
                "out_ptr",
                "n_elements",
                "fval",
                "ival",
            ]
            self.assertEqual(arg_names, expected_param_names)
            self.assertTrue(len(kwargs) >= 6)

            for i in range(3):
                self.assertIsNotNone(args[i].as_tensor)

            self.assertEqual(args[3].as_int, 3)
            self.assertAlmostEqual(args[4].as_float, 3.14, places=2)
            self.assertEqual(args[5].as_int, 42)
            kernel_name = kwargs["name"].as_string
            symbol_name = kernel_name.rpartition("_")[0]
            self.assertEqual(symbol_name, "add_kernel")
            self.assertEqual(kwargs["grid"].as_ints, [1, 1, 1])
            self.assertEqual(kwargs["output_indices"].as_ints, [2])
            self.assertEqual(
                kwargs["num_warps"].as_int, 8 if isinstance(m, MyModelAutotune) else 4
            )

            if "num_cpu_threads" in kwargs:
                self.assertEqual(kwargs["num_cpu_threads"].as_int, 0)
            if "shared_memory_bytes" in kwargs:
                self.assertEqual(kwargs["shared_memory_bytes"].as_int, 0)

            self.assertIn("kernel_param_names", kwargs)
            self.assertEqual(
                kwargs["kernel_param_names"].as_strings, expected_param_names
            )
            self.assertIn("kernel_param_types", kwargs)
            self.assertEqual(
                len(kwargs["kernel_param_types"].as_strings),
                len(expected_param_names),
            )

            self.assertEqual(len(triton_node.outputs), 1)
            self.assertIsNotNone(triton_node.outputs[0].as_tensors)
            self.assertEqual(
                len(triton_node.outputs[0].as_tensors),
                len(kwargs["output_indices"].as_ints),
            )
            self.assertEqual(triton_node.outputs[0].as_tensors[0].name, "getitem")

            with self.assertRaisesRegex(
                SerializeError,
                "deserialize nyi for torch._higher_order_ops.triton_kernel_wrap.triton_kernel_wrapper_functional",
            ):
                ExportedProgramDeserializer().deserialize(
                    serialized.exported_program,
                    serialized.state_dict,
                    serialized.constants,
                    serialized.example_inputs,
                )

    @unittest.skipUnless(HAS_TRITON, "requires triton")
    @skipMPSIf(True, "Triton is not available for MPS")
    def test_triton_constexpr_matching(self, device) -> None:
        @triton.jit
        def kernel_with_constexprs(
            in_ptr,
            out_ptr,
            n_elements,
            BLOCK_SIZE: "tl.constexpr",
            USE_FAST_PATH: "tl.constexpr",
        ):
            pid = tl.program_id(axis=0)
            offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            x = tl.load(in_ptr + offsets, mask=mask)
            tl.store(out_ptr + offsets, x, mask=mask)

        def custom_op(x: torch.Tensor) -> torch.Tensor:
            output = torch.empty_like(x)
            n_elements = output.numel()

            def grid(meta):
                return (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)

            wrap_triton(kernel_with_constexprs)[grid](
                x,
                output,
                n_elements,
                BLOCK_SIZE=128,
                USE_FAST_PATH=True,
            )
            return output

        class Model(torch.nn.Module):
            def forward(self, x):
                return custom_op(x)

        m = Model().to(device)
        args = (torch.randn(1024, device=device),)

        eager_result = m(*args)

        ep = torch.export.export(m, args=args)
        ep = ep.run_decompositions(decompose_custom_triton_ops=False)
        if not torch.allclose(eager_result, ep.module()(*args)):
            raise AssertionError("Exported model output does not match eager result")

        serialized = ExportedProgramSerializer().serialize(ep)

        triton_node = None
        for node in serialized.exported_program.graph_module.graph.nodes:
            if node.target == "torch.ops.higher_order.triton_kernel_wrapper_functional":
                triton_node = node
                break
        self.assertIsNotNone(triton_node)


@unittest.skipIf(IS_WINDOWS, "Windows not supported for this test")
@unittest.skipIf(not torchdynamo.is_dynamo_supported(), "dynamo doesn't support")
@unittest.skipIf(IS_MACOS, "non-portable load_library call used in test")
class TestDeserializeAccelerator(_DeserializeGraphMixin, TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    def setUp(self):
        super().setUp()
        init_torchbind_implementations()

    def test_device(self, device) -> None:
        class MyModule(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.conv = torch.nn.Conv2d(3, 16, 3, stride=1, bias=True)
                self.relu = torch.nn.ReLU()

            def forward(self, x):
                conv = self.conv(x)
                relu = self.relu(conv)
                mul = relu * 0.5
                return mul

        inp = torch.randn((1, 3, 224, 224), dtype=torch.float).to(device)
        model = MyModule().eval().to(device)
        self.check_graph(model, (inp,))


@unittest.skipIf(not torchdynamo.is_dynamo_supported(), "dynamo doesn't support")
class TestSaveLoadAccelerator(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    def test_save_load_accelerator_tensor(self, device) -> None:
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(64, 64)

            def forward(self, x):
                return self.linear(x)

        m = M().to(device)
        inp = (torch.randn(1, 64, device=device),)
        ep = torch.export.export(m, inp)
        buffer = io.BytesIO()
        save(ep, buffer)
        buffer.seek(0)
        loaded_ep = load(buffer)
        loaded_sd = loaded_ep.state_dict
        for name, param in loaded_sd.items():
            self.assertEqual(
                param.device.type,
                torch.device(device).type,
                lambda msg: f"{msg}\n{name} not on {device}",
            )
        self.assertEqual(m(*inp), loaded_ep.module()(*inp))


instantiate_device_type_tests(
    TestSerializeAccelerator,
    globals(),
    except_for="cpu",
    allow_mps=True,
    allow_xpu=True,
)
instantiate_device_type_tests(
    TestDeserializeAccelerator,
    globals(),
    except_for="cpu",
    allow_mps=True,
    allow_xpu=True,
)
instantiate_device_type_tests(
    TestSaveLoadAccelerator, globals(), except_for="cpu", allow_mps=True, allow_xpu=True
)


if __name__ == "__main__":
    run_tests()
