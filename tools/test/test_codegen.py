from __future__ import annotations

import dataclasses
import re
import typing
import unittest
import unittest.mock
from collections import defaultdict

import tools.autograd.gen_python_functions as gen_python_functions
import yaml
from tools.autograd import gen_autograd_functions, gen_variable_type, load_derivatives
from tools.pyi.gen_pyi import generate_type_hints
from tools.test.codegen_test_utils import gen_register_dispatch_key

# usort: skip
from torchgen import dest
from torchgen.api.autograd import NativeFunctionWithDifferentiabilityInfo
from torchgen.api.lazy import LazyIrSchema
from torchgen.api.python import (
    argument_type_str,
    PythonSignatureGroup,
    PythonSignatureNativeFunctionPair as SigPair,
    signature,
)
from torchgen.api.types import BaseCppType, CppSignatureGroup, DispatcherSignature
from torchgen.context import native_function_manager
from torchgen.dest import native_functions as native_functions_dest
from torchgen.dest.lazy_ir import GenLazyIR
from torchgen.dest.native_functions import (
    dll_export_macro_for_kernel,
    validate_cpu_dll_cuda_kernels,
)
from torchgen.gen import (
    get_grouped_native_functions,
    get_native_function_declarations,
    get_native_function_schema_registrations,
    LineLoader,
    parse_native_yaml_struct,
    static_dispatch,
)
from torchgen.gen_lazy_tensor import validate_shape_inference_header
from torchgen.model import (
    BackendIndex,
    BackendMetadata,
    DispatchKey,
    FunctionSchema,
    Location,
    NativeFunction,
    OperatorName,
    Type,
)
from torchgen.native_function_generation import add_generated_native_functions
from torchgen.selective_build.selector import SelectiveBuilder
from torchgen.static_runtime.generator import ivalue_type_conversion_method
from torchgen.utils import Target


class TestStringView(unittest.TestCase):
    def test_signatures(self) -> None:
        schema = FunctionSchema.parse(
            "string_args(str value, str? optional=None) -> Tensor"
        )
        self.assertEqual(
            [arg.type for arg in DispatcherSignature.from_schema(schema).arguments()],
            ["::std::string_view", "::std::optional<::std::string_view>"],
        )
        self.assertEqual(argument_type_str(Type.parse("str")), "std::string_view")
        self.assertEqual(argument_type_str(Type.parse("str?")), "std::string_view?")
        declaration = (
            "compute_shape_string_args("
            + ", ".join(
                arg.decl()
                for arg in DispatcherSignature.from_schema(schema).arguments()
            )
            + ");"
        )
        for spelling in ("::std::string_view", "std::string_view", "c10::string_view"):
            with (
                self.subTest(spelling=spelling),
                unittest.mock.patch(
                    "builtins.open",
                    unittest.mock.mock_open(
                        read_data=declaration.replace("::std::string_view", spelling)
                    ),
                ),
            ):
                validate_shape_inference_header("shape_inference.h", [declaration])
                with self.assertRaisesRegex(
                    Exception, "Missing shape inference function"
                ):
                    validate_shape_inference_header(
                        "shape_inference.h", [declaration.replace("value", "other")]
                    )

    def test_lazy_nodes_own_strings(self) -> None:
        schema = FunctionSchema.parse(
            "string_args(str value, str? optional=None) -> Tensor"
        )
        backend_index = BackendIndex(
            dispatch_key=DispatchKey.Lazy,
            use_out_as_primary=False,
            external=True,
            device_guard=False,
            index={},
        )
        with unittest.mock.patch(
            "torchgen.api.lazy._valueT", BaseCppType("torch::lazy", "Value")
        ):
            generated = "\n".join(
                GenLazyIR(backend_index, "Lazy", "torch::lazy::Node", False).gen(
                    LazyIrSchema(schema, symint=False)
                )
            )
        self.assertIn("const ::std::string_view& value", generated)
        self.assertIn("const ::std::optional<::std::string_view>& optional", generated)
        self.assertIn("std::string value;", generated)
        self.assertIn("::std::optional<std::string> optional;", generated)
        self.assertIn("::std::make_optional(std::string(*optional))", generated)

    def test_static_runtime_optional_string(self) -> None:
        self.assertEqual(
            ivalue_type_conversion_method(Type.parse("str?")),
            (False, "toOptional<::std::string_view>()"),
        )


class TestGenPyi(unittest.TestCase):
    def test_inplace_foreach_returns_input_container(self) -> None:
        native_function, _ = NativeFunction.from_yaml(
            {
                "func": "_foreach_add_.Scalar(Tensor(a!)[] self, Scalar scalar) -> ()",
                "variants": "function",
                "device_check": "NoCheck",
            },
            loc=Location(__file__, 1),
            valid_tags=set(),
        )
        group = PythonSignatureGroup(
            signature=signature(native_function, pyi=True),
            base=native_function,
            outplace=None,
        )

        hints = generate_type_hints(group)

        self.assertEqual(len(hints), 1)
        self.assertIn(
            ") -> tuple[Tensor, ...] | list[Tensor]: ...",
            hints[0],
        )


class TestCreateDerivative(unittest.TestCase):
    def test_named_grads(self) -> None:
        schema = FunctionSchema.parse(
            "func(Tensor a, Tensor b) -> (Tensor x, Tensor y)"
        )
        native_function = dataclasses.replace(DEFAULT_NATIVE_FUNCTION, func=schema)

        derivative = load_derivatives.create_derivative(
            native_function,
            formula="func_backward(grad_x, grad_y)",
            var_names=(),
            available_named_gradients=["grad_x", "grad_y"],
        )
        self.assertSetEqual(derivative.named_gradients, {"grad_x", "grad_y"})

    def test_non_differentiable_output(self) -> None:
        specification = "func(Tensor a, Tensor b) -> (Tensor x, bool y, Tensor z)"
        schema = FunctionSchema.parse(specification)
        native_function = dataclasses.replace(DEFAULT_NATIVE_FUNCTION, func=schema)

        _, differentiability_info = load_derivatives.create_differentiability_info(
            defn_dict={
                "name": specification,
                "dispatch": {"Default": {"a": "grads[0]", "b": "grads[2]"}},
            },
            functions_by_signature={schema.signature(): [native_function]},
            functions_by_schema={specification: native_function},
            op_counter=typing.Counter[str](),
            used_dispatch_keys=set(),
        )

        self.assertSequenceEqual(
            differentiability_info["Default"].available_named_gradients,
            # grad_y is not present because y is a
            # bool and thus not differentiable.
            ["grad_x", "grad_z"],
        )

    def test_indexed_grads(self) -> None:
        schema = FunctionSchema.parse(
            "func(Tensor a, Tensor b) -> (Tensor x, Tensor y)"
        )
        native_function = dataclasses.replace(DEFAULT_NATIVE_FUNCTION, func=schema)

        derivative = load_derivatives.create_derivative(
            native_function,
            formula="func_backward(grads[0], grads[1])",
            var_names=(),
            available_named_gradients=["grad_x", "grad_y"],
        )
        self.assertSetEqual(derivative.named_gradients, set())

    def test_named_grads_and_indexed_grads(self) -> None:
        specification = "func(Tensor a, Tensor b) -> (Tensor x, Tensor y)"
        schema = FunctionSchema.parse(specification)
        native_function = dataclasses.replace(DEFAULT_NATIVE_FUNCTION, func=schema)

        with self.assertRaisesRegex(
            RuntimeError, 'illegally mixes use of "grad_RETURN_NAME"'
        ):
            load_derivatives.create_differentiability_info(
                defn_dict={
                    "name": specification,
                    # Uh-oh, the derivatives reference gradients by
                    # name and by index.
                    "dispatch": {
                        "Default": {
                            "a": "grad_x",
                            "b": "grads[1]",
                        }
                    },
                },
                functions_by_signature={schema.signature(): [native_function]},
                functions_by_schema={specification: native_function},
                op_counter=typing.Counter[str](),
                used_dispatch_keys=set(),
            )


class TestGenVariableType(unittest.TestCase):
    def test_history_overload(self) -> None:
        flattened_result = "set_history(flatten_tensor_args( result ), grad_fn)"
        for schema, expected in (
            ("foo(Tensor self) -> Tensor", "set_history(result, grad_fn)"),
            ("foo_(Tensor(a!) self) -> Tensor(a!)", "rebase_history(self, grad_fn)"),
            ("foo(Tensor self) -> (Tensor x, bool y)", "set_history(x, grad_fn)"),
            ("foo(Tensor self) -> Tensor?", flattened_result),
            ("foo(Tensor self) -> Tensor[]", flattened_result),
            (
                "foo(Tensor self) -> (Tensor, Tensor)",
                "set_history(flatten_tensor_args( result0, result1 ), grad_fn)",
            ),
            (
                "foo.out(Tensor self, *, Tensor(a!) a, Tensor(b!) b) -> (Tensor(a!), Tensor(b!))",
                "rebase_history(flatten_tensor_args( a, b ), grad_fn)",
            ),
        ):
            with self.subTest(schema=schema):
                f, _ = NativeFunction.from_yaml(
                    {"func": schema, "dispatch": {"CPU": "foo_cpu"}},
                    loc=Location(__file__, 1),
                    valid_tags=set(),
                )
                fn = NativeFunctionWithDifferentiabilityInfo(f, None, None)
                body = gen_variable_type.emit_body(fn, "Default")
                self.assertIn(expected, "\n".join(body))


class TestGenAutogradFunctions(unittest.TestCase):
    def test_non_differentiable_output_invalid_type(self) -> None:
        specification = "func(Tensor a, Tensor b) -> (Tensor x, bool y, Tensor z)"
        schema = FunctionSchema.parse(specification)
        native_function = dataclasses.replace(DEFAULT_NATIVE_FUNCTION, func=schema)

        _, differentiability_info = load_derivatives.create_differentiability_info(
            defn_dict={
                "name": specification,
                "dispatch": {
                    "Default": {
                        "a": "grad_x",
                        "b": "grad_z",
                    }
                },
            },
            functions_by_signature={schema.signature(): [native_function]},
            functions_by_schema={specification: native_function},
            op_counter=typing.Counter[str](),
            used_dispatch_keys=set(),
        )
        definition = gen_autograd_functions.process_function(
            differentiability_info["Default"],
            gen_autograd_functions.FUNCTION_DEFINITION,
        )
        # grad_z should map to grads[1], not grads[2] because output 1
        # (y) is not differentiable.
        if "grad_z = grads[2]" in definition:
            raise AssertionError("grad_z should not map to grads[2]")
        if "grad_z = grads[1]" not in definition:
            raise AssertionError("grad_z should map to grads[1]")

    def test_non_differentiable_output_output_differentiability(self) -> None:
        specification = "func(Tensor a, Tensor b) -> (Tensor x, Tensor y, Tensor z)"
        schema = FunctionSchema.parse(specification)
        native_function = dataclasses.replace(DEFAULT_NATIVE_FUNCTION, func=schema)

        _, differentiability_info = load_derivatives.create_differentiability_info(
            defn_dict={
                "name": specification,
                "dispatch": {
                    "Default": {
                        "a": "grad_x",
                        "b": "grad_z",
                    },
                    "AutogradNestedTensor": {
                        "a": "grad_z",
                        "b": "grad_x",
                    },
                },
                "output_differentiability": [True, False, True],
            },
            functions_by_signature={schema.signature(): [native_function]},
            functions_by_schema={specification: native_function},
            op_counter=typing.Counter[str](),
            used_dispatch_keys=set(),
        )
        default_definition = gen_autograd_functions.process_function(
            differentiability_info["Default"],
            gen_autograd_functions.FUNCTION_DEFINITION,
        )
        # grad_z should map to grads[1], not grads[2] because output 1
        # (y) is not differentiable.
        if "grad_z = grads[2]" in default_definition:
            raise AssertionError(
                "grad_z should not map to grads[2] in default_definition"
            )
        if "grad_z = grads[1]" not in default_definition:
            raise AssertionError("grad_z should map to grads[1] in default_definition")

        nested_tensor_definition = gen_autograd_functions.process_function(
            differentiability_info["AutogradNestedTensor"],
            gen_autograd_functions.FUNCTION_DEFINITION,
        )
        if "grad_z = grads[2]" in nested_tensor_definition:
            raise AssertionError(
                "grad_z should not map to grads[2] in nested_tensor_definition"
            )
        if "grad_z = grads[1]" not in nested_tensor_definition:
            raise AssertionError(
                "grad_z should map to grads[1] in nested_tensor_definition"
            )

    def test_register_bogus_dispatch_key(self) -> None:
        specification = "func(Tensor a, Tensor b) -> (Tensor x, bool y, Tensor z)"
        schema = FunctionSchema.parse(specification)
        native_function = dataclasses.replace(DEFAULT_NATIVE_FUNCTION, func=schema)

        with self.assertRaisesRegex(
            RuntimeError,
            "Invalid dispatch key AutogradRandomTensor in derivatives.yaml for",
        ):
            load_derivatives.create_differentiability_info(
                defn_dict={
                    "name": specification,
                    "dispatch": {
                        "Default": {
                            "a": "grad_x",
                            "b": "grad_z",
                        },
                        "AutogradRandomTensor": {
                            "a": "grad_x",
                            "b": "grad_z",
                        },
                    },
                },
                functions_by_signature={schema.signature(): [native_function]},
                functions_by_schema={specification: native_function},
                op_counter=typing.Counter[str](),
                used_dispatch_keys=set(),
            )


class TestGenSchemaRegistration(unittest.TestCase):
    def setUp(self) -> None:
        self.selector = SelectiveBuilder.get_nop_selector()
        self.custom_native_function, _ = NativeFunction.from_yaml(
            {"func": "custom::func() -> bool"},
            loc=Location(__file__, 1),
            valid_tags=set(),
        )
        (
            self.fragment_custom_native_function,
            _,
        ) = NativeFunction.from_yaml(
            {"func": "quantized_decomposed::func() -> bool"},
            loc=Location(__file__, 1),
            valid_tags=set(),
        )

    def test_default_namespace_schema_registration_code_valid(self) -> None:
        native_functions = [DEFAULT_NATIVE_FUNCTION]
        registrations, _ = get_native_function_schema_registrations(
            native_functions=native_functions,
            schema_selector=self.selector,
        )
        self.assertEqual(registrations, ['m.def("func() -> bool", {});\n'])

    def test_custom_namespace_schema_registration_code_valid(self) -> None:
        _, registrations = get_native_function_schema_registrations(
            native_functions=[self.custom_native_function],
            schema_selector=self.selector,
        )
        self.assertEqual(
            registrations,
            """
TORCH_LIBRARY(custom, m) {
  m.def("func() -> bool", {});

};""",
        )

    def test_fragment_custom_namespace_schema_registration_code_valid(self) -> None:
        """Sometimes we want to extend an existing namespace, for example quantized
        namespace, which is already defined in native/quantized/library.cpp
        """
        _, registrations = get_native_function_schema_registrations(
            native_functions=[self.fragment_custom_native_function],
            schema_selector=self.selector,
        )
        self.assertEqual(
            registrations,
            """
TORCH_LIBRARY_FRAGMENT(quantized_decomposed, m) {
  m.def("func() -> bool", {});

};""",
        )

    def test_mixed_namespace_schema_registration_code_valid(self) -> None:
        (
            aten_registrations,
            custom_registrations,
        ) = get_native_function_schema_registrations(
            native_functions=[DEFAULT_NATIVE_FUNCTION, self.custom_native_function],
            schema_selector=self.selector,
        )
        self.assertEqual(aten_registrations, ['m.def("func() -> bool", {});\n'])
        self.assertEqual(
            custom_registrations,
            """
TORCH_LIBRARY(custom, m) {
  m.def("func() -> bool", {});

};""",
        )

    def test_3_namespaces_schema_registration_code_valid(self) -> None:
        custom2_native_function, _ = NativeFunction.from_yaml(
            {"func": "custom2::func() -> bool"},
            loc=Location(__file__, 1),
            valid_tags=set(),
        )
        (
            aten_registrations,
            custom_registrations,
        ) = get_native_function_schema_registrations(
            native_functions=[
                DEFAULT_NATIVE_FUNCTION,
                self.custom_native_function,
                custom2_native_function,
            ],
            schema_selector=self.selector,
        )
        self.assertEqual(aten_registrations, ['m.def("func() -> bool", {});\n'])
        self.assertEqual(
            custom_registrations,
            """
TORCH_LIBRARY(custom, m) {
  m.def("func() -> bool", {});

};
TORCH_LIBRARY(custom2, m) {
  m.def("func() -> bool", {});

};""",
        )


def _build_backend_indices_from_yaml(
    yaml_entries: list[dict],
) -> tuple[list[NativeFunction], dict[DispatchKey, BackendIndex]]:
    raw_indices: dict[DispatchKey, dict[OperatorName, BackendMetadata]] = defaultdict(
        dict
    )
    native_functions: list[NativeFunction] = []
    for entry in yaml_entries:
        func, indices = NativeFunction.from_yaml(
            entry,
            loc=Location(__file__, 1),
            valid_tags=set(),
        )
        native_functions.append(func)
        BackendIndex.grow_index(raw_indices, indices)
    backend_indices = {
        k: BackendIndex(
            dispatch_key=k,
            use_out_as_primary=True,
            external=False,
            device_guard=False,
            index=raw_indices[k],
        )
        for k in raw_indices
    }
    return native_functions, backend_indices


class TestNativeDeclDllExportMacro(unittest.TestCase):
    def test_cuda_distinct_kernel_uses_torch_cuda_cpp_api(self) -> None:
        native_function, backend_indices = _build_backend_indices_from_yaml(
            [
                {
                    "func": "cuda_only_op(Tensor self) -> Tensor",
                    "dispatch": {"CUDA": "cuda_only_kernel"},
                }
            ]
        )
        decl = dest.compute_native_function_declaration(
            native_function[0], backend_indices[DispatchKey.CUDA]
        )
        self.assertEqual(len(decl), 1)
        self.assertTrue(decl[0].startswith("TORCH_CUDA_CPP_API "))
        self.assertIn("cuda_only_kernel(", decl[0])

    def test_allowlisted_cuda_kernel_uses_torch_api(self) -> None:
        native_function, backend_indices = _build_backend_indices_from_yaml(
            [
                {
                    "func": "count_nonzero_cuda(Tensor self) -> Tensor",
                    "dispatch": {"CUDA": "count_nonzero_cuda"},
                }
            ]
        )
        decl = dest.compute_native_function_declaration(
            native_function[0], backend_indices[DispatchKey.CUDA]
        )
        self.assertEqual(len(decl), 1)
        self.assertTrue(decl[0].startswith("TORCH_API "))
        self.assertIn("count_nonzero_cuda(", decl[0])

    def test_shared_cpu_cuda_kernel_merges_to_single_torch_api_decl(self) -> None:
        native_functions, backend_indices = _build_backend_indices_from_yaml(
            [
                {
                    "func": "shared_op(Tensor self) -> Tensor",
                    "dispatch": {"CPU": "shared_op", "CUDA": "shared_op"},
                }
            ]
        )
        declaration = get_native_function_declarations(
            grouped_native_functions=native_functions,
            backend_indices=backend_indices,
            native_function_decl_gen=dest.compute_native_function_declaration,
        )
        joined = "\n".join(declaration)
        self.assertEqual(joined.count("shared_op("), 1)
        self.assertIn("TORCH_API ", joined)
        self.assertIn("shared_op(", joined)
        self.assertNotIn("TORCH_CUDA_CPP_API", joined)

    def test_allowlisted_quantized_cuda_kernel_overrides_only_quantized_cuda(
        self,
    ) -> None:
        native_function, backend_indices = _build_backend_indices_from_yaml(
            [
                {
                    "func": "masked_fill_.Scalar(Tensor(a!) self, Tensor mask, Scalar value) -> Tensor(a!)",
                    "dispatch": {
                        "CPU": "masked_fill__cpu",
                        "CUDA": "masked_fill__cuda",
                        "QuantizedCUDA": "masked_fill__quantized_cuda",
                    },
                }
            ]
        )
        func = native_function[0]
        self.assertEqual(
            dll_export_macro_for_kernel(backend_indices[DispatchKey.CPU], func),
            "TORCH_API",
        )
        self.assertEqual(
            dll_export_macro_for_kernel(backend_indices[DispatchKey.CUDA], func),
            "TORCH_CUDA_CPP_API",
        )
        self.assertEqual(
            dll_export_macro_for_kernel(
                backend_indices[DispatchKey.QuantizedCUDA], func
            ),
            "TORCH_API",
        )

    def test_index_put_impl_quantized_cuda_kernel_uses_torch_api(self) -> None:
        native_function, backend_indices = _build_backend_indices_from_yaml(
            [
                {
                    "func": "_index_put_impl_(Tensor(a!) self, Tensor?[] indices, Tensor values, bool accumulate=False, bool unsafe=False) -> Tensor(a!)",
                    "dispatch": {
                        "CPU": "_index_put_impl_",
                        "CUDA": "_index_put_impl_",
                        "QuantizedCUDA": "_index_put_impl_quantized_cuda_",
                    },
                }
            ]
        )
        func = native_function[0]
        decl = dest.compute_native_function_declaration(
            func, backend_indices[DispatchKey.QuantizedCUDA]
        )
        self.assertEqual(len(decl), 1)
        self.assertTrue(decl[0].startswith("TORCH_API "))
        self.assertIn("_index_put_impl_quantized_cuda_(", decl[0])

    def test_xpu_kernel_uses_torch_xpu_api(self) -> None:
        native_function, backend_indices = _build_backend_indices_from_yaml(
            [
                {
                    "func": "xpu_only_op(Tensor self) -> Tensor",
                    "dispatch": {"XPU": "xpu_only_kernel"},
                }
            ]
        )
        decl = dest.compute_native_function_declaration(
            native_function[0], backend_indices[DispatchKey.XPU]
        )
        self.assertEqual(len(decl), 1)
        self.assertTrue(decl[0].startswith("TORCH_XPU_API "))
        self.assertIn("xpu_only_kernel(", decl[0])

    def test_cuda_namespaced_declaration_uses_torch_cuda_cpp_api(self) -> None:
        native_function, backend_indices = _build_backend_indices_from_yaml(
            [
                {
                    "func": "cuda_only_op(Tensor self) -> Tensor",
                    "dispatch": {"CUDA": "cuda_only_kernel"},
                }
            ]
        )
        decl = dest.RegisterDispatchKey(
            backend_index=backend_indices[DispatchKey.CUDA],
            target=Target.NAMESPACED_DECLARATION,
            selector=SelectiveBuilder.get_nop_selector(),
            rocm=False,
            symint=True,
            class_method_name=None,
            skip_dispatcher_op_registration=False,
        )(native_function[0])
        joined = "".join(decl)
        self.assertIn("TORCH_CUDA_CPP_API ", joined)
        self.assertNotIn("TORCH_API at::Tensor cuda_only_op", joined)

    def test_validate_cpu_dll_cuda_kernels_accepts_reachable_entry(self) -> None:
        _, backend_indices = _build_backend_indices_from_yaml(
            [
                {
                    "func": "count_nonzero_cuda(Tensor self) -> Tensor",
                    "dispatch": {"CUDA": "count_nonzero_cuda"},
                }
            ]
        )
        with unittest.mock.patch.object(
            native_functions_dest,
            "_CPU_DLL_CUDA_KERNELS",
            frozenset({"count_nonzero_cuda"}),
        ):
            validate_cpu_dll_cuda_kernels(backend_indices)

    def test_validate_cpu_dll_cuda_kernels_rejects_stale_entry(self) -> None:
        _, backend_indices = _build_backend_indices_from_yaml(
            [
                {
                    "func": "count_nonzero_cuda(Tensor self) -> Tensor",
                    "dispatch": {"CUDA": "count_nonzero_cuda"},
                }
            ]
        )
        with unittest.mock.patch.object(
            native_functions_dest,
            "_CPU_DLL_CUDA_KERNELS",
            frozenset({"kernel_removed_from_native_functions_yaml"}),
        ):
            with self.assertRaisesRegex(
                AssertionError, "kernel_removed_from_native_functions_yaml"
            ):
                validate_cpu_dll_cuda_kernels(backend_indices)


class TestRegisterMetaHeaders(unittest.TestCase):
    def test_generated_inplace_meta_kernel_includes_dispatch_header(self) -> None:
        # RegisterMeta defines at::meta:: wrappers for unstructured inplace ops,
        # which are only exported if they see their TORCH_API declaration.
        parsed = parse_native_yaml_struct(
            yaml.load(
                """
- func: foo(Tensor self) -> Tensor
  dispatch:
    CPU: foo
- func: foo_(Tensor(a!) self) -> Tensor(a!)
  dispatch:
    CPU: foo_
- func: foo.out(Tensor self, *, Tensor(a!) out) -> Tensor(a!)
  dispatch:
    CPU: foo_out
- func: _fill_mem_eff_dropout_mask_(Tensor(a!) self, float dropout_p, int seed, int offset) -> Tensor(a!)
  dispatch:
    CUDA: _fill_mem_eff_dropout_mask_
  tags: nondeterministic_seeded
- func: own(Tensor self) -> Tensor
  dispatch:
    CPU: own
- func: own_(Tensor(a!) self) -> Tensor(a!)
  dispatch:
    CPU: own_
    Meta: own_meta_
- func: own.out(Tensor self, *, Tensor(a!) out) -> Tensor(a!)
  dispatch:
    CPU: own_out
- func: comp(Tensor self) -> Tensor
  dispatch:
    CPU: comp
- func: comp_(Tensor(a!) self) -> Tensor(a!)
  dispatch:
    CompositeExplicitAutograd: comp_
- func: comp.out(Tensor self, *, Tensor(a!) out) -> Tensor(a!)
  dispatch:
    CPU: comp_out
- func: lst(Tensor[] self) -> Tensor[]
  dispatch:
    CPU: lst
- func: lst_(Tensor(a!)[] self) -> ()
  dispatch:
    CPU: lst_
- func: lst.out(Tensor[] self, *, Tensor(a!)[] out) -> ()
  dispatch:
    CPU: lst_out
- func: baz(Tensor self) -> Tensor
  dispatch:
    CPU: baz
""",
                Loader=LineLoader,
            ),
            {"nondeterministic_seeded"},
            path="test",
            skip_native_fns_gen=True,
        )
        register_meta = gen_register_dispatch_key(
            parsed, DispatchKey.Meta, per_operator_headers=True
        )
        included = set(re.findall(r"<ATen/ops/(\w+)_meta_dispatch\.h>", register_meta))
        # _fill_mem_eff_dropout_mask_ is the one ungrouped op in native_functions.yaml
        # that gets a generated Meta kernel.
        lone = "_fill_mem_eff_dropout_mask"
        self.assertEqual(included, {"foo", lone, "own"})
        # foo_ and the lone op get the generated kernel; own_ keeps its own.
        self.assertEqual(register_meta.count("Cannot inplace into non-meta tensor"), 2)

        # <op>_meta_dispatch.h is only written for ops with a Meta declaration.
        gen_decls = dest.RegisterDispatchKey(
            parsed.backend_indices[DispatchKey.Meta],
            Target.NAMESPACED_DECLARATION,
            SelectiveBuilder.get_nop_selector(),
            rocm=False,
            symint=True,
            class_method_name=None,
            skip_dispatcher_op_registration=False,
        )
        decls: dict[str, list[str]] = defaultdict(list)
        for g in get_grouped_native_functions(parsed.native_functions):
            decls[g.root_name] += gen_decls(g)
        self.assertEqual({name for name, d in decls.items() if d}, included)
        foo_decl = "TORCH_API at::Tensor & foo_(at::Tensor & self);\n"
        self.assertEqual(decls["foo"], [foo_decl])


class TestStructuredSetOutputStrides(unittest.TestCase):
    @staticmethod
    def _gen_structured_anonymous_defs(yaml_text: str) -> str:
        parsed = parse_native_yaml_struct(
            yaml.load(yaml_text, Loader=LineLoader),
            set(),
            path="test",
            skip_native_fns_gen=True,
        )
        gen = dest.RegisterDispatchKey(
            backend_index=parsed.backend_indices[DispatchKey.CPU],
            target=Target.ANONYMOUS_DEFINITION,
            selector=SelectiveBuilder.get_nop_selector(),
            rocm=False,
            symint=True,
            class_method_name=None,
            skip_dispatcher_op_registration=False,
        )
        return "\n".join(
            line
            for g in get_grouped_native_functions(parsed.native_functions)
            for line in gen(g)
        )

    def _extract_set_output_method(
        self, generated: str, struct_name: str, method_name: str
    ) -> tuple[str, str]:
        struct_match = re.search(
            rf"struct {re.escape(struct_name)} final\b.*?\n\}};",
            generated,
            re.DOTALL,
        )
        if struct_match is None:
            self.fail(f"missing struct {struct_name}")
        method_match = re.search(
            rf"void {re.escape(method_name)}\(([^)]*)\)\s*override\s*\{{(.*?)\n    \}}",
            struct_match.group(0),
            re.DOTALL,
        )
        if method_match is None:
            self.fail(f"missing {method_name} in {struct_name}")
        return method_match.group(1), method_match.group(2)

    def test_inplace_raw_strided_marks_unused_strides(self) -> None:
        generated = self._gen_structured_anonymous_defs(
            """
- func: no_inherit(Tensor self) -> Tensor
  structured_delegate: no_inherit.out
- func: no_inherit_(Tensor(a!) self) -> Tensor(a!)
  structured_delegate: no_inherit.out
- func: no_inherit.out(Tensor self, *, Tensor(a!) out) -> Tensor(a!)
  structured: True
  dispatch:
    CPU: no_inherit_out_cpu
- func: with_inherit(Tensor self) -> Tensor
  structured_delegate: with_inherit.out
- func: with_inherit_(Tensor(a!) self) -> Tensor(a!)
  structured_delegate: with_inherit.out
- func: with_inherit.out(Tensor self, *, Tensor(a!) out) -> Tensor(a!)
  structured: True
  structured_inherits: TensorIteratorBase
  dispatch:
    CPU: with_inherit_out_cpu
"""
        )

        # Inplace without structured_inherits: only raw_strided leaves strides unused.
        inplace_no_inherit = "structured_no_inherit_out_cpu_inplace"
        raw_sig, raw_body = self._extract_set_output_method(
            generated, inplace_no_inherit, "set_output_raw_strided"
        )
        strided_sig, _ = self._extract_set_output_method(
            generated, inplace_no_inherit, "set_output_strided"
        )
        self.assertNotIn("::set_output_raw_strided(", raw_body)
        self.assertIn("IntArrayRef strides [[maybe_unused]],", raw_sig)
        self.assertIn("IntArrayRef strides,", strided_sig)
        self.assertNotIn("[[maybe_unused]]", strided_sig)

        # Inplace with structured_inherits: super call uses strides in both.
        inplace_with_inherit = "structured_with_inherit_out_cpu_inplace"
        parent = "at::native::structured_with_inherit_out_cpu"
        super_call = f"{parent}::set_output_raw_strided("
        for method in ("set_output_raw_strided", "set_output_strided"):
            with self.subTest(struct=inplace_with_inherit, method=method):
                sig, body = self._extract_set_output_method(
                    generated, inplace_with_inherit, method
                )
                self.assertIn(super_call, body)
                self.assertIn("IntArrayRef strides,", sig)
                self.assertNotIn("[[maybe_unused]]", sig)

        # Functional and out without structured_inherits use strides in both.
        for struct_name in (
            "structured_no_inherit_out_cpu_functional",
            "structured_no_inherit_out_cpu_out",
        ):
            for method in ("set_output_raw_strided", "set_output_strided"):
                with self.subTest(struct=struct_name, method=method):
                    sig, _ = self._extract_set_output_method(
                        generated, struct_name, method
                    )
                    self.assertIn("IntArrayRef strides,", sig)
                    self.assertNotIn("[[maybe_unused]]", sig)


class TestGenNativeFunctionDeclaration(unittest.TestCase):
    def setUp(self) -> None:
        self.op_1_native_function, op_1_backend_index = NativeFunction.from_yaml(
            {"func": "op_1() -> bool", "dispatch": {"CPU": "kernel_1"}},
            loc=Location(__file__, 1),
            valid_tags=set(),
        )
        self.op_2_native_function, op_2_backend_index = NativeFunction.from_yaml(
            {
                "func": "op_2() -> bool",
                "dispatch": {"CPU": "kernel_2", "QuantizedCPU": "custom::kernel_3"},
            },
            loc=Location(__file__, 1),
            valid_tags=set(),
        )

        backend_indices: dict[DispatchKey, dict[OperatorName, BackendMetadata]] = {
            DispatchKey.CPU: {},
            DispatchKey.QuantizedCPU: {},
        }
        BackendIndex.grow_index(backend_indices, op_1_backend_index)
        BackendIndex.grow_index(backend_indices, op_2_backend_index)
        self.backend_indices = {
            k: BackendIndex(
                dispatch_key=k,
                use_out_as_primary=True,
                external=False,
                device_guard=False,
                index=backend_indices[k],
            )
            for k in backend_indices
        }

    def test_native_function_declaration_1_op_2_ns_error(self) -> None:
        with self.assertRaises(AssertionError):
            get_native_function_declarations(
                grouped_native_functions=[
                    self.op_1_native_function,
                    self.op_2_native_function,
                ],
                backend_indices=self.backend_indices,
                native_function_decl_gen=dest.compute_native_function_declaration,
            )

    def test_native_function_declaration_1_op_1_ns_valid(self) -> None:
        self.assertIsInstance(self.op_1_native_function, NativeFunction)
        declaration = get_native_function_declarations(
            grouped_native_functions=[
                self.op_1_native_function,
            ],
            backend_indices=self.backend_indices,
            native_function_decl_gen=dest.compute_native_function_declaration,
        )
        target = """
namespace at {
namespace native {
TORCH_API bool kernel_1();
} // namespace native
} // namespace at
        """
        self.assertEqual("\n".join(declaration), target)


# Test for native_function_generation
class TestNativeFunctionGeneratrion(unittest.TestCase):
    def setUp(self) -> None:
        self.native_functions: list[NativeFunction] = []
        self.backend_indices: dict[DispatchKey, dict[OperatorName, BackendMetadata]] = (
            defaultdict(dict)
        )
        yaml_entry = """
- func: op(Tensor self) -> Tensor
  dispatch:
    CompositeExplicitAutograd: op
  autogen: op.out
        """
        es = yaml.load(yaml_entry, Loader=LineLoader)
        self.one_return_func, m = NativeFunction.from_yaml(
            es[0], loc=Location(__file__, 1), valid_tags=set()
        )

        BackendIndex.grow_index(self.backend_indices, m)

        self.two_returns_func, two_returns_backend_index = NativeFunction.from_yaml(
            {
                "func": "op_2() -> (Tensor, Tensor)",
                "dispatch": {"CPU": "kernel_1"},
                "autogen": "op_2.out",
            },
            loc=Location(__file__, 1),
            valid_tags=set(),
        )
        BackendIndex.grow_index(self.backend_indices, two_returns_backend_index)

        self.core_func, core_func_index = NativeFunction.from_yaml(
            {
                "func": "op_3.vec(Tensor input, SymInt[]? output_size, float[]? scale_factors) -> Tensor",
                "autogen": "op_3.vec_out",
                "tags": ["core"],
            },
            loc=Location(__file__, 1),
            valid_tags={"core"},
        )
        BackendIndex.grow_index(self.backend_indices, core_func_index)

    def test_functional_variant_autogen_out_variant(self) -> None:
        native_functions = [self.one_return_func]
        add_generated_native_functions(native_functions, self.backend_indices)
        self.assertEqual(len(native_functions), 2)
        self.assertEqual(
            str(native_functions[1].func),
            "op.out(Tensor self, *, Tensor(a!) out) -> Tensor(a!)",
        )
        op_name = native_functions[1].func.name
        backend_metadata = self.backend_indices[DispatchKey.CompositeExplicitAutograd][
            op_name
        ]
        self.assertEqual(backend_metadata.kernel, "op_out")

    def test_functional_variant_autogen_out_variant_two_returns(self) -> None:
        native_functions = [self.two_returns_func]
        add_generated_native_functions(native_functions, self.backend_indices)
        self.assertEqual(len(native_functions), 2)
        self.assertEqual(
            str(native_functions[1].func),
            "op_2.out(*, Tensor(a!) out0, Tensor(b!) out1) -> (Tensor(a!), Tensor(b!))",
        )
        op_name = native_functions[1].func.name
        backend_metadata = self.backend_indices[DispatchKey.CompositeExplicitAutograd][
            op_name
        ]
        self.assertEqual(backend_metadata.kernel, "op_2_out")

    def test_functional_variant_autogen_out_variant_core(self) -> None:
        """
        Tests autogen of out variants for core-tageed ops that are CompositeImplicitAutograd.
        """
        native_functions = [self.core_func]
        add_generated_native_functions(native_functions, self.backend_indices)
        print(native_functions)
        self.assertEqual(len(native_functions), 2)
        self.assertEqual(
            str(native_functions[1].func),
            "op_3.vec_out(Tensor input, SymInt[]? output_size, float[]? scale_factors, *, Tensor(a!) out) -> Tensor(a!)",
        )


# Test for static_dispatch
class TestStaticDispatchGeneratrion(unittest.TestCase):
    def setUp(self) -> None:
        self.backend_indices: dict[DispatchKey, dict[OperatorName, BackendMetadata]] = (
            defaultdict(dict)
        )
        yaml_entry = """
- func: op.out(Tensor self, *, Tensor(a!) out) -> Tensor(a!)
  dispatch:
    CompositeExplicitAutograd: op
        """
        es = yaml.load(yaml_entry, Loader=LineLoader)
        self.one_return_func, m = NativeFunction.from_yaml(
            es[0], loc=Location(__file__, 1), valid_tags=set()
        )

        BackendIndex.grow_index(self.backend_indices, m)
        dispatch_key = DispatchKey.CompositeExplicitAutograd
        self.assertTrue(dispatch_key in self.backend_indices)
        self.indices = [
            BackendIndex(
                dispatch_key=dispatch_key,
                use_out_as_primary=True,
                external=False,
                device_guard=False,
                index=self.backend_indices[dispatch_key],
            )
        ]

    def test_op_with_1_backend_generates_static_dispatch(self) -> None:
        disp_sig = DispatcherSignature.from_schema(self.one_return_func.func)
        with native_function_manager(self.one_return_func):
            out = static_dispatch(
                sig=disp_sig,
                f=self.one_return_func,
                backend_indices=self.indices,
            )
        self.assertEqual(
            out, "return at::compositeexplicitautograd::op_out(out, self);"
        )

    def test_op_with_cpp_sig_generates_static_dispatch(self) -> None:
        sig_group = CppSignatureGroup.from_native_function(
            self.one_return_func,
            method=False,
            fallback_binding=self.one_return_func.manual_cpp_binding,
        )
        # cpp signature puts out at the front
        with native_function_manager(self.one_return_func):
            out = static_dispatch(
                sig=sig_group.signature,
                f=self.one_return_func,
                backend_indices=self.indices,
            )
        self.assertEqual(
            out, "return at::compositeexplicitautograd::op_out(out, self);"
        )


# Represents the most basic NativeFunction. Use dataclasses.replace()
# to edit for use.
DEFAULT_NATIVE_FUNCTION, _ = NativeFunction.from_yaml(
    {"func": "func() -> bool"},
    loc=Location(__file__, 1),
    valid_tags=set(),
)


class TestEmitFastPath(unittest.TestCase):
    def test_emit_fast_path_add_and_view(self) -> None:
        loc, gpf, SG = Location(__file__, 1), gen_python_functions, PythonSignatureGroup

        def pair(func: str, m: bool) -> SigPair:
            f, _ = NativeFunction.from_yaml({"func": func}, loc=loc, valid_tags=set())
            return SigPair(signature(f, method=m), f)

        s0 = "add.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor"
        s1 = "add.out(Tensor self, Tensor other, *, Scalar alpha=1, Tensor(a!) out) -> Tensor(a!)"
        g_add = SG.from_pairs(pair(s0, False), pair(s1, False))
        code = gpf.emit_fast_path([g_add], {}, method=False)
        self.assertIn("can_use_fast_path(nullptr)", code)
        self.assertIn("TensorOrNumberArg, torch::fast_parse::TensorOrNumberArg", code)
        self.assertIn("kw_out", code)
        self.assertIn("!_fk1.defined()", code)
        sv = "view(Tensor(a) self, SymInt[] size) -> Tensor(a)"
        g_view = SG.from_pairs(pair(sv, True), None)
        vcode = gpf.emit_fast_path([g_view], {}, method=True)
        self.assertIn("can_use_fast_path(self_)", vcode)
        self.assertIn("try_parse_varargs_ints<c10::SymInt>", vcode)

        def emit(*sigs: str) -> str:
            groups = [
                PythonSignatureGroup.from_pairs(pair(s, False), None) for s in sigs
            ]
            return gpf.emit_fast_path(groups, {}, method=False)

        acode = emit("atan2(Tensor self, Tensor other) -> Tensor")
        self.assertIn("TensorArg, torch::fast_parse::TensorArg", acode)
        self.assertNotIn("TensorOrNumberArg", acode)
        eq_t = "eq.Tensor(Tensor self, Tensor other) -> Tensor"
        eq_s = "eq.Scalar(Tensor self, Scalar other) -> Tensor"
        self.assertIn("TensorArg, torch::fast_parse::ScalarArg", emit(eq_t, eq_s))
        self.assertNotIn("TensorArg, torch::fast_parse::TensorArg", emit(eq_s, eq_t))
        pow_code = emit(
            "pow.Tensor_Tensor(Tensor self, Tensor exponent) -> Tensor",
            "pow.Scalar(Scalar self, Tensor exponent) -> Tensor",
            "pow.Tensor_Scalar(Tensor self, Scalar exponent) -> Tensor",
        )
        self.assertIn("ScalarArg, torch::fast_parse::TensorArg", pow_code)
        self.assertIn("TensorArg, torch::fast_parse::ScalarArg", pow_code)

    def test_emit_fast_path_all_native_functions_disjoint(self) -> None:
        from pathlib import Path

        from torchgen.gen import parse_native_yaml
        from torchgen.model import BaseTy, BaseType, Variant

        gpf, root = gen_python_functions, Path(__file__).resolve().parents[2]
        hdr = (root / "torch/csrc/utils/python_arg_parser_fast.h").read_text()
        kws = set(re.findall(r"^TORCH_FAST_PARSE_KW\((\w+)\)", hdr, re.MULTILINE))
        self.assertEqual(gpf._FAST_KW_NAMES, kws)
        nat = f"{root}/aten/src/ATen/native"
        fns = parse_native_yaml(f"{nat}/native_functions.yaml", f"{nat}/tags.yaml")
        t_dt = BaseType(BaseTy.ScalarType)
        t_ten, t_sca = BaseType(BaseTy.Tensor), BaseType(BaseTy.Scalar)
        int_tys = (BaseType(BaseTy.SymInt), BaseType(BaseTy.int))
        dt_disj = (t_ten, t_sca, *int_tys)
        emitted, multi = 0, 0
        fn_branches: dict[str, int] = {}
        for m, v in ((False, Variant.function), (True, Variant.method)):
            by_name: dict[str, list[SigPair]] = defaultdict(list)
            for f in fns.native_functions:
                if gpf.should_generate_py_binding(f) and v in f.variants:
                    ps = signature(f, method=m)
                    by_name[ps.name].append(SigPair(ps, f))
            for name, pairs in by_name.items():
                groups = gpf.group_overloads(pairs)
                code = gpf.emit_fast_path(groups, {}, method=m)
                if not code:
                    continue
                emitted += 1
                active = [g for g in groups if not g.signature.deprecated]
                allow_num = name in gpf._ALLOW_NUMBERS_AS_TENSORS
                branch_count = 0
                for idx, g in enumerate(active):
                    br = gpf._try_emit_fast_path_branch(
                        g, method=m, symint=True, allow_numbers=(idx == 0 and allow_num)
                    )
                    if not br or br not in code:
                        continue
                    branch_count += 1
                    if idx == 0:
                        continue
                    ta = g.signature.input_args
                    t_min = sum(
                        1 for a in ta if a.default is None and a.default_init is None
                    )
                    for e in active[:idx]:
                        ea = e.signature.input_args
                        if gpf._has_varargs_intlist(ta):
                            ok = len(ea) == 1 and ea[0].type == t_dt
                        else:
                            e_min = sum(
                                1
                                for a in ea
                                if a.default is None and a.default_init is None
                            )
                            ok = (
                                not gpf._has_varargs_intlist(ea) and len(ea) < t_min
                            ) or any(
                                (ea[i].type == t_dt and ta[i].type in dt_disj)
                                or (
                                    not allow_num
                                    and ea[i].type == t_ten
                                    and ta[i].type == t_sca
                                )
                                for i in range(min(e_min, t_min))
                            )
                        self.assertTrue(
                            ok,
                            f"{name}({m=}): {g.signature.signature_str()} vs {e.signature.signature_str()}",
                        )
                if branch_count >= 2:
                    multi += 1
                if not m:
                    fn_branches[name] = branch_count
        self.assertGreater(emitted, 1300)
        self.assertGreaterEqual(multi, 130)
        self.assertEqual(fn_branches.get("pow"), 3)
        self.assertEqual(fn_branches.get("where"), 5)

    def test_allow_numbers_as_tensors_sync(self) -> None:
        from pathlib import Path

        src = (
            Path(__file__).resolve().parents[2] / "aten/src/ATen/ScalarOps.cpp"
        ).read_text()
        m = re.search(
            r"should_allow_numbers_as_tensors\b.*?allowed\s*=\s*\{([^}]+)\}",
            src,
            re.DOTALL,
        )
        if m is None:
            self.fail("could not find allowed set in ScalarOps.cpp")
        cpp_names = {
            n for n in re.findall(r'"([^"]+)"', m.group(1)) if not n.endswith("_out")
        }
        self.assertEqual(gen_python_functions._ALLOW_NUMBERS_AS_TENSORS, cpp_names)


if __name__ == "__main__":
    unittest.main()
