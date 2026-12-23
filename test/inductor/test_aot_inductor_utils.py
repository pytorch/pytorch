# Owner(s): ["module: inductor"]

import copy
import os
import shutil
import tempfile
import types
from typing import Any, TYPE_CHECKING

import torch
import torch._export
import torch._inductor
import torch.export._trace
import torch.fx._pytree as fx_pytree
from torch._dynamo.testing import same
from torch._inductor import config
from torch._inductor.test_case import TestCase
from torch.export.pt2_archive import PT2ArchiveReader, PT2ArchiveWriter
from torch.testing import FileCheck
from torch.testing._internal.common_utils import IS_FBCODE, run_tests
from torch.testing._internal.inductor_utils import clone_preserve_strides_offset
from torch.utils import _pytree as pytree


if TYPE_CHECKING:
    from torch._C._aoti import AOTIModelContainerRunner


class WrapperModule(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, *args, **kwargs):
        return self.model(*args, **kwargs)


class AOTIRunnerUtil:
    @staticmethod
    def _load_abicompat_package(package_path, *args, **kwargs):
        with PT2ArchiveReader(package_path) as reader:
            names = reader.get_file_names()
            abicompat_names = [name for name in names if name.endswith("_abicompat.so")]
            if len(abicompat_names) != 1:
                raise AssertionError(
                    f"Expected one ABI-compatible DSO, found {len(abicompat_names)}"
                )
            abicompat_name = abicompat_names[0]
            legacy_name = abicompat_name.removesuffix("_abicompat.so") + ".so"
            if legacy_name not in names:
                raise AssertionError(f"ABI-compatible DSO has no peer {legacy_name}")

            with tempfile.TemporaryDirectory() as temp_dir:
                abicompat_package_path = os.path.join(temp_dir, "model.pt2")
                with PT2ArchiveWriter(abicompat_package_path) as writer:
                    for name in names:
                        if name == legacy_name:
                            continue
                        output_name = legacy_name if name == abicompat_name else name
                        writer.write_bytes(output_name, reader.read_bytes(name))

                return torch._inductor.aoti_load_package(
                    abicompat_package_path, *args, **kwargs
                )

    @staticmethod
    def load_package(package_path, *args, **kwargs):
        """Load an AOTI package, honoring AOTI_TEST_USE_ABICOMPAT_DSO.

        Tests that load packages directly instead of via run/run_multiple must
        use this so the local-build target exercises the ABI-compatible DSO
        rather than the legacy libstdc++ DSO, which cannot dlopen on hosts
        with an older platform libstdc++.
        """
        if os.environ.get("AOTI_TEST_USE_ABICOMPAT_DSO") == "1":
            return AOTIRunnerUtil._load_abicompat_package(package_path, *args, **kwargs)
        return torch._inductor.aoti_load_package(package_path, *args, **kwargs)

    @staticmethod
    def _run_abicompat_package(package_path, list_example_inputs, rng_state=None):
        optimized = AOTIRunnerUtil._load_abicompat_package(package_path)
        if rng_state is not None:
            torch.set_rng_state(rng_state)
        return [optimized(*inputs) for inputs in list_example_inputs]

    @staticmethod
    def legacy_compile(
        model,
        example_inputs,
        options=None,
        dynamic_shapes=None,
        disable_constraint_solver=False,
    ):
        if not isinstance(model, torch.nn.Module):
            model = WrapperModule(model)
        # The exact API is subject to change
        if torch._inductor.config.is_predispatch:
            ep = torch.export._trace._export(
                model, example_inputs, dynamic_shapes=dynamic_shapes, pre_dispatch=True
            )
            gm = ep.module()
        else:
            with torch._export.config.patch(use_new_tracer_experimental=True):
                gm = torch.export._trace._export_to_torch_ir(
                    model,
                    example_inputs,
                    dynamic_shapes=dynamic_shapes,
                    disable_constraint_solver=disable_constraint_solver,
                    # Disabling this flag, because instead we can rely on the mapping
                    # dynamo_flat_name_to_original_fqn which is coming from Dynamo.
                    restore_fqn=False,
                )

        if IS_FBCODE:
            from deeplearning.aot_inductor.extern_node_thrift_serializer import (
                thrift_serializer,
            )

            if options is None:
                options = {}
            options["extern_node_serializer"] = thrift_serializer

        with torch.no_grad():
            so_path = torch._inductor.aot_compile(gm, example_inputs, options=options)  # type: ignore[arg-type]

        return so_path

    @staticmethod
    def legacy_load_runner(device, so_path: str) -> "AOTIModelContainerRunner":
        if IS_FBCODE:
            from .fb import test_aot_inductor_model_runner_pybind  # @manual

            with tempfile.TemporaryDirectory() as temp_dir:
                # copy *.so file to a unique path just before loading
                # to avoid stale dlopen handles when an updated *.so
                # from the same path is loaded repetitively in a test
                temp_so_path = os.path.join(temp_dir, "model.so")
                shutil.copy(so_path, temp_so_path)

                # We also need to copy over the serialized extern_kernel_nodes for custom ops
                extern_kernel_nodes_path = f"{so_path[:-3]}.json"
                if os.path.isfile(extern_kernel_nodes_path):
                    temp_extern_kernel_nodes_path = os.path.join(temp_dir, "model.json")
                    shutil.copy(extern_kernel_nodes_path, temp_extern_kernel_nodes_path)

                return test_aot_inductor_model_runner_pybind.Runner(
                    temp_so_path, device == "cpu"
                )
        else:
            runner_cls_name = f"AOTIModelContainerRunner{device.capitalize()}"
            runner_cls = getattr(torch._C._aoti, runner_cls_name, None)
            if runner_cls is None:
                raise RuntimeError(
                    f"Unsupported device '{device}': expected {runner_cls_name} "
                    f"in torch._C._aoti"
                )
            if device in ("cpu", "mps"):
                return runner_cls(so_path, 1)
            return runner_cls(so_path, 1, device)

    @staticmethod
    def legacy_load(device, so_path):
        # TODO: unify fbcode and oss behavior to only use torch._export.aot_load
        if IS_FBCODE:
            runner = AOTIRunnerUtil.legacy_load_runner(device, so_path)

            def optimized(*args, **kwargs):
                call_spec = runner.get_call_spec()
                in_spec = pytree.treespec_loads(call_spec[0])
                out_spec = pytree.treespec_loads(call_spec[1])
                flat_inputs = fx_pytree.tree_flatten_spec((args, kwargs), in_spec)
                flat_inputs = [x for x in flat_inputs if isinstance(x, torch.Tensor)]
                flat_outputs = runner.run(flat_inputs)
                return pytree.tree_unflatten(flat_outputs, out_spec)

            return optimized
        else:
            return torch._export.aot_load(so_path, device)

    @staticmethod
    def legacy_run(
        device: str,
        model,
        example_inputs,
        options=None,
        dynamic_shapes=None,
        disable_constraint_solver=False,
    ):
        so_path = AOTIRunnerUtil.legacy_compile(
            model,
            example_inputs,
            options=options,
            dynamic_shapes=dynamic_shapes,
            disable_constraint_solver=disable_constraint_solver,
        )
        optimized = AOTIRunnerUtil.legacy_load(device, so_path)
        return optimized(*example_inputs)

    @staticmethod
    def compile(
        model: torch.nn.Module | types.FunctionType,
        example_inputs: tuple[torch.Tensor, ...],
        inductor_configs: dict[str, Any] | None = None,
        dynamic_shapes: dict[str, Any] | tuple[Any] | list[Any] | None = None,
    ):
        if not isinstance(model, torch.nn.Module):
            # This should really be the default behavior of torch.export.export
            model = WrapperModule(model)

        with (
            torch.no_grad(),
            torch._export.config.patch(use_new_tracer_experimental=True),
        ):
            # strict=False needs extra migration work
            ep = torch.export.export(
                model,
                example_inputs,
                dynamic_shapes=dynamic_shapes,
                strict=True,
                prefer_deferred_runtime_asserts_over_guards=True,
            )
            package_path = torch._inductor.aoti_compile_and_package(
                ep, inductor_configs=inductor_configs
            )
        return package_path

    @staticmethod
    def run(
        model: torch.nn.Module | types.FunctionType,
        example_inputs: tuple[torch.Tensor, ...],
        inductor_configs: dict[str, Any] | None = None,
        dynamic_shapes: dict[str, Any] | tuple[Any] | list[Any] | None = None,
    ):
        package_path = AOTIRunnerUtil.compile(
            model,
            example_inputs,
            inductor_configs=inductor_configs,
            dynamic_shapes=dynamic_shapes,
        )
        if os.environ.get("AOTI_TEST_USE_ABICOMPAT_DSO") == "1":
            return AOTIRunnerUtil._run_abicompat_package(
                package_path, [example_inputs]
            )[0]

        optimized = torch._inductor.aoti_load_package(package_path)
        with PT2ArchiveReader(package_path) as reader:
            names = reader.get_file_names()
            abicompat_names = [name for name in names if name.endswith("_abicompat.so")]
            if not abicompat_names:
                device = optimized.get_metadata().get("AOTI_DEVICE_KEY")
                if (
                    IS_FBCODE
                    and device == "cpu"
                    and any(name.endswith(".wrapper.so") for name in names)
                ):
                    raise AssertionError(
                        "CPU AOTI package is missing its ABI-compatible DSO"
                    )
                return optimized(*example_inputs)

            if len(abicompat_names) != 1:
                raise AssertionError(
                    f"Expected one ABI-compatible DSO, found {len(abicompat_names)}"
                )
            abicompat_name = abicompat_names[0]
            legacy_name = abicompat_name.removesuffix("_abicompat.so") + ".so"
            if legacy_name not in names:
                raise AssertionError(f"ABI-compatible DSO has no peer {legacy_name}")

            abicompat_inputs = copy.deepcopy(example_inputs)
            rng_state = torch.get_rng_state()
            legacy_result = optimized(*example_inputs)
            abicompat_result = AOTIRunnerUtil._run_abicompat_package(
                package_path, [abicompat_inputs], rng_state
            )[0]

        if not same(legacy_result, abicompat_result):
            raise AssertionError("libstdc++ and libc++ AOTI results differ")
        return legacy_result

    @staticmethod
    def run_multiple(
        model: torch.nn.Module | types.FunctionType,
        list_example_inputs: list[tuple[torch.Tensor, ...]],
        inductor_configs: dict[str, Any] | None = None,
        dynamic_shapes: dict[str, Any] | tuple[Any] | list[Any] | None = None,
    ):
        package_path = AOTIRunnerUtil.compile(
            model,
            list_example_inputs[0],
            inductor_configs=inductor_configs,
            dynamic_shapes=dynamic_shapes,
        )
        stack_allocation = (inductor_configs or {}).get(
            "aot_inductor.allow_stack_allocation",
            config.aot_inductor.allow_stack_allocation,
        )
        optimized = AOTIRunnerUtil.load_package(package_path)
        list_output_tensors = []
        for example_inputs in list_example_inputs:
            outputs = optimized(*example_inputs)
            if stack_allocation:
                # The next call overwrites stack-allocated outputs in place.
                outputs = pytree.tree_map_only(torch.Tensor, torch.clone, outputs)
            list_output_tensors.append(outputs)
        return list_output_tensors


def check_model(
    self: TestCase,
    model,
    example_inputs,
    options=None,
    dynamic_shapes=None,
    atol=None,
    rtol=None,
    move_model_to_device=True,
):
    with (
        torch.no_grad(),
        config.patch(
            {
                "aot_inductor.allow_stack_allocation": self.allow_stack_allocation,
                "aot_inductor.use_minimal_arrayref_interface": self.use_minimal_arrayref_interface,
            }
        ),
    ):
        torch.manual_seed(0)
        if not isinstance(model, types.FunctionType) and move_model_to_device:
            model = model.to(self.device)

        # For non mixed device inputs with default "cpu",set the device manually.
        if all(
            t.device.type == "cpu"
            for t in example_inputs
            if isinstance(t, torch.Tensor)
        ):
            example_inputs = tuple(
                clone_preserve_strides_offset(x, device=self.device)
                for x in example_inputs
            )

        ref_model = copy.deepcopy(model)
        ref_inputs = copy.deepcopy(example_inputs)
        expected = ref_model(*ref_inputs)

        torch.manual_seed(0)
        actual = AOTIRunnerUtil.run(
            model,
            example_inputs,
            options,
            dynamic_shapes,
        )

    self.assertEqual(actual, expected, atol=atol, rtol=rtol)


def check_model_with_multiple_inputs(
    self: TestCase,
    model,
    list_example_inputs,
    options=None,
    dynamic_shapes=None,
):
    with (
        torch.no_grad(),
        config.patch(
            {
                "aot_inductor.allow_stack_allocation": self.allow_stack_allocation,
                "aot_inductor.use_minimal_arrayref_interface": self.use_minimal_arrayref_interface,
            }
        ),
    ):
        torch.manual_seed(0)
        model = model.to(self.device)
        ref_model = copy.deepcopy(model)
        ref_inputs = copy.deepcopy(list_example_inputs)
        list_expected = [ref_model(*inputs) for inputs in ref_inputs]

        torch.manual_seed(0)
        list_actual = AOTIRunnerUtil.run_multiple(
            model, list_example_inputs, options, dynamic_shapes
        )

    self.assertTrue(same(list_actual, list_expected))


def code_check_count(
    self: TestCase,
    model,
    example_inputs,
    target_str: str,
    target_count: int,
):
    with (
        torch.no_grad(),
        config.patch(
            {
                "aot_inductor.allow_stack_allocation": self.allow_stack_allocation,
                "aot_inductor.use_minimal_arrayref_interface": self.use_minimal_arrayref_interface,
            }
        ),
    ):
        package_path = torch._export.aot_compile(model, example_inputs)

    with open(os.path.splitext(package_path)[0] + ".cpp") as cpp:
        src_code = cpp.read()
        FileCheck().check_count(
            target_str,
            target_count,
            exactly=True,
        ).run(src_code)


if __name__ == "__main__":
    run_tests()
