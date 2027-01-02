# Owner(s): ["module: dynamo"]
import unittest
import warnings

from torch._dynamo import config
from torch._dynamo.testing import make_test_cls_with_patches
from torch.fx.experimental import _config as fx_config
from torch.testing._internal.common_utils import IS_S390X, periodic, slowTest, TEST_Z3


try:
    from . import (
        test_aot_autograd,
        test_closures,
        test_ctx_manager,
        test_ctx_manager_autocast,
        test_ctx_manager_functorch,
        test_ctx_manager_graph_breaks,
        test_ctx_manager_sourceless,
        test_ctx_manager_user_defined,
        test_dataclasses,
        test_export,
        test_export_assume_constant,
        test_export_cond,
        test_export_constraints,
        test_export_inputs_outputs,
        test_export_metadata,
        test_functions,
        test_functions_descriptors,
        test_functions_dict,
        test_functions_iter,
        test_functions_math,
        test_functions_methods,
        test_functions_operator,
        test_functions_partial,
        test_functions_sequences,
        test_functions_size,
        test_functions_wrappers,
        test_guards,
        test_higher_order_ops,
        test_higher_order_ops_grad,
        test_higher_order_ops_jacobian,
        test_higher_order_ops_jvp_vjp,
        test_higher_order_ops_vmap,
        test_itertools,
        test_list,
        test_misc,
        test_misc_build_class,
        test_misc_builtins,
        test_misc_cache_entries,
        test_misc_constant_folding,
        test_misc_copy,
        test_misc_descriptors,
        test_misc_dynamic_sources,
        test_misc_getattr,
        test_misc_global_state,
        test_misc_grad,
        test_misc_isinstance,
        test_misc_iterators,
        test_misc_mappings,
        test_misc_mark_dynamic,
        test_misc_setattr,
        test_misc_shape_env,
        test_misc_sizes,
        test_misc_torch_check,
        test_misc_unbacked,
        test_misc_user_classes,
        test_modules,
        test_namedtuples,
        test_numpy,
        test_repros,
        test_repros_autograd,
        test_repros_classes,
        test_repros_containers,
        test_repros_dynamic_shapes,
        test_repros_eval_frame,
        test_repros_graph_break,
        test_repros_models,
        test_repros_mutation,
        test_repros_nn_module,
        test_repros_out,
        test_repros_weakref,
        test_sdpa,
        test_sets,
        test_subgraphs,
    )
except ImportError:
    import test_aot_autograd
    import test_closures
    import test_ctx_manager
    import test_ctx_manager_autocast
    import test_ctx_manager_functorch
    import test_ctx_manager_graph_breaks
    import test_ctx_manager_sourceless
    import test_ctx_manager_user_defined
    import test_dataclasses
    import test_export
    import test_export_assume_constant
    import test_export_cond
    import test_export_constraints
    import test_export_inputs_outputs
    import test_export_metadata
    import test_functions
    import test_functions_descriptors
    import test_functions_dict
    import test_functions_iter
    import test_functions_math
    import test_functions_methods
    import test_functions_operator
    import test_functions_partial
    import test_functions_sequences
    import test_functions_size
    import test_functions_wrappers
    import test_guards
    import test_higher_order_ops
    import test_higher_order_ops_grad
    import test_higher_order_ops_jacobian
    import test_higher_order_ops_jvp_vjp
    import test_higher_order_ops_vmap
    import test_itertools
    import test_list
    import test_misc
    import test_misc_build_class
    import test_misc_builtins
    import test_misc_cache_entries
    import test_misc_constant_folding
    import test_misc_copy
    import test_misc_descriptors
    import test_misc_dynamic_sources
    import test_misc_getattr
    import test_misc_global_state
    import test_misc_grad
    import test_misc_isinstance
    import test_misc_iterators
    import test_misc_mappings
    import test_misc_mark_dynamic
    import test_misc_setattr
    import test_misc_shape_env
    import test_misc_sizes
    import test_misc_torch_check
    import test_misc_unbacked
    import test_misc_user_classes

    import test_modules
    import test_namedtuples
    import test_numpy
    import test_repros
    import test_repros_autograd
    import test_repros_classes
    import test_repros_containers
    import test_repros_dynamic_shapes
    import test_repros_eval_frame
    import test_repros_graph_break
    import test_repros_models
    import test_repros_mutation
    import test_repros_nn_module
    import test_repros_out
    import test_repros_weakref
    import test_sdpa
    import test_sets
    import test_subgraphs


test_classes = {}


def make_dynamic_cls(cls):
    suffix = "_dynamic_shapes"

    cls_prefix = "DynamicShapes"

    test_class = make_test_cls_with_patches(
        cls,
        cls_prefix,
        suffix,
        (config, "assume_static_by_default", False),
        (config, "specialize_int", False),
        # When we unspecialize float, we wobble tests by changing
        # the op count since previously we would just specialize and constant
        # fold floats into the graph, whereas when we unspecialize we will have
        # ops for item, add, and all other tensorified operations. Since these
        # tests really aren't testing that, we purposely specialize floats here.
        (config, "specialize_float", True),
        (fx_config, "translation_validation", TEST_Z3),
        (fx_config, "check_shape_env_recorded_events", True),
        (fx_config, "validate_shape_env_version_key", True),
        xfail_prop="_expected_failure_dynamic",
    )

    test_classes[test_class.__name__] = test_class
    # REMOVING THIS LINE WILL STOP TESTS FROM RUNNING
    globals()[test_class.__name__] = test_class
    test_class.__module__ = __name__
    return test_class


tests = [
    test_closures.ClosureTests,
    test_ctx_manager.CtxManagerTests,
    test_ctx_manager_autocast.CtxManagerAutocastTests,
    test_ctx_manager_graph_breaks.CtxManagerGraphBreakTests,
    test_ctx_manager_user_defined.UserDefinedCtxManagerTests,
    test_ctx_manager_sourceless.SourcelessCtxManagerTests,
    test_ctx_manager_functorch.FunctorchCtxManagerTests,
    test_dataclasses.DataclassTests,
    test_functions.FunctionTests,
    test_functions_math.FunctionMathTests,
    test_functions_partial.FunctionPartialTests,
    test_functions_wrappers.FunctionWrapperTests,
    test_functions_iter.FunctionIterTests,
    test_functions_descriptors.FunctionDescriptorTests,
    test_functions_methods.FunctionMethodTests,
    test_functions_dict.FunctionDictTests,
    test_functions_sequences.FunctionSequenceTests,
    test_functions_operator.FunctionOperatorTests,
    test_functions_size.FunctionSizeTests,
    test_guards.GuardTests,
    test_itertools.ItertoolsTests,
    test_list.SequenceTracingTests,
    test_misc.MiscTests,
    test_misc_copy.CopyTests,
    test_misc_descriptors.DescriptorTests,
    test_misc_dynamic_sources.DynamicSourcesTests,
    test_misc_isinstance.IsinstanceTests,
    test_misc_mark_dynamic.MarkDynamicTests,
    test_misc_setattr.SetattrTests,
    test_misc_torch_check.TorchCheckTests,
    test_misc_shape_env.ShapeEnvRecordingTests,
    test_misc_build_class.BuildClassTests,
    test_misc_builtins.BuiltinTests,
    test_misc_constant_folding.ConstantFoldingTests,
    test_misc_global_state.GlobalStateTests,
    test_misc_grad.GradTests,
    test_misc_unbacked.UnbackedTests,
    test_misc_cache_entries.CacheEntryTests,
    test_misc_sizes.SizeTests,
    test_misc_iterators.IteratorTests,
    test_misc_user_classes.UserClassTests,
    test_misc_getattr.GetattrTests,
    test_misc_mappings.MappingTests,
    test_namedtuples.NamedTupleTests,
    test_numpy.NumpyTests,
    test_repros.ReproTests,
    test_repros_models.ReproModelTests,
    test_repros_out.ReproOutTests,
    test_repros_mutation.ReproMutationTests,
    test_repros_dynamic_shapes.ReproDynamicShapeTests,
    test_repros_classes.ReproClassTests,
    test_repros_weakref.ReproWeakrefTests,
    test_repros_nn_module.ReproNNModuleTests,
    test_repros_containers.ReproContainerTests,
    test_repros_eval_frame.ReproEvalFrameTests,
    test_repros_autograd.ReproAutogradTests,
    test_repros_graph_break.ReproGraphBreakTests,
    test_modules.NNModuleTests,
    test_export.ExportTests,
    test_export_assume_constant.ExportAssumeConstantTests,
    test_export_constraints.ExportConstraintTests,
    test_export_metadata.ExportMetadataTests,
    test_export_cond.ExportCondTests,
    test_export_inputs_outputs.ExportInputOutputTests,
    test_sets.SetTracingTests,
    test_subgraphs.SubGraphTests,
    test_higher_order_ops.HigherOrderOpTests,
    test_higher_order_ops.FuncTorchHigherOrderOpTests,
    test_higher_order_ops_vmap.FuncTorchVmapTests,
    test_higher_order_ops_grad.FuncTorchGradTests,
    test_higher_order_ops_jacobian.FuncTorchJacobianTests,
    test_higher_order_ops_jvp_vjp.FuncTorchJvpVjpTests,
    test_aot_autograd.AotAutogradFallbackTests,
    test_sdpa.TestSDPA,
]
tests.extend(test_functions.get_function_device_test_classes())
for test in tests:
    make_dynamic_cls(test)
del test

# Test takes too long ~700s as of 414a1fd29f04d06e41b7f895368dd1f83a4be29d
DynamicShapesExportTests.test_retracibility_dynamic_shapes = slowTest(  # noqa: F821
    DynamicShapesExportTests.test_retracibility_dynamic_shapes  # noqa: F821
)
# Also take more than 30m as of 15cc9f2e7e7b2b175f24755925dc38d4d430905d
DynamicShapesExportTests.test_retracibility_dict_container_inp_out_dynamic_shapes = slowTest(  # noqa: F821
    DynamicShapesExportTests.test_retracibility_dict_container_inp_out_dynamic_shapes  # noqa: F821
)
DynamicShapesExportTests.test_retracibility_nested_list_out_dynamic_shapes = slowTest(  # noqa: F821
    DynamicShapesExportTests.test_retracibility_nested_list_out_dynamic_shapes  # noqa: F821
)

DynamicShapesMiscTests.test_torch_size_tensor_index_scalar_constant_dynamic_shapes = periodic(  # noqa: F821
    DynamicShapesMiscTests.test_torch_size_tensor_index_scalar_constant_dynamic_shapes  # noqa: F821
)

# Skip test_recursion_depth_guards on s390x due to recursion depth issues
DynamicShapesMiscTests.test_recursion_depth_guards_dynamic_shapes = unittest.skipIf(  # noqa: F821
    IS_S390X,
    "test_recursion_depth_guards_nested_graph_breaks fails on s390x and python 3.12",
)(DynamicShapesMiscTests.test_recursion_depth_guards_dynamic_shapes)  # noqa: F821

if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    if not TEST_Z3:
        warnings.warn(
            "translation validation is off. "
            "Testing with translation validation requires Z3."
        )

    run_tests()
