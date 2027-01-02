# Owner(s): ["module: dynamo"]
import unittest

import torch
import torch._dynamo.test_case
import torch._dynamo.testing
from torch._dynamo.testing import make_test_cls_with_patches


try:
    from . import (
        test_activation_checkpointing,
        test_closures,
        test_comprehensions,
        test_ctx_manager,
        test_ctx_manager_autocast,
        test_ctx_manager_functorch,
        test_ctx_manager_graph_breaks,
        test_ctx_manager_sourceless,
        test_ctx_manager_user_defined,
        test_dataclasses,
        test_decorators,
        test_dicts,
        test_dicts_canonical_graph,
        test_dicts_dunder_dict,
        test_dicts_guards,
        test_dicts_ordereddict_defaultdict,
        test_dicts_subclasses,
        test_dicts_views,
        test_exceptions,
        test_functions,
        test_functions_attributes,
        test_functions_descriptors,
        test_functions_dict,
        test_functions_full,
        test_functions_iter,
        test_functions_local_classes,
        test_functions_math,
        test_functions_methods,
        test_functions_operator,
        test_functions_partial,
        test_functions_sequences,
        test_functions_size,
        test_functions_wrappers,
        test_global,
        test_guards,
        test_hooks,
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
        test_recompiles,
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
        test_sets,
        test_subgraphs,
        test_unspec,
    )
except ImportError:
    import test_activation_checkpointing
    import test_closures
    import test_comprehensions
    import test_ctx_manager
    import test_ctx_manager_autocast
    import test_ctx_manager_functorch
    import test_ctx_manager_graph_breaks
    import test_ctx_manager_sourceless
    import test_ctx_manager_user_defined
    import test_dataclasses
    import test_decorators
    import test_dicts
    import test_dicts_canonical_graph
    import test_dicts_dunder_dict
    import test_dicts_guards
    import test_dicts_ordereddict_defaultdict
    import test_dicts_subclasses
    import test_dicts_views
    import test_exceptions
    import test_functions
    import test_functions_attributes
    import test_functions_descriptors
    import test_functions_dict
    import test_functions_full
    import test_functions_iter
    import test_functions_local_classes
    import test_functions_math
    import test_functions_methods
    import test_functions_operator
    import test_functions_partial
    import test_functions_sequences
    import test_functions_size
    import test_functions_wrappers
    import test_global
    import test_guards
    import test_hooks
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
    import test_recompiles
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
    import test_sets
    import test_subgraphs
    import test_unspec


test_classes = {}


def make_nested_cls(cls, *extra_patches):
    config = torch._dynamo.config

    test_class = make_test_cls_with_patches(
        cls,
        "NestedGraphBreaks",
        "_nested_graph_breaks",
        (config, "nested_graph_breaks", True),
        (config, "debug_force_nested_calls", True),
        (config, "debug_disable_compile_counter", True),
        *extra_patches,
        xfail_prop="_expected_failure_nested_graph_breaks",
    )

    test_classes[test_class.__name__] = test_class
    # REMOVING THIS LINE WILL STOP TESTS FROM RUNNING
    globals()[test_class.__name__] = test_class
    test_class.__module__ = __name__


tests = [
    getattr(
        test_activation_checkpointing, "ActivationCheckpointingViaTagsTestsCUDA", None
    ),
    test_closures.ClosureTests,
    test_comprehensions.ComprehensionTests,
    test_ctx_manager.CtxManagerTests,
    test_ctx_manager_autocast.CtxManagerAutocastTests,
    test_ctx_manager_graph_breaks.CtxManagerGraphBreakTests,
    test_ctx_manager_user_defined.UserDefinedCtxManagerTests,
    test_ctx_manager_sourceless.SourcelessCtxManagerTests,
    test_ctx_manager_functorch.FunctorchCtxManagerTests,
    test_dataclasses.DataclassTests,
    test_decorators.DecoratorTests,
    test_dicts.DictTests,
    test_dicts_canonical_graph.CanonicalGraphTests,
    test_dicts_dunder_dict.DunderDictTests,
    test_dicts_guards.DictRecompileTests,
    test_dicts_ordereddict_defaultdict.OrderedDictDefaultDictTests,
    test_dicts_subclasses.DictSubclassTests,
    test_dicts_views.DictViewTests,
    test_exceptions.ExceptionTests,
    test_functions.FunctionTests,
    test_functions.DefaultsTests,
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
    test_functions_attributes.FunctionAttributeTests,
    test_functions_local_classes.LocalClassTests,
    test_functions_full.FullFillValueTests,
    test_global.TestGlobals,
    test_guards.GuardTests,
    test_hooks.HooksTests,
    test_itertools.ItertoolsTests,
    test_list.TupleTests,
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
    test_modules.NNModuleTests,
    test_namedtuples.NamedTupleTests,
    test_numpy.NumpyTests,
    test_recompiles.RecompileTests,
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
    test_sets.SetTracingTests,
    test_subgraphs.SubGraphTests,
]
tests.extend(test_functions.get_function_device_test_classes())

test = None
for test in tests:
    if not test:
        continue
    make_nested_cls(test)

del test

# Wrap the class under its @config.patch decorator and reapply that patch per test
make_nested_cls(
    test_unspec.UnspecTests.__bases__[0],
    *((torch._dynamo.config, k, v) for k, v in test_unspec.UNSPEC_CONFIG.items()),
)

# Bind generated classes so static checkers see the names.
NestedGraphBreaksClosureTests = test_classes["NestedGraphBreaksClosureTests"]
NestedGraphBreaksDecoratorTests = test_classes["NestedGraphBreaksDecoratorTests"]
NestedGraphBreaksDefaultsTests = test_classes["NestedGraphBreaksDefaultsTests"]
NestedGraphBreaksFunctionMethodTests = test_classes[
    "NestedGraphBreaksFunctionMethodTests"
]
NestedGraphBreaksFunctionTests = test_classes["NestedGraphBreaksFunctionTests"]
NestedGraphBreaksGuardTests = test_classes["NestedGraphBreaksGuardTests"]
NestedGraphBreaksMiscTests = test_classes["NestedGraphBreaksMiscTests"]
NestedGraphBreaksCacheEntryTests = test_classes["NestedGraphBreaksCacheEntryTests"]
NestedGraphBreaksReproTests = test_classes["NestedGraphBreaksReproTests"]
NestedGraphBreaksSubGraphTests = test_classes["NestedGraphBreaksSubGraphTests"]
NestedGraphBreaksTupleTests = test_classes["NestedGraphBreaksTupleTests"]
NestedGraphBreaksUnspecTests = test_classes["NestedGraphBreaksUnspecTests"]

xfails = [
    # variable naming issues (debug_force_nested_calls changes L['x'] to L['args'][0])
    NestedGraphBreaksMiscTests.test_flat_name_to_original_fqn_nested_graph_breaks,
    NestedGraphBreaksMiscTests.test_compare_shapes_with_constant_nested_graph_breaks,
    NestedGraphBreaksGuardTests.test_guard_failure_fn2_nested_graph_breaks,
    NestedGraphBreaksGuardTests.test_guard_failure_fn_shape_control_nested_graph_breaks,
    NestedGraphBreaksGuardTests.test_guard_filter_fn_by_name_and_value_nested_graph_breaks,
    NestedGraphBreaksGuardTests.test_guard_sym_node_fstring_when_used_nested_graph_breaks,
    NestedGraphBreaksMiscTests.test_replay_side_effects_config_nested_graph_breaks,
    NestedGraphBreaksMiscTests.test_replay_side_effects_model_attr_nested_graph_breaks,
    # caching_precompile initializes the package before debug_force_nested_calls
    # replaces the top frame, so the package is keyed to a different code object
    NestedGraphBreaksCacheEntryTests.test_cache_entry_survives_reset_getter_debug_isolate_recompiles_False_nested_graph_breaks,
    NestedGraphBreaksCacheEntryTests.test_cache_entry_survives_reset_getter_debug_isolate_recompiles_True_nested_graph_breaks,
    NestedGraphBreaksCacheEntryTests.test_cache_entry_survives_reset_getter_region_isolate_recompiles_False_nested_graph_breaks,
    NestedGraphBreaksCacheEntryTests.test_cache_entry_survives_reset_getter_region_isolate_recompiles_True_nested_graph_breaks,
    NestedGraphBreaksCacheEntryTests.test_dynamo_cache_move_to_front_nested_graph_breaks,
    NestedGraphBreaksCacheEntryTests.test_dynamo_reset_clears_cache_nested_graph_breaks,
    NestedGraphBreaksCacheEntryTests.test_fail_on_recompile_error_message_nested_graph_breaks,
    NestedGraphBreaksCacheEntryTests.test_get_cache_entry_nested_graph_breaks,
    NestedGraphBreaksCacheEntryTests.test_precompile_entries_nested_graph_breaks,
    NestedGraphBreaksCacheEntryTests.test_precompile_entry_hit_nested_graph_breaks,
    NestedGraphBreaksCacheEntryTests.test_precompile_entry_survives_reset_nested_graph_breaks,
    NestedGraphBreaksCacheEntryTests.test_precompile_fail_on_recompile_nested_graph_breaks,
    NestedGraphBreaksDecoratorTests.test_compile_staticmethod_caching_precompile_nested_graph_breaks,
    NestedGraphBreaksDecoratorTests.test_compile_class_caching_precompile_nested_graph_breaks,
    NestedGraphBreaksDecoratorTests.test_refuse_recompile_with_nonrecursive_disable_nested_graph_breaks,
    NestedGraphBreaksMiscTests.test_torch_guards_stack_frame_register_inlining_deep_nested_graph_breaks,
    NestedGraphBreaksMiscTests.test_torch_guards_stack_frame_register_inlining_nested_graph_breaks,
    # differing op_count
    NestedGraphBreaksClosureTests.test_nested_closure_nested_graph_breaks,
    # debug_force_nested_calls tries to inline skipped functions
    NestedGraphBreaksTupleTests.test_binop_add_nested_graph_breaks,
    NestedGraphBreaksTupleTests.test_binop_imul_nested_graph_breaks,
    NestedGraphBreaksTupleTests.test_cmp_eq_nested_graph_breaks,
    NestedGraphBreaksTupleTests.test_cmp_greater_than_nested_graph_breaks,
    NestedGraphBreaksTupleTests.test_cmp_greater_than_or_equal_nested_graph_breaks,
    NestedGraphBreaksTupleTests.test_cmp_less_than_nested_graph_breaks,
    NestedGraphBreaksTupleTests.test_cmp_less_than_or_equal_nested_graph_breaks,
    NestedGraphBreaksTupleTests.test_cmp_ne_nested_graph_breaks,
    NestedGraphBreaksTupleTests.test___contains___nested_graph_breaks,
    NestedGraphBreaksTupleTests.test_count_nested_graph_breaks,
    NestedGraphBreaksTupleTests.test___getitem___nested_graph_breaks,
    NestedGraphBreaksTupleTests.test_index_nested_graph_breaks,
    NestedGraphBreaksTupleTests.test___iter___nested_graph_breaks,
    NestedGraphBreaksTupleTests.test_list_mul_constant_tuple_nested_graph_breaks,
    # generate_pycode cannot reconstruct a GetItemSource, which is what
    # debug_force_nested_calls sources the wrapped frame's *args by
    NestedGraphBreaksFunctionMethodTests.test_method_vt_reconstruct_pycode_nested_graph_breaks,
    # bytecode codegen issues with nested graph breaks
    NestedGraphBreaksDefaultsTests.test_frozenset_reconstruction2_nested_graph_breaks,
    # correctness issues due to debug_force_nested_calls wrapping
    NestedGraphBreaksDecoratorTests.test_fullgraph_eval_frame_override_nested_graph_breaks,
    NestedGraphBreaksDecoratorTests.test_torch_guards_stack_frame_register_inlining_disable_nested_graph_breaks,
    NestedGraphBreaksSubGraphTests.test_resume_paths_join_nested_graph_breaks,
]

case = None

for case in xfails:
    unittest.expectedFailure(case)

del case, xfails

if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
