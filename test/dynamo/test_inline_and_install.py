# Owner(s): ["module: dynamo"]

from torch._dynamo import config
from torch._dynamo.testing import make_test_cls_with_patches


try:
    from . import (
        test_export,
        test_export_assume_constant,
        test_export_cond,
        test_export_constraints,
        test_export_inputs_outputs,
        test_export_metadata,
    )
except ImportError:
    import test_export
    import test_export_assume_constant
    import test_export_cond
    import test_export_constraints
    import test_export_inputs_outputs
    import test_export_metadata


test_classes = {}


def make_dynamic_cls(cls):
    suffix = "_inline_and_install"

    cls_prefix = "InlineAndInstall"

    test_class = make_test_cls_with_patches(
        cls,
        cls_prefix,
        suffix,
        (config, "install_free_tensors", True),
        xfail_prop="_expected_failure_inline_and_install",
    )

    test_classes[test_class.__name__] = test_class
    # REMOVING THIS LINE WILL STOP TESTS FROM RUNNING
    globals()[test_class.__name__] = test_class
    test_class.__module__ = __name__
    return test_class


tests = [
    test_export.ExportTests,
    test_export_assume_constant.ExportAssumeConstantTests,
    test_export_constraints.ExportConstraintTests,
    test_export_metadata.ExportMetadataTests,
    test_export_cond.ExportCondTests,
    test_export_inputs_outputs.ExportInputOutputTests,
]
for test in tests:
    make_dynamic_cls(test)
del test

if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
