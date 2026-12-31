# mypy: ignore-errors

import copy
import gc
import inspect
import logging
import os
import runpy
import sys
import threading
import unittest
from collections import namedtuple
from collections.abc import Callable, Iterable, Mapping, Sequence
from enum import Enum
from functools import partial, wraps
from typing import Any, ClassVar, Concatenate, TypeVar
from typing_extensions import override, ParamSpec

import torch
from torch._inductor.utils import GPU_TYPES
from torch._utils import _is_privateuse1_backend_available
from torch.testing._internal.common_cuda import (
    _get_torch_cuda_version,
    _get_torch_hipblaslt_version,
    _get_torch_rocm_version,
    IS_MIG,
    TEST_CUSPARSE_GENERIC,
    TEST_HIPSPARSE_GENERIC,
)
from torch.testing._internal.common_dtype import get_all_dtypes
from torch.testing._internal.common_utils import (
    _omit_skipped_tests,
    _TestParametrizer,
    _uses_default_test_setup,
    add_skip_condition,
    clear_tracked_input,
    compose_parametrize_fns,
    decorateIf,
    dtype_name,
    get_tracked_input,
    IS_FBCODE,
    IS_MACOS,
    IS_REMOTE_GPU,
    IS_S390X,
    IS_SANDCASTLE,
    IS_WINDOWS,
    NATIVE_DEVICES,
    PRINT_REPRO_ON_FAILURE,
    skipCUDANonDefaultStreamIf,
    skipIfTorchDynamo,
    TEST_HPU,
    TEST_MKL,
    TEST_MPS,
    TEST_WITH_ASAN,
    TEST_WITH_MIOPEN_SUGGEST_NHWC,
    TEST_WITH_MTIA,
    TEST_WITH_ROCM,
    TEST_WITH_TORCHINDUCTOR,
    TEST_WITH_TSAN,
    TEST_WITH_UBSAN,
    TEST_XPU,
    TestCase,
    validate_test_name,
)


_T = TypeVar("_T")
_P = ParamSpec("_P")

try:
    import psutil  # type: ignore[import]

    HAS_PSUTIL = True
except ModuleNotFoundError:
    HAS_PSUTIL = False
    psutil = None

log = logging.getLogger(__name__)

# Note [Writing Test Templates]
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# This note was written shortly after the PyTorch 1.9 release.
# If you notice it's out-of-date or think it could be improved then please
# file an issue.
#
# PyTorch has its own framework for instantiating test templates. That is, for
#   taking test classes that look similar to unittest or pytest
#   compatible test classes and optionally doing the following:
#
#     - instantiating a version of the test class for each available device type
#         (often the CPU, CUDA, and META device types)
#     - further instantiating a version of each test that's always specialized
#         on the test class's device type, and optionally specialized further
#         on datatypes or operators
#
# This functionality is similar to pytest's parametrize functionality
#   (see https://docs.pytest.org/en/6.2.x/parametrize.html), but with considerable
#   additional logic that specializes the instantiated test classes for their
#   device types (see CPUTestBase and CUDATestBase below), supports a variety
#   of composable decorators that allow for test filtering and setting
#   tolerances, and allows tests parametrized by operators to instantiate
#   only the subset of device type x dtype that operator supports.
#
# This framework was built to make it easier to write tests that run on
#   multiple device types, multiple datatypes (dtypes), and for multiple
#   operators. It's also useful for controlling which tests are run. For example,
#   only tests that use a CUDA device can be run on platforms with CUDA.
#   Let's dive in with an example to get an idea for how it works:
#
# --------------------------------------------------------
# A template class (looks like a regular unittest TestCase)
# class TestClassFoo(TestCase):
#
#   # A template test that can be specialized with a device
#   # NOTE: this test case is not runnable by unittest or pytest because it
#   #   accepts an extra positional argument, "device", that they do not understand
#   def test_bar(self, device):
#     pass
#
# # Function that instantiates a template class and its tests
# instantiate_device_type_tests(TestCommon, globals())
# --------------------------------------------------------
#
# In the above code example we see a template class and a single test template
#   that can be instantiated with a device. The function
#   instantiate_device_type_tests(), called at file scope, instantiates
#   new test classes, one per available device type, and new tests in those
#   classes from these templates. It actually does this by removing
#   the class TestClassFoo and replacing it with classes like TestClassFooCPU
#   and TestClassFooCUDA, instantiated test classes that inherit from CPUTestBase
#   and CUDATestBase respectively. Additional device types, like XLA,
#   (see https://github.com/pytorch/xla) can further extend the set of
#   instantiated test classes to create classes like TestClassFooXLA.
#
# The test template, test_bar(), is also instantiated. In this case the template
#   is only specialized on a device, so (depending on the available device
#   types) it might become test_bar_cpu() in TestClassFooCPU and test_bar_cuda()
#   in TestClassFooCUDA. We can think of the instantiated test classes as
#   looking like this:
#
# --------------------------------------------------------
# # An instantiated test class for the CPU device type
# class TestClassFooCPU(CPUTestBase):
#
#   # An instantiated test that calls the template with the string representation
#   #   of a device from the test class's device type
#   def test_bar_cpu(self):
#     test_bar(self, 'cpu')
#
# # An instantiated test class for the CUDA device type
# class TestClassFooCUDA(CUDATestBase):
#
#   # An instantiated test that calls the template with the string representation
#   #   of a device from the test class's device type
#   def test_bar_cuda(self):
#     test_bar(self, 'cuda:0')
# --------------------------------------------------------
#
# These instantiated test classes ARE discoverable and runnable by both
#   unittest and pytest. One thing that may be confusing, however, is that
#   attempting to run "test_bar" will not work, despite it appearing in the
#   original template code. This is because "test_bar" is no longer discoverable
#   after instantiate_device_type_tests() runs, as the above snippet shows.
#   Instead "test_bar_cpu" and "test_bar_cuda" may be run directly, or both
#   can be run with the option "-k test_bar".
#
# Removing the template class and adding the instantiated classes requires
#   passing "globals()" to instantiate_device_type_tests(), because it
#   edits the file's Python objects.
#
# As mentioned, tests can be additionally parametrized on dtypes or
#   operators. Datatype parametrization uses the @dtypes decorator and
#   require a test template like this:
#
# --------------------------------------------------------
# # A template test that can be specialized with a device and a datatype (dtype)
# @dtypes(torch.float32, torch.int64)
# def test_car(self, device, dtype)
#   pass
# --------------------------------------------------------
#
# If the CPU and CUDA device types are available this test would be
#   instantiated as 4 tests that cover the cross-product of the two dtypes
#   and two device types:
#
#     - test_car_cpu_float32
#     - test_car_cpu_int64
#     - test_car_cuda_float32
#     - test_car_cuda_int64
#
# The dtype is passed as a torch.dtype object.
#
# Tests parametrized on operators (actually on OpInfos, more on that in a
#   moment...) use the @ops decorator and require a test template like this:
# --------------------------------------------------------
# # A template test that can be specialized with a device, dtype, and OpInfo
# @ops(op_db)
# def test_car(self, device, dtype, op)
#   pass
# --------------------------------------------------------
#
# See the documentation for the @ops decorator below for additional details
#   on how to use it and see the note [OpInfos] in
#   common_methods_invocations.py for more details on OpInfos.
#
# A test parametrized over the entire "op_db", which contains hundreds of
#   OpInfos, will likely have hundreds or thousands of instantiations. The
#   test will be instantiated on the cross-product of device types, operators,
#   and the dtypes the operator supports on that device type. The instantiated
#   tests will have names like:
#
#     - test_car_add_cpu_float32
#     - test_car_sub_cuda_int64
#
# The first instantiated test calls the original test_car() with the OpInfo
#   for torch.add as its "op" argument, the string 'cpu' for its "device" argument,
#   and the dtype torch.float32 for its "dtype" argument. The second instantiated
#   test calls the test_car() with the OpInfo for torch.sub, a CUDA device string
#   like 'cuda:0' or 'cuda:1' for its "device" argument, and the dtype
#   torch.int64 for its "dtype argument."
#
# In addition to parametrizing over device, dtype, and ops via OpInfos, the
#   @parametrize decorator is supported for arbitrary parametrizations:
# --------------------------------------------------------
# # A template test that can be specialized with a device, dtype, and value for x
# @parametrize("x", range(5))
# def test_car(self, device, dtype, x)
#   pass
# --------------------------------------------------------
#
# See the documentation for @parametrize in common_utils.py for additional details
#   on this. Note that the instantiate_device_type_tests() function will handle
#   such parametrizations; there is no need to additionally call
#   instantiate_parametrized_tests().
#
# Clever test filtering can be very useful when working with parametrized
#   tests. "-k test_car" would run every instantiated variant of the test_car()
#   test template, and "-k test_car_add" runs every variant instantiated with
#   torch.add.
#
# It is important to use the passed device and dtype as appropriate. Use
#   helper functions like make_tensor() that require explicitly specifying
#   the device and dtype so they're not forgotten.
#
# Test templates can use a variety of composable decorators to specify
#   additional options and requirements, some are listed here:
#
#     - @deviceCountAtLeast(<minimum number of devices to run test with>)
#         Passes a list of strings representing all available devices of
#         the test class's device type as the test template's "device" argument.
#         If there are fewer devices than the value passed to the decorator
#         the test is skipped.
#     - @dtypes(<list of tuples of dtypes>)
#         In addition to accepting multiple dtypes, the @dtypes decorator
#         can accept a sequence of tuple pairs of dtypes. The test template
#         will be called with each tuple for its "dtype" argument.
#     - @onlyNativeDeviceTypes
#         Skips the test if the device is not a native device type (currently CPU, CUDA, Meta)
#     - @onlyCPU
#         Skips the test if the device is not a CPU device
#     - @onlyCUDA
#         Skips the test if the device is not a CUDA device
#     - @onlyMPS
#         Skips the test if the device is not a MPS device
#     - @skipCPUIfNoLapack
#         Skips the test if the device is a CPU device and LAPACK is not installed
#     - @skipCPUIfNoMkl
#         Skips the test if the device is a CPU device and MKL is not installed
#     - @skipCUDAIfNoMagma
#         Skips the test if the device is a CUDA device and MAGMA is not installed
#     - @skipCUDAIfRocm
#         Skips the test if the device is a CUDA device and ROCm is being used


# Note [Adding a Device Type]
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# To add a device type:
#
#   (1) Create a new "TestBase" extending DeviceTypeTestBase.
#       See CPUTestBase and CUDATestBase below.
#   (2) Define the "device_type" attribute of the base to be the
#       appropriate string.
#   (3) Add logic to this file that appends your base class to
#       device_type_test_bases when your device type is available.
#   (4) (Optional) Write setUpClass/tearDownClass class methods that
#       instantiate dependencies (see MAGMA in CUDATestBase).
#   (5) (Optional) Override the "instantiate_test" method for total
#       control over how your class creates tests.
#
# setUpClass is called AFTER tests have been created and BEFORE and ONLY IF
# they are run. This makes it useful for initializing devices and dependencies.


def _dtype_test_suffix(dtypes):
    """Returns the test suffix for a dtype, sequence of dtypes, or None."""
    if isinstance(dtypes, (list, tuple)):
        if len(dtypes) == 0:
            return ""
        return "_" + "_".join(dtype_name(d) for d in dtypes)
    elif dtypes:
        return f"_{dtype_name(dtypes)}"
    else:
        return ""


def _update_param_kwargs(param_kwargs, name, value):
    """Adds a kwarg with the specified name and value to the param_kwargs dict."""
    # Make name plural (e.g. devices / dtypes) if the value is composite.
    plural_name = f"{name}s"

    # Clear out old entries of the arg if any.
    if name in param_kwargs:
        del param_kwargs[name]
    if plural_name in param_kwargs:
        del param_kwargs[plural_name]

    if isinstance(value, (list, tuple)):
        param_kwargs[plural_name] = value
    elif value is not None:
        param_kwargs[name] = value

    # Leave param_kwargs as-is when value is None.


class Capability:
    """Structured namespace of device capability identifiers.

    Each constant is a ``"<category>.<name>"`` string. The inner classes group
    them by category so tests can reference capabilities as
    ``Capability.dtype.fp8`` instead of bare strings.

    Tests declare requirements with :func:`requires_capabilities`::

        @requires_capabilities(
            Capability.dtype.fp8, Capability.attention.flash_attention
        )
        def test_foo(self, device): ...

    Device test bases declare what they support by overriding
    :meth:`DeviceTypeTestBase._capabilities` with the same constants as keys.
    """

    class dtype:
        """Data type capabilities (fp8, bf16, etc.)."""

        fp8 = "dtype.fp8"
        bf16 = "dtype.bf16"

    class attention:
        """Attention backend capabilities."""

        flash_attention = "attention.flash_attention"
        mem_efficient_attention = "attention.mem_efficient_attention"
        flex_attention = "attention.flex_attention"


class DeviceTypeTestBase(TestCase):
    _device_type_at_collection: ClassVar[str | None] = None
    _default_test_setup_at_collection: ClassVar[tuple[type, type, Any, Any] | None] = (
        None
    )
    device_type: str = "generic_device_type"

    _device_base: ClassVar[type["DeviceTypeTestBase"] | None] = None

    # When True, @onlyOn-based decorators (@onlyCUDA, @onlyMPS, etc.) will not
    # skip tests for this device type. This is a pragmatic short-term solution to
    # allow PrivateUse1 backends to run tests that are currently gated behind
    # device-specific decorators. It is intended to be used together with the
    # skip mechanism (see https://github.com/pytorch/pytorch/issues/177253).
    # In the longer term, we are incrementally migrating accelerator tests to be
    # device-generic and removing @onlyCUDA on tests that should be device-generic.
    bypass_device_restrictions: bool = False

    # Decorators and skips to apply to tests that are parametrized by ops.
    # Keys are OpInfo.full_name (e.g. "op" or "linalg.norm"), NOT OpInfo.name.
    # Note that OpInfo.full_name and OpInfo.name have difference: OpInfo.full_name
    # includes the variant suffix (e.g., "div.floor_rounding") if it has, otherwise,
    # OpInfo.full_name identical to OpInfo.name.
    # These are intentionally placed on DeviceTypeTestBase (rather than solely on
    # PrivateUse1TestBase) so that in-tree backends can adopt the same mechanism
    # in the future.
    op_overrides = None  # type: Optional[dict[str, list[DecorateInfo]]]

    # An optional mechanism to limit which ops generate test variants.
    # When set, only ops whose full_name is in this collection will generate tests.
    # This is useful for less mature backends that only implement a few operators.
    # Keys are OpInfo.full_name (e.g. "add", "mul", "linalg.norm").
    # If None (default), all ops in the @ops decorator's op_list generate variants.
    op_allowlist = None  # type: Optional[Collection[str]]

    # Decorators and skips to apply to tests that are parametrized by modules.
    # Keys are ModuleInfo.name (e.g. "nn.Linear", "nn.Conv2d"). Unlike OpInfo,
    # ModuleInfo has no variant concept, so there is no "full_name" distinction.
    module_overrides = None  # type: Optional[dict[str, list[DecorateInfo]]]

    # An optional mechanism to limit which modules generate test variants.
    # When set, only modules whose name is in this collection will generate tests.
    # Keys are ModuleInfo.name (e.g. "nn.Linear", "nn.Conv2d").
    # If None (default), all modules in the @modules decorator's module_info_list
    # generate variants.
    module_allowlist = None  # type: Optional[Collection[str]]

    # An optional skip mechanism built upon instantiate_device_type_tests(),
    # designed to filter generated tests at different granularities.
    #
    # Supported exclusions:
    #   - Exclude an entire test class
    #   - Exclude specific test methods within a class
    #   - Exclude specific @dtypes/@dtypesIf-generated dtype variants of a
    #     test method
    #
    # Format:
    #
    #   test_exclusions = {
    #       # Exclude all generated variants in the class.
    #       "TestClassA": "*",
    #
    #       # Simple form: exclude all generated variants of specific methods.
    #       "TestClassB": ["test_a", "test_b"],
    #
    #       # Advanced form: supports both unconditional method exclusions
    #       # and fine-grained generated variant exclusions (e.g. by dtype).
    #       "TestClassC": {
    #           "test_a": "*",
    #           "test_b": {
    #               "dtypes": [torch.float32],
    #           },
    #       },
    #   }
    #
    # Note:
    #   Conditional filtering currently only supports per-method dtype-based
    #   filtering for variants generated from @dtypes and @dtypesIf decorators
    #   in the unified mapping form. Class-level dtype exclusions are not
    #   supported.
    #   A tuple/list dtype variant is excluded if any dtype in the variant is
    #   listed in the method's excluded dtypes.
    #   @ops-generated dtype variants and other parametrized arguments are
    #   ignored for now.
    test_exclusions: ClassVar[dict[str, Any] | None] = None

    # Returns the capability map used by @requires_capabilities.
    # Subclasses (CPUTestBase, CUDATestBase, etc.) override _capabilities() to
    # declare supported capabilities. This method evaluates the support checks.
    @classmethod
    def get_capabilities(cls) -> dict[str, bool]:
        return {k: bool(fn()) for k, fn in cls._capabilities().items()}

    # Returns a capability map from capability identifier to a callable that
    # determines whether the current device supports it.
    @classmethod
    def _capabilities(cls) -> dict[str, Callable[[], bool]]:
        return {}

    # Flag to disable test suite early due to unrecoverable error such as CUDA error.
    _stop_test_suite = False

    # Precision is a thread-local setting since it may be overridden per test
    _tls = threading.local()
    _tls.precision = TestCase._precision
    _tls.rel_tol = TestCase._rel_tol

    @property
    def precision(self):
        return self._tls.precision

    @precision.setter
    def precision(self, prec):
        self._tls.precision = prec

    @property
    def rel_tol(self):
        return self._tls.rel_tol

    @rel_tol.setter
    def rel_tol(self, prec):
        self._tls.rel_tol = prec

    @classmethod
    def _resolved_device_type(cls):
        # PrivateUse1TestBase.device_type stays "privateuse1" until its first
        # setUpClass(), which runs after the first variant is parametrized.
        if cls.device_type == "privateuse1":
            return torch._C._get_privateuse1_backend_name()
        return cls.device_type

    @classmethod
    def _apply_class_overrides(cls, info_dict, class_overrides):
        """Stamps each class_overrides decorator's device_type to this test
        base's device type and appends it to the matching entry of info_dict
        (keyed by OpInfo.full_name or ModuleInfo.name).
        """
        for name, decorators in class_overrides.items():
            for decorator in decorators:
                decorator.device_type = cls._resolved_device_type()
                # name may not be in info_dict if @ops()/@modules() has
                # restricted the list to a smaller set than overrides covers.
                if name in info_dict:
                    info_dict[name].decorators += (decorator,)

    @classmethod
    def _apply_op_overrides(cls, op_list, test=None):
        class_overrides = cls.op_overrides or {}
        test_overrides = {} if test is None else getattr(test, "_op_overrides", {})

        if not class_overrides and not test_overrides:
            return op_list

        op_dict = {op.full_name: op for op in copy.deepcopy(op_list)}
        if len(op_dict) != len(op_list):
            raise AssertionError("Duplicate op full_names in @ops op_list")

        cls._apply_class_overrides(op_dict, class_overrides)

        for op_name, decorators in test_overrides.items():
            for decorator in decorators:
                if op_name in op_dict:
                    op_dict[op_name].decorators += (decorator,)

        return list(op_dict.values())

    @classmethod
    def _apply_module_overrides(cls, module_info_list):
        class_overrides = cls.module_overrides or {}

        if not class_overrides:
            return module_info_list

        module_dict = {m.name: m for m in copy.deepcopy(module_info_list)}
        if len(module_dict) != len(module_info_list):
            raise AssertionError("Duplicate module names in @modules module_info_list")

        cls._apply_class_overrides(module_dict, class_overrides)

        return list(module_dict.values())

    # Returns a string representing the device that single device tests should use.
    # Note: single device tests use this device exclusively.
    @classmethod
    def get_primary_device(cls):
        return cls.device_type

    @classmethod
    def distributed_backend(cls) -> str:
        """
        Default distributed backend for this device type.
        """
        import torch.distributed as dist

        return dist.get_default_backend_for_device(cls.device_type)

    @classmethod
    def _get_test_exclusions(cls, test_class_name):
        test_exclusions = getattr(cls, "test_exclusions", None)
        if test_exclusions is not None and test_class_name in test_exclusions:
            return test_exclusions[test_class_name]
        return None

    @classmethod
    def _should_exclude(cls, test_class_name, *, test_name=None, dtype_variant=None):
        if test_name is None and dtype_variant is not None:
            raise AssertionError("dtype_variant requires test_name")

        exclusion_rule = cls._get_test_exclusions(test_class_name)
        if exclusion_rule is None:
            return False

        def _check_class():
            # "TestClassA": "*" — exclude all generated variants in the class.
            return exclusion_rule == "*"

        def _check_method():
            # "TestClassC": {"test_a": "*"} — exclude all generated variants of
            # a specific method.
            if isinstance(exclusion_rule, Mapping):
                return exclusion_rule.get(test_name) == "*"
            # "TestClassB": ["test_a", "test_b"] — simple form, exclude all
            # generated variants of specific methods.
            if isinstance(exclusion_rule, list):
                return test_name in exclusion_rule
            return False

        def _check_dtype():
            # "TestClassC": {"test_b": {"dtypes": [torch.float32]}} — exclude
            # specific dtype-generated variants of a method.
            if not isinstance(exclusion_rule, Mapping):
                return False
            method_exclusion = exclusion_rule.get(test_name)
            if not isinstance(method_exclusion, Mapping):
                return False
            excluded_dtypes = set(method_exclusion.get("dtypes", ()))
            if not excluded_dtypes:
                return False
            if isinstance(dtype_variant, (list, tuple)):
                return any(
                    component_dtype in excluded_dtypes
                    for component_dtype in dtype_variant
                )
            return dtype_variant in excluded_dtypes

        if test_name is None:
            return _check_class()
        if dtype_variant is None:
            return _check_method()
        return _check_dtype()

    @classmethod
    def _apply_op_allowlist(cls, op_list):
        """Filters op_list to only include ops declared in op_allowlist.

        If op_allowlist is None (default), no filtering is applied.
        If op_allowlist is set, only ops whose full_name is in the collection
        will generate test variants.

        Args:
            op_list: The list of OpInfo entries to filter.
        """
        if cls.op_allowlist is None:
            return op_list

        supported_set = set(cls.op_allowlist)
        return [op for op in op_list if op.full_name in supported_set]

    @classmethod
    def _apply_module_allowlist(cls, module_info_list):
        """Filters module_info_list to only include modules in module_allowlist.

        If module_allowlist is None (default), no filtering is applied.
        If module_allowlist is set, only modules whose name is in the collection
        will generate test variants.

        Args:
            module_info_list: The list of ModuleInfo entries to filter.
        """
        if cls.module_allowlist is None:
            return module_info_list

        supported_set = set(cls.module_allowlist)
        return [m for m in module_info_list if m.name in supported_set]

    @classmethod
    def _init_and_get_primary_device(cls):
        try:
            return cls.get_primary_device()
        except Exception:
            # For CUDATestBase, XPUTestBase, XLATestBase, and possibly others, the primary device won't be available
            # until setUpClass() sets it. Call that manually here if needed.
            if cls._device_base is not None:
                cls._device_base.setUpClass()
            else:
                cls.setUpClass()
            return cls.get_primary_device()

    # Returns a list of strings representing all available devices of this
    # device type. The primary device must be the first string in the list
    # and the list must contain no duplicates.
    # Note: UNSTABLE API. Will be replaced once PyTorch has a device generic
    #   mechanism of acquiring all available devices.
    @classmethod
    def get_all_devices(cls):
        return [cls.get_primary_device()]

    # Returns the dtypes the test has requested.
    # Prefers device-specific dtype specifications over generic ones.
    @classmethod
    def _get_dtypes(cls, test):
        if not hasattr(test, "dtypes"):
            return None

        default_dtypes = test.dtypes.get("all")
        msg = f"@dtypes is mandatory when using @dtypesIf however '{test.__name__}' didn't specify it"
        if default_dtypes is None:
            raise AssertionError(msg)

        return test.dtypes.get(cls.device_type, default_dtypes)

    def _get_precision_override(self, test, dtype):
        if not hasattr(test, "precision_overrides"):
            return self.precision
        return test.precision_overrides.get(dtype, self.precision)

    def _get_tolerance_override(self, test, dtype):
        if not hasattr(test, "tolerance_overrides"):
            return self.precision, self.rel_tol
        return test.tolerance_overrides.get(dtype, tol(self.precision, self.rel_tol))

    def _apply_precision_override_for_test(self, test, param_kwargs):
        dtype = param_kwargs.get("dtype")
        dtype = param_kwargs.get("dtypes", dtype)
        if dtype:
            self.precision = self._get_precision_override(test, dtype)
            self.precision, self.rel_tol = self._get_tolerance_override(test, dtype)

    @classmethod
    def set_test_configs(
        cls,
        *,
        op_overrides=None,
        op_allowlist=None,
        module_overrides=None,
        module_allowlist=None,
        test_exclusions=None,
    ):
        """
        Sets or resets the test configuration fields.

        WARNING: This method is designed to perform a FULL replacement of the
        current configuration. Calling this method without any arguments will
        act as a "reset", clearing all stored configurations back to their
        default `None` state.
        """
        cls.op_overrides = op_overrides
        cls.op_allowlist = op_allowlist
        cls.module_overrides = module_overrides
        cls.module_allowlist = module_allowlist
        cls.test_exclusions = test_exclusions

    # Creates device-specific tests.
    @classmethod
    def instantiate_test(cls, name, test, *, generic_cls=None):
        def instantiate_test_helper(
            cls, name, *, test, param_kwargs=None, decorator_fn=lambda _: []
        ):
            # Add the device param kwarg if the test needs device or devices.
            param_kwargs = {} if param_kwargs is None else param_kwargs
            test_sig_params = inspect.signature(test).parameters
            fresh_device_list = False
            if "device" in test_sig_params or "devices" in test_sig_params:
                device_arg: str = cls._init_and_get_primary_device()
                if hasattr(test, "num_required_devices"):
                    getter = inspect.getattr_static(cls, "get_all_devices")
                    fresh_device_list = any(
                        getter is original for original in _NATIVE_DEVICE_GETTERS
                    )
                    device_arg = cls.get_all_devices()
                _update_param_kwargs(param_kwargs, "device", device_arg)

            # Apply decorators based on param kwargs.
            for decorator in decorator_fn(param_kwargs):
                test = decorator(test)

            # Constructs the test
            @wraps(test)
            def instantiated_test(self, param_kwargs=param_kwargs):
                # Sets precision and runs test
                # Note: precision is reset after the test is run
                guard_precision = self.precision
                guard_rel_tol = self.rel_tol
                try:
                    self._apply_precision_override_for_test(test, param_kwargs)
                    result = test(self, **param_kwargs)
                except RuntimeError as rte:
                    # check if rte should stop entire test suite.
                    self._stop_test_suite = self._should_stop_test_suite()
                    # Check if test has been decorated with `@expectedFailure`
                    # Using `__unittest_expecting_failure__` attribute, see
                    # https://github.com/python/cpython/blob/ffa505b580464/Lib/unittest/case.py#L164
                    # In that case, make it fail with "unexpected success" by suppressing exception
                    if (
                        getattr(test, "__unittest_expecting_failure__", False)
                        and self._stop_test_suite
                    ):
                        import sys

                        print(
                            "Suppressing fatal exception to trigger unexpected success",
                            file=sys.stderr,
                        )
                        return
                    # raise the runtime error as is for the test suite to record.
                    raise rte
                finally:
                    self.precision = guard_precision
                    self.rel_tol = guard_rel_tol

                return result

            if (
                fresh_device_list
                and generic_cls is not None
                and _uses_default_test_setup(generic_cls)
            ):
                if _device_type_at_collection(cls) is not None:
                    _record_device_count_skip(instantiated_test, test, param_kwargs)

            if hasattr(cls, name):
                raise AssertionError(f"Redefinition of test {name}")
            setattr(cls, name, instantiated_test)

        def default_parametrize_fn(test, generic_cls, device_cls):
            # By default, no parametrization is needed.
            yield (test, "", {}, lambda _: [])

        # Parametrization decorators set the parametrize_fn attribute on the test.
        parametrize_fn = getattr(test, "parametrize_fn", default_parametrize_fn)

        # If one of the @dtypes* decorators is present, also parametrize over the dtypes set by it.
        dtypes = cls._get_dtypes(test)
        if dtypes is not None:
            if generic_cls is not None:
                dtypes = tuple(
                    dtype
                    for dtype in dtypes
                    if not cls._should_exclude(
                        generic_cls.__name__, test_name=name, dtype_variant=dtype
                    )
                )

            if not dtypes:
                return

            def dtype_parametrize_fn(test, generic_cls, device_cls, dtypes=dtypes):
                for dtype in dtypes:
                    param_kwargs: dict[str, Any] = {}
                    _update_param_kwargs(param_kwargs, "dtype", dtype)

                    # Note that an empty test suffix is set here so that the dtype can be appended
                    # later after the device.
                    yield (test, "", param_kwargs, lambda _: [])

            parametrize_fn = compose_parametrize_fns(
                dtype_parametrize_fn, parametrize_fn
            )

        # Instantiate the parametrized tests.
        for (
            test,  # noqa: B020
            test_suffix,
            param_kwargs,
            decorator_fn,
        ) in parametrize_fn(test, generic_cls, cls):
            test_suffix = "" if test_suffix == "" else "_" + test_suffix
            cls_device_type = cls._resolved_device_type()
            device_suffix = "_" + cls_device_type

            # Note: device and dtype suffix placement
            # Special handling here to place dtype(s) after device according to test name convention.
            dtype_kwarg = None
            if "dtype" in param_kwargs or "dtypes" in param_kwargs:
                dtype_kwarg = (
                    param_kwargs["dtypes"]
                    if "dtypes" in param_kwargs
                    else param_kwargs["dtype"]
                )
            test_name = (
                f"{name}{test_suffix}{device_suffix}{_dtype_test_suffix(dtype_kwarg)}"
            )
            validate_test_name(test_name)

            instantiate_test_helper(
                cls=cls,
                name=test_name,
                test=test,
                param_kwargs=param_kwargs,
                decorator_fn=decorator_fn,
            )

    def run(self, result=None):
        super().run(result=result)
        # Early terminate test if _stop_test_suite is set.
        if self._stop_test_suite:
            result.stop()


class CPUTestBase(DeviceTypeTestBase):
    device_type = "cpu"

    # No critical error should stop CPU test suite
    def _should_stop_test_suite(self):
        return False

    @classmethod
    def _capabilities(cls):
        return {
            Capability.dtype.fp8: lambda: True,
            Capability.dtype.bf16: lambda: True,
            Capability.attention.flash_attention: lambda: True,
            Capability.attention.mem_efficient_attention: lambda: False,
            Capability.attention.flex_attention: lambda: (
                IS_FLEX_ATTENTION_CPU_PLATFORM_SUPPORTED
            ),
        }


class CUDATestBase(DeviceTypeTestBase):
    device_type = "cuda"
    _do_cuda_memory_leak_check = True
    _do_cuda_non_default_stream = True
    primary_device: ClassVar[str]
    cudnn_version: ClassVar[Any]
    no_magma: ClassVar[bool]
    no_cudnn: ClassVar[bool]

    def has_cudnn(self):
        return not self.no_cudnn

    @classmethod
    def _capabilities(cls):
        from torch.testing._internal.common_cuda import (
            PLATFORM_SUPPORTS_BF16,
            PLATFORM_SUPPORTS_FLASH_ATTENTION,
            PLATFORM_SUPPORTS_FP8,
            PLATFORM_SUPPORTS_MEM_EFF_ATTENTION,
        )

        return {
            Capability.dtype.fp8: lambda: PLATFORM_SUPPORTS_FP8,
            Capability.dtype.bf16: lambda: PLATFORM_SUPPORTS_BF16,
            Capability.attention.flash_attention: lambda: (
                PLATFORM_SUPPORTS_FLASH_ATTENTION
            ),
            Capability.attention.mem_efficient_attention: lambda: (
                PLATFORM_SUPPORTS_MEM_EFF_ATTENTION
            ),
            Capability.attention.flex_attention: lambda: (
                IS_FLEX_ATTENTION_CUDA_PLATFORM_SUPPORTED
            ),
        }

    @classmethod
    def get_primary_device(cls):
        return cls.primary_device

    @classmethod
    def get_all_devices(cls):
        primary_device_idx = int(cls.get_primary_device().split(":")[1])
        num_devices = torch.cuda.device_count()

        prim_device = cls.get_primary_device()
        cuda_str = "cuda:{0}"
        non_primary_devices = [
            cuda_str.format(idx)
            for idx in range(num_devices)
            if idx != primary_device_idx
        ]
        return [prim_device] + non_primary_devices

    @classmethod
    def setUpClass(cls):
        # has_magma shows up after cuda is initialized
        t = torch.ones(1).cuda()
        cls.no_magma = not torch.cuda.has_magma

        # Determines if cuDNN is available and its version
        cls.no_cudnn = not torch.backends.cudnn.is_acceptable(t)
        cls.cudnn_version = None if cls.no_cudnn else torch.backends.cudnn.version()

        # Acquires the current device as the primary (test) device
        cls.primary_device = f"cuda:{torch.cuda.current_device()}"


# See Note [Lazy Tensor tests in device agnostic testing]
lazy_ts_backend_init = False


class LazyTestBase(DeviceTypeTestBase):
    device_type = "lazy"

    def _should_stop_test_suite(self):
        return False

    @classmethod
    def setUpClass(cls):
        import torch._lazy
        import torch._lazy.metrics
        import torch._lazy.ts_backend

        global lazy_ts_backend_init
        if not lazy_ts_backend_init:
            # Need to connect the TS backend to lazy key before running tests
            torch._lazy.ts_backend.init()
            lazy_ts_backend_init = True


class MPSTestBase(DeviceTypeTestBase):
    device_type = "mps"
    primary_device: ClassVar[str]

    @classmethod
    def get_primary_device(cls):
        return cls.primary_device

    @classmethod
    def get_all_devices(cls):
        # currently only one device is supported on MPS backend
        prim_device = cls.get_primary_device()
        return [prim_device]

    @classmethod
    def setUpClass(cls):
        cls.primary_device = "mps:0"

    def _should_stop_test_suite(self):
        return False

    @classmethod
    @override
    def _get_dtypes(cls, test):
        dtypes = super()._get_dtypes(test)
        # MPS has no float64, so drop double-precision variants unless the test
        # asks for them explicitly with @dtypesIfMPS.
        if dtypes is None or cls.device_type in test.dtypes:
            return dtypes
        unsupported = (torch.float64, torch.complex128)
        return tuple(
            d
            for d in dtypes
            if not any(
                x in unsupported for x in (d if isinstance(d, (tuple, list)) else (d,))
            )
        )

    @classmethod
    def _capabilities(cls):
        return {
            Capability.dtype.fp8: lambda: False,
            Capability.dtype.bf16: lambda: True,
            Capability.attention.flash_attention: lambda: False,
            Capability.attention.mem_efficient_attention: lambda: False,
            Capability.attention.flex_attention: lambda: (
                IS_FLEX_ATTENTION_MPS_PLATFORM_SUPPORTED
            ),
        }


class XPUTestBase(DeviceTypeTestBase):
    device_type = "xpu"
    primary_device: ClassVar[str]

    @classmethod
    def _capabilities(cls):
        from torch.testing._internal.common_xpu import (
            PLATFORM_SUPPORTS_FLASH_ATTENTION_XPU,
        )

        return {
            Capability.dtype.fp8: lambda: True,
            Capability.dtype.bf16: lambda: True,
            Capability.attention.flash_attention: lambda: (
                PLATFORM_SUPPORTS_FLASH_ATTENTION_XPU
            ),
            Capability.attention.mem_efficient_attention: lambda: True,
            Capability.attention.flex_attention: lambda: (
                IS_FLEX_ATTENTION_XPU_PLATFORM_SUPPORTED
            ),
        }

    @classmethod
    def get_primary_device(cls):
        return cls.primary_device

    @classmethod
    def get_all_devices(cls):
        # currently only one device is supported on MPS backend
        primary_device_idx = int(cls.get_primary_device().split(":")[1])
        num_devices = torch.xpu.device_count()

        prim_device = cls.get_primary_device()
        xpu_str = "xpu:{0}"
        non_primary_devices = [
            xpu_str.format(idx)
            for idx in range(num_devices)
            if idx != primary_device_idx
        ]
        return [prim_device] + non_primary_devices

    @classmethod
    def setUpClass(cls):
        cls.primary_device = f"xpu:{torch.xpu.current_device()}"

    def _should_stop_test_suite(self):
        return False


class HPUTestBase(DeviceTypeTestBase):
    device_type = "hpu"
    primary_device: ClassVar[str]

    @classmethod
    def get_primary_device(cls):
        return cls.primary_device

    @classmethod
    def setUpClass(cls):
        cls.primary_device = "hpu:0"


class PrivateUse1TestBase(DeviceTypeTestBase):
    primary_device: ClassVar[str]
    device_mod = None
    device_type = "privateuse1"
    bypass_device_restrictions = False

    @classmethod
    def get_primary_device(cls):
        return cls.primary_device

    @classmethod
    def get_all_devices(cls):
        primary_device_idx = int(cls.get_primary_device().split(":")[1])
        num_devices = cls.device_mod.device_count()
        prim_device = cls.get_primary_device()
        device_str = f"{cls.device_type}:{{0}}"
        non_primary_devices = [
            device_str.format(idx)
            for idx in range(num_devices)
            if idx != primary_device_idx
        ]
        return [prim_device] + non_primary_devices

    @classmethod
    def setUpClass(cls):
        cls.device_type = torch._C._get_privateuse1_backend_name()
        cls.device_mod = getattr(torch, cls.device_type, None)
        if cls.device_mod is None:
            raise AssertionError(
                f"torch has no module of `{cls.device_type}`, you should register "
                "a module by `torch._register_device_module`."
            )
        cls.primary_device = f"{cls.device_type}:{cls.device_mod.current_device()}"


# Adds available device-type-specific test base classes
def get_device_type_test_bases():
    # set type to List[Any] due to mypy list-of-union issue:
    # https://github.com/python/mypy/issues/3351
    test_bases: list[Any] = []

    if IS_SANDCASTLE or IS_FBCODE:
        if IS_REMOTE_GPU:
            # Skip if sanitizer is enabled or we're on MTIA machines
            if (
                not TEST_WITH_ASAN
                and not TEST_WITH_TSAN
                and not TEST_WITH_UBSAN
                and not TEST_WITH_MTIA
            ):
                test_bases.append(CUDATestBase)
        else:
            test_bases.append(CPUTestBase)
    else:
        test_bases.append(CPUTestBase)
        if torch.cuda.is_available():
            test_bases.append(CUDATestBase)

        if _is_privateuse1_backend_available():
            test_bases.append(PrivateUse1TestBase)
        # Disable MPS testing in generic device testing temporarily while we're
        # ramping up support.
        # elif torch.backends.mps.is_available():
        #   test_bases.append(MPSTestBase)

    return test_bases


device_type_test_bases = get_device_type_test_bases()


def _get_device_type_normalizer() -> Callable[[str], str]:
    """Returns a function that normalizes a device type name for test filtering.

    Replaces your privateuse1 backend name with 'privateuse1'. This handles the case
    where PrivateUse1TestBase.device_type has been changed from "privateuse1" to the
    actual backend name (e.g., "openreg") by setUpClass being called during previous
    instantiate_device_type_tests calls.
    """
    if not _is_privateuse1_backend_available():
        return lambda x: x

    privateuse1_backend_name = torch._C._get_privateuse1_backend_name()
    return lambda x: x.replace(privateuse1_backend_name, "privateuse1")


def filter_desired_device_types(device_type_test_bases, except_for=None, only_for=None):
    # device type cannot appear in both except_for and only_for
    intersect = set(except_for if except_for else []) & set(
        only_for if only_for else []
    )
    if intersect:
        raise AssertionError(
            f"device ({intersect}) appeared in both except_for and only_for"
        )

    func_replace = _get_device_type_normalizer()

    except_for = (
        ([func_replace(x) for x in except_for] if except_for is not None else None)
        if not isinstance(except_for, str)
        else func_replace(except_for)
    )
    only_for = (
        ([func_replace(x) for x in only_for] if only_for is not None else None)
        if not isinstance(only_for, str)
        else func_replace(only_for)
    )

    if except_for:
        device_type_test_bases = filter(
            lambda x: func_replace(x.device_type) not in except_for,
            device_type_test_bases,
        )
    if only_for:
        device_type_test_bases = filter(
            lambda x: func_replace(x.device_type) in only_for,
            device_type_test_bases,
        )

    return list(device_type_test_bases)


# Note [How to extend DeviceTypeTestBase to add new test device]
# The following logic optionally allows downstream projects like pytorch/xla to
# add more test devices.
# Instructions:
#  - Add a python file (e.g. pytorch/xla/test/pytorch_test_base.py) in downstream project.
#    - Inside the file, one should inherit from `DeviceTypeTestBase` class and define
#      a new DeviceTypeTest class (e.g. `XLATestBase`) with proper implementation of
#      `instantiate_test` method.
#    - DO NOT import common_device_type inside the file.
#      `runpy.run_path` with `globals()` already properly setup the context so that
#      `DeviceTypeTestBase` is already available.
#    - Set a top-level variable `TEST_CLASS` equal to your new class.
#      E.g. TEST_CLASS = XLATensorBase
#  - To run tests with new device type, set `TORCH_TEST_DEVICE` env variable to path
#    to this file. Multiple paths can be separated by `:`.
# See pytorch/xla/test/pytorch_test_base.py for a more detailed example.
_TORCH_TEST_DEVICES = os.environ.get("TORCH_TEST_DEVICES", None)
if _TORCH_TEST_DEVICES:
    for path in _TORCH_TEST_DEVICES.split(":"):
        # runpy (a stdlib module) lacks annotations
        mod = runpy.run_path(path, init_globals=globals())  # type: ignore[func-returns-value]
        device_type_test_bases.append(mod["TEST_CLASS"])


PYTORCH_CUDA_MEMCHECK = os.getenv("PYTORCH_CUDA_MEMCHECK", "0") == "1"

PYTORCH_TESTING_DEVICE_ONLY_FOR_KEY = "PYTORCH_TESTING_DEVICE_ONLY_FOR"
PYTORCH_TESTING_DEVICE_EXCEPT_FOR_KEY = "PYTORCH_TESTING_DEVICE_EXCEPT_FOR"
PYTORCH_TESTING_DEVICE_FOR_CUSTOM_KEY = "PYTORCH_TESTING_DEVICE_FOR_CUSTOM"


def get_desired_device_type_test_bases(
    except_for=None, only_for=None, include_lazy=False, allow_mps=False, allow_xpu=False
):
    # allow callers to specifically opt tests into being tested on MPS, similar to `include_lazy`
    test_bases = device_type_test_bases.copy()
    if allow_mps and TEST_MPS and MPSTestBase not in test_bases:
        test_bases.append(MPSTestBase)
    if allow_xpu and TEST_XPU and XPUTestBase not in test_bases:
        test_bases.append(XPUTestBase)
    if TEST_HPU and HPUTestBase not in test_bases:
        test_bases.append(HPUTestBase)
    # Filter out the device types based on user inputs
    desired_device_type_test_bases = filter_desired_device_types(
        test_bases, except_for, only_for
    )
    if include_lazy:
        # Note [Lazy Tensor tests in device agnostic testing]
        # Right now, test_view_ops.py runs with LazyTensor.
        # We don't want to opt every device-agnostic test into using the lazy device,
        # because many of them will fail.
        # So instead, the only way to opt a specific device-agnostic test file into
        # lazy tensor testing is with include_lazy=True
        if IS_FBCODE:
            print(
                "TorchScript backend not yet supported in FBCODE/OVRSOURCE builds",
                file=sys.stderr,
            )
        else:
            desired_device_type_test_bases.append(LazyTestBase)

    def split_if_not_empty(x: str):
        return x.split(",") if x else []

    # run some cuda testcases on other devices if available
    # Usage:
    # export PYTORCH_TESTING_DEVICE_FOR_CUSTOM=privateuse1
    env_custom_only_for = split_if_not_empty(
        os.getenv(PYTORCH_TESTING_DEVICE_FOR_CUSTOM_KEY, "")
    )
    if env_custom_only_for:
        # Replace privateuse1 backend name with 'privateuse1' to ensure
        # consistent device type filtering
        func_replace = _get_device_type_normalizer()

        normalized_custom = [func_replace(x) for x in env_custom_only_for]
        desired_device_type_test_bases += filter(
            lambda x: func_replace(x.device_type) in normalized_custom,
            test_bases,
        )
        desired_device_type_test_bases = list(set(desired_device_type_test_bases))

    # Filter out the device types based on environment variables if available
    # Usage:
    # export PYTORCH_TESTING_DEVICE_ONLY_FOR=cuda,cpu
    # export PYTORCH_TESTING_DEVICE_EXCEPT_FOR=xla
    env_only_for = split_if_not_empty(
        os.getenv(PYTORCH_TESTING_DEVICE_ONLY_FOR_KEY, "")
    )
    env_except_for = split_if_not_empty(
        os.getenv(PYTORCH_TESTING_DEVICE_EXCEPT_FOR_KEY, "")
    )

    return filter_desired_device_types(
        desired_device_type_test_bases, env_except_for, env_only_for
    )


def requires_capabilities(*caps: str):
    """Declare that a test method requires device capabilities.

    Wraps the test to call ``type(self).get_capabilities()`` at runtime
    and skip if any required capability is unsupported by the device.

    Raises AssertionError if a capability is not declared in the
    device's ``_capabilities()`` map.
    """
    caps_set = set(caps)

    def decorator(fn):
        @wraps(fn)
        def wrapper(self, *args, **kwargs):
            device_caps = type(self).get_capabilities()

            unsupported = set()
            missing = set()
            for c in caps_set:
                if c in device_caps:
                    if not device_caps[c]:
                        unsupported.add(c)
                else:
                    missing.add(c)

            if missing:
                raise AssertionError(
                    f"Device '{type(self).device_type}' has not declared capabilities: "
                    f"{', '.join(sorted(missing))}. "
                    f"Add them to {type(self).__name__}._capabilities()."
                )
            if unsupported:
                raise unittest.SkipTest(
                    f"Device '{type(self).device_type}' has unsupported capabilities: "
                    f"{', '.join(sorted(unsupported))}"
                )
            return fn(self, *args, **kwargs)

        return wrapper

    return decorator


_NATIVE_DEVICE_TEST_SETUPS = {
    base: inspect.getattr_static(base, "setUpClass")
    for base in (CPUTestBase, CUDATestBase, MPSTestBase, XPUTestBase, HPUTestBase)
}
_NATIVE_DEVICE_GETTERS = tuple(
    inspect.getattr_static(base, "get_all_devices")
    for base in _NATIVE_DEVICE_TEST_SETUPS
)


def preserves_device_selection(setup):
    """Mark this class's setup hook as leaving device skip decisions unchanged.

    The method must preserve device_type, bypass_device_restrictions, and test
    methods. The guarantee applies only to this callable, not to wrappers or
    subclasses that inherit it. Place beneath @classmethod for setUpClass.
    """
    setup._preserves_device_selection = setup
    return setup


# Adds 'instantiated' device-specific test cases to the given scope.
# The tests in these test cases are derived from the generic tests in
# generic_test_class. This function should be used instead of
# instantiate_parametrized_tests() if the test class contains
# device-specific tests (NB: this supports additional @parametrize usage).
#
# See note "Writing Test Templates"
# TODO: remove "allow_xpu" option after Intel GPU support all test case instantiate by this function.


def instantiate_device_type_tests(
    generic_test_class,
    scope,
    except_for=None,
    only_for=None,
    include_lazy=False,
    allow_mps=False,
    allow_xpu=False,
):
    # Removes the generic test class from its enclosing scope so its tests
    # are not discoverable.
    del scope[generic_test_class.__name__]

    generic_members = set(generic_test_class.__dict__.keys())
    generic_tests = [x for x in generic_members if x.startswith("test")]
    native = _NATIVE_DEVICE_TEST_SETUPS
    default_setup = _uses_default_test_setup(generic_test_class)
    static_device = inspect.getattr_static(
        generic_test_class, "__init__"
    ) is inspect.getattr_static(TestCase, "__init__")
    for name in ("setUp", "setUpClass"):
        if inspect.getattr_static(
            generic_test_class, name, None
        ) is inspect.getattr_static(TestCase, name):
            continue
        setup = vars(generic_test_class).get(name)
        if isinstance(setup, classmethod):
            setup = setup.__func__
        static_device &= (
            setup is not None
            and getattr(setup, "_preserves_device_selection", None) is setup
        )
    default_setup_classes = []

    # Creates device-specific test cases
    for base in get_desired_device_type_test_bases(
        except_for, only_for, include_lazy, allow_mps, allow_xpu
    ):
        # Skip the entire class
        if base._should_exclude(generic_test_class.__name__):
            continue

        class_name = generic_test_class.__name__ + base.device_type.upper()

        # type set to Any and suppressed due to unsupported runtime class:
        # https://github.com/python/mypy/wiki/Unsupported-Python-Features
        device_type_test_class: Any = type(class_name, (base, generic_test_class), {})
        if base in (*native, LazyTestBase) and static_device:
            device_type_test_class._device_type_at_collection = base.device_type
        device_type_test_class._device_base = base

        # Arrange for setUpClass and tearDownClass methods defined both in the test template
        # class and in the generic base to be called. This allows device-parameterized test
        # classes to support setup and teardown.
        # NB: This should be done before instantiate_test() is called as that invokes setup.
        @classmethod
        def _setUpClass(cls):
            # This should always be called, whether or not the test class invokes
            # super().setUpClass(), to set the primary device.
            base.setUpClass()
            # We want to call the @classmethod defined in the generic base, but pass
            # it the device-specific class object (cls), hence the __func__ call.
            generic_test_class.setUpClass.__func__(cls)

        @classmethod
        def _tearDownClass(cls):
            # We want to call the @classmethod defined in the generic base, but pass
            # it the device-specific class object (cls), hence the __func__ call.
            generic_test_class.tearDownClass.__func__(cls)
            base.tearDownClass()

        device_type_test_class.setUpClass = _setUpClass
        device_type_test_class.tearDownClass = _tearDownClass
        if default_setup and base in native:
            default_setup_classes.append(device_type_test_class)

        for name in generic_members:
            if name in generic_tests:  # Instantiates test member
                # Skip the specified methods.
                if base._should_exclude(generic_test_class.__name__, test_name=name):
                    continue
                test = getattr(generic_test_class, name)
                # XLA-compat shim (XLA's instantiate_test takes doesn't take generic_cls)
                sig = inspect.signature(device_type_test_class.instantiate_test)
                if len(sig.parameters) == 3:
                    # Instantiates the device-specific tests
                    device_type_test_class.instantiate_test(
                        name, copy.deepcopy(test), generic_cls=generic_test_class
                    )
                else:
                    device_type_test_class.instantiate_test(name, copy.deepcopy(test))
            # Ports non-test member. Setup / teardown have already been handled above
            elif name not in device_type_test_class.__dict__:
                # Copy the raw attribute: getattr would unwrap staticmethod and
                # classmethod descriptors.
                nontest = generic_test_class.__dict__[name]
                setattr(device_type_test_class, name, nontest)

        _omit_skipped_tests(device_type_test_class)

        # Mimics defining the instantiated class in the caller's file
        # by setting its module to the given class's and adding
        # the module to the given scope.
        # This lets the instantiated class be discovered by unittest.
        device_type_test_class.__module__ = generic_test_class.__module__
        scope[class_name] = device_type_test_class

    # The existing setup closures share the loop's final base binding.
    if (
        default_setup_classes
        and base in native
        and inspect.getattr_static(base, "setUpClass") is native[base]
    ):
        for cls in default_setup_classes:
            cls._default_test_setup_at_collection = (
                generic_test_class,
                base,
                vars(cls)["setUpClass"],
                native[base],
            )

    # Delete the generic form of the test functions (e.g. TestFoo.test_bar()) so they're
    # not discoverable. This mutates the original class (TestFoo), which was removed from
    # scope above. At this point, device-specific tests (e.g. TestFooCUDA.test_bar_cuda)
    # have already been created and the generic forms are no longer needed.
    for name in generic_tests:
        delattr(generic_test_class, name)


# Category of dtypes to run an OpInfo-based test for
# Example use: @ops(dtype=OpDTypes.supported)
#
# There are 7 categories:
# - supported: Every dtype supported by the operator. Use for exhaustive
#              testing of all dtypes.
# - unsupported: Run tests on dtypes not supported by the operator. e.g. for
#                testing the operator raises an error and doesn't crash.
# - supported_backward: Every dtype supported by the operator's backward pass.
# - unsupported_backward: Run tests on dtypes not supported by the operator's backward pass.
# - any_one: Runs a test for one dtype the operator supports. Prioritizes dtypes the
#     operator supports in both forward and backward.
# - none: Useful for tests that are not dtype-specific. No dtype will be passed to the test
#         when this is selected.
# - any_common_cpu_cuda_one: Pick a dtype that supports both CPU and CUDA.
class OpDTypes(Enum):
    supported = 0  # Test all supported dtypes (default)
    unsupported = 1  # Test only unsupported dtypes
    supported_backward = 2  # Test all supported backward dtypes
    unsupported_backward = 3  # Test only unsupported backward dtypes
    any_one = 4  # Test precisely one supported dtype
    none = 5  # Instantiate no dtype variants (no dtype kwarg needed)
    any_common_cpu_cuda_one = (
        6  # Test precisely one supported dtype that is common to both cuda and cpu
    )


# Arbitrary order
ANY_DTYPE_ORDER = (
    torch.float32,
    torch.float64,
    torch.complex64,
    torch.complex128,
    torch.float16,
    torch.bfloat16,
    torch.long,
    torch.int32,
    torch.int16,
    torch.int8,
    torch.uint8,
    torch.bool,
    torch.float8_e4m3fn,
    torch.float8_e5m2,
)


def _serialize_sample(sample_input):
    # NB: For OpInfos, SampleInput.summary() prints in a cleaner way.
    if getattr(sample_input, "summary", None) is not None:
        return sample_input.summary()
    return str(sample_input)


SkipSpec = namedtuple(
    "SkipSpec",
    [
        "op_name",
        "variant_name",
        "device_type",
        "dtypes",
        "expected_failure",
    ],
)


def xfail(op_name, variant_name="", *, device_type=None, dtypes=None):
    return SkipSpec(op_name, variant_name, device_type, dtypes, True)


def skip(op_name, variant_name="", *, device_type=None, dtypes=None):
    return SkipSpec(op_name, variant_name, device_type, dtypes, False)


def skipOps(to_skip):
    def wrapped(fn):
        from torch.testing._internal.opinfo.core import DecorateInfo

        parts = fn.__qualname__.split(".")
        test_name = parts[-1]
        cls_name = parts[-2] if len(parts) >= 2 else ""
        overrides = getattr(fn, "_op_overrides", {})
        for skip_spec in to_skip:
            if hasattr(skip_spec, "op_name"):
                op_name = skip_spec.op_name
                variant_name = skip_spec.variant_name
                device_type = skip_spec.device_type
                dtypes = skip_spec.dtypes
                if hasattr(skip_spec, "decorator"):
                    decorator_callable = skip_spec.decorator
                else:
                    expected_failure = skip_spec.expected_failure
                    decorator_callable = (
                        unittest.expectedFailure
                        if expected_failure
                        else unittest.skip("Skipped!")
                    )
            else:
                op_name, variant_name, device_type, dtypes, expected_failure = skip_spec
                decorator_callable = (
                    unittest.expectedFailure
                    if expected_failure
                    else unittest.skip("Skipped!")
                )
            full_name = f"{op_name}.{variant_name}" if variant_name else op_name
            decorator = DecorateInfo(
                decorator_callable,
                cls_name,
                test_name,
                device_type=device_type,
                dtypes=dtypes,
            )
            overrides.setdefault(full_name, []).append(decorator)
        fn._op_overrides = overrides
        return fn

    return wrapped


# Decorator that defines the OpInfos a test template should be instantiated for.
#
# Example usage:
#
# @ops(unary_ufuncs)
# def test_numerics(self, device, dtype, op):
#   <test_code>
#
# This will instantiate variants of test_numerics for each given OpInfo,
# on each device the OpInfo's operator supports, and for every dtype supported by
# that operator. There are a few caveats to the dtype rule, explained below.
#
# The @ops decorator can accept two
# additional arguments, "dtypes" and "allowed_dtypes". If "dtypes" is specified
# then the test variants are instantiated for those dtypes, regardless of
# what the operator supports. If given "allowed_dtypes" then test variants
# are instantiated only for the intersection of allowed_dtypes and the dtypes
# they would otherwise be instantiated with. That is, allowed_dtypes composes
# with the options listed above and below.
#
# The "dtypes" argument can also accept additional values (see OpDTypes above):
#   OpDTypes.supported - the test is instantiated for all dtypes the operator
#     supports
#   OpDTypes.unsupported - the test is instantiated for all dtypes the operator
#     doesn't support
#   OpDTypes.supported_backward - the test is instantiated for all dtypes the
#     operator's gradient formula supports
#   OpDTypes.unsupported_backward - the test is instantiated for all dtypes the
#     operator's gradient formula doesn't support
#   OpDTypes.any_one - the test is instantiated for one dtype the
#     operator supports. The dtype supports forward and backward if possible.
#   OpDTypes.none - the test is instantiated without any dtype. The test signature
#     should not include a dtype kwarg in this case.
#   OpDTypes.any_common_cpu_cuda_one - the test is instantiated for a dtype
#     that supports both CPU and CUDA.
#
# These options allow tests to have considerable control over the dtypes
#   they're instantiated for.


class ops(_TestParametrizer):
    def __init__(
        self,
        op_list,
        *,
        dtypes: OpDTypes | Sequence[torch.dtype] = OpDTypes.supported,
        allowed_dtypes: Sequence[torch.dtype] | None = None,
        skip_if_dynamo=True,
    ):
        self.op_list = list(op_list)
        self.opinfo_dtypes = dtypes
        self.allowed_dtypes = (
            set(allowed_dtypes) if allowed_dtypes is not None else None
        )
        self.skip_if_dynamo = skip_if_dynamo

    def _parametrize_test(self, test, generic_cls, device_cls):
        """Parameterizes the given test function across each op and its associated dtypes."""
        if device_cls is None:
            raise RuntimeError(
                "The @ops decorator is only intended to be used in a device-specific "
                "context; use it with instantiate_device_type_tests() instead of "
                "instantiate_parametrized_tests()"
            )

        if not self.op_list:
            # When OPINFO_RESTRICT_TO_DSL narrows op_db to a DSL subset, many
            # per-test op lists legitimately become empty -don't fail collection.
            if os.environ.get("OPINFO_RESTRICT_TO_DSL"):
                return
            raise ValueError(
                f"{test.__name__}: An empty op_list was passed to @ops. "
                "Note that this may result from reuse of a generator."
            )

        # Order matters: op_allowlist filters first, then op_overrides adds decorators
        # This ensures op_overrides only applies to ops that passed the op_allowlist filter
        op_list = device_cls._apply_op_allowlist(self.op_list)
        op_list = device_cls._apply_op_overrides(op_list, test)

        device_type = device_cls._resolved_device_type()
        for op in op_list:
            # Determine the set of dtypes to use.
            dtypes: set[torch.dtype] | set[None]
            if isinstance(self.opinfo_dtypes, Sequence):
                dtypes = set(self.opinfo_dtypes)
            elif self.opinfo_dtypes == OpDTypes.unsupported_backward:
                dtypes = set(get_all_dtypes()).difference(
                    op.supported_backward_dtypes(device_type)
                )
            elif self.opinfo_dtypes == OpDTypes.supported_backward:
                dtypes = op.supported_backward_dtypes(device_type)
            elif self.opinfo_dtypes == OpDTypes.unsupported:
                dtypes = set(get_all_dtypes()).difference(
                    op.supported_dtypes(device_type)
                )
            elif self.opinfo_dtypes == OpDTypes.supported:
                dtypes = set(op.supported_dtypes(device_type))
            elif self.opinfo_dtypes == OpDTypes.any_one:
                # Tries to pick a dtype that supports both forward or backward
                supported = set(op.supported_dtypes(device_type))
                supported_backward = op.supported_backward_dtypes(device_type)
                supported_both = supported.intersection(supported_backward)
                dtype_set = supported_both if len(supported_both) > 0 else supported
                for dtype in ANY_DTYPE_ORDER:
                    if dtype in dtype_set:
                        dtypes = {dtype}
                        break
                else:
                    dtypes = {}
            elif self.opinfo_dtypes == OpDTypes.any_common_cpu_cuda_one:
                # Tries to pick a dtype that supports both CPU and CUDA
                supported = set(op.dtypes).intersection(op.dtypesIfCUDA)
                if supported:
                    dtypes = {
                        next(dtype for dtype in ANY_DTYPE_ORDER if dtype in supported)
                    }
                else:
                    dtypes = {}

            elif self.opinfo_dtypes == OpDTypes.none:
                dtypes = {None}
            else:
                raise RuntimeError(f"Unknown OpDType: {self.opinfo_dtypes}")

            if self.allowed_dtypes is not None:
                dtypes = dtypes.intersection(self.allowed_dtypes)

            # Construct the test name; device / dtype parts are handled outside.
            # See [Note: device and dtype suffix placement]
            test_name = op.formatted_name

            # Filter sample skips / xfails to only those that apply to the OpInfo.
            # These are defined on the test function via decorators.
            sample_skips_and_xfails = getattr(test, "sample_skips_and_xfails", None)
            if sample_skips_and_xfails is not None:
                sample_skips_and_xfails = [
                    rule
                    for rule in sample_skips_and_xfails
                    if rule.op_match_fn(device_type, op)
                ]

            for dtype in dtypes:
                # Construct parameter kwargs to pass to the test.
                param_kwargs = {"op": op}
                _update_param_kwargs(param_kwargs, "dtype", dtype)

                # NOTE: test_wrapper exists because we don't want to apply
                #   op-specific decorators to the original test.
                #   Test-specific decorators are applied to the original test,
                #   however.
                try:

                    @wraps(test)
                    def test_wrapper(*args, **kwargs):
                        try:
                            return test(*args, **kwargs)
                        except unittest.SkipTest as e:
                            raise e
                        except Exception as e:
                            tracked_input = get_tracked_input()
                            if PRINT_REPRO_ON_FAILURE and tracked_input is not None:
                                e_tracked = Exception(
                                    f"{str(e)}\n\nCaused by {tracked_input.type_desc} "
                                    f"at index {tracked_input.index}: "
                                    f"{_serialize_sample(tracked_input.val)}"
                                )
                                e_tracked._tracked_input = tracked_input  # type: ignore[attr]
                                raise e_tracked from e
                            raise e
                        finally:
                            clear_tracked_input()

                    test_wrapper._preserves_device_arguments = test_wrapper
                    if self.skip_if_dynamo and not TEST_WITH_TORCHINDUCTOR:
                        test_wrapper = skipIfTorchDynamo(
                            "Policy: we don't run OpInfo tests w/ Dynamo"
                        )(test_wrapper)
                        test_wrapper._preserves_device_arguments = test_wrapper

                    # Initialize info for the last input seen. This is useful for tracking
                    # down which inputs caused a test failure. Note that TrackedInputIter is
                    # responsible for managing this.
                    test.tracked_input = None

                    decorator_fn = partial(
                        op.get_decorators,
                        generic_cls.__name__,
                        test.__name__,
                        device_type,
                        dtype,
                    )

                    if sample_skips_and_xfails is not None:
                        test_wrapper.sample_skips_and_xfails = sample_skips_and_xfails

                    yield (test_wrapper, test_name, param_kwargs, decorator_fn)
                except Exception as ex:
                    # Provides an error message for debugging before rethrowing the exception
                    log.info("Failed to instantiate %s for op %s", test_name, op.name)
                    raise ex


# Decorator that skips a test if the given condition is true.
# Notes:
#   (1) Skip conditions stack.
#   (2) Skip conditions can be bools or strings. If a string the
#       test base must have defined the corresponding attribute to be False
#       for the test to run. If you want to use a string argument you should
#       probably define a new decorator instead (see below).
#   (3) Prefer the existing decorators to defining the 'device_type' kwarg.
def _device_type_at_collection(cls):
    if not isinstance(cls, type) or not issubclass(cls, DeviceTypeTestBase):
        return None
    device_type = vars(cls).get("_device_type_at_collection")
    return device_type if type(device_type) is str else None


def _static_device_selection(devices):
    return type(devices) is str or (
        type(devices) in (tuple, frozenset) and all(type(d) is str for d in devices)
    )


def _skips_on_device_type(should_skip):
    # Predicate for add_skip_condition when the decision only needs the device
    # type, which device classes carry as a class attribute at collection.
    def predicate(cls):
        device_type = _device_type_at_collection(cls)
        return None if device_type is None else should_skip(device_type)

    return predicate


class skipIf:
    def __init__(self, dep, reason, device_type=None):
        self.dep = dep
        self.reason = reason
        self.device_type = device_type

    def _matches_device(self, device_type) -> bool:
        return self.device_type == device_type or (
            isinstance(self.device_type, Iterable) and device_type in self.device_type
        )

    def _would_skip(self, cls):
        if self.device_type is not None:
            if not _static_device_selection(self.device_type):
                return None
            device_type = _device_type_at_collection(cls)
            if device_type is None:
                return None
            if not self._matches_device(device_type):
                return False
        if isinstance(self.dep, bool):
            return self.dep
        # A string dep names a class attribute (e.g. no_magma) that setUpClass sets.
        return None

    def __call__(self, fn):
        @wraps(fn)
        def dep_fn(slf, *args, **kwargs):
            # Plain TestCases have no device_type; only read it when the
            # decorator is device-specific.
            if self.device_type is None or self._matches_device(slf.device_type):
                if (isinstance(self.dep, str) and getattr(slf, self.dep, True)) or (
                    isinstance(self.dep, bool) and self.dep
                ):
                    raise unittest.SkipTest(self.reason)

            return fn(slf, *args, **kwargs)

        add_skip_condition(dep_fn, self._would_skip, self.reason)
        if (
            type(self)
            in (
                skipIf,
                skipCPUIf,
                skipCUDAIf,
                skipXPUIf,
                skipGPUIf,
                skipLazyIf,
                skipMetaIf,
                skipMPSIf,
                skipHPUIf,
                skipXLAIf,
                skipPRIVATEUSE1If,
            )
            and type(self.dep) is bool
            and (self.device_type is None or _static_device_selection(self.device_type))
        ):
            dep_fn._preserves_device_arguments = dep_fn
        return dep_fn


# Skips a test on CPU if the condition is true.
class skipCPUIf(skipIf):
    def __init__(self, dep, reason):
        super().__init__(dep, reason, device_type="cpu")


# Skips a test on CUDA if the condition is true.
class skipCUDAIf(skipIf):
    def __init__(self, dep, reason):
        super().__init__(dep, reason, device_type="cuda")


# Skips a test on XPU if the condition is true.
class skipXPUIf(skipIf):
    def __init__(self, dep, reason):
        super().__init__(dep, reason, device_type="xpu")


# Skips a test on XPU or CUDA if the condition is true.
class skipGPUIf(skipIf):
    def __init__(self, dep, reason):
        super().__init__(dep, reason, device_type=GPU_TYPES)


# Skips a test on Lazy if the condition is true.
class skipLazyIf(skipIf):
    def __init__(self, dep, reason):
        super().__init__(dep, reason, device_type="lazy")


# Skips a test on Meta if the condition is true.
class skipMetaIf(skipIf):
    def __init__(self, dep, reason):
        super().__init__(dep, reason, device_type="meta")


# Skips a test on MPS if the condition is true.
class skipMPSIf(skipIf):
    def __init__(self, dep, reason):
        super().__init__(dep, reason, device_type="mps")


class skipHPUIf(skipIf):
    def __init__(self, dep, reason):
        super().__init__(dep, reason, device_type="hpu")


# Skips a test on XLA if the condition is true.
class skipXLAIf(skipIf):
    def __init__(self, dep, reason):
        super().__init__(dep, reason, device_type="xla")


class skipPRIVATEUSE1If(skipIf):
    def __init__(self, dep, reason):
        device_type = torch._C._get_privateuse1_backend_name()
        super().__init__(dep, reason, device_type=device_type)


def _cgroup_available_memory():
    """Memory still usable inside this process's cgroup, or None if uncapped.

    psutil reports the host's memory. In a container that is not the ceiling the
    OOM killer enforces, and the two can differ by an order of magnitude: a 41GiB
    CI pod on a 768GiB node looks like it has hundreds of gigabytes free, so a
    largeTensorTest asking for 180GB is admitted and then killed mid-test.
    """
    # (limit, usage, stat, stat-key prefix), cgroup v2 first then v1. These fixed
    # paths are this process's own cgroup under a private cgroup namespace, which
    # is what Kubernetes and Docker on cgroup v2 give us. Under a host namespace
    # they are the root's, which reads as uncapped, and the host figure stands --
    # the same answer as before this check existed.
    for limit_path, usage_path, stat_path, prefix in (
        (
            "/sys/fs/cgroup/memory.max",
            "/sys/fs/cgroup/memory.current",
            "/sys/fs/cgroup/memory.stat",
            "",
        ),
        (
            "/sys/fs/cgroup/memory/memory.limit_in_bytes",
            "/sys/fs/cgroup/memory/memory.usage_in_bytes",
            "/sys/fs/cgroup/memory/memory.stat",
            "total_",
        ),
    ):
        try:
            with open(limit_path) as f:
                raw = f.read().strip()
            # v2 spells "no limit" as "max"; v1 uses a value at least as large as
            # physical memory, which cannot constrain us either way.
            if raw == "max":
                return None
            limit = int(raw)
            if limit >= psutil.virtual_memory().total:
                return None
            with open(usage_path) as f:
                usage = int(f.read().strip())
            stat = {}
            with open(stat_path) as f:
                for line in f:
                    key, _, value = line.partition(" ")
                    stat[key] = int(value)
        except (OSError, ValueError):
            continue

        # Page cache counts towards usage but is reclaimed under pressure rather
        # than triggering a kill, so charging it would understate what is free.
        # A shard that has read a lot of test data can hold gigabytes of it.
        cache = stat.get(f"{prefix}inactive_file", 0)
        return max(limit - max(usage - cache, 0), 0)
    return None


def _available_cpu_memory():
    """Host memory available, clamped to what this cgroup will actually allow."""
    available = psutil.virtual_memory().available
    cgroup_available = _cgroup_available_memory()
    if cgroup_available is None:
        return available
    return min(available, cgroup_available)


def _has_sufficient_memory(device, size):
    device_ = torch.device(device)
    device_type = device_.type
    if device_type in ["cuda", "xpu", "mtia"]:
        acc = torch.accelerator.current_accelerator()
        # Case 1: no accelerator found
        if not acc:
            return False
        # Case 2: accelerator found but not matching device type
        if acc.type != device_type:
            return True
        # Case 3: accelerator found and matching device type but not available
        if not torch.accelerator.is_available():
            return False
        # Case 4: accelerator found and matching device type and available
        gc.collect()
        torch.accelerator.empty_cache()

        if device_.index is None:
            device_ = torch.device(device_type, 0)

        if device_type == "cuda":
            return (
                torch.cuda.memory.mem_get_info(device_)[0]
                * torch.cuda.memory.get_per_process_memory_fraction(device_)
            ) >= size

        if device_type == "xpu":
            return torch.xpu.memory.mem_get_info(device_)[0] >= size

        if device_type == "mtia":
            # MTIA has no mem_get_info; the dram stats dict exposes free_bytes
            # (see torch/csrc bindings / mtia_hooks.cpp).
            return torch.mtia.memory_stats(device_)["dram"]["free_bytes"] >= size

    if device_type == "xla":
        raise unittest.SkipTest("TODO: Memory availability checks for XLA?")

    if device_type not in ["cpu", "mps"]:
        raise unittest.SkipTest("Unknown device type")

    # CPU
    if not HAS_PSUTIL:
        raise unittest.SkipTest("Need psutil to determine if memory is sufficient")

    # The sanitizers have significant memory overheads
    if TEST_WITH_ASAN or TEST_WITH_TSAN or TEST_WITH_UBSAN:
        effective_size = size * 10
    else:
        effective_size = size

    # don't try using all RAM on s390x, leave some for service processes
    if IS_S390X:
        effective_size = effective_size * 2

    if _available_cpu_memory() < effective_size:
        gc.collect()
        # Sync and cleanup MPS memory before checking available memory
        if device_type == "mps":
            torch.mps.synchronize()
            torch.mps.empty_cache()

    return _available_cpu_memory() >= effective_size


def _parse_size(size):
    if isinstance(size, str):
        if not size.endswith(("GB", "gb")):
            raise AssertionError(f"only bytes or GB supported, got {size!r}")
        return 1024**3 * int(size[:-2])
    return size


def _test_device(self, device):
    if device is not None:
        return device
    if hasattr(self, "get_primary_device"):
        return self.get_primary_device()
    return self.device


def largeTensorTest(size, device=None, inductor=TEST_WITH_TORCHINDUCTOR):
    """Skip test if the device has insufficient memory to run the test

    size is the test's total memory footprint, and may be a number of bytes, a
    string of the form "N GB", or a callable. It is not a per-allocation limit;
    for that see `largeMPSBufferTest`.

    If the test is a device generic test, available memory on the primary device will be checked.
    It can also be overridden by the optional `device=` argument.
    In other tests, the `device=` argument needs to be specified.
    """
    size = _parse_size(size)

    def inner(fn):
        @wraps(fn)
        def dep_fn(self, *args, **kwargs):
            size_bytes: int = size(self, *args, **kwargs) if callable(size) else size
            _device = _test_device(self, device)

            # If this is running with GPU cpp_wrapper, the autotuning step will generate
            # an additional array of the same size as the input.
            if inductor and torch._inductor.config.cpp_wrapper and _device != "cpu":
                size_bytes *= 2
            if not _has_sufficient_memory(_device, size_bytes):
                raise unittest.SkipTest(f"Insufficient {_device} memory")

            return fn(self, *args, **kwargs)

        return dep_fn

    return inner


def largeMPSBufferTest(size, device=None):
    """Skip test if MPS cannot allocate a single buffer of the given size

    Unlike `largeTensorTest`, size is the largest *individual* allocation the
    test makes, checked against the device's maxBufferLength (a hard cap the
    MPS allocator enforces regardless of how much memory is free). Tests that
    need both a large footprint and a large single buffer should use both
    decorators. This is a no-op on non-MPS devices.
    """
    size = _parse_size(size)

    def inner(fn):
        @wraps(fn)
        def dep_fn(self, *args, **kwargs):
            _device = _test_device(self, device)
            if torch.device(_device).type == "mps":
                size_bytes = size(self, *args, **kwargs) if callable(size) else size
                # The allocator's check is strict, so match it with >=.
                if size_bytes >= torch._C._mps_maxBufferLength():
                    raise unittest.SkipTest(
                        f"Needs MPS maxBufferLength > {size_bytes} bytes"
                    )

            return fn(self, *args, **kwargs)

        return dep_fn

    return inner


class expectedFailure:
    def __init__(self, device_type, dtype=None):
        self.device_type = device_type
        self.dtype = dtype

    def __call__(self, fn):
        @wraps(fn)
        def efail_fn(slf, *args, **kwargs):
            if (
                not hasattr(slf, "device_type")
                and hasattr(slf, "device")
                and isinstance(slf.device, str)
            ):
                target_device_type = slf.device
            else:
                target_device_type = slf.device_type

            target_dtype = kwargs.get("dtype", getattr(slf, "dtype", None))
            device_matches = (
                self.device_type is None or self.device_type == target_device_type
            )
            dtype_matches = self.dtype is None or self.dtype == target_dtype

            if device_matches and dtype_matches:
                try:
                    fn(slf, *args, **kwargs)
                except Exception:
                    return
                else:
                    slf.fail("expected test to fail, but it passed")

            return fn(slf, *args, **kwargs)

        # SkipTest is an expected exception here, so inner skips must run.
        efail_fn._skip_conditions = ()
        return efail_fn


def _guard_inner_skip_conditions(fn):
    # These restrictions can return without calling the test in internal CI.
    fn._skip_conditions = tuple(
        (lambda cls, p=p: not (IS_FBCODE or IS_SANDCASTLE) and p(cls), reason)
        for p, reason in getattr(fn, "_skip_conditions", ())
    )


class onlyOn:
    def __init__(self, device_type: str | list):
        self.device_type = device_type

    def _would_skip(self, cls):
        if not _static_device_selection(self.device_type):
            return None
        device_type = _device_type_at_collection(cls)
        if device_type is None:
            return None
        if device_type in self.device_type:
            return False
        # Out-of-tree backends opt into @onlyOn tests per instance in setUp
        # (bypass_device_restrictions), which only run time can see.
        if isinstance(cls, type) and issubclass(cls, PrivateUse1TestBase):
            return None
        # Mirrors only_fn: these cases pass silently instead of skipping.
        return not (
            getattr(cls, "bypass_device_restrictions", False)
            or IS_SANDCASTLE
            or IS_FBCODE
        )

    def __call__(self, fn):
        reason = f"Only runs on {self.device_type}"

        @wraps(fn)
        def only_fn(slf, *args, **kwargs):
            if slf.device_type not in self.device_type:
                if getattr(slf, "bypass_device_restrictions", False):
                    return fn(slf, *args, **kwargs)
                if IS_SANDCASTLE or IS_FBCODE:
                    print(
                        f"Skipping {fn.__name__} on sandcastle for following reason: {reason}",
                        file=sys.stderr,
                    )
                    return
                raise unittest.SkipTest(reason)

            return fn(slf, *args, **kwargs)

        _guard_inner_skip_conditions(only_fn)
        add_skip_condition(only_fn, self._would_skip, reason)
        return only_fn


def _record_device_count_skip(instantiated_test, test, param_kwargs):
    requirement = getattr(test, "_device_count_at_collection", None)
    if requirement is None:
        return
    owner, count = requirement
    wrapper = test
    while wrapper is not owner:
        if (
            wrapper is None
            or getattr(wrapper, "_preserves_device_arguments", None) is not wrapper
        ):
            return
        wrapper = getattr(wrapper, "__wrapped__", None)
    devices = param_kwargs.get("devices")
    if (
        type(devices) is not list
        or type(count) is not deviceCountAtLeast
        or type(count.num_required_devices) is not int
    ):
        return
    add_skip_condition(
        instantiated_test,
        lambda cls: not (IS_SANDCASTLE or IS_FBCODE)
        and _uses_default_test_setup(cls)
        and all(
            inspect.getattr_static(cls, name, None)
            is inspect.getattr_static(DeviceTypeTestBase, name)
            for name in (
                "_apply_precision_override_for_test",
                "_get_precision_override",
                "_get_tolerance_override",
                "precision",
                "rel_tol",
                "tearDown",
                "_callTearDown",
            )
        )
        and len(devices) < count.num_required_devices,
        f"fewer than {count.num_required_devices} devices detected",
    )


# Decorator that provides all available devices of the device type to the test
# as a list of strings instead of providing a single device string.
# Skips the test if the number of available devices of the variant's device
# type is less than the 'num_required_devices' arg.
class deviceCountAtLeast:
    def __init__(self, num_required_devices):
        self.num_required_devices = num_required_devices

    def __call__(self, fn):
        if hasattr(fn, "num_required_devices"):
            raise AssertionError(f"deviceCountAtLeast redefinition for {fn.__name__}")
        fn.num_required_devices = self.num_required_devices

        @wraps(fn)
        def multi_fn(slf, devices, *args, **kwargs):
            if len(devices) < self.num_required_devices:
                reason = f"fewer than {self.num_required_devices} devices detected"
                if IS_SANDCASTLE or IS_FBCODE:
                    print(
                        f"Skipping {fn.__name__} on sandcastle for following reason: {reason}",
                        file=sys.stderr,
                    )
                    return
                raise unittest.SkipTest(reason)

            return fn(slf, devices, *args, **kwargs)

        _guard_inner_skip_conditions(multi_fn)
        multi_fn._device_count_at_collection = (multi_fn, self)
        return multi_fn


# Only runs the test on the native device type (currently CPU, CUDA, Meta and PRIVATEUSE1)
def onlyNativeDeviceTypes(fn: Callable[_P, _T]) -> Callable[_P, _T]:
    @wraps(fn)
    def only_fn(self, *args: _P.args, **kwargs: _P.kwargs) -> _T:
        if self.device_type not in NATIVE_DEVICES:
            reason = f"onlyNativeDeviceTypes: doesn't run on {self.device_type}"
            raise unittest.SkipTest(reason)

        return fn(self, *args, **kwargs)

    add_skip_condition(
        only_fn,
        _skips_on_device_type(lambda device_type: device_type not in NATIVE_DEVICES),
        "onlyNativeDeviceTypes: doesn't run on this device type",
    )
    only_fn._preserves_device_arguments = only_fn
    return only_fn


# Only runs the test on the native device types and devices specified in the devices list
def onlyNativeDeviceTypesAnd(devices=None):
    def decorator(fn):
        @wraps(fn)
        def only_fn(self, *args, **kwargs):
            if (
                self.device_type not in NATIVE_DEVICES
                and self.device_type not in devices
            ):
                reason = f"onlyNativeDeviceTypesAnd {devices} : doesn't run on {self.device_type}"
                raise unittest.SkipTest(reason)

            return fn(self, *args, **kwargs)

        if _static_device_selection(devices):
            add_skip_condition(
                only_fn,
                _skips_on_device_type(
                    lambda device_type: device_type not in NATIVE_DEVICES
                    and device_type not in devices
                ),
                f"onlyNativeDeviceTypesAnd {devices} : doesn't run on this device type",
            )
        return only_fn

    return decorator


# Specifies per-dtype precision overrides.
# Ex.
#
# @precisionOverride({torch.half : 1e-2, torch.float : 1e-4})
# @dtypes(torch.half, torch.float, torch.double)
# def test_X(self, device, dtype):
#   ...
#
# When the test is instantiated its class's precision will be set to the
# corresponding override, if it exists.
# self.precision can be accessed directly, and it also controls the behavior of
# functions like self.assertEqual().
#
# Note that self.precision is a scalar value, so if you require multiple
# precisions (or are working with multiple dtypes) they should be specified
# explicitly and computed using self.precision (e.g.
# self.precision *2, max(1, self.precision)).
class precisionOverride:
    def __init__(self, d):
        if not isinstance(d, dict):
            raise AssertionError(
                "precisionOverride not given a dtype : precision dict!"
            )
        for dtype in d:
            if not isinstance(dtype, torch.dtype):
                raise AssertionError(f"precisionOverride given unknown dtype {dtype}")

        self.d = d

    def __call__(self, fn):
        fn.precision_overrides = self.d
        return fn


# Specifies per-dtype tolerance overrides tol(atol, rtol). It has priority over
# precisionOverride.
# Ex.
#
# @toleranceOverride({torch.float : tol(atol=1e-2, rtol=1e-3},
#                     torch.double : tol{atol=1e-4, rtol = 0})
# @dtypes(torch.half, torch.float, torch.double)
# def test_X(self, device, dtype):
#   ...
#
# When the test is instantiated its class's tolerance will be set to the
# corresponding override, if it exists.
# self.rtol and self.precision can be accessed directly, and they also control
# the behavior of functions like self.assertEqual().
#
# The above example sets atol = 1e-2 and rtol = 1e-3 for torch.float and
# atol = 1e-4 and rtol = 0 for torch.double.
tol = namedtuple("tol", ["atol", "rtol"])


class toleranceOverride:
    def __init__(self, d):
        if not isinstance(d, dict):
            raise AssertionError("toleranceOverride not given a dtype : tol dict!")
        for dtype, prec in d.items():
            if not isinstance(dtype, torch.dtype):
                raise AssertionError(f"toleranceOverride given unknown dtype {dtype}")
            if not isinstance(prec, tol):
                raise AssertionError("toleranceOverride not given a dtype : tol dict!")

        self.d = d

    def __call__(self, fn):
        fn.tolerance_overrides = self.d
        return fn


# Decorator that instantiates a variant of the test for each given dtype.
# Notes:
#   (1) Tests that accept the dtype argument MUST use this decorator.
#   (2) Can be overridden for CPU or CUDA, respectively, using dtypesIfCPU
#       or dtypesIfCUDA.
#   (3) Can accept an iterable of dtypes or an iterable of tuples
#       of dtypes.
# Examples:
# @dtypes(torch.float32, torch.float64)
# @dtypes((torch.long, torch.float32), (torch.int, torch.float64))
class dtypes:
    def __init__(self, *args, device_type="all"):
        if len(args) > 0 and isinstance(args[0], (list, tuple)):
            for arg in args:
                if not isinstance(arg, (list, tuple)):
                    raise AssertionError(
                        "When one dtype variant is a tuple or list, "
                        "all dtype variants must be. "
                        f"Received non-list non-tuple dtype {str(arg)}"
                    )
                if not all(isinstance(dtype, torch.dtype) for dtype in arg):
                    raise AssertionError(f"Unknown dtype in {str(arg)}")
        else:
            if not all(isinstance(arg, torch.dtype) for arg in args):
                raise AssertionError(f"Unknown dtype in {str(args)}")

        self.args = args
        self.device_type = device_type

    def __call__(self, fn):
        d = getattr(fn, "dtypes", {})
        if self.device_type in d:
            raise AssertionError(f"dtypes redefinition for {self.device_type}")
        d[self.device_type] = self.args
        fn.dtypes = d
        return fn


# Overrides specified dtypes on the CPU.
class dtypesIfCPU(dtypes):
    def __init__(self, *args):
        super().__init__(*args, device_type="cpu")


# Overrides specified dtypes on CUDA.
class dtypesIfCUDA(dtypes):
    def __init__(self, *args):
        super().__init__(*args, device_type="cuda")


# Overrides specified dtypes on Intel GPU.
class dtypesIfXPU(dtypes):
    def __init__(self, *args):
        super().__init__(*args, device_type="xpu")


class dtypesIfMPS(dtypes):
    def __init__(self, *args):
        super().__init__(*args, device_type="mps")


class dtypesIfHPU(dtypes):
    def __init__(self, *args):
        super().__init__(*args, device_type="hpu")


class dtypesIfPRIVATEUSE1(dtypes):
    def __init__(self, *args):
        super().__init__(*args, device_type=torch._C._get_privateuse1_backend_name())


def onlyCPU(fn):
    return onlyOn("cpu")(fn)


def onlyCUDA(fn):
    return onlyOn("cuda")(fn)


def onlyMPS(fn):
    return onlyOn("mps")(fn)


def onlyXPU(fn):
    return onlyOn("xpu")(fn)


def onlyHPU(fn):
    return onlyOn("hpu")(fn)


def onlyPRIVATEUSE1(fn):
    device_type = torch._C._get_privateuse1_backend_name()
    device_mod = getattr(torch, device_type, None)
    if device_mod is None:
        reason = f"Skip as torch has no module of {device_type}"
        return unittest.skip(reason)(fn)
    return onlyOn(device_type)(fn)


def onlyAccelerator(fn):
    """Skip test if not running on an accelerator device (i.e., skip on CPU and meta)."""

    @wraps(fn)
    def only_fn(self, *args, **kwargs):
        if self.device_type in ("cpu", "meta"):
            reason = "onlyAccelerator: doesn't run on CPU or meta devices"
            raise unittest.SkipTest(reason)
        return fn(self, *args, **kwargs)

    add_skip_condition(
        only_fn,
        _skips_on_device_type(lambda device_type: device_type in ("cpu", "meta")),
        "onlyAccelerator: doesn't run on CPU or meta devices",
    )
    only_fn._preserves_device_arguments = only_fn
    return only_fn


def onlyCUDAAndPRIVATEUSE1(fn):
    @wraps(fn)
    def only_fn(self, *args, **kwargs):
        if self.device_type not in ("cuda", torch._C._get_privateuse1_backend_name()):
            reason = f"onlyCUDAAndPRIVATEUSE1: doesn't run on {self.device_type}"
            raise unittest.SkipTest(reason)

        return fn(self, *args, **kwargs)

    add_skip_condition(
        only_fn,
        _skips_on_device_type(
            lambda device_type: device_type
            not in ("cuda", torch._C._get_privateuse1_backend_name())
        ),
        "onlyCUDAAndPRIVATEUSE1: doesn't run on this device type",
    )
    return only_fn


def disablecuDNN(fn):
    @wraps(fn)
    def disable_cudnn(self, *args, **kwargs):
        if self.device_type == "cuda" and self.has_cudnn():
            with torch.backends.cudnn.flags(enabled=False):
                return fn(self, *args, **kwargs)
        return fn(self, *args, **kwargs)

    return disable_cudnn


def disableMkldnn(fn):
    @wraps(fn)
    def disable_mkldnn(self, *args, **kwargs):
        if torch.backends.mkldnn.is_available():
            with torch.backends.mkldnn.flags(enabled=False):
                return fn(self, *args, **kwargs)
        return fn(self, *args, **kwargs)

    return disable_mkldnn


def expectedFailureCPU(fn):
    return expectedFailure("cpu")(fn)


def expectedFailureCUDA(fn):
    return expectedFailure("cuda")(fn)


def expectedFailureIfRocm(fn):
    return expectedFailure("cuda")(fn) if TEST_WITH_ROCM else fn


def expectedFailureXPU(fn):
    return expectedFailure("xpu")(fn)


def _test_case_device_type(slf) -> str | None:
    # Device-generic classes carry device_type; inductor-style TestCases carry a
    # device string; the rest run on whatever accelerator is current.
    for attr in ("device_type", "device"):
        value = getattr(slf, attr, None)
        if isinstance(value, str):
            return torch.device(value).type
    acc = torch.accelerator.current_accelerator()
    return None if acc is None else acc.type


def xfailOn(
    device_type: str | Sequence[str],
    *,
    msg: str,
    condition: Callable[[dict[str, Any]], bool] | None = None,
):
    """Mark a device-generic test as an expected failure on the given device types.

    Like ``expectedFailure(device_type)``, a passing test fails with
    "Unexpected success". The differences: a failing test is reported as xfail
    with ``msg`` as the reason (as a skip under plain unittest, where an xfail
    cannot carry a reason) instead of as a pass; ``SkipTest`` raised by the test
    propagates; and the device is read from ``self.device_type`` only, with no
    fallback to ``self.device``. Prefer ``xfailOn`` when the failure should stay
    visible with its tracking issue.

    ``condition``, if given, receives the test's parameters (e.g. ``dtype``,
    ``op``, parametrized args) and narrows the xfail to the instances where it
    returns True. It requires the test class to be instantiated by
    ``instantiate_device_type_tests`` or ``instantiate_parametrized_tests``;
    without ``condition`` the decorator works on any TestCase.

    Example::

        @xfailOn(("xpu", "mps"), msg="<issue_url>")
        def test_foo(self, device): ...


        @xfailOn("xpu", msg="...", condition=lambda p: p["dtype"] == torch.bool)
        @dtypes(torch.float, torch.bool)
        def test_bar(self, device, dtype): ...
    """
    device_types = (device_type,) if isinstance(device_type, str) else (*device_type,)
    if not device_types or not all(isinstance(d, str) and d for d in device_types):
        raise ValueError("xfailOn requires one or more device type strings")

    def expected_failure(
        fn: Callable[Concatenate[Any, _P], _T],
    ) -> Callable[Concatenate[Any, _P], _T]:
        @wraps(fn)
        def efail_fn(self: Any, *args: _P.args, **kwargs: _P.kwargs) -> _T:
            # The device comes from the test instance rather than the test's
            # params, which hold no device for tests that take none.
            if _test_case_device_type(self) not in device_types:
                return fn(self, *args, **kwargs)
            try:
                fn(self, *args, **kwargs)
            except unittest.SkipTest:
                raise
            except Exception as e:
                if "PYTEST_CURRENT_TEST" in os.environ:
                    import pytest

                    pytest.xfail(msg)
                raise unittest.SkipTest(f"expected failure: {msg}") from e
            raise AssertionError(f"Unexpected success: {msg}")

        return efail_fn

    if condition is None:
        return expected_failure
    return decorateIf(expected_failure, condition)


def expectedFailureMeta(fn):
    return skipIfTorchDynamo()(expectedFailure("meta")(fn))


def expectedFailureXLA(fn):
    return expectedFailure("xla")(fn)


def expectedFailureHPU(fn):
    return expectedFailure("hpu")(fn)


def expectedFailureMPS(fn):
    return expectedFailure("mps")(fn)


def expectedFailureMPSComplex(fn):
    return expectedFailure("mps", torch.complex64)(fn)


def expectedFailureMPSPre27(fn):
    import platform

    version = float(".".join(platform.mac_ver()[0].split(".")[:2]) or -1)
    if not version or version < 1.0:  # cpu or other unsupported device
        return fn
    if version < 27.0:
        return expectedFailure("mps")(fn)
    return fn


def expectedFailureMPSPre15(fn):
    import platform

    version = float(".".join(platform.mac_ver()[0].split(".")[:2]) or -1)
    if not version or version < 1.0:  # cpu or other unsupported device
        return fn
    if version < 15.0:
        return expectedFailure("mps")(fn)
    return fn


def expectedFailureMPSPre14(fn):
    import platform

    version = float(".".join(platform.mac_ver()[0].split(".")[:2]) or -1)
    if not version or version < 1.0:  # cpu or other unsupported device
        return fn
    if version < 14.0:
        return expectedFailure("mps")(fn)
    return fn


# Skips a test on CPU if LAPACK is not available.
def skipCPUIfNoLapack(fn):
    return skipCPUIf(not torch._C.has_lapack, "PyTorch compiled without Lapack")(fn)


# Skips a test on CPU if FFT is not available.
def skipCPUIfNoFFT(fn):
    return skipCPUIf(not torch._C.has_spectral, "PyTorch is built without FFT support")(
        fn
    )


# Skips a test on CPU if MKL is not available.
def skipCPUIfNoMkl(fn):
    return skipCPUIf(not TEST_MKL, "PyTorch is built without MKL support")(fn)


# Skips a test on CPU if MKL Sparse is not available (it's not linked on Windows).
def skipCPUIfNoMklSparse(fn):
    return skipCPUIf(
        IS_WINDOWS or not TEST_MKL, "PyTorch is built without MKL support"
    )(fn)


# Skips a test on CPU if mkldnn is not available.
def skipCPUIfNoMkldnn(fn):
    return skipCPUIf(
        not torch.backends.mkldnn.is_available(),
        "PyTorch is built without mkldnn support",
    )(fn)


# Skips a test on CUDA if MAGMA is not available.
def skipCUDAIfNoMagma(fn):
    return skipCUDAIf("no_magma", "no MAGMA library detected")(
        skipCUDANonDefaultStreamIf(True)(fn)
    )


def has_cusolver():
    return not TEST_WITH_ROCM


def has_hipsolver():
    return TEST_WITH_ROCM


# Skips a test on CUDA if cuSOLVER is not available,
# and on ROCm if MAGMA is not available.
def skipCUDAIfNoCusolverROCMIfNoMagma(fn):
    if TEST_WITH_ROCM:
        return skipCUDAIfNoMagma(fn)
    else:
        return skipCUDAIfNoCusolver(fn)


# Skips a test on CUDA/ROCM if cuSOLVER/hipSOLVER is not available
def skipCUDAIfNoCusolver(fn):
    return skipCUDAIf(
        not has_cusolver() and not has_hipsolver(), "cuSOLVER not available"
    )(fn)


# Skips a test if both cuSOLVER and MAGMA are not available
def skipCUDAIfNoMagmaAndNoCusolver(fn):
    if has_cusolver():
        return fn
    else:
        # cuSolver is disabled on cuda < 10.1.243, tests depend on MAGMA
        return skipCUDAIfNoMagma(fn)


# Skips a test on CUDA when using ROCm.
def skipCUDAIfRocm(func=None, *, msg="test doesn't currently work on the ROCm stack"):
    def dec_fn(fn):
        reason = f"skipCUDAIfRocm: {msg}"
        return skipCUDAIf(TEST_WITH_ROCM, reason=reason)(fn)

    if func:
        return dec_fn(func)
    return dec_fn


# Skips a test on CUDA when the device is a MIG slice, which has a fraction of a
# full GPU's SMs and memory.
def skipCUDAIfMIG(func=None, *, msg="test doesn't work on a MIG slice"):
    def dec_fn(fn):
        @wraps(fn)
        def wrap_fn(self, *args, **kwargs):
            if self.device_type == "cuda" and IS_MIG:
                raise unittest.SkipTest(f"skipCUDAIfMIG: {msg}")
            return fn(self, *args, **kwargs)

        return wrap_fn

    if func:
        return dec_fn(func)
    return dec_fn


# Skips a test on CUDA when not using ROCm.
def skipCUDAIfNotRocm(fn):
    return skipCUDAIf(
        not TEST_WITH_ROCM, "test doesn't currently work on the CUDA stack"
    )(fn)


# Skips a test on CUDA if ROCm is unavailable or its version is lower than requested.
def skipCUDAIfRocmVersionLessThan(version=None):
    def dec_fn(fn):
        @wraps(fn)
        def wrap_fn(self, *args, **kwargs):
            if self.device_type == "cuda":
                if not TEST_WITH_ROCM:
                    reason = "ROCm not available"
                    raise unittest.SkipTest(reason)
                rocm_version_tuple = _get_torch_rocm_version()
                if (
                    rocm_version_tuple is None
                    or version is None
                    or rocm_version_tuple < tuple(version)
                ):
                    reason = (
                        f"ROCm {rocm_version_tuple} is available but {version} required"
                    )
                    raise unittest.SkipTest(reason)

            return fn(self, *args, **kwargs)

        return wrap_fn

    return dec_fn


# Skips a test on CUDA if ROCm hipBLASLt is unavailable or its version is lower than requested.
def skipCUDAIfRocmHipBlasltVersionLessThan(version=None):
    def dec_fn(fn):
        @wraps(fn)
        def wrap_fn(self, *args, **kwargs):
            if self.device_type == "cuda":
                if not TEST_WITH_ROCM:
                    reason = "ROCm not available"
                    raise unittest.SkipTest(reason)
                hipblaslt_version_tuple = _get_torch_hipblaslt_version()
                if (
                    hipblaslt_version_tuple is None
                    or version is None
                    or hipblaslt_version_tuple < tuple(version)
                ):
                    reason = f"hipBLASLt {hipblaslt_version_tuple} is available but {version} required"
                    raise unittest.SkipTest(reason)

            return fn(self, *args, **kwargs)

        return wrap_fn

    return dec_fn


# Skips a test on CUDA when using ROCm.
def skipCUDAIfNotMiopenSuggestNHWC(fn):
    return skipCUDAIf(
        not TEST_WITH_MIOPEN_SUGGEST_NHWC,
        "test doesn't currently work without MIOpen NHWC activation",
    )(fn)


# Skips a test for specified CUDA versions, given in the form of a list of [major, minor]s.
def skipCUDAVersionIn(versions: list[tuple[int, int]] | None = None):
    def dec_fn(fn):
        @wraps(fn)
        def wrap_fn(self, *args, **kwargs):
            version = _get_torch_cuda_version()
            if version == (0, 0):  # cpu or rocm
                return fn(self, *args, **kwargs)
            if version in (versions or []):
                reason = f"test skipped for CUDA version {version}"
                raise unittest.SkipTest(reason)
            return fn(self, *args, **kwargs)

        return wrap_fn

    return dec_fn


# Skips a test for CUDA versions less than specified, given in the form of [major, minor].
def skipCUDAIfVersionLessThan(versions: tuple[int, int] | None = None):
    def dec_fn(fn):
        @wraps(fn)
        def wrap_fn(self, *args, **kwargs):
            version = _get_torch_cuda_version()
            if version == (0, 0):  # cpu or rocm
                return fn(self, *args, **kwargs)
            if version < versions:
                reason = f"test skipped for CUDA versions < {version}"
                raise unittest.SkipTest(reason)
            return fn(self, *args, **kwargs)

        return wrap_fn

    return dec_fn


# Skips a test on CUDA if cuDNN is unavailable or its version is lower than requested.
def skipCUDAIfCudnnVersionLessThan(version=0):
    def dec_fn(fn):
        @wraps(fn)
        def wrap_fn(self, *args, **kwargs):
            if self.device_type == "cuda":
                if self.no_cudnn:
                    reason = "cuDNN not available"
                    raise unittest.SkipTest(reason)
                if self.cudnn_version is None or self.cudnn_version < version:
                    reason = f"cuDNN version {self.cudnn_version} is available but {version} required"
                    raise unittest.SkipTest(reason)

            return fn(self, *args, **kwargs)

        return wrap_fn

    return dec_fn


# Skips a test on CUDA if cuSparse generic API is not available
def skipCUDAIfNoCusparseGeneric(fn):
    return skipCUDAIf(not TEST_CUSPARSE_GENERIC, "cuSparse Generic API not available")(
        fn
    )


def skipCUDAIfNoHipsparseGeneric(fn):
    return skipCUDAIf(
        not TEST_HIPSPARSE_GENERIC, "hipSparse Generic API not available"
    )(fn)


def skipCUDAIfNoSparseGeneric(fn):
    return skipCUDAIf(
        not (TEST_CUSPARSE_GENERIC or TEST_HIPSPARSE_GENERIC),
        "Sparse Generic API not available",
    )(fn)


def skipCUDAIfNoCudnn(fn):
    return skipCUDAIfCudnnVersionLessThan(0)(fn)


def skipCUDAIfMiopen(fn):
    return skipCUDAIf(torch.version.hip is not None, "Marked as skipped for MIOpen")(fn)


def skipCUDAIfNoMiopen(fn):
    return skipCUDAIf(torch.version.hip is None, "MIOpen is not available")(
        skipCUDAIfNoCudnn(fn)
    )


def skipLazy(fn):
    return skipLazyIf(True, "test doesn't work with lazy tensors")(fn)


def skipMeta(fn):
    return skipMetaIf(True, "test doesn't work with meta tensors")(fn)


def skipXLA(fn):
    return skipXLAIf(True, "Marked as skipped for XLA")(fn)


def skipMPS(fn):
    return skipMPSIf(True, "test doesn't work on MPS backend")(fn)


def skipHPU(fn):
    return skipHPUIf(True, "test doesn't work on HPU backend")(fn)


def skipXPU(fn):
    return skipXPUIf(True, "test doesn't work on XPU backend")(fn)


def skipPRIVATEUSE1(fn):
    return skipPRIVATEUSE1If(True, "test doesn't work on privateuse1 backend")(fn)


# TODO: the "all" in the name isn't true anymore for quite some time as we have also have for example XLA and MPS now.
#  This should probably enumerate all available device type test base classes.
def get_all_device_types() -> list[str]:
    return ["cpu"] if not torch.cuda.is_available() else ["cpu", "cuda"]


# skip since currently flex attention requires at least `avx2` support on CPU.
IS_FLEX_ATTENTION_CPU_PLATFORM_SUPPORTED = (
    not IS_MACOS
    and torch.cpu._is_avx2_supported()
    and os.getenv("ATEN_CPU_CAPABILITY") != "default"
)
IS_FLEX_ATTENTION_XPU_PLATFORM_SUPPORTED = (
    torch.xpu.is_available() and torch.utils._triton.has_triton()
)
IS_FLEX_ATTENTION_CUDA_PLATFORM_SUPPORTED = (
    torch.cuda.is_available()
    and torch.utils._triton.has_triton()
    and torch.cuda.get_device_capability() >= (8, 0)
)
IS_FLEX_ATTENTION_MPS_PLATFORM_SUPPORTED = torch.mps.is_available()
flex_attention_supported_platform = unittest.skipUnless(
    IS_FLEX_ATTENTION_XPU_PLATFORM_SUPPORTED
    or (
        IS_FLEX_ATTENTION_CPU_PLATFORM_SUPPORTED
        and not torch.xpu.is_available()
        and not torch.cuda.is_available()
    )
    or IS_FLEX_ATTENTION_CUDA_PLATFORM_SUPPORTED
    or IS_FLEX_ATTENTION_MPS_PLATFORM_SUPPORTED,
    "Requires CUDA and Triton, Intel GPU and triton, MPS, or CPU with avx2 and later",
)
if (
    torch.version.hip
    and torch.cuda.device_count() > 0
    and "gfx94" in torch.cuda.get_device_properties(0).gcnArchName
):
    e4m3_type = torch.float8_e4m3fnuz
    e5m2_type = torch.float8_e5m2fnuz
    E4M3_MAX_POS = torch.finfo(torch.float8_e4m3fnuz).max
    E5M2_MAX_POS = torch.finfo(torch.float8_e5m2fnuz).max
else:
    e4m3_type = torch.float8_e4m3fn
    e5m2_type = torch.float8_e5m2
    E4M3_MAX_POS = torch.finfo(torch.float8_e4m3fn).max
    E5M2_MAX_POS = torch.finfo(torch.float8_e5m2).max
