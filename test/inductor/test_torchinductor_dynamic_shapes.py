# Owner(s): ["module: inductor"]
import contextlib
import functools
import importlib
import inspect
import itertools
import math
import operator
import os
import re
import sys
import textwrap
import types
import unittest

import sympy

import torch
import torch.library
from torch._dynamo.device_interface import DeviceInterface, get_interface_for_device
from torch._dynamo.eval_frame import _debug_get_cache_entry_list
from torch._dynamo.testing import CompileCounterWithBackend, make_test_cls_with_patches
from torch._dynamo.utils import counters
from torch._functorch._aot_autograd.autograd_cache import AOTAutogradCache
from torch._inductor import config, ir, metrics
from torch._inductor.choices import InductorChoices
from torch._inductor.codegen.wrapper import PythonWrapperCodegen
from torch._inductor.graph import GraphLowering
from torch._inductor.lowering import lowerings
from torch._inductor.test_case import TestCase
from torch._inductor.utils import run_and_get_code
from torch._inductor.virtualized import V
from torch.fx.experimental.sym_node import magic_methods, method_to_operator
from torch.testing import FileCheck, make_tensor
from torch.testing._internal.common_cuda import IS_SM89
from torch.testing._internal.common_device_type import (
    instantiate_device_type_tests,
    largeTensorTest,
    onlyAccelerator,
    onlyCPU,
    preserves_device_selection,
    skipPRIVATEUSE1,
)
from torch.testing._internal.common_utils import (
    HardwareClassification,
    IS_ARM64,
    IS_FBCODE,
    MI350_ARCH,
    parametrize,
    serialTest,
    skipIfRocm,
    skipIfRocmArch,
    subtest,
    TEST_CUDA_MEM_LEAK_CHECK,
    TEST_WITH_ASAN,
)
from torch.testing._internal.inductor_utils import (
    clone_preserve_strides_offset,
    HAS_GPU,
    HAS_MPS,
    HAS_TRITON,
    patch_inductor_backend,
    RUN_CPU,
)
from torch.utils._triton import has_triton_for_device


def _triton_unavailable(device_type):
    """Whether inductor would lower `device_type` through Triton but cannot.

    The backend inductor picks decides whether the question applies at all, so
    non-Triton devices (MPS) and future in-tree backends need no table here.

    Backends that report their own Triton support are asked through
    has_triton_for_device, which answers per device: HAS_TRITON is process-wide
    and can be True because a *different* device has a working Triton. Backends
    that leave is_triton_capable at the base implementation cannot be asked
    (the base reports False, and has_triton only counts interfaces reporting
    True), so they fall back to HAS_TRITON. That is a deliberate policy: it
    keeps such accelerators, torch_npu among them, covered instead of skipping
    them wholesale; they can opt into the exact answer by overriding the hook.
    """
    if not is_triton_backend(device_type):
        return False
    try:
        interface = get_interface_for_device(device_type)
    except NotImplementedError:
        # No registered interface: nothing can lower this device through Triton.
        return True
    if interface.is_triton_capable is DeviceInterface.is_triton_capable:
        return not HAS_TRITON
    return not has_triton_for_device(device_type)


def _copy_collection_device(prefix):
    """Mirror the instantiated device onto `_device_at_collection`.

    instantiate_device_type_tests records the device each variant was built for
    in `_device_type_at_collection`, and only when the class's setup hooks are
    marked as preserving device selection. The decorators that decide skips
    during collection read `_device_at_collection` instead - copy_tests used to
    set it directly - so without this they can only skip at run time.
    """
    for name in list(globals()):
        if not name.startswith(prefix):
            continue
        cls = globals()[name]
        device = vars(cls).get("_device_type_at_collection")
        if device is not None:
            cls._device_at_collection = device


# Make the helper files in test/ importable
pytorch_test_dir = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
sys.path.append(pytorch_test_dir)
from inductor.test_torchinductor import (  # @manual=fbcode//caffe2/test/inductor:test_inductor-library
    check_model,
    CommonTemplate,
    copy_tests,
    is_triton_backend,
    TestFailure,
)


importlib.import_module("filelock")

# xfail by default, set is_skip=True to skip
test_failures = {
    # A symbolic rnumel defeats should_use_persistent_reduction for BOTH halves
    # of the model, so the parent stops emitting triton_per_ and the
    # persistent-vs-looped contrast the test asserts no longer exists.
    "test_regional_codegen_only_config_cpp_wrapper_dynamic_shapes": TestFailure(
        ("cuda", "xpu"), is_skip=True
    ),
    # PDL tests are CUDA SM90+ only, skip on CPU
    "test_pdl_mutation_dynamic_shapes": TestFailure(("cpu",), is_skip=True),
    "test_pdl_template_and_delay_dynamic_shapes": TestFailure(("cpu",), is_skip=True),
    # dynamic shapes do not fold the final reduction into a mix order reduction
    "test_pdl_kernel_after_folded_reduction_waits_dynamic_shapes": TestFailure(
        ("cuda",)
    ),
    # With tensorify enabled, SymInt div no longer graph-breaks; the full
    # model compiles but Inductor hangs on the complex dynamic-shape graph.
    "test_AllenaiLongformerBase_repro_dynamic_shapes": TestFailure(
        ("cpu", "cuda", "xpu"), is_skip=True
    ),
    "test_argmax_argmin_with_duplicates_dynamic_shapes": TestFailure(("mps",)),
    "test_index_propagation_abs_dynamic_shapes": TestFailure(("mps",)),
    "test_index_propagation_floordiv_dynamic_shapes": TestFailure(("mps",)),
    "test_index_propagation_remainder_dynamic_shapes": TestFailure(("mps",)),
    # "topological sort did not consume all nodes", see
    # https://github.com/pytorch/pytorch/issues/210796
    "test_index_put_randperm_values_read_self_op_accumulate_dynamic_shapes": TestFailure(
        ("cpu", "cuda", "mps", "xpu")
    ),
    "test_index_put_randperm_values_read_self_op_index_add__dynamic_shapes": TestFailure(
        ("cpu", "cuda", "mps", "xpu")
    ),
    "test_reflection_pad2d_backward_dynamic_shapes": TestFailure(
        ("mps",), is_skip=True
    ),
    # MPS launches Min(rnumel, max_threadgroup_size) reduction threads, so a
    # reduction whose dynamic size is 0 at runtime launches none and its
    # outputs are not written.
    "test_var_mean_empty_size_oblivious": TestFailure(("mps",), is_skip=True),
    "test_var_mean_empty_slice": TestFailure(("mps",), is_skip=True),
}

if any(os.getenv("BUILD_ENVIRONMENT", "").endswith(x) for x in ("-debug", "-asan")):
    # Fails with TORCH_INTERNAL_ASSERT(!is_heap_allocated()), see https://github.com/pytorch/pytorch/issues/130073
    # After https://github.com/pytorch/pytorch/pull/161586, starts failing UBSAN so we can't even xfail.
    # Root cause seems to be SymInt issues in StorageImpl, see
    # https://github.com/pytorch/pytorch/pull/161586#issuecomment-3246530671
    test_failures["test_resize_as_dynamic_shapes"] = TestFailure(
        ("cpu", "cuda"), is_skip=True
    )
    test_failures["test_resize_dynamic_shapes"] = TestFailure(
        ("cpu", "cuda"), is_skip=True
    )


def make_dynamic_cls(cls, xfail_prop="_expected_failure_dynamic"):
    def skip_dynamic_failures(test):
        if inspect.unwrap(test).__name__ in (
            "test_conv_transpose2d_forward_triton",
            "test_conv_transpose2d_output_padding_triton",
            "test_conv_transpose1d_triton_fallback",
        ):
            return unittest.skip("Expected codegen failure under dynamic shapes")(test)
        return test

    return make_test_cls_with_patches(
        cls,
        "DynamicShapes",
        "_dynamic_shapes",
        (torch._dynamo.config, "assume_static_by_default", False),
        xfail_prop=xfail_prop,
        decorator=skip_dynamic_failures,
    )


DynamicShapesCommonTemplate = make_dynamic_cls(CommonTemplate)


class DynamicShapesTestCase(TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls._triton_assert_stack = contextlib.ExitStack()
        cls._triton_assert_stack.enter_context(
            config.patch(
                {
                    "test_configs.runtime_triton_dtype_assert": True,
                    "test_configs.runtime_triton_shape_assert": True,
                }
            )
        )

    @classmethod
    def tearDownClass(cls):
        cls._triton_assert_stack.close()
        super().tearDownClass()


class DynamicShapesOpTests:
    # Reinplacing adds independent overlap guards for sizes 0/1.
    @config.patch(disabled_passes="reinplace_inplaceable_ops")
    @torch.fx.experimental._config.patch(backed_size_oblivious=True)
    def test_slice_scatter_default_end_size_oblivious(self):
        def fn(x):
            output = torch.zeros_like(x, dtype=torch.int32)
            output[1:] = x[:-1]
            return output

        counter = CompileCounterWithBackend("inductor")
        compiled_fn = torch.compile(fn, backend=counter, dynamic=True, fullgraph=True)
        for size in (2, 0, 1, 7, 35):
            with self.subTest(size=size):
                x = torch.arange(size, dtype=torch.int64, device=self.device)
                self.assertEqual(compiled_fn(x), fn(x))
        self.assertEqual(counter.frame_count, 1)

    @torch.fx.experimental._config.patch(backed_size_oblivious=True)
    def test_var_mean_empty_size_oblivious(self):
        # A backed size can be 0 here, so the Welford mean needs the empty check.
        def fn(x):
            return (*torch.var_mean(x, 0), *torch.var_mean(x))

        # The reduced size s - 1 has a value range starting at -1.
        def fn_slice(x):
            return fn(x[1:])

        for f, sizes in ((fn, (5, 0)), (fn_slice, (5, 1))):
            counter = CompileCounterWithBackend("inductor")
            compiled_fn = torch.compile(
                f, backend=counter, dynamic=True, fullgraph=True
            )
            for size in sizes:
                with self.subTest(fn=f.__name__, size=size):
                    x = torch.randn(size, 4, device=self.device)
                    self.assertEqual(compiled_fn(x), f(x))
            self.assertEqual(counter.frame_count, 1)

    def test_var_mean_empty_slice(self):
        # x[2:] has the symbolic size s - 2, which is 0 for an input of size 2.
        def fn(x):
            return (*torch.var_mean(x[2:], 0), *torch.var_mean(x[2:]))

        compiled_fn = torch.compile(fn, dynamic=True, fullgraph=True)
        for size in (5, 2):
            with self.subTest(size=size):
                x = torch.randn(size, 4, device=self.device)
                self.assertEqual(compiled_fn(x), fn(x))

    def test_truncdiv_invalid_nan_comparison(self):
        def fn(x, y):
            n = torch.div(x.shape[1], y.shape[1], rounding_mode="trunc")
            return x.new_zeros(()) + n

        x = torch.randn(2, 512, device=self.device)
        y = torch.randn(2, 64, device=self.device)
        self.assertEqual(torch.compile(fn, dynamic=True)(x, y), fn(x, y))

    @torch._dynamo.config.patch(assume_static_by_default=False)
    def test_prod_backward_keeps_input_shape_dynamic(self):
        def fn(x):
            return torch.prod(x, 3, keepdim=True)

        self.common(
            fn,
            (torch.randn(8, 10, 3, 2, requires_grad=True),),
            check_gradient=True,
            assert_dynamic_dims={0: (0, 1, 2, 3)},
        )

    def test_float_pow_symint_exponent(self):
        # Bias correction as in Adam-like optimizers: FloatPow(0.95, ToFloat(s0))
        def fn(x):
            return torch.lerp(x, x * 2, 0.05 / (1.0 - 0.95 ** x.shape[0]))

        cfn = torch.compile(fn, fullgraph=True, dynamic=True)
        for n in (8, 13):
            x = torch.randn(n, device=self.device)
            self.assertEqual(cfn(x), fn(x))


if RUN_CPU:

    class DynamicShapesCpuTests(DynamicShapesOpTests, TestCase):
        hw_classification = HardwareClassification.CPU
        common = check_model
        device = "cpu"

        @torch._dynamo.config.patch(assume_static_by_default=False)
        def test_assert_dynamic_dims_disables_aot_autograd_cache(self):
            counters.clear()
            AOTAutogradCache.clear()

            def fn(x):
                return torch.prod(x, 3, keepdim=True)

            for _ in range(2):
                self.common(
                    fn,
                    (torch.randn(8, 10, 3, 2, requires_grad=True),),
                    check_gradient=True,
                    assert_dynamic_dims={0: (0, 1, 2, 3)},
                )

            self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 0)

        def test_bincount_weighted_count_nonzero_dtype(self):
            def fn(x, weights):
                counts = torch.bincount(x, weights=weights, minlength=6)
                return counts, counts.count_nonzero()

            x = torch.tensor(
                [0, 2, 2, 3, 1, 0, 3, 3],
                dtype=torch.int64,
            )
            weights = torch.tensor(
                [1.0, -2.0, 3.0, 0.0, 4.0, -5.0, 6.0, 7.0],
                dtype=torch.float32,
            )

            expected = fn(x, weights)
            for dynamic in [False, True]:
                torch._dynamo.reset()
                compiled_fn = torch.compile(
                    fn,
                    backend="inductor",
                    fullgraph=True,
                    dynamic=dynamic,
                )
                actual = compiled_fn(x, weights)
                self.assertEqual(actual[0], expected[0])
                self.assertEqual(actual[1], expected[1])

    copy_tests(DynamicShapesCommonTemplate, DynamicShapesCpuTests, "cpu", test_failures)


if not TEST_WITH_ASAN:

    class DynamicShapesGPUTests(
        DynamicShapesOpTests, DynamicShapesCommonTemplate, DynamicShapesTestCase
    ):
        hw_classification = HardwareClassification.ACCELERATOR
        # Lets instantiate_device_type_tests record the device it built each
        # variant for; see _copy_collection_device.
        setUpClass = classmethod(
            preserves_device_selection(DynamicShapesTestCase.setUpClass.__func__)
        )

        # Only the harness is decoupled here. CommonTemplate (in
        # test_torchinductor.py) still reads GPU_TYPE in ~271 places, e.g. the
        # `if self.device == GPU_TYPE:` branches and a few
        # `torch.randn(..., device=GPU_TYPE)` allocations, so on a non-GPU_TYPE
        # variant those assertions are dropped and those tests keep targeting
        # GPU_TYPE until #193118 migrates CommonTemplate. Do not read the
        # generated variants as full per-device coverage of CommonTemplate.

        # Matches the patch main applied to check_model_gpu; without it the
        # GPU-shape tests would inherit whatever triton.cudagraphs the
        # environment sets.
        @torch._inductor.config.patch("triton.cudagraphs", False)
        def common(self, model, example_inputs, kwargs=None, **opts):
            # check_model_gpu resolves the target device from the process-wide
            # GPU_TYPE, which would make every generated variant exercise that
            # single backend. This class is instantiated once per device, so
            # move the model and inputs to the injected device instead.
            device = self.device
            if hasattr(model, "to"):
                model = model.to(device=device)
            if opts.get("copy_to_gpu", True):
                example_inputs = tuple(
                    clone_preserve_strides_offset(x, device=device)
                    for x in example_inputs
                )

            check_model(self, model, example_inputs, kwargs, **opts)

            if opts.get("check_lowp", True):

                def downcast_fn(x):
                    if not isinstance(x, torch.Tensor) or x.dtype != torch.float:
                        return x
                    return torch.empty_strided(
                        x.size(), x.stride(), device=device, dtype=torch.half
                    ).copy_(x)

                example_inputs = list(map(downcast_fn, example_inputs))
                if hasattr(model, "to"):
                    model = model.to(torch.half)
                lowp_opts = dict(opts)
                if lowp_opts.get("rtol") is not None:
                    lowp_opts["rtol"] = max(2e-3, lowp_opts["rtol"])
                check_model(self, model, example_inputs, kwargs, **lowp_opts)

        @preserves_device_selection
        def setUp(self):
            # Skip devices whose inductor backend needs (but lacks) a working
            # Triton installation instead of failing with "Cannot find a
            # working triton installation".
            if _triton_unavailable(self.device_type):
                self.skipTest("Inductor requires a working Triton installation")
            super().setUp()
            self.device = self.device_type

    instantiate_device_type_tests(
        DynamicShapesGPUTests,
        globals(),
        allow_xpu=True,
        allow_mps=True,
        except_for="cpu",
    )

    # copy_tests used to consult `test_failures` per device suffix when
    # creating the GPU variant classes. instantiate_device_type_tests has
    # no equivalent mechanism, so re-attach the non-CPU xfail/skip markers
    # to the generated variant classes, matching the copy_tests semantics.
    # NB: the template tests are exposed on the variant classes through MRO
    # inheritance under their original (unsuffixed) names; wrapping a
    # variant's attribute only affects that variant, not the shared template
    # method used by the other device variants.
    #
    # NB: the fixups below run inside a function on purpose. pytest collects
    # unittest.TestCase subclasses under *any* module-level name, so a loop
    # variable left bound to a variant class in globals() (e.g. `_cls`) would
    # be re-collected as a duplicate test node whose unittest setUpClass
    # fixture does not run when a CI test shard selects that node standalone,
    # failing with "AttributeError: type object 'DynamicShapesGPUTestsMPS'
    # has no attribute 'primary_device'".
    def _reattach_markers_and_guards():
        for _name, _failure in test_failures.items():
            for _suffix in _failure.suffixes:
                if _suffix == "cpu":
                    # CPU entries are still applied by copy_tests above.
                    continue
                _variant_cls = globals().get(f"DynamicShapesGPUTests{_suffix.upper()}")
                _test = getattr(_variant_cls, _name, None)
                if _test is None:
                    # Variant class not generated on this machine (e.g. no XPU).
                    continue

                # unittest.expectedFailure mutates the test item in place on
                # Python >= 3.12, which would mark the shared template method for
                # every device variant. Bind the method into a per-variant copy
                # first (same technique as copy_tests) so the marker only applies
                # to this variant.
                @functools.wraps(_test)
                def _copy(self, _test=_test):
                    return _test(self)

                _marker = (
                    unittest.skip("Skipped!")
                    if _failure.is_skip
                    else unittest.expectedFailure
                )
                setattr(_variant_cls, _name, _marker(_copy))

        _copy_collection_device("DynamicShapesGPUTests")

        # gfx950 shows deterministic mismatches for these two generated tests
        # (conv_with_as_strided numerical mismatch, randint64 distribution for
        # high bounds). The guards are applied per variant after instantiation:
        # doing it before would put the guarded methods into the generic class's
        # own __dict__, and instantiate_device_type_tests would then generate
        # per-device suffixed copies on top of the unguarded MRO-exposed
        # template methods (duplicated tests, unguarded copy reachable).
        for _name in list(globals().keys()):
            if not _name.startswith("DynamicShapesGPUTests"):
                continue
            _cls = globals()[_name]
            for _gfx_name in (
                "test_conv_with_as_strided_dynamic_shapes",
                "test_randint_distribution_dynamic_shapes",
            ):
                if hasattr(_cls, _gfx_name):
                    setattr(
                        _cls,
                        _gfx_name,
                        skipIfRocmArch(MI350_ARCH)(getattr(_cls, _gfx_name)),
                    )

    _reattach_markers_and_guards()


@contextlib.contextmanager
def _record_launches():
    """Record (index dtype, size_hints) for every Triton kernel launched inside the
    block. The index dtype ("i32" or "i64") is the type of the kernel's numel args."""
    from torch._inductor.runtime.triton_heuristics import CachingAutotuner

    launched: list[tuple[str, dict[str, int]]] = []
    run = CachingAutotuner.run

    def recording_run(self, *args, **kwargs):
        signature = self.triton_meta["signature"]
        dtypes = {t for name, t in signature.items() if name.endswith("numel")}
        if dtypes:
            (dtype,) = dtypes
            launched.append((dtype, dict(self.size_hints)))
        return run(self, *args, **kwargs)

    with unittest.mock.patch.object(CachingAutotuner, "run", recording_run):
        yield launched


@contextlib.contextmanager
def _record_launch_numels():
    """Record (index dtype, numel) for every Triton kernel launched inside the block:
    the numel is the product of the numel args passed to that launch."""
    from torch._inductor.runtime.triton_heuristics import CachingAutotuner

    launched: list[tuple[str, int]] = []
    run = CachingAutotuner.run

    def recording_run(self, *args, **kwargs):
        signature = self.triton_meta["signature"]
        numels = [
            (signature[name], arg)
            for name, arg in zip(signature, args)
            if "numel" in name and isinstance(arg, int)
        ]
        if numels:
            dtype = "i64" if any(t == "i64" for t, _ in numels) else "i32"
            launched.append((dtype, math.prod(arg for _, arg in numels)))
        return run(self, *args, **kwargs)

    with unittest.mock.patch.object(CachingAutotuner, "run", recording_run):
        yield launched


def _dispatch_block(code: str) -> str:
    """The first int32/int64 dispatch in the wrapper code's call(), dedented: the
    allocation lines right before it (buffers, in-place reuses, zeroed workspaces),
    its `if ... <= ...:` line and the lines of both branches."""
    lines = code[code.index("def call(") :].splitlines()
    start = next(
        i
        for i, line in enumerate(lines)
        if line.lstrip().startswith("if ") and "<=" in line
    )
    indent = len(lines[start]) - len(lines[start].lstrip())
    allocation = re.compile(
        r"\w+ = (empty_strided_\w+|reinterpret_tensor)\(|\w+\.zero_\(\)"
        r"|\w+ = \w+; del \w+  # reuse"
    )
    first = start
    while first > 0:
        line = lines[first - 1].strip()
        if line.startswith("#") or allocation.match(line):
            first -= 1
        else:
            break
    end = start + 1
    while end < len(lines) and (
        len(lines[end]) - len(lines[end].lstrip()) > indent
        or lines[end].strip() == "else:"
    ):
        end += 1
    block = [line for line in lines[first:end] if not line.strip().startswith("#")]
    return textwrap.dedent("\n".join(block)) + "\n"


_INT32_TEST_LIMIT = 64 * 1024


@contextlib.contextmanager
def _lowered_int32_limit():
    """Make dual_index_dtype_kernels dispatch on `size <= 64K` instead of
    `size <= 2**31 - 1`, so that small test inputs reach both the int32 and the int64
    kernel."""
    from torch._inductor.codegen.simd_kernel_features import SIMDKernelFeatures

    int32_index_conditions = SIMDKernelFeatures.int32_index_conditions

    def lowered(self):
        conds = int32_index_conditions(self)
        return conds and [sympy.Le(cond.lhs, _INT32_TEST_LIMIT) for cond in conds]

    with unittest.mock.patch.object(
        SIMDKernelFeatures, "int32_index_conditions", lowered
    ):
        yield


def _new_ones_after_check(cond):
    # dynamo evaluates comparisons on backed sizes; unbacked ones reach inductor.
    def fn(x, t):
        u = t.item()
        torch._check(cond(u))
        return x.new_ones(u)

    return fn


def _new_ones_from_float(f):
    return lambda x, t: x.new_ones(math.floor(f(x.shape[0]) * 10) % 5 + 1)


_MAGIC_METHOD_CASES = {
    "add": lambda x, t: x.new_ones(x.shape[0] + 1),
    "sub": lambda x, t: x.new_ones(x.shape[0] - 1),
    "mul": lambda x, t: x.new_ones(x.shape[0] * 2),
    "mod": lambda x, t: x.new_ones(x.shape[0] % 3 + 1),
    "int_floordiv": lambda x, t: x.new_ones(x.shape[0] // 2),
    "float_truediv": lambda x, t: x.new_ones(math.floor(x.shape[0] / 2)),
    "pow_by_natural": lambda x, t: x.new_ones(x.shape[0] ** 2),
    "lshift": lambda x, t: x.new_ones(x.shape[0] << 1),
    "rshift": lambda x, t: x.new_ones(x.shape[0] >> 1),
    "bitwise_and": lambda x, t: x.new_ones((x.shape[0] & 3) + 1),
    "bitwise_or": lambda x, t: x.new_ones(x.shape[0] | 3),
    "bitwise_xor": lambda x, t: x.new_ones((x.shape[0] ^ 3) + 1),
    "neg": lambda x, t: x.new_ones(10 + (-x.shape[0])),
    "abs": lambda x, t: x.new_ones(abs(x.shape[0] - 10)),
    "floor": lambda x, t: x.new_ones(math.floor(x.shape[0] / 3)),
    "ceil": lambda x, t: x.new_ones(math.ceil(x.shape[0] / 3)),
    "trunc": lambda x, t: x.new_ones(math.trunc(x.shape[0] / 3)),
    "round": lambda x, t: x.new_ones(round(x.shape[0] / 3)),
    "sym_min": lambda x, t: x.new_ones(torch.sym_min(x.shape[0], 3)),
    "sym_max": lambda x, t: x.new_ones(torch.sym_max(x.shape[0], 3)),
    "sym_float": _new_ones_from_float(torch.sym_float),
    "sym_sqrt": _new_ones_from_float(math.sqrt),
    "sym_cos": _new_ones_from_float(math.cos),
    "sym_tan": _new_ones_from_float(math.tan),
    "sym_sinh": _new_ones_from_float(math.sinh),
    "sym_cosh": _new_ones_from_float(math.cosh),
    "sym_tanh": _new_ones_from_float(math.tanh),
    "sym_atan": _new_ones_from_float(math.atan),
    "sym_log2": _new_ones_from_float(math.log2),
    "sym_asin": _new_ones_from_float(lambda n: math.asin(n / 100)),
    "sym_acos": _new_ones_from_float(lambda n: math.acos(n / 100)),
    "eq": _new_ones_after_check(lambda u: (u == 9) | (u == 8)),
    "ne": _new_ones_after_check(lambda u: u != 3),
    "gt": _new_ones_after_check(lambda u: u > 3),
    "ge": _new_ones_after_check(lambda u: u >= 3),
    "lt": _new_ones_after_check(lambda u: u < 30),
    "le": _new_ones_after_check(lambda u: u <= 30),
    "sym_not": _new_ones_after_check(lambda u: torch.sym_not(u < 3)),
    "sym_ite": lambda x, t: x.new_ones(torch.sym_ite(t.item() > 3, 4, 5)),
}


def _symbolic_operands_backed(x, t):
    n, m = x.shape
    return x + (n // m + n % m) + (100 // n + 100 % n) + (10 - n) * (2 * n)


def _symbolic_operands_unbacked(x, t):
    u = t.item()
    v = t.item() * 3
    return x + (x.shape[0] // u + x.shape[0] % u) + (v // u + v % u)


def _symbolic_operands_negative(x, t):
    u = t.item()
    n = x.shape[0]
    return x + ((-u) // 3 + u % -4 + u // -5 + (-n) // 3 + n % -4 + abs(u - n))


def _assert_lowerings_add_no_guards():
    run_node = GraphLowering.run_node

    def num_asserts(shape_env):
        return sum(map(len, shape_env.deferred_runtime_asserts.values()))

    def checked_run_node(self, n):
        num_guards = len(self._shape_env.guards)
        asserts = num_asserts(self._shape_env)
        out = run_node(self, n)
        if added := [str(g.expr) for g in self._shape_env.guards[num_guards:]]:
            raise AssertionError(f"lowering {n.target} added guards: {added}")
        if num_asserts(self._shape_env) != asserts:
            raise AssertionError(f"lowering {n.target} added runtime asserts")
        return out

    return unittest.mock.patch.object(GraphLowering, "run_node", checked_run_node)


def _captures_symtype(value, seen):
    """Whether value is, or a function that transitively captures, a SymType."""
    if torch._inductor.lowering._contains_symtype(value):
        return True
    if isinstance(value, (list, tuple)):
        captured = value
    elif isinstance(value, functools.partial):
        captured = (value.func, *value.args, *value.keywords.values())
    elif isinstance(value, types.FunctionType) and id(value) not in seen:
        seen.add(id(value))
        captured = [cell.cell_contents for cell in value.__closure__ or ()]
    else:
        return False
    return any(_captures_symtype(c, seen) for c in captured)


_SYM_SCALARS = {
    # shape - 3 can be 1; a plain size is always >= 2 and hides guards
    "offset": lambda x, t: x.shape[0] - 3,
    "symfloat": lambda x, t: x.shape[0] / 4,
    "unbacked": lambda x, t: t.item(),
}


def _fmod_inputs(device, dtype):
    def make_inputs(n):
        x = torch.arange(n * 3, device=device).view(n, 3) - 6
        return x.to(dtype), torch.tensor(5 if n == 7 else 1, device=device)

    return make_inputs


def _pow_inputs(device, dtype):
    def make_inputs(n):
        x = torch.arange(n * 3, device=device).view(n, 3) % 3 + 1
        return x.to(dtype), torch.tensor(3 if n == 7 else 1, device=device)

    return make_inputs


_ARITHMETIC_OPS = {
    "add": (torch.add, torch.ops.aten.add.Tensor),
    "sub": (torch.sub, torch.ops.aten.sub.Tensor),
    "mul": (torch.mul, torch.ops.aten.mul.Tensor),
    "div": (torch.div, torch.ops.aten.div.Tensor),
    "div_trunc": (
        functools.partial(torch.div, rounding_mode="trunc"),
        torch.ops.aten.div.Tensor_mode,
    ),
    "floor_divide": (torch.floor_divide, torch.ops.aten.div.Tensor_mode),
}


_COMPARISON_OPS = ("eq", "ne", "lt", "le", "gt", "ge")


class TestInductorDynamic(DynamicShapesTestCase):
    hw_classification = HardwareClassification.ACCELERATOR
    # Lets instantiate_device_type_tests record the device it built each
    # variant for; see _copy_collection_device.
    setUpClass = classmethod(
        preserves_device_selection(DynamicShapesTestCase.setUpClass.__func__)
    )

    compile_fn = staticmethod(functools.partial(torch.compile, dynamic=True))

    @preserves_device_selection
    def setUp(self):
        # Pre-PR boundary: the CPU variant only ran on machines with a
        # first-party GPU backend. Keep that for CPU without gating
        # out-of-tree accelerators, which this class now instantiates.
        if self.device_type == "cpu":
            if not HAS_GPU:
                self.skipTest("Triton not available")
        elif _triton_unavailable(self.device_type):
            self.skipTest("Triton not available")
        torch._dynamo.reset()
        super().setUp()
        # this should be in setUpClass, but device-generic tests
        # don't work with setUpClass well (non-deterministically the wrong setUpClass is resolved),
        # so put it in test setUp, it's cheap
        self._stack = contextlib.ExitStack()
        self._stack.enter_context(
            torch._inductor.config.patch(
                {
                    "debug": False,
                    "cpp.min_chunk_size": 1,
                    "triton.autotune_pointwise": False,  # too slow
                    "implicit_fallbacks": False,
                }
            )
        )

    def tearDown(self):
        self._stack.close()
        TestCase.tearDown(self)
        torch._dynamo.reset()

    @config.patch(
        {
            "max_autotune_gemm_backends": "ATEN",
            "triton.native_matmul": False,
        }
    )
    def test_constant_fold_uniform_value_dynamic(self, device):
        def full_add_zero(x, w):
            z = x @ w
            a = torch.full(z.shape, 1, dtype=z.dtype, device=z.device)
            b = a - 1
            return z + b

        def full_mul_one(x, w):
            z = x @ w
            a = torch.full(z.shape, -1, dtype=z.dtype, device=z.device)
            b = 2 + a
            return z * b

        def full_view_op(x, w):
            z = x @ w
            a = torch.ones([1], dtype=z.dtype, device=z.device)
            a = a[:, None]
            return z * a

        def full_mul_symint(x, w):
            z = x @ w
            a = torch.full(z.shape, -1, dtype=z.dtype, device=z.device)
            b = 2 + a
            return b * z.shape[0]

        fns = (full_add_zero, full_mul_one, full_view_op)

        x = torch.randn((2, 4), device=device)
        y = torch.randn((3, 4), device=device)
        w = torch.randn((4, 4), device=device)

        for dynamic in [False, True]:
            torch._dynamo.reset()
            for fn in fns:
                ref = fn(x, w)
                fn_c = torch.compile(fn, dynamic=dynamic)

                actual, source_codes = run_and_get_code(fn_c, x, w)

                if fn is not full_mul_symint:
                    # due to constant folding, the pointwise op on z is eliminated.
                    if device == "cpu":
                        FileCheck().check_not("cpp_fused").run(source_codes[0])
                    else:
                        FileCheck().check_not("triton.jit").run(source_codes[0])

                self.assertEqual(ref, actual)
                self.assertEqual(fn(x, w), fn_c(x, w))
                self.assertEqual(fn(y, w), fn_c(y, w))

    def test_constant_fold_uniform_value_self_referential_shape(self, device):
        """
        Test that constant_fold_uniform_value correctly handles the case where
        a tensor's shape depends on a sym_size computed from the tensor itself.

        This is a regression test for a bug where creating a replacement full()
        node with a shape that includes a sym_size_int derived from the original
        tensor would create a circular dependency in the graph, causing
        stable_topological_sort to fail with an assertion error.
        """
        torch._dynamo.config.capture_scalar_outputs = True
        torch._dynamo.config.capture_dynamic_output_shape_ops = True

        def fn(arg0, arg1):
            t0 = arg0
            t1 = t0.clone()
            t1.zero_()
            t2 = t1.reshape((109, 115, 96))
            t3 = arg1
            t4 = t3.contiguous()
            t5 = torch.nn.functional.relu(t4)
            t6 = t2.clone()
            t6.fill_(t5.item())
            return t6

        arg0 = torch.rand(
            [401120, 3], dtype=torch.float32, device=device, requires_grad=True
        )
        arg1 = torch.rand([], dtype=torch.float32, device=device, requires_grad=True)

        # Test eager mode
        out_eager = fn(arg0, arg1)
        out_eager.sum().backward()

        # Reset grads
        arg0 = torch.rand(
            [401120, 3], dtype=torch.float32, device=device, requires_grad=True
        )
        arg1 = torch.rand([], dtype=torch.float32, device=device, requires_grad=True)

        # Test compiled mode - this would fail before the fix with:
        # AssertionError in stable_topological_sort due to circular dependency
        compiled_fn = torch.compile(fn, fullgraph=True, dynamic=True)
        out_compiled = compiled_fn(arg0, arg1)
        out_compiled.sum().backward()

        # Verify outputs match
        arg0_test = torch.rand(
            [401120, 3], dtype=torch.float32, device=device, requires_grad=False
        )
        arg1_test = torch.rand(
            [], dtype=torch.float32, device=device, requires_grad=False
        )
        self.assertEqual(fn(arg0_test, arg1_test), compiled_fn(arg0_test, arg1_test))

    # Each flag is required for the divergent layout this test needs:
    # pad_dynamic_shapes (off by default) is what lets inductor pad a
    # symbolically-shaped buffer at all; comprehensive_padding is on by default
    # but env-controlled, so pin it; disable_padding_cpu would otherwise make
    # compile_fx force comprehensive_padding back off on CPU, leaving the CPU
    # variant unable to fail.
    @torch._inductor.config.patch(
        comprehensive_padding=True,
        pad_dynamic_shapes=True,
        disable_padding_cpu=False,
    )
    def test_saved_activation_symbolic_stride_backward(self, device):
        # A saved activation's stride must stay symbolic under dynamic shapes.
        # Without the fix it freezes at the first input's hint (128*112 =
        # 14336) and the n=96 pass dies in the backward's assert_size_stride
        # with `stride 24576==14336 at dim=0`.
        #
        # The setup is load-bearing. The saved activation must be a computed
        # intermediate so inductor owns its layout -- a graph input's layout is
        # fixed by the caller and can never diverge. The innermost dim must be
        # misaligned (98 pads to 128) so inductor's layout moves off the
        # contiguous stride the backward placeholder assumes, which is what
        # makes the restride fire. And the outer stride must depend on a
        # dynamic dim, so the freeze is observable at a second size.
        def fn(x, w):
            h = torch.tanh(x).permute(0, 2, 1)
            return (h @ w).sum()

        cfn = self.compile_fn(fn)
        metrics.reset()
        for n in (56, 96):
            x = torch.randn(2, 2 * n, 98, device=device, requires_grad=True)
            w = torch.randn(2, 2 * n, 128, device=device, requires_grad=True)
            x_ref = x.detach().clone().requires_grad_()
            w_ref = w.detach().clone().requires_grad_()

            cfn(x, w).backward()
            fn(x_ref, w_ref).backward()

            self.assertEqual(x.grad, x_ref.grad)
            self.assertEqual(w.grad, w_ref.grad)

        # The scenario only exercises the restride if padding moved inductor's
        # layout off the contiguous stride the backward placeholder assumes.
        # Assert it fired, so this cannot keep passing while silently no longer
        # covering the fix.
        self.assertGreater(metrics.num_comprehensive_padding, 0)

    def test_arange_dynamic(self, device):
        def fn(a):
            batch_size = a.numel()
            max_len = a.max()
            return ~(
                torch.arange(0, max_len, device=a.device)
                .type_as(a)
                .repeat(batch_size, 1)
                .lt(a.unsqueeze(1))
            )

        a = torch.randint(10, 30, (10,), device=device)
        a[0] = 29  # fix max_len
        opt = self.compile_fn(fn)
        res = opt(a)
        ref = fn(a)
        self.assertEqual(res, ref)

    def test_shape_as_constant_reciprocal_float_exp(self, device):
        def fn(x, a):
            return x, -1 / a**1.0

        x = torch.rand(10, 20, device=device)
        opt = self.compile_fn(fn)
        res = opt(x, x.size(0))
        ref = fn(x, x.size(0))
        self.assertEqual(res, ref)

    # not supported yet on cpu, https://github.com/pytorch/pytorch/issues/109897
    @torch._dynamo.config.patch(capture_dynamic_output_shape_ops=True)
    def test_bool_mask_nobreak(self, device):
        def f(x, b):
            return (x[b] * 2).sum()

        opt_f = torch.compile(f, fullgraph=True)
        x = torch.randn(5, device=device)
        b = torch.tensor([True, True, False, False, True], device=device)
        r = f(x, b)
        opt_r = opt_f(x, b)
        self.assertEqual(r, opt_r)

    def test_adaptive_max_pool3d_with_indices(self, device):
        x = 5
        y = torch.rand([9, 10, 9, 8, 6], dtype=torch.float32, device=device)

        def fn(x, y):
            return torch.nn.functional.adaptive_max_pool3d_with_indices(
                output_size=x, input=y, return_indices=True
            )

        opt_f = self.compile_fn(fn)
        r = fn(x, y)
        opt_r = opt_f(x, y)
        self.assertEqual(r, opt_r)

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    def test_unwrap_storage_didnt_work_repro(self, device):
        def f():
            full = torch.full((), 11)
            i0 = full.item()
            return torch.full((i0,), 0)

        opt_f = torch.compile(f, fullgraph=True)
        r = f()
        opt_r = opt_f()
        self.assertEqual(r, opt_r)

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    def test_sym_sum_unbacked(self, device):
        def f(a):
            xs = a.tolist()
            y = sum(xs)
            return torch.tensor(y)

        splits = torch.randint(10, (100,), device=device)

        opt_f = torch.compile(f, fullgraph=True)
        r = f(splits)
        opt_r = opt_f(splits)
        self.assertEqual(r, opt_r)

    @torch._dynamo.config.patch(capture_dynamic_output_shape_ops=True)
    def test_nonzero_size_factory_nobreak(self, device):
        def f(x, b):
            y = torch.nonzero(b)
            return x.new_zeros(y.size(0))

        opt_f = torch.compile(f, fullgraph=True)
        x = torch.randn(5, device=device)
        b = torch.tensor([True, True, False, False, True], device=device)
        r = f(x, b)
        opt_r = opt_f(x, b)
        self.assertEqual(r, opt_r)

    @torch._dynamo.config.patch(capture_dynamic_output_shape_ops=True)
    def test_nonzero_no_realloc(self, device):
        @torch.compile(fullgraph=True, dynamic=True)
        def f(x, y):
            z = x.nonzero()
            return torch.split(z, [y.size(0)])

        f(torch.tensor([1, 0, 1, 1, 0, 1, 0]), torch.randn(4))

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    def test_item_nobreak(self, device):
        @torch.compile(fullgraph=True)
        def f(x):
            y = x.item()
            return torch.empty(y)

        f(torch.tensor([3], device=device))

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    def test_item_bool_nobreak(self, device):
        @torch.compile(fullgraph=True)
        def f(x):
            return x.item()

        f(torch.tensor([True], device=device))

    @torch._dynamo.config.patch(
        capture_scalar_outputs=True, capture_dynamic_output_shape_ops=True
    )
    def test_noops_tensor_repropagate(self, device):
        @torch.compile(fullgraph=True)
        def f(x):
            b = torch.ops.prims.convert_element_type.default(x, torch.int64)
            r = b.nonzero()
            return r * 2

        f(torch.tensor([0, 4, 2, 0, 1], dtype=torch.int64, device=device))

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    def test_item_zeros_nobreak(self, device):
        @torch.compile(fullgraph=True)
        def f(x):
            y = x.item()
            torch.empty(y)
            # This will avoid a NopSchedulerNode
            return x.new_zeros(y)

        f(torch.tensor([3], device=device))

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    def test_item_return(self, device):
        @torch.compile(fullgraph=True)
        def f(x):
            y = x.item()
            z = x.item()
            return y + z

        f(torch.tensor([3], device=device))

    @torch._dynamo.config.patch(
        capture_scalar_outputs=True, capture_dynamic_output_shape_ops=True
    )
    def test_float_item_inf(self, device):
        @torch.compile(fullgraph=True)
        def f(x):
            return x.item() == math.inf

        f(torch.tensor([3.0], device=device))

    @torch._dynamo.config.patch(
        capture_scalar_outputs=True, capture_dynamic_output_shape_ops=True
    )
    def test_float_item_neginf(self, device):
        @torch.compile(fullgraph=True)
        def f(x):
            return x.item() == -math.inf

        f(torch.tensor([3.0], device=device))

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    @torch._inductor.config.patch(implicit_fallbacks=True)
    def test_item_to_inputs_kernel_nobreak(self, device):
        @torch.library.custom_op(
            "test_inductor_dynamic_shapes::nobreak_test", mutates_args=()
        )
        def nobreak_test(x: torch.Tensor, y: int) -> torch.Tensor:
            return x.clone()

        @nobreak_test.register_fake
        def _(x: torch.Tensor, y: int) -> torch.Tensor:
            return x.clone()

        @torch.compile(fullgraph=True)
        def f(x, r):
            y = x.item()
            return torch.ops.test_inductor_dynamic_shapes.nobreak_test(r, y)

        f(torch.tensor([3], device=device), torch.randn(10, device=device))

    @unittest.skipUnless(IS_FBCODE, "")
    @torch._dynamo.config.patch(
        capture_scalar_outputs=True, capture_dynamic_output_shape_ops=True
    )
    def test_float_item_return(self, device):
        @torch.compile(fullgraph=True)
        def f(x):
            return x.item()

        f(torch.tensor([3.0], device=device))

    @unittest.skipIf(TEST_CUDA_MEM_LEAK_CHECK, "failing memory leak check")
    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    def test_unbacked_index_select(self, device):
        # Tests if unbacked symbols captured by inner_fn are properly tracked
        def f(x):
            y = x.item()
            return torch.index_select(
                torch.ones(y, device=device), 0, torch.tensor([0, 2, 1], device=device)
            )

        cf = torch.compile(fullgraph=True)(f)
        arg = torch.tensor(5, device=device)
        self.assertEqual(f(arg), cf(arg))

    @torch._dynamo.config.patch(
        capture_scalar_outputs=True, capture_dynamic_output_shape_ops=True
    )
    def test_return_unbacked_view_split(self, device):
        def f(values, length_per_key):
            u0, u1 = length_per_key.tolist()
            v1, v2 = torch.functional.split(values, [u0, u1])
            return v1, v2

        cf = torch.compile(fullgraph=True)(f)
        args = (
            torch.randn(8, requires_grad=True, device=device),
            torch.tensor([3, 5], device=device),
        )
        self.assertEqual(f(*args), cf(*args))

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    def test_unbacked_matmul(self, device):
        def f(x):
            y = x.item()
            return torch.ones(1, y, device=device) @ torch.ones(y, 1, device=device)

        cf = torch.compile(fullgraph=True)(f)
        arg = torch.tensor(5, device=device)
        self.assertEqual(f(arg), cf(arg))

    @torch._dynamo.config.patch(
        capture_scalar_outputs=True, capture_dynamic_output_shape_ops=True
    )
    @torch._inductor.config.patch(implicit_fallbacks=True)
    def test_unbacked_save_for_backwards(self, device) -> None:
        @torch.library.custom_op("_test::_cat", mutates_args=())
        def _cat(t: torch.Tensor, ds: list[int]) -> torch.Tensor:
            return t * t.new_ones([sum(ds)])

        @torch.library.register_fake("_test::_cat")
        def _cat_fake(t: torch.Tensor, ds: list[int]) -> torch.Tensor:
            return t.new_empty([sum(ds)])

        def _cat_setup_context(ctx, inputs, output):
            pass

        def _cat_backward(ctx, grad):
            return grad.sum(), None

        torch.library.register_autograd(
            "_test::_cat",
            _cat_backward,
            setup_context=_cat_setup_context,
        )

        def fn(t, sizes):
            r = torch.ops._test._cat(t, sizes.tolist())
            return r * t

        t = torch.randn((), requires_grad=True, device=device)
        sizes = torch.tensor([4, 8], dtype=torch.int64, device="cpu")
        out = fn(t, sizes)
        out.sum().backward()
        expect = t.grad
        t.grad = None
        torch.compile(fn, backend="inductor", fullgraph=True, dynamic=True)(
            t, sizes
        ).sum().backward()
        self.assertEqual(t.grad, expect)

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    def test_unbacked_reduction(self, device):
        expect_fail = (
            device == "cpu" and not IS_ARM64 and not torch._inductor.config.cpp_wrapper
        )
        try:

            def f(x):
                y = x.item()
                return torch.ones(y, device=device).sum()

            cf = torch.compile(fullgraph=True)(f)
            arg = torch.tensor(5, device=device)
            self.assertEqual(f(arg), cf(arg))
        except Exception:
            if not expect_fail:
                raise
        else:
            if expect_fail:
                self.fail("expected to fail, but actually passed")

    @torch._dynamo.config.patch(
        capture_scalar_outputs=True, capture_dynamic_output_shape_ops=True
    )
    def test_cat_unbacked_duplicate_size(self, device):
        def f(x):
            device = x.device
            s, s2 = x.tolist()
            g = torch.zeros(s, device=device)
            g2 = torch.ones(s2, device=device)
            return torch.ops.aten.cat.default([g, g, g2])

        cf = torch.compile(fullgraph=True)(f)
        arg = torch.tensor([4, 6], device=device)
        self.assertEqual(f(arg), cf(arg))

    @torch._dynamo.config.patch(
        capture_scalar_outputs=True, capture_dynamic_output_shape_ops=True
    )
    def test_unbacked_cat_backwards(self, device):
        def f(x, w):
            device = w.device
            a, b = x.tolist()
            ta = torch.ones(a, device=device)
            tb = torch.ones(b, device=device)
            pa = ta * w  # make it require gradients
            pb = tb * w
            r = torch.cat([pa, pb])
            return r.sum()

        x = torch.tensor([4, 9])
        w = torch.randn(1, requires_grad=True)
        f(x, w).backward()
        orig_w = w.grad
        w.grad = None

        torch.compile(fullgraph=True)(f)(x, w).backward()
        self.assertEqual(orig_w, w.grad)

    @torch._dynamo.config.patch(
        capture_scalar_outputs=True, capture_dynamic_output_shape_ops=True
    )
    def test_unbacked_cat_backwards_save_data_dependent(self, device):
        def f(x, w):
            device = w.device
            a, b = x.tolist()
            ta = torch.ones(a, device=device)
            tb = torch.ones(b, device=device)
            pa = ta * w  # make it require gradients
            pb = tb * w
            r = torch.cat([pa, pb])
            return r

        x = torch.tensor([4, 9])
        w = torch.randn(1, requires_grad=True)
        f(x, w).sum().backward()
        orig_w = w.grad
        w.grad = None

        torch.compile(fullgraph=True)(f)(x, w).sum().backward()
        self.assertEqual(orig_w, w.grad)

    @onlyAccelerator
    @parametrize("mode", ["avoid_32bit_indexing_guards", "dual_index_dtype_kernels"])
    def test_split_scan_int64_index(self, device, mode):
        """A split scan (cumsum over a long row) compiled with int64 indexing: the
        int64 kernel from avoid_32bit_indexing_guards, or the int64 variant that
        dual_index_dtype_kernels builds next to the int32 one."""

        def fn(x):
            return torch.cumsum(x, -1)

        x = torch.rand(10 * 3 * 352 * 352, device=device)
        with config.patch({mode: True}):
            actual, (code, *_) = run_and_get_code(torch.compile(fn, dynamic=True), x)
        self.assertEqual(actual, fn(x), rtol=1e-4, atol=1e-5)
        self.assertIn("exclusive_scan_decoupled_lookback", code)
        self.assertIn("numel': 'i64'", code)

    @onlyAccelerator
    @skipPRIVATEUSE1
    @parametrize("avoid_guards", [False, True])
    def test_avoid_32bit_indexing_guards(self, device, avoid_guards):
        def fn(x):
            return x * 2 + 1

        x = torch.randn(8, 1152, device=device)
        with config.patch(avoid_32bit_indexing_guards=avoid_guards):
            actual, (code, *_) = run_and_get_code(torch.compile(fn, dynamic=True), x)
        self.assertEqual(actual, fn(x))
        guards = str(_debug_get_cache_entry_list(fn.__code__)[0].guard_manager)
        self.assertEqual("<= 2147483647" in guards, not avoid_guards)
        self.assertEqual("'xnumel': 'i64'" in code, avoid_guards)

    # The dual_index_dtype_kernels tests below mostly check the same things:
    # - results on both sides of the lowered int32 limit, in several orders: each
    #   version is correct, and switching between them works;
    # - that only the expected version launched (_assert_dual_launch);
    # - one compile and no 2147483647 guard: the goal of the flag, since the checks
    #   above would also pass with the flag off, by recompiling;
    # - for some, the kind of kernel (e.g. "triton_for_fused"): the graph took the
    #   path the test is about.
    # Each test's docstring says what else it checks.
    def _assert_dual_launch(self, compiled, fn, args, max_numel):
        """Run compiled(*args), check it matches fn(*args), and check that only the
        expected kernels ran: the int32 ones if max_numel (the largest buffer size, in
        elements) is at most _INT32_TEST_LIMIT, else the int64 ones. Returns the
        launches."""
        expected = fn(*args)
        with _record_launches() as launched:
            self.assertEqual(compiled(*args), expected)
        side = "i32" if max_numel <= _INT32_TEST_LIMIT else "i64"
        self.assertEqual({dtype for dtype, _ in launched}, {side})
        return launched

    @onlyAccelerator
    @parametrize("cooperative", [False, True])
    def test_dual_index_dtype_reductions(self, device, cooperative):
        """With dual_index_dtype_kernels, a dynamic-shape reduction compiles once into
        an int32 and an int64 kernel and launches the one that fits each input: no
        recompile, correct results, and no 2**31 guard. To reach both kernels with small
        inputs, the int32 limit is lowered from 2**31 to 64K elements (the generated
        check becomes `size <= 65536`). cooperative=True repeats this with cooperative
        reductions, whose int32 kernel's scratch workspace is allocated before the
        `if`, as with the flag off, and the int64 kernel's in its branch. Its shapes
        keep rows <= the example's 8: a cooperative kernel launches rows * RSPLIT co-resident
        blocks, with RSPLIT picked from the row hint."""

        def fn(x):
            return x.sum(-1), x.argmax(-1), torch.softmax(x, -1)

        def make(shape):
            if not cooperative:
                return torch.randn(shape, device=device)
            # A cooperative kernel reduces its long rows in a different order than
            # eager: integer values keep the float sums exact, and one maximum per row
            # keeps argmax from depending on which of several ties wins.
            x = torch.randint(-8, 8, shape, device=device).float()
            rows = torch.arange(shape[0], device=device)
            x[rows, torch.randint(0, shape[1], (shape[0],), device=device)] = 8.0
            return x

        counter = CompileCounterWithBackend("inductor")
        compiled = torch.compile(fn, backend=counter, dynamic=True)
        with (
            config.patch(
                {
                    "dual_index_dtype_kernels": True,
                    "triton.force_cooperative_reductions": cooperative,
                }
            ),
            _lowered_int32_limit(),
        ):
            x = make((8 if cooperative else 64, 512))
            actual, (code, *_) = run_and_get_code(compiled, x)
            self.assertEqual(actual, fn(x))
            # Both sides of the limit, in either order, without recompiling.
            shapes = (
                [(8, 16384), (3, 7), (4, 30000), (8, 512)]
                if cooperative
                else [(512, 512), (3, 7), (300, 1000), (64, 512)]
            )
            for shape in shapes:
                y = make(shape)
                self._assert_dual_launch(compiled, fn, (y,), y.numel())
        self.assertEqual(counter.frame_count, 1)

        if cooperative:
            self.assertIn("RSPLIT", code)
        (entry,) = _debug_get_cache_entry_list(fn.__code__)
        self.assertNotIn("2147483647", str(entry.guard_manager))

    @onlyAccelerator
    @serialTest()
    @largeTensorTest("5GB")  # measured peak: 4.1 GiB (add)
    @parametrize("op", ["sum", "add"])
    @parametrize("dual", [False, True])
    def test_dual_index_dtype_past_int32(self, device, op, dual):
        """A real input past 2**31 elements, after compiling on a small one, for a
        reduction and a pointwise kernel: without dual_index_dtype_kernels the int32
        kernel's size guard fails and the graph recompiles; with it the int64 kernel
        runs, tuned for sizes past 2**31, and nothing recompiles."""
        fn = {"sum": lambda x: x.sum(-1), "add": lambda x: x + 1}[op]

        counter = CompileCounterWithBackend("inductor")
        compiled = torch.compile(fn, backend=counter, dynamic=True)
        with config.patch(dual_index_dtype_kernels=dual):
            x = torch.randint(-3, 3, (64, 2**15), dtype=torch.int8, device=device)
            self.assertEqual(compiled(x), fn(x))
            # 2**31 + 2**15 elements: past the int32 range.
            big = torch.randint(
                -3, 3, (2**16 + 1, 2**15), dtype=torch.int8, device=device
            )
            with _record_launches() as launched, _record_launch_numels() as numels:
                actual = compiled(big)
            if dual:
                # Each launch runs the kernel for the numel it gets: int64 past int32,
                # int32 otherwise (e.g. the second stage of a split reduction, which
                # this sum is on GPUs below sm100).
                self.assertIn("i64", {dtype for dtype, _ in numels})
                for dtype, numel in numels:
                    self.assertEqual(dtype, "i64" if numel > 2**31 - 1 else "i32")
                # The int64 kernel is tuned for sizes past int32.
                for dtype, size_hints in launched:
                    if dtype == "i64":
                        self.assertGreaterEqual(math.prod(size_hints.values()), 2**31)
            # Compare in chunks: eager on all of big needs another full-size output,
            # and sum upcasts int8 to int64 (16 GiB).
            for out, chunk in zip(actual.split(2**10), big.split(2**10), strict=True):
                self.assertEqual(out, fn(chunk))
        # Without dual kernels, the int32 kernel's size guard fails and recompiles.
        self.assertEqual(counter.frame_count, 1 if dual else 2)

    @onlyAccelerator
    def test_dual_index_dtype_int64_hints(self, device):
        """The int64 kernel is tuned for the sizes at which it runs: its size_hints come
        from the example's sizes scaled by the smallest power of two that exceeds the
        int32 limit (64K here, see _lowered_int32_limit), so 64x512 becomes 128x1024.
        The int32 kernel keeps the example's hints."""

        def fn(x):
            return x.sum(-1)

        compiled = torch.compile(fn, dynamic=True)
        with config.patch(dual_index_dtype_kernels=True), _lowered_int32_limit():
            compiled(torch.randn(64, 512, device=device))
            with _record_launches() as launched:
                compiled(torch.randn(32, 512, device=device))
            self.assertEqual(launched, [("i32", {"x": 64, "r0_": 512})])
            with _record_launches() as launched:
                compiled(torch.randn(256, 512, device=device))
            self.assertEqual(launched, [("i64", {"x": 128, "r0_": 1024})])

    @onlyAccelerator
    @config.patch({"trace.provenance_tracking_level": 1, "force_disable_caches": True})
    def test_dual_index_dtype_provenance(self, device):
        """The provenance mapping (kernel -> post-grad nodes) and the wrapper's
        provenance comments have both the int32 and the int64 kernel of a dual pair."""
        from torch._inductor import debug

        def fn(x):
            return x.sum(-1)

        dumps = []
        dump = debug.dump_inductor_provenance_info

        def recording_dump():
            dumps.append(dump())
            return dumps[-1]

        with (
            debug.reset_provenance_globals(),
            config.patch(dual_index_dtype_kernels=True),
            unittest.mock.patch.object(
                debug, "dump_inductor_provenance_info", recording_dump
            ),
        ):
            _, (code, *_) = run_and_get_code(
                torch.compile(fn, dynamic=True), torch.randn(64, 512, device=device)
            )
        (mapping,) = (d["cppCodeToPost"] for d in dumps if d.get("cppCodeToPost"))
        # Keys are "<kernel name>:<debug handle>".
        kernels = {key.rsplit(":", 1)[0]: nodes for key, nodes in mapping.items()}
        self.assertEqual(len(kernels), 2)
        self.assertTrue(all(kernels.values()))
        for name in kernels:
            self.assertIn(f"[Provenance debug handles] {name}:", code)

    @onlyAccelerator
    @parametrize("persistent_version", ["int32", "int64"])
    # The test forces the two versions to make different choices, and a shared body
    # would give the int64 version the int32 version's choice, so it is turned off.
    @config.patch(dual_index_dtype_shared_body=False)
    def test_dual_index_dtype_same_buffers(self, device, persistent_version):
        """The int32 and int64 kernels can make different reduction choices, forced
        here: only one of them may be persistent. The looped one writes y to memory
        and reads it back after the amax; the persistent one keeps y in registers.
        Neither is rebuilt to write the same buffers as the other. The int32 kernel's
        memory is planned as with the flag off: if it writes y, y is allocated before
        the `if`; if only the int64 kernel writes y, y is only allocated in the int64
        branch, right before its launch, and freed right after it."""
        from torch._inductor.codegen.simd import SIMDScheduling
        from torch._inductor.codegen.triton import TritonKernel

        should_use_persistent_reduction = TritonKernel.should_use_persistent_reduction
        check_same_graph_effects = SIMDScheduling._check_same_graph_effects
        rebuilt = []

        def recording_check(kernels):
            # Only called after the int64 version was rebuilt to match the int32 one.
            rebuilt.append(kernels)
            return check_same_graph_effects(kernels)

        def only_persistent_version(self):
            has_int64_hints = (
                V.graph.sizevars.optimization_hint_overrides_key is not None
            )
            if has_int64_hints != (persistent_version == "int64"):
                return False
            return should_use_persistent_reduction(self)

        def fn(x):
            y = x
            # Enough ops that the looped version stores y, or a value partway
            # through its chain, rather than recomputing it all from the input.
            for _ in range(40):
                y = (y * 1.01 + 0.1).sin()
            return y - y.amax(-1, keepdim=True), y.sum(-1)

        compiled = torch.compile(fn)
        with (
            config.patch(dual_index_dtype_kernels=True),
            _lowered_int32_limit(),
            unittest.mock.patch.object(
                TritonKernel, "should_use_persistent_reduction", only_persistent_version
            ),
            unittest.mock.patch.object(
                SIMDScheduling,
                "_check_same_graph_effects",
                staticmethod(recording_check),
            ),
        ):
            x = torch.randn(64, 512, device=device)
            torch._dynamo.mark_dynamic(x, 0)
            _, (code, *_) = run_and_get_code(compiled, x)
            # Large and small inputs in both orders.
            for rows in [256, 3, 256, 3]:
                y = torch.randn(rows, 512, device=device)
                self._assert_dual_launch(compiled, fn, (y,), y.numel())

        self.assertFalse(rebuilt)
        call = code[code.index("def call(") :]
        before_if = call[: call.index(" <= ")]
        y_before_if = "buf0 = empty_strided_cuda((s77, 512)" in before_if
        self.assertEqual(y_before_if, persistent_version == "int64", before_if)
        if persistent_version == "int32":
            self.assertExpectedInline(
                _dispatch_block(code),
                """\
buf3 = empty_strided_cuda((s77, ), (1, ), torch.float32)
buf2 = empty_strided_cuda((s77, 512), (512, 1), torch.float32)
if 512*s77 <= 65536:
    raw_stream0 = get_raw_stream(0)
    triton_per_fused_add_amax_mul_sin_sub_sum_i32_0.run(arg0_1, buf3, buf2, s77, 512, stream=raw_stream0)
else:
    buf0 = empty_strided_cuda((s77, 512), (512, 1), torch.float32)
    raw_stream0 = get_raw_stream(0)
    triton_red_fused_add_amax_mul_sin_sub_sum_i64_1.run(arg0_1, buf0, buf3, buf2, s77, 512, stream=raw_stream0)
    del buf0
""",
            )
        else:
            self.assertExpectedInline(
                _dispatch_block(code),
                """\
buf0 = empty_strided_cuda((s77, 512), (512, 1), torch.float32)
buf3 = empty_strided_cuda((s77, ), (1, ), torch.float32)
buf2 = empty_strided_cuda((s77, 512), (512, 1), torch.float32)
if 512*s77 <= 65536:
    raw_stream0 = get_raw_stream(0)
    triton_red_fused_add_amax_mul_sin_sub_sum_i32_0.run(arg0_1, buf0, buf3, buf2, s77, 512, stream=raw_stream0)
else:
    raw_stream0 = get_raw_stream(0)
    triton_per_fused_add_amax_mul_sin_sub_sum_i64_1.run(arg0_1, buf3, buf2, s77, 512, stream=raw_stream0)
""",
            )

    @onlyAccelerator
    def test_dual_index_dtype_rebuild_fallback(self, device):
        """When the versions do not make the same in-place updates (forced here),
        the int64 version is rebuilt from the example's hints, like the int32
        version, so that both make the same choices: here both are persistent and
        keep y in registers. The int32 version is not rebuilt."""
        from torch._inductor.codegen.simd import SIMDScheduling
        from torch._inductor.codegen.triton import TritonKernel

        should_use_persistent_reduction = TritonKernel.should_use_persistent_reduction
        check_same_graph_effects = SIMDScheduling._check_same_graph_effects
        rebuilt = []

        def recording_check(kernels):
            # Only called after the int64 version was rebuilt to match the int32 one.
            rebuilt.append(kernels)
            return check_same_graph_effects(kernels)

        def with_example_hints_only(self):
            if V.graph.sizevars.optimization_hint_overrides_key is not None:
                return False
            return should_use_persistent_reduction(self)

        def fn(x):
            y = x
            # Enough ops that the looped version stores y, or a value partway
            # through its chain, rather than recomputing it all from the input.
            for _ in range(40):
                y = (y * 1.01 + 0.1).sin()
            return y - y.amax(-1, keepdim=True), y.sum(-1)

        compiled = torch.compile(fn)
        with (
            config.patch(dual_index_dtype_kernels=True),
            _lowered_int32_limit(),
            unittest.mock.patch.object(
                TritonKernel, "should_use_persistent_reduction", with_example_hints_only
            ),
            unittest.mock.patch.object(
                SIMDScheduling, "_same_inplace_updates", staticmethod(lambda _: False)
            ),
            unittest.mock.patch.object(
                SIMDScheduling,
                "_check_same_graph_effects",
                staticmethod(recording_check),
            ),
        ):
            x = torch.randn(64, 512, device=device)
            torch._dynamo.mark_dynamic(x, 0)
            _, (code, *_) = run_and_get_code(compiled, x)
            for rows in [256, 3, 256, 3]:
                y = torch.randn(rows, 512, device=device)
                self._assert_dual_launch(compiled, fn, (y,), y.numel())

        self.assertTrue(rebuilt)
        self.assertExpectedInline(
            _dispatch_block(code),
            """\
buf3 = empty_strided_cuda((s77, ), (1, ), torch.float32)
buf2 = empty_strided_cuda((s77, 512), (512, 1), torch.float32)
if 512*s77 <= 65536:
    raw_stream0 = get_raw_stream(0)
    triton_per_fused_add_amax_mul_sin_sub_sum_i32_0.run(arg0_1, buf3, buf2, s77, 512, stream=raw_stream0)
else:
    raw_stream0 = get_raw_stream(0)
    triton_per_fused_add_amax_mul_sin_sub_sum_i64_1.run(arg0_1, buf3, buf2, s77, 512, stream=raw_stream0)
""",
        )

    @onlyAccelerator
    @parametrize("persistent_version", ["int32", "int64"])
    # The test forces the two versions to make different choices, and a shared body
    # would give the int64 version the int32 version's choice, so it is turned off.
    @config.patch(dual_index_dtype_shared_body=False)
    def test_dual_index_dtype_inplace_kept_in_registers(
        self, device, persistent_version
    ):
        """test_dual_index_dtype_same_buffers for an intermediate that is written in
        place into the storage of a dead input (the mm output): only one version is
        persistent and keeps it in registers. Neither version is rebuilt to write the
        same buffers, the wrapper is the same as with the flag off, and the int32
        kernel is the kernel the flag-off build generates."""
        from torch._inductor.codegen.simd import SIMDScheduling
        from torch._inductor.codegen.triton import TritonKernel

        should_use_persistent_reduction = TritonKernel.should_use_persistent_reduction
        check_same_graph_effects = SIMDScheduling._check_same_graph_effects
        rebuilt = []

        def recording_check(kernels):
            # Only called after the int64 version was rebuilt to match the int32 one.
            rebuilt.append(kernels)
            return check_same_graph_effects(kernels)

        def only_persistent_version(self):
            has_int64_hints = (
                V.graph.sizevars.optimization_hint_overrides_key is not None
            )
            if has_int64_hints != (persistent_version == "int64"):
                return False
            return should_use_persistent_reduction(self)

        def fn(x, w):
            y = torch.mm(x, w)  # dead after the reduction kernel, which reuses it
            # Enough ops that the looped version stores y, or a value partway
            # through its chain, rather than recomputing it all from the input.
            for _ in range(40):
                y = (y * 1.01 + 0.1).sin()
            return y - y.amax(-1, keepdim=True), y.sum(-1)

        def kernel_source(code, name):
            start = code.index(f"def {name}(")
            end = re.compile(r"\n(?=\S)").search(code, start).start()
            return code[start:end].replace(name, "kernel")

        w = torch.randn(32, 512, device=device)
        x = torch.randn(64, 32, device=device)
        torch._dynamo.mark_dynamic(x, 0)
        codes = {}
        for flag in (True, False):
            compiled = torch.compile(lambda x, w: fn(x, w))
            with (
                config.patch(dual_index_dtype_kernels=flag),
                _lowered_int32_limit(),
                unittest.mock.patch.object(
                    TritonKernel,
                    "should_use_persistent_reduction",
                    only_persistent_version,
                ),
                unittest.mock.patch.object(
                    SIMDScheduling,
                    "_check_same_graph_effects",
                    staticmethod(recording_check),
                ),
            ):
                _, (codes[flag], *_) = run_and_get_code(compiled, x, w)
                if flag:
                    # Large and small inputs in both orders.
                    for rows in [256, 3, 256, 3]:
                        args = (torch.randn(rows, 32, device=device), w)
                        self._assert_dual_launch(compiled, fn, args, rows * 512)

        self.assertFalse(rebuilt)
        block = _dispatch_block(codes[True])
        int32_kernel = re.search(r"(triton_\w+)\.run\(", block).group(1)
        (flag_off_kernel,) = re.findall(r"(triton_\w+)\.run\(", codes[False])
        self.assertEqual(
            kernel_source(codes[True], int32_kernel),
            kernel_source(codes[False], flag_off_kernel),
        )
        if persistent_version == "int32":
            self.assertExpectedInline(
                block,
                """\
buf1 = buf0; del buf0  # reuse
buf4 = empty_strided_cuda((s77, ), (1, ), torch.float32)
buf3 = empty_strided_cuda((s77, 512), (512, 1), torch.float32)
if 512*s77 <= 65536:
    raw_stream0 = get_raw_stream(0)
    triton_per_fused_add_amax_mul_sin_sub_sum_i32_0.run(buf1, buf4, buf3, s77, 512, stream=raw_stream0)
else:
    raw_stream0 = get_raw_stream(0)
    triton_red_fused_add_amax_mul_sin_sub_sum_i64_1.run(buf1, buf4, buf3, s77, 512, stream=raw_stream0)
""",
            )
        else:
            self.assertExpectedInline(
                block,
                """\
buf1 = buf0; del buf0  # reuse
buf4 = empty_strided_cuda((s77, ), (1, ), torch.float32)
buf3 = empty_strided_cuda((s77, 512), (512, 1), torch.float32)
if 512*s77 <= 65536:
    raw_stream0 = get_raw_stream(0)
    triton_red_fused_add_amax_mul_sin_sub_sum_i32_0.run(buf1, buf4, buf3, s77, 512, stream=raw_stream0)
else:
    raw_stream0 = get_raw_stream(0)
    triton_per_fused_add_amax_mul_sin_sub_sum_i64_1.run(buf1, buf4, buf3, s77, 512, stream=raw_stream0)
""",
            )

    @onlyAccelerator
    @parametrize("cooperative_version", ["int32", "int64"])
    # The test forces the two versions to make different choices, and a shared body
    # would give the int64 version the int32 version's choice, so it is turned off.
    @config.patch(dual_index_dtype_shared_body=False)
    def test_dual_index_dtype_workspace_in_branch(self, device, cooperative_version):
        """When only one version of a reduction is a cooperative reduction, the
        wrapper allocates its scratch workspace and semaphores as follows. The int32
        version's memory is planned as with the flag off: they are allocated before
        the `if`. The int64 version's are only allocated (and the semaphores zeroed) in
        its branch, right before its launch, and freed right after."""
        from torch._inductor.codegen.triton import TritonKernel

        should_use_cooperative_reduction = TritonKernel.should_use_cooperative_reduction

        def only_cooperative_version(self):
            has_int64_hints = (
                V.graph.sizevars.optimization_hint_overrides_key is not None
            )
            if has_int64_hints != (cooperative_version == "int64"):
                return False
            return should_use_cooperative_reduction(self)

        def fn(x):
            return x.sum(-1)

        def make(shape):
            # Integer values keep the cooperative kernel's sums exact.
            return torch.randint(-8, 8, shape, device=device).float()

        compiled = torch.compile(fn, dynamic=True)
        with (
            config.patch(
                {
                    "dual_index_dtype_kernels": True,
                    "triton.force_cooperative_reductions": True,
                }
            ),
            _lowered_int32_limit(),
            unittest.mock.patch.object(
                TritonKernel,
                "should_use_cooperative_reduction",
                only_cooperative_version,
            ),
        ):
            _, (code, *_) = run_and_get_code(compiled, make((8, 512)))
            # Past the lowered int32 limit and below it, in both orders. Rows stay <=
            # the example's 8: a cooperative kernel launches rows * RSPLIT co-resident
            # blocks.
            for shape in [(8, 16384), (3, 7), (4, 30000), (8, 512)]:
                x = make(shape)
                self._assert_dual_launch(compiled, fn, (x,), x.numel())

        call = code[code.index("def call(") :]
        before_if = call[: call.index(" <= ")]
        # The int32 version's workspace and the semaphores it shares with other
        # cooperative kernels are allocated before the `if` only if it uses them.
        for name in ("workspace", "semaphores"):
            self.assertEqual(
                name in before_if, cooperative_version == "int32", before_if
            )
        if cooperative_version == "int32":
            self.assertExpectedInline(
                _dispatch_block(code),
                """\
buf0 = empty_strided_cuda((s77, ), (1, ), torch.float32)
semaphores_cuda_0 = empty_strided_cuda((s77, ), (1, ), torch.uint32)
semaphores_cuda_0.zero_()
workspace_0 = empty_strided_cuda((256*s77, ), (1, ), torch.uint8)
if s27*s77 <= 65536:
    raw_stream0 = get_raw_stream(0)
    triton_unk_fused_sum_i32_0.run(arg0_1, buf0, s27, semaphores_cuda_0, workspace_0, s77, s27, stream=raw_stream0)
else:
    raw_stream0 = get_raw_stream(0)
    triton_red_fused_sum_i64_1.run(arg0_1, buf0, s27, s77, s27, stream=raw_stream0)
""",
            )
        else:
            self.assertExpectedInline(
                _dispatch_block(code),
                """\
buf0 = empty_strided_cuda((s77, ), (1, ), torch.float32)
if s27*s77 <= 65536:
    raw_stream0 = get_raw_stream(0)
    triton_red_fused_sum_i32_0.run(arg0_1, buf0, s27, s77, s27, stream=raw_stream0)
else:
    semaphores_cuda_0 = empty_strided_cuda((s77, ), (1, ), torch.uint32)
    semaphores_cuda_0.zero_()
    workspace_0 = empty_strided_cuda((256*s77, ), (1, ), torch.uint8)
    raw_stream0 = get_raw_stream(0)
    triton_unk_fused_sum_i64_1.run(arg0_1, buf0, s27, semaphores_cuda_0, workspace_0, s77, s27, stream=raw_stream0)
    del semaphores_cuda_0, workspace_0
""",
            )

    @onlyAccelerator
    @parametrize("op", ["pointwise", "reduction", "argmax", "index_sum"])
    def test_dual_index_dtype_shared_body(self, device, op):
        """With dual_index_dtype_shared_body, a kernel's body is generated from the
        nodes once, both versions are copies of it, and the int32 source is the same
        as the kernel generated without dual_index_dtype_kernels. An argmax keeps
        indices in the index dtype, so both of its versions are generated from the
        nodes. Every version is checked on both sides of the lowered int32 limit."""
        from torch._inductor.codegen.simd import SIMDScheduling

        fn = {
            "pointwise": lambda x: (x * 1.5 + x.t()).sin(),
            "reduction": lambda x: torch.softmax(x, -1) * x.sum(0),
            "argmax": lambda x: x.argmax(-1) + x.sum(-1).to(torch.int64),
            "index_sum": lambda x: x
            + torch.arange(x.numel(), device=x.device).view_as(x).sum(-1, keepdim=True),
        }[op]
        bodies = []
        generate_body = SIMDScheduling.codegen_node_schedule_with_kernel

        def counting(self, node_schedule, kernel):
            bodies.append(kernel)
            return generate_body(self, node_schedule, kernel)

        def kernels(code):
            # The kernel definitions in the output code, without their names (which
            # carry _i32_ / _i64_ and a counter) and source file paths.
            defs = re.findall(
                r"@triton_heuristics\..*?\n(?=\n\n|# kernel path)",
                code,
                flags=re.DOTALL,
            )
            defs = [re.sub(r"filename=[^\n]*\n", "", d) for d in defs]
            return [re.sub(r"triton_\w+", "KERNEL", d) for d in defs], defs

        x = torch.randn(256, 256, device=device)
        torch._dynamo.reset()
        with config.patch(dual_index_dtype_kernels=False):
            _, (flag_off, *_) = run_and_get_code(torch.compile(fn, dynamic=True), x)
        torch._dynamo.reset()
        compiled = torch.compile(fn, dynamic=True)
        with (
            config.patch(dual_index_dtype_kernels=True),
            _lowered_int32_limit(),
            unittest.mock.patch.object(
                SIMDScheduling, "codegen_node_schedule_with_kernel", counting
            ),
        ):
            actual, (code, *_) = run_and_get_code(compiled, x)
            self.assertEqual(actual, fn(x))
            for size in [512, 16, 300, 256]:
                y = torch.randn(size, size, device=device)
                with _record_launches() as launched:
                    self.assertEqual(compiled(y), fn(y))
                if y.numel() > _INT32_TEST_LIMIT:
                    self.assertIn("i64", {dtype for dtype, _ in launched})
        # bodies: one entry for each kernel body generated from the nodes, the step
        # that sharing saves. defs: every kernel in the output code, the int32 and
        # int64 versions together. others: the kernels in defs that are not int64
        # versions, that is each dual kernel's int32 version and every kernel that
        # has only one version.
        normalized, defs = kernels(code)
        int64 = [n for n, d in zip(normalized, defs) if "_i64_" in d]
        others = [n for n, d in zip(normalized, defs) if "_i64_" not in d]
        self.assertTrue(int64)
        if op != "argmax":
            # One body for each kernel in others and none for the int64 versions, so
            # every int64 version reused the body; and the kernels in others are the
            # kernels generated without dual_index_dtype_kernels. index_sum shares too:
            # arange writes int64 explicitly rather than the index dtype.
            self.assertEqual(len(bodies), len(others))
            self.assertEqual(sorted(others), sorted(kernels(flag_off)[0]))
        else:
            # argmax reads the index dtype, so every kernel, each int64 version
            # included, generates its own body.
            self.assertEqual(len(bodies), len(defs))

    @onlyAccelerator
    @parametrize(
        "op",
        [
            "pointwise",
            "transposed",
            "cat",
            "index_select",
            "embedding",
            "dropout",
            "layer_norm",
            "index_and_int32_value",
        ],
    )
    def test_dual_index_dtype_shared_body_ops(self, device, op):
        """Common ops whose dual kernels reuse the body: every body is reused, the
        int32 sources are the kernels generated without dual_index_dtype_kernels, and
        both versions are right on their side of the lowered int32 limit. In
        index_and_int32_value, the row index is used both as an index and as an
        explicit int32 value: the kernel generated without dual_index_dtype_kernels
        writes them as one variable, and the shared body as two, so there its int32
        version has one redundant cast."""
        fn = {
            "pointwise": lambda x: (x * 1.5 + 1).sin(),
            "transposed": lambda x: x.t().contiguous() + 1,
            "cat": lambda x: torch.cat([x, x * 2], 0) + 1,
            "index_select": lambda x: x.index_select(
                0, torch.arange(x.shape[0] - 1, -1, -1, device=x.device)
            ),
            "embedding": lambda x: torch.nn.functional.embedding(
                torch.arange(x.shape[0], device=x.device) % 7, x
            ),
            "dropout": lambda x: torch.nn.functional.dropout(x, 0.1, training=True),
            "layer_norm": lambda x: torch.nn.functional.layer_norm(x, (x.shape[-1],)),
            "index_and_int32_value": lambda x: torch.cat([x, x * 2], 0).to(torch.int32)
            + torch.arange(2 * x.shape[0], device=x.device, dtype=torch.int32)[:, None],
        }[op]

        def int32_kernels(code):
            defs = re.findall(r"@triton_heuristics\..*?(?=\n\n)", code, flags=re.DOTALL)
            defs = [
                re.sub(r"filename=[^\n]*\n", "", d) for d in defs if "_i64_" not in d
            ]
            return sorted(re.sub(r"triton_\w+", "KERNEL", d) for d in defs)

        x = torch.randn(64, 64, device=device)
        torch._dynamo.reset()
        with config.patch(dual_index_dtype_kernels=False):
            _, (flag_off, *_) = run_and_get_code(torch.compile(fn, dynamic=True), x)
        torch._dynamo.reset()
        counters.clear()
        compiled = torch.compile(fn, dynamic=True)
        from torch._inductor.codegen.simd import SIMDKernel

        make_version = SIMDKernel.make_version_from_shared_body
        with (
            config.patch(dual_index_dtype_kernels=True),
            _lowered_int32_limit(),
            unittest.mock.patch.object(
                SIMDKernel,
                "make_version_from_shared_body",
                autospec=True,
                side_effect=make_version,
            ) as shared,
        ):
            _, (code, *_) = run_and_get_code(compiled, x)
            self.assertIn("_i64_", code)
            # A body was shared, and none was rejected.
            self.assertTrue(shared.called)
            self.assertEqual(counters["inductor"]["dual_index_dtype_separate_body"], 0)
            if op != "index_and_int32_value":
                self.assertEqual(int32_kernels(code), int32_kernels(flag_off))
            if op != "dropout":
                # dropout's random values differ from eager's; only its compile is
                # checked here.
                for rows in [512, 3]:
                    y = torch.randn(rows, 512, device=device)
                    doubled = op in ("cat", "index_and_int32_value")
                    largest = 2 * y.numel() if doubled else y.numel()
                    self._assert_dual_launch(compiled, fn, (y,), largest)

    @onlyAccelerator
    @parametrize(
        "op",
        [
            "pointwise",
            "transposed",
            "softmax",
            "index_select",
            "embedding",
            "layer_norm",
        ],
    )
    def test_dual_index_dtype_shared_body_matches_separate(self, device, op):
        """The int64 version made from the reused body is the kernel that generating
        the int64 version from the nodes gives, when both are generated
        with the same hints (so that they make the same choices): the same code, up to
        the names of temporaries."""
        import torch._inductor.codegen.simd as simd

        fn = {
            "pointwise": lambda x: (x * 1.5 + 1).sin(),
            "transposed": lambda x: x.t().contiguous() + 1,
            "softmax": lambda x: torch.softmax(x, -1),
            "index_select": lambda x: x.index_select(
                0, torch.arange(x.shape[0] - 1, -1, -1, device=x.device)
            ),
            "embedding": lambda x: torch.nn.functional.embedding(
                torch.arange(x.shape[0], device=x.device) % 7, x
            ),
            "layer_norm": lambda x: torch.nn.functional.layer_norm(x, (x.shape[-1],)),
        }[op]

        def int64_sources(shared):
            torch._dynamo.reset()
            with (
                config.patch(
                    dual_index_dtype_kernels=True, dual_index_dtype_shared_body=shared
                ),
                _lowered_int32_limit(),
                # Generate the int64 version with the example's hints, like the int32
                # version, so that a separately generated one makes the same choices.
                unittest.mock.patch.object(
                    simd, "_int64_kernel_hint_overrides", lambda conditions: None
                ),
            ):
                x = torch.randn(64, 64, device=device)
                _, (code, *_) = run_and_get_code(torch.compile(fn, dynamic=True), x)
            sources = re.findall(
                r"def triton_\w+_i64_\d+\(.*?(?=\n\n)", code, flags=re.DOTALL
            )
            names: dict[str, str] = {}
            return [
                re.sub(
                    r"\btmp\d+\b", lambda m: names.setdefault(m[0], f"t{len(names)}"), s
                )
                for s in sources
            ]

        shared = int64_sources(True)
        self.assertTrue(shared)
        self.assertEqual(shared, int64_sources(False))

    @onlyAccelerator
    @parametrize(
        "check", ["op_outside_allowlist", "index_dtype_read", "uncopied_state"]
    )
    def test_dual_index_dtype_unsafe_body_not_reused(self, device, check):
        """A body that depends on the index dtype beyond the placeholders is not
        shared: an op outside _INDEX_DTYPE_AGNOSTIC_OPS on a value computed from the
        index arithmetic (here a cat's >=, with >= taken off the list), or a read of
        the index dtype outside the placeholders (here an argmax's index dtype, with
        argmax let through to body generation), or a kernel attribute that
        SIMDKernel.make_version_from_shared_body does not know how to copy (here an
        object set on the kernel after its body is generated). The int64 version is then
        generated from the nodes, and both versions are right on their side of the
        lowered int32 limit."""
        import torch._inductor.codegen.common as common
        from torch._inductor.codegen.simd import SIMDScheduling
        from torch.utils._ordered_set import OrderedSet

        if check == "op_outside_allowlist":

            def fn(x):
                return torch.cat([x, x * 2], 0) + 1

            largest = 2  # the output, in input sizes
            patch = unittest.mock.patch.object(
                common,
                "_INDEX_DTYPE_AGNOSTIC_OPS",
                common._INDEX_DTYPE_AGNOSTIC_OPS - OrderedSet(["ge"]),
            )
        elif check == "index_dtype_read":

            def fn(x):
                return x.argmax(-1)

            largest = 1
            patch = unittest.mock.patch.object(
                SIMDScheduling,
                "_can_share_index_dtype_body",
                staticmethod(lambda kernel_features: True),
            )
        else:

            def fn(x):
                return (x.sin() + 1).sum(-1)

            largest = 1
            generate_body = SIMDScheduling.codegen_node_schedule_with_kernel

            def add_state(self, node_schedule, kernel):
                generate_body(self, node_schedule, kernel)
                kernel.state_added_by_test = object()

            patch = unittest.mock.patch.object(
                SIMDScheduling, "codegen_node_schedule_with_kernel", add_state
            )

        def int32_kernels(code):
            defs = re.findall(r"@triton_heuristics\..*?(?=\n\n)", code, flags=re.DOTALL)
            defs = [
                re.sub(r"filename=[^\n]*\n", "", d) for d in defs if "_i64_" not in d
            ]
            return sorted(re.sub(r"triton_\w+", "KERNEL", d) for d in defs)

        x = torch.randn(64, 64, device=device)
        torch._dynamo.reset()
        with config.patch(dual_index_dtype_kernels=False), patch:
            _, (flag_off, *_) = run_and_get_code(torch.compile(fn, dynamic=True), x)
        torch._dynamo.reset()
        counters.clear()
        compiled = torch.compile(fn, dynamic=True)
        with config.patch(dual_index_dtype_kernels=True), _lowered_int32_limit(), patch:
            actual, (code, *_) = run_and_get_code(compiled, x)
            self.assertEqual(actual, fn(x))
            self.assertGreater(
                counters["inductor"]["dual_index_dtype_separate_body"], 0
            )
            for rows in [512, 3]:
                y = torch.randn(rows, 512, device=device)
                self._assert_dual_launch(compiled, fn, (y,), largest * y.numel())

    @onlyAccelerator
    def test_dual_index_dtype_int64_compiled_on_first_launch(self, device):
        """The int64 version of a dual kernel is not compiled with the graph's other
        kernels but by its first launch, so a graph whose sizes stay within int32
        never compiles it, also when the graph is loaded from the FX graph cache. Once
        it is compiled, another precompile, such as from a thread that waited on the
        kernel's lock, returns without compiling or timing anything."""
        from torch._inductor.codecache import PyCodeCache
        from torch._inductor.runtime import triton_heuristics
        from torch._inductor.runtime.triton_heuristics import CachingAutotuner
        from torch._inductor.utils import clear_caches, fresh_cache

        compiled_kernels = []
        precompile = CachingAutotuner.precompile

        def record_compile(self, warm_cache_only=False, *args, **kwargs):
            if not warm_cache_only:
                compiled_kernels.append(self.inductor_meta.get("kernel_name", ""))
            return precompile(self, warm_cache_only, *args, **kwargs)

        def fn(x):
            return (x.sin() + 1).sum(-1)

        with (
            fresh_cache(),
            config.patch(dual_index_dtype_kernels=True),
            _lowered_int32_limit(),
            unittest.mock.patch.object(CachingAutotuner, "precompile", record_compile),
        ):
            for cache_hit in (False, True):
                torch._dynamo.reset()
                clear_caches()
                counters.clear()
                compiled_kernels.clear()
                compiled = torch.compile(fn, dynamic=True)
                x = torch.randn(64, 512, device=device)
                actual, (code, *_) = run_and_get_code(compiled, x)
                self.assertEqual(actual, fn(x))
                self.assertEqual(
                    counters["inductor"]["fxgraph_cache_hit"], int(cache_hit)
                )
                self.assertIn("'compile_on_first_launch': True", code)
                self.assertTrue(any("_i32_" in name for name in compiled_kernels))
                self.assertFalse(any("_i64_" in name for name in compiled_kernels))
                # Past the lowered int32 limit: the int64 version is compiled and runs.
                y = torch.randn(256, 512, device=device)
                self._assert_dual_launch(compiled, fn, (y,), y.numel())
                self.assertTrue(any("_i64_" in name for name in compiled_kernels))
            (int64,) = {
                kernel
                for module in PyCodeCache.modules
                for kernel in vars(module).values()
                if isinstance(kernel, CachingAutotuner)
                and "_i64_" in kernel.inductor_meta.get("kernel_name", "")
            }
            launchers = int64.launchers
            timed = []
            dynamo_timed = triton_heuristics.dynamo_timed

            def record(name, *args, **kwargs):
                timed.append(name)
                return dynamo_timed(name, *args, **kwargs)

            with (
                unittest.mock.patch.object(triton_heuristics, "dynamo_timed", record),
                unittest.mock.patch.object(
                    CachingAutotuner, "_dynamic_scale_rblock"
                ) as scale_rblock,
            ):
                int64.precompile()
            self.assertIs(int64.launchers, launchers)
            self.assertEqual(timed, [])
            # It would compile more configs.
            scale_rblock.assert_not_called()

    @onlyAccelerator
    def test_dual_index_dtype_int64_reads_autotune_cache_on_first_launch(self, device):
        """The int64 version reads the autotune cache when its first launch compiles
        it, not when the module that defines it loads, and it reads the entry that its
        tuning saved: compiling the same graph again with empty in-memory caches gets a
        hit. A split scan, whose configs lose XBLOCK when the kernel is built, checks
        that the read uses the cache key the save used."""
        import torch._inductor.runtime.triton_heuristics as triton_heuristics
        from torch._inductor.runtime.triton_heuristics import CachingAutotuner
        from torch._inductor.utils import clear_caches, fresh_cache

        reads = []
        check_autotune_cache = triton_heuristics.check_autotune_cache

        def record_read(configs, filename, inductor_meta, *args, **kwargs):
            if "_i64_" in inductor_meta.get("kernel_name", ""):
                reads.append(kwargs.get("skip_read", False))
            return check_autotune_cache(
                configs, filename, inductor_meta, *args, **kwargs
            )

        launched = []
        run = CachingAutotuner.run

        def record_launch(kernel, *args, **kwargs):
            launched.append(kernel)
            return run(kernel, *args, **kwargs)

        def fn(x):
            return torch.cumsum(x, -1)

        states = []
        with (
            fresh_cache(),
            # Gives the split scan several configs on every GPU, and so an autotune
            # cache: without it only B200 and B300 get more than one.
            config.patch(dual_index_dtype_kernels=True, max_autotune_reduction=True),
            _lowered_int32_limit(),
            unittest.mock.patch.object(
                triton_heuristics, "check_autotune_cache", record_read
            ),
        ):
            for _ in range(2):
                torch._dynamo.reset()
                clear_caches()
                reads.clear()
                compiled = torch.compile(fn, dynamic=True)
                x = torch.rand(60000, device=device)
                actual, (code, *_) = run_and_get_code(compiled, x)
                self.assertEqual(actual, fn(x), atol=1e-2, rtol=1e-3)
                # The split scan, whose configs lose XBLOCK.
                self.assertIn("exclusive_scan_decoupled_lookback", code)
                self.assertTrue(reads)
                self.assertTrue(all(reads))
                launched.clear()
                y = torch.rand(3 * 352 * 352 * 10, device=device)
                with unittest.mock.patch.object(CachingAutotuner, "run", record_launch):
                    self.assertEqual(compiled(y), fn(y), atol=1e-2, rtol=1e-3)
                kernels = {
                    k for k in launched if "_i64_" in k.inductor_meta["kernel_name"]
                }
                self.assertEqual(len(kernels), 1)
                (int64,) = kernels
                states.append(int64.autotune_cache_info.get("autotune_cache_state"))
        self.assertEqual(states, ["miss", "hit"])

    @onlyAccelerator
    @parametrize("form", ["def", "string"])
    def test_dual_index_dtype_int64_compile_sets_triton_paths(self, device, form):
        """The int64 version compiles in this process on its first launch, so that
        compile points Triton at the ptxas and libdevice the compile workers use, in
        both the def form and the string form of the kernel."""
        import torch._inductor.runtime.compile_tasks as compile_tasks
        from torch._inductor.codegen.wrapper import PythonWrapperCodegen

        def fn(x):
            return (x.sin() + 1).sum(-1)

        calls = []

        def recording(name):
            def record(*args):
                calls.append(name)

            return record

        compiled = torch.compile(fn, dynamic=True)
        with (
            config.patch(dual_index_dtype_kernels=True),
            _lowered_int32_limit(),
            unittest.mock.patch.object(
                PythonWrapperCodegen,
                "defines_triton_kernels_as_code",
                return_value=form == "def",
            ),
        ):
            x = torch.randn(64, 512, device=device)
            self.assertEqual(compiled(x), fn(x))
            with (
                unittest.mock.patch.object(
                    compile_tasks, "_set_triton_ptxas_path", recording("ptxas")
                ),
                unittest.mock.patch.object(
                    compile_tasks, "_set_triton_libdevice_path", recording("libdevice")
                ),
            ):
                y = torch.randn(256, 512, device=device)
                self._assert_dual_launch(compiled, fn, (y,), y.numel())
        self.assertIn("ptxas", calls)
        self.assertIn("libdevice", calls)

    @onlyAccelerator
    def test_dual_index_dtype_int64_compile_info(self, device):
        """The int64 version records the compile id of its graph and whether that graph
        is a backward graph, like the graph's other kernels, although it is compiled
        only by its first launch."""
        from torch._inductor.runtime.triton_heuristics import CachingAutotuner

        launched = []
        run = CachingAutotuner.run

        def record(kernel, *args, **kwargs):
            launched.append(kernel)
            return run(kernel, *args, **kwargs)

        def fn(x):
            return (x.sin() * 2).sum()

        compiled = torch.compile(fn, dynamic=True)
        with config.patch(dual_index_dtype_kernels=True), _lowered_int32_limit():
            x = torch.randn(64, 512, device=device, requires_grad=True)
            compiled(x).backward()
            with unittest.mock.patch.object(CachingAutotuner, "run", record):
                y = torch.randn(256, 512, device=device, requires_grad=True)
                compiled(y).backward()
        int64 = [k for k in launched if "_i64_" in k.inductor_meta["kernel_name"]]
        self.assertTrue(int64)
        self.assertTrue(all(k.compile_id is not None for k in int64))
        self.assertTrue(any(k.is_backward for k in int64))
        self.assertTrue(any(not k.is_backward for k in int64))

    @onlyAccelerator
    def test_dual_index_dtype_int64_compile_uses_compile_options(self, device):
        """The int64 version's first launch compiles it after torch.compile's options=
        have stopped applying, with the settings of the compile that generated it: here
        no static launcher, and the CUDA toolkit's libdevice, like its int32 version."""
        import torch._inductor.runtime.compile_tasks as compile_tasks
        from torch._inductor.runtime.triton_heuristics import (
            CachingAutotuner,
            StaticTritonCompileResult,
        )

        launched = []
        run = CachingAutotuner.run

        def record(kernel, *args, **kwargs):
            launched.append(kernel)
            return run(kernel, *args, **kwargs)

        def fn(x):
            return (x.sin() + 1).sum(-1)

        # The int32 version's compile points this process at the CUDA toolkit's
        # libdevice, in os.environ and in Triton's knobs; restore both afterwards.
        libdevice = os.environ.get("TRITON_LIBDEVICE_PATH")

        def restore_libdevice():
            if libdevice is None:
                os.environ.pop("TRITON_LIBDEVICE_PATH", None)
            else:
                os.environ["TRITON_LIBDEVICE_PATH"] = libdevice

        self.addCleanup(restore_libdevice)
        if torch.device(device).type == "cuda":
            from triton import knobs

            self.enterContext(unittest.mock.patch.dict(vars(knobs.nvidia)))

        options = {
            "dual_index_dtype_kernels": True,
            "use_static_triton_launcher": False,
            "eager_numerics.use_pytorch_libdevice": True,
        }
        compiled = torch.compile(fn, dynamic=True, options=options)
        with _lowered_int32_limit():
            x = torch.randn(64, 512, device=device)
            self.assertEqual(compiled(x), fn(x))
            with (
                unittest.mock.patch.object(CachingAutotuner, "run", record),
                unittest.mock.patch.object(
                    compile_tasks, "_set_triton_libdevice_path_impl"
                ) as set_libdevice,
            ):
                y = torch.randn(256, 512, device=device)
                self._assert_dual_launch(compiled, fn, (y,), y.numel())
        (int64,) = [k for k in launched if "_i64_" in k.inductor_meta["kernel_name"]]
        self.assertFalse(
            any(isinstance(r, StaticTritonCompileResult) for r in int64.compile_results)
        )
        if torch.version.cuda is not None:
            set_libdevice.assert_called()
        from torch._inductor.utils import XPU_KERNEL_FORMAT

        static_launch = config.use_static_triton_launcher and not (
            torch.device(device).type == "xpu" and XPU_KERNEL_FORMAT == "spv"
        )
        if static_launch:
            # Without those options, the same int64 version is statically launched.
            torch._dynamo.reset()
            launched.clear()
            compiled = torch.compile(
                fn, dynamic=True, options={"dual_index_dtype_kernels": True}
            )
            with _lowered_int32_limit():
                self.assertEqual(compiled(x), fn(x))
                with unittest.mock.patch.object(CachingAutotuner, "run", record):
                    self._assert_dual_launch(compiled, fn, (y,), y.numel())
            (int64,) = [
                k for k in launched if "_i64_" in k.inductor_meta["kernel_name"]
            ]
            self.assertTrue(
                any(
                    isinstance(r, StaticTritonCompileResult)
                    for r in int64.compile_results
                )
            )

    @onlyAccelerator
    @parametrize("form", ["def", "string"])
    def test_dual_index_dtype_int64_kernels_in_both_forms(self, device, form):
        """run_and_get_kernels returns the int64 versions as well as the int32 ones, in
        both forms of the kernels, and with benchmark_kernel each one's module, which
        benchmark_all_kernels runs, is written."""
        from torch._inductor.codecache import get_path
        from torch._inductor.codegen.wrapper import PythonWrapperCodegen
        from torch._inductor.utils import run_and_get_kernels

        def fn(x):
            return (x.sin() + 1).sum(-1)

        with (
            config.patch(dual_index_dtype_kernels=True, benchmark_kernel=True),
            _lowered_int32_limit(),
            unittest.mock.patch.object(
                PythonWrapperCodegen,
                "defines_triton_kernels_as_code",
                return_value=form == "def",
            ),
        ):
            x = torch.randn(64, 512, device=device)
            _, kernels = run_and_get_kernels(torch.compile(fn, dynamic=True), x)
            _, (code, *_) = run_and_get_code(torch.compile(fn, dynamic=True), x)
        names = [n for k in kernels for n in re.findall(r"def (triton_\w+)\(", k)]
        self.assertTrue(any("_i32_" in n for n in names))
        self.assertTrue(any("_i64_" in n for n in names))
        if form == "def":
            keys = re.search(r"kernel_modules=\[(.*?)\]", code)
            self.assertIsNotNone(keys)
            for key in re.findall(r"'(\w+)'", keys[1]):
                self.assertTrue(os.path.exists(get_path(key, "py")[2]), key)

    @onlyAccelerator
    @parametrize("fx_compile", ["in_process", "subprocess"])
    def test_dual_index_dtype_int64_compiled_with_graph_for_artifacts(
        self, device, fx_compile
    ):
        """A compile saved into an artifact (bundled_autograd_cache: precompile
        capture, AOT compile) compiles the int64 version with the graph's other
        kernels, not on its first launch: the artifact ships only the kernels its
        compile compiled. Also when the FX compile runs in a subprocess, which gets the
        parent's functorch config."""
        from torch._inductor.compile_fx import FxCompile, FxCompileMode
        from torch._inductor.compile_fx_subproc import _SubprocessFxCompile
        from torch._inductor.runtime.triton_heuristics import CachingAutotuner

        mode = (
            FxCompileMode.SUBPROCESS
            if fx_compile == "subprocess"
            else FxCompileMode.NORMAL
        )

        compiled_kernels = []
        precompile = CachingAutotuner.precompile

        def record_compile(self, warm_cache_only=False, *args, **kwargs):
            if not warm_cache_only:
                compiled_kernels.append(self.inductor_meta.get("kernel_name", ""))
            return precompile(self, warm_cache_only, *args, **kwargs)

        def fn(x):
            return (x.sin() + 1).sum(-1)

        class Unpicklable:
            def __call__(self, *args):
                return None

            def __reduce__(self):
                raise TypeError("not picklable")

        FxCompile._reset_stats()
        with (
            config.patch(dual_index_dtype_kernels=True),
            # A functorch setting that holds a callable, which cannot be pickled and
            # must not be sent to the child. Nothing calls it here: the activation
            # memory budget stays 1.
            torch._functorch.config.patch(
                bundled_autograd_cache=True,
                activation_memory_budget_solver=Unpicklable(),
            ),
            _lowered_int32_limit(),
            unittest.mock.patch.object(CachingAutotuner, "precompile", record_compile),
            unittest.mock.patch("torch._inductor.compile_fx.fx_compile_mode", mode),
        ):
            x = torch.randn(64, 512, device=device)
            actual, (code, *_) = run_and_get_code(torch.compile(fn, dynamic=True), x)
        self.assertEqual(actual, fn(x))
        self.assertIn("_i64_", code)
        self.assertNotIn("compile_on_first_launch", code)
        self.assertTrue(any("_i64_" in name for name in compiled_kernels))
        if fx_compile == "subprocess":
            stats = FxCompile._compile_stats[_SubprocessFxCompile]
            self.assertGreaterEqual(stats.codegen_and_compile, 1)

    @onlyAccelerator
    def test_dual_index_dtype_int64_compile_forbidden(self, device):
        """Under torch.compiler.precompile.no_compilation(), the int64 version, which
        was never compiled, raises only when it is launched: inputs that fit int32
        still run. It raises before setting the process-wide ptxas and libdevice
        paths that its compile would use, and before its compile is timed."""
        import torch._inductor.runtime.compile_tasks as compile_tasks
        from torch._inductor.runtime import triton_heuristics
        from torch._precompile import PrecompileError

        timed = []
        dynamo_timed = triton_heuristics.dynamo_timed

        def record(name, *args, **kwargs):
            timed.append(name)
            return dynamo_timed(name, *args, **kwargs)

        def fn(x):
            return (x.sin() + 1).sum(-1)

        compiled = torch.compile(fn, dynamic=True)
        with config.patch(dual_index_dtype_kernels=True), _lowered_int32_limit():
            x = torch.randn(64, 512, device=device)
            self.assertEqual(compiled(x), fn(x))
            with (
                torch.compiler.precompile.no_compilation(),
                unittest.mock.patch.object(
                    compile_tasks, "_set_triton_ptxas_path"
                ) as set_ptxas,
                unittest.mock.patch.object(
                    compile_tasks, "_set_triton_libdevice_path"
                ) as set_libdevice,
                unittest.mock.patch.object(triton_heuristics, "dynamo_timed", record),
            ):
                self.assertEqual(compiled(x), fn(x))
                with self.assertRaisesRegex(
                    PrecompileError,
                    "int64 version of a dual_index_dtype_kernels kernel",
                ):
                    compiled(torch.randn(256, 512, device=device))
            set_ptxas.assert_not_called()
            set_libdevice.assert_not_called()
            self.assertNotIn("CachingAutotuner.compile_on_first_launch", timed)

    @onlyAccelerator
    def test_dual_index_dtype_loads_two_field_kernel_sources(self, device):
        """A cached graph whose kernel_sources entries have two fields, as saved before
        the compile_on_first_launch field was added, still loads: each such kernel
        compiles with the graph, as it did then."""
        from torch._inductor.codecache import PyCodeCache
        from torch._inductor.codegen.wrapper import PythonWrapperCodegen
        from torch._inductor.output_code import CompiledFxGraph
        from torch._inductor.runtime.triton_heuristics import CachingAutotuner
        from torch._inductor.utils import clear_caches, fresh_cache

        def fn(x):
            return (x.sin() + 1).sum(-1)

        after_deserialization = CompiledFxGraph.after_deserialization
        loaded = []

        def two_fields(graph, constants):
            if graph.kernel_sources:
                graph.kernel_sources = {
                    name: entry[:2] for name, entry in graph.kernel_sources.items()
                }
                loaded.append(len(graph.kernel_sources))
            return after_deserialization(graph, constants)

        x = torch.randn(64, 512, device=device)
        with (
            fresh_cache(),
            config.patch(dual_index_dtype_kernels=True),
            _lowered_int32_limit(),
            unittest.mock.patch.object(
                PythonWrapperCodegen,
                "defines_triton_kernels_as_code",
                return_value=True,
            ),
        ):
            torch.compile(fn, dynamic=True)(x)
            torch._dynamo.reset()
            clear_caches()
            with unittest.mock.patch.object(
                CompiledFxGraph, "after_deserialization", two_fields
            ):
                compiled = torch.compile(fn, dynamic=True)
                self.assertEqual(compiled(x), fn(x))
            self.assertTrue(loaded)
            # Compiled with the graph, before any input past the limit launches it.
            int64 = [
                kernel
                for module in PyCodeCache.modules
                for kernel in vars(module).values()
                if isinstance(kernel, CachingAutotuner)
                and "_i64_" in kernel.inductor_meta.get("kernel_name", "")
            ]
            self.assertTrue(int64)
            self.assertTrue(all(kernel.compile_results for kernel in int64))
            y = torch.randn(256, 512, device=device)
            self.assertEqual(compiled(y), fn(y))

    @onlyAccelerator
    def test_dual_index_dtype_benchmark_all_configs_compiles_int64_version(
        self, device
    ):
        """benchmark_all_kernels with benchmark_all_configs, which the wrapper's -kc
        runs, compiles the int64 version first, in CachingAutotuner.benchmark_all_configs:
        the wrapper builds it without compiling, and without launchers no config would
        be benchmarked."""
        import contextlib
        import io

        from torch._inductor.codecache import PyCodeCache
        from torch._inductor.codegen.wrapper import PythonWrapperCodegen
        from torch._inductor.utils import clear_caches, fresh_cache
        from torch._inductor.wrapper_benchmark import (
            benchmark_all_kernels,
            get_triton_kernel,
        )

        def fn(x):
            return (x.sin() + 1).sum(-1)

        with (
            fresh_cache(),
            config.patch(dual_index_dtype_kernels=True, benchmark_kernel=True),
            # Keeps the int64 version's benchmark inputs small.
            _lowered_int32_limit(),
            unittest.mock.patch.object(
                PythonWrapperCodegen,
                "defines_triton_kernels_as_code",
                return_value=False,
            ),
        ):
            clear_caches()
            torch.compile(fn, dynamic=True)(torch.randn(64, 512, device=device))
            # The kernel modules, without the wrapper, which a run of the wrapper as a
            # script does not load into PyCodeCache.
            modules = [
                m
                for m in PyCodeCache.modules
                if hasattr(m, "get_args")
                and not hasattr(m, "benchmark_compiled_module")
            ]
            kernels = [get_triton_kernel(m) for m in modules]
            int64 = [k for k in kernels if "_i64_" in k.inductor_meta["kernel_name"]]
            self.assertTrue(int64)
            self.assertFalse(any(k.launchers for k in int64))
            with (
                unittest.mock.patch.object(PyCodeCache, "modules", modules),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                benchmark_all_kernels("test", benchmark_all_configs=True)
            self.assertTrue(all(k.launchers for k in int64))

    @onlyAccelerator
    def test_dual_index_dtype_multi_kernel(self, device):
        """dual_index_dtype_kernels with triton.multi_kernel: each side of the
        int32/int64 dispatch is itself a multi-kernel (persistent and looped variants),
        and each input launches only kernels of its side. Same lowered bound as
        test_dual_index_dtype_reductions."""

        def fn(x):
            return x.sum(-1), x.argmax(-1)

        from torch._inductor.codegen.multi_kernel import MultiKernelCall

        run = MultiKernelCall.run

        def run_without_binding(self, *args, **kwargs):
            # Once its pick is final, MultiKernelCall binds the picked sub-kernel's run,
            # which later launches would take without going through _record_launches.
            run(self, *args, **kwargs)
            self._bound_run = None

        # A static reduction size keeps the reduction persistent, so multi_kernel
        # adds a looped variant on each side of the int32/int64 dispatch.
        compiled = torch.compile(fn)
        with (
            config.patch({"dual_index_dtype_kernels": True, "triton.multi_kernel": 1}),
            _lowered_int32_limit(),
            unittest.mock.patch.object(MultiKernelCall, "run", run_without_binding),
        ):
            x = torch.randn(64, 512, device=device)
            torch._dynamo.mark_dynamic(x, 0)
            actual, (code, *_) = run_and_get_code(compiled, x)
            self.assertEqual(actual, fn(x))
            for rows in [256, 3]:
                y = torch.randn(rows, 512, device=device)
                self._assert_dual_launch(compiled, fn, (y,), y.numel())

        # Each side of the dispatch is a multi-kernel.
        self.assertIn("multi_kernel_0.run(", code)
        self.assertIn("multi_kernel_1.run(", code)
        (entry,) = _debug_get_cache_entry_list(fn.__code__)
        self.assertNotIn("2147483647", str(entry.guard_manager))

    @onlyAccelerator
    @parametrize("op", ["elementwise", "transposed", "index_select"])
    def test_dual_index_dtype_pointwise(self, device, op):
        """test_dual_index_dtype_reductions for pointwise kernels: a 1D elementwise
        kernel, a 2D-tiled one (transposed copy) and an indirect-indexing gather from a
        source larger than the output."""
        fn = {
            "elementwise": lambda x, idx: x * 2 + 1,
            "transposed": lambda x, idx: x.t().contiguous() + 1,
            "index_select": lambda x, idx: x.index_select(0, idx) + 1,
        }[op]

        def inputs(rows):
            # x has more rows than idx (its own size symbol), so the gather's int32
            # condition must include the source, not only the output.
            x = torch.randn(rows + 20, 512, device=device)
            return x, torch.randint(0, rows + 20, (rows,), device=device)

        counter = CompileCounterWithBackend("inductor")
        compiled = torch.compile(fn, backend=counter, dynamic=True)
        with config.patch(dual_index_dtype_kernels=True), _lowered_int32_limit():
            args = inputs(64)
            self.assertEqual(compiled(*args), fn(*args))
            # x is the largest buffer: (rows + 20) * 512 elements. At 120 rows the
            # gather's output fits the limit and x does not.
            for rows in [512, 3, 300, 120, 64]:
                launched = self._assert_dual_launch(
                    compiled, fn, inputs(rows), (rows + 20) * 512
                )
                if op == "transposed":
                    self.assertTrue(
                        all(hints and "y" in hints for _, hints in launched)
                    )
        self.assertEqual(counter.frame_count, 1)
        (entry,) = _debug_get_cache_entry_list(fn.__code__)
        self.assertNotIn("2147483647", str(entry.guard_manager))

    @onlyAccelerator
    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    def test_dual_index_dtype_unbacked(self, device):
        """test_dual_index_dtype_pointwise for an unbacked size, which has no hint to
        guard on (by default one int64 kernel): the int32 kernel runs whenever the
        size fits."""

        def fn(n):
            return torch.ones(n.item(), 512, device=device) * 2 + 1

        counter = CompileCounterWithBackend("inductor")
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        with config.patch(dual_index_dtype_kernels=True), _lowered_int32_limit():
            for rows in [64, 200, 3]:
                self._assert_dual_launch(
                    compiled, fn, (torch.tensor(rows),), rows * 512
                )
        self.assertEqual(counter.frame_count, 1)

    @onlyAccelerator
    def test_dual_index_dtype_assume_32bit_indexing(self, device):
        """assume_32bit_indexing takes precedence over dual_index_dtype_kernels: a
        single int32 kernel, with its size guard."""

        def fn(x):
            return x * 2 + 1

        compiled = torch.compile(fn, dynamic=True)
        x = torch.randn(64, 512, device=device)
        with config.patch(dual_index_dtype_kernels=True, assume_32bit_indexing=True):
            self.assertEqual(compiled(x), fn(x))
            with _record_launches() as launched:
                compiled(x)
        self.assertEqual([dtype for dtype, _ in launched], ["i32"])
        (entry,) = _debug_get_cache_entry_list(fn.__code__)
        self.assertIn("2147483647", str(entry.guard_manager))

    @onlyAccelerator
    def test_dual_index_dtype_cat(self, device):
        """test_dual_index_dtype_pointwise for a concat of graph inputs. Up to
        config.max_pointwise_cat_inputs inputs, the concat is lowered as one pointwise
        kernel (the copies fused horizontally) instead of a foreach combo kernel, so it
        gets the int32 and int64 kernels."""

        def fn(a, b, c):
            return torch.cat([a, b, c])

        def inputs(rows):
            return [torch.randn(rows, 64, device=device) for _ in range(3)]

        counter = CompileCounterWithBackend("inductor")
        compiled = torch.compile(fn, backend=counter, dynamic=True)
        with config.patch(dual_index_dtype_kernels=True), _lowered_int32_limit():
            # rows != 64 on the first call, so duck sizing does not tie rows to columns.
            args = inputs(100)
            actual, (code, *_) = run_and_get_code(compiled, *args)
            self.assertEqual(actual, fn(*args))
            # The output is the largest buffer: 3 * rows * 64 elements.
            for rows in [512, 3, 300, 400, 64]:
                self._assert_dual_launch(compiled, fn, inputs(rows), 3 * rows * 64)
        self.assertEqual(counter.frame_count, 1)
        self.assertNotIn("triton_for_fused", code)
        (entry,) = _debug_get_cache_entry_list(fn.__code__)
        self.assertNotIn("2147483647", str(entry.guard_manager))

    @onlyAccelerator
    def test_dual_index_dtype_foreach_cat_keeps_guard(self, device):
        """A concat of more than config.max_pointwise_cat_inputs graph inputs is a
        foreach combo kernel, which dual_index_dtype_kernels does not cover: it keeps a
        single int32 kernel and its size guard. Flip this if combo kernels get covered."""

        def fn(*xs):
            return torch.cat(xs)

        n = config.max_pointwise_cat_inputs + 1
        xs = [torch.randn(64, 64, device=device) for _ in range(n)]
        with config.patch(dual_index_dtype_kernels=True):
            actual, (code, *_) = run_and_get_code(torch.compile(fn, dynamic=True), *xs)
        self.assertEqual(actual, fn(*xs))
        self.assertIn("triton_for_fused", code)
        (entry,) = _debug_get_cache_entry_list(fn.__code__)
        self.assertIn("2147483647", str(entry.guard_manager))

    @onlyAccelerator
    @torch._dynamo.config.patch(
        capture_scalar_outputs=True, capture_dynamic_output_shape_ops=True
    )
    @torch._inductor.config.patch(emulate_precision_casts=True)
    def test_embedding_backward_dynamic_shapes_large_grid(self, device):
        """Test _check_max_grid_x correctly applies platform-specific grid limits.

        On CUDA: uses num_blocks only (not num_blocks * num_warps * warp_size).
        On ROCm: uses num_blocks * num_warps * warp_size (total threads limit).
        """
        from torch._inductor.runtime.hints import get_warp_size
        from torch._inductor.runtime.triton_heuristics import (
            _check_max_grid_x,
            _num_warps,
        )

        size_hints = {"x": 600_000_000}
        x = 64
        warp_size = get_warp_size(torch.device(device))
        num_warps = _num_warps(8, warp_size=warp_size)

        result_x, result_num_blocks = _check_max_grid_x(
            size_hints, x, num_warps, warp_size=warp_size
        )

        max_grid_x = 2147483647
        if torch.version.hip:
            # ROCm limits total threads (num_blocks * num_warps * warp_size)
            self.assertLessEqual(
                result_num_blocks * num_warps * warp_size,
                max_grid_x,
                "ROCm total-threads grid limit should be satisfied",
            )
        else:
            # CUDA limits number of blocks only — 600M/64 ≈ 9.4M blocks,
            # well within 2^31-1, so no scaling should occur
            self.assertEqual(
                result_x,
                64,
                lambda msg: f"{msg}\nXBLOCK should remain 64 (got {result_x})",
            )
            self.assertLessEqual(result_num_blocks, max_grid_x)

    @torch._dynamo.config.patch(
        capture_scalar_outputs=True, capture_dynamic_output_shape_ops=True
    )
    @torch._inductor.config.patch(implicit_fallbacks=True)
    def test_dynamic_stride_nobreak(self, device):
        @torch.library.custom_op("test_dynamic_stride_nobreak::foo", mutates_args=())
        def foo(x: torch.Tensor) -> torch.Tensor:
            stride = x.item()
            return torch.empty_strided((1,), (stride,), device=x.device)

        @foo.register_fake
        def _(x: torch.Tensor) -> torch.Tensor:
            ctx = torch.library.get_ctx()
            stride = ctx.new_dynamic_size()
            return torch.empty_strided((1,), (stride,), device=x.device)

        @torch.compile(fullgraph=True)
        def f(x):
            r = torch.ops.test_dynamic_stride_nobreak.foo(x)
            y = r.stride(0)
            return torch.empty(y, device=x.device)

        f(torch.tensor([3], device=device))

    def test_dynamic_size_one_stride(self, device):
        def f(x):
            return x.sin() + 1

        cnt = CompileCounterWithBackend("inductor")
        opt_f = torch.compile(f, backend=cnt, fullgraph=True)
        base = torch.randn(64, device=device)
        for stride in (4, 8, 0, 1, 48, 4):
            x = base.as_strided((1, 64), (stride, 1))
            self.assertEqual(opt_f(x), f(x))
        self.assertEqual(cnt.frame_count, 2)

    @unittest.skipIf(
        IS_SM89,
        "Fails(with OOMS) on SM89, see https://github.com/pytorch/pytorch/issues/141915",
    )
    @torch._dynamo.config.patch(
        capture_scalar_outputs=True, capture_dynamic_output_shape_ops=True
    )
    @torch._inductor.config.patch(implicit_fallbacks=True)
    def test_multi_output_unbacked_custom_op(self, device):
        @torch.library.custom_op(
            "test_inductor_dynamic_shapes::unbacked_test", mutates_args=()
        )
        def unbacked_test(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return torch.empty(2, device=x.device), torch.empty(3, device=x.device)

        @unbacked_test.register_fake
        def _(x: torch.Tensor) -> torch.Tensor:
            ctx = torch.library.get_ctx()
            u0 = ctx.new_dynamic_size()
            return torch.empty(u0, device=x.device), torch.empty(3, device=x.device)

        @torch.compile(fullgraph=True)
        def f(x):
            a, b = torch.ops.test_inductor_dynamic_shapes.unbacked_test(x)
            return a.sum() + b.sum()

        f(torch.tensor([3], device=device))

    def test_meta_dynamic_shapes(self, device):
        def foobar(x, y):
            return x * 2, y * 3

        foo_c = torch.compile(dynamic=True)(foobar)
        t = torch.empty((1, 16, 128, 128), device="meta")
        y = torch.rand([64])

        self.assertEqual(foo_c(t, y), foobar(t, y))

    def test_floor(self, device):
        def fn(x):
            n = x.size(-1)
            y = x + int(n * 0.2) + 1
            return y

        opt = self.compile_fn(fn)
        # The first run doesn't trigger dynamic shapes.
        x0 = torch.rand(5)
        ref0 = fn(x0)
        res0 = opt(x0)
        self.assertEqual(ref0, res0)
        # The second run triggers dynamic shapes.
        x1 = torch.rand(8)
        ref1 = fn(x1)
        res1 = opt(x1)
        self.assertEqual(ref1, res1)

    @onlyAccelerator
    def test_pad_dynamic(self, device):
        def get_same_padding(x: int, k: int, s: int, d: int):
            return max((math.ceil(x / s) - 1) * s + (k - 1) * d + 1 - x, 0)

        def pad_same(x, k, s, d=(1, 1), value=0):
            ih, iw = x.size()[-2:]
            pad_h, pad_w = (
                get_same_padding(ih, k[0], s[0], d[0]),
                get_same_padding(iw, k[1], s[1], d[1]),
            )
            if pad_h > 0 or pad_w > 0:
                x = torch.nn.functional.pad(
                    x,
                    [pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2],
                    value=value,
                )
            return x

        x = torch.randn(2, 24, 110, 110, device=device)
        opt = self.compile_fn(pad_same)
        res = opt(x, (5, 5), (2, 2))
        ref = pad_same(x, (5, 5), (2, 2))
        self.assertEqual(res, ref, atol=0, rtol=0)

    @onlyAccelerator
    @skipPRIVATEUSE1
    def test_pad_to_multiple_hoists_size_floordiv(self, device):
        def fn(x, block):
            m, n = x.shape
            padded = x.new_zeros(-(m // -block) * block, n)
            padded[:m] = x
            blocks = padded.view(-1, block, n)
            scaled = blocks / blocks.abs().amax(dim=1, keepdim=True)
            return scaled.view_as(padded)[:m].contiguous()

        cfn = torch.compile(fn, dynamic=True)
        x = torch.randn(1536, 512, device=device)
        actual, (code, *_) = run_and_get_code(cfn, x, 128)
        self.assertEqual(actual, fn(x, 128))
        # The padded row count is computed once in the wrapper, not per element.
        FileCheck().check_not("div_floor_integer").run(code)
        x = torch.randn(576, 512, device=device)
        self.assertEqual(cfn(x, 128), fn(x, 128))

    def test_slice_scatter(self, device):
        def fn(i):
            s3 = i.size(0)
            x = torch.ones(64, s3, device=device)
            y = torch.ones(64, s3 // 2, device=device)
            return torch.slice_scatter(x, y, 1, s3 // 2, 2 * (s3 // 2))

        a = torch.randn(16, device=device)
        cfn = self.compile_fn(fn)
        expect = fn(a)
        actual = cfn(a)
        self.assertEqual(expect, actual)

    def test_slice_index_changing_sign(self, device):
        def fn(x, y):
            y0, y1 = y.shape
            return x[: (y0 - y1)].clone()

        a = torch.randn(32, 32, device=device)
        cfn = self.compile_fn(fn)

        # y0 > y1 -> y0 - y1 is positive
        b = torch.randn(16, 2, device=device)
        expect = fn(a, b)
        actual = cfn(a, b)
        self.assertEqual(expect, actual)

        # y0 < y1 -> y0 - y1 is negative
        b = torch.randn(2, 16, device=device)
        expect = fn(a, b)
        actual = cfn(a, b)
        self.assertEqual(expect, actual)

    def test_sym_stride_lowering(self, device):
        def fn(x):
            s0 = (x + 1).stride(0)
            return x * s0

        a = torch.randn(32, 32, device=device)
        cfn = self.compile_fn(fn)
        self.assertEqual(fn(a), cfn(a))

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    def test_item_materialize(self, device):
        def fn(x):
            return x.sum(dim=0).view(4).tolist()

        cfn = torch.compile(fullgraph=True)(fn)

        a = torch.ones(3, 4, dtype=torch.int64, device=device)
        self.assertEqual(cfn(a), fn(a))

    def test_abs(self, device):
        def fn(x, y):
            y0, y1 = y.shape
            # Slicing checks abs in wrapper code,
            # multiplication tests abs in kernel code
            return x[: abs(y0 - y1)] * abs(y0 - y1)

        a = torch.randn(32, 32, device=device)
        cfn = self.compile_fn(fn)

        # y0 > y1 -> y0 - y1 is positive
        b = torch.randn(16, 2, device=device)
        expect = fn(a, b)
        actual = cfn(a, b)
        self.assertEqual(expect, actual)

        # y0 < y1 -> y0 - y1 is negative
        b = torch.randn(2, 16, device=device)
        expect = fn(a, b)
        actual = cfn(a, b)
        self.assertEqual(expect, actual)

    def test_float_is_integer(self, device):
        def fn(x, mul, dim=-1):
            size = x.size(dim)
            m = size / mul
            if m.is_integer():
                return m
            return size

        a = torch.randn((3, 6, 4, 2), device=device)
        cfn = self.compile_fn(fn)

        expect = fn(a, 2)
        actual = cfn(a, 2)
        self.assertEqual(expect, actual)

    def test_magic_method_lowerings_with_symbolic_scalars(self, device):
        def mod(x):
            return x.new_ones((x.shape[0] % 3) + 1)

        def floordiv(x):
            return x.new_ones((x.shape[0] // 3) + 1)

        def shifts(x):
            return (
                x.new_ones((x.shape[0] << 1) + 1),
                x.new_ones((x.shape[0] >> 1) + 1),
            )

        def comparison(x):
            n = torch.sym_ite(x.shape[0] < 10, x.shape[0], x.shape[0] + 1)
            return x.new_ones(n)

        def sym_min_max(x):
            return (
                x.new_ones(torch.sym_min(x.shape[0], 3) + 1),
                x.new_ones(torch.sym_max(x.shape[0], 3) + 1),
            )

        def pow_log2(x):
            return x + 2 ** (math.floor(math.log2(x.shape[0]) + 1))

        def float_constant(x):
            return x + ((x.numel() ** 0) / 1.0)

        x = torch.randn(7, 5, device=device)
        for fn in (
            mod,
            floordiv,
            shifts,
            comparison,
            sym_min_max,
            pow_log2,
            float_constant,
        ):
            with self.subTest(fn=fn.__name__):
                cfn = self.compile_fn(fn, fullgraph=True)
                self.assertEqual(fn(x), cfn(x))

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    @config.patch(fx_graph_cache=False)
    @parametrize("method", list(_MAGIC_METHOD_CASES))
    def test_magic_method_lowering_receives_symints(self, device, method):
        op = method_to_operator(method)
        lowering = lowerings[op]
        calls = []

        def recording_lowering(*args, **kwargs):
            calls.append(args)
            return lowering(*args, **kwargs)

        fn = _MAGIC_METHOD_CASES[method]
        x = torch.randn(7, 5, device=device)
        t = torch.tensor(9, device=device)
        cfn = torch.compile(fn, dynamic=True, fullgraph=True)
        with unittest.mock.patch.dict(lowerings, {op: recording_lowering}):
            self.assertEqual(cfn(x, t), fn(x, t))
        sym_types = (torch.SymInt, torch.SymFloat, torch.SymBool)
        self.assertTrue(any(isinstance(a, sym_types) for args in calls for a in args))

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    @config.patch(fx_graph_cache=False)
    def test_magic_method_lowerings_add_no_guards(self, device):
        def backed(x):
            n, m = x.shape
            return (
                x.new_ones((n % 3) + (n // 3) + (n << 1) + (n >> 1)),
                x.new_ones(torch.sym_min(n, 3) + torch.sym_max(m, 3)),
                x.view(n * m) + (n * 2 - m),
            )

        def unbacked(x, t):
            u = t.item()
            return x.new_ones(u // 2 + u % 3), x.sum() + u * x.shape[0]

        magic_ops = {method_to_operator(m) for m in magic_methods}
        lowered = []
        run = GraphLowering.run

        def recording_run(self, *args):
            shape_env = self._shape_env
            guards = len(shape_env.guards)
            asserts = sum(map(len, shape_env.deferred_runtime_asserts.values()))
            out = run(self, *args)
            lowered.append(
                (
                    sum(n.target in magic_ops for n in self.graph.nodes),
                    shape_env.guards[guards:],
                    sum(map(len, shape_env.deferred_runtime_asserts.values()))
                    - asserts,
                )
            )
            return out

        x = torch.randn(7, 5, device=device)
        t = torch.tensor(9, device=device)
        for fn, args in ((backed, (x,)), (unbacked, (x, t))):
            with self.subTest(fn=fn.__name__):
                torch._dynamo.reset()
                lowered.clear()
                cfn = torch.compile(fn, dynamic=True, fullgraph=True)
                with unittest.mock.patch.object(GraphLowering, "run", recording_run):
                    self.assertEqual(fn(*args), cfn(*args))
                (num_magic_ops, new_guards, new_asserts) = lowered[0]
                self.assertGreater(num_magic_ops, 0)
                self.assertEqual(new_guards, [])
                self.assertEqual(new_asserts, 0)

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    @parametrize(
        "fn",
        [
            _symbolic_operands_backed,
            _symbolic_operands_unbacked,
            _symbolic_operands_negative,
        ],
        name_fn=lambda fn: fn.__name__.removeprefix("_symbolic_operands_"),
    )
    def test_magic_method_lowerings_symbolic_operands(self, device, fn):
        cfn = torch.compile(fn, dynamic=True, fullgraph=True)
        for n, t in ((7, 9), (8, -7), (9, 4), (5, -3)):
            x = torch.randn(n, 3, device=device)
            t = torch.tensor(t, device=device)
            self.assertEqual(cfn(x, t), fn(x, t))

    @config.patch(fx_graph_cache=False)
    def test_sym_sum_lowering_receives_symints(self, device):
        lowering = lowerings[torch.sym_sum]
        calls = []
        results = []

        def recording_lowering(args):
            calls.append(args)
            results.append(lowering(args))
            return results[-1]

        def fn(x, y):
            return torch.sym_sum([x.shape[0], y.shape[0], 3])

        x = torch.randn(4, device=device)
        y = torch.randn(5, device=device)
        cfn = torch.compile(fn, dynamic=True, fullgraph=True)
        with unittest.mock.patch.dict(lowerings, {torch.sym_sum: recording_lowering}):
            self.assertEqual(cfn(x, y), fn(x, y))
        self.assertEqual(len(calls), 1)
        self.assertEqual([type(a) for a in calls[0]], [torch.SymInt, torch.SymInt, int])
        self.assertIsInstance(results[0], sympy.Add)
        self.assertEqual(len(results[0].free_symbols), 2)

    @config.patch(fx_graph_cache=False)
    def test_sym_sum_lowering_adds_no_guards(self, device):
        lowering = lowerings[torch.sym_sum]
        calls = []
        new_guards = []

        def recording_lowering(args):
            calls.append(args)
            guards = V.graph.sizevars.shape_env.guards
            num_guards = len(guards)
            out = lowering(args)
            new_guards.extend(guards[num_guards:])
            return out

        def fn(x, y):
            return torch.sym_sum([x.shape[0], y.shape[0], 3])

        x = torch.randn(4, device=device)
        y = torch.randn(5, device=device)
        cfn = torch.compile(fn, dynamic=True, fullgraph=True)
        with unittest.mock.patch.dict(lowerings, {torch.sym_sum: recording_lowering}):
            self.assertEqual(cfn(x, y), fn(x, y))
        self.assertEqual(len(calls), 1)
        self.assertEqual(new_guards, [])

    @torch._dynamo.config.patch(error_on_recompile=True)
    def test_sym_sum_does_not_recompile(self, device):
        def fn(x, y):
            return torch.sym_sum([x.shape[0], y.shape[0], 3])

        cfn = torch.compile(fn, dynamic=True, fullgraph=True)
        for m, n in ((4, 5), (6, 2)):
            x = torch.randn(m, device=device)
            y = torch.randn(n, device=device)
            self.assertEqual(cfn(x, y), fn(x, y))

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    @config.patch(fx_graph_cache=False)
    def test_magic_method_lowering_without_meta_val(self, device):
        def drop_add_vals(graph):
            for node in graph.find_nodes(op="call_function", target=operator.add):
                node.meta.pop("val", None)

        def fn(x, t):
            u = t.item() + 1
            return x * (u == 10)

        x = torch.ones(4, device=device)
        t = torch.tensor(9, device=device)
        cfn = torch.compile(fn, dynamic=True, fullgraph=True)
        with config.patch(post_grad_custom_post_pass=drop_add_vals):
            with self.assertRaisesRegex(Exception, r"needs a SymType meta\['val'\]"):
                cfn(x, t)

    def _check_symint_lowering(self, fn, make_inputs):
        lowering = torch._inductor.lowering
        transform_args = lowering.transform_args
        calls = []

        def recording_transform_args(*args, **kwargs):
            calls.append((V.graph.current_node.target, args))
            return transform_args(*args, **kwargs)

        init = ir.IndexingConstant.__init__

        def checked_init(self_, *args, **kwargs):
            init(self_, *args, **kwargs)
            if lowering._contains_symtype(self_.index):
                raise AssertionError(f"IndexingConstant got a SymType: {self_.index}")

        pointwise_spy = unittest.mock.Mock(wraps=ir.Pointwise.create)
        counter = CompileCounterWithBackend("inductor")
        cfn = torch.compile(fn, backend=counter, dynamic=True, fullgraph=True)
        with (
            unittest.mock.patch.object(
                lowering, "transform_args", recording_transform_args
            ),
            unittest.mock.patch.object(ir.Pointwise, "create", pointwise_spy),
            unittest.mock.patch.object(ir.IndexingConstant, "__init__", checked_init),
            _assert_lowerings_add_no_guards(),
        ):
            for n in (7, 4):
                inputs = make_inputs(n)
                self.assertEqual(cfn(*inputs), fn(*inputs))
        self.assertEqual(counter.frame_count, 1)

        for call in pointwise_spy.call_args_list:
            self.assertFalse(_captures_symtype(call.kwargs["inner_fn"], set()))

        return calls

    def _check_sym_scalar(
        self, device, target, fn, dtype=torch.float32, make_inputs=None
    ):
        """target's lowering must receive the symbolic scalar that fn passes to it."""

        def default_inputs(n):
            x = (torch.randn(n, 3, device=device) * 10).to(dtype)
            return x, torch.tensor(10, device=device)

        calls = self._check_symint_lowering(fn, make_inputs or default_inputs)
        contains_symtype = torch._inductor.lowering._contains_symtype
        self.assertTrue(
            any(t is target and contains_symtype(args[:2]) for t, args in calls)
        )

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    @config.patch(fx_graph_cache=False)
    @parametrize("scalar", list(_SYM_SCALARS))
    @parametrize("op", ["add", "sub", "mul", "div"])
    def test_sym_scalar(self, device, op, scalar):
        torch_op, target = _ARITHMETIC_OPS[op]
        sym = _SYM_SCALARS[scalar]

        def fn(x, t):
            return torch_op(x, sym(x, t))

        self._check_sym_scalar(device, target, fn)

    @config.patch(fx_graph_cache=False)
    @parametrize(
        "dtype,scalar",
        [
            (torch.bfloat16, "offset"),
            (torch.int32, "offset"),
            (torch.int32, "symfloat"),
        ],
    )
    @parametrize("op", ["add", "sub", "mul", "div"])
    def test_sym_scalar_dtypes(self, device, op, dtype, scalar):
        torch_op, target = _ARITHMETIC_OPS[op]
        sym = _SYM_SCALARS[scalar]

        def fn(x, t):
            return torch_op(x, sym(x, t))

        self._check_sym_scalar(device, target, fn, dtype)

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    @config.patch(fx_graph_cache=False)
    @parametrize("dtype", [torch.float32, torch.int32])
    @parametrize("rounding_mode", ["floor", "trunc"])
    @parametrize("scalar", list(_SYM_SCALARS))
    def test_sym_scalar_div_rounding_mode(self, device, scalar, rounding_mode, dtype):
        sym = _SYM_SCALARS[scalar]

        def fn(x, t):
            return torch.div(x, sym(x, t), rounding_mode=rounding_mode)

        self._check_sym_scalar(device, torch.ops.aten.div.Tensor_mode, fn, dtype)

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    @config.patch(fx_graph_cache=False)
    @parametrize("scalar", list(_SYM_SCALARS))
    @parametrize("op", list(_ARITHMETIC_OPS))
    def test_sym_scalar_first(self, device, op, scalar):
        torch_op, target = _ARITHMETIC_OPS[op]
        sym = _SYM_SCALARS[scalar]

        def fn(x, t):
            return torch_op(sym(x, t), x)

        self._check_sym_scalar(device, target, fn)

    @config.patch(fx_graph_cache=False)
    def test_sym_scalar_rsub(self, device):
        def fn(x, t):
            return (x.shape[0] - 3) - x

        self._check_sym_scalar(device, torch.ops.aten.sub.Tensor, fn)

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    @config.patch(fx_graph_cache=False)
    @parametrize("scalar", list(_SYM_SCALARS))
    @parametrize("op", ["add", "sub"])
    def test_sym_alpha(self, device, op, scalar):
        torch_op = getattr(torch, op)
        target = getattr(torch.ops.aten, op).Tensor
        sym = _SYM_SCALARS[scalar]

        def scalar_other(x, t):
            return torch_op(x, 1, alpha=sym(x, t))

        def tensor_other(x, t):
            return torch_op(x, x.flip(0), alpha=sym(x, t))

        self._check_sym_scalar(device, target, scalar_other)
        self._check_sym_scalar(device, target, tensor_other)
        if scalar != "symfloat":  # eager rejects a float alpha for integer tensors
            self._check_sym_scalar(device, target, tensor_other, torch.int32)

    @config.patch(fx_graph_cache=False)
    @parametrize("op", ["add", "sub", "mul", "div"])
    def test_sym_scalar_scalar_overload(self, device, op):
        target = getattr(torch.ops.aten, op).Scalar

        def fn(x, t):
            n = x.shape[0] - 3
            return target(x, n, n) if op in ("add", "sub") else target(x, n)

        self._check_sym_scalar(device, target, fn)

    @config.patch(fx_graph_cache=False)
    @parametrize("rounding_mode", ["floor", "trunc"])
    def test_sym_scalar_div_scalar_mode(self, device, rounding_mode):
        target = torch.ops.aten.div.Scalar_mode

        def fn(x, t):
            return target(x, x.shape[0] - 3, rounding_mode=rounding_mode)

        self._check_sym_scalar(device, target, fn)

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    @config.patch(fx_graph_cache=False)
    @parametrize("op", ["add", "mul", "div", "div_trunc", "floor_divide"])
    def test_symbool_scalar(self, device, op):
        torch_op, target = _ARITHMETIC_OPS[op]

        def fn(x, t):
            return torch_op(x, t.item() == 10)

        self._check_sym_scalar(device, target, fn)

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    @config.patch(fx_graph_cache=False)
    @parametrize("value", [9, 10])
    def test_symbool_mul_bool_tensor(self, device, value):
        def make_inputs(n):
            x = torch.arange(n, device=device) % 2 == 0
            return x, torch.tensor(value, device=device)

        def fn(x, t):
            return x * (t.item() == 10)

        self._check_symint_lowering(fn, make_inputs)

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    @config.patch(fx_graph_cache=False)
    @parametrize("scalar", list(_SYM_SCALARS))
    @parametrize("op", ["add", "sub", "mul", "div"])
    def test_sym_scalar_complex(self, device, op, scalar):
        torch_op = getattr(torch, op)
        target = getattr(torch.ops.aten, op).Tensor
        sym = _SYM_SCALARS[scalar]

        def make_inputs(n):
            x = torch.randn(n, 3, device=device, dtype=torch.complex64)
            return x, torch.tensor(10, device=device)

        def fn(x, t):
            return torch_op(x, sym(x, t))

        create_spy = unittest.mock.Mock(wraps=ir.FallbackKernel.create)
        with unittest.mock.patch.object(ir.FallbackKernel, "create", create_spy):
            self._check_symint_lowering(fn, make_inputs)
        scalars = [c.args[2] for c in create_spy.call_args_list if c.args[0] is target]
        self.assertEqual(len(scalars), 1)
        self.assertIsInstance(scalars[0], (torch.SymInt, torch.SymFloat))

    def _check_tensor_tensor(self, device, op, dtypes, fn=None):
        torch_op, target = _ARITHMETIC_OPS[op]

        def make_inputs(n):
            return [
                make_tensor((n, 3), dtype=dtype, device=device, exclude_zero=True)
                for dtype in dtypes
            ]

        calls = self._check_symint_lowering(fn or torch_op, make_inputs)
        self.assertIn(target, [t for t, _ in calls])

    @config.patch(fx_graph_cache=False)
    @parametrize("dtype", [torch.float32, torch.int32])
    @parametrize("op", list(_ARITHMETIC_OPS))
    def test_arithmetic_tensor_tensor(self, device, op, dtype):
        self._check_tensor_tensor(device, op, (dtype, dtype))

    @config.patch(fx_graph_cache=False)
    @parametrize("dtypes", [(torch.float32, torch.int32), (torch.int32, torch.int64)])
    @parametrize("op", list(_ARITHMETIC_OPS))
    def test_arithmetic_mixed_dtypes(self, device, op, dtypes):
        self._check_tensor_tensor(device, op, dtypes)

    @config.patch(fx_graph_cache=False)
    @parametrize("op", list(_ARITHMETIC_OPS))
    def test_arithmetic_broadcast(self, device, op):
        torch_op, _ = _ARITHMETIC_OPS[op]

        def fn(a, b):
            return torch_op(a[2:], b[:-2]), torch_op(a, b[:, :1]), torch_op(a[0], b)

        self._check_tensor_tensor(device, op, (torch.float32, torch.float32), fn)

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    @config.patch(fx_graph_cache=False)
    @parametrize("dtype", [torch.float32, torch.bfloat16, torch.int32, torch.int64])
    @parametrize("scalar", list(_SYM_SCALARS))
    def test_fmod_sym_scalar(self, device, scalar, dtype):
        sym = _SYM_SCALARS[scalar]

        def fn(x, t):
            return torch.fmod(x, sym(x, t)), torch.fmod(x, -sym(x, t))

        make_inputs = _fmod_inputs(device, dtype)
        target = torch.ops.aten.fmod.Scalar
        self._check_sym_scalar(device, target, fn, make_inputs=make_inputs)

    @config.patch(fx_graph_cache=False)
    @parametrize("dtype", [torch.float16, torch.float64, torch.uint8])
    def test_fmod_sym_scalar_other_dtypes(self, device, dtype):
        def fn(x, t):
            return torch.fmod(x, x.shape[0] - 3)

        make_inputs = _fmod_inputs(device, dtype)
        target = torch.ops.aten.fmod.Scalar
        self._check_sym_scalar(device, target, fn, make_inputs=make_inputs)

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    @config.patch(fx_graph_cache=False)
    def test_fmod_symbool_scalar(self, device):
        def fn(x, t):
            return torch.fmod(x, t.item() == 5)

        make_inputs = _fmod_inputs(device, torch.float32)
        target = torch.ops.aten.fmod.Scalar
        self._check_sym_scalar(device, target, fn, make_inputs=make_inputs)

    @config.patch(fx_graph_cache=False)
    @parametrize(
        "dtypes",
        [
            (torch.float32, torch.float32),
            (torch.int32, torch.int32),
            (torch.float32, torch.int32),
            (torch.int32, torch.int64),
        ],
    )
    def test_fmod_tensor_tensor(self, device, dtypes):
        def make_inputs(n):
            a = torch.arange(n * 3, device=device).view(n, 3) % 4 + 1
            return a.to(dtypes[0]), a.flip(1).to(dtypes[1])

        def fn(a, b):
            pairs = [(a, b), (b, a), (a[2:], b[:-2]), (a, b[:, :1]), (a, b[0, 0])]
            return [torch.fmod(x, y) for x, y in pairs]

        calls = self._check_symint_lowering(fn, make_inputs)
        self.assertIn(torch.ops.aten.fmod.Tensor, [t for t, _ in calls])

    @config.patch(fx_graph_cache=False)
    @parametrize("dtype", [torch.float32, torch.bfloat16, torch.int32])
    def test_fmod_constant_scalar(self, device, dtype):
        def make_inputs(n):
            return [(torch.arange(n * 3, device=device).view(n, 3) - 6).to(dtype)]

        def fn(x):
            return torch.fmod(x, 3), torch.fmod(x, -3), torch.fmod(x, 2.5)

        calls = self._check_symint_lowering(fn, make_inputs)
        self.assertIn(torch.ops.aten.fmod.Scalar, [t for t, _ in calls])

    @config.patch(fx_graph_cache=False)
    @parametrize("dtype", [torch.float32, torch.float64])
    def test_fmod_special_values(self, device, dtype):
        values = [-2.5, -0.0, 0.0, 1.0, 2.5]
        values += [float("inf"), float("-inf"), float("nan")]

        def make_inputs(n):
            x = torch.tensor(values, device=device, dtype=dtype)
            return x.expand(n, -1).clone(), x.view(-1, 1, 1).clone()

        def fn(x, y):
            outs = torch.fmod(x, y), torch.fmod(x, x.shape[0] - 4)
            # assertEqual treats -0.0 and 0.0 as equal, but not their reciprocals
            return outs, [1 / out for out in outs]

        target = torch.ops.aten.fmod.Scalar
        self._check_sym_scalar(device, target, fn, make_inputs=make_inputs)

    @config.patch(fx_graph_cache=False)
    def test_fmod_empty_tensor(self, device):
        def make_inputs(n):
            return [torch.zeros(n, 0, device=device)]

        def fn(x):
            return torch.fmod(x, x.shape[0] - 3)

        target = torch.ops.aten.fmod.Scalar
        self._check_sym_scalar(device, target, fn, make_inputs=make_inputs)

    @config.patch(fx_graph_cache=False)
    def test_fmod_zero_dim_tensor(self, device):
        def make_inputs(n):
            shape_source = torch.zeros(n, device=device)
            return torch.tensor(2.25, device=device), shape_source

        def fn(x, y):
            return torch.fmod(x, y.shape[0] - 3)

        target = torch.ops.aten.fmod.Scalar
        self._check_sym_scalar(device, target, fn, make_inputs=make_inputs)

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    @config.patch(fx_graph_cache=False)
    @parametrize("dtype", [torch.float32, torch.bfloat16, torch.int32, torch.int64])
    @parametrize("scalar", list(_SYM_SCALARS))
    def test_remainder_sym_scalar(self, device, scalar, dtype):
        sym = _SYM_SCALARS[scalar]

        def fn(x, t):
            return torch.remainder(x, sym(x, t)), torch.remainder(x, -sym(x, t))

        make_inputs = _fmod_inputs(device, dtype)
        target = torch.ops.aten.remainder.Scalar
        self._check_sym_scalar(device, target, fn, make_inputs=make_inputs)

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    @config.patch(fx_graph_cache=False)
    @parametrize("dtype", [torch.float32, torch.bfloat16, torch.int32, torch.int64])
    @parametrize("scalar", list(_SYM_SCALARS))
    def test_remainder_sym_scalar_first(self, device, scalar, dtype):
        sym = _SYM_SCALARS[scalar]

        def fn(x, t):
            return torch.remainder(sym(x, t), x), torch.remainder(-sym(x, t), x)

        make_inputs = _pow_inputs(device, dtype)
        target = torch.ops.aten.remainder.Scalar_Tensor
        self._check_sym_scalar(device, target, fn, make_inputs=make_inputs)

    @config.patch(fx_graph_cache=False)
    @parametrize(
        "dtypes",
        [
            (torch.float32, torch.float32),
            (torch.int32, torch.int32),
            (torch.float32, torch.int32),
            (torch.int32, torch.int64),
        ],
    )
    def test_remainder_tensor_tensor(self, device, dtypes):
        def make_inputs(n):
            a = torch.arange(n * 3, device=device).view(n, 3) % 4 + 1
            return a.to(dtypes[0]), -a.flip(1).to(dtypes[1])

        def fn(a, b):
            pairs = [(a, b), (b, a), (a[2:], b[:-2]), (a, b[:, :1]), (a, b[0, 0])]
            return [torch.remainder(x, y) for x, y in pairs]

        calls = self._check_symint_lowering(fn, make_inputs)
        self.assertIn(torch.ops.aten.remainder.Tensor, [t for t, _ in calls])

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    @config.patch(fx_graph_cache=False)
    @parametrize("dtype", [torch.float32, torch.bfloat16, torch.int32, torch.int64])
    @parametrize("scalar", list(_SYM_SCALARS))
    def test_pow_sym_exponent(self, device, scalar, dtype):
        sym = _SYM_SCALARS[scalar]

        def fn(x, t):
            return torch.pow(x, sym(x, t))

        make_inputs = _pow_inputs(device, dtype)
        target = torch.ops.aten.pow.Tensor_Scalar
        self._check_sym_scalar(device, target, fn, make_inputs=make_inputs)

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    @config.patch(fx_graph_cache=False)
    @parametrize("dtype", [torch.float32, torch.bfloat16, torch.int32, torch.int64])
    @parametrize("scalar", list(_SYM_SCALARS))
    def test_pow_sym_base(self, device, scalar, dtype):
        sym = _SYM_SCALARS[scalar]

        def fn(x, t):
            return torch.pow(sym(x, t), x)

        make_inputs = _pow_inputs(device, dtype)
        target = torch.ops.aten.pow.Scalar
        self._check_sym_scalar(device, target, fn, make_inputs=make_inputs)

    @config.patch(fx_graph_cache=False)
    def test_pow_negative_sym_exponent(self, device):
        def fn(x, t):
            return torch.pow(x, 3 - x.shape[0])

        make_inputs = _pow_inputs(device, torch.float32)
        target = torch.ops.aten.pow.Tensor_Scalar
        self._check_sym_scalar(device, target, fn, make_inputs=make_inputs)

    @config.patch(fx_graph_cache=False)
    def test_foreach_pow_sym_exponent(self, device):
        def fn(x, t):
            return torch._foreach_pow([x, x + 1], x.shape[0] - 3)

        self._check_symint_lowering(fn, _pow_inputs(device, torch.float32))

    @config.patch(fx_graph_cache=False)
    @parametrize(
        "dtypes",
        [
            (torch.float32, torch.float32),
            (torch.int64, torch.int64),
            (torch.float32, torch.int32),
            (torch.int32, torch.int64),
        ],
    )
    def test_pow_tensor_tensor(self, device, dtypes):
        def make_inputs(n):
            a = torch.arange(n * 3, device=device).view(n, 3) % 4 + 1
            return a.to(dtypes[0]), a.flip(1).to(dtypes[1])

        def fn(a, b):
            pairs = [(a, b), (b, a), (a[2:], b[:-2]), (a, b[:, :1]), (a, b[0, 0])]
            return [torch.pow(x, y) for x, y in pairs]

        calls = self._check_symint_lowering(fn, make_inputs)
        self.assertIn(torch.ops.aten.pow.Tensor_Tensor, [t for t, _ in calls])

    @config.patch(fx_graph_cache=False)
    @parametrize("dtype", [torch.float32, torch.bfloat16, torch.int64])
    def test_pow_constant_scalar(self, device, dtype):
        def fn(x, t):
            exponents = (0, 1, 3, 0.5, 2.0, 2.5)
            return [x**e for e in exponents], [b**x for b in (1, 2, 3)]

        calls = self._check_symint_lowering(fn, _pow_inputs(device, dtype))
        targets = [t for t, _ in calls]
        self.assertIn(torch.ops.aten.pow.Tensor_Scalar, targets)
        self.assertIn(torch.ops.aten.pow.Scalar, targets)

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    @config.patch(fx_graph_cache=False)
    @parametrize("dtype", [torch.float32, torch.bfloat16, torch.int64, torch.bool])
    @parametrize("scalar", [*_SYM_SCALARS, "symbool"])
    def test_full_sym_fill_value(self, device, scalar, dtype):
        def sym(x, t):
            if scalar == "symbool":
                return t.item() == 5
            return 2 * (_SYM_SCALARS[scalar](x, t) - 1)

        def make_inputs(n):
            x = torch.zeros(n, 3, device=device, dtype=dtype)
            return x, torch.tensor(5 if n == 7 else 1, device=device)

        def fn(x, t):
            value = sym(x, t)
            size = (x.shape[0] + 1, x.shape[1] * 2)
            full = torch.full(size, value, device=x.device, dtype=x.dtype)
            return full, torch.full_like(x, value), torch.fill(x, value)

        full_spy = unittest.mock.Mock(wraps=torch._inductor.lowering._full)
        with unittest.mock.patch.object(torch._inductor.lowering, "_full", full_spy):
            self._check_symint_lowering(fn, make_inputs)
        fill_values = [c.args[0] for c in full_spy.call_args_list]
        contains_symtype = torch._inductor.lowering._contains_symtype
        self.assertTrue(any(map(contains_symtype, fill_values)))
        for call in full_spy.call_args_list:
            self.assertFalse(contains_symtype(call.args[3]))

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    @config.patch(fx_graph_cache=False)
    @parametrize(
        "dtype,scalar",
        [
            *itertools.product((torch.float32, torch.bfloat16), _SYM_SCALARS),
            (torch.int64, "offset"),
            (torch.int64, "unbacked"),
        ],
    )
    def test_fill_inplace_sym_scalar(self, device, dtype, scalar):
        sym = _SYM_SCALARS[scalar]
        target = torch.ops.aten.fill_.Scalar

        # Functionalization turns fill_ into full, so put the fill_ back.
        def full_to_fill_(graph):
            (add,) = graph.find_nodes(
                op="call_function", target=torch.ops.aten.add.Tensor
            )
            (full,) = graph.find_nodes(
                op="call_function", target=torch.ops.aten.full.default
            )
            with graph.inserting_before(graph.output_node()):
                fill = graph.call_function(target, (add, full.args[1]))
            fill.meta.update(full.meta)
            full.replace_all_uses_with(fill)
            graph.erase_node(full)

        def fn(x, t):
            y = x + 1
            z = y * 2
            return y.fill_(sym(x, t)), z

        make_inputs = _pow_inputs(device, dtype)
        with config.patch(post_grad_custom_post_pass=full_to_fill_):
            self._check_sym_scalar(device, target, fn, make_inputs=make_inputs)

    @onlyCPU
    def test_arithmetic_constant_folding(self, device):
        def test(fn):
            cfn = self.compile_fn(fn)
            expect = fn(3)
            actual = cfn(3)
            self.assertEqual(expect, actual)

        def add(x):
            return x + torch.zeros(3)

        test(add)

        def mul(x):
            return x * torch.ones(3)

        test(mul)

        def div(x):
            return x / torch.ones(3)

        test(div)

    @onlyCPU
    def test_sub_constant_folding(self, device):
        def sub(x):
            return x - torch.zeros(3)

        cfn = self.compile_fn(sub)
        expect = sub(3)
        actual = cfn(3)
        self.assertEqual(expect, actual)

    def _check_comparison_ops(self, overload, operands, make_inputs):
        """Every op must lower through overload, with SymType args only for Scalar."""

        def fn(*inputs):
            pairs = operands(*inputs)
            ops = [getattr(torch, op) for op in _COMPARISON_OPS]
            return [op(a, b) for op in ops for a, b in pairs]

        calls = self._check_symint_lowering(fn, make_inputs)
        contains_symtype = torch._inductor.lowering._contains_symtype
        for op in _COMPARISON_OPS:
            target = getattr(getattr(torch.ops.aten, op), overload)
            op_args = [args[:2] for t, args in calls if t is target]
            self.assertGreater(len(op_args), 0, msg=op)
            has_symtype = any(map(contains_symtype, op_args))
            self.assertEqual(has_symtype, overload == "Scalar", msg=op)

    def _check_comparison_sym_scalar(self, device, sym, dtype):
        def make_inputs(n):
            x = torch.arange(n * 3, device=device, dtype=dtype).view(n, 3)
            return x, torch.tensor(10, device=device)

        def operands(x, t):
            return [(x, sym(x, t))]

        self._check_comparison_ops("Scalar", operands, make_inputs)

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    @config.patch(fx_graph_cache=False)
    @parametrize("dtype", [torch.float32, torch.bfloat16, torch.int32])
    @parametrize("scalar", list(_SYM_SCALARS))
    def test_comparison_sym_scalar(self, device, scalar, dtype):
        self._check_comparison_sym_scalar(device, _SYM_SCALARS[scalar], dtype)

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    @config.patch(fx_graph_cache=False)
    @parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_comparison_symbool_scalar(self, device, dtype):
        def sym(x, t):
            return t.item() == 10

        self._check_comparison_sym_scalar(device, sym, dtype)

    @config.patch(fx_graph_cache=False)
    @parametrize("dtype", [torch.bfloat16, torch.float16])
    @parametrize(
        "sym",
        [
            subtest(lambda n: n / 3, name="symfloat"),
            subtest(lambda n: n * 1000 + 1, name="symint"),
        ],
    )
    def test_comparison_sym_scalar_rounds_to_tensor_dtype(self, device, sym, dtype):
        def make_inputs(n):
            return (torch.full((n, 3), sym(n), device=device, dtype=dtype),)

        def operands(x):
            return [(x, sym(x.shape[0]))]

        self._check_comparison_ops("Scalar", operands, make_inputs)

    @config.patch(fx_graph_cache=False)
    @parametrize("dtype", [torch.bfloat16, torch.float16])
    def test_remainder_sym_scalar_rounds_to_tensor_dtype(self, device, dtype):
        def fn(x):
            return torch.remainder(x, x.shape[0] / 3)

        x = torch.full((4, 3), 4 / 3, device=device, dtype=dtype)
        cfn = torch.compile(fn, dynamic=True, fullgraph=True)
        self.assertEqual(cfn(x), fn(x))

    def _check_comparison_tensor_tensor(self, device, dtypes, operands):
        def make_inputs(n):
            a = torch.arange(n * 3, device=device).view(n, 3)
            return a.to(dtypes[0]), a.flip(1).to(dtypes[1])

        self._check_comparison_ops("Tensor", operands, make_inputs)

    @config.patch(fx_graph_cache=False)
    @parametrize(
        "dtypes",
        [
            (torch.float32, torch.float32),
            (torch.int32, torch.int32),
            (torch.float32, torch.int32),
            (torch.int32, torch.int64),
        ],
    )
    def test_comparison_tensor_tensor(self, device, dtypes):
        self._check_comparison_tensor_tensor(device, dtypes, lambda a, b: [(a, b)])

    @config.patch(fx_graph_cache=False)
    def test_comparison_broadcast(self, device):
        def operands(a, b):
            return [(a[2:], b[:-2]), (a, b[:, :1]), (a[0], b)]

        dtypes = (torch.float32, torch.float32)
        self._check_comparison_tensor_tensor(device, dtypes, operands)

    def test_full_symbolic_value(self, device):
        def fn(a):
            return torch.full((3,), a), torch.full((3,), torch.sym_float(a))

        cfn = self.compile_fn(fn)
        expect = fn(5)
        actual = cfn(5)
        self.assertEqual(expect, actual)

    def test_interpolate_ceil_eq(self, device):
        ceiling = math.ceil
        IntTrueDiv = operator.truediv

        def fn(t):
            s0, s2, s3 = t.size()
            x = torch.zeros(
                (
                    s0,
                    2048,
                    ceiling(IntTrueDiv(2 * ((s2 - 1) // 8) + 2, 1)),
                    ceiling(IntTrueDiv(2 * ((s3 - 1) // 8) + 2, 1)),
                ),
                dtype=torch.bfloat16,
            )
            return torch.nn.functional.interpolate(
                x,
                scale_factor=2,
                mode="nearest",
            )

        cfn = self.compile_fn(fn)
        arg = torch.randn(4, 16, 18)
        expect = fn(arg)
        actual = cfn(arg)
        self.assertEqual(expect, actual)

    def test_full_recompiles(self, device):
        def fn(x):
            _, L = x.shape
            return torch.full((L, L), torch.finfo(torch.float16).min, device=device)

        cfn = self.compile_fn(fn)

        import functools

        input_fn = functools.partial(torch.randint, 10, 1000, device=device)

        cfn(input_fn((2, 3)))
        cfn(input_fn((2, 4)))  # expect don't recompile here

        # check compiled times of frame 0
        from torch._dynamo.convert_frame import FRAME_COMPILE_COUNTER

        self.assertEqual(FRAME_COMPILE_COUNTER[0], 1)

    @parametrize("ndim", [1, 2, 3])
    def test_conv_backward_no_recompile(self, device, ndim):
        conv = getattr(torch.nn.functional, f"conv{ndim}d")
        weight = torch.randn(16, 1, *[3] * ndim, device=device, requires_grad=True)

        def fn(x):
            return conv(x, weight, padding=2, groups=16)

        cnt = CompileCounterWithBackend("inductor")
        cfn = torch.compile(fn, backend=cnt, dynamic=True)
        for b, s in [(2, 6), (3, 7), (4, 9)]:
            x = torch.randn(b, 16, *[s] * ndim, device=device, requires_grad=True)
            x_ref = x.detach().clone().requires_grad_()

            cfn(x).sum().backward()
            fn(x_ref).sum().backward()

            self.assertEqual(x.grad, x_ref.grad)

        self.assertEqual(cnt.frame_count, 1)

    @parametrize(
        "op",
        [
            math.sqrt,
            math.sin,
            math.cos,
            math.cosh,
            math.sin,
            math.sinh,
            math.tan,
            math.tanh,
            math.asin,
            math.acos,
            math.atan,
        ],
    )
    def test_math_ops(self, device, op):
        def func(x, fn, a):
            return x + fn(a)

        cfunc = self.compile_fn(func, fullgraph=True)
        x = torch.rand(10, device=device)
        a = -1 if op in (math.asin, math.acos) else 12
        expected = func(x, op, a)
        output = cfunc(x, op, a)
        self.assertEqual(output, expected)

    @serialTest()
    def test_wrapper_codegen_statically_known_int_or_none(self, device):
        torch._dynamo.reset()

        _x = torch.randn([5, 3, 3])
        torch._dynamo.maybe_mark_dynamic(_x, 0)

        # Simple functions introducing constraints on x.shape[0]
        def fn_1(x):
            # no constraint
            return x.sin()

        def fn_2(x):
            # constrain in two directions
            if x.shape[0] > 5:
                return x.cos()
            if x.shape[0] < 5:
                return x * 2
            # x.shape[0] == 5 at this point
            return x.sin()

        def fn_3(x):
            # equality constraint, which matches example shape
            if x.size(0) == 5:
                return x.sin()
            else:
                return x.cos()

        call_count = 0

        def _test_wrapper_codegen_statically_known_int_or_none_in_context():
            nonlocal call_count
            call_count += 1
            graph = V.graph
            input_layouts = [
                inp.layout
                for inp in graph.graph_inputs.values()
                if hasattr(inp, "layout")
            ]
            batch_dim = input_layouts[0].size[0]
            if call_count == 1:
                # testing fn_1
                if (
                    PythonWrapperCodegen.statically_known_int_or_none(batch_dim)
                    is not None
                ):
                    raise AssertionError("Should not be statically known on first call")
            elif call_count == 2:
                # testing fn_2
                if PythonWrapperCodegen.statically_known_int_or_none(batch_dim) != 5:
                    raise AssertionError(
                        "Should be limited to exactly 5 on second call due to multiple constraints"
                    )
            elif call_count == 2:
                # testing fn_3
                if PythonWrapperCodegen.statically_known_int_or_none(batch_dim) != 5:
                    raise AssertionError("Should be exactly 5 on third call")

        class TestWrapperCodegen(PythonWrapperCodegen):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)

            def generate(self, is_inference, *args, **kwargs):
                _test_wrapper_codegen_statically_known_int_or_none_in_context()
                return super().generate(is_inference, *args, **kwargs)

        with patch_inductor_backend("cpu", python_wrapper_codegen=TestWrapperCodegen):
            # Compile each of the functions above, with an example input
            # that has 5 in the first dimension, but is marked as dynamic

            torch.compile(backend="inductor", dynamic=None)(fn_1)(_x)
            torch.compile(backend="inductor", dynamic=None)(fn_2)(_x)
            torch.compile(backend="inductor", dynamic=None)(fn_3)(_x)

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    def test_item_unbacked_stride_nobreak(self, device):
        @torch.compile(fullgraph=True, dynamic=True)
        def f(x):
            a = x.item()
            torch._check(a >= 1)
            torch._check(a <= 10)
            return torch.ones(a, a)

        f(torch.tensor([5], device=device))

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    def test_symint_sum_list(self, device):
        @torch.compile()
        def f(xt):
            xs = xt.tolist()
            y = sum(xs)
            return torch.zeros(y, device=device)

        f(torch.tensor([5] * 320))

    def test_mark_unbacked_slice(self, device):
        @torch.compile(backend="inductor", mode="reduce-overhead", fullgraph=True)
        def f(x):
            return x.sum()

        x = torch.empty_strided((1, 4), (5, 1), device=device)
        torch._dynamo.decorators.mark_unbacked(x, 0)
        f(x)

    def test_adaptive_avg_pool2d_backward_dynamic_shapes(self, device):
        def fn(grad_output, x):
            return torch.ops.aten._adaptive_avg_pool2d_backward(grad_output, x)

        counter = CompileCounterWithBackend("inductor")
        compiled = torch.compile(fn, backend=counter, fullgraph=True, dynamic=True)
        grad_output = torch.randn(2, 3, 5, 4, device=device)
        # Heights 7 and 8 share the overlap bound; height 3 needs another tap.
        for height, expected_frames in ((7, 1), (8, 1), (3, 2)):
            x = torch.randn(2, 3, height, 9, device=device)
            self.assertEqual(compiled(grad_output, x), fn(grad_output, x))
            self.assertEqual(counter.frame_count, expected_frames)

    @torch._dynamo.config.patch(specialize_float=False, capture_scalar_outputs=True)
    def test_unspecialized_float_operations(self, device):
        operations = {
            "multiply": operator.mul,
            "add": operator.add,
            "subtract": operator.sub,
            "divide": operator.truediv,
        }

        for i, (name, op) in enumerate(operations.items()):
            with self.subTest(operation=name):

                def fn(x, y):
                    return op(x, y)

                cnt = CompileCounterWithBackend("inductor")
                fn_opt = torch.compile(fn, backend=cnt)

                x = torch.arange(3)
                self.assertEqual(fn(x, 2.0), fn_opt(x, 2.0))
                self.assertEqual(fn(x, 3.0), fn_opt(x, 3.0))
                self.assertEqual(fn(x, 4.0), fn_opt(x, 4.0))
                if i == 0:
                    # Automatic dynamic state persists across
                    # compiles so only the first compile
                    # goes through the automatic dynamic step.
                    self.assertEqual(cnt.frame_count, 2)
                else:
                    self.assertEqual(cnt.frame_count, 1)

    @torch._dynamo.config.patch(specialize_float=False)
    def test_unspecialized_float_fallback_specialization(self, device):
        def fn(x, y, z):
            return (
                torch.tensor(z),
                torch.exp(torch.tensor(z)) * (x * y),
                x.size(0),
                math.sqrt(x.size(0)),
                math.floor(math.sqrt(x.size(0))),
                math.floor(math.sqrt(x.numel())),
                math.floor(math.sqrt(x.dim())),
                math.floor(math.sqrt(z)),
            )

        cnt = CompileCounterWithBackend("inductor")
        fn_opt = torch.compile(fn, backend=cnt)
        x = torch.arange(3)
        z = 1.3

        self.assertEqual(fn(x, 2.0, z), fn_opt(x, 2.0, z))
        self.assertEqual(fn(x, 3.0, z), fn_opt(x, 3.0, z))
        self.assertEqual(fn(x, 4.0, z), fn_opt(x, 4.0, z))
        # Automatic dynamic float arguments
        self.assertEqual(cnt.frame_count, 2)

    @torch._dynamo.config.patch(specialize_float=False)
    def test_unspecialized_float_softshrink(self, device):
        # This test is particularly interesting since it exercises
        # both standard operator replacements ie. torch.ops.aten.mul.Tensor
        # as well as comparison replacements ie. torch.ops.aten.ge.Scalar
        def fn(x, y):
            return torch._C._nn.softshrink(x, lambd=y)

        cnt = CompileCounterWithBackend("inductor")
        fn_opt = torch.compile(fn, backend=cnt)
        x = torch.randn(5, 5)

        print(fn(x, 2.0), fn_opt(x, 2.0))

        self.assertEqual(fn(x, 2.0), fn_opt(x, 2.0))
        self.assertEqual(fn(x, 3.0), fn_opt(x, 3.0))
        self.assertEqual(fn(x, 4.0), fn_opt(x, 4.0))
        self.assertEqual(cnt.frame_count, 2)

    @onlyAccelerator
    @skipPRIVATEUSE1
    def test_dynamic_rblock_bounds(self, device):
        class ForcePersistent(InductorChoices):
            @staticmethod
            def should_use_cooperative_reduction(*args, **kwargs) -> bool:
                return False

            @staticmethod
            def should_use_persistent_reduction(*args, **kwargs) -> bool:
                return True

        def fn(x):
            return x.sum()

        x = torch.rand([31], device=device)

        with V.set_choices_handler(ForcePersistent()):
            torch._dynamo.mark_dynamic(x, 0, min=1, max=62)
            fn_c = torch.compile(fn)
            actual, source_codes = run_and_get_code(fn_c, x)
            self.assertEqual(fn(x), actual)
            FileCheck().check("R0_BLOCK: tl.constexpr = 64").run(source_codes[0])
            torch._dynamo.reset()

            torch._dynamo.mark_dynamic(x, 2, min=1, max=64)
            fn_c = torch.compile(fn)
            actual, source_codes = run_and_get_code(fn_c, x)
            self.assertEqual(fn(x), actual)
            FileCheck().check("R0_BLOCK: tl.constexpr = 64").run(source_codes[0])

    @onlyAccelerator
    @skipPRIVATEUSE1
    def test_non_persistent_dynamic_rblock(self, device):
        def reduce_bounded(x, y):
            """Reduce over a dimension with bounded size."""
            # x shape: [batch, features, reduction_dim]
            # reduction_dim is dynamic but bounded to max 128
            assert x.shape[2] <= 64, f"Reduction dim {x.shape[2]} exceeds max 128"  # noqa: S101

            # Perform reduction (sum) over the last dimension
            result = torch.sum(x * y, dim=2)
            return result

        # Create tensors where reduction dimension is 6 (but could be up to 128)
        batch = 256
        features = 5536
        reduction_dim = 6  # Actual size is small

        x = torch.randn(reduction_dim, batch, features, device=device).permute(1, 2, 0)
        y = torch.randn(reduction_dim, batch, features, device=device).permute(1, 2, 0)

        torch._dynamo.mark_dynamic(x, 2, min=6, max=64)
        torch._dynamo.mark_dynamic(y, 2, min=6, max=64)

        compiled_fn = torch.compile(reduce_bounded)
        result, source_codes = run_and_get_code(compiled_fn, x, y)

        FileCheck().check_not("@triton_heuristics.persistent").run(source_codes[0])
        expected = reduce_bounded(x, y)

        if not torch.allclose(result, expected, atol=1e-3, rtol=1e-3):
            raise AssertionError

    def test_unspecialized_float_dynamic(self, device):
        def fn(x, y):
            return x * y

        cnt = CompileCounterWithBackend("inductor")
        fn_opt = torch.compile(fn, dynamic=True, backend=cnt)
        x = torch.randn(5, 5)

        self.assertEqual(fn(x, 2.0), fn_opt(x, 2.0))
        self.assertEqual(fn(x, 3.0), fn_opt(x, 3.0))
        self.assertEqual(fn(x, 4.0), fn_opt(x, 4.0))
        self.assertEqual(cnt.frame_count, 1)

    @torch._dynamo.config.patch(specialize_float=False)
    def test_unspecialized_float_fallback_symint_specialization(self, device):
        def fn(x, y):
            return math.floor(x**2) * y

        cnt = CompileCounterWithBackend("inductor")
        fn_opt = torch.compile(fn, backend=cnt)
        y = torch.arange(3)

        self.assertEqual(fn(2.0, y), fn_opt(2.0, y))
        self.assertEqual(fn(3.0, y), fn_opt(3.0, y))
        self.assertEqual(fn(4.0, y), fn_opt(4.0, y))
        # N + 1 for automatic dynamic float arguments
        self.assertEqual(cnt.frame_count, 4)

    @skipIfRocm(msg="sort kernel exceeds the inductor compile-worker timeout")
    def test_sort_dynamic_shape_with_check(self, device):
        if device == "cpu":

            def check_count(n):
                self.assertEqual(metrics.generated_kernel_count, 0)

        else:

            def check_count(n):
                self.assertEqual(metrics.generated_kernel_count, n)

        # Test dynamic shapes with statically known small enough to generate
        # persistent sort kernel
        def fn(a, descending):
            torch._check(a.shape[-1] <= 256)
            return a.sort(dim=-1, stable=True, descending=descending)

        inp = torch.rand(10, 128, dtype=torch.float32, device=device)
        inp[:, 10:20] = 1.0
        inp[:, 30:40] = 1.0
        metrics.reset()

        opt_fn = torch.compile(fn, dynamic=True)
        expect = fn(inp, False)
        actual = opt_fn(inp, False)
        self.assertEqual(actual, expect)
        check_count(1)

        expect = fn(inp, True)
        actual = opt_fn(inp, True)
        self.assertEqual(actual, expect)
        check_count(2)

        # Non-power of two
        inp[:, :120]

        expect = fn(inp, False)
        actual = opt_fn(inp, False)
        self.assertEqual(actual, expect)
        check_count(2)  # Reused existing kernel

        expect = fn(inp, True)
        actual = opt_fn(inp, True)
        self.assertEqual(actual, expect)
        check_count(2)  # Reused existing kernel

    def test_coalescing_analysis_sympy_is_constant(self, device):
        # Regression test for issue where sympy's is_constant() would trigger
        # numerical evaluation that caused assertion errors in our custom Mod function
        def fn(arg0, arg1, arg2, arg3, arg4, arg5, arg6):
            t3 = torch.nn.functional.scaled_dot_product_attention(arg0, arg1, arg2)
            t4 = t3.min(dim=3).values
            t6 = arg3.var(dim=0)
            t7 = t6.reshape((29, 50, 32))
            t10 = arg5.clone()
            t10.zero_()
            t11 = t10.transpose(0, 2)
            t12 = torch.pow(torch.pow(t4, arg4), t11)
            t15 = torch.nn.functional.layer_norm(arg6, (32,))
            t16 = t12 / t15
            t17 = ((((t4) - t7) - t16) - t11) - t16
            return t17

        arg0 = torch.rand([29, 50, 32, 5], dtype=torch.float16, device=device)
        arg1 = torch.rand([29, 50, 32, 5], dtype=torch.float16, device=device)
        arg2 = torch.rand([29, 50, 32, 5], dtype=torch.float16, device=device)
        arg3 = torch.rand([3, 10, 4640], dtype=torch.float16, device=device)
        arg4 = torch.rand([29, 50, 32], dtype=torch.float16, device=device)
        arg5 = torch.rand([32, 50, 29], dtype=torch.float16, device=device)
        arg6 = torch.rand([29, 50, 32], dtype=torch.float16, device=device)

        compiled_fn = torch.compile(fn, fullgraph=True, dynamic=True)
        expected = fn(arg0, arg1, arg2, arg3, arg4, arg5, arg6)
        actual = compiled_fn(arg0, arg1, arg2, arg3, arg4, arg5, arg6)
        self.assertEqual(actual, expected, atol=1e-2, rtol=1e-2)

    @onlyAccelerator
    @skipPRIVATEUSE1
    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    @torch._dynamo.config.patch(capture_dynamic_output_shape_ops=True)
    def test_sympy_infinity_bounds_in_persistent_reduction(self, device):
        """
        Regression test for sympy Infinity bounds handling in should_use_persistent_reduction.

        When bound_sympy() returns infinity bounds for dynamic reduction dimensions,
        the inductor compiler should handle them correctly without attempting to
        convert infinity to an integer.

        Previously this would fail with: AttributeError: 'Infinity' object has no attribute '_mpf_'
        """

        def fn(arg0, arg2, arg3):
            t0 = arg0
            t2 = torch.nn.functional.layer_norm(t0, (1024, 10))
            t3 = arg2
            t4 = t3.contiguous().view((67, 1024, 5))
            t5 = torch.nn.functional.conv1d(t2, t4, stride=1, padding=0)
            t6 = arg3
            t7 = torch.sqrt(t6)
            t14 = torch.nn.functional.group_norm(t7, 1)
            t15 = (((t5) - t14) - t5) - t5
            return t15

        arg0 = torch.rand(
            [65, 1024, 10], dtype=torch.float32, device=device, requires_grad=True
        )
        arg2 = torch.rand(
            [134, 4, 640], dtype=torch.float32, device=device, requires_grad=True
        )
        arg3 = torch.rand(
            [65, 67, 6], dtype=torch.bfloat16, device=device, requires_grad=True
        )

        compiled_fn = torch.compile(fn, fullgraph=True, dynamic=True)
        out_compiled = compiled_fn(arg0, arg2, arg3)
        # Test backward pass as well - this is where the bug manifested
        out_compiled.sum().backward()

    @torch._dynamo.config.patch(capture_dynamic_output_shape_ops=True)
    def test_combinations_dynamic(self, device):
        def f(x):
            return torch.combinations(x, r=2)

        compiled_f = torch.compile(f, fullgraph=True, dynamic=True)
        for n in [3, 5, 7]:
            x = torch.randn(n)
            expected = f(x)
            actual = compiled_f(x)
            self.assertEqual(actual, expected)

    @parametrize("cpp_wrapper", (False, True))
    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    def test_full_symbolic_fill_respects_dtype(self, device, cpp_wrapper):
        def f(x):
            return torch.full((2,), x.item(), dtype=torch.bool, device=device).sum()

        x = torch.tensor(3, device=device)
        with torch._inductor.config.patch(cpp_wrapper=cpp_wrapper):
            self.assertEqual(torch.compile(f, fullgraph=True)(x), f(x))

    @parametrize("cpp_wrapper", (False, True))
    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    def test_full_symbolic_fill_overflow(self, device, cpp_wrapper):
        def f(x):
            return torch.full((2,), x.item(), dtype=torch.int8, device=device)

        with torch._inductor.config.patch(cpp_wrapper=cpp_wrapper):
            compiled_f = torch.compile(f, fullgraph=True)
            valid = torch.tensor(127, device=device)
            self.assertEqual(compiled_f(valid), f(valid))

            invalid = torch.tensor(300, device=device)
            overflow_error = r"without overflow|u\d+ <= 127"
            with self.assertRaisesRegex(RuntimeError, overflow_error):
                f(invalid)
            with self.assertRaisesRegex(RuntimeError, overflow_error):
                compiled_f(invalid)


instantiate_device_type_tests(TestInductorDynamic, globals(), allow_xpu=True)
_copy_collection_device("TestInductorDynamic")

if __name__ == "__main__":
    from torch._inductor.test_case import run_tests

    # Slow on ASAN after https://github.com/pytorch/pytorch/pull/94068
    if (RUN_CPU or HAS_GPU or HAS_MPS) and not TEST_WITH_ASAN:
        run_tests(needs="filelock")
