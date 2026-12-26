# Owner(s): ["module: dynamo"]
import contextlib
import itertools
import math
import random
import subprocess
import sys
import time
import unittest
import warnings
from unittest import mock

import numpy as np

import torch
import torch._dynamo.test_case
import torch._dynamo.testing
import torch._functorch.config as functorch_config
import torch._inductor.config as inductor_config
import torch.nn.functional as F
from torch._dynamo.comptime import comptime
from torch._dynamo.testing import CompileCounter, CompileCounterWithBackend, same
from torch._dynamo.variables.functions import _TIME_FUNCTION_NAMES
from torch._inductor.utils import fresh_cache
from torch.testing._internal.common_device_type import (
    Capability,
    instantiate_device_type_tests,
    onlyAccelerator,
    requires_capabilities,
)
from torch.testing._internal.common_utils import (
    decorateIf,
    HardwareClassification,
    instantiate_parametrized_tests,
    IS_FBCODE,
    parametrize,
    set_default_dtype,
    skipIfWindows,
    TEST_WITH_ROCM,
)
from torch.testing._internal.logging_utils import logs_to_string
from torch.utils._triton import has_triton_for_device


# The intention of this test file is you should put test cases specifically
# for assume_static_by_default=False, aka you want to YOLO make everything as
# dynamic as possible.  If you want to test the more normal situation where
# you assume static by default, put it in a regular test file and
# test_dynamic_shapes will cover both the YOLO and non-YOLO cases.

_EXPECTED_TIME_FUNCTION_NAMES = (
    "clock_gettime",
    "clock_gettime_ns",
    "monotonic",
    "monotonic_ns",
    "perf_counter",
    "perf_counter_ns",
    "process_time",
    "process_time_ns",
    "thread_time",
    "thread_time_ns",
    "time",
    "time_ns",
)

_TIME_FUNCTION_TEST_CASES = tuple(
    (
        name,
        (time.CLOCK_MONOTONIC,) if name.startswith("clock_gettime") else (),
    )
    for name in _EXPECTED_TIME_FUNCTION_NAMES
    if hasattr(time, name)
)


UNSPEC_CONFIG = {"assume_static_by_default": False}


@torch._dynamo.config.patch(**UNSPEC_CONFIG)
@instantiate_parametrized_tests
class UnspecTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_time_function_names(self):
        self.assertEqual(_TIME_FUNCTION_NAMES, _EXPECTED_TIME_FUNCTION_NAMES)

    def test_numpy_correctness(self):
        def fn(x, y, z):
            xy = [x + y, y, False]
            np_x = x.numpy()
            np_y = y.numpy()
            return {
                "x": x,
                "z": z,
                "a": np_y.sum(),
                "b": xy,
                "c": np_y[0][0] / 68,
                "d": np_x.sum(),
                "e": np_x + np_y,
            }, x + np_y.sum() + z

        x = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float64)
        y = torch.ones([2, 2], dtype=torch.int64)
        z = np.int64(12)
        res1 = fn(x, y, z)
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts)
        res2 = opt_fn(x, y, z)
        self.assertEqual(res1, res2)

    def test_no_recompilations(self):
        # no recompilations if passing on different numpy int values
        def fn(x, y):
            return {"a": x + 1, "b": y / 2}

        x = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float64)
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts)
        for i in range(10):
            opt_fn(x, np.int64(i))
        self.assertEqual(cnts.frame_count, 1)
        self.assertEqual(cnts.op_count, 2)

    @unittest.expectedFailure  # array scalars decay to 0D arrays
    def test_builtin_max_min(self):
        # test unspecialized primitive max/min
        def fn(x, y, z):
            return z + 1, max(x, y), min(x - 4, y)

        x = np.int64(12)
        y = 10
        z = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float64)
        res1 = fn(x, y, z)
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts)
        res2 = opt_fn(x, y, z)
        self.assertTrue(same(res1, res2, relax_numpy_equality=True))

    def test_feed_random_values_into_graph_only(self):
        def fn(shape):
            torch.manual_seed(123)
            x = torch.randn(shape) * random.randint(30, 100)
            return x

        shape = [2, 3]
        random.seed(1)
        res1 = fn(shape)
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts)
        # Especially for internal: before resetting the seed, first shake out any rng
        # calls that occur on compile, e.g., as a result of some module initializations.
        opt_fn(shape)
        random.seed(1)
        res2 = opt_fn(shape)

        self.assertTrue(same(res1, res2))

    def test_random_values_with_graph_break(self):
        def fn(x):
            r1 = random.random()
            y = x + random.uniform(10, 20)
            y.sum().item()
            r2 = random.randint(2, 18)  # no graph output in this frame
            y.sum().item()
            return y + r1, r2

        x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        random.seed(1)
        res1 = fn(x)
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts)
        # Especially for internal: before resetting the seed, first shake out any rng
        # calls that occur on compile, e.g., as a result of some module initializations.
        opt_fn(x)
        random.seed(1)
        res2 = opt_fn(x)
        self.assertTrue(same(res1, res2))

    def test_random_seed_takes_effect_on_first_call(self):
        # An in-function random.seed() must be visible to a scalar draw
        # traced right after it, including on the very first (compiling)
        # call - unlike test_feed_random_values_into_graph_only and
        # test_random_values_with_graph_break above, this deliberately does
        # NOT "shake out" the compile before comparing, since that's exactly
        # the call this is testing.
        def fn(x):
            random.seed(0)
            return x + random.random(), random.random(), random.randint(0, 100)

        x = torch.zeros(1)
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts)
        for _ in range(3):
            res1 = fn(x)
            eager_state = random.getstate()
            res2 = opt_fn(x)
            compiled_state = random.getstate()
            self.assertEqual(res1, res2)
            self.assertEqual(eager_state, compiled_state)
        self.assertEqual(cnts.frame_count, 1)

    # Really annoying intersection of specialization and RandomValueSource
    # If we get a RandomValueSource with a single element tensor, we should return a ConstantVariable like other
    # unspects... but if we do, we break the bytecode assumptions and guards will not work as we will be referring
    # to a name from a source that is not there. If we call .item() and take the wrapped_value out, where we do
    # wrapped_value = wrapped_value.item() where we send unspec down to wrap_fx_proxy, this test passes and then
    # some models fail on missing codegen.tx.output.random_values_var. If we let the tensor value go into wrap as
    # it is, this test fails.
    # The real solution here is to rewrite RandomValueSource and all the codegen it does from the ground up.
    def test_multiple_consecutive_random_calls_before_graph(self):
        def fn(x):
            dim1 = random.randrange(start=0, stop=5)
            dim2 = random.randrange(start=0, stop=5)
            dim3 = random.randrange(start=0, stop=5)
            y = torch.rand(dim1, dim2, dim3)
            return x + 2, y

        x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        random.seed(1)
        res1 = fn(x)
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts)
        # Especially for internal: before resetting the seed, first shake out any rng
        # calls that occur on compile, e.g., as a result of some module initializations.
        opt_fn(x)
        random.seed(1)
        res2 = opt_fn(x)
        self.assertTrue(same(res1, res2))

    def test_compiled_random_calls_are_random(self):
        # For compiled functions with random calls,
        # it should return different values for every iteration.
        # https://github.com/pytorch/pytorch/issues/95425
        @torch.compile(backend="eager", fullgraph=True)
        def fn(x):
            return (x + 1) * random.uniform(0, 1)

        res = []
        for _ in range(5):
            res.append(fn(torch.ones(2)))
        for i in range(1, 5):
            self.assertFalse(same(res[i - 1], res[i]))

    def test_module_random_random_fullgraph(self):
        # random.random is a C builtin method bound to the module-global
        # Random instance (unlike randint/randrange/uniform, which are Python
        # methods); it must still route through the RandomValueSource path
        # rather than graph-breaking on a skipped builtin.
        @torch.compile(backend="eager", fullgraph=True)
        def fn(x):
            return (x + 1) * random.random()

        res = []
        for _ in range(5):
            res.append(fn(torch.ones(2)))
        for i in range(1, 5):
            self.assertFalse(same(res[i - 1], res[i]))

    @parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
    def test_random_float_draws_inductor(self, dtype):
        # Float draws reach the graph as float64 tensors, so the graph input must
        # be traced as float64 too; otherwise Inductor reads them as float32.
        # The products stay separate: summed, Inductor rounds once where eager
        # rounds per op, which costs low-precision dtypes their tolerance.
        def fn(x, rng):
            return x * rng.random(), x * rng.uniform(0, 1), x * random.random()

        x = torch.arange(4.0, dtype=dtype)
        random.seed(0)
        expected = fn(x, random.Random(0))
        opt_fn = torch.compile(fn, backend="inductor", fullgraph=True)
        # Compiling can draw from the global RNG (e.g. internal module
        # initializations), so compile before reseeding.
        opt_fn(x, random.Random(0))
        random.seed(0)
        self.assertEqual(opt_fn(x, random.Random(0)), expected)

    def test_numpy_scalar_inputs_inductor(self):
        def fn(x, a, b):
            return x * a + x * b

        x = torch.arange(4.0)
        a, b = np.float32(0.5), np.float64(0.25)
        opt_fn = torch.compile(fn, backend="inductor", fullgraph=True)
        self.assertEqual(opt_fn(x, a, b), fn(x, a, b))

    # The draw is a 0-dim float64 tensor in the graph, so it promotes an integer
    # tensor to float64, while eager treats it as a Python float (float32).
    @unittest.expectedFailure
    def test_random_float_draw_integer_tensor_dtype(self):
        def fn(x, rng):
            return x * rng.random()

        x = torch.arange(4)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt_fn(x, random.Random(0)), fn(x, random.Random(0)))

    @parametrize("clock_name,clock_args", _TIME_FUNCTION_TEST_CASES)
    def test_time_function_unused_no_warning(self, clock_name, clock_args):
        torch._dynamo.reset()
        clock_fn = getattr(time, clock_name)

        def fn():
            clock_fn(*clock_args)

        opt_fn = torch.compile(fn, backend="eager")
        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always")
            self.assertIsNone(opt_fn())

        self.assertFalse(
            any(
                f"time.{clock_name}" in str(warning.message)
                for warning in caught_warnings
            )
        )

    def test_time_functions_preserve_call_order(self):
        # Guard against hoisting clock reads into pregraph runtime inputs.
        graph_times = []

        def backend(gm, _):
            def run(*args):
                graph_times.append(time.perf_counter())
                return gm(*args)

            return run

        def fn(x):
            before = time.perf_counter()
            y = x + 1
            after = time.perf_counter()
            return y, before, after

        opt_fn = torch.compile(fn, backend=backend)
        x = torch.zeros(())

        opt_fn(x)
        graph_times.clear()
        result, before, after = opt_fn(x)

        self.assertEqual(result, x + 1)
        self.assertEqual(len(graph_times), 1)
        self.assertLessEqual(before, graph_times[0])
        self.assertLessEqual(graph_times[0], after)

    def test_time_time_does_not_bypass_disable(self):
        # A disabled monkey patch should retain the usual disable graph break.
        @torch.compiler.disable
        def disabled_time():
            return 0.0

        with mock.patch.object(time, "time", disabled_time):
            with self.assertRaisesRegex(
                torch._dynamo.exc.Unsupported,
                "Skip calling `torch.compiler.disable\\(\\)`d function",
            ):
                torch.compile(lambda: time.time(), backend="eager", fullgraph=True)()

    @unittest.skipIf(IS_FBCODE, "Subprocess spawning doesn't work in fbcode")
    def test_time_function_patch_before_dynamo_import(self):
        script = r"""
import importlib
import os
import sys
import time

import numpy
import torch

if "torch._dynamo.variables.functions" in sys.modules:
    raise AssertionError("Dynamo functions imported before the time patch")

original_process_time = time.process_time
original_perf_counter = time.perf_counter


class UnhashableClock:
    __hash__ = None

    def __call__(self):
        return original_perf_counter()


time.process_time = os.getpid
time.perf_counter = UnhashableClock()
try:
    importlib.import_module("torch._dynamo.variables.functions")
finally:
    time.perf_counter = original_perf_counter

try:
    torch.compile(lambda: time.process_time(), backend="eager", fullgraph=True)()
except torch._dynamo.exc.Unsupported as exc:
    if "Attempted to call function marked as skipped" not in str(exc):
        raise
else:
    raise AssertionError("The monkey-patched time.process_time was treated as a clock")

time.process_time = original_process_time
torch._dynamo.reset()
try:
    torch.compile(lambda: time.process_time(), backend="eager", fullgraph=True)()
except torch._dynamo.exc.Unsupported as exc:
    if "Call to a time function" not in str(exc):
        raise
else:
    raise AssertionError("The restored time.process_time was not treated as a clock")
"""
        result = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True
        )
        self.assertEqual(
            result.returncode,
            0,
            msg=lambda msg: f"{msg}\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}",
        )

    def test_random_call_with_while_loop(self):
        def fn(x):
            dim1 = random.randrange(start=0, stop=3)
            dim2 = dim1
            while dim1 == dim2:
                dim2 = random.randrange(start=0, stop=3)
            return x * 2

        x = torch.randn(4)
        random.seed(1)
        res1 = fn(x)
        opt_fn = torch.compile(fn, backend="eager")
        # Especially for internal: before resetting the seed, first shake out any rng
        # calls that occur on compile, e.g., as a result of some module initializations.
        opt_fn(x)
        random.seed(1)
        res2 = opt_fn(x)
        self.assertTrue(same(res1, res2))

        random.seed(10)
        res1 = fn(x)
        random.seed(10)
        res2 = opt_fn(x)
        self.assertTrue(same(res1, res2))

    def test_random_object(self):
        # test argument passing, mutation, reconstruction, state correctness
        def fn(x, rand2):
            r1 = random.randint(1, 9)
            r2 = rand2.randint(1, 9)
            rand3 = random.Random(42)
            r3 = rand3.randint(1, 9)

            y = x + r1 + r2 + r3
            return y, rand2, rand3

        inp = torch.randn(3, 3)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        random.seed(0)
        y_1, rand2_1, rand3_1 = fn(inp, random.Random(12))
        state_1 = random.getstate()
        # Especially for internal: before resetting the seed, first shake out any rng
        # calls that occur on compile, e.g., as a result of some module initializations.
        opt_fn(inp, random.Random(12))
        random.seed(0)
        y_2, rand2_2, rand3_2 = opt_fn(inp, random.Random(12))
        state_2 = random.getstate()
        self.assertEqual(y_1, y_2)
        self.assertEqual(state_1, state_2)
        self.assertEqual(rand2_1.getstate(), rand2_2.getstate())
        self.assertEqual(rand3_1.getstate(), rand3_2.getstate())

    def test_random_object_methods(self):
        def fn(x, rand1, rand2, rand3):
            rand1.seed(42)
            rand4 = random.Random(9002)
            rand2.setstate(rand4.getstate())
            r1 = rand1.random()
            r2 = rand2.randint(1, 10)
            r3 = rand3.randrange(10)
            r4 = rand4.uniform(0, 1)
            return x + r1 + r2 + r3 + r4

        inp = torch.randn(3, 3)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        rand1_1 = random.Random(1)
        rand2_1 = random.Random(2)
        rand3_1 = random.Random(3)
        rand1_2 = random.Random(1)
        rand2_2 = random.Random(2)
        rand3_2 = random.Random(3)
        y1 = fn(inp, rand1_1, rand2_1, rand3_1)
        y2 = opt_fn(inp, rand1_2, rand2_2, rand3_2)
        self.assertEqual(y1, y2)
        self.assertEqual(rand1_1.getstate(), rand1_2.getstate())
        self.assertEqual(rand2_1.getstate(), rand2_2.getstate())
        self.assertEqual(rand3_1.getstate(), rand3_2.getstate())

    def test_random_object_shuffle(self):
        # shuffle on an explicit Random object is an exact, reproducible,
        # index-only permutation, so it also works for non-constant (tensor)
        # elements. The trailing draw checks the RNG state advanced correctly.
        def fn(x):
            r = random.Random(42)
            items = list(range(10))
            r.shuffle(items)
            tensors = [x + i for i in range(5)]
            r.shuffle(tensors)
            return items, tensors, r.random()

        x = torch.randn(3)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        ref_items, ref_tensors, ref_r = fn(x)
        res_items, res_tensors, res_r = opt_fn(x)
        self.assertEqual(ref_items, res_items)
        self.assertEqual(ref_tensors, res_tensors)
        self.assertEqual(ref_r, res_r)

    def test_random_object_sample(self):
        # sample selects index positions, so it is exact/reproducible for an
        # explicit Random object and works over sequence populations (ranges,
        # strings) as well as non-constant (tensor) elements.
        def fn(x):
            r = random.Random(42)
            from_range = r.sample(range(100), 5)
            from_str = r.sample("abcdefghij", 3)
            tensors = [x + i for i in range(8)]
            from_tensors = r.sample(tensors, 3)
            return from_range, from_str, from_tensors, r.random()

        x = torch.randn(3)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        ref = fn(x)
        res = opt_fn(x)
        self.assertEqual(ref[0], res[0])
        self.assertEqual(ref[1], res[1])
        self.assertEqual(ref[2], res[2])
        self.assertEqual(ref[3], res[3])

    def test_random_object_sample_raises(self):
        # A sample larger than the population raises ValueError like eager.
        def fn():
            r = random.Random(0)
            return r.sample([1, 2, 3], 5)

        opt_fn = torch.compile(fn, backend="eager")
        with self.assertRaises(ValueError):
            opt_fn()

    def test_random_object_draws_advance_input_state(self):
        # A cache hit must draw from the input object's live state rather
        # than replay the trace-time snapshot (and must advance that state).
        def fn(x, rng):
            return x + rng.randint(1, 100)

        shapes = ([1], [1, 5], [2, 2], [2, 3])

        def run(f):
            rng = random.Random(123456)
            outs = [f(torch.zeros(s), rng).flatten()[0].item() for s in shapes]
            return outs, rng.getstate()

        ref, ref_state = run(fn)
        for fullgraph in (False, True):
            torch._dynamo.reset()
            cnt = CompileCounter()
            opt_fn = torch.compile(fn, backend=cnt, dynamic=True, fullgraph=fullgraph)
            res, res_state = run(opt_fn)
            self.assertEqual(res, ref)
            self.assertEqual(res_state, ref_state)
            self.assertLess(cnt.frame_count, len(shapes))

    @parametrize("reset_method", ["seed", "setstate"])
    def test_random_object_draws_before_and_after_reset(self, reset_method):
        def fn(x, rng):
            before = rng.random()
            if reset_method == "seed":
                rng.seed(42)
            else:
                rng.setstate(random.Random(42).getstate())
            return x + before + rng.random() + rng.random()

        def run(f):
            rng = random.Random(123)
            outs = []
            states = []
            for _ in range(3):
                outs.append(f(torch.zeros(3), rng))
                states.append(rng.getstate())
            return outs, states

        ref = run(fn)
        cnt = CompileCounter()
        res = run(torch.compile(fn, backend=cnt, fullgraph=True))
        self.assertEqual(res, ref)
        self.assertEqual(cnt.frame_count, 1)

    @parametrize("method", ["getstate", "shuffle", "sample"])
    @parametrize("draw_before", [False, True])
    @decorateIf(
        unittest.expectedFailure,
        lambda params: params["method"] != "getstate" or params["draw_before"],
    )
    def test_random_object_live_state_operations(self, method, draw_before):
        # These operations still capture the trace-time state/permutation.
        # A later mutation can also write that state back after live draws,
        # rewinding the runtime RNG on cache hits. Record this existing
        # limitation without changing the imported CPython tests.
        # getstate/setstate without a preceding draw restores the input state
        # on every eager call too, so that case already passes.
        def fn(x, rng):
            a = rng.random() if draw_before else 0
            if method == "getstate":
                state = rng.getstate()
                b = rng.random()
                rng.setstate(state)
                return x + a + b
            items = list(range(10))
            if method == "shuffle":
                rng.shuffle(items)
            else:
                items = rng.sample(items, 4)
            return x + a + rng.random(), items

        def run(f):
            rng = random.Random(123)
            results = []
            for shape in ([1], [1, 5], [2, 2], [2, 3], [2, 3], [2, 3]):
                results.append((f(torch.zeros(shape), rng), rng.getstate()))
            return results

        ref = run(fn)
        res = run(torch.compile(fn, backend="eager", dynamic=True, fullgraph=True))
        self.assertEqual(res, ref)

    def test_random_object_module_attribute(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.rng = random.Random(123)

            def forward(self, x):
                return x + self.rng.random() + self.rng.randint(1, 100)

        for fullgraph in (False, True):
            torch._dynamo.reset()
            eager = Model()
            model = Model()
            cnt = CompileCounter()
            compiled = torch.compile(
                model, backend=cnt, dynamic=True, fullgraph=fullgraph
            )
            for shape in ([1], [1, 5], [2, 2], [2, 3]):
                x = torch.zeros(shape)
                self.assertEqual(compiled(x), eager(x))
                self.assertEqual(model.rng.getstate(), eager.rng.getstate())
            frame_count = cnt.frame_count
            self.assertLess(frame_count, 4)
            for _ in range(3):
                x = torch.zeros(2, 3)
                self.assertEqual(compiled(x), eager(x))
                self.assertEqual(model.rng.getstate(), eager.rng.getstate())
            self.assertEqual(cnt.frame_count, frame_count)

    def test_random_object_alternating_instances(self):
        def fn(x, rng):
            return x.sum() + rng.random()

        def run(f):
            r1, r2 = random.Random(1), random.Random(2)
            outs = [f(torch.ones(2), r).item() for r in (r1, r2, r1, r2)]
            return outs, r1.getstate(), r2.getstate()

        ref = run(fn)
        torch._dynamo.reset()
        cnt = CompileCounter()
        res = run(torch.compile(fn, backend=cnt))
        self.assertEqual(res, ref)
        self.assertEqual(cnt.frame_count, 1)

    def test_random_object_mixed_with_global_draws(self):
        # Module-level and instance draws in one frame must interleave in
        # program order on a cache hit.
        def fn(x, rng):
            a = random.randint(1, 100)
            b = rng.randint(1, 100)
            c = random.uniform(0, 1)
            d = rng.random()
            return x + a + b + c + d

        shapes = ([1], [1, 5], [2, 2], [2, 3])

        def run(f):
            random.seed(7)
            rng = random.Random(11)
            outs = [f(torch.zeros(s), rng).flatten()[0].item() for s in shapes]
            return outs, random.getstate(), rng.getstate()

        ref = run(fn)
        torch._dynamo.reset()
        cnt = CompileCounter()
        opt_fn = torch.compile(fn, backend=cnt, dynamic=True)
        # Warm up so compile-time draws do not perturb the measured run.
        run(opt_fn)
        frame_count = cnt.frame_count
        res = run(opt_fn)
        self.assertEqual(res, ref)
        self.assertEqual(cnt.frame_count, frame_count)

    def test_random_object_draws_across_graph_break(self):
        def fn(x, rng):
            x = x + rng.randint(1, 100)
            torch._dynamo.graph_break()
            return x + rng.randint(1, 100)

        def run(f):
            rng = random.Random(5)
            outs = [f(torch.zeros(3), rng).sum().item() for _ in range(3)]
            return outs, rng.getstate()

        ref = run(fn)
        torch._dynamo.reset()
        cnt = CompileCounter()
        res = run(torch.compile(fn, backend=cnt))
        self.assertEqual(res, ref)
        self.assertEqual(cnt.frame_count, 2)

    def test_random_module_shuffle_sample(self):
        # Module-level random.shuffle/random.sample must trace under fullgraph
        # (exercised by the CPython dict/list tests). Like an explicit Random
        # object, the global RNG state is snapshotted at compile time, so assert
        # structural correctness rather than cross-run reproducibility.
        @torch.compile(backend="eager", fullgraph=True)
        def fn(x):
            items = list(range(10))
            random.shuffle(items)
            picks = random.sample("abcdefghij", 4)
            return items, picks, x + 1

        random.seed(0)
        items, picks, _ = fn(torch.zeros(2))
        self.assertEqual(sorted(items), list(range(10)))
        self.assertEqual(len(picks), 4)
        self.assertEqual(len(set(picks)), 4)
        self.assertTrue(all(p in "abcdefghij" for p in picks))

    def test_random_module_seed_shuffle(self):
        # Module-level random.seed is bound to the global random.Random instance
        # and must trace under fullgraph rather than graph-breaking on a skipped
        # function. A seed() inside the compiled region makes the subsequent
        # shuffle deterministic, matching the CPython test_sort
        # TestOptimizedCompares pattern (seed(0) then shuffle).
        @torch.compile(backend="eager", fullgraph=True)
        def fn(x):
            items = list(range(10))
            random.seed(0)
            random.shuffle(items)
            return items, x + 1

        compiled_items, _ = fn(torch.zeros(2))

        expected = list(range(10))
        random.seed(0)
        random.shuffle(expected)
        self.assertEqual(compiled_items, expected)

    def test_random_object_overridden_methods(self):
        # these will result in graph breaks, but we shouldn't crash
        def get_rng():
            rand1 = random.Random(1)
            rand2 = random.Random(2)

            orig_random = rand1.random

            def custom_random():
                return orig_random()

            orig_getstate = rand2.getstate

            def custom_getstate():
                return orig_getstate()

            rand1.random = custom_random
            rand2.getstate = custom_getstate
            return rand1, rand2

        def fn(x, rand1, rand2):
            r1 = rand1.random()
            rand3 = random.Random()
            rand3.setstate(rand2.getstate())
            r2 = rand3.random()
            return x + r1 + r2

        inp = torch.randn(3, 3)
        opt_fn = torch.compile(fn, backend="eager")
        y1 = fn(inp, *get_rng())
        y2 = opt_fn(inp, *get_rng())
        self.assertEqual(y1, y2)

    def test_random_in_dynamo(self):
        # test that system random calls still work even
        # if Dynamo calls random methods.

        exit_stack = contextlib.ExitStack()
        self.addCleanup(exit_stack.close)

        def patch_fn_with_rng_burn(name):
            orig_fn = eval(name)

            def bad(*args, **kwargs):
                # burn random call within dynamo
                random.random()
                return orig_fn(*args, **kwargs)

            exit_stack.enter_context(unittest.mock.patch(name, bad))

        x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])

        # we don't guard against random calls in eval_frame.py today
        # patch_fn_with_rng_burn("torch._dynamo.eval_frame._maybe_set_eval_frame")
        patch_fn_with_rng_burn("torch._dynamo.convert_frame._compile")
        patch_fn_with_rng_burn(
            "torch._dynamo.symbolic_convert.InstructionTranslator.run"
        )

        def f1(x):
            # simple test
            r1 = random.randint(1, 9)
            y = x + random.uniform(10, 20)
            r2 = random.randrange(0, 10)
            return y + r1, r2

        random.seed(1)
        ref1 = f1(x)
        opt_f1 = torch.compile(f1, backend="eager", fullgraph=True)
        random.seed(1)
        res1 = opt_f1(x)
        self.assertEqual(ref1, res1)

        def f2(x):
            # test with graph breaks
            r1 = random.randint(1, 9)
            x = x + r1
            torch._dynamo.graph_break()
            r2 = random.randint(10, 19)
            x = x + r2
            return x, r1, r2

        random.seed(2)
        ref2 = f2(x)
        opt_f2 = torch.compile(f2, backend="eager")
        random.seed(2)
        res2 = opt_f2(x)
        self.assertEqual(ref2, res2)

        def f3(x):
            # test consecutive calls
            return x + random.randint(1, 10)

        random.seed(3)
        ref3 = f3(x)
        ref3_ = f3(x)
        opt_f3 = torch.compile(f3, backend="eager", fullgraph=True)
        random.seed(3)
        res3 = opt_f3(x)
        res3_ = opt_f3(x)
        self.assertEqual(ref3, res3)
        self.assertEqual(ref3_, res3_)

    def test_builtin_getitem(self):
        # builtin getitem args[0] is python list and args[1] is unspec
        def fn(x, idx):
            return (torch.zeros(idx), x[idx], x[idx:])

        x = list(range(50))
        ref = fn(x, 48)  # 48 is unspecialized
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts)
        res = opt_fn(x, 48)
        self.assertTrue(same(ref, res))

    def test_use_and_specialize(self):
        cnt = CompileCounter()

        @torch.compile(backend=cnt, fullgraph=True, dynamic=True)
        def fn(x, y):
            x = x + y
            if y == 2:
                return x - 1
            else:
                return x + 1

        self.assertTrue(same(fn(torch.tensor([5]), 2), 6))
        self.assertTrue(same(fn(torch.tensor([6]), 2), 7))
        self.assertTrue(same(fn(torch.tensor([5]), 3), 9))
        self.assertTrue(same(fn(torch.tensor([4]), 3), 8))
        self.assertEqual(cnt.frame_count, 2)

    def test_no_recompiles(self):
        cnt = CompileCounter()

        @torch.compile(backend=cnt, fullgraph=True, dynamic=True)
        def fn(x, y):
            return x + y

        self.assertTrue(same(fn(torch.tensor([5]), 100), 105))
        self.assertTrue(same(fn(torch.tensor([4]), 200), 204))
        self.assertTrue(same(fn(torch.tensor([3]), 300), 303))
        self.assertTrue(same(fn(torch.tensor([2]), 400), 402))
        self.assertEqual(cnt.frame_count, 1)
        self.assertEqual(cnt.op_count, 1)

    def test_no_recompiles_prod_backward(self):
        # https://github.com/pytorch/pytorch/issues/120608
        cnt = CompileCounter()

        @torch.compile(backend=cnt, fullgraph=True, dynamic=True)
        def fn(t):
            return torch.prod(t, 3, keepdim=True)

        input_shapes = [(8, 10, 3, 2), (8, 3, 5, 2), (8, 4, 8, 2)]
        for s in input_shapes:
            t1 = torch.randn(s, requires_grad=True)
            h_result = fn(t1)
            grad = torch.ones_like(h_result)
            h_result.backward(grad)

        self.assertEqual(cnt.frame_count, 1)
        self.assertEqual(cnt.op_count, 1)

    def test_unspec_float_precision(self):
        def fn(image, scale_factor):
            image = torch.nn.functional.interpolate(
                image[None],
                size=None,
                scale_factor=scale_factor,
                mode="bilinear",
                recompute_scale_factor=True,
                align_corners=False,
            )[0]

            return image.shape

        x = torch.rand([3, 427, 640])
        scale_factor = 1.873536229133606
        ref = fn(x, scale_factor)
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts)
        res = opt_fn(x, scale_factor)
        self.assertTrue(same(ref, res))

    @unittest.expectedFailure  # fails as long as numpy scalars are 0D arrays
    def test_specializing_numpy_float_in_control_flow(self):
        # np.float64 is unspecialized by default,
        # but it should be specialized when used in control flow.
        def fn(x, y):
            if y > 1.0:
                return x + 1
            else:
                return x - 1

        x = torch.rand(4)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        for t in [np.float16, np.float32, np.float64]:
            y = t(1.23)
            ref = fn(x, y)
            res = opt_fn(x, y)
            self.assertTrue(same(ref, res))

    def test_mark_static_inside(self):
        def fn(x):
            torch._dynamo.mark_static(x, 0)
            comptime.assert_static(x.size(0))
            return x + 1

        opt_fn = torch.compile(fn, dynamic=True, fullgraph=True, backend="eager")
        opt_fn(torch.randn(12, 23))

    def test_shape_graph_break(self):
        from torch._dynamo.comptime import comptime

        def fn(x):
            x_shape = x.size()
            comptime.graph_break()
            return x + torch.randn(x_shape)

        x = torch.randn(20)
        opt_fn = torch.compile(fn, backend="eager")
        opt_fn(x)

    def test_isinstance_symint(self):
        def fn(x):
            assert isinstance(x.size(0), int)  # noqa: S101
            return x * 2

        x = torch.randn(20)
        opt_fn = torch.compile(fn, backend="eager")
        opt_fn(x)
        y = torch.randn(30)
        torch._dynamo.mark_dynamic(y, 0)
        opt_fn(y)

    def test_mark_01_dynamic(self):
        def fn(x):
            return x * 2

        x = torch.randn(1)
        torch._dynamo.mark_dynamic(x, 0)
        opt_fn = torch.compile(fn, backend="eager")
        # This will fail to compile a generic kernel, but we should not
        # complain about it (mark dynamic will try its best but 0/1
        # specialization is allowed)
        opt_fn(x)

    def test_conv1d_symint_padding(self):
        kernel = torch.randn(1, 1, 4)

        def func(x):
            padding = math.ceil((kernel.shape[-1] + x.shape[-1] % 2) / 2) - 1
            out = F.conv1d(x, kernel, padding=padding, stride=2)
            return out

        opt_func = torch.compile(func, backend="eager")

        x = torch.randn(1, 1, 175)
        opt_func(x)  # passes
        x = torch.randn(1, 1, 249)
        opt_func(x)  # crashes

    @torch._dynamo.config.patch("assume_static_by_default", True)
    def test_propagate_dynamic_dim(self):
        x = torch.randn(20)
        torch._dynamo.mark_dynamic(x, 0)

        @torch.compile()  # noqa: UNSPECIFIED_BACKEND
        def fn(x):
            y = x * 2
            comptime.graph_break()
            z = y * 2
            return z

        z = fn(x)
        self.assertEqual(z._dynamo_propagated_dynamic_indices, {0})

    def test_rshift_dynamic(self):
        def shift_right(tensor: torch.Tensor) -> torch.Tensor:
            return (tensor >> 2).to(torch.long)

        opt_fn = torch.compile(
            shift_right, fullgraph=True, dynamic=True, backend="eager"
        )
        sample_input = torch.tensor([4, 4, 16, 32], dtype=torch.uint8)
        opt_fn(sample_input)

    def test_lshift_scalar_dynamic(self):
        def shift_left(x: int) -> int:
            return 1 << x

        opt_fn = torch.compile(
            shift_left, fullgraph=True, dynamic=True, backend="eager"
        )
        self.assertEqual(opt_fn(1), 2)
        self.assertEqual(opt_fn(5), 32)

    def test_rshift_scalar_dynamic(self):
        def shift_right(x: int) -> int:
            return 64 >> x

        opt_fn = torch.compile(
            shift_right, fullgraph=True, dynamic=True, backend="eager"
        )
        self.assertEqual(opt_fn(2), 16)
        self.assertEqual(opt_fn(4), 4)

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    def test_symfloat_to_tensor(self):
        def f1(v):
            return torch.tensor([v.item()])

        def f2(v):
            return torch.tensor([[v.item()], [2.0]])

        def f3(v):
            return torch.tensor(v.item())

        def f4(v):
            return torch.tensor((v.item(),))

        optimize = torch.compile(backend="aot_eager", fullgraph=True)

        r = torch.randn(1)

        self.assertEqual(f1(r), optimize(f1)(r))
        self.assertEqual(f2(r), optimize(f2)(r))
        self.assertEqual(f3(r), optimize(f3)(r))
        self.assertEqual(f4(r), optimize(f4)(r))

    @skipIfWindows(
        msg="AssertionError: The values for attribute 'dtype' do not match: torch.int32 != torch.int64."
    )
    def test_to_tensor(self):
        def f1():
            a = np.random.uniform(low=-1, high=1, size=(20, 1))
            return torch.tensor([a, a, a, a], dtype=torch.float64)

        def f2():
            a = torch.tensor([[[123]]])
            return torch.tensor([a, a])

        def f3():
            a = torch.tensor(123)
            return torch.tensor([a, a])

        def f4():
            a = torch.tensor(123)
            b = torch.tensor([[[456]]])
            return torch.tensor([a, b])

        def f5():
            a = np.array([1, 2])
            return torch.tensor([a, a])

        optimize = torch.compile(backend="aot_eager", fullgraph=True)

        self.assertEqual(f1().shape, optimize(f1)().shape)
        self.assertEqual(f2(), optimize(f2)())
        self.assertEqual(f3(), optimize(f3)())
        self.assertEqual(f4(), optimize(f4)())
        self.assertEqual(f5(), optimize(f5)())

    def test_sym_int_conversion(self):
        def f(x):
            y = x.size(0)
            return x * int(y == 0)

        opt_fn = torch.compile(f, backend="eager", fullgraph=True)
        x = torch.randn(2, 3)
        opt_fn(x)

    def test_sum_dimlist_spec(self):
        def fn(inputs, dim):
            return torch.sum(inputs, dim)

        inputs = torch.randn(128, 5, 24, 24)
        dim = (-1, 1, 0, 2)
        compl_fn = torch.compile(fn, dynamic=True, backend="eager", fullgraph=True)
        self.assertEqual(compl_fn(inputs, dim), fn(inputs, dim))

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    def test_item_max(self):
        def fn(x):
            return torch.ones(max(x.item(), 1024))

        x = torch.tensor([1000])
        y = torch.tensor([2000])
        compl_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(x), compl_fn(x))
        self.assertEqual(fn(y), compl_fn(y))

    # https://github.com/pytorch/pytorch/issues/104812
    def test_argmin_coerces_symint_to_intlist_spec(self):
        def fn(x, dim):
            # the python arg parser coerces dim into a vector<int>
            return torch.amin(x, dim=dim, keepdim=True)

        x = torch.randn(4, 4, 4)
        dim = 2
        compl_fn = torch.compile(fn, dynamic=True, backend="eager", fullgraph=True)
        self.assertEqual(compl_fn(x, dim), fn(x, dim))

    def test_exponential(self):
        def fn(inputs, op_inputs_dict):
            res = inputs.exponential_(**op_inputs_dict)
            return res

        inputs = torch.randn(2, 3, 4)
        op_inputs_dict = {"lambd": 10, "generator": None}
        compl_fn = torch.compile(fn, dynamic=True, backend="eager", fullgraph=True)
        self.assertEqual(compl_fn(inputs, op_inputs_dict), fn(inputs, op_inputs_dict))

    def test_symbol_guard_limit_before_specialize(self):
        cnts = torch._dynamo.testing.CompileCounter()

        @torch.compile(backend=cnts, dynamic=True)
        def fn(x):
            torch._check(x.size(0) != 3)
            torch._check(x.size(0) != 4)
            torch._check(x.size(0) != 5)
            torch._check(x.size(0) != 6)
            return x + 2

        # Control test
        fn(torch.randn(12))
        fn(torch.randn(13))
        fn(torch.randn(14))

        self.assertExpectedInline(cnts.frame_count, """1""")
        cnts.frame_count = 0

        torch._dynamo.reset()

        with torch.fx.experimental._config.patch(
            symbol_guard_limit_before_specialize=3
        ):
            fn(torch.randn(12))
            fn(torch.randn(13))
            fn(torch.randn(14))

            self.assertExpectedInline(cnts.frame_count, """3""")

    def test_defaults(self):
        def g(x, i=8):
            comptime.assert_static(i)
            return x * i

        def fn(x):
            return g(x)

        inputs = torch.randn(2, 3, 4)
        compl_fn = torch.compile(fn, dynamic=True, backend="eager")
        self.assertEqual(compl_fn(inputs), fn(inputs))

    @torch._dynamo.config.patch(specialize_float=False)
    def test_symfloat_no_replacement(self):
        # See https://github.com/pytorch/pytorch/pull/139250 for more context
        # The high level idea is if we don't want to set a replacement where a
        # symbol is on both the right and left side, otherwise we'll end up
        # in an infinite self._find recursion.
        def fn(t, m):
            return 2 * t if m.is_integer() else t

        t = torch.tensor([1])
        compl_fn = torch.compile(fn, dynamic=True, backend="eager")
        self.assertEqual(fn(t, 1.0), compl_fn(t, 1.0))

    def test_symint_number_methods(self):
        def fn(x):
            n = x.size(0)
            bit_length = n.bit_length()
            conjugate = n.conjugate()
            ratio = n.as_integer_ratio()[0]
            return bit_length + conjugate + ratio + n.__int__()

        x = torch.randn(8, 3)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(compiled(x), fn(x))

    def test_symint_bit_length_wrong_arity(self):
        def fn(x):
            return x.size(0).bit_length(1)

        x = torch.randn(8, 3)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported, "takes no arguments"
        ):
            compiled(x)

    @torch._dynamo.config.patch(specialize_float=False)
    def test_symfloat_number_methods(self):
        def fn(t, m):
            return (2 * t if m.is_integer() else t) + m.conjugate()

        t = torch.tensor([1.0])
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(compiled(t, 1.0), fn(t, 1.0))
        self.assertEqual(compiled(t, 1.5), fn(t, 1.5))

    @parametrize("backend", ["eager", "inductor"])
    @torch._dynamo.config.patch(specialize_float=False)
    def test_symint_python_mod_float_less_than_one(self, backend):
        def fn(x, s):
            if int(x.shape[0] ** 0.5) % s != 0:
                raise ValueError
            if s == 0.5:
                return x * 2
            return x

        x = torch.randn(16)
        compiled = torch.compile(fn, backend=backend, dynamic=True, fullgraph=True)
        self.assertEqual(compiled(x, 0.5), fn(x, 0.5))

    @parametrize("backend", ["eager", "inductor"])
    def test_symint_mod_nonneg_float(self, backend):
        def fn(x):
            if x.shape[0] % 1.5 == 0:
                return x + 1
            return x * 2 if x.shape[0] % 0.5 == 0 else x

        compiled = torch.compile(fn, backend=backend, dynamic=True, fullgraph=True)
        for size in [6, 7, 16]:
            x = torch.randn(size)
            self.assertEqual(compiled(x), fn(x))

    @torch._dynamo.config.patch(specialize_float=False)
    def test_unspec_roundtrip_float_input(self):
        def f(x, y):
            if y == 5.0:
                return x + 2
            else:
                return x + y
            return (x, y)

        cf = torch.compile(backend="eager", fullgraph=True)(f)
        x = 1.1234567891234568
        y = 1.1234567891234569
        self.assertAlmostEqual(f(x, y), cf(x, y))

    @torch._dynamo.config.patch(specialize_float=False, assume_static_by_default=True)
    def test_unspec_float_input(self):
        cnts = torch._dynamo.testing.CompileCounter()

        def f(x, y):
            if y == 5.0:
                return x + 2
            else:
                return x + y

        cf = torch.compile(backend=cnts, fullgraph=True)(f)

        x = torch.randn(3)
        self.assertEqual(f(x, 2.0), cf(x, 2.0))
        self.assertEqual(f(x, 3.0), cf(x, 3.0))  # automatic dynamic kicks in here
        self.assertEqual(f(x, 4.0), cf(x, 4.0))
        self.assertExpectedInline(cnts.frame_count, """2""")  # no recompile
        self.assertEqual(f(x, 5.0), cf(x, 5.0))
        self.assertExpectedInline(cnts.frame_count, """3""")  # guard worked
        self.assertEqual(f(x, math.nan), cf(x, math.nan))
        self.assertExpectedInline(cnts.frame_count, """4""")  # nan always recompiles

    @torch._dynamo.config.patch(specialize_float=False, capture_scalar_outputs=True)
    def test_unspecialized_float_multiply_precision(self):
        dtypes = [torch.bfloat16, torch.float16, torch.float32, torch.float64]
        for dtype in dtypes:

            def fn(x, y):
                return x * y

            cnt = CompileCounterWithBackend("aot_eager")
            fn_opt = torch.compile(fn, backend=cnt)
            x = torch.randn(5, dtype=dtype, requires_grad=True)
            y1 = 1.00048828125
            y2 = 1.00048828126
            y3 = 1.00048828127

            self.assertEqual(fn_opt(x, y1), fn(x, y1))
            self.assertEqual(fn_opt(x, y2), fn(x, y2))
            self.assertEqual(fn_opt(x, y3), fn(x, y3))
            self.assertEqual(cnt.frame_count, 1)

    # assume_static_by_default=False is needed for frame_count == 1 even when
    # this test is rerun without the class-level patch (see
    # test_nested_graph_breaks_wrapped.py); otherwise the first call compiles a
    # static graph and the second recompiles dynamically.
    @torch._dynamo.config.patch(specialize_float=False, assume_static_by_default=False)
    def test_unspecialized_float_clamp_tensorify(self):
        # https://github.com/pytorch/pytorch/issues/194976
        def fn(x, limit):
            gate, up = torch.chunk(x, 2, dim=-1)
            gate = F.silu(gate).clamp(max=limit)
            up = up.clamp(min=-limit, max=limit)
            return gate * up

        cnt = CompileCounterWithBackend("inductor")
        fn_opt = torch.compile(fn, backend=cnt)
        for limit in [0.5, 1.0, 0.25]:
            x = torch.full((1, 4), 0.75, requires_grad=True)
            x_ref = x.detach().clone().requires_grad_(True)
            actual = fn_opt(x, limit)
            expected = fn(x_ref, limit)
            self.assertEqual(actual, expected)
            actual.sum().backward()
            expected.sum().backward()
            self.assertEqual(x.grad, x_ref.grad)
        self.assertEqual(cnt.frame_count, 1)

    @parametrize("backend", ["inductor", "aot_eager"])
    @torch._dynamo.config.patch(specialize_float=False, assume_static_by_default=False)
    def test_unspecialized_float_alpha_lerp_fma_tensorify(self, backend):
        # Optimizer ops (`add_/sub_` with `alpha=`, `lerp_`, `addcmul_/addcdiv_`
        # with `value=`) must tensorify dynamic floats without recompiling.
        def opt_step(p, g, m, v, lr, wd, b1, b2):
            p.mul_(1.0 - lr * wd)
            m.lerp_(g, 1.0 - b1)
            v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
            p.addcdiv_(m, v.sqrt().add_(1e-8), value=-lr)
            p.add_(g, alpha=-lr)
            p.sub_(g, alpha=lr * 0.5)
            p.add_(1.0, alpha=lr)
            return p, m, v

        cnt = CompileCounterWithBackend(backend)
        fn_opt = torch.compile(opt_step, backend=cnt)
        # Vary every scalar (lr, wd, b1, b2) across steps so baked constants fail.
        for lr, wd, b1, b2 in (
            (0.01, 0.01, 0.9, 0.999),
            (0.02, 0.02, 0.85, 0.995),
            (0.005, 0.005, 0.92, 0.99),
            (0.001, 0.015, 0.88, 0.998),
        ):
            base_tensors = (
                torch.randn(8, 8),
                torch.randn(8, 8),
                torch.randn(8, 8),
                torch.randn(8, 8).abs() + 0.1,
            )
            args_ref = (*tuple(t.clone() for t in base_tensors), lr, wd, b1, b2)
            args_opt = (*tuple(t.clone() for t in base_tensors), lr, wd, b1, b2)
            for ref, out in zip(opt_step(*args_ref), fn_opt(*args_opt)):
                self.assertEqual(out, ref)
        self.assertEqual(cnt.frame_count, 1)

    @parametrize("backend", ["inductor", "aot_eager"])
    @torch._dynamo.config.patch(
        specialize_float=False,
        assume_static_by_default=False,
        capture_scalar_outputs=True,
    )
    def test_unspecialized_float_item_lerp(self, backend):
        # A lerp weight from .item() is an unbacked float that crosses +-0.5 here.
        p, m = torch.randn(8), torch.randn(8)
        fn = lambda p, m, s: torch.lerp(p, m, s.item())  # noqa: E731
        torch._dynamo.reset()
        cnt = CompileCounterWithBackend(backend)
        fn_opt = torch.compile(fn, backend=cnt)
        for s in (0.1, 0.8, -0.7):
            scalar = torch.tensor(s)
            self.assertEqual(fn_opt(p, m, scalar), fn(p, m, scalar))
        self.assertEqual(cnt.frame_count, 1)

    @parametrize("backend", ["aot_eager", "inductor"])
    @torch._dynamo.config.patch(specialize_float=False, assume_static_by_default=False)
    def test_unspecialized_float_alpha_addcmul_edges(self, backend):
        # Mixed-dtype precision, fp16 underflow/overflow, complex fallback,
        # mod expression (NotImplementedError), SymInt kwarg fallback, and bf16 lerp.
        for fn, args_list, expects_tensorify in (
            (
                lambda a, b, s: torch.add(a, b, alpha=s),
                [
                    (
                        torch.zeros(4, dtype=torch.float64),
                        torch.full((4,), 1e30, dtype=torch.float32),
                        s,
                    )
                    for s in (1e20, 2e20)
                ],
                True,
            ),
            (
                lambda a, b, s: a.add_(b, alpha=s),
                [
                    (
                        torch.zeros(4, dtype=torch.float32),
                        torch.full((4,), 1e-4, dtype=torch.float16),
                        s,
                    )
                    for s in (-1e-4, -2e-4)
                ],
                True,
            ),
            (
                lambda a, b, s: torch.add(a, b, alpha=s),
                [
                    (
                        torch.zeros(4, dtype=torch.complex64),
                        torch.ones(4, dtype=torch.bfloat16),
                        s,
                    )
                    for s in (0.5, 1.5)
                ],
                False,
            ),
            (
                lambda a, b, c, s: torch.addcmul(a, b, c, value=s),
                [
                    (
                        torch.zeros(4, dtype=torch.float32),
                        torch.full((4,), 1e-4, dtype=torch.float16),
                        torch.full((4,), 1e-2, dtype=torch.float16),
                        s,
                    )
                    for s in (1e-4, 2e-4)
                ],
                True,
            ),
            (
                lambda a, b, s: torch.add(a, b, alpha=s % 0.3),
                [(torch.randn(4), torch.randn(4), s) for s in (0.5, 0.8)],
                False,
            ),
            (
                lambda x, s: torch.add(x, s, alpha=x.shape[0]),
                [(torch.randn(4), s) for s in (0.5, 1.5)],
                False,
            ),
            (
                lambda a, b, s: torch.lerp(a, b, s),
                [
                    (
                        torch.randn(8, dtype=torch.bfloat16),
                        torch.randn(8, dtype=torch.bfloat16),
                        s,
                    )
                    for s in (0.143, 0.771, -0.65)
                ],
                True,
            ),
        ):
            torch._dynamo.reset()
            cnt = CompileCounterWithBackend(backend)
            cfn = torch.compile(fn, backend=cnt)
            for args in args_list:
                ref = fn(
                    *(x.clone() if isinstance(x, torch.Tensor) else x for x in args)
                )
                out = cfn(
                    *(x.clone() if isinstance(x, torch.Tensor) else x for x in args)
                )
                self.assertEqual(out, ref)
            if expects_tensorify:
                self.assertEqual(cnt.frame_count, 1)
            else:
                self.assertGreater(cnt.frame_count, 1)

    @torch._dynamo.config.patch(specialize_float=False, assume_static_by_default=False)
    def test_unspecialized_float_alpha_addcmul_autograd(self):
        # Autograd backward for add/sub with alpha= and addcmul with value=.
        for op in (
            lambda a, b, c, s: torch.add(a, b, alpha=-s),
            lambda a, b, c, s: torch.sub(a, b, alpha=s),
            lambda a, b, c, s: torch.addcmul(a, b, c, value=s),
        ):
            torch._dynamo.reset()
            cnt = CompileCounterWithBackend("inductor")
            fn_opt = torch.compile(op, backend=cnt)
            for s in (0.1, 0.25, 0.5):
                a = torch.randn(4, 4, requires_grad=True)
                b = torch.randn(4, 4, requires_grad=True)
                c = (torch.randn(4, 4).abs() + 1.0).requires_grad_(True)
                ar, br, cr = (
                    t.detach().clone().requires_grad_(True) for t in (a, b, c)
                )
                out = fn_opt(a, b, c, s)
                ref = op(ar, br, cr, s)
                self.assertEqual(out, ref)
                out.sum().backward()
                ref.sum().backward()
                self.assertEqual(a.grad, ar.grad)
                self.assertEqual(b.grad, br.grad)
                self.assertEqual(c.grad, cr.grad)
            self.assertEqual(cnt.frame_count, 1)

        # Dual SymFloat (positional arg + alpha) in bf16: compute_dtype=fp32 upcast
        # keeps higher precision than eager's bf16 scalar round (up to 1 bf16 ULP).
        torch._dynamo.reset()
        cnt = CompileCounterWithBackend("inductor")
        fn_both = torch.compile(
            lambda x, s1, s2: torch.add(x, s1, alpha=s2), backend=cnt
        )
        for s in (0.2, 0.4, 0.6):
            x = torch.randn(4, 4, dtype=torch.bfloat16)
            self.assertEqual(
                fn_both(x, s * 2.0, -s),
                torch.add(x, s * 2.0, alpha=-s),
                atol=1e-2,
                rtol=2e-2,
            )
        self.assertEqual(cnt.frame_count, 1)

    @torch._dynamo.config.patch(specialize_float=False, assume_static_by_default=False)
    def test_unspecialized_float_guard_kinds_tensorify(self):
        # Integer-valued Eq guard (int(s * 10) == 3) and inequality guards
        # (if lr > 0.0, softshrink range checks) must still tensorify without
        # per-value recompilation.
        for fn_guard, vals in (
            (
                lambda x, s: x * s if int(s * 10) == 3 else x - s,
                (0.31, 0.32, 0.33, 0.34, 0.35),
            ),
            (lambda x, s: x / s if s > 0.0 else x, (0.1, 0.2, 0.3, 0.4, 0.5)),
            (
                lambda x, s: torch.add(x, x, alpha=-s) if s > 0.0 else x,
                (0.1, 0.2, 0.3, 0.4, 0.5),
            ),
            (
                lambda x, s: torch.nn.functional.softshrink(x, s),
                (0.1, 0.2, 0.3, 0.4, 0.5),
            ),
        ):
            torch._dynamo.reset()
            cnt = CompileCounterWithBackend("inductor")
            cfn = torch.compile(fn_guard, backend=cnt)
            x = torch.randn(4)
            for s in vals:
                self.assertEqual(cfn(x, s), fn_guard(x, s))
            self.assertLessEqual(cnt.frame_count, 2)

    @torch._dynamo.config.patch(specialize_float=False, assume_static_by_default=False)
    def test_unspecialized_float_lerp_shape_derived_weights(self):
        # Pure shape-derived SymFloat weights fall back to _lerp_scalar cleanly,
        # and mixed shape+float weights stay accurate across the +-0.5 threshold.
        for fn_shape_lerp in (
            lambda x, y: torch.lerp(x, y, x.shape[0] / 100),
            lambda x, y: torch.lerp(x, y, 1 / x.shape[0]),
        ):
            torch._dynamo.reset()
            cfn = torch.compile(fn_shape_lerp, backend="inductor")
            for n in (4, 6, 8):
                xs, ys = torch.randn(n, 4), torch.randn(n, 4)
                self.assertEqual(cfn(xs, ys), fn_shape_lerp(xs, ys))

        for fn_mixed_lerp in (
            lambda x, y, s: torch.lerp(x, y, (x.shape[0] % 7) / 10 + s),
            lambda x, y, s: torch.lerp(x, y, x.shape[0] * s / 8),
        ):
            torch._dynamo.reset()
            cfn = torch.compile(fn_mixed_lerp, backend="inductor")
            for n, s in ((4, 0.1), (6, 0.2), (8, 0.8)):
                xs, ys = torch.randn(n, 4), torch.randn(n, 4)
                self.assertEqual(cfn(xs, ys, s), fn_mixed_lerp(xs, ys, s))

    @parametrize("backend", ["aot_eager", "inductor"])
    @torch._dynamo.config.patch(specialize_float=False, assume_static_by_default=False)
    def test_unspecialized_float_lerp_preserves_strides(self, backend):
        # Branchless lerp lowering preserves start's strides for channels_last
        # and transposed/permuted inputs in both orders.
        for start_channels_last in (True, False):
            torch._dynamo.reset()
            cfn = torch.compile(lambda a, b, s: torch.lerp(a, b, s), backend=backend)
            for s in (0.1, 0.3, 0.8):
                start = torch.randn(2, 3, 4, 5)
                end = torch.randn(2, 3, 4, 5)
                if start_channels_last:
                    start = start.to(memory_format=torch.channels_last)
                else:
                    end = end.to(memory_format=torch.channels_last)
                out = cfn(start, end, s)
                ref = torch.lerp(start, end, s)
                self.assertEqual(out, ref)
                self.assertEqual(out.stride(), ref.stride())
                if not start_channels_last:
                    self.assertEqual(out.view(-1), ref.view(-1))

        # Transposed end: start is contiguous so out.view(-1) must succeed.
        torch._dynamo.reset()
        cfn_t = torch.compile(lambda a, b, s: torch.lerp(a, b.t(), s), backend=backend)
        for s in (0.1, 0.3, 0.8):
            start = torch.randn(4, 5)
            end = torch.randn(5, 4)
            out = cfn_t(start, end, s)
            ref = torch.lerp(start, end.t(), s)
            self.assertEqual(out, ref)
            self.assertEqual(out.stride(), ref.stride())
            self.assertEqual(out.view(-1), ref.view(-1))

    @torch._dynamo.config.patch(specialize_float=False)
    @inductor_config.patch("fx_graph_cache", True)
    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("force_disable_caches", False)
    @functorch_config.patch({"enable_autograd_cache": True})
    def test_unspecialized_float_lerp_grad_cache_soundness(self):
        # lerp backward guards weight in ShapeEnv via weight.toDouble() (#194976),
        # and no-grad lerp crossing +-0.5 must stay branchless in 2 frames with caches on.
        with fresh_cache():
            for fn in (
                lambda a, b, s: torch.lerp(a, b, s),
                lambda a, b, s: (a * 1.0).lerp_(b, 1.0 - s),
            ):
                torch._dynamo.reset()
                cfn = torch.compile(fn, backend="inductor")
                for s in (0.1, 0.2, 0.3, 0.6, 0.9):
                    a = torch.randn(4, 4, requires_grad=True)
                    b = torch.randn(4, 4, requires_grad=True)
                    ar = a.detach().clone().requires_grad_(True)
                    br = b.detach().clone().requires_grad_(True)
                    out = cfn(a, b, s)
                    ref = fn(ar, br, s)
                    self.assertEqual(out, ref)
                    out.sum().backward()
                    ref.sum().backward()
                    self.assertEqual(a.grad, ar.grad)
                    self.assertEqual(b.grad, br.grad)

            # No-grad lerp and in-place lerp_ crossing +-0.5 with caches ON.
            torch._dynamo.reset()
            cnt = CompileCounterWithBackend("inductor")
            c_lerp = torch.compile(lambda a, b, s: torch.lerp(a, b, s), backend=cnt)
            a_big = torch.tensor([1e30])
            b_one = torch.tensor([1.0])
            for s in (0.1, 0.2, 0.3, 1.0, -0.8, 0.7):
                self.assertEqual(c_lerp(a_big, b_one, s), torch.lerp(a_big, b_one, s))
            self.assertEqual(cnt.frame_count, 1)

            torch._dynamo.reset()
            cnt_ip = CompileCounterWithBackend("inductor")
            c_lerp_ip = torch.compile(lambda a, b, s: a.lerp_(b, s), backend=cnt_ip)
            for s in (0.1, 0.2, 0.3, 1.0, -0.8, 0.7):
                x_ip = torch.tensor([1e30])
                ref_ip = x_ip.clone().lerp_(b_one, s)
                self.assertEqual(c_lerp_ip(x_ip, b_one, s), ref_ip)
            self.assertEqual(cnt_ip.frame_count, 1)

            # Mixed shape+float weight crossing 0.5 with AOTAutogradCache enabled
            # (same shape on both calls so the second call hits AOTAutogradCache
            # if _lerp_scalar emits an unguarded branch on weight >= 0.5).
            torch._dynamo.reset()
            c_mix = torch.compile(
                lambda x, y, s: torch.lerp(x, y, x.shape[0] * s / 8), backend="inductor"
            )
            for n, s in ((8, 0.125), (8, 1.0)):
                xm = torch.full((n,), 1e30)
                ym = torch.ones(n)
                self.assertEqual(c_mix(xm, ym, s), torch.lerp(xm, ym, n * s / 8))

    @torch._dynamo.config.patch(specialize_float=False)
    @inductor_config.patch("fx_graph_cache", True)
    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("force_disable_caches", False)
    @functorch_config.patch({"enable_autograd_cache": True})
    def test_unspecialized_float_untensorifiable_use_specializes(self):
        # https://github.com/pytorch/pytorch/issues/194976
        # torch.full's fill value cannot be tensorified while x * scale can.
        # The surviving use must force Dynamo to specialize and guard on the
        # float; specializing only in the joint graph poisons the
        # AOTAutogradCache with a baked-in value that is silently reused for
        # other values of scale.
        def fn(x, scale):
            return torch.full((3,), scale, device=x.device) + x * scale

        fn_opt = torch.compile(fn, backend="inductor")
        with fresh_cache():
            x = torch.randn(3)
            for scale in [0.5, 0.75, 1.0]:
                self.assertEqual(fn_opt(x, scale), fn(x, scale))

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    def test_tensorfiy_python_scalars_1(self):
        @torch.compile(backend="aot_eager")
        def f(x):
            y = x.sum()
            return x + y.item()

        dtypes = [torch.bfloat16, torch.float16, torch.float32, torch.float64]
        for dtype in dtypes:
            x = torch.ones(3, 3, dtype=dtype)
            self.assertEqual(f(x), x + x.sum().item())

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    def test_tensorfiy_python_scalars_2(self):
        @torch.compile(backend="aot_eager")
        def f(x):
            return x.item() * x.item() * torch.ones((), dtype=torch.float64)

        x = torch.tensor(1e20, dtype=torch.float32)
        self.assertEqual(
            f(x), x.item() * x.item() * torch.ones((), dtype=torch.float64)
        )

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    def test_tensorfiy_python_scalars_3(self):
        @torch.compile(backend="aot_eager")
        def f(x):
            y = x.item() * 101
            return y * torch.tensor([1], dtype=torch.float32)

        finfo_float16 = torch.finfo(torch.float16)
        x = torch.tensor([finfo_float16.max], dtype=torch.float16)
        self.assertEqual(f(x), x.item() * 101 * torch.tensor([1], dtype=torch.float32))

    @torch._dynamo.config.patch(specialize_float=False, assume_static_by_default=False)
    def test_unspec_float_input_f64(self):
        cnts = torch._dynamo.testing.CompileCounter()

        def f(x, y):
            return x + y

        cf = torch.compile(backend=cnts, fullgraph=True)(f)

        x = torch.zeros(3, dtype=torch.float64)
        # 17 digits of precision so unrepresentable in float32
        flt = 1.2345678901234567
        self.assertEqual(f(x, flt), cf(x, flt))

    @torch._dynamo.config.patch(specialize_float=False, assume_static_by_default=True)
    def test_unspec_float_output(self):
        cnts = torch._dynamo.testing.CompileCounter()

        def f(x, y):
            return x + 1, y * 2

        cf = torch.compile(backend=cnts, fullgraph=True)(f)
        x = torch.randn(3)

        self.assertEqual(f(x, 3.0), cf(x, 3.0))
        self.assertEqual(f(x, 4.0), cf(x, 4.0))
        self.assertEqual(f(x, 5.0), cf(x, 5.0))

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    def test_data_dependent_evaluate_expr_graph_break(self):
        cnts = torch._dynamo.testing.CompileCounter()

        # To ensure that the continuation frame is compiled,
        # have to write the test function in this funny way.
        # See https://github.com/pytorch/pytorch/issues/111918
        def test(y):
            if y > 2:
                return True
            else:
                return False

        @torch.compile(backend=cnts)
        def fn(x):
            x = x + 1
            y = x.item()
            if test(y):
                return x * 2
            else:
                return x * 3

        x = torch.tensor([3.0])
        fn(x)

        self.assertExpectedInline(cnts.frame_count, """2""")
        self.assertExpectedInline(cnts.op_count, """4""")

    def test_prune_torch_check(self):
        log_stream, ctx = logs_to_string("torch._dynamo.output_graph", "graph_code")

        @torch.compile(fullgraph=True, dynamic=True, backend="eager")
        def f(x, y):
            torch._check(y + 5 == 85)
            torch._check(x.size(0) == 80)

        with ctx():
            f(torch.randn(80, 100), 80)

        out = "\n".join(log_stream.getvalue().strip().split("\n")[3:]).strip()
        self.assertEqual(out.count("torch.ops.aten._assert_scalar.default"), 2)
        self.assertRegex(out, r"l_(y|args_1)_ \+ 5")
        self.assertRegex(out, r"l_(x|args_0)_\.size\(0\)")

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    def test_split_aot_autograd(self):
        @torch.compile(backend="aot_eager", fullgraph=True)
        def f(x, i):
            y, z = i.tolist()
            return torch.split(x, [y, z])

        print(f(torch.randn(10, requires_grad=True), torch.tensor([7, 3])))

    def test_bool_tensor_ctor(self):
        cnts = torch._dynamo.testing.CompileCounter()

        @torch.compile(backend=cnts, dynamic=True, fullgraph=True)
        def f(x):
            y = torch.empty((x.size(0) // 13) * 13)
            return torch.tensor(y.numel() == 0)

        self.assertTrue(f(torch.empty(8)).item())
        self.assertFalse(f(torch.empty(13)).item())

    @torch._dynamo.config.patch(error_on_recompile=True)
    def test_mark_unbacked(self):
        class TestModel(torch.nn.Module):
            def __init__(
                self,
            ):
                super().__init__()

            def forward(self, x: torch.Tensor, val: int) -> torch.Tensor:
                return x * 2

        main_model = TestModel()
        opt_model = torch.compile(main_model, mode="max-autotune", dynamic=True)  # noqa: UNSPECIFIED_BACKEND

        x1 = torch.rand(3, 5, 4, 8)
        x2 = torch.rand(1, 5, 4, 8)

        torch._dynamo.decorators.mark_unbacked(x1, 0)

        o1_ref = main_model(x1, 2)
        o1 = opt_model(x1, 2)
        self.assertEqual(o1_ref, o1)

        o1_2_ref = main_model(x2, 2)
        o1_2 = opt_model(x2, 2)
        self.assertEqual(o1_2_ref, o1_2)

    @torch._dynamo.config.patch(error_on_recompile=True)
    def test_mark_unbacked_refined_to_constant_is_not_guarded(self):
        # An unbacked input dim refined to a constant stays unguarded; the runtime
        # assert, not a recompile, rejects a different size.
        @torch.compile(backend="eager", fullgraph=True)
        def f(x):
            torch._check(x.shape[0] == 10)
            return x + 1

        x = torch.randn(10)
        torch._dynamo.decorators.mark_unbacked(x, 0)
        self.assertEqual(f(x), x + 1)

        bad = torch.randn(5)
        torch._dynamo.decorators.mark_unbacked(bad, 0)
        with self.assertRaisesRegex(RuntimeError, "u0") as cm:
            f(bad)
        self.assertNotIsInstance(cm.exception, torch._dynamo.exc.RecompileError)

    @torch._dynamo.config.patch(error_on_recompile=True)
    def test_mark_unbacked_channels_last(self):
        class TestModel(torch.nn.Module):
            def __init__(
                self,
            ):
                super().__init__()

            def forward(self, x: torch.Tensor, val: int) -> torch.Tensor:
                return x * 2

        main_model = TestModel()
        opt_model = torch.compile(main_model, mode="max-autotune", dynamic=True)  # noqa: UNSPECIFIED_BACKEND

        x1 = torch.rand(3, 5, 4, 8).to(memory_format=torch.channels_last)
        x2 = torch.rand(1, 5, 4, 8).to(memory_format=torch.channels_last)

        torch._dynamo.decorators.mark_unbacked(x1, 0)

        o1_ref = main_model(x1, 2)
        o1 = opt_model(x1, 2)
        self.assertEqual(o1_ref, o1)

        o1_2_ref = main_model(x2, 2)
        o1_2 = opt_model(x2, 2)
        self.assertEqual(o1_2_ref, o1_2)

    def test_float_guard_source_on_recompile(self):
        # Regression test: when a float attribute triggers recompilation and
        # becomes dynamic, the guard produced by produce_guards_verbose should
        # have a proper source annotation, not "(unknown source)".
        cache = {}

        class Module(torch.nn.Module):
            def __init__(self, key: float):
                super().__init__()
                self.key = key
                cache[key] = torch.randn(16)

            def forward(self, x):
                return x + cache[self.key]

        x = torch.randn(16)
        log_stream, ctx = logs_to_string("torch._dynamo.guards", "guards")
        with ctx():
            for key in [1.0, 2.0, 3.0]:
                model = torch.compile(Module(key))  # noqa: UNSPECIFIED_BACKEND
                model(x)

        guard_log = log_stream.getvalue()
        self.assertNotIn("unknown source", guard_log)

    @parametrize("backend", ["inductor", "aot_eager"])
    @torch._dynamo.config.patch(specialize_float=False, assume_static_by_default=False)
    def test_unspecialized_float_foreach_add_cpu_low_precision(self, backend):
        # Eager CPU add rounds the scalar to bf16/fp16, so the float specializes and
        # compiled add matches eager bitwise. In bf16, eager [-2.0] + 2.003 is 0.0;
        # an unrounded fp32 scalar would give 0.003.
        for dtype in (torch.bfloat16, torch.float16):
            torch._dynamo.reset()
            cnt = CompileCounterWithBackend(backend)
            compiled_add = torch.compile(
                lambda xs, s: torch._foreach_add(xs, s), backend=cnt
            )
            xs = [torch.tensor([-2.0, 1.0], dtype=dtype)]
            for s in (2.003, 0.37, 2.9):
                self.assertEqual(
                    compiled_add(xs, s), torch._foreach_add(xs, s), atol=0, rtol=0
                )
            self.assertGreater(cnt.frame_count, 1)


class UnspecTestsDevice(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @onlyAccelerator
    @torch._dynamo.config.patch(assume_static_by_default=False)
    @requires_capabilities(Capability.attention.mem_efficient_attention)
    def test_no_recompilations_with_efficient_attention(self, device):
        def fn(q, k, v, attn_mask):
            from torch.nn.attention import sdpa_kernel, SDPBackend
            from torch.nn.functional import scaled_dot_product_attention

            with sdpa_kernel(backends=[SDPBackend.EFFICIENT_ATTENTION]):
                return scaled_dot_product_attention(
                    q, k, v, attn_mask=attn_mask, scale=1.0
                )

        def make_q_k_v_mask(batch, num_heads, head_dim, seq_len_kv):
            from collections import namedtuple
            from functools import partial

            dtype = torch.float16
            make_tensor = partial(
                torch.rand, device=device, dtype=dtype, requires_grad=True
            )
            seq_len_q = 64
            SdpaShape = namedtuple(
                "Sdpa_Shape", ["batch", "num_heads", "seq_len", "head_dim"]
            )
            query = make_tensor(SdpaShape(batch, num_heads, seq_len_q, head_dim))
            kv_shape = SdpaShape(batch, num_heads, seq_len_kv, head_dim)
            key, value = make_tensor(kv_shape), make_tensor(kv_shape)
            mask = torch.randn(
                (batch, num_heads, seq_len_q, seq_len_kv), device=device, dtype=dtype
            )

            return query, key, value, mask

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts)

        q, k, v, mask = make_q_k_v_mask(16, 16, 64, 15)
        opt_fn(q, k, v, mask)

        q, k, v, mask = make_q_k_v_mask(16, 16, 64, 16)
        opt_fn(q, k, v, mask)

        self.assertEqual(cnts.frame_count, 1)

    def test_builtin_functions_on_device(self, device):
        def fn(x, scaler):
            m = torch.nn.ReLU()
            m.to(device)
            y = m(x) * scaler
            return y

        x = torch.randn([3, 6], device=device)
        scaler = 0.23  # 0.23 is unspecialized
        ref = fn(x, scaler)
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts)
        res = opt_fn(x, scaler)
        self.assertTrue(same(ref, res))
        self.assertEqual(ref.device, res.device)

    @parametrize("backend", ["inductor", "aot_eager"])
    @torch._dynamo.config.patch(specialize_float=False, assume_static_by_default=False)
    def test_unspecialized_float_foreach_scalar_tensorify(self, device, backend):
        # foreach mul/add, functional and in-place, with a new float each call
        # compile once and match eager bitwise. A [fp32, fp64] list needs two
        # scalar dtypes, so it specializes the float and recompiles per value.
        if (
            backend == "inductor"
            and torch.device(device).type != "cpu"
            and not has_triton_for_device(device)
        ):
            self.skipTest("requires Triton")

        def inplace(op):
            def fn(xs, s):
                ys = [x.clone() for x in xs]
                op(ys, s)
                return ys

            return fn

        ops = {
            "mul": lambda xs, s: torch._foreach_mul(xs, 1.0 - s * 0.1),
            "add": lambda xs, s: torch._foreach_add(xs, -s),
            "mul_": inplace(lambda ys, s: torch._foreach_mul_(ys, 1.0 - s * 0.1)),
            "add_": inplace(lambda ys, s: torch._foreach_add_(ys, -s)),
        }
        self._check_foreach_scalar_tensorify(device, backend, ops)

    @parametrize("backend", ["inductor", "aot_eager"])
    @torch._dynamo.config.patch(specialize_float=False, assume_static_by_default=False)
    def test_unspecialized_float_foreach_div_tensorify(self, device, backend):
        # Eager CUDA multiplies by the fp64 reciprocal; CPU and slow-path
        # backends divide. XPU's eager div kernel lives out-of-tree, so check
        # accuracy and frame counts there without pinning 1-ULP rounding.
        if (
            backend == "inductor"
            and torch.device(device).type != "cpu"
            and not has_triton_for_device(device)
        ):
            self.skipTest("requires Triton")

        def inplace_div(xs, s):
            ys = [x.clone() for x in xs]
            torch._foreach_div_(ys, s * 3.0)
            return ys

        ops = {
            "div": lambda xs, s: torch._foreach_div(xs, s * 3.0),
            "div_": inplace_div,
        }
        self._check_foreach_scalar_tensorify(
            device, backend, ops, exact=torch.device(device).type != "xpu"
        )

        # Special divisors match eager bitwise too, -0.0 included (nan specializes).
        torch._dynamo.reset()
        xs = [torch.randn(64, device=device) * 3]
        cnt = CompileCounterWithBackend(backend)
        compiled_div = torch.compile(
            lambda xs, s: torch._foreach_div(xs, s), backend=cnt, fullgraph=True
        )
        for s in (0.0, -0.0, math.inf, -math.inf, math.nan):
            self.assertEqual(
                compiled_div(xs, s), torch._foreach_div(xs, s), atol=0, rtol=0
            )
        self.assertEqual(cnt.frame_count, 2)

    def _check_foreach_scalar_tensorify(self, device, backend, ops, *, exact=True):
        dtype_lists = [
            [torch.float32],
            [torch.float64],
            [torch.float32, torch.float64],
            [torch.bfloat16],
            [torch.float16],
            [torch.bfloat16, torch.float32],
        ]
        scalars = (0.0013, 0.37, 2.9)
        # On ROCm, fp16 mul can differ from eager in the last bit.
        exact = exact and not (TEST_WITH_ROCM and device != "cpu")
        tol = {"atol": 0, "rtol": 0} if exact else {}
        for (name, op), dtypes in itertools.product(ops.items(), dtype_lists):
            # On CPU, bf16/fp16 foreach add specializes (see
            # test_unspecialized_float_foreach_add_cpu_low_precision), and eager
            # in-place mul rounds the scalar while the functionalized graph does not.
            low_precision = torch.bfloat16 in dtypes or torch.float16 in dtypes
            if device == "cpu" and low_precision and name in ("add", "add_", "mul_"):
                continue

            torch._dynamo.reset()
            cnt = CompileCounterWithBackend(backend)
            compiled_op = torch.compile(op, backend=cnt)
            xs = [torch.randn(64, device=device, dtype=dtype) * 3 for dtype in dtypes]
            for s in scalars:
                with self.subTest(op=name, dtypes=dtypes, scalar=s):
                    self.assertEqual(compiled_op(xs, s), op(xs, s), **tol)

            with self.subTest(op=name, dtypes=dtypes):
                if dtypes == [torch.float32, torch.float64]:
                    self.assertGreater(cnt.frame_count, 1)
                else:
                    self.assertEqual(cnt.frame_count, 1)

    @parametrize("backend", ["inductor", "aot_eager"])
    @torch._dynamo.config.patch(specialize_float=False, assume_static_by_default=False)
    def test_unspecialized_float_foreach_scalar_keeps_eager_dtype(
        self, device, backend
    ):
        # With an fp32 0-d scalar these lists would return fp32, so the float
        # specializes: a 0-d bf16/fp16 entry, and int/bool entries under a
        # bf16/fp16 default dtype (int32 * 0.37 is the default dtype in eager).
        if (
            backend == "inductor"
            and torch.device(device).type != "cpu"
            and not has_triton_for_device(device)
        ):
            self.skipTest("requires Triton")

        cases = (
            (
                torch.float32,
                [
                    torch.tensor(1.2345, device=device, dtype=torch.bfloat16),
                    torch.randn(8, device=device, dtype=torch.bfloat16),
                ],
            ),
            (torch.float32, [torch.tensor(1.2345, device=device, dtype=torch.float16)]),
            (torch.bfloat16, [torch.arange(8, device=device, dtype=torch.int32)]),
            (torch.float16, [torch.arange(8, device=device) % 2 == 0]),
        )
        ops = {
            "mul": lambda xs, s: torch._foreach_mul(xs, s),
            "add": lambda xs, s: torch._foreach_add(xs, s),
            "div": lambda xs, s: torch._foreach_div(xs, s),
        }
        for (default_dtype, xs), (name, op) in itertools.product(cases, ops.items()):
            dtypes = [x.dtype for x in xs]
            with (
                self.subTest(op=name, dtypes=dtypes, default_dtype=default_dtype),
                set_default_dtype(default_dtype),
            ):
                torch._dynamo.reset()
                cnt = CompileCounterWithBackend(backend)
                compiled_op = torch.compile(op, backend=cnt, fullgraph=True)
                for s in (0.37, 2.9):
                    out, expected = compiled_op(xs, s), op(xs, s)
                    self.assertEqual(
                        [t.dtype for t in out], [t.dtype for t in expected]
                    )
                    self.assertEqual(out, expected)
                self.assertGreater(cnt.frame_count, 1)

    @onlyAccelerator
    @parametrize("backend", ["inductor", "aot_eager"])
    @torch._dynamo.config.patch(
        specialize_float=False,
        assume_static_by_default=False,
        capture_scalar_outputs=True,
    )
    def test_unspecialized_float_foreach_scalar_from_device_item(self, device, backend):
        # A float from a device tensor's `.item()` would become a 0-d device
        # tensor. A CPU list can't take one, and eager rounds one to a bf16/fp16
        # entry's dtype (70000 -> inf in fp16): the op keeps its Python scalar.
        if backend == "inductor" and not has_triton_for_device(device):
            self.skipTest("requires Triton")

        ops = {
            "mul": lambda xs, t: torch._foreach_mul(xs, t.item()),
            "add": lambda xs, t: torch._foreach_add(xs, t.item()),
            "div": lambda xs, t: torch._foreach_div(xs, t.item()),
        }
        lists = (
            ("cpu", [torch.float32]),
            (device, [torch.float32]),
            (device, [torch.float16]),
            (device, [torch.bfloat16]),
            (device, [torch.bfloat16, torch.float32]),
        )
        device_type = torch.device(device).type
        for (name, op), (list_device, dtypes) in itertools.product(ops.items(), lists):
            values = torch.cat([torch.tensor([1e-4, 1.0, 3.0]), torch.randn(61) * 3])
            xs = [values.to(device=list_device, dtype=dtype) for dtype in dtypes]
            torch._dynamo.reset()
            cnt = CompileCounterWithBackend(backend)
            compiled_op = torch.compile(op, backend=cnt, fullgraph=True)
            for value in (0.37, 2.9, 70000.0):
                t = torch.tensor(value, device=device)
                with self.subTest(
                    op=name, list_device=list_device, dtypes=dtypes, scalar=value
                ):
                    # XPU's eager div kernel lives out-of-tree and may round differently.
                    # On ROCm, fp16 mul and fp32 div differ from eager in the last bit.
                    exact = not (
                        (device_type == "xpu" and name == "div")
                        or (TEST_WITH_ROCM and list_device != "cpu")
                    )
                    tol = {"atol": 0, "rtol": 0} if exact else {}
                    self.assertEqual(compiled_op(xs, t), op(xs, t), **tol)
            self.assertEqual(cnt.frame_count, 1)


instantiate_device_type_tests(UnspecTestsDevice, globals(), allow_xpu=True)

if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
