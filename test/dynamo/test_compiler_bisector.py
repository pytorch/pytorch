# Owner(s): ["module: dynamo"]

import os
from contextlib import contextmanager
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
import torch._prims_common as utils
from torch._dynamo.utils import preserve_rng_state
from torch._inductor import config
from torch._inductor.compiler_bisector import CompilerBisector
from torch._inductor.custom_graph_pass import CustomGraphPass
from torch._inductor.test_case import TestCase
from torch.library import _scoped_library, Library
from torch.testing._internal.common_device_type import (
    instantiate_device_type_tests,
    skipIf,
)
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
)
from torch.utils._triton import has_triton, has_triton_for_device


aten = torch.ops.aten


f32 = torch.float32
i64 = torch.int64
i32 = torch.int32


@instantiate_parametrized_tests
class TestCompilerBisector(TestCase):
    hw_classification = HardwareClassification.GENERIC

    test_ns = "_test_bisector"

    def tearDown(self):
        if hasattr(torch.ops, self.test_ns):
            delattr(torch.ops, self.test_ns)
        if hasattr(self, "lib"):
            self.lib._destroy()

    def get_op(self, name):
        return getattr(getattr(torch.ops, self.test_ns), name).default

    def get_lib(self):
        lib = Library(self.test_ns, "FRAGMENT")  # noqa: SCOPED_LIBRARY
        self.lib = lib
        return lib

    def test_pre_grad(self):
        import operator

        from torch._inductor import config

        # similar setup to test_joint_graph
        class CustomPrePass(CustomGraphPass):
            def __call__(self, graph: torch.fx.Graph):
                nodes = graph.find_nodes(op="call_function", target=operator.add)
                if len(nodes) != 1:
                    raise AssertionError(f"Expected 1 node, got {len(nodes)}")
                args = list(nodes[0].args)
                args[1] = 2
                nodes[0].args = tuple(args)

            def uuid(self):
                return hash("TestCompilerBisector.test_pre_grad.pass_class")

        def foo(x):
            return x + 1

        def test_fn():
            torch._dynamo.reset()

            inp = torch.rand([10])

            out = foo(inp)
            out_c = torch.compile(foo)(inp)  # noqa: UNSPECIFIED_BACKEND

            return torch.allclose(out, out_c)

        with config.patch(pre_grad_custom_pass=CustomPrePass()):
            out = CompilerBisector.do_bisect(test_fn)
        self.assertEqual(out.backend, "inductor")
        self.assertEqual(out.subsystem, "pre_grad_passes")
        self.assertEqual(out.bisect_number, 3)
        self.assertTrue("pre_grad_custom_pass" in out.debug_info)

    def test_crossref(self):
        with _scoped_library(self.test_ns, "FRAGMENT") as lib:
            lib.define("foo(Tensor x) -> Tensor")
            op = self.get_op("foo")

            class Foo(torch.autograd.Function):
                @staticmethod
                def forward(ctx, x):
                    # Emulate AutoDispatchBelowADInplaceOrView, which is not bound into python
                    with torch._C._AutoDispatchBelowAutograd():
                        with torch._C._ExcludeDispatchKeyGuard(
                            torch._C.DispatchKeySet(
                                torch._C.DispatchKey.ADInplaceOrView
                            )
                        ):
                            return op(x)

                @staticmethod
                def backward(ctx, gx):
                    return gx

            def foo_impl(x):
                return x.view_as(x).clone()

            def foo_meta(x):
                return x.view_as(x)

            lib.impl("foo", Foo.apply, "Autograd")
            lib.impl("foo", foo_impl, "CPU")
            lib.impl("foo", foo_meta, "Meta")

            x = torch.tensor(3.14159 / 3, requires_grad=True)

            def test_fn():
                torch._dynamo.reset()

                try:
                    torch.testing.assert_close(torch.compile(op)(x), op(x))  # noqa: UNSPECIFIED_BACKEND
                except Exception:
                    return False
                return True

            out = CompilerBisector.do_bisect(test_fn)
            self.assertEqual(out.backend, "aot_eager_decomp_partition_crossref")

    def test_eager_backend(self):
        # should indicate problem with first backend
        def test_fn():
            return False

        out = CompilerBisector.do_bisect(test_fn)
        self.assertEqual(out.backend, "eager")
        self.assertEqual(out.subsystem, None)

    def test_end_ignores_env_dir(self):
        import subprocess
        import sys

        with TemporaryDirectory() as directory:
            cache = Path(directory, "cache")
            manual = cache / "bisect" / "bisect_status.txt"
            manual.parent.mkdir(parents=True)
            manual.write_text("backend=eager\nsubsystem=\n")
            unrelated = Path(directory, "bisect", "bisect_status.txt")
            unrelated.parent.mkdir()
            unrelated.write_text("preserve")
            env = dict(
                os.environ,
                TORCH_BISECT_DIR=directory,
                TORCHINDUCTOR_CACHE_DIR=str(cache),
            )

            subprocess.run(
                [sys.executable, "-m", "torch._inductor.compiler_bisector", "end"],
                env=env,
                capture_output=True,
                text=True,
                check=True,
                timeout=60,
            )

            self.assertEqual(unrelated.read_text(), "preserve")
            self.assertFalse(manual.parent.exists())

    def test_run_session_cleanup(self):
        import subprocess
        import sys
        import textwrap

        probe = textwrap.dedent("""\
            import sys
            from pathlib import Path
            from torch._inductor.compiler_bisector import CompilerBisector
            from torch._inductor.utils import fresh_cache

            with fresh_cache():
                session = Path(CompilerBisector.get_dir())
                status = session / "bisect_status.txt"
                if status.read_text() != "backend=eager\\nsubsystem=\\n":
                    raise RuntimeError("probe cannot read parent state")
                print(f"session={session}", flush=True)
            sys.exit(1)
            """)
        with TemporaryDirectory() as directory:
            manual = Path(directory, "bisect", "bisect_status.txt")
            manual.parent.mkdir()
            manual.write_text("manual session")
            unrelated = Path(directory, "unrelated")
            unrelated.write_text("preserve")
            env = dict(
                os.environ,
                TORCH_BISECT_DIR=directory,
                TORCHINDUCTOR_CACHE_DIR=directory,
            )
            output = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "torch._inductor.compiler_bisector",
                    "run",
                    sys.executable,
                    "-c",
                    probe,
                ],
                env=env,
                capture_output=True,
                text=True,
                check=True,
                timeout=60,
            )

            self.assertIn("BisectionResult(backend='eager'", output.stdout)
            lines = output.stdout.splitlines()
            paths = [line[8:] for line in lines if line.startswith("session=")]
            self.assertEqual(len(paths), 1)
            self.assertFalse(Path(paths[0]).parent.exists())
            self.assertEqual(manual.read_text(), "manual session")
            self.assertEqual(unrelated.read_text(), "preserve")

    @parametrize("outcome", ["return", "exception", "interrupt"])
    def test_session_cleanup(self, outcome):
        with (
            TemporaryDirectory() as directory,
            patch.dict(
                os.environ,
                {"TORCHINDUCTOR_CACHE_DIR": directory, "TORCH_BISECT_DIR": directory},
            ),
        ):
            manual = Path(directory, "bisect", "bisect_status.txt")
            manual.parent.mkdir()
            manual.write_text("backend=eager\n")
            unrelated = Path(directory, "unrelated")
            unrelated.write_text("preserve")
            original_cache = CompilerBisector.in_process_cache
            original_enabled = CompilerBisector.bisection_enabled
            session = None
            errors = {"exception": RuntimeError, "interrupt": KeyboardInterrupt}
            error = errors.get(outcome)

            def repro():
                nonlocal session
                session = Path(CompilerBisector.get_dir())
                if error is not None:
                    raise error("probe failed")
                return False

            if error is None:
                result = CompilerBisector.do_bisect(repro)
                self.assertEqual(result.backend, "eager")
            else:
                with self.assertRaisesRegex(error, "probe failed"):
                    CompilerBisector.do_bisect(repro)

            self.assertIsNotNone(session)
            self.assertFalse(session.parent.exists())
            self.assertEqual(manual.read_text(), "backend=eager\n")
            self.assertEqual(unrelated.read_text(), "preserve")
            self.assertEqual(CompilerBisector.in_process_cache, original_cache)
            self.assertEqual(CompilerBisector.bisection_enabled, original_enabled)

    def test_config_change_only_parses_literals(self):
        with TemporaryDirectory() as tmpdir:
            config_path = f"{tmpdir}/inductor/test_config.txt"
            with patch.object(CompilerBisector, "get_dir", return_value=tmpdir):
                CompilerBisector.write_lines_to_file(config_path, ["value=True\n"])
                with (
                    patch.object(
                        CompilerBisector, "get_backend", return_value="inductor"
                    ),
                    patch.object(
                        CompilerBisector, "get_subsystem", return_value="test"
                    ),
                ):
                    self.assertEqual(
                        CompilerBisector.get_config_change("inductor"), {"value": True}
                    )

                    CompilerBisector.write_lines_to_file(
                        config_path, ["value=__import__('os').system('false')\n"]
                    )
                    with self.assertRaises(ValueError):
                        CompilerBisector.get_config_change("inductor")


class TestCompilerBisectorDevice(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    def setUp(self):
        if not has_triton_for_device(self.device_type):
            self.skipTest(f"requires Triton on {self.device_type}")
        super().setUp()

    def test_bisect_run_debuginfo(self, device):
        import subprocess
        import sys
        from pathlib import Path
        from unittest.mock import patch

        test_file = (
            Path(__file__).resolve().parent / "_test_compiler_bisector_run_helper.py"
        )
        # Minimize test runtime by searching only the subsystem that's broken.
        with patch.dict(
            os.environ,
            {
                "TORCH_BISECT_BACKEND": "aot_eager_decomp_partition",
                "TORCH_BISECT_TEST_DEVICE": device,
            },
        ):
            output = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "torch._inductor.compiler_bisector",
                    "run",
                    sys.executable,
                    str(test_file),
                    device,
                ],
                stdout=subprocess.PIPE,
                check=True,
                text=True,
                timeout=300,
            )
        expected_result = (
            "Debug info: <OpOverload(op='aten.exponential', overload='default')>"
        )
        self.assertIn(expected_result, output.stdout)

    def test_bad_lowering(self, device):
        def test_fn():
            torch._dynamo.reset()
            with config.patch("triton.inject_relu_bug_TESTING_ONLY", "accuracy"):

                def my_func(x):
                    return ((x * -1) - 0.01).relu()

                inp = torch.rand([100], device=device)

                return torch.allclose(torch.compile(my_func)(inp), my_func(inp))  # noqa: UNSPECIFIED_BACKEND

        out = CompilerBisector.do_bisect(test_fn)
        self.assertEqual(out.backend, "inductor")
        self.assertEqual(out.subsystem, "lowerings")
        self.assertEqual(out.bisect_number, 2)
        self.assertTrue("relu" in out.debug_info)

    @config.patch(
        {
            "test_configs.bisect_pre_grad_graph": True,
            "test_configs.bisect_keep_custom_backend_for_inductor": True,
        }
    )
    def test_bisect_pre_grad_graph(self, device):
        def f(x):
            for _ in range(5):
                x = x + 1
            return x.relu()

        class MyBackend:
            def __call__(self, gm, example_inputs):
                node_idx = 0

                def node_to_graph_id(node):
                    nonlocal node_idx
                    out = 0 if node_idx < 3 else 1
                    node_idx += 1
                    return out

                split_gm = torch.fx.passes.split_module.split_module(
                    gm, None, node_to_graph_id, keep_original_order=True
                )

                for name, submod in split_gm.named_modules():
                    if "submod_" in name:
                        # the test case is simple enough that using
                        # the original example_inputs works for sub
                        # module
                        submod.forward = torch._inductor.standalone_compile(
                            submod,
                            example_inputs,
                            dynamic_shapes="from_example_inputs",
                            options={},
                        )

                return split_gm

        def test_fn():
            torch._dynamo.reset()

            x = torch.randn(1024, device=device)
            with config.patch("triton.inject_relu_bug_TESTING_ONLY", "accuracy"):
                opt_f = torch.compile(f, backend=MyBackend())
                return torch.allclose(opt_f(x), f(x))

        out = CompilerBisector.do_bisect(test_fn)
        self.assertEqual(out.backend, "inductor")
        self.assertEqual(out.subsystem, "pre_grad_graph")
        self.assertEqual(out.bisect_number, 1)

    def test_bad_decomp(self, device):
        import_module("torch._inductor.compile_fx")

        def bad_exp_decomp(self, rate=1, generator=None):
            if generator is not None:
                raise AssertionError("Expected generator to be None")
            torch._check(
                not utils.is_complex_dtype(self.dtype)
                and not utils.is_integer_dtype(self.dtype)
                and not utils.is_boolean_dtype(self.dtype),
                lambda: (
                    f"Exponential distribution is a continuous probability distribution. \
                dtype must be a floating point but you specified {self.dtype}"
                ),
            )
            torch._check(
                rate > 0.0,
                lambda: f"exponential_ expects lambda > 0.0, but found lambda={rate}",
            )
            return torch.rand_like(self) * float("nan")

        @contextmanager
        def patch_exp_decomp():
            from torch._inductor.compile_fx import select_decomp_table as old_decomp

            def get_decomp():
                out = old_decomp()
                out = out.copy()
                out[aten.exponential.default] = bad_exp_decomp
                return out

            torch._inductor.compile_fx.select_decomp_table = get_decomp
            try:
                yield

            finally:
                torch._inductor.compile_fx.select_decomp_table = old_decomp

        def vq(x):
            return (x + 3).exponential_() * 10.5

        def test_fn():
            torch._dynamo.reset()
            with patch_exp_decomp():
                vq_compiled = torch.compile(vq)  # noqa: UNSPECIFIED_BACKEND
                x = torch.randn(4, 400, 256, device=device)
                with torch._dynamo.utils.preserve_rng_state():
                    vq(x)
                out_compiled = vq_compiled(x)

            return not out_compiled.isnan().any()

        out = CompilerBisector.do_bisect(test_fn)
        self.assertEqual(out.backend, "aot_eager_decomp_partition")
        self.assertEqual(out.subsystem, "decomposition")
        self.assertEqual(out.bisect_number, 1)
        self.assertTrue("aten.exponential" in out.debug_info)

    def test_joint_graph(self, device):
        class CustomPostPass(CustomGraphPass):
            def __call__(self, graph: torch.fx.Graph):
                nodes = graph.find_nodes(
                    op="call_function", target=torch.ops.aten.add.Tensor
                )
                if len(nodes) != 1:
                    raise AssertionError(f"Expected 1 node, got {len(nodes)}")
                args = list(nodes[0].args)
                args[1] = 2
                nodes[0].args = tuple(args)

            def uuid(self):
                return hash("TestCompilerBisectorDevice.test_joint_graph.pass_class")

        def foo(x):
            return x + 1

        def test_fn():
            torch._dynamo.reset()

            inp = torch.rand([10], device=device)

            out = foo(inp)
            out_c = torch.compile(foo)(inp)  # noqa: UNSPECIFIED_BACKEND

            return torch.allclose(out, out_c)

        with config.patch(joint_custom_post_pass=CustomPostPass()):
            out = CompilerBisector.do_bisect(test_fn)
        self.assertEqual(out.backend, "inductor")
        self.assertEqual(out.subsystem, "joint_graph_passes")
        self.assertEqual(out.bisect_number, 5)
        self.assertTrue("joint_custom_post_pass" in out.debug_info)

    def test_emulate_precision_casts(self, device):
        def test_fn():
            torch._dynamo.reset()

            def calculate_scale(inp):
                amax = torch.abs(torch.max(inp))
                scale = 448.0 / torch.clamp(amax, min=1e-12)
                scale = scale.to(torch.float32)
                return scale

            dtype = torch.bfloat16
            torch.manual_seed(0)
            inp = torch.randn(16, 16, 768, dtype=dtype, device=device)
            eager_scale = calculate_scale(inp)
            compile_scale = torch.compile(calculate_scale)(inp)  # noqa: UNSPECIFIED_BACKEND

            return torch.equal(eager_scale, compile_scale)

        out = CompilerBisector.do_bisect(test_fn)
        self.assertEqual(out.backend, "inductor")
        self.assertEqual(out.subsystem, "inductor_emulate_precision_casts")


# mode="reduce-overhead" exercises CUDA cudagraphs, which XPU does not
# support, so this test stays device-specific rather than joining the
# accelerator-wide TestCompilerBisectorDevice class.
class TestCompilerBisectorCuda(TestCase):
    hw_classification = HardwareClassification.CUDA

    @skipIf(not has_triton(), "requires triton", device_type=("cuda"))
    def test_cudagraph_bisect_max(self, device):
        """Test that cudagraph bisector can limit number of cudagraphed graphs."""
        from unittest.mock import patch

        from torch._dynamo.utils import counters
        from torch._inductor.compiler_bisector import get_env_val

        def foo(x):
            return x + 1

        def bar(x):
            return x * 2

        env = {
            "TORCH_BISECT_BACKEND": "inductor",
            "TORCH_BISECT_SUBSYSTEM": "cudagraphs",
            "TORCH_BISECT_MAX": "0",
        }

        with patch.dict(os.environ, env):
            get_env_val.cache_clear()
            CompilerBisector.reset_counters()
            torch._dynamo.reset()
            counters.clear()
            CompilerBisector.bisection_enabled = True
            try:
                foo_c = torch.compile(foo, mode="reduce-overhead")  # noqa: UNSPECIFIED_BACKEND
                bar_c = torch.compile(bar, mode="reduce-overhead")  # noqa: UNSPECIFIED_BACKEND
                x = torch.randn(10, device=device)
                foo_c(x)
                bar_c(x)

                # With max=0, all graphs should be skipped
                self.assertGreater(counters["inductor"]["cudagraph_skips"], 0)
            finally:
                CompilerBisector.bisection_enabled = False
                get_env_val.cache_clear()


instantiate_device_type_tests(
    TestCompilerBisectorDevice, globals(), except_for="cpu", allow_xpu=True
)
instantiate_device_type_tests(TestCompilerBisectorCuda, globals(), only_for="cuda")


class TestCompilerBisectorRNG(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @skipIf(not has_triton(), "requires triton", device_type=("cuda", "xpu"))
    def test_rng(self, device):
        def foo():
            return torch.rand([10], device=device) + 1

        def test_fn():
            torch._dynamo.reset()

            with preserve_rng_state():
                out = foo()
            with preserve_rng_state():
                out_c = torch.compile(foo)()  # noqa: UNSPECIFIED_BACKEND

            return torch.allclose(out, out_c)

        out = CompilerBisector.do_bisect(test_fn)
        self.assertEqual(out.backend, "inductor")
        self.assertEqual(out.subsystem, "inductor_fallback_random")
        self.assertTrue("inductor_fallback_random" in out.debug_info)


instantiate_device_type_tests(
    TestCompilerBisectorRNG, globals(), except_for="cpu", allow_xpu=True
)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
