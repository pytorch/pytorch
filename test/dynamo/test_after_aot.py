# Owner(s): ["module: dynamo"]

import contextlib
import importlib
import io
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch._dynamo.test_case
from torch._dynamo.repro import after_aot
from torch._dynamo.repro.after_aot import (
    _extract_distributed_info,
    _get_compile_args,
    InputReader,
    InputWriter,
    repro_common,
    repro_minify,
    repro_run,
    save_graph_repro,
)
from torch._functorch.fx_minifier import MinifierSanityCheckFailed
from torch._higher_order_ops.triton_kernel_wrap import kernel_side_table
from torch.fx.experimental.proxy_tensor import make_fx
from torch.fx.experimental.symbolic_shapes import (
    find_symbol_binding_fx_nodes,
    free_symbols,
)
from torch.testing._internal.common_device_type import (
    instantiate_device_type_tests,
    IS_FLEX_ATTENTION_CUDA_PLATFORM_SUPPORTED,
    IS_FLEX_ATTENTION_XPU_PLATFORM_SUPPORTED,
    onlyAccelerator,
)
from torch.testing._internal.common_utils import (
    decorateIf,
    HardwareClassification,
    instantiate_parametrized_tests,
    IS_FBCODE,
    parametrize,
)
from torch.utils._traceback import report_compile_source_on_error
from torch.utils._triton import has_triton


def _insert_live_dtype_node(gm):
    """Route the add through a runtime torch.dtype so the graph keeps a node
    whose meta["val"] is a dtype rather than a tensor or SymInt."""
    x_node = next(n for n in gm.graph.nodes if n.op == "placeholder")
    add_node = next(n for n in gm.graph.nodes if n.target is torch.ops.aten.add.Tensor)
    with gm.graph.inserting_before(add_node):
        dtype_node = gm.graph.call_function(
            torch.ops.aten.result_type.Tensor, (x_node, x_node)
        )
        dtype_node.meta["val"] = torch.float32
        cast_node = gm.graph.call_function(
            torch.ops.aten._to_copy.default, (x_node,), {"dtype": dtype_node}
        )
        cast_node.meta["val"] = x_node.meta["val"]
    add_node.args = (cast_node, *add_node.args[1:])
    gm.recompile()
    return gm


def strip_trailing_whitespace(r):
    return "\n".join([l.rstrip() for l in r.split("\n")])


def _make_test_graph():
    args = [torch.randn(4)]

    def f(x):
        return (x.sin(),)

    return make_fx(f)(*args), args


def _make_flex_attention_graphs(device="cpu", *, D=16):
    from torch._dynamo._trace_wrapped_higher_order_op import TransformGetItemToIndex
    from torch._higher_order_ops.flex_attention import (
        create_fw_bw_graph,
        flex_attention as flex_attention_hop,
        flex_attention_backward as flex_attention_backward_hop,
    )
    from torch.nn.attention.flex_attention import create_block_mask

    B, H, S = 1, 2, 128
    q, k, v = (torch.randn(B, H, S, D, device=device) for _ in range(3))
    bias = torch.randn(S, device=device)
    scale = D**-0.5
    fwd_opts = {
        "BACKEND": "AUTO",
        "PRESCALE_QK": False,
        "ROWS_GUARANTEED_SAFE": False,
        "BLOCKS_ARE_CONTIGUOUS": False,
        "WRITE_DQ": True,
        "OUTPUT_LOGSUMEXP": False,
        "OUTPUT_MAX": False,
    }
    bwd_opts = {**fwd_opts, "OUTPUT_LOGSUMEXP": True}

    def score_mod(score, b, h, q_idx, kv_idx, bias):
        return score + bias[kv_idx]

    bm_tuple = create_block_mask(
        lambda b, h, q_idx, kv_idx: q_idx >= kv_idx, B, H, S, S, device=device
    ).as_tuple()
    bm_idxs = [i for i, x in enumerate(bm_tuple) if isinstance(x, torch.Tensor)]
    bm_tensors = [bm_tuple[i] for i in bm_idxs]

    def rebuild_bm(ts):
        out = list(bm_tuple)
        for i, t in zip(bm_idxs, ts):
            out[i] = t
        return tuple(out)

    def fwd_fn(q, k, v, bias, *ts):
        return (
            flex_attention_hop(
                q, k, v, score_mod, rebuild_bm(ts), scale, fwd_opts, (bias,), ()
            )[0],
        )

    fwd_args = [q, k, v, bias, *bm_tensors]
    fwd_gm = make_fx(fwd_fn, tracing_mode="fake")(*fwd_args)
    fwd_gm.graph.eliminate_dead_code()
    fwd_gm.recompile()

    out, lse, _ = flex_attention_hop(
        q, k, v, score_mod, bm_tuple, scale, bwd_opts, (bias,), ()
    )
    grad_out, grad_lse = torch.randn_like(out), torch.zeros_like(lse)
    example_vals = (
        q.new_zeros((), requires_grad=True),
        *(q.new_zeros((), dtype=torch.int) for _ in range(4)),
    )
    with TransformGetItemToIndex():
        fw_g, joint_g = create_fw_bw_graph(
            score_mod, example_vals, (bias.detach().requires_grad_(True),)
        )

    def bwd_fn(q, k, v, out, lse, grad_out, grad_lse, bias, *ts):
        gq, gk, gv, (gb,) = flex_attention_backward_hop(
            q,
            k,
            v,
            out,
            lse,
            grad_out,
            grad_lse,
            fw_g,
            joint_g,
            rebuild_bm(ts),
            scale,
            bwd_opts,
            (bias,),
            (),
        )
        return (gq, gk, gv, gb)

    bwd_args = [q, k, v, out, lse, grad_out, grad_lse, bias, *bm_tensors]
    return fwd_gm, fwd_args, make_fx(bwd_fn, tracing_mode="fake")(*bwd_args), bwd_args


def _assert_hop_repro(
    test_case,
    gm,
    args,
    *,
    tracing_mode="fake",
    substrings=(),
    accuracy="",
    use_save_dir=True,
    run_compile=True,
    check_eager_parity=True,
    rtol=None,
    atol=None,
):
    import torch._inductor.compile_fx as compile_fx_mod

    with contextlib.ExitStack() as stack:
        # Generated scripts with stable_output=False pop TORCHDYNAMO_REPRO_*
        # env vars at import time; isolate os.environ across in-process runs.
        stack.enter_context(patch.dict(os.environ))
        save_dir = (
            stack.enter_context(tempfile.TemporaryDirectory()) if use_save_dir else None
        )
        buf = io.StringIO()
        save_graph_repro(
            buf,
            gm,
            args,
            "inductor",
            save_dir=save_dir,
            accuracy=accuracy,
            is_inference=True,
        )
        src = buf.getvalue()
        test_case.assertIn(f"tracing_mode={tracing_mode!r}", src)
        test_case.assertNotIn("<lambda>", src)
        for substr in substrings:
            test_case.assertIn(substr, src)

        captured = {}
        orig_repro_common = after_aot.repro_common
        orig_compile_fx_inner = compile_fx_mod.compile_fx_inner

        def capture_repro_common(options, mod, load_args):
            res = orig_repro_common(options, mod, load_args)
            captured["res"] = res
            return res

        def capture_compile_fx_inner(*c_args, **c_kwargs):
            compiled = orig_compile_fx_inner(*c_args, **c_kwargs)
            captured["compiled"] = compiled
            return compiled

        argv = ["repro.py"] if run_compile else ["repro.py", "get_args"]
        ns = {"__name__": "__main__", "__compile_source__": src}
        with (
            report_compile_source_on_error(),
            patch.object(sys, "argv", argv),
            patch.object(after_aot, "repro_common", capture_repro_common),
            patch.object(compile_fx_mod, "compile_fx_inner", capture_compile_fx_inner),
        ):
            exec(compile(src, "<repro>", "exec"), ns)

        repro_gm, repro_args = captured["res"]
        with torch.no_grad():
            expected_out = (
                gm(*(args if use_save_dir else repro_args))
                if check_eager_parity
                else None
            )
            if check_eager_parity:
                test_case.assertEqual(repro_gm(*repro_args), expected_out)
            if run_compile:
                # Invoke the compiled artifact directly outside same_two_models,
                # which catches runtime exceptions in accuracy mode and returns True.
                test_case.assertIn("compiled", captured)
                compiled_in = [
                    a.clone() if isinstance(a, torch.Tensor) else a for a in repro_args
                ]
                compiled_out = captured["compiled"](compiled_in)
                if (
                    any(
                        isinstance(a, torch.Tensor) and a.device.type != "cpu"
                        for a in repro_args
                    )
                    and torch.accelerator.is_available()
                ):
                    torch.accelerator.synchronize()
                if check_eager_parity:
                    torch.testing.assert_close(
                        tuple(compiled_out),
                        tuple(expected_out),
                        rtol=rtol,
                        atol=atol,
                    )
        return repro_gm, repro_args


@instantiate_parametrized_tests
class TestAfterAot(torch._dynamo.test_case.TestCase):
    @patch("torch.cuda.is_available", lambda: False)
    def test_save_args_dynamic_shapes(self):
        import torch._functorch.config as functorch_config
        from torch._inductor import config as inductor_config
        from torch._inductor.debug import load_args_and_run_compile_fx_inner

        torch._dynamo.reset()

        def fn(x):
            output = torch.zeros_like(x)
            _ = output.numel()
            return output

        with (
            tempfile.TemporaryDirectory() as tmpdir,
            patch("torch._inductor.debug.tempfile.gettempdir", return_value=tmpdir),
            inductor_config.patch(
                {
                    "save_args": True,
                    "force_disable_caches": True,
                    "fx_graph_cache": False,
                    "fx_graph_remote_cache": False,
                }
            ),
            functorch_config.patch({"enable_autograd_cache": False}),
        ):
            opt_fn = torch.compile(fn, dynamic=True)  # noqa: UNSPECIFIED_BACKEND
            inp = torch.randn(4)
            self.assertEqual(opt_fn(inp), fn(inp))

            saved_args_dir = os.path.join(tmpdir, "inductor_saved_args")
            self.assertTrue(os.path.isdir(saved_args_dir))
            saved_args_paths = os.listdir(saved_args_dir)
            self.assertGreater(len(saved_args_paths), 0)

            compiled = load_args_and_run_compile_fx_inner(
                os.path.join(saved_args_dir, saved_args_paths[0])
            )
            self.assertIsNotNone(compiled)

    def test_save_args_custom_sympy_expr(self):
        from torch._dynamo.source import ConstantSource
        from torch._inductor.debug import (
            load_args_and_run_compile_fx_inner,
            save_args_for_compile_fx_inner,
            SymExprMetadataHolder,
        )
        from torch.fx.experimental.symbolic_shapes import DimDynamic, ShapeEnv
        from torch.utils._sympy.functions import ModularIndexing

        shape_env = ShapeEnv()
        symbol = shape_env.create_symbol(
            17,
            ConstantSource("custom_symbol"),
            dynamic_dim=DimDynamic.DYNAMIC,
            do_not_specialize_zero_one=True,
        )
        expr = ModularIndexing(symbol + 3, 2, 5)
        symint = shape_env.create_symintnode(expr, hint=0)

        with (
            tempfile.TemporaryDirectory() as tmpdir,
            patch("torch._inductor.debug.tempfile.gettempdir", return_value=tmpdir),
        ):
            save_args_for_compile_fx_inner(symint)
            saved_args_dir = os.path.join(tmpdir, "inductor_saved_args")
            saved_path = os.path.join(saved_args_dir, os.listdir(saved_args_dir)[0])

            with open(saved_path, "rb") as f:
                saved_args, _ = pickle.load(f)
            self.assertIsInstance(saved_args[0], SymExprMetadataHolder)
            self.assertTrue(saved_args[0].expr.has(ModularIndexing))

            def fake_compile_fx_inner(restored_symint):
                self.assertIsInstance(restored_symint, torch.SymInt)
                self.assertTrue(restored_symint.node.expr.has(ModularIndexing))
                self.assertEqual(restored_symint.node.hint, 0)
                return restored_symint

            with patch(
                "torch._inductor.compile_fx.compile_fx_inner", fake_compile_fx_inner
            ):
                restored = load_args_and_run_compile_fx_inner(saved_path)

            self.assertIsInstance(restored, torch.SymInt)
            self.assertTrue(restored.node.expr.has(ModularIndexing))

    def test_repro_minify_disables_repro_after(self):
        seen_repro_after = object()

        def fake_repro_common(options, mod, load_args):
            def f(x):
                return (x,)

            args = [torch.randn(1)]
            return make_fx(f)(*args), args

        def fake_minifier(*args, **kwargs):
            nonlocal seen_repro_after
            seen_repro_after = torch._dynamo.config.repro_after
            raise MinifierSanityCheckFailed("Input graph did not fail the tester")

        options = SimpleNamespace(
            accuracy="accuracy",
            check_str=None,
            is_inference=False,
            isolate=False,
            save_dir=None,
            tracing_mode="real",
            offload_to_disk=False,
            skip_saving_eager_intermediates=False,
            skip_sanity=False,
            max_granularity=None,
        )

        with (
            torch._dynamo.config.patch(repro_after="aot"),
            patch("torch._dynamo.repro.after_aot.repro_common", fake_repro_common),
            patch("functorch.compile.minifier", fake_minifier),
            self.assertRaisesRegex(
                MinifierSanityCheckFailed, "Input graph did not fail the tester"
            ),
        ):
            repro_minify(options, torch.nn.Identity(), lambda reader: None)

        self.assertIsNone(seen_repro_after)

    @parametrize("is_inference", (False, True))
    def test_save_graph_repro_preserves_is_inference(self, is_inference):
        gm, args = _make_test_graph()
        buf = io.StringIO()
        save_graph_repro(
            buf,
            gm,
            args,
            "inductor",
            save_dir=None,
            is_inference=is_inference,
        )
        self.assertIn(
            f"is_inference={is_inference!r}",
            buf.getvalue(),
        )

    @parametrize("is_inference", (False, True))
    @parametrize("deferred", (False, True))
    def test_wrap_compiler_debug_preserves_is_inference_for_failures(
        self, is_inference, deferred
    ):
        gm, args = _make_test_graph()

        def fake_compiler(gm, example_inputs, **kwargs):
            if not deferred:
                raise RuntimeError("compiler failure")

            def compiled(real_args):
                raise RuntimeError("deferred failure")

            return compiled

        with (
            torch._dynamo.config.patch(repro_after="aot", repro_level=1),
            patch.object(after_aot, "dump_compiler_graph_state") as dump,
            self.assertRaisesRegex(RuntimeError, "failure"),
        ):
            compiled = after_aot.wrap_compiler_debug(fake_compiler, "inductor")(
                gm, args, is_inference=is_inference
            )
            compiled(args)

        dump.assert_called_once()
        self.assertIs(
            dump.call_args.kwargs["is_inference"],
            is_inference,
        )

    @unittest.skipIf(IS_FBCODE, "Subprocess spawning doesn't work in fbcode")
    def test_after_aot_inference_repro_e2e(self):
        gm, args = _make_test_graph()

        def failing_compiler(gm, example_inputs, **kwargs):
            raise RuntimeError("intentional compiler failure")

        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoints = os.path.join(tmpdir, "checkpoints")
            with (
                torch._dynamo.config.patch(repro_after="aot", repro_level=1),
                patch.object(after_aot, "minifier_dir", return_value=tmpdir),
                patch.object(after_aot.os, "getcwd", return_value=tmpdir),
                self.assertRaisesRegex(RuntimeError, "intentional compiler failure"),
            ):
                after_aot.wrap_compiler_debug(failing_compiler, "inductor")(
                    gm, args, is_inference=True
                )

            repro_path = os.path.join(checkpoints, f"{len(gm.graph.nodes)}.py")
            with open(repro_path) as fd:
                self.assertIn("is_inference=True", fd.read())

            res = subprocess.run(
                [sys.executable, repro_path],
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(
                res.returncode,
                0,
                lambda msg: f"{msg}\nRepro failed:\nSTDERR:\n{res.stderr[-1000:]}",
            )

    @parametrize(
        "passed_is_inference,cli_flag,expected",
        (
            (None, None, False),
            (False, None, False),
            (True, None, True),
            (False, "--is-inference", True),
            (True, "--no-is-inference", False),
        ),
    )
    def test_run_repro_preserves_is_inference_in_options(
        self, passed_is_inference, cli_flag, expected
    ):
        seen = []

        def fake_repro_run(options, mod, load_args):
            seen.append(options.is_inference)

        kwargs = {}
        if passed_is_inference is not None:
            kwargs["is_inference"] = passed_is_inference
        argv = ["repro.py"]
        if cli_flag is not None:
            argv.extend(["run", cli_flag])

        with (
            patch.object(after_aot, "repro_run", fake_repro_run),
            patch.object(sys, "argv", argv),
        ):
            after_aot.run_repro(
                torch.nn.Identity(),
                lambda reader: None,
                **kwargs,
            )

        self.assertEqual(seen, [expected])

    @parametrize("is_inference", (False, True))
    def test_repro_run_preserves_is_inference(self, is_inference):
        gm, args = _make_test_graph()

        seen = []

        def fake_compile_fx_inner(gm, compile_args, **kwargs):
            seen.append(kwargs["is_inference"])

            def compiled(real_args):
                return gm(*real_args)

            return compiled

        options = SimpleNamespace(
            accuracy="",
            is_inference=is_inference,
            save_dir=None,
            tracing_mode="real",
        )
        with (
            patch.object(after_aot, "repro_common", return_value=(gm, args)),
            patch(
                "torch._inductor.compile_fx.compile_fx_inner",
                fake_compile_fx_inner,
            ),
        ):
            repro_run(options, torch.nn.Identity(), lambda reader: None)

        self.assertEqual(seen, [is_inference])

    @parametrize("is_inference", (False, True))
    @parametrize("isolate", (False, True))
    def test_repro_minify_preserves_is_inference(self, is_inference, isolate):
        gm, args = _make_test_graph()

        seen = []

        def fake_fails(gm, args, **kwargs):
            seen.append(kwargs["is_inference"])
            return False

        def fake_minifier(mod, args, *, module_fails, dump_state, **kwargs):
            module_fails(mod, args)
            self.assertIs(
                dump_state.keywords["is_inference"],
                is_inference,
            )

        options = SimpleNamespace(
            accuracy="",
            check_str=None,
            is_inference=is_inference,
            isolate=isolate,
            save_dir=None,
            tracing_mode="real",
            offload_to_disk=False,
            skip_saving_eager_intermediates=False,
            skip_sanity=False,
            max_granularity=None,
        )

        with (
            patch.object(after_aot, "repro_common", return_value=(gm, args)),
            patch.object(after_aot, "isolate_fails", fake_fails),
            patch.dict(after_aot.ACCURACY_FAILS, {"": fake_fails}),
            patch("functorch.compile.minifier", fake_minifier),
        ):
            repro_minify(options, torch.nn.Identity(), lambda reader: None)

        self.assertEqual(seen, [is_inference])

    @parametrize("is_inference", (False, True))
    def test_repro_analyze_preserves_is_inference(self, is_inference):
        gm, args = _make_test_graph()

        seen = []

        def fake_compile_fx_inner(gm, compile_args, **kwargs):
            seen.append(kwargs["is_inference"])
            raise RuntimeError("stop after compile")

        options = SimpleNamespace(
            is_inference=is_inference,
            save_dir=None,
            tracing_mode="real",
        )
        with (
            patch.object(after_aot, "repro_common", return_value=(gm, args)),
            patch(
                "torch._inductor.compile_fx.compile_fx_inner",
                fake_compile_fx_inner,
            ),
            self.assertRaisesRegex(RuntimeError, "stop after compile"),
        ):
            after_aot.repro_analyze(options, torch.nn.Identity(), lambda reader: None)

        self.assertEqual(seen, [is_inference])

    @unittest.skipIf(IS_FBCODE, "NotImplementedError")
    def test_save_graph_repro(self):
        # TODO: This triggers CUDA context initialization, even though
        # it is CPU only
        saved_kernel_state = None
        if has_triton():
            import triton
            import triton.language as tl

            saved_kernel_state = (
                dict(kernel_side_table.id_to_kernel),
                dict(kernel_side_table.kernel_to_id),
                dict(kernel_side_table.constant_args),
            )
            kernel_side_table.reset_table()

            @triton.jit
            def _repro_kernel(x_ptr, y_ptr, size, BLOCK: tl.constexpr):
                pid = tl.program_id(0)
                offsets = pid * BLOCK + tl.arange(0, BLOCK)
                mask = offsets < size
                tl.store(
                    y_ptr + offsets,
                    tl.load(x_ptr + offsets, mask=mask),
                    mask=mask,
                )

            kernel_side_table.add_kernel(_repro_kernel)

        buf = io.StringIO()
        args = [torch.randn(4)]

        def f(x):
            return (x * x,)

        gm = make_fx(f)(*args)
        with tempfile.TemporaryDirectory() as d:
            save_graph_repro(buf, gm, args, "inductor_accuracy", save_dir=d)
            r = buf.getvalue()
            with report_compile_source_on_error():
                exec(r, {"__compile_source__": r})

            shutil.rmtree(os.path.join(d, "storages"))

            # Should still work even without the save dir
            with report_compile_source_on_error():
                exec(r, {"__compile_source__": r})

        if saved_kernel_state is not None:
            (
                kernel_side_table.id_to_kernel,
                kernel_side_table.kernel_to_id,
                kernel_side_table.constant_args,
            ) = saved_kernel_state

    @unittest.skipIf(sys.byteorder != "little", "checksum depends on endianness")
    def test_dump_tensor(self):
        def test(tensor, expected):
            with tempfile.TemporaryDirectory() as d:
                writer = InputWriter(d, stable_hash=True)
                writer.tensor("x", tensor)
                self.assertExpectedInline("\n".join(writer._lines), expected, skip=1)
                reader = InputReader(d)
                env = {"reader": reader, "torch": torch}
                # TODO: assert no logs
                exec("\n".join(writer._lines), env)
                self.assertEqual(reader.args[0], tensor)

        test(
            torch.zeros(3, 4),
            """\
buf0 = reader.storage('c17fd92682ca5b304ac71074b558dda9e8eb4d66', 48)
reader.tensor(buf0, (3, 4), is_leaf=True)  # x""",
        )
        test(
            torch.ones(3, 4, dtype=torch.int32),
            """\
buf0 = reader.storage('7c221e2da0c58c700cc2996644dd13d042bd552e', 48, dtype_hint=torch.int32)
reader.tensor(buf0, (3, 4), dtype=torch.int32, is_leaf=True)  # x""",
        )
        test(
            torch.empty((3, 4, 5, 6), memory_format=torch.channels_last).fill_(2),
            """\
buf0 = reader.storage('49ebab3961d6221e64c4c72b0aefd976bdd2afc4', 1440)
reader.tensor(buf0, (3, 4, 5, 6), (120, 1, 24, 4), is_leaf=True)  # x""",
        )

    def test_dump_opaque(self):
        """save_graph_repro should emit reader.opaque() for FakeScriptObject args."""
        from torch._library.fake_class_registry import FakeScriptObject

        fake_obj = FakeScriptObject(object(), "__torch__.MyClass", None)

        def f(x):
            return (x * x,)

        args = [torch.randn(4), fake_obj]
        gm = make_fx(f)(args[0])
        with gm.graph.inserting_before(next(iter(gm.graph.nodes))):
            gm.graph.placeholder("obj")
        gm.recompile()

        buf = io.StringIO()
        save_graph_repro(buf, gm, args, "inductor_accuracy")
        r = buf.getvalue()
        self.assertIn("reader.opaque('__torch__.MyClass')", r)

    def test_save_graph_repro_emits_custom_backend_codegen_config(self):
        from torch.testing._internal.inductor_utils import patch_inductor_backend

        # Reuse the custom ConfigModule already used by Inductor cache-key tests
        # instead of creating a second dummy config module for repro coverage.
        test_inductor_dir = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "inductor")
        )
        with patch.object(sys, "path", [test_inductor_dir, *sys.path]):
            custom_inductor_config = importlib.import_module("custom_inductor_config")

        # This re-registers the CPU backend with its original scheduling and
        # wrapper codegen, but adds a third-party backend config module.
        with (
            patch_inductor_backend("cpu", custom_backend_config=custom_inductor_config),
            custom_inductor_config.patch(enable_optimisation=True),
        ):
            args = [torch.randn(4)]

            def f(x):
                return (x + 1,)

            gm = make_fx(f)(*args)
            buf = io.StringIO()
            save_graph_repro(buf, gm, args, "inductor")
            repro = buf.getvalue()

            self.assertIn(f"import {custom_inductor_config.__name__}", repro)
            self.assertIn(
                f"{custom_inductor_config.__name__}.enable_optimisation = True",
                repro,
            )

    def import_triton_extra_import_kernel(self):
        test_dynamo_dir = os.path.abspath(os.path.dirname(__file__))
        with patch.object(sys, "path", [test_dynamo_dir, *sys.path]):
            return importlib.import_module("_triton_extra_import_kernel")

    @unittest.skipIf(not has_triton(), "requires Triton")
    def test_save_graph_repro_emits_extra_triton_imports(self):
        extra_import_kernel = self.import_triton_extra_import_kernel()

        with (
            patch.object(kernel_side_table, "id_to_kernel", {}),
            patch.object(kernel_side_table, "kernel_to_id", {}),
            patch.object(kernel_side_table, "constant_args", {}),
        ):
            # The helper kernel references `libdevice` directly instead of only
            # `triton` or `tl`, matching user kernels that import helpers from
            # Triton's extra packages.
            kernel_side_table.add_kernel(
                extra_import_kernel.triton_kernel_with_extra_import
            )

            args = [torch.randn(4)]

            def f(x):
                return (x + 1,)

            gm = make_fx(f)(*args)
            buf = io.StringIO()
            save_graph_repro(buf, gm, args, "inductor")
            repro = buf.getvalue()

            self.assertIn("import triton.language.extra.libdevice as libdevice", repro)

    def test_repro_run_accuracy_does_not_reuse_compiled_graph(self):
        class Repro(torch.nn.Module):
            def forward(self, arg0, arg1, arg2):
                vals = torch.ops.aten._foreach_add.Scalar([arg0, arg1, arg2], 1)
                torch.ops.aten.copy_.default(arg0, vals[0])
                torch.ops.aten.copy_.default(arg1, vals[1])
                torch.ops.aten.copy_.default(arg2, vals[2])
                return ()

        def load_args(reader):
            reader.args = [torch.rand((), dtype=torch.float32) for _ in range(3)]

        load_args._version = 0
        options = SimpleNamespace(
            accuracy="accuracy",
            is_inference=False,
            save_dir=None,
            tracing_mode="real",
        )
        repro_run(options, Repro(), load_args)

    @unittest.skipIf(not torch.distributed.is_available(), "requires distributed")
    def test_extract_distributed_info_skips_non_string_group_name(self):
        """_extract_distributed_info should skip ops where group_name is an FX Node."""
        gm = torch.fx.GraphModule({}, torch.fx.Graph())
        g = gm.graph
        x = g.placeholder("x")
        group_name = g.placeholder("group_name")
        ar = g.call_function(
            torch.ops._c10d_functional.all_reduce.default,
            args=(x, "sum", group_name),
        )
        g.output(ar)
        gm.recompile()

        result = _extract_distributed_info(gm)
        self.assertEqual(result, {})

    def test_get_compile_args_symbolic_tracing(self):
        """_get_compile_args extracts FakeTensor/SymInt from symbolic tracing."""

        def f(x, size):
            return (x[:size],)

        args = [torch.randn(10), 5]
        gm = make_fx(f, tracing_mode="symbolic")(*args)
        result = _get_compile_args(gm, args)
        # Should NOT be the same object — metadata was extracted
        self.assertIsNot(result, args)
        # First element should be a fake tensor (not a concrete tensor)
        self.assertTrue(torch._subclasses.fake_tensor.is_fake_tensor(result[0]))
        # Second element should be a SymInt (not a concrete int)
        self.assertIsInstance(result[1], torch.SymInt)

    def test_get_compile_args_preserves_shapes(self):
        """_get_compile_args preserves symbolic shape info from traced graph,
        including for graphs whose only inputs are tensors."""

        def f(x):
            return (x * 2,)

        args = [torch.randn(4, 8)]
        gm = make_fx(f, tracing_mode="symbolic")(*args)
        result = _get_compile_args(gm, args)
        self.assertIsNot(result, args)
        self.assertIsInstance(result[0], torch._subclasses.FakeTensor)
        self.assertTrue(free_symbols(result[0]))
        self.assertEqual(result[0].shape, torch.Size([4, 8]))

    def test_get_compile_args_real_tracing_returns_concrete(self):
        """_get_compile_args returns original args for real-mode tracing.

        make_fx with tracing_mode='real' produces FakeTensors in placeholder
        metadata, but from different FakeTensorModes.  Extracting these would
        cause a FakeTensorMode mismatch in Inductor.  _get_compile_args must
        detect this and return concrete args instead.
        """

        def f(x, y):
            return (x + y,)

        args = [torch.randn(4), torch.randn(4)]
        gm = make_fx(f, tracing_mode="real")(*args)
        result = _get_compile_args(gm, args)
        # For real tracing (no SymInt inputs), should return args as-is
        self.assertIs(result, args)

    def test_get_compile_args_empty_graph(self):
        """_get_compile_args handles empty graph with no placeholders."""
        gm = torch.fx.GraphModule({}, torch.fx.Graph())
        gm.graph.output(None)
        gm.recompile()
        args = [torch.randn(4)]
        result = _get_compile_args(gm, args)
        self.assertIs(result, args)

    def test_get_compile_args_e2e_symbolic_compile(self):
        """E2E: _get_compile_args produces args usable by compile_fx_inner
        for symbolically-traced graphs (regression test for the
        'NameError: name s48 is not defined' issue in fx_graph_runnable
        repro scripts).
        """
        from torch._inductor.compile_fx import compile_fx_inner

        def f(n, x, y):
            sliced = x[:n]
            scaled = sliced * (n - 1)
            return (scaled + y[:n],)

        N = 16
        concrete_args = [N, torch.randn(32), torch.randn(32)]
        gm = make_fx(f, tracing_mode="symbolic")(*concrete_args)

        compiled = compile_fx_inner(gm, concrete_args)
        self.assertNotIsInstance(compiled, str)
        compiled(list(concrete_args))

        symbolic_args = _get_compile_args(gm, concrete_args)
        compiled = compile_fx_inner(gm, symbolic_args)
        self.assertNotIsInstance(compiled, str)
        result = compiled(list(concrete_args))
        self.assertEqual(result[0].shape, torch.Size([N]))

    def test_get_compile_args_e2e_tensor_only_symbolic_compile(self):
        """E2E: tensor-only symbolic graphs compile with dynamic shapes, so
        the compiled artifact accepts a different batch size."""
        from torch._inductor.compile_fx import compile_fx_inner

        def f(x):
            return (x * 2,)

        concrete_args = [torch.randn(4, 8)]
        gm = make_fx(f, tracing_mode="symbolic")(*concrete_args)

        compiled = compile_fx_inner(gm, _get_compile_args(gm, concrete_args))
        self.assertNotIsInstance(compiled, str)
        other = torch.randn(6, 8)
        self.assertEqual(compiled([other])[0], other * 2)

    def test_get_compile_args_e2e_real_no_fake_mode_mismatch(self):
        """E2E: compile_fx_inner fails when given FakeTensors from
        real-mode traced graph placeholder metadata but succeeds with
        _get_compile_args which returns concrete args for real-mode tracing.

        This is the minimal repro for the FakeTensorMode mismatch
        AssertionError that affected 85/126 graphs in the model extractor.
        """
        from torch._inductor.compile_fx import compile_fx_inner

        def f(x, y):
            return (x + y,)

        args = [torch.randn(4), torch.randn(4)]
        gm = make_fx(f, tracing_mode="real")(*args)

        # Verify that real-mode tracing creates fake tensors in placeholder
        # metadata.
        placeholders = [n for n in gm.graph.nodes if n.op == "placeholder"]
        self.assertTrue(
            all(
                torch._subclasses.fake_tensor.is_fake_tensor(n.meta.get("val"))
                for n in placeholders
            )
        )

        # BUG: manually extracting FakeTensors causes mode mismatch
        fake_args = [n.meta["val"] for n in placeholders]
        with self.assertRaisesRegex(Exception, "fake mode.*doesn't match"):
            compile_fx_inner(gm, fake_args)

        # FIX: _get_compile_args returns concrete args for real mode
        compile_args = _get_compile_args(gm, args)
        self.assertIs(compile_args, args)
        compiled = compile_fx_inner(gm, compile_args)
        self.assertNotIsInstance(compiled, str)
        result = compiled(list(args))
        self.assertEqual(result[0].shape, torch.Size([4]))

    def test_get_compile_args_fake_tracing(self):
        from torch._inductor.compile_fx import compile_fx_inner
        from torch._subclasses.fake_tensor import is_fake_tensor, maybe_get_fake_mode

        def f(x, y):
            return (x + y,)

        args = [torch.randn(4), torch.randn(4)]
        gm = make_fx(f, tracing_mode="fake")(*args)
        compile_args = _get_compile_args(gm, args)

        self.assertIsNot(compile_args, args)
        self.assertTrue(all(is_fake_tensor(a) for a in compile_args))
        fake_mode = maybe_get_fake_mode(compile_args[0])
        self.assertIsNotNone(fake_mode)
        self.assertIsNotNone(fake_mode.shape_env)
        self.assertIs(maybe_get_fake_mode(compile_args[1]), fake_mode)

        compiled = compile_fx_inner(gm, compile_args)
        self.assertNotIsInstance(compiled, str)
        self.assertEqual(compiled(list(args))[0], args[0] + args[1])

    def test_save_graph_repro_cond_e2e(self):
        def fn(pred, x):
            return torch.ops.higher_order.cond(
                pred,
                lambda t: (t.sin() + torch.tensor([1.0, 2.0, 3.0, 4.0]),),
                lambda t: (t.cos() - torch.tensor([1.0, 2.0, 3.0, 4.0]),),
                (x,),
            )

        args = [torch.tensor(True), torch.randn(4)]
        gm = make_fx(fn, tracing_mode="fake")(*args)

        repro_gm, repro_args = _assert_hop_repro(self, gm, args, accuracy="accuracy")
        self.assertEqual(
            repro_gm(torch.tensor(False), repro_args[1]),
            gm(torch.tensor(False), args[1]),
        )
        # Also exercise standalone fx_graph_runnable with save_dir=None via run_repro.
        _assert_hop_repro(self, gm, args, accuracy="accuracy", use_save_dir=False)

    def test_save_graph_repro_subgraph_only_symbol_e2e(self):
        # Top-level nodes have only static shapes while true_graph_0 introduces
        # an unbacked SymInt via nonzero(), requiring recursive symbol scanning.
        def fn(pred, x):
            return torch.ops.higher_order.cond(
                pred,
                lambda t: (
                    torch.ops.prims.convert_element_type.default(
                        t.nonzero().sum(), t.dtype
                    )
                    + t,
                ),
                lambda t: (t + 1.0,),
                (x,),
            )

        args = [torch.tensor(True), torch.tensor([1.0, 0.0, 2.0, -1.0])]
        gm = make_fx(fn, tracing_mode="fake")(*args)
        self.assertFalse(
            any(
                free_symbols(n.meta["val"])
                for n in gm.graph.nodes
                if "val" in n.meta and not isinstance(n.meta["val"], torch.dtype)
            )
        )
        _assert_hop_repro(self, gm, args, tracing_mode="symbolic", accuracy="accuracy")

    def test_save_graph_repro_while_loop_e2e(self):
        def fn_tensor_carry(it, x):
            return torch.ops.higher_order.while_loop(
                lambda i, y: i < 3,
                lambda i, y: (i + 1, y.sin()),
                (it, x),
                (),
            )

        args = [torch.tensor(0), torch.randn(4)]
        gm = make_fx(fn_tensor_carry, tracing_mode="fake")(*args)
        _assert_hop_repro(self, gm, args)

        # Symbolic shape selects symbolic mode; constant buffer exercises
        # _allow_non_fake_inputs=True and save_dir=None exercises run_repro.
        def fn_symbolic_buffer(x):
            it = torch.full((), 0, dtype=torch.int64)
            _, out = torch.ops.higher_order.while_loop(
                lambda i, y: i < 3,
                lambda i, y: (i + 1, y + torch.tensor([1.0])),
                (it, x),
                (),
            )
            return (out,)

        sym_args = [torch.randn(4)]
        sym_gm = make_fx(fn_symbolic_buffer, tracing_mode="symbolic")(*sym_args)
        _assert_hop_repro(
            self, sym_gm, sym_args, tracing_mode="symbolic", use_save_dir=False
        )

    def test_save_graph_repro_nested_hops_e2e(self):
        def fn(it, pred, x):
            return torch.ops.higher_order.while_loop(
                lambda i, y, p: i < 2,
                lambda i, y, p: (
                    i + 1,
                    torch.ops.higher_order.cond(
                        p,
                        lambda z: (z + 1.0,),
                        lambda z: (z - 1.0,),
                        (y,),
                    )[0],
                ),
                (it, x),
                (pred,),
            )

        args = [torch.tensor(0), torch.tensor(True), torch.randn(4)]
        gm = make_fx(fn, tracing_mode="fake")(*args)
        _assert_hop_repro(self, gm, args)

    def test_save_graph_repro_scan_e2e(self):
        def fn(init, xs):
            return torch.ops.higher_order.scan(
                lambda carry, x: (carry + x, (carry + x).clone()),
                [init],
                [xs],
                (),
            )

        args = [torch.zeros(4), torch.randn(3, 4)]
        gm = make_fx(fn, tracing_mode="fake")(*args)
        _assert_hop_repro(self, gm, args, substrings=("scan_combine_graph_0",))

    def test_save_graph_repro_invoke_subgraph_e2e(self):
        sub_gm = make_fx(lambda x: (x.sin() + 1.0,))(torch.randn(4))

        def fn(x):
            y = torch.ops.higher_order.invoke_subgraph(sub_gm, "subgraph_0", x)[0]
            return torch.ops.higher_order.invoke_subgraph(sub_gm, "subgraph_0", y)

        args = [torch.randn(4)]
        gm = make_fx(fn, tracing_mode="fake")(*args)
        _assert_hop_repro(self, gm, args)

    def test_save_graph_repro_flex_attention_fwd_and_bwd(self):
        from torch._inductor.kernel.flex.flex_cpu import check_cpu_supported

        fwd_gm, fwd_args, bwd_gm, bwd_args = _make_flex_attention_graphs("cpu", D=16)
        _assert_hop_repro(
            self,
            fwd_gm,
            fwd_args,
            substrings=("sdpa_score0", "sdpa_mask0"),
            run_compile=check_cpu_supported(),
            atol=2e-3,
            rtol=2e-3,
        )

        # Backward HOP graph (fw_graph0, joint_graph0, mask_graph0).
        repro_gm, _ = _assert_hop_repro(
            self,
            bwd_gm,
            bwd_args,
            substrings=("fw_graph0", "joint_graph0", "mask_graph0"),
            run_compile=False,
        )
        self.assertIsInstance(repro_gm.fw_graph0, torch.fx.GraphModule)
        self.assertIsInstance(repro_gm.joint_graph0, torch.fx.GraphModule)
        self.assertIsInstance(repro_gm.mask_graph0, torch.fx.GraphModule)

    def test_save_graph_repro_subgraph_extra_imports(self):
        import operator
        import re

        # Subgraph referencing both `nan` and an Enum global (`RegexFlag`).
        sub_g = torch.fx.Graph()
        sx = sub_g.placeholder("x")
        pair = sub_g.call_function(operator.getitem, ((re.RegexFlag.IGNORECASE, sx), 1))
        filled = sub_g.call_function(
            torch.ops.aten.full.default, ([4], float("nan")), {"dtype": torch.float32}
        )
        sub_g.output((sub_g.call_function(torch.ops.aten.add.Tensor, (pair, filled)),))
        sub_gm = torch.fx.GraphModule({}, sub_g)

        outer_g = torch.fx.Graph()
        pred, ox = outer_g.placeholder("pred"), outer_g.placeholder("x")
        sub_attr = outer_g.get_attr("true_graph_0")
        outer_g.output(
            outer_g.call_function(
                torch.ops.higher_order.cond, (pred, sub_attr, sub_attr, (ox,))
            )
        )
        gm = torch.fx.GraphModule({"true_graph_0": sub_gm}, outer_g)

        args = [torch.tensor(True), torch.randn(4)]
        src = after_aot.generate_compiler_repro_string(gm, args, stable_output=True)
        self.assertIn("from math import inf, nan", src)
        self.assertIn("from re import RegexFlag", src)

        ns = {"__name__": "not_main", "__compile_source__": src}
        exec(compile(src, "<repro>", "exec"), ns)
        self.assertTrue(torch.isnan(ns["mod"](*args)[0]).all())

    @unittest.skipIf(not torch.distributed.is_available(), "requires distributed")
    def test_extract_distributed_info_in_subgraph(self):
        sub_g = torch.fx.Graph()
        ar = sub_g.call_function(
            torch.ops._c10d_functional.all_reduce.default,
            (sub_g.placeholder("x"), "sum", "tp"),
        )
        sub_g.output((ar,))

        parent_g = torch.fx.Graph()
        pred, px = parent_g.placeholder("pred"), parent_g.placeholder("x")
        sub_attr = parent_g.get_attr("sub")
        parent_g.output(
            parent_g.call_function(
                torch.ops.higher_order.cond, (pred, sub_attr, sub_attr, (px,))
            )
        )
        parent_gm = torch.fx.GraphModule(
            {"sub": torch.fx.GraphModule({}, sub_g)}, parent_g
        )

        with (
            patch(
                "torch.distributed.distributed_c10d._get_group_size_by_name",
                return_value=4,
            ),
            patch(
                "torch.distributed.distributed_c10d._resolve_process_group",
                return_value=SimpleNamespace(rank=lambda: 0),
            ),
        ):
            self.assertEqual(
                _extract_distributed_info(parent_gm), {"tp": {"size": 4, "rank": 0}}
            )

    def test_symint_expr_serialized(self):
        """InputWriter serializes symbolic expressions alongside hint values,
        and InputReader captures them in symint_exprs."""
        from torch._dynamo.source import ConstantSource
        from torch.fx.experimental.sym_node import SymNode
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        shape_env = ShapeEnv()
        s0 = shape_env.create_symbol(160, ConstantSource("s0"))
        s1 = shape_env.create_symbol(200, ConstantSource("s1"))

        si0 = torch.SymInt(SymNode(s0, shape_env, int, hint=160))
        si1 = torch.SymInt(SymNode(s1, shape_env, int, hint=200))
        derived = (si0 + si1) // 10

        writer = InputWriter(save_dir=None)
        writer.symint("free_sym", si0)
        writer.symint("derived_sym", derived)
        writer.symint("plain_int", 42)

        lines = writer.lines()
        code = "\n".join(lines)

        # Free symbol should have expr=
        self.assertIn("expr=", code)
        # Plain int should NOT have expr=
        plain_line = next(l for l in lines if "plain_int" in l)
        self.assertNotIn("expr=", plain_line)

        # Round-trip: execute load_args and verify reader captures exprs
        reader = InputReader(save_dir=None)
        ns: dict = {}
        exec(compile(code, "<test>", "exec"), ns)
        ns["load_args"](reader)

        self.assertEqual(len(reader.args), 3)
        self.assertTrue(hasattr(reader, "symint_exprs"))
        self.assertGreater(len(reader.symint_exprs), 0)
        # The derived symint should have an expression with '//'
        derived_expr = reader.symint_exprs.get(1)
        self.assertIsNotNone(derived_expr)
        self.assertIn("//", derived_expr)

    def test_save_graph_repro_ignores_dtype_metadata(self):
        def f(x):
            return (x + 1,)

        # A static graph makes the tracing-mode scan visit every node.
        inp = torch.randn(2)
        gm = _insert_live_dtype_node(make_fx(f, tracing_mode="fake")(inp))

        buf = io.StringIO()
        save_graph_repro(buf, gm, [inp], "inductor", command="get_args")
        self.assertIn("tracing_mode='real'", buf.getvalue())

    def test_save_graph_repro_uses_symbolic_placeholder_metadata(self):
        def f(n, x):
            return (x + 1,)

        inp = torch.randn(2)
        gm = make_fx(f, tracing_mode="symbolic")(2, inp)

        buf = io.StringIO()
        save_graph_repro(buf, gm, [2, inp], "inductor", command="get_args")
        repro_src = buf.getvalue()

        self.assertIn("reader.symint(2, expr=", repro_src)
        self.assertIn("tracing_mode='symbolic'", repro_src)

        ns = {"__name__": "not_main", "__compile_source__": repro_src}
        exec(compile(repro_src, "<test>", "exec"), ns)
        options = SimpleNamespace(save_dir=None, tracing_mode="symbolic")
        repro_gm, _ = repro_common(options, ns["mod"], ns["load_args"])
        placeholders = [n for n in repro_gm.graph.nodes if n.op == "placeholder"]
        bindings = find_symbol_binding_fx_nodes(repro_gm.graph)
        tensor_symbols = free_symbols(placeholders[1].meta["val"])
        self.assertTrue(set(tensor_symbols).issubset(bindings.keys()))

    @unittest.skipIf(IS_FBCODE, "Subprocess spawning doesn't work in fbcode")
    def test_symint_expr_e2e_repro(self):
        """End-to-end: generate a repro from a symbolically-traced graph
        with SymInt args, verify expr= appears, and run the repro."""
        from torch._dynamo.source import ConstantSource
        from torch.fx.experimental.sym_node import SymNode
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        shape_env = ShapeEnv()
        s0 = shape_env.create_symbol(8, ConstantSource("s0"))
        si0 = torch.SymInt(SymNode(s0, shape_env, int, hint=8))

        class SimpleGraph(torch.nn.Module):
            def forward(self, size, x):
                return (x.sum() + size,)

        mod = SimpleGraph()
        args = [si0, torch.randn(16)]
        gm = make_fx(mod, tracing_mode="symbolic")(*args)

        buf = io.StringIO()
        save_graph_repro(
            buf,
            gm,
            args,
            "inductor",
            save_dir=None,
            tracing_mode="symbolic",
            is_inference=True,
        )
        repro_src = buf.getvalue()

        # Verify expr= is serialized for the SymInt arg
        self.assertIn("expr=", repro_src)
        self.assertIn("is_inference=True", repro_src)

        # Run the generated repro in a subprocess
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as tmp:
            tmp.write(repro_src)
            tmp.flush()
            res = subprocess.run(
                [sys.executable, tmp.name],
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(
                res.returncode,
                0,
                lambda msg: f"{msg}\nRepro failed:\nSTDERR:\n{res.stderr[-1000:]}",
            )


class TupleOut(torch.nn.Module):
    def forward(self, x):
        return (x,)


class TestAfterAotAccelerator(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @onlyAccelerator
    @unittest.skipIf(not has_triton(), "requires Triton")
    def test_after_aot_minifier_emits_extra_triton_imports_integration(self, device):
        extra_import_kernel = TestAfterAot.import_triton_extra_import_kernel(self)
        from torch._dynamo.debug_utils import minifier_dir
        from torch._inductor.codegen.simd import SIMDScheduling

        @torch.compile  # noqa: UNSPECIFIED_BACKEND
        def fn(x):
            extra_import_kernel.triton_kernel_with_extra_import[(1,)](x, BLOCK=16)
            return x + 1

        def fail_codegen_node(*args, **kwargs):
            raise RuntimeError("intentional triton codegen failure")

        with tempfile.TemporaryDirectory() as d:
            repro_path = None
            with (
                torch._dynamo.config.patch(
                    repro_after="aot",
                    repro_level=2,
                    debug_dir_root=d,
                ),
                patch.object(
                    SIMDScheduling,
                    "codegen_node",
                    side_effect=fail_codegen_node,
                ),
            ):
                with self.assertRaises(RuntimeError):
                    fn(torch.randn(16, device=device))
                repro_path = os.path.join(minifier_dir(), "minifier_launcher.py")

            self.assertIsNotNone(repro_path)
            with open(repro_path) as f:
                repro = f.read()

        self.assertIn("import triton.language.extra.libdevice as libdevice", repro)

    @onlyAccelerator
    def test_dump_generator(self, device):
        device_type = torch.device(device).type
        gen = torch.get_device_module(device_type).default_generators[0].clone_state()
        writer = InputWriter(None)
        writer.generator("fwd_rng_state_0", gen)
        self.assertExpectedInline(
            "\n".join(writer._lines),
            f"reader.generator('{device_type}', 0)  # fwd_rng_state_0",
        )
        reader = InputReader(None)
        env = {"reader": reader, "torch": torch}
        exec("\n".join(writer._lines), env)
        self.assertIsInstance(reader.args[0], torch._C.Generator)
        self.assertEqual(reader.args[0].device, torch.device(device_type, 0))

    @onlyAccelerator
    def test_graphsafe_rng_repro(self, device):
        """save_graph_repro should emit reader.generator() for Generator args."""
        device_type = torch.device(device).type
        gen = torch.get_device_module(device_type).default_generators[0].clone_state()

        def f(x):
            return (x * x,)

        args = [torch.randn(4, device=device), gen]
        gm = make_fx(f)(args[0])
        with gm.graph.inserting_before(next(iter(gm.graph.nodes))):
            gm.graph.placeholder("fwd_rng_state_0")
        gm.recompile()

        buf = io.StringIO()
        save_graph_repro(buf, gm, args, "inductor_accuracy")
        r = buf.getvalue()
        self.assertIn(f"reader.generator('{device_type}', 0)", r)
        self.assertNotIn("reader.unsupported(", r)

    @onlyAccelerator
    @unittest.skipIf(
        not (
            IS_FLEX_ATTENTION_CUDA_PLATFORM_SUPPORTED
            or IS_FLEX_ATTENTION_XPU_PLATFORM_SUPPORTED
        ),
        "requires flex_attention accelerator support (CUDA SM >= 8.0 or XPU)",
    )
    def test_save_graph_repro_flex_attention_backward_e2e(self, device):
        _, _, bwd_gm, bwd_args = _make_flex_attention_graphs(device, D=64)
        _assert_hop_repro(
            self,
            bwd_gm,
            bwd_args,
            substrings=("fw_graph0", "joint_graph0", "mask_graph0"),
            check_eager_parity=False,
        )


class TestWrapCompilerDebugSync(torch._dynamo.test_case.TestCase):
    @decorateIf(
        unittest.skip("sync only triggered for non-CPU devices"),
        lambda params: torch.device(params["device"]).type == "cpu",
    )
    def test_synchronize_called_for_accelerator_tensor(self, device):
        if torch.device(device).type == "cpu":
            self.skipTest("sync only triggered for non-CPU devices")

        from torch._dynamo.repro.after_aot import wrap_compiler_debug

        called = []

        def fake_compiler(gm, inputs, **kwargs):
            def compiled(real_inputs):
                return [inp + 1 for inp in real_inputs if isinstance(inp, torch.Tensor)]

            return compiled

        wrapped = wrap_compiler_debug(fake_compiler, "test_backend")
        gm = torch.fx.symbolic_trace(torch.nn.Identity())
        inputs = [torch.randn(4, device=device)]

        with torch._dynamo.config.patch(repro_after="aot", repro_level=2):
            with patch(
                "torch.accelerator.synchronize", side_effect=lambda: called.append(1)
            ):
                compiled_fn = wrapped(gm, inputs)
                compiled_fn(inputs)

        self.assertGreater(len(called), 0)

    @decorateIf(
        unittest.skip("sync only triggered for non-CPU devices"),
        lambda params: torch.device(params["device"]).type == "cpu",
    )
    def test_inductor_fails_syncs_on_accelerator_tensor(self, device):
        if torch.device(device).type == "cpu":
            self.skipTest("sync only triggered for non-CPU devices")

        from torch._dynamo.repro.after_aot import inductor_fails

        called = []

        def fake_compile_fx_inner(gm, args, **kwargs):
            def compiled(real_args):
                return gm(*real_args)

            return compiled

        gm = torch.fx.symbolic_trace(TupleOut())
        args = [torch.randn(4, device=device)]

        with patch(
            "torch._inductor.compile_fx.compile_fx_inner", fake_compile_fx_inner
        ):
            with patch(
                "torch.accelerator.synchronize", side_effect=lambda: called.append(1)
            ):
                inductor_fails(gm, args)

        self.assertGreater(len(called), 0)

    @decorateIf(
        unittest.skip("sync only triggered for non-CPU devices"),
        lambda params: torch.device(params["device"]).type == "cpu",
    )
    def test_repro_run_syncs_on_accelerator_tensor(self, device):
        if torch.device(device).type == "cpu":
            self.skipTest("sync only triggered for non-CPU devices")

        import argparse

        from torch._dynamo.repro.after_aot import repro_run

        called = []
        gm = torch.fx.symbolic_trace(TupleOut())
        args = [torch.randn(4, device=device)]

        def fake_compile_fx_inner(gm, compile_args, **kwargs):
            def compiled(real_args):
                return [gm(*real_args)]

            return compiled

        with patch(
            "torch._dynamo.repro.after_aot.repro_common", return_value=(gm, args)
        ):
            with patch(
                "torch._inductor.compile_fx.compile_fx_inner", fake_compile_fx_inner
            ):
                with patch(
                    "torch.accelerator.synchronize",
                    side_effect=lambda: called.append(1),
                ):
                    repro_run(
                        argparse.Namespace(accuracy="", is_inference=False), None, None
                    )

        self.assertGreater(len(called), 0)


instantiate_device_type_tests(TestWrapCompilerDebugSync, globals(), allow_xpu=True)
instantiate_device_type_tests(
    TestAfterAotAccelerator, globals(), only_for=("cuda", "xpu"), allow_xpu=True
)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
