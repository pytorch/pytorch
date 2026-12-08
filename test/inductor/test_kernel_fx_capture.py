# Owner(s): ["module: inductor"]

from __future__ import annotations

import contextlib
import importlib.util
import json
import os
import tempfile

import torch
from torch._inductor import config, kernel_fx_capture as kfc
from torch._inductor.test_case import run_tests, TestCase


@contextlib.contextmanager
def _capture_env(
    *,
    enabled: bool = True,
    mode: str = "runtime",
    output_dir: str | None = None,
    kernel_filter: str | None = None,
    save_tensors: bool = True,
    export_provenance: bool = True,
    split_reductions: bool = True,
    cpp_wrapper: bool = False,
):
    kfc.clear_registered_plans()
    records: list[kfc.KernelFxCaptureRecord] = []
    kfc.set_capture_hook(records.append)
    torch._dynamo.reset()
    patches: dict[str, object] = {
        "kernel_fx_capture.enabled": enabled,
        "kernel_fx_capture.mode": mode,
        "kernel_fx_capture.kernel_filter": kernel_filter,
        "kernel_fx_capture.save_tensors": save_tensors,
        "kernel_fx_capture.export_provenance": export_provenance,
        "split_reductions": split_reductions,
        "cpp_wrapper": cpp_wrapper,
    }
    if output_dir is not None:
        patches["kernel_fx_capture.output_dir"] = output_dir
    try:
        with config.patch(patches):
            yield records
    finally:
        kfc.set_capture_hook(None)
        torch._dynamo.reset()
        kfc.clear_registered_plans()


def _replay_repro(repro_path: str, data_file: str | None = None):
    spec = importlib.util.spec_from_file_location("captured_repro_mod", repro_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.run_repro(data_file=data_file, device="cpu") if data_file else mod.run_repro(device="cpu")


class TestKernelFxCapture(TestCase):
    def test_disabled_zero_overhead(self):
        with _capture_env(enabled=False) as records:
            x, y = torch.randn(8, 16), torch.randn(8, 16)
            fn = lambda a, b: (a + b) * 2.0  # noqa: E731
            torch.testing.assert_close(torch.compile(fn)(x, y), fn(x, y))
            self.assertEqual(records, [])
            self.assertEqual(len(kfc._GRAPH_PLAN_REGISTRY), 0)

    def test_multi_kernel_capture_and_standalone_replay(self):
        def fn(x, y, w, b):
            c = torch.tensor([1.0, 2.0, 3.0, 4.0])
            z = (x + y).view(-1, 4) + c
            ln = torch.nn.functional.layer_norm(z, (4,), w, b)
            return torch.mm(ln, ln.t()).sum(), ln

        with tempfile.TemporaryDirectory() as tmpdir, _capture_env(output_dir=tmpdir) as records:
            x, y, w, b = torch.randn(4, 4), torch.randn(4, 4), torch.randn(4), torch.randn(4)
            compiled = torch.compile(fn)
            for inv in (1, 2):
                start = len(records)
                xi, yi = (x, y) if inv == 1 else (torch.randn(4, 4), torch.randn(4, 4))
                for got, ref in zip(compiled(xi, yi, w, b), fn(xi, yi, w, b)):
                    torch.testing.assert_close(got, ref)
                step_recs = records[start:]
                self.assertGreaterEqual(len(step_recs), 3)
                for rec in step_recs:
                    self.assertTrue(rec.repro_path and os.path.exists(rec.repro_path))
                    self.assertTrue(rec.data_path and rec.data_path.endswith(f"data_step_{inv}.pth"))
                    outs, payload = _replay_repro(rec.repro_path, os.path.basename(rec.data_path))
                    for rep, cap in zip(outs, payload["outputs"].values()):
                        torch.testing.assert_close(rep, cap)

    def test_inplace_and_view_slice_mutations(self):
        def fn_chained(x, y):
            m = torch.mm((x + y) * 2.0, y.t()).sum(dim=-1)
            x.add_(1.0)
            b = x * 3.0
            x.mul_(0.5)
            return m, b

        def fn_slice(x, y):
            z = x.sum(dim=-1)
            x[:, :4].copy_(y)
            return z + x.sum(dim=-1)

        with tempfile.TemporaryDirectory() as tmpdir:
            with _capture_env(output_dir=tmpdir) as recs:
                x0, y = torch.randn(8, 16), torch.randn(8, 16)
                xc, xr = x0.clone(), x0.clone()
                for got, ref in zip(torch.compile(fn_chained)(xc, y), fn_chained(xr, y)):
                    torch.testing.assert_close(got, ref)
                torch.testing.assert_close(xc, xr)
                self.assertGreaterEqual(len(recs), 2)
                for r in recs:
                    outs, p = _replay_repro(r.repro_path, os.path.basename(r.data_path))
                    self.assertEqual(len(outs), len(p["outputs"]))

            with _capture_env(output_dir=tmpdir) as recs:
                x0, y = torch.randn(6, 8), torch.randn(6, 4)
                xc, xr = x0.clone(), x0.clone()
                torch.testing.assert_close(torch.compile(fn_slice)(xc, y), fn_slice(xr, y))
                torch.testing.assert_close(xc, xr)
                self.assertGreaterEqual(len(recs), 1)
                for r in recs:
                    outs, p = _replay_repro(r.repro_path, os.path.basename(r.data_path))
                    self.assertEqual(len(outs), len(p["outputs"]))

    def test_dynamic_shapes_and_split_reductions(self):
        def fn_dyn(x, y):
            return torch.mm(torch.relu(x + y), y.t()).sum(dim=-1)

        with tempfile.TemporaryDirectory() as tmpdir:
            with _capture_env(output_dir=tmpdir) as records:
                compiled = torch.compile(fn_dyn, dynamic=True)
                for m, k in ((5, 8), (9, 12)):
                    start = len(records)
                    x, y = torch.randn(m, k), torch.randn(m, k)
                    torch.testing.assert_close(compiled(x, y), fn_dyn(x, y))
                    for r in records[start:]:
                        outs, p = _replay_repro(r.repro_path, os.path.basename(r.data_path))
                        for rep, cap in zip(outs, p["outputs"].values()):
                            torch.testing.assert_close(rep, cap)

            with _capture_env(output_dir=tmpdir, split_reductions=True) as records:
                x = torch.randn(4, 2048)
                fn_red = lambda t: (t * t + 1.0).sum(dim=-1)  # noqa: E731
                torch.testing.assert_close(torch.compile(fn_red)(x), fn_red(x))
                self.assertGreaterEqual(len(records), 1)
                self.assertTrue(all(r.repro_path and os.path.exists(r.repro_path) for r in records))

    def test_kernel_filter_and_save_tensors_false(self):
        def fn(x, y):
            return torch.mm((x + y) * 2.0, y.t()) + 1.0

        with tempfile.TemporaryDirectory() as tmpdir:
            with _capture_env(output_dir=tmpdir, kernel_filter="mm", save_tensors=True) as recs:
                x, y = torch.randn(4, 4), torch.randn(4, 4)
                torch.testing.assert_close(torch.compile(fn)(x, y), fn(x, y))
                dumped = [r for r in recs if r.repro_path is not None]
                self.assertEqual(len(dumped), 1)
                self.assertIn("mm", dumped[0].kernel_name)
                outs, p = _replay_repro(dumped[0].repro_path, os.path.basename(dumped[0].data_path))
                for rep, cap in zip(outs, p["outputs"].values()):
                    torch.testing.assert_close(rep, cap)

            with _capture_env(output_dir=tmpdir, save_tensors=False) as recs:
                x, y = torch.randn(4, 4), torch.randn(4, 4)
                torch.testing.assert_close(torch.compile(fn)(x, y), fn(x, y))
                self.assertGreaterEqual(len(recs), 3)
                self.assertTrue(all(r.repro_path and os.path.exists(r.repro_path) and r.data_path is None for r in recs))

    def test_helper_computed_buffer_and_fx_cache_bypass(self):
        from torch._inductor import ir

        g = torch.fx.Graph()
        px = g.placeholder("x")
        n_mean = g.call_function(torch.ops.aten.mean.dim, (px, [-1], True))
        n_mean.meta["val"] = torch.empty(4, 1)
        n_sub = g.call_function(torch.ops.aten.sub.Tensor, (px, n_mean))
        n_sub.meta["val"] = torch.empty(4, 8)
        g.output(n_sub)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        layout = ir.FixedLayout(torch.device("cpu"), torch.float32, [4, 8], [8, 1])
        buf_helper = ir.ComputedBuffer(name="buf_helper", layout=layout, data=None)
        buf_fused = ir.ComputedBuffer(name="buf_fused", layout=layout, data=None)
        buf_helper.origins = buf_fused.origins = {n_sub}

        class _FakeGraph:
            orig_gm, buffers, removed_buffers = gm, [buf_helper, buf_fused], {"buf_fused"}
            _fx_capture_env = {n_sub: ir.TensorBox.create(buf_fused)}

        self.assertNotIn("buf_helper", kfc.build_kernel_fx_buffer_map(_FakeGraph()))

        with tempfile.TemporaryDirectory() as tmpdir, config.patch({"fx_graph_cache": True}):
            x, y = torch.randn(4, 4), torch.randn(4, 4)
            fn = lambda a, b: (a + b) * 3.0  # noqa: E731
            torch._dynamo.reset()
            torch.testing.assert_close(torch.compile(fn)(x, y), fn(x, y))
            with _capture_env(output_dir=tmpdir) as recs:
                torch.testing.assert_close(torch.compile(fn)(x, y), fn(x, y))
                self.assertGreaterEqual(len(recs), 1)
                self.assertTrue(all(r.repro_path and os.path.exists(r.repro_path) for r in recs))

    def test_static_mode_and_provenance_export(self):
        fn = lambda x, y: torch.mm((x + y) * 2.0, y.t()) + 1.0  # noqa: E731
        with tempfile.TemporaryDirectory() as tmpdir:
            with _capture_env(mode="static", output_dir=tmpdir, export_provenance=True) as recs:
                x, y = torch.randn(4, 4), torch.randn(4, 4)
                compiled = torch.compile(fn)
                torch.testing.assert_close(compiled(x, y), fn(x, y))
                n1 = len(recs)
                self.assertGreaterEqual(n1, 3)
                # Second invocation adds zero runtime records.
                torch.testing.assert_close(compiled(x, y), fn(x, y))
                self.assertEqual(len(recs), n1)
                with open(recs[0].provenance_path, encoding="utf-8") as f:
                    prov = json.load(f)
                self.assertEqual(prov["version"], 2.0)
                self.assertIn("cppCodeToPost", prov)
                self.assertIn("postToCppCode", prov)
                self.assertTrue(any(s.get("original_aten") for s in prov["steps"]))
                for r in recs:
                    self.assertTrue(r.repro_path and os.path.exists(r.repro_path) and r.data_path is None)
                    spec = importlib.util.spec_from_file_location(f"syn_{r.step_id}", r.repro_path)
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
                    self.assertGreaterEqual(len(mod.run_repro_synthetic(device="cpu")), 1)

    def test_cpp_wrapper_static_and_runtime_capture(self):
        fn = lambda x, y: torch.mm((x + y) * 2.0, y.t()) + 1.0  # noqa: E731
        with tempfile.TemporaryDirectory() as tmpdir:
            with _capture_env(mode="static", output_dir=tmpdir, cpp_wrapper=True) as recs:
                x, y = torch.randn(4, 4), torch.randn(4, 4)
                torch.testing.assert_close(torch.compile(fn)(x, y), fn(x, y))
                self.assertGreaterEqual(len(recs), 2)
                with open(recs[0].provenance_path, encoding="utf-8") as f:
                    self.assertEqual(json.load(f)["wrapper"], "cpp")

        with tempfile.TemporaryDirectory() as tmpdir:
            aoti_dir = os.path.join(tmpdir, "aoti_tensors")
            prev_env, prev_cwd = os.environ.get("AOTI_TORCH_SAVE_DIR"), os.getcwd()
            os.environ["AOTI_TORCH_SAVE_DIR"] = aoti_dir
            os.chdir(tmpdir)
            try:
                with _capture_env(mode="runtime", output_dir=tmpdir, cpp_wrapper=True) as recs:
                    x, y = torch.randn(4, 4), torch.randn(4, 4)
                    torch.testing.assert_close(torch.compile(fn)(x, y), fn(x, y))
                    self.assertGreaterEqual(len(recs), 2)
                    for r in recs:
                        spec = importlib.util.spec_from_file_location(f"cpp_{r.step_id}", r.repro_path)
                        mod = importlib.util.module_from_spec(spec)
                        spec.loader.exec_module(mod)
                        rep_outs, saved = mod.run_repro_aoti(save_dir=aoti_dir, device="cpu")
                        self.assertEqual(len(rep_outs), len(saved))
                        for rep, cap in zip(rep_outs, saved.values()):
                            torch.testing.assert_close(rep, cap)
            finally:
                os.chdir(prev_cwd)
                if prev_env is None:
                    os.environ.pop("AOTI_TORCH_SAVE_DIR", None)
                else:
                    os.environ["AOTI_TORCH_SAVE_DIR"] = prev_env


if __name__ == "__main__":
    run_tests()
