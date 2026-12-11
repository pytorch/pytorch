# Owner(s): ["module: dynamo"]

import copy
import functools
import operator
import random
import sys
import warnings
from typing import Any, TYPE_CHECKING
from unittest import mock

import torch
import torch._inductor.test_case
import torch.fx.traceback as fx_traceback
import torch.utils.checkpoint
from torch._dynamo.backends.common import aot_autograd
from torch._dynamo.testing import _testing_capture_invoke_subgraph_inductor_compile_gms
from torch._functorch._aot_autograd.autograd_cache import BundledCompiledForward
from torch._guards import detect_fake_mode
from torch._higher_order_ops.effects import with_effects
from torch._higher_order_ops.invoke_subgraph import (
    get_invoke_subgraph_compile_options,
    invoke_subgraph,
)
from torch._inductor.output_code import RegionalOutputCode
from torch._inductor.test_case import run_tests
from torch._inductor.utils import run_and_get_code, run_fw_bw_and_get_code
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx._graph_pickler import GraphPickler
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch.fx.passes.regional_inductor import (
    _can_canonicalize_submod,
    _canonicalize_submod_for_cache,
    regional_inductor,
)
from torch.fx.passes.regional_inductor_invoke_subgraph import (
    regional_inductor_invoke_subgraph,
)
from torch.nn.attention.flex_attention import create_block_mask, flex_attention
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
    skipIfTorchDynamo,
)
from torch.testing._internal.triton_utils import requires_gpu_and_triton


device_type = acc.type if (acc := torch.accelerator.current_accelerator()) else "cpu"

if TYPE_CHECKING:
    from torch._inductor.compile_fx import _CompileFxKwargs


# Open questions / follow-ups
# 1) CSE behavior with meta custom nodes
#   Common subexpression elimination may not differentiate between distinct meta
#   custom nodes and could remove expressions, which might confuse users.
#
# 2) SAC: recompute vs. forward size
#   If the recomputed forward is smaller than the original forward, do we end up
#   compiling only the smaller region?
#
# 3) fx_traceback.annotate nesting
#   How does nesting behave? Are there any ordering requirements?
#
# 4) Planned uses for annotations
#   a) compile flex
#   b) streams
#   c) nn.Module info to organize MoE runtime
#   d) pipeline-parallel stages
#   e) rename graph nodes for easier debugging
#   f) disallow nested regional compile


def aot_eager_regional_inductor(
    serialize=False, on_invoke_subgraph=False, captured_gms=None, partitioner=None
):
    def regional_inductor_fn(gm, *args, **kwargs):
        if captured_gms is not None:
            captured_gms.append(copy.deepcopy(gm))

        if on_invoke_subgraph:
            return regional_inductor_invoke_subgraph(gm, *args, **kwargs)
        else:
            return regional_inductor(gm, *args, **kwargs)

    kwargs = {}
    if partitioner:
        kwargs["partition_fn"] = partitioner
    if serialize:

        def regional_inductor_pickle(gm, *example_args):
            with torch._functorch.config.patch(force_autograd_cache=True):
                result = regional_inductor_fn(gm, *example_args)
            serialized = GraphPickler.dumps(result)

            fake_mode = detect_fake_mode(example_args)
            if fake_mode is None:
                raise AssertionError("Expected fake_mode to be set")
            # Serialize and deserialize the result to confirm pickling works
            # Use a fresh tracing context on the new process
            context = torch._guards.TracingContext(fake_mode)
            with torch._guards.tracing(context):
                result = GraphPickler.loads(serialized, fake_mode)
                if isinstance(result, torch.fx.GraphModule):
                    result.recompile()
                elif isinstance(result, RegionalOutputCode):
                    result._graph_module.recompile()
                else:
                    raise RuntimeError(f"Unexpected type: {type(result)}")
                return result

        return aot_autograd(
            fw_compiler=regional_inductor_pickle,
            bw_compiler=regional_inductor_pickle,
            **kwargs,
        )

    return aot_autograd(
        fw_compiler=regional_inductor_fn,
        bw_compiler=regional_inductor_fn,
        **kwargs,
    )


@skipIfTorchDynamo("Not a suitable dynamo wrapped test")
@instantiate_parametrized_tests
class RegionalInductorTests(torch._inductor.test_case.TestCase):
    @parametrize("serialize", [False, True])
    def test_simple(self, serialize):
        def fn(x, y):
            sin = torch.sin(x)

            with fx_traceback.annotate({"compile_with_inductor": 0}):
                mul = sin * y
                add = mul + 1

            return torch.sin(add)

        opt_fn = torch.compile(
            fn, backend=aot_eager_regional_inductor(serialize=serialize), fullgraph=True
        )
        x = torch.randn(10, requires_grad=True)
        y = torch.randn(10, requires_grad=True)

        # Check that inductor compilation is called twice
        _, codes = run_fw_bw_and_get_code(lambda: opt_fn(x, y))
        self.assertEqual(len(codes), 2)

    def test_boxed_calling_convention(self):
        def fn(x, y):
            sin = torch.sin(x)

            with fx_traceback.annotate({"compile_with_inductor": 0}):
                mul = sin * y
                add = mul + 1

            return torch.sin(add)

        opt_fn = torch.compile(
            fn, backend=aot_eager_regional_inductor(serialize=False), fullgraph=True
        )
        x = torch.randn(10, requires_grad=True)
        y = torch.randn(10, requires_grad=True)

        # Check that inductor compilation is called twice
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            _, codes = run_fw_bw_and_get_code(lambda: opt_fn(x, y))

        msgs = [str(warn.message) for warn in w]
        self.assertTrue(
            not any(
                "Your compiler for AOTAutograd is returning a function that doesn't take boxed arguments"
                in m
                for m in msgs
            )
        )

    @parametrize("serialize", [False, True])
    def test_repeated_blocks(self, serialize):
        def fn(x, y):
            sin = torch.sin(x)

            with fx_traceback.annotate({"compile_with_inductor": 0}):
                mul = sin * y
                add = mul + 1

            return torch.sin(add)

        class Mod(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x, y):
                a = fn(x, y)
                return fn(a, y)

        mod = Mod()

        opt_mod = torch.compile(
            mod,
            backend=aot_eager_regional_inductor(serialize=serialize),
            fullgraph=True,
        )
        x = torch.randn(10, requires_grad=True)
        y = torch.randn(10, requires_grad=True)

        # Check that inductor compilation is called 3 times:
        # 2 identical forward partitions deduplicate to 1, plus 2 distinct
        # backward partitions, totalling 3.
        _, codes = run_fw_bw_and_get_code(lambda: opt_mod(x, y))
        self.assertEqual(len(codes), 3)

    @parametrize("serialize", [False, True])
    @parametrize("layer", ["rms_norm", "layer_norm", "chunk_swiglu"])
    def test_dedup_repeated_layers_o1_scaling(self, serialize, layer):
        """Identical repeated layers share one standalone_compile call (O(1) in layer count).

        layer_norm and chunk_swiglu read their outputs through operator.getitem.
        """

        def block(x, w, layer_id):
            with fx_traceback.annotate({"compile_with_inductor": layer_id}):
                if layer == "rms_norm":
                    x = torch.nn.functional.rms_norm(x, [x.shape[-1]], w, 1e-6)
                elif layer == "layer_norm":
                    x = torch.nn.functional.layer_norm(x, [x.shape[-1]], w)
                else:
                    gate, up = (x * w).chunk(2, dim=-1)
                    x = torch.cat([torch.nn.functional.silu(gate) * up, gate], dim=-1)
            return torch.sin(x)

        class MultiLayer(torch.nn.Module):
            def __init__(self, n_layers: int):
                super().__init__()
                self.ws = torch.nn.ParameterList(
                    [torch.nn.Parameter(torch.ones(64)) for _ in range(n_layers)]
                )

            def forward(self, x):
                for idx, w in enumerate(self.ws):
                    x = block(x, w, idx)
                return x

        def run_layers(n_layers: int) -> int:
            mod = MultiLayer(n_layers)
            x_ref = torch.randn(16, 64, requires_grad=True)
            mod(x_ref).sum().backward()

            mod_c = copy.deepcopy(mod)
            for p in mod_c.parameters():
                p.grad = None
            x_c = x_ref.detach().clone().requires_grad_(True)

            opt = torch.compile(
                mod_c,
                backend=aot_eager_regional_inductor(serialize=serialize),
                fullgraph=True,
            )
            with mock.patch.object(
                torch._inductor,
                "standalone_compile",
                wraps=torch._inductor.standalone_compile,
            ) as spy_compile:
                out_c = opt(x_c)
                out_c.sum().backward()

            self.assertEqual(out_c, mod(x_ref), atol=1e-4, rtol=1e-4)
            self.assertEqual(x_c.grad, x_ref.grad, atol=1e-4, rtol=1e-4)
            for w_c, w in zip(mod_c.ws, mod.ws):
                self.assertEqual(w_c.grad, w.grad, atol=1e-4, rtol=1e-4)
            return spy_compile.call_count

        calls_6 = run_layers(6)
        calls_12 = run_layers(12)
        self.assertLessEqual(calls_6, 5)
        self.assertEqual(calls_6, calls_12)

    def test_dedup_negative_controls_and_dynamic_symbols(self):
        """Differing config, true input aliasing, dtype, shape, or distinct
        symbolic dims must not share a compiled artifact."""
        with self.subTest("distinct_config_aliasing_dtype_shape"):

            def distinct_fn(a, b, c, d):
                with fx_traceback.annotate(
                    {
                        "compile_with_inductor": {
                            "inductor_configs": {"max_autotune": False}
                        }
                    }
                ):
                    r1 = a + b
                s1 = torch.sin(r1)
                with fx_traceback.annotate(
                    {
                        "compile_with_inductor": {
                            "inductor_configs": {"max_autotune": True}
                        }
                    }
                ):
                    r2 = s1 + b
                s2 = torch.sin(r2)
                # Two distinct placeholders sharing the exact same storage.
                v1, v2 = s2.view(8, 16), s2.view(16, 8).view(8, 16)
                with fx_traceback.annotate(
                    {
                        "compile_with_inductor": {
                            "inductor_configs": {"max_autotune": False}
                        }
                    }
                ):
                    r3 = v1 + v2
                c_in = c + torch.sin(r3).mean().to(c.dtype)
                with fx_traceback.annotate(
                    {
                        "compile_with_inductor": {
                            "inductor_configs": {"max_autotune": False}
                        }
                    }
                ):
                    r4 = c_in + c
                d_in = d + torch.sin(r4).mean().to(d.dtype)
                with fx_traceback.annotate(
                    {
                        "compile_with_inductor": {
                            "inductor_configs": {"max_autotune": False}
                        }
                    }
                ):
                    r5 = d_in + d
                return r5.sum()

            opt_d = torch.compile(
                distinct_fn,
                backend=aot_eager_regional_inductor(serialize=False),
                fullgraph=True,
            )
            a = torch.randn(8, 16)
            b = torch.randn(8, 16)
            c = torch.randn(8, 16, dtype=torch.float64)
            d = torch.randn(4, 16)
            with mock.patch.object(
                torch._inductor,
                "standalone_compile",
                wraps=torch._inductor.standalone_compile,
            ) as spy_compile:
                self.assertEqual(opt_d(a, b, c, d), distinct_fn(a, b, c, d))
            self.assertEqual(spy_compile.call_count, 5)

        # Dynamic symbols: chain an unmarked op between b and c so all 3
        # regions stay separate partitions. Regions 0 and 1 share x's symbol
        # (hit -> 1 compile); region 2 uses y's distinct symbol (miss -> 2nd
        # compile, keeping ShapeEnv guards intact on both symbols).
        with self.subTest("dynamic_symbols"):

            def sym_fn(x, y):
                with fx_traceback.annotate({"compile_with_inductor": 0}):
                    a = x * 2 + 1
                s = torch.sin(a)
                with fx_traceback.annotate({"compile_with_inductor": 1}):
                    b = s * 2 + 1
                y_in = y + torch.sin(b).sum()
                with fx_traceback.annotate({"compile_with_inductor": 2}):
                    c = y_in * 2 + 1
                return b.sum() + c.sum()

            x = torch.randn(16, 32)
            y = torch.randn(16, 32)
            torch._dynamo.mark_dynamic(x, 0)
            torch._dynamo.mark_dynamic(y, 0)
            opt_s = torch.compile(
                sym_fn,
                backend=aot_eager_regional_inductor(serialize=False),
                fullgraph=True,
            )
            with mock.patch.object(
                torch._inductor,
                "standalone_compile",
                wraps=torch._inductor.standalone_compile,
            ) as spy_compile:
                self.assertEqual(opt_s(x, y), sym_fn(x, y))
                self.assertEqual(opt_s(x[:6], y[:10]), sym_fn(x[:6], y[:10]))
            self.assertEqual(spy_compile.call_count, 2)

        # BypassAOTAutogradCache fallback: freezing=True, torch.cond, and
        # shape_env=None must fall back cleanly instead of raising.
        # fx_graph_cache=False still deduplicates.
        def plain_two_regions(x):
            with fx_traceback.annotate({"compile_with_inductor": 0}):
                a = x * 2 + 1
            m = torch.sin(a)
            with fx_traceback.annotate({"compile_with_inductor": 1}):
                b = m * 2 + 1
            return b

        x_small = torch.randn(8, 16)
        with self.subTest("fx_graph_cache_false"):
            with (
                torch._inductor.config.patch(fx_graph_cache=False),
                mock.patch.object(
                    torch._inductor,
                    "standalone_compile",
                    wraps=torch._inductor.standalone_compile,
                ) as spy_compile,
            ):
                opt_nocache = torch.compile(
                    plain_two_regions,
                    backend=aot_eager_regional_inductor(serialize=False),
                    fullgraph=True,
                )
                self.assertEqual(opt_nocache(x_small), plain_two_regions(x_small))
            self.assertEqual(spy_compile.call_count, 1)

        with self.subTest("freezing_true"):
            with (
                torch.no_grad(),
                torch._inductor.config.patch(freezing=True),
            ):
                opt_freeze = torch.compile(
                    plain_two_regions,
                    backend=aot_eager_regional_inductor(serialize=False),
                    fullgraph=True,
                )
                self.assertEqual(opt_freeze(x_small), plain_two_regions(x_small))

        with self.subTest("torch_cond"):

            def cond_region(x):
                with fx_traceback.annotate({"compile_with_inductor": 0}):
                    return torch.cond(
                        x.sum() > 0, lambda t: t + 1, lambda t: t - 1, (x,)
                    )

            opt_cond = torch.compile(
                cond_region,
                backend=aot_eager_regional_inductor(serialize=False),
                fullgraph=True,
            )
            self.assertEqual(opt_cond(x_small), cond_region(x_small))

        with self.subTest("shape_env_none"):
            with FakeTensorMode(shape_env=None) as fm_nose:
                fx_nose = fm_nose.from_tensor(torch.ones(4, 4))
                g_nose = torch.fx.Graph()
                pn = g_nose.placeholder("x")
                pn.meta["val"] = fx_nose
                an = g_nose.call_function(torch.ops.aten.add.Tensor, (pn, 1.0))
                an.meta["val"] = fx_nose + 1.0
                an.meta["custom"] = {"compile_with_inductor": 0}
                g_nose.output(an)
                gm_nose = torch.fx.GraphModule({}, g_nose)
                with torch._guards.tracing(torch._guards.TracingContext(fm_nose)):
                    compiled_nose = regional_inductor(gm_nose, None)
            self.assertEqual(compiled_nose([torch.ones(4, 4)]), torch.full((4, 4), 2.0))

        with self.subTest("preexisting_arg_0"):
            # Pre-existing arg_0 placeholder name must still canonicalize identically.
            g1 = torch.fx.Graph()
            p1, p2 = g1.placeholder("x"), g1.placeholder("arg_0")
            g1.output(g1.call_function(torch.ops.aten.add.Tensor, (p1, p2)))
            gm1 = torch.fx.GraphModule({}, g1)

            g2 = torch.fx.Graph()
            q1, q2 = g2.placeholder("p"), g2.placeholder("q")
            g2.output(g2.call_function(torch.ops.aten.add.Tensor, (q1, q2)))
            gm2 = torch.fx.GraphModule({}, g2)

            _canonicalize_submod_for_cache(gm1)
            _canonicalize_submod_for_cache(gm2)
            self.assertEqual(gm1.code, gm2.code)

        # Direct pre-AOT hand-built graphs with mutable ops (OpOverload,
        # OpOverloadPacket, call_method) on aliased views of different base
        # shapes must skip canonicalization, not collide, and match eager.
        for kind in ("overload", "packet", "method"):
            with self.subTest(mutable_kind=kind):
                with FakeTensorMode(shape_env=ShapeEnv()) as fake_mode:
                    base_2d = fake_mode.from_tensor(torch.ones(4, 4))
                    v0a = base_2d.view(-1)[0:8]
                    v0b = base_2d.view(-1)[4:12]
                    base_1d = fake_mode.from_tensor(torch.ones(16))
                    v1a = base_1d[0:8]
                    v1b = base_1d[4:12]

                    ga = torch.fx.Graph()
                    n0a, n0b = ga.placeholder("v0a"), ga.placeholder("v0b")
                    n1a, n1b = ga.placeholder("v1a"), ga.placeholder("v1b")
                    for n, v in ((n0a, v0a), (n0b, v0b), (n1a, v1a), (n1b, v1b)):
                        n.meta["val"] = v

                    def _emit_add_(lhs, val, rid):
                        if kind == "overload":
                            node = ga.call_function(
                                torch.ops.aten.add_.Tensor, (lhs, 1.0)
                            )
                        elif kind == "packet":
                            node = ga.call_function(torch.ops.aten.add_, (lhs, 1.0))
                        else:
                            node = ga.call_method("add_", (lhs, 1.0))
                        node.meta["val"] = val
                        node.meta["custom"] = {
                            "compile_with_inductor": {"inductor_region": rid}
                        }
                        return node

                    op0a = _emit_add_(n0a, v0a, 0)
                    op0b = ga.call_function(torch.ops.aten.add.Tensor, (op0a, n0b))
                    op0b.meta["val"] = v0a + v0b
                    op0b.meta["custom"] = {
                        "compile_with_inductor": {"inductor_region": 0}
                    }
                    op1a = _emit_add_(n1a, v1a, 1)
                    op1b = ga.call_function(torch.ops.aten.add.Tensor, (op1a, n1b))
                    op1b.meta["val"] = v1a + v1b
                    op1b.meta["custom"] = {
                        "compile_with_inductor": {"inductor_region": 1}
                    }
                    ga.output((op0b, op1b))
                    gm_alias = torch.fx.GraphModule({}, ga)
                    with (
                        mock.patch.object(
                            torch._inductor,
                            "standalone_compile",
                            wraps=torch._inductor.standalone_compile,
                        ) as spy_compile,
                        torch._guards.tracing(torch._guards.TracingContext(fake_mode)),
                    ):
                        compiled_alias = regional_inductor(gm_alias, None)
                self.assertEqual(spy_compile.call_count, 2)
                r0_base = torch.ones(4, 4)
                r1_base = torch.ones(16)
                o0, o1 = compiled_alias(
                    [
                        r0_base.view(-1)[0:8],
                        r0_base.view(-1)[4:12],
                        r1_base[0:8],
                        r1_base[4:12],
                    ]
                )
                expected = torch.tensor([4.0, 4.0, 4.0, 4.0, 3.0, 3.0, 3.0, 3.0])
                self.assertEqual(o0, expected)
                self.assertEqual(o1, expected)

    def test_dedup_symint_placeholders(self):
        """Two regions computing `s // 2` share one compile when they read the same
        SymInt placeholder, and compile once each when they read distinct ones."""
        for share_symbol, expected_calls in ((True, 1), (False, 2)):
            shape_env = ShapeEnv(duck_shape=False)
            with FakeTensorMode(shape_env=shape_env) as fake_mode:
                sizes = [
                    shape_env.create_symintnode(
                        shape_env.create_symbol(
                            8, source=torch._dynamo.source.ConstantSource(f"s{i}")
                        ),
                        hint=8,
                    )
                    for i in range(2)
                ]
                if share_symbol:
                    sizes[1] = sizes[0]

                graph = torch.fx.Graph()
                size_nodes = []
                for i, size in enumerate(sizes):
                    if i == 1 and share_symbol:
                        size_nodes.append(size_nodes[0])
                        continue
                    size_node = graph.placeholder(str(size), type_expr=torch.SymInt)
                    size_node.meta["val"] = size
                    size_nodes.append(size_node)

                outputs = []
                for i, (size, size_node) in enumerate(zip(sizes, size_nodes)):
                    custom = {"compile_with_inductor": {"inductor_region": i}}
                    fake_x = torch.empty((size, 16))
                    x_node = graph.placeholder(f"x{i}")
                    x_node.meta["val"] = fake_x
                    half = graph.call_function(operator.floordiv, (size_node, 2))
                    half.meta["val"] = size // 2
                    view = graph.call_function(
                        torch.ops.aten.view.default, (x_node, [half, 2, 16])
                    )
                    view.meta["val"] = fake_x.view(size // 2, 2, 16)
                    out = graph.call_function(torch.ops.aten.add.Tensor, (view, 1.0))
                    out.meta["val"] = view.meta["val"] + 1.0
                    for node in (half, view, out):
                        node.meta["custom"] = custom
                    outputs.append(out)
                graph.output(tuple(outputs))

                num_guards = len(shape_env.guards)
                with (
                    mock.patch.object(
                        torch._inductor,
                        "standalone_compile",
                        wraps=torch._inductor.standalone_compile,
                    ) as spy_compile,
                    torch._guards.tracing(torch._guards.TracingContext(fake_mode)),
                ):
                    compiled = regional_inductor(torch.fx.GraphModule({}, graph), None)
            self.assertEqual(spy_compile.call_count, expected_calls)

            # Each compile adds guards on its own symbol; a shared artifact for
            # distinct symbols would add none on the second one.
            compile_guards = [str(g.expr) for g in shape_env.guards[num_guards:]]
            for size in sizes:
                self.assertTrue(any(str(size) in g for g in compile_guards))

            args = [8] if share_symbol else [8, 8]
            outs = compiled([*args, torch.ones(8, 16), torch.ones(8, 16)])
            for out in outs:
                self.assertEqual(out, torch.full((4, 2, 16), 2.0))

    def test_dedup_preserves_compile_with_inductor_key_for_lite_modes(self):
        """Two regions share one compile under selective_decompose and
        fallback_by_default, and that compile still emits a fused kernel."""

        def two_rmsnorm_silu(x, w):
            # Both regions read an intermediate, so their inputs come in the same order.
            out = torch.sin(x)
            for i in range(2):
                with fx_traceback.annotate(
                    {"compile_with_inductor": {"inductor_region": i}}
                ):
                    out = torch.nn.functional.silu(
                        torch.nn.functional.rms_norm(out, [16], w)
                    )
            return out

        x = torch.randn(4, 16)
        w = torch.randn(16)
        for lite_option in ("selective_decompose", "fallback_by_default"):
            with (
                torch._inductor.config.patch({lite_option: True}),
                mock.patch.object(
                    torch._inductor,
                    "standalone_compile",
                    wraps=torch._inductor.standalone_compile,
                ) as spy_compile,
            ):
                opt = torch.compile(
                    two_rmsnorm_silu,
                    backend=aot_eager_regional_inductor(serialize=False),
                    fullgraph=True,
                )
                out, codes = run_and_get_code(opt, x, w)
            self.assertEqual(out, two_rmsnorm_silu(x, w))
            self.assertEqual(spy_compile.call_count, 1)
            # Without the compile_with_inductor key, every op falls back to ATen.
            self.assertEqual(len(codes), 1)
            self.assertIn("cpp_fused", codes[0])

    @requires_gpu_and_triton
    def test_dedup_bypasses_non_tree_cudagraphs(self):
        """With cudagraphs=True and cudagraph_trees=False, regions must not
        share one static_outputs buffer across call sites."""

        def two_regions(x, y):
            with fx_traceback.annotate(
                {
                    "compile_with_inductor": {
                        "inductor_configs": {
                            "triton.cudagraphs": True,
                            "triton.cudagraph_trees": False,
                        }
                    }
                }
            ):
                a = x * 2 + 1
            b_in = torch.sin(a) + y
            with fx_traceback.annotate(
                {
                    "compile_with_inductor": {
                        "inductor_configs": {
                            "triton.cudagraphs": True,
                            "triton.cudagraph_trees": False,
                        }
                    }
                }
            ):
                b = b_in * 2 + 1
            return a + b

        x = torch.randn(16, 32, device=device_type)
        y = torch.randn(16, 32, device=device_type)
        opt = torch.compile(
            two_regions,
            backend=aot_eager_regional_inductor(serialize=False),
            fullgraph=True,
        )
        with mock.patch.object(
            torch._inductor,
            "standalone_compile",
            wraps=torch._inductor.standalone_compile,
        ) as spy_compile:
            self.assertEqual(opt(x, y), two_regions(x, y))
        self.assertEqual(spy_compile.call_count, 2)

    def test_dedup_skips_as_strided_with_storage_offset(self):
        """as_strided's storage_offset counts from the input's storage start, so regions
        reading views at different offsets compile separately."""

        def fn(b0, b1):
            # Same code in both regions; the views start at storage_offset 0 and 2.
            vx, vy = b0[0:8], b1[2:10]
            with fx_traceback.annotate(
                {"compile_with_inductor": {"inductor_region": 0}}
            ):
                a = vx.as_strided((4,), (1,), 2) + 1.0
            with fx_traceback.annotate(
                {"compile_with_inductor": {"inductor_region": 1}}
            ):
                b = vy.as_strided((4,), (1,), 2) + 1.0
            return a, b

        b0, b1 = torch.arange(12.0), torch.arange(12.0) * 10
        for force_disable_caches in (False, True):
            with self.subTest(force_disable_caches=force_disable_caches):
                torch._dynamo.reset()
                opt = torch.compile(
                    fn,
                    backend=aot_eager_regional_inductor(serialize=False),
                    fullgraph=True,
                )
                with (
                    torch.compiler.config.patch(
                        force_disable_caches=force_disable_caches
                    ),
                    mock.patch.object(
                        torch._inductor,
                        "standalone_compile",
                        wraps=torch._inductor.standalone_compile,
                    ) as spy_compile,
                ):
                    self.assertEqual(opt(b0, b1), fn(b0, b1))
                self.assertEqual(spy_compile.call_count, 2)

    def test_dedup_cache_key_error_compiles_without_dedup_unless_strict(self):
        """A region whose cache key raises compiles without dedup, as AOTAutogradCache.load
        does; strict_autograd_cache raises the error."""

        def two_regions(x):
            with fx_traceback.annotate({"compile_with_inductor": 0}):
                a = x * 2 + 1
            m = torch.sin(a)
            with fx_traceback.annotate({"compile_with_inductor": 1}):
                b = m * 2 + 1
            return b

        x = torch.randn(8, 16)
        # The cache key expects a CustomPartitionerFn and raises on a plain function.
        with torch._inductor.config.patch(
            custom_partitioner_fn=lambda gm, inputs, **kwargs: (gm, gm)
        ):
            opt = torch.compile(
                two_regions,
                backend=aot_eager_regional_inductor(serialize=False),
                fullgraph=True,
            )
            self.assertEqual(opt(x), two_regions(x))

            torch._dynamo.reset()
            with torch._functorch.config.patch(strict_autograd_cache=True):
                opt_strict = torch.compile(
                    two_regions,
                    backend=aot_eager_regional_inductor(serialize=False),
                    fullgraph=True,
                )
                with self.assertRaisesRegex(
                    torch._dynamo.exc.BackendCompilerFailed,
                    "Expected CustomPartitionerFn",
                ):
                    opt_strict(x)

    def test_dedup_skips_side_effects_in_hops_and_container_inputs(self):
        """A mutation inside a HOP subgraph, side-effecting HOPs, or a container input skips canonicalization."""
        from torch._higher_order_ops.cutedsl_kernel_wrap import (
            cutedsl_kernel_wrapper_mutation,
        )
        from torch._higher_order_ops.print import print as hop_print
        from torch._higher_order_ops.register_hook import register_hook_op
        from torch._higher_order_ops.triton_kernel_wrap import (
            triton_kernel_wrapper_mutation,
        )

        inner = torch.fx.Graph()
        inner_x = inner.placeholder("x")
        inner.output((inner.call_function(torch.ops.aten.add_.Tensor, (inner_x, 1.0)),))
        hop_graph = torch.fx.Graph()
        hop_x = hop_graph.placeholder("x")
        subgraph = hop_graph.get_attr("subgraph_0")
        hop_graph.output(
            (hop_graph.call_function(invoke_subgraph, (subgraph, "subgraph_0", hop_x)),)
        )
        hop_gm = torch.fx.GraphModule(
            {"subgraph_0": torch.fx.GraphModule({}, inner)}, hop_graph
        )
        self.assertFalse(_can_canonicalize_submod(hop_gm, [torch.ones(4)]))

        effects_graph = torch.fx.Graph()
        token = effects_graph.placeholder("token")
        effects_graph.output(
            (
                effects_graph.call_function(
                    with_effects, (token, torch.ops.aten._print.default, "hi")
                ),
            )
        )
        effects_gm = torch.fx.GraphModule({}, effects_graph)
        self.assertFalse(_can_canonicalize_submod(effects_gm, [torch.ones(0)]))

        for hop in (triton_kernel_wrapper_mutation, cutedsl_kernel_wrapper_mutation):
            with self.subTest(user_kernel_hop=hop.name()):
                kernel_graph = torch.fx.Graph()
                kx = kernel_graph.placeholder("x")
                kernel_graph.output(
                    (
                        kernel_graph.call_function(
                            hop,
                            (),
                            {
                                "kernel_idx": 0,
                                "constant_args_idx": 0,
                                "kwargs": {"x": kx},
                            },
                        ),
                    )
                )
                self.assertFalse(
                    _can_canonicalize_submod(
                        torch.fx.GraphModule({}, kernel_graph), [torch.ones(4)]
                    )
                )

        print_graph = torch.fx.Graph()
        px = print_graph.placeholder("x")
        print_graph.output((print_graph.call_function(hop_print, ("{x}",), {"x": px}),))
        self.assertFalse(
            _can_canonicalize_submod(
                torch.fx.GraphModule({}, print_graph), [torch.ones(4)]
            )
        )

        hook_body = torch.fx.Graph()
        grad = hook_body.placeholder("grad")
        hook_body.output(
            (hook_body.call_function(torch.ops.aten.add.Tensor, (grad, 1.0)),)
        )
        hook_graph = torch.fx.Graph()
        hx = hook_graph.placeholder("x")
        hook_attr = hook_graph.get_attr("hook_0")
        hook_graph.output(
            (hook_graph.call_function(register_hook_op, (hx, hook_attr)),)
        )
        hook_gm = torch.fx.GraphModule(
            {"hook_0": torch.fx.GraphModule({}, hook_body)}, hook_graph
        )
        self.assertFalse(_can_canonicalize_submod(hook_gm, [torch.ones(4)]))

        add_graph = torch.fx.Graph()
        add_x = add_graph.placeholder("x")
        add_graph.output(
            (add_graph.call_function(torch.ops.aten.add.Tensor, (add_x, 1.0)),)
        )
        add_gm = torch.fx.GraphModule({}, add_graph)
        self.assertTrue(_can_canonicalize_submod(add_gm, [torch.ones(4)]))
        self.assertFalse(_can_canonicalize_submod(add_gm, [[torch.ones(4)]]))

    @parametrize("serialize", [False, True])
    def test_invoke_subgraph(self, serialize):
        # Checks that get_attr nodes custom metadata is propagated
        @torch.compiler.nested_compile_region
        def gn(x):
            return torch.sin(x)

        def fn(x):
            x = x + 1
            with fx_traceback.annotate({"compile_with_inductor": 0}):
                z = gn(x)
            return torch.sigmoid(z)

        opt_fn = torch.compile(
            fn, backend=aot_eager_regional_inductor(serialize=serialize), fullgraph=True
        )
        x = torch.randn(10, requires_grad=True)

        _, codes = run_fw_bw_and_get_code(lambda: opt_fn(x))
        self.assertEqual(len(codes), 2)

    @parametrize("serialize", [False, True])
    def test_invoke_subgraph_inner(self, serialize):
        # Checks that the inductor regions are searched recursively.

        @torch.compiler.nested_compile_region
        def gn(x):
            with fx_traceback.annotate({"compile_with_inductor": 0}):
                return torch.sin(x)

        def fn(x):
            x = x + 1
            x = gn(x)
            x = x + 1
            x = gn(x)
            return torch.sigmoid(x)

        opt_fn = torch.compile(
            fn, backend=aot_eager_regional_inductor(serialize=serialize), fullgraph=True
        )
        x = torch.randn(10, requires_grad=True)

        _, codes = run_fw_bw_and_get_code(lambda: opt_fn(x))
        # the invoke_subgraph is called twice - but the inside code is compiled
        # once - so in total 2 (1 fwd + 1 bwd)
        self.assertEqual(len(codes), 2)

    @requires_gpu_and_triton
    @parametrize("serialize", [False, True])
    def test_flex_attention(self, serialize):
        def _squared(score, b, h, m, n):
            return score * score

        def mask_mod(b, h, q, k):
            return q >= 0

        a = 12
        b = 64
        block_mask = create_block_mask(mask_mod, None, None, a * b, a * b)

        def fn(x):
            x = torch.sin(x)
            with fx_traceback.annotate({"compile_with_inductor": 0}):
                x = flex_attention(x, x, x, block_mask=block_mask, score_mod=_squared)
            return torch.cos(x)

        x = torch.randn(
            1,
            1,
            a * b,
            b,
            dtype=torch.bfloat16,
            device=device_type,
            requires_grad=True,
        )

        opt_fn = torch.compile(
            fn,
            backend=aot_eager_regional_inductor(serialize),
            fullgraph=True,
        )

        _, codes = run_fw_bw_and_get_code(lambda: opt_fn(x))
        # flex in forward and flex_backward in backward
        self.assertEqual(len(codes), 2)

    @parametrize("serialize", [False, True])
    def test_max_autotune_no_cudagraphs(self, serialize):
        """Test that max-autotune-no-cudagraphs options are properly applied via annotations."""
        import torch._inductor.config as inductor_config

        def fn(x, y):
            sin = torch.sin(x)

            # Use annotation API to specify inductor configs
            with fx_traceback.annotate(
                {
                    "compile_with_inductor": {
                        "inductor_configs": {
                            "max_autotune": True,
                            "triton.cudagraphs": False,
                        }
                    }
                }
            ):
                mul = sin * y
                add = mul + 1

            return torch.sin(add)

        # Hook to verify options
        original_compile = torch._inductor.standalone_compile
        captured_options = []

        def verify_options(*args, **kwargs):
            options = kwargs.get("options", {})
            captured_options.append(options)

            if kwargs.get("donate_graph_module") is not True:
                raise AssertionError("regional_inductor should donate submodule GMs")
            # Verify config is set as expected from explicit options
            if not inductor_config.max_autotune:
                raise AssertionError("max_autotune should be True")
            if inductor_config.triton.cudagraphs:
                raise AssertionError("triton.cudagraphs should be False")

            return original_compile(*args, **kwargs)

        torch._inductor.standalone_compile = verify_options

        try:
            # Use backend without options - they come from annotations
            backend = aot_eager_regional_inductor(serialize=serialize)

            opt_fn = torch.compile(fn, backend=backend, fullgraph=True)
            x = torch.randn(10, requires_grad=True)
            y = torch.randn(10, requires_grad=True)

            # Run and check that options were passed
            _, codes = run_fw_bw_and_get_code(lambda: opt_fn(x, y))
            self.assertEqual(len(codes), 2)

            # Verify that compilation happened
            self.assertTrue(
                len(captured_options) > 0, "Compilation should have occurred"
            )

        finally:
            torch._inductor.standalone_compile = original_compile

    def test_annotation_inductor_configs(self):
        """Test that inductor_configs can be passed through annotation API."""
        import torch._inductor.config as inductor_config

        def fn_with_annotation_configs(x, y):
            # New annotation format with inductor_configs
            with fx_traceback.annotate(
                {
                    "compile_with_inductor": {
                        "inductor_configs": {
                            "max_autotune": True,
                            "triton.cudagraphs": False,
                        }
                    }
                }
            ):
                return torch.matmul(x, y) + 1

        # Capture config during compilation
        config_snapshots = []

        original_compile = torch._inductor.standalone_compile

        def capture_config(*args, **kwargs):
            config_snapshots.append(
                {
                    "max_autotune": inductor_config.max_autotune,
                    "triton.cudagraphs": inductor_config.triton.cudagraphs,
                }
            )
            return original_compile(*args, **kwargs)

        torch._inductor.standalone_compile = capture_config

        try:
            backend = aot_eager_regional_inductor()

            opt_fn = torch.compile(
                fn_with_annotation_configs, backend=backend, fullgraph=True
            )
            x = torch.randn(32, 32, requires_grad=True)
            y = torch.randn(32, 32, requires_grad=True)

            # Run forward and backward
            result = opt_fn(x, y)
            result.sum().backward()

            self.assertTrue(len(config_snapshots) > 0, "No compilation occurred")

            for snapshot in config_snapshots:
                self.assertEqual(snapshot["max_autotune"], True)
                self.assertEqual(snapshot["triton.cudagraphs"], False)

        finally:
            torch._inductor.standalone_compile = original_compile

    def test_invalid_inductor_config(self):
        """Test that invalid inductor config keys are caught with a clear error."""

        def fn(x, y):
            with fx_traceback.annotate(
                {
                    "compile_with_inductor": {
                        "inductor_configs": {
                            "invalid_config_key": True,
                        }
                    }
                }
            ):
                return x * y + 1

        backend = aot_eager_regional_inductor()
        opt_fn = torch.compile(fn, backend=backend, fullgraph=True)
        x = torch.randn(10, requires_grad=True)
        y = torch.randn(10, requires_grad=True)

        with self.assertRaisesRegex(
            torch._dynamo.exc.BackendCompilerFailed,
            "Invalid inductor config key 'invalid_config_key'",
        ):
            opt_fn(x, y)

    @requires_gpu_and_triton
    @parametrize("serialize", [False, True])
    def test_selective_ac_flex(self, serialize):
        class FlexAttentionModule(torch.nn.Module):
            def __init__(self, hidden_size, num_heads):
                super().__init__()
                self.hidden_size = hidden_size
                self.num_heads = num_heads
                self.head_dim = hidden_size // num_heads

                # In-projections (query, key, value)
                self.q_proj = torch.nn.Linear(hidden_size, hidden_size)
                self.k_proj = torch.nn.Linear(hidden_size, hidden_size)
                self.v_proj = torch.nn.Linear(hidden_size, hidden_size)

                # Out-projection
                self.out_proj = torch.nn.Linear(hidden_size, hidden_size)

            def forward(self, x):
                batch_size, seq_len, _ = x.size()

                # Project queries, keys, and values
                q = (
                    self.q_proj(x)
                    .view(batch_size, seq_len, self.num_heads, self.head_dim)
                    .transpose(1, 2)
                )
                k = (
                    self.k_proj(x)
                    .view(batch_size, seq_len, self.num_heads, self.head_dim)
                    .transpose(1, 2)
                )
                v = (
                    self.v_proj(x)
                    .view(batch_size, seq_len, self.num_heads, self.head_dim)
                    .transpose(1, 2)
                )

                # Apply flex attention
                with torch.fx.traceback.annotate({"compile_with_inductor": 0}):
                    attn_output = flex_attention(
                        q,
                        k,
                        v,
                    )

                # Reshape output
                attn_output = (
                    attn_output.transpose(1, 2)
                    .contiguous()
                    .view(batch_size, seq_len, self.hidden_size)
                )

                # Out projection
                output = self.out_proj(attn_output)

                return output

        from torch.utils.checkpoint import (
            checkpoint,
            create_selective_checkpoint_contexts,
        )

        ops_to_save = [
            torch.ops.aten.mm.default,
        ]
        context_fn = functools.partial(
            create_selective_checkpoint_contexts, ops_to_save
        )

        # Define a model that uses FlexAttention with selective activation checkpointing
        class SacModule(torch.nn.Module):
            def __init__(self, hidden_size, num_heads, context_fn):
                super().__init__()
                self.flex_attn = FlexAttentionModule(hidden_size, num_heads)
                self.context_fn = context_fn

            def forward(self, x):
                def flex_attn_fn(x):
                    return self.flex_attn(x)

                output = checkpoint(
                    flex_attn_fn,
                    x,
                    use_reentrant=False,
                    context_fn=self.context_fn,
                )

                return output

        flex_module = SacModule(hidden_size=512, num_heads=8, context_fn=context_fn).to(
            device_type, dtype=torch.bfloat16
        )
        x = torch.ones(8, 1024, 512, device=device_type, dtype=torch.bfloat16)
        compiled_module = torch.compile(
            flex_module, backend=aot_eager_regional_inductor(), fullgraph=True
        )

        _, codes = run_fw_bw_and_get_code(lambda: compiled_module(x))
        # flex in forward and flex_backward in backward; contiguous partitioning
        # may split non-contiguous annotated nodes into separate regions
        self.assertGreaterEqual(len(codes), 2)

    def test_refcounts(self):
        """Tests that activations can be cleared before the end of graph"""

        class RefcountCheckPassed(Exception):
            pass

        def regional_inductor_with_refcounting(gm, *example_args):
            fn = regional_inductor(gm, *example_args)
            if not fn._boxed_call:
                raise AssertionError("Expected fn._boxed_call to be True")

            def run(args: Any) -> Any:
                if type(args) is not list:
                    raise AssertionError(f"Expected args to be list, got {type(args)}")

                # NOTE: sys.getrefcount adds a temporary reference to the object
                # So sys.getrefcount(x) == 2 actually means we hold the single reference to x
                # There should be one activation for `fn`.
                self.assertTrue(
                    2 in [sys.getrefcount(args[i]) for i in range(len(args))]
                )
                return fn(args)

            run._boxed_call = True  # type: ignore[attr-defined]
            return run

        class MyAutogradFunction(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):  # tensor of 1s
                act = x + x  # tensor of 2s
                ctx.save_for_backward(act)
                return act

            @staticmethod
            def backward(ctx, grad_output):  # tensor of 1s
                saved_act = ctx.saved_tensors  # tensor of 2s
                return saved_act[0] + grad_output  # tensor of 3s

        @torch.compile(
            backend=aot_autograd(
                fw_compiler=regional_inductor,
                bw_compiler=regional_inductor_with_refcounting,
            ),
            fullgraph=True,
        )
        def fn(x):
            with fx_traceback.annotate({"compile_with_inductor": 0}):
                return MyAutogradFunction.apply(x)

        x = torch.ones(10, 10, requires_grad=True)

        fn(x).sum().backward()
        self.assertEqual(x.grad, x * 3)


@skipIfTorchDynamo("Not a suitable dynamo wrapped test")
@torch._dynamo.config.patch("enable_invoke_subgraph_regional_compile", True)
@instantiate_parametrized_tests
class RegionalInductorInvokeSubgraphTests(torch._inductor.test_case.TestCase):
    def test_custom_decomposition(self):
        # Test that custom decompositions are applied to the subgraph.

        def my_add_decomp(a, b):
            return a.sin()

        nested_config = get_invoke_subgraph_compile_options(
            decompositions={
                torch.ops.aten.add.Tensor: my_add_decomp,
                torch.ops.aten.add.default: my_add_decomp,
            }
        )

        @torch.compiler.nested_compile_region(options=nested_config)
        def g(y):
            return y + 1

        def fn(x, y):
            y = x + 1  # this should still be add
            add = g(y)  # this should be decomposed to y.sin()
            return add * 2

        opt_mod = torch.compile(
            fn,
            backend=aot_eager_regional_inductor(
                serialize=False, on_invoke_subgraph=True
            ),
            fullgraph=True,
        )
        x = torch.randn(10, requires_grad=True)
        y = torch.randn(10, requires_grad=True)

        with _testing_capture_invoke_subgraph_inductor_compile_gms() as captured_gms:
            # Check that inductor compilation is called 2 times only
            # So there's not double-compilation like when we using fx.annotate.
            result, codes = run_fw_bw_and_get_code(lambda: opt_mod(x, y))
            self.assertEqual(len(codes), 2)
            self.assertEqual(
                result, 2 * torch.sin(x + 1)
            )  # note that the g() should be decomposed to sin()

            self.assertEqual(len(captured_gms), 2)
            # dynamo captured forward graph
            self.assertExpectedInline(
                captured_gms[0].code.strip(),
                """\
def forward(self, primals_0):
    sin = torch.ops.aten.sin.default(primals_0);  primals_0 = None
    return (sin,)""",
                ignore_comments=True,
                ignore_empty_lines=True,
            )
            # dynamo captured backward graph
            self.assertExpectedInline(
                captured_gms[1].code.strip(),
                """\
def forward(self, tangents_0):
    clone = torch.ops.aten.clone.default(tangents_0);  tangents_0 = None
    return (clone,)""",
                ignore_comments=True,
                ignore_empty_lines=True,
            )

    @parametrize("serialize", [False])  # , True
    def test_simple(self, serialize):
        nested_config = get_invoke_subgraph_compile_options()

        @torch.compiler.nested_compile_region(options=nested_config)
        def g(sin, y):
            mul = sin * y
            add = mul + 1
            return add

        def fn(x, y):
            sin = torch.sin(x)
            add = g(sin, y)
            return torch.sin(add)

        opt_fn = torch.compile(
            fn,
            backend=aot_eager_regional_inductor(
                serialize=serialize, on_invoke_subgraph=True
            ),
            fullgraph=True,
        )
        x = torch.randn(10, requires_grad=True)
        y = torch.randn(10, requires_grad=True)

        # Check that inductor compilation is called twice
        result, codes = run_fw_bw_and_get_code(lambda: opt_fn(x, y))
        self.assertEqual(len(codes), 2)
        self.assertEqual(result, fn(x, y))

    @parametrize("serialize", [False])  # , True
    def test_two_graphs(self, serialize):
        nested_config = get_invoke_subgraph_compile_options()

        @torch.compiler.nested_compile_region(options=nested_config)
        def g1(sin, y):
            mul = sin * y
            add = mul + 1
            return add

        @torch.compiler.nested_compile_region(options=nested_config)
        def g2(x):
            return x / 3

        def fn(x, y):
            sin = torch.sin(x)
            add = g1(sin, y)
            div = g2(add)
            return div

        opt_fn = torch.compile(
            fn,
            backend=aot_eager_regional_inductor(
                serialize=serialize, on_invoke_subgraph=True
            ),
            fullgraph=True,
        )
        x = torch.randn(10, requires_grad=True)
        y = torch.randn(10, requires_grad=True)

        # Check that inductor compilation is called 4 times, twice for each nested region
        result, codes = run_fw_bw_and_get_code(lambda: opt_fn(x, y))
        self.assertEqual(len(codes), 4)
        self.assertEqual(result, fn(x, y))

    @parametrize("serialize", [False])  # , True
    def test_unbacked_expr_input(self, serialize):
        # https://github.com/pytorch/pytorch/issues/167012

        nested_config = get_invoke_subgraph_compile_options()

        @torch.compiler.nested_compile_region(options=nested_config)
        def gn(x):
            return x + 1

        def fn(c):
            d = torch.concat([c, c], dim=0)
            d = gn(d)
            return d

        c = torch.randn((64, 32), requires_grad=True)
        torch._dynamo.decorators.mark_unbacked(c, 0)

        opt_fn = torch.compile(
            fn,
            backend=aot_eager_regional_inductor(
                serialize=serialize,
                on_invoke_subgraph=True,
            ),
            fullgraph=True,
        )

        result, codes = run_fw_bw_and_get_code(lambda: opt_fn(c))
        # self.assertEqual(len(codes), 2)
        self.assertEqual(result, fn(c))

    @requires_gpu_and_triton
    def test_unbacked_expr_size_input(self):
        def fn(c):
            d = torch.concat([c, c], dim=0)
            with fx_traceback.annotate({"compile_with_inductor": 0}):
                d = d + 1
            return d

        c = torch.randn((64, 32), device=device_type, requires_grad=True)
        torch._dynamo.decorators.mark_unbacked(c, 0)

        opt_fn = torch.compile(
            fn,
            backend=aot_eager_regional_inductor(serialize=False),
            fullgraph=True,
        )

        result, codes = run_fw_bw_and_get_code(lambda: opt_fn(c))
        self.assertEqual(len(codes), 1)
        self.assertEqual(result, fn(c))

    @parametrize("serialize", [False])
    def test_repeated_blocks(self, serialize):
        nested_config = get_invoke_subgraph_compile_options()

        @torch.compiler.nested_compile_region(options=nested_config)
        def g(sin, y):
            mul = sin * y
            add = mul + 1
            return add

        def fn(x, y):
            sin = torch.sin(x)
            add = g(sin, y)
            return torch.sin(add)

        class Mod(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x, y):
                a = fn(x, y)
                return fn(a, y)

        mod = Mod()

        captured_gms = []
        opt_mod = torch.compile(
            mod,
            backend=aot_eager_regional_inductor(
                serialize=serialize, on_invoke_subgraph=True, captured_gms=captured_gms
            ),
            fullgraph=True,
        )
        x = torch.randn(10, requires_grad=True)
        y = torch.randn(10, requires_grad=True)

        with (
            _testing_capture_invoke_subgraph_inductor_compile_gms() as inner_captured_gms
        ):
            # Check that inductor compilation is called 2 times only
            # So there's not double-compilation like when we using fx.annotate.
            result, codes = run_fw_bw_and_get_code(lambda: opt_mod(x, y))
            self.assertEqual(len(codes), 2)
            self.assertEqual(result, mod(x, y))

            self.assertEqual(len(captured_gms), 2)
            # inductor compiled forward graph
            self.assertExpectedInline(
                inner_captured_gms[0].code.strip(),
                """\
def forward(self, primals_0, primals_1):
    mul = torch.ops.aten.mul.Tensor(primals_0, primals_1)
    add = torch.ops.aten.add.Tensor(mul, 1);  mul = None
    return (add, primals_0, primals_1)""",
                ignore_comments=True,
                ignore_empty_lines=True,
            )
            # inductor compiled backward graph
            self.assertExpectedInline(
                inner_captured_gms[1].code.strip(),
                """\
def forward(self, primals_0, primals_1, tangents_0):
    mul_1 = torch.ops.aten.mul.Tensor(tangents_0, primals_0);  primals_0 = None
    mul_2 = torch.ops.aten.mul.Tensor(tangents_0, primals_1);  tangents_0 = primals_1 = None
    return (mul_2, mul_1)""",
                ignore_comments=True,
                ignore_empty_lines=True,
            )

        # Graph modules compiled by aot_eager_regional_inductor backend
        self.assertExpectedInline(
            captured_gms[0].code.strip(),
            """\
def forward(self, primals_1, primals_2):
    sin = torch.ops.aten.sin.default(primals_1)
    partitioned_fw_subgraph_0_0 = self.partitioned_fw_subgraph_0_0
    invoke_subgraph_4 = torch.ops.higher_order.invoke_subgraph(partitioned_fw_subgraph_0_0, 'partitioned_fw_subgraph_0_0', sin, primals_2);  partitioned_fw_subgraph_0_0 = sin = None
    getitem_9 = invoke_subgraph_4[2]
    getitem_8 = invoke_subgraph_4[1]
    getitem = invoke_subgraph_4[0];  invoke_subgraph_4 = None
    sin_1 = torch.ops.aten.sin.default(getitem)
    sin_2 = torch.ops.aten.sin.default(sin_1)
    partitioned_fw_subgraph_0_1 = self.partitioned_fw_subgraph_0_0
    invoke_subgraph_6 = torch.ops.higher_order.invoke_subgraph(partitioned_fw_subgraph_0_1, 'partitioned_fw_subgraph_0_0', sin_2, primals_2);  partitioned_fw_subgraph_0_1 = sin_2 = primals_2 = None
    getitem_11 = invoke_subgraph_6[2]
    getitem_10 = invoke_subgraph_6[1]
    getitem_1 = invoke_subgraph_6[0];  invoke_subgraph_6 = None
    sin_3 = torch.ops.aten.sin.default(getitem_1)
    return (sin_3, primals_1, getitem_9, getitem_8, getitem, sin_1, getitem_11, getitem_10, getitem_1)""",
            ignore_comments=True,
            ignore_empty_lines=True,
        )
        self.assertExpectedInline(
            captured_gms[1].code.strip(),
            """\
def forward(self, primals_1, getitem_9, getitem_8, getitem, sin_1, getitem_11, getitem_10, getitem_1, tangents_1):
    cos = torch.ops.aten.cos.default(getitem_1);  getitem_1 = None
    mul = torch.ops.aten.mul.Tensor(tangents_1, cos);  tangents_1 = cos = None
    partitioned_bw_subgraph_0_1 = self.partitioned_bw_subgraph_0_0
    invoke_subgraph_7 = torch.ops.higher_order.invoke_subgraph(partitioned_bw_subgraph_0_1, 'partitioned_bw_subgraph_0_0', getitem_10, getitem_11, mul);  partitioned_bw_subgraph_0_1 = getitem_10 = getitem_11 = mul = None
    getitem_2 = invoke_subgraph_7[0]
    getitem_3 = invoke_subgraph_7[1];  invoke_subgraph_7 = None
    cos_1 = torch.ops.aten.cos.default(sin_1);  sin_1 = None
    mul_1 = torch.ops.aten.mul.Tensor(getitem_2, cos_1);  getitem_2 = cos_1 = None
    cos_2 = torch.ops.aten.cos.default(getitem);  getitem = None
    mul_2 = torch.ops.aten.mul.Tensor(mul_1, cos_2);  mul_1 = cos_2 = None
    partitioned_bw_subgraph_0_0 = self.partitioned_bw_subgraph_0_0
    invoke_subgraph_5 = torch.ops.higher_order.invoke_subgraph(partitioned_bw_subgraph_0_0, 'partitioned_bw_subgraph_0_0', getitem_8, getitem_9, mul_2);  partitioned_bw_subgraph_0_0 = getitem_8 = getitem_9 = mul_2 = None
    getitem_5 = invoke_subgraph_5[0]
    getitem_6 = invoke_subgraph_5[1];  invoke_subgraph_5 = None
    add = torch.ops.aten.add.Tensor(getitem_3, getitem_6);  getitem_3 = getitem_6 = None
    cos_3 = torch.ops.aten.cos.default(primals_1);  primals_1 = None
    mul_3 = torch.ops.aten.mul.Tensor(getitem_5, cos_3);  getitem_5 = cos_3 = None
    return (mul_3, add)""",
            ignore_comments=True,
            ignore_empty_lines=True,
        )

    @parametrize("serialize", [False])  # , True
    def test_invoke_subgraph_inner(self, serialize):
        # Checks that the inductor regions are searched recursively.

        nested_config = get_invoke_subgraph_compile_options()

        @torch.compiler.nested_compile_region(options=nested_config)
        def g(y):
            return y * 2

        @torch.compiler.nested_compile_region
        def gn(x):
            x = g(x)
            return torch.sin(x)

        def fn(x):
            x = x + 1
            x = gn(x)
            x = x + 1
            x = gn(x)
            return torch.sigmoid(x)

        opt_fn = torch.compile(
            fn,
            backend=aot_eager_regional_inductor(
                serialize=serialize, on_invoke_subgraph=True
            ),
            fullgraph=True,
        )
        x = torch.randn(10, requires_grad=True)

        with _testing_capture_invoke_subgraph_inductor_compile_gms() as captured_gms:
            _, codes = run_fw_bw_and_get_code(lambda: opt_fn(x))
            # the invoke_subgraph is called twice - but the inside code is compiled
            # once - so in total 2 (1 fwd + 1 bwd)
            self.assertEqual(len(codes), 2)

            self.assertEqual(len(captured_gms), 2)
            # inductor compiled forward graph
            self.assertExpectedInline(
                captured_gms[0].code.strip(),
                """\
def forward(self, arg0_1):
    mul = torch.ops.aten.mul.Tensor(arg0_1, 2);  arg0_1 = None
    return (mul,)""",
                ignore_comments=True,
                ignore_empty_lines=True,
            )
            # inductor compiled backward graph
            self.assertExpectedInline(
                captured_gms[1].code.strip(),
                """\
def forward(self, arg0_1, arg1_1):
    mul = torch.ops.aten.mul.Tensor(arg0_1, 2);  arg0_1 = None
    mul_1 = torch.ops.aten.mul.Tensor(arg1_1, 2);  arg1_1 = None
    return (mul_1, mul)""",
                ignore_comments=True,
                ignore_empty_lines=True,
            )

    @requires_gpu_and_triton
    @parametrize("serialize", [False])  # , True
    def test_flex_attention(self, serialize):
        def _squared(score, b, h, m, n):
            return score * score

        def mask_mod(b, h, q, k):
            return q >= 0

        a = 12
        b = 64
        block_mask = create_block_mask(mask_mod, None, None, a * b, a * b)

        # must decompose aten.zeros.default, otherwise inductor complain
        nested_config = get_invoke_subgraph_compile_options(
            decompositions=torch._decomp.core_aten_decompositions()
        )

        @torch.compiler.nested_compile_region(options=nested_config)
        def f_flex_attention(x, y, z, block_mask, score_mod):
            x = flex_attention(x, y, z, block_mask=block_mask, score_mod=score_mod)
            return x

        def fn(x):
            x = torch.sin(x)
            x = f_flex_attention(x, x, x, block_mask=block_mask, score_mod=_squared)
            return torch.cos(x)

        x = torch.randn(
            1,
            1,
            a * b,
            b,
            dtype=torch.bfloat16,
            device=device_type,
            requires_grad=True,
        )

        opt_fn = torch.compile(
            fn,
            backend=aot_eager_regional_inductor(serialize, on_invoke_subgraph=True),
            fullgraph=True,
        )

        with _testing_capture_invoke_subgraph_inductor_compile_gms() as captured_gms:
            res, codes = run_fw_bw_and_get_code(lambda: opt_fn(x))
            # flex in forward and flex_backward in backward
            self.assertEqual(len(codes), 2)
            true_res = fn(x)
            self.assertEqual(res, true_res)

            self.assertEqual(len(captured_gms), 2)
            # inductor compiled forward graph
            self.assertExpectedInline(
                captured_gms[0].code.strip(),
                """\
def forward(self, primals_0, primals_1, primals_2, primals_3, primals_4, primals_5, primals_6, primals_7, primals_8):
    sdpa_score0 = self.sdpa_score0
    sdpa_mask0 = self.sdpa_mask0
    flex_attention = torch.ops.higher_order.flex_attention(primals_0, primals_0, primals_0, sdpa_score0, (768, 768, primals_1, primals_2, primals_3, primals_4, primals_5, primals_6, primals_7, primals_8, None, None, None, None, 128, 128, sdpa_mask0), 0.125, {'BACKEND': 'AUTO', 'PRESCALE_QK': False, 'ROWS_GUARANTEED_SAFE': False, 'BLOCKS_ARE_CONTIGUOUS': False, 'WRITE_DQ': True, 'OUTPUT_LOGSUMEXP': True, 'OUTPUT_MAX': False}, (), (), out_dtype = None);  sdpa_score0 = sdpa_mask0 = None
    getitem = flex_attention[0]
    getitem_1 = flex_attention[1];  flex_attention = None
    return (getitem, primals_0, primals_1, primals_2, primals_3, primals_4, primals_5, primals_6, primals_7, primals_8, getitem, getitem_1)""",
                ignore_comments=True,
                ignore_empty_lines=True,
            )
            # inductor compiled backward graph
            self.assertExpectedInline(
                captured_gms[1].code.strip(),
                """\
def forward(self, primals_0, primals_1, primals_2, primals_3, primals_4, primals_5, primals_6, primals_7, primals_8, getitem, getitem_1, tangents_0):
    fw_graph0 = self.fw_graph0
    joint_graph0 = self.joint_graph0
    mask_graph0 = self.mask_graph0
    flex_attention_backward = torch.ops.higher_order.flex_attention_backward(primals_0, primals_0, primals_0, getitem, getitem_1, tangents_0, None, fw_graph0, joint_graph0, (768, 768, primals_1, primals_2, primals_3, primals_4, primals_5, primals_6, primals_7, primals_8, None, None, None, None, 128, 128, mask_graph0), 0.125, {'BACKEND': 'AUTO', 'PRESCALE_QK': False, 'ROWS_GUARANTEED_SAFE': False, 'BLOCKS_ARE_CONTIGUOUS': False, 'WRITE_DQ': True, 'OUTPUT_LOGSUMEXP': True, 'OUTPUT_MAX': False}, (), (), grad_dtype = None);  primals_0 = getitem = getitem_1 = tangents_0 = fw_graph0 = joint_graph0 = primals_1 = primals_2 = primals_3 = primals_4 = primals_5 = primals_6 = primals_7 = primals_8 = mask_graph0 = None
    getitem_3 = flex_attention_backward[0]
    getitem_4 = flex_attention_backward[1]
    getitem_5 = flex_attention_backward[2];  flex_attention_backward = None
    add = torch.ops.aten.add.Tensor(getitem_3, getitem_4);  getitem_3 = getitem_4 = None
    add_1 = torch.ops.aten.add.Tensor(add, getitem_5);  add = getitem_5 = None
    return (add_1, None, None, None, None, None, None, None, None)""",
                ignore_comments=True,
                ignore_empty_lines=True,
            )

    @requires_gpu_and_triton
    @parametrize("serialize", [False])  # , True
    def test_selective_ac_flex(self, serialize):
        # must decompose the following fallback ops in inductor
        # e.g. AssertionError: both a fallback and a decomp for same op: aten.zeros.default
        decomp_table = torch._decomp.core_aten_decompositions()
        decomp_table.update(
            torch._decomp.get_decompositions(
                {
                    torch.ops.aten.arange.start_step,
                    torch.ops.aten._to_copy.default,
                }
            )
        )
        nested_config = get_invoke_subgraph_compile_options(decompositions=decomp_table)

        @torch.compiler.nested_compile_region(options=nested_config)
        def f_flex_attention(x, y, z):
            x = flex_attention(x, y, z)
            return x

        class FlexAttentionModule(torch.nn.Module):
            def __init__(self, hidden_size, num_heads):
                super().__init__()
                self.hidden_size = hidden_size
                self.num_heads = num_heads
                self.head_dim = hidden_size // num_heads

                # In-projections (query, key, value)
                self.q_proj = torch.nn.Linear(hidden_size, hidden_size)
                self.k_proj = torch.nn.Linear(hidden_size, hidden_size)
                self.v_proj = torch.nn.Linear(hidden_size, hidden_size)

                # Out-projection
                self.out_proj = torch.nn.Linear(hidden_size, hidden_size)

            def forward(self, x):
                batch_size, seq_len, _ = x.size()

                # Project queries, keys, and values
                q = (
                    self.q_proj(x)
                    .view(batch_size, seq_len, self.num_heads, self.head_dim)
                    .transpose(1, 2)
                )
                k = (
                    self.k_proj(x)
                    .view(batch_size, seq_len, self.num_heads, self.head_dim)
                    .transpose(1, 2)
                )
                v = (
                    self.v_proj(x)
                    .view(batch_size, seq_len, self.num_heads, self.head_dim)
                    .transpose(1, 2)
                )

                # Apply flex attention
                attn_output = f_flex_attention(
                    q,
                    k,
                    v,
                )

                # Reshape output
                attn_output = (
                    attn_output.transpose(1, 2)
                    .contiguous()
                    .view(batch_size, seq_len, self.hidden_size)
                )

                # Out projection
                output = self.out_proj(attn_output)

                return output

        from torch.utils.checkpoint import (
            checkpoint,
            create_selective_checkpoint_contexts,
        )

        ops_to_save = [
            torch.ops.aten.mm.default,
        ]
        context_fn = functools.partial(
            create_selective_checkpoint_contexts, ops_to_save
        )

        # Define a model that uses FlexAttention with selective activation checkpointing
        class SacModule(torch.nn.Module):
            def __init__(self, hidden_size, num_heads, context_fn):
                super().__init__()
                self.flex_attn = FlexAttentionModule(hidden_size, num_heads)
                self.context_fn = context_fn

            def forward(self, x):
                def flex_attn_fn(x):
                    return self.flex_attn(x)

                output = checkpoint(
                    flex_attn_fn,
                    x,
                    use_reentrant=False,
                    context_fn=self.context_fn,
                )

                return output

        flex_module = SacModule(hidden_size=512, num_heads=8, context_fn=context_fn).to(
            device_type, dtype=torch.bfloat16
        )
        x = torch.ones(8, 1024, 512, device=device_type, dtype=torch.bfloat16)
        compiled_module = torch.compile(
            flex_module,
            backend=aot_eager_regional_inductor(serialize, on_invoke_subgraph=True),
            fullgraph=True,
        )

        res, codes = run_fw_bw_and_get_code(lambda: compiled_module(x))
        # flex in forward and flex_backward in backward
        self.assertEqual(len(codes), 2)
        true_res = flex_module(x)
        self.assertEqual(res, true_res)

    @parametrize("serialize", [False])  # True,
    def test_invoke_subgraph_regional_compile_decomposition(self, serialize):
        def my_sin_decomp(x):
            return torch.cos(x)

        decompositions = {torch.ops.aten.sin.default: my_sin_decomp}
        nested_config = get_invoke_subgraph_compile_options(
            decompositions=decompositions
        )

        @torch.compiler.nested_compile_region(options=nested_config)
        def gn_with_backend(x):
            return torch.sin(x)

        @torch.compiler.nested_compile_region
        def gn_without_backend(x):
            return torch.sin(x)

        def fn(x):
            return gn_with_backend(x) + gn_without_backend(x)

        backend = aot_eager_regional_inductor(
            serialize=serialize, on_invoke_subgraph=True
        )

        opt_fn = torch.compile(fn, backend=backend, fullgraph=True)

        x = torch.randn(8, 8, requires_grad=True)
        res, codes = run_fw_bw_and_get_code(lambda: opt_fn(x))
        self.assertEqual(len(codes), 2)
        true_res = torch.sin(x) + torch.cos(x)
        self.assertEqual(res, true_res)

    @torch._dynamo.config.patch("enable_invoke_subgraph_regional_compile", True)
    @parametrize("serialize", [False])  # True,
    def test_invoke_subgraph_regional_compile(self, serialize):
        call_test_partitioner_ct = 0
        original_mincut_partitioner = (
            torch._functorch.partitioners.min_cut_rematerialization_partition
        )

        def test_partitioner(
            *args, **kwargs
        ) -> tuple[torch.fx.GraphModule, torch.fx.GraphModule]:
            nonlocal call_test_partitioner_ct
            call_test_partitioner_ct += 1
            return original_mincut_partitioner(*args, **kwargs)

        # pyrefly: ignore [not-iterable]
        if serialize:
            # Callable cannot be serialized
            torch._functorch.partitioners.default_partition = test_partitioner
            partitioner = "default_partition"
        else:
            partitioner = test_partitioner

        config_patches = {}
        decompositions = {}
        nested_config = get_invoke_subgraph_compile_options(
            config_patches, decompositions, partitioner
        )

        @torch.compiler.nested_compile_region(options=nested_config)
        def gn_with_backend(x):
            return torch.sin(x)

        @torch.compiler.nested_compile_region
        def gn_without_backend(x):
            return torch.cos(x)

        def fn(x):
            return gn_with_backend(x) + gn_without_backend(x)

        backend = aot_eager_regional_inductor(
            serialize=serialize, on_invoke_subgraph=True
        )
        opt_fn = torch.compile(fn, backend=backend, fullgraph=True)

        try:
            x = torch.randn(8, 8, requires_grad=True)
            # opt_fn(x)
            res, codes = run_fw_bw_and_get_code(lambda: opt_fn(x))
            self.assertEqual(len(codes), 2)
            self.assertEqual(call_test_partitioner_ct, 1)
            true_res = fn(x)
            self.assertEqual(res, true_res)
        finally:
            torch._functorch.partitioners.min_cut_rematerialization_partition = (
                original_mincut_partitioner
            )

    @parametrize("serialize", [False])
    @torch._dynamo.config.patch("trace_autograd_ops", True)
    def test_multi_invocation_chunked_loss_with_backward(self, serialize):
        # Single nested_compile_region invoked many times in a for-loop, summed,
        # then a single outer .backward(). Exercises pairing fw/bw HOPs by
        # call_id when there are multiple fw calls per region.
        nested_config = get_invoke_subgraph_compile_options()

        @torch.compiler.nested_compile_region(options=nested_config)
        def chunk_loss(logits, targets):
            return (logits - targets).pow(2).mean()

        def fn(x, targets_chunks):
            x_d = x.detach().requires_grad_()
            total = sum(chunk_loss(x_d, t) for t in targets_chunks)
            total.backward()
            return total.detach(), x_d.grad.detach()

        x = torch.randn(8, 4, requires_grad=True)
        targets_chunks = [torch.randn(8, 4) for _ in range(4)]

        opt_fn = torch.compile(
            fn,
            backend=aot_eager_regional_inductor(
                serialize=serialize, on_invoke_subgraph=True
            ),
            fullgraph=True,
        )

        ref_loss, ref_grad = fn(x.detach().clone(), targets_chunks)
        out_loss, out_grad = opt_fn(x, targets_chunks)
        self.assertEqual(out_loss, ref_loss)
        self.assertEqual(out_grad, ref_grad)

    @parametrize("serialize", [False])
    @torch._dynamo.config.patch("trace_autograd_ops", True)
    def test_two_regions_chunked_loss(self, serialize):
        # Two nested_compile_regions composed in one fwd+bwd: `attn` called per
        # layer, `chunk_loss` called per chunk. The fw and bw HOP counts per
        # region differ, so positional zip-pairing fails; call_id pairing works.
        nested_config = get_invoke_subgraph_compile_options()

        @torch.compiler.nested_compile_region(options=nested_config)
        def attn(q, k):
            return (q * k).sum(dim=-1, keepdim=True) + q

        @torch.compiler.nested_compile_region(options=nested_config)
        def chunk_loss(logits, targets):
            return (logits - targets).pow(2).mean()

        def fn(x, y, targets_chunks):
            for _ in range(3):
                x = attn(x, y)
            x_d = x.detach().requires_grad_()
            total = sum(chunk_loss(x_d, t) for t in targets_chunks)
            total.backward()
            return total.detach(), x_d.grad.detach()

        x = torch.randn(8, 4, requires_grad=True)
        y = torch.randn(8, 4, requires_grad=True)
        targets_chunks = [torch.randn(8, 4) for _ in range(4)]

        opt_fn = torch.compile(
            fn,
            backend=aot_eager_regional_inductor(
                serialize=serialize, on_invoke_subgraph=True
            ),
            fullgraph=True,
        )

        ref_loss, ref_grad = fn(x.detach().clone(), y.detach().clone(), targets_chunks)
        out_loss, out_grad = opt_fn(x, y, targets_chunks)
        self.assertEqual(out_loss, ref_loss)
        self.assertEqual(out_grad, ref_grad)

    @parametrize("serialize", [False])
    def test_one_fw_subgraph_multiple_bw_subgraphs(self, serialize):
        # Same fw region called 5 times under dynamic batch dim. The tangents
        # flowing into each call have different strides depending on their
        # position in the fw graph, so AOTAutograd's lazy-bw cache produces
        # multiple bw subgraphs for the same fw — bw HOPs end up with args[1]
        # like `bw_subgraph_0_0`, `bw_subgraph_0_1`, etc., even though all fws
        # share `fw_subgraph_0`. Each bw has its own joint partitioning, and
        # call_id pairing routes each bw to the fw call with the matching
        # primals — gradients must match eager.
        @torch.compiler.nested_compile_region
        def gn(x):
            return torch.cos(x)

        def fn(x):
            a = gn(x)
            a2 = gn(a)
            b = torch.sin(a2)
            c = gn(b)
            c2 = gn(c)
            return c.sum() + c2.sum() + gn(x).sum()

        x = torch.randn(8, 16, requires_grad=True)
        torch._dynamo.mark_dynamic(x, 0)
        x_ref = x.detach().clone().requires_grad_(True)
        torch._dynamo.mark_dynamic(x_ref, 0)

        opt_fn = torch.compile(
            fn,
            backend=aot_eager_regional_inductor(
                serialize=serialize, on_invoke_subgraph=True
            ),
            fullgraph=True,
        )

        ref = fn(x_ref)
        ref.backward()
        out = opt_fn(x)
        out.backward()

        self.assertEqual(out, ref)
        self.assertEqual(x.grad, x_ref.grad)

    @parametrize("serialize", [False])
    def test_nested_compile_region_basic_nesting(self, serialize):
        # Outer nested_compile_region calls inner nested_compile_region once.
        # `run_joint_graph_passes_on_hops` only sees the outer HOP at the joint
        # graph level; inner is inside outer's subgraph and is handled by
        # recursive regional inductor compilation, not by the joint partitioner.
        # call_id pairing for the visible (outer) HOP must still hold.
        @torch.compiler.nested_compile_region
        def inner(x):
            return x * 2

        @torch.compiler.nested_compile_region
        def outer(x):
            return inner(x) + 1

        def fn(x):
            return outer(x).sum()

        x = torch.randn(8, 4, requires_grad=True)
        opt_fn = torch.compile(
            fn,
            backend=aot_eager_regional_inductor(
                serialize=serialize, on_invoke_subgraph=True
            ),
            fullgraph=True,
        )

        x_ref = x.detach().clone().requires_grad_()
        ref = fn(x_ref)
        ref.backward()
        out = opt_fn(x)
        out.backward()
        self.assertEqual(out, ref)
        self.assertEqual(x.grad, x_ref.grad)

    @parametrize("serialize", [False])
    @torch._dynamo.config.patch("trace_autograd_ops", True)
    def test_nested_compile_region_multi_invocation(self, serialize):
        # Outer is called multiple times in a Python for-loop; each outer call
        # also invokes inner. Joint pass sees N outer fws and N outer bws (one
        # per call); call_id pairs them correctly. Inner HOPs are nested inside
        # each outer subgraph and not visible to the joint pass.
        @torch.compiler.nested_compile_region
        def inner(x, t):
            return (x - t).pow(2)

        @torch.compiler.nested_compile_region
        def outer(x, t):
            return inner(x, t).mean()

        def fn(x, ts):
            x_d = x.detach().requires_grad_()
            total = sum(outer(x_d, t) for t in ts)
            total.backward()
            return total.detach(), x_d.grad.detach()

        x = torch.randn(8, 4, requires_grad=True)
        ts = [torch.randn(8, 4) for _ in range(3)]

        opt_fn = torch.compile(
            fn,
            backend=aot_eager_regional_inductor(
                serialize=serialize, on_invoke_subgraph=True
            ),
            fullgraph=True,
        )

        ref_loss, ref_grad = fn(x.detach().clone(), ts)
        out_loss, out_grad = opt_fn(x, ts)
        self.assertEqual(out_loss, ref_loss)
        self.assertEqual(out_grad, ref_grad)

    def test_invoke_subgraph_functionalize_schema_cache(self):
        from torch._guards import InvokeSubgraphCache
        from torch._higher_order_ops.invoke_subgraph import InvokeSubgraphHOP

        orig_gen_schema = InvokeSubgraphHOP.gen_schema
        orig_get_schema = InvokeSubgraphCache.get_functionalize_schema_entry
        orig_add_schema = InvokeSubgraphCache.add_functionalize_schema_entry

        def run(disable_cache):
            gen_schema_calls = 0

            def counted_gen_schema(self, *args, **kwargs):
                nonlocal gen_schema_calls
                gen_schema_calls += 1
                return orig_gen_schema(self, *args, **kwargs)

            @torch.compiler.nested_compile_region
            def gn(x):
                return torch.sin(x) + 1

            def fn(x):
                out = x
                for _ in range(4):
                    out = gn(out)
                return out.sum()

            try:
                torch._dynamo.reset()
                InvokeSubgraphHOP.gen_schema = counted_gen_schema
                if disable_cache:
                    InvokeSubgraphCache.get_functionalize_schema_entry = (
                        lambda self, key: None
                    )
                    InvokeSubgraphCache.add_functionalize_schema_entry = (
                        lambda self, key, schema: None
                    )
                x = torch.randn(8, requires_grad=True)
                opt_fn = torch.compile(fn, backend="aot_eager", fullgraph=True)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    opt_fn(x).backward()
                return gen_schema_calls
            finally:
                torch._dynamo.reset()
                InvokeSubgraphHOP.gen_schema = orig_gen_schema
                InvokeSubgraphCache.get_functionalize_schema_entry = orig_get_schema
                InvokeSubgraphCache.add_functionalize_schema_entry = orig_add_schema

        cached_calls = run(disable_cache=False)
        uncached_calls = run(disable_cache=True)
        self.assertLess(cached_calls, uncached_calls)

    def test_refcounts(self):
        """Tests that activations can be cleared before the end of graph"""

        class RefcountCheckPassed(Exception):
            pass

        def regional_inductor_with_refcounting(gm, *example_args):
            fn = regional_inductor_invoke_subgraph(gm, *example_args)
            if not fn._boxed_call:
                raise AssertionError("Expected fn._boxed_call to be True")

            def run(args: Any) -> Any:
                if type(args) is not list:
                    raise AssertionError(f"Expected args to be list, got {type(args)}")

                # NOTE: sys.getrefcount adds a temporary reference to the object
                # So sys.getrefcount(x) == 2 actually means we hold the single reference to x
                # There should be one activation for `fn`.
                self.assertTrue(
                    2 in [sys.getrefcount(args[i]) for i in range(len(args))]
                )
                return fn(args)

            run._boxed_call = True  # type: ignore[attr-defined]
            return run

        class MyAutogradFunction(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):  # tensor of 1s
                act = x + x  # tensor of 2s
                ctx.save_for_backward(act)
                return act

            @staticmethod
            def backward(ctx, grad_output):  # tensor of 1s
                saved_act = ctx.saved_tensors  # tensor of 2s
                return saved_act[0] + grad_output  # tensor of 3s

        nested_config = get_invoke_subgraph_compile_options()

        @torch.compiler.nested_compile_region(options=nested_config)
        def autograd_apply(x):
            return MyAutogradFunction.apply(x)

        @torch.compile(
            backend=aot_autograd(
                fw_compiler=regional_inductor_invoke_subgraph,
                bw_compiler=regional_inductor_with_refcounting,
            ),
            fullgraph=True,
        )
        def fn(x):
            return autograd_apply(x)

        x = torch.ones(10, 10, requires_grad=True)

        fn(x).sum().backward()
        self.assertEqual(x.grad, x * 3)

    @requires_gpu_and_triton
    @parametrize("serialize", [False])
    def test_comprehensive_padding_saved_tensor_stride(self, serialize):
        # When an op inside a nested_compile_region produces a tensor whose
        # natural stride exceeds padding_stride_threshold and is not
        # 128-byte aligned, Inductor's comprehensive_padding pads its runtime
        # stride. If that tensor is saved for backward, the bw subgraph
        # (separately compiled, IR traced with natural strides) asserts the
        # natural stride and crashes with assert_size_stride. The fix is to
        # mark all subgraph outputs as user-visible inside
        # invoke_subgraph_inductor_compile so Inductor preserves their strides.
        from torch._inductor.decomposition import select_decomp_table

        nested_config = get_invoke_subgraph_compile_options(
            decompositions=dict(select_decomp_table()),
        )
        # 2056 is divisible by 8 but not by 64, exceeds padding_stride_threshold (1024),
        # so bf16 rows pad 2056 -> 2112 elements without the fix.
        out_features = 2056

        @torch.compiler.nested_compile_region(options=nested_config)
        def loss_region(x, w):
            logits = torch.nn.functional.linear(x, w)
            return (logits * logits).sum()

        def fn(x, w):
            return loss_region(x, w)

        x = torch.randn(
            64, 32, device=device_type, dtype=torch.bfloat16, requires_grad=True
        )
        w = torch.randn(
            out_features,
            32,
            device=device_type,
            dtype=torch.bfloat16,
            requires_grad=True,
        )

        x_ref = x.detach().clone().requires_grad_()
        w_ref = w.detach().clone().requires_grad_()
        ref = fn(x_ref, w_ref)
        ref.backward()

        opt_fn = torch.compile(
            fn,
            backend=aot_eager_regional_inductor(
                serialize=serialize, on_invoke_subgraph=True
            ),
            fullgraph=True,
        )
        out = opt_fn(x, w)
        out.backward()

        self.assertEqual(out, ref)
        self.assertEqual(x.grad, x_ref.grad)
        self.assertEqual(w.grad, w_ref.grad)

    @parametrize("serialize", [False])
    def test_joint_graph_passes_run_on_hop_subgraph(self, serialize):
        # Inductor's joint-graph passes (e.g. scatter_upon_const_tensor, which
        # rewrites full+scatter into eq+where to avoid materializing a sparse
        # buffer) must run on the HOP subgraph's joint graph, not just the
        # outer one. nll_loss_backward decomposes to full+scatter; without the
        # rewrite the bw subgraph keeps a (B, V) scatter destination buffer.
        from torch._inductor.decomposition import select_decomp_table

        nested_config = get_invoke_subgraph_compile_options(
            decompositions=dict(select_decomp_table()),
        )

        @torch.compiler.nested_compile_region(options=nested_config)
        def loss_region(logits_f32, targets):
            return torch.nn.functional.cross_entropy(
                logits_f32, targets, reduction="none"
            )

        def fn(logits, targets):
            return loss_region(logits.to(torch.float32), targets).sum()

        logits = torch.randn(8, 64, requires_grad=True)
        targets = torch.randint(0, 64, (8,))

        with _testing_capture_invoke_subgraph_inductor_compile_gms() as captured_gms:
            opt_fn = torch.compile(
                fn,
                backend=aot_eager_regional_inductor(
                    serialize=serialize, on_invoke_subgraph=True
                ),
                fullgraph=True,
            )
            opt_fn(logits, targets).backward()

        # captured_gms[0] is the fw subgraph and captured_gms[1] is the bw
        # subgraph. The bw should NOT contain aten.scatter — the joint pass
        # rewrote full+scatter into eq+where.
        self.assertExpectedInline(
            captured_gms[0].code.strip(),
            """\
def forward(self, primals_0, primals_1):
    amax = torch.ops.aten.amax.default(primals_0, [1], True)
    sub = torch.ops.aten.sub.Tensor(primals_0, amax)
    exp = torch.ops.aten.exp.default(sub)
    sum_1 = torch.ops.aten.sum.dim_IntList(exp, [1], True);  exp = None
    log = torch.ops.aten.log.default(sum_1);  sum_1 = None
    sub_1 = torch.ops.aten.sub.Tensor(sub, log);  sub = None
    ne = torch.ops.aten.ne.Scalar(primals_1, -100)
    full_default = torch.ops.aten.full.default([], 0, dtype = torch.int64, layout = torch.strided, device = device(type='cpu'), pin_memory = False)
    where = torch.ops.aten.where.self(ne, primals_1, full_default);  full_default = None
    unsqueeze = torch.ops.aten.unsqueeze.default(where, 1);  where = None
    gather = torch.ops.aten.gather.default(sub_1, 1, unsqueeze);  sub_1 = unsqueeze = None
    squeeze = torch.ops.aten.squeeze.dim(gather, 1);  gather = None
    neg = torch.ops.aten.neg.default(squeeze);  squeeze = None
    full_default_1 = torch.ops.aten.full.default([], 0.0, dtype = torch.float32, layout = torch.strided, device = device(type='cpu'), pin_memory = False)
    where_1 = torch.ops.aten.where.self(ne, neg, full_default_1);  ne = neg = full_default_1 = None
    return (where_1, primals_0, primals_1, amax, log)""",
            ignore_comments=True,
            ignore_empty_lines=True,
        )
        self.assertExpectedInline(
            captured_gms[1].code.strip(),
            """\
def forward(self, primals_0, primals_1, amax, log, tangents_0):
    unsqueeze_2 = torch.ops.aten.unsqueeze.default(tangents_0, 1);  tangents_0 = None
    full_default_4 = torch.ops.aten.full.default([], 0.0, dtype = torch.float32, layout = torch.strided, device = device(type='cpu'), pin_memory = False)
    unsqueeze_1 = torch.ops.aten.unsqueeze.default(primals_1, 1);  primals_1 = None
    ne_2 = torch.ops.aten.ne.Scalar(unsqueeze_1, -100)
    where_3 = torch.ops.aten.where.self(ne_2, unsqueeze_2, full_default_4);  unsqueeze_2 = full_default_4 = None
    full_default_2 = torch.ops.aten.full.default([], 0, dtype = torch.int64, layout = torch.strided, device = device(type='cpu'), pin_memory = False)
    where_2 = torch.ops.aten.where.self(ne_2, unsqueeze_1, full_default_2);  ne_2 = unsqueeze_1 = full_default_2 = None
    iota_default = torch.ops.prims.iota.default(64, start = 0, step = 1, dtype = torch.int64, device = device(type='cpu'), requires_grad = False)
    view_default = torch.ops.aten.view.default(iota_default, [1, 64]);  iota_default = None
    expand_default = torch.ops.aten.expand.default(where_2, [8, 64]);  where_2 = None
    eq_tensor = torch.ops.aten.eq.Tensor(expand_default, view_default);  expand_default = view_default = None
    scalar_tensor_default = torch.ops.aten.scalar_tensor.default(0, dtype = torch.float32, layout = torch.strided, device = device(type='cpu'))
    scalar_tensor_default_1 = torch.ops.aten.scalar_tensor.default(-1.0, dtype = torch.float32, layout = torch.strided, device = device(type='cpu'))
    where_self = torch.ops.aten.where.self(eq_tensor, scalar_tensor_default_1, scalar_tensor_default);  eq_tensor = scalar_tensor_default_1 = scalar_tensor_default = None
    mul = torch.ops.aten.mul.Tensor(where_self, where_3);  where_self = where_3 = None
    sub = torch.ops.aten.sub.Tensor(primals_0, amax);  primals_0 = amax = None
    sub_1 = torch.ops.aten.sub.Tensor(sub, log);  sub = log = None
    exp_1 = torch.ops.aten.exp.default(sub_1);  sub_1 = None
    sum_2 = torch.ops.aten.sum.dim_IntList(mul, [1], True)
    mul_1 = torch.ops.aten.mul.Tensor(exp_1, sum_2);  exp_1 = sum_2 = None
    sub_2 = torch.ops.aten.sub.Tensor(mul, mul_1);  mul = mul_1 = None
    return (sub_2, None)""",
            ignore_comments=True,
            ignore_empty_lines=True,
        )


@skipIfTorchDynamo("Not a suitable dynamo wrapped test")
class TestRegionalOutputCode(torch._inductor.test_case.TestCase):
    """Tests for RegionalOutputCode and BundledAOTAutogradResult."""

    def test_regional_output_code_serialization(self):
        """Test that RegionalOutputCode can be serialized and deserialized."""

        def fn(x, y):
            sin = torch.sin(x)
            with fx_traceback.annotate({"compile_with_inductor": 0}):
                mul = sin * y
                add = mul + 1
            return torch.sin(add)

        x = torch.randn(10, requires_grad=True)
        y = torch.randn(10, requires_grad=True)

        # Compile with regional inductor
        with (
            torch.fx.traceback.preserve_node_meta(enable=False),
            torch._functorch.config.patch(force_autograd_cache=True),
        ):
            from torch._subclasses.fake_tensor import FakeTensorMode
            from torch.fx.experimental.proxy_tensor import make_fx

            fake_mode = FakeTensorMode()
            with fake_mode:
                fake_x = fake_mode.from_tensor(x)
                fake_y = fake_mode.from_tensor(y)
                gm = make_fx(fn)(fake_x, fake_y)

            # Run regional_inductor on the graph
            output_code = regional_inductor(gm, fake_x, fake_y)

        # Create RegionalOutputCode
        self.assertIsInstance(output_code, RegionalOutputCode)

        # Test that we can call it
        self.assertIsNotNone(output_code._graph_module)

        # Serialize
        output_code.prepare_for_serialization()
        self.assertIsNone(output_code._graph_module)
        self.assertIsNotNone(output_code._serialized_graph_module)

        # Deserialize via post_compile
        from torch._inductor.output_code import CompiledFxGraphConstants

        fx_config: _CompileFxKwargs = {"is_backward": False}
        output_code.post_compile(
            [fake_x, fake_y], CompiledFxGraphConstants(), fx_config
        )
        self.assertIsNotNone(output_code._graph_module)
        self.assertIsInstance(output_code._graph_module, torch.fx.GraphModule)

        # Test that deserialized graph works
        with fake_mode:
            result = output_code([fake_x, fake_y])
            self.assertIsNotNone(result)

    def test_regional_output_code_with_backward(self):
        """Test RegionalOutputCode with both forward and backward compilation."""

        def fn(x, y):
            sin = torch.sin(x)
            with fx_traceback.annotate({"compile_with_inductor": 0}):
                mul = sin * y
                add = mul + 1
            return torch.sin(add)

        x = torch.randn(10, requires_grad=True)
        y = torch.randn(10, requires_grad=True)

        # Compile with regional inductor backend
        from torch._subclasses.fake_tensor import FakeTensorMode
        from torch.fx.experimental.proxy_tensor import make_fx

        fake_mode = FakeTensorMode()
        with fake_mode:
            fake_x = fake_mode.from_tensor(x)
            fake_y = fake_mode.from_tensor(y)

            # Create forward graph
            with (
                torch.fx.traceback.preserve_node_meta(enable=False),
                torch._functorch.config.patch(force_autograd_cache=True),
            ):
                gm = make_fx(fn)(fake_x, fake_y)
                fw_code = regional_inductor(gm, fake_x, fake_y)

        # Create forward output code
        self.assertIsInstance(fw_code, RegionalOutputCode)

        # Verify it can be called
        with fake_mode:
            result = fw_code([fake_x, fake_y])
            self.assertIsNotNone(result)

        # Test serialization round-trip
        fw_code.prepare_for_serialization()

        # Deserialize via post_compile

        from torch._inductor.output_code import CompiledFxGraphConstants

        fx_config: _CompileFxKwargs = {"is_backward": False}
        fw_code.post_compile([fake_x, fake_y], CompiledFxGraphConstants(), fx_config)

        with fake_mode:
            result2 = fw_code([fake_x, fake_y])
            self.assertIsNotNone(result2)

    def test_regional_compiled_forward_backward(self):
        """Test BundledCompiledForward and BundledCompiledBackward with RegionalOutputCode."""

        def fn(x):
            with fx_traceback.annotate({"compile_with_inductor": 0}):
                return torch.sin(x) * 2

        x = torch.randn(5, requires_grad=True)

        from torch._subclasses.fake_tensor import FakeTensorMode
        from torch.fx.experimental.proxy_tensor import make_fx

        fake_mode = FakeTensorMode()
        with fake_mode:
            fake_x = fake_mode.from_tensor(x)

            with (
                torch.fx.traceback.preserve_node_meta(enable=False),
                torch._functorch.config.patch(force_autograd_cache=True),
            ):
                gm = make_fx(fn)(fake_x)
                compiled_gm = regional_inductor(gm, fake_x)

        # Create forward using the generic BundledCompiledForward
        self.assertIsInstance(compiled_gm, RegionalOutputCode)
        fw_compiled = BundledCompiledForward[RegionalOutputCode](result=compiled_gm)

        # Test pre_save
        fw_compiled.pre_save()
        # After pre_save, fw_compiled.result is a copy with serialized graph
        self.assertIsNotNone(fw_compiled.result._serialized_graph_module)
        self.assertIsNone(
            fw_compiled.result._graph_module
        )  # Should be cleared after serialization

        # Test load (doesn't deserialize yet)
        loaded_code = fw_compiled.load([fake_x])
        self.assertIsNone(loaded_code._graph_module)  # Not yet deserialized
        self.assertIsNotNone(loaded_code._serialized_graph_module)

        fx_config: _CompileFxKwargs = {"is_backward": False}
        post_compiled = fw_compiled.post_compile(loaded_code, fx_config)
        self.assertIsNotNone(post_compiled)
        self.assertIsNotNone(post_compiled._graph_module)  # Now deserialized


class RegionalInductorPartitionTests(torch._inductor.test_case.TestCase):
    """Tests for _RegionScooper partitioning behavior.

    Nodes with the same region ID are merged greedily while avoiding dependency
    cycles. Nodes with different region IDs are never merged.
    """

    def _make_tag_node(self, g, inp, scalar, tagged):
        node = g.call_function(torch.ops.aten.mul.Scalar, (inp, scalar))
        if tagged:
            node.meta["custom"] = {"compile_with_inductor": True}
        node.meta["val"] = torch.empty(10)
        return node

    def _scoop_and_count(self, gm):
        from torch.fx.passes.regional_inductor import _RegionScooper

        with torch.fx.traceback.preserve_node_meta(enable=False):
            partitioned = _RegionScooper.scoop_regions(gm)
        return sum(
            1
            for node in partitioned.graph.nodes
            if node.op == "call_module"
            and node.target.startswith("__marked_inductor_submod")
        )

    def _build_chain(self, tags):
        """Build a linear chain: x -> op0 -> op1 -> ... -> output"""
        g = torch.fx.Graph()
        current = g.placeholder("x")
        for tagged in tags:
            current = self._make_tag_node(g, current, 1.0, tagged)
        g.output(current)
        return torch.fx.GraphModule(torch.nn.Module(), g)

    def test_linear_chain_partitioning(self):
        """Contiguous runs of tagged nodes form separate partitions."""
        cases = [
            # (tags, expected_partitions)
            ([False, True, True, True, False], 1),
            ([True, True, False, True, True], 2),
            ([True, False, True, False, True], 3),
            ([True, False, True, False, True, False, True], 4),
            ([False, False, False], 0),
        ]
        for tags, expected in cases:
            with self.subTest(tags=tags):
                gm = self._build_chain(tags)
                self.assertEqual(self._scoop_and_count(gm), expected)

    def test_parallel_branches_not_fused(self):
        """Two adjacent independent tagged branches form 1 partition."""
        g = torch.fx.Graph()
        x = g.placeholder("x")
        mul_a = self._make_tag_node(g, x, 2.0, tagged=True)
        mul_b = self._make_tag_node(g, x, 3.0, tagged=True)
        out = g.call_function(torch.ops.aten.add.Tensor, (mul_a, mul_b))
        out.meta["val"] = torch.empty(10)
        g.output(out)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        self.assertEqual(self._scoop_and_count(gm), 1)

    def test_parallel_branches_with_gap_same_region(self):
        """Two independent tagged nodes separated by an untagged node but
        sharing the same region ID are fused into 1 partition (no cycle).
        """
        g = torch.fx.Graph()
        x = g.placeholder("x")
        mul_a = self._make_tag_node(g, x, 2.0, tagged=True)
        sin = g.call_function(torch.ops.aten.sin.default, (x,))
        sin.meta["val"] = torch.empty(10)
        mul_b = self._make_tag_node(g, x, 3.0, tagged=True)
        out = g.call_function(torch.ops.aten.add.Tensor, (mul_a, mul_b))
        out.meta["val"] = torch.empty(10)
        g.output(out)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        self.assertEqual(self._scoop_and_count(gm), 1)

    def test_parallel_branches_with_gap_different_regions(self):
        """Two independent tagged nodes with different region IDs produce
        2 separate partitions regardless of graph topology.
        """
        g = torch.fx.Graph()
        x = g.placeholder("x")
        mul_a = self._make_tag_node(g, x, 2.0, tagged=True)
        mul_a.meta["custom"] = {"compile_with_inductor": {"inductor_region": 0}}
        sin = g.call_function(torch.ops.aten.sin.default, (x,))
        sin.meta["val"] = torch.empty(10)
        mul_b = self._make_tag_node(g, x, 3.0, tagged=True)
        mul_b.meta["custom"] = {"compile_with_inductor": {"inductor_region": 1}}
        out = g.call_function(torch.ops.aten.add.Tensor, (mul_a, mul_b))
        out.meta["val"] = torch.empty(10)
        g.output(out)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        self.assertEqual(self._scoop_and_count(gm), 2)

    def test_dependent_partitions_merged_across_gap(self):
        """Two tagged nodes (same region) separated by an untagged node and
        connected by a data dependency are merged into 1 partition.
        """
        g = torch.fx.Graph()
        x = g.placeholder("x")
        mul_a = self._make_tag_node(g, x, 2.0, tagged=True)
        sin = g.call_function(torch.ops.aten.sin.default, (x,))
        sin.meta["val"] = torch.empty(10)
        # mul_b consumes mul_a, creating a data dependency across the gap
        mul_b = self._make_tag_node(g, mul_a, 3.0, tagged=True)
        g.output(mul_b)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        self.assertEqual(self._scoop_and_count(gm), 1)

    def test_different_annotations_not_merged(self):
        """Two tagged nodes with different region IDs are NOT merged,
        even if connected by a data dependency.
        """
        g = torch.fx.Graph()
        x = g.placeholder("x")
        mul_a = self._make_tag_node(g, x, 2.0, tagged=True)
        mul_a.meta["custom"] = {"compile_with_inductor": {"inductor_region": 0}}
        sin = g.call_function(torch.ops.aten.sin.default, (x,))
        sin.meta["val"] = torch.empty(10)
        mul_b = self._make_tag_node(g, mul_a, 3.0, tagged=True)
        mul_b.meta["custom"] = {"compile_with_inductor": {"inductor_region": 1}}
        g.output(mul_b)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        self.assertEqual(self._scoop_and_count(gm), 2)

    def test_chained_merges_across_multiple_gaps(self):
        """Multiple tagged nodes (same region) with chained data dependencies
        across untagged gaps are all merged into 1 partition.
        """
        g = torch.fx.Graph()
        x = g.placeholder("x")
        tagged_a = self._make_tag_node(g, x, 2.0, tagged=True)
        # Untagged node consuming x (not tagged_a), just occupying a slot
        filler_1 = g.call_function(torch.ops.aten.sin.default, (x,))
        filler_1.meta["val"] = torch.empty(10)
        tagged_b = self._make_tag_node(g, tagged_a, 3.0, tagged=True)
        filler_2 = g.call_function(torch.ops.aten.sin.default, (x,))
        filler_2.meta["val"] = torch.empty(10)
        tagged_c = self._make_tag_node(g, tagged_b, 4.0, tagged=True)
        g.output(tagged_c)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        self.assertEqual(self._scoop_and_count(gm), 1)

    def test_cross_region_cycle_not_formed(self):
        """Region 0 nodes a0, a1 and region 1 nodes b0, b1 are pairwise independent,
        but fusing [a0, a1] and [b0, b1] would form a cycle: a0 -> b0, b1 -> a1.
        """
        g = torch.fx.Graph()
        x = g.placeholder("x")
        a0 = self._make_tag_node(g, x, 2.0, tagged=True)
        b1 = self._make_tag_node(g, x, 3.0, tagged=True)
        b0 = self._make_tag_node(g, a0, 4.0, tagged=True)
        a1 = self._make_tag_node(g, b1, 5.0, tagged=True)
        for node, region in ((a0, 0), (a1, 0), (b0, 1), (b1, 1)):
            node.meta["custom"] = {"compile_with_inductor": {"inductor_region": region}}
        g.output((b0, a1))
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        self.assertEqual(self._scoop_and_count(gm), 3)

    def test_unrelated_same_region_nodes_merged(self):
        """u and v (region 0) merge: no path joins them, though v feeds a chain of
        other regions (v -> e (region 1) -> f (region 2)).
        """
        g = torch.fx.Graph()
        x = g.placeholder("x")
        u = self._make_tag_node(g, x, 2.0, tagged=True)
        v = self._make_tag_node(g, x, 3.0, tagged=True)
        e = self._make_tag_node(g, v, 4.0, tagged=True)
        f = self._make_tag_node(g, e, 5.0, tagged=True)
        for node, region in ((u, 0), (v, 0), (e, 1), (f, 2)):
            node.meta["custom"] = {"compile_with_inductor": {"inductor_region": region}}
        g.output((u, f))
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        self.assertEqual(self._scoop_and_count(gm), 3)

    def test_getitems_join_producer_partition(self):
        """Unmarked getitems of a marked multi-output node join its partition."""
        from torch.fx.passes.regional_inductor import _RegionScooper

        g = torch.fx.Graph()
        x = g.placeholder("x")
        split = g.call_function(torch.ops.aten.split.Tensor, (x, 5))
        split.meta["custom"] = {"compile_with_inductor": True}
        first = g.call_function(operator.getitem, (split, 0))
        second = g.call_function(operator.getitem, (split, 1))
        g.output(g.call_function(torch.ops.aten.add.Tensor, (first, second)))
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        with torch.fx.traceback.preserve_node_meta(enable=False):
            gm = _RegionScooper.scoop_regions(gm)
        submod = gm.get_submodule("__marked_inductor_submod0")
        self.assertEqual(
            [n.target for n in submod.graph.nodes if n.op == "call_function"],
            [torch.ops.aten.split.Tensor, operator.getitem, operator.getitem],
        )

    def test_random_graphs_fuse_without_cycles(self):
        """fuse_by_partitions raises on any cyclic partition, so scooping must never raise."""
        rng = random.Random(0)
        for case in range(300):
            g = torch.fx.Graph()
            pool = [g.placeholder("x")]
            for _ in range(rng.randint(4, 40)):
                inputs = tuple(
                    pool[rng.randrange(max(0, len(pool) - 8), len(pool))]
                    for _ in range(2)
                )
                node = g.call_function(torch.ops.aten.add.Tensor, inputs)
                if rng.random() < 0.7:
                    region = {"inductor_region": rng.randrange(3)}
                    node.meta["custom"] = {"compile_with_inductor": region}
                pool.append(node)
            g.output(tuple(pool[-3:]))
            with self.subTest(case=case):
                self._scoop_and_count(torch.fx.GraphModule(torch.nn.Module(), g))


if __name__ == "__main__":
    run_tests()
