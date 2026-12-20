# Owner(s): ["module: inductor"]

import contextlib
import operator
from unittest import mock

import torch
from torch._inductor import config as inductor_config, ir, lowering
from torch._inductor.codegen.cpp_wrapper_cpu_array_ref import CppWrapperCpuArrayRef
from torch._inductor.codegen.wrapper import can_match_buffer_size
from torch._inductor.compile_fx import compile_fx_inner
from torch._inductor.debug import DebugContext
from torch._inductor.decomposition import select_decomp_table
from torch._inductor.exc import LoweringException
from torch._inductor.fx_passes.joint_graph import constant_fold_uniform_value
from torch._inductor.graph import GraphLowering
from torch._inductor.test_case import run_tests, TestCase
from torch._inductor.virtualized import V
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx import Graph, GraphModule
from torch.fx.experimental.proxy_tensor import make_fx
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import HardwareClassification


aten = torch.ops.aten
gcn = ir._get_layout_conj_neg


def _lcn(node) -> tuple[bool, bool]:
    lay = node.get_layout()
    return lay.is_conj, lay.is_neg


def _unary_gm(ft: torch.Tensor, op, *extra_args) -> GraphModule:
    g = Graph()
    p = g.placeholder("x")
    p.meta["val"] = ft
    if op is None:
        g.output((p,))
    else:
        n = g.call_function(op, (p, *extra_args))
        n.meta["val"] = op(ft, *extra_args)
        g.output((n,))
    return GraphModule({}, g)


@contextlib.contextmanager
def _graph_ctx(example: torch.Tensor, *, enter_fake: bool = True):
    fm = FakeTensorMode()
    with fm:
        ft = fm.from_tensor(example)
        gl = GraphLowering(_unary_gm(ft, None), example_inputs=[ft])
    with contextlib.ExitStack() as stack:
        if enter_fake:
            stack.enter_context(fm)
        stack.enter_context(V.set_debug_handler(DebugContext()))
        stack.enter_context(V.set_fake_mode(fm))
        stack.enter_context(V.set_graph_handler(gl))
        yield fm, ft, gl


def _make_mut_buf(gl: GraphLowering, target: ir.IRNode) -> ir.ComputedBuffer:
    mb = ir.ComputedBuffer(
        name=None,
        layout=ir.MutationLayoutSHOULDREMOVE(target),
        data=ir.Pointwise(
            device=target.get_device_or_error(),
            dtype=target.get_dtype(),
            inner_fn=lambda idx: ir.ops.constant(0, target.get_dtype()),
            ranges=list(target.get_size()),
        ),
    )
    mb.name = gl.register_buffer(mb)
    return mb


def _lower_only(fm: FakeTensorMode, gm: GraphModule, fake_inputs: list):
    gl = GraphLowering(gm, example_inputs=fake_inputs)
    with (
        V.set_debug_handler(DebugContext()),
        V.set_fake_mode(fm),
        V.set_graph_handler(gl),
    ):
        gl.run(*fake_inputs)
        return gl


def _lower_and_compile(fm: FakeTensorMode, gm: GraphModule, fake_inputs: list):
    gl = _lower_only(fm, gm, fake_inputs)
    with (
        V.set_debug_handler(DebugContext()),
        V.set_fake_mode(fm),
        V.set_graph_handler(gl),
    ):
        return gl, gl.compile_to_module().call


def _hop_gm(hop, mods, make_args, fake_ins, out_val, *, post_mul: float | None = None):
    g = Graph()
    ps = [g.placeholder(f"p{i}") for i in range(len(fake_ins))]
    for p, fv in zip(ps, fake_ins):
        p.meta["val"] = fv
    h = g.call_function(hop, make_args(g, ps))
    h.meta["val"] = (out_val,)
    gi = g.call_function(operator.getitem, (h, 0))
    gi.meta["val"] = out_val
    out_node = gi
    if post_mul is not None:
        out_node = g.call_function(aten.mul.Tensor, (gi, post_mul))
        out_node.meta["val"] = aten.mul.Tensor(out_val, post_mul)
    g.output((out_node,))
    return GraphModule(mods, g)


class TestInductorConjNegGeneric(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_in_graph_neg_view_fusion_and_ir_fallback(self):
        x = torch.tensor([1.0, 2.0, 3.0])
        z_in = torch.tensor([1.0 + 2.0j, 3.0 + 4.0j])
        nx = torch._neg_view(x)
        cz = torch.conj(z_in)

        with inductor_config.patch(disable_cpp_codegen=False):
            # In-graph _neg_view on a plain tensor lowers to pointwise neg and fuses.
            with FakeTensorMode() as fm:
                fx = fm.from_tensor(x)
                gm = make_fx(
                    lambda a: a._neg_view() * 3.0,
                    decomposition_table=select_decomp_table(),
                )(fx)
                gl = _lower_only(fm, gm, [fx])
            self.assertEqual(len(gl.buffers), 1)
            self.assertIsInstance(gl.buffers[0], ir.ComputedBuffer)

            # z.conj().imag * 3 keeps _neg_view + select + clone + mul fused into one ComputedBuffer.
            with FakeTensorMode() as fm:
                fz = fm.from_tensor(z_in)
                gm = make_fx(
                    lambda z: z.conj().imag * 3.0,
                    decomposition_table=select_decomp_table(),
                )(fz)
                gl = _lower_only(fm, gm, [fz])
            fb_kernels = [
                b.python_kernel_name
                for b in gl.buffers
                if isinstance(b, ir.FallbackKernel)
            ]
            for fused_op in ("_neg_view", "select", "clone", "mul"):
                with self.subTest(fused_op=fused_op):
                    self.assertFalse(any(fused_op in k for k in fb_kernels))
            self.assertEqual(
                sum(isinstance(b, ir.ComputedBuffer) for b in gl.buffers), 1
            )

            # A graph input carrying is_neg=True must fall back to ATen on consumers.
            with FakeTensorMode() as fm:
                fnx = fm.from_tensor(nx)
                gl = _lower_only(fm, _unary_gm(fnx, aten.mul.Tensor, 3.0), [fnx])
            self.assertTrue(
                any(
                    isinstance(b, ir.FallbackKernel)
                    and b.op_overload is aten.mul.Tensor
                    for b in gl.buffers
                )
            )

            # Non-escaping in-graph _neg_view inside one torch.cond branch lowers to
            # a fused pointwise ComputedBuffer (is_neg=False), so branches compile cleanly.
            with FakeTensorMode() as fm:
                fx = fm.from_tensor(x)
                fx_p = fm.from_tensor(torch.tensor(True))
                t_gm = make_fx(
                    lambda a: (a._neg_view() * 5.0,),
                    decomposition_table=select_decomp_table(),
                )(fx)
                f_gm = _unary_gm(fx, aten.mul.Tensor, 3.0)
                gm_cond = _hop_gm(
                    torch.ops.higher_order.cond,
                    {"t": t_gm, "f": f_gm},
                    lambda g, ps: (ps[0], g.get_attr("t"), g.get_attr("f"), (ps[1],)),
                    [fx_p, fx],
                    out_val=aten.mul.Tensor(fx, 3.0),
                )
                gl_cond = _lower_only(fm, gm_cond, [fx_p, fx])
            self.assertEqual(gcn(gl_cond.graph_outputs[0]), (False, False))
            sw = next(b for b in gl_cond.buffers if isinstance(b, ir.Switch))
            self.assertTrue(
                all(
                    len(br.graph.buffers) == 1
                    and isinstance(br.graph.buffers[0], ir.ComputedBuffer)
                    for br in sw.branches
                )
            )

            # Fallback ops consuming unrealized Pointwise producers must not crash
            # in FallbackKernel.create (e.g. histc(x + 1), rfft(x + 1), nx * (y + 1)).
            for case_name, fn_unr, ins_unr in (
                ("histc_pointwise", lambda a: torch.histc(a + 1.0, bins=4), (x,)),
                ("rfft_pointwise", lambda a: torch.fft.rfft(a + 1.0), (x,)),
            ):
                with self.subTest(case=case_name), FakeTensorMode() as fm:
                    fins = [fm.from_tensor(t) for t in ins_unr]
                    gm_u = make_fx(fn_unr, decomposition_table=select_decomp_table())(
                        *fins
                    )
                    gl_u = _lower_only(fm, gm_u, fins)
                    self.assertTrue(
                        any(isinstance(b, ir.FallbackKernel) for b in gl_u.buffers)
                    )
            with self.subTest(case="neg_mul_pointwise"), FakeTensorMode() as fm:
                fnx, fx = fm.from_tensor(nx), fm.from_tensor(x)
                g_u = Graph()
                p_nx, p_x = g_u.placeholder("nx"), g_u.placeholder("x")
                p_nx.meta["val"], p_x.meta["val"] = fnx, fx
                n_add = g_u.call_function(aten.add.Tensor, (p_x, 1.0))
                n_add.meta["val"] = aten.add.Tensor(fx, 1.0)
                n_mul = g_u.call_function(aten.mul.Tensor, (p_nx, n_add))
                n_mul.meta["val"] = aten.mul.Tensor(fnx, n_add.meta["val"])
                g_u.output((n_mul,))
                gl_u = _lower_only(fm, GraphModule({}, g_u), [fnx, fx])
                self.assertTrue(
                    any(
                        isinstance(b, ir.FallbackKernel)
                        and b.op_overload is aten.mul.Tensor
                        for b in gl_u.buffers
                    )
                )

            # Escaping in-graph _neg_view (returning view or feeding as_strided)
            # falls back to preserve is_neg and storage_offset, and as_strided
            # after double _neg_view on a sliced tensor also falls back so the
            # nonzero offset is not added twice by reinterpret_tensor.
            with FakeTensorMode() as fm:
                fx6 = fm.from_tensor(torch.arange(1.0, 7.0))
                gm_esc = make_fx(
                    lambda a: (a * 2.0)[1:]._neg_view(),
                    decomposition_table=select_decomp_table(),
                )(fx6)
                gl_esc = _lower_only(fm, gm_esc, [fx6])
            self.assertEqual(gcn(gl_esc.graph_outputs[0]), (False, True))
            self.assertTrue(
                any(
                    isinstance(b, ir.FallbackKernel)
                    and b.op_overload is aten._neg_view.default
                    for b in gl_esc.buffers
                )
            )
            for case_name, fn_off, inp_off in (
                (
                    "double_neg_view_as_strided_off1",
                    lambda a: (
                        (a * 2.0)[1:]._neg_view()._neg_view().as_strided((2,), (1,), 1)
                    ),
                    torch.arange(1.0, 7.0),
                ),
                (
                    "double_neg_view_as_strided_off0",
                    lambda a: (
                        (a * 2.0)[1:]._neg_view()._neg_view().as_strided((2,), (1,), 0)
                    ),
                    torch.arange(1.0, 7.0),
                ),
                (
                    "neg_in_slice_neg_view_as_strided_off1",
                    lambda a: a[1:]._neg_view().as_strided((2,), (1,), 1),
                    torch.arange(1.0, 7.0)._neg_view(),
                ),
            ):
                with self.subTest(case=case_name), FakeTensorMode() as fm:
                    fi = fm.from_tensor(inp_off)
                    gm_off = make_fx(fn_off, decomposition_table=select_decomp_table())(
                        fi
                    )
                    gl_off = _lower_only(fm, gm_off, [fi])
                    self.assertTrue(
                        any(
                            isinstance(b, ir.FallbackKernel)
                            and b.op_overload is aten.as_strided.default
                            for b in gl_off.buffers
                        )
                    )

            # _as_strided_on_offset_extern must not guard on backed or unbacked
            # symbolic storage_offsets on FallbackKernel/MultiOutput inputs.
            from torch._dynamo.source import ConstantSource
            from torch._inductor.graph import _as_strided_on_offset_extern
            from torch.fx.experimental.symbolic_shapes import ShapeEnv

            for sym_kind in ("backed", "unbacked"):
                with self.subTest(sym_offset=sym_kind):
                    shape_env = ShapeEnv()
                    with FakeTensorMode(shape_env=shape_env) as fm:
                        base = fm.from_tensor(torch.arange(10.0))
                        off = (
                            shape_env.create_symintnode(
                                shape_env.create_symbol(
                                    2, source=ConstantSource("off")
                                ),
                                hint=2,
                            )
                            if sym_kind == "backed"
                            else shape_env.create_unbacked_symint()
                        )
                        self.assertIsInstance(off, torch.SymInt)
                        sliced = base.as_strided((4,), (1,), off)
                        g_sym = Graph()
                        p_s = g_sym.placeholder("s")
                        p_s.meta["val"] = sliced
                        n_as = g_sym.call_function(
                            aten.as_strided.default, (p_s, [2], [1], 0)
                        )
                        n_as.meta["val"] = aten.as_strided.default(sliced, [2], [1], 0)
                        g_sym.output((n_as,))
                        with _graph_ctx(x, enter_fake=False):
                            fb_stub = ir.MultiOutput(
                                ir.FixedLayout(x.device, torch.float32, [4], [1]),
                                ir.Buffer(
                                    name="m",
                                    layout=ir.MultiOutputLayout(device=x.device),
                                ),
                                [(list, 0)],
                            )
                            guards_before = len(shape_env.guards)
                            self.assertTrue(
                                _as_strided_on_offset_extern(
                                    n_as, (ir.TensorBox.create(fb_stub),)
                                )
                            )
                            self.assertEqual(len(shape_env.guards), guards_before)

            # lift_fresh_copy & view_as_complex preserve their upstream non-fallback
            # path for plain inputs, falling back only when the IR input carries bits.
            for name, op, tensor_in, expect_fallback in (
                ("lift_plain_complex", aten.lift_fresh_copy.default, z_in, False),
                ("lift_neg", aten.lift_fresh_copy.default, nx, True),
                ("lift_conj", aten.lift_fresh_copy.default, cz, True),
                (
                    "view_as_complex_plain",
                    aten.view_as_complex.default,
                    torch.randn(2, 2),
                    False,
                ),
                (
                    "view_as_complex_neg",
                    aten.view_as_complex.default,
                    torch._neg_view(torch.randn(2, 2)),
                    True,
                ),
            ):
                with self.subTest(case=name), FakeTensorMode() as fm:
                    ft_in = fm.from_tensor(tensor_in)
                    gm_op = _unary_gm(ft_in, op)
                    with (
                        mock.patch.object(
                            lowering, "_warn_complex_not_supported"
                        ) as mock_warn,
                        mock.patch(
                            "torch._inductor.graph.fallback_handler",
                            wraps=lowering.fallback_handler,
                        ) as mock_fb,
                    ):
                        _lower_only(fm, gm_op, [ft_in])
                    fb_targets = [c.args[0] for c in mock_fb.call_args_list]
                    self.assertEqual(op in fb_targets, expect_fallback)
                    if not expect_fallback:
                        mock_warn.assert_not_called()

    def test_joint_graph_preserves_conj_neg(self):
        # Uniform is_neg constant must not be constant-folded (would drop is_neg).
        c_plain = torch.ones(1)
        c_neg = torch._neg_view(torch.ones(1))
        for name, tensor_c, expect_folded in (
            ("plain", c_plain, True),
            ("neg", c_neg, False),
        ):
            with self.subTest(case=name):
                g_cf = Graph()
                ga = g_cf.get_attr("c")
                al = g_cf.call_function(aten.alias.default, (ga,))
                g_cf.output((al,))
                gm_cf = GraphModule({"c": tensor_c}, g_cf)
                with FakeTensorMode(allow_non_fake_inputs=True) as fm:
                    ga.meta["val"] = fm.from_tensor(tensor_c)
                    al.meta["val"] = aten.alias.default(ga.meta["val"])
                constant_fold_uniform_value(gm_cf)
                has_full = any(n.target is aten.full.default for n in gm_cf.graph.nodes)
                has_alias = any(
                    n.target is aten.alias.default for n in gm_cf.graph.nodes
                )
                self.assertEqual(
                    (has_full, has_alias), (expect_folded, not expect_folded)
                )

        # Scalar, small, and large (>8 numel ConstantBuffer) is_neg constants all
        # lower cleanly when consumed by ops under strict FakeTensorMode.
        for name, inp, const_t, expect_fallback in (
            (
                "scalar_neg",
                torch.tensor([10.0, 20.0]),
                torch._neg_view(torch.tensor(2.0)),
                False,
            ),
            (
                "small_neg",
                torch.tensor([10.0, 20.0]),
                torch._neg_view(torch.tensor([1.0, 2.0])),
                False,
            ),
            ("large_neg", torch.ones(16), torch._neg_view(torch.arange(16.0)), True),
        ):
            with (
                self.subTest(case=name),
                inductor_config.patch(disable_cpp_codegen=False),
            ):
                g = Graph()
                pa = g.placeholder("a")
                ga = g.get_attr("c")
                add = g.call_function(aten.add.Tensor, (pa, ga))
                g.output((add,))
                gm = GraphModule({"c": const_t}, g)
                with FakeTensorMode() as fm:
                    fa = fm.from_tensor(inp)
                    pa.meta["val"] = fa
                    ga.meta["val"] = fm.from_tensor(const_t)
                    add.meta["val"] = aten.add.Tensor(fa, ga.meta["val"])
                gl = _lower_only(fm, gm, [fa])
                self.assertEqual(len(gl.buffers), 1)
                self.assertIsInstance(
                    gl.buffers[0],
                    ir.FallbackKernel if expect_fallback else ir.ComputedBuffer,
                )

    def test_buffer_reuse_and_hop_ir_propagation(self):
        x = torch.tensor([1.0, 2.0, 3.0])
        z_in = torch.tensor([1.0 + 2.0j, 3.0 + 4.0j])
        nx = torch._neg_view(x)

        with _graph_ctx(nx) as (fm, fnx, gl):
            gl.init_wrapper_code()
            dev, fl = x.device, ir.FixedLayout
            don_n = ir.DonatedBuffer(
                name="p1", layout=fl(dev, torch.float32, [3], [1], is_neg=True)
            )
            don_c = ir.DonatedBuffer(
                name="p2", layout=fl(dev, torch.complex64, [3], [1], is_conj=True)
            )
            pln_f = ir.InputBuffer(name="pf", layout=fl(dev, torch.float32, [3], [1]))
            pln_c = ir.InputBuffer(name="pc", layout=fl(dev, torch.complex64, [3], [1]))
            for name, don, pln in (("neg", don_n, pln_f), ("conj", don_c, pln_c)):
                with self.subTest(kind=name):
                    self.assertFalse(can_match_buffer_size(don, pln))
                    self.assertFalse(gl.wrapper_code.can_reuse(don, pln))
            with self.assertRaisesRegex(AssertionError, "conj/neg"):
                gl.wrapper_code.make_buffer_reuse(don_n, pln_f, True)
            array_ref_wrapper = CppWrapperCpuArrayRef()
            with self.assertRaisesRegex(AssertionError, "conj/neg"):
                array_ref_wrapper.make_buffer_reuse(don_c, pln_c, True)

            # InvokeSubgraph.create & Switch.create propagate is_neg and unaligned_buffers,
            # and downstream consumers of an is_neg=True Switch output fall back even when
            # outer FX meta["val"] has stale is_neg=False.
            with inductor_config.patch(
                disable_cpp_codegen=False, assume_unaligned_fallback_output=True
            ):
                sgm_neg = _unary_gm(fnx, aten.alias.default)
                out_neg_meta = aten.alias.default(fnx)
                out_plain_meta = fm.from_tensor(x)
                fx_p = fm.from_tensor(torch.tensor(True))
                ho = torch.ops.higher_order

                def _cond_args(g, ps):
                    return (ps[0], g.get_attr("t"), g.get_attr("f"), (ps[1],))

                gm_inv = _hop_gm(
                    ho.invoke_subgraph,
                    {"sg": sgm_neg},
                    lambda g, ps: (g.get_attr("sg"), "sg_neg", ps[0]),
                    [fnx],
                    out_val=out_neg_meta,
                )
                gm_cond = _hop_gm(
                    ho.cond,
                    {"t": sgm_neg, "f": sgm_neg},
                    _cond_args,
                    [fx_p, fnx],
                    out_val=out_neg_meta,
                )
                for name, gm_h, fins in (
                    ("invoke_subgraph", gm_inv, [fnx]),
                    ("cond", gm_cond, [fx_p, fnx]),
                ):
                    with self.subTest(hop=name):
                        gl_h = _lower_only(fm, gm_h, fins)
                        out_h = gl_h.graph_outputs[0]
                        self.assertEqual(gcn(out_h), (False, True))
                        self.assertIn(out_h.get_name(), gl_h.unaligned_buffers)

                # Stale outer FX meta["val"] (is_neg=False) with both branches returning
                # is_neg=True IR: downstream mul AND downstream Switch/InvokeSubgraph
                # must still see is_neg=True and fall back to ATen.
                gm_stale_outer = _hop_gm(
                    ho.cond,
                    {"t": sgm_neg, "f": sgm_neg},
                    _cond_args,
                    [fx_p, fnx],
                    out_val=out_plain_meta,
                    post_mul=5.0,
                )
                gl_stale = _lower_only(fm, gm_stale_outer, [fx_p, fnx])
                self.assertTrue(
                    any(
                        isinstance(b, ir.FallbackKernel)
                        and b.op_overload is aten.mul.Tensor
                        for b in gl_stale.buffers
                    )
                )

                # Successive Switch & InvokeSubgraph with stale outer FX meta["val"]
                # (is_neg=False) must sync subgraph fake_operands from IR is_neg=True.
                sgm_mul5 = _unary_gm(out_plain_meta, aten.mul.Tensor, 5.0)
                for hop_name, make_second in (
                    (
                        "cond",
                        lambda g, p0, gi: g.call_function(
                            ho.cond,
                            (p0, g.get_attr("t2"), g.get_attr("f2"), (gi,)),
                        ),
                    ),
                    (
                        "invoke_subgraph",
                        lambda g, p0, gi: g.call_function(
                            ho.invoke_subgraph,
                            (g.get_attr("t2"), "sg_mul5_sync", gi),
                        ),
                    ),
                ):
                    with self.subTest(chained_hop=hop_name):
                        g2 = Graph()
                        p0, p1 = g2.placeholder("p0"), g2.placeholder("p1")
                        p0.meta["val"], p1.meta["val"] = fx_p, fnx
                        h1 = g2.call_function(
                            ho.cond,
                            (p0, g2.get_attr("t1"), g2.get_attr("f1"), (p1,)),
                        )
                        h1.meta["val"] = (out_plain_meta,)
                        gi1 = g2.call_function(operator.getitem, (h1, 0))
                        gi1.meta["val"] = out_plain_meta
                        h2 = make_second(g2, p0, gi1)
                        h2.meta["val"] = (aten.mul.Tensor(out_plain_meta, 5.0),)
                        gi2 = g2.call_function(operator.getitem, (h2, 0))
                        gi2.meta["val"] = h2.meta["val"][0]
                        g2.output((gi2,))
                        gm2 = GraphModule(
                            {
                                "t1": sgm_neg,
                                "f1": sgm_neg,
                                "t2": sgm_mul5,
                                "f2": sgm_mul5,
                            },
                            g2,
                        )
                        gl2 = _lower_only(fm, gm2, [fx_p, fnx])
                        inner_sgs = [
                            b.subgraph.graph
                            if isinstance(b, ir.InvokeSubgraph)
                            else b.branches[0].graph
                            for b in gl2.buffers
                            if isinstance(b, (ir.InvokeSubgraph, ir.Switch))
                        ]
                        last_sg = inner_sgs[-1]
                        self.assertTrue(
                            any(
                                isinstance(b, ir.FallbackKernel)
                                and b.op_overload is aten.mul.Tensor
                                for b in last_sg.buffers
                            )
                        )

                # cond._merge_output rejects mismatched is_neg with a .resolve_conj()/.clone() hint
                # and preserves is_neg and common nonzero storage_offset on matching branches.
                from torch._higher_order_ops.cond import _merge_output

                with FakeTensorMode() as fm_m:
                    fa6 = fm_m.from_tensor(torch.arange(6.0))
                    neg_s = fa6[1:]._neg_view()
                    pln_s = fa6[1:]
                    with self.assertRaisesRegex(RuntimeError, "resolve_conj.*clone"):
                        _merge_output(neg_s, pln_s, fm_m)
                    merged = _merge_output(neg_s, fa6[1:]._neg_view(), fm_m)
                    self.assertTrue(merged.is_neg())
                    self.assertEqual(merged.storage_offset(), 1)

                # Switch.create rejects mismatched IR is_neg or is_conj across branches.
                fz = fm.from_tensor(z_in)
                sgm_conj = _unary_gm(fz, aten._conj.default)
                for name, gm_bad, fins in (
                    (
                        "neg_mismatch",
                        _hop_gm(
                            ho.cond,
                            {"t": sgm_neg, "f": _unary_gm(fnx, aten.mul.Tensor, 2.0)},
                            _cond_args,
                            [fx_p, fnx],
                            out_val=aten.mul.Tensor(fnx, 2.0),
                        ),
                        [fx_p, fnx],
                    ),
                    (
                        "conj_mismatch",
                        _hop_gm(
                            ho.cond,
                            {"t": sgm_conj, "f": _unary_gm(fz, aten.mul.Tensor, 2.0)},
                            _cond_args,
                            [fx_p, fz],
                            out_val=aten.mul.Tensor(fz, 2.0),
                        ),
                        [fx_p, fz],
                    ),
                ):
                    with (
                        self.subTest(case=name),
                        self.assertRaisesRegex(
                            LoweringException,
                            "Switch branches disagree on conj/neg bits",
                        ),
                    ):
                        _lower_only(fm, gm_bad, fins)

    def test_views_copy_input_require_strides_and_mutation_layout(self):
        t2d = torch._neg_view(torch.arange(6.0).reshape(2, 3))
        sb, tb, pv, dv, ek = (
            ir.StorageBox,
            ir.TensorBox,
            ir.PermuteView,
            ir.DtypeView,
            ir.ExternKernel,
        )
        f32, c64, i64 = torch.float32, torch.complex64, torch.int64
        with _graph_ctx(t2d) as (_, _, gl):
            dev = t2d.device

            def _add(name, dtype, size, stride, **kw):
                b = ir.InputBuffer(
                    name=name, layout=ir.FixedLayout(dev, dtype, size, stride, **kw)
                )
                gl.graph_inputs[name] = tb.create(b)
                gl.graph_inputs_original[name] = b
                return b

            rv = ir.ReinterpretView
            # Nested BaseView -> copy_input; channels-last & expanded -> require_strides.
            buf = _add("arg0_1", f32, [2, 3], [3, 1], is_neg=True)
            v2 = pv(data=pv(data=sb(buf), dims=[1, 0]), dims=[1, 0])
            b4d = _add("x4d", f32, [1, 2, 4, 4], [32, 1, 8, 2], is_neg=True)
            req_4d = ek.require_strides(tb.create(b4d), exact_strides=[32, 16, 4, 1])
            bexp = _add("xexp", f32, [4, 3], [0, 1], is_neg=True)
            self.assertEqual(list(req_4d.get_stride()), [32, 16, 4, 1])
            for name, node in (
                ("copy_input_nested", ek.copy_input(tb(v2))),
                ("require_strides_4d", req_4d),
                (
                    "require_strides_expanded",
                    ek.require_strides(tb.create(bexp), exact_strides=[3, 1]),
                ),
            ):
                with self.subTest(case=name):
                    self.assertEqual(gcn(node), (False, True))

            # DtypeView & as_strided reject dtype-changing views on conj/neg tensors
            # (matching eager) and preserve bits for same-dtype views.
            buf_cn = _add("z0", c64, [2], [1], is_conj=True, is_neg=True)
            with self.assertRaisesRegex(AssertionError, "conj/neg"):
                dv.create(buf_cn, i64)
            with self.assertRaisesRegex(AssertionError, "conj/neg"):
                dv.create(buf, torch.int32)
            with self.assertRaisesRegex(AssertionError, "conj/neg"):
                lowering.as_strided(
                    tb(dv(data=sb(buf_cn), target_dtype=i64)), [2], [1], 0
                )
            dv_same = dv.create(buf_cn, c64)
            ex = dv_same.get_layout().get_example()
            self.assertEqual(
                (_lcn(dv_same), ex.is_conj(), ex.is_neg()), ((True, True), True, True)
            )
            self.assertEqual(
                gcn(lowering.as_strided(tb.create(buf_cn), [2], [1], 0)), (True, True)
            )
            # Same-dtype MutationLayoutSHOULDREMOVE, view constructors, and NonOwningLayout.
            buf_2d = _add("z2d", c64, [2, 3], [3, 1], is_conj=True, is_neg=True)
            mut_cn = _make_mut_buf(gl, sb(buf_2d))
            self.assertEqual((_lcn(mut_cn), gcn(mut_cn)), ((True, True), (True, True)))
            t_m = ir.ir_node_to_tensor(mut_cn)
            self.assertEqual(
                (t_m.dtype, t_m.is_conj(), t_m.is_neg()), (c64, True, True)
            )
            for node_in in (sb(mut_cn), mut_cn):
                with self.subTest(wrapped=isinstance(node_in, sb)):
                    tog = ir._toggle_conj_neg(node_in, conj=True, neg=True)
                    self.assertEqual(
                        (tog.get_dtype(), list(tog.get_size()), list(tog.get_stride())),
                        (c64, [2, 3], [3, 1]),
                    )
                    self.assertEqual(gcn(tog), (False, False))

            # FlexibleLayout accepts keyword-only conj/neg, and _get_layout_conj_neg
            # safely handles NoneLayout / MultiOutputLayout buffers without raising.
            flex_n = ir.FlexibleLayout(dev, f32, [3], is_neg=True)
            self.assertEqual((flex_n.is_conj, flex_n.is_neg), (False, True))
            for name, special_layout in (
                ("none", ir.NoneLayout(device=dev)),
                ("multi", ir.MultiOutputLayout(device=dev)),
            ):
                with self.subTest(layout=name):
                    self.assertEqual(
                        gcn(ir.Buffer(name=f"sp_{name}", layout=special_layout)),
                        (False, False),
                    )

            b1x2 = _add("z1x2", c64, [1, 2], [2, 1], is_conj=True, is_neg=True)
            m1x2 = _make_mut_buf(gl, sb(b1x2))
            for name, node in (
                ("permute", pv.create(mut_cn, [1, 0])),
                ("expand", ir.ExpandView.create(mut_cn, [4, 2, 3])),
                ("view", ir.View.create(mut_cn, [6])),
                ("slice", ir.SliceView.create(mut_cn, 0, 0, 1)),
                ("squeeze", ir.SqueezeView.create(m1x2, dim=0)),
                (
                    "insignificant_strides",
                    ir.try_match_insignificant_strides(m1x2, [10, 1]),
                ),
            ):
                with self.subTest(view=name):
                    self.assertEqual(gcn(node), (True, True))
            nol = ir.NonOwningLayout(rv(data=sb(mut_cn), layout=mut_cn.get_layout()))
            self.assertEqual((nol.is_conj, nol.is_neg), (True, True))

    def test_shared_storage_constant_dedup_ir(self):
        z_in = torch.tensor([1.0 + 2.0j, 3.0 + 4.0j])
        c_cn = torch.conj(z_in)._neg_view()
        with _graph_ctx(z_in, enter_fake=False) as (_, _, gl):
            cp = gl.add_tensor_constant(z_in, "z_plain")
            cb = gl.add_tensor_constant(c_cn, "c_conj_neg")
            self.assertNotEqual(cp.get_name(), cb.get_name())
            self.assertEqual(_lcn(gl.try_get_buffer(cp.get_name())), (False, False))
            self.assertEqual(_lcn(gl.try_get_buffer(cb.get_name())), (True, True))


class TestInductorConjNeg(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    def test_conj_neg_ops_and_no_ops(self, device):
        x = torch.tensor([1.0, 2.0, 3.0], device=device)
        z_in = torch.tensor([1.0 + 2.0j, 3.0 + 4.0j], device=device)
        nx, cz = torch._neg_view(x), torch.conj(z_in)

        for name, fn, arg in (
            ("neg_mul", lambda a: a * 3, nx),
            ("double_neg_mul", lambda a: a._neg_view() * 3, nx),
            ("in_graph_neg_mul", lambda a: a._neg_view() * 3, x),
            ("conj_imag_mul", lambda z: z.conj().imag * 3.0, z_in),
            (
                "conj_neg_real_imag",
                lambda z: z.real * 3.0 + z.imag * 5.0,
                cz._neg_view(),
            ),
            (
                "non_contig_view_as_complex",
                lambda a: torch.view_as_complex(a).real * 3.0,
                torch._neg_view(torch.randn(2, 4, 2, device=device).transpose(0, 1)),
            ),
            ("neg_mul_one", lambda a: (a * 1.0) * 3.0, nx),
            ("neg_add_zero", lambda a: (a + 0.0) * 3.0, nx),
            ("neg_sub_zero", lambda a: (a - 0.0) * 3.0, nx),
            ("neg_div_one", lambda a: (a / 1.0) * 3.0, nx),
            ("neg_add_zero_and_mul", lambda a: (a + 0.0, a * 3.0), nx),
            ("conj_mul_one", lambda z: (z * 1.0).imag * 3.0, cz),
            ("conj_sub_zero", lambda z: (z - 0.0).imag * 3.0, cz),
            ("conj_div_one", lambda z: (z / 1.0).imag * 3.0, cz),
        ):
            with self.subTest(case=name):
                torch._dynamo.reset()
                self.assertEqual(
                    torch.compile(fn, backend="inductor", fullgraph=True)(arg), fn(arg)
                )

        # Training with complex _neg_view() + b under Inductor.
        a_r = torch.tensor([1.0 + 2.0j, 3.0 + 4.0j], device=device, requires_grad=True)
        b_r = torch.tensor([5.0 + 6.0j, 7.0 + 8.0j], device=device, requires_grad=True)
        (a_r._neg_view() + b_r).abs().sum().backward()
        a_c, b_c = (t.detach().clone().requires_grad_(True) for t in (a_r, b_r))
        torch._dynamo.reset()
        out_c = torch.compile(
            lambda u, v: u._neg_view() + v, backend="inductor", fullgraph=True
        )(a_c, b_c)
        out_c.abs().sum().backward()
        self.assertEqual(out_c, a_r._neg_view() + b_r)
        self.assertEqual((a_c.grad, b_c.grad), (a_r.grad, b_r.grad))

        # Direct FX lowering: expanded resolve_neg / resolve_conj & lift_fresh_copy.
        for name, op, real_x in (
            ("resolve_neg_expanded", aten.resolve_neg.default, nx.expand(4, 3)),
            ("resolve_conj_expanded", aten.resolve_conj.default, cz.expand(4, 2)),
            ("lift_fresh_copy_neg", aten.lift_fresh_copy.default, nx),
        ):
            with self.subTest(case=name):
                ref = op(real_x)
                with FakeTensorMode() as fm:
                    fx_x = fm.from_tensor(real_x)
                    compiled = compile_fx_inner(_unary_gm(fx_x, op), [fx_x])
                out = compiled([real_x])[0]
                self.assertEqual((out, out.stride()), (ref, ref.stride()))

        # joint_graph.remove_no_ops & constant_fold_uniform_value preserve bits.
        for vop, base_t, op, s, imag in (
            (aten._neg_view.default, x, aten.mul.Tensor, 1.0, False),
            (aten._neg_view.default, x, aten.add.Tensor, 0.0, False),
            (aten._neg_view.default, x, aten.sub.Tensor, 0.0, False),
            (aten._neg_view.default, x, aten.div.Tensor, 1.0, False),
            (aten._conj.default, z_in, aten.mul.Tensor, 1.0, True),
            (aten._conj.default, z_in, aten.sub.Tensor, 0.0, True),
            (aten._conj.default, z_in, aten.div.Tensor, 1.0, True),
        ):
            with self.subTest(vop=str(vop), op=str(op)):
                with FakeTensorMode() as fm:
                    fx_t = fm.from_tensor(base_t)
                    g = Graph()
                    p = g.placeholder("t")
                    p.meta["val"] = fx_t
                    v = g.call_function(vop, (p,))
                    v.meta["val"] = vop(fx_t)
                    cur = g.call_function(op, (v, s))
                    cur.meta["val"] = op(v.meta["val"], s)
                    if imag:
                        cur = g.call_function(aten.imag.default, (cur,))
                        cur.meta["val"] = aten.imag.default(cur.args[0].meta["val"])
                    n2 = g.call_function(aten.mul.Tensor, (cur, 3.0))
                    n2.meta["val"] = aten.mul.Tensor(cur.meta["val"], 3.0)
                    g.output((n2,))
                    gm = GraphModule({}, g)
                    constant_fold_uniform_value(gm)
                    self.assertEqual(
                        (v.meta["val"].is_conj(), v.meta["val"].is_neg()),
                        (imag, not imag),
                    )
                    _, compiled = _lower_and_compile(fm, gm, [fx_t])
                mid = op(vop(base_t), s)
                self.assertEqual(
                    compiled([base_t])[0], (mid.imag if imag else mid) * 3.0
                )

        # End-to-end Switch with matching is_neg=True branches and stale outer FX meta
        # must still produce the negated value for downstream consumers.
        pred_t = torch.tensor(True, device=device)
        with FakeTensorMode() as fm:
            fnx = fm.from_tensor(nx)
            fx_p = fm.from_tensor(pred_t)
            sgm_neg = _unary_gm(fnx, aten.alias.default)
            gm_stale = _hop_gm(
                torch.ops.higher_order.cond,
                {"t": sgm_neg, "f": sgm_neg},
                lambda g, ps: (ps[0], g.get_attr("t"), g.get_attr("f"), (ps[1],)),
                [fx_p, fnx],
                out_val=fm.from_tensor(x),
                post_mul=5.0,
            )
            _, compiled_stale = _lower_and_compile(fm, gm_stale, [fx_p, fnx])
        self.assertEqual(compiled_stale([pred_t, nx])[0], nx * 5.0)

    def test_conj_neg_buffer_reuse_numerics(self, device):
        x = torch.tensor([1.0, 2.0, 3.0], device=device)
        z_in = torch.tensor([1.0 + 2.0j, 3.0 + 4.0j], device=device)

        for name, view_fn, arg in (
            ("neg_input", lambda t: t, torch._neg_view(x)),
            ("neg_in_graph", torch._neg_view, x),
            ("conj", torch.conj, z_in),
        ):

            def _fn(t, vf=view_fn):
                z1 = vf(t * 2.0) * 5.0
                return z1 + 1.0, z1 + 2.0, vf((t + 1.0) * 2.0)

            for unaligned in (False, True):
                with (
                    self.subTest(case=name, unaligned=unaligned),
                    inductor_config.patch(assume_unaligned_fallback_output=unaligned),
                ):
                    ref = _fn(arg)
                    torch._dynamo.reset()
                    out = torch.compile(_fn, backend="inductor", fullgraph=True)(arg)
                    for r, o in zip(ref, out):
                        self.assertEqual(
                            (o, o.is_conj(), o.is_neg()),
                            (r, r.is_conj(), r.is_neg()),
                        )

    def test_shared_storage_constant_dedup_numerics(self, device):
        x_sh = torch.arange(16.0, device=device)
        a_16 = torch.ones(16, device=device)
        xn_sh = torch._neg_view(x_sh)
        z_sh = torch.tensor([1.0 + 2.0j, 3.0 + 4.0j], device=device)
        zc_sh = torch.conj(z_sh)
        az_2 = torch.tensor([10.0 + 0.0j, 20.0 + 0.0j], device=device)

        for name, inp, plain_c, view_c in (
            ("real_neg", a_16, x_sh, xn_sh),
            ("complex_conj", az_2, z_sh, zc_sh),
        ):
            with self.subTest(case=name):
                g = Graph()
                pa, gp, gv = g.placeholder("a"), g.get_attr("p"), g.get_attr("v")
                np_ = g.call_function(aten.add.Tensor, (pa, gp))
                nv_ = g.call_function(aten.add.Tensor, (pa, gv))
                g.output((np_, nv_))
                gm = GraphModule({"p": plain_c, "v": view_c}, g)
                with FakeTensorMode(allow_non_fake_inputs=True) as fm:
                    pa.meta["val"] = fm.from_tensor(inp)
                    gp.meta["val"] = fm.from_tensor(plain_c)
                    gv.meta["val"] = fm.from_tensor(view_c)
                    np_.meta["val"] = pa.meta["val"] + gp.meta["val"]
                    nv_.meta["val"] = pa.meta["val"] + gv.meta["val"]
                for o, r in zip(compile_fx_inner(gm, [inp])([inp]), gm(inp)):
                    self.assertEqual(o, r)

        class SharedStorageBuffersMod(torch.nn.Module):
            def __init__(self):
                super().__init__()
                for k, v in (("x", x_sh), ("xn", xn_sh), ("z", z_sh), ("zc", zc_sh)):
                    self.register_buffer(k, v)

            def forward(self, a, az):
                return a + self.x, a + self.xn, az + self.z, az + self.zc

        mod = SharedStorageBuffersMod().eval()
        ref = mod(a_16, az_2)
        for freezing in (False, True):
            with (
                self.subTest(freezing=freezing),
                torch.no_grad(),
                inductor_config.patch(freezing=freezing),
            ):
                torch._dynamo.reset()
                out = torch.compile(mod, backend="inductor", fullgraph=True)(a_16, az_2)
                for o, r in zip(out, ref):
                    self.assertEqual(o, r)


instantiate_device_type_tests(TestInductorConjNeg, globals(), allow_xpu=True)


if __name__ == "__main__":
    run_tests()
