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
from torch._inductor.exc import LoweringException
from torch._inductor.fx_passes.joint_graph import constant_fold_uniform_value
from torch._inductor.graph import GraphLowering
from torch._inductor.test_case import run_tests, TestCase
from torch._inductor.virtualized import V
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx import Graph, GraphModule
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


def _lower_and_compile(fm: FakeTensorMode, gm: GraphModule, fake_inputs: list):
    gl = GraphLowering(gm, example_inputs=fake_inputs)
    with (
        V.set_debug_handler(DebugContext()),
        V.set_fake_mode(fm),
        V.set_graph_handler(gl),
    ):
        gl.run(*fake_inputs)
        return gl, gl.compile_to_module().call


class TestInductorConjNeg(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_inductor_conj_neg_ops_and_no_ops(self):
        torch.manual_seed(0)
        x = torch.tensor([1.0, 2.0, 3.0])
        z_in = torch.tensor([1.0 + 2.0j, 3.0 + 4.0j])
        nx, cz = torch._neg_view(x), torch.conj(z_in)

        # Top-level backend="inductor": neg, double-neg, conj+neg,
        # non-contiguous view_as_complex, and arithmetic no-ops.
        for fn, arg in (
            (lambda a: a * 3, nx),
            (lambda a: a._neg_view() * 3, nx),
            (lambda z: z.real * 3.0 + z.imag * 5.0, cz._neg_view()),
            (
                lambda a: torch.view_as_complex(a).real * 3.0,
                torch._neg_view(torch.randn(2, 4, 2).transpose(0, 1)),
            ),
            (lambda a: (a * 1.0) * 3.0, nx),
            (lambda a: (a + 0.0) * 3.0, nx),
            (lambda a: (a - 0.0) * 3.0, nx),
            (lambda a: (a / 1.0) * 3.0, nx),
            (lambda a: (a + 0.0, a * 3.0), nx),
            (lambda z: (z * 1.0).imag * 3.0, cz),
            (lambda z: (z - 0.0).imag * 3.0, cz),
            (lambda z: (z / 1.0).imag * 3.0, cz),
        ):
            torch._dynamo.reset()
            self.assertEqual(
                torch.compile(fn, backend="inductor", fullgraph=True)(arg), fn(arg)
            )

        # Training with complex _neg_view() + b under Inductor.
        a_r = torch.tensor([1.0 + 2.0j, 3.0 + 4.0j], requires_grad=True)
        b_r = torch.tensor([5.0 + 6.0j, 7.0 + 8.0j], requires_grad=True)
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
        for op, real_x in (
            (aten.resolve_neg.default, nx.expand(4, 3)),
            (aten.resolve_conj.default, cz.expand(4, 2)),
            (aten.lift_fresh_copy.default, nx),
        ):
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
                    (v.meta["val"].is_conj(), v.meta["val"].is_neg()), (imag, not imag)
                )
                _, compiled = _lower_and_compile(fm, gm, [fx_t])
            mid = op(vop(base_t), s)
            self.assertEqual(compiled([base_t])[0], (mid.imag if imag else mid) * 3.0)

        # Uniform is_neg constant must not be constant-folded (would drop is_neg).
        c_plain = torch.ones(1)
        c_neg = torch._neg_view(torch.ones(1))
        for tensor_c, expect_folded in ((c_plain, True), (c_neg, False)):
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
            has_alias = any(n.target is aten.alias.default for n in gm_cf.graph.nodes)
            self.assertEqual((has_full, has_alias), (expect_folded, not expect_folded))

        # lift_fresh_copy & view_as_complex keep their upstream non-fallback path
        # for plain complex/real inputs, falling back only for conj/neg inputs.
        with FakeTensorMode() as fm:
            for op, tensor_in, expect_fallback in (
                (aten.lift_fresh_copy.default, z_in, False),
                (aten.lift_fresh_copy.default, nx, True),
                (aten.lift_fresh_copy.default, cz, True),
                (aten.view_as_complex.default, torch.randn(2, 2), False),
                (
                    aten.view_as_complex.default,
                    torch._neg_view(torch.randn(2, 2)),
                    True,
                ),
            ):
                ft_in = fm.from_tensor(tensor_in)
                g_fb = Graph()
                p_fb = g_fb.placeholder("x")
                p_fb.meta["val"] = ft_in
                n_fb = g_fb.call_function(op, (p_fb,))
                n_fb.meta["val"] = op(ft_in)
                with mock.patch.object(
                    lowering, "_warn_complex_not_supported"
                ) as mock_warn:
                    self.assertEqual(
                        lowering.fallback_node_due_to_unsupported_type(n_fb),
                        expect_fallback,
                    )
                    if not expect_fallback:
                        mock_warn.assert_not_called()

    def test_conj_neg_buffer_reuse_and_unaligned_propagation(self):
        x = torch.tensor([1.0, 2.0, 3.0])
        z_in = torch.tensor([1.0 + 2.0j, 3.0 + 4.0j])

        for view_fn, arg in ((torch._neg_view, x), (torch.conj, z_in)):

            def _fn(t, vf=view_fn):
                z1 = vf(t * 2.0) * 5.0
                return z1 + 1.0, z1 + 2.0, vf((t + 1.0) * 2.0)

            for unaligned in (False, True):
                with inductor_config.patch(assume_unaligned_fallback_output=unaligned):
                    ref = _fn(arg)
                    torch._dynamo.reset()
                    out = torch.compile(_fn, backend="inductor", fullgraph=True)(arg)
                    for r, o in zip(ref, out):
                        self.assertEqual(
                            (o, o.is_conj(), o.is_neg()),
                            (r, r.is_conj(), r.is_neg()),
                        )

        with _graph_ctx(x) as (fm, ft, gl):
            gl.init_wrapper_code()
            dev, fl = torch.device("cpu"), ir.FixedLayout
            don_n = ir.DonatedBuffer(
                name="p1", layout=fl(dev, torch.float32, [3], [1], is_neg=True)
            )
            don_c = ir.DonatedBuffer(
                name="p2", layout=fl(dev, torch.complex64, [3], [1], is_conj=True)
            )
            pln_f = ir.InputBuffer(name="pf", layout=fl(dev, torch.float32, [3], [1]))
            pln_c = ir.InputBuffer(name="pc", layout=fl(dev, torch.complex64, [3], [1]))
            for don, pln in ((don_n, pln_f), (don_c, pln_c)):
                self.assertFalse(can_match_buffer_size(don, pln))
                self.assertFalse(gl.wrapper_code.can_reuse(don, pln))
            with self.assertRaisesRegex(AssertionError, "conj/neg"):
                gl.wrapper_code.make_buffer_reuse(don_n, pln_f, True)
            array_ref_wrapper = CppWrapperCpuArrayRef()
            with self.assertRaisesRegex(AssertionError, "conj/neg"):
                array_ref_wrapper.make_buffer_reuse(don_c, pln_c, True)

            # InvokeSubgraph.create & Switch.create propagate is_neg and unaligned_buffers.
            with inductor_config.patch(assume_unaligned_fallback_output=True):
                sgm = _unary_gm(ft, aten._neg_view.default)
                out_meta = aten._neg_view.default(ft)
                fx_p = fm.from_tensor(torch.tensor(True))

                def _hop_gm(hop, mods, make_args, fake_ins, out_val=out_meta):
                    g = Graph()
                    ps = [g.placeholder(f"p{i}") for i in range(len(fake_ins))]
                    for p, fv in zip(ps, fake_ins):
                        p.meta["val"] = fv
                    h = g.call_function(hop, make_args(g, ps))
                    h.meta["val"] = (out_val,)
                    gi = g.call_function(operator.getitem, (h, 0))
                    gi.meta["val"] = out_val
                    g.output((gi,))
                    return GraphModule(mods, g)

                ho = torch.ops.higher_order
                gm_inv = _hop_gm(
                    ho.invoke_subgraph,
                    {"sg": sgm},
                    lambda g, ps: (g.get_attr("sg"), "sg_neg", ps[0]),
                    [ft],
                )

                def _cond_args(g, ps):
                    return (ps[0], g.get_attr("t"), g.get_attr("f"), (ps[1],))

                gm_cond = _hop_gm(ho.cond, {"t": sgm, "f": sgm}, _cond_args, [fx_p, ft])
                for gm_h, fins in ((gm_inv, [ft]), (gm_cond, [fx_p, ft])):
                    gl_h, _ = _lower_and_compile(fm, gm_h, fins)
                    out_h = gl_h.graph_outputs[0]
                    self.assertEqual(gcn(out_h), (False, True))
                    self.assertIn(out_h.get_name(), gl_h.unaligned_buffers)

                # Switch.create rejects mismatched is_neg or is_conj across branches.
                fz = fm.from_tensor(z_in)
                sgm_conj = _unary_gm(fz, aten._conj.default)
                for gm_bad, fins in (
                    (
                        _hop_gm(
                            ho.cond,
                            {"t": sgm, "f": _unary_gm(ft, aten.mul.Tensor, 2.0)},
                            _cond_args,
                            [fx_p, ft],
                            out_val=aten.mul.Tensor(ft, 2.0),
                        ),
                        [fx_p, ft],
                    ),
                    (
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
                    with self.assertRaisesRegex(
                        LoweringException, "Switch branches disagree on conj/neg bits"
                    ):
                        _lower_and_compile(fm, gm_bad, fins)

    def test_conj_neg_views_copy_input_require_strides_and_mutation_layout(self):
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
            dev = torch.device("cpu")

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
            for node in (
                ek.copy_input(tb(v2)),
                req_4d,
                ek.require_strides(tb.create(bexp), exact_strides=[3, 1]),
            ):
                self.assertEqual(gcn(node), (False, True))

            # DtypeView & as_strided conj clearing (never resurrect cleared is_conj).
            buf_cn = _add("z0", c64, [2], [1], is_conj=True, is_neg=True)
            dv_real = dv.create(buf_cn, i64)
            ex = dv_real.get_layout().get_example()
            self.assertEqual(
                (_lcn(dv_real), ex.is_conj(), ex.is_neg()), ((False, True), False, True)
            )
            self.assertEqual(
                gcn(lowering.as_strided(tb.create(buf_cn), [2], [1], 0)), (True, True)
            )
            dv_back = dv.create(dv_real, c64)
            self.assertEqual(
                gcn(lowering.as_strided(tb(dv_back), [2], [1], 0)), (False, True)
            )

            # Nested DtypeView over PermuteView / ReinterpretView.
            buf_2d = _add("z2d", c64, [2, 3], [3, 1], is_conj=True, is_neg=True)
            pv_cn = pv(data=sb(buf_2d), dims=[1, 0])
            dv_n = dv.create(pv_cn, i64)
            rv_n, cp_n = ek.convert_to_reinterpret_view(dv_n), ek.copy_input(tb(dv_n))
            t_n = ir.ir_node_to_tensor(dv_n)
            self.assertEqual((rv_n.get_dtype(), _lcn(rv_n)), (i64, (False, True)))
            self.assertEqual((cp_n.get_dtype(), gcn(cp_n)), (i64, (False, True)))
            self.assertEqual(
                (t_n.dtype, t_n.is_conj(), t_n.is_neg()), (i64, False, True)
            )
            dv_nb = dv.create(dv_n, c64)
            rv_cn = ek.convert_to_reinterpret_view(pv_cn)
            for node in (
                dv_n,
                dv_nb,
                lowering.as_strided(tb(dv_nb), [3, 2], [1, 3], 0),
                dv.create(pv(data=rv_cn, dims=[1, 0]), i64),
            ):
                self.assertEqual(gcn(node), (False, True))

            # MutationLayoutSHOULDREMOVE over non-complex DtypeView & complex conj/neg.
            mut = _make_mut_buf(gl, dv_real)
            self.assertEqual((_lcn(mut), gcn(mut)), ((False, True), (False, True)))
            rv_mp = ek.convert_to_reinterpret_view(pv(data=sb(mut), dims=[0]))
            t_m = ir.ir_node_to_tensor(mut)
            self.assertEqual((rv_mp.get_dtype(), _lcn(rv_mp)), (i64, (False, True)))
            self.assertEqual(
                (t_m.dtype, t_m.is_conj(), t_m.is_neg()), (i64, False, True)
            )
            for node_in in (sb(mut), mut):
                tog = ir._toggle_conj_neg(node_in, neg=True)
                self.assertEqual(
                    (tog.get_dtype(), list(tog.get_size()), list(tog.get_stride())),
                    (i64, [2], [1]),
                )
                self.assertEqual(gcn(tog), (False, False))
            for node in (
                dv(data=sb(mut), target_dtype=c64),
                dv.create(mut, c64),
                rv(data=sb(buf_cn), layout=ir.MutationLayoutSHOULDREMOVE(dv_real)),
            ):
                self.assertEqual(gcn(node), (False, True))

            mut_cn = _make_mut_buf(gl, sb(buf_2d))
            self.assertEqual(_lcn(mut_cn), (True, True))
            rv_p = pv.create(mut_cn, [1, 0])
            b1x2 = _add("z1x2", c64, [1, 2], [2, 1], is_conj=True, is_neg=True)
            m1x2 = _make_mut_buf(gl, sb(b1x2))
            for node, exp in (
                (rv_p, (True, True)),
                (dv.create(pv(data=rv_p, dims=[1, 0]), i64), (False, True)),
                (ir.ExpandView.create(mut_cn, [4, 2, 3]), (True, True)),
                (ir.View.create(mut_cn, [6]), (True, True)),
                (ir.SliceView.create(mut_cn, 0, 0, 1), (True, True)),
                (dv.create(mut_cn, i64), (False, True)),
                (ir.SqueezeView.create(m1x2, dim=0), (True, True)),
                (ir.try_match_insignificant_strides(m1x2, [10, 1]), (True, True)),
            ):
                self.assertEqual(gcn(node), exp)
            nol = ir.NonOwningLayout(rv(data=sb(mut_cn), layout=mut_cn.get_layout()))
            self.assertEqual((nol.is_conj, nol.is_neg), (True, True))

    def test_shared_storage_constant_dedup(self):
        z_in = torch.tensor([1.0 + 2.0j, 3.0 + 4.0j])
        c_cn = torch.conj(z_in)._neg_view()
        with _graph_ctx(z_in, enter_fake=False) as (_, _, gl):
            cp = gl.add_tensor_constant(z_in, "z_plain")
            cb = gl.add_tensor_constant(c_cn, "c_conj_neg")
            self.assertNotEqual(cp.get_name(), cb.get_name())
            self.assertEqual(_lcn(gl.try_get_buffer(cp.get_name())), (False, False))
            self.assertEqual(_lcn(gl.try_get_buffer(cb.get_name())), (True, True))

        x_sh, a_16 = torch.arange(16.0), torch.ones(16)
        xn_sh = torch._neg_view(x_sh)
        z_sh = torch.tensor([1.0 + 2.0j, 3.0 + 4.0j])
        zc_sh = torch.conj(z_sh)
        az_2 = torch.tensor([10.0 + 0.0j, 20.0 + 0.0j])

        for inp, plain_c, view_c in ((a_16, x_sh, xn_sh), (az_2, z_sh, zc_sh)):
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
            with torch.no_grad(), inductor_config.patch(freezing=freezing):
                torch._dynamo.reset()
                out = torch.compile(mod, backend="inductor", fullgraph=True)(a_16, az_2)
                for o, r in zip(out, ref):
                    self.assertEqual(o, r)


if __name__ == "__main__":
    run_tests()
