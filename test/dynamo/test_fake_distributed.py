# Owner(s): ["module: dynamo"]
from unittest import skipIf

import torch
import torch.distributed as dist
from torch._dynamo.test_case import TestCase as DynamoTestCase
from torch._dynamo.testing import (
    AotEagerAndRecordGraphs,
    EagerAndRecordGraphs,
    normalize_gm,
)
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
)


if dist.is_available():
    from torch.distributed._functional_collectives import (
        all_gather_single,
        all_to_all_single_autograd,
        wait_tensor,
    )
    from torch.distributed.device_mesh import init_device_mesh


def normalize_graph(gm):
    return normalize_gm(gm.print_readable(print_output=False))


@skipIf(not dist.is_available(), "requires distributed")
class TestFakeDistributed(DynamoTestCase):
    hw_classification = HardwareClassification.GENERIC

    def setUp(self):
        super().setUp()
        # Use FakeProcessGroup to run tests on a single process
        dist.init_process_group(backend="fake", rank=0, world_size=2)
        self.local_rank = 0
        self.world_size = 2

    def tearDown(self):
        super().tearDown()
        dist.destroy_process_group()

    def test_all_to_all_single_autograd(self):
        backend = AotEagerAndRecordGraphs()

        @torch.compile(fullgraph=True, backend=backend)
        def fn(x):
            return all_to_all_single_autograd(
                x,
                None,  # Will use equal splits
                None,  # Will use equal splits
                group=dist.group.WORLD,
            )

        # Test backed shapes
        x = torch.randn(8, 8, requires_grad=True)
        torch._dynamo.mark_dynamic(x, 0)
        torch._dynamo.mark_dynamic(x, 1)
        wait_tensor(fn(x))
        self.assertEqual(len(backend.fw_graphs), 1)
        self.assertEqual(len(backend.bw_graphs), 1)
        self.assertExpectedInline(
            normalize_graph(backend.fw_graphs[0]),
            """\
class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[s77, s27]", primals_2: "Sym(s77)", primals_3: "Sym(s27)"):
        floordiv: "Sym((s77//2))" = primals_2 // 2

        all_to_all_single: "f32[2*((s77//2)), s27]" = torch.ops._c10d_functional.all_to_all_single.default(primals_1, [floordiv, floordiv], [floordiv, floordiv], '0');  primals_1 = None

        wait_tensor: "f32[2*((s77//2)), s27]" = torch.ops._c10d_functional.wait_tensor.default(all_to_all_single);  all_to_all_single = None
        return (wait_tensor, primals_2, primals_3, floordiv)
""",
        )
        self.assertExpectedInline(
            normalize_graph(backend.bw_graphs[0]),
            """\
class GraphModule(torch.nn.Module):
    def forward(self, primals_2: "Sym(s77)", primals_3: "Sym(s27)", floordiv: "Sym((s77//2))", tangents_1: "f32[2*((s77//2)), s27]"):
        all_to_all_single_1: "f32[2*((s77//2)), s27]" = torch.ops._c10d_functional.all_to_all_single.default(tangents_1, [floordiv, floordiv], [floordiv, floordiv], '0');  tangents_1 = floordiv = None
        wait_tensor_1: "f32[2*((s77//2)), s27]" = torch.ops._c10d_functional.wait_tensor.default(all_to_all_single_1);  all_to_all_single_1 = None
        return (wait_tensor_1, None, None)
""",
        )

        backend.fw_graphs.clear()
        backend.bw_graphs.clear()

        # Test unbacked shapes
        x = torch.randn(8, 8, 8, requires_grad=True)
        torch._dynamo.decorators.mark_unbacked(x, 0)
        torch._dynamo.decorators.mark_unbacked(x, 1)
        torch._dynamo.decorators.mark_unbacked(x, 2)
        wait_tensor(fn(x))
        self.assertEqual(len(backend.fw_graphs), 1)
        self.assertEqual(len(backend.bw_graphs), 1)
        self.assertExpectedInline(
            normalize_graph(backend.fw_graphs[0]),
            """\
class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[u0, u1, u2]", primals_2: "Sym(u0)", primals_3: "Sym(u1)", primals_4: "Sym(u2)"):
        ge: "Sym(u0 >= 0)" = primals_2 >= 0
        _assert_scalar = torch.ops.aten._assert_scalar.default(ge, "Runtime assertion failed for expression u0 >= 0 on node 'ge'");  ge = _assert_scalar = None
        ge_1: "Sym(u1 >= 0)" = primals_3 >= 0
        _assert_scalar_1 = torch.ops.aten._assert_scalar.default(ge_1, "Runtime assertion failed for expression u1 >= 0 on node 'ge_1'");  ge_1 = _assert_scalar_1 = None
        ge_2: "Sym(u2 >= 0)" = primals_4 >= 0
        _assert_scalar_2 = torch.ops.aten._assert_scalar.default(ge_2, "Runtime assertion failed for expression u2 >= 0 on node 'ge_2'");  ge_2 = _assert_scalar_2 = None
        floordiv: "Sym((u0//2))" = primals_2 // 2

        all_to_all_single: "f32[2*((u0//2)), u1, u2]" = torch.ops._c10d_functional.all_to_all_single.default(primals_1, [floordiv, floordiv], [floordiv, floordiv], '0');  primals_1 = None

        wait_tensor: "f32[2*((u0//2)), u1, u2]" = torch.ops._c10d_functional.wait_tensor.default(all_to_all_single);  all_to_all_single = None
        return (wait_tensor, primals_2, primals_3, primals_4, floordiv)
""",
        )
        self.assertExpectedInline(
            normalize_graph(backend.bw_graphs[0]),
            """\
class GraphModule(torch.nn.Module):
    def forward(self, primals_2: "Sym(u0)", primals_3: "Sym(u1)", primals_4: "Sym(u2)", floordiv: "Sym((u0//2))", tangents_1: "f32[2*((u0//2)), u1, u2]"):
        all_to_all_single_1: "f32[2*((u0//2)), u1, u2]" = torch.ops._c10d_functional.all_to_all_single.default(tangents_1, [floordiv, floordiv], [floordiv, floordiv], '0');  tangents_1 = floordiv = None
        wait_tensor_1: "f32[2*((u0//2)), u1, u2]" = torch.ops._c10d_functional.wait_tensor.default(all_to_all_single_1);  all_to_all_single_1 = None
        return (wait_tensor_1, None, None, None)
""",
        )

    def test_all_gather_tensor_gather_dim_0(self):
        """all_gather_single with gather_dim=0 (no _maybe_view_chunk_cat call)."""

        @torch.compile(fullgraph=True, backend="eager")
        def fn(x):
            return all_gather_single(x, gather_dim=0, group=dist.group.WORLD)

        x = torch.randn(4, 4)
        result = fn(x)
        expected = all_gather_single(x, gather_dim=0, group=dist.group.WORLD)
        self.assertEqual(result, expected)

    def test_all_gather_tensor_gather_dim_1_view_path(self):
        """all_gather_single with gather_dim=1 triggers _maybe_view_chunk_cat view path.

        Shape [2, 4] with world_size=2: dim 0 == group_size and no dims between
        0 and gather_dim, so the view optimization applies.
        """

        @torch.compile(fullgraph=True, backend="eager")
        def fn(x):
            return all_gather_single(x, gather_dim=1, group=dist.group.WORLD)

        x = torch.randn(1, 4)
        result = fn(x)
        expected = all_gather_single(x, gather_dim=1, group=dist.group.WORLD)
        self.assertEqual(result, expected)

    def test_all_gather_tensor_gather_dim_2_chunk_cat_path(self):
        """all_gather_single with gather_dim=2 triggers _maybe_view_chunk_cat chunk+cat path.

        Shape [2, 3, 4] with world_size=2: dims between 0 and gather_dim=2
        include dim 1 with size 3 (not 1), so the chunk+cat fallback is used.
        """

        @torch.compile(fullgraph=True, backend="eager")
        def fn(x):
            return all_gather_single(x, gather_dim=2, group=dist.group.WORLD)

        x = torch.randn(1, 3, 4)
        result = fn(x)
        expected = all_gather_single(x, gather_dim=2, group=dist.group.WORLD)
        self.assertEqual(result, expected)

    def test_all_gather_tensor_gather_dim_negative_view_path(self):
        """gather_dim=-1 on a 2D input must match gather_dim=1 (view path)."""

        @torch.compile(fullgraph=True, backend="eager")
        def fn(x):
            return all_gather_single(x, gather_dim=-1, group=dist.group.WORLD)

        x = torch.randn(1, 4)
        result = fn(x)
        expected = all_gather_single(x, gather_dim=1, group=dist.group.WORLD)
        self.assertEqual(result, expected)

    def test_all_gather_tensor_gather_dim_negative_chunk_cat_path(self):
        """gather_dim=-1 on a 3D input must match gather_dim=2 (chunk+cat path)."""

        @torch.compile(fullgraph=True, backend="eager")
        def fn(x):
            return all_gather_single(x, gather_dim=-1, group=dist.group.WORLD)

        x = torch.randn(1, 3, 4)
        result = fn(x)
        expected = all_gather_single(x, gather_dim=2, group=dist.group.WORLD)
        self.assertEqual(result, expected)

    def test_device_mesh_get_local_rank(self):
        device_mesh = init_device_mesh(
            device_type="cpu",
            mesh_shape=(self.world_size,),
            mesh_dim_names=("dp",),  # data parallel dimension
        )

        @torch.compile(backend="eager", fullgraph=True)
        def fn(x):
            local_rank = device_mesh.get_local_rank()
            global_rank = device_mesh.get_rank()
            if "dp" not in device_mesh.mesh_dim_names:
                x = x * 2
            return x + local_rank + global_rank

        x = torch.ones(10)
        res = fn(x)
        self.assertEqual(res, x)

    def test_device_mesh_flatten(self):
        device_mesh = init_device_mesh(
            device_type="cpu",
            mesh_shape=(
                1,
                self.world_size,
            ),
            mesh_dim_names=("dp", "tp"),
        )
        self.assertEqual(device_mesh.get_coordinate(), [0, 0])

        @torch.compile(backend="eager", fullgraph=True)
        def fn(x):
            dm = device_mesh._flatten()
            return x + 1, dm.get_coordinate()

        x = torch.ones(10)
        res = fn(x)
        self.assertEqual(res, (x + 1, [0]))

    def test_device_mesh_init_skip_after_graph_break(self):
        device_mesh = init_device_mesh(
            device_type="cpu",
            mesh_shape=(1, self.world_size),
            mesh_dim_names=("dp", "tp"),
        )

        @torch.compile(backend="eager")
        def fn(x):
            # Graph break so the subsequent DeviceMesh construction happens
            # at runtime, where eval_frame intercepts DeviceMesh.__init__
            # as a top-level frame.
            torch._dynamo.graph_break()
            layout = device_mesh._get_slice_mesh_layout(("tp",))
            sub = device_mesh._create_sub_mesh(layout, ("tp",))
            return x + sub.size()

        x = torch.ones(10)
        res = fn(x)
        self.assertEqual(res, x + self.world_size)


instantiate_parametrized_tests(TestFakeDistributed)


@skipIf(not dist.is_available(), "requires distributed")
class TestFakeDistributedP2P(DynamoTestCase):
    hw_classification = HardwareClassification.GENERIC

    def setUp(self):
        super().setUp()
        dist.init_process_group(backend="fake", rank=0, world_size=2)

    def tearDown(self):
        dist.destroy_process_group()

    @torch._dynamo.config.patch(enable_p2p_compilation=True)
    def test_compiled_isend_graph(self):
        backend = EagerAndRecordGraphs()

        @torch.compile(fullgraph=True, backend=backend)
        def fn(tensor):
            req = dist.isend(tensor, 1)
            req.wait()

        tensor = torch.ones(10)
        fn(tensor)
        self.assertEqual(len(backend.graphs), 1)
        self.assertExpectedInline(
            normalize_graph(backend.graphs[0]),
            """\
class GraphModule(torch.nn.Module):
    def forward(self, L_tensor_: "f32[10]"):
        l_tensor_ = L_tensor_

        isend: "f32[0]" = torch.ops._c10d_functional.isend(l_tensor_, 1, 0, '0');  l_tensor_ = None

        wait_tensor: "f32[0]" = torch.distributed.functional_collectives.wait_tensor(isend);  isend = wait_tensor = None
        return ()
""",
        )

    @torch._dynamo.config.patch(enable_p2p_compilation=True)
    def test_compiled_fire_and_forget_isend_graph(self):
        backend = EagerAndRecordGraphs()

        @torch.compile(fullgraph=True, backend=backend)
        def fn(tensor):
            dist.isend(tensor, 1)
            return tensor

        tensor = torch.ones(4)
        fn(tensor)
        self.assertEqual(len(backend.graphs), 1)
        self.assertExpectedInline(
            normalize_graph(backend.graphs[0]),
            """\
class GraphModule(torch.nn.Module):
    def forward(self, L_tensor_: "f32[4]"):
        l_tensor_ = L_tensor_

        isend: "f32[0]" = torch.ops._c10d_functional.isend(l_tensor_, 1, 0, '0');  isend = None
        return (l_tensor_,)
""",
        )

    @torch._dynamo.config.patch(enable_p2p_compilation=True)
    def test_compiled_irecv_graph(self):
        backend = EagerAndRecordGraphs()

        @torch.compile(fullgraph=True, backend=backend)
        def fn(tensor):
            req = dist.irecv(tensor, 1)
            req.wait()

        tensor = torch.zeros(10)
        fn(tensor)
        self.assertEqual(len(backend.graphs), 1)
        self.assertExpectedInline(
            normalize_graph(backend.graphs[0]),
            """\
class GraphModule(torch.nn.Module):
    def forward(self, L_tensor_: "f32[10]"):
        l_tensor_ = L_tensor_

        irecv: "f32[10]" = torch.ops._c10d_functional.irecv(l_tensor_, 1, 0, '0');  l_tensor_ = None

        wait_tensor: "f32[10]" = torch.ops._c10d_functional.wait_tensor(irecv);  irecv = None

        wait_tensor_1: "f32[10]" = torch.distributed.functional_collectives.wait_tensor(wait_tensor);  wait_tensor = wait_tensor_1 = None
        return ()
""",
        )

    @torch._dynamo.config.patch(enable_p2p_compilation=True)
    def test_compiled_batch_isend_irecv_mixed_graph(self):
        backend = EagerAndRecordGraphs()

        @torch.compile(fullgraph=True, backend=backend)
        def fn(send_tensor, recv_tensor):
            ops = [
                dist.P2POp(dist.isend, send_tensor, 1),
                dist.P2POp(dist.irecv, recv_tensor, 1),
            ]
            work = dist.batch_isend_irecv(ops)
            for w in work:
                w.wait()

        send_tensor = torch.ones(10)
        recv_tensor = torch.zeros(10)
        fn(send_tensor, recv_tensor)
        self.assertEqual(len(backend.graphs), 1)
        self.assertExpectedInline(
            normalize_graph(backend.graphs[0]),
            """\
class GraphModule(torch.nn.Module):
    def forward(self, L_recv_tensor_: "f32[10]", L_send_tensor_: "f32[10]"):
        l_recv_tensor_ = L_recv_tensor_
        l_send_tensor_ = L_send_tensor_

        batch_p2p_ops = torch.ops._c10d_functional.batch_p2p_ops(['isend', 'irecv'], [1, 1], [0, 0], [l_send_tensor_, l_recv_tensor_], '0');  l_send_tensor_ = l_recv_tensor_ = None
        getitem: "f32[0]" = batch_p2p_ops[0]
        getitem_1: "f32[10]" = batch_p2p_ops[1];  batch_p2p_ops = None

        wait_tensors_default = torch.ops._c10d_functional.wait_tensors.default([getitem, getitem_1]);  getitem = getitem_1 = wait_tensors_default = None
        return ()
""",
        )

    @torch._dynamo.config.patch(enable_p2p_compilation=True)
    def test_compiled_batch_isend_irecv_waits_clear_work_registry(self):
        @torch.compile(fullgraph=True, backend="eager")
        def fn(send0, recv0, send1, recv1):
            work = dist.batch_isend_irecv(
                [
                    dist.P2POp(dist.isend, send0, 1),
                    dist.P2POp(dist.irecv, recv0, 1),
                    dist.P2POp(dist.isend, send1, 1),
                    dist.P2POp(dist.irecv, recv1, 1),
                ]
            )
            for w in work:
                w.wait()

        fn(torch.ones(4), torch.zeros(4), torch.ones(4), torch.zeros(4))
        self.assertEqual(torch._C._distributed_c10d._get_work_registry_size(), 0)

    @torch._dynamo.config.patch(enable_p2p_compilation=True)
    def test_compiled_batch_isend_irecv_preserves_separate_waits(self):
        backend = EagerAndRecordGraphs()

        @torch.compile(fullgraph=True, backend=backend)
        def fn(send_tensor, recv_tensor):
            work = dist.batch_isend_irecv(
                [
                    dist.P2POp(dist.isend, send_tensor, 1),
                    dist.P2POp(dist.irecv, recv_tensor, 1),
                ]
            )
            work[0].wait()
            send_tensor.add_(1)
            work[1].wait()
            return send_tensor

        fn(torch.ones(4), torch.zeros(4))
        self.assertEqual(len(backend.graphs), 1)
        graph = normalize_graph(backend.graphs[0])
        self.assertNotIn("wait_tensors", graph)
        self.assertEqual(graph.count("functional_collectives.wait_tensor("), 2)
        self.assertEqual(torch._C._distributed_c10d._get_work_registry_size(), 0)

    @torch._dynamo.config.patch(enable_p2p_compilation=True)
    def test_compiled_p2p_interleave_graph(self):
        backend = EagerAndRecordGraphs()
        nxt, prv = 1, 1  # rank=0 in world_size=2

        @torch.compile(fullgraph=True, backend=backend)
        def fn(x0, x1, y0, y1):
            work = dist.batch_isend_irecv(
                [
                    dist.P2POp(dist.isend, x0, nxt),
                    dist.P2POp(dist.irecv, y0, prv),
                ]
            )
            t0 = x0 * 2 + 1
            for w in work:
                w.wait()
            a = y0 + t0
            work = dist.batch_isend_irecv(
                [
                    dist.P2POp(dist.isend, a, nxt),
                    dist.P2POp(dist.irecv, y1, prv),
                ]
            )
            t1 = a * 1.000244140625
            for w in work:
                w.wait()
            return y1 + t1

        M, N = 64, 64
        x0 = torch.ones(M, N)
        x1 = torch.ones(M, N)
        y0 = torch.zeros(M, N)
        y1 = torch.zeros(M, N)
        fn(x0, x1, y0, y1)
        self.assertEqual(len(backend.graphs), 1)
        self.assertExpectedInline(
            normalize_graph(backend.graphs[0]),
            """\
class GraphModule(torch.nn.Module):
    def forward(self, L_x0_: "f32[64, 64]", L_y0_: "f32[64, 64]", L_y1_: "f32[64, 64]"):
        l_x0_ = L_x0_
        l_y0_ = L_y0_
        l_y1_ = L_y1_

        batch_p2p_ops = torch.ops._c10d_functional.batch_p2p_ops(['isend', 'irecv'], [1, 1], [0, 0], [l_x0_, l_y0_], '0');  l_y0_ = None
        getitem: "f32[0]" = batch_p2p_ops[0]
        getitem_1: "f32[64, 64]" = batch_p2p_ops[1];  batch_p2p_ops = None

        mul: "f32[64, 64]" = l_x0_ * 2;  l_x0_ = None
        add: "f32[64, 64]" = mul + 1;  mul = None

        wait_tensors_default = torch.ops._c10d_functional.wait_tensors.default([getitem, getitem_1]);  getitem = getitem_1 = None
        getitem_4 = wait_tensors_default[1];  wait_tensors_default = None

        add_1: "f32[64, 64]" = getitem_4 + add;  getitem_4 = add = None

        batch_p2p_ops_1 = torch.ops._c10d_functional.batch_p2p_ops(['isend', 'irecv'], [1, 1], [0, 0], [add_1, l_y1_], '0');  l_y1_ = None
        getitem_2: "f32[0]" = batch_p2p_ops_1[0]
        getitem_3: "f32[64, 64]" = batch_p2p_ops_1[1];  batch_p2p_ops_1 = None

        mul_1: "f32[64, 64]" = add_1 * 1.000244140625;  add_1 = None

        wait_tensors_default_1 = torch.ops._c10d_functional.wait_tensors.default([getitem_2, getitem_3]);  getitem_2 = getitem_3 = None
        getitem_5 = wait_tensors_default_1[1];  wait_tensors_default_1 = None

        add_2: "f32[64, 64]" = getitem_5 + mul_1;  getitem_5 = mul_1 = None
        return (add_2,)
""",
        )

    @torch._dynamo.config.patch(enable_p2p_compilation=True)
    def test_mutating_p2p_op_graph_breaks(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(tensor):
            op = dist.P2POp(dist.isend, tensor, 1)
            op.tag = 1
            dist.batch_isend_irecv([op])

        with self.assertRaisesRegex(torch._dynamo.exc.Unsupported, "P2POp"):
            fn(torch.ones(4))


instantiate_parametrized_tests(TestFakeDistributedP2P)


@skipIf(not dist.is_available(), "requires distributed")
class TestFakeDistributedP2PSubgroup(DynamoTestCase):
    hw_classification = HardwareClassification.GENERIC

    # Regression test: on a sub-group, the functional P2P helpers must pass a
    # GROUP-LOCAL peer rank to the _c10d_functional ops (which, like the eager
    # ProcessGroup send/recv path, expect a group-local rank). Previously a
    # global rank was passed, which is out of range on a proper sub-group.
    def setUp(self):
        super().setUp()
        dist.init_process_group(backend="fake", rank=0, world_size=4)
        # Sub-group [0, 2]: group-local rank 1 corresponds to global rank 2.
        self.subgroup = dist.new_group([0, 2])

    def tearDown(self):
        dist.destroy_process_group()

    @torch._dynamo.config.patch(enable_p2p_compilation=True)
    def test_compiled_isend_subgroup_uses_group_local_rank(self):
        backend = EagerAndRecordGraphs()

        @torch.compile(fullgraph=True, backend=backend)
        def fn(tensor):
            req = dist.isend(tensor, group_dst=1, group=self.subgroup)
            req.wait()

        fn(torch.ones(10))
        self.assertEqual(len(backend.graphs), 1)
        graph = normalize_graph(backend.graphs[0])
        self.assertIn("_c10d_functional.isend(l_tensor_, 1,", graph)
        self.assertNotIn("_c10d_functional.isend(l_tensor_, 2,", graph)

    @torch._dynamo.config.patch(enable_p2p_compilation=True)
    def test_compiled_irecv_subgroup_uses_group_local_rank(self):
        backend = EagerAndRecordGraphs()

        @torch.compile(fullgraph=True, backend=backend)
        def fn(tensor):
            req = dist.irecv(tensor, group_src=1, group=self.subgroup)
            req.wait()

        fn(torch.zeros(10))
        self.assertEqual(len(backend.graphs), 1)
        graph = normalize_graph(backend.graphs[0])
        self.assertIn("_c10d_functional.irecv(l_tensor_, 1,", graph)
        self.assertNotIn("_c10d_functional.irecv(l_tensor_, 2,", graph)

    @torch._dynamo.config.patch(enable_p2p_compilation=True)
    def test_compiled_batch_isend_irecv_subgroup_uses_group_local_rank(self):
        backend = EagerAndRecordGraphs()

        @torch.compile(fullgraph=True, backend=backend)
        def fn(send_tensor, recv_tensor):
            ops = [
                dist.P2POp(dist.isend, send_tensor, group_peer=1, group=self.subgroup),
                dist.P2POp(dist.irecv, recv_tensor, group_peer=1, group=self.subgroup),
            ]
            for w in dist.batch_isend_irecv(ops):
                w.wait()

        fn(torch.ones(10), torch.zeros(10))
        self.assertEqual(len(backend.graphs), 1)
        graph = normalize_graph(backend.graphs[0])
        self.assertIn("['isend', 'irecv'], [1, 1],", graph)
        self.assertNotIn("[2, 2]", graph)

    @torch._dynamo.config.patch(enable_p2p_compilation=True)
    def test_compiled_batch_isend_irecv_mixed_groups_rejected(self):
        # Regression test for #210180: eager batch_isend_irecv raises
        # ValueError("All ops need to use the same group.") for mixed
        # groups; the compiled rewrite must not silently lower all ops
        # under the first op's group.
        other_group = dist.new_group([0, 1])
        @torch.compile(fullgraph=True, backend="eager")
        def fn(send_tensor, recv_tensor):
            ops = [
                dist.P2POp(dist.isend, send_tensor, group_peer=1, group=other_group),
                dist.P2POp(dist.irecv, recv_tensor, group_peer=1, group=self.subgroup),
            ]
            for w in dist.batch_isend_irecv(ops):
                w.wait()
        with self.assertRaisesRegex(Exception, "All ops need to use the same group"):
            fn(torch.ones(10), torch.zeros(10))


    @torch._dynamo.config.patch(enable_p2p_compilation=True)
    def test_compiled_batch_isend_irecv_mixed_groups_both_orders(self):
        # Mixed groups must be rejected regardless of which op's group
        # comes first.
        other_group = dist.new_group([0, 1])
        for first, second in [
            (other_group, self.subgroup),
            (self.subgroup, other_group),
        ]:

            @torch.compile(fullgraph=True, backend="eager")
            def fn(send_tensor, recv_tensor, first, second):
                ops = [
                    dist.P2POp(
                        dist.isend, send_tensor, group_peer=1, group=first
                    ),
                    dist.P2POp(
                        dist.irecv, recv_tensor, group_peer=1, group=second
                    ),
                ]
                for w in dist.batch_isend_irecv(ops):
                    w.wait()

            with self.assertRaisesRegex(
                Exception, "All ops need to use the same group"
            ):
                fn(torch.ones(10), torch.zeros(10), first, second)


    @torch._dynamo.config.patch(enable_p2p_compilation=True)
    def test_compiled_batch_isend_irecv_ops_argument_group_guard(self):
        # Build the P2POp list outside the compiled function and pass it
        # in, so the only thing that changes between calls is the ops'
        # process group. A missing group guard would silently reuse the
        # first graph (with the first group baked in) for the other
        # group, and for a mixed-group list that eager rejects.
        other_group = dist.new_group([0, 1])
        backend = EagerAndRecordGraphs()

        @torch.compile(fullgraph=True, backend=backend)
        def fn(ops):
            for w in dist.batch_isend_irecv(ops):
                w.wait()

        def make_ops(first_group, second_group):
            return [
                dist.P2POp(
                    dist.isend, torch.ones(10), group_peer=1, group=first_group
                ),
                dist.P2POp(
                    dist.irecv, torch.zeros(10), group_peer=1, group=second_group
                ),
            ]

        counters = torch._dynamo.utils.counters
        graphs_before = counters["stats"]["unique_graphs"]

        fn(make_ops(self.subgroup, self.subgroup))
        self.assertEqual(len(backend.graphs), 1)
        self.assertEqual(counters["stats"]["unique_graphs"], graphs_before + 1)

        # Same ops shape, different group: must recompile, not reuse.
        fn(make_ops(other_group, other_group))
        self.assertEqual(len(backend.graphs), 2)
        self.assertEqual(counters["stats"]["unique_graphs"], graphs_before + 2)
        self.assertNotEqual(backend.graphs[0].code, backend.graphs[1].code)

        # Mixed groups must raise like eager, not reuse a cached graph.
        with self.assertRaisesRegex(
            ValueError, "All ops need to use the same group"
        ):
            fn(make_ops(self.subgroup, other_group))
        self.assertEqual(len(backend.graphs), 2)

    @torch._dynamo.config.patch(enable_p2p_compilation=True)
    def test_compiled_batch_isend_irecv_mixed_and_matching_orders(self):
        # A mixed-group call must not poison a later matching call,
        # and a matching call must not let a later mixed call reuse
        # its graph; check both orders.
        other_group = dist.new_group([0, 1])
        for mixed_first in (True, False):
            backend = EagerAndRecordGraphs()

            @torch.compile(fullgraph=True, backend=backend)
            def fn(send_tensor, recv_tensor, first, second):
                ops = [
                    dist.P2POp(
                        dist.isend, send_tensor, group_peer=1, group=first
                    ),
                    dist.P2POp(
                        dist.irecv, recv_tensor, group_peer=1, group=second
                    ),
                ]
                for w in dist.batch_isend_irecv(ops):
                    w.wait()

            def mixed_call():
                with self.assertRaisesRegex(
                    Exception, "All ops need to use the same group"
                ):
                    fn(
                        torch.ones(10),
                        torch.zeros(10),
                        other_group,
                        self.subgroup,
                    )

            def matching_call():
                fn(
                    torch.ones(10),
                    torch.zeros(10),
                    self.subgroup,
                    self.subgroup,
                )

            if mixed_first:
                mixed_call()
                matching_call()
            else:
                matching_call()
                mixed_call()
            self.assertEqual(len(backend.graphs), 1)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
