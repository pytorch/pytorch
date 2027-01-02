# Owner(s): ["oncall: distributed"]

from types import SimpleNamespace
from typing import Any, cast
from unittest import mock

import torch
import torch.distributed as dist
from torch._C._distributed_c10d import HookOpName
from torch.distributed._hooks.collective_annotations import (
    _nccl_collective_metadata,
    CollectiveMetadata,
    register_collective_annotation_hooks,
    unregister_collective_annotation_hooks,
)
from torch.distributed.distributed_c10d import _get_default_group
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_distributed import (
    MultiProcContinuousTest,
    requires_accelerator_dist_backend,
    skip_if_lt_x_gpu,
)
from torch.testing._internal.common_utils import (
    HardwareClassification,
    run_tests,
    TestCase,
)


# The annotation hooks only register on NCCL groups; let them hook these Gloo groups.
_PGS_TO_ANNOTATE = "torch.distributed._hooks.collective_annotations._pgs_to_annotate"


class _HooksFireForAllCollectives:
    world_size = 2

    def _check_hooks_fire_for_all_collectives(self, device):
        self.assertEqual(self.world_size, 2)
        pg = _get_default_group()
        # The pre-hook fires before the op is issued, the post-hook after, with
        # a matching op_id correlating the two.
        pre_ops: list[HookOpName] = []
        post_ops: list[HookOpName] = []
        pre_op_ids: list[int] = []
        post_op_ids: list[int] = []
        pre_devices: list[torch.device | None] = []
        pg.register_pre_hook(
            0,
            lambda args: (
                pre_ops.append(args.name),
                pre_op_ids.append(args.op_id),
                pre_devices.append(args.device),
            ),
        )
        pg.register_post_hook(
            0,
            lambda args: (post_ops.append(args.name), post_op_ids.append(args.op_id)),
        )

        rank = self.rank
        ws = self.world_size

        dist.broadcast(torch.ones(2, device=device), src=0)
        dist.all_reduce(torch.ones(2, device=device))
        dist.reduce(torch.ones(2, device=device), dst=0)
        dist.all_gather(
            [torch.zeros(2, device=device) for _ in range(ws)],
            torch.ones(2, device=device),
        )
        dist.all_gather_into_tensor(
            torch.zeros(2 * ws, device=device), torch.ones(2, device=device)
        )
        dist.reduce_scatter(
            torch.zeros(2, device=device),
            [torch.ones(2, device=device) for _ in range(ws)],
        )
        dist.reduce_scatter_tensor(
            torch.zeros(2, device=device), torch.ones(2 * ws, device=device)
        )
        dist.all_to_all_single(
            torch.zeros(ws, device=device),
            torch.arange(ws, dtype=torch.float32, device=device),
        )
        dist.all_to_all(
            [torch.zeros(1, device=device) for _ in range(ws)],
            [torch.ones(1, device=device) for _ in range(ws)],
        )
        dist.scatter(
            torch.zeros(2, device=device),
            [torch.ones(2, device=device) for _ in range(ws)] if rank == 0 else None,
            src=0,
        )
        dist.gather(
            torch.ones(2, device=device),
            [torch.zeros(2, device=device) for _ in range(ws)] if rank == 0 else None,
            dst=0,
        )
        dist.barrier()
        # send/recv need a peer; order send/recv by parity to avoid deadlock.
        peer = (rank + 1) % ws
        if rank % 2 == 0:
            dist.send(torch.ones(2, device=device), dst=peer)
            dist.recv(torch.zeros(2, device=device), src=peer)
        else:
            dist.recv(torch.zeros(2, device=device), src=peer)
            dist.send(torch.ones(2, device=device), dst=peer)

        expected = {
            HookOpName.BROADCAST,
            HookOpName.ALLREDUCE,
            HookOpName.REDUCE,
            HookOpName.ALLGATHER,
            HookOpName.REDUCE_SCATTER,
            HookOpName.ALLTOALL,
            HookOpName.SCATTER,
            HookOpName.GATHER,
            HookOpName.BARRIER,
            HookOpName.SEND,
            HookOpName.RECV,
        }
        for op in expected:
            self.assertIn(
                op, pre_ops, lambda msg: f"{msg}\npre-hook did not fire for {op}"
            )
            self.assertIn(
                op, post_ops, lambda msg: f"{msg}\npost-hook did not fire for {op}"
            )

        # Every issued collective fires exactly one pre and one post hook, and
        # each post correlates with its pre via op_id.
        self.assertEqual(len(pre_ops), len(post_ops))
        self.assertEqual(pre_op_ids, post_op_ids)

        # Only barrier carries the device it was dispatched for.
        barrier_device = torch.device(device.type)
        for op, hook_device in zip(pre_ops, pre_devices):
            expected_device = barrier_device if op == HookOpName.BARRIER else None
            self.assertEqual(hook_device, expected_device, msg=str(op))

        # After unregistering, no further hooks fire.
        pg.unregister_pre_hook(0)
        pg.unregister_post_hook(0)
        pre_count, post_count = len(pre_ops), len(post_ops)
        dist.all_reduce(torch.ones(2, device=device))
        self.assertEqual(len(pre_ops), pre_count)
        self.assertEqual(len(post_ops), post_count)

        dist.barrier()


class TestProcessGroupHooks(_HooksFireForAllCollectives, MultiProcContinuousTest):
    """
    Verify that pre/post collective hooks registered on a ProcessGroup fire for
    every collective issued through it, and for split_group. Collective hooks
    are wired into the c10d dispatcher kernels (Ops.cpp), so they fire wherever
    a c10d op is dispatched -- including replay of a captured graph that
    re-dispatches the raw op (see test_hooks_fire_on_captured_graph_replay).
    Uses a real gloo backend; a pure-Python or fake ProcessGroup overrides the
    collective methods and dispatches without going through the c10d ops, so it
    bypasses these hooks.
    """

    hw_classification = HardwareClassification.GENERIC

    @classmethod
    def backend_str(cls, device):
        return "gloo"

    def test_hooks_fire_for_all_collectives(self):
        self._check_hooks_fire_for_all_collectives(torch.device("cpu"))

    def test_hooks_fire_on_captured_graph_replay(self):
        # make_fx traces at the dispatcher (op) level and records the raw
        # c10d.allreduce_ op. Replaying that graph re-dispatches the op directly,
        # bypassing ProcessGroup::allreduce -- so this only fires hooks because
        # they live in the dispatcher kernels (Ops.cpp), not on ProcessGroup.
        from torch.fx.experimental.proxy_tensor import make_fx

        pg = _get_default_group()
        pre_ops: list[HookOpName] = []
        pg.register_pre_hook(0, lambda args: pre_ops.append(args.name))

        def fn(x):
            dist.all_reduce(x)
            return x

        graph = make_fx(fn, tracing_mode="real")(torch.ones(2))
        self.assertTrue(
            any("allreduce_" in str(n.target) for n in graph.graph.nodes),
            "expected make_fx to record the raw c10d.allreduce_ op",
        )

        # Replaying the captured graph re-dispatches the raw op; the hook fires.
        pre_ops.clear()
        graph(torch.ones(2))
        self.assertIn(HookOpName.ALLREDUCE, pre_ops)
        pg.unregister_pre_hook(0)

        dist.barrier()

    def test_hooks_fire_for_split_group(self):
        pg = _get_default_group()
        pre: list[tuple[HookOpName, int, int, int, bool]] = []
        post = []
        pg.register_pre_hook(
            0,
            lambda args: pre.append(
                (
                    args.name,
                    args.op_id,
                    len(args.input_tensors) + len(args.output_tensors),
                    args.root,
                    args.async_op,
                )
            ),
        )
        pg.register_post_hook(0, post.append)
        try:
            # Rank 0 is not in the new group.
            child = dist.split_group(split_ranks=[list(range(1, self.world_size))])
        finally:
            pg.unregister_pre_hook(0)
            pg.unregister_post_hook(0)
        if self.rank != 0:
            self.addCleanup(dist.destroy_process_group, child)

        self.assertEqual(len(pre), 1)
        name, op_id, num_tensors, root, async_op = pre[0]
        self.assertEqual(name, HookOpName.SPLIT)
        self.assertEqual((num_tensors, root, async_op), (0, -1, False))
        self.assertEqual(len(post), 1)
        args = post[0]
        self.assertEqual((args.name, args.op_id), (HookOpName.SPLIT, op_id))
        self.assertIsNone(args.work)
        self.assertIsNone(args.window)
        if self.rank == 0:
            self.assertEqual(child, dist.GroupMember.NON_GROUP_MEMBER)
            self.assertIsNone(args.group)
        else:
            self.assertIs(args.group, child)
            self.assertEqual(args.group.group_name, child.group_name)

        dist.barrier()

    def test_collective_annotation_metadata(self):
        pg = _get_default_group()
        seq = pg._get_sequence_number_for_group()
        ws = self.world_size
        peer = (self.rank + 1) % ws
        annotator, push, pop = object(), mock.Mock(), mock.Mock()
        with mock.patch(_PGS_TO_ANNOTATE, return_value=[pg]):
            register_collective_annotation_hooks(annotator, push, pop)
        try:
            dist.all_reduce(torch.ones(3))
            dist.all_gather_into_tensor(torch.zeros(2 * ws), torch.ones(2))
            if self.rank == 0:
                dist.send(torch.ones(2), dst=peer)
            else:
                dist.recv(torch.zeros(2), src=peer)
        finally:
            with mock.patch(_PGS_TO_ANNOTATE, return_value=[pg]):
                unregister_collective_annotation_hooks(annotator)

        self.assertEqual(pop.call_count, push.call_count)
        allreduce, allgather, p2p = (c.args[0] for c in push.call_args_list)
        self.assertEqual(
            allreduce,
            {
                "Collective name": "all_reduce",
                "In msg nelems": 3,
                "Out msg nelems": 3,
                "Group size": ws,
                "Process Group Name": pg.group_name,
                "Process Group Description": pg.group_desc,
                "Process Group Ranks": str(list(range(ws))),
                "Is asynchronized op": False,
                "Rank": self.rank,
                "dtype": "Float",
                "Seq": seq + 1,
            },
        )
        self.assertEqual(allgather["Collective name"], "all_gather")
        self.assertEqual(allgather["In msg nelems"], 2)
        self.assertEqual(allgather["Out msg nelems"], 2 * ws)
        self.assertEqual(allgather["Seq"], seq + 2)
        if self.rank == 0:
            self.assertEqual(p2p["Collective name"], "send")
            self.assertEqual(p2p["Dst Rank"], peer)
        else:
            self.assertEqual(p2p["Collective name"], "recv")
            self.assertEqual(p2p["Src Rank"], peer)
        self.assertEqual(p2p["Rank"], peer)
        self.assertNotIn("Seq", p2p)

        dist.barrier()

    def test_collective_annotation_hooks(self):
        group = dist.new_group()
        self.addCleanup(dist.destroy_process_group, group)
        annotator, calls = object(), mock.Mock()
        with mock.patch(_PGS_TO_ANNOTATE, return_value=[group]):
            register_collective_annotation_hooks(annotator, calls.push, calls.pop)
            try:
                # Lifecycle ops are not annotated.
                child = dist.split_group(
                    parent_pg=group, split_ranks=[list(range(self.world_size))]
                )
                self.addCleanup(dist.destroy_process_group, child)
                dist.all_reduce(torch.ones(1), group=group)
            finally:
                unregister_collective_annotation_hooks(annotator)
            unregister_collective_annotation_hooks(annotator)  # idempotent
        dist.all_reduce(torch.ones(1), group=group)
        self.assertEqual([name for name, _, _ in calls.mock_calls], ["push", "pop"])
        metadata = calls.push.call_args.args[0]
        self.assertEqual(metadata["Process Group Name"], group.group_name)

        dist.barrier()


class TestProcessGroupHooksAccelerator(
    _HooksFireForAllCollectives, MultiProcContinuousTest
):
    """Hooks also fire for accelerator collectives dispatched through Ops.cpp."""

    hw_classification = HardwareClassification.ACCELERATOR

    @classmethod
    def backend_str(cls, device):
        return dist.get_default_backend_for_device(device)

    @skip_if_lt_x_gpu(2)
    @requires_accelerator_dist_backend(["nccl", "xccl"])
    def test_hooks_fire_for_all_collectives(self, device):
        device = torch.device(torch.device(device).type, self.rank)
        torch.accelerator.set_device_index(device.index)
        self._check_hooks_fire_for_all_collectives(device)


instantiate_device_type_tests(
    TestProcessGroupHooksAccelerator, globals(), except_for="cpu", allow_xpu=True
)


class TestCollectiveAnnotationP2PMetadata(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_p2p_collective_annotation_metadata_with_p2p_sequence(self) -> None:
        recorded_calls: list[tuple[int, bool, object]] = []

        class _FakeP2PGroup:
            def __init__(self, seq_by_pair: dict[tuple[int, bool], int]) -> None:
                self._seq = seq_by_pair

            def _get_p2p_sequence_number(
                self, peer: int, *, is_send: bool, device: object = None
            ) -> int | None:
                recorded_calls.append((peer, is_send, device))
                return self._seq.get((peer, is_send))

        group_fields: CollectiveMetadata = {
            "Group size": 2,
            "Process Group Name": "pp0",
            "Process Group Ranks": "[0, 4]",
        }
        tensor = torch.ones(4)

        def _make_args(
            op: HookOpName,
            root: int,
            inputs: list[torch.Tensor],
            outputs: list[torch.Tensor],
        ) -> Any:
            return SimpleNamespace(
                name=op,
                input_tensors=inputs,
                output_tensors=outputs,
                root=root,
                async_op=True,
            )

        supported_pg = cast(
            dist.ProcessGroup, _FakeP2PGroup({(1, True): 2, (0, False): 5})
        )
        unsupported_pg = cast(dist.ProcessGroup, _FakeP2PGroup({}))

        with mock.patch(
            "torch.distributed._hooks.collective_annotations.get_global_rank",
            side_effect=lambda _g, r: 4 if r == 1 else 0,
        ):
            send_meta = _nccl_collective_metadata(
                supported_pg,
                group_fields,
                _make_args(HookOpName.SEND, 1, [tensor], []),
            )
            recv_meta = _nccl_collective_metadata(
                supported_pg,
                group_fields,
                _make_args(HookOpName.RECV, 0, [], [tensor]),
            )
            none_meta = _nccl_collective_metadata(
                unsupported_pg,
                group_fields,
                _make_args(HookOpName.SEND, 1, [tensor], []),
            )
            anysrc_meta = _nccl_collective_metadata(
                unsupported_pg,
                group_fields,
                _make_args(HookOpName.RECV, -1, [], [tensor]),
            )
            oob_meta = _nccl_collective_metadata(
                unsupported_pg,
                group_fields,
                _make_args(HookOpName.SEND, 2, [tensor], []),
            )

        self.assertEqual(send_meta["Collective name"], "send")
        self.assertEqual(send_meta["Dst Rank"], 4)
        self.assertEqual(send_meta["Seq"], 3)
        self.assertEqual(recv_meta["Collective name"], "recv")
        self.assertEqual(recv_meta["Src Rank"], 0)
        self.assertEqual(recv_meta["Seq"], 6)
        self.assertNotIn("Seq", none_meta)
        for bad_meta, bad_root in ((anysrc_meta, -1), (oob_meta, 2)):
            self.assertEqual(bad_meta["Rank"], bad_root)
            self.assertNotIn("Seq", bad_meta)
            self.assertNotIn("Dst Rank", bad_meta)
            self.assertNotIn("Src Rank", bad_meta)
        self.assertEqual(
            recorded_calls,
            [
                (1, True, torch.device("cpu")),
                (0, False, torch.device("cpu")),
                (1, True, torch.device("cpu")),
            ],
        )


if __name__ == "__main__":
    run_tests()
