# Owner(s): ["oncall: distributed"]

import copy
import ctypes
import gc
import inspect
import os
import types
import unittest
import weakref
from datetime import timedelta

import torch
import torch.distributed as dist
from torch._C._distributed_c10d import (
    _create_work_from_future,
    ErrorType,
    FakeStore,
    ReconfigureOptions,
    WorkResult,
)
from torch.distributed.distributed_c10d import (
    _coalescing_manager,
    _get_default_group,
    _world,
    is_gloo_available,
)
from torch.testing._internal.common_distributed import (
    MultiProcessTestCase,
    requires_gloo,
)
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    TEST_CUDA,
    TestCase,
)


_CONFIG_COLLECTIVES = {
    "broadcast": "broadcast",
    "all_reduce": "allreduce",
    "all_reduce_coalesced": "allreduce_coalesced",
    "reduce": "reduce",
    "all_gather": "allgather",
    "all_gather_single": "all_gather_single",
    "all_gather_into_tensor": "all_gather_single",
    "_all_gather_base": "all_gather_single",
    "all_gather_coalesced": "allgather_coalesced",
    "gather_single": "gather_single",
    "gather_into_tensor": "gather_single",
    "reduce_scatter": "reduce_scatter",
    "reduce_scatter_single": "reduce_scatter_single",
    "reduce_scatter_tensor": "reduce_scatter_single",
    "_reduce_scatter_base": "reduce_scatter_single",
    "all_to_all_single": "all_to_all_single",
}


def _collective_inputs(name):
    tensor = torch.ones(2)
    output = torch.empty_like(tensor)
    return {
        "broadcast": ((tensor,), {"group_src": 0}),
        "allreduce": ((tensor,), {"op": dist.ReduceOp.SUM}),
        "allreduce_coalesced": (([tensor],), {"op": dist.ReduceOp.SUM}),
        "reduce": ((tensor,), {"group_dst": 0, "op": dist.ReduceOp.SUM}),
        "allgather": (([output], tensor), {}),
        "all_gather_single": ((output, tensor), {}),
        "allgather_coalesced": (([[output]], [tensor]), {}),
        "gather_single": ((tensor, output), {"group_dst": 0}),
        "reduce_scatter": ((output, [tensor]), {"op": dist.ReduceOp.SUM}),
        "reduce_scatter_single": ((output, tensor), {"op": dist.ReduceOp.SUM}),
        "all_to_all_single": ((output, tensor), {}),
    }[_CONFIG_COLLECTIVES[name]]


if is_gloo_available():
    from torch._C._distributed_c10d import _ProcessGroupWrapper


class RecordingWork(dist.Work):
    def __init__(self, result, backend):
        super().__init__()
        self.result_ = result
        self.future_ = torch.futures.Future()
        self.future_.set_result(result)
        self.backend_ = weakref.ref(backend)

    def wait(self, timeout=timedelta(0)):
        self.backend_().wait_count += 1
        return True

    def get_future(self):
        self.backend_().get_future_count += 1
        return self.future_


class RecordingBackend(dist.BackendBase):
    def __init__(self, rank, world, name="python-backend"):
        super().__init__(rank, world)
        self._name = name
        self._options = dist.BackendBase.Options(name, timeout=timedelta(seconds=5))
        self.wait_count = 0
        self.get_future_count = 0
        self.calls = []
        self._work = []
        self.reconfigure_opts = None
        self.start_coalescing_count = 0
        self.end_coalescing_count = 0
        self.time_estimate_started = False
        self.sequence_number = 0
        self.registered_hook = None
        self.abort_hooks = {}
        self.wait_for_pending_works_count = 0
        self.collectives_timing_enabled = False
        self.eager_device = None
        self.tensor_alloc_device_idx = None
        self.allocate_args = None
        self.aborted = False
        self.shut_down = False
        self.suspended = False
        self.resumed = False

    def _new_work(self, result=None):
        work = RecordingWork(result, self)
        self._work.append(work)
        return work

    @property
    def supports_splitting(self):
        return True

    @property
    def supports_coalescing(self):
        return True

    @property
    def _supports_time_estimate(self):
        return True

    @property
    def supports_shrinking(self):
        return True

    @property
    def supports_reconfigure(self):
        return True

    @property
    def supports_window(self):
        return True

    @property
    def supports_abort_hooks(self):
        return True

    @property
    def options(self):
        return self._options

    def getBackendName(self):
        return self._name

    def set_timeout(self, timeout):
        self.calls.append(("set_timeout", timeout))

    def _add_ephemeral_timeout(self, timeout):
        self.calls.append(("_add_ephemeral_timeout", timeout))

    def register_abort_hook(self, hook_id, hook):
        self.abort_hooks[hook_id] = hook

    def unregister_abort_hook(self, hook_id):
        del self.abort_hooks[hook_id]

    def custom_method(self, value):
        self.calls.append(("custom_method", value))
        return value + 1

    def _start_time_estimate(self):
        self.time_estimate_started = True

    def _end_time_estimate(self):
        self.time_estimate_started = False
        return 1.25

    def shrink(self, ranks_to_exclude, shrink_flags=0, opts_override=None):
        self.calls.append(("shrink", ranks_to_exclude, shrink_flags, opts_override))
        return RecordingBackend(self.rank(), self.size(), "shrunk-python-backend")

    def get_reconfigure_handle(self):
        return "handle-for-python-backend"

    def reconfigure(self, opts):
        self.reconfigure_opts = opts
        return self._new_work(None)

    def start_coalescing(self):
        self.start_coalescing_count += 1

    def end_coalescing(self):
        self.end_coalescing_count += 1
        return self._new_work([])

    def broadcast(self, tensor_list, opts):
        self.calls.append(("broadcast", opts))
        for tensor in tensor_list:
            tensor.add_(1)
        return self._new_work(tensor_list)

    def allreduce(self, tensor_list, opts):
        self.calls.append(("allreduce", opts))
        for tensor in tensor_list:
            tensor.add_(2)
        return self._new_work(tensor_list)

    def allreduce_sparse(self, tensor_list, opts):
        self.calls.append(("allreduce_sparse", opts))
        return self._new_work(tensor_list)

    def allreduce_coalesced(self, tensor_list, opts):
        self.calls.append(("allreduce_coalesced", opts))
        for tensor in tensor_list:
            tensor.add_(3)
        return self._new_work(tensor_list)

    def reduce(self, tensor_list, opts):
        self.calls.append(("reduce", opts))
        for tensor in tensor_list:
            tensor.add_(4)
        return self._new_work(tensor_list)

    def allgather(self, output_tensors, input_tensors, opts):
        self.calls.append(("allgather", opts))
        for output_tensor_list, input_tensor in zip(output_tensors, input_tensors):
            for output_tensor in output_tensor_list:
                output_tensor.copy_(input_tensor)
        return self._new_work(output_tensors)

    def all_gather_single(self, output_tensor, input_tensor, opts):
        self.calls.append(("all_gather_single", opts))
        output_tensor.copy_(input_tensor)
        return self._new_work(output_tensor)

    def all_gather_single_coalesced(self, outputs, inputs, opts):
        self.calls.append(("all_gather_single_coalesced", opts))
        for output, input in zip(outputs, inputs):
            output.copy_(input)
        return self._new_work(outputs)

    def allgather_coalesced(self, output_lists, input_list, opts):
        self.calls.append(("allgather_coalesced", opts))
        for output_list, input in zip(output_lists, input_list):
            for output in output_list:
                output.copy_(input)
        return self._new_work(output_lists)

    def gather(self, output_tensors, input_tensors, opts):
        self.calls.append(("gather", opts))
        if output_tensors:
            for output, input in zip(output_tensors[0], input_tensors):
                output.copy_(input)
        return self._new_work(output_tensors)

    def gather_single(self, output_tensor, input_tensor, opts):
        self.calls.append(("gather_single", opts))
        if self.rank() == opts.rootRank:
            output_tensor.copy_(input_tensor)
        return self._new_work(output_tensor)

    def scatter(self, output_tensors, input_tensors, opts):
        self.calls.append(("scatter", opts))
        if input_tensors:
            for output, input in zip(output_tensors, input_tensors[0]):
                output.copy_(input)
        return self._new_work(output_tensors)

    def reduce_scatter(self, output_tensors, input_tensors, opts):
        self.calls.append(("reduce_scatter", opts))
        for output, input_list in zip(output_tensors, input_tensors):
            output.copy_(input_list[self.rank()])
        return self._new_work(output_tensors)

    def reduce_scatter_single(self, output_tensor, input_tensor, opts):
        self.calls.append(("reduce_scatter_single", opts))
        output_tensor.copy_(input_tensor.narrow(0, 0, output_tensor.numel()))
        return self._new_work(output_tensor)

    def reduce_scatter_single_coalesced(self, outputs, inputs, opts):
        self.calls.append(("reduce_scatter_single_coalesced", opts))
        for output, input in zip(outputs, inputs):
            output.copy_(input.narrow(0, 0, output.numel()))
        return self._new_work(outputs)

    def all_to_all_single(
        self, output_tensor, input_tensor, output_split_sizes, input_split_sizes, opts
    ):
        self.calls.append(
            ("all_to_all_single", output_split_sizes, input_split_sizes, opts)
        )
        output_tensor.copy_(input_tensor)
        return self._new_work(output_tensor)

    def alltoall(self, output_tensors, input_tensors, opts):
        self.calls.append(("alltoall", opts))
        for output, input in zip(output_tensors, input_tensors):
            output.copy_(input)
        return self._new_work(output_tensors)

    def send(self, tensor_list, dst, tag=0):
        self.calls.append(("send", dst, tag))
        for tensor in tensor_list:
            tensor.add_(1)
        return self._new_work(tensor_list)

    def recv(self, tensor_list, src, tag=0):
        self.calls.append(("recv", src, tag))
        for tensor in tensor_list:
            tensor.add_(2)
        return self._new_work(tensor_list)

    def recv_anysource(self, tensor_list, tag=0):
        self.calls.append(("recv_anysource", tag))
        for tensor in tensor_list:
            tensor.add_(5)
        return self._new_work(tensor_list)

    def barrier(self, opts):
        self.calls.append(("barrier", opts))
        return self._new_work(None)

    def monitored_barrier(self, opts, wait_all_ranks=False):
        self.calls.append(("monitored_barrier", opts, wait_all_ranks))

    def _set_sequence_number_for_group(self):
        self.sequence_number = 123

    def _get_sequence_number_for_group(self):
        return self.sequence_number

    def _register_on_completion_hook(self, hook):
        self.registered_hook = hook

    def _wait_for_pending_works(self):
        self.wait_for_pending_works_count += 1

    def _enable_collectives_timing(self):
        self.collectives_timing_enabled = True

    def split(self, store, ranks, opts):
        self.calls.append(("split", store, ranks, opts))
        return RecordingBackend(ranks.index(self.rank()), len(ranks), "split-backend")

    def merge(self, store, opts, rank, size):
        self.calls.append(("merge", store, opts, rank, size))
        return RecordingBackend(rank, size, "merged-backend")

    def eager_connect_single_device(self, device):
        self.eager_device = device

    def get_error(self):
        return ErrorType.SUCCESS

    def supports_tensor_alloc(self, device_idx):
        self.tensor_alloc_device_idx = device_idx
        return True

    def allocate_tensor(self, size, dtype, device):
        self.allocate_args = (size, dtype, device)
        return torch.empty(size, dtype=dtype, device=device)

    def suspend(self):
        self.suspended = True

    def resume(self):
        self.resumed = True

    def memory_stats(self):
        return {"allocated": 7}

    def abort(self):
        self.aborted = True

    def shutdown(self):
        self.shut_down = True


def create_process_group(backend):
    group = dist.ProcessGroup(dist.HashStore(), backend.rank(), backend.size())
    group._register_backend(
        torch.device("cpu"), dist.ProcessGroup.BackendType.CUSTOM, backend
    )
    group._set_default_backend(dist.ProcessGroup.BackendType.CUSTOM)
    group._set_group_name("pybackend-test")
    group._set_group_desc("python backend test")
    return group


class SegmentBackend(RecordingBackend):
    def __init__(self):
        super().__init__(0, 1)
        self.segments = {}
        self.segment_calls = []

    def _register_segment(self, ptr, size, symmetric):
        self.segment_calls.append(("register", ptr))
        self.segments[ptr] = (size, symmetric)

    def _deregister_segment(self, ptr):
        self.segment_calls.append(("deregister", ptr))
        self.segments.pop(ptr, None)


def create_cuda_process_group(backend, name="pybackend-test"):
    group = create_process_group(backend)
    group._register_backend(
        torch.device("cuda"), dist.ProcessGroup.BackendType.CUSTOM, backend
    )
    group._set_group_name(name)
    return group


@instantiate_parametrized_tests
class TestPyBackend(TestCase):
    @parametrize("name", _CONFIG_COLLECTIVES)
    @parametrize("async_op", [False, True])
    @parametrize("config_kind", ["omitted", "none", "dict", "object"])
    def test_collective_config(self, name, async_op, config_kind) -> None:
        backend = RecordingBackend(0, 1, "custom-config-backend")
        group = create_process_group(backend)
        config = None if config_kind in ("omitted", "none") else {"value": 1}
        args, kwargs = _collective_inputs(name)
        if config_kind == "none":
            kwargs["config"] = None
        elif config_kind == "dict":
            kwargs["config"] = {"value": 1}
        elif config_kind == "object":
            kwargs["config"] = types.SimpleNamespace(value=1)
        result = getattr(dist, name)(*args, group=group, async_op=async_op, **kwargs)
        self.assertEqual(
            [call[0] for call in backend.calls], [_CONFIG_COLLECTIVES[name]]
        )
        opts = backend.calls[0][-1]
        self.assertEqual(opts.config, config)
        self.assertEqual(opts.asyncOp, async_op)
        if "op" in kwargs:
            self.assertEqual(opts.reduceOp, kwargs["op"])
        if "group_src" in kwargs or "group_dst" in kwargs:
            self.assertEqual(opts.rootRank, 0)
        self.assertEqual(backend.wait_count, int(not async_op))
        if not async_op:
            self.assertIsNone(result)
            return
        if name in ("all_reduce_coalesced", "all_gather_coalesced"):
            self.assertIsInstance(result, torch.Future)
            self.assertEqual(backend.get_future_count, 1)
        else:
            self.assertIsInstance(result, dist.Work)
        result.wait()

    @parametrize("config_kind", ["omitted", "none", "value"])
    def test_raw_optional_config(self, config_kind) -> None:
        backend = RecordingBackend(0, 1)
        group = create_process_group(backend)
        tensor = torch.ones(2)
        config = {"value": "custom"} if config_kind == "value" else None
        kwargs = {} if config_kind == "omitted" else {"config": config}
        torch.ops.c10d.allreduce_(
            [tensor],
            group.boxed(),
            dist.ReduceOp(dist.ReduceOp.SUM).boxed(),
            None,
            False,
            **kwargs,
        )
        self.assertEqual(len(backend.calls), 1)
        self.assertEqual(backend.calls[0][-1].config, config)

    def test_collective_config_backend_owned_validation(self) -> None:
        # Direct backend calls own config validation; Python only forwards it.
        backend = RecordingBackend(0, 1, "custom-backend")
        config = {"value": 1}
        args, kwargs = _collective_inputs("gather_single")
        dist.gather_single(*args, group=backend, config=config, **kwargs)
        self.assertEqual([call[0] for call in backend.calls], ["gather_single"])
        self.assertEqual(backend.calls[0][-1].config, config)

    def test_collective_config_selected_backend(self) -> None:
        cpu_backend = RecordingBackend(0, 1)
        cuda_backend = RecordingBackend(0, 1, "custom-config-backend")
        group = create_process_group(cpu_backend)
        group._register_backend(
            torch.device("cuda"), dist.ProcessGroup.BackendType.NCCL, cuda_backend
        )
        group._set_default_backend(dist.ProcessGroup.BackendType.NCCL)
        config = {"value": 1}
        dist.all_reduce(torch.ones(2), group=group, config=config)
        self.assertEqual(cpu_backend.calls[0][-1].config, config)
        self.assertEqual(cuda_backend.calls, [])

    @parametrize("name", _CONFIG_COLLECTIVES)
    @parametrize("config_kind", ["omitted", "none", "object"])
    def test_collective_config_torch_function(self, name, config_kind) -> None:
        config = object() if config_kind == "object" else None
        calls = []

        class Mode(torch.overrides.TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                calls.append(kwargs)
                return None

        args, kwargs = _collective_inputs(name)
        if config_kind != "omitted":
            kwargs["config"] = config
        with Mode():
            getattr(dist, name)(*args, **kwargs)
        self.assertEqual(len(calls), 1)
        if config is None:
            self.assertNotIn("config", calls[0])
        else:
            self.assertIs(calls[0]["config"], config)

    @parametrize("name", _CONFIG_COLLECTIVES)
    def test_collective_config_keyword_only(self, name) -> None:
        param = inspect.signature(getattr(dist, name)).parameters["config"]
        self.assertEqual(param.kind, inspect.Parameter.KEYWORD_ONLY)
        self.assertIsNone(param.default)

    @parametrize(
        "options",
        [
            "BroadcastOptions",
            "AllreduceOptions",
            "AllreduceCoalescedOptions",
            "ReduceOptions",
            "AllgatherOptions",
            "GatherOptions",
            "ReduceScatterOptions",
            "AllToAllOptions",
        ],
    )
    def test_collective_config_conversion(self, options) -> None:
        class Config:
            def __init__(self) -> None:
                self.max_ctas = 4
                self.alg_selection = "ring"
                self.vendor_options = ()

        opts = getattr(torch._C._distributed_c10d, options)()
        self.assertIsNone(opts.config)
        opts.config = Config()
        self.assertEqual(
            opts.config, {"max_ctas": 4, "alg_selection": "ring", "vendor_options": ()}
        )
        opts.config = {"min_ctas": None}
        self.assertEqual(opts.config, {"min_ctas": None})
        opts.config = None
        self.assertIsNone(opts.config)
        with self.assertRaisesRegex(TypeError, "dict or an object with __dict__"):
            opts.config = object()

    @parametrize("name", ["all_reduce", "all_gather_single", "reduce_scatter_single"])
    @parametrize("device", [None, torch.device("cpu")])
    def test_collective_config_coalescing(self, name, device) -> None:
        backend = RecordingBackend(0, 1, "custom-config-backend")
        group = create_process_group(backend)
        args, kwargs = _collective_inputs(name)
        config = {"value": 1}
        with _coalescing_manager(group, device):
            getattr(dist, name)(*args, group=group, config=config, **kwargs)
        self.assertNotIn(group, _world.pg_coalesce_state)
        self.assertEqual(
            [call[0] for call in backend.calls],
            [_CONFIG_COLLECTIVES[name] + "_coalesced"],
        )
        self.assertEqual(backend.calls[0][-1].config, config)

    def test_collective_config_coalescing_mismatch(self) -> None:
        group = create_process_group(RecordingBackend(0, 1, "custom-config-backend"))
        with self.assertRaisesRegex(RuntimeError, "same config"):
            with _coalescing_manager(group):
                dist.all_reduce(torch.ones(2), group=group)
                dist.all_reduce(torch.ones(2), group=group, config={"value": 1})

    def test_uncaptured_config_in_coalescing_scope(self) -> None:
        backend = RecordingBackend(0, 1, "custom-config-backend")
        group = create_process_group(backend)
        other_backend = RecordingBackend(0, 1, "custom-config-backend")
        other = create_process_group(other_backend)
        config = {"value": 1}
        with _coalescing_manager(group):
            dist.all_reduce(torch.ones(2), group=other, config=config)
            dist.broadcast(torch.ones(2), group_src=0, group=group, config=config)
        self.assertEqual([call[0] for call in backend.calls], ["broadcast"])
        self.assertEqual(backend.calls[0][-1].config, config)
        self.assertEqual(other_backend.calls[0][-1].config, config)
        self.assertNotIn(group, _world.pg_coalesce_state)

    def test_attr_overrides(self) -> None:
        backend = RecordingBackend(0, 1)
        group = create_process_group(backend)

        self.assertEqual(group.rank(), 0)
        self.assertEqual(group.size(), 1)

        for attr in (
            "supports_splitting",
            "supports_coalescing",
            "_supports_time_estimate",
            "supports_shrinking",
            "supports_reconfigure",
            "supports_window",
            "supports_abort_hooks",
        ):
            self.assertTrue(getattr(backend, attr))

        self.assertTrue(group.supports_reconfigure)
        self.assertTrue(group.supports_window)
        self.assertTrue(group.supports_abort_hooks)
        self.assertEqual(
            group._get_backend(torch.device("cpu")).options.backend, "python-backend"
        )

        group._set_group_name("name")
        group._set_group_desc("desc")
        self.assertEqual(group.group_name, "name")
        self.assertEqual(group.group_desc, "desc")

        group.bound_device_id = torch.device("cpu:0")
        self.assertEqual(group.bound_device_id, torch.device("cpu:0"))

        group.use_pg_for_symm_mem_rendezvous = True
        self.assertTrue(group.use_pg_for_symm_mem_rendezvous)

    def test_collective_overrides(self) -> None:
        backend = RecordingBackend(0, 1)
        group = create_process_group(backend)

        allreduce_tensor = torch.zeros(2)
        work = group.allreduce([allreduce_tensor])
        self.assertTrue(work.wait())
        self.assertEqual(allreduce_tensor, torch.full((2,), 2.0))

        broadcast_tensor = torch.zeros(2)
        group.broadcast([broadcast_tensor]).wait()
        self.assertEqual(broadcast_tensor, torch.ones(2))

        output = torch.zeros(2)
        input = torch.ones(2)
        group.all_gather_single(output, input).wait()
        self.assertEqual(output, input)
        self.assertEqual(backend.calls[-1][0], "all_gather_single")

        outputs = [torch.zeros(2), torch.zeros(2)]
        inputs = [torch.ones(2), torch.full((2,), 3.0)]
        group.all_gather_single_coalesced(outputs, inputs).wait()
        self.assertEqual(outputs, inputs)
        self.assertEqual(backend.calls[-1][0], "all_gather_single_coalesced")

        for gather_single in (group.gather_single, group.gather_into_tensor):
            output = torch.zeros(2)
            gather_single(output, input).wait()
            self.assertEqual(output, input)
            self.assertEqual(backend.calls[-1][0], "gather_single")

        rs_output = torch.zeros(2)
        rs_input = torch.arange(2.0)
        group.reduce_scatter_single(rs_output, rs_input).wait()
        self.assertEqual(rs_output, rs_input)
        self.assertEqual(backend.calls[-1][0], "reduce_scatter_single")

        rs_outputs = [torch.zeros(2), torch.zeros(2)]
        rs_inputs = [torch.arange(4.0), torch.arange(2.0, 6.0)]
        group.reduce_scatter_single_coalesced(rs_outputs, rs_inputs).wait()
        self.assertEqual(rs_outputs, [torch.arange(2.0), torch.arange(2.0, 4.0)])
        self.assertEqual(backend.calls[-1][0], "reduce_scatter_single_coalesced")

        a2a_output = torch.zeros(2)
        a2a_input = torch.ones(2)
        group.all_to_all_single(a2a_output, a2a_input, [], []).wait()
        self.assertEqual(a2a_output, a2a_input)
        self.assertEqual(backend.calls[-1][0], "all_to_all_single")

        recv_any = torch.zeros(2)
        group.recv_anysource([recv_any], 0).wait()
        self.assertEqual(recv_any, torch.full((2,), 5.0))

        self.assertGreater(backend.wait_count, 0)

    def test_work_overrides(self) -> None:
        calls = []

        class OverrideWork(RecordingWork):
            def is_completed(self):
                return True

            def synchronize(self):
                calls.append("synchronize")

            def source_rank(self):
                return 3

            def result(self):
                return [torch.ones(1)]

            def block_current_stream(self):
                calls.append("block_current_stream")

        backend = RecordingBackend(0, 1)
        group = create_process_group(backend)
        work = group.allreduce([torch.zeros(2)])
        self.assertFalse(work.is_completed())
        with self.assertRaisesRegex(RuntimeError, "may only be called"):
            work._source_rank()

        backend._new_work = lambda result=None: OverrideWork(result, backend)
        work = group.recv_anysource([torch.zeros(2)], 0)
        self.assertTrue(work.is_completed())
        self.assertEqual(work._source_rank(), 3)
        self.assertEqual(work.result(), [torch.ones(1)])
        work.synchronize()
        work.block_current_stream()
        self.assertEqual(calls, ["synchronize", "block_current_stream"])

    def test_work_future_result(self) -> None:
        backend = RecordingBackend(0, 1)
        group = create_process_group(backend)

        # get_future alone doesn't provide a result.
        work = group.allreduce([torch.zeros(2)])
        with self.assertRaisesRegex(
            NotImplementedError, "getFutureResult not implemented"
        ):
            work.get_future_result()

        pending = torch.futures.Future()

        class ResultWork(RecordingWork):
            def get_future_result(self):
                return pending

        backend._new_work = lambda result=None: ResultWork(result, backend)
        result = group.allreduce([torch.zeros(2)]).get_future_result()
        self.assertFalse(result.done())
        pending.set_result(int(WorkResult.TIMEOUT))
        self.assertEqual(WorkResult(result.wait()), WorkResult.TIMEOUT)

        class NoneWork(RecordingWork):
            def get_future_result(self):
                return None

        backend._new_work = lambda result=None: NoneWork(result, backend)
        work = group.allreduce([torch.zeros(2)])
        with self.assertRaisesRegex(
            TypeError,
            r"NoneWork.get_future_result\(\) must return a torch.futures.Future, "
            "got NoneType",
        ):
            work.get_future_result()

    def test_collective_returns_none(self) -> None:
        backend = RecordingBackend(0, 1)
        backend.allreduce = lambda tensors, opts: [t.add_(2) for t in tensors] and None
        backend.broadcast = lambda tensors, opts: [t.add_(1) for t in tensors] and None
        backend.barrier = lambda opts: None
        group = create_process_group(backend)

        t = torch.zeros(2)
        self.assertIsNone(group.allreduce([t]))
        self.assertEqual(t, torch.full((2,), 2.0))

        t = torch.zeros(2)
        self.assertIsNone(group.broadcast([t]))
        self.assertEqual(t, torch.ones(2))

        self.assertIsNone(group.barrier())

        backend.recv_anysource = (
            lambda tensors, tag: [t.add_(5) for t in tensors] and None
        )
        t = torch.zeros(2)
        self.assertIsNone(group.recv_anysource([t], 0))
        self.assertEqual(t, torch.full((2,), 5.0))

        backend.end_coalescing = lambda: None
        group._start_coalescing(torch.device("cpu"))
        self.assertIsNone(group._end_coalescing(torch.device("cpu")))

    def test_backend_only_overrides(self) -> None:
        backend = RecordingBackend(0, 1)
        group = create_process_group(backend)

        timeout = timedelta(seconds=3)
        group.set_timeout(timeout)
        self.assertEqual(backend.calls[-1], ("set_timeout", timeout))

        group._add_ephemeral_timeout(timeout)
        self.assertEqual(backend.calls[-1], ("_add_ephemeral_timeout", timeout))

        group.register_abort_hook(7, lambda: None)
        self.assertIn(7, backend.abort_hooks)
        group.unregister_abort_hook(7)
        self.assertNotIn(7, backend.abort_hooks)

        shrunk = group._get_backend(torch.device("cpu")).shrink([1], 7, None)
        self.assertEqual(shrunk.name(), "shrunk-python-backend")
        self.assertEqual(backend.calls[-1], ("shrink", [1], 7, None))

        self.assertEqual(group.get_reconfigure_handle(), "handle-for-python-backend")
        opts = ReconfigureOptions()
        group.reconfigure(opts).wait()
        self.assertIs(backend.reconfigure_opts, opts)

        group._start_coalescing(torch.device("cpu"))
        group._end_coalescing(torch.device("cpu")).wait()
        self.assertEqual(backend.start_coalescing_count, 1)
        self.assertEqual(backend.end_coalescing_count, 1)

        with dist._time_estimator(group, torch.device("cpu")) as estimator:
            self.assertTrue(backend.time_estimate_started)
        self.assertFalse(backend.time_estimate_started)
        self.assertEqual(estimator.estimated_time, 1.25)

        backend._set_sequence_number_for_group()
        self.assertEqual(backend._get_sequence_number_for_group(), 123)

        group.monitored_barrier(timeout, True)
        self.assertEqual(backend.calls[-1][0], "monitored_barrier")

        group._register_on_completion_hook(lambda work_info: None)
        self.assertTrue(group._has_hooks())
        self.assertIsNotNone(backend.registered_hook)

        group._wait_for_pending_works()
        group._enable_collectives_timing()
        self.assertEqual(backend.wait_for_pending_works_count, 1)
        self.assertTrue(backend.collectives_timing_enabled)

        store = dist.HashStore()
        split_opts = dist.BackendBase.Options("split")
        split = group.split_group([0], opts=split_opts)
        self.assertEqual(
            split._get_backend(torch.device("cpu")).name(), "split-backend"
        )

        merge = group.merge_remote_group(store, 1)
        self.assertEqual(
            merge._get_backend(torch.device("cpu")).name(), "merged-backend"
        )

        device = torch.device("cpu:0")
        backend.eager_connect_single_device(device)
        self.assertEqual(backend.eager_device, device)

        self.assertEqual(backend.get_error(), ErrorType.SUCCESS)
        self.assertTrue(backend.supports_tensor_alloc(device))
        self.assertEqual(backend.tensor_alloc_device_idx, device)

        allocated = backend.allocate_tensor(
            4,
            dtype=torch.float64,
            device=torch.device("cpu"),
        )
        self.assertEqual(allocated.shape, (4,))
        self.assertEqual(allocated.dtype, torch.float64)
        self.assertEqual(backend.allocate_args, (4, torch.float64, torch.device("cpu")))

        backend.suspend()
        backend.resume()
        self.assertTrue(backend.suspended)
        self.assertTrue(backend.resumed)
        self.assertEqual(backend.memory_stats(), {"allocated": 7})

        group.abort()
        group.shutdown()
        self.assertTrue(backend.aborted)
        self.assertTrue(backend.shut_down)

    @unittest.skipUnless(TEST_CUDA and dist.is_nccl_available(), "needs CUDA and NCCL")
    @parametrize("symmetric", [False, True])
    @parametrize("wrapped", [False, True])
    def test_new_mem_pool_segments(self, symmetric, wrapped) -> None:
        backend = SegmentBackend()
        if wrapped and not dist.is_gloo_available():
            self.skipTest("requires Gloo for ProcessGroupWrapper")
        pool_backend = _ProcessGroupWrapper(backend, backend) if wrapped else backend
        group = create_cuda_process_group(pool_backend)
        excluded = SegmentBackend()
        other = create_cuda_process_group(excluded)
        msg = "(?s)does not support getMemAllocator.*Pass allocator="
        with self.assertRaisesRegex(RuntimeError, msg):
            dist._new_mem_pool([group], symmetric=symmetric)
        # The memory comes from an nccl2 backend that has no communicator.
        opts = dist.ProcessGroupNCCL2.Options()
        opts.lazy_init = True
        memory = dist.ProcessGroupNCCL2(dist.HashStore(), 0, 1, opts).mem_allocator
        pool = dist._new_mem_pool([group], allocator=memory, symmetric=symmetric)
        with torch.cuda.use_mem_pool(pool):
            tensor = torch.empty(1024, device="cuda")
        self.assertEqual(len(backend.segments), 1)
        ((ptr, (size, mode)),) = backend.segments.items()
        segments = [(s["address"], s["total_size"]) for s in pool.snapshot()]
        self.assertEqual(segments, [(ptr, size)])
        self.assertLessEqual(ptr, tensor.data_ptr())
        self.assertLessEqual(tensor.data_ptr() + tensor.nbytes, ptr + size)
        self.assertEqual(mode, symmetric)
        self.assertEqual(excluded.segments, {})
        # The pool must still deregister through a wrapper after its group dies.
        del group, pool_backend
        gc.collect()
        del tensor, pool
        self.assertEqual(backend.segments, {})
        other = create_cuda_process_group(RecordingBackend(0, 1))
        with self.assertRaisesRegex(RuntimeError, "define both _register_segment"):
            dist._new_mem_pool([other], allocator=memory)

    @unittest.skipUnless(TEST_CUDA and dist.is_nccl_available(), "needs CUDA and NCCL")
    @parametrize("symmetric", [False, True])
    def test_new_mem_pool_registration_failure(self, symmetric) -> None:
        class FailingBackend(SegmentBackend):
            def _register_segment(self, ptr, size, symmetric):
                raise RuntimeError("segment registration failed")

        backend = SegmentBackend()
        failing = FailingBackend()
        # Backends register in group name order, not in the order given.
        groups = [
            create_cuda_process_group(failing, "b"),
            create_cuda_process_group(backend, "a"),
        ]
        opts = dist.ProcessGroupNCCL2.Options()
        opts.lazy_init = True
        memory = dist.ProcessGroupNCCL2(dist.HashStore(), 0, 1, opts).mem_allocator
        pool = dist._new_mem_pool(groups, allocator=memory, symmetric=symmetric)
        with torch.cuda.use_mem_pool(pool):
            with self.assertRaisesRegex(RuntimeError, "segment registration failed"):
                torch.empty(1024, device="cuda")
        calls = backend.segment_calls
        self.assertEqual(len(calls), 2)
        ptr = calls[0][1]
        self.assertEqual(calls, [("register", ptr), ("deregister", ptr)])
        self.assertEqual(failing.segment_calls, [("deregister", ptr)])

    @unittest.skipUnless(TEST_CUDA, "needs CUDA")
    @parametrize("symmetric", [False, True])
    def test_new_mem_pool_allocation_failure(self, symmetric) -> None:
        backend = SegmentBackend()
        group = create_cuda_process_group(backend)
        allocations = []
        frees = []

        def allocate(size, device, stream):
            allocations.append(size)
            return None

        def free(ptr, size, device, stream):
            frees.append(ptr)

        inner = torch._C._cuda_createPythonAllocator(allocate, free)
        pool = dist._new_mem_pool([group], allocator=inner, symmetric=symmetric)
        with torch.cuda.use_mem_pool(pool):
            with self.assertRaisesRegex(torch.OutOfMemoryError, "out of memory"):
                torch.empty(1024, device="cuda")
        self.assertGreater(len(allocations), 0)
        self.assertEqual(backend.segments, {})
        del pool, inner
        self.assertEqual(frees, [])

    @unittest.skipUnless(TEST_CUDA, "needs CUDA")
    def test_new_mem_pool_requires_deregistration(self) -> None:
        class MissingDeregistration(RecordingBackend):
            def _register_segment(self, ptr, size, symmetric):
                pass

        backend = MissingDeregistration(0, 1)
        group = create_cuda_process_group(backend)
        inner = torch._C._cuda_createPythonAllocator(
            lambda size, device, stream: None,
            lambda ptr, size, device, stream: None,
        )
        with self.assertRaisesRegex(RuntimeError, "define both _register_segment"):
            dist._new_mem_pool([group], allocator=inner)

    @unittest.skipUnless(TEST_CUDA and dist.is_nccl_available(), "needs CUDA and NCCL")
    @parametrize("symmetric", [False, True])
    @parametrize("rollback", [False, True])
    def test_new_mem_pool_deregistration_failure(self, symmetric, rollback) -> None:
        nccl = ctypes.CDLL(torch._C.__file__)
        if not hasattr(nccl, "ncclMemAlloc") or not hasattr(nccl, "ncclMemFree"):
            self.skipTest("requires exported NCCL allocation functions")
        nccl.ncclMemAlloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        nccl.ncclMemAlloc.restype = ctypes.c_int
        nccl.ncclMemFree.argtypes = [ctypes.c_void_p]
        nccl.ncclMemFree.restype = ctypes.c_int

        class FailingDeregistration(SegmentBackend):
            def __init__(self):
                super().__init__()
                self.deregistrations = 0

            def _deregister_segment(self, ptr):
                self.deregistrations += 1
                raise RuntimeError("segment deregistration failed")

        class FailingRegistration(SegmentBackend):
            def _register_segment(self, ptr, size, symmetric):
                raise RuntimeError("segment registration failed")

        class AllocatorState:
            pass

        state = AllocatorState()
        retained_state = weakref.ref(state)
        frees = []

        def allocate(size, device, stream, state=state):
            ptr = ctypes.c_void_p()
            if nccl.ncclMemAlloc(ctypes.byref(ptr), size) != 0:
                raise RuntimeError("NCCL backing allocation failed")
            return ptr.value

        def free(ptr, size, device, stream, state=state):
            frees.append(ptr)
            if nccl.ncclMemFree(ptr) != 0:
                raise RuntimeError("NCCL backing free failed")

        backend = FailingDeregistration()
        other = FailingRegistration() if rollback else SegmentBackend()
        groups = [
            create_cuda_process_group(backend, "a"),
            create_cuda_process_group(other, "b"),
        ]
        inner = torch._C._cuda_createPythonAllocator(allocate, free)
        pool = dist._new_mem_pool(groups, allocator=inner, symmetric=symmetric)
        with torch.cuda.use_mem_pool(pool):
            if rollback:
                with self.assertRaisesRegex(
                    RuntimeError, "segment registration failed"
                ):
                    torch.empty(1024, device="cuda")
            else:
                tensor = torch.empty(1024, device="cuda")
                del tensor
        del pool, inner, allocate, free, state
        gc.collect()
        # Freed (or rolled back) once, and the failure kept the storage.
        self.assertEqual(backend.deregistrations, 1)
        self.assertEqual(len(backend.segments), 1)
        # The failure does not stop the other backend from deregistering.
        self.assertEqual(other.segment_calls[-1][0], "deregister")
        self.assertEqual(other.segments, {})
        self.assertEqual(frees, [])
        self.assertIsNotNone(retained_state())

    @requires_gloo()
    def test_allocate_tensor_from_cpp(self) -> None:
        # ProcessGroupWrapper forwards allocateTensor to the wrapped backend.
        backend = RecordingBackend(0, 1)
        wrapper = _ProcessGroupWrapper(backend, backend)
        allocated = wrapper.allocate_tensor(
            4, dtype=torch.float64, device=torch.device("cpu")
        )
        self.assertEqual(allocated.shape, (4,))
        self.assertEqual(allocated.dtype, torch.float64)
        self.assertEqual(backend.allocate_args, (4, torch.float64, torch.device("cpu")))


CAPABILITY_PROPERTIES = (
    "supports_splitting",
    "supports_coalescing",
    "_supports_time_estimate",
    "supports_shrinking",
    "supports_reconfigure",
    "supports_window",
    "supports_abort_hooks",
)


class BareBackend(dist.BackendBase):
    """Overrides none of the capability properties or options."""

    def getBackendName(self):
        return "bare-python-backend"


class PropertyOverrideBackend(dist.BackendBase):
    def __init__(self, rank, world):
        super().__init__(rank, world)
        self._options = dist.BackendBase.Options(
            "property-override", timeout=timedelta(seconds=5)
        )

    @property
    def supports_splitting(self):
        return True

    @property
    def supports_coalescing(self):
        return True

    @property
    def _supports_time_estimate(self):
        return True

    @property
    def supports_shrinking(self):
        return True

    @property
    def supports_reconfigure(self):
        return True

    @property
    def supports_window(self):
        return True

    @property
    def supports_abort_hooks(self):
        return True

    @property
    def options(self):
        return self._options


class ClassAttributeOverrideBackend(dist.BackendBase):
    supports_splitting = True
    supports_coalescing = True
    _supports_time_estimate = True
    supports_shrinking = True
    supports_reconfigure = True
    supports_window = True
    supports_abort_hooks = True
    options = dist.BackendBase.Options("class-attribute", timeout=timedelta(seconds=5))


class SuperDelegatingBackend(BareBackend):
    """Overrides that delegate back to the C++ base implementation."""

    def __init__(self, rank, world):
        super().__init__(rank, world)
        self.evaluations = 0

    @property
    def supports_splitting(self):
        self.evaluations += 1
        return not super().supports_splitting

    @property
    def supports_abort_hooks(self):
        return not super().supports_abort_hooks

    @property
    def options(self):
        return super().options


def cpp_property_values(backend):
    """Reads the capability properties through C++ callers of the virtuals
    rather than through Python attribute access on the backend."""
    group = create_process_group(backend)
    # ProcessGroupWrapper forwards these virtuals to the wrapped backend; its
    # constructor doesn't use the gloo helper, so pass the backend itself.
    wrapper = _ProcessGroupWrapper(backend, backend)
    return {
        "supports_splitting": wrapper.supports_splitting,
        "supports_coalescing": wrapper.supports_coalescing,
        "_supports_time_estimate": wrapper._supports_time_estimate,
        "supports_shrinking": wrapper.supports_shrinking,
        "supports_reconfigure": group.supports_reconfigure,
        "supports_window": group.supports_window,
        "supports_abort_hooks": group.supports_abort_hooks,
    }, wrapper


class TestPyBackendPropertyOverrides(TestCase):
    def test_no_overrides_use_base_defaults(self) -> None:
        backend = BareBackend(0, 1)
        for attr in CAPABILITY_PROPERTIES:
            with self.subTest(attr=attr):
                self.assertFalse(getattr(backend, attr))
        with self.assertRaisesRegex(
            RuntimeError, "does not implement getBackendOptions"
        ):
            backend.options

    @requires_gloo()
    def test_no_overrides_use_base_defaults_from_cpp(self) -> None:
        backend = BareBackend(0, 1)
        values, wrapper = cpp_property_values(backend)
        self.assertEqual(values, dict.fromkeys(CAPABILITY_PROPERTIES, False))
        with self.assertRaisesRegex(
            RuntimeError, "does not implement getBackendOptions"
        ):
            wrapper.options

    def test_no_overrides_split_group_reads_options(self) -> None:
        # ProcessGroup::splitGroup reads the parent's options from C++ when no
        # opts are passed.
        group = create_process_group(BareBackend(0, 1))
        with self.assertRaisesRegex(
            RuntimeError, "does not implement getBackendOptions"
        ):
            group.split_group([0])

    @requires_gloo()
    def test_overrides_honored_from_cpp(self) -> None:
        for cls, name in (
            (PropertyOverrideBackend, "property-override"),
            (ClassAttributeOverrideBackend, "class-attribute"),
        ):
            with self.subTest(cls=cls.__name__):
                backend = cls(0, 1)
                for attr in CAPABILITY_PROPERTIES:
                    self.assertTrue(getattr(backend, attr))
                values, wrapper = cpp_property_values(backend)
                self.assertEqual(values, dict.fromkeys(CAPABILITY_PROPERTIES, True))
                self.assertEqual(wrapper.options.backend, name)

    @requires_gloo()
    def test_override_delegating_to_super(self) -> None:
        # super() means Backend's implementation, evaluated once, whether the
        # property is read from Python or from C++.
        backend = SuperDelegatingBackend(0, 1)
        self.assertTrue(backend.supports_splitting)
        self.assertEqual(backend.evaluations, 1)
        values, wrapper = cpp_property_values(backend)
        self.assertTrue(values["supports_splitting"])
        self.assertEqual(backend.evaluations, 2)
        self.assertTrue(backend.supports_abort_hooks)
        self.assertTrue(values["supports_abort_hooks"])
        with self.assertRaisesRegex(
            RuntimeError, "does not implement getBackendOptions"
        ):
            wrapper.options

    @requires_gloo()
    def test_python_subclass_of_cpp_backend(self) -> None:
        # Inheriting from or calling super() on a C++ backend's property
        # reaches the C++ subclass's override, not Backend's.
        from torch._C._distributed_c10d import ProcessGroupGloo

        class InheritingGloo(ProcessGroupGloo):
            pass

        class NegatingGloo(ProcessGroupGloo):
            @property
            def supports_splitting(self):
                return not super().supports_splitting

        gloo_value = ProcessGroupGloo(dist.HashStore(), 0, 1).supports_splitting
        self.assertTrue(gloo_value)
        self.assertEqual(
            InheritingGloo(dist.HashStore(), 0, 1).supports_splitting, gloo_value
        )
        self.assertEqual(
            NegatingGloo(dist.HashStore(), 0, 1).supports_splitting, not gloo_value
        )


class SplittableBackend(dist.BackendBase):
    """Minimal backend that only declares supports_splitting."""

    def getBackendName(self):
        return "splittable-python-backend"

    @property
    def supports_splitting(self):
        return True

    def allreduce(self, tensor_list, opts):
        for tensor in tensor_list:
            tensor.add_(1)
        future = torch.futures.Future()
        future.set_result(tensor_list)
        return _create_work_from_future(future)

    def split(self, store, ranks, opts):
        return SplittableBackend(ranks.index(self.rank()), len(ranks))


class FieldOptions(dist.BackendBase.Options):
    def __init__(self, value):
        super().__init__("field-options")
        self.value = value


class SlotOptions(dist.BackendBase.Options):
    __slots__ = ("value", "unset")

    def __init__(self, value):
        super().__init__("slot-options")
        self.value = value


class CustomCopyOptions(FieldOptions):
    def __copy__(self):
        copied = super().__copy__()
        copied.value += 1
        return copied


class SelfCopyOptions(FieldOptions):
    def __copy__(self):
        return self


class SlicingCopyOptions(FieldOptions):
    def __copy__(self):
        return dist.BackendBase.Options(self)


class OptionsBackend(SplittableBackend):
    """Exposes options built by make_options and records split's options."""

    def __init__(self, rank, size, make_options):
        super().__init__(rank, size)
        self.make_options = make_options
        self.split_opts = None
        self.merge_opts = None

    @property
    def options(self):
        return self.make_options()

    def split(self, store, ranks, opts):
        self.split_opts = opts
        return super().split(store, ranks, opts)

    def merge(self, store, opts, rank, size):
        self.merge_opts = opts
        return SplittableBackend(rank, size)


@instantiate_parametrized_tests
class TestPyBackendOptions(TestCase):
    def test_copy_base_options(self) -> None:
        opts = dist.BackendBase.Options("base", timedelta(seconds=7))
        opts.group_desc = "desc"
        opts.global_ranks_in_group = [3, 4]
        copied = copy.copy(opts)
        self.assertIs(type(copied), dist.BackendBase.Options)
        self.assertIsNot(copied, opts)
        self.assertEqual(copied.backend, "base")
        self.assertEqual(copied._timeout, timedelta(seconds=7))
        self.assertEqual(copied.group_desc, "desc")
        self.assertEqual(copied.global_ranks_in_group, [3, 4])

    def test_copy_python_options(self) -> None:
        opts = FieldOptions([1])
        opts.group_desc = "desc"
        copied = copy.copy(opts)
        self.assertIs(type(copied), FieldOptions)
        self.assertIsNot(copied, opts)
        # Shallow, like copy.copy of a plain Python object.
        self.assertIs(copied.value, opts.value)
        self.assertEqual(copied.backend, "field-options")
        self.assertEqual(copied.group_desc, "desc")
        copied.group_desc = "other"
        self.assertEqual(opts.group_desc, "desc")

    def test_deepcopy_python_options(self) -> None:
        opts = FieldOptions([1])
        opts.global_ranks_in_group = [2]
        opts.self_ref = opts
        copied = copy.deepcopy(opts)
        self.assertIs(type(copied), FieldOptions)
        self.assertEqual(copied.value, [1])
        self.assertIsNot(copied.value, opts.value)
        self.assertIs(copied.self_ref, copied)
        self.assertEqual(copied.global_ranks_in_group, [2])

    def test_copy_slotted_python_options(self) -> None:
        opts = SlotOptions([1])
        copied = copy.copy(opts)
        self.assertIs(type(copied), SlotOptions)
        self.assertIs(copied.value, opts.value)
        self.assertFalse(hasattr(copied, "unset"))
        deep = copy.deepcopy(opts)
        self.assertEqual(deep.value, [1])
        self.assertIsNot(deep.value, opts.value)

    def test_copy_ignores_pickle_state_hooks(self) -> None:
        class StateOptions(FieldOptions):
            def __getstate__(self):
                raise AssertionError("__getstate__ called")

            def __setstate__(self, state):
                raise AssertionError("__setstate__ called")

        opts = StateOptions([1])
        self.assertIs(copy.copy(opts).value, opts.value)
        self.assertEqual(copy.deepcopy(opts).value, [1])

    def test_deepcopy_base_options(self) -> None:
        opts = dist.BackendBase.Options("base")
        opts.group_desc = "desc"
        copied = copy.deepcopy(opts)
        self.assertIs(type(copied), dist.BackendBase.Options)
        self.assertIsNot(copied, opts)
        self.assertEqual(copied.group_desc, "desc")

    def test_copy_constructor(self) -> None:
        opts = FieldOptions(1)
        opts.group_desc = "desc"
        copied = dist.BackendBase.Options(opts)
        self.assertIs(type(copied), dist.BackendBase.Options)
        self.assertEqual(copied.backend, "field-options")
        self.assertEqual(copied.group_desc, "desc")
        with self.assertRaisesRegex(TypeError, "incompatible constructor"):
            dist.BackendBase.Options(other=opts)

    def test_split_group_python_options(self) -> None:
        parent_opts = FieldOptions(1)
        backend = OptionsBackend(0, 1, lambda: parent_opts)
        create_process_group(backend).split_group([0])
        child_opts = backend.split_opts
        self.assertIs(type(child_opts), FieldOptions)
        self.assertIsNot(child_opts, parent_opts)
        self.assertEqual(child_opts.value, 1)
        # splitGroup writes the child's group name into its copy only.
        self.assertNotEqual(child_opts.group_name, parent_opts.group_name)

    def test_split_group_slotted_python_options(self) -> None:
        backend = OptionsBackend(0, 1, lambda: SlotOptions(2))
        create_process_group(backend).split_group([0])
        self.assertIs(type(backend.split_opts), SlotOptions)
        self.assertEqual(backend.split_opts.value, 2)

    def test_split_group_temporary_python_options(self) -> None:
        # Only C++ references the options and their copy, so their Python
        # objects must be kept alive to preserve the attributes.
        backend = OptionsBackend(0, 1, lambda: FieldOptions(2))
        create_process_group(backend).split_group([0])
        self.assertIs(type(backend.split_opts), FieldOptions)
        self.assertEqual(backend.split_opts.value, 2)

    def test_split_group_releases_python_options(self) -> None:
        refs = []

        def make_options():
            opts = FieldOptions(2)
            refs.append(weakref.ref(opts))
            return opts

        backend = OptionsBackend(0, 1, make_options)
        group = create_process_group(backend)
        group.split_group([0])
        refs.append(weakref.ref(backend.split_opts))
        del group, backend
        gc.collect()
        self.assertEqual([ref() for ref in refs], [None, None])

    def test_split_group_custom_copy(self) -> None:
        parent_opts = CustomCopyOptions(1)
        parent_opts.global_ranks_in_group = [5]
        backend = OptionsBackend(0, 1, lambda: parent_opts)
        create_process_group(backend).split_group([0])
        self.assertIs(type(backend.split_opts), CustomCopyOptions)
        self.assertEqual(backend.split_opts.value, 2)
        self.assertEqual(backend.split_opts.global_ranks_in_group, [5])
        self.assertEqual(parent_opts.value, 1)

    def test_split_group_explicit_python_options(self) -> None:
        backend = OptionsBackend(0, 1, lambda: FieldOptions(1))
        opts = FieldOptions(3)
        create_process_group(backend).split_group([0], opts=opts)
        self.assertIs(type(backend.split_opts), FieldOptions)
        self.assertIsNot(backend.split_opts, opts)
        self.assertEqual(backend.split_opts.value, 3)
        refs = [weakref.ref(opts), weakref.ref(backend.split_opts)]
        del opts, backend
        gc.collect()
        self.assertEqual([ref() for ref in refs], [None, None])

    def test_merge_remote_group_python_options(self) -> None:
        parent_opts = FieldOptions(4)
        backend = OptionsBackend(0, 1, lambda: parent_opts)
        create_process_group(backend).merge_remote_group(dist.HashStore(), 1)
        self.assertIs(type(backend.merge_opts), FieldOptions)
        self.assertIsNot(backend.merge_opts, parent_opts)
        self.assertEqual(backend.merge_opts.value, 4)

    def test_split_group_none_options(self) -> None:
        # None options mean defaults; splitGroup must not dereference null.
        backend = OptionsBackend(0, 1, lambda: None)
        create_process_group(backend).split_group([0])
        self.assertIs(type(backend.split_opts), dist.BackendBase.Options)
        self.assertEqual(backend.split_opts.backend, "splittable-python-backend")
        self.assertEqual(backend.split_opts._timeout, timedelta(minutes=30))

    def test_merge_remote_group_none_options(self) -> None:
        backend = OptionsBackend(0, 1, lambda: None)
        timeout = timedelta(seconds=7)
        create_process_group(backend).merge_remote_group(dist.HashStore(), 1, timeout)
        self.assertIs(type(backend.merge_opts), dist.BackendBase.Options)
        self.assertEqual(backend.merge_opts.backend, "splittable-python-backend")
        self.assertEqual(backend.merge_opts._timeout, timeout)

    @parametrize("cls", [SelfCopyOptions, SlicingCopyOptions])
    def test_split_group_bad_copy(self, cls) -> None:
        parent_opts = cls(1)
        parent_opts.group_name = "parent"
        backend = OptionsBackend(0, 1, lambda: parent_opts)
        with self.assertRaisesRegex(TypeError, "must return a new instance"):
            create_process_group(backend).split_group([0])
        self.assertIsNone(backend.split_opts)
        self.assertEqual(parent_opts.group_name, "parent")

    @requires_gloo()
    def test_copy_cpp_subclass_options(self) -> None:
        opts = dist.ProcessGroupGloo._Options()
        opts._threads = 3
        copied = copy.copy(opts)
        self.assertIs(type(copied), dist.ProcessGroupGloo._Options)
        self.assertIsNot(copied, opts)
        self.assertEqual(copied._threads, 3)
        deep = copy.deepcopy(opts)
        self.assertIs(type(deep), dist.ProcessGroupGloo._Options)
        self.assertEqual(deep._threads, 3)

    @requires_gloo()
    def test_copy_python_subclass_of_cpp_options(self) -> None:
        # clone() would slice to the C++ type, so copying raises instead.
        class GlooSubclassOptions(dist.ProcessGroupGloo._Options):
            pass

        with self.assertRaisesRegex(TypeError, "must return a new instance"):
            copy.copy(GlooSubclassOptions())
        with self.assertRaisesRegex(TypeError, "must return a new instance"):
            copy.deepcopy(GlooSubclassOptions())


class TestPyBackendSplitGroup(TestCase):
    def test_split_group(self) -> None:
        dist.Backend.register_backend(
            "pybackend_split",
            lambda opts, pg_options: SplittableBackend(
                opts.group_rank, opts.group_size
            ),
            extended_api=True,
            devices=["cpu"],
        )
        dist.init_process_group(
            "pybackend_split", rank=0, world_size=2, store=FakeStore()
        )
        try:
            # Without pg_options, ProcessGroup::splitGroup reads the parent's
            # options from C++; the backend doesn't define them.
            with self.assertRaisesRegex(
                RuntimeError, "does not implement getBackendOptions"
            ):
                dist.split_group(split_ranks=[[0]])
            split = dist.split_group(
                split_ranks=[[0]],
                pg_options=dist.BackendBase.Options("pybackend_split"),
            )
            backend = split._get_backend(torch.device("cpu"))
            self.assertIsInstance(backend, SplittableBackend)
            self.assertEqual(split.size(), 1)
            t = torch.zeros(2)
            dist.all_reduce(t, group=split)
            self.assertEqual(t, torch.ones(2))
        finally:
            dist.destroy_process_group()


class TestPyBackendProcessGroup(MultiProcessTestCase):
    def setUp(self):
        super().setUp()
        self._spawn_processes()

    def tearDown(self):
        super().tearDown()
        try:
            os.remove(self.file_name)
        except OSError:
            pass

    @staticmethod
    def create_backend(store, group_rank, group_size, timeout):
        return RecordingBackend(group_rank, group_size, "registered-python-backend")

    def test_init_process_group_with_pybackend(self):
        dist.Backend.register_backend(
            "pybackend", TestPyBackendProcessGroup.create_backend, devices=["cpu"]
        )

        os.environ["MASTER_ADDR"] = "localhost"
        os.environ["MASTER_PORT"] = "6789"
        dist.init_process_group("pybackend", rank=self.rank, world_size=self.world_size)

        pg = _get_default_group()
        backend = pg._get_backend(torch.device("cpu"))
        self.assertIsInstance(backend, dist.BackendBase)
        self.assertNotIsInstance(backend, dist.ProcessGroup)
        self.assertEqual(backend.name(), "registered-python-backend")

        allreduce_tensor = torch.zeros(2)
        dist.all_reduce(allreduce_tensor)
        self.assertEqual(allreduce_tensor, torch.full((2,), 2.0))

        # Non-standard methods are reached through the backend object.
        backend_impl = dist.get_backend_impl()
        self.assertIs(backend_impl, backend)
        self.assertIs(dist.get_backend_impl(pg, torch.device("cpu")), backend)
        self.assertEqual(backend_impl.custom_method(41), 42)
        self.assertEqual(backend.calls[-1], ("custom_method", 41))

        sync_tensor = torch.zeros(2)
        dist.all_reduce(sync_tensor, async_op=False)
        self.assertEqual(sync_tensor, torch.full((2,), 2.0))

        async_tensor = torch.zeros(2)
        work = dist.all_reduce(async_tensor, async_op=True)
        self.assertIsNotNone(work)
        work.wait()
        self.assertEqual(async_tensor, torch.full((2,), 2.0))

        future_tensor = torch.ones(2)
        work = dist.all_reduce(future_tensor, async_op=True)
        fut = work.get_future()
        fut.wait()
        self.assertEqual(future_tensor, torch.full((2,), 3.0))

        async_tensors = [torch.zeros(2) for _ in range(4)]
        works = [dist.all_reduce(t, async_op=True) for t in async_tensors]
        for w in works:
            w.wait()
        for t in async_tensors:
            self.assertEqual(t, torch.full((2,), 2.0))

        peer = (self.rank + 1) % self.world_size
        send_tensor = torch.zeros(2)
        recv_tensor = torch.zeros(2)
        works = dist.batch_isend_irecv(
            [
                dist.P2POp(dist.isend, send_tensor, peer),
                dist.P2POp(dist.irecv, recv_tensor, peer),
            ]
        )
        for work in works:
            work.wait()

        self.assertEqual(backend.start_coalescing_count, 1)
        self.assertEqual(backend.end_coalescing_count, 1)
        self.assertEqual(send_tensor, torch.ones(2))
        self.assertEqual(recv_tensor, torch.full((2,), 2.0))

        dist.destroy_process_group()


if __name__ == "__main__":
    run_tests()
