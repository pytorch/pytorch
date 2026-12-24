# Copyright (c) Meta Platforms, Inc. and affiliates
# Owner(s): ["oncall: distributed"]

import contextlib
import copy
import functools
import importlib
import os
import sys
import tempfile
import unittest
import uuid
from contextlib import ExitStack
from unittest.mock import patch

import torch
import torch._dynamo
import torch._dynamo.testing
import torch.compiler.config
import torch.distributed as dist
import torch.distributed._functional_collectives as funcol
import torch.nn as nn
from torch._C import FileCheck
from torch._dynamo.functional_export import dynamo_graph_capture_for_export
from torch._dynamo.testing import AotEagerAndRecordGraphs
from torch._functorch._aot_autograd.autograd_cache import check_cacheable
from torch._functorch.aot_autograd import aot_export_joint_with_descriptors
from torch._guards import tracing
from torch._inductor.utils import run_and_get_triton_code
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    checkpoint_wrapper,
    CheckpointImpl,
)
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.tensor import (
    DeviceMesh,
    distribute_module,
    distribute_tensor,
    DTensor,
    Partial,
    Replicate,
    Shard,
)
from torch.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta
from torch.distributed.tensor._redistribute import redistribute_local_tensor
from torch.distributed.tensor.parallel import (
    ColwiseParallel,
    loss_parallel,
    parallelize_module,
    PrepareModuleInput,
    PrepareModuleOutput,
    RowwiseParallel,
)
from torch.distributed.tensor.placement_types import _StridedShard, Placement
from torch.fx.experimental.proxy_tensor import make_fx
from torch.testing._internal.common_device_type import skipXPUIf
from torch.testing._internal.common_distributed import skip_if_lt_x_gpu
from torch.testing._internal.common_fsdp import get_devtype
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    IS_LINUX,
    parametrize,
    run_tests,
    skipIfHpu,
    skipIfTorchDynamo,
    skipIfXpu,
    TEST_WITH_SLOW,
    TEST_XPU,
)
from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorTestBase,
    MLPModule,
    with_comms,
)
from torch.testing._internal.distributed.fake_pg import FakeStore
from torch.testing._internal.inductor_utils import HAS_CPU, HAS_GPU
from torch.testing._internal.two_tensor import TwoTensor
from torch.utils.checkpoint import checkpoint


dev_type = torch.device(get_devtype())


class PytreeTuple(torch._custom_class_base.CustomClassBase):
    """
    Tuple-like values that are treated as leaves of a PyTree.
    """

    def __init__(self, *values):
        self._values = tuple(values)

    def __repr__(self):
        pr = repr(self._values)[1:-1]
        return f"{type(self).__name__}({pr})"

    def __getitem__(self, i):
        return self._values[i]

    def __iter__(self):
        return iter(self._values)

    def __len__(self):
        return len(self._values)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, self.__class__):
            return self._values == other._values
        elif isinstance(other, tuple):
            return self._values == other
        return False

    def __hash__(self) -> int:
        return hash(self._values)

    def __add__(self, other):
        if isinstance(other, (self.__class__, tuple)):
            return self.__class__(*self, *other)
        raise NotImplementedError(type(other))

    def __radd__(self, other):
        if isinstance(other, (self.__class__, tuple)):
            return self.__class__(*other, *self)
        raise NotImplementedError(type(other))

    def index(self, value):
        return self._values.index(value)

    def count(self, value):
        return self._values.count(value)

    def __fx_repr__(self) -> tuple[str, dict[str, type]]:
        # Return a repr string that can reconstruct this object and the types needed
        # Collect all types used in the values
        types_dict: dict[str, type] = {"PytreeTuple": PytreeTuple}
        for val in self._values:
            val_type = type(val)
            types_dict[val_type.__name__] = val_type
            # Also handle nested types (e.g., Shard inside a list)
            if hasattr(val, "__iter__") and not isinstance(val, str):
                for item in val:
                    item_type = type(item)
                    types_dict[item_type.__name__] = item_type
        return repr(self), types_dict


# Register PytreeTuple as an opaque value type to enable Dynamo to handle
# instances created during tracing
from torch._library.opaque_object import MemberType, register_custom_class


register_custom_class(
    PytreeTuple,
    typ="constant",
    members={
        "__getitem__": MemberType.USE_REAL,
        "__iter__": MemberType.USE_REAL,
        "__len__": MemberType.USE_REAL,
        "__eq__": MemberType.USE_REAL,
        "__hash__": MemberType.USE_REAL,
    },
)


class SimpleModel(nn.Module):
    def __init__(self, device):
        super().__init__()
        self.mlp_0 = MLPModule(device)
        self.mlp_1 = MLPModule(device)

    def forward(self, input):
        return self.mlp_1(self.mlp_0(input))


def extract_graph(fx_g, _, graph_cell):
    graph_cell[0] = fx_g.code
    return fx_g


# Make a custom compiler that runs aot autograd but extracts the fw graph
fw_graph_cell = [None]
bw_graph_cell = [None]
fw_compiler = functools.partial(extract_graph, graph_cell=fw_graph_cell)
bw_compiler = functools.partial(extract_graph, graph_cell=bw_graph_cell)

from functorch.compile import min_cut_rematerialization_partition
from torch._dynamo.backends.common import aot_autograd


aot_eager_graph = aot_autograd(
    fw_compiler=fw_compiler,
    bw_compiler=bw_compiler,
    partition_fn=min_cut_rematerialization_partition,
)

device_type = (
    acc.type if (acc := torch.accelerator.current_accelerator(True)) else "cpu"
)


def _apply_sharding(mod: nn.Module, shard_dim: int, device_mesh: DeviceMesh):
    """
    Shards on the given dimension if possible, else replicate
    Args:
        mod: (nn.Module) Module to shard or replicate
        shard_dim: (int) Dimension to shard on if possible
        device_mesh: (DeviceMesh) 1D Device Mesh

    Returns:
        Sharded DTensor
    """

    def shard_module_params(name, module, device_mesh):
        for name, param in module.named_parameters():
            placement = Replicate()
            if shard_dim < len(param.size()):
                placement = Shard(shard_dim)
            dist_param = torch.nn.Parameter(
                distribute_tensor(param, device_mesh, [placement])
            )
            name = name.split(".")[-1]
            module.register_parameter(name, dist_param)

    sharded_mod = distribute_module(mod, device_mesh, shard_module_params)
    return sharded_mod


@instantiate_parametrized_tests
class TestDTensorCompile(torch._dynamo.test_case.TestCase):
    def setUp(self):
        super().setUp()
        torch._dynamo.config.canonicalize_output_graph_node_order = False
        fake_store = FakeStore()
        dist.init_process_group(
            "fake", store=fake_store, rank=0, world_size=self.world_size
        )

    def tearDown(self):
        torch._dynamo.config.canonicalize_output_graph_node_order = True
        super().tearDown()
        dist.destroy_process_group()

    @property
    def device_type(self) -> str:
        return device_type

    @property
    def world_size(self) -> int:
        return 2

    def test_dtensor_basic(self):
        mesh = DeviceMesh(self.device_type, torch.arange(self.world_size))

        @torch.compile(backend="aot_eager", fullgraph=True)
        def fn(x):
            return x * x + 2

        param = torch.randn(4, 4, requires_grad=True)
        x = DTensor.from_local(param, mesh, [Shard(0)], run_check=False)

        res = fn(x)
        res.to_local().sum().backward()

    def test_batch_norm_backward_frozen_input(self):
        # The input needs no grad, so the BatchNorm backward runs with
        # output_mask[0] False and must not produce a grad_input (the sharding
        # strategy gives it no spec).
        mesh = DeviceMesh(self.device_type, torch.arange(self.world_size))

        def make_mod(train):
            torch.manual_seed(0)
            mod = nn.BatchNorm2d(4).train(train)
            for name in ("weight", "bias"):
                param = getattr(mod, name).detach()
                setattr(
                    mod,
                    name,
                    nn.Parameter(distribute_tensor(param, mesh, [Shard(0)])),
                )
            mod.running_mean = distribute_tensor(mod.running_mean, mesh, [Replicate()])
            mod.running_var = distribute_tensor(mod.running_var, mesh, [Replicate()])
            return mod

        x = distribute_tensor(torch.randn(2, 4, 3, 3), mesh, [Shard(1)])
        for train in (True, False):
            ref_mod, mod = make_mod(train), make_mod(train)
            ref_mod(x).sum().backward()
            torch.compile(mod, backend="aot_eager", fullgraph=True)(x).sum().backward()
            for name in ("weight", "bias"):
                ref_grad = getattr(ref_mod, name).grad
                grad = getattr(mod, name).grad
                self.assertEqual(grad.full_tensor(), ref_grad.full_tensor())
            torch._dynamo.reset()

    def test_to_local_backward_unbacked_symbolic_stride(self):
        mesh = DeviceMesh(self.device_type, torch.arange(self.world_size))
        local = torch.randn(8, 8, device=self.device_type, requires_grad=True)
        x = DTensor.from_local(local, mesh, [Shard(0)], run_check=False)
        torch._dynamo.decorators.mark_unbacked(x, 0, hint_override=x.shape[0])
        torch._dynamo.decorators.mark_unbacked(x, 1, hint_override=x.shape[1])

        @torch.compile(backend="aot_eager", fullgraph=True)
        def fn(x):
            return (x.to_local() * 2).sum()

        fn(x).backward()
        self.assertEqual(local.grad, torch.full_like(local, 2))

    @parametrize("style", ["colwise", "rowwise"])
    def test_tp_linear_3d_input_dynamic_backward(self, style):
        # https://github.com/pytorch/pytorch/issues/201624: tracing the backward
        # of a TP linear on a 3D input used to recurse forever while resolving
        # the untracked global sizes that sharding propagation creates.
        mesh = DeviceMesh(self.device_type, torch.arange(self.world_size))
        if style == "colwise":
            parallel_style, in_dim = ColwiseParallel(), 8
        else:
            parallel_style, in_dim = RowwiseParallel(), 8 // self.world_size
        linear = nn.Linear(8, 8, bias=False, device=self.device_type)
        parallelize_module(linear, mesh, parallel_style)
        compiled = torch.compile(linear, backend="aot_eager", dynamic=True)
        for seq_len in (4, 6):
            x = torch.randn(2, seq_len, in_dim, device=self.device_type)
            x_ref = x.clone().requires_grad_()
            x.requires_grad_()
            linear(x_ref).sum().backward()
            compiled(x).sum().backward()
            self.assertEqual(x.grad, x_ref.grad)

    @torch._dynamo.config.patch(capture_dynamic_output_shape_ops=True)
    def test_unbacked_global_size_no_tangent_dependency(self):
        # The unbacked size u0 of a forward output is first seen on its tangent.
        # The untracked global size DTensor computes for z must still resolve
        # to the forward value, or the forward graph depends on a tangent.
        mesh = DeviceMesh(self.device_type, torch.arange(self.world_size))

        def fn(x, w):
            dt = DTensor.from_local(x[x > 0], mesh, [Replicate()], run_check=False)
            z = dt.view(-1, 1)
            return z.to_local() * w.sum(), torch.zeros(z.shape)

        x = torch.randn(16, device=self.device_type, requires_grad=True)
        w = torch.randn(3, device=self.device_type, requires_grad=True)
        x_ref = x.detach().clone().requires_grad_()
        w_ref = w.detach().clone().requires_grad_()
        out, zeros = torch.compile(fn, backend="aot_eager", fullgraph=True)(x, w)
        out_ref, zeros_ref = fn(x_ref, w_ref)
        self.assertEqual(out, out_ref)
        self.assertEqual(zeros, zeros_ref)
        out.sum().backward()
        out_ref.sum().backward()
        self.assertEqual(x.grad, x_ref.grad)
        self.assertEqual(w.grad, w_ref.grad)

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    def test_dtensor_unbacked_rebuilt_sym_max_inductor(self):
        # Sharding propagation computes global strides like Max(1, u0) with
        # proxy tracing disabled, so make_fx rebuilds them from their sympy
        # expression; the rebuilt node must be one Inductor can lower.
        mesh = DeviceMesh(self.device_type, torch.arange(self.world_size))
        local = torch.randn(8, 4, device=self.device_type, requires_grad=True)
        local_ref = local.detach().clone().requires_grad_()

        def fn(x):
            return (x @ x.t()).to_local()

        def make_input(t):
            x = DTensor.from_local(t, mesh, [Shard(1)], run_check=False)
            torch._dynamo.decorators.mark_unbacked(x, 0, hint_override=x.shape[0])
            torch._dynamo.decorators.mark_unbacked(x, 1, hint_override=x.shape[1])
            return x

        ref = fn(make_input(local_ref))
        res = torch.compile(fn, backend="inductor", fullgraph=True)(make_input(local))
        self.assertEqual(res, ref)
        ref.sum().backward()
        res.sum().backward()
        self.assertEqual(local.grad, local_ref.grad)

    def test_compile_waits_act_nested_in_dtensor_local_tensor(self):
        # Regression test for https://github.com/pytorch/pytorch/issues/180614.
        # AOTAutograd must resolve AsyncCollectiveTensors (ACTs) nested in
        # ``DTensor._local_tensor`` (e.g. from ``redistribute(async_op=True)``
        # or FSDP2's async all-gather) before tracing and again before runtime
        # execution. Otherwise inductor can read an in-flight collective.
        from torch.distributed._functional_collectives import AsyncCollectiveTensor

        mesh = DeviceMesh(self.device_type, torch.arange(self.world_size))
        cnt = torch._dynamo.testing.CompileCounterWithBackend("inductor")

        @torch.compile(backend=cnt, fullgraph=True)
        def fn(x):
            return x + 1

        def make_dtensor_with_act_local():
            dt = DTensor.from_local(
                torch.randn(4, 4, device=self.device_type),
                mesh,
                [Replicate()],
                run_check=False,
            )
            dt._local_tensor = AsyncCollectiveTensor(dt._local_tensor.clone())
            return dt

        wait_calls = []
        orig_wait_tensor = funcol.wait_tensor

        def counting_wait_tensor(t):
            wait_calls.append(1)
            return orig_wait_tensor(t)

        with patch.object(funcol, "wait_tensor", counting_wait_tensor):
            # Warmup compiles through Python dispatch (which waits); clear the
            # counter so we measure only the compiled runtime path.
            fn(make_dtensor_with_act_local())
            wait_calls.clear()

            dt = make_dtensor_with_act_local()
            self.assertFalse(dt._local_tensor.completed)
            fn(dt)

        self.assertEqual(cnt.frame_count, 1)
        self.assertGreaterEqual(
            len(wait_calls),
            1,
            "compiled graph must wait the AsyncCollectiveTensor nested in "
            "DTensor._local_tensor",
        )
        self.assertTrue(dt._local_tensor.completed)

    def test_async_collective_tensor_nested_in_dtensor_reuses(self):
        # FSDP+TP motivating case for the ACT guard relaxation: a DTensor whose
        # _local_tensor alternates between an AsyncCollectiveTensor (async
        # all-gather output) and the resolved plain Tensor must reuse the
        # compiled graph. The recursion into _local_tensor re-enters
        # VariableBuilder.wrap_tensor, hits is_polymorphic_act, and relaxes the
        # inner guard via UnwrapCollectiveTensorSource, while the outer DTensor
        # guards (TYPE_MATCH, DTENSOR_SPEC_MATCH, requires_grad) do not
        # discriminate on the local's class -- so no recompile on the change.
        from torch.distributed._functional_collectives import AsyncCollectiveTensor

        mesh = DeviceMesh(self.device_type, torch.arange(self.world_size))
        cnt = torch._dynamo.testing.CompileCounterWithBackend("aot_eager")

        @torch.compile(backend=cnt, fullgraph=True)
        def fn(x):
            return x + 1

        def make_dt(act_local):
            dt = DTensor.from_local(
                torch.ones(4, 4, device=self.device_type),
                mesh,
                [Replicate()],
                run_check=False,
            )
            if act_local:
                dt._local_tensor = AsyncCollectiveTensor(dt._local_tensor.clone())
            return dt

        expected = torch.full((4, 4), 2.0, device=self.device_type)
        for i in range(4):
            # Step 0 traces with the ACT local; odd steps resolve to a plain
            # Tensor local before the compiled region.
            out = fn(make_dt(act_local=(i % 2 == 0)))
            self.assertEqual(out.to_local(), expected)
        # ACT and plain-Tensor locals share one compiled graph.
        self.assertEqual(cnt.frame_count, 1)

    def test_direct_aot_dtensor_local_tensor_act_to_plain_no_crash(self):
        # Companion to the wait test above: the crash half of
        # https://github.com/pytorch/pytorch/issues/180614. Direct AOTAutograd
        # entry points do not have Dynamo guards to recompile when a nested ACT
        # input is later a plain tensor. The compiled graph must run on the
        # plain local instead of trying to wait or unwrap it as ACT.
        from torch._functorch.aot_autograd import aot_function
        from torch.distributed._functional_collectives import AsyncCollectiveTensor

        mesh = DeviceMesh(self.device_type, torch.arange(self.world_size))
        compile_calls = 0

        def fw_compiler(gm, example_inputs):
            nonlocal compile_calls
            compile_calls += 1
            return gm

        fn = aot_function(lambda x: x + 1, fw_compiler=fw_compiler)

        # Trace with an ACT-wrapped local so the codegen specializes on it.
        dt_act = DTensor.from_local(
            torch.randn(4, 4, device=self.device_type),
            mesh,
            [Replicate()],
            run_check=False,
        )
        dt_act._local_tensor = AsyncCollectiveTensor(dt_act._local_tensor.clone())
        fn(dt_act)

        # Invoke the same compiled graph with a plain-local DTensor.
        dt_plain = DTensor.from_local(
            torch.randn(4, 4, device=self.device_type),
            mesh,
            [Replicate()],
            run_check=False,
        )
        self.assertNotIsInstance(dt_plain._local_tensor, AsyncCollectiveTensor)
        out = fn(dt_plain)
        self.assertEqual(out.to_local(), dt_plain.to_local() + 1)
        self.assertEqual(compile_calls, 1)

    def test_compile_dtensor_local_tensor_act_backward_passthrough(self):
        # Passthrough forwards preserve ACT wrappers. If nested ACTs are
        # allowed into traced metadata, backward expects an ACT tangent and
        # rejects the plain-local cotangent autograd supplies.
        from torch.distributed._functional_collectives import AsyncCollectiveTensor

        mesh = DeviceMesh(self.device_type, torch.arange(self.world_size))

        @torch.compile(backend="aot_eager", fullgraph=True)
        def fn(x):
            return x

        local = torch.randn(4, 4, device=self.device_type, requires_grad=True)
        dt = DTensor.from_local(local, mesh, [Replicate()], run_check=False)
        dt._local_tensor = AsyncCollectiveTensor(dt._local_tensor.clone())
        out = fn(dt)
        out.to_local().sum().backward()
        self.assertIsNotNone(local.grad)

    @unittest.skipIf(not HAS_GPU, "standalone_compile requires GPU and triton")
    @skipIfXpu(msg="standalone_compile coverage is CUDA-only")
    @skip_if_lt_x_gpu(1)
    @patch.object(torch._inductor.config, "compile_threads", 1)
    def test_aot_standalone_compile_dtensor_to_dtype_layout(self):
        from torch._inductor import standalone_compile

        device = torch.device(self.device_type, 0)
        mesh = DeviceMesh(self.device_type, torch.arange(1))
        index = DTensor.from_local(
            torch.arange(2, device=device, dtype=torch.int64),
            mesh,
            [Replicate()],
            run_check=False,
        )
        rope_cache = DTensor.from_local(
            torch.randn(4, 4, device=device),
            mesh,
            [Replicate()],
            run_check=False,
        )

        def backend(gm, example_inputs):
            return standalone_compile(
                gm,
                example_inputs,
                dynamic_shapes="from_graph",
                options={"config_patches": {}},
                aot=True,
                donate_graph_module=True,
            )

        def index_to(index, rope_cache):
            return rope_cache[index].to(device=device).to_local()

        with torch._dynamo.config.patch(enable_aot_compile=True):
            compiled = torch.compile(index_to, backend=backend, fullgraph=True)
        with torch.inference_mode():
            artifact = compiled.aot_compile(((index, rope_cache), {}))

        self.assertIsNotNone(artifact)

    def _replicated_arange(self, n):
        mesh = DeviceMesh(self.device_type, torch.arange(self.world_size))
        local = torch.arange(float(n), device=self.device_type)
        return DTensor.from_local(local, mesh, [Replicate()], run_check=False)

    def test_aot_compile_dtensor_dynamic_dim(self):
        # https://github.com/pytorch/pytorch/issues/209298: a traced DTensor's
        # shape is symbolic under mark_dynamic, and the flatten ctx AOTAutograd
        # saves with the graph used to hold it.
        from torch._dynamo.aot_compile import AOTCompiledFunction

        def double(x):
            return x * 2

        x4, x7 = self._replicated_arange(4), self._replicated_arange(7)
        torch._dynamo.mark_dynamic(x4, 0, min=2, max=12)
        with torch.inference_mode():
            compiled = torch.compile(double, backend="aot_eager", fullgraph=True)
            compiled = compiled.aot_compile(((x4,), {}))
            data = AOTCompiledFunction.serialize(compiled).serialized_data
            loaded = AOTCompiledFunction.deserialize(data)
            for x in (x4, x7):
                out = loaded(x)
                self.assertEqual(out.placements, x.placements)
                self.assertEqual(out.to_local(), x.to_local() * 2)

    @parametrize("backend", ["aot_eager", "custom"])
    def test_precompile_dtensor_dynamic_dim(self, backend):
        from torch._dynamo.backends.debugging import AOTEagerOutputCode
        from torch.fx.graph import _BoxedCodeGen

        compiled_graphs = []

        def compiler(gm, example_inputs):
            compiled_graphs.append(gm)
            gm.graph.set_codegen(_BoxedCodeGen())
            gm.recompile()
            code = AOTEagerOutputCode(gm=gm)
            code._boxed_call = True
            return code

        custom = backend == "custom"
        if custom:
            backend = aot_autograd(fw_compiler=compiler)
        # A captured function has to live in an importable module.
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        name = f"precompile_dtensor_{uuid.uuid4().hex}"
        with open(os.path.join(tmp, name + ".py"), "w") as f:
            f.write("def double(x):\n    return x * 2\n")
        sys.path.insert(0, tmp)
        self.addCleanup(sys.path.remove, tmp)
        double = importlib.import_module(name).double
        self.addCleanup(sys.modules.pop, name, None)
        paths = {
            "artifact_path": os.path.join(tmp, "m.py"),
            "cache_path": os.path.join(tmp, "m.cache"),
        }

        x4, x7 = self._replicated_arange(4), self._replicated_arange(7)
        torch._dynamo.mark_dynamic(x4, 0, min=2, max=12)
        with torch.inference_mode():
            with torch.compiler.precompile.capture(
                double, backend=backend, **paths
            ) as cap:
                cap(x4)
            self.assertEqual(len(compiled_graphs), int(custom))
            loaded = torch.compiler.precompile.load(*paths.values())
            for x in (x4, x7):
                out = loaded(x)
                self.assertEqual(out.placements, x.placements)
                self.assertEqual(out.to_local(), x.to_local() * 2)
        # The compiler ran at capture only.
        self.assertEqual(len(compiled_graphs), int(custom))

    @unittest.skipIf(
        IS_LINUX or TEST_WITH_SLOW or TEST_XPU,
        "https://github.com/pytorch/pytorch/issues/178745",
    )
    @unittest.skipIf(not torch.accelerator.is_available(), "accelerator not available")
    def test_dtensor_basic_compile(self):
        mesh = DeviceMesh(self.device_type, torch.arange(self.world_size))

        param = torch.randn(4, 4)
        param_x = DTensor.from_local(param, mesh, [Shard(0)], run_check=False)

        class Foo(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.buffer = torch.nn.Buffer(param_x)

            def forward(self, x):
                inter = self.buffer + DTensor.from_local(
                    x, self.buffer.device_mesh, [Shard(0)], run_check=False
                )
                return inter.to_local()

        m = Foo()
        inp = torch.randn(4, 4, dtype=torch.float64)
        backend = AotEagerAndRecordGraphs()
        res = torch.compile(m, backend=backend, fullgraph=True)(inp)
        self.assertEqual(res, m(inp))
        self.assertExpectedInline(
            str(backend.graphs[0].code).strip(),
            """\
def forward(self, L_self_buffers_buffer_ : torch.distributed.tensor.DTensor, L_self_buffers_buffer_device_mesh : torch.distributed.device_mesh.DeviceMesh, L_x_ : torch.Tensor):
    l_self_buffers_buffer_ = L_self_buffers_buffer_
    l_self_buffers_buffer_device_mesh = L_self_buffers_buffer_device_mesh
    l_x_ = L_x_
    from_local = torch.distributed.tensor._api.from_local(l_x_, l_self_buffers_buffer_device_mesh, [torch.distributed.tensor.placement_types.Shard(dim=0)], run_check = False);  l_x_ = l_self_buffers_buffer_device_mesh = None
    inter = l_self_buffers_buffer_ + from_local;  l_self_buffers_buffer_ = from_local = None
    to_local = inter.to_local();  inter = None
    return (to_local,)""",
        )
        self.assertExpectedInline(
            str(backend.fw_graphs[0].code).strip(),
            f"""\
def forward(self, arg0_1, arg1_1, arg2_1, arg3_1):
    _to_copy = torch.ops.aten._to_copy.default(arg3_1, dtype = torch.float64, layout = torch.strided, device = device(type='{self.device_type}', index=0));  arg3_1 = None
    view = torch.ops.aten.view.default(_to_copy, [4, 4]);  _to_copy = None
    add = torch.ops.aten.add.Tensor(arg0_1, view);  arg0_1 = view = None
    view_1 = torch.ops.aten.view.default(add, [4, 4]);  add = None
    return (view_1,)""",
        )

    @unittest.skipIf(IS_LINUX, "https://github.com/pytorch/pytorch/issues/179690")
    @skipIfXpu(msg="AssertionError: torch-xpu-ops: 2958")
    @unittest.skipIf(not torch.accelerator.is_available(), "accelerator not available")
    def test_dtensor_basic_export(self):
        mesh = DeviceMesh(self.device_type, torch.arange(self.world_size))

        param = torch.randn(4, 4)
        param_x = DTensor.from_local(param, mesh, [Shard(0)], run_check=False)

        class Foo(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.buffer = torch.nn.Buffer(param_x)

            def forward(self, x):
                inter = self.buffer + DTensor.from_local(
                    x, mesh, [Shard(0)], run_check=False
                )
                return inter.to_local()

        m = Foo()
        inp = (torch.randn(4, 4, dtype=torch.float64),)

        gm = dynamo_graph_capture_for_export(m)(*inp)
        tracing_context = gm.meta.get("tracing_context", None)

        self.assertExpectedInline(
            str(gm.code).strip(),
            """\
def forward(self, args_0):
    _fn_args = (args_0, )
    L_self_buffers_buffer_ , L_self_buffers_buffer_device_mesh , L_x_ , = self._dynamo_bytecode_flatten(*_fn_args)
    l_self_buffers_buffer_ = L_self_buffers_buffer_
    l_self_buffers_buffer_device_mesh = L_self_buffers_buffer_device_mesh
    l_x_ = L_x_
    from_local = torch.distributed.tensor._api.from_local(l_x_, l_self_buffers_buffer_device_mesh, [torch.distributed.tensor.placement_types.Shard(dim=0)], run_check = False);  l_x_ = l_self_buffers_buffer_device_mesh = None
    inter = l_self_buffers_buffer_ + from_local;  l_self_buffers_buffer_ = from_local = None
    to_local = inter.to_local();  inter = None
    return self._dynamo_bytecode_unflatten((to_local,), _fn_args)""",
        )

        with tracing(tracing_context):
            with ExitStack() as stack:
                joint_with_descriptors = aot_export_joint_with_descriptors(
                    stack,
                    gm,
                    inp,
                )
                joint_gm = joint_with_descriptors.graph_module

        # During tracing, sharding propagation cache is skipped, so an extra dry run for
        # add is performed in _propagate_tensor_meta_non_cached, hence add_1 instead of add
        self.assertExpectedInline(
            str(joint_gm.code).strip(),
            f"""\
def forward(self, arg0_1, arg1_1, arg2_1):
    _to_copy = torch.ops.aten._to_copy.default(arg2_1, dtype = torch.float64, layout = torch.strided, device = device(type='{self.device_type}', index=0));  arg2_1 = None
    view = torch.ops.aten.view.default(_to_copy, [4, 4]);  _to_copy = None
    add = torch.ops.aten.add.Tensor(arg0_1, view);  arg0_1 = view = None
    view_1 = torch.ops.aten.view.default(add, [4, 4]);  add = None
    return (view_1,)""",
        )

    def test_placement_compile(self):
        def fn(x):
            a = 0
            if x.is_replicate():
                a += 1
            if x.is_shard():
                a += 2
                if x.dim < 0:
                    raise RuntimeError("dim < 0")
            if x.is_shard(0):
                a += 2
            if x.is_shard(dim=0):
                a += 2
            if x.is_shard(dim=None):
                a += 2
            if x.is_partial():
                a += 3
            return a

        compiled_fn = torch.compile(backend="aot_eager", fullgraph=True)(fn)
        split_factors = [2, 3, 4]
        for x in [Shard(0), Replicate(), Partial()] + [
            _StridedShard(0, split_factor=s) for s in split_factors
        ]:
            opt_fn = fn(x)
            compiled_out = compiled_fn(x)
            self.assertEqual(opt_fn, compiled_out)

    def test_strided_shard_view_unbacked_local(self):
        # Regression for torchtitan #3409: during compile-time sharding
        # propagation for any _StridedShard view op,
        # _StridedShard.local_shard_size_and_offset used to materialize
        # offsets via .tolist() on a fake offsets tensor, allocating one
        # unbacked SymInt per element. These symbols never reached the
        # returned DTensor's tensor_meta, tripping the downstream
        # PendingUnbackedSymbolNotFound check. The bug triggers for any
        # _StridedShard view under compile regardless of whether the local
        # tensor has backed or unbacked dims; torch.nonzero (producing an
        # unbacked dim 0) is simply how torchtitan #3409 surfaced it.
        #
        # The bug lives in pure sharding-propagation arithmetic on rank 0
        # alone (no collectives are issued during fake-tensor view tracing),
        # so the FakeStore + world_size=2 setup used by this test class is
        # equivalent to the multi-rank scenario for the no-offset path
        # being exercised here.
        mesh = DeviceMesh(self.device_type, torch.arange(self.world_size))
        global_bs = 16
        slen = 4
        dim = 4
        split_factor = 8

        def fn(sentinel):
            nz = torch.nonzero(sentinel).flatten()
            n_unbacked = nz.size(0)
            torch._check(n_unbacked >= 1)
            torch._check(n_unbacked <= global_bs)
            local = torch.randn(n_unbacked, slen, dim)
            dt = DTensor.from_local(
                local,
                mesh,
                (_StridedShard(dim=0, split_factor=split_factor),),
                shape=(global_bs, slen, dim),
                stride=(slen * dim, dim, 1),
                run_check=False,
            )
            return dt.view(-1, dim)

        sentinel = torch.ones(global_bs, dtype=torch.int64)
        out = torch.compile(fn, backend="aot_eager", fullgraph=True)(sentinel)
        self.assertEqual(
            out.placements,
            (_StridedShard(dim=0, split_factor=split_factor),),
        )
        self.assertEqual(out.shape, (global_bs * slen, dim))

    def test_strided_shard_view_output_unflatten(self):
        # A view that flattens a sharded dim into a later position returns a
        # _StridedShard spec with use_strided_shard_as_shard_order=False.
        # __tensor_flatten__ / __tensor_unflatten__ used to drop that flag, so
        # AOTAutograd rebuilt the spec with the flag defaulted to True next to
        # an explicit shard_order, which DTensorSpec rejects.
        mesh = DeviceMesh(self.device_type, torch.arange(self.world_size))
        x = torch.randn(4, 8, device=self.device_type)
        dt = DTensor.from_local(
            x.chunk(self.world_size, dim=1)[0].contiguous(),
            mesh,
            [Shard(1)],
            shape=x.shape,
            stride=x.stride(),
            run_check=False,
        )

        def fn(t):
            return t.view(32) * 2

        eager_out = fn(dt)
        compiled_out = torch.compile(fn, backend="aot_eager", fullgraph=True)(dt)
        self.assertEqual(
            compiled_out.placements,
            (_StridedShard(dim=0, split_factor=4),),
        )
        self.assertEqual(compiled_out.placements, eager_out.placements)
        self.assertEqual(compiled_out.to_local(), eager_out.to_local())

        # Flatten / unflatten round-trips the flag for both kinds of spec.
        for t in (eager_out, dt):
            inner, ctx = t.__tensor_flatten__()
            rebuilt = DTensor.__tensor_unflatten__(
                {name: getattr(t, name) for name in inner}, ctx, t.shape, t.stride()
            )
            self.assertEqual(rebuilt._spec, t._spec)
            self.assertEqual(
                rebuilt._spec.use_strided_shard_as_shard_order,
                t._spec.use_strided_shard_as_shard_order,
            )

    @parametrize("backend", ["aot_eager", "inductor"])
    @parametrize(
        "shard_dim,local_a_shape,local_b_shape,expected_shape,expected_local_shape,expected_stride",
        [
            # Chosen so duck sizing shares a SymInt (size 2) between a's local
            # dim and b's global dim along shard_dim, while the output has
            # local size 1 on shard_dim so backward redistribution refines that
            # shared SymInt to concrete int 2.
            (2, (5, 3, 2), (5, 4, 1), (5, 3, 2), (5, 3, 1), (6, 2, 1)),
            (1, (5, 1, 4), (5, 2, 3), (5, 2, 3), (5, 1, 3), (6, 3, 1)),
        ],
    )
    def test_sharded_bmm_dynamic_local_dim_one(
        self,
        backend,
        shard_dim,
        local_a_shape,
        local_b_shape,
        expected_shape,
        expected_local_shape,
        expected_stride,
    ):
        # Regression test for https://github.com/pytorch/pytorch/issues/210543:
        # during joint tracing, backward redistribution refines a shared SymInt
        # to a concrete int; compile-time subclass output unwrapping must still
        # emit every SymInt slot recorded in subclass_fw_graph_out_meta.
        if backend == "inductor" and (
            (self.device_type == "cpu" and not HAS_CPU)
            or (self.device_type != "cpu" and not HAS_GPU)
        ):
            self.skipTest("Inductor backend not available on this device")

        mesh = DeviceMesh(self.device_type, torch.arange(self.world_size))
        local_a = torch.randn(*local_a_shape, device=self.device_type)
        local_b = torch.randn(*local_b_shape, device=self.device_type)

        def make_inputs():
            return (
                DTensor.from_local(
                    local_a.clone(), mesh, [Shard(shard_dim)], run_check=False
                ).requires_grad_(True),
                DTensor.from_local(
                    local_b.clone(), mesh, [Shard(shard_dim)], run_check=False
                ).requires_grad_(True),
            )

        def fn(x, y):
            return torch.bmm(x, y)

        a_ref, b_ref = make_inputs()
        eager_out = fn(a_ref, b_ref)
        eager_out.sum().backward()

        a, b = make_inputs()
        out = torch.compile(fn, dynamic=True, fullgraph=True, backend=backend)(a, b)
        self.assertEqual(out.placements, (Shard(shard_dim),))
        self.assertEqual(tuple(out.shape), expected_shape)
        self.assertEqual(tuple(out.to_local().shape), expected_local_shape)
        self.assertEqual(out.stride(), expected_stride)
        self.assertEqual(out.placements, eager_out.placements)
        self.assertEqual(tuple(out.shape), tuple(eager_out.shape))
        self.assertEqual(out.stride(), eager_out.stride())
        out.sum().backward()
        for grad, ref_grad in ((a.grad, a_ref.grad), (b.grad, b_ref.grad)):
            self.assertIsNotNone(grad)
            self.assertEqual(grad.placements, ref_grad.placements)
            self.assertEqual(tuple(grad.shape), tuple(ref_grad.shape))
            self.assertEqual(
                tuple(grad.to_local().shape), tuple(ref_grad.to_local().shape)
            )

    def test_decomp_op_symbolic_strided_shard(self):
        # The flattened dim supports the symbolic split factor; candidates on
        # other dims can have undecidable shardability.
        mesh = DeviceMesh(self.device_type, torch.arange(self.world_size))
        local = torch.randn(4, 8, 8, device=self.device_type)
        x = DTensor.from_local(local, mesh, (Shard(1),), run_check=False)
        torch._dynamo.decorators.mark_unbacked(x, 0, hint_override=4)

        def fn(x):
            y = x.view(-1, 8)  # _StridedShard(0, split_factor=u0)
            return torch.rsub(y, y)

        out = torch.compile(fn, backend="eager", fullgraph=True)(x)
        expected = fn(x)
        self.assertEqual(out.placements, expected.placements)
        self.assertEqual(out.shape, expected.shape)

    def test_device_mesh_compile(self):
        def fn(x: DeviceMesh):
            # test size()
            a = x.size()
            b = x.size(0)
            c = x.size(mesh_dim=0)
            size = a + b + c
            # test get_coordinate()
            coord = x.get_coordinate()
            # test get_group()
            group0 = x.get_group(0)
            group1 = x.get_group(mesh_dim=1)
            return size, coord, group0, group1

        mesh = DeviceMesh(self.device_type, torch.arange(self.world_size).unsqueeze(1))
        opt_fn = fn(mesh)

        compiled_out = torch.compile(fn, backend="aot_eager", fullgraph=True)(mesh)
        self.assertEqual(opt_fn, compiled_out)

    def test_device_mesh_input_to_dtensor_from_local(self):
        """Test that DeviceMesh passed as input is correctly used in DTensor.from_local.

        This tests the opaque object remapping: when a DeviceMesh is passed as a
        function input and used inside DTensor.from_local, the output DTensor
        should use the runtime mesh, not a compile-time baked-in mesh.
        """

        def fn(local_tensor, mesh):
            # Use the passed-in mesh to create a DTensor
            return DTensor.from_local(local_tensor, mesh, [Shard(0)], run_check=False)

        # Create two different meshes to verify the output uses the runtime mesh
        mesh1 = DeviceMesh(self.device_type, torch.arange(self.world_size))

        local_tensor = torch.randn(4, 4)
        compiled_fn = torch.compile(fn, backend="aot_eager", fullgraph=True)

        # First call with mesh1
        result1 = compiled_fn(local_tensor, mesh1)
        self.assertIsInstance(result1, DTensor)
        self.assertIs(result1.device_mesh, mesh1)

        # Create a second mesh (same shape but different object)
        mesh2 = DeviceMesh(self.device_type, torch.arange(self.world_size))
        self.assertIsNot(mesh1, mesh2)  # Different objects

        # Second call with mesh2 - the output should use mesh2, not mesh1
        result2 = compiled_fn(local_tensor, mesh2)
        self.assertIsInstance(result2, DTensor)
        self.assertIs(result2.device_mesh, mesh2)

    def test_get_local_rank_compile(self):
        mesh = init_device_mesh(
            self.device_type, (self.world_size,), mesh_dim_names=("dp",)
        )

        def fn_with_str_arg(x):
            local_rank = x.device_mesh.get_local_rank("dp")
            return x * local_rank

        x = DTensor.from_local(torch.rand(4, 4), mesh, [Shard(0)], run_check=False)
        ref = fn_with_str_arg(x)

        opt_fn = torch.compile(fn_with_str_arg, backend="aot_eager", fullgraph=True)
        res = opt_fn(x)
        self.assertEqual(res, ref)

        def fn_with_int_arg(x):
            local_rank = x.device_mesh.get_local_rank(0)
            return x * local_rank

        ref2 = fn_with_int_arg(x)
        opt_fn2 = torch.compile(fn_with_int_arg, backend="aot_eager", fullgraph=True)
        res2 = opt_fn2(x)
        self.assertEqual(res2, ref2)

        def fn_without_arg(x):
            # will fail if device_mesh.ndim > 1
            local_rank = x.device_mesh.get_local_rank()
            return x + local_rank

        ref3 = fn_without_arg(x)
        opt_fn3 = torch.compile(fn_without_arg, backend="aot_eager", fullgraph=True)
        res3 = opt_fn3(x)
        self.assertEqual(res3, ref3)

    def test_dtensor_from_local_with_extracted_device_mesh_no_dce(self):
        """Test that DTensor.from_local() works in compiled code when using
        a DeviceMesh extracted from another DTensor passed as input.

        This exercises:
        1. Accessing dtensor.device_mesh inside compiled code
        2. Passing that DeviceMesh to DTensor.from_local() with a different tensor
        3. Returning the new DTensor with correct DeviceMesh
        """
        mesh1 = DeviceMesh(self.device_type, torch.arange(self.world_size))
        mesh2 = DeviceMesh(self.device_type, torch.arange(self.world_size))

        def fn(dt, local_tensor):
            # Extract DeviceMesh from input DTensor
            extracted_mesh = dt.device_mesh
            # Create new DTensor with the extracted mesh
            new_dt = DTensor.from_local(
                local_tensor,
                extracted_mesh,
                [Replicate()],
                run_check=False,
            )
            return new_dt, torch.add(dt, dt)

        # Create input DTensor
        input_local = torch.randn(4, 4)
        input_dt1 = DTensor.from_local(input_local, mesh1, [Shard(0)], run_check=False)
        input_dt2 = DTensor.from_local(input_local, mesh2, [Shard(0)], run_check=False)

        # Create the normal tensor to pass
        other_tensor = torch.randn(4, 4)

        # Compile and run
        opt_fn = torch.compile(fn, backend="aot_eager", fullgraph=True)
        result1, _ = opt_fn(input_dt1, other_tensor)
        result2, _ = opt_fn(input_dt2, other_tensor)

        # Verify the new DTensor has the correct DeviceMesh
        self.assertIs(result1.device_mesh, mesh1)
        self.assertIs(result2.device_mesh, mesh2)

    def test_dtensor_from_local_with_extracted_device_mesh_dce(self):
        """Test that DTensor.from_local() works in compiled code when using
        a DeviceMesh extracted from another DTensor passed as input.

        This exercises:
        1. Accessing dtensor.device_mesh inside compiled code
        2. Passing that DeviceMesh to DTensor.from_local() with a different tensor
        3. Returning the new DTensor with correct DeviceMesh
        """
        mesh1 = DeviceMesh(self.device_type, torch.arange(self.world_size))
        mesh2 = DeviceMesh(self.device_type, torch.arange(self.world_size))

        def fn(dt, local_tensor):
            # Extract DeviceMesh from input DTensor
            extracted_mesh = dt.device_mesh
            # Create new DTensor with the extracted mesh
            new_dt = DTensor.from_local(
                local_tensor,
                extracted_mesh,
                [Replicate()],
                run_check=False,
            )
            return new_dt

        # Create input DTensor
        input_local = torch.randn(4, 4)
        input_dt1 = DTensor.from_local(input_local, mesh1, [Shard(0)], run_check=False)
        input_dt2 = DTensor.from_local(input_local, mesh2, [Shard(0)], run_check=False)

        # Create the normal tensor to pass
        other_tensor = torch.randn(4, 4)

        # Compile and run
        opt_fn = torch.compile(fn, backend="aot_eager", fullgraph=True)
        result1 = opt_fn(input_dt1, other_tensor)
        result2 = opt_fn(input_dt2, other_tensor)

        # Verify the new DTensor has the correct DeviceMesh
        self.assertIs(result1.device_mesh, mesh1)
        self.assertIs(result2.device_mesh, mesh2)

    def test_fakify_dtensor(self):
        mesh = DeviceMesh(self.device_type, torch.arange(self.world_size))

        # pass in DTensor as inputs/outputs to the function
        def fn(x):
            return x

        x = DTensor.from_local(torch.rand(1), mesh, [Shard(0)], run_check=False)
        ref = fn(x)

        opt_fn = torch.compile(fn, backend="aot_eager", fullgraph=True)
        res = opt_fn(x)
        self.assertEqual(res, ref)

    def test_dynamo_dtensor(self):
        mesh = DeviceMesh(self.device_type, torch.arange(self.world_size))

        # test passing in DTensor as inputs/outputs and run some tensor computation
        def fn(x):
            return x * x + 2

        x = DTensor.from_local(torch.rand(1), mesh, [Shard(0)], run_check=False)
        ref = fn(x)

        opt_fn = torch.compile(fn, backend="aot_eager", fullgraph=True)
        res = opt_fn(x)
        self.assertEqual(res, ref)

    @unittest.skip("https://github.com/pytorch/pytorch/issues/171934")
    def test_dtensor_input_mutations(self):
        mesh = DeviceMesh(self.device_type, torch.arange(self.world_size))

        # test passing in DTensor as inputs/outputs and run some tensor computation
        def fn(x, y):
            out = x.sin()
            y.add_(2)
            return out

        opt_fn = torch.compile(fn, backend="aot_eager", fullgraph=True)

        x_ref = DTensor.from_local(
            torch.randn(4), mesh, [Shard(0)], run_check=False
        ).requires_grad_(True)
        y_ref = DTensor.from_local(
            torch.randn(4), mesh, [Shard(0)], run_check=False
        ).requires_grad_(False)

        x = x_ref.clone().detach().requires_grad_(True)
        y = y_ref.clone().detach().requires_grad_(False)

        ref = fn(x_ref.clone(), y_ref)
        res = opt_fn(x.clone(), y)
        self.assertEqual(res, ref)

        ref.sum().backward()
        res.sum().backward()
        self.assertEqual(x.grad, x_ref.grad)

    @skipIfHpu
    def test_dtensor_dynamic(self):
        mesh = DeviceMesh(self.device_type, torch.arange(self.world_size))

        # test passing in DTensor as inputs/outputs and run some tensor computation
        def fn(x):
            return (
                torch.mul(x, x)
                .redistribute(device_mesh=x.device_mesh, placements=[Replicate()])
                .to_local()[0]
            )

        x = DTensor.from_local(
            torch.rand(4, 4, requires_grad=True), mesh, [Shard(0)], run_check=False
        )
        torch._dynamo.mark_dynamic(x, 0)
        ref = fn(x)

        opt_fn = torch.compile(fn, backend="aot_eager", fullgraph=True)
        res = opt_fn(x)
        self.assertEqual(res, ref)

    @skipIfHpu
    def test_dtensor_dynamic_slice(self):
        mesh = DeviceMesh(self.device_type, torch.arange(self.world_size))

        # test passing in DTensor as inputs/outputs and run some tensor computation
        def fn(x):
            return [
                t.redistribute(
                    device_mesh=x.device_mesh, placements=[Replicate()]
                ).to_local()[0]
                for t in torch.tensor_split(x, 2)
            ]

        x = DTensor.from_local(
            torch.rand(4, 4, requires_grad=True), mesh, [Shard(0)], run_check=False
        )
        ref = fn(x)

        opt_fn = torch.compile(fn, backend="aot_eager", fullgraph=True, dynamic=True)
        res = opt_fn(x)
        self.assertEqual(res, ref)

    @skipIfHpu
    @skipXPUIf(True, "https://github.com/intel/torch-xpu-ops/issues/1981")
    def test_dtensor_dynamic_loss_parallel_log_softmax(self):
        mesh = DeviceMesh(self.device_type, torch.arange(self.world_size))

        def fn(x):
            t = torch.nn.functional.log_softmax(x, x.ndim - 1, dtype=torch.float32)
            return t.redistribute(
                device_mesh=x.device_mesh, placements=[Replicate()]
            ).to_local()[0]

        with loss_parallel():
            x = DTensor.from_local(torch.rand(4, 4), mesh, [Shard(1)], run_check=False)
            ref = fn(x)

            opt_fn = torch.compile(
                fn, backend="aot_eager", fullgraph=True, dynamic=True
            )
            res = opt_fn(x)
        self.assertEqual(res, ref)

    def test_dtensor_dynamic_cat(self):
        mesh = DeviceMesh(self.device_type, torch.arange(self.world_size))

        # test passing in tuple of DTensors as
        def fn(x, y):
            return (
                torch.cat((x, y), dim=0)
                .redistribute(device_mesh=x.device_mesh, placements=[Replicate()])
                .to_local()[0]
            )

        x = DTensor.from_local(
            torch.rand(4, 4, requires_grad=True), mesh, [Shard(0)], run_check=False
        )
        y = DTensor.from_local(
            torch.rand(4, 4, requires_grad=True), mesh, [Shard(0)], run_check=False
        )
        torch._dynamo.mark_dynamic(x, 0)
        ref = fn(x, y)

        opt_fn = torch.compile(fn, backend="aot_eager", fullgraph=True)
        res = opt_fn(x, y)
        self.assertEqual(res, ref)

    def test_dtensor_dynamic_recompiles(self):
        cnt = torch._dynamo.testing.CompileCounterWithBackend("aot_eager")
        mesh = DeviceMesh(self.device_type, torch.arange(self.world_size))

        def inp(*shape):
            param = torch.randn(*shape, requires_grad=True)
            x = DTensor.from_local(param, mesh, [Shard(0)], run_check=False)
            torch._dynamo.mark_dynamic(x, 0)
            torch._dynamo.mark_dynamic(x, 1)
            return x

        def run(func, *shape):
            res = func(inp(*shape))
            res.sum().backward()

        @torch.compile(backend=cnt, fullgraph=True)
        def f(x):
            y = x * x
            return y.to_local()

        run(f, 4, 4)
        run(f, 6, 8)
        run(f, 10, 10)
        self.assertEqual(cnt.frame_count, 1)

        # sanity check that shape guard recompiles are still handled
        @torch.compile(backend=cnt, fullgraph=True)
        def g(x):
            if x.size(0) <= 16:
                y = x * x
            else:
                y = x + x
            return y.to_local()

        cnt.clear()
        run(g, 4, 4)
        run(g, 8, 8)
        self.assertEqual(cnt.frame_count, 1)
        run(g, 64, 8)
        self.assertEqual(cnt.frame_count, 2)

    @unittest.skipIf(not HAS_GPU, "requires GPU for RNG support")
    def test_dtensor_unbacked_matmuls(self):
        from torch.distributed.tensor import randn as d_randn

        # use 2x2 mesh for testing
        dist.destroy_process_group()
        dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=4)
        device_mesh = init_device_mesh(self.device_type, (2, 2))

        def test_placements(x_placements, y_placements, out_placements=None):
            # create DTensors with unbacked outer/inner sizes
            x_dt = d_randn(64, 64, device_mesh=device_mesh, placements=x_placements)
            y_dt = d_randn(64, 64, device_mesh=device_mesh, placements=y_placements)
            for i in range(2):
                torch._dynamo.decorators.mark_unbacked(x_dt, i)
                torch._dynamo.decorators.mark_unbacked(y_dt, i)

            # full-graph capture
            torch._dynamo.reset()
            cnt = torch._dynamo.testing.CompileCounterWithBackend("aot_eager")
            fn = torch.compile(torch.mm, backend=cnt, fullgraph=True)
            out = fn(x_dt, y_dt)

            # check output placements
            if out_placements is not None:
                self.assertEqual(out.placements, out_placements)

            # test on uneven shardings
            dx = d_randn(20, 17, device_mesh=device_mesh, placements=x_placements)
            dy = d_randn(17, 5, device_mesh=device_mesh, placements=y_placements)
            out, eager_out = fn(dx, dy), torch.mm(dx, dy)
            self.assertEqual(cnt.frame_count, 1)
            self.assertEqual(out.shape, eager_out.shape)

        test_placements(
            (Replicate(), Replicate()),
            (Replicate(), Replicate()),
            (Replicate(), Replicate()),
        )
        test_placements(
            (Replicate(), Shard(1)), (Replicate(), Shard(0)), (Replicate(), Partial())
        )
        test_placements(
            (Replicate(), Shard(0)), (Replicate(), Replicate()), (Replicate(), Shard(0))
        )

        # note: just check that these run; it's reasonable for the output placements to change,
        # depending on how tie-breaking is done.
        test_placements((Partial(), Partial()), (Partial(), Partial()))
        test_placements((Partial(), Partial()), (Shard(0), Replicate()))
        test_placements((Replicate(), Shard(0)), (Replicate(), Shard(0)))
        test_placements((Shard(0), Shard(1)), (Shard(1), Shard(0)))
        test_placements((Partial(), Replicate()), (Shard(0), Shard(0)))

    @unittest.skipIf(not HAS_GPU, "requires GPU for RNG support")
    def test_dtensor_matmul_zero_size_shards(self):
        from torch.distributed.tensor import randn as d_randn

        dist.destroy_process_group()
        dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=4)
        device_mesh = init_device_mesh(self.device_type, (2, 2))

        # Placements that shard on the contracting/output dims so that
        # zero-size local shards can arise at runtime.
        px, py = (Replicate(), Shard(1)), (Replicate(), Shard(0))
        # batched variants: shard the non-batch dims the same way
        bpx, bpy = (Replicate(), Shard(2)), (Replicate(), Shard(1))

        def _run(torch_fn, make_args, unbacked_dims=None):
            """Compile once on large tensors, then re-run on small/zero-size."""
            torch._dynamo.reset()
            cnt = torch._dynamo.testing.CompileCounterWithBackend("aot_eager")
            fn = torch.compile(torch_fn, backend=cnt, fullgraph=True)

            # initial compile with large shapes
            args0 = make_args(64)
            for arg_idx, a in enumerate(args0):
                if unbacked_dims is not None:
                    for i in unbacked_dims.get(arg_idx, []):
                        torch._dynamo.decorators.mark_unbacked(a, i)
                else:
                    for i in range(a.dim()):
                        torch._dynamo.decorators.mark_unbacked(a, i)
            fn(*args0)

            # re-run with m=3 which produces zero-size local shards
            # (3 < world_size=4), verifying no recompilation
            for m in [3]:
                args = make_args(m)
                c_out = fn(*args)
                eager_out = torch_fn(*args)
                self.assertEqual(c_out.shape, eager_out.shape)
                self.assertEqual(cnt.frame_count, 1)

        # mm: (m,k) @ (k,n) -> (m,n)
        _run(
            torch.mm,
            lambda m: (
                d_randn(m, 64, device_mesh=device_mesh, placements=px),
                d_randn(64, 64, device_mesh=device_mesh, placements=py),
            ),
        )

        # addmm: bias(n) + (m,k) @ (k,n) -> (m,n)
        # Only mark mat1 dim 0 (m) as unbacked; bias dims must be backed
        # because sharding prop checks bias_shape == 1 for broadcast.
        _run(
            torch.addmm,
            lambda m: (
                d_randn(
                    64, device_mesh=device_mesh, placements=(Replicate(), Replicate())
                ),
                d_randn(m, 64, device_mesh=device_mesh, placements=px),
                d_randn(64, 64, device_mesh=device_mesh, placements=py),
            ),
            unbacked_dims={1: [0]},
        )

        # bmm: (b,m,k) @ (b,k,n) -> (b,m,n)
        _run(
            torch.bmm,
            lambda m: (
                d_randn(2, m, 64, device_mesh=device_mesh, placements=bpx),
                d_randn(2, 64, 64, device_mesh=device_mesh, placements=bpy),
            ),
            unbacked_dims={0: [1]},
        )

        # baddbmm: bias(b,1,n) + (b,m,k) @ (b,k,n) -> (b,m,n)
        # Use bias with m=1 (broadcast) so the bias shape doesn't change
        # across m values, avoiding recompilation and unbacked broadcast guards.
        _run(
            torch.baddbmm,
            lambda m: (
                d_randn(
                    2,
                    1,
                    64,
                    device_mesh=device_mesh,
                    placements=(Replicate(), Replicate()),
                ),
                d_randn(2, m, 64, device_mesh=device_mesh, placements=bpx),
                d_randn(2, 64, 64, device_mesh=device_mesh, placements=bpy),
            ),
            unbacked_dims={1: [1]},
        )

    def test_dtensor_matmul_cost_hint_or_upper_bound(self):
        dist.destroy_process_group()
        dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=4)
        device_mesh = init_device_mesh(self.device_type, (4,))

        x_dt = DTensor.from_local(
            torch.randn(8, 8),
            device_mesh=device_mesh,
            placements=[Shard(0)],
        )
        y_dt = DTensor.from_local(
            torch.randn(8, 8),
            device_mesh=device_mesh,
            placements=[Shard(1)],
        )
        torch._dynamo.decorators.mark_unbacked(x_dt, 0)
        torch._dynamo.decorators.mark_unbacked(y_dt, 1)

        # large k dim tells compiler it's cheaper to all-gather on x
        def f1(x, y):
            torch._check(x.size(0) <= 32)
            torch._check(y.size(1) <= 16384)
            return x @ y

        out = torch.compile(f1, backend="aot_eager", fullgraph=True)(x_dt, y_dt)
        self.assertEqual(out.placements, (Shard(1),))

        # for the reverse, all-gather on y
        def f2(x, y):
            torch._check(x.size(0) <= 16384)
            torch._check(y.size(1) <= 32)
            return x @ y

        out = torch.compile(f2, backend="aot_eager", fullgraph=True)(x_dt, y_dt)
        self.assertEqual(out.placements, (Shard(0),))

        # specifying hint_override also determines the strategy
        def f3(x, y):
            return x @ y

        x_dt = x_dt + 1
        y_dt = y_dt + 1
        torch._dynamo.decorators.mark_unbacked(x_dt, 0, hint_override=16)
        torch._dynamo.decorators.mark_unbacked(x_dt, 1, hint_override=1024)

        out = torch.compile(f3, backend="aot_eager", fullgraph=True)(x_dt, y_dt)
        self.assertEqual(out.placements, (Shard(1),))

    def test_dtensor_requires_grad_recompile(self):
        cnt = torch._dynamo.testing.CompileCounterWithBackend("aot_eager")
        mesh = DeviceMesh(self.device_type, torch.arange(self.world_size))

        @torch.compile(backend=cnt, fullgraph=True)
        def f(x):
            y = x * x
            return y.to_local()

        full_x = torch.randn(8, 8, requires_grad=False)
        x = distribute_tensor(full_x, mesh, [Shard(0)])
        f(x)

        full_x = torch.randn(8, 8, requires_grad=True)
        x = distribute_tensor(full_x, mesh, [Shard(0)])
        f(x)

        self.assertEqual(cnt.frame_count, 2)

    @unittest.skipIf(IS_LINUX, "https://github.com/pytorch/pytorch/issues/177751")
    @with_comms
    @torch._dynamo.config.patch(trace_autograd_ops=True)
    def test_dtensor_requires_grad_intermediate_backward(self):
        mesh = DeviceMesh(self.device_type, torch.arange(self.world_size))

        def fn(x):
            y = x * 2
            y.requires_grad_()
            loss = (y * 3).sum()
            loss.backward()
            return y.grad

        full_x = torch.randn(8, 8)
        x = distribute_tensor(full_x, mesh, [Shard(0)])

        ref = fn(x.full_tensor())
        result = torch.compile(fn, backend="aot_eager", fullgraph=True)(x)
        self.assertEqual(ref, result.full_tensor())

    def test_dtensor_attribute_access_on_intermediate(self):
        mesh = DeviceMesh(self.device_type, torch.arange(self.world_size))

        def fn(x):
            tmp = x * 2
            if tmp.placements[0].is_shard():
                return tmp._local_tensor + 2
            else:
                return tmp._local_tensor + 3

        x = DTensor.from_local(torch.ones(4), mesh, [Shard(0)], run_check=False)
        ref = fn(x)

        opt_fn = torch.compile(fn, backend="aot_eager", fullgraph=True)
        res = opt_fn(x)
        self.assertEqual(res, ref)

    def test_dtensor_constructor_w_graph_break(self):
        mesh = DeviceMesh(self.device_type, torch.arange(self.world_size))
        x = torch.randn(64, 32, requires_grad=True)
        spec = DTensorSpec(
            mesh,
            (Replicate(), Shard(0)),
            tensor_meta=TensorMeta(
                shape=torch.Size([128, 32]), stride=(32, 1), dtype=x.dtype
            ),
        )

        # test passing in DTensor as inputs/outputs and run some tensor computation
        def fn(x):
            print("graph break!")
            return DTensor(
                x,
                spec,
                requires_grad=x.requires_grad,
            )

        fn(x)
        torch.compile(fn, backend="eager")(x)

    def test_dtensor_constructor_w_dynamo_disable(self):
        mesh = DeviceMesh(self.device_type, torch.arange(self.world_size))
        x = torch.randn(32, requires_grad=True)
        spec = DTensorSpec(
            mesh,
            (Replicate(),),
            tensor_meta=TensorMeta(shape=torch.Size([32]), stride=(1,), dtype=x.dtype),
        )

        @torch._dynamo.disable(recursive=False)
        def fn(x):
            print("foo")
            return DTensor(
                x,
                spec,
                requires_grad=x.requires_grad,
            )

        out = fn(x)
        out2 = torch.compile(fn, backend="eager")(x)
        self.assertEqual(out, out2)

    def test_dtensor_noncontiguous_output(self):
        mesh = DeviceMesh(self.device_type, torch.arange(self.world_size))

        # test passing in DTensor as inputs/outputs and run some tensor computation
        def fn(x, y, z):
            x_transposed = x.permute(0, 2, 1).contiguous()
            tmp = torch._C._nn.linear(x_transposed, y, z)
            return tmp.permute(0, 2, 1)

        x_inner = torch.randn(4, 16, 4, requires_grad=True)
        y_inner = torch.randn(4, 16, requires_grad=True)
        z_inner = torch.randn(4, requires_grad=True)
        x = DTensor.from_local(x_inner, mesh, [Shard(1)], run_check=False)
        y = DTensor.from_local(y_inner, mesh, [Shard(1)], run_check=False)
        z = DTensor.from_local(z_inner, mesh, [Replicate()], run_check=False)
        out = torch.compile(fn, backend="aot_eager", fullgraph=True)(x, y, z)
        out.contiguous().sum().backward()

    def test_dynamo_dtensor_from_local(self):
        mesh = DeviceMesh(self.device_type, torch.arange(self.world_size))

        # create DTensor inside fn and run some compute
        def fn(x):
            dt = DTensor.from_local(x, mesh, [Replicate()], run_check=False)
            return dt.to_local() + 2

        # below is the op approach for reference
        # from torch.distributed._tensor.api import _FromTorchTensor
        # def from_local_tensor(x):
        #     return _FromTorchTensor.apply(x, mesh, [Replicate()], False)

        # _dt_lib_def = torch.library.Library("dtensor", "DEF")
        # _dt_lib_def.define("from_local(Tensor self) -> Tensor")

        # _dt_lib_impl = torch.library.Library("dtensor", "IMPL")
        # _dt_lib_impl.impl("from_local", from_local_tensor, "Autograd")

        x = torch.ones(1, requires_grad=True)
        ref = fn(x)
        cnt = torch._dynamo.testing.CompileCounterWithBackend("aot_eager")
        opt_fn = torch.compile(fn, backend=cnt, fullgraph=True)
        res = opt_fn(x)
        # backward should work as well
        res.sum().backward()

        self.assertEqual(res, ref)
        self.assertEqual(cnt.frame_count, 1)

        # test if user calls from_local with mesh/placements as kwargs and that should still work
        def from_local_kwargs_fn(x):
            dt = DTensor.from_local(
                x, device_mesh=mesh, placements=[Replicate()], run_check=False
            )
            return dt.to_local() + 2

        ref = from_local_kwargs_fn(x)
        opt_kwargs_fn = torch.compile(from_local_kwargs_fn, backend=cnt, fullgraph=True)
        res = opt_kwargs_fn(x)
        self.assertEqual(res, ref)
        self.assertEqual(cnt.frame_count, 2)

    def test_dynamo_dtensor_from_local_dynamic_shapes(self):
        mesh = DeviceMesh(self.device_type, torch.arange(self.world_size))

        # Case 1: all dims dynamic
        def fn(x):
            dt = DTensor.from_local(
                x,
                mesh,
                [Replicate()],
                run_check=False,
                shape=x.shape,
                stride=x.stride(),
            )
            return dt.to_local() + 2

        inp = torch.randn(4, 6, requires_grad=True)
        ref = fn(inp)
        cnt = torch._dynamo.testing.CompileCounterWithBackend("aot_eager")
        res = torch.compile(fn, backend=cnt, fullgraph=True, dynamic=True)(inp)
        res.sum().backward()

        self.assertEqual(res, ref)
        self.assertEqual(cnt.frame_count, 1)

        # Case 2: only sizes are dynamic, strides are static
        def fn(x):
            dt = DTensor.from_local(
                x, mesh, [Replicate()], run_check=False, shape=x.shape, stride=(1,)
            )
            return dt.to_local() + 2

        inp = torch.randn(4, requires_grad=True)
        torch._dynamo.mark_dynamic(inp, 0)
        ref = fn(inp)
        cnt = torch._dynamo.testing.CompileCounterWithBackend("aot_eager")
        res = torch.compile(fn, backend=cnt, fullgraph=True)(inp)
        res.sum().backward()

        self.assertEqual(res, ref)
        self.assertEqual(cnt.frame_count, 1)

        # Case 3: both sizes and strides have a mix of dynamic and static dims
        def fn(x):
            dt = DTensor.from_local(
                x,
                mesh,
                [Replicate()],
                run_check=False,
                shape=(x.shape[0], x.shape[1], 2),
                stride=(x.stride()[0], 2, 1),
            )
            return dt.to_local() + 2

        inp = torch.randn(4, 6, 2, requires_grad=True)
        torch._dynamo.mark_dynamic(inp, 0)
        torch._dynamo.mark_dynamic(inp, 1)
        ref = fn(inp)
        cnt = torch._dynamo.testing.CompileCounterWithBackend("aot_eager")
        res = torch.compile(fn, backend=cnt, fullgraph=True)(inp)
        res.sum().backward()

        self.assertEqual(res, ref)
        self.assertEqual(cnt.frame_count, 1)

    def test_dynamo_dtensor_recompile(self):
        mesh = DeviceMesh(self.device_type, torch.arange(self.world_size))

        # test passing in DTensor as inputs/outputs and run some tensor computation
        def fn(x):
            return torch.mul(x, x)

        x = DTensor.from_local(torch.rand(2, 2), mesh, [Shard(0)], run_check=False)
        x2 = DTensor.from_local(torch.rand(2, 2), mesh, [Shard(0)], run_check=False)
        x3 = DTensor.from_local(torch.rand(2, 2), mesh, [Shard(1)], run_check=False)

        cnt = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnt, fullgraph=True, dynamic=False)
        self.assertEqual(fn(x), opt_fn(x))
        self.assertEqual(cnt.frame_count, 1)
        self.assertEqual(fn(x2), opt_fn(x2))
        self.assertEqual(cnt.frame_count, 1)
        self.assertEqual(fn(x3), opt_fn(x3))
        self.assertEqual(cnt.frame_count, 2)

    @skipIfHpu
    def test_dtensor_partial_placement_redistribute_unbalanced_correct_strides(self):
        # Partial -> Shard on an unbalanced tensor results in:
        # - A contiguous DTensor
        # - where the inner _local_tensor is noncontiguous
        placement = Shard(1)

        def fn(x):
            out = x.redistribute(mesh, [placement])
            return out

        # Temporarily ignore setUp(), and use rank3 graphs during tracing
        dist.destroy_process_group()
        fake_store = FakeStore()
        dist.init_process_group("fake", store=fake_store, rank=3, world_size=4)
        mesh = DeviceMesh(self.device_type, [1, 3])

        x = torch.randn(10, 257, 160, requires_grad=True)
        x_dt = DTensor.from_local(
            x,
            mesh,
            [Partial()],
            run_check=False,
            shape=(10, 257, 160),
            stride=(41120, 160, 1),
        )

        # tmp_dt has an inner, non-contiguous tensor, and is an autograd non-leaf
        tmp_dt = fn(x_dt)
        fake_mode = torch._subclasses.FakeTensorMode()
        tmp_dt_fake = fake_mode.from_tensor(tmp_dt)
        self.assertEqual(tmp_dt.shape, tmp_dt_fake.shape)
        self.assertEqual(tmp_dt.stride(), tmp_dt_fake.stride())
        self.assertEqual(tmp_dt._local_tensor.shape, tmp_dt_fake._local_tensor.shape)
        self.assertEqual(
            tmp_dt._local_tensor.stride(), tmp_dt_fake._local_tensor.stride()
        )

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    def test_dtensor_contiguous_dtensor_noncontiguous_local_as_tangent(self):
        # Partial -> Shard on an unbalanced tensor results in:
        # - A contiguous DTensor
        # - where the inner _local_tensor is noncontiguous
        # When this tensor is a fwd graph output,
        # AOTAutograd needs to make sure we trace the backward
        # with a contiguous tangent
        placement = Shard(1)

        def fn(x):
            out = x.redistribute(mesh, [placement])
            return out

        # Temporarily ignore setUp(), and use rank3 graphs during tracing
        dist.destroy_process_group()
        fake_store = FakeStore()
        dist.init_process_group("fake", store=fake_store, rank=3, world_size=4)
        mesh = DeviceMesh(self.device_type, [1, 3])

        x = torch.randn(10, 257, 160, requires_grad=True)
        x_dt = DTensor.from_local(
            x,
            mesh,
            [Partial()],
            run_check=False,
            shape=(10, 257, 160),
            stride=(41120, 160, 1),
        )

        out_dt = torch.compile(fn)(x_dt)
        # If we don't properly contiguify our traced tangents,
        # this fails with an inductor stride assert
        out_dt.to_local().sum().backward()

    def test_dynamo_to_local_grad_placements_sequence(self):
        placements = PytreeTuple([Shard(0)])

        mesh = DeviceMesh(self.device_type, torch.arange(self.world_size))

        def fn(x):
            return dt.to_local(grad_placements=placements) + 2

        fn_opt = torch.compile(fn, backend="aot_eager", fullgraph=True)
        x = torch.ones(4)
        dt = DTensor.from_local(x, mesh, [Replicate()], run_check=False)

        out_ref = fn(dt)
        out_test = fn_opt(dt)
        self.assertEqual(out_ref, out_test)

    def test_dynamo_to_local_grad_placements_sequence_intermediate(self):
        mesh = DeviceMesh(self.device_type, torch.arange(self.world_size))

        def fn(x):
            placements = PytreeTuple([Shard(0)])
            return dt.to_local(grad_placements=placements) + 2

        fn_opt = torch.compile(fn, backend="aot_eager", fullgraph=True)
        x = torch.ones(4)
        dt = DTensor.from_local(x, mesh, [Replicate()], run_check=False)

        out_ref = fn(dt)
        out_test = fn_opt(dt)
        self.assertEqual(out_ref, out_test)

    def test_dynamo_from_local_grad_placements_sequence_intermediate(self):
        mesh = DeviceMesh(self.device_type, torch.arange(self.world_size))

        placements = PytreeTuple(Shard(0))

        def fn(x):
            dt = DTensor.from_local(
                x,
                mesh,
                placements=placements,
                run_check=False,
            )
            return dt.to_local() + 2

        fn_opt = torch.compile(fn, backend="aot_eager", fullgraph=True)
        x = torch.ones(4)

        out_ref = fn(x)
        out_test = fn_opt(x)
        self.assertEqual(out_ref, out_test)

    def test_dynamo_from_local_grad_placements_sequence_intermediate_as_args(self):
        mesh = DeviceMesh(self.device_type, torch.arange(self.world_size))

        placements = PytreeTuple(Shard(0))

        def fn(x):
            dt = DTensor.from_local(
                x,
                mesh,
                placements,
                run_check=False,
            )
            return dt.to_local() + 2

        fn_opt = torch.compile(fn, backend="aot_eager", fullgraph=True)
        x = torch.ones(4)

        out_ref = fn(x)
        out_test = fn_opt(x)
        self.assertEqual(out_ref, out_test)

    def test_dynamo_to_local_kwargs(self):
        mesh = DeviceMesh(self.device_type, torch.arange(self.world_size))

        def fn(x):
            return dt.to_local(grad_placements=[Shard(0)]) + 2

        fn_opt = torch.compile(fn, backend="aot_eager", fullgraph=True)
        x = torch.ones(4)
        dt = DTensor.from_local(x, mesh, [Replicate()], run_check=False)

        out_ref = fn(dt)
        out_test = fn_opt(dt)
        self.assertEqual(out_ref, out_test)

    def test_dynamo_to_local_custom_partial_placement(self):
        """Test that to_local works with custom Partial subclasses in grad_placements.

        This tests the fix for custom placement objects like _ScaledPartial that
        cannot be converted to Python constants via as_python_constant().
        """

        # Define a custom Partial subclass similar to _ScaledPartial in torchtitan
        class ScaledPartial(Partial):
            def __init__(self, reduction_divide_factor: float):
                self.reduction_divide_factor = reduction_divide_factor
                super().__init__(reduce_op="sum")

            def _reduce_value(
                self, tensor: torch.Tensor, mesh: DeviceMesh, mesh_dim: int
            ) -> torch.Tensor:
                tensor.div_(self.reduction_divide_factor)
                return super()._reduce_value(tensor, mesh, mesh_dim)

        mesh = DeviceMesh(self.device_type, torch.arange(self.world_size))
        scaled_partial = ScaledPartial(reduction_divide_factor=2.0)

        def fn(x):
            return x.to_local(grad_placements=[scaled_partial]) + 2

        fn_opt = torch.compile(fn, backend="aot_eager", fullgraph=True)
        x = torch.ones(4)
        dt = DTensor.from_local(x, mesh, [Replicate()], run_check=False)

        out_ref = fn(dt)
        out_test = fn_opt(dt)
        self.assertEqual(out_ref, out_test)

    def test_dynamo_to_local_kwargs_forward_hook(self):
        mesh = DeviceMesh(self.device_type, torch.arange(self.world_size))

        def fw_hook(module, inp, out):
            tmp = out.to_local(grad_placements=out.placements) + 2
            return DTensor.from_local(tmp, mesh, out.placements, run_check=False)

        mod = torch.nn.Linear(4, 4)
        mod.register_forward_hook(fw_hook)
        mod.weight = torch.nn.Parameter(
            DTensor.from_local(mod.weight, mesh, [Replicate()], run_check=False)
        )
        mod.bias = torch.nn.Parameter(
            DTensor.from_local(mod.bias, mesh, [Replicate()], run_check=False)
        )
        opt_mod = torch.compile(mod, backend="aot_eager", fullgraph=True)

        x = torch.ones(4, 4)
        dt = DTensor.from_local(x, mesh, [Replicate()], run_check=False)

        out_ref = mod(dt)
        out_test = opt_mod(dt)
        self.assertEqual(out_ref, out_test)

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    def test_dtensor_different_gradient_placement(self):
        mesh = DeviceMesh(self.device_type, torch.arange(self.world_size))

        def fn(x, y, z):
            permute = x.permute(0, 2, 1)
            x.device_mesh
            permute2 = permute.contiguous()
            layer_norm = torch.nn.functional.layer_norm(permute2, (4,), y, z, 1e-05)
            out = layer_norm.permute(0, 2, 1)
            return out

        x = torch.randn(4, 2, 4, requires_grad=True, device=self.device_type)
        x_dt = DTensor.from_local(x, mesh, [Shard(1)], run_check=False)

        y = torch.randn(4, requires_grad=True, device=self.device_type)
        y_dt = DTensor.from_local(y, mesh, [Replicate()], run_check=False)

        z = torch.randn(4, requires_grad=True, device=self.device_type)
        z_dt = DTensor.from_local(z, mesh, [Replicate()], run_check=False)

        opt_fn = torch.compile(fn, backend="inductor", fullgraph=True)
        tmp_dt = opt_fn(x_dt, y_dt, z_dt)
        out_dt = torch.matmul(tmp_dt, x_dt).permute(0, 2, 1)
        out_dt.sum().backward()

    @unittest.skipIf(
        IS_LINUX or TEST_WITH_SLOW, "https://github.com/pytorch/pytorch/issues/180656"
    )
    def test_dynamo_dtensor_from_local_redistribute(self):
        mesh = DeviceMesh(self.device_type, torch.arange(self.world_size))

        # pass in tensor as inputs/outputs, create DTensor and run redistribute
        # (allgather collective) inside the fn
        def fn(x):
            dt = DTensor.from_local(x, mesh, [Shard(0)], run_check=False)
            return dt.redistribute(mesh, [Replicate()]).to_local() + 2

        x = torch.ones(1)
        ref = fn(x)
        backend = AotEagerAndRecordGraphs()
        opt_fn = torch.compile(fn, backend=backend, fullgraph=True)
        res = opt_fn(x)
        self.assertEqual(res, ref)
        self.assertExpectedInline(
            str(backend.graphs[0].code).strip(),
            """\
def forward(self, L_x_ : torch.Tensor, L_mesh_ : torch.distributed.device_mesh.DeviceMesh):
    l_x_ = L_x_
    l_mesh_ = L_mesh_
    dt = torch.distributed.tensor._api.from_local(l_x_, l_mesh_, [torch.distributed.tensor.placement_types.Shard(dim=0)], run_check = False);  l_x_ = None
    redistribute = dt.redistribute(l_mesh_, [torch.distributed.tensor.placement_types.Replicate()]);  dt = l_mesh_ = None
    to_local = redistribute.to_local();  redistribute = None
    add = to_local + 2;  to_local = None
    return (add,)""",
        )
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        res = opt_fn(x)
        self.assertEqual(res, ref)

        def redistribute_kwargs_fn(x):
            dt = DTensor.from_local(x, mesh, [Shard(0)], run_check=False)
            return (
                dt.redistribute(device_mesh=mesh, placements=[Replicate()]).to_local()
                + 2
            )

        x = torch.ones(1)
        ref = redistribute_kwargs_fn(x)
        backend = AotEagerAndRecordGraphs()
        opt_kwargs_fn = torch.compile(
            redistribute_kwargs_fn, backend=backend, fullgraph=True
        )
        res = opt_kwargs_fn(x)
        self.assertEqual(res, ref)
        self.assertExpectedInline(
            str(backend.graphs[0].code).strip(),
            """\
def forward(self, L_x_ : torch.Tensor, L_mesh_ : torch.distributed.device_mesh.DeviceMesh):
    l_x_ = L_x_
    l_mesh_ = L_mesh_
    dt = torch.distributed.tensor._api.from_local(l_x_, l_mesh_, [torch.distributed.tensor.placement_types.Shard(dim=0)], run_check = False);  l_x_ = None
    redistribute = dt.redistribute(device_mesh = l_mesh_, placements = [torch.distributed.tensor.placement_types.Replicate()]);  dt = l_mesh_ = None
    to_local = redistribute.to_local();  redistribute = None
    add = to_local + 2;  to_local = None
    return (add,)""",
        )

        # This should not throw a BypassAOTAutogradCache error
        check_cacheable(backend.graphs[0])

    @skipIfHpu
    def test_dynamo_dtensor_from_local_redistribute_async(self):
        mesh = DeviceMesh(self.device_type, torch.arange(self.world_size))
        from torch.distributed._functional_collectives import AsyncCollectiveTensor

        # pass in tensor as inputs/outputs, create DTensor and run redistribute
        # (allgather collective) inside the fn
        def fn(x):
            dt = DTensor.from_local(x, mesh, [Shard(0)], run_check=False)
            out = dt.redistribute(mesh, [Replicate()], async_op=True).to_local()
            if isinstance(out, AsyncCollectiveTensor):
                return out.wait()
            else:
                return out

        x = torch.ones(1)
        ref = fn(x)
        cnt = torch._dynamo.testing.CompileCounterWithBackend("aot_eager")
        opt_fn = torch.compile(fn, backend=cnt, fullgraph=True)
        res = opt_fn(x)
        self.assertEqual(res, ref)

    def test_dtensor_dont_recompile_on_same_placement_devicemesh(self):
        cnt = torch._dynamo.testing.CompileCounterWithBackend("inductor")

        @torch.compile(backend=cnt)
        def fn(x):
            DTensor.from_local(x, mesh, [placement], run_check=False)

        x = torch.ones(4, 4, requires_grad=True)

        mesh = DeviceMesh(self.device_type, torch.arange(self.world_size))
        placement = Shard(1)
        fn(x)

        mesh = DeviceMesh(self.device_type, torch.arange(self.world_size))
        placement = Shard(1)
        # no recompile, placement is unchanged
        fn(x)

        mesh = DeviceMesh(self.device_type, torch.arange(self.world_size))
        placement = Partial()
        # recompile since placement is different
        fn(x)

        mesh = DeviceMesh(self.device_type, torch.arange(self.world_size))
        placement = Partial()
        # no recompile, placement is unchanged
        fn(x)

        # 2 total frames (one for Partial(), one for Shard())
        self.assertEqual(cnt.frame_count, 2)

    def test_dtensor_dynamo_device_mesh_attrs(self):
        mesh = DeviceMesh(self.device_type, torch.arange(self.world_size))

        # pass in tensor as inputs/outputs, create DTensor and run redistribute
        # (allgather collective) inside the fn
        def fn(x_dt):
            if x_dt.device_mesh.device_type == f"{self.device_type}":
                return x_dt + 1
            else:
                return x_dt + 2

        x = torch.ones(4, 4)
        x_dt = DTensor.from_local(x, mesh, [Shard(0)], run_check=False)
        ref = fn(x_dt)

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        res = opt_fn(x_dt)
        self.assertEqual(ref, res)

    @skipIfHpu
    def test_graph_input_is_async(self):
        from torch.distributed._functional_collectives import AsyncCollectiveTensor

        mesh = DeviceMesh(self.device_type, torch.arange(self.world_size))

        def fn(x):
            return x.sin().sin()

        opt_fn = torch.compile(fn, backend=aot_eager_graph, fullgraph=True)

        x = torch.randn(4, 4, requires_grad=True)
        x_dt = DTensor.from_local(x, mesh, [Shard(0)], run_check=False)
        x2 = x_dt.redistribute(mesh, [Replicate()], async_op=True)
        x2 = x2.to_local()
        self.assertTrue(isinstance(x2, AsyncCollectiveTensor))
        opt_fn(x2)
        # ACTs are unwrapped before AOT autograd tracing in
        # process_inputs, so the graph receives a plain tensor with
        # no wait_tensor op.
        self.assertExpectedInline(
            str(fw_graph_cell[0]).strip(),
            """\
def forward(self, arg0_1):
    sin = torch.ops.aten.sin.default(arg0_1);  arg0_1 = None
    sin_1 = torch.ops.aten.sin.default(sin);  sin = None
    return (sin_1,)""",
        )

    @skipIfTorchDynamo()
    def test_unwrap_async_collective_tensor_tangent(self):
        from torch.distributed._functional_collectives import AsyncCollectiveTensor

        def fn(x):
            return x.clone()

        ref_x = TwoTensor(
            torch.randn(2, 3, requires_grad=True), torch.randn(2, 3, requires_grad=True)
        )
        ref_y = fn(ref_x)

        ref_y.backward(gradient=TwoTensor(torch.randn(2, 3), torch.randn(2, 3)))

        fn_comp = torch.compile(fn, fullgraph=True)

        x = TwoTensor(
            torch.randn(2, 3, requires_grad=True), torch.randn(2, 3, requires_grad=True)
        )
        y = fn_comp(x)
        y.backward(gradient=TwoTensor(torch.randn(2, 3), torch.randn(2, 3)))

        x2 = TwoTensor(
            torch.randn(2, 3, requires_grad=True), torch.randn(2, 3, requires_grad=True)
        )
        y2 = fn_comp(x2)
        y2.backward(
            gradient=TwoTensor(
                AsyncCollectiveTensor(torch.randn(2, 3)),
                AsyncCollectiveTensor(torch.randn(2, 3)),
            )
        )

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    def test_dtensor_partial_placement_graph_output(self):
        mesh = DeviceMesh(self.device_type, torch.arange(self.world_size))

        def fn(x):
            return x + x

        x = torch.randn(4, 4, requires_grad=True)
        x_dt = DTensor.from_local(x, mesh, [Partial()], run_check=False)

        y = torch.randn(4, 4, requires_grad=True)
        y_dt = DTensor.from_local(y, mesh, [Replicate()], run_check=False)

        opt_fn = torch.compile(fn, backend="inductor", fullgraph=True)
        tmp_dt = opt_fn(x_dt)
        out_dt = torch.matmul(tmp_dt, y_dt)
        out_dt.sum().backward()

    @unittest.skipIf(
        torch._inductor.config.triton.native_matmul, "Matmul is now generated"
    )
    def _test_tp_compile_comm_reordering(self):
        class FakeAttention(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.wq = nn.Linear(16, 16)
                self.wk = nn.Linear(16, 16)
                self.wv = nn.Linear(16, 16)
                self.wo = nn.Linear(16, 16)

            def forward(self, x):
                xq = self.wq(x)
                xk = self.wk(x)
                xv = self.wv(x)
                # fake attention:
                xo = xq + xk + xv
                return self.wo(xo)

        class FakeTransformerBlock(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.attn = FakeAttention()

            def forward(self, x):
                return self.attn(x)

        class FakeTransformer(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.block = FakeTransformerBlock()

            def forward(self, input):
                return self.block(input)

        model = FakeTransformer().to(self.device_type)

        tp_mesh = init_device_mesh(self.device_type, (2,), mesh_dim_names=("tp",))

        # apply sequence parallel
        parallel_plan = {
            "attn": PrepareModuleInput(
                input_layouts=Shard(0), desired_input_layouts=Replicate()
            ),
            "attn.wq": ColwiseParallel(),
            "attn.wk": ColwiseParallel(),
            "attn.wv": ColwiseParallel(),
            "attn.wo": RowwiseParallel(output_layouts=Shard(0)),
        }

        parallelize_module(
            module=model.block,
            device_mesh=tp_mesh,
            parallelize_plan=parallel_plan,
        )

        cnt = torch._dynamo.testing.CompileCounterWithBackend("inductor")
        compiled_model = torch.compile(model, backend=cnt, fullgraph=True)
        inp = torch.rand(20, 16).to(self.device_type)
        out = compiled_model(inp)
        out.sum().backward()
        self.assertEqual(cnt.frame_count, 1)

        code = run_and_get_triton_code(compiled_model, inp)
        FileCheck().check(
            "buf0 = torch.ops._c10d_functional.all_gather_into_tensor.default(primal"
        ).check("torch.ops._c10d_functional.wait_tensor.default(buf0").check(
            "extern_kernels.mm(buf0,"
        ).run(code)

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @skip_if_lt_x_gpu(1)
    # TODO: somehow inductor bg compile threads are causing hangs at exit with distributed work dtor
    @patch.object(torch._inductor.config, "compile_threads", 1)
    @patch.object(torch._inductor.config, "reorder_for_compute_comm_overlap", True)
    def test_tp_compile_comm_reordering(self):
        self._test_tp_compile_comm_reordering()

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @skip_if_lt_x_gpu(1)
    # TODO: somehow inductor bg compile threads are causing hangs at exit with distributed work dtor
    @patch.object(torch._inductor.config, "compile_threads", 1)
    @patch.object(torch._inductor.config, "reorder_for_compute_comm_overlap", True)
    @torch._inductor.config.patch("graph_partition", True)
    def test_tp_compile_comm_reordering_graph_partition(self):
        self._test_tp_compile_comm_reordering()

    @torch._dynamo.config.patch(force_compile_during_fx_trace=True)
    def test_make_fx_with_invoke_subgraph_dtensor(self):
        """Test that make_fx can trace over torch.compile with invoke_subgraph backend and DTensor.

        This tests the scenario where:
        1. An outer make_fx traces a function
        2. Inside that function, a torch.compile'd function with invoke_subgraph backend is called
        3. The compiled function operates on DTensor inputs
        4. The invoke_subgraph HOP should appear in the traced graph
        """
        from torch.fx.experimental.proxy_tensor import make_fx

        mesh = DeviceMesh("cpu", torch.arange(self.world_size))

        torch._dynamo.reset()

        def inner_fn(dt):
            # Redistribute DTensor
            return dt.redistribute(mesh, [Replicate()])

        compiled_fn = torch.compile(inner_fn, backend="invoke_subgraph", fullgraph=True)

        def outer_fn(x):
            # Convert plain tensor to DTensor
            dt = DTensor.from_local(x + 1, mesh, [Shard(0)], run_check=False)
            # Call compiled function with DTensor
            dt_out = compiled_fn(dt)
            # Convert back to plain tensor
            return dt_out.to_local()

        x = torch.randn(4, 4, device="cpu")

        # Trace with make_fx
        traced = make_fx(
            outer_fn, tracing_mode="fake", _disable_torch_fn_metadata_mode=True
        )(x)

        # Verify the full graph structure including invoke_subgraph
        graph_str = "\n".join(
            line.rstrip()
            for line in traced.print_readable(print_output=False).strip().split("\n")
        )
        self.assertExpectedInline(
            graph_str,
            """\
class outer_fn(torch.nn.Module):
    def forward(self, x_1: "f32[4, 4]"):
        # No stacktrace found for following nodes
        add: "f32[4, 4]" = torch.ops.aten.add.Tensor(x_1, 1);  x_1 = None
        view: "f32[4, 4]" = torch.ops.aten.view.default(add, [4, 4]);  add = None
        repeated_subgraph0 = self.repeated_subgraph0
        _opaque_obj0 = self._opaque_obj0
        _opaque_obj0_1 = self._opaque_obj0
        invoke_subgraph = torch.ops.higher_order.invoke_subgraph(repeated_subgraph0, 'invoke_subgraph_0', view, _opaque_obj0, _opaque_obj0_1);  repeated_subgraph0 = view = _opaque_obj0 = _opaque_obj0_1 = None
        getitem: "f32[8, 4]" = invoke_subgraph[0]
        getitem_1 = invoke_subgraph[1];  invoke_subgraph = getitem_1 = None
        view_1: "f32[8, 4]" = torch.ops.aten.view.default(getitem, [8, 4]);  getitem = None
        return view_1

    class repeated_subgraph0(torch.nn.Module):
        def forward(self, arg0_1: "f32[4, 4]", arg1_1, arg2_1):
            # No stacktrace found for following nodes
            all_gather_into_tensor: "f32[8, 4]" = torch.ops._c10d_functional.all_gather_into_tensor.default(arg0_1, 2, '0');  arg0_1 = None
            wait_tensor: "f32[8, 4]" = torch.ops._c10d_functional.wait_tensor.default(all_gather_into_tensor);  all_gather_into_tensor = None
            return (wait_tensor, arg2_1)""",
        )

    @torch._dynamo.config.patch(force_compile_during_fx_trace=True)
    def test_aot_autograd_over_dynamo_dtensor_requires_grad(self):
        """Test AOTAutograd over Dynamo with DTensor inputs/outputs and requires_grad.

        This tests the scenario where:
        1. An outer aot_function traces a function with DTensor requires_grad inputs
        2. Inside that function, a torch.compile'd function with invoke_subgraph backend is called
        3. Both inner and outer operate on DTensors
        4. The inner Dynamo region should only be compiled once
        """
        from torch._dynamo.testing import CompileCounterWithBackend
        from torch._functorch.aot_autograd import aot_function
        from torch._functorch.compilers import nop

        mesh = DeviceMesh(self.device_type, torch.arange(self.world_size))

        torch._dynamo.reset()

        # Use a compile counter to track how many times Dynamo compiles
        compile_counter = CompileCounterWithBackend("invoke_subgraph")

        def inner_fn(dt):
            # Simple operation on DTensor
            return dt * 2 + 1

        compiled_fn = torch.compile(inner_fn, backend=compile_counter)

        def outer_fn(dt):
            # Outer function also operates on DTensor
            dt2 = dt + 1
            dt3 = compiled_fn(dt2)
            return dt3.sum()

        # Create DTensor with requires_grad
        local_tensor = torch.randn(4, 4, requires_grad=True)
        dt_input = DTensor.from_local(local_tensor, mesh, [Shard(0)], run_check=False)

        # Track forward graph to verify invoke_subgraph appears
        fw_graph = None

        def fw_compiler(gm, example_inputs):
            nonlocal fw_graph
            fw_graph = gm
            return gm

        aot_fn = aot_function(
            outer_fn,
            fw_compiler=fw_compiler,
            bw_compiler=nop,
            _disable_torch_fn_metadata_mode=True,
        )

        # Run forward and backward
        result = aot_fn(dt_input)
        result.backward()

        # Check that we got a forward graph
        self.assertIsNotNone(fw_graph, "Expected a forward graph")

        # Check compile count - should be exactly 1 compilation
        self.assertEqual(
            compile_counter.frame_count,
            1,
            lambda msg: f"{msg}\nExpected 1 compilation, got {compile_counter.frame_count}",
        )

    def test_device_mesh_slice(self):
        dist.destroy_process_group()
        dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=8)
        mesh = init_device_mesh(self.device_type, (2, 4), mesh_dim_names=("dp", "tp"))

        def fn(x):
            tp_mesh = mesh["tp"]
            dt = DTensor.from_local(x, tp_mesh, [Shard(0)], run_check=False)
            if "tp" not in dt.device_mesh.mesh_dim_names:
                return x
            return dt.to_local()

        x = torch.randn(4, 4)
        res = fn(x)
        traced = make_fx(fn, tracing_mode="fake")(x)
        self.assertEqual(traced(x), res)

        compiled = torch.compile(fn, backend="aot_eager")(x)
        self.assertEqual(compiled, res)

    def test_compile_redistribute_flattened_mesh(self):
        """
        Test that redistribute works with pre-flattened meshes during compile.

        When redistributing from [Shard, Shard, Replicate] to [Replicate, Replicate, Replicate]
        on a 3D mesh, DTensor can optimize by using a single all-gather on the flattened
        mesh instead of 2 sequential all-gathers. This requires the flattened mesh to be
        pre-created before compile to avoid tracing issues.
        """
        dist.destroy_process_group()
        dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=8)

        mesh = init_device_mesh(
            self.device_type, (2, 2, 2), mesh_dim_names=("fsdp", "cp", "tp")
        )
        # Pre-create flattened mesh for fsdp+cp before compile
        mesh["fsdp", "cp"]._flatten()

        def redistribute_fn(x):
            return x.redistribute(placements=[Replicate(), Replicate(), Replicate()])

        input_dt = DTensor.from_local(
            torch.randn(4, 8, device=self.device_type, requires_grad=True),
            device_mesh=mesh,
            placements=[Shard(0), Shard(0), Replicate()],
            run_check=False,
        )

        compiled_fn = torch.compile(
            redistribute_fn, fullgraph=True, backend="aot_eager"
        )
        result = compiled_fn(input_dt)
        self.assertEqual(result.placements, (Replicate(), Replicate(), Replicate()))

        # Test backward pass
        result.sum().backward()

    @torch._dynamo.config.patch(force_compile_during_fx_trace=True)
    def test_flattened_submesh_no_getattr_compile_on_one_rank(self):
        """When compile_on_one_rank=True, the flattened submesh should appear as a
        custom op call_function node (derived from the mesh graph input) rather than
        as a get_attr constant holding an unpicklable ProcessGroup."""
        from torch._library.fake_class_registry import FakeScriptObject

        dist.destroy_process_group()
        dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=4)

        mesh = init_device_mesh(self.device_type, (2, 2), mesh_dim_names=("dp", "tp"))
        mesh["dp", "tp"]._flatten("dp_tp")

        import torch._functorch._aot_autograd.graph_compile as gc

        orig = gc._aot_stage2a_partition
        device_mesh_getattr_count = [0]

        def check_partition(fx_g, joint_inputs, *args, **kwargs):
            result = orig(fx_g, joint_inputs, *args, **kwargs)
            fw_module, bw_module = result[0], result[1]
            count = 0
            for gm in (fw_module, bw_module):
                for node in gm.graph.nodes:
                    if node.op != "get_attr":
                        continue
                    val = getattr(gm, node.target, None)
                    if isinstance(val, FakeScriptObject):
                        val = getattr(val, "real_obj", val)
                    if isinstance(val, DeviceMesh):
                        count += 1
            device_mesh_getattr_count[0] = count
            return result

        gc._aot_stage2a_partition = check_partition
        torch._functorch._aot_autograd.graph_compile._aot_stage2a_partition = (
            check_partition
        )
        try:
            torch._dynamo.reset()
            with torch.compiler.config.patch(compile_on_one_rank=True):

                def fn(x, mesh):
                    dt = DTensor.from_local(
                        x, mesh, [Shard(0), Shard(0)], run_check=False
                    )
                    return (
                        dt.redistribute(mesh, [Replicate(), Replicate()])
                        .to_local()
                        .sum()
                    )

                compiled = torch.compile(fn)
                x = torch.randn(4, 4, requires_grad=True)
                loss = compiled(x, mesh)
                loss.backward()

            self.assertEqual(
                device_mesh_getattr_count[0],
                0,
                "DeviceMesh get_attr nodes survived into partitioned graphs; "
                "the flattened submesh should use a custom op instead",
            )
        finally:
            gc._aot_stage2a_partition = orig
            torch._functorch._aot_autograd.graph_compile._aot_stage2a_partition = orig
            dist.destroy_process_group()
            dist.init_process_group(
                "fake", store=FakeStore(), rank=0, world_size=self.world_size
            )

    def test_sibling_submesh_reconstruct_from_ancestor(self):
        """When a closure captures an FSDP submesh while a sibling mesh (the
        concatenated fsdp+tp mesh) is a graph input, the closure-captured mesh
        must be reconstructed via _get_submesh — not baked as a get_attr
        constant that breaks serialization.

        This reproduces the SimpleFSDP + TP pattern: ReplicateComputation
        captures the FSDP submesh as self.device_mesh, while parameters are
        DTensors on DeviceMesh._concatenate([fsdp_mesh, tp_mesh]). With a
        1D world mesh unflattened into (fsdp, tp), the root mesh has dim
        name 'world' — so the reconstruct_fn must find the concatenated
        ancestor (which contains 'fsdp') rather than looking only at root.
        """
        from torch._library.fake_class_registry import FakeScriptObject

        dist.destroy_process_group()
        dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=8)

        try:
            # Build 1D world mesh → unflatten → (fsdp=4, tp=2)
            world_mesh = init_device_mesh(
                self.device_type, (8,), mesh_dim_names=("world",)
            )
            dense_mesh = world_mesh._unflatten(0, (4, 2), ("fsdp", "tp"))
            fsdp_mesh = dense_mesh["fsdp"]
            tp_mesh = dense_mesh["tp"]

            # Concatenate like SimpleFSDP's _distribute_dtensor does
            concat_mesh = DeviceMesh._concatenate([fsdp_mesh, tp_mesh])

            with torch.compiler.config.patch(compile_on_one_rank=True):

                def fn(local_tensor, concat_mesh_input):
                    # concat_mesh_input is a graph input (placeholder).
                    # Simulate SimpleFSDP: create DTensor on concat mesh,
                    # extract local, re-wrap on the closure-captured
                    # fsdp_mesh, then all-gather.
                    dt = DTensor.from_local(
                        local_tensor,
                        concat_mesh_input,
                        [Shard(0), Shard(1)],
                        run_check=False,
                    )
                    local = dt.to_local()
                    fsdp_dt = DTensor.from_local(
                        local, fsdp_mesh, [Shard(0)], run_check=False
                    )
                    return (
                        fsdp_dt.redistribute(fsdp_mesh, [Replicate()]).to_local().sum()
                    )

                local_t = torch.randn(4, 4)
                gm = make_fx(fn, tracing_mode="fake")(local_t, concat_mesh)

            device_mesh_getattr_count = 0
            for node in gm.graph.nodes:
                if node.op != "get_attr":
                    continue
                val = getattr(gm, node.target, None)
                if isinstance(val, FakeScriptObject):
                    val = getattr(val, "real_obj", val)
                if isinstance(val, DeviceMesh):
                    device_mesh_getattr_count += 1

            self.assertEqual(
                device_mesh_getattr_count,
                0,
                "DeviceMesh get_attr nodes found; the closure-captured FSDP "
                "submesh should be reconstructed from the tracked concatenated "
                "ancestor via _get_submesh, not baked as a constant",
            )

            submesh_ops = [
                node
                for node in gm.graph.nodes
                if node.op == "call_function" and "get_submesh" in str(node.target)
            ]
            self.assertGreater(
                len(submesh_ops),
                0,
                "Expected _get_submesh call to derive the FSDP submesh from "
                "the tracked concatenated ancestor mesh",
            )
        finally:
            dist.destroy_process_group()
            dist.init_process_group(
                "fake", store=FakeStore(), rank=0, world_size=self.world_size
            )

    def test_to_local_symbolic_sizes_non_sharded_dims(self):
        # Checks that symbolic sizes are not polluted by the sharding
        # in to_local - for instance we could incorrectly have (16 * (s27//2))
        # as opposed to just (8 * s27) which enables correct generation
        # https://github.com/pytorch/pytorch/issues/175690
        mesh = DeviceMesh(self.device_type, torch.arange(self.world_size))

        def fn(x):
            local = x.narrow(1, 0, x.shape[1] // self.world_size)
            dt = DTensor.from_local(
                local,
                mesh,
                [Shard(1)],
                run_check=False,
                shape=x.shape,
                stride=x.stride(),
            )
            r = dt.redistribute(placements=[Replicate()])
            out = r.to_local()
            return out.view(out.shape[0], -1)

        inp = torch.randn(1, 10, 8)
        torch._dynamo.mark_dynamic(inp, 1)

        backend = AotEagerAndRecordGraphs()
        opt_fn = torch.compile(fn, backend=backend, fullgraph=True)
        result = opt_fn(inp)
        self.assertEqual(result, fn(inp))

        # The view shape should use the clean symbol (s0), not 2*((s0//2)).
        fw_code = backend.fw_graphs[0].print_readable(print_output=False)
        for line in fw_code.splitlines():
            if "view" in line and "-1" in line:
                self.assertNotIn(
                    "//", line, lambda msg: f"{msg}\nPolluted symbolic shape: {line}"
                )

    def test_max_min_dynamic_shard_dim(self):
        # The empty-shard check of max and min must not guard on a dynamic size:
        # on 4 ranks, sizes 5, 6 and 9 in the marked range [4, 40] leave a rank
        # empty, so a guarding check would narrow the range and fail to compile.
        # Non-constant sizes count as non-empty, so the result stays Partial.
        dist.destroy_process_group()
        dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=4)
        mesh = DeviceMesh(self.device_type, torch.arange(4))
        fns = {
            "max": (torch.max, Partial("max")),
            "amax": (lambda t: torch.amax(t, 0), Partial("max")),
        }
        for name, (fn, placement) in fns.items():
            torch._dynamo.reset()
            x = distribute_tensor(torch.rand(17, 4), mesh, [Shard(0)])
            torch._dynamo.mark_dynamic(x, 0, min=4, max=40)
            out = torch.compile(fn, backend="eager", fullgraph=True)(x)
            self.assertEqual(out.placements, (placement,), msg=name)
            self.assertEqual(out.to_local(), fn(x.to_local()), msg=name)

    def test_to_local_symbolic_sizes_uneven_shard(self):
        # Regression test to ensure our narrow changes does not cause any
        # unintentional incorrectness
        mesh = DeviceMesh(self.device_type, torch.arange(self.world_size))

        def fn(x):
            local = x.narrow(1, 0, x.shape[1] // self.world_size)
            dt = DTensor.from_local(
                local,
                mesh,
                [Shard(1)],
                run_check=False,
                shape=x.shape,
                stride=x.stride(),
            )
            r = dt.redistribute(placements=[Replicate()])
            out = r.to_local()
            return out.view(out.shape[0], -1)

        opt_fn = torch.compile(fn, backend="aot_eager")

        # Divisible: 10 % 2 == 0
        inp_even = torch.randn(1, 10, 8)
        torch._dynamo.mark_dynamic(inp_even, 1)
        result = opt_fn(inp_even)
        self.assertEqual(result, fn(inp_even))

        # Non-divisible: 9 % 2 != 0, exercises padding/unpadding + recompile
        # - most importantly ensures correctness
        inp_odd = torch.randn(1, 9, 8)
        torch._dynamo.mark_dynamic(inp_odd, 1)
        result = opt_fn(inp_odd)
        self.assertEqual(result, fn(inp_odd))

    def test_mesh_get_process_group_1d(self):
        mesh = DeviceMesh(self.device_type, torch.arange(self.world_size))
        pg = torch.ops._dtensor.mesh_get_process_group(mesh, 0)
        self.assertIsInstance(pg, dist.ProcessGroup)
        self.assertEqual(pg, mesh.get_group(0))

    def test_mesh_get_process_group_2d(self):
        dist.destroy_process_group()
        dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=4)

        mesh = DeviceMesh(self.device_type, torch.arange(4).reshape(2, 2))
        for dim in range(2):
            pg = torch.ops._dtensor.mesh_get_process_group(mesh, dim)
            self.assertIsInstance(pg, dist.ProcessGroup)
            self.assertEqual(pg, mesh.get_group(dim))

    def test_mesh_get_process_group_fake(self):
        from torch._library.fake_class_registry import (
            FakeScriptObject,
            maybe_to_fake_obj,
        )
        from torch._subclasses.fake_tensor import FakeTensorMode

        mesh = DeviceMesh(self.device_type, torch.arange(self.world_size))

        with FakeTensorMode() as fake_mode:
            fake_mesh = maybe_to_fake_obj(fake_mode, mesh)
            self.assertIsInstance(fake_mesh, FakeScriptObject)

            pg = torch.ops._dtensor.mesh_get_process_group(fake_mesh, 0)
            self.assertIsInstance(pg, dist.ProcessGroup)
            self.assertEqual(pg, mesh.get_group(0))

    def test_resolve_group_uses_op_with_compile_on_one_rank(self):
        """Test that _resolve_group returns a ProcessGroup (not a string name)
        when compile_on_one_rank is enabled, for both 1D mesh and (mesh, dim)
        tuple inputs. Also tests that _group_or_group_name passes through the
        ProcessGroup instead of extracting .group_name."""
        from torch.distributed._functional_collectives import (
            _group_or_group_name,
            _resolve_group,
        )

        mesh_1d = DeviceMesh(self.device_type, torch.arange(self.world_size))

        dist.destroy_process_group()
        dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=4)
        mesh_2d = DeviceMesh(self.device_type, torch.arange(4).reshape(2, 2))

        with torch.compiler.config.patch(compile_on_one_rank=True):
            # 1D mesh
            result = _resolve_group(mesh_1d)
            self.assertIsInstance(result, dist.ProcessGroup)
            self.assertEqual(result, mesh_1d.get_group(0))

            # (mesh, dim) tuple
            for dim in range(2):
                result = _resolve_group((mesh_2d, dim))
                self.assertIsInstance(result, dist.ProcessGroup)
                self.assertEqual(result, mesh_2d.get_group(dim))

            # _group_or_group_name passes ProcessGroup through
            pg = mesh_1d.get_group(0)
            result = _group_or_group_name(pg)
            self.assertIs(result, pg)

        # Without compile_on_one_rank, _resolve_group returns a string name
        result = _resolve_group(mesh_1d)
        self.assertIsInstance(result, str)

    @unittest.skipIf(not torch.accelerator.is_available(), "accelerator not available")
    def test_no_device_mesh_getattr_in_tp_dp_joint_graph(self):
        """Backward closures of DTensor ops should not capture DeviceMesh as
        get_attr constants in the joint graph (they break AOTAutograd cache
        serialization because ProcessGroups are unpicklable)."""
        from torch._library.fake_class_registry import FakeScriptObject

        # Need world_size=4 for a 2x2 mesh; re-init the fake PG.
        dist.destroy_process_group()
        dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=4)

        def _distribute_dtensor(
            tensor: DTensor,
            device_mesh: DeviceMesh,
            dp_placements: tuple[Placement, ...],
        ) -> DTensor:
            inner_spec = tensor._spec
            spanned_mesh = DeviceMesh._concatenate([device_mesh, inner_spec.mesh])
            shard_dim = dp_placements[0].dim
            split_factor = inner_spec.num_shards_map[shard_dim]
            tensor_placement = (
                (
                    _StridedShard(shard_dim, split_factor=split_factor)
                    if split_factor > 1
                    else dp_placements[0]
                ),
            ) + inner_spec.placements
            current_spec = DTensorSpec(
                mesh=device_mesh,
                placements=(Replicate(),) * len(dp_placements),
                tensor_meta=inner_spec.tensor_meta,
            )
            target_spec = DTensorSpec(
                mesh=device_mesh,
                placements=tuple(dp_placements),
                tensor_meta=inner_spec.tensor_meta,
            )
            result_tensor = redistribute_local_tensor(
                tensor._local_tensor,
                current_spec=current_spec,
                target_spec=target_spec,
            )
            return DTensor(
                result_tensor.requires_grad_(tensor.requires_grad),
                DTensorSpec(
                    mesh=spanned_mesh,
                    placements=tensor_placement,
                    tensor_meta=inner_spec.tensor_meta,
                ),
                requires_grad=tensor.requires_grad,
            )

        class ReplicateComputation(nn.Module):
            def __init__(self, device_mesh, param_sharding):
                super().__init__()
                self.device_mesh = device_mesh
                self.param_sharding = param_sharding
                self.compute_placements = [Replicate()] * device_mesh.ndim
                self.grad_placements = [Partial(reduce_op="sum")] * device_mesh.ndim

            def forward(self, x):
                non_dp_mesh_dims = x._spec.mesh.ndim - self.device_mesh.ndim
                sharded_dtensor = DTensor.from_local(
                    x.to_local(), self.device_mesh, self.param_sharding
                )
                replicated_local_tensor = sharded_dtensor.redistribute(
                    placements=self.compute_placements,
                ).to_local(grad_placements=self.grad_placements)
                non_dp_placements = tuple(x._spec.placements[-non_dp_mesh_dims:])
                non_dp_mesh_dim_names = tuple(
                    x._spec.mesh.mesh_dim_names[-non_dp_mesh_dims:]
                )
                non_dp_mesh = x._spec.mesh[non_dp_mesh_dim_names]
                return DTensor.from_local(
                    replicated_local_tensor, non_dp_mesh, non_dp_placements
                )

        param_sharding = (Shard(0),)
        wrap_idx = [0]

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear1 = nn.Linear(16, 16, bias=False)
                self.linear2 = nn.Linear(16, 16, bias=False)

            def forward(self, x):
                return self.linear2(torch.relu(self.linear1(x))).sum()

        with torch.compiler.config.patch("compile_on_one_rank", True):
            device = torch.device(f"{self.device_type}:0")
            torch.accelerator.set_device_index(0)
            mesh_2d = init_device_mesh(
                self.device_type, (2, 2), mesh_dim_names=("fsdp", "tp")
            )
            dp_mesh = mesh_2d["fsdp"]

            with torch.device("meta"):
                model = Model()
            parallelize_module(
                model,
                mesh_2d["tp"],
                {
                    "linear1": ColwiseParallel(),
                    "linear2": RowwiseParallel(),
                },
            )
            # Apply data parallelism with parametrization
            for mod in model.modules():
                params_dict = dict(mod.named_parameters(recurse=False))
                for p_name, p in params_dict.items():
                    mod.register_parameter(
                        p_name,
                        nn.Parameter(_distribute_dtensor(p, dp_mesh, param_sharding)),
                    )
                parametrization = ReplicateComputation(dp_mesh, param_sharding)
                props = {
                    pn: property(
                        lambda self, _pn=pn: parametrization(self._parameters[_pn])
                    )
                    for pn in params_dict
                }
                idx = wrap_idx[0]
                wrap_idx[0] += 1
                cls = type(
                    f"SimpleFSDP{mod.__class__.__name__}_{idx}",
                    (mod.__class__,),
                    props,
                )
                mod.__class__ = cls
                sys.modules[cls.__module__].__dict__[cls.__name__] = cls

            model.to_empty(device=device)
            with (
                torch.compiler.config.patch("compile_on_one_rank", False),
                torch.no_grad(),
            ):
                for p in model.parameters():
                    p.fill_(0.01)
            model.train()

            x = torch.randn(4, 16, device=device)
            with (
                torch._dynamo.config.patch(fake_tensor_cache_enabled=False),
                torch.fx.traceback.preserve_node_meta(),
            ):
                gm = dynamo_graph_capture_for_export(model)(x)
                tracing_context = gm.meta["tracing_context"]

            with tracing(tracing_context), ExitStack() as stack:
                jwd = aot_export_joint_with_descriptors(stack, gm, (x,))

            for node in jwd.graph_module.graph.nodes:
                if node.op != "get_attr":
                    continue
                val = getattr(jwd.graph_module, node.target, None)
                if isinstance(val, FakeScriptObject):
                    val = getattr(val, "real_obj", val)
                self.assertNotIsInstance(
                    val,
                    DeviceMesh,
                    "DeviceMesh should not appear as get_attr in the joint graph",
                )

    def test_compile_optimizer_grad_view_base_dim_mismatch(self):
        # Regression test for https://github.com/pytorch/pytorch/issues/176667
        # When param._local_tensor is a view of an N-D base but
        # grad._local_tensor is a view of a 1-D base (as in FSDP2's flat
        # gradient buffer), dynamo's meta tensor creation must not reuse the
        # param's symbolic context for the grad.
        mesh = DeviceMesh(self.device_type, torch.arange(self.world_size))

        # param: view of 2D base (simulates FSDP2 reshard padding)
        param_local = torch.randn(32, 256)[:16]
        param = DTensor.from_local(param_local, mesh, [Replicate()], run_check=False)
        param.requires_grad_(True)
        param.retain_grad()

        # grad: view of 1D base (simulates FSDP2 flat gradient buffer)
        grad_local = torch.randn(16 * 256 + 1000)[: 16 * 256].view(16, 256)
        param.grad = DTensor.from_local(
            grad_local, mesh, [Replicate()], run_check=False
        )

        opt = torch.optim.Adam([param], lr=1e-3)
        compiled_step = torch.compile(opt.step, backend="aot_eager")
        compiled_step()

    def test_pad_tensor_no_guard_on_symbolic_pad_size(self):
        """pad_tensor must not create a guard that concretizes symbolic pad sizes.

        When tracing with make_fx in symbolic mode, pad_size may be a SymInt
        (e.g., for uneven DTensor sharding where local shard sizes vary by
        rank). guard_or_false(pad_size == 0) must not be evaluated during
        tracing, otherwise it creates a guard that collapses the SymInt to its
        hint value, making the graph rank-specific instead of rank-independent.
        """
        from torch._subclasses.fake_tensor import FakeTensorMode, unset_fake_temporarily
        from torch.distributed.tensor._collective_utils import pad_tensor
        from torch.fx.experimental.proxy_tensor import make_fx
        from torch.fx.experimental.symbolic_shapes import (
            DimDynamic,
            ShapeEnv,
            StatelessSymbolicContext,
        )

        shape_env = ShapeEnv()
        fake_mode = FakeTensorMode(shape_env=shape_env, static_shapes=False)

        with unset_fake_temporarily():
            real = torch.empty(400, 15, device="meta")
        sym_ctx = StatelessSymbolicContext(
            dynamic_sizes=[DimDynamic.STATIC, DimDynamic.DYNAMIC]
        )
        x = fake_mode.from_tensor(real, symbolic_context=sym_ctx)
        with fake_mode:
            x = x.to("cpu")

        # Verify the symbol is alive before tracing
        self.assertTrue(isinstance(x.shape[1], torch.SymInt))
        self.assertFalse(x.shape[1].node.expr.is_number)

        def fn(t):
            pad_size = 15 - t.size(1)
            return pad_tensor(t, 1, pad_size)

        with fake_mode:
            gm = make_fx(fn, tracing_mode="symbolic")(x)

        # The symbol must survive — not be guarded to a concrete value
        self.assertFalse(
            x.shape[1].node.expr.is_number,
            lambda msg: f"{msg}\npad_tensor created a guard that concretized the symbolic dim: "
            f"expr={x.shape[1].node.expr}",
        )

        # The traced graph should have a symbolic pad size, not concrete 0
        placeholder = next(n for n in gm.graph.nodes if n.op == "placeholder")
        val = placeholder.meta["val"]
        self.assertTrue(
            isinstance(val.shape[1], torch.SymInt),
            "Placeholder dim should be symbolic",
        )

    def test_make_fx_tp_embedding_no_shadow_nodes(self):
        """make_fx through a TP-sharded embedding must not produce dead shadow nodes.

        DTensor's ShardingPropagator runs each op on fake global-shape tensors
        to derive output metadata. Without disable_proxy_modes_tracing, make_fx
        traces those internal metadata ops, leaving dead "shadow" nodes backed
        by empty_strided placeholders. For aten.embedding, the shadow node reads
        uninitialized indices and crashes with out-of-bounds access at runtime.
        """
        mesh = DeviceMesh(self.device_type, torch.arange(self.world_size))

        vocab_size, embed_dim = 32, 16
        weight = distribute_tensor(torch.randn(vocab_size, embed_dim), mesh, [Shard(0)])

        def fn(weight, indices):
            dt_indices = DTensor.from_local(
                indices, mesh, [Replicate()], run_check=False
            )
            return torch.nn.functional.embedding(dt_indices, weight).to_local()

        indices = torch.randint(0, vocab_size, (4,))

        traced = make_fx(fn, tracing_mode="fake")(weight, indices)

        empty_strided_nodes = [
            n
            for n in traced.graph.nodes
            if n.op == "call_function"
            and n.target == torch.ops.aten.empty_strided.default
        ]
        self.assertEqual(
            len(empty_strided_nodes),
            0,
            "Shadow empty_strided nodes from ShardingPropagator leaked into "
            "the make_fx graph; disable_proxy_modes_tracing is not active",
        )

    def test_stable_hash_for_caching_is_rank_specific(self):
        # Regression test for https://github.com/pytorch/pytorch/issues/188390.
        # _stable_hash_for_caching must include the local tensor's device so
        # that each rank produces a unique AOTAutograd cache key.  Before the
        # fix, the device was omitted and rank 1 incorrectly reused rank 0's
        # compiled kernel, causing CUDA errors at runtime.
        mesh = DeviceMesh("cpu", torch.arange(self.world_size))
        local = torch.empty(2, 4)
        dt = DTensor.from_local(local, mesh, [Shard(0)], run_check=False)
        h0 = dt._stable_hash_for_caching()
        # Swap to a different device type to verify the device string participates
        # in the hash.  This does not model two real CPU ranks (both would be plain
        # "cpu" with no index); see test_stable_hash_for_caching_cuda_ranks for the
        # actual multi-rank scenario.  _spec is intentionally left inconsistent with
        # _local_tensor; this is a focused unit test of the hash only.
        dt._local_tensor = dt._local_tensor.to("meta")
        h1 = dt._stable_hash_for_caching()
        self.assertNotEqual(h0, h1)

    @unittest.skipIf(
        torch.accelerator.device_count() < 2, "requires 2 accelerator devices"
    )
    def test_stable_hash_for_caching_cuda_ranks(self):
        # Exercise the exact scenario from #188390: two DTensors with identical
        # global specs but local tensors on device 0 vs device 1 must produce
        # different AOTAutograd cache keys.
        mesh = DeviceMesh(device_type, torch.arange(self.world_size))
        local0 = torch.empty(2, 4, device=f"{device_type}:0")
        local1 = torch.empty(2, 4, device=f"{device_type}:1")
        dt0 = DTensor.from_local(local0, mesh, [Shard(0)], run_check=False)
        dt1 = DTensor.from_local(local1, mesh, [Shard(0)], run_check=False)
        h0, h1 = dt0._stable_hash_for_caching(), dt1._stable_hash_for_caching()
        self.assertNotEqual(h0, h1)


@instantiate_parametrized_tests
class TestDTensorCompileE2E(DTensorTestBase):
    @property
    def world_size(self):
        return 4

    # multiprocess relies on pickling the source code
    # so compiled autograd tests can't dynamically wrap this class
    def _bwd_ctx(self, use_ca):
        if not use_ca:
            return contextlib.nullcontext()
        return torch._dynamo.compiled_autograd._enable(torch.compile)

    @with_comms
    @parametrize("is_seq_parallel", [True, False])
    @parametrize("use_ca", [True, False])
    def test_tp_compile_fullgraph(self, is_seq_parallel, use_ca):
        mesh = DeviceMesh(self.device_type, torch.arange(self.world_size))

        model = SimpleModel(self.device_type)

        colwise_style = (
            ColwiseParallel(input_layouts=Shard(0))
            if is_seq_parallel
            else ColwiseParallel()
        )
        rowwise_style = (
            RowwiseParallel(output_layouts=Shard(0))
            if is_seq_parallel
            else RowwiseParallel()
        )

        if is_seq_parallel:
            # use input preparation to test out the compile of it
            prepare_module_input = PrepareModuleInput(
                input_layouts=Shard(0),
                desired_input_layouts=Replicate(),
            )
            prepare_module_out = PrepareModuleOutput(
                output_layouts=Replicate(),
                desired_output_layouts=Shard(0),
            )
            plan = {
                "mlp_0": prepare_module_input,
                "mlp_0.net1": ColwiseParallel(),
                "mlp_0.net2": rowwise_style,
                "mlp_1.net1": colwise_style,
                "mlp_1.net2": RowwiseParallel(),
                "mlp_1": prepare_module_out,
            }
        else:
            plan = {
                "mlp_0.net1": colwise_style,
                "mlp_0.net2": rowwise_style,
                "mlp_1.net1": colwise_style,
                "mlp_1.net2": rowwise_style,
            }

        model = parallelize_module(
            model,
            mesh,
            parallelize_plan=plan,
        )
        rng_seed = self.rank if is_seq_parallel else 0
        torch.manual_seed(rng_seed)
        inp = torch.rand(20, 10, device=self.device_type)
        out = model(inp)
        cnt = torch._dynamo.testing.CompileCounterWithBackend("aot_eager")
        compiled_mod = torch.compile(model, backend=cnt, fullgraph=True)
        compiled_out = compiled_mod(inp)
        with self._bwd_ctx(use_ca):
            compiled_out.sum().backward()
        self.assertEqual(compiled_out, out)
        self.assertEqual(cnt.frame_count, 1)

    @with_comms
    @skip_if_lt_x_gpu(4)
    @parametrize("use_ca", [True, False])
    def test_2d_fsdp_tp_compile(self, use_ca):
        data_parallel_size = 2
        model = SimpleModel(self.device_type)
        model_copy = copy.deepcopy(model)

        # 2-D mesh is [dp, tp]
        twod_mesh = init_device_mesh(
            self.device_type,
            (data_parallel_size, self.world_size // data_parallel_size),
            mesh_dim_names=["dp", "tp"],
        )

        inp = torch.rand(20, 10, device=self.device_type)
        parallelize_plan = {
            "mlp_0.net1": ColwiseParallel(),
            "mlp_0.net2": RowwiseParallel(),
            "mlp_1.net1": ColwiseParallel(),
            "mlp_1.net2": RowwiseParallel(),
        }
        tp_model = parallelize_module(model, twod_mesh["tp"], parallelize_plan)
        eager_2d = FSDP(
            tp_model,
            device_id=dev_type.type,
            use_orig_params=True,
            device_mesh=twod_mesh["dp"],
        )
        out = eager_2d(inp)
        tp_model2 = parallelize_module(
            model_copy,
            twod_mesh["tp"],
            parallelize_plan,
        )
        fsdp_2d = FSDP(
            tp_model2,
            device_id=dev_type.type,
            use_orig_params=True,
            device_mesh=twod_mesh["dp"],
        )

        # TODO: once aot autograd support is ready we can just use default backend
        cnt = torch._dynamo.testing.CompileCounterWithBackend("aot_eager")
        compiled_2d = torch.compile(fsdp_2d, backend=cnt)
        compiled_output = compiled_2d(inp)
        with self._bwd_ctx(use_ca):
            compiled_output.sum().backward()

        self.assertEqual(out, compiled_output)
        self.assertEqual(cnt.frame_count, 1)

    @with_comms
    @skip_if_lt_x_gpu(4)
    @parametrize("use_ca", [True, False])
    def test_2d_fsdp_tp_ac_compile(self, use_ca):
        dp_degree = 2
        tp_degree = self.world_size // dp_degree
        model = SimpleModel(self.device_type)
        model_copy = copy.deepcopy(model)

        # 2-D mesh is [dp, tp]
        mesh_2d = init_device_mesh(
            self.device_type,
            mesh_shape=(dp_degree, tp_degree),
            mesh_dim_names=("dp", "tp"),
        )

        inp = torch.rand(20, 10, device=self.device_type)
        parallelize_plan = {
            "mlp_0.net1": ColwiseParallel(),
            "mlp_0.net2": RowwiseParallel(),
            "mlp_1.net1": ColwiseParallel(),
            "mlp_1.net2": RowwiseParallel(),
        }
        tp_model = parallelize_module(model, mesh_2d["tp"], parallelize_plan)
        tp_model = checkpoint_wrapper(
            tp_model,
            checkpoint_impl=CheckpointImpl.NO_REENTRANT,
            checkpoint_fn=checkpoint,
            use_reentrant=False,
        )
        eager_2d = FSDP(tp_model, device_mesh=mesh_2d["dp"], use_orig_params=True)

        tp_model2 = parallelize_module(model_copy, mesh_2d["tp"], parallelize_plan)
        fsdp_2d = FSDP(
            tp_model2,
            device_mesh=mesh_2d["dp"],
            use_orig_params=True,
        )
        # TODO: once aot autograd support is ready we can just use default backend
        compiled_2d = torch.compile(fsdp_2d, backend="aot_eager")

        # forward pass
        out = eager_2d(inp)
        compiled_output = compiled_2d(inp)
        self.assertEqual(out, compiled_output)

        # backward pass
        out.sum().backward()
        with self._bwd_ctx(use_ca):
            compiled_output.sum().backward()

        # compare the gradients:
        for n, p in zip(fsdp_2d.parameters(), compiled_2d.parameters()):
            self.assertEqual(n.grad, p.grad)

    @with_comms
    @skip_if_lt_x_gpu(4)
    @parametrize("use_ca", [True, False])
    def test_compile_dtensor_redistribute_backward(self, use_ca):
        mesh = DeviceMesh(
            device_type=self.device_type, mesh=torch.arange(self.world_size)
        )

        def fn(x, y):
            dt = DTensor.from_local(x.reshape(2, 4), mesh, [Shard(0)], run_check=False)
            dt2 = DTensor.from_local(y.reshape(4, 2), mesh, [Shard(1)], run_check=False)
            dt_out = torch.matmul(dt, dt2)
            dt_out_redistribute = dt_out.redistribute(mesh, [Replicate()])
            return dt_out_redistribute.to_local()

        opt_fn = torch.compile(fn, backend=aot_eager_graph, fullgraph=True)

        x_ref = torch.arange(8, requires_grad=True, dtype=torch.float32)
        y_ref = torch.arange(8, requires_grad=True, dtype=torch.float32)
        ref = fn(x_ref, y_ref)

        x = torch.arange(8, requires_grad=True, dtype=torch.float32)
        y = torch.arange(8, requires_grad=True, dtype=torch.float32)
        res = opt_fn(x, y)

        self.assertEqual(res, ref)

        # Now run and assert the backward + gradients
        ref.sum().backward()
        with self._bwd_ctx(use_ca):
            res.sum().backward()

        self.assertEqual(x_ref.grad, x.grad)
        self.assertEqual(y_ref.grad, y.grad)

    @with_comms
    def test_compile_embedding_redistribute(self):
        mesh = self.build_device_mesh()

        class Network(nn.Module):
            def __init__(self, embedding, mesh):
                super().__init__()
                self.mesh = mesh
                self.embedding = _apply_sharding(embedding, 0, self.mesh)

            def forward(self, x):
                x = self.embedding(x)
                x = x.redistribute(self.mesh, [Shard(1)])
                return x

        embedding = torch.nn.Embedding(10, 20, device=self.device_type)
        inp = torch.randint(0, 10, (8,), device=self.device_type)
        ref_out = embedding(inp)
        sharded_net = torch.compile(Network(embedding, mesh))
        replicated_inp = DTensor.from_local(inp, mesh, [Replicate()], run_check=False)
        output = sharded_net(replicated_inp)
        self.assertEqual(output.full_tensor(), ref_out)

    @with_comms
    def test_unbacked_illegal_views(self):
        """Test that views with unbacked shapes match eager behavior"""
        device_mesh = self.build_device_mesh()

        def create_dt(shard_dim):
            tensor = torch.randn(8, 8, 8)
            dt = distribute_tensor(tensor, device_mesh, [Shard(shard_dim)])
            for i in range(3):
                torch._dynamo.decorators.mark_unbacked(dt, i)
            return dt

        # aot_eager backend decomposes to as_strided, will fail as unsupported
        @torch.compile(backend="eager", fullgraph=True)
        def flatten_on_even_mesh(x):
            torch._check(x.size(0) % self.world_size == 0)
            return x.view(-1)

        # view should be legal, since sharding is even and flatten is on first dim
        dt = create_dt(0)
        flatten_on_even_mesh(dt)

        # flattening on non-first dimension should fail
        dt = create_dt(1)
        with self.assertRaisesRegex(
            RuntimeError, "is not evenly divisible by mesh dimension"
        ):
            flatten_on_even_mesh(dt)

        @torch.compile(backend="eager", fullgraph=True)
        def flatten(x):
            return x.view(-1)

        # uneven case: not informing compiler of divisibility will crash
        dt = create_dt(0)
        with self.assertRaisesRegex(
            RuntimeError, "is not evenly divisible by mesh dimension"
        ):
            flatten(dt)

    @with_comms
    def test_split_with_symint_split_size(self):
        """
        Test that split works with symbolic integer split_size when using
        torch.compile with dynamic=True.
        """
        mesh = self.build_device_mesh()
        placements = [Replicate()]

        global_tensor = torch.randn(8, 8, device=self.device_type)
        input_dt = distribute_tensor(global_tensor, mesh, placements)

        def split_fn(x, split_size):
            return torch.split(x, split_size, dim=0)

        compiled_split_fn = torch.compile(split_fn, dynamic=True)

        # Test with different split sizes: evenly divisible and not evenly divisible
        for split_size in [2, 3, 4]:
            expected = split_fn(global_tensor, split_size)
            result = compiled_split_fn(input_dt, split_size)

            self.assertEqual(len(result), len(expected))
            for dt_chunk, tensor_chunk in zip(result, expected):
                self.assertEqual(dt_chunk.full_tensor(), tensor_chunk)

    @with_comms
    @parametrize(
        "input_placement,expected_output_placement",
        [
            (Replicate(), Replicate()),
            (Shard(0), None),
            (Shard(1), Shard(0)),
        ],
    )
    def test_unbind_with_symint_size(self, input_placement, expected_output_placement):
        mesh = self.build_device_mesh()
        global_tensor = torch.randn(8, 8, device=self.device_type)
        input_dt = distribute_tensor(global_tensor, mesh, [input_placement])

        def unbind_fn(x):
            return torch.unbind(x, dim=0)

        compiled_unbind_fn = torch.compile(unbind_fn, dynamic=True)
        if expected_output_placement is None:
            with self.assertRaisesRegex(
                RuntimeError,
                "Attempted to unbind along the sharded dimension 0. "
                "Please redistribute the input explicitly before unbinding.",
            ):
                compiled_unbind_fn(input_dt)
            return

        expected = unbind_fn(global_tensor)
        result = compiled_unbind_fn(input_dt)

        self.assertEqual(len(result), len(expected))
        for dt_slice, tensor_slice in zip(result, expected):
            self.assertEqual(dt_slice.placements, (expected_output_placement,))
            self.assertEqual(dt_slice.full_tensor(), tensor_slice)

    @with_comms
    def test_unbind_with_unbacked_sharded_size(self):
        mesh = self.build_device_mesh()
        global_tensor = torch.randn(8, 8, device=self.device_type)
        input_dt = distribute_tensor(global_tensor, mesh, [Shard(1)])
        torch._dynamo.decorators.mark_unbacked(input_dt, 1)

        def unbind_fn(x):
            return torch.unbind(x, dim=0)

        expected = unbind_fn(global_tensor)
        result = torch.compile(unbind_fn, backend="eager", fullgraph=True)(input_dt)

        self.assertEqual(len(result), len(expected))
        for dt_slice, tensor_slice in zip(result, expected):
            self.assertEqual(dt_slice.placements, (Shard(0),))
            self.assertEqual(dt_slice.full_tensor(), tensor_slice)

    @with_comms
    def test_dtensor_processgroup_backward(self):
        """Test that ProcessGroups are correctly handled in backward graph."""
        from torch._functorch.aot_autograd import aot_function

        with patch("torch.compiler.config.compile_on_one_rank", True):
            mesh = self.build_device_mesh()

            def fn(dt):
                out = dt.redistribute(mesh, [Replicate()])
                return out.sum()

            local_tensor = torch.randn(
                4, 8, device=self.device_type, requires_grad=True
            )
            dt_input = DTensor.from_local(
                local_tensor, mesh, [Shard(0)], run_check=False
            )

            fw_graph_cell = [None]
            bw_graph_cell = [None]

            def extract_fw_graph(fx_g, _):
                fw_graph_cell[0] = fx_g
                return fx_g

            def extract_bw_graph(fx_g, _):
                bw_graph_cell[0] = fx_g
                return fx_g

            compiled_fn = aot_function(
                fn,
                fw_compiler=extract_fw_graph,
                bw_compiler=extract_bw_graph,
            )

            output = compiled_fn(dt_input)
            output.backward()

            fw_graph = fw_graph_cell[0]
            if fw_graph is not None:
                fw_code = fw_graph.code
                self.assertNotIn(
                    "_opaque_obj",
                    fw_code,
                    lambda msg: f"{msg}\nForward graph should not contain opaque objects. Graph:\n{fw_code}",
                )

            bw_graph = bw_graph_cell[0]
            if bw_graph is not None:
                bw_code = bw_graph.code
                self.assertNotIn(
                    "_opaque_obj",
                    bw_code,
                    lambda msg: f"{msg}\nBackward graph should not contain opaque objects. Graph:\n{bw_code}",
                )

    @with_comms
    def test_dtensor_processgroup_extraction(self):
        """Test that with compile_on_one_rank, DeviceMesh becomes a graph input
        and ProcessGroups are extracted in-graph as placeholders."""
        from torch._functorch.aot_autograd import aot_function

        with patch("torch.compiler.config.compile_on_one_rank", True):
            mesh = self.build_device_mesh()

            def fn(dt):
                return dt.redistribute(mesh, [Replicate()])

            local_tensor = torch.randn(4, 8, device=self.device_type)
            dt_input = DTensor.from_local(
                local_tensor, mesh, [Shard(0)], run_check=False
            )

            fw_graph_cell = [None]

            def extract_graph(fx_g, _):
                fw_graph_cell[0] = fx_g
                return fx_g

            compiled_fn = aot_function(
                fn,
                fw_compiler=extract_graph,
                bw_compiler=lambda fx_g, _: fx_g,
            )

            compiled_fn(dt_input)

            fw_graph = fw_graph_cell[0]
            self.assertIsNotNone(fw_graph)

            graph_code = fw_graph.code

            self.assertNotIn(
                "_opaque_obj",
                graph_code,
                lambda msg: f"{msg}\nGraph should not contain opaque objects. Graph:\n{graph_code}",
            )

            placeholders = [n for n in fw_graph.graph.nodes if n.op == "placeholder"]
            self.assertGreater(
                len(placeholders),
                1,
                lambda msg: f"{msg}\nExpected ProcessGroup placeholders but only got {len(placeholders)} placeholder(s)",
            )

    @with_comms
    def test_dtensor_processgroup_deduplication(self):
        """Test that multiple DTensors sharing the same ProcessGroup only pass
        it once as a graph placeholder."""
        from torch._functorch.aot_autograd import aot_function

        with patch("torch.compiler.config.compile_on_one_rank", True):
            mesh = self.build_device_mesh()

            def fn(dt1, dt2):
                out1 = dt1.redistribute(mesh, [Replicate()])
                out2 = dt2.redistribute(mesh, [Replicate()])
                return out1 + out2

            local1 = torch.randn(4, 8, device=self.device_type)
            local2 = torch.randn(4, 8, device=self.device_type)
            dt1 = DTensor.from_local(local1, mesh, [Shard(0)], run_check=False)
            dt2 = DTensor.from_local(local2, mesh, [Shard(0)], run_check=False)

            fw_graph_cell = [None]

            def extract_graph(fx_g, _):
                fw_graph_cell[0] = fx_g
                return fx_g

            compiled_fn = aot_function(
                fn,
                fw_compiler=extract_graph,
                bw_compiler=lambda fx_g, _: fx_g,
            )

            compiled_fn(dt1, dt2)

            fw_graph = fw_graph_cell[0]
            self.assertIsNotNone(fw_graph)

            graph_code = fw_graph.code

            self.assertNotIn(
                "_opaque_obj",
                graph_code,
                lambda msg: f"{msg}\nGraph should not contain opaque objects. Graph:\n{graph_code}",
            )

            placeholders = [n for n in fw_graph.graph.nodes if n.op == "placeholder"]
            self.assertGreater(
                len(placeholders),
                2,
                lambda msg: f"{msg}\nExpected ProcessGroup placeholders but only got {len(placeholders)} placeholder(s)",
            )


class TestDTensorACCompile(DTensorTestBase):
    """Regression test for DTensor + AC + compile interaction.

    When a DTensor with independent inner/outer symbolic shapes is lifted
    as a freevar into a checkpoint HOP subgraph, ``_lift_basic_symbols``
    recurses into the inner tensor with ``source=None`` and tries to lift
    an unbound inner symbol to the root tracer, crashing with::

        AssertionError: Source of '<sym>' is None when lifting it
        to input of top-level.
    """

    @property
    def world_size(self):
        return 2

    @with_comms
    @skip_if_lt_x_gpu(2)
    def test_tp_ac_compile_dtensor_inner_symbol(self):
        mesh = DeviceMesh(self.device_type, torch.arange(self.world_size))

        # Embedding produces a DTensor whose inner/outer sizes get
        # independent symbols (outer = global seq_len, inner = local
        # seq_len). This is the pattern from TP with variable-length seqs.
        class EmbedBlock(nn.Module):
            def __init__(self, vocab, dim, device):
                super().__init__()
                self.embed = nn.Embedding(vocab, dim, device=device)
                self.block = MLPModule(device)

            def forward(self, ids):
                return self.block(self.embed(ids))

        model = EmbedBlock(32, 10, self.device_type)

        parallelize_module(
            model,
            mesh,
            {
                "embed": RowwiseParallel(
                    output_layouts=Shard(1), use_local_output=False
                ),
                "block.net1": ColwiseParallel(
                    input_layouts=Shard(1), use_local_output=False
                ),
                "block.net2": RowwiseParallel(use_local_output=False),
            },
        )
        model.block = checkpoint_wrapper(
            model.block,
            checkpoint_impl=CheckpointImpl.NO_REENTRANT,
            checkpoint_fn=checkpoint,
            use_reentrant=False,
        )
        torch._dynamo.config.skip_fwd_side_effects_in_bwd_under_checkpoint = True

        model.block.compile(backend="aot_eager", fullgraph=True)

        ids1 = torch.randint(0, 32, (4, 20), device=self.device_type)
        out1 = model(ids1)
        out1.sum().backward()
        model.zero_grad()

        # Different seq_len triggers dynamic-shape recompilation where
        # the DTensor inner symbol gets lifted through the AC HOP.
        ids2 = torch.randint(0, 32, (4, 25), device=self.device_type)
        out2 = model(ids2)
        out2.sum().backward()


if __name__ == "__main__":
    run_tests()
