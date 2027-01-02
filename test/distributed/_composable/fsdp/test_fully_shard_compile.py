# Owner(s): ["oncall: distributed"]


import copy
import unittest

import torch
import torch._dynamo.compiled_autograd as compiled_autograd
import torch._dynamo.testing
import torch.distributed as dist
import torch.nn as nn
from torch._dynamo.utils import counters
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import (
    fully_shard,
    FullyShardedDataParallel as FSDP,
    MixedPrecisionPolicy,
    ShardingStrategy,
)
from torch.distributed.fsdp._fully_shard._fsdp_common import TrainingState
from torch.distributed.fsdp._fully_shard._fsdp_param_group import FSDPParamGroup
from torch.distributed.tensor import DTensor, Shard
from torch.distributed.tensor.parallel import parallelize_module, RowwiseParallel
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_distributed import skip_if_lt_x_gpu
from torch.testing._internal.common_fsdp import FSDPTestContinuous, MLP
from torch.testing._internal.common_utils import (
    HardwareClassification,
    run_tests,
    TestCase,
)
from torch.testing._internal.inductor_utils import HAS_GPU


class Mod(torch.nn.Module):
    def __init__(self, device):
        super().__init__()

        self.encoder = torch.nn.Sequential(
            torch.nn.Linear(28 * 28, 1024, device=device),
            torch.nn.Linear(1024, 1024, device=device),
            torch.nn.Linear(1024, 4096, device=device),
        )

    def forward(self, x):
        return self.encoder(x)


class TestFullyShardCompileCompute(FSDPTestContinuous):
    hw_classification = HardwareClassification.ACCELERATOR

    @property
    def world_size(self) -> int:
        return min(4, torch.accelerator.device_count())

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @skip_if_lt_x_gpu(2)
    def test_disable_compiling_hooks(self, device):
        """Verify that dynamo never traces into FSDP hooks in forward or backward."""
        device_type = torch.device(device).type
        torch._dynamo.reset()
        trace_rules_check_count = 0
        HOOKS_FILE_NAME = "torch/distributed/fsdp/_fully_shard/_fsdp_state.py"

        def patched_trace_rules_check(*args, **kwargs):
            nonlocal trace_rules_check_count
            f_code = args[0]
            if hasattr(f_code, "co_filename") and f_code.co_filename.endswith(
                HOOKS_FILE_NAME
            ):
                trace_rules_check_count += 1
            return orig_trace_rules_check(*args, **kwargs)

        orig_trace_rules_check = torch._dynamo.trace_rules.check
        torch.distributed.barrier()
        torch._dynamo.trace_rules.check = patched_trace_rules_check
        try:
            model = MLP(4).to(device_type)
            fully_shard(model)
            # aot_eager exercises Dynamo + AOTAutograd tracing without Triton codegen
            model.compile(backend="aot_eager")
            out = model(torch.randn((4, 4), device=device_type))
            out.sum().backward()
            torch.distributed.barrier()
        finally:
            torch._dynamo.trace_rules.check = orig_trace_rules_check
        self.assertEqual(trace_rules_check_count, 0)

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @skip_if_lt_x_gpu(2)
    def test_compiled_autograd_fsdp2_backward(self, device):
        """
        Verify that compiled autograd with FSDP2 backward does not crash and
        that FSDP hooks cause graph breaks (due to _dynamo_disable).

        For MLP(4) with a single fully_shard, the compiled autograd backward
        graph has 2 graph breaks from _dynamo_disable on FSDP hooks:
          1. _pre_backward tensor hook (registered on FSDP module output)
          2. post_backward (called from RegisterPostBackwardFunction.backward)
        _root_post_backward_final_callback runs outside the compiled autograd
        scope as a queued engine callback.
        """
        device_type = torch.device(device).type
        torch._dynamo.reset()
        counters.clear()
        model = MLP(4).to(device_type)
        ref_model = copy.deepcopy(model)
        fully_shard(model)
        fully_shard(ref_model)
        inp = torch.randn((4, 4), device=device_type)

        # Eager reference
        ref_out = ref_model(inp)
        ref_out.sum().backward()

        backend_count = 0
        orig_aot_eager = torch._dynamo.lookup_backend("aot_eager")

        def counting_backend(gm, example_inputs):
            nonlocal backend_count
            backend_count += 1
            return orig_aot_eager(gm, example_inputs)

        def compiler_fn(gm):
            return torch.compile(gm, backend=counting_backend)

        with compiled_autograd._enable(compiler_fn):
            out = model(inp)
            out.sum().backward()

        self.assertEqual(out, ref_out)
        self.assertEqual(counters["compiled_autograd"]["captures"], 1)
        # 2 graph breaks from _dynamo_disable on FSDP hooks split the
        # compiled autograd graph into 2 sub-graphs compiled by the backend:
        #   graph break 1: _pre_backward tensor hook
        #   graph break 2: post_backward (from RegisterPostBackwardFunction)
        self.assertEqual(backend_count, 2)

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @skip_if_lt_x_gpu(2)
    def test_compile_optimizer_uneven_shard(self, device):
        # Regression test for https://github.com/pytorch/pytorch/issues/176667
        # When a param dim is not divisible by world_size, FSDP2 creates
        # param._local_tensor as a narrow view of an N-D padded tensor, while
        # grad._local_tensor is a view of a 1-D flat gradient buffer. Dynamo
        # must not reuse param's symbolic context for the grad.
        device_type = torch.device(device).type
        torch._dynamo.reset()
        mesh = init_device_mesh(device_type, (self.world_size,))
        mp_policy = MixedPrecisionPolicy(
            param_dtype=torch.bfloat16, reduce_dtype=torch.float32
        )
        # 47 out_channels not divisible by world_size=2, forcing uneven sharding
        with torch.device("meta"):
            model = nn.Conv2d(3, 47, 3, padding=1)
        fully_shard(model, mesh=mesh, mp_policy=mp_policy, reshard_after_forward=False)
        model.to_empty(device=device_type)
        with torch.no_grad():
            for p in model.parameters():
                p.uniform_(-0.01, 0.01)

        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        x = torch.randn(4, 3, 8, 8, device=device_type, dtype=torch.bfloat16)

        # Eager warmup
        model(x).sum().backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

        # Compiled optimizer step
        model(x).sum().backward()
        torch.compile(opt.step)()

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @skip_if_lt_x_gpu(4)
    def test_tp_mixed_precision_dtensor_spec_dtype(self, device):
        device_type = torch.device(device).type
        torch._dynamo.reset()
        if self.world_size % 2 != 0:
            self.skipTest(f"Expects even world size but got {self.world_size}")

        dim, tp_size = 16, 2
        mesh = init_device_mesh(
            device_type,
            (self.world_size // tp_size, tp_size),
            mesh_dim_names=("dp", "tp"),
        )
        dp_mesh, tp_mesh = mesh["dp"], mesh["tp"]
        mp_policy = MixedPrecisionPolicy(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            cast_forward_inputs=False,
        )

        class RowwiseLinear(torch.nn.Module):
            def __init__(self, dim: int):
                super().__init__()
                self.proj = nn.Linear(dim, dim, bias=False, device=device_type)

            def forward(self, x):
                return self.proj(x).clone()

        def shard_placement_fn(param: nn.Parameter) -> Shard:
            if isinstance(param, DTensor):
                for placement in param.placements:
                    if isinstance(placement, Shard):
                        return Shard(param.ndim - 1 - placement.dim)
            return Shard(0)

        for compile_model in (False, True):
            model = RowwiseLinear(dim)
            parallelize_module(model, tp_mesh, {"proj": RowwiseParallel()})
            if compile_model:
                model.compile(backend="eager")
            fully_shard(
                model,
                mesh=dp_mesh,
                mp_policy=mp_policy,
                shard_placement_fn=shard_placement_fn,
                reshard_after_forward=False,
            )

            x = torch.randn(
                2,
                dim // tp_size,
                device=device_type,
                dtype=torch.bfloat16,
            )
            y = model(x)
            weight = model.proj.weight
            self.assertIsInstance(weight, DTensor)
            self.assertEqual(weight._local_tensor.dtype, torch.bfloat16)
            self.assertIsNotNone(weight._spec.tensor_meta)
            self.assertEqual(weight._spec.tensor_meta.dtype, torch.bfloat16)
            y.sum().backward()
            dist.barrier()

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @skip_if_lt_x_gpu(2)
    def test_dynamo_recompiles_on_fsdp_layers(self, device):
        device_type = torch.device(device).type
        m = Mod(device_type)
        for name, child in m.encoder.named_children():
            if isinstance(child, torch.nn.Linear):
                new_child = torch.compile(child)
                setattr(m.encoder, name, new_child)
        m = FSDP(m, sharding_strategy=ShardingStrategy.FULL_SHARD, use_orig_params=True)
        inp = torch.randn(32, 784, device=device_type)
        m(inp)


class TestFullyShardCompileSingleProcess(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    def test_dynamo_trace_use_training_state(self, device):
        torch._dynamo.reset()
        # Construct a dummy FSDPParamGroup, since we just want to test the `use_training_state` ctx manager.
        param_group = FSDPParamGroup(
            [],  # params: List[nn.Parameter],
            (torch.nn.Linear(1, 1),),  # module: Tuple[nn.Module, ...],
            None,  # mesh_info: FSDPMeshInfo,
            None,  # post_forward_mesh_info: Optional[FSDPMeshInfo],
            torch.device(device),  # device: torch.device,
            None,  # shard_placement_fn: Optional[Callable],
            None,  # mp_policy: MixedPrecisionPolicy,
            None,  # offload_policy: OffloadPolicy,
        )

        def f(x):
            param_group._training_state = TrainingState.IDLE
            with param_group.use_training_state(TrainingState.FORWARD):
                if param_group._training_state == TrainingState.FORWARD:
                    return x + 1
                else:
                    return x

        inp = torch.zeros(1, device=device)
        self.assertEqual(param_group._training_state, TrainingState.IDLE)

        eager_out = f(inp)
        self.assertEqual(param_group._training_state, TrainingState.IDLE)
        self.assertEqual(eager_out, inp + 1)

        cnt = torch._dynamo.testing.CompileCounterWithBackend("aot_eager")
        compiled_out = torch.compile(f, backend=cnt, fullgraph=True)(inp)
        self.assertEqual(param_group._training_state, TrainingState.IDLE)
        self.assertEqual(eager_out, compiled_out)
        self.assertEqual(cnt.frame_count, 1)
        self.assertEqual(cnt.op_count, 1)
        self.assertEqual(len(cnt.graphs), 1)

    def test_trace_fsdp_copy_(self, device):
        @torch.library.custom_op("mylib::add_one_out", mutates_args={"out"})
        def add_one_out(x: torch.Tensor, out: torch.Tensor) -> None:
            torch.add(x, 1, out=out)

        def f(x):
            buf = torch.zeros(2, device=x.device)
            buf_view = buf.view(-1)
            torch.ops.mylib.add_one_out(x, out=buf_view)
            buf_view2 = buf.view(-1)
            torch.ops.fsdp.copy_(x, buf_view2)

        ref_x = torch.zeros(2, device=device)
        x = copy.deepcopy(ref_x)
        f(ref_x)
        torch.compile(f, backend="aot_eager")(x)
        self.assertEqual(x, ref_x)


instantiate_device_type_tests(
    TestFullyShardCompileCompute,
    globals(),
    except_for=["cpu"],
    allow_xpu=True,
)
instantiate_device_type_tests(
    TestFullyShardCompileSingleProcess,
    globals(),
    allow_xpu=True,
)


if __name__ == "__main__":
    run_tests()
