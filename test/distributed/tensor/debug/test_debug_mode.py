# Owner(s): ["oncall: distributed"]

import contextlib
import json
import math
import os
import tempfile

import torch
import torch._dynamo.config
import torch.distributed as dist
import torch.distributed._functional_collectives as _functional_collectives
from torch._dynamo.testing import CompileCounterWithBackend
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.distributed._backends.fake import FakeProcessGroup
from torch.distributed.tensor import (
    DeviceMesh,
    distribute_tensor,
    DTensor,
    Partial,
    Replicate,
    Shard,
)
from torch.distributed.tensor._dtensor_spec import ShardOrderEntry
from torch.fx.experimental.proxy_tensor import make_fx
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_distributed import (
    MultiProcessTestCase,
    skip_if_lt_x_gpu,
)
from torch.testing._internal.common_utils import (
    expectedIfCppFakeTensor,
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    TestCase,
)
from torch.testing._internal.distributed.fake_pg import FakeStore
from torch.utils._debug_mode import (
    _OpCall,
    _RedistributeCall,
    _TritonKernelCall,
    DebugMode,
    hash_tensor_fn,
    norm_hash_fn,
)
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._triton import has_triton_for_device


class TestDebugModeLogSerialization(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def _run_hashed_debug_mode(self, x):
        with DebugMode() as debug_mode, DebugMode.log_tensor_hashes(hash_inputs=True):
            x.sin().sum()
        return debug_mode.logs

    def test_save_load_empty_logs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "empty.json")
            DebugMode.save_logs([], path)
            self.assertEqual(DebugMode.load_logs(path), [])

    def test_save_load_redistribute_outer_call(self):
        call = _RedistributeCall(1, "S(0)", "R", None, 0)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "redistribute.json")
            DebugMode.save_logs([call], path)
            loaded_call = DebugMode.load_logs(path)[0]

        self.assertIsInstance(loaded_call, _RedistributeCall)
        self.assertTrue(loaded_call.is_outer_call)
        self.assertEqual(loaded_call.render([]), call.render([]))

    def test_save_load_logs_for_hash_mismatch(self):
        x = torch.arange(16, dtype=torch.float32).reshape(4, 4)
        x_different = x + 1

        logs1 = self._run_hashed_debug_mode(x)
        logs2 = self._run_hashed_debug_mode(x_different)

        with tempfile.TemporaryDirectory() as tmpdir:
            path1 = os.path.join(tmpdir, "run1.json")
            path2 = os.path.join(tmpdir, "run2.json")
            DebugMode.save_logs(logs1, path1)
            DebugMode.save_logs(logs2, path2)

            loaded1 = DebugMode.load_logs(path1)
            loaded2 = DebugMode.load_logs(path2)

        self.assertEqual(
            [log.render([]) for log in loaded1],
            [log.render([]) for log in logs1],
        )
        self.assertEqual(
            DebugMode.check_hash_mismatches(logs1, loaded1, compare_inputs=True),
            [],
        )
        self.assertTrue(
            any(
                isinstance(log, _OpCall)
                and log.log is not None
                and isinstance(log.log.get("input_hash"), tuple)
                for log in loaded1
            )
        )

        mismatches = DebugMode.check_hash_mismatches(
            loaded1, loaded2, compare_inputs=True
        )
        self.assertGreater(len(mismatches), 0)
        self.assertIn("aten::sin", {mismatch["call"] for mismatch in mismatches})

    def test_save_load_logs_with_record_outputs(self):
        x = torch.arange(16, dtype=torch.float32).reshape(4, 4)

        with (
            DebugMode() as debug_mode,
            DebugMode.record_outputs(),
            DebugMode.log_tensor_hashes(),
        ):
            x.sin().sum()
        logs = debug_mode.logs

        self.assertTrue(
            any(
                isinstance(log, _OpCall)
                and log.record is not None
                and "output" in log.record
                for log in logs
            )
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "logs.json")
            DebugMode.save_logs(logs, path)
            loaded_logs = DebugMode.load_logs(path)

        self.assertTrue(all(log.record is None for log in loaded_logs))
        self.assertEqual(DebugMode.check_hash_mismatches(logs, loaded_logs), [])

    def test_save_load_logs_with_nonfinite_hashes(self):
        def reject_nonstandard_json_constant(value):
            raise AssertionError(f"nonstandard JSON constant: {value}")

        def run_with_hash(hash_value):
            x = torch.arange(16, dtype=torch.float32).reshape(4, 4)
            with (
                DebugMode() as debug_mode,
                DebugMode.log_tensor_hashes(
                    hash_fn=lambda t: hash_value, hash_inputs=True
                ),
            ):
                x.sin().sum()
            return debug_mode.logs

        logs_nan = run_with_hash(float("nan"))
        logs_inf = run_with_hash(float("inf"))

        with tempfile.TemporaryDirectory() as tmpdir:
            path_nan = os.path.join(tmpdir, "nan.json")
            path_inf = os.path.join(tmpdir, "inf.json")
            DebugMode.save_logs(logs_nan, path_nan)
            DebugMode.save_logs(logs_inf, path_inf)

            with open(path_nan, encoding="utf-8") as f:
                nan_json = f.read()
            with open(path_inf, encoding="utf-8") as f:
                inf_json = f.read()

            json.loads(nan_json, parse_constant=reject_nonstandard_json_constant)
            json.loads(inf_json, parse_constant=reject_nonstandard_json_constant)
            self.assertNotIn("NaN", nan_json)
            self.assertNotIn("Infinity", inf_json)

            loaded_nan = DebugMode.load_logs(path_nan)
            loaded_inf = DebugMode.load_logs(path_inf)

        self.assertTrue(
            any(
                isinstance(log, _OpCall)
                and log.log is not None
                and math.isnan(log.log["hash"])
                for log in loaded_nan
            )
        )
        self.assertTrue(
            any(
                isinstance(log, _OpCall)
                and log.log is not None
                and math.isinf(log.log["hash"])
                for log in loaded_inf
            )
        )

        mismatches = DebugMode.check_hash_mismatches(
            loaded_nan, loaded_inf, compare_inputs=True
        )
        self.assertGreater(len(mismatches), 0)
        self.assertTrue(any(math.isnan(mismatch["hash1"]) for mismatch in mismatches))
        self.assertTrue(any(math.isinf(mismatch["hash2"]) for mismatch in mismatches))


@torch._dynamo.config.patch(canonicalize_output_graph_node_order=True)
class _DebugModeTestCase(TestCase):
    pass


class TestDTensorDebugMode(_DebugModeTestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    def tearDown(self):
        super().tearDown()
        dist.destroy_process_group()

    def setUp(self):
        super().setUp()
        self.world_size = 8
        store = FakeStore()
        dist.init_process_group(
            backend="fake", rank=0, world_size=self.world_size, store=store
        )

    def test_debug_mode_mm(self, device):
        device_type = torch.device(device).type
        mesh = DeviceMesh(device_type, list(range(self.world_size)))

        x = torch.randn(1, 8, requires_grad=False)
        y = torch.randn(1, 32, requires_grad=True)
        x_dtensor = DTensor.from_local(x, mesh, [Shard(0)], run_check=False)
        y_dtensor = DTensor.from_local(y, mesh, [Shard(0)], run_check=False)

        with DebugMode(record_torchfunction=True, record_ids=True) as debug_mode:
            torch.mm(x_dtensor, y_dtensor).sum()

        self.assertExpectedInline(
            debug_mode.debug_string(),
            expectedIfCppFakeTensor(
                f"""\
  torch.mm(dt$0: f32[8, 8]| S(0), dt$1: f32[8, 32]| S(0))  ->  dt$10: f32[8, 32]| S(0)
    aten::mm(dt$0: f32[8, 8]| S(0), dt$1: f32[8, 32]| S(0))
      aten::empty_strided([8, 8], [8, 1], dtype=torch.float32, device={device_type}, pin_memory=False)  ->  ft$2: f32[8, 8]
      aten::empty_strided([8, 32], [32, 1], dtype=torch.float32, device={device_type}, pin_memory=False)  ->  ft$3: f32[8, 32]
      aten::mm(ft$2: f32[8, 8], ft$3: f32[8, 32])  ->  ft$4: f32[8, 32]
      -> output: S(0)
      redistribute_input [implicit] (1, S(0) -> R)
        redistribute_input(t$5: f32[1, 32], trace: S(0)->R)
          _c10d_functional::all_gather_into_tensor(t$5: f32[1, 32], 8, 0)  ->  t$6: f32[8, 32]
          _c10d_functional::_wrap_tensor_autograd(t$6: f32[8, 32])  ->  t$7: f32[8, 32]
          _c10d_functional::wait_tensor(t$6: f32[8, 32])  ->  t$6: f32[8, 32]
      aten::mm(t$8: f32[1, 8], t$6: f32[8, 32])  ->  t$9: f32[1, 32]
  <method 'sum' of 'torch._C.TensorBase' objects>(dt$10: f32[8, 32]| S(0))  ->  dt$14: f32[]| P(sum)
    aten::sum(dt$10: f32[8, 32]| S(0))
      aten::empty_strided([8, 32], [32, 1], dtype=torch.float32, device={device_type}, pin_memory=False)  ->  ft$11: f32[8, 32]
      aten::sum(ft$11: f32[8, 32])  ->  ft$12: f32[]
      aten::sum(t$9: f32[1, 32])  ->  t$13: f32[]""",
                """\
  torch.mm(dt$0: f32[8, 8]| S(0), dt$1: f32[8, 32]| S(0))  ->  dt$7: f32[8, 32]| S(0)
    aten::mm(dt$0: f32[8, 8]| S(0), dt$1: f32[8, 32]| S(0))
      -> output: S(0)
      redistribute_input [implicit] (1, S(0) -> R)
        redistribute_input(t$2: f32[1, 32], trace: S(0)->R)
          _c10d_functional::all_gather_into_tensor(t$2: f32[1, 32], 8, 0)  ->  t$3: f32[8, 32]
          _c10d_functional::_wrap_tensor_autograd(t$3: f32[8, 32])  ->  t$4: f32[8, 32]
          _c10d_functional::wait_tensor(t$3: f32[8, 32])  ->  t$3: f32[8, 32]
      aten::mm(t$5: f32[1, 8], t$3: f32[8, 32])  ->  t$6: f32[1, 32]
  <method 'sum' of 'torch._C.TensorBase' objects>(dt$7: f32[8, 32]| S(0))  ->  dt$9: f32[]| P(sum)
    aten::sum(dt$7: f32[8, 32]| S(0))
      aten::sum(t$6: f32[1, 32])  ->  t$8: f32[]""",
            ),
        )

        self.assertTrue(isinstance(debug_mode.operators[0], _OpCall))
        redistribute_idx = expectedIfCppFakeTensor(6, 3)
        self.assertTrue(
            isinstance(debug_mode.operators[redistribute_idx], _RedistributeCall)
        )
        self.assertEqual(next(iter(debug_mode.operators[1])), torch.ops.aten.mm.default)

        # check stringification
        self.assertTrue(hasattr(debug_mode.operators[0], "args_str"))
        self.assertFalse(hasattr(debug_mode.operators[0], "args"))

        # check recording hook
        def mm(x, y):
            return (x @ y).sum()

        eager_out = mm(x_dtensor, y_dtensor)

        # check recording hook for compiled variant
        with (
            DebugMode() as debug_mode,
            DebugMode.record_outputs(),
            DebugMode.log_tensor_hashes(),
        ):
            compiled_out = torch.compile(mm, backend="aot_eager")(x_dtensor, y_dtensor)

        # check numerical equivalence
        self.assertTrue(torch.equal(eager_out, compiled_out))
        sum_op = next(
            iter(
                op
                for op in debug_mode.operators
                if isinstance(op, _OpCall) and str(op.op) == "aten.sum.default"
            )
        )
        self.assertTrue(torch.equal(sum_op.record["output"], eager_out.to_local()))
        self.assertTrue(
            "aten::sum(t: f32[1, 32])  ->  t: f32[]  # {'hash': "
            in debug_mode.debug_string()
        )

        # check tuple hash functions
        with (
            DebugMode() as debug_mode,
            DebugMode.log_tensor_hashes(hash_fn=["norm", "hash_tensor"]),
        ):
            mm(x_dtensor, y_dtensor)

        output_hash = debug_mode.operators[-1].log["hash"]
        norm_ = lambda x: norm_hash_fn(x, use_scalar=True)  # noqa: E731
        hash_ = lambda x: hash_tensor_fn(x, use_scalar=True)  # noqa: E731

        self.assertEqual(output_hash[0], norm_(eager_out))
        self.assertEqual(output_hash[1], hash_(eager_out))

        # some edge cases
        self.assertEqual(norm_(torch.tensor(torch.nan)), torch.nan)
        self.assertEqual(norm_(torch.tensor(torch.inf)), torch.inf)
        self.assertEqual(norm_(torch.complex(torch.ones(4), torch.zeros(4))), 4)
        self.assertEqual(hash_(torch.ones(4, dtype=torch.float8_e5m2)), 0)
        self.assertEqual(hash_(torch.ones(4, dtype=torch.int8)), 0)
        self.assertEqual(hash_(torch.ones(5, dtype=torch.int8)), 1)

    def test_debug_string_inside_context(self, device):
        mesh = DeviceMesh(torch.device(device).type, list(range(self.world_size)))

        x = torch.randn(1, 8, requires_grad=False)
        y = torch.randn(1, 32, requires_grad=True)
        x_dtensor = DTensor.from_local(x, mesh, [Shard(0)], run_check=False)
        y_dtensor = DTensor.from_local(y, mesh, [Shard(0)], run_check=False)

        with DebugMode() as debug_mode:
            torch.mm(x_dtensor, y_dtensor).sum()
            s0 = debug_mode.debug_string()
        s1 = debug_mode.debug_string()
        self.assertEqual(s0, s1)

    def test_debug_mode_backward(self, device):
        mesh = DeviceMesh(torch.device(device).type, list(range(self.world_size)))

        x = torch.randn(1, 8, requires_grad=True)
        y = torch.randn(8, 1, requires_grad=True)
        x_dtensor = DTensor.from_local(x, mesh, [Shard(0)], run_check=False)
        y_dtensor = DTensor.from_local(y, mesh, [Shard(1)], run_check=False)

        with DebugMode(
            record_torchfunction=True, record_stack_trace=True, record_output=False
        ) as debug_mode:
            z = x_dtensor + y_dtensor
            z.sum().backward()

        debug_string = debug_mode.debug_string(show_stack_trace=False)

        # Certain operations (clone, detach) appear in non-deterministic order during
        # backward pass redistribution.
        # For operations that appear multiple times, we include full parameters to
        # disambiguate (e.g., two different aten::add operations). For unique operations,
        # we use partial matching to avoid brittleness if the exact signature format changes.

        # Check for key forward operations
        self.assertIn(
            "<method 'add' of 'torch._C.TensorBase' objects>", debug_string
        )  # Unique - no params needed
        self.assertIn(
            "aten::add.Tensor(dt: f32[8, 8]| S(0), dt: f32[8, 8]| S(1))", debug_string
        )
        self.assertIn("redistribute_input [implicit] (1, S(1) -> S(0))", debug_string)
        self.assertIn(
            "redistribute_input(t: f32[8, 1], trace: S(1)->S(0))", debug_string
        )
        self.assertIn(
            "_dtensor::shard_dim_alltoall", debug_string
        )  # Unique - no params needed
        self.assertIn("aten::add.Tensor(t: f32[1, 8], t: f32[1, 8])", debug_string)

        # Check for sum operations
        self.assertIn(
            "<method 'sum' of 'torch._C.TensorBase' objects>", debug_string
        )  # Unique - no params needed
        self.assertIn("aten::sum(dt: f32[8, 8]| S(0))", debug_string)
        self.assertIn("aten::sum(t: f32[1, 8])", debug_string)

        # Check for backward operations
        self.assertIn(
            "torch._tensor.backward", debug_string
        )  # Unique - no params needed
        self.assertIn("aten::ones_like(dt: f32[]| P(sum)", debug_string)
        self.assertIn("aten::ones_like(t: f32[]", debug_string)
        self.assertIn("aten::expand(dt: f32[]| R, [8, 8])", debug_string)
        self.assertIn("aten::expand(t: f32[], [8, 8])", debug_string)

        # Check for redistribute operations in backward pass
        self.assertIn("redistribute_input(t: f32[8, 8], trace: R->S(1))", debug_string)
        self.assertIn("redistribute_input(t: f32[8, 8], trace: R->S(0))", debug_string)

        # Check for split operations in backward pass
        self.assertIn("aten::split.Tensor(t: f32[8, 8], 1, 1)", debug_string)
        self.assertIn("aten::split.Tensor(t: f32[8, 8], 1)", debug_string)

        # Check for _to_copy operations
        self.assertIn(
            "aten::_to_copy(t: f32[8, 1], dtype=torch.float32, layout=torch.strided, device=cpu)",
            debug_string,
        )
        self.assertIn(
            "aten::_to_copy(t: f32[1, 8], dtype=torch.float32, layout=torch.strided, device=cpu)",
            debug_string,
        )

        # Check that both clone and detach operations appear (order-independent)
        self.assertIn("aten::clone(t: f32[8, 1])", debug_string)
        self.assertIn("aten::clone(t: f32[1, 8])", debug_string)
        self.assertIn("aten::detach(t: f32[8, 1])", debug_string)
        self.assertIn("aten::detach(t: f32[1, 8])", debug_string)

        # check stack trace
        self.assertTrue("z.sum().backward()" in debug_mode.operators[-1].stack_trace)

    def test_debug_mode_densor_redistribution_trace(self, device):
        device_type = torch.device(device).type
        mesh = DeviceMesh(device_type, torch.arange(self.world_size).view(4, 2))

        x = torch.randn(16, 8, requires_grad=True)
        y = torch.randn(8, 16, requires_grad=True)
        x_dtensor = DTensor.from_local(x, mesh, [Shard(0), Shard(0)], run_check=False)
        y_dtensor = DTensor.from_local(y, mesh, [Shard(1), Shard(1)], run_check=False)
        x_dtensor._spec.shard_order = (ShardOrderEntry(tensor_dim=0, mesh_dims=(0, 1)),)
        y_dtensor._spec.shard_order = (ShardOrderEntry(tensor_dim=1, mesh_dims=(0, 1)),)
        with DebugMode(record_torchfunction=False, record_output=False) as debug_mode:
            torch.mm(x_dtensor, y_dtensor).sum()

        self.assertExpectedInline(
            debug_mode.debug_string(),
            expectedIfCppFakeTensor(
                f"""\
  aten::mm(dt: f32[128, 8]| S(0)[0]S(0)[1], dt: f32[8, 128]| S(1)[0]S(1)[1])
    aten::empty_strided([128, 8], [8, 1], dtype=torch.float32, device={device_type}, pin_memory=False)
    aten::empty_strided([8, 128], [128, 1], dtype=torch.float32, device={device_type}, pin_memory=False)
    aten::mm(ft: f32[128, 8], ft: f32[8, 128])
    redistribute_input [implicit] (1, S(1)[0]S(1)[1] -> RR)
      redistribute_input(t: f32[8, 16], trace: S(1)[0]S(1)[1]->S(1)R->RR)
        _c10d_functional::all_gather_into_tensor(t: f32[8, 16], 2, 3)
        _c10d_functional::_wrap_tensor_autograd(t: f32[16, 16])
        _c10d_functional::wait_tensor(t: f32[16, 16])
        aten::chunk(t: f32[16, 16], 2)
        aten::cat(['t: f32[8, 16]', 't: f32[8, 16]'], 1)
        _c10d_functional::all_gather_into_tensor(t: f32[8, 32], 4, 1)
        _c10d_functional::_wrap_tensor_autograd(t: f32[32, 32])
        _c10d_functional::wait_tensor(t: f32[32, 32])
        aten::chunk(t: f32[32, 32], 4)
        aten::cat(['t: f32[8, 32]', 't: f32[8, 32]', 't: f32[8, 32]', 't: f32[8, 32]'], 1)
    aten::mm(t: f32[16, 8], t: f32[8, 128])
  aten::sum(dt: f32[128, 128]| S(0)[0]S(0)[1])
    aten::empty_strided([128, 128], [128, 1], dtype=torch.float32, device={device_type}, pin_memory=False)
    aten::sum(ft: f32[128, 128])
    aten::sum(t: f32[16, 128])""",
                """\
  aten::mm(dt: f32[128, 8]| S(0)[0]S(0)[1], dt: f32[8, 128]| S(1)[0]S(1)[1])
    redistribute_input [implicit] (1, S(1)[0]S(1)[1] -> RR)
      redistribute_input(t: f32[8, 16], trace: S(1)[0]S(1)[1]->S(1)R->RR)
        _c10d_functional::all_gather_into_tensor(t: f32[8, 16], 2, 3)
        _c10d_functional::_wrap_tensor_autograd(t: f32[16, 16])
        _c10d_functional::wait_tensor(t: f32[16, 16])
        aten::chunk(t: f32[16, 16], 2)
        aten::cat(['t: f32[8, 16]', 't: f32[8, 16]'], 1)
        _c10d_functional::all_gather_into_tensor(t: f32[8, 32], 4, 1)
        _c10d_functional::_wrap_tensor_autograd(t: f32[32, 32])
        _c10d_functional::wait_tensor(t: f32[32, 32])
        aten::chunk(t: f32[32, 32], 4)
        aten::cat(['t: f32[8, 32]', 't: f32[8, 32]', 't: f32[8, 32]', 't: f32[8, 32]'], 1)
    aten::mm(t: f32[16, 8], t: f32[8, 128])
  aten::sum(dt: f32[128, 128]| S(0)[0]S(0)[1])
    aten::sum(t: f32[16, 128])""",
            ),
        )

    def test_debug_mode_explicit_redistribute(self, device):
        """Test that explicit user-called redistribute shows [explicit] annotation."""
        mesh = DeviceMesh(torch.device(device).type, list(range(self.world_size)))

        x = torch.randn(1, 8)
        x_dtensor = DTensor.from_local(x, mesh, [Shard(0)], run_check=False)

        with DebugMode() as debug_mode:
            x_dtensor.redistribute(mesh, [Replicate()])

        self.assertExpectedInline(
            debug_mode.debug_string(),
            """\
    redistribute_input [explicit] (t: f32[1, 8], trace: S(0)->R)
      _c10d_functional::all_gather_into_tensor(t: f32[1, 8], 8, 0)  ->  t: f32[8, 8]
      _c10d_functional::_wrap_tensor_autograd(t: f32[8, 8])  ->  t: f32[8, 8]
      _c10d_functional::wait_tensor(t: f32[8, 8])  ->  t: f32[8, 8]""",
        )

        with DebugMode() as debug_mode:
            x_dtensor.full_tensor()

        self.assertExpectedInline(
            debug_mode.debug_string(),
            """\
    redistribute_input [explicit] (t: f32[1, 8], trace: S(0)->R)
      _c10d_functional::all_gather_into_tensor(t: f32[1, 8], 8, 0)  ->  t: f32[8, 8]
      _c10d_functional::_wrap_tensor_autograd(t: f32[8, 8])  ->  t: f32[8, 8]
      _c10d_functional::wait_tensor(t: f32[8, 8])  ->  t: f32[8, 8]
    aten::view(t: f32[8, 8], [8, 8])  ->  t: f32[8, 8]""",
        )

    def test_output_placements(self, device):
        """Test that output placements are recorded for multi-output DTensor ops."""
        device_type = torch.device(device).type
        mesh = DeviceMesh(device_type, list(range(self.world_size)))

        # Use topk which returns multiple outputs (values, indices)
        # Shard on dim=1 (the topk dimension) to trigger redistribution
        x = torch.randn(8, 2, requires_grad=False)
        x_dtensor = DTensor.from_local(x, mesh, [Shard(1)], run_check=False)

        # Test with redistribution (slow path) - output placements should be recorded
        with DebugMode(record_output=True) as debug_mode:
            torch.topk(x_dtensor, k=4, dim=1)

        self.assertExpectedInline(
            debug_mode.debug_string(),
            expectedIfCppFakeTensor(
                f"""\
  aten::topk(dt: f32[8, 16]| S(1), 4, 1)
    aten::empty_strided([8, 16], [16, 1], dtype=torch.float32, device={device_type}, pin_memory=False)  ->  ft: f32[8, 16]
    aten::topk(ft: f32[8, 16], 4, 1)  ->  ('ft: f32[8, 4]', 'ft: i64[8, 4]')
    -> output: ('R', 'R')
    redistribute_input [implicit] (0, S(1) -> R)
      redistribute_input(t: f32[8, 2], trace: S(1)->R)
        _c10d_functional::all_gather_into_tensor(t: f32[8, 2], 8, 0)  ->  t: f32[64, 2]
        _c10d_functional::_wrap_tensor_autograd(t: f32[64, 2])  ->  t: f32[64, 2]
        _c10d_functional::wait_tensor(t: f32[64, 2])  ->  t: f32[64, 2]
        aten::chunk(t: f32[64, 2], 8)  ->  ['t: f32[8, 2]', 't: f32[8, 2]', 't: f32[8, 2]', 't: f32[8, 2]', 't: f32[8, 2]', 't: f32[8, 2]', 't: f32[8, 2]', 't: f32[8, 2]']
        aten::cat(['t: f32[8, 2]', 't: f32[8, 2]', 't: f32[8, 2]', 't: f32[8, 2]', 't: f32[8, 2]', 't: f32[8, 2]', 't: f32[8, 2]', 't: f32[8, 2]'], 1)  ->  t: f32[8, 16]
    aten::topk(t: f32[8, 16], 4, 1)  ->  ('t: f32[8, 4]', 't: i64[8, 4]')""",
                """\
  aten::topk(dt: f32[8, 16]| S(1), 4, 1)
    -> output: ('R', 'R')
    redistribute_input [implicit] (0, S(1) -> R)
      redistribute_input(t: f32[8, 2], trace: S(1)->R)
        _c10d_functional::all_gather_into_tensor(t: f32[8, 2], 8, 0)  ->  t: f32[64, 2]
        _c10d_functional::_wrap_tensor_autograd(t: f32[64, 2])  ->  t: f32[64, 2]
        _c10d_functional::wait_tensor(t: f32[64, 2])  ->  t: f32[64, 2]
        aten::chunk(t: f32[64, 2], 8)  ->  ['t: f32[8, 2]', 't: f32[8, 2]', 't: f32[8, 2]', 't: f32[8, 2]', 't: f32[8, 2]', 't: f32[8, 2]', 't: f32[8, 2]', 't: f32[8, 2]']
        aten::cat(['t: f32[8, 2]', 't: f32[8, 2]', 't: f32[8, 2]', 't: f32[8, 2]', 't: f32[8, 2]', 't: f32[8, 2]', 't: f32[8, 2]', 't: f32[8, 2]'], 1)  ->  t: f32[8, 16]
    aten::topk(t: f32[8, 16], 4, 1)  ->  ('t: f32[8, 4]', 't: i64[8, 4]')""",
            ),
        )

    def test_debug_mode_einsum(self, device):
        device_type = torch.device(device).type
        mesh = DeviceMesh(device_type, torch.arange(self.world_size).view(4, 2))

        # Create test tensors with mixed Partial placements: P(sum)R and RP(sum).
        # Per-input linearity allows bmm to operate directly on Partial inputs
        # without redistribution, producing P(sum)P(sum) output.
        # Numerics are verified in test_matrix_ops.py::test_mm_partial_inputs.
        a = torch.randn(16, 6, 8)
        b = torch.randn(8, 4, 4)

        a_dt = DTensor.from_local(a, mesh, [Partial(), Replicate()], run_check=False)
        b_dt = DTensor.from_local(b, mesh, [Replicate(), Partial()], run_check=False)

        # Capture the operator decomposition
        with DebugMode(record_torchfunction=True, record_output=False) as debug_mode:
            torch.einsum("bld,dnh->blnh", a_dt, b_dt)

        cpp_expected = f"""\
  torch.functional.einsum(bld,dnh->blnh, dt: f32[16, 6, 8]| P(sum)R, dt: f32[8, 4, 4]| RP(sum))
    aten::unsqueeze(dt: f32[16, 6, 8]| P(sum)R, 3)
      aten::empty_strided([16, 6, 8], [48, 8, 1], dtype=torch.float32, device={device_type}, pin_memory=False)
      aten::unsqueeze(ft: f32[16, 6, 8], 3)
      aten::unsqueeze(t: f32[16, 6, 8], 3)
    aten::unsqueeze(dt: f32[16, 6, 8, 1]| P(sum)R, 4)
      aten::empty_strided([16, 6, 8, 1], [48, 8, 1, 1], dtype=torch.float32, device={device_type}, pin_memory=False)
      aten::unsqueeze(ft: f32[16, 6, 8, 1], 4)
      aten::unsqueeze(t: f32[16, 6, 8, 1], 4)
    aten::permute(dt: f32[16, 6, 8, 1, 1]| P(sum)R, [0, 1, 3, 4, 2])
      aten::empty_strided([16, 6, 8, 1, 1], [48, 8, 1, 1, 1], dtype=torch.float32, device={device_type}, pin_memory=False)
      aten::permute(ft: f32[16, 6, 8, 1, 1], [0, 1, 3, 4, 2])
      aten::permute(t: f32[16, 6, 8, 1, 1], [0, 1, 3, 4, 2])
    aten::unsqueeze(dt: f32[8, 4, 4]| RP(sum), 3)
      aten::empty_strided([8, 4, 4], [16, 4, 1], dtype=torch.float32, device={device_type}, pin_memory=False)
      aten::unsqueeze(ft: f32[8, 4, 4], 3)
      aten::unsqueeze(t: f32[8, 4, 4], 3)
    aten::unsqueeze(dt: f32[8, 4, 4, 1]| RP(sum), 4)
      aten::empty_strided([8, 4, 4, 1], [16, 4, 1, 1], dtype=torch.float32, device={device_type}, pin_memory=False)
      aten::unsqueeze(ft: f32[8, 4, 4, 1], 4)
      aten::unsqueeze(t: f32[8, 4, 4, 1], 4)
    aten::permute(dt: f32[8, 4, 4, 1, 1]| RP(sum), [3, 4, 1, 2, 0])
      aten::empty_strided([8, 4, 4, 1, 1], [16, 4, 1, 1, 1], dtype=torch.float32, device={device_type}, pin_memory=False)
      aten::permute(ft: f32[8, 4, 4, 1, 1], [3, 4, 1, 2, 0])
      aten::permute(t: f32[8, 4, 4, 1, 1], [3, 4, 1, 2, 0])
    aten::permute(dt: f32[16, 6, 1, 1, 8]| P(sum)R, [0, 1, 4, 2, 3])
      aten::empty_strided([16, 6, 1, 1, 8], [48, 8, 1, 1, 1], dtype=torch.float32, device={device_type}, pin_memory=False)
      aten::permute(ft: f32[16, 6, 1, 1, 8], [0, 1, 4, 2, 3])
      aten::permute(t: f32[16, 6, 1, 1, 8], [0, 1, 4, 2, 3])
    aten::view(dt: f32[16, 6, 8, 1, 1]| P(sum)R, [1, 96, 8])
      aten::empty_strided([16, 6, 8, 1, 1], [48, 8, 1, 1, 1], dtype=torch.float32, device={device_type}, pin_memory=False)
      aten::view(ft: f32[16, 6, 8, 1, 1], [1, 96, 8])
      aten::view(t: f32[16, 6, 8, 1, 1], [1, 96, 8])
    aten::permute(dt: f32[1, 1, 4, 4, 8]| RP(sum), [4, 2, 3, 0, 1])
      aten::empty_strided([1, 1, 4, 4, 8], [1, 1, 4, 1, 16], dtype=torch.float32, device={device_type}, pin_memory=False)
      aten::permute(ft: f32[1, 1, 4, 4, 8], [4, 2, 3, 0, 1])
      aten::permute(t: f32[1, 1, 4, 4, 8], [4, 2, 3, 0, 1])
    aten::view(dt: f32[8, 4, 4, 1, 1]| RP(sum), [1, 8, 16])
      aten::empty_strided([8, 4, 4, 1, 1], [16, 4, 1, 1, 1], dtype=torch.float32, device={device_type}, pin_memory=False)
      aten::view(ft: f32[8, 4, 4, 1, 1], [1, 8, 16])
      aten::view(t: f32[8, 4, 4, 1, 1], [1, 8, 16])
    aten::bmm(dt: f32[1, 96, 8]| P(sum)R, dt: f32[1, 8, 16]| RP(sum))
      aten::empty_strided([1, 96, 8], [768, 8, 1], dtype=torch.float32, device={device_type}, pin_memory=False)
      aten::empty_strided([1, 8, 16], [128, 16, 1], dtype=torch.float32, device={device_type}, pin_memory=False)
      aten::bmm(ft: f32[1, 96, 8], ft: f32[1, 8, 16])
      aten::bmm(t: f32[1, 96, 8], t: f32[1, 8, 16])
    aten::view(dt: f32[1, 96, 16]| P(sum)P(sum), [16, 6, 1, 4, 4])
      aten::empty_strided([1, 96, 16], [1536, 16, 1], dtype=torch.float32, device={device_type}, pin_memory=False)
      aten::view(ft: f32[1, 96, 16], [16, 6, 1, 4, 4])
      aten::view(t: f32[1, 96, 16], [16, 6, 1, 4, 4])
    aten::permute(dt: f32[16, 6, 1, 4, 4]| P(sum)P(sum), [0, 1, 3, 4, 2])
      aten::empty_strided([16, 6, 1, 4, 4], [96, 16, 16, 4, 1], dtype=torch.float32, device={device_type}, pin_memory=False)
      aten::permute(ft: f32[16, 6, 1, 4, 4], [0, 1, 3, 4, 2])
      aten::permute(t: f32[16, 6, 1, 4, 4], [0, 1, 3, 4, 2])
    aten::view(dt: f32[16, 6, 4, 4, 1]| P(sum)P(sum), [16, 6, 4, 4])
      aten::empty_strided([16, 6, 4, 4, 1], [96, 16, 4, 1, 16], dtype=torch.float32, device={device_type}, pin_memory=False)
      aten::view(ft: f32[16, 6, 4, 4, 1], [16, 6, 4, 4])
      aten::view(t: f32[16, 6, 4, 4, 1], [16, 6, 4, 4])"""
        python_expected = "\n".join(
            line
            for line in cpp_expected.splitlines()
            if "aten::empty_strided" not in line and "(ft:" not in line
        )
        self.assertExpectedInline(
            debug_mode.debug_string(),
            expectedIfCppFakeTensor(cpp_expected, python_expected),
        )

    @parametrize("has_inner_mode", [True, False])
    @parametrize("has_outer_mode", [True, False])
    def test_nested_debug_mode(self, device, has_inner_mode, has_outer_mode):
        class DummyTorchDispatchMode1(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                return func(*args, **kwargs)

        class DummyTorchDispatchMode2(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                return func(*args, **kwargs)

        mesh = DeviceMesh(torch.device(device).type, list(range(self.world_size)))

        x = torch.randn(1, 8, requires_grad=True)
        y = torch.randn(1, 32, requires_grad=True)
        x_dtensor = DTensor.from_local(x, mesh, [Shard(0)], run_check=False)
        y_dtensor = DTensor.from_local(y, mesh, [Shard(0)], run_check=False)

        inner_mode = (
            DummyTorchDispatchMode1() if has_inner_mode else contextlib.nullcontext()
        )
        outer_mode = (
            DummyTorchDispatchMode2() if has_outer_mode else contextlib.nullcontext()
        )

        with outer_mode:
            with DebugMode() as debug_mode:
                with inner_mode:
                    torch.mm(x_dtensor, y_dtensor)

        self.assertTrue(
            "redistribute_input [implicit] (1, S(0) -> R)" in debug_mode.debug_string()
        )

    def test_triton_kernel_logs(self, device):
        if not has_triton_for_device(device):
            self.skipTest(f"requires Triton on {device}")

        import triton

        from torch.testing._internal.triton_utils import add_kernel_autotuned

        def call_triton(x, y):
            output = torch.zeros_like(x)
            n_elements = output.numel()
            grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)  # noqa: E731
            add_kernel_autotuned[grid](x, y, output, n_elements)
            return output

        x = torch.randn(128, device=device)
        y = torch.randn(128, device=device)

        with DebugMode() as debug_mode:
            torch.compile(call_triton)(x, y)

        triton_calls = [
            op for op in debug_mode.operators if isinstance(op, _TritonKernelCall)
        ]
        self.assertGreater(len(triton_calls), 0)
        self.assertIn("[triton]", triton_calls[0].render([]))

    def test_check_hash_mismatches(self, device):
        x = torch.randn(64, 64, device=device)
        x_different = torch.randn(64, 64, device=device)

        # Identical runs should have no mismatches
        with DebugMode() as dm1, DebugMode.log_tensor_hashes():
            x.sin().sum()
        with DebugMode() as dm2, DebugMode.log_tensor_hashes():
            x.sin().sum()
        mismatches = DebugMode.check_hash_mismatches(dm1.logs, dm2.logs)
        self.assertEqual(len(mismatches), 0)

        # Different inputs should produce hash mismatches
        with DebugMode() as dm3, DebugMode.log_tensor_hashes():
            x_different.sin().sum()

        # Check that mismatches are detected
        mismatches = DebugMode.check_hash_mismatches(dm1.logs, dm3.logs)
        self.assertEqual(len(mismatches), 2)
        self.assertEqual(
            [call["call"] for call in mismatches], ["aten::sin", "aten::sum"]
        )

    def test_tensor_hash_redistribute(self, device):
        device_module = torch.get_device_module(device)
        if device_module.get_device_properties(device).total_memory < 2**26:
            self.skipTest("requires at least 64 MiB of device memory")

        # test that the collective itself is not hashed, only its wait (and the wrapper that waits)
        mesh = DeviceMesh(torch.device(device).type, list(range(self.world_size)))

        local_tensor = torch.ones(2**18, device=device)
        dt = DTensor.from_local(local_tensor, mesh, [Shard(0)], run_check=False)

        with DebugMode() as debug_mode, DebugMode.log_tensor_hashes():
            dt.redistribute(mesh, [Replicate()])

        def op_logs(op):
            return [
                call.log
                for call in debug_mode.logs
                if isinstance(call, _OpCall) and call.op == op
            ]

        funcol = torch.ops._c10d_functional
        expected_hash = float(local_tensor.numel() * self.world_size)
        self.assertEqual(op_logs(funcol.all_gather_into_tensor.default), [{}])
        self.assertEqual(op_logs(funcol.wait_tensor.default), [{"hash": expected_hash}])
        self.assertEqual(
            op_logs(funcol._wrap_tensor_autograd.default), [{"hash": expected_hash}]
        )

    def test_check_triton_hash_mismatches(self, device):
        if not has_triton_for_device(device):
            self.skipTest(f"requires Triton on {device}")

        import triton

        from torch.testing._internal.triton_utils import add_kernel_autotuned

        def call_triton(x, y):
            output = torch.zeros_like(x)
            n_elements = output.numel()
            grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)  # noqa: E731
            add_kernel_autotuned[grid](x, y, output, n_elements)
            return output

        a = torch.randn(128, device=device)
        b = torch.randn(128, device=device)
        c = torch.randn(128, device=device)

        # Run with hash logging to verify triton kernels can be hashed
        with DebugMode() as dm_t1, DebugMode.log_tensor_hashes(hash_inputs=True):
            torch.compile(call_triton)(a, b)

        # Different inputs should have different hashes in triton kernels
        with DebugMode() as dm_t2, DebugMode.log_tensor_hashes(hash_inputs=True):
            torch.compile(call_triton)(a, c)

        # Compare triton kernel hashes
        mismatches = DebugMode.check_hash_mismatches(
            dm_t1.logs, dm_t2.logs, compare_inputs=True
        )
        triton_mismatches = [m for m in mismatches if m["call_type"] == "triton kernel"]
        self.assertGreater(len(triton_mismatches), 0)

        # check both input & output hash mismatches are detected
        self.assertGreater(len([m for m in triton_mismatches if m["is_input_hash"]]), 0)
        self.assertGreater(
            len([m for m in triton_mismatches if not m["is_input_hash"]]), 0
        )

    def test_check_structure_mismatches(self, device):
        x = torch.randn(32, 32, device=device)

        with DebugMode() as dm1, DebugMode.log_tensor_hashes():
            x.sin()
        with DebugMode() as dm2, DebugMode.log_tensor_hashes():
            x.cos()
        with DebugMode() as dm3, DebugMode.log_tensor_hashes():
            x.sin().cos()

        with self.assertRaisesRegex(ValueError, "Operators don't match"):
            DebugMode.check_hash_mismatches(dm1.logs, dm2.logs)

        with self.assertRaisesRegex(ValueError, "Log lengths don't match"):
            DebugMode.check_hash_mismatches(dm1.logs, dm3.logs)

    def test_pretty_print_dtensor_make_fx(self, device):
        mesh = DeviceMesh(torch.device(device).type, list(range(self.world_size)))

        A = torch.randn(8, 32)
        B = torch.randn(32, 32)
        dA = distribute_tensor(A, mesh, [Shard(0)]).requires_grad_()
        dB = distribute_tensor(B, mesh, [Replicate()]).requires_grad_()

        def f(dA, dB):
            dy = torch.mm(dA, dB)
            loss = dy.sum()
            loss.backward()
            return dA.grad, dB.grad

        # We actually need the tracing_mode='fake' here, or to trace under a FakeTensorMode.
        # make_fx has some logic to ensure we don't accidentally stash real tensors in the graph
        # so we won't stash our DTensors properly if they don't hold Fake inner tensors
        gm = make_fx(f, tracing_mode="fake")(dA, dB)
        # DCE isn't necessary here, there were just a lot of dead detach() nodes that spammed the graph
        gm.graph.eliminate_dead_code()
        gm.recompile()
        # Colored is nice for actual viewing, not using in this test though
        gm_str = gm.print_readable(colored=False, print_output=False)
        self.assertTrue('"DTensor(f32[8, 32], S(0))" = torch.ops.aten.mm' in gm_str)


class TestDebugMode(_DebugModeTestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_stack_trace_in_compiled_region(self):
        class Foo(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.l1 = torch.nn.Linear(8, 4)
                self.l2 = torch.nn.Linear(4, 8)

            def forward(self, x):
                x = x + 2
                x = self.l1(x)
                x = x.relu()
                x = self.l2(x)
                x = x.sum()
                return x

        x = torch.randn(16, 8)
        model = torch.compile(Foo(), backend="aot_eager", fullgraph=True)

        # test forward nodes
        with DebugMode(
            record_stack_trace=True, run_compile_with_interpreter=True
        ) as debug_mode:
            out = model(x)

        op_calls = [op for op in debug_mode.operators if isinstance(op, _OpCall)]
        self.assertTrue("x = x + 2" in op_calls[0].stack_trace)
        self.assertTrue("x = self.l1(x)" in op_calls[1].stack_trace)
        self.assertTrue("x = x.relu()" in op_calls[3].stack_trace)
        self.assertTrue("x = x.sum()" in op_calls[-1].stack_trace)

        # test backward nodes
        with DebugMode(
            record_stack_trace=True, run_compile_with_interpreter=True
        ) as debug_mode:
            out.backward()

        op_calls = [op for op in debug_mode.operators if isinstance(op, _OpCall)]
        self.assertTrue("out.backward()" in op_calls[0].stack_trace)
        self.assertTrue("x = x.sum()" in op_calls[1].stack_trace)
        self.assertTrue("x = self.l2(x)" in op_calls[2].stack_trace)
        self.assertTrue("x = x.relu()" in op_calls[12].stack_trace)

    def test_real_tensor(self):
        x = torch.randn(8, 8, 8)
        linear = torch.nn.Linear(8, 8)

        with DebugMode(record_torchfunction=True, record_output=False) as debug_mode:
            linear(x).sum()

        self.assertExpectedInline(
            debug_mode.debug_string(),
            """\
  torch._C._nn.linear(t: f32[8, 8, 8], t: f32[8, 8], t: f32[8])
      aten::view(t: f32[8, 8, 8], [64, 8])
      aten::t(t: f32[8, 8])
      aten::addmm(t: f32[8], t: f32[64, 8], t: f32[8, 8])
      aten::_unsafe_view(t: f32[64, 8], [8, 8, 8])
  <method 'sum' of 'torch._C.TensorBase' objects>(t: f32[8, 8, 8])
      aten::sum(t: f32[8, 8, 8])""",
        )

    def test_fake_tensor(self):
        with FakeTensorMode():
            x = torch.randn(8, 8)
            y = torch.randn(8, 8, 8)

        with DebugMode(
            record_torchfunction=True, record_faketensor=True, record_output=False
        ) as debug_mode:
            torch.matmul(y, x)

        self.assertExpectedInline(
            debug_mode.debug_string(),
            """\
  torch.matmul(ft: f32[8, 8, 8], ft: f32[8, 8])
      aten::view(ft: f32[8, 8, 8], [64, 8])
      aten::mm(ft: f32[64, 8], ft: f32[8, 8])
      aten::_unsafe_view(ft: f32[64, 8], [8, 8, 8])""",
        )

    def test_tensor_attributes(self):
        x = torch.randn(8, 8)
        x.a1 = "x1"
        x.a2 = "x2"
        y = torch.randn(8, 8, 8)
        y.a1 = "y"

        with DebugMode(
            record_torchfunction=True,
            record_faketensor=True,
            record_tensor_attributes=["a1", "a2"],
            store_original_args=True,
            record_output=False,
        ) as debug_mode:
            torch.matmul(y, x)

        self.assertExpectedInline(
            debug_mode.debug_string(),
            """\
  torch.matmul(t: f32[8, 8, 8]{a1=y}, t: f32[8, 8]{a1=x1, a2=x2})
      aten::view(t: f32[8, 8, 8]{a1=y}, [64, 8])
      aten::mm(t: f32[64, 8], t: f32[8, 8]{a1=x1, a2=x2})
      aten::_unsafe_view(t: f32[64, 8], [8, 8, 8])""",
        )

        self.assertTrue(hasattr(debug_mode.operators[0], "args"))
        self.assertEqual(id(debug_mode.operators[0].args[0]), id(y))

    def test_debug_mode_higher_order_cond(self):
        """Test DebugMode with higher order operation."""
        x = torch.randn(1, 8, requires_grad=True)

        with DebugMode(record_torchfunction=True) as debug_mode:
            # rewrite torch.conda as torch.ops.higher_order.cond to avoid compilation
            torch.ops.higher_order.cond(
                torch.tensor(True), lambda x: x + 1, lambda x: x - 1, (x,)
            )

        # Verify that cond operations are captured in debug mode
        self.assertIn("torch.ops.higher_order.cond", debug_mode.debug_string())

    def test_compile(self):
        cnt = CompileCounterWithBackend("inductor")

        @torch.compile(backend=cnt)
        def f(x):
            return x.sin().cos()

        x = torch.randn(8)
        f(x)
        with DebugMode() as debug_mode:
            f(x)
            self.assertEqual(len(debug_mode.debug_string()), 0)
            f(x)
        f(x)
        self.assertEqual(
            cnt.frame_count, 1
        )  # check DebugMode doesn't trigger additional recompilations

    def test_annotate(self):
        x = torch.randn(8, 8)

        class Foo(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.l1 = torch.nn.Linear(8, 8)

            def forward(self, x):
                DebugMode._annotate("Foo")
                return self.l1(x)

        mod = Foo()
        with DebugMode(record_nn_module=True) as debug_mode:
            DebugMode._annotate("forward")
            mod(x)

        self.assertExpectedInline(
            debug_mode.debug_string(),
            """\
  [annotate] forward
    [nn.Mod] Foo
    [annotate] Foo
      [nn.Mod] Foo.l1
        aten::t(t: f32[8, 8])  ->  t: f32[8, 8]
        aten::addmm(t: f32[8], t: f32[8, 8], t: f32[8, 8])  ->  t: f32[8, 8]""",
        )

        for backend in ["aot_eager", "inductor"]:
            with DebugMode(run_compile_with_interpreter=True) as debug_mode:
                torch.compile(mod, backend=backend, fullgraph=True)(x)

            if backend == "inductor":
                self.assertExpectedInline(
                    debug_mode.debug_string(),
                    """    aten::addmm.out(t: f32[8], t: f32[8, 8], t: f32[8, 8], out=t: f32[8, 8])  ->  t: f32[8, 8]""",
                )
            else:
                self.assertExpectedInline(
                    debug_mode.debug_string(),
                    """\
  [aot_eager region (compile)] enter
  [annotate] Foo
    aten::t(t: f32[8, 8])  ->  t: f32[8, 8]
    aten::addmm(t: f32[8], t: f32[8, 8], t: f32[8, 8])  ->  t: f32[8, 8]
  [aot_eager region (compile)] exit""",
                )

    def test_nn_module_in_eager(self):
        class Foo(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.l1 = torch.nn.Linear(4, 4)
                self.l2 = torch.nn.Linear(4, 4)

            def forward(self, x):
                return self.l2(self.l1(x))

        class Bar(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.abc = Foo()
                self.xyz = torch.nn.Linear(4, 4)

            def forward(self, x):
                return self.xyz(self.abc(x))

        mod = Bar()
        inp = torch.randn(4, 4)
        with DebugMode(record_nn_module=True, record_output=False) as debug_mode:
            _ = mod(inp)

        self.assertExpectedInline(
            debug_mode.debug_string(),
            """\
    [nn.Mod] Bar
      [nn.Mod] Bar.abc
        [nn.Mod] Bar.abc.l1
          aten::t(t: f32[4, 4])
          aten::addmm(t: f32[4], t: f32[4, 4], t: f32[4, 4])
        [nn.Mod] Bar.abc.l2
          aten::t(t: f32[4, 4])
          aten::addmm(t: f32[4], t: f32[4, 4], t: f32[4, 4])
      [nn.Mod] Bar.xyz
        aten::t(t: f32[4, 4])
        aten::addmm(t: f32[4], t: f32[4, 4], t: f32[4, 4])""",
        )

        with DebugMode(record_stack_trace=True) as debug_mode:
            out = mod(inp).sum()
            out.backward()

        sum_op = [
            op
            for op in debug_mode.operators
            if isinstance(op, _OpCall) and str(op.op) == "aten.sum.dim_IntList"
        ][-1]
        self.assertTrue("self.l2(self.l1(x))" in sum_op.fwd_stack_trace)
        self.assertTrue(
            "self.l2(self.l1(x))" in debug_mode.debug_string(show_stack_trace=True)
        )

        # check that nn_module doesn't graph break in compiled regions
        fn = torch.compile(mod, backend="eager", fullgraph=True)
        with DebugMode(record_nn_module=True) as debug_mode:
            fn(inp)

    @torch._functorch.config.patch(guess_tangent_strides_as_outputs=True)
    def test_nn_module_in_compiled_regions(self):
        class Foo(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.l1 = torch.nn.Linear(4, 4)
                self.l2 = torch.nn.Linear(4, 4)

            def forward(self, x):
                return self.l2(self.l1(x).relu())

        class Bar(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.l3 = torch.nn.Linear(4, 4)

            def forward(self, x):
                return self.l3(x + 2.0)

        class Baz(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.foo = Foo()
                self.bar = Bar()

            def forward(self, x):
                return self.bar(self.foo(x))

        # Only region of module is compiled, test nn.Mod call hierarchy
        mod = Baz()
        mod.foo = torch.compile(mod.foo, backend="aot_eager", fullgraph=True)
        inp = torch.randn(4, 4)
        with DebugMode(
            record_nn_module=True, run_compile_with_interpreter=True
        ) as debug_mode:
            mod(inp).sum()

        self.assertExpectedInline(
            debug_mode.debug_string(),
            """\
    [nn.Mod] Baz
    [aot_eager region (compile)] enter
      [nn.Mod (compile)] L['self'].l1
        aten::t(t: f32[4, 4])  ->  t: f32[4, 4]
        aten::addmm(t: f32[4], t: f32[4, 4], t: f32[4, 4])  ->  t: f32[4, 4]
      aten::relu(t: f32[4, 4])  ->  t: f32[4, 4]
      [nn.Mod (compile)] L['self'].l2
        aten::t(t: f32[4, 4])  ->  t: f32[4, 4]
        aten::addmm(t: f32[4], t: f32[4, 4], t: f32[4, 4])  ->  t: f32[4, 4]
    [aot_eager region (compile)] exit
      [nn.Mod] Baz.bar
        aten::add.Tensor(t: f32[4, 4], 2.0)  ->  t: f32[4, 4]
        [nn.Mod] Baz.bar.l3
          aten::t(t: f32[4, 4])  ->  t: f32[4, 4]
          aten::addmm(t: f32[4], t: f32[4, 4], t: f32[4, 4])  ->  t: f32[4, 4]
    aten::sum(t: f32[4, 4])  ->  t: f32[]""",
        )

        # Entire region is aot-eager compiled, with backwards
        mod = torch.compile(Baz(), backend="aot_eager", fullgraph=True)
        inp = torch.randn(4, 4)
        with DebugMode(
            record_nn_module=True, run_compile_with_interpreter=True
        ) as debug_mode:
            out = mod(inp).sum()
            out.backward()

        self.assertExpectedInline(
            debug_mode.debug_string(),
            """\
  [aot_eager region (compile)] enter
    [nn.Mod (compile)] L['self'].foo
      [nn.Mod (compile)] L['self'].foo.l1
        aten::t(t: f32[4, 4])  ->  t: f32[4, 4]
        aten::addmm(t: f32[4], t: f32[4, 4], t: f32[4, 4])  ->  t: f32[4, 4]
      aten::relu(t: f32[4, 4])  ->  t: f32[4, 4]
      [nn.Mod (compile)] L['self'].foo.l2
        aten::t(t: f32[4, 4])  ->  t: f32[4, 4]
        aten::addmm(t: f32[4], t: f32[4, 4], t: f32[4, 4])  ->  t: f32[4, 4]
    [nn.Mod (compile)] L['self'].bar
      aten::add.Tensor(t: f32[4, 4], 2.0)  ->  t: f32[4, 4]
      [nn.Mod (compile)] L['self'].bar.l3
        aten::t(t: f32[4, 4])  ->  t: f32[4, 4]
        aten::addmm(t: f32[4], t: f32[4, 4], t: f32[4, 4])  ->  t: f32[4, 4]
  [aot_eager region (compile)] exit
    aten::sum(t: f32[4, 4])  ->  t: f32[]
    aten::ones_like(t: f32[], pin_memory=False, memory_format=torch.preserve_format)  ->  t: f32[]
    aten::expand(t: f32[], [4, 4])  ->  t: f32[4, 4]
    aten::empty_strided([4, 4], [4, 1], dtype=torch.float32, layout=torch.strided, device=cpu, pin_memory=False)  ->  t: f32[4, 4]
    aten::copy_(t: f32[4, 4], t: f32[4, 4])  ->  t: f32[4, 4]
  [aot_eager region (compile)] enter
    [nn.Mod (compile)] L['self'].bar
      [nn.Mod (compile)] L['self'].bar.l3
        aten::t(t: f32[4, 4])  ->  t: f32[4, 4]
        aten::t(t: f32[4, 4])  ->  t: f32[4, 4]
        aten::mm(t: f32[4, 4], t: f32[4, 4])  ->  t: f32[4, 4]
        aten::t(t: f32[4, 4])  ->  t: f32[4, 4]
        aten::mm(t: f32[4, 4], t: f32[4, 4])  ->  t: f32[4, 4]
        aten::t(t: f32[4, 4])  ->  t: f32[4, 4]
        aten::sum.dim_IntList(t: f32[4, 4], [0], True)  ->  t: f32[1, 4]
        aten::view(t: f32[1, 4], [4])  ->  t: f32[4]
        aten::t(t: f32[4, 4])  ->  t: f32[4, 4]
    [nn.Mod (compile)] L['self'].foo
      [nn.Mod (compile)] L['self'].foo.l2
        aten::t(t: f32[4, 4])  ->  t: f32[4, 4]
        aten::t(t: f32[4, 4])  ->  t: f32[4, 4]
        aten::mm(t: f32[4, 4], t: f32[4, 4])  ->  t: f32[4, 4]
        aten::t(t: f32[4, 4])  ->  t: f32[4, 4]
        aten::mm(t: f32[4, 4], t: f32[4, 4])  ->  t: f32[4, 4]
        aten::t(t: f32[4, 4])  ->  t: f32[4, 4]
        aten::sum.dim_IntList(t: f32[4, 4], [0], True)  ->  t: f32[1, 4]
        aten::view(t: f32[1, 4], [4])  ->  t: f32[4]
        aten::t(t: f32[4, 4])  ->  t: f32[4, 4]
      aten::detach(t: f32[4, 4])  ->  t: f32[4, 4]
      aten::detach(t: f32[4, 4])  ->  t: f32[4, 4]
      aten::threshold_backward(t: f32[4, 4], t: f32[4, 4], 0)  ->  t: f32[4, 4]
      [nn.Mod (compile bwd)] L['self'].foo.l1
        aten::t(t: f32[4, 4])  ->  t: f32[4, 4]
        aten::mm(t: f32[4, 4], t: f32[4, 4])  ->  t: f32[4, 4]
        aten::t(t: f32[4, 4])  ->  t: f32[4, 4]
        aten::sum.dim_IntList(t: f32[4, 4], [0], True)  ->  t: f32[1, 4]
        aten::view(t: f32[1, 4], [4])  ->  t: f32[4]
        aten::t(t: f32[4, 4])  ->  t: f32[4, 4]
  [aot_eager region (compile)] exit
    aten::detach(t: f32[4])  ->  t: f32[4]
    aten::detach(t: f32[4])  ->  t: f32[4]
    aten::detach(t: f32[4, 4])  ->  t: f32[4, 4]
    aten::detach(t: f32[4])  ->  t: f32[4]
    aten::detach(t: f32[4, 4])  ->  t: f32[4, 4]
    aten::detach(t: f32[4, 4])  ->  t: f32[4, 4]""",
        )

    def test_record_function(self):
        def fn(x, y):
            z = x @ y
            with torch.profiler.record_function("this_is_ignored"):
                z = z + 1
            return z.sum()

        x = torch.randn(8, 4, requires_grad=True)
        y = torch.randn(4, 2, requires_grad=True)
        with DebugMode(run_compile_with_interpreter=True) as debug_mode:
            with torch.profiler.record_function("FWD"):
                out = torch.compile(fn, backend="aot_eager")(x, y)
            out.backward()

        self.assertExpectedInline(
            debug_mode.debug_string(),
            """\
  [record function] FWD
    [aot_eager region (compile)] enter
      aten::mm(t: f32[8, 4], t: f32[4, 2])  ->  t: f32[8, 2]
      aten::add.Tensor(t: f32[8, 2], 1)  ->  t: f32[8, 2]
      aten::sum(t: f32[8, 2])  ->  t: f32[]
      aten::t(t: f32[8, 4])  ->  t: f32[4, 8]
      aten::t(t: f32[4, 2])  ->  t: f32[2, 4]
    [aot_eager region (compile)] exit
      aten::detach(t: f32[4, 8])  ->  t: f32[4, 8]
      aten::detach(t: f32[2, 4])  ->  t: f32[2, 4]
    aten::ones_like(t: f32[], pin_memory=False, memory_format=torch.preserve_format)  ->  t: f32[]
  [aot_eager region (compile)] enter
    aten::expand(t: f32[], [8, 2])  ->  t: f32[8, 2]
    aten::mm(t: f32[4, 8], t: f32[8, 2])  ->  t: f32[4, 2]
    aten::mm(t: f32[8, 2], t: f32[2, 4])  ->  t: f32[8, 4]
  [aot_eager region (compile)] exit
    aten::detach(t: f32[8, 4])  ->  t: f32[8, 4]
    aten::detach(t: f32[4, 2])  ->  t: f32[4, 2]""",
        )

    def test_in_place_mutation(self):
        class Foo(torch.nn.Module):
            def forward(self, x):
                y = x + 1
                y.add_(1)
                return y

        mod = Foo()
        inp = torch.tensor(1)
        with (
            DebugMode(record_output=True) as debug_mode,
            DebugMode.log_tensor_hashes(hash_inputs=True),
        ):
            _ = mod(inp)

        self.assertExpectedInline(
            debug_mode.debug_string(),
            """\
    aten::add.Tensor(t: i64[], 1)  ->  t: i64[]  # {'input_hash': ((1.0, None), {}), 'hash': 2.0}
    aten::add_.Tensor(t: i64[], 1)  ->  t: i64[]  # {'input_hash': ((2.0, None), {}), 'hash': 3.0}""",
        )

    @torch._functorch.config.patch(guess_tangent_strides_as_outputs=True)
    def test_invoke_subgraph(self):
        # Test that DebugMode can trace the operations inside
        # invoke_subgraph HOP

        @torch.compiler.nested_compile_region
        def gn(x):
            a = torch.sin(x)
            return a

        def fn(x):
            foo1 = gn(x)
            y = foo1 * 2
            foo2 = gn(y)
            return foo2

        opt_fn = torch.compile(fn, backend="aot_eager", fullgraph=True)

        x = torch.randn(8, 8, requires_grad=True)
        x_clone = x.detach().clone().requires_grad_(True)
        x.grad = None
        x_clone.grad = None

        ref = fn(x)
        ref.sum().backward()

        with DebugMode() as debug_mode:
            res = opt_fn(x_clone)
            res.sum().backward()

        self.assertExpectedInline(
            debug_mode.debug_string(),
            """\
    torch.ops.higher_order.invoke_subgraph(partitioned_fw_subgraph_0_0, t: f32[8, 8])  ->  ('t: f32[8, 8]', 't: f32[8, 8]')
    [annotate] [enter InvokeSubgraph HOP] partitioned_fw_subgraph_0_0
      aten::sin(t: f32[8, 8])  ->  t: f32[8, 8]
    [annotate] [exit InvokeSubgraph HOP] partitioned_fw_subgraph_0_0
    aten::mul.Tensor(t: f32[8, 8], 2)  ->  t: f32[8, 8]
    torch.ops.higher_order.invoke_subgraph(partitioned_fw_subgraph_0_0, t: f32[8, 8])  ->  ('t: f32[8, 8]', 't: f32[8, 8]')
    [annotate] [enter InvokeSubgraph HOP] partitioned_fw_subgraph_0_0
      aten::sin(t: f32[8, 8])  ->  t: f32[8, 8]
    [annotate] [exit InvokeSubgraph HOP] partitioned_fw_subgraph_0_0
    aten::sum(t: f32[8, 8])  ->  t: f32[]
    aten::ones_like(t: f32[], pin_memory=False, memory_format=torch.preserve_format)  ->  t: f32[]
    aten::expand(t: f32[], [8, 8])  ->  t: f32[8, 8]
    aten::empty_strided([8, 8], [8, 1], dtype=torch.float32, layout=torch.strided, device=cpu, pin_memory=False)  ->  t: f32[8, 8]
    aten::copy_(t: f32[8, 8], t: f32[8, 8])  ->  t: f32[8, 8]
    torch.ops.higher_order.invoke_subgraph(partitioned_bw_subgraph_0_0, t: f32[8, 8], t: f32[8, 8])  ->  ('t: f32[8, 8]',)
    [annotate] [enter InvokeSubgraph HOP] partitioned_bw_subgraph_0_0
      aten::cos(t: f32[8, 8])  ->  t: f32[8, 8]
      aten::mul.Tensor(t: f32[8, 8], t: f32[8, 8])  ->  t: f32[8, 8]
    [annotate] [exit InvokeSubgraph HOP] partitioned_bw_subgraph_0_0
    aten::mul.Tensor(t: f32[8, 8], 2)  ->  t: f32[8, 8]
    torch.ops.higher_order.invoke_subgraph(partitioned_bw_subgraph_0_0, t: f32[8, 8], t: f32[8, 8])  ->  ('t: f32[8, 8]',)
    [annotate] [enter InvokeSubgraph HOP] partitioned_bw_subgraph_0_0
      aten::cos(t: f32[8, 8])  ->  t: f32[8, 8]
      aten::mul.Tensor(t: f32[8, 8], t: f32[8, 8])  ->  t: f32[8, 8]
    [annotate] [exit InvokeSubgraph HOP] partitioned_bw_subgraph_0_0
    aten::detach(t: f32[8, 8])  ->  t: f32[8, 8]""",
            ignore_comments=True,
        )

        self.assertEqual(ref, res)
        self.assertEqual(x.grad, x_clone.grad)

    @torch._dynamo.config.patch(inline_single_use_invoke_subgraph=False)
    def test_nested_invoke_subgraph(self):
        # Test that DebugMode can trace the operations inside
        # invoke_subgraph HOP
        @torch.compiler.nested_compile_region
        def ggn(x):
            a = torch.cos(x)
            return a

        @torch.compiler.nested_compile_region
        def gn(x):
            x = x + 1
            x = ggn(x)
            a = torch.sin(x)
            return a

        def fn(x):
            foo1 = gn(x)
            y = foo1 * 2
            return y

        opt_fn = torch.compile(fn, backend="aot_eager", fullgraph=True)

        x = torch.randn(8, 8)

        ref = fn(x)

        with DebugMode() as debug_mode:
            res = opt_fn(x)
        self.assertEqual(ref, res)

        self.assertExpectedInline(
            debug_mode.debug_string(),
            """\
    torch.ops.higher_order.invoke_subgraph(subgraph_1, t: f32[8, 8])  ->  ('t: f32[8, 8]',)
    [annotate] [enter InvokeSubgraph HOP] subgraph_1
      aten::add.Tensor(t: f32[8, 8], 1)  ->  t: f32[8, 8]
      torch.ops.higher_order.invoke_subgraph(subgraph_0, t: f32[8, 8])  ->  ('t: f32[8, 8]',)
      [annotate] [enter InvokeSubgraph HOP] subgraph_0
        aten::cos(t: f32[8, 8])  ->  t: f32[8, 8]
      [annotate] [exit InvokeSubgraph HOP] subgraph_0
      aten::sin(t: f32[8, 8])  ->  t: f32[8, 8]
    [annotate] [exit InvokeSubgraph HOP] subgraph_1
    aten::mul.Tensor(t: f32[8, 8], 2)  ->  t: f32[8, 8]""",
            ignore_comments=True,
        )


class TestDebugModeUtils(TestCase):
    """Test CPU-safe DebugMode hash utilities."""

    hw_classification = HardwareClassification.GENERIC

    def test_hash_empty_tensor(self):
        t = torch.tensor([])
        # hash tensor fn should not error out with empty tensor
        out = torch.utils._debug_mode.hash_tensor_fn(t)
        self.assertTrue(isinstance(out, torch.Tensor))
        out = torch.utils._debug_mode.hash_tensor_fn(t, use_scalar=True)
        self.assertTrue(isinstance(out, int))


class TestDebugModeFunctionalCollectives(TestCase):
    """Functional collectives are in flight until the wait, so only final outputs are hashed."""

    hw_classification = HardwareClassification.GENERIC

    def setUp(self):
        super().setUp()
        # Reductions apply to the data. FakeProcessGroup writes results when the collective is issued,
        # so a hash value cannot tell pre-wait from post-wait data: only which rows have a "hash"
        # key tests that in-flight outputs are skipped.
        opts = FakeProcessGroup.Options()
        opts.simulate_uniform_ranks = True
        dist.init_process_group(
            backend="fake", rank=0, world_size=2, store=FakeStore(), pg_options=opts
        )
        self.addCleanup(self._destroy_process_group)

    @staticmethod
    def _destroy_process_group():
        if dist.is_initialized():
            dist.destroy_process_group()

    def test_hashed_ops_exist(self):
        # guards the op-name allow-list against renames of the funcol ops
        from torch.utils._debug_mode._utils import _FINAL_OUTPUT_COLLECTIVE_OPS

        for name in _FINAL_OUTPUT_COLLECTIVE_OPS:
            self.assertTrue(
                hasattr(torch.ops._c10d_functional, name)
                or hasattr(torch.ops._c10d_functional_autograd, name),
                name,
            )

    def _functional_op_logs(self, dm):
        prefix = "_c10d_functional"
        return [
            call.log
            for call in dm.logs
            if isinstance(call, _OpCall) and call.op.namespace.startswith(prefix)
        ]

    def test_wait_and_wrap_outputs_hashed(self):
        x = torch.arange(1, 5, dtype=torch.float32)
        group = dist.group.WORLD

        with DebugMode() as dm, DebugMode.log_tensor_hashes(hash_inputs=True):
            gathered = _functional_collectives.all_gather_single(x + 1, 0, group)
            gathered.wait().mul(2)

        self.assertExpectedInline(
            dm.debug_string(),
            """\
    aten::add.Tensor(t: f32[4], 1)  ->  t: f32[4]  # {'input_hash': ((10.0, None), {}), 'hash': 14.0}
    _c10d_functional::all_gather_into_tensor(t: f32[4], 2, 0)  ->  t: f32[8]
    _c10d_functional::_wrap_tensor_autograd(t: f32[8])  ->  t: f32[8]  # {'hash': 28.0}
    _c10d_functional::wait_tensor(t: f32[8])  ->  t: f32[8]  # {'hash': 28.0}
    aten::mul.Tensor(t: f32[8], 2)  ->  t: f32[8]  # {'input_hash': ((28.0, None), {}), 'hash': 56.0}""",
        )

    def test_wrap_tensor_autograd_hashed(self):
        x = torch.arange(1, 5, dtype=torch.float32)

        with DebugMode() as dm, DebugMode.log_tensor_hashes():
            out = _functional_collectives.all_reduce(x, "sum", dist.group.WORLD)

        # hashing the AsyncCollectiveTensor waits on it, without an explicit wait_tensor
        self.assertTrue(out.completed)
        self.assertEqual(self._functional_op_logs(dm), [{}, {"hash": 20.0}])

    @parametrize("hash_inputs", [False, True])
    @parametrize(
        "namespace,collective,args,expected_hash",
        [
            ("_c10d_functional", "all_reduce", ("sum",), 20.0),
            ("_c10d_functional", "all_reduce_", ("sum",), 20.0),
            ("_c10d_functional", "all_gather_into_tensor", (2,), 20.0),
            ("_c10d_functional", "reduce_scatter_tensor", ("sum", 2), 6.0),
            ("_c10d_functional", "all_to_all_single", ([2, 2], [2, 2]), 6.0),
            ("_c10d_functional", "broadcast", (0,), 10.0),
            ("_c10d_functional_autograd", "all_gather_into_tensor", (2,), 20.0),
        ],
        name_fn=lambda namespace, collective, args, expected_hash: (
            f"{namespace.removeprefix('_c10d_')}_{collective}"
        ),
    )
    def test_only_wait_tensor_hashed(
        self, namespace, collective, args, expected_hash, hash_inputs
    ):
        x = torch.arange(1, 5, dtype=torch.float32)

        with DebugMode() as dm, DebugMode.log_tensor_hashes(hash_inputs=hash_inputs):
            ops = getattr(torch.ops, namespace)
            out = getattr(ops, collective)(x, *args, dist.group.WORLD.group_name)
            torch.ops._c10d_functional.wait_tensor(out)

        self.assertEqual(self._functional_op_logs(dm), [{}, {"hash": expected_hash}])

    def test_only_wait_tensors_hashed(self):
        ops = torch.ops._c10d_functional
        tensors = [torch.ones(2), torch.full((3,), 2.0)]

        with DebugMode() as dm, DebugMode.log_tensor_hashes(hash_inputs=True):
            outs = ops.all_reduce_coalesced(tensors, "sum", dist.group.WORLD.group_name)
            ops.wait_tensors(outs)

        self.assertEqual(self._functional_op_logs(dm), [{}, {"hash": [4.0, 12.0]}])

    def test_legacy_namespace_only_wait_hashed(self):
        # inference_mode bypasses CompositeImplicitAutograd, so the legacy ops reach DebugMode
        legacy = torch.ops.c10d_functional
        x = torch.arange(1, 5, dtype=torch.float32)

        with (
            torch.inference_mode(),
            DebugMode() as dm,
            DebugMode.log_tensor_hashes(hash_inputs=True),
        ):
            out = legacy.all_reduce(x, "sum", "", [0, 1], 2)
            legacy.wait_tensor(out)

        logs = [
            call.log
            for call in dm.logs
            if isinstance(call, _OpCall) and call.op.namespace == "c10d_functional"
        ]
        self.assertEqual(logs, [{}, {"hash": 20.0}])


class TestDTensorDebugModeCollectives(MultiProcessTestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @property
    def world_size(self):
        return 2  # Need at least 2 ranks for collectives

    def setUp(self):
        super().setUp()
        self._spawn_processes()

    def _init_process_group(self, device_type):
        """Initialize the accelerator process group for each spawned process."""
        try:
            backend = dist.get_default_backend_for_device(device_type)
        except ValueError as exc:
            self.skipTest(str(exc))
        if not dist.is_backend_available(backend):
            self.skipTest(f"Backend {backend} is unavailable")

        torch.get_device_module(device_type).set_device(self.rank)
        store = dist.FileStore(self.file_name, self.world_size)
        dist.init_process_group(
            backend,
            world_size=self.world_size,
            rank=self.rank,
            store=store,
        )
        self.device = torch.device(device_type, self.rank)

    def _destroy_process_group(self):
        """Destroy the process group."""
        dist.destroy_process_group()

    def tearDown(self):
        super().tearDown()
        try:
            os.remove(self.file_name)
        except OSError:
            pass

    @skip_if_lt_x_gpu(2)
    def test_allgather_base(self, device):
        self._init_process_group(torch.device(device).type)
        tensor = torch.ones(10, 10, device=self.device) * (self.rank + 1)
        # Output size must be world_size * input_size
        output_tensor = torch.zeros(10 * self.world_size, 10, device=self.device)

        with DebugMode() as debug_mode, DebugMode.log_tensor_hashes(hash_inputs=True):
            dist.all_gather_single(output_tensor, tensor)

        self.assertTrue("c10d::_allgather_base_" in debug_mode.debug_string())

        hash_ = lambda x: norm_hash_fn(x, use_scalar=True)  # noqa: E731

        self.assertEqual(debug_mode.operators[-1].log["hash"][0], hash_(output_tensor))

        # Verify each rank's contribution
        for i in range(self.world_size):
            expected_slice = torch.ones(10, 10, device=self.device) * (i + 1)
            self.assertEqual(output_tensor[i * 10 : (i + 1) * 10], expected_slice)

        self._destroy_process_group()

    @skip_if_lt_x_gpu(2)
    def test_allgather_base_async_op(self, device):
        """Test all_gather_into_tensor with async_op=True."""
        self._init_process_group(torch.device(device).type)
        tensor = torch.ones(10, 10, device=self.device) * (self.rank + 1)
        # Output size must be world_size * input_size
        output_tensor = torch.zeros(10 * self.world_size, 10, device=self.device)

        with DebugMode() as debug_mode, DebugMode.log_tensor_hashes(hash_inputs=True):
            # Call with async_op=True returns a work handle
            work = dist.all_gather_single(output_tensor, tensor, async_op=True)
            # Wait for the async operation to complete
            work.wait()

        self.assertTrue("c10d::_allgather_base_" in debug_mode.debug_string())
        hash_ = lambda x: norm_hash_fn(x, use_scalar=True)  # noqa: E731

        # TODO: the output hash not correct for async op, we should either not log the hash
        # or wait before logging.
        # https://github.com/pytorch/pytorch/pull/169295
        # self.assertEqual(debug_mode.operators[-1].log["hash"][0], hash_(output_tensor))
        self.assertEqual(
            debug_mode.operators[-1].log["input_hash"][0][1], hash_(tensor)
        )

        # Verify each rank's contribution
        for i in range(self.world_size):
            expected_slice = torch.ones(10, 10, device=self.device) * (i + 1)
            self.assertEqual(output_tensor[i * 10 : (i + 1) * 10], expected_slice)

        self._destroy_process_group()

    @skip_if_lt_x_gpu(2)
    def test_allgather_functional_with_async_collective_tensor(self, device):
        self._init_process_group(torch.device(device).type)
        tensor = torch.ones(10, 10, device=self.device) * (self.rank + 1)

        # Use functional collectives which return AsyncCollectiveTensor
        with DebugMode() as debug_mode, DebugMode.log_tensor_hashes():
            result = _functional_collectives.all_gather_single(
                tensor, gather_dim=0, group=dist.group.WORLD
            )

        result = result.wait()
        hash_ = lambda x: norm_hash_fn(x, use_scalar=True)  # noqa: E731

        # the all_gather output isn't ready until the wait; the wrapper hashes it after waiting
        def op_logs(op):
            return [
                call.log
                for call in debug_mode.operators
                if isinstance(call, _OpCall) and call.op == op
            ]

        funcol = torch.ops._c10d_functional
        self.assertEqual(op_logs(funcol.all_gather_into_tensor.default), [{}])
        self.assertEqual(
            op_logs(funcol._wrap_tensor_autograd.default), [{"hash": hash_(result)}]
        )

        self.assertTrue(
            "_c10d_functional::all_gather_into_tensor" in debug_mode.debug_string()
        )

        # Verify the result shape - should be world_size times bigger
        self.assertEqual(result.shape[0], tensor.shape[0] * self.world_size)
        # Verify each rank's contribution
        for i in range(self.world_size):
            expected_slice = torch.ones(10, 10, device=self.device) * (i + 1)
            self.assertEqual(result[i * 10 : (i + 1) * 10], expected_slice)

        self._destroy_process_group()


instantiate_parametrized_tests(TestDebugModeFunctionalCollectives)
instantiate_device_type_tests(
    TestDTensorDebugMode,
    globals(),
    except_for=["cpu"],
    allow_xpu=True,
)
instantiate_device_type_tests(
    TestDTensorDebugModeCollectives,
    globals(),
    except_for=["cpu"],
    allow_xpu=True,
)


if __name__ == "__main__":
    run_tests()
