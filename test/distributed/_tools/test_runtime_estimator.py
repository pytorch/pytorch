# Owner(s): ["oncall: distributed"]
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, cast
from unittest import mock

import torch
from torch import nn, optim
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
from torch.distributed._tools.runtime_estimator import RuntimeEstimator
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import (
    HardwareClassification,
    run_tests,
    TestCase,
)
from torch.testing._internal.distributed._tensor.common_dtensor import (
    ModelArgs,
    Transformer,
)


@dataclass
class ConvArgs:
    image_size: int
    num_classes: int


class SimpleCNN(nn.Module):
    def __init__(self, conv_args: ConvArgs):
        super().__init__()
        image_size = conv_args.image_size
        num_classes = conv_args.num_classes
        self.image_size = image_size
        self.conv1 = nn.Conv2d(3, 32, kernel_size=5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=5)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3)
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3)
        self.fc1_size = self._calculate_fc1_size()
        self.fc1 = nn.Linear(self.fc1_size, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, num_classes)

    def _calculate_fc1_size(self):
        size = self.image_size
        size = (size - 5 + 1) // 2  # conv1 and pool
        size = (size - 5 + 1) // 2  # conv2 and pool
        size = size - 3 + 1  # conv3
        size = (size - 3 + 1) // 2  # conv4 and pool
        return 512 * size * size

    def forward(self, x):
        x = self.pool(nn.functional.relu(self.conv1(x)))
        x = self.pool(nn.functional.relu(self.conv2(x)))
        x = nn.functional.relu(self.conv3(x))
        x = self.pool(nn.functional.relu(self.conv4(x)))
        x = x.view(-1, self.fc1_size)
        x = nn.functional.relu(self.fc1(x))
        x = nn.functional.relu(self.fc2(x))
        x = self.fc3(x)
        return x


class TestRuntimeEstimator(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    def _train_step(
        self,
        model: nn.Module,
        optimizer: optim.Optimizer,
        inp: torch.Tensor,
    ):
        out = model(inp)
        loss = out.sum()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

    def _measure_actual_time(
        self,
        func: Callable,
        args: tuple[Any, ...],
        device: str,
    ) -> float:
        warmup_iters, actual_iters = 2, 5
        device_module = torch.get_device_module(device)
        start_event = device_module.Event(enable_timing=True)
        end_event = device_module.Event(enable_timing=True)
        for _ in range(warmup_iters):
            func(*args)
        start_event.record()
        for _ in range(actual_iters):
            func(*args)
        end_event.record()
        torch.accelerator.synchronize()
        measured_time = start_event.elapsed_time(end_event) / actual_iters
        return measured_time

    def _runtime_estimate(
        self,
        estimate_mode: str,
        func: Callable,
        args: tuple[Any, ...],
    ) -> float:
        # Optimizer init step
        func(*args)
        runtime_estimator = RuntimeEstimator()
        with runtime_estimator(estimate_mode_type=estimate_mode):
            func(*args)
        return runtime_estimator.total_runtime

    def _init_model_and_args(
        self,
        model_type: str,
        model_args: ConvArgs | ModelArgs,
        bsz: int,
        device: str,
    ) -> tuple[nn.Module, optim.Optimizer, torch.Tensor]:
        dev = torch.device(device)
        if model_type == "Transformer":
            model_args = cast(ModelArgs, model_args)
            with torch.device(dev):
                model = Transformer(model_args)
            optimizer = optim.Adam(model.parameters(), lr=1e-2, foreach=True)
            inp = torch.randint(
                0, model_args.vocab_size, (bsz, model_args.max_seq_len), device=dev
            )
        elif model_type == "CNN":
            model_args = cast(ConvArgs, model_args)
            with torch.device(dev):
                model = SimpleCNN(model_args)
            optimizer = optim.SGD(model.parameters(), lr=1e-2, foreach=True)
            inp = torch.randn(
                bsz, 3, model_args.image_size, model_args.image_size, device=dev
            )
        else:
            raise NotImplementedError("Only Transformer and CNN is supported")
        return (model, optimizer, inp)

    def test_transformer_runtime(self, device):
        """Runs a basic GPT-2 model"""
        vocab_size = 8192
        bsz, seq_len = 8, 1024
        model_args = ModelArgs(
            n_layers=4,
            n_heads=12,
            vocab_size=vocab_size,
            max_seq_len=seq_len,
            dim=768,
            dropout_p=0.1,
        )

        args = self._init_model_and_args("Transformer", model_args, bsz, device)
        actual_runtime = self._measure_actual_time(self._train_step, args, device)
        with FakeTensorMode():
            fake_args = self._init_model_and_args(
                "Transformer", model_args, bsz, device
            )
            benchmark_estimate = self._runtime_estimate(
                "operator-level-benchmark", self._train_step, fake_args
            )
            roofline_estimate = self._runtime_estimate(
                "operator-level-cost-model", self._train_step, fake_args
            )
        benchmark_accuracy = actual_runtime / benchmark_estimate
        roofline_accuracy = actual_runtime / roofline_estimate
        print(
            f"Actual: {actual_runtime} Benchmark Estimate: {benchmark_estimate} Accuracy: {benchmark_accuracy}"
            f"\n Actual: {actual_runtime} Roofline Estimatee: {roofline_estimate} Accuracy: {roofline_accuracy}"
        )
        # No accuracy check for benchmark in CI as it is highly variable
        # self.assertAlmostEqual(benchmark_accuracy, 1.0, delta=0.2)
        # self.assertAlmostEqual(roofline_accuracy, 1.0, delta=0.3)

    def test_conv_model_runtime(self, device):
        """Runs a simple CNN model"""
        num_classes = 100
        bsz, img_sz = 256, 128
        model_args = ConvArgs(img_sz, num_classes)
        args = self._init_model_and_args("CNN", model_args, bsz, device)
        actual_runtime = self._measure_actual_time(self._train_step, args, device)
        with FakeTensorMode():
            fake_args = self._init_model_and_args("CNN", model_args, bsz, device)
            benchmark_estimate = self._runtime_estimate(
                "operator-level-benchmark", self._train_step, fake_args
            )
            roofline_estimate = self._runtime_estimate(
                "operator-level-cost-model", self._train_step, fake_args
            )
        benchmark_accuracy = actual_runtime / benchmark_estimate
        roofline_accuracy = actual_runtime / roofline_estimate
        print(
            f"Actual: {actual_runtime} Benchmark Estimate: {benchmark_estimate} Accuracy: {benchmark_accuracy}\n"
            f"Actual: {actual_runtime} Roofline Estimatee: {roofline_estimate} Accuracy: {roofline_accuracy}"
        )
        # No accuracy check for benchmark in CI as it is highly variable
        # self.assertAlmostEqual(benchmark_accuracy, 1.0, delta=0.2)
        # self.assertAlmostEqual(roofline_accuracy, 1.0, delta=0.4)


class _NotMeasurable(NotImplementedError):
    """Unmeasurable path marker, so a stray NotImplementedError cannot match."""


class TestRuntimeEstimatorDeviceSelection(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_prefers_accelerator_operand(self):
        measured, has_tensor_operands = RuntimeEstimator._select_measured_device(
            [torch.device("cpu"), torch.device("cuda:1")]
        )
        self.assertEqual(measured, torch.device("cuda:1"))
        self.assertTrue(has_tensor_operands)

    def test_cpu_and_meta_only_operands_are_not_selected(self):
        for device in (torch.device("cpu"), torch.device("meta")):
            measured, has_tensor_operands = RuntimeEstimator._select_measured_device(
                [device]
            )
            self.assertIsNone(measured)
            self.assertTrue(has_tensor_operands)

    def test_no_tensor_operands(self):
        measured, has_tensor_operands = RuntimeEstimator._select_measured_device([])
        self.assertIsNone(measured)
        self.assertFalse(has_tensor_operands)

    def test_calls_device_module_with_supported_signature(self):
        def with_device(device=None):
            return ("with_device", device)

        def without_device():
            return ("without_device",)

        self.assertEqual(
            RuntimeEstimator._call_with_optional_device(with_device, "dev"),
            ("with_device", "dev"),
        )
        self.assertEqual(
            RuntimeEstimator._call_with_optional_device(without_device, "dev"),
            ("without_device",),
        )

    def test_cpu_operands_do_not_create_accelerator_events(self):
        self._assert_no_accelerator_events(torch.zeros(4))

    def test_meta_operands_do_not_create_accelerator_events(self):
        self._assert_no_accelerator_events(torch.zeros(4, device="meta"))

    def _assert_no_accelerator_events(self, tensor):
        device_module = mock.Mock()
        not_measurable = _NotMeasurable("cpu/meta-only operands are not measurable")
        with (
            mock.patch.object(
                RuntimeEstimator, "fake_mode", FakeTensorMode(), create=True
            ),
            mock.patch.object(
                torch.accelerator,
                "current_accelerator",
                return_value=torch.device("cuda"),
            ),
            mock.patch("torch.get_device_module", return_value=device_module),
        ):
            with self.assertRaisesRegex(_NotMeasurable, "cpu/meta-only"):
                RuntimeEstimator._maybe_run_and_benchmark_fallback_kernel(
                    torch.ops.aten.neg.default,
                    (tensor,),
                    {},
                    not_measurable,
                )
        device_module.Event.assert_not_called()

    def test_elapsed_time_failure_records_zero_runtime(self):
        event = mock.Mock()
        event.elapsed_time.side_effect = RuntimeError("events not completed")
        device_module = mock.Mock()
        device_module.Event.return_value = event
        with FakeTensorMode() as fake_mode:
            fake = torch.randn(4)
            with (
                mock.patch.object(
                    RuntimeEstimator, "fake_mode", fake_mode, create=True
                ),
                mock.patch.object(
                    RuntimeEstimator,
                    "_select_measured_device",
                    return_value=(torch.device("cuda:0"), True),
                ),
                mock.patch("torch.get_device_module", return_value=device_module),
            ):
                res, mean_op_time = RuntimeEstimator._benchmark_estimate(
                    torch.ops.aten.neg.default, (fake,), {}
                )
        self.assertEqual(mean_op_time, 0.0)
        self.assertIsInstance(res, FakeTensor)
        event.elapsed_time.assert_called_once()


instantiate_device_type_tests(
    TestRuntimeEstimator, globals(), except_for="cpu", allow_xpu=True
)


if __name__ == "__main__":
    run_tests()
