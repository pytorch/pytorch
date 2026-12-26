# Owner(s): ["module: benchmark"]

import sys
from pathlib import Path
from unittest import mock

from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    TestCase,
)


OP_BENCH = Path(__file__).resolve().parents[1] / "benchmarks" / "operator_benchmark"
with mock.patch.object(sys, "path", [str(OP_BENCH), *sys.path]):
    import benchmark_core
    import benchmark_runner


@instantiate_parametrized_tests
class TestOperatorBenchmark(TestCase):
    hw_classification = HardwareClassification.GENERIC

    @parametrize("method", ["run_forward", "run_compile_forward", "run_backward"])
    def test_cuda_event_latency(self, method):
        argv = ["opbench", "--cuda-events", "--iterations", "4"]
        if method == "run_compile_forward":
            argv.append("--use-compile")
        with mock.patch.object(sys, "argv", argv):
            runner = benchmark_core.BenchmarkRunner(benchmark_runner.parse_args())
        case = mock.Mock()
        case.test_config = benchmark_core.TestConfig(
            "add_cuda", "device: cuda", "short", method == "run_backward"
        )
        case.op_bench.inputs = {}
        start, end = mock.Mock(), mock.Mock()
        start.elapsed_time.side_effect = [10.0, 2.0]  # warmup, then 2 ms for 4 ops
        with (
            mock.patch("torch.cuda.Event", side_effect=[start, end]),
            mock.patch("torch.cuda.synchronize"),
        ):
            launch = runner._get_launch_func(case)
            launch(case, runner.args.warmup_iterations, False)
            latency_us, _ = runner._measure_metrics(launch, case, runner.iters, False)

        op = getattr(case, method)
        op.assert_called_with(4, print_per_iter=False, gpu_sync=False)
        self.assertEqual(end.synchronize.call_count, 2)
        self.assertEqual(latency_us, 500.0)
        self.assertEqual(runner._result_name(case), "add_cuda_CUDA_EVENTS")


if __name__ == "__main__":
    run_tests()
