# Owner(s): ["oncall: distributed"]
import io
import unittest
from contextlib import redirect_stdout

import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.distributed._tools.sac_estimator import (
    SACEstimator,
    SACGreedyOrderMeta,
    SACStats,
)
from torch.testing._internal.common_cuda import TEST_CUDA
from torch.testing._internal.common_utils import (
    HardwareClassification,
    run_tests,
    TEST_XPU,
    TestCase,
)
from torch.testing._internal.distributed._tensor.common_dtensor import (
    ModelArgs,
    Transformer,
)


device_type = (
    acc.type if (acc := torch.accelerator.current_accelerator(True)) else "cpu"
)


class TestSACEstimatorTradeoffStats(TestCase):
    """Trade-off statistics for modules whose operators cannot be measured."""

    hw_classification = HardwareClassification.GENERIC

    def _estimator_with_zero_totals(
        self, runtimes: list[float], memory: list[int]
    ) -> SACEstimator:
        estimator = SACEstimator()
        estimator.sac_mod_stats["Foo"] = SACStats(
            func_names=["aten.neg"],
            runtimes=runtimes,
            memory=memory,
            view_like_ops=[],
            rand_ops=[],
            saved_autograd_ops=[],
            inplace_ops=[],
            force_store_random=False,
        )
        estimator.sac_mod_greedy_order_meta["Foo"] = SACGreedyOrderMeta(
            recomputed_ops={0},
            stored_ops=set(),
            inplace_op_groups={},
            random_ops_group={},
            msps_meta=[],
        )
        return estimator

    def test_tradeoff_curve_with_zero_totals(self):
        """A backend that reports no runtime or memory yields empty trade-off stats."""
        for runtimes, memory in (([0.0], [32]), ([1.0], [0])):
            with self.subTest(runtimes=runtimes, memory=memory):
                estimator = self._estimator_with_zero_totals(runtimes, memory)
                estimator.pwlf_sac_tradeoff_curve()
                tradeoff_stats = estimator.sac_mod_tradeoff_stats["Foo"]
                self.assertEqual(tradeoff_stats.n_segments, 0)
                self.assertEqual(tradeoff_stats.slopes, [])
                self.assertEqual(tradeoff_stats.intercepts, [])
                self.assertEqual(tradeoff_stats.fit_breaks, [])
                self.assertEqual(tradeoff_stats.sac_runtime, sum(runtimes))
                self.assertEqual(tradeoff_stats.sac_memory, sum(memory))

    def test_display_modulewise_sac_stats_with_zero_totals(self):
        """Formatting the trade-off percentages must not divide by zero."""
        cases = (
            ([0.0], [32], r"1\.0000\s+32\s+0\.0000\s+0\.0"),
            ([1.0], [0], r"0\.0000\s+0\s+1\.0000\s+1\.0"),
        )
        for runtimes, memory, row_pattern in cases:
            with self.subTest(runtimes=runtimes, memory=memory):
                estimator = self._estimator_with_zero_totals(runtimes, memory)
                estimator.pwlf_sac_tradeoff_curve()
                with redirect_stdout(io.StringIO()) as out:
                    estimator.display_modulewise_sac_stats()
                text = out.getvalue()
                self.assertIn("Module: Foo", text)
                tradeoff = text.split("AC Trade-off for Module: Foo", 1)[1]
                rows = [
                    line for line in tradeoff.splitlines() if line.startswith("{0}")
                ]
                self.assertEqual(len(rows), 1)
                self.assertRegex(rows[0], row_pattern)


class TestSACEstimator(TestCase):
    def _sac_estimation(
        self,
        estimate_mode: str,
        model: torch.nn.Module,
        inp: torch.Tensor,
    ):
        sace = SACEstimator()
        with sace(estimate_mode_type=estimate_mode):
            loss = model(inp).sum()
        loss.backward()
        sace.pwlf_sac_tradeoff_curve(n_segments=2, save_tradeoff_graphs=False)

    @unittest.skipIf(not TEST_CUDA and not TEST_XPU, "CUDA/XPU not available")
    def test_transformer_sac_estimation(self):
        """Runs a basic GPT-2 model"""
        dev = torch.accelerator.current_device_index()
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
        with FakeTensorMode():
            with torch.device(dev):
                model = Transformer(model_args)
            inp = torch.randint(
                0, model_args.vocab_size, (bsz, model_args.max_seq_len), device=dev
            )

            self._sac_estimation("operator-level-benchmark", model, inp)
            self._sac_estimation("operator-level-cost-model", model, inp)

    @unittest.skipIf(not TEST_CUDA and not TEST_XPU, "CUDA/XPU not available")
    def test_simple_model_sac_estimation(self):
        """This test checks the correctness of view_ops, random_ops and inplace_ops"""

        class Foo(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.fc1 = torch.nn.Linear(5, 10)
                self.relu1 = torch.nn.ReLU(inplace=True)

            def forward(self, x):
                x = self.fc1(x)
                x = self.relu1(x)
                x = torch.cos_(x)
                x = torch.sin_(x)
                return x

        dev = torch.accelerator.current_device_index()
        with FakeTensorMode():
            with torch.device(dev):
                model = Foo()
            x = torch.rand((10, 5), device=dev)

            sac_estimator = SACEstimator()
            with sac_estimator(estimate_mode_type="operator-level-benchmark"):
                loss = model(x).sum()
            loss.backward()

            self.assertEqual(sac_estimator.sac_mod_stats["Foo"].view_like_ops, [0])
            self.assertEqual(sac_estimator.sac_mod_stats["Foo"].rand_ops, [])
            self.assertEqual(
                sac_estimator.sac_mod_stats["Foo"].inplace_ops, [(2, 1), (3, 1), (4, 1)]
            )


if __name__ == "__main__":
    run_tests()
