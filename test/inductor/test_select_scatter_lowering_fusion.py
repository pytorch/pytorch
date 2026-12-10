# Owner(s): ["module: inductor"]

import unittest
from unittest import mock

import torch
from torch._inductor import config, metrics
from torch._inductor.fx_passes.reinplace import _fuse_select_scatter_chains
from torch._inductor.lowering import grouped_select_scatter, user_lowerings
from torch._inductor.test_case import TestCase
from torch._inductor.utils import run_and_get_code
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.proxy_tensor import make_fx
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
)
from torch.testing._internal.inductor_utils import HAS_CUDA_AND_TRITON


@unittest.skipUnless(
    HAS_CUDA_AND_TRITON and torch.version.hip is None, "requires NVIDIA CUDA and Triton"
)
class TestGroupedSelectScatter(TestCase):
    hw_classification = HardwareClassification.CUDA

    def setUp(self):
        super().setUp()
        metrics.reset()

    def test_group_computed_rows(self):
        def fn(base, *rows):
            for i, row in enumerate(rows):
                base = torch.select_scatter(base, row + 1, 0, 2 * i + 1)
            return base

        base = torch.randn(33, 8193, device="cuda")
        rows = [torch.randn_like(base[0]) for _ in range(16)]
        original = base.clone()
        expected = fn(base, *rows)
        with config.patch(force_disable_caches=True, comprehensive_padding=True):
            actual, (code,) = run_and_get_code(
                torch.compile(fn, fullgraph=True), base, *rows
            )

        self.assertEqual(metrics.generated_kernel_count, 1)
        self.assertEqual(metrics.num_comprehensive_padding, 0)
        self.assertEqual(code.count("empty_strided_cuda("), 1)
        self.assertNotIn("reinterpret_tensor(", code)
        self.assertIn("triton_for_", code)
        self.assertNotIn("out_ptr1", code)
        self.assertEqual(actual, expected, atol=0, rtol=0)
        self.assertEqual(actual.stride(), expected.stride())
        actual.zero_()
        self.assertEqual(base, original, atol=0, rtol=0)

    def test_reused_source_returned_to_caller(self):
        def fn(base, row):
            returned = row + 1
            internal = row.square() + row.abs() - 2
            for i in range(16):
                src = returned if i % 2 else internal
                base = torch.select_scatter(base, src, 0, 2 * i + 1)
            return base, returned

        base = torch.randint(100, (33, 4096), device="cuda", dtype=torch.float32)
        row = torch.randint_like(base[0], 100)
        expected, expected_src = fn(base, row)
        with config.patch(force_disable_caches=True):
            (actual, src), (code,) = run_and_get_code(
                torch.compile(fn, fullgraph=True), base, row
            )
        # One producer for the returned row, then one grouped output writer.
        self.assertEqual(metrics.generated_kernel_count, 2)
        self.assertEqual(code.count("empty_strided_cuda("), 2)
        self.assertIn("triton_for_", code)
        self.assertNotIn("reinterpret_tensor(", code)
        self.assertEqual(actual, expected, atol=0, rtol=0)
        self.assertEqual(src, expected_src, atol=0, rtol=0)
        src.add_(10)
        self.assertEqual(actual, expected, atol=0, rtol=0)

    def test_nan_payload_and_signed_zero(self):
        def fn(base, *rows):
            for i, src in enumerate(rows):
                base = torch.select_scatter(base, src, 0, 2 * i + 1)
            return base

        width = 1024
        # Construct the bits directly so both NaN payloads and the sign of zero survive.
        bits = torch.tensor(
            [0x7FC00001, 0x7FC02345, -(2**31), 0], device="cuda", dtype=torch.int32
        )
        base = bits.repeat(33, width // 4).view(torch.float32)
        rows = []
        for i in range(16):
            src = bits.roll(1).repeat(width // 4)
            src[1::4] += i + 1
            rows.append(src.view(torch.float32))

        expected = fn(base, *rows).view(torch.int32)
        with config.patch(force_disable_caches=True):
            actual = torch.compile(fn, fullgraph=True)(base, *rows)
        self.assertEqual(actual.view(torch.int32), expected, atol=0, rtol=0)


@instantiate_parametrized_tests
class TestGroupedSelectScatterMatcher(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_invalid_lowering_arguments(self):
        base = mock.Mock()
        base.get_size.return_value = (5, 2)
        for indices in ([1, 1], [1], [0, 1, 2], [-1, 0], [1, 5]):
            with self.assertRaisesRegex(AssertionError, "distinct in-bounds"):
                grouped_select_scatter(base, [None, None], 0, indices)

    @parametrize(
        "case",
        [
            "match",
            "singleton",
            "long",
            "unsupported_dtype",
            "duplicate",
            "live",
            "mutation",
            "rng",
            "noncontiguous",
            "offset",
            "oversized",
            "reads_base",
            "stream",
            "ancestor_stream",
            "mempool",
            "annotation",
            "rocm",
            "tensor_descriptor",
            "fallback",
            "fallback_to_eager",
            "disabled",
            "fallback_by_default",
            "user_lowering",
            "consumer",
        ],
    )
    def test_matcher_boundaries(self, case):
        def fn(base, row):
            if case == "reads_base":
                row = row + base[0]
            elif case == "ancestor_stream":
                row = row.sin().abs()
            out = base
            if case == "long":
                for i in range(33):
                    out = torch.select_scatter(out, row, 0, i)
                return out
            for i in range(16):
                index = -32 if case == "duplicate" and i == 15 else 2 * i + 1
                out = torch.select_scatter(out, row, 0, index)
                if i == 0:
                    first = out
                    if case == "mutation":
                        row.add_(1)
                    elif case == "rng":
                        row = torch.rand_like(row)
            if case == "consumer":
                return out.sin()
            return (first, out) if case == "live" else out

        with FakeTensorMode():
            width = 1 if case == "singleton" else 8193
            if case == "noncontiguous":
                base = torch.empty(width, 33, device="cuda").t()
            elif case in ("offset", "oversized"):
                storage = torch.empty(34, width, device="cuda")
                base = storage[1:] if case == "offset" else storage[:-1]
            else:
                base = torch.empty(33, width, device="cuda")
            row = torch.empty(width, device="cuda")
            if case == "unsupported_dtype":
                base, row = base.double(), row.double()
            graph = make_fx(fn)(base, row).graph
        scatters = graph.find_nodes(
            op="call_function", target=torch.ops.aten.select_scatter.default
        )
        if case == "match":
            scatters[0].stack_trace = "first update"
            scatters[-1].stack_trace = "last update"
        elif case == "stream":
            scatters[-1].meta["custom"] = {"stream": 1}
        elif case == "ancestor_stream":
            (ancestor,) = graph.find_nodes(
                op="call_function", target=torch.ops.aten.sin.default
            )
            ancestor.meta["custom"] = {"stream": 1}
        elif case == "mempool":
            scatters[-1].meta["custom"] = {"mempool": 1}
        elif case == "annotation":
            # Unrelated tensor annotations must never participate in equality.
            scatters[0].meta["custom"] = {"tag": torch.zeros(2)}
            scatters[1].meta["custom"] = {"tag": torch.ones(2)}
            scatters[-1].meta["custom"] = {"stream": 0}
        elif case == "fallback":
            scatters[-1].meta["should_fallback"] = True
        elif case == "fallback_to_eager":
            scatters[-1].meta["custom"] = {"fallback_to_eager": True}
        overrides = (
            {torch.ops.aten.select_scatter.default: mock.Mock()}
            if case == "user_lowering"
            else {}
        )
        with (
            mock.patch.dict(user_lowerings, overrides),
            mock.patch.object(torch.version, "hip", "test" if case == "rocm" else None),
            config.patch("trace.provenance_tracking_level", 1),
            config.patch("triton.use_tensor_descriptor", case == "tensor_descriptor"),
            config.patch(
                group_select_scatter=case != "disabled",
                fallback_by_default=case == "fallback_by_default",
            ),
        ):
            _fuse_select_scatter_chains(graph)
        graph.lint()
        grouped = graph.find_nodes(op="call_function", target=grouped_select_scatter)
        self.assertEqual(len(grouped), int(case in ("match", "annotation")))
        if case == "match":
            self.assertEqual(
                [source.name for source in grouped[0].meta["from_node"]],
                [node.name for node in scatters],
            )
            self.assertIn("first update", grouped[0].stack_trace)
            self.assertIn("last update", grouped[0].stack_trace)


if __name__ == "__main__":
    run_tests()
