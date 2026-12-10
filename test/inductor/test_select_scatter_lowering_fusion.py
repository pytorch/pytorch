# Owner(s): ["module: inductor"]

import unittest
from unittest import mock

import torch
from torch._inductor import config, lowering
from torch._inductor.fx_passes.reinplace import _fuse_select_scatter_chains
from torch._inductor.graph import GraphLowering
from torch._inductor.lowering import grouped_select_scatter, user_lowerings
from torch._inductor.test_case import TestCase
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.proxy_tensor import make_fx
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
)
from torch.testing._internal.inductor_utils import HAS_CUDA_AND_TRITON


@unittest.skipUnless(HAS_CUDA_AND_TRITON, "requires CUDA and Triton")
class TestGroupedSelectScatter(TestCase):
    hw_classification = HardwareClassification.CUDA

    def test_group_computed_rows(self):
        def fn(base, *rows):
            for i, row in enumerate(rows):
                base = torch.select_scatter(base, row + 1, 0, 2 * i + 1)
            return base

        base = torch.randn(33, 8193, device="cuda")
        rows = [torch.randn_like(base[0]) for _ in range(16)]
        original = base.clone()
        expected = fn(base, *rows)
        group_sizes = []
        register = GraphLowering.register_operation_list

        def record(graph, names):
            if (
                graph.current_node is not None
                and graph.current_node.target is grouped_select_scatter
            ):
                group_sizes.append(len(names))
            return register(graph, names)

        with (
            config.patch(force_disable_caches=True),
            mock.patch.object(GraphLowering, "register_operation_list", record),
        ):
            actual = torch.compile(fn, fullgraph=True)(base, *rows)

        # The 16 computed rows and the 17 untouched intervals share an output.
        self.assertEqual(group_sizes, [33])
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

        base = torch.randint(100, (33, 4096), device="cuda")
        row = torch.randint_like(base[0], 100)
        expected, expected_src = fn(base, row)
        actual, src = torch.compile(fn, fullgraph=True)(base, row)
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
        with (
            config.patch(force_disable_caches=True),
            mock.patch.object(
                lowering,
                "_masked_grouped_select_scatter",
                wraps=lowering._masked_grouped_select_scatter,
            ) as masked,
        ):
            actual = torch.compile(fn, fullgraph=True)(base, *rows)
        masked.assert_called_once()
        self.assertEqual(actual.view(torch.int32), expected, atol=0, rtol=0)


@instantiate_parametrized_tests
class TestGroupedSelectScatterMatcher(TestCase):
    hw_classification = HardwareClassification.GENERIC

    @parametrize(
        "h,w,count,dtype,expected",
        [
            (2, 512, 2, torch.float32, "native"),  # 1024 elements
            (5, 205, 2, torch.float32, "masked"),  # 1025 elements
            (3, 21845, 2, torch.float32, "masked"),  # 65535 elements
            (2, 32768, 2, torch.float32, "segmented"),  # 65536 elements
            (33, 4095, 17, torch.float32, "native"),
            (33, 4096, 17, torch.float32, "segmented"),
            (33, 4095, 16, torch.int64, "native"),
            (33, 4096, 16, torch.int64, "segmented"),
        ],
    )
    def test_strategy_boundaries(self, h, w, count, dtype, expected):
        def fn(base, row):
            for i in range(count):
                base = torch.select_scatter(base, row, 0, i)
            return base

        with FakeTensorMode():
            base = torch.empty(h, w, dtype=dtype, device="cuda")
            row = torch.empty(w, dtype=dtype, device="cuda")
            graph = make_fx(fn)(base, row).graph
        with mock.patch(
            "torch._inductor.codegen.common.has_backend_feature", return_value=True
        ):
            _fuse_select_scatter_chains(graph)
        self.assertEqual(
            len(graph.find_nodes(op="call_function", target=grouped_select_scatter)),
            int(expected != "native"),
        )
        self.assertEqual(
            lowering._grouped_select_scatter_strategy(h * w, w, count, dtype),
            expected,
        )

    @parametrize(
        "case",
        [
            "match",
            "tiny",
            "duplicate",
            "live",
            "mutation",
            "stream",
            "fallback",
            "disabled",
            "fallback_by_default",
            "user_lowering",
            "no_foreach",
            "consumer",
        ],
    )
    def test_matcher_boundaries(self, case):
        def fn(base, row):
            out = base
            for i in range(16):
                index = 1 if case == "duplicate" and i == 15 else 2 * i + 1
                out = torch.select_scatter(out, row, 0, index)
                if i == 0:
                    first = out
                    if case == "mutation":
                        row.add_(1)
            if case == "consumer":
                return out.sin()
            return (first, out) if case == "live" else out

        with FakeTensorMode():
            width = 4 if case == "tiny" else 8193
            base = torch.empty(33, width, device="cuda")
            row = torch.empty(width, device="cuda")
            graph = make_fx(fn)(base, row).graph
        scatters = graph.find_nodes(
            op="call_function", target=torch.ops.aten.select_scatter.default
        )
        if case == "stream":
            scatters[-1].meta["custom"] = {"stream": 1}
        elif case == "fallback":
            scatters[-1].meta["should_fallback"] = True
        overrides = (
            {torch.ops.aten.select_scatter.default: mock.Mock()}
            if case == "user_lowering"
            else {}
        )
        with (
            mock.patch.dict(user_lowerings, overrides),
            mock.patch(
                "torch._inductor.codegen.common.has_backend_feature",
                return_value=case != "no_foreach",
            ),
            config.patch(
                group_select_scatter=case != "disabled",
                fallback_by_default=case == "fallback_by_default",
            ),
        ):
            _fuse_select_scatter_chains(graph)
        graph.lint()
        self.assertEqual(
            len(graph.find_nodes(op="call_function", target=grouped_select_scatter)),
            int(case == "match"),
        )


if __name__ == "__main__":
    run_tests()
