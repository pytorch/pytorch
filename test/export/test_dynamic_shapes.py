# Owner(s): ["oncall: export"]

import warnings

import torch
from torch._dynamo.test_case import run_tests, TestCase
from torch.export.dynamic_shapes import _DimHint, _DimHintType, Dim
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
)


class TestDimHint(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_dimhint_repr(self):
        hint = _DimHint(_DimHintType.DYNAMIC)
        self.assertEqual(repr(hint), "DimHint(DYNAMIC)")

        hint_with_bounds = _DimHint(_DimHintType.AUTO, min=1, max=64)
        self.assertEqual(repr(hint_with_bounds), "DimHint(AUTO, min=1, max=64)")

        non_factory_hint = _DimHint(_DimHintType.STATIC, min=16, _factory=False)
        self.assertEqual(repr(non_factory_hint), "DimHint(STATIC, min=16)")

    def test_dimhint_factory(self):
        factory = _DimHint(_DimHintType.AUTO)
        self.assertTrue(factory._factory)

        result = factory(min=8, max=32)
        self.assertEqual(result.type, _DimHintType.AUTO)
        self.assertEqual(result.min, 8)
        self.assertEqual(result.max, 32)
        self.assertFalse(result._factory)

        with self.assertRaises(TypeError) as cm:
            result(min=1, max=10)
        self.assertIn("object is not callable", str(cm.exception))

        bounded = Dim.DYNAMIC(min=4, max=16)
        self.assertEqual(repr(bounded), "DimHint(DYNAMIC, min=4, max=16)")

        with self.assertRaises(AssertionError):
            factory(min=-1)


class _Double(torch.nn.Module):
    def forward(self, x):
        return x * 2


_BATCH_SPECS = {
    "int": lambda: {"x": {0: 8}},
    "static": lambda: {"x": {0: Dim.STATIC}},
    "bounded": lambda: {"x": {0: Dim("b", min=2, max=64)}},
    "none": lambda: None,
}


def _mark_bi(x):
    torch._dynamo.mark_batch_invariant(x, 0)


@instantiate_parametrized_tests
class TestBatchInvariantExport(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def _export_dims(self, marks, spec, strict=True):
        x = torch.randn(8, 16)
        for mark in marks:
            mark(x)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ep = torch.export.export(
                _Double(), (x,), dynamic_shapes=_BATCH_SPECS[spec](), strict=strict
            )
        self.assertEqual(ep.module()(x), x * 2)
        ph = next(n for n in ep.graph.nodes if n.op == "placeholder")
        return [
            d
            if isinstance(d, int)
            else (str(d.node.expr)[0], str(ep.range_constraints.get(d.node.expr)))
            for d in ph.meta["val"].shape
        ]

    def test_mark_batch_invariant_warns(self):
        x = torch.randn(8, 16)
        _mark_bi(x)
        msg = "marked dims are exported as if unmarked"
        with self.assertWarnsRegex(UserWarning, msg):
            torch.export.export(_Double(), (x,))

    @parametrize("strict", [False, True])
    @parametrize("spec", list(_BATCH_SPECS))
    def test_mark_batch_invariant_ignored(self, strict, spec):
        expected = self._export_dims([], spec, strict)
        self.assertEqual(self._export_dims([_mark_bi], spec, strict), expected)

    @parametrize("spec", list(_BATCH_SPECS))
    @parametrize("bi_first", [False, True])
    def test_mark_unbacked_kept_with_mark_batch_invariant(self, spec, bi_first):
        def mark_unbacked(x):
            torch._dynamo.decorators.mark_unbacked(x, 0)

        marks = [_mark_bi, mark_unbacked] if bi_first else [mark_unbacked, _mark_bi]
        expected = self._export_dims([mark_unbacked], spec)
        self.assertEqual(self._export_dims(marks, spec), expected)

    @parametrize("legacy_capture", [False, True])
    @parametrize("explicit", [False, True])
    def test_batch_invariant_ignored_by_capture(self, legacy_capture, explicit):
        with torch._export.config.patch(use_legacy_dynamo_graph_capture=legacy_capture):
            expected = self._export_dims([], "none")
            marks = [_mark_bi] if explicit else []
            with torch._inductor.config.patch(batch_invariant=not explicit):
                self.assertEqual(self._export_dims(marks, "none"), expected)


if __name__ == "__main__":
    run_tests()
