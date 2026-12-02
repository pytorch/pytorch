# Owner(s): ["module: inductor"]
from dataclasses import dataclass

from torch._inductor.template_fusion_heuristic import (
    fusion_penalty,
    order_choices_for_fusion,
    parse_choice_knobs,
    skip_fusion_by_gate,
)
from torch.testing._internal.common_utils import run_tests, TestCase


@dataclass(frozen=True)
class FakeChoice:
    name: str
    description: str
    fusible: bool = True


def desc(**kw):
    base = dict(
        BLOCK_M=128,
        BLOCK_N=128,
        BLOCK_K=64,
        DATA_PARTITION_FACTOR=1,
        EPILOGUE_SUBTILE=2,
    )
    base.update(kw)
    base.setdefault("num_stages", 3)
    base.setdefault("num_warps", 8)
    return ", ".join(f"{k}={v!r}" for k, v in base.items())


class TestTemplateFusionHeuristic(TestCase):
    def test_parse_and_penalty(self):
        knobs = parse_choice_knobs(
            "ACC_TYPE='tl.float32', BLOCK_M=256, TWO_CTAS=True, num_warps=4"
        )
        self.assertEqual(
            knobs,
            {
                "ACC_TYPE": "tl.float32",
                "BLOCK_M": 256,
                "TWO_CTAS": True,
                "num_warps": 4,
            },
        )
        self.assertEqual(fusion_penalty(parse_choice_knobs(desc())), 1.0)
        self.assertAlmostEqual(
            fusion_penalty(
                parse_choice_knobs(desc(DATA_PARTITION_FACTOR=2, num_warps=4))
            ),
            1.3**2,
        )
        self.assertAlmostEqual(
            fusion_penalty(parse_choice_knobs(desc(BLOCK_M=64, num_stages=1))), 0.95**2
        )

    def test_order_keeps_raw_top_first(self):
        raw_top = FakeChoice("raw_top", desc(DATA_PARTITION_FACTOR=2, num_warps=4))
        taxed = FakeChoice("taxed", desc(BLOCK_M=256))
        clean = FakeChoice("clean", desc())
        not_fusible = FakeChoice("extern", "", fusible=False)
        timings = [(not_fusible, 0.5), (raw_top, 1.0), (taxed, 1.05), (clean, 1.2)]
        ordered = order_choices_for_fusion(timings, lambda c: c.fusible)
        # raw top stays first; clean (1.2) beats taxed (1.05 * 1.3); non-fusible goes last
        self.assertEqual(
            [c.name for c, _ in ordered], ["raw_top", "clean", "taxed", "extern"]
        )

    def test_gate(self):
        self.assertFalse(skip_fusion_by_gate(0.8, 0.2, 0.0))
        self.assertTrue(skip_fusion_by_gate(0.8, 0.2, 0.7))
        self.assertFalse(skip_fusion_by_gate(0.5, 0.5, 0.7))


if __name__ == "__main__":
    run_tests()
