# Owner(s): ["module: inductor"]
import dataclasses
import math
from dataclasses import dataclass, field
from typing import Any

from torch._inductor.template_fusion_heuristic import (
    choice_penalty,
    combined_penalty,
    fusion_penalty,
    FusionContext,
    heuristic_mode,
    order_choices_for_fusion,
    parse_choice_knobs,
    skip_fusion_by_gate,
    spill_rerank,
    spill_trigger,
)
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    TestCase,
)


@dataclass(frozen=True)
class FakeBmreq:
    n_spills: int | None = None
    kernel_name: str = "triton_blackwell_ws_persistent_tma"


@dataclass(frozen=True)
class FakeChoice:
    name: str
    description: str
    fusible: bool = True
    bmreq: Any = field(default_factory=FakeBmreq)


@dataclass
class FakeLauncher:
    n_spills: int


@dataclass
class FakeKernel:
    launchers: list


class FakeFuture:
    def __init__(self, spills=None, fails=False):
        self.spills, self.fails, self.calls = spills, fails, 0

    def result(self):
        self.calls += 1
        if self.fails:
            raise RuntimeError("fused compile failed")
        return FakeKernel([FakeLauncher(self.spills)])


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
    hw_classification = HardwareClassification.GENERIC

    def test_modes(self):
        for off in ("0", "", "off", False, None):
            self.assertIsNone(heuristic_mode(off))
        for tax in ("1", "tax", True, " TAX "):
            self.assertEqual(heuristic_mode(tax), "tax")
        for mode in ("reg", "combined", "spill", "reg_spill", "combined_spill"):
            self.assertEqual(heuristic_mode(mode), mode)
        with self.assertRaises(ValueError):
            heuristic_mode("bogus")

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

    @parametrize("mode", ["reg", "reg_spill"])
    def test_reg_penalty(self, mode):
        # DP / num_warps / BLOCK_M taxes are replaced by the accumulator-register term
        knobs = parse_choice_knobs(
            desc(BLOCK_M=256, DATA_PARTITION_FACTOR=2, num_warps=4)
        )
        self.assertAlmostEqual(
            fusion_penalty(knobs, mode), math.exp(0.3 * 256 * 128 / (4 * 32) / 255)
        )
        # the other taxes still apply
        knobs = parse_choice_knobs(desc(EPILOGUE_SUBTILE=8, num_warps=8))
        self.assertAlmostEqual(
            fusion_penalty(knobs, mode),
            1.3 * math.exp(0.3 * 128 * 128 / (8 * 32) / 255),
        )

    def test_combined_penalty(self):
        ctx = FusionContext(
            m=1024,
            n=1024,
            batch=1,
            out_bytes=2,
            epilogue_tensors=2,
            num_sms=148,
            tma_store=True,
            raw_ms={},
        )
        knobs = parse_choice_knobs(
            desc(BLOCK_M=128, BLOCK_N=128, num_warps=8, NUM_SMS=148)
        )
        # 64 tiles on 148 SMs: one partial wave (wave efficiency 64/148), 64 active CTAs, 0.01 ms per tile
        reg = math.exp(0.5 * 128 * 128 / (8 * 32) / 255)
        io = 2 * 128 * 128 * 2 * 64 / 1e-5 / 8e12
        waves = 1 + 0.35 * (1 - 64 / 148)
        self.assertAlmostEqual(
            combined_penalty(knobs, 0.01, ctx), reg * (1 + 0.5 * io) * waves
        )
        # pointer store doubles the IO coefficient; a non-persistent template (no NUM_SMS) gets the larger tail weight
        ctx_ptr = dataclasses.replace(ctx, tma_store=False)
        knobs_np = parse_choice_knobs(desc(BLOCK_M=128, BLOCK_N=128, num_warps=8))
        self.assertAlmostEqual(
            combined_penalty(knobs_np, 0.01, ctx_ptr),
            reg * (1 + 1.0 * io) * (1 + 1.0 * (1 - 64 / 148)),
        )
        # the DP / num_warps=4 / BLOCK_M=256 knob taxes don't apply in combined mode
        big = FakeChoice(
            "big",
            desc(
                BLOCK_M=256,
                BLOCK_N=128,
                num_warps=8,
                DATA_PARTITION_FACTOR=2,
                NUM_SMS=148,
            ),
        )
        ctx2 = dataclasses.replace(ctx, raw_ms={big: 0.01})
        expected = combined_penalty(parse_choice_knobs(big.description), 0.01, ctx2)
        self.assertAlmostEqual(choice_penalty(big, "combined", ctx2), expected)
        self.assertEqual(
            choice_penalty(big, "combined", None), 1.0
        )  # no context: neutral

    @parametrize("mode", ["tax", "reg", "spill", "reg_spill"])
    def test_order_keeps_raw_top_first_and_tlx_last(self, mode):
        raw_top = FakeChoice("raw_top", desc(DATA_PARTITION_FACTOR=2, num_warps=4))
        tlx = FakeChoice(
            "tlx", desc(), bmreq=FakeBmreq(kernel_name="triton_tlx_blackwell_gemm_ws")
        )
        taxed = FakeChoice("taxed", desc(BLOCK_M=256, num_warps=4))
        clean = FakeChoice("clean", desc())
        not_fusible = FakeChoice("extern", "", fusible=False)
        timings = [
            (not_fusible, 0.5),
            (raw_top, 1.0),
            (tlx, 1.01),
            (taxed, 1.05),
            (clean, 1.2),
        ]
        ordered = order_choices_for_fusion(
            timings, lambda c: c.fusible, lambda c: choice_penalty(c, mode)
        )
        # raw top stays first; clean (1.2) beats taxed (1.05 * penalty); TLX after the rest; non-fusible last
        self.assertEqual(
            [c.name for c, _ in ordered], ["raw_top", "clean", "taxed", "tlx", "extern"]
        )

    def test_spill_rerank(self):
        raw_top = FakeChoice("raw_top", desc(), bmreq=FakeBmreq(n_spills=0))
        spills = FakeChoice("spills", desc(), bmreq=FakeBmreq(n_spills=10))
        clean = FakeChoice("clean", desc(), bmreq=FakeBmreq(n_spills=0))
        broken = FakeChoice("broken", desc(), bmreq=FakeBmreq(n_spills=0))
        timings = {raw_top: 1.0, spills: 1.1, clean: 1.3, broken: 1.0}
        futures = [
            (
                raw_top,
                FakeFuture(spills=300),
                None,
            ),  # raw top is kept even when it spills
            (spills, FakeFuture(spills=210), None),  # 1.1 * (1 + 0.3 * 2) = 1.76
            (broken, FakeFuture(fails=True), None),  # dropped
            (clean, FakeFuture(spills=0), None),  # 1.3
        ]
        kept = spill_rerank(futures, timings, k=2)
        self.assertEqual([c.name for c, _, _ in kept], ["raw_top", "clean"])
        kept = spill_rerank(futures, timings, k=5)
        self.assertEqual([c.name for c, _, _ in kept], ["raw_top", "clean", "spills"])

    def test_spill_trigger(self):
        clean = FakeChoice("clean", desc(), bmreq=FakeBmreq(n_spills=4))
        spilly = FakeChoice("spilly", desc(), bmreq=FakeBmreq(n_spills=4))
        topk = [
            (clean, FakeFuture(spills=4), None),
            (spilly, FakeFuture(spills=40), None),
        ]
        cache = {}
        self.assertTrue(spill_trigger(topk, 1, cache))  # 36 excess spills
        self.assertFalse(spill_trigger(topk, 64, cache))
        # spills no more than its raw kernel
        self.assertFalse(spill_trigger([(clean, FakeFuture(spills=4), None)], 1, {}))
        # the cache is reused by the re-rank: each fused compile result is read once
        spill_rerank(topk, {clean: 1.0, spilly: 1.0}, k=2, cache=cache)
        self.assertEqual([f.calls for _, f, _ in topk], [1, 1])

    def test_gate(self):
        self.assertFalse(skip_fusion_by_gate(0.8, 0.2, 0.0))
        self.assertTrue(skip_fusion_by_gate(0.8, 0.2, 0.7))
        self.assertFalse(skip_fusion_by_gate(0.5, 0.5, 0.7))


instantiate_parametrized_tests(TestTemplateFusionHeuristic)

if __name__ == "__main__":
    run_tests()
