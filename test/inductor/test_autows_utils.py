# Owner(s): ["module: inductor"]
from unittest import mock

from torch._inductor import config
from torch._inductor.autows_utils import (
    has_meta_ws,
    meta_ws_enabled,
    use_tma_load_for_template_epilogue,
)
from torch._inductor.test_case import run_tests, TestCase


class AutoWSUtilsTests(TestCase):
    def test_meta_ws_enabled_gating(self) -> None:
        if not has_meta_ws():
            # Without fb-Triton the gate is off regardless of the knob.
            self.assertFalse(meta_ws_enabled())
            return
        from triton import knobs

        with knobs.nvidia.scope():
            knobs.nvidia.use_meta_ws = True
            self.assertTrue(meta_ws_enabled())
            knobs.nvidia.use_meta_ws = False
            self.assertFalse(meta_ws_enabled())

    def test_tma_load_for_template_epilogue_default(self) -> None:
        """TMA epilogue loads default on only when Meta Triton autoWS is
        enabled, and an explicit setting always wins."""
        for enabled, setting, expected in (
            (True, None, True),
            (False, None, False),
            (False, True, True),
            (True, False, False),
        ):
            with (
                mock.patch(
                    "torch._inductor.autows_utils.meta_ws_enabled",
                    return_value=enabled,
                ),
                config.patch(
                    {"triton.enable_tma_load_for_template_epilogue": setting}
                ),
            ):
                self.assertEqual(
                    use_tma_load_for_template_epilogue(),
                    expected,
                    (enabled, setting),
                )

if __name__ == "__main__":
    run_tests()
