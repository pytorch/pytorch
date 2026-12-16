from __future__ import annotations

import os
from contextlib import ExitStack
from typing import TYPE_CHECKING
from unittest.mock import patch

import torch


if TYPE_CHECKING:
    from torch.testing._internal.common_utils import TestCase


def enable_pointwise_test_device(test: TestCase) -> None:
    """Exercise supported kernel hardware without changing production admission."""
    if not torch.cuda.is_available():
        return
    from torch._native.cutedsl import config
    from torch._native.ops.pointwise import overrides

    capability = torch.cuda.get_device_capability()
    if capability not in config._POINTWISE_TEST_CAPABILITIES:
        return
    contexts = ExitStack()
    test.addCleanup(contexts.close)
    contexts.enter_context(patch.dict(os.environ, TORCH_NATIVE_POINTWISE_TESTING="1"))
    for module in (config, overrides):
        name = (
            "POINTWISE_OVERRIDE_CAPABILITIES" if module is config else "_CAPABILITIES"
        )
        contexts.enter_context(patch.object(module, name, (capability,)))
