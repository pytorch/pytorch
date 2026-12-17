from __future__ import annotations

import logging
import time
from typing import Any, TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

import cutlass.cute as cute
from cutlass.base_dsl.compiler import EnableTVMFFI

import torch


logger: logging.Logger = logging.getLogger(__name__)


def compile_and_load(
    fn: Callable[..., Any],
    compile_args: Sequence[Any],
    warmup_args: Sequence[Any],
) -> Callable[..., None]:
    start = time.perf_counter()
    compiled = cute.compile[EnableTVMFFI](fn, *compile_args)
    compiled(*warmup_args)
    torch.cuda.synchronize()
    logger.info(
        "hier_all_reduce: compiled and loaded %s in %.2f s",
        getattr(fn, "__name__", fn),
        time.perf_counter() - start,
    )
    return compiled
