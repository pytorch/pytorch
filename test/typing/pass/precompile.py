from typing import assert_type

import torch
import torch.precompile
from torch import precompile
from torch.precompile import (
    capture,
    DynamoTracer,
    load,
    no_compilation,
    PrecompiledRunnable,
    PrecompileError,
)


def step(x: torch.Tensor) -> torch.Tensor:
    return x + 1


def check_capture(x: torch.Tensor) -> None:
    with capture(step, artifact_path="a.py", cache_path="a.cache") as cap:
        assert_type(cap(x), torch.Tensor)


def check_tracer() -> None:
    tracer = DynamoTracer(dynamic=True)
    torch.precompile.capture(step, artifact_path="a.py", cache_path="a", tracer=tracer)


def check_load(x: torch.Tensor) -> None:
    f = load("a.py", "a.cache")
    assert_type(f, PrecompiledRunnable)
    assert_type(precompile.load("a.py", "a.cache"), PrecompiledRunnable)
    try:
        with no_compilation():
            f(x)
    except PrecompileError:
        pass
