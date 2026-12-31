# For type checkers only. At runtime torch/__init__.py makes "torch.precompile"
# a sys.modules alias of torch.compiler.precompile, so there is no precompile.py.
from torch.compiler import PrecompileError as PrecompileError
from torch.compiler.precompile import (
    Capture as Capture,
    capture as capture,
    DynamoTracer as DynamoTracer,
    load as load,
    MakeFxTracer as MakeFxTracer,
    no_compilation as no_compilation,
    PrecompiledRunnable as PrecompiledRunnable,
    PrecompileSummary as PrecompileSummary,
)

__all__ = [
    "capture",
    "load",
    "no_compilation",
    "Capture",
    "DynamoTracer",
    "MakeFxTracer",
    "PrecompiledRunnable",
    "PrecompileSummary",
]
