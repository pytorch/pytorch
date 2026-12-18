from collections.abc import Callable
from typing import Annotated

import cutlass
import cutlass.cute as cute
from cutlass._mlir import ir


Scalar = cutlass.Numeric
# Bind storage to TI's common dtype, output to the output dtype, and compute to opmath.
# Box scalar constants with the declared dtype before calling a functor.
StorageScalar = Annotated[Scalar, "storage"]
OutputScalar = Annotated[Scalar, "output"]
ComputeScalar = Annotated[Scalar, "compute"]
ScalarResult = Scalar | ir.Value
MathResult = ScalarResult | tuple[ScalarResult, ...]
MathFn = Callable[..., MathResult]
NumericType = type[Scalar]
Index = ScalarResult | int | cute.SymInt
