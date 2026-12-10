from collections.abc import Callable
from typing import Annotated

import cutlass
import cutlass.cute as cute
from cutlass._mlir import ir


Scalar = cutlass.Numeric
# Bind storage to the common dtype and compute to the computation dtype.
# Box scalar constants with the declared dtype before calling a functor.
StorageScalar = Annotated[Scalar, "storage"]
ComputeScalar = Annotated[Scalar, "compute"]
ScalarResult = Scalar | ir.Value
MathResult = ScalarResult | tuple[ScalarResult, ...]
MathFn = Callable[..., MathResult]
NumericType = type[Scalar]
Index = ScalarResult | int | cute.SymInt
