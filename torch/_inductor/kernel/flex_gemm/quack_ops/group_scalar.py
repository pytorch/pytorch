# mypy: allow-untyped-defs
"""Per-group scalar operands for variable-length grouped GEMMs."""

import cutlass.cute as cute
from cutlass import Float32

from torch._vendor.quack.compile_utils import make_fake_tensor
from torch._vendor.quack.epilogue.ops import EpiOp


class GroupScalarLoad(EpiOp):
    """Read one value of a ``[groups]`` vector per tile, as a scalar operand.

    Every varlen-M tile lies in one group (``ctx.batch_idx``), so the value is
    uniform across the tile, like QuACK's ``Scalar``; per-group TensorWise
    scales use it.
    """

    fn_port = "scalar"
    supports_swap_ab = True

    def __init__(self, name, dtype=None):
        super().__init__(name)
        self.dtype = dtype

    def config_key(self):
        return (self.dtype,)

    def host_fake_arg(self, key, fctx):
        dtype, _ = key
        return make_fake_tensor(dtype, (fctx.l,), leading_dim=0)

    def param_fields(self):
        return [(self.name, object, None)]

    def to_params(self, gemm, args):
        return {self.name: getattr(args, self.name)}

    @cute.jit
    def begin(self, gemm, param, smem_tensor, ctx):
        return Float32(param[ctx.batch_idx])
