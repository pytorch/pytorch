# The quantized_decomposed ops now live in torch._quantized_decomposed; this module
# keeps the old import path working.
from torch._quantized_decomposed import *  # noqa: F403
from torch._quantized_decomposed import (  # noqa: F401
    _per_token_quant_qparam_dim_check,
    quantized_decomposed_lib,
)
