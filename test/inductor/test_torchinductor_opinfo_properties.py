# Owner(s): ["module: inductor"]
"""
OpInfo-based property tests for inductor numerical correctness.

Tests three properties:
1. Batch invariance - output shouldn't change based on batch size
2. Run-to-run determinism - same input should give same output across
   compilations, even with different autotuning choices
3. Numerical equivalence with torch eager mode

Tests three compilation backends:
1. aot_eager_decomp_partition - AOT autograd with eager execution
2. inductor_default - Standard inductor compilation
3. inductor_numerics - Inductor with strict numerics flags

Focuses on ops commonly used in LLMs from unary_ufuncs, binary_ufuncs, and op_db.

Note: How to modify this test
-----------------------------
To add a new op:
    Add the op name to LLM_UNARY_OP_NAMES, LLM_BINARY_OP_NAMES, or LLM_OP_DB_NAMES
    depending on which OpInfo database contains the op.

To add an expected failure:
    Add to the appropriate *_XFAILS dict (e.g., EAGER_EQUIV_XFAILS):
        "backend": {"op_name": {dtype1, dtype2, ...}}
    Use ALL (None) to match all dtypes.

To remove a stale expected failure:
    Run the tests - any expected failure that now passes will fail with
    "XPASS" and tell you which entry to remove.

To run a specific test:
    pytest test/inductor/test_torchinductor_opinfo_properties.py -k "silu and eager"
"""

import functools
import os
import sys
import unittest

import pytest

import torch
from torch._inductor import config
from torch._inductor.test_case import run_tests, TestCase
from torch._inductor.utils import fresh_inductor_cache, run_and_get_code
from torch.testing._internal.common_device_type import (
    instantiate_device_type_tests,
    onlyAccelerator,
    ops,
)
from torch.testing._internal.common_methods_invocations import (
    binary_ufuncs,
    foreach_binary_op_db,
    op_db,
    unary_ufuncs,
)
from torch.testing._internal.common_utils import (
    getRocmVersion,
    HardwareClassification,
    IS_FBCODE,
    isRocmArchAnyOf,
    MI200_ARCH,
    MI350_ARCH,
    NAVI4_ARCH,
    parametrize,
    skipIfTorchDynamo,
    TEST_WITH_ASAN,
    TEST_WITH_ROCM,
)
from torch.testing._internal.inductor_utils import HAS_GPU
from torch.testing._internal.opinfo.core import _filter_unary_elementwise_tensor
from torch.testing._internal.triton_utils import requires_cuda_and_triton
from torch.utils import _pytree as pytree
from torch.utils.checkpoint import (
    checkpoint,
    CheckpointPolicy,
    create_selective_checkpoint_contexts,
)


# LLM-useful op names to filter from unary_ufuncs
LLM_UNARY_OP_NAMES = {
    # Basic math
    "abs",
    "neg",
    "reciprocal",
    # Exponential/log
    "exp",
    "exp2",
    "expm1",
    "log",
    "log2",
    "log10",
    "log1p",
    # Power/root
    "sqrt",
    "rsqrt",
    # Trigonometric
    "sin",
    "cos",
    "tan",
    "tanh",
    # Activations
    "sigmoid",
    "nn.functional.relu6",
}

# LLM-useful op names to filter from binary_ufuncs
LLM_BINARY_OP_NAMES = {
    "sub",
    "mul",
    "remainder",
    "fmod",
    "maximum",
    "minimum",
}

# LLM-useful op names from op_db (nn.functional and others)
LLM_OP_DB_NAMES = {
    # Activations
    "nn.functional.gelu",
    "nn.functional.silu",
    "nn.functional.leaky_relu",
    "nn.functional.hardswish",
    # Normalization
    "nn.functional.layer_norm",
    "nn.functional.rms_norm",
    # Attention/linear
    "nn.functional.linear",
    "bmm",
    # Softmax
    "softmax",
    "log_softmax",
}

# Filter OpInfos for LLM-useful ops
llm_unary_ops = [op for op in unary_ufuncs if op.name in LLM_UNARY_OP_NAMES]
llm_binary_ops = [op for op in binary_ufuncs if op.name in LLM_BINARY_OP_NAMES]
llm_op_db_ops = [op for op in op_db if op.name in LLM_OP_DB_NAMES]

# Combine all ops, avoiding duplicates by name
_seen_names = set()
llm_ops = []
for op in llm_unary_ops + llm_binary_ops + llm_op_db_ops:
    if op.name not in _seen_names:
        _seen_names.add(op.name)
        llm_ops.append(op)

# Backends to test
BACKENDS = [
    "aot_eager_decomp_partition",
    "inductor_default",
    "inductor_numerics",
]

# Dtypes to test - common LLM dtypes
DTYPES = [
    torch.float32,
    torch.float16,
    torch.bfloat16,
]

# Number of samples for numerical testing
NUM_SAMPLES = 65536


def _dtype_numerical_tolerances(dtype, rtol_multiplier=1.0):
    """Return the baseline ``(rtol, atol)`` for a floating-point dtype.

    The relative term is scaled for narrow per-case overrides. The absolute
    term remains one minimum subnormal step so overrides do not weaken the
    comparison around zero.
    """
    finfo = torch.finfo(dtype)
    return rtol_multiplier * finfo.eps, finfo.smallest_normal * finfo.eps


def _get_numerical_tolerances(dtype, test_type, backend, op_name):
    """Return a tight dtype-aware tolerance for compiled-vs-eager comparisons.

    ``eps`` is the spacing above 1.0. Using it as rtol admits roughly 1-2 ULP
    over the normal range because relative ULP spacing varies within each
    binade. ``smallest_normal * eps`` is the smallest positive subnormal and
    provides one representable step of absolute tolerance around zero.

    This is intentionally much tighter near zero than torch.testing's general
    defaults. It is an eager-parity bound, not a claim that eager is a
    correctly-rounded mathematical oracle.
    """
    baseline = _dtype_numerical_tolerances(dtype)
    if torch.version.hip is None:
        return baseline

    return ROCM_NUMERICAL_TOLERANCE_OVERRIDES.get(
        (test_type, backend, op_name, dtype), baseline
    )


def _ordered_float_ranks(tensor):
    """Map finite fp16/bf16/fp32 values to monotonic integer ranks.

    IEEE sign-magnitude encodings are reflected across the sign boundary so
    adjacent floating-point values receive adjacent ranks. Subtracting two
    ranks therefore gives their ULP distance, including across signed zero.
    """
    int_dtype = torch.int32 if tensor.dtype == torch.float32 else torch.int16
    width = tensor.element_size() * 8
    sign_mask = 1 << (width - 1)
    bits = tensor.contiguous().view(int_dtype).to(torch.int64)
    bits = torch.bitwise_and(bits, (1 << width) - 1)
    magnitude = torch.bitwise_and(bits, sign_mask - 1)
    return torch.where(
        torch.bitwise_and(bits, sign_mask).bool(),
        sign_mask - magnitude,
        sign_mask + magnitude,
    )


def _unravel_index(flat_index, shape):
    """Convert a row-major flat offset to an index tuple for diagnostics."""
    index = []
    for size in reversed(shape):
        index.append(flat_index % size)
        flat_index //= size
    return tuple(reversed(index))


def _tensor_ulp_diagnostic(actual, expected):
    """Return the largest finite ULP difference for a compatible tensor pair.

    The result contains the ULP distance, tensor index, actual value, and
    expected value. Unsupported dtypes, mismatched tensors, empty tensors, and
    pairs without any finite values return ``None``; the main assertion reports
    those structural or nonfinite mismatches directly.
    """
    if (
        actual.dtype != expected.dtype
        or actual.shape != expected.shape
        or actual.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or actual.numel() == 0
    ):
        return None

    finite = torch.isfinite(actual) & torch.isfinite(expected)
    if not finite.any():
        return None

    ulps = torch.zeros_like(actual, dtype=torch.int64)
    actual_ranks = _ordered_float_ranks(actual)
    expected_ranks = _ordered_float_ranks(expected)
    ulps[finite] = (actual_ranks[finite] - expected_ranks[finite]).abs()

    flat_index = int(torch.argmax(ulps).item())
    index = _unravel_index(flat_index, actual.shape)
    return (
        int(ulps.flatten()[flat_index].item()),
        index,
        actual[index].item(),
        expected[index].item(),
    )


def _format_ulp_diagnostics(actual, expected):
    """Format maximum-ULP details for tensor leaves in matching output pytrees.

    Non-tensor and unsupported leaves are omitted. An empty string is returned
    when the output structures differ or no tensor leaf supports ULP analysis.
    """
    actual_leaves, actual_spec = pytree.tree_flatten(actual)
    expected_leaves, expected_spec = pytree.tree_flatten(expected)
    if actual_spec != expected_spec:
        return ""

    diagnostics = []
    for leaf_index, (actual_leaf, expected_leaf) in enumerate(
        zip(actual_leaves, expected_leaves, strict=True)
    ):
        if not isinstance(actual_leaf, torch.Tensor) or not isinstance(
            expected_leaf, torch.Tensor
        ):
            continue
        diagnostic = _tensor_ulp_diagnostic(actual_leaf, expected_leaf)
        if diagnostic is None:
            continue
        max_ulps, index, actual_value, expected_value = diagnostic
        diagnostics.append(
            f"Output leaf {leaf_index}: max ULP distance {max_ulps} at {index}; "
            f"compiled={actual_value!r}, eager={expected_value!r}"
        )

    return "\n".join(diagnostics)


def generate_exhaustive_16bit(dtype, device):
    """Generate all 65536 possible values for a 16-bit float dtype.

    For fp16 and bf16, there are exactly 2^16 = 65536 possible bit patterns.
    This allows exhaustive testing of unary functions.
    """
    # Generate all 16-bit patterns as uint16
    all_patterns = torch.arange(0, 65536, dtype=torch.int32, device=device)
    # View as the target dtype
    if dtype == torch.float16:
        return all_patterns.to(torch.int16).view(torch.float16)
    elif dtype == torch.bfloat16:
        return all_patterns.to(torch.int16).view(torch.bfloat16)
    else:
        raise ValueError(f"Unsupported dtype for exhaustive 16-bit testing: {dtype}")


def generate_sampled_fp32(num_samples, device, seed=42):
    """Generate uniformly sampled fp32 bit patterns.

    Samples random 32-bit patterns and interprets them as fp32.
    This provides good coverage of the fp32 space including denormals,
    infinities, and NaNs.
    """
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    # Generate random 32-bit patterns
    patterns = torch.randint(
        0, 2**31, (num_samples,), dtype=torch.int32, device=device, generator=gen
    )
    # Also include negative patterns (high bit set)
    signs = torch.randint(
        0, 2, (num_samples,), dtype=torch.int32, device=device, generator=gen
    )
    patterns = patterns | (signs << 31)
    return patterns.view(torch.float32)


def generate_sampled_pairs(num_samples, dtype, device, seed=42):
    """Generate pairs of sampled values for binary function testing.

    For fp32: uses random bit patterns
    For fp16/bf16: samples from all possible values
    """
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    if dtype == torch.float32:
        # Random bit patterns for fp32
        patterns1 = torch.randint(
            0, 2**31, (num_samples,), dtype=torch.int32, device=device, generator=gen
        )
        signs1 = torch.randint(
            0, 2, (num_samples,), dtype=torch.int32, device=device, generator=gen
        )
        patterns1 = patterns1 | (signs1 << 31)
        x = patterns1.view(torch.float32)

        patterns2 = torch.randint(
            0, 2**31, (num_samples,), dtype=torch.int32, device=device, generator=gen
        )
        signs2 = torch.randint(
            0, 2, (num_samples,), dtype=torch.int32, device=device, generator=gen
        )
        patterns2 = patterns2 | (signs2 << 31)
        y = patterns2.view(torch.float32)
    else:
        # Sample indices into the 16-bit space
        indices1 = torch.randint(
            0, 65536, (num_samples,), dtype=torch.int32, device=device, generator=gen
        )
        indices2 = torch.randint(
            0, 65536, (num_samples,), dtype=torch.int32, device=device, generator=gen
        )

        if dtype == torch.float16:
            x = indices1.to(torch.int16).view(torch.float16)
            y = indices2.to(torch.int16).view(torch.float16)
        elif dtype == torch.bfloat16:
            x = indices1.to(torch.int16).view(torch.bfloat16)
            y = indices2.to(torch.int16).view(torch.bfloat16)
        else:
            raise ValueError(f"Unsupported dtype: {dtype}")

    return x, y


# Inductor options for strict numerics matching eager behavior
INDUCTOR_NUMERICS_OPTIONS = {
    "deterministic": True,
    "fallback_random": True,
    "emulate_precision_casts": True,
    "eager_numerics.division_rounding": True,
    "eager_numerics.disable_ftz": True,
    "eager_numerics.use_pytorch_libdevice": True,
}


def _slice_tensor_or_collection(value, batch_size, original_batch_size, input_ndim):
    """Recursively slice tensors in a value (tensor, list, tuple, or other).

    Only slices tensors that have the same number of dimensions as the input
    to preserve broadcasting patterns.
    """
    if isinstance(value, torch.Tensor):
        if (
            value.dim() == input_ndim  # Same ndim to preserve broadcast pattern
            and value.dim() > 0
            and value.shape[0] == original_batch_size
            and value.shape[0] > 1  # Don't slice broadcast dimensions
        ):
            return value[:batch_size]
        return value
    elif isinstance(value, (list, tuple)):
        sliced = [
            _slice_tensor_or_collection(v, batch_size, original_batch_size, input_ndim)
            for v in value
        ]
        return type(value)(sliced)
    else:
        return value


def slice_tensors_to_batch_size(sample_input, batch_size):
    """Slice all tensors in a SampleInput to the given batch size.

    For batch invariance testing, we need to slice all tensor inputs that have
    matching batch dimensions. This function slices:
    - sample_input.input if it's a tensor with dim > 0
    - All tensor args that have the same size in dim 0 as the input (not broadcast dims)
    - All tensor kwargs that have the same size in dim 0 as the input (not broadcast dims)

    Tensors with size 1 in dim 0 are broadcast dimensions and should not be sliced.
    Also handles nested lists/tuples of tensors (e.g., TensorList).
    Only slices tensors with the same ndim as the input to preserve broadcast patterns.

    Returns a tuple (sliced_input, sliced_args, sliced_kwargs), or None if slicing is not possible.
    """
    inp = sample_input.input
    if not isinstance(inp, torch.Tensor) or inp.dim() == 0:
        return None

    original_batch_size = inp.shape[0]
    input_ndim = inp.dim()
    if batch_size > original_batch_size:
        return None

    # Slice the input
    sliced_input = inp[:batch_size]

    # Slice args - handles tensors and lists/tuples of tensors
    sliced_args = tuple(
        _slice_tensor_or_collection(arg, batch_size, original_batch_size, input_ndim)
        for arg in sample_input.args
    )

    # Slice kwargs - handles tensors and lists/tuples of tensors
    sliced_kwargs = {
        key: _slice_tensor_or_collection(
            val, batch_size, original_batch_size, input_ndim
        )
        for key, val in sample_input.kwargs.items()
    }

    return sliced_input, sliced_args, sliced_kwargs


def sample_operates_on_batch_dim(op_name, sample_input):
    """Check if a sample input operates on the batch dimension (dim 0).

    For ops that normalize/reduce over a dimension, if that dimension is 0,
    slicing the batch will change the result and batch invariance doesn't apply.
    """
    # Ops that take a 'dim' argument and normalize/reduce over it
    dim_based_ops = {
        "softmax",
        "log_softmax",
        "nn.functional.softmax",
        "nn.functional.log_softmax",
    }

    if op_name not in dim_based_ops:
        return False

    # Get dim from args or kwargs
    dim = None
    if sample_input.args:
        dim = sample_input.args[0]
    if "dim" in sample_input.kwargs:
        dim = sample_input.kwargs["dim"]

    # If dim is 0 or -ndim (equivalent to 0), the op operates on the batch dimension
    if dim is not None:
        inp = sample_input.input
        if isinstance(inp, torch.Tensor):
            ndim = inp.dim()
            # Normalize negative dim
            if dim < 0:
                dim = dim + ndim
            return dim == 0

    return False


# Expected failures for property tests.
# Structure: backend -> op_name -> set of failing dtypes (None means all dtypes)
# Eager-equivalence and numerical xfails exceed the tight dtype-aware tolerance.
# The goal is to understand or fix them, rather than silently widening the global bound.

# Dtype shorthands
fp32, fp16, bf16, ALL = torch.float32, torch.float16, torch.bfloat16, None

# A one-epsilon rtol can reject a two-ULP difference at the bottom of a binade.
# These ROCm cases measured at most two ULP: log1p, tanh and cos on MI250X
# (gfx90a) with ROCm 7.14; layer_norm, rms_norm, softmax and sin on gfx942 with
# Triton 3.9 and ROCm 7.14.1 or 10.0. Keep their two-epsilon envelopes local
# instead of weakening every comparison.
ROCM_NUMERICAL_TOLERANCE_OVERRIDES = {
    (
        "eager_equivalence",
        "aot_eager_decomp_partition",
        "nn.functional.layer_norm",
        fp32,
    ): (_dtype_numerical_tolerances(fp32, rtol_multiplier=2.0)),
    (
        "eager_equivalence",
        "aot_eager_decomp_partition",
        "nn.functional.rms_norm",
        fp32,
    ): (_dtype_numerical_tolerances(fp32, rtol_multiplier=2.0)),
    ("eager_equivalence", "aot_eager_decomp_partition", "softmax", fp32): (
        _dtype_numerical_tolerances(fp32, rtol_multiplier=2.0)
    ),
    ("eager_equivalence", "inductor_default", "log1p", fp32): (
        _dtype_numerical_tolerances(fp32, rtol_multiplier=2.0)
    ),
    ("eager_equivalence", "inductor_default", "softmax", fp32): (
        _dtype_numerical_tolerances(fp32, rtol_multiplier=2.0)
    ),
    ("eager_equivalence", "inductor_default", "tanh", fp32): (
        _dtype_numerical_tolerances(fp32, rtol_multiplier=2.0)
    ),
    ("eager_equivalence", "inductor_numerics", "softmax", fp32): (
        _dtype_numerical_tolerances(fp32, rtol_multiplier=2.0)
    ),
    ("unary_numerical", "inductor_default", "cos", fp32): (
        _dtype_numerical_tolerances(fp32, rtol_multiplier=2.0)
    ),
    ("unary_numerical", "inductor_default", "log1p", fp32): (
        _dtype_numerical_tolerances(fp32, rtol_multiplier=2.0)
    ),
    ("unary_numerical", "inductor_default", "sin", fp32): (
        _dtype_numerical_tolerances(fp32, rtol_multiplier=2.0)
    ),
}

EAGER_EQUIV_XFAILS = {
    "aot_eager_decomp_partition": {
        "nn.functional.layer_norm": {fp32},
        "nn.functional.rms_norm": {fp32},
        "softmax": {fp32},
        "log_softmax": {fp32},
    },
    "inductor_default": {
        "remainder": {ALL},
        "sigmoid": {fp32},
        "nn.functional.layer_norm": {fp32},
        "nn.functional.silu": {fp32},
        "softmax": {fp32},
        "log_softmax": {fp32},
    },
    "inductor_numerics": {
        "remainder": {ALL},
        "sigmoid": {fp32},
        "nn.functional.layer_norm": {fp32},
        "softmax": {fp32},
        "log_softmax": {fp32},
    },
}

DETERMINISM_XFAILS = {}

BATCH_INVARIANCE_XFAILS = {
    "aot_eager_decomp_partition": {
        "nn.functional.linear": {ALL},
    },
    "inductor_default": {
        "nn.functional.linear": {ALL},
    },
    "inductor_numerics": {
        "nn.functional.linear": {ALL},
    },
}

UNARY_NUMERICAL_XFAILS = {
    "inductor_default": {
        "exp2": {bf16, fp32},
        "expm1": {bf16, fp32},
        "log1p": {fp32},
        "rsqrt": {bf16, fp32},
        "sigmoid": {fp32},
        "sin": {fp32},
        "tan": {bf16, fp32},
        "tanh": {fp32},
    },
    "inductor_numerics": {
        "sigmoid": {fp32},
    },
}

BINARY_NUMERICAL_XFAILS = {
    "inductor_default": {
        "fmod": {bf16, fp32},
        "remainder": {ALL},
    },
    "inductor_numerics": {
        "remainder": {ALL},
    },
}

XFAIL_DICTS = {
    "eager_equivalence": EAGER_EQUIV_XFAILS,
    "determinism": DETERMINISM_XFAILS,
    "batch_invariance": BATCH_INVARIANCE_XFAILS,
    "unary_numerical": UNARY_NUMERICAL_XFAILS,
    "binary_numerical": BINARY_NUMERICAL_XFAILS,
}

ROCM_EAGER_EQUIV_XFAILS = {
    "aot_eager_decomp_partition": {
        "log_softmax": {fp32},
    },
    "inductor_default": {
        "sigmoid": {fp32},
        "nn.functional.layer_norm": {fp32},
        "log_softmax": {fp32},
    },
    "inductor_numerics": {
        "sigmoid": {fp32},
        "nn.functional.layer_norm": {fp32},
        "log_softmax": {fp32},
    },
}

ROCM_DETERMINISM_XFAILS = {}

ROCM_BATCH_INVARIANCE_XFAILS = {
    "aot_eager_decomp_partition": {
        "nn.functional.linear": {ALL},
    },
    "inductor_default": {
        "nn.functional.linear": {ALL},
        # Triton FP fusion compiles OCML log1p differently in the static-shape
        # kernel and its dynamic-shape recompile, so slices differ by 1 ULP
        # (#191552). inductor_numerics disables FP fusion and stays batch
        # invariant.
        "log1p": {fp32},
    },
    "inductor_numerics": {
        "nn.functional.linear": {ALL},
    },
}

ROCM_UNARY_NUMERICAL_XFAILS = {
    "inductor_default": {
        "sigmoid": {fp32},
        "tan": {fp32},
    },
    "inductor_numerics": {
        "log10": {fp16, fp32},
        "sigmoid": {fp32},
    },
}

ROCM_BINARY_NUMERICAL_XFAILS = {}

ROCM_XFAIL_DICTS = {
    "eager_equivalence": ROCM_EAGER_EQUIV_XFAILS,
    "determinism": ROCM_DETERMINISM_XFAILS,
    "batch_invariance": ROCM_BATCH_INVARIANCE_XFAILS,
    "unary_numerical": ROCM_UNARY_NUMERICAL_XFAILS,
    "binary_numerical": ROCM_BINARY_NUMERICAL_XFAILS,
}

# fbcode ships a different Triton fork (triton+fb) and cuBLAS/CUDA/GPU stack than
# OSS CI (e.g. A100 vs L4), which changes compiled-path numerics. These combos pass
# in OSS but not in fbcode, so they are merged in only when IS_FBCODE (CUDA).
FBCODE_BATCH_INVARIANCE_XFAILS = {
    "aot_eager_decomp_partition": {
        "bmm": {fp32},
    },
    "inductor_default": {
        "bmm": {fp32},
    },
    "inductor_numerics": {
        "bmm": {fp32},
    },
}

FBCODE_XFAIL_DICTS = {
    "batch_invariance": FBCODE_BATCH_INVARIANCE_XFAILS,
}

if TEST_WITH_ROCM and getRocmVersion() >= (7, 14):
    # ROCm 7.14 fixes log10 strict numerics; the dtype-aware baseline handles
    # the remaining default-mode numerical difference.
    del ROCM_UNARY_NUMERICAL_XFAILS["inductor_numerics"]["log10"]

if isRocmArchAnyOf(("gfx1151",) + NAVI4_ARCH):
    # #191552 comes from packed FP32 code, which RDNA 3.5 and RDNA 4 do not have.
    del ROCM_BATCH_INVARIANCE_XFAILS["inductor_default"]["log1p"]


# XPU compiled-vs-eager numerics differ from CUDA/ROCm; tracked in
# https://github.com/intel/torch-xpu-ops/issues/5168. Like ROCm, XPU does not
# apply the CUDA-only split-k / cuBLASLt knobs that test_batch_invariance relies
# on, so nn.functional.linear is not batch invariant on XPU and is xfailed below.
XPU_EAGER_EQUIV_XFAILS = {
    "aot_eager_decomp_partition": {
        "nn.functional.gelu": {fp32},
        "nn.functional.layer_norm": {fp32},
        "nn.functional.linear": {fp32},
        "softmax": {fp32},
        "log_softmax": {fp32},
    },
    "inductor_default": {
        "exp": {fp32},
        "expm1": {fp32},
        "log1p": {fp32},
        "log2": {fp32},
        "sigmoid": {fp32},
        "sub": {fp32},
        "tan": {fp32},
        "tanh": {fp32},
        "nn.functional.gelu": {fp32},
        "nn.functional.layer_norm": {fp32},
        "nn.functional.linear": {fp32},
        "nn.functional.rms_norm": {fp32},
        "nn.functional.silu": {fp32},
        "softmax": {fp32},
        "log_softmax": {fp32},
    },
    "inductor_numerics": {
        "exp": {fp32},
        "expm1": {fp32},
        "log1p": {fp32},
        "log2": {fp32},
        "sigmoid": {fp32},
        "sub": {ALL},
        "tan": {fp32},
        "tanh": {fp32},
        "nn.functional.gelu": {fp32},
        "nn.functional.layer_norm": {fp32},
        "nn.functional.linear": {fp32},
        "nn.functional.silu": {fp32},
        "softmax": {fp32},
        "log_softmax": {fp32},
    },
}

# XPU compiled-path numerics differ from CUDA, so the determinism and numerical
# property tests need XPU-specific xfail lists.
XPU_DETERMINISM_XFAILS = {}

XPU_UNARY_NUMERICAL_XFAILS = {
    "inductor_default": {
        "exp": {fp32},
        "log1p": {fp32},
        "log2": {fp32},
        "sigmoid": {fp32},
        "tan": {fp32},
        "tanh": {fp32},
    },
    "inductor_numerics": {
        "exp": {fp32},
        "log1p": {fp32},
        "log2": {fp32},
        "sigmoid": {fp32},
        "tan": {fp32},
        "tanh": {fp32},
    },
}

XPU_BINARY_NUMERICAL_XFAILS = {}

# XPU, like ROCm, does not apply the CUDA-only split-k / cuBLASLt knobs that
# test_batch_invariance relies on, so nn.functional.linear is not batch
# invariant across batch sizes on XPU. Tracked in
# https://github.com/intel/torch-xpu-ops/issues/5168.
XPU_BATCH_INVARIANCE_XFAILS = {
    "aot_eager_decomp_partition": {
        "nn.functional.linear": {ALL},
    },
    "inductor_default": {
        "nn.functional.linear": {ALL},
    },
    "inductor_numerics": {
        "nn.functional.linear": {ALL},
    },
}

XPU_XFAIL_DICTS = {
    "eager_equivalence": XPU_EAGER_EQUIV_XFAILS,
    "determinism": XPU_DETERMINISM_XFAILS,
    "unary_numerical": XPU_UNARY_NUMERICAL_XFAILS,
    "binary_numerical": XPU_BINARY_NUMERICAL_XFAILS,
    "batch_invariance": XPU_BATCH_INVARIANCE_XFAILS,
}


def is_expected_failure(device_type, op_name, backend, test_type, dtype=None):
    """Check if a test is expected to fail."""
    if device_type == "xpu":
        xfail_dicts = XPU_XFAIL_DICTS
    elif torch.version.hip is not None:
        xfail_dicts = ROCM_XFAIL_DICTS
    else:
        xfail_dicts = XFAIL_DICTS
    xfails = set(xfail_dicts.get(test_type, {}).get(backend, {}).get(op_name, set()))
    if (
        device_type == "cuda"
        and torch.version.hip is not None
        and backend == "inductor_default"
        and dtype == torch.float32
        and (op_name, test_type)
        in {("log1p", "batch_invariance"), ("tan", "unary_numerical")}
        and isRocmArchAnyOf(MI350_ARCH)
    ):
        import triton

        # On MI350, these checks pass without implicit FMA. Triton #12479
        # requires opt-in to honor Inductor's enable_fp_fusion setting.
        if not triton.knobs.language.fp_fusion_enabled(
            not torch._inductor.config.emulate_precision_casts
        ):
            xfails.discard(torch.float32)
    # fbcode's Triton fork + cuBLAS/GPU stack differ from OSS CI, so some combos
    # fail the compiled-vs-eager numerics only in fbcode. Gate on IS_FBCODE (CUDA
    # only) so OSS does not hit spurious XPASS on these.
    if IS_FBCODE and torch.version.hip is None:
        fbcode_xfails = (
            FBCODE_XFAIL_DICTS.get(test_type, {}).get(backend, {}).get(op_name, set())
        )
        xfails = xfails | fbcode_xfails
    return dtype in xfails or ALL in xfails


def compile_fn(fn, backend):
    """Compile a function with the given backend."""
    if backend == "aot_eager_decomp_partition":
        return torch.compile(fn, backend="aot_eager_decomp_partition")
    elif backend == "inductor_default":
        return torch.compile(fn, backend="inductor")
    elif backend == "inductor_numerics":
        return torch.compile(fn, backend="inductor", options=INDUCTOR_NUMERICS_OPTIONS)
    else:
        raise ValueError(f"Unknown backend: {backend}")


@unittest.skipIf(TEST_WITH_ASAN, "Skipped under ASAN")
@unittest.skipIf(not HAS_GPU, "Requires GPU")
class TestOpInfoProperties(TestCase):
    """Test op properties under various inductor modes using OpInfo on each accelerator."""

    hw_classification = HardwareClassification.ACCELERATOR

    def setUp(self):
        super().setUp()
        torch._dynamo.reset()
        patch = torch._dynamo.config.patch(
            recompile_limit=sys.maxsize, accumulated_recompile_limit=sys.maxsize
        )
        patch.__enter__()
        self.addCleanup(patch.__exit__, None, None, None)

    def tearDown(self):
        super().tearDown()
        torch._dynamo.reset()

    def _get_sample_inputs(self, op, device, dtype):
        """Get sample inputs from OpInfo using reference_inputs for comprehensive coverage."""
        # Use reference_inputs for more comprehensive test coverage
        # Falls back to sample_inputs if reference_inputs_func is not defined
        try:
            samples = list(op.reference_inputs(device, dtype, requires_grad=False))
        except Exception:
            samples = list(op.sample_inputs(device, dtype, requires_grad=False))
        return samples

    def _assert_compiled_matches_eager(
        self, compiled, eager, dtype, test_type, backend, op_name
    ):
        """Assert bounded numerical parity while preserving structure and dtype.

        The test identity selects any narrow backend override. ``assertEqual``
        still checks the complete output pytree and exact dtypes, while its
        callable failure message computes per-leaf ULP details only on failure.
        """
        rtol, atol = _get_numerical_tolerances(dtype, test_type, backend, op_name)

        def failure_message(message):
            """Append lazy per-leaf ULP details to the standard failure message."""
            diagnostics = _format_ulp_diagnostics(compiled, eager)
            return f"{message}\n{diagnostics}" if diagnostics else message

        # Preserve structure and dtype exactly; only finite floating-point values
        # receive the bounded numerical envelope, while NaN payloads may differ.
        self.assertEqual(
            compiled,
            eager,
            rtol=rtol,
            atol=atol,
            equal_nan=True,
            exact_dtype=True,
            msg=failure_message,
        )

    def _run_with_expected_failure(
        self, device_type, op_name, backend, test_type, dtype, test_fn
    ):
        """Run a test with expected failure handling.

        Uses pytest.xfail when running under pytest for clear test output:
        - If test is expected to fail and does fail: XFAIL (pytest.xfail called)
        - If test is expected to fail but passes: FAILED (strict xpass behavior)
        - If test is expected to fail and does fail outside pytest: SKIPPED
        - If test is not expected to fail: runs normally (PASSED or FAILED)

        Args:
            test_fn: A callable that runs the actual test assertions
        """
        expected = is_expected_failure(device_type, op_name, backend, test_type, dtype)

        if expected:
            try:
                test_fn()
            except (AssertionError, RuntimeError):
                reason = f"Known failure: {op_name}/{backend}/{dtype}"
                if "PYTEST_CURRENT_TEST" in os.environ:
                    pytest.xfail(reason)
                self.skipTest(reason)
            else:
                self.fail(
                    f"XPASS: {op_name}/{backend}/{dtype} - remove from {test_type} xfails"
                )
        else:
            test_fn()

    # =========================================================================
    # Batch Invariance Tests
    # =========================================================================

    @onlyAccelerator
    @skipIfTorchDynamo("Test uses dynamo already")
    @ops(llm_ops, allowed_dtypes=DTYPES)
    @parametrize("backend", BACKENDS)
    def test_batch_invariance(self, device, dtype, op, backend):
        """Test batch invariance with exponentially decreasing batch sizes.

        For each sample input, this test:
        1. Runs the compiled op at full batch size
        2. Runs at size/2, size/4, etc. (exponentially decreasing)
        3. Verifies the sliced output matches the corresponding slice of the full output

        All tensor inputs with matching batch dimensions are sliced together.

        Note: We disable split-k GEMM accumulation to ensure consistent results
        across batch sizes, as split-k can produce different rounding based on
        how the work is partitioned.
        """
        if (
            op.name == "log1p"
            and dtype == torch.float32
            and backend == "inductor_default"
            and isRocmArchAnyOf(MI200_ARCH)
        ):
            # The static- vs dynamic-shape log1p mismatch (#191552) shows up on
            # every MI300/MI350 run but only on some MI200 runs, so a strict
            # xfail would flake there.
            self.skipTest("log1p mismatch is intermittent on MI200 (#191552)")
        torch._dynamo.reset()
        device_type = torch.device(device).type

        samples = self._get_sample_inputs(op, device, dtype)
        if not samples:
            self.skipTest(f"No samples for {op.name}")

        fn = op.get_op()

        # Disable split-k accumulation in GEMM to ensure batch-invariant results.
        # Split-k can produce different rounding based on how work is partitioned.
        # Disabling split-k requires the cuBLASLt backend, so we set it first.
        # CUDA-only on purpose: ROCM_BATCH_INVARIANCE_XFAILS already expects
        # nn.functional.linear to stay non-batch-invariant on ROCm, so applying
        # hipBLASLt knobs there could XPASS those (strict) xfails.
        prev_blas_library = None
        prev_fp16 = None
        prev_bf16 = None
        if device_type == "cuda" and torch.version.hip is None:
            prev_blas_library = torch.backends.cuda.preferred_blas_library()
            torch.backends.cuda.preferred_blas_library("cublaslt")

            # We need to save both the reduced precision and split_k settings.
            prev_fp16 = (
                torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
                torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction_split_k,
            )
            prev_bf16 = (
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction_split_k,
            )
            # Disable both reduced precision and split-k
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = (
                False,
                False,
            )
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = (
                False,
                False,
            )

        def run_test():
            tested_any = False

            for sample in samples:
                # Skip if input is not a tensor or is 0-dim
                if (
                    not isinstance(sample.input, torch.Tensor)
                    or sample.input.dim() == 0
                ):
                    continue

                # Need at least size 4 in first dimension for meaningful test
                full_size = sample.input.shape[0]
                if full_size < 4:
                    continue

                # Skip broadcast/expanded tensors (stride 0 in batch dim)
                # These don't have meaningful batch invariance since all rows are the same
                if sample.input.stride()[0] == 0:
                    continue

                # Skip samples where the op normalizes/reduces over dim 0 (batch dimension)
                # because slicing the batch changes the normalization result
                if sample_operates_on_batch_dim(op.name, sample):
                    continue

                compiled_fn = compile_fn(fn, backend)

                # Get reference output at full size
                full_args = (sample.input,) + tuple(sample.args)
                full_kwargs = sample.kwargs
                full_out = compiled_fn(*full_args, **full_kwargs)

                if not isinstance(full_out, torch.Tensor):
                    continue

                # Skip if output is 0-dim (scalar) - can't slice it
                if full_out.dim() == 0:
                    continue

                # Skip if output's first dimension doesn't match input's batch size
                # (e.g., due to broadcasting or reduction)
                if full_out.shape[0] != full_size:
                    continue

                tested_any = True

                # Test with exponentially decreasing sizes: size, size/2, size/4, ...
                size = full_size
                while size >= 1:
                    # Slice all tensor inputs with matching batch dimensions
                    sliced = slice_tensors_to_batch_size(sample, size)
                    if sliced is None:
                        break
                    sliced_input, sliced_args, sliced_kwargs = sliced

                    out = compiled_fn(sliced_input, *sliced_args, **sliced_kwargs)

                    # Verify output matches the corresponding slice of full output (bitwise)
                    self.assertEqual(out, full_out[:size], rtol=0, atol=0)

                    # Step down exponentially
                    size = size // 2

            if not tested_any:
                self.skipTest("No suitable samples found for batch invariance test")

        try:
            self._run_with_expected_failure(
                device_type, op.name, backend, "batch_invariance", dtype, run_test
            )
        finally:
            if prev_fp16 is not None:
                torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = (
                    prev_fp16
                )
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = (
                    prev_bf16
                )
                torch.backends.cuda.preferred_blas_library(prev_blas_library)

    # =========================================================================
    # Run-to-Run Determinism Tests
    # =========================================================================

    @onlyAccelerator
    @skipIfTorchDynamo("Test uses dynamo already")
    @ops(llm_ops, allowed_dtypes=DTYPES)
    @parametrize("backend", BACKENDS)
    def test_determinism(self, device, dtype, op, backend):
        """Test run-to-run determinism with fresh cache and benchmark perturbation.

        For enhanced determinism testing, this test:
        1. Resets dynamo and uses fresh inductor cache between compilations
        2. Uses distort_benchmarking_result config to perturb autotuning choices
        3. Enables deterministic algorithms to ensure reliable determinism
        4. Tests multiple runs and verifies bitwise identical outputs
        """
        torch._dynamo.reset()
        device_type = torch.device(device).type

        samples = self._get_sample_inputs(op, device, dtype)
        if not samples:
            self.skipTest(f"No samples for {op.name}")

        fn = op.get_op()

        # Enable deterministic algorithms for reliable determinism testing
        prev_deterministic = torch.are_deterministic_algorithms_enabled()
        torch.use_deterministic_algorithms(True)

        def run_test():
            import torch._inductor.config as inductor_config

            for sample in samples:
                args = (sample.input,) + tuple(sample.args)
                kwargs = sample.kwargs

                # Run 1: Fresh cache, normal benchmarking
                torch._dynamo.reset()
                with fresh_inductor_cache():
                    compiled_fn1 = compile_fn(fn, backend)
                    out1 = compiled_fn1(*args, **kwargs)

                # Run 2: Fresh cache, inverted benchmark results
                torch._dynamo.reset()
                with fresh_inductor_cache():
                    with inductor_config.patch(
                        {"test_configs.distort_benchmarking_result": "inverse"}
                    ):
                        compiled_fn2 = compile_fn(fn, backend)
                        out2 = compiled_fn2(*args, **kwargs)

                # Run 3: Fresh cache, random benchmark results
                torch._dynamo.reset()
                with fresh_inductor_cache():
                    with inductor_config.patch(
                        {"test_configs.distort_benchmarking_result": "random"}
                    ):
                        compiled_fn3 = compile_fn(fn, backend)
                        out3 = compiled_fn3(*args, **kwargs)

                # Zero-tolerance equality across recompilations.
                self.assertEqual(out1, out2, rtol=0, atol=0)
                self.assertEqual(out2, out3, rtol=0, atol=0)

        try:
            self._run_with_expected_failure(
                device_type, op.name, backend, "determinism", dtype, run_test
            )
        finally:
            torch.use_deterministic_algorithms(prev_deterministic)

    # =========================================================================
    # Numerical Equivalence with Eager Mode Tests
    # =========================================================================

    @onlyAccelerator
    @skipIfTorchDynamo("Test uses dynamo already")
    @ops(llm_ops, allowed_dtypes=DTYPES)
    @parametrize("backend", BACKENDS)
    def test_eager_equivalence(self, device, dtype, op, backend):
        """Test bounded numerical equivalence with eager execution."""
        torch._dynamo.reset()
        device_type = torch.device(device).type

        samples = self._get_sample_inputs(op, device, dtype)
        if not samples:
            self.skipTest(f"No samples for {op.name}")

        fn = op.get_op()

        def run_test():
            for sample in samples:
                args = (sample.input,) + tuple(sample.args)
                kwargs = sample.kwargs

                # Eager reference
                eager_out = fn(*args, **kwargs)

                # Compiled output
                compiled_fn = compile_fn(fn, backend)
                compiled_out = compiled_fn(*args, **kwargs)

                self._assert_compiled_matches_eager(
                    compiled_out,
                    eager_out,
                    dtype,
                    "eager_equivalence",
                    backend,
                    op.name,
                )

        self._run_with_expected_failure(
            device_type, op.name, backend, "eager_equivalence", dtype, run_test
        )

    # =========================================================================
    # Exhaustive/Sampled Unary Ufunc Tests
    # =========================================================================

    @onlyAccelerator
    @skipIfTorchDynamo("Test uses dynamo already")
    @ops(llm_unary_ops, allowed_dtypes=DTYPES)
    @parametrize("backend", BACKENDS)
    def test_unary_ufunc_numerical(self, device, dtype, op, backend):
        """Test unary ufuncs with exhaustive (16-bit) or sampled (fp32) inputs.

        For fp16 and bf16: exhaustively tests all 65536 possible bit patterns.
        For fp32: tests 64k sampled random bit patterns.

        Verifies bounded numerical equivalence between eager and compiled execution.
        """
        torch._dynamo.reset()
        device_type = torch.device(device).type

        fn = op.get_op()

        # Generate test values based on dtype
        if dtype in (torch.float16, torch.bfloat16):
            # Exhaustive: all 65536 possible values
            test_values = generate_exhaustive_16bit(dtype, device)
        else:
            # Sampled: 64k random bit patterns
            test_values = generate_sampled_fp32(NUM_SAMPLES, device)

        # On ROCm, restrict inputs to the op domain: out-of-domain values (NaN/Inf)
        # diverge bitwise between eager and compiled. CUDA keeps full bit-pattern coverage.
        if device_type == "cuda" and torch.version.hip is not None:
            test_values = _filter_unary_elementwise_tensor(test_values.clone(), op=op)

        # Eager reference
        eager_out = fn(test_values)

        # Compiled output
        compiled_fn = compile_fn(fn, backend)
        compiled_out = compiled_fn(test_values)

        def run_test():
            self._assert_compiled_matches_eager(
                compiled_out,
                eager_out,
                dtype,
                "unary_numerical",
                backend,
                op.name,
            )

        self._run_with_expected_failure(
            device_type, op.name, backend, "unary_numerical", dtype, run_test
        )

    # =========================================================================
    # Sampled Binary Ufunc Tests
    # =========================================================================

    @onlyAccelerator
    @skipIfTorchDynamo("Test uses dynamo already")
    @ops(llm_binary_ops, allowed_dtypes=DTYPES)
    @parametrize("backend", BACKENDS)
    def test_binary_ufunc_numerical(self, device, dtype, op, backend):
        """Test binary ufuncs on 64k sampled value pairs.

        For fp32: samples random 32-bit patterns.
        For fp16/bf16: samples from all possible 16-bit values.

        Verifies bounded numerical equivalence between eager and compiled execution.
        """
        torch._dynamo.reset()
        device_type = torch.device(device).type

        fn = op.get_op()

        # Generate sampled pairs
        x, y = generate_sampled_pairs(NUM_SAMPLES, dtype, device)

        # Eager reference
        eager_out = fn(x, y)

        # Compiled output
        compiled_fn = compile_fn(fn, backend)
        compiled_out = compiled_fn(x, y)

        def run_test():
            self._assert_compiled_matches_eager(
                compiled_out,
                eager_out,
                dtype,
                "binary_numerical",
                backend,
                op.name,
            )

        self._run_with_expected_failure(
            device_type, op.name, backend, "binary_numerical", dtype, run_test
        )


@requires_cuda_and_triton
class TestAlphaFMA(TestCase):
    hw_classification = HardwareClassification.CUDA

    @skipIfTorchDynamo("Test uses dynamo already")
    @ops(
        [op for op in binary_ufuncs if op.name == "sub"], allowed_dtypes=[torch.float32]
    )
    @config.patch(emulate_precision_casts=True)
    @parametrize("alpha", [1.5, -1.5])
    @parametrize("inplace", [False, True])
    def test_sub_alpha_fma(self, device, dtype, op, alpha, inplace):
        # Separate multiply/subtract rounding loses precision under cancellation.
        a = torch.full([256], alpha, device=device, dtype=dtype)
        b = torch.full([256], 1 + 2**-23, device=device, dtype=dtype)

        def fn(a, b):
            if inplace:
                return op.inplace_variant(a, b, alpha=alpha)
            return op(a, b, alpha=alpha)

        expected = fn(a.clone(), b)
        actual, (code,) = run_and_get_code(torch.compile(fn), a, b)
        self.assertIn("tl.fma", code)
        self.assertIn("'enable_fp_fusion': False", code)
        self.assertEqual(actual, expected, atol=0, rtol=0, exact_device=True)

    @skipIfTorchDynamo("Test uses dynamo already")
    @ops(
        [op for op in binary_ufuncs if op.name == "sub"],
        allowed_dtypes=[torch.float16, torch.bfloat16],
    )
    @config.patch(emulate_precision_casts=True)
    def test_alpha_fma_intermediate_rounding(self, device, dtype, op):
        a = torch.full([256], 4, device=device, dtype=dtype)
        b = torch.full_like(a, 1 / 3)
        c = torch.full_like(a, 1.6669921875)

        def fn(a, b, c):
            return op(op(a, b, alpha=2), c, alpha=2)

        actual, (code,) = run_and_get_code(torch.compile(fn), a, b, c)
        self.assertIn("tl.fma", code)
        self.assertIn("'enable_fp_fusion': False", code)
        self.assertEqual(actual, fn(a, b, c), atol=0, rtol=0, exact_device=True)

    @skipIfTorchDynamo("Test uses dynamo already")
    @ops(
        [op for op in binary_ufuncs if op.name == "sub"],
        allowed_dtypes=[torch.float32, torch.float16, torch.bfloat16],
    )
    @config.patch(emulate_precision_casts=True)
    @parametrize("other_is_tensor", [False, True])
    @parametrize("dynamic", [False, True])
    @parametrize("inplace", [False, True])
    def test_alpha_fma_scalar_precision(
        self, device, dtype, op, other_is_tensor, dynamic, inplace
    ):
        a = torch.full([256], 2, device=device, dtype=dtype)
        other = 1 / 3
        if other_is_tensor:
            other = torch.full_like(a, other)

        def fn(a, other):
            if inplace:
                return op.inplace_variant(a, other, alpha=6)
            return op(a, other, alpha=6)

        expected = fn(a.clone(), other)
        actual, (code,) = run_and_get_code(torch.compile(fn, dynamic=dynamic), a, other)
        if (
            torch.version.hip
            and dtype in (torch.float16, torch.bfloat16)
            and not other_is_tensor
        ):
            self.assertNotIn("tl.fma", code)
        else:
            self.assertIn("tl.fma", code)
        self.assertIn("'enable_fp_fusion': False", code)
        self.assertEqual(actual, expected, atol=0, rtol=0, exact_device=True)

    @skipIfTorchDynamo("Test uses dynamo already")
    @ops(
        [op for op in binary_ufuncs if op.name == "sub"],
        allowed_dtypes=[torch.float16, torch.bfloat16],
    )
    @config.patch(
        emulate_precision_casts=False, emulate_precision_casts_on_saved_tensors=True
    )
    def test_alpha_fma_saved_output_rounding(self, device, dtype, op):
        aten_op = getattr(torch.ops.aten, op.name).Tensor

        def policy(ctx, func, *args, **kwargs):
            if func == aten_op:
                return CheckpointPolicy.MUST_SAVE
            return CheckpointPolicy.PREFER_RECOMPUTE

        context_fn = functools.partial(create_selective_checkpoint_contexts, policy)

        def inner(a, b, c):
            return (op(a, b, alpha=2) * c).sum(dtype=torch.float32)

        def fn(a, b, c):
            return checkpoint(
                inner, a, b, c, use_reentrant=False, context_fn=context_fn
            )

        a = torch.full([256], 4, device=device, dtype=dtype)
        b = torch.full_like(a, 1 / 3)
        c = torch.ones_like(a, requires_grad=True)
        compiled_c = c.detach().clone().requires_grad_(True)
        expected = fn(a, b, c)
        expected.backward()
        actual, codes = run_and_get_code(torch.compile(fn), a, b, compiled_c)
        actual.backward()
        self.assertTrue(any("tl.fma" in code for code in codes))
        self.assertEqual(actual, expected, atol=0, rtol=0, exact_device=True)
        self.assertEqual(compiled_c.grad, c.grad, atol=0, rtol=0, exact_device=True)

    @skipIfTorchDynamo("Test uses dynamo already")
    @ops(
        [op for op in foreach_binary_op_db if op.name == "_foreach_sub"],
        allowed_dtypes=[torch.float32, torch.float64],
    )
    @config.patch(emulate_precision_casts=True)
    @parametrize("alpha", [0, -(2**63)])
    @parametrize("dynamic", [False, True])
    def test_foreach_sub_alpha_preserves_eager(self, device, dtype, op, alpha, dynamic):
        a = [torch.full([256], -0.0, device=device, dtype=dtype)]
        b = [torch.ones_like(a[0])]

        def fn(a, b, alpha):
            return op(a, b, alpha=alpha)

        actual, (code,) = run_and_get_code(
            torch.compile(fn, fullgraph=True, dynamic=dynamic), a, b, alpha
        )
        self.assertNotIn("tl.fma", code)
        self.assertIn("'enable_fp_fusion': False", code)
        expected = fn(a, b, alpha)
        self.assertEqual(actual, expected, atol=0, rtol=0, exact_device=True)
        self.assertEqual(torch.signbit(actual[0]), torch.signbit(expected[0]))


instantiate_device_type_tests(
    TestOpInfoProperties, globals(), except_for=["cpu"], allow_xpu=True
)

instantiate_device_type_tests(TestAlphaFMA, globals(), only_for="cuda")

if __name__ == "__main__":
    run_tests()
