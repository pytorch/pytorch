# Shared with declarations loaded before torch is built.
# Kernel support is broader than override admission.
import os


POINTWISE_ARCH_MAJORS: tuple[int, ...] = (10,)
_POINTWISE_PRODUCTION_CAPABILITIES = ((10, 7),)
_POINTWISE_TEST_CAPABILITIES = ((10, 0), (10, 3), (10, 7))
POINTWISE_OVERRIDE_CAPABILITIES: tuple[tuple[int, int], ...] = (
    _POINTWISE_TEST_CAPABILITIES
    if os.getenv("TORCH_NATIVE_POINTWISE_TESTING") == "1"
    else _POINTWISE_PRODUCTION_CAPABILITIES
)
POINTWISE_AOT_DTYPES = {"float32": ("at::kFloat", 4), "bfloat16": ("at::kBFloat16", 2)}
POINTWISE_HOST_CACHE_LIMIT = 256
POINTWISE_REFERENCE_LANES = 148 * 2048
POINTWISE_DENSE_MIN = 8 * 1024 * 1024
POINTWISE_PADDED_TMA_MIN = 16 * 1024 * 1024
POINTWISE_TMA_SHAPES = ((64, 96), (1024, 1024))
TMA_TILE = 32
TMA_STAGES = 6
TMA_THREADS = 128
TMA_SMEM_ALIGNMENT = 1024
RNG_BLOCK = 256
ITERATION_DIMS = 32
TRANSPOSE_TILE = 64
TRANSPOSE_PACKED_TILE = 32
TRANSPOSE_GRID_LIMIT = 65535
COPY_DENSE_MIN_BYTES = 64 * 1024 * 1024
COPY_DENSE_WORK_PER_THREAD = 8
# Fixed B200 copy presets (threads per block, vectors per thread) by source dtype.
COPY_CONVERSION_LAUNCH = {"bfloat16": (128, 2), "float32": (128, 4)}
TRANSPOSE_PAYLOAD_THREADS = 128
TRANSPOSE_PAYLOAD_VECTORS_PER_THREAD = 2
TRANSPOSE_PAYLOAD_CHUNK = (
    TRANSPOSE_PAYLOAD_THREADS * TRANSPOSE_PAYLOAD_VECTORS_PER_THREAD
)
TRANSPOSE_VECTOR_MIN_BYTES = {1: 256 * 1024, 2: 256 * 1024, 4: 4 * 1024 * 1024}
TRANSPOSE_TMA_MIN_ELEMS = {1: 4 * 1024 * 1024, 2: 4 * 1024 * 1024, 4: 32 * 1024 * 1024}


def pointwise_aot_archs() -> tuple[str, ...]:
    return tuple(
        f"sm_{major * 10}{'f' if major >= 10 else ''}"
        for major in POINTWISE_ARCH_MAJORS
    )


def pointwise_aot_arch_check() -> str:
    allowed = " || ".join(
        f"(_naot_props->major == {major} && _naot_props->minor == {minor})"
        for major, minor in _POINTWISE_PRODUCTION_CAPABILITIES
    )
    testing = " || ".join(
        f"(_naot_props->major == {major} && _naot_props->minor == {minor})"
        for major, minor in _POINTWISE_TEST_CAPABILITIES
    )
    return f"""if (!({allowed})) {{
  if (!({testing})) return false;
  if (!c10::utils::check_env("TORCH_NATIVE_POINTWISE_TESTING").value_or(false)) return false;
}}
"""


# B200 graph measurements retain the smallest set within 1% of existing presets.
PointwisePresets = tuple[tuple[int, int, int], ...]
_M = 1024**2
_FP64_PRESETS: dict[str, PointwisePresets] = {
    name: presets
    for names, presets in (
        ("neg", ((0, 1, 128), (4 * _M, 2, 128))),
        (
            "abs round sqrt rsqrt rad2deg sinc div fmin hypot lerp",
            ((0, 1, 128), (2 * _M, 2, 128)),
        ),
        ("sign floor ceil frac angle", ((0, 1, 128), (2 * _M, 4, 128))),
        (
            "trunc reciprocal maximum heaviside",
            ((0, 1, 128), (2 * _M, 2, 128), (4 * _M, 4, 128)),
        ),
        ("exp erf", ((0, 1, 128), (8 * _M, 4, 256))),
        ("exp2", ((0, 1, 128), (8 * _M, 4, 128))),
        ("expm1 tan sigmoid cosh", ((0, 1, 128), (8 * _M, 2, 128))),
        ("log", ((0, 1, 128), (16 * _M, 2, 128))),
        (
            (
                "log2 log10 log1p sin cos asin acos tanh erfc asinh acosh atanh "
                "mish deg2rad entr atan2 logaddexp logaddexp2 xlogy pow xlog1py "
                "addcmul addcdiv"
            ),
            ((0, 1, 128),),
        ),
        ("atan silu", ((0, 1, 128), (16 * _M, 4, 128))),
        ("sinh", ((0, 1, 128), (2 * _M, 2, 128), (8 * _M, 4, 256))),
        ("add sub rsub mul minimum fmax", ((0, 1, 128), (4 * _M, 4, 128))),
    )
    for name in names.split()
}
_OP_ALIASES = {
    "sgn": "sign",
    "roundeven": "round",
    "special_entr": "entr",
    "special_xlog1py": "xlog1py",
    "clamp_min": "maximum",
    "clamp_max": "minimum",
}


def pointwise_preset_name(op: str) -> str:
    name = op.removeprefix("_").split(".")[0]
    return _OP_ALIASES.get(name, name)


def pointwise_presets(
    op: str,
    compute_bits: int,
    storage_bits: int,
    nin: int,
    *,
    dtype: str = "",
    rowgap: bool = False,
) -> PointwisePresets:
    """Return ascending (minimum elements, work per thread, vector bits) presets."""
    name = pointwise_preset_name(op)
    if rowgap:
        if (
            name == "add"
            and dtype == "float16"
            and compute_bits == 32
            and storage_bits < 32
        ):
            return ((0, 1, 128), (2 * 1024**2, 4, 256))
        return ((0, 1, 128),)
    if compute_bits == 64:
        if dtype == "float64" and name in _FP64_PRESETS:
            return _FP64_PRESETS[name]
        return (
            (0, 1, 128),
            (1536 * 1024, 2, 128),
            (3 * 1024**2, 4, 128),
            (8 * 1024**2, 4, 256),
        )
    if compute_bits == 32:
        if name == "pow" and dtype == "bfloat16" and storage_bits == 16 and nin == 2:
            return ((0, 1, 32), (POINTWISE_DENSE_MIN, 1, 128))
        if name == "sin" and storage_bits >= 32:
            return ((0, 1, 128),)
        if name == "sin" and dtype == "float16":
            return ((0, 1, 128), (4 * 1024**2, 2, 128))
        if storage_bits < 32 and nin == 1:
            if dtype == "bfloat16" and name in ("neg", "add", "mul"):
                return ((0, 1, 64), (_M, 1, 128), (POINTWISE_DENSE_MIN, 4, 128))
            return ((0, 1, 64), (POINTWISE_DENSE_MIN, 4, 128))
        return ((0, 1, 128), (POINTWISE_DENSE_MIN, 2, 128))
    return ((0, 1, 128), (384 * 1024, 2, 128), (768 * 1024, 4, 128))
