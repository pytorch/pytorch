"""
The forms of PTX's cvt instruction that Inductor's Triton code for
Tensor.to(..., round=...) uses, and how to convert with them. Only planning
imports Triton (for the PTX version that it emits).
"""

import dataclasses
import functools
import itertools
import logging
import math

import torch


log = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class Cvt:
    """
    A form of PTX's cvt. min_cc is the lowest compute capability that has it on
    any target or, for family-specific forms (which need an sm_XXa or sm_XXf
    target, and Triton compiles for sm_XXa from sm_90), in each family
    (cc // 10), by family. pack is the number of values that it converts at
    once (into an x2 type). satfinite is whether it has the .satfinite modifier
    (mandatory where given): values past the largest finite one, infinities
    included, give the largest finite value. min_ptx is the PTX ISA version
    that introduced it, numbered as Triton does (e.g. 81 for 8.1): Triton
    emits the newest that its ptxas supports, which can be older (e.g. 8.8 for
    sm_100 with Triton 3.6).
    """

    min_cc: int | dict[int, int]
    min_ptx: int
    pack: int = 1
    satfinite: bool = False

    def supports(self, cc: int, ptx: int) -> bool:
        if ptx < self.min_ptx:
            return False
        if isinstance(self.min_cc, int):
            return cc >= self.min_cc
        return cc >= self.min_cc.get(cc // 10, math.inf)


# The forms of cvt.{rounding}.{dst}.{src} by (src, dst, rounding), from the cvt
# section of the PTX ISA 9.4 docs.
CVT: dict[tuple[str, str, str], list[Cvt]] = {}


def _cvt(key: tuple[list[str], list[str], list[str]], cvt: Cvt) -> None:
    for k in itertools.product(*key):
        CVT.setdefault(k, []).append(cvt)


_ALL_ROUNDINGS = ["rn", "rz", "rp", "rm"]
_cvt(
    (["f64"], ["f32", "f16"], _ALL_ROUNDINGS),
    Cvt(min_cc=13, min_ptx=10),
)
_cvt(
    (["f64", "f16"], ["bf16"], _ALL_ROUNDINGS),
    Cvt(min_cc=90, min_ptx=78),
)
_cvt(
    (["bf16"], ["f16"], _ALL_ROUNDINGS),
    Cvt(min_cc=90, min_ptx=78),
)
_cvt(
    (["f32"], ["f16", "bf16"], ["rn", "rz"]),
    Cvt(min_cc=80, min_ptx=70, pack=2),
)
_cvt(
    (["f32"], ["f16"], _ALL_ROUNDINGS),
    Cvt(min_cc=10, min_ptx=10),
)
_cvt(
    (["f32"], ["bf16"], _ALL_ROUNDINGS),
    Cvt(min_cc=80, min_ptx=70),
)
# In PTX 8.1, but ptxas 12.8 and 12.9 miscompile code that takes the second
# value of its pair apart (e.g. converting it back to float32 in round_toward):
# they read registers that hold something else. ptxas 13.0 compiles it
# correctly. Triton 3.9 compiles sm_89 with its bundled ptxas 12.9 (and sm_90
# and newer with ptxas 13), so min_ptx asks for PTX 9.0, which comes with
# ptxas 13.0 (as when TRITON_PTXAS_PATH points to a newer ptxas). See
# https://github.com/triton-lang/triton/issues/13287.
_cvt(
    (["f32", "f16"], ["e4m3", "e5m2"], ["rn"]),
    Cvt(min_cc=89, min_ptx=90, pack=2, satfinite=True),
)
_cvt(
    (["bf16"], ["e4m3", "e5m2"], ["rn"]),
    Cvt(min_cc={10: 100, 11: 110, 12: 120}, min_ptx=91, pack=2, satfinite=True),
)
_cvt(
    (["f32", "f16", "bf16"], ["e4m3", "e5m2"], ["rz"]),
    Cvt(min_cc={10: 107}, min_ptx=94, pack=2, satfinite=True),
)
_cvt(
    (["f32", "bf16"], ["ue8m0"], ["rz", "rp"]),
    Cvt(min_cc={10: 100, 11: 110, 12: 120}, min_ptx=86, pack=2),
)
_cvt(
    (["f32", "f16", "bf16"], ["ue5m3"], ["rn", "rz", "rp"]),
    Cvt(min_cc={10: 107}, min_ptx=94, pack=2, satfinite=True),
)

PTX_TYPES = {
    torch.float64: "f64",
    torch.float32: "f32",
    torch.float16: "f16",
    torch.bfloat16: "bf16",
    torch.float8_e4m3fn: "e4m3",
    torch.float8_e5m2: "e5m2",
    torch.float8_e8m0fnu: "ue8m0",
    torch.float8_e5m3fnu: "ue5m3",
}


PTX_ROUNDINGS = {
    "to_nearest_even": "rn",
    "toward_zero": "rz",
    "toward_positive": "rp",
    "toward_negative": "rm",
}


def triton_version_is_sufficient() -> bool:
    """Whether Triton is recent enough for plans: 3.6 miscompiles round_toward
    to float8 dtypes and has no float8_e5m2 constants (for round_overflow).
    3.7 compiles Inductor's code, but not an eager Triton kernel that takes a
    plan as nested constexpr tuples (holding strings), such as #207376's."""
    from torch.utils._triton import get_triton_version

    return get_triton_version() >= (3, 8)


@functools.cache
def triton_ptx_version(cc: int) -> int:
    """The PTX ISA version of Triton's code for cc (e.g. 94 for 9.4), or 0 if
    it cannot be found, which no form has."""
    try:
        from triton.backends.nvidia.compiler import get_ptxas, ptx_get_version

        return ptx_get_version(get_ptxas(cc).version)
    except Exception:
        log.info("no PTX version of Triton's code for sm_%d", cc, exc_info=True)
        return 0


def find_cvt(
    src_dtype: torch.dtype, dtype: torch.dtype, rounding: str, ccs: tuple[int, ...]
) -> Cvt | None:
    """The form of cvt from src_dtype to dtype in rounding (the round argument
    of Tensor.to, or "to_odd", which none has) that every compute capability in
    ccs has in Triton's code, if any: packed if possible, as it converts two
    values at once."""
    if src_dtype not in PTX_TYPES or dtype not in PTX_TYPES:
        return None
    if rounding not in PTX_ROUNDINGS:
        return None
    key = (PTX_TYPES[src_dtype], PTX_TYPES[dtype], PTX_ROUNDINGS[rounding])
    if key not in CVT:
        return None
    targets = [(cc, triton_ptx_version(cc)) for cc in ccs]
    cvts = [c for c in CVT[key] if all(c.supports(*t) for t in targets)]
    return max(cvts, key=lambda cvt: cvt.pack, default=None)


@dataclasses.dataclass(frozen=True)
class Step:
    """
    A conversion of a plan, from src to dtype in rounding: with cvt or, where
    adjusted, with Triton's conversion to nearest stepped in the rounding
    direction by triton_helpers.round_toward.
    """

    src: torch.dtype
    dtype: torch.dtype
    rounding: str
    cvt: Cvt
    adjusted: bool


def cvt_inline_asm(step: Step) -> tuple[str, str]:
    """The asm and constraints of the cvt of step (not adjusted) for
    tl.inline_asm_elementwise with pack=step.cvt.pack (step.dtype as the result
    type, or tl.uint8 for float8_e8m0fnu and float8_e5m3fnu)."""
    src_dtype, dtype, rounding, cvt = step.src, step.dtype, step.rounding, step.cvt
    x2 = "x2" if cvt.pack == 2 else ""
    if src_dtype.itemsize == 2:
        # Triton packs 16-bit values into one register, which PTX converts
        # half by half.
        src = PTX_TYPES[src_dtype] + x2
        sources, src_constraints = "$1", ["r" if cvt.pack == 2 else "h"]
    else:
        # PTX puts its first source in the upper half of a packed result, so
        # packed forms take the values in reverse.
        src = PTX_TYPES[src_dtype]
        sources = ", ".join(f"${i}" for i in reversed(range(1, cvt.pack + 1)))
        src_constraints = ["d" if src_dtype == torch.float64 else "f"] * cvt.pack
    satfinite = ".satfinite" if cvt.satfinite else ""
    dst = PTX_TYPES[dtype] + x2
    asm = f"cvt.{PTX_ROUNDINGS[rounding]}{satfinite}.{dst}.{src} $0, {sources};"
    bits = dtype.itemsize * 8 * cvt.pack
    out_constraint = "=f" if dtype == torch.float32 else {16: "=h", 32: "=r"}[bits]
    return asm, ",".join([out_constraint] + src_constraints)


# Round |x|.
UNSIGNED = frozenset([torch.float8_e8m0fnu, torch.float8_e5m3fnu])
# Values past the largest finite one give it, infinities included.
SATURATES = frozenset([torch.float8_e4m3fn, torch.float8_e5m3fnu])


def _step(
    src: torch.dtype, dtype: torch.dtype, rounding: str, ccs: tuple[int, ...]
) -> Step | None:
    if cvt := find_cvt(src, dtype, rounding, ccs):
        return Step(src, dtype, rounding, cvt, adjusted=False)
    if cvt := find_cvt(src, dtype, "to_nearest_even", ccs):
        return Step(src, dtype, rounding, cvt, adjusted=True)
    return None


@functools.cache
def plan(
    src_dtype: torch.dtype, dtype: torch.dtype, rounding: str, ccs: tuple[int, ...]
) -> tuple[Step, ...] | None:
    """
    How code for the compute capabilities ccs converts from src_dtype to dtype
    in rounding (the round argument of Tensor.to): in one step, or in two
    through float32 (in the same direction, which gives the same result, or,
    to nearest, rounded to odd, which the second step then rounds once), or not
    at all for lack of instructions. From float16 or bfloat16, only with an
    instruction from them; otherwise the steps start from the values widened
    to float32 (exactly), which callers that cannot keep 16-bit values (such as
    Inductor, whose fused producers hand over float32 values) ask for. The steps
    take the magnitude of the values for UNSIGNED dtypes.
    """
    if dtype in UNSIGNED and rounding == "toward_negative":
        rounding = "toward_zero"
    if src_dtype in (torch.float16, torch.bfloat16):
        if cvt := find_cvt(src_dtype, dtype, rounding, ccs):
            return (Step(src_dtype, dtype, rounding, cvt, adjusted=False),)
        src_dtype = torch.float32
    if step := _step(src_dtype, dtype, rounding, ccs):
        return (step,)
    mid = "to_odd" if rounding == "to_nearest_even" else rounding
    first = _step(src_dtype, torch.float32, mid, ccs)
    second = _step(torch.float32, dtype, rounding, ccs)
    return (first, second) if first and second else None


def saturation(dtype: torch.dtype) -> float:
    """round_toward's SATURATION for dtype."""
    return torch.finfo(dtype).max if dtype in SATURATES else 0.0


def overflow(step: Step) -> tuple[float, float, float] | None:
    """
    triton_helpers.round_overflow's LARGEST, HALFWAY and OVERFLOW, where the
    instruction of step (the last of a plan) saturates and its dtype does not,
    or the reverse.
    """
    dtype = step.dtype
    if step.cvt.satfinite == (dtype in SATURATES):
        return None
    largest, eps = torch.finfo(dtype).max, torch.finfo(dtype).eps
    # Past largest by half the spacing of its binade.
    halfway = largest + math.ldexp(eps, math.frexp(largest)[1] - 2)
    return largest, halfway, largest if dtype in SATURATES else math.inf
