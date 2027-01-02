"""
Public API for adding autotuning configs to Inductor-generated Triton kernels.

A kernel is described by a KernelDescriptor and configs are returned as
KernelConfigs, in terms of Triton block sizes. Inductor owns translating these
into its internal heuristics, so callers do not depend on how the default
configs are built.

Either set torch._inductor.config.triton.extra_kernel_configs (see
kernel_config_rules), or override InductorChoices.extra_kernel_configs and
install the subclass with config.inductor_choices_class or
register_inductor_choices, so its uuid() is part of the cache key. The hook is
called at codegen, possibly more than once per kernel (e.g. benchmark_fusion).
It is not called for cooperative reductions, combo kernels, fixed-config
kernels or native matmul. Configs that cannot launch on the kernel's size hints
are dropped. On GPUs of compute capability 10.0 and 10.3 (B200/GB200,
B300/GB300), a wide mix-order kernel loops over column chunks: it is a REDUCTION
kernel, not a PERSISTENT_REDUCTION one, so a REDUCTION rule with "replace" also
replaces the built-in configs of these kernels (up to 3: configs that become the
same when XBLOCK is cut, as below, count once), and PERSISTENT_REDUCTION rules
no longer match them. config.triton.mix_order_reduction_chunked=False
(TORCHINDUCTOR_MIX_ORDER_REDUCTION_CHUNKED=0) keeps them persistent kernels.
They match the REDUCTION rules of their own reduction hint: INNER for most,
DEFAULT for some, for example when their row reductions have different hints.
With the recommended B300/GB300 rules in config.py, the DEFAULT ones get configs
with a small R0_BLOCK, which only add compile time on their wide rows. Their
configs are changed in place: XBLOCK is cut to the largest power of 2 that is at
most the rule's x and TRITON_MAX_MIX_ORDER_XBLOCK (16) and divides the kernel's
split size (so a rule with "x": 128 runs with XBLOCK 16 or less), the split size
is added, and the NUM_STAGES kernel argument is set to 1; the rule's num_stages
is kept (see Note [Column-chunked mix-order kernels] in codegen/simd.py).

The configs are added to the ones Inductor generates. If one of the configs
that can launch has replace set (as the configs of a rule with "replace" do),
they are used instead of the generated ones, and the kernel fails to compile if
none of them compiles (e.g. for lack of registers or shared memory).
Deterministic mode ignores them either way.

The fields of KernelDescriptor and KernelConfig are BC surface. Adding a field
is not a break; changing or removing one bumps KERNEL_CONFIG_API_VERSION.
Subclasses overriding extra_kernel_configs must set kernel_config_api_version
to the version they target, and are ignored with a warning otherwise.
"""

from __future__ import annotations

import dataclasses
import warnings
from collections.abc import Mapping
from enum import Enum
from typing import Any, TYPE_CHECKING

from torch._inductor.runtime.hints import ReductionHint, TileHint
from torch.utils._ordered_set import OrderedSet


if TYPE_CHECKING:
    from collections.abc import Sequence

    from torch._inductor.runtime.hints import DeviceProperties


# BUMP THIS VERSION NUMBER FOR NON-BWD-COMPATIBLE CHANGES!
KERNEL_CONFIG_API_VERSION = 1

_BLOCK_PREFIXES = ("x", "y", "z0_", "z1_", "r0_", "r1_", "r2_")


class KernelKind(Enum):
    POINTWISE = "pointwise"
    # Loops over the reduction dimension(s) in blocks. Column-chunked mix-order
    # kernels are of this kind (Note [Column-chunked mix-order kernels] in
    # codegen/simd.py).
    REDUCTION = "reduction"
    # Loads the whole reduction dimension in one block, so configs have no
    # reduction block sizes.
    PERSISTENT_REDUCTION = "persistent_reduction"


@dataclasses.dataclass(frozen=True)
class KernelDescriptor:
    kind: KernelKind
    # ReductionHint for reductions, TileHint for 2D pointwise kernels.
    hint: ReductionHint | TileHint | None
    # Power-of-2 size hint per tiling prefix: "x", "y", "z0_", "r0_", "r1_", ...
    size_hints: Mapping[str, int]
    device: DeviceProperties
    num_loads: int
    num_stores: int
    num_reductions: int

    @property
    def ndim(self) -> int:
        """Number of non-reduction tiling dimensions."""
        return sum(1 for p in self.size_hints if not p.startswith("r"))

    @property
    def block_prefixes(self) -> frozenset[str]:
        """Prefixes a KernelConfig for this kernel must set block sizes for."""
        if self.kind == KernelKind.PERSISTENT_REDUCTION:
            return frozenset(p for p in self.size_hints if not p.startswith("r"))
        return frozenset(self.size_hints)


@dataclasses.dataclass(frozen=True)
class KernelConfig:
    # Block size per tiling prefix, e.g. {"x": 1, "r0_": 4096}. Powers of 2.
    # Inductor clamps them to the kernel's size hints.
    block: Mapping[str, int]
    num_warps: int
    num_stages: int = 1
    # ROCm only: Triton's waves_per_eu occupancy hint, as set by Inductor's own
    # ROCm heuristics (0 leaves it to the compiler). Ignored on other devices.
    waves_per_eu: int | None = None
    # Autotune over the extra configs alone, without the generated ones, if
    # this config can launch on the kernel's size hints.
    replace: bool = False

    def __post_init__(self) -> None:
        for prefix, size in self.block.items():
            if prefix not in _BLOCK_PREFIXES:
                raise ValueError(
                    f"unknown block prefix {prefix!r}, expected one of {_BLOCK_PREFIXES}"
                )
            if size < 1 or size & (size - 1):
                raise ValueError(
                    f"block size for {prefix!r} must be a power of 2, got {size}"
                )
        if not (1 <= self.num_warps <= 32) or self.num_warps & (self.num_warps - 1):
            raise ValueError(
                f"num_warps must be a power of 2 in [1, 32], got {self.num_warps}"
            )
        if self.num_stages < 1:
            raise ValueError(f"num_stages must be >= 1, got {self.num_stages}")
        if self.waves_per_eu is not None and self.waves_per_eu < 0:
            raise ValueError(f"waves_per_eu must be >= 0, got {self.waves_per_eu}")
        if not isinstance(self.replace, bool):
            raise TypeError(f"replace must be a bool, got {self.replace!r}")


@dataclasses.dataclass(frozen=True)
class KernelConfigRule:
    """Configs to add for every kernel matching kind, and hint/ndim/device_cc
    where set."""

    kind: KernelKind
    configs: tuple[KernelConfig, ...]
    hint: ReductionHint | TileHint | None = None
    ndim: int | None = None
    # DeviceProperties.cc values: the compute capability on CUDA (e.g. 103), the
    # architecture name on ROCm (e.g. "gfx950").
    device_cc: tuple[int | str, ...] | None = None

    def matches(self, kernel: KernelDescriptor) -> bool:
        return (
            self.kind == kernel.kind
            and (self.hint is None or self.hint == kernel.hint)
            and (self.ndim is None or self.ndim == kernel.ndim)
            and (self.device_cc is None or kernel.device.cc in self.device_cc)
        )


def version_mismatch(what: str) -> None:
    from torch._inductor import config

    msg = f"{what}, but the kernel config API version is {KERNEL_CONFIG_API_VERSION}"
    if config.triton.strict_kernel_config_version:
        raise RuntimeError(msg)
    warnings.warn(f"{msg}; ignoring it")


def kernel_config_rules(spec: Mapping[str, Any]) -> tuple[KernelConfigRule, ...]:
    """
    Parse rules from plain data, as set in config.triton.extra_kernel_configs
    (e.g. from a model's YAML). Names are KernelKind / ReductionHint / TileHint
    member names:

        {
            "version": 1,
            "rules": [
                {"kind": "REDUCTION", "hint": "INNER", "device_cc": [103],
                 "configs": [{"block": {"x": 1, "r0_": 4096}, "num_warps": 16}]},
                {"kind": "POINTWISE", "hint": "SQUARE", "ndim": 2,
                 "configs": [{"block": {"x": 32, "y": 16}, "num_warps": 16}]},
                {"kind": "REDUCTION", "device_cc": ["gfx942", "gfx950"],
                 "replace": True,
                 "configs": [{"block": {"x": 1, "r0_": 2048}, "num_warps": 8,
                              "waves_per_eu": 2}]},
            ],
        }

    The configs of a rule with "replace" set KernelConfig.replace. Rules written
    for another KERNEL_CONFIG_API_VERSION are ignored with a warning.
    """
    if not spec:
        return ()
    if not isinstance(spec, Mapping):
        raise TypeError(
            f'extra_kernel_configs must be {{"version": ..., "rules": [...]}}, got {type(spec).__name__}'
        )
    if (version := spec.get("version")) != KERNEL_CONFIG_API_VERSION:
        version_mismatch(f"config.triton.extra_kernel_configs has version {version}")
        return ()
    rule_fields = OrderedSet(
        ["kind", "hint", "ndim", "device_cc", "replace", "configs"]
    )
    config_fields = OrderedSet(["block", "num_warps", "num_stages", "waves_per_eu"])
    rules = []
    for entry in spec["rules"]:
        unknown = OrderedSet(entry) - rule_fields
        if unknown:
            raise ValueError(f"unknown kernel config rule fields {sorted(unknown)}")
        configs = []
        for c in entry["configs"]:
            unknown = OrderedSet(c) - config_fields
            if unknown:
                raise ValueError(f"unknown kernel config fields {sorted(unknown)}")
            configs.append(
                KernelConfig(
                    block=dict(c["block"]),
                    num_warps=c["num_warps"],
                    num_stages=c.get("num_stages", 1),
                    waves_per_eu=c.get("waves_per_eu"),
                    replace=entry.get("replace", False),
                )
            )
        kind = KernelKind[entry["kind"]]
        hint: ReductionHint | TileHint | None = None
        if (hint_name := entry.get("hint")) is not None:
            hint_enum = TileHint if kind == KernelKind.POINTWISE else ReductionHint
            hint = hint_enum[hint_name]
        device_cc = entry.get("device_cc")
        if device_cc is not None and not (
            isinstance(device_cc, (list, tuple))
            and all(
                (isinstance(cc, int) and not isinstance(cc, bool))
                or (isinstance(cc, str) and not cc.isdigit())
                for cc in device_cc
            )
        ):
            raise TypeError(
                "device_cc must be a list of DeviceProperties.cc values, e.g. [103] "
                f'on CUDA or ["gfx950"] on ROCm, got {device_cc!r}'
            )
        rules.append(
            KernelConfigRule(
                kind=kind,
                hint=hint,
                ndim=entry.get("ndim"),
                device_cc=tuple(device_cc) if device_cc is not None else None,
                configs=tuple(configs),
            )
        )
    return tuple(rules)


def lookup_kernel_configs(
    rules: Sequence[KernelConfigRule], kernel: KernelDescriptor
) -> list[KernelConfig]:
    """Configs of all matching rules whose block prefixes fit the kernel."""
    result = []
    for rule in rules:
        if rule.matches(kernel):
            for c in rule.configs:
                if frozenset(c.block) == kernel.block_prefixes:
                    result.append(c)
    return result
