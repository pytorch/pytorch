# Copyright (c) Meta Platforms, Inc. and affiliates
import math
from collections.abc import Callable, Sequence

import torch
from torch._ops import OpOverload
from torch._prims_common import is_integer_dtype
from torch.distributed.tensor._dtensor_spec import TensorMeta
from torch.distributed.tensor._op_schema import ArgsType, KwargsType, RuntimeSchemaInfo
from torch.distributed.tensor._ops.single_dim_strategy import (
    _ShardingPlaceholder,
    register_single_dim_strategy,
)
from torch.distributed.tensor._ops.utils import infer_broadcast_dims_map
from torch.distributed.tensor.placement_types import Partial, Placement, Replicate


aten = torch.ops.aten
prims = torch.ops.prims


# Partial rules for a pointwise op: a fixed list, or a callable that picks them
# from the op's args_schema (e.g. by the value of a Python scalar arg). Contract
# for a callable: every value it reads from args_schema must be part of the
# sharding cache key (see static_argnum in _register_single_dim_pointwise),
# otherwise a cached strategy computed for one value is reused for another.
# List ops (foreach / fused) do not key on their scalars, so they cannot use a
# callable.
_PartialExtraRulesList = Sequence[Sequence[Placement | _ShardingPlaceholder]]
_PartialExtraRules = (
    _PartialExtraRulesList | Callable[[ArgsType], _PartialExtraRulesList]
)


def _common_pointwise_single_dim_strategy(
    partial_extra_rules: _PartialExtraRules | None = None,
) -> Callable[
    [OpOverload, ArgsType, KwargsType], list[list[Placement | _ShardingPlaceholder]]
]:
    """Factory for single-dim strategies that add partial placement rules.

    ``partial_extra_rules`` may be a callable of ``args_schema`` (see
    ``_PartialExtraRules``); every value it reads must be in the sharding cache
    key.

    Returns strategies shaped [output, *args] only.  Tensor kwarg placements
    (e.g. ``out``, ``lr``) are appended by the wrapper in
    ``_register_single_dim_pointwise``.
    """

    def strategy(
        op: OpOverload,
        args_schema: ArgsType,
        kwargs_schema: KwargsType,
    ) -> list[list[Placement | _ShardingPlaceholder]]:
        tensor_arg_metas: list[TensorMeta] = [
            arg for arg in args_schema if isinstance(arg, TensorMeta)
        ]
        common_shape = torch.broadcast_shapes(
            *[arg.shape for arg in args_schema if isinstance(arg, TensorMeta)]
        )
        # For multi-output ops (e.g. frexp), all outputs share the same
        # pointwise sharding, so replicate the output placement.
        num_outputs = sum(1 for r in op._schema.returns if "Tensor" in str(r.type))
        placements: list[list[Placement | _ShardingPlaceholder]] = []
        for i in range(len(common_shape)):
            shard_placements: list[Placement | _ShardingPlaceholder] = [
                _ShardingPlaceholder(i)
            ] * num_outputs
            for arg in tensor_arg_metas:
                common_dim_to_arg_dim = infer_broadcast_dims_map(
                    common_shape, arg.shape
                )
                # If the output shard dim maps to an input dim, shard that
                # input dim; otherwise it was broadcast, so replicate.
                if common_dim_to_arg_dim[i] >= 0:
                    shard_placements.append(
                        _ShardingPlaceholder(common_dim_to_arg_dim[i])
                    )
                else:
                    shard_placements.append(Replicate())
            placements.append(shard_placements)
        rules = (
            partial_extra_rules(args_schema)
            if callable(partial_extra_rules)
            else partial_extra_rules
        )
        if rules:
            n_tensors = len(tensor_arg_metas)
            expected_len = num_outputs + n_tensors
            for rule in rules:
                # Filter rather than assert: some ops (e.g. mul.Tensor) mix
                # unary rules (len 2, for scalar promotion) and binary rules
                # (len 3, for tensor-tensor), so mismatched lengths are expected.
                # see _MUL_RULES to see how _UNARY_LINEAR_RULES handles the
                # scalar promotion case
                if len(rule) == expected_len:
                    placements.append(list(rule))
        return placements

    return strategy


def _is_list_op(op: OpOverload) -> bool:
    """Returns True if op is a foreach, amp_foreach, or fused op."""
    name = op.name()
    return name.startswith(("aten::_foreach_", "aten::_amp_foreach_", "aten::_fused_"))


# The state_steps arg of fused adam / adamw is a Replicate scalar tensor, which will be put on
# the compute_mesh of an op across all parameter groups, even when not all parameter groups
# are on the same device mesh. This idx will help avoid hitting exceptions or unnecessary
# redistribute during sharding propagation.
_FUSED_OP_SCALAR_IDX = 5

# Ops registered with extra Partial rules; populated by _register_single_dim_pointwise
# when partial_extra_rules is not None, to avoid double-registration from tag discovery.
_specially_registered_ops: set[OpOverload] = set()

# Linear ops whose Partial("avg") rules hold only when the operands placed at
# Partial("avg") are floating (or complex); populated below. An integer
# Partial("avg") reduces as a wrapped sum followed by a truncating division,
# which commutes with neither wraparound nor truncation. E.g. uint8 P(avg)
# with locals [0], [1] is 0, but negating first gives locals [0], [255], which
# average to 127; int32 P(avg) [0], [1] times 2 gives avg([0, 2]) = 1 instead
# of 0 * 2 = 0. A floating P(avg) combined with an integer Replicate operand
# is unaffected (the op computes in floating point). The per-element overloads
# of the foreach ops must be in the set too: strategy_fn receives those.
_avg_needs_floating_ops: set[OpOverload] = set()


def _is_exact_avg_dtype(dtype: torch.dtype) -> bool:
    return dtype.is_floating_point or dtype.is_complex


def _is_max_min_commutes_with_cast(
    src_dtype: torch.dtype, dst_dtype: torch.dtype
) -> bool:
    """Check whether casting commutes with max/min reduction.
    cast(max(a, b)) == max(cast(a), cast(b))
    """
    if src_dtype == dst_dtype:
        return True
    if not (is_integer_dtype(src_dtype) and is_integer_dtype(dst_dtype)):
        return False
    src, dst = torch.iinfo(src_dtype), torch.iinfo(dst_dtype)
    return dst.min <= src.min and src.max <= dst.max


def _register_single_dim_pointwise(
    op: OpOverload,
    partial_extra_rules: _PartialExtraRules | None = None,
    static_argnum: int = 0,
) -> None:
    """Register a pointwise single-dim strategy for op.

    static_argnum: non-tensor args from this index on are part of the sharding
    cache key (ignored for list ops, which key on none of their scalars). A
    callable partial_extra_rules may only read args in the key, so it is
    rejected for list ops.
    """
    if partial_extra_rules is not None:
        _specially_registered_ops.add(op)
    if callable(partial_extra_rules) and _is_list_op(op):
        raise AssertionError(
            f"{op}: callable partial_extra_rules read the op's scalar args, but "
            "list ops do not key the sharding cache on them"
        )
    inner_fn = _common_pointwise_single_dim_strategy(
        partial_extra_rules=partial_extra_rules
    )

    # Wrap to append tensor kwarg placements in schema declaration order.
    # out = output placement (s[0]); everything else (e.g. lr) = Replicate.
    # TODO: move kwargs handling upstream if this works
    def strategy_fn(
        op: OpOverload,
        args: ArgsType,
        kwargs: KwargsType,
        _fn: Callable = inner_fn,
    ) -> list[list[Placement | _ShardingPlaceholder]]:
        strategies = _fn(op, args, kwargs)
        if op in _avg_needs_floating_ops:
            # Strategies are [*outputs, *tensor args]; drop those that place a
            # non-floating tensor arg at Partial("avg").
            tensor_args = [a for a in args if isinstance(a, TensorMeta)]
            num_outputs = len(strategies[0]) - len(tensor_args) if strategies else 0
            strategies = [
                s
                for s in strategies
                if not any(
                    p == Partial("avg") and not _is_exact_avg_dtype(m.dtype)
                    for p, m in zip(s[num_outputs:], tensor_args)
                )
            ]
        dst = (
            args[0]
            if op in (aten.copy_.default, prims.copy_to.default)
            else kwargs.get("out")
        )
        if isinstance(dst, TensorMeta):
            metas = [arg for arg in args if isinstance(arg, TensorMeta)]
            for i, row in enumerate(strategies):
                out = row[0]
                if not isinstance(out, Partial) or out.reduce_op not in ("max", "min"):
                    continue

                # Reduce before cast that does not commute with max / min.
                row = row.copy()
                for j, meta in enumerate(metas, start=1):
                    p = row[j]
                    if isinstance(p, Partial) and not _is_max_min_commutes_with_cast(
                        meta.dtype, dst.dtype
                    ):
                        row[j] = Replicate()
                strategies[i] = row
        kw_names = [k for k, v in kwargs.items() if isinstance(v, TensorMeta)]
        if not kw_names:
            return strategies
        return [
            s + [s[0] if name == "out" else Replicate() for name in kw_names]
            for s in strategies
        ]

    if _is_list_op(op):
        schema_info = RuntimeSchemaInfo(needs_pytree=True)
    else:
        schema_info = RuntimeSchemaInfo(static_argnum, static_kwargkey=["out"])
    # Fused ops (e.g. _fused_adam_) have state_steps on a potentially different
    # mesh; see the note in expand_to_full_mesh_op_strategy for details.
    different_mesh_args: list[int] | None = None
    if op.name().startswith("aten::_fused_"):
        different_mesh_args = [_FUSED_OP_SCALAR_IDX]
    register_single_dim_strategy(
        op,
        schema_info=schema_info,
        allow_uneven_sharding=True,
        allow_uneven_peer_layouts=True,
        allow_unbacked_sharding=True,
        different_mesh_args=different_mesh_args,
    )(strategy_fn)


_UNARY_LINEAR_RULES: list[list[Placement]] = [
    [Partial("sum"), Partial("sum")],
    [Partial("avg"), Partial("avg")],
]

binary_additive_ops = [
    aten.add.Tensor,
    aten.add_.Tensor,
    aten.add.out,
    aten.sub.Tensor,
    aten.sub_.Tensor,
    aten.sub.out,
    # foreach variants
    aten._foreach_add.List,
    aten._foreach_add_.List,
    aten._foreach_sub.List,
    aten._foreach_sub_.List,
]

_BINARY_ADDITIVE_RULES: list[list[Placement]] = [
    [Partial("sum"), Partial("sum"), Partial("sum")],
    [Partial("avg"), Partial("avg"), Partial("avg")],
    # P(avg), R -> P(avg): adding/subtracting a replicated value preserves avg.
    # sum would result in R being added n times, n = num_ranks.
    # P(max/min), R is excluded: inf - inf creates a NaN on one rank only, and
    # NCCL's all_reduce MAX/MIN ignores NaN. E.g. P(max) with local values
    # [inf, 1] plus R(-inf) gives max(nan, -inf) = -inf instead of inf - inf = nan.
    [Partial("avg"), Partial("avg"), Replicate()],
    # R, P(avg) -> P(avg): avg is linear so this holds for any alpha
    # (R, P(max/min) excluded: negative alpha would flip the ordering)
    [Partial("avg"), Replicate(), Partial("avg")],
]

for op in binary_additive_ops:
    _register_single_dim_pointwise(op, _BINARY_ADDITIVE_RULES)

# complex(re, im) = re + i * im is linear in both args, so it takes add's sum/avg
# rules. Those have no max/min rows, which complex must not get either: complex
# numbers are unordered, so c10d cannot reduce a complex Partial("max"/"min").
_register_single_dim_pointwise(aten.complex.default, _BINARY_ADDITIVE_RULES)

# mul: partials propagate through either arg. div: only through numerator.
binary_mul_ops = [
    aten.mul.Tensor,
    aten.mul_.Tensor,
    aten.mul.out,
    # foreach variants
    aten._foreach_mul.List,
    aten._foreach_mul_.List,
    aten._foreach_mul.Tensor,
    aten._foreach_mul_.Tensor,
]
binary_div_ops = [
    aten.div.Tensor,
    aten.div_.Tensor,
    aten.div.out,
    # foreach variants
    aten._foreach_div.List,
    aten._foreach_div_.List,
    aten._foreach_div.Tensor,
    aten._foreach_div_.Tensor,
]

# _UNARY_LINEAR_RULES handles the scalar promotion case: Python's __mul__/__truediv__
# promote scalars to 0-dim tensors, so aten.mul.Scalar dispatches as aten.mul.Tensor
# with n_tensors=1, matching the length-2 unary rules.
_MUL_RULES: list[list[Placement]] = [
    [Partial("sum"), Partial("sum"), Replicate()],
    [Partial("avg"), Partial("avg"), Replicate()],
    [Partial("sum"), Replicate(), Partial("sum")],
    [Partial("avg"), Replicate(), Partial("avg")],
]


# (a + b) / d = a/d + b/d. With IEEE special values this fails for d = 0
# ((2 + -1) / 0 = inf, but 2/0 + -1/0 = inf - inf = nan); a Replicate tensor
# divisor's values are not known during propagation, and this is accepted as a
# known gap (inf vs nan for a zero divisor), so the partial passes through.
_DIV_RULES: list[list[Placement]] = [
    [Partial("sum"), Partial("sum"), Replicate()],
    [Partial("avg"), Partial("avg"), Replicate()],
]


def _div_scalar_partial_rules(args_schema: ArgsType) -> list[list[Placement]]:
    # The scalar divisor is known (and in the cache key) for div.Scalar, so a
    # zero divisor reduces the partial first instead of giving nan. Only for
    # the out-of-place op: in-place div_.Scalar cannot change self's placement,
    # so it keeps the static rules (the same accepted gap as div_.Tensor).
    divisor = args_schema[1]
    if isinstance(divisor, (bool, int, float, complex)) and divisor != 0:
        return _UNARY_LINEAR_RULES
    return []


for op in binary_mul_ops:
    _register_single_dim_pointwise(op, _UNARY_LINEAR_RULES + _MUL_RULES)

for op in binary_div_ops:
    _register_single_dim_pointwise(op, _UNARY_LINEAR_RULES + _DIV_RULES)

scalar_linear_ops = [
    aten.div.Scalar,
    aten.div_.Scalar,
    aten.mul.Scalar,
    aten.mul_.Scalar,
    # foreach variants
    aten._foreach_div.Scalar,
    aten._foreach_div_.Scalar,
    aten._foreach_mul.Scalar,
    aten._foreach_mul_.Scalar,
    aten._foreach_div.ScalarList,
    aten._foreach_div_.ScalarList,
    aten._foreach_mul.ScalarList,
    aten._foreach_mul_.ScalarList,
]

# div.Scalar keys the sharding cache on its scalar, so it can drop the partial
# rules for a zero divisor. div_.Scalar is in-place, so reducing first is not
# possible and it keeps them, as do the foreach ops, which do not key on their
# scalars (optimizers pass new ones every step, which would grow the cache).
for op in scalar_linear_ops:
    rules: _PartialExtraRules = (
        _div_scalar_partial_rules if op == aten.div.Scalar else _UNARY_LINEAR_RULES
    )
    _register_single_dim_pointwise(op, rules, static_argnum=1)


# Non-decreasing unary ops: f(max(a,b)) = max(f(a),f(b)).
# Only ops that are non-decreasing on their ENTIRE domain belong here.
# Ops with restricted domains (e.g. log on (0,∞), asin on [-1,1]) do NOT qualify
# because P(max) offsets can push inputs outside the valid domain.
# Ops must also map NaN to NaN. A NaN held by one rank either propagates through
# the reduction or is ignored (NCCL's all_reduce MAX/MIN), and an op that maps NaN
# to a number can give a different result when applied before the reduction.
# This excludes sign, sgn and nan_to_num (NaN -> 0): for P(max) of [nan, 5],
# sign(max(nan, 5)) = 0 but max(sign(nan), sign(5)) = 1.
# Conversely, ops must not map a number to NaN, including +-inf. This excludes
# special_modified_bessel_i1 (NaN at +-inf): for P(max) of [-inf, 5] the result
# is i1(5), but max(i1(-inf), i1(5)) is NaN where the reduction propagates NaN;
# for [inf, 5] it is NaN, but NCCL ignores the NaN and returns i1(5).
non_decreasing_unary_ops = [
    aten.asinh.default,
    aten.asinh_.default,
    aten.asinh.out,
    aten.atan.default,
    aten.atan_.default,
    aten.atan.out,
    aten.ceil.default,
    aten.ceil_.default,
    aten.ceil.out,
    aten.deg2rad.default,
    aten.deg2rad_.default,
    aten.deg2rad.out,
    aten.erf.default,
    aten.erf_.default,
    aten.erf.out,
    aten.exp.default,
    aten.exp_.default,
    aten.exp.out,
    aten.exp2.default,
    aten.exp2_.default,
    aten.exp2.out,
    aten.expm1.default,
    aten.expm1_.default,
    aten.expm1.out,
    aten.floor.default,
    aten.floor_.default,
    aten.floor.out,
    aten.rad2deg.default,
    aten.rad2deg_.default,
    aten.rad2deg.out,
    aten.relu.default,
    aten.relu_.default,
    aten.round.decimals,
    aten.round.default,
    aten.round_.decimals,
    aten.round_.default,
    aten.round.decimals_out,
    aten.round.out,
    aten.sigmoid.default,
    aten.sigmoid_.default,
    aten.sigmoid.out,
    aten.sinh.default,
    aten.sinh_.default,
    aten.sinh.out,
    aten.tanh.default,
    aten.tanh_.default,
    aten.tanh.out,
    aten.trunc.default,
    aten.trunc_.default,
    aten.trunc.out,
    # hardshrink: x if |x|>lambd else 0. Non-decreasing on entire domain.
    aten.hardshrink.default,
    # foreach variants
    aten._foreach_exp.default,
    aten._foreach_exp_.default,
    aten._foreach_clamp.default,
    aten._foreach_clamp_.default,
    aten._foreach_clamp_max_.Scalar,
    aten._foreach_clamp_min_.Scalar,
]

_NON_DECREASING_RULES: list[list[Placement]] = [
    [Partial("max"), Partial("max")],
    [Partial("min"), Partial("min")],
]

for op in non_decreasing_unary_ops:
    _register_single_dim_pointwise(op, _NON_DECREASING_RULES)


def _register_threshold() -> None:
    # threshold(x, t, v): x if x > t else v. Non-decreasing only when v <= t.
    # When v > t, the operation is not monotone, so Partial(max) and Partial(min)
    # must not be propagated.
    _specially_registered_ops.add(aten.threshold.default)
    inner_default = _common_pointwise_single_dim_strategy(partial_extra_rules=None)
    inner_non_dec = _common_pointwise_single_dim_strategy(
        partial_extra_rules=_NON_DECREASING_RULES
    )

    def threshold_strategy_fn(
        op: OpOverload,
        args: ArgsType,
        kwargs: KwargsType,
    ) -> list[list[Placement | _ShardingPlaceholder]]:
        from torch.fx.experimental.symbolic_shapes import guard_or_false

        input_meta = args[0]
        if not isinstance(input_meta, TensorMeta):
            raise AssertionError(f"Expected TensorMeta, got {type(input_meta)}")
        threshold = args[1]
        value = args[2]
        if not isinstance(
            threshold, (int, float, torch.SymInt, torch.SymFloat)
        ) or not isinstance(value, (int, float, torch.SymInt, torch.SymFloat)):
            return inner_default(op, args, kwargs)

        dtype = input_meta.dtype
        # Unsigned dtypes wrap negative scalars in C++ kernels (e.g. -1 -> 255 for uint8),
        # which can invert value <= threshold; fall back to non-monotone when negative.
        if (
            not dtype.is_floating_point
            and not dtype.is_signed
            and (guard_or_false(value < 0) or guard_or_false(threshold < 0))
        ):
            return inner_default(op, args, kwargs)

        fn = inner_non_dec if guard_or_false(value <= threshold) else inner_default
        return fn(op, args, kwargs)

    register_single_dim_strategy(
        aten.threshold.default,
        schema_info=RuntimeSchemaInfo(static_argnum=1),
        allow_uneven_sharding=True,
        allow_unbacked_sharding=True,
    )(threshold_strategy_fn)


_register_threshold()

# Non-increasing unary ops: f(max(a,b)) = min(f(a),f(b)).
# Note: acos excluded due to domain constraints [-1,1] causing validation failures
non_increasing_unary_ops: list[OpOverload] = [
    aten.erfc.default,
    aten.erfc_.default,
    aten.erfc.out,
    aten.special_erfcx.default,
    aten.special_erfcx.out,
]

_NON_INCREASING_RULES: list[list[Placement]] = [
    [Partial("min"), Partial("max")],
    [Partial("max"), Partial("min")],
]

for op in non_increasing_unary_ops:
    _register_single_dim_pointwise(op, _NON_INCREASING_RULES)

# Bessel K functions are strictly decreasing for x > 0 but undefined at x <= 0.
# Only P(min)->P(max) is safe: P(min) offsets add positive values to the
# non-holding rank, keeping all inputs positive. P(max) offsets subtract,
# which can push inputs to x <= 0 producing NaN.
_POSITIVE_DOMAIN_NON_INCREASING_RULES: list[list[Placement]] = [
    [Partial("max"), Partial("min")],
]

for op in [
    aten.special_modified_bessel_k0.default,
    aten.special_modified_bessel_k1.default,
    aten.special_scaled_modified_bessel_k0.default,
    aten.special_scaled_modified_bessel_k1.default,
]:
    _register_single_dim_pointwise(op, _POSITIVE_DOMAIN_NON_INCREASING_RULES)

# neg is linear: -(A1 + A2) = -A1 + -A2
neg_ops = [
    aten.neg.default,
    aten.neg_.default,
    aten.neg.out,
    # foreach variants
    aten._foreach_neg.default,
    aten._foreach_neg_.default,
]

_NEG_RULES: list[list[Placement]] = _UNARY_LINEAR_RULES + _NON_INCREASING_RULES

for op in neg_ops:
    _register_single_dim_pointwise(op, _NEG_RULES)


# xlog1py(x, y) = x * log1p(y) (and 0 where x == 0) is linear in x for a fixed
# y with a finite log1p(y): (a+b)*log1p(y) = a*log1p(y) + b*log1p(y). Like div,
# a Replicate tensor y passes the partial through; y = -1 (log1p = -inf),
# y < -1 or y = +inf (log1p = nan / inf) can turn mixed-sign terms into nan, a
# known gap.
_XLOG1PY_RULES: list[list[Placement]] = [
    [Partial("sum"), Partial("sum"), Replicate()],
    [Partial("avg"), Partial("avg"), Replicate()],
]


def _xlog1py_scalar_partial_rules(args_schema: ArgsType) -> list[list[Placement]]:
    # A scalar y is known (and in the cache key), so the partial passes through
    # only when log1p(y) is finite, i.e. -1 < y < inf. Otherwise, e.g. for
    # y = -2 and locals [1, -1], the pass-through gives nan + nan instead of
    # xlog1py(0, -2) = 0.
    # The kernel rounds y to the compute dtype before log1p, so check the
    # rounded value: e.g. float32 -0.99999999 and bf16 -0.999 round to -1.
    x, y = args_schema[0], args_schema[1]
    if not isinstance(y, (int, float)) or not isinstance(x, TensorMeta):
        return []
    compute_dtype = torch.result_type(torch.empty((), dtype=x.dtype), y)
    if not compute_dtype.is_floating_point:
        return []
    y_rounded = torch.tensor(y, dtype=compute_dtype).item()
    if -1 < y_rounded < math.inf:
        return _UNARY_LINEAR_RULES
    return []


_register_single_dim_pointwise(aten.special_xlog1py.default, _XLOG1PY_RULES)
_register_single_dim_pointwise(
    aten.special_xlog1py.other_scalar, _xlog1py_scalar_partial_rules
)

# The linear rules above forward Partial("avg"); see _avg_needs_floating_ops.
_avg_needs_floating_ops.update(
    binary_additive_ops
    + binary_mul_ops
    + binary_div_ops
    + scalar_linear_ops
    + neg_ops
    + [aten.special_xlog1py.default, aten.special_xlog1py.other_scalar]
)


# All-partial-preserving unary ops: P(x)->P(x) for all x.
# TODO: positive should be removed once CIA (Copy Is All) optimizes it away.
all_partial_preserving_unary_ops = [
    aten.positive.default,
]

_ALL_PARTIAL_PRESERVING_RULES: list[list[Placement]] = [
    [Partial(r), Partial(r)] for r in ("sum", "avg", "max", "min")
]

for op in all_partial_preserving_unary_ops:
    _register_single_dim_pointwise(op, _ALL_PARTIAL_PRESERVING_RULES)

all_partial_preserving_binary_ops = [
    aten.copy_.default,
    prims.copy_to.default,
]

_ALL_PARTIAL_BINARY_PRESERVING_RULES: list[list[Placement]] = [
    [Partial(r), Partial(r), Partial(r)] for r in ("sum", "avg", "max", "min")
]

for op in all_partial_preserving_binary_ops:
    _register_single_dim_pointwise(op, _ALL_PARTIAL_BINARY_PRESERVING_RULES)

# Monotonic increasing in both args but don't preserve any specific partial type.
# maximum/minimum (and clamp_min/clamp_max.Tensor) would also allow
# P(max), P(max) -> P(max) (resp. min), but NCCL's all_reduce MAX/MIN ignores NaN,
# so a NaN in one input hides that rank's value of the other input. E.g. P(max)
# a = [nan, 1] and b = [9, 2] on two ranks: on NCCL max(a) = 1 and max(b) = 9, so
# maximum(a, b) = 9, but max(maximum(nan, 9), maximum(1, 2)) = max(nan, 2) = 2.
# fmax/fmin are not listed: they map a NaN to the other argument, so applying them
# before the reduction gives a different result. E.g. P(max) of [nan, 5] with
# R(2): fmax(max(nan, 5), 2) = 2 but max(fmax(nan, 2), fmax(5, 2)) = 5.
monotonic_binary_ops = [
    aten.clamp_max.Tensor,
    aten.clamp_min.Tensor,
    aten.logaddexp.default,
    aten.logaddexp.out,
    aten.logaddexp2.default,
    aten.logaddexp2.out,
    aten.maximum.default,
    aten.maximum.out,
    aten.minimum.default,
    aten.minimum.out,
    # foreach variants
    aten._foreach_maximum_.List,
]

_MONOTONE_BINARY_BASE_RULES: list[list[Placement]] = [
    [Partial("max"), Partial("max"), Replicate()],
    [Partial("max"), Replicate(), Partial("max")],
    [Partial("min"), Partial("min"), Replicate()],
    [Partial("min"), Replicate(), Partial("min")],
]

for op in monotonic_binary_ops:
    _register_single_dim_pointwise(op, _MONOTONE_BINARY_BASE_RULES)


# Ops that are pointwise for DTensor purposes but lack torch.Tag.pointwise.
# TODO(pianpwk): add torch.Tag.pointwise to these ops in native_functions.yaml
# so this list can be removed.
_extra_pointwise_ops: list[OpOverload] = [
    aten.__irshift__.Scalar,
    aten.__irshift__.Tensor,
    aten._conj.default,
    aten.abs_.default,
    aten.copysign_.Scalar,
    aten.copysign_.Tensor,
    aten.exponential_.default,
    aten.float_power.Scalar,
    aten.float_power.Scalar_out,
    aten.float_power.Tensor_Scalar,
    aten.float_power.Tensor_Scalar_out,
    aten.float_power.Tensor_Tensor,
    aten.float_power.Tensor_Tensor_out,
    aten.masked_fill_.Scalar,
    aten.native_dropout_backward.out,
    aten.polygamma_.default,
    aten.rrelu_with_noise.default,
    aten.where.self_out,
    aten.xlogy_.Scalar_Other,
    prims.bessel_i0e.default,
    prims.bessel_i1.default,
    prims.bessel_i1e.default,
    prims.bessel_j0.default,
    prims.bessel_j1.default,
    prims.div.default,
    prims.erfcx.default,
    prims.frexp.default,
    prims.gcd.default,
    prims.ndtri.default,
    prims.ne.default,
    prims.spherical_bessel_j0.default,
    prims.zeta.default,
    # foreach variants
    aten._foreach_abs.default,
    aten._foreach_abs_.default,
    aten._foreach_addcdiv_.Scalar,
    aten._foreach_addcdiv_.ScalarList,
    aten._foreach_addcdiv_.Tensor,
    aten._foreach_addcmul.Scalar,
    aten._foreach_addcmul_.Scalar,
    aten._foreach_addcmul_.ScalarList,
    aten._foreach_addcmul_.Tensor,
    aten._foreach_lerp_.Scalar,
    aten._foreach_pow.List,
    aten._foreach_pow.ScalarList,
    aten._foreach_reciprocal_.default,
    aten._foreach_sub.Scalar,
    aten._foreach_sub_.Scalar,
    aten._foreach_sub.ScalarList,
    aten._foreach_sub_.ScalarList,
    aten._foreach_sqrt.default,
    aten._foreach_sqrt_.default,
    aten._foreach_zero_.default,
    aten._foreach_cos.default,
    aten._foreach_cos_.default,
    aten._foreach_log.default,
    aten._foreach_log_.default,
    aten._amp_foreach_non_finite_check_and_unscale_.default,
    # foreach linearity variants
    aten._foreach_add.Scalar,
    aten._foreach_add_.Scalar,
    aten._foreach_add_.ScalarList,
    # fused optimizer ops
    aten._fused_adam_.default,
    aten._fused_adam.default,
    aten._fused_adam.tensor_lr,
    aten._fused_adam_.tensor_lr,
    aten._fused_adamw_.default,
    aten._fused_adamw.default,
    aten._fused_adamw.tensor_lr,
    aten._fused_adamw_.tensor_lr,
]


def _get_pointwise_ops_from_tag() -> list[OpOverload]:
    """
    Auto-discover pointwise ops via torch.Tag.pointwise, from ops.aten, ops.prims.
    """
    ops = []
    for ns in [torch.ops.aten, torch.ops.prims]:
        for attr_name in dir(ns):
            attr = getattr(ns, attr_name)
            if isinstance(attr, torch._ops.OpOverloadPacket):
                for overload_name in attr.overloads():
                    op = getattr(attr, overload_name)
                    if torch.Tag.pointwise in op.tags:
                        ops.append(op)
    return ops


pointwise_ops = [
    op
    for op in _get_pointwise_ops_from_tag() + _extra_pointwise_ops
    if op not in _specially_registered_ops
]


for op in pointwise_ops:
    _register_single_dim_pointwise(op)


def register_inductor_prims() -> None:
    """Register DTensor sharding strategies for inductor prims ops.

    Called lazily because inductor prims are created via make_prim() in
    torch._inductor.inductor_prims, which is imported after this module.
    """
    # TODO: handle other inductor prims ops that may need DTensor sharding
    # strategies (e.g. mul_rn, div_rn). Those are more complicated and not
    # necessarily pointwise.
    _register_single_dim_pointwise(prims.fma.default)
