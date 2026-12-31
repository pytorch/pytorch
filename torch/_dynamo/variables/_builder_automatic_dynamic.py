"""
Decide which dimensions of a tensor input are static, dynamic or unbacked
(`_automatic_dynamic`), from marks on the tensor, config, source lists and the
sizes seen in earlier compiles, and make the fake tensor for the input with
that decision (`wrap_to_fake_tensor_and_record`).
"""

from typing import Any, cast, TYPE_CHECKING

import torch
from torch import SymInt
from torch._custom_class_base import CustomClassBase
from torch._dispatch.python import enable_python_dispatcher
from torch._dynamo.utils import set_feature_use
from torch._subclasses.fake_tensor import (
    FakeTensor,
    maybe_get_item_memo,
    UnsupportedFakeTensorException,
)
from torch._subclasses.meta_utils import is_sparse_any
from torch.fx.experimental._dynamism import normalize_source_name
from torch.fx.experimental.dynamic_spec import TensorSpec
from torch.fx.experimental.symbolic_shapes import (
    _nested_int_aware_sort,
    _symbolic_context_from_shapes_spec,
    _wire_tensor_spec_dims,
    DimDynamic,
    RelaxedUnspecConstraint,
    StatefulSymbolicContext,
    SubclassSymbolicContext,
    SymbolicContext,
    TrackedFake,
)
from torch.utils._python_dispatch import (
    is_traceable_wrapper_subclass,
    TraceableWrapperSubclass,
)

from .. import config
from ..exc import unimplemented, Unsupported
from ..guards import GuardBuilder
from ..pgo import (
    auto_dynamic,
    auto_unset,
    FrameStateSizeEntry,
    InferStride,
    process_automatic_dynamic,
)
from ..source import (
    AttrSource,
    CallMethodItemSource,
    FloatTensorSource,
    get_local_source_name,
    is_constant_source,
    is_from_unspecialized_param_buffer_source,
    Source,
)
from ..utils import (
    bytecode_tracing_timed,
    tensor_always_has_static_shape,
    wrap_fake_exception,
)
from .builder import (
    _is_dim_dynamic_from_source_dynamism,
    _tensor_input_realization_failure,
    is_dynamic_source,
    is_dynamic_value,
    is_static_source,
    is_unbacked_source,
    log,
    symbolic_shape_log,
)


if TYPE_CHECKING:
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase


def get_automatic_dynamic_shapes_mark_as() -> DimDynamic:
    if config.automatic_dynamic_shapes_mark_as == "dynamic":
        return DimDynamic.DYNAMIC
    elif config.automatic_dynamic_shapes_mark_as == "unbacked":
        return DimDynamic.UNBACKED
    else:
        raise ValueError(
            f"invalid automatic_dynamic_shapes_mark_as = {config.automatic_dynamic_shapes_mark_as}"
        )


def record_automatic_dynamic(
    tx: "InstructionTranslatorBase", name: str, e: torch.Tensor
) -> FrameStateSizeEntry:
    # This mimics stride inference algorithm in _create_symbolic_sizes_strides_storage_offset
    ex_size = e.size()
    if not is_sparse_any(e):
        ex_stride = e.stride()
        dim = e.dim()

        stride = [None] * dim
        pending = [(ex_stride[i], -i) for i in range(dim)]
        pending.sort(key=_nested_int_aware_sort)
        candidates = {}
        for i_stride, neg_i in pending:
            i = -neg_i
            # pyrefly: ignore [unsupported-operation]
            stride[i] = candidates.get(i_stride, i_stride)
            # pyrefly: ignore [no-matching-overload]
            candidates.setdefault(i_stride * ex_size[i], InferStride(i))
    else:
        # pyrefly: ignore [implicit-any]
        stride = []

    return process_automatic_dynamic(
        # type: ignore[arg-type]ks
        tx,
        name,
        # type: ignore[arg-type]
        FrameStateSizeEntry.make_tensor(tuple(ex_size), tuple(stride)),
    )


def _is_batch_invariant_auto_target_source(
    source: Source, tx: "InstructionTranslatorBase"
) -> bool:
    """True when `source` is a forward input (a local argument or an element of
    one) rather than an nn.Module attribute, parameter or buffer, a global, a
    closure, or a view base. After a graph break, every local live across it is
    an input of the resume frame, so a tensor held in one (e.g. `b = self.buf`)
    counts as an input there."""
    if isinstance(source, AttrSource) and source.member == "_base":
        return False
    local_name = get_local_source_name(source, only_allow_input=True)
    if local_name is None:
        return False
    guard_source = source.guard_source
    if (
        guard_source.is_specialized_nn_module()
        or guard_source.is_unspecialized_nn_module()
        or guard_source.is_fsdp_module()
        or is_from_unspecialized_param_buffer_source(source)
    ):
        return False
    # An FSDP-managed module keeps its own LOCAL source, so reads such as
    # type(m).x or m.__dict__[k] on it carry no module guard source.
    root = tx.output.root_tx.f_locals.get(local_name)
    return not isinstance(root, torch.nn.Module)


# Performs automatic dynamic dim determination.
# Returns a SymbolicContext
def _automatic_dynamic(
    e: Any,
    tx: "InstructionTranslatorBase",
    source: Source,
    static_shapes: bool,
    outer_only: bool = False,
    tensor_spec: TensorSpec | None = None,
    _is_subclass_inner: bool = False,
) -> SymbolicContext:
    from ..decorators import _dim_range_to_value_ranges, _get_dim_range

    # strided NT not supported
    if e.is_nested and not isinstance(
        e, torch.nested._internal.nested_tensor.NestedTensor
    ):
        unimplemented(
            gb_type="Encountered strided NestedTensor in automatic dynamic dim determination",
            context="",
            explanation="torch.compile does not support strided NestedTensor",
            hints=[],
        )

    name = source.name
    prior_policy = tx.output.tracing_context.tensor_to_context.get(e, None)
    shape_env_to_source_to_symbol_cache = (
        prior_policy.shape_env_to_source_to_symbol_cache if prior_policy else {}
    )

    # Get base context if the tensor is a view
    view_base_context: SymbolicContext | None = None
    if e._is_view():
        base_source = AttrSource(source, "_base")
        view_base_context = _automatic_dynamic(e._base, tx, base_source, static_shapes)

    if is_traceable_wrapper_subclass(e) and not outer_only:
        # Get symbolic context for outer tensor
        outer_context = _automatic_dynamic(
            e, tx, source, static_shapes, outer_only=True
        )
        if not isinstance(outer_context, StatefulSymbolicContext):
            raise AssertionError(
                f"Expected StatefulSymbolicContext, got {type(outer_context)}"
            )

        # Get symbolic contexts for inner tensors
        inner_contexts = {}  # mapping from attr -> symbolic context
        attrs, _ = type(e).__tensor_flatten__(e)
        for attr in attrs:
            match getattr(e, attr):
                case torch.Tensor() as inner_value:
                    inner_source = AttrSource(source, attr)
                    inner_contexts[attr] = _automatic_dynamic(
                        inner_value,
                        tx,
                        inner_source,
                        static_shapes,
                        _is_subclass_inner=True,
                    )
                case CustomClassBase():
                    pass
                case unexpected:
                    raise AssertionError(
                        f"expected Tensor or CustomClassBase, got {type(unexpected)}"
                    )

        return SubclassSymbolicContext(
            dynamic_sizes=outer_context.dynamic_sizes,
            dynamic_strides=outer_context.dynamic_strides,
            constraint_sizes=outer_context.constraint_sizes,
            constraint_strides=outer_context.constraint_strides,
            view_base_context=view_base_context,
            tensor_source=outer_context.tensor_source,
            shape_env_to_source_to_symbol_cache=outer_context.shape_env_to_source_to_symbol_cache,
            hint_overrides=outer_context.hint_overrides,
            unbacked_bounds=outer_context.unbacked_bounds,
            inner_contexts=inner_contexts,
            track_outer_size_stride=not isinstance(
                e, torch.nested._internal.nested_tensor.NestedTensor
            ),
        )

    # We preserve the dynamism of inputs. For example, when users call
    # make_fx(torch.cond, tracing_mode="symbolic")(*args), inputs have SymInt sizes.
    from torch.fx.experimental.symbolic_shapes import has_guarding_hint, is_nested_int

    if any(isinstance(s, SymInt) and not is_nested_int(s) for s in e.size()):

        def _classify_symint(s: object) -> DimDynamic:
            if not isinstance(s, SymInt):
                return DimDynamic.STATIC
            if not has_guarding_hint(s):
                return DimDynamic.UNBACKED
            return DimDynamic.DYNAMIC

        return StatefulSymbolicContext(
            dynamic_sizes=[_classify_symint(s) for s in e.size()],
            dynamic_strides=[DimDynamic.INFER_STRIDE] * e.dim(),
            constraint_sizes=[None] * e.dim(),
            constraint_strides=[None] * e.dim(),
            view_base_context=view_base_context,
            tensor_source=source,
            shape_env_to_source_to_symbol_cache=shape_env_to_source_to_symbol_cache,
        )

    # Fast path: when the tensor must be static (and not in the dynamic-source
    # whitelist), short-circuit to a fully-STATIC StatefulSymbolicContext.
    # Important: this must run BEFORE record_automatic_dynamic so that PGO
    # frame_state is not polluted by sizes of tensors we are forcing static
    # (e.g. nn.Parameter shapes when force_parameter_static_shapes=True).
    # Otherwise PGO would later "learn" those dims as dynamic and bypass the
    # progressive PGO warm-up that consumers (e.g. test_pgo_dynamic_params) rely on.
    if (
        config._dynamic_shapes_spec is None
        and static_shapes
        and not is_dynamic_source(name)
    ):
        return StatefulSymbolicContext(
            dynamic_sizes=[DimDynamic.STATIC] * e.dim(),
            dynamic_strides=[DimDynamic.INFER_STRIDE] * e.dim(),
            constraint_sizes=[None] * e.dim(),
            constraint_strides=[None] * e.dim(),
            view_base_context=view_base_context,
            tensor_source=source,
            shape_env_to_source_to_symbol_cache=shape_env_to_source_to_symbol_cache,
        )

    # Prep for automatic dynamic
    frame_state_entry = record_automatic_dynamic(tx, name, e)

    # TODO: index export_constraints ahead of time so we don't have to
    # do a linear scan every time here
    t_id = id(e)
    # pyrefly: ignore [implicit-any]
    dim2constraint = {}

    def update_dim2constraint(
        dim: int, constraint_range: "StrictMinMaxConstraint", name: str
    ) -> None:
        if dim in dim2constraint:
            from torch.fx.experimental.symbolic_shapes import StrictMinMaxConstraint

            old_constraint_range, old_name = dim2constraint[dim]
            new_constraint_range = StrictMinMaxConstraint(
                vr=constraint_range.vr & old_constraint_range.vr,
                warn_only=False,
            )
            # It is possible for (non-None) old_name and name to be different
            # but this will only happen the corresponding Dims can be derived equal.
            new_name = old_name or name
            dim2constraint[dim] = new_constraint_range, new_name
        else:
            dim2constraint[dim] = constraint_range, name

    from torch.export.dynamic_shapes import _RelaxedConstraint

    if tx.output.export_constraints is not None:
        # type: ignore[iterable]
        for constraint in tx.output.export_constraints:
            if isinstance(constraint, _RelaxedConstraint):
                continue
            if constraint.t_id == t_id:
                update_dim2constraint(
                    constraint.dim, constraint.constraint_range, constraint.name
                )

    if config._dynamic_shapes_spec is not None:
        return _symbolic_context_from_shapes_spec(
            e,
            source,
            tensor_spec,
            view_base_context,
            shape_env_to_source_to_symbol_cache,
        )

    dynamic_sizes = []
    dynamic_strides = []
    constraint_sizes = []
    constraint_strides = []
    specialize_on = []

    import torch._inductor.config as inductor_config

    from ..compiled_autograd import in_compiled_autograd_region

    # torch.export ignores batch_invariant and mark_batch_invariant. The legacy
    # strict capture sets tx.output.export, the others only is_exporting().
    exporting = tx.output.export or torch.compiler.is_exporting()
    explicit_bi_dims = (
        () if exporting else getattr(e, "_dynamo_batch_invariant_dims", ())
    )
    auto_bi_dim0 = (
        inductor_config.batch_invariant
        and not exporting
        and not _is_subclass_inner
        and not isinstance(e, torch.nn.Parameter)
        and not is_traceable_wrapper_subclass(e)
        and e.dim() > 0
        and e.size()[0] > 0
        and not static_shapes
        and not in_compiled_autograd_region
        and not is_constant_source(source)
        and _is_batch_invariant_auto_target_source(source, tx)
    )
    ctx_hint_overrides: dict[int, int] = {}
    tensor_hint_overrides = getattr(e, "_dynamo_hint_overrides", {})
    bi_hints = getattr(e, "_dynamo_batch_invariant_hints", {})
    existing_unbacked_bounds = getattr(e, "_dynamo_unbacked_bounds", None)
    ctx_unbacked_bounds: dict[int, tuple[int | None, int | None]] | None = (
        dict(existing_unbacked_bounds) if existing_unbacked_bounds is not None else None
    )

    for i in range(e.dim()):
        # NB: mark dynamic has precedence over static
        marked_strict_unbacked = i in getattr(e, "_dynamo_strict_unbacked_indices", ())
        marked_unbacked = i in getattr(e, "_dynamo_unbacked_indices", ())
        marked_dynamic = i in getattr(e, "_dynamo_dynamic_indices", ())
        if marked_dynamic:
            symbolic_shape_log.info("marking %s as dynamic (from mark_dynamic)", name)
        marked_weak_dynamic = i in getattr(
            e, "_dynamo_weak_dynamic_indices", ()
        ) or i in getattr(e, "_dynamo_propagated_dynamic_indices", ())
        marked_static = i in getattr(e, "_dynamo_static_indices", ())

        specialize_on.append(getattr(e, "_specialize_on", {}).get(i, []))

        # Reflect the user directive in the frame_state
        # For dynamic, apply None always

        normalized_source_name = normalize_source_name(source.name)

        if marked_dynamic or (
            _is_dim_dynamic_from_source_dynamism(source, normalized_source_name, i)
        ):
            # TODO: This can be batched
            # TODO: Doing this here is kind of sus, maybe better to set this
            # up when we initially created the FrameStateSizeEntry to bong
            # into the mutable state
            log.debug("automatic dynamic %s marked dynamic", name)
            mark_size = [auto_unset] * e.dim()
            # pyrefly: ignore [unsupported-operation]
            mark_size[i] = auto_dynamic
            # pyrefly: ignore [bad-argument-type]
            frame_state_entry |= FrameStateSizeEntry.make_size(size=mark_size)

        # NB: both static and dynamic have precedence over
        automatic_dynamic_size = (
            config.automatic_dynamic_shapes and frame_state_entry.is_size_dynamic(i)
        )
        # NB: previously, if size was dynamic, we wouldn't make its stride
        # dynamic.  But now, because of InferStride concept, we will properly
        # not make stride dynamic even if it's wobbling
        automatic_dynamic_stride = (
            config.automatic_dynamic_shapes and frame_state_entry.is_stride_dynamic(i)
        )

        # Precedence, highest first: static-sources, dynamic-sources,
        # unbacked-sources, dynamic-values.
        unbacked_via_source = False
        if is_static_source(name, i):
            log.debug("%s dim %d marked static via static-sources list", name, i)
            marked_static = True
            automatic_dynamic_size = False
            automatic_dynamic_stride = False
            # Weak/propagated dynamism is a hint (maybe_mark_dynamic, or AOTAutograd
            # propagating dynamism across a graph break), so the explicit static
            # request wins. A hard mark_dynamic still takes precedence, matching
            # the precedence mark_static has.
            marked_weak_dynamic = False
        elif is_dynamic_source(name, i):
            log.debug("%s dim %d marked dynamic via dynamic-sources list", name, i)
            automatic_dynamic_size = True
        elif is_unbacked_source(name, i):
            log.debug("%s dim %d marked unbacked via unbacked-sources list", name, i)
            unbacked_via_source = True
            automatic_dynamic_size = True
        elif is_dynamic_value(e.size(i)):
            log.debug(
                "%s dim %d marked dynamic via dynamic-values list (value=%s)",
                name,
                i,
                e.size(i),
            )
            automatic_dynamic_size = True

        automatic_dynamic = automatic_dynamic_size or automatic_dynamic_stride

        # Constraint policy has two independent axes, do not conflate them:
        #
        #   kind                        what it requires
        #   --------------------------  ------------------------------------------------
        #   None                        nothing, the dim may be narrowed or even fully
        #                               specialized, silently
        #   RelaxedUnspecConstraint     weak, the dim must not collapse to a single
        #                               value, any further narrowing by guards is fine
        #   StrictMinMaxConstraint(vr)  strong, no guard is allowed unless vr already
        #                               implies it, so narrowing below vr violates it
        #
        #   warn_only                   reaction when the requirement is violated
        #   --------------------------  ------------------------------------------------
        #   False                       raise ConstraintViolationError
        #   True                        log a warning and keep compiling
        #
        # The two axes are orthogonal: RelaxedUnspecConstraint(warn_only=False), what
        # mark_dynamic uses without min/max, is a loose requirement that is strictly
        # enforced, while StrictMinMaxConstraint(vr, warn_only=True) is a tight
        # requirement that is only advisory.
        #
        # A constraint only controls enforcement. Whether the dim is symbolic at all is
        # decided further down from marked_dynamic / marked_weak_dynamic, and
        # constraint_stride is what picks DimDynamic.DYNAMIC for a stride (its own
        # symbol) over DimDynamic.INFER_STRIDE (stride derived from the sizes).
        #
        # TODO: the chain below leans on the automatic dynamic fall-through for dims that
        # do not match any branch, which is fragile: that branch also decides
        # constraint_stride and records automatic_dynamic_shapes feature usage for dims
        # that are dynamic because the user marked them. Refactor to handle every case
        # explicitly, each with its own constraint_size/constraint_stride, and document
        # the resulting DimDynamic per case in a table here:
        #   mark_dynamic, with and without a range
        #   mark_dynamic under config.allow_ignore_mark_dynamic, which today drops a
        #     declared range entirely instead of degrading it to warn_only
        #   maybe_mark_dynamic, with and without a range
        #   dims that are only _dynamo_propagated_dynamic_indices, which should keep
        #     plain automatic dynamic behavior and no user constraint
        #   pure automatic dynamic, and no marking at all
        # Until then the automatic_dynamic_shapes feature usage recorded below is skewed:
        # a weakly marked dim with a declared range takes its own branch and records
        # nothing, while the same dim without a range falls through and records usage,
        # even though neither is dynamic because of automatic dynamic shapes.
        #
        # We will process constraints first, as they will imply that we
        # have a dynamic dimension
        # Precedence: export constraints > eager constraints
        constraint = dim2constraint.get(i)
        if constraint is None:
            constraint_size = None
            constraint_stride = None
            if marked_dynamic and not config.allow_ignore_mark_dynamic:
                # constraint_stride is deliberaly kept None because no easy way to provide value ranges for mark dynamic
                constraint_stride = None
                dim_range = _get_dim_range(e, i)
                if dim_range is None:
                    constraint_size = RelaxedUnspecConstraint(warn_only=False)
                else:
                    from torch.fx.experimental.symbolic_shapes import (
                        StrictMinMaxConstraint,
                    )

                    constraint_size = StrictMinMaxConstraint(
                        vr=_dim_range_to_value_ranges(dim_range),
                        warn_only=False,
                    )
            elif (
                marked_weak_dynamic and (dim_range := _get_dim_range(e, i)) is not None
            ):
                # Only dims with a declared range are handled here. A weakly dynamic dim
                # without one, which includes every dim that is weakly dynamic only
                # because of _dynamo_propagated_dynamic_indices, keeps taking the
                # automatic dynamic branch below as it did before ranges existed.
                from torch.fx.experimental.symbolic_shapes import StrictMinMaxConstraint

                constraint_size = StrictMinMaxConstraint(
                    vr=_dim_range_to_value_ranges(dim_range),
                    warn_only=True,
                )
                # Strides are unrelated to the declared range, so decide them exactly as
                # they would be for this dim if no range had been declared.
                # TODO this is hazy, marked_static loses to a weak marking for the size
                # yet still suppresses the stride constraint here. Maintaining existing
                # behavior for now, the refactor above should settle it.
                if not marked_static and automatic_dynamic_stride:
                    constraint_stride = RelaxedUnspecConstraint(warn_only=True)
            elif marked_strict_unbacked:
                constraint_size = RelaxedUnspecConstraint(warn_only=False)
            elif not marked_static and automatic_dynamic:
                if not marked_weak_dynamic:
                    # A weakly marked dim is dynamic because it was marked, automatic
                    # dynamic shapes only supplies its constraints, so its usage is not
                    # recorded. Keeps the reporting independent of whether the marking
                    # declared a range.
                    set_feature_use("dynamo.automatic_dynamic_shapes", True)
                if automatic_dynamic_size:
                    constraint_size = RelaxedUnspecConstraint(warn_only=True)
                if automatic_dynamic_stride:
                    constraint_stride = RelaxedUnspecConstraint(warn_only=True)
            else:
                if not marked_static and not config.automatic_dynamic_shapes:
                    set_feature_use("dynamo.automatic_dynamic_shapes", False)
                constraint_size = None
                constraint_stride = None
        else:
            constraint_size, name_ = constraint
            constraint_stride = None
            dim_name = f"{name}.size()[{i}]"
            tx.output.shape_env.source_name_to_debug_name[dim_name] = name_
        constraint_sizes.append(constraint_size)
        constraint_strides.append(constraint_stride)

        is_explicit_bi = i in explicit_bi_dims
        is_auto_bi = auto_bi_dim0 and i == 0
        # Explicit mark_batch_invariant matches mark_unbacked precedence (takes
        # priority over static); auto-marking respects mark_static opt-out.
        auto_unbacked_bi = is_explicit_bi or (is_auto_bi and not marked_static)

        if auto_unbacked_bi:
            ctx_hint_overrides[i] = (
                bi_hints[i]
                if i in bi_hints
                else tensor_hint_overrides.get(
                    i, inductor_config.batch_invariant_size_hint
                )
            )
            if e.size()[i] > 0:
                if ctx_unbacked_bounds is None:
                    ctx_unbacked_bounds = {}
                cur_min, cur_max = ctx_unbacked_bounds.get(i, (None, None))
                if cur_min is None:
                    ctx_unbacked_bounds[i] = (1, cur_max)
            # Clear backed constraint_size when auto-promoting dim 0 to unbacked
            # (e.g. user also called mark_dynamic(x, 0) under batch_invariant=True),
            # while preserving strict unbacked constraints.
            if not marked_strict_unbacked:
                constraint_sizes[-1] = None

        if marked_unbacked or unbacked_via_source or auto_unbacked_bi:
            dynamic_size = DimDynamic.UNBACKED
        elif (
            constraint_size is not None
            or marked_dynamic
            or marked_weak_dynamic
            or is_nested_int(e.size()[i])
        ):
            # NB: We could assert static_shapes is False here, but it
            # seems better to allow the user to override symbolic_context in this
            # case
            if automatic_dynamic:
                dynamic_size = get_automatic_dynamic_shapes_mark_as()
            else:
                dynamic_size = DimDynamic.DYNAMIC
        elif static_shapes or config.assume_static_by_default or marked_static:
            dynamic_size = DimDynamic.STATIC
        else:
            # TODO: When does this show up?
            if not config.assume_static_by_default:
                symbolic_shape_log.info(
                    "marking %s as dynamic (from assume_static_by_default = False)",
                    name,
                )
            dynamic_size = DimDynamic.DUCK

        if constraint_stride is not None:
            dynamic_stride = DimDynamic.DYNAMIC
        else:
            dynamic_stride = DimDynamic.INFER_STRIDE

        dynamic_sizes.append(dynamic_size)
        dynamic_strides.append(dynamic_stride)

    return StatefulSymbolicContext(
        dynamic_sizes=dynamic_sizes,
        dynamic_strides=dynamic_strides,
        constraint_sizes=constraint_sizes,
        # pyrefly: ignore [bad-argument-type]
        constraint_strides=constraint_strides,
        specialize_on=specialize_on,
        view_base_context=view_base_context,
        tensor_source=source,
        shape_env_to_source_to_symbol_cache=shape_env_to_source_to_symbol_cache,
        shape_ids=getattr(e, "_dynamo_shape_ids", None),
        unbacked_bounds=ctx_unbacked_bounds,
        hint_overrides=ctx_hint_overrides or None,
        excluded_sizes=frame_state_entry.excluded_sizes,
    )


def _coor_check_tensor_device(
    e: torch.Tensor | TraceableWrapperSubclass, source: Source
) -> None:
    """Refuse a tensor on a non-current accelerator under compile-on-one-rank.

    Its index is the tracing rank's, so no guard on it can be rank-portable and the
    artifact could not be shared. The make_fx backends already refuse such a graph
    (_coor_check_current_accelerator), but Dynamo builds the tensor guards before any
    backend runs, so a backend that never traces -- "eager" -- would otherwise reach
    the guard with a device only the tracing rank has. Refusing here is what lets
    TENSOR_MATCH decide relative-vs-exact from the device type alone, identically on
    every rank, instead of recording the decision and replaying it.
    """
    from torch.fx.experimental.proxy_tensor import _coor_enabled

    if not _coor_enabled():
        return
    device = e.device
    if device.type in ("cpu", "meta"):
        return
    acc = torch.accelerator.current_accelerator()
    cur = None
    if acc is not None and device.type == acc.type:
        cur = torch.device(acc.type, torch.accelerator.current_device_index())
        if device.index is None or device.index == cur.index:
            return
    raise RuntimeError(
        f"device_as_parameter: {source.name} is on {device}, which is not the "
        f"current accelerator ({cur or acc}); the traced graph cannot be made "
        f"device-agnostic for compile-on-one-rank."
    )


# See note [Tensor Fakification and Symbol Caching]
@bytecode_tracing_timed("wrap_to_fake_tensor_and_record")
def wrap_to_fake_tensor_and_record(
    e: Any,
    tx: "InstructionTranslatorBase",
    *,
    source: Source | None,
    is_tensor: bool,
    parent_context: Any | None = None,
    tensor_spec: TensorSpec | None = None,
) -> Any:
    if (
        type(e) in (torch.Tensor, torch.nn.Parameter, FakeTensor)
        or isinstance(e, torch.Tensor)
        or is_traceable_wrapper_subclass(e)
    ):
        if source is None:
            raise AssertionError("source must not be None for tensor wrapping")
        _coor_check_tensor_device(e, source)
        static_shapes, _reason = tensor_always_has_static_shape(
            e,
            is_tensor,
            tensor_source=source,
        )

        if not parent_context:
            symbolic_context = _automatic_dynamic(
                e, tx, source, static_shapes, tensor_spec=tensor_spec
            )
        else:
            # Parent contexts are passed in when we are recursively creating
            # fake tensors for subclasses. A better design would be not to create a
            # parent/child relationship, but to recursively call _automatic_dynamic
            # as we recursively call wrap_to_fake_tensor_and_record. This runs
            # into bugs around how meta_utils knows and works to create fake tensors
            # with tensor subclasses. Ideally, dynamo would drive both the recursive
            # wrap_to_fake_tensor_and_record and _automatic_dynamic policy creation.
            if not isinstance(source, AttrSource):
                raise AssertionError(
                    f"Expected AttrSource for parent context, got {type(source)}"
                )
            inner_context_name = source.member
            symbolic_context = parent_context.inner_contexts[inner_context_name]

        log.debug(
            "wrap_to_fake %s %s %s %s",
            source.name,
            tuple(e.shape),
            symbolic_context,
            type(e),
        )

        # Note [enable_python_dispatcher in dynamo]
        # Dynamo disables itself when it runs fake tensor prop, which means that tensor subclasses
        # have no way to know (purely based off of global state) if they are currently being run under compile or not.
        # we use enable_python_dispatcher mainly to tweak the DispatchKeyState so that subclass authors
        # can check it to know if they are running in an eager context or not
        with enable_python_dispatcher():
            if tx.fake_mode is None:
                raise AssertionError("tx.fake_mode must not be None")
            try:
                fake_e = wrap_fake_exception(
                    lambda: tx.fake_mode.from_tensor(
                        e,  # type: ignore[arg-type]
                        source=source,
                        symbolic_context=symbolic_context,
                    )
                )
            except Unsupported as error:
                cause = error.__cause__
                if (
                    isinstance(cause, UnsupportedFakeTensorException)
                    and cause.quantized_input
                    and type(e) is torch.Tensor
                    and e.is_quantized
                ):
                    error.input_realization_failure = _tensor_input_realization_failure(
                        e, source, "is_quantized", GuardBuilder.CONSTANT_MATCH
                    )
                raise
        if tensor_spec is not None:
            _wire_tensor_spec_dims(tensor_spec, fake_e)
        if source is not None and (sym_val := maybe_get_item_memo(fake_e)) is not None:
            # Match the peephole in FakeTensorConverter.from_real_tensor that
            # strips FloatTensorSource before calling create_symbol.  Without
            # this, the tracked fake source name won't match source_to_var and
            # produce_guards_verbose will report "(unknown source)".
            if isinstance(source, FloatTensorSource):
                item_source = source.base
            else:
                item_source = CallMethodItemSource(source)
            # Typed like FakeTensor.item_memo (SymNumberMemoDescriptor.__get__)
            sym_val = cast(torch.SymInt | torch.SymFloat, sym_val)
            tx.output.tracked_fakes.append(
                TrackedFake(sym_val, item_source, symbolic_context)
            )

        if is_traceable_wrapper_subclass(fake_e):
            attrs, _ = fake_e.__tensor_flatten__()
            for attr in attrs:
                fake_inner = getattr(fake_e, attr)
                inner = getattr(e, attr)
                inner_source = AttrSource(source, attr)
                wrap_to_fake_tensor_and_record(
                    inner,
                    tx,
                    source=inner_source,
                    is_tensor=isinstance(fake_inner, torch.Tensor),
                    parent_context=symbolic_context,
                )

        tx.output.tracing_context.tensor_to_context[e] = symbolic_context
        if is_sparse_any(fake_e):
            # TODO: for TensorGuards, this eventually may need more
            #       fields for the size/stride of any other constituents
            values = fake_e._values() if fake_e.is_sparse else fake_e.values()
            tx.output.input_source_to_sizes_strides[source] = {
                "size": fake_e.size(),
                # TODO: revise this, but for now this stride instead of ()
                #       avoids SegFault with PYTORCH_TEST_WITH_DYNAMO=1
                "stride": (1,) * fake_e.ndim,
                "values_size": values.size(),
                "values_stride": values.stride(),
            }
        else:
            tx.output.input_source_to_sizes_strides[source] = {
                "size": fake_e.size(),
                "stride": fake_e.stride(),
            }

        if (
            is_tensor
            and not (static_shapes and source.is_specialized_nn_module())
            and not is_constant_source(source)
        ):
            tx.output.tracked_fakes.append(
                TrackedFake(fake_e, source, symbolic_context)
            )
            tx.output.tracked_fakes_id_to_source[id(e)].append(source)

        return fake_e
    else:
        return e
