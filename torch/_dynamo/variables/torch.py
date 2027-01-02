"""
This module implements variable tracking for torch functions and operations during Dynamo tracing.

It provides classes to handle different types of torch operations:

TorchInGraphFunctionVariable: Handles torch.* functions that should be captured in the FX graph.
Provides special handling for constant folding, tensor methods, and torch function overrides.
Manages complex cases like out= variants and parameter construction.

TorchCtxManagerClassVariable: Handles torch context managers like torch.no_grad(), autocast, etc.
Provides implementations for entering/exiting these contexts during tracing.

DispatchKeySetVariable: Represents torch.DispatchKeySet for managing dispatch keys and
device-specific operations during tracing.

The module includes special handling for:
- Constant folding of pure functions
- Tensor method calls
- torch.nn.Parameter construction
- __torch_function__ overrides
- Context manager state tracking
- Device and dtype management

This is a core part of Dynamo's tracing system, translating torch operations into
traceable graph nodes while preserving correct semantics and handling edge cases.
"""

import enum
import functools
import inspect
import logging
import math
import re
from collections.abc import Callable, Iterable
from contextlib import nullcontext
from typing import Any, NoReturn, TYPE_CHECKING, TypeVar, Union
from typing_extensions import TypeIs

import torch._C
import torch._prims_common
import torch.fx
import torch.nn
import torch.utils._pytree as _pytree
from torch._C import DispatchKeySet
from torch._dynamo.variables.constant import ConstantVariable
from torch._guards import Source, TracingContext
from torch._logging import warning_once
from torch.utils._python_dispatch import is_traceable_wrapper_subclass_type

from .. import config, graph_break_hints, variables
from ..codegen import PyCodegen
from ..create_parameter_op import (
    can_convert_to_tracable_parameter,
    new_parameter_placeholder,
    tracable_create_parameter,
)
from ..exc import (
    raise_observed_exception,
    raise_type_error,
    unimplemented,
    UserError,
    UserErrorType,
)
from ..guards import GuardBuilder, install_guard
from ..source import (
    AttrSource,
    CallFunctionNoArgsSource,
    is_constant_source,
    SyntheticLocalSource,
)
from ..utils import (
    _is_tensorify_enabled,
    check_constant_args,
    check_unspec_or_constant_args,
    fqn,
    guard_if_dyn,
    hashable,
    is_wrapper_or_member_descriptor,
    no_keywords,
    no_positional,
    proxy_args_kwargs,
    specialize_symnode,
    unpack_iterable,
    unwrap_if_wrapper,
)
from ._torch_handlers_registry import TorchHandlerRegistry
from .base import Method, typestr, VariableTracker
from .ctx_manager import (
    AutocastModeVariable,
    ProfilerContextVariable,
    ProfilerRecordFunctionContextVariable,
    TorchFunctionDisableVariable,
)
from .functions import bind_args_cached
from .lists import ListVariable
from .object_protocol import mro_lookup, python_constant_repr_impl, vt_is_iterable
from .torch_function import (
    can_dispatch_torch_function,
    dispatch_torch_function,
    TensorWithTFOverrideVariable,
)
from .torch_schema import detect_generator_reconstruction_tensor_mutations
from .tuples import TupleVariable


try:
    from torch.distributed.fsdp._fully_shard import _fsdp_param_group
except ModuleNotFoundError:
    _fsdp_param_group = None  # type: ignore[assignment]


if TYPE_CHECKING:
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase
    from torch.utils._pytree import TreeSpec

    from .tensor import TensorVariable


T = TypeVar("T")

log = logging.getLogger(__name__)


def _create_internal_torch_function(
    value: Callable[..., Any], kind: "AllowInGraphKind | None" = None
) -> "TorchInGraphFunctionVariable":
    from .builder import SourcelessBuilder

    return SourcelessBuilder.create_internal_torch_function(value, kind)


def _is_supported_out_tensor_layout(
    fake_out: torch.Tensor, *, false_if_dde: bool
) -> bool:
    # Functionalization can preserve standard dense memory formats, but not
    # arbitrary non-contiguous view strides.
    return (
        torch._prims_common.is_contiguous(fake_out, false_if_dde=false_if_dde)
        or torch._prims_common.is_contiguous_for_memory_format(
            fake_out,
            memory_format=torch.channels_last,
            false_if_dde=false_if_dde,
        )
        or torch._prims_common.is_contiguous_for_memory_format(
            fake_out,
            memory_format=torch.channels_last_3d,
            false_if_dde=false_if_dde,
        )
    )


# Writable output arguments of a call (`out=` and the like), each with the shape
# of its tensor or the shapes of its list or tuple of tensors before the call.
_SavedOutArgs = list[tuple[VariableTracker, torch.Size | list[torch.Size | None]]]


supported_ctx_manager_classes = dict.fromkeys(
    [
        torch.profiler.profiler.profile,
        torch.autograd.forward_ad._set_fwd_grad_enabled,
        torch.autograd.forward_ad.dual_level,
        torch.autograd.profiler.profile,
        torch.autograd.profiler.record_function,
        torch._C.DisableTorchFunctionSubclass,
        torch._C.DisableTorchFunction,
        torch._functorch.vmap.vmap_increment_nesting,
        torch._functorch.eager_transforms.grad_increment_nesting,
        torch._functorch.eager_transforms.jvp_increment_nesting,
        torch._functorch.eager_transforms.enable_inplace_requires_grad,
        torch.amp.autocast_mode.autocast,
        torch.autograd.grad_mode.enable_grad,
        torch.autograd.grad_mode.inference_mode,
        torch.autograd.grad_mode.no_grad,
        torch.autograd.grad_mode.set_grad_enabled,
        torch.autograd.graph.disable_saved_tensors_hooks,
        torch.cpu.amp.autocast_mode.autocast,
        torch.cuda.amp.autocast_mode.autocast,
        torch.cuda.use_mem_pool,
        torch.fx.traceback.annotate,
        torch.fx.traceback.annotate.__wrapped__,  # type: ignore[attr-defined]
        torch.fx.traceback._dynamo_region_activation_memory_budget,
        torch.fx.traceback._dynamo_region_activation_memory_budget.__wrapped__,  # type: ignore[attr-defined]
        torch.fx.traceback._dynamo_annotate,
        torch.fx.traceback._dynamo_annotate.__wrapped__,  # type: ignore[attr-defined]
        # We'll let Dynamo inline into the contextlib part of these context
        # manager instances, all the way till it invokes the wrapped function
        # itself (at which point we wrap it back to special context manager
        # VTs).
        #
        # This allows us to support calling functions decorated with these
        # context managers, without much extra effort or code dup.
        torch.nn.attention.sdpa_kernel.__wrapped__,  # type: ignore[attr-defined]
    ]
)


constant_fold_functions_need_guards = [
    torch._C._functorch.get_dynamic_layer_stack_depth,
    torch.accelerator.current_device_index,
    torch.accelerator.current_accelerator,
    torch.cuda.current_device,
    torch.cuda.is_initialized,
    torch.xpu.current_device,
    torch.xpu.is_initialized,
    torch.__future__.get_overwrite_module_params_on_conversion,
]

constant_fold_functions = [
    # Defined in math.integer since Python 3.15, so their __module__ isn't "math"
    math.comb,
    math.factorial,
    math.gcd,
    math.isqrt,
    math.lcm,
    math.perm,
    torch._assert,
    torch._utils._get_device_index,
    torch._C._get_cublas_allow_tf32,
    torch._C._is_any_autocast_enabled,
    torch.accelerator.is_available,
    torch.backends.mps.is_available.__wrapped__,  # type: ignore[attr-defined]
    torch.backends.mps.is_built,
    torch.cuda.get_device_properties,
    torch.cuda.is_available,
    torch.distributed.is_available,
    torch.get_autocast_dtype,
    torch.get_autocast_gpu_dtype,
    torch.get_default_dtype,
    torch.is_autocast_cache_enabled,
    torch.is_autocast_cpu_enabled,
    torch.is_autocast_enabled,
    torch.is_complex,
    torch.is_floating_point,
    torch.nn.functional._Reduction.get_enum,  # type: ignore[attr-defined]
    torch.promote_types,
    torch._C._get_privateuse1_backend_name,
    torch.autograd._is_checkpoint_valid,
    torch.mps.is_available,
    torch.mtia.is_available,
    torch.xpu.get_device_properties,
    torch.xpu.is_available,
] + constant_fold_functions_need_guards
if torch.distributed.is_available():
    constant_fold_functions.extend(
        [
            torch.distributed.is_initialized,
            torch.distributed.get_rank,
            torch.distributed.get_world_size,
        ]
    )
# Convert to dict for O(1) access times
constant_fold_functions_need_guards = dict.fromkeys(constant_fold_functions_need_guards)
constant_fold_functions = dict.fromkeys(constant_fold_functions)

# Ops that consume scalar values from 0-d tensors (via .item()) for computation
# only, not for output shapes. When capture_scalar_outputs is enabled, these ops
# create unbacked symbols that don't affect the outputs, causing
# PendingUnbackedSymbolNotFound errors.
#
# We use an explicit allowlist rather than generically suppressing for any 0-d
# tensor argument because an op could legitimately create unbacked symbols for
# data-dependent output shapes. Suppressing those would silently drop binding
# information.
ops_consuming_unbacked_scalars: frozenset[Callable[..., Any]] = frozenset(
    {
        # ops with Scalar alpha/beta/value arguments
        torch.add,
        torch.sub,
        torch.addmm,
        torch.addmv,
        torch.addr,
        torch.addbmm,
        torch.baddbmm,
        torch.addcmul,
        torch.addcdiv,
        # foreach ops with scalar/alpha arguments
        torch._foreach_add,
        torch._foreach_add_,
        torch._foreach_sub,
        torch._foreach_sub_,
        torch._foreach_mul,
        torch._foreach_mul_,
        torch._foreach_div,
        torch._foreach_div_,
        torch._foreach_clamp,
        torch._foreach_clamp_,
        torch._foreach_clamp_max,
        torch._foreach_clamp_max_,
        torch._foreach_clamp_min,
        torch._foreach_clamp_min_,
        torch._foreach_maximum,
        torch._foreach_maximum_,
        torch._foreach_minimum,
        torch._foreach_minimum_,
        torch._foreach_pow,
        torch._foreach_pow_,
        torch._foreach_lerp,
        torch._foreach_lerp_,
        torch._foreach_addcmul,
        torch._foreach_addcmul_,
        torch._foreach_addcdiv,
        torch._foreach_addcdiv_,
    }
)

# Derived set of method names for TensorVariable.call_method. Includes inplace
# variants (e.g., "add_") since those are only callable as tensor methods.
# This is a set of strings (not function objects) because the call_method path
# only has the method name, whereas call_function has the actual function object.
methods_consuming_unbacked_scalars: frozenset[str] = frozenset(
    name
    for fn in ops_consuming_unbacked_scalars
    for name in (fn.__name__, fn.__name__ + "_")
    if hasattr(torch.Tensor, name)
)


bin_ops = dict.fromkeys(["add", "sub", "mul", "div", "sqrt"])


@functools.cache
def get_overridable_functions() -> set[Callable[..., Any]]:
    from itertools import chain

    from torch.overrides import get_overridable_functions as get_overridable_functions_
    from torch.utils._device import _device_constructors

    funcs = set(chain.from_iterable(get_overridable_functions_().values()))
    funcs.update(_device_constructors())
    more: set[Callable[..., Any]] = {
        torch.ones_like,
        torch.zeros_like,
        torch.empty_like,
        torch.full_like,
    }
    funcs.update(more)
    return funcs


class BaseTorchVariable(VariableTracker):
    """common base for all torch.* functions, classes, modules and other things"""

    @classmethod
    def create_with_source(cls, value: Any, source: Source) -> "BaseTorchVariable":
        if inspect.isclass(value):
            install_guard(source.make_guard(GuardBuilder.CLASS_MATCH))
        elif inspect.ismodule(value):
            install_guard(source.make_guard(GuardBuilder.MODULE_MATCH))
        elif inspect.isfunction(value):
            install_guard(source.make_guard(GuardBuilder.CLOSURE_MATCH))
        elif (
            inspect.isbuiltin(value)
            or (inspect.ismethoddescriptor(value) and not is_constant_source(source))
            or isinstance(value, (torch._ops.OpOverload, torch._ops.OpOverloadPacket))
        ):
            install_guard(source.make_guard(GuardBuilder.BUILTIN_MATCH))
        elif is_wrapper_or_member_descriptor(value) or isinstance(
            value, torch._dynamo.compiled_autograd.Op
        ):
            # Don't need to guard on wrappers
            pass
        else:
            install_guard(source.make_guard(GuardBuilder.FUNCTION_MATCH))
        return cls(value, source=source)

    def __init__(self, value: Any, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.value = value

    def reconstruct(self, codegen: "PyCodegen") -> None:
        try:
            name = f"{self.value.__module__}.{self.value.__name__}"
        except Exception:
            name = f"torch_obj_{id(self.value)}"
        unique_var_name = "__" + re.sub(r"[^a-zA-Z0-9_]+", "_", name)
        codegen.extend_output(
            codegen.setup_globally_cached(unique_var_name, self.value)
        )

    def as_proxy(self) -> Any:
        return self.value

    def as_python_constant(self) -> Any:
        return self.value

    def get_real_python_backed_value(self) -> Any:
        return self.value

    def tp_richcompare_impl(
        self, tx: "InstructionTranslatorBase", other: VariableTracker, op: str
    ) -> VariableTracker:
        from .object_protocol import python_constant_richcompare_impl

        return python_constant_richcompare_impl(self, tx, other, op)

    def nb_or_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        return self._nb_binop_impl(tx, other, "__or__", "__ror__", reverse)

    def nb_subtract_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        return self._nb_binop_impl(tx, other, "__sub__", "__rsub__", reverse)

    def _nb_binop_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        forward: str,
        reverse_dunder: str,
        reverse: bool,
    ) -> VariableTracker:
        dunder = reverse_dunder if reverse else forward
        method = getattr(type(self.value), dunder, None)
        if method is None:
            return VariableTracker.build(tx, NotImplemented)
        try:
            other_val = other.as_python_constant()
        except NotImplementedError:
            return VariableTracker.build(tx, NotImplemented)
        result = method(self.value, other_val)
        if result is NotImplemented:
            return VariableTracker.build(tx, NotImplemented)
        return VariableTracker.build(tx, result)

    def tp_hash_impl(self, tx: "InstructionTranslatorBase") -> tuple[int, bool]:
        return hash(self.value), False

    def call_obj_hasattr(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> ConstantVariable:
        return VariableTracker.build(tx, hasattr(self.value, name))  # type: ignore[return-value]

    def can_constant_fold_through(self) -> bool:
        if self.value in constant_fold_functions:
            return True

        if (
            self.value is torch.autograd._profiler_enabled
            and config.constant_fold_autograd_profiler_enabled
        ):
            # The relevant flag is enabled only for export. One might wonder
            # why?
            #
            # Actually we would like to not graph break even in the case of
            # Dynamo. But there is a weird-unsolved bug with Kineto + Dynamo
            # when there are distributed jobs that lead to NCCL timeouts. This
            # bug is a rare edege case, but we have not been able to root cause
            # it yet. See https://www.internalfb.com/sevmanager/view/560336 for
            # more details.
            #
            # So is this safe for export? Yes, for export, we do not anticipate
            # JIT tracing in distributed job training, and the weird edge-case
            # interaction with Kineto is not a valid usecase. So, this is ok.
            return True

        return getattr(self.value, "__module__", None) in ("math", "cmath")

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        return python_constant_repr_impl(self, tx)

    def tp_str_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        return python_constant_repr_impl(self, tx, fn=str)


class TorchCtxManagerClassVariable(BaseTorchVariable):
    """Points to a context manager class in torch.* that dynamo has implementations"""

    def __repr__(self) -> str:
        return f"TorchCtxManagerClassVariable({self.value})"

    @staticmethod
    def is_matching_cls(value: Any) -> bool:
        # Unwrap if it's a functools.lru_cache wrapper
        value = unwrap_if_wrapper(value)
        # We can't do isinstance(value, type) check because some ctx managers
        # are implemented as a function decorated by contextlib.contextmanager,
        # E.g., torch._functorch.vmap.vmap_increment_nesting.
        return (
            # Context manager type or function with @contextmanager is callable
            callable(value)
            and (
                hashable(value)  # accesses value.__hash__()
                and value in supported_ctx_manager_classes
            )
        )

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: "dict[str, VariableTracker]",
    ) -> "VariableTracker":
        from . import (
            DisabledSavedTensorsHooksVariable,
            DualLevelContextManager,
            FSDPParamGroupUseTrainingStateVariable,
            FxTracebackAnnotateVariable,
            GradIncrementNestingCtxManagerVariable,
            GradInplaceRequiresGradCtxManagerVariable,
            GradModeVariable,
            InferenceModeVariable,
            JvpIncrementNestingCtxManagerVariable,
            SetFwdGradEnabledContextManager,
            VmapIncrementNestingCtxManagerVariable,
        )

        if self.value is torch.no_grad:
            return self._call_grad_mode(tx, False, args, kwargs)
        elif self.value is torch.cuda.use_mem_pool:
            return self._call_use_mem_pool(tx, args, kwargs)
        elif self.value is torch.enable_grad:
            return self._call_grad_mode(tx, True, args, kwargs)
        elif self.value is torch.set_grad_enabled and len(args) == 1:
            return GradModeVariable.create(
                tx, args[0].as_python_constant(), initialized=True
            )
        elif self.value is torch.inference_mode:
            if len(args) > 1:
                raise AssertionError(
                    f"torch.inference_mode expects at most 1 arg, got {len(args)}"
                )
            if len(kwargs) != 0:
                raise AssertionError(
                    f"torch.inference_mode expects no kwargs, got {len(kwargs)}"
                )
            inf_mode = args[0].as_python_constant() if len(args) == 1 else True
            return InferenceModeVariable.create(tx, inf_mode)
        elif self.value in (
            torch.fx.traceback.annotate,
            torch.fx.traceback.annotate.__wrapped__,  # type: ignore[attr-defined]
        ):
            return self._call_fx_traceback_annotate(tx, args, kwargs)
        elif self.value in (
            torch.fx.traceback._dynamo_annotate,
            torch.fx.traceback._dynamo_annotate.__wrapped__,  # type: ignore[attr-defined]
        ):
            if len(args) != 1 or kwargs:
                raise AssertionError("_dynamo_annotate expects one positional argument")
            return FxTracebackAnnotateVariable.create(
                dict(args[0].as_python_constant())
            )
        elif self.value in (
            torch.fx.traceback._dynamo_region_activation_memory_budget,
            torch.fx.traceback._dynamo_region_activation_memory_budget.__wrapped__,  # type: ignore[attr-defined]
        ):
            return self._call_region_activation_memory_budget(args, kwargs)
        elif inspect.isclass(self.value) and issubclass(self.value, torch.Stream):
            return self._call_stream_class(tx)
        elif self.value in (
            torch.amp.autocast_mode.autocast,
            torch.cuda.amp.autocast,
            torch.cpu.amp.autocast,
        ):
            # pyrefly: ignore [bad-argument-type]
            return AutocastModeVariable.create(self.value, args, kwargs)
        elif self.value in (
            torch.profiler.record_function,
            torch.autograd.profiler.record_function,
        ):
            return ProfilerRecordFunctionContextVariable.create(
                func=self.value, record_args=args, record_kwargs=kwargs
            )
        elif self.value in (
            torch.profiler.profile,
            torch.autograd.profiler.profile,
        ):
            warning_once(log, "Profiler function %s will be ignored", self.value)
            return ProfilerContextVariable()  # noqa: RVT001
        elif (
            self.value is torch._C.DisableTorchFunctionSubclass
            or self.value is torch._C.DisableTorchFunction
        ):
            if args or kwargs:
                raise AssertionError(
                    "DisableTorchFunctionSubclass/DisableTorchFunction expects no args or kwargs"
                )
            return TorchFunctionDisableVariable.create(
                tx, only_subclass=self.value is torch._C.DisableTorchFunctionSubclass
            )
        elif self.value is torch._functorch.vmap.vmap_increment_nesting:
            if len(args) != 2:
                raise AssertionError(
                    f"vmap_increment_nesting expects 2 args, got {len(args)}"
                )
            return VmapIncrementNestingCtxManagerVariable.create(
                tx,
                args,
            )
        elif self.value is torch._functorch.eager_transforms.jvp_increment_nesting:
            if len(args) != 0:
                raise AssertionError(
                    f"jvp_increment_nesting expects 0 args, got {len(args)}"
                )
            return JvpIncrementNestingCtxManagerVariable.create(tx)
        elif self.value is torch.autograd.forward_ad._set_fwd_grad_enabled:
            if len(args) != 1:
                raise AssertionError(
                    f"_set_fwd_grad_enabled expects 1 arg, got {len(args)}"
                )
            return SetFwdGradEnabledContextManager.create(
                tx,
                [guard_if_dyn(x) for x in args],
            )
        elif self.value is torch.autograd.forward_ad.dual_level:
            if len(args) != 0:
                raise AssertionError(f"dual_level expects 0 args, got {len(args)}")
            return DualLevelContextManager.create(tx)
        elif self.value is torch._functorch.eager_transforms.grad_increment_nesting:
            if len(args) != 0:
                raise AssertionError(
                    f"grad_increment_nesting expects 0 args, got {len(args)}"
                )
            return GradIncrementNestingCtxManagerVariable.create(tx)
        elif (
            self.value is torch._functorch.eager_transforms.enable_inplace_requires_grad
        ):
            if len(args) != 1:
                raise AssertionError(
                    f"enable_inplace_requires_grad expects 1 arg, got {len(args)}"
                )
            return GradInplaceRequiresGradCtxManagerVariable.create(
                tx,
                [guard_if_dyn(x) for x in args],
            )
        elif self.value is torch.autograd.graph.disable_saved_tensors_hooks:
            if len(args) != 1:
                raise AssertionError(
                    f"disable_saved_tensors_hooks expects 1 arg, got {len(args)}"
                )
            return DisabledSavedTensorsHooksVariable.create(
                tx, args[0].as_python_constant()
            )
        elif (
            _fsdp_param_group is not None
            and self.value is _fsdp_param_group.FSDPParamGroup.use_training_state
        ):
            if len(args) != 2:
                raise AssertionError(
                    f"FSDPParamGroup.use_training_state expects 2 args, got {len(args)}"
                )
            return FSDPParamGroupUseTrainingStateVariable.create(
                tx, args[0], args[1].as_python_constant()
            )
        elif self.value is torch.nn.attention.sdpa_kernel.__wrapped__:  # type: ignore[attr-defined]
            return self._call_sdpa_kernel(tx, args, kwargs)

        return super().call_function(tx, args, kwargs)

    @staticmethod
    def _call_grad_mode(
        tx: "InstructionTranslatorBase",
        enabled: bool,
        args: list[VariableTracker],
        kwargs: "dict[str, VariableTracker]",
    ) -> VariableTracker:
        """torch.no_grad and torch.enable_grad, as a context manager or as a
        decorator of a function"""
        from . import GradModeVariable

        if len(args) == 1 and isinstance(
            args[0], variables.functions.BaseUserFunctionVariable
        ):
            ctx = GradModeVariable.create(tx, enabled)
            return ctx.call_function(tx, args, kwargs)
        return GradModeVariable.create(tx, enabled)

    @staticmethod
    def _call_use_mem_pool(
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: "dict[str, VariableTracker]",
    ) -> VariableTracker:
        from . import CUDAMemPoolContextVariable

        no_grow = kwargs.pop("no_grow", None)
        if no_grow is not None and not (
            no_grow.is_python_constant() and no_grow.as_python_constant() is False
        ):
            unimplemented(
                gb_type="torch.cuda.use_mem_pool with no_grow",
                context=f"no_grow={no_grow}",
                explanation="Dynamo doesn't support torch.cuda.use_mem_pool(no_grow=True).",
                hints=["Enter the context outside the compiled region."],
            )
        unexpected_kwargs = [k for k in kwargs if k not in ("pool", "device")]
        if unexpected_kwargs:
            raise_type_error(
                tx,
                "use_mem_pool() got an unexpected keyword argument "
                f"'{unexpected_kwargs[0]}'",
            )
        if args and "pool" in kwargs:
            raise_type_error(
                tx, "use_mem_pool() got multiple values for argument 'pool'"
            )
        if len(args) > 1 and "device" in kwargs:
            raise_type_error(
                tx, "use_mem_pool() got multiple values for argument 'device'"
            )
        if len(args) > 2:
            raise_type_error(
                tx,
                "use_mem_pool() takes from 1 to 2 positional arguments "
                f"but {len(args)} were given",
            )
        if not args and "pool" not in kwargs:
            raise_type_error(
                tx,
                "use_mem_pool() missing 1 required positional argument: 'pool'",
            )
        mempool = args[0] if args else kwargs["pool"]
        device = args[1] if len(args) > 1 else kwargs.get("device")
        return CUDAMemPoolContextVariable.create(tx, mempool, device)

    @staticmethod
    def _annotation_constant(value: VariableTracker) -> Any:
        value = value.realize()
        if isinstance(value, variables.SymNodeVariable):
            if value.python_type() is not float:
                unimplemented(
                    gb_type="dynamic value in torch.fx.traceback.annotate",
                    context=str(value),
                    explanation="Annotation values are stored as constants in the graph. "
                    "Dynamic floats are specialized, but other dynamic values are not, "
                    "since specializing them (e.g. a tensor size) can cause a recompile "
                    "for every distinct value.",
                    hints=[
                        "Compute the annotation value from configuration rather than from tensors or sizes.",
                    ],
                )
            # e.g. per-layer float settings sharing one forward
            value = specialize_symnode(value)
        return value.as_python_constant()

    @classmethod
    def _call_fx_traceback_annotate(
        cls,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: "dict[str, VariableTracker]",
    ) -> VariableTracker:
        from . import FxTracebackAnnotateVariable

        if len(args) > 1:
            raise AssertionError(
                f"torch.fx.traceback.annotate expects at most 1 arg, got {len(args)}"
            )
        if len(kwargs) != 0:
            raise AssertionError(
                f"torch.fx.traceback.annotate expects no kwargs, got {len(kwargs)}"
            )

        annotation = args[0].realize()
        if isinstance(annotation, variables.UserDefinedDictVariable):
            unimplemented(
                gb_type="dict subclass in torch.fx.traceback.annotate",
                context=str(annotation),
                explanation="Dynamo reads annotation entries directly, which would bypass "
                "overridden mapping methods (e.g. __getitem__) on a dict subclass.",
                hints=[
                    "Pass a plain dict to torch.fx.traceback.annotate.",
                ],
            )
        if isinstance(annotation, variables.ConstDictVariable):
            if annotation.source and not is_constant_source(annotation.source):
                if not isinstance(
                    annotation,
                    (variables.OrderedDictVariable, variables.DunderDictVariable),
                ):
                    tx.output.guard_on_key_order.add(annotation.source)
                annotation.install_dict_keys_match_guard()
            annotation_dict = {
                k.vt.as_python_constant(): cls._annotation_constant(v)
                for k, v in annotation.items.items()
            }
        else:
            annotation_dict = annotation.as_python_constant()
        return FxTracebackAnnotateVariable.create(annotation_dict)

    @staticmethod
    def _call_region_activation_memory_budget(
        args: list[VariableTracker],
        kwargs: "dict[str, VariableTracker]",
    ) -> VariableTracker:
        from . import FxTracebackAnnotateVariable

        if len(args) != 1 or kwargs:
            raise AssertionError(
                "_dynamo_region_activation_memory_budget expects "
                "one positional argument"
            )
        budget = guard_if_dyn(args[0])
        if type(budget) is not float:
            raise AssertionError(
                f"expected a float budget, got {type(budget).__name__}"
            )
        return FxTracebackAnnotateVariable.create(
            {torch.fx.traceback.MEMORY_BUDGET_ANNOTATION_KEY: budget}
        )

    def _call_stream_class(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        from torch._dynamo.variables.builder import wrap_fx_proxy_cls

        from . import StreamVariable

        return wrap_fx_proxy_cls(
            StreamVariable,
            tx,
            tx.output.create_proxy(
                "call_function",
                self.value,
                (),
                {},
            ),
        )

    def _call_sdpa_kernel(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: "dict[str, VariableTracker]",
    ) -> VariableTracker:
        from . import SDPAKernelVariable

        name_to_arg_map = bind_args_cached(
            self,
            self.value,
            tx,
            self.source,
            args,
            kwargs,
        )
        backends = name_to_arg_map["backends"].as_python_constant()
        set_priority = name_to_arg_map["set_priority"].as_python_constant()
        return SDPAKernelVariable.create(tx, backends, set_priority)


class AllowInGraphKind(enum.Enum):
    DEFAULT = "default"
    NONSTRICT_TRACE = "nonstrict_trace"
    LEAF_FUNCTION = "leaf_function"


_CONSTANT_FN_METADATA_ATTRS = frozenset(
    {"__name__", "__qualname__", "__module__", "__doc__"}
)


class TorchInGraphFunctionVariable(BaseTorchVariable):
    """Points to a torch function/method that should be put in FX graph"""

    def __init__(
        self,
        value: Callable[..., Any],
        kind: AllowInGraphKind | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(value, **kwargs)
        from ..trace_rules import is_leaf_function, is_nonstrict_trace_callable

        if kind is None:
            if is_leaf_function(value):
                kind = AllowInGraphKind.LEAF_FUNCTION
            elif is_nonstrict_trace_callable(value):
                kind = AllowInGraphKind.NONSTRICT_TRACE
            else:
                kind = AllowInGraphKind.DEFAULT

        self.kind = kind

    def __repr__(self) -> str:
        return f"TorchInGraphFunctionVariable({self.value}, kind={self.kind})"

    def get_function(self) -> Callable[..., Any]:
        return self.value

    @staticmethod
    def _get_mutating_kwarg_names(
        fn: torch._ops.OpOverload | torch._ops.OpOverloadPacket,
    ) -> tuple[str, ...]:
        if isinstance(fn, torch._ops.OpOverload):
            schemas = (fn._schema,)
        else:
            schemas = fn._schemas.values()

        return tuple(
            dict.fromkeys(
                arg.name
                for schema in schemas
                for arg in schema.arguments
                if arg.kwarg_only
                and arg.alias_info is not None
                and arg.alias_info.is_write
            )
        )

    @staticmethod
    @functools.cache
    def _get_handlers() -> dict[Callable[..., Any], Callable[..., Any]]:
        """Build a dict from function -> method to handle it so that we are O(1)
        in terms of the number of function with special handling."""
        # These modules import from this package, which is still being loaded when it
        # imports torch.py, and they look up functions all over torch.
        from . import (
            _torch_handlers_autograd,
            _torch_handlers_checks,
            _torch_handlers_compiler,
            _torch_handlers_devices,
            _torch_handlers_distributed,
            _torch_handlers_global_state,
            _torch_handlers_math,
            _torch_handlers_nn,
            _torch_handlers_overrides,
            _torch_handlers_symbolic_shapes,
            _torch_handlers_tensors,
        )

        registry = TorchHandlerRegistry()
        registry.update(_torch_handlers_autograd.registry)
        registry.update(_torch_handlers_checks.registry)
        registry.update(_torch_handlers_compiler.registry)
        registry.update(_torch_handlers_devices.registry)
        registry.update(_torch_handlers_distributed.registry)
        registry.update(_torch_handlers_global_state.registry)
        registry.update(_torch_handlers_math.registry)
        registry.update(_torch_handlers_nn.registry)
        registry.update(_torch_handlers_overrides.registry)
        registry.update(_torch_handlers_symbolic_shapes.registry)
        registry.update(_torch_handlers_tensors.registry)
        _torch_handlers_devices.register_device_interface_handlers(registry)
        return registry.handlers

    def tp_getattro_impl(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> "VariableTracker":
        source = self.source and AttrSource(self.source, name)
        try:
            member = getattr(self.value, name)
        except AttributeError:
            raise_observed_exception(AttributeError, tx)
            raise

        if isinstance(
            member, (torch._ops.OpOverloadPacket, torch._ops.OpOverload)
        ) and torch._dynamo.trace_rules.is_aten_op_or_tensor_method(member):
            if source is not None:
                if type(mro_lookup(type(self.value), name)) is property:
                    # Guarding the result would call the property getter again.
                    return TorchInGraphFunctionVariable(  # noqa: RVT001
                        member, source=source
                    )
                return TorchInGraphFunctionVariable.create_with_source(member, source)
            return _create_internal_torch_function(member)
        # Function metadata (__name__, __module__, __qualname__, ...) is
        # immutable on builtins and descriptors, so it can be constant folded.
        if name in _CONSTANT_FN_METADATA_ATTRS and ConstantVariable.is_literal(member):
            return ConstantVariable.create(member)
        return variables.GetAttrVariable(self, name, source=source)

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: "dict[str, VariableTracker]",
    ) -> "VariableTracker":
        from . import SymNodeVariable
        from .builder import wrap_fx_proxy

        if self.kind == AllowInGraphKind.NONSTRICT_TRACE:
            return self._call_nonstrict_traceable_function(tx, args, kwargs)

        if self.kind == AllowInGraphKind.LEAF_FUNCTION:
            return self._call_leaf_function(tx, args, kwargs)

        if self.torch_function_override_enabled(tx, args, kwargs):
            return dispatch_torch_function(tx, self, args, kwargs)

        if self.can_constant_fold_through():
            self._check_constant_fold_device(args, kwargs)

        if self.can_constant_fold_through() and check_constant_args(args, kwargs):
            return self._constant_fold(tx, args, kwargs)

        if self.is_tensor_method():
            from .tensor import TensorVariable

            name = self.value.__name__
            # Guard against inplace view op on input tensor (not supported)
            if args and isinstance(args[0], TensorVariable) and name.endswith("_"):
                self._check_inplace_view_on_graph_input(tx, args[0], name)
            # call_tensor_method records `x.<name>(...)`, which resolves on
            # type(x) when the graph runs. If a tensor subclass overrides the
            # method, fall through so the graph calls the descriptor itself.
            self_type = args[0].python_type() if args and args[0].is_tensor() else None
            if (
                self_type is None
                or self_type is torch.Tensor
                or mro_lookup(self_type, name) is mro_lookup(torch.Tensor, name)
            ):
                return self.call_tensor_method(tx, list(args), kwargs)

        special_handler = self._get_handlers().get(self.value)
        if special_handler:
            result = special_handler(self, tx, *args, **kwargs)
            if result:
                return result

        any_symints_or_symfloats = any(isinstance(x, SymNodeVariable) for x in args)

        all_ints_or_floats = all(
            isinstance(x, SymNodeVariable) or x.is_python_constant() for x in args
        )
        # Intentional abstraction violation: when tensorify is enabled,
        # skip this graph break. Scalar-only bin_ops on SymInt/SymFloat
        # args are valid symbolic arithmetic that Dynamo can trace.
        # The tensorify pass (in AOTAutograd) will convert SymFloat
        # scalar ops to tensor ops downstream; SymInt ops flow through
        # as symbolic expressions.
        if (
            getattr(self.value, "__module__", "") == "torch"
            and self.value.__name__ in bin_ops
            and any_symints_or_symfloats
            and all_ints_or_floats
            and not _is_tensorify_enabled()
        ):
            self._unimplemented_symint_only_bin_op(args, kwargs)

        # TODO(voz): Replace w/ dynamic shape rewrite table.
        # Ideally, we would be able to do this at ctor time, but alas we need a combination
        # of value + args to determine this.
        fn_ = self.value
        if any_symints_or_symfloats:
            torch_sym_op = f"_sym_{self.value.__name__}"
            if getattr(self.value, "__module__", None) == "math" and hasattr(
                torch, torch_sym_op
            ):
                fn_ = getattr(torch, torch_sym_op)

        # TODO for each of the following check on `out=` or `requires_grad=`
        # variant torch ops, the original function could come from a user
        # defined `@allow_in_graph` function as well, which doesn't have the
        # same semantics as the torch ops.

        # Calling fake tensor propagation can mutate writable output tensors in
        # tx.output.tracked_fakes. tracked_fakes are used to apply
        # symbolic_shape guards. Mutating them destroys the information
        # prior to tracing, which is essential for creating right
        # guards. So save the shape now, and check later if it has
        # changed. If it has, graph break.
        saved_out_args: _SavedOutArgs = []
        auto_functionalizes = False
        if kwargs:
            saved_out_args, auto_functionalizes = self._save_out_arg_shapes(
                tx, args, kwargs
            )

        ctx = nullcontext
        if fn_ in ops_consuming_unbacked_scalars:
            if tx.fake_mode and tx.fake_mode.shape_env:
                ctx = tx.fake_mode.shape_env.ignore_fresh_unbacked_symbols

        with ctx(), detect_generator_reconstruction_tensor_mutations(tx, args, kwargs):
            tensor_variable = wrap_fx_proxy(
                tx=tx,
                proxy=tx.output.create_proxy(
                    "call_function",
                    fn_,
                    *proxy_args_kwargs(args, kwargs),
                ),
            )

        # Handle e.g., `torch.ones(10, requires_grad=True)`
        if (
            tensor_variable.is_tensor()
            and "requires_grad" in kwargs
            and kwargs["requires_grad"].as_python_constant()
        ):
            unimplemented(
                gb_type="Attempted to use tensor creation function with requires_grad=True",
                context=f"fn={self.value}, args={args}, kwargs={kwargs}",
                explanation="Dynamo does not support this.",
                hints=[
                    "Create the tensor outside the compiled region.",
                    "Do not set `requires_grad=True`.",
                    *graph_break_hints.SUPPORTABLE,
                ],
            )

        # Handle e.g., `torch.add(a, b, out=result)` and operators whose writable
        # output arguments have schema-specific names such as `values` or `out0`.
        if saved_out_args:
            self._check_out_args_after_call(
                args, kwargs, saved_out_args, auto_functionalizes
            )

        return tensor_variable

    def _save_out_arg_shapes(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: "dict[str, VariableTracker]",
    ) -> tuple[_SavedOutArgs, bool]:
        """Returns the writable output arguments in `kwargs` with their shapes
        before the call, and whether the call auto-functionalizes them."""
        out_arg_names: list[str] = ["out"] if "out" in kwargs else []
        selected_overload: torch._ops.OpOverload | None = None
        if isinstance(self.value, torch._ops.OpOverload):
            selected_overload = self.value
        elif isinstance(self.value, torch._ops.OpOverloadPacket) and kwargs:
            possible_out_args = self._get_mutating_kwarg_names(self.value)
            if any(name in kwargs for name in possible_out_args):
                from .._pt2_compliant_ops import resolve_op_overload

                proxy_args, proxy_kwargs = proxy_args_kwargs(args, kwargs)
                selected_overload = resolve_op_overload(
                    tx.output, self.value, proxy_args, proxy_kwargs
                )

        if selected_overload is not None:
            if torch._library.utils.is_out(selected_overload):
                out_arg_names.extend(
                    name
                    for name in self._get_mutating_kwarg_names(selected_overload)
                    if name in kwargs and name != "out"
                )

        auto_functionalizes = False
        if out_arg_names and selected_overload is not None:
            from torch._higher_order_ops.auto_functionalize import (
                can_auto_functionalize,
            )

            auto_functionalizes = can_auto_functionalize(selected_overload)

        saved_out_args: list[
            tuple[VariableTracker, torch.Size | list[torch.Size | None]]
        ] = []
        for out_arg_name in out_arg_names:
            out_kwarg_vt = kwargs[out_arg_name]
            saved_out_shapes: torch.Size | list[torch.Size | None] | None = None

            # e.g., out=(t1, t2, ...)
            if isinstance(out_kwarg_vt, (TupleVariable, ListVariable)):
                saved_out_shapes = []
                for vt in out_kwarg_vt.items:
                    if vt.is_tensor():
                        shape = vt.as_proxy().node.meta["example_value"].shape
                    else:
                        shape = None
                    saved_out_shapes.append(shape)

            # e.g., out=output_tensor
            if out_kwarg_vt.is_tensor():
                saved_out_shapes = (
                    out_kwarg_vt.as_proxy().node.meta["example_value"].shape
                )

            if saved_out_shapes is not None:
                saved_out_args.append((out_kwarg_vt, saved_out_shapes))
        return saved_out_args, auto_functionalizes

    def _check_out_args_after_call(
        self,
        args: list[VariableTracker],
        kwargs: "dict[str, VariableTracker]",
        saved_out_args: _SavedOutArgs,
        auto_functionalizes: bool,
    ) -> None:
        for out_kwarg_vt, saved_out_shapes in saved_out_args:
            # Out variants of torch operators like torch.sort and torch.sigmoid
            # mutate the tensors passed as writable outputs.
            #
            # However, it's non-trivial to update all references of the old
            # `TensorVariable` to the new one returned (`result_var`), so we
            # take the conservative approach to graph break on size changes, and
            # assume other cases can fall through soundly.
            #
            # Note that although these tensor variables would hold different
            # proxies, the in-place mutation semantics is preserved in the FX
            # graph, so we won't have correctness issues.
            if isinstance(saved_out_shapes, list):
                for out_tensor_vt, saved_out_shape in zip(
                    out_kwarg_vt.items,  # type: ignore[union-attr]
                    saved_out_shapes,
                ):
                    if saved_out_shape is None:
                        # This should be extremely rare, but it's kept for now
                        # until we invest in enforcing the `out=` kwarg for only
                        # torch methods.
                        continue

                    if not out_tensor_vt.is_tensor():
                        raise AssertionError(
                            "Expected out= list element to be a tensor"
                        )
                    fake_out = out_tensor_vt.proxy.node.meta["example_value"]
                    if saved_out_shape != fake_out.shape:
                        # It's hard to get out variants with resizing on graph inputs work
                        # properly across dynamo/aot/inductor, just fall back.
                        unimplemented(
                            gb_type="Shape mismatch with out= list of tensor variants",
                            context=f"fn={self.value}, args={args}, kwargs={kwargs}",
                            explanation=(
                                f"Shape mismatch when calling {self.value} with `out=`. "
                                f"Provided `out=` shape: {saved_out_shape}. Actual shape: {fake_out.shape}."
                            ),
                            hints=[
                                *graph_break_hints.SUPPORTABLE,
                            ],
                        )
                    if not auto_functionalizes and not _is_supported_out_tensor_layout(
                        fake_out, false_if_dde=False
                    ):
                        # It's difficult to handle strides correctly in functionalization
                        # when calling an out= op with a non-contiguous out argument
                        unimplemented(
                            gb_type="Attempted to call op with non-contiguous `out=` list of tensors",
                            context=f"self.value={self.value}, args={args}, kwargs={kwargs}",
                            explanation="Dynamo does not support this.",
                            hints=[
                                *graph_break_hints.SUPPORTABLE,
                            ],
                        )
            else:
                if not out_kwarg_vt.is_tensor():
                    raise AssertionError("Expected out= kwarg to be a tensor")
                if "example_value" not in out_kwarg_vt.as_proxy().node.meta:
                    raise AssertionError(
                        "Expected out= kwarg proxy node to have example_value metadata"
                    )
                fake_out = out_kwarg_vt.as_proxy().node.meta["example_value"]
                if saved_out_shapes != fake_out.shape:
                    # It's hard to get out variants with resizing on graph inputs work
                    # properly across dynamo/aot/inductor, just fall back.
                    unimplemented(
                        gb_type="Shape mismatch with out= tensor variant",
                        context=f"fn={self.value}, args={args}, kwargs={kwargs}",
                        explanation=(
                            f"Shape mismatch when calling {self.value} with `out=`. "
                            f"Provided `out=` shape: {saved_out_shapes}. Actual shape: {fake_out.shape}."
                        ),
                        hints=[
                            *graph_break_hints.SUPPORTABLE,
                        ],
                    )
                if not auto_functionalizes and not _is_supported_out_tensor_layout(
                    fake_out, false_if_dde=True
                ):
                    # It's difficult to handle strides correctly in functionalization
                    # when calling an out= op with a non-contiguous out argument
                    unimplemented(
                        gb_type="Attempted to call op with non-contiguous `out=` tensor",
                        context=f"self.value={self.value}, args={args}, kwargs={kwargs}",
                        explanation="Dynamo does not support this.",
                        hints=[
                            *graph_break_hints.SUPPORTABLE,
                        ],
                    )

    def _check_constant_fold_device(
        self, args: list[VariableTracker], kwargs: "dict[str, VariableTracker]"
    ) -> None:
        from .tensor import CurrentDeviceVariable

        if any(isinstance(a, CurrentDeviceVariable) for a in (*args, *kwargs.values())):
            # Under CooR the current device's index is only known at runtime, so
            # there is no constant to fold to. Breaking is correct rather than
            # merely conservative: get_device_properties mixes rank-invariant
            # hardware facts with per-card identity (uuid, pci_bus_id), so the
            # compiling rank's answer is not right for every rank. The eager
            # fallback reads the running rank's.
            unimplemented(
                gb_type="Constant fold with a rank-relative device",
                context=fqn(self.value),
                explanation=(
                    f"`{fqn(self.value)}` was called with the current device, "
                    "whose index is only known at runtime under "
                    "compile_on_one_rank, so the result cannot be folded into "
                    "the graph."
                ),
                hints=[
                    "This graph break is expected under compile_on_one_rank.",
                    "The resumed eager call observes the running rank's device.",
                    "Pass an explicit device if the value is the same on every rank.",
                ],
            )

    def _constant_fold(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: "dict[str, VariableTracker]",
    ) -> VariableTracker:
        # constant fold functions need to be guarded.
        if self.value in constant_fold_functions_need_guards:
            if self.source is None:
                raise AssertionError(
                    "Expected source to be set for constant fold function needing guards"
                )
            source = CallFunctionNoArgsSource(self.source)
            install_guard(source.make_guard(GuardBuilder.EQUALS_MATCH))
        # constant fold
        try:
            return VariableTracker.build(
                tx,
                self.as_python_constant()(
                    *[x.as_python_constant() for x in args],
                    **{k: v.as_python_constant() for k, v in kwargs.items()},
                ),
            )
        except (OverflowError, TypeError, ValueError) as exc:
            raise_observed_exception(
                type(exc),
                tx,
                args=list(exc.args),
            )

    def _check_inplace_view_on_graph_input(
        self, tx: "InstructionTranslatorBase", tensor_var: "TensorVariable", name: str
    ) -> None:
        # Check if input tensor and inplace_view op specifically
        if hasattr(torch.ops.aten, name):
            fn = getattr(torch.ops.aten, name)
            if (
                hasattr(fn, "overloads")
                and hasattr(fn, fn.overloads()[0])
                and torch.Tag.inplace_view in getattr(fn, fn.overloads()[0]).tags
                and tensor_var.graph_input_source(tx) is not None
            ):
                unimplemented(
                    gb_type="Inplace op on input tensor",
                    context="",
                    explanation=f"Attempted to trace an inplace view op on input tensor {typestr(self.value)}.",
                    hints=[
                        *graph_break_hints.SUPPORTABLE,
                        "Ensure you do not modify input tensor in place.",
                    ],
                )

    def _unimplemented_symint_only_bin_op(
        self, args: list[VariableTracker], kwargs: "dict[str, VariableTracker]"
    ) -> NoReturn:
        msg = f"""\
Calling {str(self.value)} on only torch.SymInt arguments is not yet supported.
To support this behavior, we need to allow const-propping tensors that store symint data.
For now, dynamo will explicitly graph break when it encounters user code with this behavior.
"""
        log.warning(msg)
        unimplemented(
            gb_type="Attempted to call torch in-graph function on only torch.SymInt arguments",
            context=f"fn={self.value}, args={args}, kwargs={kwargs}",
            explanation=(
                f"Attempted to call {str(self.value)} (that should be put in the FX graph) on only torch.SymInt arguments. "
                "Dynamo does not support this."
            ),
            hints=[
                *graph_break_hints.SUPPORTABLE,
            ],
        )

    def _call_nonstrict_traceable_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: "dict[str, VariableTracker]",
    ) -> VariableTracker:
        from torch._higher_order_ops.flat_apply import (
            flat_apply,
            is_valid_output,
            to_graphable,
        )

        from .builder import SourcelessBuilder

        # 1. Convert `args, kwargs` into pytree-flattened proxy forms.
        flat_args_vts, input_spec_vt = self._flatten_nonstrict_trace_inputs(
            tx, args, kwargs
        )

        # Since `_flatten_nonstrict_trace_inputs` checked with
        # `is_graphable_type`, `as_proxy` on the flat_arg VT should always work.
        proxified_flat_args = [
            flat_arg_vt.as_proxy() for flat_arg_vt in flat_args_vts.items
        ]

        # The downstream `flat_apply` call requires the input spec; however,
        # the spec not a graphable type, so we still have to reconstruct it
        # into a python object, and store it as a constant attribute on the
        # fx graph.
        input_spec = self._nonstrict_trace_input_spec(input_spec_vt)

        fn = self.value
        f_callable_proxy, input_spec_proxy = self._nonstrict_trace_callable_proxies(
            tx, fn, input_spec
        )
        all_args = (f_callable_proxy, input_spec_proxy, *proxified_flat_args)

        # 2. Create a proxy call to `flat_apply`, then fake-tensor propagate
        # the call and wrap output into a VariableTracker.

        # What's going on here? The output of the nonstrict-traced function must
        # be something we can put into the graph. This means it has to be Tuple,
        # int, str, etc or lists/tuples of those (or lists of lists of those,
        # etc). So by default we don't handle PyTree-able outputs.

        # To handle PyTree-able outputs we flatten the output to a flattened
        # list of graph types and then trace the unflattening into the graph.
        captured_spec: TreeSpec | None = None

        def flat_apply_capture(*args: Any) -> list[object]:
            nonlocal captured_spec
            out = flat_apply(*args, checked_output=False)
            # Output is handled similar to flat_apply input but reverse by
            # tree_flattening the output and trace the unflattening. Note that
            # wrapped functions must return the same pytree structure every time
            # they're called.
            flat_out, spec = to_graphable(out)
            if captured_spec is None:
                captured_spec = spec
            else:
                if captured_spec != spec:
                    raise AssertionError(
                        "Error: nonstrict-traced functions must return the same "
                        f"output shape every time. got {spec!r} vs but expected {captured_spec!r}"
                    )
            if not is_valid_output(flat_out):
                raise AssertionError(
                    "Nonstrict-traced function returned invalid output"
                )
            return flat_out

        proxy = tx.output.create_proxy(
            "call_function", flat_apply_capture, all_args, {}
        )

        # Instead of calling tree_unflatten at runtime, symbolically trace it
        # just like we did for tree_flatten on inputs. This lets Dynamo
        # capture the unflatten into the FX graph as well.

        # Build VTs representing (flat_output_list, out_spec)
        proxy_list_vt = self._wrap_nonstrict_trace_output(tx, proxy, fn)

        if captured_spec is None:
            raise AssertionError("captured_spec was not set during nonstrict trace")
        out_spec_vt = VariableTracker.build(tx, captured_spec)

        # Reuse the same pattern used above for tree_flatten: call the python
        # function through Dynamo so it symbolically interprets it.
        out_vt = SourcelessBuilder.create(tx, _pytree.tree_unflatten).call_function(
            tx, [proxy_list_vt, out_spec_vt], {}
        )

        return out_vt

    def _flatten_nonstrict_trace_inputs(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: "dict[str, VariableTracker]",
    ) -> tuple[ListVariable, VariableTracker]:
        """Returns the flat inputs and the input spec of a call of a
        nonstrict_trace-ed function, and graph breaks if an input has a type
        that cannot go into the graph."""
        from torch._dynamo.utils import _make_inlined
        from torch._higher_order_ops.flat_apply import is_graphable_type
        from torch.utils._pytree import tree_flatten

        # Rather than reconstructing `args, kwargs` into python objects and
        # then tree_flatten them, we just let Dynamo symbolically interpret
        # `tree_flatten((args, kwargs))`. This saves us from having to
        # worry about the reconstruction logic, side effects, and guards.
        args_with_states, kwargs_with_states = self._extract_nn_module_states(
            tx, args, kwargs
        )
        flat_args_vts, input_spec_vt = unpack_iterable(
            tx,
            _make_inlined(tx, tree_flatten)(
                VariableTracker.build(tx, (args_with_states, kwargs_with_states))
            ),
        )
        if not isinstance(flat_args_vts, ListVariable):
            raise AssertionError(
                f"Expected flat_args_vts to be a ListVariable, got {type(flat_args_vts)}"
            )

        # Handle the case when the input contains a non-graphable type.
        for flat_arg_vt in flat_args_vts.items:
            arg_type = flat_arg_vt.python_type()
            if not is_graphable_type(arg_type):
                type_name = flat_arg_vt.python_type().__qualname__
                unimplemented(
                    gb_type="Invalid input type for nonstrict_trace-ed function",
                    context=f"Encountered input of type <{type_name}>.",
                    explanation=(
                        "For `nonstrict_trace`-ed functions, only basic types (e.g., torch.Tensor, int, float) "
                        "or pytree containers of those are allowed as inputs. The provided argument contains "
                        "an unsupported type."
                    ),
                    hints=[
                        "Use one of the following to register the type with pytree:\n"
                        "* `torch.utils._pytree.register_constant`\n"
                        "* `torch.utils._pytree.register_dataclass`\n"
                        "* `torch.utils._pytree.register_pytree_node`",
                    ],
                )
        return flat_args_vts, input_spec_vt

    @staticmethod
    def _nonstrict_trace_input_spec(input_spec_vt: VariableTracker) -> Any:
        from .base import AsPythonConstantNotImplementedError

        try:
            return input_spec_vt.as_python_constant()
        except AsPythonConstantNotImplementedError as e:
            typ = e.vt.python_type()
            type_name = typ.__qualname__
            import torch.utils._pytree as pytree

            if pytree.is_constant_class(typ):
                unimplemented(
                    gb_type="Input marked with `pytree.register_constant` constructed in the `torch.compile` region",
                    context=f"Input={input_spec_vt}, offending type <{type_name}>.",
                    explanation=(
                        "Calling a `nonstrict_trace`-ed function with an input that contains an object "
                        f"of type <{type_name}>, which was marked with `pytree.register_constant`. However, the object "
                        "was constructed _inside_ the `torch.compile` region. This is not supported."
                    ),
                    hints=[
                        "Construct the object _outside_ the `torch.compile` region, or submit an issue to GitHub.",
                        *graph_break_hints.SUPPORTABLE,
                    ],
                    from_exc=e,
                )
            else:
                unimplemented(
                    gb_type="Invalid use of pytree_flatten with nonstrict_trace-ed function",
                    context=f"Input={input_spec_vt}, offending type <{type_name}>.",
                    explanation=(
                        "Calling a `nonstrict_trace`-ed function where one of the inputs has been registered "
                        f"with a `pytree_flatten` that places an object of type <{type_name}> into the context."
                    ),
                    hints=[
                        "Modifying the `pytree_flatten` to avoid placing the object into the context.",
                        f"Apply one of the following to <{type_name}>:\n"
                        "* `torch.utils._pytree.register_constant`\n"
                        "* `torch.utils._pytree.register_dataclass`\n"
                        "* `torch.utils._pytree.register_pytree_node`",
                        *graph_break_hints.SUPPORTABLE,
                    ],
                    from_exc=e,
                )

    @staticmethod
    def _nonstrict_trace_callable_proxies(
        tx: "InstructionTranslatorBase", fn: Any, input_spec: Any
    ) -> tuple[torch.fx.Proxy, torch.fx.Proxy]:
        """Stores `fn` and the input spec as attributes of the graph and
        returns their proxies, the first two arguments of `flat_apply`."""
        from torch._higher_order_ops.invoke_leaf_function import _LeafCallable
        from torch._subclasses.fake_tensor import fake_tensor_tls

        def patched_fn(
            *args: VariableTracker, **kwargs: VariableTracker
        ) -> VariableTracker:
            # This enables reads to global/captured tensors, and we'll just
            # treat them as constants in the graph. Note that after
            # AOTDispatcher, this logic would disappear.
            old_val = fake_tensor_tls.allow_non_fake_inputs_override
            fake_tensor_tls.allow_non_fake_inputs_override = True
            try:
                res = fn(*args, **kwargs)
            finally:  # reset even when `fn` raises
                fake_tensor_tls.allow_non_fake_inputs_override = old_val
            return res

        f_callable = _LeafCallable(patched_fn)

        f_callable_proxy = tx.output.register_static_attr_and_return_proxy(
            f"{fn.__name__}_callable", f_callable
        )
        input_spec_proxy = tx.output.register_static_attr_and_return_proxy(
            fn.__name__ + "_input_spec",
            input_spec,
        )
        f_callable_proxy.node.type = type(f_callable)
        input_spec_proxy.node.type = type(input_spec)
        return f_callable_proxy, input_spec_proxy

    @staticmethod
    def _wrap_nonstrict_trace_output(
        tx: "InstructionTranslatorBase", proxy: torch.fx.Proxy, fn: Any
    ) -> VariableTracker:
        from .builder import wrap_fx_proxy

        try:
            return wrap_fx_proxy(tx, proxy)
        except (
            # From `handle_traced_output`.
            torch._dynamo.exc.Unsupported,
            # From `flat_apply` assert on output type.
            torch._dynamo.exc.TorchRuntimeError,
            # From fake tensor eval in get_fake_value.
            torch._dynamo.exc.FakeTensorObservedException,
        ):
            unimplemented(
                gb_type="Unsupported output type for nonstrict_trace-ed function",
                context=f"Function: {fn.__name__}",
                explanation=(
                    "For `nonstrict_trace`-ed functions, only basic types (e.g., torch.Tensor, int, list)"
                    " are allowed as output. The result of this call contains an unsupported type."
                ),
                hints=[*graph_break_hints.SUPPORTABLE],
            )
            # pyrefly error: why doesn't it recognize unimplemented() as NoReturn?
            raise AssertionError("unreachable")  # noqa: B904

    def _extract_nn_module_states(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> tuple[VariableTracker, VariableTracker]:
        """
        Extract nn.Module states from arguments for leaf function invocation.

        Replaces nn.Module arguments with LeafModuleState objects containing
        the module's index (for later retrieval), parameters, and buffers.
        """
        import torch.utils._pytree as pytree
        from torch._dynamo.graph_bytecode_inputs import register_user_object
        from torch._dynamo.utils import _make_inlined
        from torch._higher_order_ops.invoke_leaf_function import (
            convert_modules_to_states,
        )

        from .nn_module import NNModuleVariable, UnspecializedNNModuleVariable

        def is_module_variable(
            var: VariableTracker,
        ) -> TypeIs[Union["NNModuleVariable", "UnspecializedNNModuleVariable"]]:
            return isinstance(var, (NNModuleVariable, UnspecializedNNModuleVariable))

        flat_args_var, tree_spec_var = unpack_iterable(
            tx,
            _make_inlined(tx, pytree.tree_flatten)(
                VariableTracker.build(tx, (args, kwargs))
            ),
        )

        module_to_index: dict[int, int] = {}
        for arg in unpack_iterable(tx, flat_args_var):
            if is_module_variable(arg):
                if arg.source is None:
                    unimplemented(
                        gb_type="leaf_function: nn.Module argument without source",
                        context=f"module type: {type(arg.value).__name__}",
                        explanation=(
                            "leaf_function received an nn.Module argument that cannot be "
                            "traced back to its origin. This typically happens when the "
                            "module is created dynamically inside the compiled region."
                        ),
                        hints=[
                            "Ensure the nn.Module is created outside the compiled function "
                            "and passed as an argument.",
                            "If the module is a class attribute, access it via self.module_name.",
                        ],
                    )
                if arg.source is None:  # make linter happy
                    raise AssertionError("Expected arg.source to be set")
                module_to_index[id(arg.value)] = register_user_object(
                    arg.value, arg.source
                )

        if not module_to_index:
            args_var = VariableTracker.build(tx, tuple(args))
            kwargs_var = VariableTracker.build(tx, kwargs)
            return args_var, kwargs_var

        module_to_index_var = VariableTracker.build(tx, module_to_index)

        result_var = _make_inlined(tx, convert_modules_to_states)(
            VariableTracker.build(tx, (args, kwargs)), module_to_index_var
        )
        return unpack_iterable(tx, result_var)  # pyrefly: ignore [bad-return]

    def _call_leaf_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        import torch.utils._pytree as pytree
        from torch._dynamo.utils import _make_inlined
        from torch._higher_order_ops.invoke_leaf_function import (
            _LeafCallable,
            invoke_leaf_function,
            make_leaf_function_wrappers,
        )

        from .builder import wrap_fx_proxy

        decorated_fn = self.value
        real_impl = decorated_fn._torchdynamo_leaf_real_fn
        fake_impl = decorated_fn._torchdynamo_leaf_fake_fn
        mutates_args = decorated_fn._torchdynamo_leaf_mutates_args

        if fake_impl is None:
            raise ValueError(
                f"leaf_function '{getattr(decorated_fn, '__name__', decorated_fn)}' "
                "requires a fake implementation. Please provide one using the @<func>.register_fake "
                "decorator. See the leaf_function docstring for details."
            )

        args_with_states, kwargs_with_states = self._extract_nn_module_states(
            tx, args, kwargs
        )

        flat_args_var, input_spec_var = unpack_iterable(
            tx,
            _make_inlined(tx, pytree.tree_flatten)(
                VariableTracker.build(tx, (args_with_states, kwargs_with_states))
            ),
        )
        flat_arg_proxies = [
            arg.as_proxy() for arg in unpack_iterable(tx, flat_args_var)
        ]
        input_spec = input_spec_var.as_python_constant()

        mutated_flat_indices = ""
        if mutates_args:
            from torch._higher_order_ops.invoke_leaf_function import (
                _resolve_mutated_flat_indices,
            )

            try:
                mutated_flat_indices = _resolve_mutated_flat_indices(
                    real_impl, mutates_args, len(flat_arg_proxies), input_spec
                )
            except ValueError as e:
                raise UserError(UserErrorType.INVALID_INPUT, str(e)) from e

        # Single-element mutable list so the wrappers can write back the output
        # TreeSpec. Read captured_out_spec[0] after the wrappers have been called.
        captured_out_spec: list[pytree.TreeSpec | None] = [None]
        wrapped_real_impl, wrapped_fake_impl = make_leaf_function_wrappers(
            real_impl, fake_impl, captured_out_spec
        )

        real_impl_callable = _LeafCallable(wrapped_real_impl)
        fake_impl_callable = _LeafCallable(wrapped_fake_impl)
        hook_fn = getattr(decorated_fn, "_torchdynamo_leaf_hook_fn", None)
        if hook_fn is not None:
            hook_fake_fn = getattr(decorated_fn, "_torchdynamo_leaf_hook_fake_fn", None)
            real_impl_callable._leaf_hook_real_fn = hook_fn  # type: ignore[attr-defined]
            real_impl_callable._leaf_hook_fake_fn = hook_fake_fn  # type: ignore[attr-defined]

        def make_callable_proxy(name: str, spec: Any) -> Any:
            proxy = tx.output.register_static_attr_and_return_proxy(name, spec)
            proxy.node.type = type(spec)
            return proxy

        real_impl_proxy = make_callable_proxy("real_fn", real_impl_callable)
        fake_impl_proxy = make_callable_proxy("fake_fn", fake_impl_callable)
        input_spec_proxy = make_callable_proxy("input_spec", input_spec)

        invoke_args = (
            real_impl_proxy,
            fake_impl_proxy,
            input_spec_proxy,
            mutated_flat_indices,
            *flat_arg_proxies,
        )
        result_proxy = tx.output.create_proxy(
            "call_function", invoke_leaf_function, invoke_args, {}
        )

        flat_output_vt = wrap_fx_proxy(tx, result_proxy)

        if captured_out_spec[0] is None:
            raise AssertionError(
                "Output spec was not captured during fake tensor propagation. "
                "This should not happen - please report a bug."
            )
        out_spec_vt = VariableTracker.build(tx, captured_out_spec[0])
        return _make_inlined(tx, _pytree.tree_unflatten)(flat_output_vt, out_spec_vt)

    def _call_ntuple(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        """inline behavior of torch.nn.modules.utils._ntuple"""
        if self.value is torch.nn.modules.utils._ntuple:
            count = args[0].as_python_constant()
        else:
            count = self.value.__closure__[0].cell_contents
        if not isinstance(count, int):
            raise AssertionError(
                f"Expected count to be an int in _ntuple, got {type(count)}"
            )
        if kwargs:
            raise AssertionError(f"_ntuple expects no kwargs, got {len(kwargs)}")

        def handle_ntuple(value: VariableTracker) -> VariableTracker:
            if vt_is_iterable(value):
                return variables.TupleVariable(unpack_iterable(tx, value))
            elif value.is_python_constant():
                # constant prop through it
                return VariableTracker.build(
                    tx,
                    torch.nn.modules.utils._ntuple(count)(value.as_python_constant()),
                )
            else:
                unimplemented(
                    gb_type="Attempted to use `torch.nn.modules.utils._ntuple` with unsupported argument type",
                    context=f"value={value}",
                    explanation="Dynamo does not support this.",
                    hints=[
                        "Change use of _ntuple with argument as constant or tensor.",
                    ],
                )

        if self.value is torch.nn.modules.utils._ntuple:
            return variables.LambdaVariable(handle_ntuple)
        else:
            return handle_ntuple(args[0])

    @classmethod
    def call_nn_parameter(
        cls,
        tx: "InstructionTranslatorBase",
        data: Any | None = None,
        requires_grad: bool = True,
    ) -> VariableTracker:
        """A call to torch.nn.Parameter() gets lifted to before the graph"""
        if tx.export:
            unimplemented(
                gb_type="Attempted to use `torch.nn.Parameter()` with export",
                context="",
                explanation="Dynamo does not support this.",
                hints=[
                    "Do not use `torch.nn.Parameter()` with export.",
                    *graph_break_hints.SUPPORTABLE,
                ],
            )

        if isinstance(requires_grad, variables.VariableTracker):
            try:
                requires_grad = requires_grad.as_python_constant()
            except NotImplementedError:
                unimplemented(
                    gb_type="non-constant `requires_grad` argument to `torch.nn.Parameter`",
                    context=f"requires_grad={requires_grad}",
                    explanation="Dynamo does not support this.",
                    hints=[
                        "Change `requires_grad` to be a bool.",
                        *graph_break_hints.USER_ERROR,
                    ],
                )

        if data is None or not data.is_tensor():
            unimplemented(
                gb_type="`torch.nn.Parameter()` with unsupported data type",
                context=f"data={data}",
                explanation="Called `torch.nn.Parameter()` with non-Tensor argument.",
                hints=[
                    "Ensure the argument to `torch.nn.Parameter()` is a `torch.Tensor`.",
                    *graph_break_hints.USER_ERROR,
                ],
            )

        # this results in cleaner graphs, but only works for inputs
        if data.source:
            return cls._nn_param_via_prefix_insert(tx, data, requires_grad)

        cls._check_nn_param_ctor_supported(data)
        return cls._nn_param_via_tracable_create_parameter(tx, data, requires_grad)

    @staticmethod
    def _check_nn_param_ctor_supported(data: Any) -> None:
        """Graph breaks if torch.nn.Parameter(data) cannot be traced into the
        graph for a `data` without a source"""
        if config.graph_break_on_nn_param_ctor:
            # Need user to manually move since we cannot
            unimplemented(
                gb_type="Attempted to use `torch.nn.Parameter()` constructor with Dynamo",
                context="",
                explanation="Dynamo does not support this",
                hints=[
                    "Try to construct `torch.nn.Parameter()` outside the compiled region.",
                    "If this is not possible, turn `graph_break_on_nn_param_ctor` off",
                    *graph_break_hints.SUPPORTABLE,
                ],
            )

        # TODO[@lucaskabela]: Remove the behavior below since it is deprecated
        if isinstance(
            data,
            TensorWithTFOverrideVariable,
        ) or is_traceable_wrapper_subclass_type(data.class_type):
            unimplemented(
                gb_type="Attempted to use torch.nn.Parameter constructor with tensor subclass",
                context=str(data),
                explanation="Dynamo does not support this.",
                hints=[
                    *graph_break_hints.SUPPORTABLE,
                ],
            )

        if not can_convert_to_tracable_parameter():
            unimplemented(
                gb_type="`torch.nn.Parameter`: cannot convert to traceable tracable",
                context="",
                explanation="convert_tracable_parameter is set to False.",
                hints=[
                    "Check usage of context manager: do_not_convert_to_tracable_parameter",
                    *graph_break_hints.DIFFICULT,
                ],
            )

    @staticmethod
    def _nn_param_via_tracable_create_parameter(
        tx: "InstructionTranslatorBase", data: Any, requires_grad: bool
    ) -> VariableTracker:
        # Alternate version if data has no .source: a placeholder parameter
        # without storage becomes a graph input, and tracable_create_parameter
        # sets it to data inside the graph
        try:
            shape = tuple(data.tp_getattro_impl(tx, "shape").as_python_constant())
            dtype = data.tp_getattro_impl(tx, "dtype").as_python_constant()
            device = data.tp_getattro_impl(tx, "device").as_python_constant()
        except NotImplementedError as e:
            unimplemented(
                gb_type="`torch.nn.Parameter` with non-constant Tensor attributes",
                context=f"data={data}",
                explanation="Dynamo does not support this.",
                hints=[
                    "Ensure the Tensor argument's shape, dtype, and device are correct.",
                    *graph_break_hints.USER_ERROR,
                ],
                from_exc=e,
            )

        placeholder = tx.output.synthetic_graph_input(
            new_parameter_placeholder,
            (shape, dtype, device, requires_grad),
        )
        if data.requires_grad:
            data = data.call_method(tx, "detach", [], {})

        from .builder import wrap_fx_proxy

        result = wrap_fx_proxy(
            tx,
            tx.output.create_proxy(
                "call_function",
                tracable_create_parameter,
                (data.as_proxy(), placeholder.as_proxy()),
                {},
            ),
            # In reconstruct() we should use the original parameter. The one
            # returned by the graph will be an alias.
            source=placeholder.source,
        )
        if not result.is_tensor():
            raise AssertionError(
                "Expected result of traceable_create_parameter to be a tensor"
            )
        result.class_type = torch.nn.Parameter  # type: ignore[union-attr]

        # TODO(jansel/bdhirsh) - There is some issue with
        # tracable_create_parameter. It does not seem to use the right
        # grad_enabled. Since this is parameter, we can just override the
        # has_grad_fn field to False to workaround the issue.
        result.has_grad_fn = False  # type: ignore[union-attr]

        # Register this parameter as a leaf tensor for backward() auto-detection.
        # When backward() is called without inputs, we need to find all leaf tensors,
        # including those created in-graph like nn.Parameter.
        tx.output.leaf_var_creation_order.append(result)

        # TODO(jansel): if the new param falls out of scope, currently it won't get freed until
        # the end of the graph.  We should fix this.
        return result

    @staticmethod
    def _nn_param_via_prefix_insert(
        tx: "InstructionTranslatorBase", data: Any, requires_grad: bool
    ) -> VariableTracker:
        # Alternate version if we have a .source
        varname = tx.output.new_var()

        # construct the nn.Parameter before the graph save it to varname
        if tx.output.root_tx is None:
            raise AssertionError("Expected tx.output.root_tx to be set")
        cg = PyCodegen(tx.output.root_tx)
        cg.add_push_null(lambda: cg.load_import_from("torch.nn", "Parameter"))
        cg(data.source)
        cg(VariableTracker.build(tx, requires_grad))
        cg.call_function(2, False)
        cg.store(varname)
        tx.output.pregraph_bytecode.extend(cg.get_instructions())

        data_node = data.as_proxy().node
        if data_node.op not in ("placeholder", "get_attr"):
            unimplemented(
                gb_type="Unexpected type of data placeholder op for parameter construction",
                context=f"data_node.op={data_node.op}",
                explanation="Data node op should be placeholder or get_attr.",
                hints=[
                    *graph_break_hints.DIFFICULT,
                ],
            )

        # add the newly constructed nn.Parameter as a graph input
        backing_source = (
            data.source.backing_source
            if isinstance(data.source, SyntheticLocalSource)
            else data.source
        )
        source = SyntheticLocalSource(varname, backing_source=backing_source)
        example_value = torch.nn.Parameter(
            tx.output.example_value_from_input_node(data.as_proxy().node),
            requires_grad=requires_grad,
        )
        result = VariableTracker.build(tx, example_value, source)
        # Realize the VT because we will delete the guards on it in the next line.
        result = result.realize()
        # No need to guard on this since we already guarded on `data`.
        # These guards would fail since varname doesn't exist until after the function starts
        TracingContext.get().guards_context.dynamo_guards.remove_guards_with_source(
            source
        )
        return result

    def call_tensor_method(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        return args[0].call_method(tx, self.get_function().__name__, args[1:], kwargs)

    def is_tensor_method(self) -> bool:
        from ..trace_rules import get_tensor_method

        return (
            inspect.ismethoddescriptor(self.get_function())
            and hasattr(self.get_function(), "__objclass__")
            # pyrefly: ignore[missing-attribute]
            and self.get_function().__objclass__ == torch._C.TensorBase
        ) or self.get_function() in get_tensor_method()

    def torch_function_override_enabled(
        self,
        tx: "InstructionTranslatorBase",
        args: Iterable[Any],
        kwargs: dict[str, Any],
    ) -> bool:
        return (
            self.get_function() in get_overridable_functions()
            or isinstance(
                self.get_function(),
                (torch._ops.OpOverload, torch._ops.OpOverloadPacket),
            )
        ) and can_dispatch_torch_function(tx, args, kwargs)


class DispatchKeySetVariable(BaseTorchVariable):
    """represents torch.DispatchKeySet"""

    @staticmethod
    def create(value: DispatchKeySet, **kwargs: Any) -> "DispatchKeySetVariable":
        return DispatchKeySetVariable(value, **kwargs)

    @classmethod
    def create_with_source(
        cls, value: DispatchKeySet, source: Source
    ) -> "DispatchKeySetVariable":
        install_guard(source.make_guard(GuardBuilder.DISPATCH_KEY_SET_MATCH))
        return cls(value, source=source)

    def has(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        if not check_unspec_or_constant_args(args, kwargs):
            return None
        return VariableTracker.build(
            tx,
            self.value.has(
                *[x.as_python_constant() for x in args],
                **{k: v.as_python_constant() for k, v in kwargs.items()},
            ),
        )

    def highestPriorityTypeId(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        return VariableTracker.build(tx, self.value.highestPriorityTypeId())

    tp_methods = {
        "has": Method(has),
        "highestPriorityTypeId": Method(highestPriorityTypeId),
    }


class FuncTorchInterpreterVariable(BaseTorchVariable):
    """represents torch._functorch.pyfunctorch.FuncTorchInterpreter"""

    @classmethod
    def create_with_source(
        cls, value: Any, source: Source
    ) -> "FuncTorchInterpreterVariable":
        install_guard(source.make_guard(GuardBuilder.ID_MATCH))
        return cls(value, source=source)

    def key(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        return VariableTracker.build(tx, self.value.key())

    def process(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        return tx.inline_user_function_return(
            VariableTracker.build(tx, self.value.process.__func__),
            [self] + args,
            kwargs,
        )

    def level(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        return VariableTracker.build(tx, self.value.level())

    def batch_size(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        return VariableTracker.build(tx, self.value.batch_size())

    def randomness(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        return VariableTracker.build(tx, self.value.randomness())

    def lower(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # Python method, so Method cannot derive METH_NOARGS from ml_flags.
        no_positional(tx, "lower", args)
        no_keywords(tx, "lower", kwargs)
        return variables.TemporarilyPopInterpreterStackCtxManagerVariable.create(
            tx, None
        )

    tp_methods = {
        "key": Method(key),
        "process": Method(process),
        "level": Method(level),
        "batch_size": Method(batch_size),
        "randomness": Method(randomness),
        "lower": Method(lower),
    }
