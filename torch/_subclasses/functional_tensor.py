from __future__ import annotations

import contextlib
import functools
import warnings
import weakref
from abc import ABC, abstractmethod
from contextlib import AbstractContextManager
from typing import Any, cast, Self, TYPE_CHECKING, TypeAlias


if TYPE_CHECKING:
    import builtins
    from collections.abc import Callable, Generator, Mapping, Sequence
    from types import TracebackType

    from torch._functorch.pyfunctorch import FunctionalizeInterpreter

import torch
import torch.fx.traceback as fx_traceback
import torch.utils._pytree as pytree
from torch._C import _functionalization_reapply_views_tls as _reapply_views
from torch._ops import _get_dispatch_mode_pre_dispatch, OpOverload, TorchBindOpOverload
from torch._subclasses.meta_utils import is_sparse_any, is_sparse_compressed
from torch.utils._python_dispatch import (
    _detect_infra_mode,
    _disable_infra_mode,
    autograd_would_have_decomposed,
    return_and_correct_aliasing,
    TorchDispatchMode,
)


if TYPE_CHECKING:
    _SkippedDecomp: TypeAlias = tuple[OpOverload, tuple[Callable[..., Any], ...]]


not_implemented_log = torch._logging.getArtifactLogger(__name__, "not_implemented")


def _has_unrecognized_tensor_types(types: Sequence[type]) -> bool:
    unrecognized_types = [
        t
        for t in types
        if t not in (torch.Tensor, torch._subclasses.FakeTensor, FunctionalTensor)
    ]
    if unrecognized_types:
        not_implemented_log.debug(
            "FunctionalTensor unrecognized subclass(es): %s", unrecognized_types
        )
    return bool(unrecognized_types)


@functools.lru_cache(maxsize=512)
def _can_decompose_fast(
    func: OpOverload, export: bool, pre_dispatch: bool
) -> bool | None:
    """Fast path for _can_decompose that depends only on (func, export, pre_dispatch).

    Returns True/False for a definitive answer, or None to fall through
    to the slow path (autograd_would_have_decomposed).
    """
    if export and func is torch.ops.aten.dropout.default:
        return False

    from torch._decomp import _should_decompose_because_unsafe_op

    if _should_decompose_because_unsafe_op(func):
        return True

    alias_info_present = any(arg.alias_info for arg in func._schema.arguments)
    if alias_info_present or func._schema.is_mutable:
        return True

    if export:
        if pre_dispatch:
            if func.namespace not in ("aten", "prim") and func._can_decompose():
                warnings.warn(
                    f"At pre-dispatch tracing, we assume that any custom op marked with "
                    f"CompositeImplicitAutograd and have functional schema are safe to not decompose. "
                    f"Found {func} to be one such op.",
                    stacklevel=3,
                )
            return False
        return True

    return None


# Note [Python decompositions under FunctionalTensorMode]
#
# Custom Python decompositions run underneath FunctionalTensorMode (i.e. above
# C++ functionalization) so any in-place or view mutations they emit are
# functionalized rather than leaking into the traced graph. Built-in core ATen,
# RNG, Inductor, flex_gemm, and export CIA decompositions remain on the proxy
# path (below FunctionalTensorMode) to preserve prims lowering, Inductor
# provenance, and export alias/core-ATen invariants.
#
# Classification:
# - Built-in proxy-only decomposition callables are registered by object ID in
#   `_PROXY_ONLY_DECOMP_IDS` (with `weakref.finalize` cleanup so ephemeral
#   wrappers like per-table CIA or flex_gemm partials cannot leak or collide on
#   address reuse). Unmodified ATen CompositeImplicitAutograd Python kernels in
#   `op.py_kernels[CompositeImplicitAutograd]` are also treated as proxy-only
#   without mutating the shared kernel object.
# - Matching is by exact callable identity: user wrappers created with
#   `functools.wraps` or `functools.partial` around a built-in decomposition are
#   NOT treated as proxy-only so any mutations they add are functionalized.
#
# Cross-mode protocol (FunctionalTensorMode <-> ProxyTorchDispatchMode):
# - Table priority is unified in `FunctionalTensorMode._iter_custom_decomps`:
#   explicit `FunctionalTensorMode.decomposition_table` (T1) first, then active
#   `ProxyTorchDispatchMode.decomposition_table` (T2). Metadata ops and mutable
#   ops are never decomposed directly above functionalization.
# - Mutable ops (e.g. `add_`, `index_put_`) and ops emitted during C++
#   functionalization (functional overloads, view replay, `*_scatter`) reach the
#   lower layer during C++ functionalization redispatch. While redispatching:
#   * With a `ProxyTorchDispatchMode`, `FunctionalTensorMode` enters
#     `proxy_mode._functional_redispatch(self, skipped_decomp)` (setting
#     `_active_functional_mode` and `_skipped_decomp`). When `proxy_call` invokes
#     `maybe_handle_decomp` (`get_proxy_mode() is not proxy_mode`), custom
#     candidates from `_iter_custom_decomps` execute via
#     `_run_decomp_under_functional_mode` (re-entering `proxy_mode` outside
#     `dispatch_functionalize(..., functional_mode)` to preserve PreDispatch LIFO
#     order), and remaining proxy-only entries fall through to the proxy path.
#   * Without a `ProxyTorchDispatchMode` (e.g. AOTAutograd metadata analysis or
#     standalone `dispatch_functionalize`), `FunctionalTensorMode` enters
#     `_FunctionalRedispatchDecompMode(self, skipped_decomp)` (with
#     `ignore_compile_internals() == True`).
# - When a custom decomp declines (`NotImplemented` or `CompilerBisector`),
#   `_skipped_decomp = (op, (declined_fns...))` prevents double execution during
#   the immediate redispatch while still letting a distinct T2/proxy-only entry
#   run. Pending input syncs run before activating `_skipped_decomp` so sync ops
#   cannot consume the one-shot skip.
# - Functional redispatch uses `dispatch_functionalize(...,
#   propagate_input_mutations=False)` because only non-mutable functional ops are
#   routed there; propagating mutations onto unwrapped inner tensors would bypass
#   the outer `FunctionalTensorMode` and emit unfunctionalized `copy_` ops.
# - Aliasing prims (`prims.*` with `is_view` or `is_mutable` and `impl_aten`,
#   e.g. `prims.broadcast_in_dim`, `split_dim`, `squeeze`, `transpose`,
#   `view_of`, `copy_to`, `resize`) have no Functionalize or CIA kernel; when
#   emitted by a custom decomposition, `FunctionalTensorMode` lowers them via
#   `impl_aten` with decompositions temporarily disabled so view/mutation
#   tracking stays sound without risking recursion.

_PROXY_ONLY_DECOMP_IDS: set[int] = set()


def _mark_proxy_only_decomp(decomp_fn: Callable[..., Any]) -> Callable[..., Any]:
    fn_id = id(decomp_fn)
    if fn_id not in _PROXY_ONLY_DECOMP_IDS:
        _PROXY_ONLY_DECOMP_IDS.add(fn_id)
        weakref.finalize(decomp_fn, _PROXY_ONLY_DECOMP_IDS.discard, fn_id)
    return decomp_fn


def _mark_proxy_only_decomp_table(
    table: Mapping[Any, Callable[..., Any]],
) -> None:
    for decomp_fn in table.values():
        _mark_proxy_only_decomp(decomp_fn)


def _is_proxy_only_decomp(op: Any, decomp_fn: Callable[..., Any]) -> bool:
    """Return True if ``decomp_fn`` is a registered built-in proxy-only
    decomposition rather than a user-provided custom decomposition.

    See Note [Python decompositions under FunctionalTensorMode].
    """
    if id(decomp_fn) in _PROXY_ONLY_DECOMP_IDS:
        return True
    return (
        isinstance(op, OpOverload)
        and op.namespace == "aten"
        and op.py_kernels.get(torch._C.DispatchKey.CompositeImplicitAutograd)
        is decomp_fn
    )


def _has_custom_decompositions(
    table: Mapping[OpOverload, Callable[..., Any]],
) -> bool:
    if type(table) is dict:
        return bool(table) and any(
            not _is_proxy_only_decomp(op, fn) for op, fn in table.items()
        )
    # Inspect CustomDecompTable's backing dict directly so reading this helper
    # does not trigger lazy _materialize_if_needed(). An unmaterialized table
    # may still gain custom non-ATen Python CIA decompositions on materialize().
    from torch.export.decomp_utils import CustomDecompTable

    if isinstance(table, CustomDecompTable):
        return not table.has_materialized or any(
            not _is_proxy_only_decomp(op, fn) for op, fn in table.decomp_table.items()
        )
    return any(not _is_proxy_only_decomp(op, fn) for op, fn in table.items())


class _FunctionalRedispatchDecompMode(TorchDispatchMode):
    """Lightweight mode active during C++ functionalization redispatch when no
    ProxyTorchDispatchMode is present (e.g. AOTAutograd metadata analysis or
    standalone dispatch_functionalize).

    See Note [Python decompositions under FunctionalTensorMode].
    """

    def __init__(
        self,
        functional_mode: FunctionalTensorMode,
        skipped_decomp: _SkippedDecomp | None = None,
    ) -> None:
        super().__init__()
        self.functional_mode = functional_mode
        self.skipped_decomp = skipped_decomp

    @classmethod
    def ignore_compile_internals(cls) -> bool:
        return True

    def __torch_dispatch__(
        self,
        func: OpOverload,
        types: Sequence[type],
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        if kwargs is None:
            kwargs = {}
        skipped = self.skipped_decomp
        if skipped is not None and skipped[0] is func:
            self.skipped_decomp = None
        else:
            skipped = None

        for _table, decomp_fn in self.functional_mode._iter_custom_decomps(
            func, proxy_mode=None, skipped_decomp=skipped
        ):
            self.functional_mode._decomposition_layers += 1
            try:
                out = dispatch_functionalize(decomp_fn, self.functional_mode)(
                    *args, **kwargs
                )
            finally:
                self.functional_mode._decomposition_layers -= 1
            if out is not NotImplemented:
                return out
        return func(*args, **kwargs)


def _assert_functionalize_not_active(msg: str) -> None:
    is_included = torch._C._dispatch_tls_is_dispatch_key_included(
        torch._C.DispatchKey.Functionalize
    )
    is_excluded = torch._C._dispatch_tls_is_dispatch_key_excluded(
        torch._C.DispatchKey.Functionalize
    )
    if not is_excluded and is_included:
        raise AssertionError(msg)


# NOTE Some special handling for tensor conversion during export is needed.
# Normally, when tracing through the model with tensor.to(), the maybe-aliasing
# relationship between input and output tensors will be baked into the graph.
# For example, if we got a tensor with device cpu and call tensor.to("cpu"),
# it will become a no-op in the graph. For a whole graph capture, this is not
# sound so we need to do something different. Instead, in export we will try to
# preserve the tensor conversion by forcing a non-semantic-breaking aten::_to_copy
# operator to be traced in the graph, and subsequently banning mutations on all
# such converted tensors.
# In addition to patching .to() method call in functionalization, we will have to
# patch other similar methods like float() and cpu(), because they intentionally
# don't fall back to .to() methods, but have the same behavior as .to() according to
# pytorch document. https://pytorch.org/docs/stable/generated/torch.Tensor.float.html
# thus we simply force them to go through .to() call.
def _conversion_method_template(**extra_kwargs: Any) -> Callable[..., Any]:
    def _(self: FunctionalTensor, *args: Any, **kwargs: Any) -> Any:
        return self.to(*args, **{**kwargs, **extra_kwargs})

    return _


class FunctionalTensor(torch.Tensor):
    """
    Functional tensors represent tensors that will remove mutations
    from a program. If you perform a mutable operation on a functional tensor,
    it will re-dispatch to the functional variant of that operation.

    Historically, functionalization is implemented in C++ in the dispatcher.
    This class is a lightweight python shim around the C++ functionalization logic.

    FunctionalTensor is required to be used with a corresponding
    FunctionalTensorMode active, because it relies
    on using the mode for dispatch (which can properly handle factory functions).
    """

    elem: torch.Tensor
    # Indicates to our torch_dispatch dispatching infra that
    # this is an "infra" mode with lower dispatching precedence.
    _mode_key = torch._C._TorchDispatchModeKey.FUNCTIONAL

    # Note: The reason we add these extra keys to our FunctionalTensor subclass
    # is to mirror the behavior of C++ functionalization (we can choose to change this
    # later, as long as it doesn't break anything).
    # FunctionalTensorWrapper copies **all** dispatch keys from the inner tensor
    # to the wrapper, excluding functorch and python dispatch keys.
    # Here I'm trying to reuse the keyset the functorch wrapper subclasses copy,
    # except that they don't include ZeroTensor so I'm manually adding it in.
    _extra_dispatch_keys = torch._C._additional_keys_to_prop_for_wrapper_tensors.add(
        torch._C.DispatchKey.ZeroTensor
    )

    # These are all aten ops that correspond to metadata queries.
    # We want FunctionalTensor to be able to handle them directly.
    metadata_fns = frozenset(
        {
            torch.ops.aten.is_contiguous.default,
            torch.ops.aten.is_contiguous.memory_format,
            torch.ops.aten.is_strides_like_format.default,
            torch.ops.aten.is_non_overlapping_and_dense.default,
            torch.ops.aten.size.default,
            torch.ops.aten.sym_size.default,
            torch.ops.aten.stride.default,
            torch.ops.aten.sym_stride.default,
            torch.ops.aten.storage_offset.default,
            torch.ops.aten.sym_storage_offset.default,
            torch.ops.aten.numel.default,
            torch.ops.aten.sym_numel.default,
            torch.ops.aten.dim.default,
            torch.ops.prim.device.default,
            torch.ops.prim.layout.default,
        }
    )

    # Used by auto_functionalize to determine base of tensors during inference mode.
    _inference_mode_base: FunctionalTensor | None = None

    def __new__(cls, elem: torch.Tensor, mode: FunctionalTensorMode) -> Self:
        if not torch._is_functional_tensor(elem):
            raise AssertionError("elem must be a functional tensor")

        # In general, we'd like our functional tensor subclass to only be in charge of functionalization,
        # and defer to the inner subclass for all other functionality.
        # Example: If our inner tensor is a ZeroTensor, we would want to defer running the ZeroTensor fallback
        # until after we redispatch to our inner ZeroTensor.
        # However, there are a few keys that we need to mirror between the inner and outer tensors.
        #   Conjugate
        #   Negative
        # Why? These keys are used to test metadata queries, like `.is_conj()` and `.is_neg()`.
        # We **need** calls to is_conj() to return the same thing on the outer and inner tensors,
        # Because user code / framework code that branches like so needs to do the same thing
        # when it sees the outer FunctionalTensor:
        #     if (x.is_conj()) {
        #         return at::view_as_real(x.resolve_conj());
        #     } else {
        #         return at::view_as_real(x);
        #     }
        extra_dispatch_keys = (
            FunctionalTensor._extra_dispatch_keys & torch._C._dispatch_keys(elem)
        )

        # Hand over the storage size instead of letting _make_wrapper_subclass
        # recompute it: computeStorageNbytes walks the dimensions doing symbolic
        # arithmetic, and elem already knows the answer. The storage exists only
        # to track aliasing, and mirroring elem's is the faithful value. On a 4d
        # symbolic tensor this takes the call from 144us to 21us.
        storage_size = None if is_sparse_any(elem) else elem.untyped_storage().size()

        out = torch.Tensor._make_wrapper_subclass(
            # TODO: right now, _make_wrapper_subclass's dynamic shape interaction is not great.
            # Calling the overload that has kwargs causes us to go down the first overload path,
            # which will **always** specialize sizes.
            # We should probably eventually fix this so that the first overload can just handle dynamic shapes.
            cls,
            elem.shape,  # sizes
            elem.stride() if not is_sparse_any(elem) else None,  # strides
            (
                elem.storage_offset() if not is_sparse_any(elem) else None
            ),  # storage_offset
            None,  # memory_format
            elem.dtype,  # dtype
            elem.layout,  # layout
            elem.device,  # device
            False,  # pin_memory
            elem.requires_grad,  # requires_grad
            None,  # dispatch_sizes_strides_policy
            False,  # dispatch_device
            is_sparse_compressed(elem),  # dispatch_layout
            extra_dispatch_keys,  # _extra_dispatch_keys
            storage_size,  # storage_size
        )
        torch._C._set_throw_on_mutable_data_ptr(out)
        out.elem = elem

        if (
            torch._export.config.enable_auto_functionalized_v2_for_export
            and torch.is_inference_mode_enabled()
            and torch._inductor.config.enable_auto_functionalized_v2
        ):
            storage = out.elem.untyped_storage()
            if out.is_base_tensor():
                out._inference_mode_base = None
                # This assumes that the FunctionalTensor.elem does not change its storage after this point.
                # Otherwise this would be invalid.
                mode._storage_to_base[storage] = out
            else:
                out._inference_mode_base = mode._storage_to_base.get(storage)
                if out._inference_mode_base is None:
                    mode._storage_to_base[storage] = out
        return out

    def __torch_dispatch__(  # type: ignore[override]
        self,
        func: OpOverload,
        types: Sequence[type],
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        if _has_unrecognized_tensor_types(types):
            return NotImplemented

        if kwargs is None:
            kwargs = {}
        # FunctionalTensor needs to plumb all metadata requests to the inner tensor.
        # In theory we don't have to do this - but if we want to service metadata requests here,
        # we need to carefully make sure all metadata is accurate (including metadata mutations)
        if func in FunctionalTensor.metadata_fns:
            # All metadata accesses should be plumbed to the inner tensor, that way we don't have to worry
            # about the problem of keeping metadata in sync between the wrapper and inner tensor.
            # This also alleviates us from having to manually handle metadata mutations on the wrapper.
            if len(kwargs) != 0:
                raise AssertionError("kwargs must be empty for metadata functions")
            if func in [
                torch.ops.aten.is_strides_like_format.default,
                torch.ops.aten.is_contiguous.memory_format,
            ]:
                if len(args) != 2 or not isinstance(args[0], FunctionalTensor):
                    raise AssertionError("Expected 2 args with FunctionalTensor first")
                return func(torch._from_functional_tensor(args[0].elem), args[1])
            if len(args) != 1 or not isinstance(args[0], FunctionalTensor):
                raise AssertionError("Expected 1 arg with FunctionalTensor")

            return func(torch._from_functional_tensor(args[0].elem))
        if func is torch.ops.aten.detach.default:
            # detach can reach this dispatch when no FunctionalTensorMode is active
            # (e.g. snapshot_fake under ProxyTorchDispatchMode). Returning self is safe:
            # autograd has already run above this layer, so detach has no effect here,
            # and we must avoid falling through to the "on its own" RuntimeError below.
            if len(args) == 1 and isinstance(args[0], FunctionalTensor):
                return args[0]
        # Originally I tried to implement my subclass without giving it a torch_dispatch, but I gave up:
        # - _make_wrapper_subclass requires a __torch_dispatch__
        # - If we want to use _make_subclass(), we have a problem: the subclass will share a TensorImpl with the inner tensor,
        #   which is of type FunctionalTensorWrapper! We explicitly do not want our wrapper to be a FunctionalTensorWrapper.
        # - If we use the default tensor.__new__(), we have another problem: it returns inner_tensor.alias(),
        #   which causes every subclass created above autograd to have autograd view metadata
        #   (in addition to also being a FunctionalTensorWrapper).
        raise RuntimeError(
            "Attempting to use FunctionalTensor on its own. Instead, please use it with a corresponding FunctionalTensorMode()"
        )

    def __repr__(self, *, tensor_contents: object | None = None) -> str:
        return f"FunctionalTensor({repr(self.elem)})"

    @staticmethod
    def to_functional(x: torch.Tensor) -> FunctionalTensor:
        # We will do the wrapping for the user.

        if torch._is_functional_tensor(x):
            raise AssertionError("x must not already be a functional tensor")
        # The only autograd metadata we care about on the FunctionalTensor is:
        # - requires_grad (so autograd runs)
        # - is_leaf (so that mutations on graph inputs that are not leaves are allowed by the autograd engine)
        #   this is handled by FunctionalTensor.to_functional
        x_functional = torch._to_functional_tensor(x)
        # Technically the FunctionalTensormode here is unnecessary,
        # but it avoids spurious NotImplemented logs during `ProxyTorchDispatchMode` tracing.
        # _mirror_autograd_meta_to queries tensor sizes,
        # and otherwise the sym_size() call will go to the proxy mode before hitting
        # FunctionalTensor.__torch_dispatch__

        functional_mode = _detect_infra_mode(torch._C._TorchDispatchModeKey.FUNCTIONAL)
        if functional_mode is None:
            raise AssertionError("functional_mode must not be None")

        with functional_mode:
            torch._mirror_autograd_meta_to(x, x_functional)  # type: ignore[attr-defined]
            out = FunctionalTensor(x_functional, functional_mode)
            torch._mirror_autograd_meta_to(x_functional, out)  # type: ignore[attr-defined]
        return out

    def from_functional(self) -> torch.Tensor:
        torch._sync(self)
        return torch._from_functional_tensor(self.elem)

    def is_base_tensor(self) -> bool:
        return torch._is_functional_tensor_base(self.elem)

    def replace_(self, output: torch.Tensor) -> None:
        torch._functionalize_replace(self.elem, output)

    def commit_update(self) -> None:
        torch._functionalize_commit_update(self.elem)

    def sync(self) -> None:
        torch._functionalize_sync(self.elem)

    def mark_mutation_hidden_from_autograd(self) -> None:
        torch._functionalize_mark_mutation_hidden_from_autograd(self.elem)

    def tolist(self) -> Any:
        if self.elem.dim() == 0:
            return self.elem.item()
        elif self.elem.dim() == 1:
            return [elem.item() for elem in self.elem]
        else:
            return [elem.tolist() for elem in self.elem]

    def to(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        functional_mode = _detect_infra_mode(torch._C._TorchDispatchModeKey.FUNCTIONAL)
        if (
            functional_mode is not None
            and functional_mode.export
            and functional_mode._decomposition_layers == 0
        ):
            torch.ops.aten._assert_tensor_metadata(
                self,
                dtype=self.dtype,
                device=self.device,
                layout=self.layout,
            )
        return super().to(*args, **kwargs)

    # pyrefly: ignore[bad-override]
    def cuda(
        self, device: torch.device | int | str | None = None, *args: Any, **kwargs: Any
    ) -> torch.Tensor:
        device = device or torch.cuda.current_device()
        if len(args) > 0:
            return self.to(device, *args, **kwargs)
        else:
            return self.to(device=device, **kwargs)

    char = _conversion_method_template(dtype=torch.int8)
    cpu = _conversion_method_template(device=torch.device("cpu"))
    bfloat16 = _conversion_method_template(dtype=torch.bfloat16)
    byte = _conversion_method_template(dtype=torch.uint8)
    double = _conversion_method_template(dtype=torch.float64)
    float = _conversion_method_template(dtype=torch.float32)
    bool = _conversion_method_template(dtype=torch.bool)
    half = _conversion_method_template(dtype=torch.float16)
    int = _conversion_method_template(dtype=torch.int32)
    long = _conversion_method_template(dtype=torch.int64)

    # TODO(sparse-team): fixes #133174 but can we do without the relay?
    def to_dense(
        self,
        dtype: torch.dtype | None = None,
        *,
        masked_grad: builtins.bool | None = None,
    ) -> torch.Tensor:
        if self.layout == torch.strided:
            return self.to(dtype=dtype) if dtype is not None else self

        inner = torch._from_functional_tensor(self.elem)
        if not torch._subclasses.fake_tensor.is_fake_tensor(inner):
            out = self.elem.to_dense(dtype=dtype, masked_grad=masked_grad)
            if isinstance(out, torch.Tensor) and torch._is_functional_tensor(out):
                functional_mode = _detect_infra_mode(
                    torch._C._TorchDispatchModeKey.FUNCTIONAL
                )
                if functional_mode is None:
                    raise AssertionError("functional_mode must not be None")
                with functional_mode:
                    return FunctionalTensor(out, functional_mode)
            return out

        return torch.ops.aten.to_dense.default(
            self, dtype=dtype, masked_grad=masked_grad
        )

    @property
    # pyrefly: ignore[bad-override]
    def is_mkldnn(self) -> builtins.bool:
        return torch._from_functional_tensor(self.elem).is_mkldnn

    @property
    # pyrefly: ignore[bad-override]
    def layout(self) -> torch.layout:
        return torch._from_functional_tensor(self.elem).layout

    def __bool__(self) -> builtins.bool:
        return bool(self.item())


class FunctionalTensorMode(TorchDispatchMode):
    def __init__(
        self,
        pre_dispatch: bool = False,
        export: bool = False,
        _allow_token_discovery: bool = False,
        _keep_input_mutations: bool = True,
        *,
        decomposition_table: Mapping[OpOverload, Callable[..., Any]] | None = None,
    ) -> None:
        """
        Args:
            pre_dispatch: Whether to run at the PreDispatch dispatch key.
            export: Whether tracing for ``torch.export``.
            _allow_token_discovery: Whether side-effectful ops may discover new tokens.
            _keep_input_mutations: Whether ``invoke_subgraph`` keeps input mutations.
            decomposition_table: Optional mapping of ``OpOverload`` to Python
                decompositions to run underneath functionalization. When ``None``
                (default) or ``{}``, this mode has no table of its own and still
                runs custom decompositions from any active
                ``ProxyTorchDispatchMode``'s table. When a non-empty mapping is
                provided, this mode checks its own table first (for both direct
                calls and functional ops emitted by functionalization) before
                falling back to any active ``ProxyTorchDispatchMode``'s table
                when an op is absent or returns ``NotImplemented``. Mutating a
                passed mapping in-place after construction is not tracked;
                assign ``mode.decomposition_table = ...`` or use
                :meth:`enable_decompositions` instead.
        """
        super().__init__()
        self.export = export
        self.is_on_stack = False
        self.enter_stack = []
        # Indicates to our torch_dispatch dispatching infra that
        # this is an "infra" mode with lower dispatching precedence.
        self._mode_key = torch._C._TorchDispatchModeKey.FUNCTIONAL
        self.pre_dispatch = pre_dispatch
        # This will be turned off later for pre-dispatch functionalization
        self._dispatch_key = torch._C.DispatchKey.PreDispatch if pre_dispatch else None  # type: ignore[attr-defined]
        # Map of effect type (ex. _EffectType.ORDERED) to a token. The tokens help keep
        # track of the ordering between side effectful operations.
        self._tokens: dict[Any, torch.Tensor] = {}

        # Filled after forward tracing.
        self._tokens_forward_output: dict[Any, torch.Tensor] = {}

        # Functionalization runs twice in AOTAutograd, once in
        # `run_functionalized_fw_and_collect_metadata` to collect metadata to
        # see which tensors need to be functionalized and discover how many
        # tokens we need, and another time in `make_fx` which does the actual
        # tracing to replace ops with their functional variants and handling
        # side-effectful ops. In the second stage there should be no token
        # discovery. This flag distinguishes between the two stages.
        self._allow_token_discovery = _allow_token_discovery
        # Controls whether invoke_subgraph keeps input mutations in its graph.
        self._keep_input_mutations = _keep_input_mutations
        self._decomposition_table: Mapping[OpOverload, Callable[..., Any]] = (
            {} if decomposition_table is None else decomposition_table
        )
        # Lazily computed cache for `_has_custom_decompositions(self._decomposition_table)`.
        self._has_custom_decomps_cache: bool | None = (
            False
            if type(self._decomposition_table) is dict and not self._decomposition_table
            else None
        )
        # Stack of (decomposition_table, _has_custom_decomps_cache) pairs for
        # nested enable_decompositions() calls so exit does not rescan tables.
        self._decomposition_table_stack: list[
            tuple[Mapping[OpOverload, Callable[..., Any]], bool | None]
        ] = []
        # Depth of Python decompositions currently running under this mode.
        self._decomposition_layers = 0

        self._storage_to_base: weakref.WeakKeyDictionary[
            torch.storage.UntypedStorage, FunctionalTensor | None
        ] = weakref.WeakKeyDictionary()

    @property
    def decomposition_table(self) -> Mapping[OpOverload, Callable[..., Any]]:
        return self._decomposition_table

    @decomposition_table.setter
    def decomposition_table(
        self, table: Mapping[OpOverload, Callable[..., Any]]
    ) -> None:
        self._decomposition_table = table
        self._has_custom_decomps_cache = (
            False if type(table) is dict and not table else None
        )

    @property
    def _has_custom_decomps(self) -> bool:
        cached = self._has_custom_decomps_cache
        if cached is None:
            cached = _has_custom_decompositions(self._decomposition_table)
            self._has_custom_decomps_cache = cached
        return cached

    # No-op if FunctionalTensorMode is already in use
    def __enter__(self) -> Self:
        def _get_prev_mode() -> FunctionalTensorMode | None:
            if self._dispatch_key == torch._C.DispatchKey.PreDispatch:
                return _get_dispatch_mode_pre_dispatch(
                    torch._C._TorchDispatchModeKey.FUNCTIONAL
                )
            return cast(
                "FunctionalTensorMode | None",
                torch._C._get_dispatch_mode(torch._C._TorchDispatchModeKey.FUNCTIONAL),
            )

        if _get_prev_mode() is None:
            self.enter_stack.append(True)
            return super().__enter__()
        else:
            self.enter_stack.append(False)
            return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        is_on_stack = self.enter_stack.pop()
        if is_on_stack:
            super().__exit__(exc_type, exc_val, exc_tb)

    @contextlib.contextmanager
    def enable_decompositions(
        self,
        decomposition_table: Mapping[OpOverload, Callable[..., Any]] | None,
    ) -> Generator[Mapping[OpOverload, Callable[..., Any]], None, None]:
        """Temporarily override this mode's own decomposition table.

        Passing ``None`` sets this mode's own table to ``{}`` (matching
        ``ProxyTorchDispatchMode.enable_decompositions``). Any active
        ``ProxyTorchDispatchMode``'s table still applies as fallback; use
        ``torch.fx.experimental.proxy_tensor.decompose(None)`` to disable both.
        """
        table: Mapping[OpOverload, Callable[..., Any]] = (
            {} if decomposition_table is None else decomposition_table
        )
        self._decomposition_table_stack.append(
            (self._decomposition_table, self._has_custom_decomps_cache)
        )
        self.decomposition_table = table
        try:
            yield table
        finally:
            (
                self._decomposition_table,
                self._has_custom_decomps_cache,
            ) = self._decomposition_table_stack.pop()

    @contextlib.contextmanager
    def _sync_proxy_decompositions(
        self,
        decomposition_table: Mapping[OpOverload, Callable[..., Any]],
    ) -> Generator[Mapping[OpOverload, Callable[..., Any]], None, None]:
        # Only override when this mode has its own explicit custom table that
        # would otherwise shadow `decomposition_table`.
        if not self._has_custom_decomps:
            yield decomposition_table
            return
        with self.enable_decompositions(decomposition_table) as table:
            yield table

    def _get_proxy_mode(self) -> Any:
        return (
            _get_dispatch_mode_pre_dispatch(torch._C._TorchDispatchModeKey.PROXY)
            if self.pre_dispatch
            else torch._C._get_dispatch_mode(torch._C._TorchDispatchModeKey.PROXY)
        )

    def _iter_custom_decomps(
        self,
        op: OpOverload,
        proxy_mode: Any = None,
        skipped_decomp: _SkippedDecomp | None = None,
    ) -> Generator[
        tuple[Mapping[OpOverload, Callable[..., Any]], Callable[..., Any]],
        None,
        None,
    ]:
        """Yield ``(table, decomp_fn)`` custom decomposition candidates for ``op``
        in priority order (``self.decomposition_table`` first, then
        ``proxy_mode.decomposition_table``).

        See Note [Python decompositions under FunctionalTensorMode].
        """
        if op in FunctionalTensor.metadata_fns or op._schema.is_mutable:
            return
        skipped_fns = (
            skipped_decomp[1]
            if skipped_decomp is not None and skipped_decomp[0] is op
            else ()
        )
        tried_fn: Callable[..., Any] | None = None
        if self._has_custom_decomps:
            table = self._decomposition_table
            if op in table:
                decomp_fn = table[op]
                if not _is_proxy_only_decomp(op, decomp_fn):
                    tried_fn = decomp_fn
                    if decomp_fn not in skipped_fns:
                        yield table, decomp_fn
        if (
            proxy_mode is not None
            and proxy_mode._has_custom_decomps
            and proxy_mode.decomposition_table is not self._decomposition_table
        ):
            table = proxy_mode.decomposition_table
            if op in table:
                decomp_fn = table[op]
                if (
                    decomp_fn is not tried_fn
                    and not _is_proxy_only_decomp(op, decomp_fn)
                    and decomp_fn not in skipped_fns
                ):
                    yield table, decomp_fn

    def _maybe_decompose(
        self,
        func: OpOverload,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        proxy_mode: Any,
    ) -> tuple[Any, _SkippedDecomp | None]:
        if not self._has_custom_decomps and (
            proxy_mode is None or not proxy_mode._has_custom_decomps
        ):
            return NotImplemented, None

        declined: list[Callable[..., Any]] = []
        for decomp_table, decomp_fn in self._iter_custom_decomps(func, proxy_mode):
            if proxy_mode is not None:
                # Local import avoids a circular import: proxy_tensor imports FunctionalTensor.
                from torch.fx.experimental.proxy_tensor import (
                    _maybe_record_pointwise_barrier,
                    maybe_handle_decomp,
                    set_original_aten_op,
                )

                with self, set_original_aten_op(func):
                    self._decomposition_layers += 1
                    try:
                        out = maybe_handle_decomp(
                            proxy_mode,
                            func,
                            args,
                            kwargs,
                            decomposition_table=decomp_table,
                        )
                    finally:
                        self._decomposition_layers -= 1
                if out is not NotImplemented:
                    _maybe_record_pointwise_barrier(func, proxy_mode)
                    return out, None
            else:
                with self:
                    self._decomposition_layers += 1
                    try:
                        out = decomp_fn(*args, **kwargs)
                    finally:
                        self._decomposition_layers -= 1
                if out is not NotImplemented:
                    return out, None
            declined.append(decomp_fn)

        if declined:
            return NotImplemented, (func, tuple(declined))
        return NotImplemented, None

    def __torch_dispatch__(
        self,
        func: OpOverload,
        types: Sequence[type],
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        if kwargs is None:
            kwargs = {}

        if _has_unrecognized_tensor_types(types):
            return NotImplemented

        is_metadata = func in FunctionalTensor.metadata_fns
        proxy_mode = None if is_metadata else self._get_proxy_mode()
        skipped_decomp: _SkippedDecomp | None = None
        if not is_metadata:
            r, skipped_decomp = self._maybe_decompose(func, args, kwargs, proxy_mode)
            if r is not NotImplemented:
                return r

            if (
                self._can_decompose(func, args, kwargs)
                # Not all funcs from __torch_dispatch__ are actual dispatcher ops,
                # e.g. prim.device
                and torch._C._dispatch_has_kernel(func.name())
            ):
                with self:
                    r = func.decompose(*args, **kwargs)
                    if r is not NotImplemented:
                        return r

            # View/in-place prims carry alias annotations (e.g.
            # prims.broadcast_in_dim, split_dim, squeeze, transpose, view_of,
            # copy_to, resize) and have no Functionalize or CIA kernel. Lower
            # them via impl_aten with decompositions disabled so custom
            # decompositions emitting aliasing prims (e.g. torch._refs.broadcast_to)
            # functionalize cleanly without hitting functionalizeFallback's
            # !schema.hasAnyAliasInfo() check or recursing into overrides.
            if (
                isinstance(func, OpOverload)
                and func.namespace == "prims"
                and (func.is_view or func._schema.is_mutable)
                and (impl_aten := getattr(func, "impl_aten", None)) is not None
                and not torch._C._dispatch_has_kernel_for_dispatch_key(
                    func.name(), torch._C.DispatchKey.Functionalize
                )
            ):
                proxy_ctx: AbstractContextManager[Any] = (
                    proxy_mode.enable_decompositions({})
                    if proxy_mode is not None
                    else contextlib.nullcontext()
                )
                with self, self.enable_decompositions({}), proxy_ctx:
                    return impl_aten(*args, **kwargs)

        def wrap(x: object) -> object:
            # Only wrap our outputs in subclasses if the inner functionalization call
            # also wrapped outputs into FunctionalTensorWrappers.
            # When can this happen? e.g. `torch.div(2, 2)`
            if isinstance(x, FunctionalTensor):
                raise AssertionError("x must not be a FunctionalTensor in wrap()")
            if isinstance(x, torch.Tensor) and torch._is_functional_tensor(x):
                return FunctionalTensor(x, self)
            return x

        def unwrap(x: FunctionalTensor) -> torch.Tensor:
            return x.elem

        from torch._higher_order_ops.auto_functionalize import (
            can_auto_functionalize,
            do_auto_functionalize,
            do_auto_functionalize_v2,
        )

        if can_auto_functionalize(
            func
        ) and not torch._C._dispatch_has_kernel_for_dispatch_key(
            func.name(), torch._C.DispatchKey.Functionalize
        ):
            import torch._export.config as export_config
            import torch._inductor.config as inductor_config

            if torch.compiler.is_exporting():
                # NB: out= ops are not yet handled here; they only go through v2 below.
                if export_config.enable_auto_functionalized_v2_for_export:
                    return do_auto_functionalize_v2(self, func, args, kwargs)

                return do_auto_functionalize(self, func, args, kwargs)

            if inductor_config.enable_auto_functionalized_v2 or (
                isinstance(func, torch._ops.OpOverload)
                and (
                    torch._library.utils.is_out(func)
                    or torch._library.utils.is_inplace(func)
                )
            ):
                return do_auto_functionalize_v2(self, func, args, kwargs)
            return do_auto_functionalize(self, func, args, kwargs)

        from torch._higher_order_ops.effects import handle_effects, has_effects

        if has_effects(func):
            if torch._C._dispatch_has_kernel_for_dispatch_key(
                func.name(), torch._C.DispatchKey.Functionalize
            ):
                raise AssertionError(
                    f"func {func.name()} with effects should not have a kernel for Functionalize dispatch key"
                )
            return handle_effects(
                self._allow_token_discovery, self._tokens, func, args, kwargs
            )

        args_unwrapped, kwargs_unwrapped = pytree.tree_map_only(
            FunctionalTensor, unwrap, (args, kwargs)
        )

        # Expectation: functionalization should not **already** be enabled above our mode.
        # Why would that be bad? when we return a FunctionalTensor here, we don't want functionalization
        # to run above this mode and further wrap that output in **another** C++ FunctionalTensorWrapper.
        _assert_functionalize_not_active(
            "Functionalization should not already be enabled above this mode"
        )
        include_to_set = (
            torch._C._dispatch_tls_local_include_set()
            | torch._C.DispatchKeySet(torch._C.DispatchKey.Functionalize)
        )
        exclude_to_set = (
            torch._C._dispatch_tls_local_exclude_set().remove(
                torch._C.DispatchKey.Functionalize
            )
            - FunctionalTensor._extra_dispatch_keys
        )

        needs_proxy_redispatch = proxy_mode is not None and (
            skipped_decomp is not None
            or proxy_mode._has_custom_decomps
            or self._has_custom_decomps
        )
        needs_no_proxy_redispatch = (
            proxy_mode is None and not is_metadata and self._has_custom_decomps
        )

        if isinstance(func, TorchBindOpOverload):
            # When the function is a TorchBindOpOverload, meaning some of the
            # inputs are FakeScriptObjects, we need to skip c++ dispatcher and
            # dispatch in python because C++ dispatcher will check the schema
            # and cannot recognize FakeScriptObject.
            ctx = PythonFunctionalizeAPI()
            fully_unwrapped_args = ctx.unwrap_tensors(args)
            fully_unwrapped_kwargs = ctx.unwrap_tensors(
                kwargs  # pyrefly: ignore[bad-argument-type]
            )
            redispatch_ctx: AbstractContextManager[Any]
            if needs_proxy_redispatch:
                redispatch_ctx = proxy_mode._functional_redispatch(self, skipped_decomp)
            elif needs_no_proxy_redispatch:
                redispatch_ctx = _FunctionalRedispatchDecompMode(self, skipped_decomp)
            else:
                redispatch_ctx = contextlib.nullcontext()
            with redispatch_ctx:
                outs_unwrapped = func(
                    *fully_unwrapped_args,
                    **fully_unwrapped_kwargs,
                )
            outs_wrapped = ctx.wrap_tensors(outs_unwrapped)
        else:
            # All we want to do here is reuse the existing C++ functionalization logic.
            # This requires swizzling our TLS dispatch keys so that the Functionalize key is active.
            with torch._C._ForceDispatchKeyGuard(include_to_set, exclude_to_set):
                try:
                    # By default for python functionalization (for AOTAutograd), we reapply views.
                    old_apply_views = torch._functionalize_enable_reapply_views(True)  # type: ignore[attr-defined]

                    # Sometimes these functions cannot be directly dispatched to functionalize key
                    # because args are sometimes not functional tensors for some reason?
                    if is_metadata:
                        # With dynamic shapes, metadata ops (e.g. aten.sym_size)
                        # on the unwrapped inner tensor re-enter Python dispatch
                        # because symbolic sizes require Python-side evaluation.
                        # The inner tensors don't have proxy slots (only the outer
                        # FunctionalTensor does), so ProxyTorchDispatchMode would
                        # store them as spurious graph constants. The metadata op
                        # was already recorded on the FunctionalTensor by the proxy
                        # mode above us, so we disable proxy tracing here.
                        with torch.fx.experimental.proxy_tensor.disable_proxy_modes_tracing():
                            outs_unwrapped = func(*args_unwrapped, **kwargs_unwrapped)
                        outs_wrapped = pytree.tree_map_only(
                            torch.Tensor, wrap, outs_unwrapped
                        )
                    else:
                        # When we dispatch to the C++ functionalization kernel, we might need to jump back to the
                        # PreDispatch mode stack afterwards, to handle any other PreDispatch modes underneath
                        # FunctionalTensorMode. If we call func() directly, we would need to exclude PreDispatch
                        # from the TLS in order to avoid infinite looping, but this would prevent us from coming
                        # back to PreDispatch later
                        if needs_proxy_redispatch or needs_no_proxy_redispatch:
                            make_ctx = (
                                proxy_mode._functional_redispatch
                                if needs_proxy_redispatch
                                else _FunctionalRedispatchDecompMode
                            )
                            if skipped_decomp is None:
                                with make_ctx(self):
                                    self._sync_view_replay_annotations(args, kwargs)
                                    outs_unwrapped = func._op_dk(
                                        torch._C.DispatchKey.Functionalize,
                                        *args_unwrapped,
                                        **kwargs_unwrapped,
                                    )
                            else:
                                with make_ctx(self):
                                    self._sync_view_replay_annotations(args, kwargs)
                                    # _sync_view_replay_annotations returns early
                                    # when no non-pre-dispatch proxy mode is
                                    # active; flush pending input syncs before
                                    # arming skipped_decomp so sync ops cannot
                                    # consume the one-shot skip.
                                    if proxy_mode is None or self.pre_dispatch:
                                        for a in pytree.tree_leaves([args, kwargs]):
                                            if isinstance(a, FunctionalTensor):
                                                torch._sync(a)
                                with make_ctx(self, skipped_decomp):
                                    outs_unwrapped = func._op_dk(
                                        torch._C.DispatchKey.Functionalize,
                                        *args_unwrapped,
                                        **kwargs_unwrapped,
                                    )
                        else:
                            self._sync_view_replay_annotations(args, kwargs)
                            outs_unwrapped = func._op_dk(
                                torch._C.DispatchKey.Functionalize,
                                *args_unwrapped,
                                **kwargs_unwrapped,
                            )

                        if self.export:
                            if func is torch.ops.aten.dropout.default:
                                torch._freeze_functional_tensor(outs_unwrapped)  # type: ignore[attr-defined]
                        outs_wrapped = pytree.tree_map_only(
                            torch.Tensor, wrap, outs_unwrapped
                        )
                finally:
                    torch._disable_functionalization()
                    torch._functionalize_enable_reapply_views(old_apply_views)  # type: ignore[attr-defined]

        _assert_functionalize_not_active(
            "Functionalization should not already be enabled above this mode after dispatch"
        )

        if (
            (
                func is torch.ops.aten.alias.default
                or func is torch.ops.aten.detach.default
            )
            and len(args) == 1
            and isinstance(args[0], FunctionalTensor)
        ):
            input_unwrapped = torch._from_functional_tensor(args[0].elem)
            if (
                torch._subclasses.fake_tensor.is_python_fake_tensor(input_unwrapped)
                and input_unwrapped.dispatch_keys is not None
            ):
                input_dispatch_keys = input_unwrapped.dispatch_keys

                def preserve_dispatch_keys(out: object) -> None:
                    if isinstance(out, FunctionalTensor):
                        unwrapped = torch._from_functional_tensor(out.elem)
                        if torch._subclasses.fake_tensor.is_python_fake_tensor(
                            unwrapped
                        ):
                            unwrapped.dispatch_keys = input_dispatch_keys

                pytree.tree_map_(preserve_dispatch_keys, outs_wrapped)

        if (
            # If no outputs are our functional subclass, then don't try to fix up aliasing
            not any(
                isinstance(x, FunctionalTensor)
                for x in pytree.tree_leaves(outs_wrapped)
            )
            # Since lift_fresh lifts its argument into a functional tensor, we can skip the
            # aliasing correction step. Otherwise, we would be setting the storage of a
            # lifted tensor to that of an unlifted tensor.
            # Ref: https://github.com/pytorch/pytorch/issues/111506
            or func is torch.ops.aten.lift_fresh.default
        ):
            return outs_wrapped
        # for metadata mutations, need to manually mutate the metadata of the FunctionalTensor wrapper
        if (
            torch.Tag.inplace_view in func.tags
            and func is not torch.ops.aten.set_.source_Tensor
        ):
            with torch.utils._mode_utils.no_dispatch():
                func(*args, **kwargs)
        # Wrapper tensor subclasses do not have correct aliasing info! Use this util to manually correct the output aliasing.
        # inplace ops like `aten.add_()` are expected to return inputs **directly**, instead of creating fresh tensor objects.
        # Use this util to figure out the right thing to return.
        # If none of our inputs were wrapped, then we have no FunctionalTensor outputs that we need to fix up storages for.
        return return_and_correct_aliasing(func, args, kwargs, outs_wrapped)

    def _sync_view_replay_annotations(
        self,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> None:
        """Sync FunctionalTensor args so view replay uses correct fx node metadata.

        When functionalization encounters a mutation, it handles aliases by lazily
        regenerating them at the first time they are next used. This is a problem when
        plumbing user annotations during tracing: we want view ops from view replay to
        have the same annotation the user specified on the original views. But view
        replay happens the next time the alias is used (e.g.
        second_op(alias_with_pending_mutation)), so the regenerated views would get the
        metadata for second_op instead.

        To fix this, we remember the node metadata from the original views and globally
        set it when we lazily perform view replay. The globally set metadata will be
        used to populate the fx node created for the replayed operation.
        """
        m = torch._C._get_dispatch_mode(torch._C._TorchDispatchModeKey.PROXY)
        if m is not None:
            for a in pytree.tree_leaves([args, kwargs]):
                if not isinstance(a, FunctionalTensor):
                    continue
                unwrapped = torch._from_functional_tensor(a.elem)
                try:
                    # pyrefly: ignore[missing-attribute]
                    tracker_entry = m.tracer.tensor_tracker[unwrapped]
                except KeyError:
                    # A tensor constant lifted from a nested HOP subgraph
                    # (e.g. invoke_subgraph / nested_compile_region) is wrapped
                    # as a FunctionalTensor during dispatch but is owned by the
                    # inner subgraph's tracer, not the outer one. Constants do
                    # not require grad; for any grad-requiring tensor that is
                    # missing from the tracker, re-raise to preserve visibility
                    # of genuine bugs.
                    if unwrapped.requires_grad:
                        raise RuntimeError(
                            f"cannot find {unwrapped} in tensor_tracker"
                        ) from None
                    continue
                curr_node = tracker_entry.proxy.node
                with fx_traceback.set_current_replay_node(curr_node):
                    torch._sync(a)

    def _can_decompose(
        self,
        func: OpOverload,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> bool:
        result = _can_decompose_fast(func, self.export, self.pre_dispatch)
        if result is not None:
            return result

        # in normal torch.compile IR, we only decompose an op if autograd
        # would have decomposed it (NB: autograd may have been skipped if
        # we are in inference mode)
        # TODO: the flatten here can potentially be deduped with the
        # unwrapping pytree_map later
        flat_args_kwargs, _ = pytree.tree_flatten((args, kwargs))
        return autograd_would_have_decomposed(func, flat_args_kwargs)

    @classmethod
    def is_infra_mode(cls) -> bool:
        return True


@contextlib.contextmanager
def disable_functional_mode() -> Generator[None, None, None]:
    return _disable_infra_mode(torch._C._TorchDispatchModeKey.FUNCTIONAL)


# This is similar to torch.func.functionalize, but:
# - It uses FunctionalTensorMode, and FunctionalTensor (a python subclass).
#   One important advantage to using this mode is that it will let us
#   run functionalization underneath __torch_dispatch__,
#   which we need in AOTAutograd.
# - Doing so means that it does not automatically compose with other
#   functorch transforms, since these transforms always run above __torch_dispatch__.
#   That's why this util lives here, and not in functorch.
# - Input mutations are only propagated back when propagate_input_mutations is set.
def dispatch_functionalize(
    func: Callable[..., Any],
    mode: FunctionalTensorMode = FunctionalTensorMode(),
    *,
    propagate_input_mutations: bool = False,
) -> Callable[..., Any]:
    # TODO: pull these from aot autograd
    def to_fun(t: object) -> object:
        if isinstance(t, torch.Tensor):
            return FunctionalTensor.to_functional(t)
        return t

    def from_fun(t: object) -> object:
        if not isinstance(t, FunctionalTensor):
            # quick sanity check
            if isinstance(t, torch.Tensor):
                if torch._is_functional_tensor(t):
                    raise AssertionError(
                        "Non-FunctionalTensor torch.Tensor should not be a functional tensor"
                    )
            return t
        torch._sync(t)
        return torch._from_functional_tensor(t.elem)

    def inner(*args: Any, **kwargs: Any) -> Any:
        disable_above = torch._C._ExcludeDispatchKeyGuard(
            torch._C.DispatchKeySet(torch._C.DispatchKey.Functionalize)
        )
        flat_inputs: list[Any] = []
        flat_func_inputs: list[Any] = []
        with disable_above:
            with mode:
                func_args = pytree.tree_map_only(torch.Tensor, to_fun, args)
                func_kwargs = pytree.tree_map_only(torch.Tensor, to_fun, kwargs)
                if propagate_input_mutations:
                    # A boxed func clears its input list, so flatten before the call.
                    flat_inputs = pytree.arg_tree_leaves(*args, **kwargs)
                    flat_func_inputs = pytree.arg_tree_leaves(*func_args, **func_kwargs)
                func_outputs = func(*func_args, **func_kwargs)
                outputs = pytree.tree_map_only(FunctionalTensor, from_fun, func_outputs)

            if propagate_input_mutations:
                from torch._C._functorch import _propagate_functional_input_mutation

                # Runs outside of mode so the copy_ mutates the caller's tensors.
                for arg, func_arg in zip(flat_inputs, flat_func_inputs):
                    if isinstance(func_arg, FunctionalTensor):
                        _propagate_functional_input_mutation(arg, func_arg.elem)

            return outputs

    return inner


class BaseFunctionalizeAPI(ABC):
    @abstractmethod
    def wrap_tensors(self, args: tuple[Any, ...]) -> tuple[Any, ...]:
        pass

    @abstractmethod
    def unwrap_tensors(self, args: torch.Tensor | tuple[torch.Tensor, ...]) -> Any:
        pass

    @abstractmethod
    def functionalize(self, inner_f: Callable[..., Any]) -> Callable[..., Any]:
        pass

    @abstractmethod
    def redispatch_to_next(self) -> AbstractContextManager[None]:
        pass

    def replace(self, input_tensor: torch.Tensor, output_tensor: torch.Tensor) -> None:
        torch._functionalize_replace(input_tensor, output_tensor)

    def commit_update(self, tensor: torch.Tensor) -> None:
        torch._functionalize_commit_update(tensor)

    def sync(self, tensor: torch.Tensor) -> None:
        torch._functionalize_sync(tensor)

    def mark_mutation_hidden_from_autograd(self, tensor: torch.Tensor) -> None:
        torch._functionalize_mark_mutation_hidden_from_autograd(tensor)


class PythonFunctionalizeAPI(BaseFunctionalizeAPI):
    def __init__(
        self, mode: FunctionalTensorMode | None = None, pre_dispatch: bool = False
    ) -> None:
        super().__init__()
        self.mode = mode if mode else FunctionalTensorMode()
        self.pre_dispatch = pre_dispatch

    def wrap_tensors(self, args: tuple[Any]) -> tuple[Any]:
        with self.mode:
            return torch.utils._pytree.tree_map_only(
                torch.Tensor, FunctionalTensor.to_functional, args
            )

    def unwrap_tensors(
        self, args: torch.Tensor | tuple[torch.Tensor, ...] | list[torch.Tensor]
    ) -> Any:
        return torch.utils._pytree.tree_map_only(
            FunctionalTensor, FunctionalTensor.from_functional, args
        )

    # pyrefly: ignore [implicit-any]
    def functionalize(self, inner_f: Callable) -> Callable:
        return dispatch_functionalize(inner_f, self.mode)

    def redispatch_to_next(self) -> AbstractContextManager[None]:
        # [NOTE] We don't do anything here because at the time
        # we exercise this path, we would have already popped the
        # FunctionalTensorMode from mode stack. Since FunctionalTensorMode
        # is now stateful, it is better to explicitly pass in correct mode
        # directly instead of globally setting it.
        return contextlib.nullcontext()

    @staticmethod
    def _check_cast_functional(tensor: torch.Tensor, name: str) -> FunctionalTensor:
        if not isinstance(tensor, FunctionalTensor):
            raise AssertionError(
                f"{name} must be a FunctionalTensor, got {type(tensor)}"
            )
        return tensor

    def replace(self, input_tensor: torch.Tensor, output_tensor: torch.Tensor) -> None:
        ft = self._check_cast_functional(input_tensor, "input_tensor")
        if isinstance(output_tensor, FunctionalTensor):
            raise AssertionError("output_tensor must not be a FunctionalTensor")
        ft.replace_(output_tensor)

    def commit_update(self, tensor: torch.Tensor) -> None:
        self._check_cast_functional(tensor, "tensor").commit_update()

    def sync(self, tensor: torch.Tensor) -> None:
        self._check_cast_functional(tensor, "tensor").sync()

    def mark_mutation_hidden_from_autograd(self, tensor: torch.Tensor) -> None:
        self._check_cast_functional(
            tensor, "tensor"
        ).mark_mutation_hidden_from_autograd()


class CppFunctionalizeAPI(BaseFunctionalizeAPI):
    def wrap_tensors(self, args: tuple[Any, ...]) -> tuple[Any, ...]:
        from torch._functorch.eager_transforms import _wrap_all_tensors_to_functional

        return _wrap_all_tensors_to_functional(args, level=0)

    def unwrap_tensors(
        self, args: torch.Tensor | tuple[torch.Tensor, ...]
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        from torch._functorch.eager_transforms import (
            _unwrap_all_tensors_from_functional,
        )

        return _unwrap_all_tensors_from_functional(args, reapply_views=_reapply_views())

    # pyrefly: ignore [implicit-any]
    def functionalize(self, inner_f: Callable) -> Callable:
        return torch.func.functionalize(inner_f)

    def redispatch_to_next(self) -> AbstractContextManager[None]:
        return torch._C._ExcludeDispatchKeyGuard(
            torch._C.DispatchKeySet(torch._C.DispatchKey.Functionalize)
        )


class FunctorchFunctionalizeAPI(BaseFunctionalizeAPI):
    def __init__(self, interpreter: FunctionalizeInterpreter) -> None:
        self.interpreter = interpreter

    def wrap_tensors(self, args: tuple[Any]) -> tuple[Any]:
        from torch._functorch.eager_transforms import _wrap_all_tensors_to_functional

        return _wrap_all_tensors_to_functional(args, level=self.interpreter.level())

    def unwrap_tensors(
        self, args: torch.Tensor | tuple[torch.Tensor, ...]
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        from torch._functorch.eager_transforms import (
            _unwrap_all_tensors_from_functional,
        )

        return _unwrap_all_tensors_from_functional(
            args, reapply_views=self.interpreter.functionalize_add_back_views()
        )

    # pyrefly: ignore [implicit-any]
    def functionalize(self, inner_f: Callable) -> Callable:
        return torch.func.functionalize(
            inner_f,
            remove=(
                "mutations_and_views"
                if self.interpreter.functionalize_add_back_views()
                else "mutations"
            ),
        )

    def redispatch_to_next(self) -> AbstractContextManager[None]:
        return self.interpreter.lower()


def mb_unwrap_functional_tensor(tensor: torch.Tensor) -> torch.Tensor:
    if isinstance(tensor, FunctionalTensor):
        return torch._from_functional_tensor(tensor.elem)
    return tensor
