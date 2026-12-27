from __future__ import annotations

import contextlib
import dataclasses
import functools
import threading
import typing
import weakref
from abc import abstractmethod
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from typing import (
    Any,
    ClassVar,
    Generic,
    NewType,
    Protocol,
    TYPE_CHECKING,
    TypeGuard,
    TypeVar,
)
from typing_extensions import override, TypedDict, Unpack

import torch
from torch._C._autograd import CreationMeta
from torch._C._functorch import (
    _add_batch_dim,
    _unwrap_functional_tensor,
    _wrap_functional_tensor,
    get_dynamic_layer_stack_depth,
    get_unwrapped,
    is_batchedtensor,
    is_functorch_wrapped_tensor,
    is_gradtrackingtensor,
    is_legacy_batchedtensor,
    maybe_get_bdim,
    maybe_get_level,
    peek_interpreter_stack,
)
from torch._custom_class_base import CustomClassBase
from torch._dispatch.python import enable_python_dispatcher
from torch._functorch import pyfunctorch
from torch._logging import trace_structured
from torch._ops import _backend_functorch
from torch.utils._mode_utils import no_dispatch
from torch.utils._python_dispatch import is_traceable_wrapper_subclass
from torch.utils._typing_utils import not_none
from torch.utils.weak import WeakIdKeyDictionary


if TYPE_CHECKING:
    from collections.abc import Callable, Generator

    from torch._C._functorch import CInterpreter
    from torch._guards import Source
    from torch._subclasses.fake_tensor import (
        CppFakeTensorMode,
        FakeTensor,
        FakeTensorMode,
    )

    # Import here to avoid cycle
    # Import the following modules during type checking to enable code intelligence features,
    # Do not import unconditionally, as they import sympy and importing sympy is very slow
    from torch.fx.experimental.symbolic_shapes import ShapeEnv, SymbolicContext
    from torch.types import IntLikeType


def _unwrap_python_functional_tensor(t: torch.Tensor) -> torch.Tensor:
    # Avoid a top-level import cycle: functional_tensor imports this module.
    from torch._subclasses.functional_tensor import FunctionalTensor

    if isinstance(t, FunctionalTensor):
        return t.from_functional()
    return t


def _clone_real_storage_from_tensor(t: torch.Tensor) -> torch.UntypedStorage:
    from torch._subclasses.fake_tensor import is_fake_tensor, maybe_get_real_tensor

    t = _unwrap_python_functional_tensor(t)
    if is_fake_tensor(t):
        real_tensor = maybe_get_real_tensor(t)
        if real_tensor is None:
            raise AssertionError(
                "t.real_tensor must not be None when copy_data is True"
            )
        t = real_tensor
    return t.untyped_storage().clone()


DimList = list
_TensorLikeT = TypeVar("_TensorLikeT", "MetaTensorDesc[Any]", torch.Tensor)
_T = TypeVar("_T")
_TensorT = TypeVar("_TensorT", bound=torch.Tensor)
_TensorT_cov = TypeVar("_TensorT_cov", bound=torch.Tensor, covariant=True)


def safe_is_leaf(t: MetaTensorDesc[Any] | torch.Tensor) -> bool:
    try:
        return t.is_leaf
    except RuntimeError:
        # inference mode can trigger this
        return False


def safe_grad(t: _TensorLikeT) -> _TensorLikeT | None:
    with torch._logging.hide_warnings(torch._logging._internal.safe_grad_filter):
        # pyrefly: ignore [bad-return]
        return t.grad


def _expect_safe_grad(t: _TensorLikeT) -> _TensorLikeT:
    grad = safe_grad(t)
    if grad is None:
        raise AssertionError("Expected tensor to have a gradient but grad is None")
    return grad


def assert_eq(a: _T, b: _T) -> None:
    if a != b:
        raise AssertionError(f"{a} != {b}")


tls = threading.local()
# Turns off inference mode for fake tensor propagation. This is turned to True
# only for `torch.compile`. Also look at
# _dynamo.config.fake_tensor_disable_inference_mode
tls.disable_inference_mode = False


@contextmanager
def disable_inference_mode_for_fake_prop() -> Generator[None, None, None]:
    prior = getattr(tls, "disable_inference_mode", False)
    tls.disable_inference_mode = True
    try:
        yield
    finally:
        tls.disable_inference_mode = prior


def _backend_functorch_layers(t: torch.Tensor) -> list[Any] | None:
    state = getattr(_backend_functorch, "state", None)
    if state is not None and is_functorch_wrapped_tensor(t):
        owner = state.owner(maybe_get_level(t))
        if owner is not None:
            return owner.layers
    return None


@dataclass
class _BackendFunctorchState:
    layers: list[Any]
    parent: _BackendFunctorchState | None

    def owner(self, level: int) -> _BackendFunctorchState | None:
        # Nested backends suspend stacks with a shared prefix. Pick the
        # outermost one that contains the tensor's level.
        if not 0 < level <= len(self.layers):
            return None
        state = self
        while state.parent is not None and level <= len(state.parent.layers):
            state = state.parent
        return state

    def dispatch(
        self, op: torch._ops.OpOverload
    ) -> torch._C.DispatchKey | Callable[..., Any]:
        # Backward may use a wrapped scalar saved by a local transform. Sending
        # it through Python tries to read the wrapper's nonexistent data pointer.
        if (
            torch._C._current_graph_task_id() != -1
            and get_dynamic_layer_stack_depth() > len(self.layers)
        ):
            return torch._C.DispatchKey.FuncTorchDynamicLayerFrontMode
        return functools.partial(self.run, op)

    def run(self, func: torch._ops.OpOverload, /, *args: Any, **kwargs: Any) -> Any:
        depth = get_dynamic_layer_stack_depth()
        stack = None
        local = False
        functional_level = None
        # Most operators have only positional tensor arguments.
        tensors = (
            args
            if not kwargs and all(isinstance(a, torch.Tensor) for a in args)
            else torch._ops._get_tensors(args, kwargs)
        )
        for arg in tensors:
            # Saved tensors can outlive the grad layers that wrapped them.
            # Look through expired wrappers only to select the caller's stack.
            while is_gradtrackingtensor(arg) and maybe_get_level(arg) < 0:
                arg = get_unwrapped(arg)
            if not is_functorch_wrapped_tensor(arg):
                continue
            level = maybe_get_level(arg)
            owner = self.owner(level)
            if owner is None:
                local = True
                continue
            # Two suspended functionalization layers cannot share a base tensor.
            if self.parent is not None and torch._is_functional_tensor(arg):
                if functional_level is not None and level != functional_level:
                    raise RuntimeError(
                        "Cannot combine functional tensors from "
                        "different suspended functorch stacks"
                    )
                functional_level = level
            if stack is None or len(owner.layers) > len(stack.layers):
                # The deepest stack also contains all the outer levels.
                stack = owner

        # Creating a dual starts the local JVP even when its primal is a caller input.
        if depth > len(self.layers) and (
            local or stack is None or func is torch.ops.aten._make_dual.default
        ):
            # Run one local layer, then reconsider the unwrapped arguments at
            # PreDispatch. Only caller-owned tensors need the suspended prefix.
            return func._op_dk(
                torch._C.DispatchKey.FuncTorchDynamicLayerFrontMode, *args, **kwargs
            )

        # Redispatch into the enclosing backend for a nested transform.
        # At the outermost level, let the native dispatcher handle the op.
        target = stack.layers if stack is not None else []
        parent = stack.parent if stack is not None else None
        with (
            parent.activate()
            if parent is not None
            else torch._C._ExcludeDispatchKeyGuard(_PRE_DISPATCH)
        ):
            if parent is None and (depth == len(target) or local):
                return func(*args, **kwargs)
            with (
                pyfunctorch.temporarily_clear_interpreter_stack(),
                pyfunctorch.temporarily_restore_interpreter_stack(target),
            ):
                return func(*args, **kwargs)

    @contextmanager
    def activate(self) -> Generator[None, None, None]:
        prior = getattr(_backend_functorch, "state", None)
        _backend_functorch.state = self
        try:
            yield
        finally:
            _backend_functorch.state = prior


_PRE_DISPATCH = torch._C.DispatchKeySet(torch._C.DispatchKey.PreDispatch)


@contextmanager
def suspend_functorch_for_backend(
    example_inputs: list[torch.Tensor], gm: torch.nn.Module | None = None
) -> Generator[None, None, None]:
    if peek_interpreter_stack() is None:
        yield
        return

    prior = getattr(_backend_functorch, "state", None)
    with (
        pyfunctorch.temporarily_clear_interpreter_stack() as layers,
        _BackendFunctorchState(layers, prior).activate(),
    ):
        if prior is not None:
            yield
            return
        # Restore layers before autograd and Functionalize handle wrapped inputs.
        with torch._C._EnablePreDispatch(), enable_python_dispatcher():
            yield


def assert_metadata_eq(
    assert_eq: Callable[[object, object], None],
    m1: MetaTensorDesc[Any] | torch.Tensor,
    m2: torch.Tensor,
    *,
    skip_symbolic: bool = False,
    skip_leaf: bool = False,
) -> None:
    m1 = (
        MetaTensorDescriber().describe_tensor(m1)
        if isinstance(m1, torch.Tensor)
        else m1
    )

    def go(m1: MetaTensorDesc[Any], m2: torch.Tensor) -> None:
        assert_eq(m1.dtype, m2.dtype)
        if not skip_symbolic:
            assert_eq(m1.shape, m2.shape)
        assert_eq(m1.requires_grad, m2.requires_grad)
        if not skip_leaf:
            assert_eq(m1.is_leaf, m2.is_leaf)
        # MetaTensorDesc doesn't store grad_fn; inferred from leaf
        # assert_eq(m1.grad_fn is None, m2.grad_fn is None)
        assert_eq(m1.is_sparse, m2.is_sparse)
        if not getattr(tls, "disable_inference_mode", False):
            assert_eq(m1.is_inference, m2.is_inference())
        else:
            assert_eq(m1.is_inference, False)
        assert_eq(m1.is_conj, m2.is_conj())
        assert_eq(m1.is_neg, m2.is_neg())
        assert_eq(m1.grad is not None, safe_grad(m2) is not None)
        if m1.grad is not None:
            go(m1.grad, _expect_safe_grad(m2))
        # TODO: move "assert_eq(m1.layout, m2.layout)" out of sparse
        #       branches (but not ready for prime time yet)...
        if m1.is_sparse:
            assert_eq(m1.layout, m2.layout)
            assert_eq(m1.dense_dim, m2.dense_dim())
            assert_eq(m1.sparse_dim, m2.sparse_dim())
            assert_eq(m1.is_coalesced, m2.is_coalesced())
        elif is_sparse_compressed(m1):
            assert_eq(m1.layout, m2.layout)
            assert_eq(m1.dense_dim, m2.dense_dim())
            assert_eq(m1.sparse_dim, m2.sparse_dim())
        else:
            if not skip_symbolic:
                assert_eq(m1.stride, m2.stride())
                assert_eq(m1.storage_offset, m2.storage_offset())
            assert_eq(m1.is_view, m2._is_view())
            if m1.is_view:
                if m1.base is None:
                    raise AssertionError("m1.base must not be None for a view tensor")
                if m2._base is None:
                    raise AssertionError("m2._base must not be None for a view tensor")
                go(m1.base, m2._base)
        # TODO: test if is resizable (no direct query for this atm)
        # TODO: audit AutogradMeta to see if it matches
        # TODO: test forward AD

    return go(m1, m2)


# TypeGuard (not TypeIs): False does not imply !torch.Tensor
def is_sparse_coo(t: object) -> TypeGuard[torch.Tensor]:
    return isinstance(t, torch.Tensor) and t.layout is torch.sparse_coo


def is_sparse_compressed_layout(layout: torch.layout) -> bool:
    return layout in {
        torch.sparse_csr,
        torch.sparse_csc,
        torch.sparse_bsr,
        torch.sparse_bsc,
    }


# TypeGuard (not TypeIs): False does not imply !torch.Tensor
def is_sparse_compressed(t: object) -> TypeGuard[torch.Tensor]:
    return isinstance(t, torch.Tensor) and is_sparse_compressed_layout(t.layout)


# TypeGuard (not TypeIs): False does not imply !torch.Tensor
def is_sparse_any(t: object) -> TypeGuard[torch.Tensor]:
    return is_sparse_coo(t) or is_sparse_compressed(t)


def _checked_cast(ty: type[_T], obj: object) -> _T:
    if not isinstance(obj, ty):
        raise AssertionError(f"expected {ty} but got {type(obj)}")
    return obj


def _get_real_storage(base: torch.UntypedStorage) -> torch.UntypedStorage:
    return base.real_storage  # type: ignore[attr-defined]


def _set_real_storage(
    base: torch.UntypedStorage, real_storage: torch.UntypedStorage
) -> None:
    base.real_storage = real_storage  # type: ignore[attr-defined]


# Don't use id() directly, because those can get reallocated over time.
MetaStorageId = NewType("MetaStorageId", int)
MetaTensorId = NewType("MetaTensorId", int)


_DescriberId = NewType("_DescriberId", int)
DESCRIBER_NEXT_ID = _DescriberId(0)


class MetaTensorDescriber:
    """
    Given a Tensor/Storage, generate a MetaTensorDesc/MetaStorageDesc
    for it, which is enough information to reconstruct a meta tensor/fake tensor
    corresponding to a Tensor as faithfully as possible.

    This is a stateful conversion object because we keep track of the IDs
    of the tensors/storages passed to us, so we can consistently give
    the same ID when we see the same tensor/storage.
    """

    def __init__(self, *, copy_data: bool = False) -> None:
        global DESCRIBER_NEXT_ID
        self.id = DESCRIBER_NEXT_ID
        DESCRIBER_NEXT_ID = _DescriberId(DESCRIBER_NEXT_ID + 1)
        self.next_tensor_id: MetaTensorId = MetaTensorId(0)
        self.next_storage_id: MetaStorageId = MetaStorageId(0)
        # Tensor -> int
        self.lookup_tensor = WeakIdKeyDictionary()
        # Storage -> int
        self.lookup_storage = WeakIdKeyDictionary()
        self.copy_data = copy_data
        self.traced_tensors: set[int] = set()
        self.traced_storages: set[int] = set()

    def get_tensor_id(self, t: torch.Tensor) -> MetaTensorId:
        if t not in self.lookup_tensor:
            self.lookup_tensor[t] = self.next_tensor_id
            self.next_tensor_id = MetaTensorId(self.next_tensor_id + 1)
        return self.lookup_tensor[t]

    def get_storage_id(self, s: torch.UntypedStorage) -> MetaStorageId:
        if s not in self.lookup_storage:
            self.lookup_storage[s] = self.next_storage_id
            self.next_storage_id = MetaStorageId(self.next_storage_id + 1)
        return self.lookup_storage[s]

    def describe_storage(
        self,
        s: torch.UntypedStorage,
        *,
        data: torch.Tensor | None = None,
        trace: bool = False,
    ) -> MetaStorageDesc:
        r = MetaStorageDesc(
            id=self.get_storage_id(s),
            size=s.size(),
            # NB: We don't do the copy yet; copy happens when we start
            # creating the new storages
            data=data if data is not None else s if self.copy_data else None,
        )
        if trace and r.id not in self.traced_storages:
            trace_structured(
                "describe_storage",
                metadata_fn=lambda: r.as_json(self.id),
            )
            self.traced_storages.add(r.id)
        return r

    def describe_tensor(
        self, t: torch.Tensor, *, recurse: bool = True, trace: bool = False
    ) -> MetaTensorDesc[Any]:
        data = _unwrap_python_functional_tensor(t) if self.copy_data else None
        is_leaf = safe_is_leaf(t)
        is_view = t._is_view()
        is_sparse = t.is_sparse
        layout = t.layout
        is_nested = t.is_nested
        is_traceable_wrapper_subclass_v = is_traceable_wrapper_subclass(t)
        is_functorch_wrapped = is_functorch_wrapped_tensor(t)
        is_mkldnn = t.is_mkldnn
        is_batchedtensor_v = is_batchedtensor(t)
        is_legacy_batchedtensor_v = is_legacy_batchedtensor(t)
        is_gradtrackingtensor_v = is_gradtrackingtensor(t)
        is_functional = torch._is_functional_tensor(t)

        storage = None
        # NB: For compatibility, I default this to zero, as sometimes people
        # still have stuffed zero into storage offset even though the tensor
        # doesn't meaningfully have an offset
        storage_offset = 0
        if not (
            is_sparse
            or is_sparse_compressed_layout(layout)
            or (is_nested and not is_traceable_wrapper_subclass_v)
            or is_mkldnn
            # TODO: TBH, functorch wrapped tensors probably should have
            # storage associated with them
            or is_functorch_wrapped
            or is_legacy_batchedtensor_v
        ):
            # NB: We actually don't use storage to do views, but might as well
            # put it in for accuracy
            storage = self.describe_storage(t.untyped_storage(), data=data, trace=trace)
            storage_offset = t.storage_offset()  # type: ignore[assignment]

        stride = None
        if not (
            is_sparse
            or is_sparse_compressed_layout(layout)
            or (is_nested and not is_traceable_wrapper_subclass_v)
        ):
            # stride/storage_offset are called from is_functorch_wrapped,
            # view_from_base, empty_create_subclass,
            # sym_sizes_strides_storage_offset (empty_create)
            stride = t.stride()

        # NB: this technically should refer to functorch unwrapped tensor, but
        # I am (perhaps abusively) using it to store both the functorch and
        # non-functorch functional tensor
        unwrapped = None
        autograd_meta_from = None
        # Resolve the stack for each wrapper, including recursive descriptions
        # of gradients and subclass attributes. A backend-local transform keeps
        # its own stack unless the wrapper came from a suspended caller.
        maybe_functorch_stack = (
            _backend_functorch_layers(t) if is_functorch_wrapped else None
        )
        current_level = None
        if is_batchedtensor_v or is_gradtrackingtensor_v:
            unwrapped = self.describe_tensor(get_unwrapped(t), trace=trace)
        # xla and lazy tensors present as functional tensors, but we want them
        # to be handled specially
        elif is_functional and t.device.type not in ("xla", "lazy"):
            if t._is_view():
                raise RuntimeError(
                    "Cannot safely fakify a view because this process drops the view information right now."
                )
            if not is_functorch_wrapped:
                torch._sync(t)
                unwrapped = self.describe_tensor(
                    torch._from_functional_tensor(t), trace=trace
                )
                autograd_meta_from = t
            else:
                reapply_views = torch._C._functionalization_reapply_views_tls()
                # NB: has side effects!
                unwrapped = self.describe_tensor(
                    _unwrap_functional_tensor(t, reapply_views), trace=trace
                )
                current_level = (
                    maybe_get_level(t)
                    if maybe_functorch_stack is not None
                    else torch._C._functorch.current_level()
                )

        if is_functorch_wrapped and maybe_functorch_stack is None:
            with (
                torch._functorch.pyfunctorch.temporarily_clear_interpreter_stack()
            ) as maybe_functorch_stack:
                pass

        attrs = None
        opaque_attrs = None
        ctx = None
        type_v = None
        if is_traceable_wrapper_subclass_v:
            if not hasattr(t, "__tensor_flatten__"):
                raise AssertionError(
                    "Traceable wrapper subclass must have __tensor_flatten__ method"
                )
            raw_attrs, ctx = t.__tensor_flatten__()
            attrs = {}
            opaque_attrs = {}
            for attr in raw_attrs:
                inner = getattr(t, attr)
                match inner:
                    case torch.Tensor():
                        attrs[attr] = self.describe_tensor(inner, trace=trace)
                    case CustomClassBase():
                        from torch._library.fake_class_registry import (
                            maybe_unwrap_fake_script_object,
                        )

                        opaque_attrs[attr] = maybe_unwrap_fake_script_object(inner)
                    case _:
                        raise AssertionError(
                            f"expected Tensor or CustomClassBase, got {type(inner)}"
                        )
            type_v = type(t)

        from torch.nested._internal.nested_tensor import _tensor_symint_registry

        view_func = ViewFunc.from_tensor(t)

        # TODO: Is it important to enable torch.inference_mode before querying
        # these values?
        is_inference_mode_disabled = getattr(tls, "disable_inference_mode", False)
        r: MetaTensorDesc[Any] = MetaTensorDesc(
            id=self.get_tensor_id(t),
            storage=storage,
            is_inference=False if is_inference_mode_disabled else t.is_inference(),
            is_leaf=is_leaf,
            requires_grad=t.requires_grad,
            # NB: ndim should be OK too but there is a disaster at
            # python test/dynamo/test_subclasses.py -k test_user_overridden_property_unsupported
            # Actually, this means that we have a little bit of a problem
            # here, which is that there is some sensitivity to how exactly an
            # access is done if you have a __torch_function__ subclass.  Maybe
            # should disable torch function before doing accesses?
            ndim=t.dim(),
            dtype=t.dtype,
            is_sparse=is_sparse,
            is_mkldnn=is_mkldnn,
            is_functorch_wrapped=is_functorch_wrapped,
            is_batchedtensor=is_batchedtensor_v,
            is_legacy_batchedtensor=is_legacy_batchedtensor_v,
            is_gradtrackingtensor=is_gradtrackingtensor_v,
            is_view=is_view,
            is_conj=t.is_conj(),
            is_neg=t.is_neg(),
            is_parameter=isinstance(t, torch.nn.Parameter),
            is_traceable_wrapper_subclass=is_traceable_wrapper_subclass_v,
            is_nested=is_nested,
            nested_int=(
                _tensor_symint_registry[t].node.nested_int()
                if t in _tensor_symint_registry
                else None
            ),
            is_functional=is_functional,
            layout=layout,
            device=t.device,
            size=t.size(),
            stride=stride,
            # pyrefly: ignore [bad-argument-type]
            storage_offset=storage_offset,
            dynamo_dynamic_indices=list(getattr(t, "_dynamo_dynamic_indices", ())),
            dynamo_hint_overrides=getattr(t, "_dynamo_hint_overrides", {}),
            sparse_dim=(
                t.sparse_dim() if t.is_sparse or is_sparse_compressed(t) else None
            ),
            dense_dim=t.dense_dim() if t.is_sparse or is_sparse_compressed(t) else None,
            is_coalesced=t.is_coalesced() if t.is_sparse else None,
            # TODO: I actually think recursing here is correct, but we have at
            # least an infinite cycle from base -> values -> base
            # https://github.com/pytorch/pytorch/issues/122089
            crow_indices=(
                self.describe_tensor(t.crow_indices(), recurse=False, trace=trace)
                if recurse and t.layout in {torch.sparse_csr, torch.sparse_bsr}
                else None
            ),
            col_indices=(
                self.describe_tensor(t.col_indices(), recurse=False, trace=trace)
                if recurse and t.layout in {torch.sparse_csr, torch.sparse_bsr}
                else None
            ),
            ccol_indices=(
                self.describe_tensor(t.ccol_indices(), recurse=False, trace=trace)
                if recurse and t.layout in {torch.sparse_csc, torch.sparse_bsc}
                else None
            ),
            row_indices=(
                self.describe_tensor(t.row_indices(), recurse=False, trace=trace)
                if recurse and t.layout in {torch.sparse_csc, torch.sparse_bsc}
                else None
            ),
            values=(
                self.describe_tensor(t.values(), recurse=False, trace=trace)
                if recurse and is_sparse_compressed(t)
                else None
            ),
            grad=(
                self.describe_tensor(grad, trace=trace)
                if (grad := safe_grad(t)) is not None
                else None
            ),
            creation_meta=(
                torch._C._autograd._get_creation_meta(t) if t._is_view() else None
            ),
            unwrapped=unwrapped,
            level=(
                maybe_get_level(t)
                if is_batchedtensor_v or is_gradtrackingtensor_v
                else None
            ),
            bdim=maybe_get_bdim(t) if is_batchedtensor_v else None,
            base=(
                self.describe_tensor(t._base, trace=trace)
                if recurse and t._is_view() and t._base is not None
                else None
            ),
            fake_mode=torch._subclasses.fake_tensor.maybe_get_fake_mode(t),
            view_func=view_func,
            # pyrefly: ignore [bad-argument-type]
            attrs=attrs,
            opaque_attrs=opaque_attrs if opaque_attrs else None,
            ctx=ctx,
            type=type_v,
            # NB: even if functorch is enabled, don't actually save the
            # interpreter stack here unless we are actually functorch wrapped;
            # it's irrelevant for non-functorch stuff
            functorch_stack=maybe_functorch_stack,
            autograd_meta_from=autograd_meta_from,
            current_level=current_level,
            data=data,
        )
        if trace and r.id not in self.traced_tensors:
            trace_structured(
                "describe_tensor",
                metadata_fn=lambda: r.as_json(self.id),
            )
            self.traced_tensors.add(r.id)
        return r


@dataclass(frozen=True)
class MetaStorageDesc:
    id: MetaStorageId
    size: int
    # NB: this is only populated with copy_data True, it is not directly
    # serializable in JSON, you want to do something special here anyway
    data: torch.UntypedStorage | torch.Tensor | None

    def as_json(self, describer_id: _DescriberId) -> dict[str, object]:
        metadata: dict[str, object] = {
            "id": self.id,
            "describer_id": describer_id,
            "size": self.size if isinstance(self.size, int) else repr(self.size),
        }
        if isinstance(self.size, torch.SymInt):
            node = self.size.node
            free_symbols = node.expr.free_symbols
            if free_symbols:
                shape_env = not_none(node.shape_env)
                if all(
                    symbol in shape_env.var_to_hint_override for symbol in free_symbols
                ):
                    metadata["size_hint"] = shape_env.optimization_hint(node.expr)
        return metadata


@dataclass(frozen=True)
class ViewFunc(Generic[_TensorT]):
    @abstractmethod
    def apply(
        self,
        t: _TensorT,
        new_base: _TensorT,
        symint_visitor_fn: Callable[[int], int] | None = None,
        tensor_visitor_fn: Callable[[torch.Tensor], _TensorT] | None = None,
    ) -> _TensorT: ...

    @staticmethod
    def from_tensor(t: torch.Tensor) -> ViewFunc[Any]:
        from torch._subclasses.fake_tensor import is_fake_tensor

        if is_fake_tensor(t):
            return _FakeTensorViewFunc()
        else:
            return _CustomViewFunc(t._view_func_unsafe)


@dataclass(frozen=True)
class _FakeTensorViewFunc(ViewFunc["FakeTensor"]):
    @override
    def apply(
        self,
        t: torch.Tensor,
        new_base: torch.Tensor,
        symint_visitor_fn: Callable[[int], int] | None = None,
        tensor_visitor_fn: Callable[[torch.Tensor], FakeTensor] | None = None,
    ) -> FakeTensor:
        return torch._subclasses.fake_tensor.FakeTensor._view_func_unsafe(
            # pyrefly: ignore [bad-argument-type]
            t,
            new_base,
            symint_visitor_fn,
            tensor_visitor_fn,
        )


@dataclass(frozen=True)
class _CustomViewFunc(ViewFunc[_TensorT], Generic[_TensorT]):
    func: Callable[
        [
            torch.Tensor,
            Callable[[int], int] | None,
            Callable[[torch.Tensor], _TensorT] | None,
        ],
        _TensorT,
    ]

    @override
    def apply(
        self,
        t: torch.Tensor,
        new_base: torch.Tensor,
        symint_visitor_fn: Callable[[int], int] | None = None,
        tensor_visitor_fn: Callable[[torch.Tensor], _TensorT] | None = None,
    ) -> _TensorT:
        # ignore `t`
        return self.func(new_base, symint_visitor_fn, tensor_visitor_fn)


# A callback where the device is either optional or required.
# All of these satisfy this protocol:
#   def mk(arg: Callable[[], torch.Tensor], device: Union[torch.device, str])
#   def mk(arg: Callable[[], torch.Tensor], device: Union[torch.device, str] = "meta")
#   def mk(arg: Callable[[], torch.Tensor], device: Optional[Union[torch.device, str]] = None)
class _MetaTensorCallback(Protocol, Generic[_TensorT_cov]):
    def __call__(
        self, arg: Callable[[], torch.Tensor], /, *, device: torch.device | str
    ) -> _TensorT_cov: ...


class _MetaTensorCallbackKwargs(TypedDict, total=False):
    device: torch.device | str


# A callback where the device may not be provided (is optional).
# All of these satisfy this protocol:
#   def mk(arg: Callable[[], torch.Tensor], device: Union[torch.device, str] = "meta")
#   def mk(arg: Callable[[], torch.Tensor], device: Optional[Union[torch.device, str]] = None)
class _MetaTensorCallbackOptDevice(Protocol, Generic[_TensorT_cov]):
    def __call__(
        self,
        arg: Callable[[], torch.Tensor],
        /,
        **kwargs: Unpack[_MetaTensorCallbackKwargs],
    ) -> _TensorT_cov: ...


@dataclass(frozen=True)
class MetaTensorDesc(Generic[_TensorT]):
    id: MetaTensorId
    ndim: int
    dtype: torch.dtype
    device: torch.device

    # NB: Sometimes, size, stride and storage_offset contain SymInt, in which
    # case this is NOT serializable.  That only happens when you're
    # re-fakeifying a fake tensor with an existing ShapeEnv... maybe we
    # can get rid of this use case entirely.  Notably, even if we are
    # fakeifying a real tensor into a fake tensor with symbolic shapes, the
    # size here is NOT dynamic
    # NB: These also contain SymInt because wrap_meta_outputs_with_default_device_logic
    # goes through this codepath.  But it really should not LOL.
    # NB: size could potentially be None as you can override it and make it
    # throw an error, but we don't currently have any subclasses that do this
    # except C++ nested tensor but we're going to have nested int to make this
    # defined on NJT
    size: tuple[int, ...]
    dynamo_dynamic_indices: list[int]
    dynamo_hint_overrides: dict[int, int]

    layout: torch.layout = torch.strided
    is_inference: bool = False
    is_leaf: bool = False
    requires_grad: bool = False
    is_sparse: bool = False
    is_mkldnn: bool = False
    is_functorch_wrapped: bool = False
    is_batchedtensor: bool = False
    is_legacy_batchedtensor: bool = False
    is_gradtrackingtensor: bool = False
    is_view: bool = False
    is_nested: bool = False
    # We eagerly symbolicize the associated nested int for e.g. offsets / lengths
    # metadata if that offsets is already associated with a nested int.
    # See test_construct_from_jagged_with_input_offsets_mixed_case.
    nested_int: int | None = None
    is_traceable_wrapper_subclass: bool = False
    is_functional: bool = False
    is_conj: bool = False
    is_neg: bool = False
    is_parameter: bool = False
    stride: tuple[int, ...] | None = None
    storage_offset: int = 0
    # NB: We have a choice whether or not to store the id or a direct pointer
    # to the data structure.  For ease of use, we store the data structure,
    # but this means that when we serialize, we have to swizzle these pointers
    # back into ids (so we have accurate aliasing relationships)
    storage: MetaStorageDesc | None = None
    sparse_dim: int | None = None  # is_sparse, is_sparse_compressed
    dense_dim: int | None = None  # is_sparse, is_sparse_compressed
    is_coalesced: bool | None = None  # is_sparse
    crow_indices: MetaTensorDesc[Any] | None = None  # is_sparse_compressed
    col_indices: MetaTensorDesc[Any] | None = None  # is_sparse_compressed
    ccol_indices: MetaTensorDesc[Any] | None = None  # is_sparse_compressed
    row_indices: MetaTensorDesc[Any] | None = None  # is_sparse_compressed
    values: MetaTensorDesc[Any] | None = None  # is_sparse_compressed
    unwrapped: MetaTensorDesc[Any] | None = None  # is_functorch_wrapped
    bdim: int | None = None  # is_functorch_wrapped
    base: MetaTensorDesc[Any] | None = None  # is_view
    attrs: dict[str, MetaTensorDesc[Any]] | None = None  # is_traceable_wrapper_subclass
    # A Tensor subclass containing opaque references is almost certainly NOT
    # serializable.
    opaque_attrs: dict[str, CustomClassBase] | None = (
        None  # non-tensor attrs from __tensor_flatten__
    )
    creation_meta: CreationMeta | None = None
    grad: MetaTensorDesc[Any] | None = None

    # Everything below is NOT serializable, need some more work

    _UNSERIALIZABLE: ClassVar[set[str]] = {
        "ctx",
        "type",
        "fake_mode",
        # view_func isn't serializable when it's a _CustomViewFunc
        "view_func",
        "level",
        "current_level",
        "functorch_stack",
        "autograd_meta_from",
        "data",
        "nested_int",
    }

    ctx: object | None = None  # is_traceable_wrapper_subclass
    type: type | None = None  # is_traceable_wrapper_subclass
    fake_mode: FakeTensorMode | CppFakeTensorMode | None = None
    view_func: ViewFunc[Any] | None = None
    # level looks serializable, but actually it is meaningless without
    # the functorch_stack below
    level: int | None = None  # is_functorch_wrapped
    current_level: int | None = None
    functorch_stack: list[CInterpreter] | None = None
    autograd_meta_from: torch.Tensor | None = None

    # This is only populated on copy_data, and typically is not used at all,
    # except for some of our meta-ification paths that don't properly use
    # storage (pro-tip: you should use storage)
    data: torch.Tensor | None = None

    # Faithfully serializing functorch tensors will not be too difficult.
    # We only need to consider grad/vmap interpreters, and their internal
    # state is only bools (mostly what the grad enabled/disabled state
    # should be in the lower layer).  Beyond that, tensors just need to
    # precisely indicate which particular interpreter they correspond
    # to (we then replace level with a pointer to the interpreter stack.)
    # However, this use of functorch is very "non-lexical" so it's not
    # entirely clear how to make it all lexical again, so we haven't done
    # it for now.

    # NB: This will reference numeric IDs, and it is assumed that you've
    # already serialized everything this recursively references
    def as_json(self, describer_id: _DescriberId) -> dict[str, object]:
        def json(k: str, v: object) -> object:
            # Some best-effort debugging serialization for unserializable
            # fields (feel free to add other special cases as appropriate)
            if k in ["data", "autograd_meta_from"]:
                return None  # never repr these
            if k in MetaTensorDesc._UNSERIALIZABLE:
                return repr(v)
            if isinstance(v, (torch.device, torch.dtype, torch.layout)):
                return repr(v)
            if isinstance(v, torch.SymInt):
                return repr(v)
            if isinstance(v, (tuple, list)):
                return [json(k, v1) for v1 in v]
            if isinstance(v, (MetaStorageDesc, MetaTensorDesc)):
                return v.id
            if isinstance(v, CreationMeta):
                return str(v)
            if k == "attrs" and isinstance(v, dict):
                return {k1: v1.id for k1, v1 in v.items()}
            return v

        r = {
            field.name: json(field.name, getattr(self, field.name))
            for field in dataclasses.fields(self)
            if not (
                getattr(self, field.name) is field.default
                or (
                    field.name == "dynamo_dynamic_indices"
                    and not getattr(self, field.name)
                )
            )
        }
        r.update({"describer_id": describer_id})
        return r

    @property
    def shape(self) -> tuple[int, ...]:
        return self.size


# A more faithful reproduction would do a copy on the entire
# storage, but this needs to be done carefully because the
# underlying storage could have larger extent than is implied
# by size/stride.  The real fix is to properly call
# meta_storage recursively here.
#
# These "safe" functions are intended to be used under no_dispatch() mode.
# The no_dispatch() here is intended to prevent ambient fake tensor mode from
# fakeifying the operation.  But if we are given an honest to goodness
# FakeTensor as src, we MUST NOT run the copy/clone operation.  A better way
# to do this would be to not use no_dispatch and instead just disable fake
# tensor mode only (allowing for subclass dispatch to occur)
# A cpp fake is a plain torch.Tensor (not a subclass), so the type check alone
# misses it; is_fake_tensor catches both Python and cpp fakes.
def _safe_copy(dst: torch.Tensor, src: torch.Tensor | None) -> None:
    from torch._subclasses.fake_tensor import is_fake_tensor

    if type(src) is not torch.Tensor or is_fake_tensor(src):
        return
    dst.copy_(src)


def _safe_clone(src: torch.Tensor) -> torch.Tensor | None:
    from torch._subclasses.fake_tensor import is_fake_tensor

    if type(src) is not torch.Tensor or is_fake_tensor(src):
        return None
    return src.clone()


def _grad_context_compatible(
    symbolic_context: torch.fx.experimental.symbolic_shapes.SymbolicContext,
    grad_desc: MetaTensorDesc[torch.Tensor],
) -> bool:
    """Check if a symbolic_context is compatible with a grad tensor.

    Returns False when the view base structure in symbolic_context doesn't
    match the grad, which means we need a fresh symbolic context.  This
    happens in FSDP2 where param._local_tensor is a view of an N-D padded
    base while grad._local_tensor is a view of a 1-D flat gradient buffer.

    We check at both the outer level and the inner (subclass attr) level.
    """
    from torch.fx.experimental.symbolic_shapes import (
        StatelessSymbolicContext,
        SubclassSymbolicContext,
    )

    def _view_base_compatible(
        ctx: StatelessSymbolicContext[Any, Any],
        grad_t: MetaTensorDesc[torch.Tensor],
    ) -> bool:
        vbc = ctx.view_base_context
        if grad_t.is_view and vbc is None:
            return False
        if not grad_t.is_view and vbc is not None:
            return False
        if (
            grad_t.is_view
            and vbc is not None
            and isinstance(vbc, StatelessSymbolicContext)
            and grad_t.base is not None
            and len(vbc.dynamic_sizes) != grad_t.base.ndim
        ):
            return False
        return True

    if not isinstance(symbolic_context, StatelessSymbolicContext):
        return True

    # Check outer level
    if not _view_base_compatible(symbolic_context, grad_desc):
        return False

    if grad_desc.is_traceable_wrapper_subclass and not isinstance(
        symbolic_context, SubclassSymbolicContext
    ):
        return False

    # Check inner (subclass) level
    if isinstance(symbolic_context, SubclassSymbolicContext):
        if grad_desc.attrs is None:
            return False
        for attr, inner_ctx in symbolic_context.inner_contexts.items():
            if attr not in grad_desc.attrs:
                return False
            if isinstance(
                inner_ctx, StatelessSymbolicContext
            ) and not _view_base_compatible(inner_ctx, grad_desc.attrs[attr]):
                return False

    return True


# This is a class for converting multiple tensors into meta tensors which
# share the same view/storage structure.  The operation model is you allocate
# one of these, and then call it repeatedly on all the tensors you want to
# convert.  It's important to use the same object for tensors you want to
# share storage because this is how we correlate shared storages to the same
# meta storages. This class will hold weak references to cached tensors
# and tensor storages.
class MetaConverter(Generic[_TensorT]):
    def __init__(self, *, copy_data: bool = False, cpp_fakes: bool = False) -> None:
        # Maps MetaStorageId to UntypedStorage
        self.storage_memo: weakref.WeakValueDictionary[
            MetaStorageId, torch.UntypedStorage
        ] = weakref.WeakValueDictionary()
        # Maps MetaTensorId to torch.Tensor (typically a meta tensor or
        # FakeTensor)
        self.tensor_memo: weakref.WeakValueDictionary[MetaTensorId, _TensorT] = (
            weakref.WeakValueDictionary()
        )
        self.hit = 0
        self.miss = 0
        self.del_hook = None
        self.arg_cnt = 0
        # Ensures real_storage/real_tensor are populated on the resulting
        # metaified storage/tensor.  The naming of this attribute is load
        # bearing: FakeTensor relies on real tensor being set to exactly this
        # value
        self.copy_data = copy_data
        self.cpp_fakes = cpp_fakes
        self.describer = MetaTensorDescriber(copy_data=copy_data)

    def successful(self) -> bool:
        return self.hit > 0 and self.miss == 0

    def get_tensor_memo(self, t: MetaTensorDesc[Any]) -> torch.Tensor | None:
        return self.tensor_memo.get(t.id, None)

    def _checked_get_tensor_memo(self, t: MetaTensorDesc[Any]) -> _TensorT:
        r = self.tensor_memo.get(t.id, None)
        if r is None:
            raise AssertionError(f"Tensor memo for id {t.id} is None")
        return r

    def set_tensor_memo(self, t: MetaTensorDesc[Any], v: _TensorT) -> None:
        self.tensor_memo[t.id] = v

    def get_storage_memo(self, s: MetaStorageDesc) -> torch.UntypedStorage | None:
        return self.storage_memo.get(s.id, None)

    def set_storage_memo(self, s: MetaStorageDesc, v: torch.UntypedStorage) -> None:
        self.storage_memo[s.id] = v

    def meta_storage(
        self,
        s: MetaStorageDesc,
        callback: Callable[[Callable[[], torch.Tensor]], _TensorT],
    ) -> torch.UntypedStorage:
        # If we are fakeifying a tensor that has a secretly-zero-sized storage,
        # Need to make sure to resize the meta storage too.
        if (memo := self.get_storage_memo(s)) is None:
            r_s = callback(
                lambda: torch.empty(s.size, dtype=torch.uint8, device="meta"),
            ).untyped_storage()
            if self.copy_data:
                # NB: no_dispatch is needed because internally storage copy is
                # implemented as Tensor operations
                with torch.no_grad(), no_dispatch():
                    if s.data is None:
                        raise AssertionError(
                            "s.data must not be None when copy_data is True"
                        )
                    if isinstance(s.data, torch.Tensor):
                        real_storage = _clone_real_storage_from_tensor(s.data)
                    else:
                        real_storage = s.data.clone()
                    _set_real_storage(r_s, real_storage)
            self.set_storage_memo(s, r_s)
            return r_s
        else:
            return memo

    @classmethod
    def _checked_cast_tensor_t(cls, t: torch.Tensor) -> _TensorT:
        # TODO: how to check _TensorT?
        return typing.cast(_TensorT, t)

    @classmethod
    def _identity_callable(
        cls,
        t: Callable[[], torch.Tensor],
        device: torch.device | str | None = None,
    ) -> _TensorT:
        return cls._checked_cast_tensor_t(t())

    @classmethod
    def _backward_error(cls, t: _TensorT) -> _TensorT:
        errfn = torch._C._functions.DelayedError(
            "Internal error: Tried to backward() through example input",
            1,
        )
        err = errfn(t)
        return typing.cast(_TensorT, err)

    def _empty_create_subclass(
        self,
        t: MetaTensorDesc[Any],
        outer_size: tuple[int, ...] | None,
        outer_stride: tuple[int, ...] | None,
        shape_env: ShapeEnv | None,
        symbolic_context: torch.fx.experimental.symbolic_shapes.SymbolicContext | None,
        callback: _MetaTensorCallbackOptDevice[_TensorT],
        source: torch._guards.Source,
    ) -> _TensorT:
        from torch._dynamo.source import AttrSource
        from torch.fx.experimental.symbolic_shapes import SubclassSymbolicContext

        # We are hitting plain meta_desc tensor so actually
        # create a tensor here.
        if t.attrs is None:
            return self.meta_tensor(
                t,
                shape_env,
                callback,
                source,
                symbolic_context,
            )

        inner_tensors: dict[str, torch.Tensor | CustomClassBase] = {}
        for attr, meta_tensor_desc in t.attrs.items():
            current_context = None
            if symbolic_context is not None:
                if not isinstance(symbolic_context, SubclassSymbolicContext):
                    raise AssertionError(
                        f"Expected SubclassSymbolicContext, got {type(symbolic_context)}"
                    )
                if attr not in symbolic_context.inner_contexts:
                    raise AssertionError(
                        f"tensor attr {attr!r} missing from inner_contexts"
                    )
                if (
                    current_context_ := symbolic_context.inner_contexts[attr]
                ) is not None:
                    current_context = _checked_cast(
                        torch.fx.experimental.symbolic_shapes.SymbolicContext,
                        current_context_,
                    )

            current_source = AttrSource(source, attr)
            inner_callback = functools.partial(callback, device=meta_tensor_desc.device)
            new_empty_tensor = self._empty_create_subclass(
                meta_tensor_desc,
                meta_tensor_desc.size,
                meta_tensor_desc.stride,
                shape_env,
                current_context,
                inner_callback,
                current_source,
            )
            inner_tensors[attr] = new_empty_tensor

        # Pass through opaque (non-tensor) attrs
        if t.opaque_attrs:
            inner_tensors.update(t.opaque_attrs)

        if t.type is None:
            raise AssertionError("t.type must not be None for subclass")
        return t.type.__tensor_unflatten__(  # type: ignore[attr-defined]
            inner_tensors, t.ctx, outer_size, outer_stride
        )

    # This function assumes that it's possible to do the conversion
    # NB: name here is used in a conventional way by Dynamo; it corresponds
    # precisely to the Source.name of the tensor we're fakeifying and
    # corresponds to a valid Python expression.  When we construct sub-names
    # as part of this process, we will maintain this invariant!  (Even though
    # other users of this may not need it this property to be upheld.)
    def meta_tensor(
        self,
        t: MetaTensorDesc[Any],
        shape_env: ShapeEnv | None,
        callback_: _MetaTensorCallback[_TensorT],
        source: Source | None,
        symbolic_context: SymbolicContext | None,
    ) -> _TensorT:
        from torch._subclasses.fake_tensor import (
            is_fake_tensor,
            is_python_fake_tensor,
            maybe_get_fake_mode,
            maybe_get_real_tensor,
            maybe_set_fake_device,
            maybe_set_real_tensor,
        )

        callback: _MetaTensorCallbackOptDevice[_TensorT] = functools.partial(
            callback_, device=t.device
        )
        if source is None:
            from torch._dynamo.source import ConstantSource

            # TODO: make a dedicated UnknownSource for this?
            source = ConstantSource(
                f"__meta_utils_unknown_tensor{len(self.tensor_memo)}"
            )

        msg = (
            " This indicates you set no_dispatch() before calling into this"
            " function.  This is an error: we may be creating fake tensors and"
            " will perform operations on them which need fake tensor mode to"
            " be active.  You will segfault if you are in a no_dispatch() block."
        )
        if torch._C._dispatch_tls_local_exclude_set().has(torch._C.DispatchKey.Python):
            raise AssertionError(msg)
        self.arg_cnt += 1

        # When we make as_strided calls, we end up generating a guard
        # that the new as_strided tensor is in bounds for the old storage
        # for the base (since as_strided calls can "bust" out of their
        # bounding box.)  This guard is unnecessary: if a user is able
        # to provide us a tensor with the view base setup this way, we
        # don't need to produce a guard, because the fact that they
        # were able to produce the view base means its in bounds.
        #
        # Now, ordinarily, this guard would be harmless.  However, the
        # generated guard refers to variables bound on the base variable.
        # At the moment, Dynamo doesn't actually guard on x._base, because
        # according to Voz this results in a lot of spurious invalidations,
        # and also if the user doesn't directly make use of _base, its
        # pointless anyway (because programs should be parametric over
        # whether or not the input tensor is a view or not--unless you're
        # mutating the input, but that's a whole 'nother ballgame).  So
        # for expediency, we suppress these guards so we don't have to
        # deal with this (yet, anyway.)
        #
        # NB: An old version of this code suppressed guards for ALL operations
        # happening during meta conversion, not just as_strided calls.
        # This is too aggressive: we do duck sizing and 0/1 simplification
        # as we allocate variables, and we do need to register guards for
        # these cases.
        maybe_suppress: Callable[[], Any] = contextlib.nullcontext
        if shape_env is not None:
            maybe_suppress = shape_env.suppress_guards

        def sym_sizes_strides_storage_offset(
            t: MetaTensorDesc[Any],
            src: torch._guards.Source,
            symbolic_context: torch.fx.experimental.symbolic_shapes.SymbolicContext
            | None = symbolic_context,
        ) -> tuple[tuple[IntLikeType, ...], tuple[IntLikeType, ...], IntLikeType]:
            # local import to prevent circular import
            from torch.fx.experimental.symbolic_shapes import is_symbolic

            if t.stride is None:
                raise AssertionError("t.stride must not be None")

            if shape_env is not None:
                fake_mode = t.fake_mode
                has_symbolic = (
                    any(is_symbolic(sz) for sz in t.size)
                    or any(is_symbolic(sd) for sd in t.stride)
                    or is_symbolic(t.storage_offset)
                )
                if fake_mode is not None and fake_mode.shape_env is shape_env:
                    # Don't reallocate the sizes; the shape envs are the same,
                    # so reuse the old sizes/strides/etc
                    return (t.size, t.stride, t.storage_offset)
                elif (
                    fake_mode is not None
                    and not has_symbolic
                    and symbolic_context is None
                ):
                    return (t.size, t.stride, t.storage_offset)
                elif fake_mode is None:
                    # Real tensor (not a FakeTensor).  Use
                    # _create_symbolic_sizes_strides_storage_offset directly
                    # since there are no foreign symbols to transfer.
                    return shape_env._create_symbolic_sizes_strides_storage_offset(
                        t.size,
                        t.stride,
                        t.storage_offset,
                        [False] * t.ndim,
                        src,
                        symbolic_context=symbolic_context,
                        hint_overrides=t.dynamo_hint_overrides,
                    )
                else:
                    # FakeTensor from a different ShapeEnv.  Transfer symbols.
                    # _transfer_foreign_expr picks the hint up via the foreign env.
                    return shape_env.transfer_symbols_from_foreign_shape_env(
                        t.size,
                        t.stride,
                        t.storage_offset,
                        src,
                        symbolic_context=symbolic_context,
                    )
            else:
                return (t.size, t.stride, t.storage_offset)

        def sym_sparse_sizes(
            t: MetaTensorDesc[Any],
            src: torch._guards.Source,
            symbolic_context: torch.fx.experimental.symbolic_shapes.SymbolicContext
            | None = symbolic_context,
        ) -> tuple[IntLikeType, ...]:
            if shape_env is None:
                return t.size

            from torch._prims_common import make_contiguous_strides_for
            from torch.fx.experimental.symbolic_shapes import is_symbolic

            fake_mode = t.fake_mode
            has_symbolic = any(is_symbolic(sz) for sz in t.size)
            if fake_mode is not None and fake_mode.shape_env is shape_env:
                return t.size
            if symbolic_context is None and not (
                fake_mode is not None and has_symbolic
            ):
                return t.size

            sparse_tensor_with_synthetic_strides = dataclasses.replace(
                t,
                stride=make_contiguous_strides_for(t.size),
                storage_offset=0,
            )
            sizes, _, _ = sym_sizes_strides_storage_offset(
                sparse_tensor_with_synthetic_strides,
                src,
                symbolic_context,
            )
            return sizes

        def empty_create(
            inner_t: MetaTensorDesc[Any],
            inner_src: torch._guards.Source,
            symbolic_context: torch.fx.experimental.symbolic_shapes.SymbolicContext
            | None = symbolic_context,
        ) -> torch.Tensor:
            (
                inner_sizes,
                inner_strides,
                _inner_storage_offset,
            ) = sym_sizes_strides_storage_offset(inner_t, inner_src, symbolic_context)
            return torch.empty_strided(
                inner_sizes,
                inner_strides,
                dtype=inner_t.dtype,
                device="meta",
            )

        # Creates a subclass instance with empty inner tensors according to the specified
        # symbolic context.
        def empty_create_subclass(
            t: MetaTensorDesc[Any],
            outer_size: tuple[IntLikeType, ...],
            outer_stride: tuple[IntLikeType, ...],
            symbolic_context: torch.fx.experimental.symbolic_shapes.SymbolicContext
            | None = symbolic_context,
            source: torch._guards.Source | None = source,
        ) -> _TensorT:
            from torch.fx.experimental.symbolic_shapes import SubclassSymbolicContext

            if t.attrs is None:
                raise AssertionError("t.attrs must not be None for subclass")
            if t.type is None:
                raise AssertionError("t.type must not be None for subclass")
            # NB: t.ctx could be None if the subclass in question has no
            # meaningful context

            # Note: transform_subclass will use __tensor_unflatten__ to generate
            # a fresh subclass wrapper with outer sizes / strides according to the
            # outer symbolic context (passed in to this function). Inner size / stride
            # / storage offset symbols are allocated according to the appropriate inner
            # symbolic contexts, after which the checks in transform_subclass() will
            # relate them to the outer metadata as possible.
            #
            # Morally, the code here is same as transform_subclass, but we've
            # written it from scratch to read EmptyCreateSubclass
            outer_size = outer_size if outer_size is not None else t.size
            # pyrefly: ignore [bad-assignment]
            outer_stride = outer_stride if outer_stride is not None else t.stride

            if symbolic_context is not None and not isinstance(
                symbolic_context, SubclassSymbolicContext
            ):
                raise AssertionError(
                    f"Expected SubclassSymbolicContext or None, got {type(symbolic_context)}"
                )

            if source is None:
                raise AssertionError("source must not be None")
            sub = self._empty_create_subclass(
                t,
                # pyrefly: ignore[bad-argument-type]
                outer_size,
                # pyrefly: ignore[bad-argument-type]
                outer_stride,
                shape_env,
                symbolic_context,
                callback,
                source,
            )

            # NB: Purposefully guard here to simplify the inner / outer symbols.
            # Using sym_eq() for symbolic comparison can result in an expression that's too
            # difficult to guard on, so we use == here.
            if sub.shape != outer_size:
                raise AssertionError(
                    f"Expected return value from {t.type}__tensor_unflatten__() to have "
                    f"shape equal to {outer_size}, but got: {sub.shape}"
                )
            if sub.stride() != outer_stride:
                raise AssertionError(
                    f"Expected return value from {t.type}__tensor_unflatten__() to have "
                    f"stride equal to {outer_stride}, but got: {sub.stride()}"
                )

            return sub

        # Returns an all-dynamic symbolic context used for metafying the given tensor with
        # fully dynamic dims. This is useful when fake-ifying intermediate tensors in
        # closed-over ViewFunc state, as we don't have symbolic contexts for them, but we
        # don't want to over-specialize during view replay.
        def all_dynamic_symbolic_context(
            t: MetaTensorDesc[Any],
            source: torch._guards.Source,
            shape_env: torch.fx.experimental.symbolic_shapes.ShapeEnv | None,
            callback: _MetaTensorCallback[_TensorT],
        ) -> torch.fx.experimental.symbolic_shapes.SymbolicContext:
            from torch._dynamo.source import AttrSource
            from torch.fx.experimental.symbolic_shapes import (
                DimDynamic,
                StatelessSymbolicContext,
                SubclassSymbolicContext,
            )

            view_base_context: (
                torch.fx.experimental.symbolic_shapes.SymbolicContext | None
            ) = None
            if t.is_view:
                if t.base is None:
                    raise AssertionError("t.base must not be None for view tensor")
                view_base_context = all_dynamic_symbolic_context(
                    t.base, AttrSource(source, "_base"), shape_env, callback
                )

            t_symbolic_context: torch.fx.experimental.symbolic_shapes.SymbolicContext
            t_dynamic_sizes = [DimDynamic.DYNAMIC] * t.ndim
            if t.is_traceable_wrapper_subclass:
                if t.attrs is None:
                    raise AssertionError("t.attrs must not be None for subclass")
                inner_contexts: dict[
                    str, torch.fx.experimental.symbolic_shapes.SymbolicContext
                ] = {}
                for attr, inner in t.attrs.items():
                    if not isinstance(attr, str):
                        raise AssertionError(
                            f"Expected attr to be str, got {type(attr)}"
                        )
                    inner_contexts[attr] = all_dynamic_symbolic_context(
                        inner, AttrSource(source, attr), shape_env, callback
                    )
                t_symbolic_context = SubclassSymbolicContext(
                    dynamic_sizes=t_dynamic_sizes,
                    constraint_sizes=[None] * t.ndim,
                    inner_contexts=inner_contexts,  # type: ignore[arg-type]
                    tensor_source=source,
                    view_base_context=view_base_context,
                )
            else:
                t_symbolic_context = StatelessSymbolicContext(
                    dynamic_sizes=t_dynamic_sizes,
                    constraint_sizes=[None] * t.ndim,
                    view_base_context=view_base_context,
                )

            return t_symbolic_context

        # Returns a fake-ified version of an input view tensor t, given an already fake-ified
        # base. At a high level, we want two things:
        #   1. fake_t should have the same view relationship to the given fake base as the
        #      input t has to its _base.
        #   2. fake_t should have symbolic sizes / strides / storage offset according to the
        #      appropriate symbolic context (i.e. from the automatic dynamic algorithm).
        #
        # We currently take different strategies across view types:
        #   * For dense -> dense views, accomplish both (1) and (2) simultaneously via an
        #     as_strided() call on the fake-ified base, passing symbolic metadata.
        #   * For views involving subclasses, perform view replay using view funcs to
        #     achieve (1). It's necessary for (2) to swap out any closed-over state in
        #     the view funcs with symbolicized SymInts and fake-ified tensors. Doing this
        #     avoids specialization (and thus over-eager simplification of symbols) that
        #     could occur during view replay on the fake-ified base.
        #
        # Examples:
        #   * t.unsqueeze(-1) with dense t is a dense -> dense view. It can be modeled
        #     with an as_strided() call on the fake base passing symbolic metadata.
        #   * sub.select(dim=0, index=3) is a subclass -> subclass view. The index arg
        #     is made symbolic to avoid invalid specialization and view replay is then
        #     done to reconstruct the view.
        #   * _nested_from_jagged(values, offsets) is a dense -> subclass view
        #     that returns a subclass instance from a dense values tensor. The offsets
        #     tensor is closed over in the view func, as it can be considered view metadata.
        #     First, the offsets tensor is fake-ified according to the inner symbolic
        #     context and with the correct relationship to the outer size / stride metadata.
        #     Then view replay is done, swapping in the fake offsets so the view replay output
        #     is fully fake with no invalid specialization.
        def view_from_base(
            base: _TensorT,
            t: MetaTensorDesc[Any],
            shape_env: torch.fx.experimental.symbolic_shapes.ShapeEnv
            | None = shape_env,
        ) -> _TensorT:
            with enable_python_dispatcher():
                # fake-ify t's metadata according to the outer symbolic context
                (sizes, strides, storage_offset) = sym_sizes_strides_storage_offset(
                    t, source
                )
                if (
                    not t.is_traceable_wrapper_subclass
                    and not is_traceable_wrapper_subclass(base)
                ):
                    # as_strided() can't change dtype, so convert the base first.
                    # The view replay path below must not do this: the view func
                    # (e.g. view_as_real) already replays the dtype change.
                    def is_c_of_r(
                        complex_dtype: torch.dtype, real_dtype: torch.dtype
                    ) -> bool:
                        return (
                            utils.is_complex_dtype(complex_dtype)
                            and utils.corresponding_real_dtype(complex_dtype)
                            == real_dtype
                        )

                    # Native fallback conversion excludes Fake, but dtype conversion
                    # and view replay (below) need fake dispatch to wrap their Meta outputs.
                    with (
                        torch._C._SetExcludeDispatchKeyGuard(
                            torch._C.DispatchKey.Fake, False
                        )
                        if self.cpp_fakes
                        else contextlib.nullcontext()
                    ):
                        if base.dtype == t.dtype:
                            pass
                        elif is_c_of_r(base.dtype, t.dtype):
                            base = self._checked_cast_tensor_t(torch.view_as_real(base))
                        elif is_c_of_r(t.dtype, base.dtype):
                            base = self._checked_cast_tensor_t(
                                torch.view_as_complex(base)
                            )
                        else:
                            # This is not guaranteed to succeed.  If it fails, it
                            # means there is another dtype-converting view function
                            # that hasn't been handled here
                            base = self._checked_cast_tensor_t(base.view(t.dtype))

                    # Dense -> Dense view case uses as_strided() to construct view relationship.
                    # TODO: Change this logic to use view replay for consistency?
                    with maybe_suppress():
                        return self._checked_cast_tensor_t(
                            base.as_strided(sizes, strides, storage_offset)
                        )

                from torch._dynamo.source import EphemeralSource
                from torch.fx.experimental.symbolic_shapes import (
                    StatelessSymbolicContext,
                    sym_eq,
                )

                def symint_visitor_fn(s: int) -> IntLikeType:
                    nonlocal symbolic_context
                    from torch.fx.experimental.symbolic_shapes import DimDynamic

                    all_static_sizes = (
                        symbolic_context is not None
                        and isinstance(symbolic_context, StatelessSymbolicContext)
                        and all(
                            x is DimDynamic.STATIC
                            for x in symbolic_context.dynamic_sizes
                        )
                    )
                    # Can't just rely on shape env being None - dynamo always initializes it
                    if all_static_sizes or shape_env is None:
                        return s

                    # NB: The symbol here is expected to be simplified out because we a priori
                    # allocate inner and outer symbols according to the appropriate symbolic
                    # contexts and prefer those over this symbol during symbol simplification
                    # (via usage of EphemeralSource below). This -shouldn't- happen, but if
                    # this symbol somehow leaks out beyond the view tensor's shape metadata, our
                    # assumption of it being simplified out will fail and it may be guarded on,
                    # which will hard error.
                    sym_source = EphemeralSource("symint_visitor_fn")

                    symbol = shape_env.create_symbol(s, sym_source, positive=None)
                    return shape_env.create_symintnode(
                        symbol, hint=s, source=sym_source
                    )

                real_to_fake_mapping = {}
                if t.is_traceable_wrapper_subclass:
                    if t.attrs is None:
                        raise AssertionError("t.attrs must not be None for subclass")
                    # NB: t.ctx could be None if the subclass in question has no
                    # meaningful context
                    if t.type is None:
                        raise AssertionError("t.type must not be None for subclass")

                    # Fake-ify t naively here; this is only done so we can get fake-ified inner
                    # tensors with the correct relationships to the outer sizes / strides for use
                    # in view replay. It's done beforehand here because it's not easy to do when
                    # visiting tensors one-by-one during view replay.
                    #
                    # Example:
                    #   Consider a Dense -> NJT view. NJT has (values, offsets) components and we
                    #   want a view of values with the offsets closed over. As the offsets component
                    #   is needed to describe the output view, it's important that it's fakeified
                    #   correctly.
                    fake_t: _TensorT = empty_create_subclass(
                        t, outer_size=sizes, outer_stride=strides
                    )
                    attrs, _ = fake_t.__tensor_flatten__()  # type: ignore[attr-defined]
                    for attr in attrs:
                        if attr in t.attrs:
                            real_to_fake_mapping[t.attrs[attr].id] = getattr(
                                fake_t, attr
                            )

                def tensor_visitor_fn(
                    visited_t: torch.Tensor,
                    # These arguments are never passed, we just use them to close
                    # over these relevant values
                    shape_env: torch.fx.experimental.symbolic_shapes.ShapeEnv
                    | None = shape_env,
                    callback: _MetaTensorCallbackOptDevice[_TensorT] = callback,
                ) -> torch.Tensor:
                    # It's possible to close over an undefined tensor (e.g. NJT's lengths).
                    if visited_t is None:
                        # pyrefly: ignore [bad-return]
                        return None

                    # NB: visited_t being a Tensor here is very naughty!  Should
                    # have already been described

                    # Fake inner tensors of view subclasses will come from the mapping built above.
                    visited_id = self.describer.get_tensor_id(visited_t)
                    fake_visited_t = real_to_fake_mapping.get(visited_id)
                    if fake_visited_t is not None:
                        return fake_visited_t

                    visited_desc = self.describer.describe_tensor(visited_t)

                    # For other closed-over tensor state, fake-ify it as all dynamic with an
                    # ephemeral source. This avoids invalid specialization during view replay.
                    # If we find that in practice the usage of ephemeral sources isn't enough
                    # to guarantee that we don't have guards on these symbols, we may need to
                    # explicitly suppress guards (as is done for _base in the dense -> dense
                    # view case).
                    temp_source = EphemeralSource("tensor_visitor_fn")
                    return self.meta_tensor(
                        visited_desc,
                        shape_env,
                        callback,
                        temp_source,
                        all_dynamic_symbolic_context(
                            visited_desc, temp_source, shape_env, callback
                        ),
                    )

                # Replay the view, swapping out any non-symbolic SymInts or real tensors
                # for symbolic SymInts or fake tensors.
                if t.view_func is None:
                    raise AssertionError("t.view_func must not be None for view replay")
                # NB: we do NOT suppress guards here, we need to remove ephemeral
                # sources
                with (
                    torch._C._SetExcludeDispatchKeyGuard(
                        torch._C.DispatchKey.Fake, False
                    )
                    if self.cpp_fakes
                    else contextlib.nullcontext()
                ):
                    fake_t = t.view_func.apply(
                        t,
                        base,
                        # pyrefly: ignore[bad-argument-type]
                        symint_visitor_fn,
                        tensor_visitor_fn,
                    )

                # Ensure the output has symbolic shapes according to the outer symbolic context.
                # These checks should simplify out any symbols created for closed-over view func
                # SymInts.
                torch._check(sym_eq(fake_t.size(), sizes))
                torch._check(sym_eq(fake_t.stride(), strides))
                torch._check(sym_eq(fake_t.storage_offset(), storage_offset))
                return fake_t

        if self.get_tensor_memo(t) is None:
            GRAD_TENSOR_SENTINEL_VALUE = -2

            with torch.inference_mode(t.is_inference):
                if t.is_sparse:
                    is_leaf = t.is_leaf

                    sparse_size = sym_sparse_sizes(t, source, symbolic_context)
                    if t.sparse_dim is None:
                        raise AssertionError("t.sparse_dim must not be None")
                    if t.dense_dim is None:
                        raise AssertionError("t.dense_dim must not be None")

                    # The lambda function below is similar to
                    # `t.to(device='meta')` except the latter
                    # preserves nnz value
                    r = callback(
                        lambda: torch.ops.aten._sparse_coo_tensor_with_dims_and_tensors(
                            t.sparse_dim,
                            t.dense_dim,
                            sparse_size,
                            torch.empty(
                                (t.sparse_dim, 0),
                                dtype=torch.int64,
                                device="meta",
                            ),
                            torch.empty(
                                (0, *sparse_size[t.sparse_dim :]),
                                dtype=t.dtype,
                                device="meta",
                            ),
                            dtype=t.dtype,
                            layout=torch.sparse_coo,
                            device="meta",
                            is_coalesced=t.is_coalesced,
                        )
                    )
                    if self.copy_data:
                        # Pray that sparse clone doesn't lose information
                        if t.data is None:
                            raise AssertionError(
                                "t.data must not be None when copy_data is True"
                            )
                        with torch.no_grad(), no_dispatch():
                            if not is_fake_tensor(r):
                                raise AssertionError("Expected r to be a FakeTensor")
                            maybe_set_real_tensor(r, _safe_clone(t.data))
                    if not safe_is_leaf(r):
                        raise AssertionError(
                            "the callback you passed in doesn't detach"
                        )
                    # Note [is_coalesced is dispatched]
                    # Strangely enough, is_coalesced() is a dispatched operator,
                    # which means that it will get caught by fake tensor mode.
                    # Ordinarily this would error, but there's some logic in
                    # fake tensor ensure this doesn't happen.
                    r._coalesced_(bool(t.is_coalesced))
                    if t.requires_grad:
                        r.requires_grad = True
                    if t.requires_grad and not is_leaf:
                        # This should probably use DelayedError,
                        # but clone is fine for now for sparse tensors.
                        # (DelayedError does not work for sparse because it causes
                        # the Fake sparse tensor to "lose" its fakeness)
                        r = self._checked_cast_tensor_t(r.clone())
                        with torch.enable_grad():
                            r._coalesced_(bool(t.is_coalesced))
                elif is_sparse_compressed_layout(t.layout):
                    is_leaf = t.is_leaf

                    if t.layout in {torch.sparse_bsr, torch.sparse_bsc}:
                        if t.sparse_dim is None:
                            raise AssertionError(
                                "t.sparse_dim must not be None for sparse block layout"
                            )
                        if t.dense_dim is None:
                            raise AssertionError(
                                "t.dense_dim must not be None for sparse block layout"
                            )
                        if t.values is None:
                            raise AssertionError(
                                "t.values must not be None for sparse block layout"
                            )
                        batch_dim = t.ndim - t.sparse_dim - t.dense_dim
                        blocksize = t.values.shape[batch_dim + 1 : batch_dim + 3]
                    else:
                        blocksize = ()
                    if t.layout in {torch.sparse_csr, torch.sparse_bsr}:
                        if t.crow_indices is None:
                            raise AssertionError(
                                "t.crow_indices must not be None for sparse csr/bsr layout"
                            )
                        index_dtype = t.crow_indices.dtype
                    else:
                        if t.ccol_indices is None:
                            raise AssertionError(
                                "t.ccol_indices must not be None for sparse csc/bsc layout"
                            )
                        index_dtype = t.ccol_indices.dtype

                    r = callback(
                        lambda: torch.ops.aten._sparse_compressed_tensor_with_dims(
                            0,
                            t.dense_dim,
                            t.shape,
                            blocksize,
                            index_dtype,
                            layout=t.layout,
                            dtype=t.dtype,
                            device="meta",
                        )
                    )
                    if self.copy_data:
                        # Pray sparse clone doesn't lose information
                        if t.data is None:
                            raise AssertionError(
                                "t.data must not be None when copy_data is True"
                            )
                        with torch.no_grad(), no_dispatch():
                            if not is_fake_tensor(r):
                                raise AssertionError("Expected r to be a FakeTensor")
                            maybe_set_real_tensor(r, _safe_clone(t.data))
                    if not safe_is_leaf(r):
                        raise AssertionError(
                            "the callback you passed in doesn't detach"
                        )
                    if t.requires_grad:
                        r.requires_grad = True
                    if t.requires_grad and not is_leaf:
                        r = self._backward_error(r)
                elif t.is_nested and not t.is_traceable_wrapper_subclass:
                    # TODO: Handle this better in Dynamo?
                    # There are checks there now, but this can still be triggered by a dense
                    # tensor graph input that is a view of a strided NT.
                    from torch._dynamo.exc import unimplemented

                    # NOTE this graph break will NOT be present in Dynamo's graph break registry
                    unimplemented(
                        gb_type="attempted to apply meta conversion to strided nested tensor",
                        context=str(t),
                        explanation="This is not supported.",
                        hints=[],
                    )
                elif t.is_mkldnn:
                    is_leaf = t.is_leaf
                    (
                        sizes,
                        strides,
                        _storage_offset,
                    ) = sym_sizes_strides_storage_offset(t, source)
                    # TODO: This doesn't seem right, where's the MKLDNN'ness
                    # lol
                    r = callback(
                        lambda: torch.empty_strided(
                            sizes, strides, dtype=t.dtype, device="meta"
                        )
                    )
                    if self.copy_data:
                        with torch.no_grad(), no_dispatch():
                            if t.size is None:
                                raise AssertionError(
                                    "t.size must not be None when copy_data is True"
                                )
                            if t.stride is None:
                                raise AssertionError(
                                    "t.stride must not be None when copy_data is True"
                                )
                            if not is_fake_tensor(r):
                                raise AssertionError("Expected r to be a FakeTensor")
                            real_tensor = torch.empty_strided(
                                t.size, t.stride, dtype=t.dtype, device=t.device
                            )
                            maybe_set_real_tensor(r, real_tensor)
                            if t.data is None:
                                raise AssertionError(
                                    "t.data must not be None when copy_data is True"
                                )
                            _safe_copy(real_tensor, t.data)
                    if not safe_is_leaf(r):
                        raise AssertionError(
                            "the callback you passed in doesn't detach"
                        )
                    if t.requires_grad:
                        r.requires_grad = True
                    if t.requires_grad and not is_leaf:
                        r = self._backward_error(r)
                elif t.is_functorch_wrapped:
                    if t.is_view:
                        from torch._dynamo.exc import unimplemented

                        unimplemented(
                            gb_type="attempted to apply meta conversion to view functorch tensor",
                            context=str(t),
                            explanation="This is not supported.",
                            hints=[],
                        )

                    # Wraps a functorch tensor class (BatchedTensor, GradTrackingTensor)
                    # in a FakeTensor
                    def _to_fake_tensor(t: MetaTensorDesc[Any]) -> _TensorT:
                        # TODO: why aren't the recursive calls going to
                        # meta_tensor
                        r: _TensorT
                        if t.is_batchedtensor:
                            if t.unwrapped is None:
                                raise AssertionError(
                                    "t.unwrapped must not be None for batchedtensor"
                                )
                            if t.level is None:
                                raise AssertionError(
                                    "t.level must not be None for batchedtensor"
                                )
                            if t.bdim is None:
                                raise AssertionError(
                                    "t.bdim must not be None for batchedtensor"
                                )
                            ft = _to_fake_tensor(t.unwrapped)
                            lvl = t.level
                            bdim = t.bdim
                            # You cannot create functorch tensors without
                            # having the ambient funtorch interpreter stack
                            # available, as the level refers to things in the
                            # stack
                            with torch._functorch.pyfunctorch.temporarily_restore_interpreter_stack(
                                t.functorch_stack
                            ):
                                r = self._checked_cast_tensor_t(
                                    _add_batch_dim(ft, bdim, lvl)
                                )
                        elif t.is_gradtrackingtensor:
                            if t.unwrapped is None:
                                raise AssertionError(
                                    "t.unwrapped must not be None for gradtrackingtensor"
                                )
                            if t.level is None:
                                raise AssertionError(
                                    "t.level must not be None for gradtrackingtensor"
                                )
                            disable_functorch = torch._C._DisableFuncTorch
                            with disable_functorch():
                                ft = _to_fake_tensor(t.unwrapped)
                            lvl = t.level
                            if lvl == GRAD_TENSOR_SENTINEL_VALUE:
                                r = ft
                            else:
                                with torch._functorch.pyfunctorch.temporarily_restore_interpreter_stack(
                                    t.functorch_stack
                                ):
                                    r = self._checked_cast_tensor_t(
                                        torch._C._functorch._wrap_for_grad(ft, lvl),
                                    )

                            is_leaf = t.is_leaf
                            if t.requires_grad and safe_is_leaf(r):
                                r.requires_grad = True
                            elif t.requires_grad and not is_leaf:
                                r = self._backward_error(r)
                        elif t.is_functional:
                            if t.unwrapped is None:
                                raise AssertionError(
                                    "t.unwrapped must not be None for functional tensor"
                                )
                            if t.current_level is None:
                                raise AssertionError(
                                    "t.current_level must not be None for functional tensor"
                                )
                            ft = self.meta_tensor(
                                t.unwrapped,
                                shape_env,
                                callback,
                                # NB: reuse these exactly, we treat the
                                # functional tensor as "invisible".
                                # TODO: Actually this all probably doesn't
                                # work, take a closer look.
                                source,
                                symbolic_context,
                            )
                            r = self._checked_cast_tensor_t(
                                _wrap_functional_tensor(ft, t.current_level),
                            )
                            # TODO: is_leaf/requires_grad?
                        else:
                            if t.stride is None:
                                raise AssertionError("t.stride must not be None")

                            sizes = t.size
                            strides = t.stride
                            r = callback(
                                lambda: torch.empty_strided(
                                    sizes,
                                    strides,
                                    dtype=t.dtype,
                                    device="meta",
                                ),
                                # device="meta",
                            )
                            if self.copy_data:
                                with torch.no_grad(), no_dispatch():
                                    real_tensor = torch.empty_strided(
                                        t.size,
                                        t.stride,
                                        dtype=t.dtype,
                                        device=t.device,
                                    )
                                    maybe_set_real_tensor(r, real_tensor)
                                    if t.data is None:
                                        raise AssertionError(
                                            "t.data must not be None when copy_data is True"
                                        )
                                    _safe_copy(real_tensor, t.data)
                        # pyrefly: ignore [bad-return]
                        return r

                    r = _to_fake_tensor(t)

                elif t.is_functional and t.device.type not in ["xla", "lazy"]:
                    if t.unwrapped is None:
                        raise AssertionError(
                            "t.unwrapped must not be None for functional tensor"
                        )
                    if t.is_functorch_wrapped:  # handled above
                        raise AssertionError(
                            "Expected non-functorch wrapped functional tensor"
                        )
                    unwrapped = self.meta_tensor(
                        t.unwrapped,
                        shape_env,
                        callback,
                        source,
                        symbolic_context,
                    )
                    r = self._checked_cast_tensor_t(
                        torch._to_functional_tensor(unwrapped)
                    )
                    torch._mirror_autograd_meta_to(t.autograd_meta_from, r)  # type: ignore[attr-defined]

                elif t.is_view:
                    # Construct views in two steps: recursively meta-fy their
                    # base, and then create view(s) off that.  NB: doing it
                    # directly from storage is WRONG because this won't cause
                    # version counters to get shared.

                    if t.base is None:
                        raise AssertionError("t.base must not be None for view tensor")

                    base_symbolic_context = None
                    if shape_env and symbolic_context is not None:
                        from torch.fx.experimental.symbolic_shapes import (
                            StatelessSymbolicContext,
                        )

                        if not isinstance(symbolic_context, StatelessSymbolicContext):
                            raise AssertionError(
                                f"Expected StatelessSymbolicContext, got {type(symbolic_context)}"
                            )
                        # NB: This should generally be set when the input is a view,
                        # but the exception right now is for fake-ifying grads, which is
                        # a work in progress.
                        if symbolic_context.view_base_context is not None:
                            base_symbolic_context = symbolic_context.view_base_context

                    # We don't track the example values of base tensors.
                    # Allocation of unbacked symbols can happen when mark_unbacked
                    # is called on a base tensor that have unbacked_indices.
                    with (
                        shape_env.ignore_fresh_unbacked_symbols()
                        if shape_env
                        else contextlib.nullcontext()
                    ):
                        base = self.meta_tensor(
                            t.base,
                            shape_env,
                            callback,
                            torch._dynamo.source.AttrSource(source, "_base"),
                            base_symbolic_context,
                        )

                    # In some situations, MetaConverter may be called in a
                    # context where autograd is disabled.  For the _is_view
                    # assert to pass, we have to setup the autograd view
                    # metadata anyway.  Do this by reenabling the
                    # ADInplaceOrView key.  This is kind of a hack.
                    old_exclude = torch._C._dispatch_tls_is_dispatch_key_excluded(
                        torch._C.DispatchKey.ADInplaceOrView
                    )
                    torch._C._dispatch_tls_set_dispatch_key_excluded(
                        torch._C.DispatchKey.ADInplaceOrView, False
                    )
                    try:
                        # This is very tricky.  Naively, you might expect this
                        # to hold:
                        #
                        #   if t.requires_grad and not safe_is_leaf(t)
                        #       assert t._base.requires_grad
                        #
                        # But it's not true!  As you can see in the following
                        # program:
                        #
                        #   x = torch.zeros(4)
                        #   y = x.view(1, 4)
                        #   y.requires_grad = True
                        #   z = y.view(1, 1, 4)
                        #   assert z._base is x
                        #
                        # So we may have to do *two* views out of the base to
                        # recreate this situation.
                        if t.is_leaf:
                            # Leaf views that track view metadata are created by
                            # creating a view inside a no_grad block
                            with torch.no_grad():
                                r = view_from_base(base, t)
                            # As it's a leaf, we can directly assign requires_grad
                            r.requires_grad = t.requires_grad
                        else:
                            if t.base.requires_grad == t.requires_grad:
                                # Easy case, just run the view op
                                with torch.enable_grad():
                                    r = view_from_base(base, t)

                                # NB: We don't actually faithfully replicate
                                # autograd connectivity, but that doesn't matter
                                # today. See following for more info:
                                # https://gist.github.com/soulitzer/e03f015b314c3f5fcf80888c69390913
                            else:
                                # Obscure case.  Create a leaf view and give it the
                                # correct requires_grad, then do the final view.
                                # NB: Can't have a non-leaf without requiring grad!
                                if not t.requires_grad:
                                    raise AssertionError(
                                        "t.requires_grad must be True for non-leaf view"
                                    )
                                with torch.no_grad(), enable_python_dispatcher():
                                    mid = self._checked_cast_tensor_t(
                                        base.view(base.shape)
                                    )
                                mid.requires_grad = t.requires_grad
                                with torch.enable_grad():
                                    r = view_from_base(mid, t)
                        # The CreationMeta influences whether or not inplace
                        # mutation is an error or not.  So we need to make
                        # sure we properly propagate this as well.
                        if t.creation_meta is None:
                            raise AssertionError(
                                "t.creation_meta must not be None for view tensor"
                            )
                        torch._C._autograd._set_creation_meta(r, t.creation_meta)
                    finally:
                        torch._C._dispatch_tls_set_dispatch_key_excluded(
                            torch._C.DispatchKey.ADInplaceOrView, old_exclude
                        )

                    maybe_set_fake_device(r, t.device)

                else:
                    is_leaf = t.is_leaf

                    # Graph-Break for wrapped tensors
                    if (
                        not (t.is_batchedtensor or t.is_gradtrackingtensor)
                        and t.is_functorch_wrapped
                    ) or t.is_legacy_batchedtensor:
                        # pyrefly: ignore [bad-return]
                        return NotImplemented

                    (
                        sizes,
                        strides,
                        storage_offset,
                    ) = sym_sizes_strides_storage_offset(t, source, symbolic_context)

                    # If we have a subclass that desugars into dense tensors,
                    # perform our callback on each inner tensor.
                    if t.is_traceable_wrapper_subclass:
                        r = empty_create_subclass(
                            t, outer_size=sizes, outer_stride=strides
                        )
                    else:
                        r = callback(
                            lambda: torch.empty_strided(
                                sizes,
                                strides,
                                dtype=t.dtype,
                                device="meta",
                            )
                        )
                        if self.copy_data:
                            with torch.no_grad(), no_dispatch():
                                if t.size is None:
                                    raise AssertionError(
                                        "t.size must not be None when copy_data is True"
                                    )
                                if t.stride is None:
                                    raise AssertionError(
                                        "t.stride must not be None when copy_data is True"
                                    )
                                if not is_fake_tensor(r):
                                    raise AssertionError(
                                        "Expected r to be a FakeTensor"
                                    )
                                real_tensor = torch.empty_strided(
                                    t.size, t.stride, dtype=t.dtype, device=t.device
                                )
                                maybe_set_real_tensor(r, real_tensor)
                                _safe_copy(real_tensor, t.data)

                    if not safe_is_leaf(r):
                        raise AssertionError(
                            "the callback you passed in doesn't detach"
                        )
                    if t.requires_grad:
                        r.requires_grad = t.requires_grad
                        if not is_leaf:
                            # Fake up some autograd history.
                            # Note: we *used* to call .clone() here to mock up some autograd history.
                            # This is bad for subclasses.
                            # Consider the case where you have a wrapper subclass that is contiguous,
                            # but its inner tensor is noncontiguous().
                            # .clone() (or other ops) will have the side effect of changing
                            # the metadata of the inner tensor.
                            # So instead, we now have a dedicated fn to set autograd history,
                            # without inadvertently changing other metadata.
                            # pyrefly: ignore [bad-argument-type]
                            r = self._backward_error(r)

                    # Storage aliasing for traceable wrapper subclasses is tracked
                    # through their inner tensors. Memoizing the wrapper placeholder
                    # storage can later force a cross-device set_ on the wrapper.
                    if not t.is_traceable_wrapper_subclass:
                        s = t.storage
                        if s is None:
                            raise AssertionError("t.storage must not be None")
                        from torch.fx.experimental.symbolic_shapes import (
                            guard_or_false,
                            sym_eq,
                        )

                        storage_needs_resize = False
                        source_storage_size = s.size
                        source_storage_is_zero = (
                            isinstance(source_storage_size, int)
                            and source_storage_size == 0
                        )
                        if not r.is_nested:
                            r_storage = r.untyped_storage()
                            r_storage_size = r_storage.size()
                            if isinstance(r_storage_size, int) and isinstance(
                                source_storage_size, int
                            ):
                                storage_needs_resize = (
                                    source_storage_size != 0
                                    and r_storage_size < source_storage_size
                                )
                        if s.id not in self.storage_memo and (
                            r.is_nested
                            or (
                                guard_or_false(sym_eq(r.stride(), strides))
                                and guard_or_false(r.storage_offset() == storage_offset)
                            )
                        ):
                            if not r.is_nested:
                                # The freshly allocated tensor storage can stand in
                                # for the source storage only if it covers the whole
                                # storage. Parameters made from views are not
                                # autograd views, but can still share a larger
                                # storage with later parameters. Leave symbolic
                                # sizes alone; this preserves the fast path for
                                # dynamic inputs without adding storage-size guards.
                                # Zero-sized source storages are handled by the
                                # resize_(0) below.
                                if storage_needs_resize:
                                    r.untyped_storage().resize_(s.size)
                            # You're normal and happy, install the fresh storage into the memo
                            self.set_storage_memo(s, r.untyped_storage())
                            if self.copy_data:
                                if not is_fake_tensor(r):
                                    raise AssertionError(
                                        "Expected r to be a FakeTensor"
                                    )
                                r_real_tensor = maybe_get_real_tensor(r)
                                if r_real_tensor is None:
                                    raise AssertionError(
                                        "r.real_tensor must not be None when copy_data is True"
                                    )
                                if source_storage_is_zero:
                                    _set_real_storage(
                                        r.untyped_storage(),
                                        r_real_tensor.untyped_storage(),
                                    )
                                else:
                                    if t.size is None:
                                        raise AssertionError(
                                            "t.size must not be None when copy_data is True"
                                        )
                                    if t.stride is None:
                                        raise AssertionError(
                                            "t.stride must not be None when copy_data is True"
                                        )
                                    if t.data is None:
                                        raise AssertionError(
                                            "t.data must not be None when copy_data is True"
                                        )
                                    with torch.no_grad(), no_dispatch():
                                        real_storage = _clone_real_storage_from_tensor(
                                            t.data
                                        )
                                        _set_real_storage(
                                            r.untyped_storage(), real_storage
                                        )
                                        r_real_tensor.set_(
                                            real_storage,
                                            t.storage_offset,
                                            t.size,
                                            t.stride,
                                        )
                        else:
                            # You're in crazy town; somehow you gave us a tensor
                            # that wasn't a view, but had nonzero storage offset,
                            # nontrivial strides (such that clone() couldn't
                            # preserve them), or already aliases with another
                            # tensor's storage.  The most typical way to end
                            # up here is with set_.  So use set_ to bludgeon this
                            # in.
                            r_s = self.meta_storage(s, callback=callback)
                            # NB: In principle, this should always work, but there
                            # is some subtle difference in the autograd metadata
                            # that means we will backprop the set_ call, even if
                            # r is declared as an input to grad.
                            # See https://github.com/pytorch/pytorch/issues/87956
                            # for the reproducer.
                            # NB: The in_kernel_invocation_manager here is necessary
                            # for fake tensor.  If we run the set_ call with fake
                            # tensor on, r will improperly report that it is NOT a
                            # meta tensor but a cpu tensor, and then the set_ call
                            # will fail due to device mismatch.  no_dispatch() is
                            # not enough, because the fake tensor will still claim
                            # to be a CPU tensor and you'll end up in the CPU
                            # kernel.  Arguably this is a hack; a cleaner way to
                            # solve this is to have a FakeStorage concept which
                            # would report it's CPU device--no problem now!  But
                            # this is difficult to do because we don't have storage
                            # subclasses.  Relevant test is
                            # DynamicShapesFunctionTests::test_add_dynamic_shapes in
                            # test/dynamo/test_dynamic_shapes.py
                            maybe_fake_mgr: AbstractContextManager[None] = (
                                contextlib.nullcontext()
                            )
                            from torch._subclasses.fake_tensor import (
                                in_kernel_invocation_manager,
                            )

                            mb_fake_mode = maybe_get_fake_mode(r)
                            if mb_fake_mode is not None:
                                maybe_fake_mgr = in_kernel_invocation_manager(
                                    mb_fake_mode
                                )
                            with torch.no_grad(), maybe_suppress():
                                with maybe_fake_mgr:
                                    r.set_(r_s, storage_offset, sizes, strides)
                                if self.copy_data:
                                    with torch.no_grad(), no_dispatch():
                                        if not is_fake_tensor(r):
                                            raise AssertionError(
                                                "Expected r to be a FakeTensor"
                                            )
                                        r_real_tensor = maybe_get_real_tensor(r)
                                        if r_real_tensor is None:
                                            raise AssertionError(
                                                "r.real_tensor must not be None when copy_data is True"
                                            )
                                        if t.stride is None:
                                            raise AssertionError(
                                                "t.stride must not be None when copy_data is True"
                                            )
                                        r_real_tensor.set_(
                                            _get_real_storage(r_s),
                                            t.storage_offset,
                                            t.size,
                                            t.stride,
                                        )

                if t.grad is not None:
                    from torch._dynamo.source import AttrSource

                    grad_source = AttrSource(source, "grad")
                    grad_symbolic_context = symbolic_context

                    # The param's symbolic_context may be incompatible with the
                    # grad when they have different view base dimensionalities.
                    # This happens in FSDP2 where param._local_tensor is a view
                    # of an N-D padded base but grad._local_tensor is a view of
                    # a 1-D flat gradient buffer.  Build a fresh context only in
                    # that case to preserve FX graph cache consistency.
                    if shape_env is not None and symbolic_context is not None:
                        if not _grad_context_compatible(symbolic_context, t.grad):
                            grad_symbolic_context = all_dynamic_symbolic_context(
                                t.grad, grad_source, shape_env, callback
                            )

                    # pyrefly: ignore [unbound-name]
                    r.grad = self.meta_tensor(
                        t.grad,
                        shape_env,
                        callback,
                        grad_source,
                        grad_symbolic_context,
                    )
                # pyrefly: ignore [unbound-name]
                torch._C._set_conj(r, t.is_conj)
                # pyrefly: ignore [unbound-name]
                torch._C._set_neg(r, t.is_neg)
            # This can be skipped if necessary for performance reasons
            skip_leaf = (
                t.is_gradtrackingtensor and t.level == GRAD_TENSOR_SENTINEL_VALUE
            )
            # pyrefly: ignore [unbound-name]
            assert_metadata_eq(assert_eq, t, r, skip_symbolic=True, skip_leaf=skip_leaf)
            # Thanks to storage resizing, it's possible to end up with a tensor
            # that advertises a real size, but has a storage that actually has zero bytes.
            # Need to reflect this in the generated FakeTensor.
            from torch.fx.experimental.symbolic_shapes import guard_or_false

            if t.storage is not None and guard_or_false(t.storage.size == 0):
                # pyrefly: ignore [unbound-name]
                r.untyped_storage().resize_(0)

            if t.is_parameter:
                # pyrefly: ignore [unbound-name]
                r._is_param = True

            # See Note: [Creating symbolic nested int]
            if t.nested_int is not None:
                # pyrefly: ignore [unbound-name]
                if not is_python_fake_tensor(r):
                    raise RuntimeError(
                        "Symbolic nested ints require a Python FakeTensor"
                    )
                # pyrefly: ignore [unbound-name]
                r.nested_int_memo = r.fake_mode.create_symbolic_nested_int(
                    nt_tensor_id=t.nested_int
                )

            # pyrefly: ignore [bad-argument-type, unbound-name]
            self.set_tensor_memo(t, r)

        return self._checked_get_tensor_memo(t)

    def __call__(
        self,
        t: torch.Tensor,
        shape_env: ShapeEnv | None = None,
        *,
        callback: _MetaTensorCallback[_TensorT] | None = None,
        source: Source | None = None,
        symbolic_context: SymbolicContext | None = None,
        # Controls whether or not we should dump the tensor metadata to structured logs
        # when source is not None.  Because we refakify after Dynamo is done,
        # we don't want to dump info again from AOTAutograd, it is redundant.
        trace: bool = True,
    ) -> _TensorT:
        callback_: _MetaTensorCallback[_TensorT]
        if callback is None:
            callback_ = self._identity_callable
        else:
            callback_ = callback
        # TODO: zero tensors?  We appear to have eliminated them by
        # excluding complex for now

        # Filter out cases we don't support
        # TODO: This can probably be simplified quite a bit
        if isinstance(t, torch.Tensor):
            if (
                # Lazy tensors are not supported.  Note that XLA is
                # implemented on top of lazy tensor, not excluded here; we
                # have some special handling for it; this is for XLA Dynamo
                # integration
                t.device.type == "lazy"
                or
                # Quantization is not supported
                t.is_quantized
                or
                # Views out of sparse tensors not currently supported (plain
                # sparse is supported though)
                (t._is_view() and t._base is not None and t._base.is_sparse)
            ):
                self.miss += 1
                # pyrefly: ignore [bad-return]
                return NotImplemented
            else:
                self.hit += 1
        elif torch.overrides.is_tensor_like(t):
            self.miss += 1
            # pyrefly: ignore [bad-return]
            return NotImplemented
        else:
            # non-Tensor types don't count as hit or miss
            return t

        if source is None:
            trace = False

        # Describe the tensor.  NB: do NOT disable ambient modes, we may need
        # to query them when figuring out what to put in here
        t_desc = self.describer.describe_tensor(t, trace=trace)

        if trace:
            if source is None:
                raise AssertionError("source must not be None when trace is True")
            trace_structured(
                "describe_source",
                metadata_fn=lambda: {
                    "describer_id": self.describer.id,
                    "id": t_desc.id,
                    "source": source.name,
                },
            )

        # Do the meta-fication.  Here, we disable all the ambient modes, to
        # better simulate what would be like to re-fakeify from a fresh
        # process
        with contextlib.ExitStack() as exit_stack:
            exit_stack.enter_context(torch._dispatch.python.suspend_functionalization())
            st = peek_interpreter_stack()
            if st is not None:
                exit_stack.enter_context(
                    torch._functorch.pyfunctorch.temporarily_clear_interpreter_stack()
                )

            r = self.meta_tensor(
                t_desc,
                shape_env,
                callback_,
                source,
                symbolic_context,
            )

        if type(t) is torch.nn.Parameter:
            # NB: Cannot directly use Parameter constructor
            # because that would force a detach, not desirable
            r._is_param = True

        # forward the 'is_buffer' metadata if present (for nn.Buffer checks)
        if getattr(t, "_is_buffer", False):
            # pyrefly: ignore [missing-attribute]
            r._is_buffer = True
            if hasattr(t, "persistent"):
                # pyrefly: ignore [missing-attribute]
                r.persistent = t.persistent

        # TODO: return the description for later
        return r


import torch._prims_common as utils
