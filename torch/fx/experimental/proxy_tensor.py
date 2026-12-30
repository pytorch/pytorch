# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import contextvars
import functools
import inspect
import logging
import math
import operator
import threading
import typing
import typing_extensions
import warnings
from collections import OrderedDict
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import _GeneratorContextManager, contextmanager, ExitStack, nullcontext
from dataclasses import dataclass, field
from typing import (
    Any,
    cast,
    Concatenate,
    Literal,
    overload,
    Protocol,
    Self,
    TYPE_CHECKING,
    TypeAlias,
    TypeVar,
    Union,
)
from typing_extensions import ParamSpec, TypeVarTuple, Unpack
from weakref import WeakKeyDictionary

import torch
import torch._ops
import torch.fx as fx
import torch.fx.traceback as fx_traceback
import torch.utils._pytree as pytree
from torch import SymBool, SymInt, Tensor
from torch._custom_class_base import CustomClassBase
from torch._dispatch.python import enable_python_dispatcher, no_python_dispatcher
from torch._functorch.predispatch import (
    _functorch_predispatch_functions,
    _jvp_predispatch_functions,
)
from torch._library.fake_class_registry import FakeScriptObject
from torch._library.opaque_object import (
    get_reconstruct_fn,
    is_custom_class_obj,
    is_opaque_constant_type,
    is_opaque_symbolic_type,
    should_hoist,
)
from torch._logging import trace_structured
from torch._ops import HigherOrderOperator, OpOverload
from torch._subclasses.fake_impls import fast_detach
from torch._subclasses.fake_tensor import (
    CppFakeTensorMode,
    FakeTensor,
    FakeTensorMode,
    get_plain_tensors,
    in_kernel_invocation_manager,
    is_fake,
    is_fake_tensor,
    maybe_get_fake_constant,
    maybe_get_fake_dispatch_keys,
    maybe_get_fake_mode,
    maybe_get_real_tensor,
    track_fake_tensor_for_export,
    unset_fake_temporarily,
)
from torch._subclasses.functional_tensor import FunctionalTensor
from torch._subclasses.meta_utils import is_sparse_any
from torch.cuda.graph_annotations import mark_kernels
from torch.fx import GraphModule, Proxy, Tracer
from torch.fx.experimental.dynamic_spec import (
    _coerce_to_shapes_spec,
    IntVar,
    LeafSpec,
    ParamsSpec,
    ShapesSpec,
    TensorSpec,
)
from torch.fx.graph_module import _assign_attr
from torch.fx.node import (
    _side_effectful_need_to_be_preserved_pre_dispatch,
    Argument,
    Target,
)
from torch.fx.passes.shape_prop import _extract_tensor_metadata
from torch.fx.proxy import _create_arg_common
from torch.nn import Module
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import (
    _disable_infra_mode,
    _push_mode,
    _unset_infra_mode,
    autograd_would_have_decomposed,
    TorchDispatchMode,
    TraceableWrapperSubclass,
)
from torch.utils._stats import count
from torch.utils._thunk import Thunk
from torch.utils.weak import _WeakHashRef, WeakIdKeyDictionary, WeakTensorKeyDictionary

from ._backward_state import BackwardState
from .sym_node import SymNode


if TYPE_CHECKING:
    import types
    from collections.abc import MutableMapping

    import sympy

    from torch._guards import Source
    from torch._higher_order_ops.utils import FunctionalizeCtxWrapper
    from torch.fx.experimental.symbolic_shapes import ShapeEnv
    from torch.types import BoolLikeType, FloatLikeType, IntLikeType

__all__ = [
    "PythonKeyTracer",
    "dispatch_trace",
    "make_fx",
    "DecompositionInterpreter",
    "selective_decompose",
    "py_sym_types",
    "get_innermost_proxy_mode",
    "get_proxy_mode",
    "handle_sym_dispatch",
    "maybe_enable_thunkify",
    "maybe_disable_thunkify",
]

_ProxyTracer = Union["PythonKeyTracer", "_GraphAppendingTracerEx"]
_TracingMode: TypeAlias = Literal["real", "fake", "symbolic", "cuda_graph"]

_AnyScriptObject = (torch.ScriptObject, FakeScriptObject)
_AnyScriptObjectType = torch.ScriptObject | FakeScriptObject

aten = torch.ops.aten
prim = torch.ops.prim

log = logging.getLogger(__name__)
not_implemented_log = torch._logging.getArtifactLogger(__name__, "not_implemented")

CONSTANT_NUMEL_LIMIT = 1

T = TypeVar("T")
U = TypeVar("U")
_P = ParamSpec("_P")
R = TypeVar("R")
_Ts = TypeVarTuple("_Ts")

# We currently convert all SymInt to proxies before we use them.
# This could plausibly be handled at the Dynamo level.
pytree.register_pytree_node(
    torch.Size,
    lambda xs: (list(xs), None),
    lambda xs, _: tuple(xs),
    # pyrefly: ignore [bad-argument-type]
    flatten_with_keys_fn=lambda xs: (
        [(pytree.SequenceKey(i), x) for i, x in enumerate(xs)],
        None,
    ),
    serialized_type_name="torch.Size",
)
# Ideally unflattening should not lose info, but we unflatten
# torch.Size to tuple (see above). This is necessary because the
# torch.Size constructor only accepts ints whereas our infra often
# transforms them to non-ints, e.g. symint proxies. Anyway, losing
# such info can cause pytree mapping or spec matching to fail, so
# work around this problem using the following dict as needed.
_pytree_subclasses_that_lose_info = {torch.Size: tuple}


def fake_signature(fn: Callable[_P, R], nargs: int) -> Callable[_P, R]:
    """FX gets confused by varargs, de-confuse it"""
    argnames = ",".join(f"arg{i}" for i in range(nargs))
    return eval(f"lambda {argnames}: fn({argnames})", {"fn": fn})


@contextmanager
def decompose(
    decomposition_table: Mapping[OpOverload, Callable[..., Any]] | None,
) -> Generator[Mapping[OpOverload, Callable[..., Any]], None, None]:
    mode = get_proxy_mode()
    if mode is None:
        raise AssertionError("Expected proxy mode to be set")
    with mode.enable_decompositions(decomposition_table) as table:
        yield table


# ensure we cannot collide with other properties
proxy_slot = object()


class _NoDefault:
    pass


no_default = _NoDefault()

from torch.types import py_sym_types, PySymType


class _HasMeta(Protocol):
    meta: dict[str, PySymType]


def is_sym_node(node: _HasMeta) -> bool:
    if not hasattr(node, "meta"):
        raise AssertionError("All nodes traced with proxy_tensor should have meta")
    return "val" in node.meta and isinstance(node.meta["val"], py_sym_types)


class _DisableUpdateTensorTracker(threading.local):
    value: bool = False


_disable_update_tensor_tracker_tls = _DisableUpdateTensorTracker()


_FAKE_TENSOR_ID_TO_PROXY_MAP_FOR_EXPORT: dict[int, torch.fx.Node] = {}


def _is_proxy_tensor_update_tensor_tracker_disabled() -> bool:
    """
    Returns current state of disabling update tensor tracker.
    """
    return _disable_update_tensor_tracker_tls.value


@contextmanager
def _proxy_tensor_disable_update_tensor_tracker() -> Generator[None, None, None]:
    """
    NOTE "Do not clobber inplace ops"
    By default tensor_tracker is updated every time.
    This leads to chaining every operation by the FakeTensor.
    For example for mutable ops if we have several consecutive mutable operations:

    def f(x, y, z):
        x.copy_(y)
        x.copy_(z)
        return x

    Default graph result:
    def f_graph(x, y, z)
        x_1 = x.copy_(y)
        x_2 = x_1.copy_(z)
        return x_2

    This chaining simplifies the fx passes and helps to prevent the reordering.
    But in some cases, we want those nodes to be disconnected.
    E.g. in case of splitting joint graph into forward and backward.
    If first inplace op happened in forward, second in backward,
    we want them after split to be properly placed.

    Enabling this context manager for copy_ will result in:
    def f_graph_2(x, y, z):
        x_1 = x.copy_(y)
        x_2 = x.copy_(z)
        return x

    Results of copy_ x1 and x2 will have empty users in the graph.
    The reason why this behavior is not enabled for all inplace ops is that
    some fx passes (e.g. fx quantization) rely on chaining inplace ops like add_
    in their fusions passes.
    We could revisit enabling this logic for all inplace ops in future.
    """
    orig_value = _disable_update_tensor_tracker_tls.value
    _disable_update_tensor_tracker_tls.value = True
    try:
        yield
    finally:
        _disable_update_tensor_tracker_tls.value = orig_value


@overload
def set_proxy_slot(obj: Tensor, tracer: _ProxyTracer, proxy: _ProxyTensor) -> None: ...


@overload
def set_proxy_slot(
    obj: _AnyScriptObjectType | CustomClassBase, tracer: _ProxyTracer, proxy: Proxy
) -> None: ...


@overload
def set_proxy_slot(
    obj: PySymType, tracer: _ProxyTracer, proxy: _PySymProxyType
) -> None: ...


def set_proxy_slot(
    obj: PySymType | _AnyScriptObjectType | Tensor | CustomClassBase,
    tracer: _ProxyTracer,
    proxy: object,
) -> None:
    log.debug("set_proxy_slot %s (%s) %s", obj, id(obj), proxy)
    if isinstance(obj, Tensor):
        # We DO want to clobber proxies whenever we run an inplace operation
        # on a tensor, and it affects the metadata on the proxy.
        if not isinstance(proxy, _ProxyTensor):
            raise AssertionError(f"Expected _ProxyTensor, got {type(proxy)}")
        # see NOTE [Do not clobber inplace ops]
        if (
            obj not in tracer.tensor_tracker
            or not _is_proxy_tensor_update_tensor_tracker_disabled()
        ):
            tracer.tensor_tracker[obj] = proxy
        track_fake_tensor_for_export(obj)
    # Most other objects are symbolic, and looking up a custom class is slow.
    elif not isinstance(obj, py_sym_types) and (
        isinstance(obj, _AnyScriptObject) or is_custom_class_obj(obj)
    ):
        if not isinstance(proxy, Proxy):
            raise AssertionError(f"Expected Proxy, got {type(proxy)}")
        # ScriptObject (actual C++ torchbind) uses _WeakHashRef-keyed tracker
        # because the same C++ IValue can produce different Python wrappers.
        # FakeScriptObject/CustomClassBase uses WeakIdRef-keyed tracker because
        # value-equal objects (e.g. primal vs tangent) must be tracked separately.
        if isinstance(obj, torch.ScriptObject):
            tracer.script_object_tracker[obj] = proxy
        else:
            # NB: Never clobber a pre-existing proxy for the same
            # underlying real object.  Multiple FakeScriptObject wrappers
            # can share the same real_obj (e.g. primal vs tangent
            # placeholders during joint graph tracing).  We always keep the
            # first proxy registered, with the same rationale as the
            # symnode_tracker first-one-wins policy below: primals are
            # registered first, so this avoids spurious tangent dependencies
            # in forward outputs (which would break the partitioner).
            real_obj = None
            if isinstance(obj, FakeScriptObject):
                try:
                    real_obj = object.__getattribute__(obj, "real_obj")
                except AttributeError:
                    pass

            if real_obj is not None:
                existing = tracer._opaque_real_obj_proxy.get(id(real_obj))
                if existing is not None:
                    tracer.opaque_tracker[obj] = existing
                else:
                    tracer.opaque_tracker[obj] = proxy
                    tracer._opaque_real_obj_proxy[id(real_obj)] = proxy
            else:
                tracer.opaque_tracker[obj] = proxy
    else:
        # NB: Never clobber pre-existing proxy.  Although the proxies
        # are in principle equivalent, when we do graph partitioning
        # we need there not to be spurious dependencies on tangent inputs.
        # This works because primals get their SymInts set first, and
        # THEN later we allocate tangent inputs.  Make sure if a SymInt
        # is derivable from a primal that we use that.
        if not isinstance(obj, py_sym_types):
            raise AssertionError(f"Expected py_sym_types, got {type(obj)}")
        if obj not in tracer.symnode_tracker:
            proxy = typing.cast(_PySymProxyType, proxy)
            tracer.symnode_tracker[obj] = proxy

            # WAR: python test/dynamo/test_subclasses.py
            # TestNestedTensor.test_basic_autograd
            #
            # AOTAutograd doesn't pass the "outer sizes" as an actual argument
            # to make_fx, but it is made use of internally in AOTAutograd's
            # call to tensor unflatten.  Because the outer sizes isn't passed
            # as an argument, it is therefore untracked.  However, it turns
            # out you luck out, because *Dynamo* will manually add the outer
            # sizes as an argument so you can fix up the proxy'ness.
            #
            # This is probably fixed in
            # https://github.com/pytorch/pytorch/pull/125941/
            import sympy

            if isinstance(obj.node.expr, sympy.Symbol):
                tracer.sympy_expr_tracker[obj.node.expr] = _SympyExprTrackerValue(
                    proxy, obj, tracer.sympy_expr_tracker.get(obj.node.expr)
                )


def has_proxy_slot(obj: Tensor, tracer: _ProxyTracer) -> bool:
    if not isinstance(obj, (Tensor, SymNode)):
        raise AssertionError(f"Expected Tensor or SymNode, got {type(obj)}")

    return bool(get_proxy_slot(obj, tracer, False, lambda _: True))


_PySymProxyType: TypeAlias = Thunk[Proxy]
_OpaqueObjectProxyType: TypeAlias = Proxy


@overload
def get_proxy_slot(
    obj: Tensor,
    tracer: _ProxyTracer,
) -> _ProxyTensor: ...


@overload
def get_proxy_slot(
    obj: Tensor,
    tracer: _ProxyTracer,
    default: U,
) -> _ProxyTensor | U: ...


@overload
def get_proxy_slot(
    obj: Tensor,
    tracer: _ProxyTracer,
    default: U,
    transform: Callable[[_ProxyTensor], R],
) -> R | U: ...


@overload
def get_proxy_slot(
    obj: _AnyScriptObjectType,
    tracer: _ProxyTracer,
) -> Proxy: ...


@overload
def get_proxy_slot(
    obj: _AnyScriptObjectType,
    tracer: _ProxyTracer,
    default: U,
) -> Proxy | U: ...


@overload
def get_proxy_slot(
    obj: _AnyScriptObjectType,
    tracer: _ProxyTracer,
    default: U,
    transform: Callable[[Proxy], R],
) -> R | U: ...


@overload
def get_proxy_slot(
    obj: PySymType,
    tracer: _ProxyTracer,
) -> _PySymProxyType: ...


@overload
def get_proxy_slot(
    obj: PySymType,
    tracer: _ProxyTracer,
    default: T,
) -> T | _PySymProxyType: ...


@overload
def get_proxy_slot(
    obj: CustomClassBase,
    tracer: _ProxyTracer,
    default: T,
) -> T | _OpaqueObjectProxyType: ...


@overload
def get_proxy_slot(
    obj: PySymType,
    tracer: _ProxyTracer,
    default: U,
    transform: Callable[[_PySymProxyType], R],
) -> R | U: ...


# the default argument is what to return if the slot is not set.
# the transform argument is handy if you need to extract a subfield from
# the successfully looked up result (but NOT the default.)
def get_proxy_slot(
    obj: Tensor | _AnyScriptObjectType | PySymType | CustomClassBase,
    tracer: _ProxyTracer,
    default: object = no_default,
    transform: Callable[..., Any] = lambda x: x,
) -> object:
    tracker: Any
    if isinstance(obj, Tensor):
        tracker = tracer.tensor_tracker
    elif isinstance(obj, py_sym_types):
        tracker = tracer.symnode_tracker
    elif isinstance(obj, _AnyScriptObject) or is_custom_class_obj(obj):
        if isinstance(obj, torch.ScriptObject):
            tracker = tracer.script_object_tracker
        else:
            tracker = tracer.opaque_tracker
    else:
        raise AssertionError(f"Expected py_sym_types, got {type(obj)}")

    # pyrefly: ignore [index-error]
    # pyrefly: ignore [no-matching-overload, bad-argument-type]
    value = tracker.get(obj)

    if value is None and isinstance(obj, py_sym_types):
        if obj.node.is_symbolic():
            # Last ditch - we found a SymInt (SymBool, etc) we don't know
            # about.
            if (tmp := _lookup_sympy_expr(tracer, obj.node.expr)) is not None:
                value = tmp.proxy

            else:
                # Attempt to build it from first principles.
                _build_proxy_for_sym_expr(tracer, obj.node.expr, obj)
                # pyrefly: ignore [bad-argument-type, no-matching-overload]
                value = tracker.get(obj)

    if value is None and isinstance(obj, FakeScriptObject):
        # A new FakeScriptObject wrapping the same real_obj may have been
        # created (e.g. output flattening in unwrap_tensor_subclasses calls
        # maybe_to_fake_obj which always mints a fresh wrapper).  Fall back
        # to the real-object dedup map that set_proxy_slot maintains.
        value = tracer._opaque_real_obj_proxy.get(id(obj.real_obj))

    if value is None:
        # We don't know this value - return the default.
        if isinstance(default, _NoDefault):
            raise RuntimeError(
                f"{obj} ({type(obj)}, {id(obj)})is not tracked with proxy for {tracer}"
            )
        return default

    res = transform(value)
    return res


# Recursively traverses traceable wrapper subclasses,
# returnining an (unordered) list of Proxy objects that are tracked
# for all inner tensors, given the current extant proxy mode.
# Returns an empty list if no proxy mode is active.
def _get_proxies(t: torch.Tensor | TraceableWrapperSubclass) -> list[Proxy]:
    proxies = []
    mode = torch._C._get_dispatch_mode(torch._C._TorchDispatchModeKey.PROXY)
    if mode is None:
        return proxies
    if not isinstance(mode, ProxyTorchDispatchMode):
        raise AssertionError(f"Expected ProxyTorchDispatchMode, got {type(mode)}")
    tracer = mode.tracer
    for t_inner in get_plain_tensors(t, out=[]):
        if isinstance(t_inner, FunctionalTensor):
            t_inner = torch._from_functional_tensor(t_inner.elem)
        if not isinstance(t_inner, torch.Tensor):
            continue
        proxy_tensor = get_proxy_slot(t_inner, tracer)
        if proxy_tensor is not None:
            proxies.append(proxy_tensor.proxy)
    return proxies


@functools.cache
def _sympy_handlers() -> dict[type[sympy.Expr], Callable[..., Any]]:
    """
    Returns a dict mapping sympy types to Python callables
    (e.g. ``sympy.Mul`` -> a fold over ``operator.mul``).
    """
    import sympy

    import torch.utils._sympy.interp

    handlers = {}
    for k, v in torch.utils._sympy.interp.handlers().items():
        op = getattr(operator, v, None)
        if op is not None:
            handlers[k] = op
        # sympy Max/Min have no operator.* equivalent. Without these,
        # _build_proxy_for_sym_expr cannot rebuild expressions like Max(1, u2)
        # that escape a disable_proxy_modes_tracing region (e.g. DTensor shard
        # propagation size inference).
        elif v == "maximum":
            handlers[k] = torch.sym_max
        elif v == "minimum":
            handlers[k] = torch.sym_min
        # sympy.Pow / PowByNatural map to the interp name "pow_by_natural",
        # which has no operator.* equivalent. sympy canonicalizes x * x into
        # Pow(x, 2), so without this _build_proxy_for_sym_expr cannot rebuild
        # any repeated-symbol product (e.g. a reduction numel s0 * s1**2 when
        # two equal dims duck-share a symbol).
        elif v == "pow_by_natural":
            handlers[k] = operator.pow

    # int / int and the rounding functions (e.g. math.ceil(s0 / 32), as in
    # the efficient-attention meta's padded logsumexp) have no operator.*
    # equivalent in interp's handlers, so map them to the Python callables
    # SymNode traces them as.
    from torch.utils._sympy.functions import (
        CeilToInt,
        FloorToInt,
        IntTrueDiv,
        RoundToInt,
        TruncToInt,
    )

    handlers[IntTrueDiv] = operator.truediv
    handlers[CeilToInt] = math.ceil
    handlers[FloorToInt] = math.floor
    handlers[TruncToInt] = math.trunc
    handlers[RoundToInt] = round

    # sympy.Add is n-ary (e.g. Add(a, b, c)) but operator.add is binary.
    # torch.sym_sum handles n-ary integer addition and accepts both
    # sym_sum([a, b, c]) and sym_sum(a, b, c).
    handlers[sympy.Add] = torch.sym_sum
    return handlers


def _build_proxy_for_sym_expr(
    tracer: _ProxyTracer, expr: sympy.Expr, out: PySymType | None = None
) -> IntLikeType | FloatLikeType | BoolLikeType | None:
    """
    Decompose `expr` and look for the pieces as inputs. If `out` is provided
    then that will be the resulting SymNode (and `out.expr` must be the same as
    `expr`).

    This function is used when the ProxyTorchDispatchMode sees a SymNode
    that it hasn't seen before to try to associate it with traced inputs.

    How can this happen?

    First thing to remember is that although sympy.Exprs are interned (so
    `sympy.Expr("s3*s4")` will always have the same `id` and will always compare
    equal) SymNode does not (so doing `SymNode("s3")*SymNode("s4")` twice in a
    row will give two unique SymNodes).

    - On way for this to happen is if we turn off tracing to compute an
      intermediate value and then USE that value with tracing turned on - for
      example if we turn off tracing to do some FakeTensor propagation to
      compute a size (dtensor does this) but then turn tracing back on and use
      that computed size.

    - Another way is if we compute a size in one graph and stash it somewhere
      hidden (such as in some meta-data) and later use it in a different graph
      (dtensor does this too). Since the size was computed in the first graph
      and it's not an official input to the second graph it's not tracked
      properly. This is often going to show up as it usually works in fullgraph
      but a graph break causes a failure.

    To handle this we decompose the sympy.Expr and look for the pieces as
    inputs. But there are problems with this approach:

    - We lose operation provenance: We end up figuring out where to get the
      inputs - but those may not actually be correct. If we have "s1" coming in
      from both tensor1 and tensor2 and we pick the wrong one we could end up
      keeping a tensor alive longer than intended.

    - There's no guarantee that those values are inputs to the graph: If we have
      "s1*s2" computed in a graph #1 and used in graph #2 there's no guarantee
      that the input that holds "s1" is actually an input on graph #2.

    - The decomposition isn't guaranteed to be the same: Sympy can "simplify"
      expressions so it's possible that our inputs are "s1*s2" and "s3" but we
      decompose it into "s1" and "s2*s3" - which wouldn't be found.

    Other ways we could handle this:

    - Don't: Just require that all inputs are tracked properly. This is the
      "correct" solution but harder because you need to track down each
      potential problem one by one and fix them. And when it fails it's a lot of
      work to figure out both why it's failing and the right way to fix it. This
      is complicated by the fact that a stashed value could be incorrect but
      work fine until we happen to get an graph break in the wrong place - so it
      may be a while before the bug is found. (Maybe we need a "dynamo abuse
      mode" where we run tests with as many graph breaks inserted as possible?)

    - Track SymNode ops separately from proxy tracing: Right now SymNode
      operations are tracked as part of the proxy tracing - so when we disable
      proxy tracing we also disable SymNode tracing. But we don't have to do
      that - we could instead always have SymNodes track where they came from
      and just use that when needed. This solves the problem of tracing being
      temporarily turned off but doesn't help if an input isn't present after a
      graph break.

    - Better decomposition: Right now the decomposition is pretty simple. We do
      have a sat-solver available to us so we could theoretically do a better
      job figuring out a "correct" decomposition. But that still relies on
      having the inputs available at all - which isn't a guarantee.
    """

    if (value := _lookup_sympy_expr(tracer, expr)) is not None:
        if out:
            raise AssertionError(
                "out should be empty when expr is in sympy_expr_tracker"
            )
        return value.value

    if isinstance(expr, (int, float, bool)):
        return expr
    if expr.is_Integer:
        return int(expr)
    if expr.is_Float:
        return float(expr)

    args: list[Any] = []
    for arg in expr.args:
        if (arg_value := _build_proxy_for_sym_expr(tracer, arg)) is None:
            return None
        args.append(arg_value)

    func: OpOverload | None = _sympy_handlers().get(expr.func)  # type: ignore[assignment]
    if not func:
        return None

    # sympy Mul, Max and Min are n-ary, but the handlers they map to
    # (operator.mul, torch.sym_max, torch.sym_min) take exactly two arguments,
    # so an expression like s0*s1*s2 has to be folded into a chain of binary
    # ops. Fold rather than passing a variadic wrapper: the handler becomes the
    # fx node's target, and that has to stay a real operator for downstream
    # consumers.
    if out is None:
        if len(args) > 2:
            return functools.reduce(func, args)
        out = func(*args)
    else:
        if len(args) > 2:
            args = [functools.reduce(func, args[:-1]), args[-1]]
        _sym_register(tracer, func, tuple(args), out)
    return out


def _unwrap_functorch(t: Tensor) -> Tensor:
    functorch = torch._C._functorch
    while functorch.is_batchedtensor(t) or functorch.is_gradtrackingtensor(t):
        t = functorch.get_unwrapped(t)
    return t


def snapshot_fake(val: Tensor, include_real: bool = False) -> Tensor | None:
    # val.detach() will also eventually call fast_detach(),
    # but this saves us a full trip into __torch_dispatch__
    # (snapshot_fake is called a lot)
    if is_fake_tensor(val):
        return fast_detach(maybe_get_fake_mode(val), val, include_real)
    # Pre-dispatch tracing inside vmap or jvp sees functorch wrappers, which
    # have no storage and outlive their level. Record a view of the fake tensor
    # they wrap, with the sizes, strides and storage offset the wrapper reports,
    # so passes still see which storage it aliases. Functorch is disabled so
    # that an outer jvp does not wrap the view again. Sparse tensors and
    # wrapped subclasses such as DTensor keep their wrapper.
    inner = _unwrap_functorch(val)
    fake_mode = maybe_get_fake_mode(inner) if is_fake_tensor(inner) else None
    # A value whose real tensor is kept, such as a placeholder of a cond branch
    # inside vmap under real tensor propagation, keeps its wrapper as before,
    # which carries the real tensor. Its real view would need the real layout
    # at each functorch level, while the view below uses the fake one.
    if (
        fake_mode is not None
        and not is_sparse_any(inner)
        and not (include_real and maybe_get_real_tensor(inner) is not None)
    ):
        # The view is made on the meta tensor inside the fake tensor, as
        # fast_detach does, so real tensor propagation does not also run it on
        # the real tensor, which has no storage for it when the batch is empty.
        with torch._C._DisableFuncTorch():
            with no_python_dispatcher(), in_kernel_invocation_manager(fake_mode):
                view = torch.ops.aten.as_strided.default(
                    torch.ops.aten.detach.default(inner),
                    val.shape,
                    val.stride(),
                    val.storage_offset(),
                )
            dispatch_keys = maybe_get_fake_dispatch_keys(inner)
            if isinstance(fake_mode, CppFakeTensorMode):
                return fake_mode.fake_tensor_converter.from_meta_and_device(
                    fake_mode, view, inner.device, dispatch_keys=dispatch_keys
                )
            return FakeTensor(
                fake_mode,
                view,
                inner.device,
                dispatch_keys=dispatch_keys,
            )
    return val.detach()


_ExtractValType: TypeAlias = (
    None
    | PySymType
    | CustomClassBase
    | _AnyScriptObjectType
    | BackwardState
    | list["_ExtractValType"]
    | tuple["_ExtractValType", ...]
    | dict[str, "_ExtractValType"]
    | Tensor
    | int
    | float
    | bool
)


def extract_val(val: _ExtractValType, include_real: bool = False) -> _ExtractValType:
    if is_fake(val):
        return snapshot_fake(val, include_real=include_real)
    elif isinstance(val, py_sym_types):
        return val
    elif isinstance(val, (_AnyScriptObject, CustomClassBase)):
        return val
    elif isinstance(val, BackwardState):
        return val
    elif is_custom_class_obj(val):
        return val
    elif isinstance(val, (list, tuple)):
        return val.__class__([extract_val(x) for x in val])
    elif isinstance(val, dict):
        return {k: extract_val(v) for k, v in val.items()}
    elif isinstance(val, Tensor):
        # Only strided, non-quantized tensors can be described by empty_strided.
        # Other layouts (sparse COO/CSR/CSC/BSR/BSC) and quantized tensors don't
        # have strides or a meta kernel for it, so we record no metadata for them.
        if val.layout == torch.strided and not val.is_quantized:
            # NB: Kinda hacky, but we should try to get val as the metadata
            # everywhere
            # TODO: This doesn't properly track storages.  A more robust
            # approach would be to maintain a per-trace FakeTensorMode and
            # from_real_tensor to create fake values (don't forget to
            # snapshot_fake)
            from torch._guards import detect_fake_mode

            fake_tensor_mode = detect_fake_mode(val)
            if not fake_tensor_mode:
                fake_tensor_mode = FakeTensorMode(allow_fallback_kernels=True)
            with fake_tensor_mode:
                return torch.empty_strided(
                    val.shape, val.stride(), device=val.device, dtype=val.dtype
                )
        else:
            return None
    elif isinstance(val, (int, float, bool)):
        return val
    elif val is None:
        return None

    typing_extensions.assert_never(val)


@contextmanager
def _enable_thunkify(
    tracer: _ProxyTracer, *, enable: bool = True
) -> Generator[None, None, None]:
    """
    Enable thunkification inside the context manager.  Thunkification prevents
    SymNode computation from directly being traced into an FX graph; instead,
    the compute is only added to the graph if it is actually used.  This helps
    us track SymNode compute when it is computed (since we need /something/
    to put in the tracker) even if it is unlikely to be used.
    """
    old = tracer.enable_thunkify
    tracer.enable_thunkify = enable
    try:
        yield
    finally:
        tracer.enable_thunkify = old


@contextmanager
def maybe_disable_thunkify() -> Generator[None, None, None]:
    """Within a context, disable thunkification.  See :func:`maybe_enable_thunkify`
    for more details.  This is helpful if you have a wrapper function which
    you want to enable thunkification on, but in some segment on the inside (say,
    the original user function), you want to disable thunkification as you know
    it is not needed there.
    """
    proxy_mode = get_proxy_mode()
    if proxy_mode is not None:
        with _enable_thunkify(proxy_mode.tracer, enable=False):
            yield
    else:
        yield


@contextmanager
def maybe_enable_thunkify() -> Generator[None, None, None]:
    """Within this context manager, if you are doing make_fx tracing, we will thunkify
    all SymNode compute and avoid tracing it into the graph unless it is actually needed.
    You should prefer to avoid using this as much as possible, as lazy evaluation of
    SymNode tracing can lead to long chains of thunks which will stack overflow
    if you evaluate them.  However, this is currently sometimes necessary as there
    are buggy parts of PT2 which will fail with "s0 is not tracked with proxy" error
    due to insufficient tracing of SymNode computation.
    """
    proxy_mode = get_proxy_mode()
    if proxy_mode is not None:
        with _enable_thunkify(proxy_mode.tracer):
            yield
    else:
        yield


# Note [invariants for node meta 'val']
# What invariants do we have for the 'val' set on the FX node?  It has accurate
# metadata... but only for metadata that exists "below" all other subsystems
# (most notably autograd, but also vmap, functorch transforms, etc).  This means
# you can get the dtype, shape, stride, storage, but you CANNOT get requires_grad,
# grad_fn, _base (_base actually may be set due to recursive call to
# ADInplaceOrView, but you shouldn't rely on it.)
def set_meta(proxy: Proxy, val: _ExtractValType) -> Proxy:
    proxy.node.meta["val"] = extract_val(
        val, include_real=(proxy.node.op == "placeholder")
    )

    destination = proxy.node.meta.get("original_aten_mutation")
    if isinstance(destination, tuple) and destination[1] is None:
        native = _original_aten_view_mutation_base(proxy.node)
        proxy.node.meta["original_aten_mutation"] = (
            native if native is not None else destination[0],
            proxy.node.meta["val"],
        )

    with _enable_thunkify(proxy.tracer):  # type: ignore[arg-type]
        # Best effort tensor_meta setting; prefer using val!
        if is_fake(val):
            proxy.node.meta["tensor_meta"] = _extract_tensor_metadata(val)
        elif isinstance(val, Tensor) and not val.is_sparse:
            proxy.node.meta["tensor_meta"] = _extract_tensor_metadata(val)
    return proxy


def thunkify(
    tracer: _ProxyTracer, f: Callable[_P, R], *args: _P.args, **kwargs: _P.kwargs
) -> Thunk[R]:
    """
    Delays computation of f until it's called again
    Also caches the result
    """
    if tracer.enable_thunkify:
        return Thunk(functools.partial(f, *args, **kwargs))
    else:
        r = f(*args, **kwargs)
        return Thunk(lambda: r)


def track_tensor(
    tensor: Tensor, proxy: Proxy, *, constant: Tensor | None, tracer: _ProxyTracer
) -> None:
    def try_set_proxy_slot(
        outer_s: IntLikeType,
        proxy_callable: Callable[Concatenate[PySymType, _P], Proxy],
        *args: _P.args,
        **kwargs: _P.kwargs,
    ) -> None:
        if not callable(proxy_callable):
            raise AssertionError("proxy_callable must be callable")
        if isinstance(outer_s, SymInt):
            existing = _lookup_sympy_expr(tracer, outer_s.node.expr)
            if existing is not None:
                # Don't go through set_proxy_slot: a sympy_expr_tracker entry
                # for outer_s would not be skipped while existing's own lazy
                # proxy is being forced, so that proxy would resolve to itself.
                if outer_s not in tracer.symnode_tracker:
                    tracer.symnode_tracker[outer_s] = existing.proxy
                return
            with _enable_thunkify(tracer):
                set_proxy_slot(
                    outer_s,
                    tracer,
                    thunkify(tracer, proxy_callable, outer_s, *args, **kwargs),
                )

    # The basic idea is that we need to associate each tensor/SymInt
    # with a Proxy.  How do we setup this association?  We just store
    # the proxy on the proxy slot of the object, keyed on the tracer
    # (so that if we have multiple tracers at the same time, they
    # don't clobber each other.)
    for i, s in enumerate(tensor.shape):
        try_set_proxy_slot(
            s,
            lambda x, i: set_meta(
                tracer.create_proxy(
                    "call_function", torch.ops.aten.sym_size.int, (proxy, i), {}
                ),
                x,
            ),
            i,
        )

    if not is_sparse_any(tensor):
        for i, s in enumerate(tensor.stride()):
            try_set_proxy_slot(
                s,
                lambda x, i: set_meta(
                    tracer.create_proxy(
                        "call_function", torch.ops.aten.sym_stride.int, (proxy, i), {}
                    ),
                    x,
                ),
                i,
            )

    try_set_proxy_slot(
        tensor.numel(),
        lambda x: set_meta(
            tracer.create_proxy(
                "call_function", torch.ops.aten.sym_numel.default, (proxy,), {}
            ),
            x,
        ),
    )
    if not is_sparse_any(tensor):
        try_set_proxy_slot(
            tensor.storage_offset(),
            lambda x: set_meta(
                tracer.create_proxy(
                    "call_function",
                    torch.ops.aten.sym_storage_offset.default,
                    (proxy,),
                    {},
                ),
                x,
            ),
        )
    set_proxy_slot(tensor, tracer, _ProxyTensor(proxy, constant))


_NestedProxys = Union[  # noqa: UP007
    Proxy, Sequence["_NestedProxys"], Mapping[object, "_NestedProxys"]
]
_NestedTensors = Union[  # noqa: UP007
    Tensor, Sequence["_NestedTensors"], Mapping[object, "_NestedTensors"]
]


def track_tensor_tree(
    inner_res: T,
    proxy_res: _NestedProxys,
    *,
    constant: _NestedTensors | None,
    tracer: _ProxyTracer,
) -> T:
    # NB: We call set_unbacked_bindings only on the *topmost* call to
    # track_tensor_tree, not recursive calls.  This is because there must
    # be only ONE unbacked_binding proxy call, and it should be the one
    # where all of the unbacked SymInts actually first come into existence.
    # If you call this again on the inner proxies for the tuple projections,
    # you will have multiple unbacked_bindings for the same symbol, but
    # they're not going to show up anywhere.
    #
    # I was briefly deceived into setting unbacked bindings recursively when
    # working on https://github.com/pytorch/pytorch/pull/133585 because I
    # observed that some extra unbacked bindings were needed to handle some
    # higher order operator code.  But actually it looks like this was
    # just an unrelated bug that needed to be fixed separately.
    _set_unbacked_bindings(inner_res, proxy_res)

    def wrap_with_proxy(
        e: object, proxy: _NestedProxys, constant: _NestedTensors | None
    ) -> None:
        if isinstance(e, Tensor):
            if not isinstance(proxy, Proxy):
                raise AssertionError(f"Expected Proxy, got {type(proxy)}")
            if not (constant is None or isinstance(constant, Tensor)):
                raise AssertionError(f"Expected None or Tensor, got {type(constant)}")
            track_tensor(e, proxy, tracer=tracer, constant=constant)
            set_meta(proxy, e)
        elif isinstance(e, py_sym_types):
            if not isinstance(proxy, Proxy):
                raise AssertionError(f"Expected Proxy, got {type(proxy)}")
            # NB: eagerly set meta here, so that the numbering is in order
            set_meta(proxy, e)
            set_proxy_slot(e, tracer, thunkify(tracer, lambda: proxy))
        elif isinstance(e, _AnyScriptObject) or is_custom_class_obj(e):
            if not isinstance(proxy, Proxy):
                raise AssertionError(f"Expected Proxy, got {type(proxy)}")
            # Non-hoisted opaque value types should be baked as constants
            # in the graph, not tracked as proxy references. This matches
            # dynamo's behavior where non-hoisted values are not graph inputs.
            if (
                is_opaque_constant_type(type(e))  # pyrefly: ignore[bad-argument-type]
                and not should_hoist(type(e))
            ):
                set_meta(proxy, e)
                return
            set_proxy_slot(e, tracer, proxy)
            set_meta(proxy, e)
        elif isinstance(e, (tuple, list)):
            # example use case: allreduce_ returns ([tensor], work)
            if isinstance(proxy, fx.Proxy):
                set_meta(proxy, e)

            def get_constant(
                c: _NestedTensors | None, idx: int
            ) -> _NestedTensors | None:
                if c is None:
                    return None
                else:
                    if not isinstance(c, (list, tuple)):
                        raise AssertionError(f"Expected list or tuple, got {type(c)}")
                    # pyrefly: ignore [bad-return]
                    return c[idx]

            for idx, ee in enumerate(e):
                # Use an indexer here - if proxy is a List then it will unwrap
                # it. If it's a Proxy then it will proxy the getelem.
                wrap_with_proxy(ee, proxy[idx], get_constant(constant, idx))  # type: ignore[index]

        elif isinstance(e, dict):
            # example use case: a user-kernel functional HOP (e.g.
            # triton_kernel_wrapper_functional) returns its written tensors by name

            # In theory we could support const-prop when proxy-tensor-tracing
            # operators that returns dicts of tensors, but we have no use case
            # for it today (since the only ops we currently trace that can
            # return a dict are the user-kernel functional HOPs, which do not
            # participate in const-prop)
            if constant is not None:
                raise AssertionError("Expected constant to be None")

            if isinstance(proxy, fx.Proxy):
                set_meta(proxy, e)

            for key, val in e.items():
                wrap_with_proxy(val, proxy[key], None)  # type: ignore[index]

        elif isinstance(e, BackwardState):
            if not isinstance(proxy, Proxy):
                raise AssertionError(f"Expected Proxy, got {type(proxy)}")
            set_meta(proxy, e)
            e.proxy = proxy
        else:
            # intentionally pass on unsupported primitives
            pass

    wrap_with_proxy(inner_res, proxy_res, constant)

    return inner_res


@dataclass
class _ProxyTensor:
    proxy: Proxy
    constant: Tensor | None


def fetch_sym_proxy(
    tracer: _ProxyTracer,
) -> Callable[[PySymType], bool | int | float | Proxy]:
    def inner(e: PySymType) -> int | bool | float | Proxy:
        n = e.node
        if n.constant is not None:
            return n.constant
        if e.node.expr.is_number:
            if isinstance(e, SymBool):
                return bool(e.node.expr)
            elif isinstance(e, SymInt):
                return int(e.node.expr)
            return float(e.node.expr)
        else:
            if not isinstance(e, py_sym_types):
                raise AssertionError(f"Expected py_sym_types, got {type(e)}")
            # NB: we REQUIRE all symints to be tracked
            return get_proxy_slot(e, tracer).force()

    return inner


@overload
def fetch_object_proxy(tracer: _ProxyTracer, t: Tensor) -> _ProxyTensor | Tensor: ...


@overload
def fetch_object_proxy(
    tracer: _ProxyTracer, t: _AnyScriptObjectType
) -> Proxy | _AnyScriptObjectType: ...


@overload
def fetch_object_proxy(
    tracer: _ProxyTracer, t: PySymType
) -> _PySymProxyType | PySymType: ...


@overload
def fetch_object_proxy(
    tracer: _ProxyTracer, t: CustomClassBase
) -> _OpaqueObjectProxyType | PySymType: ...


def fetch_object_proxy(
    tracer: _ProxyTracer,
    t: Tensor | _AnyScriptObjectType | PySymType | CustomClassBase,
) -> object:
    return get_proxy_slot(t, tracer, t)


HANDLED_TYPES = (Tensor, torch.nn.Parameter, FakeTensor)


def _maybe_record_pointwise_barrier(
    func: object, proxy_mode: ProxyTorchDispatchMode
) -> None:
    """
    Records operators whose tensor outputs or inputs are fp16/bf16 so downstream pointwise code can
    emulate eager's rounding behavior when emulate_precision_casts is enabled.
    """
    if proxy_mode.decomp_layers or not proxy_mode.emulate_precision_casts:
        return

    if not isinstance(func, torch._ops.OpOverload):
        return

    last_node = next(iter(reversed(proxy_mode.tracer.graph.nodes)))
    t = last_node.meta.get("val")
    low_pr_fp = (torch.bfloat16, torch.float16)

    output_low_precision = isinstance(t, torch.Tensor) and t.dtype in low_pr_fp

    if not output_low_precision:
        for input_node in last_node.all_input_nodes:
            val = input_node.meta.get("val") if hasattr(input_node, "meta") else None
            if isinstance(val, torch.Tensor) and val.dtype in low_pr_fp:
                output_low_precision = True
                break

    if not output_low_precision:
        return

    last_node.meta["low_precision_pointwise_barrier"] = True


def _fetch_proxies_and_all_constant_flag(
    flat_args_kwargs: list[object] | tuple[object, ...], tracer: _ProxyTracer
) -> tuple[list[object], tuple[object, ...], bool]:
    """
    Given flat arguments, fetch the proxies and whether they are all constants.
    This is later used in proxy_call or when someone is trying to stitch together
    graph node in tf or td modes.
    """
    f_flat_args_kwargs = [
        (
            fetch_object_proxy(tracer, x)
            if isinstance(x, (Tensor, _AnyScriptObject)) or is_custom_class_obj(x)
            else x
        )
        for x in flat_args_kwargs
    ]

    # If there are SymInts, we also should not consider this constant.
    # However, fake tensor handling of SymInts is sufficiently broken that
    # I couldn't write a test for this case
    all_constant = (
        not any(
            t.constant is None
            for t in f_flat_args_kwargs
            if isinstance(t, _ProxyTensor)
        )
        # TODO: maybe constant SymInts should also be allowed?  Not sure if
        # this can happen
        and not any(isinstance(x, py_sym_types) for x in flat_args_kwargs)
    )

    proxy_flat_args_kwargs = [
        e.proxy if isinstance(e, _ProxyTensor) else e for e in f_flat_args_kwargs
    ]

    proxy_flat_args_kwargs = [
        (fetch_sym_proxy(tracer)(e) if isinstance(e, py_sym_types) else e)
        for e in proxy_flat_args_kwargs
    ]

    return f_flat_args_kwargs, tuple(proxy_flat_args_kwargs), all_constant


def _coor_enabled() -> bool:
    """True when compile-on-one-rank (CooR) device-as-parameter rewriting should run.

    Reads the cross-cutting flag from ``torch.compiler.config`` (its canonical home),
    honoring ``config.patch``.
    """
    from torch.compiler import config as compiler_config

    return compiler_config.compile_on_one_rank


def _coor_current_accelerator() -> torch.device | None:
    """The current accelerator as an indexed device (e.g. cuda:0), or None if there is no
    accelerator. Used to classify device operands under compile-on-one-rank."""
    # check_available matters: current_accelerator() reports the accelerator the build
    # supports, so on a CUDA-enabled build with no visible GPUs it returns cuda and the
    # index lookup below then raises "No CUDA GPUs are available". Such a machine has no
    # accelerator for our purposes, and a cpu-only graph must still compile there.
    acc = torch.accelerator.current_accelerator(check_available=True)
    if acc is None:
        return None
    return torch.device(acc.type, torch.accelerator.current_device_index())


def _coor_current_device() -> torch.device:
    """The current accelerator as a fully-specialized indexed device (e.g. cuda:0).

    Runtime target of the compile-on-one-rank device node: each rank resolves it to its
    own current device (cuda:0 on rank 0, cuda:3 on rank 3). Carries the concrete index
    (unlike type-only ``current_accelerator()``) so consuming ops -- and inductor -- get a
    fully specified device.
    """
    cur = _coor_current_accelerator()
    if cur is None:
        raise RuntimeError("compile-on-one-rank requires an accelerator")
    return cur


def _coor_device_index_is_current(device: torch.device) -> bool:
    """Whether ``device``'s index is just "the device this rank happens to be on".

    True only under compile-on-one-rank, and only for the current accelerator. CooR
    enforces a single-accelerator invariant while tracing -- one accelerator device,
    though cpu tensors may coexist with it -- so for an accelerator device the index
    is the compiling rank's and conveys nothing that is true of any other rank.
    Callers use this to leave the index out of anything that has to be identical
    across ranks (a guard, a cache key, a traced constant).

    cpu is excluded: it is portable already and its index is not a rank identity.
    Outside CooR several accelerator devices can legitimately be live at once, so
    the index is real information and this returns False.
    """
    if not _coor_enabled() or device.index is None:
        return False
    cur = _coor_current_accelerator()
    return cur is not None and device.type == cur.type and device.index == cur.index


# Registered as an op (not a bare function) so it is a serializable call_function target
# with a stable identity for precompile/export and for consumers to match. It reads only
# torch.accelerator, so it lives in core fx with no torch.distributed coupling.
torch.library.define(
    "coor::current_device",
    "() -> Device",
    tags=torch.Tag.pt2_compliant_tag,
)


@torch.library.impl("coor::current_device", "CompositeExplicitAutograd")
def _coor_current_device_impl() -> torch.device:
    return _coor_current_device()


@torch.library.register_fake("coor::current_device")
def _coor_current_device_fake() -> torch.device:
    return _coor_current_device()


# An int has no index-less form meaning "this rank's device", so device-index
# observations stay unknown until the artifact runs. The fake implementation returns
# an unbacked symbol rather than the compiling rank's index.
torch.library.define(
    "coor::current_device_index",
    "() -> SymInt",
    tags=torch.Tag.pt2_compliant_tag,
)


@torch.library.impl("coor::current_device_index", "CompositeExplicitAutograd")
def _coor_current_device_index_impl() -> int:
    return torch.accelerator.current_device_index()


@torch.library.register_fake("coor::current_device_index")
def _coor_current_device_index_fake() -> torch.SymInt:
    from torch.fx.experimental.symbolic_shapes import constrain_range

    # Allocate directly so device-index reads work even when
    # allow_dynamic_output_shape_ops is disabled; ctx.new_dynamic_size()
    # requires that permission.
    ctx = torch.library.get_ctx()
    index = ctx._shape_env.create_unbacked_symint()
    constrain_range(index, min=0)  # an accelerator index is non-negative
    return index


def _coor_check_current_accelerator(
    device: torch.device, cur: torch.device | None
) -> None:
    """Raise if ``device`` is an accelerator other than ``cur`` (``cpu``/``meta`` pass).

    A different accelerator type or a non-current index is rank-specific and cannot be made
    device-agnostic for compile-on-one-rank, so the graph is refused rather than left
    silently non-portable. Callers supply ``cur`` from their own per-scope cache of the
    current accelerator (the tracer while tracing, the wrapper during codegen).
    """
    if device.type in ("cpu", "meta"):
        return
    if cur is None or device.type != cur.type:
        raise RuntimeError(
            f"device_as_parameter: the graph references {device}, which is not the "
            f"current accelerator ({cur}); the traced graph cannot be made "
            f"device-agnostic for compile-on-one-rank."
        )
    if device.index is not None and device.index != cur.index:
        raise RuntimeError(
            f"device_as_parameter: the graph references {device}, whose index differs "
            f"from the current accelerator ({cur}); the traced graph cannot be made "
            f"device-agnostic for compile-on-one-rank."
        )


def _current_device_edge(tracer: _ProxyTracer, device: torch.device) -> Proxy:
    """Return a per-graph ``coor::current_device`` proxy for CooR, cached once per graph.

    Replaces a baked accelerator device operand (``cuda:0`` or bare ``cuda``) with a
    reference to a single node that, at runtime, yields each rank's specialized device
    (cuda:0 on rank 0, cuda:3 on rank 3). The node *call* is rank-agnostic; only its
    runtime return and ``node.meta["val"]`` vary, so ``.code`` matches across ranks (a
    graph fingerprint must therefore ignore the per-tensor devices in ``meta``).

    NOTE: a consumer that lowers this graph (e.g. inductor) cannot represent a
    device-returning op, so it must strip this node before lowering.
    """
    cached = tracer._current_device_node
    if cached is not None:
        return cached
    edge = tracer.create_proxy(
        "call_function", torch.ops.coor.current_device.default, (), {}
    )
    edge.node.meta["val"] = _coor_current_device()
    tracer._current_device_node = edge
    return edge


def _coor_traced_current_accelerator(tracer: _ProxyTracer) -> torch.device | None:
    """The current accelerator for this trace, read once (a cudaGetDevice) and cached on the
    tracer beside the current_device node, so the input check and the per-op device-operand
    rewrite together pay a single lookup per trace."""
    if tracer._coor_current_accelerator is None:
        tracer._coor_current_accelerator = _coor_current_accelerator()
    return tracer._coor_current_accelerator


def _coor_match_current_accelerator(tracer: _ProxyTracer, device: torch.device) -> bool:
    """Whether ``device`` should be replaced by the current-device node under CooR.

    True for the current accelerator (bare ``cuda`` or its current index); False for portable
    ``cpu``/``meta``; raises for a rank-specific device.
    """
    if device.type in ("cpu", "meta"):
        return False
    _coor_check_current_accelerator(device, _coor_traced_current_accelerator(tracer))
    return True


def proxy_call(
    proxy_mode: ProxyTorchDispatchMode,
    func: OpOverload,
    pre_dispatch: bool,
    args: tuple[object, ...],
    kwargs: dict[str, object],
) -> object:
    unrecognized_types: list[type] = []
    flat_args_kwargs, spec = pytree.tree_flatten((args, kwargs))

    def can_handle_tensor(x: Tensor) -> bool:
        r = type(x) in HANDLED_TYPES or has_proxy_slot(x, proxy_mode.tracer)
        if proxy_mode._allow_fake_constant:
            r = r or type(x) is torch._subclasses.FakeTensor
        if not r:
            unrecognized_types.append(type(x))
        return r

    # If there are any tensor subclasses, we need to handle those tensor subclasses first
    # TODO: we could use types to test this
    if not all(can_handle_tensor(x) for x in flat_args_kwargs if isinstance(x, Tensor)):
        not_implemented_log.debug(
            "ProxyTensorMode tensors without proxy had unrecognized subclasses: %s",
            unrecognized_types,
        )
        return NotImplemented

    r = maybe_handle_decomp(proxy_mode, func, args, kwargs)
    if r is not NotImplemented:
        _maybe_record_pointwise_barrier(func, proxy_mode)
        return r

    # For pre-autograd tracing, we do not want to run CompositeImplicit decomps.
    if (
        not pre_dispatch
        and func
        not in [
            torch.ops.aten.size.default,
            torch.ops.aten.stride.default,
            torch.ops.aten.storage_offset.default,
        ]
        and autograd_would_have_decomposed(func, flat_args_kwargs)
    ):
        with proxy_mode:
            r = func.decompose(*args, **kwargs)
            if r is not NotImplemented:
                return r

    if func is torch.ops.aten.is_nonzero.default:
        with proxy_mode:
            torch._check(
                args[0].numel() == 1,  # type: ignore[attr-defined]
                lambda: "Boolean value of Tensor with more than one value is ambiguous",
            )
            return (args[0] != 0).item()  # type: ignore[attr-defined]

    tracer = proxy_mode.tracer
    f_flat_args_kwargs, proxy_flat_args_kwargs, all_constant = (
        _fetch_proxies_and_all_constant_flag(flat_args_kwargs, tracer)
    )

    if torch.Tag.data_dependent_output in func.tags:
        # Check if all of the Tensor inputs are constants
        if all_constant:
            const_flat_args_kwargs = [
                t.constant if isinstance(t, _ProxyTensor) else t
                for t in f_flat_args_kwargs
            ]
            const_args, const_kwargs = pytree.tree_unflatten(
                const_flat_args_kwargs, spec
            )
            with unset_fake_temporarily():
                return func(*const_args, **const_kwargs)
        # If any of the Tensor inputs are "real" (not FakeTensor), we may
        # incorrectly burn in constants by allowing this access.  Raise
        # an error in this case
        if proxy_mode._error_on_data_dependent_ops and pytree.tree_all_only(
            Tensor, lambda t: not is_fake(t), (args, kwargs)
        ):
            raise RuntimeError(
                f"It appears that you're trying to get value out of a tracing tensor with {func} - erroring out! "
                "It's likely that this is caused by data-dependent control flow or similar.  "
                "It may be possible to trace this with dynamic shapes; try setting tracing_mode='symbolic' "
                "in your make_fx call."
            )

    # [device-as-parameter] Under compile-on-one-rank, replace a baked accelerator device
    # operand matching the current accelerator with a reference to a single current_device()
    # node, so the traced graph follows each rank's current device instead of the baked
    # device. Only the operand changes; the fake op below still runs with the real device.
    if _coor_enabled() and any(
        isinstance(e, torch.device) for e in proxy_flat_args_kwargs
    ):
        proxy_flat_args_kwargs = [
            _current_device_edge(tracer, e)
            if isinstance(e, torch.device)
            and _coor_match_current_accelerator(tracer, e)
            else e
            for e in proxy_flat_args_kwargs
        ]

    proxy_args, proxy_kwargs = pytree.tree_unflatten(proxy_flat_args_kwargs, spec)

    # When we trace through a torch.tensor invocation, you never actually
    # see a torch.ops.aten.tensor call. Instead, the way this function is
    # implemented internally is that we allocate a plain tensor (this is
    # *guaranteed* to be a plain tensor, we disable all modes when doing
    # so), and then call at::lift_fresh on it (to give modes a chance to do
    # their stuff).  Furthermore, the tensor argument to lift_fresh is guaranteed
    # to be freshly allocated, so we want lift_fresh to be a no-op (directly
    # returning the input argument).
    #
    # Here is the basic problem: when we trace this sequence of executions
    # into an FX graph, what happens to this call sequence?  Traditionally,
    # tensor constants get interned as buffers on the FX GraphModule.  But
    # this is dangerous.  Consider:
    #
    #       x = torch.tensor(1)
    #       x.add_(2)
    #
    # Naively, this traces into:
    #
    #       t = self._tensor_constant0  # initialized to torch.tensor(1)
    #       x = torch.ops.aten.lift_fresh(t)
    #       x.add_(2)
    #
    # If lift_fresh returns t directly, the subsequent add_ call will
    # modify the tensor constant. Really, the problem is we've violated
    # the invariant the argument to lift is fresh.  So what we should
    # preserve the invariant by replacing lift_fresh with lift_fresh_copy:
    #
    #       t = self._tensor_constant0  # initialized to torch.tensor(1)
    #       x = torch.ops.aten.lift_fresh_copy(t)
    #       x.add_(2)
    #
    # This is what the overload modification does.
    if func is torch.ops.aten.lift_fresh.default:
        func = torch.ops.aten.lift_fresh_copy.default

    proxy_out = proxy_mode.tracer.create_proxy(
        "call_function",
        func,
        proxy_args,
        proxy_kwargs,
        name=proxy_mode.tracer.graph._target_to_str(func.overloadpacket.__name__),
    )

    if proxy_mode.cuda_graph_tracing_mode:
        kernel_scope = mark_kernels({"make_fx_op": proxy_out.node.name})
        with _enable_thunkify(proxy_mode.tracer), kernel_scope:
            out = func(*args, **kwargs)
    else:
        with _enable_thunkify(proxy_mode.tracer):
            out = func(*args, **kwargs)

    # In some circumstances, we will be tracing in a situation where a tensor
    # is *statically* known to be a constant (currently, this only happens if
    # you run torch.tensor; deterministic factory functions like torch.arange
    # don't get this treatment).  When the tensor in question is small, it's
    # helpful to due constant propagation in case we call item() (in which
    # case we can return the constant value that is known, rather than give
    # an error.)  The logic here tests if constant propagation is possible
    # (because all of the inputs are constant).  If so, we disable fake tensor
    # mode (if it is on) and do true compute on the constant.
    #
    # It's worth highlighting that we're making a policy decision here.
    # There is a potential that the tensor is actually quite large, and we
    # don't actually want to run the compute.  The tensor being quite large
    # is one of the reasons why factory functions don't get this treatment
    # (since they can be quite large; if a parameter is initialized to a
    # constant value it will be!)  Similarly, there is also a potential
    # to run an operator that blows up the size of a small tensor; we don't
    # protect against this case, but we could force, e.g., only single
    # element constant computation by testing the numel of the result before
    # propagating const-ness.  Similarly, we don't require the constant to
    # live on CPU, but we could.
    any_constant = any(
        t.constant is not None
        for t in f_flat_args_kwargs
        if isinstance(t, _ProxyTensor)
    )

    constant = None

    def is_tensor_value_cacheable(t: Tensor) -> bool:
        # CUDA graph capture defers computation until replay, so no value is ready to cache.
        deferred = proxy_mode.cuda_graph_tracing_mode and t.is_cuda
        return not deferred and t.numel() <= CONSTANT_NUMEL_LIMIT

    # If this is a lift, the input tensor is guaranteed to be a
    # constant, so we keep a copy of the original argument along so
    # we can query it if we're asked to item() it at some later point
    if func is aten.lift_fresh_copy.default and is_tensor_value_cacheable(out):
        with unset_fake_temporarily():
            if not isinstance(args[0], (Proxy, Tensor)):
                raise AssertionError(f"Expected Proxy or Tensor, got {type(args[0])}")
            constant = args[0].clone()
    elif (
        torch.Tag.nondeterministic_seeded not in func.tags
        and all_constant
        and any_constant
        and pytree.tree_all_only(Tensor, is_tensor_value_cacheable, out)
    ):
        # NB: do NOT include factories as constants
        with unset_fake_temporarily():
            const_flat_args_kwargs = [
                t.constant if isinstance(t, _ProxyTensor) else t
                for t in f_flat_args_kwargs
            ]
            const_args, const_kwargs = pytree.tree_unflatten(
                const_flat_args_kwargs, spec
            )
            constant = func(*const_args, **const_kwargs)
    else:
        constant = None

    track_tensor_tree(
        out,
        proxy_out,
        # pyrefly: ignore[bad-argument-type]
        constant=constant,
        tracer=tracer,
    )
    _maybe_record_pointwise_barrier(func, proxy_mode)
    return out


class _SymNodeDict:
    """
    Wrapper around a dictionary that will hash SymInts with their nodes
    """

    def __init__(self) -> None:
        self.sym_node_dict: dict[PySymType, _PySymProxyType] = {}

    def __setitem__(self, key: PySymType, value: _PySymProxyType) -> None:
        # pyrefly: ignore [unsupported-operation]
        self.sym_node_dict[key.node] = value

    def __getitem__(self, key: PySymType) -> _PySymProxyType:
        # pyrefly: ignore [bad-index]
        return self.sym_node_dict[key.node]

    def __contains__(self, key: PySymType) -> bool:
        return key.node in self.sym_node_dict

    def get(
        self, key: PySymType, default: _PySymProxyType | None = None
    ) -> _PySymProxyType:
        # dict.get()'s annotation doesn't accept `None` when the value type
        # isn't Optional.
        return self.sym_node_dict.get(key.node, default)  # type: ignore[arg-type, return-value]

    def __iter__(self) -> Any:
        raise NotImplementedError

    def __len__(self) -> int:
        return len(self.sym_node_dict)


@dataclass
class _SympyExprTrackerValue:
    proxy: _PySymProxyType
    value: PySymType
    prev: _SympyExprTrackerValue | None = field(default=None, repr=False, compare=False)


def _lookup_sympy_expr(
    tracer: _ProxyTracer, expr: sympy.Expr
) -> _SympyExprTrackerValue | None:
    """
    Look up the SymNode that provides ``expr`` in ``sympy_expr_tracker``,
    skipping SymNodes whose lazy proxy is being computed: resolving through one
    of them would recurse back into it (e.g. sym_max(s0, 1) == s0 computed from
    an untracked s0 on DTensor's global sizes), so fall back to the provider it
    replaced.
    """
    entry = tracer.sympy_expr_tracker.get(expr)
    while entry is not None and entry.value.node in tracer.symnodes_being_forced:
        entry = entry.prev
    return entry


def _init_proxy_trackers(tracer: PythonKeyTracer | _GraphAppendingTracerEx) -> None:
    """Initialize the tracker dictionaries shared by PythonKeyTracer and _GraphAppendingTracerEx."""
    tracer.tensor_tracker = WeakTensorKeyDictionary()
    tracer.symnode_tracker = _SymNodeDict()
    tracer.script_object_tracker = WeakIdKeyDictionary(dict=None, ref_type=_WeakHashRef)
    tracer.opaque_tracker = WeakIdKeyDictionary()
    tracer._opaque_real_obj_proxy = {}
    tracer.sympy_expr_tracker = {}
    tracer.symnodes_being_forced = set()
    tracer._current_device_node = None
    tracer._coor_current_accelerator = None
    # Stores the torch function that was called during tracing
    tracer.torch_fn_metadata = None
    # Stores the counts for every torch function called. This is to help
    # distinguish between different calls to the same torch function.
    tracer.torch_fn_counts = {}
    tracer.enable_thunkify = False


class PythonKeyTracer(Tracer):
    # ScriptObject uses _WeakHashRef because the same C++ IValue can produce
    # different Python wrapper objects, so Python id() won't match.
    script_object_tracker: MutableMapping[torch.ScriptObject, Proxy]
    # FakeScriptObject/CustomClassBase uses WeakIdRef because distinct objects that
    # are value-equal (e.g. primal vs tangent opaques) must be tracked separately.
    opaque_tracker: MutableMapping[FakeScriptObject | CustomClassBase, Proxy]
    # Maps id(real_obj) -> proxy for opaque FSOs, so that multiple FSO wrappers
    # of the same real object (e.g. primal vs tangent) resolve to one proxy.
    _opaque_real_obj_proxy: dict[int, Proxy]
    symnode_tracker: _SymNodeDict
    sympy_expr_tracker: dict[sympy.Symbol, _SympyExprTrackerValue]
    symnodes_being_forced: set[SymNode]
    tensor_tracker: MutableMapping[Tensor, _ProxyTensor]
    # [device-as-parameter] the single current_device() node for this graph (CooR)
    _current_device_node: Proxy | None
    # [device-as-parameter] current accelerator for this graph, read once (None = not yet)
    _coor_current_accelerator: torch.device | None
    torch_fn_metadata: OpOverload | None
    torch_fn_counts: dict[OpOverload, int]
    enable_thunkify: bool = False

    def __init__(self, *, autowrap_modules: tuple[types.ModuleType, ...] = ()) -> None:
        super().__init__(autowrap_modules=autowrap_modules)
        _init_proxy_trackers(self)

    # In general, we don't want to make modules leaves. In principle, users of
    # this tracer might want to override this in order to turn a couple specific
    # modules into leaves in the traced graph.
    def call_module(
        self,
        m: Module,
        forward: Callable[..., Any],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        return forward(*args, **kwargs)

    # We don't want to turn getattr calls into proxies. So we just return the actual value.
    def getattr(
        self, attr: str, attr_val: object, parameter_proxy_cache: dict[str, Proxy]
    ) -> object:
        return attr_val

    def create_arg(self, a: object) -> fx.node.Node:
        # The checks below don't apply to these types; see _create_arg_common.
        handler = _create_arg_common.get(type(a))
        if handler is not None:
            return handler(self, a)

        if isinstance(a, torch.nn.Parameter):
            for n, p in self.root.named_parameters():
                if a is p:
                    return self.create_node("get_attr", n, (), {})

            qualname = self.get_fresh_qualname("_param_constant")
            setattr(self.root, qualname, a)

            return self.create_node("get_attr", qualname, (), {})
        elif isinstance(a, py_sym_types):
            if a.node.constant is None:
                raise AssertionError("a.node.constant should not be None")
            # pyrefly: ignore [bad-return]
            return a.constant

        # Try reconstructing untracked opaque reference types from existing
        # graph inputs (e.g. derive a DeviceMesh submesh from its root mesh).
        if isinstance(a, (FakeScriptObject, CustomClassBase)):
            node = self._try_reconstruct_opaque(a)
            if node is not None:
                return node

        return super().create_arg(a)  # type: ignore[return-value]

    def _try_reconstruct_opaque(
        self, a: FakeScriptObject | CustomClassBase
    ) -> fx.node.Node | None:
        """Try to reconstruct an opaque object from existing graph inputs.

        When make_fx encounters an untracked opaque reference type (e.g. a
        DeviceMesh submesh captured by a backward closure), this method checks
        if the type has a registered reconstruct_fn that can derive the object
        from inputs already in the graph.  Returns an FX Node on success,
        None on failure (falls back to get_attr constant).
        """
        real_obj: CustomClassBase = a.real_obj if isinstance(a, FakeScriptObject) else a

        if not is_opaque_symbolic_type(type(real_obj)):
            return None

        reconstruct_fn = get_reconstruct_fn(type(real_obj))
        if reconstruct_fn is None:
            return None

        def get_tracked_proxy(obj: CustomClassBase) -> Proxy | None:
            proxy = self._opaque_real_obj_proxy.get(id(obj))
            if proxy is not None:
                return proxy
            proxy = get_proxy_slot(obj, self, None)
            if proxy is not None:
                return proxy
            # The object may be identity-different but equal to a tracked
            # FSO's real_obj. This happens because maybe_to_fake_obj creates
            # a new DeviceMesh wrapper, so the FSO's real_obj is a distinct
            # object from the one held by submesh._root_mesh. Equality
            # comparison is needed, not identity.
            for tracked_obj, p in self.opaque_tracker.items():
                if not isinstance(tracked_obj, FakeScriptObject):
                    continue
                if tracked_obj.real_obj == obj:
                    return p
            return None

        result = reconstruct_fn(real_obj, get_tracked_proxy, self)
        if result is None:
            return None

        # The reconstruct_fn dispatches through a custom op with a Proxy
        # argument, which goes through Proxy.__torch_function__.  That path
        # creates a graph node but does NOT populate meta["val"] (unlike the
        # ProxyTorchDispatchMode.__torch_dispatch__ path which calls
        # track_tensor_tree).  Set it here so downstream consumers (e.g. the
        # min-cut partitioner) can classify the node correctly.
        if "val" not in result.node.meta:
            set_meta(result, a)

        # Also register for the *input* object so dedup works for re-encounters.
        set_proxy_slot(a, self, result)
        if id(real_obj) not in self._opaque_real_obj_proxy:
            self._opaque_real_obj_proxy[id(real_obj)] = result

        return result.node

    @overload
    def unwrap_proxy(self, e: Tensor) -> Proxy | Tensor: ...

    @overload
    def unwrap_proxy(self, e: PySymType) -> Proxy | PySymType: ...

    @overload
    def unwrap_proxy(self, e: _AnyScriptObjectType) -> Proxy | _AnyScriptObjectType: ...

    def unwrap_proxy(self, e: T) -> object:
        if isinstance(e, Tensor):
            return get_proxy_slot(e, self, e, lambda x: x.proxy)  # type: ignore[attr-defined]
        elif isinstance(e, py_sym_types):
            return get_proxy_slot(e, self, e, lambda e: e.force())
        elif isinstance(e, _AnyScriptObject) or is_custom_class_obj(e):
            return get_proxy_slot(e, self, e)
        else:
            return e

    def create_node(
        self,
        kind: str,
        target: Target,
        args: tuple[Argument, ...],
        kwargs: dict[str, Argument],
        name: str | None = None,
        type_expr: Any | None = None,
    ) -> torch.fx.Node:
        node = super().create_node(kind, target, args, kwargs, name, type_expr)  # type: ignore[arg-type]

        if node.op in ["placeholder", "output"] and "stack_trace" in node.meta:
            del node.meta["stack_trace"]

        if kind == "get_attr":
            if not isinstance(target, str):
                raise AssertionError(f"Expected str, got {type(target)}")
            attr = getattr(self.root, target)
            if isinstance(attr, torch.Tensor):
                with disable_proxy_modes_tracing():
                    node.meta["val"] = extract_val(attr)

        def map_fn(v: Any) -> _ExtractValType | None:
            if not isinstance(v, torch.fx.Node) or "val" not in v.meta:
                return None
            val = v.meta["val"]
            # other subclasses like FunctionalTensor error on `extract_val`
            # "Attempting to use FunctionalTensor on its own." just store FakeTensors for now
            if isinstance(val, torch.Tensor) and not is_fake_tensor(val):
                return None
            return extract_val(v.meta["val"])

        if _should_save_eager_input_vals(target, (args, kwargs)):
            # NOTE "eager_input_vals"
            # We save the original (args, kwargs) FakeTensor values for nodes
            # that have exact stride requirements. This is useful downstream.
            # We use this information inside Inductor to ensure that inputs to
            # stride-sensitive operators have the correct strides.
            arg_inp, kwarg_inp = torch.fx.node.map_aggregate((args, kwargs), map_fn)  # type: ignore[misc, arg-type]
            node.meta["eager_input_vals"] = (arg_inp, kwarg_inp)

        return node


def _should_save_eager_input_vals(
    target: Any,
    args_kwargs: tuple[tuple[Argument, ...], dict[str, Argument]] | None = None,
) -> bool:
    from torch._higher_order_ops.invoke_subgraph import InvokeSubgraphHOP
    from torch._higher_order_ops.user_kernel_hop import get_user_kernel_hop_info

    if not callable(target):
        return False
    if (
        isinstance(target, InvokeSubgraphHOP)
        or get_user_kernel_hop_info(target) is not None
    ):
        return True
    if args_kwargs is not None and (
        target is torch.ops.higher_order.auto_functionalized
        or target is torch.ops.higher_order.auto_functionalized_v2
    ):
        args = args_kwargs[0]
        if not isinstance(
            args[0], (torch._ops.OpOverload, torch._ops.HigherOrderOperator)
        ):
            raise AssertionError(
                f"Expected OpOverload or HigherOrderOperator, got {type(args[0])}"
            )
        return _should_save_eager_input_vals(args[0], None)
    if target is torch.ops.higher_order.with_effects:
        # TODO: inductor lowering for with_effects needs to be updated to propagate
        # the arg_kwarg_vals
        return False
    if isinstance(target, torch._ops.HigherOrderOperator):
        if pytree.tree_any(_should_save_eager_input_vals, args_kwargs):
            raise RuntimeError(
                f"NYI: The HOP {target} has an input that is an OpOverload that "
                f"needs exact strides. We probably need special logic to "
                f"propagate the FakeTensor vals. Please file an issue."
            )
    if isinstance(target, torch._ops.OpOverload):
        from torch._library.utils import get_layout_constraint_tag

        return get_layout_constraint_tag(target) == torch._C.Tag.needs_exact_strides
    return False


def _make_temp_remove_mode_context_manager(
    mode_ty: type[TorchFunctionMode],
) -> Callable[[], _GeneratorContextManager[TorchFunctionMode | None]]:
    @contextmanager
    def context_manager_fn() -> Generator[TorchFunctionMode | None, None, None]:
        from torch.overrides import _len_torch_function_stack, _pop_mode, _push_mode

        temp_elements = []
        removed_mode = None

        while _len_torch_function_stack() > 0:
            mode = _pop_mode()
            if isinstance(mode, mode_ty):
                removed_mode = mode
                break
            else:
                temp_elements.append(mode)

        for mode in reversed(temp_elements):
            _push_mode(mode)

        try:
            yield removed_mode

        finally:
            if removed_mode is not None:
                count = len(temp_elements)
                while count > 0:
                    mode = _pop_mode()
                    count -= 1

                temp_elements.append(removed_mode)

                for mode in reversed(temp_elements):
                    _push_mode(mode)

    return context_manager_fn


@torch._disable_dynamo
def dispatch_trace(
    root: Module | Callable[..., Any],
    tracer: Tracer,
    concrete_args: tuple[object, ...] | None = None,
) -> GraphModule:
    graph = tracer.trace(root, concrete_args)  # type: ignore[arg-type]

    # NB: be careful not to DCE .item() calls
    def impure_pred(n: fx.Node) -> bool:
        from .symbolic_shapes import is_accessor_node

        # Always defer to the built-in notion of impure
        if n.is_impure():
            return True

        # Accessors always OK to DCE
        if is_accessor_node(n):
            return False

        # If the operator in question takes SymInt args to SymInt output,
        # we assume it's pure and OK to DCE
        if (
            isinstance(n.meta.get("val"), py_sym_types)
            and
            # NB: constant args ok
            all(
                isinstance(a.meta.get("val"), py_sym_types)
                for a in n.args
                if isinstance(a, fx.Node)
            )
        ):
            return False

        # No idea, just assume it's not OK
        return True

    graph.eliminate_dead_code(impure_pred)
    from torch._inductor.fx_passes.dedupe_symint_uses import dedupe_symints

    dedupe_symints(graph)
    name = root.__class__.__name__ if isinstance(root, Module) else root.__name__
    return fx._lazy_graph_module._make_graph_module(tracer.root, graph, name)


def wrap_key(
    f: Callable[[Unpack[_Ts]], R],
    tensors: tuple[*_Ts],
    tracer: _ProxyTracer,
    pre_dispatch: bool,
) -> Callable[_P, R]:
    flat_tensors, _tensors_spec = pytree.tree_flatten(tensors)

    @functools.wraps(f)
    def wrapped(*proxies: _P.args, **_unused: _P.kwargs) -> R:
        nonlocal tensors

        flat_proxies, _proxies_spec = pytree.tree_flatten(proxies)
        if len(flat_proxies) != len(flat_tensors):
            raise AssertionError(
                f"Expected same length: {len(flat_proxies)} vs {len(flat_tensors)}"
            )
        with disable_proxy_modes_tracing() as m:
            if not isinstance(m, ProxyTorchDispatchMode):
                raise AssertionError(f"Expected ProxyTorchDispatchMode, got {type(m)}")
            track_tensor_tree(flat_tensors, flat_proxies, constant=None, tracer=tracer)
            # `wrap_key` is the make_fx input-placeholder path. Keep scalar
            # metadata here instead of teaching recursive output tracking to
            # treat arbitrary primitive leaves as proxy-trackable values.
            for input_value, proxy in zip(flat_tensors, flat_proxies):
                if isinstance(input_value, (int, float, bool)) and isinstance(
                    proxy, fx.Proxy
                ):
                    set_meta(proxy, input_value)

        # [device-as-parameter] Under compile-on-one-rank a graph input on a non-current
        # accelerator is rank-specific and can't be made device-agnostic (the wrapper
        # resolves a single current device at runtime, so the whole graph must live on it).
        # Inductor's pattern-matcher templates are traced with CooR off, so this only sees
        # real user graphs, not internal fixed-device template traces.
        if _coor_enabled():
            cur = _coor_traced_current_accelerator(tracer)
            for input_value in flat_tensors:
                if isinstance(input_value, torch.Tensor):
                    _coor_check_current_accelerator(input_value.device, cur)

        if getattr(tracer, "proxy_module_inputs", False):
            tensors = [  # type: ignore[assignment, var-annotated]
                p if isinstance(t, torch.nn.Module) else t
                for t, p in zip(tensors, proxies)  # type: ignore[arg-type]
            ]

        def get_tensor_proxy_slot(t: Tensor) -> Tensor | Proxy:
            return get_proxy_slot(t, tracer, t, lambda x: x.proxy)  # type: ignore[attr-defined]

        out = f(*tensors)  # type:ignore[call-arg]
        out = pytree.tree_map_only(Tensor, get_tensor_proxy_slot, out)
        out = pytree.tree_map_only(
            _AnyScriptObject, lambda t: get_proxy_slot(t, tracer, t, lambda x: x), out
        )
        out = pytree.tree_map_only(
            CustomClassBase, lambda t: get_proxy_slot(t, tracer, t, lambda x: x), out
        )

        def get_sym_proxy_slot(t: PySymType) -> Proxy:
            return get_proxy_slot(t, tracer).force()

        out = pytree.tree_map_only(py_sym_types, get_sym_proxy_slot, out)
        return out

    return wrapped


# TODO: Make downstream users of this work with OperatorBase
ORIGINAL_ATEN: contextvars.ContextVar[object | None] = contextvars.ContextVar(
    "ORIGINAL_ATEN", default=None
)


@contextmanager
def set_original_aten_op(
    func: OpOverload | torch._ops.HigherOrderOperator,
    *,
    destination: Tensor | None = None,
) -> Generator[None, None, None]:
    if ORIGINAL_ATEN.get() is None and fx_traceback.has_preserved_node_meta():
        token = ORIGINAL_ATEN.set(func)
        fx_traceback.current_meta["original_aten"] = func
        previous_mutation = fx_traceback.current_meta.get("original_aten_mutation")
        try:
            if destination is not None:
                fx_traceback.current_meta["original_aten_mutation"] = (
                    _original_mutation_destination(destination),
                    None,
                )
            yield
        finally:
            ORIGINAL_ATEN.reset(token)
            fx_traceback.current_meta["original_aten"] = None
            if destination is not None:
                if previous_mutation is None:
                    fx_traceback.current_meta.pop("original_aten_mutation", None)
                else:
                    fx_traceback.current_meta["original_aten_mutation"] = (
                        previous_mutation
                    )
    else:
        yield


def _is_original_aten_mutation(
    node: fx.Node, *, allow_destination_cast: bool = True
) -> bool:
    from torch._library._out_variant import get_out_arg_names, to_out_variant
    from torch.fx.passes.reinplace import _maybe_get_inplace_op
    from torch.utils._python_dispatch import _disable_current_modes

    from .symbolic_shapes import statically_known_true, sym_eq

    original = node.meta.get("original_aten")
    # Functional out wrappers cast to the destination dtype after arithmetic.
    # Only that final cast completes the exact native producer's storage write.
    if (
        allow_destination_cast
        and node.target == torch.ops.prims.convert_element_type.default
    ):
        source = node.args[0]
        if not isinstance(source, fx.Node):
            return False
        mutation = node.meta.get("original_aten_mutation")
        source_mutation = source.meta.get("original_aten_mutation")
        value = node.meta.get("val")
        with disable_proxy_modes_tracing(), _disable_current_modes():
            return (
                isinstance(mutation, tuple)
                and isinstance(source_mutation, tuple)
                and isinstance(mutation[0], Tensor)
                and isinstance(source_mutation[0], Tensor)
                and isinstance(value, Tensor)
                and value.dtype == mutation[0].dtype
                and statically_known_true(sym_eq(value.size(), mutation[0].size()))
                and source_mutation[0].untyped_storage()
                == mutation[0].untyped_storage()
                and source.meta.get("original_aten") == original
                and _is_original_aten_mutation(source, allow_destination_cast=False)
            )
    return (
        isinstance(original, OpOverload)
        and isinstance(node.target, OpOverload)
        and original._schema.is_mutable
        and (
            _maybe_get_inplace_op(node.target) == original
            or (
                torch.Tag.out in original.tags
                and not node.target._schema.is_mutable
                and len(get_out_arg_names(original)) == 1
                and to_out_variant(node.target) == original
            )
        )
    )


def _normalize_original_aten_index(
    index: int | SymInt | sympy.Expr,
    size: int | SymInt | sympy.Expr,
    *,
    clamp: bool,
) -> int | SymInt | sympy.Expr:
    import sympy

    from torch.utils._sympy.functions import Max, Min

    minimum, maximum = (
        (Min, Max)
        if isinstance(index, sympy.Expr) or isinstance(size, sympy.Expr)
        else (torch.sym_min, torch.sym_max)
    )
    # Integer sign indicator: one for a negative index, zero otherwise.
    # Min/Max retain symbolic semantics in every existing size printer.
    normalized = index + size * minimum(maximum(-index, 0), 1)
    return maximum(0, minimum(size, normalized)) if clamp else normalized


def _replay_original_aten_view(
    native: Tensor,
    target: OpOverload,
    args: tuple[object, ...],
    kwargs: dict[str, object],
    reference: fx.Node | None,
) -> Tensor:
    from .symbolic_shapes import statically_known_true, sym_eq

    if reference is not None and target in (
        torch.ops.aten.select.int,
        torch.ops.aten.slice.Tensor,
    ):
        value = reference.meta.get("val")
        base = cast(fx.Node, reference.args[0]).meta.get("val")
        if (
            isinstance(value, Tensor)
            and isinstance(base, Tensor)
            and native.dtype == base.dtype == value.dtype
            and native.device == base.device == value.device
            and value.untyped_storage() == base.untyped_storage()
            and statically_known_true(sym_eq(native.size(), base.size()))
        ):
            # Equal base sizes and the same captured view arguments determine
            # the same logical output size. Retain that binding, including an
            # undecidable/empty slice extent, instead of allocating fresh sizes.
            parameters = {
                argument.name: value
                for argument, value in zip(target._schema.arguments[1:], args)
            }
            parameters.update(kwargs)
            dim = int(cast(int, parameters.get("dim", 0)))
            if dim < 0:
                dim += native.dim()
            strides = list(native.stride())
            is_slice = target == torch.ops.aten.slice.Tensor
            index = parameters.get("start", 0) if is_slice else parameters["index"]
            if index is None:
                index = 0
            normalized = _normalize_original_aten_index(
                cast(int | SymInt, index), native.size(dim), clamp=is_slice
            )
            offset = native.storage_offset() + normalized * native.stride(dim)
            if is_slice:
                strides[dim] *= cast(int, parameters.get("step", 1))
            else:
                del strides[dim]
            # Native coordinates preserve slice endpoints on either axis;
            # scalar storage-offset decoding cannot distinguish an empty carry.
            return native.as_strided(value.size(), strides, offset)
    # Other views retain their operator semantics, including absolute offsets
    # and dtype-reinterpreting views. Inverse eligibility still checks geometry.
    return target(native, *args, **kwargs)


def _original_aten_mutation_storages(graph: fx.Graph) -> set[int]:
    return {
        mutation[0].untyped_storage()._cdata
        for node in graph.nodes
        if isinstance(mutation := node.meta.get("original_aten_mutation"), tuple)
        and isinstance(mutation[0], Tensor)
        and is_fake_tensor(mutation[0])
    }


def _preserve_original_aten_mutation_storage(
    node: fx.Node,
    old: Any,
    new: Any,
    native_storages: set[int],
    args_kwargs: Any,
) -> bool:
    from torch.fx.passes.reinplace import _is_view_op
    from torch.utils._python_dispatch import _disable_current_modes

    from .symbolic_shapes import statically_known_true, sym_eq

    if not (
        isinstance(old, Tensor)
        and isinstance(new, Tensor)
        and is_fake_tensor(old)
        and is_fake_tensor(new)
        and node.op == "call_function"
        and not _is_view_op(node.target)
        and (mode := maybe_get_fake_mode(new)) is not None
        and maybe_get_fake_mode(old) is mode
        and maybe_get_fake_constant(old) is None
        and maybe_get_fake_constant(new) is None
        and maybe_get_real_tensor(old) is None
        and maybe_get_real_tensor(new) is None
        and old.layout == new.layout == torch.strided
        and old.untyped_storage()._cdata in native_storages
        and old.dtype == new.dtype
        and old.device == new.device
        and old.is_neg() == new.is_neg()
        and old.is_conj() == new.is_conj()
        and statically_known_true(sym_eq(old.size(), new.size()))
        and statically_known_true(sym_eq(old.stride(), new.stride()))
        and statically_known_true(old.storage_offset() == new.storage_offset())
    ):
        return False
    input_storages = {
        value.untyped_storage()._cdata
        for value in pytree.tree_leaves(args_kwargs)
        if isinstance(value, Tensor) and value.layout == torch.strided
    }
    old_storage = old.untyped_storage()._cdata
    new_storage = new.untyped_storage()._cdata
    if (
        old_storage in input_storages
        or new_storage in input_storages
        or old_storage == new_storage
    ):
        return False
    # Keep fresh value/symbol metadata; preserve only the existing allocation token.
    with disable_proxy_modes_tracing(), _disable_current_modes(), mode, torch.no_grad():
        new.set_(old.untyped_storage(), new.storage_offset(), new.size(), new.stride())
    return True


def _original_aten_view_mutation_base(node: fx.Node) -> Tensor | None:
    from torch.fx.passes.reinplace import _VIEW_INVERSE_MAP
    from torch.utils._python_dispatch import _disable_current_modes

    from .symbolic_shapes import (
        _ignore_fresh_unbacked_symbols_tls_context,
        statically_known_true,
        sym_eq,
    )

    canonical_reference = None
    original = node.meta.get("original_aten")
    mutation = node.meta.get("original_aten_mutation")
    result = (
        mutation[1]
        if isinstance(mutation, tuple) and isinstance(mutation[1], Tensor)
        else node.meta.get("val")
    )
    if (
        node.target in _VIEW_INVERSE_MAP
        and isinstance(original, OpOverload)
        and original._schema.is_mutable
        and isinstance(mutation, tuple)
        and isinstance(native := mutation[0], Tensor)
        and isinstance(result, Tensor)
        and node.args
        and isinstance(base := node.args[0], fx.Node)
        and isinstance(base_value := base.meta.get("val"), Tensor)
    ):
        native_device = native.device

        def matches_base(candidate: Tensor, metadata: Tensor = base_value) -> bool:
            return (
                candidate.dtype == metadata.dtype == result.dtype
                and candidate.device
                == metadata.device
                == result.device
                == native_device
                and all(
                    statically_known_true(sym_eq(a, b))
                    for a, b in (
                        (candidate.size(), metadata.size()),
                        (candidate.stride(), metadata.stride()),
                        (candidate.storage_offset(), metadata.storage_offset()),
                        (candidate.size(), result.size()),
                    )
                )
            )

        if isinstance(mutation[1], Tensor) and matches_base(native):
            return native
        reference = base
        while reference is not None:
            reference_value = reference.meta.get("val")
            if not isinstance(reference_value, Tensor):
                break
            native_base = _original_mutation_destination(
                reference_value, node=reference
            )
            if (
                isinstance(native_base, Tensor)
                and native.untyped_storage()._cdata
                == native_base.untyped_storage()._cdata
            ):
                if matches_base(native_base):
                    return native_base
                if matches_base(native_base, reference_value):
                    # Materialization may change layout; replay below must
                    # reproduce the captured mutation view of its native owner.
                    canonical_reference = native_base
                    break
            reference_mutation = reference.meta.get("original_aten_mutation")
            if not (
                reference.meta.get("original_aten") == original
                and isinstance(reference_mutation, tuple)
                and isinstance(reference_mutation[0], Tensor)
                and isinstance(reference_mutation[1], Tensor)
                and reference_mutation[0].untyped_storage()._cdata
                == native.untyped_storage()._cdata
                and reference.args
                and isinstance(reference.args[0], fx.Node)
                and isinstance(input_value := reference.args[0].meta.get("val"), Tensor)
                and input_value.dtype == reference_value.dtype
                and input_value.device == reference_value.device
                and statically_known_true(
                    sym_eq(input_value.size(), reference_value.size())
                )
            ):
                break
            reference = reference.args[0]
    if not (
        node.target in _VIEW_INVERSE_MAP
        and isinstance(original, OpOverload)
        and original._schema.is_mutable
        and isinstance(mutation, tuple)
        and isinstance(mutation[0], Tensor)
        and len(node.args) >= 2
        and isinstance(base := node.args[0], fx.Node)
        and isinstance(source := node.args[1], fx.Node)
        and source.meta.get("original_aten") == original
        and (
            _is_original_aten_mutation(source)
            or _original_aten_view_mutation_base(source) is not None
        )
    ):
        return None
    source_mutation = source.meta.get("original_aten_mutation")
    if not (
        isinstance(source_mutation, tuple)
        and isinstance(source_mutation[0], Tensor)
        and mutation[0].untyped_storage() == source_mutation[0].untyped_storage()
    ):
        return None
    if canonical_reference is not None:
        native = canonical_reference
    elif mutation[1] is None:
        native = _original_mutation_destination(base.meta["val"], node=base)
    else:
        # The completed writeback already captured its canonical base.
        native = mutation[0]
    with (
        disable_proxy_modes_tracing(),
        _disable_current_modes(),
        _ignore_fresh_unbacked_symbols_tls_context(),
    ):
        if native is None or not statically_known_true(
            sym_eq(native.size(), node.meta["val"].size())
        ):
            return None
        args, kwargs = pytree.tree_map(
            lambda arg: arg.meta["val"] if isinstance(arg, fx.Node) else arg,
            (node.args[2:], node.kwargs),
        )
        target = _VIEW_INVERSE_MAP[node.target]
        references = [
            user
            for user in base.users
            if user.target == target
            and user.args[0] is base
            and user.args[1:] == node.args[2:]
            and user.kwargs == node.kwargs
        ]
        expected = source_mutation[0]
        for reference in references or [None]:
            view = _replay_original_aten_view(native, target, args, kwargs, reference)
            if (
                isinstance(expected, Tensor)
                and view.dtype == expected.dtype
                and view.device == expected.device
                and view.untyped_storage() == expected.untyped_storage()
                and all(
                    statically_known_true(sym_eq(a, b))
                    for a, b in (
                        (view.size(), expected.size()),
                        (view.stride(), expected.stride()),
                        (view.storage_offset(), expected.storage_offset()),
                    )
                )
            ):
                return native
    return None


def _original_mutation_destination(
    destination: Tensor, *, node: fx.Node | None = None
) -> Tensor | None:
    from torch.fx.passes.reinplace import _is_view_op
    from torch.utils._python_dispatch import _disable_current_modes

    from .symbolic_shapes import (
        _ignore_fresh_unbacked_symbols_tls_context,
        statically_known_true,
        sym_eq,
    )

    if destination.layout != torch.strided:
        return None
    # Resolve before dead-code removal: a later out= write can erase the earlier
    # functional result, while both native writes still own the same storage.
    if node is None:
        mode = get_innermost_proxy_mode()
        slot = get_proxy_slot(destination, mode.tracer, None) if mode else None
        node = slot.proxy.node if slot is not None else None
    views = []
    while node is not None:
        mutation = node.meta.get("original_aten_mutation")
        canonical_base = (
            _original_aten_view_mutation_base(node)
            if isinstance(mutation, tuple)
            else None
        )
        if isinstance(mutation, tuple) and (
            _is_original_aten_mutation(node) or canonical_base is not None
        ):
            original, result = mutation[:2]
            if canonical_base is not None:
                original = canonical_base
            if isinstance(original, Tensor) and isinstance(result, Tensor):
                # Replay describes metadata, not graph operations or fresh outputs.
                with (
                    disable_proxy_modes_tracing(),
                    _disable_current_modes(),
                    _ignore_fresh_unbacked_symbols_tls_context(),
                ):
                    # A resizing write no longer has the captured geometry.
                    if not statically_known_true(
                        sym_eq(original.size(), result.size())
                    ):
                        break
                    for reference in reversed(views):
                        args, kwargs = pytree.tree_map(
                            lambda arg: arg.meta["val"]
                            if isinstance(arg, fx.Node)
                            else arg,
                            (reference.args[1:], reference.kwargs),
                        )
                        original = _replay_original_aten_view(
                            original, reference.target, args, kwargs, reference
                        )
                    return snapshot_fake(original)
        # Only views of the current fake storage can lead to its native owner.
        if not (
            isinstance(node.target, OpOverload)
            and _is_view_op(node.target)
            and node.args
            and isinstance(node.args[0], fx.Node)
            and isinstance(value := node.meta.get("val"), Tensor)
            and isinstance(base := node.args[0].meta.get("val"), Tensor)
            and value.untyped_storage() == base.untyped_storage()
        ):
            break
        views.append(node)
        node = node.args[0]
    with (
        disable_proxy_modes_tracing(),
        _disable_current_modes(),
        _ignore_fresh_unbacked_symbols_tls_context(),
    ):
        return snapshot_fake(destination)


class TorchFunctionMetadataMode(TorchFunctionMode):
    def __init__(self, tracer: _ProxyTracer) -> None:
        self.tracer = tracer

    def __torch_function__(
        self,
        func: OpOverload,
        types: tuple[torch._C._TensorMeta, ...],
        args: tuple[object, ...] = (),
        kwargs: dict[str, object] | None = None,
    ) -> object:
        kwargs = kwargs or {}
        # pyrefly: ignore [bad-assignment]
        self.tracer.torch_fn_metadata = func
        self.tracer.torch_fn_counts[func] = self.tracer.torch_fn_counts.get(func, 0) + 1
        if (
            func is torch.ops.aten.size.default
            and len(args) == 1
            and isinstance(args[0], Tensor)
            and any(isinstance(s, py_sym_types) for s in args[0].size())
        ):
            return torch.ops.aten.sym_size.default(*args, **kwargs)
        return func(*args, **kwargs)


_temp_remove_metadata_torch_function_mode = _make_temp_remove_mode_context_manager(
    TorchFunctionMetadataMode
)


# This mode is **only** used for pre_dispatch tracing.
# In particular, we need to make sure that autograd/autocast API's
# that do not desugar into dispatcher operators stay in the graph.
class PreDispatchTorchFunctionMode(TorchFunctionMode):
    def __init__(self, tracer: _ProxyTracer) -> None:
        self.tracer = tracer
        # The input to torch.amp.autocast_mode._exit_autocast graph node should be the
        # enter_autocast node. So we have to save the enter autocast node here, and assign it
        # to the exit_autocast call_function node.
        self.enter_autocast_nodes: list[torch.fx.Node] = []
        # Autocasts entered during pre-dispatch tracing and not exited yet.
        # Only the latest one can exit, so each exit pairs with its enter node.
        self.entered_autocasts: list[torch.amp.autocast_mode.autocast] = []

    def __torch_function__(
        self,
        func: OpOverload | Callable[..., Any],
        types: tuple[torch._C._TensorMeta, ...],
        args: tuple[object, ...] = (),
        kwargs: dict[str, object] | None = None,
    ) -> object:
        kwargs = kwargs or {}
        if func in _side_effectful_need_to_be_preserved_pre_dispatch:
            # It's for passing the export verifier which needs to verify the meta['val']
            # TODO(tmanlaibaatar): we should systematically couple it with export verifier,
            # instead of hardcoding it here.
            # T203648563
            if func is torch.amp.autocast_mode._exit_autocast:
                enter_node = self.enter_autocast_nodes.pop()
                args = (enter_node,)
            node = self.tracer.create_node("call_function", func, args, {})  # type: ignore[arg-type]
            if func is torch.amp.autocast_mode._enter_autocast:
                self.enter_autocast_nodes.append(node)
            if func in [
                torch._C._set_grad_enabled,
                torch.amp.autocast_mode._enter_autocast,
                torch.amp.autocast_mode._exit_autocast,
            ]:
                node.meta["val"] = None
            # For autocast, the python APIs run so we don't have to run them again
            # here.
            if func is torch._C._set_grad_enabled:
                # pyrefly: ignore [bad-argument-type]
                func(*args, **kwargs)
            return node
        # We need more complicated handling here because the inputs
        # to these functions are sometimes tensors or symints where
        # we need to fetch the proxies properly.
        if func in _functorch_predispatch_functions:
            _, proxies, _ = _fetch_proxies_and_all_constant_flag(args, self.tracer)
            out_proxy = self.tracer.create_proxy(
                "call_function",
                func,
                proxies,
                kwargs,
            )
            res = func(*args, **kwargs)
            # Inside jvp, the detach that snapshot_fake calls on a wrapped
            # tensor subclass goes through C++ functorch dispatch keys, which
            # could wrap the result as a grad tracking tensor again, so the jvp
            # calls track their results with functorch disabled. The vmap calls
            # do not need that, and nested vmap over a wrapped subclass fails
            # with it.
            if func in _jvp_predispatch_functions:
                with torch._C._DisableFuncTorch():
                    track_tensor_tree(res, out_proxy, constant=None, tracer=self.tracer)
            else:
                track_tensor_tree(res, out_proxy, constant=None, tracer=self.tracer)
            return res
        return func(*args, **kwargs)


_temp_remove_pre_dispatch_torch_function_mode = _make_temp_remove_mode_context_manager(
    PreDispatchTorchFunctionMode
)


class ProxyTorchDispatchMode(TorchDispatchMode):
    # Ensure this is read-only; this exists only for legacy reasons
    @property
    def enable_tracing(self) -> bool:
        return True

    def __init__(
        self,
        tracer: _ProxyTracer,
        tracing_mode: _TracingMode,
        pre_dispatch: bool = False,
        _allow_fake_constant: bool = False,
        _error_on_data_dependent_ops: bool = True,
        decomposition_table: Mapping[OpOverload, Callable[..., Any]] | None = None,
    ) -> None:
        dk = torch._C.DispatchKey.PreDispatch if pre_dispatch else None
        super().__init__(dk)
        self.tracer = tracer
        self.tracing_mode = tracing_mode
        self.cuda_graph_tracing_mode = tracing_mode == "cuda_graph"
        self.pre_dispatch = pre_dispatch
        self._allow_fake_constant = _allow_fake_constant
        self._error_on_data_dependent_ops = _error_on_data_dependent_ops
        # Indicates to our torch_dispatch dispatching infra that
        # this is an "infra" mode with lower dispatching precedence.
        self._mode_key = torch._C._TorchDispatchModeKey.PROXY
        # Every time we enter a mode, we maintain a stack telling us what the previous
        # ProxyTorchDispatchMode state was (if there was any).
        # This lets us properly reset the state on exit.
        self.enter_stack: list[ProxyTorchDispatchMode | None] = []
        self.decomposition_table: Mapping[OpOverload, Callable[..., Any]] = (
            decomposition_table or {}
        )
        self._decomposition_table_stack: list[
            Mapping[OpOverload, Callable[..., Any]]
        ] = []
        self.decomp_layers: int = 0
        # See invoke_subgraph
        self._invoke_subgraph_names: set[str] = set()
        self._invoke_subgraph_cache: dict[
            torch.fx.GraphModule | FunctionalizeCtxWrapper, str
        ] = {}
        from torch._inductor import config

        self.emulate_precision_casts: bool = config.emulate_precision_casts

    @count
    def __torch_dispatch__(
        self,
        func: OpOverload,
        types: tuple[torch._C._TensorMeta, ...],
        args: tuple[object, ...] = (),
        kwargs: dict[str, object] | None = None,
    ) -> object:
        with set_original_aten_op(func):
            kwargs = kwargs or {}

            if func == prim.device.default:
                return func(*args, **kwargs)

            return proxy_call(self, func, self.pre_dispatch, args, kwargs)

    def __enter__(self) -> Self:
        # Stash and store the previous proxy mode (there may or may not be one)
        maybe_prev_proxy_mode = _unset_infra_mode(torch._C._TorchDispatchModeKey.PROXY)
        self.enter_stack.append(maybe_prev_proxy_mode)
        return super().__enter__()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: types.TracebackType | None,
    ) -> bool | None:
        b = super().__exit__(exc_type, exc_value, traceback)

        # Re-enable the previous proxy mode, if there was one.
        mb_previous_proxy_mode = self.enter_stack.pop()
        if mb_previous_proxy_mode is not None:
            _push_mode(mb_previous_proxy_mode)

        return b

    @classmethod
    def is_infra_mode(cls) -> bool:
        return True

    @contextmanager
    def enable_decompositions(
        self,
        decomposition_table: Mapping[OpOverload, Callable[..., Any]] | None,
    ) -> Generator[Mapping[OpOverload, Callable[..., Any]], None, None]:
        table = decomposition_table or {}
        self._decomposition_table_stack.append(self.decomposition_table)
        self.decomposition_table = table
        try:
            yield table
        finally:
            self.decomposition_table = self._decomposition_table_stack.pop()

    def __sym_dispatch__(
        self,
        func: OpOverload,
        types: tuple[torch._C._TensorMeta, ...],
        args: tuple[object, ...],
        kwargs: dict[str, object],
    ) -> object:
        # Peephole optimize multiply by one
        # NB: be careful not to trigger guards here!
        if func is operator.mul:
            if isinstance(args[1], int) and args[1] == 1:
                return args[0]
            elif isinstance(args[0], int) and args[0] == 1:
                return args[1]

        # For speed, we assume there are no nested data structures
        # (otherwise we could use tree_map)
        # We also assume there are no keyword arguments.
        if kwargs:
            raise AssertionError("Expected no keyword arguments")
        out = func(*args, **kwargs)
        _sym_register(self.tracer, func, args, out)
        return out


def _sym_register(
    tracer: _ProxyTracer, func: OpOverload, args: tuple[object, ...], out: object
) -> None:
    # If func returned a constant, we don't need to trace; we have
    # determined that the result is constant (no matter if the inputs
    # were symbolic) and it is no longer necessary to trace the
    # computation.  This could occur if func triggered some guards.
    if isinstance(out, py_sym_types):
        p_out_thunk = thunkify(
            tracer, _compute_proxy, tracer, func=func, args=args, out=out
        )
        set_proxy_slot(out, tracer, p_out_thunk)


def _compute_proxy(
    tracer: _ProxyTracer, func: OpOverload, args: tuple[object, ...], out: PySymType
) -> Proxy:
    if out.node in tracer.symnodes_being_forced:
        raise RuntimeError(
            f"Cycle while computing the proxy for {out}: an untracked SymInt it "
            "depends on was resolved to a value computed from it"
        )
    tracer.symnodes_being_forced.add(out.node)
    try:
        # Handle torch.sym_sum
        n_args: tuple[object, ...]
        if len(args) == 1 and isinstance(args[0], (list, tuple)):
            n_args = (
                tuple(
                    (
                        get_proxy_slot(a, tracer).force().node
                        if isinstance(a, py_sym_types)
                        else a
                    )
                    for a in args[0]
                ),
            )
        else:
            n_args = tuple(
                (
                    get_proxy_slot(a, tracer).force().node
                    if isinstance(a, py_sym_types)
                    else a
                )
                for a in args
            )
    finally:
        tracer.symnodes_being_forced.discard(out.node)

    # func doesn't have a __torch_function__ that Proxy can interpose, so
    # we gotta do it manually
    n_out = tracer.create_node("call_function", func, n_args, {})  # type: ignore[arg-type]
    p_out = fx.Proxy(n_out, tracer)
    set_meta(p_out, out)
    return p_out


class _GraphAppendingTracerEx(fx.proxy.GraphAppendingTracer):
    script_object_tracker: MutableMapping[torch.ScriptObject, Proxy]
    opaque_tracker: MutableMapping[FakeScriptObject | CustomClassBase, Proxy]
    # Maps id(real_obj) -> proxy for opaque FSOs, so that multiple FSO wrappers
    # of the same real object (e.g. primal vs tangent) resolve to one proxy.
    _opaque_real_obj_proxy: dict[int, Proxy]
    symnode_tracker: _SymNodeDict
    tensor_tracker: MutableMapping[Tensor, _ProxyTensor]
    sympy_expr_tracker: dict[sympy.Symbol, _SympyExprTrackerValue]
    symnodes_being_forced: set[SymNode]
    # [device-as-parameter] the single current_device() node for this graph (CooR)
    _current_device_node: Proxy | None
    # [device-as-parameter] current accelerator for this graph, read once (None = not yet)
    _coor_current_accelerator: torch.device | None
    torch_fn_metadata: OpOverload | None
    torch_fn_counts: dict[OpOverload, int]
    enable_thunkify: bool = False

    def __init__(self, graph: fx.graph.Graph) -> None:
        super().__init__(graph)
        _init_proxy_trackers(self)


# TODO: I'm not sure what the point of this class is; you can just
# make_fx through a regular Interpreter
class DecompositionInterpreter(fx.Interpreter):
    def __init__(
        self,
        module: fx.GraphModule,
        new_graph: fx.Graph,
        decomposition_table: Mapping[OpOverload, Callable[..., Any]] | None = None,
        **kwargs: object,
    ) -> None:
        super().__init__(module, **kwargs)  # type: ignore[arg-type]
        self.new_graph = new_graph
        self.tracer = _GraphAppendingTracerEx(self.new_graph)
        # Blegh
        self.decomposition_table = decomposition_table or {}
        self.mode = ProxyTorchDispatchMode(
            self.tracer,
            tracing_mode="real",
            decomposition_table=self.decomposition_table,
        )

    # pyrefly: ignore [bad-override]
    def placeholder(
        self,
        target: str,  # type: ignore[override]
        args: tuple[object, ...],
        kwargs: dict[str, object],
    ) -> object:
        out = super().placeholder(target, args, kwargs)  # type: ignore[arg-type]
        proxy = fx.Proxy(self.new_graph.placeholder(target), self.tracer)
        track_tensor_tree(out, proxy, constant=None, tracer=self.tracer)
        # Primitive scalar placeholders are real graph inputs. Record their
        # value on the placeholder itself without making recursive output
        # tracking treat all primitive leaves as proxy-trackable values.
        if isinstance(out, (int, float, bool)):
            set_meta(proxy, out)
        # TODO handle case where the first character of target is '*'
        return out

    # pyrefly: ignore [bad-override]
    def get_attr(
        self,
        target: str,  # type: ignore[override]
        args: tuple[object, ...],
        kwargs: dict[str, object],
    ) -> object:
        out = super().get_attr(target, args, kwargs)  # type: ignore[arg-type]
        proxy = fx.Proxy(self.new_graph.get_attr(target), self.tracer)
        track_tensor_tree(out, proxy, constant=None, tracer=self.tracer)
        return out

    # call_function, call_method, call_module get traced automatically by the outer mode.

    # pyrefly: ignore [bad-override]
    def output(
        self,
        target: str,  # type: ignore[override]
        args: tuple[object, ...],
        kwargs: dict[str, object],
    ) -> object:
        out = super().output(target, args, kwargs)  # type: ignore[arg-type]

        def get_proxy_node(x: _ProxyTensor) -> fx.node.Node:
            return x.proxy.node

        def unwrap(e: Tensor) -> Tensor | fx.Node:
            return get_proxy_slot(e, self.tracer, e, get_proxy_node)

        self.new_graph.output(pytree.tree_map(unwrap, out))
        return out

    def run(self, *args: object, **kwargs: object) -> object:
        # Should enter the mode at least once for being able to restore it later
        # See: https://github.com/pytorch/pytorch/pull/82549#discussion_r934782025
        with self.mode:
            return super().run(*args, **kwargs)  # type: ignore[arg-type]


class _SelectiveDecomposeInterpreter(fx.Interpreter):
    def __init__(
        self,
        module: fx.GraphModule,
        should_decompose: Callable[[fx.Node], bool],
        decomposition_table: Mapping[OpOverload, Callable[..., Any]] | None,
        **kwargs: object,
    ) -> None:
        """
        For all nodes in `module`, selectively decompose if is `should_decompose`,
        following the given `decomposition_table`.
        """
        super().__init__(module, **kwargs)  # type: ignore[arg-type]
        self.should_decompose = should_decompose
        self.decomposition_table = decomposition_table

    @staticmethod
    def recursive_wrap(
        gm: fx.GraphModule,
        should_decompose: Callable[[fx.Node], bool],
        decomposition_table: Mapping[OpOverload, Callable[..., Any]] | None,
        **kwargs: object,
    ) -> _SelectiveDecomposeInterpreter:
        """
        Recursively wrap gm and its sub graph modules. Specifically, HOP takes
        sub graph module as args. We may not want to decompose all nodes within
        these sub graph modules. So we also need to wrap these sub graph modules.
        As a result:
        - if should_decompose(hop) is True, we decompose all nodes within the hop.
        - if should_decompose(hop) is False, we check each node within the hop
            and decide whether decompose or not.
        """
        for node in gm.graph.nodes:
            if node.op == "call_function" and isinstance(
                node.target, HigherOrderOperator
            ):
                new_args = []
                for arg in node.args:
                    if isinstance(arg, fx.GraphModule):
                        new_arg = _SelectiveDecomposeInterpreter.recursive_wrap(
                            arg, should_decompose, decomposition_table, **kwargs
                        )
                    else:
                        new_arg = arg
                    new_args.append(new_arg)
                node.args = tuple(new_args)

        return _SelectiveDecomposeInterpreter(
            gm, should_decompose, decomposition_table, **kwargs
        )

    def run_node(self, n: fx.Node) -> Any:
        from torch._guards import detect_fake_mode
        from torch.fx.experimental.symbolic_shapes import rebind_unbacked

        if self.should_decompose(n):
            with decompose(self.decomposition_table):
                result = super().run_node(n)
        else:
            result = super().run_node(n)
        # Retracing allocates fresh unbacked symbols; tie them back to the
        # originals, which deferred runtime asserts are keyed on.
        if (fake_mode := detect_fake_mode()) is not None:
            rebind_unbacked(fake_mode.shape_env, n, result)
        return result


def selective_decompose(
    joint_gm: fx.GraphModule,
    *args: object,
    decomposition: Mapping[OpOverload, Callable[..., Any]] | None,
    should_decompose: Callable[..., bool],
    trace_joint_graph: bool,
) -> fx.GraphModule:
    """Retrace a joint graph module and selectively apply decomposition."""
    from torch._guards import detect_fake_mode

    # rebind_unbacked (in _SelectiveDecomposeInterpreter.run_node) requires that
    # the retrace not hit fake tensor memos from the original trace.
    if (fake_mode := detect_fake_mode(args)) is not None:
        fake_mode.epoch += 1

    if trace_joint_graph:
        # the arg name, primals and tangents, are important.
        # make_fx keeps the name in the traced graph and partitioner later relies
        # on the name to partition joint graph correctly.
        def wrap_fn(primals: list[Any], tangents: list[Any]) -> Any:
            return _SelectiveDecomposeInterpreter.recursive_wrap(
                joint_gm, should_decompose, decomposition
            ).run(*args)
    else:

        def wrap_fn(*args: Any) -> Any:
            return _SelectiveDecomposeInterpreter.recursive_wrap(
                joint_gm, should_decompose, decomposition
            ).run(*args)

    return make_fx(wrap_fn, decomposition_table={})(*args)


def wrapper_and_args_for_make_fx(
    func: Callable[..., R], args: tuple[object, ...], kwargs: dict[str, object]
) -> tuple[Callable[[list[object]], R], list[object]]:
    # make_fx doesn't support kwargs, so we need to do this flattening
    # and then unflatten the args before calling func
    flat_args, spec = pytree.tree_flatten((args, kwargs))

    def wrapped(flat_args: list[object]) -> R:
        fn_args, fn_kwargs = pytree.tree_unflatten(flat_args, spec)
        return func(*fn_args, **fn_kwargs)

    return wrapped, flat_args


@contextmanager
def disable_autocast_cache() -> Generator[None, None, None]:
    old_value = torch.is_autocast_cache_enabled()
    torch.set_autocast_cache_enabled(False)
    try:
        yield
    finally:
        torch.set_autocast_cache_enabled(old_value)


class _ModuleNotInstalledAsSubmoduleError(NameError):
    pass


# Base class for inline _ModuleStackTracer.__init__.AttrProxy
class _AttrProxy:
    def reset_proxy_mapping(self, base: Module, path: str) -> None:
        pass


class _ModuleStackTracer(PythonKeyTracer):
    r"""Customized version of PythonKeyTracer that retains module stack
    information in node.meta["nn_module_stack"].

    FX symbolic trace actually does this already, but it relies on `self.root`
    being the actual module being traced. Since make_fx traces a lambda of our
    creation, things don't work properly.

    So for this version we hold onto a reference to the original module
    (scope_root) and use that to match the path. Also when we see,
            A
           / \
          B   C
           \ /
            D
    we want to record the path as A.B.D by recording only one path.
    See Note [Preserving the nn module stack metadata during export non-strict mode]  # noqa: W605
    """

    @classmethod
    def _graph_module_deserialization_tracer(cls, root: Module) -> Tracer:
        return _ModuleStackTracerForGraphModuleDeserialization(root)

    def __init__(
        self,
        scope_root: Module,
        *,
        autowrap_modules: tuple[types.ModuleType, ...] = (),
        parent: _ModuleStackTracer | None = None,
    ) -> None:
        super().__init__(autowrap_modules=autowrap_modules)
        self.record_stack_traces = not fx.config.do_not_emit_stack_traces
        self._record_forward_stack_traces_only = True
        self.scope_root = scope_root
        self.proxy_paths: WeakKeyDictionary[_AttrProxy, str] = WeakKeyDictionary()
        self.attr_proxy_map: WeakKeyDictionary[Module, _AttrProxy] = WeakKeyDictionary()
        self.proxy_modules: WeakKeyDictionary[_AttrProxy, Module] = WeakKeyDictionary()
        self.counter = 0

        if parent is not None:
            # HOP sub-tracers are created while the parent is mid-trace, so its maps
            # are still set and describe the same scope_root.
            if parent.scope_root is not scope_root:
                raise AssertionError("sub-tracer must share its parent's scope_root")
            self.enable_attr_proxy = parent.enable_attr_proxy
            self.submodule_paths = parent.submodule_paths
        else:
            self.enable_attr_proxy = False
            self.submodule_paths = {}
            for name, m in self.scope_root.named_modules(remove_duplicate=False):
                if m in self.submodule_paths:
                    log.info(
                        "Shared module found between %s and %s, AttrProxy is enabled.",
                        self.submodule_paths[m],
                        name,
                    )
                    self.enable_attr_proxy = True
                else:
                    self.submodule_paths[m] = name

        # Build a wrapper around _AttrProxy to provide the tracer. We can't
        # store it on _AttrProxy itself because we mimic the underlying class
        # (including its attributes).
        tracer = self

        class AttrProxy(_AttrProxy):
            def __init__(self, base: Module | _AttrProxy, path: str) -> None:
                if isinstance(base, _AttrProxy):
                    base = base.get_base()  # type: ignore[attr-defined]

                if not isinstance(base, Module):
                    raise AssertionError(f"Expected Module, got {type(base)}")
                # Class is modified to be a subclass of torch.nn.Module
                # Warning: We blow away our own attributes here to mimic the base class
                # - so don't expect `self.x` to do anything useful.
                # pyrefly: ignore [no-matching-overload]

                self.__class__ = type(
                    base.__class__.__name__,
                    (self.__class__, base.__class__),
                    {},
                )
                self.__dict__ = base.__dict__
                self.__class__.__module__ = base.__class__.__module__
                self.__class__.__qualname__ = base.__class__.__qualname__

                # This overwrites any existing paths if `base` is an AttrProxy
                tracer.proxy_paths[self] = path
                tracer.proxy_modules[self] = base

            def __getattr__(self, name: str) -> AttrProxy:
                if not isinstance(self, Module):
                    raise AssertionError(f"Expected Module, got {type(self)}")
                # Calling into torch.nn.Module.__getattr__ with super(),
                # That __getattr__ is patched to be module_getattr_wrapper in _symbolic_trace.py.
                # which then calls into _ModuleStackTracer.getattr
                attr_val = super().__getattr__(name)  # type: ignore[misc]
                if not isinstance(attr_val, Module):
                    return attr_val

                return AttrProxy(attr_val, tracer.proxy_paths[self] + "." + name)

            def get_base(self) -> Module:
                return tracer.proxy_modules[self]

            def __getitem__(self, idx: int | slice) -> AttrProxy:
                if isinstance(idx, slice):
                    if isinstance(self, torch.nn.Sequential):
                        # Copied from nn/modules/container.py
                        res = torch.nn.Sequential(
                            OrderedDict(list(self._modules.items())[idx])
                        )

                        return AttrProxy(res, f"{tracer.proxy_paths[self]}.{idx}")
                    elif isinstance(self, torch.nn.ModuleList):
                        # Copied from nn/modules/container.py
                        res = torch.nn.ModuleList(list(self._modules.values())[idx])

                        return AttrProxy(res, f"{tracer.proxy_paths[self]}.{idx}")

                return super().__getitem__(idx)  # type: ignore[misc]

            @property
            def _modules(self) -> dict[str, AttrProxy]:
                if "_modules" not in self.__dict__:
                    raise AssertionError("_modules not in __dict__")
                submodules = self.__dict__["_modules"]
                if not isinstance(submodules, dict):
                    raise AssertionError(f"Expected dict, got {type(submodules)}")
                # pyrefly: ignore [bad-return]
                return {
                    key: (
                        AttrProxy(value, tracer.proxy_paths[self] + "." + str(key))  # type: ignore[misc]
                        if value is not None
                        else value
                    )
                    for key, value in submodules.items()
                }

        self.proxy_type = AttrProxy

    def path_of_module(self, mod: Module) -> str:
        """
        Use tracked access path during tracing instead of the default BFS behavior.
        Still use all the possible module paths to verify the result.
        """
        if mod is self.scope_root:
            return ""

        if isinstance(mod, _AttrProxy):
            return self.proxy_paths[mod]

        try:
            return Tracer.path_of_module(self, mod)
        except NameError as e:
            raise _ModuleNotInstalledAsSubmoduleError from e

    def getattr(
        self, attr: str, attr_val: object, parameter_proxy_cache: dict[str, Proxy]
    ) -> object:
        if (
            not isinstance(attr_val, Module)
            or isinstance(attr_val, fx.GraphModule)
            or not self.enable_attr_proxy
        ):
            return super().getattr(attr, attr_val, parameter_proxy_cache)
        if isinstance(attr_val, _AttrProxy):
            return attr_val

        # See NOTE [caching AttrProxy].
        if attr_val not in self.attr_proxy_map:
            self.attr_proxy_map[attr_val] = self.proxy_type(attr_val, attr)
        else:
            self.attr_proxy_map[attr_val].reset_proxy_mapping(attr_val, attr)
        return self.attr_proxy_map[attr_val]

    def trace(  # type: ignore[override]
        self, root: Module | Callable[..., Any], concrete_args: dict[str, object] | None
    ) -> fx.Graph:
        res = super().trace(root, concrete_args)

        # NOTE [export non-strict fake tensor leak detection]
        # In non-strict export, we don't have dynamo's side effect
        # tracking logic which makes some cases hard to detect.
        # In general, our detecting strategy is:
        #  (1) We log the fake tensors created during export: FakeTensor.__init__ records
        #      Python fakes, and set_proxy_slot records every fake registered with the tracer,
        #      which also covers C++ fakes (no Python __init__) and fakes created before
        #      export started (parameters of nn.Module inputs).
        #  (2) We dump the proxy to fake tensor map from make_fx tracer (_FAKE_TENSOR_ID_TO_PROXY_MAP_FOR_EXPORT))
        #  (3) Filter out fake tensors that are logged during (1):
        #      (1) Associated with TrackedFake (input tracking thing in symbolic_shapes)
        #      (2) Associated with gm.meta
        #  (4) Do ID match with the proxies

        global _FAKE_TENSOR_ID_TO_PROXY_MAP_FOR_EXPORT
        _FAKE_TENSOR_ID_TO_PROXY_MAP_FOR_EXPORT.clear()

        # Only step (2) of the strategy above, and only the consumers gated on
        # detect_non_strict_fake_tensor_leaks ever read this. Populating it
        # regardless kept a node per traced tensor in a module-level dict, and
        # through them the graph, its owning module, and every parameter -- for
        # the life of the process, long after the trace returned.
        # Imported here rather than at module level on purpose: importing
        # torch._export.config runs torch/_export/__init__.py, which does
        # `from torch.fx.experimental.proxy_tensor import make_fx` -- a cycle
        # back into this module while it is still initialising.
        import torch._export.config as _export_config

        if _export_config.detect_non_strict_fake_tensor_leaks:
            for key, val in self.tensor_tracker.items():
                _FAKE_TENSOR_ID_TO_PROXY_MAP_FOR_EXPORT[id(key)] = val.proxy.node

        # Since we are making _AttrProxy mimic the original
        # submodule, when someone registers a module directly
        # to the tracer while tracing, the proxy object gets registered
        # first. So we need to replace the proxy modules with the real ones
        # This can happen during HOO tracing
        proxy_module_names_to_be_replaced: list[tuple[str, _AttrProxy]] = []
        for name, module in self.root.named_modules():
            if module in self.proxy_modules:
                proxy_module_names_to_be_replaced.append((name, module))

        def _delete_proxy_attr(obj: Module, target: str) -> bool:
            # Copied from fx/graph_module.py
            # Customized it for proxy type
            atoms = target.split(".")
            path, target_submod = atoms[:-1], atoms[-1]
            if not isinstance(obj, Module):
                raise AssertionError(f"Expected Module, got {type(obj)}")
            mod = obj

            # Get the parent module
            # pyrefly: ignore [bad-assignment]
            for item in path:
                if not hasattr(mod, item):
                    return False

                mod = getattr(mod, item)

                if not isinstance(mod, (_AttrProxy, Module)):
                    return False

            if not hasattr(mod, target_submod):
                return False

            # At least the leaf module should be proxy type.
            if not isinstance(getattr(mod, target_submod), _AttrProxy):
                return False

            delattr(mod, target_submod)
            return True

        for proxy_module_name, proxy_module in proxy_module_names_to_be_replaced:
            _delete_proxy_attr(self.root, proxy_module_name)
            actual_module = self.proxy_modules[proxy_module]
            _assign_attr(actual_module, self.root, proxy_module_name)

        return res

    def call_module(
        self,
        m: Module,
        forward: Callable[..., Any],
        args: tuple[object, ...],
        kwargs: dict[str, object],
    ) -> None:
        """PythonKeyTracer overrides call_module to avoid the scope handling,
        but we actually want it.
        """
        from torch._dynamo import OptimizedModule

        # FIXME (tmanlaibaatar)
        # When we call torch.compile inside HOO, we will end up
        # invoking a module that is not registered on the root. For
        # now, we just inline them. But once we start supporting
        # mark_strict in export, we do need to properly handle this.
        # Right now, it doesn't matter because current non-strict
        # use cases don't need to work with HOO.
        if isinstance(m, (OptimizedModule, GraphModule)):
            return forward(*args, **kwargs)

        try:
            return Tracer.call_module(self, m, forward, args, kwargs)
        except _ModuleNotInstalledAsSubmoduleError:
            log.debug(
                "Unable to find the path of the module %s. "
                "This might be because the module was not properly registered "
                "as a submodule, which is not good practice. We will trace "
                "through the module without recording stack information.",
                m,
            )
            return forward(*args, **kwargs)

    def is_leaf_module(self, m: Module, module_qualified_name: str) -> bool:
        return False

    def create_node(self, *args: object, **kwargs: object) -> fx.node.Node:
        """
        Create node and add on metadata.
        Add nn_module_stack here instead of TracerBase,
        since calls to make_fx() might not want to record module stack metadata.
        Add torch_fn by looking at torch_fn_metadata and torch_fn_counts.
        Add stack_trace by filtering out forward() stack frames.
        """
        node = super().create_node(*args, **kwargs)  # type: ignore[arg-type]

        # nn_module_stack
        if node.op not in ["placeholder", "output"]:
            if node.meta.get("nn_module_stack") is None:
                node.meta["nn_module_stack"] = self.module_stack.copy()
            # convert nn_module_stack from Dict[key, (FQN, class)] -> Dict[str, Tuple[str, str]]
            for key, (fqn, mod_cls) in node.meta["nn_module_stack"].items():
                if isinstance(mod_cls, type):
                    node.meta["nn_module_stack"][key] = (
                        fqn,
                        mod_cls.__module__ + "." + mod_cls.__qualname__,
                    )

        # torch_fn
        if (
            node.op == "call_function"
            and (torch_fn := self.torch_fn_metadata) is not None
            and "torch_fn" not in node.meta
        ):
            node.meta["torch_fn"] = (
                # pyrefly: ignore[missing-attribute,bad-index]
                f"{torch_fn.__name__}_{self.torch_fn_counts[torch_fn]}",
                # pyrefly: ignore[missing-attribute]
                f"{torch_fn.__class__.__name__}.{torch_fn.__name__}",
            )

        return node


class _ModuleStackTracerForGraphModuleDeserialization(_ModuleStackTracer):
    """Replay GraphModule code without running export-only tracer behavior."""

    def __init__(self, scope_root: Module) -> None:
        super().__init__(scope_root, autowrap_modules=(math,))
        self.record_stack_traces = False

    def trace(
        self,
        root: Module | Callable[..., Any],
        concrete_args: dict[str, object] | None = None,
    ) -> fx.Graph:
        return Tracer.trace(self, root, concrete_args)

    def call_module(
        self,
        m: Module,
        forward: Callable[..., Any],
        args: tuple[object, ...],
        kwargs: dict[str, object],
    ) -> Any:
        return Tracer.call_module(self, m, forward, args, kwargs)

    def getattr(
        self, attr: str, attr_val: object, parameter_proxy_cache: dict[str, Proxy]
    ) -> object:
        if isinstance(attr_val, Module) and self.enable_attr_proxy:
            return self.proxy_type(attr_val, attr)
        return Tracer.getattr(self, attr, attr_val, parameter_proxy_cache)

    def is_leaf_module(self, m: Module, module_qualified_name: str) -> bool:
        return True

    def create_node(self, *args: object, **kwargs: object) -> fx.node.Node:
        return Tracer.create_node(self, *args, **kwargs)  # type: ignore[arg-type]


@contextmanager
def _capture_cuda_graph(
    args: tuple[object, ...], *, allow_missing_kernels: bool
) -> Generator[None, None, None]:
    if torch._guards.detect_fake_mode(args) is not None:
        raise ValueError("make_fx(tracing_mode='cuda_graph') requires real tensors")
    if not torch.cuda.is_available():
        raise RuntimeError("make_fx(tracing_mode='cuda_graph') requires CUDA")
    devices = {
        arg.device
        for arg in pytree.tree_iter(args)
        if isinstance(arg, torch.Tensor) and arg.is_cuda
    }
    if len(devices) > 1:
        raise ValueError(f"CUDA graph capture requires a single device, got {devices}")
    device = next(iter(devices), None)
    with torch.cuda.device(device), torch.autograd.set_multithreading_enabled(False):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "make_fx cannot start a CUDA graph inside an active capture"
            )
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        try:
            # CUPTI tags each node with the mark_kernels scope open when the node is
            # created, on any stream, and records its Python launch site.
            with torch.cuda.graph(
                graph,
                stream=torch.cuda.Stream(),
                capture_error_mode="relaxed",
                enable_annotations=True,
                annotation_config={"backend": "cupti", "record_py_stacks": True},
            ):
                yield
            graph.instantiate()
            _check_cuda_launches(graph, allow_missing_kernels)
        finally:
            graph.reset()


def _check_cuda_launches(
    graph: torch.cuda.CUDAGraph, allow_missing_kernels: bool
) -> None:
    from torch.cuda import graph_annotations

    annotations = graph_annotations.get_kernel_annotations()
    stacks = graph_annotations.get_kernel_py_stacks()
    missing: list[str] = []
    for node in graph.get_graph_data()["nodes"]:
        kind, tools_id = node["node_type"], node["tools_id"]
        if kind in ("child_graph", "conditional"):
            missing.append(f"{kind} node {node['index']} (launches inside not checked)")
            continue
        if kind not in ("kernel", "memcpy", "memset", "batch_mem_op"):
            continue
        if any("make_fx_op" in a for a in annotations.get(tools_id, ())):
            continue
        name = node["kernel_name"] or kind
        stack = stacks.get(tools_id)
        missing.append(f"{name}\n{stack}" if stack else name)
    if not missing:
        return

    message = (
        "CUDA launches missing from the make_fx graph:\n"
        + "\n".join(missing)
        + "\nWrap the launching function in a torch.library.custom_op."
    )
    trace_structured(
        "artifact",
        metadata_fn=lambda: {
            "name": "make_fx_missing_cuda_launches",
            "encoding": "string",
        },
        payload_fn=lambda: message,
    )
    if not allow_missing_kernels:
        raise RuntimeError(
            f"{message}\nPass allow_missing_kernels=True to inspect the incomplete trace."
        )
    warnings.warn(
        f"{message}\nThe FX graph may be incomplete and produce incorrect results on replay.",
        RuntimeWarning,
    )


class _MakefxTracer:
    def __init__(
        self,
        decomposition_table: Mapping[OpOverload, Callable[..., Any]] | None,
        tracing_mode: _TracingMode,
        _allow_non_fake_inputs: bool,
        pre_dispatch: bool,
        record_module_stack: bool,
        _allow_fake_constant: bool,
        _error_on_data_dependent_ops: bool,
        record_stack_traces: bool = False,
        parent_tracer: _MakefxTracer | None = None,
        proxy_module_inputs: bool = False,
        _disable_torch_fn_metadata_mode: bool = False,
        dynamic_shapes: ShapesSpec | None = None,
        allow_missing_kernels: bool = True,
    ) -> None:
        # Configurations that are used to initialize the context managers and their states.
        # Should not modify them during tracing.
        self.decomposition_table: dict[OpOverload, Callable[..., Any]] = dict(
            decomposition_table or {}
        )
        self.decomposition_table.setdefault(
            torch.ops.aten.sym_numel.default, torch._decomp.decompositions.sym_numel
        )
        # Only inject the default detach decomp when the caller passed no table
        # at all. An explicit table, even empty, opts out and preserves exact
        # detach semantics for pre-autograd export and compile paths.
        if decomposition_table is None and not pre_dispatch:
            self.decomposition_table.setdefault(
                torch.ops.aten.detach.default,
                torch._decomp.decompositions.nop_decomposition,
            )
        self.tracing_mode: _TracingMode = tracing_mode
        self._allow_non_fake_inputs: bool = _allow_non_fake_inputs
        self.pre_dispatch: bool = pre_dispatch
        self.record_module_stack: bool = record_module_stack
        self._allow_fake_constant: bool = _allow_fake_constant
        self._error_on_data_dependent_ops: bool = _error_on_data_dependent_ops

        # All context managers and their states should be initialized before tracing based on the inputs
        # and configurations. After tracing, their states should be cleaned except for shape_env.
        # Remember to specify how to initialize it from user inputs and from parent tracer whenever
        # adding new modes in _MakefxTracer.
        self.fake_tensor_mode: FakeTensorMode | CppFakeTensorMode | None = None
        self.proxy_mode: nullcontext[None] | ProxyTorchDispatchMode = nullcontext()
        self.proxy_function_mode: nullcontext[None] | PreDispatchTorchFunctionMode = (
            nullcontext()
        )
        self.fx_tracer: PythonKeyTracer | None = None
        self.python_dispatcher_mode: nullcontext[None] | Any = nullcontext()
        self.torch_fn_metadata_mode: nullcontext[None] | TorchFunctionMetadataMode = (
            nullcontext()
        )
        self.record_stack_traces = record_stack_traces
        self.allow_missing_kernels = allow_missing_kernels
        self.parent_tracer: _MakefxTracer | None = parent_tracer
        self.proxy_module_inputs = proxy_module_inputs
        self._disable_torch_fn_metadata_mode = _disable_torch_fn_metadata_mode
        # Declares which inputs are dynamic. See
        # ``torch.fx.experimental.dynamic_spec`` for the spec API.
        #
        # Only set on the top-level tracer; sub-tracers default to None.
        # Higher-order ops (``cond``, ``while_loop``, ``scan``, ...) spawn
        # sub-tracers via ``_make_sub_tracer`` to produce a separate
        # subgraph for each branch/body.

        # ``dynamic_shapes`` is pre-normalized by ``make_fx()``; assign as-is.
        self.dynamic_shapes: ShapesSpec | None = dynamic_shapes
        # ``dynamic_shapes`` requires ``tracing_mode="fake"`` so the spec
        # is the *sole* source of dynamism:
        #   - ``"real"``: no fakification → spec would be silently
        #     ignored (footgun).
        #   - ``"symbolic"``: every dim becomes a backed symbol by
        #     default.
        if self.dynamic_shapes is not None and self.tracing_mode != "fake":
            raise ValueError(
                f"make_fx(dynamic_shapes=...) requires tracing_mode='fake' "
                f"(got tracing_mode={self.tracing_mode!r}). 'real' would "
                f"silently ignore the spec; 'symbolic' conflicts with the "
                f"spec's unbacked-by-default semantics."
            )

    def _checkpoint_modes(self) -> list[Any]:
        return [
            self.fake_tensor_mode,
            self.proxy_mode,
            self.proxy_function_mode,
            self.fx_tracer,
            self.python_dispatcher_mode,
            self.torch_fn_metadata_mode,
        ]

    def _restore_modes(
        self,
        prev_fake_tensor_mode: FakeTensorMode | CppFakeTensorMode | None,
        prev_proxy_mode: nullcontext[None] | ProxyTorchDispatchMode,
        prev_proxy_function_mode: nullcontext[None] | PreDispatchTorchFunctionMode,
        prev_fx_tracer: PythonKeyTracer | None,
        prev_python_dispatcher_mode: nullcontext[None] | Any,
        prev_torch_fn_metadata_mode: nullcontext[None] | TorchFunctionMetadataMode,
    ) -> None:
        self.fake_tensor_mode = prev_fake_tensor_mode
        self.proxy_mode = prev_proxy_mode
        self.proxy_function_mode = prev_proxy_function_mode
        self.fx_tracer = prev_fx_tracer
        self.python_dispatcher_mode = prev_python_dispatcher_mode
        self.torch_fn_metadata_mode = prev_torch_fn_metadata_mode

    @contextmanager
    def _init_modes_from_inputs(
        self, f: Callable[..., Any], args: tuple[object, ...]
    ) -> Generator[None, None, None]:
        prev_modes = self._checkpoint_modes()
        try:
            # Avoid importing sympy at a module level
            from .symbolic_shapes import ShapeEnv

            if hasattr(f, "_orig_mod") and self.record_module_stack:
                scope_root = f._orig_mod
                # _ModuleStackTracer always try to preserve stack trace
                # in forward functions
                self.fx_tracer = _ModuleStackTracer(scope_root)
            else:
                self.fx_tracer = PythonKeyTracer()
                self.fx_tracer.record_stack_traces = (
                    self.record_stack_traces and not fx.config.do_not_emit_stack_traces
                )
                if self.fx_tracer.record_stack_traces:
                    self.fx_tracer._record_forward_stack_traces_only = True

            if self.tracing_mode == "fake":
                import torch._dynamo

                fake_tensor_mode = torch._dynamo.utils.detect_fake_mode(args)
                if fake_tensor_mode is None:
                    import torch._functorch.config as _config

                    with _config.patch(fake_tensor_allow_unsafe_data_ptr_access=False):
                        fake_tensor_mode = FakeTensorMode(
                            allow_fallback_kernels=True,
                            allow_non_fake_inputs=self._allow_non_fake_inputs,
                            shape_env=ShapeEnv(),
                            static_shapes=True,
                        )
                # dynamic_shapes wires unbacked symbols into the shape env, so
                # it requires one. The fake mode we create above always has it;
                # a detected ambient fake mode might not, and mutating a
                # borrowed mode is unsafe, so reject it with a clear error.
                if (
                    self.dynamic_shapes is not None
                    and fake_tensor_mode.shape_env is None
                ):
                    raise ValueError(
                        "make_fx(dynamic_shapes=...) requires the active "
                        "FakeTensorMode to have a shape_env, but the detected "
                        "fake mode has none."
                    )
                self.fake_tensor_mode = fake_tensor_mode
            elif self.tracing_mode == "symbolic":
                import torch._dynamo

                fake_tensor_mode = torch._dynamo.utils.detect_fake_mode(args)
                if fake_tensor_mode is None:
                    shape_env = ShapeEnv()
                    import torch._functorch.config as _config

                    with _config.patch(fake_tensor_allow_unsafe_data_ptr_access=False):
                        fake_tensor_mode = FakeTensorMode(
                            allow_fallback_kernels=False,
                            allow_non_fake_inputs=self._allow_non_fake_inputs,
                            shape_env=shape_env,
                        )
                if fake_tensor_mode.shape_env is None:
                    raise AssertionError(
                        "shape_env should be set if tracing with 'symbolic'"
                    )
                self.fake_tensor_mode = fake_tensor_mode
            else:
                if self.tracing_mode not in ("real", "cuda_graph"):
                    raise AssertionError(
                        f"Unexpected tracing type: {self.tracing_mode}"
                    )

            self._construct_modes_with_fx_tracer(self.fx_tracer)
            yield
        finally:
            self._restore_modes(*prev_modes)

    def _construct_modes_with_fx_tracer(self, fx_tracer: _ProxyTracer) -> None:
        self.proxy_mode = ProxyTorchDispatchMode(
            fx_tracer,
            self.tracing_mode,
            decomposition_table=self.decomposition_table,
            pre_dispatch=self.pre_dispatch,
            _allow_fake_constant=self._allow_fake_constant,
            _error_on_data_dependent_ops=self._error_on_data_dependent_ops,
        )

        if self.pre_dispatch:
            self.proxy_function_mode = PreDispatchTorchFunctionMode(fx_tracer)

        # pre-autograd tracing uses per-dispatch-key modes,
        # which requires the python dispatcher
        if self.tracing_mode == "symbolic" or self.pre_dispatch:
            self.python_dispatcher_mode = enable_python_dispatcher()

        if not self._disable_torch_fn_metadata_mode:
            self.torch_fn_metadata_mode = TorchFunctionMetadataMode(fx_tracer)
        fx_tracer.proxy_module_inputs = self.proxy_module_inputs  # type: ignore[union-attr]

    @contextmanager
    def _init_modes_from_parent(
        self, parent_tracer: _MakefxTracer
    ) -> Generator[None, None, None]:
        # By default, subtracer creates new modes based on parent tracer's config.
        # However, there are cases where we want to share the same modes with parent tracer
        # For example, fake_tensor_mode, we want the example value's fake_mode of parent graph and subgraphs to be the same.
        prev_modes = self._checkpoint_modes()
        try:
            self.fake_tensor_mode = parent_tracer.fake_tensor_mode

            def _create_sub_fx_tracer(parent_tracer: _ProxyTracer) -> PythonKeyTracer:
                if type(parent_tracer) is PythonKeyTracer:
                    return PythonKeyTracer()
                elif type(parent_tracer) is _ModuleStackTracer:
                    return _ModuleStackTracer(
                        parent_tracer.scope_root, parent=parent_tracer
                    )
                else:
                    raise RuntimeError(
                        f"Unexpected tracer type: {type(parent_tracer)}."
                    )

            if parent_tracer.fx_tracer is None:
                raise AssertionError("parent_tracer.fx_tracer should not be None")
            self.fx_tracer = _create_sub_fx_tracer(parent_tracer.fx_tracer)
            self._construct_modes_with_fx_tracer(self.fx_tracer)
            yield
        finally:
            self._restore_modes(*prev_modes)

    def _convert_args_to_fake(self, f: Callable[..., Any], args: T) -> T:
        """Fakify ``args``. If ``self.dynamic_shapes`` is set, create
        tensors with dynamic dims accordingly.
        """
        if self.tracing_mode in ("real", "cuda_graph"):
            return args

        from torch._dynamo.source import ConstantSource
        from torch.fx.experimental._spec_binding import _bind_spec_to_args

        # NB: these spec-wiring helpers live in symbolic_shapes, which does
        # ``import sympy`` at module scope. Import them lazily here (once per
        # trace) — a module-level import would pull sympy into ``import torch``
        # and break test_not_import_sympy.
        from torch.fx.experimental.symbolic_shapes import (
            _finalize_spec_wiring,
            _symbolic_context_from_shapes_spec,
            _wire_spec_assumptions,
            _wire_spec_slot,
            _wire_tensor_spec_dims,
        )

        def fakify_leaf(x: object, source: Source, leaf_spec: LeafSpec) -> object:
            """Fakify a single flat input leaf (closes over the helpers above)."""
            if self.fake_tensor_mode is None:
                raise AssertionError("fake_tensor_mode should not be None")

            if isinstance(x, Tensor):
                if leaf_spec is None:
                    return self.fake_tensor_mode.from_tensor(x, source=source)
                # leaf_spec is guaranteed to be a TensorSpec by _walk_spec.
                tensor_spec = cast(TensorSpec, leaf_spec)
                ctx = _symbolic_context_from_shapes_spec(
                    x, source, tensor_spec, None, {}
                )
                fake_x = self.fake_tensor_mode.from_tensor(
                    x, static_shapes=False, source=source, symbolic_context=ctx
                )
                _wire_tensor_spec_dims(tensor_spec, fake_x)
                return fake_x

            # NB: don't match on bools.
            if type(x) is int:
                if isinstance(leaf_spec, (IntVar, SymInt)):
                    shape_env = self.fake_tensor_mode.shape_env
                    if shape_env is None:
                        raise AssertionError("shape_env should be set for spec inputs")
                    sym_node = shape_env.create_unbacked_symint(source=source)
                    _wire_spec_slot(leaf_spec, sym_node)
                    return sym_node
                if self.tracing_mode == "symbolic":
                    shape_env = self.fake_tensor_mode.shape_env
                    if shape_env is None:
                        raise AssertionError(
                            "shape_env should be set if tracing with 'symbolic'"
                        )
                    return shape_env.create_symintnode(
                        shape_env.create_symbol(x, source, positive=None),
                        hint=x,
                        source=source,
                    )
                # Otherwise: an int not declared in the spec stays static.

            if isinstance(x, torch.ScriptObject) or is_custom_class_obj(x):
                if is_opaque_constant_type(
                    type(x)  # pyrefly: ignore[bad-argument-type]
                ):
                    return x
                return torch._library.fake_class_registry.maybe_to_fake_obj(
                    self.fake_tensor_mode, x
                )

            if isinstance(x, FakeScriptObject):
                raise AssertionError(
                    f"ScriptObject {x} has been fakified. Cannot wrap_fake it again."
                )
            return x

        # Pass an empty ShapesSpec when no user spec was supplied so the
        # binding path is uniform (yields all-None leaf_specs aligned to the
        # flat layout). Both fake_tensor_mode and shape_env are set for tracing.
        shape_env: ShapeEnv = self.fake_tensor_mode.shape_env  # type: ignore[assignment]
        user_spec = self.dynamic_shapes
        # Wire assumptions BEFORE processing inputs so derived / assumption
        # checks can drain as inputs bind.
        if user_spec is not None and user_spec._assumptions:
            _wire_spec_assumptions(shape_env, user_spec)

        leaf_specs, flat_args, args_pytree_spec = _bind_spec_to_args(
            f,
            args,
            {},
            user_spec or ShapesSpec(),
        )

        # ``shape_env`` is None for plain fake tracing with no symbolic shapes;
        # only the spec path allocates unbacked symbols needing the guard.
        unbacked_ctx = (
            shape_env.ignore_fresh_unbacked_symbols()
            if shape_env is not None
            else nullcontext()
        )
        with unbacked_ctx:
            fake_leaves = [
                fakify_leaf(x, ConstantSource(f"input{i}"), leaf_specs[i])
                for i, x in enumerate(flat_args)
            ]

        # Verify every spec assumption / derived check that survived input
        # processing has been emitted.
        if user_spec is not None:
            _finalize_spec_wiring(shape_env)

        # args_pytree_spec wraps (args, {}); unflatten and take the args.
        return pytree.tree_unflatten(fake_leaves, args_pytree_spec)[0]  # type: ignore[return-value]

    def _trace_inner(self, f: Callable[..., Any], *args: object) -> GraphModule:
        # TODO: We need to explicitly import torch._dynamo before calling dispatch_trace,
        # because dispatch_trace will introduce the lazy import of torch._dynamo,
        # and some contexts set before calling dispatch_trace will cause problems with the import of torch._dynamo,
        # such as some torch API(torch.ones and so on) in populate_builtin_to_tensor_fn_map() will be affected
        # by the context set before dispatch_trace.
        import torch._dynamo

        phs = pytree.tree_map(lambda _: torch.fx._symbolic_trace.PH, args)

        args = self._convert_args_to_fake(f, args)

        # FX doesn't support varargs, so we gotta fake up a wrapper
        # TODO: Would be nice to fix this at the source...
        func: Callable[..., Any] = f
        if (
            not hasattr(inspect.unwrap(f), "__code__")
            or inspect.unwrap(f).__code__.co_flags & inspect.CO_VARARGS
        ):
            func = fake_signature(f, len(phs))
        # We disable the autocast cache as the autocast cache causes type conversions on parameters to
        # check a cache, which introduces untracked tensors into the graph
        #
        # We also disable tracing by any other tensor proxy-based tracers except the current. The
        # purpose of `make_fx` is to produce graphmodules as a side effect; its internal execution is
        # thus irrelevant to any external functional trace.
        proxy_mode: ProxyTorchDispatchMode = typing.cast(
            ProxyTorchDispatchMode, self.proxy_mode
        )
        with ExitStack() as stack:
            if self.tracing_mode == "cuda_graph":
                stack.enter_context(
                    _capture_cuda_graph(
                        args, allow_missing_kernels=self.allow_missing_kernels
                    )
                )
            if self.fake_tensor_mode:
                stack.enter_context(self.fake_tensor_mode)
            stack.enter_context(self.python_dispatcher_mode)
            stack.enter_context(self.proxy_function_mode)
            stack.enter_context(self.torch_fn_metadata_mode)
            stack.enter_context(proxy_mode)
            if isinstance(self.proxy_function_mode, PreDispatchTorchFunctionMode):
                # Restore the autocast state the trace started with, also after
                # an error. A Dynamo graph has no finally block, so an error can
                # leave a replayed autocast open, and the state it saved is stale
                # once a torch.autocast block around it has exited.
                stack.enter_context(torch.amp.autocast_mode._preserve_autocast_state())
            stack.enter_context(disable_autocast_cache())
            stack.enter_context(_set_make_fx_tracer(self))

            # Under compile-on-one-rank, redirect legacy in-place c10d
            # collectives to functional collectives so the ProcessGroup flows
            # into the graph as a (serializable) op argument instead of being
            # baked in as a torchbind constant by the in-place op.
            if (
                torch.compiler.config.compile_on_one_rank
                and torch.distributed.is_available()
            ):
                from torch.distributed._functional_collectives import (
                    _LegacyToFunctionalCollectiveMode,
                )

                stack.enter_context(_LegacyToFunctionalCollectiveMode())

            if self.fx_tracer is None:
                raise AssertionError("fx_tracer should not be None")
            try:
                t = dispatch_trace(
                    wrap_key(func, args, self.fx_tracer, self.pre_dispatch),
                    tracer=self.fx_tracer,
                    concrete_args=tuple(phs),
                )
            except Exception:
                trace_structured(
                    "artifact",
                    metadata_fn=lambda: {
                        "name": "make_fx_fail_partial",
                        "encoding": "string",
                    },
                    payload_fn=lambda: self.fx_tracer.graph.python_code(  # type: ignore[union-attr]
                        root_module="self",
                        verbose=True,
                        include_stride=True,
                        include_device=True,
                    ).src,
                )
                raise

        if (
            # TODO: consider running this unconditionally so data-dependent ops
            # (e.g. ``.item()``, ``nonzero``) get runtime asserts in plain
            # make_fx traces too, not only when an explicit ``dynamic_shapes``
            # spec or a HOP subgraph is involved.
            (self.is_hop_subgraph_tracer() or self.dynamic_shapes is not None)
            and (fake_mode := torch._guards.detect_fake_mode(args))
            and fake_mode.shape_env is not None
        ):
            from torch.fx.passes.runtime_assert import insert_deferred_runtime_asserts

            if self.dynamic_shapes is not None:
                # Attach ``unbacked_bindings`` to input placeholders so the
                # runtime-assert pass can resolve deferred asserts keyed by
                # spec-introduced unbacked symbols.
                from torch.export._trace import _add_input_unbacked_bindings

                _add_input_unbacked_bindings(t)
            insert_deferred_runtime_asserts(t, fake_mode.shape_env, "reenter_make_fx")
            t.recompile()
        # TODO: kind of a bad way to do it, should maybe figure out a better way
        if self.tracing_mode == "symbolic":
            if self.fake_tensor_mode is None:
                raise AssertionError("fake_tensor_mode should not be None")
            t.shape_env = self.fake_tensor_mode.shape_env  # type: ignore[assignment]
        return t

    def trace(self, f: Callable[..., Any], *args: object) -> fx.GraphModule:
        with self._init_modes_from_inputs(f, args):
            return self._trace_inner(f, *args)

    def is_hop_subgraph_tracer(self) -> bool:
        return self.parent_tracer is not None

    def _make_sub_tracer(
        self,
        decomp_table: Mapping[OpOverload, Callable[..., Any]] | None = None,
        tracing_mode: _TracingMode = "real",
    ) -> _MakefxTracer:
        return _MakefxTracer(
            decomp_table if decomp_table is not None else self.decomposition_table,
            tracing_mode,
            self._allow_non_fake_inputs,
            self.pre_dispatch,
            self.record_module_stack,
            self._allow_fake_constant,
            self._error_on_data_dependent_ops,
            parent_tracer=self,
        )

    def trace_subgraph(self, f: Callable[..., Any], *args: object) -> GraphModule:
        sub_tracer = self._make_sub_tracer()
        with sub_tracer._init_modes_from_parent(self):
            return sub_tracer._trace_inner(f, *args)

    def trace_subgraph_custom_decomp(
        self,
        f: Callable[..., Any],
        decomp_table: Mapping[OpOverload, Callable[..., Any]],
        *args: object,
    ) -> GraphModule:
        if not isinstance(decomp_table, Mapping):
            raise AssertionError(f"Expected Mapping, got {type(decomp_table)}")
        sub_tracer = self._make_sub_tracer(decomp_table=decomp_table)
        with sub_tracer._init_modes_from_parent(self):
            return sub_tracer._trace_inner(f, *args)


_CURRENT_MAKE_FX_TRACER: _MakefxTracer | None = None


@contextmanager
def _set_make_fx_tracer(tracer: _MakefxTracer) -> Generator[None, None, None]:
    global _CURRENT_MAKE_FX_TRACER
    prev_tracer = _CURRENT_MAKE_FX_TRACER
    try:
        _CURRENT_MAKE_FX_TRACER = tracer
        yield
    finally:
        _CURRENT_MAKE_FX_TRACER = prev_tracer


def make_fx(
    f: Callable[..., Any],
    decomposition_table: Mapping[OpOverload, Callable[..., Any]] | None = None,
    tracing_mode: _TracingMode = "real",
    _allow_non_fake_inputs: bool = False,
    *,
    pre_dispatch: bool = False,
    record_module_stack: bool = False,
    _allow_fake_constant: bool = False,
    _error_on_data_dependent_ops: bool = True,
    record_stack_traces: bool = False,
    proxy_module_inputs: bool = False,
    _disable_torch_fn_metadata_mode: bool = False,
    dynamic_shapes: ShapesSpec | ParamsSpec | dict[str, Any] | None = None,
    allow_missing_kernels: bool = True,
) -> Callable[..., GraphModule]:
    """
    Given a function f, return a new function which when executed with valid
    arguments to f, returns an FX GraphModule representing the set of operations that
    were executed during the course of execution.

    If record_stack_traces is True, the stack trace will be preserved on node.meta["stack_trace"]

    By default, post-dispatch traces without an explicit decomposition_table
    rewrite detach to alias. Re-differentiating the returned graph does not
    preserve those detach calls as autograd gradient cuts; pass an explicit
    decomposition_table or use pre_dispatch=True if exact detach nodes are needed.

    ``tracing_mode``:
        - ``"real"``: no fakification, traces with real tensors.
        - ``"cuda_graph"``: trace with real tensors inside a temporary CUDA graph
          capture on one device, so CUDA work is recorded and discarded while
          Python and CPU side effects still happen. All GPU work must
          participate in the capture, and the function cannot read a CUDA
          tensor's value on the CPU. Every captured kernel and memory launch
          must come from a recorded operator; launches that bypass the
          dispatcher are reported with their Python launch sites, as a
          RuntimeWarning by default or an error with
          ``allow_missing_kernels=False``. Requires CUDA and CUPTI 13.5+,
          cupti-python and cuda-bindings, and raises if another CUPTI client
          already holds CUPTI (e.g. an earlier stock torch.profiler CUDA
          session). TODO: attribute launches inside higher-order operators.
        - ``"fake"``: tensors become FakeTensors. By default all dims are
          static (concrete); if ``dynamic_shapes`` is set, the spec
          controls which dims become unbacked symbolic sizes — everything
          not declared by the spec stays static.
        - ``"symbolic"``: tensors become FakeTensors and **every dim becomes a
          backed symbolic size**. NOTE: using backed symbols this way is generally
          **not recommended and not sound** — backed symbols come with assumptions
          and can be constrained by guards silently. Kept for backward compatibility.
          Prefer ``"fake"`` + ``dynamic_shapes`` to declare dynamism explicitly with
          unbacked symbols.
    """

    if tracing_mode not in ["real", "fake", "symbolic", "cuda_graph"]:
        raise AssertionError(
            f"tracing_mode must be real/fake/symbolic/cuda_graph, got {tracing_mode}"
        )

    # If ``f`` carries an ``@dynamic_spec(...)`` decorator, the attached
    # ``ShapesSpec`` is used as ``dynamic_shapes``. Passing both raises.
    from torch.fx.experimental.dynamic_spec import _resolve_dynamic_shapes

    dynamic_shapes = _resolve_dynamic_shapes(f, dynamic_shapes)

    from torch._inductor import config

    make_fx_tracer = _MakefxTracer(
        decomposition_table,
        tracing_mode,
        _allow_non_fake_inputs,
        pre_dispatch,
        record_module_stack,
        _allow_fake_constant,
        _error_on_data_dependent_ops,
        record_stack_traces=record_stack_traces
        or config.effective_provenance_tracking_level() == 1,
        proxy_module_inputs=proxy_module_inputs,
        _disable_torch_fn_metadata_mode=_disable_torch_fn_metadata_mode,
        dynamic_shapes=_coerce_to_shapes_spec(dynamic_shapes),
        allow_missing_kernels=allow_missing_kernels,
    )

    @functools.wraps(f)
    def wrapped(*args: object) -> GraphModule:
        return make_fx_tracer.trace(f, *args)

    return wrapped


def get_torch_dispatch_modes() -> list[TorchDispatchMode]:
    return torch.utils._python_dispatch._get_current_dispatch_mode_stack()


# TODO: this is a legacy name, there is only ever one proxy mode as it's an
# infra mode
def get_innermost_proxy_mode() -> ProxyTorchDispatchMode | None:
    return get_proxy_mode()


# Looked up once, because every operation on a SymInt gets the proxy mode.
_PROXY_KEY = torch._C._TorchDispatchModeKey.PROXY
_pre_dispatch_modes = torch._ops.mode_stack_state_for_pre_dispatch()


def get_proxy_mode() -> ProxyTorchDispatchMode | None:
    """
    Current the currently active proxy tracing mode, or None if
    we are not currently tracing.  This includes pre-dispatch proxy
    tracing.
    """
    pre_dispatch_mode = _pre_dispatch_modes.get(0)
    mode = torch._C._get_dispatch_mode(_PROXY_KEY)
    if not (pre_dispatch_mode is None or mode is None):
        raise AssertionError(f"pre_dispatch_mode={pre_dispatch_mode}, mode={mode}")
    return typing.cast("ProxyTorchDispatchMode | None", pre_dispatch_mode or mode)


def handle_sym_dispatch(
    func: Callable[_P, R],
    args: _P.args,  # type: ignore[valid-type]  # not allowed to use _P.args here
    kwargs: _P.kwargs,  # type: ignore[valid-type]  # not allowed to use _P.kwargs here
) -> R:
    """
    Call into the currently active proxy tracing mode to do a
    SymInt/SymFloat/SymBool dispatch trace on a function that operates on
    these arguments.
    """
    mode = get_proxy_mode()
    if not mode:
        raise AssertionError("Expected proxy mode to be set")
    # Have to do it manually, because we're not doing the normal torch
    # dispatch machinery which disables it for us
    with disable_proxy_modes_tracing():
        # TODO: properly compute types
        types: list[type] = []
        return mode.__sym_dispatch__(func, types, args, kwargs)  # type: ignore[arg-type, return-value]


@contextmanager
def disable_proxy_modes_tracing() -> Generator[ProxyTorchDispatchMode, None, None]:
    return _disable_infra_mode(torch._C._TorchDispatchModeKey.PROXY)


def maybe_handle_decomp(
    proxy_mode: ProxyTorchDispatchMode,
    op: OpOverload,
    args: tuple[object, ...],
    kwargs: dict[str, object],
) -> object:
    from torch._inductor.compiler_bisector import CompilerBisector

    decomp_table = proxy_mode.decomposition_table
    if op in decomp_table:
        if CompilerBisector.disable_subsystem(
            "aot_eager_decomp_partition", "decomposition", lambda: repr(op)
        ):
            return NotImplemented

        with proxy_mode:
            proxy_mode.decomp_layers += 1
            out = decomp_table[op](*args, **kwargs)
            proxy_mode.decomp_layers -= 1
            return out

    return NotImplemented


def get_isolated_graphmodule(
    func: Callable[..., Any],
    args: tuple[object, ...],
    kwargs: dict[str, object],
    tracing_mode: _TracingMode = "real",
    decomposition_table: Mapping[OpOverload, Callable[..., Any]] | None = None,
) -> GraphModule:
    """A helper function used to get the GraphModule for the given func.

    It's expected to be used in the ProxyTensor tracing context.
    It detaches the args and kwargs from the current tracer so that the trace of
    the current graph module can be created without any side-effects.
    """
    wrapped, all_args = wrapper_and_args_for_make_fx(func, args, kwargs)

    with disable_proxy_modes_tracing():
        gm = make_fx(
            wrapped, decomposition_table=decomposition_table, tracing_mode=tracing_mode
        )(all_args)
    return gm


def _set_unbacked_bindings(out: object, out_proxy: _NestedProxys) -> None:
    """A helper function for setting up unbacked_bindings on the destination FX graph."""
    from .symbolic_shapes import compute_unbacked_bindings

    # Can't use detect_fake_mode here,
    #
    # python test/distributed/_tensor/test_dtensor_compile.py -k
    # test_tp_compile_fullgraph_is_seq_parallel_False
    #
    # will fail.  Very strange, it probably isn't right for them to be using
    # two fake modes there...
    fake_mode = typing.cast(
        "FakeTensorMode | CppFakeTensorMode | None",
        torch._C._get_dispatch_mode(torch._C._TorchDispatchModeKey.FAKE),
    )
    if fake_mode and fake_mode.shape_env:
        if symbol_to_path := compute_unbacked_bindings(fake_mode.shape_env, out):
            # `symbol_to_path` is keyed by the fresh unbacked symbol; each path
            # is relative to the *whole* output pytree (`out`). Route each
            # binding to the proxy that owns it. If `out_proxy` is already a
            # Proxy, it owns the whole output and keeps the original path.
            bindings_by_proxy: dict[Proxy, dict[sympy.Symbol, pytree.KeyPath]] = {}
            for symbol, path in symbol_to_path.items():
                proxy: _NestedProxys = out_proxy
                local_path = path
                # `out` and `out_proxy` are structurally congruent, so the
                # leading container keys index identically into both. Consume
                # them off `out_proxy` until we reach the owning Proxy leaf; the
                # remaining suffix (e.g. `.size()[0]`, or an InnerTensorKey for
                # a wrapper subclass) is the tensor-local accessor that the
                # per-node consumer resolves against that node's own value.
                while not isinstance(proxy, Proxy) and local_path:
                    try:
                        proxy = local_path[0].get(proxy)
                    except (IndexError, KeyError, AttributeError) as e:
                        raise AssertionError(
                            f"unbacked_bindings path {pytree.keystr(path)} does "
                            f"not index into the proxy pytree {out_proxy}"
                        ) from e
                    local_path = local_path[1:]

                if not isinstance(proxy, Proxy):
                    raise AssertionError(
                        f"Expected Proxy at binding path {pytree.keystr(path)}, "
                        f"got {type(proxy)}"
                    )

                bindings_by_proxy.setdefault(proxy, {})[symbol] = local_path

            # Merge rather than overwrite: multiple symbols (e.g. two unbacked
            # dims on one tensor) can route to the same node.
            for proxy, bindings in bindings_by_proxy.items():
                proxy.node.meta.setdefault("unbacked_bindings", {}).update(bindings)
