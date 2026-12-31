"""
How ``GuardsStatePickler`` (``torch/_dynamo/guards.py``) saves a guards state:
``GuardsStatePicklerBase`` reduces the objects plain pickle can't rebuild, and
prunes every value no guard reads to a ``_Missing`` sentinel.
``_resolves_by_reference`` and the helpers below it say which objects pickle by
reference, so that an identity guard on them still holds after load.
"""

from __future__ import annotations

import builtins
import collections
import contextlib
import copyreg
import enum
import importlib
import inspect
import itertools
import logging
import pickle
import sys
import types
from typing import Any, cast, NamedTuple, NoReturn, TYPE_CHECKING

import sympy

import torch
from torch._dynamo._function_pickler import FunctionPicklerBase
from torch._dynamo._guards_pickle_support import (
    _FAKE_TENSOR_OWNED_ATTRIBUTES,
    _get_unsupported_types,
    _is_shared_constant,
    _live_builtins,
    _NN_MODULE_STATE_ATTRS,
    _pickles_from_dict,
)
from torch._dynamo.package import _Missing, _PRUNED_VALUE_PID, SerializedCode
from torch._dynamo.utils import (
    dict_keys,
    enumerate_items_with_dict_position,
    get_type_dict_no_user_code,
    InvalidOrderedDict,
    iter_mro_static_attrs,
    iter_mro_static_dicts,
    normalize_count_iter,
)
from torch._library.custom_ops import CustomOpDef, OPDEFS
from torch._library.opaque_object import is_opaque_constant_type
from torch._subclasses.fake_tensor import (
    is_fake_tensor,
    maybe_get_fake_constant,
    maybe_get_fake_dispatch_keys,
    maybe_get_fake_pytype,
)
from torch._subclasses.meta_utils import safe_grad
from torch.utils import _pytree as pytree
from torch.utils._mode_utils import no_dispatch


if TYPE_CHECKING:
    from collections.abc import Callable

    # Called with the pickler and the object that pickle asks it about. The comment
    # on reducer_override says what the None and NotImplemented of a reducer mean.
    _Check = Callable[[Any, Any], bool]
    _Reducer = Callable[[Any, Any], Any]


# People filter for the messages of the pickler under the logger of guards.py.
log = logging.getLogger("torch._dynamo.guards")
_COUNT_ITERATOR_TYPE = type(itertools.count())


def raise_local_type_error(t: type) -> NoReturn:
    # A PackageError like the sibling checks in serialize_guards: a bypass, or
    # an error under strict_precompile, never an internal compiler error. The
    # message names the type only: repr(obj) is user code that can raise (one
    # caller runs outside the mapped dump) and can be a multi-KB nn.Module
    # printout.
    raise torch._dynamo.exc.PackageError(
        f"Type {t} cannot be saved "
        + "into torch.compile() package since it's defined in local scope. "
        + "Please define the class at global scope (top level of a module)."
    )


def _ordered_dict_order(value: object) -> tuple[int, ...] | None:
    if not issubclass(type(value), collections.OrderedDict):
        return None
    try:
        value = cast(collections.OrderedDict[Any, Any], value)
        return tuple(index for index, _, _ in enumerate_items_with_dict_position(value))
    except InvalidOrderedDict:
        return None


class _NamedTupleGuardClassUnavailable(torch._dynamo.exc.PackageError):
    pass


class GuardsStatePicklerBase(FunctionPicklerBase):
    """Everything of GuardsStatePickler that saved artifacts don't name: they
    resolve its reducers through GuardsStatePickler in guards.py."""

    # GuardsStatePickler defines it: pickle names a staticmethod by where it is
    # defined, and saved artifacts name it in guards.py.
    @staticmethod
    def _unpickle_sdp_backend(name: str) -> torch.nn.attention.SDPBackend:
        raise NotImplementedError

    def __init__(
        self,
        guard_tree_values: dict[int, Any],
        empty_values: dict[int, Any],
        missing_values: dict[int, Any],
        value_guarded_containers: dict[int, Any],
        *args: Any,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.guard_tree_values = guard_tree_values
        # The plain tuples an EQUALS_MATCH reads whole, by id; see the Note
        # above _keep. Required, because omitting it would carry no plain
        # tuple verbatim.
        self.value_guarded_containers = value_guarded_containers
        self.empty_values = empty_values
        self.missing_values = missing_values
        self._missing_cache: dict[str, _Missing] = {}
        self._globals_snapshots: dict[int, dict[str, Any]] = {}
        self._pruned_cells: dict[int, types.CellType] = {}
        # Elements of a container carried verbatim (a value-guarded __defaults__
        # tuple, see _keep_container_verbatim) must stay real even when an
        # unguarded attribute is the very same object and registers it mid-dump.
        self._verbatim_elements: set[int] = set()
        stack = list(value_guarded_containers.values())
        while stack:
            for element in stack.pop():
                if id(element) in self._verbatim_elements:
                    continue
                self._verbatim_elements.add(id(element))
                if isinstance(element, (list, tuple, set, frozenset)):
                    stack.append(element)
                elif isinstance(element, dict):
                    stack.append([*element.keys(), *element.values()])
        # Everything reachable from a value a guard compares whole: a constant
        # or opaque value type under EQUALS_MATCH, and what __tensor_unflatten__
        # gets back through a traceable wrapper subclass's ctx under
        # TENSOR_SUBCLASS_METADATA_MATCH. A pruned field anywhere inside would
        # fail the guard after load. Held, not just ids, since
        # __tensor_flatten__ may build the ctx afresh.
        self._whole_compared_values: dict[int, Any] = {}
        self._collect_whole_compared_values()

    def _collect_whole_compared_values(self) -> None:
        from torch.utils._python_dispatch import is_traceable_wrapper_subclass

        stack = [
            value
            for value in self.guard_tree_values.values()
            if pytree.is_constant_class(type(value))
            or is_opaque_constant_type(type(value))
        ]
        subclasses = [
            value
            for value in self.guard_tree_values.values()
            if is_traceable_wrapper_subclass(value)
        ]
        while subclasses:
            subclass = subclasses.pop()
            attrs, ctx = subclass.__tensor_flatten__()
            stack.append(ctx)
            for attr in attrs:
                inner = getattr(subclass, attr)
                if is_traceable_wrapper_subclass(inner):
                    subclasses.append(inner)
        while stack:
            value = stack.pop()
            if id(value) in self._whole_compared_values:
                continue
            self._whole_compared_values[id(value)] = value
            if isinstance(value, (list, tuple, set, frozenset)):
                stack.extend(value)
            elif isinstance(value, dict):
                stack.extend(value.keys())
                stack.extend(value.values())
            elif (
                hasattr(value, "__dict__")
                and not inspect.isclass(value)
                and not inspect.ismodule(value)
                and not inspect.isroutine(value)
                and not isinstance(value, (torch.nn.Module, torch.Tensor))
            ):
                stack.extend(vars(value).values())

    @classmethod
    def _unpickle_module(cls, state: Any) -> torch.nn.Module:
        mod = torch.nn.Module()
        mod.__setstate__(state)
        return mod

    @classmethod
    def _unpickle_tensor(
        cls,
        meta_tensor: torch.Tensor,
        device: torch.device,
        pytype: type,
        dispatch_keys_raw: int,
        grad: torch.Tensor,
    ) -> torch.Tensor:
        fake_mode = torch._subclasses.FakeTensorMode()
        ret = fake_mode.fake_tensor_converter.from_meta_and_device(
            fake_mode,
            meta_tensor,
            device,
            pytype,
            torch._C.DispatchKeySet.from_raw_repr(dispatch_keys_raw),
        )
        # Guard replay reads this metadata after dropping the user's attribute.
        object.__setattr__(ret, "constant", maybe_get_fake_constant(ret))
        # A .grad the guards never read is pruned to the _Missing sentinel on
        # the way in (only a training capture has one to prune at all); it was
        # not guarded on, so the rebuilt tensor does not need it, but assigning
        # the sentinel raises.
        ret.grad = grad if isinstance(grad, torch.Tensor) else None
        return ret

    @classmethod
    def _unpickle_traceable_wrapper_subclass(
        cls,
        meta_tensor: torch.Tensor,
        device: torch.device,
        pytype: type,
        dispatch_keys_raw: int,
        ctx: Any,
        inner_data: list[tuple[str, Any]],
    ) -> torch.Tensor:
        inner_tensors = dict(inner_data)

        outer_size, outer_stride = meta_tensor.shape, meta_tensor.stride()
        # Use the recorded pytype, not type(meta_tensor): a transparent wrapper
        # subclass (e.g. AsyncCollectiveTensor) whose __torch_dispatch__ desugars
        # ops to its inner tensor makes torch.empty_like() return a plain Tensor,
        # so meta_tensor loses the subclass type and Tensor.__tensor_unflatten__
        # does not exist.
        out = pytype.__tensor_unflatten__(  # type: ignore[attr-defined]
            inner_tensors, ctx, outer_size, outer_stride
        )
        out.pytype = pytype
        out.dispatch_keys = torch._C.DispatchKeySet.from_raw_repr(dispatch_keys_raw)
        return out

    @classmethod
    def _unpickle_dispatch_key_set(cls, raw_repr: int) -> torch._C.DispatchKeySet:
        return torch._C.DispatchKeySet.from_raw_repr(raw_repr)

    @classmethod
    def _unpickle_functorch_interpreter(
        cls, json: bytes
    ) -> torch._C._functorch.CInterpreter:
        return torch._C._functorch.CInterpreter.deserialize(json)

    @classmethod
    def _unpickle_mapping_proxy(
        cls, d: dict[Any, Any]
    ) -> types.MappingProxyType[Any, Any]:
        return types.MappingProxyType(d)

    @classmethod
    def _unpickle_type_dict_item(cls, owner: type, name: str) -> object:
        return get_type_dict_no_user_code(owner)[name]

    @classmethod
    def _unpickle_dict_keys(cls, elems: list[Any]) -> Any:
        return dict.fromkeys(elems).keys()

    @classmethod
    def _restore_ordered_dict_state(
        cls,
        value: collections.OrderedDict[Any, Any],
        state: tuple[Any, tuple[int, ...], bool],
    ) -> None:
        attrs, order, adopt_attrs = state
        keys = list(dict.keys(value))
        for index in order:
            collections.OrderedDict.move_to_end(value, keys[index])
        if attrs is None:
            return
        try:
            setstate = cast(Any, value).__setstate__
        except AttributeError:
            slots = None
            if isinstance(attrs, tuple) and tuple.__len__(attrs) == 2:
                attrs, slots = tuple.__getitem__(attrs, 0), tuple.__getitem__(attrs, 1)
            # Match CPython's Modules/_pickle.c:load_build, including bad states.
            if attrs is not None:
                if not isinstance(attrs, dict):
                    raise pickle.UnpicklingError("state is not a dictionary") from None
                if adopt_attrs:
                    for name, item in dict.items(value.__dict__):
                        dict.setdefault(attrs, name, item)
                    object.__setattr__(value, "__dict__", attrs)
                else:
                    for name, item in dict.items(attrs):
                        value.__dict__[name] = item
            if slots is not None:
                if not isinstance(slots, dict):
                    raise pickle.UnpicklingError(
                        "slot state is not a dictionary"
                    ) from None
                for name, item in dict.items(slots):
                    setattr(value, name, item)
        else:
            setstate(attrs)

    @classmethod
    def _unpickle_count_iter(cls, item: int, step: int) -> itertools.count[int]:
        return itertools.count(item, step)

    @classmethod
    def _unpickle_fsdp_module_type(
        cls, original_type: type[torch.nn.Module]
    ) -> type[torch.nn.Module]:
        return torch.distributed.fsdp._fully_shard._fully_shard.get_cls_to_fsdp_cls()[
            original_type
        ]

    @classmethod
    def _unpickle_ddp_module(
        cls, state: dict[str, Any]
    ) -> torch.nn.parallel.DistributedDataParallel:
        ty = torch.nn.parallel.DistributedDataParallel
        ddp = ty.__new__(ty)
        torch.nn.Module.__setstate__(ddp, state)
        return ddp

    @classmethod
    def _unpickle_c_op(cls, name: str) -> Any:
        return getattr(torch.ops._C, name)

    @classmethod
    def _unpickle_op(cls, namespace: str, opname: str, overloadname: str) -> Any:
        return getattr(getattr(getattr(torch.ops, namespace), opname), overloadname)

    @classmethod
    def _unpickle_custom_op_def(cls, qualname: str) -> Any:
        try:
            return OPDEFS[qualname]
        except KeyError:
            raise RuntimeError(
                f"Custom op {qualname} is not registered; import the module that "
                "defines it before loading"
            ) from None

    @classmethod
    def _unpickle_named_tuple_type(
        cls,
        name: str,
        fields: tuple[str, ...],
        key: tuple[str, str] | None = None,
    ) -> type[NamedTuple]:
        # Prefer the loading process's class: a rebuilt one has another identity
        # and none of the original's methods, attributes or annotations.
        if key is not None:
            module, qualname = key
            try:
                importlib.import_module(module)
            except ModuleNotFoundError:
                pass
            else:
                live = _resolve_namedtuple_identity(module, qualname)
                if live is not None and getattr(live, "_fields", None) == fields:
                    return live  # type: ignore[return-value]
        # pyrefly: ignore [bad-return]
        return collections.namedtuple(name, fields)

    @staticmethod
    def _apply_named_tuple_defaults(
        rebuilt: type[NamedTuple], defaults: tuple[Any, ...]
    ) -> None:
        raise NotImplementedError

    @staticmethod
    def _unpickle_named_tuple_reference(module: str, qualname: str) -> type:
        raise NotImplementedError

    def _pruned_function_defaults(
        self, obj: types.FunctionType
    ) -> tuple[Any, ...] | None:
        defaults = obj.__defaults__
        if defaults is None or self._keep_container_verbatim(defaults):
            return defaults
        return tuple(self._prune(v, "unguarded function default") for v in defaults)

    # Note [Reconstructing a function a guard is rooted at]
    #
    # A function whose qualname does not resolve back to it cannot be pickled by
    # reference, and every functools.wraps decorator produces one: the wrapper
    # copies the wrapped function's __module__ and __qualname__ while living in
    # the decorator's file. Such a function becomes a _Missing sentinel, which is
    # right for one nothing depends on. When a guard's source walks THROUGH it,
    # evaluating that source against the sentinel either raises while the guard
    # manager is still being built, failing the whole load, or -- for a name the
    # sentinel happens to have, like __module__ -- rebakes the guard against the
    # sentinel's value and misses forever with no error. So it is rebuilt from
    # its code object instead (FunctionPicklerBase._reduce_function), carrying
    # __code__, __name__, __qualname__, __module__, __closure__, __defaults__,
    # __kwdefaults__, __dict__, __doc__, __annotations__ and __type_params__.
    #
    # Rebuilding drags along whatever the function holds -- closure cells,
    # defaults, attributes, and the module scope its body reads -- and carrying
    # all of that would let an unpicklable neighbour fail a package that never
    # needed it. So only values some guard tree node references are carried
    # (_keep) and the rest become sentinels. A plain tuple is carried verbatim
    # only when an EQUALS_MATCH reads its values whole (`f.__defaults__ ==
    # (2.0, (1, 2))`): that guard rebakes its comparison constant from the
    # reconstructed function at load, so a pruned element would make it fail
    # forever with no load error. A plain dict is never carried verbatim, since
    # a whole-dict comparison lowers to DICT_KEYS_MATCH plus per-value guards.
    # A container registered by a length or type guard alone -- what bind_args
    # installs on __defaults__ for every called function with a positional
    # default -- is pruned per value, since those guards survive it. Being
    # registered is not what decides this: a whole-tuple EQUALS_MATCH and a
    # per-element guard through the same tuple coexist in ordinary code (a
    # call-site default binding next to `f.__defaults__ == (...)`), and only
    # the value guard says the tuple must stay whole; GuardBuilder.EQUALS_MATCH
    # records those tuples in value_guarded_containers, which the pickler takes
    # as a required argument. A dict/tuple SUBCLASS is verbatim whenever kept,
    # since its type must survive for the guard reading the slot
    # (_keep_container_verbatim).

    def _keep(self, value: object) -> bool:
        """Identity match; an interned value that collides is kept, harmlessly."""
        return id(value) in self.guard_tree_values

    def _missing(self, reason: str) -> _Missing:
        """One sentinel per reason; a snapshot prunes a whole module dict."""
        if reason not in self._missing_cache:
            self._missing_cache[reason] = _Missing(reason)
        return self._missing_cache[reason]

    def _prune(self, value: object, reason: str) -> object:
        if self._is_literal(value) or self._keep(value):
            return value
        return self._missing(reason)

    def _keep_container_verbatim(self, container: object) -> bool:
        """Whether a function container (__defaults__/__dict__/...) is carried whole
        rather than pruned per value; the rule and its reasons are in the Note
        [Reconstructing a function a guard is rooted at] above."""
        # The tuple case is decided on the recording alone. A recorded tuple is
        # also in guard_tree_values today (EQUALS_MATCH registers the value it
        # reads), but the failure mode of that second invariant breaking would
        # be the silent forever-miss this rule exists to prevent.
        if type(container) is tuple:
            return id(container) in self.value_guarded_containers
        if type(container) is dict:
            return False
        return self._keep(container)

    def _globals_snapshot(self, f_globals: dict[str, Any]) -> dict[str, Any]:
        """Built once per module dict, so every function rebuilt against that
        dict is built over ONE shared scope after load (pickle memoizes it)."""
        snapshot: dict[str, Any] | None = self._globals_snapshots.get(id(f_globals))
        if snapshot is None:
            snapshot = {}
            # Iterate a COPY: a CleanupHook can pop a name Dynamo installed out
            # of this dict from a weakref callback, and iterating it live while
            # pruning raises RuntimeError when that lands mid-loop.
            for name, value in dict(f_globals).items():
                # The live builtins.__dict__ is exempt from the keep contract
                # wherever it is bound, not just under __builtins__: a traced
                # module's own dict also holds it under Dynamo's
                # __builtins_dict___N alias, the SAME object, and that is the
                # dict a saved BUILTIN_MATCH guard registers. Keeping it "as
                # read" would carry all of builtins (~6 KB) per snapshot, so
                # every such slot travels as a reference resolved in the
                # loading process. It stays a dict, since a guard may have
                # walked through the slot and rebakes against whatever is in
                # it; where no guard registered it at all (caching_precompile
                # drops the BUILTIN_MATCH guard, and aot_compile's default
                # filter drops every global one) this hands back the live dict
                # rather than a sentinel, which the same rebake argument
                # covers. The cost: a guard that walked the slot rebakes
                # against the loading process's builtins rather than the
                # binding the compile saw, which is the rule
                # test_snapshot_keeps_the_save_time_value_of_a_guarded_global
                # pins for a guarded global.
                if value is builtins.__dict__:
                    snapshot[name] = _live_builtins
                else:
                    snapshot[name] = self._prune(value, "unguarded function global")
            # FunctionType binds builtins from the scope's __builtins__ at
            # creation, so that entry can never be a sentinel: a pruned one
            # becomes the real module. A dict without the key stays without it,
            # since FunctionType falls back to the loading frame's builtins and
            # a guard on the dict's shape must see the same keys. The key set is
            # the module dict's at save time, names Dynamo installed into it
            # included; a guard on the dict's shape compares against the live
            # dict at run time and is only as portable as those names (see the
            # commit message).
            if isinstance(snapshot.get("__builtins__"), _Missing):
                snapshot["__builtins__"] = builtins
            self._globals_snapshots[id(f_globals)] = snapshot
        return snapshot

    def _prune_cell(self, cell: types.CellType) -> types.CellType:
        # The contents decide: any guard that reads them registers them. A cell
        # with kept (or empty) contents passes through UNCHANGED so pickle
        # memoizes it and two functions closing over one variable still share it
        # after reload.
        try:
            contents = cell.cell_contents
        except ValueError:
            return cell
        if self._is_literal(contents) or self._keep(contents):
            return cell
        # Memoize by the ORIGINAL cell's identity so two functions sharing one
        # unguarded cell still share a single pruned cell after reload, rather
        # than each getting a distinct _Missing-filled one.
        pruned = self._pruned_cells.get(id(cell))
        if pruned is None:
            pruned = types.CellType(self._missing("unguarded function closure"))
            self._pruned_cells[id(cell)] = pruned
        return pruned

    def _reduce_function_by_value(self, obj: types.FunctionType) -> tuple[Any, ...]:
        """Pickle a function by value, pruned to what some guard reads.

        See Note [Reconstructing a function a guard is rooted at].
        """
        snapshot = None
        if self._keep(obj.__globals__):
            snapshot = self._globals_snapshot(obj.__globals__)
        # A container (__defaults__/__kwdefaults__/__dict__/__annotations__) is
        # carried whole or pruned per value; see _keep_container_verbatim.
        defaults = self._pruned_function_defaults(obj)

        kwdefaults = obj.__kwdefaults__
        if kwdefaults is not None and not self._keep_container_verbatim(kwdefaults):
            reason = "unguarded function kwdefault"
            kwdefaults = {k: self._prune(v, reason) for k, v in kwdefaults.items()}

        closure = obj.__closure__
        if closure is not None:
            # No _keep_container_verbatim gate like the other containers: a
            # guard through __closure__ always ends at cell_contents, which
            # registers the contents _prune_cell keys on, so per-cell pruning
            # already keeps what is read, and _prune_cell is length-preserving.
            closure = tuple(self._prune_cell(cell) for cell in closure)
        if self._keep_container_verbatim(obj.__dict__):
            attributes = obj.__dict__
        else:
            attributes = {
                name: self._prune(value, "unguarded function attribute")
                for name, value in obj.__dict__.items()
            }
        # An unguarded annotation/type param may be an unpicklable local class;
        # prune it. An exact dict is never carried whole, so the keep below only
        # fires for a dict SUBCLASS assigned onto __annotations__ that a guard
        # registered, and not even for that on 3.14, where the read copies. The
        # 3.14 FORWARDREF read reruns the annotate function with only NAME
        # lookups proxied, so it absorbs a missing name, a raising attribute or a
        # raising call, but the rest of the expression still runs for real:
        # formatting a proxy in an f-string (_Stringifier refuses __format__) or
        # a sub-expression that never touches a name (`()[0]`) raises out of it;
        # that would fail the dump for a slot the prune exists to make optional,
        # so drop the whole set instead.
        # Safe for those: FORWARDREF hands back the cached __annotations__ when
        # the function has one, so reaching the handler means the whole
        # __annotate__ call was unreadable, and a guard rooted at
        # fn.__annotations__ read them at trace time.
        try:
            raw_annotations = self._read_raw_annotations(obj)
        except RecursionError:
            # Not expression-shaped: an overflow drops a set that reads fine at
            # any other depth, cached and guarded ones included. It is the dump's
            # own limit, which pickle_guards_state reports as a bypass.
            raise
        except Exception as e:
            code = obj.__code__
            log.debug(
                "dropping the annotations of %s (%s:%d): %s",
                code.co_qualname,
                code.co_filename,
                code.co_firstlineno,
                e,
            )
            raw_annotations: dict[str, Any] = {}
        if self._keep_container_verbatim(raw_annotations):
            annotations = raw_annotations
        else:
            annotations = {
                name: self._prune(value, "unguarded function annotation")
                for name, value in raw_annotations.items()
            }
        type_params = getattr(obj, "__type_params__", None)
        if type_params is not None and not self._keep_container_verbatim(type_params):
            type_params = tuple(
                self._prune(t, "unguarded function type param") for t in type_params
            )
        return self._reduce_function(
            obj,
            defaults=defaults,
            kwdefaults=kwdefaults,
            closure=closure,
            attributes=attributes,
            doc=self._prune(obj.__doc__, "unguarded function doc"),
            annotations=annotations,
            type_params=type_params,
            globals_snapshot=snapshot,
        )

    # The C pickler saves an exact builtin container by type, before it ever
    # consults reducer_override, so a pruned ``self.its = [generator]`` was
    # still walked and still failed. persistent_id is asked about every object
    # first, so it is the one hook that can substitute those. Only the MUTABLE
    # exact containers: the compiler folds a constant tuple or frozenset into
    # one object shared across a module, so an unguarded ``self.dims = (0, 1)``
    # can be the very object in another function's co_consts or in a guarded
    # __defaults__, and substituting it by id would put the sentinel there.
    # Everything else in missing_values stays on the reducer_override path, and
    # so does a container that is also in empty_values: reducer_override checks
    # empty_values first, so a bound method's receiver is rebuilt empty rather
    # than as the sentinel, and this hook keeps that precedence.
    _PRUNED_CONTAINER_TYPES = frozenset({list, dict, set, bytearray})

    def persistent_id(self, obj: object) -> int | str | None:
        if (
            type(obj) in self._PRUNED_CONTAINER_TYPES
            and id(obj) in self.missing_values
            and id(obj) not in self.empty_values
            and id(obj) not in self._verbatim_elements
        ):
            return _PRUNED_VALUE_PID
        return None

    # pickle asks reducer_override about every object it saves: the first of
    # _REDUCERS whose check matches reduces it, and a reducer that returns None
    # leaves it to _FALLBACK_REDUCERS, like an object no check matches. There
    # every matching check runs in order until a reducer returns a reduction;
    # NotImplemented, also a reduction, means pickle's own.
    # pyrefly: ignore [bad-override]
    def reducer_override(
        self, obj: Any
    ) -> tuple[Callable[..., Any], tuple[Any, ...]] | Any:
        for matches, reduce in self._REDUCERS:
            if matches(self, obj):
                reduced = reduce(self, obj)
                if reduced is not None:
                    return reduced
                break
        for matches, reduce in self._FALLBACK_REDUCERS:
            if matches(self, obj):
                reduced = reduce(self, obj)
                if reduced is not None:
                    return reduced
        return NotImplemented

    @staticmethod
    def _is_reducible_ordered_dict(obj: Any) -> bool:
        return (
            issubclass(type(obj), collections.OrderedDict)
            and type(obj) not in copyreg.dispatch_table
            and inspect.getattr_static(obj, "__reduce__")
            is collections.OrderedDict.__reduce__
            and inspect.getattr_static(obj, "__reduce_ex__")
            is collections.OrderedDict.__reduce_ex__
        )

    def _reduce_ordered_dict(self, obj: Any) -> Any:
        if type(obj).__qualname__ != type(obj).__name__:
            raise_local_type_error(type(obj))
        # Native pickle normalizes storage to linked order, invalidating
        # storage-position sources and ORDERED_DICT_ORDER_MATCH on load.
        # Custom constructors/items/setitem must retain native callback order.
        preserve_storage = type(type(obj)).__call__ is type.__call__ and all(
            getattr(type(obj), name) is getattr(collections.OrderedDict, name)
            for name in ("__new__", "__init__", "__setitem__", "items")
        )
        order = _ordered_dict_order(obj)
        if order is None:
            # Native pickle may accept raw dict writes on an unguarded value.
            return NotImplemented
        if not preserve_storage and order != tuple(range(dict.__len__(obj))):
            if id(obj) not in self.guard_tree_values:
                return NotImplemented
            raise torch._dynamo.exc.PackageError(
                "Cannot preserve OrderedDict storage order with custom "
                "construction or item methods"
            )
        reduced = obj.__reduce__()
        state = vars(obj) if type(obj) is collections.OrderedDict else reduced[2]
        actual_attrs = vars(obj)
        adopt_attrs = state is actual_attrs or (
            isinstance(state, tuple)
            and tuple.__len__(state) == 2
            and tuple.__getitem__(state, 0) is actual_attrs
        )
        return (
            reduced[0],
            reduced[1],
            (state, order if preserve_storage else (), adopt_attrs),
            reduced[3],
            iter(dict.items(obj)) if preserve_storage else reduced[4],
            type(self)._restore_ordered_dict_state,
        )

    def _reduce_tensor(self, obj: torch.Tensor) -> Any:
        from torch.utils._python_dispatch import is_traceable_wrapper_subclass

        if id(obj) not in self.guard_tree_values:
            return _Missing, ("tensor guard tree",)

        if is_traceable_wrapper_subclass(obj):
            # inner_data is a list of tuples of:
            #   (inner attr name, unpickle func, tuple of func inputs)
            # This supports traceable wrapper subclass inner tensors.
            inner_data = []
            attrs, ctx = obj.__tensor_flatten__()
            # recursively call for inner tensor components
            for attr in attrs:
                inner = getattr(obj, attr)
                if isinstance(inner, torch.Tensor):
                    self.guard_tree_values[id(inner)] = inner
                inner_data.append((attr, inner))

            return type(self)._unpickle_traceable_wrapper_subclass, (
                torch.empty_like(obj, device="meta"),
                obj.device,
                type(obj),
                torch._C._dispatch_keys(obj).raw_repr(),
                ctx,
                inner_data,
            )

        # _dispatch_keys() on a fake reports the fake's own keys: besides
        # the fake device's backend, Python and PythonTLSSnapshot for a
        # Python FakeTensor and Fake for a C++ fake. A fake may instead
        # have recorded the real tensor's keys, e.g. a fake of an mkldnn
        # tensor (see Note [C++ fake dispatch keys] for a C++ fake).
        dispatch_keys = maybe_get_fake_dispatch_keys(obj)
        if dispatch_keys is None:
            dispatch_keys = torch._C._dispatch_keys(obj)
        is_fake = is_fake_tensor(obj)
        # For FakeTensors, record the real tensor's type. This is important
        # for cross-compilation where we compile with fake tensors but run
        # with real tensors. Only from_meta_and_device sets pytype; a fake
        # Parameter without one carries the Parameter marker. Guards on a
        # live fake (TENSOR_MATCH, TYPE_MATCH) must not use this fallback.
        pytype = type(obj)
        is_param = isinstance(obj, torch.nn.Parameter)
        if torch._subclasses.fake_tensor.is_python_fake_tensor(obj):
            pytype = torch.nn.Parameter if is_param else torch.Tensor
        elif is_fake and is_param and pytype is torch.Tensor:
            # A C++ fake's own type is the real type, but a C++ fake
            # Parameter can be a plain Tensor carrying the marker.
            pytype = torch.nn.Parameter
        pytype = maybe_get_fake_pytype(obj) or pytype
        # A fake answers empty_like with another fake (a Python fake through
        # its own __torch_dispatch__, whether or not its FakeTensorMode is
        # active), and that fake would drag the mode and its converters into
        # the pickle; no_dispatch, which also excludes the Fake dispatch key,
        # makes the template a plain meta tensor.
        with no_dispatch() if is_fake else contextlib.nullcontext():
            meta = torch.empty_like(obj, device="meta", requires_grad=obj.requires_grad)

        return (
            type(self)._unpickle_tensor,
            (
                meta,
                obj.device,
                pytype,
                dispatch_keys.raw_repr(),
                # Whatever .grad holds, without the non-leaf warning: a plain
                # non-leaf has None, a retained-grad non-leaf (torch.optim
                # permits one as a param) or a fake mirroring one has a real
                # tensor.
                safe_grad(obj),
            ),
            # The state slot, not a constructor argument: pickle memoizes the
            # tensor before saving state, so an attribute referring back to
            # the tensor round-trips instead of recursing.
            self._carried_tensor_attributes(obj, is_fake),
            None,
            None,
            type(self)._restore_tensor_attributes,
        )

    def _reduce_module(self, obj: torch.nn.Module) -> Any:
        if id(obj) not in self.guard_tree_values:
            return _Missing, ("module guard tree",)

        # A module with its own __setstate__ (RNNBase indexes _all_weights)
        # would read a pruned attribute at load, so it is pickled whole. DDP
        # is rebuilt through nn.Module.__setstate__ below, so it stays pruned.
        is_ddp = isinstance(obj, torch.nn.parallel.DistributedDataParallel)
        if is_ddp or type(obj).__setstate__ is torch.nn.Module.__setstate__:
            self._prune_unguarded_attributes(obj)

        # DDP module is a special case because it tries to restore unneeded
        # data in custom __setstate__. We cannot skip ddp module because it
        # is often a toplevel module.
        if is_ddp:
            # Not DDP.__getstate__: its default-process-group check only
            # protects DDP.__setstate__, which _unpickle_ddp_module never
            # calls. A guard on a dropped attribute could not be rebuilt
            # at load, so refuse here, a bypass, rather than save it.
            for name in obj._unpicklable_attrs:
                attr = obj.__dict__.get(name)
                if attr is not None and id(attr) in self.guard_tree_values:
                    raise torch._dynamo.exc.PackageError(
                        f"a guard reads DistributedDataParallel.{name}, which does not pickle"
                    )
            return type(self)._unpickle_ddp_module, (obj._picklable_state(),)

        if type(obj).__qualname__ == type(obj).__name__:
            return NotImplemented
        if obj.__class__.__getstate__ is torch.nn.Module.__getstate__:
            return type(self)._unpickle_module, (obj.__getstate__(),)
        return None

    def _reduce_sympy_function_class(self, obj: Any) -> Any:
        if not hasattr(obj, "_torch_unpickler"):
            # A reducer invariant, not a third-party value we cannot carry:
            # raise PackageError so pickle_guards_state's broad catch, which
            # rewraps everything else as a bypass, stays honest.
            raise torch._dynamo.exc.PackageError(
                f"sympy Function subclass {obj} must have _torch_unpickler attribute"
            )
        return obj._torch_unpickler, (obj._torch_handler_name,)

    def _refuse_symbolic_scalar(self, obj: Any) -> NoReturn:
        # Unconditional on purpose. A bystander in a PRUNABLE position (a
        # local_scope leaf, a direct nn.Module attribute) is registered in
        # missing_values and pruned by an earlier reducer before this one is
        # reached. Anything that does arrive here -- the sizes of a guarded
        # dynamic-shaped tensor's payload, or a scalar nested in a container
        # carried verbatim -- is refused, because no position reached here
        # can hold a sentinel safely.
        raise torch._dynamo.exc.PackageError(
            f"Cannot serialize {type(obj).__name__} {obj} (node: {obj.node})"
        )

    def _reduce_method_descriptor(self, obj: Any) -> Any:
        owner = obj.__objclass__
        flags = type.__dict__["__flags__"].__get__(owner, type(owner))
        if not flags & (1 << 8):  # Py_TPFLAGS_IMMUTABLETYPE
            raise torch._dynamo.exc.PackageError(
                f"Cannot serialize {type(obj).__name__} with a mutable owner"
            )
        for name, value in get_type_dict_no_user_code(owner).items():
            if value is obj:
                return type(self)._unpickle_type_dict_item, (owner, name)
        raise torch._dynamo.exc.PackageError(
            f"Cannot locate {obj!r} in {owner!r}.__dict__"
        )

    def _reduce_count_iter(self, obj: Any) -> Any:
        item, step = normalize_count_iter(obj)
        if item is not NotImplemented and step is not NotImplemented:
            return type(self)._unpickle_count_iter, (item, step)
        return None

    def _reduce_unsupported(self, obj: Any) -> Any:
        # Only when no guard reads it: a guarded one (a TYPE_MATCH on a
        # stream local, a FAKE_SCRIPT_TYPE_MATCH on a process-group local)
        # would otherwise load as a sentinel the rebuilt guard can never
        # match, so it is refused by name.
        if id(obj) in self.guard_tree_values:
            raise torch._dynamo.exc.PackageError(
                f"a guard reads a {type(obj).__name__}, which cannot be serialized"
            )
        return _Missing, ("unsupported",)

    def _reduce_function_object(self, obj: types.FunctionType) -> Any:
        if "<locals>" in obj.__qualname__.split("."):
            # Rebuilt whether or not a guard is rooted at it, as before this
            # change: it can never be found by name, and unlike a wraps
            # wrapper it has no module-level neighbourhood to drag along.
            return self._reduce_function_by_value(obj)
        if not self._fqn_resolves(obj):
            # See Note [Reconstructing a function a guard is rooted at].
            # A module absent from sys.modules (an exec-created function, or
            # __module__ is None) is an fqn mismatch too: pickling by
            # reference imports __module__ and re-reads the qualname, which
            # would not round back to this object -- it fails to resolve, or
            # resolves to a different one -- so rebuild a guarded function by
            # value and prune an unguarded one, rather than fall through and
            # fail the dump with pickle's PicklingError (a bypass).
            if id(obj) not in self.guard_tree_values:
                return _Missing, ("fqn mismatch",)
            return self._reduce_function_by_value(obj)
        return None

    @staticmethod
    def _is_fsdp_module_type(obj: Any) -> bool:
        return (
            inspect.isclass(obj)
            and hasattr(torch.distributed, "fsdp")
            and issubclass(obj, torch.distributed.fsdp._fully_shard.FSDPModule)
        )

    def _reduce_fsdp_module_type(self, obj: Any) -> Any:
        if obj is not torch.distributed.fsdp._fully_shard.FSDPModule:
            original_type = obj.__mro__[2]
            if not issubclass(original_type, torch.nn.Module):
                raise torch._dynamo.exc.PackageError(
                    f"Expected nn.Module subclass, got {original_type}"
                )
            if (
                original_type
                not in torch.distributed.fsdp._fully_shard._fully_shard.get_cls_to_fsdp_cls()
            ):
                raise torch._dynamo.exc.PackageError(
                    f"{original_type} not found in FSDP cls-to-fsdp-cls mapping"
                )
            return type(self)._unpickle_fsdp_module_type, (original_type,)
        return None

    def _is_prunable_guarded_object(self, obj: Any) -> bool:
        return (
            id(obj) in self.guard_tree_values
            and not inspect.isclass(obj)
            and not inspect.ismodule(obj)
            and not inspect.isroutine(obj)
            and not isinstance(obj, (torch.nn.Module, torch.Tensor))
            and type(obj).__module__.partition(".")[0] != "torch"
            and _pickles_from_dict(type(obj))
            and not hasattr(type(obj), "__slots__")
            # Last: on some objects (functools.partial) it creates __dict__.
            and hasattr(obj, "__dict__")
            and id(obj) not in self._whole_compared_values
        )

    def _reduce_guarded_object(self, obj: Any) -> Any:
        # A guarded user object (a train pipeline, a wrapper holding a
        # dataloader) would otherwise be pickled whole, so one unguarded
        # unpicklable attribute takes the frame down. Last, so the specific
        # reducers above get first refusal. Nothing a guard compares whole
        # is pruned (_whole_compared_values); skipping torch's own types on
        # top of that is only a conservative filter, so they stay whole.
        # The sentinel goes into this object's state only, not into
        # missing_values: another object pickled whole may hold the same
        # attribute and need it at load.
        pruned = self._unguarded_attributes(obj)
        if pruned:
            missing = self._missing("unguarded attribute")
            state = {k: missing if k in pruned else v for k, v in vars(obj).items()}
            # Swap only the state: a dict or list subclass's default reduce
            # also carries its items. Every protocol >= 2 reduces alike.
            rv = obj.__reduce_ex__(2)
            return (*rv[:2], state, *rv[3:])
        return None

    def _reduce_nested_named_tuple_type(self, obj: Any) -> tuple[Any, ...]:
        new = inspect.getattr_static(obj, "__new__", None)
        if type(new) is staticmethod:
            new = new.__func__
        defaults = None
        if type(new) is types.FunctionType:
            defaults = self._pruned_function_defaults(new)
        # Defaults travel as state so the setter applies them after the
        # class is rebuilt; a None state skips the setter.
        return (
            type(self)._unpickle_named_tuple_type,
            (obj.__name__, obj._fields, _namedtuple_identity_key(obj)),
            defaults,
            None,
            None,
            type(self)._apply_named_tuple_defaults,
        )

    _REDUCERS: tuple[tuple[_Check, _Reducer], ...] = (
        (
            lambda self, obj: id(obj) in self.empty_values,
            lambda self, obj: (type(obj).__new__, (type(obj),)),
        ),
        (
            lambda self, obj: obj is dict_keys,
            lambda self, obj: (type, (dict[Any, Any]().keys(),)),
        ),
        (
            lambda self, obj: inspect.iscode(obj),
            lambda self, obj: (
                type(self)._unpickle_code,
                (SerializedCode.from_code_object(obj),),
            ),
        ),
        (
            lambda self, obj: id(obj) in self.missing_values,
            lambda self, obj: (_Missing, ("missing values",)),
        ),
        (lambda self, obj: self._is_reducible_ordered_dict(obj), _reduce_ordered_dict),
        (
            lambda self, obj: isinstance(obj, torch.Tensor)
            and obj.device.type != "meta",
            _reduce_tensor,
        ),
        (lambda self, obj: isinstance(obj, torch.nn.Module), _reduce_module),
        (
            lambda self, obj: inspect.ismodule(obj),
            lambda self, obj: (type(self)._unpickle_python_module, (obj.__name__,)),
        ),
        (
            lambda self, obj: isinstance(obj, torch._C.DispatchKeySet),
            lambda self, obj: (
                type(self)._unpickle_dispatch_key_set,
                (obj.raw_repr(),),
            ),
        ),
        (
            lambda self, obj: isinstance(obj, torch._C._functorch.CInterpreter),
            lambda self, obj: (
                type(self)._unpickle_functorch_interpreter,
                (obj.serialize(),),
            ),
        ),
        (
            lambda self, obj: inspect.isclass(obj)
            and issubclass(obj, sympy.Function)
            and hasattr(obj, "_torch_handler_name"),
            _reduce_sympy_function_class,
        ),
        (
            lambda self, obj: (
                (key := _namedtuple_identity_key(obj)) is not None
                and key[0] != "__main__"
                and type(obj.__name__) is str
                and key[1] == obj.__name__
            ),
            lambda self, obj: (
                type(self)._unpickle_named_tuple_reference,
                _namedtuple_identity_key(obj),
            ),
        ),
        (
            lambda self, obj: _is_nested_named_tuple_type(obj),
            lambda self, obj: self._reduce_nested_named_tuple_type(obj),
        ),
        (
            lambda self, obj: isinstance(
                obj, (torch.SymInt, torch.SymFloat, torch.SymBool)
            ),
            _refuse_symbolic_scalar,
        ),
        (
            lambda self, obj: isinstance(obj, types.MappingProxyType),
            lambda self, obj: (type(self)._unpickle_mapping_proxy, (obj.copy(),)),
        ),
        (
            lambda self, obj: isinstance(
                obj, (types.MethodDescriptorType, types.ClassMethodDescriptorType)
            ),
            _reduce_method_descriptor,
        ),
        (lambda self, obj: type(obj) is _COUNT_ITERATOR_TYPE, _reduce_count_iter),
        (
            lambda self, obj: isinstance(obj, torch._dynamo.utils.dict_keys),
            lambda self, obj: (type(self)._unpickle_dict_keys, (list(obj),)),
        ),
        (
            lambda self, obj: isinstance(obj, torch._ops.OpOverloadPacket)
            and obj._qualified_op_name.startswith("_C::"),
            lambda self, obj: (type(self)._unpickle_c_op, (obj.__name__,)),
        ),
        (
            lambda self, obj: isinstance(obj, torch._ops.OpOverload),
            lambda self, obj: (
                type(self)._unpickle_op,
                (obj.namespace, obj._opname, obj._overloadname),
            ),
        ),
        (
            lambda self, obj: _is_registered_custom_op_def(obj),
            # Its Library holds a _DispatchModule, which cannot be pickled.
            lambda self, obj: (type(self)._unpickle_custom_op_def, (obj._qualname,)),
        ),
        (
            lambda self, obj: obj.__class__.__module__ == "builtins"
            and obj.__class__.__name__ == "PyCapsule",
            # Skipping PyCapsule since there isn't much to be guarded about them.
            lambda self, obj: (_Missing, ("capsule",)),
        ),
        (
            lambda self, obj: isinstance(obj, _get_unsupported_types()),
            _reduce_unsupported,
        ),
        (lambda self, obj: inspect.isfunction(obj), _reduce_function_object),
        (
            lambda self, obj: inspect.ismethod(obj),
            lambda self, obj: self._reduce_bound_method(obj),
        ),
        (
            lambda self, obj: isinstance(obj, types.CellType),
            lambda self, obj: self._reduce_cell(obj),
        ),
    )

    _FALLBACK_REDUCERS: tuple[tuple[_Check, _Reducer], ...] = (
        (
            lambda self, obj: hasattr(torch.distributed, "distributed_c10d")
            and isinstance(obj, torch.distributed.distributed_c10d.Work)
            and id(obj) not in self.guard_tree_values,
            lambda self, obj: (_Missing, ("distributed_c10d.Work",)),
        ),
        (
            lambda self, obj: isinstance(obj, torch.nn.attention.SDPBackend),
            lambda self, obj: (type(self)._unpickle_sdp_backend, (obj.name,)),
        ),
        (
            lambda self, obj: isinstance(obj, enum.Enum)
            and _resolves_by_reference(obj),
            # Enum's own __reduce_ex__ passes _value_ to the class, which may
            # not round-trip, and a nested enum would hit the check below.
            lambda self, obj: (getattr, (type(obj), obj.name)),
        ),
        (
            lambda self, obj: type(obj).__qualname__ != type(obj).__name__
            and not isinstance(obj, tuple),
            lambda self, obj: raise_local_type_error(type(obj)),
        ),
        (lambda self, obj: self._is_fsdp_module_type(obj), _reduce_fsdp_module_type),
        (
            lambda self, obj: self._is_prunable_guarded_object(obj),
            _reduce_guarded_object,
        ),
    )

    @classmethod
    def _restore_tensor_attributes(
        cls, tensor: torch.Tensor, state: dict[str, Any]
    ) -> None:
        for name, value in state.items():
            object.__setattr__(tensor, name, value)

    @staticmethod
    def _warn_dropped_tensor_attribute(name: str, value: object) -> None:
        message = (
            f"a tensor's {name!r} attribute holds {value!r}, which a guard may "
            f"read; the rebuilt FakeTensor keeps its own {name!r}, so such a "
            f"guard fails after load"
        )
        log.warning(message)
        torch._logging.trace_structured(
            "artifact",
            metadata_fn=lambda: {
                "name": "guard_state_dropped_tensor_attribute",
                "encoding": "string",
            },
            payload_fn=lambda: message,
        )

    def _carried_tensor_attributes(
        self, obj: torch.Tensor, is_fake: bool
    ) -> dict[str, Any] | None:
        """The Python attributes of ``obj``, pruned to what a guard reaches.

        A tensor is rebuilt from metadata, so a guard whose source traverses an
        attribute assigned onto it cannot be rebuilt unless the attribute is
        carried. An unguarded value becomes the _Missing sentinel, since it may
        not pickle; its name stays, as a HASATTR guard reads only presence.
        """
        state = getattr(obj, "__dict__", None)
        if not state:
            return None
        carried: dict[str, Any] = {}
        for name, value in state.items():
            if name in _FAKE_TENSOR_OWNED_ATTRIBUTES:
                if not is_fake and self._keep(value):
                    if not self._is_literal(value):
                        raise torch._dynamo.exc.PackageError(
                            f"a guard reads {name!r} off a tensor, but a rebuilt "
                            f"tensor is a FakeTensor, which stores its own state there"
                        )
                    # A literal can match an unrelated guard's interned value by
                    # id, so this may not be a guard read. If it is, the loaded
                    # guard sees the FakeTensor's own value and never passes.
                    self._warn_dropped_tensor_attribute(name, value)
                continue
            if name.startswith("_dynamo_") and not self._keep(value):
                # Rebuilding TENSOR_MATCH reads Dynamo's markings off the loaded
                # tensor, and its check cannot take a _Missing in place of one.
                continue
            carried[name] = self._prune(value, "unguarded tensor attribute")
        return carried or None

    def _prune_unguarded_attributes(self, obj: Any) -> None:
        for attr in self._unguarded_attributes(obj).values():
            self.missing_values[id(attr)] = attr

    def _unguarded_attributes(self, obj: Any) -> dict[str, Any]:
        """The ``__dict__`` values nothing guards, which are prunable.

        Reaching an object through the guard tree does not mean its whole state
        is needed, only the attributes a guard actually reads. The rest becomes
        the _Missing sentinel, which is what keeps an unpicklable bystander (a
        generator, a live iterator, a C handle) from taking the frame down.
        What an nn.Module itself reads back at load stays: the containers in
        _NN_MODULE_STATE_ATTRS. Precondition: the caller has checked that
        unpickling obj reads nothing but its ``__dict__`` back (nn.Module's
        __setstate__, or ``_pickles_from_dict``), since any other hook may read
        anything.
        """
        unguarded = {}
        for name, attr in obj.__dict__.items():
            if isinstance(attr, (torch.Tensor, torch.nn.Module)):
                continue
            if name in _NN_MODULE_STATE_ATTRS:
                continue
            if id(attr) in self.guard_tree_values:
                continue
            if callable(attr):
                continue
            if _is_shared_constant(attr):
                continue
            if id(attr) in self._verbatim_elements:
                continue
            if id(attr) in self._whole_compared_values:
                continue
            unguarded[name] = attr
        return unguarded


# _pickles_as_its_own_global predicts GuardsStatePickler's reduction with this
# protocol and the global copyreg.dispatch_table (the pickler sets none).
_GUARDS_PROTOCOL = pickle.DEFAULT_PROTOCOL


def _namedtuple_new_globals_name(value: types.FunctionType) -> str | None:
    # collections.namedtuple / typing.NamedTuple builds __new__ via eval into a
    # private dict with {"_tuple_new": tuple.__new__, "__builtins__": {},
    # "__name__": f"namedtuple_{typename}"}.
    g = value.__globals__
    if type(g) is not dict or len(g) != 3:
        return None
    name = g.get("__name__")
    if type(name) is not str or not name.startswith("namedtuple_"):
        return None
    builtins_dict = g.get("__builtins__")
    if (
        type(builtins_dict) is not dict
        or builtins_dict
        or value.__builtins__ is not builtins_dict
    ):
        return None
    if g.get("_tuple_new") is not tuple.__new__:
        return None
    return name


def _is_nested_named_tuple_type(obj: object) -> bool:
    if not (inspect.isclass(obj) and issubclass(obj, tuple)):
        return False
    if not hasattr(obj, "_fields"):
        return False
    # collections.namedtuple called in a function gives a top-level-looking
    # qualname that is not a global of __module__, and a loading process's
    # __main__ is a different program.
    if obj.__qualname__ != obj.__name__ or obj.__module__ == "__main__":
        return True
    # The static lookup first: _fqn_resolves can run a module __getattr__.
    if _namedtuple_identity_key(obj) is not None:
        return False
    return not FunctionPicklerBase._fqn_resolves(obj)


def _needs_namedtuple_class_guard(value: object) -> bool:
    if not issubclass(type(value), type) or not issubclass(cast(type, value), tuple):
        return False
    cls = cast(type, value)
    if type(next(iter_mro_static_attrs(cls, "_fields"), None)) is tuple:
        return True
    new = next(iter_mro_static_attrs(cls, "__new__"), None)
    if type(new) is staticmethod:
        new = new.__func__
    return (
        type(new) is types.FunctionType
        and _namedtuple_new_globals_name(new) is not None
    )


def _resolve_namedtuple_identity(module: str, qualname: str) -> type | None:
    value: object = sys.modules.get(module)
    for name in qualname.split("."):
        owner_type = type(value)
        if name == "<locals>":
            return None
        if owner_type is types.ModuleType:
            value = vars(value).get(name)
            continue
        if not issubclass(owner_type, type) or (
            next(iter_mro_static_attrs(owner_type, "__getattribute__"), None)
            is not type.__getattribute__
        ):
            return None
        # A metaclass data descriptor can shadow the raw class attribute.
        for descriptor in iter_mro_static_attrs(owner_type, name):
            descriptor_type = type(descriptor)
            if any(
                magic in namespace
                for _, namespace in iter_mro_static_dicts(descriptor_type)
                for magic in ("__set__", "__delete__")
            ):
                return None
            break
        value = next(iter_mro_static_attrs(cast(type, value), name), None)
        if any("__get__" in ns for _, ns in iter_mro_static_dicts(type(value))):
            return None
    # A path rebound to a different class must not collapse two captured ids.
    meta = type(value)
    if not issubclass(meta, type):
        return None
    cls = cast(type, value)
    if (
        # abc.ABC and the like are fine; reducer_override refuses a nested one.
        meta.__qualname__ == meta.__name__
        and next(iter_mro_static_attrs(meta, "__getattribute__"), None)
        is type.__getattribute__
        and issubclass(cls, tuple)
        and type(cls.__module__) is str
        and cls.__module__ == module
        and type(cls.__qualname__) is str
        and cls.__qualname__ == qualname
    ):
        return cls
    return None


def _namedtuple_identity_key(value: object) -> tuple[str, str] | None:
    """(module, qualname) of a namedtuple class that a loading process can look up
    by name, else None."""
    if not _needs_namedtuple_class_guard(value):
        return None
    cls = cast(type, value)
    module, qualname = cls.__module__, cls.__qualname__
    if type(module) is not str or type(qualname) is not str:
        return None
    owner = sys.modules.get(module)
    if type(owner) is not types.ModuleType or (
        module != "__main__" and vars(owner).get("__spec__") is None
    ):
        return None
    if _resolve_namedtuple_identity(module, qualname) is value:
        return module, qualname
    return None


def _is_registered_custom_op_def(value: object) -> bool:
    return isinstance(value, CustomOpDef) and OPDEFS.get(value._qualname) is value


def _resolves_by_reference(value: object) -> bool:
    """Whether unpickling ``value`` in another process yields that process's
    canonical object, so an identity guard rebuilt at load checks the right id.
    """
    if isinstance(value, types.ModuleType):
        return sys.modules.get(value.__name__) is value
    if isinstance(value, enum.Enum):
        owner = type(value)
        # Not owner.__dict__: a member named like an Enum attribute (name,
        # value) is stored behind a descriptor there. A composite Flag member
        # has no name on Python 3.10.
        return (
            _resolves_by_reference(owner)
            and isinstance(value.name, str)
            and getattr(owner, value.name, None) is value
        )
    if _is_nested_named_tuple_type(value):
        # GuardsStatePickler.reducer_override rebuilds it as a fresh class
        # unless it resolves by name in __main__.
        return (
            isinstance(value, type)
            and value.__module__ == "__main__"
            and value.__qualname__ == value.__name__
            and _namedtuple_identity_key(value) is not None
        )
    if isinstance(value, type) and type(value).__qualname__ != type(value).__name__:
        # GuardsStatePickler.reducer_override refuses a nested or local metaclass.
        return False
    if isinstance(value, (type, types.FunctionType, types.BuiltinFunctionType)):
        return FunctionPicklerBase._fqn_resolves(value)  # type: ignore[arg-type]
    return _is_registered_custom_op_def(value) or _pickles_as_its_own_global(value)


def _pickles_as_its_own_global(value: object) -> bool:
    """Whether ``value``, one of its ``__module__``'s globals, is saved by
    pickle's default lookup (``copyreg.dispatch_table``, then ``__reduce_ex__``)
    as a reference to the module global that is ``value`` itself, as for
    ``typing.List``, which reduces to ``"List"``. Any other value is refused
    without running its reduction. User objects can raise anywhere in here,
    which just means no."""
    if isinstance(value, (torch.Tensor, torch.nn.Module)):
        return False
    try:
        cls = type(value)
        if cls.__qualname__ != cls.__name__:
            # GuardsStatePickler.reducer_override, which pickle tries first,
            # refuses an instance of a nested or local class unless it is a
            # tuple; this refuses those tuples too, which only drops a guard.
            return False
        reduce = copyreg.dispatch_table.get(cls)
        if (
            reduce is None
            and cls.__reduce_ex__ is object.__reduce_ex__
            and cls.__reduce__ is object.__reduce__
        ):
            return False
        module_name = getattr(value, "__module__", None)
        module = sys.modules.get(module_name) if isinstance(module_name, str) else None
        # The reduction is user code, possibly O(size), and this runs per guard:
        # only reduce a value that is one of its module's own globals. list()
        # snapshots the dict, which another thread may grow mid-scan.
        if module is None or not any(v is value for v in list(vars(module).values())):
            return False
        name = reduce(value) if reduce else value.__reduce_ex__(_GUARDS_PROTOCOL)
        return (
            isinstance(name, str)
            and FunctionPicklerBase._lookup(module_name, name) is value
        )
    except Exception:
        return False
