"""
The part of ``GuardsStatePickler`` (``torch/_dynamo/guards.py``) that decides
what a guards-state snapshot carries: ``GuardsStatePicklerBase`` prunes every
value no guard reads to a ``_Missing`` sentinel, and ``_resolves_by_reference``
and the helpers below it say which objects pickle by reference, so that an
identity guard on them still holds after load.
"""

from __future__ import annotations

import builtins
import copyreg
import enum
import inspect
import logging
import pickle
import sys
import types
from typing import Any

import torch
from torch._dynamo._function_pickler import FunctionPicklerBase
from torch._dynamo._guards_pickle_support import (
    _FAKE_TENSOR_OWNED_ATTRIBUTES,
    _is_shared_constant,
    _live_builtins,
    _NN_MODULE_STATE_ATTRS,
)
from torch._dynamo.package import _Missing, _PRUNED_VALUE_PID
from torch._library.custom_ops import CustomOpDef, OPDEFS
from torch._library.opaque_object import is_opaque_constant_type
from torch.utils import _pytree as pytree


# People filter for the messages of the pickler under the logger of guards.py.
log = logging.getLogger("torch._dynamo.guards")


class GuardsStatePicklerBase(FunctionPicklerBase):
    """Everything of GuardsStatePickler that saved artifacts don't name: they
    resolve its reducers through GuardsStatePickler in guards.py."""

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
        defaults = obj.__defaults__
        if defaults is not None and not self._keep_container_verbatim(defaults):
            reason = "unguarded function default"
            defaults = tuple(self._prune(v, reason) for v in defaults)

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


def _is_nested_named_tuple_type(obj: object) -> bool:
    return (
        inspect.isclass(obj)
        and issubclass(obj, tuple)
        and hasattr(obj, "_fields")
        and obj.__qualname__ != obj.__name__
    )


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
        # GuardsStatePickler.reducer_override rebuilds it as a fresh class.
        return False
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
