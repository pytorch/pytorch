"""
The reducers the guards-state pickler (``GuardsStatePickler`` in guards.py) and
the AOT compile pickler (``AOTCompilePickler`` in aot_compile.py) share for
objects pickle cannot rebuild by reference. See ``FunctionPicklerBase``.
"""

import importlib
import inspect
import logging
import pickle
import sys
import types
from collections.abc import Callable
from typing import Any, TYPE_CHECKING

import torch


if TYPE_CHECKING:
    from .package import SerializedCode


logger = logging.getLogger(__name__)


class FunctionPicklerBase(pickle.Pickler):
    """Reducers for objects pickle cannot rebuild by reference: code objects,
    closure cells, python modules, bound methods, and functions rebuilt from
    their code object.

    GuardsStatePickler and AOTCompilePickler each keep their own dispatch and
    decide what a rebuilt function carries; this class fixes HOW it is rebuilt,
    so a fix here cannot be missed in one pickler.

    Defaults, kwdefaults, __doc__, __dict__, __annotations__ and __type_params__
    travel as pickle STATE, applied after memoization, so `wrapper.me = wrapper`
    cycles end. A closure cell and the globals snapshot are reduce ARGUMENTS: a
    function closing over itself, or stored in its own module snapshot, is
    reduced twice, and save_reduce's recursive-object fallback (present in both
    the C and the pure-Python pickler) drops the outer copy.
    """

    # The reducers stay classmethods: pickle reduces a bound classmethod to
    # getattr(owner, name), so an artifact names the subclass and resolves the
    # reducer through its MRO. A staticmethod would pickle by __qualname__ and
    # change the artifact.
    @classmethod
    def _unpickle_code(cls, serialized_code: "SerializedCode") -> types.CodeType:
        # Not imported at module level: package.py builds DynamoCache on import,
        # which reaches guards.py, which subclasses this class.
        from .package import SerializedCode

        return SerializedCode.to_code_object(serialized_code)

    @classmethod
    def _unpickle_python_module(cls, name: str) -> types.ModuleType:
        return importlib.import_module(name)

    @classmethod
    def _unpickle_bound_method(cls, func: Any, base: Any) -> types.MethodType:
        return types.MethodType(func, base)

    @classmethod
    def _unpickle_empty_cell(cls) -> types.CellType:
        return types.CellType()

    @classmethod
    def _set_cell_contents(cls, cell: types.CellType, state: tuple[Any]) -> None:
        # The contents travel wrapped in a 1-tuple: pickle skips the state step
        # entirely when the state object is None, and None is an ordinary cell
        # value that must not come back as an empty cell.
        cell.cell_contents = state[0]

    @classmethod
    def _build_function(
        cls,
        f_globals: dict[str, object],
        module: Any,
        code: types.CodeType,
        qualname: str,
        name: str,
        closure: tuple[types.CellType, ...] | None,
    ) -> types.FunctionType:
        fn = types.FunctionType(code, f_globals, name, None, closure)
        # FunctionType derives __module__ from f_globals["__name__"], which is
        # not what the live function had (functools.wraps copied it, a decorator
        # set it, or it is None), so restore the recorded value unconditionally
        # rather than relying on the scope. Only the stub objects to a non-str;
        # the runtime setter accepts any object.
        fn.__module__ = module  # type: ignore[assignment]
        fn.__qualname__ = qualname
        return fn

    @classmethod
    def _unpickle_fn_from_module(
        cls,
        scope: Any,
        module: Any,
        code: types.CodeType,
        qualname: str,
        name: str,
        closure: tuple[types.CellType, ...] | None,
    ) -> types.FunctionType:
        # `scope` is the __name__ of the module dict the code was compiled
        # against (fn.__globals__), which is what the body reads at call time;
        # `module` is fn.__module__, restored as an attribute. functools.wraps
        # copies __module__ from the wrappee, so the two differ for a wrapper
        # defined in another file, and a function whose __module__ is None still
        # has a scope. A pickler that guards __globals__ sends the snapshot
        # variant instead. Importing here runs that module's top-level code at
        # load if it is not loaded yet; for a wraps wrapper that is the
        # decorator's module, almost always already imported. A scope that only
        # existed in sys.modules at save (exec-created, transformers_modules.*)
        # comes back empty: safe on the guard-serialization path, which reads
        # attributes off the rebuilt function without calling it; a pickler
        # whose functions are CALLED after load (AOTCompilePickler) sees an
        # empty scope as a NameError at first call, not a load error. "__main__"
        # imports the LOADING process's __main__, as pickle's own by-reference
        # path does; a module that swapped a proxy into sys.modules
        # (torch.backends.cudnn) imports as that proxy, as the old import of
        # __module__ did.
        # Not every __name__ is importable: a <locals>/exec function can carry
        # None or "" (bare globals with no __name__), and a relative name
        # (".rel") or a module whose body raises fails import with something
        # other than ImportError. None of those should fail the load, so require
        # a non-empty str and swallow any Exception from the import into the
        # empty scope (a SystemExit or KeyboardInterrupt still propagates).
        f_globals: dict[str, object] = {}
        why: str | Exception = f"scope {scope!r} is not an importable name"
        if isinstance(scope, str) and scope:
            try:
                f_globals = importlib.import_module(scope).__dict__
            except Exception as e:
                why = e
        if not f_globals:
            logger.debug("rebuilding %s with an empty scope: %s", qualname, why)
        return cls._build_function(f_globals, module, code, qualname, name, closure)

    @classmethod
    def _unpickle_fn_from_snapshot(
        cls,
        scope: dict[str, object],
        module: Any,
        code: types.CodeType,
        qualname: str,
        name: str,
        closure: tuple[types.CellType, ...] | None,
    ) -> types.FunctionType:
        # The scope is a reduce ARGUMENT: every function rebuilt against one
        # module dict shares this one object, which pickle fills in as its items
        # load, so a function reached while the dict is still loading (a
        # module-scope wrapper is itself an item of its own snapshot) still sees
        # the complete scope once the load finishes. Applied as pickle STATE it
        # would have been a copy of whatever had loaded by then.
        return cls._build_function(scope, module, code, qualname, name, closure)

    @classmethod
    def _apply_function_state(
        cls, fn: types.FunctionType, state: tuple[Any, ...]
    ) -> None:
        # Every write here must stay idempotent: for a function that is an item
        # of its own globals snapshot (or closes over itself) the pure-Python
        # pickler applies the state on both save_reduce passes; the C pickler
        # drops the outer pass after the memo fetch, so it runs once there.
        defaults, kwdefaults, attributes, doc, annotations, type_params = state
        fn.__defaults__ = defaults
        fn.__kwdefaults__ = kwdefaults
        # FunctionType() takes __doc__ from the code object and leaves
        # __annotations__/__type_params__ empty (the compiler sets them on the
        # function after creating it);
        # functools.wraps overwrote them on the live function and a guard rooted
        # there rebakes, so restore what the reducer captured.
        fn.__doc__ = doc
        fn.__annotations__ = annotations
        # On Python < 3.12 there is no __type_params__ slot, so both a live
        # function's __type_params__ and the write below land in __dict__.
        # Assign __dict__ first so the reducer's (possibly pruned) type_params
        # wins over whatever the carried __dict__ holds under that key.
        fn.__dict__ = attributes
        if type_params is not None:
            fn.__type_params__ = type_params

    @staticmethod
    def _is_literal(value: object) -> bool:
        # An always-picklable constant: the singletons and scalars dynamo treats
        # as constants, NOT every common_constant_type (torch.finfo/iinfo do not
        # pickle). The guard pickler carries these whether or not a guard reads
        # them: pruning buys nothing and, since _keep matches by id, would make
        # the rebuilt state depend on whether some unrelated guard happened to
        # register the interned value. The AOT pickler skips probing them.
        if value is None or value is Ellipsis or value is NotImplemented:
            return True
        return type(value) in (
            bool,
            int,
            float,
            complex,
            str,
            bytes,
            torch.dtype,
            torch.device,
            torch.layout,
            torch.memory_format,
        )

    @staticmethod
    def _fqn_resolves(fn: types.FunctionType | type) -> bool:
        """Whether pickling fn (a function or a class) by reference (import
        __module__, walk __qualname__) lands back on fn. False for a <locals> one, a functools.wraps
        wrapper (it carries the wrappee's names), an exec-created function, or
        a module absent from sys.modules; pickling those by reference fails at
        dump with PicklingError (a bare AttributeError from the C pickler for a
        <locals> name below 3.14), so the caller rebuilds them from the code
        object (or prunes them). Conservative on purpose: pickle would import a
        module that is not in sys.modules yet, this reports False for it
        (guards.py explains why on its caller), and a "<locals>" qualname
        component is refused like pickle refuses it. GuardsStatePickler handles
        <locals> on its own branch before asking; AOTCompilePickler dispatches
        on this alone."""
        if "<locals>" in fn.__qualname__.split("."):
            return False
        return FunctionPicklerBase._lookup(fn.__module__, fn.__qualname__) is fn

    @staticmethod
    def _lookup(module_name: object, dotted_name: str) -> object:
        """What pickle's by-reference lookup of ``module_name.dotted_name``
        finds among the imported modules, or None."""
        # __module__ need not be a str (a decorator can set anything); an
        # unhashable one must not TypeError out of the reducer.
        module = sys.modules.get(module_name) if isinstance(module_name, str) else None
        if module is None:
            return None
        resolved: object = module
        for name in dotted_name.split("."):
            resolved = getattr(resolved, name, None)
        return resolved

    @staticmethod
    def _read_raw_annotations(obj: Any, *, evaluate: bool = False) -> dict[str, Any]:
        # Reading obj.__annotations__ directly forces PEP 649 lazy evaluation on
        # 3.14+, raising NameError for a TYPE_CHECKING-only name. Ask for the
        # FORWARDREF format instead: it evaluates what it can and falls back to
        # proxies only for names that do not resolve, returning a COPY either
        # way. A ForwardRef proxy carries its owner and may not pickle (it does
        # not for a local function), so the caller prunes any it does not need.
        # `evaluate` asks for the VALUE format instead, for a caller that has to
        # serialize the values and cannot carry a proxy; that read raises for a
        # name that does not resolve. Either format can raise -- FORWARDREF only
        # when the annotation does real work outside a name lookup (formatting a
        # proxy in an f-string, `()[0]`), which the guards.py caller explains --
        # and both are left raising here: whether the set can be dropped is the
        # caller's question, and each caller logs the drop it takes.
        if sys.version_info >= (3, 14):
            import annotationlib

            fmt = annotationlib.Format
            return annotationlib.get_annotations(
                obj, format=fmt.VALUE if evaluate else fmt.FORWARDREF
            )
        return obj.__annotations__

    def _reduce_cell(self, cell: types.CellType) -> tuple[Any, ...]:
        try:
            contents = cell.cell_contents
        except ValueError:
            # A free variable only assigned on a path that did not run.
            return type(self)._unpickle_empty_cell, ()
        return (
            type(self)._unpickle_empty_cell,
            (),
            (contents,),
            None,
            None,
            type(self)._set_cell_contents,
        )

    def _reduce_bound_method(
        self, method: types.MethodType, *, receiver_is_live: bool = False
    ) -> tuple[Callable[..., Any], tuple[Any, ...]] | None:
        # pickle rebuilds a bound method by getattr() on self at load, which is
        # wrong when that does not resolve back to the same bound method; those
        # carry the function and self explicitly. `receiver_is_live` says
        # getattr() on the load-time receiver serves names as it does here (it
        # is handed over as external data, a persistent_id reference), so only
        # the probe below decides; the per-instance and __getattr__ gates exist
        # for a receiver that is rebuilt, possibly as a different type.
        receiver = method.__self__
        cls = type(receiver)
        func = method.__func__
        # A name served PER-INSTANCE (an instance __dict__ monkeypatch such as
        # obj.f = MethodType(f, obj), or a __slots__ member) is carried as
        # func+self explicitly: getattr() at load hands back whatever the dict
        # or slot holds, a raw function or a method bound elsewhere, never a
        # method over this pair, and in the self-cycle case the slot is not even
        # restored yet. The __dict__ clause only sees a receiver that HAS an
        # instance dict, so a pure-slots receiver falls through it to the slot
        # check (a slotted subclass of a non-slotted base has both, and either
        # clause gives the same answer). A class defining __getattr__ (nn.Module
        # included) takes the pair before either gate, without probing.
        # Probing would run that user code, and a subclass may rebuild such a
        # receiver as a DIFFERENT type at load
        # (GuardsStatePickler._unpickle_module turns a non-referenceable module
        # into a bare torch.nn.Module), on which getattr() would not resolve
        # the method. Both gates are skipped for a type receiver (a classmethod;
        # its namespace is restored with the class) and for a live receiver,
        # whose names getattr() serves at load exactly as it does now; those
        # are probed. issubclass(cls, ...) rather than isinstance so a raising
        # __getattribute__ cannot escape before the try below.
        explicit = (type(self)._unpickle_bound_method, (func, receiver))
        exempt = issubclass(cls, type) or receiver_is_live
        try:
            if not exempt and hasattr(cls, "__getattr__"):
                return explicit
            # __name__ is not guaranteed: MethodType accepts any callable, so
            # func may be a functools.partial with no __name__, or a proxy whose
            # __getattr__ raises something other than AttributeError; both fall
            # through to the explicit reduce rather than out of the reducer. Read
            # after the gate above, which takes the pair without probing func.
            name = getattr(func, "__name__", None)
            self_dict = getattr(receiver, "__dict__", None)
            if not exempt and (
                (isinstance(self_dict, dict) and name in self_dict)
                or (
                    name is not None
                    and isinstance(
                        inspect.getattr_static(cls, name, None),
                        types.MemberDescriptorType,
                    )
                )
            ):
                return explicit
            inner = getattr(receiver, name, None) if name is not None else None
        except Exception:
            # A probe that raises anything -- a __getattribute__ override, a
            # metaclass __getattr__ (which hasattr(cls, ...) also reaches), a
            # property -- falls back to the explicit reduce, which is always
            # correct.
            return explicit
        # Only a method BOUND to this receiver over this function proves the
        # class MRO resolves back to it. getattr can also hand back the raw
        # function (a staticmethod under that name), and pickle's default
        # getattr() reconstruction would then load a function where a method was.
        if (
            inspect.ismethod(inner)
            and inner.__func__ is func
            and inner.__self__ is receiver
        ):
            return None
        return explicit

    def _reduce_function(
        self,
        fn: types.FunctionType,
        *,
        defaults: tuple[Any, ...] | None,
        kwdefaults: dict[str, Any] | None,
        closure: tuple[types.CellType, ...] | None,
        attributes: dict[str, Any],
        doc: Any,
        annotations: dict[str, Any],
        type_params: tuple[Any, ...] | None,
        globals_snapshot: dict[str, Any] | None,
    ) -> tuple[Any, ...]:
        # Everything is passed in rather than read off fn: the subclass decides
        # what the rebuilt function carries, and the guard pickler prunes what
        # no guard reads so an unpicklable local class in an annotation -- or a
        # __doc__ reassigned to an unpicklable object -- cannot fail the whole
        # dump (a failure there silently bypasses the package).
        # Both unpicklers take (scope, module, code, qualname, name, closure):
        # the scope is the module NAME to import or the snapshot dict itself.
        args = (fn.__module__, fn.__code__, fn.__qualname__, fn.__name__, closure)
        if globals_snapshot is None:
            unpickle = type(self)._unpickle_fn_from_module
            args = (fn.__globals__.get("__name__"), *args)
        else:
            unpickle = type(self)._unpickle_fn_from_snapshot
            args = (globals_snapshot, *args)
        state = (defaults, kwdefaults, attributes, doc, annotations, type_params)
        return unpickle, args, state, None, None, type(self)._apply_function_state
