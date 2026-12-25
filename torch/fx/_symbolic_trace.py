import builtins
import collections
import contextlib
import copy
import functools
import importlib
import inspect
import logging
import math
import os
import threading
import warnings
import weakref
from collections.abc import Callable, Iterable, Iterator
from itertools import chain
from types import CodeType, FunctionType, MethodType, ModuleType, TracebackType
from typing import Any, get_args, NamedTuple, overload, ParamSpec, TypeAlias, TypeVar

import torch
import torch.utils._pytree as pytree
from torch._C import ScriptObject  # type: ignore[attr-defined]
from torch._library.fake_class_registry import FakeScriptObject
from torch._library.opaque_object import is_custom_class, is_opaque_symbolic_type

from ._compatibility import compatibility
from ._lazy_graph_module import _make_graph_module
from .graph import _PyTreeCodeGen, _PyTreeInfo, Graph
from .graph_module import GraphModule
from .node import Argument, base_types, map_aggregate
from .proxy import (
    _create_arg_common,
    ParameterProxy,
    Proxy,
    Scope,
    ScopeContextManager,
    TracerBase,
)


log = logging.getLogger(__name__)

HAS_VARSTUFF = inspect.CO_VARARGS | inspect.CO_VARKEYWORDS

_F = TypeVar("_F", bound=Callable[..., Any])
_P = ParamSpec("_P")
_T = TypeVar("_T")

# These need to run in global scope to handle nested calls correctly
_orig_module_call: Callable[..., Any] = torch.nn.Module.__call__
_orig_module_getattr: Callable[..., Any] = torch.nn.Module.__getattr__

_proxyable_classes: dict[type, None] = {}

_is_fx_tracing_tls = threading.local()

_ConstantAttributeType: TypeAlias = (
    torch.Tensor | torch.ScriptObject | FakeScriptObject | pytree.TreeSpec
)

_constant_attribute_types = get_args(_ConstantAttributeType)


# We only want to print this once to avoid flooding logs
@functools.lru_cache
def is_fx_tracing_warning() -> None:
    log.warning(
        "is_fx_tracing will return true for both fx.symbolic_trace and "
        "torch.export. Please use "
        "is_fx_tracing_symbolic_tracing() for specifically fx.symbolic_trace "
        "or torch.compiler.is_compiling() for specifically torch.export/compile."
    )


def _set_is_fx_tracing(value: bool) -> None:
    _is_fx_tracing_tls.flag = value


def _get_is_fx_tracing() -> bool:
    return getattr(_is_fx_tracing_tls, "flag", False)


@contextlib.contextmanager
def _is_fx_tracing_context(value: bool) -> Iterator[None]:
    previous = _get_is_fx_tracing()
    _set_is_fx_tracing(value)
    try:
        yield
    finally:
        _set_is_fx_tracing(previous)


def is_fx_tracing() -> bool:
    is_fx_tracing_warning()
    return _get_is_fx_tracing()


def is_fx_symbolic_tracing() -> bool:
    return _get_is_fx_tracing() and not torch.compiler.is_compiling()


@compatibility(is_backward_compatible=True)
class ProxyableClassMeta(type):
    """
    ProxyableClassMeta allows you to make construction of a given Python class
    symbolically traceable. For example::

        import torch
        import torch.fx


        class TensorPair(metaclass=torch.fx.ProxyableClassMeta):
            def __init__(self, left, right):
                self.left, self.right = left, right

            def add(self, other):
                l = self.left + other.left
                r = self.right + other.right
                return TensorPair(l, r)

            def mul(self, other):
                l = self.left * other.left
                r = self.right * other.right
                return TensorPair(l, r)


        def use_tensor_pair_ctor(x: TensorPair, y: torch.Tensor):
            s = x.add(TensorPair(y, y))
            return s.mul(x)


        x = TensorPair(torch.randn(5, 3), torch.randn(5, 3))
        y = torch.randn(5, 3)
        ref_out = use_tensor_pair_ctor(x, y)

        traced = torch.fx.symbolic_trace(use_tensor_pair_ctor)
        print(traced.code)
        '''
        def forward(self, x : __main___TensorPair, y : torch.Tensor):
            tensor_pair = __main___TensorPair(y, y);  y = None
            add = x.add(tensor_pair);  tensor_pair = None
            mul = add.mul(x);  add = x = None
            return mul
        '''

    From this example, we can see that construction of a class (``TensorPair``)
    defined with ``ProxyableClassMeta`` as metaclass can be recorded in symbolic
    tracing.
    """

    def __init__(
        cls, name: str, bases: tuple[type, ...], attrs: dict[str, Any]
    ) -> None:
        _proxyable_classes.setdefault(cls)
        super().__init__(name, bases, attrs)

    def __call__(cls, *args: Any, **kwargs: Any) -> Any:
        instance = cls.__new__(cls)  # type: ignore[call-overload]

        if not is_fx_tracing():
            cls.__init__(instance, *args, **kwargs)  # type: ignore[misc]
            return instance

        found_proxies: list[Proxy] = []

        def check_proxy(a: object) -> None:
            if isinstance(a, Proxy):
                found_proxies.append(a)

        map_aggregate(args, check_proxy)
        map_aggregate(kwargs, check_proxy)

        if len(found_proxies) != 0:
            tracer = found_proxies[0].tracer
            return tracer.create_proxy("call_function", cls, args, kwargs)
        else:
            cls.__init__(instance, *args, **kwargs)  # type: ignore[misc]
            return instance


def _patch_function(fn: FunctionType, nargs: int) -> FunctionType:
    co = fn.__code__
    co_flags = co.co_flags & ~HAS_VARSTUFF
    co_args: tuple[Any, ...]
    if hasattr(co, "co_qualname"):
        # Python-3.11+ code signature
        co_args = (
            nargs,
            0,
            0,
            co.co_nlocals,
            co.co_stacksize,
            co_flags,
            co.co_code,
            co.co_consts,
            co.co_names,
            co.co_varnames,
            co.co_filename,
            co.co_name,
            co.co_qualname,  # type: ignore[attr-defined]
            co.co_firstlineno,
            co.co_linetable,
            co.co_exceptiontable,  # type: ignore[attr-defined]
            co.co_freevars,
            co.co_cellvars,
        )
    elif hasattr(co, "co_posonlyargcount"):
        co_args = (
            nargs,
            0,
            0,
            co.co_nlocals,
            co.co_stacksize,
            co_flags,
            co.co_code,
            co.co_consts,
            co.co_names,
            co.co_varnames,
            co.co_filename,
            co.co_name,
            co.co_firstlineno,
            co.co_lnotab,
            co.co_freevars,
            co.co_cellvars,
        )
    else:
        co_args = (
            nargs,
            0,
            co.co_nlocals,
            co.co_stacksize,
            co_flags,
            co.co_code,
            co.co_consts,
            co.co_names,
            co.co_varnames,
            co.co_filename,
            co.co_name,
            co.co_firstlineno,
            co.co_lnotab,
            co.co_freevars,
            co.co_cellvars,
        )
    new_code = CodeType(*co_args)  # type: ignore[arg-type]
    return FunctionType(
        new_code, fn.__globals__, fn.__name__, fn.__defaults__, fn.__closure__
    )

    # we need to insert placeholder nodes for *args and **kwargs
    # we can't call this function normally, otherwise it would try to unpack them
    # instead, let's make python think that args and kwargs are normal variables


@compatibility(is_backward_compatible=False)
class PHBase:
    """
    Object representing an input placeholder to `concrete_args`
    """

    def __repr__(self) -> str:
        return "PH"


PH = PHBase()


@compatibility(is_backward_compatible=False)
class PHWithMeta(PHBase):
    """
    Object representing an input placeholder to `concrete_args`
    """

    def __init__(self, ph_key: str | None = None) -> None:
        super().__init__()

        # Provide a key for user to identify placeholder node during analysis
        self.ph_key = ph_key


def _transfer_attrs(fr: object, to: object) -> None:
    for attr_name in dir(fr):
        attr_val = getattr(fr, attr_name)
        if (
            not callable(attr_val)
            and not attr_name.startswith("__")
            and not hasattr(to, attr_name)
        ):
            setattr(to, attr_name, attr_val)


@compatibility(is_backward_compatible=True)
class Tracer(TracerBase):
    # Reference: https://github.com/pytorch/pytorch/issues/54354
    # The first line of this docstring overrides the one Sphinx generates for the
    # documentation. We need it so that Sphinx doesn't leak `math`s path from the
    # build environment (e.g. `<module 'math' from '/leaked/path').

    """Tracer(autowrap_modules=(math,), autowrap_functions=())

    ``Tracer`` is the class that implements the symbolic tracing functionality
    of ``torch.fx.symbolic_trace``. A call to ``symbolic_trace(m)`` is equivalent
    to ``Tracer().trace(m)``.

    Tracer can be subclassed to override various behaviors of the tracing
    process. The different behaviors that can be overridden are described
    in the docstrings of the methods on this class.
    """

    #: When False (the default), a function registered with :func:`wrap` is a leaf
    #: only under the name it was registered under, in the module that registered
    #: it, with one wrapper per registration. When True, a function registered in
    #: the module that defines it is also a leaf under every other global name a
    #: scanned scope binds it to, e.g. ``from x import wrapped_fn``, and all its
    #: names share one wrapper during a trace. Set it on a subclass, an instance, or
    #: on ``torch.fx.Tracer`` itself for the whole process. A trace nested in
    #: another one keeps the names the outer one patched, whatever either value.
    wrap_aliases: bool = False

    # Not checking BC on this API because the default value for `autowrap_modules`
    # includes the local filepath to the `math` module, which would jitter
    # across machines.
    @compatibility(is_backward_compatible=True)
    def __init__(
        self,
        autowrap_modules: tuple[ModuleType, ...] = (math,),
        autowrap_functions: tuple[Callable[..., Any], ...] = (),
        param_shapes_constant: bool = False,
    ) -> None:
        # This method's signature is overridden by the first line of this class'
        # docstring. If this method's signature is modified, the signature that
        # overrides it also should be modified accordingly.

        """
        Construct a Tracer object.

        Args:

            autowrap_modules (Tuple[ModuleType, ...]): defaults to `(math, )`,
                Python modules whose functions should be wrapped automatically
                without needing to use fx.wrap(). Backward-compatibility for
                this parameter is guaranteed.

            autowrap_functions (Tuple[Callable, ...]): defaults to `()`,
                Python functions that should be wrapped automatically without
                needing to use fx.wrap(). Backward compatibility for this
                parameter is guaranteed.

            param_shapes_constant (bool): When this flag is set,  calls to shape,
                size and a few other shape like attributes of a module's parameter
                will be evaluated directly, rather than returning a new Proxy value
                for an attribute access. Backward compatibility for this parameter
                is guaranteed.
        """

        super().__init__()

        # A Tracer built inside another trace must not resolve lazy globals under it.
        current_patcher = _get_current_patcher()
        if current_patcher is not None:
            for m in autowrap_modules:
                _resolve_lazy_imports(current_patcher, m.__dict__)

        # Functions we will eagerly wrap when we see them while tracing
        # this captures both `math.sqrt()` and `from math import sqrt` automatically
        self._autowrap_function_ids: set[int] = {
            id(value)
            for name, value in chain.from_iterable(
                m.__dict__.items() for m in autowrap_modules
            )
            if not name.startswith("_") and callable(value)
        }
        self._autowrap_function_ids.update({id(f) for f in autowrap_functions})

        # Python modules to apply autowrap to at the start, in addition to
        # modules we see while tracing
        self._autowrap_search: list[ModuleType] = list(autowrap_modules)
        self.param_shapes_constant = param_shapes_constant

        self.submodule_paths: dict[torch.nn.Module, str] | None = None
        self.root_module_name: str = ""
        # Maps the containing module's name to the operator name
        self.scope = Scope("", None)
        # Records the module call stack
        self.module_stack = collections.OrderedDict()
        self.num_calls: dict[str, int] = {}
        # Mapping of node name to module scope
        self.node_name_to_scope: dict[str, tuple[str, type]] = {}

    @classmethod
    def _graph_module_deserialization_tracer(cls, root: torch.nn.Module) -> "Tracer":
        """Construct a tracer for replaying a serialized GraphModule.

        GraphModule deserialization retraces generated forward code while treating
        every submodule as a leaf. Tracers with required constructor arguments or
        tracing-only behavior can override this hook. The reconstructed graph still
        records the original tracer class.
        """
        return cls()

    _qualname_counter: dict[str, int] = collections.defaultdict(int)

    @compatibility(is_backward_compatible=True)
    def get_fresh_qualname(self, prefix: str) -> str:
        """
        Gets a fresh name for a prefix and returns it. This function ensures
        that it will not clash with an existing attribute on the graph.
        """
        # The idea here is that if the module doesn't have this prefix at all we
        # should reset the counter to start from the beginning
        # It's a ... little bit hacky (doesn't cover all cases) but the precise
        # naming of the prefixes isn't a correctness issue, just a niceness
        # issue
        qualname = f"{prefix}0"
        if not hasattr(self.root, qualname):
            self._qualname_counter[prefix] = 0
            return qualname

        i = self._qualname_counter[prefix]
        while True:
            qualname = f"{prefix}{i}"
            i += 1
            if not hasattr(self.root, qualname):
                break
        self._qualname_counter[prefix] = i

        return qualname

    @compatibility(is_backward_compatible=True)
    def create_arg(self, a: Any) -> "Argument":
        """
        A method to specify the behavior of tracing when preparing values to
        be used as arguments to nodes in the ``Graph``.

        By default, the behavior includes:

        #. Iterate through collection types (e.g. tuple, list, dict) and recursively
           call ``create_args`` on the elements.
        #. Given a Proxy object, return a reference to the underlying IR ``Node``
        #. Given a non-Proxy Tensor object, emit IR for various cases:

            * For a Parameter, emit a ``get_attr`` node referring to that Parameter
            * For a non-Parameter Tensor, store the Tensor away in a special
              attribute referring to that attribute.

        This method can be overridden to support more types.

        Args:

            a (Any): The value to be emitted as an ``Argument`` in the ``Graph``.


        Returns:

            The value ``a`` converted into the appropriate ``Argument``
        """
        # The checks below don't apply to these types; see _create_arg_common.
        handler = _create_arg_common.get(type(a))
        if handler is not None:
            return handler(self, a)

        # The base tracer is used to construct Graphs when there is no associated
        # module hierarchy, so it can never create parameter references.
        # The default tracer adds the ability to refer to parameters when
        # tracing modules.
        if isinstance(a, torch.nn.Parameter):
            for n, p in self.root.named_parameters():
                if a is p:
                    return self.create_node("get_attr", n, (), {})
            raise NameError("parameter is not a member of this module")
        elif isinstance(a, torch.Tensor):
            for n_, p_ in self.root.named_buffers():
                if a is p_:
                    return self.create_node("get_attr", n_, (), {})
        elif isinstance(a, torch.nn.Module):
            for n_, p_ in self.root.named_modules():
                if a is p_:
                    return self.create_node("get_attr", n_, (), {})
        # For NamedTuple instances that appear literally as args, we emit
        # a node to construct the NamedTuple and use that Node as the argument.
        if isinstance(a, tuple) and hasattr(a, "_fields"):
            args = tuple(self.create_arg(elem) for elem in a)
            return self.create_node("call_function", a.__class__, args, {})

        # Tensors do not have a reliable string repr() from which they can be
        # constructed (and we probably don't want to rely on that, either), so
        # for any constant Tensor values we encounter, first search for if they
        # are an attribute of some module in the module hierarchy. If so, emit
        # a get_attr to retrieve that tensor. Otherwise, we'll store away the
        # tensor value into a special attribute on the Module s.t. we can
        # retrieve it with a get_attr.
        if isinstance(a, _constant_attribute_types) or (
            is_opaque_symbolic_type(type(a))
        ):
            qualname: str | None = self.tensor_attrs.get(a)

            # Tensor was not found in the Module hierarchy, stow it away in a
            # special attribute and set the qualname to refer to that
            if not qualname:
                if isinstance(a, torch.Tensor):
                    base_name = "_tensor_constant"
                elif isinstance(a, (FakeScriptObject, ScriptObject)):
                    base_name = "_torchbind_obj"
                elif isinstance(a, pytree.TreeSpec):
                    base_name = "_tree_spec_constant"
                elif is_custom_class(type(a)):
                    base_name = "_opaque_obj"
                else:
                    raise RuntimeError(
                        f"cannot create constant arg for {a} of type {type(a)}."
                    )
                qualname = self.get_fresh_qualname(base_name)
                if not isinstance(qualname, str):
                    raise AssertionError(
                        f"Expected qualname to be str, got {type(qualname)}"
                    )
                self.tensor_attrs[a] = qualname
                setattr(self.root, qualname, a)

            return self.create_node("get_attr", qualname, (), {})

        if type(a) in _proxyable_classes:
            # This is an instance of a proxyable class for which we did not
            # witness its construction. Intern this as a constant attribute

            # TODO: binary search
            qualname = self.get_fresh_qualname(f"_{a.__class__.__name__}_constant_")
            if not isinstance(qualname, str):
                raise AssertionError(
                    f"Expected qualname to be str, got {type(qualname)}"
                )
            setattr(self.root, qualname, a)

            return self.create_node("get_attr", qualname, (), {})
        return super().create_arg(a)

    @compatibility(is_backward_compatible=True)
    def is_leaf_module(self, m: torch.nn.Module, module_qualified_name: str) -> bool:
        """
        A method to specify whether a given ``nn.Module`` is a "leaf" module.

        Leaf modules are the atomic units that appear in
        the IR, referenced by ``call_module`` calls. By default,
        Modules in the PyTorch standard library namespace (torch.nn)
        are leaf modules. All other modules are traced through and
        their constituent ops are recorded, unless specified otherwise
        via this parameter.

        Args:

            m (Module): The module being queried about
            module_qualified_name (str): The path to root of this module. For example,
                if you have a module hierarchy where submodule ``foo`` contains
                submodule ``bar``, which contains submodule ``baz``, that module will
                appear with the qualified name ``foo.bar.baz`` here.
        """
        return (
            m.__module__.startswith("torch.nn")
            or m.__module__.startswith("torch.ao.nn")
        ) and not isinstance(m, torch.nn.Sequential)

    @compatibility(is_backward_compatible=True)
    def path_of_module(self, mod: torch.nn.Module) -> str:
        """
        Helper method to find the qualified name of ``mod`` in the Module hierarchy
        of ``root``. For example, if ``root`` has a submodule named ``foo``, which has
        a submodule named ``bar``, passing ``bar`` into this function will return
        the string "foo.bar".

        Args:

            mod (str): The ``Module`` to retrieve the qualified name for.
        """
        # Prefer the O(1) algorithm
        if self.submodule_paths:
            path = self.submodule_paths.get(mod)
            if path is None:
                raise NameError("module is not installed as a submodule")
            if not isinstance(path, str):
                raise AssertionError(f"Expected path to be str, got {type(path)}")
            return path
        # O(N^2) fallback in the case that we didn't store the submodule
        # paths.
        else:
            for n, p in self.root.named_modules():
                if mod is p:
                    return n
            raise NameError("module is not installed as a submodule")

    @compatibility(is_backward_compatible=True)
    def call_module(
        self,
        m: torch.nn.Module,
        forward: Callable[..., Any],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        """
        Method that specifies the behavior of this ``Tracer`` when it encounters
        a call to an ``nn.Module`` instance.

        By default, the behavior is to check if the called module is a leaf module
        via ``is_leaf_module``. If it is, emit a ``call_module`` node referring to
        ``m`` in the ``Graph``. Otherwise, call the ``Module`` normally, tracing through
        the operations in its ``forward`` function.

        This method can be overridden to--for example--create nested traced
        GraphModules, or any other behavior you would want while tracing across
        ``Module`` boundaries.

        Args:

            m (Module): The module for which a call is being emitted
            forward (Callable): The forward() method of the ``Module`` to be invoked
            args (Tuple): args of the module callsite
            kwargs (Dict): kwargs of the module callsite

        Return:

            The return value from the Module call. In the case that a ``call_module``
            node was emitted, this is a ``Proxy`` value. Otherwise, it is whatever
            value was returned from the ``Module`` invocation.
        """
        module_qualified_name = self.path_of_module(m)
        with ScopeContextManager(
            self.scope, Scope(module_qualified_name, type(m))
        ) as _scope:
            # module_stack is an ordered dict so writing then deleting the
            # entry is equivalent to push/pop on a list
            num_calls = self.num_calls.get(module_qualified_name, 0)
            module_key = (
                f"{_scope.module_path}@{num_calls}"
                if num_calls > 0
                else _scope.module_path
            )
            self.module_stack[module_key] = (module_qualified_name, _scope.module_type)
            self.num_calls[module_qualified_name] = num_calls + 1
            if not self.is_leaf_module(m, module_qualified_name):
                ret_val = forward(*args, **kwargs)
            else:
                ret_val = self.create_proxy(
                    "call_module", module_qualified_name, args, kwargs
                )
            key, _ = self.module_stack.popitem(last=True)
            if key != module_key:
                raise AssertionError(f"Unexpected key {key}, expected {module_key}")

        return ret_val

    @compatibility(is_backward_compatible=False)
    def getattr(
        self, attr: str, attr_val: Any, parameter_proxy_cache: dict[str, Proxy]
    ) -> Any:
        """
        Method that specifies the behavior of this ``Tracer`` when we call getattr
        on a call to an ``nn.Module`` instance.

        By default, the behavior is to return a proxy value for the attribute. It
        also stores the proxy value in the ``parameter_proxy_cache``, so that future
        calls will reuse the proxy rather than creating a new one.

        This method can be overridden to --for example-- not return proxies when
        querying parameters.

        Args:

            attr (str): The name of the attribute being queried
            attr_val (Any): The value of the attribute
            parameter_proxy_cache (Dict[str, Any]): A cache of attr names to proxies

        Return:

            The return value from the getattr call.
        """

        def maybe_get_proxy_for_attr(
            attr_val: Any,
            collection_to_search: Iterable[tuple[str, Any]],
            parameter_proxy_cache: dict[str, Proxy],
        ) -> Proxy | None:
            for n, p in collection_to_search:
                if attr_val is p:
                    if n not in parameter_proxy_cache:
                        kwargs = {}
                        if (
                            "proxy_factory_fn"
                            in inspect.signature(self.create_proxy).parameters
                        ):
                            kwargs["proxy_factory_fn"] = (
                                # pyrefly: ignore [unsupported-operation]
                                None
                                if not self.param_shapes_constant
                                else lambda node: ParameterProxy(
                                    self, node, n, attr_val
                                )
                            )
                        val_proxy = self.create_proxy("get_attr", n, (), {}, **kwargs)  # type: ignore[arg-type]
                        parameter_proxy_cache[n] = val_proxy
                    return parameter_proxy_cache[n]
            return None

        if isinstance(attr_val, torch.nn.Parameter):
            maybe_parameter_proxy = maybe_get_proxy_for_attr(
                attr_val, self.root.named_parameters(), parameter_proxy_cache
            )
            if maybe_parameter_proxy is not None:
                return maybe_parameter_proxy

        if self.proxy_buffer_attributes and isinstance(attr_val, torch.Tensor):
            maybe_buffer_proxy = maybe_get_proxy_for_attr(
                attr_val, self.root.named_buffers(), parameter_proxy_cache
            )
            if maybe_buffer_proxy is not None:
                return maybe_buffer_proxy

        return attr_val

    # This method will be refactored
    @compatibility(is_backward_compatible=False)
    def create_args_for_root(
        self,
        root_fn: Callable[..., Any],
        is_module: bool,
        concrete_args: dict[str, Any] | tuple[Any, ...] | None = None,
    ) -> tuple[Any, list[Any]]:
        """
        Create ``placeholder`` nodes corresponding to the signature of the ``root``
        Module. This method introspects root's signature and emits those
        nodes accordingly, also supporting ``*args`` and ``**kwargs``.
        """
        # In some cases, a function or method has been decorated with a wrapper
        # defined via ``functools.wraps``. In this case, the outer code object
        # will likely not contain the actual parameters we care about, so unwrap
        # the function to get to the innermost callable.
        fn_for_analysis = inspect.unwrap(root_fn)
        co = fn_for_analysis.__code__
        total_args = co.co_argcount + co.co_kwonlyargcount
        orig_args = list(co.co_varnames)
        names_iter = iter(co.co_varnames)
        args: list[Any] = []
        skip_arg_idx = 0
        if is_module:
            if total_args == 0:
                raise RuntimeError(
                    "``self`` argument cannot be part of *args expansion!"
                )
            skip_arg_idx = 1
            next(names_iter)  # skip self
            args.append(self.root)

        sig = inspect.signature(fn_for_analysis)

        # This covers the very specific case where we are passing in flat
        # concrete_args as a tuple, but our traced fn takes (*args, **kwargs).
        # In this case, just take the concrete_args and pass them through.
        name_idx = 0
        if (
            isinstance(concrete_args, tuple)
            and len(concrete_args) > 0
            and (co.co_flags & HAS_VARSTUFF)
            and total_args == 1
        ):
            for concrete_arg in concrete_args:
                out = self.create_proxy("placeholder", f"input_{name_idx}", (), {})
                if isinstance(concrete_arg, PHBase):
                    if concrete_arg != PH:
                        # Transfer attrs in the case where you're using a placeholder other
                        # than the singleton PH (PH has no attributes to transfer).
                        # Proxies were created out of the placeholders.
                        # Transfer any metadata (put on the placeholders in the form of
                        # attributes set by the user) from the placeholder to the
                        # underlying nodes (the proxy is unwrapped by the user, but
                        # the metadata should hold).
                        _transfer_attrs(fr=concrete_arg, to=out.node)
                args.append(out)
                name_idx += 1
            return root_fn, args

        arg_names = [next(names_iter) for idx in range(skip_arg_idx, total_args)]
        if isinstance(concrete_args, tuple):
            if len(arg_names) != len(concrete_args):
                raise RuntimeError(
                    f"Tracing expected {len(arg_names)} arguments but got {len(concrete_args)} concrete arguments"
                )
            concrete_args = dict(zip(arg_names, concrete_args))

        def proxy_placeholder(name: str) -> Any:
            return self._proxy_placeholder(name, concrete_args, sig, fn_for_analysis)

        args.extend(proxy_placeholder(names) for names in arg_names)

        if co.co_kwonlyargcount > 0 or co.co_flags & HAS_VARSTUFF:
            # TODO: type annotations for *args and **kwargs
            if co.co_flags & inspect.CO_VARARGS:
                args.append(proxy_placeholder("*" + next(names_iter)))
            if co.co_flags & inspect.CO_VARKEYWORDS:
                args.append(proxy_placeholder("**" + next(names_iter)))
            root_fn = _patch_function(root_fn, len(args))

        flat_args, in_spec = pytree.tree_flatten(tuple(args))
        if not all(child.is_leaf() for child in in_spec.children()):
            # In the case that we have pytree-flattened inputs in
            # `concrete_args`, generate a flattening wrapper around the
            # original root function and return that.
            self.graph._codegen = _PyTreeCodeGen(  # type: ignore[has-type]
                _PyTreeInfo(orig_args[:total_args], in_spec, None)
            )

            # TODO: annotate return type. inspect.get_annotations(flatten_fn)
            # leaks the return annotation into the generated forward() code.
            def flatten_fn(  # pyrefly: ignore[unannotated-parameter, unannotated-return]
                *args: Any,
            ):
                tree_args = pytree.tree_unflatten(list(args), in_spec)
                tree_out = root_fn(*tree_args)
                out_args, out_spec = pytree.tree_flatten(tree_out)
                if not isinstance(self.graph._codegen, _PyTreeCodeGen):  # type: ignore[has-type]
                    raise AssertionError(
                        f"Expected _codegen to be _PyTreeCodeGen, got "
                        f"{type(self.graph._codegen)}"
                    )
                self.graph._codegen.pytree_info = (
                    self.graph._codegen.pytree_info._replace(out_spec=out_spec)
                )
                return out_args

            return flatten_fn, flat_args
        return root_fn, args

    @compatibility(is_backward_compatible=True)
    def trace(
        self,
        root: torch.nn.Module | Callable[..., Any],
        concrete_args: dict[str, Any] | None = None,
    ) -> Graph:
        """
        Trace ``root`` and return the corresponding FX ``Graph`` representation. ``root``
        can either be an ``nn.Module`` instance or a Python callable.

        Note that after this call, ``self.root`` may be different from the ``root`` passed
        in here. For example, when a free function is passed to ``trace()``, we will
        create an ``nn.Module`` instance to use as the root and add embedded constants
        to.


        Args:

            root (Union[Module, Callable]): Either a ``Module`` or a function to be
                traced through. Backwards-compatibility for this parameter is
                guaranteed.
            concrete_args (Optional[Dict[str, any]]): Concrete arguments that should
                not be treated as Proxies. This parameter is experimental and
                its backwards-compatibility is *NOT* guaranteed.

        Returns:

            A ``Graph`` representing the semantics of the passed-in ``root``.
        """
        old_is_fx_tracing_flag = _get_is_fx_tracing()
        _set_is_fx_tracing(True)
        try:
            if isinstance(root, torch.nn.Module):
                # do real recompilation for _LazyGraphModule before retracing since the trace
                # method can not trace the _lazy_forward method. Got error:
                #   https://gist.github.com/shunting314/75549c2e82ae07ac1139c94a3583d259
                # without this.
                from torch.fx._lazy_graph_module import _LazyGraphModule

                _LazyGraphModule.force_recompile(
                    root  # pyrefly: ignore[bad-argument-type]
                )

                self.root = root

                if not hasattr(type(root), self.traced_func_name):
                    raise AssertionError(
                        f"traced_func_name={self.traced_func_name} doesn't exist in "
                        f"{type(root).__name__}"
                    )

                fn = getattr(type(root), self.traced_func_name)
                self.root_module_name = root._get_name()
                self.submodule_paths = {mod: name for name, mod in root.named_modules()}
            else:
                self.root = torch.nn.Module()
                fn = root

            tracer_cls: type[Tracer] | None = getattr(self, "__class__", None)
            self.graph = Graph(tracer_cls=tracer_cls)
            if hasattr(fn, "__code__"):
                code = fn.__code__
                self.graph._co_fields = {
                    "co_name": code.co_name,
                    "co_filename": code.co_filename,
                    "co_firstlineno": code.co_firstlineno,
                }

            # When we encounter a Tensor value that's not a parameter, we look if it
            # is some other attribute on the model. Construct a dict mapping Tensor
            # values to the qualified name here for efficiency. This is used downstream
            # in create_arg
            self.tensor_attrs: dict[
                _ConstantAttributeType,
                str,
            ] = {}

            def collect_tensor_attrs(
                m: torch.nn.Module, prefix_atoms: list[str]
            ) -> None:
                for k, v in m.__dict__.items():
                    if isinstance(v, _constant_attribute_types):
                        self.tensor_attrs[v] = ".".join(prefix_atoms + [k])
                for k, v in m.named_children():
                    collect_tensor_attrs(v, prefix_atoms + [k])

            collect_tensor_attrs(self.root, [])

            if not isinstance(fn, FunctionType):
                raise AssertionError(f"Expected FunctionType, got {type(fn)}")

            fn_globals = fn.__globals__  # run before it gets patched
            # A deserialized GraphModule is re-traced through _CodeOnlyModule, whose
            # forward FX generated, whichever loader compiled it (torch.package's too).
            from .graph_module import _CodeOnlyModule

            fn_is_generated = isinstance(root, _CodeOnlyModule) or _is_generated_code(
                fn
            )
            fn, args = self.create_args_for_root(
                fn, isinstance(root, torch.nn.Module), concrete_args
            )

            parameter_proxy_cache: dict[
                str, Proxy
            ] = {}  # Reduce number of get_attr calls

            # Method dispatch on parameters is not recorded unless it's directly used.
            # Thus, we need to insert a proxy when __getattr__ requests a parameter.
            @functools.wraps(_orig_module_getattr)
            def module_getattr_wrapper(mod: torch.nn.Module, attr: str) -> Any:
                attr_val = _orig_module_getattr(mod, attr)
                return self.getattr(attr, attr_val, parameter_proxy_cache)

            @functools.wraps(_orig_module_call)
            def module_call_wrapper(
                mod: torch.nn.Module, *args: Any, **kwargs: Any
            ) -> Any:
                def forward(*args: Any, **kwargs: Any) -> Any:
                    return _orig_module_call(mod, *args, **kwargs)

                mod_forward = getattr(mod, "forward", mod)
                _autowrap_check(
                    patcher,  # type: ignore[has-type]
                    getattr(mod_forward, "__globals__", {}),
                    self._autowrap_function_ids,
                    scan_importable=not _is_generated_code(mod_forward),
                )
                return self.call_module(mod, forward, args, kwargs)

            with _new_patcher() as patcher:
                # Resolve fn's lazy globals before patching, so a torch.fx.wrap their
                # module bodies call applies to this trace.
                _resolve_lazy_imports(patcher, fn_globals)
                # allow duplicate patches to support the case of nested calls
                patcher.patch_method(
                    torch.nn.Module,
                    "__getattr__",
                    module_getattr_wrapper,
                    deduplicate=False,
                )
                patcher.patch_method(
                    torch.nn.Module,
                    "__call__",
                    module_call_wrapper,
                    deduplicate=False,
                )
                _patch_wrapped_functions(patcher, aliases=self.wrap_aliases)
                _autowrap_check(
                    patcher,
                    fn_globals,
                    self._autowrap_function_ids,
                    scan_importable=not fn_is_generated,
                )
                for module in self._autowrap_search:
                    _autowrap_check(
                        patcher, module.__dict__, self._autowrap_function_ids
                    )
                ann = inspect.get_annotations(inspect.unwrap(fn))
                self.create_node(
                    "output",
                    "output",
                    (self.create_arg(fn(*args)),),
                    {},
                    type_expr=ann.get("return", None),
                )

            self.submodule_paths = None
        except RuntimeError as e:
            if e.args and isinstance(e.args[0], str) and "data-dependent" in e.args[0]:
                partial_fx_graph = self.graph.python_code(
                    root_module="self",
                    verbose=True,
                ).src
                e.partial_fx_graph = partial_fx_graph  # type: ignore[attr-defined]
                raise

            raise
        finally:
            _set_is_fx_tracing(old_is_fx_tracing_flag)
        return self.graph

    def __deepcopy__(self, memo: dict[int, Any]) -> "Tracer":
        # _autowrap_search contains modules, which cannot be deepcopied.
        new_tracer = Tracer.__new__(Tracer)

        for k, v in self.__dict__.items():
            if k == "_autowrap_search":
                new_obj = copy.copy(v)
            else:
                new_obj = copy.deepcopy(v, memo)

            new_tracer.__dict__[k] = new_obj

        return new_tracer

    def _proxy_placeholder(
        self,
        name: str,
        concrete_args: dict[str, Any] | None,
        sig: inspect.Signature,
        fn_for_analysis: Callable[..., Any],
    ) -> Any:
        if concrete_args is not None and name in concrete_args:
            cnt = 0

            def replace_ph(x: object) -> object:
                nonlocal cnt
                cnt += 1
                param = sig.parameters[name]
                default: tuple[Any, ...] = (
                    () if param.default is inspect.Parameter.empty else (param.default,)
                )
                out = self.create_proxy(
                    "placeholder", f"{name}_{str(cnt)}", default, {}
                )
                if isinstance(x, PHBase):
                    if x != PH:
                        # Transfer attrs in the case where you're using a placeholder other
                        # than the singleton PH (PH has no attributes to transfer).
                        # Proxies were created out of the placeholders.
                        # Transfer any metadata (put on the placeholders in the form of
                        # attributes set by the user) from the placeholder to the
                        # underlying nodes (the proxy is unwrapped by the user, but
                        # the metadata should hold).
                        _transfer_attrs(fr=x, to=out.node)

                    return out
                # Union[int, bool] == bool in Python <= 3.6
                if (
                    type(x) is bool
                    or type(x) in base_types
                    and type(x) is not torch.Tensor
                ):
                    torch._assert(
                        out == x,
                        f"{name} has been specialized to have value {x} but got another value",
                    )
                elif x is None:
                    args = (
                        out,
                        f"{name} has been specialized to have value None but got another value",
                    )
                    self.create_proxy("call_function", _assert_is_none, args, {})
                else:
                    warnings.warn(
                        f"Was not able to add assertion to guarantee correct input {name} to "
                        f"specialized function. It is up to the user to make sure that your inputs match the "
                        f"inputs you specialized the function with."
                    )

                return x

            return pytree.tree_map(replace_ph, concrete_args[name])
        if name[0] == "*":
            default: tuple[Any, ...] = ()
        else:
            param = sig.parameters[name]
            default = (  # type: ignore[assignment]
                () if param.default is inspect.Parameter.empty else (param.default,)
            )
        return self.create_proxy(
            "placeholder",
            name,
            default,
            {},
            type_expr=fn_for_analysis.__annotations__.get(name, None),
        )


# Dictionary of (id(globals dict), function name) => globals_dict to patch for
# the purposes of the wrap() API.
# We key by the globals dict id and function name to ensure we're wrapping a given
# function only once.
_wrapped_fns_to_patch: dict[tuple[int, str], dict[str, Any]] = {}
# The thread that registered each _wrapped_fns_to_patch entry.
_wrapped_fn_threads: dict[tuple[int, str], int] = {}

# List of methods on classes to wrap (class type, function name)
# this currently only works for Tensor.* methods that aren't traced properly
_wrapped_methods_to_patch: list[tuple[type, str]] = []

if os.environ.get("FX_PATCH_GETITEM") == "1":
    # This change is needed to trace models like PositionalEmbedding from BERT:
    # https://github.com/pytorch/benchmark/blob/master/torchbenchmark/models/BERT_pytorch/bert_pytorch/model/embedding/position.py
    # but causes issues in quantization documented here:
    # https://github.com/pytorch/pytorch/issues/50710
    # once that is fixed we can make this the default behavior.
    _wrapped_methods_to_patch.append((torch.Tensor, "__getitem__"))


def _find_proxy(*objects_to_search: object) -> Proxy | None:
    """
    Recursively search a data structure for a Proxy() and return it,
    return None if not found.
    """
    proxy = None

    def find_proxy(x: object) -> None:
        nonlocal proxy
        if isinstance(x, Proxy):
            proxy = x

    # pyrefly: ignore[bad-specialization]
    map_aggregate(objects_to_search, find_proxy)
    return proxy


def _create_wrapped_func(orig_fn: Callable[_P, _T]) -> Callable[_P, _T]:
    def wrapped(*args: _P.args, **kwargs: _P.kwargs) -> Any:
        """
        Given a closed-over ``orig_function`` to invoke, search the args and kwargs for
        a Proxy object. If there is one, emit a ``call_function`` node to preserve the
        call to this leaf function directly. Otherwise, just return the results of
        this function call, as this function is not being traced.
        """
        proxy = _find_proxy(args, kwargs)
        if proxy is not None:
            return_proxy = proxy.tracer.create_proxy(
                "call_function", orig_fn, args, kwargs
            )
            return_proxy.node.meta["is_wrapped"] = True
            return return_proxy
        return orig_fn(*args, **kwargs)

    # orig_fn may be None (e.g. a wrapped optional import). wraps(None)
    # raises on some Python versions, so only copy attributes when safe.
    if orig_fn is not None:
        try:
            wrapped = functools.wraps(orig_fn)(wrapped)
        except (AttributeError, TypeError):
            pass
    # Scripting a caller of a patched global, e.g. on another thread mid-trace,
    # compiles orig_fn rather than this wrapper, whose globals are this module's.
    if isinstance(orig_fn, FunctionType):
        wrapped.__prepare_scriptable__ = lambda: orig_fn  # type: ignore[attr-defined]
    return wrapped


def _create_wrapped_method(cls: type, name: str) -> Callable[..., Any]:
    orig_fn = _original_if_trampoline(getattr(cls, name))

    @functools.wraps(orig_fn)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        """
        Search the args and kwargs for a Proxy object. If there is one,
        emit a ``call_method`` node to preserve the call to this method
        directly. Otherwise, just return the results of this function
        call, as this function is not being traced.
        """
        proxy = _find_proxy(args, kwargs)
        if proxy is not None:
            return proxy.tracer.create_proxy("call_method", name, args, kwargs)
        return orig_fn(*args, **kwargs)

    return wrapped


# Marks a slot that held no value before it was patched.
_MISSING = object()


class _SlotState:
    """Shared state for one patched slot: the original value, the trampoline
    installed in the slot, and how many patches currently use it."""

    __slots__ = ("original", "trampoline", "users", "owner", "name")

    def __init__(
        self,
        original: Any,
        trampoline: Callable[..., Any],
        users: int,
        owner: Any,
        name: str,
    ) -> None:
        self.original = original
        self.trampoline = trampoline
        self.users = users
        self.owner = owner
        self.name = name


# Shared across threads: only the original and a user count (plus the
# trampoline, so we can restore the slot only if it still holds it).
_slot_states: dict[tuple[int, str], _SlotState] = {}
_slot_states_lock = threading.Lock()

# Per-thread stacks of (patch, new_fn), oldest first. The trampoline
# dispatches to the newest entry for the calling thread, if any.
_thread_patches_tls = threading.local()

# Identity of live trampolines. Tags on the function object can be copied by
# functools.update_wrapper (it merges __dict__), so unwrap must key off this.
_known_trampolines: weakref.WeakSet[Callable[..., Any]] = weakref.WeakSet()


def _thread_patches() -> dict[
    tuple[int, str], list[tuple["_PatchedFn", Callable[..., Any]]]
]:
    patches = getattr(_thread_patches_tls, "patches", None)
    if patches is None:
        new_patches: dict[
            tuple[int, str], list[tuple[_PatchedFn, Callable[..., Any]]]
        ] = {}
        _thread_patches_tls.patches = new_patches
        return new_patches
    return patches


def _callable_fallback(original: Any, name: str) -> Any:
    """The value a trampoline should use when this thread has no patch.

    Only ``_MISSING`` means the slot was unset (e.g. ``torch.fx.wrap("len")``).
    A stored ``None`` is a real global value and must not be replaced by a
    builtin of the same name.
    """
    if original is not _MISSING:
        return original
    return getattr(builtins, name, _MISSING)


def _make_trampoline(original: Any, key: tuple[int, str]) -> Callable[..., Any]:
    fallback = _callable_fallback(original, key[1])

    def trampoline(*args: Any, **kwargs: Any) -> Any:
        # Read TLS directly so an eager thread does not allocate a patch dict.
        # wrap_aliases may install the same trampoline under several slot keys so
        # those names stay identical (a is b); check every key it was bound to.
        patches = getattr(_thread_patches_tls, "patches", None)
        fn = None
        if patches is not None:
            for k in trampoline._fx_patch_keys:  # type: ignore[attr-defined]
                stack = patches.get(k)
                if stack:
                    fn = stack[-1][1]
                    break
        if fn is not None:
            return fn(*args, **kwargs)
        if fallback is _MISSING or not callable(fallback):
            raise TypeError(f"{key[1]} is not callable")
        return fallback(*args, **kwargs)

    # Self-describing tags: later unwrap must not consult _slot_states, or a
    # revert that drops the registry entry can make a peer wrap the trampoline
    # itself and recurse.
    trampoline._fx_is_trampoline = True  # type: ignore[attr-defined]
    trampoline._fx_original = original  # type: ignore[attr-defined]
    trampoline._fx_patch_key = key  # type: ignore[attr-defined]
    # Mutable list so wrap_aliases can bind this trampoline to more slot keys.
    trampoline._fx_patch_keys = [key]  # type: ignore[attr-defined]
    _known_trampolines.add(trampoline)
    if fallback is not _MISSING and fallback is not None:
        trampoline.__wrapped__ = fallback  # type: ignore[attr-defined]
        prepare = getattr(fallback, "__prepare_scriptable__", None)
        if callable(prepare):
            trampoline.__prepare_scriptable__ = prepare  # type: ignore[attr-defined]
        else:

            def __prepare_scriptable__() -> Any:
                return fallback

            trampoline.__prepare_scriptable__ = (  # type: ignore[attr-defined]
                __prepare_scriptable__
            )
        for attr in ("__name__", "__qualname__", "__doc__", "__module__"):
            value = getattr(fallback, attr, None)
            if value is not None:
                try:
                    setattr(trampoline, attr, value)
                except (AttributeError, TypeError):
                    pass
    return trampoline


def _unwrap_fx_trampoline(fn: Any) -> Any:
    """Return the original callable if ``fn`` is an FX patch trampoline.

    Only one trampoline hop is removed. Arbitrary ``__wrapped__`` chains
    (``torch.no_grad``, ``@functools.wraps``, ``torch.compiler.disable``)
    are left alone so Dynamo identity checks do not treat them as unpatched.
    """
    # Only bound methods have a safe ``__func__``. getattr(fn, "__func__")
    # on an arbitrary global can run custom ``__getattr__`` (for example
    # ``torch.ops`` permanently creating ``torch.ops.__func__``).
    raw = fn.__func__ if isinstance(fn, MethodType) else fn
    # Check identity, not just the copied _fx_is_trampoline tag.
    # WeakSet.__contains__ returns False for values that cannot be
    # weakly referenced. TypeError comes from unhashable (but
    # weakref-able) values such as ModuleSpec.
    try:
        is_trampoline = raw in _known_trampolines
    except TypeError:
        is_trampoline = False
    if not is_trampoline:
        return fn
    original = getattr(raw, "_fx_original", _MISSING)
    # Use the slot name stored on the trampoline, not the copied
    # ``__name__`` (builtins such as ``exit`` have no ``__name__``).
    key = getattr(raw, "_fx_patch_key", None)
    name = key[1] if isinstance(key, tuple) and len(key) > 1 else ""
    return _callable_fallback(original, name)


def _original_if_trampoline(current: Any, name: str = "") -> Any:
    """If ``current`` is a trampoline, return the original it stands in for.

    Resolution uses the trampoline's own tags, not ``_slot_states``, so it
    stays correct after the last user has been reverted. ``name`` is only
    used when ``current`` is ``_MISSING`` (the slot has no value yet).
    """
    if current is _MISSING:
        return _callable_fallback(_MISSING, name)
    return _unwrap_fx_trampoline(current)


def _thread_has_patch(owner: Any, name: str) -> bool:
    """Whether the calling thread currently has a patch on this slot."""
    patches = getattr(_thread_patches_tls, "patches", None)
    return bool(patches and patches.get((id(owner), name)))


def _restore_all_slot_states() -> None:
    """Restore every slot that still holds its trampoline, then clear state.

    Test cleanup: a failed case must not leak a trampoline into later tests.
    """
    with _slot_states_lock:
        states = list(_slot_states.values())
        _slot_states.clear()
    for state in states:
        owner, name, original, trampoline = (
            state.owner,
            state.name,
            state.original,
            state.trampoline,
        )
        current = (
            owner.get(name, _MISSING)
            if isinstance(owner, dict)
            else getattr(owner, name, _MISSING)
        )
        if current is not trampoline:
            continue
        if isinstance(owner, dict):
            if original is _MISSING:
                owner.pop(name, None)
            else:
                owner[name] = original
        elif original is _MISSING:
            if name in vars(owner):
                delattr(owner, name)
        else:
            setattr(owner, name, original)


class _PatchedFn(NamedTuple):
    """
    One replacement of ``frame_dict[fn_name]`` (or ``frame_dict.fn_name``) by
    ``new_fn``.

    The first patch on a slot installs a trampoline that dispatches to the
    calling thread's newest patch (or the original if that thread has none).
    Shared state is only the original value and a count of active users;
    ``patch()`` and ``revert()`` must be called in pairs, and reverting a
    patch that is not applied is a no-op. Subclasses only implement
    ``_read``/``_write`` and must not override ``patch``/``revert``.
    ``orig_fn`` is informational: the value restored once the user count
    reaches zero (and the slot still holds the trampoline) is the one read
    from the slot, under the lock, when its first patch was applied.
    """

    frame_dict: Any  # dict[str, Any] for SetItem/Del, type for SetAttr
    fn_name: str
    orig_fn: Callable[..., Any] | None
    new_fn: Callable[..., Any]

    def _key(self) -> tuple[int, str]:
        return (id(self.frame_dict), self.fn_name)

    def _read(self) -> Any:
        """Return the slot's current value, or ``_MISSING`` if it is unset."""
        raise NotImplementedError

    def _write(self, value: Any) -> None:
        """Set the slot to ``value``; ``_MISSING`` unsets it."""
        raise NotImplementedError

    def patch(self) -> None:
        key = self._key()
        stack = _thread_patches().setdefault(key, [])
        if any(patch is self for patch, _ in stack):
            return
        # wrap_aliases may ask us to reuse another slot's trampoline so the
        # aliased names stay identical during the trace (a is b).
        shared = getattr(self.new_fn, "_fx_shared_trampoline", None)
        with _slot_states_lock:
            state = _slot_states.get(key)
            if state is None:
                original = self._read()
                if shared is not None:
                    trampoline = shared
                    keys = getattr(trampoline, "_fx_patch_keys", None)
                    if keys is not None and key not in keys:
                        keys.append(key)
                else:
                    trampoline = _make_trampoline(original, key)
                # Write the trampoline before recording the state so a
                # failed write cannot leave a state with users > 0 whose
                # slot was never patched.
                self._write(trampoline)
                state = _slot_states[key] = _SlotState(
                    original, trampoline, 0, self.frame_dict, self.fn_name
                )
            state.users += 1
        stack.append((self, self.new_fn))

    def revert(self) -> None:
        # Drop this patch from the calling thread's stack, then decrement
        # the shared user count. When the count reaches zero, restore the
        # original only if the slot still holds the trampoline.
        key = self._key()
        stack = _thread_patches().get(key)
        if not stack:
            return
        for i, (patch, _) in enumerate(stack):
            if patch is self:
                del stack[i]
                break
        else:
            return  # not applied
        if not stack:
            del _thread_patches()[key]
        with _slot_states_lock:
            state = _slot_states.get(key)
            if state is None:
                return
            state.users -= 1
            if state.users <= 0:
                del _slot_states[key]
                if self._read() is state.trampoline:
                    self._write(state.original)

    def suspend(self) -> None:
        """Hide this patch from the calling thread without touching shared state."""
        key = self._key()
        stack = _thread_patches().get(key)
        if not stack:
            return
        new_stack = [(patch, fn) for patch, fn in stack if patch is not self]
        if new_stack:
            _thread_patches()[key] = new_stack
        elif key in _thread_patches():
            del _thread_patches()[key]

    def resume(self) -> None:
        """Re-expose this patch on the calling thread; no shared-state writes."""
        key = self._key()
        stack = _thread_patches().setdefault(key, [])
        if any(patch is self for patch, _ in stack):
            return
        stack.append((self, self.new_fn))


class _PatchedFnSetItem(_PatchedFn):
    def _read(self) -> Any:
        return self.frame_dict.get(self.fn_name, _MISSING)

    def _write(self, value: Any) -> None:
        if value is _MISSING:
            self.frame_dict.pop(self.fn_name, None)
        else:
            self.frame_dict[self.fn_name] = value


class _PatchedFnDel(_PatchedFnSetItem):
    # Shadows a builtin with a new global; restoring removes the global again.
    pass


class _PatchedFnSetAttr(_PatchedFn):
    def _read(self) -> Any:
        return getattr(self.frame_dict, self.fn_name, _MISSING)

    def _write(self, value: Any) -> None:
        if value is _MISSING:
            if self.fn_name in vars(self.frame_dict):
                delattr(self.frame_dict, self.fn_name)
        else:
            setattr(self.frame_dict, self.fn_name, value)


class _Patcher:
    def __init__(self, outer: "_Patcher | None" = None) -> None:
        super().__init__()
        self.patches_made: list[_PatchedFn] = []
        self.visited: set[int] = set()
        # wrap_aliases only: id of each function torch.fx.wrap registered => its
        # wrapper in this trace. _patch_wrapped_functions binds it to the registered
        # names it patches; _autowrap_check, for ids in importable_fn_ids, to the
        # other names it patches.
        self.wrapped_fns: dict[int, Callable[..., Any]] = {}
        # ids of those registered in the module that defines them; _autowrap_check
        # also wraps their other names (aliases, from-imports).
        self.importable_fn_ids: set[int] = set()
        # wrap_aliases only: id(defined_fn) => the trampoline first installed for
        # that function in this trace. Later alias slots reuse it so a is b.
        self._shared_trampolines: dict[int, Callable[..., Any]] = {}
        # The patcher of the trace this one is nested in, if any.
        self.outer = outer
        # Open _maybe_revert_all_patches windows; only the outermost one suspends.
        self.revert_depth = 0

    def _already_patched_on_thread(self, key: tuple[int, str]) -> bool:
        stack = _thread_patches().get(key)
        return bool(stack) and any(
            getattr(fn, "_fx_already_patched", False) for _, fn in stack
        )

    def patch(
        self,
        frame_dict: dict[str, Any],
        name: str,
        new_fn: Callable[..., Any],
        deduplicate: bool = True,
    ) -> None:
        """
        Replace frame_dict[name] with new_fn until we exit the context manager.
        """
        key = (id(frame_dict), name)
        new_fn._fx_already_patched = deduplicate  # type: ignore[attr-defined]
        if deduplicate and self._already_patched_on_thread(key):
            return  # already patched on this thread
        current = frame_dict.get(name, _MISSING)
        if current is _MISSING and hasattr(builtins, name):
            p = _PatchedFnDel(frame_dict, name, None, new_fn)
        elif current is _MISSING:
            raise KeyError(name)
        else:
            p = _PatchedFnSetItem(frame_dict, name, current, new_fn)
        self.patches_made.append(p)
        p.patch()

    def patch_method(
        self, cls: type, name: str, new_fn: Callable[..., Any], deduplicate: bool = True
    ) -> None:
        """
        Replace object_or_dict.name with new_fn until we exit the context manager.
        """
        key = (id(cls), name)
        new_fn._fx_already_patched = deduplicate  # type: ignore[attr-defined]
        if deduplicate and self._already_patched_on_thread(key):
            return  # already patched on this thread
        orig_fn = getattr(cls, name)
        p = _PatchedFnSetAttr(cls, name, orig_fn, new_fn)
        self.patches_made.append(p)
        p.patch()

    def patch_shared(
        self,
        frame_dict: dict[str, Any],
        name: str,
        new_fn: Callable[..., Any],
        share_key: int,
    ) -> None:
        """Like patch(), but alias slots for share_key share one trampoline.

        wrap_aliases needs the leafed names to stay identical (a is b)
        during the trace. Each slot still gets a per-thread stack entry for
        new_fn; only the object written into the globals is shared.
        """
        shared = self._shared_trampolines.get(share_key)
        if shared is not None:
            try:
                new_fn._fx_shared_trampoline = shared  # type: ignore[attr-defined]
                self.patch(frame_dict, name, new_fn)
            finally:
                if hasattr(new_fn, "_fx_shared_trampoline"):
                    delattr(new_fn, "_fx_shared_trampoline")
        else:
            self.patch(frame_dict, name, new_fn)
            # Whatever trampoline ended up in the slot (ours or one already
            # installed by a concurrent trace) becomes the shared identity.
            self._shared_trampolines[share_key] = frame_dict[name]

    def visit_once(self, thing: object) -> bool:
        """Return True on the first call to with thing, otherwise false"""
        idx = id(thing)
        if idx in self.visited:
            return False
        self.visited.add(idx)
        return True

    def revert_all_patches(self) -> list[_PatchedFn]:
        """
        Remove all the stored patches. It doesn't modify patches_made.
        """
        for patch in self.patches_made:
            patch.revert()
        return self.patches_made

    def suspend_all_patches(self) -> list[_PatchedFn]:
        """Hide this patcher's patches from the calling thread only."""
        for patch in self.patches_made:
            patch.suspend()
        return self.patches_made

    def resume_all_patches(self) -> list[_PatchedFn]:
        """Restore this patcher's patches on the calling thread only."""
        for patch in self.patches_made:
            patch.resume()
        return self.patches_made

    def __enter__(self) -> "_Patcher":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """
        Undo all the changes made via self.patch() and self.patch_method()
        """
        # Reverse order so a slot patched more than once by this patcher
        # unwinds its per-thread stack from the newest patch back.
        while self.patches_made:
            self.patches_made.pop().revert()
        self.visited.clear()
        self.wrapped_fns.clear()
        self.importable_fn_ids.clear()
        self._shared_trampolines.clear()


# The innermost active patcher, per thread: traces running in different threads
# must not see (or reset) each other's patcher.
_current_patcher_tls = threading.local()


def _get_current_patcher() -> _Patcher | None:
    return getattr(_current_patcher_tls, "patcher", None)


@contextlib.contextmanager
def _new_patcher() -> Iterator[_Patcher]:
    prior_patcher = _get_current_patcher()
    patcher = _Patcher(outer=prior_patcher)
    _current_patcher_tls.patcher = patcher
    try:
        yield patcher
    finally:
        # Clear all the patches made by when using current patcher.
        patcher.revert_all_patches()
        _current_patcher_tls.patcher = prior_patcher


@contextlib.contextmanager
def _maybe_revert_all_patches(patcher: _Patcher | None = None) -> Iterator[None]:
    current_patcher = _get_current_patcher() if patcher is None else patcher
    # A nested window, e.g. Dynamo compiling from a lazy import FX resolves, finds
    # the patches already suspended and leaves resuming them to the outer one.
    if current_patcher is not None and current_patcher.revert_depth > 0:
        current_patcher.revert_depth += 1
        try:
            yield
        finally:
            current_patcher.revert_depth -= 1
        return
    patches_made = None
    patches_removed = None
    try:
        if current_patcher is not None:
            current_patcher.revert_depth += 1
            # Thread-local suspend only: the trampoline stays in the slot
            # and the user count is unchanged, so other threads are unaffected.
            patches_removed = current_patcher.suspend_all_patches()
        yield
    finally:
        if current_patcher is not None:
            current_patcher.revert_depth -= 1
            patches_made = current_patcher.resume_all_patches()
        if patches_made != patches_removed:
            raise AssertionError(
                "The current patcher was changed during a revert_all_patches"
            )


def _resolve_lazy_imports(
    patcher: _Patcher, frame_dict: dict[str, Any], names: Iterable[str] | None = None
) -> None:
    """Resolve the unresolved lazy imports among ``names`` (default: every global of
    ``frame_dict``) with the patches of ``patcher``, and of every trace it is nested
    in, reverted.

    Reading an unresolved lazy import runs its module body with this thread's
    patches suspended and FX's tracing flag cleared. Shared slots still hold
    their trampolines (other threads keep seeing them; a *call* through a
    trampoline uses the original while this thread has no patch). A resolve that
    reads such a slot would otherwise permanently bind the trampoline into
    ``frame_dict``; after each name resolves we replace a trampoline binding
    with the original so the importer matches a fully reverted patch window.
    This covers only the scopes FX scans (the traced function's globals, the
    autowrap modules, the wrapped names and each called submodule's
    ``forward.__globals__``); a lazy global read by any other code during the
    trace still resolves under FX's patches.
    ``importlib.is_lazy_import`` exists only on PEP 690-style lazy-import runtimes
    (e.g. Cinder).
    """
    is_lazy_import = getattr(importlib, "is_lazy_import", None)
    if is_lazy_import is None:
        return
    lazy_names = [
        name
        for name in (frame_dict if names is None else names)
        if name in frame_dict and is_lazy_import(frame_dict, name)
    ]
    if not lazy_names:
        return
    with contextlib.ExitStack() as stack:
        stack.enter_context(_is_fx_tracing_context(False))
        # Innermost first so an inner trace's patches are suspended last and
        # resumed first, leaving its wrappers as this thread's newest patches
        # once the window closes. A patcher already suspended (Dynamo compiling
        # inside the trace) is left as it is.
        current: _Patcher | None = patcher
        while current is not None:
            stack.enter_context(_maybe_revert_all_patches(current))
            current = current.outer
        for name in lazy_names:
            value = frame_dict[name]
            # Suspend leaves trampolines in other modules' slots; do not let a
            # from-import capture one as the importer's permanent binding.
            unwrapped = _unwrap_fx_trampoline(value)
            if unwrapped is not value:
                frame_dict[name] = unwrapped


def _is_defined_in(fn: Callable[..., Any], frame_dict: dict[str, Any]) -> bool:
    """Whether ``fn``, or a function on its ``__wrapped__`` chain (decorators using
    ``functools.wraps``), was defined in the module whose globals are ``frame_dict``."""

    def defined_here(f: Callable[..., Any]) -> bool:
        return getattr(f, "__globals__", None) is frame_dict

    try:
        return defined_here(inspect.unwrap(fn, stop=defined_here))
    except ValueError:  # a __wrapped__ cycle, or a chain past the recursion limit
        return False


def _patch_wrapped_functions(patcher: _Patcher, *, aliases: bool | None = None) -> None:
    """
    Go through ``_wrapped_fns_to_patch`` and, for each frame object, wrap
    the listed global functions in the `_create_wrapped_func` wrapper.
    If ``aliases`` (default: ``Tracer.wrap_aliases``), also record the functions
    registered in the module that defines them, so that ``_autowrap_check`` wraps
    their other names too. The default reads the class attribute on ``Tracer``
    itself, so an override of ``Tracer.trace`` that calls this helper must pass
    ``aliases=self.wrap_aliases`` to honour a value set on its subclass or instance.
    """
    if aliases is None:
        aliases = Tracer.wrap_aliases
    this_thread = threading.get_ident()
    patched: set[tuple[int, str]] = set()
    pending = list(_wrapped_fns_to_patch)
    while pending:
        for key in pending:
            patched.add(key)
            frame_dict = _wrapped_fns_to_patch[key]
            name = key[1]
            _resolve_lazy_imports(patcher, frame_dict, (name,))
            # Read through a trampoline so we wrap the original, not the trampoline.
            if name in frame_dict:
                orig_fn = _original_if_trampoline(frame_dict[name], name)
            elif hasattr(builtins, name):
                orig_fn = getattr(builtins, name)
            else:
                # Its module body has not defined it yet, e.g. one another thread is
                # running.
                continue
            if not aliases:  # one wrapper per registration
                patcher.patch(frame_dict, name, _create_wrapped_func(orig_fn))
                continue
            defined_fn = orig_fn
            if getattr(defined_fn, "_fx_already_patched", False):
                # A nested trace finds the enclosing trace's wrapper here. The default
                # covers a MagicMock, which answers _fx_already_patched but raises
                # AttributeError for the dunder __wrapped__.
                defined_fn = getattr(defined_fn, "__wrapped__", defined_fn)
            # One wrapper per function, whichever names and modules register it.
            # Store the wrapper itself (not the trampoline in the slot) so alias
            # slots can share it; patch_shared keeps one trampoline for a is b.
            wrapper = patcher.wrapped_fns.get(id(defined_fn))
            if wrapper is None:
                wrapper = _create_wrapped_func(orig_fn)
            patcher.patch_shared(frame_dict, name, wrapper, id(defined_fn))
            patcher.wrapped_fns.setdefault(id(defined_fn), wrapper)
            if _is_defined_in(defined_fn, frame_dict):
                patcher.importable_fn_ids.add(id(defined_fn))
        # A module body _resolve_lazy_imports ran may have registered more wraps.
        # Another thread's body may still be running, e.g. about to script a caller
        # of the name it just registered, so leave its registrations alone.
        pending = [
            k
            for k in list(_wrapped_fns_to_patch)
            if k not in patched and _wrapped_fn_threads.get(k) == this_thread
        ]

    for cls, name in _wrapped_methods_to_patch:
        patcher.patch_method(cls, name, _create_wrapped_method(cls, name))


def _is_generated_code(fn: object) -> bool:
    """Whether ``fn`` was compiled from source FX's loader holds: a GraphModule's
    ``forward``, as ``recompile`` or a pickle load builds it. Its globals bind each
    call_function target under a global name, and codegen already re-registers with
    :func:`wrap` the names of nodes a trace leafed, so the scan for other names of
    wrapped functions skips those globals: a re-trace leafs what the first trace
    leafed, as before. Ordinary code that shares those globals is scanned as the
    first visitor of the dict decides."""
    from .graph_module import _loader

    filename = getattr(getattr(fn, "__code__", None), "co_filename", None)
    return filename is not None and filename in _loader.eval_cache


def _autowrap_check(
    patcher: _Patcher,
    frame_dict: dict[str, Any],
    function_ids: set[int],
    *,
    scan_importable: bool = True,
) -> None:
    """
    Some methods, like `math.sqrt` are common enough we want to automatically wrap them as we see them.
    This method searches a scope for them and patches them if found, along with any
    other name bound to a function in ``patcher.importable_fn_ids`` (e.g.
    ``from x import wrapped_fn``) unless ``scan_importable`` is False.
    """
    if patcher.visit_once(frame_dict):
        _resolve_lazy_imports(patcher, frame_dict)
        for name, value in list(frame_dict.items()):
            if not callable(value):
                continue
            # Unwrap after the callable filter so arbitrary globals (e.g. torch.ops)
            # are never probed for a ``__func__`` attribute; also so importable
            # / function_ids checks key off the original, not a trampoline.
            unwrapped = _unwrap_fx_trampoline(value)
            if scan_importable and id(unwrapped) in patcher.importable_fn_ids:
                patcher.patch_shared(
                    frame_dict,
                    name,
                    patcher.wrapped_fns[id(unwrapped)],
                    id(unwrapped),
                )
            elif not name.startswith("_") and id(unwrapped) in function_ids:
                patcher.patch(frame_dict, name, _create_wrapped_func(unwrapped))


@overload
def wrap(fn_or_name: _F) -> _F: ...
@overload
def wrap(fn_or_name: str) -> str: ...
@compatibility(is_backward_compatible=True)
def wrap(fn_or_name: str | Callable[..., Any]) -> str | Callable[..., Any]:
    """
    This function can be called at module-level scope to register fn_or_name as a "leaf function".
    A "leaf function" will be preserved as a CallFunction node in the FX trace instead of being
    traced through::

        # foo/bar/baz.py
        def my_custom_function(x, y):
            return x * x + y * y


        torch.fx.wrap("my_custom_function")


        def fn_to_be_traced(x, y):
            # When symbolic tracing, the below call to my_custom_function will be inserted into
            # the graph rather than tracing it.
            return my_custom_function(x, y)

    This function can also equivalently be used as a decorator::

        # foo/bar/baz.py
        @torch.fx.wrap
        def my_custom_function(x, y):
            return x * x + y * y

    A wrapped function can be thought of a "leaf function", analogous to the concept of
    "leaf modules", that is, they are functions that are left as calls in the FX trace
    rather than traced through.

    The function is a leaf only under the name it was registered under, in the
    module that registered it: by default, another module's
    ``from foo.bar.baz import my_custom_function`` binding is traced through. To
    also leaf it under its other names, set :attr:`Tracer.wrap_aliases` to True on a
    ``Tracer`` subclass or instance, or on ``torch.fx.Tracer`` for the whole process.

    With ``wrap_aliases``, a function wrapped in the module that defines it is also a
    leaf under any other global name bound to it in a scope the trace scans: an alias
    in its own module, or a from-import under any name elsewhere. The trace scans the
    traced function's globals and the tracer's ``autowrap_modules`` when it starts,
    and a submodule's ``forward`` globals when that submodule is first called, so a
    call made from those globals before then is traced through. "Defines" looks
    through decorators that set ``__wrapped__`` (``functools.wraps``, so
    ``torch.no_grad()`` and ``functools.cache`` too). If only modules that imported a
    function wrap it, it is a leaf only under the names they registered. During such
    a trace, the names leafed for a function registered in its defining module all
    hold one wrapper, so those names stay identical (``a is b``), except in a trace
    nested in one without ``wrap_aliases``: it keeps that trace's wrappers. A
    reference taken another way (an attribute set in ``__init__``, a dict key, a
    default argument or a closure) still holds the original function.

    Args:

        fn_or_name (Union[str, Callable]): The function or name of the global function to insert into the
            graph when it's called
    """
    if not callable(fn_or_name) and not isinstance(fn_or_name, str):
        raise RuntimeError(
            "Unsupported type for global function! Must be either a callable or "
            "string name"
        )

    if callable(fn_or_name):
        if isinstance(fn_or_name, str):  # to make mypy happy
            raise AssertionError("Unexpected: fn_or_name is both callable and str")
        fn_name = fn_or_name.__name__
    else:
        if not isinstance(fn_or_name, str):
            raise AssertionError(
                f"fn_or_name must be a global function or string name, got "
                f"{type(fn_or_name)}"
            )
        fn_name = fn_or_name

    currentframe = inspect.currentframe()
    f = None
    try:
        if currentframe is None:
            raise AssertionError("inspect.currentframe() returned None")
        f = currentframe.f_back
        if f is None:
            raise AssertionError("currentframe.f_back is None")
        if f.f_code.co_name != "<module>":
            raise NotImplementedError(
                "wrap must be called at the top level of a module"
            )

        key = (id(f.f_globals), fn_name)
        _wrapped_fn_threads[key] = threading.get_ident()
        _wrapped_fns_to_patch[key] = f.f_globals
    finally:
        # Holding our own frame in a local makes a reference cycle that keeps the
        # entire calling stack (and its tensors) alive until the next gc. That stack
        # is deep when the module is first imported lazily from inside a running op.
        del currentframe, f
    return fn_or_name


@compatibility(is_backward_compatible=True)
def symbolic_trace(
    root: torch.nn.Module | Callable[..., Any],
    concrete_args: dict[str, Any] | None = None,
) -> GraphModule:
    """
    Symbolic tracing API

    Given an ``nn.Module`` or function instance ``root``, this function will return a ``GraphModule``
    constructed by recording operations seen while tracing through ``root``.

    ``concrete_args`` allows you to partially specialize your function, whether it's to remove control flow or data structures.

    For example::

        def f(a, b):
            if b == True:
                return a
            else:
                return a * 2

    FX can typically not trace through this due to the presence of control
    flow. However, we can use `concrete_args` to specialize on the value of
    `b` to trace through this::

        f = fx.symbolic_trace(f, concrete_args={"b": False})
        assert f(3, False) == 6

    Note that although you can still pass in different values of `b`, they will be ignored.

    We can also use `concrete_args` to eliminate data-structure handling from
    our function. This will use pytrees to flatten your input. To avoid
    overspecializing, pass in `fx.PH` for values that shouldn't be
    specialized. For example::

        def f(x):
            out = 0
            for v in x.values():
                out += v
            return out


        f = fx.symbolic_trace(
            f, concrete_args={"x": {"a": fx.PH, "b": fx.PH, "c": fx.PH}}
        )
        assert f({"a": 1, "b": 2, "c": 4}) == 7


    Args:
        root (Union[torch.nn.Module, Callable]): Module or function to be traced and converted
            into a Graph representation.
        concrete_args (Optional[Dict[str, any]]): Inputs to be partially specialized

    Returns:
        GraphModule: a Module created from the recorded operations from ``root``.
    """
    tracer = Tracer()
    graph = tracer.trace(root, concrete_args)
    name = (
        root.__class__.__name__ if isinstance(root, torch.nn.Module) else root.__name__
    )
    return _make_graph_module(tracer.root, graph, name)


@wrap
def _assert_is_none(value: object, msg: str) -> None:
    if value is not None:
        raise AssertionError(msg)
