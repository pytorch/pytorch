# Owner(s): ["module: dynamo"]

import abc
import builtins
import cmath
import collections
import copyreg
import dataclasses
import datetime
import enum
import functools
import gc
import io
import itertools
import math
import os
import pickle
import random
import sys
import tempfile
import threading
import types
import typing
import unittest
import weakref
from collections import defaultdict, OrderedDict
from collections.abc import Iterator
from typing import Any, NamedTuple
from unittest import mock

import torch
import torch._dynamo.testing
import torch._inductor.config
import torch._inductor.test_case
import torch.fx.graph as fx_graph
import torch.onnx.operators
import torch.utils.cpp_extension
from torch._C._dynamo.eval_frame import _debug_get_precompile_entries
from torch._dynamo.aot_compile import AOTCompiledFunction
from torch._dynamo.bytecode_transformation import transform_code_object
from torch._dynamo.comptime import comptime
from torch._dynamo.exc import PackageError
from torch._dynamo.guards import (
    _Missing,
    CheckFunctionManager,
    GuardsStatePickler,
    is_portable_function_guard,
    is_portable_identity_guard,
    pickle_guards_state,
)
from torch._dynamo.package import (
    _PRUNED_VALUE_PID,
    CompilePackage,
    DynamoCache,
    load_guards_state,
)
from torch._dynamo.precompile_context import PrecompileContext
from torch._dynamo.source import LocalSource
from torch._dynamo.symbolic_convert import (
    ExceptionStack,
    InstructionTranslator,
    SpeculationLog,
)
from torch._dynamo.utils import (
    CleanupHook,
    dynamo_timed,
    get_metrics_context,
    get_type_dict_no_user_code,
    get_type_mro_no_user_code,
)
from torch._guards import compile_context, CompileContext, CompileId, tracing
from torch.overrides import TorchFunctionMode
from torch.testing._internal.common_device_type import (
    instantiate_device_type_tests,
    onlyAccelerator,
    preserves_device_selection,
)
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    IS_LINUX,
    IS_MACOS,
    parametrize,
    subtest,
    TEST_WITH_ASAN,
    TEST_WITH_ROCM,
)
from torch.utils import _pytree as pytree
from torch.utils.data import DataLoader


@dataclasses.dataclass
class _FrameState:
    f_locals: dict
    f_globals: dict
    f_code: types.CodeType
    f_builtins: dict


class GlobalModule(torch.nn.Module):
    def forward(self, x):
        return x + 1


class GlobalNestedModule(torch.nn.Module):
    def __init__(self, submodule=None):
        super().__init__()
        self.linear = torch.nn.Linear(10, 10)
        self.param = torch.nn.Parameter(torch.randn(3, 2))
        self.nested = submodule or GlobalModule()

    def forward(self, x):
        return self.linear(x) + 1


def global_func(x):
    return x + 1


def keep_defaults(func):
    @functools.wraps(func)
    def wrapper(self, x):
        if len(func.__defaults__) == 2:
            x = x + 1
        return func(self, x)

    return wrapper


def keep_kwdefaults(func):
    @functools.wraps(func)
    def wrapper(self, x):
        if func.__kwdefaults__["scale"] == 2.0:
            x = x + 1
        return func(self, x)

    return wrapper


def keep_attribute(func):
    func.scale_flag = 2.0

    @functools.wraps(func)
    def wrapper(self, x):
        if func.scale_flag == 2.0:
            x = x + 1
        return func(self, x)

    return wrapper


def keep_name(func):
    @functools.wraps(func)
    def wrapper(self, x):
        if func.__name__ == "forward":
            x = x + 1
        return func(self, x)

    return wrapper


def keep_qualname(func):
    @functools.wraps(func)
    def wrapper(self, x):
        if func.__qualname__ == "DecoratedQualnameForwardModule.forward":
            x = x + 1
        return func(self, x)

    return wrapper


THIS_MODULE = __name__


def keep_module_name(func):
    @functools.wraps(func)
    def wrapper(self, x):
        if func.__module__ == THIS_MODULE:
            x = x + 1
        return func(self, x)

    return wrapper


def keep_none_module(func):
    # Dynamo traces func.__module__ as func.__globals__["__name__"] (a str), so
    # the traced branch differs from eager here; the guard itself reads the
    # real attribute (None) and that round trip is what the subtest pins.
    func.__module__ = None

    @functools.wraps(func)
    def wrapper(self, x):
        if func.__module__ is None:
            x = x + 1
        return func(self, x)

    return wrapper


def keep_renamed_name(func):
    # __name__ differs from co_name, so a co_name fallback reads "forward".
    func.__name__ = "renamed_forward"

    @functools.wraps(func)
    def wrapper(self, x):
        if func.__name__ == "renamed_forward":
            x = x + 1
        return func(self, x)

    return wrapper


def keep_module(func):
    @functools.wraps(func)
    def wrapper(self, x):
        # Guarding __globals__ too forces the SNAPSHOT variant.
        if func.__module__ == func.__globals__["__name__"]:
            x = x + 1
        return func(self, x)

    return wrapper


FQN_MISMATCH_GLOBAL = 2


def keep_global(func):
    @functools.wraps(func)
    def wrapper(self, x):
        if func.__globals__["FQN_MISMATCH_GLOBAL"] == 2:
            x = x + 10
        return func(self, x)

    return wrapper


def keep_globals_length(func):
    @functools.wraps(func)
    def wrapper(self, x):
        return func(self, x) + len(func.__globals__)

    return wrapper


def keep_annotations(func):
    # A guard reading an annotation value reads through the __annotations__
    # dict and bakes an ID_MATCH on the value, so the by-value function
    # reconstruction must restore __annotations__.
    func.__annotations__ = {"x": int}

    @functools.wraps(func)
    def wrapper(self, x):
        if func.__annotations__["x"] is int:
            x = x + 1
        return func(self, x)

    return wrapper


class _Mode(enum.Enum):
    FAST = 1
    SLOW = 2


class _NameClash(enum.Enum):
    name = 1


_MODE = _Mode.FAST
_ALIAS = typing.List  # noqa: UP006


class _Sentinel:
    def __reduce__(self):
        return "_SENTINEL"


_SENTINEL = _Sentinel()


# Pickled through the copyreg.dispatch_table entries the test registers.
class _CopyregToItself:
    pass


class _CopyregToAnotherGlobal:
    pass


_COPYREG_TO_ITSELF = _CopyregToItself()
_COPYREG_TO_ANOTHER_GLOBAL = _CopyregToAnotherGlobal()


class _ReducesToAnotherGlobal:
    def __reduce__(self):
        return "_ALIAS"


class _ReducesToAMissingName:
    def __reduce__(self):
        return "_EnumOwner.Missing"


class _ReducesToACall:
    def __reduce__(self):
        return (_ReducesToACall, ())


class _ReducesFromAMissingModule:
    __module__ = "_not_imported"

    def __reduce__(self):
        return "_ReducesFromAMissingModule"


# Module globals, so the identity check gets past its module-globals scan; the
# last one is refused there anyway, since its __module__ is not imported.
_REDUCES_TO_ANOTHER_GLOBAL = _ReducesToAnotherGlobal()
_REDUCES_TO_A_MISSING_NAME = _ReducesToAMissingName()
_REDUCES_TO_A_CALL = _ReducesToACall()
_REDUCES_FROM_A_MISSING_MODULE = _ReducesFromAMissingModule()


class _ModuleRaises:
    def __reduce__(self):
        return "_MODULE_RAISES"

    @property
    def __module__(self):
        raise RuntimeError("no module")


class _UnhashableModule:
    __module__ = ["typing"]  # type: ignore[assignment]

    def __reduce__(self):
        return "_UNHASHABLE_MODULE"


class _ReduceExByValue:
    # Pickle calls __reduce_ex__, which here bypasses the __reduce__ name.
    def __reduce__(self):
        return "_REDUCE_EX_BY_VALUE"

    def __reduce_ex__(self, protocol):
        return (_ReduceExByValue, ())


_REDUCE_EX_BY_VALUE = _ReduceExByValue()


class _SentinelOwner:
    class Sentinel:
        def __reduce__(self):
            return "_NESTED_SENTINEL"


_NESTED_SENTINEL = _SentinelOwner.Sentinel()


class _CountsReduces:
    calls = 0

    def __reduce__(self):
        type(self).calls += 1
        return "_CountsReduces"


_MODULE_RAISES = _ModuleRaises()
_UNHASHABLE_MODULE = _UnhashableModule()
_torch_add = torch.add


@torch.library.custom_op("guard_serialization_test::triple", mutates_args=())
def _custom_triple(x: torch.Tensor) -> torch.Tensor:
    return x * 3


_custom_triple.register_fake(torch.empty_like)


@torch.library.custom_op("guard_serialization_test::halve", mutates_args=())
def _custom_halve(x: torch.Tensor) -> torch.Tensor:
    return x / 2


_custom_halve.register_fake(torch.empty_like)


class _TupleOwner:
    class Point(NamedTuple):
        x: int


class _MetaOwner:
    class Meta(type):
        pass


class _WithNestedMeta(metaclass=_MetaOwner.Meta):
    pass


class _EnumOwner:
    class Level(enum.Enum):
        LOW = 1
        HIGH = 2


class _Token:
    def __init__(self, name):
        self.name = name


class _ByObject(enum.Enum):
    A = _Token("a")
    B = _Token("b")


class _Perm(enum.Flag):
    R = 1
    W = 2


_LEVEL = _EnumOwner.Level.LOW
_BY_OBJECT = _ByObject.A


def _wrapped_target(x):
    return x


@functools.wraps(_wrapped_target)
def _wraps_wrapper(x):
    return _wrapped_target(x)


class _AllocatingLinear(torch.nn.Linear):
    allocations = 0

    def __new__(cls, *args, **kwargs):
        _AllocatingLinear.allocations += 1
        return super().__new__(cls)


class UnpicklableDefault:
    def __reduce__(self):
        raise RuntimeError("unrelated default cannot pickle")


def _cell_is_empty(cell):
    try:
        cell.cell_contents
    except ValueError:
        return True
    return False


class DecoratedForwardModule(torch.nn.Module):
    # The undecorated forward is unreachable by reference, so it is rebuilt by value.
    @keep_defaults
    def forward(self, x, scale=2.0, shift=1.0):
        return x * scale + shift


class DecoratedKwdefaultsForwardModule(torch.nn.Module):
    @keep_kwdefaults
    def forward(self, x, *, scale=2.0):
        return x * scale


class DecoratedAttributeForwardModule(torch.nn.Module):
    @keep_attribute
    def forward(self, x):
        return x * 2


class DecoratedQualnameForwardModule(torch.nn.Module):
    @keep_qualname
    def forward(self, x):
        return x * 2


class DecoratedModuleNameForwardModule(torch.nn.Module):
    @keep_module_name
    def forward(self, x):
        return x * 2


class DecoratedNoneModuleForwardModule(torch.nn.Module):
    @keep_none_module
    def forward(self, x):
        return x * 2


class DecoratedRenamedNameForwardModule(torch.nn.Module):
    @keep_renamed_name
    def forward(self, x):
        return x * 2


class DecoratedModuleForwardModule(torch.nn.Module):
    @keep_module
    def forward(self, x):
        return x * 2


class DecoratedGlobalForwardModule(torch.nn.Module):
    @keep_global
    def forward(self, x):
        return x * 2


class DecoratedGlobalsLengthForwardModule(torch.nn.Module):
    @keep_globals_length
    def forward(self, x):
        return x * 2


class DecoratedAnnotationsForwardModule(torch.nn.Module):
    @keep_annotations
    def forward(self, x):
        return x * 2


class DecoratedUnpicklableDefaultForwardModule(torch.nn.Module):
    @keep_name
    def forward(self, x, unused=UnpicklableDefault()):
        return x * 2


# functools.wraps copies the wrapped function's __module__, so this wrapper
# claims torch._dynamo.testing while its __globals__ is THIS module's dict.
OTHER_MODULE_CONST = 2


def wrap_other_module_function(func):
    @functools.wraps(func)
    def wrapper(x):
        return x * 2

    return wrapper


WRAPPED_FROM_OTHER_MODULE = wrap_other_module_function(
    torch._dynamo.testing.reset_rng_state
)


# Module-scope wrappers: the globals snapshot contains the wrappers themselves.
MODULE_SCOPE_CONST = 2
MODULE_SCOPE_CONST_B = 2


def module_scope_wrapper(func, const_name):
    @functools.wraps(func)
    def wrapper(x):
        if func.__globals__[const_name] == 2:
            x = x + 1
        return func(x)

    return wrapper


def _scope_base_a(x):
    return x * 2


def _scope_base_b(x):
    return x * 3


MODULE_SCOPE_WRAPPED_A = module_scope_wrapper(_scope_base_a, "MODULE_SCOPE_CONST")
MODULE_SCOPE_WRAPPED_B = module_scope_wrapper(_scope_base_b, "MODULE_SCOPE_CONST_B")


def self_referencing_wrapper(func):
    @functools.wraps(func)
    def wrapper(x):
        # Reaches itself through both a closure cell and __dict__["me"].
        if wrapper.flag == 2.0:
            x = x + 1
        return func(x)

    wrapper.flag = 2.0
    wrapper.me = wrapper
    return wrapper


def _self_referencing_base(x):
    return x * 2


SELF_REFERENCING_WRAPPED = self_referencing_wrapper(_self_referencing_base)


def none_cell_wrapper(func):
    scale = None

    @functools.wraps(func)
    def wrapper(x):
        if scale is None:
            x = x + 1
        return func(x)

    return wrapper


def _none_cell_base(x):
    return x * 2


NONE_CELL_WRAPPED = none_cell_wrapper(_none_cell_base)


def _doc_base(x):
    """base doc"""
    return x * 2


def doc_wrapper(func):
    @functools.wraps(func)
    def wrapper(x):
        return func(x)

    return wrapper


DOC_WRAPPED = doc_wrapper(_doc_base)


class UnpicklableGuardedDefault:
    def __init__(self):
        self.flag = 2.0

    def __reduce__(self):
        raise RuntimeError("guarded default cannot pickle")


def keep_default_attribute(func):
    @functools.wraps(func)
    def wrapper(self, x):
        if func.__defaults__[0].flag == 2.0:
            x = x + 1
        return func(self, x)

    return wrapper


class DecoratedUnpicklableGuardedDefaultForwardModule(torch.nn.Module):
    @keep_default_attribute
    def forward(self, x, cfg=UnpicklableGuardedDefault()):
        return x * 2


def keep_name_with_empty_cell(func):
    @functools.wraps(func)
    def wrapper(x):
        if func.__name__ == "renamed":
            x = x + 1
        if x is None:
            return unset
        return func(x)

    if func is None:
        unset = 1  # never runs, so the cell wrapper closes over stays EMPTY

    return wrapper


def _empty_cell_base(x):
    return x * 2


EMPTY_CELL_WRAPPED = keep_name_with_empty_cell(_empty_cell_base)


def keep_default_value(func):
    @functools.wraps(func)
    def wrapper(self, x):
        if func.__defaults__[0] == 2.0:
            x = x + 1
        return func(self, x)

    return wrapper


class DecoratedDefaultValueForwardModule(torch.nn.Module):
    @keep_default_value
    def forward(self, x, scale=2.0):
        return x * scale


class GuardedDefaultsTupleModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

        def fn(x, a=2.0, b=1.0, *, c=3.0):
            return x * a + b + c

        self.fn = fn

    def forward(self, x):
        # A whole-tuple EQUALS_MATCH on __defaults__ and a keys-plus-per-element
        # guard on __kwdefaults__, both read off a rebuilt local function.
        if self.fn.__defaults__ == (2.0, 1.0) and self.fn.__kwdefaults__ == {"c": 3.0}:
            x = x + 1
        return x + 2


def keep_dict_attribute(func):
    func.tag = 2.0
    func.cache = threading.Lock()  # unpicklable and unguarded

    @functools.wraps(func)
    def wrapper(self, x):
        if func.__dict__["tag"] == 2.0:
            x = x + 1
        return func(self, x)

    return wrapper


class DecoratedDictAttributeForwardModule(torch.nn.Module):
    @keep_dict_attribute
    def forward(self, x):
        return x * 2


def keep_whole_dict_attribute(func):
    func.tag = 2.0
    func.cache = threading.Lock()  # unpicklable and unguarded sibling

    @functools.wraps(func)
    def wrapper(self, x):
        # type(func.__dict__) installs a TYPE_MATCH on the mapping, registering
        # it, and func.tag guards one attribute; no guard reads the dict's
        # values, so it is pruned per value and func.cache is dropped.
        if type(func.__dict__) is dict and func.tag == 2.0:
            x = x + 1
        return func(self, x)

    return wrapper


class DecoratedWholeDictAttributeForwardModule(torch.nn.Module):
    @keep_whole_dict_attribute
    def forward(self, x):
        return x * 2


def keep_defaults_element(func):
    @functools.wraps(func)
    def wrapper(self, x):
        if func.__defaults__[0] == 2.0:
            x = x + 1
        return func(self, x)

    return wrapper


class DecoratedDefaultsElementForwardModule(torch.nn.Module):
    @keep_defaults_element
    def forward(self, x, scale=2.0, junk=threading.Lock()):  # unpicklable sibling
        return x * scale


class DecoratedCalledDefaultForwardModule(torch.nn.Module):
    # keep_attribute roots the guard at the function via scale_flag (not through
    # __defaults__). The tuple is pulled in only by the call-site default binding
    # of `scale` -- the ordinary DefaultsSource shape whose base is the function,
    # not the tuple.
    @keep_attribute
    def forward(self, x, scale=2.0, junk=threading.Lock()):  # unpicklable sibling
        return x * scale


def _whole_defaults_base(x, scale=2.0, shape=(1, 2)):
    return x * scale


@functools.wraps(_whole_defaults_base)
def whole_defaults_wrapper(x, scale=2.0, shape=(1, 2)):
    return _whole_defaults_base(x, scale, shape)


class WholeDefaultsEqualsModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.impl = whole_defaults_wrapper

    def forward(self, x):
        # A whole-tuple EQUALS_MATCH on __defaults__ next to the call-site
        # default binding: only the value guard says the tuple must stay whole,
        # and the nested tuple is not a scalar the pruner would carry anyway.
        if self.impl.__defaults__ == (2.0, (1, 2)):
            x = x + 1
        return self.impl(x)


def keep_none_default(func):
    @functools.wraps(func)
    def wrapper(self, x):
        if func.__defaults__[0] is None:
            x = x + 1
        return func(self, x)

    return wrapper


class DecoratedNoneDefaultForwardModule(torch.nn.Module):
    @keep_none_default
    def forward(self, x, cfg=None, junk=threading.Lock()):  # guarded slot is None
        return x * 2


# A module-level lambda's qualname is "<lambda>", which resolves to nothing.
GLOBAL_LAMBDA = lambda x: x * 2  # noqa: E731


GLOBAL_LAMBDA.scale_flag = 2.0


def keep_fn_name(func):
    @functools.wraps(func)
    def wrapper(x):
        if func.__name__ == "base":
            x = x + 1
        return func(x)

    return wrapper


class RecursingGuardedDefault:
    flag = 2.0

    def __init__(self, inner=None):
        self.inner = inner

    def __reduce__(self):
        # Hands pickle a fresh instance every time as a reduce ARGUMENT, so
        # nothing is ever memoized and the recursion never ends; self.inner only
        # keeps the reduce well-formed.
        return type(self), (type(self)(),)


def global_add(obj, x):
    return x + 1


# mutation: what to change on the undecorated function so the guard stops matching.
FQN_MISMATCH_CASES = [
    subtest(
        ("SEQUENCE_LENGTH", DecoratedForwardModule, ("__defaults__", (2.0,))),
        name="defaults_length",
    ),
    subtest(
        ("EQUALS_MATCH", DecoratedDefaultValueForwardModule, ("__defaults__", (3.0,))),
        name="default_value",
    ),
    subtest(
        (
            "EQUALS_MATCH",
            DecoratedKwdefaultsForwardModule,
            ("__kwdefaults__", {"scale": 3.0}),
        ),
        name="kwdefaults",
    ),
    subtest(
        (
            "EQUALS_MATCH",
            DecoratedKwdefaultsForwardModule,
            ("__kwdefaults__", {"other": 2.0}),
        ),
        name="kwdefaults_keys",
    ),
    subtest(
        ("EQUALS_MATCH", DecoratedAttributeForwardModule, ("scale_flag", 3.0)),
        name="attribute",
    ),
    subtest(
        ("EQUALS_MATCH", DecoratedRenamedNameForwardModule, ("__name__", "forward")),
        name="renamed_name",
    ),
    subtest(
        ("CONSTANT_MATCH", DecoratedNoneModuleForwardModule, ("__module__", "other")),
        name="none_module",
    ),
    subtest(
        ("EQUALS_MATCH", DecoratedQualnameForwardModule, ("__qualname__", "other")),
        name="qualname",
    ),
    subtest(
        ("EQUALS_MATCH", DecoratedModuleNameForwardModule, ("__module__", "other")),
        name="module_name",
    ),
    subtest(
        ("EQUALS_MATCH", DecoratedModuleForwardModule, ("__module__", "other")),
        name="module",
    ),
    subtest(
        # The default prunes because no EQUALS_MATCH registers __defaults__:
        # bind_args guards it with SEQUENCE_LENGTH, and only EQUALS_MATCH records
        # a tuple in value_guarded_containers, so a length or type guard survives
        # per-value pruning (test_a_length_guarded_tuple_is_pruned_per_value).
        ("EQUALS_MATCH", DecoratedUnpicklableDefaultForwardModule, ("__name__", "x")),
        name="name_beside_unpicklable_default",
    ),
    subtest(
        (
            "ID_MATCH",
            DecoratedAnnotationsForwardModule,
            ("__annotations__", {"x": str}),
        ),
        name="annotations",
    ),
]


class ModuleNotSerializable(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.param = torch.nn.Parameter(torch.randn(3, 2))

    def __getstate__(self):
        raise NotImplementedError("not serialzable")

    def forward(self, x):
        return x + self.param


class GlobalTorchFunctionMode(TorchFunctionMode):
    def __torch_function__(self, func, types, args=(), kwargs=None):
        if kwargs is None:
            kwargs = {}
        return func(*args, **kwargs)


class MyClass:
    def __getstate__(self):
        raise RuntimeError("Cannot pickle")

    def add(self, x):
        return x + 1


class MyClassNotSerializable:
    def __getstate__(self):
        raise NotImplementedError

    def add(self, x):
        return x + 1


class LockHolder:
    def __init__(self, scale):
        self.scale = scale
        self.lock = threading.Lock()


class _ABCHolder(metaclass=abc.ABCMeta):  # noqa: B024 - exercise a concrete ABCMeta instance
    def __init__(self, opts):
        self.opts = opts
        self.unused = threading.Lock()


_PRUNING_GRAPH_DEFAULTS = {"torch_function_mode_stack": (), "fx_annotation": None}


class DictionaryToken:
    def __init__(self, **attrs):
        self.__dict__.update(attrs)


class _DelegatingModule(torch.nn.Module):
    def __getattr__(self, name):
        return super().__getattr__(name)


class TokenConsumer:
    def __init__(self, token):
        if not isinstance(token, DictionaryToken):
            raise TypeError("TokenConsumer requires a DictionaryToken")
        self.token = token

    def __reduce_ex__(self, protocol):
        return type(self), (self.token,)


class _PayloadConsumer(TokenConsumer):
    def __init__(self, token):
        super().__init__(token)
        self.scale = 2
        if token.payload != ["required"]:
            raise ValueError("Missing constructor payload")


class _ViaCopyreg(_PayloadConsumer):
    __reduce_ex__ = object.__reduce_ex__


class _ViaGetattr(_ViaCopyreg):
    def __getattr__(self, name):
        if name == "__setstate__" and "token" not in vars(self):
            return lambda state: self.__init__(state["token"])
        raise AttributeError(name)


class _PayloadToken(DictionaryToken):
    def __bool__(self):
        return self.payload == ["required"]


_PayloadRecord = collections.namedtuple("_PayloadRecord", ["token"])
_tuple_new = tuple.__new__


class _NewConsumer(_PayloadRecord):
    def __new__(cls, token):
        return _tuple_new(cls, (token or None,))

    scale = property(lambda self: self.token.scale)


class SlottedTokenConsumer(TokenConsumer):
    __slots__ = ("token",)


class DefaultSlottedTokenConsumer:
    __slots__ = ("token",)

    __init__ = TokenConsumer.__init__

    def __setattr__(self, name, value):
        if name == "token" and not isinstance(value, DictionaryToken):
            raise TypeError("DefaultSlottedTokenConsumer requires a DictionaryToken")
        object.__setattr__(self, name, value)


class InstanceReducedDict(dict):
    def __init__(self, token):
        if not isinstance(token, DictionaryToken):
            raise TypeError("InstanceReducedDict requires a DictionaryToken")
        super().__init__(token=token)


class DictionaryProtocolMeta(type):
    def __getattribute__(cls, name):
        if name in ("__reduce__", "__reduce_ex__"):
            return getattr(object, name)
        return super().__getattribute__(name)


class ClassReducedDict(InstanceReducedDict):
    def __reduce_ex__(self, protocol):
        return type(self), (self["token"],)


class ReduceDictionary(InstanceReducedDict):
    def __reduce__(self):
        return type(self), (self["token"],)


class MetaclassReducedDict(ClassReducedDict, metaclass=DictionaryProtocolMeta):
    pass


class _ProtocolPropertyMeta(type):
    __reduce__ = property(lambda cls: object.__reduce__)
    __reduce_ex__ = property(lambda cls: object.__reduce_ex__)


class _PropertyReducedDict(ClassReducedDict, metaclass=_ProtocolPropertyMeta):
    pass


class _NamespaceMeta(type):
    def __getattribute__(cls, name):
        namespace = super().__getattribute__(name)
        if name == "__dict__":
            return {**namespace, "__reduce_ex__": object.__reduce_ex__}
        return namespace


class _NamespaceMetaDict(ClassReducedDict, metaclass=_NamespaceMeta):
    pass


class NamespaceReducedDict(InstanceReducedDict):
    @property
    def __dict__(self):
        return {}


class PlainDict(dict):
    pass


class GenericGetattrDict(collections.defaultdict):
    # Retain defaultdict's distinct wrapper for PyObject_GenericGetAttr.
    __new__ = dict.__new__
    __init__ = dict.__init__
    __reduce__ = object.__reduce__
    __reduce_ex__ = object.__reduce_ex__


class SlottedDictionary(dict):
    __slots__ = ("tag",)


class InheritedNamespaceReducedDict(PlainDict, NamespaceReducedDict):
    pass


class DictionaryReducerDescriptor:
    def __get__(self, owner, cls=None):
        if owner is None:
            return object.__reduce_ex__
        return functools.partial(ClassReducedDict.__reduce_ex__, owner)


class DescriptorReducedDict(InstanceReducedDict):
    __reduce_ex__ = DictionaryReducerDescriptor()


class LockDict(dict):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.lock = threading.Lock()


class _MappingCallable:
    def __init__(self, cfg):
        self.cfg = cfg
        self.payload = cfg["token"].value

    def __call__(self):
        return self.payload

    def __reduce__(self):
        return type(self), (self.cfg,)


class _ReductionItemReader:
    def append(self, mapping):
        self.mapping = mapping
        self.payload = mapping["payload"][0]

    def __setitem__(self, key, value):
        self.append(value)


class _SlottedMappingHolder:
    __slots__ = ("cfg", "loss")


class _ReducedModule(torch.nn.Module, _MappingCallable):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.loss = _MappingCallable(cfg)


class _StateHolder(_ABCHolder):
    def __getstate__(self):
        return {"opts": self.opts}

    def __setstate__(self, state):
        self.opts = state["opts"]


class ReducedHolder:
    def __init__(self, scale, cfg):
        self.scale = scale
        self.cfg = dict(cfg)

    def __reduce__(self):
        return (ReducedHolder, (self.scale, self.cfg))


@dataclasses.dataclass(frozen=True)
class _Phase:
    lr: float


class _Schedule(enum.Enum):
    WARMUP = _Phase(0.1)
    STEADY = _Phase(1.0)


@dataclasses.dataclass(frozen=True)
class _Plan:
    phase: _Phase


pytree.register_constant(_Plan)


class _Stage:
    def __init__(self, lr, steps):
        self.lr = lr
        self.steps = steps

    def __eq__(self, other):
        return isinstance(other, _Stage) and (self.lr, self.steps) == (
            other.lr,
            other.steps,
        )

    def __hash__(self):
        return hash(self.lr)


class _SlottedStage(_Stage):
    __slots__ = ("steps",)


@dataclasses.dataclass(frozen=True)
class _StagedPlan:
    stage: _Stage


pytree.register_constant(_StagedPlan)


class _Layout:
    def __init__(self, scale, blocks):
        self.scale = scale
        self.blocks = blocks

    def __eq__(self, other):
        return (
            isinstance(other, _Layout)
            and self.scale == other.scale
            and self.blocks == other.blocks
        )


class _LayoutHolder:
    def __init__(self, scale, layout):
        self.scale = scale
        self.layout = layout


class Inputs:
    def __init__(self, x, unused):
        self.x = x
        self.unused = unused


class SlottedByName:
    # A slot named for the function it will hold: a method bound under that name
    # has a class-level member descriptor but no instance __dict__ to inspect.
    __slots__ = ("global_add",)


class StaticHolder:
    # getattr(self, "global_add") returns the raw function, not a bound method.
    global_add = staticmethod(global_add)


class GetattrProxy:
    # __getattr__ dynamically serves the bound function's name; probing
    # getattr(self, name) to check resolution would run user code (and recurse).
    probed: list[str] = []

    def __getattr__(self, name):
        GetattrProxy.probed.append(name)
        if name == "global_add":
            return global_add
        raise AttributeError(name)


class RaisingProbes:
    # Any attribute probe of the instance raises something other than
    # AttributeError; the reducer must not read the instance outside its try.
    def __getattribute__(self, name):
        raise RuntimeError(f"probed {name}")


class RaisingNameProxy:
    # A callable whose __name__ lookup raises something other than
    # AttributeError, as a proxy might. Records what was asked for, so a test
    # can pin that the reducer never asks at all.
    probed: list[str] = []

    def __getattr__(self, name):
        RaisingNameProxy.probed.append(name)
        if name == "__name__":
            raise RuntimeError("proxy has no __name__")
        raise AttributeError(name)

    def __call__(self, obj, x):
        return x


def _shared_cell_wrappers():
    shared = torch.zeros(2)

    @functools.wraps(global_func)
    def a(x):
        return shared

    @functools.wraps(global_func)
    def b(x):
        return shared

    return a, b


# wraps gives both global_func's qualname (no "<locals>"), so they are
# fqn-mismatched and rebuilt by value only when a guard registers them.
SHARED_CELL_WRAPPED_A, SHARED_CELL_WRAPPED_B = _shared_cell_wrappers()


class PlainMethods:
    def add(self, x):
        return x

    @classmethod
    def make(cls):
        return cls()


class _DoubleFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x * 2

    @staticmethod
    def backward(ctx, grad):
        return grad * 2


class _TripleFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x * 3

    @staticmethod
    def backward(ctx, grad):
        return grad * 3


# A builtin bound to a class: every read of _DoubleFn.apply makes a new object.
double_apply = _DoubleFn.apply


def _global_func_wrong_fqn(x):
    return x + 1


global_func_wrong_fqn = _global_func_wrong_fqn
del _global_func_wrong_fqn


class FlatModule(torch.nn.Module):
    def forward(self, x):
        return x + 2


class ModWithDict(torch.nn.Module):
    def __init__(self, d):
        super().__init__()
        self.d = d


class SubclassWithMeta(torch.Tensor):
    @staticmethod
    def __new__(cls, a, extra, outer_size=None, outer_stride=None):
        if outer_size is None:
            outer_size = a.size()
        if outer_stride is None:
            outer_stride = a.stride()

        shape = outer_size
        kwargs = {}
        kwargs["strides"] = outer_stride
        kwargs["storage_offset"] = a.storage_offset()
        kwargs["device"] = a.device
        kwargs["layout"] = a.layout
        kwargs["requires_grad"] = a.requires_grad
        kwargs["dtype"] = a.dtype
        return torch.Tensor._make_wrapper_subclass(cls, shape, **kwargs)

    def __init__(self, a, extra, outer_size=None, outer_stride=None):
        self.a = a
        self.extra = extra

    @classmethod
    def __torch_dispatch__(cls, func, types, args, kwargs):
        if kwargs is None:
            kwargs = {}
        args_a = pytree.tree_map_only(SubclassWithMeta, lambda x: x.a, args)
        kwargs_a = pytree.tree_map_only(SubclassWithMeta, lambda x: x.a, kwargs)
        out_a = func(*args_a, **kwargs_a)
        if isinstance(out_a, torch.Tensor):
            assert isinstance(args[0], SubclassWithMeta)  # noqa: S101
            return SubclassWithMeta(out_a, extra=args[0].extra)
        return out_a

    def __tensor_flatten__(self):
        # store extra in meta
        return ["a"], {"extra": self.extra}

    @staticmethod
    def __tensor_unflatten__(inner_tensors, meta, outer_size, outer_stride):
        assert isinstance(meta, dict)  # noqa: S101
        a = inner_tensors["a"]
        # pull out extra from meta
        extra = meta["extra"]
        if type(a) is torch.Tensor:
            assert outer_size is not None  # noqa: S101
            assert outer_stride is not None  # noqa: S101
        return SubclassWithMeta(a, extra, outer_size, outer_stride)


class SubclassWithCustomMetadataGuard(torch.Tensor):
    @staticmethod
    def __new__(cls, a, extra, outer_size=None, outer_stride=None):
        if outer_size is None:
            outer_size = a.size()
        if outer_stride is None:
            outer_stride = a.stride()

        shape = outer_size
        kwargs = {}
        kwargs["strides"] = outer_stride
        kwargs["storage_offset"] = a.storage_offset()
        kwargs["device"] = a.device
        kwargs["layout"] = a.layout
        kwargs["requires_grad"] = a.requires_grad
        kwargs["dtype"] = a.dtype
        return torch.Tensor._make_wrapper_subclass(cls, shape, **kwargs)

    def __init__(self, a, extra, outer_size=None, outer_stride=None):
        self.a = a
        self.extra = extra

    @classmethod
    def __torch_dispatch__(cls, func, types, args, kwargs):
        if kwargs is None:
            kwargs = {}
        args_a = pytree.tree_map_only(
            SubclassWithCustomMetadataGuard, lambda x: x.a, args
        )
        kwargs_a = pytree.tree_map_only(
            SubclassWithCustomMetadataGuard, lambda x: x.a, kwargs
        )
        out_a = func(*args_a, **kwargs_a)
        if isinstance(out_a, torch.Tensor):
            assert isinstance(args[0], SubclassWithCustomMetadataGuard)  # noqa: S101
            return SubclassWithCustomMetadataGuard(out_a, extra=args[0].extra)
        return out_a

    @classmethod
    def __metadata_guard__(cls, meta1, meta2):
        # Define custom metadata guard logic that only looks at "bar" to determine
        # metadata equivalence. This is more purposefully more lax than the default
        # guard behavior.
        return meta1["extra"]["bar"] == meta2["extra"]["bar"]

    def __tensor_flatten__(self):
        # store extra in meta
        return ["a"], {"extra": self.extra}

    @staticmethod
    def __tensor_unflatten__(inner_tensors, meta, outer_size, outer_stride):
        assert isinstance(meta, dict)  # noqa: S101
        a = inner_tensors["a"]
        # pull out extra from meta
        extra = meta["extra"]
        if type(a) is torch.Tensor:
            assert outer_size is not None  # noqa: S101
            assert outer_stride is not None  # noqa: S101
        return SubclassWithCustomMetadataGuard(a, extra, outer_size, outer_stride)


class SubclassWithSubclassInnerTensor(torch.Tensor):
    @staticmethod
    def __new__(cls, a, extra, outer_size=None, outer_stride=None):
        if outer_size is None:
            outer_size = a.size()
        if outer_stride is None:
            outer_stride = a.stride()

        shape = outer_size
        kwargs = {}
        kwargs["strides"] = outer_stride
        kwargs["storage_offset"] = a.storage_offset()
        kwargs["device"] = a.device
        kwargs["layout"] = a.layout
        kwargs["requires_grad"] = a.requires_grad
        kwargs["dtype"] = a.dtype
        return torch.Tensor._make_wrapper_subclass(cls, shape, **kwargs)

    def __init__(self, a, extra, outer_size=None, outer_stride=None):
        self.a = a
        self.inner_sub = SubclassWithMeta(a + 1, extra=extra)

    @classmethod
    def __torch_dispatch__(cls, func, types, args, kwargs):
        if kwargs is None:
            kwargs = {}
        args_a = pytree.tree_map_only(
            SubclassWithSubclassInnerTensor, lambda x: x.a, args
        )
        kwargs_a = pytree.tree_map_only(
            SubclassWithSubclassInnerTensor, lambda x: x.a, kwargs
        )
        out_a = func(*args_a, **kwargs_a)
        if isinstance(out_a, torch.Tensor):
            assert isinstance(args[0], SubclassWithSubclassInnerTensor)  # noqa: S101
            return SubclassWithSubclassInnerTensor(out_a, extra=args[0].inner_sub.extra)
        return out_a

    def __tensor_flatten__(self):
        return ["a", "inner_sub"], None

    @staticmethod
    def __tensor_unflatten__(inner_tensors, meta, outer_size, outer_stride):
        assert meta is None  # noqa: S101
        a = inner_tensors["a"]
        extra = inner_tensors["inner_sub"].extra
        if type(a) is torch.Tensor:
            assert outer_size is not None  # noqa: S101
            assert outer_stride is not None  # noqa: S101
        return SubclassWithSubclassInnerTensor(a, extra, outer_size, outer_stride)


# defines a custom __eq__() / __hash__() to be registered as a pytree constant type
class CustomConstantType(torch._custom_class_base.CustomClassBase):
    def __init__(self, a, b):
        self.a = a
        self.b = b

    def __eq__(self, other):
        # custom eq ignores b
        return self.a == other.a

    def __hash__(self):
        # custom hash ignores b
        return hash(self.a)

    def __repr__(self):
        return f"CustomConstantType(a={self.a!r}, b={self.b!r})"

    def __fx_repr__(self):
        return f"CustomConstantType(a={self.a!r}, b={self.b!r})", {
            "CustomConstantType": CustomConstantType
        }


torch._library.opaque_object.register_custom_class(CustomConstantType, typ="constant")


class TestGuardSerializationBase(torch._inductor.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def setUp(self):
        super().setUp()
        DynamoCache.clear()
        PrecompileContext.clear()
        self._fx_magic_methods_snapshot = fx_graph.magic_methods.copy()
        self._saved_default_device_context = getattr(
            torch._GLOBAL_DEVICE_CONTEXT, "device_context", None
        )

    def tearDown(self):
        DynamoCache.clear()
        PrecompileContext.clear()
        fx_graph.magic_methods.clear()
        fx_graph.magic_methods.update(self._fx_magic_methods_snapshot)

        current_ctx = getattr(torch._GLOBAL_DEVICE_CONTEXT, "device_context", None)
        if current_ctx is not self._saved_default_device_context:
            if self._saved_default_device_context is None:
                torch.set_default_device(None)
            else:
                torch.set_default_device(self._saved_default_device_context.device)

        super().tearDown()

    def _tracefunc(self, frame, event, arg):
        if event != "call":
            return

        if self._frame_state is not None:
            return

        self._frame_state = _FrameState(
            f_locals=dict(frame.f_locals),
            f_globals=frame.f_globals,
            f_code=frame.f_code,
            f_builtins=frame.f_builtins,
        )

    def _test_serialization(self, guard_type, fn, *args, **kwargs):
        # kwargs might contain a callable that generates kwargs
        torch._dynamo.reset()
        kwarg_gen_fn = kwargs.get("_gen_fn")
        if kwarg_gen_fn is not None:
            kwargs = kwarg_gen_fn()

        self._frame_state = None
        sys.settrace(self._tracefunc)
        if isinstance(fn, torch.nn.Module):
            fn = fn.forward
        try:
            fn(*args, **kwargs)
        finally:
            sys.settrace(None)

        if self._frame_state is None:
            raise AssertionError("Expected _frame_state to be set after tracing")

        # Set f_locals from regenerated kwargs to handle exhausted input iterators
        # NB: This is super janky and might cause unforeseen problems
        if kwarg_gen_fn is not None:
            kwargs = kwarg_gen_fn()
            for key in self._frame_state.f_locals:
                if key in kwargs and isinstance(kwargs[key], Iterator):
                    self._frame_state.f_locals[key] = kwargs[key]

        guard_types = (guard_type,) if isinstance(guard_type, str) else guard_type

        def guard_filter_fn(guards):
            ret = [
                g.guard_type in guard_types
                or any(t in g.derived_guard_types for t in guard_types)
                for g in guards
            ]
            self.assertTrue(any(ret))
            return ret

        selected_filter = guard_filter_fn if guard_type is not None else None
        if callable(guard_type):
            selected_filter = guard_type

        ref_gm = None
        loaded_gm = None

        def transform(instructions: list, code_options: dict[str, object]):
            """
            The goal is here is not to reimplement dynamo, but just to have a
            simplified version to extract the state from symbolic convert.
            Should not work on all cases, but should work on simple functions
            in this test file.
            """
            nonlocal ref_gm
            nonlocal loaded_gm

            torch._dynamo.convert_frame.initial_global_state = (
                torch._C._dynamo.guards.GlobalStateGuard()
            )
            tracer = InstructionTranslator(
                instructions,
                self._frame_state.f_code,
                self._frame_state.f_locals,
                self._frame_state.f_globals,
                self._frame_state.f_builtins,
                fn.__closure__ or (),
                torch.overrides._get_current_function_mode_stack(),
                code_options,
                torch._dynamo.lookup_backend("eager"),
                one_graph=False,
                export=False,
                export_constraints=None,
                frame_state=None,
                speculation_log=SpeculationLog(),
                exn_vt_stack=ExceptionStack(),
                distributed_state=None,
                package=None,
            )
            with (
                compile_context(
                    CompileContext(CompileId(frame_id=0, frame_compile_id=0))
                ),
                tracing(tracer.output.tracing_context),
                tracer.set_current_tx(),
                get_metrics_context(),
                dynamo_timed(""),
            ):
                tracer.run()

                ref_gm = CheckFunctionManager(
                    self._frame_state.f_code,
                    tracer.output,
                    guard_filter_fn=selected_filter,
                ).guard_manager

                check_fn_manager = CheckFunctionManager(
                    self._frame_state.f_code,
                    tracer.output,
                    guard_filter_fn=selected_filter,
                    save_guards=True,
                )
                guards_state = check_fn_manager.guards_state
                self._cached_guards_state = guards_state
                self._cached_f_code = self._frame_state.f_code
                self._cached_saved_gm = check_fn_manager.guard_manager
                self.assertIsNotNone(guards_state)
                guards_state = torch._dynamo.package.load_guards_state(guards_state)

                loaded_gm = torch._dynamo.package.load_guard_manager(
                    guards_state,
                    self._frame_state.f_code,
                    self._frame_state.f_globals,
                )

        try:
            transform_code_object(self._frame_state.f_code, transform)
        finally:
            torch._dynamo.convert_frame.initial_global_state = None
            self._frame_state = None

        self.assertIsNotNone(ref_gm)
        self.assertIsNotNone(loaded_gm)
        return ref_gm, loaded_gm

    def _test_check_fn(self, ref, loaded, inputs, expected):
        self.assertIsInstance(inputs, dict)
        self.assertEqual(ref.check(inputs), expected)
        self.assertEqual(ref.check(inputs), loaded.check(inputs))


if torch.distributed.is_available():

    class _PyBackend(torch._C._distributed_c10d.Backend):
        # A Python backend, as torch/distributed/_nccl4py/backend.py defines one.
        # Module-level: a <locals> class would hit the local-scope refusal that
        # sits behind the unsupported-types branch even without this change.
        def __init__(self):
            super().__init__(0, 1)
            self.calls = []


class _ModuleWithGenerators(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.its = [(i for i in range(3))]
        self.opts = {"k": (i for i in range(3))}
        self.tagset = {(i for i in range(3))}
        self.blob = bytearray(b"x")
        self.empty = ()
        self.cfg = {"a": 1}


def _make_sum_callback():
    def cb(x):
        return x.sum((0, 1))

    return cb


_Cfg = collections.namedtuple("_Cfg", "opts")


class _ModuleSharingAConstantTuple(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.cb = _make_sum_callback()
        # The compiler folds equal constant tuples in one module into ONE object,
        # so this unguarded attribute IS cb's `(0, 1)` code constant.
        self.dims = (0, 1)


class _ModuleWithDtypeAttr(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.dt = torch.float32
        self.dev = torch.device("cpu")
        self.dots = ...
        self.empty = ()


_RAW_DESCRIPTORS = [
    os.DirEntry.is_file,
    list.count,
    dict.__dict__["fromkeys"],
]
_generic_class_getitem = typing.Generic.__dict__["__class_getitem__"]
if isinstance(_generic_class_getitem, types.ClassMethodDescriptorType):
    _RAW_DESCRIPTORS.append(_generic_class_getitem)


class _FrozenSetSubclass(frozenset):
    pass


class _ODictSubclass(collections.OrderedDict):
    __slots__ = ("slot",)

    def __setattr__(self, name, value):
        if name == "__dict__":
            raise AssertionError("State restoration must bypass __setattr__")
        if name == "slot" and isinstance(dict.get(self, "b"), _Missing):
            raise AssertionError("Slot restoration must retain dictionary values")
        super().__setattr__(name, value)


class _DictLookup(dict):
    def __getattribute__(self, name):
        if name == "__setstate__" and isinstance(dict.get(self, "b"), _Missing):
            raise AssertionError("State lookup must retain dictionary values")
        return object.__getattribute__(self, name)


class _DictGetattr(dict):
    __getattr__ = _DictLookup.__getattribute__


class _ODictNoKeys(_ODictSubclass):
    def keys(self):
        raise AssertionError("State traversal must bypass keys overrides")


class _NormalizingODict(collections.OrderedDict):
    def __setitem__(self, key, value):
        super().__setitem__(key.lower() if isinstance(key, str) else key, value)


class _ODictCustomInit(collections.OrderedDict):
    def __init__(self):
        super().__init__(constructor=0)
        self.__dict__ = _DictState(recreated="constructor", saved=0)


class _ODictGetState(_ODictCustomInit):
    def __getstate__(self):
        return {"saved": self.saved} if self.saved is not None else None


class _ODictTupleState(tuple):
    __slots__ = ()

    def __len__(self):
        raise AssertionError("State inspection must bypass tuple overrides")

    def __getitem__(self, index):
        raise AssertionError("State inspection must bypass tuple overrides")


class _ODictCustomState(_ODictGetState):
    def __getstate__(self):
        return self.saved


class _ODictSetState(_ODictGetState):
    def __setstate__(self, state):
        self.__dict__.update(state)
        self.state_restored = tuple(self)
        self.move_to_end("b")


class _ODictMeta(type):
    def __call__(cls):
        result = super().__call__()
        result["constructor"] = 0
        result.recreated, result.saved = "constructor", 0
        return result


class _ODictWithMeta(collections.OrderedDict, metaclass=_ODictMeta):
    __getstate__ = _ODictGetState.__getstate__


class _DictState(dict):
    def __setitem__(self, key, value):
        super().__setitem__(key, value * 2 if isinstance(value, int) else value)

    def setdefault(self, *args):
        raise AssertionError("State restoration must bypass dictionary overrides")


class _ODictStateHooks(collections.OrderedDict):
    def __getstate__(self):
        return self.saved

    def __setstate__(self, state):
        self.saved = state
        self.state_restored = (tuple(dict.keys(self)), tuple(self))


class _ODictSlotsState(_ODictSubclass):
    def __getstate__(self):
        return {"saved": self.saved}, {"slot": self.slot}


class _ODictLookup(collections.OrderedDict):
    keys = OrderedDict.keys
    __getattribute__ = _DictLookup.__getattribute__


class _ODictGetattr(collections.OrderedDict):
    __getattr__ = _DictLookup.__getattribute__


@instantiate_parametrized_tests
class TestGuardsStatePickler(torch._inductor.test_case.TestCase):
    def _roundtrip_pruned(self, scope, dictionaries, *tracked):
        buf = io.BytesIO()
        tracked = (*scope.values(), *tracked)
        pickler = GuardsStatePickler({id(v): v for v in tracked}, {}, {}, {}, buf)
        pickler.prune_scopes(scope, {}, dictionaries)
        pickler.dump(scope)
        return load_guards_state(buf.getvalue())

    @parametrize("cls", [dict, PlainDict, GenericGetattrDict, OrderedDict, defaultdict])
    @parametrize(
        "key,consumer_type",
        [
            (_Mode.FAST, ClassReducedDict),
            ((_Mode.FAST,), TokenConsumer),
            (frozenset({_Mode.FAST}), SlottedTokenConsumer),
            (_Stage(2, [_Mode.FAST]), DefaultSlottedTokenConsumer),
            (_SlottedStage(2, [_Mode.FAST]), TokenConsumer),
        ],
    )
    @parametrize("mapping_first", [False, True])
    def test_pruned_dictionary_preserves_key_and_constructor_state(
        self, cls, consumer_type, key, mapping_first
    ):
        token = DictionaryToken(payload=["saved"])
        unused = cls(key=_Mode.FAST, token=token, lock=threading.Lock())
        keyed = {key: "saved"}
        scope = {"unused": unused, "keyed": keyed, "consumer": consumer_type(token)}
        if not mapping_first:
            scope = dict(reversed(scope.items()))
        saved = self._roundtrip_pruned(scope, [unused, keyed], key)
        consumer = saved["consumer"]
        token = consumer["token"] if isinstance(consumer, dict) else consumer.token
        self.assertEqual(token.payload, ["saved"])
        self.assertEqual(saved["keyed"], keyed)
        self.assertIs(saved["unused"]["token"], token)
        self.assertIs(saved["unused"]["key"], _Mode.FAST)
        self.assertIsInstance(saved["unused"]["lock"], _Missing)

    @parametrize("mapping_first", [False, True])
    @parametrize("carrier_type", [None, slice, dict])
    def test_custom_reducer_keeps_external_dictionary(
        self, mapping_first, carrier_type
    ):
        mapping = {"token": DictionaryToken(value=17)}
        reader = _MappingCallable({"token": DictionaryToken(value=0)})
        dictionaries = [mapping]
        if carrier_type is dict:
            carrier = {reader: None}
            dictionaries.append(carrier)
        else:
            carrier = slice(reader) if carrier_type is slice else reader
        scope = {"mapping": mapping, "carrier": carrier}
        if not mapping_first:
            scope = dict(reversed(scope.items()))
        with mock.patch.object(
            _MappingCallable, "__reduce__", return_value=(_MappingCallable, (mapping,))
        ) as reduce:
            saved = self._roundtrip_pruned(scope, dictionaries)
        reduce.assert_called_once()
        restored = saved["carrier"]
        if carrier_type is dict:
            restored = next(iter(restored))
        elif carrier_type is slice:
            restored = restored.stop
        self.assertIs(restored.cfg, saved["mapping"])
        self.assertEqual(restored(), 17)

    @parametrize("mapping_first", [False, True])
    @parametrize(
        "carrier",
        [
            slice(17),
            filter(None, ()),
            range(17),
            types.SimpleNamespace(),
            datetime.date(2000, 1, 17),
        ],
    )
    def test_registered_reducer_keeps_external_dictionary(self, mapping_first, carrier):
        mapping = {"token": DictionaryToken(value=17)}
        carrier_type = type(carrier)
        calls = []

        def reduce(obj):
            calls.append(obj)
            del copyreg.dispatch_table[carrier_type]
            return _MappingCallable, (mapping,)

        scope = {"mapping": mapping, "carrier": carrier}
        if not mapping_first:
            scope = dict(reversed(scope.items()))
        with mock.patch.dict(copyreg.dispatch_table, {carrier_type: reduce}):
            saved = self._roundtrip_pruned(scope, [mapping])
        self.assertEqual(calls, [carrier])
        self.assertIs(saved["carrier"].cfg, saved["mapping"])
        self.assertEqual(saved["carrier"](), 17)

    @parametrize("carrier_first", [False, True])
    @parametrize("registered", [False, True])
    def test_reducer_keeps_transitive_dictionary_dependencies(
        self, carrier_first, registered
    ):
        cfg = {"token": DictionaryToken(value=17)}
        reader = _MappingCallable({"token": DictionaryToken(value=0)})
        outer = {"reader": reader}
        cfg["outer"] = outer
        carrier = _ReducesToACall()
        scope = {"outer": outer, "cfg": cfg, "carrier": carrier}
        if carrier_first:
            scope = dict(reversed(scope.items()))

        reduce_carrier = mock.Mock(return_value=(dict, (outer,)))
        patch_carrier = (
            mock.patch.dict(copyreg.dispatch_table, {type(carrier): reduce_carrier})
            if registered
            else mock.patch.object(type(carrier), "__reduce__", reduce_carrier)
        )
        with (
            patch_carrier,
            mock.patch.object(
                _MappingCallable, "__reduce__", return_value=(_MappingCallable, (cfg,))
            ) as reduce_reader,
        ):
            saved = self._roundtrip_pruned(scope, [outer, cfg])
        reduce_carrier.assert_called_once()
        reduce_reader.assert_called_once()
        restored = saved["outer"]["reader"]
        self.assertIs(saved["carrier"]["reader"], restored)
        self.assertIs(restored.cfg, saved["cfg"])
        self.assertIs(restored.cfg["outer"], saved["outer"])
        self.assertEqual(restored(), 17)

    @parametrize("reader_type", [_MappingCallable, _ReducedModule])
    def test_only_serialized_attributes_use_registered_reducers(self, reader_type):
        mapping = {"token": DictionaryToken(value=17)}
        reader = reader_type({"token": DictionaryToken(value=0)})
        reader.cfg = types.SimpleNamespace()
        reader.discarded = range(4)
        select = mock.Mock(return_value=(dict, (mapping,)))
        discard = mock.Mock(
            side_effect=AssertionError("discarded attribute was reduced")
        )
        with mock.patch.dict(
            copyreg.dispatch_table, {types.SimpleNamespace: select, range: discard}
        ):
            saved = self._roundtrip_pruned(
                {"mapping": mapping, "reader": reader}, [mapping]
            )
        select.assert_called_once_with(reader.cfg)
        discard.assert_not_called()
        self.assertIs(saved["reader"].cfg["token"], saved["mapping"]["token"])
        self.assertEqual(saved["reader"].cfg["token"].value, 17)

    def test_ignored_registered_reducers(self):
        mapping = {"token": [17]}
        carrier = itertools.count(2, 3)
        scope = {"mapping": mapping, "counter": carrier, "fn": global_add}
        reduce = mock.Mock(side_effect=AssertionError("unexpected registered reducer"))
        reducers = dict.fromkeys(
            (dict, list, type, types.FunctionType, type(carrier)), reduce
        )
        with mock.patch.dict(copyreg.dispatch_table, reducers):
            saved = self._roundtrip_pruned(scope, [mapping])
        reduce.assert_not_called()
        self.assertEqual(next(saved["counter"]), 2)
        self.assertIs(saved["fn"], global_add)

    @parametrize("sequence", [list, tuple])
    @parametrize("direction", [iter, reversed])
    def test_iterator_keeps_reducer_dependencies_and_position(
        self, sequence, direction
    ):
        mapping = {"token": DictionaryToken(value=17)}
        reader = _MappingCallable(mapping)
        carrier = direction(sequence((None, reader, None)))
        self.assertIsNone(next(carrier))

        scope = {"mapping": mapping, "carrier": carrier}
        saved = self._roundtrip_pruned(scope, [mapping])
        restored, tail = saved["carrier"]
        self.assertIsNone(tail)
        self.assertIs(restored.cfg, saved["mapping"])
        self.assertEqual(restored(), 17)
        self.assertIs(next(carrier), reader)

    @parametrize("factory", [enumerate, zip, map, filter])
    def test_wrapped_iterator_keeps_reducer_dependencies(self, factory):
        mapping = {"token": DictionaryToken(value=17)}
        reader = _MappingCallable(mapping)
        source = iter((reader, reader))
        if factory is map:
            carrier = map(_MappingCallable.__call__, source)
        elif factory is filter:
            carrier = filter(None, source)
        else:
            carrier = factory(source)
        next(carrier)
        scope = {"mapping": mapping, "carrier": carrier}
        saved = self._roundtrip_pruned(scope, [mapping])
        result = next(saved["carrier"])
        if factory is map:
            self.assertEqual(result, 17)
        else:
            restored = result if factory is filter else result[-1]
            self.assertIs(restored.cfg, saved["mapping"])
            self.assertEqual(restored(), 17)
        self.assertIsNone(next(saved["carrier"], None))
        self.assertIs(next(source), reader)

    @parametrize("sequence", [list, tuple])
    @parametrize("position", ["active", "last", "stopped"])
    def test_reverse_iterator_visits_only_its_pickled_sequence(
        self, sequence, position
    ):
        value = UnpicklableDefault()
        carrier = reversed(sequence([value]))
        if position != "active":
            self.assertIs(next(carrier), value)
        if position == "stopped":
            self.assertIsNone(next(carrier, None))

        mapping = {"unused": object()}
        scope = {"mapping": mapping, "carrier": carrier}
        # Some Python versions retain the sequence until next() observes exhaustion.
        if carrier.__reduce__()[1][0]:
            with self.assertRaisesRegex(
                RuntimeError, "unrelated default cannot pickle"
            ):
                self._roundtrip_pruned(scope, [mapping])
        else:
            saved = self._roundtrip_pruned(scope, [mapping])
            self.assertEqual(list(saved["carrier"]), [])

    def test_bound_reduction_callable_keeps_dictionary_values(self):
        mapping = {"payload": [17]}
        scope = {"mapping": mapping, "reader": _ReductionItemReader()}
        with mock.patch.object(
            _ReductionItemReader, "__reduce__", return_value=(mapping.copy, ())
        ):
            saved = self._roundtrip_pruned(scope, [mapping])
        self.assertEqual(saved["reader"], mapping)
        self.assertIs(saved["reader"]["payload"], saved["mapping"]["payload"])

    @parametrize("mapping_first", [False, True])
    @parametrize("slot", ["list", "dict"])
    def test_reduction_items_keep_external_dictionary(self, slot, mapping_first):
        mapping = {"payload": [17]}
        reader = _ReductionItemReader()
        scope = {"mapping": mapping, "reader": reader}
        if not mapping_first:
            scope = dict(reversed(scope.items()))
        items = iter((mapping,) if slot == "list" else (("key", mapping),))
        reduction = (_ReductionItemReader, (), None)
        reduction += (items,) if slot == "list" else (None, items)
        with mock.patch.object(
            _ReductionItemReader, "__reduce__", return_value=reduction
        ) as reduce:
            saved = self._roundtrip_pruned(scope, [mapping])
        reduce.assert_called_once()
        self.assertIs(saved["reader"].mapping, saved["mapping"])
        self.assertEqual(saved["reader"].payload, 17)
        self.assertEqual(list(items), [])

    @parametrize("container", [list, tuple, dict, OrderedDict])
    def test_reduction_items_skip_consumed_entries(self, container):
        mapping = {"payload": [17]}
        discarded = range(4)
        if container in (list, tuple):
            items = iter(container((discarded, mapping)))
            reduction = (_ReductionItemReader, (), None, items)
        else:
            items = iter(container(skipped=discarded, kept=mapping).items())
            reduction = (_ReductionItemReader, (), None, None, items)
        next(items)
        reduce_discarded = mock.Mock(
            side_effect=AssertionError("consumed item reduced")
        )
        with (
            mock.patch.dict(copyreg.dispatch_table, {range: reduce_discarded}),
            mock.patch.object(
                _ReductionItemReader, "__reduce__", return_value=reduction
            ),
        ):
            saved = self._roundtrip_pruned(
                {"mapping": mapping, "reader": _ReductionItemReader()}, [mapping]
            )
        reduce_discarded.assert_not_called()
        self.assertIs(saved["reader"].mapping, saved["mapping"])
        self.assertEqual(saved["reader"].payload, 17)
        self.assertIsNone(next(items, None))

    def test_ordered_reduction_items_with_scalar_keys_are_portable(self):
        mapping = {"payload": [17]}
        items = iter(
            OrderedDict(((None, range(4)), (2, mapping), ("last", mapping))).items()
        )
        next(items)
        reduction = (dict, (), None, None, items)
        with (
            mock.patch.dict(
                copyreg.dispatch_table, {range: mock.Mock(side_effect=AssertionError)}
            ),
            mock.patch.object(
                _ReductionItemReader, "__reduce__", return_value=reduction
            ),
        ):
            saved = self._roundtrip_pruned(
                {"mapping": mapping, "reader": _ReductionItemReader()}, [mapping]
            )
        self.assertEqual(list(saved["reader"]), [2, "last"])
        self.assertIs(saved["reader"][2], saved["mapping"])
        self.assertIs(saved["reader"]["last"], saved["mapping"])
        self.assertEqual(saved["mapping"]["payload"], [17])
        self.assertEqual(list(items), [])

    @parametrize("ordered", [False, True])
    def test_item_callbacks_do_not_change_preceding_sibling(self, ordered):
        def dump(prune):
            observed = [2]
            child = DictionaryToken()

            def hash_key(obj):
                observed[0] = 9
                return object.__hash__(obj)

            def reduce_child(obj):
                observed[0] = 9
                return int, (5,)

            mapping = OrderedDict([(child, child)])
            reader = _ReductionItemReader()
            entries = iter(mapping.values()) if ordered else iter([child])
            scope = {"observed": observed, "mapping": {}, "reader": reader}
            with (
                mock.patch.object(DictionaryToken, "__hash__", hash_key),
                mock.patch.dict(
                    copyreg.dispatch_table, {DictionaryToken: reduce_child}
                ),
                mock.patch.object(
                    _ReductionItemReader,
                    "__reduce__",
                    return_value=(list, (), None, entries),
                ),
            ):
                if not prune:
                    return pickle.loads(pickle.dumps(scope))
                return self._roundtrip_pruned(scope, [scope["mapping"]])

        expected = dump(False)
        self.assertEqual(expected["observed"], [2])
        self.assertEqual(dump(True), expected)

    @parametrize(
        "holder_type", [list, collections.deque, DictionaryToken, _SlottedMappingHolder]
    )
    def test_reducer_cannot_silently_change_preceding_state(self, holder_type):
        observed = holder_type()
        if holder_type is list or holder_type is collections.deque:
            observed.append(2)
        else:
            observed.cfg = 2
        child = _ReducesToACall()
        scope = {"observed": observed, "mapping": {}, "container": [child]}

        def reduce_child(obj):
            if holder_type is collections.deque:
                observed.__init__([2], maxlen=3)
            elif holder_type is list:
                observed[0] = 9
            else:
                observed.cfg = 9
            return int, (5,)

        with mock.patch.dict(copyreg.dispatch_table, {type(child): reduce_child}):
            saved = pickle.loads(pickle.dumps(scope))["observed"]
            if holder_type is collections.deque:
                self.assertIsNone(saved.maxlen)
                observed.__init__([2])
            elif holder_type is list:
                self.assertEqual(saved, [2])
                observed[0] = 2
            else:
                self.assertEqual(saved.cfg, 2)
                observed.cfg = 2
            with self.assertRaisesRegex(
                PackageError, "changed previously visited guard state"
            ):
                self._roundtrip_pruned(scope, [scope["mapping"]], child)

    @parametrize("registered", [False, True])
    def test_reduction_items_and_state_follow_pickle_order(self, registered):
        tokens = [DictionaryToken(n=i) for i in range(1, 5)]
        calls = []

        def reduce_token(token):
            calls.append(token.n)
            return int, (10 * token.n + len(calls),)

        def reduce_carrier(obj):
            return (
                list,
                ([tokens[0]],),
                [tokens[3]],
                iter(tokens[1:3]),
                None,
                list.extend,
            )

        carrier = _ReducesToACall()
        scope = {"mapping": {"unused": object()}, "carrier": carrier}
        reducers = {DictionaryToken: reduce_token}
        if registered:
            reducers[type(carrier)] = reduce_carrier
        with (
            mock.patch.dict(copyreg.dispatch_table, reducers),
            mock.patch.object(type(carrier), "__reduce__", reduce_carrier),
        ):
            expected = pickle.loads(pickle.dumps(carrier))
            calls.clear()
            saved = self._roundtrip_pruned(scope, [scope["mapping"]])
        self.assertEqual(expected, [11, 22, 33, 44])
        self.assertEqual(saved["carrier"], expected)
        self.assertEqual(calls, [1, 2, 3, 4])

    @parametrize("container", [dict, OrderedDict, _ODictSubclass, list, tuple])
    @parametrize("as_root", [False, True])
    def test_nested_reduction_children_follow_pickle_order(self, container, as_root):
        tokens = [DictionaryToken(n=i) for i in range(8)]
        content = (
            container(zip(tokens[1:5:2], tokens[2:5:2]))
            if issubclass(container, dict)
            else container(tokens[1:5])
        )
        if issubclass(container, OrderedDict):
            content.move_to_end(tokens[1])
        before, after = tokens[0], tokens[-1]
        carrier = _ReducesToACall()
        scope = {
            "before": before,
            "middle": content if as_root else carrier,
            "after": after,
        }
        calls = []

        def reduce_token(obj):
            calls.append(obj.n)
            return int, (obj.n * 10 + len(calls),)

        with mock.patch.dict(
            copyreg.dispatch_table,
            {
                DictionaryToken: reduce_token,
                type(carrier): lambda obj: (container, (content,)),
            },
        ):
            expected = pickle.loads(pickle.dumps(scope))
            order = list(calls)
            calls.clear()
            track = container is dict or (
                issubclass(container, OrderedDict) and as_root
            )
            dictionaries = [content] if track else [{}]
            saved = self._roundtrip_pruned(scope, dictionaries, *tokens)
        self.assertEqual(calls, order)
        self.assertEqual(saved, expected)

    def test_mapping_preserves_instance_dictionary_reducer(self):
        holder = PlainDict()
        holder.__dict__ = OrderedDict(value=1, unused=range(3))

        def reduce_attrs(attrs):
            return dict, ({"value": sum(attrs["unused"])},)

        with mock.patch.dict(copyreg.dispatch_table, {OrderedDict: reduce_attrs}):
            expected = pickle.loads(pickle.dumps(holder))
            saved = self._roundtrip_pruned({"holder": holder}, [holder])["holder"]
        self.assertEqual(expected.value, 3)
        self.assertEqual(vars(saved), vars(expected))

    @parametrize("cls", [OrderedDict, DictionaryToken])
    def test_sibling_registers_reducer(self, cls):
        first = cls(a=1, b=2)
        last = cls(c=3)
        if cls is OrderedDict:
            first.move_to_end("a")
        replace = mock.Mock(return_value=(int, (7,)))

        def register(obj):
            copyreg.pickle(cls, replace)
            return int, (3,)

        scope = {
            "first": first,
            "register": _ReducesToACall(),
            "last": last,
            "alias": first,
        }
        with mock.patch.dict(copyreg.dispatch_table, {_ReducesToACall: register}):
            saved = self._roundtrip_pruned(
                scope, [last] if cls is OrderedDict else [{}]
            )
        replace.assert_called_once_with(last)
        self.assertIs(saved["first"], saved["alias"])
        if cls is OrderedDict:
            self.assertEqual(list(saved["first"].items()), list(first.items()))
        else:
            self.assertEqual(vars(saved["first"]), vars(first))
        self.assertEqual(saved["last"], 7)

    def test_bounded_deque_with_pruned_sibling(self):
        queue = collections.deque([1, 2, 3], maxlen=2)
        tail = iter(queue)
        self.assertEqual(next(tail), 2)
        unused = {"lock": threading.Lock()}
        saved = self._roundtrip_pruned(
            {"q": queue, "tail": tail, "unused": unused}, [unused]
        )
        self.assertEqual(saved["q"].maxlen, 2)
        self.assertEqual(list(saved["q"]), [2, 3])
        self.assertEqual(list(saved["tail"]), [3])
        self.assertEqual(list(tail), [3])
        self.assertIsInstance(saved["unused"]["lock"], _Missing)

    @parametrize("as_arg", [False, True])
    @parametrize("sequence", [list, collections.deque])
    def test_reduction_item_iterator_alias_keeps_pickle_position(
        self, as_arg, sequence
    ):
        carrier = _ReducesToACall()
        scope = {"mapping": {}, "carrier": carrier}

        def roundtrip(prune):
            items = iter(sequence([1, 2, 3]))
            next(items)
            args = ([items],) if as_arg else ()
            scope["alias"] = items
            with mock.patch.object(
                type(carrier), "__reduce__", return_value=(list, args, None, items)
            ):
                if prune:
                    saved = self._roundtrip_pruned(scope, [scope["mapping"]])
                else:
                    saved = pickle.loads(pickle.dumps(scope))
            if as_arg:
                self.assertIs(saved["carrier"][0], saved["alias"])
            return saved["carrier"][int(as_arg) :], list(saved["alias"])

        self.assertEqual(roundtrip(True), roundtrip(False))

    def test_reducer_saves_state_setter_before_state(self):
        carrier = _ReducesToACall()
        state = DictionaryToken()
        setter = _MappingCallable({"token": DictionaryToken(value=0)})
        calls = []

        def reduce_setter(obj):
            calls.append("setter")
            return getattr, (list, "extend")

        def reduce_state(obj):
            calls.append("state")
            return int, (len(calls),)

        with mock.patch.dict(
            copyreg.dispatch_table,
            {
                type(carrier): lambda _: (list, (), [state], None, None, setter),
                type(setter): reduce_setter,
                type(state): reduce_state,
            },
        ):
            expected = pickle.loads(pickle.dumps(carrier))
            calls.clear()
            scope = {"mapping": {}, "carrier": carrier}
            saved = self._roundtrip_pruned(scope, [scope["mapping"]])
        self.assertEqual(calls, ["setter", "state"])
        self.assertEqual(saved["carrier"], expected)

    @parametrize("reverse", [False, True])
    @parametrize("view", ["keys", "values", "items"])
    def test_ordered_reduction_items_preserve_callback_order(self, reverse, view):
        events = []

        def hash_key(obj):
            events.append(("hash", obj.n))
            return obj.n

        def reduce_token(obj):
            events.append(("reduce", obj.n))
            return int, (obj.n * 100 + len(events),)

        def dump(prune):
            entries = getattr(mapping, view)()
            iterator = reversed(entries) if reverse else iter(entries)
            next(iterator)
            reduction = (
                (dict, (), None, None, iterator)
                if view == "items"
                else (list, (), None, iterator)
            )
            events.clear()
            with mock.patch.object(
                _ReductionItemReader, "__reduce__", return_value=reduction
            ):
                reader = _ReductionItemReader()
                if prune:
                    scope = {"mapping": {}, "reader": reader}
                    result = self._roundtrip_pruned(scope, [scope["mapping"]])["reader"]
                else:
                    result = pickle.loads(pickle.dumps(reader))
            return result, list(events)

        with (
            mock.patch.object(DictionaryToken, "__hash__", hash_key),
            mock.patch.dict(copyreg.dispatch_table, {DictionaryToken: reduce_token}),
        ):
            keys = [DictionaryToken(n=n) for n in range(4)]
            mapping = OrderedDict((k, DictionaryToken(n=k.n + 10)) for k in keys)
            mapping.move_to_end(keys[1])
            expected = dump(False)
            self.assertEqual(dump(True), expected)

    def test_opaque_reduction_items_are_not_advanced_during_pruning(self):
        mapping = {"payload": [17]}
        reader = _ReductionItemReader()
        visits = []

        def items():
            visits.append(mapping)
            yield mapping

        with mock.patch.object(
            _ReductionItemReader,
            "__reduce__",
            side_effect=lambda: (type(reader), (), None, items()),
        ):
            self.assertEqual(pickle.loads(pickle.dumps(reader)).payload, 17)
            self.assertEqual(visits, [mapping])
            visits.clear()
            with self.assertRaisesRegex(PackageError, "opaque pickle item iterator"):
                self._roundtrip_pruned(
                    {"mapping": mapping, "reader": reader}, [mapping]
                )
            self.assertEqual(visits, [])

    def test_by_value_function_keeps_constructor_mapping(self):
        mappings = [{"token": DictionaryToken(value=i)} for i in range(4)]
        helpers = [DictionaryToken(loss=_MappingCallable(cfg)) for cfg in mappings]
        closure, default, keyword, attribute = helpers

        def fn(pos=default, *, kw=keyword):
            return closure, pos, kw

        fn.helper = attribute
        saved = self._roundtrip_pruned({"cfgs": mappings, "fn": fn}, mappings, *helpers)
        for i, item in enumerate((*saved["fn"](), saved["fn"].helper)):
            self.assertIs(item.loss.cfg, saved["cfgs"][i])
            self.assertEqual(item.loss(), i)

    def test_mapping_proxy_keeps_only_its_copied_state(self):
        cfg = {"token": DictionaryToken(value=3)}
        backing = ClassReducedDict(cfg["token"])
        backing["loss"] = _MappingCallable(cfg)
        orphan = DictionaryToken()
        unused = backing.private = {"lock": threading.Lock(), "token": orphan}
        unused["self"] = unused
        proxy = unused["proxy"] = types.MappingProxyType(backing)
        scope = dict(fn=_MappingCallable(proxy), cfg=cfg, get=proxy.get)
        scope["unused"] = scope["alias"] = unused
        scope["orphan"] = types.MappingProxyType({"consumer": TokenConsumer(orphan)})
        # Registered globals outside the saved scopes are not pickle roots.
        saved = self._roundtrip_pruned(scope, [cfg, unused], ReducedHolder(2, unused))
        self.assertIs(saved["get"].__self__, saved["fn"].cfg)
        self.assertIs(saved["get"]("loss").cfg, saved["cfg"])
        self.assertTrue(saved["alias"] is saved["unused"] is saved["unused"]["self"])
        self.assertIsInstance(saved["orphan"]["consumer"].token, DictionaryToken)
        for name in ("lock", "token"):
            self.assertIsInstance(saved["unused"][name], _Missing)

    @parametrize("proxy_first", [False, True])
    @parametrize("source", ["list", "instance", "dict", "constructor"])
    def test_mapping_proxy_custom_copy(self, proxy_first, source):
        token = DictionaryToken(value=3, payload=["required"])
        slot = 0 if source == "list" else "token"
        items = [token] if source == "list" else {slot: token}
        consumer = _MappingCallable(items) if source == "dict" else TokenConsumer(token)
        backing = PlainDict(token=DictionaryToken(value=1))

        def copy():
            return dict(backing, nested=[consumer], rank=backing.copy.call_count)

        backing.copy = mock.Mock(side_effect=copy)
        inputs = {"items": items}
        if source in ("constructor", "instance"):
            inputs["token"] = token
        view = types.MappingProxyType(backing)
        proxy = {"proxy": _MappingCallable(view) if source == "constructor" else view}
        scope = proxy | inputs if proxy_first else inputs | proxy
        consumer.ignored = types.MappingProxyType(backing)
        second = backing
        if source == "constructor":
            second = PlainDict()
            second.copy = lambda: {"rank": backing.copy.call_count + 1}
        scope["second"] = types.MappingProxyType(second)
        saved = self._roundtrip_pruned(scope, [] if source == "list" else [items])
        first = saved["proxy"].cfg if source == "constructor" else saved["proxy"]
        self.assertEqual((first["rank"], saved["second"]["rank"]), (1, 2))
        self.assertEqual(backing.copy.call_count, 1 if source == "constructor" else 2)
        restored = first["nested"][0]
        if source == "dict":
            self.assertIs(restored.cfg, saved["items"])
        else:
            self.assertIs(restored.token, saved["items"][slot])
            self.assertEqual(restored.token.payload, ["required"])

    @parametrize("proxy_first", [False, True])
    @parametrize("via_copyreg", [False, True])
    def test_mapping_proxy_constructor_order(self, proxy_first, via_copyreg):
        token = DictionaryToken(payload=["required"])
        proxy = types.MappingProxyType({"consumer": _PayloadConsumer(token)})
        obj = _CopyregToItself() if via_copyreg else proxy
        pairs = (("proxy", obj), ("token", token))
        scope = dict(pairs if proxy_first else reversed(pairs))

        reducers = {_CopyregToItself: lambda _: (dict, (proxy,))}
        with mock.patch.dict(copyreg.dispatch_table, reducers):
            saved = self._roundtrip_pruned(scope, [])
        self.assertIs(saved["proxy"]["consumer"].token, saved["token"])

    def test_setstate_fallback_runs_only_during_load(self):
        obj, buf = RaisingNameProxy(), io.BytesIO()
        obj.lock = threading.Lock()
        calls = RaisingNameProxy.probed
        calls.clear()
        GuardsStatePickler({id(obj): obj}, {}, {}, {}, buf).dump(obj)
        self.assertNotIn("__setstate__", calls)
        self.assertIsInstance(load_guards_state(buf.getvalue()).lock, _Missing)
        self.assertEqual(calls.count("__setstate__"), 1)
        lookup = mock.Mock(side_effect=RuntimeError)
        with mock.patch.object(RaisingNameProxy, "__getattr__", lookup):
            self.assertRaises(RuntimeError, load_guards_state, buf.getvalue())
        lookup.assert_called_once_with("__setstate__")

    @parametrize("annotate", [False, True])
    def test_state_traversal_bypasses_user_lookup_and_equality(self, annotate):
        class Meta(type):
            def __eq__(cls, other):
                raise AssertionError("Pickle protocol lookup must not compare classes")

            def __hash__(cls):
                return hash(PlainDict)

        class Key:
            __hash__ = mock.Mock(return_value=0)

            @property
            def __class__(self):
                raise AssertionError("Required-state traversal must not read __class__")

        mapping_type = Meta("Mapping", (dict,), {})
        mapping, plain, key = mapping_type(), PlainDict(), Key()
        key.state = [{"saved": _Mode.FAST}]
        pickler = GuardsStatePickler({id(key): key}, {}, {}, {}, io.BytesIO())
        annotation = (
            {"view": (OrderedDict.fromkeys([key]).keys(),)} if annotate else None
        )
        Key.__hash__.side_effect = AssertionError("rehash")
        with mock.patch.dict(copyreg.dispatch_table, {mapping_type: tuple}):
            pickler.prune_scopes({}, {}, [mapping, plain], annotation=annotation)
        self.assertNotIn(id(mapping), pickler._pruned_dictionary_ids)
        self.assertIn(id(plain), pickler._pruned_dictionary_ids)
        pickler._retain_required_state((key,))
        for value in (key, key.state, key.state[0], _Mode.FAST):
            self.assertIs(pickler._whole_compared_values[id(value)], value)

    hw_classification = HardwareClassification.GENERIC

    class NestedOrderedDict(collections.OrderedDict):
        pass

    def _roundtrip_ordered_dict(self, value, *tracked):
        buf = io.BytesIO()
        objects = {id(obj): obj for obj in tracked}
        GuardsStatePickler(objects, {}, {}, {}, buf).dump(value)
        return load_guards_state(buf.getvalue())

    @parametrize(
        "state",
        [
            None,
            0,
            "",
            (),
            {},
            {"saved": 3},
            ({}, {}),
            ({"saved": 3}, {}),
            _ODictTupleState(({"saved": 3}, {})),
        ],
    )
    def test_ordered_dict_custom_state_matches_pickle(self, state):
        mapping = _ODictCustomState()
        mapping.saved = state
        try:
            expected = pickle.loads(pickle.dumps(mapping))
        except pickle.UnpicklingError as error:
            with self.assertRaisesRegex(type(error), str(error)):
                self._roundtrip_ordered_dict(mapping, mapping)
            return
        loaded, saved = self._roundtrip_ordered_dict((mapping, state), mapping, state)
        self.assertEqual(vars(loaded), vars(expected))
        if isinstance(state, _ODictTupleState):
            self.assertIs(type(saved), _ODictTupleState)
            self.assertEqual(tuple(iter(saved)), tuple(iter(state)))
        else:
            self.assertEqual(saved, state)
        if type(state) is dict:
            self.assertIsNot(vars(loaded), saved)

    @parametrize("mapping_type", [collections.OrderedDict, _ODictCustomState])
    def test_ordered_dict_instance_state_preserves_alias(self, mapping_type):
        mapping = mapping_type()
        if mapping_type is _ODictCustomState:
            mapping.__dict__ = _DictState()
            mapping.saved = vars(mapping)
        mapping.view = mapping.keys()
        loaded, attrs = self._roundtrip_ordered_dict((mapping, vars(mapping)), mapping)
        self.assertIs(vars(loaded), attrs)
        self.assertIs(gc.get_referents(loaded.view)[0], loaded)

    @mock.patch.object(GuardsStatePickler, "_retain_dict_aliases")
    def test_custom_reducer_skips_unused_alias_scan(self, scan):
        value = ReduceDictionary(DictionaryToken())
        saved = self._roundtrip_pruned({"data": value}, [value])
        self.assertIsInstance(saved["data"]["token"], DictionaryToken)
        scan.assert_not_called()

    @parametrize("kind", [dict, OrderedDict])
    def test_late_keys_view_owner(self, kind):
        module = torch.nn.Module()
        module.hidden = kind(a=1)
        view = module.hidden.keys()
        roots = {"module": module, "payload": _CopyregToItself()}
        reducers = {_CopyregToItself: lambda _: (list, ([view],))}
        with mock.patch.dict(copyreg.dispatch_table, reducers):
            payload_first = dict(reversed(roots.items()))
            for scope, owners in (
                (roots, []),
                (payload_first, []),
                (roots, [module.hidden]),
            ):
                saved = self._roundtrip_pruned(scope, owners, *owners)
                (restored,) = saved["payload"]
                self.assertIs(gc.get_referents(restored)[0], saved["module"].hidden)
                self.assertIs(type(restored), type(view))
                saved["module"].hidden["new"] = 2
                self.assertEqual(list(restored), ["a", "new"])

    def test_ordered_dict_unlinked_storage_uses_native_pickle(self):
        mapping = collections.OrderedDict(a=1)
        dict.__setitem__(mapping, "unlinked", 2)
        expected = pickle.loads(pickle.dumps(mapping))
        self.assertEqual(self._roundtrip_ordered_dict(mapping), expected)

    @parametrize("local", [False, True])
    def test_ordered_dict_requires_global_class(self, local):
        class LocalOrderedDict(collections.OrderedDict):
            pass

        mapping_type = LocalOrderedDict if local else self.NestedOrderedDict
        mapping = mapping_type(a=1)
        with self.assertRaisesRegex(
            PackageError, "Please define the class at global scope"
        ):
            self._roundtrip_ordered_dict(mapping, mapping)

    @parametrize(
        "mapping_type",
        [collections.OrderedDict, _ODictSubclass, _ODictStateHooks, _ODictSlotsState],
    )
    @parametrize("nan_key", [False, True])
    def test_ordered_dict_storage_order_and_aliases(self, mapping_type, nan_key):
        shared = []
        key = float("nan") if nan_key else "A"
        mapping = mapping_type()
        collections.OrderedDict.__setitem__(mapping, key, shared)
        mapping["b"] = shared
        mapping.saved = mapping.slot = shared
        mapping["self"] = mapping
        mapping.alias = mapping
        mapping.move_to_end(key)
        loaded, attrs = self._roundtrip_ordered_dict((mapping, vars(mapping)), mapping)
        self.assertIs(type(loaded), mapping_type)
        loaded_key = list(loaded)[-1]
        if nan_key:
            self.assertTrue(math.isnan(loaded_key))
        else:
            self.assertEqual(loaded_key, "A")
        raw_order, linked_order = [loaded_key, "b", "self"], ["b", "self", loaded_key]
        self.assertEqual(list(loaded), linked_order)
        self.assertEqual(list(dict.keys(loaded)), raw_order)
        self.assertIs(loaded.saved, loaded[loaded_key])
        self.assertIs(loaded.saved, loaded["b"])
        self.assertIs(loaded["self"], loaded)
        if mapping_type is _ODictStateHooks:
            self.assertEqual(
                loaded.state_restored, (tuple(raw_order), tuple(linked_order))
            )
        else:
            self.assertIs(loaded.slot, loaded.saved)
        if mapping_type in (collections.OrderedDict, _ODictSubclass):
            self.assertIs(loaded.alias, loaded)
            self.assertIs(loaded.__dict__, attrs)

    @parametrize("mapping_type", [_ODictGetState, _ODictSetState, _ODictWithMeta])
    @parametrize("saved", [None, 3])
    def test_ordered_dict_state_hooks(self, mapping_type, saved):
        mapping = mapping_type()
        mapping.clear()
        mapping.update(a=1, b=2)
        mapping.saved = saved
        mapping.recreated = "overwritten"
        expected = pickle.loads(pickle.dumps(mapping))
        loaded = self._roundtrip_ordered_dict(mapping, mapping)
        self.assertEqual(list(loaded), list(expected))
        self.assertEqual(list(dict.keys(loaded)), list(dict.keys(expected)))
        self.assertEqual(vars(loaded), vars(expected))
        self.assertEqual(loaded.recreated, "constructor")

    @parametrize(
        "mapping_type",
        [_ODictGetState, _NormalizingODict, _ODictWithMeta],
    )
    @parametrize("tracked", [False, True])
    def test_reordered_ordered_dict_overrides(self, mapping_type, tracked):
        mapping = mapping_type()
        mapping.clear()
        mapping.update(a=1, b=2)
        mapping.move_to_end("a")
        if tracked:
            with self.assertRaisesRegex(
                PackageError, "Cannot preserve OrderedDict storage order"
            ):
                self._roundtrip_ordered_dict(mapping, mapping)
        else:
            expected = pickle.loads(pickle.dumps(mapping))
            loaded = self._roundtrip_ordered_dict(mapping)
            self.assertIs(type(loaded), mapping_type)
            self.assertEqual(list(loaded.items()), list(expected.items()))
            self.assertEqual(vars(loaded), vars(expected))

    @parametrize("reducer", ["registered", "__reduce__", "__reduce_ex__"])
    def test_ordered_dict_registered_reducer(self, reducer):
        mapping = _ODictSubclass(a=1)
        if reducer != "registered":
            setattr(mapping, reducer, lambda *args: (dict, ()))
        with mock.patch.dict(
            copyreg.dispatch_table,
            {_ODictSubclass: lambda value: (dict, ())}
            if reducer == "registered"
            else {},
        ):
            loaded = self._roundtrip_ordered_dict(mapping, mapping)
        self.assertIs(type(loaded), dict)
        self.assertEqual(loaded, {})

    # Pickler-level: these drive GuardsStatePickler, or the loader it feeds,
    # directly rather than through a capture, so none of
    # TestGuardSerialization's setup applies.

    @parametrize("descriptor", _RAW_DESCRIPTORS)
    def test_raw_descriptors_require_an_immutable_owner(self, descriptor):
        owner = descriptor.__objclass__
        flags = type.__dict__["__flags__"].__get__(owner, type(owner))
        if not flags & (1 << 8):  # Py_TPFLAGS_IMMUTABLETYPE
            with self.assertRaisesRegex(PackageError, "mutable owner"):
                GuardsStatePickler(
                    {id(descriptor): descriptor}, {}, {}, {}, io.BytesIO()
                ).dump(descriptor)
            return
        buf = io.BytesIO()
        GuardsStatePickler({id(descriptor): descriptor}, {}, {}, {}, buf).dump(
            descriptor
        )
        self.assertIs(load_guards_state(buf.getvalue()), descriptor)

    def test_type_dict_helpers_bypass_metaclass_hooks(self):
        calls = []
        marker = object()

        class Meta(type):
            def __getattribute__(cls, name):
                calls.append(name)
                raise AssertionError(f"unexpected metaclass lookup: {name}")

        class D(metaclass=Meta):
            value = marker

        self.assertIs(get_type_dict_no_user_code(D)["value"], marker)
        mro = get_type_mro_no_user_code(D)
        self.assertEqual(len(mro), 2)
        self.assertIs(mro[0], D)
        self.assertIs(mro[1], object)
        self.assertIs(GuardsStatePickler._unpickle_type_dict_item(D, "value"), marker)
        self.assertEqual(calls, [])

    def test_module_bookkeeping_containers_are_never_registered_as_pruned(self):
        # nn.Module.__getattr__ indexes _parameters/_buffers/_modules for every
        # attribute outside __dict__, so a loaded module whose bookkeeping had
        # been pruned raised TypeError on every parameter access.
        m = torch.nn.Linear(2, 2)
        pickler = GuardsStatePickler({id(m): m}, {}, {}, {}, io.BytesIO())
        pickler.dump({"m": m})
        for name in (
            "_parameters",
            "_buffers",
            "_modules",
            "_non_persistent_buffers_set",
        ):
            self.assertNotIn(id(m.__dict__[name]), pickler.missing_values, name)
        self.assertIn(id(m.__dict__["_forward_hooks"]), pickler.missing_values)

    def test_module_with_its_own_setstate_is_not_pruned(self):
        # RNNBase.__setstate__ indexes self._all_weights, an unguarded exact
        # list; a module whose __setstate__ is not nn.Module's is pickled whole.
        lstm = torch.nn.LSTM(4, 4)
        pickler = GuardsStatePickler({id(lstm): lstm}, {}, {}, {}, io.BytesIO())
        pickler.dump({"m": lstm})
        for name in ("_all_weights", "_flat_weights_names", "_flat_weights"):
            self.assertNotIn(id(lstm.__dict__[name]), pickler.missing_values, name)

    @parametrize("pytype", [torch.Tensor, torch.nn.Parameter, SubclassWithMeta])
    def test_fake_tensor_reduces_from_the_real_tensors_recorded_dispatch_keys(
        self, pytype
    ):
        # A guarded FakeTensor stands for a real tensor: the converter may have
        # recorded that tensor's dispatch keys, whereas _dispatch_keys(fake)
        # reports the Python keys of the fake itself, and empty_like(fake)
        # returns another fake (mode active or not) that drags the mode along.
        from torch._subclasses.fake_tensor import (
            FakeTensorMode,
            is_fake_tensor,
            maybe_get_fake_dispatch_keys,
            maybe_get_fake_pytype,
        )

        real = torch.randn(2)
        mode = FakeTensorMode()
        real_keys = torch._C._dispatch_keys(real).raw_repr()
        # from_meta_and_device is how a loaded artifact's tensors are rebuilt
        # (from_real_tensor records keys only for an mkldnn source).
        with_keys = mode.fake_tensor_converter.from_meta_and_device(
            mode,
            torch.empty_like(real, device="meta"),
            real.device,
            pytype,
            torch._C._dispatch_keys(real),
        )
        without_keys = mode.from_tensor(real)
        self.assertIsNone(maybe_get_fake_dispatch_keys(without_keys))
        for fake in (with_keys, without_keys):
            buf = io.BytesIO()
            pickler = GuardsStatePickler({id(fake): fake}, {}, {}, {}, buf)
            # The meta template is a plain tensor, not another fake carrying
            # the mode (without no_dispatch the dump still succeeds, with the
            # mode and its converters pickled along).
            args = pickler.reducer_override(fake)[1]
            self.assertIs(type(args[0]), torch.Tensor)
            self.assertFalse(is_fake_tensor(args[0]))
            pickler.dump({"t": fake})
            self.assertNotIn(b"FakeTensorMode", buf.getvalue())
            out = load_guards_state(buf.getvalue())["t"]
            self.assertTrue(is_fake_tensor(out))
            self.assertEqual(out.shape, real.shape)
            expected_type = pytype if fake is with_keys else torch.Tensor
            self.assertIs(maybe_get_fake_pytype(out), expected_type)
            buf = io.BytesIO()
            GuardsStatePickler({id(out): out}, {}, {}, {}, buf).dump(out)
            self.assertIs(
                maybe_get_fake_pytype(load_guards_state(buf.getvalue())),
                expected_type,
            )
        buf = io.BytesIO()
        GuardsStatePickler({id(with_keys): with_keys}, {}, {}, {}, buf).dump(
            {"t": with_keys}
        )
        out = load_guards_state(buf.getvalue())["t"]
        self.assertEqual(maybe_get_fake_dispatch_keys(out).raw_repr(), real_keys)

    def test_fake_tensor_round_trip_keeps_the_real_tensors_dispatch_keys(self):
        # The conj/neg bits are dispatch keys that the meta template does not
        # carry, so a loaded fake only keeps them through the recorded keys.
        from torch._subclasses.fake_tensor import (
            FakeTensorMode,
            maybe_get_fake_dispatch_keys,
        )

        # The keys of the fake itself, masked at guard check time.
        fake_keys = (
            torch._C.DispatchKeySet(torch._C.DispatchKey.Fake)
            .add(torch._C.DispatchKey.Python)
            .add(torch._C.DispatchKey.PythonTLSSnapshot)
        )
        conj = torch.randn(2, dtype=torch.cfloat).conj()
        for real in (conj, conj.imag):
            fake = FakeTensorMode().from_tensor(real)
            buf = io.BytesIO()
            GuardsStatePickler({id(fake): fake}, {}, {}, {}, buf).dump({"t": fake})
            out = load_guards_state(buf.getvalue())["t"]
            keys = maybe_get_fake_dispatch_keys(out)
            self.assertIsNotNone(keys)
            self.assertEqual(keys - fake_keys, torch._C._dispatch_keys(real))

    @unittest.skipIf(not torch.distributed.is_available(), "requires distributed")
    def test_loaded_fsdp_module_keeps_its_wrapper_type(self):
        from torch.distributed.fsdp import FSDPModule
        from torch.distributed.fsdp._fully_shard._fsdp_init import _apply_to_module
        from torch.distributed.fsdp._fully_shard._fully_shard import (
            _unimplemented_deepcopy,
            disable_fsdp_module_new_init,
            get_cls_to_fsdp_cls,
        )

        m = _AllocatingLinear(2, 2)
        _apply_to_module(
            (m,), get_cls_to_fsdp_cls(), FSDPModule, "FSDP", _unimplemented_deepcopy
        )
        fsdp_cls = type(m)
        buf = io.BytesIO()
        GuardsStatePickler({id(m): m}, {}, {}, {}, buf).dump({"m": m})
        allocations = _AllocatingLinear.allocations
        loaded = load_guards_state(buf.getvalue())["m"]
        # A TYPE_MATCH on the live module compares against the wrapper class.
        self.assertIs(type(loaded), fsdp_cls)
        self.assertEqual(loaded.reshard.__func__, FSDPModule.reshard)
        self.assertEqual(_AllocatingLinear.allocations, allocations + 1)
        # Outside a load, calling the wrapper class builds the original module,
        # including in a thread that was already running when a load started.
        self.assertIs(type(fsdp_cls(2, 2)), _AllocatingLinear)
        built = []
        errors = []
        loading = threading.Event()

        def build():
            try:
                loading.wait()
                built.append(fsdp_cls(2, 2))
            except Exception as e:
                errors.append(e)

        worker = threading.Thread(target=build)
        worker.start()
        with disable_fsdp_module_new_init():
            loading.set()
            worker.join()
        if errors:
            raise errors[0]
        self.assertIs(type(built[0]), _AllocatingLinear)
        self.assertEqual(built[0].weight.shape, (2, 2))

    def test_retained_grad_non_leaf_survives_pickle(self):
        # A plain non-leaf's .grad is None (and reading it warns), but a
        # RETAINED-grad non-leaf -- which torch.optim explicitly permits as a
        # param -- has a real .grad that a guard can chain through; safe_grad
        # reads it without the warning and must not drop it.
        base = torch.randn(4, requires_grad=True)
        x = base * 1
        x.retain_grad()
        x.sum().backward()
        grad = x.grad
        self.assertIsNotNone(grad)
        buf = io.BytesIO()
        GuardsStatePickler({id(x): x, id(grad): grad}, {}, {}, {}, buf).dump(x)
        out = load_guards_state(buf.getvalue())
        self.assertIsNotNone(out.grad)
        self.assertEqual(out.grad.shape, grad.shape)

    def test_a_composite_flag_member_without_a_name(self):
        # On Python 3.10 a composite Flag member's name is None.
        member = _Perm.R | _Perm.W
        buf = io.BytesIO()
        with mock.patch.object(member, "_name_", None):
            self.assertFalse(is_portable_identity_guard("ID_MATCH", (), member))
            GuardsStatePickler({}, {}, {}, {}, buf).dump({"perms": member})
        self.assertIs(load_guards_state(buf.getvalue())["perms"], member)

    def test_a_custom_op_def_pickles_by_its_registered_name(self):
        from torch._library.custom_ops import OPDEFS

        buf = io.BytesIO()
        GuardsStatePickler({}, {}, {}, {}, buf).dump({"op": _custom_triple})
        self.assertIs(load_guards_state(buf.getvalue())["op"], _custom_triple)
        self.assertTrue(is_portable_identity_guard("ID_MATCH", (), _custom_triple))
        # Redefining the op under the same name replaces it in the registry.
        with mock.patch.dict(OPDEFS, {_custom_triple._qualname: _custom_halve}):
            self.assertFalse(is_portable_identity_guard("ID_MATCH", (), _custom_triple))
            with self.assertRaisesRegex(TypeError, "cannot pickle"):
                GuardsStatePickler({}, {}, {}, {}, io.BytesIO()).dump(
                    {"op": _custom_triple}
                )
        # A serving process that never imported the module defining the op.
        with mock.patch.dict(OPDEFS):
            del OPDEFS[_custom_triple._qualname]
            with self.assertRaisesRegex(RuntimeError, "import the module"):
                load_guards_state(buf.getvalue())

    def test_a_main_class_resolves_against_the_loading_main(self):
        main = sys.modules["__main__"]
        cls = type("_MainOnly", (), {"__module__": "__main__"})
        buf = io.BytesIO()
        with mock.patch.object(main, "_MainOnly", cls, create=True):
            self.assertTrue(is_portable_identity_guard("CLASS_MATCH", (), cls))
            GuardsStatePickler({}, {}, {}, {}, buf).dump({"cls": cls})
            self.assertIs(load_guards_state(buf.getvalue())["cls"], cls)
        # A loading process whose __main__ does not define it fails the load.
        with self.assertRaisesRegex(AttributeError, "_MainOnly"):
            load_guards_state(buf.getvalue())

    def test_an_unguarded_grad_loads_as_none(self):
        # The .grad of a guarded leaf is a tensor the guard tree may not reach;
        # it is pruned to the sentinel, and assigning that to .grad raises.
        x = torch.randn(4, requires_grad=True)
        x.sum().backward()
        buf = io.BytesIO()
        GuardsStatePickler({id(x): x}, {}, {}, {}, buf).dump(x)
        out = load_guards_state(buf.getvalue())
        self.assertIsNone(out.grad)
        self.assertEqual(out.shape, x.shape)

    def test_literal_on_a_fake_tensor_owned_name_is_not_a_guard_read(self):
        from torch._subclasses.fake_tensor import maybe_get_fake_constant

        x = torch.randn(3)
        x._is_param = True
        x.constant = 2
        # Unrelated guards on the same interned values.
        tree = {id(v): v for v in (x, True, 2)}
        buf = io.BytesIO()
        GuardsStatePickler(tree, {}, {}, {}, buf).dump({"x": x})
        out = load_guards_state(buf.getvalue())["x"]
        self.assertIs(out._is_param, True)
        self.assertIsNone(maybe_get_fake_constant(out))

    def test_fake_tensor_setter_names_are_owned(self):
        from torch._subclasses.fake_tensor import (
            maybe_get_fake_device,
            maybe_get_item_memo,
        )

        x = torch.randn(3)
        x.fake_device = torch.device("meta")
        x.item_memo = [5]
        buf = io.BytesIO()
        GuardsStatePickler({id(x): x}, {}, {}, {}, buf).dump({"x": x})
        out = load_guards_state(buf.getvalue())["x"]
        self.assertEqual(maybe_get_fake_device(out), torch.device("cpu"))
        self.assertIsNone(maybe_get_item_memo(out))
        tree = {id(v): v for v in (x, x.item_memo)}
        with self.assertRaisesRegex(PackageError, "reads 'item_memo' off a tensor"):
            GuardsStatePickler(tree, {}, {}, {}, io.BytesIO()).dump({"x": x})

    def test_tensor_attributes_carried_through_the_pickle(self):
        from torch._subclasses.fake_tensor import FakeTensorMode

        x = torch.randn(3)
        x.me = x
        x._cpu_copy = torch.randn(2)
        x.gen = (i for i in range(3))
        x._dynamo_dynamic_indices = {0}
        x._dynamo_weak_dynamic_indices = {1}
        fake = FakeTensorMode().from_tensor(torch.randn(3))
        fake.scale = 2
        tree = {
            id(v): v for v in (x, x._cpu_copy, x._dynamo_weak_dynamic_indices, fake)
        }
        buf = io.BytesIO()
        GuardsStatePickler(tree, {}, {}, {}, buf).dump({"x": x, "fake": fake})
        state = load_guards_state(buf.getvalue())
        out = state["x"]
        self.assertIs(out.me, out)
        self.assertEqual(out._cpu_copy.shape, (2,))
        # The generator does not pickle; its name survives for a HASATTR guard.
        self.assertIsInstance(out.gen, _Missing)
        # An unregistered marking is dropped, not left as a _Missing.
        self.assertFalse(hasattr(out, "_dynamo_dynamic_indices"))
        self.assertEqual(out._dynamo_weak_dynamic_indices, {1})
        self.assertEqual(state["fake"].scale, 2)
        self.assertNotIn(b"FakeTensorMode", buf.getvalue())

    def test_symbolic_scalars_are_refused_as_package_errors(self):
        # SymInt was refused with a RuntimeError while SymFloat and SymBool fell
        # through to default pickling; all three are the same serialization
        # limit and surface as the PackageError the bypass path understands.
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        env = ShapeEnv()
        for sym in (
            env.create_unbacked_symint(),
            env.create_unbacked_symfloat(),
            env.create_unbacked_symbool(),
        ):
            with self.assertRaisesRegex(
                PackageError, f"Cannot serialize {type(sym).__name__} "
            ):
                GuardsStatePickler({id(sym): sym}, {}, {}, {}, io.BytesIO()).dump(
                    {"s": sym}
                )
        # An unguarded symbolic LOCAL is a bystander: pickle_guards_state
        # registers it and it is pruned before the refusal is reached.
        s, x = env.create_unbacked_symint(), torch.randn(2)
        graph = types.SimpleNamespace(
            **_PRUNING_GRAPH_DEFAULTS,
            guards=[],
            local_scope={"s": s, "x": x},
            global_scope={},
            guard_on_key_order=set(),
        )
        builder = types.SimpleNamespace(
            guard_tree_values={id(x): x}, value_guarded_containers={}
        )
        out = load_guards_state(
            pickle_guards_state(types.SimpleNamespace(output_graph=graph), builder)
        )
        self.assertIsInstance(out.output_graph.local_scope["s"], _Missing)

    def test_a_guarded_dynamic_fake_is_refused_not_loaded_broken(self):
        # The sizes of a guarded dynamic-shaped fake's meta template are
        # symbolic and in no guard tree: empty_like keeps the fake's symbolic
        # sizes, so the template's size() tuple carries SymInts. Pruning them
        # would dump a payload that dies at load in empty_strided, so the
        # refusal must stay unconditional.
        from torch._subclasses.fake_tensor import FakeTensorMode
        from torch.fx.experimental.symbolic_shapes import (
            DimDynamic,
            ShapeEnv,
            StatelessSymbolicContext,
        )

        mode = FakeTensorMode(shape_env=ShapeEnv())
        ctx = StatelessSymbolicContext(
            dynamic_sizes=[DimDynamic.DYNAMIC, DimDynamic.DYNAMIC]
        )
        fake = mode.from_tensor(torch.randn(4, 3), symbolic_context=ctx)
        with self.assertRaisesRegex(PackageError, "Cannot serialize SymInt"):
            GuardsStatePickler({id(fake): fake}, {}, {}, {}, io.BytesIO()).dump(
                {"t": fake}
            )

    def test_loader_turns_the_pruned_persistent_id_into_the_missing_sentinel(self):
        # Every occurrence loads as ONE shared _Missing: the sentinel carries
        # nothing but its reason, so distinct pruned values need not stay distinct.
        class Pruning(pickle.Pickler):
            def persistent_id(self, obj):
                return _PRUNED_VALUE_PID if isinstance(obj, bytearray) else None

        buf = io.BytesIO()
        Pruning(buf).dump([bytearray(b"a"), bytearray(b"b"), 1])
        out = load_guards_state(buf.getvalue())
        self.assertIsInstance(out[0], _Missing)
        self.assertIs(out[0], out[1])
        self.assertEqual(out[2], 1)

    def test_prunes_an_unguarded_builtin_container_holding_a_generator(self):
        # The C pickler saves an exact list/dict/tuple by type and never consults
        # reducer_override, so registering one in missing_values still left
        # "cannot pickle 'generator' object". persistent_id sees every object.
        m = _ModuleWithGenerators()
        buf = io.BytesIO()
        GuardsStatePickler({id(m): m, id(m.cfg): m.cfg}, {}, {}, {}, buf).dump(
            {"m": m, "shared": ()}
        )
        out = load_guards_state(buf.getvalue())
        self.assertIsInstance(out["m"].its, _Missing)
        self.assertIs(out["m"].its, out["m"].opts)
        self.assertIsInstance(out["m"].tagset, _Missing)
        self.assertIsInstance(out["m"].blob, _Missing)
        self.assertEqual(out["m"].cfg, {"a": 1})
        self.assertEqual(out["m"].empty, ())
        self.assertEqual(out["shared"], ())

    def test_a_verbatim_default_element_survives_an_unguarded_alias(self):
        # A value-guarded __defaults__ tuple travels whole, element by element.
        # When an element is also an UNGUARDED module attribute, the module,
        # pickled first, registers it mid-dump; persistent_id must still leave
        # the verbatim tuple's element real, or EQUALS_MATCH misses forever.
        m = _ModuleWithGenerators()

        def fn(a, cfg=[1, m.cfg]):  # noqa: B006
            return a

        graph = types.SimpleNamespace(
            **_PRUNING_GRAPH_DEFAULTS,
            guards=[],
            local_scope={"m": m, "fn": fn},
            global_scope={},
            guard_on_key_order=set(),
        )
        builder = types.SimpleNamespace(
            guard_tree_values={
                id(m): m,
                id(fn): fn,
                id(fn.__defaults__): fn.__defaults__,
            },
            value_guarded_containers={id(fn.__defaults__): fn.__defaults__},
        )
        out = load_guards_state(
            pickle_guards_state(types.SimpleNamespace(output_graph=graph), builder)
        )
        self.assertEqual(
            out.output_graph.local_scope["fn"].__defaults__, ([1, {"a": 1}],)
        )
        # The protection is by object, so the module's alias stays real too.
        self.assertEqual(out.output_graph.local_scope["m"].cfg, {"a": 1})

    def test_a_verbatim_default_inside_a_namedtuple_survives_an_unguarded_alias(self):
        # A tuple SUBCLASS inside a value-guarded __defaults__ must not stop the
        # verbatim walk: the aliased dict below it would otherwise be substituted
        # and EQUALS_MATCH, which falls back to == for a namedtuple, would miss.
        m = _ModuleWithGenerators()

        def fn(a, cfg=_Cfg(m.cfg)):
            return a

        graph = types.SimpleNamespace(
            **_PRUNING_GRAPH_DEFAULTS,
            guards=[],
            local_scope={"m": m, "fn": fn},
            global_scope={},
            guard_on_key_order=set(),
        )
        builder = types.SimpleNamespace(
            guard_tree_values={
                id(m): m,
                id(fn): fn,
                id(fn.__defaults__): fn.__defaults__,
            },
            value_guarded_containers={id(fn.__defaults__): fn.__defaults__},
        )
        out = load_guards_state(
            pickle_guards_state(types.SimpleNamespace(output_graph=graph), builder)
        )
        self.assertEqual(
            out.output_graph.local_scope["fn"].__defaults__, (_Cfg({"a": 1}),)
        )

    def test_an_unguarded_tuple_shared_with_a_code_constant_is_not_substituted(self):
        # A guarded <locals> callback is rebuilt by value, co_consts included; an
        # unguarded tuple attribute that is the same object must not turn that
        # constant into the sentinel, so tuples stay on the C fast path.
        m = _ModuleSharingAConstantTuple()
        self.assertIs(m.dims, m.cb.__code__.co_consts[1])
        buf = io.BytesIO()
        GuardsStatePickler({id(m): m, id(m.cb): m.cb}, {}, {}, {}, buf).dump({"m": m})
        out = load_guards_state(buf.getvalue())["m"]
        self.assertEqual(out.cb.__code__.co_consts[1], (0, 1))
        self.assertEqual(out.cb(torch.ones(2, 3)), torch.tensor(6.0))
        self.assertEqual(out.dims, (0, 1))

    def test_loader_rejects_a_foreign_persistent_id(self):
        class Foreign(pickle.Pickler):
            def persistent_id(self, obj):
                return "foo" if obj == "X" else None

        buf = io.BytesIO()
        Foreign(buf).dump(["X"])
        with self.assertRaisesRegex(
            pickle.UnpicklingError, "unknown guards state persistent id 'foo'"
        ):
            load_guards_state(buf.getvalue())

    def test_an_unguarded_interned_singleton_is_not_pruned(self):
        # Pruning is keyed by id(): an unguarded module attribute holding
        # torch.float32 registered the one dtype object as missing, and every
        # tensor pickled after it then carried the sentinel as its dtype.
        m = _ModuleWithDtypeAttr()
        t = torch.randn(2)
        buf = io.BytesIO()
        state = {"m": m, "t": t, "dots": ..., "empty": ()}
        GuardsStatePickler({id(m): m, id(t): t}, {}, {}, {}, buf).dump(state)
        out = load_guards_state(buf.getvalue())
        self.assertIs(out["m"].dt, torch.float32)
        self.assertEqual(out["m"].dev, torch.device("cpu"))
        self.assertEqual(out["t"].dtype, torch.float32)
        # Ellipsis (a code constant of every `x[...]`) and () are shared too.
        self.assertIs(out["dots"], ...)
        self.assertEqual(out["empty"], ())

    def test_a_non_literal_subclass_instance_is_still_pruned(self):
        # The skip is by exact type: an IntEnum member is an int but not a
        # shared literal, so an unguarded one still prunes to the sentinel.
        class Color(enum.IntEnum):
            RED = 1

        m = _ModuleWithDtypeAttr()
        m.color = Color.RED
        buf = io.BytesIO()
        GuardsStatePickler({id(m): m}, {}, {}, {}, buf).dump({"m": m})
        self.assertIsInstance(load_guards_state(buf.getvalue())["m"].color, _Missing)

    def test_an_unguarded_interned_singleton_local_is_not_pruned(self):
        # The other registration site: pickle_guards_state marks every
        # unguarded local-scope leaf as missing, so a bare dtype local poisoned
        # the tensors' dtype the same way.
        # A class is shared the same way: torch.Tensor is the pytype of every
        # tensor payload, and the leaf loop has no callable filter. A <locals>
        # class cannot be pickled by name, so it stays pruned.
        class Local:
            pass

        t = torch.randn(2)
        graph = types.SimpleNamespace(
            **_PRUNING_GRAPH_DEFAULTS,
            guards=[],
            local_scope={
                "dt": torch.float32,
                "cfg": {"cls": torch.Tensor, "local": Local},
                "t": t,
            },
            global_scope={},
            guard_on_key_order=set(),
        )
        builder = types.SimpleNamespace(
            guard_tree_values={id(t): t}, value_guarded_containers={}
        )
        state = types.SimpleNamespace(output_graph=graph)
        out = load_guards_state(pickle_guards_state(state, builder)).output_graph
        self.assertIs(out.local_scope["dt"], torch.float32)
        self.assertIs(out.local_scope["cfg"]["cls"], torch.Tensor)
        self.assertIsInstance(out.local_scope["cfg"]["local"], _Missing)
        self.assertEqual(out.local_scope["t"].dtype, torch.float32)

    @unittest.skipIf(not torch.distributed.is_available(), "requires distributed")
    def test_unsupported_types_prune_unless_a_guard_reads_them(self):
        # A c10d Backend is not a ProcessGroup, so an unguarded one failed the
        # dump instead of pruning to the sentinel; a Python subclass of the C++
        # Backend (the backend extension point) cannot be pickled either. A
        # GUARDED unsupported value (a TYPE_MATCH on a stream local, a
        # FAKE_SCRIPT_TYPE_MATCH on a process-group local) must not prune, or
        # the rebuilt guard compares against the sentinel forever: it
        # is refused by name, and pickle_guards_state re-raises that
        # PackageError unchanged as the bypass reason.
        from torch._C._distributed_c10d import Backend, ProcessGroup
        from torch.distributed._backends.fake import FakeProcessGroup

        pg = FakeProcessGroup._create_internal(0, world_size=2)
        self.assertIsInstance(pg, Backend)
        self.assertNotIsInstance(pg, ProcessGroup)
        referent = _ModuleWithDtypeAttr()
        objs = (
            pg,
            Backend(0, 1),
            _PyBackend(),
            ProcessGroup(0, 1),
            torch.Stream(device="cpu"),
        )
        for obj in (*objs, weakref.ref(referent)):
            with self.subTest(type(obj).__name__):
                buf = io.BytesIO()
                GuardsStatePickler({}, {}, {}, {}, buf).dump({"o": obj})
                self.assertIsInstance(load_guards_state(buf.getvalue())["o"], _Missing)
                graph = types.SimpleNamespace(
                    **_PRUNING_GRAPH_DEFAULTS,
                    guards=[],
                    local_scope={"o": obj},
                    global_scope={},
                    guard_on_key_order=set(),
                )
                builder = types.SimpleNamespace(
                    guard_tree_values={id(obj): obj}, value_guarded_containers={}
                )
                with self.assertRaisesRegex(
                    PackageError,
                    f"^a guard reads a {type(obj).__name__}, which cannot be",
                ):
                    pickle_guards_state(
                        types.SimpleNamespace(output_graph=graph), builder
                    )

    def test_reduce_handles_an_empty_cell_reached_directly(self):
        # reducer_override's CellType branch read cell_contents unguarded and
        # raised ValueError out of the pickler for an empty cell. Pickler-level
        # because a guard cannot root at a raw cell through a capture:
        # CLOSURE_MATCH is in UNSUPPORTED_SERIALIZATION_GUARD_TYPES.
        empty = [c for c in EMPTY_CELL_WRAPPED.__closure__ if _cell_is_empty(c)]
        self.assertEqual(len(empty), 1)
        buf = io.BytesIO()
        GuardsStatePickler({}, {}, {}, {}, buf).dump({"cell": empty[0]})
        self.assertTrue(_cell_is_empty(load_guards_state(buf.getvalue())["cell"]))

    def test_reduce_lock_type(self):
        lock_type = type(threading.Lock())
        buf = io.BytesIO()
        GuardsStatePickler({}, {}, {}, {}, buf).dump(lock_type)
        self.assertIs(load_guards_state(buf.getvalue()), lock_type)

    @parametrize("reported_type", [list, getattr(builtins, "frozendict", dict)])
    def test_reduce_dict_keys_type(self, reported_type):
        self.assertEqual(list(GuardsStatePickler._unpickle_dict_keys(["a"])), ["a"])
        d = type("Mapping", (dict,), {"__class__": reported_type})()
        self.assertIs(gc.get_referents(GuardsStatePickler._unpickle_dict_keys(d))[0], d)
        dict_keys = type({}.keys())
        buf = io.BytesIO()
        GuardsStatePickler({}, {}, {}, {}, buf).dump({"t": dict_keys})
        self.assertIs(load_guards_state(buf.getvalue())["t"], dict_keys)

    def test_rebuilt_function_keeps_an_empty_closure_cell(self):
        # A by-value rebuild of an fqn-mismatched wrapper carries its cells
        # through FunctionPicklerBase._reduce_cell, so an EMPTY cell has to come
        # back empty: a cell holding a sentinel reads as an assigned variable.
        wrapped = EMPTY_CELL_WRAPPED
        empty = [i for i, c in enumerate(wrapped.__closure__) if _cell_is_empty(c)]
        self.assertEqual(len(empty), 1)
        buf = io.BytesIO()
        GuardsStatePickler({id(wrapped): wrapped}, {}, {}, {}, buf).dump(
            {"fn": wrapped}
        )
        out = load_guards_state(buf.getvalue())["fn"]
        self.assertTrue(_cell_is_empty(out.__closure__[empty[0]]))

    def test_reduce_keeps_the_function_dict_key_set(self):
        # __dict__ must round-trip with its key set intact: an unguarded value
        # prunes to _Missing IN PLACE, exactly like the sibling containers
        # (__defaults__/__kwdefaults__/__annotations__). Dropping the key
        # instead shrinks the dict, so a guard reading its shape rebakes against
        # the smaller dict at load and never matches again. See the attributes
        # branch in _reduce_function_by_value.
        def base(x):
            return x

        base.tag = 2.0  # guarded
        base.cache = threading.Lock()  # unpicklable and unguarded
        buf = io.BytesIO()
        gtv = {id(base): base, id(base.tag): base.tag}
        GuardsStatePickler(gtv, {}, {}, {}, buf).dump({"fn": base})
        out = load_guards_state(buf.getvalue())["fn"]
        self.assertEqual(set(out.__dict__), {"tag", "cache"})
        self.assertEqual(out.__dict__["tag"], 2.0)
        self.assertIsInstance(out.__dict__["cache"], _Missing)

    def test_a_whole_tuple_guard_keeps_defaults_verbatim(self):
        # An EQUALS_MATCH on the __defaults__ tuple rebakes its constant from the
        # rebuilt function at load, so the tuple comes back whole even though an
        # unguarded sibling sits beside a guarded element (a call-site default
        # binding next to `f.__defaults__ == (...)` is ordinary code).
        def base(x, a=Inputs(1, 2), b=Inputs(3, 4)):
            return x

        d = base.__defaults__
        gtv = {id(base): base, id(d): d, id(d[1]): d[1]}
        buf = io.BytesIO()
        pickler = GuardsStatePickler(gtv, {}, {}, {id(d): d}, buf)
        pickler.dump({"fn": base})
        out = load_guards_state(buf.getvalue())["fn"]
        self.assertIsInstance(out.__defaults__[0], Inputs)
        self.assertIsInstance(out.__defaults__[1], Inputs)

    def test_a_recorded_tuple_is_kept_verbatim_without_a_tree_entry(self):
        # The recording alone decides a plain tuple. An EQUALS_MATCH registers
        # the value it reads, so a recorded tuple is in guard_tree_values too;
        # omitting it here is what tells the rule from the older two-step one,
        # whose prune of a guarded tuple would be a silent forever-miss.
        def base(x, a=Inputs(1, 2)):
            return x

        d = base.__defaults__
        buf = io.BytesIO()
        GuardsStatePickler({id(base): base}, {}, {}, {id(d): d}, buf).dump({"fn": base})
        out = load_guards_state(buf.getvalue())["fn"]
        self.assertIsInstance(out.__defaults__[0], Inputs)

    def test_a_length_guarded_tuple_is_pruned_per_value(self):
        # A tuple registered without a value guard (what bind_args installs on
        # __defaults__ for any called function with a positional default) is
        # pruned per value: its unguarded elements are dropped, the guarded one
        # and the length survive.
        def base(x, a=Inputs(1, 2), b=Inputs(3, 4)):
            return x

        d = base.__defaults__
        gtv = {id(base): base, id(d): d, id(d[1]): d[1]}
        buf = io.BytesIO()
        GuardsStatePickler(gtv, {}, {}, {}, buf).dump({"fn": base})
        out = load_guards_state(buf.getvalue())["fn"]
        self.assertIsInstance(out.__defaults__[0], _Missing)
        self.assertIsInstance(out.__defaults__[1], Inputs)

    def test_a_container_subclass_stays_verbatim(self):
        # A dict/tuple subclass is carried whole whenever it is kept: its type
        # must survive for the guard reading the slot, so its values are not
        # pruned either.
        def base(x, *, a=Inputs(1, 2), b=Inputs(3, 4)):
            return x

        base.__kwdefaults__ = collections.OrderedDict(base.__kwdefaults__)
        kw = base.__kwdefaults__
        gtv = {id(base): base, id(kw): kw, id(kw["b"]): kw["b"]}
        buf = io.BytesIO()
        GuardsStatePickler(gtv, {}, {}, {}, buf).dump({"fn": base})
        out = load_guards_state(buf.getvalue())["fn"]
        self.assertIs(type(out.__kwdefaults__), collections.OrderedDict)
        self.assertIsInstance(out.__kwdefaults__["a"], Inputs)

    def test_rebuilt_functions_keep_a_shared_closure_cell_shared(self):
        # Two fqn-mismatched functions (wraps wrappers, so the guard_tree_values
        # gate is what carries them; a <locals> pair never consults it) closing
        # over one variable must still share the cell after reload; rebuilding
        # every cell silently unshares them.
        a, b = SHARED_CELL_WRAPPED_A, SHARED_CELL_WRAPPED_B
        self.assertIs(a.__closure__[0], b.__closure__[0])
        buf = io.BytesIO()
        cell = a.__closure__[0]
        gtv = {id(a): a, id(b): b, id(cell.cell_contents): cell.cell_contents}
        pickler = GuardsStatePickler(gtv, {}, {}, {}, buf)
        pickler.dump({"a": a, "b": b})
        out = load_guards_state(buf.getvalue())
        self.assertIs(out["a"].__closure__[0], out["b"].__closure__[0])
        # The gate carried the cell's contents rather than pruning them.
        self.assertNotIsInstance(out["a"].__closure__[0].cell_contents, _Missing)

    def test_rebuilt_locals_function_keeps_its_name(self):
        # The old <locals> rebuild passed __qualname__ where FunctionType wants
        # __name__, so a reloaded local function reported "outer.<locals>.f" as
        # its __name__.
        def outer():
            def f(x):
                return x

            return f

        fn = outer()
        buf = io.BytesIO()
        GuardsStatePickler({}, {}, {}, {}, buf).dump({"fn": fn})
        out = load_guards_state(buf.getvalue())["fn"]
        self.assertEqual((out.__name__, out.__qualname__), ("f", fn.__qualname__))

    def test_rebuilt_wrapper_is_scoped_to_the_module_that_compiled_it(self):
        # functools.wraps copies __module__ from the wrappee, but the wrapper's
        # body reads the decorator module's globals. A rebuild that imported
        # __module__ handed it the wrappee's dict; the compile scope travels
        # separately so the rebuilt function's __globals__ is the decorator's.
        deco_mod = types.ModuleType("_guard_deco_mod_for_scope_test")
        deco_mod.SCALE = 100
        exec(
            "import functools\n"
            "def deco(f):\n"
            "    @functools.wraps(f)\n"
            "    def wrapper(x):\n"
            "        return f(x) * SCALE\n"
            "    return wrapper\n",
            deco_mod.__dict__,
        )
        sys.modules[deco_mod.__name__] = deco_mod
        self.addCleanup(sys.modules.pop, deco_mod.__name__, None)
        fn = deco_mod.deco(global_func)
        self.assertEqual(fn.__module__, __name__)
        buf = io.BytesIO()
        # global_func is registered so the closure cell holding it is kept and
        # the rebuilt wrapper can be CALLED (the guard pickler never does).
        gtv = {id(fn): fn, id(global_func): global_func}
        GuardsStatePickler(gtv, {}, {}, {}, buf).dump({"fn": fn})
        out = load_guards_state(buf.getvalue())["fn"]
        self.assertIs(out.__globals__, deco_mod.__dict__)
        self.assertEqual(out.__module__, __name__)
        # SCALE resolves through the decorator module; __module__'s dict has none.
        self.assertEqual(out(1), (1 + 1) * 100)

    def test_reduce_restores_a_non_str_module(self):
        # Dynamo cannot trace a function whose __module__ is not a str (its
        # trace rules split it), so this is pickler-level: a decorator can still
        # leave one behind, and the reducer must neither TypeError on
        # `__module__ in sys.modules` (an unhashable value would) nor drop the
        # value it restores.
        fn = types.FunctionType(global_func.__code__, globals(), "global_func")
        fn.__module__ = ["not", "a", "module"]
        buf = io.BytesIO()
        GuardsStatePickler({id(fn): fn}, {}, {}, {}, buf).dump({"fn": fn})
        out = load_guards_state(buf.getvalue())["fn"]
        self.assertEqual(out.__module__, ["not", "a", "module"])
        # A non-str __module__ still has a compile scope, and that is what the
        # rebuilt function gets as its globals.
        self.assertIs(out.__globals__, globals())

    def test_fqn_resolves_only_when_pickle_by_name_lands_on_the_function(self):
        # The shared test behind "rebuild from the code object or not": True
        # only when importing __module__ and walking __qualname__ gets this
        # exact object back, which is what pickle's by-reference path does.
        resolves = GuardsStatePickler._fqn_resolves
        self.assertTrue(resolves(global_func))
        self.assertTrue(resolves(PlainMethods.add))  # a dotted qualname walk

        def local_fn(x):
            return x

        wrapper = functools.wraps(global_func)(lambda x: global_func(x))
        self.assertEqual(
            (wrapper.__module__, wrapper.__qualname__), (__name__, "global_func")
        )
        renamed = types.FunctionType(global_func.__code__, globals(), "global_func")
        renamed.__qualname__ = "no_such_name"
        exec_fn = types.FunctionType(
            global_func.__code__, {"__name__": "_not_in_sys_modules"}, "global_func"
        )
        odd = types.FunctionType(global_func.__code__, globals(), "global_func")
        odd.__module__ = ["not", "a", "module"]  # unhashable: must not TypeError
        walks = types.FunctionType(global_func.__code__, globals(), "global_func")
        walks.__qualname__ = "PlainMethods.<locals>.f"
        # The walk alone would land on `walks`; the <locals> component is
        # refused before it, as pickle refuses it.
        setattr(PlainMethods, "<locals>", types.SimpleNamespace(f=walks))
        self.addCleanup(delattr, PlainMethods, "<locals>")
        # The oracle is pickle itself: every False case fails a by-reference
        # dump. save_global replaces the import/lookup failure with a
        # PicklingError; the C pickler raises a bare AttributeError for a
        # <locals> name below 3.14 and PicklingError from 3.14 on, and from 3.14
        # on lets the import's TypeError through for a non-str __module__.
        new_pickle = sys.version_info >= (3, 14)
        locals_exc = pickle.PicklingError if new_pickle else AttributeError
        unhashable_exc = TypeError if new_pickle else pickle.PicklingError
        cases = {
            "locals": (local_fn, locals_exc),
            "locals_component_that_walks": (walks, locals_exc),
            "wraps_wrapper": (wrapper, pickle.PicklingError),
            "bad_qualname": (renamed, pickle.PicklingError),
            "module_not_imported": (exec_fn, pickle.PicklingError),
            "unhashable_module": (odd, unhashable_exc),
        }
        for case, (fn, exc) in cases.items():
            with self.subTest(case=case):
                self.assertFalse(resolves(fn))
                with self.assertRaises(exc):
                    pickle.dumps(fn)

    def test_pruned_shared_closure_cell_stays_shared(self):
        # An unguarded shared cell prunes to a single _Missing cell, and the two
        # functions closing over it must still share that one pruned cell;
        # _prune_cell memoizes by the original cell's id. Rebuilding a fresh
        # pruned cell per function would silently unshare them. See _prune_cell.
        def outer():
            shared = UnpicklableDefault()

            def a():
                return shared

            def b():
                return shared

            return a, b

        a, b = outer()
        self.assertIs(a.__closure__[0], b.__closure__[0])
        buf = io.BytesIO()
        # Only the functions are rooted; the shared cell and its contents are
        # omitted from guard_tree_values, so the cell is pruned.
        gtv = {id(a): a, id(b): b}
        GuardsStatePickler(gtv, {}, {}, {}, buf).dump({"a": a, "b": b})
        out = load_guards_state(buf.getvalue())
        self.assertIsInstance(out["a"].__closure__[0].cell_contents, _Missing)
        self.assertIs(out["a"].__closure__[0], out["b"].__closure__[0])

    def test_snapshot_globals_function_preserves_module(self):
        # A wraps wrapper's __module__ is the wrappee's, not the snapshot's
        # __name__, so FunctionType's derivation from the scope is wrong and
        # the recorded value has to be restored; see _build_function. The
        # wrapper is also an item of its own module snapshot, so it is built
        # while the dict is still loading.
        fn = WRAPPED_FROM_OTHER_MODULE
        self.assertEqual(fn.__module__, torch._dynamo.testing.__name__)
        buf = io.BytesIO()
        g = fn.__globals__
        # The wrapper is defined in THIS file, so g is the test module's own
        # globals: run directly the module is __main__, whose __builtins__ is the
        # builtins module, not builtins.__dict__ as an imported module's would
        # be. Either way the slot must come back as whatever it was; the shrink
        # itself is pinned by
        # test_snapshot_of_an_unguarded_builtins_dict_stays_a_dict.
        live_builtins = g["__builtins__"]
        gtv = {id(fn): fn, id(g): g}
        pickler = GuardsStatePickler(gtv, {}, {}, {}, buf)
        pickler.dump(fn)
        out = load_guards_state(buf.getvalue())
        self.assertEqual(out.__module__, torch._dynamo.testing.__name__)
        self.assertEqual(out.__globals__["__name__"], __name__)
        # The builtins entry comes back by reference, not as a copy: a guard
        # that walked through the slot rebakes against the loading process's own
        # builtins either way.
        self.assertIs(out.__globals__["__builtins__"], live_builtins)
        # And the state really did arrive, so a guard on the scope's shape
        # (DICT_KEYS_MATCH, len) still sees the module it was captured from. Not
        # a key-set equality: this is the test module's live globals, and a
        # CleanupHook popping a __compiled_fn_N key out of it would fail the
        # comparison without the contract having broken.
        for name in ("global_func", "OTHER_MODULE_CONST", "WRAPPED_FROM_OTHER_MODULE"):
            self.assertIn(name, out.__globals__)

    def test_snapshot_survives_a_cleanup_hook_pop_during_the_loop(self):
        # A CleanupHook fires from a weakref callback, so it can pop a name
        # Dynamo installed out of a traced module's dict between two iterations
        # of the snapshot loop, where iterating the live dict raised
        # RuntimeError. The pop below is a real hook; only its timing is
        # forced, since in production it depends on where the process-wide GC
        # counter stands when the dump begins.
        scope = {"__name__": "_scope_popped_mid_snapshot", "X": 1, "Y": 2}
        fn = types.FunctionType(global_func.__code__, scope, "global_func")
        hook = CleanupHook.create(scope, "__compiled_fn_0", global_func)
        unpatched = GuardsStatePickler._prune
        popped = False

        def prune(pickler, value, reason):
            nonlocal popped
            if reason == "unguarded function global" and not popped:
                popped = True
                hook()
            return unpatched(pickler, value, reason)

        buf = io.BytesIO()
        with mock.patch.object(GuardsStatePickler, "_prune", prune):
            GuardsStatePickler({id(fn): fn, id(scope): scope}, {}, {}, {}, buf).dump(fn)
        self.assertNotIn("__compiled_fn_0", scope)
        # The snapshot's key set is the live dict's as of loop entry, which is
        # what a guard on the scope's shape was baked against.
        self.assertIn("__compiled_fn_0", load_guards_state(buf.getvalue()).__globals__)

    def test_snapshot_of_a_scope_without_builtins_stays_without(self):
        # A hand-built globals dict may lack __builtins__ (FunctionType reads
        # the key, never writes it); the snapshot must not add one, or a guard
        # on the dict's shape would compare a key the live dict does not have.
        scope = {"__name__": "_scope_without_builtins", "X": 1}
        fn = types.FunctionType(global_func.__code__, scope, "global_func")
        buf = io.BytesIO()
        GuardsStatePickler({id(fn): fn, id(scope): scope}, {}, {}, {}, buf).dump(fn)
        out = load_guards_state(buf.getvalue())
        self.assertNotIn("__builtins__", out.__globals__)
        self.assertEqual(set(out.__globals__), set(scope))

    def test_snapshot_of_an_unguarded_builtins_dict_stays_a_dict(self):
        # The exemption does not depend on the registration: a scope whose
        # __builtins__ no guard read still comes back the live dict, since
        # FunctionType and a guard walking the slot both read it as one.
        scope = {"__name__": "_scope_with_builtins", "__builtins__": builtins.__dict__}
        fn = types.FunctionType(global_func.__code__, scope, "global_func")
        buf = io.BytesIO()
        GuardsStatePickler({id(fn): fn, id(scope): scope}, {}, {}, {}, buf).dump(fn)
        out = load_guards_state(buf.getvalue())
        # By reference, which no copy could be: carrying the dict whole puts
        # the dump of this scope alone at ~6 KB.
        self.assertIs(out.__globals__["__builtins__"], builtins.__dict__)

    def test_snapshot_exempts_the_builtins_dict_under_dynamos_own_alias(self):
        # A traced module's own globals hold builtins.__dict__ twice: under
        # __builtins__ and under the __builtins_dict___N Dynamo installs, the
        # same object. The exemption is on the value, so both travel by
        # reference; keying it on the name would carry the alias as a ~6 KB copy.
        scope = {
            "__name__": "_scope_with_builtins_alias",
            "__builtins__": builtins.__dict__,
            "__builtins_dict___0": builtins.__dict__,
        }
        fn = types.FunctionType(global_func.__code__, scope, "global_func")
        gtv = {id(fn): fn, id(scope): scope, id(builtins.__dict__): builtins.__dict__}
        buf = io.BytesIO()
        GuardsStatePickler(gtv, {}, {}, {}, buf).dump(fn)
        out = load_guards_state(buf.getvalue())
        self.assertIs(out.__globals__["__builtins_dict___0"], builtins.__dict__)

    def test_snapshot_keeps_the_save_time_value_of_a_guarded_global(self):
        # The guard is baked from the value the compile saw; a rebuild that
        # shares the live module dict would silently accept whatever the
        # global holds at load instead.
        global FQN_MISMATCH_GLOBAL
        fn = WRAPPED_FROM_OTHER_MODULE
        g = fn.__globals__
        buf = io.BytesIO()
        GuardsStatePickler({id(fn): fn, id(g): g}, {}, {}, {}, buf).dump(fn)
        FQN_MISMATCH_GLOBAL = 3
        try:
            out = load_guards_state(buf.getvalue())
            self.assertEqual(out.__globals__["FQN_MISMATCH_GLOBAL"], 2)
            self.assertIsNot(out.__globals__, g)
        finally:
            FQN_MISMATCH_GLOBAL = 2

    def test_functions_sharing_a_module_dict_share_the_rebuilt_scope(self):
        # Two module-scope wrappers are items of their own module snapshot, so
        # one of them is rebuilt while the snapshot is still loading. The scope
        # is a reduce ARGUMENT shared by both, so the nested one still sees the
        # complete dict once the load finishes; as pickle STATE it would have
        # been a copy of the half-loaded dict, empty for the nested function.
        a, b = MODULE_SCOPE_WRAPPED_A, MODULE_SCOPE_WRAPPED_B
        g = a.__globals__
        gtv = {id(a): a, id(b): b, id(g): g}
        buf = io.BytesIO()
        GuardsStatePickler(gtv, {}, {}, {}, buf).dump({"a": a, "b": b})
        out = load_guards_state(buf.getvalue())
        self.assertIs(out["a"].__globals__, out["b"].__globals__)
        # Complete rather than the half-loaded copy, and not a key-set equality
        # against the live dict, which a CleanupHook pop would flip.
        for name in ("__name__", "global_func", "MODULE_SCOPE_CONST"):
            self.assertIn(name, out["b"].__globals__)
        self.assertIs(out["a"].__globals__["MODULE_SCOPE_WRAPPED_A"], out["a"])
        self.assertIs(out["b"].__globals__["MODULE_SCOPE_WRAPPED_B"], out["b"])

    def test_globals_snapshot_is_built_once_per_module_dict(self):
        # The snapshot prunes a whole module dict. Building one per function
        # grew the payload with functions x globals; built once, pickle
        # memoizes it and a second function adds a reference, not a copy.
        def make():
            def fn():
                return MODULE_SCOPE_CONST

            return fn

        fns = [make() for _ in range(8)]
        g = globals()

        def dump_size(chosen):
            gtv = {id(fn): fn for fn in chosen}
            gtv[id(g)] = g
            buf = io.BytesIO()
            pickler = GuardsStatePickler(gtv, {}, {}, {}, buf)
            pickler.dump(chosen)
            self.assertEqual(len(pickler._globals_snapshots), 1)
            return len(buf.getvalue())

        # Each extra function still costs its own reduce record, but eight of
        # them together must cost less than one more copy of the scope.
        one = dump_size(fns[:1])
        self.assertLess(dump_size(fns) - one, one // 2)

    def test_locals_function_prunes_unguarded_values(self):
        # A <locals> function is rebuilt by value too, and used to carry its
        # defaults and closure verbatim: one unpicklable unguarded neighbour
        # bypassed the whole package. Pruning has to keep the signature's
        # shape -- defaults length, kwdefaults keys -- so a guard reading the
        # structure rather than the values still rebuilds against it.
        def outer():
            captured = UnpicklableDefault()

            def inner(x, unused=UnpicklableDefault(), *, kw=UnpicklableDefault()):
                return x, captured

            return inner

        fn = outer()
        buf = io.BytesIO()
        GuardsStatePickler({}, {}, {}, {}, buf).dump({"fn": fn})
        out = load_guards_state(buf.getvalue())["fn"]
        self.assertIsInstance(out.__defaults__[0], _Missing)
        self.assertIsInstance(out.__kwdefaults__["kw"], _Missing)
        self.assertIsInstance(out.__closure__[0].cell_contents, _Missing)

    def test_unguarded_fqn_mismatched_function_is_pruned(self):
        # Rebuilding by value is only for functions a guard is rooted at; an
        # unguarded one stays a sentinel, so widening the set of rebuilt
        # functions does not drag their neighbourhoods into the pickle.
        inner = DecoratedForwardModule.forward.__wrapped__
        buf = io.BytesIO()
        GuardsStatePickler({}, {}, {}, {}, buf).dump({"fn": inner})
        self.assertIsInstance(load_guards_state(buf.getvalue())["fn"], _Missing)

    def test_snapshot_globals_share_one_missing_sentinel(self):
        # A globals snapshot prunes a whole module dict; a fresh _Missing per
        # pruned value bloated the pickle with thousands of identical
        # sentinels, none shared even across snapshots in the same pickle.
        a, b = MODULE_SCOPE_WRAPPED_A, MODULE_SCOPE_WRAPPED_B
        g = a.__globals__
        gtv = {id(a): a, id(b): b, id(g): g}
        buf = io.BytesIO()
        GuardsStatePickler(gtv, {}, {}, {}, buf).dump({"a": a, "b": b})
        out = load_guards_state(buf.getvalue())
        sentinels = {
            id(v)
            for fn in out.values()
            for v in fn.__globals__.values()
            if isinstance(v, _Missing)
        }
        self.assertEqual(len(sentinels), 1)

    def test_reduce_keeps_a_none_valued_cell(self):
        # None is a value, not an empty cell; see
        # FunctionPicklerBase._set_cell_contents. None is a literal, so the cell
        # is carried without any guard registering it.
        def outer():
            scale = None

            def inner():
                return scale

            return inner

        fn = outer()
        buf = io.BytesIO()
        GuardsStatePickler({}, {}, {}, {}, buf).dump({"fn": fn})
        out = load_guards_state(buf.getvalue())["fn"]
        self.assertFalse(_cell_is_empty(out.__closure__[0]))
        self.assertIsNone(out())

    def test_reduce_preserves_a_self_referential_cell(self):
        # A recursive local function's cell holds the function itself. With the
        # contents as a reduce ARGUMENT, fn -> __closure__ -> cell -> fn recursed
        # until the pickler overflowed (a package bypass); as STATE the cell is
        # memoized before its contents, so the cycle terminates.
        def outer():
            def fact(n):
                return 1 if n <= 1 else n * fact(n - 1)

            return fact

        fn = outer()
        buf = io.BytesIO()
        # The cell's contents is fn itself, which is kept, so the cell is carried.
        GuardsStatePickler({id(fn): fn}, {}, {}, {}, buf).dump({"fn": fn})
        out = load_guards_state(buf.getvalue())["fn"]
        self.assertIs(out.__closure__[0].cell_contents, out)
        self.assertEqual(out(5), 120)

    @unittest.skipIf(sys.version_info < (3, 12), "PEP 695 generic functions")
    def test_reduce_prunes_unguarded_type_params(self):
        # A generic function's __type_params__ holds TypeVars that do not pickle
        # (pickle resolves them by name as typing.T and refuses), and
        # functools.wraps copies __type_params__ onto every wrapper of a
        # generic, so an unguarded one is pruned rather than failing the dump.
        ns: dict[str, Any] = {}
        exec("def gen[T](x: T):\n    return x\n", ns)
        gen = ns["gen"]
        buf = io.BytesIO()
        GuardsStatePickler({id(gen): gen}, {}, {}, {}, buf).dump({"fn": gen})
        out = load_guards_state(buf.getvalue())["fn"]
        self.assertEqual(len(out.__type_params__), 1)
        self.assertIsInstance(out.__type_params__[0], _Missing)

    def test_a_raising_annotation_read_drops_the_set_but_not_a_recursion_error(self):
        # The reducer's policy for a read that raises, which on 3.14 is the
        # FORWARDREF read hitting an annotation that does real work outside a
        # name lookup (the rule is in _reduce_function_by_value). The read
        # itself is dead code below 3.14 and only one CI job runs a 3.14 shard,
        # so patch the read: an expression that raises drops the set, since the
        # prune makes the slot optional, while a RecursionError is the dump's
        # own limit, which pickle_guards_state reports as a bypass, so it must
        # not become an empty set. The real read is exercised by the 3.14-only
        # test below.
        def fn(x: int) -> int:
            return x

        exc: Exception = TypeError("Cannot stringify annotation")

        def raising_read(obj, *, evaluate=False):
            raise exc

        read = staticmethod(raising_read)
        with mock.patch.object(GuardsStatePickler, "_read_raw_annotations", read):
            buf = io.BytesIO()
            with self.assertLogs("torch._dynamo.guards", level="DEBUG") as logs:
                GuardsStatePickler({id(fn): fn}, {}, {}, {}, buf).dump({"fn": fn})
            log_lines = logs.output
            self.assertTrue(
                any("dropping the annotations" in line for line in log_lines)
            )
            exc = RecursionError("maximum recursion depth exceeded")
            with self.assertRaisesRegex(RecursionError, "maximum recursion depth"):
                GuardsStatePickler({id(fn): fn}, {}, {}, {}, io.BytesIO()).dump(fn)
        out = load_guards_state(buf.getvalue())["fn"]
        self.assertEqual(out.__annotations__, {})
        self.assertEqual(out(3), 3)

    @unittest.skipIf(sys.version_info < (3, 14), "PEP 649 lazy annotations are 3.14+")
    def test_reduce_prunes_an_unresolvable_annotation_and_drops_a_raising_one(self):
        # On 3.14 reading __annotations__ evaluates them lazily and raises
        # NameError for a name that is not defined at read time (one written for
        # TYPE_CHECKING, say); the FORWARDREF read hands back a proxy instead,
        # which is unguarded and pruned, so the dump neither raises nor fails on
        # the proxy. An annotation that formats a proxy in an f-string raises
        # (the proxy refuses __format__); that is caught and drops the set.
        ns = {"__name__": __name__}
        exec(
            "def outer():\n"
            "    def inner(x: OnlyUnderTypeChecking, y: int) -> int:\n"
            "        return y\n"
            "    def odd(x: f'{Missing}'):\n"
            "        return x\n"
            "    return inner, odd\n",
            ns,
        )
        inner, odd = ns["outer"]()
        # Pin the fixture: every unguarded annotation prunes to _Missing, so the
        # assertion below reads the same whether x came back a proxy or resolved.
        with self.assertRaisesRegex(NameError, "OnlyUnderTypeChecking"):
            inner.__annotations__
        buf = io.BytesIO()
        GuardsStatePickler({id(inner): inner, id(odd): odd}, {}, {}, {}, buf).dump(
            {"inner": inner, "odd": odd}
        )
        out = load_guards_state(buf.getvalue())
        self.assertIsInstance(out["inner"].__annotations__["x"], _Missing)
        self.assertEqual(out["inner"](1, 2), 2)
        self.assertEqual(out["odd"].__annotations__, {})

    def test_reduce_restores_a_manually_set_type_params(self):
        # __type_params__ can be assigned on any version. Below 3.12 it lives in
        # __dict__, so the carried __dict__ and the reducer's type_params both
        # hold it and the assignment order in _apply_function_state decides which
        # wins; on 3.12+ it is a slot and must not leak into __dict__.
        def fn(x):
            return x

        fn.__type_params__ = (int,)
        buf = io.BytesIO()
        GuardsStatePickler({id(fn): fn, id(int): int}, {}, {}, {}, buf).dump({"fn": fn})
        out = load_guards_state(buf.getvalue())["fn"]
        self.assertEqual(out.__type_params__, (int,))
        if sys.version_info >= (3, 12):
            self.assertNotIn("__type_params__", out.__dict__)

    def test_reduce_prunes_in_place_beside_a_kept_default(self):
        # A kept element beside pruned siblings stays at its index/key, so a
        # guard on a default's VALUE reads the right slot after reload.
        def base(
            x,
            a=UnpicklableDefault(),
            b=Inputs(1, 2),
            *,
            c=UnpicklableDefault(),
            d=Inputs(3, 4),
        ):
            return x

        d, kw = base.__defaults__, base.__kwdefaults__
        gtv = {id(base): base, id(d[1]): d[1], id(kw["d"]): kw["d"]}
        buf = io.BytesIO()
        GuardsStatePickler(gtv, {}, {}, {}, buf).dump({"fn": base})
        out = load_guards_state(buf.getvalue())["fn"]
        self.assertIsInstance(out.__defaults__[0], _Missing)
        self.assertIsInstance(out.__defaults__[1], Inputs)
        self.assertIsInstance(out.__kwdefaults__["c"], _Missing)
        self.assertIsInstance(out.__kwdefaults__["d"], Inputs)

    def test_reduce_sentinels_an_unpicklable_annotation(self):
        # An annotation nothing guards can be an unpicklable local class; it must
        # be pruned to a sentinel rather than fail the whole dump (which silently
        # bypasses the package). Pruning is selective: an annotation some guard
        # reads is carried through verbatim, only the unguarded one sentinels.
        class Local:
            pass

        def fn(x, y):
            return x

        fn.__annotations__ = {"x": Local, "y": int}
        buf = io.BytesIO()
        GuardsStatePickler({id(int): int}, {}, {}, {}, buf).dump({"fn": fn})
        out = load_guards_state(buf.getvalue())["fn"]
        self.assertIsInstance(out.__annotations__["x"], _Missing)
        self.assertIs(out.__annotations__["y"], int)

    def test_reduce_sentinels_an_unpicklable_doc(self):
        # __doc__ prunes like an annotation: a doc no guard reads can be an
        # unpicklable object (here a lock reassigned onto __doc__), so it must
        # sentinel rather than fail the whole dump. A guarded doc is carried
        # through verbatim -- see test_guard_rooted_at_wrapper_preserves_copied_doc.
        def fn(x):
            return x

        fn.__doc__ = threading.Lock()
        buf = io.BytesIO()
        GuardsStatePickler({}, {}, {}, {}, buf).dump({"fn": fn})
        out = load_guards_state(buf.getvalue())["fn"]
        self.assertIsInstance(out.__doc__, _Missing)

    def test_function_reaching_itself_through_its_dict(self):
        # wrapper.me = wrapper, and wrapper is its own free variable; identity
        # has to survive the round trip through both.
        w = SELF_REFERENCING_WRAPPED
        cell = [i for i, c in enumerate(w.__closure__) if c.cell_contents is w]
        self.assertEqual(len(cell), 1)
        buf = io.BytesIO()
        # __dict__ is not kept, so the cycle runs through a REBUILT dict; `me`
        # survives pruning because its value, w, is kept.
        GuardsStatePickler({id(w): w}, {}, {}, {}, buf).dump({"w": w})
        out = load_guards_state(buf.getvalue())["w"]
        self.assertIs(out.me, out)
        self.assertIs(out.__closure__[cell[0]].cell_contents, out)

    def test_bound_method_under_a_name_self_lacks(self):
        # types.MethodType can bind a function under a name self has no
        # attribute for. _reduce_bound_method looked that name up unguarded,
        # and the AttributeError bypassed the package instead of carrying the
        # function and self explicitly.
        m = types.MethodType(global_add, Inputs(1, 2))
        self.assertFalse(hasattr(m.__self__, "global_add"))
        buf = io.BytesIO()
        GuardsStatePickler({}, {}, {}, {}, buf).dump({"m": m})
        out = load_guards_state(buf.getvalue())["m"]
        self.assertIs(out.__func__, global_add)
        self.assertIsInstance(out.__self__, Inputs)

    def test_bound_method_under_a_slot_name(self):
        # A method bound under a __slots__ member-descriptor name: getattr(self,
        # name) hands back the raw function stored in the slot, not a bound
        # method, so pickle's default reconstruction would load a function where
        # a method was. _reduce_bound_method carries the function and self
        # explicitly; that also covers a slot holding a self-bound method, whose
        # cycle means the slot is restored only after the method is rebuilt.
        obj = SlottedByName()
        obj.global_add = global_add
        m = types.MethodType(global_add, obj)
        buf = io.BytesIO()
        GuardsStatePickler({}, {}, {}, {}, buf).dump({"m": m})
        out = load_guards_state(buf.getvalue())["m"]
        self.assertIs(out.__func__, global_add)
        self.assertIsInstance(out.__self__, SlottedByName)

    def test_bound_method_on_a_getattr_proxy_is_not_probed(self):
        # self defines __getattr__, so probing getattr(self, name) to check
        # resolution would run user code and can recurse. _reduce_bound_method
        # carries the function and self explicitly without reading the instance.
        m = types.MethodType(global_add, GetattrProxy())
        buf = io.BytesIO()
        GetattrProxy.probed.clear()
        GuardsStatePickler({}, {}, {}, {}, buf).dump({"m": m})
        # pickle itself may look protocol names up on the instance (3.10 probes
        # __getstate__), so pin only that the METHOD name was never probed.
        self.assertNotIn("global_add", GetattrProxy.probed)
        out = load_guards_state(buf.getvalue())["m"]
        self.assertIs(out.__func__, global_add)
        self.assertIsInstance(out.__self__, GetattrProxy)

    def test_bound_method_whose_probe_raises_is_carried_explicitly(self):
        # A __getattribute__ override (or a property, or a metaclass
        # __getattr__) can raise anything from the resolution probe; that must
        # fall back to the explicit reduce, not escape the reducer.
        m = types.MethodType(global_add, RaisingProbes())
        pickler = GuardsStatePickler({}, {}, {}, {}, io.BytesIO())
        reduced = pickler._reduce_bound_method(m)
        self.assertIsNotNone(reduced)
        self.assertIs(reduced[1][0], global_add)

    def test_bound_method_the_class_resolves_falls_through(self):
        # A method the class MRO resolves back to, and a classmethod, take
        # pickle's default getattr() reconstruction.
        pickler = GuardsStatePickler({}, {}, {}, {}, io.BytesIO())
        self.assertIsNone(pickler._reduce_bound_method(PlainMethods().add))
        self.assertIsNone(pickler._reduce_bound_method(PlainMethods.make))

    def test_bound_method_over_a_staticmethod_name(self):
        # getattr(self, name) resolves, but to the raw function: pickle's default
        # reconstruction would load a function where a bound method was.
        m = types.MethodType(global_add, StaticHolder())
        buf = io.BytesIO()
        GuardsStatePickler({}, {}, {}, {}, buf).dump({"m": m})
        out = load_guards_state(buf.getvalue())["m"]
        self.assertIsInstance(out, types.MethodType)
        self.assertIs(out.__func__, global_add)

    def test_bound_method_of_a_partial(self):
        # MethodType accepts any callable; a functools.partial has no __name__,
        # so there is nothing to probe and the method is carried explicitly.
        m = types.MethodType(functools.partial(global_add), Inputs(1, 2))
        buf = io.BytesIO()
        GuardsStatePickler({}, {}, {}, {}, buf).dump({"m": m})
        out = load_guards_state(buf.getvalue())["m"]
        self.assertIs(out.__func__.func, global_add)
        self.assertIsInstance(out.__self__, Inputs)

    def test_bound_method_of_a_module_keeps_its_function(self):
        # nn.Module defines __getattr__, so every module method is carried
        # explicitly. That is also what keeps the right function: a module whose
        # class cannot be pickled by reference is rebuilt as a bare nn.Module, on
        # which a getattr() reconstruction would resolve "forward" to
        # nn.Module's own placeholder. The call is what pins that (the
        # placeholder raises NotImplementedError); the two name assertions just
        # record what the rebuild carries, and the name path itself is pinned by
        # test_rebuilt_locals_function_keeps_its_name.
        class Local(torch.nn.Module):
            def forward(self, x):
                return x + 1

        mod = Local()
        buf = io.BytesIO()
        GuardsStatePickler({id(mod): mod}, {}, {}, {}, buf).dump({"m": mod.forward})
        out = load_guards_state(buf.getvalue())["m"]
        self.assertIs(type(out.__self__), torch.nn.Module)
        self.assertEqual(out.__func__.__name__, "forward")
        self.assertEqual(out.__func__.__code__.co_name, "forward")
        self.assertEqual(out(torch.ones(1)), torch.ones(1) + 1)

    def test_bound_method_monkeypatched_onto_a_plain_instance(self):
        # A method stored in the instance __dict__ (a plain receiver: an
        # nn.Module takes the __getattr__ gate first) resolves only after self
        # is restored, so pickle's getattr() reconstruction would miss it; the
        # pair carries it.
        obj = PlainMethods()
        obj.global_add = types.MethodType(global_add, obj)
        buf = io.BytesIO()
        GuardsStatePickler({}, {}, {}, {}, buf).dump({"m": obj.global_add})
        out = load_guards_state(buf.getvalue())["m"]
        self.assertIs(out.__func__, global_add)
        self.assertIs(type(out.__self__), PlainMethods)
        self.assertEqual(out(1), 2)

    def test_bound_method_whose_func_raises_on_name_takes_the_pair(self):
        # __func__ is an arbitrary callable; a proxy whose __getattr__ raises
        # something other than AttributeError for __name__ must not escape the
        # reducer.
        method = types.MethodType(RaisingNameProxy(), PlainMethods())
        buf = io.BytesIO()
        GuardsStatePickler({}, {}, {}, {}, buf).dump({"m": method})
        out = load_guards_state(buf.getvalue())["m"]
        self.assertIs(type(out.__func__), RaisingNameProxy)
        self.assertEqual(out(3), 3)
        # A receiver whose class defines __getattr__ takes the pair at the gate,
        # so the name is never asked for: this pins the read as being BELOW that
        # gate, not merely inside the try.
        RaisingNameProxy.probed.clear()
        method = types.MethodType(RaisingNameProxy(), GetattrProxy())
        buf = io.BytesIO()
        GuardsStatePickler({}, {}, {}, {}, buf).dump({"m": method})
        self.assertNotIn("__name__", RaisingNameProxy.probed)
        out = load_guards_state(buf.getvalue())["m"]
        self.assertIs(type(out.__func__), RaisingNameProxy)
        self.assertIs(type(out.__self__), GetattrProxy)
        self.assertEqual(out(3), 3)


# NB config.patch subclasses the class it decorates, so it has to go outermost:
# instantiate_parametrized_tests deletes the template method it expands, which
# only works on the class that actually defines it.
@torch._dynamo.config.patch({"strict_precompile": True})
@instantiate_parametrized_tests
class TestGuardSerialization(TestGuardSerializationBase):
    @property
    def _saved_scope(self):
        return load_guards_state(self._cached_guards_state).output_graph.local_scope

    def _roundtrip_checks(self, kinds, fn, inputs):
        managers = self._test_serialization(kinds, fn, **inputs)
        check = functools.partial(self._test_check_fn, *managers)
        check(inputs, True)
        return check

    @parametrize("state_type", [dict, PlainDict, None])
    def test_aot_object_state_preserves_reducer_order(self, state_type):
        def fn(x, holder, mapping):
            return x + 10 * holder.cfg.lr + holder.loss.lr + len(mapping)

        calls = []

        def reduce_phase(phase):
            calls.append(phase.lr)
            return _Phase, (phase.lr // 10 * 10 + len(calls),)

        def reduce_attrs(attrs):
            calls.append("attrs")
            return dict, (), None, None, iter(attrs.items())

        if state_type is None:
            holder = _SlottedMappingHolder()
        else:
            holder = DictionaryToken()
            holder.__dict__ = state_type()
        values = (12, 23) if state_type is PlainDict else (11, 22)
        holder.cfg, holder.loss = map(_Phase, values)
        args = (torch.ones(1), holder, {})
        with mock.patch.dict(
            copyreg.dispatch_table, {_Phase: reduce_phase, PlainDict: reduce_attrs}
        ):
            saved = pickle.loads(pickle.dumps(holder))
            self.assertEqual((saved.cfg.lr, saved.loss.lr), values)
            expected_calls = calls.copy()
            calls.clear()
            model = torch.compile(fn, fullgraph=True, backend="eager").aot_compile(
                (args, {})
            )
            payload = type(model).serialize(model).serialized_data
        self.assertEqual(calls, expected_calls)
        loaded = torch.compiler.load_compiled_function(io.BytesIO(payload))
        self.assertEqual(loaded(*args), fn(*args))
        holder.cfg, holder.loss = (
            _Phase(11),
            _Phase(22) if state_type is PlainDict else _Phase(21),
        )
        with self.assertRaisesRegex(RuntimeError, "GuardManager check failed"):
            loaded(*args)

    def test_aot_deque_keeps_reducer_selected_before_sibling(self):
        def fn(x, queue, phase, mapping):
            return x + queue[0] + len(queue) + phase.lr + len(mapping)

        replace_queue = mock.Mock(return_value=(collections.deque, ([99],)))

        def reduce_phase(phase):
            copyreg.pickle(collections.deque, replace_queue)
            return _Phase, (phase.lr,)

        args = (torch.ones(1), collections.deque([1, 2], maxlen=4), _Phase(3), {})
        with mock.patch.dict(copyreg.dispatch_table, {_Phase: reduce_phase}):
            model = torch.compile(fn, fullgraph=True, backend="eager").aot_compile(
                (args, {})
            )
            payload = type(model).serialize(model).serialized_data
        replace_queue.assert_not_called()
        loaded = torch.compiler.load_compiled_function(io.BytesIO(payload))
        self.assertEqual(loaded(*args), fn(*args))
        with self.assertRaisesRegex(RuntimeError, "GuardManager check failed"):
            loaded(args[0], collections.deque([99]), *args[2:])

    def test_aot_callback_cannot_change_preceding_ordered_dict_order(self):
        def fn(x, prior, token):
            return x + prior[next(iter(prior))] + token.lr

        prior = OrderedDict(a=1, b=7)
        token = _Phase(0)

        def reduce_phase(phase):
            prior.move_to_end("a")
            return _Phase, (phase.lr,)

        with mock.patch.dict(copyreg.dispatch_table, {_Phase: reduce_phase}):
            saved, _ = pickle.loads(pickle.dumps((prior, token)))
            self.assertEqual(list(saved), ["a", "b"])
            prior.move_to_end("a", last=False)
            with self.assertRaisesRegex(
                PackageError, "changed previously visited guard state"
            ):
                torch.compile(fn, fullgraph=True, backend="eager").aot_compile(
                    ((torch.ones(1), prior, token), {})
                )

    @parametrize("proxy_first", [False, True])
    @parametrize("custom_copy", [False, True])
    def test_module_attribute_alias_in_proxy_copy(self, proxy_first, custom_copy):
        def proxy_then_module(x, opts, m):
            return m(x) + opts["scale"]

        def module_then_proxy(x, m, opts):
            return m(x) + opts["scale"]

        m = GlobalNestedModule()
        m.token = DictionaryToken(value=3)
        m.cfg = {"token": m.token}
        backing = {"scale": 2, "consumer": _MappingCallable(m.cfg)}
        if custom_copy:
            backing = PlainDict(backing)
            backing.copy = functools.partial(PlainDict, backing)
        fn = proxy_then_module if proxy_first else module_then_proxy
        kinds = ("TYPE_MATCH", "TENSOR_MATCH", "CONSTANT_MATCH")
        inputs = dict(x=torch.ones(1, 10), opts=types.MappingProxyType(backing), m=m)
        self._roundtrip_checks(kinds, fn, inputs)
        saved = self._saved_scope
        m, opts = saved["m"], saved["opts"]
        self.assertIs(opts["consumer"].cfg, m.cfg)
        self.assertIs(m.cfg["token"], m.token)
        self.assertEqual(opts["consumer"](), 3)

    @parametrize("holder_type", [RaisingNameProxy, _DelegatingModule])
    def test_saved_constructor_and_annotation_aliases(self, holder_type):
        def fn(x, holder, items=()):
            return x + holder.weight + len(holder.cfg) + (items[1] if items else 0)

        first, second, direct = (DictionaryToken() for _ in range(3))
        holder = holder_type()
        holder.weight, holder.stages, holder.lock = 3, [0, 1], threading.Lock()
        holder.cb = TokenConsumer(first).__reduce_ex__
        holder.cfg = {"cb": holder.cb}
        args = dict(x=torch.ones(1), holder=holder)
        kinds = ("CONSTANT_MATCH", "FX_ANNOTATION")
        with torch.fx.traceback.annotate({"stages": holder.stages}):
            check = self._roundtrip_checks(kinds, fn, args)
        check(args, False)
        graph = load_guards_state(self._cached_guards_state).output_graph
        saved = graph.local_scope["holder"]
        self.assertIs(saved.stages, graph.fx_annotation["stages"])
        self.assertEqual(saved.stages, [0, 1])
        self.assertIsInstance(saved.lock, _Missing)
        args["items"] = [first, 5, second, direct, ReducedHolder(2, {"h": holder})]
        annotation = {"consumer": TokenConsumer(second), "token": direct}
        with torch.fx.traceback.annotate(annotation):
            self._test_serialization(("CONSTANT_MATCH", "DICT_KEYS_MATCH"), fn, **args)
        graph = load_guards_state(self._cached_guards_state).output_graph
        items = graph.local_scope["items"]
        saved = graph.local_scope["holder"]
        self.assertIs(saved.cb, saved.cfg["cb"])
        self.assertIs(saved.cb.__self__.token, items[0])
        self.assertIsInstance(saved.lock, _Missing)
        self.assertIsInstance(items[-1], _Missing)
        self.assertIs(graph.fx_annotation["consumer"].token, items[2])
        self.assertIs(graph.fx_annotation["token"], items[3])

    @parametrize("helper_type", [DictionaryToken, ReducedHolder, TokenConsumer])
    @parametrize("mapping_type", [dict, collections.defaultdict])
    def test_dictionary_snapshot_constructor_aliases(self, helper_type, mapping_type):
        def fn(x, holder, nested):
            return x + len(tuple(holder.cfg)) + holder.items[1] + nested["opts"][0]

        passive = helper_type is DictionaryToken
        token = threading.Lock() if passive else DictionaryToken()
        holder = DictionaryToken(cfg=mapping_type(token=token))
        if helper_type is TokenConsumer:
            helper = TokenConsumer(token)
        else:
            helper = DictionaryToken() if passive else ReducedHolder(2, {})
            helper.cfg = holder.cfg
        nested = PlainDict(opts=[1, DictionaryToken(), DictionaryToken()])
        holder.items = [helper, 5, TokenConsumer(nested["opts"][1])]
        mode = GlobalTorchFunctionMode()
        mode.consumer = TokenConsumer(nested["opts"][2])
        inputs = {"x": torch.ones(1), "holder": holder, "nested": nested}
        kinds = ("DICT_KEYS_MATCH", "SEQUENCE_LENGTH", "CONSTANT_MATCH")
        with mode:
            check = self._roundtrip_checks(kinds, fn, inputs)
            holder.items[1] += 1
            check(inputs, False)
        saved = load_guards_state(self._cached_guards_state).output_graph
        loaded, opts = saved.local_scope["holder"], saved.local_scope["nested"]["opts"]
        self.assertIs(loaded.items[2].token, opts[1])
        self.assertIs(saved.torch_function_mode_stack[-1].consumer.token, opts[2])
        if helper_type is ReducedHolder:
            self.assertIsInstance(loaded.cfg["token"], DictionaryToken)
            self.assertIs(loaded.items[0].cfg["token"], loaded.cfg["token"])
        else:
            self.assertIsInstance(loaded.cfg["token"], _Missing)
            if helper_type is TokenConsumer:
                self.assertIsInstance(loaded.items[0].token, DictionaryToken)
            else:
                self.assertIs(loaded.items[0].cfg, loaded.cfg)

    @parametrize(
        "kind",
        ["object", "slots", "namespace", "module", "reduce", "bound", "builtin"]
        + ["child", "closure", "tensor", "parameter"],
    )
    def test_callable_attribute_keeps_constructor_mapping(self, kind):
        def child(holder):
            if kind == "parameter":
                return holder.weight.child
            if kind in ("child", "tensor"):
                return holder.child
            return holder.opts() if kind == "closure" else holder

        def fn(x, holder, other):
            return x + len(tuple(child(holder).cfg)) + len(tuple(other))

        cfg = {"token": DictionaryToken(value=3)}
        other = {"token": DictionaryToken(value=4)}
        if kind == "reduce":
            holder = _ReducedModule(cfg)
        else:
            obj = {
                "slots": _SlottedMappingHolder,
                "namespace": types.SimpleNamespace,
                "module": torch.nn.Module,
                "child": torch.nn.Module,
            }.get(kind, DictionaryToken)()
            obj.cfg = cfg
            loss = _MappingCallable(cfg)
            obj.loss = {"bound": loss.__call__, "builtin": [loss].pop}.get(kind, loss)
            if kind == "child":
                holder = torch.nn.AvgPool3d(1)  # overrides __setstate__
                holder.child = obj
            elif kind in ("tensor", "parameter"):
                if kind == "parameter":
                    holder = torch.nn.Module()
                    tensor = holder.weight = torch.nn.Parameter(torch.ones(1))
                else:
                    tensor = holder = torch.ones(1)
                tensor.child, tensor.unused = obj, _MappingCallable(other)
            else:
                holder = _StateHolder(lambda: obj) if kind == "closure" else obj
        inputs = {"x": torch.ones(1), "holder": holder, "other": other}
        check = self._roundtrip_checks("DICT_KEYS_MATCH", fn, inputs)
        scope = self._saved_scope
        self.assertIsInstance(scope["other"]["token"], _Missing)
        saved = child(scope["holder"])
        loss = saved.loss.__self__ if kind == "bound" else saved.loss
        if kind == "builtin":
            loss = loss()
        self.assertIs(saved.cfg, loss.cfg)
        self.assertEqual(loss(), 3)
        cfg["extra"] = 1
        check(inputs, False)

    @parametrize(
        "consumer_type",
        [_PayloadConsumer, _NewConsumer, _ViaCopyreg, _ViaGetattr, DataLoader],
    )
    def test_custom_constructor_keeps_guarded_arguments(self, consumer_type):
        def fn(x, consumer, token):
            if isinstance(consumer, DataLoader):
                return x + consumer.dataset.token.scale
            return x + consumer.scale + token.scale

        token = _PayloadToken(scale=3, payload=["required"])
        arg = _PayloadConsumer(token) if consumer_type is DataLoader else token
        inputs = dict(x=torch.ones(1), consumer=consumer_type(arg), token=token)
        reducers = {_ViaCopyreg: lambda obj: (type(obj), (obj.token,))}
        with mock.patch.dict(copyreg.dispatch_table, reducers):
            check = self._roundtrip_checks("CONSTANT_MATCH", fn, inputs)
        token.scale += 1
        check(inputs, False)

    @parametrize("root_type", [_ABCHolder, _Cfg, SlottedDictionary, _StateHolder])
    @parametrize("tensor_child", [False, True])
    def test_nested_guarded_state_under_protocol_root(self, root_type, tensor_child):
        def fn(x, holder):
            opt = holder["opts"] if isinstance(holder, dict) else holder.opts
            return x + (opt.opt if isinstance(opt, torch.Tensor) else opt).scale

        opt = LockHolder(2)
        child = torch.ones(1) if tensor_child else opt
        if tensor_child:
            child.opt = opt
        holder = root_type(opts=child)
        if root_type is SlottedDictionary:
            holder.tag = "saved"
        inputs = {"x": torch.ones(1), "holder": holder}
        kinds = ("TYPE_MATCH", "CONSTANT_MATCH", "TENSOR_MATCH")
        if root_type is _StateHolder:
            # An arbitrary setter can inspect its child, as _ViaGetattr does.
            with self.assertRaisesRegex(PackageError, "cannot pickle.*lock"):
                self._test_serialization(kinds, fn, *inputs.values())
            return
        check = self._roundtrip_checks(kinds, fn, inputs)
        opt.scale += 1
        check(inputs, False)
        if root_type is SlottedDictionary:
            saved = self._saved_scope["holder"]
            self.assertEqual(saved.tag, "saved")
            saved_opt = saved["opts"].opt if tensor_child else saved["opts"]
            self.assertEqual(saved_opt.scale, 2)
            self.assertIsInstance(saved_opt.lock, _Missing)

    @parametrize("skip_dependency", [False, True])
    def test_native_receiver_alias_dependencies(self, skip_dependency):
        def install_alias_guard(ctx):
            from torch._dynamo.guards import GuardBuilder, install_guard
            from torch._dynamo.source import SkipGuardSource

            sources = tuple(
                ctx.get_local(name)
                ._i_will_not_complain_if_bc_breaks_VariableTracker()
                .source
                for name in ("left", "right")
            )
            if skip_dependency:
                sources = (sources[0], SkipGuardSource(sources[1]))
            install_guard(
                sources[0].make_guard(
                    functools.partial(
                        GuardBuilder.BUILTIN_METHOD_RECEIVER_ALIAS,
                        sources=sources,
                        aliases=(0, 1),
                    )
                )
            )

        def fn(x, left, right):
            comptime(install_alias_guard)
            return x + 1 if left is left and right is right else x

        x, left, right = torch.ones(1), [], []
        ref, loaded = self._test_serialization(
            "BUILTIN_METHOD_RECEIVER_ALIAS", fn, x, left, right
        )
        self._test_check_fn(ref, loaded, {"x": x, "left": left, "right": right}, True)
        self._test_check_fn(ref, loaded, {"x": x, "left": left, "right": left}, False)
        self._test_check_fn(ref, loaded, {"x": x, "left": [], "right": []}, True)

    @parametrize("hooks_name", ["_forward_hooks", "_forward_pre_hooks"])
    @parametrize("global_flags", [False, True])
    def test_native_hook_membership_dependencies(self, hooks_name, global_flags):
        def install_membership_guard(ctx):
            from torch._dynamo.guards import GuardBuilder, install_guard
            from torch._dynamo.source import GlobalSource

            module_source = (
                ctx.get_local("module")
                ._i_will_not_complain_if_bc_breaks_VariableTracker()
                .source
            )
            flags_source = (
                GlobalSource("HOOK_FLAGS_FOR_SERIALIZATION")
                if global_flags
                else ctx.get_local("flags")
                ._i_will_not_complain_if_bc_breaks_VariableTracker()
                .source
            )
            install_guard(
                module_source.make_guard(
                    functools.partial(
                        GuardBuilder.NN_MODULE_HOOKS_DICT_CONTAINS,
                        hooks_name=hooks_name,
                        flags_source=flags_source,
                    )
                )
            )

        def fn(x, module, flags):
            comptime(install_membership_guard)
            return x + 1 if module is module and flags is flags else x

        x, module, flags = torch.ones(1), torch.nn.Identity(), {2: True}
        getattr(module, hooks_name).update({1: None, 2: None})
        global_registry = flags.copy()
        with mock.patch.dict(globals(), HOOK_FLAGS_FOR_SERIALIZATION=global_registry):
            ref, loaded = self._test_serialization(
                "NN_MODULE_HOOKS_DICT_CONTAINS", fn, x, module, flags
            )
            inputs = {"x": x, "module": module, "flags": flags}
            self._test_check_fn(ref, loaded, inputs, True)
            active, inactive = flags, global_registry
            if global_flags:
                active, inactive = inactive, active
            inactive[1] = inactive.pop(2)
            self._test_check_fn(ref, loaded, inputs, True)
            active[1] = active.pop(2)
            self._test_check_fn(ref, loaded, inputs, False)
            active[2] = active.pop(1)
            self._test_check_fn(ref, loaded, inputs, True)

    @parametrize("keep_class", [False, True])
    @parametrize("base", [object, tuple])
    def test_pinned_class_skips_redundant_dict_lookup(self, keep_class, base):
        def install(ctx):
            from torch._dynamo.guards import GuardBuilder, install_guard
            from torch._dynamo.source import TypeDictSource

            source = LocalSource("cls")
            install_guard(
                source.make_guard(GuardBuilder.CLASS_MATCH),
                TypeDictSource(source).make_guard(
                    functools.partial(GuardBuilder.DICT_NOT_CONTAINS, key="mro")
                ),
            )

        def fn(x, cls):
            comptime(install)
            return x + 1

        x = torch.ones(1)
        kinds = ["DICT_NOT_CONTAINS"]
        if keep_class:
            kinds.append("CLASS_MATCH")
        managers = self._test_serialization(kinds, fn, x, base)
        for manager in managers:
            self.assertEqual("DICT_CONTAINS:" in str(manager), not keep_class)
        for cls, expected in ((base, True), (dict, not keep_class), (type, False)):
            self._test_check_fn(*managers, {"x": x, "cls": cls}, expected)

    def test_ordered_dict_string_key_guard_skips_subclass_equality(self):
        events = []

        class Key(str):
            __slots__ = ()
            __hash__ = str.__hash__

            def __eq__(self, other):
                events.append("eq")
                return super().__eq__(other)

        def fn(x, mapping):
            mapping["a"] = x + 1
            return mapping["a"]

        mapping = collections.OrderedDict(a=1)
        inputs = {"x": torch.ones(1), "mapping": mapping}
        check = self._roundtrip_checks("DICT_KEYS_MATCH", fn, inputs)
        mapping.clear()
        mapping[Key("a")] = 1
        check(inputs, False)
        self.assertEqual(events, [])

    def test_sparse_ordered_dict_enum_lookup(self):
        def fn(x, mapping):
            try:
                return x + mapping[_Mode.FAST]
            except KeyError:
                return x - 1

        x = torch.ones(1)
        mapping = collections.OrderedDict([(_Mode.SLOW, 2), (_Mode.FAST, 5)])
        del mapping[_Mode.SLOW]
        optimized = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(optimized(x, mapping), x + 5)
        check = self._roundtrip_checks(
            "ORDERED_DICT_UNIQUE_ENUM_KEY", fn, {"x": x, "mapping": mapping}
        )
        check({"x": x, "mapping": collections.OrderedDict([(_Mode.FAST, 5)])}, True)
        check({"x": x, "mapping": {}}, False)
        replacement = collections.OrderedDict([(_Mode.SLOW, 5)])
        check({"x": x, "mapping": replacement}, False)
        self.assertEqual(optimized(x, replacement), x - 1)

        class Other:
            # A competing hash can run equality before the enum identity lookup.
            def __hash__(self):
                return hash(_Mode.FAST)

        collision = collections.OrderedDict([(Other(), 3), (_Mode.FAST, 5)])
        collision.move_to_end(_Mode.FAST, last=False)
        check({"x": x, "mapping": collision}, False)

        # A base dict mutation can preserve the linked hash while changing the backing entry.
        inconsistent = collections.OrderedDict([(_Mode.FAST, 5)])
        dict.clear(inconsistent)
        with mock.patch.object(_Mode, "__hash__", lambda key: 1 - (hash(key.name) & 1)):
            dict.__setitem__(inconsistent, _Mode.FAST, 5)
        check({"x": x, "mapping": inconsistent}, False)

    def test_ordered_dict_stored_hashes_refuse_serialization(self):
        def fn(x, mapping):
            return x + next(iter(mapping.values()))

        with self.assertRaisesRegex(
            PackageError, "ORDERED_DICT_STORED_HASHES guard cannot be serialized"
        ):
            self._test_serialization(
                "ORDERED_DICT_STORED_HASHES",
                fn,
                torch.ones(1),
                collections.OrderedDict([(_Mode.FAST, 5)]),
            )

    def test_ordered_dict_lookup_layout_cannot_be_filtered_when_saving(self):
        class Key:
            def __init__(self, query=False):
                self.query = query

            def __hash__(self):
                return 7

            def __eq__(self, other):
                return self is other or other.query

        def fn(x, mapping, key):
            return x + mapping[key]

        a, b, removed, query = Key(), Key(), Key(), Key(query=True)
        normal = collections.OrderedDict([(a, 5), (b, 8)])
        shifted = collections.OrderedDict([(removed, 0), (a, 5)])
        del shifted[removed]
        shifted[b] = 8
        x = torch.ones(1)
        self.assertEqual(fn(x, normal, query), x + 5)
        self.assertEqual(fn(x, shifted, query), x + 8)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        with self.assertRaisesRegex(PackageError, "ORDERED_DICT_STORED_HASHES"):
            compiled.aot_compile(((x, normal, query), {}))

    @parametrize("reordered", [False, True])
    def test_native_ordered_dict_order(self, reordered):
        def install_order_guard(ctx):
            from torch._dynamo.guards import GuardBuilder, install_guard

            mapping = ctx.get_local(
                "mapping"
            )._i_will_not_complain_if_bc_breaks_VariableTracker()
            install_guard(mapping.make_guard(GuardBuilder.ORDERED_DICT_ORDER_MATCH))

        def fn(x, mapping):
            comptime(install_order_guard)
            return x + len(mapping)

        mapping = collections.OrderedDict(a=1, b=2)
        if reordered:
            mapping.move_to_end("a")
        x = torch.ones(1)
        ref, loaded = self._test_serialization(
            "ORDERED_DICT_ORDER_MATCH", fn, x, mapping
        )
        order = (1, 0) if reordered else (0, 1)
        for manager in (ref, loaded):
            self.assertIn(f"== {order!r}", str(manager))
        self._test_check_fn(ref, loaded, {"x": x, "mapping": mapping}, True)
        mapping.move_to_end("b" if reordered else "a")
        self._test_check_fn(ref, loaded, {"x": x, "mapping": mapping}, False)

    hw_classification = HardwareClassification.GENERIC

    def test_function_locals(self):
        def foo(x):
            return x + 1

        def fn(x, g):
            return g(x) + 1

        self._test_serialization("TENSOR_MATCH", fn, torch.randn(3), foo)

    def test_dict_guard_on_the_globals_of_a_deleted_global(self):
        def fn(x):
            global DELETE_GLOBAL_GUARD
            DELETE_GLOBAL_GUARD = 1
            del DELETE_GLOBAL_GUARD
            return x + 1

        x = torch.randn(3)
        self.assertNotIn("DELETE_GLOBAL_GUARD", globals())
        ref, loaded = self._test_serialization("DICT_NOT_CONTAINS", fn, x)
        self._test_check_fn(ref, loaded, {"x": x}, True)
        with mock.patch.dict(globals(), {"DELETE_GLOBAL_GUARD": 1}):
            self._test_check_fn(ref, loaded, {"x": x}, False)

    def test_guard_through_globals_of_a_wrapper_from_another_module(self):
        # A guard reads through wrapper.__globals__, so the dict it read travels
        # as a snapshot; __module__ is the wrapped function's and is restored as
        # an attribute. The wrapper lives in this module, so an import of its
        # compile scope would land on the same live dict; what only the snapshot
        # provides is pinned by test_snapshot_keeps_the_save_time_value_of_a_guarded_global.
        global OTHER_MODULE_CONST
        wrapper = WRAPPED_FROM_OTHER_MODULE
        self.assertEqual(wrapper.__module__, torch._dynamo.testing.__name__)
        self.assertIs(wrapper.__globals__, globals())

        def fn(x):
            if WRAPPED_FROM_OTHER_MODULE.__globals__["OTHER_MODULE_CONST"] == 2:
                x = x + 1
            return WRAPPED_FROM_OTHER_MODULE(x)

        ref, loaded = self._test_serialization("EQUALS_MATCH", fn, torch.randn(3))
        self._test_check_fn(ref, loaded, {"x": torch.randn(3)}, True)
        try:
            OTHER_MODULE_CONST = 3
            self._test_check_fn(ref, loaded, {"x": torch.randn(3)}, False)
        finally:
            OTHER_MODULE_CONST = 2

    def test_guard_rooted_at_module_scope_wrappers_that_reach_themselves(self):
        # Two functools.wraps helpers bound at module scope and called from one
        # frame is ordinary code; see the fixture for why both are rebuilt
        # against one snapshot. Rejecting through either global shows both
        # guards survived the round trip.
        global MODULE_SCOPE_CONST, MODULE_SCOPE_CONST_B

        def fn(x):
            return MODULE_SCOPE_WRAPPED_A(x) + MODULE_SCOPE_WRAPPED_B(x)

        x = torch.randn(3)
        ref, loaded = self._test_serialization("EQUALS_MATCH", fn, x)
        self._test_check_fn(ref, loaded, {"x": torch.randn(3)}, True)
        try:
            MODULE_SCOPE_CONST_B = 3
            self._test_check_fn(ref, loaded, {"x": torch.randn(3)}, False)
            MODULE_SCOPE_CONST_B = 2
            MODULE_SCOPE_CONST = 3
            self._test_check_fn(ref, loaded, {"x": torch.randn(3)}, False)
        finally:
            MODULE_SCOPE_CONST = MODULE_SCOPE_CONST_B = 2

    def test_guard_rooted_at_wrapper_that_reaches_itself(self):
        # A kept closure cell and a kept attribute both reach back to the
        # function being reduced; see FunctionPicklerBase for why that has to
        # travel as pickle state.
        def fn(x):
            return SELF_REFERENCING_WRAPPED(x)

        ref, loaded = self._test_serialization("EQUALS_MATCH", fn, torch.randn(3))
        self._test_check_fn(ref, loaded, {"x": torch.randn(3)}, True)
        SELF_REFERENCING_WRAPPED.flag = 3.0
        try:
            self._test_check_fn(ref, loaded, {"x": torch.randn(3)}, False)
        finally:
            SELF_REFERENCING_WRAPPED.flag = 2.0

    def test_guard_rooted_at_fqn_mismatched_function_with_an_empty_cell(self):
        # The wrapper owns the empty cell and is rebuilt by value, so the cell
        # goes through _prune_cell and _reduce_cell rebuilds it empty.
        def fn(x):
            return EMPTY_CELL_WRAPPED(x)

        ref, loaded = self._test_serialization("EQUALS_MATCH", fn, torch.randn(3))
        self._test_check_fn(ref, loaded, {"x": torch.randn(3)}, True)
        _empty_cell_base.__name__ = "renamed"
        try:
            self._test_check_fn(ref, loaded, {"x": torch.randn(3)}, False)
        finally:
            _empty_cell_base.__name__ = "_empty_cell_base"

    def test_empty_closure_cell_of_a_traced_local_function(self):
        # A local function reached through a capture is pickled with its whole
        # __closure__, so a sibling cell left empty beside the guarded one has to
        # round-trip as an empty cell rather than fail the dump.
        def make(captured):
            def fn(x):
                if x is None:
                    return unset
                return x + captured

            if captured is None:
                unset = 1  # never runs, so the cell fn closes over stays EMPTY

            return fn

        def foo(f, x):
            return f(x)

        f = make(torch.randn(3))
        self.assertEqual(sum(_cell_is_empty(c) for c in f.__closure__), 1)
        x = torch.randn(3)
        ref, loaded = self._test_serialization("TENSOR_MATCH", foo, f, x)
        self._test_check_fn(ref, loaded, {"f": f, "x": x}, True)

    def test_unserializable_guarded_value_is_a_package_error(self):
        # Whatever the pickler raises for a value some guard reads -- here a
        # RuntimeError from the value's own __reduce__ -- surfaces as a
        # PackageError: a bypass for non-strict callers, never a compiler
        # crash. strict_precompile is on for this class, so it re-raises.
        def fn(x, cfg=UnpicklableGuardedDefault()):
            if cfg.flag == 2.0:
                x = x + 1
            return x * 2

        with self.assertRaisesRegex(PackageError, "guarded default cannot pickle"):
            self._test_serialization("EQUALS_MATCH", fn, torch.randn(3))

    def test_recursing_guarded_value_overflow_is_a_package_error(self):
        # A recursion overflow while pickling a guarded value -- here a
        # pathological __reduce__ that never memoizes -- is a serialization
        # limit, not a compiler crash. It surfaces as a PackageError (a bypass
        # without strict_precompile, which this class turns on), never a raw
        # RecursionError that hard-fails a program that compiled fine before.
        def fn(x, cfg=RecursingGuardedDefault()):
            if cfg.flag == 2.0:
                x = x + 1
            return x * 2

        with self.assertRaisesRegex(PackageError, "exceeded the recursion limit"):
            self._test_serialization("EQUALS_MATCH", fn, torch.randn(3))

    def test_guard_rooted_at_a_none_valued_closure_cell(self):
        # The cell is reached as a CELL through the wrapper's __closure__, so
        # _reduce_cell has to hand None back as a value, not an empty cell.
        def fn(x):
            return NONE_CELL_WRAPPED(x)

        wrapper = NONE_CELL_WRAPPED
        cell = wrapper.__closure__[wrapper.__code__.co_freevars.index("scale")]
        self.assertIsNone(cell.cell_contents)
        ref, loaded = self._test_serialization("CONSTANT_MATCH", fn, torch.randn(3))
        self._test_check_fn(ref, loaded, {"x": torch.randn(3)}, True)
        cell.cell_contents = 2.0
        try:
            self._test_check_fn(ref, loaded, {"x": torch.randn(3)}, False)
        finally:
            cell.cell_contents = None

    def test_guard_rooted_at_wrapper_preserves_copied_doc(self):
        # functools.wraps copies the wrapped function's __doc__ onto a wrapper
        # whose own code object has none. Rebuilt from the code object alone
        # the wrapper reads None, the EQUALS_MATCH rebakes against it at load,
        # and the guard fails forever with no load error.
        def fn(x):
            if DOC_WRAPPED.__doc__ == "base doc":
                x = x + 1
            return DOC_WRAPPED(x)

        ref, loaded = self._test_serialization("EQUALS_MATCH", fn, torch.randn(3))
        self._test_check_fn(ref, loaded, {"x": torch.randn(3)}, True)
        DOC_WRAPPED.__doc__ = "other"
        try:
            self._test_check_fn(ref, loaded, {"x": torch.randn(3)}, False)
        finally:
            DOC_WRAPPED.__doc__ = "base doc"

    def test_fqn_mismatched_function_rejects_a_new_global(self):
        # len(func.__globals__) installs SEQUENCE_LENGTH (derived
        # DICT_KEYS_MATCH), rebaked from the snapshot's size at load, so a key
        # added to the live module dict is rejected.
        mod = DecoratedGlobalsLengthForwardModule()
        ref, loaded = self._test_serialization("DICT_KEYS_MATCH", mod, torch.randn(3))
        inner = type(mod).forward.__wrapped__
        inputs = {"self": mod, "x": torch.randn(3), "func": inner}
        self._test_check_fn(ref, loaded, inputs, True)
        inner.__globals__["FQN_MISMATCH_NEW_GLOBAL"] = 1
        try:
            self._test_check_fn(ref, loaded, inputs, False)
        finally:
            del inner.__globals__["FQN_MISMATCH_NEW_GLOBAL"]

    def test_unserializable_default_of_a_rebuilt_function_is_a_package_error(self):
        # Whatever the pickler raises for a value some guard reads -- here a
        # RuntimeError from the value's own __reduce__ -- surfaces as a
        # PackageError: a bypass for non-strict callers, never a compiler
        # crash. strict_precompile is on for this class, so it re-raises.
        mod = DecoratedUnpicklableGuardedDefaultForwardModule()
        with self.assertRaisesRegex(PackageError, "guarded default cannot pickle"):
            self._test_serialization("EQUALS_MATCH", mod, torch.randn(3))

    def test_fqn_mismatched_function_from_a_module_gone_at_load(self):
        # The rebuilt function's compile scope, __globals__["__name__"], names a
        # module that only ever lived in sys.modules (exec-created,
        # transformers_modules.*), so the load cannot import it; see
        # FunctionPicklerBase._unpickle_fn_from_module.
        name = "dynamo_test_guard_serialization_exec_module"
        mod = types.ModuleType(name)
        mod.keep_fn_name = keep_fn_name
        exec("@keep_fn_name\ndef base(x):\n    return x * 2\n", mod.__dict__)
        sys.modules[name] = mod
        try:
            ref, _ = self._test_serialization("EQUALS_MATCH", mod.base, torch.randn(3))
        finally:
            del sys.modules[name]
        inner = mod.base.__wrapped__
        self.assertEqual(inner.__module__, name)
        state = torch._dynamo.package.load_guards_state(self._cached_guards_state)
        f_code, f_globals = self._cached_f_code, keep_fn_name.__globals__
        loaded = torch._dynamo.package.load_guard_manager(state, f_code, f_globals)
        inputs = {"x": torch.randn(3), "func": inner}
        self._test_check_fn(ref, loaded, inputs, True)
        old_name = inner.__name__
        try:
            inner.__name__ = "renamed"
            self._test_check_fn(ref, loaded, inputs, False)
        finally:
            inner.__name__ = old_name

    def test_fqn_mismatched_function_from_a_module_never_in_sys_modules(self):
        # A module absent from sys.modules at DUMP time used to fall out of the
        # reducer and be pickled by reference, failing the dump (a bypass); it is
        # an fqn mismatch too and is rebuilt by value like the others.
        mod = types.ModuleType("dynamo_test_guard_serialization_unregistered")
        mod.keep_fn_name = keep_fn_name
        exec("@keep_fn_name\ndef base(x):\n    return x * 2\n", mod.__dict__)
        self.assertNotIn(mod.__name__, sys.modules)
        ref, loaded = self._test_serialization("EQUALS_MATCH", mod.base, torch.randn(3))
        inner = mod.base.__wrapped__
        inputs = {"x": torch.randn(3), "func": inner}
        self._test_check_fn(ref, loaded, inputs, True)
        old_name = inner.__name__
        try:
            inner.__name__ = "renamed"
            self._test_check_fn(ref, loaded, inputs, False)
        finally:
            inner.__name__ = old_name

    @parametrize("guard_type,cls,mutation", FQN_MISMATCH_CASES)
    def test_guard_rooted_at_fqn_mismatched_function(self, guard_type, cls, mutation):
        # The undecorated function the guard is rooted at is rebuilt by value
        # (see DecoratedForwardModule), with whatever the guard reads intact.
        mod = cls()
        ref, loaded = self._test_serialization(guard_type, mod, torch.randn(3))
        inner = type(mod).forward.__wrapped__
        inputs = {"self": mod, "x": torch.randn(3), "func": inner}
        self._test_check_fn(ref, loaded, inputs, True)
        # The guard must also REJECT: a reconstruction that pinned the wrong
        # thing, or nothing at all, still passes the positive check.
        attr, new_value = mutation
        old_value = getattr(inner, attr)
        try:
            setattr(inner, attr, new_value)
            self._test_check_fn(ref, loaded, inputs, False)
        finally:
            setattr(inner, attr, old_value)

    def test_fqn_mismatched_function_preserves_guarded_globals(self):
        global FQN_MISMATCH_GLOBAL

        mod = DecoratedGlobalForwardModule()
        x = torch.ones(1)
        ref, loaded = self._test_serialization("EQUALS_MATCH", mod, x)
        inner = type(mod).forward.__wrapped__
        inputs = {"self": mod, "x": x, "func": inner}
        self._test_check_fn(ref, loaded, inputs, True)

        # The loaded guard baked the snapshot's 2 at load, so the live 3 that
        # the check reads through func.__globals__ no longer matches it.
        old_value = FQN_MISMATCH_GLOBAL
        try:
            FQN_MISMATCH_GLOBAL = 3
            self._test_check_fn(ref, loaded, inputs, False)
        finally:
            FQN_MISMATCH_GLOBAL = old_value

    def test_nested_function_preserves_a_guarded_defaults_tuple(self):
        # A rebuilt local function's __defaults__ and __kwdefaults__ (the latter
        # never carried before) round-trip and reject a change. Every default
        # here is a float, which _is_literal carries unconditionally, so this
        # test cannot tell a whole-container guard from a per-element one;
        # test_whole_defaults_equals_match_survives_a_called_default does.
        mod = GuardedDefaultsTupleModule()
        ref, loaded = self._test_serialization("EQUALS_MATCH", mod, torch.randn(3))
        self._test_check_fn(ref, loaded, {"self": mod, "x": torch.randn(3)}, True)
        mod.fn.__defaults__ = (3.0, 1.0)
        self._test_check_fn(ref, loaded, {"self": mod, "x": torch.randn(3)}, False)
        mod.fn.__defaults__ = (2.0, 1.0)
        mod.fn.__kwdefaults__ = {"c": 4.0}
        self._test_check_fn(ref, loaded, {"self": mod, "x": torch.randn(3)}, False)

    def test_fqn_mismatched_function_prunes_unpicklable_dict_attributes(self):
        # A guard through __dict__ registers the dict itself, which used to be
        # carried verbatim: one unpicklable unguarded attribute then bypassed
        # the whole package. The guarded attribute must still round-trip.
        mod = DecoratedDictAttributeForwardModule()
        ref, loaded = self._test_serialization("EQUALS_MATCH", mod, torch.randn(3))
        inner = type(mod).forward.__wrapped__
        inputs = {"self": mod, "x": torch.randn(3), "func": inner}
        self._test_check_fn(ref, loaded, inputs, True)
        inner.tag = 3.0
        try:
            self._test_check_fn(ref, loaded, inputs, False)
        finally:
            inner.tag = 2.0

    def test_fqn_mismatched_function_prunes_unpicklable_defaults(self):
        # A guard through __defaults__[0] registers the tuple itself. Carrying
        # it verbatim would drag the unpicklable unguarded sibling default into
        # the pickle; pruning per value keeps the guarded slot and drops the
        # sibling. The guarded default must still round-trip.
        mod = DecoratedDefaultsElementForwardModule()
        ref, loaded = self._test_serialization("EQUALS_MATCH", mod, torch.randn(3))
        inner = type(mod).forward.__wrapped__
        inputs = {"self": mod, "x": torch.randn(3), "func": inner}
        self._test_check_fn(ref, loaded, inputs, True)
        original = inner.__defaults__
        inner.__defaults__ = (3.0, original[1])
        try:
            self._test_check_fn(ref, loaded, inputs, False)
        finally:
            inner.__defaults__ = original

    def _roundtrip_through_precompile(self, mod):
        # _test_serialization's guard filter drops the whole-container guards
        # (bind_args' SEQUENCE_LENGTH on __defaults__, TYPE_MATCH on __dict__)
        # that decide whether a container is kept, so these shapes need the full
        # compile path: compile, save the package, reload it in a fresh dynamo
        # state and require a hit. strict_precompile (on for this class) turns
        # any bypass into an error.
        x = torch.randn(3)
        expected = mod(x)
        torch._dynamo.reset()
        compiled = torch.compile(mod)  # noqa: UNSPECIFIED_BACKEND
        self.assertEqual(compiled(x), expected)
        (entry,) = PrecompileContext.save_to_dynamo_cache()["dynamo"]
        self.assertTrue(entry["backend_ids"])
        torch._dynamo.reset()
        PrecompileContext.clear()
        compiled = torch.compile(mod)  # noqa: UNSPECIFIED_BACKEND
        code = type(mod).forward.__code__
        self.assertEqual(len(_debug_get_precompile_entries(code)), 1)
        with torch.compiler.set_stance("fail_on_recompile"):
            self.assertEqual(compiled(x), expected)

    @torch._dynamo.config.patch(caching_precompile=True)
    def test_fqn_mismatched_function_prunes_an_unpicklable_called_default(self):
        # The call-site default binding registers the __defaults__ tuple through
        # bind_args' SEQUENCE_LENGTH; no guard reads its values, so the tuple is
        # pruned per value and the unpicklable sibling default is dropped.
        self._roundtrip_through_precompile(DecoratedCalledDefaultForwardModule())

    @torch._dynamo.config.patch(caching_precompile=True)
    def test_fqn_mismatched_function_prunes_an_unread_unpicklable_default(self):
        # Same registration, but the guard is rooted at the function's __name__
        # and no default is ever read: the tuple is kept by the length guard
        # alone and must still prune its unpicklable element.
        self._roundtrip_through_precompile(DecoratedUnpicklableDefaultForwardModule())

    @torch._dynamo.config.patch(caching_precompile=True)
    def test_fqn_mismatched_function_prunes_a_type_guarded_dict(self):
        # A TYPE_MATCH on the whole __dict__ registers the mapping and an
        # attribute guard reads one element; no guard reads the dict's values,
        # so it is pruned per value and the unpicklable sibling (func.cache) is
        # dropped.
        self._roundtrip_through_precompile(DecoratedWholeDictAttributeForwardModule())

    @torch._dynamo.config.patch(caching_precompile=True)
    def test_whole_defaults_equals_match_survives_a_called_default(self):
        # An EQUALS_MATCH on the whole __defaults__ tuple next to the call-site
        # binding of one default: pruning the unguarded nested tuple would rebake
        # the equality against a sentinel and miss forever after reload.
        self._roundtrip_through_precompile(WholeDefaultsEqualsModule())

    def test_fqn_mismatched_function_prunes_a_none_valued_guarded_default(self):
        # No EQUALS_MATCH reads the tuple whole, so it is pruned per value: the
        # None the guard is rooted at is a literal and stays, the unpicklable
        # sibling is dropped, on this ordinary `cfg=None` shape.
        mod = DecoratedNoneDefaultForwardModule()
        ref, loaded = self._test_serialization("CONSTANT_MATCH", mod, torch.randn(3))
        inner = type(mod).forward.__wrapped__
        inputs = {"self": mod, "x": torch.randn(3), "func": inner}
        self._test_check_fn(ref, loaded, inputs, True)
        original = inner.__defaults__
        inner.__defaults__ = (3.0, original[1])
        try:
            self._test_check_fn(ref, loaded, inputs, False)
        finally:
            inner.__defaults__ = original

    def test_guard_rooted_at_a_lambda(self):
        # A module-level lambda is an fqn mismatch too (see GLOBAL_LAMBDA) and
        # is rebuilt by value with the guarded attribute intact.
        def fn(x):
            if GLOBAL_LAMBDA.scale_flag == 2.0:
                x = x + 1
            return GLOBAL_LAMBDA(x)

        ref, loaded = self._test_serialization("EQUALS_MATCH", fn, torch.randn(3))
        self._test_check_fn(ref, loaded, {"x": torch.randn(3)}, True)
        GLOBAL_LAMBDA.scale_flag = 3.0
        try:
            self._test_check_fn(ref, loaded, {"x": torch.randn(3)}, False)
        finally:
            GLOBAL_LAMBDA.scale_flag = 2.0

    def test_guard_rooted_at_fqn_mismatched_bound_method(self):
        # The undecorated forward bound directly: the method carries its
        # function explicitly (_reduce_bound_method), and that function is an
        # fqn mismatch rebuilt by value.
        mod = DecoratedAttributeForwardModule()
        inner = type(mod).forward.__wrapped__
        bound = types.MethodType(inner, mod)

        def fn(f, x):
            if f.scale_flag == 2.0:
                x = x + 1
            return f(x)

        x = torch.randn(3)
        ref, loaded = self._test_serialization("EQUALS_MATCH", fn, bound, x)
        self._test_check_fn(ref, loaded, {"f": bound, "x": x}, True)
        old_value = inner.scale_flag
        inner.scale_flag = 3.0
        try:
            self._test_check_fn(ref, loaded, {"f": bound, "x": x}, False)
        finally:
            inner.scale_flag = old_value

    def test_guard_rooted_at_bound_method_under_a_name_self_lacks(self):
        # See TestGuardsStatePickler.test_bound_method_under_a_name_self_lacks.
        bound = types.MethodType(global_add, Inputs(1, 2))

        def fn(f, x):
            if callable(f):
                x = x + 1
            return f(x)

        x = torch.randn(3)
        ref, loaded = self._test_serialization("TYPE_MATCH", fn, bound, x)
        self._test_check_fn(ref, loaded, {"f": bound, "x": x}, True)
        self._test_check_fn(ref, loaded, {"f": global_add, "x": x}, False)

    @parametrize("tensor_type", [torch.Tensor, torch.nn.Parameter])
    def test_tensor_match(self, tensor_type):
        def f(x: torch.Tensor):
            return x + 1

        ref, loaded = self._test_serialization(
            "TENSOR_MATCH", f, tensor_type(torch.ones(2))
        )
        self._test_check_fn(ref, loaded, {"x": tensor_type(torch.randn(2))}, True)
        self._test_check_fn(ref, loaded, {"x": tensor_type(torch.randn(3))}, False)
        self._test_check_fn(
            ref,
            loaded,
            {"x": tensor_type(torch.randn(2, dtype=torch.float64))},
            False,
        )
        self._test_check_fn(ref, loaded, {"x": None}, False)

    def test_not_present_in_generic_dict(self):
        class Module(torch.nn.Module):
            def forward(self, x: torch.Tensor):
                return x + 1

        m = Module()

        def fn(x):
            return m(x)

        ref, loaded = self._test_serialization(
            "NOT_PRESENT_IN_GENERIC_DICT", fn, torch.ones(2, dtype=torch.float32)
        )
        self._test_check_fn(ref, loaded, {"m": m}, True)

        m.forward = types.MethodType(lambda x: x + 2, m)
        self._test_check_fn(ref, loaded, {"m": m}, False)

    def test_hasattr_serialization(self):
        class Module(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.a = 1

            def forward(self, x: torch.Tensor):
                if hasattr(self, "a"):
                    return x + self.a
                else:
                    return x + 2

        m = Module()

        def fn(x):
            return m(x)

        ref, loaded = self._test_serialization("HASATTR", fn, torch.randn(3))
        self._test_check_fn(ref, loaded, {"m": m}, True)
        delattr(m, "a")
        self._test_check_fn(ref, loaded, {"m": m}, False)

    def test_type_match(self):
        class LocalModule(torch.nn.Module):
            def forward(self, x: torch.Tensor):
                return x + 1

        m = LocalModule()

        def fn(m, x):
            return m(x)

        with self.assertRaisesRegex(
            PackageError, "Please define the class at global scope"
        ):
            self._test_serialization("TYPE_MATCH", fn, m, torch.randn(3))

    def test_type_match_on_a_local_class_whose_repr_raises(self):
        # The local-scope check runs outside the mapped dump, so the message
        # must not touch the object: a __repr__ that raises is user code.
        class LocalModule(torch.nn.Module):
            def forward(self, x: torch.Tensor):
                return x + 1

            def __repr__(self):
                raise RuntimeError("repr broken")

        m = LocalModule()

        def fn(m, x):
            return m(x)

        with self.assertRaisesRegex(
            PackageError, "Please define the class at global scope"
        ):
            self._test_serialization("TYPE_MATCH", fn, m, torch.randn(3))

        m = GlobalModule()
        ref, loaded = self._test_serialization("TYPE_MATCH", fn, m, torch.randn(3))
        self._test_check_fn(ref, loaded, {"m": m}, True)
        self._test_check_fn(ref, loaded, {"m": GlobalModule()}, True)
        self._test_check_fn(ref, loaded, {"m": torch.nn.Module()}, False)

        # Check verbose_code_parts from leaf guards (they include hints)
        checked = 0

        def check_leaf_guards(mgr):
            nonlocal checked
            for guard in mgr.get_leaf_guards():
                verbose_parts = guard.verbose_code_parts()
                verbose_str = " ".join(verbose_parts)
                if "___check_type_id(L['m']," in verbose_str:
                    checked += 1
                    self.assertIn(
                        "HINT: type",
                        verbose_str,
                        (
                            lambda msg: f"{msg}\n"
                            + (
                                "TYPE_MATCH guard should include 'HINT: type' "
                                f"annotation.\nGuard: {verbose_str}"
                            )
                        ),
                    )
                    self.assertIn(
                        "GlobalModule",
                        verbose_str,
                        (
                            lambda msg: f"{msg}\n"
                            + (
                                "TYPE_MATCH guard should include type name "
                                f"'GlobalModule'.\nGuard: {verbose_str}"
                            )
                        ),
                    )
            for child_mgr in mgr.get_child_managers():
                check_leaf_guards(child_mgr)

        check_leaf_guards(ref.root)
        self.assertGreater(checked, 0)

    def test_tensor_subclass_metadata_match(self):
        class LocalSubclass(torch.Tensor):
            @staticmethod
            def __new__(cls, a, outer_size=None, outer_stride=None):
                if outer_size is None:
                    outer_size = a.size()
                if outer_stride is None:
                    outer_stride = a.stride()

                shape = outer_size
                kwargs = {}
                kwargs["strides"] = outer_stride
                kwargs["storage_offset"] = a.storage_offset()
                kwargs["device"] = a.device
                kwargs["layout"] = a.layout
                kwargs["requires_grad"] = a.requires_grad
                kwargs["dtype"] = a.dtype
                return torch.Tensor._make_wrapper_subclass(cls, shape, **kwargs)

            def __init__(self, a, outer_size=None, outer_stride=None):
                self.a = a

            @classmethod
            def __torch_dispatch__(cls, func, types, args, kwargs):
                if kwargs is None:
                    kwargs = {}
                args_a = pytree.tree_map_only(LocalSubclass, lambda x: x.a, args)
                kwargs_a = pytree.tree_map_only(LocalSubclass, lambda x: x.a, kwargs)
                out_a = func(*args_a, **kwargs_a)
                if isinstance(out_a, torch.Tensor):
                    return LocalSubclass(out_a)
                return out_a

            def __tensor_flatten__(self):
                return ["a"], None

            @staticmethod
            def __tensor_unflatten__(inner_tensors, meta, outer_size, outer_stride):
                assert meta is None  # noqa: S101
                a = inner_tensors["a"]
                if type(a) is torch.Tensor:
                    assert outer_size is not None  # noqa: S101
                    assert outer_stride is not None  # noqa: S101
                return LocalSubclass(a, outer_size, outer_stride)

        def fn(x):
            return x * 2

        # === example subclass defined locally (error) ===
        local_sub = LocalSubclass(torch.randn(3))
        with self.assertRaisesRegex(
            PackageError, "Please define the class at global scope"
        ):
            self._test_serialization("TENSOR_SUBCLASS_METADATA_MATCH", fn, local_sub)

        # === example subclass with None extra metadata ===
        from torch.testing._internal.two_tensor import TwoTensor

        tt = TwoTensor(torch.randn(3), torch.randn(3))
        ref, loaded = self._test_serialization("TENSOR_SUBCLASS_METADATA_MATCH", fn, tt)
        self._test_check_fn(ref, loaded, {"x": tt}, True)
        self._test_check_fn(ref, loaded, {"x": torch.ones_like(tt)}, True)

        # used below for convenience; returned func accepts some metadata and whether the
        # guard is expected to pass for the given subclass type
        def _get_meta_test_check_fn(ref, loaded, subclass_type):
            def _f(meta, expected, ref=ref, loaded=loaded, subclass_type=subclass_type):
                self._test_check_fn(
                    ref,
                    loaded,
                    {"x": subclass_type(torch.randn(3), extra=meta)},
                    expected,
                )

            return _f

        # === example subclass with extra metadata ===
        extra_meta = {
            "foo": 5,
            "bar": "hello",
        }
        sub = SubclassWithMeta(torch.randn(3), extra=extra_meta)
        ref, loaded = self._test_serialization(
            "TENSOR_SUBCLASS_METADATA_MATCH", fn, sub
        )
        self._test_check_fn(ref, loaded, {"x": sub}, True)
        check_with_meta = _get_meta_test_check_fn(ref, loaded, SubclassWithMeta)
        check_with_meta(dict(extra_meta), True)
        # different "foo"
        check_with_meta({"foo": 6, "bar": "hello"}, False)
        # different "bar"
        check_with_meta({"foo": 5, "bar": "world"}, False)

        # === example subclass with custom metadata guard logic ===
        sub = SubclassWithCustomMetadataGuard(torch.randn(3), extra=extra_meta)
        ref, loaded = self._test_serialization(
            "TENSOR_SUBCLASS_METADATA_MATCH", fn, sub
        )
        self._test_check_fn(ref, loaded, {"x": sub}, True)
        check_with_meta = _get_meta_test_check_fn(
            ref, loaded, SubclassWithCustomMetadataGuard
        )
        check_with_meta(dict(extra_meta), True)
        # different "foo"; custom logic says this is okay
        check_with_meta({"foo": 6, "bar": "hello"}, True)
        # different "bar"
        check_with_meta({"foo": 5, "bar": "world"}, False)

        # === example subclass with subclass inner tensor ===
        sub = SubclassWithSubclassInnerTensor(torch.randn(3), extra=extra_meta)
        ref, loaded = self._test_serialization(
            "TENSOR_SUBCLASS_METADATA_MATCH", fn, sub
        )
        self._test_check_fn(ref, loaded, {"x": sub}, True)
        check_with_meta = _get_meta_test_check_fn(
            ref, loaded, SubclassWithSubclassInnerTensor
        )
        check_with_meta(dict(extra_meta), True)
        # different "foo"
        check_with_meta({"foo": 6, "bar": "hello"}, False)
        # different "bar"
        check_with_meta({"foo": 5, "bar": "world"}, False)

    @unittest.skipIf(not torch.distributed.is_available(), "requires torch.distributed")
    def test_transparent_subclass_tensor_match(self):
        # AsyncCollectiveTensor is a transparent traceable wrapper subclass: its
        # __torch_dispatch__ desugars ops to the inner tensor, so
        # torch.empty_like(act) returns a plain Tensor and drops the subclass
        # type. Guard-state serialization must round-trip such an input by
        # unflattening through the recorded pytype rather than type(meta_tensor)
        # (which would be torch.Tensor, with no __tensor_unflatten__).
        from torch.distributed._functional_collectives import AsyncCollectiveTensor

        def fn(w):
            return w.sum()

        base = torch.randn(3, 4)
        ref, loaded = self._test_serialization(
            "TENSOR_MATCH", fn, AsyncCollectiveTensor(base)
        )
        self._test_check_fn(ref, loaded, {"w": AsyncCollectiveTensor(base)}, True)
        # The reloaded guard must also match the resolved plain Tensor -- the
        # ACT->Tensor reuse this relaxation enables, and the case that matters
        # for precompile under FSDP+TP.
        self._test_check_fn(ref, loaded, {"w": base}, True)

    def test_dict_keys_type_local(self):
        def fn(x, t):
            if t.__name__ == "dict_keys":
                return x + 1
            return x - 1

        dict_keys = type({}.keys())
        x = torch.randn(3)
        ref, loaded = self._test_serialization("EQUALS_MATCH", fn, x, dict_keys)
        self._test_check_fn(ref, loaded, {"x": x, "t": dict_keys}, True)
        self._test_check_fn(ref, loaded, {"x": x, "t": type({}.values())}, False)

    def test_equals_match(self):
        def fn(x, y):
            # CustomConstantType is registered as a pytree constant so this should
            # result in an EQUALS_MATCH guard.
            if x in y:
                return torch.zeros(3)
            return torch.ones(3)

        x = CustomConstantType(4, 5)
        y = [CustomConstantType(2, 3), CustomConstantType(4, 5)]
        ref, loaded = self._test_serialization("EQUALS_MATCH", fn, x, y)
        self._test_check_fn(ref, loaded, {"x": x, "y": y}, True)
        # custom __eq__ says that CustomConstantType(4, 5) == CustomConstantType(4, 9)
        self._test_check_fn(
            ref,
            loaded,
            {
                "x": CustomConstantType(4, 5),
                "y": [CustomConstantType(2, 3), CustomConstantType(4, 9)],
            },
            True,
        )
        self._test_check_fn(ref, loaded, {"x": x, "y": []}, False)
        self._test_check_fn(
            ref,
            loaded,
            {
                "x": x,
                "y": [CustomConstantType(2, 3), CustomConstantType(6, 7)],
            },
            False,
        )

    def test_autocast_equals_match(self):
        class Module(torch.nn.Module):
            def __init__(self, ctx):
                super().__init__()
                self.ctx = ctx

            def forward(self, x):
                with self.ctx:
                    return x @ x

        module = Module(torch.amp.autocast("cpu", dtype=torch.bfloat16))
        x = torch.randn(4, 4)
        ref, loaded = self._test_serialization("EQUALS_MATCH", module, x)
        self._test_check_fn(ref, loaded, {"self": module, "x": x}, True)

        module.ctx = torch.amp.autocast("cpu", dtype=torch.bfloat16)
        self._test_check_fn(ref, loaded, {"self": module, "x": x}, True)

        module.ctx = torch.amp.autocast("cpu", dtype=torch.float16)
        self._test_check_fn(ref, loaded, {"self": module, "x": x}, False)

    def test_constant_match(self):
        # === bool constant ===
        def fn(x, y):
            if y:
                return x + 1
            return x + 2

        x = torch.randn(3)
        y = True

        ref, loaded = self._test_serialization("CONSTANT_MATCH", fn, x, y)
        self._test_check_fn(ref, loaded, {"x": x, "y": y}, True)
        self._test_check_fn(ref, loaded, {"x": torch.randn(3), "y": True}, True)
        self._test_check_fn(ref, loaded, {"x": torch.randn(4), "y": True}, True)
        # guard should fail for different y value
        self._test_check_fn(ref, loaded, {"x": torch.randn(3), "y": False}, False)

        # === None constant ===
        def fn(x, y):
            if y is None:
                return x + 1
            return x + 2

        x = torch.randn(3)
        y = None

        ref, loaded = self._test_serialization("CONSTANT_MATCH", fn, x, y)
        self._test_check_fn(ref, loaded, {"x": x, "y": y}, True)
        self._test_check_fn(ref, loaded, {"x": torch.randn(3), "y": None}, True)
        self._test_check_fn(ref, loaded, {"x": torch.randn(4), "y": None}, True)
        # guard should fail for non-None y value
        self._test_check_fn(ref, loaded, {"x": torch.randn(3), "y": 5}, False)
        self._test_check_fn(ref, loaded, {"x": torch.randn(3), "y": True}, False)

        # === int constant ===
        def fn(x, y):
            return x + y

        x = torch.randn(3)
        y = 5

        ref, loaded = self._test_serialization("CONSTANT_MATCH", fn, x, y)
        self._test_check_fn(ref, loaded, {"x": x, "y": y}, True)
        self._test_check_fn(ref, loaded, {"x": torch.randn(3), "y": 5}, True)
        self._test_check_fn(ref, loaded, {"x": torch.randn(4), "y": 5}, True)
        # guard should fail for different y value
        self._test_check_fn(ref, loaded, {"x": torch.randn(3), "y": 6}, False)

    def test_class_match(self):
        def fn(x):
            # usage of this context manager installs a FUNCTION_MATCH guard
            with torch.no_grad():
                y = x * 2
            return y

        x = torch.randn(3)

        ref, loaded = self._test_serialization("CLASS_MATCH", fn, x)
        self._test_check_fn(ref, loaded, {"x": x}, True)
        with mock.patch.object(torch, "no_grad", torch.enable_grad):
            self._test_check_fn(ref, loaded, {"x": x}, False)

    def test_class_match_on_a_local_class(self):
        class Local:
            pass

        def fn(x):
            if isinstance(x, Local):
                return x
            return x + 1

        # A <locals> class does not unpickle to the loading process's class.
        with self.assertRaisesRegex(
            PackageError, "CLASS_MATCH guard cannot be serialized."
        ):
            self._test_serialization("CLASS_MATCH", fn, torch.randn(3))

    def test_class_match_on_a_builtin_class(self):
        def fn(x):
            for i, y in enumerate([x, x]):
                x = x + y * i
            return x

        x = torch.randn(3)

        ref, loaded = self._test_serialization("CLASS_MATCH", fn, x)
        self._test_check_fn(ref, loaded, {"x": x}, True)
        with mock.patch.object(builtins, "enumerate", list):
            self._test_check_fn(ref, loaded, {"x": x}, False)

    def test_guard_on_an_attribute_of_a_builtin(self):
        def fn(x):
            return x + 1 if len.__name__ == "len" else x - 1

        real_len = builtins.len

        def renamed(obj):
            return real_len(obj)

        x = torch.randn(3)
        ref, loaded = self._test_serialization("EQUALS_MATCH", fn, x)
        self._test_check_fn(ref, loaded, {"x": x}, True)
        with mock.patch.object(builtins, "len", renamed):
            self._test_check_fn(ref, loaded, {"x": x}, False)

    def test_module_match(self):
        def fn(x):
            return x + math.sqrt(2)

        x = torch.randn(3)

        ref, loaded = self._test_serialization("MODULE_MATCH", fn, x)
        self._test_check_fn(ref, loaded, {"x": x}, True)
        with mock.patch.dict(globals(), {"math": cmath}):
            self._test_check_fn(ref, loaded, {"x": x}, False)

    def test_id_match_on_an_enum_member(self):
        def fn(x):
            if _MODE is _Mode.FAST:
                return x + 1
            return x - 1

        x = torch.randn(3)

        ref, loaded = self._test_serialization("ID_MATCH", fn, x)
        self._test_check_fn(ref, loaded, {"x": x}, True)
        with mock.patch.dict(globals(), {"_MODE": _Mode.SLOW}):
            self._test_check_fn(ref, loaded, {"x": x}, False)

    def test_id_match_on_a_typing_alias(self):
        def fn(x):
            if _ALIAS is typing.List:  # noqa: UP006
                return x + 1
            return x - 1

        x = torch.randn(3)

        # typing.List pickles as a reference to the typing.List global, so the
        # guard survives serialization instead of being dropped.
        ref, loaded = self._test_serialization("ID_MATCH", fn, x)
        self._test_check_fn(ref, loaded, {"x": x}, True)
        with mock.patch.dict(globals(), {"_ALIAS": typing.Dict}):  # noqa: UP006
            self._test_check_fn(ref, loaded, {"x": x}, False)

    def test_id_match_on_a_member_of_a_nested_enum(self):
        def fn(x):
            if _LEVEL is _EnumOwner.Level.LOW:
                return x + 1
            return x - 1

        x = torch.randn(3)

        ref, loaded = self._test_serialization("ID_MATCH", fn, x)
        self._test_check_fn(ref, loaded, {"x": x}, True)
        with mock.patch.dict(globals(), {"_LEVEL": _EnumOwner.Level.HIGH}):
            self._test_check_fn(ref, loaded, {"x": x}, False)

    def test_id_match_on_an_enum_member_whose_value_does_not_round_trip(self):
        def fn(x):
            if _BY_OBJECT is _ByObject.A:
                return x + 1
            return x - 1

        x = torch.randn(3)

        ref, loaded = self._test_serialization("ID_MATCH", fn, x)
        self._test_check_fn(ref, loaded, {"x": x}, True)
        with mock.patch.dict(globals(), {"_BY_OBJECT": _ByObject.B}):
            self._test_check_fn(ref, loaded, {"x": x}, False)

    def test_id_match_on_a_builtin_function(self):
        def fn(x):
            return _torch_add(x, 1)

        x = torch.randn(3)

        ref, loaded = self._test_serialization("ID_MATCH", fn, x)
        self._test_check_fn(ref, loaded, {"x": x}, True)
        with mock.patch.dict(globals(), {"_torch_add": torch.sub}):
            self._test_check_fn(ref, loaded, {"x": x}, False)

    def test_id_match_on_a_custom_op_def(self):
        def fn(x):
            return _custom_triple(x) + 1

        x = torch.randn(3)

        ref, loaded = self._test_serialization("ID_MATCH", fn, x)
        self._test_check_fn(ref, loaded, {"x": x}, True)
        with mock.patch.dict(globals(), {"_custom_triple": _custom_halve}):
            self._test_check_fn(ref, loaded, {"x": x}, False)

    def test_portable_identity_guard_values(self):
        class Local:
            pass

        impostor = collections.namedtuple("Point", ["x"], module=__name__)
        impostor.__qualname__ = _TupleOwner.Point.__qualname__
        cases = [
            (math, True),
            (math.sqrt, True),
            (_wrapped_target, True),
            (_Mode.SLOW, True),
            (_EnumOwner.Level.LOW, True),
            (_Perm.R | _Perm.W, False),
            (_NameClash["name"], True),
            # Its __reduce__ names the typing global it is.
            (typing.List, True),  # noqa: UP006
            (typing.Optional, True),
            # A subscripted alias is not a global of typing.
            (typing.List[int], False),  # noqa: UP006
            (_REDUCES_TO_A_CALL, False),
            (_SENTINEL, True),
            (_COPYREG_TO_ITSELF, True),
            # Each reduction names something other than the object itself.
            (_COPYREG_TO_ANOTHER_GLOBAL, False),
            (_REDUCES_TO_ANOTHER_GLOBAL, False),
            (_REDUCES_TO_A_MISSING_NAME, False),
            (_REDUCES_FROM_A_MISSING_MODULE, False),
            (_MODULE_RAISES, False),
            (_UNHASHABLE_MODULE, False),
            (_REDUCE_EX_BY_VALUE, False),
            # The guard-state pickler refuses an instance of a nested class.
            (_NESTED_SENTINEL, False),
            (types.ModuleType("_unregistered"), False),
            (Local, False),
            # Its __qualname__ leads to _wrapped_target instead.
            (_wraps_wrapper, False),
            (_TupleOwner.Point, True),
            (impostor, False),
            # The guard-state pickler refuses a class with a nested metaclass.
            (_WithNestedMeta, False),
            # Bound to the module's Random instance, with no __module__.
            (random.random, False),
            # pybind11: bound to an instance, so its __qualname__ names the
            # instance's type and leads to a different object.
            (torch._C._get_tracing_state, False),
        ]
        dispatch = {
            _CopyregToItself: lambda _: "_COPYREG_TO_ITSELF",
            _CopyregToAnotherGlobal: lambda _: "_ALIAS",
        }
        for value, expected in cases:
            with (
                self.subTest(value=value),
                mock.patch.dict(copyreg.dispatch_table, dispatch),
            ):
                self.assertEqual(
                    is_portable_identity_guard("ID_MATCH", (), value), expected
                )
                if expected and not isinstance(value, types.ModuleType):
                    buf = io.BytesIO()
                    GuardsStatePickler({id(value): value}, {}, {}, {}, buf).dump(value)
                    self.assertIs(load_guards_state(buf.getvalue()), value)

    def test_identity_check_reduces_only_a_module_global(self):
        # Reducing runs user code, so an instance that is not one of its
        # module's globals is refused without it.
        self.assertFalse(is_portable_identity_guard("ID_MATCH", (), _CountsReduces()))
        self.assertEqual(_CountsReduces.calls, 0)

    def test_class_match_on_a_named_tuple_nested_in_a_class(self):
        def fn(x):
            if isinstance(x, _TupleOwner.Point):
                return x
            return x + 1

        x = torch.randn(3)
        ref, loaded = self._test_serialization("CLASS_MATCH", fn, x)
        self._test_check_fn(ref, loaded, {"x": x}, True)
        with mock.patch.object(_TupleOwner, "Point", tuple):
            self._test_check_fn(ref, loaded, {"x": x}, False)

    @parametrize("present", [False, True])
    def test_slot_presence(self, present):
        def fn(x, obj):
            return x + getattr(obj, "global_add", 1) + getattr(obj, "global_add", 2)

        x, holder = torch.ones(1), SlottedByName()
        if present:
            holder.global_add = 2
        ref, loaded = self._test_serialization("SLOT_PRESENCE", fn, x, holder)
        for manager in (ref, loaded):
            self.assertEqual(str(manager).count("___slot_is_set"), 1)
        inputs = {"x": x, "obj": holder}
        self._test_check_fn(ref, loaded, inputs, True)
        if present:
            del holder.global_add
        else:
            holder.global_add = 3
        self._test_check_fn(ref, loaded, inputs, False)

    def test_guarded_user_object_prunes_unguarded_attributes(self):
        def fn(x, holder):
            return x * holder.scale

        x = torch.randn(3)

        ref, loaded = self._test_serialization("CONSTANT_MATCH", fn, x, LockHolder(2))
        self._test_check_fn(ref, loaded, {"x": x, "holder": LockHolder(2)}, True)
        self._test_check_fn(ref, loaded, {"x": x, "holder": LockHolder(3)}, False)

    def test_guarded_user_object_with_a_reducer_is_pickled_whole(self):
        def fn(x, holder):
            return x * holder.scale

        x = torch.randn(3)
        holder = ReducedHolder(2, {"mode": "eval"})

        # __reduce__ passes the unguarded cfg to __init__, which would fail on
        # the pruning sentinel at load.
        ref, loaded = self._test_serialization("CONSTANT_MATCH", fn, x, holder)
        self._test_check_fn(ref, loaded, {"x": x, "holder": holder}, True)
        self._test_check_fn(
            ref, loaded, {"x": x, "holder": ReducedHolder(3, {})}, False
        )

    def test_guarded_enum_member_keeps_its_value(self):
        def fn(x, mode):
            if mode is _Schedule.WARMUP:
                return x + 1
            return x - 1

        x = torch.randn(3)

        ref, loaded = self._test_serialization("ID_MATCH", fn, x, _Schedule.WARMUP)
        self._test_check_fn(ref, loaded, {"x": x, "mode": _Schedule.WARMUP}, True)
        self._test_check_fn(ref, loaded, {"x": x, "mode": _Schedule.STEADY}, False)

    def test_constant_class_is_kept_whole_for_its_equals_match(self):
        def fn(x, plan):
            if isinstance(plan, _Plan):
                return x * 2
            return x

        x = torch.randn(3)

        ref, loaded = self._test_serialization(
            "EQUALS_MATCH", fn, x, _Plan(_Phase(0.1))
        )
        self._test_check_fn(ref, loaded, {"x": x, "plan": _Plan(_Phase(0.1))}, True)
        self._test_check_fn(ref, loaded, {"x": x, "plan": _Plan(_Phase(1.0))}, False)

    def test_object_inside_a_constant_class_is_kept_whole(self):
        def fn(x, plan, stage):
            if isinstance(plan, _StagedPlan):
                return x * stage.lr
            return x

        def inputs(steps):
            stage = _Stage(2.0, steps)
            return {"x": torch.ones(3), "plan": _StagedPlan(stage), "stage": stage}

        # A guard reads stage.lr, but plan's EQUALS_MATCH compares stage whole,
        # steps included.
        ref, loaded = self._test_serialization(
            ("EQUALS_MATCH", "CONSTANT_MATCH"), fn, *inputs([4, 4]).values()
        )
        self._test_check_fn(ref, loaded, inputs([4, 4]), True)
        self._test_check_fn(ref, loaded, inputs([8, 8]), False)

    def test_tensor_subclass_ctx_object_is_kept_whole(self):
        def fn(x):
            return x * x.extra.scale

        def sub(blocks):
            return SubclassWithMeta(torch.randn(3), extra=_Layout(2, blocks))

        # blocks is read by no guard, but TENSOR_SUBCLASS_METADATA_MATCH
        # compares the whole __tensor_flatten__ ctx that holds the layout.
        ref, loaded = self._test_serialization(
            ("TENSOR_SUBCLASS_METADATA_MATCH", "CONSTANT_MATCH"), fn, sub([4, 4])
        )
        self._test_check_fn(ref, loaded, {"x": sub([4, 4])}, True)
        self._test_check_fn(ref, loaded, {"x": sub([8, 8])}, False)

    def test_tensor_subclass_ctx_object_is_kept_when_another_object_holds_it(self):
        def fn(holder, x):
            return x * holder.scale

        def inputs(blocks):
            layout = _Layout(2, blocks)
            x = SubclassWithMeta(torch.randn(3), extra=layout)
            return {"holder": _LayoutHolder(3, layout), "x": x}

        # holder is pickled first, and no guard reads its layout, the very
        # object the subclass's ctx holds.
        ref, loaded = self._test_serialization(
            ("TENSOR_SUBCLASS_METADATA_MATCH", "CONSTANT_MATCH"),
            fn,
            *inputs([4, 4]).values(),
        )
        self._test_check_fn(ref, loaded, inputs([4, 4]), True)
        self._test_check_fn(ref, loaded, inputs([8, 8]), False)

    def test_object_inside_an_opaque_constant_is_kept_whole(self):
        def fn(x, const, stage):
            if isinstance(const, CustomConstantType):
                return x * stage.lr
            return x

        def inputs(steps):
            stage = _Stage(2.0, steps)
            const = CustomConstantType(stage, 0)
            return {"x": torch.ones(3), "const": const, "stage": stage}

        # A guard reads stage.lr, but const's EQUALS_MATCH compares const.a,
        # which is stage, whole.
        ref, loaded = self._test_serialization(
            ("EQUALS_MATCH", "CONSTANT_MATCH"), fn, *inputs([4, 4]).values()
        )
        self._test_check_fn(ref, loaded, inputs([4, 4]), True)
        self._test_check_fn(ref, loaded, inputs([8, 8]), False)

    @parametrize("inner_tensor", [False, True])
    @parametrize("via_holder", [False, True])
    @parametrize("tensor_guard", [False, True])
    def test_implicit_order_alias_keeps_ancestors_and_metadata(
        self, inner_tensor, via_holder, tensor_guard
    ):
        def fn(holder, module, x):
            mapping = holder.cfg if via_holder else module.mapping
            size = len(tuple(mapping)) + len(tuple(module.mapping))
            return x + size + hasattr(module, "mapping") + hasattr(holder, "cfg")

        def inputs(blocks):
            module = torch.nn.Module()
            x = SubclassWithMeta(torch.ones(3), extra=blocks)
            unused = x.a if inner_tensor else blocks
            module.mapping = dict(unused=unused, lock=threading.Lock())
            holder = LockHolder(2)
            holder.cfg = module.mapping
            return {"holder": holder, "module": module, "x": x}

        kinds = ["HASATTR", "TENSOR_SUBCLASS_METADATA_MATCH"]
        if tensor_guard:
            kinds.append("TENSOR_MATCH")
        check = self._roundtrip_checks(kinds, fn, inputs([4, 4]))
        check(inputs([4, 4]), True)
        check(inputs([8, 8]), False)
        invalid = inputs([4, 4])
        del invalid["module"].mapping
        check(invalid, False)
        state = load_guards_state(self._cached_guards_state).output_graph
        source = "L['holder'].cfg" if via_holder else "L['module'].mapping"
        self.assertIn(source, {s.name for s in state.guard_on_key_order})
        scope = state.local_scope
        self.assertIs(scope["holder"].cfg, scope["module"].mapping)
        self.assertIsInstance(scope["holder"].lock, _Missing)

    @parametrize("mapping", [_ODictSubclass, _ODictNoKeys, _DictLookup, _DictGetattr])
    def test_implicit_dictionary_keeps_shared_subclass_state(self, mapping):
        def fn(x, owner, other):
            return x + len(owner), tuple(other)

        def inputs(key="unused"):
            shared = ["saved"]
            owner = mapping(a=1, b=shared)
            owner.tag = "saved"
            owner.slot = owner
            return {"x": torch.ones(1), "owner": owner, "other": {key: shared}}

        kinds = ("TYPE_MATCH", "DICT_KEYS_MATCH", "TENSOR_MATCH")
        check = self._roundtrip_checks(kinds, fn, inputs())
        check(inputs(), True)
        check(inputs("changed"), False)
        scope = self._saved_scope
        owner = scope["owner"]
        self.assertEqual(owner["b"], ["saved"])
        self.assertIs(owner["b"], scope["other"]["unused"])
        self.assertIs(owner.slot, owner)
        self.assertEqual(owner.tag, "saved")

    def test_tensor_subclass_ctx_dict_key_is_kept_whole(self):
        def fn(x, stage):
            return x * stage.lr

        def inputs(steps):
            stage = _Stage(2.0, steps)
            x = SubclassWithMeta(torch.randn(3), extra={stage: "warmup"})
            return {"x": x, "stage": stage}

        # stage is only a key of the ctx dict, which the guard compares whole.
        ref, loaded = self._test_serialization(
            ("TENSOR_SUBCLASS_METADATA_MATCH", "CONSTANT_MATCH"),
            fn,
            *inputs([4, 4]).values(),
        )
        self._test_check_fn(ref, loaded, inputs([4, 4]), True)
        self._test_check_fn(ref, loaded, inputs([8, 8]), False)

    def test_nested_guarded_user_objects_are_pruned_in_turn(self):
        def fn(x, holder):
            return x * holder.scale.scale

        x = torch.randn(3)

        ref, loaded = self._test_serialization(
            "CONSTANT_MATCH", fn, x, LockHolder(LockHolder(2))
        )
        self._test_check_fn(
            ref, loaded, {"x": x, "holder": LockHolder(LockHolder(2))}, True
        )
        self._test_check_fn(
            ref, loaded, {"x": x, "holder": LockHolder(LockHolder(3))}, False
        )

    def test_attribute_guarded_through_another_object_is_kept(self):
        def fn(x, a, b):
            return x * a.scale + b.scale.scale

        def inputs(inner):
            shared = LockHolder(inner)
            a = LockHolder(2)
            a.shared = shared
            return {"x": x, "a": a, "b": LockHolder(shared)}

        x = torch.randn(3)
        args = inputs(3)

        # a.shared is unguarded through a but guarded through b.
        ref, loaded = self._test_serialization(
            "CONSTANT_MATCH", fn, x, args["a"], args["b"]
        )
        self._test_check_fn(ref, loaded, inputs(3), True)
        self._test_check_fn(ref, loaded, inputs(4), False)

    def test_attribute_shared_with_an_object_pickled_whole_is_kept(self):
        def fn(x, holder, wrapper):
            return x * holder.scale + wrapper.scale

        def inputs(scale):
            wrapper = ReducedHolder(scale, {"mode": "eval"})
            holder = LockHolder(2)
            holder.cfg = wrapper.cfg
            return {"x": x, "holder": holder, "wrapper": wrapper}

        x = torch.randn(3)

        # holder is pickled first and no guard reads holder.cfg, the very dict
        # wrapper's __reduce__ passes to __init__ at load.
        ref, loaded = self._test_serialization(
            "CONSTANT_MATCH", fn, *inputs(3).values()
        )
        self._test_check_fn(ref, loaded, inputs(3), True)
        self._test_check_fn(ref, loaded, inputs(4), False)

    @parametrize("as_view", [False, True])
    @parametrize("iterate", [False, True])
    @parametrize(
        "mapping_type",
        [dict, LockDict, OrderedDict, functools.partial(defaultdict, list)],
    )
    def test_dictionary_keys_prune_unused_values(self, as_view, iterate, mapping_type):
        def fn(x, cfg):
            return x + len(cfg), tuple(cfg) if iterate else None

        mapping = mapping_type(a=threading.Lock(), b=threading.Lock())
        if mapping_type is collections.OrderedDict:
            mapping.unused = threading.Lock()
        inputs = {"x": torch.ones(1), "cfg": mapping.keys() if as_view else mapping}

        structure = ("TYPE_MATCH", "SEQUENCE_LENGTH")
        order = ("DICT_KEYS_MATCH", "ORDERED_DICT_ORDER_MATCH")
        check = self._roundtrip_checks(structure + order, fn, inputs)
        fresh = mapping_type(a=1, b=2)
        check({**inputs, "cfg": fresh.keys() if as_view else fresh}, True)
        saved = self._saved_scope["cfg"]
        if as_view:
            saved = gc.get_referents(saved)[0]
        self.assertEqual(list(saved), ["a", "b"])
        self.assertIsInstance(saved["a"], _Missing)
        self.assertIsInstance(saved["b"], _Missing)
        value = mapping.pop("b")
        check(inputs, False)
        mapping["c"] = value
        check(inputs, as_view and mapping_type in (dict, OrderedDict) and not iterate)

    @parametrize("use_mode", [False, True])
    @parametrize(
        "mapping_type",
        [dict, LockDict, _ODictCustomInit, functools.partial(defaultdict, list)],
    )
    def test_keys_views_in_mode_or_annotation(self, use_mode, mapping_type):
        other = mapping_type()
        other.update(a=threading.Lock(), b=1)
        if isinstance(other, OrderedDict):
            del other["constructor"]
            other.move_to_end("a")
        mode = GlobalTorchFunctionMode()
        mode.views = (dict.keys(other), other.keys())
        with mode if use_mode else torch.fx.traceback.annotate({"views": mode.views}):
            self._test_serialization("TENSOR_MATCH", lambda x: x + 1, torch.ones(1))
        graph = load_guards_state(self._cached_guards_state).output_graph
        modes = graph.torch_function_mode_stack
        first, second = modes[-1].views if use_mode else graph.fx_annotation["views"]
        self.assertEqual(([*second], type(second)), ([*other], type(other.keys())))
        owner = gc.get_referents(first)[0]
        self.assertIs(owner, gc.get_referents(second)[0])
        self.assertIs(type(owner), type(other))

    @parametrize(
        "mapping_type",
        [ReduceDictionary, InstanceReducedDict, DescriptorReducedDict]
        + [MetaclassReducedDict, _PropertyReducedDict, _NamespaceMetaDict]
        + [NamespaceReducedDict, InheritedNamespaceReducedDict],
    )
    def test_dictionary_reducer_keeps_constructor_values(self, mapping_type):
        def fn(x, cfg):
            return x + len(cfg)

        cfg = mapping_type(DictionaryToken())
        if mapping_type is InstanceReducedDict or isinstance(cfg, NamespaceReducedDict):
            cfg.__reduce_ex__ = functools.partial(ClassReducedDict.__reduce_ex__, cfg)
        inputs = {"x": torch.ones(1), "cfg": cfg}
        check = self._roundtrip_checks(("TYPE_MATCH", "SEQUENCE_LENGTH"), fn, inputs)
        self.assertIsInstance(self._saved_scope["cfg"]["token"], DictionaryToken)
        cfg["extra"] = None
        check(inputs, False)

    def test_a_dict_subclass_keeps_its_items_when_pruned(self):
        def fn(x, cfg):
            return x * cfg["lr"]

        x = torch.randn(3)
        # The lock is an unguarded attribute; the items live outside __dict__.
        ref, loaded = self._test_serialization("CONSTANT_MATCH", fn, x, LockDict(lr=2))
        self._test_check_fn(ref, loaded, {"x": x, "cfg": LockDict(lr=2)}, True)
        self._test_check_fn(ref, loaded, {"x": x, "cfg": LockDict(lr=3)}, False)

    @parametrize("caching_precompile", (False, True))
    def test_closure_match(self, caching_precompile):
        def fn(x):
            # usage of this global function installs a CLOSURE_MATCH guard
            return global_func(x)

        x = torch.randn(3)
        with torch._dynamo.config.patch(caching_precompile=caching_precompile):
            ref, loaded = self._test_serialization("CLOSURE_MATCH", fn, x)
        self._test_check_fn(ref, loaded, {"x": x}, True)
        # The saved guard compares code by value rather than identity, so it
        # matches the loading process's own copy of the function.
        copy = types.FunctionType(global_func.__code__.replace(), globals())
        self.assertIsNot(copy.__code__, global_func.__code__)
        with mock.patch.dict(globals(), {"global_func": copy}):
            self.assertFalse(ref.check({"x": x}))
            self.assertTrue(loaded.check({"x": x}))
        with mock.patch.dict(globals(), {"global_func": lambda x: x + 2}):
            self._test_check_fn(ref, loaded, {"x": x}, False)

    @parametrize("caching_precompile", (False, True))
    def test_closure_match_without_module_globals(self, caching_precompile):
        namespace = {}
        exec("def global_func(x):\n    return x + 1\n", namespace)

        def fn(x):
            return global_func(x)

        # No importable module owns these globals, so a loading process has no
        # way to find the function's globals again.
        with (
            torch._dynamo.config.patch(caching_precompile=caching_precompile),
            mock.patch.dict(globals(), {"global_func": namespace["global_func"]}),
            self.assertRaisesRegex(
                PackageError, "CLOSURE_MATCH guard cannot be serialized."
            ),
        ):
            self._test_serialization("CLOSURE_MATCH", fn, torch.randn(3))

    def test_native_method_match(self):
        def fn(x):
            return double_apply(x)

        self.assertTrue(is_portable_function_guard("ID_MATCH", double_apply))
        x = torch.randn(3)
        ref, loaded = self._test_serialization("ID_MATCH", fn, x)
        # The capture process installs the same rewritten guard.
        saved = self._cached_saved_gm
        self._test_check_fn(ref, loaded, {"x": x}, True)
        with mock.patch.dict(globals(), {"double_apply": _DoubleFn.apply}):
            self.assertFalse(ref.check({"x": x}))
            self.assertTrue(loaded.check({"x": x}))
            self.assertTrue(saved.check({"x": x}))
        with mock.patch.dict(globals(), {"double_apply": _TripleFn.apply}):
            self._test_check_fn(ref, loaded, {"x": x}, False)
            self.assertFalse(saved.check({"x": x}))
        for gm in (loaded, saved):
            # An object whose __eq__ always answers True is still rejected.
            with mock.patch.dict(globals(), {"double_apply": mock.ANY}):
                self.assertFalse(gm.check({"x": x}))
            # A repeat of the last matched object is accepted without comparing.
            self.assertTrue(gm.check({"x": x}))
            with mock.patch(
                "torch._dynamo.guards._native_method_matches",
                side_effect=AssertionError,
            ):
                self.assertTrue(gm.check({"x": x}))

    def test_native_method_match_needs_a_receiver_by_reference(self):
        class LocalFn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                return x * 2

        local_apply = LocalFn.apply

        def fn(x):
            return local_apply(x)

        self.assertTrue(is_portable_function_guard("CLOSURE_MATCH", double_apply))
        self.assertFalse(is_portable_function_guard("ID_MATCH", local_apply))
        self.assertFalse(is_portable_function_guard("CLOSURE_MATCH", local_apply))
        with self.assertRaises(PackageError):
            self._test_serialization("ID_MATCH", fn, torch.randn(3))

    def test_sequence_length(self):
        # tuple input installs a SEQUENCE_LENGTH guard
        def fn(t, x):
            return t[1] + x

        t = tuple(torch.randn(3) for _ in range(3))
        x = torch.randn(3)

        ref, loaded = self._test_serialization("SEQUENCE_LENGTH", fn, t, x)
        self._test_check_fn(ref, loaded, {"x": x, "t": t}, True)
        self._test_check_fn(
            ref,
            loaded,
            {
                "x": torch.randn(3),
                "t": tuple(torch.randn(3) for _ in range(3)),
            },
            True,
        )
        # different types in tuple of same length shouldn't fail SEQUENCE_LENGTH guard
        # (it should fail the separate TYPE_MATCH guard but that isn't tested here)
        self._test_check_fn(ref, loaded, {"x": torch.randn(3), "t": (0, 1, 2)}, True)
        # different length tuple
        self._test_check_fn(
            ref,
            loaded,
            {
                "x": torch.randn(3),
                "t": tuple(torch.randn(3) for _ in range(4)),
            },
            False,
        )

    def test_tuple_iterator_len(self):
        def fn(t, x):
            if len(list(t)) > 2:
                return x * 2
            return x + 1

        tup = (1, 2, 3)
        x = torch.randn(3)

        # func to generate kwargs; useful for avoiding iterator exhaustion issues
        def _gen_kwargs(tup=tup, x=x):
            return {"t": iter(tup), "x": x}

        ref, loaded = self._test_serialization(
            "TUPLE_ITERATOR_LEN", fn, _gen_fn=_gen_kwargs
        )

        # same tuple
        self._test_check_fn(ref, loaded, {"t": iter(tup), "x": x}, True)
        self._test_check_fn(ref, loaded, {"t": iter(tup), "x": torch.randn(4)}, True)
        # same length tuple, different contents
        self._test_check_fn(ref, loaded, {"t": iter((3, 2, 1)), "x": x}, True)
        self._test_check_fn(
            ref, loaded, {"t": iter((3, 2, 1)), "x": torch.randn(4)}, True
        )
        # different tuple lengths
        self._test_check_fn(ref, loaded, {"t": iter((1, 2)), "x": x}, False)
        self._test_check_fn(
            ref, loaded, {"t": iter((1, 2)), "x": torch.randn(4)}, False
        )
        self._test_check_fn(ref, loaded, {"t": iter((1, 2, 3, 4)), "x": x}, False)
        self._test_check_fn(
            ref, loaded, {"t": iter((1, 2, 3, 4)), "x": torch.randn(4)}, False
        )

    def test_range_iterator_match(self):
        def fn(x, r):
            y = x
            for val in r:
                y = x + val
            return y

        x = torch.randn(3)

        def _gen_kwargs(x=x):
            return {"x": x, "r": iter(range(2, 15, 3))}

        ref, loaded = self._test_serialization(
            "RANGE_ITERATOR_MATCH", fn, _gen_fn=_gen_kwargs
        )

        # same range
        self._test_check_fn(ref, loaded, {"x": x, "r": iter(range(2, 15, 3))}, True)
        self._test_check_fn(
            ref, loaded, {"x": torch.randn(4), "r": iter(range(2, 15, 3))}, True
        )
        # equivalent even with different end
        self._test_check_fn(ref, loaded, {"x": x, "r": iter(range(2, 16, 3))}, True)
        self._test_check_fn(
            ref, loaded, {"x": torch.randn(4), "r": iter(range(2, 16, 3))}, True
        )
        # different start
        self._test_check_fn(ref, loaded, {"x": x, "r": iter(range(1, 15, 3))}, False)
        self._test_check_fn(
            ref, loaded, {"x": torch.randn(4), "r": iter(range(1, 15, 3))}, False
        )
        # different end resulting in different values
        self._test_check_fn(ref, loaded, {"x": x, "r": iter(range(2, 18, 3))}, False)
        self._test_check_fn(
            ref, loaded, {"x": torch.randn(4), "r": iter(range(2, 18, 3))}, False
        )
        # different step
        self._test_check_fn(ref, loaded, {"x": x, "r": iter(range(2, 15, 4))}, False)
        self._test_check_fn(
            ref, loaded, {"x": torch.randn(4), "r": iter(range(2, 15, 4))}, False
        )

    def test_count_iterator_match(self):
        def fn(x, counter):
            return x + next(counter)

        x = torch.randn(3)

        def _gen_kwargs(x=x):
            return {"x": x, "counter": itertools.count(2, 3)}

        ref, loaded = self._test_serialization(
            "COUNT_ITERATOR_MATCH", fn, _gen_fn=_gen_kwargs
        )

        self._test_check_fn(
            ref, loaded, {"x": x, "counter": itertools.count(2, 3)}, True
        )
        self._test_check_fn(
            ref,
            loaded,
            {"x": torch.randn(4), "counter": itertools.count(2, 3)},
            True,
        )
        self._test_check_fn(
            ref, loaded, {"x": x, "counter": itertools.count(5, 3)}, False
        )
        self._test_check_fn(
            ref, loaded, {"x": x, "counter": itertools.count(2, 4)}, False
        )

    def test_supported_nodes_dict_keys_match(self):
        def fn(x):
            return pytree.tree_leaves(x)[0] + 1

        ref, loaded = self._test_serialization(
            "DICT_KEYS_MATCH", fn, {"t": torch.randn(3)}
        )
        self._test_check_fn(ref, loaded, {"x": {"t": torch.randn(3)}}, True)
        self._test_check_fn(ref, loaded, {"x": {}}, False)

        # Sticky flag must survive pickling so load keeps keys-match instead of
        # re-promoting SUPPORTED_NODES to DICT_VERSION.
        guards_state = torch._dynamo.package.load_guards_state(
            self._cached_guards_state
        )
        self.assertTrue(
            any(g._force_dict_keys_match for g in guards_state.output_graph.guards)
        )

        # Loaded keys-match guard must observe SUPPORTED_NODES key changes, not
        # only changes to the user input dict.
        class _TmpPytreeNode:
            def __init__(self, x):
                self.x = x

        inputs = {"x": {"t": torch.randn(3)}}
        self.assertTrue(loaded.check(inputs))
        try:
            pytree.register_pytree_node(
                _TmpPytreeNode,
                lambda n: ([n.x], None),
                lambda xs, _: _TmpPytreeNode(xs[0]),
            )
            self.assertFalse(loaded.check(inputs))
        finally:
            pytree._deregister_pytree_node(_TmpPytreeNode)

    def test_dict_contains(self):
        def fn(x):
            if x.__contains__("t"):
                return x["t"] + 1
            else:
                return torch.ones(3)

        ref, loaded = self._test_serialization(
            "DICT_CONTAINS", fn, {"t": torch.randn(3)}
        )

        self._test_check_fn(ref, loaded, {"x": {"t": torch.randn(3)}}, True)
        self._test_check_fn(ref, loaded, {"x": {}}, False)
        self._test_check_fn(
            ref, loaded, {"x": {"t": torch.randn(3), "d": torch.randn(3)}}, True
        )

    def test_bool_match(self):
        def fn(x, b):
            if b:
                return x + 1
            else:
                return x + 2

        ref, loaded = self._test_serialization("BOOL_MATCH", fn, torch.randn(3), True)

        self._test_check_fn(ref, loaded, {"x": torch.randn(3), "b": True}, True)
        self._test_check_fn(ref, loaded, {"x": torch.randn(3), "b": False}, False)
        self._test_check_fn(ref, loaded, {"x": torch.randn(3), "b": None}, False)

    def test_none_match(self):
        def fn(x, b):
            if b is None:
                return x + 1
            else:
                return x + 2

        ref, loaded = self._test_serialization("NONE_MATCH", fn, torch.randn(3), None)

        self._test_check_fn(ref, loaded, {"x": torch.randn(3), "b": None}, True)
        self._test_check_fn(ref, loaded, {"x": torch.randn(3), "b": False}, False)
        self._test_check_fn(ref, loaded, {"x": torch.randn(3), "b": True}, False)

    def test_id_match(self):
        def fn(x):
            return x + id(x)

        with self.assertRaisesRegex(
            PackageError, "ID_MATCH guard cannot be serialized."
        ):
            self._test_serialization("ID_MATCH", fn, torch.randn(3))

    @torch._dynamo.config.patch(caching_precompile=True)
    def test_id_match_with_config(self):
        def fn(x):
            return x + id(x)

        ref, loaded = self._test_serialization("ID_MATCH", fn, torch.randn(3))
        self._test_check_fn(ref, loaded, {"x": torch.randn(3)}, True)

        def fn(x):
            # usage of this context manager installs a CLASS_MATCH guard
            with torch.no_grad():
                y = x * 2
            return y

        ref, loaded = self._test_serialization("CLASS_MATCH", fn, torch.randn(3))
        self._test_check_fn(ref, loaded, {"x": torch.randn(3)}, True)

    def test_dispatch_key_set_match(self):
        def fn(x, dks):
            if dks.has("CPU"):
                return torch.sin(x + 1)
            else:
                return torch.sin(x - 1)

        x = torch.randn(3)
        dks = torch._C._dispatch_keys(x)
        ref, loaded = self._test_serialization("DISPATCH_KEY_SET_MATCH", fn, x, dks)

        self._test_check_fn(ref, loaded, {"x": x, "dks": dks}, True)

        x = torch.randn(3, device="meta")
        dks = torch._C._dispatch_keys(x)
        self._test_check_fn(ref, loaded, {"x": x, "dks": dks}, False)

    def test_dual_level(self):
        def fn(x):
            with torch.autograd.forward_ad.dual_level():
                return x + 1

        x = torch.randn(3)
        ref, loaded = self._test_serialization("DUAL_LEVEL", fn, x)

        self._test_check_fn(ref, loaded, {"x": x}, True)
        with torch.autograd.forward_ad.dual_level():
            self._test_check_fn(ref, loaded, {"x": x}, False)

    def test_functorch_stack_match(self):
        # Test when functorch stack is empty.
        def fn(x):
            return torch.func.jvp(torch.sin, (x,), (x,))

        x = torch.randn(3, 4)
        ref, loaded = self._test_serialization("FUNCTORCH_STACK_MATCH", fn, x)

        self._test_check_fn(ref, loaded, {"x": x}, True)
        with torch._functorch.vmap.vmap_increment_nesting(2, "error"):
            self._test_check_fn(ref, loaded, {"x": x}, False)

        def fn(x):
            def g(x):
                return torch.vmap(torch.func.grad(torch.sin))(x)

            return torch.vmap(g)(x)

        x = torch.randn(4, 5)
        ref, loaded = self._test_serialization("FUNCTORCH_STACK_MATCH", fn, x)
        self._test_check_fn(ref, loaded, {"x": x}, True)
        with torch._functorch.eager_transforms.grad_increment_nesting():
            self._test_check_fn(ref, loaded, {"x": x}, False)

        # Test when there are more than 0 functorch layers.
        # Simulate the case where torch.compile is nested inside eager transforms.

        # Case 1: vmap
        def fn(x):
            return x.sum()

        ref = loaded = None

        def run(x):
            nonlocal ref, loaded
            # Turn off automatic dynamic shape to so that functionalization
            # doesn't produce extra SymInt to serialize.
            with torch._dynamo.config.patch(automatic_dynamic_shapes=False):
                ref, loaded = self._test_serialization("FUNCTORCH_STACK_MATCH", fn, x)
            return fn(x)

        torch.vmap(run)(x)

        self._test_check_fn(ref, loaded, {"x": x}, False)
        with torch._functorch.vmap.vmap_increment_nesting(1, "error"):
            self._test_check_fn(ref, loaded, {"x": x}, True)
            with torch._functorch.vmap.vmap_increment_nesting(1, "error"):
                self._test_check_fn(ref, loaded, {"x": x}, False)

        with torch._functorch.eager_transforms.grad_increment_nesting():
            self._test_check_fn(ref, loaded, {"x": x}, False)

        # Case 2: grad
        x = torch.randn(3, 2)
        ref = loaded = None
        torch.func.grad(run)(x)
        self._test_check_fn(ref, loaded, {"x": x}, False)
        with torch._functorch.eager_transforms.grad_increment_nesting():
            self._test_check_fn(ref, loaded, {"x": x}, True)
            with torch._functorch.eager_transforms.grad_increment_nesting():
                self._test_check_fn(ref, loaded, {"x": x}, False)

        with torch._functorch.vmap.vmap_increment_nesting(1, "error"):
            self._test_check_fn(ref, loaded, {"x": x}, False)

        # Case 3: jvp + vmap
        x = torch.randn(3, 4)
        ref = loaded = None

        def fn(x):
            return torch.func.jvp(torch.sin, (x,), (x,))

        torch.func.jvp(torch.vmap(run), (x,), (x,))
        self._test_check_fn(ref, loaded, {"x": x}, False)

        with torch._functorch.eager_transforms.jvp_increment_nesting():
            with torch._functorch.vmap.vmap_increment_nesting(1, "error"):
                self._test_check_fn(ref, loaded, {"x": x}, True)

        with torch._functorch.vmap.vmap_increment_nesting(1, "error"):
            with torch._functorch.eager_transforms.jvp_increment_nesting():
                self._test_check_fn(ref, loaded, {"x": x}, False)

        # Case 4: functionalize
        x = torch.randn(3, 2)
        ref = loaded = None
        torch.func.functionalize(run)(x)
        self._test_check_fn(ref, loaded, {"x": x}, False)

        torch._C._functorch._func_increment_nesting(True)
        try:
            self._test_check_fn(ref, loaded, {"x": x}, True)
        finally:
            torch._C._functorch._func_decrement_nesting()

        with torch._functorch.eager_transforms.jvp_increment_nesting():
            self._test_check_fn(ref, loaded, {"x": x}, False)

        # Case 5: vmap + grad
        def fn(x):
            return x.sum()

        x = torch.randn(3, 2)
        ref = loaded = None
        torch.vmap(torch.func.grad(run))(x)
        self._test_check_fn(ref, loaded, {"x": x}, False)
        with torch._functorch.vmap.vmap_increment_nesting(1, "error"):
            with torch._functorch.eager_transforms.grad_increment_nesting():
                self._test_check_fn(ref, loaded, {"x": x}, True)

        with torch._functorch.eager_transforms.grad_increment_nesting():
            with torch._functorch.vmap.vmap_increment_nesting(1, "error"):
                self._test_check_fn(ref, loaded, {"x": x}, False)

        with torch._functorch.vmap.vmap_increment_nesting(1, "error"):
            self._test_check_fn(ref, loaded, {"x": x}, False)

        with torch._functorch.eager_transforms.grad_increment_nesting():
            self._test_check_fn(ref, loaded, {"x": x}, False)

    def test_set_copy_order_after_round_trip(self):
        def fn(x, keys):
            return x + next(iter(keys.copy()))

        x = torch.ones(1)
        values = (38, 88, 444, 428, 17)
        sparse, compact = _FrozenSetSubclass(values), _FrozenSetSubclass(set(values))
        self.assertNotEqual(tuple(sparse), tuple(sparse.copy()))
        self.assertEqual(tuple(compact), tuple(compact.copy()))
        ref, loaded = self._test_serialization("SET_COPY_ORDER", fn, x, sparse)
        self._test_check_fn(
            ref, loaded, {"x": x, "keys": _FrozenSetSubclass(values)}, True
        )
        self._test_check_fn(ref, loaded, {"x": x, "keys": compact}, False)

    def test_duplicate_input(self):
        def fn(x, x_):
            return x + x_

        x = torch.randn(3, 2)
        ref, loaded = self._test_serialization("DUPLICATE_INPUT", fn, x, x)

        self._test_check_fn(ref, loaded, {"x": x, "x_": x}, True)
        self._test_check_fn(ref, loaded, {"x": x, "x_": torch.randn(3, 2)}, False)

    def test_weakref_alive(self):
        mod = torch.nn.Linear(10, 10, bias=False)
        for p in mod.parameters():
            p.grad = torch.rand_like(p)

        opt = torch.optim.SGD(mod.parameters(), lr=0.1)

        def fn():
            params = []
            opt._init_group(opt.param_groups[0], params, [], [])
            return params[0].sum()

        with self.assertRaisesRegex(
            PackageError, "WEAKREF_ALIVE guard cannot be serialized"
        ):
            with torch.set_grad_enabled(False):
                self._test_serialization("WEAKREF_ALIVE", fn)

    def test_mapping_keys_check(self):
        def fn(mp):
            return mp["a"] + 1

        mp = types.MappingProxyType({"a": torch.randn(3, 2), "b": torch.randn(3, 2)})
        ref, loaded = self._test_serialization("MAPPING_KEYS_CHECK", fn, mp)
        self._test_check_fn(ref, loaded, {"mp": mp}, True)
        self._test_check_fn(
            ref,
            loaded,
            {
                "mp": types.MappingProxyType(
                    {"b": torch.randn(3, 2), "a": torch.randn(3, 2)}
                )
            },
            False,
        )
        self._test_check_fn(
            ref, loaded, {"mp": types.MappingProxyType({"a": torch.randn(3, 2)})}, False
        )

    @parametrize("guard_type", [None, "CONSTANT_MATCH"])
    def test_set_literal_order_after_round_trip(self, guard_type):
        def fn(x, keys):
            return x + next(iter(dict.fromkeys(keys)))

        class IntSubclass(int):
            def __eq__(self, other):
                raise AssertionError("set order guard called subclass equality")

            __hash__ = int.__hash__

        x = torch.ones(1)
        keys, reordered = (set(seq) for seq in ((-1, -2, 1), (-2, -1, 1)))
        ref, loaded = self._test_serialization(guard_type, fn, x, keys)
        self._test_check_fn(ref, loaded, {"x": x, "keys": keys}, True)
        for invalid in (
            reordered,
            {-1, -2, True},
            frozenset(keys),
        ):
            self._test_check_fn(ref, loaded, {"x": x, "keys": invalid}, False)
        if guard_type is None:
            inputs = {"x": x, "keys": {-1, -2, IntSubclass(1)}}
            self._test_check_fn(ref, loaded, inputs, False)
            with torch._dynamo.config.patch(caching_precompile=True):
                reloaded = torch._dynamo.package.load_guard_manager(
                    load_guards_state(self._cached_guards_state),
                    self._cached_f_code,
                    fn.__globals__,
                )
            self._test_check_fn(ref, reloaded, {"x": x, "keys": keys}, True)
            self._test_check_fn(ref, reloaded, {"x": x, "keys": reordered}, False)

    def test_filter_set_literal_order_by_position(self):
        def fn(x, keys):
            return x + next(iter(dict.fromkeys(keys)))

        def second_position(guards):
            return [g.orig_guard.name == "___set_getitem(L['keys'], 1)" for g in guards]

        x = torch.ones(1)
        seq = (38, 88, 444, 428)
        keys = set(seq)
        observed = tuple(keys)[1]
        different = {0, observed}
        self.assertEqual(tuple(different)[1], observed)
        ref, loaded = self._test_serialization(second_position, fn, x, keys)
        self._test_check_fn(ref, loaded, {"x": x, "keys": different}, True)
        self._test_check_fn(ref, loaded, {"x": x, "keys": {1, 2}}, False)

    @parametrize("freeze", [False, True])
    def test_set_copy_order_after_insertion_round_trip(self, freeze):
        def fn(x, keys):
            copied = keys.copy()
            copied.add(22)
            return x + (next(iter(frozenset(copied))) if freeze else tuple(copied)[2])

        x = torch.ones(1)
        first, second = (set(seq) for seq in ((56, -74, 8, 46), (46, 56, -74, 8)))
        self.assertNotEqual(fn(x, first), fn(x, second))
        ref, loaded = self._test_serialization("SET_COPY_ORDER", fn, x, first)
        self._test_check_fn(ref, loaded, {"x": x, "keys": first}, True)
        self._test_check_fn(ref, loaded, {"x": x, "keys": second}, False)

    def test_set_copy_pop_cursor_after_round_trip(self):
        def fn(x, keys):
            copied = keys.copy()
            copied.pop()
            copied.add(114)
            return x + copied.pop()

        # Both copies iterate identically before and after the insertion, but their
        # next pops differ because the previously occupied slots were different.
        first, second = (set(seq) for seq in ((124, 44, 68), (44, 124, 68)))
        x = torch.ones(1)
        self.assertNotEqual(fn(x, first), fn(x, second))
        ref, loaded = self._test_serialization("SET_COPY_ORDER", fn, x, first)
        self._test_check_fn(ref, loaded, {"x": x, "keys": first}, True)
        self._test_check_fn(ref, loaded, {"x": x, "keys": second}, False)

    def test_set_layout_after_round_trip(self):
        def fn(x, keys):
            keys.add(2)
            order = tuple(dict.fromkeys(keys))
            # The harness traces after its eager call; restore the original set.
            keys.clear()
            keys.add(1)
            return x + order[0]

        x = torch.ones(1)
        ref, loaded = self._test_serialization("SET_LAYOUT", fn, x, {1})
        self._test_check_fn(ref, loaded, {"x": x, "keys": {1}}, True)
        keys = {9, 1}
        keys.remove(9)
        self.assertEqual(tuple(keys), (1,))
        self._test_check_fn(ref, loaded, {"x": x, "keys": keys}, False)

    def test_ordered_dict_keys_match(self):
        keys = ("layer.0.weight", "layer.1.weight")

        def fn(x, mapping):
            return x + (mapping == collections.OrderedDict.fromkeys(keys, 1))

        x = torch.randn(3)
        mapping = collections.OrderedDict.fromkeys(keys, 1)
        ref, loaded = self._test_serialization(
            "ORDERED_DICT_KEYS_MATCH", fn, x, mapping
        )
        fresh = collections.OrderedDict.fromkeys(
            [key.encode().decode() for key in keys], 1
        )
        self._test_check_fn(ref, loaded, {"x": x, "mapping": fresh}, True)
        fresh.move_to_end(keys[0])
        self._test_check_fn(ref, loaded, {"x": x, "mapping": fresh}, False)

    def test_dict_keys_match(self):
        def fn(x):
            ret = 1
            for k in x:
                ret += x[k]
            return ret

        x = {"a": torch.randn(3, 2), "b": torch.randn(3, 2)}
        ref, loaded = self._test_serialization("DICT_KEYS_MATCH", fn, x)
        self._test_check_fn(ref, loaded, {"x": x}, True)
        self._test_check_fn(
            ref,
            loaded,
            {"x": {"b": torch.randn(3, 2), "a": torch.randn(3, 2)}},
            False,
        )
        self._test_check_fn(ref, loaded, {"x": {"a": torch.randn(3, 2)}}, False)

    def _serialize_hook_guards(self, fn, *args):
        return self._test_serialization("NN_MODULE_HOOKS_DICT_CONTAINS", fn, *args)

    @parametrize("with_kwargs", [False, True])
    def test_forward_pre_hook_membership(self, with_kwargs):
        def hook(module, args, *rest):
            return ((args[0] + 1,), rest[0]) if rest else (args[0] + 1,)

        def make_module(flag):
            module = torch.nn.Identity()
            module.register_forward_pre_hook(hook, with_kwargs=flag)
            return module

        def fn(x, module):
            return module(x)

        x = torch.ones(2)
        ref, loaded = self._serialize_hook_guards(fn, x, make_module(with_kwargs))
        for flag in (with_kwargs, not with_kwargs):
            self._test_check_fn(
                ref, loaded, {"x": x, "module": make_module(flag)}, flag == with_kwargs
            )

    @parametrize("flag_name", ["with_kwargs", "always_call"])
    def test_nn_module_hook_membership(self, flag_name):
        def hook(module, args, *rest):
            return rest[-1] + 1

        def make_module(flags):
            module = torch.nn.Identity()
            for flag in flags:
                module.register_forward_hook(hook, **{flag_name: flag})
            return module

        suffix = "with_kwargs" if flag_name == "with_kwargs" else "always_called"
        flags_attr = f"_forward_hooks_{suffix}"

        def fn(x, module):
            flags = getattr(module, flags_attr)
            return x + sum(
                index + 1
                for index, (key, _) in enumerate(module._forward_hooks.items())
                if key in flags
            )

        x = torch.ones(2)
        module = make_module((False, True))
        inputs = {"x": x, "module": module}
        order = self._roundtrip_checks("ORDERED_DICT_ORDER_MATCH", fn, inputs)
        fresh = make_module((False, True))
        order({**inputs, "module": fresh}, True)
        fresh._forward_hooks.move_to_end(next(iter(fresh._forward_hooks)))
        order({**inputs, "module": fresh}, False)
        ref, loaded = self._serialize_hook_guards(fn, x, module)
        self.assertIn("== (False, True)", str(ref))
        self.assertIn("== (False, True)", str(loaded))
        for flags in ((False, True), (True, False)):
            inputs = {"x": x, "module": make_module(flags)}
            self._test_check_fn(ref, loaded, inputs, flags == (False, True))

        first, second = module._forward_hooks
        flags = getattr(module, flags_attr)
        flags[first] = flags.pop(second)
        self._test_check_fn(ref, loaded, {"x": x, "module": module}, False)
        flags[second] = flags.pop(first)
        # Key storage and the membership mask stay unchanged when linked order changes.
        module._forward_hooks.move_to_end(first)
        self._test_check_fn(ref, loaded, {"x": x, "module": module}, True)

    def test_nested_region_hook_secondary_source(self):
        @torch.compiler.nested_compile_region
        def region(x, module, box):
            return x + sum(key in box.flags for key in module._forward_hooks)

        def fn(x, module, first, second):
            return region(x, module, first), region(x, module, second)

        module = torch.nn.Identity()
        module._forward_hooks.update({1: None, 2: None})
        first = types.SimpleNamespace(flags=collections.OrderedDict({1: True}))
        second = types.SimpleNamespace(flags=collections.OrderedDict({1: True}))
        x = torch.ones(2)
        with mock.patch.object(
            torch.nn.modules.module, "_global_forward_hooks_with_kwargs", first.flags
        ):
            ref, loaded = self._serialize_hook_guards(fn, x, module, first, second)
            inputs = dict(x=x, module=module, first=first, second=second, region=region)
            self._test_check_fn(ref, loaded, inputs, True)
            second.flags.clear()
            self._test_check_fn(ref, loaded, inputs, False)

    @parametrize("global_flags", [False, True])
    @parametrize("populated", [False, True])
    def test_nested_region_hook_membership(self, global_flags, populated):
        def hook(module, args, *rest):
            return rest[-1] * 10 + len(rest)

        first, second = torch.nn.Identity(), torch.nn.Identity()
        for module in (first, second):
            module._forward_hooks.update({1: hook, 2: hook})
            if populated:
                module._forward_hooks_with_kwargs[1] = True
        flags = collections.OrderedDict.fromkeys((7,) if populated else (), True)
        if global_flags:
            second._forward_hooks = collections.OrderedDict({3: hook, 4: hook})

        @torch.compiler.nested_compile_region
        def region(x, module, flags):
            if global_flags:
                return x + sum(key in flags for key in module._forward_hooks)
            return module(x)

        def fn(x, first, second):
            return region(x, first, flags), region(x, second, flags)

        x = torch.ones(2)
        registry_name = "_global_forward_hooks_with_kwargs"
        with mock.patch.object(torch.nn.modules.module, registry_name, flags):
            ref, loaded = self._serialize_hook_guards(fn, x, first, second)
            inputs = {"x": x, "first": first, "second": second, "flags": flags}
            self._test_check_fn(ref, loaded, inputs, True)
            if global_flags:
                with mock.patch.object(
                    torch.nn.modules.module, registry_name, collections.OrderedDict()
                ):
                    flags[3] = True
                    self._test_check_fn(ref, loaded, inputs, False)
            else:
                second._forward_hooks_with_kwargs.clear()
                second._forward_hooks_with_kwargs[2] = True
                self._test_check_fn(ref, loaded, inputs, False)

    @parametrize("flag_name", ["with_kwargs", "always_call"])
    @parametrize("replace_registry", [False, True])
    def test_global_hook_membership(self, flag_name, replace_registry):
        def hook(module, args, *rest):
            return rest[-1]

        hook_api = torch.nn.modules.module
        suffix = "with_kwargs" if flag_name == "with_kwargs" else "always_called"
        registry_name = f"_global_forward_hooks_{suffix}"
        flags = getattr(hook_api, registry_name)
        self.enterContext(mock.patch.dict(flags))
        handle = self.enterContext(
            hook_api.register_module_forward_hook(hook, **{flag_name: True})
        )

        def fn(x, module):
            return x + sum(key in flags for key in module._forward_hooks)

        x = torch.ones(2)
        module = torch.nn.Identity()
        local_handle = module.register_forward_hook(hook)
        ref, loaded = self._serialize_hook_guards(fn, x, module)
        inputs = {"x": x, "module": module, "flags": flags}
        self._test_check_fn(ref, loaded, inputs, True)
        replacement = collections.OrderedDict() if replace_registry else flags
        with mock.patch.object(hook_api, registry_name, replacement):
            self._test_check_fn(ref, loaded, inputs, True)
            hooks = module._forward_hooks
            hooks[handle.id] = hooks.pop(local_handle.id)
            self._test_check_fn(ref, loaded, inputs, False)

    @torch._dynamo.config.patch("skip_nnmodule_hook_guards", False)
    def test_empty_nn_module_hooks_dict(self):
        class Module(torch.nn.Module):
            def forward(self, x: torch.Tensor):
                return x + 1

        m = Module()

        def fn(x):
            return m(x)

        x = torch.ones(2, dtype=torch.float32)
        ref, loaded = self._test_serialization("EMPTY_NN_MODULE_HOOKS_DICT", fn, x)
        self._test_check_fn(ref, loaded, {"m": m, "x": x}, True)

        h = m.register_forward_hook(lambda *args, **kwargs: None)
        self._test_check_fn(ref, loaded, {"m": m, "x": x}, False)
        h.remove()

        h = m.register_forward_pre_hook(lambda *args, **kwargs: None)
        self._test_check_fn(ref, loaded, {"m": m, "x": x}, False)
        h.remove()

        h = m.register_backward_hook(lambda *args, **kwargs: None)
        self._test_check_fn(ref, loaded, {"m": m, "x": x}, False)
        h.remove()

    def test_loaded_nested_module_keeps_its_bookkeeping_containers(self):
        # _parameters/_buffers/_modules are exact dicts and
        # _non_persistent_buffers_set an exact set, so persistent_id would prune
        # an unguarded one to the sentinel: nn.Module.__getattr__ indexes the
        # dicts on every attribute miss, register_buffer and __setattr__ index
        # the set. A module-scope class, so the outer module loads as its own
        # type rather than as the bare nn.Module a <locals> class becomes.
        def fn(m, x):
            return m(x)

        m = GlobalNestedModule()
        m.register_buffer("scratch", torch.zeros(1), persistent=False)
        self._test_serialization("TENSOR_MATCH", fn, m, torch.randn(2, 10))
        loaded = load_guards_state(self._cached_guards_state).output_graph
        loaded = loaded.local_scope["m"]
        self.assertIsInstance(loaded, GlobalNestedModule)
        self.assertFalse(hasattr(loaded, "absent"))
        self.assertFalse(hasattr(loaded.linear, "absent"))
        self.assertEqual(loaded.linear.in_features, 10)
        loaded.register_buffer("extra", torch.zeros(1), persistent=False)
        self.assertEqual(loaded._non_persistent_buffers_set, {"scratch", "extra"})

    @torch._dynamo.config.patch(allow_rnn=True)
    def test_loaded_rnn_module_survives_its_own_setstate(self):
        # RNNBase.__setstate__ indexes _all_weights, an unguarded exact list;
        # a module with its own __setstate__ is pickled whole rather than pruned.
        def fn(m, x):
            return m(x)[0]

        lstm, x = torch.nn.LSTM(4, 4), torch.randn(2, 3, 4)
        self._test_serialization("TENSOR_MATCH", fn, lstm, x)
        loaded = load_guards_state(self._cached_guards_state).output_graph
        loaded = loaded.local_scope["m"]
        self.assertIsInstance(loaded, torch.nn.LSTM)
        self.assertEqual(loaded._all_weights, lstm._all_weights)
        self.assertEqual(loaded._flat_weights_names, lstm._flat_weights_names)

    def test_grad_mode(self):
        def fn(x):
            return x + 1

        x = torch.randn(3, 2)
        with torch.enable_grad():
            ref, loaded = self._test_serialization("GLOBAL_STATE", fn, x)
        with torch.no_grad():
            self._test_check_fn(ref, loaded, {"x": x}, False)
        with torch.enable_grad():
            self._test_check_fn(ref, loaded, {"x": x}, True)

    def test_grad_mode_loading(self):
        def fn(x):
            return x + 1

        x = torch.randn(3, 2)
        with torch.enable_grad():
            ref, _ = self._test_serialization("GLOBAL_STATE", fn, x)
        with torch.no_grad():
            # Ensure guards state loading is not affected by the current global grad mode.
            guards_state = load_guards_state(self._cached_guards_state)
            check_fn_manager = CheckFunctionManager(
                self._cached_f_code,
                guards_state.output_graph,
                shape_code_parts=guards_state.shape_code_parts,
            )
            loaded = check_fn_manager.guard_manager
            self._test_check_fn(ref, loaded, {"x": x}, False)

    def test_deterministic_algorithms(self):
        def fn(x):
            return x + 1

        deterministic_restore = torch.are_deterministic_algorithms_enabled()
        try:
            x = torch.randn(3, 2)
            torch.use_deterministic_algorithms(True)
            ref, loaded = self._test_serialization("GLOBAL_STATE", fn, x)
            torch.use_deterministic_algorithms(False)
            self._test_check_fn(ref, loaded, {"x": x}, False)
            torch.use_deterministic_algorithms(True)
            self._test_check_fn(ref, loaded, {"x": x}, True)
        finally:
            torch.use_deterministic_algorithms(deterministic_restore)

    def test_torch_function_state(self):
        def fn(x):
            return x + 1

        x = torch.randn(3, 2)

        class LocalTorchFunctionMode(TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                if kwargs is None:
                    kwargs = {}
                return func(*args, **kwargs)

        with GlobalTorchFunctionMode():
            ref, loaded = self._test_serialization("TORCH_FUNCTION_STATE", fn, x)
            self._test_check_fn(ref, loaded, {"x": x}, True)
        self._test_check_fn(ref, loaded, {"x": x}, False)
        with GlobalTorchFunctionMode():
            ref, loaded = self._test_serialization("GLOBAL_STATE", fn, x)
            self._test_check_fn(ref, loaded, {"x": x}, True)
        with GlobalTorchFunctionMode():
            with torch._C.DisableTorchFunction():
                self._test_check_fn(ref, loaded, {"x": x}, False)
        with self.assertRaisesRegex(
            PackageError,
            "defined in local scope. Please define the class at global scope",
        ):
            with LocalTorchFunctionMode():
                ref, loaded = self._test_serialization("TORCH_FUNCTION_STATE", fn, x)

    @unittest.skipIf(not torch.distributed.is_available(), "requires torch.distributed")
    def test_fsdp_training_state(self):
        from torch.distributed.fsdp._fully_shard._fsdp_common import TrainingState
        from torch.distributed.fsdp._fully_shard._fsdp_param_group import FSDPParamGroup

        param_group = FSDPParamGroup(
            [],  # params: List[nn.Parameter],
            (torch.nn.Linear(1, 1),),  # module: nn.Module,
            None,  # mesh_info: FSDPMeshInfo,
            None,  # post_forward_mesh_info: Optional[FSDPMeshInfo],
            torch.device("cpu"),  # device: torch.device,
            None,  # shard_placement_fn: Optional[Callable],
            None,  # mp_policy: MixedPrecisionPolicy,
            None,  # offload_policy: OffloadPolicy,
        )

        def fn(x):
            with param_group.use_training_state(TrainingState.FORWARD):
                if param_group._training_state == TrainingState.FORWARD:
                    return x + 1
                else:
                    return x - 1

        x = torch.randn(3, 2)

        with torch.enable_grad():
            ref, loaded = self._test_serialization("GLOBAL_STATE", fn, x)
        with torch.no_grad():
            self._test_check_fn(ref, loaded, {"x": x}, False)
        with torch.enable_grad():
            self._test_check_fn(ref, loaded, {"x": x}, True)

    def test_default_device(self):
        device = torch.get_default_device()

        def fn(x):
            return x + 1

        x = torch.randn(3, 2)
        try:
            torch.set_default_device("cpu")
            ref, loaded = self._test_serialization("DEFAULT_DEVICE", fn, x)
            torch.set_default_device("meta")
            self._test_check_fn(ref, loaded, {"x": x}, False)
            torch.set_default_device("cpu")
            self._test_check_fn(ref, loaded, {"x": x}, True)
        finally:
            torch.set_default_device(device)

    def test_autograd_saved_tensors_hooks_compare_by_content(self):
        def pack(x):
            return x * 2

        def unpack(x):
            return x / 2

        def other_unpack(x):
            return x / 3

        def fn(x):
            return x + 1

        def trace(*fns):
            return tuple(torch.fx.symbolic_trace(f) for f in fns)

        x = torch.randn(3, 2)
        captured = trace(pack, unpack)
        with torch.autograd.graph.saved_tensors_hooks(*captured):
            ref, loaded = self._test_serialization(
                "AUTOGRAD_SAVED_TENSORS_HOOKS", fn, x
            )
        # A serving process installs its own copies of the hooks, so the ids
        # the capturing process saw never recur.
        with torch.autograd.graph.saved_tensors_hooks(*trace(pack, unpack)):
            self._test_check_fn(ref, ref, {"x": x}, False)
            self._test_check_fn(loaded, loaded, {"x": x}, True)
        with torch.autograd.graph.saved_tensors_hooks(*trace(pack, other_unpack)):
            self._test_check_fn(loaded, loaded, {"x": x}, False)
        self._test_check_fn(loaded, loaded, {"x": x}, False)
        with torch.autograd.graph.saved_tensors_hooks(*captured):
            self._test_check_fn(ref, loaded, {"x": x}, True)

    def test_autograd_saved_tensors_hooks_compare_user_cache_hash(self):
        def fn(x):
            return x + 1

        def hooks(user_hash):
            pack = torch.fx.symbolic_trace(lambda x: x * 2)
            unpack = torch.fx.symbolic_trace(lambda x: x / 2)
            next(iter(pack.graph.nodes)).meta["user_cache_hash"] = user_hash
            return pack, unpack

        x = torch.randn(3, 2)
        with torch.autograd.graph.saved_tensors_hooks(*hooks("v1")):
            ref, loaded = self._test_serialization(
                "AUTOGRAD_SAVED_TENSORS_HOOKS", fn, x
            )
        with torch.autograd.graph.saved_tensors_hooks(*hooks("v1")):
            self._test_check_fn(loaded, loaded, {"x": x}, True)
        with torch.autograd.graph.saved_tensors_hooks(*hooks("v2")):
            self._test_check_fn(loaded, loaded, {"x": x}, False)

    def test_autograd_saved_tensors_hooks_reuses_result_per_hook_set(self):
        def fn(x):
            return x + 1

        def trace(*fns):
            return tuple(torch.fx.symbolic_trace(f) for f in fns)

        x = torch.randn(3, 2)
        with torch.autograd.graph.saved_tensors_hooks(
            *trace(lambda x: x * 2, lambda x: x / 2)
        ):
            _, loaded = self._test_serialization("AUTOGRAD_SAVED_TENSORS_HOOKS", fn, x)
        matching = trace(lambda x: x * 2, lambda x: x / 2)
        other = trace(lambda x: x * 3, lambda x: x / 3)
        for hooks, expected in ((matching, True), (other, False), (matching, True)):
            with torch.autograd.graph.saved_tensors_hooks(*hooks):
                for _ in range(2):
                    self._test_check_fn(loaded, loaded, {"x": x}, expected)

    def test_autograd_saved_tensors_hooks_rejects_opaque_call(self):
        def fn(x):
            return x + 1

        def hook_calling(target, user_hash=None):
            graph = torch.fx.Graph()
            node = graph.call_function(target, (graph.placeholder("x"),))
            node.meta["is_wrapped"] = True
            if user_hash is not None:
                node.meta["user_cache_hash"] = user_hash
            graph.output(node)
            return torch.fx.GraphModule(torch.nn.Module(), graph)

        def double():
            def scale(x):
                return x * 2

            return scale

        def triple():
            def scale(x):
                return x * 3

            return scale

        def hooks(target, user_hash=None):
            return (
                hook_calling(target, user_hash),
                torch.fx.symbolic_trace(lambda x: x / 2),
            )

        x = torch.randn(3, 2)
        self.assertEqual(hooks(double())[0].code, hooks(triple())[0].code)
        with torch.autograd.graph.saved_tensors_hooks(*hooks(double())):
            _, loaded = self._test_serialization("AUTOGRAD_SAVED_TENSORS_HOOKS", fn, x)
        # The rendered code names scale but not its body, so nothing tells
        # these two apart; the loaded guard accepts neither.
        for target in (double(), triple()):
            with torch.autograd.graph.saved_tensors_hooks(*hooks(target)):
                self._test_check_fn(loaded, loaded, {"x": x}, False)

        with torch.autograd.graph.saved_tensors_hooks(*hooks(double(), "v1")):
            _, loaded = self._test_serialization("AUTOGRAD_SAVED_TENSORS_HOOKS", fn, x)
        with torch.autograd.graph.saved_tensors_hooks(*hooks(double(), "v1")):
            self._test_check_fn(loaded, loaded, {"x": x}, True)
        with torch.autograd.graph.saved_tensors_hooks(*hooks(triple(), "v2")):
            self._test_check_fn(loaded, loaded, {"x": x}, False)

        # A target check_node_safe fails to introspect is unverifiable too, not
        # an error at capture or guard evaluation.
        with (
            torch.autograd.graph.saved_tensors_hooks(*hooks(double(), "v1")),
            mock.patch(
                "torch._functorch._aot_autograd.autograd_cache.check_node_safe",
                side_effect=AttributeError("__name__"),
            ),
        ):
            _, loaded = self._test_serialization("AUTOGRAD_SAVED_TENSORS_HOOKS", fn, x)
            self._test_check_fn(loaded, loaded, {"x": x}, False)

    def test_autograd_saved_tensors_hooks_matches_traced_tensor_methods(self):
        def fn(x):
            return x + 1

        def hooks(dtype):
            return (
                torch.fx.symbolic_trace(lambda x: x.to(dtype)),
                torch.fx.symbolic_trace(lambda x: x.to(torch.float32)),
            )

        x = torch.randn(3, 2)
        with torch.autograd.graph.saved_tensors_hooks(*hooks(torch.bfloat16)):
            _, loaded = self._test_serialization("AUTOGRAD_SAVED_TENSORS_HOOKS", fn, x)
        with torch.autograd.graph.saved_tensors_hooks(*hooks(torch.bfloat16)):
            self._test_check_fn(loaded, loaded, {"x": x}, True)
        with torch.autograd.graph.saved_tensors_hooks(*hooks(torch.float16)):
            self._test_check_fn(loaded, loaded, {"x": x}, False)

    def test_autograd_saved_tensors_hooks_not_inlineable_at_capture(self):
        def fn(x):
            return x + 1

        def hooks():
            return (
                torch.fx.symbolic_trace(lambda x: x * 2),
                torch.fx.symbolic_trace(lambda x: x / 2),
            )

        def capture():
            return self._test_serialization("AUTOGRAD_SAVED_TENSORS_HOOKS", fn, x)

        def capture_under_python_hooks():
            with torch.autograd.graph.saved_tensors_hooks(
                lambda x: x * 2, lambda x: x / 2
            ):
                return capture()

        x = torch.randn(3, 2)
        for ref, loaded in (capture(), capture_under_python_hooks()):
            self._test_check_fn(ref, loaded, {"x": x}, True)
            with torch.autograd.graph.saved_tensors_hooks(
                lambda x: x * 3, lambda x: x / 3
            ):
                self._test_check_fn(ref, loaded, {"x": x}, True)
            with torch.autograd.graph.saved_tensors_hooks(*hooks()):
                self._test_check_fn(ref, loaded, {"x": x}, False)

    def test_shape_env(self):
        def fn(x):
            return x + 1

        x = torch.randn(3, 2)
        ref, loaded = self._test_serialization("SHAPE_ENV", fn, x)
        self._test_check_fn(ref, loaded, {"x": x}, True)

        x = torch.randn(3, 2)
        torch._dynamo.mark_dynamic(x, 0, min=3, max=10)
        ref, loaded = self._test_serialization("SHAPE_ENV", fn, x)
        self._test_check_fn(ref, loaded, {"x": torch.randn(4, 2)}, True)
        self._test_check_fn(ref, loaded, {"x": torch.randn(10, 2)}, True)
        self._test_check_fn(ref, loaded, {"x": torch.randn(11, 2)}, False)
        self._test_check_fn(ref, loaded, {"x": torch.randn(2, 2)}, False)

        x = torch.randn(3, 3, 2)
        torch._dynamo.mark_dynamic(x, 1, min=3, max=10)
        ref, loaded = self._test_serialization("SHAPE_ENV", fn, x)
        self._test_check_fn(ref, loaded, {"x": torch.randn(3, 4, 2)}, True)
        self._test_check_fn(ref, loaded, {"x": torch.randn(3, 10, 2)}, True)
        self._test_check_fn(ref, loaded, {"x": torch.randn(3, 11, 2)}, False)
        self._test_check_fn(ref, loaded, {"x": torch.randn(3, 2, 2)}, False)

    def test_guarded_tensor_attribute_round_trips(self):
        def fn(x):
            return x * x.scale

        x = torch.randn(3)
        x.scale = 2
        ref, loaded = self._test_serialization("EQUALS_MATCH", fn, x)
        same, other = torch.randn(3), torch.randn(3)
        same.scale = 2
        other.scale = 3
        self._test_check_fn(ref, loaded, {"x": same}, True)
        self._test_check_fn(ref, loaded, {"x": other}, False)

    def test_hasattr_only_tensor_attribute_keeps_its_presence(self):
        def fn(x):
            return x + 1 if hasattr(x, "cfg") else x - 1

        x = torch.randn(3)
        x.cfg = object()
        ref, loaded = self._test_serialization("HASATTR", fn, x)
        with_cfg, without_cfg = torch.randn(3), torch.randn(3)
        with_cfg.cfg = object()
        self._test_check_fn(ref, loaded, {"x": with_cfg}, True)
        self._test_check_fn(ref, loaded, {"x": without_cfg}, False)

    def test_guard_reading_a_fake_tensor_owned_name_raises(self):
        def fn(x):
            return x * x.constant[0]

        x = torch.randn(3)
        x.constant = [2]
        with self.assertRaisesRegex(PackageError, "reads 'constant' off a tensor"):
            self._test_serialization("EQUALS_MATCH", fn, x)

    def test_guard_reading_a_literal_fake_tensor_owned_name_warns(self):
        attr = "constant"

        def fn(x):
            return x * getattr(x, attr)

        x = torch.randn(3)
        setattr(x, attr, 2)
        with self.assertLogs("torch._dynamo.guards", "WARNING") as logs:
            ref, loaded = self._test_serialization("EQUALS_MATCH", fn, x)
        self.assertIn(f"'{attr}' attribute holds 2", "\n".join(logs.output))
        # The loaded guard compares against the fake's own metadata.
        self.assertTrue(ref.check({"x": x, "attr": attr}))
        self.assertFalse(loaded.check({"x": x, "attr": attr}))

    def test_dim_markings_round_trip(self):
        def fn(x):
            return x + 1

        x = torch.randn(3, 2)
        torch._dynamo.mark_dynamic(x, 0)
        ref, loaded = self._test_serialization("TENSOR_MATCH", fn, x)
        subset, superset = torch.randn(4, 2), torch.randn(4, 2)
        torch._dynamo.mark_dynamic(subset, 0)
        torch._dynamo.mark_dynamic(superset, [0, 1])
        self._test_check_fn(ref, loaded, {"x": subset}, True)
        self._test_check_fn(ref, loaded, {"x": torch.randn(4, 2)}, True)
        self._test_check_fn(ref, loaded, {"x": superset}, False)

    def test_dim_marking_range_round_trip(self):
        def fn(x):
            return x + 1

        x = torch.randn(3, 2)
        torch._dynamo.mark_dynamic(x, 0, min=2, max=8)
        ref, loaded = self._test_serialization("TENSOR_MATCH", fn, x)
        same, wider = torch.randn(4, 2), torch.randn(4, 2)
        torch._dynamo.mark_dynamic(same, 0, min=2, max=8)
        torch._dynamo.mark_dynamic(wider, 0, min=2, max=9)
        self._test_check_fn(ref, loaded, {"x": same}, True)
        self._test_check_fn(ref, loaded, {"x": wider}, False)

    def test_unbacked_markings_round_trip(self):
        def fn(x):
            return x + 1

        def marked(**kwargs):
            t = torch.randn(4, 2)
            torch._dynamo.decorators.mark_unbacked(t, 0, **kwargs)
            return t

        x = marked(min=2, max=8, shape_id="s")
        ref, loaded = self._test_serialization("TENSOR_MATCH", fn, x)
        same = marked(min=2, max=8, shape_id="s")
        self._test_check_fn(ref, loaded, {"x": same}, True)
        wider = marked(min=2, max=9, shape_id="s")
        self._test_check_fn(ref, loaded, {"x": wider}, False)
        renamed = marked(min=2, max=8, shape_id="t")
        self._test_check_fn(ref, loaded, {"x": renamed}, False)

        def refined_fn(x):
            torch._check(x.shape[0] == 1)
            return x + 1

        def refined_marked(size, static_size=2):
            t = torch.randn(size, static_size)
            torch._dynamo.decorators.mark_unbacked(t, 0)
            return t

        # torch._check replaces the unbacked size with 1; the serialized
        # TENSOR_MATCH must leave that dim unchecked, like the live guard,
        # instead of requiring size 1.
        x = refined_marked(1)
        ref, loaded = self._test_serialization("TENSOR_MATCH", refined_fn, x)
        self._test_check_fn(ref, loaded, {"x": x}, True)
        # The runtime assertion, not either input guard, enforces the refinement.
        self._test_check_fn(ref, loaded, {"x": refined_marked(2)}, True)
        self._test_check_fn(ref, loaded, {"x": refined_marked(2, 3)}, False)

    def test_weak_and_strict_markings_round_trip(self):
        def fn(x):
            return x + 1

        marks = {
            "maybe_mark_dynamic": torch._dynamo.maybe_mark_dynamic,
            "strict_unbacked": functools.partial(
                torch._dynamo.decorators.mark_unbacked, strict=True
            ),
        }
        for name, mark in marks.items():
            with self.subTest(name):
                x = torch.randn(4, 2)
                mark(x, 0)
                ref, loaded = self._test_serialization("TENSOR_MATCH", fn, x)
                same, superset = torch.randn(4, 2), torch.randn(4, 2)
                mark(same, 0)
                mark(superset, 0)
                mark(superset, 1)
                self._test_check_fn(ref, loaded, {"x": same}, True)
                self._test_check_fn(ref, loaded, {"x": superset}, False)

    def test_static_markings_round_trip(self):
        def fn(x):
            return x + 1

        x = torch.randn(3, 2)
        torch._dynamo.mark_static(x, 1)
        ref, loaded = self._test_serialization("TENSOR_MATCH", fn, x)
        same, superset = torch.randn(3, 2), torch.randn(3, 2)
        torch._dynamo.mark_static(same, 1)
        torch._dynamo.mark_static(superset, [0, 1])
        self._test_check_fn(ref, loaded, {"x": same}, True)
        self._test_check_fn(ref, loaded, {"x": superset}, False)

    def test_builtin_match(self):
        def fn(x):
            # usage of getattr() here installs a BUILTIN_MATCH guard
            s = getattr(x, "shape")  # noqa: B009
            return x + s[0]

        x = torch.randn(3)

        ref, loaded = self._test_serialization("BUILTIN_MATCH", fn, x)
        self._test_check_fn(ref, loaded, {"x": x}, True)
        getattr_original = getattr

        def getattr_new(*args, **kwargs):
            return getattr_original(*args, **kwargs)

        builtins_dict = (
            __builtins__ if isinstance(__builtins__, dict) else __builtins__.__dict__
        )
        builtins_dict["getattr"] = getattr_new
        try:
            self._test_check_fn(ref, loaded, {"x": x}, False)
        finally:
            builtins_dict["getattr"] = getattr_original

    def test_skipped_objects(self):
        def foo():
            pass

        class Module(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.code = foo.__code__
                self.foo = foo
                self.p = torch.nn.Parameter(torch.randn(3, 2))

            def forward(self, x):
                z = x + 1
                for p in self.parameters():
                    z += p
                return z

        m = Module()
        ref, loaded = self._test_serialization("TENSOR_MATCH", m, torch.randn(3, 2))
        self._test_check_fn(ref, loaded, {"self": m, "x": torch.randn(3, 2)}, True)

    def test_bound_method_input(self):
        class MyModule(torch.nn.Module):
            def forward(self, foo, x):
                return x + id(type(foo))

        m = MyModule()
        ref, loaded = self._test_serialization(
            "TYPE_MATCH", m, MyClass().add, torch.randn(3, 2)
        )
        self._test_check_fn(
            ref, loaded, {"self": m, "foo": MyClass().add, "x": torch.randn(3, 2)}, True
        )

        with self.assertRaisesRegex(PackageError, "Pass the receiver and bind"):
            self._test_serialization("NATIVE_METHOD_MATCH", m, [].count, torch.ones(1))

    def test_bound_methods_missing(self):
        class MyClass:
            def __getstate__(self):
                raise NotImplementedError

            def add(self, x):
                return x + 1

        def foo(x: torch.Tensor, y: list[MyClass]):
            assert len(y) == 1  # noqa: S101
            return x + 1

        ref, loaded = self._test_serialization(
            "TYPE_MATCH", foo, torch.randn(3, 2), [MyClass()]
        )
        self._test_check_fn(
            ref, loaded, {"x": torch.randn(3, 2), "y": [MyClass()]}, True
        )

    def test_bound_methods_empty(self):
        def foo(x, y):
            assert callable(y[0])  # noqa: S101
            return x + 1

        ref, loaded = self._test_serialization(
            "TYPE_MATCH", foo, torch.randn(3, 2), [MyClassNotSerializable().add]
        )
        self._test_check_fn(
            ref,
            loaded,
            {"x": torch.randn(3, 2), "y": [MyClassNotSerializable().add]},
            True,
        )

    @unittest.skipIf(
        not torch.distributed.is_available(), "Torch distributed is not available"
    )
    def test_ddp_module(self):
        import torch.distributed as dist

        if not dist.is_available():
            self.skipTest("Torch distributed is not available")
        from torch.nn.parallel import DistributedDataParallel as DDP

        tmpfile = tempfile.NamedTemporaryFile()  # noqa: SIM115
        dist.init_process_group(
            backend="gloo", rank=0, world_size=1, init_method=f"file://{tmpfile.name}"
        )
        try:
            unsupported = frozenset(
                torch._dynamo.guards.CheckFunctionManager.UNSUPPORTED_SERIALIZATION_GUARD_TYPES
            )

            def foo(ddp, x):
                return ddp(x)

            def guards_state(ddp_model, x, fn=foo):
                package = CompilePackage(fn)
                torch._dynamo.optimize(
                    package=package,
                    guard_filter_fn=lambda gs: [
                        g.guard_type not in unsupported for g in gs
                    ],
                )(fn)(ddp_model, x)
                self.assertEqual(len(package._codes[fn.__code__].guarded_codes), 1)
                return torch._dynamo.package.load_guards_state(
                    package._codes[fn.__code__].guarded_codes[0].guards_state
                )

            # DDP itself pickles only on the default process group. BatchNorm1d
            # gives the module buffers, which DDP.forward syncs.
            for process_group in (None, dist.new_group([0])):
                for module in (
                    GlobalNestedModule(),
                    torch.nn.Sequential(
                        torch.nn.Linear(10, 10), torch.nn.BatchNorm1d(10)
                    ),
                ):
                    with self.subTest(
                        default_group=process_group is None, module=type(module)
                    ):
                        torch._dynamo.reset()
                        ddp_model = DDP(module, process_group=process_group)
                        x = torch.randn(4, 10)
                        with torch._dynamo.config.patch(nested_graph_breaks=False):
                            state = guards_state(ddp_model, x)
                        loaded = torch._dynamo.package.load_guard_manager(
                            state, foo.__code__, foo.__globals__
                        )
                        self.assertTrue(loaded.check({"ddp": ddp_model, "x": x}))
                        y = torch.randn(4, 11)
                        self.assertFalse(loaded.check({"ddp": ddp_model, "x": y}))

                        # A frame resuming inside DDP.forward guards the type of
                        # its C++ logger, which the state cannot carry: refused
                        # at save (a bypass), not a load that fails.
                        torch._dynamo.reset()
                        with (
                            torch._dynamo.config.patch(nested_graph_breaks=True),
                            self.assertRaisesRegex(
                                PackageError, "DistributedDataParallel.logger"
                            ),
                        ):
                            guards_state(ddp_model, x)

            # Delaying every parameter that needs a gradient returns from
            # DDP.__init__ before the reducer and logger are built (and leaves
            # DDP.forward unusable, so the frame calls the wrapped module). The
            # frozen bias is what DDP's device check reads.
            def bar(ddp, x):
                return ddp.module(x)

            for pg in (None, dist.new_group([0])):
                with self.subTest(all_delayed=True, default_group=pg is None):
                    torch._dynamo.reset()
                    module = torch.nn.Sequential(torch.nn.Linear(10, 10))
                    module[0].bias.requires_grad_(False)
                    ddp_model = DDP(
                        module,
                        process_group=pg,
                        delay_all_reduce_named_params=[("0.weight", module[0].weight)],
                        param_to_hook_all_reduce=module[0].weight,
                    )
                    self.assertFalse(hasattr(ddp_model, "reducer"))
                    # DDP's own pickling still refuses it, at dump not at load.
                    with self.assertRaisesRegex(RuntimeError, "parameter is delayed"):
                        pickle.dumps(ddp_model)
                    x = torch.randn(4, 10)
                    state = guards_state(ddp_model, x, bar)
                    loaded = torch._dynamo.package.load_guard_manager(
                        state, bar.__code__, bar.__globals__
                    )
                    self.assertTrue(loaded.check({"ddp": ddp_model, "x": x}))
        finally:
            dist.destroy_process_group()
            tmpfile.close()

    @parametrize("kind", [_ODictLookup, _ODictSubclass])
    @parametrize("strict", [False, True])
    def test_ordered_dict_view_namespace_after_load(self, kind, strict):
        options = {"guard_filter_fn": lambda gs: [True] * len(gs)} if strict else {}

        @torch.compile(backend="eager", fullgraph=True, options=options)
        def fn(x, mapping):
            return x + len(mapping.keys())

        x, mapping = torch.ones(1), kind(a=1)
        mapping.hits = 0
        compiled = fn.aot_compile(((x, mapping), {}))
        data = AOTCompiledFunction.serialize(compiled).serialized_data
        loaded = AOTCompiledFunction.deserialize(data, guard_globals=globals())
        mapping.hits += 1
        self.assertEqual(loaded(x, mapping), x + 1)
        with mock.patch.dict(vars(mapping), {"keys": lambda: ("a", "b")}):
            self.assertFalse(loaded.guard_check(x, mapping))
        with mock.patch.object(kind, "keys", lambda self: ("a", "b")):
            self.assertFalse(loaded.guard_check(x, mapping))
            loaded = AOTCompiledFunction.deserialize(data, guard_globals=globals())
            self.assertFalse(loaded.guard_check(x, mapping))

    @parametrize("view_cls", [dict, OrderedDict])
    @parametrize("empty", [False, True])
    @parametrize("walk", [False, True])
    @parametrize(
        "kind", [OrderedDict, _ODictSubclass, _ODictNoKeys, _ODictLookup, _ODictGetattr]
    )
    def test_ordered_owner_keys_input_serialization(self, view_cls, empty, walk, kind):
        preserve = kind is not OrderedDict

        def fn(x, view, owner):
            return x + len(owner), tuple(view) if walk else len(view)

        def inputs():
            value = ["saved"] if preserve else threading.Lock()
            owner = kind() if empty else kind(a=1, b=value)
            view = view_cls.keys(owner)
            if not empty:
                owner.move_to_end("a")
            if preserve:
                owner.tag, owner.slot = view, owner
            return {"x": torch.ones(3), "view": view, "owner": owner}

        keys = ("TYPE_MATCH", "DICT_KEYS_MATCH", "SEQUENCE_LENGTH")
        guards = (*keys, "DUPLICATE_INPUT", "ORDERED_DICT_ORDER_MATCH")
        valid = inputs()
        check = self._roundtrip_checks(guards, fn, valid)
        check(inputs(), True)
        scope = self._saved_scope
        saved, view = scope["owner"], scope["view"]
        self.assertIs(gc.get_referents(view)[0], saved)
        self.assertEqual((type(view), [*view]), (type(valid["view"]), [*valid["view"]]))
        if preserve:
            self.assertIs(saved.tag, view)
            self.assertIs(saved.slot, saved)
        owner = valid["owner"]
        check({**valid, "owner": kind(dict.items(owner))}, False)
        if not empty:
            self.assertEqual(list(dict.keys(saved)), ["a", "b"])
            if preserve:
                self.assertEqual(saved["b"], ["saved"])
            else:
                self.assertIsInstance(saved["b"], _Missing)
            owner.move_to_end("b")
            check(valid, view_cls is dict or not walk)
            owner["c"] = owner.pop("b")
            check(valid, False)

    @unittest.skipIf(not torch._has_frozendict, "requires builtins.frozendict")
    def test_frozen_input_keys_view(self):
        def fn(x, view):
            return x + sum(view)

        def inputs(mapping):
            return {"x": torch.ones(1), "view": mapping.keys()}

        first = inputs(builtins.frozendict({1: 2, 3: 4}))
        check = self._roundtrip_checks(
            ("TYPE_MATCH", "EQUALS_MATCH", "SEQUENCE_LENGTH", "TENSOR_MATCH"), fn, first
        )
        check(inputs(builtins.frozendict({1: 20, 3: 40})), True)
        check(inputs(builtins.frozendict({1: 2, 5: 4})), False)
        check(inputs({1: 2, 3: 4}), False)

        view = self._saved_scope["view"]
        self.assertIs(type(view), type(first["view"]))
        self.assertIs(type(gc.get_referents(view)[0]), builtins.frozendict)
        self.assertEqual(list(view), [1, 3])

    def test_dict_keys_serialization(self):
        d = {1: 2, 3: 4}

        def foo(x, y):
            for k in y:
                x += k
            return x

        ref, loaded = self._test_serialization(
            "TYPE_MATCH", foo, torch.randn(3, 2), d.keys()
        )
        self._test_check_fn(
            ref,
            loaded,
            {"x": torch.randn(3, 2), "y": d.keys()},
            True,
        )

    @unittest.skipIf(
        not torch.distributed.is_available(), "Torch distributed is not available"
    )
    def test_unserializable_sharded_tensor(self):
        import torch.distributed as dist

        if not dist.is_available():
            self.skipTest("Torch distributed is not available")

        tmpfile = tempfile.NamedTemporaryFile()  # noqa:SIM115
        dist.init_process_group(
            backend="gloo", rank=0, world_size=1, init_method=f"file://{tmpfile.name}"
        )
        try:
            ChunkShardingSpec = dist._shard.sharding_spec.ChunkShardingSpec
            ShardedTensor = dist._shard.sharded_tensor.ShardedTensor
            tensor = torch.arange(2, dtype=torch.int64)
            local_tensor = torch.unsqueeze(torch.cat([tensor, tensor + 2]), 0)

            sharding_dim = 0
            sharding_spec = ChunkShardingSpec(
                dim=sharding_dim,
                placements=[
                    "rank:0/cpu",
                ],
            )
            st = ShardedTensor._init_from_local_tensor(
                local_tensor, sharding_spec, [1, 4]
            )

            def foo(inputs):
                return inputs.x + 1

            ref, loaded = self._test_serialization(
                "TENSOR_MATCH", foo, Inputs(torch.randn(3, 2), st)
            )
            self._test_check_fn(
                ref, loaded, {"inputs": Inputs(torch.randn(3, 2), st)}, True
            )
        finally:
            dist.destroy_process_group()
            tmpfile.close()

    def test_function_with_wrong_fqn(self):
        def foo(inputs):
            return inputs.x + 1

        x = torch.randn(3, 2)
        ref, loaded = self._test_serialization(
            "TENSOR_MATCH", foo, Inputs(x, global_func_wrong_fqn)
        )
        self._test_check_fn(
            ref, loaded, {"inputs": Inputs(x, global_func_wrong_fqn)}, True
        )

    @unittest.skipIf(
        not torch.distributed.is_available(), "Torch distributed is not available"
    )
    def test_c10d_work(self):
        import torch.distributed as dist

        if not dist.is_available():
            self.skipTest("Torch distributed is not available")

        Work = dist.distributed_c10d.Work

        class DummyWork(Work):
            def __init__(self, should_succeed=True):
                super().__init__()
                self._done = False
                self._should_succeed = should_succeed

            def is_completed(self):
                return self._done

            def is_success(self):
                return self._should_succeed

            def wait(self, timeout=None):
                self._done = True
                if not self._should_succeed:
                    raise RuntimeError("DummyWork failed")
                return self

            def result(self):
                if not self._should_succeed:
                    raise RuntimeError("DummyWork failed")
                return "dummy_result"

        def foo(inputs):
            return inputs.x + 1

        x = torch.randn(3, 2)
        ref, loaded = self._test_serialization(
            "TENSOR_MATCH", foo, Inputs(x, DummyWork())
        )
        self._test_check_fn(ref, loaded, {"inputs": Inputs(x, DummyWork())}, True)

    def test_unused_weakref(self):
        def foo(inputs):
            return inputs.x + 1

        x = torch.randn(3, 2)
        ref, loaded = self._test_serialization(
            "TENSOR_MATCH", foo, Inputs(x, weakref.ref(x))
        )
        self._test_check_fn(ref, loaded, {"inputs": Inputs(x, weakref.ref(x))}, True)

    @unittest.skipIf(
        not torch.distributed.is_available(), "Torch distributed is not available"
    )
    def test_unused_process_group(self):
        import torch.distributed as dist

        if not dist.is_available():
            self.skipTest("Torch distributed is not available")

        def foo(inputs):
            return inputs.x + 1

        tmpfile = tempfile.NamedTemporaryFile()  # noqa: SIM115
        dist.init_process_group(
            backend="gloo",
            init_method=f"file://{tmpfile.name}",
            rank=0,
            world_size=1,
        )

        try:
            pg = dist.distributed_c10d._get_default_group()
            x = torch.randn(3, 2)
            ref, loaded = self._test_serialization("TENSOR_MATCH", foo, Inputs(x, pg))
            self._test_check_fn(ref, loaded, {"inputs": Inputs(x, pg)}, True)
        finally:
            dist.destroy_process_group()
            tmpfile.close()

    def test_unserializable_submodule(self):
        def foo(mod, x):
            return mod(x)

        x = torch.randn(10, 10)
        mod = GlobalNestedModule(ModuleNotSerializable())
        ref, loaded = self._test_serialization("TENSOR_MATCH", foo, mod, x)
        self._test_check_fn(ref, loaded, {"mod": mod, "x": x}, True)

    def test_closure_var_missing(self):
        captured = torch.randn(3, 2)

        def bar(x):
            return x + captured

        def foo(f, x):
            return f(x)

        x = torch.randn(3, 2)
        ref, loaded = self._test_serialization("TENSOR_MATCH", foo, bar, x)
        self._test_check_fn(ref, loaded, {"f": bar, "x": x}, True)

    def test_bound_method_patched_forward(self):
        def forward(x):
            return x + 1

        m = FlatModule()
        m_forward = m.forward
        m.forward = forward

        def foo(f, x):
            assert callable(f)  # noqa: S101
            return f(x)

        x = torch.randn(3, 2)
        ref, loaded = self._test_serialization("TYPE_MATCH", foo, m_forward, x)
        self._test_check_fn(ref, loaded, {"f": m_forward, "x": x}, True)

    def test_guard_on_key_order_with_cache(self):
        def foo(x, mod):
            for y in mod.d.values():
                x *= y
            return x

        x = torch.randn(3, 2)
        d = {"a": 1e9, "b": 1e-9}
        ref, loaded = self._test_serialization(
            "DICT_KEYS_MATCH", foo, x, ModWithDict(d)
        )
        self._test_check_fn(
            ref, loaded, {"x": x, "d": ModWithDict({"b": 1e-9, "a": 1e9})}, False
        )

    def test_global_state_guard_filter(self):
        def foo(x):
            return x + 1

        x = torch.randn(3, 2)

        with torch.no_grad():
            compiled_fn = torch.compile(
                foo,
                backend="eager",
                options={"guard_filter_fn": torch.compiler.skip_all_guards_unsafe},
            )
            compiled_fn(x)

        # Check global guards are gone.
        with torch.enable_grad(), torch.compiler.set_stance("fail_on_recompile"):
            self.assertEqual(compiled_fn(x), foo(x))

    def test_torch_function_state_filter(self):
        def foo(x):
            return x + 1

        x = torch.randn(3, 2)

        with GlobalTorchFunctionMode():
            compiled_fn = torch.compile(
                foo,
                backend="eager",
                options={"guard_filter_fn": torch.compiler.skip_all_guards_unsafe},
            )
            compiled_fn(x)

        # Check global guards are gone.
        with torch.compiler.set_stance("fail_on_recompile"):
            self.assertEqual(compiled_fn(x), foo(x))

    def test_nested_named_tuple(self):
        class NestedTuple(NamedTuple):
            a: int
            b: int
            c: torch.Tensor

        def fn(x: NestedTuple):
            return x.a + x.b + x.c

        x = NestedTuple(1, 2, torch.randn(3, 2))

        ref, loaded = self._test_serialization("TENSOR_MATCH", fn, x)

    def test_sdp_backend_serialization(self):
        def fn(x, backend):
            # Use the backend enum in a guard-producing way
            if backend == torch.nn.attention.SDPBackend.MATH:
                return x + 1
            elif backend == torch.nn.attention.SDPBackend.FLASH_ATTENTION:
                return x + 2
            elif backend == torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION:
                return x + 3
            else:
                return x + 4

        x = torch.randn(3, 2)
        backend = torch.nn.attention.SDPBackend.MATH

        ref, loaded = self._test_serialization("EQUALS_MATCH", fn, x, backend)

        # Test with the same backend
        self._test_check_fn(
            ref, loaded, {"x": x, "backend": torch.nn.attention.SDPBackend.MATH}, True
        )

        # Test with different backends
        self._test_check_fn(
            ref,
            loaded,
            {"x": x, "backend": torch.nn.attention.SDPBackend.FLASH_ATTENTION},
            False,
        )
        self._test_check_fn(
            ref,
            loaded,
            {"x": x, "backend": torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION},
            False,
        )
        self._test_check_fn(
            ref,
            loaded,
            {"x": x, "backend": torch.nn.attention.SDPBackend.CUDNN_ATTENTION},
            False,
        )

    def test_source_serialization(self):
        # Test that "equal" sources with different hashes serialize to the same result
        src1 = LocalSource("x")
        src2 = LocalSource("x")

        # Force different cached hashes to test that serialization excludes _hash
        object.__setattr__(src1, "_hash", 12345)
        object.__setattr__(src2, "_hash", 67890)

        self.assertEqual(pickle.dumps(src1), pickle.dumps(src2))

    def test_source_serialization_init_false_fields(self):
        # Test that source serialization handles fields that are not initialized
        from torch._dynamo.source import DefaultsSource, LocalSource

        base = LocalSource("x")
        source = DefaultsSource(base=base, idx_key=0, is_kw=False)

        # Round-trip through pickle should work even with init=False fields
        restored = pickle.loads(pickle.dumps(source))
        self.assertEqual(source, restored)


@torch._dynamo.config.patch({"strict_precompile": True})
class TestGuardSerializationCUDA(TestGuardSerializationBase):
    hw_classification = HardwareClassification.CUDA

    @unittest.skipIf(not torch.cuda.is_available(), "requires CUDA")
    @torch.compiler.config.patch(compile_on_one_rank=True)
    def test_tensor_match_current_device(self):
        # The relative-device decision must survive a load on a rank whose current
        # device differs from the saving one. The derivation ignores the saved
        # tensor's index -- the one piece of the artifact that is rank-specific --
        # and reads compile_on_one_rank off the saved graph state rather than the
        # loading process's config, so the guard that is rebuilt is the one that
        # was saved.
        from torch._dynamo.package import load_guard_manager, load_guards_state

        def f(x: torch.Tensor):
            return x + 1

        with torch.cuda.device(0):
            ref, _ = self._test_serialization(
                "TENSOR_MATCH", f, torch.randn(4, device="cuda:0")
            )

        with mock.patch("torch.accelerator.current_device_index", return_value=1):
            state = load_guards_state(self._cached_guards_state)
            loaded = load_guard_manager(state, self._cached_f_code, f.__globals__)

        self.assertIn("device=current", "\n".join(loaded.code_parts))

        with torch.cuda.device(0):
            inputs = {"x": torch.randn(4, device="cuda:0")}
            self._test_check_fn(ref, loaded, inputs, True)

    @unittest.skipIf(not torch.cuda.is_available(), "requires CUDA")
    def test_tensor_match_current_device_survives_config_change_on_load(self):
        # Whether the index is pinned or relative belongs to the saved guard, not to
        # the loading process. Rebuilding from the loader's own compile_on_one_rank
        # would flip the guard either way: a relaxed one reloaded without CooR would
        # be rebuilt pinned and reject the device it was saved to accept, and a
        # pinned one reloaded with CooR on would be rebuilt relaxed and accept one it
        # was saved to reject.
        from torch._dynamo.package import load_guard_manager, load_guards_state

        def f(x: torch.Tensor):
            return x + 1

        for saved_with_coor in (True, False):
            with (
                torch.compiler.config.patch(compile_on_one_rank=saved_with_coor),
                torch.cuda.device(0),
            ):
                torch._dynamo.reset()
                self._test_serialization(
                    "TENSOR_MATCH", f, torch.randn(4, device="cuda:0")
                )
                saved_state = self._cached_guards_state
                saved_code = self._cached_f_code

            # Load under the opposite setting.
            with torch.compiler.config.patch(compile_on_one_rank=not saved_with_coor):
                state = load_guards_state(saved_state)
                loaded = load_guard_manager(state, saved_code, f.__globals__)

            code = "\n".join(loaded.code_parts)
            if saved_with_coor:
                self.assertIn("device=current", code)
            else:
                self.assertNotIn("device=current", code)


class TestGuardSerializationAccelerator(TestGuardSerializationBase):
    hw_classification = HardwareClassification.ACCELERATOR
    setUp = preserves_device_selection(TestGuardSerializationBase.setUp)
    setUpClass = classmethod(
        preserves_device_selection(TestGuardSerializationBase.setUpClass.__func__)
    )

    @onlyAccelerator
    @torch._dynamo.config.patch({"strict_precompile": True})
    def test_unused_stream(self, device):
        def foo(inputs):
            return inputs.x + 1

        x = torch.randn(3, 2)
        ref, loaded = self._test_serialization(
            "TENSOR_MATCH", foo, Inputs(x, torch.Stream(device=device))
        )
        self._test_check_fn(
            ref, loaded, {"inputs": Inputs(x, torch.Stream(device=device))}, True
        )


instantiate_device_type_tests(
    TestGuardSerializationAccelerator,
    globals(),
    allow_xpu=True,
    allow_mps=True,
)


class SimpleModule(torch.nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.p = torch.nn.Parameter(torch.randn(3, 2))

    def forward(self, x):
        z = x + 1
        for p in self.parameters():
            z += p
        return z


if torch.distributed.is_available() and not IS_MACOS:
    from torch.testing._internal.common_fsdp import FSDPTestMultiThread

    @torch._dynamo.config.patch({"strict_precompile": True})
    class TestGuardSerializationFSDP(TestGuardSerializationBase, FSDPTestMultiThread):
        def setUp(self):
            TestGuardSerializationBase.setUp(self)
            FSDPTestMultiThread.setUp(self)

        @unittest.skipIf(
            TEST_WITH_ASAN or IS_LINUX or TEST_WITH_ROCM,
            "https://github.com/pytorch/pytorch/issues/162793",
        )
        def test_guard_serialization_fsdp_module(self):
            from torch.distributed._tensor import distribute_tensor, Replicate
            from torch.distributed.device_mesh import init_device_mesh
            from torch.distributed.fsdp import fully_shard

            mesh = init_device_mesh(str(torch.get_default_device()), (1,))
            m = SimpleModule(42)
            m = fully_shard(m, mesh=mesh)
            inputs = distribute_tensor(torch.randn(3, 2), mesh, [Replicate()])
            ref, loaded = self._test_serialization("TENSOR_MATCH", m, inputs)
            self._test_check_fn(ref, loaded, {"self": m, "x": inputs}, True)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
