"""
This module provides Source classes that track the origins of values in PyTorch Dynamo.
Sources represent where values come from (e.g. local variables, globals, attributes) and
are used for guard generation and code reconstruction during compilation.

The module includes specialized sources for:
- Local variables and synthetic locals
- Global variables and constants
- Object attributes and method calls
- NN module specialization (specialized vs unspecialized)
- Random values and tensor properties
- Default argument handling
- FSDP (Fully Sharded Data Parallel) modules

Sources play a key role in Dynamo's guard system by tracking value origins for
guard generation, and in code reconstruction by providing methods to rebuild
the code needed to recreate values.
"""

import cmath
import collections
import dataclasses
import enum
import functools
from collections.abc import Callable, Iterable, Iterator
from typing import Any, ClassVar, TYPE_CHECKING

from torch import device as device_type, dtype, layout, memory_format, Size
from torch._guards import (
    ChainedSource,
    dataclass_with_cached_hash,
    Guard,
    GuardSource,
    ReconstructionStatus,
    Source,
)
from torch.utils._pytree import GetAttrKey, MappingKey, SequenceKey

from . import utils
from .bytecode_transformation import (
    create_binary_subscr,
    create_build_tuple,
    create_call_function,
)


if TYPE_CHECKING:
    from .codegen import PyCodegen

# It shouldn't be supported to construct an NNModuleVariable inside an FSDP module,
# so those cases are omitted intentionally

# represents nn.Modules tracked with NNModuleVariable (specialized is implicit in the variable name)
_GUARD_SOURCE_SPECIALIZED_NN_MODULE = {
    GuardSource.LOCAL: GuardSource.LOCAL_SPECIALIZED_NN_MODULE,
    GuardSource.GLOBAL: GuardSource.GLOBAL_SPECIALIZED_NN_MODULE,
    GuardSource.LOCAL_SPECIALIZED_NN_MODULE: GuardSource.LOCAL_SPECIALIZED_NN_MODULE,
    GuardSource.GLOBAL_SPECIALIZED_NN_MODULE: GuardSource.GLOBAL_SPECIALIZED_NN_MODULE,
    # Just to ensure that guard_source() works
    GuardSource.LOCAL_UNSPECIALIZED_NN_MODULE: GuardSource.LOCAL_UNSPECIALIZED_NN_MODULE,
    GuardSource.GLOBAL_UNSPECIALIZED_NN_MODULE: GuardSource.GLOBAL_UNSPECIALIZED_NN_MODULE,
    GuardSource.LOCAL_UNSPECIALIZED_BUILTIN_NN_MODULE: GuardSource.LOCAL_UNSPECIALIZED_BUILTIN_NN_MODULE,
    GuardSource.GLOBAL_UNSPECIALIZED_BUILTIN_NN_MODULE: GuardSource.GLOBAL_UNSPECIALIZED_BUILTIN_NN_MODULE,
    GuardSource.LOCAL_FSDP_MODULE: GuardSource.LOCAL_FSDP_MODULE,
    GuardSource.GLOBAL_FSDP_MODULE: GuardSource.GLOBAL_FSDP_MODULE,
}

# represents nn.Modules tracked with UnspecializedNNModuleVariable
_GUARD_SOURCE_UNSPECIALIZED_NN_MODULE = {
    GuardSource.LOCAL: GuardSource.LOCAL_UNSPECIALIZED_NN_MODULE,
    GuardSource.GLOBAL: GuardSource.GLOBAL_UNSPECIALIZED_NN_MODULE,
    GuardSource.LOCAL_UNSPECIALIZED_NN_MODULE: GuardSource.LOCAL_UNSPECIALIZED_NN_MODULE,
    GuardSource.GLOBAL_UNSPECIALIZED_NN_MODULE: GuardSource.GLOBAL_UNSPECIALIZED_NN_MODULE,
    # this happens for an UnspecializedNNModule submodule on a NNModuleVariable
    GuardSource.LOCAL_SPECIALIZED_NN_MODULE: GuardSource.LOCAL_UNSPECIALIZED_NN_MODULE,
    GuardSource.GLOBAL_SPECIALIZED_NN_MODULE: GuardSource.GLOBAL_UNSPECIALIZED_NN_MODULE,
    # Just to ensure that guard_source() works
    GuardSource.LOCAL_UNSPECIALIZED_BUILTIN_NN_MODULE: GuardSource.LOCAL_UNSPECIALIZED_BUILTIN_NN_MODULE,
    GuardSource.GLOBAL_UNSPECIALIZED_BUILTIN_NN_MODULE: GuardSource.GLOBAL_UNSPECIALIZED_BUILTIN_NN_MODULE,
    GuardSource.LOCAL_FSDP_MODULE: GuardSource.LOCAL_FSDP_MODULE,
    GuardSource.GLOBAL_FSDP_MODULE: GuardSource.GLOBAL_FSDP_MODULE,
}

# represents nn.Modules tracked with UnspecializedBuiltinNNModuleVariable
_GUARD_SOURCE_UNSPECIALIZED_BUILTIN_NN_MODULE = {
    GuardSource.LOCAL: GuardSource.LOCAL_UNSPECIALIZED_BUILTIN_NN_MODULE,
    GuardSource.GLOBAL: GuardSource.GLOBAL_UNSPECIALIZED_BUILTIN_NN_MODULE,
    GuardSource.LOCAL_UNSPECIALIZED_NN_MODULE: GuardSource.LOCAL_UNSPECIALIZED_BUILTIN_NN_MODULE,
    GuardSource.GLOBAL_UNSPECIALIZED_NN_MODULE: GuardSource.GLOBAL_UNSPECIALIZED_BUILTIN_NN_MODULE,
    GuardSource.LOCAL_SPECIALIZED_NN_MODULE: GuardSource.LOCAL_UNSPECIALIZED_BUILTIN_NN_MODULE,
    GuardSource.GLOBAL_SPECIALIZED_NN_MODULE: GuardSource.GLOBAL_UNSPECIALIZED_BUILTIN_NN_MODULE,
    # Just to ensure that guard_source() works
    GuardSource.LOCAL_UNSPECIALIZED_BUILTIN_NN_MODULE: GuardSource.LOCAL_UNSPECIALIZED_BUILTIN_NN_MODULE,
    GuardSource.GLOBAL_UNSPECIALIZED_BUILTIN_NN_MODULE: GuardSource.GLOBAL_UNSPECIALIZED_BUILTIN_NN_MODULE,
    GuardSource.LOCAL_FSDP_MODULE: GuardSource.LOCAL_FSDP_MODULE,
    GuardSource.GLOBAL_FSDP_MODULE: GuardSource.GLOBAL_FSDP_MODULE,
}

_GUARD_SOURCE_FSDP_MODULE = {
    GuardSource.LOCAL: GuardSource.LOCAL_FSDP_MODULE,
    GuardSource.GLOBAL: GuardSource.GLOBAL_FSDP_MODULE,
    GuardSource.LOCAL_SPECIALIZED_NN_MODULE: GuardSource.LOCAL_FSDP_MODULE,
    GuardSource.GLOBAL_SPECIALIZED_NN_MODULE: GuardSource.GLOBAL_FSDP_MODULE,
    GuardSource.LOCAL_FSDP_MODULE: GuardSource.LOCAL_FSDP_MODULE,
    GuardSource.GLOBAL_FSDP_MODULE: GuardSource.GLOBAL_FSDP_MODULE,
    GuardSource.LOCAL_UNSPECIALIZED_NN_MODULE: GuardSource.LOCAL_FSDP_MODULE,
    GuardSource.GLOBAL_UNSPECIALIZED_NN_MODULE: GuardSource.GLOBAL_FSDP_MODULE,
    GuardSource.LOCAL_UNSPECIALIZED_BUILTIN_NN_MODULE: GuardSource.LOCAL_FSDP_MODULE,
    GuardSource.GLOBAL_UNSPECIALIZED_BUILTIN_NN_MODULE: GuardSource.GLOBAL_FSDP_MODULE,
}


def is_constant_source(source: Source) -> bool:
    if isinstance(source, ConstantSource):
        return True
    try:
        if source.guard_source == GuardSource.CONSTANT:
            return True
    except NotImplementedError:
        pass

    return False


def _get_source_debug_name(source: Source | None) -> str:
    if source is None:
        return "<unknown source>"
    else:
        try:
            return source.name
        except NotImplementedError:
            return "<unknown source>"


def _esc_str(s: object, apply_repr: bool = False) -> str:
    """
    Escapes curly brackets for format strings.
    e.g. "frozenset({0})" becomes "frozenset({{0}})".
    This is used by _name_template for example, because it's
    expected to return a format string, but we may wish to include
    strings that should not be accidentally formatted.
    """
    if apply_repr:
        s = repr(s)
    else:
        s = str(s)
    return s.replace("{", "{{").replace("}", "}}")


@dataclass_with_cached_hash(frozen=True)
class LocalSource(Source):
    local_name: str

    # Whether this local is an input to the root frame.
    is_input: bool = False

    # Whether we know this input is dynamic (based on example_inputs)
    # For non tensors, we simply look at the first index of the tuple
    dynamism: frozenset[tuple[str, tuple[bool, ...]]] | None = None

    # Whether the item at this source is the _content_ of a cell that is
    # dereferenced from the root frame, i.e., it's a part of the `co_cellvars`
    # or `co_freevars`.
    is_derefed_cell_contents: bool = False

    # Whether this local is the function's varargs (``*args``) parameter.
    # Set from ``co_flags & CO_VARARGS`` at frame-entry time. Element accesses
    # like ``args[N]`` produce a ``GetItemSource`` whose base has this flag.
    # Useful for distinguishing ``*args`` from a regular list-typed input.
    # ``repr=False`` so the vast majority of locals (which are not varargs) do
    # not get a noisy ``is_varargs=False`` in every debug string.
    is_varargs: bool = dataclasses.field(default=False, repr=False)

    # Whether this local is the function's varkw (``**kwargs``) parameter.
    # Set from ``co_flags & CO_VARKEYWORDS`` at frame-entry time. Element
    # accesses like ``kwargs["k"]`` produce a ``DictGetItemSource`` whose base
    # has this flag. ``repr=False`` for the same reason as ``is_varargs``.
    is_varkw: bool = dataclasses.field(default=False, repr=False)

    def reconstruct(self, codegen: "PyCodegen") -> None:
        if self.is_derefed_cell_contents:
            codegen.load_deref(self.local_name)
        else:
            codegen.append_output(codegen.create_load(self.local_name))

    def can_reconstruct(
        self, codegen: "PyCodegen", *, visiting: set[int]
    ) -> ReconstructionStatus:
        if type(self) is not LocalSource:
            return ReconstructionStatus.UNKNOWN
        names = (
            codegen.code_options["co_cellvars"] + codegen.code_options["co_freevars"]
            if self.is_derefed_cell_contents
            else codegen.code_options["co_varnames"]
        )
        return (
            ReconstructionStatus.PROVEN
            if self.local_name in names
            else ReconstructionStatus.UNKNOWN
        )

    def reconstruct_pycode(self, codegen: "PyCodegen") -> str:
        return self.local_name

    @property
    def guard_source(self) -> GuardSource:
        return GuardSource.LOCAL

    @functools.cached_property
    def _name_template(self) -> str:
        return f"L[{_esc_str(self.local_name, apply_repr=True)}]"


@dataclass_with_cached_hash(frozen=True)
class TempLocalSource(Source):
    # like LocalSource, but cannot be guarded on
    local_name: str

    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen.append_output(codegen.create_load(self.local_name))

    @property
    def guard_source(self) -> GuardSource:
        return GuardSource.TEMP_LOCAL

    @property
    def _name_template(self) -> str:
        raise NotImplementedError(
            "Cannot create guard on TempLocalSource - this is an internal Dynamo bug. Please file an issue on GitHub."
        )


@dataclass_with_cached_hash(frozen=True)
class SyntheticLocalSource(Source):
    local_name: str

    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen.append_output(codegen.create_load(self.local_name))

    @property
    def guard_source(self) -> GuardSource:
        return GuardSource.SYNTHETIC_LOCAL

    @functools.cached_property
    def _name_template(self) -> str:
        return f"SYNTHETIC_LOCAL[{_esc_str(self.local_name, apply_repr=True)}]"


@dataclass_with_cached_hash(frozen=True)
class RandomValueSource(Source):
    random_call_index: int

    @property
    def guard_source(self) -> GuardSource:
        return GuardSource.RANDOM_VALUE

    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen.append_output(codegen.create_load(codegen.tx.output.random_values_var))
        codegen.append_output(codegen.create_load_const(self.random_call_index))
        codegen.append_output(create_binary_subscr())

    @functools.cached_property
    def _name_template(self) -> str:
        return f"random_value_{_esc_str(self.random_call_index)}"


@dataclass_with_cached_hash(frozen=True)
class GlobalSource(Source):
    global_name: str

    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen.append_output(codegen.create_load_global(self.global_name, add=True))

    def can_reconstruct(
        self, codegen: "PyCodegen", *, visiting: set[int]
    ) -> ReconstructionStatus:
        return (
            ReconstructionStatus.PROVEN
            if type(self) is GlobalSource
            else ReconstructionStatus.UNKNOWN
        )

    def reconstruct_pycode(self, codegen: "PyCodegen") -> str:
        return self.global_name

    @property
    def guard_source(self) -> GuardSource:
        return GuardSource.GLOBAL

    @functools.cached_property
    def _name_template(self) -> str:
        return f"G[{_esc_str(self.global_name, apply_repr=True)}]"


@dataclass_with_cached_hash(frozen=True)
class GlobalWeakRefSource(Source):
    global_name: str

    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen.add_push_null(
            lambda: codegen.append_output(
                codegen.create_load_global(self.global_name, add=True)
            )
        )
        codegen.extend_output(create_call_function(0, False))

    @property
    def guard_source(self) -> GuardSource:
        return GuardSource.GLOBAL

    @functools.cached_property
    def _name_template(self) -> str:
        return f"G[{_esc_str(self.global_name, apply_repr=True)}]()"


@dataclass_with_cached_hash(frozen=True)
class WeakRefCallSource(ChainedSource):
    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen.add_push_null(lambda: codegen(self.base))
        codegen.extend_output(create_call_function(0, False))

    @property
    def _name_template(self) -> str:
        return "{0}()"


@dataclass_with_cached_hash(frozen=True)
class CallFunctionNoArgsSource(WeakRefCallSource):
    pass


@dataclass_with_cached_hash(frozen=True)
class AttrSource(ChainedSource):
    member: str

    def __post_init__(self) -> None:
        if not self.base:
            raise AssertionError(
                "Can't construct an AttrSource without a valid base source"
            )
        if "." in self.member:
            raise AssertionError(
                f"AttrSource member must not contain '.', got {self.member!r}. "
                "Use OutputGraph.get_chained_attr_source() for dotted paths."
            )

    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen(self.base)
        codegen.extend_output(codegen.create_load_attrs(self.member))

    def can_reconstruct(
        self, codegen: "PyCodegen", *, visiting: set[int]
    ) -> ReconstructionStatus:
        if type(self).reconstruct is not AttrSource.reconstruct:
            return ReconstructionStatus.UNKNOWN
        return codegen.can_reconstruct(self.base, visiting=visiting)

    def reconstruct_pycode(self, codegen: "PyCodegen") -> str:
        base = self.base.reconstruct_pycode(codegen)
        if self.member.isidentifier():
            return f"{base}.{self.member}"
        else:
            return f"getattr({base}, {self.member!r})"

    @functools.cached_property
    def _name_template(self) -> str:
        if not self.member.isidentifier():
            return f"getattr({{0}}, {_esc_str(self.member, apply_repr=True)})"
        return f"{{0}}.{_esc_str(self.member)}"


@dataclass_with_cached_hash(frozen=True)
class CellContentsSource(AttrSource):
    """
    Source for closure cell contents that also stores the freevar name.
    This allows guard failure messages to show which variable the closure cell refers to.
    """

    freevar_name: str = dataclasses.field(default="")

    def __post_init__(self) -> None:
        if not self.base:
            raise AssertionError(
                "Can't construct a CellContentsSource without a valid base source"
            )
        if self.member != "cell_contents":
            raise AssertionError(
                "CellContentsSource should only be used for cell_contents"
            )

    def can_reconstruct(
        self, codegen: "PyCodegen", *, visiting: set[int]
    ) -> ReconstructionStatus:
        if type(self) is not CellContentsSource:
            return ReconstructionStatus.UNKNOWN
        return codegen.can_reconstruct(self.base, visiting=visiting)


@dataclass_with_cached_hash(frozen=True)
class GenericAttrSource(ChainedSource):
    member: str

    def __post_init__(self) -> None:
        if not self.base:
            raise AssertionError(
                "Can't construct a GenericAttrSource without a valid base source"
            )
        if "." in self.member:
            raise AssertionError(
                f"GenericAttrSource member must not contain '.', got {self.member!r}. "
                "Use OutputGraph.get_chained_attr_source() for dotted paths."
            )

    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen(self.base)
        codegen.extend_output(codegen.create_load_attrs(self.member))

    @functools.cached_property
    def _name_template(self) -> str:
        return (
            f"object.__getattribute__({{0}}, {_esc_str(self.member, apply_repr=True)})"
        )


# Represents obj.__dict__ where obj is a type object
@dataclass_with_cached_hash(frozen=True)
class TypeDictSource(ChainedSource):
    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen(self.base)
        codegen.extend_output(codegen.create_load_attrs("__dict__"))

    @property
    def _name_template(self) -> str:
        # type(ob).__dict__ can return a proxy of the dict. But in the C++
        # guard accessor, we use type->tp_dict which is a dict. So,
        # forcefully pass a dict object to ensure that the GuardManager
        # registers that it's working on a dict object.
        return "dict({0}.__dict__)"


# The mapping wrapped by a types.MappingProxyType. Python exposes it only
# through the GC: a mappingproxy's single referent is its mapping.
@dataclass_with_cached_hash(frozen=True)
class MappingProxyMappingSource(ChainedSource):
    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen.add_push_null(lambda: codegen.load_import_from("gc", "get_referents"))
        codegen(self.base)
        codegen.extend_output(create_call_function(1, False))
        codegen.append_output(codegen.create_load_const(0))
        codegen.append_output(create_binary_subscr())

    @property
    def _name_template(self) -> str:
        return "__import__('gc').get_referents({0})[0]"


# The native fields and instance dict state of a functools.partial. Read
# through partial's own __reduce__ without creating the dict or calling hooks.
@dataclass_with_cached_hash(frozen=True)
class FunctoolsPartialStateSource(ChainedSource):
    def reconstruct(self, codegen: "PyCodegen") -> None:
        def load_reduce() -> None:
            codegen.load_import_from("functools", "partial")
            codegen.extend_output(codegen.create_load_attrs("__reduce__"))

        codegen.add_push_null(load_reduce)
        codegen(self.base)
        codegen.extend_output(create_call_function(1, False))
        codegen.append_output(codegen.create_load_const(2))
        codegen.append_output(create_binary_subscr())

    @property
    def _name_template(self) -> str:
        return "__import__('functools').partial.__reduce__({0})[2]"


# Represents obj.__mro__ where object is type object
@dataclass_with_cached_hash(frozen=True)
class TypeMROSource(ChainedSource):
    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen(self.base)
        codegen.extend_output(codegen.create_load_attrs("__mro__"))

    @property
    def _name_template(self) -> str:
        return "{0}.__mro__"


@dataclass_with_cached_hash(frozen=True)
class LocalCellSource(Source):
    """
    Conceptually, this class is `LocalSource` for cell objects implicitly
    generated by Python (e.g., captured variables).
    """

    local_name: str

    def reconstruct(self, codegen: "PyCodegen") -> None:
        # Although `LOAD_FAST` and `LOAD_CLOSURE` have the same semantics,
        # Dynamo's bytecode transformation differentiates them slightly, so we
        # always emit `LOAD_CLOSURE` here.
        codegen.append_output(codegen.create_load_closure(self.local_name))

    def can_reconstruct(
        self, codegen: "PyCodegen", *, visiting: set[int]
    ) -> ReconstructionStatus:
        if type(self) is not LocalCellSource:
            return ReconstructionStatus.UNKNOWN
        names = (
            codegen.code_options["co_cellvars"] + codegen.code_options["co_freevars"]
        )
        return (
            ReconstructionStatus.PROVEN
            if self.local_name in names
            else ReconstructionStatus.UNKNOWN
        )

    # All the other methods are intentionally unimplemented because e.g., a
    # local cell object should never be used for guards.


# Represents obj.__code__ where object is type object
@dataclass_with_cached_hash(frozen=True)
class CodeSource(ChainedSource):
    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen(self.base)
        codegen.extend_output(codegen.create_load_attrs("__code__"))

    @property
    def _name_template(self) -> str:
        return "{0}.__code__"


# Represents obj.__closure__ where object is type object
@dataclass_with_cached_hash(frozen=True)
class ClosureSource(ChainedSource):
    def can_reconstruct(
        self, codegen: "PyCodegen", *, visiting: set[int]
    ) -> ReconstructionStatus:
        if type(self).reconstruct is not ClosureSource.reconstruct:
            return ReconstructionStatus.UNKNOWN
        return codegen.can_reconstruct(self.base, visiting=visiting)

    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen(self.base)
        codegen.extend_output(codegen.create_load_attrs("__closure__"))

    @property
    def _name_template(self) -> str:
        return "{0}.__closure__"


# Represents tensor.grad source. It could be represented by AttrSource as well.
# But, we could access grad field on tensor directly in C++ without going
# through the Python bytecodes. Therefore, we use a separate source for grad
# field.
@dataclass_with_cached_hash(frozen=True)
class GradSource(ChainedSource):
    member: str = "grad"

    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen(self.base)
        codegen.extend_output(codegen.create_load_attrs(self.member))

    @functools.cached_property
    def _name_template(self) -> str:
        return f"{{0}}.{_esc_str(self.member)}"


@dataclass_with_cached_hash(frozen=True)
class ParamBufferSource(AttrSource):
    @functools.cached_property
    def guard_source(self) -> GuardSource:
        return _GUARD_SOURCE_SPECIALIZED_NN_MODULE[self.base.guard_source]


# Special AttrSource to differentiate module._buffers or module._parameters
@dataclass_with_cached_hash(frozen=True)
class UnspecializedParamBufferSource(AttrSource):
    pass


# This source is intended to be used in places where a source is needed but it is expected
# that the symbol will be simplified out later on. Symbols with ephemeral sources are
# prioritized to be simplified out when e.g. compared against a symbol without an ephemeral
# source. Guarding on this source is an error.
#
# Example: During subclass view fake-ification, any close-over ViewFunc state should be
# symbolicized / fake-ified to avoid invalid specialization during view replay. This source
# is useful for symbols utilized in the middle of the view chain that are not expected to be
# present within the final view shape metadata.
@dataclass_with_cached_hash(frozen=True)
class EphemeralSource(Source):
    desc: str | None = None

    @property
    def guard_source(self) -> GuardSource:
        return GuardSource.EPHEMERAL

    @functools.cached_property
    def _name_template(self) -> str:
        desc = ": " + self.desc if self.desc is not None else ""
        return f"<ephemeral{_esc_str(desc)}>"

    def make_guard(self, fn: Callable[..., Any]) -> Guard:
        raise NotImplementedError

    def is_ephemeral(self) -> bool:
        return True


@dataclass_with_cached_hash(frozen=True)
class SkipGuardSource(ChainedSource):
    def reconstruct(self, codegen: "PyCodegen") -> None:
        self.base.reconstruct(codegen)

    @property
    def _name_template(self) -> str:
        return "{0}"


class TensorProperty(enum.Enum):
    SIZE = 0
    STRIDE = 1
    STORAGE_OFFSET = 2

    def method_name(self) -> str:
        if self is TensorProperty.SIZE:
            return "size"
        elif self is TensorProperty.STRIDE:
            return "stride"
        elif self is TensorProperty.STORAGE_OFFSET:
            return "storage_offset"
        else:
            raise AssertionError(f"unhandled {_esc_str(self)}")


@dataclass_with_cached_hash(frozen=True)
class TensorPropertySource(ChainedSource):
    prop: TensorProperty
    idx: int | None = None  # None for STORAGE_OFFSET

    def __post_init__(self) -> None:
        if self.base is None:
            raise AssertionError("TensorPropertySource base must not be None")
        if self.prop is TensorProperty.STORAGE_OFFSET:
            if self.idx is not None:
                raise AssertionError(
                    "idx must be None for STORAGE_OFFSET TensorProperty"
                )
        else:
            if self.idx is None:
                raise AssertionError(
                    f"idx must not be None for {self.prop} TensorProperty"
                )

    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen.add_push_null(
            lambda: codegen.load_import_from(
                utils.__name__, f"call_{_esc_str(self.prop.method_name())}"
            )
        )
        codegen(self.base)

        if self.idx is not None:
            codegen.append_output(codegen.create_load_const(self.idx))
        codegen.extend_output(
            create_call_function(2 if self.idx is not None else 1, False)
        )

    @functools.cached_property
    def _name_template(self) -> str:
        if self.prop is TensorProperty.SIZE:
            return f"{{0}}.size()[{_esc_str(self.idx)}]"
        elif self.prop is TensorProperty.STRIDE:
            return f"{{0}}.stride()[{_esc_str(self.idx)}]"
        elif self.prop is TensorProperty.STORAGE_OFFSET:
            if self.idx is not None:
                raise AssertionError(
                    "idx must be None for STORAGE_OFFSET TensorProperty"
                )
            return "{0}.storage_offset()"
        else:
            raise AssertionError(f"unhandled {_esc_str(self.prop)}")


@dataclass_with_cached_hash(frozen=True)
class IndexedSource(ChainedSource):
    idx: int

    def __post_init__(self) -> None:
        if self.base is None:
            raise AssertionError("IndexedSource base must not be None")

    def reconstruct(self, codegen: "PyCodegen") -> None:
        raise NotImplementedError

    @functools.cached_property
    def _name_template(self) -> str:
        return f"({_esc_str(self.idx)}, {{0}})"


@dataclass_with_cached_hash(frozen=True)
class NegateSource(ChainedSource):
    def __post_init__(self) -> None:
        if self.base is None:
            raise AssertionError("NegateSource base must not be None")

    def reconstruct(self, codegen: "PyCodegen") -> None:
        raise NotImplementedError

    @property
    def _name_template(self) -> str:
        # NB: use method call so that function stripping regexes work
        return "{0}.__neg__()"


@dataclass_with_cached_hash(frozen=True)
class ConvertIntSource(ChainedSource):
    def __post_init__(self) -> None:
        if self.base is None:
            raise AssertionError("ConvertIntSource base must not be None")

    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen(self.base)

    @property
    def _name_template(self) -> str:
        return "cast_symbool_to_symint_guardless({0})"


@dataclass_with_cached_hash(frozen=True)
class DynamicScalarSource(ChainedSource):
    is_int: bool

    def __post_init__(self) -> None:
        if self.base is None:
            raise AssertionError("DynamicScalarSource base must not be None")

    def reconstruct(self, codegen: "PyCodegen") -> None:
        # Integer casting at reconstruction helps reduce the amount of DynamicInts returned
        # to the user, in favor of plain ints.
        # For example, a compiled region that only does int arithmetic could return a
        # DynamicInt without the casting here.
        codegen.add_push_null(lambda: codegen.load_import_from("builtins", "int"))
        codegen(self.base)
        codegen.extend_output(create_call_function(1, False))

    @property
    def _name_template(self) -> str:
        return "int({0})"


@dataclass_with_cached_hash(frozen=True)
class FlattenScriptObjectSource(ChainedSource):
    def __post_init__(self) -> None:
        if self.base is None:
            raise AssertionError("FlattenScriptObjectSource base must not be None")

    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen(self.base)

    @property
    def _name_template(self) -> str:
        return "{0}.__obj_flatten__()"


@dataclass_with_cached_hash(frozen=True)
class ScriptObjectQualifiedNameSource(ChainedSource):
    def __post_init__(self) -> None:
        if self.base is None:
            raise AssertionError(
                "ScriptObjectQualifiedNameSource base must not be None"
            )

    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen(self.base)

    @property
    def _name_template(self) -> str:
        return "{0}._type().qualified_name()"


class AttrProxySource(ChainedSource):
    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen(self.base)

    @property
    def _name_template(self) -> str:
        return "{0}.get_base()"


@dataclass_with_cached_hash(frozen=True)
class DefaultsSource(ChainedSource):
    idx_key: int | str
    is_kw: bool = False
    field: str = dataclasses.field(init=False, repr=False, compare=False)
    _name: str = dataclasses.field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not self.base:
            raise AssertionError(
                "Base must be a valid source in order to properly track and guard this Defaults to its origin."
            )
        if self.is_kw:
            if not isinstance(self.idx_key, str):
                raise AssertionError(
                    f"idx_key must be a str for keyword defaults, got {type(self.idx_key)}"
                )
            object.__setattr__(self, "field", "__kwdefaults__")
            object.__setattr__(
                self,
                "_name",
                f"{{0}}.{_esc_str(self.field)}['{_esc_str(self.idx_key)}']",
            )
        else:
            if not isinstance(self.idx_key, int):
                raise AssertionError(
                    f"idx_key must be an int for positional defaults, got {type(self.idx_key)}"
                )
            object.__setattr__(self, "field", "__defaults__")
            object.__setattr__(
                self, "_name", f"{{0}}.{_esc_str(self.field)}[{_esc_str(self.idx_key)}]"
            )

    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen(self.base)
        codegen.extend_output(codegen.create_load_attrs(self.field))
        codegen.append_output(codegen.create_load_const(self.idx_key))
        codegen.append_output(create_binary_subscr())

    def can_reconstruct(
        self, codegen: "PyCodegen", *, visiting: set[int]
    ) -> ReconstructionStatus:
        if type(self).reconstruct is not DefaultsSource.reconstruct:
            return ReconstructionStatus.UNKNOWN
        if type(self.idx_key) not in (int, str):
            return ReconstructionStatus.UNKNOWN
        return codegen.can_reconstruct(self.base, visiting=visiting)

    def get_value(
        self,
        globals: dict[str, Any],
        locals: dict[str, Any],
        cache: dict[Source, Any],
        *,
        on_error: Callable[[Source, Any, Exception], None] | None = None,
    ) -> Any:
        if self in cache:
            return cache[self]
        base_value = self.base.get_value(globals, locals, cache, on_error=on_error)
        try:
            defaults = getattr(base_value, self.field)
        except AttributeError as error:
            if on_error is not None:
                on_error(self, base_value, error)
            raise
        try:
            value = defaults[self.idx_key]
        except Exception as error:
            if on_error is not None:
                on_error(self, defaults, error)
            raise
        cache[self] = value
        return value

    @functools.cached_property
    def _name_template(self) -> str:
        return self._name


@dataclass_with_cached_hash(frozen=True)
class GetItemSource(ChainedSource):
    index: object
    index_is_slice: bool = False

    def __post_init__(self) -> None:
        if self.base is None:
            raise AssertionError("GetItemSource base must not be None")
        if isinstance(self.index, slice):
            # store the hashable version of the slice so the whole GetItemSource is hashable
            super().__setattr__("index", self.index.__reduce__())
            super().__setattr__("index_is_slice", True)

    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen(self.base)
        if self.index_is_slice:
            codegen.append_output(codegen.create_load_const(self.unpack_slice()))
        else:
            codegen.append_output(codegen.create_load_const(self.index))
        codegen.append_output(create_binary_subscr())

    def can_reconstruct(
        self, codegen: "PyCodegen", *, visiting: set[int]
    ) -> ReconstructionStatus:
        if type(self) is not GetItemSource or self.index_is_slice:
            return ReconstructionStatus.UNKNOWN
        if utils.is_safe_constant_for_reconstruction(self.index):
            return codegen.can_reconstruct(self.base, visiting=visiting)
        return ReconstructionStatus.UNKNOWN

    def unpack_slice(self) -> slice:
        if not self.index_is_slice:
            raise AssertionError("unpack_slice called but index is not a slice")
        if not (
            isinstance(self.index, tuple)
            and len(self.index) == 2
            and self.index[0] is slice
            and isinstance(self.index[1], tuple)
        ):
            raise AssertionError(f"Expected an encoded slice, got {self.index!r}")
        slice_class, slice_args = self.index
        return slice_class(*slice_args)

    @functools.cached_property
    def _name_template(self) -> str:
        # Index can be of following types
        # 1) index is a slice - example 1:4
        # 2) index is a constant - example string, integer
        if isinstance(self.index, Source):
            raise AssertionError(
                f"GetItemSource index must not be a Source, got {type(self.index)}"
            )
        if self.index_is_slice:
            return f"{{0}}[{_esc_str(self.unpack_slice(), apply_repr=True)}]"
        else:
            return f"{{0}}[{_esc_str(self.index, apply_repr=True)}]"


@dataclass_with_cached_hash(frozen=True)
class ConstDictKeySource(ChainedSource):
    index: int

    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen.add_push_null(
            lambda: codegen.load_import_from(utils.__name__, "dict_keys_getitem")
        )
        codegen(self.base)
        codegen.append_output(codegen.create_load_const(self.index))
        codegen.extend_output(create_call_function(2, False))

    @functools.cached_property
    def _name_template(self) -> str:
        # The list creation will be CSE'd by PyExprCSEPass
        return f"list(dict.keys({{0}}))[{_esc_str(self.index, apply_repr=True)}]"

    def is_dict_key(self) -> bool:
        return True


@dataclass_with_cached_hash(frozen=True)
class NonSerializableSetGetItemSource(ChainedSource):
    index: int

    def __post_init__(self) -> None:
        from .variables import ConstantVariable

        if not ConstantVariable.is_literal(self.index):
            raise AssertionError(
                f"NonSerializableSetGetItemSource index must be a literal, got {self.index!r}"
            )

    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen.add_push_null(
            lambda: codegen.load_import_from(utils.__name__, "set_getitem")
        )
        codegen(self.base)
        codegen.append_output(codegen.create_load_const(self.index))
        codegen.extend_output(create_call_function(2, False))

    def get_value(
        self,
        globals: dict[str, Any],
        locals: dict[str, Any],
        cache: dict[Source, Any],
        *,
        on_error: Callable[[Source, Any, Exception], None] | None = None,
    ) -> Any:
        if self in cache:
            return cache[self]
        base_value = self.base.get_value(globals, locals, cache, on_error=on_error)
        try:
            value = utils.set_getitem(base_value, self.index)
        except Exception as error:
            if on_error is not None:
                on_error(self, base_value, error)
            raise
        cache[self] = value
        return value

    @functools.cached_property
    def _name_template(self) -> str:
        # set ordering might not be stable
        return f"___set_getitem({{0}}, {_esc_str(self.index, apply_repr=True)})"

    def is_dict_key(self) -> bool:
        return False


_KEY_ENTRY_FIELDS: dict[type, str] = {
    MappingKey: "key",
    SequenceKey: "idx",
    GetAttrKey: "name",
}
_KEY_LEAF_TYPES = utils.common_constant_types.difference(_KEY_ENTRY_FIELDS)


def _key_parts(value: Any, *, tuple_subclasses: bool = False) -> Iterable[Any] | None:
    cls = type(value)
    if cls is tuple or cls is frozenset or cls is Size:
        return value
    if tuple_subclasses and issubclass(cls, tuple):
        return tuple.__iter__(value)
    if type(cls) is type and cls in _KEY_ENTRY_FIELDS:
        return (getattr(value, _KEY_ENTRY_FIELDS[cls]),)
    return None


_KeyField = tuple[object, type, str, object]


def _track_key_fields(key: Any, fields: list[_KeyField]) -> bool:
    """Collect PyTree fields and report whether their identities suffice for reuse."""
    cls = type(key)
    if cls is tuple or cls is frozenset or cls is Size:
        parts = key
        stable = True
    elif type(cls) is type and cls in _KEY_LEAF_TYPES:
        return True
    elif type(cls) is type and (field := _KEY_ENTRY_FIELDS.get(cls)) is not None:
        value = getattr(key, field)
        fields.append((key, cls, field, value))
        return _track_key_fields(value, fields)
    elif issubclass(cls, tuple):
        parts = tuple.__iter__(key)
        stable = False
    else:
        return False
    for part in parts:
        if not _track_key_fields(part, fields):
            stable = False
    return stable


def _is_immutable_key(key: Any) -> bool:
    cls = type(key)
    if cls is tuple or cls is frozenset or cls is Size:
        return all(map(_is_immutable_key, key))
    return type(cls) is type and cls in _KEY_LEAF_TYPES


def _can_replay_key(key: Any) -> bool:
    """A guard must not repeat a user-defined hash or comparison."""
    cls = type(key)
    if type(cls) is type and cls in _KEY_LEAF_TYPES:
        return True
    parts = _key_parts(key)
    if parts is not None:
        return all(map(_can_replay_key, parts))
    if issubclass(cls, tuple):
        return _inherits_key_methods(cls, tuple) and all(
            map(_can_replay_key, tuple.__iter__(key))
        )
    return _inherits_key_methods(cls, object)


def _inherits_key_methods(cls: type, base: type) -> bool:
    return (
        type(cls) is type
        and next(utils.iter_mro_static_attrs(cls, "__hash__"), None) is base.__hash__
        and next(utils.iter_mro_static_attrs(cls, "__eq__"), None) is base.__eq__
    )


def _key_needs_binding(key: Any) -> bool:
    """Only inline dictionary keys whose repr is a valid guard expression."""
    cls = type(key)
    if cls is str or cls is int:
        return False
    if cls is float:
        return utils.is_nan_literal(key)
    if cls is complex:
        return not cmath.isfinite(key)
    if (parts := _key_parts(key)) is not None:
        return any(map(_key_needs_binding, parts))
    return cls not in (
        bool,
        bytes,
        type(None),
        type(Ellipsis),
        device_type,
        dtype,
        layout,
        memory_format,
    )


def _key_nans(value: Any) -> Iterator[float | complex]:
    if utils.is_nan_literal(value):
        yield value
    elif (parts := _key_parts(value, tuple_subclasses=True)) is not None:
        for item in parts:
            yield from _key_nans(item)


def _contains_nan(value: Any) -> bool:
    return next(_key_nans(value), None) is not None


@dataclass_with_cached_hash(frozen=True)
class DictGetItemSource(ChainedSource):
    index: object
    # Bind keys whose repr cannot reconstruct a lookup (e.g. distinct NaNs).
    key_name: str | None = dataclasses.field(default=None, compare=False)

    def __post_init__(self) -> None:
        from .variables import ConstantVariable

        if not isinstance(
            self.index, ConstDictKeySource
        ) and not ConstantVariable.is_literal(self.index):
            raise AssertionError(
                f"DictGetItemSource index must be a ConstDictKeySource or literal, got {self.index!r}"
            )

    def reconstruct(self, codegen: "PyCodegen") -> None:
        # Load dict
        codegen(self.base)

        # Load key
        if isinstance(self.index, Source):
            codegen(self.index)
        else:
            codegen.append_output(codegen.create_load_const(self.index))
        codegen.append_output(create_binary_subscr())

    def can_reconstruct(
        self, codegen: "PyCodegen", *, visiting: set[int]
    ) -> ReconstructionStatus:
        if type(self) is not DictGetItemSource:
            return ReconstructionStatus.UNKNOWN
        if utils.is_safe_constant_for_reconstruction(self.index):
            return codegen.can_reconstruct(self.base, visiting=visiting)
        return ReconstructionStatus.UNKNOWN

    def reconstruct_pycode(self, codegen: "PyCodegen") -> str:
        base = self.base.reconstruct_pycode(codegen)
        if isinstance(self.index, ConstDictKeySource):
            index = self.index.reconstruct_pycode(codegen)
        else:
            index = repr(self.index)
        return f"{base}[{index}]"

    def get_value(
        self,
        globals: dict[str, Any],
        locals: dict[str, Any],
        cache: dict[Source, Any],
        *,
        on_error: Callable[[Source, Any, Exception], None] | None = None,
    ) -> Any:
        if self in cache:
            return cache[self]
        base_value = self.base.get_value(globals, locals, cache, on_error=on_error)
        index = (
            self.index.get_value(globals, locals, cache, on_error=on_error)
            if isinstance(self.index, Source)
            else self.index
        )
        try:
            value = base_value[index]
        except Exception as error:
            if on_error is not None:
                on_error(self, base_value, error)
            raise
        cache[self] = value
        return value

    @functools.cached_property
    def _name_template(self) -> str:
        if isinstance(self.index, ConstDictKeySource):
            return f"{{0}}[{_esc_str(self.index.name)}]"
        if self.key_name:
            return f"{{0}}[{self.key_name}]"
        return f"{{0}}[{_esc_str(self.index, apply_repr=True)}]"


# Same as DictGetItemSource but used for dict.__getitem__ calls to ensure that
# torch.compile does not run the overridden __getitem__ method
@dataclass_with_cached_hash(frozen=True)
class DictSubclassGetItemSource(ChainedSource):
    # Key to access in the dictionary. It can be one of the following types
    # 1) ConstDictKeySource
    # 2) constant - like string, integer
    index: object

    def __post_init__(self) -> None:
        from .variables import ConstantVariable

        if not isinstance(
            self.index, ConstDictKeySource
        ) and not ConstantVariable.is_literal(self.index):
            raise AssertionError(
                f"DictSubclassGetItemSource index must be a ConstDictKeySource or literal, got {self.index!r}"
            )

    def reconstruct(self, codegen: "PyCodegen") -> None:
        # reconstruct dict.__getitem__(dct, key)

        # Load dict.__getitem__
        codegen.add_push_null(
            lambda: codegen.load_import_from(utils.__name__, "dict_getitem")
        )

        # Load dict
        codegen(self.base)

        # Load key
        if isinstance(self.index, Source):
            codegen(self.index)
        else:
            codegen.append_output(codegen.create_load_const(self.index))

        codegen.extend_output(create_call_function(2, False))

    def get_value(
        self,
        globals: dict[str, Any],
        locals: dict[str, Any],
        cache: dict[Source, Any],
        *,
        on_error: Callable[[Source, Any, Exception], None] | None = None,
    ) -> Any:
        if self in cache:
            return cache[self]
        base_value = self.base.get_value(globals, locals, cache, on_error=on_error)
        index = (
            self.index.get_value(globals, locals, cache, on_error=on_error)
            if isinstance(self.index, Source)
            else self.index
        )
        try:
            if isinstance(self.index, ConstDictKeySource):
                value = dict.__getitem__(base_value, index)
            else:
                value = base_value[index]
        except Exception as error:
            if on_error is not None:
                on_error(self, base_value, error)
            raise
        cache[self] = value
        return value

    @functools.cached_property
    def _name_template(self) -> str:
        if isinstance(self.index, ConstDictKeySource):
            return f"list(dict.values({{0}}))[{self.index.index}]"
        return f"{{0}}[{_esc_str(self.index, apply_repr=True)}]"


@dataclass_with_cached_hash(frozen=True)
class SequenceGetItemSource(GetItemSource):
    """Unpacking a sequence subclass reads its storage without calling overrides."""

    sequence_type: ClassVar[type]

    def can_reconstruct(
        self, codegen: "PyCodegen", *, visiting: set[int]
    ) -> ReconstructionStatus:
        if type(self).reconstruct is not SequenceGetItemSource.reconstruct:
            return ReconstructionStatus.UNKNOWN
        if self.index_is_slice or type(self.index) is not int:
            return ReconstructionStatus.UNKNOWN
        return codegen.can_reconstruct(self.base, visiting=visiting)

    def reconstruct(self, codegen: "PyCodegen") -> None:
        getter = f"{self.sequence_type.__name__}_getitem"
        codegen.add_push_null(lambda: codegen.load_import_from(utils.__name__, getter))
        codegen(self.base)
        if self.index_is_slice:
            raise RuntimeError(
                "A sliced sequence is temporary and cannot have a source"
            )
        codegen.append_output(codegen.create_load_const(self.index))
        codegen.extend_output(create_call_function(2, False))

    @functools.cached_property
    def _name_template(self) -> str:
        if self.index_is_slice or isinstance(self.index, Source):
            raise AssertionError("Sequence items need a constant index")
        cls = self.sequence_type
        name = cls.__name__
        if cls.__module__ != "builtins":
            name = f"__import__({cls.__module__!r}).{name}"
        return f"{name}.__getitem__({{0}}, {_esc_str(self.index, apply_repr=True)})"


@dataclass_with_cached_hash(frozen=True)
class ListGetItemSource(SequenceGetItemSource):
    sequence_type = list


@dataclass_with_cached_hash(frozen=True)
class TupleGetItemSource(SequenceGetItemSource):
    sequence_type = tuple


@dataclass_with_cached_hash(frozen=True)
class DequeGetItemSource(SequenceGetItemSource):
    sequence_type = collections.deque


@dataclass_with_cached_hash(frozen=True)
class TupleIteratorGetItemSource(GetItemSource):
    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen.add_push_null(
            lambda: codegen.load_import_from(utils.__name__, "tuple_iterator_getitem")
        )
        codegen(self.base)
        codegen.append_output(codegen.create_load_const(self.index))
        codegen.extend_output(create_call_function(2, False))

    @functools.cached_property
    def _name_template(self) -> str:
        return (
            f"___tuple_iterator_getitem({{0}}, {_esc_str(self.index, apply_repr=True)})"
        )


@dataclass_with_cached_hash(frozen=True)
class ListReverseIteratorBackingListSource(ChainedSource):
    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen.add_push_null(
            lambda: codegen.load_import_from(
                utils.__name__, "list_reverseiterator_backing_list"
            )
        )
        codegen(self.base)
        codegen.extend_output(create_call_function(1, False))

    @functools.cached_property
    def _name_template(self) -> str:
        return "___list_reverseiterator_backing_list({0})"


@dataclass_with_cached_hash(frozen=True)
class NamedTupleFieldsSource(ChainedSource):
    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen(self.base)
        codegen.extend_output(codegen.create_load_attrs("_fields"))

    @property
    def _name_template(self) -> str:
        return "___namedtuple_fields({0})"


@dataclass_with_cached_hash(frozen=True)
class DataclassFieldsSource(ChainedSource):
    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen.add_push_null(
            lambda: codegen.load_import_from(utils.__name__, "dataclass_fields")
        )
        codegen(self.base)
        codegen.extend_output(create_call_function(1, False))

    @property
    def _name_template(self) -> str:
        return "___dataclass_fields({0})"


@dataclass_with_cached_hash(frozen=True)
class TypeSource(ChainedSource):
    def __post_init__(self) -> None:
        if self.base is None:
            raise AssertionError("TypeSource base must not be None")

    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen.add_push_null(lambda: codegen.load_import_from("builtins", "type"))
        codegen(self.base)
        codegen.extend_output(create_call_function(1, False))

    @property
    def _name_template(self) -> str:
        return "type({0})"


@dataclass_with_cached_hash(frozen=True)
class OptimizerSource(ChainedSource):
    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen(self.base)

    @property
    def _name_template(self) -> str:
        return "{0}"


@dataclass_with_cached_hash(frozen=True)
class NNModuleSource(ChainedSource):
    def can_reconstruct(
        self, codegen: "PyCodegen", *, visiting: set[int]
    ) -> ReconstructionStatus:
        if type(self).reconstruct is not NNModuleSource.reconstruct:
            return ReconstructionStatus.UNKNOWN
        return codegen.can_reconstruct(self.base, visiting=visiting)

    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen(self.base)

    def reconstruct_pycode(self, codegen: "PyCodegen") -> str:
        return self.base.reconstruct_pycode(codegen)

    @functools.cached_property
    def guard_source(self) -> GuardSource:
        return _GUARD_SOURCE_SPECIALIZED_NN_MODULE[self.base.guard_source]

    @property
    def _name_template(self) -> str:
        return "{0}"


@dataclass_with_cached_hash(frozen=True)
class UnspecializedNNModuleSource(NNModuleSource):
    @functools.cached_property
    def guard_source(self) -> GuardSource:
        return _GUARD_SOURCE_UNSPECIALIZED_NN_MODULE[self.base.guard_source]


@dataclass_with_cached_hash(frozen=True)
class UnspecializedBuiltinNNModuleSource(UnspecializedNNModuleSource):
    @functools.cached_property
    def guard_source(self) -> GuardSource:
        return _GUARD_SOURCE_UNSPECIALIZED_BUILTIN_NN_MODULE[self.base.guard_source]


@dataclass_with_cached_hash(frozen=True)
class FSDPNNModuleSource(NNModuleSource):
    @functools.cached_property
    def guard_source(self) -> GuardSource:
        return _GUARD_SOURCE_FSDP_MODULE[self.base.guard_source]


@dataclass_with_cached_hash(frozen=True)
class GlobalStateSource(Source):
    @property
    def _name_template(self) -> str:
        return ""

    @property
    def guard_source(self) -> GuardSource:
        return GuardSource.GLOBAL


@dataclass_with_cached_hash(frozen=True)
class ImportSource(Source):
    """Points to an imported module - used instead of GlobalSource
    in case the user has overridden the module name in their local namespace"""

    module_name: str

    @functools.cached_property
    def _name_template(self) -> str:
        return f"__import__('{self.module_name}')"

    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen.extend_output(
            [
                codegen.create_load_const(0),  # level
                create_build_tuple(0),  # fromlist
                codegen.create_import_name(self.module_name),
            ]
        )

    @property
    def guard_source(self) -> GuardSource:
        return GuardSource.GLOBAL


@dataclass_with_cached_hash(frozen=True)
class TorchFunctionModeStackSource(Source):
    ind: int

    @functools.cached_property
    def _name_template(self) -> str:
        return f"___get_torch_function_mode_stack_at({_esc_str(self._get_index())})"

    def _get_index(self) -> int:
        from .variables.torch_function import TorchFunctionModeStackVariable

        return TorchFunctionModeStackVariable.get_mode_index(self.ind)

    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen.add_push_null(
            lambda: codegen.load_import_from(
                utils.__name__, "get_torch_function_mode_stack_at"
            )
        )
        codegen.extend_output([codegen.create_load_const(self._get_index())])
        codegen.extend_output(create_call_function(1, False))

    @property
    def guard_source(self) -> GuardSource:
        return GuardSource.GLOBAL


@dataclass_with_cached_hash(frozen=True)
class ConstantSource(Source):
    source_name: str

    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen.append_output(codegen.create_load_global(self.source_name, add=False))

    def can_reconstruct(
        self, codegen: "PyCodegen", *, visiting: set[int]
    ) -> ReconstructionStatus:
        if type(self) is not ConstantSource:
            return ReconstructionStatus.UNKNOWN
        return (
            ReconstructionStatus.PROVEN
            if self.source_name in codegen.code_options["co_names"]
            else ReconstructionStatus.UNKNOWN
        )

    @property
    def guard_source(self) -> GuardSource:
        return GuardSource.CONSTANT

    @functools.cached_property
    def _name_template(self) -> str:
        return self.source_name

    def make_guard(self, fn: Any) -> Any:
        raise NotImplementedError


@dataclass_with_cached_hash(frozen=True)
class NumpyTensorSource(ChainedSource):
    @property
    def _name_template(self) -> str:
        return "___from_numpy({0})"

    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen.add_push_null(lambda: codegen.load_import_from("torch", "as_tensor"))
        codegen(self.base)
        codegen.extend_output(create_call_function(1, False))


@dataclass_with_cached_hash(frozen=True)
class SubclassAttrListSource(ChainedSource):
    @property
    def _name_template(self) -> str:
        return "{0}.__tensor_flatten__()[0]"


# Guard-only source that yields the inner tensor of an AsyncCollectiveTensor
# (ACT) and the base value unchanged for a plain Tensor. Used to guard on the
# unwrapped tensor so a graph traced on an ACT can be reused when the resolved
# plain Tensor is passed at runtime. See
# torch._dynamo.variables.builder.VariableBuilder.wrap_tensor.
@dataclass_with_cached_hash(frozen=True)
class UnwrapCollectiveTensorSource(ChainedSource):
    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen.add_push_null(
            lambda: codegen.load_import_from(
                "torch._dynamo.guards", "unwrap_async_collective_tensor"
            )
        )
        codegen(self.base)
        codegen.extend_output(create_call_function(1, False))

    @property
    def _name_template(self) -> str:
        return "___unwrap_async_collective_tensor({0})"


# NB: We don't expect you to actually ever generate guards against this
# source, it is ephemeral
@dataclass_with_cached_hash(frozen=True)
class FloatTensorSource(ChainedSource):
    @property
    def _name_template(self) -> str:
        return "___as_tensor({0})"


@dataclass_with_cached_hash(frozen=True)
class CallMethodItemSource(ChainedSource):
    @property
    def _name_template(self) -> str:
        return "{0}.item()"


@dataclass_with_cached_hash(frozen=True)
class ContextVarGetSource(ChainedSource):
    has_default: bool = False
    default_value: object = None

    def reconstruct(self, codegen: "PyCodegen") -> None:
        def load_get_method():
            codegen(self.base)
            codegen.extend_output(codegen.create_load_attrs("get"))

        codegen.add_push_null(load_get_method)
        if self.has_default:
            codegen.append_output(codegen.create_load_const(self.default_value))
            codegen.extend_output(create_call_function(1, False))
        else:
            codegen.extend_output(create_call_function(0, False))

    @functools.cached_property
    def _name_template(self) -> str:
        if self.has_default:
            return f"{{0}}.get({_esc_str(self.default_value, apply_repr=True)})"
        return "{0}.get()"


# This is a synthetic source that is associated with the singleton
# shape env guard we always register for all frames.  We get the actual
# guard contents from the ambient ShapeEnv
@dataclass_with_cached_hash(frozen=True)
class ShapeEnvSource(Source):
    @property
    def _name_template(self) -> str:
        return ""

    @property
    def guard_source(self) -> GuardSource:
        return GuardSource.SHAPE_ENV


@dataclass_with_cached_hash(frozen=True)
class CurrentStreamSource(Source):
    device: device_type
    # Distinguishes separate queries of one device; guards and
    # reconstruction use only `device`.
    query_id: int | None = None

    @functools.cached_property
    def _name_template(self) -> str:
        return f"___get_current_stream(torch.device('{_esc_str(self.device.type)}', {_esc_str(self.device.index)}))"

    def reconstruct(self, codegen: "PyCodegen") -> None:
        num_args = 1
        codegen.add_push_null(
            lambda: codegen.load_import_from(utils.__name__, "get_current_stream")
        )
        codegen.add_push_null(lambda: codegen.load_import_from("torch", "device"))
        codegen.extend_output([codegen.create_load_const(self.device.type)])
        if self.device.index is not None:
            num_args += 1
            codegen.extend_output([codegen.create_load_const(self.device.index)])
        codegen.extend_output(create_call_function(num_args, False))
        codegen.extend_output(create_call_function(1, False))

    @property
    def guard_source(self) -> GuardSource:
        return GuardSource.GLOBAL


@dataclass_with_cached_hash(frozen=True)
class BackwardStateSource(Source):
    @property
    def _name_template(self) -> str:
        return ""

    @property
    def guard_source(self) -> GuardSource:
        return GuardSource.BACKWARD_STATE


@functools.lru_cache
def get_local_source_name(
    source: Source, *, only_allow_input: bool = False
) -> str | None:
    if isinstance(source, ChainedSource):
        return get_local_source_name(source.base, only_allow_input=only_allow_input)
    if not isinstance(source, LocalSource):
        return None
    if only_allow_input and not source.is_input:
        return None
    return source.local_name


@functools.lru_cache
def is_from_local_source(source: Source, *, only_allow_input: bool = False) -> bool:
    return get_local_source_name(source, only_allow_input=only_allow_input) is not None


@functools.lru_cache
def is_from_global_source(source: Source) -> bool:
    return get_global_source_name(source) is not None


@functools.lru_cache
def get_global_source_name(source: Source | None) -> str | None:
    if isinstance(source, ChainedSource):
        return get_global_source_name(source.base)
    if not isinstance(source, GlobalSource):
        return None
    return source.global_name


@functools.lru_cache
def is_from_nonlocal_source(source: Source) -> bool:
    if isinstance(source, ChainedSource):
        return is_from_nonlocal_source(source.base)
    return (
        isinstance(source, LocalSource)
        and source.is_derefed_cell_contents
        and not source.is_input
    )


@functools.lru_cache
def is_from_closure_source(source: Source) -> bool:
    if isinstance(source, ClosureSource):
        return True
    if isinstance(source, ChainedSource):
        return is_from_closure_source(source.base)
    return False


@functools.lru_cache
def is_from_source(source: Source, target: Source) -> bool:
    if source == target:
        return True
    if isinstance(source, ChainedSource):
        return is_from_source(source.base, target)
    return False


@functools.lru_cache
def is_from_attr_proxy_source(source: Source) -> bool:
    if isinstance(source, AttrProxySource):
        return True
    if isinstance(source, ChainedSource):
        return is_from_attr_proxy_source(source.base)
    return False


@functools.lru_cache
def is_from_unspecialized_nn_module_source(source: Source) -> bool:
    if isinstance(source, UnspecializedNNModuleSource):
        return True
    if isinstance(source, ChainedSource):
        return is_from_unspecialized_nn_module_source(source.base)
    return False


@functools.lru_cache
def is_from_unspecialized_builtin_nn_module_source(source: Source) -> bool:
    if isinstance(source, UnspecializedBuiltinNNModuleSource):
        return True
    if isinstance(source, ChainedSource):
        return is_from_unspecialized_builtin_nn_module_source(source.base)
    return False


@functools.lru_cache
def is_from_unspecialized_param_buffer_source(source: Source) -> bool:
    if isinstance(source, UnspecializedParamBufferSource):
        return True
    if isinstance(source, ChainedSource):
        return is_from_unspecialized_param_buffer_source(source.base)
    return False


@functools.lru_cache
def is_from_flatten_script_object_source(source: Source) -> bool:
    if isinstance(source, FlattenScriptObjectSource):
        return True
    elif isinstance(source, ChainedSource):
        return is_from_flatten_script_object_source(source.base)
    return False


@functools.lru_cache
def is_from_optimizer_source(source: Source) -> bool:
    if isinstance(source, OptimizerSource):
        return True
    if isinstance(source, ChainedSource):
        return is_from_optimizer_source(source.base)
    return False


# TODO: can probably write a generic "test this on everything in the chain"
# helper
@functools.lru_cache
def is_from_defaults(source: Source) -> bool:
    if isinstance(source, DefaultsSource):
        return True

    # Accessed with func.__kwdefaults__["foo"]
    if (
        isinstance(source, DictGetItemSource)
        and isinstance(source.base, AttrSource)
        and source.base.member == "__kwdefaults__"
    ):
        return True

    # Accessed with func.__defaults__[0]
    if (
        isinstance(source, GetItemSource)
        and isinstance(source.base, AttrSource)
        and source.base.member == "__defaults__"
    ):
        return True

    if isinstance(source, ChainedSource):
        return is_from_defaults(source.base)
    return False


@functools.lru_cache
def is_from_skip_guard_source(source: Source) -> bool:
    if isinstance(source, SkipGuardSource):
        return True

    if isinstance(source, ChainedSource):
        return is_from_skip_guard_source(source.base)

    return False
