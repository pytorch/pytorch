"""Dynamo's variables for subclasses of tuple, namedtuples and structseqs (torch.return_types.*)."""

import types
from collections.abc import Callable
from typing import Any, TYPE_CHECKING

from torch._guards import Source
from torch.utils._pytree import GetAttrKey, is_structseq_class

from ..bytecode_transformation import create_build_tuple, create_call_function
from ..utils import namedtuple_fields, tracked_repr, tuple_methods, unpack_iterable
from .base import MutationType, ValueMutationNew, VariableTracker
from .tuples import TupleVariable
from .user_defined import is_namedtuple_field, UserDefinedObjectVariable


if TYPE_CHECKING:
    from torch._dynamo.codegen import PyCodegen
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase

    from .. import variables


class UserDefinedTupleVariable(UserDefinedObjectVariable, TupleVariable):
    """
    Represents user defined objects that are subclasses of tuple.

    NamedTupleVariable and StructSequenceVariable are subclasses that handle
    namedtuples and structseqs (torch.return_types.*) respectively.
    """

    _nonvar_fields = {
        "tuple_cls",
        *UserDefinedObjectVariable._nonvar_fields,
        *TupleVariable._nonvar_fields,
    }

    @staticmethod
    def get_vt_cls(cls: type) -> type["UserDefinedTupleVariable"]:
        if is_structseq_class(cls):
            return StructSequenceVariable
        return NamedTupleVariable

    def __init__(self, value, items=None, init_args=None, **kwargs):  # type: ignore[all]
        tx = kwargs.pop("tx", None)
        if items is None:
            # Emulate `tuple.__new__`: `tuple.__new__(cls)` with no iterable
            # arg builds an empty tuple, `tuple.__new__(cls, iterable)` builds
            # a tuple from the iterable.
            # https://github.com/python/cpython/blob/3.11/Objects/tupleobject.c#L697-L710
            #
            # TODO this duplicates the logic in `BuiltinVariable(tuple)`
            items: list[VariableTracker] = (
                unpack_iterable(tx, init_args[0]) if init_args else []
            )
        super().__init__(value, items=items, init_args=init_args, **kwargs)
        self.tuple_cls = type(value)
        self._base_methods = tuple_methods

    def _new_tuple(
        self,
        items: list[VariableTracker],
        mutation_type: MutationType | None = None,
    ) -> "TupleVariable":
        # A slice of a tuple subclass (including namedtuple, structseq) is a
        # plain tuple in CPython, not the subclass. Also avoids
        # TupleVariable._new_tuple's type(self)(items), which would misfire
        # on this class's (value, items) constructor.
        return TupleVariable(list(items), mutation_type=ValueMutationNew())

    def resolve_data_descriptor(
        self,
        tx: "InstructionTranslatorBase",
        name: str,
        type_attr: object,
        source: Source | None,
    ) -> VariableTracker:
        if is_namedtuple_field(type_attr):
            # namedtuple fields are _tuplegetter descriptors implemented in C.
            # Emulate _tuplegetter.__get__ via tracked tuple items because
            # self.value may be a freshly-created empty tuple from
            # SideEffects.get_example_value (tuple.__new__(cls) with no args)
            # or otherwise underpopulated. Subclasses (NamedTupleVariable,
            # StructSequenceVariable) may further override for their specific
            # descriptor types.
            _, (idx, _) = type_attr.__reduce__()
            return self.items[idx]
        return super().resolve_data_descriptor(tx, name, type_attr, source)

    def reconstruct(self, codegen: "PyCodegen") -> None:
        # Sourceless namedtuples/structseqs (e.g. tensor subclass metadata from
        # SourcelessBuilder) aren't in id_to_variable so codegen_save_tempvars
        # never processes them. When they appear in return values, codegen falls
        # through to call_reconstruct. This is the same pattern as other
        # sourceless containers (ConstDictVariable, TupleVariable, etc.).
        # UserDefinedDictVariable doesn't need this because it's never created
        # sourceless — it only comes from VariableBuilder which always has a
        # source.
        if self.source is not None:
            raise AssertionError(
                "reconstruct should only be called on sourceless tuples"
            )
        create_fn = self.get_construct_fn()
        codegen.add_push_null(
            lambda: codegen.append_output(
                codegen.create_load_const_unchecked(create_fn)
            )
        )
        # Build the iterable arg for Type._make(iterable) / Type(iterable).
        codegen.foreach(self.items)
        codegen.append_output(create_build_tuple(len(self.items)))
        codegen.extend_output(create_call_function(1, False))

    def get_construct_fn(self) -> Callable[..., Any]:
        raise NotImplementedError

    def _validate_rest_for_tree_map(
        self, rest: "list[VariableTracker]"
    ) -> list["UserDefinedTupleVariable"] | None:
        """Validate that rest args are compatible for tree_map fast-path."""
        others: list[UserDefinedTupleVariable] = []
        n = len(self.items)
        for candidate in rest:
            if (
                not isinstance(candidate, UserDefinedTupleVariable)
                or len(candidate.items) != n
                or candidate.tuple_cls is not self.tuple_cls
            ):
                return None
            others.append(candidate)
        return others

    def _make_tree_map_result(
        self, new_items: list[VariableTracker]
    ) -> "UserDefinedTupleVariable":
        return type(self)(
            self.value,
            items=new_items,
            mutation_type=ValueMutationNew(),
        )

    def _is_pytree_node(self) -> bool:
        from torch.utils._pytree import is_namedtuple_class

        return is_namedtuple_class(self.tuple_cls) or is_structseq_class(self.tuple_cls)

    def call_tree_map_branch(
        self,
        tx: "InstructionTranslatorBase",
        tree_map_fn: "variables.functions.UserFunctionVariable",
        map_fn: "VariableTracker",
        rest: "list[VariableTracker]",
        tree_map_kwargs: "dict[str, VariableTracker]",
    ) -> "VariableTracker":
        if not self._is_pytree_node():
            return super().call_tree_map_branch(
                tx, tree_map_fn, map_fn, rest, tree_map_kwargs
            )
        others = self._validate_rest_for_tree_map(rest)
        if others is None:
            return self._tree_map_fallback(
                tx, tree_map_fn, map_fn, rest, tree_map_kwargs
            )

        new_items: list[VariableTracker] = []
        for idx, item in enumerate(self.items):
            sibling_leaves = [o.items[idx] for o in others]
            new_items.append(
                item.call_tree_map(
                    tx, tree_map_fn, map_fn, sibling_leaves, tree_map_kwargs
                )
            )

        return self._make_tree_map_result(new_items)

    def call_tree_map_with_path_branch(
        self,
        tx: "InstructionTranslatorBase",
        tree_map_fn: "variables.functions.UserFunctionVariable",
        map_fn: "VariableTracker",
        rest: "list[VariableTracker]",
        tree_map_kwargs: "dict[str, VariableTracker]",
        keypath: "tuple[Any, ...]",
    ) -> "VariableTracker":
        if not self._is_pytree_node():
            return super().call_tree_map_with_path_branch(
                tx, tree_map_fn, map_fn, rest, tree_map_kwargs, keypath
            )
        others = self._validate_rest_for_tree_map(rest)
        if others is None:
            return self._tree_map_with_path_fallback(
                tx, tree_map_fn, map_fn, rest, tree_map_kwargs, keypath
            )

        fields = namedtuple_fields(self.tuple_cls)
        new_items: list[VariableTracker] = []
        for idx, item in enumerate(self.items):
            sibling_leaves = [o.items[idx] for o in others]
            child_keypath = keypath + (GetAttrKey(fields[idx]),)
            new_items.append(
                item.call_tree_map_with_path(
                    tx,
                    tree_map_fn,
                    map_fn,
                    sibling_leaves,
                    tree_map_kwargs,
                    child_keypath,
                )
            )

        return self._make_tree_map_result(new_items)


class NamedTupleVariable(UserDefinedTupleVariable):
    """Represents Python namedtuples (created via collections.namedtuple).

    Namedtuples use _tuplegetter descriptors for field access and
    Type(*args) / Type._make(iterable) for construction.
    """

    def resolve_data_descriptor(
        self,
        tx: "InstructionTranslatorBase",
        name: str,
        type_attr: object,
        source: Source | None,
    ) -> VariableTracker:
        if is_namedtuple_field(type_attr):
            # namedtuple fields are _tuplegetter descriptors implemented in C.
            # We emulate _tuplegetter.__get__ by indexing into the tracked
            # tuple items, because self.value may not hold actual runtime values.
            _, (idx, _) = type_attr.__reduce__()
            return self.items[idx]  # type: ignore[union-attr]
        return super().resolve_data_descriptor(tx, name, type_attr, source)

    def get_construct_fn(self) -> Callable[..., Any]:
        return self.tuple_cls._make  # type: ignore[attr-defined]

    def as_python_constant(self) -> Any:
        items = [x.as_python_constant() for x in self.items]
        return self.tuple_cls(*items)  # type: ignore[arg-type]

    def as_proxy(self) -> Any:
        items = [x.as_proxy() for x in self.items]
        return self.tuple_cls(*items)  # type: ignore[arg-type]

    def debug_repr(self) -> str:
        fields = namedtuple_fields(self.tuple_cls)
        items = ", ".join(
            f"{name}={item.debug_repr()}" for name, item in zip(fields, self.items)
        )
        return f"{self.tuple_cls.__name__}({items})"

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        fields = namedtuple_fields(self.tuple_cls)
        items = ", ".join(
            f"{name}={tracked_repr(tx, item)}" for name, item in zip(fields, self.items)
        )
        return VariableTracker.build(tx, f"{self.tuple_cls.__name__}({items})")


class StructSequenceVariable(UserDefinedTupleVariable):
    """Represents C-implemented PyStructSequence types (torch.return_types.*).

    Structseqs use Type(iterable) calling convention and reject tuple.__new__.
    """

    def resolve_data_descriptor(
        self,
        tx: "InstructionTranslatorBase",
        name: str,
        type_attr: object,
        source: Source | None,
    ) -> VariableTracker:
        if isinstance(type_attr, types.MemberDescriptorType):
            # Structseq fields are member_descriptor objects. We emulate
            # field access by looking up the field name in _fields and
            # indexing into the tracked tuple items.
            fields = namedtuple_fields(self.tuple_cls)
            if name in fields:
                return self.items[fields.index(name)]
        return super().resolve_data_descriptor(tx, name, type_attr, source)

    def get_construct_fn(self) -> Callable[..., Any]:
        return self.tuple_cls

    def as_python_constant(self) -> Any:
        items = [x.as_python_constant() for x in self.items]
        return self.tuple_cls(items)

    def as_proxy(self) -> Any:
        items = [x.as_proxy() for x in self.items]
        return self.tuple_cls(items)

    def debug_repr(self) -> str:
        fields = namedtuple_fields(self.tuple_cls)
        items = ", ".join(
            f"{name}={item.debug_repr()}" for name, item in zip(fields, self.items)
        )
        return f"{self.tuple_cls.__module__}.{self.tuple_cls.__qualname__}({items})"

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        fields = namedtuple_fields(self.tuple_cls)
        items = ", ".join(
            f"{name}={tracked_repr(tx, item)}" for name, item in zip(fields, self.items)
        )
        return VariableTracker.build(
            tx,
            f"{self.tuple_cls.__module__}.{self.tuple_cls.__qualname__}({items})",
        )
