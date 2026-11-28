import types
from typing import Any, TYPE_CHECKING

from .base import AttributeMutationNew, GetSet, Member
from .descriptors import PropertyVariable
from .object_protocol import mro_lookup
from .user_defined import UserDefinedObjectVariable


if TYPE_CHECKING:
    from ..codegen import PyCodegen


class UserDefinedPropertyVariable(UserDefinedObjectVariable, PropertyVariable):
    _nonvar_fields = {
        *UserDefinedObjectVariable._nonvar_fields,
        *PropertyVariable._nonvar_fields,
    }
    _base_methods = {
        method
        for method in property.__dict__.values()
        if isinstance(method, (types.MethodDescriptorType, types.WrapperDescriptorType))
    }

    def __init__(self, value: property, **kwargs: Any) -> None:
        is_new = isinstance(kwargs.get("mutation_type"), AttributeMutationNew)
        super().__init__(value, descriptor=None if is_new else value, **kwargs)

    def lookup_tp_getset_member(self, name: str) -> GetSet | Member | None:
        if name in PropertyVariable.tp_members or name in PropertyVariable.tp_getset:
            if mro_lookup(self.python_type(), name) is not property.__dict__.get(name):
                return None
        return super().lookup_tp_getset_member(name)

    def reconstruct(self, codegen: "PyCodegen") -> None:
        PropertyVariable.reconstruct(self, codegen)
