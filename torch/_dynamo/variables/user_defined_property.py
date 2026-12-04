r"""Compose user-defined object tracking with property and context-manager behavior."""

from typing import Any, TYPE_CHECKING

from ..utils import property_methods
from .base import AttributeMutationNew, GetSet, Member
from .ctx_manager import GenericContextWrappingVariable
from .descriptors import PropertyVariable
from .user_defined import UserDefinedObjectVariable


if TYPE_CHECKING:
    from ..codegen import PyCodegen


class UserDefinedPropertyVariable(UserDefinedObjectVariable, PropertyVariable):
    _nonvar_fields = {
        *UserDefinedObjectVariable._nonvar_fields,
        *PropertyVariable._nonvar_fields,
    }
    _base_methods = property_methods

    def __init__(self, value: property, **kwargs: Any) -> None:
        is_new = isinstance(kwargs.get("mutation_type"), AttributeMutationNew)
        super().__init__(value, descriptor=None if is_new else value, **kwargs)

    def lookup_tp_getset_member(self, name: str) -> GetSet | Member | None:
        if name in PropertyVariable.tp_members or name in PropertyVariable.tp_getset:
            if self.lookup_class_mro_attr(name) is not property.__dict__.get(name):
                return None
        return super().lookup_tp_getset_member(name)

    def reconstruct(self, codegen: "PyCodegen") -> None:
        PropertyVariable.reconstruct(self, codegen)


class UserDefinedPropertyContextManagerVariable(
    GenericContextWrappingVariable, UserDefinedPropertyVariable
):
    pass
