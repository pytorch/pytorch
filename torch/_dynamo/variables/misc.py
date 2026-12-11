"""
This module contains miscellaneous variable tracker implementations for various Python types
and features used in Dynamo's symbolic execution. These classes help track and propagate
information about different kinds of variables during graph capture.

Key classes include:
- SuperVariable: Handles super() calls and method resolution
- ExceptionVariable: Tracks exception objects
- RandomVariable: Manages random number generators
- GetAttrVariable: Tracks attribute access
- MethodWrapperVariable: Handles method wrappers
- PythonModuleVariable: Tracks Python modules
- NumpyVariable: Handles numpy functions and types
- StringFormatVariable: Manages string formatting
- DebuggingVariable: Handles print and logging
"""

import builtins
import contextvars
import dataclasses
import enum
import functools
import inspect
import itertools
import logging
import random
import re
import sys
import types
import typing
import weakref
from collections.abc import Callable, Sequence
from random import Random
from types import BuiltinFunctionType
from typing import Any, cast, NoReturn, TYPE_CHECKING, TypeGuard

import torch._C
import torch._numpy as tnp
import torch.utils._pytree as pytree
from torch._C._dynamo import get_type_tp_name
from torch._dynamo.variables.lists import TupleVariable
from torch._guards import Source

from .. import config, graph_break_hints, trace_rules, variables
from ..bytecode_transformation import (
    create_call_function,
    create_call_function_ex,
    create_instruction,
)
from ..create_parameter_op import do_not_convert_to_tracable_parameter
from ..exc import (
    handle_observed_exception,
    ObservedAttributeError,
    raise_observed_exception,
    raise_type_error,
    raise_value_error,
    unimplemented,
)
from ..guards import _has_tangent, GuardBuilder, install_guard
from ..mutation_guard import unpatched_nn_module_init
from ..source import (
    AttrSource,
    GenericAttrSource,
    GetItemSource,
    GlobalStateSource,
    LocalSource,
    TypeMROSource,
    TypeSource,
    WeakRefCallSource,
)
from ..utils import (
    check_positional,
    check_unspec_or_constant_args,
    istype,
    no_keywords,
    proxy_args_kwargs,
    raise_args_mismatch,
    unpack_iterable,
)
from .base import (
    AsPythonConstantNotImplementedError,
    AttributeMutationExisting,
    GetSet,
    getset_build,
    load_pending_mutation,
    Member,
    Method,
    NO_SUCH_SUBOBJ,
    readonly_setter,
    VariableTracker,
)
from .constant import ConstantVariable
from .functions import (
    NestedUserFunctionVariable,
    UserFunctionVariable,
    UserMethodVariable,
)
from .object_protocol import generic_getattr, mro_attr_source, python_constant_repr_impl
from .user_defined import (
    call_random_fn,
    is_standard_setattr,
    RandomCallOnSource,
    UserDefinedObjectVariable,
)


if TYPE_CHECKING:
    # numpy is an optional runtime dependency, so it is only imported for the
    # dtype annotation below. Everything that actually touches numpy at runtime
    # goes through torch._numpy or a guarded import inside a class body.
    import numpy as np

    from torch._dynamo.codegen import PyCodegen
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase


class SuperVariable(VariableTracker):
    # PySuper_Type: https://github.com/python/cpython/blob/v3.13.0/Objects/typeobject.c#L11511
    _cpython_type = super

    _nonvar_fields = {
        *VariableTracker._nonvar_fields,
    }

    def __init__(
        self,
        typevar: VariableTracker,
        objvar: VariableTracker | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        # typevar is the first argument to super(). In the case where no argument
        # is provided to super(), it is the __class__ object where
        # the super() function is being called
        self.typevar = typevar
        # objvar here must be an instance or subtype of typevar.
        # In the case where super() is called without arguments, it is the first argument
        # to the current function where super() is called from (self for regular method,
        # cls for a classmethod)
        self.objvar = objvar

    @staticmethod
    def create(typevar: VariableTracker, objvar: VariableTracker) -> "SuperVariable":
        return SuperVariable(
            typevar, objvar, mutation_type=variables.base.ValueMutationNew()
        )

    def python_type(self) -> type:
        return builtins.super

    def tp_init_impl(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        from ..resume_execution import ContinueExecutionCache
        from ..symbolic_convert import InstructionTranslator
        from .builder import VariableBuilder

        if not isinstance(self, SuperVariable):
            unimplemented(
                gb_type="Reinitializing an existing super object",
                context="",
                explanation="Dynamo cannot replay super.__init__ on an object created outside the current graph.",
                hints=[*graph_break_hints.SUPPORTABLE],
            )
        no_keywords(tx, "super", kwargs)
        check_positional(tx, "super", len(args), 0, 2)
        if args:
            typevar = args[0]
            objvar = args[1] if len(args) == 2 else None
        else:
            if tx.f_code in ContinueExecutionCache.generated_code_metadata:
                unimplemented(
                    gb_type="Zero-argument super.__init__ in a resume frame",
                    context="",
                    explanation="A resume frame does not have the original first argument in its first local slot.",
                    hints=[*graph_break_hints.SUPPORTABLE],
                )
            if not tx.f_code.co_argcount:
                raise_observed_exception(
                    RuntimeError, tx, args=["super(): no arguments"]
                )
            name = tx.f_code.co_varnames[0]
            objvar = tx.symbolic_locals.get(name)
            if name in tx.f_code.co_cellvars:
                objvar = cast(CellVariable, tx._cellvar(name))._current_contents(tx)
            elif (
                objvar is None
                and isinstance(tx, InstructionTranslator)
                and name in tx.f_locals
                and (
                    sys.version_info >= (3, 12)
                    or not any(
                        inst.opname == "DELETE_FAST" and inst.argval == name
                        for inst in tx.instructions
                    )
                )
            ):
                objvar = VariableBuilder(tx, LocalSource(name, is_input=True))(
                    tx.f_locals[name]
                )
            if objvar is None or isinstance(objvar, (NullVariable, DeletedVariable)):
                raise_observed_exception(
                    RuntimeError, tx, args=["super(): arg[0] deleted"]
                )
            if "__class__" not in tx.f_code.co_freevars:
                raise_observed_exception(
                    RuntimeError, tx, args=["super(): __class__ cell not found"]
                )
            typevar = cast(CellVariable, tx._cellvar("__class__"))._current_contents(tx)
            if typevar is None:
                raise_observed_exception(
                    RuntimeError, tx, args=["super(): empty __class__ cell"]
                )
        if not issubclass(typevar.python_type(), type):
            if not args:
                msg = f"super(): __class__ is not a type ({typevar.python_type_name()})"
                raise_observed_exception(RuntimeError, tx, args=[msg])
            raise_type_error(
                tx,
                "super() argument 1 must be type, not "
                + (
                    "None"
                    if typevar.is_constant_none()
                    else get_type_tp_name(typevar.python_type())
                ),
            )
        type_arg = typevar.as_python_constant()
        if objvar is not None and objvar.is_constant_none():
            objvar = None
        if objvar is not None:
            obj_type = objvar.python_type()
            obj_is_type = issubclass(obj_type, type)
            checked_type = objvar.as_python_constant() if obj_is_type else obj_type
            # supercheck uses subtype checks without metaclass hooks.
            valid = type.__subclasscheck__(
                type_arg, checked_type
            ) or type.__subclasscheck__(type_arg, obj_type)
            if not valid:
                try:
                    classvar = generic_getattr(tx, objvar, "__class__")
                    class_type = classvar.get_real_python_backed_value()
                    if class_type is NO_SUCH_SUBOBJ:
                        unimplemented(
                            gb_type="super(): unresolved __class__",
                            context=f"objvar: {objvar}, classvar: {classvar}",
                            explanation="Dynamo cannot determine the object's __class__ "
                            "to validate super() initialization.",
                            hints=[*graph_break_hints.SUPPORTABLE],
                        )
                except ObservedAttributeError:
                    handle_observed_exception(tx)
                    class_type = None
                valid = isinstance(class_type, type) and type.__subclasscheck__(
                    type_arg, class_type
                )
                if valid:
                    unimplemented(
                        gb_type="super(): proxy __class__ initialization",
                        context=f"objvar: {objvar}",
                        explanation="Dynamo cannot reconstruct super() initialized "
                        "through a proxy's __class__ without repeating attribute lookup.",
                        hints=[*graph_break_hints.SUPPORTABLE],
                    )
            if not valid:
                msg = "super(type, obj): obj must be an instance or subtype of type"
                if sys.version_info >= (3, 13):
                    kind = "type" if obj_is_type else "instance of"
                    msg = (
                        f"super(type, obj): obj ({kind} {get_type_tp_name(checked_type)[:200]}) "
                        f"is not an instance or subtype of type ({get_type_tp_name(type_arg)[:200]})."
                    )
                raise_type_error(tx, msg)
        tx.output.side_effects.mutation(self)
        self.typevar = typevar
        self.objvar = objvar
        return ConstantVariable.create(None)

    def reconstruct(self, codegen: "PyCodegen") -> None:
        from .builder import SourcelessBuilder

        codegen.add_push_null(
            lambda: codegen(SourcelessBuilder.create_internal_builtin(super))
        )
        codegen(self.typevar)
        if self.objvar is not None:
            codegen(self.objvar)
            codegen.extend_output(create_call_function(2, False))
        else:
            codegen.extend_output(create_call_function(1, False))

    def _resolved_getattr_and_source(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> tuple[Any, AttrSource | None]:
        if not self.objvar:
            unimplemented(
                gb_type="1-arg super not implemented",
                context="",
                explanation=f"Dynamo failed to trace attribute `{name}` accessed "
                f"via `super()` (for type `{self.typevar}` and object `{self.objvar}`) "
                "because one-argument of super() is not supported.",
                hints=[
                    "Use two-argument super(type, object_or_type).",
                ],
            )
        if self.objvar is None:
            raise AssertionError("super() requires objvar to be set")
        search_type = self.typevar.as_python_constant()

        # The rest of this function does two things:
        #   - Walk the mro to find where the attribute comes from to be
        #     able to provide accurate source
        #   - Call the getattr to get the object

        # Find the class object, where the function lives.
        # When objvar is "self", use type(self), when objvar is "cls", use it as-is
        type_to_use = self.objvar.python_type()
        type_to_use_source: Source | None = (
            TypeSource(self.objvar.source) if self.objvar.source else None
        )
        if isinstance(self.objvar, variables.TensorWithTFOverrideVariable):
            # as_subclass() can retain the input's source while changing its type.
            type_to_use_source = self.objvar.class_type_var(tx).source
        if issubclass(type_to_use, type):
            # objvar itself is a type (e.g. `super(Base, cls)` or
            # `super(Base, list)`); as_python_constant() works uniformly here
            # since objvar must be a type-representing VariableTracker
            # (UserDefinedClassVariable, TypeVariable, ...), unlike
            # `.value` which only some of those define.
            type_to_use = self.objvar.as_python_constant()
            type_to_use_source = self.objvar.source

        source = None
        search_mro = type_to_use.__mro__

        try:
            start_index = search_mro.index(search_type) + 1
        except ValueError:
            # Corner case where the typevar is not in the mro of the objvar
            # https://github.com/python/cpython/blob/3.11/Objects/typeobject.c#L8843-L8844
            # supercheck picks "instance of X" vs "type X" off PyType_Check(obj),
            # so hand it the real object rather than type_to_use, which is always
            # a type and would report an instance as "type X".
            obj_for_check = self.objvar.get_real_python_backed_value()
            if obj_for_check is NO_SUCH_SUBOBJ:
                obj_for_check = type_to_use
            try:
                resolved = getattr(super(search_type, obj_for_check), name)
            except TypeError as e:
                raise_type_error(tx, str(e))
            else:
                return resolved, None
        # Implemented based on https://github.com/python/cpython/blob/3.11/Objects/typeobject.c#L8812
        # super has its getattro implementation. The key point is that instead of calling getattr, it checks the
        # attribute in the class __dict__
        # pyrefly: ignore [unbound-name]
        for index in range(start_index, len(search_mro)):
            # Don't call getattr, just check the __dict__ of the class
            if resolved_getattr := search_mro[index].__dict__.get(name, NO_SUCH_SUBOBJ):
                if resolved_getattr is not NO_SUCH_SUBOBJ:
                    # Equivalent of something like type(L['self']).__mro__[1].attr_name
                    if type_to_use_source:
                        source = AttrSource(
                            GetItemSource(TypeMROSource(type_to_use_source), index),
                            name,
                        )
                    return resolved_getattr, source

        unimplemented(
            gb_type="Unable to resolve super getattr",
            context="",
            explanation=f"Dynamo failed to trace attribute `{name}` accessed "
            f"via `super()` (for type `{self.typevar}` and object `{self.objvar}`) "
            "because the resolved attribute type is not supported.",
            hints=[
                "Ensure the attribute exists in the parent class.",
                "Check the arguments passed to `super()`.",
            ],
        )

    def tp_getattro_impl(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> VariableTracker:
        # Check if getattr is a constant. If not, delay the actual work by
        # wrapping the result in GetAttrVariable. Mostly super is called with a
        # method, so most of the work is delayed to call_function.
        #
        # We could have just implemented a const_getattr. However, super is
        # special when it comes to finding sources. Compared to other VTs, super
        # requires the attr name to walk the mro and find the actual source (and
        # not just AttrSource).
        value, source = self._resolved_getattr_and_source(tx, name)
        if not variables.ConstantVariable.is_literal(value):
            # Bound methods retain their receiver and MRO after super.__init__.
            return GetAttrVariable(self.clone(), name, py_type=type(value))
        if source:
            install_guard(source.make_guard(GuardBuilder.CONSTANT_MATCH))
        return variables.ConstantVariable.create(value, source=source)

    def call_method(
        self,
        tx: "InstructionTranslatorBase",
        name: str,
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        from .builder import VariableBuilder

        inner_fn, source = self._resolved_getattr_and_source(tx, name)
        if self.objvar is None:
            raise AssertionError("super() requires objvar to be set for method calls")
        # This essentially simulates CPython's `super_getattro`:
        # https://github.com/python/cpython/blob/a1c52d1265c65bcf0d9edf87e143843ad54f9b8f/Objects/typeobject.c#L11138-L11168
        # where `inner_fn` is the VT for `res = _super_lookup_descr(...)`.
        #
        # However, `res`'s type needs to be checked for `tp_descr_get`, and
        # applied if it has one. We currently don't have polyfills for all the
        # relevant `tp_descr_get`, so we explicitly handle the cases we care
        # about here (e.g., note the staticmethod, classmethod cases).
        if inner_fn is object.__init__:
            return VariableTracker.tp_init_impl(self.objvar, tx, args, kwargs)
        elif (
            isinstance(inner_fn, types.WrapperDescriptorType)
            and inner_fn.__name__ == "__init__"
            and issubclass(inner_fn.__objclass__, BaseException)
            and inner_fn.__objclass__.__basicsize__ == BaseException.__basicsize__
            and isinstance(self.objvar, variables.UserDefinedExceptionObjectVariable)
            and not kwargs
        ):
            # BaseException_init stores the positional args on the instance.
            # https://github.com/python/cpython/blob/3.13/Objects/exceptions.c#L84
            self.objvar.args = list(args)
            return variables.ConstantVariable.create(None)
        elif inner_fn is types.SimpleNamespace.__init__ and isinstance(
            self.objvar, variables.SimpleNamespaceVariable
        ):
            # namespace_init is a tp_init slot wrapper, so none of the function
            # or descriptor branches below match it.
            return self.objvar.tp_init_impl(tx, args, kwargs)
        elif inner_fn is torch.nn.Module.__init__:
            objvar = self.objvar
            from ..side_effects import AttributeMutationNew

            if (
                isinstance(objvar, variables.UserDefinedObjectVariable)
                and isinstance(objvar.mutation_type, AttributeMutationNew)
                and not (args or kwargs)
            ):
                with do_not_convert_to_tracable_parameter():
                    fn_vt = VariableTracker.build(
                        tx, unpatched_nn_module_init, source=source
                    )
                    return fn_vt.call_function(tx, [self.objvar] + args, kwargs)
            else:
                unimplemented(
                    gb_type="Unsupported super().__init__() call",
                    context=f"call_method {self} {name} {args} {kwargs}",
                    explanation="Dynamo encountered a super().__init__() call "
                    f"on {objvar} that resolved to a `torch.nn.Module.__init__()` "
                    "call that we cannot trace.",
                    hints=[*graph_break_hints.DIFFICULT],
                )
        elif (
            self.objvar.source
            and hasattr(inner_fn, "__name__")
            and inner_fn.__name__ == "__new__"
            and variables.UserDefinedClassVariable.is_supported_new_method(inner_fn)
        ):
            user_cls = inner_fn.__self__
            if hasattr(user_cls, "__module__") and user_cls.__module__ == "builtins":
                user_cls_vt: VariableTracker = VariableTracker.build(tx, user_cls)
            else:
                if source is None:
                    raise AssertionError(
                        "source must not be None for user-defined class"
                    )
                user_cls_source = source.member
                user_cls_vt = variables.UserDefinedClassVariable(  # noqa: RVT001
                    user_cls, source=user_cls_source
                )
            # `args[0]` (== `cls` in `super().__new__(cls, ...)`) is not a
            # receiver, so this must go through the tp_new slot, not
            # call_method (whose generic unbound-method-forwarding blocks,
            # e.g. for set/frozenset/list/tuple, assume args[0] is a receiver
            # instance and would misdispatch cls as one).
            return user_cls_vt.tp_new_impl(tx, args, kwargs)
        elif isinstance(inner_fn, staticmethod) and isinstance(
            inner_fn.__func__, types.FunctionType
        ):
            fn_vt = VariableTracker.build(
                tx, inner_fn.__func__, source=source, realize=True
            )
            return fn_vt.call_function(tx, args, kwargs)
        elif isinstance(inner_fn, classmethod) and isinstance(
            inner_fn.__func__, types.FunctionType
        ):
            if isinstance(self.objvar, variables.UserDefinedClassVariable):
                # super().classmethod is called from a classmethod itself. So,
                # super was converted to super(__class__, cls) in bytecode and
                # therefore we have to propagate the cls.
                cls_variable = self.objvar
            else:
                # current function is an instance method, therefore super was
                # converted to super(__class__, self). We have to find
                # type(self) to bind the cls to the parent classmethod.
                # Note that it can't be the self.typevar because __class__ is
                # the class where the method is defined, which could be
                # different from type(self) with polymorphism.
                cls_source = None
                if self.objvar.source:
                    cls_source = TypeSource(self.objvar.source)
                cls_variable = VariableTracker.build(
                    tx,
                    self.objvar.value_type,  # type: ignore[attr-defined]
                    cls_source,
                )
            if source is None:
                raise AssertionError(
                    "source must not be None for classmethod resolution"
                )
            fn_vt = VariableTracker.build(
                tx,
                inner_fn.__func__,
                source=AttrSource(source, "__func__"),
                realize=True,
            )
            return fn_vt.call_function(tx, [cls_variable, *args], kwargs)
        elif isinstance(inner_fn, types.FunctionType):
            fn_vt = VariableTracker.build(tx, inner_fn, source=source, realize=True)
            # With a class objvar, either objvar is super()'s su_obj_type, so
            # CPython passes obj=NULL to the descriptor, or the real super()
            # fallback in _resolved_getattr_and_source already applied it
            # (metaclass case). Either way the function is called unbound.
            # https://github.com/python/cpython/blob/v3.13.0/Objects/typeobject.c#L11162-L11166
            if issubclass(self.objvar.python_type(), type):
                return fn_vt.call_function(tx, args, kwargs)
            return fn_vt.call_function(tx, [self.objvar] + args, kwargs)
        elif isinstance(inner_fn, types.MethodType):
            return variables.UserMethodVariable(
                VariableBuilder.create_internal_user_function(
                    inner_fn.__func__,
                    source=source and AttrSource(source, "__func__"),
                ),
                self.objvar,
                source=source,
            ).call_function(tx, args, kwargs)
        elif is_standard_setattr(inner_fn) and isinstance(
            self.objvar, UserDefinedObjectVariable
        ):
            from .object_protocol import object_generic_setattr

            no_keywords(tx, "wrapper __setattr__", kwargs)
            return object_generic_setattr(tx, self.objvar, *args)
        elif inner_fn is object.__delattr__:
            attr = args[0]
            try:
                attr = attr.as_python_constant()
            except NotImplementedError as exc:
                unimplemented(
                    gb_type="Non-constant attribute given to `super().__delattr__()`",
                    context=f"call_method {self} {name}",
                    explanation="Dynamo requires the attribute name passed to "
                    "`super().__delattr__(...)` to be a constant (string).",
                    hints=[
                        "Ensure the attribute name is a string literal or a constant variable."
                    ],
                    from_exc=exc,
                )
            if not tx.output.side_effects.is_attribute_mutation(self.objvar):
                unimplemented(
                    gb_type="Attempted super().__delattr__() on an object without mutation tracking",
                    context=f"call_method {self} {name}",
                    explanation="Dynamo needs to track mutations on an object "
                    "before `super().__delattr__` can be used on it. But the "
                    f"object ({self.objvar}) doesn't have attribute mutation "
                    "tracking enabled.",
                    hints=[
                        "Ensure the object is tracked by Dynamo's side effect system.",
                        *graph_break_hints.DYNAMO_BUG,
                    ],
                )
            if not isinstance(attr, str):
                raise AssertionError(f"attr must be a str, got {type(attr)}")
            tx.output.side_effects.store_attr(
                self.objvar, attr, variables.DeletedVariable()
            )
            return variables.ConstantVariable.create(None)
        elif (
            isinstance(self.objvar, variables.UserDefinedObjectVariable)
            and self.objvar._base_methods is not None
            and inner_fn in self.objvar._base_methods
        ):
            return self.objvar.call_base_method(tx, name, args, kwargs)
        elif inner_fn is object.__getattribute__:
            attr_name = args[0].value  # type: ignore[attr-defined]
            # object.__getattribute__ IS PyObject_GenericGetAttr.  Delegate
            # to the shared implementation so that __dict__, __class__,
            # polyfilled C descriptors, etc. are all handled consistently.
            if isinstance(self.objvar, UserDefinedObjectVariable):
                return self.objvar.generic_getattr(tx, attr_name)

            attr_value = None
            try:
                attr_value = object.__getattribute__(
                    self.objvar.value,  # pyrefly: ignore[missing-attribute]
                    attr_name,
                )
            except AttributeError:
                raise_observed_exception(AttributeError, tx)

            attr_source = None
            if self.objvar.source is not None:
                attr_source = GenericAttrSource(self.objvar.source, attr_name)
            return VariableTracker.build(tx, attr_value, attr_source)
        elif inner_fn is torch._C._disabled_torch_function_impl:
            # See `THPModule_disable_torch_function` for the C impl.
            # The signature of _disabled_torch_function_impl is similar to
            # `__torch_function__`, just without the first `cls` argument:
            #  * (func, types, args, kwargs)
            func = args[0]
            # pyrefly: ignore [implicit-any]
            tf_kwargs = {}
            tf_args = args[2].items  # type: ignore[attr-defined]
            # type: ignore[attr-defined]
            for hash_key_vt, value_vt in args[3].items.items():
                key_str = hash_key_vt.vt.as_python_constant()
                tf_kwargs[key_str] = value_vt

            tx_old = tx.symbolic_torch_function_state.torch_function_subclass_enabled
            tx.symbolic_torch_function_state.torch_function_subclass_enabled = False
            try:
                return func.call_function(tx, tf_args, tf_kwargs)
            finally:
                tx.symbolic_torch_function_state.torch_function_subclass_enabled = (
                    tx_old
                )
        elif (
            isinstance(inner_fn, types.MethodDescriptorType)
            and inner_fn in trace_rules.get_tensor_method()
        ):
            # FunctionType but implementation is in C, we support some of these,
            # e.g., tensor ops like `torch.Tensor.to`.
            fn_var = VariableTracker.build(tx, inner_fn, source, realize=True)
            return fn_var.call_function(tx, [self.objvar] + args, kwargs)
        elif isinstance(inner_fn, types.BuiltinFunctionType):
            fn_vt = VariableTracker.build(tx, inner_fn, source=source, realize=True)
            return fn_vt.call_function(tx, args, kwargs)

        unimplemented(
            gb_type="Attempted to call a super() attribute that is "
            "not a function or method",
            context=f"call_method {self} {name}",
            explanation="Dynamo does not know how to trace the call "
            f"`super().{name}()` because `super().{name}` is not a "
            "function or method attribute.",
            hints=[
                "Ensure the attribute accessed via `super()` is a standard method or function.",
            ],
        )

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        return python_constant_repr_impl(self, tx)


class UnknownVariable(VariableTracker):  # noqa: RVT001
    """
    It could be anything!
    """


class DelayGraphBreakVariable(UnknownVariable):  # noqa: RVT001
    """
    Used to insert a dummy variable in the stack to do the graph break at CALL_FUNCTION.
    """

    def __init__(
        self,
        msg: str | None = None,
        hints: list[str] | None = None,
        callable_var: VariableTracker | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.msg = msg
        self.hints = hints or []
        self.callable_var = callable_var

    def reconstruct(self, codegen: "PyCodegen") -> None:
        if self.callable_var is None:
            return super().reconstruct(codegen)
        codegen(self.callable_var)

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        name = "" if self.source is None else self.source.name
        unimplemented(
            gb_type="Unsupported function call (delayed)",
            context=f"source: {self.source}",
            explanation="Dynamo determined that a graph break should occur "
            f"when calling `{name}`. Reason: {self.msg}",
            hints=self.hints,
        )


class ComptimeVariable(VariableTracker):
    """
    This variable is special, it lets you execute arbitrary code at
    Dynamo compile time
    """

    def reconstruct(self, codegen: "PyCodegen") -> None:
        raise NotImplementedError("comptime is special form")

    def tp_getattro_impl(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> VariableTracker:
        from ..comptime import comptime

        if self.source is None:
            raise AssertionError("ComptimeVariable requires a source")
        # To support the comptime.print_graph convenience accessors
        return VariableTracker.build(
            tx, getattr(comptime, name), source=AttrSource(self.source, name)
        )

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        from ..comptime import ComptimeContext

        # TODO: support an expression form as well
        # Second argument is runtime lambda, ignored
        if kwargs or len(args) > 2:
            raise_args_mismatch(
                tx,
                "comptime()",
                "at most 2 args and 0 kwargs",
                f"{len(args)} args and {len(kwargs)} kwargs",
            )
        fn = args[0]
        if isinstance(fn, UserFunctionVariable):
            fn.get_function()(ComptimeContext(tx))
        elif isinstance(fn, UserMethodVariable):
            # Bind the receiver: get_function() is the plain function, so
            # calling it would pass the ComptimeContext as `self`.
            fn.guard_as_python_constant()(ComptimeContext(tx))
        elif isinstance(fn, NestedUserFunctionVariable):
            # We have to manually bind the freevars ourselves
            code = fn.get_code()
            if fn.closure:
                raise_type_error(
                    tx,
                    f"comptime function must not have free variables, but these variables were free: {code.co_freevars}",
                )
            func = types.FunctionType(
                code,
                fn.f_globals,
                fn.fn_name.as_python_constant(),
                # type: ignore[attr-defined]
                tuple(fn.defaults.items) if fn.defaults else None,
                # We could automatically promote free variables into
                # ComptimeVar but this is confusing if you access
                # a free variable that we actually DO have the runtime
                # value for
                # tuple(make_cell(ComptimeVar(i)) for i in fn.closure.items)
                (),
            )
            func(ComptimeContext(tx))
        else:
            raise RuntimeError(f"unsupported argument to comptime: {type(fn)}")

        return variables.ConstantVariable.create(None)


class CellVariable(VariableTracker):  # noqa: RVT001
    # PyCell_Type: https://github.com/python/cpython/blob/v3.13.0/Objects/cellobject.c#L151
    _cpython_type = types.CellType

    # If the cell existed before Dynamo tracing started, this will be the
    # VariableTracker that represents the cell content.
    #
    # Note that all mutation to the cell (i.e., its content) will be buffered in
    # SideEffects, rather than being reflected here. One can think of
    # `CellVariable` as a special case for `UserDefinedObjectVariable`.
    pre_existing_contents: VariableTracker | None

    # This is set when this cell can be referenced via `LOAD/STORE_DEREF` in the
    # root frame via this name (e.g., the name is in `co_cellvars/co_freevars`).
    local_name: str | None = None

    def __init__(
        self, pre_existing_contents: VariableTracker | None = None, **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)
        self.pre_existing_contents = pre_existing_contents

    def python_type(self) -> type:
        return types.CellType

    def _current_contents(
        self, tx: "InstructionTranslatorBase"
    ) -> VariableTracker | None:
        """Cell contents, or None if the cell is empty (PyCell_GET == NULL).

        An empty cell is represented by the DeletedVariable marker, both for a
        cell that was never assigned (pre_existing_contents) and for one
        emptied by `del` (the pending cell_contents mutation).
        """
        side_effects = tx.output.side_effects
        if side_effects.has_pending_mutation_of_attr(self, "cell_contents"):
            contents = side_effects.load_attr(
                self, "cell_contents", deleted_ok=True, check=False
            )
        else:
            contents = self.pre_existing_contents
        if contents is None or isinstance(contents, DeletedVariable):
            return None
        return contents

    def tp_richcompare_impl(
        self, tx: "InstructionTranslatorBase", other: VariableTracker, op: str
    ) -> VariableTracker:
        """
        cell_richcompare: cells compare by contents, and an empty cell sorts
        before any non-empty cell. Non-cells are not handled.
        https://github.com/python/cpython/blob/v3.13.0/Objects/cellobject.c#L82-L100
        """

        from .object_protocol import generic_richcompare

        if not isinstance(other, CellVariable):
            return ConstantVariable.create(NotImplemented)

        self_contents = self._current_contents(tx)
        other_contents = other._current_contents(tx)
        if self_contents is not None and other_contents is not None:
            return generic_richcompare(tx, self_contents, other_contents, op)

        # Py_RETURN_RICHCOMPARE(b == NULL, a == NULL, op)
        return generic_richcompare(
            tx,
            ConstantVariable.create(other_contents is None),
            ConstantVariable.create(self_contents is None),
            op,
        )

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        return python_constant_repr_impl(self, tx)


class NewGlobalVariable(VariableTracker):
    @classmethod
    def create(cls, source: Source) -> "NewGlobalVariable":
        return cls(source=source, mutation_type=AttributeMutationExisting())


def produce_trampoline_autograd_apply(fn_cls: Any) -> Callable[..., Any]:
    def trampoline_autograd_apply(*args: Any, **kwargs: Any) -> Any:
        return fn_cls.apply(*args, **kwargs)

    # type: ignore[attr-defined]
    trampoline_autograd_apply._origin = produce_trampoline_autograd_apply
    return trampoline_autograd_apply


def _forward_ad_active(tx: "InstructionTranslatorBase", value: Any) -> bool:
    """Whether a forward-AD tangent can reach an `apply` on `value`.

    A dual made inside the frame (`dual_level()`, `enter_dual_level()`,
    `torch.func.jvp`) shows on the fake value. The global `_current_level` is no
    use for that: Dynamo inlines `enter_dual_level()`, so the global stays -1
    while tracing, and a live level says nothing about whether this input
    carries a tangent. Level 0 is the only one there can be, since forward AD
    does not support nesting.

    A dual graph input breaks when it is wrapped only if no functorch transform
    is active. Under one, as in jvp(vmap(compile(f))), its fake value drops the
    tangent, so when a dual level was live at frame entry, check the real value
    of every graph input, since any of them may flow into `apply`.
    """
    has_dual = False

    def visit(vt: VariableTracker) -> None:
        nonlocal has_dual
        if vt.is_tensor() and not has_dual:
            has_dual = _has_tangent(vt.as_proxy().node.meta.get("example_value"))

    VariableTracker.visit(visit, value)
    if has_dual or tx.output.dual_level < 0:
        return has_dual
    for var in tx.output.input_source_to_var.values():
        if var.is_tensor():
            grapharg = var.as_proxy().node.meta.get("grapharg")
            if grapharg is not None and _has_tangent(grapharg.example):
                return True
    return False


class AutogradFunctionVariable(VariableTracker):
    """represents a torch.autograd.Function subclass or constructed instance"""

    _nonvar_fields = {
        "fn_cls",
        "fn_cls_source",
        "represents_instance",
        *VariableTracker._nonvar_fields,
    }

    def __init__(
        self,
        fn_cls: Any,
        fn_cls_source: Source | None = None,
        represents_instance: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.fn_cls = fn_cls
        self.fn_cls_source = fn_cls_source if fn_cls_source is not None else self.source
        self.represents_instance = represents_instance

    def python_type(self) -> type:
        return type

    def get_real_python_backed_value(self) -> Any:
        if self.represents_instance:
            return NO_SUCH_SUBOBJ
        return self.fn_cls

    def tp_hash_impl(self, tx: "InstructionTranslatorBase") -> tuple[int, bool]:
        if self.represents_instance:
            if inspect.getattr_static(self.fn_cls, "__hash__") is not object.__hash__:
                self._unsupported_method("__hash__")
            try:
                hash_source = self._get_raw_attribute_source(tx, "__hash__")
                if hash_source is None:
                    self._unsupported_method("__hash__")
                install_guard(hash_source.make_guard(GuardBuilder.BUILTIN_MATCH))
            except NotImplementedError:
                self._unsupported_method("__hash__")
            return super().tp_hash_impl(tx)
        if self.fn_cls_source is not None:
            try:
                install_guard(self.fn_cls_source.make_guard(GuardBuilder.CLASS_MATCH))
                return hash(self.fn_cls), False
            except NotImplementedError:
                pass
        return hash(self.fn_cls), True

    def call_obj_hasattr(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> "ConstantVariable":
        if self.fn_cls_source is None:
            return super().call_obj_hasattr(tx, name)
        install_guard(
            self.fn_cls_source.make_guard(
                functools.partial(GuardBuilder.HASATTR, attr=name)
            )
        )
        return variables.ConstantVariable.create(hasattr(self.fn_cls, name))

    def _resolve_kwargs(
        self,
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
        is_setup_ctx_defined: bool,
    ) -> list[VariableTracker] | None:
        """Resolve kwargs to positional args using forward().__code__.

        Uses co_varnames/co_argcount directly to match the C++
        resolve_kwargs_to_positional in python_function.cpp.
        Keyword-only args are not resolved; callers should graph break.
        """
        fn = self.fn_cls.forward
        code = fn.__code__
        has_ctx = not is_setup_ctx_defined
        param_offset = 1 if has_ctx else 0
        param_names = list(code.co_varnames[param_offset : code.co_argcount])

        for name in kwargs:
            if name not in param_names:
                return None
            if param_names.index(name) < len(args):
                raise TypeError(f"forward() got multiple values for argument '{name}'")

        max_idx = max(
            (param_names.index(name) for name in kwargs),
            default=len(args) - 1,
        )

        result: list[VariableTracker] = list(args)
        for i in range(len(args), max_idx + 1):
            name = param_names[i]
            if name in kwargs:
                result.append(kwargs[name])
            else:
                raise TypeError(
                    f"forward() missing required argument: '{name}' (position {i})"
                )
        return result

    _inherited_setup_context_guard = staticmethod(
        functools.partial(
            GuardBuilder.ID_MATCH,
            recompile_hint=(
                "This torch.autograd.Function.apply call uses the inherited "
                "setup_context, so forward receives ctx (a "
                "torch.autograd.function.FunctionCtx). Dynamo guards the exact "
                "setup_context method because a custom method would change how "
                "forward is called. This check also runs under torch.no_grad()."
            ),
        ),
    )
    _overridden_setup_context_guard = staticmethod(
        functools.partial(
            GuardBuilder.ID_MATCH,
            recompile_hint=(
                "This torch.autograd.Function.apply call uses a custom "
                "setup_context, so forward receives no ctx. When this call tracks "
                "gradients, setup_context prepares ctx (a "
                "torch.autograd.function.FunctionCtx) for backward. Dynamo guards "
                "the exact setup_context function because replacing it could "
                "change the forward or backward path. This check also runs under "
                "torch.no_grad(), even if the replacement is another custom method."
            ),
        ),
    )

    def call_apply(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        from torch.autograd.function import _SingleLevelFunction

        from .builder import VariableBuilder

        setup_ctx_src = (
            AttrSource(self.fn_cls_source, "setup_context")
            if self.fn_cls_source is not None
            else None
        )
        setup_context = self.fn_cls.setup_context
        is_setup_ctx_defined = setup_context is not _SingleLevelFunction.setup_context
        if setup_ctx_src is not None:
            # Function.apply changes calling conventions based on whether
            # setup_context is the exact inherited implementation.
            guard_fn = (
                self._overridden_setup_context_guard
                if is_setup_ctx_defined
                else self._inherited_setup_context_guard
            )
            install_guard(setup_ctx_src.make_guard(guard_fn))

        if torch._C._are_functorch_transforms_active():
            from torch._C._functorch import TransformType
            from torch._functorch.autograd_function import has_overridden_vmap_rule
            from torch._functorch.pyfunctorch import (
                retrieve_current_functorch_interpreter,
            )

            # Under vmap, Function.apply goes through custom_function_call_vmap.
            # Inlining forward matches it only for generate_vmap_rule=True; a
            # vmap staticmethod (and its output checks) is not traced.
            interpreter = retrieve_current_functorch_interpreter()
            if interpreter.key() == TransformType.Vmap and (
                not self.fn_cls.generate_vmap_rule
                or has_overridden_vmap_rule(self.fn_cls)
            ):
                unimplemented(
                    gb_type="autograd.Function without a generated vmap rule under vmap",
                    context=f"call_apply {self}",
                    explanation=f"vmap over {self.fn_cls.__name__} runs custom_function_call_vmap, which Dynamo only models for generate_vmap_rule=True without a vmap staticmethod.",
                    hints=[
                        "Use generate_vmap_rule=True if the generated rule is enough.",
                        *graph_break_hints.SUPPORTABLE,
                    ],
                )

        if kwargs:
            resolved = self._resolve_kwargs(args, kwargs, is_setup_ctx_defined)
            if resolved is None:
                unimplemented(
                    gb_type="autograd_function_kwonly_args",
                    context=f"forward() has keyword-only args: {set(kwargs) - set(self.fn_cls.forward.__code__.co_varnames)}",
                    explanation="autograd.Function.apply does not support keyword-only arguments in forward().",
                    hints=[*graph_break_hints.SUPPORTABLE],
                )
            args = resolved
            kwargs = {}

        requires_grad = False

        def visit(vt: VariableTracker) -> None:
            nonlocal requires_grad
            if vt.is_tensor():
                # type: ignore[attr-defined]
                if vt.requires_grad is not False:
                    requires_grad = True
            if isinstance(vt, variables.NNModuleVariable):
                if vt.is_training(tx):
                    requires_grad = True

        VariableTracker.visit(visit, (args, kwargs))

        # Forward-mode duals carry requires_grad=False, so the branch below is
        # not taken under forward AD. Check the custom jvp here instead, or
        # tracing forward() inline would silently swap it for the default
        # forward-AD rules of the primitives it decomposes into.
        jvp_fn = self.fn_cls.jvp  # type: ignore[attr-defined]
        if jvp_fn is not torch.autograd.Function.jvp:
            reverse_ad = requires_grad and torch.is_grad_enabled()
            if reverse_ad or _forward_ad_active(tx, (args, kwargs)):
                unimplemented(
                    gb_type="Unsupported custom jvp",
                    context=f"call_apply {self} {args} {kwargs}",
                    explanation="Dynamo does not support tracing "
                    "`torch.autograd.Function` subclasses that define "
                    "a custom `jvp` method.",
                    hints=[
                        "Remove the custom `jvp` method if possible.",
                        *graph_break_hints.SUPPORTABLE,
                    ],
                )
            # Not breaking relied on no graph input carrying a tangent, which
            # nothing guards by default. Pin the dual level, and if one is
            # already live, that every input is still not dual, so a later dual
            # input recompiles instead of reusing a graph that inlined forward()
            # and dropped the jvp.
            install_guard(GlobalStateSource().make_guard(GuardBuilder.DUAL_LEVEL))
            if tx.output.dual_level >= 0:
                for source, var in tx.output.input_source_to_var.items():
                    if var.is_tensor():
                        install_guard(source.make_guard(GuardBuilder.NO_TANGENT_MATCH))

        if requires_grad and torch.is_grad_enabled():
            source = self.fn_cls_source

            from torch._functorch.autograd_function import (
                autograd_function_forward_rewritten,
            )

            forward_fn = self.fn_cls.forward

            if is_setup_ctx_defined:
                # If setup_context is defined, we generate a new forward function which includes
                # the original forward and setup_context function, and trace the new forward function.
                forward_fn = autograd_function_forward_rewritten(
                    self.fn_cls.forward, setup_context
                )
                # The forward points to a new function now, so we can't use the
                # old source. Later on, we guard specifically on
                # is_setup_ctx_defined
                source = None

            vjp_fn = self.fn_cls.vjp  # type: ignore[attr-defined]
            if vjp_fn is not torch.autograd.Function.vjp:
                unimplemented(
                    gb_type="Unsupported custom vjp",
                    context=f"call_apply {self} {args} {kwargs}",
                    explanation="Dynamo does not support tracing "
                    "`torch.autograd.Function` subclasses that define "
                    "a custom `vjp` method.",
                    hints=[
                        "Remove the custom `vjp` method if possible.",
                        "Use standard `backward` instead if applicable.",
                        *graph_break_hints.SUPPORTABLE,
                    ],
                )

            from .higher_order_ops import AutogradFunctionApplyVariable

            if source is None and not is_setup_ctx_defined:
                source = AttrSource(
                    tx.import_source(self.fn_cls.__module__), self.fn_cls.__name__
                )
            apply_source = source and AttrSource(source, member="apply")
            val = AutogradFunctionApplyVariable(  # noqa: RVT001
                forward_fn,
                self.fn_cls.backward,
                source,
                source=apply_source,
            ).call_function(tx, args, kwargs)
            if self.fn_cls_source and is_setup_ctx_defined:
                fwd_src = AttrSource(self.fn_cls_source, "forward")
                install_guard(fwd_src.make_guard(GuardBuilder.CLOSURE_MATCH))
                setup_ctx_src = AttrSource(self.fn_cls_source, "setup_context")
                install_guard(setup_ctx_src.make_guard(GuardBuilder.CLOSURE_MATCH))

            return val

        if self.fn_cls_source:
            source = AttrSource(self.fn_cls_source, "forward")
        else:
            source = None

        fn = self.fn_cls.forward
        if not is_setup_ctx_defined:
            ctx = AutogradFunctionContextVariable.create(tx, args, kwargs)
            args = [ctx, *args]
        if isinstance(fn, types.FunctionType):
            fn_vt = VariableTracker.build(tx, fn, source=source, realize=True)
            return fn_vt.call_function(tx, args, kwargs)
        elif isinstance(fn, types.MethodType):
            return variables.UserMethodVariable(
                VariableBuilder.create_internal_user_function(
                    fn.__func__, source=source and AttrSource(source, "__func__")
                ),
                VariableTracker.build(tx, self.fn_cls),
                source=source,
            ).call_function(tx, args, kwargs)
        else:
            unimplemented(
                gb_type="Non-function or method in subclass of torch.autograd.Function",
                context=f"call_apply {self} {args} {kwargs}",
                explanation="Dynamo requires the `forward` attribute of a "
                "`torch.autograd.Function` subclass to be a standard Python "
                f"function or method. Found type `{type(fn).__name__}` instead.",
                hints=[
                    "Ensure the `forward` method is defined as a regular "
                    "function or instance method."
                ],
            )

    def call_backward(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        fn = self.fn_cls.backward
        if (
            type(args[0].value)  # type: ignore[attr-defined]
            is not torch._dynamo.external_utils.FakeBackwardCFunction
        ):
            raise AssertionError(
                f"Expected FakeBackwardCFunction, got {type(args[0].value)}"
            )
        if not isinstance(fn, types.FunctionType):
            raise AssertionError(f"Expected FunctionType, got {type(fn)}")
        if self.source is None:
            raise AssertionError("AutogradFunctionVariable requires a source")
        fn_source = AttrSource(self.source, "backward")
        fn_vt = VariableTracker.build(tx, fn, source=fn_source, realize=True)
        return fn_vt.call_function(tx, args, kwargs)

    def apply(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        from .builder import wrap_fx_proxy

        if trace_rules.is_callable_allowed(self.fn_cls):
            trampoline_autograd_apply = produce_trampoline_autograd_apply(self.fn_cls)
            return wrap_fx_proxy(
                tx=tx,
                proxy=tx.output.create_proxy(
                    "call_function",
                    trampoline_autograd_apply,
                    *proxy_args_kwargs(args, kwargs),
                ),
            )
        return self.call_apply(tx, args, kwargs)

    def backward(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        return self.call_backward(tx, args, kwargs)

    tp_methods = {
        "apply": Method(apply),
        "backward": Method(backward),
    }

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> "AutogradFunctionVariable":
        return cast(
            AutogradFunctionVariable,
            self.clone(
                source=None,
                source_location=None,
                mutation_type=None,
                dict_vt=None,
                represents_instance=True,
            ),
        )

    def _resolve_staticmethod(
        self,
        obj: Any,
        source: Source | None,
        descriptor_source: Source | None,
        name: str,
    ) -> VariableTracker:
        func = obj.__get__(self.fn_cls)
        traced = trace_rules.lookup(func)
        if traced is None:
            unimplemented(
                gb_type="Unsupported callable in torch.autograd.Function staticmethod",
                context=f"{self.fn_cls.__qualname__}.{name}",
                explanation="Dynamo could not determine how to trace a staticmethod "
                "on a torch.autograd.Function subclass.",
                hints=["Use a standard function or another supported callable."],
            )
        if source is None or descriptor_source is None:
            return traced(func)  # type: ignore[misc]

        # create_with_source can guard the function's code, but callers also
        # observe function identity (for example, setup_context comparisons).
        func_source = AttrSource(descriptor_source, "__func__")
        install_guard(source.make_guard(GuardBuilder.ID_MATCH))
        install_guard(func_source.make_guard(GuardBuilder.ID_MATCH))
        return traced.create_with_source(  # type: ignore[attr-defined]
            func, source=func_source
        )

    def _get_raw_attribute_source(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> Source | None:
        if self.fn_cls_source is None:
            return None

        source = mro_attr_source(tx, self.fn_cls, self.fn_cls_source, name)
        if source is not None:
            install_guard(source.make_guard(GuardBuilder.TYPE_MATCH))
        return source

    def _unsupported_method(self, name: str) -> NoReturn:
        unimplemented(
            gb_type="Unsupported autograd.Function method",
            context=f"call_method {self} {name}",
            explanation="Dynamo does not support calling the method "
            f"`{name}` directly on the `torch.autograd.Function` "
            "instance. Supported methods include `apply`, `backward`, "
            "static methods, and class methods.",
            hints=[
                "Ensure the method is decorated with `@staticmethod` "
                "or `@classmethod` if it's meant to be called on the class.",
            ],
        )

    def tp_getattro_impl(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> VariableTracker:
        source = AttrSource(self.source, name) if self.source is not None else None

        if name == "apply":
            return CallMethodVariable(self, name, source=source)

        if source is None:
            return GetAttrVariable(self, name)

        try:
            obj = inspect.getattr_static(self.fn_cls, name)
        except AttributeError:
            unimplemented(
                gb_type="Missing attribute on torch.autograd.Function subclass",
                context=f"{self.fn_cls.__qualname__}.{name}",
                explanation="Dynamo could not statically resolve an attribute "
                "access on a torch.autograd.Function subclass.",
                hints=[
                    "Define the missing autograd.Function attribute before compiling."
                ],
            )

        if type(obj) is staticmethod:
            descriptor_source = self._get_raw_attribute_source(tx, name)
            if descriptor_source is None:
                self._unsupported_method(name)
            return self._resolve_staticmethod(obj, source, descriptor_source, name)
        elif type(obj) is classmethod:
            return GetAttrVariable(self, name, py_type=types.MethodType, source=source)

        return super().tp_getattro_impl(tx, name)

    def call_method(
        self,
        tx: "InstructionTranslatorBase",
        name: str,
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # apply is a C method and backward is a @staticmethod, so they would
        # not reach the Method handlers through the branches below.
        if name in self.tp_methods:
            return super().call_method(tx, name, args, kwargs)

        source = (
            AttrSource(self.fn_cls_source, name)
            if self.fn_cls_source is not None
            else None
        )
        try:
            obj = inspect.getattr_static(self.fn_cls, name)
        except AttributeError:
            obj = None

        if type(obj) is staticmethod:
            descriptor_source = self._get_raw_attribute_source(tx, name)
            if descriptor_source is not None:
                return self._resolve_staticmethod(
                    obj, source, descriptor_source, name
                ).call_function(tx, args, kwargs)
        elif type(obj) is classmethod:
            descriptor_source = self._get_raw_attribute_source(tx, name)
            if descriptor_source is not None:
                func_source = AttrSource(descriptor_source, "__func__")
                install_guard(func_source.make_guard(GuardBuilder.ID_MATCH))
                return variables.UserMethodVariable(
                    variables.UserFunctionVariable.create_with_source(
                        obj.__func__, func_source
                    ),
                    self,
                    source=source,
                ).call_function(tx, args, kwargs)

        self._unsupported_method(name)


@dataclasses.dataclass
class SavedTensorBox:
    tensors: list[VariableTracker] = dataclasses.field(default_factory=list)


class AutogradFunctionContextVariable(UserDefinedObjectVariable):
    """
    Tracks an autograd.Function() context using mutation tracking in side_effects.py
    """

    _nonvar_fields = {
        "proxy",
        "inference",
        "saved_tensors",
        "output_grad_dtypes",
        *UserDefinedObjectVariable._nonvar_fields,
    }

    def __init__(
        self,
        value: Any,
        value_type: type | None = None,
        inference: bool = False,
        saved_tensors: Any | None = None,
        non_differentiable: Any | None = None,
        dirty_tensors: list[VariableTracker] | None = None,
        output_grad_dtypes: tuple[torch.dtype | None, ...] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(value=value, value_type=value_type, **kwargs)
        self.inference = inference
        self.saved_tensors = saved_tensors
        self.non_differentiable = non_differentiable
        self.dirty_tensors = dirty_tensors
        self.output_grad_dtypes = output_grad_dtypes

    # _FunctionBase.needs_input_grad is a writable getset. apply() seeds it as an
    # instance-dict entry, so user writes go there too and reads see them;
    # without a pending entry the read falls through to tp_getattro_impl.
    def _get_needs_input_grad(
        self, tx: "InstructionTranslatorBase"
    ) -> VariableTracker | None:
        return load_pending_mutation(tx, self, "needs_input_grad")

    def _set_needs_input_grad(
        self, tx: "InstructionTranslatorBase", value: VariableTracker | None
    ) -> VariableTracker:
        # setNeedsInputGrad stores NULL for del, which the getter reads as None.
        if value is None:
            value = ConstantVariable.create(None)
        se = tx.output.side_effects
        se.store_instance_dict_attr(self, "needs_input_grad", value)
        return ConstantVariable.create(None)

    tp_getset = {
        "needs_input_grad": GetSet(_get_needs_input_grad, _set_needs_input_grad)
    }

    @staticmethod
    def create(
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker] | None = None,
        kwargs: dict[str, VariableTracker] | None = None,
    ) -> VariableTracker:
        out = tx.output.side_effects.track_object_new(
            None,
            torch.autograd.function.FunctionCtx,
            functools.partial(
                AutogradFunctionContextVariable,
                inference=True,
                saved_tensors=SavedTensorBox(),
            ),
            {},
        )
        if args and not kwargs:
            # The real apply() populates ctx.needs_input_grad; mirror it as a
            # regular attribute store so reads and user writes both flow
            # through the generic side_effects machinery.
            # pyrefly: ignore [missing-attribute]
            needs_input_grad = tuple(x.is_tensor() and x.requires_grad for x in args)
            tx.output.side_effects.store_instance_dict_attr(
                out, "needs_input_grad", ConstantVariable.create(needs_input_grad)
            )
        return out

    def as_proxy(self) -> Any:
        # type: ignore[attr-defined]
        if self.proxy is None:
            unimplemented(
                gb_type="proxy not set",
                context=f"as_proxy {self}",
                explanation="Dynamo requires the autograd.Function context "
                "to be initialized with a proxy.",
                hints=[*graph_break_hints.DYNAMO_BUG],
            )
        # type: ignore[attr-defined]
        return self.proxy

    def mark_non_differentiable(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        no_keywords(tx, "mark_non_differentiable", kwargs)
        self.non_differentiable = proxy_args_kwargs(args, {})[0]
        return variables.ConstantVariable.create(None)

    def mark_dirty(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        no_keywords(tx, "mark_dirty", kwargs)
        if not self.inference:
            unimplemented(
                gb_type="Unsupported autograd.Function context `mark_dirty`",
                context=f"call_method {self} mark_dirty",
                explanation="Dynamo only supports tracing ctx.mark_dirty "
                "inside autograd.Function.apply.",
                hints=[*graph_break_hints.SUPPORTABLE],
            )
        self.dirty_tensors = args
        return variables.ConstantVariable.create(None)

    def set_output_grad_dtype(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        no_keywords(tx, "set_output_grad_dtype", kwargs)
        dtypes = (
            tuple(arg.as_python_constant() for arg in args)
            if all(arg.is_python_constant() for arg in args)
            else None
        )
        if (
            getattr(self, "proxy", None) is None
            or self.output_grad_dtypes is not None
            or dtypes is None
            or not all(d is None or isinstance(d, torch.dtype) for d in dtypes)
        ):
            unimplemented(
                gb_type="Unsupported autograd.Function context `set_output_grad_dtype`",
                context=f"call_method {self} set_output_grad_dtype {args}",
                explanation="Dynamo only supports tracing a single "
                "ctx.set_output_grad_dtype call with constant torch.dtype or "
                "None arguments inside autograd.Function.apply.",
                hints=[*graph_break_hints.SUPPORTABLE],
            )
        self.output_grad_dtypes = dtypes
        return variables.ConstantVariable.create(None)

    def save_for_backward(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if self.saved_tensors is None:
            unimplemented(
                gb_type="Unsupported autograd.Function context `save_for_backward`",
                context=f"call_method {self} save_for_backward",
                explanation="Dynamo requires the `saved_tensors` attribute "
                "to be initialized on the `autograd.Function` context object.",
                hints=[
                    "Ensure that the `saved_tensors` attribute is properly "
                    "initialized before calling `save_for_backward`. "
                    "`save_for_backward` only supported on a newly constructed `torch.autograd.function.FunctionCtx`.",
                ],
            )
        if self.saved_tensors is None:
            raise AssertionError(
                "saved_tensors must be initialized before save_for_backward"
            )
        if not self.inference:
            if kwargs or not self.source:
                raise_type_error(
                    tx, "save_for_backward() requires a source and no keyword arguments"
                )
            tx.output.side_effects.track_save_for_backward(self, args)

        # In eager mode, multiple calls to .save_for_backward() will overwrite previous calls.
        if len(self.saved_tensors.tensors) > 0:
            # pyrefly: ignore [implicit-any]
            self.saved_tensors.tensors = []
        for arg in args:
            self.saved_tensors.tensors.append(arg)
        return variables.ConstantVariable.create(None)

    tp_methods = {
        "mark_non_differentiable": Method(mark_non_differentiable),
        "mark_dirty": Method(mark_dirty),
        "save_for_backward": Method(save_for_backward),
        "set_output_grad_dtype": Method(set_output_grad_dtype),
    }

    def tp_getattro_impl(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> VariableTracker:
        if name in [
            "save_for_backward",
            "mark_dirty",
            "mark_non_differentiable",
            "set_output_grad_dtype",
        ]:
            return LambdaVariable(
                lambda *args, **kwargs: self.call_method(tx, name, list(args), kwargs)
            )
        if name == "dirty_tensors":
            if self.dirty_tensors is None:
                return variables.ConstantVariable.create(None)
            return variables.TupleVariable(list(self.dirty_tensors))
        if name == "saved_tensors" and self.saved_tensors is not None:
            return variables.TupleVariable(list(self.saved_tensors.tensors))

        return super().tp_getattro_impl(tx, name)


class AutogradEngineVariable(UserDefinedObjectVariable):
    """
    Represents a torch._C._ImperativeEngine instance.
    """

    def __init__(
        self,
        value: torch._C._ImperativeEngine,
        value_type: type[torch._C._ImperativeEngine] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(value=value, value_type=value_type, **kwargs)

    def queue_callback(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if torch._dynamo.compiled_autograd.in_compiled_autograd_region:
            if not (tx.one_graph or tx.error_on_graph_break):
                raise AssertionError(
                    "queue_callback() is only supported when Compiled Autograd is enabled with fullgraph=True"
                )
            # queue_callback is a method-wrapper, no need to insert a guard.
            fn_vt = VariableTracker.build(
                tx,
                torch._dynamo.external_utils.FakeCompiledAutogradEngine.queue_callback,
            )
            return fn_vt.call_function(
                tx,
                (tx.output.side_effects.get_ca_final_callbacks_var(), *args),
                kwargs,
            )
        unimplemented(
            gb_type="Unsupported torch._C._ImperativeEngine.queue_callback()",
            context=f"call_method {self} queue_callback",
            explanation="queue_callback() is only supported when "
            "Compiled Autograd is enabled with fullgraph=True.",
            hints=[],
        )

    tp_methods = {"queue_callback": Method(queue_callback)}


class LambdaVariable(VariableTracker):  # noqa: RVT001
    # TODO: change to Ts = TypeVarTuple("Ts") for py 3.11+
    def __init__(self, fn: Callable[..., VariableTracker], **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.fn = fn

    def python_type(self) -> type:
        return types.FunctionType

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        return self.fn(*args, **kwargs)


class GetAttrVariable(VariableTracker):  # noqa: RVT001
    _nonvar_fields = {
        "name",
        "py_type",
        *VariableTracker._nonvar_fields,
    }

    def __init__(
        self,
        obj: VariableTracker,
        name: str,
        py_type: type | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if not isinstance(obj, VariableTracker):
            raise AssertionError(f"obj must be a VariableTracker, got {type(obj)}")
        if not isinstance(name, str):
            raise AssertionError(f"name must be a str, got {type(name)}")
        self.obj = obj
        self.name = name
        self.py_type = py_type  # In some cases we know the type (ex. tensor methods)

    def python_type(self) -> type:
        if self.py_type is not None:
            return self.py_type
        else:
            return super().python_type()

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.obj}, {self.name})"

    @staticmethod
    def create_getattr_proxy(base_proxy: torch.fx.Proxy, attr: str) -> Any:
        return getattr(base_proxy, attr)

    def as_proxy(self) -> Any:
        return GetAttrVariable.create_getattr_proxy(self.obj.as_proxy(), self.name)

    def as_python_constant(self) -> Any:
        constant = self.obj.as_python_constant()
        try:
            return getattr(constant, self.name)
        except AttributeError:
            raise NotImplementedError(f"{self} is not a constant") from None

    def tp_hash_impl(self, tx: "InstructionTranslatorBase") -> tuple[int, bool]:
        # GetAttrVariable can wrap various types (bound methods, descriptors,
        # etc.) with different C tp_hash.  Resolve to the actual value and hash.
        try:
            val = self.as_python_constant()
        except (AsPythonConstantNotImplementedError, NotImplementedError):
            from ..exc import unimplemented

            unimplemented(
                gb_type="Non-constant GetAttrVariable hash",
                context=f"tp_hash_impl {self}",
                explanation=f"Cannot hash {self} because Dynamo doesn't know how to represent "
                "the type of the getattr() result, which is not a constant.",
                hints=[*graph_break_hints.SUPPORTABLE],
            )
        return hash(val), False

    def const_getattr(self, tx: "InstructionTranslatorBase", name: str) -> Any:
        if not isinstance(self.obj, variables.NNModuleVariable):
            raise NotImplementedError
        step1 = tx.output.get_submodule(self.obj.module_key)
        if self.name not in step1.__dict__:
            raise NotImplementedError
        step2 = inspect.getattr_static(step1, self.name)
        if name not in step2.__dict__:
            raise NotImplementedError
        return inspect.getattr_static(step2, name)

    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen(self.obj)
        codegen.extend_output(codegen.create_load_attrs(self.name))

    def tp_richcompare_impl(
        self, tx: "InstructionTranslatorBase", other: "VariableTracker", op: str
    ) -> "VariableTracker":
        from .object_protocol import generic_richcompare

        try:
            resolved = self.obj.tp_getattro_impl(tx, self.name)
        except NotImplementedError:
            resolved = None
        if resolved is None or isinstance(resolved, GetAttrVariable):
            if self.obj.is_python_constant():
                val = getattr(self.obj.as_python_constant(), self.name)
                resolved = VariableTracker.build(tx, val)
            else:
                unimplemented(
                    gb_type="Unresolved GetAttrVariable comparison",
                    context=f"tp_richcompare_impl {self} {op}",
                    explanation=f"Cannot compare {self} because the attribute "
                    f"could not be resolved to a concrete value.",
                    hints=[*graph_break_hints.SUPPORTABLE],
                )
        return generic_richcompare(tx, resolved, other, op)

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        return self.obj.call_method(tx, self.name, args, kwargs)

    def mp_subscript_impl(
        self,
        tx: "InstructionTranslatorBase",
        key: VariableTracker,
    ) -> VariableTracker:
        if self.name == "__dict__" and hasattr(self.obj, "get_dict_vt"):
            return self.obj.get_dict_vt(tx).mp_subscript_impl(tx, key)
        return super().mp_subscript_impl(tx, key)

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        return python_constant_repr_impl(self, tx)


class CallMethodVariable(VariableTracker):  # noqa: RVT001
    """A method bound to a VT instance.

    Returned by object_generic_getattr when the MRO walk finds a method
    on a VT that has custom call_method logic.
    """

    _nonvar_fields = {
        "method_name",
        *VariableTracker._nonvar_fields,
    }

    def __init__(
        self,
        obj: VariableTracker,
        method_name: str,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.obj = obj
        self.method_name = method_name

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.obj}, {self.method_name})"

    def python_type(self) -> type:
        try:
            return type(self.as_python_constant())
        except (AsPythonConstantNotImplementedError, AttributeError):
            return types.MethodType

    def as_python_constant(self) -> Any:
        return getattr(self.obj.as_python_constant(), self.method_name)

    def tp_hash_impl(self, tx: "InstructionTranslatorBase") -> tuple[int, bool]:
        try:
            return hash(self.as_python_constant()), False
        except AsPythonConstantNotImplementedError:
            return id(self), True

    def call_obj_hasattr(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> "ConstantVariable":
        if (
            isinstance(self.obj, AutogradFunctionVariable)
            and self.method_name == "apply"
            and getattr(self.obj.fn_cls, "generate_vmap_rule", False)
        ):
            return variables.ConstantVariable.create(
                hasattr(self.obj.fn_cls.apply, name)
            )
        return super().call_obj_hasattr(tx, name)

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        return self.obj.call_method(tx, self.method_name, args, kwargs)

    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen(self.obj)
        codegen.extend_output(codegen.create_load_attrs(self.method_name))

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        return python_constant_repr_impl(self, tx)


class PythonModuleVariable(VariableTracker):
    # PyModule_Type: https://github.com/python/cpython/blob/v3.13.0/Objects/moduleobject.c#L1203
    _cpython_type = types.ModuleType

    _nonvar_fields = {
        "value",
        "is_torch",
        *VariableTracker._nonvar_fields,
    }

    def __init__(self, value: types.ModuleType, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.value = value
        self.is_torch = self.value is torch or self.value.__name__.startswith("torch.")

    def python_type(self) -> type[types.ModuleType]:
        return types.ModuleType

    def as_python_constant(self) -> types.ModuleType:
        return self.value

    def get_real_python_backed_value(self) -> types.ModuleType:
        return self.value

    def __repr__(self) -> str:
        return f"PythonModuleVariable({self.value})"

    def tp_getattro_impl(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> VariableTracker:
        if tx.output.side_effects.has_pending_mutation_of_attr(self, name):
            return tx.output.side_effects.load_attr(self, name)

        if tx.output.side_effects.deleted_globals_by_dict:
            tx.output.check_deleted_global_access(
                self.value.__dict__, None if name == "__dict__" else name
            )

        attr_value = None
        if self.is_torch or name not in self.value.__dict__:
            try:
                attr_value = getattr(self.value, name)
            except AttributeError:
                raise_observed_exception(AttributeError, tx)
        else:
            attr_value = self.value.__dict__[name]

        source = self.source and AttrSource(self.source, name)
        return VariableTracker.build(tx, attr_value, source)

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        return python_constant_repr_impl(self, tx)


class TypingVariable(VariableTracker):
    def __init__(self, value: object, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.value = value

    def mp_subscript_impl(
        self,
        tx: "InstructionTranslatorBase",
        key: VariableTracker,
    ) -> VariableTracker:
        # e.g., List[int] → typing.List[int]
        if not key.is_python_constant():
            unimplemented(
                gb_type="non-constant typing subscript",
                context=f"TypingVariable[{key}]",
                explanation=f"Cannot subscript typing construct {self.value} with a non-constant key.",
                hints=[*graph_break_hints.SUPPORTABLE],
            )
        new_typing = cast(Any, self.value)[key.as_python_constant()]
        return VariableTracker.build(tx, new_typing)

    def tp_richcompare_impl(
        self, tx: "InstructionTranslatorBase", other: "VariableTracker", op: str
    ) -> "VariableTracker":
        if op in ("__eq__", "__ne__"):
            if istype(other, TypingVariable):
                result = self.value == other.value
                if op == "__ne__":
                    result = not result
                return ConstantVariable.create(result)
            return ConstantVariable.create(NotImplemented)
        return ConstantVariable.create(NotImplemented)

    def call_method(
        self,
        tx: "InstructionTranslatorBase",
        name: str,
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        unimplemented(
            gb_type="unsupported method call on `typing` variable",
            context=f"typing variable: {self.value}, method name: {name}, args: {args}, kwargs: {kwargs}",
            explanation=f"`torch.compile` does not support method call `{name}` on `typing` variable f{self.value}.",
            hints=[
                f"Avoid calling the {name} method on {self.value}.",
                *graph_break_hints.SUPPORTABLE,
            ],
        )

    def nb_or_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        # GenericAlias types (e.g. Callable[[int], bool]) support __or__ for
        # type unions (e.g. Callable[[int], bool] | None).
        if not other.is_python_constant():
            return VariableTracker.build(tx, NotImplemented)
        other_val = other.as_python_constant()
        # pyrefly: ignore[bad-argument-count]
        result = type(self.value).__or__(self.value, other_val)
        if result is NotImplemented:
            return VariableTracker.build(tx, NotImplemented)
        return VariableTracker.build(tx, result)

    def tp_getattro_impl(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> VariableTracker:
        from .builder import SourcelessBuilder, VariableBuilder

        if tx.output.side_effects.has_pending_mutation_of_attr(self, name):
            return tx.output.side_effects.load_attr(self, name)

        try:
            value = getattr(self.value, name)
        except AttributeError:
            raise_observed_exception(AttributeError, tx)
        if self.source:
            attr_source = AttrSource(self.source, name)
            return VariableBuilder(tx, attr_source)(value)
        else:
            return SourcelessBuilder.create(tx, value)

    def as_python_constant(self) -> Any:
        return self.value

    def tp_hash_impl(self, tx: "InstructionTranslatorBase") -> tuple[int, bool]:
        return hash(self.value), False

    def get_real_python_backed_value(self) -> Any:
        return self.value

    def reconstruct(self, codegen: "PyCodegen") -> None:
        if isinstance(self.value, typing.TypeVar):
            # A TypeVar built during tracing. Load the trace-time object so it
            # stays identical to the one inside any typing constants built
            # from it (e.g. list[T].__parameters__).
            codegen.append_output(codegen.create_load_const_unchecked(self.value))
            return
        if not isinstance(self.value, types.GenericAlias):
            return super().reconstruct(codegen)
        # We're just trying to load the type here. Reconstructing the type from
        # scratch is tricky - for a type like `typing.List[int]` we'd need to
        # deconstruct the origin and args.  The origin for `List[int]` is `list`
        # and the args is `(int,)`. When we recombine those we get the parts
        # back and need to emit code for:
        #
        #     `typing.List[int]`
        #
        # But it's # worse than that - what if `typing` isn't in the globals (or
        # was loaded like `import typing as _typing ; _typing.List[int]`?) so we
        # really need to do something like:
        #
        #   `sys.modules["typing"].List[int]`
        #
        # Argh - but what if they rewrote the global `int`?  So we have to do:
        #
        #   `sys.modules["typing"].List[sys.modules["builtins"].int]`
        #
        # But where do we get `sys`? What if they never imported it or have
        # something ELSE called `sys`?
        #
        # Let's skip all that noise and just emit it as a simple const.
        #
        codegen.append_output(codegen.create_load_const(self.value))

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        return python_constant_repr_impl(self, tx)


@functools.lru_cache(maxsize=1)
def get_np_to_tnp_map() -> dict[types.BuiltinFunctionType, types.FunctionType]:
    """
    This generates a mapping from numpy modules to their torch._numpy
    modules equivalents.
    """
    from ..utils import NP_TO_TNP_MODULE

    np_fn_to_tnp_fn = {}

    for np_mod, tnp_mod in NP_TO_TNP_MODULE.items():
        for fn_name, tnp_fn in tnp_mod.__dict__.items():
            if callable(tnp_fn):
                # some internal details do leak from tnp
                # which are not part of numpy API.
                if np_fn := getattr(np_mod, fn_name, None):
                    np_fn_to_tnp_fn[np_fn] = tnp_fn

    return np_fn_to_tnp_fn


@functools.lru_cache(maxsize=1)
def get_tnp_to_np_map() -> dict[types.FunctionType, types.BuiltinFunctionType]:
    """
    This is just the reverse mapping of get_np_to_tnp_map() - mapping from
    torch._numpy modules to numpy equivalents.
    """
    m = get_np_to_tnp_map()
    return {v: k for k, v in m.items()}


class NumpyVariable(VariableTracker):
    """
    Wrapper around `numpy.*`. Currently, is able to trace a small subset of numpy functions as well as numpy dtypes.
    """

    constant_fold_functions = (tnp.issubdtype,)

    def __init__(self, value: object, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.value = value

    def get_real_python_backed_value(self) -> Any:
        return self.value

    def tp_richcompare_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        op: str,
    ) -> VariableTracker:
        # NumpyVariable wraps singleton numpy module attrs (dtypes, ufuncs,
        # constants); compare by the backed value for eq/ne, else NotImplemented.
        if op not in ("__eq__", "__ne__") or not hasattr(other, "value"):
            return ConstantVariable.create(NotImplemented)
        result = (
            self.value == other.value if op == "__eq__" else self.value != other.value
        )
        return ConstantVariable.create(result)

    @classmethod
    def can_constant_fold_through(cls, fn: types.FunctionType) -> bool:
        mod = fn.__module__.split(".")
        if len(mod) < 2:
            raise AssertionError(
                f"Expected module path with at least 2 parts, got {mod}"
            )
        if mod[:2] != ["torch", "_numpy"]:
            raise AssertionError(
                f"Expected torch._numpy module, got {'.'.join(mod[:2])}"
            )
        return fn in cls.constant_fold_functions

    @staticmethod
    def produces_constant_collection(fn: types.FunctionType) -> bool:
        mod = fn.__module__.split(".")
        if len(mod) < 2:
            raise AssertionError(
                f"Expected module path with at least 2 parts, got {mod}"
            )
        if mod[:2] != ["torch", "_numpy"]:
            raise AssertionError(
                f"Expected torch._numpy module, got {'.'.join(mod[:2])}"
            )
        return fn in np_constant_collection_functions

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if not config.trace_numpy:
            unimplemented(
                gb_type="attempted to trace numpy function with config.trace_numpy=False",
                context=f"numpy function: {self.value}, args: {args}, kwargs: {kwargs}",
                explanation=f"Attempted to trace numpy function {self.value} "
                "while `torch._dynamo.config.trace_numpy` was set to False.",
                hints=[
                    "Set `torch._dynamo.config.trace_numpy` to True to trace numpy functions.",
                ],
            )

        from ..utils import numpy_to_tensor_wrapper
        from .tensor import NumpyNdarrayVariable

        func = get_np_to_tnp_map().get(cast(BuiltinFunctionType, self.value))
        if func is None:
            unimplemented(
                gb_type="attempted to trace numpy function unsupported by PyTorch",
                context=f"numpy function: {self.value}, args: {args}, kwargs: {kwargs} (corresponding torch function: {func})",
                explanation=f"Can't find numpy numpy function {self.value} in torch._numpy.",
                hints=[
                    *graph_break_hints.SUPPORTABLE,
                ],
            )

        # We are dealing with a function that produces a const collection type (np.dtype, np.iinfo/np.finfo)
        if func is None:
            raise AssertionError(
                f"Could not find torch._numpy equivalent for {self.value}"
            )
        if self.produces_constant_collection(func):
            try:
                return VariableTracker.build(
                    tx,
                    self.as_python_constant()(
                        *[x.as_python_constant() for x in args],
                        **{k: v.as_python_constant() for k, v in kwargs.items()},
                    ),
                )
            except AsPythonConstantNotImplementedError:
                unimplemented(
                    gb_type="numpy function that produces a const collection type encountered non-const arguments",
                    context=f"numpy function: {self.value}, args: {args}, kwargs: {kwargs} (corresponding torch function: {func})",
                    explanation=f"numpy function {self.value} that produces a const collection type "
                    "(e.g. np.dtype, np.iinfo/np.finfo) "
                    "received arguments that are not constant.",
                    hints=[
                        *graph_break_hints.USER_ERROR,
                    ],
                )
        else:
            if (
                func.__module__ == "torch._numpy.random"
                and config.use_numpy_random_stream
            ):
                unimplemented(
                    gb_type="attempted to trace torch._numpy.random function with config.use_numpy_random_stream=True",
                    context=f"numpy function: {self.value}, args: {args}, kwargs: {kwargs} (corresponding torch function: {func})",
                    explanation=f"Attempted to trace {self.value} when `torch._dynamo.config.use_numpy_random_stream` "
                    "is set to True.",
                    hints=[
                        "Set `torch._dynamo.config.use_numpy_random_stream` to False.",
                        f"Avoid calling {self.value}.",
                    ],
                )

            args, kwargs = NumpyNdarrayVariable.patch_args(func.__name__, args, kwargs)

            if self.can_constant_fold_through(func) and (
                check_unspec_or_constant_args(args, kwargs)
            ):
                # constant fold
                return VariableTracker.build(
                    tx,
                    self.as_python_constant()(
                        *[x.as_python_constant() for x in args],
                        **{k: v.as_python_constant() for k, v in kwargs.items()},
                    ),
                )

            # TODO Add all the functions that go from constants to constants to can_constant_fold_through
            proxy = tx.output.create_proxy(
                "call_function",
                numpy_to_tensor_wrapper(func),
                *proxy_args_kwargs(args, kwargs),
            )
            return NumpyNdarrayVariable.create(tx, proxy)

    def call_method(
        self,
        tx: "InstructionTranslatorBase",
        name: str,
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        unimplemented(
            gb_type="attempted to trace numpy.* function as a method",
            context=f"numpy function: {self.value}, args: {args}, kwargs: {kwargs}",
            explanation="Tracing numpy.* functions as methods is not supported.",
            hints=[
                *graph_break_hints.DIFFICULT,
            ],
        )

    def as_python_constant(self) -> BuiltinFunctionType:
        # The declared type is what callers rely on (they call the result), but
        # the builder also routes numpy dtypes and `np._CopyMode` here, so this
        # is a widening the annotation already claimed before `value` was typed.
        return cast(BuiltinFunctionType, self.value)

    def as_proxy(self) -> Any:
        if config.trace_numpy:
            if isinstance(self.value, enum.EnumType):
                # This is mostly for np._CopyMode
                return self.value
            if isinstance(self.value, type):
                # This handles numpy dtype attributes such as np.float32
                # We return a string as we don't want to serialize non-PyTorch objects in the output FX graph
                # In torch/_numpy we normalize strings to their dtypes when the input is a dtype, as NumPy does
                return self.value.__name__

        return super().as_proxy()


# Used to keep track of NULLs pushed on the stack for Python 3.11 function calls
class NullVariable(VariableTracker):  # noqa: RVT001
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

    def __repr__(self) -> str:
        return "NullVariable"

    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen.append_output(create_instruction("PUSH_NULL"))

    def reconstruct_pycode(self, codegen: "PyCodegen") -> str:
        return "None"


class DeletedVariable(VariableTracker):  # noqa: RVT001
    """Marker used to implement delattr()"""


class StringFormatVariable(VariableTracker):
    """
    Represents a call to str.format(), we delay calling format until after the graph.
    """

    _nonvar_fields = {"format_string", *VariableTracker._nonvar_fields}

    def python_type(self) -> type:
        return str

    @classmethod
    def create(
        cls,
        tx: "InstructionTranslatorBase",
        format_string: str,
        sym_args: list[VariableTracker],
        sym_kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if all(
            x.is_python_constant()
            for x in itertools.chain(sym_args, sym_kwargs.values())
        ):
            try:
                result = format_string.format(
                    *[v.as_python_constant() for v in sym_args],
                    **{k: v.as_python_constant() for k, v in sym_kwargs.items()},
                )
            except (ValueError, TypeError, IndexError, KeyError, AttributeError) as e:
                raise_observed_exception(type(e), tx, args=list(e.args))
            return variables.ConstantVariable.create(result)
        return cls(format_string, list(sym_args), dict(sym_kwargs))

    def __init__(
        self,
        format_string: str,
        sym_args: list[VariableTracker],
        sym_kwargs: dict[str, VariableTracker],
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if not isinstance(format_string, str):
            raise AssertionError(
                f"format_string must be a str, got {type(format_string)}"
            )
        self.format_string = format_string
        self.sym_args = sym_args
        self.sym_kwargs = sym_kwargs

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.format_string!r}, {self.sym_args!r}, {self.sym_kwargs!r})"

    @staticmethod
    def _debug_format_arg(arg: VariableTracker) -> object:
        try:
            return arg.as_python_constant()
        except Exception:
            return arg.debug_repr()

    def debug_repr(self) -> str:
        try:
            rendered = self.format_string.format(
                *[self._debug_format_arg(arg) for arg in self.sym_args],
                **{
                    key: self._debug_format_arg(value)
                    for key, value in self.sym_kwargs.items()
                },
            )
        except Exception:
            return repr(self)
        return repr(rendered)

    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen.add_push_null(
            lambda: codegen.extend_output(
                [
                    codegen.create_load_const(self.format_string),
                    codegen.create_load_attr("format"),
                ]
            ),
            call_function_ex=True,
        )
        codegen(variables.TupleVariable(list(self.sym_args)))
        kwargs = {
            variables.ConstantVariable.create(k): v for k, v in self.sym_kwargs.items()
        }
        codegen(variables.ConstDictVariable(kwargs))
        codegen.extend_output(create_call_function_ex(True, False))


if sys.version_info >= (3, 15):

    class SentinelVariable(VariableTracker):
        # Use builtins.sentinel to avoid ruff errors
        _cpython_type = builtins.sentinel

        def __init__(self, value: builtins.sentinel, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self.value = value

        def get_real_python_backed_value(self) -> builtins.sentinel:
            return self.value

        def python_type(self) -> type[builtins.sentinel]:
            return self._cpython_type


class DebuggingVariable(VariableTracker):
    """
    Represents a call to a debugging function like print(), or something
    registered to config.reorderable_logging_functions.
    """

    def __init__(self, value: object, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.value = value

    @classmethod
    def create_reorderable(cls, value: object, source: Source) -> "DebuggingVariable":
        return cls(value, source=source)

    def python_type(self) -> type:
        return type(self.value)

    @staticmethod
    def is_reorderable_logging_function(
        obj: object,
    ) -> TypeGuard[types.FunctionType | types.BuiltinFunctionType]:
        return (
            callable(obj)
            and isinstance(obj, (types.FunctionType, types.BuiltinFunctionType))
            and obj in torch._dynamo.config.reorderable_logging_functions
        )

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if tx.export:
            # For export cases, we can just make debugging functions no-ops
            return ConstantVariable.create(None)

        if not self.can_reorder_logs(args, kwargs):
            unimplemented(
                gb_type="attempted to reorder a debugging function that can't actually be reordered",
                context=f"fn: {self.value}, args: {args}, kwargs: {kwargs}",
                explanation="`torch.compile` can only reorder functions that are called "
                "without keyword arguments and whose arguments are Tensors, constants, "
                "or string formatters.",
                hints=[
                    f"Avoid calling the logging function {self.value} with args that are not supported.",
                ],
            )

        tx.debug_locals.append((self, list(args)))
        return ConstantVariable.create(None)

    def reconstruct(self, codegen: "PyCodegen") -> None:
        if self.source is None:
            raise AssertionError(
                "DebugLocalVariable requires a source for reconstruction"
            )
        return self.source.reconstruct(codegen)

    @staticmethod
    def can_reorder_logs(args: Sequence[Any], kwargs: dict[str, Any]) -> bool:
        """
        Run some additional checks for what sort of function calls can we
        actually reorder.
        """

        # kwargs are dropped by the replay codegen, so refuse rather than lose them
        if kwargs:
            return False

        allowed_input_types = (
            variables.TensorVariable,
            variables.ConstantVariable,
            StringFormatVariable,
        )

        flat_args = pytree.tree_leaves(args)
        for arg in flat_args:
            if not isinstance(arg, allowed_input_types):
                return False

        return True


class IgnoredFunctionVariable(VariableTracker):
    """
    Represents a call to an arbitrary function that should be ignored.
    """

    def __init__(self, value: object, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.value = value

    def python_type(self) -> type:
        return type(self.value)

    def get_real_python_backed_value(self) -> Any:
        return self.value

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        return variables.ConstantVariable.create(None)


class LoggingLoggerVariable(VariableTracker):
    """
    Represents a call to any logging.Logger methods.
    """

    def __init__(self, value: logging.Logger, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.value = value

    def python_type(self) -> type:
        return type(self.value)

    def get_real_python_backed_value(self) -> logging.Logger:
        return self.value

    def call_method(
        self,
        tx: "InstructionTranslatorBase",
        name: str,
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if tx.export:
            # For export cases, we can just make logging functions no-ops.
            return variables.ConstantVariable.create(None)

        method = getattr(self.value, name, None)
        function = getattr(method, "__func__", None)

        # Unified ignore set
        ignore_set = torch._dynamo.config.ignore_logging_functions

        if method in ignore_set or function in ignore_set:
            return variables.ConstantVariable.create(None)

        reorderable = torch._dynamo.config.reorderable_logging_functions
        if self.source and (method in reorderable or function in reorderable):
            fn_var = DebuggingVariable.create_reorderable(
                method, AttrSource(self.source, name)
            )
            return fn_var.call_function(tx, args, kwargs)

        logger_cls = type(self.value)
        logger_cls_name = f"{logger_cls.__module__}.{logger_cls.__qualname__}"
        unimplemented(
            gb_type="logging.Logger method not supported for non-export cases",
            context=f"method: {self.value}.{name}, args: {args}, kwargs: {kwargs}",
            explanation="For non-export cases, logging.Logger methods are only supported if the logger "
            "has a source and the method is registered as reorderable.",
            hints=[
                "If you do not need this logging side effect, add the exact method being called to `torch._dynamo.config.ignore_logging_functions`. Dynamo will skip the call and return `None`.",
                f"For example, for `logger.{name}(...)`, use `torch._dynamo.config.ignore_logging_functions.add(logger.{name})`. If `{name}` is defined on the logger class, add the class method `{logger_cls_name}.{name}` to ignore this method for all instances of that class.",
                f"Dynamo does not trace into logging.Logger method bodies, so only the method you call directly (`{name}`) is checked against the ignore set. Ignoring a method that `{name}` calls internally has no effect.",
                f"If you need the log side effect to run, then you can try one of (1) create the logger outside the compiled region and add the method to `torch._dynamo.config.reorderable_logging_functions` (e.g. `torch._dynamo.config.reorderable_logging_functions.add(logger.{name})`) so that it runs after the compiled region, as long as it is called without kwargs and its arguments are tensors, constants, or string formatters, (2) `torch._higher_order_ops.print(...)`, (3) wrap the logging call in a custom op (marked as mutable), or (4) preserve the logging contents and move the logging call outside the compiled region.",
            ],
        )

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        return python_constant_repr_impl(self, tx)


class ConstantLikeVariable(VariableTracker):
    """self.value is a compile-time constant, but not a literal"""

    try:
        from numpy import (
            dtype as np_dtype,
            floating as np_floating,
            generic as np_generic,
        )
    except ImportError:
        # type: ignore[misc, assignment]
        np_floating = type("invalid_type", (), {})
        # type: ignore[misc, assignment]
        np_dtype = type("invalid_type", (), {})

    def __init__(self, value: object, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.value = value

    @property
    def _error_prefix(self) -> str:
        """Dynamically compute the prefix from the value's type"""
        t = type(self.value)

        # For builtins (int, str, etc.), just return the name
        if t.__module__ == "builtins":
            return t.__qualname__

        return f"{t.__module__}.{t.__qualname__}"

    def as_python_constant(self) -> Any:
        return self.value

    def tp_hash_impl(self, tx: "InstructionTranslatorBase") -> tuple[int, bool]:
        return hash(self.value), False

    def tp_richcompare_impl(
        self, tx: "InstructionTranslatorBase", other: "VariableTracker", op: str
    ) -> "VariableTracker":
        from .object_protocol import python_constant_richcompare_impl

        return python_constant_richcompare_impl(self, tx, other, op)

    def call_method(
        self,
        tx: "InstructionTranslatorBase",
        name: str,
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if isinstance(self.value, re.Pattern) and name in ("sub", "subn"):
            repl = args[0] if args else kwargs.get("repl")
            if repl is not None and not (
                repl.is_python_constant()
                and isinstance(repl.as_python_constant(), (str, bytes))
            ):
                from .. import polyfills

                fn = polyfills.pattern_sub if name == "sub" else polyfills.pattern_subn
                return tx.inline_user_function_return(
                    VariableTracker.build(tx, fn), [self, *args], kwargs
                )

        # pyrefly: ignore [implicit-any]
        cargs, ckwargs = [], {}
        try:
            # we only support constant propagation for methods
            cargs = [x.as_python_constant() for x in args]
            ckwargs = {k: v.as_python_constant() for k, v in kwargs.items()}
        except NotImplementedError:
            unimplemented(
                gb_type="constant-like method call with non-constant args",
                context=f"{self._error_prefix}.{name}(*{args}, **{kwargs})",
                explanation=f"Attempted to call {self._error_prefix}.{name} with non-constant args.",
                hints=[
                    "Ensure that the args to the method call are constant (int, str, etc.).",
                ],
            )

        fn = getattr(self.value, name)
        try:
            result = fn(*cargs, **ckwargs)
        except (TypeError, ValueError) as e:
            raise_observed_exception(
                type(e),
                tx,
                args=list(e.args),
            )

        if variables.ConstantVariable.is_literal(result) or isinstance(
            result, re.Match
        ):
            return VariableTracker.build(tx, result)
        if isinstance(self.value, re.Pattern) and name == "finditer":
            # Matching has no side effects, so the lazy iterator can be
            # materialized at trace time.
            items = [VariableTracker.build(tx, m) for m in result]
            return variables.ListIteratorVariable(
                items, mutation_type=variables.base.ValueMutationNew()
            )

        unimplemented(
            gb_type="constant-like method call with unsupported return type",
            context=f"{self._error_prefix}.{name}(*{args}, **{kwargs}) returned {result}",
            explanation=f"Attempted to call {self._error_prefix}.{name}, got unsupported return value {result}.",
            hints=[
                *graph_break_hints.SUPPORTABLE,
            ],
        )

    def tp_getattro_impl(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> VariableTracker:
        result = getattr(self.value, name)
        if isinstance(result, self.np_floating):
            result = float(result)
        if (
            isinstance(result, self.np_dtype)
            or (isinstance(result, type) and issubclass(result, self.np_generic))
            or variables.ConstantVariable.is_literal(result)
        ):
            return VariableTracker.build(tx, result)
        return GetAttrVariable(self, name, py_type=type(result))

    def call_obj_hasattr(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> ConstantVariable:
        return VariableTracker.build(tx, hasattr(self.value, name))  # type: ignore[return-value]


class NumpyDTypeVariable(ConstantLikeVariable):
    def as_proxy(self) -> str:
        """Similar to how numpy dtype descriptors (e.g. np.float32 ) are handled by NumpyVariable:

        np.dtype() objects are serialized as strings, torch._numpy wrappers will normalize to the torch dtype.
        This also handles unsupported things nicely (i.e. structured arrays and object arrays).
        """
        # All three construction paths produce a real numpy.dtype:
        # NumpyVariable.call_function, builder.py's
        # is_numpy_dtype branch, and ConstantLikeVariable.tp_getattro_impl's
        # isinstance(result, self.np_dtype) branch.
        dtype = cast("np.dtype[Any]", self.value)
        # .type.__name__ / .name drop endianness. Non-native byte order must
        # not be lowered to a native scalar name (silent correctness bug).
        if not dtype.isnative:
            unimplemented(
                gb_type="numpy.dtype with non-native byte order",
                context=f"as_proxy {dtype!r}",
                explanation=(
                    "torch.compile cannot preserve numpy.dtype byte order when "
                    f"lowering {dtype!r} into the FX graph. Using the scalar "
                    "type name would silently change results for endian-sensitive "
                    "ops such as astype/view."
                ),
                hints=[
                    "Use a native-endian dtype inside the compiled region.",
                    "Move the endian-sensitive cast/view outside torch.compile.",
                    *graph_break_hints.SUPPORTABLE,
                ],
            )
        return dtype.type.__name__


np_constant_collection_functions = frozenset((tnp.finfo, tnp.iinfo, tnp.dtype))


class ContextVarVariable(VariableTracker):
    """Wraps a contextvars.ContextVar for Dynamo tracing.

    .get() is resolved at trace time with a guard that re-checks at cache time.
    .set() and .reset() graph-break in Phase 1.
    """

    _nonvar_fields = {
        "cv_obj",
        *VariableTracker._nonvar_fields,
    }

    def __init__(self, cv_obj: contextvars.ContextVar[Any], **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.cv_obj = cv_obj

    def python_type(self) -> type:
        return contextvars.ContextVar

    def get(
        self,
        tx: "InstructionTranslatorBase",
        args: "list[VariableTracker]",
        kwargs: "dict[str, VariableTracker]",
    ) -> "VariableTracker":
        from ..source import ContextVarGetSource
        from ..utils import is_safe_constant
        from .base import NO_SUCH_SUBOBJ

        # METH_FASTCALL only rejects kwargs; CPython still caps get() at 1 arg.
        if len(args) > 1:
            raise_observed_exception(
                TypeError,
                tx,
                args=[f"get expected at most 1 argument, got {len(args)}"],
            )

        default_var = args[0] if args else None
        has_default = default_var is not None
        default_value = None

        if has_default:
            default_value = default_var.get_real_python_backed_value()
            if default_value is NO_SUCH_SUBOBJ or not is_safe_constant(default_value):
                unimplemented(
                    gb_type="ContextVar.get() with non-constant default",
                    context=f"ContextVar('{self.cv_obj.name}').get(...)",
                    explanation=(
                        "ContextVar.get() default argument must be a "
                        "compile-time constant inside torch.compile."
                    ),
                    hints=[*graph_break_hints.SUPPORTABLE],
                )

        value = self._get_value(tx, has_default, default_value)

        if not self.source:
            raise AssertionError("ContextVarVariable requires a source for .get()")
        value_source = ContextVarGetSource(
            base=self.source,
            has_default=has_default,
            default_value=default_value,
        )
        return VariableTracker.build(tx, value, source=value_source)

    def set(
        self,
        tx: "InstructionTranslatorBase",
        args: "list[VariableTracker]",
        kwargs: "dict[str, VariableTracker]",
    ) -> "VariableTracker":
        return self._mutation_unsupported(tx, "set")

    def reset(
        self,
        tx: "InstructionTranslatorBase",
        args: "list[VariableTracker]",
        kwargs: "dict[str, VariableTracker]",
    ) -> "VariableTracker":
        return self._mutation_unsupported(tx, "reset")

    def _mutation_unsupported(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> NoReturn:
        unimplemented(
            gb_type="ContextVar mutation not supported",
            context=f"ContextVar('{self.cv_obj.name}').{name}()",
            explanation=(
                f"ContextVar.{name}() is not yet supported inside "
                f"torch.compile. Move the .{name}() call outside the "
                f"compiled region."
            ),
            hints=[*graph_break_hints.SUPPORTABLE],
        )

    def _get_value(
        self,
        tx: "InstructionTranslatorBase",
        has_default: bool,
        default_value: Any,
    ) -> Any:
        if has_default:
            return self.cv_obj.get(default_value)
        try:
            return self.cv_obj.get()
        except LookupError:
            raise_observed_exception(LookupError, tx, args=[f"{self.cv_obj!r}"])

    tp_methods = {
        "get": Method(get),
        "set": Method(set),
        "reset": Method(reset),
    }
    # contextvars.ContextVar.name is a read-only member.
    tp_members = {
        "name": Member(getset_build(lambda s: s.cv_obj.name), readonly_setter)
    }


class RandomClassVariable(VariableTracker):
    """random.Random"""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

    def python_type(self) -> type:
        return type

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> "RandomVariable":
        if len(args) > 1 or kwargs:
            unimplemented(
                gb_type="random.Random() with improper arguments",
                context=f"args: {args}, kwargs: {kwargs}",
                explanation="random.Random() with > 1 arg or with kwargs is not supported.",
                hints=[
                    *graph_break_hints.USER_ERROR,
                ],
            )
        seed = variables.ConstantVariable.create(None) if len(args) == 0 else args[0]
        return RandomVariable.create_from_seed(seed)

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        return python_constant_repr_impl(self, tx)


class RandomVariable(VariableTracker):
    """random.Random()

    Implemented by wrapping a VariableTracker around a random.Random object.
    The supported methods for the random.Random object cannot be overridden.
    Assumes that random objects behave the same given a set seed or state.
    """

    _cpython_type = random.Random

    _nonvar_fields = {
        "random",
        *VariableTracker._nonvar_fields,
    }

    _supported_fn_names = {
        "random",
        "randint",
        "randrange",
        "uniform",
    }

    def __init__(
        self,
        rand: random.Random | None = None,
        seed: VariableTracker | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if rand is not None:
            if not self.is_supported_random_obj(rand):
                raise AssertionError(
                    "Unsupported random.Random object with overridden methods"
                )
            self.random = random.Random()
            self.random.setstate(rand.getstate())
        else:
            seed = seed.as_python_constant() if seed is not None else None
            self.random = random.Random(seed)

    @classmethod
    def create_from_seed(cls, seed: VariableTracker) -> "RandomVariable":
        return cls(seed=seed, mutation_type=variables.base.ValueMutationNew())

    def python_type(self) -> type[random.Random]:
        return random.Random

    def as_python_constant(self) -> random.Random:
        return self.random

    @staticmethod
    def is_supported_random_obj(val: Random) -> bool:
        if type(val) is not random.Random:
            return False
        for name in itertools.chain(
            RandomVariable._supported_fn_names, ("seed", "getstate", "setstate")
        ):
            if not hasattr(val, name):
                return False
            meth = getattr(val, name)
            if inspect.isbuiltin(meth):
                # e.g. random.Random.random
                if meth != getattr(random.Random, name).__get__(val):
                    return False
            else:
                if getattr(meth, "__func__", None) is not getattr(random.Random, name):
                    return False
        return True

    @staticmethod
    def check_state(state: tuple[int, tuple[int, ...], float | None]) -> None:
        if type(state) is not tuple:
            raise AssertionError(f"state must be a tuple, got {type(state)}")
        if type(state[0]) is not int:
            raise AssertionError(f"state[0] must be an int, got {type(state[0])}")
        if type(state[1]) is not tuple:
            raise AssertionError(f"state[1] must be a tuple, got {type(state[1])}")
        if not all(type(x) is int for x in state[1]):
            raise AssertionError("all elements of state[1] must be int")
        if state[2] is not None and type(state[2]) is not float:
            raise AssertionError(
                f"state[2] must be None or float, got {type(state[2])}"
            )

    @staticmethod
    def wrap_state(state: tuple[int, tuple[int, ...], float | None]) -> TupleVariable:
        RandomVariable.check_state(state)
        return variables.TupleVariable(
            [
                variables.ConstantVariable.create(state[0]),
                variables.TupleVariable(
                    [variables.ConstantVariable.create(x) for x in state[1]]
                ),
                variables.ConstantVariable.create(state[2]),
            ]
        )

    @staticmethod
    def unwrap_state(
        state: VariableTracker,
    ) -> tuple[int, tuple[int, ...], float | None]:
        state_obj = state.as_python_constant()
        RandomVariable.check_state(state_obj)
        return state_obj

    def seed(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        tx.output.side_effects.mutation(self)
        self.random.seed(
            *[x.as_python_constant() for x in args],
            **{key: val.as_python_constant() for key, val in kwargs.items()},
        )
        return variables.ConstantVariable.create(None)

    def getstate(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        return self.wrap_state(self.random.getstate())

    def setstate(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        tx.output.side_effects.mutation(self)
        self.random.setstate(self.unwrap_state(args[0]))
        return variables.ConstantVariable.create(None)

    def shuffle(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        name = "shuffle"
        check_positional(tx, name, len(args), 1, 1)
        no_keywords(tx, name, kwargs)
        seq = args[0].realize()
        tx.output.side_effects.mutation(self)
        # shuffle's permutation depends only on the sequence length and the
        # RNG state, not on the elements, so shuffle a list of indices to
        # both advance the symbolic RNG and obtain the permutation to apply.
        if not hasattr(seq, "items"):
            raise AssertionError("shuffle only supports ListVariable and TupleVariable")
        perm = list(range(len(seq.items)))
        self.random.shuffle(perm)
        tx.output.side_effects.mutation(seq)
        seq.items[:] = [seq.items[i] for i in perm]
        return variables.ConstantVariable.create(None)

    def sample(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        name = "sample"
        check_positional(tx, name, len(args), 2, 2)
        no_keywords(tx, name, kwargs)
        elems = unpack_iterable(tx, args[0])
        k = args[1].as_python_constant()
        if not isinstance(k, int) or k < 0 or k > len(elems):
            raise_value_error(
                tx,
                "Sample larger than population or is negative",
            )
        tx.output.side_effects.mutation(self)
        # Like shuffle, sample's selected positions depend only on the
        # population length and RNG state, so sample over an index range to
        # advance the symbolic RNG and pick the population elements to keep.
        indices = self.random.sample(range(len(elems)), k)
        return variables.ListVariable(
            [elems[i] for i in indices],
            mutation_type=variables.base.ValueMutationNew(),
        )

    def _call_random(self, tx, name, args, kwargs):
        side_effects = tx.output.side_effects
        if self.source is not None and not side_effects.is_modified(self):
            # A draw alone advances the runtime object without scheduling a
            # setstate write-back. Later seed/setstate/shuffle/sample calls can
            # still mark it modified and write back the trace-time state;
            # unseeded state operations retain their existing limitations.
            side_effects.check_allowed_side_effect(self)
            # The incoming state is unknown at trace time, so replay the draw
            # on the runtime object using the shadow only for an example value.
            replay = RandomCallOnSource(self.source, name)
            return call_random_fn(tx, getattr(self.random, name), args, kwargs, replay)
        side_effects.mutation(self)
        state = self.random.getstate()

        def call_random_meth(*args: Any, **kwargs: Any) -> Any:
            r = random.Random()
            r.setstate(state)
            return getattr(r, name)(*args, **kwargs)

        # self.random state not actually updated by call_random_meth, so update here
        # by calling the method
        getattr(self.random, name)(
            *[x.as_python_constant() for x in args],
            **{k: v.as_python_constant() for k, v in kwargs.items()},
        )

        return call_random_fn(tx, call_random_meth, args, kwargs)

    def _random(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        return self._call_random(tx, "random", args, kwargs)

    def _randint(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        return self._call_random(tx, "randint", args, kwargs)

    def _randrange(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        return self._call_random(tx, "randrange", args, kwargs)

    def _uniform(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        return self._call_random(tx, "uniform", args, kwargs)

    tp_methods = {
        "seed": Method(seed),
        "getstate": Method(getstate),
        "setstate": Method(setstate),
        "shuffle": Method(shuffle),
        "sample": Method(sample),
        "random": Method(_random),
        "randint": Method(_randint),
        "randrange": Method(_randrange),
        "uniform": Method(_uniform),
    }

    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen.add_push_null(
            lambda: codegen.extend_output(
                [
                    codegen.create_load_python_module(random),
                    codegen.create_load_attr("Random"),
                ]
            )
        )
        codegen.call_function(0, False)
        # NOTE using add_push_null may result in NULL being duplicated
        # so defer the push_null to call_function
        codegen.dup_top()
        codegen.load_attr("setstate")
        codegen(self.wrap_state(self.random.getstate()))
        codegen.call_function(1, True)
        codegen.pop_top()


class WeakRefVariable(VariableTracker):
    @staticmethod
    def create(
        referent_vt: VariableTracker, callback_vt: VariableTracker, **options: Any
    ) -> "WeakRefVariable":
        return WeakRefVariable(referent_vt, callback_vt, **options)

    def python_type(self) -> type:
        return weakref.ref

    @staticmethod
    # pyrefly: ignore [bad-override, bad-param-name-override]
    def build(
        tx: "InstructionTranslatorBase",
        weakref_value: weakref.ReferenceType[Any],
        source: Source | None,
        **options: Any,
    ) -> "WeakRefVariable":
        if source is None:
            raise AssertionError("WeakRefVariable.build requires a source")
        callback = weakref_value.__callback__
        callback_source = source and AttrSource(source, "__callback__")
        callback_vt = VariableTracker.build(tx, callback, callback_source)
        referent = weakref_value()
        source = source and WeakRefCallSource(source)
        referent_vt = VariableTracker.build(tx, referent, source)
        options["source"] = source
        return WeakRefVariable.create(referent_vt, callback_vt, **options)

    def __init__(
        self, referent_vt: VariableTracker, callback_vt: VariableTracker, **options: Any
    ) -> None:
        super().__init__(**options)
        self.referent_vt = referent_vt
        self.callback_vt = callback_vt

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        return self.referent_vt

    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen.add_push_null(lambda: codegen.load_import_from("weakref", "ref"))
        codegen(self.referent_vt)
        codegen(self.callback_vt)
        codegen.extend_output(create_call_function(2, False))

    def tp_hash_impl(self, tx: "InstructionTranslatorBase") -> tuple[int, bool]:
        # CPython weakref_hash: hash(referent)
        # https://github.com/python/cpython/blob/e76aa128fe/Objects/weakrefobject.c#L186
        from .object_protocol import generic_hash_impl

        return generic_hash_impl(tx, self.referent_vt)

    def tp_richcompare_impl(
        self, tx: "InstructionTranslatorBase", other: "VariableTracker", op: str
    ) -> "VariableTracker":
        from .object_protocol import generic_richcompare

        # Weak references only support equality, not ordering. Two weak references
        # are equal if the underlying objects are equal. If the underlying object has
        # gone away, they are equal if they are identical.
        if op not in ("__eq__", "__ne__") or not isinstance(other, WeakRefVariable):
            return ConstantVariable.create(NotImplemented)
        return generic_richcompare(tx, self.referent_vt, other.referent_vt, op)
