"""SuperVariable: a super() object, which resolves attributes along the MRO after its type argument."""

import builtins
import types
from typing import Any, TYPE_CHECKING

import torch

from .. import graph_break_hints, trace_rules, variables
from ..bytecode_transformation import create_call_function
from ..create_parameter_op import do_not_convert_to_tracable_parameter
from ..exc import raise_observed_exception, raise_type_error, unimplemented
from ..guards import GuardBuilder, install_guard
from ..mutation_guard import unpatched_nn_module_init
from ..source import (
    AttrSource,
    GenericAttrSource,
    GetItemSource,
    TypeMROSource,
    TypeSource,
)
from ..utils import no_keywords
from .base import NO_SUCH_SUBOBJ, VariableTracker
from .misc import GetAttrVariable
from .object_protocol import guard_mro_absent, mro_lookup, python_constant_repr_impl
from .user_defined import (
    is_standard_delattr,
    is_standard_setattr,
    UserDefinedObjectVariable,
)


if TYPE_CHECKING:
    from torch._dynamo.codegen import PyCodegen
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase
    from torch._guards import Source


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
        return SuperVariable(typevar, objvar)

    def python_type(self) -> type:
        return builtins.super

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
            resolved_getattr = search_mro[index].__dict__.get(name, NO_SUCH_SUBOBJ)
            if resolved_getattr is not NO_SUCH_SUBOBJ:
                # Equivalent of something like type(L['self']).__mro__[1].attr_name
                if type_to_use_source:
                    source = AttrSource(
                        GetItemSource(TypeMROSource(type_to_use_source), index),
                        name,
                    )
                return resolved_getattr, source

        if mro_lookup(super, name) is NO_SUCH_SUBOBJ:
            # super_getattro falls back to PyObject_GenericGetAttr on the super
            # object, which has no such attribute either.
            if type_to_use_source:
                stop = len(search_mro)
                guard_mro_absent(
                    tx, type_to_use, type_to_use_source, name, stop, start_index
                )
            msg = f"'super' object has no attribute '{name}'"
            kwargs = {"name": variables.ConstantVariable.create(name)}
            raise_observed_exception(AttributeError, tx, args=[msg], kwargs=kwargs)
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
            return GetAttrVariable(self, name, py_type=type(value))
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
            return self._init_nn_module(tx, self.objvar, name, args, kwargs, source)
        elif (
            self.objvar.source
            and hasattr(inner_fn, "__name__")
            and inner_fn.__name__ == "__new__"
            and variables.UserDefinedClassVariable.is_supported_new_method(inner_fn)
        ):
            return self._call_new(tx, inner_fn, source, args, kwargs)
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
            return self._call_classmethod(
                tx, self.objvar, inner_fn, source, args, kwargs
            )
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
        elif is_standard_delattr(inner_fn) and isinstance(
            self.objvar, UserDefinedObjectVariable
        ):
            from .object_protocol import object_generic_setattr

            no_keywords(tx, "wrapper __delattr__", kwargs)
            return object_generic_setattr(tx, self.objvar, args[0], None)
        elif isinstance(self.objvar, variables.UserDefinedClassVariable) and (
            inner_fn == type.__setattr__.__get__(self.objvar.value)
            or inner_fn == type.__delattr__.__get__(self.objvar.value)
        ):
            # super().__setattr__ from a metaclass __setattr__: type_setattro.
            no_keywords(tx, f"wrapper {name}", kwargs)
            value = args[1] if name == "__setattr__" else None
            return self.objvar.type_setattro(tx, args[0], value)
        elif inner_fn is object.__delattr__:
            return self._call_object_delattr(tx, self.objvar, name, args)
        elif (
            isinstance(self.objvar, variables.UserDefinedObjectVariable)
            and self.objvar._base_methods is not None
            and inner_fn in self.objvar._base_methods
        ):
            return self.objvar.call_base_method(tx, name, args, kwargs)
        elif inner_fn is object.__getattribute__:
            return self._call_object_getattribute(tx, self.objvar, args)
        elif inner_fn is torch._C._disabled_torch_function_impl:
            return self._call_disabled_torch_function_impl(tx, args)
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

    def _init_nn_module(
        self,
        tx: "InstructionTranslatorBase",
        objvar: VariableTracker,
        name: str,
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
        source: AttrSource | None,
    ) -> VariableTracker:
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
                return fn_vt.call_function(tx, [objvar] + args, kwargs)
        else:
            unimplemented(
                gb_type="Unsupported super().__init__() call",
                context=f"call_method {self} {name} {args} {kwargs}",
                explanation="Dynamo encountered a super().__init__() call "
                f"on {objvar} that resolved to a `torch.nn.Module.__init__()` "
                "call that we cannot trace.",
                hints=[*graph_break_hints.DIFFICULT],
            )

    def _call_new(
        self,
        tx: "InstructionTranslatorBase",
        inner_fn: Any,
        source: AttrSource | None,
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        user_cls = inner_fn.__self__
        if hasattr(user_cls, "__module__") and user_cls.__module__ == "builtins":
            user_cls_vt: VariableTracker = VariableTracker.build(tx, user_cls)
        else:
            if source is None:
                raise AssertionError("source must not be None for user-defined class")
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

    def _call_classmethod(
        self,
        tx: "InstructionTranslatorBase",
        objvar: VariableTracker,
        inner_fn: Any,
        source: AttrSource | None,
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if isinstance(objvar, variables.UserDefinedClassVariable):
            # super().classmethod is called from a classmethod itself. So,
            # super was converted to super(__class__, cls) in bytecode and
            # therefore we have to propagate the cls.
            cls_variable = objvar
        else:
            # current function is an instance method, therefore super was
            # converted to super(__class__, self). We have to find
            # type(self) to bind the cls to the parent classmethod.
            # Note that it can't be the self.typevar because __class__ is
            # the class where the method is defined, which could be
            # different from type(self) with polymorphism.
            cls_source = None
            if objvar.source:
                cls_source = TypeSource(objvar.source)
            cls_variable = VariableTracker.build(
                tx,
                objvar.value_type,  # type: ignore[attr-defined]
                cls_source,
            )
        fn_source = source and AttrSource(source, "__func__")
        fn_vt = VariableTracker.build(
            tx, inner_fn.__func__, source=fn_source, realize=True
        )
        return fn_vt.call_function(tx, [cls_variable, *args], kwargs)

    def _call_object_delattr(
        self,
        tx: "InstructionTranslatorBase",
        objvar: VariableTracker,
        name: str,
        args: list[VariableTracker],
    ) -> VariableTracker:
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
        if not tx.output.side_effects.is_attribute_mutation(objvar):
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
        tx.output.side_effects.store_attr(objvar, attr, variables.DeletedVariable())
        return variables.ConstantVariable.create(None)

    def _call_object_getattribute(
        self,
        tx: "InstructionTranslatorBase",
        objvar: VariableTracker,
        args: list[VariableTracker],
    ) -> VariableTracker:
        attr_name = args[0].value  # type: ignore[attr-defined]
        # object.__getattribute__ IS PyObject_GenericGetAttr.  Delegate
        # to the shared implementation so that __dict__, __class__,
        # polyfilled C descriptors, etc. are all handled consistently.
        if isinstance(objvar, UserDefinedObjectVariable):
            return objvar.generic_getattr(tx, attr_name)

        attr_value = None
        try:
            attr_value = object.__getattribute__(
                objvar.value,  # pyrefly: ignore[missing-attribute]
                attr_name,
            )
        except AttributeError:
            raise_observed_exception(AttributeError, tx)

        attr_source = None
        if objvar.source is not None:
            attr_source = GenericAttrSource(objvar.source, attr_name)
        return VariableTracker.build(tx, attr_value, attr_source)

    def _call_disabled_torch_function_impl(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
    ) -> VariableTracker:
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
            tx.symbolic_torch_function_state.torch_function_subclass_enabled = tx_old

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        return python_constant_repr_impl(self, tx)
