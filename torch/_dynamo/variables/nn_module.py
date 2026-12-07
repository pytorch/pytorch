"""
This module implements variable tracking for PyTorch nn.Module instances during Dynamo tracing.

It provides specialized handling for different types of nn.Module instances through several key classes:

- NNModuleVariable: Handles instance-specific module tracing, specializing on module id() and placing
  parameters directly on the torch.fx.GraphModule. This creates one graph per module instance.

- UnspecializedNNModuleVariable: Provides class-level module tracing, treating nn.Modules like other
  user-defined objects and passing parameters as inputs to the FX graph. This creates one graph per
  module class.

- UnspecializedBuiltinNNModuleVariable: Specifically handles built-in PyTorch modules (e.g. nn.Linear)
  with appropriate optimizations.

- FSDPManagedNNModuleVariable: Special handling for FSDP-wrapped modules with modified guarding behavior
  and parameter handling.

The module integrates with Dynamo's broader tracing functionality to handle module method calls,
parameter access, hooks, and other nn.Module behaviors while maintaining proper scoping and guarding
of module state.
"""

import collections
import functools
import inspect
import itertools
import re
import types
from collections.abc import Iterable
from contextlib import contextmanager, nullcontext
from typing import Any, NoReturn, TYPE_CHECKING

import torch.nn
from torch._guards import Source

from .. import graph_break_hints, trace_rules, variables
from ..exc import (
    handle_observed_exception,
    ObservedAttributeError,
    raise_observed_exception,
    raise_type_error,
    unimplemented,
    UnspecializeRestartAnalysis,
    Unsupported,
)
from ..guards import (
    GuardBuilder,
    install_guard,
    install_not_in_instance_dict_guard,
    make_dupe_guard,
)
from ..mutation_guard import GenerationTracker
from ..source import (
    AttrSource,
    ConstDictKeySource,
    ConstDictValueSource,
    DictGetItemSource,
    FSDPNNModuleSource,
    GetItemSource,
    NNModuleSource,
    TypeSource,
    UnspecializedNNModuleSource,
)
from ..utils import (
    forward_hook_attrs,
    get_custom_getattr,
    get_fake_value,
    is_lazy_module,
    is_namedtuple,
    is_safe_constant,
    istensor,
    istype,
    module_hook_attrs,
    nnmodule_has_hooks,
    object_has_getattribute,
    proxy_args_kwargs,
    raise_args_mismatch,
    set_example_value,
    unpatched_nn_module_call,
    unpatched_nn_module_call_impl,
)
from . import base, dicts, user_defined
from .base import Method, NO_SUCH_SUBOBJ, typestr, ValueMutationNew, VariableTracker
from .functions import invoke_and_store_as_constant
from .hashable import HashableTracker
from .lazy import LazyVariableTracker
from .object_protocol import (
    generic_getitem,
    mro_attr_source,
    mro_lookup,
    pysequence_contains,
)
from .user_defined import can_guard_class_function_code, UserDefinedObjectVariable


if TYPE_CHECKING:
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase


class _HookDictVariable(
    user_defined.UserDefinedDictVariable, dicts.NNModuleHooksDictVariable
):
    """Defer hook ID specialization while preserving subclass protocols."""


class _OrderedHookDictVariable(
    user_defined.UserDefinedOrderedDictVariable,
    dicts.NNModuleHooksOrderedDictVariable,
):
    """Preserve linked iteration order for hook dictionary subclasses."""


def _build_hooks_dict(
    hooks: dict[Any, Any],
    items: dict[HashableTracker, VariableTracker],
    source: Source | None,
    *,
    lazy_ids: bool,
    flags: bool,
) -> "variables.ConstDictVariable":
    cls: type[dict[Any, Any]] = type(hooks)
    if cls is not dict and cls is not collections.OrderedDict:
        ordered = issubclass(cls, collections.OrderedDict)
        kind = _OrderedHookDictVariable if ordered else _HookDictVariable
        return kind(hooks, items=items, source=source)
    if lazy_ids:
        if cls is collections.OrderedDict:
            if flags:
                return variables.NNModuleHookFlagsOrderedDictVariable(
                    items, source=source
                )  # noqa: RVT001
            return variables.NNModuleHooksOrderedDictVariable(items, source=source)  # noqa: RVT001
        if flags:
            return variables.NNModuleHookFlagsDictVariable(items, source=source)  # noqa: RVT001
        return variables.NNModuleHooksDictVariable(items, source=source)  # noqa: RVT001
    if cls is collections.OrderedDict:
        return variables.OrderedDictVariable(items, source=source)
    return variables.ConstDictVariable(items, source=source)


def _track_hooks_dict(
    tx: "InstructionTranslatorBase", hooks: dict[Any, Any], vt: VariableTracker
) -> VariableTracker:
    track = tx.output.side_effects.track_mutable
    if isinstance(vt, UserDefinedObjectVariable):
        return track(hooks, vt, base.ValueAndAttributeMutationExisting)
    return track(hooks, vt)


def initialize_lazy_module(
    tx: "InstructionTranslatorBase",
    mod: torch.nn.Module,
    args: list[VariableTracker],
    kwargs: dict[str, VariableTracker],
) -> None:
    """
    Fairly coupled helper used by NNModuleVariable and UnspecializedNNModuleVariable.

    Used to cause lazy module to be initialized (and delete its init hook) before tracing. Especially
    useful now that 'allowed' modules graph-break on hooks, calling this first ensures there is no hook
    by the time we trace __call__ and thus no graph-break for lazy allowed modules.
    """
    if inspect.getattr_static(mod, "_initialize_hook", None) is not None:

        def convert_to_fake(x: Any) -> Any:
            if is_namedtuple(x):
                return type(x)(*(convert_to_fake(elem) for elem in x))
            elif isinstance(x, dict):
                return {k: convert_to_fake(v) for k, v in x.items()}  # type: ignore[misc]
            elif isinstance(x, (list, tuple, set)):
                return type(x)(convert_to_fake(elem) for elem in x)
            elif isinstance(x, torch.fx.Proxy):
                fake = get_fake_value(x.node, tx)
                if isinstance(fake, torch.Tensor) and any(
                    isinstance(s, torch.SymInt) for s in fake.shape
                ):
                    # _infer_parameters runs real ops on the module, so
                    # symbolic shapes must be concretized to their hints.
                    shape = [
                        s.node.hint if isinstance(s, torch.SymInt) else s
                        for s in fake.shape
                    ]
                    if not all(isinstance(s, int) for s in shape):
                        raise AssertionError(
                            f"expected all shape entries to be int, got {shape}"
                        )
                    return torch.empty(  # pyrefly: ignore[no-matching-overload]
                        shape, dtype=fake.dtype, device=fake.device
                    )
                return fake
            else:
                return x

        proxy_args, proxy_kwargs = proxy_args_kwargs(args, kwargs)
        fake_args = [convert_to_fake(arg) for arg in proxy_args]
        fake_kwargs = {k: convert_to_fake(v) for k, v in proxy_kwargs.items()}
        try:
            mod._infer_parameters(mod, fake_args, fake_kwargs)  # type: ignore[operator]
        except AttributeError:
            # Re-raise with the original error message from the AttributeError
            raise_observed_exception(
                AttributeError,
                tx,
                args=["AttributeError during lazy module initialization"],
            )


@contextmanager
def record_nn_module_stack(
    module_key: str,
    source: Source,
    tx: "InstructionTranslatorBase",
    mod: torch.nn.Module,
) -> Any:
    fully_qualified_name = source.name
    # Remove redundant namings
    fully_qualified_name = re.sub(
        r"\._(?:modules|parameters|buffers)\[(['\"])([^'\"\]]+)\1\]",
        r".\2",
        fully_qualified_name,
    )
    num_calls = tx.num_calls.get(fully_qualified_name, 0)
    module_key = f"{module_key}@{num_calls}" if num_calls > 0 else module_key
    try:
        tx.nn_module_stack[module_key] = (fully_qualified_name, mod.__class__)
        tx.num_calls[fully_qualified_name] = num_calls + 1
        yield
    finally:
        del tx.nn_module_stack[module_key]


def guard_to_detect_forward_monkeypatching(
    source: Source | None, mod: torch.nn.Module
) -> None:
    # Users sometimes patch the forward method of a nn module instance to
    # perform optimizations like quantization. Though this is not a good
    # software practice, python allows this and Dynamo needs to detect
    # this patching.
    #
    # One way to do this is to add an ID_MATCH guard on every function
    # getting inlined (https://github.com/pytorch/pytorch/pull/124975). But
    # this increased guard overhead by around 20%.
    #
    # To keep the guard overhead down, we just guard on the `forward` being
    # not present in the mod __dict__. The common case of patching forward
    # method adds `forward` in the instance __dict__, whereas the unpatched
    # `forward` sits in the type(mod).__dict__. Patching the class's forward is
    # caught only for UnspecializedNNModuleVariable, by its call_function's code
    # guard on the type(mod).__dict__ source. The specialized NNModuleVariable
    # path does not guard the class's forward (known gap).
    if source:
        if "forward" in mod.__dict__ and callable(mod.__dict__["forward"]):
            # Monkeypatched forward method, guard on call-relevant structure.
            fwd = mod.__dict__["forward"]
            forward_source = AttrSource(source, "forward")
            if type(fwd) is types.MethodType:
                forward_source = AttrSource(forward_source, "__func__")
                install_guard(forward_source.make_guard(GuardBuilder.CLOSURE_MATCH))
            elif isinstance(fwd, functools.partial):
                guard_to_detect_forward_partial_monkeypatching(
                    source, mod, forward_source, fwd
                )
            else:
                install_guard(forward_source.make_guard(GuardBuilder.CLOSURE_MATCH))
        else:
            # Common case - check that the forward key is absent in mod __dict__
            install_guard(
                source.make_guard(
                    functools.partial(
                        GuardBuilder.NOT_PRESENT_IN_GENERIC_DICT, attr="forward"
                    )
                )
            )


def guard_to_detect_forward_partial_monkeypatching(
    module_source: Source,
    mod: torch.nn.Module,
    partial_source: Source,
    partial_obj: functools.partial[Any],
) -> None:
    install_guard(partial_source.make_guard(GuardBuilder.TYPE_MATCH))

    func_source = AttrSource(partial_source, "func")
    if isinstance(partial_obj.func, functools.partial):
        guard_to_detect_forward_partial_monkeypatching(
            module_source, mod, func_source, partial_obj.func
        )
    else:
        install_guard(func_source.make_guard(GuardBuilder.CLOSURE_MATCH))

    args_source = AttrSource(partial_source, "args")
    install_guard(args_source.make_guard(GuardBuilder.SEQUENCE_LENGTH))
    for i, arg in enumerate(partial_obj.args):
        guard_to_detect_forward_partial_value(
            module_source, mod, GetItemSource(args_source, i), arg
        )

    keywords_source = AttrSource(partial_source, "keywords")
    if partial_obj.keywords is None:
        install_guard(keywords_source.make_guard(GuardBuilder.NONE_MATCH))
        return

    install_guard(keywords_source.make_guard(GuardBuilder.DICT_KEYS_MATCH))
    for key, value in partial_obj.keywords.items():
        guard_to_detect_forward_partial_value(
            module_source, mod, DictGetItemSource(keywords_source, key), value
        )


def guard_to_detect_forward_partial_value(
    module_source: Source,
    mod: torch.nn.Module,
    value_source: Source,
    value: Any,
) -> None:
    if value is mod:
        dupe_guard = make_dupe_guard(value_source, module_source)
        install_guard(value_source.make_guard(dupe_guard or GuardBuilder.ID_MATCH))
    elif isinstance(value, functools.partial):
        guard_to_detect_forward_partial_monkeypatching(
            module_source, mod, value_source, value
        )
    elif type(value) is types.FunctionType:
        install_guard(value_source.make_guard(GuardBuilder.CLOSURE_MATCH))
    elif is_safe_constant(value):
        install_guard(value_source.make_guard(GuardBuilder.CONSTANT_MATCH))
    else:
        install_guard(
            value_source.make_guard(GuardBuilder.ID_MATCH),
            recompile_hint=(
                "This module's forward was replaced with a functools.partial, and "
                "Dynamo checks that each object bound into it is the same object as "
                "during compilation. A new partial that binds a different object, "
                "even an equal one, recompiles. Reuse the same bound object to "
                "avoid this."
            ),
        )


def module_property_getattr(
    tx: "InstructionTranslatorBase",
    module: VariableTracker,
    cls_source: Source | None,
    name: str,
    prop: property,
) -> VariableTracker | None:
    # A property's AttributeError skips the instance dictionary and invokes __getattr__.
    cls = module.python_type()

    def member(key: str, value: object) -> VariableTracker:
        source = cls_source and mro_attr_source(
            tx, cls, cls_source, key, raw_metadata=True
        )
        return VariableTracker.build(tx, value, source, realize=True)

    getter = member(name, prop).tp_getattro_impl(tx, "fget").realize()
    if not getter.is_constant_none():
        try:
            return getter.call_function(tx, [module], {})
        except ObservedAttributeError:
            handle_observed_exception(tx)
    cls_vt = VariableTracker.build(tx, cls, cls_source, realize=True)
    if isinstance(cls_vt, variables.UserDefinedClassVariable) and (
        owner := cls_vt.pending_setattr_owner(tx, "__getattr__")
    ):
        fallback = tx.output.side_effects.load_attr(owner, "__getattr__")
    else:
        hook = mro_lookup(cls, "__getattr__")
        fallback = member("__getattr__", hook)
        if hook is torch.nn.Module.__getattr__ and isinstance(module, NNModuleVariable):
            return None  # Keep registered tensors on the specialized module.
    if hasattr(fallback.python_type(), "__get__"):
        fallback = fallback.tp_descr_get_impl(tx, module, cls_vt)
    return fallback.call_function(tx, [VariableTracker.build(tx, name)], {})


class NNModuleVariable(VariableTracker):
    _nonvar_fields = {
        "module_type",
        "module_key",
        "value",
        "nn_module_stack_source",
        *VariableTracker._nonvar_fields,
    }

    def __init__(
        self, module_type: type, module_key: str, value: torch.nn.Module, **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)
        self.module_type = module_type
        self.module_key = module_key
        self.value = value
        # pyrefly: ignore[bad-override]
        # NOTE: Don't remove this; better than adding suppressions
        # everywhere else with asserts
        self.source: Source = self.source
        self.nn_module_stack_source = self.source

    def get_nn_module_stack_source(self) -> Source:
        res = self.nn_module_stack_source or self.source
        if not res:
            raise AssertionError("nn_module_stack_source must not be None")
        return res

    def set_nn_module_stack_source(self, source: Source) -> None:
        self.nn_module_stack_source = source

    def python_type(self) -> type:
        return self.module_type

    def get_id(self, tx: "InstructionTranslatorBase") -> int | None:
        return id(tx.output.get_submodule(self.module_key))

    def get_real_python_backed_value(self) -> object:
        return self.value

    def nb_bool_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        """nb_bool for nn.Module.

        nn.Module itself has no __bool__ or __len__, so bare modules are always
        truthy.  Subclasses like ModuleList/ModuleDict define __len__, so
        bool(module) calls PyObject_IsTrue which falls through nb_bool (NULL)
        to sq_length/mp_length.  We evaluate on the real module to capture this.
        """
        from .constant import ConstantVariable

        mod = tx.output.get_submodule(self.module_key)
        return ConstantVariable.create(bool(mod))

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        mod = tx.output.get_submodule(self.module_key)
        return VariableTracker.build(tx, repr(mod))

    def _wrap_submodule(
        self,
        tx: "InstructionTranslatorBase",
        source: Source,
        submod: torch.nn.Module,
        *key_extra: Any,
        **options: Any,
    ) -> None:
        return

    def unpack_var_sequence(
        self, tx: "InstructionTranslatorBase"
    ) -> list[VariableTracker]:
        # implement list/iter/tuple/etc calls
        base = tx.output.get_submodule(self.module_key)
        result: list[VariableTracker] = []
        if isinstance(base, torch.nn.ModuleDict):
            for name, submod in base.items():
                name_var = VariableTracker.build(tx, name)
                tx.output.register_attr_or_module(
                    submod,
                    self.module_key,
                    name,
                    source=NNModuleSource(GetItemSource(self.source, name)),  # type: ignore[arg-type]
                )
                result.append(name_var)
            return result

        if not isinstance(
            base, (torch.nn.ModuleList, torch.nn.ParameterList, torch.nn.Sequential)
        ):
            raise AssertionError(
                f"Expected ModuleList, ParameterList, or Sequential, got {typestr(base)}"
            )
        for idx, submod in enumerate(base):
            result.append(
                tx.output.register_attr_or_module(
                    submod,
                    self.module_key,
                    idx,
                    source=NNModuleSource(GetItemSource(self.source, idx)),
                )
            )
        return result

    def is_training(self, tx: "InstructionTranslatorBase") -> bool:
        mod = tx.output.get_submodule(self.module_key)
        return getattr(mod, "training", False)

    def convert_to_unspecialized(self, tx: "InstructionTranslatorBase") -> NoReturn:
        """Restart analysis treating this module as an UnspecializedNNModuleVariable"""
        mod = tx.output.get_submodule(self.module_key)
        GenerationTracker.tag(mod)

        # Mark the class dynamic unless its module initialization
        if tx.f_code.co_name != "__init__":
            GenerationTracker.mark_class_dynamic(type(mod))
        raise UnspecializeRestartAnalysis

    def tp_setattro_impl(
        self,
        tx: "InstructionTranslatorBase",
        name: VariableTracker,
        value: VariableTracker | None,
    ) -> VariableTracker:
        # A specialized module's attributes are read straight off the real
        # module (see tp_getattro_impl), so a pending side-effect store would
        # never be seen by later reads in this frame. Restart as unspecialized
        # instead, which tracks mutations through the side-effects table.
        if not tx.output.is_root_tracer():
            unimplemented(
                gb_type="nn.Module mutation in HigherOrderOp",
                context=f"nn.Module: {self}",
                explanation="Inplace modifying nn.Module params/buffers inside HigherOrderOps is not allowed.",
                hints=[
                    "Remove the mutation or move it outside of the HigherOrderOp.",
                    *graph_break_hints.FUNDAMENTAL,
                ],
            )
        if name.is_python_constant() and isinstance(value, variables.TensorVariable):
            assigning_fake_val = get_fake_value(value.as_proxy().node, tx)
            try:
                getattr_var = self.tp_getattro_impl(tx, name.as_python_constant())
            except (AttributeError, ObservedAttributeError):
                getattr_var = None
            if getattr_var is not None and getattr_var.is_tensor():
                existing_fake_attr = get_fake_value(getattr_var.as_proxy().node, tx)
                # Same tensor identity and the default __setattr__: a no-op.
                mod_setattr = inspect.getattr_static(self.module_type, "__setattr__")
                if (
                    existing_fake_attr is assigning_fake_val
                    and mod_setattr is torch.nn.Module.__setattr__
                ):
                    return variables.ConstantVariable.create(None)
        self.convert_to_unspecialized(tx)

    def _custom_getattr_fallback(
        self,
        base: torch.nn.Module,
        tx: "InstructionTranslatorBase",
        name: str,
        obj_source: Source,
    ) -> VariableTracker | None:
        """Check for a __getattr__ and handle it specially if it is implemented"""
        from .builder import VariableBuilder

        if object_has_getattribute(base):
            getattribute_fn = inspect.getattr_static(type(base), "__getattribute__")
            new_source = (
                AttrSource(obj_source, "__getattribute__") if obj_source else None
            )
            try:
                return variables.UserMethodVariable(
                    # Keep this off VariableTracker.build. The builder installs
                    # a guard on the accessor eagerly, which made the module's
                    # guard manager tag-unsafe
                    # (test/dynamo/test_guard_manager.py,
                    # test_nn_module_tag_overridden_getattr_safe).
                    # Constructing directly records the source and leaves the
                    # guard to whoever consumes it.
                    VariableBuilder.create_internal_user_function(
                        getattribute_fn,
                        source=new_source and AttrSource(new_source, "__func__"),
                    ),
                    self,
                    source=new_source,
                ).call_function(tx, [variables.ConstantVariable.create(name)], {})
            except ObservedAttributeError:
                handle_observed_exception(tx)
            except Unsupported as exc:
                unimplemented(
                    gb_type="Custom __getattribute__ in nn.Module attribute access",
                    context=f"tp_getattro_impl {self} {name}",
                    explanation="Dynamo could not trace through the custom "
                    "`__getattribute__` method on this `nn.Module`.",
                    hints=[
                        "Simplify your `__getattribute__` implementation, "
                        "or replace it with a targeted `@property`.",
                        *graph_break_hints.SUPPORTABLE,
                    ],
                    from_exc=exc,
                )

        effects = tx.output.side_effects
        if any(
            "__getattr__" in changes
            for changes in effects.store_attr_mutations.values()
        ):
            cls = VariableTracker.build(
                tx, type(base), TypeSource(obj_source), realize=True
            )
            if isinstance(cls, variables.UserDefinedClassVariable) and (
                owner := cls.pending_setattr_owner(tx, "__getattr__")
            ):
                fallback = effects.load_attr(owner, "__getattr__")
                if hasattr(fallback.python_type(), "__get__"):
                    fallback = fallback.tp_descr_get_impl(tx, self, cls)
                return fallback.call_function(tx, [VariableTracker.build(tx, name)], {})

        getattr_fn = get_custom_getattr(base, ignore_nn_module_getattr=True)
        if getattr_fn is None:
            return None

        if not isinstance(getattr_fn, types.FunctionType):
            unimplemented(
                gb_type="torch.nn.Module with a non-function custom __getattr__",
                context=f"tp_getattro_impl {self} {name}",
                explanation=(
                    "Dynamo detected a nn.Module object with a custom "
                    "`__getattr__` method, but this method is not a standard "
                    "Python function (e.g., it might be implemented in C/C++). "
                    "Dynamo cannot currently trace into such non-standard "
                    "`__getattr__` methods."
                ),
                hints=[
                    "Avoid using objects with non-standard __getattr__ methods "
                    "within the compiled region. If possible, implement "
                    "__getattr__ as a standard Python function.",
                    *graph_break_hints.SUPPORTABLE,
                ],
            )

        source = AttrSource(obj_source, "__getattr__")

        return variables.UserMethodVariable(
            # See the note in _custom_getattr_fallback above: off the builder
            # so the accessor guard is not installed eagerly.
            VariableBuilder.create_internal_user_function(
                getattr_fn, source=AttrSource(source, "__func__")
            ),
            self,
            source=source,
        ).call_function(tx, [VariableTracker.build(tx, name)], {})

    def tp_getattro_impl(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> VariableTracker:
        from .builder import VariableBuilder

        source: Source | None = self.source and AttrSource(self.source, name)

        base = tx.output.get_submodule(self.module_key)
        # NB: We look up attributes in __dict__ directly, bypassing any custom
        # __getattribute__. Custom __getattribute__ is only traced through as a
        # fallback (via _custom_getattr_fallback) for attributes not found here.
        base_dict = object.__getattribute__(base, "__dict__")
        object_member = True

        if not self.source:
            unimplemented(
                gb_type="getattr with no source",
                context=f"tp_getattro_impl {self} {name}",
                explanation="Dynamo does not know how to access an attribute "
                "on an `nn.Module` instance that lacks a source. This is "
                "usually an internal error in Dynamo.",
                hints=[*graph_break_hints.DYNAMO_BUG],
            )

        if name == "__dict__":
            return self.get_dict_vt(tx)

        out = None
        subobj = dict.get(base_dict, name, NO_SUCH_SUBOBJ)
        cls, cls_source = type(base), TypeSource(self.source)
        class_attr = mro_lookup(cls, name)
        if istype(class_attr, property):
            out = module_property_getattr(tx, self, cls_source, name, class_attr)
            if out is not None:
                return out
            subobj = NO_SUCH_SUBOBJ
        elif subobj is NO_SUCH_SUBOBJ and class_attr is not NO_SUCH_SUBOBJ:
            subobj = class_attr
            object_member = False
        else:
            # A new property would take precedence over the instance dict or registry.
            attr_source = mro_attr_source(tx, cls, cls_source, name, raw_metadata=True)
            if attr_source is not None:
                install_guard(attr_source.make_guard(GuardBuilder.TYPE_MATCH))
        if subobj is NO_SUCH_SUBOBJ:
            # Module.__getattr__ implements registry lookup. An override can return
            # a different value even for a registered parameter, buffer, or module.
            if not istype(class_attr, property):
                result = self._custom_getattr_fallback(
                    base=base, tx=tx, name=name, obj_source=self.source
                )
                if result is not None:
                    install_not_in_instance_dict_guard(self.source, name)
                    return result
            for field in ("_parameters", "_buffers", "_modules"):
                if field not in base_dict:
                    continue
                registry = base_dict[field]
                registry_source = AttrSource(self.source, field)
                effects = tx.output.side_effects
                if not istype(registry, (dict, collections.OrderedDict)) or (
                    registry in effects and effects.is_modified(effects[registry])
                ):
                    # Keep stored tensors on the module while tracing the registry's lookup.
                    specialized_source = NNModuleSource(registry_source)
                    mapping = VariableBuilder(tx, specialized_source)(registry)
                    key = VariableTracker.build(tx, name)
                    if pysequence_contains(tx, mapping, key).as_python_constant():
                        out = generic_getitem(tx, mapping, key)
                        break
                    continue
                present = name in registry
                guard = (
                    GuardBuilder.DICT_CONTAINS
                    if present
                    else GuardBuilder.DICT_NOT_CONTAINS
                )
                install_guard(
                    registry_source.make_guard(GuardBuilder.TYPE_MATCH),
                    registry_source.make_guard(functools.partial(guard, key=name)),
                )
                if present:
                    subobj = registry[name]
                    if istype(class_attr, property):
                        source = DictGetItemSource(registry_source, name)
                    break
            else:
                # if we can't find a __getattr__, we can't parse this, raise attribute error
                raise_observed_exception(
                    AttributeError,
                    tx,
                    args=[f"'{type(base).__name__}' object has no attribute '{name}'"],
                )

        if object_member and not dict.__contains__(base_dict, name):
            # A registered entry is only visible while the instance dict lacks it.
            install_not_in_instance_dict_guard(self.source, name)

        if name == "forward":
            guard_to_detect_forward_monkeypatching(self.source, base)

        if object_member:
            if out is None:
                out = VariableTracker.build(tx, subobj, NNModuleSource(source))  # type: ignore[arg-type]

            if isinstance(out, (NNModuleVariable, UnspecializedNNModuleVariable)):
                # nn_module_stack source is BC surface area. Ensure that
                # mod._modules["linear"] is reflected as mod.linear for
                # nn_module_stack.
                out.set_nn_module_stack_source(
                    AttrSource(self.get_nn_module_stack_source(), name)
                )
            return out

        else:
            if istype(subobj, classmethod):
                return variables.UserMethodVariable(
                    VariableBuilder.create_internal_user_function(
                        subobj.__func__,
                        source=source and AttrSource(source, "__func__"),
                    ),
                    VariableTracker.build(tx, type(base)),
                    source=source,
                )
            elif istype(subobj, staticmethod):
                # Preserve eager fallback for non-Python staticmethod callables.
                return VariableBuilder.create_internal_user_function(
                    subobj.__get__(base), source=source
                )
            elif istype(subobj, types.FunctionType):
                if inspect.getattr_static(subobj, "_torchdynamo_inline", False):
                    func_source = source and AttrSource(source, "__func__")
                    fn_vt = VariableBuilder.create_internal_wrapper_user_function(
                        subobj, "_torchdynamo_inline", source=func_source
                    )
                    return variables.WrapperUserMethodVariable.create(
                        fn_vt, self, source=source
                    )
                return variables.UserMethodVariable(
                    VariableBuilder.create_internal_user_function(
                        subobj, source=source and AttrSource(source, "__func__")
                    ),
                    self,
                    source=source,
                )
            elif is_safe_constant(subobj) or istensor(subobj):
                # Support possibly common cases of class members
                return VariableTracker.build(tx, subobj, NNModuleSource(source))  # type: ignore[arg-type]
            else:
                unimplemented(
                    gb_type="Unsupported nn.Module attribute type",
                    context=f"nn.Module subclass: {typestr(base)}, name: {name}, attribute type: {typestr(subobj)}",
                    explanation=f"Dynamo does not support tracing nn.Module attributes of type `{typestr(subobj)}`",
                    hints=[
                        f"Refactor your code so that `{name}` (type `{typestr(subobj)}`) is not an attribute of `{typestr(base)}`",
                        "Currently supported attribute types are methods, classmethods, staticmethods, "
                        "properties, constants, and tensors.",
                        *graph_break_hints.SUPPORTABLE,
                    ],
                )

        return super().tp_getattro_impl(tx, name)

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        from .builder import VariableBuilder

        mod = tx.output.get_submodule(self.module_key)

        with record_nn_module_stack(
            self.module_key, self.get_nn_module_stack_source(), tx, mod
        ):
            is_lazy = is_lazy_module(mod)
            if (
                isinstance(mod, torch.nn.Sequential)
                and mod.__class__.forward is torch.nn.Sequential.forward
            ):
                if nnmodule_has_hooks(mod):
                    # We do not want to unroll sequential if it has hooks, since evaporating it
                    # will cause hooks to not fire!
                    # This terminates and restarts the tracing process
                    self.convert_to_unspecialized(tx)

                # Unroll sequential
                if is_lazy:
                    raise AssertionError(
                        "Expected lazy sequential isn't a valid combination?"
                    )
                if kwargs:
                    raise_args_mismatch(
                        tx,
                        "torch.nn.Module.Sequential",
                        "0 kwargs",
                        f"{len(kwargs)} kwargs",
                    )
                (arg,) = args
                # TODO: Use named_children when it supports remove_duplicate=False.
                for child_name, submod in mod._modules.items():
                    tx.call_function(
                        tx.output.register_attr_or_module(
                            submod,
                            self.module_key,
                            child_name,
                            source=NNModuleSource(AttrSource(self.source, child_name)),  # type: ignore[arg-type]
                        ),
                        [arg],
                        {},
                    )
                    arg = tx.pop()
                return arg

            if is_lazy:
                # The module type will change after it is called
                if mod.cls_to_become is not None:
                    self.module_type = mod.cls_to_become  # type: ignore[assignment]

                # The pre-hook runs to initialize the module shapes, then deletes itself.  After this,
                # the module is more or less not lazy and can be treated as a normal module regardless of
                # is_allowed or other variations.
                initialize_lazy_module(tx, mod, args, kwargs)

            # If we are tracing the higher order op, we want Dynamo to step
            # inside the module call so that Dynamo can see the underlying
            # parameters and buffers and raise them as inputs to the graph.
            #
            # NB: torch.nn.utils.parametrize changes the class type of a
            # parametrized module such that its __module__ points to
            # "torch.nn.utils.parametrize".
            if (
                tx.output.is_root_tracer()
                and mod.__module__.startswith(("torch.nn.", "torch.ao."))
                and mod.__module__ != "torch.nn.utils.parametrize"
            ):
                if nnmodule_has_hooks(
                    mod, check_forward_hooks=True, check_backward_hooks=True
                ):
                    # End of fn, this bubbles up and restarts tracing.
                    self.convert_to_unspecialized(tx)

                from .builder import wrap_fx_proxy

                return wrap_fx_proxy(
                    tx=tx,
                    proxy=tx.output.create_proxy(
                        "call_module",
                        self.module_key,
                        *proxy_args_kwargs(args, kwargs),
                    ),
                )
            else:
                if isinstance(mod, torch.fx.GraphModule):
                    # TODO: do we want to support __call__ for GM's?
                    # If so at least some changes are needed, we don't allow inlining
                    # the call_wrapped currently, and maybe other issues too
                    fn = mod.forward
                    fn_source = AttrSource(self.source, "forward")
                else:
                    fn = mod._call_impl
                    fn_source = AttrSource(self.source, "_call_impl")
                if istype(fn, types.MethodType):
                    fn = fn.__func__
                    fn_source = AttrSource(fn_source, "__func__")
                    args = [self] + list(args)
                else:
                    if not istype(fn, types.FunctionType):
                        raise AssertionError(f"Expected FunctionType, got {type(fn)}")
                return tx.inline_user_function_return(
                    VariableBuilder.create_internal_user_function(fn, source=fn_source),
                    args,
                    kwargs,
                    allow_nested_graph_breaks=True,
                )

    def mp_subscript_impl(
        self,
        tx: "InstructionTranslatorBase",
        key: "VariableTracker",
    ) -> "VariableTracker":
        # nn.Module containers (ModuleList/Dict/Sequential/ParameterDict/ParameterList)
        # These are Python-level __getitem__, not CPython C slots.
        from .builder import VariableBuilder
        from .lists import SliceVariable
        from .tensor import SymNodeVariable

        module = tx.output.get_submodule(self.module_key)

        builtin_supported = (
            torch.nn.ModuleDict.__getitem__,
            torch.nn.ModuleList.__getitem__,
            torch.nn.ParameterDict.__getitem__,
            torch.nn.ParameterList.__getitem__,
            torch.nn.Sequential.__getitem__,
        )
        # pyrefly: ignore[missing-attribute]
        if type(module).__getitem__ not in builtin_supported:
            if not (
                key.is_python_constant()
                and isinstance(key.as_python_constant(), (str, int))
            ):
                unimplemented(
                    gb_type="Invalid or non-const argument in nn.Module __getitem__",
                    context=f"mp_subscript_impl: {self} {key}",
                    explanation="Dynamo does not support calling "
                    f"method `__getitem__` of ``nn.Module`` {module} with a non-constant or non-(str, int) key.",
                    hints=["Use constant arguments of type str or int for __getitem__"],
                )
            fn = module.__getitem__.__func__  # pyrefly: ignore[missing-attribute]

            if not isinstance(fn, types.FunctionType):
                raise AssertionError(f"Expected FunctionType, got {type(fn)}")

            src = AttrSource(AttrSource(self.source, "__getitem__"), "__func__")  # type: ignore[arg-type]
            return tx.inline_user_function_return(
                VariableBuilder.create_internal_user_function(fn, source=src),
                [self, key],
                {},
                allow_nested_graph_breaks=True,
            )

        if isinstance(key, SliceVariable):
            # TODO(anijain2305,export-team) - Remove this if condition when inlining of inbuilt nn modules is
            # enabled for export.
            if tx.output.export:
                result = []
                keys = list(range(len(module)))[key.as_python_constant()]  # type: ignore[arg-type]
                for idx, submod in enumerate(module[key.as_python_constant()]):  # type: ignore[arg-type]
                    k = keys[idx]
                    src = NNModuleSource(GetItemSource(self.source, k))
                    result.append(
                        tx.output.register_attr_or_module(
                            submod,
                            k,
                            source=src,
                        )
                    )

                new_module = module[key.as_python_constant()]  # type: ignore[index]
                new_module_variable = tx.output.register_attr_or_module(
                    new_module,
                    f"{self}.__getitem__(slice)",
                    source=NNModuleSource(
                        GetItemSource(self.source, key.as_python_constant())
                    ),
                )
                return new_module_variable
            else:
                # slice on nn module results in a creation of new module instance, so we need to make it sourceless.
                # Convert to unspecialized so that UnspecializedNNModule variable can take care of it.
                self.convert_to_unspecialized(tx)

        key_value = 0
        if isinstance(key, SymNodeVariable):
            key_value = key.evaluate_expr(tx.output)
        elif key.is_python_constant():
            key_value = key.as_python_constant()
        else:
            unimplemented(
                gb_type="Unsupported key type for nn.Module.__getitem__",
                context=f"mp_subscript_impl: {self} {key}",
                explanation="Dynamo does not support getitem on "
                "`nn.Module` with non-constant key.",
                hints=[],
            )

        submod = module[key_value]  # type: ignore[index]
        return tx.output.register_attr_or_module(
            submod,
            self.module_key,
            key_value,
            source=NNModuleSource(GetItemSource(self.source, key_value)),
        )

    def tp_iter_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        from . import ListIteratorVariable

        return ListIteratorVariable(
            self.unpack_var_sequence(tx), mutation_type=ValueMutationNew()
        )

    @staticmethod
    def _gen_source(source: Source, name: str) -> Source:
        name_split = name.split(".")
        if name_split[0] == "":
            return source
        while len(name_split) > 0:
            x = name_split.pop(0)
            source = AttrSource(source, x)
        return source

    def _generic_call_method_helper(
        self, tx: "InstructionTranslatorBase", name: str, args: Any, kwargs: Any
    ) -> VariableTracker:
        # Put a `call_method` node in the FX graph, with the nn.Module as the
        # first arg.
        module = tx.output.get_submodule(self.module_key)
        mod_proxy = tx.output.create_proxy("get_attr", self.module_key, (), {})
        set_example_value(mod_proxy.node, module)
        proxy_args, proxy_kwargs = proxy_args_kwargs(args, kwargs)
        from .builder import wrap_fx_proxy

        return wrap_fx_proxy(
            tx=tx,
            proxy=tx.output.create_proxy(
                "call_method", name, args=(mod_proxy, *proxy_args), kwargs=proxy_kwargs
            ),
        )

    def _assert_all_args_kwargs_const(
        self, tx: "InstructionTranslatorBase", name: str, args: Any, kwargs: Any
    ) -> None:
        if not all(
            x.is_python_constant() for x in itertools.chain(args, kwargs.values())
        ):
            module = tx.output.get_submodule(self.module_key)
            unimplemented(
                gb_type="non-const argument in nn.Module method",
                context=f"call_method: {self} {name} {args} {kwargs}",
                explanation="Dynamo does not support calling "
                f"method `{name}` of ``nn.Module`` {module} with non-constant arguments.",
                hints=[],
            )

    def _get_kwargs(
        self,
        tx: "InstructionTranslatorBase",
        name: str,
        args: Any,
        kwargs: Any,
        *names: str,
    ) -> dict[str, Any]:
        self._assert_all_args_kwargs_const(tx, name, args, kwargs)
        module = tx.output.get_submodule(self.module_key)
        fn = getattr(module, name)
        bound_args = inspect.signature(fn).bind(
            *([x.as_python_constant() for x in args]),
            **{k: v.as_python_constant() for k, v in kwargs.items()},
        )
        bound_args.apply_defaults()
        bound_args = bound_args.arguments
        return {k: bound_args[k] for k in names}

    def _wrap_values(
        self, tx: "InstructionTranslatorBase", items: Iterable[tuple[Any, Any]]
    ) -> "variables.ListIteratorVariable":
        result: list[VariableTracker] = []
        for name, submod in items:
            result.append(
                tx.output.register_attr_or_module(
                    submod,
                    self.module_key,
                    name,
                    source=NNModuleSource(self._gen_source(self.source, name)),
                )
            )
        return variables.ListIteratorVariable(result, mutation_type=ValueMutationNew())

    def _named_embed(
        self, tx: "InstructionTranslatorBase", name: str, obj: Any
    ) -> "variables.TupleVariable":
        return variables.TupleVariable(
            [
                VariableTracker.build(tx, name),
                tx.output.register_attr_or_module(
                    obj,
                    self.module_key,
                    name,
                    source=NNModuleSource(self._gen_source(self.source, name)),
                ),
            ]
        )

    def _call_impl(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # Example: `self.layer.__call__(x)`. Dynamo inlines `__call__`,
        # including hooks.
        return self.call_function(tx, args, kwargs)

    def forward(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # Example: `self.layer.forward(x)`. Dynamo puts a `call_method` node in
        # the FX graph and does not trigger hooks.
        module = tx.output.get_submodule(self.module_key)
        with record_nn_module_stack(
            self.module_key, self.get_nn_module_stack_source(), tx, module
        ):
            return self._generic_call_method_helper(tx, "forward", args, kwargs)

    def _get_item_by_idx(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        module = tx.output.get_submodule(self.module_key)
        if not args[1].is_python_constant():
            raise_type_error(
                tx,
                f"``nn.Module`` {module}'s call method _get_item_by_idx requires a constant index argument",
            )
        if not isinstance(args[0], variables.TupleVariable):
            raise_type_error(
                tx,
                f"``nn.Module`` {module}'s call method _get_item_by_idx requires a tuple as first argument",
            )
        mod_var = args[0].items[args[1].as_python_constant()]
        if isinstance(mod_var, UnspecializedNNModuleVariable):
            return mod_var
        key = mod_var.module_key
        submod = tx.output.get_submodule(key)
        return tx.output.register_attr_or_module(
            submod, key, key, source=NNModuleSource(GetItemSource(self.source, key))
        )

    def named_children(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        module = tx.output.get_submodule(self.module_key)
        tx.output.guard_on_key_order.add(AttrSource(self.source, "_modules"))
        if args or kwargs:
            raise_args_mismatch(
                tx,
                "named_children",
                "0 args and 0 kwargs",
                f"{len(args)} args and {len(kwargs)} kwargs",
            )
        result: list[VariableTracker] = []
        for n, submod in module.named_children():
            result.append(self._named_embed(tx, n, submod))
        return variables.ListIteratorVariable(result, mutation_type=ValueMutationNew())

    def named_parameters(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        module = tx.output.get_submodule(self.module_key)
        tx.output.guard_on_key_order.add(AttrSource(self.source, "_parameters"))
        kw = self._get_kwargs(tx, "named_parameters", args, kwargs, "prefix", "recurse")
        result: list[VariableTracker] = []
        for n, param in module.named_parameters(**kw):
            result.append(self._named_embed(tx, n, param))
        return variables.ListIteratorVariable(result, mutation_type=ValueMutationNew())

    def named_buffers(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        module = tx.output.get_submodule(self.module_key)
        tx.output.guard_on_key_order.add(AttrSource(self.source, "_buffers"))
        kw = self._get_kwargs(
            tx, "named_buffers", args, kwargs, "prefix", "recurse", "remove_duplicate"
        )
        result: list[VariableTracker] = []
        for n, buffer in module.named_buffers(**kw):
            result.append(self._named_embed(tx, n, buffer))
        return variables.ListIteratorVariable(result, mutation_type=ValueMutationNew())

    def named_modules(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        module = tx.output.get_submodule(self.module_key)
        tx.output.guard_on_key_order.add(AttrSource(self.source, "_modules"))
        kw = self._get_kwargs(
            tx, "named_modules", args, kwargs, "memo", "prefix", "remove_duplicate"
        )
        result: list[VariableTracker] = []
        for n, submod in module.named_modules(**kw):
            result.append(self._named_embed(tx, n, submod))
        return variables.ListIteratorVariable(result, mutation_type=ValueMutationNew())

    def children(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        module = tx.output.get_submodule(self.module_key)
        tx.output.guard_on_key_order.add(AttrSource(self.source, "_modules"))
        if args or kwargs:
            raise_args_mismatch(
                tx,
                "children",
                "0 args and 0 kwargs",
                f"{len(args)} args and {len(kwargs)} kwargs",
            )
        return self._wrap_values(tx, module.named_children())

    def modules(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        module = tx.output.get_submodule(self.module_key)
        tx.output.guard_on_key_order.add(AttrSource(self.source, "_modules"))
        return self._wrap_values(tx, module.named_modules())

    def parameters(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        module = tx.output.get_submodule(self.module_key)
        tx.output.guard_on_key_order.add(AttrSource(self.source, "_parameters"))
        kw = self._get_kwargs(tx, "parameters", args, kwargs, "recurse")
        return self._wrap_values(tx, module.named_parameters(**kw))

    def buffers(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        module = tx.output.get_submodule(self.module_key)
        tx.output.guard_on_key_order.add(AttrSource(self.source, "_buffers"))
        kw = self._get_kwargs(tx, "buffers", args, kwargs, "recurse")
        return self._wrap_values(tx, module.named_buffers(**kw))

    def keys(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        module = tx.output.get_submodule(self.module_key)
        if args or kwargs:
            raise_args_mismatch(
                tx,
                "keys",
                "0 args and 0 kwargs",
                f"{len(args)} args and {len(kwargs)} kwargs",
            )
        result: list[VariableTracker] = []
        # pyrefly: ignore[not-iterable]
        for tmp in module:
            result.append(VariableTracker.build(tx, tmp))
        return variables.ListIteratorVariable(result, mutation_type=ValueMutationNew())

    def values(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        module = tx.output.get_submodule(self.module_key)
        if args or kwargs:
            raise_args_mismatch(
                tx,
                "values",
                "0 args and 0 kwargs",
                f"{len(args)} args and {len(kwargs)} kwargs",
            )
        return self._wrap_values(tx, module.items())  # type: ignore[operator]

    def items(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        module = tx.output.get_submodule(self.module_key)
        if args or kwargs:
            raise_args_mismatch(
                tx,
                "items",
                "0 args and 0 kwargs",
                f"{len(args)} args and {len(kwargs)} kwargs",
            )
        result: list[VariableTracker] = []
        for n, submod in module.items():  # type: ignore[operator]
            result.append(self._named_embed(tx, n, submod))
        return variables.ListIteratorVariable(result, mutation_type=ValueMutationNew())

    def _inline_nn_method(
        self,
        tx: "InstructionTranslatorBase",
        name: str,
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        from .builder import VariableBuilder

        module = tx.output.get_submodule(self.module_key)
        fn = getattr(module, name).__func__
        fn_source = AttrSource(AttrSource(self.source, name), "__func__")  # type: ignore[arg-type]
        return tx.inline_user_function_return(
            VariableBuilder.create_internal_user_function(fn, source=fn_source),
            [self] + list(args),
            kwargs,
        )

    def _check_input_dim(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        from .constant import ConstantVariable

        module = tx.output.get_submodule(self.module_key)
        check = getattr(type(module), "_check_input_dim", None)
        if check is None:
            return None
        try:
            filename = inspect.getfile(check)
        except TypeError:
            return None
        if not trace_rules.is_torch_inline_allowed(filename):
            return None
        return ConstantVariable.create(True)

    def _module_contains(
        self, tx: "InstructionTranslatorBase", item: VariableTracker
    ) -> VariableTracker | None:
        module = tx.output.get_submodule(self.module_key)
        if not isinstance(module, (torch.nn.ModuleDict, torch.nn.ParameterDict)):
            return None
        if not item.is_python_constant():
            return None
        return VariableTracker.build(tx, item.as_python_constant() in module)

    def sq_contains_impl(
        self, tx: "InstructionTranslatorBase", item: VariableTracker
    ) -> VariableTracker:
        result = self._module_contains(tx, item)
        if result is not None:
            return result
        return super().sq_contains_impl(tx, item)

    def _get_abs_string_index(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        return self._inline_nn_method(tx, "_get_abs_string_index", args, kwargs)

    def _conv_forward(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        module = tx.output.get_submodule(self.module_key)
        if not isinstance(module, torch.nn.modules.conv._ConvNd):
            return None
        return self._inline_nn_method(tx, "_conv_forward", args, kwargs)

    def _output_padding(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        module = tx.output.get_submodule(self.module_key)
        if not isinstance(module, torch.nn.modules.conv._ConvTransposeNd):
            return None
        return self._inline_nn_method(tx, "_output_padding", args, kwargs)

    tp_methods = {
        "_call_impl": Method(_call_impl),
        "_wrapped_call_impl": Method(_call_impl),
        "forward": Method(forward),
        "_get_item_by_idx": Method(_get_item_by_idx),
        "named_children": Method(named_children),
        "named_parameters": Method(named_parameters),
        "named_buffers": Method(named_buffers),
        "named_modules": Method(named_modules),
        "children": Method(children),
        "modules": Method(modules),
        "parameters": Method(parameters),
        "buffers": Method(buffers),
        "keys": Method(keys),
        "values": Method(values),
        "items": Method(items),
        "_check_input_dim": Method(_check_input_dim),
        "_get_abs_string_index": Method(_get_abs_string_index),
        "_conv_forward": Method(_conv_forward),
        "_output_padding": Method(_output_padding),
    }

    def call_method(
        self,
        tx: "InstructionTranslatorBase",
        name: str,
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
        constant: bool = False,
    ) -> VariableTracker:
        module = tx.output.get_submodule(self.module_key)

        # `constant=` is a Dynamo-internal extra arg from UserMethodVariable,
        # not a Python method. Base call_method cannot take it.
        if constant:
            fn = getattr(module, name)
            const_name = f"{module.__class__.__name__}_{name}_result"
            return invoke_and_store_as_constant(tx, fn, const_name, args, kwargs)

        # Loose heuristic for remaining class methods with all-tensor args.
        # Skip tp_methods and slot names so they reach base call_method.
        # Empty-args calls (e.g. __iter__) would otherwise match
        # `all(x.is_tensor() for x in ())`.
        if (
            name not in self.tp_methods
            and self.lookup_slotdefs(name) is None
            and name in module.__class__.__dict__
            and callable(module.__class__.__dict__[name])
            and all(x.is_tensor() for x in itertools.chain(args, kwargs.values()))
        ):
            return self._generic_call_method_helper(tx, name, args, kwargs)
        return super().call_method(tx, name, list(args), kwargs)

    def sq_length_impl(self, tx: "InstructionTranslatorBase") -> "VariableTracker":
        """Sequence length for container modules (e.g., nn.Sequential)."""
        module = tx.output.get_submodule(self.module_key)
        return VariableTracker.build(tx, len(module))  # type: ignore[arg-type]


class UnspecializedNNModuleVariable(UserDefinedObjectVariable):
    _nonvar_fields = {
        "value_type",
        "is_state_mutated",
        "nn_module_stack_source",
        *UserDefinedObjectVariable._nonvar_fields,
    }

    """
    The above class will specialize on the id() of a module and place
    parameters on the torch.fx.GraphModule.  Giving one graph per
    module instance.  This version treats nn.Modules() like other user
    defined objects and will pass parameters into the FX graph as inputs.
    Giving one graph per module class.
    """

    def __init__(self, value: torch.nn.Module, **kwargs: Any) -> None:
        if "value_type" in kwargs:
            lazy_value_to_become = getattr(kwargs["value_type"], "cls_to_become", None)
            if type(value) is lazy_value_to_become:
                # We may have cloned a variabletracker for a LazyModule earlier (e.g. tracking side-effects)
                # and then later we called and mutated the LazyModule into a MaterializedModule.
                # We do not do the mutation upon first seeing a LazyModule since we preserve eager semantics to only
                # mutate upon first call, but this requires we update multiple copies of the VariableTracker post-mutation.
                kwargs["value_type"] = type(value)

        super().__init__(value=value, **kwargs)
        self.is_state_mutated = False
        # nn_module_stack_source is used to ensure BC for nn_module_stack.
        # Downstream users prefer mod.linear instead of mod._modules['linear']
        # as the module stack. When Dynamo inlines the __getattr__ method, we
        # cannot use self.source for nn_module_stack because it will be similar
        # to mod._modules['linear']. In these cases, we set the
        # nn_module_stack_source appropriately to resemble mod.linear.
        self.nn_module_stack_source = self.source

    def _wrap_source(self, attr_source: Source) -> Source:
        # the vt is already wrapped with UnspecializedNNModuleSource
        return attr_source

    def get_nn_module_stack_source(self) -> Source:
        res = self.nn_module_stack_source or self.source
        if not res:
            raise AssertionError("nn_module_stack_source must not be None")
        return res

    def set_nn_module_stack_source(self, source: Source) -> None:
        self.nn_module_stack_source = source

    @staticmethod
    @functools.cache
    def _nn_module_method_ids() -> set[int]:
        # Allow __setattr__ to fall through to base class handler
        supported = {
            torch.nn.Module.__setattr__,
            torch.nn.Module.__init__,
            torch.nn.Module.__delattr__,
        }
        return {
            id(x.__code__)
            for x in torch.nn.Module.__dict__.values()
            if hasattr(x, "__code__") and x not in supported
        }

    def unpack_var_sequence(
        self, tx: "InstructionTranslatorBase"
    ) -> list[VariableTracker]:
        try:
            fn = inspect.getattr_static(self.value_type, "__iter__")
        except AttributeError as e:
            raise NotImplementedError from e

        if fn in (
            torch.nn.ModuleList.__iter__,
            torch.nn.ParameterList.__iter__,
            torch.nn.Sequential.__iter__,
        ):
            # The program can mutate the nn module object but the saved `value`
            # will not reflect the mutations. So, trace through the `__iter__`
            # function to reflect any tracked mutations.
            return tx.inline_user_function_return(
                VariableTracker.build(tx, fn),
                [
                    self,
                ],
                {},
            ).unpack_var_sequence(tx)

        return super().unpack_var_sequence(tx)

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        from .builder import VariableBuilder

        mod = self.value
        # see comment on lazy module handling in NNModuleVariable.call_function for context
        if is_lazy_module(mod):  # type: ignore[arg-type]
            if mod.cls_to_become is not None:  # type: ignore[attr-defined]
                self.value_type = mod.cls_to_become  # type: ignore[attr-defined,assignment]
            initialize_lazy_module(tx, mod, args, kwargs)  # type: ignore[arg-type]

        if not isinstance(mod, torch.fx.GraphModule):
            name = "__call__"
            fn = getattr(self.value_type, name)
        else:
            name = "_call_impl"
            fn = getattr(self.value_type, name)

        # Check if we can short circuit nn.Module._call_impl to the forward
        # method.  NB - This is done to reduce the compile time of Dynamo.
        if (
            istype(mod.__call__, types.MethodType)  # type: ignore[operator]
            and istype(mod._call_impl, types.MethodType)  # type: ignore[attr-defined]
            and mod.__call__.__func__ is unpatched_nn_module_call  # type: ignore[operator]
            and mod._call_impl.__func__ is unpatched_nn_module_call_impl  # type: ignore[attr-defined]
            # Consult pending STORE_ATTR side effects too. During tracing the
            # patched forward may not be visible in mod.__dict__ yet.
            and not self.has_key_in_generic_dict(tx, "forward")
        ):
            forward_method = inspect.getattr_static(mod, "forward")
            if isinstance(forward_method, types.FunctionType):
                globals_vt = tx.nn_modules_globals_vt

                def _may_have_hooks(obj: VariableTracker, attr: str) -> bool:
                    vt = (
                        self.tp_getattro_impl(tx, attr, _track_empty_hooks=False)
                        if obj is self
                        else obj.tp_getattro_impl(tx, attr)
                    )
                    vt = vt.realize() if hasattr(vt, "realize") else vt
                    if isinstance(vt, variables.ConstDictVariable) and not isinstance(
                        vt, UserDefinedObjectVariable
                    ):
                        return bool(vt.len())
                    # Only _call_impl should invoke user-defined truth methods.
                    return True

                has_hooks = any(
                    _may_have_hooks(self, attr)
                    for attr in (
                        "_backward_hooks",
                        "_backward_pre_hooks",
                        "_forward_hooks",
                        "_forward_pre_hooks",
                    )
                ) or any(
                    _may_have_hooks(globals_vt, attr)
                    for attr in (
                        "_global_backward_pre_hooks",
                        "_global_backward_hooks",
                        "_global_forward_hooks",
                        "_global_forward_pre_hooks",
                    )
                )

                if not has_hooks:
                    name = "forward"
                    fn = self.value_type.forward  # type: ignore[attr-defined]

        if self.source:
            source = self.get_source_by_walking_mro(tx, name)
        else:
            source = None

        guard_to_detect_forward_monkeypatching(self.source, mod)  # type: ignore[arg-type]

        ctx = (
            record_nn_module_stack(
                str(id(mod)),
                self.get_nn_module_stack_source(),
                tx,
                mod,  # type: ignore[arg-type]
            )
            if self.source
            else nullcontext()
        )
        with ctx:
            if not isinstance(fn, (types.FunctionType, torch.jit.ScriptFunction)):
                fn_vt = VariableTracker.build(tx, fn, source=source, realize=True)
                return fn_vt.call_function(tx, [self] + list(args), kwargs)
            else:
                # This call skips resolve_type_attr, so guard the class
                # function's __code__ here the same way (forward, or a
                # user-defined __call__).
                if source is not None and can_guard_class_function_code(tx, fn):
                    fn_vt = variables.UserFunctionVariable.create_with_source(
                        fn, source
                    )
                else:
                    fn_vt = VariableBuilder.create_internal_user_function(
                        fn, source=source
                    )
                return fn_vt.call_function(tx, [self] + list(args), kwargs)

    def call_method(
        self,
        tx: "InstructionTranslatorBase",
        name: str,
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if name in ["_call_impl", "_wrapped_call_impl"]:
            fn = getattr(self.value_type, name)
            if self.source:
                source = self.get_source_by_walking_mro(tx, name)
            else:
                source = None

            fn_vt = VariableTracker.build(tx, fn, source=source, realize=True)
            return fn_vt.call_function(tx, [self] + list(args), kwargs)

        if not self.has_key_in_generic_dict(tx, name):
            try:
                method = inspect.getattr_static(type(self.value), name)
            except AttributeError:
                method = None

            if isinstance(method, staticmethod):
                source = AttrSource(
                    self.get_source_by_walking_mro(tx, name), "__func__"
                )
                fn_vt = VariableTracker.build(
                    tx, method.__func__, source=source, realize=True
                )
                return fn_vt.call_function(tx, args, kwargs)

            if (
                hasattr(method, "__code__")
                and id(method.__code__) in self._nn_module_method_ids()
            ):
                unimplemented(
                    gb_type="UnspecializedNNModuleVariable missing method",
                    context=f"call_method: {self} {name} {args} {kwargs}",
                    explanation=f"Dynamo does not support tracing method {name} of nn.Module {self.value}",
                    hints=[
                        "Dynamo does not really define unspecialized nn.Module very well.",
                        *graph_break_hints.DIFFICULT,
                    ],
                )

        return super().call_method(tx, name, list(args), kwargs)

    def tp_setattro_impl(
        self,
        tx: "InstructionTranslatorBase",
        name: VariableTracker,
        value: VariableTracker | None,
    ) -> VariableTracker:
        # "_parameters" in self.value.__dict__ checks that module is initialized
        if "_parameters" in self.value.__dict__:
            # Record if mutations happens on parameters/buffers/modules. The
            # mutations on these are not tracked by base class
            # UserDefinedObject vt. This will be used later to graph break
            # on seeing a parameters() and family calls.
            # TODO(anijain2305) - This might not be needed if we let Dynamo
            # inline both getattr and setattr. In that case, it should see
            # the lowest level dicts - _parameters and family and
            # automatically track mutations on those. Investigate if that
            # can be done.

            # This is reverse engineered by looking at nn module __setattr__
            # logic.
            if (
                value is not None
                and value.is_tensor()
                and value.python_type() is torch.nn.Parameter
            ) or name in self.value.__dict__["_parameters"]:
                # Handle parameters
                self.is_state_mutated = True
            elif name in self.value.__dict__["_buffers"]:
                # Handle buffers
                self.is_state_mutated = True
            elif (
                isinstance(
                    value,
                    (
                        variables.NNModuleVariable,
                        variables.UnspecializedNNModuleVariable,
                    ),
                )
                or name in self.value.__dict__["_modules"]
            ):
                # Handle submodules
                self.is_state_mutated = True

        if (
            value is None
            and inspect.getattr_static(type(self.value), "__delattr__", None)
            is torch.nn.Module.__delattr__
        ):
            # Trace through __delattr__ to track mutations on the module
            # members like `_modules``.
            fn_vt = VariableTracker.build(tx, torch.nn.Module.__delattr__)
            return fn_vt.call_function(tx, [self, VariableTracker.build(tx, name)], {})

        return super().tp_setattro_impl(tx, name, value)

    def getattr_helper(
        self, tx: "InstructionTranslatorBase", field: str, name_vt: VariableTracker
    ) -> VariableTracker | None:
        dict_vt = self.tp_getattro_impl(tx, field)
        if isinstance(dict_vt, variables.ConstDictVariable):
            result = dict_vt.maybe_getitem_const(name_vt)
            if result is None:
                # Successful lookups guard the sourced value; misses need a presence guard.
                dict_vt.install_dict_contains_guard(
                    tx, HashableTracker(name_vt), key_present=False
                )
            return result
        return None

    def tp_getattro_impl(
        self,
        tx: "InstructionTranslatorBase",
        name: str,
        *,
        _track_empty_hooks: bool = True,
    ) -> VariableTracker:
        from .builder import _dict_input_snapshot

        if (
            tx.output.side_effects.is_attribute_mutation(self)
            and name
            in (
                "named_parameters",
                "parameters",
                "named_buffers",
                "buffers",
                "named_modules",
                "modules",
            )
            and self.is_state_mutated
            and tx.output.side_effects.has_pending_mutation(self)
        ):
            unimplemented(
                gb_type="getattr() on nn.Module with pending mutation",
                context=f"getattr({self}, {name})",
                explanation="Intentionally graph breaking on getattr() on a nn.Module "
                "with a pending mutation",
                hints=[],
            )

        # Allow skipping of empty hook dict guards on inbuilt nn modules
        if name in module_hook_attrs:
            tracer = tx.output.current_tracer
            if self.source is not None and tracer.parent is not None:
                # These custom trackers bypass VariableBuilder's source recording,
                # which nested-region reuse needs to collect their guards.
                tracer.traced_sources.update(
                    (self.source, AttrSource(self.source, name))
                )
            # For empty hooks, make an EMPTY_NN_MODULE_HOOKS_DICT. This allows us to control the installation of empty
            # hooks guard via skip_nnmodule_hook_guards
            if not tx.output.side_effects.has_pending_mutation_of_attr(self, name):
                hooks_dict = getattr(self.value, name)
                hooks_type = type(hooks_dict)
                is_subclass = (
                    hooks_type is not dict and hooks_type is not collections.OrderedDict
                )
                if self.source is not None and hooks_dict in tx.output.side_effects:
                    return VariableTracker.build(
                        tx, hooks_dict, source=AttrSource(self.source, name)
                    )
                if issubclass(hooks_type, dict) and dict.__len__(hooks_dict) == 0:
                    hooks_source = (
                        AttrSource(self.source, name) if self.source else None
                    )
                    if hooks_source:
                        install_guard(
                            hooks_source.make_guard(
                                GuardBuilder.EMPTY_NN_MODULE_HOOKS_DICT
                            )
                        )
                    lazy_ids = hooks_source is not None
                    if hooks_source is not None and (
                        is_subclass
                        or not torch._dynamo.config.skip_nnmodule_hook_guards
                    ):
                        install_guard(hooks_source.make_guard(GuardBuilder.TYPE_MATCH))
                    # Validate even empty OrderedDicts, whose raw storage may have orphaned links.
                    _dict_input_snapshot(hooks_dict)
                    result = _build_hooks_dict(
                        hooks_dict,
                        {},
                        hooks_source,
                        lazy_ids=lazy_ids,
                        flags=name.endswith(("with_kwargs", "always_called")),
                    )
                    # The private length probe cannot expose or mutate this tracker.
                    if hooks_source is not None and (_track_empty_hooks or is_subclass):
                        return _track_hooks_dict(tx, hooks_dict, result)
                    return result

        # Hook IDs vary across modules: https://github.com/pytorch/pytorch/issues/125836.
        # Keep IDs lazy for dispatch reuse; observations read or guard the runtime value.
        if (
            self.source
            and name in forward_hook_attrs
            and not tx.output.side_effects.has_pending_mutation_of_attr(self, name)
        ):
            hooks_dict = getattr(self.value, name)
            if not issubclass(type(hooks_dict), dict):
                return super().tp_getattro_impl(tx, name)
            hooks_dict_source = AttrSource(self.source, name)
            install_guard(hooks_dict_source.make_guard(GuardBuilder.SEQUENCE_LENGTH))
            tx.output.guard_on_key_order.add(hooks_dict_source)

            def build_key_value(
                i: int, k: Any, v: Any
            ) -> tuple[HashableTracker, VariableTracker]:
                # Read runtime hook IDs lazily; specialize observations such as repr(id).
                source_key = ConstDictKeySource(hooks_dict_source, i)
                # Internal hashing keeps IDs dynamic; explicit user hashing guards them.
                key_vt = LazyVariableTracker.create(k, source_key, tx=tx)
                if id(k) in stored_hashes:
                    key = HashableTracker.from_stored_hash(key_vt, stored_hashes[id(k)])
                elif type(k) is int:
                    key = HashableTracker.lazy_int_key(key_vt)
                else:
                    key = HashableTracker(key_vt)

                # Read values by storage position so equivalent modules can reuse graphs.
                source_value = (
                    ConstDictValueSource(hooks_dict_source, i)
                    if stored_hashes
                    else DictGetItemSource(hooks_dict_source, source_key)
                )
                value = LazyVariableTracker.create(v, source_value, tx=tx)
                return key, value

            from .builder import (
                _build_dict_items,
                _check_ordered_dict_layout,
                _dict_items_and_order,
            )

            snapshot, reordered, stored_hashes = _dict_items_and_order(
                hooks_dict, hooks_dict_source
            )
            result = _build_dict_items(
                snapshot,
                build_key_value,
                reordered=reordered,
                stored_hashes=stored_hashes,
            )

            result_vt = _build_hooks_dict(
                hooks_dict,
                result,
                hooks_dict_source,
                lazy_ids=True,
                flags=name.endswith(("with_kwargs", "always_called")),
            )
            if stored_hashes:
                _check_ordered_dict_layout(hooks_dict, result_vt)
            return _track_hooks_dict(tx, hooks_dict, result_vt)
        return super().tp_getattro_impl(tx, name)

    def manually_trace_nn_module_getattr(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> VariableTracker:
        """
        Dynamo tracing of nn.Module __getattr__ can be expensive if the model
        has deep submodule hierarchy. Since the __getattr__ is stable, we can
        directly look into the underlying datastructures. This saves a lot of
        compilation time.
        """
        from .builder import SourcelessBuilder

        name_vt = SourcelessBuilder.create(tx, name)
        out = self.getattr_helper(tx, "_parameters", name_vt)
        if out is None:
            out = self.getattr_helper(tx, "_buffers", name_vt)
        if out is None:
            out = self.getattr_helper(tx, "_modules", name_vt)
        if out is None:
            raise_observed_exception(
                AttributeError,
                tx,
                args=[
                    f"'{type(self.value).__name__}' object has no attribute '{name}'"
                ],
            )
        if out is None:
            raise AssertionError(
                f"manually_trace_nn_module_getattr failed to find attribute '{name}'"
            )
        return out


class UnspecializedBuiltinNNModuleVariable(UnspecializedNNModuleVariable):
    """
    Differentiates between builtin nn modules (e.g. torch.nn.Linear) and user defined nn modules.
    """

    def _wrap_source(self, attr_source: Source) -> Source:
        # vt is already wrapped with the UnspecializedBuiltinNNModuleSource
        return attr_source


class FSDPManagedNNModuleVariable(UnspecializedNNModuleVariable):
    """
    Tracing behavior: trace into submodules and treat them as Unspecialized, do not
    register parameters to the top-level, treat them as function inputs.

    Guards behavior: if 'skip_fsdp_guards', many guards that would be installed
    by a vanilla UnspecializedNNModuleVariable are simply dropped, on the basis
    that a user wrapping their model in FSDP(model) is already opting into a
    requirement to not modify internal model state, which would already break FSDP without
    compilation.
    """

    def __init__(self, value: torch.nn.Module, **kwargs: Any) -> None:
        source = kwargs.get("source")
        if source is None:
            raise AssertionError(
                "FSDPManagedNNModule depends on having an accurate source to control guarding."
            )

        super().__init__(value=value, **kwargs)
        self.source = source

    def _wrap_source(self, attr_source: Any) -> Any:
        if not isinstance(
            attr_source, (FSDPNNModuleSource, UnspecializedNNModuleSource)
        ):
            if torch._dynamo.config.skip_fsdp_guards:
                return FSDPNNModuleSource(attr_source)
            else:
                return UnspecializedNNModuleSource(attr_source)
        return attr_source
