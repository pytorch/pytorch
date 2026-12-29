"""
How VariableBuilder wraps sourced functions and other callables: plain
functions, callables that have a trace rule, wrappers of functions such as
`functools.partial` and `lru_cache`, logging functions, typing forms, methods
of `random`, `collections.namedtuple`, `float.fromhex` and `float.hex`, and
generators that have not started yet. `VariableBuilder._wrap` decides which
function to call.
"""

import functools
import sys
import types
from typing import Any

from torch._dynamo.utils import get_display_name_no_user_code

from .. import graph_break_hints, trace_rules
from ..exc import unimplemented
from ..guards import GuardBuilder, install_guard, strip_local_scope
from ..source import (
    AttrSource,
    DictGetItemSource,
    FunctoolsPartialStateSource,
    GetItemSource,
)
from ..utils import unwrap_with_attr_name_if_wrapper
from .base import AttributeMutationExisting, VariableTracker
from .builder import VariableBuilder
from .builtin import FloatBuiltinVariable
from .constant import ConstantVariable
from .dicts import ConstDictVariable
from .functions import (
    CollectionsNamedTupleFunction,
    FunctionWrapperVariable,
    FunctoolsPartialVariable,
    LocalGeneratorFunctionVariable,
    LruCacheWrapperVariable,
    WrapperUserFunctionVariable,
)
from .misc import (
    DebuggingVariable,
    GetAttrVariable,
    IgnoredFunctionVariable,
    TypingVariable,
)
from .user_defined import UserDefinedObjectVariable


def wrap_reorderable_logging_function(
    builder: VariableBuilder, value: Any
) -> VariableTracker:
    # Put this above builtin_callable so that print() can be handled
    # along with other builtin debugging functions
    builder.install_guards(
        GuardBuilder.BUILTIN_MATCH,
        recompile_hint=(
            f"Dynamo traced `{strip_local_scope(builder.source.name)}` as the builtin "
            f"`{get_display_name_no_user_code(value)}`. Using a different builtin changes the traced "
            "operation or output."
        ),
    )
    return DebuggingVariable.create_reorderable(value, builder.source)


def wrap_ignored_logging_function(
    builder: VariableBuilder, value: Any
) -> VariableTracker:
    # Treat ignored functions as full no-ops
    builder.install_guards(
        GuardBuilder.ID_MATCH,
        recompile_hint=(
            f"Dynamo traced `{strip_local_scope(builder.source.name)}` as the ignored "
            f"function `{get_display_name_no_user_code(value)}`. Replacing it changes which function "
            "Dynamo skips during tracing."
        ),
    )
    return IgnoredFunctionVariable(value, source=builder.source)


def wrap_functools_partial(
    builder: VariableBuilder, value: functools.partial[Any]
) -> VariableTracker:
    func_src = AttrSource(builder.get_source(), "func")
    func_obj = VariableBuilder(builder.tx, func_src)(value.func)

    args = []
    args_source = AttrSource(builder.get_source(), "args")
    for i, arg in enumerate(value.args):
        args.append(VariableBuilder(builder.tx, GetItemSource(args_source, i))(arg))

    keywords: dict[str, VariableTracker] = {}
    keywords_source = AttrSource(builder.get_source(), "keywords")
    for k, v in value.keywords.items():
        if not ConstantVariable.is_literal(k):
            unimplemented(
                gb_type="functools.partial() with non-literal keyword",
                context=f"non-literal keyword: {k}",
                explanation="functools.partial() expects literal/string keywords",
                hints=[*graph_break_hints.USER_ERROR],
            )
        keywords[k] = VariableBuilder(
            builder.tx, DictGetItemSource(keywords_source, k)
        )(v)

    install_guard(
        builder.get_source().make_guard(GuardBuilder.TYPE_MATCH),
        keywords_source.make_guard(GuardBuilder.DICT_KEYS_MATCH),
        args_source.make_guard(GuardBuilder.SEQUENCE_LENGTH),
        recompile_hint=(
            f"Dynamo traced `{strip_local_scope(builder.source.name)}` as "
            "`functools.partial` with "
            "its positional arguments and keyword keys "
            f"`{list(value.keywords)}`. Changing the partial's type, "
            "argument count, or keyword set changes how the compiled "
            "call is constructed."
        ),
    )
    # Preserve cache_hash for SAC context_fn caching
    original_cache_hash = getattr(value, "cache_hash", None)
    # CPython's partial_new unwraps value in partial(value, ...) only if
    # value's instance dict was never created. Subclasses qualify too,
    # before 3.13 only if they keep partial's __call__. Reading
    # value.__dict__ would create the dict, so read the state from
    # partial's own __reduce__, whose dict slot is None while it is
    # unset. CPython merges the native fields, so subclasses that
    # override func, args or keywords are not flattened.
    flattenable = False
    dict_state_source = None
    native_fields = None
    value_type = type(value)
    if all(
        getattr(value_type, name) is getattr(functools.partial, name)
        for name in ("func", "args", "keywords")
    ) and (
        sys.version_info >= (3, 13) or value_type.__call__ is functools.partial.__call__
    ):
        state = functools.partial.__reduce__(value)[2]
        state_source = FunctoolsPartialStateSource(builder.get_source())
        flattenable = state[3] is None
        dict_state_source = GetItemSource(state_source, 3)
        native_keywords = VariableBuilder(builder.tx, GetItemSource(state_source, 2))(
            state[2]
        )
        if not isinstance(native_keywords, ConstDictVariable):
            raise AssertionError("Expected dict for partial's native keywords")
        native_fields = (
            VariableBuilder(builder.tx, GetItemSource(state_source, 0))(state[0]),
            VariableBuilder(builder.tx, GetItemSource(state_source, 1))(
                state[1]
            ).unpack_var_sequence(builder.tx),
            native_keywords.keys_as_python_constant(),
        )
    return FunctoolsPartialVariable(
        func_obj,
        args,
        keywords,
        original_cache_hash=original_cache_hash,
        flattenable=flattenable,
        dict_state_source=dict_state_source,
        native_fields=native_fields,
    )


def wrap_typing(builder: VariableBuilder, value: Any) -> VariableTracker:
    # typing.List, typing.Mapping, etc.
    builder.install_guards(
        GuardBuilder.ID_MATCH,
        recompile_hint=(
            f"Dynamo traced `{strip_local_scope(builder.source.name)}` as the typing form "
            f"`{get_display_name_no_user_code(value)}`. Replacing it with another typing form "
            "changes runtime type checks and annotations. Keep the "
            "same typing object across calls."
        ),
    )
    return TypingVariable(
        value,
        source=builder.source,
    )


def wrap_random_module_method(
    builder: VariableBuilder, value: types.MethodType
) -> VariableTracker:
    # Module-level random.shuffle/random.sample/random.seed are methods
    # bound to the module-global random.Random instance. The
    # scalar-returning helpers (random.random/randint/randrange/uniform)
    # already have a dedicated RandomValueSource path in
    # UserDefinedObjectVariable; these return sequences or mutate the RNG
    # state instead, so route them through RandomVariable to model the
    # RNG state rather than skipping into the random module.
    random_self = value.__self__
    obj_source = builder.source and AttrSource(builder.source, "__self__")
    obj_vt = VariableTracker.build(builder.tx, random_self, obj_source)
    return GetAttrVariable(obj_vt, value.__name__, py_type=type(value))


def wrap_random_builtin_method(builder: VariableBuilder, value: Any) -> VariableTracker:
    # Module-level random.random is a C builtin method bound to the
    # module-global random.Random instance (unlike randint/randrange/
    # uniform, which are Python-level methods). Route it through
    # UserDefinedObjectVariable so its call_random_fn / RandomValueSource
    # path models the RNG value instead of skipping into the C builtin.
    builder.install_guards(
        GuardBuilder.FUNCTION_MATCH,
        recompile_hint=(
            f"Dynamo traced `{strip_local_scope(builder.source.name)}` as the random method "
            f"`{get_display_name_no_user_code(value)}`. Replacing it changes random-number "
            "generation."
        ),
    )
    return UserDefinedObjectVariable(value, source=builder.source)


def wrap_trace_rule_callable(builder: VariableBuilder, value: Any) -> VariableTracker:
    if trace_rules.is_callable_allowed(value):
        builder.tx.output.has_user_defined_allowed_in_graph = True
    # type: ignore[attr-defined]
    return trace_rules.lookup_callable(value).create_with_source(
        value, source=builder.source
    )


def wrap_script_if_tracing_function(
    builder: VariableBuilder, value: types.FunctionType
) -> VariableTracker:
    builder.install_guards(
        GuardBuilder.TYPE_MATCH,
        recompile_hint=(
            f"Dynamo traced `{strip_local_scope(builder.source.name)}` as a "
            f"`{get_display_name_no_user_code(value)}`. Passing a different wrapper type "
            "changes how the wrapped function is invoked."
        ),
    )
    result = FunctionWrapperVariable(value, "__original_fn", source=builder.source)
    return builder.tx.output.side_effects.track_object_existing(value, result)


def wrap_lru_cache_function(builder: VariableBuilder, value: Any) -> VariableTracker:
    builder.install_guards(
        GuardBuilder.TYPE_MATCH,
        recompile_hint=(
            f"Dynamo traced `{strip_local_scope(builder.source.name)}` as an `lru_cache`-"
            f"wrapped function of type `{get_display_name_no_user_code(value)}`. A "
            "different wrapper type changes how the function is called."
        ),
    )
    result = LruCacheWrapperVariable(value, "__wrapped__", source=builder.source)
    return builder.tx.output.side_effects.track_object_existing(value, result)


def wrap_torchdynamo_inline_function(
    builder: VariableBuilder, value: Any
) -> VariableTracker:
    builder.install_guards(
        GuardBuilder.TYPE_MATCH,
        recompile_hint=(
            f"Dynamo traced `{strip_local_scope(builder.source.name)}` as a "
            f"`{get_display_name_no_user_code(value)}`. Passing a different inline-"
            "wrapper type changes how the wrapped function is invoked."
        ),
    )
    wrapper_cls = (
        FunctionWrapperVariable
        if isinstance(value, types.FunctionType)
        else WrapperUserFunctionVariable
    )
    return wrapper_cls(
        value,
        "_torchdynamo_inline",
        source=builder.source,
        mutation_type=AttributeMutationExisting(),
    )


def wrap_namedtuple_function(builder: VariableBuilder, value: Any) -> VariableTracker:
    builder.install_guards(
        GuardBuilder.ID_MATCH,
        recompile_hint=(
            f"Dynamo traced `{strip_local_scope(builder.source.name)}` as "
            "`collections.namedtuple`. Replacing it changes how "
            "namedtuples are constructed."
        ),
    )
    return CollectionsNamedTupleFunction(value, source=builder.source)


def wrap_float_hex_function(builder: VariableBuilder, value: Any) -> VariableTracker:
    builder.install_guards(
        GuardBuilder.ID_MATCH,
        recompile_hint=(
            f"Dynamo traced `{strip_local_scope(builder.source.name)}` as `{get_display_name_no_user_code(value)}`. "
            "Replacing it makes the runtime call use a different float "
            "conversion than the one Dynamo traced."
        ),
    )
    return GetAttrVariable(
        FloatBuiltinVariable(source=builder.source),
        value.__name__,
        py_type=type(value),
    )


def wrap_function(builder: VariableBuilder, value: Any) -> VariableTracker:
    value, attr_name = unwrap_with_attr_name_if_wrapper(value)
    # For these wrappers, Dynamo points to the wrapped function,
    # so source needs to be updated as well.
    if attr_name is not None:
        builder.source = AttrSource(builder.source, attr_name)
    # type: ignore[attr-defined]
    return trace_rules.lookup(value).create_with_source(value, source=builder.source)


def wrap_unstarted_generator(builder: VariableBuilder, value: Any) -> VariableTracker:
    builder.install_guards(
        GuardBuilder.ID_MATCH,
        recompile_hint=(
            f"Dynamo traced `{strip_local_scope(builder.source.name)}` as the generator "
            f"`{get_display_name_no_user_code(value)}`. Replacing it with another generator changes "
            "which values are produced and where execution resumes. "
            "Keep the same generator object across calls."
        ),
    )
    code = value.gi_code
    frame = value.gi_frame
    if frame is None:
        raise AssertionError("GEN_CREATED implies a live frame")
    frame_locals = frame.f_locals
    closure = tuple(types.CellType(frame_locals[n]) for n in code.co_freevars)
    fn = types.FunctionType(code, frame.f_globals, closure=closure)
    # The generator's names may differ from co_name/co_qualname (its
    # function was renamed before creating it, or it was renamed).
    fn.__name__, fn.__qualname__ = value.__name__, value.__qualname__
    for attr in ("__name__", "__qualname__"):
        install_guard(
            AttrSource(builder.source, attr).make_guard(GuardBuilder.CONSTANT_MATCH)
        )
    args = [
        VariableTracker.build(builder.tx, frame_locals[n])
        for n in code.co_varnames[: code.co_argcount]
    ]
    genfn = LocalGeneratorFunctionVariable.create(VariableTracker.build(builder.tx, fn))
    return genfn.call_function(builder.tx, args, {})
