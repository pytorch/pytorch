"""Bind a ``ShapesSpec``/``ParamsSpec`` to a callable's flat ``(args, kwargs)``.

These helpers are pure spec->args binding (``pytree`` + ``inspect`` + the spec
types); they do NOT touch sympy or the ShapeEnv, so they live at the fx layer
and are imported by make_fx, strict export, and non-strict export alike (instead
of make_fx depending on the dynamo export module).
"""

from __future__ import annotations

import inspect
from itertools import zip_longest
from typing import Any, TYPE_CHECKING

import torch
import torch.utils._pytree as pytree
from torch.fx.experimental.dynamic_spec import (
    DictSpec,
    IntermediateSpec,
    IntVar,
    LeafSpec,
    ObjectSpec,
    ParamsSpec,
    SeqSpec,
    ShapesSpec,
    TensorSpec,
)


if TYPE_CHECKING:
    from collections.abc import Callable


def _walk_spec(
    user_spec: IntermediateSpec | None,
    arg_value: Any,
    where: str,
) -> list[LeafSpec]:
    """Return the flat leaf-spec list for ``arg_value`` (one entry per
    ``pytree.tree_flatten`` leaf, ``None`` = static), pairing each leaf with its
    ``user_spec`` counterpart.

    Container specs (``SeqSpec`` / ``DictSpec`` / ``ObjectSpec``) recurse and
    concatenate their children's lists, so leaves land in the same order
    ``pytree.tree_flatten`` produces:

    - **list / tuple** (``SeqSpec`` or no-spec subtree): iterate via plain
      ``enumerate(seq)`` -- matches pytree's ``_list_flatten`` /
      ``_tuple_flatten`` (a namedtuple, being a tuple, is handled by position
      here).
    - **dict** (``DictSpec`` or no-spec subtree): iterate ``arg_value.items()``
      (insertion order); pytree's ``_dict_flatten`` does ``list(d.values())``.
    - **pytree-registered objects** (``ObjectSpec``): use the type's registered
      ``flatten_with_keys_fn`` -- the same function pytree dispatches to.

    No flat-index bookkeeping: parents just concatenate child lists. ``where`` is
    a human-readable path string used solely for error messages.
    """
    # No spec for this subtree (top-level None or unspecified slot) => everything
    # below it is static.
    if user_spec is None:
        return [None] * len(pytree.tree_leaves(arg_value))

    if isinstance(user_spec, SeqSpec):
        if not isinstance(arg_value, (list, tuple)):
            raise ValueError(
                f"{where}: SeqSpec expected list/tuple, got {type(arg_value).__name__}"
            )
        entries = user_spec._entries
        if len(entries) > len(arg_value):
            raise ValueError(
                f"{where}: SeqSpec has {len(entries)} entries beyond runtime "
                f"sequence length {len(arg_value)}"
            )
        out: list[LeafSpec] = []
        for i, (value, sub_spec) in enumerate(zip_longest(arg_value, entries)):
            out += _walk_spec(sub_spec, value, where=f"{where}[{i}]")
        return out

    if isinstance(user_spec, DictSpec):
        if not isinstance(arg_value, dict):
            raise ValueError(
                f"{where}: DictSpec expected dict, got {type(arg_value).__name__}"
            )
        unmatched = set(user_spec) - set(arg_value)
        if unmatched:
            raise ValueError(
                f"{where}: DictSpec has entries {sorted(unmatched, key=repr)!r} "
                f"that do not match any key in the runtime dict. "
                f"Runtime keys: {sorted(arg_value.keys(), key=repr)!r}"
            )
        # Walk runtime ordering so positions align with pytree.tree_flatten
        # (insertion order for plain dicts).
        out = []
        for key, value in arg_value.items():
            sub_spec = user_spec._entries[key] if key in user_spec else None
            out += _walk_spec(sub_spec, value, where=f"{where}[{key!r}]")
        return out

    if isinstance(user_spec, ObjectSpec):
        node_type = pytree._get_node_type(arg_value)
        handler = pytree.SUPPORTED_NODES.get(node_type)
        if handler is None:
            raise ValueError(
                f"{where}: ObjectSpec requires the runtime value's type "
                f"to be pytree-registered, but {type(arg_value).__name__} "
                f"is not registered. Register it via "
                f"`torch.export.register_dataclass(<cls>)` (for dataclasses) "
                f"or `pytree.register_pytree_node(...)`."
            )
        if handler.flatten_with_keys_fn is None:
            raise ValueError(
                f"{where}: export requires "
                f"`flatten_with_keys_fn` to be registered for type "
                f"{type(arg_value).__name__}, but none was found. "
                f"Re-register via "
                f"`pytree.register_pytree_node(..., flatten_with_keys_fn=...)` "
                f"or use `torch.export.register_dataclass` for dataclasses."
            )
        key_children, _ = handler.flatten_with_keys_fn(arg_value)
        # Fail-fast on unmatched attrs before recursing. Non-attribute keys
        # (SequenceKey / MappingKey) contribute no matchable names.
        available_names = {
            ke.name for ke, _ in key_children if isinstance(ke, pytree.GetAttrKey)
        }
        unmatched = set(user_spec) - available_names
        if unmatched:
            raise ValueError(
                f"{where}: ObjectSpec has entries {sorted(unmatched)!r} "
                f"that do not match any attribute on the runtime object "
                f"of type {type(arg_value).__name__}. Available "
                f"attributes: {sorted(available_names)!r}"
            )
        out = []
        for key_entry, child in key_children:
            # Only ``GetAttrKey`` entries can match an ObjectSpec entry; any
            # other key shape contributes a static subtree.
            if isinstance(key_entry, pytree.GetAttrKey) and key_entry.name in user_spec:
                out += _walk_spec(
                    user_spec._fields[key_entry.name],
                    child,
                    where=f"{where}.{key_entry.name}",
                )
            else:
                out += [None] * len(pytree.tree_leaves(child))
        return out

    # Leaf spec -- a single flat slot. Type-check against the runtime value.
    if isinstance(user_spec, TensorSpec):
        if not isinstance(arg_value, torch.Tensor):
            raise ValueError(
                f"{where}: spec is TensorSpec but the actual arg is "
                f"{type(arg_value).__name__}, not a Tensor."
            )
    elif isinstance(user_spec, (IntVar, int)):
        if not isinstance(arg_value, int):
            raise ValueError(
                f"{where}: spec is {type(user_spec).__name__} "
                f"(scalar spec) but the actual arg is "
                f"{type(arg_value).__name__}, not int."
            )
    else:
        raise AssertionError(
            f"{where}: unexpected leaf spec type {type(user_spec).__name__}"
        )
    return [user_spec]


def _bind_spec_to_call(
    sig: inspect.Signature,
    args: Any,
    kwargs: dict[str, Any],
    params_spec: ParamsSpec,
    *,
    respect_keyword_parameter_kinds: bool = False,
) -> tuple[
    list[tuple[str | int, IntermediateSpec]],
    dict[str, IntermediateSpec],
    set[str],
    set[str],
]:
    r"""Find the spec for each argument of one call, without flattening.

    Args:
        sig: signature of the callable being called (``forward`` for a module).
        args: positional arguments the caller supplied.
        kwargs: keyword arguments the caller supplied.
        params_spec: the ``ParamsSpec`` the user wrote for the callable,
          keyed by parameter name, by index within ``*args``, and by key
          within ``**kwargs``.
        respect_keyword_parameter_kinds: if ``True``, a keyword whose name
          matches a positional-only parameter uses the ``**kwargs`` spec
          instead of the named spec. Dynamo's wrapper remap needs this;
          export keeps the default ``False`` to preserve its behavior.

    Returns:
        A tuple of four values:

        - ``positional``: one ``(label, spec)`` pair per entry of ``args``, in
          order. ``label`` is the parameter name for arguments bound to named
          parameters, or the index within ``*args`` for extra arguments.
        - ``keyword``: a dict from each key in ``kwargs`` to its spec.
        - ``matched_named``: names in ``params_spec`` that matched an argument.
        - ``matched_varkw``: ``**kwargs`` keys in ``params_spec`` that matched
          an argument.

        A spec is ``None`` when the user gave none, meaning the argument is
        static. Nested specs such as ``SeqSpec`` are returned as written;
        the caller decides whether to walk them. Export uses the two matched
        sets to report spec entries that match no argument.

    Example: for ``f(x, *rest, mask=None, **kw)`` called as
    ``f(a, b, mask=m, other=o)``, the first two results are::

        positional = [
            ("x", named spec for x),  # for a, bound to parameter x
            (0, first *args spec),    # for b, the first element of *rest
        ]
        keyword = {
            "mask": named spec for mask,     # for m
            "other": **kwargs spec "other",  # for o, collected into **kw
        }
    """
    named = params_spec._named_args
    varargs = params_spec._varargs or []
    varkw = params_spec._varkw or {}
    pos_params = list(sig.parameters.values())

    # The signature has up to four parameter regions. Each argument in the
    # call is matched to a spec as follows (spec lookup in parentheses):
    #   1) named positional: parameters before `*args`, from args[i] where
    #      i < varargs_idx                    (named[name])
    #   2) `*args`: from args[i] where i >= varargs_idx
    #                                         (varargs[i - varargs_idx])
    #   3) named keyword (KEYWORD_ONLY, or POSITIONAL_OR_KEYWORD passed by
    #      name): from kwargs[name]           (named[name])
    #   4) `**kwargs`: from kwargs[name]      (varkw[name])
    # Python puts every positional argument before every keyword argument, so
    # the code walks args first (regions 1 and 2), then kwargs (regions 3 and 4).
    #
    # Example: `def forward(self, x, y, *args, **kwargs)` called as
    # `mod(T1, T2, T3, T4, foo=T5, bar=T6)` gives varargs_idx=2. args[:2] is
    # (T1, T2) for x and y, args[2:] is (T3, T4) for *args, and kwargs holds
    # foo and bar.
    #
    # varargs_idx is the number of positional parameters before `*args`, or
    # len(pos_params) when the signature has no `*args`.
    varargs_idx = next(
        (
            i
            for i, p in enumerate(pos_params)
            if p.kind is inspect.Parameter.VAR_POSITIONAL
        ),
        len(pos_params),
    )
    matched_named: set[str] = set()
    matched_varkw: set[str] = set()
    positional: list[tuple[str | int, IntermediateSpec]] = []
    for param in pos_params[: min(len(args), varargs_idx)]:
        if param.name in named:
            matched_named.add(param.name)
        positional.append((param.name, named.get(param.name)))
    for i in range(len(args) - len(positional)):
        positional.append((i, varargs[i] if i < len(varargs) else None))

    # For f(x, /, **kw), the call f(a, x=b) passes a to the positional-only
    # parameter x and puts b in kw["x"]. Dynamo must read the **kwargs spec
    # for b. Export keeps its existing rule of preferring a matching named spec.
    keyword_names = (
        {
            p.name
            for p in sig.parameters.values()
            if p.kind
            in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        }
        if respect_keyword_parameter_kinds
        else None
    )
    keyword: dict[str, IntermediateSpec] = {}
    for name in kwargs:
        if name in named and (keyword_names is None or name in keyword_names):
            matched_named.add(name)
            keyword[name] = named[name]
        elif name in varkw:
            matched_varkw.add(name)
            keyword[name] = varkw[name]
        else:
            keyword[name] = None
    return positional, keyword, matched_named, matched_varkw


def _bind_spec_to_args(
    f: Callable[..., Any],
    args: Any,
    kwargs: dict[str, Any] | None,
    shapes_spec: ShapesSpec,
) -> tuple[list[LeafSpec], list[Any], pytree.TreeSpec]:
    """Bind a user-provided ``ShapesSpec`` to the actual ``(args, kwargs)``
    by inspecting ``f``'s signature, producing:
      - an aligned leaf-spec list ordered to match
        ``pytree.tree_flatten((args, kwargs))``,
      - the flat args list, and
      - the pytree TreeSpec for ``(args, kwargs)``,
    all from a single ``pytree.tree_flatten`` call (callers don't need to
    re-flatten).

    The leaf-spec list has length equal to the flat leaf count, with
    ``None`` at every position that should be treated as static.

    Consumers: the strict export tracer re-wraps this list into a
    ``ShapesSpec``; the non-strict tracer and ``make_fx`` iterate it and
    pair each entry with its flat input.
    """
    params_spec = shapes_spec._params
    kwargs = kwargs or {}
    flat_args, in_spec = pytree.tree_flatten((args, kwargs))
    if params_spec is None:
        # Empty params spec — no per-arg binding to do. Return an
        # all-None list aligned to the flat input layout.
        return [None] * in_spec.num_leaves, flat_args, in_spec

    sig = inspect.signature(f.forward if isinstance(f, torch.nn.Module) else f)
    positional, keyword, matched_named, matched_varkw = _bind_spec_to_call(
        sig, args, kwargs, params_spec
    )
    total_leaves = in_spec.num_leaves
    out_leaf_specs: list[LeafSpec] = []
    for (slot, user_spec), arg_value in zip(positional, args):
        where = (
            f"shapes_spec[{slot!r}]"
            if isinstance(slot, str)
            else f"shapes_spec['*args'][{slot}]"
        )
        out_leaf_specs += _walk_spec(user_spec, arg_value, where=where)
    for arg_name, arg_value in kwargs.items():
        out_leaf_specs += _walk_spec(
            keyword[arg_name], arg_value, where=f"shapes_spec[{arg_name!r}]"
        )

    # Every named / **kwargs spec entry must bind to a passed argument; a
    # leftover is almost always a typo or a spec for an omitted default.
    unmatched = set(params_spec._named_args) - matched_named
    if params_spec._varkw is not None:
        unmatched |= set(params_spec._varkw) - matched_varkw
    if unmatched:
        passed = [slot for slot, _ in positional if isinstance(slot, str)] + list(
            kwargs
        )
        raise ValueError(
            f"ParamsSpec has entries {sorted(unmatched)!r} that do not match "
            f"any argument passed to export(). Spec keys must be forward "
            f"parameter names that were actually passed. Inputs received: "
            f"{passed!r}."
        )

    # Sanity: per-arg leaf count must equal the whole-tree flatten, else
    # our per-arg walk drifted from the tracer's layout.
    if len(out_leaf_specs) != total_leaves:
        raise AssertionError(
            f"_bind_spec_to_args leaf-count drift: walked {len(out_leaf_specs)} "
            f"leaves but pytree.tree_flatten((args, kwargs)) yields {total_leaves}. "
            f"This means the translator and the export tracer disagree on the "
            f"flat input layout."
        )

    return out_leaf_specs, flat_args, in_spec
