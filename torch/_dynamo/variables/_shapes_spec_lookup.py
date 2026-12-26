"""
Look up the user-provided ``shapes_spec`` entry for a dynamo ``Source``.

``VariableBuilder.wrap_literal`` and ``VariableBuilder.wrap_tensor`` call
``lookup_spec_from_dynamo_source``: the source chain is flattened into an access
path (``x.attr[key]...``) and walked down the matching ``ShapesSpec`` tree to the
leaf spec, if any.
"""

import dataclasses

from torch.fx.experimental.dynamic_spec import (
    DictSpec,
    IntermediateSpec,
    LeafSpec,
    ObjectSpec,
    SeqSpec,
    ShapesSpec,
)

from ..source import (
    AttrSource,
    DictGetItemSource,
    GetItemSource,
    LocalSource,
    NNModuleSource,
    Source,
    UnspecializedParamBufferSource,
)


@dataclasses.dataclass(frozen=True)
class _LocalToken:
    """Root token: a top-level function-argument access."""

    name: str
    is_varargs: bool = False
    is_varkw: bool = False


@dataclasses.dataclass(frozen=True)
class _AttrToken:
    """Attribute access (``obj.name``)."""

    name: str


@dataclasses.dataclass(frozen=True)
class _SubscriptToken:
    """Subscript access (``obj[key]``).

    Emitted for ``dict`` key lookups (matched against ``DictSpec`` entries).
    The key may be ``int`` or ``str`` — both are valid dict keys.
    """

    key: int | str


_AccessToken = _LocalToken | _AttrToken | _SubscriptToken
_AccessPath = list[_AccessToken]


def _format_access_path(tokens: _AccessPath) -> str:
    """Format an access path as a Python source-like string for error messages.

    Examples:
        [_LocalToken("xs")]                              -> "xs"
        [_LocalToken("cfg"), _SubscriptToken("x")]       -> "cfg['x']"
        [_LocalToken("m"), _AttrToken("weight")]         -> "m.weight"
        [_SubscriptToken(0)]                             -> "[0]"
        [_AttrToken("weight")]                           -> ".weight"
    """
    parts: list[str] = []
    for tok in tokens:
        match tok:
            case _LocalToken(name=name):
                parts.append(name)
            case _AttrToken(name=name):
                parts.append(f".{name}")
            case _SubscriptToken(key=key):
                parts.append(f"[{key!r}]")
            case _:
                raise RuntimeError(
                    f"_format_access_path: unexpected token {tok!r} "
                    f"of type {type(tok).__name__}"
                )
    return "".join(parts) if parts else "<empty path>"


def _source_to_access_path(source: Source) -> _AccessPath | None:
    """Translate a dynamo ``Source`` chain into a flat ``_AccessPath``.

    Walks ``source.base`` from leaf to root, then reverses so the path
    reads root-first. The returned path always starts with a single
    ``_LocalToken`` (the input arg) followed by zero or more access
    tokens, each of which is either an ``_AttrToken`` (attribute
    access) or a ``_SubscriptToken`` (``dict[key]`` access with an
    ``int`` or ``str`` key).

    Returns ``None`` for sources that we know we can't represent them
    in shapes specs.
    """
    path: list[_AccessToken] = []
    cur: Source = source
    while not isinstance(cur, LocalSource):
        if isinstance(cur, NNModuleSource):
            # ``NNModuleSource`` is a guard-semantics marker, not an
            # access step — transparently unwrap.
            cur = cur.base
            continue
        # ``self.weight`` → dynamo emits
        # ``DictGetItemSource(UnspecializedParamBufferSource(_,
        # '_parameters'), 'weight')``. Collapse that pair into a single
        # attr token.
        if (
            isinstance(cur, DictGetItemSource)
            and isinstance(cur.base, UnspecializedParamBufferSource)
            and isinstance(cur.index, str)
        ):
            path.append(_AttrToken(cur.index))
            cur = cur.base.base
            continue
        # Plain ``dict[key]`` access.
        if isinstance(cur, DictGetItemSource) and isinstance(cur.index, (int, str)):
            path.append(_SubscriptToken(cur.index))
            cur = cur.base
            continue
        # Integer subscript (e.g. *args[i] or list[i]).
        if isinstance(cur, GetItemSource) and type(cur.index) is int:
            path.append(_SubscriptToken(cur.index))
            cur = cur.base
            continue
        if isinstance(cur, AttrSource):
            path.append(_AttrToken(cur.member))
            cur = cur.base
            continue
        return None
    if not cur.is_input:
        return None
    path.append(
        _LocalToken(cur.local_name, is_varargs=cur.is_varargs, is_varkw=cur.is_varkw)
    )
    path.reverse()
    return path


def _walk_spec(
    current_spec: IntermediateSpec,
    full_path: _AccessPath,
    start_index: int,
) -> LeafSpec:
    """Walk down a spec tree starting at ``current_spec``, consuming each
    token in ``full_path[start_index:]`` in order. Returns the leaf spec at
    the end of the walk, or ``None`` if a key/field along the way wasn't
    specified by the user. Raises on type-mismatch.

    ``full_path`` is the original access path (including any prefix already
    consumed by the caller before reaching ``current_spec``); ``start_index``
    is the offset in ``full_path`` where the walk begins.
    """

    def _mismatch_error(
        at_idx: int, spec: IntermediateSpec, suffix: str = ""
    ) -> RuntimeError:
        return RuntimeError(
            f"shapes_spec walk: while processing source "
            f"{_format_access_path(full_path)!r}, at "
            f"{_format_access_path(full_path[:at_idx])!r} "
            f"the spec is {type(spec).__name__}{suffix}"
        )

    for idx in range(start_index, len(full_path)):
        token = full_path[idx]
        if current_spec is None:
            # Under-specified: a previous descent (DictSpec key lookup or
            # ObjectSpec field lookup) returned None because the user didn't
            # provide a spec for this entry. Treat as static.
            return None
        match current_spec:
            case ObjectSpec():
                if not isinstance(token, _AttrToken):
                    raise _mismatch_error(idx, current_spec)
                current_spec = current_spec._fields.get(token.name)
            case DictSpec():
                if not isinstance(token, _SubscriptToken):
                    raise _mismatch_error(idx, current_spec)
                current_spec = current_spec._entries.get(token.key)
            case SeqSpec():
                if not isinstance(token, _SubscriptToken) or not isinstance(
                    token.key, int
                ):
                    raise _mismatch_error(idx, current_spec)

                if token.key < 0:
                    raise RuntimeError(
                        "dynamo should have normalized the index to be non-negative"
                    )
                # Out-of-range index: unspecified -> treat as static (None),
                if token.key < len(current_spec):
                    current_spec = current_spec._entries[token.key]
                else:
                    current_spec = None
            case _:
                # leaf spec (TensorSpec / IntVar / int / None) but path still
                # has tokens.
                raise _mismatch_error(
                    idx,
                    current_spec,
                    ", but the source has further access past it",
                )
    if not isinstance(current_spec, LeafSpec):
        # The walk consumed all source tokens but landed on a container
        # in the source.
        raise _mismatch_error(
            len(full_path),
            current_spec,
            ", but the source has no further access past it",
        )
    return current_spec


def lookup_spec_from_dynamo_source(
    source: Source, shapes_spec: ShapesSpec | None
) -> LeafSpec:
    """Look up the LeafSpec at the access path derived from ``source`` in ``params``.
    Returns ``None`` if the source isn't covered.
    """
    if shapes_spec is None or shapes_spec._params is None:
        return None
    path = _source_to_access_path(source)
    if not path or not isinstance(path[0], _LocalToken):
        return None
    params = shapes_spec._params
    root = path[0]
    if root.is_varargs:
        # ``*args`` element access: root is the varargs local, next token must
        # be an int subscript. A varargs local is always followed by a
        # subscript token in ``_source_to_access_path``; anything else means
        # the chain was mis-tokenized.
        if not isinstance(path[1], _SubscriptToken):
            raise RuntimeError(
                f"Expected _SubscriptToken after *args local at path "
                f"{path!r}, got {type(path[1]).__name__}"
            )
        key = path[1].key
        if type(key) is not int:
            raise RuntimeError(
                f"Unexpected non-int subscript for *args access at path "
                f"{path!r}: {type(key).__name__}({key!r})"
            )
        if params._varargs is None or not (0 <= key < len(params._varargs)):
            return None
        return _walk_spec(params._varargs[key], full_path=path, start_index=2)
    if root.is_varkw:
        # ``**kwargs`` element access: root is the varkw local, next token must
        # be a str subscript. A varkw local is always followed by a subscript
        # token in ``_source_to_access_path``; anything else means the chain
        # was mis-tokenized.
        if not isinstance(path[1], _SubscriptToken):
            raise RuntimeError(
                f"Expected _SubscriptToken after **kwargs local at path "
                f"{path!r}, got {type(path[1]).__name__}"
            )
        key = path[1].key
        if not isinstance(key, str):
            raise RuntimeError(
                f"Unexpected non-str subscript for **kwargs access at path "
                f"{path!r}: {type(key).__name__}({key!r})"
            )
        if params._varkw is None or key not in params._varkw:
            return None

        return _walk_spec(params._varkw[key], full_path=path, start_index=2)
    # Regular named arg: seed at the named-arg root and descend the rest.

    current_spec: IntermediateSpec = params._named_args.get(root.name)
    return _walk_spec(current_spec, full_path=path, start_index=1)
