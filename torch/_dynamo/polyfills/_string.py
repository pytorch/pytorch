"""
Python polyfills for _string

These mirror MarkupIterator and FieldNameIterator in CPython's
Objects/stringlib/unicode_format.h. They are generators so that errors are
raised during iteration, like the C iterators.
"""

from __future__ import annotations

import _string  # pyrefly: ignore[missing-import]

import sys
from typing import TYPE_CHECKING

from ..decorators import substitute_in_graph


if TYPE_CHECKING:
    from collections.abc import Iterator


__all__ = [
    "formatter_parser",
    "formatter_field_name_split",
]


def _check_str(s: object) -> None:
    if not isinstance(s, str):
        raise TypeError(f"expected str, got {type(s).__name__}")


def _get_integer(s: str) -> int | str:
    if not s.isdecimal():
        return s
    value = int(s)
    if value > sys.maxsize:
        raise ValueError("Too many decimal digits in format string")
    return value


def _parse_field(s: str, i: int) -> tuple[str, str, str | None, int]:
    n = len(s)
    c = ""
    name_start = i
    while i < n:
        c = s[i]
        i += 1
        if c == "{":
            raise ValueError("unexpected '{' in field name")
        if c == "[":
            while i < n and s[i] != "]":
                i += 1
            continue
        if c in "}:!":
            break
    field_name = s[name_start : i - 1]

    if c not in "!:":
        if c != "}":
            raise ValueError("expected '}' before end of string")
        return field_name, "", None, i

    conversion = None
    if c == "!":
        if i >= n:
            raise ValueError("end of string while looking for conversion specifier")
        conversion = s[i]
        i += 1
        if i < n:
            c = s[i]
            i += 1
            if c == "}":
                return field_name, "", conversion, i
            if c != ":":
                raise ValueError("expected ':' after conversion specifier")

    spec_start = i
    count = 1
    while i < n:
        c = s[i]
        i += 1
        if c == "{":
            count += 1
        elif c == "}":
            count -= 1
            if count == 0:
                return field_name, s[spec_start : i - 1], conversion, i
    raise ValueError("unmatched '{' in format spec")


def _markup_iterator(
    s: str,
) -> Iterator[tuple[str, str | None, str | None, str | None]]:
    i, n = 0, len(s)
    while i < n:
        start = i
        c = ""
        markup_follows = False
        while i < n:
            c = s[i]
            i += 1
            if c in "{}":
                markup_follows = True
                break
        at_end = i >= n
        length = i - start
        if markup_follows and c == "}" and (at_end or s[i] != c):
            raise ValueError("Single '}' encountered in format string")
        if markup_follows and c == "{" and at_end:
            raise ValueError("Single '{' encountered in format string")
        if not at_end:
            if s[i] == c:
                # An escaped '{{' or '}}': literal text only.
                i += 1
                markup_follows = False
            else:
                length -= 1
        literal = s[start : start + length]
        if not markup_follows:
            yield literal, None, None, None
            continue
        field_name, format_spec, conversion, i = _parse_field(s, i)
        yield literal, field_name, format_spec, conversion


def _field_name_iterator(s: str, i: int) -> Iterator[tuple[bool, int | str]]:
    n = len(s)
    while i < n:
        c = s[i]
        i += 1
        if c == ".":
            start = i
            while i < n and s[i] not in ".[":
                i += 1
            name = s[start:i]
            is_attr = True
        elif c == "[":
            start = i
            while i < n and s[i] != "]":
                i += 1
            if i >= n:
                raise ValueError("Missing ']' in format string")
            name = s[start:i]
            i += 1
            is_attr = False
        else:
            raise ValueError("Only '.' or '[' may follow ']' in format field specifier")
        if name == "":
            raise ValueError("Empty attribute in format string")
        yield is_attr, name if is_attr else _get_integer(name)


@substitute_in_graph(_string.formatter_parser)  # type: ignore[arg-type]
def formatter_parser(
    object: str, /
) -> Iterator[tuple[str, str | None, str | None, str | None]]:
    _check_str(object)
    return _markup_iterator(object)


@substitute_in_graph(_string.formatter_field_name_split)  # type: ignore[arg-type]
def formatter_field_name_split(
    object: str, /
) -> tuple[int | str, Iterator[tuple[bool, int | str]]]:
    _check_str(object)
    i = 0
    while i < len(object) and object[i] not in ".[":
        i += 1
    return _get_integer(object[:i]), _field_name_iterator(object, i)
