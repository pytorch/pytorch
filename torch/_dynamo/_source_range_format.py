"""
Source-range formatting for Dynamo's user-facing messages: format_source_range
returns the source lines between two (line, column) positions with a marker
line under each that underlines the span, and get_instruction_source_311 does
this for a bytecode instruction's 3.11+ position data. Graph-break, error and
variable-tracker messages use them to point at user code.
"""

from __future__ import annotations

import dataclasses
import linecache
import sys
import textwrap
import traceback
import unicodedata
from typing import Any, cast, TYPE_CHECKING


if TYPE_CHECKING:
    import types

    from .bytecode_transformation import Instruction


# The following 3.11 source code functions are adapted from
# https://github.com/python/cpython/blob/v3.11.4/Lib/traceback.py
# in order to output source code corresponding to bytecode in 3.11+.
# We need our own versions since we want to support multiline expressions.
def _fix_offset(str: str, offset: int) -> int:
    """
    Convert byte offset `offset` of `str` into character offset.
    Byte offset is used for 3.11+ instruction column data.
    Takes things like unicode characters into consideration.

    Unchanged from CPython implementation.
    """
    as_utf8 = str.encode("utf-8")
    return len(as_utf8[:offset].decode("utf-8", errors="replace"))


def _expand_source_and_marker(source: str, marker: str) -> tuple[str, str]:
    expanded_source: list[str] = []
    expanded_marker: list[str] = []
    column = 0
    for index, char in enumerate(source):
        if char == "\t":
            width = 8 - column % 8
            expanded_source.append(" " * width)
        elif unicodedata.category(char) in {"Mn", "Me", "Cf"}:
            # Combining marks, variation selectors, and format characters
            # render in zero columns.
            width = 0
            expanded_source.append(char)
        else:
            width = 2 if unicodedata.east_asian_width(char) in {"W", "F"} else 1
            expanded_source.append(char)
        if index < len(marker):
            expanded_marker.append(marker[index] * width)
        column += width
    return "".join(expanded_source), "".join(expanded_marker)


@dataclasses.dataclass
class _Anchors:
    # inclusive
    left_end_lineno: int
    left_end_offset: int
    right_start_lineno: int
    # exclusive
    right_start_offset: int


def _extract_anchors_from_expr(segment: str) -> _Anchors | None:
    """
    Given source code `segment` corresponding to a bytecode
    instruction, determine:
        - for binary ops, the location of the binary op
        - for indexing, the location of the brackets.
    `segment` is expected to be a valid Python expression
    """
    import ast

    tree: Any | None = None
    try:
        # Without brackets, `segment` is parsed as a statement.
        # We expect an expression, so wrap `segment` in
        # brackets to handle multi-line expressions.
        tree = ast.parse("(\n" + segment + "\n)")
    except SyntaxError:
        return None
    if tree is None:
        raise AssertionError("ast.parse returned None unexpectedly")

    if len(tree.body) != 1:
        return None

    lines = segment.split("\n")

    # get character index given byte offset
    def normalize(lineno: int, offset: int) -> int:
        return _fix_offset(lines[lineno], offset)

    # Gets the next valid character index in `lines`, if
    # the current location is not valid. Handles empty lines.
    def next_valid_char(lineno: int, col: int) -> tuple[int, int]:
        while lineno < len(lines) and col >= len(lines[lineno]):
            col = 0
            lineno += 1
        if lineno >= len(lines):
            raise AssertionError(
                f"lineno {lineno} out of range (len(lines)={len(lines)})"
            )
        if col >= len(lines[lineno]):
            raise AssertionError(
                f"col {col} out of range (len(lines[{lineno}])={len(lines[lineno])})"
            )
        return lineno, col

    # Get the next valid character index in `lines`.
    def increment(lineno: int, col: int) -> tuple[int, int]:
        col += 1
        lineno, col = next_valid_char(lineno, col)
        if lineno >= len(lines):
            raise AssertionError(
                f"lineno {lineno} out of range (len(lines)={len(lines)})"
            )
        if col >= len(lines[lineno]):
            raise AssertionError(
                f"col {col} out of range (len(lines[{lineno}])={len(lines[lineno])})"
            )
        return lineno, col

    # Get the next valid character at least on the next line
    def nextline(lineno: int, col: int) -> tuple[int, int]:
        col = 0
        lineno += 1
        lineno, col = next_valid_char(lineno, col)
        if lineno >= len(lines):
            raise AssertionError(
                f"lineno {lineno} out of range (len(lines)={len(lines)})"
            )
        if col >= len(lines[lineno]):
            raise AssertionError(
                f"col {col} out of range (len(lines[{lineno}])={len(lines[lineno])})"
            )
        return lineno, col

    statement = tree.body[0]
    if isinstance(statement, ast.Expr):
        expr = statement.value
        if isinstance(expr, ast.BinOp):
            # ast gives locations for BinOp subexpressions, e.g.
            # ( left_expr ) + ( right_expr )
            #   left^^^^^       right^^^^^
            # -2 since end_lineno is 1-indexed and because we added an extra
            # bracket to `segment` when calling ast.parse
            cur_lineno = cast(int, expr.left.end_lineno) - 2
            if expr.left.end_col_offset is None:
                raise AssertionError("expr.left.end_col_offset must not be None")
            cur_col = normalize(cur_lineno, expr.left.end_col_offset)
            cur_lineno, cur_col = next_valid_char(cur_lineno, cur_col)

            # Heuristic to find the operator character.
            # The original CPython implementation did not look for ), \, or #,
            # leading to incorrect anchor location, e.g.
            # (x) + (y)
            # ~~^~~~~~~
            while (ch := lines[cur_lineno][cur_col]).isspace() or ch in ")\\#":
                if ch in "\\#":
                    cur_lineno, cur_col = nextline(cur_lineno, cur_col)
                else:
                    cur_lineno, cur_col = increment(cur_lineno, cur_col)

            # binary op is 1 or 2 characters long, on the same line
            right_col = cur_col + 1
            if (
                right_col < len(lines[cur_lineno])
                and not (ch := lines[cur_lineno][right_col]).isspace()
                and ch not in "\\#"
            ):
                right_col += 1
            # right_col can be invalid since it is exclusive

            return _Anchors(cur_lineno, cur_col, cur_lineno, right_col)
        elif isinstance(expr, ast.Subscript):
            # ast gives locations for value and slice subexpressions, e.g.
            # ( value_expr ) [ slice_expr ]
            #   value^^^^^     slice^^^^^
            # subscript^^^^^^^^^^^^^^^^^^^^
            # find left bracket (first '[' after value)
            left_lineno = cast(int, expr.value.end_lineno) - 2
            if expr.value.end_col_offset is None:
                raise AssertionError("expr.value.end_col_offset must not be None")
            left_col = normalize(left_lineno, expr.value.end_col_offset)
            left_lineno, left_col = next_valid_char(left_lineno, left_col)
            while lines[left_lineno][left_col] != "[":
                left_lineno, left_col = increment(left_lineno, left_col)
            # find right bracket (final character of expression)
            right_lineno = cast(int, expr.end_lineno) - 2
            if expr.end_col_offset is None:
                raise AssertionError("expr.end_col_offset must not be None")
            right_col = normalize(right_lineno, expr.end_col_offset)
            return _Anchors(left_lineno, left_col, right_lineno, right_col)
        elif isinstance(expr, ast.Call):
            # ( func_expr ) (args, kwargs)
            #   func^^^^^
            # call^^^^^^^^^^^^^^^^^^^^^^^^
            # find left bracket (first '(' after func)
            left_lineno = cast(int, expr.func.end_lineno) - 2
            if expr.func.end_col_offset is None:
                raise AssertionError("expr.func.end_col_offset must not be None")
            left_col = normalize(left_lineno, expr.func.end_col_offset)
            left_lineno, left_col = next_valid_char(left_lineno, left_col)
            while lines[left_lineno][left_col] != "(":
                left_lineno, left_col = increment(left_lineno, left_col)
            # find right bracket (final character of expression)
            right_lineno = cast(int, expr.end_lineno) - 2
            if expr.end_col_offset is None:
                raise AssertionError("expr.end_col_offset must not be None")
            right_col = normalize(right_lineno, expr.end_col_offset)
            return _Anchors(left_lineno, left_col, right_lineno, right_col)

    return None


def _is_expression_range(
    source_lines: list[str], col_offset: int, end_col_offset: int
) -> bool:
    import ast

    first = source_lines[0][_fix_offset(source_lines[0], col_offset) :]
    last = source_lines[-1][: _fix_offset(source_lines[-1], end_col_offset)]
    # Wrap in parentheses so continuation lines, comments, and indentation
    # inside a multiline expression do not trip the parser.
    segment = "\n".join([first, *source_lines[1:-1], last])
    try:
        ast.parse(f"({segment}\n)", mode="eval")
    except SyntaxError:
        return False
    return True


def format_source_range(
    filename: str,
    lineno: int | None,
    end_lineno: int | None = None,
    col_offset: int | None = None,
    end_col_offset: int | None = None,
    *,
    function_name: str = "<unknown>",
) -> str:
    if lineno is None:
        return ""

    last_lineno = end_lineno if end_lineno is not None else lineno
    source_lines = [
        linecache.getline(filename, current_lineno).rstrip()
        for current_lineno in range(lineno, last_lineno + 1)
    ]
    if not any(source_lines):
        return ""

    if (
        end_lineno is not None
        and end_lineno != lineno
        and col_offset is not None
        and end_col_offset is not None
        and not _is_expression_range(source_lines, col_offset, end_col_offset)
    ):
        # Python 3.11 gives statement-level instructions such as FOR_ITER a
        # range spanning the whole statement body. Only multiline expressions
        # are rendered as ranges.
        return source_lines[0]

    if (
        sys.version_info >= (3, 13)
        and end_lineno is not None
        and end_lineno != lineno
        and col_offset is not None
        and end_col_offset is not None
        and not any("\t" in line for line in source_lines)
    ):
        # Keep single-line ranges on Dynamo's manual path. The stdlib traceback
        # formatter is useful for multiline spans on 3.13+, but for single-line
        # spans it can emit version-specific mixed `~`/`^` markers or omit the
        # marker line entirely for comments.
        frame_summary = traceback.FrameSummary(
            filename,
            lineno,
            function_name,
            end_lineno=end_lineno,
            colno=col_offset,
            end_colno=end_col_offset,
        )
        result = traceback.format_list([frame_summary])[0]
        result = "\n".join(result.splitlines()[1:])
        source_lines_dedent = textwrap.dedent("\n".join(source_lines)).splitlines()
        if not source_lines_dedent:
            return result
        indent_len = len(source_lines[0]) - len(source_lines_dedent[0])
        indent = source_lines[0][:indent_len]
        return textwrap.indent(textwrap.dedent(result), indent)

    first_line = source_lines[0]
    if end_lineno is None or col_offset is None or end_col_offset is None:
        return first_line

    start_offset = _fix_offset(first_line, col_offset)
    segment = ""
    markers: list[str] = []

    if end_lineno == lineno:
        end_offset = _fix_offset(first_line, end_col_offset)
        segment = first_line[start_offset:end_offset]
        markers.append(" " * start_offset + "~" * (end_offset - start_offset))
    else:
        segment = first_line[start_offset:] + "\n"
        markers.append(" " * start_offset + "~" * (len(first_line) - start_offset))
        last_line = source_lines[-1]
        end_offset = _fix_offset(last_line, end_col_offset)
        for line in source_lines[1:-1]:
            segment += line + "\n"
            num_spaces = len(line) - len(line.lstrip())
            markers.append(" " * num_spaces + "~" * (len(line) - num_spaces))
        segment += last_line[:end_offset]
        num_spaces = len(last_line) - len(last_line.lstrip())
        markers.append(" " * num_spaces + "~" * (end_offset - num_spaces))

    anchors: _Anchors | None = None
    try:
        anchors = _extract_anchors_from_expr(segment)
    except AssertionError:
        pass

    if anchors is None:
        markers = [marker.replace("~", "^") for marker in markers]
    else:
        mutable_markers: list[list[str]] = [list(marker) for marker in markers]

        if anchors.left_end_lineno == 0:
            anchors.left_end_offset += start_offset
        if anchors.right_start_lineno == 0:
            anchors.right_start_offset += start_offset

        for marker_lineno in range(len(markers)):
            for col in range(len(mutable_markers[marker_lineno])):
                if marker_lineno < anchors.left_end_lineno:
                    continue
                if (
                    marker_lineno == anchors.left_end_lineno
                    and col < anchors.left_end_offset
                ):
                    continue
                if (
                    marker_lineno == anchors.right_start_lineno
                    and col >= anchors.right_start_offset
                ):
                    continue
                if marker_lineno > anchors.right_start_lineno:
                    continue
                if mutable_markers[marker_lineno][col] == "~":
                    mutable_markers[marker_lineno][col] = "^"

        markers = ["".join(marker) for marker in mutable_markers]

    result = ""
    for line, marker in zip(source_lines, markers):
        line, marker = _expand_source_and_marker(line, marker)
        result += line + "\n"
        result += marker + "\n"
    return result


def get_instruction_source_311(code: types.CodeType, inst: Instruction) -> str:
    """
    Python 3.11+ only. Returns lines of source code (from code object `code`)
    corresponding to `inst`'s location data, and underlines relevant code to `inst`.

    Example: CALL on `g`:
    f(g(
      ^^
        h(x)))
        ^^^^^

    We need our own implementation in < 3.13 since `format_frame_summary` in
    Python's `traceback` module doesn't handle multi-line expressions
    (and their anchor extraction code is not completely correct).
    """
    if not hasattr(inst, "positions"):
        raise AssertionError("inst must have a 'positions' attribute")
    if inst.positions is None:
        raise AssertionError("inst.positions must not be None")
    return format_source_range(
        code.co_filename,
        inst.positions.lineno,
        inst.positions.end_lineno,
        inst.positions.col_offset,
        inst.positions.end_col_offset,
        function_name=code.co_name,
    )
