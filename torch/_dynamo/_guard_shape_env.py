"""
The shape guards of a compiled frame, which ``GuardBuilder.SHAPE_ENV``
(``torch/_dynamo/guards.py``) installs: ``produce_shape_guard_code_parts`` asks
the ShapeEnv for their Python, verbose and C++ code, and
``cpp_shape_guard_source`` writes the C++ function that checks them all at once.
"""

from __future__ import annotations

import logging
import textwrap
from typing import cast, TYPE_CHECKING

import torch
from torch._dynamo import config
from torch._dynamo.source import TensorProperty, TensorPropertySource
from torch.fx.experimental.symbolic_shapes import EqualityConstraint


if TYPE_CHECKING:
    from collections.abc import Callable

    from sympy import Symbol

    from torch._dynamo.output_graph import OutputGraphCommon
    from torch._guards import Source
    from torch.fx.experimental.symbolic_shapes import (
        _CppShapeGuardsHelper,
        _ShapeGuardsHelper,
    )


# Its message was logged by guards.py before it moved here.
log = logging.getLogger("torch._dynamo.guards")


def produce_shape_guard_code_parts(
    output_graph: OutputGraphCommon, source_ref: Callable[[Source], str]
) -> tuple[_ShapeGuardsHelper, _ShapeGuardsHelper, _CppShapeGuardsHelper | None, bool]:
    """The Python, verbose and C++ code of the shape guards, and whether they
    must be checked in Python. Freezes the ShapeEnv unless exporting."""
    from torch._dynamo.output_graph import OutputGraphCommon

    cpp_code_parts = None
    if not isinstance(output_graph, OutputGraphCommon):
        raise AssertionError(f"Expected OutputGraphCommon, got {type(output_graph)}")
    if output_graph.shape_env is None:
        raise AssertionError("output_graph.shape_env must not be None")
    fs = output_graph.shape_env.tracked_fakes or []
    input_contexts = [a.symbolic_context for a in fs]

    def get_sources(t_id: int, dim: int) -> list[Source]:
        # Looks up base sources mapped to a tensor id and uses them to create
        # sources for the corresponding tensor dimension.
        return [
            TensorPropertySource(source, TensorProperty.SIZE, dim)
            # pyrefly: ignore [missing-attribute]
            for source in output_graph.tracked_fakes_id_to_source[t_id]
        ]

    if output_graph.export_constraints:
        names: dict[str, tuple[int, int]] = {}
        source_pairs: list[tuple[Source, Source]] = []
        derived_equalities: list[  # type: ignore[type-arg]
            # pyrefly: ignore [implicit-any]
            tuple[Source, Source | Symbol, Callable]
        ] = []
        phantom_symbols: dict[str, Symbol] = {}
        relaxed_sources: set[Source] = set()
        for constraint in output_graph.export_constraints:  # type: ignore[attr-defined]
            if constraint.t_id in output_graph.tracked_fakes_id_to_source:
                torch.export.dynamic_shapes._process_equalities(
                    constraint,
                    get_sources,
                    output_graph.shape_env,
                    names,
                    source_pairs,
                    derived_equalities,
                    phantom_symbols,
                    relaxed_sources,
                )
            else:
                log.warning("Untracked tensor used in export constraints")
        equalities_inputs = EqualityConstraint(
            source_pairs=source_pairs,
            derived_equalities=derived_equalities,
            phantom_symbols=list(phantom_symbols.values()),
            relaxed_sources=relaxed_sources,
            warn_only=False,
        )
    else:
        equalities_inputs = None

    def _get_code_parts(langs: tuple[str, ...]) -> list[_ShapeGuardsHelper]:
        # pyrefly: ignore [missing-attribute]
        return output_graph.shape_env.produce_guards_verbose(
            [a.fake for a in fs],  # type: ignore[misc]
            [a.source for a in fs],
            input_contexts=input_contexts,  # type: ignore[arg-type]
            equalities_inputs=equalities_inputs,
            source_ref=source_ref,
            # Export keeps static.
            # pyrefly: ignore [missing-attribute]
            ignore_static=(not output_graph.export),
            langs=langs,
        )

    if config.enable_cpp_symbolic_shape_guards:
        try:
            # For exporting we need the python code parts
            python_code_parts, verbose_code_parts, cpp_code_parts = _get_code_parts(
                ("python", "verbose_python", "cpp")
            )  # type: ignore[assignment]
            python_fallback = False
        except OverflowError:
            # Cannot use int64_t
            python_fallback = True
            python_code_parts, verbose_code_parts = _get_code_parts(
                ("python", "verbose_python")
            )
    else:
        python_fallback = True
        python_code_parts, verbose_code_parts = _get_code_parts(
            ("python", "verbose_python")
        )

    # When exporting, we may work with the shape constraints some more in
    # postprocessing, so don't freeze yet
    if not output_graph.export:
        output_graph.shape_env.freeze()
    cpp_code_parts = cast("_CppShapeGuardsHelper | None", cpp_code_parts)
    return python_code_parts, verbose_code_parts, cpp_code_parts, python_fallback


def cpp_shape_guard_source(
    code_parts: list[str],
    int_source_to_symbol: list[tuple[Source, str]],
    float_source_to_symbol: list[tuple[Source, str]],
) -> str:
    int_symbols_str = ", ".join(
        f"{symbol} = int_values[{i}]"
        for i, (_, symbol) in enumerate(int_source_to_symbol)
    )
    float_symbols_str = ", ".join(
        f"{symbol} = float_values[{i}]"
        for i, (_, symbol) in enumerate(float_source_to_symbol)
    )

    if int_symbols_str:
        int_symbols_str = f"int64_t {int_symbols_str};"
    if float_symbols_str:
        float_symbols_str = f"double {float_symbols_str};"

    func_str = textwrap.dedent(
        f"""
    #include <algorithm>
    #include <cstdint>
    #include <cmath>
    #include <c10/util/generic_math.h>

    #if defined(_MSC_VER)
    #  define EXTERN_DLL_EXPORT extern "C" __declspec(dllexport)
    #else
    #  define EXTERN_DLL_EXPORT extern "C"
    #endif

    EXTERN_DLL_EXPORT int8_t guard(int64_t *int_values, double *float_values) {{
      {int_symbols_str}
      {float_symbols_str}
      return ({") && (".join(code_parts)});
    }}
    """
    )
    return func_str
