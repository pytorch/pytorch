"""
The code generation for the ``autograd.Function`` that runs a compiled forward and
backward. Each function here takes metadata from the analysis, resolves what is known
at compile time, and returns one step of the forward or backward as a function with
straight-line code.
"""

import functools
import itertools
from collections.abc import Callable, Sequence
from typing import Any

import torch
from torch import Tensor
from torch._custom_class_base import CustomClassBase
from torch._dynamo.graph_bytecode_inputs import index_to_external_object_weakref
from torch._library.opaque_object import is_custom_class
from torch._prims_common import CUDARngStateHelper
from torch.fx.experimental._backward_state import BackwardState

from .. import config
from ._runtime_tangents import process_runtime_tangent
from .codegen import _codegen_normalize_as_list, PySourceBuilder
from .schemas import (
    MutationType,
    OutputType,
    SubclassMeta,
    TensorAlias,
    ViewAndMutationMeta,
)
from .subclass_utils import runtime_unwrap_tensor_subclasses, wrap_tensor_subclasses
from .utils import (
    import_async_collective_tensor_type,
    mark_dynamo_propagated_dynamic_indices,
)


def _unwrap_no_symints(args: list[Any]) -> list[Any]:
    return runtime_unwrap_tensor_subclasses(args, append_symints=False)


def _codegen_backward_prologue(
    fw_metadata: ViewAndMutationMeta,
    maybe_subclass_meta: SubclassMeta | None,
    codegen_unwrap_fn: Callable[..., Any] | None,
) -> Callable[..., Any]:
    num_mutated_runtime_inps = fw_metadata.num_mutated_inp_runtime_indices
    num_outputs = fw_metadata.num_outputs
    num_intermediate_bases = fw_metadata.num_intermediate_bases
    expected_grad_outs = num_outputs + num_mutated_runtime_inps + num_intermediate_bases
    deterministic = fw_metadata.deterministic
    num_backward_tokens = fw_metadata.num_backward_tokens
    is_rng_op_functionalized = fw_metadata.is_rng_op_functionalized
    has_subclass = maybe_subclass_meta is not None
    has_mutations_in_bw = bool(
        fw_metadata.indices_of_inputs_that_requires_grad_with_mutations_in_bw
    )
    input_info = fw_metadata.input_info

    inp_surviving: list[int] = []
    for i, info_idx in enumerate(fw_metadata.mutated_inp_runtime_indices):
        if input_info[info_idx].mutates_data and input_info[info_idx].requires_grad:
            inp_surviving.append(i)

    out_surviving: list[int] = []
    for i, info in enumerate(fw_metadata.output_info):
        if (
            info.output_type
            in [
                OutputType.non_alias,
                OutputType.unsafe_view_alias,
                OutputType.custom_function_view,
            ]
            and issubclass(info.raw_type, torch.Tensor)
            and info.requires_grad_for_backward
        ):
            out_surviving.append(num_mutated_runtime_inps + i)

    intermediate_start = num_mutated_runtime_inps + num_outputs
    all_surviving = (
        inp_surviving
        + out_surviving
        + list(range(intermediate_start, expected_grad_outs))
    )
    num_flat_bw_args_with_grads = len(all_surviving)

    buf = PySourceBuilder(
        "_backward_prologue",
        args="ctx_saved_tensors, ctx_symints, ctx_opaque_objects, flat_args",
        artifact_name="backward_prologue",
    )
    buf.bind(torch=torch)

    with buf.indent():
        buf.writeline("stack = torch._C._functorch.peek_interpreter_stack()")
        buf.writeline(
            "torch._check(stack is None, lambda: ("
            "\"It looks like you're trying to call a compiled backward "
            'function within vmap/grad/vjp, "'
            " \"which isn't supported. Try wrapping vmap inside "
            'torch.compile, or skip compiling the "'
            ' "backward function."),)'
        )

        if deterministic is not None and not deterministic:
            buf.writeline("_gd = torch.are_deterministic_algorithms_enabled()")
            buf.writeline(
                "torch._check(not _gd, lambda: ("
                "'This compiled backward function is being run with '"
                " 'torch.use_deterministic_algorithms(True), '"
                " 'but it was previously generated during the forward function"
                " while '"
                " 'torch.use_deterministic_algorithms(False) was set.'))"
            )

        buf.writeline(f"if len(flat_args) != {expected_grad_outs}:")
        with buf.indent():
            buf.writeline(
                f"raise AssertionError("
                f"f'expected {expected_grad_outs} grad_outs, "
                f"got {{len(flat_args)}}')"
            )

        if all_surviving:
            items = ", ".join(f"flat_args[{i}]" for i in all_surviving)
            buf.writeline(f"_bw_grads = [{items}]")
        else:
            buf.writeline("_bw_grads = []")

        buf.writeline("if isinstance(flat_args, list):")
        with buf.indent():
            buf.writeline("flat_args.clear()")

        buf.writeline("_n_saved = len(ctx_saved_tensors)")

        parts = [
            "*ctx_symints",
            "*ctx_saved_tensors",
            "*ctx_opaque_objects",
            "*_bw_grads",
        ]
        if num_backward_tokens > 0:
            parts.append(f"*([None] * {num_backward_tokens})")
        if is_rng_op_functionalized:
            buf.bind(_get_rng_state_=CUDARngStateHelper.get_torch_state_as_tuple)
            parts.append("*_get_rng_state_()")
        buf.writeline(f"all_args = [{', '.join(parts)}]")
        buf.writeline("del ctx_saved_tensors")

        buf.writeline("_ts = len(ctx_symints) + _n_saved + len(ctx_opaque_objects)")
        buf.writeline(f"_te = _ts + {num_flat_bw_args_with_grads}")

        buf.bind(
            _process_tangent_=process_runtime_tangent,
            _tangent_metas_=fw_metadata.subclass_tangent_meta,
            _tangent_descs_=fw_metadata.traced_tangents_descs,
            _compile_id_=fw_metadata.compile_id_str,
            _stack_traces_=fw_metadata.tangent_source_stack_traces or (),
        )

        if has_subclass:
            buf.bind(_chain_=itertools.chain.from_iterable)

            buf.writeline("_tangents = all_args[_ts:_te]")
            buf.writeline(
                f"if len(_tangents) != {len(fw_metadata.subclass_tangent_meta)}:"
            )
            with buf.indent():
                buf.writeline(
                    "raise RuntimeError("
                    "'The grad inputs should be same number as forward output tangents')"
                )
            buf.writeline(
                "_fpt = list(_chain_("
                "_process_tangent_(t, m, idx, desc, _compile_id_, "
                "_stack_traces_[idx] if _stack_traces_ else None)[1] "
                "for idx, (t, m, desc) in enumerate("
                "zip(_tangents, _tangent_metas_, _tangent_descs_))))"
            )

            if codegen_unwrap_fn is not None:
                buf.bind(_unwrap_=codegen_unwrap_fn)
            else:
                buf.bind(_unwrap_=_unwrap_no_symints)
            buf.writeline(
                "all_args = _unwrap_(all_args[:_ts]) + _fpt + _unwrap_(all_args[_te:])"
            )
        elif num_flat_bw_args_with_grads > 0:
            buf.writeline(f"for j in range({num_flat_bw_args_with_grads}):")
            with buf.indent():
                buf.writeline("_i = _ts + j")
                buf.writeline(
                    "all_args[_i] = _process_tangent_(all_args[_i], "
                    "_tangent_metas_[j], j, _tangent_descs_[j], _compile_id_, "
                    "_stack_traces_[j] if _stack_traces_ else None)[0]"
                )

        if has_mutations_in_bw:
            buf.writeline("if torch.is_grad_enabled():")
            with buf.indent():
                buf.writeline(
                    "raise RuntimeError("
                    "'aot_autograd does not support input mutations with "
                    "requires_grad in backward for create_graph=True')"
                )

        buf.writeline("return all_args")

    return buf.build()


def _codegen_backward_epilogue(
    fw_metadata: ViewAndMutationMeta,
    maybe_subclass_meta: SubclassMeta | None,
    codegen_wrap_fn: Callable[..., Any] | None,
) -> Callable[..., Any]:
    num_bw_tokens = fw_metadata.num_backward_tokens
    is_rng = fw_metadata.is_rng_op_functionalized
    has_subclass = maybe_subclass_meta is not None

    if has_subclass:
        args = "out, make_subclass_override=None"
    else:
        args = "out"
    buf = PySourceBuilder(
        "_backward_epilogue", args=args, artifact_name="backward_epilogue"
    )

    with buf.indent():
        if num_bw_tokens > 0:
            buf.writeline(f"out = out[:-{num_bw_tokens}]")

        if is_rng:
            if fw_metadata.num_outputs_rng_offset != 1:
                raise AssertionError(
                    f"expected num_outputs_rng_offset == 1, got {fw_metadata.num_outputs_rng_offset}"
                )
            buf.bind(_set_offset_=CUDARngStateHelper.set_new_offset)
            buf.writeline("_oi = len(out) - 1")
            buf.writeline("_set_offset_(out[_oi])")
            buf.writeline("out = out[:_oi] + out[_oi + 1:]")

        buf.writeline("out = tuple(out)")

        if has_subclass:
            buf.bind(_wrap_subclasses_=wrap_tensor_subclasses)
            if (
                maybe_subclass_meta.grad_input_metas is None
            ):  # pyrefly: ignore [missing-attribute]
                raise AssertionError("grad_input_metas must not be None")
            buf.bind(
                _grad_input_metas_=maybe_subclass_meta.grad_input_metas
            )  # pyrefly: ignore [missing-attribute]
            if codegen_wrap_fn is not None:
                buf.bind(_wrap_=codegen_wrap_fn)
                buf.writeline("if make_subclass_override is None:")
                with buf.indent():
                    buf.writeline("return _wrap_(out)")
            buf.writeline(
                "return _wrap_subclasses_(out, "
                "subclass_metas=_grad_input_metas_, "
                "included_subclass_symints=True, is_runtime=True, "
                "make_subclass_override=make_subclass_override)"
            )
        else:
            buf.writeline("return out")

    return buf.build()


def _codegen_compiled_forward(
    fw_metadata: ViewAndMutationMeta,
    backward_state_indices: list[int],
    disable_amp: bool,
    num_rng: int,
) -> Callable[..., Any]:
    buf = PySourceBuilder(
        "_compiled_forward",
        args="ctx, args, _rng_add_, _save_, _finalize_, _compiled_fw_",
        artifact_name="compiled_function_forward",
    )
    buf.bind(torch=torch, BackwardState=BackwardState)

    with buf.indent():
        if backward_state_indices:
            idx = backward_state_indices[0]
            buf.writeline(f"_bw_state = args[{idx}]")
            buf.writeline("if not isinstance(_bw_state, BackwardState):")
            with buf.indent():
                buf.writeline(
                    "raise AssertionError("
                    "f'expected BackwardState, got {type(_bw_state)}')"
                )
            buf.writeline("ctx._compiled_autograd_backward_state = _bw_state")

        if num_rng > 0:
            buf.writeline("args = _rng_add_(ctx, args)")

        if disable_amp:
            buf.bind(_DisableAutocast_=torch._C._DisableAutocast)
            buf.writeline("with _DisableAutocast_():")
            with buf.indent():
                buf.writeline("fw_outs = _compiled_fw_(list(args))")
                _codegen_normalize_as_list(buf, "fw_outs", indent_level=2)
        else:
            buf.writeline("fw_outs = _compiled_fw_(list(args))")
            _codegen_normalize_as_list(buf, "fw_outs", indent_level=1)

        # Under cudagraphs the compiled forward returns a static copy of an input
        # it reads, so save the caller's tensor for inputs the backward writes to.
        if fw_metadata.saved_tensor_inputs_mutated_in_bw:
            start = fw_metadata.tensors_saved_for_backwards_slice.start
            for k, i in fw_metadata.saved_tensor_inputs_mutated_in_bw.items():
                buf.writeline(f"fw_outs[{start + k}] = args[{i}]")

        # Defer materialization until _saved_tensors_for_backward can see
        # which output gradients the engine actually supplied.
        if any(outputs for _, outputs in fw_metadata.saved_tensor_grad_masks.values()):
            buf.writeline("ctx.set_materialize_grads(False)")
        buf.writeline("_save_(ctx, fw_outs, args)")
        buf.writeline("return _finalize_(ctx, fw_outs)")

    return buf.build()


def _codegen_save_from_forward(fw_metadata: ViewAndMutationMeta) -> Callable[..., Any]:
    """Codegen'd _AutogradSavedState.save_from_forward with the saved-output slices
    and per-tensor detach decisions resolved at compile time."""
    from .runtime_wrappers import (
        _maybe_detach_with_input_version_counter,
        _saved_input_paths,
    )
    from .subclass_codegen import _safe_attr_access

    def slice_src(s: slice) -> str:
        start = "" if s.start is None else s.start
        stop = "" if s.stop is None else s.stop
        return f"{start}:{stop}"

    vc_slice = fw_metadata.tensors_saved_for_backwards_with_vc_check_slice
    no_vc_slice = fw_metadata.tensors_saved_for_backwards_no_vc_check_slice
    symints_slice = fw_metadata.symints_saved_for_backwards_slice
    opaque_slice = fw_metadata.opaque_objects_saved_for_backwards_slice
    is_graph_input = fw_metadata.saved_tensor_is_graph_input
    num_no_vc_check = fw_metadata.num_tensors_saved_with_no_vc_check
    if num_no_vc_check is None:
        raise AssertionError("num_tensors_saved_with_no_vc_check must not be None")
    num_vc_check = len(is_graph_input) - num_no_vc_check
    paths = _saved_input_paths(fw_metadata)

    buf = PySourceBuilder(
        "_save_from_forward",
        args="ctx, fw_outs, graph_inputs",
        artifact_name="compiled_function_save_from_forward",
    )
    buf.bind(
        torch=torch,
        is_custom_class=is_custom_class,
        CustomClassBase=CustomClassBase,
        _mark_dynamic_=mark_dynamo_propagated_dynamic_indices,
    )

    with buf.indent():
        buf.writeline(f"_symints = fw_outs[{slice_src(symints_slice)}]")
        buf.writeline(f"_opaque = fw_outs[{slice_src(opaque_slice)}]")
        if config.debug_assert:
            buf.writeline(f"_vc = fw_outs[{slice_src(vc_slice)}]")
            buf.writeline(f"_no_vc = fw_outs[{slice_src(no_vc_slice)}]")
            checks = (
                ("_vc", "isinstance(x, torch.Tensor)", "tensors_saved_with_vc_check to be Tensors"),
                ("_no_vc", "isinstance(x, torch.Tensor)", "tensors_saved_no_vc_check to be Tensors"),
                ("_symints", "isinstance(x, (int, float, torch.SymInt, torch.SymFloat))", "symint_outs to be int/float/SymInt/SymFloat"),
                ("_opaque", "is_custom_class(type(x)) or isinstance(x, CustomClassBase)", "opaque_object_outs to be opaque types"),
            )  # fmt: skip
            for name, cond, expected in checks:
                buf.writeline(f"if not all({cond} for x in {name}):")
                with buf.indent():
                    buf.writeline(
                        f"raise AssertionError(f'expected all {expected}, "
                        f"got types: {{[type(x) for x in {name}]}}')"
                    )

        # See Note [Detaching saved tensors in AOTAutograd]
        if paths:
            buf.bind(_detach_with_counter_=_maybe_detach_with_input_version_counter)
        names = []
        for i, graph_input in enumerate(is_graph_input):
            name = f"_t{i}"
            names.append(name)
            # Saved tensors with and without VC checks are contiguous; see
            # ViewAndMutationMeta.tensors_saved_for_backwards_slice
            buf.writeline(f"{name} = fw_outs[{fw_metadata.num_forward + i}]")
            path = paths.get(i)
            if path == "data":
                buf.writeline(f"{name} = {name}.data")
            elif path is not None:
                arg_idx, attrs = path
                input_expr = f"graph_inputs[{arg_idx}]"
                for attr in attrs:
                    input_expr = _safe_attr_access(input_expr, attr)
                if i >= num_vc_check:
                    value = input_expr if graph_input else f"{name}.detach()"
                    buf.writeline(f"{name} = {value}")
                    if graph_input and path in fw_metadata.act_input_paths:
                        # Forward waited on ACT inputs. The same path may
                        # receive an ordinary tensor on a later call.
                        buf.bind(_ACT_=import_async_collective_tensor_type())
                        buf.writeline(f"if isinstance({name}, _ACT_):")
                        with buf.indent():
                            buf.writeline(f"{name} = {name}.elem")
                    continue
                buf.writeline(f"_input = {input_expr}")
                buf.writeline(f"if {name} is not _input:")
                with buf.indent():
                    buf.writeline(f"{name} = _detach_with_counter_({name}, _input)")
            if not graph_input:
                buf.writeline(f"if {name}._is_view():")
                with buf.indent():
                    buf.writeline(f"{name} = {name}.detach()")

        for idx, dims in fw_metadata.dynamic_saved_tensors_idxs.items():
            dims_name = buf.bind_value("_dyn_dims", dims)
            buf.writeline(f"_mark_dynamic_({names[idx]}, {dims_name})")

        buf.writeline(f"ctx.save_for_backward({', '.join(names[:num_vc_check])})")
        buf.writeline(f"ctx._tensors_no_vc_check = [{', '.join(names[num_vc_check:])}]")
        buf.writeline("ctx.symints = _symints")
        buf.writeline("ctx.opaque_objects = _opaque")

    return buf.build()


def _snapshot_external_objects(ctx: Any) -> None:
    """Snapshot the external object registry onto ctx for backward restore."""
    # Empty dict is common (for backward passes), short circuit.
    if index_to_external_object_weakref:
        ctx._external_objects = {
            k: r
            for k, ref in enumerate(index_to_external_object_weakref)
            if (r := ref()) is not None
        }


def _codegen_finalize_forward(
    fw_metadata: ViewAndMutationMeta,
) -> Callable[[Any, Sequence[Any]], tuple[Any, ...]]:
    """Codegen for CompiledFunction.forward: emit straight-line TensorAlias
    wrapping, _unsafe_view, and non-differentiable output collection with
    all indices resolved at compile time."""
    num_mutated_runtime_inps = fw_metadata.num_mutated_inp_runtime_indices
    num_outputs = fw_metadata.num_outputs
    num_outputs_aliased = fw_metadata.num_outputs_aliased

    buf = PySourceBuilder(
        "_transform_raw_returns",
        args="raw_returns",
        artifact_name="compiled_fn_wrapper",
    )
    buf.bind(TensorAlias=TensorAlias, torch=torch, Tensor=Tensor)

    with buf.indent():
        # Wrap all autograd.Function.forward() outputs that are aliases
        # so that autograd.Function doesn't treat them as tensors
        for i, idx in enumerate(fw_metadata.mutated_inp_runtime_indices):
            info = fw_metadata.input_info[idx]
            if info.mutates_metadata and not info.mutates_data:
                buf.writeline(f"raw_returns[{i}] = TensorAlias(raw_returns[{i}])")

        # detach() removes view metadata while sharing the version counter
        # with tensors saved for backward. _unsafe_view would lose that check.
        # The custom Function attaches its backward edge after forward returns.
        for idx in fw_metadata.detach_in_forward_indices:
            ri = num_mutated_runtime_inps + idx
            buf.writeline(f"raw_returns[{ri}] = raw_returns[{ri}].detach()")

        if fw_metadata.num_unsafe_view_outputs > 0:
            for idx in fw_metadata.unsafe_view_out_indices:
                ri = num_mutated_runtime_inps + idx
                buf.writeline(f"_o = raw_returns[{ri}]")
                buf.writeline(
                    f"raw_returns[{ri}] = torch.ops.aten._unsafe_view(_o, _o.shape)"
                )

        if num_outputs_aliased > 0:
            for idx in fw_metadata.aliased_out_indices:
                ri = num_mutated_runtime_inps + idx
                buf.writeline(f"raw_returns[{ri}] = TensorAlias(raw_returns[{ri}])")

        # Non-differentiable output collection: build a list of specific indices
        # at compile time rather than iterating at runtime.
        # invariant: intermediate bases always require gradients, so we don't have to
        # consider marking them as non-differentiable.
        _non_diff_indices: list[int] = []
        _returns_meta = [
            x
            for x in fw_metadata.input_info
            if x.mutation_type == MutationType.MUTATED_OUT_GRAPH
        ] + list(fw_metadata.output_info)
        for i, meta in enumerate(_returns_meta):
            if i < num_mutated_runtime_inps + num_outputs and not meta.requires_grad:
                _non_diff_indices.append(i)
        if _non_diff_indices:
            checks = " + ".join(
                f"([raw_returns[{i}]] if isinstance(raw_returns[{i}], Tensor) else [])"
                for i in _non_diff_indices
            )
            buf.writeline(f"non_diff = {checks}")
        else:
            buf.writeline("non_diff = []")
        buf.writeline("return non_diff")

    _codegen_transform_raw_returns: Callable[..., list[Any]] = buf.build()  # type: ignore[assignment]
    # Config variable resolution is expensive; get it off the hot path.
    do_debug_assert = config.debug_assert
    num_forward_returns = fw_metadata.num_forward_returns

    def finalize_forward(ctx: Any, fw_outs: Any) -> tuple[Any, ...]:
        raw_returns = list(fw_outs[:num_forward_returns])
        fw_outs_not_requiring_grad = _codegen_transform_raw_returns(raw_returns)
        if do_debug_assert:
            if num_outputs_aliased > 0:
                intermediates_raw = raw_returns[
                    num_mutated_runtime_inps + num_outputs :
                ]
                if any(isinstance(x, TensorAlias) for x in intermediates_raw):
                    raise AssertionError("expected no TensorAlias in intermediates_raw")
        if fw_outs_not_requiring_grad:
            ctx.mark_non_differentiable(*fw_outs_not_requiring_grad)
        ctx._materialize_non_diff_grads = False
        _snapshot_external_objects(ctx)

        return tuple(raw_returns)

    return finalize_forward


def _codegen_compiled_backward(
    num_rng: int,
    num_tensors_no_vc_check: int | None,
    inputs_require_grad: bool,
    grad_masks: dict[int, tuple[int, int]] | None = None,
) -> Callable[..., Any]:
    buf = PySourceBuilder(
        "_compiled_backward",
        args="_flat_args_, _ctx_, _prologue_,"
        " _rng_add_, _impl_, _epilogue_, _double_bw_",
        artifact_name="compiled_function_backward",
    )
    buf.bind(torch=torch, functools=functools)

    with buf.indent():
        buf.writeline(
            "if len(_flat_args_) != 1 or not isinstance(_flat_args_[0], list):"
        )
        with buf.indent():
            buf.writeline(
                "raise AssertionError("
                "'Compiled backward expects grads as a single mutable list '"
                " f'argument, but got {len(_flat_args_)} args. '"
                " 'Grads must be passed as [grad0, grad1, ...] to allow '"
                " 'freeing individual grads mid-backward.')"
            )
        buf.writeline("grad_args = _flat_args_[0]")
        buf.writeline("del _flat_args_")

        saved = "_ctx_.saved_tensors"
        if grad_masks:

            def indices(mask: int) -> tuple[int, ...]:
                bits: list[int] = []
                while mask:
                    bits.append((mask & -mask).bit_length() - 1)
                    mask &= mask - 1
                return tuple(bits)

            dependencies = {
                slot: (indices(inputs), indices(outputs))
                for slot, (inputs, outputs) in grad_masks.items()
            }
            buf.bind(_dependencies_=dependencies)
            saved = "_ctx_._saved_tensors_for_backward(_dependencies_, grad_args)"
        if num_tensors_no_vc_check is not None and num_tensors_no_vc_check > 0:
            saved = f"(*{saved}, *_ctx_._tensors_no_vc_check)"
        buf.writeline(f"_saved = {saved}")

        buf.writeline(
            "all_args = _prologue_(_saved, _ctx_.symints,"
            " _ctx_.opaque_objects, grad_args)"
        )
        buf.writeline("del _saved")

        if num_rng > 0:
            buf.writeline("_rng_add_(_ctx_, all_args)")

        buf.writeline("def impl_fn(double_ctx=None):")
        with buf.indent():
            buf.writeline("out = _impl_(_ctx_, all_args)")
            buf.writeline("return _epilogue_(out)")

        buf.writeline(
            "if (torch._C._is_key_in_tls('context')"
            " and (_cc := torch._C._get_obj_in_tls('context')) is not None):"
        )
        with buf.indent():
            buf.writeline("impl_fn = functools.partial(_cc.copy().run, impl_fn)")

        if inputs_require_grad:
            buf.writeline("if torch.is_grad_enabled():")
        else:
            buf.writeline(
                "_ng = torch.is_grad_enabled() and any("
                "t.requires_grad for t in all_args if isinstance(t, torch.Tensor))"
            )
            buf.writeline("if _ng:")
        with buf.indent():
            buf.writeline("return _double_bw_(_ctx_, impl_fn, all_args)")
        buf.writeline("return impl_fn()")

    return buf.build()
