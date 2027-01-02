"""
This module is one of the analysis modules - it takes as input a function or graph
and some preexisting properties, and returns some data that is useful for deciding
how to further proceed with compilation or construct runtime wrappers.

In particular, the following analyses are provided:
1. Refine the view and mutation metadata collected previously - removing duplicate
   inputs or mapping views to their bases.
2. We also analyze the function signature for export graphs.
"""

import contextlib
import itertools
from collections.abc import Sequence
from typing import Any

import torch
import torch.utils._pytree as pytree
from torch import Tensor
from torch._C._dynamo.guards import (
    compute_overlapping_tensor_groups,
    compute_overlapping_tensors,
)
from torch._dynamo.source import (
    ConstantSource,
    GlobalSource,
    is_from_global_source,
    is_from_local_source,
)
from torch._environment import is_fbcode
from torch._functorch._aot_autograd.schemas import PlainTensorMeta
from torch._guards import ChainedSource, Source, StorageOverlap, StorageOverlapPartition
from torch._prims_common import compute_required_storage_length
from torch._subclasses.fake_tensor import unset_fake_temporarily
from torch._subclasses.functional_tensor import FunctionalTensor
from torch.fx.experimental.symbolic_shapes import (
    guarding_hint_or_throw,
    GuardOnDataDependentSymNode,
    has_free_unbacked_symbols,
    is_concrete_int,
    is_nested_int,
)
from torch.multiprocessing.reductions import StorageWeakRef

from .collect_metadata_analysis import coerce_tangent_and_suggest_memory_format
from .descriptors import AOTInput, InputMutationAOTOutput, TangentAOTInput
from .schemas import (
    AOTConfig,
    BackwardSignature,
    GraphSignature,
    InputAliasInfo,
    MemoryFormatMeta,
    MutationType,
    OutputAliasInfo,
    OutputType,
    ViewAndMutationMeta,
)
from .utils import strict_zip


zip = strict_zip


# The only output types whose base_idx is an index into the graph inputs. The
# alias_of_intermediate* types index into graph intermediates or user outputs
# instead, so input renumbering must skip them. See OutputAliasInfo.base_idx.
INPUT_ALIAS_TYPES = (OutputType.alias_of_input, OutputType.is_input)


def _use_storage_overlap_partition_guard() -> bool:
    """
    Killswitch for the StorageOverlapPartition guard. When off, only aliased
    mutated inputs under dynamic shapes are guarded, with the older
    StorageOverlap guard, and static-shape graphs get no overlap guard. Inputs
    mutated only in the backward then get neither a guard nor the retrace that
    builds their synthetic bases. It is part of the AOTAutogradCache key.
    """
    from torch._utils_internal import justknobs_check

    return justknobs_check(
        "pytorch/compiler:aot_autograd_storage_overlap_partition_guard"
    )


def _is_symbolic(tensors: list[Tensor]) -> bool:
    # A tensor can have symbolic sizes and strides that all read back as ints,
    # and the static analysis can't call numel() on it.
    return any(
        t._has_symbolic_sizes_strides
        or any(
            isinstance(x, torch.SymInt)
            for x in (*t.shape, *t.stride(), t.storage_offset())
        )
        for t in tensors
    )


def _prepare_overlap_analysis(
    aot_config: AOTConfig, tensors: list[Tensor], symbolic: bool
) -> tuple[list[Tensor], bool, contextlib.AbstractContextManager[None]]:
    """
    The tensors and symbolic flag to run the overlap analysis with, and the
    context to run it in. Shape guards are suppressed only when Dynamo sources
    are available, and then if any tensor is symbolic, the tensors are
    replaced by their hinted layouts where possible (see _hinted_views).
    """
    tracing_context = torch._guards.TracingContext.try_get()
    if tracing_context is None:
        return tensors, symbolic, contextlib.nullcontext()
    if tracing_context.fake_mode is None:
        raise AssertionError("tracing_context.fake_mode must not be None")
    if not aot_config.aot_autograd_arg_pos_to_source:
        return tensors, symbolic, contextlib.nullcontext()
    shape_env = tracing_context.fake_mode.shape_env
    if shape_env is None:
        return tensors, symbolic, contextlib.nullcontext()
    if symbolic:
        hinted = _hinted_views(tensors)
        if hinted is not None:
            tensors, symbolic = hinted, False
    return tensors, symbolic, shape_env.suppress_guards()


def remove_dupe_metadata(
    m: ViewAndMutationMeta,
    keep_arg_mask: list[bool],
    add_dupe_map: list[int],
) -> ViewAndMutationMeta:
    if len(m.input_info) != len(keep_arg_mask):
        raise AssertionError(
            f"len(m.input_info)={len(m.input_info)} != len(keep_arg_mask)={len(keep_arg_mask)}"
        )
    # Easy invariant: the first argument should never be a dupe (it will be kept)
    if len(keep_arg_mask) == 0 or not keep_arg_mask[0]:
        raise AssertionError(
            "keep_arg_mask must be non-empty and keep_arg_mask[0] must be True"
        )

    # Filter dupe'd mutated inputs out of traced_tangents
    num_data_mutations = len([x for x in m.input_info if x.mutates_data])
    other_traced_tangents = m.traced_tangents[num_data_mutations:]
    inp_traced_tangents = m.traced_tangents[:num_data_mutations]
    other_traced_tangents_descs = m.traced_tangents_descs[num_data_mutations:]
    inp_traced_tangents_descs = m.traced_tangents_descs[:num_data_mutations]
    filtered_inp_traced_tangents = [
        # See Note [Tangents memory format]
        x
        for i, x in enumerate(inp_traced_tangents)
        if keep_arg_mask[m.mutated_inp_runtime_indices[i]]
    ]
    filtered_inp_traced_tangents_descs = [
        x_desc
        for i, x_desc in enumerate(inp_traced_tangents_descs)
        if keep_arg_mask[m.mutated_inp_runtime_indices[i]]
    ]
    traced_tangents = filtered_inp_traced_tangents + other_traced_tangents
    traced_tangents_descs = (
        filtered_inp_traced_tangents_descs + other_traced_tangents_descs
    )

    if m.subclass_tangent_meta is None:
        raise AssertionError("m.subclass_tangent_meta must not be None")
    subclass_tangent_meta = [
        PlainTensorMeta(
            0, memory_format=MemoryFormatMeta(memory_format=torch.contiguous_format)
        )
    ] * len(filtered_inp_traced_tangents) + m.subclass_tangent_meta[num_data_mutations:]

    return ViewAndMutationMeta(
        input_info=[x for i, x in enumerate(m.input_info) if keep_arg_mask[i]],
        # For outputs that are views of inputs, we store the index of the input that the output
        # was generated from. Need to update that index to account for removed dupes.
        # Dedup renumbers inputs only, so this skips the non-input index spaces.
        output_info=[
            OutputAliasInfo(
                output_type=o.output_type,
                raw_type=o.raw_type,
                dynamic_dims=o.dynamic_dims,
                base_idx=(
                    add_dupe_map[o.base_idx]
                    if o.base_idx is not None and o.output_type in INPUT_ALIAS_TYPES
                    else o.base_idx
                ),
                requires_grad=o.requires_grad,
                requires_grad_for_backward=o.requires_grad_for_backward,
                view_meta_sequence=o.view_meta_sequence,
                replay_under_no_grad=o.replay_under_no_grad,
                detach_in_forward=o.detach_in_forward,
            )
            for o in m.output_info
        ],
        num_intermediate_bases=m.num_intermediate_bases,
        keep_input_mutations=m.keep_input_mutations,
        traced_tangents=traced_tangents,
        traced_tangents_descs=traced_tangents_descs,
        # We are guaranteed not to get here, since dupes are not supported today with subclass inputs.
        subclass_inp_meta=[],
        subclass_fw_graph_out_meta=[],
        subclass_tangent_meta=subclass_tangent_meta,
    )


# Given our ViewAndMutation metadata, this fn constructs a new set of metadata,
# after adding synthetic base arguments to the function.
# Most of the work in this fn is slogging through all of the metadata corresponding to inputs,
# and updating it with our synthetic base calling convention.
#
# When config.debug_assert is set, we automatically regenerate the metadata
# and compare it to this output for sanity.
#
# In addition to the updated metadata, also return the list of input indices
# that will need to be updated in the synthetic base epilogue, and the indices
# of the bases that are passed as a leaf together with non-leaf views of it
def create_synthetic_base_metadata(
    m: ViewAndMutationMeta,
    # Maps each outer argument idx to its inner idx (or, if this outer arg is generated from a
    # synthetic base, you get a tuple of (i, TensorMeta), telling you the base tensor idx, and view metadata)
    synthetic_base_info: list[int | tuple[int, torch.Tensor]],
    outer_args: list[Any],
    inner_args: list[Any],
    inner_args_desc: list[AOTInput],
) -> tuple[ViewAndMutationMeta, list[int], list[int]]:
    # maps inner arg indices to outer arg indices
    synthetic_base_to_indices: dict[int, list[int]] = {}
    for inner_idx in range(len(inner_args)):
        outer_aliased_indices_of_current_base_arg = [
            outer_idx
            for outer_idx, inner_idx_or_tuple in enumerate(synthetic_base_info)
            if (isinstance(inner_idx_or_tuple, int) and inner_idx_or_tuple == inner_idx)
            or (
                isinstance(inner_idx_or_tuple, tuple)
                and inner_idx_or_tuple[0] == inner_idx
            )
        ]
        synthetic_base_to_indices[inner_idx] = outer_aliased_indices_of_current_base_arg

    # given the requires_grad info on mutated inputs,
    # generate the requires_grad info on those same mutated inputs, but after constructing synthetic bases.
    # pyrefly: ignore [implicit-any]
    input_infos = []
    leaf_and_view_bases: list[int] = []
    for inner_idx, outer_indices in synthetic_base_to_indices.items():
        any_leaf = any(m.input_info[x].is_leaf for x in outer_indices)
        all_leaf = all(m.input_info[x].is_leaf for x in outer_indices)
        if any_leaf != all_leaf:
            # Replaying ordinary views of an input leaf preserves their gradient
            # path. Replaying a leaf view created under no_grad would add one.
            base = inner_args[inner_idx]
            leaves = [i for i in outer_indices if m.input_info[i].is_leaf]
            non_leaves = [i for i in outer_indices if not m.input_info[i].is_leaf]
            views = [outer_args[i] for i in non_leaves]
            get_meta = torch._C._autograd._get_creation_meta
            ordinary = torch._C._autograd.CreationMeta.DEFAULT

            leaves_ok = all(outer_args[i] is base for i in leaves)
            views_ok = all(v._base is base and get_meta(v) == ordinary for v in views)
            if not (base.requires_grad and leaves_ok and views_ok):
                raise AssertionError(
                    "aot_autograd() does not yet handle mutations on aliased inputs that mix leaf and non-leaf tensors, "
                    "except for a leaf base that requires grad and views of it created with grad enabled by "
                    "single-output view ops (so not split() or a custom autograd.Function), "
                    f"got leaves={leaves}, non_leaves={non_leaves}"
                )
            leaf_and_view_bases.append(inner_idx)

        # Inputs mutated only in the backward are not mutated in the forward, so
        # a base made only of those must take the backward-mutation path.
        mutates_data = any(m.input_info[x].mutates_data for x in outer_indices)
        mutates_metadata = (
            False
            if len(outer_indices) > 1
            else m.input_info[outer_indices[0]].mutates_metadata
        )
        requires_grad = any(m.input_info[x].requires_grad for x in outer_indices)
        # Like the metadata pass, False for a base that isn't mutated in the
        # forward (its aliases are only mutated in the backward).
        mutations_under_no_grad_or_inference_mode = (
            (
                mutates_data
                and all(
                    m.input_info[x].mutations_under_no_grad_or_inference_mode
                    for x in outer_indices
                    if m.input_info[x].mutates_data
                )
            )
            if len(outer_indices) > 1
            else m.input_info[
                outer_indices[0]
            ].mutations_under_no_grad_or_inference_mode
        )

        mutation_inductor_storage_resize = all(
            m.input_info[x].mutation_inductor_storage_resize for x in outer_indices
        )

        inpt_info = InputAliasInfo(
            # If len(outer_indices) > 1, then this input is a synthetic base.
            # The invariant is that to the rest of aot autograd, synthetic bases only show up if
            # one of their aliases gets a data mutation. And if any of their aliases get metadata
            # mutations, they will be hidden from the rest of aot autograd.
            mutates_data=mutates_data,
            mutates_metadata=mutates_metadata,
            mutations_hidden_from_autograd=all(
                m.input_info[x].mutations_hidden_from_autograd for x in outer_indices
            ),
            mutates_storage_metadata=(
                False
                if len(outer_indices) > 1
                else m.input_info[outer_indices[0]].mutates_storage_metadata
            ),
            mutation_is_shallow_copy_data=(
                False
                if len(outer_indices) > 1
                else m.input_info[outer_indices[0]].mutation_is_shallow_copy_data
            ),
            mutations_under_no_grad_or_inference_mode=mutations_under_no_grad_or_inference_mode,
            mutation_inductor_storage_resize=mutation_inductor_storage_resize,
            is_leaf=any_leaf,
            requires_grad=requires_grad,
            keep_input_mutations=m.keep_input_mutations,
        )
        input_infos.append(inpt_info)

    # Find any inputs that fulfill the following criteria:
    # (1) They are part of a synthetic base (because they alias another input,
    #      and at least one input experiences a data mutation)
    # (2) They experience a metadata mutation
    outer_aliased_arg_idx_with_metadata_mutations = [
        outer_idx
        for outer_idx, inpt_info in enumerate(m.input_info)
        if inpt_info.mutates_metadata
        and not isinstance(synthetic_base_info[outer_idx], int)
    ]

    # grab the original requires grad info on the outputs, except the ones from the mutated inputs
    input_metadata_output_info = [
        OutputAliasInfo(
            output_type=OutputType.alias_of_input,
            raw_type=FunctionalTensor,
            dynamic_dims={
                i
                for i, s in enumerate(outer_args[outer_idx].shape)
                if not is_concrete_int(s)
            },
            base_idx=synthetic_base_info[outer_idx][0],  # type: ignore[index]
            requires_grad=(requires_grad := outer_args[outer_idx].requires_grad),
            requires_grad_for_backward=requires_grad,
        )
        for outer_idx in outer_aliased_arg_idx_with_metadata_mutations
    ]
    existing_output_infos = []
    for o in m.output_info:
        new_view_meta_sequence = o.view_meta_sequence
        if o.base_idx is None or o.output_type not in INPUT_ALIAS_TYPES:
            # base_idx is not an input index for these, so synthetic bases
            # leave it alone. See OutputAliasInfo.base_idx.
            new_base_idx = o.base_idx
            new_output_type = o.output_type
        else:
            synthetic_base_info_for_output = synthetic_base_info[o.base_idx]
            # If the original input was merged into a synthetic base, then an
            # output that was literally that input is now a view of the base.
            input_merged = isinstance(synthetic_base_info_for_output, tuple)
            new_base_idx = (
                synthetic_base_info_for_output[0]  # type: ignore[index]
                if input_merged
                else synthetic_base_info_for_output  # type: ignore[assignment]
            )
            new_output_type = (
                OutputType.alias_of_input
                if o.output_type == OutputType.is_input and input_merged
                else o.output_type
            )
            if input_merged and outer_args[o.base_idx] is not inner_args[new_base_idx]:
                # The ViewMeta sequence was recorded relative to the *original*
                # (outer) input, e.g. `ta[0]` with `ta = t0[1:]`. base_idx now
                # points at the synthetic base instead, and replaying the
                # sequence on it would drop the outer input's storage offset /
                # shape (returning `t0[0]`, or asserting on a shape mismatch).
                # Drop the sequence, so gen_alias_from_base falls back to the
                # output's _view_func or to as_strided, which both account for
                # that offset / shape.
                # If the outer input *is* the synthetic base (merge_view_inputs
                # reuses the common ._base, which is often one of the inputs),
                # the sequence is still valid relative to it: keep it, so those
                # outputs keep view replay.
                new_view_meta_sequence = None
        existing_output_infos.append(
            OutputAliasInfo(
                output_type=new_output_type,
                raw_type=o.raw_type,
                dynamic_dims=o.dynamic_dims,
                # Map the input idx pre-synthetic-bases to the new idx post-synthetic-bases
                base_idx=new_base_idx,  # type: ignore[arg-type]
                requires_grad=o.requires_grad,
                requires_grad_for_backward=o.requires_grad_for_backward,
                view_meta_sequence=new_view_meta_sequence,
                replay_under_no_grad=o.replay_under_no_grad,
                detach_in_forward=o.detach_in_forward,
            )
        )

    def is_out_graph_data_mutating_grad_input(info) -> bool:
        return (
            info.mutation_type == MutationType.MUTATED_OUT_GRAPH
            and info.mutates_data
            and info.requires_grad
        )

    inner_mutated_tangents_and_memory_formats = [
        # See Note [Tangents memory format]
        (
            coerce_tangent_and_suggest_memory_format(x),
            TangentAOTInput(InputMutationAOTOutput(x_desc)),
        )
        for inner_idx, (x, x_desc) in enumerate(zip(inner_args, inner_args_desc))
        if is_out_graph_data_mutating_grad_input(input_infos[inner_idx])
    ]
    inner_mutated_tangents = [
        x[0][0] for x in inner_mutated_tangents_and_memory_formats
    ]
    inner_mutated_tangents_descs = [
        x[1] for x in inner_mutated_tangents_and_memory_formats
    ]
    inner_mutated_tangents_memory_formats = [
        x[0][1] for x in inner_mutated_tangents_and_memory_formats
    ]

    output_info = existing_output_infos + input_metadata_output_info

    num_outer_mutated_tangents = len(
        [info for info in m.input_info if is_out_graph_data_mutating_grad_input(info)]
    )

    # The leading entries of ``m.traced_tangents`` are the tangents of the
    # outer inputs that are MUTATED_OUT_GRAPH, mutate data, and require grad.
    # The synthetic base contributes one inner tangent, so slice the original
    # tangents by the outer count rather than the inner count.
    traced_tangents = (
        inner_mutated_tangents + m.traced_tangents[num_outer_mutated_tangents:]
    )
    traced_tangents_descs = (
        inner_mutated_tangents_descs
        + m.traced_tangents_descs[num_outer_mutated_tangents:]
    )
    if m.subclass_tangent_meta is None:
        raise AssertionError("m.subclass_tangent_meta must not be None")
    subclass_tangent_meta = [
        # pyrefly: ignore[bad-argument-type]
        PlainTensorMeta(0, memory_format=x)
        for x in inner_mutated_tangents_memory_formats
    ] + m.subclass_tangent_meta[num_outer_mutated_tangents:]

    return (
        ViewAndMutationMeta(
            input_info=input_infos,
            output_info=output_info,
            num_intermediate_bases=m.num_intermediate_bases,
            keep_input_mutations=m.keep_input_mutations,
            traced_tangents=traced_tangents,
            traced_tangents_descs=traced_tangents_descs,
            tokens=m.tokens,
            # We are guaranteed not to get here, since synthetic_base codepaths are not supported today with subclass inputs.
            subclass_inp_meta=[],
            subclass_fw_graph_out_meta=[],
            subclass_tangent_meta=subclass_tangent_meta,
        ),
        outer_aliased_arg_idx_with_metadata_mutations,
        leaf_and_view_bases,
    )


def _hinted_views(tensors: list[Tensor]) -> list[Tensor] | None:
    """
    Meta tensors with the hinted layout of each tensor, sharing a
    storage exactly when the originals do, or None if a size, stride or offset
    is unbacked or a nested int.

    With shape guards suppressed, every symbolic comparison in the overlap
    analysis that ShapeEnv can't decide statically evaluates to its value at
    the hints, and the ones it can decide hold at the hints too. So for backed
    symbols, running the static analysis on these gives the same answer
    without a ShapeEnv round trip per pair of tensors.
    """
    layouts = []
    extents: dict[StorageWeakRef, int] = {}
    for t in tensors:
        sizes, strides, offset = t.shape, t.stride(), t.storage_offset()
        symbols = (*sizes, *strides, offset)
        if has_free_unbacked_symbols(symbols) or any(map(is_nested_int, symbols)):
            return None
        sizes = [guarding_hint_or_throw(x) for x in sizes]
        strides = [guarding_hint_or_throw(x) for x in strides]
        offset = guarding_hint_or_throw(offset)
        storage = StorageWeakRef(t.untyped_storage())
        # Zero for an empty view, however large its other dims.
        length = compute_required_storage_length(sizes, strides, offset)
        extents[storage] = max(extents.get(storage, 0), length * t.element_size())
        layouts.append((storage, sizes, strides, offset))

    # Plain meta tensors: the analysis only reads metadata, and this runs under
    # the compile's fake mode, which may disallow meta FakeTensors.
    with unset_fake_temporarily():
        bases = {
            # Rounded up so that view(dtype) works for every dtype.
            storage: torch.empty(-(-n // 16) * 16, dtype=torch.uint8, device="meta")
            for storage, n in extents.items()
        }
        # The same tensor passed twice must stay one tensor: the analysis treats
        # repeated empty tensors as overlapping by identity.
        views: dict[int, Tensor] = {}
        for t, (storage, sizes, strides, offset) in zip(tensors, layouts):
            if id(t) not in views:
                base = bases[storage].view(t.dtype)
                views[id(t)] = base.as_strided(sizes, strides, offset)
    return [views[id(t)] for t in tensors]


def compute_overlapping_inputs(
    aot_config: AOTConfig,
    fwd_inputs: list[Any],
    aliased_input_indices: list[int],
    *,
    use_partition_guard: bool,
) -> set[int]:
    num_aliases = len(aliased_input_indices)
    aliased_fwd_inputs = [fwd_inputs[i] for i in aliased_input_indices]
    symbolic = _is_symbolic(aliased_fwd_inputs)

    # This killswitch guards against the cost of symbolic pair checks, which
    # the hint path below removes for backed symbols with Dynamo sources. It
    # still keys on the original inputs, so those compiles keep falling back as
    # before: this is deliberate, to keep behavior unchanged.
    if is_fbcode():
        if symbolic and num_aliases > 400:
            from torch._subclasses.fake_tensor import (
                UnsupportedMutationAliasingException,
            )
            from torch._utils_internal import justknobs_check

            msg = f"Encountered {num_aliases} dynamic, aliased/mutated inputs, consider setting dynamic=False"

            if justknobs_check(
                "pytorch/compiler:aliased_inputs_with_mutation_and_dyn_shapes_killswitch",
                False,
            ):
                raise UnsupportedMutationAliasingException(msg)

    tensors, analysis_symbolic, suppress_guards = _prepare_overlap_analysis(
        aot_config, aliased_fwd_inputs, symbolic
    )
    with suppress_guards:
        actual_aliased_indices = {
            aliased_input_indices[i]
            for i in compute_overlapping_tensors(tensors, symbolic=analysis_symbolic)
        }

    tracing_context = torch._guards.TracingContext.try_get()
    # Add the StorageOverlap AOTAutograd guard only if we are actually keeping track of
    # dynamo sources inside AOTAutograd.
    if (
        not use_partition_guard
        and tracing_context is not None
        # Make sure dynamic shapes is currently being used. This is whether the
        # original inputs are symbolic, not analysis_symbolic.
        and symbolic
        # We check that we have more than 1 aliased tensor, which should be true at
        # this point, anyway.
        and num_aliases > 1
        and aot_config.aot_autograd_arg_pos_to_source
    ):
        no_overlap_indices = list(set(aliased_input_indices) - actual_aliased_indices)

        overlapping_sources = [
            aot_config.aot_autograd_arg_pos_to_source[i] for i in actual_aliased_indices
        ]
        non_overlapping_sources = [
            aot_config.aot_autograd_arg_pos_to_source[i] for i in no_overlap_indices
        ]

        tracing_context.guards_context.aotautograd_guards.append(
            StorageOverlap(overlapping_sources, non_overlapping_sources)
        )

    return actual_aliased_indices


def _storage_overlap_partition(
    aot_config: AOTConfig, tensors: list[Tensor]
) -> tuple[tuple[int, ...], ...]:
    tensors, symbolic, suppress_guards = _prepare_overlap_analysis(
        aot_config, tensors, _is_symbolic(tensors)
    )
    with suppress_guards:
        return tuple(
            tuple(group)
            for group in compute_overlapping_tensor_groups(tensors, symbolic=symbolic)
        )


def _constant_to_global(s: Source) -> Source:
    return GlobalSource(s.source_name) if isinstance(s, ConstantSource) else s


def _guardable_source(s: Source) -> Source:
    # Dynamo installs assume_constant_result values as frame globals under their
    # ConstantSource name, so guard on them through G. Clone only those sources:
    # cloning rebuilds every link of the chain.
    base = s.get_base() if isinstance(s, ChainedSource) else s
    return s.clone(_constant_to_global) if isinstance(base, ConstantSource) else s


def _shared_storage_groups(tensors: list[Tensor]) -> tuple[tuple[int, ...], ...]:
    by_storage: dict[StorageWeakRef, list[int]] = {}
    for i, t in enumerate(tensors):
        by_storage.setdefault(StorageWeakRef(t.untyped_storage()), []).append(i)
    return tuple(tuple(g) for g in by_storage.values() if len(g) > 1)


def storage_overlap_partition_for_cache_key(
    aot_config: AOTConfig, inputs: Sequence[Any]
) -> tuple[tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...] | None]:
    """
    The storage groups and overlap partition the guard checks, but over every
    tensor input, so the indices differ from the guard's. The partition is None
    when unbacked sizes make it undecidable.
    """
    tensors = [x for x in inputs if isinstance(x, Tensor)]
    storage_groups = _shared_storage_groups(tensors)
    if not storage_groups:
        return (), ()
    try:
        return storage_groups, _storage_overlap_partition(aot_config, tensors)
    except GuardOnDataDependentSymNode:
        # The trace only depends on the overlap within a storage that a mutated
        # input is in. With unbacked sizes, a forward mutation there fails to
        # compile and a backward-only one gets no synthetic base, so no cached
        # graph depends on it.
        return storage_groups, None


def storage_overlap_partition_guard(
    aot_config: AOTConfig,
    fwd_inputs: list[Any],
) -> StorageOverlapPartition | None:
    """
    A guard that the storage groups and storage-overlap partition of the tensor
    inputs match the ones they have now. Only tensor inputs with a local or
    global Dynamo source are covered, deduplicated by source.
    """
    if torch._guards.TracingContext.try_get() is None:
        return None

    arg_sources = aot_config.aot_autograd_arg_pos_to_source
    # AOTDedupeWrapper drops duplicated inputs but not their sources, so the
    # positions no longer line up. Such graphs get no overlap guard at all:
    # compute_overlapping_inputs skips StorageOverlap when this guard is on.
    if not arg_sources or len(arg_sources) != len(fwd_inputs):
        return None

    sources = [None if s is None else _guardable_source(s) for s in arg_sources]
    tensor_indices: list[int] = []
    selected_sources: list[Source] = []
    seen_sources: set[Source] = set()
    for i, inpt in enumerate(fwd_inputs):
        source = sources[i]
        if (
            not isinstance(inpt, Tensor)
            or source is None
            or source in seen_sources
            # Guards only see the frame's locals and globals, not values Dynamo
            # creates, such as nn.Parameter(x) built in the frame or
            # random.random() results.
            or not (is_from_local_source(source) or is_from_global_source(source))
        ):
            continue
        tensor_indices.append(i)
        selected_sources.append(source)
        seen_sources.add(source)
    if len(tensor_indices) <= 1:
        return None
    selected_inputs = [fwd_inputs[i] for i in tensor_indices]
    storage_groups = _shared_storage_groups(selected_inputs)
    partition: tuple[tuple[int, ...], ...] = ()
    # Only views of one storage can overlap.
    if storage_groups:
        partition = _storage_overlap_partition(aot_config, selected_inputs)
    return StorageOverlapPartition(selected_sources, partition, storage_groups)


def add_input_mutation_storage_overlap_partition_guard(
    aot_config: AOTConfig,
    fwd_inputs: list[Any],
) -> None:
    """
    Emits storage_overlap_partition_guard. Callers must only call this for
    graphs that mutate input data, in the forward or the backward; the guard is
    emitted on both the trace path and on AOTAutogradCache hits.
    """
    guard = storage_overlap_partition_guard(aot_config, fwd_inputs)
    if guard is not None:
        guards_context = torch._guards.TracingContext.get().guards_context
        guards_context.aotautograd_guards.append(guard)


def _graph_input_names(gm: torch.fx.GraphModule) -> list[str]:
    return [node.name for node in gm.graph.find_nodes(op="placeholder")]


def _graph_output_names(gm: torch.fx.GraphModule) -> list[Any]:
    output_node = next(iter(reversed(gm.graph.nodes)))
    if output_node.op != "output" or len(output_node.args) != 1:
        raise AssertionError(
            f"expected output node with 1 arg, got op={output_node.op}, args={len(output_node.args)}"
        )
    return_args = output_node.args[0]
    return [getattr(return_arg, "name", None) for return_arg in return_args]


def create_graph_signature(
    fx_g: torch.fx.GraphModule,
    fw_metadata: ViewAndMutationMeta,
    in_spec: pytree.TreeSpec,
    out_spec: pytree.TreeSpec,
    *,
    user_args_flat: list[Tensor],
    params_and_buffers_flat: list[Tensor],
    param_names: list[str],
    buffer_names: list[str],
    trace_joint: bool,
    num_user_fw_outs: int | None,
    loss_index: int | None,
) -> GraphSignature:
    # Retrieve graph input names
    graph_input_names = _graph_input_names(fx_g)
    # Retrieve graph output names
    graph_output_names = _graph_output_names(fx_g)

    num_params_buffers = len(param_names) + len(buffer_names)
    num_tokens = len(fw_metadata.tokens)
    # We have enough restrictions on the graph (no de-duping, synthetic bases, etc),
    # Such that # graph inps = # user inps + # params + # buffers
    num_user_args = len(graph_input_names) - num_params_buffers - num_tokens

    if trace_joint:
        if num_user_fw_outs is None:
            raise AssertionError(
                "num_user_fw_outs must not be None when trace_joint=True"
            )
        num_fw_outs = num_user_fw_outs + fw_metadata.num_mutated_inp_runtime_indices
        backward_output_names = graph_output_names[num_fw_outs:]

        grad_index = itertools.count(0)
        gradients_to_parameters = {
            backward_output_names[next(grad_index)]: param_names[i]
            for i, param in enumerate(params_and_buffers_flat)
            if param.requires_grad
        }

        gradients_to_user_inputs = {
            backward_output_names[next(grad_index)]: graph_input_names[
                i + len(params_and_buffers_flat)
            ]
            for i, user_input in enumerate(user_args_flat)
            if user_input.requires_grad
        }

        if len(gradients_to_parameters) + len(gradients_to_user_inputs) != len(
            backward_output_names
        ):
            raise AssertionError(
                f"len(gradients_to_parameters)={len(gradients_to_parameters)} + "
                f"len(gradients_to_user_inputs)={len(gradients_to_user_inputs)} != "
                f"len(backward_output_names)={len(backward_output_names)}"
            )

        # Check that we have fully accounted for all graph outputs
        if loss_index is None:
            raise AssertionError("loss_index must not be None")
        backward_signature = BackwardSignature(
            gradients_to_parameters,
            gradients_to_user_inputs,
            graph_output_names[loss_index],
        )
    else:
        backward_signature = None
        num_user_fw_outs = (
            len(graph_output_names)
            - fw_metadata.num_mutated_inp_runtime_indices
            - num_tokens
        )

    return GraphSignature.from_tracing_metadata(
        in_spec=in_spec,
        out_spec=out_spec,
        graph_input_names=graph_input_names,
        graph_output_names=graph_output_names,
        view_mutation_metadata=fw_metadata,
        named_parameters=param_names,
        named_buffers=buffer_names,
        num_user_inputs=num_user_args,
        num_user_outputs=num_user_fw_outs,
        trace_joint=trace_joint,
        loss_index=loss_index,
        backward_signature=backward_signature,
    )
