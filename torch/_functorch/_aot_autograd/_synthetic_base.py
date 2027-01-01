"""
Replaces inputs that share memory by one synthetic base, so that a mutation of one of them
is visible through the others in the traced graph. AOTSyntheticBaseWrapper in
runtime_wrappers.py uses this, and does the same to the real inputs of each call.
"""

import collections
from typing import Any

import torch
from torch import Tensor
from torch._prims_common import is_contiguous_or_false
from torch.fx.experimental.symbolic_shapes import guard_or_false
from torch.multiprocessing.reductions import StorageWeakRef

from .descriptors import AOTInput, SyntheticBaseAOTInput, ViewBaseAOTInput
from .input_output_analysis import (
    _use_storage_overlap_partition_guard,
    add_input_mutation_storage_overlap_partition_guard,
    compute_overlapping_inputs,
)
from .schemas import AOTConfig, InputAliasInfo
from .utils import strict_zip


zip = strict_zip


# Note [Handling mutations on an input that aliases other inputs]
# The easiest example to show-case this edge case is here:
#
# def f(a, b):
#     a.mul_(2)
#     out = a + b
#     return out
# b = torch.ones(...)
# a = b.view(-1)
# f(a, b)
#
# In this situation, if a and b happened to be aliased, we need to trace something different!
# Suppose we had b = a.view(-1)
# (In this case, that means that `a._base is b`)
#
# We need to ensure that the aliasing relationship between a and b is preserved.
# We do that detecting the specific situation above (mutate an input that aliases another input),
# and when we do that, we create a synthetic base argument. Then inside of the traced forward,
# we regenerate a and b off of that base.
# The complete example of the transformed function looks like this:
#
# // The traced forward takes in a synthetic base, and regenerates the aliased inputs as views
# // We could consider getting view-replay support here to minimize as_strided_scatter ops in the graph
# def traced_forward(base):
#     a = base.as_strided(...)
#     b = base.as_strided(...)
#     a_updated = a.mul(2)
#     base_updated = torch.as_strided_scatter(base, a_updated, ...)
#     b_updated = base_updated.as_strided(...)
#     out = a_updated + b_updated
#     return a_updated, out
#
# def compiled_fn(a, b):
#     // we detect that a is the "differentiable base" here
#     base = a
#     // In other situations, we might do either:
#     // (1) a and b are both views off of some larger differentiable base
#     //     assert a._base is b._base and a._base is not None
#     //     base = a._base
#     // (2) a and b both don't require gradients. Create a base from the storage
#     //     assert a._base is None and b._base is None
#     //     base = torch.Tensor(a.storage())
#     // (3) inference graph where some aliases have a ._base and others have
#     //     ._base=None (e.g. an Inductor expand next to a no-op view that kept
#     //     ._base, #205159), and neither the base nor any alias requires grad.
#     //     If the shared ._base is contiguous, at storage offset 0, contains
#     //     the alias, and matches conj/neg, use it as the base; otherwise
#     //     raise. The synthetic-base wrapper re-checks base geometry / conj /
#     //     extent / requires_grad at runtime (._base is not Dynamo-guarded).
#     //     Input storage_offset is guarded by #206608 under torch.compile;
#     //     direct aot_function still re-checks rebuilt-alias offsets at runtime.
#     a_updated, out = traced_forward(base)
#     a.copy_(a_updated)
#     return out
#
# This function:
# (1) Merges input views into a synthetic base argument, when any of those input views are mutated
# (2) Returns metadata telling the autograd.Function how to modify their arguments properly,
#     to respect the new calling convention.
#
# The calling convention is as follows.
# Any inputs that were originally views of one another get yanked, and replaced with a synthetic base.
# The argument list ordering goes [base1, ..., baseN], [arg1, ..., argN],
# Where the ordering of the bases is determined from the ordering of the original view args.
# baseA will come before baseB if the earliest original argument coming from baseA
# showed up earlier in the argument list than the earliest original argument coming from baseB.
#
# Example, given some tensors a, b, c, d
# call site:
#   f(a, c.view(-1), b.view(-1), b, c, d)
# Modified argument list:
#   c_base comes first because the first c view came earlier in arg list than the first b view
#   a and d still show up in the modified arg list, but b and c don't- they're regenerated from their bases
#   b_base = torch.Tensor(b.storage())
#   c_base = torch.Tensor(c.storage())
#   f(c_base, b_base, a, d)
def merge_view_inputs(
    aot_config: AOTConfig,
    fwd_inputs: list[Any],
    fwd_inputs_descs: list[AOTInput],
    mutated_input_info: list[InputAliasInfo],
    *,
    # The autograd case currently has more restrictions than the inference case.
    is_inference: bool,
    inputs_mutated_in_bw: list[int],
) -> tuple[
    list[Any],
    list[AOTInput],
    list[int | tuple[int, torch.Tensor]] | None,
    dict[int, list[tuple[int, int | None, str]]],
]:
    # Populated only for mixed-state rebuild-from-base aliases (not storage-only).
    rebuild_check_groups: dict[int, list[tuple[int, int | None, str]]] = {}

    def _are_differentiable_views(view1: torch.Tensor, view2: torch.Tensor) -> bool:
        if view1 is view2:
            return True
        if view1._base is None and view2._base is None:
            return False
        if view1._base is view2._base or view1._base is view2 or view1 is view2._base:
            return True
        return False

    def _same_dtype_views(view1: torch.Tensor, view2: torch.Tensor) -> bool:
        if view1.dtype != view2.dtype:
            return False
        if view1._base is not None and view1.dtype != view1._base.dtype:
            return False
        if view2._base is not None and view2.dtype != view2._base.dtype:
            return False
        return True

    def _rebuild_from_base_failure(
        view: torch.Tensor, base: torch.Tensor
    ) -> str | None:
        # A contiguous base at storage offset 0 covers [0, numel). guard_or_false
        # installs a guard for backed symbols and returns False for unbacked
        # ones (fall back to raising). as_strided ignores conj/neg, so those
        # bits must match too.
        if not guard_or_false(base.storage_offset() == 0):
            return "synthetic base has nonzero storage offset"
        if not is_contiguous_or_false(base):
            return "synthetic base is not contiguous"
        if view.is_conj() != base.is_conj() or view.is_neg() != base.is_neg():
            return "alias and synthetic base have mismatched conj/neg bits"
        if view.numel() == 0:
            return None
        required = (
            1
            + view.storage_offset()
            + sum((sz - 1) * st for sz, st in zip(view.size(), view.stride()))
        )
        if not guard_or_false(required <= base.numel()):
            return "alias extends beyond the synthetic base"
        return None

    def _format_input(idx: int) -> str:
        if (
            aot_config.aot_autograd_arg_pos_to_source is not None
            and idx < len(aot_config.aot_autograd_arg_pos_to_source)
            and aot_config.aot_autograd_arg_pos_to_source[idx] is not None
        ):
            source = aot_config.aot_autograd_arg_pos_to_source[idx]
            name = getattr(source, "local_name", source.name)
        else:
            name = fwd_inputs_descs[idx].expr()
        return f"input {idx} ({name})"

    def _synthetic_base_error(
        aliased_input_indices: list[int], non_none_bases: list[tuple[int, Tensor]]
    ) -> str | None:
        # These checks are transitive, so we don't need to check every pair.
        for idx1, idx2 in zip(
            aliased_input_indices, aliased_input_indices[1:], strict=False
        ):
            view1 = fwd_inputs[idx1]
            view2 = fwd_inputs[idx2]
            # The "inputs that are aliased but have different differentiable bases" case
            # is more complicated and hopefully pretty rare. Not currently handled.
            if not is_inference and not _are_differentiable_views(view1, view2):
                return (
                    f"aot_autograd() does not yet handle non-differentiable view input mutations. "
                    f"{_format_input(idx1)} and {_format_input(idx2)} share storage but are "
                    f"not differentiable views of each other."
                )
            # Regenerating views when reinterpreting complex / real tensors seems non-trivial,
            # not handling for now
            if not _same_dtype_views(view1, view2):
                return "aot_autograd() does not yet handle input mutations on views with different dtypes."
        if not non_none_bases:
            return None
        i, base = non_none_bases[0]
        for j, other_base in non_none_bases[1:]:
            if other_base is not base:
                return (
                    f"aot_autograd() does not yet handle non-differentiable view input mutations. "
                    f"Aliased inputs share storage but have different autograd ._base tensors: "
                    f"{_format_input(i)} and {_format_input(j)} have ._base fields that point to different tensors."
                )
        # Inference: a ._base=None alias can be rebuilt from the shared ._base
        # when that base is contiguous, at storage offset 0, contains the alias,
        # matches conj/neg, and no aliased input / base requires grad (#205159).
        # requires_grad must be rejected even under is_inference=True: AOTAutograd
        # can set needs_autograd=False when mutations run under no_grad, and
        # remapping output_info.base_idx onto the synthetic base would then send
        # gradients to the wrong tensor.
        any_requires_grad = base.requires_grad or any(
            fwd_inputs[idx].requires_grad for idx in aliased_input_indices
        )
        for k in aliased_input_indices:
            alias = fwd_inputs[k]
            if alias._base is not None or alias is base:
                continue
            if not is_inference:
                reason = "mixed ._base states are not supported when tracing the joint"
            elif any_requires_grad:
                reason = "alias or synthetic base requires grad"
            else:
                reason = _rebuild_from_base_failure(alias, base)
            if reason is None:
                continue
            return (
                f"aot_autograd() does not yet handle non-differentiable view input mutations. "
                f"Aliased inputs share storage but have mixed autograd ._base states: "
                f"{_format_input(k)} has ._base=None and cannot be rebuilt from "
                f"the shared synthetic base ({reason})."
            )
        return None

    if len(fwd_inputs) != len(mutated_input_info):
        raise AssertionError(
            f"expected len(fwd_inputs) == len(mutated_input_info), "
            f"got {len(fwd_inputs)} != {len(mutated_input_info)}"
        )
    mutates_data = [info.mutates_data for info in mutated_input_info]
    fw_mutates_data = any(mutates_data)
    for i in inputs_mutated_in_bw:
        mutates_data[i] = True
    if not any(mutates_data):
        # Return early when there are no mutations.
        return fwd_inputs, fwd_inputs_descs, None, rebuild_check_groups
    # Read once, so the two overlap guards below agree on it.
    use_partition_guard = _use_storage_overlap_partition_guard()

    storage_ref_to_idx: dict[StorageWeakRef, list[int]] = collections.defaultdict(list)
    # pyrefly: ignore [implicit-any]
    base_args = []
    # pyrefly: ignore [implicit-any]
    other_args = []
    base_args_descs = []
    other_args_descs = []

    def keep_separate(input_indices: list[int]) -> None:
        other_args.extend(fwd_inputs[i] for i in input_indices)
        other_args_descs.extend(fwd_inputs_descs[i] for i in input_indices)

    for i, (inpt, source) in enumerate(zip(fwd_inputs, fwd_inputs_descs)):
        if isinstance(inpt, Tensor):
            storage_ref = StorageWeakRef(inpt.untyped_storage())
            storage_ref_to_idx[storage_ref].append(i)
        else:
            other_args.append(inpt)
            other_args_descs.append(source)
    # Note [Synthetic Base Info Metadata]
    # This list contains metadata that tells you what the i'th argument in the inner calling convention should be.
    # It's either:
    # - another int (corresponding to the index in the argument list of the element from the outer calling convention)
    # - idx, view_tensor, where we can generate the new output with view_tensor._view_func(old_args[idx])
    #   idx corresponds to which synthetic base from the outer calling context to view
    inner_calling_convention_meta: dict[int, int | tuple[int, torch.Tensor]] = {}
    for aliased_input_indices in storage_ref_to_idx.values():
        if len(aliased_input_indices) <= 1 or not any(
            # We only care about mutations that affect all aliases,
            # so metadata mutations on an input doesn't require us to do synthetic base handling.
            mutates_data[inpt_idx]
            for inpt_idx in aliased_input_indices
        ):
            keep_separate(aliased_input_indices)
            continue

        # Here, we attempt to do a more complicated check to detect false aliasing
        # (e.g. if all the tensors have the same storage, but don't actually overlap)
        # In theory, we could have a large group of tensors that all share storages, where only *some* of them
        # have overlapping memory.
        # I don't bother with that case for now: here, we only bail out earlier if we detect that **every** pair
        # of tensors in the current group that shares a storage is non-overlapping.
        aliased_input_indices_no_false_sharing = compute_overlapping_inputs(
            aot_config,
            fwd_inputs,
            aliased_input_indices,
            use_partition_guard=use_partition_guard,
        )
        if len(aliased_input_indices_no_false_sharing) <= 1:
            keep_separate(aliased_input_indices)
            continue

        # We detected an input that was mutated, AND aliases with another input.
        # we need to replace this set of aliased inputs with a single synthetic base.
        # For now, I'm banning a bunch of cases. We expect dynamo to properly detect these cases
        # and error out. We can fix them later.
        non_none_bases = [
            (i, fwd_inputs[i]._base)
            for i in aliased_input_indices
            if fwd_inputs[i]._base is not None
        ]
        error = _synthetic_base_error(aliased_input_indices, non_none_bases)
        if not any(mutated_input_info[i].mutates_data for i in aliased_input_indices):
            # Mutated only in the backward. If there can't be a synthetic base
            # (create_synthetic_base_metadata also requires uniform leaf-ness,
            # and views regenerated from a base that doesn't require grad lose
            # it), keep the inputs separate, which is only wrong if an alias is
            # read after the mutation.
            is_leaf = {mutated_input_info[i].is_leaf for i in aliased_input_indices}
            base = non_none_bases[0][1] if non_none_bases else None
            drops_grad = any(
                fwd_inputs[i].requires_grad for i in aliased_input_indices
            ) and (base is None or not base.requires_grad)
            if error is not None or len(is_leaf) > 1 or drops_grad:
                keep_separate(aliased_input_indices)
                continue
        elif error is not None:
            raise AssertionError(error)
        synthetic_base_desc: AOTInput
        if len(non_none_bases) == 0:
            # Case where none of the aliases have a ._base
            # we generate a synthetic base without gradients, and generate views off of it
            # We hit this case when we have input tensors to the graph that share a storage,
            # but do not have a ._base field.
            # Wondering when we hit this case?
            # The _base field simply says that autograd knows about the aliasing relationship,
            # but sometimes we create tensors which are aliased out of the same storage but guaranteed
            # to be disjoint. In these cases, we will skip setting up the _base relationship
            # for performance reasons (because the fact that the tensors share the same storage
            # is unobservable unless you (1) do naughty things with resize_/as_strided
            # or (2) look at the storage--as we are doing here.)
            # One particular example of this is optimizer steps on the LSTM module:
            # LSTM parameters are packed into a contiguous storage for efficiency reasons when
            # calling cuDNN kernels, so when these parameters get passed to the optimizer we will
            # find they share the same storage, but do not have _base set since they are all disjoint.
            #
            # NOTE: There is one case where this is unsafe:
            # torch.Tensor(storage) will ALWAYS create a 1D tensor, which is not necessarily
            # the same shape as the "actual" base that the tensor came from.
            # For the most part this is fine, because we always use as_strided()
            # to generate the original aliased inputs again.
            # If we were to use view-replay though, this could cause the aliased views
            # to have incorrect sizes.
            example_idx = aliased_input_indices[0]
            example_alias = fwd_inputs[example_idx]
            # We're under a FakeMode, so synthetic_base becomes a FakeTensor.
            synthetic_base = torch.empty(
                (0,), dtype=example_alias.dtype, device=example_alias.device
            )
            # We don't actually have a convenient way of going from storage -> tensor,
            # So using set_() here (we suffer some minor overhead, but this case is rare).
            synthetic_base.set_(example_alias.untyped_storage())
            synthetic_base_desc = SyntheticBaseAOTInput(fwd_inputs_descs[example_idx])
        else:
            # Case where the aliases with a ._base all share one real ._base.
            # Aliases with ._base=None must be the synthetic base itself, or
            # (inference only) views accepted by _rebuild_from_base_failure.
            i, synthetic_base = non_none_bases[0]
            synthetic_base_desc = ViewBaseAOTInput(fwd_inputs_descs[i])
        base_args.append(synthetic_base)
        base_args_descs.append(synthetic_base_desc)
        if non_none_bases:
            # Record only aliases that took the mixed-state rebuild path.
            base_idx = len(base_args) - 1
            for curr_view_idx in aliased_input_indices:
                alias = fwd_inputs[curr_view_idx]
                if alias._base is not None or alias is synthetic_base:
                    continue
                off = alias.storage_offset()
                traced_off = off if isinstance(off, int) else None
                rebuild_check_groups.setdefault(base_idx, []).append(
                    (curr_view_idx, traced_off, _format_input(curr_view_idx))
                )
        for curr_view_idx in aliased_input_indices:
            curr_view = fwd_inputs[curr_view_idx]
            base_idx = len(base_args) - 1
            # We store just enough info here so that we can regenerate the view later.
            # Regeneration: curr_view._view_func(args[base_idx])
            inner_calling_convention_meta[curr_view_idx] = (base_idx, curr_view)
    if use_partition_guard and fw_mutates_data:
        add_input_mutation_storage_overlap_partition_guard(aot_config, fwd_inputs)
    if len(base_args) == 0:
        if len(other_args) != len(fwd_inputs):
            raise AssertionError(
                f"expected len(other_args) == len(fwd_inputs), "
                f"got {len(other_args)} != {len(fwd_inputs)}"
            )
        # If no synthetic bases are necessary, just return the original inputs.
        return fwd_inputs, fwd_inputs_descs, None, rebuild_check_groups
    else:
        from torch.fx.experimental.symbolic_shapes import SymIntEqByExpr

        def make_hashable(arg: Any) -> Any:
            if isinstance(arg, torch.SymInt):
                # Since only nested SymInt objects can be hashed, we wrap them with
                # SymIntEqByExpr, which is a hashable wrapper of SymInts.
                return SymIntEqByExpr(arg)
            return arg

        # Otherwise, return:
        # (1) The new args according to the updated calling convention: (synthetic_bases, other_args)
        # (2) Metadata telling functionalization how to generate the inner argument list given the outer calling convention.
        #     We post-process it into a list, where meta[i] tells you info about the i'th argument in the inner calling convention.
        args_to_functionalization = base_args + other_args
        args_to_functionalization_descs = base_args_descs + other_args_descs

        # Map each argument into its old index.
        # There may be some repeated arguments, so we collect their indices in a list.
        arg_to_old_idx_map = collections.defaultdict(list)
        for i, arg in enumerate(fwd_inputs):
            arg_to_old_idx_map[make_hashable(arg)].append(i)
        # Reverse the list of each argument, so that we can easily pop them one-after-the-other in order.
        for hashable_arg in arg_to_old_idx_map:
            arg_to_old_idx_map[hashable_arg] = list(
                reversed(arg_to_old_idx_map[hashable_arg])
            )

        for i, other_arg in enumerate(other_args):
            new_idx = len(base_args) + i
            old_idx = arg_to_old_idx_map[make_hashable(other_arg)].pop()
            inner_calling_convention_meta[old_idx] = new_idx

        # post process into a list
        post_processed_calling_convention_meta: list[int | tuple[int, torch.Tensor]] = [
            -1 for _ in range(len(inner_calling_convention_meta))
        ]
        for k, v in inner_calling_convention_meta.items():
            post_processed_calling_convention_meta[k] = v
        # Quick assert: every argument in the inner calling convention should be accounted for.
        for x in post_processed_calling_convention_meta:
            if x == -1:
                raise AssertionError(
                    "every argument in the inner calling convention should be accounted for"
                )
        # pyrefly: ignore [bad-return]
        return (
            args_to_functionalization,
            args_to_functionalization_descs,
            post_processed_calling_convention_meta,
            rebuild_check_groups,
        )
