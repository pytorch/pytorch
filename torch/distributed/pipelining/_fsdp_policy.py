from dataclasses import dataclass
from typing import Literal


__all__ = ["FSDPPolicy"]


@dataclass(frozen=True)
class FSDPPolicy:
    r"""FSDP parameter residency and gradient reduction for a pipeline schedule.

    With the default ``FSDPPolicy()``, each stage keeps its parameters unsharded
    and its gradients unreduced, in the reduce dtype, until the stage's final
    gradient reduction. Runtime schedules can still reshard a whole stage's
    parameters when it leaves the active-stage window (see
    ``max_active_stages``), but its unreduced gradients remain until the final
    reduction. The construction-time ``reshard_after_forward`` of each FSDP
    module still applies to forward. This minimizes FSDP communication, but
    each device holds the unsharded parameters of its resident stages and the
    unreduced gradients of every stage that has started its backward, and FSDP
    sharding does not reduce that memory.

    The other settings trade more FSDP collectives for lower peak memory. They
    require a schedule that runs one full backward per stage and microbatch:
    :class:`~torch.distributed.pipelining.schedules.ScheduleGPipe`,
    :class:`~torch.distributed.pipelining.schedules.Schedule1F1B`,
    :class:`~torch.distributed.pipelining.schedules.ScheduleInterleaved1F1B`, or
    :class:`~torch.distributed.pipelining.schedules.ScheduleLoopedBFS`.
    Schedules that split the backward into input and weight passes raise
    ``ValueError``, and so do stages with a ``dw_builder``, whose weight pass
    runs after FSDP's backward hooks, and the compute-only executor of
    :class:`~torch.distributed.pipelining.schedules.PipelineScheduleMulti`
    itself, which does not finalize FSDP's backward.

    Pass the policy to a schedule as ``fsdp_policy``. Each FSDP parameter group
    is one unit of the policy. A ``fully_shard`` call creates one group, or one
    per mesh when its ``shard_placement_fn`` selects several meshes. With one
    ``fully_shard`` call per transformer block, ``reshard="layer"`` releases one
    block at a time. A ``fully_shard([a, b])`` group spans both modules. The
    other settings apply through the stage module's FSDP state, so the stage
    module must be an FSDP root. A stage module that contains FSDP modules but
    is not one itself raises ``ValueError``. Apply ``fully_shard`` to the stage
    module as well.

    The policy sets the FSDP flags for the stage backward of each microbatch. A
    backward that ``loss_fn`` runs itself, for example in a chunked loss,
    manages its own FSDP settings.

    Args:
        reshard: When to release unsharded parameters.

            - ``"schedule"``: The schedule decides, as described above.
            - ``"layer"``: FSDP reshards each group after its forward and
              after its backward, and unshards it again before its next use.
              During each ``step()`` call, this sets
              ``reshard_after_forward=True`` on every FSDP module of the stage,
              and restores the previous setting when the call returns. Runtime
              schedules emit no ``UNSHARD`` or ``RESHARD`` actions, so
              ``max_active_stages`` and ``unshard_lookahead`` do not apply.
              Groups that only replicate parameters, such as ``replicate()``
              modules, raise ``ValueError``.
        reduce: When to reduce-scatter gradients.

            - ``"step"``: Once per stage, after its last microbatch. Unreduced
              gradients accumulate unsharded in the reduce dtype
              (``MixedPrecisionPolicy.reduce_dtype`` when set).
            - ``"microbatch"``: During every backward of the stage. FSDP
              reduce-scatters each group's gradients as soon as the group
              finishes, or right after the backward for a group whose inputs do
              not require gradients, and adds the result to the sharded
              gradients. Each reduce-scatter runs in the reduce dtype, but the
              running sum is held in the sharded gradient's dtype, so a
              narrower sharded gradient dtype increases rounding error and can
              overflow. Post-accumulate-grad hooks on the sharded parameters
              run once per microbatch instead of once per step. A hook that
              modifies parameters, for example an optimizer step in backward,
              must wait until every microbatch whose forward has run has
              finished its backward, since FSDP does not support modifying
              parameters between forward and backward.

              Each rank reduces in its own backward order, so every
              data-parallel rank must reduce the same groups in the same
              order. Each reduce-scatter includes only the parameters that
              received a gradient, so a parameter that some ranks do not use
              in a microbatch, such as an MoE expert that receives no tokens,
              needs ``set_reduce_scatter_unused_params(True)`` on its FSDP
              module. A group that some ranks do not use in a microbatch is
              not supported. At each stage's final gradient reduction, the
              data-parallel ranks all-gather a hash of the groups and
              parameters they reduced, in packing order, one small all-gather
              per reduction process group. At the end of ``step()``, with one
              host synchronization, the ranks of each reduction process group
              whose hashes differ raise ``RuntimeError``, after
              post-accumulate-grad hooks have run on the reduced gradients.
              This diagnostic catches mismatched reductions that complete; a
              mismatch that changes the number, size or dtype of the
              reductions can instead hang or fail in the collective. The check
              does not run during graph capture, e.g. with CUDA graphs, so
              captured steps and their replays are not checked. The default
              policy reduces all groups in a fixed order at the end of the step
              instead.
    """

    reshard: Literal["schedule", "layer"] = "schedule"
    reduce: Literal["step", "microbatch"] = "step"

    def __post_init__(self) -> None:
        if self.reshard not in ("schedule", "layer"):
            raise ValueError(
                f"reshard must be 'schedule' or 'layer', got {self.reshard!r}"
            )
        if self.reduce not in ("step", "microbatch"):
            raise ValueError(
                f"reduce must be 'step' or 'microbatch', got {self.reduce!r}"
            )

    @property
    def _requires_full_backward(self) -> bool:
        """Whether the policy needs one full backward per stage and microbatch."""
        # TODO: Support split-backward schedules (BACKWARD_INPUT and
        # BACKWARD_WEIGHT), see https://github.com/pytorch/pytorch/issues/202853.
        # FSDP's post-backward hook fires in the input pass, before the weight
        # pass produces the parameter gradients, and the weight pass fires no
        # pre-backward hooks, so FSDP's hooks cannot drive either setting there.
        return self.reshard != "schedule" or self.reduce != "step"
