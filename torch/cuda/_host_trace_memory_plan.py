"""Eager allocation/free scheduling for parameterized CUDA graph replay."""

from __future__ import annotations

import bisect
from dataclasses import dataclass
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Collection, Mapping


@dataclass(frozen=True)
class StepMemory:
    tensors: tuple[int, ...]  # allocations made as tensors, in tape order
    # the run's own temporaries in tape order: (allocation, its seq, the seq
    # of the last launch that uses it, or its own seq if none does)
    temporaries: tuple[tuple[int, int, int], ...]
    # the bases (allocation k, eager output len(allocations) + j) whose last
    # step this is
    drops: tuple[int, ...]
    # "eager" memory, a run with temporaries or `freed`: its allocations k in
    # tape order, each temporary's free (-1 - k) right after its last use and
    # each freed argument's (-1 - len(allocations) - a) right after its last
    # launch; else empty
    order: tuple[int, ...] = ()
    # the argument positions whose last step this is
    arguments: tuple[int, ...] = ()
    # "eager" memory: (argument, the seq of its last launch) of those of
    # `arguments` the run's launches use, which `order` frees
    freed: tuple[tuple[int, int], ...] = ()


@dataclass(frozen=True)
class MemoryPlan:
    outputs: tuple[int, ...]  # the output allocations, in tape order
    # per step of the tape, then one for the allocations after its last step
    steps: tuple[StepMemory, ...]


@dataclass(frozen=True)
class MemoryUsage:
    # Per allocation: its seq, earliest use, and last use, including stream spans.
    allocations: tuple[tuple[int, int, int], ...]
    ends: tuple[int, ...]
    runs: frozenset[int]
    escapes: Collection[int]
    used: Mapping[int, Collection[int]]
    touched: Collection[int]
    arguments: Mapping[int, Collection[int]]
    argument_launches: Mapping[int, tuple[int, int]]
    first: int = 0

    def lifetimes(self) -> tuple[list[int], set[int], dict[int, int]]:
        holding = [
            self.first + bisect.bisect(self.ends[self.first :], seq)
            for seq, _, _ in self.allocations
        ]
        local = {
            k
            for k in range(len(holding))
            if k not in self.escapes
            and k not in self.touched
            and holding[k] in self.runs
            and set(self.used.get(k, ())) <= {holding[k]}
        }
        last = dict(enumerate(holding))
        for b, steps in self.used.items():
            last[b] = max(steps)
        return holding, local, last


def plan_steps(
    usage: MemoryUsage,
    *,
    eager: bool = True,
    argument_frees: bool = True,
    pool: Collection[int] = (),
) -> MemoryPlan:
    """Make eager allocator requests in lifetime order, including dead arguments."""
    holding, local, last = usage.lifetimes()
    n_alloc = len(usage.allocations)
    first_seq = [first for _, first, _ in usage.allocations]
    last_seq = [last for _, _, last in usage.allocations]
    escapes, touched = usage.escapes, usage.touched
    arg_launch = usage.argument_launches
    last_arg: list[list[int]] = [[] for _ in range(len(usage.ends) + 1)]
    for a, s in usage.arguments.items():
        last_arg[max(s)].append(a)
    made: list[list[int]] = [[] for _ in range(len(usage.ends) + 1)]
    for k in range(n_alloc):
        if k not in pool:
            made[holding[k]].append(k)
    dropped: list[list[int]] = [[] for _ in range(len(usage.ends) + 1)]
    for b, s in last.items():
        if b not in escapes and b not in local and (b not in pool or b in touched):
            dropped[s].append(b)
    plan = []
    for i in range(len(usage.ends) + 1):
        tensors = tuple(k for k in made[i] if k not in local)
        temporaries = tuple(
            (k, first_seq[k], last_seq[k]) for k in made[i] if k in local
        )
        drops = tuple(dropped[i])
        arguments = tuple(last_arg[i]) if i < len(usage.ends) else ()
        order: tuple[int, ...] = ()
        freed: tuple[tuple[int, int], ...] = ()
        if eager:
            if argument_frees and i < len(usage.ends) and i in usage.runs:
                freed = tuple(
                    (a, arg_launch[a][1])
                    for a in arguments
                    if arg_launch.get(a, (-1,))[0] == i
                )
            events = [(first_seq[k], 0, k) for k in tensors]
            for k, seq, last_use in temporaries:
                events += [(seq, 0, k), (last_use, 1, -1 - k)]
            events += [(seq, 1, -1 - n_alloc - a) for a, seq in freed]
            order = tuple(e for *_, e in sorted(events)) if temporaries or freed else ()
        plan.append(StepMemory(tensors, temporaries, drops, order, arguments, freed))
    outputs = tuple(sorted(k for k in escapes if k < n_alloc))
    return MemoryPlan(outputs, tuple(plan))
