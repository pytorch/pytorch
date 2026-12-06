# mypy: allow-untyped-defs
"""How much memory a span of a trial's settle took above what was held
when the span began (torch/vm/_trial.py: the whole settle; torch/vm/
_proof.py: one wide run of a judge).

Given: the CUDA devices of the region's tensors, and ``own``, which
returns the tensors the trial itself holds at the moment it is called.

Guarantees (``Peak.above()``, per device a number of bytes and whether it
is exact):
- On a CUDA device the number is of the device's allocator, so it counts
  everything the process took there during the span: the trial's tensors,
  what the operators, the passes and the kernels took while they ran, and
  what other threads took. It is EXACT where the span set a new maximum of
  the process (``torch.cuda.max_memory_allocated`` moved: the maximum is
  then the span's). Where it did not, the span needed no more than the
  process had needed before, and the number is the most that
  ``torch.cuda.memory_allocated`` showed at the moments the trial looked
  (between replays, every few operators of a wide run): not less than
  what the trial held, possibly less than what an operator took for a
  moment. Nothing of the process's statistics is reset: a caller that
  wants the exact number calls ``torch.cuda.reset_peak_memory_stats()``
  in front of the ask.
- On the CPU the number is COUNTED, never exact: the bytes of the
  storages of the trial's own tensors at the moments it looked (its
  scratch, the bytes aside, the outcomes it keeps per entry, a wide run's
  storages and values). What an operator, a pass or a kernel takes while
  it runs is not in it.

Costs: ``glance`` one call of ``torch.cuda.memory_allocated`` per device;
``look`` also one walk over the trial's tensors.
"""

from collections.abc import Callable, Iterable
from typing import Any

import torch


def _cpu(tensors: Iterable[Any]) -> int:
    seen: set[int] = set()
    count = 0
    for t in tensors:
        if isinstance(t, torch.Tensor) and t.device.type == "cpu":
            storage = t.untyped_storage()
            if storage._cdata not in seen:
                seen.add(storage._cdata)
                count += storage.nbytes()
    return count


class Peak:
    def __init__(self, devices: list[torch.device], own: Callable[[], list[Any]]):
        self.devices = list(devices)
        self.own = own
        self.base = {d: torch.cuda.memory_allocated(d) for d in self.devices}
        self.high = {d: torch.cuda.max_memory_allocated(d) for d in self.devices}
        self.top = dict(self.base)
        self.exact = dict.fromkeys(self.devices, False)
        self.cpu_base = self.cpu = _cpu(own())

    def glance(self) -> None:
        for d in self.devices:
            self.top[d] = max(self.top[d], torch.cuda.memory_allocated(d))

    def look(self, *more: Any) -> None:
        """``more``: tensors held now that ``own`` does not return."""
        self.glance()
        self.cpu = max(self.cpu, _cpu([*self.own(), *more]))

    def end(self) -> None:
        self.look()
        for d in self.devices:
            now = torch.cuda.max_memory_allocated(d)
            if now > self.high[d]:
                self.top[d] = max(self.top[d], now)
                self.exact[d] = True

    def above(self) -> dict[str, tuple[int, bool]]:
        out = {
            str(d): (self.top[d] - self.base[d], self.exact[d]) for d in self.devices
        }
        if self.cpu > self.cpu_base:
            out["cpu"] = (self.cpu - self.cpu_base, False)
        return out
