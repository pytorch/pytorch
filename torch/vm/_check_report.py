# mypy: allow-untyped-defs
"""What torch.vm.check hands back (torch/vm/_check.py has the call).

``Row``: one line of the report, as the call fills it. ``Report``: the
rows as dicts, ``ok``, and the screen: a head line (who against whom, how
values were compared), the warm-up, one line per change, the notes of the
judges, and a last line: ``RIGHT under K of K changes``, the first
difference in full, or "nothing compiled was checked".
"""

import dataclasses
from typing import Any


WRITTEN = "the program as written"


@dataclasses.dataclass
class Row:
    """One line of the report. ``verdict``: "same", "differs" or "not
    applicable"; ``call`` (from 1) and ``what`` of a difference; ``why``
    of a change that is not applicable; ``runs``: region runs of the
    compiled side's ``calls`` calls, ``as_written`` how many of those ran
    no region; ``moved``: whether the answer of the program as written is
    another than with nothing changed, ``moves`` whether the change is
    one that should move it; ``after``: region runs per call of two calls
    made once the change was undone."""

    name: str
    says: str = ""
    verdict: str = "same"
    call: int | None = None
    what: str | None = None
    why: str | None = None
    calls: int = 0
    runs: int = 0
    as_written: int = 0
    moved: bool | None = None
    moves: bool = False
    after: float | None = None
    seconds: float = 0.0


class Report:
    """What ``torch.vm.check`` found: ``ok``, ``rows`` (one dict per line:
    the fields of ``Row``), ``warm`` (the warm-up's calls), ``judged`` (how
    values were compared), ``seconds``; ``str(report)`` is the screen."""

    def __init__(self, title: str, judged: str) -> None:
        self.title, self.judged = title, judged
        self.rows: list[dict[str, Any]] = []
        self.ok = False
        self.warm = 0
        self.checked = True
        self.notes: list[str] = []
        self.seconds = 0.0

    def __repr__(self) -> str:
        return str(self)

    def _line(self, row: dict[str, Any], base: float | None) -> str:
        if row["verdict"] == "not applicable":
            return f"  {row['name']:<19} not applicable: {row['why']}"
        per_call = row["runs"] / row["calls"] if row["calls"] else 0.0
        runs = f"{per_call:.1f}" if base is None else f"{base:.1f} -> {per_call:.1f}"
        stays = bool(base) and row["after"] is not None and row["after"] < base
        if stays:
            runs += f", {row['after']:.1f} once it is undone"
        if row["verdict"] == "differs":
            what = row["what"] if len(row["what"]) < 100 else row["what"][:97] + "..."
            text = f"DIFFERS at call {row['call']}: {what}"
        else:
            text = "same"
            if row["as_written"]:
                text += f"; as written: {row['as_written']} of {row['calls']} calls"
            if stays and not row["after"]:
                text += ", and it STAYS as written"
            if row["moved"] is False and row["moves"]:
                text += " (the program's answer did not move: this says little)"
        return f"  {row['name']:<19} {text}  [region runs per call {runs}; {row['seconds']:.2f} s]"

    def __str__(self) -> str:
        lines = [f"torch.vm.check: {self.title}; compared {self.judged}"]
        lines.append(f"warm-up: {self.warm} call(s) of the compiled function")
        first = self.rows[0] if self.rows else None
        base = first["runs"] / first["calls"] if first and first["calls"] else None
        for k, row in enumerate(self.rows):
            lines.append(self._line(row, None if k == 0 else base))
        lines += [f"  note: {n}" for n in self.notes]
        lines.append(self.last())
        return "\n".join(lines) + "\n"

    def last(self) -> str:
        if not self.checked:
            return f"nothing compiled was checked: no region ran in the warm-up's {self.warm} call(s) (torch.vm.regions(compiled) says why)"
        made = [r for r in self.rows[1:] if r["verdict"] != "not applicable"]
        out = len(self.rows) - 1 - len(made)
        wrong = [r for r in self.rows if r["verdict"] == "differs"]
        tail = f" ({out} not applicable)" if out else ""
        if not wrong:
            base = self.rows[0]["runs"]
            lost = [r["name"] for r in made if base and r["after"] == 0]
            if lost:
                tail += f"; no region has run since {lost[0]}: right, and no faster than the program as written"
            return f"RIGHT under {len(made)} of {len(made)} changes{tail}; {self.seconds:.1f} s"
        first = wrong[0]
        if first is self.rows[0]:
            return f"WRONG with nothing changed (no change was made): call {first['call']}: {first['what']}"
        right = len(made) - len(wrong)
        return f"WRONG: right under {right} of {len(made)} changes{tail}; the first difference: {first['name']}, call {first['call']}: {first['what']}"
