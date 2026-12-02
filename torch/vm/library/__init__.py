"""torch.vm.library: what ships for a kind of workload, found in one screen.

    python -m torch.vm library          the catalogue: one line per entry, by what you need
    python -m torch.vm library NAME     one entry in full: its knobs, guard and example
    torch.vm.library.catalog()          the same as data
    torch.vm.library.presets            for a KIND of workload, the pass list to try first
    python -m torch.vm kit NAME         four files for a kernel nobody wrote yet
    python -m torch.vm numbers          this machine's constants, measured now
    torch.vm.library.host               settings of the process (huge pages); off unless called

An entry is a dict with exactly the keys of ``KEYS``:

  ``name``     the dotted name of a callable (``torch.vm.passes.Effects``)
  ``needs``    which need of ``NEEDS`` it serves, then a colon and what it
               needs of the program: ``"kernels for a regime: the products
               of 1 to 8 rows"``; a word in backticks is a sign a report
               shows (a cut's key of ``torch.vm.hints``, a part of a
               kernel's name)
  ``knobs``    parameter -> (one line, its default); a parameter of the
               callable, which a test reads off its signature
  ``regime``   where it pays and what was measured there
  ``guard``    what it assumes, and what checks that or refuses
  ``example``  a run of ``python -m torch.vm.examples`` that prints it

A module of this package lists its entries as ``CATALOG``. ``live()`` is
the entries of every module, read off the modules; ``catalog()`` is the
same list read from a table that ships beside this file, each entry with
its need as ``group``; ``page()`` is the one screen made of it.

Guarantees
  Importing ``torch.vm`` imports nothing of this package, and importing
  this package imports none of its modules. ``catalog()``, ``page()`` and
  ``python -m torch.vm library`` import none either (a module of the
  library may load a model library that takes seconds): they read the
  table and the page, which ``python -m torch.vm.library --write`` makes
  of ``live()`` and a test holds equal to it. A module is imported when
  its piece is asked for: ``full(NAME)`` and ``resolve`` import the one
  an entry names, ``presets``, ``kit`` and ``numbers`` each their own.
"""

import ast
import importlib
import inspect
import pkgutil
import pprint
import re
from collections.abc import Callable
from importlib import resources
from typing import Any


__all__ = [
    "KEYS",
    "NEEDS",
    "catalog",
    "entry",
    "full",
    "kit",
    "knobs_of",
    "live",
    "numbers",
    "page",
    "put_checked",
    "resolve",
    "table",
]


KEYS = ("name", "needs", "knobs", "regime", "guard", "example")
# What somebody who optimizes a model needs, in the order of the page: the
# key, the heading, and the words that say it in an entry whose ``needs``
# does not begin with the heading (searched in order, the particular first).
NEEDS = (
    (
        "capture",
        "the model's own code as the engine can capture it",
        r"plain forward|forward as one region|rewrite|\bstores?\b|wrapper",
    ),
    ("loop", "a loop on the device", r"\bloop|steps per|driver"),
    (
        "lowering",
        "a lowering",
        r"lowering|\bbound\b|\bbind\b|recorded graph|CUDA graph",
    ),
    (
        "kernels",
        "kernels for a regime",
        r"kernel|product|attention|convolution|\brows?\b|token",
    ),
    (
        "first",
        "what to try first",
        r"preset|try first|recipe|pass list|in one call|kind of workload",
    ),
    ("kit", "a kernel nobody wrote yet", r"\bkit\b|template|nobody wrote"),
    ("constants", "the device's constants", r"constants|measured numbers"),
    ("host", "the host's own time", r"host's own time|huge pages"),
)
# One screen.
PAGE_LINES, PAGE_WIDTH = 70, 150
# The modules whose entries come first, in this order; then every other
# module of the package that has a CATALOG, by name.
_FIRST = ("_shipped", "presets", "_kit", "_numbers", "decode_step", "greedy_decode")
_TABLE = "catalog.txt"
_PREFIXES = ("torch.vm.", "library.")
# The signs at the end of a `needs` (what a report shows), which the page leaves out.
_SIGNS = re.compile(r"\s*\((?:cuts|kernels) [^()]*\)$")


def _need(entry: dict[str, Any]) -> tuple[str, str]:
    """(the key of the entry's need, what it needs of the program)."""
    needs = entry["needs"]
    for key, heading, _ in NEEDS:
        if needs.lower().startswith(heading.lower()):
            return key, needs[len(heading) :].lstrip(" :;,.")
    # The words of the particular needs are asked first: a preset "for a
    # loop" is something to try first, a kit "for a kernel" is the kit.
    for key, _, words in (*NEEDS[4:], *NEEDS[:4]):
        if re.search(words, needs, re.IGNORECASE):
            return key, needs
    raise ValueError(
        f"the entry {entry['name']!r} states none of the needs of torch.vm.library.NEEDS in its `needs`: {needs!r}"
    )


def _checked(entry: Any, module: str) -> dict[str, Any]:
    if not isinstance(entry, dict) or tuple(sorted(entry)) != tuple(sorted(KEYS)):
        found = sorted(entry) if isinstance(entry, dict) else type(entry).__name__
        raise ValueError(
            f"an entry of {module}.CATALOG has the keys {found}, not exactly {sorted(KEYS)}"
        )
    for key in KEYS:
        if not isinstance(entry[key], dict if key == "knobs" else str):
            raise ValueError(f"{module}.CATALOG: {key!r} of {entry.get('name')!r}")
    _need(entry)
    return {key: entry[key] for key in KEYS}


def _modules() -> list[str]:
    names = {m.name for m in pkgutil.iter_modules(__path__)} - {"__main__"}
    return [m for m in _FIRST if m in names] + sorted(names - set(_FIRST))


def live() -> list[dict[str, Any]]:
    """Every entry of the library, read off its modules: the ``CATALOG`` of
    each module of this package, checked for the six keys and for a need.
    Imports every module of the package (not what a piece compiles)."""
    out: list[dict[str, Any]] = []
    for name in _modules():
        module = importlib.import_module(f"{__name__}.{name}")
        for entry in getattr(module, "CATALOG", ()):
            out.append(_checked(entry, module.__name__))
    names = [e["name"] for e in out]
    twice = sorted({n for n in names if names.count(n) > 1})
    if twice:
        raise ValueError(f"listed twice in the library's catalogue: {twice}")
    return out


def table(entries: list[dict[str, Any]] | None = None) -> str:
    """The text of the table ``catalog()`` reads: the entries as a Python
    literal."""
    entries = live() if entries is None else entries
    plain = [{key: e[key] for key in KEYS} for e in entries]
    return pprint.pformat(plain, width=PAGE_WIDTH, sort_dicts=False) + "\n"


def catalog() -> list[dict[str, Any]]:
    """Every entry of the library, each with ``group`` (the key of its need
    in ``NEEDS``): read from the table that ships with the package, so no
    module of the library is imported."""
    text = resources.files(__name__).joinpath(_TABLE).read_text(encoding="utf-8")
    return [{**e, "group": _need(e)[0]} for e in ast.literal_eval(text)]


def _short(name: str, parts: int = 1) -> str:
    """``name`` without ``torch.vm.``; with ``parts`` 2 also without
    ``library.``, as the page lists it."""
    for prefix in _PREFIXES[:parts]:
        name = name.removeprefix(prefix)
    return name


def entry(name: str, entries: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """The entry ``name``: its full name, its name as the page lists it,
    or the end of it (``fuse_linears``) where only one entry ends so."""
    entries = catalog() if entries is None else entries
    for parts in (0, 1, 2):
        found = [e for e in entries if _short(e["name"], parts) == name]
        if found:
            return found[0]
    found = [e for e in entries if e["name"].endswith("." + name)]
    if len(found) != 1:
        some = ", ".join(_short(e["name"]) for e in (found or entries))
        raise LookupError(
            f"{'several entries end' if found else 'no entry ends'} in {name!r}: {some}"
        )
    return found[0]


def resolve(name: str) -> Callable:
    """The callable an entry's ``name`` is the dotted name of."""
    parts = name.split(".")
    for cut in range(len(parts), 0, -1):
        try:
            found: Any = importlib.import_module(".".join(parts[:cut]))
        except ImportError:
            continue
        for attr in parts[cut:]:
            found = getattr(found, attr)
        return found
    raise LookupError(f"no module on the way to {name!r}")


def knobs_of(target: Any) -> tuple[dict[str, Any], bool, Any]:
    """Where an entry's knobs are found on the callable it names: (its
    parameters by name, whether it hands further keywords on, its module).
    An operator made with ``torch.library.custom_op`` is asked by the
    function it was made of. A knob is one of the parameters; or a keyword
    that a callable which takes ``**keywords`` hands to what it builds; or
    a setting of the callable's module, by its name there."""
    made_of = getattr(target, "_init_fn", target)
    parameters = dict(inspect.signature(made_of).parameters)
    hands_on = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters.values())
    return parameters, hands_on, inspect.getmodule(made_of)


def _knob(value: Any) -> tuple[str, str]:
    """(the line, the default as text) of a knob written as (line, default)
    or as one line."""
    if isinstance(value, (tuple, list)) and len(value) == 2:
        return str(value[0]), repr(value[1])
    return str(value), ""


def _cut(text: str, width: int) -> str:
    """``text`` in ``width`` columns: whole where it fits, else cut behind
    a whole word (where there is a space in front of the column)."""
    text = " ".join(text.split())
    if len(text) <= width:
        return text
    head = text[: width - 3]
    if text[width - 3] != " " and " " in head:
        head = head.rsplit(" ", 1)[0]
    return head.rstrip() + "..."


def _price(guard: str) -> str | None:
    """What a kernel costs in accuracy, where its ``guard`` states a
    measurement: the clause that names an error (or "bit for bit"), from
    the measurement on."""
    for clause in re.split(r"; ", guard):
        if re.search(r"\berrors?\b|bit for bit", clause):
            return (
                clause.split("): ", 1)[-1] if clause.startswith("measured") else clause
            )
    return None


def page(entries: list[dict[str, Any]] | None = None) -> str:
    """The catalogue as one screen: by need, one line per entry with its
    name, what it needs of the program, and where it pays (its regime up
    to the first semicolon); under a kernel, what a measurement says it
    costs."""
    entries = catalog() if entries is None else entries
    entries = [e if "group" in e else {**e, "group": _need(e)[0]} for e in entries]
    shown = [
        (e, _short(e["name"], 2), _cut(_SIGNS.sub("", _need(e)[1]), 46))
        for e in entries
    ]
    names = max((len(name) for _, name, _ in shown), default=0) + 2
    needs = max((len(need) for _, _, need in shown), default=0)
    lines = [
        "# torch.vm library: what ships, by what you need. One entry in full (knobs, regime, guard, example): python -m torch.vm library NAME",
        "Each line: the name under torch.vm (or torch.vm.library)  what it needs of the program | where it pays; `costs`: the error a trial",
        "measured for a kernel. presets.suggest(fn) names the preset to try first. `-`: nothing ships for the need.",
    ]
    for key, heading, _ in NEEDS:
        lines.append(f"## {heading}")
        mine = [row for row in shown if row[0]["group"] == key]
        for e, name, need in mine:
            head = f"  {name:<{names}}{need:<{needs}} | "
            where = e["regime"].split("; ")[0]
            lines.append(head + _cut(where, PAGE_WIDTH - len(head)))
            price = _price(e["guard"]) if key == "kernels" else None
            if price is not None:
                lines.append("      costs: " + _cut(price, PAGE_WIDTH - 13))
        if not mine:
            lines.append("  -")
    return "\n".join(lines) + "\n"


def full(name: str, entries: list[dict[str, Any]] | None = None) -> str:
    """One entry in full: what ``python -m torch.vm library NAME`` prints.
    Imports the module the entry names, for its signature and what its
    documentation begins with."""
    e = entry(name, entries)
    e = e if "group" in e else {**e, "group": _need(e)[0]}
    target = resolve(e["name"])
    try:
        signature = str(inspect.signature(getattr(target, "_init_fn", target)))
    except (TypeError, ValueError):
        signature = "(...)"
    heading = next(h for k, h, _ in NEEDS if k == e["group"])
    lines = [f"{e['name']}{signature}", f"  need:    {heading}: {_need(e)[1]}"]
    lines += [f"  regime:  {e['regime']}", f"  guard:   {e['guard']}"]
    if not e["knobs"]:
        lines.append("  knobs:   none")
    for i, (knob, value) in enumerate(e["knobs"].items()):
        line, default = _knob(value)
        lines.append(
            f"  {'knobs:' if i == 0 else '      '}   {knob}{' = ' + default if default else ''}: {line}"
        )
    lines.append(f"  example: python -m torch.vm.examples.{e['example']}")
    doc = inspect.getdoc(target) or ""
    if doc:
        lines.append("  " + " ".join(doc.split("\n\n")[0].split()))
    return "\n".join(lines) + "\n"


def kit(name: str, directory: str = ".") -> list[str]:
    """Writes the four files of a kernel of your own (``NAME_kernel.py``,
    ``NAME_pass.py``, ``NAME_test.py``, ``NAME_trial.py``) into
    ``directory`` and returns their paths: ``python -m torch.vm kit NAME``."""
    from torch.vm.library import _kit

    return _kit.write(name, directory)


def put_checked(gm: Any, kernels: Any, launched: Any = None) -> list[Any]:
    """Puts each ``vm.Kernel`` in the place of its nodes behind the
    strongest check its graph allows, and says in ``torch.vm.explain``
    which: on the traced run's values where those can be computed a second
    time; else on one run of the graph on copies of what it writes; else,
    where ``launched`` gives it (per kernel ``(key, make, kernel, plain)``
    or None), on tensors made for it alone. ``python -m torch.vm checks``
    has what each check proves and what it does not."""
    from torch.vm.library import _put

    return _put.put_checked(gm, kernels, launched)


def numbers(device: str | None = None) -> dict[str, Any]:
    """This machine's constants, measured now in a process of their own
    (under a minute): what ``python -m torch.vm numbers`` prints, as data."""
    from torch.vm.library import _numbers

    return _numbers.measured(device)


def __getattr__(name: str) -> Any:
    # torch.vm.library.presets is imported when it is first asked for.
    if name == "presets":
        return importlib.import_module(f"{__name__}.presets")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
