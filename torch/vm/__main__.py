"""python -m torch.vm [PAGE]: prints the skill (no argument) or a reference page: api | regions | rewrites | library | profile | checks | check.

python -m torch.vm library NAME       one entry of the library in full
python -m torch.vm kit NAME [--dir D] the four files of a kernel of your own
python -m torch.vm numbers [DEVICE]   this machine's constants, measured now
"""

import sys
from importlib import resources


PAGES = ("api", "regions", "rewrites", "library", "profile", "checks", "check")
TOOLS = ("library NAME", "kit NAME [--dir D]", "numbers [DEVICE]")


def main(argv: list[str]) -> int:
    root = resources.files("torch.vm")
    if not argv:
        text = root.joinpath("SKILL.md").read_text(encoding="utf-8")
    elif argv[0] == "library" and len(argv) == 2:
        from torch.vm import library

        try:
            text = library.full(argv[1])
        except LookupError as e:
            print(e, file=sys.stderr)
            return 2
    elif argv[0] == "kit":
        from torch.vm.library import _kit

        return _kit.main(argv[1:])
    elif argv[0] == "numbers":
        from torch.vm.library import _numbers

        return _numbers.main(argv[1:])
    elif argv[0] in PAGES and len(argv) == 1:
        text = root.joinpath("reference", argv[0] + ".md").read_text(encoding="utf-8")
    else:
        print(
            f"usage: python -m torch.vm [{' | '.join(PAGES)}] | {' | '.join(TOOLS)}",
            file=sys.stderr,
        )
        return 2
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
