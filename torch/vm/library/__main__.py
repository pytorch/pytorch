"""python -m torch.vm.library [--write | --check]: the catalogue's table and page, made from ``torch.vm.library.live()``.

Without an argument it prints the page of the entries the library's modules list now. ``--write`` puts the table
where ``torch.vm.library.catalog()`` reads it and the page where ``python -m torch.vm library`` reads it
(``torch/vm/reference/library.md``); ``--check`` says whether both are those of this build's modules.
"""

import os
import sys

from torch.vm import library


def main(argv: list[str]) -> int:
    entries = library.live()
    made = {
        os.path.join(
            os.path.dirname(os.path.abspath(library.__file__)), library._TABLE
        ): library.table(entries),
        os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(library.__file__))),
            "reference",
            "library.md",
        ): library.page(entries),
    }
    if not argv:
        sys.stdout.write(library.page(entries))
        return 0
    if argv == ["--write"]:
        for path, text in made.items():
            with open(path, "w", encoding="utf-8") as f:
                f.write(text)
        return 0
    if argv == ["--check"]:
        stale = []
        for path, text in made.items():
            with open(path, encoding="utf-8") as f:
                if f.read() != text:
                    stale.append(path)
        for path in stale:
            print(f"{path}: differs from the entries of the library's modules")
        if not stale:
            print("up to date")
        return 1 if stale else 0
    raise SystemExit("usage: python -m torch.vm.library [--write | --check]")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
