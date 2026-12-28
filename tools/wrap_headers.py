"""Stage PyTorch's headers for install, with stable-ABI guards.

Headers are wrapped so they emit a compile error when included with
TORCH_STABLE_ONLY or TORCH_TARGET_VERSION defined. Certain directories (stable
API, headeronly, AOTI shims) are copied unwrapped.

Called at build time by cmake/WrapHeaders.cmake, which writes the manifest: one
"source|destination|patterns|excluded subdirectory" line per file or directory.
"""

from __future__ import annotations

import argparse
import fnmatch
import os
import pathlib


HEADER_EXTENSIONS = (".h", ".hpp", ".cuh")

UNWRAPPED_PREFIXES = (
    "torch/headeronly/",
    "torch/csrc/stable/",
    "torch/csrc/inductor/aoti_torch/c/",
    "torch/csrc/inductor/aoti_torch/generated/",
)

PREFIX = b"#if !defined(TORCH_STABLE_ONLY) && !defined(TORCH_TARGET_VERSION)\n"
SUFFIX = (
    b"\n#else\n"
    b'#error "This file should not be included when either '
    b'TORCH_STABLE_ONLY or TORCH_TARGET_VERSION is defined."\n'
    b"#endif  // !defined(TORCH_STABLE_ONLY) && !defined(TORCH_TARGET_VERSION)\n"
)


def read_manifest(manifest: pathlib.Path) -> tuple[dict[str, str], list[str]]:
    """Return {staged relative path: source} and the directories searched."""
    headers: dict[str, str] = {}
    searched = []
    for line in manifest.read_text(encoding="utf-8").splitlines():
        src, dest, patterns, exclude = line.split("|")
        if not patterns:
            rel = os.path.normpath(os.path.join(dest, os.path.basename(src)))
            headers[pathlib.PurePath(rel).as_posix()] = src
            continue
        excluded = os.path.normpath(os.path.join(src, exclude)) if exclude else None
        for root, dirs, files in os.walk(src):
            dirs[:] = [d for d in dirs if os.path.join(root, d) != excluded]
            searched.append(root)
            rel_root = os.path.join(dest, os.path.relpath(root, os.path.dirname(src)))
            for name in files:
                if any(fnmatch.fnmatch(name, p) for p in patterns.split(",")):
                    rel = os.path.normpath(os.path.join(rel_root, name))
                    headers[pathlib.PurePath(rel).as_posix()] = os.path.join(root, name)
    return headers, searched


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=pathlib.Path)
    parser.add_argument("staging_dir", type=pathlib.Path)
    parser.add_argument("stamp", type=pathlib.Path)
    args = parser.parse_args()

    headers, searched = read_manifest(args.manifest)

    for rel, src in headers.items():
        content = pathlib.Path(src).read_bytes()
        if rel.endswith(HEADER_EXTENSIONS) and not rel.startswith(UNWRAPPED_PREFIXES):
            content = PREFIX + content + SUFFIX
        staged = args.staging_dir / rel
        # Leave unchanged headers alone so that they are not installed again.
        if not staged.exists() or staged.read_bytes() != content:
            staged.parent.mkdir(parents=True, exist_ok=True)
            staged.write_bytes(content)

    for staged in args.staging_dir.rglob("*"):
        if (
            staged.is_file()
            and staged.relative_to(args.staging_dir).as_posix() not in headers
        ):
            staged.unlink()

    # Directories are inputs too, so that added and removed headers are noticed.
    inputs = [
        pathlib.Path(p).as_posix().replace(" ", "\\ ")
        for p in (*headers.values(), *searched)
    ]
    depfile = args.stamp.with_name(args.stamp.name + ".d")
    target = args.stamp.as_posix().replace(" ", "\\ ")
    depfile.write_text(f"{target}: {' '.join(inputs)}\n", encoding="utf-8")
    args.stamp.touch()


if __name__ == "__main__":
    main()
