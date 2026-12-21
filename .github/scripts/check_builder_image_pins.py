#!/usr/bin/env python3
"""Check a CUDA manywheel builder image against the Linux wheel pins.

Copies /usr/local/cuda-<version>/include and version.json out of the image
(without running it, so an aarch64 image can be checked on an x86_64 host) and
runs check_cuda_requirement_pins from build_env_setup.py on them, the same check
the wheel build runs. This covers libraries bundled in the CUDA runfile, such as
cuSOLVER, whose versions are not written anywhere in the repo.
"""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / ".github" / "scripts"))
sys.path.insert(0, str(REPO_ROOT / ".ci" / "wheel" / "linux"))

from build_env_setup import check_cuda_requirement_pins
from generate_binary_build_matrix import PYTORCH_EXTRA_INSTALL_REQUIREMENTS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", required=True, help="CUDA version, e.g. 13.4")
    parser.add_argument("--image", required=True, help="pulled builder image")
    parser.add_argument("--platform", default="linux/amd64")
    args = parser.parse_args()

    cuda_dir = f"/usr/local/cuda-{args.cuda}"
    container = subprocess.check_output(
        ["docker", "create", "--platform", args.platform, args.image], text=True
    ).strip()
    with tempfile.TemporaryDirectory() as tmp:
        try:
            for name in ("include", "version.json"):
                subprocess.run(
                    [
                        "docker",
                        "cp",
                        "-L",
                        f"{container}:{cuda_dir}/{name}",
                        f"{tmp}/{name}",
                    ],
                    check=True,
                )
        finally:
            subprocess.run(
                ["docker", "rm", container], check=True, stdout=subprocess.DEVNULL
            )
        requirements = PYTORCH_EXTRA_INSTALL_REQUIREMENTS[args.cuda]["linux"]
        errors = check_cuda_requirement_pins(requirements, Path(tmp))

    if errors:
        sys.exit(
            f"{args.image}: the CUDA {args.cuda} Linux wheel requirements do not match "
            "the libraries in the builder image:\n  " + "\n  ".join(errors)
        )
    print(
        f"{args.image}: CUDA {args.cuda} Linux wheel requirements match the builder image"
    )


if __name__ == "__main__":
    main()
