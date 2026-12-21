"""The runtime dependencies a CD wheel declares, per build variant.

tools/metadata/dependencies.py picks them by PYTORCH_BUILD_PROFILE and
PYTORCH_VARIANT. Until CD uses that path, the lists it yields have to equal the
ones .github/scripts/generate_binary_build_matrix.py passes today.
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from packaging.requirements import Requirement


REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools" / "metadata"))
sys.path.insert(0, str(REPO / ".github" / "scripts"))

# pyrefly: ignore [missing-import]
import dependencies

# pyrefly: ignore [missing-import]
import generate_binary_build_matrix as matrix


sys.path.remove(str(REPO / "tools" / "metadata"))
sys.path.remove(str(REPO / ".github" / "scripts"))
# tools/metadata/_common.py shares its module name with .ci/wheel/_common.py.
# Drop it from the cache so a later test importing the CD scripts gets theirs.
sys.modules.pop("_common", None)

PUBLISHED = ["cu132", "cu134", "cu135", "rocm10.1", "rocm10.2", "rocmpreview", "xpu"]
DEVICES = matrix.ROCM_PREVIEW_DEVICES


def canon(reqs: list[str]) -> list[str]:
    return sorted(str(Requirement(r)) for r in reqs)


def split(reqs: str) -> list[str]:
    return [r.strip() for r in reqs.split("|") if r.strip()]


def legacy(variant: str) -> list[str]:
    """What the matrix script passes for this variant, all platforms together."""
    table = matrix.PYTORCH_EXTRA_INSTALL_REQUIREMENTS
    if variant.startswith("cu"):
        version = f"{variant[2:4]}.{variant[4:]}"
        return split(table[version]["linux"]) + split(table[version]["windows"])
    if variant == "rocmpreview":
        pin = dependencies._pin("ci_commit_pins/rocm-preview.txt")
        return [f"{r}=={pin}" for r in split(table[matrix.ROCM_PREVIEW.arch])]
    if variant.startswith("rocm"):
        return split(table[variant.removeprefix("rocm")])
    return split(table[variant])


class TestVariantRequirements(unittest.TestCase):
    def requirements(self, variant: str, **env: str) -> list[str]:
        env.setdefault("PYTORCH_ROCM_ARCH", DEVICES)
        return dependencies.variant_requirements(variant, env)

    def test_published_variants_are_the_matrix(self) -> None:
        archs = matrix.CUDA_ARCHES + matrix.ROCM_ARCHES + matrix.ROCM_PREVIEW_ARCHES
        tokens = {matrix.translate_desired_cuda(matrix.arch_type(a), a) for a in archs}
        self.assertEqual(sorted(tokens | {"xpu"}), sorted(PUBLISHED))

    def test_lists_equal_what_cd_passes_today(self) -> None:
        for variant in PUBLISHED:
            with self.subTest(variant=variant):
                got = self.requirements(variant)
                self.assertEqual(canon(got[:-1]), canon(legacy(variant)))

    def test_rocmpreview_strict_target_has_no_extra_of_its_own(self) -> None:
        pin = dependencies._pin("ci_commit_pins/rocm-preview.txt")
        archs = "gfx942;gfx1250;gfx1250-strict"
        got = self.requirements("rocmpreview", PYTORCH_ROCM_ARCH=archs)
        self.assertEqual(got[0], f"rocm[libraries,device-gfx942,device-gfx1250]=={pin}")

    def test_cpu_has_none(self) -> None:
        self.assertEqual(self.requirements("cpu"), [])

    def test_variant_without_a_group_is_an_error(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "rt-cu000"):
            self.requirements("cu000")

    def test_rocmpreview_needs_its_devices(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "PYTORCH_ROCM_ARCH"):
            self.requirements("rocmpreview", PYTORCH_ROCM_ARCH="")

    def test_triton_follows_the_backend_and_the_version(self) -> None:
        version = dependencies._pin("triton_version.txt")
        commit = dependencies._pin("ci_commit_pins/triton.txt")[:8]
        linux = "platform_system == 'Linux' and python_version < '3.16'"
        cases = [
            ("cu132", "2.16.0", f"triton~={version}; {linux}"),
            ("cu132", "2.16.0.dev20261118", f"triton=={version}+git{commit}; {linux}"),
            ("rocm10.1", "2.16.0", f"triton-rocm~={version}; {linux}"),
            (
                "rocmpreview",
                "2.16.0.dev20261118",
                f"triton-rocm=={version}+git{commit}; {linux}",
            ),
        ]
        for variant, torch_version, want in cases:
            with self.subTest(variant=variant, version=torch_version):
                got = self.requirements(variant, PYTORCH_BUILD_VERSION=torch_version)
                self.assertEqual(got[-1], want)
        xpu = self.requirements("xpu", PYTORCH_BUILD_VERSION="2.16.0")[-1]
        xpu_version = dependencies._pin("triton_xpu_version.txt")
        self.assertEqual(xpu, f"triton-xpu~={xpu_version}; python_version < '3.16'")

    def test_windows_rocm_triton_has_its_own_pins(self) -> None:
        pins = dependencies.WINDOWS_PINS
        version = dependencies._pin("triton_windows_version.txt", pins)
        commit = dependencies._pin("triton-windows.txt", pins)[:8]
        windows = "platform_system == 'Windows' and python_version < '3.16'"
        dev = {"PYTORCH_BUILD_VERSION": "2.16.0.dev20261118"}
        win32 = patch.object(dependencies, "sys", SimpleNamespace(platform="win32"))
        gil = patch.object(dependencies.sysconfig, "get_config_var")
        with win32, gil as get_config_var:
            get_config_var.return_value = 0
            got = self.requirements("rocm10.2", PYTORCH_BUILD_VERSION="2.16.0")
            self.assertEqual(got[-1], f"triton-rocm~={version}; {windows}")
            got = self.requirements("rocm10.2", **dev)
            self.assertEqual(got[-1], f"triton-rocm=={version}+git{commit}; {windows}")
            got = self.requirements("rocm10.2", FBTRITON="1", **dev)
            self.assertEqual(got[-1], f"fbtriton~={version}; {windows}")
            cuda = self.requirements("cu132", PYTORCH_BUILD_VERSION="2.16.0")
            self.assertIn("'Linux'", cuda[-1])
            get_config_var.return_value = 1
            got = self.requirements("rocm10.2", **dev)
            self.assertFalse(any("triton" in r for r in got), got)

    def test_fbtriton_replaces_cuda_and_rocm_triton(self) -> None:
        version = dependencies._pin("triton_version.txt")
        for variant in ("cu132", "rocm10.1"):
            got = self.requirements(
                variant, FBTRITON="1", PYTORCH_BUILD_VERSION="2.16.0.dev20261118"
            )[-1]
            self.assertTrue(got.startswith(f"fbtriton~={version};"), got)


class TestProviderRule(unittest.TestCase):
    def dependencies(self, **env: str) -> list[str]:
        keep = {k: v for k, v in os.environ.items() if not k.startswith("PYTORCH_")}
        keep.pop("BUILD_PYTHON_ONLY", None)
        # scikit-build-core resolves PYTORCH_VARIANT into the variant setting.
        variant = env.pop("PYTORCH_VARIANT", None)
        settings = {} if variant is None else {"variant": variant}
        with patch.dict(os.environ, {**keep, **env}, clear=True):
            return dependencies.dynamic_metadata(settings, {})["dependencies"]

    def test_other_settings_are_rejected(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "only takes the variant setting"):
            dependencies.dynamic_metadata({"variant": "cu132", "extra": "1"}, {})

    def test_only_the_cd_profile_declares_variant_dependencies(self) -> None:
        base = dependencies.BASE_DEPENDENCIES
        self.assertEqual(self.dependencies(), base)
        self.assertEqual(self.dependencies(PYTORCH_VARIANT="cu132"), base)
        ci = self.dependencies(PYTORCH_VARIANT="cu132", PYTORCH_BUILD_PROFILE="ci")
        self.assertEqual(ci, base)
        cd = self.dependencies(PYTORCH_VARIANT="cu132", PYTORCH_BUILD_PROFILE="cd")
        self.assertEqual(cd[: len(base)], base)
        self.assertEqual(
            cd[len(base) :], dependencies.variant_requirements("cu132", {})
        )
        cpu = self.dependencies(PYTORCH_VARIANT="cpu", PYTORCH_BUILD_PROFILE="cd")
        self.assertEqual(cpu, base)

    def test_explicit_requirements_come_on_top(self) -> None:
        got = self.dependencies(
            PYTORCH_VARIANT="cu132",
            PYTORCH_BUILD_PROFILE="cd",
            PYTORCH_EXTRA_INSTALL_REQUIREMENTS="example-a | example-b",
        )
        self.assertEqual(got[-2:], ["example-a", "example-b"])


if __name__ == "__main__":
    unittest.main()
