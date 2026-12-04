"""The torch.variant build token, resolved with scikit-build-core's own reader.

The rule under test: PYTORCH_VARIANT (or -C torch.variant=...) keys the build
tree and the editable install tree, env wins over -C, unset keeps the plain
build/ layout, and any value outside the declared vocabulary fails the build.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch


try:
    import tomllib
except ImportError:  # Python < 3.11
    import tomli as tomllib  # type: ignore[no-redef]

try:
    # pyrefly: ignore [missing-import]
    from scikit_build_core import __version__ as SKBC_VERSION

    # pyrefly: ignore [missing-import]
    from scikit_build_core.settings.skbuild_read_settings import SettingsReader
except ImportError:  # the class below is skipped, so the name stays unused
    SKBC_VERSION = "0"


REPO = Path(__file__).resolve().parents[2]
PYPROJECT = REPO / "pyproject.toml"
PRESETS = REPO / "CMakePresets.json"
PRESET_DIR = REPO / "cmake" / "presets"
# Presets that are not variants: a different build path, not another backend.
BUILD_PATH_PRESETS = ["cpu-tsan"]
PROFILES = ("ci", "cd")
PLATFORMS = (
    "linux-x86_64",
    "linux-aarch64",
    "linux-s390x",
    "windows-x86_64",
    "windows-arm64",
    "macos-arm64",
)
FAMILIES = ("cpu", "cuda", "rocm", "xpu")
SETTING = "torch.variant"
ENV_NAME = "PYTORCH_VARIANT"
SCRUBBED = (ENV_NAME, "SKBUILD_BUILD_DIR", "SKBUILD_EDITABLE_REBUILD_DIR")


def _presets(path: Path) -> list[dict]:
    with open(path, "rb") as f:
        return json.load(f)["configurePresets"]


def _version_tuple(version: str) -> tuple[int, ...]:
    return tuple(int(x) for x in re.findall(r"\d+", version)[:3])


def _skbc_at_least(version: str) -> bool:
    return _version_tuple(SKBC_VERSION) >= _version_tuple(version)


def _overrides() -> list[dict]:
    with open(PYPROJECT, "rb") as f:
        return tomllib.load(f)["tool"]["scikit-build"]["overrides"]


def declared_variants() -> list[str]:
    """The values with an override block of their own, in file order."""
    values = []
    for block in _overrides():
        cond = block.get("if", {}).get("config-setting", {}).get(SETTING)
        if cond is not None and not cond.startswith("^"):
            values.append(cond)
    return values


def rejection_regex() -> str:
    (regex,) = [
        block["if"]["config-setting"][SETTING]
        for block in _overrides()
        if block.get("fail")
        and block.get("if", {})
        .get("config-setting", {})
        .get(SETTING, "")
        .startswith("^")
    ]
    return regex


@unittest.skipUnless(
    _skbc_at_least("1.1.1"), f"scikit-build-core >= 1.1.1 needed, have {SKBC_VERSION}"
)
class TestVariantToken(unittest.TestCase):
    def resolve(
        self,
        config_settings: dict[str, str] | None = None,
        env: dict[str, str] | None = None,
    ):
        base = {k: v for k, v in os.environ.items() if k not in SCRUBBED}
        base.update(env or {})
        return SettingsReader.from_file(PYPROJECT, config_settings, env=base).settings

    def test_unset_keeps_plain_build_dir(self) -> None:
        s = self.resolve()
        self.assertEqual(s.build_dir, "build")
        self.assertEqual(s.editable.rebuild_dir, "build/install/{wheel_tag}")
        self.assertFalse(s.fail)

    def test_environment_keys_both_trees(self) -> None:
        for v in declared_variants():
            with self.subTest(variant=v):
                s = self.resolve(env={ENV_NAME: v})
                self.assertEqual(s.build_dir, f"build/{v}")
                self.assertEqual(
                    s.editable.rebuild_dir, f"build/{v}/install/{{wheel_tag}}"
                )
                self.assertFalse(s.fail)

    def test_flag_keys_both_trees(self) -> None:
        for v in declared_variants():
            with self.subTest(variant=v):
                s = self.resolve({SETTING: v})
                self.assertEqual(s.build_dir, f"build/{v}")
                self.assertEqual(
                    s.editable.rebuild_dir, f"build/{v}/install/{{wheel_tag}}"
                )

    def test_environment_wins_over_flag(self) -> None:
        first, second = declared_variants()[:2]
        s = self.resolve({SETTING: first}, env={ENV_NAME: second})
        self.assertEqual(s.build_dir, f"build/{second}")

    def test_unknown_value_fails(self) -> None:
        for bad in ("cu999", "CU132", "cuda", "cu132 "):
            with self.subTest(value=bad):
                self.assertTrue(self.resolve(env={ENV_NAME: bad}).fail)

    def test_empty_value_means_unset(self) -> None:
        s = self.resolve(env={ENV_NAME: ""})
        self.assertEqual(s.build_dir, "build")
        self.assertFalse(s.fail)

    def test_variant_selects_its_preset(self) -> None:
        for v in declared_variants():
            with self.subTest(variant=v):
                s = self.resolve(env={ENV_NAME: v})
                self.assertEqual(s.cmake.args, [f"--preset={v}"])
                self.assertEqual(s.cmake.define["PYTORCH_VARIANT"], v)

    def test_unset_selects_no_preset(self) -> None:
        s = self.resolve()
        self.assertEqual(s.cmake.args, [])
        self.assertNotIn("PYTORCH_VARIANT", s.cmake.define)

    def test_explicit_cmake_args_replace_the_preset(self) -> None:
        # CMakeLists.txt turns this into a configure error through PYTORCH_VARIANT.
        s = self.resolve({SETTING: "cu132", "cmake.args": "-Wdev"})
        self.assertEqual(s.cmake.args, ["-Wdev"])
        self.assertEqual(s.cmake.define["PYTORCH_VARIANT"], "cu132")

    def test_defines_add_to_the_variant(self) -> None:
        s = self.resolve({SETTING: "cu132", "cmake.define.USE_FBGEMM": "ON"})
        self.assertEqual(s.cmake.args, ["--preset=cu132"])
        self.assertEqual(s.cmake.define["USE_FBGEMM"], "ON")

    def test_variant_keeps_the_windows_generator(self) -> None:
        with patch.object(sys, "platform", "win32"):
            s = self.resolve({SETTING: "cu132"})
        self.assertEqual(s.cmake.define["CMAKE_GENERATOR"], "Ninja")
        self.assertEqual(s.cmake.define["PYTORCH_VARIANT"], "cu132")

    def test_native_aot_stage2_finds_the_same_build_dir(self) -> None:
        path = REPO / "tools" / "native_aot" / "build_stage2.py"
        spec = importlib.util.spec_from_file_location("build_stage2", path)
        if spec is None or spec.loader is None:
            raise AssertionError(f"cannot load {path}")
        stage2 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(stage2)
        cases = [{}, {"SKBUILD_BUILD_DIR": "elsewhere"}]
        cases += [{ENV_NAME: v} for v in declared_variants()]
        for env in cases:
            with self.subTest(env=env):
                want = str(REPO / self.resolve(env=env).build_dir)
                self.assertEqual(stage2.resolve_build_dir(env), want)

    def test_build_dir_env_still_overrides(self) -> None:
        s = self.resolve(env={ENV_NAME: "cu132", "SKBUILD_BUILD_DIR": "elsewhere"})
        self.assertEqual(s.build_dir, "elsewhere")
        self.assertEqual(s.editable.rebuild_dir, "build/cu132/install/{wheel_tag}")


class TestVariantVocabulary(unittest.TestCase):
    """The vocabulary is spelled three times in pyproject.toml; keep them in step."""

    def test_rejection_regex_matches_exactly_the_undeclared(self) -> None:
        variants = declared_variants()
        self.assertGreater(len(variants), 0)
        regex = re.compile(rejection_regex())
        for v in variants:
            self.assertIsNone(regex.match(v), v)
        for bad in ("cu999", "CU132", "cpu ", "x"):
            self.assertIsNotNone(regex.match(bad), bad)
        self.assertIsNone(regex.match(""))

    def test_help_lists_every_variant(self) -> None:
        with open(PYPROJECT, "rb") as f:
            declared = tomllib.load(f)["tool"]["scikit-build"]["config-setting"][
                SETTING
            ]
        self.assertEqual(declared["env"], ENV_NAME)
        for v in declared_variants():
            self.assertIn(v, declared["help"])

    def test_variants_are_unique(self) -> None:
        variants = declared_variants()
        self.assertEqual(len(variants), len(set(variants)))

    def test_every_variant_has_a_configure_preset(self) -> None:
        visible = [p["name"] for p in _presets(PRESETS) if not p.get("hidden")]
        self.assertEqual(
            sorted(visible), sorted(declared_variants() + BUILD_PATH_PRESETS)
        )

    def test_no_preset_fixes_generator_directories_or_build_type(self) -> None:
        for path in [PRESETS, *sorted(PRESET_DIR.glob("*.json"))]:
            for p in _presets(path):
                where = f"{path.name}:{p['name']}"
                for key in ("generator", "binaryDir", "installDir"):
                    self.assertNotIn(key, p, where)
                self.assertNotIn("CMAKE_BUILD_TYPE", p.get("cacheVariables", {}), where)


class TestPresetRouting(unittest.TestCase):
    """CMakePresets.json includes cmake/presets/cell-<profile>-<platform>.json.

    The two names come from PYTORCH_BUILD_PROFILE and PYTORCH_TARGET_PLATFORM. Each
    such file routes a backend family to its settings in common.json, or disables it.
    """

    def test_include_line_names_both_variables(self) -> None:
        with open(PRESETS, "rb") as f:
            include = json.load(f)["include"]
        want = "cmake/presets/cell-$penv{PYTORCH_BUILD_PROFILE}-$penv{PYTORCH_TARGET_PLATFORM}.json"
        self.assertEqual(include, [want])

    def test_one_routing_file_per_profile_and_platform(self) -> None:
        want = {f"cell-{prof}-{plat}.json" for prof in PROFILES for plat in PLATFORMS}
        want |= {"cell--.json", "common.json"}
        self.assertEqual({p.name for p in PRESET_DIR.glob("*.json")}, want)

    def test_routing_files_define_every_family(self) -> None:
        content = {p["name"] for p in _presets(PRESET_DIR / "common.json")}
        for path in sorted(PRESET_DIR.glob("cell-*.json")):
            presets = _presets(path)
            names = [p["name"] for p in presets]
            self.assertEqual(names, [f"cell-{f}" for f in FAMILIES], path.name)
            for p in presets:
                where = f"{path.name}:{p['name']}"
                self.assertTrue(p.get("hidden"), where)
                self.assertNotIn("cacheVariables", p, where)
                for parent in p.get("inherits", []):
                    self.assertIn(parent, content, where)

    def test_content_presets_are_hidden_and_used(self) -> None:
        used = set()
        for path in PRESET_DIR.glob("*.json"):
            for p in _presets(path):
                used.update(p.get("inherits", []))
        for p in _presets(PRESET_DIR / "common.json"):
            self.assertTrue(p.get("hidden"), p["name"])
            self.assertIn(p["name"], used)

    def test_variant_presets_inherit_their_family_cell(self) -> None:
        for p in _presets(PRESETS):
            if p.get("hidden") or p["name"] in BUILD_PATH_PRESETS:
                continue
            cells = [i for i in p["inherits"] if i.startswith("cell-")]
            self.assertEqual(len(cells), 1, p["name"])
            self.assertEqual(p["inherits"][-1], cells[0], p["name"])

    @unittest.skipUnless(shutil.which("cmake"), "cmake not found")
    def test_cmake_enables_exactly_the_routed_families(self) -> None:
        family = {}
        for p in _presets(PRESETS):
            if not p.get("hidden") and p["name"] not in BUILD_PATH_PRESETS:
                (cell,) = [i for i in p["inherits"] if i.startswith("cell-")]
                family[p["name"]] = cell
        base = {k: v for k, v in os.environ.items() if not k.startswith("PYTORCH_")}
        for prof in PROFILES:
            for plat in PLATFORMS:
                routed = {
                    p["name"]
                    for p in _presets(PRESET_DIR / f"cell-{prof}-{plat}.json")
                    if "condition" not in p
                }
                env = dict(
                    base, PYTORCH_BUILD_PROFILE=prof, PYTORCH_TARGET_PLATFORM=plat
                )
                out = subprocess.run(
                    ["cmake", "--list-presets"],
                    cwd=REPO,
                    env=env,
                    capture_output=True,
                    text=True,
                    check=True,
                ).stdout
                listed = set(re.findall(r'^\s+"([^"]+)"', out, flags=re.MULTILINE))
                want = {v for v, cell in family.items() if cell in routed}
                with self.subTest(profile=prof, platform=plat):
                    self.assertEqual(listed - set(BUILD_PATH_PRESETS), want)


if __name__ == "__main__":
    unittest.main()
