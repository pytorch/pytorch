"""The torch.variant build token, resolved with scikit-build-core's own reader.

The rule under test: PYTORCH_VARIANT (or -C torch.variant=...) keys the build
tree, the editable install tree follows it, env wins over -C, unset keeps the
plain build/ layout, and any value outside the declared vocabulary fails the
build.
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


def declared_variants() -> list[str]:
    """The values the rejection regex lets through, in file order."""
    match = re.fullmatch(r"\^\(\?!\((.+)\)\$\)\.\+", rejection_regex())
    if match is None:
        raise AssertionError(f"unexpected rejection regex {rejection_regex()!r}")
    return [v.replace("\\.", ".") for v in match.group(1).split("|")]


REBUILD_DIR = "{build_dir}/install/{wheel_tag}"


@unittest.skipUnless(
    _skbc_at_least("1.2"), f"scikit-build-core >= 1.2 needed, have {SKBC_VERSION}"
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

    def test_variant_reaches_the_dependencies_provider(self) -> None:
        def provider_settings(config_settings=None, env=None) -> dict:
            base = {k: v for k, v in os.environ.items() if k not in SCRUBBED}
            base.update(env or {})
            reader = SettingsReader.from_file(PYPROJECT, config_settings, env=base)
            (entry,) = [
                e
                for e in reader.dynamic_metadata
                if e["provider"]["module"] == "dependencies"
            ]
            return {k: v for k, v in entry.items() if k != "provider"}

        self.assertEqual(provider_settings(), {})
        self.assertEqual(provider_settings({SETTING: "cu132"}), {"variant": "cu132"})
        self.assertEqual(provider_settings(env={ENV_NAME: "xpu"}), {"variant": "xpu"})

    def test_unset_keeps_plain_build_dir(self) -> None:
        s = self.resolve()
        self.assertEqual(s.build_dir, "build")
        self.assertEqual(s.format_keys, {})
        self.assertEqual(s.editable.rebuild_dir, REBUILD_DIR)
        self.assertFalse(s.fail)

    def test_environment_keys_the_build_tree(self) -> None:
        for v in declared_variants():
            with self.subTest(variant=v):
                s = self.resolve(env={ENV_NAME: v})
                self.assertEqual(s.build_dir.format(**s.format_keys), f"build/{v}")
                self.assertEqual(s.editable.rebuild_dir, REBUILD_DIR)
                self.assertFalse(s.fail)

    def test_flag_keys_the_build_tree(self) -> None:
        for v in declared_variants():
            with self.subTest(variant=v):
                s = self.resolve({SETTING: v})
                self.assertEqual(s.build_dir.format(**s.format_keys), f"build/{v}")
                self.assertEqual(s.editable.rebuild_dir, REBUILD_DIR)

    def test_environment_wins_over_flag(self) -> None:
        first, second = declared_variants()[:2]
        s = self.resolve({SETTING: first}, env={ENV_NAME: second})
        self.assertEqual(s.build_dir.format(**s.format_keys), f"build/{second}")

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
                s = self.resolve(env=env)
                want = str(REPO / s.build_dir.format(**s.format_keys))
                self.assertEqual(stage2.resolve_build_dir(env), want)

    def test_build_dir_env_still_overrides(self) -> None:
        s = self.resolve(env={ENV_NAME: "cu132", "SKBUILD_BUILD_DIR": "elsewhere"})
        self.assertEqual(s.build_dir, "elsewhere")
        self.assertEqual(s.editable.rebuild_dir, REBUILD_DIR)


class TestVariantVocabulary(unittest.TestCase):
    """The vocabulary is spelled three times in pyproject.toml and once in
    CMakePresets.json; keep them in step."""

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

    def test_preset_blocks_are_the_declared_variants(self) -> None:
        blocks = [
            block["if"]["config-setting"][SETTING]
            for block in _overrides()
            if "args" in block.get("cmake", {})
        ]
        self.assertEqual(blocks, declared_variants())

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
    """CMakePresets.json includes cmake/presets/profile-<profile>.json, named by
    PYTORCH_BUILD_PROFILE, which includes platform-<platform>.json, named by
    PYTORCH_TARGET_PLATFORM. A platform file has the CD settings of each backend family
    as cd-<family> and the CI build as ci-<family>; the profile file picks one.
    """

    def test_include_line_names_the_profile(self) -> None:
        with open(PRESETS, "rb") as f:
            include = json.load(f)["include"]
        want = "cmake/presets/profile-$penv{PYTORCH_BUILD_PROFILE}.json"
        self.assertEqual(include, [want])

    def test_one_file_per_platform_and_per_profile(self) -> None:
        want = {f"platform-{plat}.json" for plat in PLATFORMS}
        want |= {f"profile-{prof}.json" for prof in ("", *PROFILES)}
        want |= {"common.json"}
        self.assertEqual({p.name for p in PRESET_DIR.glob("*.json")}, want)

    def test_profile_files_pick_the_presets_of_the_profile(self) -> None:
        for prof in ("", *PROFILES):
            path = PRESET_DIR / f"profile-{prof}.json"
            with open(path, "rb") as f:
                include = json.load(f).get("include", [])
            want = ["platform-$penv{PYTORCH_TARGET_PLATFORM}.json"] if prof else []
            self.assertEqual(include, want, path.name)
            for p, family in zip(_presets(path), FAMILIES, strict=True):
                self.assertEqual(p["name"], f"profile-{family}", path.name)
                self.assertTrue(p.get("hidden"), path.name)
                want = [f"{prof}-{family}"] if prof else []
                self.assertEqual(p.get("inherits", []), want, path.name)

    def test_platform_files_define_every_family(self) -> None:
        content = {p["name"] for p in _presets(PRESET_DIR / "common.json")}
        want = [f"{prof}-{family}" for family in FAMILIES for prof in ("cd", "ci")]
        for path in sorted(PRESET_DIR.glob("platform-*.json")):
            presets = _presets(path)
            self.assertEqual([p["name"] for p in presets], want, path.name)
            for p in presets:
                where = f"{path.name}:{p['name']}"
                self.assertTrue(p.get("hidden"), where)
                for parent in p.get("inherits", []):
                    self.assertIn(parent, content | set(want), where)

    def test_ci_builds_on_cd(self) -> None:
        for path in sorted(PRESET_DIR.glob("platform-*.json")):
            for p in _presets(path):
                if p["name"].startswith("ci-"):
                    where = f"{path.name}:{p['name']}"
                    self.assertIn("cd-" + p["name"][3:], p["inherits"], where)

    def test_content_presets_are_hidden_and_used(self) -> None:
        used = set()
        for path in PRESET_DIR.glob("*.json"):
            for p in _presets(path):
                used.update(p.get("inherits", []))
        for p in _presets(PRESET_DIR / "common.json"):
            self.assertTrue(p.get("hidden"), p["name"])
            self.assertIn(p["name"], used)

    def test_comments_are_not_cache_variables(self) -> None:
        # Inside cacheVariables, CMake takes "$comment" for a cache entry of that name.
        for path in [PRESETS, *sorted(PRESET_DIR.glob("*.json"))]:
            for p in _presets(path):
                where = f"{path.name}:{p['name']}"
                self.assertNotIn("$comment", p.get("cacheVariables", {}), where)

    def test_preset_settings_are_cmake_settings(self) -> None:
        # A setting that no CMake file reads does nothing as a cache entry. A name that
        # EnvVarForwarding.cmake only maps from the environment has to be the mapped one.
        sources = [REPO / "CMakeLists.txt", REPO / "caffe2" / "CMakeLists.txt"]
        sources += sorted((REPO / "cmake").rglob("*.cmake"))
        cmake = "\n".join(p.read_text(encoding="utf-8") for p in sources)
        forwarding = (REPO / "cmake" / "EnvVarForwarding.cmake").read_text()
        block = forwarding.split("set(_ENV_ALIASES", 1)[1].split("\n)", 1)[0]
        aliases = dict(re.findall(r'"(\w+)=(\w+)"', block))
        for path in [PRESETS, *sorted(PRESET_DIR.glob("*.json"))]:
            for p in _presets(path):
                for name in p.get("cacheVariables", {}):
                    where = f"{path.name}:{p['name']}:{name}"
                    self.assertRegex(cmake, rf"\b{re.escape(name)}\b", where)
                    self.assertNotIn(name, aliases, where)

    def test_variant_presets_inherit_the_profile_preset(self) -> None:
        for p in _presets(PRESETS):
            if p.get("hidden") or p["name"] in BUILD_PATH_PRESETS:
                continue
            chosen = [i for i in p["inherits"] if i.startswith("profile-")]
            self.assertEqual(len(chosen), 1, p["name"])
            self.assertEqual(p["inherits"][-1], chosen[0], p["name"])

    @unittest.skipUnless(shutil.which("cmake"), "cmake not found")
    def test_cmake_enables_exactly_the_built_families(self) -> None:
        family = {}
        for p in _presets(PRESETS):
            if not p.get("hidden") and p["name"] not in BUILD_PATH_PRESETS:
                (chosen,) = [i for i in p["inherits"] if i.startswith("profile-")]
                family[p["name"]] = chosen
        base = {k: v for k, v in os.environ.items() if not k.startswith("PYTORCH_")}
        for prof in PROFILES:
            for plat in PLATFORMS:
                built = {
                    "profile-" + p["name"][3:]
                    for p in _presets(PRESET_DIR / f"platform-{plat}.json")
                    if p["name"].startswith("cd-") and "condition" not in p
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
                want = {v for v, chosen in family.items() if chosen in built}
                with self.subTest(profile=prof, platform=plat):
                    self.assertEqual(listed - set(BUILD_PATH_PRESETS), want)

    def test_every_variant_preset_sets_its_backend(self) -> None:
        with open(PRESETS, "rb") as f:
            presets = {p["name"]: p for p in json.load(f)["configurePresets"]}

        def cache(name: str) -> dict[str, str]:
            preset = presets[name]
            parents = preset.get("inherits", [])
            merged: dict[str, str] = {}
            for parent in reversed([parents] if isinstance(parents, str) else parents):
                if parent in presets:
                    merged.update(cache(parent))
            return merged | preset.get("cacheVariables", {})

        backends = {"cu": "USE_CUDA", "rocm": "USE_ROCM", "xpu": "USE_XPU"}
        for v in declared_variants():
            settings = cache(v)
            self.assertLessEqual(set(backends.values()), set(settings), v)
            switched_on = {b for b in backends.values() if settings[b] == "ON"}
            expected = {b for prefix, b in backends.items() if v.startswith(prefix)}
            self.assertEqual(switched_on, expected, v)


if __name__ == "__main__":
    unittest.main()
