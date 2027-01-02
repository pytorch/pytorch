# Owner(s): ["module: dsl-native-ops"]

import ast
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    TestCase,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
VENDOR_SCRIPT = REPO_ROOT / "tools" / "vendoring" / "quack" / "vendor.sh"
FLEX_GEMM_PATCHES = REPO_ROOT / "tools" / "vendoring" / "quack" / "flex_gemm_patches"
# Classes the FlexGEMM patch series may add to QuACK: generic protocol hooks
# only. Concrete FlexGEMM EpiOps live in torch/_inductor/kernel/flex_gemm/quack_ops.
FLEX_GEMM_PATCH_CLASSES = {"_FragmentEpiModMixin", "ModProblem"}


# Python 3.10's IntEnum formatting breaks QuACK schema inference, not native-AOT.
@unittest.skipIf(
    sys.version_info < (3, 11),
    "QuACK custom-op imports require Python 3.11 or newer",
)
@unittest.skipIf(
    importlib.util.find_spec("cutlass") is None,
    "vendored QuACK imports require CuTeDSL/CUTLASS",
)
class TestQuackVendor(TestCase):
    def test_vendored_quack_imports_from_torch_vendor(self):
        import torch._vendor.quack as quack
        from torch._vendor.quack.epilogue.frontend import EpiMod
        from torch._vendor.quack.gemm_interface import gemm_symmetric_out
        from torch._vendor.quack.rmsnorm import rmsnorm

        vendor_root = Path(quack.__file__).resolve().parent
        self.assertIn("torch/_vendor/quack", vendor_root.as_posix())
        for obj in (EpiMod, gemm_symmetric_out, rmsnorm):
            self.assertTrue(callable(obj))
        self.assertNotIn("quack", sys.modules)

    def test_vendored_ops_use_torch_vendor_quack_namespace(self):
        import torch
        import torch._vendor.quack.gemm_runtime.torch_op
        import torch._vendor.quack.rmsnorm

        self.assertTrue(hasattr(torch.ops.torch_vendor_quack, "gemm_epi"))
        self.assertTrue(hasattr(torch.ops.torch_vendor_quack, "_rmsnorm_fwd"))


@unittest.skipUnless(importlib.util.find_spec("cutlass"), "requires CuTeDSL")
@instantiate_parametrized_tests
class TestQuackCache(TestCase):
    @parametrize(
        "source",
        ["_inductor/kernel/flex_gemm/quack_ops", "_native/ops"],
        name_fn=lambda source: source.rsplit("/", 1)[-1],
    )
    def test_source_fingerprint_covers_pytorch_sources(self, source: str) -> None:
        # Both source directories must be registered before any caller computes
        # the memoized fingerprint.
        script = (
            "from pathlib import Path\n"
            "import torch._vendor.quack\n"
            "from torch._vendor.quack import cache\n"
            "from torch._vendor.quack.cache import jit\n"
            "root = Path(torch._vendor.quack.__file__).resolve().parents[2]\n"
            f"source = root / {source!r}\n"
            "if source not in cache.EXTRA_SOURCE_DIRS:\n"
            "    raise AssertionError(f'{source} was not registered')\n"
            "fingerprint = jit._compute_source_fingerprint()\n"
            "cache.EXTRA_SOURCE_DIRS.remove(source)\n"
            "jit._compute_source_fingerprint.cache_clear()\n"
            "if fingerprint == jit._compute_source_fingerprint():\n"
            "    raise AssertionError(f'{source} was not hashed')\n"
        )
        subprocess.run([sys.executable, "-c", script], check=True, timeout=300)


class TestQuackFlexGemmPatches(TestCase):
    def test_no_mixed_constexpr_if_tests(self):
        # The vendored copy does not install upstream's process-wide
        # mixed_constexpr_if AST rewrite (other quack copies can claim its flag
        # first), so `if const_expr(S) and/or D:` would be traced as a dynamic
        # if. Nest the static and dynamic tests explicitly instead.
        def is_const_expr(node):
            func = getattr(node, "func", None)
            return isinstance(node, ast.Call) and (
                getattr(func, "attr", None) == "const_expr"
                or getattr(func, "id", None) == "const_expr"
            )

        spec = importlib.util.find_spec("torch._vendor.quack")
        vendor_root = Path(spec.submodule_search_locations[0])
        offenders = [
            f"{path.relative_to(vendor_root)}:{node.lineno}"
            for path in sorted(vendor_root.rglob("*.py"))
            for node in ast.walk(ast.parse(path.read_text()))
            if isinstance(node, ast.If)
            and isinstance(node.test, ast.BoolOp)
            and is_const_expr(node.test.values[0])
        ]
        self.assertFalse(offenders, f"mixed const_expr if tests: {offenders}")

    def test_patch_series_holds_only_hooks(self):
        series = [
            line.split("#")[0].strip()
            for line in (FLEX_GEMM_PATCHES / "series").read_text().splitlines()
        ]
        for name in filter(None, series):
            text = (FLEX_GEMM_PATCHES / name).read_text()
            files = re.findall(r"^diff --git a/(\S+) ", text, flags=re.MULTILINE)
            self.assertFalse(
                [f for f in files if f.startswith("tests/")],
                f"{name} carries QuACK test hunks; keep them on the upstreaming branch",
            )
            classes = set(re.findall(r"^\+class (\w+)\b", text, flags=re.MULTILINE))
            self.assertEqual(
                classes - FLEX_GEMM_PATCH_CLASSES,
                set(),
                f"{name} adds concrete classes; move them to flex_gemm/quack_ops",
            )


@unittest.skipIf(
    shutil.which("git") is None or shutil.which("patch") is None,
    "re-running the vendoring script requires git and patch",
)
class TestQuackVendorScript(TestCase):
    def test_vendor_script_reproduces_committed_tree(self):
        src = os.environ.get("QUACK_VENDOR_SRC")
        allow_clone = os.environ.get("QUACK_VENDOR_ALLOW_CLONE", "").lower() in (
            "1",
            "true",
            "yes",
        )
        if not src and not allow_clone:
            self.skipTest(
                "set QUACK_VENDOR_SRC to a local quack checkout at the pinned SHA, "
                "or QUACK_VENDOR_ALLOW_CLONE=1 to fetch upstream main"
            )

        cmd = ["bash", str(VENDOR_SCRIPT), "--check"]
        if src:
            cmd += ["--src", str(Path(src).expanduser())]
        self.assertEqual(
            subprocess.run(cmd, cwd=str(REPO_ROOT)).returncode,
            0,
            "vendor.sh --check reported drift; edit the FlexGEMM patchset or "
            "PyTorch vendoring patches, not the vendored files",
        )


def _load_vendored_jit_module(state_mod):
    """Load torch/_vendor/quack/cache/jit.py directly from this checkout."""
    jit_path = REPO_ROOT / "torch" / "_vendor" / "quack" / "cache" / "jit.py"
    quack_stub = types.ModuleType("torch._vendor.quack")
    quack_stub.cache = state_mod
    stubs = {
        "torch._vendor.quack": quack_stub,
        "torch._vendor.quack.cache": state_mod,
    }
    if importlib.util.find_spec("fcntl") is None:
        fcntl_stub = types.ModuleType("fcntl")
        fcntl_stub.LOCK_EX = 0
        fcntl_stub.LOCK_SH = 0
        fcntl_stub.LOCK_NB = 0
        fcntl_stub.flock = lambda *args, **kwargs: None
        stubs["fcntl"] = fcntl_stub
    if importlib.util.find_spec("cutlass") is None:
        cutlass_stub = types.ModuleType("cutlass")
        cutlass_stub.__version__ = "0.0.0"
        cute_stub = types.ModuleType("cutlass.cute")
        cutlass_stub.cute = cute_stub
        stubs["cutlass"] = cutlass_stub
        stubs["cutlass.cute"] = cute_stub
    if importlib.util.find_spec("tvm_ffi") is None:
        tvm_ffi_stub = types.ModuleType("tvm_ffi")
        tvm_ffi_stub.__version__ = "0.0.0"
        stubs["tvm_ffi"] = tvm_ffi_stub

    spec = importlib.util.spec_from_file_location("_test_vendored_quack_jit", jit_path)
    mod = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, stubs):
        spec.loader.exec_module(mod)
    return mod


class TestQuackCachePathFallback(TestCase):
    def _load_jit(self, cache_root=None):
        state_mod = types.ModuleType("torch._vendor.quack.cache")
        state_mod.get_cache_dir = lambda: cache_root
        return _load_vendored_jit_module(state_mod)

    def test_get_cache_path_preserves_username_and_override(self):
        jit = self._load_jit()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            with (
                mock.patch.object(jit.tempfile, "gettempdir", return_value=tmp),
                mock.patch.object(jit, "getuser", return_value="alice"),
            ):
                path = jit.get_cache_path()
            self.assertEqual(path, tmp_path / "alice" / "torch_vendor_quack_cache")
            self.assertTrue(path.is_dir())

            override = tmp_path / "explicit_cache"
            jit_override = self._load_jit(cache_root=str(override))
            with mock.patch.object(
                jit_override, "getuser", side_effect=KeyError("should not be called")
            ):
                self.assertEqual(jit_override.get_cache_path(), override)
            self.assertTrue(override.is_dir())

    def test_get_cache_path_falls_back_to_uid_on_missing_passwd(self):
        for exc in (KeyError("getpwuid(): uid not found: 12345"), OSError("no pwd")):
            with self.subTest(exc=type(exc).__name__):
                jit = self._load_jit()
                with tempfile.TemporaryDirectory() as tmp:
                    tmp_path = Path(tmp)
                    with (
                        mock.patch.object(
                            jit.tempfile, "gettempdir", return_value=tmp
                        ),
                        mock.patch.object(jit, "getuser", side_effect=exc),
                        mock.patch.object(
                            jit.os, "getuid", return_value=12345, create=True
                        ),
                    ):
                        path = jit.get_cache_path()
                    self.assertEqual(
                        path, tmp_path / "uid_12345" / "torch_vendor_quack_cache"
                    )
                    self.assertTrue(path.is_dir())

    def test_get_cache_path_falls_back_without_getuid(self):
        jit = self._load_jit()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            with (
                mock.patch.object(jit.tempfile, "gettempdir", return_value=tmp),
                mock.patch.object(jit, "getuser", side_effect=OSError("no user")),
                mock.patch.object(jit.os, "getuid", None, create=True),
            ):
                path = jit.get_cache_path()
            self.assertEqual(
                path, tmp_path / "unknown_user" / "torch_vendor_quack_cache"
            )
            self.assertTrue(path.is_dir())


if __name__ == "__main__":
    run_tests()
