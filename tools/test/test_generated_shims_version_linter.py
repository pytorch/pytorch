import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(REPO_ROOT))

from tools.linter.adapters.generated_shims_version_linter import (
    check_file,
    parse_fallback_ops,
)

from torchgen.gen_aoti_c_shim import gen_declaration_and_definition
from torchgen.model import FunctionSchema


class TestParseFallbackOps(unittest.TestCase):
    def test_basic_two_dicts(self):
        src = """
inductor_fallback_ops = {
    "aten.foo.default": {},
    "aten.bar.default": {"since": "TORCH_VERSION_2_12_0"},
}
aten_shimified_ops = {
    "aten.foo.default": {"since": "TORCH_VERSION_2_10_0"},
}
"""
        parsed = parse_fallback_ops(src)
        # Returns a map keyed by the module-level variable name.
        self.assertEqual(set(parsed), {"inductor_fallback_ops", "aten_shimified_ops"})
        # Same op key in both dicts should not interfere
        self.assertEqual(
            parsed["inductor_fallback_ops"]["aten.foo.default"][1][0], None
        )
        self.assertEqual(
            parsed["aten_shimified_ops"]["aten.foo.default"][1][0],
            "TORCH_VERSION_2_10_0",
        )
        self.assertEqual(
            parsed["inductor_fallback_ops"]["aten.bar.default"][1][0],
            "TORCH_VERSION_2_12_0",
        )

    def test_different_op_versions(self):
        src = """
inductor_fallback_ops = {
    "aten.baz.default": {
        "v2": {"new_args": ["x"], "since": "TORCH_VERSION_2_12_0"},
        "v3": {"new_args": ["y"], "since": "TORCH_VERSION_2_13_0"},
    },
}
aten_shimified_ops = {}
"""
        parsed = parse_fallback_ops(src)
        per_op = parsed["inductor_fallback_ops"]["aten.baz.default"]
        # v1 ungated (no top-level since)
        self.assertEqual(per_op[1][0], None)
        # v2 + v3 carry their own since
        self.assertEqual(per_op[2][0], "TORCH_VERSION_2_12_0")
        self.assertEqual(per_op[3][0], "TORCH_VERSION_2_13_0")


class TestGeneratedShimsVersionLinter(unittest.TestCase):
    """Test the four rules of the generated shims version linter."""

    EMPTY_BASE = """
inductor_fallback_ops = {}
aten_shimified_ops = {}
"""

    def _check(
        self, current_src, base_src, current_version=(2, 13, 0), base_header=None
    ):
        """Helper: write current_src to a temp file, run check_file with mocks."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
            f.write(current_src)
            f.flush()
            temp_file = f.name

        with patch(
            "tools.linter.adapters.generated_shims_version_linter._read_at_merge_base",
            side_effect=lambda filename: (
                base_header if filename.endswith(".h") else base_src
            ),
        ):
            with patch(
                "tools.linter.adapters.generated_shims_version_linter.get_current_version",
                return_value=current_version,
            ):
                return check_file(temp_file)

    def test_missing_version_on_new_op(self):
        current = """
inductor_fallback_ops = {
    "aten.bad.default": {},
}
aten_shimified_ops = {}
"""
        msgs = self._check(current, self.EMPTY_BASE)
        self.assertEqual(len(msgs), 1)
        self.assertEqual(msgs[0].name, "missing-version-on-new-op")

    def test_missing_version_on_new_variant(self):
        # Op pre-existed (ungated v1 in base); a new v2 is added without `since`.
        base = """
inductor_fallback_ops = {
    "aten.foo.default": {},
}
aten_shimified_ops = {}
"""
        current = """
inductor_fallback_ops = {
    "aten.foo.default": {"v2": {"new_args": ["x"]}},
}
aten_shimified_ops = {}
"""
        msgs = self._check(current, base)
        self.assertEqual(len(msgs), 1)
        self.assertEqual(msgs[0].name, "missing-version-on-new-op")
        self.assertIn("v2", msgs[0].description)

    def test_wrong_version_on_new_op(self):
        current = """
inductor_fallback_ops = {
    "aten.bad.default": {"since": "TORCH_VERSION_2_10_0"},
}
aten_shimified_ops = {}
"""
        msgs = self._check(current, self.EMPTY_BASE, current_version=(2, 13, 0))
        self.assertEqual(len(msgs), 1)
        self.assertEqual(msgs[0].name, "wrong-version-on-new-op")
        self.assertIn("TORCH_VERSION_2_13_0", msgs[0].description)

    def test_malformed_version(self):
        current = """
inductor_fallback_ops = {
    "aten.bad.default": {"since": "TORCH_2_13"},
}
aten_shimified_ops = {}
"""
        msgs = self._check(current, self.EMPTY_BASE)
        self.assertEqual(len(msgs), 1)
        self.assertEqual(msgs[0].name, "malformed-version")

    def test_op_version_modified(self):
        base = """
inductor_fallback_ops = {
    "aten.shipped.default": {"since": "TORCH_VERSION_2_12_0"},
}
aten_shimified_ops = {}
"""
        current = """
inductor_fallback_ops = {
    "aten.shipped.default": {"since": "TORCH_VERSION_2_14_0"},
}
aten_shimified_ops = {}
"""
        msgs = self._check(current, base)
        self.assertEqual(len(msgs), 1)
        self.assertEqual(msgs[0].name, "op-version-modified")
        self.assertIn("TORCH_VERSION_2_12_0", msgs[0].description)
        self.assertIn("TORCH_VERSION_2_14_0", msgs[0].description)

    def test_new_op_with_correct_since_passes(self):
        current = """
inductor_fallback_ops = {
    "aten.new_good.default": {"since": "TORCH_VERSION_2_13_0"},
}
aten_shimified_ops = {}
"""
        msgs = self._check(current, self.EMPTY_BASE, current_version=(2, 13, 0))
        self.assertEqual(msgs, [])

    def test_unchanged_file_passes(self):
        src = """
inductor_fallback_ops = {
    "aten.old.default": {},
    "aten.recent.default": {"since": "TORCH_VERSION_2_12_0"},
}
aten_shimified_ops = {
    "aten.old.default": {"since": "TORCH_VERSION_2_10_0"},
}
"""
        msgs = self._check(src, src)
        self.assertEqual(msgs, [])

    def test_first_time_file_creation(self):
        # File didn't exist at merge-base — every entry is new.
        current = """
inductor_fallback_ops = {
    "aten.a.default": {"since": "TORCH_VERSION_2_13_0"},
    "aten.b.default": {},
}
aten_shimified_ops = {}
"""
        msgs = self._check(current, base_src=None, current_version=(2, 13, 0))
        # aten.a is fine; aten.b has no since
        self.assertEqual(len(msgs), 1)
        self.assertEqual(msgs[0].name, "missing-version-on-new-op")
        self.assertIn("aten.b.default", msgs[0].description)

    def test_collision_keys_checked_independently(self):
        # Same op key in both dicts: bumping the since in one dict should be
        # flagged even though the other dict's entry stays unchanged.
        base = """
inductor_fallback_ops = {
    "aten.collide.default": {},
}
aten_shimified_ops = {
    "aten.collide.default": {"since": "TORCH_VERSION_2_10_0"},
}
"""
        current = """
inductor_fallback_ops = {
    "aten.collide.default": {},
}
aten_shimified_ops = {
    "aten.collide.default": {"since": "TORCH_VERSION_2_11_0"},
}
"""
        msgs = self._check(current, base)
        # Only the aten_shimified entry's bumped 'since' should fire.
        # The inductor entry is unchanged (still ungated), so no error there.
        self.assertEqual(len(msgs), 1)
        self.assertEqual(msgs[0].name, "op-version-modified")
        self.assertIn("TORCH_VERSION_2_10_0", msgs[0].description)
        self.assertIn("TORCH_VERSION_2_11_0", msgs[0].description)

    def test_since_by_device_checked_per_device(self):
        # A shipped op gains a cpu kernel (current version: ok) and an xpu one (old version).
        base = """
inductor_fallback_ops = {
    "aten.shipped.default": {"since": "TORCH_VERSION_2_11_0"},
}
aten_shimified_ops = {}
"""
        current = """
inductor_fallback_ops = {
    "aten.shipped.default": {
        "since": "TORCH_VERSION_2_11_0",
        "since_by_device": {
            "cpu": "TORCH_VERSION_2_13_0",
            "xpu": "TORCH_VERSION_2_12_0",
        },
    },
}
aten_shimified_ops = {}
"""
        msgs = self._check(current, base, current_version=(2, 13, 0))
        self.assertEqual(len(msgs), 1)
        self.assertEqual(msgs[0].name, "wrong-version-on-new-op")
        self.assertIn("'aten.shipped.default' on xpu", msgs[0].description)

        # Once shipped, a device's version must not change either.
        msgs = self._check(current.replace("2_13_0", "2_14_0"), current)
        self.assertEqual(len(msgs), 1)
        self.assertEqual(msgs[0].name, "op-version-modified")
        self.assertIn("'aten.shipped.default' on cpu", msgs[0].description)

    def test_since_by_device_on_shipped_shim(self):
        # Both headers mocked with the cuda shim: 2.13 on cuda would hide it from 2.11.
        base = """
inductor_fallback_ops = {
    "aten.mm.dtype_out": {"since": "TORCH_VERSION_2_11_0"},
}
aten_shimified_ops = {}
"""
        current = """
inductor_fallback_ops = {
    "aten.mm.dtype_out": {
        "since": "TORCH_VERSION_2_11_0",
        "since_by_device": {
            "cpu": "TORCH_VERSION_2_13_0",
            "cuda": "TORCH_VERSION_2_13_0",
        },
    },
}
aten_shimified_ops = {}
"""
        header = "AOTI_TORCH_EXPORT AOTITorchError aoti_torch_cuda_mm_dtype_out(AtenTensorHandle out);"
        msgs = self._check(current, base, base_header=header)
        self.assertEqual(len(msgs), 1)
        self.assertEqual(msgs[0].name, "since-by-device-on-shipped-shim")
        self.assertIn("'aten.mm.dtype_out' on cuda", msgs[0].description)

    def test_since_by_device_entry_removed(self):
        # Removing a shipped device entry would move its shims back to the op's 2.11 guard.
        base = """
inductor_fallback_ops = {
    "aten.shipped.default": {
        "since": "TORCH_VERSION_2_11_0",
        "since_by_device": {"cpu": "TORCH_VERSION_2_13_0"},
    },
}
aten_shimified_ops = {}
"""
        for current in (
            base.replace('{"cpu": "TORCH_VERSION_2_13_0"}', "{}"),
            base.replace('"since_by_device": {"cpu": "TORCH_VERSION_2_13_0"},', ""),
        ):
            with self.subTest(current=current):
                msgs = self._check(current, base)
                self.assertEqual(len(msgs), 1)
                self.assertEqual(msgs[0].name, "op-version-modified")
                self.assertIn("'aten.shipped.default' on cpu", msgs[0].description)


class TestSinceByDeviceInTorchgen(unittest.TestCase):
    def test_malformed_since_by_device_raises(self):
        # A string value or an unknown device ("CPU") would silently keep the op's older guard.
        schema = FunctionSchema.parse(
            "mm.dtype_out(Tensor self, Tensor mat2, ScalarType out_dtype, *, Tensor(a!) out) -> Tensor(a!)"
        )
        malformed_values: list[str | dict[str, list[str] | str]] = [
            "TORCH_VERSION_2_13_0",
            {"CPU": "TORCH_VERSION_2_13_0"},
        ]
        for since_by_device in malformed_values:
            op_metadata: dict[str, dict[str, list[str] | str] | str] = {
                "since": "TORCH_VERSION_2_11_0",
                "since_by_device": since_by_device,
            }
            with (
                self.subTest(since_by_device=since_by_device),
                self.assertRaisesRegex(
                    AssertionError, "since_by_device for mm_dtype_out must be a dict"
                ),
            ):
                gen_declaration_and_definition(
                    schema, "cpu", "at::cpu::mm_dtype_out", op_metadata
                )


if __name__ == "__main__":
    unittest.main()
