# Owner(s): ["oncall: distributed"]

import codecs
import ctypes
import os
import tempfile
import unittest

import torch.distributed as dist
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    IS_WINDOWS,
    parametrize,
    run_tests,
    subtest,
    TestCase,
)


def _file_api_code_page():
    # The UCRT honors a UTF-8 CRT locale before consulting the ANSI/OEM mode.
    if ctypes.CDLL("ucrtbase").___lc_codepage_func() == 65001:
        return 65001
    kernel32 = ctypes.windll.kernel32
    return kernel32.GetACP() if kernel32.AreFileApisANSI() else kernel32.GetOEMCP()


@unittest.skipUnless(dist.is_available(), "requires torch.distributed")
@instantiate_parametrized_tests
class FileStoreUnicodePathTest(TestCase):
    hw_classification = HardwareClassification.GENERIC

    @parametrize(
        "dirname,filename",
        [
            subtest(("caf\u00e9", "store"), name="accented_directory"),
            subtest(("\u4e2d\u6587", "store"), name="chinese_directory"),
            subtest(("data", "caf\u00e9"), name="accented_filename"),
            subtest(("data", "\u4e2d\u6587"), name="chinese_filename"),
        ],
    )
    def test_unicode_path(self, dirname, filename):
        with tempfile.TemporaryDirectory() as temp_dir:
            directory = os.path.join(temp_dir, dirname)
            os.mkdir(directory)
            path = os.path.join(directory, filename)

            store = dist.FileStore(path, 1)
            try:
                store.set("key", "value")
                self.assertEqual(store.get("key"), b"value")
                self.assertTrue(os.path.isfile(path), repr(path))
            finally:
                del store

            self.assertFalse(os.path.exists(path), repr(path))

    @unittest.skipUnless(IS_WINDOWS, "requires a Windows code page")
    @parametrize("use_bytes", [False, True])
    def test_ambiguous_filename(self, use_bytes):
        code_page = _file_api_code_page()
        if code_page == 65001:
            self.skipTest("the narrow file API encoding is UTF-8")

        for point in range(0xB7, 0x10000):
            text = chr(point)
            if not text.isprintable():
                continue
            raw = text.encode("utf-8")
            try:
                narrow = codecs.code_page_decode(code_page, raw, "strict", True)[0]
                encoded = codecs.code_page_encode(code_page, narrow, "strict")[0]
            except (UnicodeDecodeError, UnicodeEncodeError):
                continue
            if narrow != text and encoded == raw:
                break
        else:
            self.skipTest(f"no ambiguous filename found for CP{code_page}")

        with tempfile.TemporaryDirectory(dir=".") as temp_dir:
            directory = os.path.relpath(temp_dir)
            expected, other = (narrow, text) if use_bytes else (text, narrow)
            expected = os.path.join(directory, expected)
            other = os.path.join(directory, other)
            with open(other, "wb"):
                pass
            argument = (
                os.path.join(directory.encode("ascii"), raw) if use_bytes else expected
            )
            store = dist.FileStore(argument, 1)
            try:
                store.set("key", "value")
                self.assertEqual(store.get("key"), b"value")
                clone = store.clone()
                try:
                    self.assertTrue(clone.check(["key"]))
                finally:
                    del clone
                self.assertTrue(os.path.isfile(expected))
                self.assertEqual(os.path.getsize(other), 0)
            finally:
                del store
            self.assertFalse(os.path.exists(expected))
            self.assertEqual(os.path.getsize(other), 0)

    @unittest.skipUnless(IS_WINDOWS, "requires a Windows code page")
    def test_invalid_narrow_path(self):
        code_page = _file_api_code_page()
        for value in range(0x80, 0x100):
            raw = bytes([value])
            try:
                codecs.code_page_decode(code_page, raw, "strict", True)
            except UnicodeDecodeError:
                break
        else:
            self.skipTest(f"no invalid standalone byte for CP{code_page}")

        with tempfile.TemporaryDirectory(dir=".") as temp_dir:
            directory = os.path.relpath(temp_dir).encode("ascii")
            with self.assertRaises(dist.DistStoreError):
                dist.FileStore(os.path.join(directory, raw), 1)


if __name__ == "__main__":
    run_tests()
