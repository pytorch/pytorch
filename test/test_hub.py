# Owner(s): ["module: hub"]

import io
import os
import pathlib
import tempfile
import unittest
import warnings
import zipfile
from unittest.mock import patch

import torch
import torch.hub as hub
from torch.testing._internal.common_utils import (
    IS_SANDCASTLE,
    IS_WINDOWS,
    retry,
    run_tests,
    skipIfTorchDynamo,
    TestCase,
)


def sum_of_state_dict(state_dict):
    s = 0
    for v in state_dict.values():
        s += v.sum()
    return s


SUM_OF_HUB_EXAMPLE = 431080
TORCHHUB_EXAMPLE_RELEASE_URL = (
    "https://github.com/ailzhang/torchhub_example/releases/download/0.1/mnist_init_ones"
)


@unittest.skipIf(IS_SANDCASTLE, "Sandcastle cannot ping external")
class TestHub(TestCase):
    def setUp(self):
        super().setUp()
        self.previous_hub_dir = torch.hub.get_dir()
        self.tmpdir = tempfile.TemporaryDirectory("hub_dir")
        torch.hub.set_dir(self.tmpdir.name)
        self.trusted_list_path = os.path.join(torch.hub.get_dir(), "trusted_list")

    def tearDown(self):
        super().tearDown()
        torch.hub.set_dir(self.previous_hub_dir)  # probably not needed, but can't hurt
        self.tmpdir.cleanup()

    def _assert_trusted_list_is_empty(self):
        with open(self.trusted_list_path) as f:
            lines = f.readlines()
            if lines:
                raise AssertionError(f"Expected empty trusted list, got {lines}")

    def _assert_in_trusted_list(self, line):
        with open(self.trusted_list_path) as f:
            if line not in (l.strip() for l in f):
                raise AssertionError(f"Expected {line} in trusted list")

    @retry(Exception, tries=3)
    def test_load_from_github(self):
        hub_model = hub.load(
            "ailzhang/torchhub_example",
            "mnist",
            source="github",
            pretrained=True,
            verbose=False,
        )
        self.assertEqual(sum_of_state_dict(hub_model.state_dict()), SUM_OF_HUB_EXAMPLE)

    @retry(Exception, tries=3)
    def test_load_from_local_dir(self):
        local_dir = hub._get_cache_or_reload(
            "ailzhang/torchhub_example",
            force_reload=False,
            trust_repo=True,
        )
        hub_model = hub.load(
            local_dir, "mnist", source="local", pretrained=True, verbose=False
        )
        self.assertEqual(sum_of_state_dict(hub_model.state_dict()), SUM_OF_HUB_EXAMPLE)

    @retry(Exception, tries=3)
    def test_load_from_branch(self):
        hub_model = hub.load(
            "ailzhang/torchhub_example:ci/test_slash",
            "mnist",
            pretrained=True,
            verbose=False,
        )
        self.assertEqual(sum_of_state_dict(hub_model.state_dict()), SUM_OF_HUB_EXAMPLE)

    @retry(Exception, tries=3)
    def test_get_set_dir(self):
        previous_hub_dir = torch.hub.get_dir()
        with tempfile.TemporaryDirectory("hub_dir") as tmpdir:
            torch.hub.set_dir(tmpdir)
            self.assertEqual(torch.hub.get_dir(), tmpdir)
            self.assertNotEqual(previous_hub_dir, tmpdir)

            hub_model = hub.load(
                "ailzhang/torchhub_example", "mnist", pretrained=True, verbose=False
            )
            self.assertEqual(
                sum_of_state_dict(hub_model.state_dict()), SUM_OF_HUB_EXAMPLE
            )
            if not os.path.exists(
                os.path.join(tmpdir, "ailzhang_torchhub_example_master")
            ):
                raise AssertionError(
                    "Expected torchhub_example_master directory to exist"
                )

        # Test that set_dir properly calls expanduser()
        # non-regression test for https://github.com/pytorch/pytorch/issues/69761
        new_dir = os.path.join("~", "hub")
        torch.hub.set_dir(new_dir)
        self.assertEqual(torch.hub.get_dir(), os.path.expanduser(new_dir))

    @retry(Exception, tries=3)
    def test_list_entrypoints(self):
        entry_lists = hub.list("ailzhang/torchhub_example", trust_repo=True)
        self.assertObjectIn("mnist", entry_lists)

    @retry(Exception, tries=3)
    def test_download_url_to_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            f = os.path.join(tmpdir, "temp")
            hub.download_url_to_file(TORCHHUB_EXAMPLE_RELEASE_URL, f, progress=False)
            loaded_state = torch.load(f)
            self.assertEqual(sum_of_state_dict(loaded_state), SUM_OF_HUB_EXAMPLE)
            # Check that the downloaded file has default file permissions
            f_ref = os.path.join(tmpdir, "reference")
            open(f_ref, "w").close()
            expected_permissions = oct(os.stat(f_ref).st_mode & 0o777)
            actual_permissions = oct(os.stat(f).st_mode & 0o777)
            if actual_permissions != expected_permissions:
                raise AssertionError(
                    f"Expected permissions {expected_permissions}, got {actual_permissions}"
                )

    @retry(Exception, tries=3)
    def test_load_state_dict_from_url(self):
        loaded_state = hub.load_state_dict_from_url(TORCHHUB_EXAMPLE_RELEASE_URL)
        self.assertEqual(sum_of_state_dict(loaded_state), SUM_OF_HUB_EXAMPLE)

        # with name
        file_name = "the_file_name"
        loaded_state = hub.load_state_dict_from_url(
            TORCHHUB_EXAMPLE_RELEASE_URL, file_name=file_name
        )
        expected_file_path = os.path.join(torch.hub.get_dir(), "checkpoints", file_name)
        self.assertTrue(os.path.exists(expected_file_path))
        self.assertEqual(sum_of_state_dict(loaded_state), SUM_OF_HUB_EXAMPLE)

        # with safe weight_only
        loaded_state = hub.load_state_dict_from_url(
            TORCHHUB_EXAMPLE_RELEASE_URL, weights_only=True
        )
        self.assertEqual(sum_of_state_dict(loaded_state), SUM_OF_HUB_EXAMPLE)

    def test_load_state_dict_from_url_file_name_cannot_escape_model_dir(self):
        # file_name is caller-supplied: a value that resolves outside of
        # model_dir must be rejected instead of writing the checkpoint there.
        with tempfile.TemporaryDirectory() as tmp_dir:
            model_dir = os.path.join(tmp_dir, "checkpoints")
            src = os.path.join(tmp_dir, "src.pth")
            torch.save({"w": torch.ones(2)}, src)
            url = pathlib.Path(src).as_uri()

            with self.assertRaisesRegex(ValueError, "inside model_dir"):
                torch.hub.load_state_dict_from_url(
                    url,
                    model_dir=model_dir,
                    file_name="../escaped.pth",
                    progress=False,
                )
            self.assertFalse(os.path.exists(os.path.join(tmp_dir, "escaped.pth")))

            with self.assertRaisesRegex(ValueError, "inside model_dir"):
                torch.hub.load_state_dict_from_url(
                    url,
                    model_dir=model_dir,
                    file_name=os.path.join(tmp_dir, "abs.pth"),
                    progress=False,
                )
            self.assertFalse(os.path.exists(os.path.join(tmp_dir, "abs.pth")))

            # The model_dir itself is not a valid target either.
            with self.assertRaisesRegex(ValueError, "inside model_dir"):
                torch.hub.load_state_dict_from_url(
                    url,
                    model_dir=model_dir,
                    file_name=".",
                    progress=False,
                )

            # A name ending in ".." names the parent directory, not a
            # file inside model_dir.
            for bad_name in ("..", "x/.."):
                with self.assertRaisesRegex(ValueError, "inside model_dir"):
                    torch.hub.load_state_dict_from_url(
                        url,
                        model_dir=model_dir,
                        file_name=bad_name,
                        progress=False,
                    )

            # A plain file name inside model_dir still works.
            state_dict = torch.hub.load_state_dict_from_url(
                url,
                model_dir=model_dir,
                file_name="model.pth",
                progress=False,
                weights_only=True,
            )
            self.assertEqual(state_dict["w"], torch.ones(2))
            self.assertTrue(os.path.exists(os.path.join(model_dir, "model.pth")))

    def test_load_state_dict_from_url_symlinked_checkpoint_still_loads(self):
        # A cached file inside model_dir that is a symlink to a file
        # elsewhere must keep loading, as it did before the file_name
        # validation: only the directory is resolved, not the final
        # component.
        with tempfile.TemporaryDirectory() as tmp_dir:
            model_dir = os.path.join(tmp_dir, "checkpoints")
            os.makedirs(model_dir)
            outside = os.path.join(tmp_dir, "outside.pth")
            torch.save({"w": torch.ones(2) * 3}, outside)
            try:
                os.symlink(outside, os.path.join(model_dir, "linked.pth"))
            except (OSError, NotImplementedError):
                self.skipTest("symlinks not available")
            src = os.path.join(tmp_dir, "src.pth")
            torch.save({"w": torch.ones(2)}, src)
            state_dict = torch.hub.load_state_dict_from_url(
                pathlib.Path(src).as_uri(),
                model_dir=model_dir,
                file_name="linked.pth",
                progress=False,
                weights_only=True,
            )
            self.assertEqual(state_dict["w"], torch.ones(2) * 3)

    def test_load_state_dict_from_url_tilde_name_stays_in_model_dir(self):
        # download_url_to_file expands a leading "~" in the destination
        # to the user's home directory, so a file_name starting with "~"
        # must stay a literal directory inside model_dir instead of
        # becoming the first component of the destination path.
        with tempfile.TemporaryDirectory() as tmp_dir:
            src = os.path.join(tmp_dir, "src.pth")
            torch.save({"w": torch.ones(2)}, src)
            old_cwd = os.getcwd()
            os.chdir(tmp_dir)
            # The literal "~" directory inside model_dir, as an existing
            # subdirectory of model_dir would be.
            os.makedirs("~")
            try:
                state_dict = torch.hub.load_state_dict_from_url(
                    pathlib.Path(src).as_uri(),
                    model_dir=".",
                    file_name="~/evil.pth",
                    progress=False,
                    weights_only=True,
                )
            finally:
                os.chdir(old_cwd)
            self.assertEqual(state_dict["w"], torch.ones(2))
            self.assertTrue(
                os.path.exists(os.path.join(tmp_dir, "~", "evil.pth"))
            )
            self.assertFalse(
                os.path.exists(os.path.expanduser("~/evil.pth"))
            )

    @unittest.skipIf(
        IS_WINDOWS,
        "Windows collapses '..' as text before following symlinks",
    )
    def test_load_state_dict_from_url_model_dir_dotdot_after_symlink(self):
        # model_dir itself may be spelled with a ".." after a symlink
        # (e.g. a TORCH_HOME written that way): resolution follows the
        # symlink first and only then applies the "..", and the
        # containment check must agree with that instead of collapsing
        # the ".." as plain text across the symlink.
        with tempfile.TemporaryDirectory() as tmp_dir:
            base = os.path.join(tmp_dir, "x")
            os.makedirs(os.path.join(base, "y"))
            os.makedirs(os.path.join(base, "b"))
            link = os.path.join(tmp_dir, "link")
            try:
                os.symlink(os.path.join(base, "y"), link)
            except (OSError, NotImplementedError):
                self.skipTest("symlinks not available")
            model_dir = os.path.join(link, "..", "b")
            src = os.path.join(tmp_dir, "src.pth")
            torch.save({"w": torch.ones(2)}, src)
            state_dict = torch.hub.load_state_dict_from_url(
                pathlib.Path(src).as_uri(),
                model_dir=model_dir,
                progress=False,
                weights_only=True,
            )
            self.assertEqual(state_dict["w"], torch.ones(2))
            self.assertTrue(os.path.exists(os.path.join(base, "b", "src.pth")))

    def test_load_state_dict_from_url_absolute_name_in_symlinked_model_dir(self):
        # An absolute file_name that points inside model_dir must keep
        # working when model_dir itself is reached through a symlink
        # (e.g. /tmp on macOS): the directory part is resolved on both
        # sides of the containment check, so the two spellings of the
        # same directory compare equal.
        with tempfile.TemporaryDirectory() as tmp_dir:
            real_dir = os.path.join(tmp_dir, "real_checkpoints")
            os.makedirs(real_dir)
            link_dir = os.path.join(tmp_dir, "linked_checkpoints")
            try:
                os.symlink(real_dir, link_dir)
            except (OSError, NotImplementedError):
                self.skipTest("symlinks not available")
            src = os.path.join(tmp_dir, "src.pth")
            torch.save({"w": torch.ones(2)}, src)
            state_dict = torch.hub.load_state_dict_from_url(
                pathlib.Path(src).as_uri(),
                model_dir=link_dir,
                file_name=os.path.join(link_dir, "model.pth"),
                progress=False,
                weights_only=True,
            )
            self.assertEqual(state_dict["w"], torch.ones(2))
            self.assertTrue(os.path.exists(os.path.join(real_dir, "model.pth")))

    @retry(Exception, tries=3)
    def test_load_legacy_zip_checkpoint(self):
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter("always")
            hub_model = hub.load(
                "ailzhang/torchhub_example", "mnist_zip", pretrained=True, verbose=False
            )
            self.assertEqual(
                sum_of_state_dict(hub_model.state_dict()), SUM_OF_HUB_EXAMPLE
            )
            if not any(
                "will be deprecated in favor of default zipfile" in str(w) for w in ws
            ):
                raise AssertionError("Expected deprecation warning for legacy zip")

    # Test the default zipfile serialization format produced by >=1.6 release.
    @retry(Exception, tries=3)
    def test_load_zip_1_6_checkpoint(self):
        hub_model = hub.load(
            "ailzhang/torchhub_example",
            "mnist_zip_1_6",
            pretrained=True,
            verbose=False,
            trust_repo=True,
        )
        self.assertEqual(sum_of_state_dict(hub_model.state_dict()), SUM_OF_HUB_EXAMPLE)

    @retry(Exception, tries=3)
    def test_hub_parse_repo_info(self):
        # If the branch is specified we just parse the input and return
        self.assertEqual(torch.hub._parse_repo_info("a/b:c"), ("a", "b", "c"))
        # For torchvision, the default branch is main
        self.assertEqual(
            torch.hub._parse_repo_info("pytorch/vision"), ("pytorch", "vision", "main")
        )
        # For the torchhub_example repo, the default branch is still master
        self.assertEqual(
            torch.hub._parse_repo_info("ailzhang/torchhub_example"),
            ("ailzhang", "torchhub_example", "master"),
        )

    @retry(Exception, tries=3)
    def test_load_commit_from_forked_repo(self):
        with self.assertRaisesRegex(ValueError, "If it's a commit from a forked repo"):
            torch.hub.load("pytorch/vision:4e2c216", "resnet18")

    @retry(Exception, tries=3)
    @patch("builtins.input", return_value="")
    def test_trust_repo_false_emptystring(self, patched_input):
        with self.assertRaisesRegex(Exception, "Untrusted repository."):
            torch.hub.load(
                "ailzhang/torchhub_example", "mnist_zip_1_6", trust_repo=False
            )
        self._assert_trusted_list_is_empty()
        patched_input.assert_called_once()

        patched_input.reset_mock()
        with self.assertRaisesRegex(Exception, "Untrusted repository."):
            torch.hub.load(
                "ailzhang/torchhub_example", "mnist_zip_1_6", trust_repo=False
            )
        self._assert_trusted_list_is_empty()
        patched_input.assert_called_once()

    @retry(Exception, tries=3)
    @patch("builtins.input", return_value="no")
    def test_trust_repo_false_no(self, patched_input):
        with self.assertRaisesRegex(Exception, "Untrusted repository."):
            torch.hub.load(
                "ailzhang/torchhub_example", "mnist_zip_1_6", trust_repo=False
            )
        self._assert_trusted_list_is_empty()
        patched_input.assert_called_once()

        patched_input.reset_mock()
        with self.assertRaisesRegex(Exception, "Untrusted repository."):
            torch.hub.load(
                "ailzhang/torchhub_example", "mnist_zip_1_6", trust_repo=False
            )
        self._assert_trusted_list_is_empty()
        patched_input.assert_called_once()

    @skipIfTorchDynamo(msg="https://github.com/pytorch/pytorch/issues/159627")
    @retry(Exception, tries=3)
    @patch("builtins.input", return_value="y")
    def test_trusted_repo_false_yes(self, patched_input):
        torch.hub.load("ailzhang/torchhub_example", "mnist_zip_1_6", trust_repo=False)
        self._assert_in_trusted_list("ailzhang_torchhub_example")
        patched_input.assert_called_once()

        # Loading a second time with "check", we don't ask for user input
        patched_input.reset_mock()
        torch.hub.load("ailzhang/torchhub_example", "mnist_zip_1_6", trust_repo="check")
        patched_input.assert_not_called()

        # Loading again with False, we still ask for user input
        patched_input.reset_mock()
        torch.hub.load("ailzhang/torchhub_example", "mnist_zip_1_6", trust_repo=False)
        patched_input.assert_called_once()

    @retry(Exception, tries=3)
    @patch("builtins.input", return_value="no")
    def test_trust_repo_check_no(self, patched_input):
        with self.assertRaisesRegex(Exception, "Untrusted repository."):
            torch.hub.load(
                "ailzhang/torchhub_example", "mnist_zip_1_6", trust_repo="check"
            )
        self._assert_trusted_list_is_empty()
        patched_input.assert_called_once()

        patched_input.reset_mock()
        with self.assertRaisesRegex(Exception, "Untrusted repository."):
            torch.hub.load(
                "ailzhang/torchhub_example", "mnist_zip_1_6", trust_repo="check"
            )
        patched_input.assert_called_once()

    @skipIfTorchDynamo(msg="https://github.com/pytorch/pytorch/issues/155617")
    @retry(Exception, tries=3)
    @patch("builtins.input", return_value="y")
    def test_trust_repo_check_yes(self, patched_input):
        torch.hub.load("ailzhang/torchhub_example", "mnist_zip_1_6", trust_repo="check")
        self._assert_in_trusted_list("ailzhang_torchhub_example")
        patched_input.assert_called_once()

        # Loading a second time with "check", we don't ask for user input
        patched_input.reset_mock()
        torch.hub.load("ailzhang/torchhub_example", "mnist_zip_1_6", trust_repo="check")
        patched_input.assert_not_called()

    @retry(Exception, tries=3)
    def test_trust_repo_true(self):
        torch.hub.load("ailzhang/torchhub_example", "mnist_zip_1_6", trust_repo=True)
        self._assert_in_trusted_list("ailzhang_torchhub_example")

    @retry(Exception, tries=3)
    def test_trust_repo_builtin_trusted_owners(self):
        torch.hub.load("pytorch/vision", "resnet18", trust_repo="check")
        self._assert_trusted_list_is_empty()

    @retry(Exception, tries=3)
    def test_trust_repo_legacy(self):
        # We first download a repo and then delete the allowlist file
        # Then we check that the repo is indeed trusted without a prompt,
        # because it was already downloaded in the past.
        torch.hub.load("ailzhang/torchhub_example", "mnist_zip_1_6", trust_repo=True)
        os.remove(self.trusted_list_path)

        torch.hub.load("ailzhang/torchhub_example", "mnist_zip_1_6", trust_repo="check")

        self._assert_trusted_list_is_empty()

    def _create_malicious_zip(self, filename, malicious_path):
        """Helper to create a zip file with a malicious path entry."""
        with zipfile.ZipFile(filename, "w") as zf:
            # Create an entry with malicious path
            zf.writestr(malicious_path, b"malicious content")

    def _create_legacy_malicious_zip(self, filename, malicious_path):
        """Helper to create a legacy-style zip file (single entry) with malicious path."""
        with zipfile.ZipFile(filename, "w") as zf:
            # Create a single entry with malicious path for legacy format
            zf.writestr(malicious_path, b"malicious content")

    def test_safe_extract_zip_blocks_directory_traversal(self):
        """Test that _safe_extract_zip blocks directory traversal attacks."""
        with tempfile.TemporaryDirectory() as tmpdir:
            malicious_zip = os.path.join(tmpdir, "malicious.zip")
            extract_dir = os.path.join(tmpdir, "extract")
            os.makedirs(extract_dir)

            # Test various directory traversal patterns
            malicious_paths = [
                "../../../etc/passwd",
                "..\\..\\..\\windows\\system32\\config\\sam",
                "../../tmp/malicious_script.py",
                "../legitimate_looking_file.txt",
                "subdir/../../../etc/shadow",
            ]

            for malicious_path in malicious_paths:
                with self.subTest(path=malicious_path):
                    self._create_malicious_zip(malicious_zip, malicious_path)

                    with zipfile.ZipFile(malicious_zip) as zf:
                        with self.assertRaises(ValueError) as cm:
                            hub._safe_extract_zip(zf, extract_dir)

                        # Verify the error message indicates directory traversal
                        self.assertIn("directory traversal", str(cm.exception))

                    os.remove(malicious_zip)

    def test_safe_extract_zip_blocks_absolute_paths(self):
        """Test that _safe_extract_zip blocks absolute path attacks."""
        with tempfile.TemporaryDirectory() as tmpdir:
            malicious_zip = os.path.join(tmpdir, "malicious.zip")
            extract_dir = os.path.join(tmpdir, "extract")
            os.makedirs(extract_dir)

            # Test absolute paths (both Unix and Windows style)
            malicious_paths = [
                "/etc/passwd",
                "/tmp/malicious_file",
                "C:\\Windows\\System32\\config\\sam",
                "\\etc\\passwd",
                "/home/user/.ssh/authorized_keys",
            ]

            for malicious_path in malicious_paths:
                with self.subTest(path=malicious_path):
                    self._create_malicious_zip(malicious_zip, malicious_path)

                    with zipfile.ZipFile(malicious_zip) as zf:
                        with self.assertRaises(ValueError) as cm:
                            hub._safe_extract_zip(zf, extract_dir)

                        # Verify the error message indicates absolute path
                        self.assertIn("absolute path", str(cm.exception))

                    os.remove(malicious_zip)

    def test_legacy_zip_load_zipslip_protection(self):
        """Test that _legacy_zip_load is protected against zipslip attacks."""
        with tempfile.TemporaryDirectory() as tmpdir:
            malicious_zip = os.path.join(tmpdir, "malicious_legacy.zip")
            model_dir = os.path.join(tmpdir, "models")
            os.makedirs(model_dir)

            # Create a legacy-style malicious zip (single entry with traversal)
            malicious_path = "../../../etc/passwd"
            self._create_legacy_malicious_zip(malicious_zip, malicious_path)

            # Test that _legacy_zip_load rejects the malicious zip
            with self.assertRaises(ValueError) as cm:
                hub._legacy_zip_load(malicious_zip, model_dir, None, False)

            self.assertIn("directory traversal", str(cm.exception))

    def test_legacy_zip_load_does_not_overwrite_cache(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            model_dir = os.path.join(tmpdir, "models")
            os.makedirs(model_dir)
            victim = os.path.join(model_dir, "victim.pth")
            torch.save({"a": torch.ones(2)}, victim)
            with open(victim, "rb") as f:
                victim_bytes = f.read()

            malicious_zip = os.path.join(tmpdir, "malicious.zip")
            buf = io.BytesIO()
            torch.save({"a": torch.zeros(2)}, buf)
            with zipfile.ZipFile(malicious_zip, "w") as zf:
                zf.writestr("victim.pth", buf.getvalue())

            loaded = hub._legacy_zip_load(malicious_zip, model_dir, None, True)
            self.assertEqual(loaded["a"], torch.zeros(2))
            with open(victim, "rb") as f:
                self.assertEqual(f.read(), victim_bytes)
            self.assertEqual(os.listdir(model_dir), ["victim.pth"])

    def test_get_cache_or_reload_zipslip_protection(self):
        """Test that repository zip extraction is protected against zipslip attacks."""
        # This is more of an integration test that would require creating a malicious
        # GitHub repository archive, which is complex. Instead, we'll test the
        # _safe_extract_zip function directly in the context it would be used.

        with tempfile.TemporaryDirectory() as tmpdir:
            # Simulate what _get_cache_or_reload does
            cached_file = os.path.join(tmpdir, "test_repo.zip")
            hub_dir = os.path.join(tmpdir, "hub")
            os.makedirs(hub_dir)

            # Create a zip that looks like a GitHub repository but has malicious content
            malicious_entries = [
                "legitimate_repo_name-master/hubconf.py",  # Legitimate entry
                "../../../etc/passwd",  # Malicious entry
            ]

            with zipfile.ZipFile(cached_file, "w") as zf:
                zf.writestr(malicious_entries[0], "# hubconf content")
                zf.writestr(malicious_entries[1], "malicious content")

            # Test that safe extraction rejects this
            with zipfile.ZipFile(cached_file) as cached_zipfile:
                with self.assertRaises(ValueError) as cm:
                    hub._safe_extract_zip(cached_zipfile, hub_dir)

                self.assertIn("directory traversal", str(cm.exception))


if __name__ == "__main__":
    run_tests()
